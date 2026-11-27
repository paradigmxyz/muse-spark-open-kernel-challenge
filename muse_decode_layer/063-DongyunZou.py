# okc: problem=muse_decode_layer
"""Decoder layer for one H200 rank of TP8 / EP8 (sm_90a), from-scratch CUDA via load_inline.
qkv projection, gated attention over the FP8 KV cache, the o projection fused with the attention residual boundary,
the router + pooler GEMM, routing, the NVFP4 experts, and the unpooler fused with the FFN residual boundary and the
next layer's input norm. At 128 < T <= 256 the qkv and unpooler GEMMs call cuBLAS through ATen (at::mm_out) on the
plain BF16 weights; everything else runs our own kernels. BF16 weights are repacked losslessly in prepare(), some as BF12 (12-bit fragment codes with
a per-row exponent window; weights outside the window are corrected exactly from a per-unit table). Activations stay
BF16 and the KV cache stays FP8."""

import hashlib

import torch
from torch.utils.cpp_extension import load_inline

CUDA_SRC = r"""







#define SV_PROG 1


#define SV_PROG_PRE 4


#define SV_NOROPE 1


#define SV_CO 1





#define SV_D128 1


#define SV_ISS2 1


#define SV_M2SMEM 1


#define SV_128 1


#define SV_QF2 1


#define QA_EARLY 1











#define QA_TRIG_D 9


#define QA_TRIG_V 9


#define QA_FULL 1





#define QA_DELAY_US 0





#define SV_QF 1


#define Q1_QS 1


#define Q1_QS_MUT 0








#define R3PK 1


#define SV_F16S 1


#define DL_R3_POL 1


#define OB1_V1F_TS 4


#define SV_MHALF 1











#define Q1_FS_QFIRST 1










#include <torch/extension.h>

#define WS_YZ 1


#define PMOE_YZ_MUTANT 0





#define WS_U7 1


#define WS_RP16 1


#define WS_B2K 1


#define WS_S1B 1


#define S1B_MUTANT 0





#define WS_B2PRE 1


#define WS_A16 1


#define WS_F16 1


#define DL_DSK 1


#define DL_DSK_QKV 0


#define DSK_MUTANT_NOZERO 0


#define DSK_ZDELAY_US 0


#define WGSS_RED 1


#define WGSS_MUTANT_NOZERO 0


#define WS_RPZ 1








#define QKV_TRIGGER_STAGE 17


#define DL_QKV8 1


#define DL_QKV32 1


#define DL_QKV32_MAXT 16


#define QKV32_TRIGGER_STAGE 12

#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <map>
#include <array>

#define DL_WG_OB1 1


#define DL_SV2_MAXB 32


#define DL_SV2 1


#define DL_PAM_MINT 17


#define DL_MOE_R3 1


#define TS_CMB_STAMPS nullptr


#define TS_CMB_MINT 12








#define HS_RP_LATEW 640


#define DL_HS_F2P 1


#define DL_HS_F2 1


#define DL_RS2 1

#define RT2_NTHR 160

#define HS_MOE_STAMPS nullptr


#define DL_MOE_R3_MAXT 16




#define DL_RP_ONE 1




#define DL_CBBIG 1


#define DL_W7_O 1


#define DL_CB256 1


#define DL_W7_UNP 1





#define DL_W10_RP 1





#define DL_W11_QKV2 1













#define DL_NO_PROJSM 0
#define DL_V1S_NS 0

#define DL_R3 1

#define R3_DV 8










#define DL_R3_SEL 5


#include <cuda_runtime.h>


#include <cuda_fp8.h>
#include <stdint.h>
#include <cooperative_groups.h>
#include <type_traits>
namespace muse_attn {
constexpr int D = 64;
constexpr int G = 8;
constexpr int TN = 64;
constexpr int NSTAGE = 4;
constexpr int NTHREADS = 256;
constexpr int ROWB = 128;
constexpr int GROUP = 16;
constexpr float LOG2E = 1.4426950408889634f;
constexpr float RMS_EPS = 1e-5f;
struct AttnParams {
  const __nv_bfloat16* qkv;
  int qkv_stride;
  const int64_t* positions;
  const int64_t* cache_loc;
  const int32_t* page_table;
  int pt_stride;
  const int32_t* seq_lens;
  uint8_t* k_cache;
  uint8_t* v_cache;
  const float* k_scale;
  const float* v_scale;
  __nv_bfloat16* out;
  int batch, q_len, hq, hkv, page_size, window;
  float rope_theta;
  float qk_scale, sm_scale;
  int nsplit;
  int cluster;
  float* ws;
  int* tickets;
  int pdl;
  unsigned long long* probe;
  float inv_freq[D / 2];
};
__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
#define ATTN_STAMP(k) \
  do { \
    if (p.probe != nullptr && threadIdx.x == 0) \
      p.probe[((size_t)(blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) * 16 + (k)] = gtimer(), \
      p.probe[((size_t)(blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) * 16 + 8 + (k)] = clock64(); \
  } while (0)
constexpr int MAX_CL = 8;
constexpr int MAX_CL_NP = 16;
constexpr int SD = D + 4;
__host__ __device__ constexpr int rows_of(int q_len) { return 2 * G * q_len; }
__host__ __device__ constexpr int ngroups_of(int nsplit) { return (nsplit + GROUP - 1) / GROUP; }
__host__ __device__ constexpr int ticket_slots(int nsplit) { return ngroups_of(nsplit) > 16 ? ngroups_of(nsplit) : 16; }
inline size_t attn_workspace_floats(int batch, int q_len, int hkv, int nsplit, int cluster) {
  if (q_len == 1 && cluster >= 2000) return (size_t)(nsplit + batch * (hkv / 2)) * 16 * (D + 4) * 2;
  if (q_len == 1 && cluster >= 1800) return (size_t)batch * (hkv / 2) * (cluster - 1800) * 16 * (D + 4);
  if (q_len == 1 && cluster >= 1700) return (size_t)batch * (hkv / 2) * (cluster - 1700) * 16 * (D + 4);
  if (q_len == 1 && cluster >= 1500) return (size_t)batch * hkv * (cluster - 1500) * G * (D + 4);
  if (q_len == 1 && cluster >= 1000) return 0;
  if (cluster) {
    const int ncl = nsplit / cluster;
    return ncl > 1 ? (size_t)batch * (hkv / 2) * ncl * rows_of(q_len) * (D + 2) : 0;
  }
  if (nsplit <= 1) return 0;
  const int ng = ngroups_of(nsplit);
  return (size_t)batch * (hkv / 2) * rows_of(q_len) * (D + 2) * (nsplit + (ng > 1 ? ng : 0));
}
inline size_t attn_ticket_count(int batch, int hkv, int nsplit) {
  return (size_t)batch * (hkv / 2) * (1 + ticket_slots(nsplit));
}
inline int attn_choose_nsplit(int batch, int q_len, int hkv, int window, int max_kv, int num_sms) {
  const int span = window ? (window - 1) : max_kv;
  const int tiles = (span + TN - 1) / TN;
  const int bp = batch * (hkv / 2);
  int ns = (2 * num_sms) / bp;
  int max_ns = tiles / 2 > 1 ? tiles / 2 : 1;
  if (ns > max_ns) ns = max_ns;
  if (ns > GROUP * GROUP) ns = GROUP * GROUP;
  if (window && ns > MAX_CL) ns = MAX_CL;
  if (ns < 1) ns = 1;
  if (ns <= MAX_CL) { int pw = 1; while (pw * 2 <= ns) pw *= 2; ns = pw; }
  return ns;
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool valid) {
  int sz = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(sz));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ int swz(int row, int chunk) { return row * ROWB + ((chunk ^ (row & 7)) << 4); }
__device__ __forceinline__ uint32_t fp8x2_to_f16x2(uint16_t x) {
  __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(x), __NV_E4M3);
  return static_cast<uint32_t>(h.x) | (static_cast<uint32_t>(h.y) << 16);
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
__device__ __forceinline__ uint32_t pack_f16x2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ float2 norm_rope_pair(float2 x, int64_t pos, float theta) {
  float ss = warp_sum(x.x * x.x + x.y * x.y);
  float r = rsqrtf(ss * (1.0f / D) + RMS_EPS);
  x.x *= r;
  x.y *= r;
  if (theta != 0.0f) {
    int lane = threadIdx.x & 31;
    float inv_freq = 1.0f / powf(theta, (float)(2 * lane) / (float)D);
    float ang = (float)pos * inv_freq;
    float s, c;
    sincosf(ang, &s, &c);
    float e = x.x * c - x.y * s;
    float o = x.x * s + x.y * c;
    x.x = e;
    x.y = o;
  }
  return x;
}
__device__ __forceinline__ float2 norm_pair(float2 x) {
  float ss = warp_sum(x.x * x.x + x.y * x.y);
  float r = rsqrtf(ss * (1.0f / D) + RMS_EPS);
  return make_float2(x.x * r, x.y * r);
}
__device__ __forceinline__ float2 rope_pair(float2 x, float c, float s) {
  return make_float2(x.x * c - x.y * s, x.x * s + x.y * c);
}
__device__ __forceinline__ int atom_add_acq_rel_gpu(int* ptr, int v) {
  int old;
  asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], %2;" : "=r"(old) : "l"(ptr), "r"(v) : "memory");
  return old;
}
__device__ __forceinline__ void merge_state(float& m, float& l, float2& o, float m2, float l2, float2 o2) {
  float mn = fmaxf(m, m2);
  float a = exp2f(m - mn), b = exp2f(m2 - mn);
  l = l * a + l2 * b;
  o.x = o.x * a + o2.x * b;
  o.y = o.y * a + o2.y * b;
  m = mn;
}
struct Smem {
  uint8_t ring[NSTAGE][TN * 2 * ROWB];
  union {
    __half q[2][4 * 16][D];
    __half kv16[2][TN][2 * D];
  } u;
  uint8_t new16[2][16 * ROWB];
  float rx[16 * SD];
  float rxml[16 * 2];
  unsigned long long rx_bar;
  int last_flag;
};
constexpr size_t SMEM_ONE_PER_SM = 120 * 1024;
__device__ __forceinline__ int swz16(int row, int chunk) { return row * 256 + ((chunk ^ (row & 7)) << 4); }
__device__ __forceinline__ void ldsm_x4(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ uint32_t mapa_u32(uint32_t local_addr, int rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(local_addr), "r"(rank));
  return r;
}
__device__ __forceinline__ void st_async_v4(uint32_t raddr, float4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(raddr), "r"(__float_as_uint(v.x)), "r"(__float_as_uint(v.y)), "r"(__float_as_uint(v.z)),
                  "r"(__float_as_uint(v.w)), "r"(rbar) : "memory");
}
__device__ __forceinline__ void st_async_v2(uint32_t raddr, float2 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
               :: "r"(raddr), "r"(__float_as_uint(v.x)), "r"(__float_as_uint(v.y)), "r"(rbar) : "memory");
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
static_assert(sizeof(float) * (8 * 16 * (SD + 2) + 16 * (SD + 2)) <= sizeof(uint8_t) * NSTAGE * TN * 2 * ROWB,
              "merge alias");
template <int L>
__global__ void __launch_bounds__(NTHREADS, 2) attn_kernel(AttnParams p) {
  extern __shared__ __align__(128) uint8_t smem_raw[];
  Smem& sm = *reinterpret_cast<Smem*>(smem_raw);
  constexpr int MT = (L == 1) ? 1 : 4;
  constexpr int KSPLIT = 4 / MT;
  constexpr int KEYS_W = TN / KSPLIT;
  constexpr int NT_S = KEYS_W / 8;
  constexpr int KS_P = KEYS_W / 16;
  constexpr int ROWS = rows_of(L);
  asm volatile("griddepcontrol.launch_dependents;");
  ATTN_STAMP(0);
  const int split = blockIdx.x, pair = blockIdx.y, b = blockIdx.z;
  const int nsplit = p.nsplit;
  const int CLp = p.cluster ? p.cluster : 1;
  const int lcl = 31 - __clz(CLp);
  const bool ns_pow2 = (nsplit & (nsplit - 1)) == 0;
  const int lns = 31 - __clz(nsplit);
  const int npairs = p.hkv / 2;
  const int bp = b * npairs + pair;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t4 = lane & 3;
  const int hp = warp >> 2;
  const int wsub = warp & 3;
  const int kvh0 = pair * 2;
  const int row_stride = p.hkv * D;
  const int seq = p.seq_lens[b];
  const int base = p.window ? max(0, seq - (p.window - 1)) : 0;
  const int span = seq - base;
  const int tiles_b = (span + TN - 1) / TN;
  const int tps = ns_pow2 ? ((tiles_b + nsplit - 1) >> lns) : (tiles_b + nsplit - 1) / nsplit;
  const int t_begin = min(split * tps, tiles_b);
  const int t_end = min(t_begin + tps, tiles_b);
  const int ntile = t_end - t_begin;
  const bool owns_new = (split == nsplit - 1);
  const float kscale = *p.k_scale, vscale = *p.v_scale;
  const float score_scale = p.qk_scale * p.sm_scale * LOG2E * kscale;
  const int g_tok = tid >> 2, g_ch = (tid & 3) * 2;
  const int32_t* pt = p.page_table + (size_t)b * p.pt_stride;
  const int pshift = 31 - __clz(p.page_size);
  auto page_of = [&](int tile) -> int {
    int pos = base + tile * TN + g_tok;
    if (tile >= t_end || pos >= seq) return -1;
    return __ldg(pt + (pos >> pshift));
  };
  const uint32_t ring0 = smem_u32(sm.ring[0]);
  const uint32_t soff0 = swz(g_tok, g_ch), soff1 = swz(g_tok, g_ch + 1);
  const int pmask = p.page_size - 1;
  const uint8_t* kbase = p.k_cache + kvh0 * D + g_ch * 16;
  const uint8_t* vbase = p.v_cache + kvh0 * D + g_ch * 16;
  auto issue = [&](int tile, int stage, int pg) {
    const bool v = pg >= 0;
    const size_t row = v ? (((size_t)pg << pshift) + ((base + tile * TN + g_tok) & pmask)) : 0;
    const uint8_t* ks = kbase + row * row_stride;
    const uint8_t* vs = vbase + row * row_stride;
    const uint32_t dk = ring0 + stage * (TN * 2 * ROWB), dv = dk + TN * ROWB;
    cp_async16(dk + soff0, ks, v);
    cp_async16(dk + soff1, ks + 16, v);
    cp_async16(dv + soff0, vs, v);
    cp_async16(dv + soff1, vs + 16, v);
  };
  int p0[NSTAGE - 1], pr[NSTAGE];
#pragma unroll
  for (int s2 = 0; s2 < NSTAGE - 1; ++s2) p0[s2] = page_of(t_begin + s2);
#pragma unroll
  for (int k = 0; k < NSTAGE; ++k) pr[k] = page_of(t_begin + NSTAGE - 1 + k);
  auto issue_first = [&]() {
#pragma unroll
    for (int s2 = 0; s2 < NSTAGE - 1; ++s2) {
      if (s2 < ntile) issue(t_begin + s2, s2, p0[s2]);
      cp_async_commit();
    }
  };
  if (p.pdl) issue_first();
  asm volatile("griddepcontrol.wait;" ::: "memory");
  constexpr int NV = 2 * G * L / 8;
  constexpr int NKV = (2 * L + 7) / 8;
  const bool rope = p.rope_theta != 0.0f;
  float2 xq[NV], xk[NKV], xv[NKV];
  int64_t posl[L];
#pragma unroll
  for (int t = 0; t < L; ++t) posl[t] = p.positions[b * L + t];
  int64_t locl[NKV];
#pragma unroll
  for (int k = 0; k < NKV; ++k) {
    const int v = warp + 8 * k;
    locl[k] = (owns_new && v < 2 * L) ? p.cache_loc[b * L + v / 2] : 0;
  }
#pragma unroll
  for (int k = 0; k < NV; ++k) {
    const int v = warp + 8 * k, h2 = v / (G * L), rr = v % (G * L);
    const int qh = (kvh0 + h2) * G + rr % G, t = b * L + rr / G;
    xq[k] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p.qkv + (size_t)t * p.qkv_stride + qh * D + 2 * lane));
  }
#pragma unroll
  for (int k = 0; k < NKV; ++k) {
    const int v = warp + 8 * k;
    xk[k] = xv[k] = make_float2(0.f, 0.f);
    if (owns_new && v < 2 * L) {
      const int t = b * L + v / 2, kvh = kvh0 + v % 2;
      const __nv_bfloat16* row = p.qkv + (size_t)t * p.qkv_stride;
      xk[k] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(row + (p.hq + kvh) * D + 2 * lane));
      xv[k] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(row + (p.hq + p.hkv + kvh) * D + 2 * lane));
    }
  }
  if (!p.pdl) issue_first();
  const bool gate_pre = p.cluster && nsplit == p.cluster && ((ROWS * 8) >> lcl) <= NTHREADS;
  uint4 gpre = make_uint4(0, 0, 0, 0);
  if (gate_pre) {
    const int NIp = (ROWS * 8) >> lcl;
    if (tid < (NIp < 32 ? 32 : NIp)) {
      const int itp = NIp < 32 ? (tid & (NIp - 1)) : tid;
      const int R = ((itp >> 3) << lcl) + (split & (CLp - 1)), c = itp & 7, h2 = R / (8 * L), rr = R % (8 * L);
      const int qh = (kvh0 + h2) * G + rr % G, t = b * L + rr / G;
      gpre = *reinterpret_cast<const uint4*>(p.qkv + (size_t)t * p.qkv_stride + (p.hq + 2 * p.hkv) * D + qh * D + 8 * c);
    }
  } else {
    const int CLh = (nsplit < MAX_CL) ? nsplit : MAX_CL, rk = split % CLh;
    if (tid < ROWS / CLh) {
      const int R = tid * CLh + rk, h2 = R / (8 * L), rr = R % (8 * L);
      const int qh = (kvh0 + h2) * G + rr % G, t = b * L + rr / G;
      const void* gp = p.qkv + (size_t)t * p.qkv_stride + (p.hq + 2 * p.hkv) * D + qh * D;
      asm volatile("prefetch.global.L2 [%0];" ::"l"(gp));
    }
  }
  float cs[L], sn[L];
  if (rope) {
    const float inv_freq = 1.0f / powf(p.rope_theta, (float)(2 * lane) / (float)D);
#pragma unroll
    for (int t = 0; t < L; ++t) sincosf((float)posl[t] * inv_freq, &sn[t], &cs[t]);
  }
#pragma unroll
  for (int k = 0; k < NV; ++k) {
    const int v = warp + 8 * k, h2 = v / (G * L), rr = v % (G * L);
    float2 x = norm_pair(xq[k]);
    if (rope) x = rope_pair(x, cs[rr / G], sn[rr / G]);
    *reinterpret_cast<__half2*>(&sm.u.q[h2][rr][2 * lane]) = __floats2half2_rn(x.x * score_scale, x.y * score_scale);
  }
  if (L == 1) {
    for (int i = tid; i < 2 * 8 * D; i += NTHREADS) sm.u.q[i / (8 * D)][8 + (i / D) % 8][i % D] = __float2half(0.f);
  }
  __nv_fp8x2_storage_t nk8[NKV], nv8[NKV];
  if (L == 1 && owns_new) {
    for (int i = tid; i < 2 * 16 * ROWB / 16; i += NTHREADS) {
      const int r = (i / 8) % 16;
      if (r >= L) reinterpret_cast<uint4*>(&sm.new16[0][0])[i] = make_uint4(0, 0, 0, 0);
    }
  }
  if (owns_new) {
    const float ik = 1.0f / kscale, iv = 1.0f / vscale;
#pragma unroll
    for (int k = 0; k < NKV; ++k) {
      const int v = warp + 8 * k;
      if (v < 2 * L) {
        const int tok = v / 2, h2 = v % 2, kvh = kvh0 + h2, t = b * L + tok;
        float2 kk = norm_pair(xk[k]);
        if (rope) kk = rope_pair(kk, cs[tok], sn[tok]);
        __nv_fp8x2_storage_t k8 = __nv_cvt_float2_to_fp8x2(make_float2(kk.x * ik, kk.y * ik), __NV_SATFINITE, __NV_E4M3);
        __nv_fp8x2_storage_t v8 = __nv_cvt_float2_to_fp8x2(make_float2(xv[k].x * iv, xv[k].y * iv), __NV_SATFINITE, __NV_E4M3);
        const int64_t loc = locl[k];
        *reinterpret_cast<__nv_fp8x2_storage_t*>(p.k_cache + loc * row_stride + kvh * D + 2 * lane) = k8;
        *reinterpret_cast<__nv_fp8x2_storage_t*>(p.v_cache + loc * row_stride + kvh * D + 2 * lane) = v8;
        nk8[k] = k8;
        nv8[k] = v8;
        if (L == 1) {
          const int byte = h2 * D + 2 * lane, off = swz(tok, byte >> 4) + (byte & 15);
          *reinterpret_cast<__nv_fp8x2_storage_t*>(&sm.new16[0][off]) = k8;
          *reinterpret_cast<__nv_fp8x2_storage_t*>(&sm.new16[1][off]) = v8;
        }
      }
    }
  }
  const bool push_mode = (L == 1) && p.cluster > 1;
  if (push_mode && tid == 0) {
    const uint32_t bar = smem_u32(&sm.rx_bar);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar));
    asm volatile("fence.mbarrier_init.release.cluster;");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(ROWS * (D + 2) * 4));
  }
  if (push_mode) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  __syncthreads();
  ATTN_STAMP(1);
  uint32_t qa[4][4];
  {
    const int r0 = wsub * 16 * (MT > 1) + g;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      if (L == 1) {
        const __half* q0 = &sm.u.q[hp][r0][16 * ks + 4 * t4];
        const __half* q1 = &sm.u.q[hp][r0 + 8][16 * ks + 4 * t4];
        uint2 u0 = *reinterpret_cast<const uint2*>(q0);
        uint2 u1 = *reinterpret_cast<const uint2*>(q1);
        qa[ks][0] = u0.x;
        qa[ks][1] = u1.x;
        qa[ks][2] = u0.y;
        qa[ks][3] = u1.y;
      } else {
        qa[ks][0] = *reinterpret_cast<const uint32_t*>(&sm.u.q[hp][r0][16 * ks + 2 * t4]);
        qa[ks][1] = *reinterpret_cast<const uint32_t*>(&sm.u.q[hp][r0 + 8][16 * ks + 2 * t4]);
        qa[ks][2] = *reinterpret_cast<const uint32_t*>(&sm.u.q[hp][r0][16 * ks + 8 + 2 * t4]);
        qa[ks][3] = *reinterpret_cast<const uint32_t*>(&sm.u.q[hp][r0 + 8][16 * ks + 8 + 2 * t4]);
      }
    }
  }
  float m_r[2] = {-1e30f, -1e30f}, l_r[2] = {0.f, 0.f};
  float o[8][4];
#pragma unroll
  for (int j = 0; j < 8; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
  const int tok_r0 = (L == 1) ? 0 : 2 * wsub, tok_r1 = (L == 1) ? 0 : 2 * wsub + 1;
  const int key0_w = (L == 1) ? wsub * KEYS_W : 0;
  const uint32_t k16_base = smem_u32(&sm.u.kv16[0][0][0]), v16_base = smem_u32(&sm.u.kv16[1][0][0]);
  auto process = [&](const uint8_t* kv, int vofs, int key_pos0, int n_valid, bool causal_new) {
    float s[NT_S][4];
    if (L == 1) {
#pragma unroll
      for (int nt = 0; nt < NT_S; ++nt) {
        s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
        const int krow = key0_w + nt * 8 + g;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          uint32_t w = *reinterpret_cast<const uint32_t*>(kv + swz(krow, hp * 4 + ks) + 4 * t4);
          mma16816(s[nt], qa[ks], fp8x2_to_f16x2(w & 0xffff), fp8x2_to_f16x2(w >> 16));
        }
      }
    } else {
#pragma unroll
      for (int k = 0; k < (2 * TN * 8) / NTHREADS; ++k) {
        const int u2 = tid + NTHREADS * k, isv = u2 / (TN * 8), row = (u2 / 8) % TN, c8 = u2 % 8;
        const uint4 w = *reinterpret_cast<const uint4*>(kv + isv * TN * ROWB + swz(row, c8));
        uint4 lo, hi;
        lo.x = fp8x2_to_f16x2(w.x & 0xffff); lo.y = fp8x2_to_f16x2(w.x >> 16);
        lo.z = fp8x2_to_f16x2(w.y & 0xffff); lo.w = fp8x2_to_f16x2(w.y >> 16);
        hi.x = fp8x2_to_f16x2(w.z & 0xffff); hi.y = fp8x2_to_f16x2(w.z >> 16);
        hi.z = fp8x2_to_f16x2(w.w & 0xffff); hi.w = fp8x2_to_f16x2(w.w >> 16);
        uint8_t* dst = reinterpret_cast<uint8_t*>(&sm.u.kv16[isv][0][0]);
        *reinterpret_cast<uint4*>(dst + swz16(row, 2 * c8)) = lo;
        *reinterpret_cast<uint4*>(dst + swz16(row, 2 * c8 + 1)) = hi;
      }
      __syncthreads();
#pragma unroll
      for (int nt = 0; nt < NT_S; ++nt) {
        s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
        for (int ks = 0; ks < 4; ks += 2) {
          uint32_t r[4];
          ldsm_x4(r, k16_base + swz16(nt * 8 + (lane & 7), hp * 8 + 2 * ks + (lane >> 3)));
          mma16816(s[nt], qa[ks], r[0], r[1]);
          mma16816(s[nt], qa[ks + 1], r[2], r[3]);
        }
      }
    }
    const bool need_mask = causal_new || n_valid < TN || (p.window && key_pos0 <= seq + (L - 1) - p.window);
    float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int nt = 0; nt < NT_S; ++nt) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        if (L == 1 && e >= 2) continue;
        float x = s[nt][e];
        if (need_mask) {
          const int kr = key0_w + nt * 8 + 2 * t4 + (e & 1);
          const int tokq = (e < 2) ? tok_r0 : tok_r1;
          bool vis = kr < n_valid;
          if (causal_new) vis = vis && (kr <= tokq);
          else if (p.window) vis = vis && (key_pos0 + kr > seq + tokq - p.window);
          x = vis ? x : -INFINITY;
        }
        s[nt][e] = x;
        mx[e >> 1] = fmaxf(mx[e >> 1], x);
      }
    }
    constexpr int NH = (L == 1) ? 1 : 2;
    float alpha[2] = {1.f, 1.f};
#pragma unroll
    for (int h = 0; h < NH; ++h) {
      mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xffffffffu, mx[h], 1));
      mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xffffffffu, mx[h], 2));
      float mn = fmaxf(m_r[h], mx[h]);
      alpha[h] = exp2f(m_r[h] - mn);
      m_r[h] = mn;
    }
    float rs[2] = {0.f, 0.f};
#pragma unroll
    for (int nt = 0; nt < NT_S; ++nt) {
#pragma unroll
      for (int e = 0; e < 2 * NH; ++e) {
        float pe = exp2f(s[nt][e] - m_r[e >> 1]);
        s[nt][e] = pe;
        rs[e >> 1] += pe;
      }
    }
#pragma unroll
    for (int h = 0; h < NH; ++h) l_r[h] = l_r[h] * alpha[h] + rs[h];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      o[j][0] *= alpha[0]; o[j][1] *= alpha[0];
      if (NH == 2) { o[j][2] *= alpha[1]; o[j][3] *= alpha[1]; }
    }
    const uint8_t* vb = kv + vofs;
#pragma unroll
    for (int kk = 0; kk < KS_P; ++kk) {
      uint32_t pa[4];
      pa[0] = pack_f16x2(s[2 * kk][0], s[2 * kk][1]);
      pa[1] = (NH == 2) ? pack_f16x2(s[2 * kk][2], s[2 * kk][3]) : 0u;
      pa[2] = pack_f16x2(s[2 * kk + 1][0], s[2 * kk + 1][1]);
      pa[3] = (NH == 2) ? pack_f16x2(s[2 * kk + 1][2], s[2 * kk + 1][3]) : 0u;
      if (L != 1) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          uint32_t r[4];
          const int mat = lane >> 3;
          ldsm_x4_t(r, v16_base + swz16(kk * 16 + (mat & 1) * 8 + (lane & 7), hp * 8 + 2 * q + (mat >> 1)));
          mma16816(o[2 * q], pa, r[0], r[1]);
          mma16816(o[2 * q + 1], pa, r[2], r[3]);
        }
        continue;
      }
      const int kb = key0_w + kk * 16;
      const int ch = hp * 4 + (g >> 1), inb = (g & 1) * 8;
      uint2 r0 = *reinterpret_cast<const uint2*>(vb + swz(kb + 2 * t4, ch) + inb);
      uint2 r1 = *reinterpret_cast<const uint2*>(vb + swz(kb + 2 * t4 + 1, ch) + inb);
      uint2 r8 = *reinterpret_cast<const uint2*>(vb + swz(kb + 2 * t4 + 8, ch) + inb);
      uint2 r9 = *reinterpret_cast<const uint2*>(vb + swz(kb + 2 * t4 + 9, ch) + inb);
      uint32_t lo01[4] = {prmt(r0.x, r1.x, 0x5140), prmt(r0.x, r1.x, 0x7362),
                          prmt(r0.y, r1.y, 0x5140), prmt(r0.y, r1.y, 0x7362)};
      uint32_t lo89[4] = {prmt(r8.x, r9.x, 0x5140), prmt(r8.x, r9.x, 0x7362),
                          prmt(r8.y, r9.y, 0x5140), prmt(r8.y, r9.y, 0x7362)};
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        mma16816(o[2 * q], pa, fp8x2_to_f16x2(lo01[q] & 0xffff), fp8x2_to_f16x2(lo89[q] & 0xffff));
        mma16816(o[2 * q + 1], pa, fp8x2_to_f16x2(lo01[q] >> 16), fp8x2_to_f16x2(lo89[q] >> 16));
      }
    }
  };
  for (int i = 0; i < ntile; ++i) {
    const int tile = t_begin + i;
    cp_async_wait<NSTAGE - 2>();
    __syncthreads();
    if (i + NSTAGE - 1 < ntile) issue(tile + NSTAGE - 1, (i + NSTAGE - 1) % NSTAGE, pr[0]);
    cp_async_commit();
#pragma unroll
    for (int k = 0; k < NSTAGE - 1; ++k) pr[k] = pr[k + 1];
    pr[NSTAGE - 1] = page_of(tile + 2 * NSTAGE - 1);
    const int pos0 = base + tile * TN;
    process(sm.ring[i % NSTAGE], TN * ROWB, pos0, min(TN, seq - pos0), false);
  }
  ATTN_STAMP(2);
  if (L == 1 && owns_new && wsub == 0) process(&sm.new16[0][0], 16 * ROWB, seq, L, true);
  cp_async_wait<0>();
  __syncthreads();
  if (L != 1 && owns_new) {
    uint8_t* st = sm.ring[0];
    for (int i = tid; i < 2 * TN * ROWB / 16; i += NTHREADS) {
      const int r = (i / 8) % TN;
      if (r >= L) reinterpret_cast<uint4*>(st)[i] = make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int k = 0; k < NKV; ++k) {
      const int v = warp + 8 * k;
      if (v < 2 * L) {
        const int tok = v / 2, h2 = v % 2, byte = h2 * D + 2 * lane;
        const int off = swz(tok, byte >> 4) + (byte & 15);
        *reinterpret_cast<__nv_fp8x2_storage_t*>(st + off) = nk8[k];
        *reinterpret_cast<__nv_fp8x2_storage_t*>(st + TN * ROWB + off) = nv8[k];
      }
    }
    __syncthreads();
    process(st, TN * ROWB, seq, L, true);
    __syncthreads();
  }
  ATTN_STAMP(3);
  float* mo = reinterpret_cast<float*>(sm.ring);
  float* mml = mo + 8 * 16 * SD;
#pragma unroll
  for (int h = 0; h < ((L == 1) ? 1 : 2); ++h) {
    float lsum = l_r[h];
    lsum += __shfl_xor_sync(0xffffffffu, lsum, 1);
    lsum += __shfl_xor_sync(0xffffffffu, lsum, 2);
    const int r = g + 8 * h;
    if (t4 == 0) {
      mml[(warp * 16 + r) * 2] = m_r[h];
      mml[(warp * 16 + r) * 2 + 1] = lsum;
    }
    float* orow = &mo[(warp * 16 + r) * SD];
    if (L == 1) {
      float4* d4 = reinterpret_cast<float4*>(orow + 16 * t4);
      d4[0] = make_float4(o[0][2 * h], o[1][2 * h], o[2][2 * h], o[3][2 * h]);
      d4[1] = make_float4(o[4][2 * h], o[5][2 * h], o[6][2 * h], o[7][2 * h]);
      d4[2] = make_float4(o[0][2 * h + 1], o[1][2 * h + 1], o[2][2 * h + 1], o[3][2 * h + 1]);
      d4[3] = make_float4(o[4][2 * h + 1], o[5][2 * h + 1], o[6][2 * h + 1], o[7][2 * h + 1]);
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j)
        *reinterpret_cast<float2*>(orow + 8 * j + 2 * t4) = make_float2(o[j][2 * h], o[j][2 * h + 1]);
    }
  }
  __syncthreads();
  constexpr int ITEMS = ROWS * 8;
  auto epilogue = [&](int R, int c, float l, const float* ov, bool have_gate = false, uint4 gate_in = uint4(),
                      bool valid = true) {
    const int h2 = R / (8 * L), rr = R % (8 * L);
    const int tok = rr / G, qh = (kvh0 + h2) * G + rr % G;
    const int t = b * L + tok;
    const float inv = __fdividef(vscale, l);
    float a[8], ss = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) { a[j] = ov[j] * inv; ss += a[j] * a[j]; }
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float r = rsqrtf(ss * (1.0f / D) + RMS_EPS);
    const uint4 graw = have_gate ? gate_in
                               : *reinterpret_cast<const uint4*>(p.qkv + (size_t)t * p.qkv_stride + (p.hq + 2 * p.hkv) * D +
                                                                 qh * D + 8 * c);
    const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&graw);
    uint4 oraw;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&oraw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 gt = __bfloat1622float2(gb[j]);
      ob[j] = __floats2bfloat162_rn(__fdividef(a[2 * j] * r, 1.0f + __expf(-gt.x)),
                                    __fdividef(a[2 * j + 1] * r, 1.0f + __expf(-gt.y)));
    }
    if (valid) *reinterpret_cast<uint4*>(p.out + (size_t)t * (p.hq * D) + qh * D + 8 * c) = oraw;
  };
  auto merge_n = [&](auto slot, int n, int R, int c, float& m, float& l, float* ov, bool global) {
    m = -1e30f; l = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) ov[j] = 0.f;
    for (int s0 = 0; s0 < n; s0 += 8) {
      float2 ml[8];
      float4 oa[8], ob2[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        ml[k] = make_float2(-1e30f, 0.f);
        oa[k] = ob2[k] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (s0 + k < n) {
          const float* q = slot(s0 + k);
          if (global) {
            ml[k] = __ldcg(reinterpret_cast<const float2*>(q + ROWS * D + 2 * R));
            oa[k] = __ldcg(reinterpret_cast<const float4*>(q + R * D + 8 * c));
            ob2[k] = __ldcg(reinterpret_cast<const float4*>(q + R * D + 8 * c + 4));
          } else {
            ml[k] = *reinterpret_cast<const float2*>(q + ROWS * SD + 2 * R);
            oa[k] = *reinterpret_cast<const float4*>(q + R * SD + 8 * c);
            ob2[k] = *reinterpret_cast<const float4*>(q + R * SD + 8 * c + 4);
          }
        }
      }
      float mn = m;
#pragma unroll
      for (int k = 0; k < 8; ++k) mn = fmaxf(mn, ml[k].x);
      const float x = exp2f(m - mn);
      l *= x;
#pragma unroll
      for (int j = 0; j < 8; ++j) ov[j] *= x;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const float w = exp2f(ml[k].x - mn);
        l += w * ml[k].y;
        ov[0] += w * oa[k].x; ov[1] += w * oa[k].y; ov[2] += w * oa[k].z; ov[3] += w * oa[k].w;
        ov[4] += w * ob2[k].x; ov[5] += w * ob2[k].y; ov[6] += w * ob2[k].z; ov[7] += w * ob2[k].w;
      }
      m = mn;
    }
  };
  static_assert(L != 8 || 8 * 16 == ROWS, "L=8: mml follows mo directly");
  float* cpo = mo;
  if (push_mode) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  if (L == 1) {
    cpo = mml + 8 * 16 * 2;
    float* cpml = cpo + ROWS * SD;
    for (int it = tid; it < ITEMS; it += NTHREADS) {
      const int R = it >> 3, c = it & 7, h2 = R / 8, rr = R % 8;
      float m = -1e30f, l = 0.f, ov[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float mk[4], lk[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int w = h2 * 4 + k;
        mk[k] = mml[(w * 16 + rr) * 2];
        lk[k] = mml[(w * 16 + rr) * 2 + 1];
        m = fmaxf(m, mk[k]);
      }
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int w = h2 * 4 + k;
        const float4 a = *reinterpret_cast<const float4*>(&mo[(w * 16 + rr) * SD + 8 * c]);
        const float4 bq = *reinterpret_cast<const float4*>(&mo[(w * 16 + rr) * SD + 8 * c + 4]);
        const float y = exp2f(mk[k] - m);
        l += lk[k] * y;
        ov[0] += a.x * y; ov[1] += a.y * y; ov[2] += a.z * y; ov[3] += a.w * y;
        ov[4] += bq.x * y; ov[5] += bq.y * y; ov[6] += bq.z * y; ov[7] += bq.w * y;
      }
      float* dsto = cpo + R * SD + 8 * c;
      float* dstml = cpml + 2 * R;
      if (push_mode) {
        const int CL = CLp, RL = ROWS >> lcl, slot = (split & (CL - 1)) * RL + (R >> lcl), owner = R & (CL - 1);
        const uint32_t rbar = mapa_u32(smem_u32(&sm.rx_bar), owner);
        const uint32_t ro = mapa_u32(smem_u32(&sm.rx[slot * SD + 8 * c]), owner);
        st_async_v4(ro, make_float4(ov[0], ov[1], ov[2], ov[3]), rbar);
        st_async_v4(ro + 16, make_float4(ov[4], ov[5], ov[6], ov[7]), rbar);
        if (c == 0) st_async_v2(mapa_u32(smem_u32(&sm.rxml[2 * slot]), owner), make_float2(m, l), rbar);
        continue;
      }
      *reinterpret_cast<float4*>(dsto) = make_float4(ov[0], ov[1], ov[2], ov[3]);
      *reinterpret_cast<float4*>(dsto + 4) = make_float4(ov[4], ov[5], ov[6], ov[7]);
      if (c == 0) *reinterpret_cast<float2*>(dstml) = make_float2(m, l);
    }
  }
  ATTN_STAMP(4);
  const float* cpml = cpo + ROWS * SD;
  if (nsplit == 1) {
    __syncthreads();
    for (int it = tid; it < ITEMS; it += NTHREADS) {
      const int R = it >> 3, c = it & 7;
      const float4 a = *reinterpret_cast<const float4*>(cpo + R * SD + 8 * c);
      const float4 bq = *reinterpret_cast<const float4*>(cpo + R * SD + 8 * c + 4);
      const float ov[8] = {a.x, a.y, a.z, a.w, bq.x, bq.y, bq.z, bq.w};
      epilogue(R, c, cpml[2 * R + 1], ov);
    }
    return;
  }
  if (p.cluster) {
    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();
    const int CL = p.cluster, rank = (int)cluster.block_rank();
    const int ncl = nsplit >> lcl, clus = split >> lcl;
    const size_t per = (size_t)ROWS * (D + 2);
    float* gslots = p.ws + (size_t)bp * ncl * per;
    if (L == 1) {
      {
        const uint32_t bar = smem_u32(&sm.rx_bar);
        uint32_t done = 0;
        while (!done) {
          asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n selp.u32 %0, 1, 0, p;\n}"
                       : "=r"(done) : "r"(bar) : "memory");
        }
      }
      ATTN_STAMP(6);
      const int RL = ROWS >> lcl;
      auto local_merge = [&](auto clc) {
        constexpr int CLT = decltype(clc)::value;
        constexpr int RLT = ROWS / CLT, NI = RLT * 8, GS = NI >= 32 ? 1 : 32 / NI, PER = CLT / GS;
        constexpr int DPL = 8 / GS;
        for (int base_it = warp * 32; base_it < (NI >= 32 ? NI : 32); base_it += NTHREADS) {
          const int lane_item = (NI >= 32) ? (base_it + lane) : (lane % NI);
          const int grp = (NI >= 32) ? 0 : (lane / NI);
          const bool live = lane_item < NI;
          const int it = live ? lane_item : 0;
          const int rl = it >> 3, c = it & 7, R = rl * CLT + rank;
          float2 ml[PER];
          float m = -1e30f;
#pragma unroll
          for (int k = 0; k < PER; ++k) {
            ml[k] = *reinterpret_cast<const float2*>(&sm.rxml[2 * ((grp * PER + k) * RLT + rl)]);
            m = fmaxf(m, ml[k].x);
          }
          float l = 0.f, ov[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
          for (int k = 0; k < PER; ++k) {
            const int slot = (grp * PER + k) * RLT + rl;
            const float4 a = *reinterpret_cast<const float4*>(&sm.rx[slot * SD + 8 * c]);
            const float4 bq = *reinterpret_cast<const float4*>(&sm.rx[slot * SD + 8 * c + 4]);
            const float y = exp2f(ml[k].x - m);
            l += ml[k].y * y;
            ov[0] += a.x * y; ov[1] += a.y * y; ov[2] += a.z * y; ov[3] += a.w * y;
            ov[4] += bq.x * y; ov[5] += bq.y * y; ov[6] += bq.z * y; ov[7] += bq.w * y;
          }
#pragma unroll
          for (int o = NI; o < 32; o <<= 1) {
            const float mo2 = __shfl_xor_sync(0xffffffffu, m, o), lo2 = __shfl_xor_sync(0xffffffffu, l, o);
            const float mn = fmaxf(m, mo2), x = exp2f(m - mn), y = exp2f(mo2 - mn);
            l = l * x + lo2 * y;
#pragma unroll
            for (int j = 0; j < 8; ++j) ov[j] = ov[j] * x + __shfl_xor_sync(0xffffffffu, ov[j], o) * y;
            m = mn;
          }
          ATTN_STAMP(5);
          if (ncl == 1) {
            if (GS == 1) {
              epilogue(R, c, l, ov, gate_pre, gpre, live);
            } else {
              const float inv = __fdividef(vscale, l);
              float a2[DPL], ss = 0.f;
#pragma unroll
              for (int j = 0; j < DPL; ++j) { a2[j] = ov[grp * DPL + j] * inv; ss += a2[j] * a2[j]; }
              ss += __shfl_xor_sync(0xffffffffu, ss, 1);
              ss += __shfl_xor_sync(0xffffffffu, ss, 2);
              ss += __shfl_xor_sync(0xffffffffu, ss, 4);
#pragma unroll
              for (int o = NI; o < 32; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
              const float r = rsqrtf(ss * (1.0f / D) + RMS_EPS);
              const int h2 = R / (8 * L), rr = R % (8 * L);
              const int tok = rr / G, qh = (kvh0 + h2) * G + rr % G, t = b * L + tok;
              uint4 graw = gpre;
              if (!gate_pre)
                graw = *reinterpret_cast<const uint4*>(p.qkv + (size_t)t * p.qkv_stride + (p.hq + 2 * p.hkv) * D + qh * D + 8 * c);
              const __nv_bfloat16* gb = reinterpret_cast<const __nv_bfloat16*>(&graw);
              __nv_bfloat162 outv[DPL / 2];
#pragma unroll
              for (int j = 0; j < DPL / 2; ++j) {
                const float g0 = __bfloat162float(gb[grp * DPL + 2 * j]), g1 = __bfloat162float(gb[grp * DPL + 2 * j + 1]);
                outv[j] = __floats2bfloat162_rn(__fdividef(a2[2 * j] * r, 1.0f + __expf(-g0)),
                                                __fdividef(a2[2 * j + 1] * r, 1.0f + __expf(-g1)));
              }
              __nv_bfloat16* op = p.out + (size_t)t * (p.hq * D) + qh * D + 8 * c + grp * DPL;
              if (live) {
                if (DPL == 2) *reinterpret_cast<__nv_bfloat162*>(op) = outv[0];
                else *reinterpret_cast<uint2*>(op) = *reinterpret_cast<const uint2*>(outv);
              }
            }
          } else if (live && grp == 0) {
            float* dst = gslots + (size_t)clus * per;
            *reinterpret_cast<float4*>(dst + R * D + 8 * c) = make_float4(ov[0], ov[1], ov[2], ov[3]);
            *reinterpret_cast<float4*>(dst + R * D + 8 * c + 4) = make_float4(ov[4], ov[5], ov[6], ov[7]);
            if (c == 0) *reinterpret_cast<float2*>(dst + ROWS * D + 2 * R) = make_float2(m, l);
          }
        }
      };
      switch (CL) {
        case 2: local_merge(std::integral_constant<int, 2>()); break;
        case 4: local_merge(std::integral_constant<int, 4>()); break;
        case 8: local_merge(std::integral_constant<int, 8>()); break;
        default: local_merge(std::integral_constant<int, 16>()); break;
      }
      ATTN_STAMP(7);
      if (ncl == 1) return;
      __syncthreads();
      if (tid == 0) {
        int* tk = p.tickets + (size_t)bp * (1 + ticket_slots(nsplit)) + 1 + rank;
        const int prev = atom_add_acq_rel_gpu(tk, 1);
        sm.last_flag = (prev == ncl - 1);
        if (sm.last_flag) *tk = 0;
      }
      __syncthreads();
      ATTN_STAMP(4);
      if (!sm.last_flag) return;
      {
        const int item = tid >> 4, sg = tid & 15;
        const bool live = item < RL * 8;
        const int R = (live ? (item >> 3) : 0) * CL + rank, c = item & 7;
        float m2 = -1e30f, l2 = 0.f, ov2[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float2 mlk[2];
        float4 oa[2], ob[2];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          const int sl = sg + 16 * k;
          const bool v = live && sl < ncl;
          const float* q = gslots + (size_t)(v ? sl : 0) * per;
          mlk[k] = v ? __ldcg(reinterpret_cast<const float2*>(q + ROWS * D + 2 * R)) : make_float2(-1e30f, 0.f);
          oa[k] = v ? __ldcg(reinterpret_cast<const float4*>(q + R * D + 8 * c)) : make_float4(0.f, 0.f, 0.f, 0.f);
          ob[k] = v ? __ldcg(reinterpret_cast<const float4*>(q + R * D + 8 * c + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          const float mn = fmaxf(m2, mlk[k].x), x = exp2f(m2 - mn), y = exp2f(mlk[k].x - mn);
          l2 = l2 * x + mlk[k].y * y;
          ov2[0] = ov2[0] * x + oa[k].x * y; ov2[1] = ov2[1] * x + oa[k].y * y;
          ov2[2] = ov2[2] * x + oa[k].z * y; ov2[3] = ov2[3] * x + oa[k].w * y;
          ov2[4] = ov2[4] * x + ob[k].x * y; ov2[5] = ov2[5] * x + ob[k].y * y;
          ov2[6] = ov2[6] * x + ob[k].z * y; ov2[7] = ov2[7] * x + ob[k].w * y;
          m2 = mn;
        }
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) {
          const float mo2 = __shfl_xor_sync(0xffffffffu, m2, o), lo2 = __shfl_xor_sync(0xffffffffu, l2, o);
          const float mn = fmaxf(m2, mo2), x = exp2f(m2 - mn), y = exp2f(mo2 - mn);
          l2 = l2 * x + lo2 * y;
#pragma unroll
          for (int j = 0; j < 8; ++j) ov2[j] = ov2[j] * x + __shfl_xor_sync(0xffffffffu, ov2[j], o) * y;
          m2 = mn;
        }
        float* stage_o = reinterpret_cast<float*>(sm.ring[NSTAGE - 1]);
        if (live && sg == 0) {
#pragma unroll
          for (int j = 0; j < 8; ++j) stage_o[item * 9 + j] = ov2[j];
          stage_o[item * 9 + 8] = l2;
        }
        __syncthreads();
        if (tid < 32) {
          const bool valid = tid < RL * 8;
          const int it2 = valid ? tid : 0;
          float ov3[8];
#pragma unroll
          for (int j = 0; j < 8; ++j) ov3[j] = stage_o[it2 * 9 + j];
          epilogue((it2 >> 3) * CL + rank, it2 & 7, stage_o[it2 * 9 + 8], ov3, false, uint4(), valid);
        }
        ATTN_STAMP(3);
      }
      return;
    }
    cluster.sync();
    ATTN_STAMP(6);
    for (int it = tid; it < (((ITEMS >> lcl) + 31) & ~31); it += NTHREADS) {
      const bool valid = it < (ITEMS >> lcl);
      const int R = (valid ? (it >> 3) : 0) * CL + rank, c = it & 7;
      float m, l, ov[8];
      merge_n([&](int k) { return cluster.map_shared_rank(cpo, k); }, CL, R, c, m, l, ov, false);
      epilogue(R, c, l, ov, gate_pre, gpre, valid);
    }
    ATTN_STAMP(7);
    cluster.sync();
    ATTN_STAMP(5);
    return;
  }
  const size_t per = (size_t)ROWS * (D + 2);
  const int ng = ngroups_of(nsplit);
  float* ws1 = p.ws;
  float* ws2 = p.ws + (size_t)npairs * p.batch * nsplit * per;
  {
    __syncthreads();
    float* dst = ws1 + ((size_t)bp * nsplit + split) * per;
    for (int i = tid; i < ROWS * D / 4; i += NTHREADS)
      reinterpret_cast<float4*>(dst)[i] = *reinterpret_cast<const float4*>(cpo + (i / (D / 4)) * SD + (i % (D / 4)) * 4);
    for (int i = tid; i < ROWS * 2; i += NTHREADS) dst[ROWS * D + i] = cpml[i];
  }
  const int grp = split / GROUP;
  const int g_lo = grp * GROUP, g_hi = min(g_lo + GROUP, nsplit);
  int* tk1 = p.tickets + (size_t)bp * (1 + ticket_slots(nsplit)) + 1 + grp;
  int* tk2 = p.tickets + (size_t)bp * (1 + ticket_slots(nsplit));
  __syncthreads();
  if (tid == 0) {
    const int prev = atom_add_acq_rel_gpu(tk1, 1);
    sm.last_flag = (prev == g_hi - g_lo - 1);
    if (sm.last_flag) *tk1 = 0;
  }
  __syncthreads();
  ATTN_STAMP(5);
  if (!sm.last_flag) return;
  const float* src1 = ws1 + ((size_t)bp * nsplit + g_lo) * per;
  if (ng == 1) {
    for (int it = tid; it < ITEMS; it += NTHREADS) {
      float m, l, ov[8];
      merge_n([&](int k) { return src1 + (size_t)k * per; }, g_hi - g_lo, it >> 3, it & 7, m, l, ov, true);
      epilogue(it >> 3, it & 7, l, ov);
    }
    ATTN_STAMP(6);
    return;
  }
  {
    float* dst = ws2 + ((size_t)bp * ng + grp) * per;
    for (int it = tid; it < ITEMS; it += NTHREADS) {
      const int R = it >> 3, c = it & 7;
      float m, l, ov[8];
      merge_n([&](int k) { return src1 + (size_t)k * per; }, g_hi - g_lo, R, c, m, l, ov, true);
      *reinterpret_cast<float4*>(dst + R * D + 8 * c) = make_float4(ov[0], ov[1], ov[2], ov[3]);
      *reinterpret_cast<float4*>(dst + R * D + 8 * c + 4) = make_float4(ov[4], ov[5], ov[6], ov[7]);
      if (c == 0) *reinterpret_cast<float2*>(dst + ROWS * D + 2 * R) = make_float2(m, l);
    }
  }
  __syncthreads();
  if (tid == 0) {
    const int prev = atom_add_acq_rel_gpu(tk2, 1);
    sm.last_flag = (prev == ng - 1);
    if (sm.last_flag) *tk2 = 0;
  }
  __syncthreads();
  if (!sm.last_flag) return;
  const float* src2 = ws2 + (size_t)bp * ng * per;
  for (int it = tid; it < ITEMS; it += NTHREADS) {
    float m, l, ov[8];
    merge_n([&](int k) { return src2 + (size_t)k * per; }, ng, it >> 3, it & 7, m, l, ov, true);
    epilogue(it >> 3, it & 7, l, ov);
  }
  ATTN_STAMP(7);
}
namespace q1 {
constexpr int KT = 16;
constexpr int RW = D + 4;
constexpr int NR = 2 * G;
constexpr int SMAX = 4;
constexpr int NFMAX = 16;
constexpr float NEG = -1e30f;
enum { MODE_SLIDE = 1000, MODE_SPLIT = 1500, MODE_PAIR = 1700, MODE_FSPLIT = 1800, MODE_FULL = 2000 };
__device__ __forceinline__ uint32_t movm_t(uint32_t x) {
  uint32_t y;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x));
  return y;
}
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ void cp_wait_dyn(int n) {
  if (n <= 0) cp_async_wait<0>();
  else if (n == 1) cp_async_wait<1>();
  else if (n == 2) cp_async_wait<2>();
  else cp_async_wait<3>();
}
__device__ __forceinline__ uint32_t fp8x2(float a, float b) {
  return __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}
#define Q1_FS_LAYOUT 2

#define Q1_MUTANT 0

#define Q1_SLIDE_PREP_FIRST 0
#define Q1_FULL_PREP_FIRST 0
#define Q1_PRO 0
__device__ __forceinline__ void stamp(const AttnParams& p, int k) {
  if (p.probe != nullptr && threadIdx.x == 0) {
    const size_t c = (size_t)(blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
    p.probe[c * 16 + k] = gtimer();
    unsigned long long ck = clock64();
    if (k == 0) {
      uint32_t sm;
      asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
      ck = (ck & 0xffffffffffffull) | ((unsigned long long)sm << 48);
    }
    p.probe[c * 16 + 8 + k] = ck;
  }
}
__device__ __forceinline__ const __nv_bfloat16* gate_ptr(const AttnParams& p, int b, int qh) {
  return p.qkv + (size_t)b * p.qkv_stride + (p.hq + 2 * p.hkv) * D + qh * D;
}
__device__ __forceinline__ float2 rope_cs(const AttnParams& p, int lane, int64_t pos) {
  float sn, cs;
  sincosf((float)pos * p.inv_freq[lane], &sn, &cs);
  return make_float2(cs, sn);
}
struct HS {
  uint32_t q[8];
  float m[2], l[2];
  float o[4][4];
};
__device__ __forceinline__ void hs_init(HS& s) {
  s.m[0] = s.m[1] = NEG;
  s.l[0] = s.l[1] = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) s.o[i][0] = s.o[i][1] = s.o[i][2] = s.o[i][3] = 0.f;
}
__device__ __forceinline__ void head_step(HS& s, uint4 kg, uint4 k8, uint2 r0, uint2 r1, uint2 r8, uint2 r9, int nvalid,
                                          int lane) {
  const int g = lane >> 2;
  const uint32_t wg[4] = {kg.x, kg.y, kg.z, kg.w}, w8[4] = {k8.x, k8.y, k8.z, k8.w};
  float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const uint32_t a[4] = {fp8x2_to_f16x2(wg[ks] & 0xffff), fp8x2_to_f16x2(w8[ks] & 0xffff),
                           fp8x2_to_f16x2(wg[ks] >> 16), fp8x2_to_f16x2(w8[ks] >> 16)};
    mma16816(c, a, s.q[2 * ks], s.q[2 * ks + 1]);
  }
  if (nvalid < KT) {
    if (g >= nvalid) c[0] = c[1] = -INFINITY;
    if (g + 8 >= nvalid) c[2] = c[3] = -INFINITY;
  }
  float mx0 = fmaxf(c[0], c[2]), mx1 = fmaxf(c[1], c[3]);
#pragma unroll
  for (int o = 4; o < 32; o <<= 1) {
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o));
  }
  const float mn0 = fmaxf(s.m[0], mx0), mn1 = fmaxf(s.m[1], mx1);
  const float al0 = ex2(s.m[0] - mn0), al1 = ex2(s.m[1] - mn1);
  s.m[0] = mn0;
  s.m[1] = mn1;
  const float e0 = ex2(c[0] - mn0), e1 = ex2(c[1] - mn1), e2 = ex2(c[2] - mn0), e3 = ex2(c[3] - mn1);
  s.l[0] = s.l[0] * al0 + (e0 + e2);
  s.l[1] = s.l[1] * al1 + (e1 + e3);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    s.o[i][0] *= al0; s.o[i][1] *= al1; s.o[i][2] *= al0; s.o[i][3] *= al1;
  }
  const uint32_t b0 = movm_t(pack_f16x2(e0, e1)), b1 = movm_t(pack_f16x2(e2, e3));
  const uint32_t v01[4] = {prmt(r0.x, r1.x, 0x5140), prmt(r0.x, r1.x, 0x7362), prmt(r0.y, r1.y, 0x5140),
                           prmt(r0.y, r1.y, 0x7362)};
  const uint32_t v89[4] = {prmt(r8.x, r9.x, 0x5140), prmt(r8.x, r9.x, 0x7362), prmt(r8.y, r9.y, 0x5140),
                           prmt(r8.y, r9.y, 0x7362)};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t a[4] = {fp8x2_to_f16x2(v01[i] & 0xffff), fp8x2_to_f16x2(v01[i] >> 16),
                           fp8x2_to_f16x2(v89[i] & 0xffff), fp8x2_to_f16x2(v89[i] >> 16)};
    mma16816(s.o[i], a, b0, b1);
  }
}
__device__ __forceinline__ void q_math(HS& s, uint4 qa, uint4 qb, bool rope, float2 csl, float scale, int lane) {
  const int t = lane & 3;
  float x[16];
  const uint32_t w[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[k]));
    x[2 * k] = f.x;
    x[2 * k + 1] = f.y;
  }
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < 16; ++k) ss += x[k] * x[k];
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  const float rn = rsqrtf(ss * (1.0f / D) + RMS_EPS) * scale;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    float e = x[2 * k] * rn, o = x[2 * k + 1] * rn;
    const float c = __shfl_sync(0xffffffffu, csl.x, 8 * t + k), sn = __shfl_sync(0xffffffffu, csl.y, 8 * t + k);
    if (rope) {
      const float e2 = e * c - o * sn;
      o = e * sn + o * c;
      e = e2;
    }
    s.q[k] = pack_f16x2(e, o);
  }
}
__device__ __forceinline__ void hs_store(HS& s, float* wp, int lane) {
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    float l = s.l[e];
    l += __shfl_xor_sync(0xffffffffu, l, 4);
    l += __shfl_xor_sync(0xffffffffu, l, 8);
    l += __shfl_xor_sync(0xffffffffu, l, 16);
    float* row = wp + (2 * t + e) * RW;
    reinterpret_cast<float4*>(row + 8 * g)[0] = make_float4(s.o[0][e], s.o[0][2 + e], s.o[1][e], s.o[1][2 + e]);
    reinterpret_cast<float4*>(row + 8 * g)[1] = make_float4(s.o[2][e], s.o[2][2 + e], s.o[3][e], s.o[3][2 + e]);
    if (g == 0) *reinterpret_cast<float2*>(row + D) = make_float2(s.m[e], l);
  }
}
__device__ __forceinline__ void merge_into(float& m, float& l, float4& o, float m2, float l2, float4 o2) {
  const float mn = fmaxf(m, m2), x = ex2(m - mn), y = ex2(m2 - mn);
  l = l * x + l2 * y;
  o.x = o.x * x + o2.x * y; o.y = o.y * x + o2.y * y; o.z = o.z * x + o2.z * y; o.w = o.w * x + o2.w * y;
  m = mn;
}
__device__ __forceinline__ void epi4(const AttnParams& p, int b, int qh, int c4, float l, float4 o, uint2 graw,
                                     float vscale, bool valid) {
  const float inv = __fdividef(vscale, l);
  const float a0 = o.x * inv, a1 = o.y * inv, a2 = o.z * inv, a3 = o.w * inv;
  float ss = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
#pragma unroll
  for (int k = 1; k < 16; k <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
  const float r = rsqrtf(ss * (1.0f / D) + RMS_EPS);
  const float2 g01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.x));
  const float2 g23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.y));
  __nv_bfloat162 o01 = __floats2bfloat162_rn(__fdividef(a0 * r, 1.0f + __expf(-g01.x)), __fdividef(a1 * r, 1.0f + __expf(-g01.y)));
  __nv_bfloat162 o23 = __floats2bfloat162_rn(__fdividef(a2 * r, 1.0f + __expf(-g23.x)), __fdividef(a3 * r, 1.0f + __expf(-g23.y)));
  uint2 out;
  out.x = *reinterpret_cast<uint32_t*>(&o01);
  out.y = *reinterpret_cast<uint32_t*>(&o23);
  if (valid) *reinterpret_cast<uint2*>(p.out + (size_t)b * (p.hq * D) + qh * D + 4 * c4) = out;
}
__device__ __forceinline__ void merge_slots(const float* row0, int stride, int n, int c4, float& m, float& l, float4& o) {
  m = NEG;
  for (int k = 0; k < n; ++k) m = fmaxf(m, __ldcg(row0 + k * stride + D));
  l = 0.f;
  o = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int k = 0; k < n; ++k) {
    const float* row = row0 + k * stride;
    const float y = ex2(__ldcg(row + D) - m);
    const float4 a = __ldcg(reinterpret_cast<const float4*>(row + 4 * c4));
    l += y * __ldcg(row + D + 1);
    o.x += y * a.x; o.y += y * a.y; o.z += y * a.z; o.w += y * a.w;
  }
}
constexpr int STILE = KT * D;
constexpr int SSTAGE = 2 * STILE;
__device__ __forceinline__ int svoff(int r, int c) {
  return (r >> 1) * 128 + (((((r & 1) << 2) + c) ^ (((r >> 1) & 3) << 1)) << 4);
}
struct SGeom {
  int lkpc, kpw, S;
};
template <int NW>
__host__ __device__ inline SGeom slide_geom(int window, int lcl) {
  SGeom gm;
  int lk = 4;
  while ((1 << (lk + lcl)) < window) ++lk;
  gm.lkpc = lk;
  const int kpw = ((1 << lk) + NW - 1) / NW;
  gm.kpw = (kpw + KT - 1) / KT * KT;
  const int mt = gm.kpw / KT;
  gm.S = mt < SMAX ? mt : SMAX;
  return gm;
}
template <int NW>
__host__ __device__ inline size_t slide_smem(int window, int CL) {
  int lcl = 0;
  while ((1 << lcl) < CL) ++lcl;
  const SGeom gm = slide_geom<NW>(window, lcl);
  const int CLR = CL < G ? CL : G, RL = G / CLR;
  return (size_t)NW * gm.S * SSTAGE + (size_t)NW * G * RW * 4 + (size_t)CL * RL * RW * 4 + G * D * 2 + 64;
}
template <int NW>
__global__ void __launch_bounds__(NW * 32, 1) slide_kernel(AttnParams p) {
  extern __shared__ __align__(128) uint8_t smem[];
  asm volatile("griddepcontrol.launch_dependents;");
  stamp(p, 0);
  const int CL = gridDim.x, rank = blockIdx.x, kvh = blockIdx.y, b = blockIdx.z;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const bool split = p.cluster >= MODE_SPLIT;
  const int seq = p.seq_lens[b];



  const float kscale = *p.k_scale, vscale = *p.v_scale;
  const int lcl = 31 - __clz(CL);
  const int CLR = CL < G ? CL : G, lclr = 31 - __clz(CLR), RL = G >> lclr;
  const SGeom gw = slide_geom<NW>(p.window, lcl);
  const int S = gw.S;
  uint8_t* ring = smem + (size_t)warp * S * SSTAGE;
  float* wp = reinterpret_cast<float*>(smem + (size_t)NW * S * SSTAGE);
  float* rx = wp + NW * G * RW;
  uint64_t* bar = reinterpret_cast<uint64_t*>(rx + CL * RL * RW);
  __half* qs16 = reinterpret_cast<__half*>(reinterpret_cast<uint8_t*>(bar) + 64);
  static_assert(NW == G, "slide kernel: one Q row per warp");
  const bool owner = !split && rank < CLR;
  if (CL > 1 && owner && tid == 0) {
    const uint32_t ba = smem_u32(bar);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(ba));
    asm volatile("fence.mbarrier_init.release.cluster;");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(ba), "r"(CL * RL * (D + 2) * 4));
  }
  if (CL > 1 && !split) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  const __nv_bfloat16* qrow = p.qkv + (size_t)b * p.qkv_stride;
  const int eit = tid, ejj = eit >> 4, e4 = eit & 15;
  const bool eown = owner && eit < RL * 16;
  const int eqh = kvh * G + rank + CLR * ejj;
  uint32_t qrw = 0;
  uint4 graw8 = make_uint4(0, 0, 0, 0);
  uint32_t nkr = 0, nvr = 0;
  int64_t pos = 0, loc = 0;
  uint2 graw = make_uint2(0, 0);
  auto qkv_loads = [&]() {
    qrw = *reinterpret_cast<const uint32_t*>(qrow + (kvh * G + warp) * D + 2 * lane);
    if (CL > 1 && owner && warp < RL)
      graw8 = *reinterpret_cast<const uint4*>(gate_ptr(p, b, kvh * G + rank + CLR * warp) + 8 * (lane & 7));
    nkr = *reinterpret_cast<const uint32_t*>(qrow + (p.hq + kvh) * D + 2 * lane);
    nvr = *reinterpret_cast<const uint32_t*>(qrow + (p.hq + p.hkv + kvh) * D + 2 * lane);




    pos = p.positions[b];
    loc = p.cache_loc[b];

    if (CL == 1 && eown) graw = *reinterpret_cast<const uint2*>(gate_ptr(p, b, eqh) + 4 * e4);
    if (split && tid < G * 16)
      graw = *reinterpret_cast<const uint2*>(gate_ptr(p, b, kvh * G + (tid >> 4)) + 4 * (tid & 15));
  };

  if (!p.pdl) qkv_loads();



  const int pshift = 31 - __clz(p.page_size), pmask = p.page_size - 1;
  const int base = max(0, seq - (p.window - 1)), span = seq - base, nkeys = span + 1;
  const int c0 = min(rank << gw.lkpc, nkeys), c1 = min(c0 + (1 << gw.lkpc), nkeys);
  const int k0 = min(c0 + warp * gw.kpw, c1), k1 = min(k0 + gw.kpw, c1);
  const int mt = (k1 - k0 + KT - 1) >> 4;
  const int32_t* pt = p.page_table + (size_t)b * p.pt_stride;
  auto pages = [&](int (&pe)[2], int tile) {
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int kk = k0 + tile * KT + (lane >> 2) + 8 * q;
      pe[q] = (kk < k1 && kk < span) ? __ldg(pt + ((base + kk) >> pshift)) : -1;
    }
  };
  const uint32_t rs = (uint32_t)p.hkv * D;
  const uint8_t* kb = p.k_cache + kvh * D + (lane & 3) * 16;
  const uint8_t* vb = p.v_cache + kvh * D + (lane & 3) * 16;
  const uint32_t ring0 = smem_u32(ring);
  auto issue = [&](int slot, const int (&pe)[2], int tile) {
    const uint32_t st = ring0 + slot * SSTAGE;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int jr = (lane >> 2) + 8 * q, kk = k0 + tile * KT + jr;
      if (kk == span && kk < k1) continue;
      const bool v = pe[q] >= 0;
      const uint32_t row = v ? (((uint32_t)pe[q] << pshift) + ((base + kk) & pmask)) : 0u;
      const size_t off = (size_t)row * rs;
      cp_async16(st + jr * D + (lane & 3) * 16, kb + off, v);
      cp_async16(st + STILE + svoff(jr, lane & 3), vb + off, v);
    }
  };
  int pe[SMAX][2];
#pragma unroll
  for (int i = 0; i < SMAX; ++i)
    if (i < S) pages(pe[i], i);
  const bool rope = p.rope_theta != 0.0f;



  HS s;
  hs_init(s);
  const bool own_new = span >= k0 && span < k1;
  const int tnew = (span - k0) >> 4, jnew = (span - k0) & (KT - 1);
  uint32_t nk8 = 0, nv8 = 0;
  const int prep_pass = (p.pdl || !Q1_SLIDE_PREP_FIRST) ? 1 : 0;
  for (int pass = 0; pass < 2; ++pass) {
    if (pass == prep_pass) {

      if (pass == 1 && p.pdl) qkv_loads();




      const float2 csl = rope ? rope_cs(p, lane, pos) : make_float2(1.f, 0.f);

      {
        const float2 x = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qrw));
        const float rn = rsqrtf(warp_sum(x.x * x.x + x.y * x.y) * (1.0f / D) + RMS_EPS) * (p.qk_scale * p.sm_scale * LOG2E * kscale);
        float e = x.x * rn, o2 = x.y * rn;
        if (rope) {
          const float e2 = e * csl.x - o2 * csl.y;
          o2 = e * csl.y + o2 * csl.x;
          e = e2;
        }
        *reinterpret_cast<uint32_t*>(qs16 + warp * D + 2 * lane) = pack_f16x2(e, o2);
      }
      if (own_new) {
        const float2 kf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nkr));
        const float2 vf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nvr));
        const float rn = rsqrtf(warp_sum(kf.x * kf.x + kf.y * kf.y) * (1.0f / D) + RMS_EPS);
        float x0 = kf.x * rn, x1 = kf.y * rn;
        if (rope) {
          const float y0 = x0 * csl.x - x1 * csl.y;
          x1 = x0 * csl.y + x1 * csl.x;
          x0 = y0;
        }
        const float ik = __frcp_rn(kscale), iv = __frcp_rn(vscale);
        nk8 = fp8x2(x0 * ik, x1 * ik);
        nv8 = fp8x2(vf.x * iv, vf.y * iv);
        const size_t off = (size_t)loc * rs + kvh * D + 2 * lane;
        *reinterpret_cast<uint16_t*>(p.k_cache + off) = (uint16_t)nk8;
        *reinterpret_cast<uint16_t*>(p.v_cache + off) = (uint16_t)nv8;
      }
    }
    if (pass == 0) {
#pragma unroll
      for (int i = 0; i < SMAX; ++i) {
        if (i < S) {
          if (i < mt) issue(i, pe[i], i);
          cp_async_commit();
        }
      }
      stamp(p, 1);
      asm volatile("griddepcontrol.wait;" ::: "memory");
    }
  }
  __syncthreads();
  {
    const uint4 f0 = *reinterpret_cast<const uint4*>(qs16 + g * D + 16 * t);
    const uint4 f1 = *reinterpret_cast<const uint4*>(qs16 + g * D + 16 * t + 8);
    s.q[0] = f0.x; s.q[1] = f0.y; s.q[2] = f0.z; s.q[3] = f0.w; s.q[4] = f1.x; s.q[5] = f1.y; s.q[6] = f1.z; s.q[7] = f1.w;
  }
  auto new_to_smem = [&](int slot) {
    uint8_t* st = ring + slot * SSTAGE;
    *reinterpret_cast<uint16_t*>(st + jnew * D + 2 * lane) = (uint16_t)nk8;
    *reinterpret_cast<uint16_t*>(st + STILE + svoff(jnew, lane >> 3) + 2 * (lane & 7)) = (uint16_t)nv8;
  };
  if (own_new && tnew < S) new_to_smem(tnew);
  int pn[2];
  if (mt > S) pages(pn, S);
  stamp(p, 5);
  for (int i = 0; i < mt; ++i) {
    cp_wait_dyn(S - 1);
    __syncwarp();
    if (i == 0) stamp(p, 6);
    const int slot = i % S;
    const uint8_t* kt = ring + slot * SSTAGE;
    const uint8_t* vt = kt + STILE;
    const int ch = g >> 1, inb = (g & 1) * 8;
    head_step(s, *reinterpret_cast<const uint4*>(kt + g * D + 16 * t), *reinterpret_cast<const uint4*>(kt + (g + 8) * D + 16 * t),
              *reinterpret_cast<const uint2*>(vt + svoff(2 * t, ch) + inb), *reinterpret_cast<const uint2*>(vt + svoff(2 * t + 1, ch) + inb),
              *reinterpret_cast<const uint2*>(vt + svoff(2 * t + 8, ch) + inb), *reinterpret_cast<const uint2*>(vt + svoff(2 * t + 9, ch) + inb),
              min(KT, k1 - k0 - i * KT), lane);
    __syncwarp();
    if (i + S < mt) {
      issue(slot, pn, i + S);
      if (own_new && tnew == i + S) new_to_smem(slot);
      if (i + S + 1 < mt) pages(pn, i + S + 1);
    }
    cp_async_commit();
  }
  stamp(p, 2);
  hs_store(s, wp + warp * G * RW, lane);
  __syncthreads();
  float cm = NEG, clv = 0.f;
  float4 co = make_float4(0.f, 0.f, 0.f, 0.f);
  const int R = tid >> 4, c4 = tid & 15;
  if (tid < G * 16) {
#pragma unroll
    for (int w = 0; w < NW; ++w) cm = fmaxf(cm, wp[(w * G + R) * RW + D]);
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float* row = wp + (w * G + R) * RW;
      const float y = ex2(row[D] - cm);
      const float4 a = *reinterpret_cast<const float4*>(row + 4 * c4);
      clv += y * row[D + 1];
      co.x += y * a.x; co.y += y * a.y; co.z += y * a.z; co.w += y * a.w;
    }
  }
  if (CL == 1) {
    if (tid < G * 16) epi4(p, b, kvh * G + R, c4, clv, co, graw, vscale, true);
    return;
  }
  if (split) {
    __shared__ int s_last;
    float* slots = p.ws + (size_t)(b * p.hkv + kvh) * CL * G * RW;
    if (tid < G * 16) {
      float* row = slots + (rank * G + R) * RW;
      __stcg(reinterpret_cast<float4*>(row + 4 * c4), co);
      if (c4 == 0) __stcg(reinterpret_cast<float2*>(row + D), make_float2(cm, clv));
    }
    __syncthreads();
    if (tid == 0) {
      int* tk = p.tickets + b * p.hkv + kvh;
      int prev;
      asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], 1;" : "=r"(prev) : "l"(tk) : "memory");
      if (prev == CL - 1 && Q1_MUTANT != 4) *tk = 0;
      s_last = Q1_MUTANT == 5 ? rank == 0 : prev == CL - 1;
    }
    __syncthreads();
    stamp(p, 3);
    if (!s_last || tid >= G * 16) return;
    float l, m;
    float4 o;
    merge_slots(slots + R * RW, G * RW, CL, c4, m, l, o);
    epi4(p, b, kvh * G + R, c4, l, o, graw, vscale, true);
    stamp(p, 4);
    return;
  }
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  if (tid < G * 16) {
    const int own = R & (CLR - 1), sl = rank * RL + (R >> lclr);
    const uint32_t rbar = mapa_u32(smem_u32(bar), own);
    const uint32_t ro = mapa_u32(smem_u32(rx + sl * RW + 4 * c4), own);
    st_async_v4(ro, co, rbar);
    if (c4 == 0) st_async_v2(mapa_u32(smem_u32(rx + sl * RW + D), own), make_float2(cm, clv), rbar);
  }
  stamp(p, 3);
  if (owner && warp < RL) {
    const uint32_t ba = smem_u32(bar);
    uint32_t done = Q1_MUTANT == 3;
    while (!done) {
      asm volatile("{\n .reg .pred q;\n mbarrier.try_wait.parity.shared::cta.b64 q, [%1], 0;\n selp.u32 %0, 1, 0, q;\n}"
                   : "=r"(done) : "r"(ba) : "memory");
    }
    const int jj = warp, c8 = lane & 7, q = lane >> 3;
    float m = NEG, l = 0.f, o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float ms[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int src = q + 4 * k;
      ms[k] = src < CL ? rx[(src * RL + jj) * RW + D] : NEG;
      m = fmaxf(m, ms[k]);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int src = q + 4 * k;
      if (src < CL) {
        const float* row = rx + (src * RL + jj) * RW;
        const float y = ex2(ms[k] - m);
        const float4 a0 = *reinterpret_cast<const float4*>(row + 8 * c8);
        const float4 a1 = *reinterpret_cast<const float4*>(row + 8 * c8 + 4);
        l += y * row[D + 1];
        o[0] += y * a0.x; o[1] += y * a0.y; o[2] += y * a0.z; o[3] += y * a0.w;
        o[4] += y * a1.x; o[5] += y * a1.y; o[6] += y * a1.z; o[7] += y * a1.w;
      }
    }
#pragma unroll
    for (int off = 8; off < 32; off <<= 1) {
      const float m2 = __shfl_xor_sync(0xffffffffu, m, off), l2 = __shfl_xor_sync(0xffffffffu, l, off);
      const float mn = fmaxf(m, m2), x = ex2(m - mn), y = ex2(m2 - mn);
      l = l * x + l2 * y;
#pragma unroll
      for (int j = 0; j < 8; ++j) o[j] = o[j] * x + __shfl_xor_sync(0xffffffffu, o[j], off) * y;
      m = mn;
    }
    const float inv = __fdividef(vscale, l);
    float a[8], ss = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) { a[j] = o[j] * inv; ss += a[j] * a[j]; }
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float r = rsqrtf(ss * (1.0f / D) + RMS_EPS);
    const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&graw8);
    uint4 ov;
    uint32_t* op = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 gg = __bfloat1622float2(gb[j]);
      __nv_bfloat162 ob = __floats2bfloat162_rn(__fdividef(a[2 * j] * r, 1.0f + __expf(-gg.x)),
                                                __fdividef(a[2 * j + 1] * r, 1.0f + __expf(-gg.y)));
      op[j] = *reinterpret_cast<uint32_t*>(&ob);
    }
    if (q == 0) *reinterpret_cast<uint4*>(p.out + (size_t)b * (p.hq * D) + (kvh * G + rank + CLR * jj) * D + 8 * c8) = ov;
  }
  stamp(p, 4);
}
constexpr int TILE = KT * ROWB;
constexpr int STAGE = 2 * TILE;
#define Q1_GPRE 1
#define Q1_FNW 16
#define Q1_FS 3
constexpr int FNW = Q1_FNW;
constexpr int FS = Q1_FS;
constexpr int UPP = FNW * 32 / 256;
__device__ __forceinline__ int kswz(int r, int c) { return r * ROWB + ((c ^ ((r & 1) << 2)) << 4); }
__device__ __forceinline__ int vswz(int r, int c) { return r * ROWB + ((c ^ (r & 7)) << 4); }
__host__ __device__ constexpr size_t full_smem() {
  return (size_t)FNW * FS * STAGE + (size_t)FNW * RW * 4 + (size_t)(Q1_GPRE ? 2 : 1) * NR * D * 2 + 256 + (Q1_QS ? 2 * 2624 + 16 : 0);
}
static_assert((size_t)FNW * NR * RW * 4 <= (size_t)FNW * FS * STAGE, "warp partials alias the rings");
__device__ __forceinline__ int unit_keys(const AttnParams& p, int seq) {
  return (p.window ? min(seq, p.window - 1) : seq) + 1;
}
struct FAlloc {
  int u, wb0, wb1, n, seq;
};
__device__ __forceinline__ FAlloc full_alloc(const AttnParams& p, int gw0, int W, int lane) {
  const int lnp = 31 - __clz(p.hkv >> 1), U = p.batch << lnp;
  const int gw = gw0 + (lane & (FNW - 1));
  FAlloc a;
  a.u = 0; a.wb0 = 0; a.wb1 = W; a.n = 1; a.seq = 0;
  int T = 0;
#pragma unroll 1
  for (int u0 = 0; u0 < U; u0 += 32) {
    const int u = u0 + lane;
    T += __reduce_add_sync(0xffffffffu, u < U ? unit_keys(p, p.seq_lens[u >> lnp]) : 0);
  }
  const double ex = (double)(W - U) / (double)T;
  int P = 0;
#pragma unroll 1
  for (int u0 = 0; u0 < U; u0 += 32) {
    const int u = u0 + lane, nb = min(32, U - u0);
    const int sq = u < U ? p.seq_lens[u >> lnp] : 0;
    const int n = u < U ? unit_keys(p, sq) : 0;
    int inc = n;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int y = __shfl_up_sync(0xffffffffu, inc, o);
      if (lane >= o) inc += y;
    }
    const int wb = u + __double2int_rn(ex * (double)(P + inc - n));
    const int wbn = u + 1 + __double2int_rn(ex * (double)(P + inc));
    int lo = 0;
#pragma unroll
    for (int st = 16; st > 0; st >>= 1) {
      const int cand = lo + st;
      const int v = __shfl_sync(0xffffffffu, wb, min(cand, 31));
      if (cand < nb && v <= gw) lo = cand;
    }
    const int f_u = __shfl_sync(0xffffffffu, u, lo), f_wb = __shfl_sync(0xffffffffu, wb, lo);
    const int f_wbn = __shfl_sync(0xffffffffu, wbn, lo), f_n = __shfl_sync(0xffffffffu, n, lo);
    const int f_sq = __shfl_sync(0xffffffffu, sq, lo);
    if (f_wb <= gw && gw < f_wbn) { a.u = f_u; a.wb0 = f_wb; a.wb1 = f_wbn; a.n = f_n; a.seq = f_sq; }
    P += __shfl_sync(0xffffffffu, inc, 31);
  }
  return a;
}
__global__ void __launch_bounds__(FNW * 32, 1) full_kernel(AttnParams p) {
  extern __shared__ __align__(128) uint8_t smem[];
  asm volatile("griddepcontrol.launch_dependents;");
  stamp(p, 0);
  __shared__ int s_unit[FNW], s_k0[FNW], s_k1[FNW], s_wb0[FNW], s_wb1[FNW];
  __shared__ int s_ctr[FNW];
  __shared__ int s_fin[2][3];
  __shared__ int s_pre[2];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int NCTA = gridDim.x, W = NCTA * FNW, gw = blockIdx.x * FNW + warp;
  const int npairs = p.hkv / 2;
  const float kscale = *p.k_scale, vscale = *p.v_scale;
  __shared__ int s_n[FNW], s_seq[FNW], s_ck0[FNW], s_ck1[FNW], s_wz[FNW], s_wa[FNW];
  __shared__ uint32_t s_gen[2];
  if (warp == 0) {
    const FAlloc fa = full_alloc(p, blockIdx.x * FNW, W, lane);
    const unsigned lw = blockIdx.x * FNW + (lane & (FNW - 1)) - fa.wb0, nw = fa.wb1 - fa.wb0;
    const int k0 = (int)(lw * (unsigned)fa.n / nw), k1 = (int)((lw + 1) * (unsigned)fa.n / nw);
    int wa = lane & (FNW - 1), wz = wa;
#pragma unroll
    for (int w = 0; w < FNW; ++w) {
      const int uw = __shfl_sync(0xffffffffu, fa.u, w);
      if (uw == fa.u) { wa = min(wa, w); wz = max(wz, w); }
    }
    const int ck0 = __shfl_sync(0xffffffffu, k0, wa), ck1 = __shfl_sync(0xffffffffu, k1, wz);
    if (lane < FNW) {
      s_unit[lane] = fa.u; s_wb0[lane] = fa.wb0; s_wb1[lane] = fa.wb1; s_n[lane] = fa.n; s_seq[lane] = fa.seq;
      s_k0[lane] = k0; s_k1[lane] = k1; s_ck0[lane] = ck0; s_ck1[lane] = ck1; s_wz[lane] = wz; s_wa[lane] = wa;
      s_ctr[lane] = 0;
    }
    if (lane < 6) (&s_fin[0][0])[lane] = -1;
    const int ue = __shfl_sync(0xffffffffu, fa.u, lane == 0 ? 0 : FNW - 1);
    if (lane < 2) s_gen[lane] = 0u;
    (void)ue;
  }

  if (tid == 32) {
    const uint32_t qb = smem_u32(smem + (size_t)FNW * FS * STAGE + (size_t)FNW * RW * 4 + (size_t)(Q1_GPRE ? 2 : 1) * NR * D * 2 + 256 + 2 * 2624);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(qb), "r"(FNW * 32) : "memory");
  }

  __syncthreads();
  if (Q1_PRO == 1) stamp(p, 1);

  uint8_t* const qsm = smem + (size_t)FNW * FS * STAGE + (size_t)FNW * RW * 4 + (size_t)(Q1_GPRE ? 2 : 1) * NR * D * 2 + 256;
  const uint32_t qbar = smem_u32(qsm + 2 * 2624);

  const int lnp = 31 - __clz(npairs);
  const int myu = s_unit[warp];
  const int b = myu >> lnp, pair = myu & (npairs - 1);
  const int n = s_n[warp], span = n - 1, base = s_seq[warp] - span;
  const __nv_bfloat16* qrow = p.qkv + (size_t)b * p.qkv_stride;
  uint4 qr[2][2];
  uint2 nkr = make_uint2(0, 0), nvr = make_uint2(0, 0);
  int64_t pos = 0, loc = 0;
  auto qkv_loads = [&]() {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint4* src = reinterpret_cast<const uint4*>(qrow + ((pair * 2 + h) * G + g) * D + 16 * t);
      qr[h][0] = src[0];
      qr[h][1] = src[1];
    }
    const int kvh = pair * 2 + (lane >> 4), d0 = 4 * (lane & 15);
    nkr = *reinterpret_cast<const uint2*>(qrow + (p.hq + kvh) * D + d0);
    nvr = *reinterpret_cast<const uint2*>(qrow + (p.hq + p.hkv + kvh) * D + d0);
    pos = p.positions[b];
    loc = p.cache_loc[b];
  };
  if (!p.pdl) qkv_loads();
  if (Q1_PRO == 1) stamp(p, 2);
  const int ck0 = s_ck0[warp], ck1 = s_ck1[warp], wz = s_wz[warp];
  int* ctr = &s_ctr[myu - s_unit[0]];
  const bool has_span = span >= ck0 && span < ck1;
  const int ts = has_span ? ck0 + ((span - ck0) & ~(KT - 1)) : ck1;
  const int npool = (ts - ck0 + KT - 1) >> 4;
  const bool desig = has_span && warp == wz;
  const int wi = warp - s_wa[warp], nwu = wz - s_wa[warp] + 1;
  const int pshift = 31 - __clz(p.page_size), pmask = p.page_size - 1;
  int pend = -1;
  auto claim = [&]() -> int {
    if (pend >= 0) { const int dd = pend; pend = -1; return dd; }
    int k = 0;
    if (lane == 0) k = atomicAdd(ctr, 1) + (FS + 1) * nwu;
    k = __shfl_sync(0xffffffffu, k, 0);
    if (k >= npool) return -1;
    const int kb0 = ck0 + k * KT;
    return kb0 | (min(KT, ts - kb0) << 24);
  };
  const int32_t* pt = p.page_table + (size_t)b * p.pt_stride;
  auto pages = [&](int (&pe)[4], int d) {
    const int kb0 = d & 0xffffff, nv = d >> 24;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int jr = (lane >> 3) + 4 * q, kk = kb0 + jr;
      pe[q] = (d >= 0 && jr < nv && kk < span) ? __ldg(pt + ((base + kk) >> pshift)) : -1;
    }
  };
  const uint32_t rs = (uint32_t)p.hkv * D;
  const int c = lane & 7;
  const uint8_t* kb = p.k_cache + pair * 2 * D + c * 16;
  const uint8_t* vb = p.v_cache + pair * 2 * D + c * 16;
  uint8_t* ring = smem + (size_t)warp * FS * STAGE;
  const uint32_t ring0 = smem_u32(ring);

  uint64_t efpol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(efpol));

  auto issue = [&](int slot, const int (&pe)[4], int d) {
    const uint32_t st = ring0 + slot * STAGE;
    const int kb0 = d & 0xffffff, nv = d >> 24;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int jr = (lane >> 3) + 4 * q, kk = kb0 + jr;
      if (kk == span && jr < nv) continue;
      const bool v = pe[q] >= 0;
      const uint32_t row = v ? (((uint32_t)pe[q] << pshift) + ((base + kk) & pmask)) : 0u;
      const size_t off = (size_t)row * rs;

      asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n" ::"r"(st + kswz(jr, c)), "l"(kb + off), "r"(v ? 16 : 0), "l"(efpol));
      asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n" ::"r"(st + TILE + vswz(jr, c)), "l"(vb + off), "r"(v ? 16 : 0), "l"(efpol));




    }
  };
  int d[FS], dn;
  int pe[FS][4], pn[4];
  {
    auto desc = [&](int kk) -> int {
      if (kk >= npool) return -1;
      const int kb0 = ck0 + kk * KT;
      return kb0 | (min(KT, ts - kb0) << 24);
    };
#pragma unroll
    for (int i = 0; i < FS; ++i) d[i] = desig ? (i == 0 ? (ts | ((n - ts) << 24)) : desc(wi + (i - 1) * nwu)) : desc(wi + i * nwu);
    dn = desc(wi + (desig ? FS - 1 : FS) * nwu);
    pend = desig ? desc(wi + FS * nwu) : -1;
  }
  if (Q1_PRO == 1) stamp(p, 3);
#pragma unroll
  for (int i = 0; i < FS; ++i) pages(pe[i], d[i]);
  pages(pn, dn);
  if (Q1_PRO == 1) stamp(p, 4);
  const bool rope = p.rope_theta != 0.0f;
  HS s0, s1;
  hs_init(s0);
  hs_init(s1);
  const int prep_pass = (p.pdl || !Q1_FULL_PREP_FIRST) ? 1 : 0;
  for (int pass = 0; pass < 2; ++pass) {
    if (pass == prep_pass) {

      if (pass == 1 && p.pdl) {
        asm volatile("{ .reg .pred P; W%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], 0; @!P bra W%=; }" ::"r"(qbar) : "memory");
      }
      if (pass == 1 && p.pdl && myu != s_unit[0] && myu != s_unit[FNW - 1]) qkv_loads();
      if (pass == 1 && p.pdl && (myu == s_unit[0] || myu == s_unit[FNW - 1])) {
        const uint8_t* qu = qsm + (myu == s_unit[0] ? 0 : 2624);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const uint4* src = reinterpret_cast<const uint4*>(qu + ((h * G + g) * D + 16 * t) * 2);
          qr[h][0] = src[0];
          qr[h][1] = src[1];
        }
        nkr = *reinterpret_cast<const uint2*>(qu + 2048 + ((lane >> 4) * D + 4 * (lane & 15)) * 2);
        nvr = *reinterpret_cast<const uint2*>(qu + 2304 + ((lane >> 4) * D + 4 * (lane & 15)) * 2);
        pos = *reinterpret_cast<const int64_t*>(qu + 2560);
        loc = *reinterpret_cast<const int64_t*>(qu + 2568);
      }



      const float2 csl = rope ? rope_cs(p, lane, pos) : make_float2(1.f, 0.f);
      const float sc = p.qk_scale * p.sm_scale * LOG2E * kscale;
      q_math(s0, qr[0][0], qr[0][1], rope, csl, sc, lane);
      q_math(s1, qr[1][0], qr[1][1], rope, csl, sc, lane);
      if (desig) {
        const float2 k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nkr.x));
        const float2 k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nkr.y));
        const float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nvr.x));
        const float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nvr.y));
        float ss = k01.x * k01.x + k01.y * k01.y + k23.x * k23.x + k23.y * k23.y;
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float rn = rsqrtf(ss * (1.0f / D) + RMS_EPS);
        float x0 = k01.x * rn, x1 = k01.y * rn, x2 = k23.x * rn, x3 = k23.y * rn;
        const int i0 = 2 * (lane & 15);
        const float c0 = __shfl_sync(0xffffffffu, csl.x, i0), s0v = __shfl_sync(0xffffffffu, csl.y, i0);
        const float c1 = __shfl_sync(0xffffffffu, csl.x, i0 + 1), s1v = __shfl_sync(0xffffffffu, csl.y, i0 + 1);
        if (rope) {
          const float y0 = x0 * c0 - x1 * s0v, y1 = x0 * s0v + x1 * c0;
          const float y2 = x2 * c1 - x3 * s1v, y3 = x2 * s1v + x3 * c1;
          x0 = y0; x1 = y1; x2 = y2; x3 = y3;
        }
        const float ik = __frcp_rn(kscale), iv = __frcp_rn(vscale);
        const uint32_t nk8 = fp8x2(x0 * ik, x1 * ik) | (fp8x2(x2 * ik, x3 * ik) << 16);
        const uint32_t nv8 = fp8x2(v01.x * iv, v01.y * iv) | (fp8x2(v23.x * iv, v23.y * iv) << 16);
        const size_t off = (size_t)loc * rs + pair * 2 * D + 4 * lane;
        *reinterpret_cast<uint32_t*>(p.k_cache + off) = nk8;
        *reinterpret_cast<uint32_t*>(p.v_cache + off) = nv8;
        const int jr = span - ts;
        *reinterpret_cast<uint32_t*>(ring + kswz(jr, lane >> 2) + 4 * (lane & 3)) = nk8;
        *reinterpret_cast<uint32_t*>(ring + TILE + vswz(jr, lane >> 2) + 4 * (lane & 3)) = nv8;
      }
      if (Q1_PRO == 1) stamp(p, 5);
    }
    if (pass == 0) {

      if (!p.pdl) {

#pragma unroll
      for (int i = 0; i < FS; ++i) {
        if (d[i] >= 0) issue(i, pe[i], d[i]);
        cp_async_commit();
      }

      }

      stamp(p, Q1_PRO == 1 ? 6 : 1);

      auto qcopy = [&]() {
          const int kq = tid / 160, c = tid - kq * 160;
          const int uq = kq ? s_unit[FNW - 1] : s_unit[0];
          const bool act = tid < 320 && (kq == 0 || uq != s_unit[0]);
          if (act) {
            const int bq = uq >> lnp, prq = uq & (npairs - 1);
            const __nv_bfloat16* qb = p.qkv + (size_t)bq * p.qkv_stride;
            const __nv_bfloat16* src;
            if (c < 128) src = qb + (prq * 2 * G + (c >> 3)) * D + (c & 7) * 8;
            else if (c < 144) src = qb + (p.hq + prq * 2 + ((c - 128) >> 3)) * D + (c & 7) * 8;
            else src = qb + (p.hq + p.hkv + prq * 2 + ((c - 144) >> 3)) * D + (c & 7) * 8;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_u32(qsm + kq * 2624 + c * 16)), "l"(src) : "memory");
          }
          if (tid >= 320 && tid < 324) {
            const int kk = (tid - 320) >> 1, w = (tid - 320) & 1;
            const int uq2 = kk ? s_unit[FNW - 1] : s_unit[0];
            if (kk == 0 || uq2 != s_unit[0]) {
              const int bq = uq2 >> lnp;
              const int64_t* src = w ? p.cache_loc + bq : p.positions + bq;
              asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(smem_u32(qsm + kk * 2624 + 2560 + 8 * w)), "l"(src) : "memory");
            }
          }
          asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(qbar) : "memory");
      };
      if (p.pdl && Q1_QS_MUT == 1) qcopy();

      asm volatile("griddepcontrol.wait;" ::: "memory");

      if (p.pdl) {
        if (Q1_QS_MUT != 1) qcopy();
#pragma unroll
        for (int i = 0; i < FS; ++i) {
          asm volatile("" : "+r"(d[i]), "+r"(pe[i][0]), "+r"(pe[i][1]), "+r"(pe[i][2]), "+r"(pe[i][3]));
          if (d[i] >= 0) issue(i, pe[i], d[i]);
          cp_async_commit();
        }
      }

    }
  }
  if (!Q1_PRO) stamp(p, 5);
  int slot = 0;
  bool first = true;
  while (d[0] >= 0) {
    cp_async_wait<FS - 1>();
    __syncwarp();
    if (first) { stamp(p, Q1_PRO == 1 ? 7 : 6); first = false; }
    const uint8_t* kt = ring + slot * STAGE;
    const uint8_t* vt = kt + TILE;
    const int nv = d[0] >> 24, ch = g >> 1, inb = (g & 1) * 8;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      HS& s = h ? s1 : s0;
      head_step(s, *reinterpret_cast<const uint4*>(kt + kswz(g, h * 4 + t)), *reinterpret_cast<const uint4*>(kt + kswz(g + 8, h * 4 + t)),
                *reinterpret_cast<const uint2*>(vt + vswz(2 * t, h * 4 + ch) + inb), *reinterpret_cast<const uint2*>(vt + vswz(2 * t + 1, h * 4 + ch) + inb),
                *reinterpret_cast<const uint2*>(vt + vswz(2 * t + 8, h * 4 + ch) + inb), *reinterpret_cast<const uint2*>(vt + vswz(2 * t + 9, h * 4 + ch) + inb),
                nv, lane);
    }
    __syncwarp();
    const int dcur = dn;
    int pcur[4] = {pn[0], pn[1], pn[2], pn[3]};
    if (dn >= 0) {
      dn = claim();
      pages(pn, dn);
    }
    if (dcur >= 0) issue(slot, pcur, dcur);
    cp_async_commit();
#pragma unroll
    for (int i = 0; i < FS - 1; ++i) d[i] = d[i + 1];
    d[FS - 1] = dcur;
    slot = slot == FS - 1 ? 0 : slot + 1;
  }
  cp_async_wait<0>();
  if (!Q1_PRO) stamp(p, 2);
  if (Q1_PRO == 2) stamp(p, 1);
  __syncthreads();
  if (Q1_PRO == 2) stamp(p, 2);
  int pre_t = -1;
  if (warp == FNW - 1 && lane < 2) {
    const int w_ = lane ? FNW - 1 : 0, u_ = s_unit[w_];
    if ((lane == 0 || u_ != s_unit[0]) && s_wb0[w_] / FNW != (s_wb1[w_] - 1) / FNW)
      asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(pre_t) : "l"(p.tickets + u_) : "memory");
  }
  {
    __nv_bfloat16* gpre = reinterpret_cast<__nv_bfloat16*>(smem + (size_t)FNW * FS * STAGE + (size_t)FNW * RW * 4);
    if (tid < 2 * NR * 8) {
      const int k = tid >> 7, rr = (tid >> 3) & 15, ch = tid & 7;
      const int u = k ? s_unit[FNW - 1] : s_unit[0];
      cp_async16(smem_u32(gpre + (k * NR + rr) * D + ch * 8), gate_ptr(p, u >> lnp, (u & (npairs - 1)) * NR + rr) + ch * 8, true);
    }
    cp_async_commit();
  }
  float* wp = reinterpret_cast<float*>(smem);
  hs_store(s0, wp + warp * NR * RW, lane);
  hs_store(s1, wp + (warp * NR + G) * RW, lane);
  __syncthreads();
  const int cta = blockIdx.x;
  const int u_lo = s_unit[0], u_hi = s_unit[FNW - 1];
  uint64_t* slots = reinterpret_cast<uint64_t*>(p.ws);
  const uint32_t gen_lo = s_gen[0], gen_hi = s_gen[1];
  for (int ub = u_lo; ub <= u_hi; ub += UPP) {
    const int u = ub + (tid >> 8), R = (tid >> 4) & 15, c4 = tid & 15;
    if (u <= u_hi) {
      int ua = FNW, uz = -1;
#pragma unroll
      for (int w = 0; w < FNW; ++w)
        if (s_unit[w] == u) { ua = min(ua, w); uz = w; }
      const int ub0 = u >> lnp, upr = u & (npairs - 1);
      const int cf = s_wb0[ua] / FNW, cl = (s_wb1[ua] - 1) / FNW;
      uint2 graw = make_uint2(0, 0);
      if (cf == cl) graw = *reinterpret_cast<const uint2*>(gate_ptr(p, ub0, upr * NR + R) + 4 * c4);
      float m = NEG, l = 0.f;
      float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int w = ua; w <= uz; ++w) m = fmaxf(m, wp[(w * NR + R) * RW + D]);
      for (int w = ua; w <= uz; ++w) {
        const float* row = wp + (w * NR + R) * RW;
        const float y = ex2(row[D] - m);
        const float4 a = *reinterpret_cast<const float4*>(row + 4 * c4);
        l += y * row[D + 1];
        o.x += y * a.x; o.y += y * a.y; o.z += y * a.z; o.w += y * a.w;
      }
      if (cf == cl) {
        epi4(p, ub0, upr * NR + R, c4, l, o, graw, vscale, true);
      } else {
        float* dstf = reinterpret_cast<float*>(slots) + ((size_t)(cta + u) * NR + R) * RW;
        *reinterpret_cast<float4*>(dstf + 4 * c4) = o;
        if (c4 == 0) *reinterpret_cast<float2*>(dstf + D) = make_float2(m, l);
        if (R == 0 && c4 == 0) {
          const int k = (u == u_lo) ? 0 : 1;
          s_fin[k][0] = u;
          s_fin[k][2] = cl - cf + 1;
        }
      }
    }
  }
  if (warp == FNW - 1 && lane < 2) s_pre[lane] = pre_t;
  __syncthreads();






  if (tid < 2) {
    if (s_fin[tid][0] >= 0 && Q1_MUTANT != 1 && s_pre[tid] == s_fin[tid][2] - 1) {
      s_fin[tid][1] = 1;
    } else if (s_fin[tid][0] >= 0) {
      const int nc = s_fin[tid][2];
      int prev;
      asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], 1;" : "=r"(prev) : "l"(p.tickets + s_fin[tid][0]) : "memory");
      s_fin[tid][1] = (Q1_MUTANT == 1 ? prev == 0 : prev == nc - 1) ? 1 : -1;
    }
  }
  __syncthreads();
  if (!Q1_PRO) stamp(p, 3);
  cp_async_wait<0>();
  {
    const bool a0_ = s_fin[0][1] > 0, a1_ = s_fin[1][1] > 0;
    if (a0_ || a1_) {
      __syncthreads();
      const __nv_bfloat16* gsm = reinterpret_cast<const __nv_bfloat16*>(smem + (size_t)FNW * FS * STAGE + (size_t)FNW * RW * 4);
      const bool both_ = a0_ && a1_;
      const int k = both_ ? (tid >> 8) : (a1_ ? 1 : 0);
      const int lt = both_ ? (tid & 255) : tid;
      if (lt < 256) {
        const int u = s_fin[k][0], nc = s_fin[k][2];
        int cf = 0;
#pragma unroll
        for (int w = 0; w < FNW; ++w)
          if (s_unit[w] == u) cf = s_wb0[w] / FNW;
        const int ub0 = u >> lnp, upr = u & (npairs - 1);
        const int R = lt >> 4, c4 = lt & 15;
        float m = NEG, l = 0.f;
        float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int i0 = 0; i0 < nc; i0 += 8) {
          float2 ml[8];
          float4 a[8];
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int i = min(i0 + j, nc - 1);
            const float* row = reinterpret_cast<const float*>(slots) + ((size_t)(cf + i + u) * NR + R) * RW;
            ml[j] = __ldcg(reinterpret_cast<const float2*>(row + D));
            a[j] = __ldcg(reinterpret_cast<const float4*>(row + 4 * c4));
          }
          float M = m;
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            if (i0 + j >= nc) { ml[j] = make_float2(NEG, 0.f); a[j] = make_float4(0.f, 0.f, 0.f, 0.f); }
            M = fmaxf(M, ml[j].x);
          }
          const float x = ex2(m - M);
          l *= x; o.x *= x; o.y *= x; o.z *= x; o.w *= x;
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const float y = ex2(ml[j].x - M);
            l += y * ml[j].y;
            o.x += y * a[j].x; o.y += y * a[j].y; o.z += y * a[j].z; o.w += y * a[j].w;
          }
          m = M;
        }
        const uint2 graw = *reinterpret_cast<const uint2*>(gsm + ((u == u_lo ? 0 : 1) * NR + R) * D + 4 * c4);
        epi4(p, ub0, upr * NR + R, c4, l, o, graw, vscale, true);
        if (lt == 0) p.tickets[u] = 0;
      }
    }
  }
  (void)gen_lo; (void)gen_hi;
  if (!Q1_PRO) stamp(p, 4);
}
constexpr int PW = 8;
__host__ __device__ inline size_t slidep_smem(int window, int NS) {
  int lns = 0;
  while ((1 << lns) < NS) ++lns;
  const SGeom gm = slide_geom<PW>(window, lns);
  const size_t rings = (size_t)PW * gm.S * STAGE, parts = (size_t)PW * NR * RW * 4;
  return rings > parts ? rings : parts;
}
__global__ void __launch_bounds__(PW * 32, 1) slidep_kernel(AttnParams p) {
  extern __shared__ __align__(128) uint8_t smem[];
  asm volatile("griddepcontrol.launch_dependents;");
  stamp(p, 0);
  const int NS = gridDim.x, rank = blockIdx.x, pair = blockIdx.y, b = blockIdx.z, npairs = gridDim.y; const bool lw = p.pdl && (int)((b * npairs + pair) * NS + rank) >= 8;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int seq = p.seq_lens[b];



  const int64_t pos_e = p.positions[b], loc_e = p.cache_loc[b];

  const float kscale = *p.k_scale, vscale = *p.v_scale; float2 csl_e = make_float2(1.f, 0.f); const float ifq = p.inv_freq[lane];
  const SGeom gw = slide_geom<PW>(p.window, 31 - __clz(NS));
  const int S = gw.S;
  uint8_t* ring = smem + (size_t)warp * S * STAGE;
  const __nv_bfloat16* qrow = p.qkv + (size_t)b * p.qkv_stride;
  const int R = tid >> 4, c4 = tid & 15;
  static_assert(PW * 32 == NR * 16, "pair slide kernel: one merge item per thread");
  uint4 qr[2][2];
  uint2 nkr = make_uint2(0, 0), nvr = make_uint2(0, 0), graw = make_uint2(0, 0);
  int64_t pos = 0, loc = 0;
  auto qkv_loads = [&]() {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint4* src = reinterpret_cast<const uint4*>(qrow + ((pair * 2 + h) * G + g) * D + 16 * t);
      qr[h][0] = src[0];
      qr[h][1] = src[1];
    }
    const int kvh = pair * 2 + (lane >> 4), d0 = 4 * (lane & 15);
    nkr = *reinterpret_cast<const uint2*>(qrow + (p.hq + kvh) * D + d0);
    nvr = *reinterpret_cast<const uint2*>(qrow + (p.hq + p.hkv + kvh) * D + d0);

    pos = pos_e;
    loc = loc_e;




    graw = *reinterpret_cast<const uint2*>(gate_ptr(p, b, pair * NR + R) + 4 * c4);
  };
  if (!p.pdl) qkv_loads();
  const int pshift = 31 - __clz(p.page_size), pmask = p.page_size - 1;
  const int base = max(0, seq - (p.window - 1)), span = seq - base, nkeys = span + 1;
  const int c0 = min(rank << gw.lkpc, nkeys), c1 = min(c0 + (1 << gw.lkpc), nkeys);
  const int k0 = min(c0 + warp * gw.kpw, c1), k1 = min(k0 + gw.kpw, c1);
  const int mt = (k1 - k0 + KT - 1) >> 4; const int P = (lw && mt <= S && 2 < S) ? 2 : S;
  const int32_t* pt = p.page_table + (size_t)b * p.pt_stride;
  auto pages = [&](int (&pe)[4], int tile) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int kk = k0 + tile * KT + (lane >> 3) + 4 * q;
      pe[q] = (kk < k1 && kk < span) ? __ldg(pt + ((base + kk) >> pshift)) : -1;
    }
  };
  const uint32_t rs = (uint32_t)p.hkv * D;
  const int c = lane & 7;
  const uint8_t* kb = p.k_cache + pair * 2 * D + c * 16;
  const uint8_t* vb = p.v_cache + pair * 2 * D + c * 16;
  const uint32_t ring0 = smem_u32(ring);
  auto issue = [&](int slot, const int (&pe)[4], int tile) {
    const uint32_t st = ring0 + slot * STAGE;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int jr = (lane >> 3) + 4 * q, kk = k0 + tile * KT + jr;
      if (kk == span && kk < k1) continue;
      const bool v = pe[q] >= 0;
      const uint32_t row = v ? (((uint32_t)pe[q] << pshift) + ((base + kk) & pmask)) : 0u;
      const size_t off = (size_t)row * rs;
      cp_async16(st + kswz(jr, c), kb + off, v);
      cp_async16(st + TILE + vswz(jr, c), vb + off, v);
    }
  };
  int pe[SMAX][4];
#pragma unroll
  for (int i = 0; i < SMAX; ++i)
    if (i < S) pages(pe[i], i);
  const bool rope = p.rope_theta != 0.0f; if (lw) { asm volatile("griddepcontrol.wait;" ::: "memory"); qkv_loads(); }
  HS s0, s1;
  hs_init(s0);
  hs_init(s1);
  const bool own_new = span >= k0 && span < k1;
  const int tnew = (span - k0) >> 4, jnew = (span - k0) & (KT - 1);
  uint32_t nk8 = 0, nv8 = 0;

  (void)csl_e;

  for (int pass = 0; pass < 2; ++pass) {
    if (pass == 1) {
      if (p.pdl && !lw) qkv_loads();

      const float2 csl = csl_e;



      const float sc = p.qk_scale * p.sm_scale * LOG2E * kscale;
      q_math(s0, qr[0][0], qr[0][1], rope, csl, sc, lane);
      q_math(s1, qr[1][0], qr[1][1], rope, csl, sc, lane);
      if (own_new) {
        const float2 k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nkr.x));
        const float2 k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nkr.y));
        const float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nvr.x));
        const float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nvr.y));
        float ss = k01.x * k01.x + k01.y * k01.y + k23.x * k23.x + k23.y * k23.y;
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float rn = rsqrtf(ss * (1.0f / D) + RMS_EPS);
        float x0 = k01.x * rn, x1 = k01.y * rn, x2 = k23.x * rn, x3 = k23.y * rn;
        const int i0 = 2 * (lane & 15);
        const float cs0 = __shfl_sync(0xffffffffu, csl.x, i0), sn0 = __shfl_sync(0xffffffffu, csl.y, i0);
        const float cs1 = __shfl_sync(0xffffffffu, csl.x, i0 + 1), sn1 = __shfl_sync(0xffffffffu, csl.y, i0 + 1);
        if (rope) {
          const float y0 = x0 * cs0 - x1 * sn0, y1 = x0 * sn0 + x1 * cs0;
          const float y2 = x2 * cs1 - x3 * sn1, y3 = x2 * sn1 + x3 * cs1;
          x0 = y0; x1 = y1; x2 = y2; x3 = y3;
        }
        const float ik = __frcp_rn(kscale), iv = __frcp_rn(vscale);
        nk8 = fp8x2(x0 * ik, x1 * ik) | (fp8x2(x2 * ik, x3 * ik) << 16);
        nv8 = fp8x2(v01.x * iv, v01.y * iv) | (fp8x2(v23.x * iv, v23.y * iv) << 16);
        const size_t off = (size_t)loc * rs + pair * 2 * D + 4 * lane;
        *reinterpret_cast<uint32_t*>(p.k_cache + off) = nk8;
        *reinterpret_cast<uint32_t*>(p.v_cache + off) = nv8;
      }
    } else {
#pragma unroll
      for (int i = 0; i < SMAX; ++i) {
        if (i < S) {
          if (i < mt && i < P) issue(i, pe[i], i);
          if (i < P) cp_async_commit();
        }
      }

      if (rope) { float sn, cs; sincosf((float)pos_e * ifq, &sn, &cs); csl_e = make_float2(cs, sn); }

      stamp(p, 1);
      asm volatile("griddepcontrol.wait;" ::: "memory");
    }
  }
  auto new_to_smem = [&](int slot) {
    uint8_t* st = ring + slot * STAGE;
    *reinterpret_cast<uint32_t*>(st + kswz(jnew, lane >> 2) + 4 * (lane & 3)) = nk8;
    *reinterpret_cast<uint32_t*>(st + TILE + vswz(jnew, lane >> 2) + 4 * (lane & 3)) = nv8;
  };
  if (own_new && tnew < S) new_to_smem(tnew);
  int pn[4];
  if (mt > S) pages(pn, S);
  stamp(p, 5);
  for (int i = 0; i < mt; ++i) {
    cp_wait_dyn(P - 1);
    __syncwarp();
    if (i == 0) stamp(p, 6); if (i + P < S && i + P < mt) { int pq[4]; _Pragma("unroll") for (int q = 0; q < 4; ++q) { pq[q] = pe[0][q]; _Pragma("unroll") for (int j = 1; j < SMAX; ++j) if (i + P == j) pq[q] = pe[j][q]; } issue(i + P, pq, i + P); }
    const int slot = i % S;
    const uint8_t* kt = ring + slot * STAGE;
    const uint8_t* vt = kt + TILE;
    const int nv = min(KT, k1 - k0 - i * KT), ch = g >> 1, inb = (g & 1) * 8;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      HS& s = h ? s1 : s0;
      head_step(s, *reinterpret_cast<const uint4*>(kt + kswz(g, h * 4 + t)), *reinterpret_cast<const uint4*>(kt + kswz(g + 8, h * 4 + t)),
                *reinterpret_cast<const uint2*>(vt + vswz(2 * t, h * 4 + ch) + inb), *reinterpret_cast<const uint2*>(vt + vswz(2 * t + 1, h * 4 + ch) + inb),
                *reinterpret_cast<const uint2*>(vt + vswz(2 * t + 8, h * 4 + ch) + inb), *reinterpret_cast<const uint2*>(vt + vswz(2 * t + 9, h * 4 + ch) + inb),
                nv, lane);
    }
    __syncwarp();
    if (i + S < mt) {
      issue(slot, pn, i + S);
      if (own_new && tnew == i + S) new_to_smem(slot);
      if (i + S + 1 < mt) pages(pn, i + S + 1);
    }
    cp_async_commit();
  }
  cp_async_wait<0>();
  stamp(p, 2);
  __syncthreads();
  float* wp = reinterpret_cast<float*>(smem);
  hs_store(s0, wp + warp * NR * RW, lane);
  hs_store(s1, wp + (warp * NR + G) * RW, lane);
  __syncthreads();
  float cm = NEG, clv = 0.f;
  float4 co = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int w = 0; w < PW; ++w) cm = fmaxf(cm, wp[(w * NR + R) * RW + D]);
#pragma unroll
  for (int w = 0; w < PW; ++w) {
    const float* row = wp + (w * NR + R) * RW;
    const float y = ex2(row[D] - cm);
    const float4 a = *reinterpret_cast<const float4*>(row + 4 * c4);
    clv += y * row[D + 1];
    co.x += y * a.x; co.y += y * a.y; co.z += y * a.z; co.w += y * a.w;
  }
  const int qh = pair * NR + R;
  if (NS == 1) {
    epi4(p, b, qh, c4, clv, co, graw, vscale, true);
    return;
  }
  __shared__ int s_last;
  float* slots = p.ws + (size_t)(b * npairs + pair) * NS * NR * RW;
  {
    float* row = slots + (rank * NR + R) * RW;
    __stcg(reinterpret_cast<float4*>(row + 4 * c4), co);
    if (c4 == 0) __stcg(reinterpret_cast<float2*>(row + D), make_float2(cm, clv));
  }
  __syncthreads();
  stamp(p, 3);
  if (tid == 0) {
    int* tk = p.tickets + b * npairs + pair;
    int prev;
    asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], 1;" : "=r"(prev) : "l"(tk) : "memory");
    if (prev == NS - 1 && Q1_MUTANT != 4) *tk = 0;
    s_last = Q1_MUTANT == 5 ? rank == 0 : prev == NS - 1;
  }
  __syncthreads();
  if (!s_last) return;
  float m, l;
  float4 o;
  merge_slots(slots + R * RW, NR * RW, NS, c4, m, l, o);
  epi4(p, b, qh, c4, l, o, graw, vscale, true);
  stamp(p, 4);
}
constexpr int FSW = 8;
constexpr int FSS = 4;
__host__ __device__ constexpr size_t fsplit_smem() { return (size_t)FSW * FSS * STAGE; }
static_assert((size_t)FSW * NR * RW * 4 <= fsplit_smem(), "full split: warp partials alias the rings");
__global__ void __launch_bounds__(FSW * 32, 1) fsplit_kernel(AttnParams p) {
  extern __shared__ __align__(128) uint8_t smem[];
  __shared__ uint2 gsm[NR * 16];
  __shared__ int s_fi;
  asm volatile("griddepcontrol.launch_dependents;");
  stamp(p, 0);
  const int NS = gridDim.x, rank = blockIdx.x, pair = blockIdx.y, b = blockIdx.z, npairs = gridDim.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int seq = p.seq_lens[b];
  const float kscale = *p.k_scale, vscale = *p.v_scale;
  constexpr int S = FSS;
  uint8_t* ring = smem + (size_t)warp * S * STAGE;
  const __nv_bfloat16* qrow = p.qkv + (size_t)b * p.qkv_stride;
  const int R = tid >> 4, c4 = tid & 15;
  static_assert(FSW * 32 == NR * 16, "full split: one merge item per thread");
  uint4 qr[2][2];
  uint2 nkr = make_uint2(0, 0), nvr = make_uint2(0, 0);
  int64_t pos = 0, loc = 0;



  auto qkv_loads = [&]() {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint4* src = reinterpret_cast<const uint4*>(qrow + ((pair * 2 + h) * G + g) * D + 16 * t);
      qr[h][0] = src[0];
      qr[h][1] = src[1];
    }
    const int kvh = pair * 2 + (lane >> 4), d0 = 4 * (lane & 15);
    nkr = *reinterpret_cast<const uint2*>(qrow + (p.hq + kvh) * D + d0);
    nvr = *reinterpret_cast<const uint2*>(qrow + (p.hq + p.hkv + kvh) * D + d0);




    pos = p.positions[b];
    loc = p.cache_loc[b];

    gsm[tid] = *reinterpret_cast<const uint2*>(gate_ptr(p, b, pair * NR + R) + 4 * c4);
  };
  if (!p.pdl) qkv_loads();
  const int pshift = 31 - __clz(p.page_size), pmask = p.page_size - 1;
  const int span = seq, nkeys = span + 1;
  const int kpc = ((nkeys + NS - 1) / NS + KT - 1) & ~(KT - 1);
  const int kpw = ((kpc + FSW - 1) / FSW + KT - 1) & ~(KT - 1);
  const int c0 = min(rank * kpc, nkeys), c1 = min(c0 + kpc, nkeys);
  const int k0 = min(c0 + warp * kpw, c1), k1 = min(k0 + kpw, c1);
  const int mt = (k1 - k0 + KT - 1) >> 4;
  const int32_t* pt = p.page_table + (size_t)b * p.pt_stride;
  auto pages = [&](int (&pe)[4], int tile) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int kk = k0 + tile * KT + (lane >> 3) + 4 * q;
      pe[q] = (kk < k1 && kk < span) ? __ldg(pt + (kk >> pshift)) : -1;
    }
  };
  const uint32_t rs = (uint32_t)p.hkv * D;
  const int c = lane & 7;
  const uint8_t* kb = p.k_cache + pair * 2 * D + c * 16;
  const uint8_t* vb = p.v_cache + pair * 2 * D + c * 16;
  const uint32_t ring0 = smem_u32(ring);
  auto issue = [&](int slot, const int (&pe)[4], int tile) {
    const uint32_t st = ring0 + slot * STAGE;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int jr = (lane >> 3) + 4 * q, kk = k0 + tile * KT + jr;
      if (kk == span && kk < k1) continue;
      const bool v = pe[q] >= 0;
      const uint32_t row = v ? (((uint32_t)pe[q] << pshift) + (kk & pmask)) : 0u;
      const size_t off = (size_t)row * rs;
      cp_async16(st + kswz(jr, c), kb + off, v);
      cp_async16(st + TILE + vswz(jr, c), vb + off, v);
    }
  };
  int pe[S][4];
#pragma unroll
  for (int i = 0; i < S; ++i) pages(pe[i], i);
  const bool rope = p.rope_theta != 0.0f;



  HS s0, s1;
  hs_init(s0);
  hs_init(s1);
  const bool own_new = span >= k0 && span < k1;
  const int tnew = (span - k0) >> 4, jnew = (span - k0) & (KT - 1);
  uint32_t nk8 = 0, nv8 = 0;
  for (int pass = 0; pass < 2; ++pass) {
    if (pass == 1) {
      if (p.pdl && !Q1_FS_QFIRST) qkv_loads();



      const float2 csl = rope ? rope_cs(p, lane, pos) : make_float2(1.f, 0.f);

      const float sc = p.qk_scale * p.sm_scale * LOG2E * kscale;
      q_math(s0, qr[0][0], qr[0][1], rope, csl, sc, lane);
      q_math(s1, qr[1][0], qr[1][1], rope, csl, sc, lane);
      if (own_new) {
        const float2 k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nkr.x));
        const float2 k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nkr.y));
        const float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nvr.x));
        const float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nvr.y));
        float ss = k01.x * k01.x + k01.y * k01.y + k23.x * k23.x + k23.y * k23.y;
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float rn = rsqrtf(ss * (1.0f / D) + RMS_EPS);
        float x0 = k01.x * rn, x1 = k01.y * rn, x2 = k23.x * rn, x3 = k23.y * rn;
        const int i0 = 2 * (lane & 15);
        const float cs0 = __shfl_sync(0xffffffffu, csl.x, i0), sn0 = __shfl_sync(0xffffffffu, csl.y, i0);
        const float cs1 = __shfl_sync(0xffffffffu, csl.x, i0 + 1), sn1 = __shfl_sync(0xffffffffu, csl.y, i0 + 1);
        if (rope) {
          const float y0 = x0 * cs0 - x1 * sn0, y1 = x0 * sn0 + x1 * cs0;
          const float y2 = x2 * cs1 - x3 * sn1, y3 = x2 * sn1 + x3 * cs1;
          x0 = y0; x1 = y1; x2 = y2; x3 = y3;
        }
        const float ik = __frcp_rn(kscale), iv = __frcp_rn(vscale);
        nk8 = fp8x2(x0 * ik, x1 * ik) | (fp8x2(x2 * ik, x3 * ik) << 16);
        nv8 = fp8x2(v01.x * iv, v01.y * iv) | (fp8x2(v23.x * iv, v23.y * iv) << 16);
        const size_t off = (size_t)loc * rs + pair * 2 * D + 4 * lane;
        *reinterpret_cast<uint32_t*>(p.k_cache + off) = nk8;
        *reinterpret_cast<uint32_t*>(p.v_cache + off) = nv8;
      }
    } else {
      if (Q1_FS_QFIRST) {




        asm volatile("griddepcontrol.wait;" ::: "memory");
        if (p.pdl) qkv_loads();

      }
#pragma unroll
      for (int i = 0; i < S; ++i) {
        if (i < mt) issue(i, pe[i], i);
        cp_async_commit();
      }
      stamp(p, 1);
      if (!Q1_FS_QFIRST) asm volatile("griddepcontrol.wait;" ::: "memory");
    }
  }
  auto new_to_smem = [&](int slot) {
    uint8_t* st = ring + slot * STAGE;
    *reinterpret_cast<uint32_t*>(st + kswz(jnew, lane >> 2) + 4 * (lane & 3)) = nk8;
    *reinterpret_cast<uint32_t*>(st + TILE + vswz(jnew, lane >> 2) + 4 * (lane & 3)) = nv8;
  };
  if (own_new && tnew < S) new_to_smem(tnew);
  int pn[4];
  if (mt > S) pages(pn, S);
  if (Q1_PRO != 3) stamp(p, 5);
  for (int i = 0; i < mt; ++i) {
    cp_async_wait<S - 1>();
    __syncwarp();
    if (i == 0 && Q1_PRO != 3) stamp(p, 6);
    const int slot = i & (S - 1);
    const uint8_t* kt = ring + slot * STAGE;
    const uint8_t* vt = kt + TILE;
    const int nv = min(KT, k1 - k0 - i * KT), ch = g >> 1, inb = (g & 1) * 8;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      HS& s = h ? s1 : s0;
      head_step(s, *reinterpret_cast<const uint4*>(kt + kswz(g, h * 4 + t)), *reinterpret_cast<const uint4*>(kt + kswz(g + 8, h * 4 + t)),
                *reinterpret_cast<const uint2*>(vt + vswz(2 * t, h * 4 + ch) + inb), *reinterpret_cast<const uint2*>(vt + vswz(2 * t + 1, h * 4 + ch) + inb),
                *reinterpret_cast<const uint2*>(vt + vswz(2 * t + 8, h * 4 + ch) + inb), *reinterpret_cast<const uint2*>(vt + vswz(2 * t + 9, h * 4 + ch) + inb),
                nv, lane);
    }
    __syncwarp();
    if (i + S < mt) {
      issue(slot, pn, i + S);
      if (own_new && tnew == i + S) new_to_smem(slot);
      if (i + S + 1 < mt) pages(pn, i + S + 1);
    }
    cp_async_commit();
  }
  cp_async_wait<0>();
  stamp(p, 2);
  __syncthreads();
  float* wp = reinterpret_cast<float*>(smem);
  hs_store(s0, wp + warp * NR * RW, lane);
  hs_store(s1, wp + (warp * NR + G) * RW, lane);
  __syncthreads();
  float cm = NEG, clv = 0.f;
  float4 co = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int w = 0; w < FSW; ++w) cm = fmaxf(cm, wp[(w * NR + R) * RW + D]);
#pragma unroll
  for (int w = 0; w < FSW; ++w) {
    const float* row = wp + (w * NR + R) * RW;
    const float y = ex2(row[D] - cm);
    const float4 a = *reinterpret_cast<const float4*>(row + 4 * c4);
    clv += y * row[D + 1];
    co.x += y * a.x; co.y += y * a.y; co.z += y * a.z; co.w += y * a.w;
  }
  if (NS == 1) {
    epi4(p, b, pair * NR + R, c4, clv, co, gsm[tid], vscale, true);
    return;
  }
  constexpr int RB = Q1_FS_LAYOUT == 2 ? 144 : RW * 4, MOFF = Q1_FS_LAYOUT == 2 ? 128 : D * 4;
  uint8_t* slots = reinterpret_cast<uint8_t*>(p.ws) + (size_t)(b * npairs + pair) * NS * NR * RB;
  {
    uint8_t* row = slots + (Q1_FS_LAYOUT == 0 ? (size_t)rank * NR + R : (size_t)R * NS + rank) * RB;
    if (Q1_FS_LAYOUT == 2) {
      const float inv = clv > 0.f ? __fdividef(1.0f, clv) : 0.f;
      __stcg(reinterpret_cast<uint2*>(row + 8 * c4), make_uint2(pack_f16x2(co.x * inv, co.y * inv), pack_f16x2(co.z * inv, co.w * inv)));
    } else {
      __stcg(reinterpret_cast<float4*>(row + 16 * c4), co);
    }
    if (c4 == 0) __stcg(reinterpret_cast<float2*>(row + MOFF), make_float2(cm, clv));
  }
  __syncthreads();
  stamp(p, 3);
  const int NF = min(NS, NR);
  int* tk = p.tickets + b * npairs + pair;






  if (tid == 0) {
    int prev;
    asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], 1;" : "=r"(prev) : "l"(tk) : "memory");
    s_fi = prev - (NS - NF);
  }
  __syncthreads();
  const int fi = s_fi;
  if (fi < 0) return;
  if (tid == 0 && Q1_MUTANT != 6) {
    int v;
    do {
      asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(tk) : "memory");
    } while (v < NS);
  }
  __syncthreads();
  stamp(p, 4);
  uint8_t* stg = smem;
  float* red = reinterpret_cast<float*>(smem + (size_t)NS * RB);
  for (int Rf = fi; Rf < NR; Rf += NF) {
    const uint32_t s0a = smem_u32(stg);
    if (Q1_FS_LAYOUT == 0) {
      for (int i = tid; i < NS * (RB / 16); i += FSW * 32) {
        const int k = i / (RB / 16), j = i - k * (RB / 16);
        cp_async16(s0a + 16 * i, slots + ((size_t)k * NR + Rf) * RB + 16 * j, true);
      }
    } else {
      const uint8_t* src = slots + (size_t)Rf * NS * RB;
      for (int i = tid; i < NS * (RB / 16); i += FSW * 32) cp_async16(s0a + 16 * i, src + 16 * i, true);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();
    if (Q1_PRO == 3) stamp(p, 5);
    {
      float m = NEG, l = 0.f;
      float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int k = R; k < NS; k += 16) m = fmaxf(m, *reinterpret_cast<const float*>(stg + k * RB + MOFF));
      for (int k = R; k < NS; k += 16) {
        const uint8_t* row = stg + k * RB;
        const float2 ml = *reinterpret_cast<const float2*>(row + MOFF);
        float4 a;
        float y = ex2(ml.x - m);
        if (Q1_FS_LAYOUT == 2) {
          const uint2 h = *reinterpret_cast<const uint2*>(row + 8 * c4);
          const float2 a01 = __half22float2(*reinterpret_cast<const __half2*>(&h.x));
          const float2 a23 = __half22float2(*reinterpret_cast<const __half2*>(&h.y));
          a = make_float4(a01.x, a01.y, a23.x, a23.y);
          y *= ml.y;
          l += y;
        } else {
          a = *reinterpret_cast<const float4*>(row + 16 * c4);
          l += y * ml.y;
        }
        o.x += y * a.x; o.y += y * a.y; o.z += y * a.z; o.w += y * a.w;
      }
      float* rd = red + (R * 16 + c4) * 6;
      rd[0] = m; rd[1] = l; rd[2] = o.x; rd[3] = o.y; rd[4] = o.z; rd[5] = o.w;
    }
    __syncthreads();
    if (Q1_PRO == 3) stamp(p, 6);
    if (warp == 0) {
      float m = NEG, l = 0.f;
      float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int k = 0; k < 16; ++k) m = fmaxf(m, red[(k * 16 + (lane & 15)) * 6]);
      for (int k = 0; k < 16; ++k) {
        const float* rd = red + (k * 16 + (lane & 15)) * 6;
        const float y = ex2(rd[0] - m);
        l += y * rd[1];
        o.x += y * rd[2]; o.y += y * rd[3]; o.z += y * rd[4]; o.w += y * rd[5];
      }
      epi4(p, b, pair * NR + Rf, lane & 15, l, o, gsm[Rf * 16 + (lane & 15)], vscale, lane < 16);
    }
    __syncthreads();
  }
  stamp(p, 7);
  if (tid == 0) {
    const int prev = atomicAdd(tk, 1);
    if (prev == NS + NF - 1 && Q1_MUTANT != 7) atomicExch(tk, 0);
  }
}
}
inline size_t attn_smem_bytes() { return sizeof(Smem); }
template <int L>
inline void attn_set_attr() {
  static bool done = false;
  if (!done) {
    cudaFuncSetAttribute(attn_kernel<L>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_ONE_PER_SM); cudaFuncSetAttribute(attn_kernel<L>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(attn_kernel<L>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    done = true;
  }
}
inline int attn_num_sms() {
  static int n = 0;
  if (!n) { int dev = 0; cudaGetDevice(&dev); cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev); }
  return n;
}
inline size_t attn_smem_for(int batch, int hkv, int nsplit) {
  (void)batch; (void)hkv; (void)nsplit;
  return sizeof(Smem);
}
static_assert(sizeof(Smem) <= SMEM_ONE_PER_SM, "smem");
template <int L>
inline bool attn_clusters_fit_t(int batch, int hkv, int nsplit, int cl) {
  attn_set_attr<L>();
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(nsplit, hkv / 2, batch);
  cfg.blockDim = dim3(NTHREADS, 1, 1);
  cfg.dynamicSmemBytes = attn_smem_for(batch, hkv, nsplit);
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = cl; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  int n = 0;
  if (cudaOccupancyMaxActiveClusters(&n, attn_kernel<L>, &cfg) != cudaSuccess) { cudaGetLastError(); return false; }
  return n >= batch * (hkv / 2) * (nsplit / cl);
}
template <int L>
inline int attn_choose_cluster_t(int batch, int hkv, int nsplit) {
  if (nsplit <= 1 || nsplit > MAX_CL_NP || (L != 1 && nsplit > MAX_CL)) return 0;
  return attn_clusters_fit_t<L>(batch, hkv, nsplit, nsplit) ? nsplit : 0;
}
inline int attn_choose_cluster(int batch, int q_len, int hkv, int nsplit) {
  return q_len == 1 ? attn_choose_cluster_t<1>(batch, hkv, nsplit) : attn_choose_cluster_t<8>(batch, hkv, nsplit);
}
inline void attn_plan_v9(int batch, int q_len, int hkv, int window, int max_kv, int num_sms, int* nsplit, int* cluster) {
  int ns = attn_choose_nsplit(batch, q_len, hkv, window, max_kv, num_sms);
  if (q_len == 1 && window && ns == MAX_CL) {
    const int tiles = (window - 1 + TN - 1) / TN;
    if (tiles >= 2 * MAX_CL_NP && attn_choose_cluster(batch, q_len, hkv, MAX_CL_NP)) ns = MAX_CL_NP;
  }
  if (q_len == 1 && !window && ns > GROUP) {
    int n8 = (ns / MAX_CL) * MAX_CL;
    while (n8 > GROUP && !attn_clusters_fit_t<1>(batch, hkv, n8, MAX_CL)) n8 -= MAX_CL;
    if (n8 > GROUP && n8 / MAX_CL <= GROUP * GROUP) { *nsplit = n8; *cluster = MAX_CL; return; }
  }
  *nsplit = ns;
  *cluster = attn_choose_cluster(batch, q_len, hkv, ns);
}
namespace q1 {
constexpr int SNW = 8;
#define Q1_SLIDE_MAX_UNITS 66
#define Q1_SLIDE_MIN_CL 2
#define Q1_SLIDE_PAD 0
#define Q1_FSPLIT_MAXU 1
#define Q1_SLIDE_PAIR 1
#define Q1_SLIDE_PAIR_MINU 32
#define Q1_SLIDE_SPLIT 1
inline size_t slide_smem_req(int window, int CL, bool pad = Q1_SLIDE_PAD) {
  size_t s = slide_smem<SNW>(window, CL);
  if (pad && s < 116 * 1024) s = 116 * 1024;
  return s;
}
inline void slide_set_attr(size_t smem) {
  static size_t done = 0;
  if (smem > done) {
    cudaFuncSetAttribute(slide_kernel<SNW>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem); cudaFuncSetAttribute(slide_kernel<SNW>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(slide_kernel<SNW>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    done = smem;
  }
}
inline void slidep_set_attr(size_t smem) {
  static size_t done = 0;
  if (smem > done) {
    cudaFuncSetAttribute(slidep_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem); cudaFuncSetAttribute(slidep_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    done = smem;
  }
}
inline void fsplit_set_attr() {
  static bool done = false;
  if (!done) {
    cudaFuncSetAttribute(fsplit_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fsplit_smem()); cudaFuncSetAttribute(fsplit_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    done = true;
  }
}
inline void full_set_attr() {
  static bool done = false;
  if (!done) {
    cudaFuncSetAttribute(full_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)full_smem()); cudaFuncSetAttribute(full_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    done = true;
  }
}
inline bool slide_fits(int batch, int hkv, int window, int CL, bool pad = Q1_SLIDE_PAD) {
  const size_t smem = slide_smem_req(window, CL, pad);
  slide_set_attr(smem);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(CL, hkv, batch);
  cfg.blockDim = dim3(SNW * 32, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = CL; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  int n = 0;
  if (cudaOccupancyMaxActiveClusters(&n, slide_kernel<SNW>, &cfg) != cudaSuccess) { cudaGetLastError(); return false; }
  return n >= batch * hkv;
}
#define Q1_FORCE_CL 0
#define Q1_FULL_V9_UNITS 1
inline bool plan(int batch, int hkv, int window, int num_sms, int* nsplit, int* cluster) {
  const int US = batch * hkv, U = batch * (hkv / 2);
  if (window && Q1_SLIDE_PAIR && U >= Q1_SLIDE_PAIR_MINU && U <= num_sms) {
    int NS = 1;
    while (NS < 16 && 2 * NS * U <= num_sms) NS *= 2;
    *nsplit = NS; *cluster = MODE_PAIR + NS; return true;
  }
  if (window && US <= Q1_SLIDE_MAX_UNITS) {
    for (int CL = (Q1_FORCE_CL ? Q1_FORCE_CL : 16); CL >= Q1_SLIDE_MIN_CL; CL >>= 1) {
      if (US * CL > num_sms) continue;
      if (CL > 1 && (Q1_SLIDE_SPLIT == 2 || (Q1_SLIDE_SPLIT == 1 && !slide_fits(batch, hkv, window, CL, true)))) {
        *nsplit = CL; *cluster = MODE_SPLIT + CL; return true;
      }
      if (CL == 1 || slide_fits(batch, hkv, window, CL)) { *nsplit = CL; *cluster = MODE_SLIDE + CL; return true; }
    }
  }
  if (!window && U <= Q1_FSPLIT_MAXU) {
    const int NS = num_sms / U < 199 ? num_sms / U : 199;
    *nsplit = NS; *cluster = MODE_FSPLIT + NS; return true;
  }
  if (!window && U <= Q1_FULL_V9_UNITS) return false;
  if (U <= num_sms * FNW) { *nsplit = num_sms; *cluster = MODE_FULL; return true; }
  return false;
}
inline cudaError_t launch(const AttnParams& p, cudaStream_t stream) {
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute at[2];
  int na = 0;
  if (p.cluster >= MODE_FULL) {
    full_set_attr();
    cfg.gridDim = dim3(p.nsplit, 1, 1);
    cfg.blockDim = dim3(FNW * 32, 1, 1);
    cfg.dynamicSmemBytes = full_smem();
  } else if (p.cluster >= MODE_FSPLIT) {
    fsplit_set_attr();
    cfg.gridDim = dim3(p.cluster - MODE_FSPLIT, p.hkv / 2, p.batch);
    cfg.blockDim = dim3(FSW * 32, 1, 1);
    cfg.dynamicSmemBytes = fsplit_smem();
  } else if (p.cluster >= MODE_PAIR) {
    const int NS = p.cluster - MODE_PAIR;
    size_t smem = slidep_smem(p.window, NS);
    if (smem < 116 * 1024) smem = 116 * 1024;
    slidep_set_attr(smem);
    cfg.gridDim = dim3(NS, p.hkv / 2, p.batch);
    cfg.blockDim = dim3(PW * 32, 1, 1);
    cfg.dynamicSmemBytes = smem;
  } else {
    const bool split = p.cluster >= MODE_SPLIT;
    const int CL = p.cluster - (split ? MODE_SPLIT : MODE_SLIDE);
    const size_t smem = slide_smem_req(p.window, CL, split || Q1_SLIDE_PAD);
    slide_set_attr(smem);
    cfg.gridDim = dim3(CL, p.hkv, p.batch);
    cfg.blockDim = dim3(SNW * 32, 1, 1);
    cfg.dynamicSmemBytes = smem;
    if (CL > 1 && !split) {
      at[na].id = cudaLaunchAttributeClusterDimension;
      at[na].val.clusterDim.x = CL; at[na].val.clusterDim.y = 1; at[na].val.clusterDim.z = 1;
      ++na;
    }
  }
  if (p.pdl) {
    at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[na].val.programmaticStreamSerializationAllowed = 1;
    ++na;
  }
  cfg.stream = stream;
  cfg.attrs = at;
  cfg.numAttrs = na;
  if (p.cluster >= MODE_FULL) return cudaLaunchKernelEx(&cfg, full_kernel, p);
  if (p.cluster >= MODE_FSPLIT) return cudaLaunchKernelEx(&cfg, fsplit_kernel, p);
  if (p.cluster >= MODE_PAIR) return cudaLaunchKernelEx(&cfg, slidep_kernel, p);
  return cudaLaunchKernelEx(&cfg, slide_kernel<SNW>, p);
}
}
inline void attn_plan(int batch, int q_len, int hkv, int window, int max_kv, int num_sms, int* nsplit, int* cluster) {
  if (q_len == 1 && q1::plan(batch, hkv, window, num_sms, nsplit, cluster)) return;
  attn_plan_v9(batch, q_len, hkv, window, max_kv, num_sms, nsplit, cluster);
}
static_assert(q1::MODE_FULL == 2000 && q1::MODE_SLIDE == 1000 && q1::MODE_SPLIT == 1500 && q1::MODE_PAIR == 1700 && q1::MODE_FSPLIT == 1800 && q1::NR == 16 && q1::RW == D + 4, "attn_workspace_floats");
template <int L>
inline cudaError_t attn_launch_t(const AttnParams& p, cudaStream_t stream) {
  attn_set_attr<L>();
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(p.nsplit, p.hkv / 2, p.batch);
  cfg.blockDim = dim3(NTHREADS, 1, 1);
  cfg.dynamicSmemBytes = attn_smem_for(p.batch, p.hkv, p.nsplit);
  cfg.stream = stream;
  cudaLaunchAttribute at[2];
  int na = 0;
  if (p.cluster) {
    at[na].id = cudaLaunchAttributeClusterDimension;
    at[na].val.clusterDim.x = p.cluster; at[na].val.clusterDim.y = 1; at[na].val.clusterDim.z = 1;
    ++na;
  }
  if (p.pdl) {
    at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[na].val.programmaticStreamSerializationAllowed = 1;
    ++na;
  }
  cfg.attrs = at;
  cfg.numAttrs = na;
  return cudaLaunchKernelEx(&cfg, attn_kernel<L>, p);
}
inline cudaError_t attn_launch(const AttnParams& p, cudaStream_t stream) {
  if (p.q_len == 1 && p.cluster >= q1::MODE_SLIDE) {
    AttnParams q = p;
    for (int i = 0; i < D / 2; ++i)
      q.inv_freq[i] = p.rope_theta != 0.0f ? 1.0f / powf(p.rope_theta, (float)(2 * i) / (float)D) : 0.0f;
    return q1::launch(q, stream);
  }
  if (p.q_len == 1) return attn_launch_t<1>(p, stream);
  if (p.q_len == 8) return attn_launch_t<8>(p, stream);
  return cudaErrorInvalidValue;
}
}













#include <algorithm>
namespace attn_verify {
constexpr int D = 64;
constexpr int QL = 8;
constexpr int TN = 64;
constexpr int ROWB = 128;
constexpr int TILE = TN * ROWB;
constexpr int NCONS = 256;
constexpr int NPW = 8;
constexpr int NTHR = NCONS + 32 * NPW;
constexpr int STAGE = 2 * TILE;
constexpr int MAXST = 8;
constexpr int MAXBP = 256;
constexpr int PF = 4;
constexpr int GD = 5;
constexpr int SLOT = 128 * (D + 2);
constexpr int MAXNC = 16;
constexpr int RCVW = D + 4;
#define AV_POLY 0
#define AV_PINGPONG 0
constexpr float LOG2E = 1.4426950408889634f;
constexpr float EPS = 1e-5f;
enum { MODE_CLUSTER = 0, MODE_STREAM = 1 };
struct VParams {
  muse_attn::AttnParams a;
  int mode, CL, NC, G, nst, BP, npairs;
  int dbg;
};
struct Lay { int qt, v16, ones, nt, rcv, bar, ustart, seqs, rope, misc, total; };
__host__ __device__ inline Lay layout(int nst, bool cluster) {
  Lay l;
  l.qt = nst * STAGE;
  l.v16 = l.qt + 2 * TILE;
  l.ones = l.v16 + 4 * TILE;
  l.nt = l.ones + TILE;
  l.rcv = l.nt + STAGE;
  l.bar = l.rcv + (cluster ? 128 * RCVW * 4 : 0);
  l.ustart = l.bar + 128;
  l.seqs = l.ustart + 4 * (MAXBP + 4);
  l.rope = l.seqs + 4 * MAXBP;
  l.misc = l.rope + 8 * 32 * 8;
  l.total = l.misc + 64 + 1024;
  return l;
}
__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ int swz(int row, int chunk) { return row * ROWB + ((chunk ^ (row & 7)) << 4); }
__device__ __forceinline__ void mbar_init(uint32_t a, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(a), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_wait_sleep(uint32_t a, uint32_t par) {
  asm volatile("{ .reg .pred p; W%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2; @!p bra W%=; }" ::"r"(a),
               "r"(par), "r"(100000) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t par) {




  asm volatile("{ .reg .pred p; W%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra W%=; }" ::"r"(a),
               "r"(par) : "memory");

}
__device__ __forceinline__ void mbar_arrive(uint32_t a) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(a) : "memory");
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int sz) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(sz) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
__device__ __forceinline__ void cp_async_arrive(uint32_t bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void named_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void griddep_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ uint32_t f8x2_to_h2(uint32_t x16) {
  __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)x16, __NV_E4M3);
  return (uint32_t)h.x | ((uint32_t)h.y << 16);
}
__device__ __forceinline__ void f8x4_to_h2x2(uint32_t w, uint32_t& lo, uint32_t& hi) {
  asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %2;\ncvt.rn.f16x2.e4m3x2 %0, l;\ncvt.rn.f16x2.e4m3x2 %1, h;\n}"
      : "=r"(lo), "=r"(hi) : "r"(w));
}
__device__ __forceinline__ float2 f8x2_to_f2(uint32_t x16) {
  const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)x16, __NV_E4M3);
  return __half22float2(*reinterpret_cast<const __half2*>(&hr));
}
__device__ __forceinline__ uint32_t f2_to_f8x2(float a, float b) {
  return (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint64_t gdesc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)(lbo >> 4) << 16) | ((uint64_t)(sbo >> 4) << 32) |
         (1ull << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void fence_regs(float (&d)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(d[i])::"memory");
}
#define AV_ACC32(d) \
  "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), \
      "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), \
      "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), \
      "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
#define AV_D32 \
  "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, " \
  "%23, %24, %25, %26, %27, %28, %29, %30, %31}"
__device__ __forceinline__ void wg_qk(float (&d)[32], uint64_t da, uint64_t db, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " AV_D32 ", %32, %33, p, 1, 1;\n}\n"
               : AV_ACC32(d)
               : "l"(da), "l"(db), "r"(scale_d));
}
__device__ __forceinline__ void wg_pv(float (&d)[36], const uint32_t (&a)[4], uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n72k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, "
               "%11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, "
               "%31, %32, %33, %34, %35}, {%36, %37, %38, %39}, %40, p, 1, 1, 1;\n}\n"
               : AV_ACC32(d), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
template <bool GLOBAL>
__device__ __forceinline__ void merge_rows_t(const float* s0, size_t stride, const float* const* sl, int n, int R, int c,
                                             float& m, float& l, float* ov) {
  m = -1e30f;
  l = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) ov[j] = 0.f;
  for (int k0 = 0; k0 < n; k0 += 4) {
    float2 ml[4];
    float4 a[4], b[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      ml[q] = make_float2(-1e30f, 0.f);
      a[q] = b[q] = make_float4(0.f, 0.f, 0.f, 0.f);
      if (k0 + q < n) {
        const float* s = GLOBAL ? s0 + (size_t)(k0 + q) * stride : sl[k0 + q];
        if (GLOBAL) {
          ml[q] = __ldcg(reinterpret_cast<const float2*>(s + 128 * D + 2 * R));
          a[q] = __ldcg(reinterpret_cast<const float4*>(s + R * D + 8 * c));
          b[q] = __ldcg(reinterpret_cast<const float4*>(s + R * D + 8 * c + 4));
        } else {
          ml[q] = *reinterpret_cast<const float2*>(s + 128 * D + 2 * R);
          a[q] = *reinterpret_cast<const float4*>(s + R * D + 8 * c);
          b[q] = *reinterpret_cast<const float4*>(s + R * D + 8 * c + 4);
        }
      }
    }
    float mn = m;
#pragma unroll
    for (int q = 0; q < 4; ++q) mn = fmaxf(mn, ml[q].x);
    const float x = exp2f(m - mn);
    l *= x;
#pragma unroll
    for (int j = 0; j < 8; ++j) ov[j] *= x;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float y = exp2f(ml[q].x - mn);
      l += ml[q].y * y;
      ov[0] += a[q].x * y; ov[1] += a[q].y * y; ov[2] += a[q].z * y; ov[3] += a[q].w * y;
      ov[4] += b[q].x * y; ov[5] += b[q].y * y; ov[6] += b[q].z * y; ov[7] += b[q].w * y;
    }
    m = mn;
  }
}
__device__ __noinline__ void merge_global(const float* s0, int n, int R, int c, float& m, float& l, float* ov) {
  merge_rows_t<true>(s0, SLOT, nullptr, n, R, c, m, l, ov);
}
__device__ __noinline__ void merge_dsmem(const float* const* sl, int n, int R, int c, float& m, float& l, float* ov) {
  merge_rows_t<false>(nullptr, 0, sl, n, R, c, m, l, ov);
}
__device__ __noinline__ void epilogue_item(const muse_attn::AttnParams& p, int b, int pair, int R, int c,
                                              float l, const float* ov, float vscale) {
  const int h2 = R >> 6, r = R & 63, tok = r >> 3;
  const int qh = (pair * 2 + h2) * 8 + (r & 7), t = b * QL + tok;
  const float inv = vscale / l;
  float a[8], ss = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) { a[j] = ov[j] * inv; ss += a[j] * a[j]; }
  const int lane = threadIdx.x & 31;
  const unsigned gm = 0xFFu << (lane & 24);
  ss += __shfl_xor_sync(gm, ss, 1);
  ss += __shfl_xor_sync(gm, ss, 2);
  ss += __shfl_xor_sync(gm, ss, 4);
  const float rs = rsqrtf(ss * (1.0f / D) + EPS);
  const uint4 graw =
      *reinterpret_cast<const uint4*>(p.qkv + (size_t)t * p.qkv_stride + (p.hq + 2 * p.hkv) * D + qh * D + 8 * c);
  const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&graw);
  uint4 oraw;
  __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&oraw);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 g = __bfloat1622float2(gb[j]);
    ob[j] = __floats2bfloat162_rn(__fdividef(a[2 * j] * rs, 1.0f + __expf(-g.x)), __fdividef(a[2 * j + 1] * rs, 1.0f + __expf(-g.y)));
  }
  *reinterpret_cast<uint4*>(p.out + (size_t)t * (p.hq * D) + qh * D + 8 * c) = oraw;
}
__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
constexpr int PSTRIDE = 16 + 4 * 64;
#define AV_STAMP(k) \
  do { if (p.probe != nullptr) { p.probe[(size_t)blockIdx.x * PSTRIDE + (k)] = gtimer(); \
       p.probe[(size_t)blockIdx.x * PSTRIDE + 16 + (k)] = clock64(); } } while (0)






__device__ __forceinline__ int owner_of(long long u, long long U, int G) { return (int)(((u + 1) * G - 1) / U); }
__device__ __forceinline__ float exp2_poly(float x) {
  x = fmaxf(x, -126.f);
  const float t = x + 12582912.f;
  const float n = t - 12582912.f, f = x - n;
  float p = fmaf(f, 0.0555041086648216f, 0.2402264923172690f);
  p = fmaf(p, f, 0.6931471805599453f);
  p = fmaf(p, f, 1.0f);
  return __int_as_float(__float_as_int(p) + (__float_as_int(t) << 23));
}
__device__ __forceinline__ uint32_t ex2_h2(uint32_t x) {
  uint32_t y;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(x));
  return y;
}
__device__ __forceinline__ void wg_wait1() { asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory"); }
template <int MODE>
__global__ void __launch_bounds__(NTHR, 1) verify_kernel(const __grid_constant__ VParams vp) {
  const muse_attn::AttnParams& p = vp.a;
  extern __shared__ uint8_t smraw[];
  uint8_t* sm = smraw + ((1024u - (su32(smraw) & 1023u)) & 1023u);
  const int nst = vp.nst;
  const Lay LY = layout(nst, MODE == MODE_CLUSTER);
  int* ustart = reinterpret_cast<int*>(sm + LY.ustart);
  int* seqs = reinterpret_cast<int*>(sm + LY.seqs);
  int* misc = reinterpret_cast<int*>(sm + LY.misc);
  float2* ropet = reinterpret_cast<float2*>(sm + LY.rope);
  const uint32_t bar_full = su32(sm + LY.bar), bar_empty = bar_full + 64;
  asm volatile("griddepcontrol.launch_dependents;");
  if (threadIdx.x == 0) AV_STAMP(0);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int BP = vp.BP, npairs = vp.npairs;
  if (warp == 0) {
    for (int b = lane; b < p.batch; b += 32) seqs[b] = p.seq_lens[b];
    __syncwarp();
    int carry = 0;
    for (int b0 = 0; b0 < BP; b0 += 32) {
      const int bp = b0 + lane;
      int n = 0;
      if (bp < BP) {
        const int seq = seqs[bp / npairs];
        const int span = p.window ? min(seq, p.window - 1) : seq;
        n = (span + TN - 1) / TN + 1;
      }
      int incl = n;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, incl, o);
        if (lane >= o) incl += y;
      }
      if (bp < BP) ustart[bp] = carry + incl - n;
      carry += __shfl_sync(0xffffffffu, incl, 31);
    }
    if (lane == 0) ustart[BP] = carry;
  }
  {
    uint8_t* ones = sm + LY.ones;
    for (int i = tid; i < TN * ROWB / 16; i += NTHR) {
      const int r = i >> 3, c = i & 7;
      *reinterpret_cast<uint4*>(ones + r * ROWB + c * 16) = make_uint4(c == (r & 7) ? 0x3C00u : 0u, 0, 0, 0);
    }
    for (int i = tid; i < STAGE / 16; i += NTHR) reinterpret_cast<uint4*>(sm + LY.nt)[i] = make_uint4(0, 0, 0, 0);
    fence_async_smem();
  }
  if (tid == 32) {
    for (int i = 0; i < nst; ++i) {
      mbar_init(bar_full + 8 * i, NPW);
      mbar_init(bar_empty + 8 * i, 8);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (MODE == MODE_CLUSTER) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  int u0, u1, cbp = 0, crank = 0, ccl = 0;
  const long long U = ustart[BP];
  if (MODE == MODE_STREAM) {
    const int ge = (int)min((long long)vp.G, U);
    u0 = blockIdx.x < ge ? (int)(U * blockIdx.x / ge) : 0;
    u1 = blockIdx.x < ge ? (int)(U * (blockIdx.x + 1) / ge) : 0;
  } else {
    const int NS = vp.CL * vp.NC, s = blockIdx.x % NS;
    cbp = blockIdx.x / NS;
    crank = s % vp.CL;
    ccl = s / vp.CL;
    const int a = ustart[cbp], n = ustart[cbp + 1] - a;
    u0 = a + (int)((long long)n * s / NS);
    u1 = a + (int)((long long)n * (s + 1) / NS);
  }
  const int nu = u1 - u0;
  if (tid == 0) AV_STAMP(1);
  auto find_bp = [&](int u) {
    int lo = 0, hi = BP - 1;
    while (lo < hi) {
      const int mid = (lo + hi + 1) >> 1;
      if (ustart[mid] <= u) lo = mid; else hi = mid - 1;
    }
    return lo;
  };
  const int row_stride = p.hkv * D;
  const int pshift = 31 - __clz(p.page_size);
  const float kscale = *p.k_scale, vscale = *p.v_scale;
  const bool rope = p.rope_theta != 0.0f;
  float o[36], m_r[2], l_r[2];
#pragma unroll
  for (int i = 0; i < 36; ++i) o[i] = 0.f;
  m_r[0] = m_r[1] = -1e30f;
  l_r[0] = l_r[1] = 0.f;
  const int h = (warp >> 2) & 1, wq = warp & 3, ti = tid & 127, c4 = lane & 3, g8 = lane >> 2;
  if (warp >= 8) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 56;");
    if (tid == NCONS) AV_STAMP(11);
    const int pt = tid - NCONS;
    if (nu > 0) {
      const int jt = pt >> 2, cq = 2 * (pt & 3);
      const uint32_t soff0 = swz(jt, cq), soff1 = swz(jt, cq + 1);
      const size_t vdelta = (size_t)(p.v_cache - p.k_cache);
      const int pmask = p.page_size - 1;
      int st = 0, ph = 0, nused = 0, npub = 0, pst = 0;
      auto publish = [&]() {
        fence_async_smem();
        __syncwarp();
        if ((pt & 31) == 0) mbar_arrive(bar_full + 8 * pst);
        ++npub;
        if (++pst == nst) pst = 0;
      };
      for (int ua = u0; ua < u1;) {
        const int bp = find_bp(ua), b = bp / npairs, pair = bp - b * npairs;
        const int beg = ustart[bp], last = ustart[bp + 1] - 1, ub = min(u1, last + 1);
        const int nc = min(ub, last) - ua;
        const int seq = seqs[b];
        const int pos0 = (p.window ? max(0, seq - (p.window - 1)) : 0) + (ua - beg) * TN + jt;
        const int32_t* ptrow = p.page_table + (size_t)b * p.pt_stride;
        const uint8_t* kb = p.k_cache + pair * ROWB + cq * 16;
        int pg[PF];
#pragma unroll
        for (int k = 0; k < PF; ++k) {
          const int pos = pos0 + k * TN;
          pg[k] = (k < nc && pos < seq) ? __ldg(ptrow + (pos >> pshift)) : 0;
        }
        if (pt == 0 && ua == u0) AV_STAMP(12);
        for (int i0 = 0; i0 < nc; i0 += PF) {
#pragma unroll
          for (int k = 0; k < PF; ++k) {
            const int i = i0 + k;
            if (i < nc) {
              if (nused >= nst) mbar_wait_sleep(bar_empty + 8 * st, ph ^ 1);
              const int pos = pos0 + i * TN;
              const bool v = pos < seq && !(vp.dbg & 4);
              const uint32_t ks0 = su32(sm + st * STAGE);
              const uint8_t* src = kb + (size_t)(v ? (((uint32_t)pg[k] << pshift) + (uint32_t)(pos & pmask)) : 0u) * row_stride;
              cp_async16(ks0 + soff0, src, v ? 16 : 0);
              cp_async16(ks0 + soff1, src + 16, v ? 16 : 0);
              cp_async16(ks0 + TILE + soff0, src + vdelta, v ? 16 : 0);
              cp_async16(ks0 + TILE + soff1, src + vdelta + 16, v ? 16 : 0);
              cp_async_commit();
              if (nused == 0 && pt == 0) AV_STAMP(6);
              ++nused;
              if (++st == nst) { st = 0; ph ^= 1; }
              if (nused >= GD) {
                cp_async_wait<GD - 1>();
                publish();
              }
              const int pn = pos + PF * TN;
              pg[k] = (i + PF < nc && pn < seq) ? __ldg(ptrow + (pn >> pshift)) : 0;
            }
          }
        }
        ua = ub;
      }
      while (npub < nused) {
        const int left = nused - npub - 1;
        if (left >= 4) cp_async_wait<4>();
        else if (left == 3) cp_async_wait<3>();
        else if (left == 2) cp_async_wait<2>();
        else if (left == 1) cp_async_wait<1>();
        else cp_async_wait<0>();
        publish();
      }
      if (pt == 0) AV_STAMP(7);
    }
    if (MODE == MODE_CLUSTER) {
      asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
      cooperative_groups::this_cluster().sync();
    }
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 200;");
    uint8_t* qt = sm + LY.qt + h * TILE;
    const uint32_t v16b = su32(sm + LY.v16) + h * 2 * TILE;
    const uint32_t ones0 = su32(sm + LY.ones);
    const float sc = p.qk_scale * p.sm_scale * LOG2E * kscale;
    griddep_wait();
    if (tid == 0) AV_STAMP(14);
    if (MODE == MODE_CLUSTER) {
      const int CL = vp.CL, b = cbp / npairs, pair = cbp % npairs;
      for (int it = tid; it < 1024 / CL; it += NCONS) {
        const int R = (it >> 3) * CL + crank, c = it & 7, h2 = R >> 6, r = R & 63;
        const int qh = (pair * 2 + h2) * 8 + (r & 7), t = b * QL + (r >> 3);
        asm volatile("prefetch.global.L1 [%0];" ::"l"(p.qkv + (size_t)t * p.qkv_stride + (p.hq + 2 * p.hkv) * D + qh * D + 8 * c));
      }
    }
    auto finish_stream = [&](int bp) {
      float lt[2];
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        float x = l_r[e];
        x += __shfl_xor_sync(0xffffffffu, x, 1);
        x += __shfl_xor_sync(0xffffffffu, x, 2);
        lt[e] = x;
      }
      const int b = bp / npairs, pair = bp % npairs;
      const int ge = (int)min((long long)vp.G, U);
      const int cf = owner_of(ustart[bp], U, ge), cl = owner_of(ustart[bp + 1] - 1, U, ge);
      const int k = cl - cf + 1;
      if (k == 1) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int r = 16 * wq + g8 + 8 * e, tok = r >> 3;
          const int qh = (pair * 2 + h) * 8 + (r & 7), t = b * QL + tok;
          const float inv = vscale / lt[e];
          float ss = 0.f;
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const float x0 = o[4 * j + 2 * e] * inv, x1 = o[4 * j + 2 * e + 1] * inv;
            ss += x0 * x0 + x1 * x1;
          }
          ss += __shfl_xor_sync(0xffffffffu, ss, 1);
          ss += __shfl_xor_sync(0xffffffffu, ss, 2);
          const float rs = rsqrtf(ss * (1.0f / D) + EPS) * inv;
          const __nv_bfloat16* gp = p.qkv + (size_t)t * p.qkv_stride + (p.hq + 2 * p.hkv) * D + qh * D + 2 * c4;
          __nv_bfloat16* op = p.out + (size_t)t * (p.hq * D) + qh * D + 2 * c4;
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const float2 g = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gp + 8 * j));
            *reinterpret_cast<__nv_bfloat162*>(op + 8 * j) =
                __floats2bfloat162_rn(__fdividef(o[4 * j + 2 * e] * rs, 1.0f + __expf(-g.x)),
                                      __fdividef(o[4 * j + 2 * e + 1] * rs, 1.0f + __expf(-g.y)));
          }
        }
        return;
      }
      float* slot = p.ws + (size_t)(blockIdx.x + bp) * SLOT;
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int R = h * 64 + 16 * wq + g8 + 8 * e;
#pragma unroll
        for (int j = 0; j < 8; ++j)
          __stcg(reinterpret_cast<float2*>(slot + R * D + 8 * j + 2 * c4), make_float2(o[4 * j + 2 * e], o[4 * j + 2 * e + 1]));
        if (c4 == 0) __stcg(reinterpret_cast<float2*>(slot + 128 * D + 2 * R), make_float2(m_r[e], lt[e]));
      }
      __threadfence();
      named_bar(1, NCONS);
      if (tid == 0) {
        const int prev = atomicAdd(p.tickets + bp, 1);
        misc[0] = (prev == k - 1);
        if (prev == k - 1) p.tickets[bp] = 0;
      }
      named_bar(1, NCONS);
      if (misc[0]) {
        __threadfence();
        const float* s0 = p.ws + (size_t)(cf + bp) * SLOT;
        for (int it = tid; it < 128 * 8; it += NCONS) {
          float m, l, ov[8];
          merge_global(s0, k, it >> 3, it & 7, m, l, ov);
          epilogue_item(p, b, pair, it >> 3, it & 7, l, ov, vscale);
        }
      }
      named_bar(1, NCONS);
    };
    auto build_new = [&](int b, int pair) {
      const int v = tid >> 4, part = tid & 15, tok = v >> 1, h2 = v & 1, kvh = pair * 2 + h2, t = b * QL + tok;
      const __nv_bfloat16* rowp = p.qkv + (size_t)t * p.qkv_stride;
      const uint2 kr = *reinterpret_cast<const uint2*>(rowp + (p.hq + kvh) * D + 4 * part);
      const uint2 vr = *reinterpret_cast<const uint2*>(rowp + (p.hq + p.hkv + kvh) * D + 4 * part);
      const int64_t loc = p.cache_loc[t];
      float k[4], vv[4];
      {
        const float2 k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr.x));
        const float2 k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr.y));
        const float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr.x));
        const float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr.y));
        k[0] = k01.x; k[1] = k01.y; k[2] = k23.x; k[3] = k23.y;
        vv[0] = v01.x; vv[1] = v01.y; vv[2] = v23.x; vv[3] = v23.y;
      }
      float ss = k[0] * k[0] + k[1] * k[1] + k[2] * k[2] + k[3] * k[3];
#pragma unroll
      for (int o2 = 1; o2 < 16; o2 <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o2);
      const float rs = rsqrtf(ss * (1.0f / D) + EPS);
#pragma unroll
      for (int i = 0; i < 4; ++i) k[i] *= rs;
      if (rope) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const float2 cs = ropet[tok * 32 + 2 * part + i];
          const float e = k[2 * i], od = k[2 * i + 1];
          k[2 * i] = e * cs.x - od * cs.y;
          k[2 * i + 1] = e * cs.y + od * cs.x;
        }
      }
      const float ik = 1.0f / kscale, iv = 1.0f / vscale;
      const uint32_t k8 = f2_to_f8x2(k[0] * ik, k[1] * ik) | (f2_to_f8x2(k[2] * ik, k[3] * ik) << 16);
      const uint32_t v8 = f2_to_f8x2(vv[0] * iv, vv[1] * iv) | (f2_to_f8x2(vv[2] * iv, vv[3] * iv) << 16);
      *reinterpret_cast<uint32_t*>(p.k_cache + (size_t)loc * row_stride + kvh * D + 4 * part) = k8;
      *reinterpret_cast<uint32_t*>(p.v_cache + (size_t)loc * row_stride + kvh * D + 4 * part) = v8;
      const int byte = h2 * D + 4 * part, off = swz(tok, byte >> 4) + (byte & 15);
      *reinterpret_cast<uint32_t*>(sm + LY.nt + off) = k8;
      *reinterpret_cast<uint32_t*>(sm + LY.nt + TILE + off) = v8;
    };
    auto prep_q = [&](int bp, bool has_new) {
      const int b = bp / npairs, pair = bp % npairs;
      named_bar(1, NCONS);
      if (rope) {
        const int tok = tid >> 5, pi = tid & 31;
        const float inv_freq = 1.0f / powf(p.rope_theta, (float)(2 * pi) / (float)D);
        float sn, cs;
        sincosf((float)p.positions[b * QL + tok] * inv_freq, &sn, &cs);
        ropet[tok * 32 + pi] = make_float2(cs, sn);
      }
      named_bar(1, NCONS);
      if (has_new) build_new(b, pair);
      const int r = ti >> 1, half = ti & 1, tok = r >> 3;
      const int qh = (pair * 2 + h) * 8 + (r & 7), t = b * QL + tok;
      const uint4* src = reinterpret_cast<const uint4*>(p.qkv + (size_t)t * p.qkv_stride + qh * D + 32 * half);
      float x[32];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint4 w = src[k];
        const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&w);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 f = __bfloat1622float2(bw[j]);
          x[8 * k + 2 * j] = f.x;
          x[8 * k + 2 * j + 1] = f.y;
        }
      }
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 32; ++i) ss += x[i] * x[i];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      const float rs = rsqrtf(ss * (1.0f / D) + EPS);
#pragma unroll
      for (int i = 0; i < 32; ++i) x[i] *= rs;
      if (rope) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          const float2 cs = ropet[tok * 32 + 16 * half + i];
          const float e = x[2 * i], od = x[2 * i + 1];
          x[2 * i] = e * cs.x - od * cs.y;
          x[2 * i + 1] = e * cs.y + od * cs.x;
        }
      }
      uint32_t q8[8], l8[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const uint32_t a = f2_to_f8x2(x[4 * k], x[4 * k + 1]), b2 = f2_to_f8x2(x[4 * k + 2], x[4 * k + 3]);
        q8[k] = a | (b2 << 16);
        const float2 ha = f8x2_to_f2(a), hb = f8x2_to_f2(b2);
        l8[k] = f2_to_f8x2(x[4 * k] - ha.x, x[4 * k + 1] - ha.y) | (f2_to_f8x2(x[4 * k + 2] - hb.x, x[4 * k + 3] - hb.y) << 16);
      }
      const int ch0 = 4 * h + 2 * half, cl0 = 4 * (1 - h) + 2 * half;
      *reinterpret_cast<uint4*>(qt + swz(r, ch0)) = make_uint4(q8[0], q8[1], q8[2], q8[3]);
      *reinterpret_cast<uint4*>(qt + swz(r, ch0 + 1)) = make_uint4(q8[4], q8[5], q8[6], q8[7]);
      *reinterpret_cast<uint4*>(qt + swz(r, cl0)) = make_uint4(l8[0], l8[1], l8[2], l8[3]);
      *reinterpret_cast<uint4*>(qt + swz(r, cl0 + 1)) = make_uint4(l8[4], l8[5], l8[6], l8[7]);
      fence_async_smem();
      if (has_new) named_bar(1, NCONS);
      else named_bar(2 + h, 128);
    };
    float s[32];
#pragma unroll
    for (int k = 0; k < 32; ++k) s[k] = 0.f;
    uint32_t pa0[4][4], pa1[4][4];
    const uint64_t dq = gdesc(su32(qt), 16, 1024);
    int st = 0, ph = 0;
    auto advance = [&]() { if (++st == nst) { st = 0; ph ^= 1; } };
    const uint64_t dk0 = gdesc(su32(sm), 16, 1024);
    auto issue_qk = [&](int off) {
      const uint64_t dk = dk0 + (uint64_t)(off >> 4);
      wg_fence();
      wg_qk(s, dq + 2 * (2 * h), dk + 2 * (2 * h), 0);
      wg_qk(s, dq + 2 * (2 * h + 1), dk + 2 * (2 * h + 1), 1);
      wg_qk(s, dq + 2 * (2 * (1 - h)), dk + 2 * (2 * h), 1);
      wg_qk(s, dq + 2 * (2 * (1 - h) + 1), dk + 2 * (2 * h + 1), 1);
      wg_commit();
    };
    const uint64_t dv0 = gdesc(v16b, ones0 - v16b, 1024), dv1 = gdesc(v16b + TILE, ones0 - (v16b + TILE), 1024);
    auto issue_pv = [&](const uint32_t (&pa)[4][4], int buf) {
      const uint64_t dv = buf ? dv1 : dv0;
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) wg_pv(o, pa[kk], dv + (uint64_t)(128 * kk));
      wg_commit();
    };
    const int jr = (ti & 7) + 8 * (ti >> 4), hfv = (ti >> 3) & 1;
    auto conv_v = [&](int off, int buf) {
      const uint8_t* vs = sm + off + TILE;
      uint8_t* vd = sm + LY.v16 + (2 * h + buf) * TILE;
      const uint4 w0 = *reinterpret_cast<const uint4*>(vs + swz(jr, 4 * h + 2 * hfv));
      const uint4 w1 = *reinterpret_cast<const uint4*>(vs + swz(jr, 4 * h + 2 * hfv + 1));
      uint4 a, b2;
      f8x4_to_h2x2(w0.x, a.x, a.y); f8x4_to_h2x2(w0.y, a.z, a.w);
      f8x4_to_h2x2(w0.z, b2.x, b2.y); f8x4_to_h2x2(w0.w, b2.z, b2.w);
      *reinterpret_cast<uint4*>(vd + swz(jr, 4 * hfv)) = a;
      *reinterpret_cast<uint4*>(vd + swz(jr, 4 * hfv + 1)) = b2;
      f8x4_to_h2x2(w1.x, a.x, a.y); f8x4_to_h2x2(w1.y, a.z, a.w);
      f8x4_to_h2x2(w1.z, b2.x, b2.y); f8x4_to_h2x2(w1.w, b2.z, b2.w);
      *reinterpret_cast<uint4*>(vd + swz(jr, 4 * hfv + 2)) = a;
      *reinterpret_cast<uint4*>(vd + swz(jr, 4 * hfv + 3)) = b2;
    };
    auto release = [&](int s_) {
      __syncwarp();
      if (lane == 0) asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];" ::"r"(bar_empty + 8 * s_) : "memory");
    };
    auto pp_sync = [&]() { if (AV_PINGPONG) named_bar(4 + h, NCONS); };
    auto pp_arrive = [&]() { if (AV_PINGPONG) named_arrive(4 + (1 - h), NCONS); };
    if (AV_PINGPONG && h == 1) named_arrive(4, NCONS);
    bool first = true;
    int u = u0;
    while (u < u1) {
      const int bp = find_bp(u);
      const int ua = u, ub = min(u1, ustart[bp + 1]), n = ub - ua;
      const int seq = seqs[bp / npairs];
      const int base = p.window ? max(0, seq - (p.window - 1)) : 0;
      const int t0 = ua - ustart[bp], tnew = ustart[bp + 1] - ustart[bp] - 1;
      prep_q(bp, ub == ustart[bp + 1]);
#pragma unroll
      for (int k = 0; k < 36; ++k) o[k] = 0.f;
      m_r[0] = m_r[1] = -1e30f;
      l_r[0] = l_r[1] = 0.f;
      if (vp.dbg & 1) {
        for (int j = 0; j < n; ++j) {
          if (t0 + j == tnew) continue;
          mbar_wait(bar_full + 8 * st, ph);
          release(st);
          advance();
        }
        u = ub;
        continue;
      }
      auto softmax = [&](uint32_t (&pa)[4][4], int t, float (&alpha)[2]) -> bool {
        const bool is_new = (t == tnew);
        const int kp0 = base + t * TN;
        const int nvalid = is_new ? QL : min(TN, seq - kp0);
        const bool need_mask = is_new || nvalid < TN || (p.window && kp0 <= seq + (QL - 1) - p.window);
        if (need_mask) {
          int lo[2], hi[2];
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int tq = 2 * wq + e;
            lo[e] = (!is_new && p.window) ? max(0, seq + tq - p.window + 1 - kp0) : 0;
            hi[e] = is_new ? tq + 1 : nvalid;
          }
#pragma unroll
          for (int jj = 0; jj < 8; ++jj) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const int col = 8 * jj + 2 * c4 + (e & 1);
              s[4 * jj + e] = (col >= lo[e >> 1] && col < hi[e >> 1]) ? s[4 * jj + e] : -INFINITY;
            }
          }
        }
        bool moved = false;
        float mx[2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          float t8[8];
#pragma unroll
          for (int jj = 0; jj < 8; ++jj) t8[jj] = fmaxf(s[4 * jj + 2 * e], s[4 * jj + 2 * e + 1]);
#pragma unroll
          for (int w = 4; w >= 1; w >>= 1)
#pragma unroll
            for (int jj = 0; jj < w; ++jj) t8[jj] = fmaxf(t8[jj], t8[jj + w]);
          mx[e] = fmaxf(t8[0], __shfl_xor_sync(0xffffffffu, t8[0], 1));
          mx[e] = fmaxf(mx[e], __shfl_xor_sync(0xffffffffu, mx[e], 2)) * sc;
        }
        if (__any_sync(0xffffffffu, mx[0] > m_r[0] + 8.f || mx[1] > m_r[1] + 8.f)) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const float mn = fmaxf(m_r[e], mx[e]);
            alpha[e] = ex2(m_r[e] - mn);
            m_r[e] = mn;
          }
          moved = true;
        }
        const float nm[2] = {-m_r[0], -m_r[1]};
#pragma unroll
        for (int q = 0; q < 32; ++q) s[q] = fmaf(s[q], sc, nm[(q >> 1) & 1]);
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            if (kk < AV_POLY) {
              pa[kk][i] = pack_h2(exp2_poly(s[8 * kk + 2 * i]), exp2_poly(s[8 * kk + 2 * i + 1]));
            } else {
              pa[kk][i] = ex2_h2(pack_h2(s[8 * kk + 2 * i], s[8 * kk + 2 * i + 1]));
            }
          }
        }
        return moved;
      };
      auto rescale_o = [&](const float (&alpha)[2]) {
#pragma unroll
        for (int jj = 0; jj < 9; ++jj) {
          o[4 * jj] *= alpha[0]; o[4 * jj + 1] *= alpha[0];
          o[4 * jj + 2] *= alpha[1]; o[4 * jj + 3] *= alpha[1];
        }
      };
      float al[2] = {1.f, 1.f};
      {
        const bool isn = (t0 == tnew);
        const int off = isn ? LY.nt : st * STAGE;
        if (!isn) mbar_wait(bar_full + 8 * st, ph);
        if (first && tid == 0) AV_STAMP(2);
        first = false;
        pp_sync();
        issue_qk(off);
        pp_arrive();
        wg_wait0();
        fence_regs(s);
        conv_v(off, 0);
        if (!isn) { release(st); advance(); }
        fence_async_smem();
        named_bar(2 + h, 128);
        softmax(pa0, t0, al);
      }
      auto unit_step = [&](uint32_t (&pn)[4][4], const uint32_t (&pp)[4][4], int j) {
        const bool isn = (t0 + j == tnew);
        const int off = isn ? LY.nt : st * STAGE;
        if (!isn) mbar_wait(bar_full + 8 * st, ph);
        pp_sync();
        issue_qk(off);
        issue_pv(pp, (j - 1) & 1);
        pp_arrive();
        conv_v(off, j & 1);
        fence_async_smem();
        wg_wait1();
        fence_regs(s);
        if (!isn) { release(st); advance(); }
        named_bar(2 + h, 128);
        const bool moved = softmax(pn, t0 + j, al);
        wg_wait0();
        fence_regs(o);
        if (moved) rescale_o(al);
      };
      for (int j = 1; j < n; j += 2) {
        unit_step(pa1, pa0, j);
        if (j + 1 < n) unit_step(pa0, pa1, j + 1);
      }
      pp_sync();
      if ((n - 1) & 1) issue_pv(pa1, 1);
      else issue_pv(pa0, 0);
      pp_arrive();
      wg_wait0();
      fence_regs(o);
      u = ub;
      l_r[0] = o[32];
      l_r[1] = o[34];
      if (MODE == MODE_STREAM) finish_stream(bp);
    }
    if (tid == 0) AV_STAMP(3);
    if (MODE == MODE_CLUSTER) {
      namespace cg = cooperative_groups;
      cg::cluster_group cluster = cg::this_cluster();
      const int CL = vp.CL, NC = vp.NC, RPC = 128 / CL;
      const int b = cbp / npairs, pair = cbp % npairs;
      float* rcv = reinterpret_cast<float*>(sm + LY.rcv);
      asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        float x = l_r[e];
        x += __shfl_xor_sync(0xffffffffu, x, 1);
        x += __shfl_xor_sync(0xffffffffu, x, 2);
        const int R = h * 64 + 16 * wq + g8 + 8 * e;
        float* dst = (float*)cluster.map_shared_rank(rcv, R % CL) + (crank * RPC + R / CL) * RCVW;
#pragma unroll
        for (int j = 0; j < 8; ++j)
          *reinterpret_cast<float2*>(dst + 8 * j + 2 * c4) = make_float2(o[4 * j + 2 * e], o[4 * j + 2 * e + 1]);
        if (c4 == 0) *reinterpret_cast<float2*>(dst + D) = make_float2(m_r[e], x);
      }
      if (tid == 0) AV_STAMP(8);
      cluster.sync();
      if (tid == 0) AV_STAMP(9);
      const int nitems = RPC * 8;
      float* slot = p.ws + ((size_t)cbp * NC + ccl) * SLOT;
      for (int it = tid; it < nitems; it += NCONS) {
        const int ri = it >> 3, c = it & 7, R = ri * CL + crank;
        float m = -1e30f, l = 0.f, ov[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) ov[j] = 0.f;
        for (int k = 0; k < CL; ++k) {
          const float* sp = rcv + (k * RPC + ri) * RCVW;
          const float2 ml = *reinterpret_cast<const float2*>(sp + D);
          const float4 a = *reinterpret_cast<const float4*>(sp + 8 * c), b4 = *reinterpret_cast<const float4*>(sp + 8 * c + 4);
          const float mn = fmaxf(m, ml.x), x = exp2f(m - mn), y = exp2f(ml.x - mn);
          l = l * x + ml.y * y;
          ov[0] = ov[0] * x + a.x * y; ov[1] = ov[1] * x + a.y * y; ov[2] = ov[2] * x + a.z * y; ov[3] = ov[3] * x + a.w * y;
          ov[4] = ov[4] * x + b4.x * y; ov[5] = ov[5] * x + b4.y * y; ov[6] = ov[6] * x + b4.z * y; ov[7] = ov[7] * x + b4.w * y;
          m = mn;
        }
        if (NC == 1) {
          epilogue_item(p, b, pair, R, c, l, ov, vscale);
        } else {
          __stcg(reinterpret_cast<float4*>(slot + R * D + 8 * c), make_float4(ov[0], ov[1], ov[2], ov[3]));
          __stcg(reinterpret_cast<float4*>(slot + R * D + 8 * c + 4), make_float4(ov[4], ov[5], ov[6], ov[7]));
          if (c == 0) __stcg(reinterpret_cast<float2*>(slot + 128 * D + 2 * R), make_float2(m, l));
        }
      }
      if (tid == 0) AV_STAMP(10);
      if (NC > 1) {
        __threadfence();
        named_bar(1, NCONS);
        if (tid == 0) {
          int* tk = p.tickets + cbp * CL + crank;
          const int prev = atomicAdd(tk, 1);
          misc[0] = (prev == NC - 1);
          if (prev == NC - 1) *tk = 0;
        }
        named_bar(1, NCONS);
        if (misc[0]) {
          __threadfence();
          const float* s0 = p.ws + (size_t)cbp * NC * SLOT;
          for (int it = tid; it < nitems; it += NCONS) {
            const int R = (it >> 3) * CL + crank, c = it & 7;
            float m, l, ov[8];
            merge_global(s0, NC, R, c, m, l, ov);
            epilogue_item(p, b, pair, R, c, l, ov, vscale);
          }
        }
      }
    }
  }
  if (tid == 0) AV_STAMP(5);
}
struct Plan { int mode, CL, NC, G, nst, BP; size_t smem; };
inline int num_sms() {
  static int n = 0;
  if (!n) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
  }
  return n;
}
inline void init_attrs() {
  static bool done = false;
  if (done) return;
  done = true;
  cudaFuncSetAttribute(verify_kernel<MODE_CLUSTER>, cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024); cudaFuncSetAttribute(verify_kernel<MODE_CLUSTER>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  cudaFuncSetAttribute(verify_kernel<MODE_STREAM>, cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024); cudaFuncSetAttribute(verify_kernel<MODE_STREAM>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  cudaFuncSetAttribute(verify_kernel<MODE_CLUSTER>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
}
inline int max_clusters(int CL, int nst) {
  static int cache[17][MAXST + 1] = {};
  if (cache[CL][nst]) return cache[CL][nst];
  init_attrs();
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(CL * 64, 1, 1);
  cfg.blockDim = dim3(NTHR, 1, 1);
  cfg.dynamicSmemBytes = layout(nst, true).total;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = CL;
  at[0].val.clusterDim.y = 1;
  at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  int n = 0;
  if (cudaOccupancyMaxActiveClusters(&n, verify_kernel<MODE_CLUSTER>, &cfg) != cudaSuccess) {
    cudaGetLastError();
    n = 0;
  }
  cache[CL][nst] = n > 0 ? n : -1;
  return n > 0 ? n : 0;
}
struct Force { int mode = -1, CL = 1, NC = 1, G = 0, nst = MAXST; };
inline Force& force() { static Force f; return f; }
inline Plan make_plan(int batch, int hkv, int window, int max_kv) {
  Plan pl{};
  const int nsm = num_sms();
  pl.BP = batch * (hkv / 2);
  pl.nst = MAXST;
  const Force& f = force();
  if (f.mode >= 0) {
    pl.mode = f.mode; pl.CL = f.CL; pl.NC = f.NC; pl.nst = f.nst;
    pl.G = pl.mode == MODE_STREAM ? (f.G > 0 ? f.G : nsm) : pl.BP * pl.CL * pl.NC;
    pl.smem = layout(pl.nst, pl.mode == MODE_CLUSTER).total;
    return pl;
  }
  const int span = window ? std::min(max_kv, window - 1) : max_kv;
  const int units = (span + TN - 1) / TN + 1;
  if (!window && pl.BP >= 4) {
    pl.mode = MODE_STREAM;
    pl.CL = 1;
    pl.NC = 1;
  } else {
    int best = 0, bcl = 0, bnc = 0;
    for (int cl : {16, 8, 4, 2, 1}) {
      const int mc = max_clusters(cl, MAXST - 2);
      int nc = std::min(mc / pl.BP, nsm / (pl.BP * cl));
      nc = std::min(nc, std::min(MAXNC, std::max(1, units / cl)));
      if (nc < 1) continue;
      const int ctas = pl.BP * cl * nc;
      if (ctas > best) { best = ctas; bcl = cl; bnc = nc; }
    }
    if (best == 0) {
      pl.mode = MODE_STREAM;
      pl.CL = 1;
      pl.NC = 1;
    } else {
      pl.mode = MODE_CLUSTER;
      pl.CL = bcl;
      pl.NC = bnc;
    }
  }
  if (pl.mode == MODE_STREAM) pl.G = nsm;
  else pl.G = pl.BP * pl.CL * pl.NC;
  if (pl.mode == MODE_CLUSTER) pl.nst = MAXST - 2;
  pl.smem = layout(pl.nst, pl.mode == MODE_CLUSTER).total;
  return pl;
}
inline size_t workspace_floats(const Plan& pl) {
  if (pl.mode == MODE_STREAM) return (size_t)(pl.G + pl.BP) * SLOT;
  return pl.NC > 1 ? (size_t)pl.BP * pl.NC * SLOT : 0;
}
inline size_t ticket_count(const Plan& pl) { return pl.mode == MODE_STREAM ? (size_t)pl.BP : (size_t)pl.BP * pl.CL; }
inline cudaError_t launch(const muse_attn::AttnParams& p, const Plan& pl, cudaStream_t st, int dbg = 0) {
  if (p.q_len != QL || pl.BP > MAXBP || p.batch > MAXBP || pl.nst < 2 || pl.nst > MAXST) return cudaErrorInvalidValue;
  init_attrs();
  VParams vp;
  vp.a = p;
  vp.mode = pl.mode; vp.CL = pl.CL; vp.NC = pl.NC; vp.G = pl.G; vp.nst = pl.nst; vp.BP = pl.BP;
  vp.npairs = p.hkv / 2;
  vp.dbg = dbg;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(pl.G, 1, 1);
  cfg.blockDim = dim3(NTHR, 1, 1);
  cfg.dynamicSmemBytes = pl.smem;
  cfg.stream = st;
  cudaLaunchAttribute at[2];
  int na = 0;
  at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[na].val.programmaticStreamSerializationAllowed = 1;
  ++na;
  if (pl.mode == MODE_CLUSTER) {
    at[na].id = cudaLaunchAttributeClusterDimension;
    at[na].val.clusterDim.x = pl.CL;
    at[na].val.clusterDim.y = 1;
    at[na].val.clusterDim.z = 1;
    ++na;
    cfg.attrs = at;
    cfg.numAttrs = na;
    return cudaLaunchKernelEx(&cfg, verify_kernel<MODE_CLUSTER>, vp);
  }
  cfg.attrs = at;
  cfg.numAttrs = na;
  return cudaLaunchKernelEx(&cfg, verify_kernel<MODE_STREAM>, vp);
}
}
#undef AV_ACC32
#undef AV_D32
#undef AV_STAMP







namespace attn_r3 {
using muse_attn::AttnParams;
constexpr int D = 64;
constexpr int QL = 8;
constexpr int TK = 128;
constexpr int ROWB = 128;
constexpr int KB = TK * ROWB;
constexpr int VB = TK * ROWB;
constexpr int NVR = 72;
constexpr int VTB = NVR * TK;
constexpr int LB = KB + VB;
constexpr int VTS = 2 * VTB;
#define R3_NL 5
#define R3_NV 3
#define R3_LAG 3
constexpr int NL = R3_NL;
constexpr int NV = R3_NV;
constexpr int NPW = 8;
constexpr int NTHR = 32 * NPW + 256;
constexpr int PREG = 56, CREG = 200;
constexpr int LAG = R3_LAG;
constexpr int IA = LAG + 1, IR = 8;
constexpr int MAXBP = 256;
constexpr int DV = R3_DV;
constexpr int NCTA = 132;
constexpr int ROWF = D + 4;
constexpr int SLOTF = 128 * ROWF;
constexpr int OFF_VT = NL * LB;
constexpr int OFF_IDX = OFF_VT + NV * VTS;
constexpr int OFF_BAR = OFF_IDX + IR * TK * 4;
constexpr int OFF_US = OFF_BAR + ((2 * NL + NV + 1) * 8 + 15) / 16 * 16;
constexpr int OFF_SEQ = OFF_US + (MAXBP + 1) * 4 + 4;
constexpr int OFF_NEW = OFF_SEQ + MAXBP * 4;
constexpr int OFF_IFQ = OFF_NEW + 2 * 2 * QL * 128;
constexpr int SMEM_USED = OFF_IFQ + (D / 2) * 4;
constexpr int SMEM = SMEM_USED + 1024;
#define R3_NOPWAIT 0










#define R3_MUT 0

constexpr float K0 = 18.015625f;
constexpr uint32_t PAT_OFF = 0x13F013F0u;
constexpr float TAU = 0.8f;
constexpr uint32_t TSH = 120;
constexpr float LOG2E = 1.4426950408889634f;
static_assert(NL >= LAG + 2 && NV >= 2 && IR >= IA + LAG && IA >= LAG + 1, "ring sizes");
static_assert(SMEM <= 227 * 1024, "shared memory");
__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ int swz(int row, int chunk) { return row * ROWB + ((chunk ^ (row & 7)) << 4); }
__device__ __forceinline__ int vt_off(int n, int k) {
  const int m = k & 15;
  const int slot = 4 * ((m & 7) >> 1) + (m & 1) + ((m >> 3) << 1);
  return ((n >> 3) * 8 + (k >> 4)) * 128 + (n & 7) * 16 + slot;
}
__device__ __forceinline__ void mbar_init(uint32_t a, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(a), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t par) {
  asm volatile("{ .reg .pred p; W%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra W%=; }" ::"r"(a),
               "r"(par) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t a) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(a) : "memory");
}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp16z(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ uint64_t gdesc_sw(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}
__device__ __forceinline__ uint64_t gdesc_vt(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32);
}
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __noinline__ float2 sincos_ang(float a) {
  float sn, cs;
  sincosf(a, &sn, &cs);
  return make_float2(sn, cs);
}
__device__ __forceinline__ float rcpa(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float sigm(float g) { return rcpa(1.0f + __expf(-g)); }
__device__ __forceinline__ uint32_t f2h2_relu(float hi, float lo) {
  uint32_t r;
  asm("cvt.rn.relu.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ uint32_t hadd2_relu(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("{\n.reg .b32 one;\nmov.b32 one, 0x3C003C00;\nfma.rn.relu.f16x2 %0, %1, one, %2;\n}" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ uint32_t hmax2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ uint32_t e4m3x4_h(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("{\n.reg .b16 lo, hi;\ncvt.rn.satfinite.e4m3x2.f16x2 lo, %1;\ncvt.rn.satfinite.e4m3x2.f16x2 hi, %2;\n"
      "mov.b32 %0, {lo, hi};\n}" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ uint32_t e4m3x4_f(float v0, float v1, float v2, float v3) {
  uint32_t r;
  asm("{\n.reg .b16 lo, hi;\ncvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\ncvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
      "mov.b32 %0, {lo, hi};\n}" : "=r"(r) : "f"(v0), "f"(v1), "f"(v2), "f"(v3));
  return r;
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void stsm_x4(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(a), "r"(r0), "r"(r1), "r"(r2),
               "r"(r3) : "memory");
}
__device__ __forceinline__ void fence_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
__device__ __forceinline__ void nbar(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
#define R3_D64 \
  "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, " \
  "%23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, " \
  "%45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}"
#define R3_A64(d) \
  "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), \
      "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), \
      "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), \
      "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), \
      "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), \
      "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), \
      "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), \
      "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
#define R3_D36 \
  "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, " \
  "%23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}"
#define R3_A36(d) \
  "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), \
      "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), \
      "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), \
      "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), \
      "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
__device__ __forceinline__ void wg_qk(float (&s)[64], const uint32_t (&q)[8], uint64_t d0) {
  asm volatile("{\n.reg .pred p0, p1;\n.reg .b64 d1;\nsetp.ne.b32 p0, 0, 0;\nsetp.ne.b32 p1, 1, 0;\nadd.s64 d1, %72, 2;\n"
               "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 " R3_D64 ", {%64, %65, %66, %67}, %72, p0, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 " R3_D64 ", {%68, %69, %70, %71}, d1, p1, 1, 1;\n"
               "wgmma.commit_group.sync.aligned;\n}\n"
               : R3_A64(s)
               : "r"(q[0]), "r"(q[1]), "r"(q[2]), "r"(q[3]), "r"(q[4]), "r"(q[5]), "r"(q[6]), "r"(q[7]), "l"(d0)
               : "memory");
}
__device__ __forceinline__ void wg_pv(float (&o)[36], const uint32_t (&p)[16], uint64_t d0) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 e1, e2, e3;\nsetp.ne.b32 p, 1, 0;\n"
               "add.s64 e1, %52, 16;\nadd.s64 e2, %52, 32;\nadd.s64 e3, %52, 48;\n"
               "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 " R3_D36 ", {%36, %37, %38, %39}, %52, p, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 " R3_D36 ", {%40, %41, %42, %43}, e1, p, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 " R3_D36 ", {%44, %45, %46, %47}, e2, p, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 " R3_D36 ", {%48, %49, %50, %51}, e3, p, 1, 1;\n"
               "wgmma.commit_group.sync.aligned;\n}\n"
               : R3_A36(o)
               : "r"(p[0]), "r"(p[1]), "r"(p[2]), "r"(p[3]), "r"(p[4]), "r"(p[5]), "r"(p[6]), "r"(p[7]), "r"(p[8]),
                 "r"(p[9]), "r"(p[10]), "r"(p[11]), "r"(p[12]), "r"(p[13]), "r"(p[14]), "r"(p[15]), "l"(d0)
               : "memory");
}
struct Work {
  int npairs, BP, U;
  int u0, u1;
};
__device__ __forceinline__ int find_bp(const int* us, int BP, int u) {
  int lo = 0, hi = BP - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (us[mid] <= u) lo = mid; else hi = mid - 1;
  }
  return lo;
}
__device__ __forceinline__ int lds(uint32_t a) {
  int v;
  asm volatile("ld.shared.b32 %0, [%1];" : "=r"(v) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ int ld_relaxed(const int* a) {
  int v;
  asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(a) : "memory");
  return v;
}
struct Cursor {
  int bp, t, nt, b, pp, s, lo;
};
__device__ __forceinline__ int owner_of(int u, int U) { return (int)(((long long)(u + 1) * NCTA - 1) / U); }
__device__ __forceinline__ int cta_u0(int c, int U) { return (int)(((long long)c * U) / NCTA); }
__device__ __forceinline__ bool cta_has_units(int c, int U) { return cta_u0(c, U) < cta_u0(c + 1, U); }
__device__ __forceinline__ int lo_of(int s, int window) { return window ? max(0, s + 1 - window) : 0; }
constexpr int PSTR = 64;

#define R3_STAMP(k, who) \
  do { \
  } while (0)

















#define PROF(...)

template <bool SL>
__global__ void __launch_bounds__(NTHR, 1) verify_r3_kernel(const __grid_constant__ AttnParams p) {
  extern __shared__ __align__(1024) uint8_t smraw[];
  uint8_t* sm = smraw + ((1024u - (su32(smraw) & 1023u)) & 1023u);
  const uint32_t sb = su32(sm);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  int* us = (int*)(sm + OFF_US);
  int* seq = (int*)(sm + OFF_SEQ);
  const uint32_t bar = sb + OFF_BAR;
  const int npairs = p.hkv >> 1, B = p.batch, BP = B * npairs;
  const int window = SL ? p.window : 0;
  R3_STAMP(0, 0);
  if (p.pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int NG = p.nsplit;
  if (NG > 0) {
    if (tid == 0) {
      const int b = ((int)blockIdx.x / NG) / npairs;
      seq[b] = __ldg(p.seq_lens + b);
    }
  } else if (warp == 0) {
    int carry = 0;
    for (int base = 0; base < BP; base += 32) {
      const int bp = base + lane;
      int n = 0;
      if (bp < BP) {
        const int b = bp / npairs;
        const int s = __ldg(p.seq_lens + b);
        if (bp % npairs == 0) seq[b] = s;
        n = (s + QL - lo_of(s, window) + TK - 1) / TK + (bp > 0 ? DV : 0);
      }
      int x = n;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
      }
      if (bp < BP) us[bp] = carry + x - n;
      carry += __shfl_sync(0xffffffffu, x, 31);
    }
    if (lane == 0) us[BP] = carry;
  }
  if (tid >= 32 && tid < 32 + D / 2) ((float*)(sm + OFF_IFQ))[tid - 32] = p.inv_freq[tid - 32];
  if (tid == 0) {
    for (int l = 0; l < NL; ++l) { mbar_init(bar + 8 * l, NPW); mbar_init(bar + 8 * (NL + l), 8); }
    for (int v = 0; v < NV; ++v) mbar_init(bar + 8 * (2 * NL + v), 8);
    mbar_init(bar + 8 * (2 * NL + NV), 8);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  for (int i = tid; i < NV * 2 * 64; i += NTHR) {
    const int st = i / 128, h = (i / 64) & 1, r = i & 63;
    const int row = 64 + (r >> 3), kg = r & 7;
    const uint32_t v = row == 64 ? 0x38383838u : 0u;
    *(uint4*)(sm + OFF_VT + st * VTS + h * VTB + ((row >> 3) * 8 + kg) * 128 + (row & 7) * 16) = make_uint4(v, v, v, v);
  }
  __syncthreads();
  const int U = NG ? 0 : us[BP];
  R3_STAMP(1, 256);
  const int rowstride = p.hkv * D;
  const uint32_t us_s = sb + OFF_US, seq_s = sb + OFF_SEQ;
  auto ntiles = [&](int s) { return (s + QL - lo_of(s, window) + TK - 1) / TK; };
  int nu = 0, nseg = 0, bpL = -1, tL = 0, ntL = 0;
  if (NG > 0) {
    const int bp = (int)blockIdx.x / NG, rk = (int)blockIdx.x - bp * NG;
    const int nt = ntiles(seq[bp / npairs]), t0 = rk * nt / NG, t1 = (rk + 1) * nt / NG;
    if (t1 <= t0) return;
    nu = t1 - t0; nseg = 1; bpL = bp; tL = t1 - 1; ntL = nt;
  } else {
    const int u0 = (int)(((long long)blockIdx.x * U) / NCTA), u1 = (int)(((long long)(blockIdx.x + 1) * U) / NCTA);
    if (u0 >= u1) return;
    const int bp0 = find_bp(us, BP, u0);
    for (int bp = find_bp(us, BP, u1 - 1); bp >= bp0; --bp) {
      const int r0 = max(u0, lds(us_s + 4 * bp) + (bp > 0 ? DV : 0)), r1 = min(u1, lds(us_s + 4 * bp + 4));
      if (r1 > r0) {
        if (bpL < 0) { bpL = bp; tL = r1 - 1 - lds(us_s + 4 * bp) - (bp > 0 ? DV : 0); }
        nu += r1 - r0;
        ++nseg;
      }
    }
    if (nu == 0) return;
    ntL = lds(us_s + 4 * bpL + 4) - lds(us_s + 4 * bpL) - (bpL > 0 ? DV : 0);
  }
  auto cur_set = [&](Cursor& c, int bp, int t) {
    c.bp = bp; c.t = t;
    c.b = bp / npairs; c.pp = bp - c.b * npairs;
    c.s = lds(seq_s + 4 * c.b); c.lo = lo_of(c.s, window);
    c.nt = NG ? ntiles(c.s) : lds(us_s + 4 * (bp + 1)) - lds(us_s + 4 * bp) - (bp > 0 ? DV : 0);
  };
  auto cur_prev = [&](Cursor& c) {
    if (--c.t < 0 && c.bp > 0) {
      cur_set(c, c.bp - 1, 0);
      c.t = c.nt - 1;
    }
  };
  if (wg < 2) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(PREG));
    const int pw = warp;
    const int rsub = lane >> 3, ch = lane & 7;
    const uint32_t ring = sb + OFF_IDX;
    const bool p1 = p.page_size == 1;
    const bool p2 = (p.page_size & (p.page_size - 1)) == 0;
    const int psh = 31 - __clz(p.page_size), pmask = p.page_size - 1;
    uint32_t dst[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) dst[k] = swz(16 * pw + 4 * k + rsub, ch);
    Cursor gc, ic;
    cur_set(gc, bpL, tL);
    ic = gc;
    auto idx_copy = [&](int i) {
      if (i >= nu) return;
      if (p2 && lane < 16) {
        const int pos = ic.lo + TK * ic.t + 16 * pw + lane;
        if (pos < ic.s)
          cp4(ring + ((i % IR) * TK + 16 * pw + 4 * (lane & 3) + (lane >> 2)) * 4,
              p.page_table + (size_t)ic.b * p.pt_stride + (pos >> psh));
      }
      cur_prev(ic);
    };
#pragma unroll 1
    for (int i = 0; i < IA; ++i) idx_copy(i);
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;" ::: "memory");
    __syncwarp();
    R3_STAMP(8, 0);
    PROF(uint32_t pc_e = 0, pc_w = 0, pc_g = 0, pc_x = 0, pc_t = 0; const uint32_t pc_0 = clk32();)
    for (int i = 0; i < nu + LAG; ++i) {
      if (i < nu) {
        const int sl = i % NL;
        PROF(const uint32_t ca = clk32();)
        if (i >= NL) mbar_wait(bar + 8 * (NL + sl), ((i / NL) - 1) & 1);
        PROF(const uint32_t cb = clk32(); pc_e += cb - ca;)
        idx_copy(i + IA);
        PROF(pc_x += clk32() - cb;)
        const int s = gc.s, p0 = gc.lo + TK * gc.t;
        const uint32_t ks = sb + sl * LB, vs = ks + KB;
        const uint8_t* kb = p.k_cache + ch * 16 + ROWB * gc.pp;
        const uint8_t* vb = p.v_cache + ch * 16 + ROWB * gc.pp;
        const int pb = p0 + 16 * pw + rsub;
        if (p1 && p0 + TK <= s) {
          uint32_t r[4];
          asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                       : "r"(ring + ((i % IR) * TK + 16 * pw + 4 * rsub) * 4));
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            cp16(ks + dst[k], kb + (size_t)r[k] * (uint32_t)rowstride);
            cp16(vs + dst[k], vb + (size_t)r[k] * (uint32_t)rowstride);
          }
        } else if (p2 && p0 + TK <= s) {
          uint32_t r[4];
          asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                       : "r"(ring + ((i % IR) * TK + 16 * pw + 4 * rsub) * 4));
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const uint32_t row = (r[k] << psh) + (uint32_t)((pb + 4 * k) & pmask);
            cp16(ks + dst[k], kb + (size_t)row * (uint32_t)rowstride);
            cp16(vs + dst[k], vb + (size_t)row * (uint32_t)rowstride);
          }
        } else {
          const int32_t* pt = p.page_table + (size_t)gc.b * p.pt_stride;
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const int pos = pb + 4 * k;
            if (pos < s) {
              int row;
              if (p1) row = lds(ring + ((i % IR) * TK + 16 * pw + 4 * rsub + k) * 4);
              else if (p2) row = (lds(ring + ((i % IR) * TK + 16 * pw + 4 * rsub + k) * 4) << psh) + (pos & pmask);
              else row = __ldg(pt + pos / p.page_size) * p.page_size + pos % p.page_size;
              cp16(ks + dst[k], kb + (size_t)row * (uint32_t)rowstride);
              cp16(vs + dst[k], vb + (size_t)row * (uint32_t)rowstride);
            } else {
              cp16z(ks + dst[k], kb);
              cp16z(vs + dst[k], vb);
            }
          }
        }
        PROF(pc_g += clk32() - cb;)
        cur_prev(gc);
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
      __syncwarp();
      if (i == 0 && p.pdl && !R3_NOPWAIT) asm volatile("griddepcontrol.wait;" ::: "memory");
      if (i == 0) R3_STAMP(9, 0);
      if (i >= LAG) {
        const int j = i - LAG, sl = j % NL, sv = j % NV;
        PROF(const uint32_t ca = clk32();)
        asm volatile("cp.async.wait_group %0;" ::"n"(LAG) : "memory");
        __syncwarp();
        if (j == 0) R3_STAMP(10, 0);
        if (j >= NV) mbar_wait(bar + 8 * (2 * NL + sv), ((j / NV) - 1) & 1);
        PROF(pc_w += clk32() - ca;)
        const uint32_t vsrc = sb + sl * LB + KB, vt = sb + OFF_VT + sv * VTS;
        uint32_t r[4][4];
#pragma unroll
        for (int x = 0; x < 4; ++x) {
          const int key = 16 * pw + (lane & 7) + 8 * ((lane >> 3) & 1);
          const int chunk = 4 * (x >> 1) + 2 * (x & 1) + (lane >> 4);
          ldsm_x4_t(vsrc + swz(key, chunk), r[x][0], r[x][1], r[x][2], r[x][3]);
        }
#pragma unroll
        for (int x = 0; x < 4; ++x) {
          const int mi = lane >> 3, n = 32 * (x & 1) + 2 * (lane & 7) + (mi & 1) + 16 * (mi >> 1);
          stsm_x4(vt + (x >> 1) * VTB + ((n >> 3) * 8 + pw) * 128 + (n & 7) * 16, __byte_perm(r[x][0], r[x][1], 0x6420),
                  __byte_perm(r[x][0], r[x][1], 0x7531), __byte_perm(r[x][2], r[x][3], 0x6420),
                  __byte_perm(r[x][2], r[x][3], 0x7531));
        }
        fence_async();
        __syncwarp();
        if (lane == 0) mbar_arrive(bar + 8 * sl);
        if (j == 0) R3_STAMP(11, 0);
        PROF(pc_t += clk32() - ca;)
      }
    }
    R3_STAMP(7, 0);
    if (nseg <= 2 && R3_MUT != 4) {
      mbar_wait(bar + 8 * (2 * NL + NV), 0);
      const int hh = tid >> 7, tok = (tid >> 4) & 7, part = (tid >> 3) & 1, c8 = tid & 7;
      for (int k = 0; k < nseg; ++k) {
        const int bpk = bpL - k;
        const bool last = k == 1 || tL == ntL - 1;
        if (!last) continue;
        const int b = bpk / npairs, kv = 2 * (bpk - b * npairs) + hh;
        uint2 v;
        asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y)
                     : "r"(sb + OFF_NEW + k * 2048 + hh * 1024 + tok * 128 + part * 64 + c8 * 8));
        const int64_t crow = __ldg(p.cache_loc + b * QL + tok);
        *(uint2*)((part ? p.v_cache : p.k_cache) + (size_t)crow * rowstride + kv * D + c8 * 8) = v;
      }
    }
    PROF(if (p.probe != nullptr && lane == 0 && (pw == 0 || pw == 7)) {
      unsigned long long* pr = p.probe + (size_t)blockIdx.x * PSTR + 32 + (pw ? 6 : 0);
      pr[0] = pc_e; pr[1] = pc_w; pr[2] = pc_g; pr[3] = clk32() - pc_0; pr[4] = pc_x; pr[5] = pc_t;
    })
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(CREG));
  const int h = wg - 2;
  const int cw = warp & 3, g = lane >> 2, tq = lane & 3;
  const int j0 = 2 * cw, j1 = j0 + 1;
  const float c = __ldg(p.k_scale) * p.sm_scale * p.qk_scale * LOG2E;
  const float vsc = __ldg(p.v_scale), ik = 1.0f / __ldg(p.k_scale);
  const float s19 = c * 0x1p-19f;
  uint8_t* const nrow0 = sm + OFF_NEW + h * QL * 128;
  float* ws = p.ws;
  int* tickets = p.tickets;
  uint32_t q[8], q2[8];
  float S[64], O[36];
  uint32_t P[16];
  float m0 = -INFINITY, m1 = -INFINITY;
  int pub0 = -1, pub1 = -1;
  const float* ifq = (const float*)(sm + OFF_IFQ);
  struct PrepIn {
    uint2 w[2][4];
    uint2 kw, vw;
  };
  const int tw = tid & 127, tl = tw >> 4, ql = tw & 15;
  auto prep_load = [&](const Cursor& cu, bool need_new, PrepIn& in) {
    const int b = cu.b, kv = 2 * cu.pp + h;
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      const __nv_bfloat16* src = p.qkv + (size_t)(b * QL + (rr ? j1 : j0)) * p.qkv_stride + (8 * kv + g) * D;
#pragma unroll
      for (int qd = 0; qd < 4; ++qd) in.w[rr][qd] = *(const uint2*)(src + 16 * qd + 4 * tq);
    }
    in.kw = make_uint2(0u, 0u);
    in.vw = make_uint2(0u, 0u);
    if (need_new) {
      const __nv_bfloat16* row = p.qkv + (size_t)(b * QL + tl) * p.qkv_stride;
      in.kw = *(const uint2*)(row + (p.hq + kv) * D + 4 * ql);
      in.vw = *(const uint2*)(row + (p.hq + p.hkv + kv) * D + 4 * ql);
    }
  };
  auto prep = [&](const Cursor& cu, bool need_new, bool write_cache, const PrepIn& in, uint32_t (&qo)[8], uint8_t* nr) {
    const int b = cu.b, kv = 2 * cu.pp + h, s = cu.s;
    const bool rope = SL && p.rope_theta != 0.0f;
    const uint2(&w)[2][4] = in.w;
    const uint2 kw = in.kw, vw = in.vw;
    float cA = 1.f, sA = 0.f, cB = 1.f, sB = 0.f;
    if (rope) {
      const int pos = s + ((g >> 2) ? j1 : j0), f = 8 * (g & 3) + 2 * tq;
      const float2 ra = sincos_ang((float)pos * ifq[f]), rb = sincos_ang((float)pos * ifq[f + 1]);
      sA = ra.x; cA = ra.y; sB = rb.x; cB = rb.y;
    }
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      float x[16];
#pragma unroll
      for (int qd = 0; qd < 4; ++qd) {
        const float2 a = __bfloat1622float2(*(const __nv_bfloat162*)&w[rr][qd].x);
        const float2 bb = __bfloat1622float2(*(const __nv_bfloat162*)&w[rr][qd].y);
        x[4 * qd] = a.x; x[4 * qd + 1] = a.y; x[4 * qd + 2] = bb.x; x[4 * qd + 3] = bb.y;
      }
      float ss = 0.f;
#pragma unroll
      for (int k = 0; k < 16; ++k) ss += x[k] * x[k];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      const float rn = rsqrtf(ss * (1.0f / D) + 1e-5f);
#pragma unroll
      for (int k = 0; k < 16; ++k) x[k] *= rn;
      if (rope) {
#pragma unroll
        for (int qd = 0; qd < 4; ++qd)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int src = (4 * rr + qd) * 4 + tq;
            const float cs = __shfl_sync(0xffffffffu, e ? cB : cA, src);
            const float sn = __shfl_sync(0xffffffffu, e ? sB : sA, src);
            const float a = x[4 * qd + 2 * e], bb = x[4 * qd + 2 * e + 1];
            x[4 * qd + 2 * e] = a * cs - bb * sn;
            x[4 * qd + 2 * e + 1] = a * sn + bb * cs;
          }
      }
      qo[0 + rr] = e4m3x4_f(x[0], x[1], x[2], x[3]);
      qo[2 + rr] = e4m3x4_f(x[4], x[5], x[6], x[7]);
      qo[4 + rr] = e4m3x4_f(x[8], x[9], x[10], x[11]);
      qo[6 + rr] = e4m3x4_f(x[12], x[13], x[14], x[15]);
    }
    if (need_new) {
      float k4[4], v4[4];
      {
        const float2 a = __bfloat1622float2(*(const __nv_bfloat162*)&kw.x), bb = __bfloat1622float2(*(const __nv_bfloat162*)&kw.y);
        k4[0] = a.x; k4[1] = a.y; k4[2] = bb.x; k4[3] = bb.y;
        const float2 va = __bfloat1622float2(*(const __nv_bfloat162*)&vw.x), vb = __bfloat1622float2(*(const __nv_bfloat162*)&vw.y);
        v4[0] = va.x; v4[1] = va.y; v4[2] = vb.x; v4[3] = vb.y;
      }
      float ss = k4[0] * k4[0] + k4[1] * k4[1] + k4[2] * k4[2] + k4[3] * k4[3];
#pragma unroll
      for (int o = 1; o < 16; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
      const float rn = rsqrtf(ss * (1.0f / D) + 1e-5f);
#pragma unroll
      for (int k = 0; k < 4; ++k) k4[k] *= rn;
      if (rope) {
        const int pos = s + tl;
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const float2 r = sincos_ang((float)pos * ifq[2 * ql + e]);
          const float sn = r.x, cs = r.y;
          const float a = k4[2 * e], bb = k4[2 * e + 1];
          k4[2 * e] = a * cs - bb * sn;
          k4[2 * e + 1] = a * sn + bb * cs;
        }
      }
      const float iv = 1.0f / vsc;
      const uint32_t kq = e4m3x4_f(k4[0] * ik, k4[1] * ik, k4[2] * ik, k4[3] * ik);
      const uint32_t vq = e4m3x4_f(v4[0] * iv, v4[1] * iv, v4[2] * iv, v4[3] * iv);
      if (write_cache && R3_MUT != 4) {
        const int64_t crow = __ldg(p.cache_loc + b * QL + tl);
        *(uint32_t*)(p.k_cache + (size_t)crow * rowstride + kv * D + 4 * ql) = kq;
        *(uint32_t*)(p.v_cache + (size_t)crow * rowstride + kv * D + 4 * ql) = vq;
      }
      *(uint32_t*)(nr + tl * 128 + 4 * ql) = kq;
      *(uint32_t*)(nr + tl * 128 + 64 + 4 * ql) = vq;
    }
  };
  auto epilogue = [&](const Cursor& cu, const float (&o)[36], float l0, float l1) {
    const int b = cu.b, kv = 2 * cu.pp + h;
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      const float il = vsc * rcpa(rr ? l1 : l0);
      float x[16], ss = 0.f;
#pragma unroll
      for (int jj = 0; jj < 8; ++jj)
#pragma unroll
        for (int e = 0; e < 2; ++e) { x[2 * jj + e] = o[4 * jj + 2 * rr + e] * il; ss += x[2 * jj + e] * x[2 * jj + e]; }
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      const float rn = rsqrtf(ss * (1.0f / D) + 1e-5f);
      const int tok = b * QL + (rr ? j1 : j0), qh = 8 * kv + g;
      const __nv_bfloat16* gp = p.qkv + (size_t)tok * p.qkv_stride + (p.hq + 2 * p.hkv) * D + qh * D;
      __nv_bfloat16* op = p.out + (size_t)tok * (p.hq * D) + qh * D;
#pragma unroll
      for (int jj = 0; jj < 8; ++jj) {
        const int d = 8 * jj + 2 * tq;
        const float2 gt = __bfloat1622float2(*(const __nv_bfloat162*)(gp + d));
        const float y0 = x[2 * jj] * rn * sigm(gt.x);
        const float y1 = x[2 * jj + 1] * rn * sigm(gt.y);
        *(__nv_bfloat162*)(op + d) = __floats2bfloat162_rn(y0, y1);
      }
    }
  };
  auto rowsums = [&](float& l0, float& l1) {
    l0 = __shfl_sync(0xffffffffu, O[32], lane & ~3);
    l1 = __shfl_sync(0xffffffffu, O[34], lane & ~3);
  };
  PROF(uint32_t cc_f = 0, cc_s = 0, cc_v = 0, cc_n = 0, cc_q = 0, cc_p = 0, cc_e = 0, cc_g = 0; const uint32_t cc_0 = clk32();)
  const uint64_t dq0 = gdesc_sw(sb) + 4 * h;
  const uint64_t dv0 = gdesc_vt(sb + OFF_VT + h * VTB);
  constexpr uint64_t SDL = LB >> 4, SDV = VTS >> 4;
  constexpr uint32_t LIM = 126u;
  auto new_rows = [&](const uint8_t* nrow, int sl, int sv, int p0, int s) {
    if (p0 + TK > s) {
      const int tw = tid & 127, tl = tw >> 4, ql = tw & 15, key = s + tl - p0;
      if (key >= 0 && key < TK && R3_MUT != 3) {
        const uint32_t kq = *(const uint32_t*)(nrow + tl * 128 + 4 * ql);
        const uint32_t vq = *(const uint32_t*)(nrow + tl * 128 + 64 + 4 * ql);
        *(uint32_t*)(sm + sl * LB + swz(key, 4 * h + (ql >> 2)) + 4 * (ql & 3)) = kq;
        uint8_t* vt = sm + OFF_VT + sv * VTS + h * VTB;
#pragma unroll
        for (int e = 0; e < 4; ++e) vt[vt_off(4 * ql + e, key)] = (uint8_t)(vq >> (8 * e));
      }
      fence_async();
      nbar(1 + h, 128);
    }
  };
  auto mask = [&](int p0, int s) {
    const bool mleft = SL && window && p0 < s + QL - window;
    const bool mright = p0 + TK > s;
    if (mleft || mright) {
      const int base = p0 + 2 * tq;
      const int lo0 = mleft ? s + j0 - window + 1 - base : -(1 << 20);
      const int lo1 = mleft ? s + j1 - window + 1 - base : -(1 << 20);
      const int hi0 = mright ? s + j0 + (R3_MUT == 2) - base : (1 << 20);
      const int hi1 = mright ? s + j1 + (R3_MUT == 2) - base : (1 << 20);
      const uint32_t w0 = (uint32_t)(hi0 - lo0), w1 = (uint32_t)(hi1 - lo1);
#pragma unroll
      for (int jj = 0; jj < 16; ++jj)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int k = 8 * jj + (e & 1);
          const bool keep = (e & 2) ? (uint32_t)(k - lo1) <= w1 : (uint32_t)(k - lo0) <= w0;
          if (!keep) S[4 * jj + e] = -INFINITY;
        }
    }
  };
  auto exact_max = [&](float& a0, float& a1) {
    float x0 = fmaxf(S[0], S[1]), x1 = fmaxf(S[2], S[3]);
#pragma unroll
    for (int jj = 1; jj < 16; ++jj) { x0 = fmaxf(x0, fmaxf(S[4 * jj], S[4 * jj + 1])); x1 = fmaxf(x1, fmaxf(S[4 * jj + 2], S[4 * jj + 3])); }
    x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 1)); x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 2));
    x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 1)); x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 2));
    const float n0 = fmaxf(m0, x0 * c), n1 = fmaxf(m1, x1 * c);
    a0 = (m0 == -INFINITY) ? 1.f : ex2(m0 - n0);
    a1 = (m1 == -INFINITY) ? 1.f : ex2(m1 - n1);
    m0 = n0; m1 = n1;
  };
  auto carriers = [&](uint32_t (&W)[32]) {
    const float cs0 = (15.0f - (m0 == -INFINITY ? 0.f : m0)) * 0x1p-21f, cs1 = (15.0f - (m1 == -INFINITY ? 0.f : m1)) * 0x1p-21f, s21 = s19 * 0.25f;
#pragma unroll
    for (int jj = 0; jj < 16; ++jj) {
      W[2 * jj] = f2h2_relu(fmaf(S[4 * jj + 1], s21, cs0), fmaf(S[4 * jj], s21, cs0));
      W[2 * jj + 1] = f2h2_relu(fmaf(S[4 * jj + 3], s21, cs1), fmaf(S[4 * jj + 2], s21, cs1));
    }
  };
  auto pack = [&](uint32_t (&W)[32]) {
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      P[4 * kk + 0] = __byte_perm(W[8 * kk + 0], W[8 * kk + 2], 0x6420);
      P[4 * kk + 1] = __byte_perm(W[8 * kk + 1], W[8 * kk + 3], 0x6420);
      P[4 * kk + 2] = __byte_perm(W[8 * kk + 4], W[8 * kk + 6], 0x6420);
      P[4 * kk + 3] = __byte_perm(W[8 * kk + 5], W[8 * kk + 7], 0x6420);

    }
  };
  if (p.pdl && R3_MUT != 9) asm volatile("griddepcontrol.wait;" ::: "memory");
  R3_STAMP(12, 256);
  Cursor cu;
  cur_set(cu, bpL, tL);
  PROF(const uint32_t cp0 = clk32();)
  {
    const int n0 = min(cu.t + 1, nu);
    const bool nn0 = cu.lo + TK * cu.t + TK > cu.s;
    Cursor c1 = cu;
    PrepIn in0, in1;
    prep_load(cu, nn0, in0);
    if (n0 < nu) {
      cur_set(c1, cu.bp - 1, 0);
      c1.t = c1.nt - 1;
      prep_load(c1, true, in1);
    }
    prep(cu, nn0, nseg > 2 && cu.t == cu.nt - 1, in0, q, nrow0);
    R3_STAMP(13, 256);
    if (n0 < nu) {
      prep(c1, true, nseg > 2, in1, q2, nrow0 + 2048);
      R3_STAMP(14, 256);
    }
  }
  nbar(1 + h, 128);
  __syncwarp();
  if (lane == 0) mbar_arrive(bar + 8 * (2 * NL + NV));
  PROF(cc_p += clk32() - cp0;)
  R3_STAMP(2, 256);
  int i = 0, seg = 0;
  while (i < nu) {
    const int bp = cu.bp, th = cu.t, nt = cu.nt, s = cu.s, lo = cu.lo;
    const int n = min(th + 1, nu - i), t0 = th - n + 1;
    const uint8_t* nrow = nrow0 + (seg & 1) * 2048;
    PROF(++cc_g;)
    if (seg >= 2) {
      PROF(const uint32_t cp1 = clk32();)
      PrepIn in2;
      prep_load(cu, true, in2);
      prep(cu, true, true, in2, q, nrow0 + (seg & 1) * 2048);
      nbar(1 + h, 128);
      PROF(cc_p += clk32() - cp1;)
    }
#pragma unroll
    for (int k = 0; k < 36; ++k) O[k] = 0.f;
    m0 = m1 = -INFINITY;
    int sl = i % NL, sv = i % NV;
    {
      const int p0 = lo + TK * th;
      PROF(const uint32_t ca = clk32();)
      mbar_wait(bar + 8 * sl, (i / NL) & 1);
      PROF(cc_f += clk32() - ca;)
      if (i == 0) R3_STAMP(3, 256);
      new_rows(nrow, sl, sv, p0, s);
      wg_fence();
      wg_qk(S, q, dq0 + sl * SDL);
      wg_wait<0>();
      __syncwarp();
      if (lane == 0) mbar_arrive(bar + 8 * (NL + sl));
      mask(p0, s);
      float a0, a1;
      exact_max(a0, a1);
      uint32_t W[32];
      carriers(W);
      pack(W);
      if (i == 0) R3_STAMP(14, 256);
    }
    for (int k = 1; k < n; ++k) {
      const int pv = sv, ii = i + k;
      sl = ii % NL;
      sv = ii % NV;
      const int p0 = lo + TK * (th - k);
      PROF(const uint32_t ca = clk32();)
      mbar_wait(bar + 8 * sl, (ii / NL) & 1);
      PROF(const uint32_t cq0 = clk32(); cc_f += cq0 - ca;)
      new_rows(nrow, sl, sv, p0, s);
      wg_fence();
      wg_qk(S, q, dq0 + sl * SDL);
      wg_pv(O, P, dv0 + pv * SDV);
      wg_wait<1>();
      __syncwarp();
      if (lane == 0) mbar_arrive(bar + 8 * (NL + sl));
      PROF(const uint32_t cs0 = clk32(); cc_q += cs0 - cq0;)
      mask(p0, s);
      float a0 = 1.f, a1 = 1.f;
      uint32_t W[32];
      carriers(W);
      uint32_t r0 = W[0], r1 = W[1];
#pragma unroll
      for (int jj = 1; jj < 16; ++jj) { r0 = hmax2(r0, W[2 * jj]); r1 = hmax2(r1, W[2 * jj + 1]); }
      uint32_t rm = hmax2(__byte_perm(r0, r1, 0x5410), __byte_perm(r0, r1, 0x7632));
      rm = hmax2(rm, __shfl_xor_sync(0xffffffffu, rm, 1));
      rm = hmax2(rm, __shfl_xor_sync(0xffffffffu, rm, 2));
      const uint32_t t0 = rm & 0xffffu, t1 = rm >> 16;
      const bool mi = m0 == -INFINITY || m1 == -INFINITY;
      if (__any_sync(0xffffffffu, t0 > LIM || t1 > LIM || mi)) {
        PROF(++cc_n;)
        if (__any_sync(0xffffffffu, t0 >= 2048u || t1 >= 2048u || mi)) {
          exact_max(a0, a1);
          carriers(W);
        } else {
          const uint32_t d0 = t0 > LIM ? t0 - TSH : 0u, d1 = t1 > LIM ? t1 - TSH : 0u;
          const uint32_t n0 = (0x8000u | d0) * 0x10001u, n1 = (0x8000u | d1) * 0x10001u;
#pragma unroll
          for (int jj = 0; jj < 16; ++jj) {
            W[2 * jj] = hadd2_relu(W[2 * jj], n0);
            W[2 * jj + 1] = hadd2_relu(W[2 * jj + 1], n1);
          }
          const float e0 = (float)d0 * (1.0f / 8.0f), e1 = (float)d1 * (1.0f / 8.0f);
          if (R3_MUT != 8) {
            m0 += e0;
            m1 += e1;
          }
          a0 = (d0 && R3_MUT != 7) ? ex2(-e0) : 1.f;
          a1 = (d1 && R3_MUT != 7) ? ex2(-e1) : 1.f;
        }
      }
      PROF(const uint32_t cs1 = clk32(); cc_s += cs1 - cs0;)
      wg_wait<0>();
      __syncwarp();
      if (lane == 0) mbar_arrive(bar + 8 * (2 * NL + pv));
      PROF(cc_v += clk32() - cs1;)
      if (a0 != 1.f || a1 != 1.f) {
#pragma unroll
        for (int jj = 0; jj < 9; ++jj) { O[4 * jj] *= a0; O[4 * jj + 1] *= a0; O[4 * jj + 2] *= a1; O[4 * jj + 3] *= a1; }
      }
      pack(W);
    }
    wg_fence();
    wg_pv(O, P, dv0 + sv * SDV);
    wg_wait<0>();
    __syncwarp();
    if (lane == 0) mbar_arrive(bar + 8 * (2 * NL + sv));
    if (i == 0) R3_STAMP(15, 256);
    PROF(const uint32_t ce0 = clk32();)
    float l0, l1;
    rowsums(l0, l1);
    if (t0 == 0 && th == nt - 1) {
      epilogue(cu, O, l0, l1);
    } else {
      const int which = ((i + n == nu) ? 0 : 1) ^ (R3_MUT == 5);
      float* slot = ws + ((size_t)blockIdx.x * 2 + which) * SLOTF;
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        float* row = slot + (size_t)(64 * h + 16 * cw + g + 8 * rr) * ROWF;
#pragma unroll
        for (int jj = 0; jj < 8; ++jj)
          *(float2*)(row + 8 * jj + 2 * tq) = make_float2(O[4 * jj + 2 * rr], O[4 * jj + 2 * rr + 1]);
        if (tq == 0) *(float2*)(row + D) = make_float2(rr ? m1 : m0, rr ? l1 : l0);
      }
      if (which) pub1 = bp; else pub0 = bp;
    }
    PROF(cc_e += clk32() - ce0;)
    i += n;
    if (seg == 0) {
#pragma unroll
      for (int k = 0; k < 8; ++k) q[k] = q2[k];
    }
    ++seg;
    if (i < nu) {
      cur_set(cu, bp - 1, 0);
      cu.t = cu.nt - 1;
    }
  }
  R3_STAMP(4, 256);
  PROF(if (p.probe != nullptr && lane == 0 && cw == 0) {
    unsigned long long* pr = p.probe + (size_t)blockIdx.x * PSTR + 44 + 9 * h;
    pr[0] = cc_f; pr[1] = cc_s; pr[2] = cc_v; pr[3] = cc_n; pr[4] = clk32() - cc_0; pr[5] = cc_q; pr[6] = cc_p;
    pr[7] = cc_e; pr[8] = cc_g;
  })







  __threadfence();
  nbar(3, 256);
  const int tc = tid - 256;
  if (tc == 0) {
    if (pub0 >= 0) atomicAdd(tickets + pub0, 1);
    if (pub1 >= 0) atomicAdd(tickets + pub1, 1);
  }
  const bool pk2 = R3PK && pub0 >= 0 && pub1 >= 0;
  const int grp = pk2 ? (tc >> 7) : 0;
  const int NTC = pk2 ? 128 : 256, ltc = pk2 ? (tc & 127) : tc, bid = pk2 ? 4 + grp : 3;
  __shared__ int s_wc2[2][8], s_rank2[2];
  int* s_wc = s_wc2[grp];
  int& s_rank = s_rank2[grp];
  int* plist = (int*)(sm + grp * 16384);
  float* cmb = (float*)(sm + grp * 16384 + 1024);
  for (int which = pk2 ? grp : 0; which < (pk2 ? grp + 1 : 2); ++which) {
    const int bp = which ? pub1 : pub0;
    if (bp < 0) continue;
    int cc, ub0 = 0;
    bool has;
    if (NG > 0) {
      const int nt = ntiles(lds(seq_s + 4 * (bp / npairs)));
      cc = bp * NG + ltc;
      has = ltc < NG && (ltc + 1) * nt / NG > ltc * nt / NG;
    } else {
      ub0 = lds(us_s + 4 * bp);
      const int ub1 = lds(us_s + 4 * bp + 4);
      const int c_first = owner_of(ub0 + (bp > 0 ? DV : 0), U), c_last = owner_of(ub1 - 1, U);
      cc = c_first + ltc;
      has = cc <= c_last && cta_has_units(cc, U);
    }
    const unsigned bal = __ballot_sync(0xffffffffu, has);
    if (lane == 0) s_wc[ltc >> 5] = __popc(bal);
    nbar(bid, NTC);
    int n = 0, off = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (w >= NTC / 32) break;
      const int x = s_wc[w];
      off += (w < (ltc >> 5)) ? x : 0;
      n += x;
    }
    if (has) {
      const int k = off + __popc(bal & ((1u << lane) - 1));
      plist[k] = cc * 2 + ((NG > 0 || cta_u0(cc, U) >= ub0) ? 0 : 1);
      if (cc == (int)blockIdx.x) s_rank = k;
    }
    nbar(bid, NTC);
    const int rank = s_rank, r0 = 128 * rank / n, R = 128 * (rank + 1) / n - r0;
    if (R > 0) {
      const int G = R * 16;
      int S = 1;
      while (S < 16 && 2 * S * G <= NTC) S *= 2;
      const int b = bp / npairs, pp = bp - b * npairs;
      uint2 gpre[8];
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        const int pi = (S > 1) ? (z == 0 ? ltc : G) : NTC * z + ltc;
        gpre[z] = make_uint2(0u, 0u);
        if (pi < G) {
          const int row = r0 + (pi >> 4), rl = row & 63;
          const int tok = b * QL + (rl >> 3), qh = 8 * (2 * pp + (row >> 6)) + (rl & 7);
          gpre[z] = *(const uint2*)(p.qkv + (size_t)tok * p.qkv_stride + (p.hq + 2 * p.hkv) * D + qh * D + 4 * (pi & 15));
        }
      }
      if (ltc == 0) {
        while (R3_MUT != 6 && ld_relaxed(tickets + bp) < n) {
        }
        __threadfence();
      }
      nbar(bid, NTC);
      R3_STAMP(5, 256);
      for (int base = 0; base < S * G; base += NTC) {
        const int pi = base + ltc, sl = pi / G, pr = pi - sl * G;
        const bool act = pi < S * G;
        const int row = r0 + (pr >> 4), dg = pr & 15;
        float M = -INFINITY, L = 0.f, a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        if (act) {
          for (int k0 = sl; k0 < n - (R3_MUT == 1); k0 += 8 * S) {
            float2 ml[8];
            float4 ov[8];
#pragma unroll
            for (int z = 0; z < 8; ++z) {
              const int k = k0 + z * S;
              if (k < n - (R3_MUT == 1)) {
                const float* rp = ws + (size_t)plist[k] * SLOTF + (size_t)row * ROWF;
                ml[z] = __ldcg((const float2*)(rp + D));
                ov[z] = __ldcg((const float4*)(rp + 4 * dg));
              } else {
                ml[z] = make_float2(-INFINITY, 0.f);
                ov[z] = make_float4(0.f, 0.f, 0.f, 0.f);
              }
            }
            float bm = M;
#pragma unroll
            for (int z = 0; z < 8; ++z) bm = fmaxf(bm, ml[z].x);
            const float sc = (M == -INFINITY) ? 0.f : ex2(M - bm);
            L *= sc; a0 *= sc; a1 *= sc; a2 *= sc; a3 *= sc;
#pragma unroll
            for (int z = 0; z < 8; ++z) {
              const float w = (ml[z].x == -INFINITY) ? 0.f : ex2(ml[z].x - bm);
              L += w * ml[z].y; a0 += w * ov[z].x; a1 += w * ov[z].y; a2 += w * ov[z].z; a3 += w * ov[z].w;
            }
            M = bm;
          }
        }
        if (S > 1) {
          if (act) {
            float* e = cmb + (size_t)pi * 8;
            e[0] = M; e[1] = L; e[2] = a0; e[3] = a1; e[4] = a2; e[5] = a3;
          }
          nbar(bid, NTC);
          if (pi < G) {
            float Mx = -INFINITY;
            for (int q = 0; q < S; ++q) Mx = fmaxf(Mx, cmb[(size_t)(q * G + pi) * 8]);
            L = 0.f; a0 = a1 = a2 = a3 = 0.f;
            for (int q = 0; q < S; ++q) {
              const float* e = cmb + (size_t)(q * G + pi) * 8;
              const float w = (e[0] == -INFINITY) ? 0.f : ex2(e[0] - Mx);
              L += w * e[1]; a0 += w * e[2]; a1 += w * e[3]; a2 += w * e[4]; a3 += w * e[5];
            }
          }
        }
        const bool fin = (S > 1) ? (pi < G) : act;
        const float il = fin ? vsc * rcpa(L) : 0.f;
        const float x0 = a0 * il, x1 = a1 * il, x2 = a2 * il, x3 = a3 * il;
        float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (fin) {
          const float rn = rsqrtf(ss * (1.0f / D) + 1e-5f);
          const int hh = row >> 6, rl = row & 63;
          const int tok = b * QL + (rl >> 3), qh = 8 * (2 * pp + hh) + (rl & 7);
          const int z = base / NTC;
          uint2 gw = gpre[0];
#pragma unroll
          for (int zz = 1; zz < 8; ++zz)
            if (z == zz) gw = gpre[zz];
          const float2 g01 = __bfloat1622float2(*(const __nv_bfloat162*)&gw.x);
          const float2 g23 = __bfloat1622float2(*(const __nv_bfloat162*)&gw.y);
          const __nv_bfloat162 y01 = __floats2bfloat162_rn(x0 * rn * sigm(g01.x), x1 * rn * sigm(g01.y));
          const __nv_bfloat162 y23 = __floats2bfloat162_rn(x2 * rn * sigm(g23.x), x3 * rn * sigm(g23.y));
          uint2 ow;
          ow.x = *(const uint32_t*)&y01;
          ow.y = *(const uint32_t*)&y23;
          *(uint2*)(p.out + (size_t)tok * (p.hq * D) + qh * D + 4 * dg) = ow;
        }
      }
      R3_STAMP(6, 256);
    }
    if (ltc == 0) {
      if (atomicAdd(tickets + MAXBP + bp, 1) == n - 1) {
        tickets[bp] = 0;
        tickets[MAXBP + bp] = 0;
      }
    }
    nbar(bid, NTC);
  }
}
inline size_t workspace_floats() { return (size_t)NCTA * 2 * SLOTF; }
inline int ticket_count() { return 2 * MAXBP; }
inline bool supported(const AttnParams& p) {
  return p.q_len == QL && (p.hkv % 2) == 0 && p.batch * (p.hkv / 2) <= MAXBP && p.hq == 8 * p.hkv;
}
#define R3_GM 1
#define R3_GTPC 1
#define R3_GTOT NCTA
inline int groups(const AttnParams& p, int max_kv) {
  const int BP = p.batch * (p.hkv / 2);
  if (!R3_GM || BP > NCTA || (p.window == 0 && BP > 1)) return 0;
  const int cap = p.window ? max(1, R3_GTOT / BP) : NCTA;
  const int span = p.window ? min(p.window + QL - 1, max_kv + QL) : max_kv + QL;
  return max(1, min(min(NCTA / BP, cap), ((span + TK - 1) / TK + R3_GTPC - 1) / R3_GTPC));
}
template <bool SL>
inline cudaError_t launch_t(const AttnParams& p, cudaStream_t stream) {
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(verify_r3_kernel<SL>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    cudaFuncSetAttribute(verify_r3_kernel<SL>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(p.nsplit > 0 ? p.batch * (p.hkv / 2) * p.nsplit : NCTA, 1, 1);
  cfg.blockDim = dim3(NTHR, 1, 1);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = p.pdl ? 1 : 0;
  return cudaLaunchKernelEx(&cfg, verify_r3_kernel<SL>, p);
}
inline cudaError_t launch(const AttnParams& p, int max_kv, cudaStream_t stream) {
  AttnParams q = p;
  q.nsplit = groups(p, max_kv);
  return q.window ? launch_t<true>(q, stream) : launch_t<false>(q, stream);
}
}






namespace sv2 {
constexpr int D = 64, QL = 8, G = 8;
constexpr int BK = 64;
constexpr int ROWB = 128;
constexpr int STEPB = BK * ROWB;
constexpr int NVR = 72;
constexpr int VTB = NVR * BK;
constexpr int RW = 68;
constexpr float K0 = 18.015625f;
constexpr uint32_t PAT_EXACT = 0x13F013F0u, PAT_LAZY = 0x0BF00BF0u;
constexpr float TAU_LAZY = 2.8f;
constexpr float LOG2E = 1.4426950408889634f;
constexpr float RMS_EPS = 1e-5f;

#define SV_CG 0


#define SV_DELAY 0


#define SV_PROF 0


#define SV_VTDELAY 0


#define SV_MUT 0

struct Params {
  const __nv_bfloat16* qkv;
  int qkv_stride;
  const int64_t* cache_loc;
  const int32_t* page_table;
  int pt_stride;
  const int32_t* seq_lens;
  uint8_t* k_cache;
  uint8_t* v_cache;
  const float* k_scale;
  const float* v_scale;
  __nv_bfloat16* out;
  float* ws;
  int* tickets;
  int hq, hkv, pshift, window;
  float sscale;
  int pdl;
  unsigned long long* probe;
  float inv_freq[D / 2];
  int mhalf;
};
__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ int swz(int row, int chunk) { return row * ROWB + ((chunk ^ (row & 7)) << 4); }
__device__ __forceinline__ void cp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
__device__ __forceinline__ void cp_wait_dyn(int n) {
  switch (n) {
    case 0: cp_wait<0>(); break;
    case 1: cp_wait<1>(); break;
    case 2: cp_wait<2>(); break;
    case 3: cp_wait<3>(); break;
    case 4: cp_wait<4>(); break;
    case 5: cp_wait<5>(); break;
    case 6: cp_wait<6>(); break;
    case 7: cp_wait<7>(); break;
    case 8: cp_wait<8>(); break;
    default: cp_wait<9>(); break;
  }
}
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ uint64_t gdesc_sw(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}
__device__ __forceinline__ uint64_t gdesc_vt(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(512 >> 4) << 32);
}
__device__ __noinline__ float2 sincos_ang(float a) {
  float s, c;
  sincosf(a, &s, &c);
  return make_float2(c, s);
}
__device__ __forceinline__ uint32_t f2h2_relu(float hi, float lo) {
  uint32_t r;
  asm("cvt.rn.relu.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ uint32_t e4m3x4_h(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("{\n.reg .b16 lo, hi;\ncvt.rn.satfinite.e4m3x2.f16x2 lo, %1;\ncvt.rn.satfinite.e4m3x2.f16x2 hi, %2;\n"
      "mov.b32 %0, {lo, hi};\n}" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ uint32_t e4m3x4_f(float v0, float v1, float v2, float v3) {
  uint32_t r;
  asm("{\n.reg .b16 lo, hi;\ncvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\ncvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
      "mov.b32 %0, {lo, hi};\n}" : "=r"(r) : "f"(v0), "f"(v1), "f"(v2), "f"(v3));
  return r;
}
__device__ __forceinline__ uint16_t e4m3x2(float a, float b) {
  return (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void stsm_x4(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(a), "r"(r0), "r"(r1), "r"(r2),
               "r"(r3) : "memory");
}
__device__ __forceinline__ void fence_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
__device__ __forceinline__ void nbar(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
template <typename T> __device__ __forceinline__ void stp(T* a, T v) {
  if (SV_CG) __stcg(a, v); else *a = v;
}
template <typename T> __device__ __forceinline__ T ldp(const T* a) {
  if (SV_CG) return __ldcg(a);
  return *a;
}
__device__ __forceinline__ float2 bf2f(uint32_t x) {
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x));
}
#define SV2_D32 \
  "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, " \
  "%23, %24, %25, %26, %27, %28, %29, %30, %31}"
#define SV2_A32(d) \
  "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), \
      "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), \
      "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), \
      "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
#define SV2_D36 \
  "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, " \
  "%23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}"
#define SV2_A36(d) \
  "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), \
      "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), \
      "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), \
      "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), \
      "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
__device__ __forceinline__ void wg_qk16(uint32_t (&s)[16], const uint32_t (&q)[8], uint64_t d0) {
  asm volatile("{\n.reg .pred p0, p1;\n.reg .b64 d1;\nsetp.ne.b32 p0, 0, 0;\nsetp.ne.b32 p1, 1, 0;\nadd.s64 d1, %24, 2;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %24, p0, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%20, %21, %22, %23}, d1, p1, 1, 1;\n"
               "wgmma.commit_group.sync.aligned;\n}\n"
               : "+r"(s[0]), "+r"(s[1]), "+r"(s[2]), "+r"(s[3]), "+r"(s[4]), "+r"(s[5]), "+r"(s[6]), "+r"(s[7]),
                 "+r"(s[8]), "+r"(s[9]), "+r"(s[10]), "+r"(s[11]), "+r"(s[12]), "+r"(s[13]), "+r"(s[14]), "+r"(s[15])
               : "r"(q[0]), "r"(q[1]), "r"(q[2]), "r"(q[3]), "r"(q[4]), "r"(q[5]), "r"(q[6]), "r"(q[7]), "l"(d0)
               : "memory");
}
__device__ __forceinline__ uint32_t hmax2u(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ uint32_t hfma2_relu_u(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t r;
  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
  return r;
}
__device__ __forceinline__ uint32_t hmul2_u(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
} __device__ __forceinline__ uint32_t hfma2_sat_u(uint32_t a, uint32_t b, uint32_t c) { uint32_t r; asm("fma.rn.sat.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
__device__ __forceinline__ float hmax_f(uint32_t a) {
  const __half2 h = *reinterpret_cast<const __half2*>(&a);
  return fmaxf(__low2float(h), __high2float(h));
}
__device__ __forceinline__ uint32_t h2splat(float x) {
  __half2 h = __float2half2_rn(x);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ void wg_qk(float (&s)[32], const uint32_t (&q)[8], uint64_t d0) {
  asm volatile("{\n.reg .pred p0, p1;\n.reg .b64 d1;\nsetp.ne.b32 p0, 0, 0;\nsetp.ne.b32 p1, 1, 0;\nadd.s64 d1, %40, 2;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " SV2_D32 ", {%32, %33, %34, %35}, %40, p0, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " SV2_D32 ", {%36, %37, %38, %39}, d1, p1, 1, 1;\n"
               "wgmma.commit_group.sync.aligned;\n}\n"
               : SV2_A32(s)
               : "r"(q[0]), "r"(q[1]), "r"(q[2]), "r"(q[3]), "r"(q[4]), "r"(q[5]), "r"(q[6]), "r"(q[7]), "l"(d0)
               : "memory");
}
__device__ __forceinline__ void wg_pv(float (&o)[36], const uint32_t (&p)[8], uint64_t d0) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 e1;\nsetp.ne.b32 p, 1, 0;\nadd.s64 e1, %44, 16;\n"
               "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 " SV2_D36 ", {%36, %37, %38, %39}, %44, p, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 " SV2_D36 ", {%40, %41, %42, %43}, e1, p, 1, 1;\n"
               "wgmma.commit_group.sync.aligned;\n}\n"
               : SV2_A36(o)
               : "r"(p[0]), "r"(p[1]), "r"(p[2]), "r"(p[3]), "r"(p[4]), "r"(p[5]), "r"(p[6]), "r"(p[7]), "l"(d0)
               : "memory");
}
__device__ __forceinline__ void wg_qk16n128(uint32_t (&s)[32], const uint32_t (&q)[8], uint64_t d0) {
  asm volatile("{\n.reg .pred p0, p1;\n.reg .b64 d1;\nsetp.ne.b32 p0, 0, 0;\nsetp.ne.b32 p1, 1, 0;\nadd.s64 d1, %40, 2;\n"
               "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %40, p0, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%36, %37, %38, %39}, d1, p1, 1, 1;\n"
               "wgmma.commit_group.sync.aligned;\n}\n"
               : "+r"(s[0]), "+r"(s[1]), "+r"(s[2]), "+r"(s[3]), "+r"(s[4]), "+r"(s[5]), "+r"(s[6]), "+r"(s[7]),
                 "+r"(s[8]), "+r"(s[9]), "+r"(s[10]), "+r"(s[11]), "+r"(s[12]), "+r"(s[13]), "+r"(s[14]), "+r"(s[15]),
                 "+r"(s[16]), "+r"(s[17]), "+r"(s[18]), "+r"(s[19]), "+r"(s[20]), "+r"(s[21]), "+r"(s[22]), "+r"(s[23]),
                 "+r"(s[24]), "+r"(s[25]), "+r"(s[26]), "+r"(s[27]), "+r"(s[28]), "+r"(s[29]), "+r"(s[30]), "+r"(s[31])
               : "r"(q[0]), "r"(q[1]), "r"(q[2]), "r"(q[3]), "r"(q[4]), "r"(q[5]), "r"(q[6]), "r"(q[7]), "l"(d0)
               : "memory");
}
__device__ __forceinline__ void wg_pv128(float (&o)[36], const uint32_t (&p)[16], uint64_t d0) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 e1, e2, e3;\nsetp.ne.b32 p, 1, 0;\n"
               "add.s64 e1, %52, 16;\nadd.s64 e2, %52, 32;\nadd.s64 e3, %52, 48;\n"
               "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 " SV2_D36 ", {%36, %37, %38, %39}, %52, p, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 " SV2_D36 ", {%40, %41, %42, %43}, e1, p, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 " SV2_D36 ", {%44, %45, %46, %47}, e2, p, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 " SV2_D36 ", {%48, %49, %50, %51}, e3, p, 1, 1;\n"
               "wgmma.commit_group.sync.aligned;\n}\n"
               : SV2_A36(o)
               : "r"(p[0]), "r"(p[1]), "r"(p[2]), "r"(p[3]), "r"(p[4]), "r"(p[5]), "r"(p[6]), "r"(p[7]), "r"(p[8]),
                 "r"(p[9]), "r"(p[10]), "r"(p[11]), "r"(p[12]), "r"(p[13]), "r"(p[14]), "r"(p[15]), "l"(d0)
               : "memory");
}
__device__ __forceinline__ uint64_t gdesc_vt128(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32);
}
__device__ __forceinline__ void cstamp(const Params& p, int k) {
  if (!SV_PROF && p.probe != nullptr && threadIdx.x == 0) {
    const size_t c = ((size_t)blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
    p.probe[c * 16 + k] = clock64();
  }
}
__device__ __forceinline__ void stamp(const Params& p, int k) {
  if (p.probe != nullptr && threadIdx.x == 0) {
    const size_t c = ((size_t)blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
    p.probe[c * 16 + k] = gtimer();
  }
}
template <int KG, int NST>
struct Lay {
  static constexpr int LAND = NST * STEPB;
  static constexpr int OFF_V = KG * LAND;
  static constexpr int OFF_VT = 2 * KG * LAND;
  static constexpr int OFF_CS = OFF_VT + 2 * KG * 2 * VTB;
  static constexpr int SMEM = OFF_CS + QL * 32 * 8;
  static constexpr int XM = 4 * 32 * 40 * 4 * 2;
  static constexpr int SMEM_ALLOC = (SMEM > XM ? SMEM : XM) + 1024;
};
template <int KG, int NST, int MINB, bool DEC>
__global__ void __launch_bounds__(KG * 256, MINB) sv2_kernel(const __grid_constant__ Params p) {
  constexpr int NT = KG * 256;
  using LY = Lay<KG, NST>;
  constexpr bool S128 = SV_128 && MINB == 2 && !DEC && KG == 1 && (SV_F16S & 1) != 0;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* sm = (MINB == 1 || SV_M2SMEM) ? smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u)
                          : reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~(uintptr_t)1023);
  const uint32_t sb = su32(sm);
  stamp(p, 0);

#define SV2_TRIG 1

  if (SV2_TRIG && p.pdl) asm volatile("griddepcontrol.launch_dependents;");
  const int s = blockIdx.x, hp = blockIdx.y, b = blockIdx.z, S = gridDim.x;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wg = warp >> 2, wi = warp & 3, h = wg & 1, kg = wg >> 1;
  const int hh = hp * 2 + h;
  const uint32_t rs = (uint32_t)p.hkv * D;
  const __nv_bfloat16* qkv_b = p.qkv + (size_t)b * QL * p.qkv_stride;
  float2* cs = reinterpret_cast<float2*>(sm + LY::OFF_CS);
  const int seq = p.seq_lens[b];
  const int j0 = 2 * wi, j1 = j0 + 1;
  uint2 qr[2][4];
  constexpr int NW = KG * 8, NTASK = (2 * QL + NW - 1) / NW;
  uint32_t nkr[NTASK], nvr[NTASK];
  constexpr bool LOC2 = MINB == 2 && !DEC;
  int64_t nloc[NTASK];
  if constexpr (LOC2) {
#pragma unroll
    for (int i = 0; i < NTASK; ++i) {
      const int tau = warp + NW * i;
      nloc[i] = tau < 2 * QL ? __ldg(p.cache_loc + b * QL + (tau >> 1)) : 0;
    }
  }
  const float kscale = *p.k_scale, vscale = *p.v_scale;
  constexpr int ROWS = 128;
  const int SMRG = (!DEC && p.mhalf && S <= 9 && KG == 1) ? (S + 1) / 2 : S;
  const int RPS = (ROWS + SMRG - 1) / SMRG;
  const int r0 = s < SMRG ? s * RPS : ROWS, r1 = min(r0 + RPS, ROWS);
  const int nitems = max(0, r1 - r0) * 8;
  int lpi = 1;
  while (S <= 36 && lpi < 4 && nitems * lpi * 2 <= NT) lpi *= 2;
  uint4 graw = make_uint4(0, 0, 0, 0);
  auto qkv_loads = [&]() {
    {
      const __nv_bfloat16* q0 = qkv_b + (size_t)j0 * p.qkv_stride + (hh * G + g) * D + 4 * t;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        qr[0][c] = *reinterpret_cast<const uint2*>(q0 + 16 * c);
        qr[1][c] = *reinterpret_cast<const uint2*>(q0 + p.qkv_stride + 16 * c);
      }
    }
#pragma unroll
    for (int i = 0; i < NTASK; ++i) {
      const int tau = warp + NW * i;
      nkr[i] = nvr[i] = 0;
      if (tau < 2 * QL) {
        const int jn = tau >> 1, hn = hp * 2 + (tau & 1);
        const __nv_bfloat16* row = qkv_b + (size_t)jn * p.qkv_stride;
        nkr[i] = *reinterpret_cast<const uint32_t*>(row + (p.hq + hn) * D + 2 * lane);
        nvr[i] = *reinterpret_cast<const uint32_t*>(row + (p.hq + p.hkv + hn) * D + 2 * lane);
      }
    }
  {
      const int it = tid / lpi;
      if (it < nitems) {
        const int R = r0 + (it >> 3), c8 = it & 7, hR = R >> 6, jR = (R >> 3) & 7, qR = R & 7;
        graw = *reinterpret_cast<const uint4*>(qkv_b + (size_t)jR * p.qkv_stride + (p.hq + 2 * p.hkv) * D +
                                               ((hp * 2 + hR) * G + qR) * D + 8 * c8);
      }
    }
  };
  constexpr bool QF2 = SV_QF2 && MINB == 2 && !DEC;



  if (!p.pdl) qkv_loads();
  else if (QF2) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    qkv_loads();
  }

  const int W1 = p.window > 0 ? p.window - 1 : (1 << 30);
  const int lo = max(0, seq - W1), end = seq + QL, N = end - lo;
  const int Q = S * KG;
  const int piece = (((N + Q - 1) / Q) + 15) & ~15;
  int pa[KG], pe[KG];
#pragma unroll
  for (int k = 0; k < KG; ++k) {
    pa[k] = min(lo + (s * KG + k) * piece, end);
    pe[k] = min(pa[k] + piece, end);
  }
  int nsteps = 0;
#pragma unroll
  for (int k = 0; k < KG; ++k) nsteps = max(nsteps, (pe[k] - pa[k] + BK - 1) / BK);
  const int pshift = p.pshift, pmask = (1 << pshift) - 1;
  const int32_t* pt = p.page_table + (size_t)b * p.pt_stride;
  const int tw = tid & 127;
  int pg[NST][2];
#pragma unroll
  for (int st = 0; st < NST; ++st)
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int i = tid + NT * k, kgi = DEC ? kg : i >> 9;
      const int pos = pa[kgi] + st * BK + (DEC ? (tw + 128 * k) >> 2 : (i >> 3) & 63);
      pg[st][k] = (pos < min(pe[kgi], seq)) ? __ldg(pt + (pos >> pshift)) : -1;
    }

  constexpr bool pre2 = NST == 1 || DEC;
  int64_t locs[NTASK];
#pragma unroll
  for (int i = 0; i < NTASK; ++i) {
    const int tau = warp + NW * i;
    locs[i] = 0;
    if (!pre2) continue;



    locs[i] = tau < 2 * QL ? p.cache_loc[b * QL + (tau >> 1)] : 0;

  }

  if (DEC && SV_QF && p.pdl) {
    asm volatile("griddepcontrol.wait;" ::: "memory");

    qkv_loads();

  }
  constexpr bool CS2 = MINB == 2 && !DEC;
  if (DEC && SV_NOROPE && p.inv_freq[0] == 0.f) {
    for (int e = tid; e < QL * 32; e += NT) cs[e] = make_float2(1.f, 0.f);
  } else if (!CS2)
    for (int e = tid; e < QL * 32; e += NT)
      cs[e] = sincos_ang((float)(seq + (e >> 5)) * p.inv_freq[e & 31]);
  constexpr int ISS2 = (SV_ISS2 && CS2) ? 2 : NST;
#pragma unroll
  for (int st = 0; st < ISS2; ++st) {
    if (st < ((DEC && SV_PROG) ? min(nsteps, SV_PROG_PRE) : nsteps)) {
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        if (pg[st][k] >= 0) {
          const int i = tid + NT * k, kgi = DEC ? kg : i >> 9;
          const int slot = DEC ? (tw + 128 * k) >> 2 : (i >> 3) & 63, ch = DEC ? 4 * h + (tw & 3) : i & 7;
          const int pos = pa[kgi] + st * BK + slot;
          const size_t off = (size_t)(((uint32_t)pg[st][k] << pshift) | (uint32_t)(pos & pmask)) * rs + hp * 2 * D + ch * 16;
          const int o = kgi * LY::LAND + st * STEPB + swz(slot, ch);
          cp16(sb + o, p.k_cache + off);
          cp16(sb + LY::OFF_V + o, p.v_cache + off);
        }
      }
      cp_commit();
    }
  }
  stamp(p, 1);
  if (CS2)
    for (int e = tid; e < QL * 32; e += NT)
      cs[e] = sincos_ang((float)(seq + (e >> 5)) * p.inv_freq[e & 31]);
  if (p.pdl && !(DEC && SV_QF) && !QF2) {
    asm volatile("griddepcontrol.wait;" ::: "memory");

    qkv_loads();

  }
#pragma unroll
  for (int k = 0; k < KG; ++k) {
    const int n = pe[k] - pa[k], n64 = (n + BK - 1) & ~(BK - 1);
    for (int e = tid; e < (n64 - n) * 16; e += NT) {
      const int r = n + (e >> 4), c = e & 15;
      *reinterpret_cast<uint4*>(sm + (c >> 3) * LY::OFF_V + k * LY::LAND + r * ROWB + (c & 7) * 16) = make_uint4(0, 0, 0, 0);
    }
  }
  {
    uint8_t* vt = sm + LY::OFF_VT + wg * 2 * VTB;
    const int tw = tid & 127;
    for (int e = tw; e < 2 * 4 * 8; e += 128) {
      const int bf = e >> 5, kgp = (e >> 3) & 3, r = e & 7;

      const int off = (S128 || (DEC && SV_D128)) ? (64 + (e >> 3)) * 128 + r * 16 : bf * VTB + (8 * 4 + kgp) * 128 + r * 16;
      *reinterpret_cast<uint4*>(vt + off) =
          r == 0 ? make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u) : make_uint4(0, 0, 0, 0);
    }
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < NTASK; ++i) {
    const int tau = warp + NW * i;
    if (tau >= 2 * QL) continue;
    const int jn = tau >> 1, hl = tau & 1, pos = seq + jn;
    int kgi = -1;
#pragma unroll
    for (int k = 0; k < KG; ++k)
      if (pos >= pa[k] && pos < pe[k]) kgi = k;
    if (kgi >= 0) {
      const float2 kf = bf2f(nkr[i]), vf = bf2f(nvr[i]);
      float ss = kf.x * kf.x + kf.y * kf.y;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
      const float rn = rsqrtf(ss * (1.0f / D) + RMS_EPS);
      float x0 = kf.x * rn, x1 = kf.y * rn;
      const float2 c = cs[jn * 32 + lane];
      const float y0 = x0 * c.x - x1 * c.y;
      x1 = x0 * c.y + x1 * c.x;
      x0 = y0;
      const float ik = __frcp_rn(kscale), iv = __frcp_rn(vscale);
      const uint16_t k8 = e4m3x2(x0 * ik, x1 * ik), v8 = e4m3x2(vf.x * iv, vf.y * iv);
      int64_t loc;

      if constexpr (LOC2) loc = nloc[i]; else loc = pre2 ? locs[i] : p.cache_loc[b * QL + jn];



      const size_t off = (size_t)loc * rs + (hp * 2 + hl) * D + 2 * lane;
      *reinterpret_cast<uint16_t*>(p.k_cache + off) = k8;
      *reinterpret_cast<uint16_t*>(p.v_cache + off) = v8;
      const int sl = pos - pa[kgi], byte = hl * 64 + 2 * lane;
      const int o = kgi * LY::LAND + (sl >> 6) * STEPB + swz(sl & 63, byte >> 4) + (byte & 15);
      *reinterpret_cast<uint16_t*>(sm + o) = k8;
      *reinterpret_cast<uint16_t*>(sm + LY::OFF_V + o) = v8;
    }
  }
  if (DEC) {
    fence_async();
    __syncthreads();
  }
  uint32_t qa[8];
  {
    float x[2][16];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      float ss = 0.f;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const float2 f0 = bf2f(qr[r][c].x), f1 = bf2f(qr[r][c].y);
        x[r][4 * c] = f0.x; x[r][4 * c + 1] = f0.y; x[r][4 * c + 2] = f1.x; x[r][4 * c + 3] = f1.y;
        ss += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
      }
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      const float rn = rsqrtf(ss * (1.0f / D) + RMS_EPS);
      const int jt = r == 0 ? j0 : j1;
#pragma unroll
      for (int c = 0; c < 4; ++c)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const float2 cc = cs[jt * 32 + 8 * c + 2 * t + e];
          const float a = x[r][4 * c + 2 * e] * rn, bq = x[r][4 * c + 2 * e + 1] * rn;
          x[r][4 * c + 2 * e] = a * cc.x - bq * cc.y;
          x[r][4 * c + 2 * e + 1] = a * cc.y + bq * cc.x;
        }
    }
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      qa[4 * ks + 0] = e4m3x4_f(x[0][8 * ks], x[0][8 * ks + 1], x[0][8 * ks + 2], x[0][8 * ks + 3]);
      qa[4 * ks + 1] = e4m3x4_f(x[1][8 * ks], x[1][8 * ks + 1], x[1][8 * ks + 2], x[1][8 * ks + 3]);
      qa[4 * ks + 2] = e4m3x4_f(x[0][8 * ks + 4], x[0][8 * ks + 5], x[0][8 * ks + 6], x[0][8 * ks + 7]);
      qa[4 * ks + 3] = e4m3x4_f(x[1][8 * ks + 4], x[1][8 * ks + 5], x[1][8 * ks + 6], x[1][8 * ks + 7]);
    }
  }
#pragma unroll
  for (int st = ISS2; st < NST; ++st) {
    if (st < nsteps) {
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        if (pg[st][k] >= 0) {
          const int i = tid + NT * k, kgi = DEC ? kg : i >> 9;
          const int slot = DEC ? (tw + 128 * k) >> 2 : (i >> 3) & 63, ch = DEC ? 4 * h + (tw & 3) : i & 7;
          const int pos = pa[kgi] + st * BK + slot;
          const size_t off = (size_t)(((uint32_t)pg[st][k] << pshift) | (uint32_t)(pos & pmask)) * rs + hp * 2 * D + ch * 16;
          const int o = kgi * LY::LAND + st * STEPB + swz(slot, ch);
          cp16(sb + o, p.k_cache + off);
          cp16(sb + LY::OFF_V + o, p.v_cache + off);
        }
      }
      cp_commit();
    }
  }

  int* const pidx = reinterpret_cast<int*>(cs);
  if constexpr (DEC) {
    __syncthreads();
    if (wg == 0 && (tw & 3) == 0) {
#pragma unroll
      for (int st = SV_PROG_PRE; st < NST; ++st)
#pragma unroll
        for (int k = 0; k < 2; ++k) pidx[(st - SV_PROG_PRE) * 64 + ((tw + 128 * k) >> 2)] = pg[st][k];
    }
    __syncthreads();
  }
  auto issue_st = [&](int st) {
    if (st < nsteps) {
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int slot = (tw + 128 * k) >> 2, ch = 4 * h + (tw & 3);
        const int pgv = pidx[(st - SV_PROG_PRE) * 64 + slot];
        if (pgv >= 0) {
          const int pos = pa[kg] + st * BK + slot;
          const size_t off = (size_t)(((uint32_t)pgv << pshift) | (uint32_t)(pos & pmask)) * rs + hp * 2 * D + ch * 16;
          const int o = kg * LY::LAND + st * STEPB + swz(slot, ch);
          cp16(sb + o, p.k_cache + off);
          cp16(sb + LY::OFF_V + o, p.v_cache + off);
        }
      }
      cp_commit();
    }
  };

  const float c = p.sscale * kscale;

  if constexpr (DEC) {
    uint32_t* gw = reinterpret_cast<uint32_t*>(&graw);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 gg = bf2f(gw[k]);
      const __half2 sg = __floats2half2_rn(__fdividef(1.0f, 1.0f + __expf(-gg.x)), __fdividef(1.0f, 1.0f + __expf(-gg.y)));
      gw[k] = *reinterpret_cast<const uint32_t*>(&sg);
    }
  }

  const float s19 = c * 0x1p-19f;
  float O[36];
#pragma unroll
  for (int i = 0; i < 36; ++i) O[i] = 0.f;
  float m0 = -INFINITY, m1 = -INFINITY;
  const int a = pa[kg], e = pe[kg];
  const int lw0 = seq + j0 - W1 + (SV_MUT == 3), lw1 = seq + j1 - W1 + (SV_MUT == 3);
  const int hi0 = seq + j0 - (SV_MUT == 2), hi1 = seq + j1 - (SV_MUT == 2);
  const uint32_t kland = sb + kg * LY::LAND, vland = sb + LY::OFF_V + kg * LY::LAND;
  const uint32_t vtb = sb + LY::OFF_VT + wg * 2 * VTB;
  const uint64_t dq0 = gdesc_sw(kland) + 4 * h;
  long long pc_b = 0, pc_q = 0, pc_s = 0, pc_v = 0, pc_t = 0;
#define SVP(acc) do { if (SV_PROF) { const long long _n = clock64(); acc += _n - pc_t; pc_t = _n; } } while (0)
  const int nw = DEC ? (e - a + BK - 1) / BK : nsteps;
  int st_lo = 0;

  if constexpr (S128) {




    const int npair = nsteps >> 1;
    for (int bs = 0; bs < npair; ++bs) {
      const int st = 2 * bs;
      cp_wait_dyn(nsteps - 2 - st);
      fence_async();
      __syncthreads();
      if (st == 0) stamp(p, 2);
      const int k0 = a + st * BK, nk = min(2 * BK, e - k0);
      uint32_t S16[32];
      wg_fence();
      wg_qk16n128(S16, qa, dq0 + (uint64_t)((st * STEPB) >> 4));
#pragma unroll
      for (int hs = 0; hs < 2; ++hs) {
        const uint32_t vsrc = vland + (st + hs) * STEPB;
        uint32_t r[2][4];
#pragma unroll
        for (int x = 0; x < 2; ++x) {
          const int key = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1);
          const int chunk = 4 * h + 2 * x + (lane >> 4);
          ldsm_x4_t(vsrc + swz(key, chunk), r[x][0], r[x][1], r[x][2], r[x][3]);
        }
#pragma unroll
        for (int x = 0; x < 2; ++x) {
          const int mi = lane >> 3, n = 32 * x + 2 * (lane & 7) + (mi & 1) + 16 * (mi >> 1);
          stsm_x4(vtb + ((n >> 3) * 8 + 4 * hs + wi) * 128 + (n & 7) * 16, __byte_perm(r[x][0], r[x][1], 0x6420),
                  __byte_perm(r[x][0], r[x][1], 0x7531), __byte_perm(r[x][2], r[x][3], 0x6420),
                  __byte_perm(r[x][2], r[x][3], 0x7531));
        }
      }
      if (SV_MUT != 6) fence_async();
      wg_wait<0>();
      if (SV_MUT != 6) nbar(1 + wg, 128);
      const bool edge = nk < 2 * BK || k0 < seq + (QL - 1) - W1 || k0 + 2 * BK > seq;
      if (edge) {
#pragma unroll
        for (int j = 0; j < 16; ++j)
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            const int kk = 8 * j + 2 * t, pos = k0 + kk;
            const int lw = r ? lw1 : lw0, hi = r ? hi1 : hi0;
            const bool k0k = kk < nk && pos >= lw && pos <= hi, k1k = kk + 1 < nk && pos + 1 >= lw && pos + 1 <= hi;
            const uint32_t keep = (k0k ? 0x0000FFFFu : 0u) | (k1k ? 0xFFFF0000u : 0u);
            S16[2 * j + r] = (S16[2 * j + r] & keep) | (0xFC00FC00u & ~keep);
          }
      }
      float x0, x1;
      {
        uint32_t ya = hmax2u(S16[0], S16[2]), yb = hmax2u(S16[4], S16[6]), yc = hmax2u(S16[8], S16[10]), yd = hmax2u(S16[12], S16[14]);
        uint32_t za = hmax2u(S16[1], S16[3]), zb = hmax2u(S16[5], S16[7]), zc = hmax2u(S16[9], S16[11]), zd = hmax2u(S16[13], S16[15]);
        ya = hmax2u(ya, hmax2u(S16[16], S16[18])); yb = hmax2u(yb, hmax2u(S16[20], S16[22]));
        yc = hmax2u(yc, hmax2u(S16[24], S16[26])); yd = hmax2u(yd, hmax2u(S16[28], S16[30]));
        za = hmax2u(za, hmax2u(S16[17], S16[19])); zb = hmax2u(zb, hmax2u(S16[21], S16[23]));
        zc = hmax2u(zc, hmax2u(S16[25], S16[27])); zd = hmax2u(zd, hmax2u(S16[29], S16[31]));
        x0 = hmax_f(hmax2u(hmax2u(ya, yb), hmax2u(yc, yd)));
        x1 = hmax_f(hmax2u(hmax2u(za, zb), hmax2u(zc, zd)));
      }
      x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 1));
      x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 1));
      x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 2));
      x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 2));
      const float b0 = x0 * c, b1 = x1 * c;
      const float n0 = b0 > m0 ? b0 : m0, n1 = b1 > m1 ? b1 : m1;
      if (__any_sync(0xffffffffu, n0 > m0 || n1 > m1)) {
        const float a0 = (m0 == -INFINITY) ? 1.f : ex2(m0 - n0), a1 = (m1 == -INFINITY) ? 1.f : ex2(m1 - n1);
#pragma unroll
        for (int j = 0; j < 9; ++j) {
          O[4 * j] *= a0; O[4 * j + 1] *= a0;
          O[4 * j + 2] *= a1; O[4 * j + 3] *= a1;
        }
        m0 = n0; m1 = n1;
      }
      uint32_t P[16];
      {
        const float cs0 = (119.625f - 8.f * (m0 == -INFINITY ? 0.f : m0)) * (1.f / 126.f);
        const float cs1 = (119.625f - 8.f * (m1 == -INFINITY ? 0.f : m1)) * (1.f / 126.f);
        const uint32_t ch2 = h2splat(c * (8.f / 126.f)), z0 = h2splat(cs0), z1 = h2splat(cs1);
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          uint32_t W[8];
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) {
            const int j = 4 * kk + jj;
            W[2 * jj] = hmul2_u(hfma2_sat_u(S16[2 * j], ch2, z0), 0x007E007Eu);
            W[2 * jj + 1] = hmul2_u(hfma2_sat_u(S16[2 * j + 1], ch2, z1), 0x007E007Eu);
          }
          P[4 * kk + 0] = __byte_perm(W[0], W[2], 0x6420);
          P[4 * kk + 1] = __byte_perm(W[1], W[3], 0x6420);
          P[4 * kk + 2] = __byte_perm(W[4], W[6], 0x6420);
          P[4 * kk + 3] = __byte_perm(W[5], W[7], 0x6420);
        }
      }
      wg_fence();
      wg_pv128(O, P, gdesc_vt128(vtb));
      wg_wait<0>();
    }
    st_lo = 2 * npair;
  }

  int st_tail = 0;

  if constexpr (DEC) {



    constexpr float TAU = TAU_LAZY;
    const uint32_t vt1 = vtb;
    const int nw2 = (nw + 1) >> 1;
    const uint32_t ch2 = h2splat(c * (8.f / 126.f));
    int j = 0;
    for (; j < nw2; ++j) {
      const int st0 = 2 * j, stl = min(st0 + 1, nsteps - 1);
      const int k0 = a + st0 * BK, nk = min(2 * BK, e - k0);

      if (nk < 2 * BK || k0 < seq + (QL - 1) - W1 || k0 + 2 * BK > seq) break;

      cp_wait_dyn(min(nsteps, SV_PROG_PRE + 2 * j) - 1 - stl);



      fence_async();
      nbar(1 + wg, 128);
      if (j == 0) stamp(p, 2);

      issue_st(SV_PROG_PRE + 2 * j);
      issue_st(SV_PROG_PRE + 2 * j + 1);

      uint32_t S16[32];
      wg_fence();
      wg_qk16n128(S16, qa, dq0 + (uint64_t)((st0 * STEPB) >> 4));
#pragma unroll
      for (int hb = 0; hb < 2; ++hb) {
        const uint32_t vsrc = vland + (st0 + hb) * STEPB;
        uint32_t r[2][4];
#pragma unroll
        for (int x = 0; x < 2; ++x) {
          const int key = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1);
          const int chunk = 4 * h + 2 * x + (lane >> 4);
          ldsm_x4_t(vsrc + swz(key, chunk), r[x][0], r[x][1], r[x][2], r[x][3]);
        }
#pragma unroll
        for (int x = 0; x < 2; ++x) {
          const int mi = lane >> 3, n = 32 * x + 2 * (lane & 7) + (mi & 1) + 16 * (mi >> 1);
          stsm_x4(vt1 + ((n >> 3) * 8 + 4 * hb + wi) * 128 + (n & 7) * 16, __byte_perm(r[x][0], r[x][1], 0x6420),
                  __byte_perm(r[x][0], r[x][1], 0x7531), __byte_perm(r[x][2], r[x][3], 0x6420),
                  __byte_perm(r[x][2], r[x][3], 0x7531));
        }
      }
      fence_async();
      wg_wait<0>();
      nbar(1 + wg, 128);
      uint32_t y0 = hmax2u(S16[0], S16[2]), y1 = hmax2u(S16[1], S16[3]);
#pragma unroll
      for (int jj = 2; jj < 16; ++jj) {
        y0 = hmax2u(y0, S16[2 * jj]);
        y1 = hmax2u(y1, S16[2 * jj + 1]);
      }
      float x0 = hmax_f(y0), x1 = hmax_f(y1);
      if (__any_sync(0xffffffffu, x0 * c > m0 + TAU || x1 * c > m1 + TAU)) {
        x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 1));
        x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 1));
        x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 2));
        x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 2));
        const float b0 = x0 * c, b1 = x1 * c;
        const float n0 = b0 > m0 + TAU ? b0 : m0, n1 = b1 > m1 + TAU ? b1 : m1;
        const float a0 = (m0 == -INFINITY) ? 1.f : ex2(m0 - n0), a1 = (m1 == -INFINITY) ? 1.f : ex2(m1 - n1);
#pragma unroll
        for (int jj = 0; jj < 9; ++jj) {
          O[4 * jj] *= a0; O[4 * jj + 1] *= a0;
          O[4 * jj + 2] *= a1; O[4 * jj + 3] *= a1;
        }
        m0 = n0; m1 = n1;
      }
      uint32_t P[16];
      {
        const float cs0 = (103.625f - 8.f * (m0 == -INFINITY ? 0.f : m0)) * (1.f / 126.f);
        const float cs1 = (103.625f - 8.f * (m1 == -INFINITY ? 0.f : m1)) * (1.f / 126.f);
        const uint32_t z0 = h2splat(cs0), z1 = h2splat(cs1);
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          uint32_t W[8];
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) {
            W[2 * jj] = hmul2_u(hfma2_sat_u(S16[2 * (4 * kk + jj)], ch2, z0), 0x007E007Eu);
            W[2 * jj + 1] = hmul2_u(hfma2_sat_u(S16[2 * (4 * kk + jj) + 1], ch2, z1), 0x007E007Eu);
          }
          P[4 * kk + 0] = __byte_perm(W[0], W[2], 0x6420);
          P[4 * kk + 1] = __byte_perm(W[1], W[3], 0x6420);
          P[4 * kk + 2] = __byte_perm(W[4], W[6], 0x6420);
          P[4 * kk + 3] = __byte_perm(W[5], W[7], 0x6420);
        }
      }
      wg_fence();
      wg_pv128(O, P, gdesc_vt128(vt1));
      wg_wait<0>();
    }
    st_tail = 2 * j;

    for (int st = SV_PROG_PRE + 2 * j; st < nsteps; ++st) issue_st(st);

    if (st_tail < nw) {

      nbar(1 + wg, 128);
      uint8_t* vtp = sm + LY::OFF_VT + wg * 2 * VTB;
      const int tw = tid & 127;
      if (tw < 2 * 4 * 8) {
        const int bf = tw >> 5, kgp = (tw >> 3) & 3, r = tw & 7;
        *reinterpret_cast<uint4*>(vtp + bf * VTB + (8 * 4 + kgp) * 128 + r * 16) =
            r == 0 ? make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u) : make_uint4(0, 0, 0, 0);
      }
      fence_async();
      nbar(1 + wg, 128);
    }
  }

  if (DEC) st_lo = st_tail;
  for (int st = st_lo; st < nw; ++st) {
    if (SV_PROF) pc_t = clock64();
    cp_wait_dyn(nsteps - 1 - st);
    fence_async();
    if (DEC) nbar(1 + wg, 128); else __syncthreads();
    SVP(pc_b);
    if (st == 0) stamp(p, 2);
    const int k0 = a + st * BK, nk = min(BK, e - k0);
    if (!DEC && nk <= 0) continue;
    constexpr bool F16 = (SV_F16S & (DEC ? 2 : 1)) != 0;
    float Sv[32];
    uint32_t S16[16];
    wg_fence();
    if (F16) wg_qk16(S16, qa, dq0 + (uint64_t)((st * STEPB) >> 4));
    else wg_qk(Sv, qa, dq0 + (uint64_t)((st * STEPB) >> 4));
    {
      const uint32_t vsrc = vland + st * STEPB, vt = vtb + ((st & 1) | (int)S128) * VTB;
      uint32_t r[2][4];
#pragma unroll
      for (int x = 0; x < 2; ++x) {
        const int key = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1);
        const int chunk = 4 * h + 2 * x + (lane >> 4);
        ldsm_x4_t(vsrc + swz(key, chunk), r[x][0], r[x][1], r[x][2], r[x][3]);
      }
      if (SV_VTDELAY > 0 && wi == 3) {
        const unsigned long long t0 = gtimer();
        while (gtimer() - t0 < (unsigned long long)SV_VTDELAY) {}
      }
#pragma unroll
      for (int x = 0; x < 2; ++x) {
        const int mi = lane >> 3, n = 32 * x + 2 * (lane & 7) + (mi & 1) + 16 * (mi >> 1);
        stsm_x4(vt + ((n >> 3) * 4 + wi) * 128 + (n & 7) * 16, __byte_perm(r[x][0], r[x][1], 0x6420),
                __byte_perm(r[x][0], r[x][1], 0x7531), __byte_perm(r[x][2], r[x][3], 0x6420),
                __byte_perm(r[x][2], r[x][3], 0x7531));
      }
      if (SV_MUT != 6) fence_async();
    }
    wg_wait<0>();
    if (SV_MUT != 6) nbar(1 + wg, 128);
    SVP(pc_q);
    if (F16) {
      const bool edge16 = nk < BK || k0 < seq + (QL - 1) - W1 || k0 + BK > seq;
      if (edge16) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            const int kk = 8 * j + 2 * t, pos = k0 + kk;
            const int lw = r ? lw1 : lw0, hi = r ? hi1 : hi0;
            const bool k0k = kk < nk && pos >= lw && pos <= hi, k1k = kk + 1 < nk && pos + 1 >= lw && pos + 1 <= hi;
            const uint32_t keep = (k0k ? 0x0000FFFFu : 0u) | (k1k ? 0xFFFF0000u : 0u);
            S16[2 * j + r] = (S16[2 * j + r] & keep) | (0xFC00FC00u & ~keep);
          }
      }
    }
    const bool edge = !F16 && (nk < BK || k0 < seq + (QL - 1) - W1 || k0 + BK > seq);
    if (edge) {
#pragma unroll
      for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int ee = 0; ee < 4; ++ee) {
          const int kk = 8 * j + 2 * t + (ee & 1), pos = k0 + kk;
          const bool keep = kk < nk && ((ee & 2) ? (pos >= lw1 && pos <= hi1) : (pos >= lw0 && pos <= hi0));
          if (!keep) Sv[4 * j + ee] = -INFINITY;
        }
    }
    float x0, x1;
    if (F16) {
      const uint32_t y0 = hmax2u(hmax2u(hmax2u(S16[0], S16[2]), hmax2u(S16[4], S16[6])), hmax2u(hmax2u(S16[8], S16[10]), hmax2u(S16[12], S16[14])));
      const uint32_t y1 = hmax2u(hmax2u(hmax2u(S16[1], S16[3]), hmax2u(S16[5], S16[7])), hmax2u(hmax2u(S16[9], S16[11]), hmax2u(S16[13], S16[15])));
      x0 = hmax_f(y0); x1 = hmax_f(y1);
    } else {
      x0 = fmaxf(Sv[0], Sv[1]); x1 = fmaxf(Sv[2], Sv[3]);
#pragma unroll
      for (int j = 1; j < 8; ++j) {
        x0 = fmaxf(x0, fmaxf(Sv[4 * j], Sv[4 * j + 1]));
        x1 = fmaxf(x1, fmaxf(Sv[4 * j + 2], Sv[4 * j + 3]));
      }
    }
    x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 1));
    x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 1));
    x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 2));
    x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 2));
    const float b0 = x0 * c, b1 = x1 * c;
    constexpr float TAU = DEC ? TAU_LAZY : 0.f;
    const float n0 = b0 > m0 + TAU ? b0 : m0, n1 = b1 > m1 + TAU ? b1 : m1;
    if (__any_sync(0xffffffffu, n0 > m0 || n1 > m1)) {
      const float a0 = (m0 == -INFINITY) ? 1.f : ex2(m0 - n0), a1 = (m1 == -INFINITY) ? 1.f : ex2(m1 - n1);
#pragma unroll
      for (int j = 0; j < 9; ++j) {
        O[4 * j] *= a0; O[4 * j + 1] *= a0;
        O[4 * j + 2] *= a1; O[4 * j + 3] *= a1;
      }
      m0 = n0; m1 = n1;
    }
    uint32_t P[8];
    {
      const float cs0 = ((DEC ? 103.625f : 119.625f) - 8.f * (m0 == -INFINITY ? 0.f : m0)) * (F16 ? 1.f / 126.f : 0x1p-24f);
      const float cs1 = ((DEC ? 103.625f : 119.625f) - 8.f * (m1 == -INFINITY ? 0.f : m1)) * (F16 ? 1.f / 126.f : 0x1p-24f);
      uint32_t W[16];
      if (F16) {
        const uint32_t ch2 = h2splat(c * (8.f / 126.f)), z0 = h2splat(cs0), z1 = h2splat(cs1);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          W[2 * j] = hmul2_u(hfma2_sat_u(S16[2 * j], ch2, z0), 0x007E007Eu);
          W[2 * j + 1] = hmul2_u(hfma2_sat_u(S16[2 * j + 1], ch2, z1), 0x007E007Eu);
        }
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          W[2 * j] = f2h2_relu(fmaf(Sv[4 * j + 1], s19 * 0.25f, cs0), fmaf(Sv[4 * j], s19 * 0.25f, cs0));
          W[2 * j + 1] = f2h2_relu(fmaf(Sv[4 * j + 3], s19 * 0.25f, cs1), fmaf(Sv[4 * j + 2], s19 * 0.25f, cs1));
        }
      }
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        P[4 * kk + 0] = __byte_perm(W[8 * kk + 0], W[8 * kk + 2], 0x6420);
        P[4 * kk + 1] = __byte_perm(W[8 * kk + 1], W[8 * kk + 3], 0x6420);
        P[4 * kk + 2] = __byte_perm(W[8 * kk + 4], W[8 * kk + 6], 0x6420);
        P[4 * kk + 3] = __byte_perm(W[8 * kk + 5], W[8 * kk + 7], 0x6420);
      }
    }
    SVP(pc_s);
    wg_fence();
    wg_pv(O, P, gdesc_vt(vtb + ((st & 1) | (int)S128) * VTB));
    wg_wait<0>();
    SVP(pc_v);
  }
  if (SV_PROF && p.probe != nullptr && threadIdx.x == 0) {
    const size_t c = ((size_t)blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
    p.probe[c * 16 + 11] = pc_b; p.probe[c * 16 + 12] = pc_q; p.probe[c * 16 + 13] = pc_s; p.probe[c * 16 + 14] = pc_v;
  }
  stamp(p, 3);
  cstamp(p, 11);
  float l0 = __shfl_sync(0xffffffffu, O[32], lane & ~3), l1 = __shfl_sync(0xffffffffu, O[34], lane & ~3);
  cstamp(p, 12);
  if (m0 == -INFINITY) m0 = -1e30f;
  if (m1 == -INFINITY) m1 = -1e30f;
  if (KG > 1) {
    __syncthreads();
    float* xm = reinterpret_cast<float*>(sm);
    if (kg == 1) {
      float* d = xm + ((warp - 8) * 32 + lane) * 40;
#pragma unroll
      for (int j = 0; j < 8; ++j) *reinterpret_cast<float4*>(d + 4 * j) = make_float4(O[4 * j], O[4 * j + 1], O[4 * j + 2], O[4 * j + 3]);
      *reinterpret_cast<float4*>(d + 32) = make_float4(m0, m1, l0, l1);
    }
    __syncthreads();
    if (kg == 0) {
      const float* d = xm + (warp * 32 + lane) * 40;
      const float4 ml = *reinterpret_cast<const float4*>(d + 32);
      const float n0 = fmaxf(m0, ml.x), n1 = fmaxf(m1, ml.y);
      const float a0 = ex2(m0 - n0), b0 = ex2(ml.x - n0), a1 = ex2(m1 - n1), b1 = ex2(ml.y - n1);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float4 v = *reinterpret_cast<const float4*>(d + 4 * j);
        O[4 * j] = O[4 * j] * a0 + v.x * b0; O[4 * j + 1] = O[4 * j + 1] * a0 + v.y * b0;
        O[4 * j + 2] = O[4 * j + 2] * a1 + v.z * b1; O[4 * j + 3] = O[4 * j + 3] * a1 + v.w * b1;
      }
      l0 = l0 * a0 + ml.z * b0; l1 = l1 * a1 + ml.w * b1;
      m0 = n0; m1 = n1;
    }
  }
  const int unit = b * gridDim.y + hp;
  __half* Oh = reinterpret_cast<__half*>(p.ws) + (size_t)unit * ROWS * S * D;
  float2* ML = reinterpret_cast<float2*>(p.ws + (size_t)gridDim.z * gridDim.y * ROWS * S * (D / 2)) + (size_t)unit * ROWS * S;
  if (SV_DELAY > 0 && s == S - 1) {
    const unsigned long long t0 = gtimer();
    while (gtimer() - t0 < (unsigned long long)SV_DELAY) {}
  }
  if (kg == 0) {
    uint8_t* stg = sm + LY::OFF_VT + wg * 2 * VTB + wi * 2048;
    const float i0 = l0 > 0.f ? 1.0f / l0 : 0.f, i1 = l1 > 0.f ? 1.0f / l1 : 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      *reinterpret_cast<__half2*>(stg + g * 128 + ((j ^ (g & 7)) << 4) + 4 * t) = __floats2half2_rn(O[4 * j] * i0, O[4 * j + 1] * i0);
      *reinterpret_cast<__half2*>(stg + (g + 8) * 128 + ((j ^ (g & 7)) << 4) + 4 * t) = __floats2half2_rn(O[4 * j + 2] * i1, O[4 * j + 3] * i1);
    }
    __syncwarp();
    const int Rw = h * 64 + 16 * wi;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int e = lane + 32 * k, r = e >> 3, c = e & 7;
      const uint4 v = *reinterpret_cast<const uint4*>(stg + r * 128 + ((c ^ (r & 7)) << 4));
      stp(reinterpret_cast<uint4*>(Oh + ((size_t)(Rw + r) * S + s) * D + 8 * c), v);
    }
    if (t == 0) {
      stp(ML + (size_t)(Rw + g) * S + s, make_float2(m0, l0));
      stp(ML + (size_t)(Rw + g + 8) * S + s, make_float2(m1, l1));
    }
  }
  cstamp(p, 13);
  stamp(p, 4);
  __syncthreads();
  cstamp(p, 14);
  stamp(p, 10);
  int co_prev = -1;
  if (tid == 0) {
    int* tk = p.tickets + unit;
    asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(tk) : "memory");
    stamp(p, 5);
    if (s < SMRG) {
      if (DEC && SV_CO == 2) co_prev = atomicAdd(tk, 1);
      if (SV_MUT != 1) {
        int v;
        do {
          asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(tk) : "memory");
        } while (v < S);
      }
      if (DEC && SV_CO >= 1) {
        if (SV_CO == 1) co_prev = atomicAdd(tk, 1);
      } else {
        const int prev = atomicAdd(tk, 1);
        if (prev == S + SMRG - 1 && SV_MUT != 4) atomicExch(tk, 0);
      }
    }
  }
  __syncthreads();
  stamp(p, 6);
  if constexpr (DEC) {
    float* xs = reinterpret_cast<float*>(sm);
    const int R = s, sub = lane >> 3, c8 = lane & 7, nsrc = SV_MUT == 5 ? S - 1 : S;
    if (R < ROWS) {
      float2 ml[5];
      uint4 vh[5];
#pragma unroll
      for (int k = 0; k < 5; ++k) {
        const int q = min(4 * warp + sub + 32 * k, nsrc - 1);
        ml[k] = ldp(ML + (size_t)R * S + q);
        vh[k] = ldp(reinterpret_cast<const uint4*>(Oh + ((size_t)R * S + q) * D + 8 * c8));
      }
      float M = -1e30f;
#pragma unroll
      for (int k = 0; k < 5; ++k) M = fmaxf(M, ml[k].x);
      M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 8));
      M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 16));
      if (lane == 0) xs[warp] = M;
      __syncthreads();
#pragma unroll 1
      for (int w = 0; w < 8; ++w) M = fmaxf(M, xs[w]);
      float Ls = 0.f, Oa[8];
#pragma unroll
      for (int d = 0; d < 8; ++d) Oa[d] = 0.f;
#pragma unroll
      for (int k = 0; k < 5; ++k) {
        const float w = (4 * warp + sub + 32 * k < nsrc) ? ex2(ml[k].x - M) * ml[k].y : 0.f;
        Ls += w;
        const __half2* hv = reinterpret_cast<const __half2*>(&vh[k]);
#pragma unroll
        for (int d = 0; d < 4; ++d) {
          const float2 f = __half22float2(hv[d]);
          Oa[2 * d] += f.x * w; Oa[2 * d + 1] += f.y * w;
        }
      }
#pragma unroll 1
      for (int o = 8; o < 32; o <<= 1) {
        Ls += __shfl_xor_sync(0xffffffffu, Ls, o);
#pragma unroll
        for (int d = 0; d < 8; ++d) Oa[d] += __shfl_xor_sync(0xffffffffu, Oa[d], o);
      }
      float* xw = xs + 16 + (warp * 8 + c8) * 10;
      if (sub == 0) {
#pragma unroll
        for (int d = 0; d < 8; ++d) xw[d] = Oa[d];
        xw[8] = Ls;
      }
      __syncthreads();
      if (warp == 0) {
        Ls = 0.f;
#pragma unroll
        for (int d = 0; d < 8; ++d) Oa[d] = 0.f;
#pragma unroll 1
        for (int w = 0; w < 8; ++w) {
          const float* xr = xs + 16 + (w * 8 + c8) * 10;
#pragma unroll
          for (int d = 0; d < 8; ++d) Oa[d] += xr[d];
          Ls += xr[8];
        }
        const float inv = __fdividef(vscale, Ls);
        float ss = 0.f;
#pragma unroll
        for (int d = 0; d < 8; ++d) { Oa[d] *= inv; ss += Oa[d] * Oa[d]; }
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        if (lane < 8) {
          const float r = rsqrtf(ss * (1.0f / D) + RMS_EPS);
          const int hR = R >> 6, jR = (R >> 3) & 7, qR = R & 7;
          const int col = ((hp * 2 + hR) * G + qR) * D + 8 * c8;
          const uint32_t* gw = reinterpret_cast<const uint32_t*>(&graw);
          uint4 ov;
          uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
          for (int k = 0; k < 4; ++k) {

            const float2 gg = __half22float2(*reinterpret_cast<const __half2*>(&gw[k]));
            __nv_bfloat162 ob = __floats2bfloat162_rn(Oa[2 * k] * r * gg.x, Oa[2 * k + 1] * r * gg.y);




            ow[k] = *reinterpret_cast<uint32_t*>(&ob);
          }
          *reinterpret_cast<uint4*>(p.out + (size_t)(b * QL + jR) * (p.hq * D) + col) = ov;
        }
      }
    }
    stamp(p, 9);
    if (tid == 0 && s < SMRG && co_prev == S + SMRG - 1 && SV_MUT != 4) atomicExch(p.tickets + unit, 0);
    return;
  } else {
  const int nsrc = SV_MUT == 5 ? S - 1 : S;
  constexpr int MAXQ = 9;
  for (int base = 0; base < nitems * lpi; base += NT) {
    const int slot = base + tid, it = slot / lpi, sub = slot % lpi;
    const bool act = it < nitems;
    const int R = r0 + (act ? (it >> 3) : 0), c8 = it & 7;
    float2 ml[MAXQ];
    uint4 vh[MAXQ];
#pragma unroll
    for (int k = 0; k < MAXQ; ++k) {
      const int q = min(sub + lpi * k, nsrc - 1);
      ml[k] = ldp(ML + (size_t)R * S + q);
      vh[k] = ldp(reinterpret_cast<const uint4*>(Oh + ((size_t)R * S + q) * D + 8 * c8));
    }
    float M = -1e30f;
#pragma unroll
    for (int k = 0; k < MAXQ; ++k) M = fmaxf(M, ml[k].x);
    for (int o = 1; o < lpi; o <<= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
    stamp(p, 7);
    float Ls = 0.f, Oa[8];
#pragma unroll
    for (int d = 0; d < 8; ++d) Oa[d] = 0.f;
#pragma unroll
    for (int k = 0; k < MAXQ; ++k) {
      const float w = (sub + lpi * k < nsrc) ? ex2(ml[k].x - M) * ml[k].y : 0.f;
      Ls += w;
      const __half2* hv = reinterpret_cast<const __half2*>(&vh[k]);
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        const float2 f = __half22float2(hv[d]);
        Oa[2 * d] += f.x * w; Oa[2 * d + 1] += f.y * w;
      }
    }
    for (int o = 1; o < lpi; o <<= 1) {
      Ls += __shfl_xor_sync(0xffffffffu, Ls, o);
#pragma unroll
      for (int d = 0; d < 8; ++d) Oa[d] += __shfl_xor_sync(0xffffffffu, Oa[d], o);
    }
    stamp(p, 8);
    const float inv = act ? __fdividef(vscale, Ls) : 0.f;
    float ss = 0.f;
#pragma unroll
    for (int d = 0; d < 8; ++d) { Oa[d] *= inv; ss += Oa[d] * Oa[d]; }
    for (int o = lpi; o < 8 * lpi; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (act && sub == 0) {
      const float r = rsqrtf(ss * (1.0f / D) + RMS_EPS);
      const int hR = R >> 6, jR = (R >> 3) & 7, qR = R & 7;
      const int col = ((hp * 2 + hR) * G + qR) * D + 8 * c8;
      const uint32_t* gw = reinterpret_cast<const uint32_t*>(&graw);
      uint4 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 gg = bf2f(gw[k]);
        __nv_bfloat162 ob = __floats2bfloat162_rn(Oa[2 * k] * r / (1.0f + __expf(-gg.x)), Oa[2 * k + 1] * r / (1.0f + __expf(-gg.y)));
        ow[k] = *reinterpret_cast<uint32_t*>(&ob);
      }
      *reinterpret_cast<uint4*>(p.out + (size_t)(b * QL + jR) * (p.hq * D) + col) = ov;
    }
  }
  }
  stamp(p, 9);
}
struct Plan { int KG, NST, S, MINB; bool DEC; size_t smem; };
constexpr int NSTS[4] = {1, 2, 5, 10};
inline int piece_of(int window, int S, int KG) {
  const int N = window - 1 + QL, Q = S * KG;
  return (((N + Q - 1) / Q) + 15) & ~15;
}
inline size_t smem_of(int KG, int NST) {
  if (KG == 1) {
    switch (NST) {
      case 1: return Lay<1, 1>::SMEM_ALLOC;
      case 2: return Lay<1, 2>::SMEM_ALLOC;
      case 5: return Lay<1, 5>::SMEM_ALLOC;
      default: return Lay<1, 10>::SMEM_ALLOC;
    }
  }
  return Lay<2, 5>::SMEM_ALLOC;
}
inline int occ_of(int KG, int NST, int MINB);
inline bool make_plan(int batch, int hkv, int window, int nsm, int fkg, int fs, Plan& pl, int max_kv = 0) {
  if (hkv % 2) return false;
  const int units = batch * hkv / 2;
  if (window <= 0) {
    if (units != 1 || max_kv <= 0) return false;
    pl.KG = 1; pl.MINB = 1;
    pl.S = fs > 0 ? fs : nsm;
    if (pl.S < 128) return false;
    const int piece = (((max_kv + pl.S - 1) / pl.S) + 15) & ~15;
    const int nst = (piece + BK - 1) / BK;
    if (nst > 10) return false;
    pl.NST = 10;
    pl.smem = smem_of(1, pl.NST);
    return pl.smem <= 227 * 1024 && (size_t)pl.S <= (size_t)nsm * occ_of(1, pl.NST, 1);
  }
  pl.KG = fkg > 0 ? fkg : 1;
  int S = nsm / units;
  if (S > 33) S = 33;
  if (fs > 0) S = fs;
  if (S < 1) return false;
  pl.MINB = 1;
  if (units >= 24 && fkg <= 0 && fs <= 0 &&
      (piece_of(window, 2 * S, 1) + BK - 1) / BK <= 5) {
    S *= 2;
    pl.MINB = 2;
  }
  pl.S = S;
  const int nst = (piece_of(window, S, pl.KG) + BK - 1) / BK;
  pl.NST = 0;
  if (pl.MINB == 2) pl.NST = 5;
  else if (pl.KG == 2) pl.NST = nst <= 5 ? 5 : 0;
  else
    for (int i = 0; i < 3; ++i)
      if (NSTS[i] >= nst) { pl.NST = NSTS[i]; break; }
  if (pl.NST == 0 || nst > pl.NST) return false;
  pl.smem = smem_of(pl.KG, pl.NST);
  const int rps = (128 + S - 1) / S, items = rps * 8;
  int lpi = 1;
  while (lpi < 4 && items * lpi * 2 <= pl.KG * 256) lpi *= 2;
  return pl.smem <= 227 * 1024 && (size_t)units * S <= (size_t)nsm * occ_of(pl.KG, pl.NST, pl.MINB) && S <= 9 * lpi &&
         items * lpi <= pl.KG * 256;
}
template <int KG, int NST, int MINB, bool DEC>
inline int occ_t() {
  static int n = -1;
  if (n < 0) {
    auto k = sv2_kernel<KG, NST, MINB, DEC>;
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Lay<KG, NST>::SMEM_ALLOC);
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, k, KG * 256, Lay<KG, NST>::SMEM_ALLOC) != cudaSuccess) n = 0;
  }
  return n;
}
inline int occ_of(int KG, int NST, int MINB) {
  if (KG == 1 && MINB == 2) return occ_t<1, 5, 2, false>();
  if (KG == 1) return NST == 1 ? occ_t<1, 1, 1, false>() : NST == 2 ? occ_t<1, 2, 1, false>() : NST == 5 ? occ_t<1, 5, 1, false>() : occ_t<1, 10, 1, true>();
  return occ_t<2, 5, 1, false>();
}
template <int KG, int NST, int MINB, bool DEC>
inline cudaError_t launch_t(const Params& p, const Plan& pl, int batch, cudaStream_t st) {
  auto k = sv2_kernel<KG, NST, MINB, DEC>;
  cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)pl.smem);
  if (DEC && OB1_V1F_TS > 0) cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  dim3 grid(pl.S, p.hkv / 2, batch);
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid; cfg.blockDim = dim3(KG * 256); cfg.dynamicSmemBytes = pl.smem; cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = p.pdl ? 1 : 0;
  return cudaLaunchKernelEx(&cfg, k, p);
}
inline cudaError_t launch(const Params& p, const Plan& pl, int batch, cudaStream_t st) {
  if (pl.KG == 1 && pl.MINB == 2 && pl.NST == 5) return launch_t<1, 5, 2, false>(p, pl, batch, st);
  if (pl.KG == 1) {
    switch (pl.NST) {
      case 1: return launch_t<1, 1, 1, false>(p, pl, batch, st);
      case 2: return launch_t<1, 2, 1, false>(p, pl, batch, st);
      case 5: return launch_t<1, 5, 1, false>(p, pl, batch, st);
      case 10: return launch_t<1, 10, 1, true>(p, pl, batch, st);
    }
  } else if (pl.NST == 5) {
    return launch_t<2, 5, 1, false>(p, pl, batch, st);
  }
  return cudaErrorInvalidValue;
}
}
#include <cstdint>



namespace moe_layout {
constexpr int LAYOUT_VERSION = 2;
constexpr int IMG_STAGE = 18432;
constexpr int IMG_CODES = 16384;
constexpr int IMG_ROWS = 256;
constexpr int IMG_K = 128;
__host__ __device__ __forceinline__ int w13_src_row(int r, int I) {
  const int u = r >> 8, w = (r >> 4) & 15, j = r & 15;
  const int f = 128 * u + 8 * w + (j & 7);
  return j < 8 ? f : I + f;
}
__host__ __device__ __forceinline__ int w13_feature(int u, int w, int g) { return 128 * u + 8 * w + g; }
__host__ __device__ __forceinline__ size_t img_offset(int rb, int ks) { return ((size_t)rb * 32 + ks) * IMG_STAGE; }
}
namespace moe_large {
template <int NT> struct WG;
template <> struct WG<1> {
  __device__ __forceinline__ static void mma(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b));
  }
};
template <> struct WG<2> {
  __device__ __forceinline__ static void mma(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b));
  }
};
template <> struct WG<3> {
  __device__ __forceinline__ static void mma(float (&d)[12], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b));
  }
};
template <> struct WG<4> {
  __device__ __forceinline__ static void mma(float (&d)[16], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b));
  }
};
template <> struct WG<5> {
  __device__ __forceinline__ static void mma(float (&d)[20], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, {%20,%21,%22,%23}, %24, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b));
  }
};
template <> struct WG<6> {
  __device__ __forceinline__ static void mma(float (&d)[24], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b));
  }
};
template <> struct WG<7> {
  __device__ __forceinline__ static void mma(float (&d)[28], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27}, {%28,%29,%30,%31}, %32, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b));
  }
};
template <> struct WG<8> {
  __device__ __forceinline__ static void mma(float (&d)[32], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b));
  }
};
template <> struct WG<10> {
  __device__ __forceinline__ static void mma(float (&d)[40], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39}, {%40,%41,%42,%43}, %44, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b));
  }
};
template <> struct WG<12> {
  __device__ __forceinline__ static void mma(float (&d)[48], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, {%48,%49,%50,%51}, %52, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b));
  }
};
}
namespace moe_large {
constexpr int H = 4096;
constexpr int I = 4096;
constexpr int TOPK = 8;
constexpr int MAXE = 32;
constexpr int NCTA = 132;
constexpr int NCW = 16;
constexpr int NTHR = (NCW + 4) * 32;
#define MOEL_PRODFIRST 0
constexpr int PW = MOEL_PRODFIRST ? 0 : NCW;
constexpr int CW0 = MOEL_PRODFIRST ? 4 : 0;
constexpr int NKS = 32;
constexpr int MAXT = 128;
constexpr int NSLOT = 16;

#define MOEL_MUTANT_RDY 0

#define MOEL_LEAN 1
#define MOEL_NOPOST 0
#define MOEL_EARLY 0
constexpr int ARENA = (MOEL_EARLY ? 212 : MOEL_LEAN ? 216 : 218) * 1024;
constexpr int DSMEM = ARENA + 2048;
constexpr int WIMG = moe_layout::IMG_STAGE;
#define MOEL_MODE 0

#define MOEL_XGATHER 2
#define MOEL_TAILU 132
#define MOEL_PIECES 4
constexpr int TAILU = MOEL_TAILU, PIECES = MOEL_PIECES;
#define MOEL_TAIL1 0
constexpr int NPQ = 8;
#define MOEL_ITQ 2
constexpr int ITQ = MOEL_ITQ;
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(tx) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
  uint32_t a = smem_u32(b);
  asm volatile(
      "{\n.reg .pred p;\nWAIT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra WAIT_%=;\n}\n" :: "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ uint32_t mul_bf16x2(uint32_t a, uint32_t b) {
  uint32_t d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d;
}
__device__ __forceinline__ void red_add(float* p, float v) {
  asm volatile("red.global.add.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ int ld_relaxed(const int* p) {
  int v; asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ bool mbar_test(uint64_t* b, uint32_t parity) {
  uint32_t r;
  asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(r) : "r"(smem_u32(b)), "r"(parity) : "memory");
  return r != 0;
}
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
template <int K> __device__ __forceinline__ void fence_acc(float (&d)[K]) {
#pragma unroll
  for (int i = 0; i < K; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ uint64_t b_desc(uint32_t saddr) {
  return (uint64_t)(((saddr & 0x3FFFF) >> 4) | ((128 >> 4) << 16)) | ((uint64_t)(2048 >> 4) << 32);
}
__device__ __forceinline__ uint32_t scale2(uint32_t v) {
  uint32_t hs;
  asm("{.reg .b16 lo; cvt.u16.u32 lo, %1; cvt.rn.f16x2.e4m3x2 %0, lo;}" : "=r"(hs) : "r"(v));
  uint32_t b = (hs >> 3) & 0x0FFF0FFFu;
  b = mul_bf16x2(b, 0x7F007F00u);
  return mul_bf16x2(b, 0x73007300u);
}
__device__ __forceinline__ void deq_word(uint32_t q, uint32_t s0, uint32_t s1, uint32_t (&a)[4]) {
  constexpr uint32_t M = 0x81C081C0u;
  a[0] = mul_bf16x2(q & M, s0);
  a[1] = mul_bf16x2((q << 4) & M, s1);
  a[2] = mul_bf16x2(__funnelshift_l(q, q, 10) & M, s0);
  a[3] = mul_bf16x2(((q << 6) & 0x80C080C0u) | ((q >> 2) & 0x01000100u), s1);
}
__device__ __forceinline__ uint32_t mul_lo2(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("{.reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {l, l}; mul.rn.bf16x2 %0, %1, t;}" : "=r"(d) : "r"(a), "r"(s));
  return d;
}
__device__ __forceinline__ uint32_t mul_hi2(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("{.reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {h, h}; mul.rn.bf16x2 %0, %1, t;}" : "=r"(d) : "r"(a), "r"(s));
  return d;
}
__device__ __forceinline__ void deq_word_v2(uint32_t w, uint32_t bs, uint32_t (&r)[4]) {
  constexpr uint32_t M = 0x81C081C0u;
  r[0] = mul_lo2(w & M, bs);
  r[1] = mul_hi2((w << 4) & M, bs);
  r[2] = mul_lo2(__funnelshift_l(w, w, 10) & M, bs);
  r[3] = mul_hi2(((w << 6) ^ (w >> 2)) & M, bs);
}
__device__ __forceinline__ uint32_t sub_scales(uint32_t sw, int sc) {
  const uint32_t x = (sc ? __funnelshift_l(sw, sw, 8) : sw) & 0x07F007F0u;
  return mul_bf16x2(mul_bf16x2(x, 0x7F007F00u), 0x77007700u);
}
__device__ __forceinline__ void deq4(const uint4 q, uint32_t bs, uint32_t (&a)[4][4]) {
  deq_word_v2(q.x, bs, a[0]); deq_word_v2(q.y, bs, a[1]); deq_word_v2(q.z, bs, a[2]); deq_word_v2(q.w, bs, a[3]);
}
__device__ __forceinline__ int code_off(int lane, int sc) {
  return lane * 32 + 16 * (sc ^ ((lane >> 2) & 1));
}
template <int NT>
__device__ __forceinline__ void sub_mma(const uint4 q, uint32_t sw, uint64_t desc0, int sc,
                                        float (&acc)[4 * NT]) {
  uint32_t a[4][4];
  deq4(q, sub_scales(sw, sc), a);
  wg_fence();
  fence_acc(acc);
#pragma unroll
  for (int s = 0; s < 4; s++) WG<NT>::mma(acc, a[s][0], a[s][1], a[s][2], a[s][3], desc0 + (uint64_t)((4 * sc + s) * 16));
  wg_commit();
  fence_acc(acc);
}
#define MOEL_MAXW 96
__host__ __device__ __forceinline__ int round_w(int n) {
  return n <= 64 ? ((n + 7) & ~7) : n <= 80 ? 80 : 96;
}
__host__ __device__ __forceinline__ int tile_cfg(int sz) {
  return sz <= MOEL_MAXW ? (1 | round_w(sz) << 8) : sz <= 2 * MOEL_MAXW ? (2 | round_w((sz + 1) / 2) << 8)
                                                                          : (4 | round_w((sz + 3) / 4) << 8);
}
__host__ __device__ __forceinline__ int cfg_G(int c) { return c & 0xFF; }
__host__ __device__ __forceinline__ int cfg_W(int c) { return c >> 8; }
__host__ __device__ __forceinline__ int cfg_np(int c) { return cfg_G(c) * cfg_W(c); }
__host__ __device__ __forceinline__ int tile_cost(int c) {
  const int w = cfg_W(c) / 2, mma = 32 * (w > 13 ? w : 13) + 288;
  return cfg_G(c) * (mma > 850 ? mma : 850);
}
__device__ __forceinline__ size_t bt_off(int brow, int Np, int n, int k) {
  const int ks = k >> 7, kk = k & 127;
  const int sc = kk >> 6, t = (kk >> 4) & 3, sl = (kk >> 2) & 3, m = kk & 3;
  const int S = 4 * sc + sl, c = m >> 1, i = 2 * t + (m & 1);
  return ((size_t)brow * NKS + (size_t)ks * Np) * 256 + (n >> 3) * 2048 + S * 256 + c * 128 + (n & 7) * 16 + i * 2;
}
__device__ __forceinline__ void bt_store8(uint8_t* bt, int brow, int Np, int n, int k0, uint4 v) {
  *(uint32_t*)(bt + bt_off(brow, Np, n, k0 + 0)) = v.x;
  *(uint32_t*)(bt + bt_off(brow, Np, n, k0 + 2)) = v.y;
  *(uint32_t*)(bt + bt_off(brow, Np, n, k0 + 4)) = v.z;
  *(uint32_t*)(bt + bt_off(brow, Np, n, k0 + 6)) = v.w;
}
struct Meta {
  int ntiles, pad0;
  int ctr[2];
  int t_e[MAXT], t_r0[MAXT], t_n[MAXT], t_cfg[MAXT], t_brow[MAXT];
  int ord[MAXT];
  int up1[MAXT + 1], up2[MAXT + 1];
  int done1[MAXT];
  int ctr2[MAXT];
  int ctr1;
  int bt1_ready;
};
constexpr int META_BYTES = 8192;
static_assert(sizeof(Meta) <= META_BYTES, "meta");
__global__ void __launch_bounds__(1024) prep_kernel(const int* __restrict__ ids, int T, int local_start,
                                                    const int* __restrict__ d_local_start, int E,
                                                    Meta* __restrict__ meta, int* __restrict__ slot_pair,
                                                    const __nv_bfloat16* __restrict__ x, uint8_t* __restrict__ bt1) {
  __shared__ int cnt[MAXE], off[MAXE + 1], base[MAXE], tp[MAXE + 1], tsz[MAXE], ecfg[MAXE], ebrow[MAXE];
  __shared__ int wc[32][MAXE];
  __shared__ int lst_t[256], lst_o[256];
  __shared__ int s_rank[MAXT], s_tcfg[MAXT], s_w[4][2];
  __shared__ int nl;
  pdl_wait();
  pdl_trigger();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (d_local_start) local_start = *d_local_start;
  if (tid < MAXE) { cnt[tid] = 0; base[tid] = 0; }
  if (tid == 0) nl = 0;
  __syncthreads();
  const int n = T * TOPK;
  for (int i = tid; i < n; i += blockDim.x) {
    const int l = ids[i] - local_start;
    if (l >= 0 && l < E) atomicAdd(&cnt[l], 1);
  }
  __syncthreads();
  if (warp == 0) {
    const int ne = cnt[lane], nt = (ne + 255) >> 8, sz = nt ? (ne + nt - 1) / nt : 0;
    const int c = sz ? tile_cfg(sz) : 0, rows = nt * cfg_np(c);
    int a = ne, b = nt, r = rows;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int a2 = __shfl_up_sync(0xffffffffu, a, o), b2 = __shfl_up_sync(0xffffffffu, b, o), r2 = __shfl_up_sync(0xffffffffu, r, o);
      if (lane >= o) { a += a2; b += b2; r += r2; }
    }
    off[lane] = a - ne; tp[lane] = b - nt; tsz[lane] = sz; ecfg[lane] = c; ebrow[lane] = r - rows;
    if (lane == 31) { off[MAXE] = a; tp[MAXE] = b; }
  }
  __syncthreads();
  const int ntl = tp[MAXE];
  if (blockIdx.x == 0) {
    for (int ti = tid; ti < ntl; ti += blockDim.x) {
      int e = 0;
      while (tp[e + 1] <= ti) e++;
      const int tc = ti - tp[e], c = ecfg[e], cost = tile_cost(c);
      meta->t_e[ti] = e; meta->t_r0[ti] = off[e] + tc * tsz[e]; meta->t_n[ti] = min(tsz[e], cnt[e] - tc * tsz[e]);
      meta->t_cfg[ti] = c; meta->t_brow[ti] = ebrow[e] + tc * cfg_np(c);
      s_tcfg[ti] = c;
      int rank = 0;
      for (int e2 = 0; e2 < MAXE; e2++) {
        const int n2 = tp[e2 + 1] - tp[e2];
        if (!n2) continue;
        const int c2 = tile_cost(ecfg[e2]);
        if (c2 > cost) rank += n2;
        else if (c2 == cost) rank += max(0, min(ti, tp[e2 + 1]) - tp[e2]);
      }
      s_rank[rank] = ti;
    }
    __syncthreads();
    int g1 = 0;
    if (tid < MAXT) {
      const int k = tid;
      const int G = k < ntl ? cfg_G(s_tcfg[s_rank[k]]) : 0;
      int v = G;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) { const int v2 = __shfl_up_sync(0xffffffffu, v, o); if (lane >= o) v += v2; }
      if (lane == 31) s_w[warp][0] = v;
      g1 = v - G;
    }
    __syncthreads();
    if (tid < MAXT) {
      const int k = tid;
      int pre = 0;
      for (int w = 0; w < warp; w++) pre += s_w[w][0];
      const int ex = pre + g1;
      if (k < ntl) { meta->ord[k] = s_rank[k]; meta->up1[k] = 32 * ex; meta->up2[k] = 16 * ex; }
      if (k == ntl) { meta->up1[k] = 32 * ex; meta->up2[k] = 16 * ex; meta->ntiles = ntl; meta->ctr[0] = 0; meta->ctr[1] = 0; }
    }
    if (ntl == MAXT && tid == 0) {
      int tot = 0;
      for (int w = 0; w < 4; w++) tot += s_w[w][0];
      meta->up1[MAXT] = 32 * tot; meta->up2[MAXT] = 16 * tot; meta->ntiles = ntl; meta->ctr[0] = 0; meta->ctr[1] = 0;
    }
  }
  const unsigned lt = (1u << lane) - 1;
  for (int c0 = 0; c0 < n; c0 += 1024) {
    const int i = c0 + tid;
    int l = -1;
    if (i < n) { l = ids[i] - local_start; if (l < 0 || l >= E) l = -1; }
    const unsigned m = __match_any_sync(0xffffffffu, l);
    if (tid < 32 * MAXE) ((int*)wc)[tid] = 0;
    __syncthreads();
    if (l >= 0 && (m & lt) == 0) wc[warp][l] = __popc(m);
    __syncthreads();
    if (tid < MAXE) {
      int sacc = base[tid];
      for (int w = 0; w < 32; w++) { const int v = wc[w][tid]; wc[w][tid] = sacc; sacc += v; }
      base[tid] = sacc;
    }
    __syncthreads();
    if (i < n) {
      int p = -1;
      if (l >= 0) {
        p = off[l] + wc[warp][l] + __popc(m & lt);
        if (gridDim.x == 1 || 1 + p % (gridDim.x - 1) == blockIdx.x) {
          const int k = atomicAdd(&nl, 1);
          if (k < 256) {
            const int q = p - off[l], tc = q / tsz[l], r = q - tc * tsz[l], Np = cfg_np(ecfg[l]);
            lst_t[k] = i / TOPK;
            lst_o[k] = (ebrow[l] + tc * Np) * (NKS * 256) + (r >> 3) * 2048 + (r & 7) * 16;
            lst_t[k] |= Np << 16;
          }
        }
      }
      if (blockIdx.x == 0) slot_pair[i] = p;
    }
    __syncthreads();
  }
  const int cntl = min(nl, 256);
  for (int q = tid; q < cntl * 512; q += blockDim.x) {
    const int k = q >> 9, u = q & 511;
    const int tok = lst_t[k] & 0xFFFF, Np = lst_t[k] >> 16;
    const uint4 v = ((const uint4*)(x + (size_t)tok * H))[u];
    const int ks = u >> 4, kk = (u & 15) * 8, sc = kk >> 6, t = (kk >> 4) & 3, sl = (kk >> 2) & 3;
    uint8_t* d = bt1 + (size_t)lst_o[k] + (size_t)ks * Np * 256 + (4 * sc + sl) * 256 + 4 * t;
    *(uint32_t*)(d) = v.x;
    *(uint32_t*)(d + 128) = v.y;
    *(uint32_t*)(d + 256) = v.z;
    *(uint32_t*)(d + 384) = v.w;
  }
}
struct Desc { int woff, boff, info, pad; };
struct Tabs { int e[MAXT], r0[MAXT], n[MAXT], cfg[MAXT], brow[MAXT], ord[MAXT], up[MAXT + 1], pos[MAXT]; };
__device__ __forceinline__
void epi_tile(int phase, int ti, int u, int G, int tg, int ws, int j, int W, const Tabs& tb,
                                      const float* __restrict__ gs, uint8_t* __restrict__ bt2, float* __restrict__ y,
                                      int lane, bool piece, float v0, float v1, float v2, float v3) {
  if (8 * j >= W) return;
  const int g = lane >> 2, t = lane & 3, Np = G * W;
  const int e = tb.e[ti], ntok = tb.n[ti];
  const float scl = gs[e] * 256.f;
  const int rb = u / G, part = u % G;
  const int wglob = (16 / G) * part + ws;
  const float v[4] = {v0, v1, v2, v3};
  if (phase == 1 && !piece) {
    const int f = 128 * rb + 8 * wglob + g, brow = tb.brow[ti];
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int nn = tg * W + 8 * j + 2 * t + h;
      if (nn < ntok) {
        const float gv = v[h] * scl, uv = v[2 + h] * scl;
        *(__nv_bfloat16*)(bt2 + bt_off(brow, Np, nn, f)) = __float2bfloat16_rn(__fdividef(gv, 1.f + __expf(-gv)) * uv);
      }
    }
  } else {
    const int row = 256 * rb + 16 * wglob + g, pbase = tb.r0[ti], ld = phase == 1 ? 2 * I : H;
#pragma unroll
    for (int h = 0; h < 4; h++) {
      const int nn = tg * W + 8 * j + 2 * t + (h & 1);
      if (nn < ntok) red_add(y + (size_t)(pbase + nn) * ld + row + 8 * (h >> 1), v[h] * scl);
    }
  }
}
template <int NT>
__device__ __forceinline__ void epilogue(const float* acc, int phase, int ti, int u, int G, int tg, int ws, const Tabs& tb,
                                         const float* __restrict__ gs, uint8_t* __restrict__ bt2,
                                         float* __restrict__ y, int lane, bool piece, int W = 8 * NT) {
  const int g = lane >> 2, t = lane & 3, Np = G * W;
  const int e = tb.e[ti], ntok = tb.n[ti];
  const float scl = gs[e] * 256.f;
  const int rb = u / G, part = u % G;
  const int wglob = (16 / G) * part + ws;
  if (phase == 1 && !piece) {
    const int f = 128 * rb + 8 * wglob + g, brow = tb.brow[ti];
#pragma unroll
    for (int j = 0; j < NT; j++) {
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int nn = tg * W + 8 * j + 2 * t + h;
        if (8 * j < W && nn < ntok) {
          const float gv = acc[4 * j + h] * scl, uv = acc[4 * j + 2 + h] * scl;
          *(__nv_bfloat16*)(bt2 + bt_off(brow, Np, nn, f)) = __float2bfloat16_rn(__fdividef(gv, 1.f + __expf(-gv)) * uv);
        }
      }
    }
  } else {
    const int row = 256 * rb + 16 * wglob + g, pbase = tb.r0[ti], ld = phase == 1 ? 2 * I : H;
#pragma unroll
    for (int j = 0; j < NT; j++) {
#pragma unroll
      for (int h = 0; h < 4; h++) {
        const int nn = tg * W + 8 * j + 2 * t + (h & 1);
        if (8 * j < W && nn < ntok) red_add(y + (size_t)(pbase + nn) * ld + row + 8 * (h >> 1), acc[4 * j + h] * scl);
      }
    }
  }
}
template <int NT>
#define MOEL_ACC2 0
__device__ __forceinline__ void mma_subchunk(const uint4 q, uint32_t sw, int sc, uint32_t ba, float* acc, float* acc2) {
  uint32_t a[4][4];
  deq4(q, sub_scales(sw, sc), a);
#pragma unroll
  for (int j = 0; j < NT; j++) {
    uint32_t b0[4], b1[4];
    ldsm_x4(ba + j * 2048, b0);
    ldsm_x4(ba + j * 2048 + 512, b1);
    mma_bf16(acc + 4 * j, a[0][0], a[0][1], a[0][2], a[0][3], b0[0], b0[1]);
    mma_bf16(acc2 + 4 * j, a[1][0], a[1][1], a[1][2], a[1][3], b0[2], b0[3]);
    mma_bf16(acc + 4 * j, a[2][0], a[2][1], a[2][2], a[2][3], b1[0], b1[1]);
    mma_bf16(acc2 + 4 * j, a[3][0], a[3][1], a[3][2], a[3][3], b1[2], b1[3]);
  }
}
template <int NT>
__device__ __forceinline__ void consume_mma(int phase, const uint8_t* __restrict__ smem, uint64_t* full, uint64_t* empty,
                                            const Desc* desc, int& it, int ti, int u, int nks, bool piece,
                                            const Tabs& tb, const float* __restrict__ gs, uint8_t* __restrict__ bt2,
                                            float* __restrict__ y, int warp, int lane) {
  float acc[4 * NT], acc2[MOEL_ACC2 ? 4 * NT : 1];
#pragma unroll
  for (int i = 0; i < 4 * NT; i++) acc[i] = 0.f;
#pragma unroll
  for (int i = 0; i < (MOEL_ACC2 ? 4 * NT : 1); i++) acc2[i] = 0.f;
  float* const accb = MOEL_ACC2 ? acc2 : acc;
  const int lo = warp * 1024 + lane * 32, so = 16384 + warp * 128 + lane * 4;
  const int lo0 = warp * 1024 + code_off(lane, 0), lo1 = warp * 1024 + code_off(lane, 1);
  const uint32_t lb = smem_u32(smem) + (lane & 7) * 16 + ((lane >> 3) & 1) * 128 + (lane >> 4) * 256;
  it = __shfl_sync(0xffffffffu, it, 0);
  int s = it % NSLOT;
  uint32_t ph = (it / NSLOT) & 1;
  Desc dc = desc[s];
  uint4 q0 = *(const uint4*)(smem + dc.woff + lo0), q1 = *(const uint4*)(smem + dc.woff + lo1);
  uint32_t sb = *(const uint32_t*)(smem + dc.woff + so);
  int bo = dc.boff;
  for (int k = 0; k < nks; k++) {
    int sn = s + 1;
    uint32_t phn = ph;
    if (sn == NSLOT) { sn = 0; phn ^= 1; }
    if (MOEL_MODE != 1) mma_subchunk<NT>(q0, sb, 0, lb + bo, acc, accb);
    else acc[0] += __uint_as_float(q0.x ^ sb);
    uint4 n0 = q0, n1 = q1;
    uint32_t nsb = sb;
    int nbo = bo;
    if (k + 1 < nks) {
      mbar_wait(&full[sn], phn);
      const Desc dn = desc[sn];
      n0 = *(const uint4*)(smem + dn.woff + lo0); n1 = *(const uint4*)(smem + dn.woff + lo1);
      nsb = *(const uint32_t*)(smem + dn.woff + so);
      nbo = dn.boff;
    }
    if (MOEL_MODE != 1) mma_subchunk<NT>(q1, sb, 1, lb + bo + 1024, acc, accb);
    mbar_arrive(&empty[s]);
    q0 = n0; q1 = n1; sb = nsb; bo = nbo;
    s = sn; ph = phn;
  }
  it += nks;
  if (MOEL_ACC2) {
#pragma unroll
    for (int i = 0; i < 4 * NT; i++) acc[i] += acc2[i];
  }
  epilogue<NT>(acc, phase, ti, u, 1, 0, warp, tb, gs, bt2, y, lane, piece);
}
constexpr int MAXACC = 48;
template <int NT>
__device__ __forceinline__
void consume_item(int phase, const uint8_t* __restrict__ smem, uint64_t* full, uint64_t* empty,
                                             const Desc* desc, int& it, int ti, int u, int nks, bool piece,
                                             const Tabs& tb,
                                             const float* __restrict__ gs, uint8_t* __restrict__ bt2,
                                             float* __restrict__ y, int warp, int lane, float (&accbuf)[MAXACC]) {
  constexpr int W = 8 * NT;
  constexpr int WD = 0;
  constexpr bool PF = false;
  float acc[4 * NT];
  const int g = lane >> 2, t = lane & 3;
  const int G = cfg_G(tb.cfg[ti]), Np = G * W;
  const int wg = warp >> 2, rg = wg / G, tg = wg % G, ws = 4 * rg + (warp & 3);
  const int lo = ws * 1024 + lane * 32, so = (16 / G) * 1024 + ws * 128 + lane * 4;
  const int lo0 = ws * 1024 + code_off(lane, 0), lo1 = ws * 1024 + code_off(lane, 1);
  const uint32_t sbase = smem_u32(smem) + tg * W * 256;
#pragma unroll
  for (int i = 0; i < 4 * NT; i++) acc[i] = 0.f;
  it = __shfl_sync(0xffffffffu, it, 0);
  if (MOEL_MODE == 1) {
    int s1 = it % NSLOT; uint32_t ph1 = (it / NSLOT) & 1;
    for (int k = 0; k < nks; k++) {
      if (k) mbar_wait(&full[s1], ph1);
      acc[0] += __uint_as_float(*(const uint32_t*)(smem + desc[s1].woff + lo));
            mbar_arrive(&empty[s1]);
      if (++s1 == NSLOT) { s1 = 0; ph1 ^= 1; }
    }
    it += nks;
    epilogue<NT>(acc, phase, ti, u, G, tg, ws, tb, gs, bt2, y, lane, piece);
    return;
  }
  int s = it % NSLOT, prev = s;
  uint32_t ph = (it / NSLOT) & 1;
  Desc dc = desc[s];
  uint4 q0 = *(const uint4*)(smem + dc.woff + lo0), q1 = *(const uint4*)(smem + dc.woff + lo1);
  uint32_t sb = *(const uint32_t*)(smem + dc.woff + so);
  int bb = dc.boff;
  for (int k = 0; k < nks; k++) {
    const uint64_t d0 = b_desc(__shfl_sync(0xffffffffu, sbase + bb, 0));
    int sn = s + 1;
    uint32_t phn = ph;
    if (sn == NSLOT) { sn = 0; phn ^= 1; }
    uint4 n0 = q0, n1 = q1;
    uint32_t nsb = sb;
    int nbb = bb;
    sub_mma<NT>(q0, sb, d0, 0, acc);
    if (PF && k + 1 < nks) {
      mbar_wait(&full[sn], phn);
      const Desc dn = desc[sn];
      n0 = *(const uint4*)(smem + dn.woff + lo0); n1 = *(const uint4*)(smem + dn.woff + lo1);
      nsb = *(const uint32_t*)(smem + dn.woff + so);
      nbb = dn.boff;
    }
    wg_wait<WD>();
    if (k) mbar_arrive(&empty[prev]);
    sub_mma<NT>(q1, sb, d0, 1, acc);
    wg_wait<WD>();
    if (PF) { q0 = n0; q1 = n1; sb = nsb; bb = nbb; }
    prev = s; s = sn; ph = phn;
    if (!PF && k + 1 < nks) {
      mbar_wait(&full[s], ph);
      const Desc dn = desc[s];
      q0 = *(const uint4*)(smem + dn.woff + lo0); q1 = *(const uint4*)(smem + dn.woff + lo1);
      sb = *(const uint32_t*)(smem + dn.woff + so);
      bb = dn.boff;
    }
  }
  it += nks;
  wg_wait<0>();
  fence_acc(acc);
    mbar_arrive(&empty[prev]);
  epilogue<NT>(acc, phase, ti, u, G, tg, ws, tb, gs, bt2, y, lane, piece);
}
template <int NA>
__device__ __forceinline__ void sub_mma_multi(const uint4 q, uint32_t sw, uint64_t desc0, int sc, float (&acc)[12 * NA]) {
  uint32_t a[4][4];
  deq4(q, sub_scales(sw, sc), a);
  wg_fence();
  fence_acc(acc);
#pragma unroll
  for (int s = 0; s < 4; s++) {
    const uint64_t d = desc0 + (uint64_t)((4 * sc + s) * 16);
#pragma unroll
    for (int j = 0; j < NA; j++)
      WG<3>::mma(*reinterpret_cast<float (*)[12]>(&acc[12 * j]), a[s][0], a[s][1], a[s][2], a[s][3], d + 384 * j);
  }
  wg_commit();
  fence_acc(acc);
}
template <int NA>
__device__ __forceinline__ void consume_wg(int phase, const uint8_t* __restrict__ smem, uint64_t* full, uint64_t* empty,
                                           const Desc* desc, int& it, int ti, int u, int nks, bool piece, const Tabs& tb,
                                           const float* __restrict__ gs, uint8_t* __restrict__ bt2,
                                           float* __restrict__ y, int warp, int lane) {
  float acc[12 * NA];
  const int G = cfg_G(tb.cfg[ti]), W = 24 * NA;
  const int wg = warp >> 2, rg = wg / G, tg = wg % G, ws = 4 * rg + (warp & 3);
  const int lo = ws * 1024 + lane * 32, so = (16 / G) * 1024 + ws * 128 + lane * 4;
  const int lo0 = ws * 1024 + code_off(lane, 0), lo1 = ws * 1024 + code_off(lane, 1);
  const uint32_t sbase = smem_u32(smem) + tg * W * 256;
#pragma unroll
  for (int i = 0; i < 12 * NA; i++) acc[i] = 0.f;
  it = __shfl_sync(0xffffffffu, it, 0);
  int s = it % NSLOT, prev = s;
  uint32_t ph = (it / NSLOT) & 1;
  for (int k = 0; k < nks; k++) {
    if (k) mbar_wait(&full[s], ph);
    const Desc dc = desc[s];
    const uint4 q0 = *(const uint4*)(smem + dc.woff + lo0), q1 = *(const uint4*)(smem + dc.woff + lo1);
    const uint32_t sb = *(const uint32_t*)(smem + dc.woff + so);
    const uint64_t d0 = b_desc(__shfl_sync(0xffffffffu, sbase + dc.boff, 0));
    if (MOEL_MODE != 1) {
      sub_mma_multi<NA>(q0, sb, d0, 0, acc);
      wg_wait<0>();
      if (k) mbar_arrive(&empty[prev]);
      sub_mma_multi<NA>(q1, sb, d0, 1, acc);
      wg_wait<0>();
    } else {
      acc[0] += __uint_as_float(q0.x ^ sb);
      if (k) mbar_arrive(&empty[prev]);
    }
    prev = s;
    if (++s == NSLOT) { s = 0; ph ^= 1; }
  }
  it += nks;
  wg_wait<0>();
  fence_acc(acc);
    mbar_arrive(&empty[prev]);
  epilogue<3 * NA>(acc, phase, ti, u, G, tg, ws, tb, gs, bt2, y, lane, piece, W);
}
__device__ __forceinline__ void consume_any(int W, int phase, const uint8_t* __restrict__ smem, uint64_t* full,
                                            uint64_t* empty, const Desc* desc, int& it, int ti, int u, int nks,
                                            bool piece, const Tabs& tb, const float* __restrict__ gs,
                                            uint8_t* __restrict__ bt2, float* __restrict__ y, int warp, int lane,
                                            float (&accbuf)[MAXACC]) {
#define MOEL_ARGS phase, smem, full, empty, desc, it, ti, u, nks, piece, tb, gs, bt2, y, warp, lane
  switch (W) {
#define MOEL_CASE(NT) case 8 * NT: consume_item<NT>(MOEL_ARGS, accbuf); break;
    case 8: consume_mma<1>(MOEL_ARGS); break;
    case 16: consume_mma<2>(MOEL_ARGS); break;
    MOEL_CASE(3) MOEL_CASE(4) MOEL_CASE(5) MOEL_CASE(6) MOEL_CASE(7)
    MOEL_CASE(8) MOEL_CASE(10)
    default: consume_item<12>(MOEL_ARGS, accbuf); break;
#undef MOEL_CASE
  }
#undef MOEL_ARGS
}
__device__ __forceinline__ void swiglu_fixup(int ti, int u, const Tabs& tb, float* __restrict__ hs,
                                             uint8_t* __restrict__ bt2, int lane) {
  const int c = tb.cfg[ti], G = cfg_G(c), Np = cfg_np(c), ntok = tb.n[ti], brow = tb.brow[ti], r0 = tb.r0[ti];
  const int rb = u / G, part = u % G, nfeat = 128 / G;
  for (int idx = lane; idx < nfeat * ntok; idx += 32) {
    const int fl = idx % nfeat, n = idx / nfeat;
    const int wglob = (16 / G) * part + (fl >> 3), g = fl & 7;
    float* hp = hs + (size_t)(r0 + n) * (2 * I) + 256 * rb + 16 * wglob + g;
    const float gv = __ldcg(hp), uv = __ldcg(hp + 8);
    hp[0] = 0.f; hp[8] = 0.f;
    *(__nv_bfloat16*)(bt2 + bt_off(brow, Np, n, 128 * rb + 8 * wglob + g)) = __float2bfloat16_rn(__fdividef(gv, 1.f + __expf(-gv)) * uv);
  }
}
struct IssueEnt {
  const uint8_t* wsrc; const uint8_t* ssrc; const uint8_t* bsrc;
  uint32_t dst; int cb, sbb, bbytes, flags;
};
constexpr int NISS = 2;
__device__ __forceinline__ void issuer_loop(int which, const IssueEnt* iq, uint64_t* post, uint64_t* full, bool need_pdl) {
  bool waited = !need_pdl;
  constexpr int NP = NSLOT / NISS;
  int npend = 0;
  uint32_t pdst[NP]; const uint8_t* psrc[NP]; int pbytes[NP], pslot[NP];
  auto flush = [&]() {
    pdl_wait();
    for (int j = 0; j < npend; j++) bulk_g2s(pdst[j], psrc[j], pbytes[j], &full[pslot[j]]);
    npend = 0;
    waited = true;
  };
  for (int st = which;; st += NISS) {
    const int s = st % NSLOT;
    const uint32_t par = (st / NSLOT) & 1;
    if (!waited && npend > 0 && !mbar_test(&post[s], par)) flush();
    mbar_wait(&post[s], par);
    const IssueEnt e = iq[s];
    if (e.flags & 2) break;
    bulk_g2s(e.dst, e.wsrc, e.cb, &full[s]);
    if (e.sbb) bulk_g2s(e.dst + e.cb, e.ssrc, e.sbb, &full[s]);
    const uint32_t bdst = e.dst + e.cb + e.sbb;
    if (e.flags & 1) asm volatile("fence.proxy.async.global;" ::: "memory");
    if (waited) {
      bulk_g2s(bdst, e.bsrc, e.bbytes, &full[s]);
    } else {
      pdst[npend] = bdst; psrc[npend] = e.bsrc; pbytes[npend] = e.bbytes; pslot[npend] = s;
      if (++npend == NP) flush();
    }
  }
  if (!waited && npend) flush();
}
__device__ __forceinline__ void post_stage(IssueEnt* iq, uint64_t* post, int s, uint32_t dst, const uint8_t* img, int G,
                                           int part, const uint8_t* bsrc, int bbytes, int flags) {
  IssueEnt e;
  if (G == 1) { e.wsrc = img; e.ssrc = nullptr; e.cb = WIMG; e.sbb = 0; }
  else {
    const int cb = moe_layout::IMG_CODES / G;
    e.wsrc = img + part * cb; e.ssrc = img + moe_layout::IMG_CODES + part * (cb / 8); e.cb = cb; e.sbb = cb / 8;
  }
  e.bsrc = bsrc; e.dst = dst; e.bbytes = bbytes; e.flags = flags;
  iq[s] = e;
  mbar_arrive(&post[s]);
}
__device__ __forceinline__ void post_stop(IssueEnt* iq, uint64_t* post, int s) {
  iq[s].flags = 2;
  mbar_arrive(&post[s]);
}
#define MOEL_PAIR 1
__device__ __forceinline__ void issuerq_loop(const IssueEnt* iq, uint64_t* post, uint64_t* full, const int* ready = nullptr,
                                             int need = 0) {
  bool rdy = ready == nullptr;
  int nb = 0;
  auto poll = [&](int n) {
    if (ld_acquire(ready) < need) return;
    rdy = true;
    asm volatile("fence.proxy.async.global;" ::: "memory");
    for (; nb < n; nb++) {
      const IssueEnt& d = iq[nb % 8];
      bulk_g2s(d.dst + d.cb + d.sbb, d.bsrc, d.bbytes, &full[d.flags >> 8]);
    }
  };
  for (int n = 0;; n++) {
    const int q = n % 8;
    if (rdy) mbar_wait(&post[q], (n / 8) & 1);
    else
      while (!mbar_test(&post[q], (n / 8) & 1))
        if (!rdy && nb < n) poll(n);
    const IssueEnt e = iq[q];
    if (e.flags & 2) {
      while (!rdy && nb < n) poll(n);
      break;
    }
    uint64_t* bar = &full[e.flags >> 8];
    bulk_g2s(e.dst, e.wsrc, e.cb, bar);
    if (e.sbb) bulk_g2s(e.dst + e.cb, e.ssrc, e.sbb, bar);
    if (!rdy) poll(n);
    if (rdy) {
      if (e.flags & 1) asm volatile("fence.proxy.async.global;" ::: "memory");
      bulk_g2s(e.dst + e.cb + e.sbb, e.bsrc, e.bbytes, bar);
      nb = n + 1;
    }
  }
}
template <int PHASE>
__global__ void __launch_bounds__(NTHR, 1) gemm_kernel(Meta* __restrict__ meta, const uint8_t* __restrict__ bt,
                                                       const uint8_t* __restrict__ wpk, const float* __restrict__ gs,
                                                       uint8_t* __restrict__ bt2, float* __restrict__ y,
                                                       float* __restrict__ hs, int* __restrict__ ucnt) {
  constexpr int RB = PHASE == 1 ? 2 * I / 256 : H / 256;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = (uint64_t*)(smem + ARENA);
  uint64_t* empty = full + NSLOT;
  Desc* desc = (Desc*)(empty + NSLOT);
  int* pst = (int*)(desc + NSLOT);
  uint64_t* epi = (uint64_t*)(pst + NSLOT);
  uint64_t* pubfree = epi + NPQ;
  int4* pq = (int4*)(pubfree + NPQ);
  volatile int* s_np = (volatile int*)(pq + 16);
  uint64_t* post = (uint64_t*)(pq + 17);
  IssueEnt* iq = (IssueEnt*)(post + NSLOT);
  __shared__ Tabs tb;
  __shared__ int s_nt;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) {
    for (int s = 0; s < NSLOT; s++) { mbar_init(&full[s], 1); mbar_init(&empty[s], NCW * 32); }
    for (int q = 0; q < NPQ; q++) { mbar_init(&epi[q], NCW); mbar_init(&pubfree[q], 1); }
    for (int q = 0; q < NSLOT; q++) mbar_init(&post[q], 1);
    *s_np = -1;
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (PHASE == 1) { pdl_wait(); pdl_trigger(); } else { pdl_trigger(); }
  if (threadIdx.x == 0) s_nt = meta->ntiles;
  __syncthreads();
  const int ntl = s_nt;
  for (int i = threadIdx.x; i < ntl; i += blockDim.x) {
    tb.e[i] = meta->t_e[i]; tb.r0[i] = meta->t_r0[i]; tb.n[i] = meta->t_n[i]; tb.cfg[i] = meta->t_cfg[i];
    tb.brow[i] = meta->t_brow[i]; tb.ord[i] = meta->ord[i];
  }
  for (int i = threadIdx.x; i <= ntl; i += blockDim.x) tb.up[i] = PHASE == 1 ? meta->up1[i] : meta->up2[i];
  __syncthreads();
  constexpr int TAILP = (PHASE == 1 && !MOEL_TAIL1) ? 0 : TAILU;
  const int U = tb.up[ntl], tailu = U < TAILP ? U : TAILP, Uw = U - tailu;
  const int nitems = Uw + tailu * PIECES;
  if (nitems == 0) return;
  if (warp >= NCW) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;" ::: "memory");
    if (PHASE == 1 && MOEL_TAIL1 && warp == NCW + 1) {
      for (int k = 0;; k++) {
        const int q = k % NPQ;
        const uint32_t par = (k / NPQ) & 1;
        bool ready = false;
        while (true) {
          if (mbar_test(&epi[q], par)) { ready = true; break; }
          const int np = *s_np;
          if (np >= 0 && k >= np) break;
          __nanosleep(256);
        }
        if (!ready) break;
        const int4 ent = pq[k % 16];
        int last = 0;
        if (lane == 0) {
          __threadfence();
          last = atomicAdd(&ucnt[ent.z], 1) == PIECES - 1;
          if (last) __threadfence();
        }
        last = __shfl_sync(0xffffffffu, last, 0);
        if (last) {
          swiglu_fixup(ent.x, ent.y, tb, hs, bt2, lane);
          if (lane == 0) ucnt[ent.z] = 0;
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(&pubfree[q]);
      }
    }
    if (MOEL_MODE != 2 && warp >= NCW + 2 && lane == 0) issuer_loop(warp - NCW - 2, iq, post, full, PHASE == 2);
    if (warp == NCW && lane == 0) {
      int npc = 0;
      int* ctr = &meta->ctr[PHASE - 1];
      int item = atomicAdd(ctr, 1);
      int it = 0, rel = 0, head = 0, tail = 0;
      const uint32_t abase = smem_u32(smem);
      auto release_one = [&]() {
        mbar_wait(&empty[rel % NSLOT], (rel / NSLOT) & 1);
        rel++;
        tail = rel < it ? pst[rel % NSLOT] : head;
      };
      auto alloc = [&](int sz) -> int {
        while (true) {
          const int inflight = it - rel;
          if (inflight < NSLOT) {
            if (inflight == 0) return 0;
            if (head > tail) {
              if (head + sz <= ARENA) return head;
              if (sz <= tail) return 0;
            } else if (head < tail) {
              if (head + sz <= tail) return head;
            }
          }
          release_one();
        }
      };
      while (true) {
        const int next = item < nitems ? atomicAdd(ctr, 1) : nitems;
        if (item >= nitems) {
          *s_np = npc;
          while (it + NISS - 1 - rel >= NSLOT) release_one();
          const int s = it % NSLOT;
          desc[s] = Desc{0, 0, -1, 0};
          mbar_arrive(&full[s]);
          if (MOEL_MODE != 2)
            for (int j = 0; j < NISS; j++) post_stop(iq, post, (it + j) % NSLOT);
          break;
        }
        int uidx, ks0, nk, pc;
        if (item < Uw) { uidx = item; ks0 = 0; nk = NKS; pc = 0; }
        else { const int j = item - Uw; uidx = Uw + j / PIECES; ks0 = (j % PIECES) * (NKS / PIECES); nk = NKS / PIECES; pc = 1; }
        int k = 0;
        while (tb.up[k + 1] <= uidx) k++;
        const int ti = tb.ord[k], u = uidx - tb.up[k];
        if (PHASE == 1 && pc) { pq[npc % 16] = make_int4(ti, u, uidx - Uw, 0); npc++; }
        const int e = tb.e[ti], c = tb.cfg[ti], G = cfg_G(c), Np = cfg_np(c);
        const int rb = u / G, part = u % G;
        const int wbytes = WIMG / G, bbytes = Np * 256, sz = wbytes + bbytes;
        const uint8_t* wsrc = wpk + ((size_t)e * RB + rb) * NKS * WIMG;
        const uint8_t* bsrc = bt + (size_t)tb.brow[ti] * NKS * 256;
        for (int ks = ks0; ks < ks0 + nk; ks++, it++) {
          const int off = alloc(sz), s = it % NSLOT;
          pst[s] = off;
          head = off + sz;
          desc[s] = Desc{off, off + wbytes, ti | u << 8 | nk << 16 | pc << 23, 0};
          if (MOEL_MODE == 2) { mbar_arrive(&full[s]); continue; }
          mbar_expect_tx(&full[s], sz);
          post_stage(iq, post, s, abase + off, wsrc + (size_t)ks * WIMG, G, part, bsrc + (size_t)ks * Np * 256, bbytes, 0);
        }
        item = next;
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;" ::: "memory");
  int it = 0, pk = 0;
  float accbuf[MAXACC];
  while (true) {
    const int s = it % NSLOT;
    mbar_wait(&full[s], (it / NSLOT) & 1);
    const Desc d = desc[s];
    if (d.info < 0) {
      break;
    }
    const int ti = d.info & 0xFF, u = (d.info >> 8) & 0xFF, nks = (d.info >> 16) & 0x3F;
    const bool piece = (d.info >> 23) & 1;
    consume_any(cfg_W(tb.cfg[ti]), PHASE, smem, full, empty, desc, it, ti, u, nks, piece, tb, gs, bt2, PHASE == 1 ? hs : y,
                warp, lane, accbuf);
    if (PHASE == 1 && piece) {
      __syncwarp();
      if (lane == 0) {
        if (pk >= NPQ) mbar_wait(&pubfree[pk % NPQ], ((pk / NPQ) - 1) & 1);
        mbar_arrive(&epi[pk % NPQ]);
      }
      pk++;
    }
  }
}
#define MOEL_S2 4
constexpr int S2 = MOEL_S2;
#define MOEL_S2SMALL 4
#define MOEL_NLAST 2
#define MOEL_S2LAST 8
__device__ __forceinline__ int s2_of(int cfg) { return cfg_W(cfg) <= 16 ? MOEL_S2SMALL : S2; }
__device__ __forceinline__ int s2_at(const Tabs& tb, int ntl, int ti) {
  return tb.pos[ti] >= ntl - MOEL_NLAST ? MOEL_S2LAST : s2_of(tb.cfg[ti]);
}
struct ItemRec {
  const uint8_t* w;
  const uint8_t* sc;
  const uint8_t* b;
  int cb, sbb, bbytes, info, flags, wbytes;
};
constexpr int NIREC = 32;
__device__ __forceinline__ void issuer_lean(const uint2* iq, uint64_t* post, uint64_t* full, Desc* desc,
                                            const ItemRec* irec, uint32_t abase, const int* ready, int need) {
  bool rdy = ready == nullptr;
  int nb = 0;
  auto bcopy = [&](uint2 e) {
    const int off = e.x & 0x3FFFF, s = (e.x >> 18) & 15, nst = 1 + ((e.x >> 22) & 1), ks = e.y & 0xFF;
    const ItemRec& r = irec[e.y >> 8];
    if (r.flags & 1) asm volatile("fence.proxy.async.global;" ::: "memory");
    bulk_g2s(abase + off + nst * r.wbytes, r.b + (size_t)ks * r.bbytes, nst * r.bbytes, &full[s]);
  };
  auto poll = [&](int n) {
    if (ld_acquire(ready) < need) return;
    rdy = true;
    asm volatile("fence.proxy.async.global;" ::: "memory");
    for (; nb < n; nb++) bcopy(iq[nb % 8]);
  };
  for (int n = 0;; n++) {
    const int q = n % 8;
    if (rdy) mbar_wait(&post[q], (n / 8) & 1);
    else
      while (!mbar_test(&post[q], (n / 8) & 1))
        if (!rdy && nb < n) poll(n);
    const uint2 e = iq[q];
    if ((e.x >> 23) & 1) {
      while (!rdy && nb < n) poll(n);
      break;
    }
    const int off = e.x & 0x3FFFF, s = (e.x >> 18) & 15, nst = 1 + ((e.x >> 22) & 1), ks = e.y & 0xFF;
    const ItemRec& r = irec[e.y >> 8];
    const int s1 = (s + 1) % NSLOT;
    desc[s] = Desc{off, off + nst * r.wbytes, r.info, 0};
    if (nst == 2) desc[s1] = Desc{off + r.wbytes, off + 2 * r.wbytes + r.bbytes, r.info, 0};
    if (MOEL_MODE == 2) {
      mbar_arrive(&full[s]);
      if (nst == 2) mbar_arrive(&full[s1]);
      continue;
    }
    mbar_expect_tx(&full[s], nst * (r.wbytes + r.bbytes));
    if (nst == 2) mbar_arrive(&full[s1]);
    bulk_g2s(abase + off, r.w + (size_t)ks * WIMG, nst * r.cb, &full[s]);
    if (r.sbb) bulk_g2s(abase + off + r.cb, r.sc + (size_t)ks * WIMG, r.sbb, &full[s]);
    if (!rdy) poll(n);
    if (rdy) {
      bcopy(e);
      nb = n + 1;
    }
  }
}
__global__ void __launch_bounds__(NTHR, 1) fused_kernel(Meta* __restrict__ meta, uint8_t* __restrict__ bt1,
                                                        const uint8_t* __restrict__ w13p, const uint8_t* __restrict__ w2p,
                                                        const float* __restrict__ gs13, const float* __restrict__ gs2,
                                                        uint8_t* __restrict__ bt2, float* __restrict__ y,
                                                        const int* __restrict__ ids, int T, int local_start,
                                                        const int* __restrict__ d_local_start, int E,
                                                        const __nv_bfloat16* __restrict__ x, int* __restrict__ slot_pair) {
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = (uint64_t*)(smem + ARENA);
  uint64_t* empty = full + NSLOT;
  Desc* desc = (Desc*)(empty + NSLOT);
  int* pst = (int*)(desc + NSLOT);
  uint64_t* epi = (uint64_t*)(pst + NSLOT);
  uint64_t* pubfree = epi + NPQ;
  int* pq = (int*)(pubfree + NPQ);
  volatile int* s_np = (volatile int*)(pq + 16);
  uint64_t* post = (uint64_t*)(pq + 18);
  IssueEnt* iq = (IssueEnt*)(post + NSLOT);
  uint64_t* itq_full = (uint64_t*)(iq + NSLOT);
  uint64_t* itq_empty = itq_full + ITQ;
  int* itq = (int*)(itq_empty + ITQ);
  __shared__ Tabs tb;
  __shared__ int s_up2[MAXT + 1];
  __shared__ int s_nt;
  __shared__ ItemRec irec[NIREC];
  uint2* iq2 = (uint2*)iq;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) {
    for (int s = 0; s < NSLOT; s++) { mbar_init(&full[s], 1); mbar_init(&empty[s], NCW * 32); }
    for (int q = 0; q < NPQ; q++) { mbar_init(&epi[q], NCW); mbar_init(&pubfree[q], 1); }
    for (int q = 0; q < NSLOT; q++) mbar_init(&post[q], 1);
    for (int q = 0; q < ITQ; q++) { mbar_init(&itq_full[q], 1); mbar_init(&itq_empty[q], MOEL_NOPOST ? MOEL_NOPOST : 1); }
    *s_np = -1;
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  pdl_wait();
  pdl_trigger();
  int ntl = 0, nit1 = 0;
  auto load_tables = [&]() {
    if (threadIdx.x == 0) s_nt = meta->ntiles;
    __syncthreads();
    ntl = s_nt;
    for (int i = threadIdx.x; i < ntl; i += blockDim.x) {
      tb.e[i] = meta->t_e[i]; tb.r0[i] = meta->t_r0[i]; tb.n[i] = meta->t_n[i]; tb.cfg[i] = meta->t_cfg[i];
      tb.brow[i] = meta->t_brow[i]; tb.ord[i] = meta->ord[i];
    }
    for (int i = threadIdx.x; i <= ntl; i += blockDim.x) { tb.up[i] = meta->up1[i]; s_up2[i] = meta->up2[i]; }
    __syncthreads();
    for (int i = threadIdx.x; i < ntl; i += blockDim.x) tb.pos[tb.ord[i]] = i;
    __syncthreads();
    nit1 = tb.up[ntl];
  };
  constexpr bool warm = false;
  load_tables();
  if (!warm && nit1 == 0) return;
  int* done1 = meta->done1;
  int* ctr2 = meta->ctr2;
  int* ctr1 = &meta->ctr1;
  if (warp >= PW && warp < PW + 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;" ::: "memory");
    if (warp == PW + 1) {
     for (int pass = warm ? 0 : 1; pass < 2; pass++) {
      const bool dry = pass == 0;

#define MOEL_MUTANT 0

      bool g1_done = false;
      auto decide = [&](int& ti, int& idx) -> int {
#define MOEL_G1FIRST 1
        if (MOEL_G1FIRST && !g1_done) {
          int g = 0;
          if (lane == 0) g = dry ? 0 : atomicAdd(ctr1, 1);
          g = __shfl_sync(0xffffffffu, g, 0);
          if (g >= nit1) g1_done = true;
          if (g < nit1) {
            int k = 0;
            while (tb.up[k + 1] <= g) k++;
            ti = tb.ord[k]; idx = MOEL_LEAN ? g - tb.up[k] : g;
            return 1;
          }
        }
        while (true) {
          int best = 0x7fffffff;
          bool pending = false;
          for (int k = lane; k < ntl; k += 32) {
            const int t = tb.ord[k], G = cfg_G(tb.cfg[t]);
            const int c2 = ld_relaxed(&ctr2[t]), d1 = ld_relaxed(&done1[t]);
            if (c2 < 16 * G * s2_at(tb, ntl, t)) {
              pending = true;
              if (best == 0x7fffffff && d1 >= 32 * G - MOEL_MUTANT) best = k;
            }
          }
          best = __reduce_min_sync(0xffffffffu, best);
          if (best != 0x7fffffff) {
            const int t = tb.ord[best];
            int c = 0;
            if (lane == 0) c = atomicAdd(&ctr2[t], 1);
            c = __shfl_sync(0xffffffffu, c, 0);
            if (c < 16 * cfg_G(tb.cfg[t]) * s2_at(tb, ntl, t)) {
              if (MOEL_LEAN && lane == 0) (void)ld_acquire(&done1[t]);
              __syncwarp();
              ti = t; idx = c; return 2;
            }
            continue;
          }
          int g = 0;
          if (lane == 0) g = ld_relaxed(ctr1) < nit1 ? atomicAdd(ctr1, 1) : nit1;
          g = __shfl_sync(0xffffffffu, g, 0);
          if (g < nit1) {
            int k = 0;
            while (tb.up[k + 1] <= g) k++;
            ti = tb.ord[k]; idx = MOEL_LEAN ? g - tb.up[k] : g;
            return 1;
          }
          return __any_sync(0xffffffffu, pending) ? 3 : 0;
        }
      };
      int qk = 0, nunits = 0, pk = 0;
      bool done = false;
      while (true) {
        while (pk < nunits && mbar_test(&epi[pk % NPQ], (pk / NPQ) & 1)) {
          if (lane == 0) {
            const int t = pq[pk % 16];
            __threadfence();
            atomicAdd(&done1[t], 1);
            mbar_arrive(&pubfree[pk % NPQ]);
          }
          __syncwarp();
          pk++;
        }
        if (done) {
          if (pk >= nunits) break;
          __nanosleep(128);
          continue;
        }
        if (qk >= ITQ && !mbar_test(&itq_empty[qk % ITQ], ((qk / ITQ) - 1) & 1)) { __nanosleep(64); continue; }
        int ti = 0, idx = 0;
        const int kind = decide(ti, idx);
        if (kind == 3) { __nanosleep(256); continue; }
        if (lane == 0) {
          if (kind == 1) pq[nunits % 16] = ti;
          itq[3 * (qk % ITQ)] = kind; itq[3 * (qk % ITQ) + 1] = ti; itq[3 * (qk % ITQ) + 2] = idx;
          if (!dry) mbar_arrive(&itq_full[qk % ITQ]);
        }
        __syncwarp();
        if (dry) break;
        if (kind == 1) nunits++;
        qk++;
        if (kind == 0) done = true;
      }
      if (dry) {
        load_tables();
        if (nit1 == 0) return;
      }
     }
    } else if (MOEL_NOPOST && (warp >= PW + 2 || (MOEL_NOPOST == 3 && warp == PW))) {
    } else if (warp >= PW + 2) {
      if (warm) {
        load_tables();
        if (nit1 == 0) return;
      }
      if (lane == 0)
        issuer_lean(iq2 + 8 * (warp - PW - 2), post + 8 * (warp - PW - 2), full, desc, irec, smem_u32(smem),
                    MOEL_EARLY && !MOEL_MUTANT_RDY ? &meta->bt1_ready : nullptr, NCTA);
    } else if (!MOEL_NOPOST && warp == PW) {
     for (int pass = warm ? 0 : 1; pass < 2; pass++) {
      const bool dry = pass == 0;
      if (lane == 0) {
      int it = 0, rel = 0, head = 0, tail = 0;
      const uint32_t abase = smem_u32(smem);
      int nq0 = 0, nq1 = 0, nxt = 0;
      auto post_q = [&](const IssueEnt& en) {
        int& nq = nxt ? nq1 : nq0;
        const int q = 8 * nxt + nq % 8;
        iq[q] = en;
        if (!dry) mbar_arrive(&post[q]);
        nq++;
        nxt ^= 1;
      };
      int nitem = 0;
      int npost = 0;
      auto post_q2 = [&](uint32_t x, uint32_t y) {
        const int q = (npost & 1) * 8 + ((npost >> 1) & 7);
        iq2[q] = make_uint2(x, y);
        if (!dry) mbar_arrive(&post[q]);
        npost++;
      };
      auto release_one = [&]() {
        mbar_wait(&empty[rel % NSLOT], (rel / NSLOT) & 1);
        rel++;
        tail = rel < it ? pst[rel % NSLOT] : head;
      };
      auto alloc = [&](int sz) -> int {
        while (true) {
          const int inflight = it - rel;
          if (inflight < NSLOT) {
            if (inflight == 0) return 0;
            if (head > tail) {
              if (head + sz <= ARENA) return head;
              if (sz <= tail) return 0;
            } else if (head < tail) {
              if (head + sz <= tail) return head;
            }
          }
          release_one();
        }
      };
      for (int qk = 0;; qk++) {
        if (!dry) mbar_wait(&itq_full[qk % ITQ], (qk / ITQ) & 1);
        const int kind = dry ? 1 : itq[3 * (qk % ITQ)], ti = dry ? 0 : itq[3 * (qk % ITQ) + 1],
                  idx = dry ? 0 : itq[3 * (qk % ITQ) + 2];
        if (!dry) mbar_arrive(&itq_empty[qk % ITQ]);
        if (kind == 0) {
          while (it + NISS - 1 - rel >= NSLOT) release_one();
          const int s = it % NSLOT;
          desc[s] = Desc{0, 0, -1, 0};
          mbar_arrive(&full[s]);
          post_q2(1u << 23, 0);
          post_q2(1u << 23, 0);
          break;
        }
        int u, ks0, nk;
        const uint8_t* wpk; const uint8_t* bt; int RB;
        if (kind == 1) {
          if (MOEL_LEAN) u = idx;
          else {
            int k = 0;
            while (tb.up[k + 1] <= idx) k++;
            u = idx - tb.up[k];
          }
          ks0 = 0; nk = dry ? 3 : NKS;
          wpk = w13p; bt = bt1; RB = 2 * I / 256;
        } else {
          { const int l2 = s2_at(tb, ntl, ti) == 8 ? 3 : 2; u = idx >> l2; nk = NKS >> l2; ks0 = (idx & ((1 << l2) - 1)) * nk; }
          wpk = w2p; bt = bt2; RB = H / 256;
          if (!MOEL_LEAN) (void)ld_acquire(&done1[ti]);
        }
        const int e = tb.e[ti], c = tb.cfg[ti], G = cfg_G(c), Np = cfg_np(c);
        const int lg = G == 4 ? 2 : G == 2 ? 1 : 0;
        const int rb = u >> lg, part = u & (G - 1);
        const int wbytes = WIMG >> lg, bbytes = Np * 256, sz = wbytes + bbytes;
        const uint8_t* wsrc = wpk + ((size_t)e * RB + rb) * NKS * WIMG;
        const uint8_t* bsrc = bt + (size_t)tb.brow[ti] * NKS * 256;
        const int info = ti | u << 8 | nk << 16 | (kind == 2) << 24;
        const int irs = nitem++ % NIREC;
        {
          ItemRec& r = irec[irs];
          if (G == 1) { r.w = wsrc; r.sc = nullptr; r.cb = WIMG; r.sbb = 0; }
          else {
            const int cb = moe_layout::IMG_CODES / G;
            r.w = wsrc + part * cb; r.sc = wsrc + moe_layout::IMG_CODES + part * (cb / 8); r.cb = cb; r.sbb = cb / 8;
          }
          r.b = bsrc; r.bbytes = bbytes; r.info = info; r.flags = kind == 2 ? 1 : 0; r.wbytes = wbytes;
        }
        const bool pairs = MOEL_PAIR && (MOEL_PAIR == 1 || MOEL_PAIR == 1 + kind) && G == 1 && 6 * sz <= ARENA;
        for (int ks = ks0; ks < ks0 + nk;) {
          const int nst = pairs && ks + 1 < ks0 + nk ? 2 : 1;
          if (nst == 2) while (it + 1 - rel >= NSLOT) release_one();
          const int off = alloc(nst * sz), s = it % NSLOT;
          pst[s] = off;
          if (nst == 2) pst[(it + 1) % NSLOT] = off;
          head = off + nst * sz;
          post_q2((uint32_t)off | (uint32_t)s << 18 | (uint32_t)(nst - 1) << 22, (uint32_t)ks | (uint32_t)irs << 8);
          it += nst; ks += nst;
        }
        if (dry) break;
      }
      }
      __syncwarp();
      if (dry) {
        load_tables();
        if (nit1 == 0) return;
      }
     }
    }
    return;
  }
  const int cwarp = warp - CW0;
  if (warm) {
    load_tables();
    if (nit1 == 0) return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;" ::: "memory");
  int it = 0, pk = 0;
  float accbuf[MAXACC];
  while (true) {
    const int s = it % NSLOT;
    mbar_wait(&full[s], (it / NSLOT) & 1);
    const Desc d = desc[s];
    if (d.info < 0) {
      break;
    }
    const int ti = d.info & 0xFF, u = (d.info >> 8) & 0xFF, nks = (d.info >> 16) & 0x3F, phase = (d.info >> 24) & 1 ? 2 : 1;
    consume_any(cfg_W(tb.cfg[ti]), phase, smem, full, empty, desc, it, ti, u, nks, false, tb, phase == 1 ? gs13 : gs2,
                bt2, y, cwarp, lane, accbuf);
    if (phase == 1) {
      __syncwarp();
      if (lane == 0) {
        if (pk >= NPQ) mbar_wait(&pubfree[pk % NPQ], ((pk / NPQ) - 1) & 1);
        mbar_arrive(&epi[pk % NPQ]);
      }
      pk++;
    }
  }
}
constexpr int MAXP2 = 2048;
constexpr int ARENA2 = 206 * 1024;
constexpr int DSMEM2 = ARENA2 + 3072 + MAXP2 * 4;
struct IssueEnt2 {
  const uint8_t* wsrc; const uint8_t* ssrc; const uint8_t* bsrc;
  uint32_t dst; int cb, sbb, bbytes, flags;
  int r0, ntok, np, ks;
};
__device__ __forceinline__ void mbar_arrive_cnt(uint64_t* b, uint32_t n) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
__global__ void __launch_bounds__(128) perm_kernel(const __nv_bfloat16* __restrict__ x, int T, uint8_t* __restrict__ xp) {
  pdl_wait();
  pdl_trigger();
  const int nvec = T * (H / 8);
  for (int v = blockIdx.x * blockDim.x + threadIdx.x; v < nvec; v += gridDim.x * blockDim.x) {
    const int tok = v / (H / 8), k0 = (v % (H / 8)) * 8;
    const uint4 q = *(const uint4*)(x + (size_t)tok * H + k0);
    const int ks = k0 >> 7, kk = k0 & 127;
    uint8_t* row = xp + ((size_t)tok * NKS + ks) * 256;
    const uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int k = kk + 2 * i, sc = k >> 6, t = (k >> 4) & 3, sl = (k >> 2) & 3, c = (k >> 1) & 1;
      *(uint32_t*)(row + ((4 * sc + sl) * 2 + c) * 16 + 4 * t) = w[i];
    }
  }
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void post_stage2(IssueEnt2* iq, uint64_t* post, int s, uint32_t dst, const uint8_t* img, int G,
                                            int part, const uint8_t* bsrc, int bbytes, int flags, int r0, int ntok,
                                            int np, int ks) {
  IssueEnt2 e;
  if (G == 1) { e.wsrc = img; e.ssrc = nullptr; e.cb = WIMG; e.sbb = 0; }
  else {
    const int cb = moe_layout::IMG_CODES / G;
    e.wsrc = img + part * cb; e.ssrc = img + moe_layout::IMG_CODES + part * (cb / 8); e.cb = cb; e.sbb = cb / 8;
  }
  e.bsrc = bsrc; e.dst = dst; e.bbytes = bbytes; e.flags = flags; e.r0 = r0; e.ntok = ntok; e.np = np; e.ks = ks;
  iq[s] = e;
  mbar_arrive(&post[s]);
}
__device__ __forceinline__ void post_stop2(IssueEnt2* iq, uint64_t* post, int s) {
  iq[s].flags = 2;
  mbar_arrive(&post[s]);
}
__device__ __forceinline__ void issuer2_loop(int which, const IssueEnt2* iq, uint64_t* post, uint64_t* full,
                                             uint64_t* ranks_ready, const int* pair_tok, const __nv_bfloat16* x,
                                             int lane) {
  bool have_ranks = false, waited = false;
  int pend = -1;
  auto finish = [&](bool all) {
    if (pend < 0) return;
    if (all) asm volatile("cp.async.wait_all;" ::: "memory");
    else asm volatile("cp.async.wait_group 1;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    mbar_arrive(&full[pend]);
    pend = -1;
  };
  for (int st = which;; st += NISS) {
    const int s = st % NSLOT;
    const uint32_t par = (st / NSLOT) & 1;
    if (pend >= 0 && !mbar_test(&post[s], par)) finish(true);
    mbar_wait(&post[s], par);
    const IssueEnt2 e = iq[s];
    if (e.flags & 2) break;
    if (lane == 0) {
      bulk_g2s(e.dst, e.wsrc, e.cb, &full[s]);
      if (e.sbb) bulk_g2s(e.dst + e.cb, e.ssrc, e.sbb, &full[s]);
    }
    const uint32_t bdst = e.dst + e.cb + e.sbb;
    if (e.flags & 16) {
      if (!waited) { pdl_wait(); waited = true; }
      if (!have_ranks) { mbar_wait(ranks_ready, 0); have_ranks = true; }
      const uint8_t* src0 = e.bsrc + (size_t)e.ks * 256;
      for (int idx = lane; idx < e.ntok * 16; idx += 32) {
        const int n = idx >> 4, ch = idx & 15;
        cp_async16(bdst + (n >> 3) * 2048 + ch * 128 + (n & 7) * 16, src0 + (size_t)pair_tok[e.r0 + n] * (NKS * 256) + ch * 16);
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
      finish(false);
      pend = s;
    } else if (e.flags & 8) {
      if (!waited) { pdl_wait(); waited = true; }
      if (lane == 0) bulk_g2s(bdst, e.bsrc, e.bbytes, &full[s]);
      finish(true);
      mbar_arrive(&full[s]);
    } else if (e.flags & 4) {
      if (!have_ranks) { mbar_wait(ranks_ready, 0); have_ranks = true; }
      for (int idx = lane; idx < e.ntok * 64; idx += 32) {
        const int n = idx >> 6, kk = 2 * (idx & 63);
        const int sc = kk >> 6, t = (kk >> 4) & 3, sl = (kk >> 2) & 3, c = (kk >> 1) & 1;
        const uint32_t d = bdst + (n >> 3) * 2048 + (4 * sc + sl) * 256 + c * 128 + (n & 7) * 16 + 4 * t;
        cp_async4(d, x + (size_t)pair_tok[e.r0 + n] * H + e.ks * 128 + kk);
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
      finish(false);
      pend = s;
    } else {
      if (lane == 0) {
        asm volatile("fence.proxy.async.global;" ::: "memory");
        bulk_g2s(bdst, e.bsrc, e.bbytes, &full[s]);
      }
      finish(true);
      mbar_arrive(&full[s]);
    }
  }
  finish(true);
}
__global__ void __launch_bounds__(NTHR, 1) fused2_kernel(const int* __restrict__ ids, int T, int local_start,
                                                         const int* __restrict__ d_local_start, int E,
                                                         const __nv_bfloat16* __restrict__ x, Meta* __restrict__ meta,
                                                         int* __restrict__ slot_pair,
                                                         const uint8_t* __restrict__ w13p, const uint8_t* __restrict__ w2p,
                                                         const float* __restrict__ gs13, const float* __restrict__ gs2,
                                                         uint8_t* __restrict__ bt2, float* __restrict__ y,
                                                         const uint8_t* __restrict__ bt1) {
  constexpr int ARENA = ARENA2;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = (uint64_t*)(smem + ARENA);
  uint64_t* empty = full + NSLOT;
  Desc* desc = (Desc*)(empty + NSLOT);
  int* pst = (int*)(desc + NSLOT);
  uint64_t* epi = (uint64_t*)(pst + NSLOT);
  uint64_t* pubfree = epi + NPQ;
  int* pq = (int*)(pubfree + NPQ);
  volatile int* s_np = (volatile int*)(pq + 16);
  uint64_t* post = (uint64_t*)(pq + 18);
  IssueEnt2* iq = (IssueEnt2*)(post + NSLOT);
  uint64_t* itq_full = (uint64_t*)(iq + NSLOT);
  uint64_t* itq_empty = itq_full + ITQ;
  uint64_t* ranks_ready = itq_empty + ITQ;
  int* itq = (int*)(ranks_ready + 1);
  int* pair_tok = (int*)(smem + ARENA + 3072);
  __shared__ Tabs tb;
  __shared__ int s_up2[MAXT + 1];
  __shared__ int cnt[MAXE], off[MAXE + 1], base[MAXE], tp[MAXE + 1], tsz[MAXE], ecfg[MAXE], ebrow[MAXE];
  __shared__ int wc[NCW][MAXE];
  __shared__ int s_rank[MAXT];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) {
    for (int s = 0; s < NSLOT; s++) { mbar_init(&full[s], 1 + 32); mbar_init(&empty[s], NCW * 32); }
    for (int q = 0; q < NPQ; q++) { mbar_init(&epi[q], NCW); mbar_init(&pubfree[q], 1); }
    for (int q = 0; q < NSLOT; q++) mbar_init(&post[q], 1);
    for (int q = 0; q < ITQ; q++) { mbar_init(&itq_full[q], 1); mbar_init(&itq_empty[q], 1); }
    mbar_init(ranks_ready, 1);
    *s_np = -1;
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  const bool with_prep = bt1 && MOEL_XGATHER != 2;
  if (!with_prep && MOEL_XGATHER != 2) pdl_wait();
  pdl_trigger();
  const int tid = threadIdx.x;
  if (d_local_start) local_start = *d_local_start;
  if (tid < MAXE) { cnt[tid] = 0; base[tid] = 0; }
  __syncthreads();
  const int nent = T * TOPK;
  for (int i = tid; i < nent; i += NTHR) {
    const int l = ids[i] - local_start;
    if (l >= 0 && l < E) atomicAdd(&cnt[l], 1);
  }
  __syncthreads();
  if (tid == 0) {
    int sacc = 0, q = 0, br = 0;
    for (int e = 0; e < MAXE; e++) {
      const int ne = cnt[e], nt = (ne + 255) >> 8, sz = nt ? (ne + nt - 1) / nt : 0;
      const int c = sz ? tile_cfg(sz) : 0;
      off[e] = sacc; tp[e] = q; tsz[e] = sz; ecfg[e] = c; ebrow[e] = br;
      sacc += ne; q += nt; br += nt * cfg_np(c);
    }
    off[MAXE] = sacc; tp[MAXE] = q;
  }
  __syncthreads();
  const int ntl = tp[MAXE];
  for (int ti = tid; ti < ntl; ti += NTHR) {
    int e = 0;
    while (tp[e + 1] <= ti) e++;
    const int tc = ti - tp[e], c = ecfg[e], cost = tile_cost(c);
    tb.e[ti] = e; tb.r0[ti] = off[e] + tc * tsz[e]; tb.n[ti] = min(tsz[e], cnt[e] - tc * tsz[e]);
    tb.cfg[ti] = c; tb.brow[ti] = ebrow[e] + tc * cfg_np(c);
    int rank = 0;
    for (int e2 = 0; e2 < MAXE; e2++) {
      const int n2 = tp[e2 + 1] - tp[e2];
      if (!n2) continue;
      const int c2 = tile_cost(ecfg[e2]);
      if (c2 > cost) rank += n2;
      else if (c2 == cost) rank += max(0, min(ti, tp[e2 + 1]) - tp[e2]);
    }
    s_rank[rank] = ti;
  }
  __syncthreads();
  if (tid == 0) {
    int a = 0, b = 0;
    for (int k = 0; k < ntl; k++) {
      const int ti = s_rank[k], G = cfg_G(tb.cfg[ti]);
      tb.ord[k] = ti; tb.up[k] = a; s_up2[k] = b;
      a += 32 * G; b += 16 * G;
    }
    tb.up[ntl] = a; s_up2[ntl] = b;
  }
  __syncthreads();
  const int nit1 = tb.up[ntl];
  if (nit1 == 0) {
    if (blockIdx.x == 0 && !with_prep)
      for (int i = tid; i < nent; i += NTHR) slot_pair[i] = -1;
    return;
  }
  int* done1 = meta->done1;
  int* ctr2 = meta->ctr2;
  int* ctr1 = &meta->ctr1;
  if (warp >= NCW) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;" ::: "memory");
    if (warp == NCW + 1) {



      bool g1_done = false;
      auto decide = [&](int& ti, int& idx) -> int {
        if (MOEL_G1FIRST && !g1_done) {
          int g = 0;
          if (lane == 0) g = atomicAdd(ctr1, 1);
          g = __shfl_sync(0xffffffffu, g, 0);
          if (g >= nit1) g1_done = true;
          if (g < nit1) {
            int k = 0;
            while (tb.up[k + 1] <= g) k++;
            ti = tb.ord[k]; idx = g;
            return 1;
          }
        }
        while (true) {
          int best = 0x7fffffff;
          bool pending = false;
          for (int k = lane; k < ntl; k += 32) {
            const int t = tb.ord[k], G = cfg_G(tb.cfg[t]);
            const int c2 = ld_relaxed(&ctr2[t]), d1 = ld_relaxed(&done1[t]);
            if (c2 < 16 * G * s2_of(tb.cfg[t])) {
              pending = true;
              if (best == 0x7fffffff && d1 >= 32 * G - MOEL_MUTANT) best = k;
            }
          }
          best = __reduce_min_sync(0xffffffffu, best);
          if (best != 0x7fffffff) {
            const int t = tb.ord[best];
            int c = 0;
            if (lane == 0) c = atomicAdd(&ctr2[t], 1);
            c = __shfl_sync(0xffffffffu, c, 0);
            if (c < 16 * cfg_G(tb.cfg[t]) * s2_of(tb.cfg[t])) { ti = t; idx = c; return 2; }
            continue;
          }
          int g = 0;
          if (lane == 0) g = ld_relaxed(ctr1) < nit1 ? atomicAdd(ctr1, 1) : nit1;
          g = __shfl_sync(0xffffffffu, g, 0);
          if (g < nit1) {
            int k = 0;
            while (tb.up[k + 1] <= g) k++;
            ti = tb.ord[k]; idx = g;
            return 1;
          }
          return __any_sync(0xffffffffu, pending) ? 3 : 0;
        }
      };
      int qk = 0, nunits = 0, pk = 0;
      bool done = false;
      while (true) {
        while (pk < nunits && mbar_test(&epi[pk % NPQ], (pk / NPQ) & 1)) {
          if (lane == 0) {
            const int t = pq[pk % 16];
            __threadfence();
            atomicAdd(&done1[t], 1);
            mbar_arrive(&pubfree[pk % NPQ]);
          }
          __syncwarp();
          pk++;
        }
        if (done) {
          if (pk >= nunits) break;
          __nanosleep(128);
          continue;
        }
        if (qk >= ITQ && !mbar_test(&itq_empty[qk % ITQ], ((qk / ITQ) - 1) & 1)) { __nanosleep(64); continue; }
        int ti = 0, idx = 0;
        const int kind = decide(ti, idx);
        if (kind == 3) { __nanosleep(256); continue; }
        if (lane == 0) {
          if (kind == 1) pq[nunits % 16] = ti;
          itq[3 * (qk % ITQ)] = kind; itq[3 * (qk % ITQ) + 1] = ti; itq[3 * (qk % ITQ) + 2] = idx;
          mbar_arrive(&itq_full[qk % ITQ]);
        }
        __syncwarp();
        if (kind == 1) nunits++;
        qk++;
        if (kind == 0) done = true;
      }
    } else if (warp >= NCW + 2) {
      if (MOEL_MODE != 2) issuer2_loop(warp - NCW - 2, iq, post, full, ranks_ready, pair_tok, x, lane);
    } else if (warp == NCW && lane == 0) {
      int it = 0, rel = 0, head = 0, tail = 0;
      const uint32_t abase = smem_u32(smem);
      auto release_one = [&]() {
        mbar_wait(&empty[rel % NSLOT], (rel / NSLOT) & 1);
        rel++;
        tail = rel < it ? pst[rel % NSLOT] : head;
      };
      auto alloc = [&](int sz) -> int {
        while (true) {
          const int inflight = it - rel;
          if (inflight < NSLOT) {
            if (inflight == 0) return 0;
            if (head > tail) {
              if (head + sz <= ARENA) return head;
              if (sz <= tail) return 0;
            } else if (head < tail) {
              if (head + sz <= tail) return head;
            }
          }
          release_one();
        }
      };
      for (int qk = 0;; qk++) {
        mbar_wait(&itq_full[qk % ITQ], (qk / ITQ) & 1);
        const int kind = itq[3 * (qk % ITQ)], ti = itq[3 * (qk % ITQ) + 1], idx = itq[3 * (qk % ITQ) + 2];
        mbar_arrive(&itq_empty[qk % ITQ]);
        if (kind == 0) {
          while (it + NISS - 1 - rel >= NSLOT) release_one();
          const int s = it % NSLOT;
          desc[s] = Desc{0, 0, -1, 0};
          mbar_arrive_cnt(&full[s], 33);
          if (MOEL_MODE != 2)
            for (int j = 0; j < NISS; j++) post_stop2(iq, post, (it + j) % NSLOT);
          break;
        }
        int u, ks0, nk;
        const uint8_t* wpk; const uint8_t* bt; int RB;
        if (kind == 1) {
          int k = 0;
          while (tb.up[k + 1] <= idx) k++;
          u = idx - tb.up[k]; ks0 = 0; nk = NKS;
          wpk = w13p; bt = bt1; RB = 2 * I / 256;
        } else {
          { const int s2 = s2_of(tb.cfg[ti]); u = idx / s2; ks0 = (idx % s2) * (NKS / s2); nk = NKS / s2; }
          wpk = w2p; bt = bt2; RB = H / 256;
          (void)ld_acquire(&done1[ti]);
        }
        const int e = tb.e[ti], c = tb.cfg[ti], G = cfg_G(c), Np = cfg_np(c);
        const int rb = u / G, part = u % G;
        const int wbytes = WIMG / G, bbytes = Np * 256, sz = wbytes + bbytes;
        const uint8_t* wsrc = wpk + ((size_t)e * RB + rb) * NKS * WIMG;
        const uint8_t* bsrc = bt ? bt + (size_t)tb.brow[ti] * NKS * 256 : nullptr;
        for (int ks = ks0; ks < ks0 + nk; ks++, it++) {
          const int off = alloc(sz), s = it % NSLOT;
          pst[s] = off;
          head = off + sz;
          desc[s] = Desc{off, off + wbytes, ti | u << 8 | nk << 16 | (kind == 2) << 24, 0};
          if (MOEL_MODE == 2) { mbar_arrive_cnt(&full[s], 33); continue; }
          const int fl = kind == 2 ? 1 : (MOEL_XGATHER == 2 ? 16 : (bt1 ? 8 : 4));
          mbar_expect_tx(&full[s], (fl & 9) ? sz : wbytes);
          post_stage2(iq, post, s, abase + off, wsrc + (size_t)ks * WIMG, G, part,
                      fl == 16 ? bt1 : (bsrc ? bsrc + (size_t)ks * Np * 256 : nullptr), bbytes, fl, tb.r0[ti],
                      tb.n[ti], Np, ks);
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;" ::: "memory");
  {
    const unsigned lt = (1u << lane) - 1;
    for (int c0 = 0; c0 < nent; c0 += NCW * 32) {
      const int i = c0 + tid;
      int l = -1;
      if (i < nent) { l = ids[i] - local_start; if (l < 0 || l >= E) l = -1; }
      const unsigned m = __match_any_sync(0xffffffffu, l);
      ((int*)wc)[tid] = 0;
      asm volatile("bar.sync 1, 512;" ::: "memory");
      if (l >= 0 && (m & lt) == 0) wc[warp][l] = __popc(m);
      asm volatile("bar.sync 1, 512;" ::: "memory");
      if (tid < MAXE) {
        int sacc = base[tid];
        for (int w = 0; w < NCW; w++) { const int v = wc[w][tid]; wc[w][tid] = sacc; sacc += v; }
        base[tid] = sacc;
      }
      asm volatile("bar.sync 1, 512;" ::: "memory");
      if (i < nent) {
        int p = -1;
        if (l >= 0) { p = off[l] + wc[warp][l] + __popc(m & lt); pair_tok[p] = i / TOPK; }
        if (blockIdx.x == 0 && !with_prep) slot_pair[i] = p;
      }
      asm volatile("bar.sync 1, 512;" ::: "memory");
    }
    if (tid == 0) mbar_arrive(ranks_ready);
  }
  int it = 0, pk = 0;
  float accbuf[MAXACC];
  while (true) {
    const int s = it % NSLOT;
    mbar_wait(&full[s], (it / NSLOT) & 1);
    const Desc d = desc[s];
    if (d.info < 0) {
      break;
    }
    const int ti = d.info & 0xFF, u = (d.info >> 8) & 0xFF, nks = (d.info >> 16) & 0x3F, phase = (d.info >> 24) & 1 ? 2 : 1;
    consume_any(cfg_W(tb.cfg[ti]), phase, smem, full, empty, desc, it, ti, u, nks, false, tb, phase == 1 ? gs13 : gs2,
                bt2, y, warp, lane, accbuf);
    if (phase == 1) {
      __syncwarp();
      if (lane == 0) {
        if (pk >= NPQ) mbar_wait(&pubfree[pk % NPQ], ((pk / NPQ) - 1) & 1);
        mbar_arrive(&epi[pk % NPQ]);
      }
      pk++;
    }
  }
}
__global__ void __launch_bounds__(512) combine_kernel(const int* __restrict__ slot_pair, const float* __restrict__ topk_w,
                                                      float* __restrict__ y, const __nv_bfloat16* __restrict__ post_w,
                                                      __nv_bfloat16* __restrict__ out, Meta* __restrict__ meta) {
  const int t = blockIdx.x, tid = threadIdx.x, c0 = tid * 8;
  __shared__ float red[16][TOPK];
  pdl_trigger();
  float wv[8];
  {
    const uint4 pw = *(const uint4*)(post_w + c0);
    const __nv_bfloat162* b = (const __nv_bfloat162*)&pw;
#pragma unroll
    for (int i = 0; i < 4; i++) { float2 f = __bfloat1622float2(b[i]); wv[2 * i] = 1.f + f.x; wv[2 * i + 1] = 1.f + f.y; }
  }
  pdl_wait();
  if (meta && t == 0 && tid < MAXT) {
    meta->done1[tid] = 0; meta->ctr2[tid] = 0;
    if (tid == 0) { meta->ctr1 = 0; meta->bt1_ready = 0; }
  }
  int pl[TOPK]; float gw[TOPK]; int nloc = 0;
#pragma unroll
  for (int j = 0; j < TOPK; j++) {
    const int p = slot_pair[t * TOPK + j];
    const float w = topk_w[t * TOPK + j];
    pl[j] = 0; gw[j] = 0.f;
    if (p >= 0) {
#pragma unroll
      for (int k = 0; k < TOPK; k++) if (k == nloc) { pl[k] = p; gw[k] = w; }
      nloc++;
    }
  }
  float4 qa[TOPK], qb[TOPK];
#pragma unroll
  for (int j = 0; j < TOPK; j++) {
    const float4* yp = (const float4*)(y + (size_t)pl[j] * H + c0);
    if (j < nloc) { qa[j] = __ldcg(yp); qb[j] = __ldcg(yp + 1); } else { qa[j] = make_float4(0, 0, 0, 0); qb[j] = qa[j]; }
  }
  float ss[TOPK];
#pragma unroll
  for (int j = 0; j < TOPK; j++) {
    qa[j].x *= wv[0]; qa[j].y *= wv[1]; qa[j].z *= wv[2]; qa[j].w *= wv[3];
    qb[j].x *= wv[4]; qb[j].y *= wv[5]; qb[j].z *= wv[6]; qb[j].w *= wv[7];
    ss[j] = qa[j].x * qa[j].x + qa[j].y * qa[j].y + qa[j].z * qa[j].z + qa[j].w * qa[j].w +
            qb[j].x * qb[j].x + qb[j].y * qb[j].y + qb[j].z * qb[j].z + qb[j].w * qb[j].w;
  }
#pragma unroll
  for (int j = 0; j < TOPK; j++) {
    if (j < nloc) {
      float4* yp = (float4*)(y + (size_t)pl[j] * H + c0);
      yp[0] = make_float4(0, 0, 0, 0); yp[1] = make_float4(0, 0, 0, 0);
    }
  }
#pragma unroll
  for (int j = 0; j < TOPK; j++)
#pragma unroll
    for (int o = 16; o; o >>= 1) ss[j] += __shfl_xor_sync(0xffffffffu, ss[j], o);
  if ((tid & 31) == 0)
#pragma unroll
    for (int j = 0; j < TOPK; j++) red[tid >> 5][j] = ss[j];
  __syncthreads();
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
  for (int j = 0; j < TOPK; j++) {
    if (j >= nloc) continue;
    float tot = 0.f;
#pragma unroll
    for (int w = 0; w < 16; w++) tot += red[w][j];
    const float r = rsqrtf(tot / H + 1e-8f) * gw[j];
    acc[0] += qa[j].x * r; acc[1] += qa[j].y * r; acc[2] += qa[j].z * r; acc[3] += qa[j].w * r;
    acc[4] += qb[j].x * r; acc[5] += qb[j].y * r; acc[6] += qb[j].z * r; acc[7] += qb[j].w * r;
  }
  uint4 o;
  uint32_t* ow = (uint32_t*)&o;
#pragma unroll
  for (int i = 0; i < 4; i++) { __nv_bfloat162 b = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]); ow[i] = *(uint32_t*)&b; }
  *(uint4*)(out + (size_t)t * H + c0) = o;
}
struct Workspace { Meta* meta; int* slot_pair; float* y; uint8_t* bt1; uint8_t* bt2; float* hs; int* ucnt; };
inline size_t align256(size_t b) { return (b + 255) / 256 * 256; }
inline size_t bt_rows(int max_pairs) { return (size_t)max_pairs + 32 * MAXT; }
inline size_t workspace_bytes(int max_pairs, int max_tokens) {
  return META_BYTES + align256((size_t)max_tokens * TOPK * 4) + (size_t)max_pairs * H * 4 + 2 * bt_rows(max_pairs) * NKS * 256 +
         (size_t)max_pairs * 2 * I * 4 + align256(TAILU * 4);
}
inline Workspace carve(void* base, int max_pairs, int max_tokens) {
  uint8_t* p = (uint8_t*)base; Workspace w;
  w.meta = (Meta*)p; p += META_BYTES;
  w.slot_pair = (int*)p; p += align256((size_t)max_tokens * TOPK * 4);
  w.y = (float*)p; p += (size_t)max_pairs * H * 4;
  w.bt1 = p; p += bt_rows(max_pairs) * NKS * 256;
  w.bt2 = p; p += bt_rows(max_pairs) * NKS * 256;
  w.hs = (float*)p; p += (size_t)max_pairs * 2 * I * 4;
  w.ucnt = (int*)p;
  return w;
}
template <typename K, typename... A>
inline cudaError_t launch_pdl(K kernel, int grid, int block, size_t smem, cudaStream_t st, A... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid); cfg.blockDim = dim3(block); cfg.dynamicSmemBytes = smem; cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  return cudaLaunchKernelEx(&cfg, kernel, args...);
}
inline cudaError_t launch(const __nv_bfloat16* x, const int* topk_ids, const float* topk_w, int T, int local_start,
                          const int* d_local_start, int n_local, const uint8_t* w13p, const uint8_t* w2p,
                          const float* gs13, const float* gs2, const __nv_bfloat16* post_w, __nv_bfloat16* out,
                          void* workspace, int max_pairs, int max_tokens, cudaStream_t stream, int debug_stop = 99,
                          bool pdl_prep = true) {
  if (n_local > MAXE || T > max_tokens || T * TOPK > max_pairs || T > 1024) return cudaErrorInvalidValue;
  if (T == 0) return cudaSuccess;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(fused_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, DSMEM); cudaFuncSetAttribute(fused_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(fused2_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, DSMEM2); cudaFuncSetAttribute(fused2_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemm_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, DSMEM); cudaFuncSetAttribute(gemm_kernel<1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemm_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, DSMEM); cudaFuncSetAttribute(gemm_kernel<2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    attr = true;
  }
  Workspace w = carve(workspace, max_pairs, max_tokens);
  cudaError_t err;
#define MOEL_FUSED 1
#define MOEL_FUSED2 0
#define MOEL_NPREP 32
  const bool f2 = MOEL_FUSED2 && T <= MAXP2 / TOPK;
#define MOEL_NPREP1 NCTA
  const bool early = MOEL_EARLY && MOEL_FUSED && !f2;
  if (!f2 && !early) {
    if (pdl_prep) {
      if ((err = launch_pdl(prep_kernel, MOEL_NPREP1, 1024, 0, stream, topk_ids, T, local_start, d_local_start, n_local,
                            w.meta, w.slot_pair, x, w.bt1))) return err;
    } else {
      prep_kernel<<<MOEL_NPREP1, 1024, 0, stream>>>(topk_ids, T, local_start, d_local_start, n_local, w.meta, w.slot_pair, x, w.bt1);
    }
  }
  else if (MOEL_XGATHER == 0)
    prep_kernel<<<MOEL_NPREP, 1024, 0, stream>>>(topk_ids, T, local_start, d_local_start, n_local, w.meta, w.slot_pair, x, w.bt1);
  else if (MOEL_XGATHER == 2)
    perm_kernel<<<NCTA, 128, 0, stream>>>(x, T, w.bt1);
  if (f2) {
    if ((err = launch_pdl(fused2_kernel, NCTA, NTHR, (size_t)DSMEM2, stream, topk_ids, T, local_start, d_local_start,
                          n_local, x, w.meta, w.slot_pair, w13p, w2p, gs13, gs2, w.bt2, w.y,
                          (const uint8_t*)(MOEL_XGATHER == 1 ? nullptr : w.bt1)))) return err;
    if ((err = launch_pdl(combine_kernel, T, 512, 0, stream, (const int*)w.slot_pair, topk_w, w.y, post_w, out, w.meta))) return err;
    return cudaGetLastError();
  }
  if (MOEL_FUSED) {
    if ((err = launch_pdl(fused_kernel, NCTA, NTHR, (size_t)DSMEM, stream, w.meta, w.bt1, w13p, w2p, gs13, gs2, w.bt2, w.y,
                          topk_ids, T, local_start, d_local_start, n_local, x, w.slot_pair))) return err;
    if ((err = launch_pdl(combine_kernel, T, 512, 0, stream, (const int*)w.slot_pair, topk_w, w.y, post_w, out, w.meta))) return err;
    return cudaGetLastError();
  }
  if ((err = launch_pdl(gemm_kernel<1>, NCTA, NTHR, (size_t)DSMEM, stream, w.meta, (const uint8_t*)w.bt1, w13p, gs13, w.bt2, w.y, w.hs, w.ucnt))) return err;
  if (debug_stop <= 1) return cudaGetLastError();
  if ((err = launch_pdl(gemm_kernel<2>, NCTA, NTHR, (size_t)DSMEM, stream, w.meta, (const uint8_t*)w.bt2, w2p, gs2, w.bt2, w.y, (float*)nullptr, (int*)nullptr))) return err;
  if ((err = launch_pdl(combine_kernel, T, 512, 0, stream, (const int*)w.slot_pair, topk_w, w.y, post_w, out, w.meta))) return err;
  return cudaGetLastError();
}
}


namespace moe_dq {
constexpr uint32_t M = 0x81C081C0u;
constexpr int STAGE_W = 18432;
constexpr int TAIL_FULL = 64, TAIL_EMPTY = 56, TAIL_DESC = 48;
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
  uint32_t d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d;
}
__device__ __forceinline__ uint32_t mul_lo(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("{.reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {l, l}; mul.rn.bf16x2 %0, %1, t;}" : "=r"(d) : "r"(a), "r"(s));
  return d;
}
__device__ __forceinline__ uint32_t mul_hi(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("{.reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {h, h}; mul.rn.bf16x2 %0, %1, t;}" : "=r"(d) : "r"(a), "r"(s));
  return d;
}
__device__ __forceinline__ void mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v;
}
__device__ __forceinline__ uint32_t lds32(uint32_t a) {
  uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v;
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nDQW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra DQW_%=;\n}\n"
               :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void deq_word(uint32_t w, uint32_t bs, uint32_t (&r)[4]) {
  r[0] = mul_lo(w & M, bs);
  r[1] = mul_hi((w << 4) & M, bs);
  r[2] = mul_lo(__funnelshift_l(w, w, 10) & M, bs);
  r[3] = mul_hi(((w << 6) ^ (w >> 2)) & M, bs);
}
__device__ __forceinline__ uint32_t scale_bf16(uint32_t x) {
  return hmul2(hmul2(x, 0x7F007F00u), 0x77007700u);
}
__device__ __forceinline__ void scales(uint32_t sw, uint32_t& bs0, uint32_t& bs1) {
  bs0 = scale_bf16(sw & 0x07F007F0u);
  bs1 = scale_bf16(__funnelshift_l(sw, sw, 8) & 0x07F007F0u);
}
template <int NT, int XSTRIDE>
__device__ __forceinline__ void stage(const uint4 q0, const uint4 q1, uint32_t sw, uint32_t xb,
                                      float (&acc)[NT][4], float (&acc2)[NT][4]) {
  uint32_t bs0, bs1;
  scales(sw, bs0, bs1);
#pragma unroll
  for (int sc = 0; sc < 2; sc++) {
    const uint4 q = sc ? q1 : q0;
    const uint32_t bs = sc ? bs1 : bs0;
    uint32_t r[4][4];
    deq_word(q.x, bs, r[0]); deq_word(q.y, bs, r[1]); deq_word(q.z, bs, r[2]); deq_word(q.w, bs, r[3]);
#pragma unroll
    for (int nt = 0; nt < NT; nt++) {
      const uint4 b0 = lds128(xb + 128 * sc + nt * 8 * XSTRIDE), b1 = lds128(xb + 128 * sc + nt * 8 * XSTRIDE + 16);
      mma(acc[nt], r[0][0], r[0][1], r[0][2], r[0][3], b0.x, b0.y);
      mma(acc2[nt], r[1][0], r[1][1], r[1][2], r[1][3], b0.z, b0.w);
      mma(acc[nt], r[2][0], r[2][1], r[2][2], r[2][3], b1.x, b1.y);
      mma(acc2[nt], r[3][0], r[3][1], r[3][2], r[3][3], b1.z, b1.w);
    }
  }
}
template <int XSTRIDE>
__device__ __forceinline__ void stage_nt2(const uint4 q0, const uint4 q1, uint32_t sw, uint32_t xb, float (&a)[4], float (&a2)[4],
                                          float (&h)[4], float (&h2)[4]) {
  uint32_t bs0, bs1;
  scales(sw, bs0, bs1);
#pragma unroll
  for (int sc = 0; sc < 2; sc++) {
    const uint4 q = sc ? q1 : q0;
    const uint32_t bs = sc ? bs1 : bs0;
    uint32_t r[4][4];
    deq_word(q.x, bs, r[0]); deq_word(q.y, bs, r[1]); deq_word(q.z, bs, r[2]); deq_word(q.w, bs, r[3]);
    const uint4 b0 = lds128(xb + 128 * sc), b1 = lds128(xb + 128 * sc + 16);
    const uint4 e0 = lds128(xb + 128 * sc + 8 * XSTRIDE), e1 = lds128(xb + 128 * sc + 8 * XSTRIDE + 16);
    mma(a, r[0][0], r[0][1], r[0][2], r[0][3], b0.x, b0.y);
    mma(h, r[0][0], r[0][1], r[0][2], r[0][3], e0.x, e0.y);
    mma(a2, r[1][0], r[1][1], r[1][2], r[1][3], b0.z, b0.w);
    mma(h2, r[1][0], r[1][1], r[1][2], r[1][3], e0.z, e0.w);
    mma(a, r[2][0], r[2][1], r[2][2], r[2][3], b1.x, b1.y);
    mma(h, r[2][0], r[2][1], r[2][2], r[2][3], e1.x, e1.y);
    mma(a2, r[3][0], r[3][1], r[3][2], r[3][3], b1.z, b1.w);
    mma(h2, r[3][0], r[3][1], r[3][2], r[3][3], e1.z, e1.w);
  }
}
__device__ __forceinline__ uint64_t wg_bdesc(uint32_t saddr) {
  return (uint64_t)(((saddr & 0x3FFFF) >> 4) | ((128 >> 4) << 16)) | ((uint64_t)(2048 >> 4) << 32);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
template <int NT> struct WGB;
template <> struct WGB<1> {
  __device__ __forceinline__ static void mma(float (&d)[4], const uint32_t (&a)[4], uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WGB<2> {
  __device__ __forceinline__ static void mma(float (&d)[8], const uint32_t (&a)[4], uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WGB<3> {
  __device__ __forceinline__ static void mma(float (&d)[12], const uint32_t (&a)[4], uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                   "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WGB<4> {
  __device__ __forceinline__ static void mma(float (&d)[16], const uint32_t (&a)[4], uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                   "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <int NT> __device__ __forceinline__ void wg_fence_acc(float (&acc)[4 * NT]) {
#pragma unroll
  for (int i = 0; i < 4 * NT; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
}
template <int NT>
__device__ __forceinline__ void stage_wg(const uint4 q0, const uint4 q1, uint32_t sw, uint64_t bdesc0, float (&acc)[4 * NT]) {
  uint32_t bs0, bs1;
  scales(sw, bs0, bs1);
#pragma unroll
  for (int sc = 0; sc < 2; sc++) {
    const uint4 q = sc ? q1 : q0;
    const uint32_t bs = sc ? bs1 : bs0;
    uint32_t r[4][4];
    deq_word(q.x, bs, r[0]); deq_word(q.y, bs, r[1]); deq_word(q.z, bs, r[2]); deq_word(q.w, bs, r[3]);
    wg_fence(); wg_fence_acc<NT>(acc);
#pragma unroll
    for (int s = 0; s < 4; s++) WGB<NT>::mma(acc, r[s], bdesc0 + (uint64_t)((4 * sc + s) * 16));
    wg_commit(); wg_fence_acc<NT>(acc); wg_wait0(); wg_fence_acc<NT>(acc);
  }
}
__device__ __forceinline__ void wg_wait1() { asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory"); }
template <int NT>
__device__ __forceinline__ void pair_wg(const uint4 qa0, const uint4 qa1, uint32_t swa, uint64_t da,
                                        const uint4 qb0, const uint4 qb1, uint32_t swb, uint64_t db, float (&acc)[4 * NT]) {
  uint32_t s00, s01, s10, s11;
  scales(swa, s00, s01); scales(swb, s10, s11);
  uint32_t r0[4][4], r1[4][4];
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const uint4 q = k == 0 ? qa0 : k == 1 ? qa1 : k == 2 ? qb0 : qb1;
    const uint32_t bs = k == 0 ? s00 : k == 1 ? s01 : k == 2 ? s10 : s11;
    const uint64_t d = (k < 2 ? da : db) + (uint64_t)((k & 1) * 64);
    uint32_t (&r)[4][4] = (k & 1) ? r1 : r0;
    if (k >= 2) wg_wait1();
    deq_word(q.x, bs, r[0]); deq_word(q.y, bs, r[1]); deq_word(q.z, bs, r[2]); deq_word(q.w, bs, r[3]);
    wg_fence(); wg_fence_acc<NT>(acc);
#pragma unroll
    for (int s = 0; s < 4; s++) WGB<NT>::mma(acc, r[s], d + (uint64_t)(s * 16));
    wg_commit(); wg_fence_acc<NT>(acc);
  }
  wg_wait0(); wg_fence_acc<NT>(acc);
}
struct Lane { uint32_t c0, c1, sc, b, base, step, end; bool leader; };
__device__ __forceinline__ uint32_t pin(uint32_t x) {
  return __shfl_sync(0xffffffffu, x, threadIdx.x & 31);
}
template <int XSTRIDE>
__device__ __forceinline__ Lane lane_setup(uint32_t ring_base, int warp, uint32_t step, uint32_t end) {
  const uint32_t ln = threadIdx.x & 31, tp = (uint32_t)warp * 32 + ln, g = ln >> 2, t = ln & 3, h = (ln >> 2) & 1;
  Lane L;
  L.base = __shfl_sync(0xffffffffu, ring_base, 0);
  L.c0 = pin(ring_base + tp * 32 + 16 * h); L.c1 = pin(ring_base + tp * 32 + 16 - 16 * h);
  L.sc = pin(ring_base + 16384 + tp * 4);
  L.b = pin(ring_base + STAGE_W + g * XSTRIDE + 32 * t);
  L.step = __shfl_sync(0xffffffffu, step, 0); L.end = __shfl_sync(0xffffffffu, end, 0);
  L.leader = pin(ln) == 0;
  return L;
}
struct RingPos { uint32_t o, ph, half, ready; };
__device__ __forceinline__ uint32_t mbar_test(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{.reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p;}"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok;
}
template <int NT, int XSTRIDE>
__device__ __forceinline__ void stage_at(const Lane& L, uint32_t so, float (&acc)[NT][4], float (&acc2)[NT][4]) {
  stage<NT, XSTRIDE>(lds128(L.c0 + so), lds128(L.c1 + so), lds32(L.sc + so), L.b + so, acc, acc2);
}
__device__ __forceinline__ bool skip_nop(uint32_t ring_base, uint32_t step, uint32_t end, RingPos& rp, unsigned nop_mask,
                                         bool leader) {
  if (!rp.half) return false;
  const unsigned d = lds32(ring_base + rp.o + 2 * step - TAIL_DESC);
  if (!(d & nop_mask)) return false;
  if (leader) mbar_arrive(ring_base + rp.o + step - TAIL_EMPTY);
  rp.o += 2 * step;
  if (rp.o == end) { rp.o = 0; rp.ph ^= 1; }
  rp.half = 0; rp.ready = 0;
  return true;
}
template <int NT, int XSTRIDE>
__device__ __forceinline__ unsigned consume_item(const Lane& L, RingPos& rp, unsigned last_mask,
                                                 float (&acc)[NT][4], float (&acc2)[NT][4]) {
  uint32_t o = rp.o, ph = rp.ph;
  const uint32_t step = L.step;
  if (rp.half) {
    const unsigned d = lds32(L.base + o + 2 * step - TAIL_DESC);
    stage_at<NT, XSTRIDE>(L, o + step, acc, acc2);
    if (L.leader) mbar_arrive(L.base + o + step - TAIL_EMPTY);
    o += 2 * step;
    if (o == L.end) { o = 0; ph ^= 1; }
    rp.half = 0;
    if (d & last_mask) { rp.o = o; rp.ph = ph; return d; }
  }
  for (;;) {
    mbar_wait(L.base + o + step - TAIL_FULL, ph);
    const unsigned d0 = lds32(L.base + o + step - TAIL_DESC), d1 = lds32(L.base + o + 2 * step - TAIL_DESC);
    if (d0 & last_mask) {
      stage_at<NT, XSTRIDE>(L, o, acc, acc2);
      rp.o = o; rp.ph = ph; rp.half = 1;
      return d0;
    }
    stage_at<NT, XSTRIDE>(L, o, acc, acc2);
    stage_at<NT, XSTRIDE>(L, o + step, acc, acc2);
    if (L.leader) mbar_arrive(L.base + o + step - TAIL_EMPTY);
    o += 2 * step;
    if (o == L.end) { o = 0; ph ^= 1; }
    if (d1 & last_mask) { rp.o = o; rp.ph = ph; return d1; }
  }
}
template <int NT, int XSTRIDE>
__device__ __forceinline__ unsigned consume_item_tw(const Lane& L, RingPos& rp, unsigned last_mask,
                                                    float (&acc)[NT][4], float (&acc2)[NT][4]) {
  uint32_t o = rp.o, ph = rp.ph, ready = rp.ready;
  const uint32_t step = L.step;
  if (rp.half) {
    const unsigned d = lds32(L.base + o + 2 * step - TAIL_DESC);
    stage_at<NT, XSTRIDE>(L, o + step, acc, acc2);
    if (L.leader) mbar_arrive(L.base + o + step - TAIL_EMPTY);
    o += 2 * step;
    if (o == L.end) { o = 0; ph ^= 1; }
    rp.half = 0; ready = 0;
    if (d & last_mask) { rp.o = o; rp.ph = ph; rp.ready = 0; return d; }
  }
  for (;;) {
    if (!ready) mbar_wait(L.base + o + step - TAIL_FULL, ph);
    const unsigned d0 = lds32(L.base + o + step - TAIL_DESC), d1 = lds32(L.base + o + 2 * step - TAIL_DESC);
    if (d0 & last_mask) {
      stage_at<NT, XSTRIDE>(L, o, acc, acc2);
      rp.o = o; rp.ph = ph; rp.half = 1; rp.ready = 1;
      return d0;
    }
    stage_at<NT, XSTRIDE>(L, o, acc, acc2);
    uint32_t on = o + 2 * step, phn = ph;
    if (on == L.end) { on = 0; phn ^= 1; }
    ready = mbar_test(L.base + on + step - TAIL_FULL, phn);
    stage_at<NT, XSTRIDE>(L, o + step, acc, acc2);
    if (L.leader) mbar_arrive(L.base + o + step - TAIL_EMPTY);
    o = on; ph = phn;
    if (d1 & last_mask) { rp.o = o; rp.ph = ph; rp.ready = ready; return d1; }
  }
}
template <int NT, int OVL>
__device__ __forceinline__ unsigned consume_item_wg(const Lane& L, RingPos& rp, unsigned last_mask, float (&acc)[4 * NT]) {
  uint32_t o = rp.o, ph = rp.ph;
  const uint32_t step = L.step;
  if (rp.half) {
    const unsigned d = lds32(L.base + o + 2 * step - TAIL_DESC);
    const uint32_t so = o + step;
    stage_wg<NT>(lds128(L.c0 + so), lds128(L.c1 + so), lds32(L.sc + so), wg_bdesc(L.base + so + STAGE_W), acc);
    if (L.leader) mbar_arrive(L.base + o + step - TAIL_EMPTY);
    o += 2 * step;
    if (o == L.end) { o = 0; ph ^= 1; }
    rp.half = 0;
    if (d & last_mask) { rp.o = o; rp.ph = ph; return d; }
  }
  for (;;) {
    o = __shfl_sync(0xffffffffu, o, 0);
    mbar_wait(L.base + o + step - TAIL_FULL, ph);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    const unsigned d0 = lds32(L.base + o + step - TAIL_DESC), d1 = lds32(L.base + o + 2 * step - TAIL_DESC);
    if (d0 & last_mask) {
      stage_wg<NT>(lds128(L.c0 + o), lds128(L.c1 + o), lds32(L.sc + o), wg_bdesc(L.base + o + STAGE_W), acc);
      rp.o = o; rp.ph = ph; rp.half = 1;
      return d0;
    }
    const uint32_t o2 = o + step;
    if (OVL) {
      pair_wg<NT>(lds128(L.c0 + o), lds128(L.c1 + o), lds32(L.sc + o), wg_bdesc(L.base + o + STAGE_W),
                  lds128(L.c0 + o2), lds128(L.c1 + o2), lds32(L.sc + o2), wg_bdesc(L.base + o2 + STAGE_W), acc);
    } else {
      stage_wg<NT>(lds128(L.c0 + o), lds128(L.c1 + o), lds32(L.sc + o), wg_bdesc(L.base + o + STAGE_W), acc);
      stage_wg<NT>(lds128(L.c0 + o2), lds128(L.c1 + o2), lds32(L.sc + o2), wg_bdesc(L.base + o2 + STAGE_W), acc);
    }
    if (L.leader) mbar_arrive(L.base + o + step - TAIL_EMPTY);
    o += 2 * step;
    if (o == L.end) { o = 0; ph ^= 1; }
    if (d1 & last_mask) { rp.o = o; rp.ph = ph; return d1; }
  }
}
template <int NT, int XSTRIDE>
__device__ __forceinline__ unsigned consume_item_1(const Lane& L, RingPos& rp, unsigned last_mask,
                                                   float (&acc)[NT][4], float (&acc2)[NT][4]) {
  uint32_t o = rp.o, ph = rp.ph;
  const uint32_t step = L.step;
  for (;;) {
    mbar_wait(L.base + o + step - TAIL_FULL, ph);
    const unsigned d = lds32(L.base + o + step - TAIL_DESC);
    stage_at<NT, XSTRIDE>(L, o, acc, acc2);
    if (L.leader) mbar_arrive(L.base + o + step - TAIL_EMPTY);
    o += step;
    if (o == L.end) { o = 0; ph ^= 1; }
    if (d & last_mask) { rp.o = o; rp.ph = ph; return d; }
  }
}
}








#define MOE_R3_DELAY_US 0


#define NV_HOT 1


#define NV_HOT_MUT 0


#define NV_HOT_DELAY_US 0


#define MOE_R3_HEAD_NS 300








#define TS_CR_ALL 0


#define TS_CR_MINT 2


#define TS_CTAB_LATE_US 0





#define FE_ON 1


#define FE_LIN 1








#define FE_MUTANT 0








#define FE6_WORDS (8 * 128 * 4 + 16 * 8 * 528 + 8)


#define FE6_STAMPS nullptr


#define FE_NOU 0


#define FE_PADONLY 0








#define FE_LIKELY 0


#define FE_AUXFIRST 1


#define FE_PRE 1


#define FE_TMAX 1


#define FE_CL2 1







#define FE_INL __forceinline__

namespace moe_r3 {
constexpr int H = 4096, I = 4096, TOPK = 8, MAXE = 32, NCTA = 132, NCW = 16, NTHR = 640;
constexpr int MAXT = 32, MAXP = MAXT * TOPK, MAXI = 64;
constexpr int STAGE_W = 18432;
constexpr int XS1 = 2064, XS2 = 528;
constexpr int PB0 = 2 * STAGE_W, PBB = 8 * XS1, PTAIL = PB0 + PBB, PAIRB = PTAIL + 128;
constexpr int U1 = 2 * I / 64, JST = 8, RB2 = H / 256, KS2 = I / 128, PIECES2 = RB2 * (KS2 / 2);
constexpr unsigned SENT = 0xFFFFFFFFu;
constexpr int SLOTB = NCW * 32 * 16;
constexpr unsigned D_G2 = 1u << 17, D_LAST = 1u << 18, D_STOP = 1u << 19, D_HALF = 1u << 20;
constexpr unsigned D_NT2 = 1u << 21, D_T1 = 1u << 22;
constexpr int XSH = 1040;
__host__ __device__ __forceinline__ unsigned dsc(int i, int u, int jp, bool g2) {
  return (unsigned)i | ((unsigned)u << 6) | ((unsigned)jp << 13) | (g2 ? D_G2 : 0u);
}
__device__ __forceinline__ int d_i(unsigned d) { return d & 63; }
__device__ __forceinline__ int d_u(unsigned d) { return (d >> 6) & 127; }
__device__ __forceinline__ int d_jp(unsigned d) { return (d >> 13) & 15; }
struct Ctl {
  unsigned start; unsigned pad0[31];
  unsigned done; unsigned pad1[31];
  unsigned claim[2]; unsigned Pprev[2]; unsigned pad2[28];
};
constexpr size_t CTL_BYTES = ((sizeof(Ctl) + 255) / 256) * 256;
constexpr size_t RSP_BYTES = (size_t)MAXT * 8 * 8;
inline size_t workspace_bytes() { return CTL_BYTES + 2 * (size_t)MAXP * H * 2 + 2 * (size_t)MAXP * H * 4 + RSP_BYTES; }
struct Workspace { Ctl* ctl; unsigned* inter; float* y; unsigned long long* rsp; };
inline Workspace carve(void* base) {
  uint8_t* p = (uint8_t*)base; Workspace w;
  w.ctl = (Ctl*)p; p += CTL_BYTES;
  w.inter = (unsigned*)p; p += 2 * (size_t)MAXP * H * 2;
  w.y = (float*)p; p += 2 * (size_t)MAXP * H * 4;
  w.rsp = (unsigned long long*)p;
  return w;
}
template <bool W> struct SmemT {
  int cnt[MAXE], off[MAXE + 1];
  int wc[W ? 8 : 1][MAXE], wpre[W ? 8 : 1][MAXE];
  int pair_tok[MAXP];
  int slot_pair[MAXP];
  float pair_w[MAXP];
  int inst_e[MAXI], inst_pb[MAXI], inst_n[MAXI];
  float gsc1[MAXE], gsc2[MAXE];
  float rs[16][8];
  float rq[8];
  int ninst, P;
  unsigned gen;
  float rtok[MAXT];
};
using Smem = SmemT<true>;

constexpr int FE_NCTA = 128, FE_UB = 8 * 6144, FE_OWN = 7 /* the sentinel poll assumes peers are ranks 0..6 */, FE_REC = 528, FE_XR = 144;
constexpr int FE_SC_OFF = 16384, FE_SR_OFF = 24576, FE_SO_OFF = 32768, FE_SV_OFF = 35072, FE_SP_OFF = 32768, FE_SF_OFF = 35328;
struct FeArgs {
  const uint8_t* uw; long long ukb; const int64_t* utoff; const int* ue0;
  const int* uoff; const unsigned long long* uent; int uunits;
  const float* s1; const float* wpost; const float* al; const float* be; const float* wnext;
  float* s2; __nv_bfloat16* hid;
  unsigned long long* xw;
  unsigned long long* pw;
  unsigned long long* fl;
  unsigned long long* st;
  int on;
};
__host__ __device__ constexpr uint32_t fe_uoff(int NS) { return (uint32_t)((NS / 2) * PAIRB + (NS / 2) * 8 + 32 + 8 + 128 + 2 * SLOTB + 16); }
struct Args {
  const __nv_bfloat16* x; const int* ids; const float* tw; int T; int local_start; int E;
  const uint8_t* w13w; const uint8_t* w2t; const float* gs13; const float* gs2; const __nv_bfloat16* post_w;
  __nv_bfloat16* out; Ctl* ctl; unsigned* inter; float* y;
  const unsigned long long* rw; const unsigned* rgen;
  unsigned long long* ctab;
  int NS;
  unsigned long long* stamps;
  int dbg;
  const unsigned long long* rsp;
  FeArgs fe;
};
__device__ __forceinline__ uint32_t sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mb_init(uint32_t b, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(c)); }
__device__ __forceinline__ void mb_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(b) : "memory"); }
__device__ __forceinline__ void mb_expect(uint32_t b, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(tx) : "memory");
}
__device__ __forceinline__ void mb_wait(uint32_t b, uint32_t par) {
  asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}\n"
               :: "r"(b), "r"(par) : "memory");
}
__device__ __forceinline__ void bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ uint4 ld_strong4(const unsigned* p) {
  uint4 v;
  asm volatile("ld.relaxed.gpu.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_strong(unsigned* p, unsigned v) {
  asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void sts4(uint32_t a, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void sts32(uint32_t a, unsigned v) { asm volatile("st.shared.u32 [%0], %1;" :: "r"(a), "r"(v) : "memory"); }
__device__ __forceinline__ unsigned lds32u(uint32_t a) { unsigned v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a) : "memory"); return v; }
__device__ __forceinline__ float4 lds4f(uint32_t a) {
  float4 v; asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a)); return v;
}
__device__ __forceinline__ void red_v4(float* p, float a0, float a1, float a2, float a3) {
  asm volatile("red.global.add.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(p), "f"(a0), "f"(a1), "f"(a2), "f"(a3) : "memory");
}
__device__ __forceinline__ float lds1f(uint32_t a) { float v; asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(a)); return v; }
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }






#define R3_STAMP(k) do {} while (0)
#define R3_DBG(bit) 0

__device__ __forceinline__ float silu_mul(float g, float u) {
  float e, r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(-1.4426950408889634f * g));
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.f + e));
  return g * r * u;
}
template <bool HOT, class SM>
__device__ void route(const Args& a, SM& sm, int (*wc)[MAXE], int (*wpre)[MAXE]) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int n = a.T * TOPK, nw = (n + 31) >> 5;
  int l = -1;
  float wv = 0.f;
  if (tid < n && a.rw) {
    const unsigned tag = (*(volatile const unsigned*)a.rgen) & 0xFFFFFFu;
    unsigned long long w;
    for (;;) {
      asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(w) : "l"(a.rw + tid) : "memory");



      if ((unsigned)(w >> 40) == tag) break;
      __nanosleep(64);
    }
    l = (int)((w >> 32) & 0xFFu);
    wv = __uint_as_float((unsigned)w);
    if (l >= a.E) l = -1;
  } else if (tid < n) { l = (__ldg(a.ids + tid) - a.local_start) & 255; wv = __ldg(a.tw + tid); if (l >= a.E) l = -1; }
  if (tid < 8 * MAXE) ((int*)wc)[tid] = 0;
  __syncthreads();
  if (tid == 0) R3_STAMP(23);
  const unsigned m = __match_any_sync(0xffffffffu, l), lt = (1u << lane) - 1;
  if (l >= 0 && (m & lt) == 0) wc[warp][l] = __popc(m);
  __syncthreads();
  if (tid == 0) R3_STAMP(24);
  if (warp < nw) {
    int s = 0;
    for (int w = 0; w < warp; w++) s += wc[w][lane];
    wpre[warp][lane] = s;
  }
  if (warp == 0) {
    int c = 0;
    for (int w = 0; w < nw; w++) c += wc[w][lane];
    sm.cnt[lane] = c;
    const int nt = (NV_HOT && HOT && c <= 16) ? (c > 0 ? 1 : 0) : (c + 7) >> 3;
    int incl = c, ti = nt;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, o), w = __shfl_up_sync(0xffffffffu, ti, o);
      if (lane >= o) { incl += v; ti += w; }
    }
    const int off = incl - c, ib = ti - nt;
    sm.off[lane] = off;
    for (int k = 0; k < nt; k++) {
      sm.inst_e[ib + k] = lane; sm.inst_pb[ib + k] = off + 8 * k; sm.inst_n[ib + k] = (NV_HOT && HOT && c <= 16) ? c : min(8, c - 8 * k);
    }
    if (lane == 31) { sm.off[MAXE] = incl; sm.P = incl; sm.ninst = ti; }
  }
  __syncthreads();
  if (tid < n) {
    int p = -1;
    if (l >= 0) { p = sm.off[l] + wpre[warp][l] + __popc(m & lt); sm.pair_tok[p] = tid / TOPK; sm.pair_w[p] = wv; }
    sm.slot_pair[tid] = p;
  }
}
template <int V, class SM>
__device__ FE_INL void fe_dispatch(const Args& a, SM& sm, uint8_t* dsm, uint32_t ring,
                                       uint32_t ureg, uint32_t ubar, uint32_t genbar, int b, int tid);
template <int V, class SM>
__device__ FE_INL void fe_end(const Args& a, SM& sm, uint8_t* dsm, uint32_t ring,
                                       uint32_t ureg, uint32_t ubar, uint32_t genbar, int b, int tid);
template <bool CR, bool HOT, int FEM = 0>
__global__ void __launch_bounds__(NTHR, 1) moe_r3_kernel(const Args a) {
  constexpr bool FE = FEM != 0;
  extern __shared__ __align__(1024) uint8_t dsm[];
  __shared__ SmemT<!FE> sm;
  int (*const wcp)[MAXE] = FE ? (int (*)[MAXE])dsm : (int (*)[MAXE])sm.wc;
  int (*const wprep)[MAXE] = FE ? (int (*)[MAXE])(dsm + 1024) : (int (*)[MAXE])sm.wpre;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, b = blockIdx.x;
  const int NP = a.NS / 2;
  const uint32_t ring = sa(dsm), rend = ring + NP * PAIRB;
  const uint32_t dbar = rend;
  const uint32_t rfull = dbar + NP * 8, rempty = rfull + 16, genbar = rempty + 16;
  const uint32_t slots = (genbar + 8 + 127) & ~127u;
  const uint32_t hdr = slots + 2 * SLOTB;
  const uint32_t gscbar = hdr + 8;
  const uint32_t ureg = ring + fe_uoff(a.NS), ubar = ureg + FE_UB;
  if (tid == 0) R3_STAMP(0);
  if (warp == NCW + 3) {
    if (lane < NP) {
      mb_init(ring + lane * PAIRB + PTAIL, 1 + 32); mb_init(ring + lane * PAIRB + PTAIL + 8, NCW); mb_init(dbar + 8 * lane, 1);
    } else if (lane >= 8 && lane < 10) {
      mb_init(rfull + 8 * (lane - 8), NCW); mb_init(rempty + 8 * (lane - 8), 1);
    } else if (lane == 10) {
      mb_init(genbar, 1);
    } else if (lane == 11) {
      mb_init(gscbar, 1);
    } else if (lane == 12) {
      if (FE) mb_init(ubar, 1);
    } else if (lane == 13) {
      if (FEM == 3) { mb_init(ubar + 8, 1); if ((b & 1) == 0) mb_expect(ubar + 8, 137 * 4); }
      if (FEM == 4) { mb_init(ubar + 8, 1); if ((b & 1) == 0) mb_expect(ubar + 8, 136 * 4); }
    } else if (lane == 14) {
      if (FEM == 4) { mb_init(ubar + 16, 1); if (b < 2 * a.T) mb_expect(ubar + 16, 8 * 4); }
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const bool early = a.rw != nullptr;
  if (!early) asm volatile("griddepcontrol.wait;" ::: "memory");
  if (!early && tid == 0) R3_STAMP(25);
  unsigned g0 = 0;
  if (!early && tid == (NCW + 3) * 32) g0 = atomicAdd(&a.ctl->start, 1u);
  if (!early && warp >= NCW + 2) {
    const int nbytes = a.T * H * 2, per = (nbytes + NCTA - 1) / NCTA;
    for (int o = b * per + (tid - (NCW + 2) * 32) * 128; o < min(nbytes, (b + 1) * per); o += 64 * 128)
      asm volatile("prefetch.global.L2 [%0];" :: "l"((const char*)a.x + o));
  }
  route<HOT>(a, sm, wcp, wprep);
  __syncthreads();
  if (tid == 0) R3_STAMP(1);

  const bool fe_pre = FE && FE_PRE && b < sm.ninst * U1;
  if (fe_pre && tid == NCW * 32) {
    const int i = b >> 7, u = b & 127;
    const uint8_t* src = a.w13w + ((size_t)sm.inst_e[i] * U1 + u) * JST * STAGE_W;
    const unsigned d = dsc(i, u, 0, false) | D_HALF;
    sts32(ring + PTAIL + 16, d); sts32(ring + PTAIL + 20, d);
    mb_arrive(dbar);
    mb_expect(ring + PTAIL, (uint32_t)STAGE_W);
    uint64_t pw;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                 :: "r"(ring), "l"(src), "r"((uint32_t)STAGE_W), "r"(ring + PTAIL), "l"(pw) : "memory");
    R3_STAMP(2);
  }
  const int NI = sm.ninst, nu1 = NI * U1, npc = NI * PIECES2;
  if (__builtin_expect(warp >= NCW, FE && FE_AUXFIRST)) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 64;" ::: "memory");
    if (warp == NCW) {
      if (lane == 0) {
        uint32_t o = fe_pre ? (uint32_t)PAIRB : 0u, ph = 0, k = fe_pre ? 1u : 0u, pidx = fe_pre ? 1u : 0u;
        auto issue = [&](unsigned d0, unsigned d1, const uint8_t* src) {
          if (k >= (uint32_t)NP) mb_wait(ring + o + PTAIL + 8, ph ^ 1);
          sts32(ring + o + PTAIL + 16, d0); sts32(ring + o + PTAIL + 20, d1);
          mb_arrive(dbar + 8 * pidx);
          if (src) {
            const uint32_t nb = (d0 & D_HALF) ? STAGE_W : 2 * STAGE_W;
            mb_expect(ring + o + PTAIL, nb);
            if (DL_R3_POL) {
              uint64_t pw;
              asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
              asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                           :: "r"(ring + o), "l"(src), "r"(nb), "r"(ring + o + PTAIL), "l"(pw) : "memory");
            } else {
              bulk(ring + o, src, nb, ring + o + PTAIL);
            }
          } else {
            mb_arrive(ring + o + PTAIL);
          }
          if (k == 0) R3_STAMP(2);
          k++; o += PAIRB; pidx++;
          if (o == (uint32_t)(NP * PAIRB)) { o = 0; ph ^= 1; pidx = 0; }
        };

        const long long fe_toff = (long long)(b >> 3) * 6144;
























        unsigned c = 0xFFFFFFFFu;
        bool claimed = false;
        unsigned* ctr = nullptr;
        auto claim = [&]() -> unsigned {
          if (!ctr) { mb_wait(genbar, 0); ctr = &a.ctl->claim[sm.gen & 1]; }
          return atomicAdd(ctr, 1u);
        };
        for (int ku = b; ku < nu1; ku += NCTA) {
          const int i = ku >> 7, u = ku & 127;
          const uint8_t* src = a.w13w + ((size_t)sm.inst_e[i] * U1 + u) * JST * STAGE_W;
          const bool first = ku == b;
          if (NV_HOT && HOT && sm.inst_n[i] > 8) {
            for (int j0 = 0; j0 < JST; j0++) {
              const unsigned d = dsc(i, u, j0, false) | D_HALF | D_NT2;
              issue(d, d | (j0 == JST - 1 ? D_LAST : 0u), src + (size_t)j0 * STAGE_W);
              if (!claimed && k >= (uint32_t)NP) { c = claim(); claimed = true; }
            }
            continue;
          }
          for (int j0 = 0; j0 < JST; j0 += 2) {
            if (first && j0 == 0) {
              const unsigned d = dsc(i, u, 0, false) | D_HALF;
              if (!fe_pre) issue(d, d, src);
              if (MOE_R3_HEAD_NS > 0) { const unsigned long long t0 = gtime(); while (gtime() - t0 < MOE_R3_HEAD_NS) {} }
              j0 = -1;
              continue;
            }
            const bool half = first && j0 == JST - 1, last = j0 + (half ? 1 : 2) == JST;
            const unsigned d = dsc(i, u, j0, false) | (half ? D_HALF : 0u);
            issue(d, d | (last ? D_LAST : 0u), src + (size_t)j0 * STAGE_W);
            if (!claimed && k >= (uint32_t)NP) { c = claim(); claimed = true; }
          }
        }
        R3_STAMP(4);
        const bool stat2 = R3_DBG(4);
        bool g2first = true;
        if (stat2) c = b;
        else if (!claimed) c = claim();



        const bool q4 = NI >= 4;
        const unsigned nA = q4 ? (unsigned)(NI - 2) * 64u : 0u, nB = q4 ? nA + 128u : 0u;
        const unsigned npcq = q4 ? nB + 256u : (unsigned)npc;
        while (c < npcq) {
          const unsigned cn = stat2 ? c + NCTA : claim();
          if (g2first) { R3_STAMP(8); g2first = false; }
          int i, kp0, rb2, np;
          if (!q4) { i = c >> 8; kp0 = (c >> 4) & 15; rb2 = c & 15; np = 1; }
          else if (c < nA) { i = c >> 6; kp0 = 4 * ((c >> 4) & 3); rb2 = c & 15; np = 4; }
          else if (c < nB) { const unsigned c2 = c - nA; i = NI - 2; kp0 = 2 * ((c2 >> 4) & 7); rb2 = c2 & 15; np = 2; }
          else { const unsigned c2 = c - nB; i = NI - 1; kp0 = (c2 >> 4) & 15; rb2 = c2 & 15; np = 1; }
          const uint8_t* src = a.w2t + (((size_t)sm.inst_e[i] * RB2 + rb2) * KS2 + 2 * kp0) * STAGE_W;
#pragma unroll 1
          for (int q = 0; q < np; q++) {
            const unsigned d = dsc(i, rb2, kp0 + q, true) | ((NV_HOT && HOT && sm.inst_n[i] > 8) ? D_NT2 : 0u);
            issue(d, q == np - 1 ? (d | D_LAST) : d, src + (size_t)(2 * q) * STAGE_W);
          }
          c = cn;
        }











        R3_STAMP(5);

        if constexpr (FE) {
          if (FE_NOU && b < FE_NCTA && a.fe.on) mb_arrive(ubar);
          else if (b < FE_NCTA && a.fe.on) {
            mb_expect(ubar, (uint32_t)FE_UB);
            uint64_t pw;
            asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
            if constexpr (FEM >= 3) {
              const uint8_t* us = a.fe.uw + (size_t)((b >> 3) * 6144 + ((b >> 1) & 3) * 1536) + (size_t)(32 * (b & 1)) * a.fe.ukb;
#pragma unroll 1
              for (int i = 0; i < 32; ++i)
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                             :: "r"(ureg + i * 1536), "l"(us + (size_t)i * a.fe.ukb), "r"(1536), "r"(ubar), "l"(pw) : "memory");
            } else {
              const uint8_t* us = a.fe.uw + fe_toff + (size_t)(8 * (b & 7)) * a.fe.ukb;
#pragma unroll 1
              for (int i = 0; i < 8; ++i)
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                             :: "r"(ureg + i * 6144), "l"(us + (size_t)i * a.fe.ukb), "r"(6144), "r"(ubar), "l"(pw) : "memory");
            }
          }
        }

        issue(D_STOP, D_STOP, nullptr);
        issue(D_STOP, D_STOP, nullptr);
      }
    } else if (warp == NCW + 1 || warp == NCW + 2) {
      const int q = warp - NCW - 1;
      if (early) asm volatile("griddepcontrol.wait;" ::: "memory");
      uint32_t pidx = q, ph = 0;
      const unsigned* inter_c = nullptr;
      for (;;) {
        const uint32_t o = ring + pidx * PAIRB;
        mb_wait(dbar + 8 * pidx, ph);
        if (q == 0 && pidx == 0 && ph == 0 && lane == 0) R3_STAMP(19);
        const unsigned d = lds32u(o + PTAIL + 16);
        if (d & D_STOP) { mb_arrive(o + PTAIL); break; }
        const int i = d_i(d), n = sm.inst_n[i], pb = sm.inst_pb[i];
        if (!(d & D_G2)) {
          if (lane == 0) {
            const int nb = R3_DBG(2) ? 0 : n, j0 = d_jp(d);
            const uint32_t by = (d & D_HALF) ? 1024u : 2048u;
            mb_expect(o + PTAIL, (uint32_t)nb * by);
            const uint32_t bdst = (NV_HOT && HOT && (d & D_NT2)) ? o + STAGE_W : o + PB0, bstr = (NV_HOT && HOT && (d & D_NT2)) ? XSH : XS1;
            for (int nn = 0; nn < nb; nn++)
              bulk(bdst + nn * bstr, a.x + (size_t)sm.pair_tok[pb + nn] * H + 512 * j0, by, o + PTAIL);
          } else {
            mb_arrive(o + PTAIL);
          }
        } else {
          const int nr = R3_DBG(2) ? 0 : n;
          if (!inter_c) { mb_wait(genbar, 0); inter_c = a.inter + (size_t)(sm.gen & 1) * MAXP * (H / 2); }
          const unsigned* src0 = inter_c + (size_t)pb * (H / 2) + 128 * d_jp(d) + 4 * lane;
          for (int h8 = 0; h8 < (HOT ? nr : 1); h8 += 8) {
          uint4 v[8];
#pragma unroll
          for (int r8 = 0; r8 < 8; r8++)
            if (h8 + r8 < nr) v[r8] = ld_strong4(src0 + (size_t)(h8 + r8) * (H / 2));
#pragma unroll
          for (int r8 = 0; r8 < 8; r8++)
            if (h8 + r8 < nr) {

              if (!(NV_HOT_MUT == 1 && (d & D_NT2)))
              while (v[r8].x == SENT || v[r8].y == SENT || v[r8].z == SENT || v[r8].w == SENT) v[r8] = ld_strong4(src0 + (size_t)(h8 + r8) * (H / 2));

              sts4(o + PB0 + (h8 + r8) * XS2 + 16 * lane, v[r8]);
            }
          }
          mb_arrive(o + PTAIL);
        }
        pidx += 2;
        if (pidx >= (uint32_t)NP) { pidx -= NP; ph ^= 1; }
      }
    } else {
      if (early) {

        asm volatile("griddepcontrol.wait;" ::: "memory");

        if (lane == 0) g0 = atomicAdd(&a.ctl->start, 1u);
      }
      const unsigned gen = __shfl_sync(0xffffffffu, g0, 0) / NCTA + 1;
      if (lane == 0) {
        sm.gen = gen;

        if (b == 0) a.ctl->claim[(gen & 1) ^ 1] = 0;

        mb_arrive(genbar);
        R3_STAMP(22);
      }
      for (int k = lane; k < 2 * MAXE; k += 32) {
        const int e = k & (MAXE - 1);
        (k < MAXE ? sm.gsc1 : sm.gsc2)[e] = e < a.E ? (k < MAXE ? a.gs13 : a.gs2)[e] * 256.f : 0.f;
      }
      __syncwarp();
      if (lane == 0) mb_arrive(gscbar);
      if (a.ctab && b == 0 && !TS_CTAB_LATE_US) {



        const unsigned long long tg = (unsigned long long)(*(volatile const unsigned*)a.rgen) << 32;
        for (int i = lane; i < a.T * TOPK; i += 32) {
          const int pr = sm.slot_pair[i];
          const unsigned o = pr >= 0 ? (unsigned)((gen & 1) * MAXP * H + (unsigned)pr * H) : 0xFFFFFFFFu;
          const unsigned wv = pr >= 0 ? __float_as_uint(sm.pair_w[pr]) : 0u;
          asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" :: "l"(a.ctab + i), "l"(tg | o) : "memory");
          asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" :: "l"(a.ctab + 256 + i), "l"(tg | wv) : "memory");
        }
      }



      if (a.rsp) {
        const unsigned rg = *(volatile const unsigned*)a.rgen;
        for (int t = lane; t < a.T; t += 32) {
          float tot = 0.f;
          unsigned long long w[8];
#pragma unroll
          for (int r = 0; r < 8; ++r)
            asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(w[r]) : "l"(a.rsp + t * 8 + r) : "memory");
#pragma unroll
          for (int r = 0; r < 8; ++r) {

            while ((unsigned)(w[r] >> 32) != rg) {
              __nanosleep(64);
              asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(w[r]) : "l"(a.rsp + t * 8 + r) : "memory");
            }

            tot += __uint_as_float((unsigned)w[r]);
          }
          sm.rtok[t] = rsqrtf(tot * (1.0f / 4096) + 1e-5f);
        }
      } else {
        for (int t = lane; t < a.T; t += 32) sm.rtok[t] = 1.f;
      }
      __syncwarp();
      unsigned* const inter_c = a.inter + (size_t)(gen & 1) * MAXP * (H / 2);
      float* const y_c = a.y + (size_t)(gen & 1) * MAXP * H;
      bool reset_done = false, hdl = false;
      bool fe_g2d = false;
      auto reset_prev = [&]() {
        const unsigned par = (gen & 1) ^ 1;
        const int pp = (int)*(volatile unsigned*)&a.ctl->Pprev[par];
        uint4* base = (uint4*)(a.inter + (size_t)par * MAXP * (H / 2));
        const uint4 sv = make_uint4(SENT, SENT, SENT, SENT);

        for (int r = b; r < pp; r += NCTA)
          for (int c = lane; c < H / 8; c += 32) base[(size_t)r * (H / 8) + c] = sv;


        float4* const yo = (float4*)(a.y + (size_t)par * MAXP * H);
        for (int r = b; r < pp; r += NCTA)
          for (int c = lane; c < H / 4; c += 32) yo[(size_t)r * (H / 4) + c] = make_float4(0.f, 0.f, 0.f, 0.f);

        reset_done = true;
      };
      for (uint32_t it = 0;; it++) {
        const int s = it & 1;
        mb_wait(rfull + 8 * s, (it >> 1) & 1);
        const unsigned d = lds32u(hdr + 4 * s);
        if (d & D_STOP) { if (!reset_done) reset_prev(); break; }
        const int i = d_i(d), e = sm.inst_e[i];
        int n = sm.inst_n[i], pb = sm.inst_pb[i];
        if (NV_HOT && HOT) { if (d & D_T1) { n -= 8; pb += 8; } else n = min(n, 8); }
        if (NV_HOT && HOT && NV_HOT_DELAY_US > 0 && b == 7 && !(d & D_G2) && !(d & D_T1) && sm.inst_n[i] > 8 && !hdl) {
          hdl = true; const unsigned long long t0 = gtime(); while (gtime() - t0 < 1000ull * NV_HOT_DELAY_US) {}
        }
        const uint32_t sl = slots + s * SLOTB;
        if (!(d & D_G2)) {
          if (MOE_R3_DELAY_US > 0 && b == 7 && it == 0) {
            const unsigned long long t0 = gtime();
            while (gtime() - t0 < 1000ull * MOE_R3_DELAY_US) {}
          }
          const float sc = sm.gsc1[e];
          const int u = d_u(d);
          float sct[2];
#pragma unroll
          for (int h = 0; h < 2; h++) {
            const int col = 2 * (lane & 3) + h;
            sct[h] = col < n ? sc * sm.rtok[sm.pair_tok[pb + col]] : sc;
          }
#pragma unroll
          for (int tk = 0; tk < 2; tk++) {
            const int task = lane + 32 * tk, w_ = task >> 4, gp = (task >> 2) & 3, t2 = task & 3;
            float ge[2][2] = {{0.f, 0.f}, {0.f, 0.f}}, up[2][2] = {{0.f, 0.f}, {0.f, 0.f}};
#pragma unroll
            for (int g = 0; g < 4; g++)
#pragma unroll
              for (int ff = 0; ff < 2; ff++) {
                const float4 v = lds4f(sl + ((4 * g + w_) * 32 + 4 * (2 * gp + ff) + t2) * 16);
                ge[ff][0] += v.x; ge[ff][1] += v.y; up[ff][0] += v.z; up[ff][1] += v.w;
              }
            const int f = 32 * u + 8 * w_ + 2 * gp;
#pragma unroll
            for (int h = 0; h < 2; h++) {
              const int col = 2 * t2 + h;
              if (col < n) {
                const __nv_bfloat162 pk = __floats2bfloat162_rn(silu_mul(ge[0][h] * sct[h], up[0][h] * sct[h]),
                                                                silu_mul(ge[1][h] * sct[h], up[1][h] * sct[h]));
                st_strong(inter_c + (size_t)(pb + col) * (H / 2) + f / 2, *(const unsigned*)&pk);
              }
            }
          }
        } else {







          const float sc = sm.gsc2[e];
          const int rb2 = d_u(d);
          for (int task = lane; task < 64 * n; task += 32) {
            const int c = task >> 6, q = task & 63, w_ = q >> 2, r0 = 4 * (q & 3);
            const int comp = (r0 >= 8 ? 2 : 0) + (c & 1), rr0 = r0 & 7, t2 = c >> 1;
            const uint32_t base = sl + (w_ * 32 + 4 * rr0 + t2) * 16 + 4 * comp;
            const float v0 = lds1f(base), v1 = lds1f(base + 64), v2 = lds1f(base + 128), v3 = lds1f(base + 192);
            red_v4(y_c + (size_t)(pb + c) * H + 256 * rb2 + 4 * q, v0 * sc, v1 * sc, v2 * sc, v3 * sc);
          }
        }
        __syncwarp();
        if (lane == 0) mb_arrive(rempty + 8 * s);
        if (!reset_done) reset_prev();
      }
      if (lane == 0 && b == 0) a.ctl->Pprev[gen & 1] = (unsigned)sm.P;
      if (!a.ctab) __threadfence();
      __syncwarp();
      if (lane == 0) {
        R3_STAMP(9);
        atomicAdd(&a.ctl->done, 1u);
        R3_STAMP(3);
      }













    }
    return;
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 104;" ::: "memory");
    if (early) {
      asm volatile("griddepcontrol.wait;" ::: "memory");
      if (tid == 0) R3_STAMP(25);
    }
    const uint32_t ln = lane, tp = (uint32_t)warp * 32 + ln, gq = ln >> 2, t = ln & 3, hh = (ln >> 2) & 1;
    const uint32_t c0 = moe_dq::pin(ring + tp * 32 + 16 * hh), c1 = moe_dq::pin(ring + tp * 32 + 16 - 16 * hh);
    const uint32_t scw = moe_dq::pin(ring + 16384 + tp * 4);
    const uint32_t bbw = moe_dq::pin(ring + PB0 + gq * XS1 + (uint32_t)(warp >> 2) * 256 + 32 * t);
    const uint32_t bbt = moe_dq::pin(ring + PB0 + gq * XS2 + 32 * t);
    const bool leader = moe_dq::pin(ln) == 0;
    const uint32_t endo = (uint32_t)(NP * PAIRB);
    float acc[1][4] = {{0.f, 0.f, 0.f, 0.f}}, acc2[1][4] = {{0.f, 0.f, 0.f, 0.f}};
    float* gy = nullptr;
    uint32_t it = 0, so = 0, ph = 0;






    for (;;) {



      mb_wait(ring + so + PTAIL, ph);
      const unsigned d0 = lds32u(ring + so + PTAIL + 16), d1 = lds32u(ring + so + PTAIL + 20);




      if (d0 & D_STOP) break;
      if (NV_HOT && HOT && (d0 & D_NT2)) {
        const uint32_t bbh = bbt + gq * (uint32_t)(XSH - XS2) + (uint32_t)(warp >> 2) * 256 + STAGE_W - PB0;
        float h[4] = {0.f, 0.f, 0.f, 0.f}, h2[4] = {0.f, 0.f, 0.f, 0.f};
        unsigned e0 = d0, e1 = d1;
        for (;;) {
          if (!R3_DBG(1)) {
            if (e0 & D_G2) {
              moe_dq::stage_nt2<XS2>(moe_dq::lds128(c0 + so), moe_dq::lds128(c1 + so), moe_dq::lds32(scw + so), bbt + so,
                                     acc[0], acc2[0], h, h2);
              moe_dq::stage_nt2<XS2>(moe_dq::lds128(c0 + so + STAGE_W), moe_dq::lds128(c1 + so + STAGE_W),
                                     moe_dq::lds32(scw + so + STAGE_W), bbt + so + 256, acc[0], acc2[0], h, h2);
            } else {
              moe_dq::stage_nt2<XSH>(moe_dq::lds128(c0 + so), moe_dq::lds128(c1 + so), moe_dq::lds32(scw + so), bbh + so,
                                     acc[0], acc2[0], h, h2);
            }
          }
          __syncwarp();
          if (leader) mb_arrive(ring + so + PTAIL + 8);
          so += PAIRB;
          if (so == endo) { so = 0; ph ^= 1; }
          if (e1 & D_LAST) break;
          mb_wait(ring + so + PTAIL, ph);
          e0 = lds32u(ring + so + PTAIL + 16); e1 = lds32u(ring + so + PTAIL + 20);
        }
        if (CR && (e1 & D_G2)) {
          if (!gy) { mb_wait(gscbar, 0); gy = a.y + (size_t)(sm.gen & 1) * MAXP * H; }
          const int ii = d_i(e1), n = sm.inst_n[ii], pb = sm.inst_pb[ii], rb2 = d_u(e1);
          const float sc = sm.gsc2[sm.inst_e[ii]];
          const int rr = ln >> 2, t2 = ln & 3;
#pragma unroll
          for (int r = 0; r < 4; r++) {
            const int col = 2 * t2 + (r & 1);
            float* const yp = gy + (size_t)(pb + col) * H + 256 * rb2 + 16 * warp + rr + 8 * (r >> 1);
            asm volatile("red.global.add.f32 [%0], %1;" :: "l"(yp), "f"((acc[0][r] + acc2[0][r]) * sc) : "memory");
            if (col + 8 < n) asm volatile("red.global.add.f32 [%0], %1;" :: "l"(yp + 8 * H), "f"((h[r] + h2[r]) * sc) : "memory");
          }
        } else {
#pragma unroll
          for (int tt = 0; tt < 2; tt++) {
            const int s = it & 1;
            if (it >= 2) mb_wait(rempty + 8 * s, ((it >> 1) - 1) & 1);
            const float* const x0 = tt ? h : acc[0];
            const float* const x1 = tt ? h2 : acc2[0];
            sts4(slots + s * SLOTB + tp * 16, make_uint4(__float_as_uint(x0[0] + x1[0]), __float_as_uint(x0[1] + x1[1]),
                                                         __float_as_uint(x0[2] + x1[2]), __float_as_uint(x0[3] + x1[3])));
            if (tp == 0) sts32(hdr + 4 * s, tt ? (e1 | D_T1) : e1);
            __syncwarp();
            if (leader) mb_arrive(rfull + 8 * s);
            it++;
          }
        }
#pragma unroll
        for (int r = 0; r < 4; r++) { acc[0][r] = 0.f; acc2[0][r] = 0.f; }
        continue;
      }
      const bool g2 = d0 & D_G2;
      const uint32_t bb = (g2 ? bbt : bbw) + so, bs2 = g2 ? 256u : 1024u;
      if (!R3_DBG(1)) {
        moe_dq::stage<1, XS2>(moe_dq::lds128(c0 + so), moe_dq::lds128(c1 + so), moe_dq::lds32(scw + so), bb, acc, acc2);
        if (!(d0 & D_HALF))
          moe_dq::stage<1, XS2>(moe_dq::lds128(c0 + so + STAGE_W), moe_dq::lds128(c1 + so + STAGE_W),
                                moe_dq::lds32(scw + so + STAGE_W), bb + bs2, acc, acc2);
      }
      __syncwarp();
      if (leader) mb_arrive(ring + so + PTAIL + 8);
      so += PAIRB;
      if (so == endo) { so = 0; ph ^= 1; }
      if (CR && (d1 & D_LAST) && (d1 & D_G2)) {
        if (!gy) { mb_wait(gscbar, 0); gy = a.y + (size_t)(sm.gen & 1) * MAXP * H; }
        const int ii = d_i(d1), n = sm.inst_n[ii], pb = sm.inst_pb[ii], rb2 = d_u(d1);
        const float sc = sm.gsc2[sm.inst_e[ii]];
        const int rr = ln >> 2, t2 = ln & 3;
#pragma unroll
        for (int r = 0; r < 4; r++) {
          const int col = 2 * t2 + (r & 1);
          if (col < n)
            asm volatile("red.global.add.f32 [%0], %1;" :: "l"(gy + (size_t)(pb + col) * H + 256 * rb2 + 16 * warp + rr + 8 * (r >> 1)),
                         "f"((acc[0][r] + acc2[0][r]) * sc) : "memory");
        }
#pragma unroll
        for (int r = 0; r < 4; r++) { acc[0][r] = 0.f; acc2[0][r] = 0.f; }
      } else if (d1 & D_LAST) {
        const int s = it & 1;
        if (it >= 2) mb_wait(rempty + 8 * s, ((it >> 1) - 1) & 1);
        sts4(slots + s * SLOTB + tp * 16, make_uint4(__float_as_uint(acc[0][0] + acc2[0][0]), __float_as_uint(acc[0][1] + acc2[0][1]),
                                                     __float_as_uint(acc[0][2] + acc2[0][2]), __float_as_uint(acc[0][3] + acc2[0][3])));
        if (tp == 0) sts32(hdr + 4 * s, d1);
        __syncwarp();
        if (leader) mb_arrive(rfull + 8 * s);
#pragma unroll
        for (int r = 0; r < 4; r++) { acc[0][r] = 0.f; acc2[0][r] = 0.f; }
        it++;
      }
    }
    if (tp == 0) R3_STAMP(7);
































    {
      const int s = it & 1;
      if (it >= 2) mb_wait(rempty + 8 * s, ((it >> 1) - 1) & 1);
      if (tp == 0) sts32(hdr + 4 * s, D_STOP);
      __syncwarp();
      if (leader) mb_arrive(rfull + 8 * s);
    }
  }
  if constexpr (FE) {
    if (__builtin_expect(b < FE_NCTA, FE_LIKELY)) fe_dispatch<FEM>(a, sm, dsm, ring, ureg, ubar, genbar, b, tid);
    return;
  }
  if (b >= a.T || a.ctab) return;
  mb_wait(genbar, 0);
  const unsigned gen = sm.gen;
  const int t0 = b, c8 = 8 * tid;
  float pw[8];
  {
    const uint4 r = *(const uint4*)(a.post_w + c8);
    const __nv_bfloat162* h2 = (const __nv_bfloat162*)&r;
#pragma unroll
    for (int q2 = 0; q2 < 4; q2++) { const float2 f2 = __bfloat1622float2(h2[q2]); pw[2 * q2] = 1.f + f2.x; pw[2 * q2 + 1] = 1.f + f2.y; }
  }
  if (tid == 0) {
    R3_STAMP(10);

    const unsigned target = NCTA * gen;
    unsigned v;
    do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(&a.ctl->done) : "memory"); } while ((int)(v - target) < 0);

    R3_STAMP(16);
  }
  asm volatile("bar.sync 1, 512;" ::: "memory");
  const float* const y_c = a.y + (size_t)(gen & 1) * MAXP * H;
  float4 ya[TOPK], yb[TOPK];
#pragma unroll
  for (int j = 0; j < TOPK; j++) {
    const int p = sm.slot_pair[t0 * TOPK + j];
    if (p >= 0) { const float4* yp = (const float4*)(y_c + (size_t)p * H + c8); ya[j] = yp[0]; yb[j] = yp[1]; }
    else { ya[j] = make_float4(0.f, 0.f, 0.f, 0.f); yb[j] = ya[j]; }
  }
  {
    float x[TOPK];
#pragma unroll
    for (int j = 0; j < TOPK; j++) {
      const float vv[8] = {ya[j].x, ya[j].y, ya[j].z, ya[j].w, yb[j].x, yb[j].y, yb[j].z, yb[j].w};
      float ss = 0.f;
#pragma unroll
      for (int q2 = 0; q2 < 8; q2++) { const float z = vv[q2] * pw[q2]; ss += z * z; }
      x[j] = ss;
    }
    const bool b4 = lane & 16, b3 = lane & 8, b2 = lane & 4;
#pragma unroll
    for (int j = 0; j < 4; j++) x[j] = (b4 ? x[j + 4] : x[j]) + __shfl_xor_sync(0xffffffffu, b4 ? x[j] : x[j + 4], 16);
#pragma unroll
    for (int j = 0; j < 2; j++) x[j] = (b3 ? x[j + 2] : x[j]) + __shfl_xor_sync(0xffffffffu, b3 ? x[j] : x[j + 2], 8);
    x[0] = (b2 ? x[1] : x[0]) + __shfl_xor_sync(0xffffffffu, b2 ? x[0] : x[1], 4);
    x[0] += __shfl_xor_sync(0xffffffffu, x[0], 2);
    x[0] += __shfl_xor_sync(0xffffffffu, x[0], 1);
    if ((lane & 3) == 0) sm.rs[warp][(lane >> 2) & 7] = x[0];
  }
  asm volatile("bar.sync 1, 512;" ::: "memory");
  if (tid < TOPK) {
    float s = 0.f;
    for (int w = 0; w < NCW; w++) s += sm.rs[w][tid];
    sm.rq[tid] = rsqrtf(s / (float)H + 1e-8f);
  }
  asm volatile("bar.sync 1, 512;" ::: "memory");
  if (tid == 0) R3_STAMP(17);
  float o8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int j = 0; j < TOPK; j++) {
    const int p = sm.slot_pair[t0 * TOPK + j];
    if (p >= 0) {
      const float cf = sm.pair_w[p] * sm.rq[j];
      const float vv[8] = {ya[j].x, ya[j].y, ya[j].z, ya[j].w, yb[j].x, yb[j].y, yb[j].z, yb[j].w};
#pragma unroll
      for (int q2 = 0; q2 < 8; q2++) o8[q2] += cf * vv[q2] * pw[q2];
    }
  }
  uint4 ob;
  __nv_bfloat162* o2 = (__nv_bfloat162*)&ob;
#pragma unroll
  for (int q2 = 0; q2 < 4; q2++) o2[q2] = __floats2bfloat162_rn(o8[2 * q2], o8[2 * q2 + 1]);
  *(uint4*)(a.out + (size_t)t0 * H + c8) = ob;
  if (tid == 0) R3_STAMP(11);
}
template <bool CR, bool HOT, int FEM>
__global__ void __launch_bounds__(NTHR, 1) moe_r3_fe_kernel(const Args a) {
  constexpr bool FE = FEM != 0;
  extern __shared__ __align__(1024) uint8_t dsm[];
  __shared__ SmemT<!FE> sm;
  int (*const wcp)[MAXE] = FE ? (int (*)[MAXE])dsm : (int (*)[MAXE])sm.wc;
  int (*const wprep)[MAXE] = FE ? (int (*)[MAXE])(dsm + 1024) : (int (*)[MAXE])sm.wpre;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, b = blockIdx.x;
  const int NP = a.NS / 2;
  const uint32_t ring = sa(dsm), rend = ring + NP * PAIRB;
  const uint32_t dbar = rend;
  const uint32_t rfull = dbar + NP * 8, rempty = rfull + 16, genbar = rempty + 16;
  const uint32_t slots = (genbar + 8 + 127) & ~127u;
  const uint32_t hdr = slots + 2 * SLOTB;
  const uint32_t gscbar = hdr + 8;
  const uint32_t ureg = ring + fe_uoff(a.NS), ubar = ureg + FE_UB;
  if (tid == 0) R3_STAMP(0);

  if constexpr (FEM == 3) {
    if (warp == NCW + 2 && lane == 0 && b < FE_NCTA && a.fe.on && !FE_NOU) {
      const uint8_t* us = a.fe.uw + (size_t)((b >> 3) * 6144 + ((b >> 1) & 3) * 1536) + (size_t)(32 * (b & 1)) * a.fe.ukb;
#pragma unroll 1
      for (int i = 0; i < 32; ++i)
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(us + (size_t)i * a.fe.ukb), "r"(1536) : "memory");
    }
  }

  if (warp == NCW + 3) {
    if (lane < NP) {
      mb_init(ring + lane * PAIRB + PTAIL, 1 + 32); mb_init(ring + lane * PAIRB + PTAIL + 8, NCW); mb_init(dbar + 8 * lane, 1);
    } else if (lane >= 8 && lane < 10) {
      mb_init(rfull + 8 * (lane - 8), NCW); mb_init(rempty + 8 * (lane - 8), 1);
    } else if (lane == 10) {
      mb_init(genbar, 1);
    } else if (lane == 11) {
      mb_init(gscbar, 1);
    } else if (lane == 12) {
      if (FE) mb_init(ubar, 1);
    } else if (lane == 13) {
      if (FEM == 3) { mb_init(ubar + 8, 1); if ((b & 1) == 0) mb_expect(ubar + 8, 137 * 4); }
      if (FEM == 4) { mb_init(ubar + 8, 1); if ((b & 1) == 0) mb_expect(ubar + 8, 136 * 4); }
    } else if (lane == 14) {
      if (FEM == 4) { mb_init(ubar + 16, 1); if (b < 2 * a.T) mb_expect(ubar + 16, 8 * 4); }
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const bool early = a.rw != nullptr;
  if (!early) asm volatile("griddepcontrol.wait;" ::: "memory");
  if (!early && tid == 0) R3_STAMP(25);
  unsigned g0 = 0;
  if (!early && tid == (NCW + 3) * 32) g0 = atomicAdd(&a.ctl->start, 1u);
  if (!early && warp >= NCW + 2) {
    const int nbytes = a.T * H * 2, per = (nbytes + NCTA - 1) / NCTA;
    for (int o = b * per + (tid - (NCW + 2) * 32) * 128; o < min(nbytes, (b + 1) * per); o += 64 * 128)
      asm volatile("prefetch.global.L2 [%0];" :: "l"((const char*)a.x + o));
  }
  route<HOT>(a, sm, wcp, wprep);
  __syncthreads();
  if (tid == 0) R3_STAMP(1);

  const bool fe_pre = FE && FE_PRE && b < sm.ninst * U1;
  if (fe_pre && tid == NCW * 32) {
    const int i = b >> 7, u = b & 127;
    const uint8_t* src = a.w13w + ((size_t)sm.inst_e[i] * U1 + u) * JST * STAGE_W;
    const unsigned d = dsc(i, u, 0, false) | D_HALF;
    sts32(ring + PTAIL + 16, d); sts32(ring + PTAIL + 20, d);
    mb_arrive(dbar);
    mb_expect(ring + PTAIL, (uint32_t)STAGE_W);
    uint64_t pw;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                 :: "r"(ring), "l"(src), "r"((uint32_t)STAGE_W), "r"(ring + PTAIL), "l"(pw) : "memory");
    R3_STAMP(2);
  }
  const int NI = sm.ninst, nu1 = NI * U1, npc = NI * PIECES2;
  if (warp < NCW) {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 104;" ::: "memory");
    if (early) {
      asm volatile("griddepcontrol.wait;" ::: "memory");
      if (tid == 0) R3_STAMP(25);
    }
    const uint32_t ln = lane, tp = (uint32_t)warp * 32 + ln, gq = ln >> 2, t = ln & 3, hh = (ln >> 2) & 1;
    const uint32_t c0 = moe_dq::pin(ring + tp * 32 + 16 * hh), c1 = moe_dq::pin(ring + tp * 32 + 16 - 16 * hh);
    const uint32_t scw = moe_dq::pin(ring + 16384 + tp * 4);
    const uint32_t bbw = moe_dq::pin(ring + PB0 + gq * XS1 + (uint32_t)(warp >> 2) * 256 + 32 * t);
    const uint32_t bbt = moe_dq::pin(ring + PB0 + gq * XS2 + 32 * t);
    const bool leader = moe_dq::pin(ln) == 0;
    const uint32_t endo = (uint32_t)(NP * PAIRB);
    float acc[1][4] = {{0.f, 0.f, 0.f, 0.f}}, acc2[1][4] = {{0.f, 0.f, 0.f, 0.f}};
    float* gy = nullptr;
    uint32_t it = 0, so = 0, ph = 0;






    for (;;) {



      mb_wait(ring + so + PTAIL, ph);
      const unsigned d0 = lds32u(ring + so + PTAIL + 16), d1 = lds32u(ring + so + PTAIL + 20);




      if (d0 & D_STOP) break;
      if (NV_HOT && HOT && (d0 & D_NT2)) {
        const uint32_t bbh = bbt + gq * (uint32_t)(XSH - XS2) + (uint32_t)(warp >> 2) * 256 + STAGE_W - PB0;
        float h[4] = {0.f, 0.f, 0.f, 0.f}, h2[4] = {0.f, 0.f, 0.f, 0.f};
        unsigned e0 = d0, e1 = d1;
        for (;;) {
          if (!R3_DBG(1)) {
            if (e0 & D_G2) {
              moe_dq::stage_nt2<XS2>(moe_dq::lds128(c0 + so), moe_dq::lds128(c1 + so), moe_dq::lds32(scw + so), bbt + so,
                                     acc[0], acc2[0], h, h2);
              moe_dq::stage_nt2<XS2>(moe_dq::lds128(c0 + so + STAGE_W), moe_dq::lds128(c1 + so + STAGE_W),
                                     moe_dq::lds32(scw + so + STAGE_W), bbt + so + 256, acc[0], acc2[0], h, h2);
            } else {
              moe_dq::stage_nt2<XSH>(moe_dq::lds128(c0 + so), moe_dq::lds128(c1 + so), moe_dq::lds32(scw + so), bbh + so,
                                     acc[0], acc2[0], h, h2);
            }
          }
          __syncwarp();
          if (leader) mb_arrive(ring + so + PTAIL + 8);
          so += PAIRB;
          if (so == endo) { so = 0; ph ^= 1; }
          if (e1 & D_LAST) break;
          mb_wait(ring + so + PTAIL, ph);
          e0 = lds32u(ring + so + PTAIL + 16); e1 = lds32u(ring + so + PTAIL + 20);
        }
        if (CR && (e1 & D_G2)) {
          if (!gy) { mb_wait(gscbar, 0); gy = a.y + (size_t)(sm.gen & 1) * MAXP * H; }
          const int ii = d_i(e1), n = sm.inst_n[ii], pb = sm.inst_pb[ii], rb2 = d_u(e1);
          const float sc = sm.gsc2[sm.inst_e[ii]];
          const int rr = ln >> 2, t2 = ln & 3;
#pragma unroll
          for (int r = 0; r < 4; r++) {
            const int col = 2 * t2 + (r & 1);
            float* const yp = gy + (size_t)(pb + col) * H + 256 * rb2 + 16 * warp + rr + 8 * (r >> 1);
            asm volatile("red.global.add.f32 [%0], %1;" :: "l"(yp), "f"((acc[0][r] + acc2[0][r]) * sc) : "memory");
            if (col + 8 < n) asm volatile("red.global.add.f32 [%0], %1;" :: "l"(yp + 8 * H), "f"((h[r] + h2[r]) * sc) : "memory");
          }
        } else {
#pragma unroll
          for (int tt = 0; tt < 2; tt++) {
            const int s = it & 1;
            if (it >= 2) mb_wait(rempty + 8 * s, ((it >> 1) - 1) & 1);
            const float* const x0 = tt ? h : acc[0];
            const float* const x1 = tt ? h2 : acc2[0];
            sts4(slots + s * SLOTB + tp * 16, make_uint4(__float_as_uint(x0[0] + x1[0]), __float_as_uint(x0[1] + x1[1]),
                                                         __float_as_uint(x0[2] + x1[2]), __float_as_uint(x0[3] + x1[3])));
            if (tp == 0) sts32(hdr + 4 * s, tt ? (e1 | D_T1) : e1);
            __syncwarp();
            if (leader) mb_arrive(rfull + 8 * s);
            it++;
          }
        }
#pragma unroll
        for (int r = 0; r < 4; r++) { acc[0][r] = 0.f; acc2[0][r] = 0.f; }
        continue;
      }
      const bool g2 = d0 & D_G2;
      const uint32_t bb = (g2 ? bbt : bbw) + so, bs2 = g2 ? 256u : 1024u;
      if (!R3_DBG(1)) {
        moe_dq::stage<1, XS2>(moe_dq::lds128(c0 + so), moe_dq::lds128(c1 + so), moe_dq::lds32(scw + so), bb, acc, acc2);
        if (!(d0 & D_HALF))
          moe_dq::stage<1, XS2>(moe_dq::lds128(c0 + so + STAGE_W), moe_dq::lds128(c1 + so + STAGE_W),
                                moe_dq::lds32(scw + so + STAGE_W), bb + bs2, acc, acc2);
      }
      __syncwarp();
      if (leader) mb_arrive(ring + so + PTAIL + 8);
      so += PAIRB;
      if (so == endo) { so = 0; ph ^= 1; }
      if (CR && (d1 & D_LAST) && (d1 & D_G2)) {
        if (!gy) { mb_wait(gscbar, 0); gy = a.y + (size_t)(sm.gen & 1) * MAXP * H; }
        const int ii = d_i(d1), n = sm.inst_n[ii], pb = sm.inst_pb[ii], rb2 = d_u(d1);
        const float sc = sm.gsc2[sm.inst_e[ii]];
        const int rr = ln >> 2, t2 = ln & 3;
#pragma unroll
        for (int r = 0; r < 4; r++) {
          const int col = 2 * t2 + (r & 1);
          if (col < n)
            asm volatile("red.global.add.f32 [%0], %1;" :: "l"(gy + (size_t)(pb + col) * H + 256 * rb2 + 16 * warp + rr + 8 * (r >> 1)),
                         "f"((acc[0][r] + acc2[0][r]) * sc) : "memory");
        }
#pragma unroll
        for (int r = 0; r < 4; r++) { acc[0][r] = 0.f; acc2[0][r] = 0.f; }
      } else if (d1 & D_LAST) {
        const int s = it & 1;
        if (it >= 2) mb_wait(rempty + 8 * s, ((it >> 1) - 1) & 1);
        sts4(slots + s * SLOTB + tp * 16, make_uint4(__float_as_uint(acc[0][0] + acc2[0][0]), __float_as_uint(acc[0][1] + acc2[0][1]),
                                                     __float_as_uint(acc[0][2] + acc2[0][2]), __float_as_uint(acc[0][3] + acc2[0][3])));
        if (tp == 0) sts32(hdr + 4 * s, d1);
        __syncwarp();
        if (leader) mb_arrive(rfull + 8 * s);
#pragma unroll
        for (int r = 0; r < 4; r++) { acc[0][r] = 0.f; acc2[0][r] = 0.f; }
        it++;
      }
    }
    if (tp == 0) R3_STAMP(7);
































    {
      const int s = it & 1;
      if (it >= 2) mb_wait(rempty + 8 * s, ((it >> 1) - 1) & 1);
      if (tp == 0) sts32(hdr + 4 * s, D_STOP);
      __syncwarp();
      if (leader) mb_arrive(rfull + 8 * s);
    }
    if (b < FE_NCTA) fe_dispatch<FEM>(a, sm, dsm, ring, ureg, ubar, genbar, b, tid);
    return;
  } else {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 64;" ::: "memory");
    if (warp == NCW) {
      if (lane == 0) {
        uint32_t o = fe_pre ? (uint32_t)PAIRB : 0u, ph = 0, k = fe_pre ? 1u : 0u, pidx = fe_pre ? 1u : 0u;
        auto issue = [&](unsigned d0, unsigned d1, const uint8_t* src) {
          if (k >= (uint32_t)NP) mb_wait(ring + o + PTAIL + 8, ph ^ 1);
          sts32(ring + o + PTAIL + 16, d0); sts32(ring + o + PTAIL + 20, d1);
          mb_arrive(dbar + 8 * pidx);
          if (src) {
            const uint32_t nb = (d0 & D_HALF) ? STAGE_W : 2 * STAGE_W;
            mb_expect(ring + o + PTAIL, nb);
            if (DL_R3_POL) {
              uint64_t pw;
              asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
              asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                           :: "r"(ring + o), "l"(src), "r"(nb), "r"(ring + o + PTAIL), "l"(pw) : "memory");
            } else {
              bulk(ring + o, src, nb, ring + o + PTAIL);
            }
          } else {
            mb_arrive(ring + o + PTAIL);
          }
          if (k == 0) R3_STAMP(2);
          k++; o += PAIRB; pidx++;
          if (o == (uint32_t)(NP * PAIRB)) { o = 0; ph ^= 1; pidx = 0; }
        };

        const long long fe_toff = (long long)(b >> 3) * 6144;
























        unsigned c = 0xFFFFFFFFu;
        bool claimed = false;
        unsigned* ctr = nullptr;
        auto claim = [&]() -> unsigned {
          if (!ctr) { mb_wait(genbar, 0); ctr = &a.ctl->claim[sm.gen & 1]; }
          return atomicAdd(ctr, 1u);
        };
        for (int ku = b; ku < nu1; ku += NCTA) {
          const int i = ku >> 7, u = ku & 127;
          const uint8_t* src = a.w13w + ((size_t)sm.inst_e[i] * U1 + u) * JST * STAGE_W;
          const bool first = ku == b;
          if (NV_HOT && HOT && sm.inst_n[i] > 8) {
            for (int j0 = 0; j0 < JST; j0++) {
              const unsigned d = dsc(i, u, j0, false) | D_HALF | D_NT2;
              issue(d, d | (j0 == JST - 1 ? D_LAST : 0u), src + (size_t)j0 * STAGE_W);
              if (!claimed && k >= (uint32_t)NP) { c = claim(); claimed = true; }
            }
            continue;
          }
          for (int j0 = 0; j0 < JST; j0 += 2) {
            if (first && j0 == 0) {
              const unsigned d = dsc(i, u, 0, false) | D_HALF;
              if (!fe_pre) issue(d, d, src);
              if (MOE_R3_HEAD_NS > 0) { const unsigned long long t0 = gtime(); while (gtime() - t0 < MOE_R3_HEAD_NS) {} }
              j0 = -1;
              continue;
            }
            const bool half = first && j0 == JST - 1, last = j0 + (half ? 1 : 2) == JST;
            const unsigned d = dsc(i, u, j0, false) | (half ? D_HALF : 0u);
            issue(d, d | (last ? D_LAST : 0u), src + (size_t)j0 * STAGE_W);
            if (!claimed && k >= (uint32_t)NP) { c = claim(); claimed = true; }
          }
        }
        R3_STAMP(4);
        const bool stat2 = R3_DBG(4);
        bool g2first = true;
        if (stat2) c = b;
        else if (!claimed) c = claim();



        const bool q4 = FEM != 3 && NI >= 4;
        const unsigned nA = q4 ? (unsigned)(NI - 2) * 64u : 0u, nB = q4 ? nA + 128u : 0u;
        const unsigned npcq = q4 ? nB + 256u : (unsigned)npc;
        while (c < npcq) {
          const unsigned cn = stat2 ? c + NCTA : claim();
          if (g2first) { R3_STAMP(8); g2first = false; }
          int i, kp0, rb2, np;
          if (!q4) { i = c >> 8; kp0 = (c >> 4) & 15; rb2 = c & 15; np = 1; }
          else if (c < nA) { i = c >> 6; kp0 = 4 * ((c >> 4) & 3); rb2 = c & 15; np = 4; }
          else if (c < nB) { const unsigned c2 = c - nA; i = NI - 2; kp0 = 2 * ((c2 >> 4) & 7); rb2 = c2 & 15; np = 2; }
          else { const unsigned c2 = c - nB; i = NI - 1; kp0 = (c2 >> 4) & 15; rb2 = c2 & 15; np = 1; }
          const uint8_t* src = a.w2t + (((size_t)sm.inst_e[i] * RB2 + rb2) * KS2 + 2 * kp0) * STAGE_W;
#pragma unroll 1
          for (int q = 0; q < np; q++) {
            const unsigned d = dsc(i, rb2, kp0 + q, true) | ((NV_HOT && HOT && sm.inst_n[i] > 8) ? D_NT2 : 0u);
            issue(d, q == np - 1 ? (d | D_LAST) : d, src + (size_t)(2 * q) * STAGE_W);
          }
          c = cn;
        }











        R3_STAMP(5);

        if constexpr (FE) {
          if (FE_NOU && b < FE_NCTA && a.fe.on) mb_arrive(ubar);
          else if (b < FE_NCTA && a.fe.on) {
            mb_expect(ubar, (uint32_t)FE_UB);
            uint64_t pw;
            asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
            if constexpr (FEM >= 3) {
              const uint8_t* us = a.fe.uw + (size_t)((b >> 3) * 6144 + ((b >> 1) & 3) * 1536) + (size_t)(32 * (b & 1)) * a.fe.ukb;
#pragma unroll 1
              for (int i = 0; i < 32; ++i)
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                             :: "r"(ureg + i * 1536), "l"(us + (size_t)i * a.fe.ukb), "r"(1536), "r"(ubar), "l"(pw) : "memory");
            } else {
              const uint8_t* us = a.fe.uw + fe_toff + (size_t)(8 * (b & 7)) * a.fe.ukb;
#pragma unroll 1
              for (int i = 0; i < 8; ++i)
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                             :: "r"(ureg + i * 6144), "l"(us + (size_t)i * a.fe.ukb), "r"(6144), "r"(ubar), "l"(pw) : "memory");
            }
          }
        }

        issue(D_STOP, D_STOP, nullptr);
        issue(D_STOP, D_STOP, nullptr);
      }
    } else if (warp == NCW + 1 || warp == NCW + 2) {
      const int q = warp - NCW - 1;
      if (early) asm volatile("griddepcontrol.wait;" ::: "memory");
      uint32_t pidx = q, ph = 0;
      const unsigned* inter_c = nullptr;
      for (;;) {
        const uint32_t o = ring + pidx * PAIRB;
        mb_wait(dbar + 8 * pidx, ph);
        if (q == 0 && pidx == 0 && ph == 0 && lane == 0) R3_STAMP(19);
        const unsigned d = lds32u(o + PTAIL + 16);
        if (d & D_STOP) { mb_arrive(o + PTAIL); break; }
        const int i = d_i(d), n = sm.inst_n[i], pb = sm.inst_pb[i];
        if (!(d & D_G2)) {
          if (lane == 0) {
            const int nb = R3_DBG(2) ? 0 : n, j0 = d_jp(d);
            const uint32_t by = (d & D_HALF) ? 1024u : 2048u;
            mb_expect(o + PTAIL, (uint32_t)nb * by);
            const uint32_t bdst = (NV_HOT && HOT && (d & D_NT2)) ? o + STAGE_W : o + PB0, bstr = (NV_HOT && HOT && (d & D_NT2)) ? XSH : XS1;
            for (int nn = 0; nn < nb; nn++)
              bulk(bdst + nn * bstr, a.x + (size_t)sm.pair_tok[pb + nn] * H + 512 * j0, by, o + PTAIL);
          } else {
            mb_arrive(o + PTAIL);
          }
        } else {
          const int nr = R3_DBG(2) ? 0 : n;
          if (!inter_c) { mb_wait(genbar, 0); inter_c = a.inter + (size_t)(sm.gen & 1) * MAXP * (H / 2); }
          const unsigned* src0 = inter_c + (size_t)pb * (H / 2) + 128 * d_jp(d) + 4 * lane;
          for (int h8 = 0; h8 < (HOT ? nr : 1); h8 += 8) {
          uint4 v[8];
#pragma unroll
          for (int r8 = 0; r8 < 8; r8++)
            if (h8 + r8 < nr) v[r8] = ld_strong4(src0 + (size_t)(h8 + r8) * (H / 2));
#pragma unroll
          for (int r8 = 0; r8 < 8; r8++)
            if (h8 + r8 < nr) {

              if (!(NV_HOT_MUT == 1 && (d & D_NT2)))
              while (v[r8].x == SENT || v[r8].y == SENT || v[r8].z == SENT || v[r8].w == SENT) v[r8] = ld_strong4(src0 + (size_t)(h8 + r8) * (H / 2));

              sts4(o + PB0 + (h8 + r8) * XS2 + 16 * lane, v[r8]);
            }
          }
          mb_arrive(o + PTAIL);
        }
        pidx += 2;
        if (pidx >= (uint32_t)NP) { pidx -= NP; ph ^= 1; }
      }
    } else {
      if (early) {

        asm volatile("griddepcontrol.wait;" ::: "memory");

        if (lane == 0) g0 = atomicAdd(&a.ctl->start, 1u);
      }
      const unsigned gen = __shfl_sync(0xffffffffu, g0, 0) / NCTA + 1;
      if (lane == 0) {
        sm.gen = gen;

        if (b == 0) a.ctl->claim[(gen & 1) ^ 1] = 0;

        mb_arrive(genbar);
        R3_STAMP(22);
      }
      for (int k = lane; k < 2 * MAXE; k += 32) {
        const int e = k & (MAXE - 1);
        (k < MAXE ? sm.gsc1 : sm.gsc2)[e] = e < a.E ? (k < MAXE ? a.gs13 : a.gs2)[e] * 256.f : 0.f;
      }
      __syncwarp();
      if (lane == 0) mb_arrive(gscbar);
      if (a.ctab && b == 0 && !TS_CTAB_LATE_US) {



        const unsigned long long tg = (unsigned long long)(*(volatile const unsigned*)a.rgen) << 32;
        for (int i = lane; i < a.T * TOPK; i += 32) {
          const int pr = sm.slot_pair[i];
          const unsigned o = pr >= 0 ? (unsigned)((gen & 1) * MAXP * H + (unsigned)pr * H) : 0xFFFFFFFFu;
          const unsigned wv = pr >= 0 ? __float_as_uint(sm.pair_w[pr]) : 0u;
          asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" :: "l"(a.ctab + i), "l"(tg | o) : "memory");
          asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" :: "l"(a.ctab + 256 + i), "l"(tg | wv) : "memory");
        }
      }



      if (a.rsp) {
        const unsigned rg = *(volatile const unsigned*)a.rgen;
        for (int t = lane; t < a.T; t += 32) {
          float tot = 0.f;
          unsigned long long w[8];
#pragma unroll
          for (int r = 0; r < 8; ++r)
            asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(w[r]) : "l"(a.rsp + t * 8 + r) : "memory");
#pragma unroll
          for (int r = 0; r < 8; ++r) {

            while ((unsigned)(w[r] >> 32) != rg) {
              __nanosleep(64);
              asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(w[r]) : "l"(a.rsp + t * 8 + r) : "memory");
            }

            tot += __uint_as_float((unsigned)w[r]);
          }
          sm.rtok[t] = rsqrtf(tot * (1.0f / 4096) + 1e-5f);
        }
      } else {
        for (int t = lane; t < a.T; t += 32) sm.rtok[t] = 1.f;
      }
      __syncwarp();
      unsigned* const inter_c = a.inter + (size_t)(gen & 1) * MAXP * (H / 2);
      float* const y_c = a.y + (size_t)(gen & 1) * MAXP * H;
      bool reset_done = false, hdl = false;
      bool fe_g2d = false;
      auto reset_prev = [&]() {
        const unsigned par = (gen & 1) ^ 1;
        const int pp = (int)*(volatile unsigned*)&a.ctl->Pprev[par];
        uint4* base = (uint4*)(a.inter + (size_t)par * MAXP * (H / 2));
        const uint4 sv = make_uint4(SENT, SENT, SENT, SENT);

        for (int r = b; r < pp; r += NCTA)
          for (int c = lane; c < H / 8; c += 32) base[(size_t)r * (H / 8) + c] = sv;


        float4* const yo = (float4*)(a.y + (size_t)par * MAXP * H);
        for (int r = b; r < pp; r += NCTA)
          for (int c = lane; c < H / 4; c += 32) yo[(size_t)r * (H / 4) + c] = make_float4(0.f, 0.f, 0.f, 0.f);

        reset_done = true;
      };
      for (uint32_t it = 0;; it++) {
        const int s = it & 1;
        mb_wait(rfull + 8 * s, (it >> 1) & 1);
        const unsigned d = lds32u(hdr + 4 * s);
        if (d & D_STOP) { if (!reset_done) reset_prev(); break; }
        const int i = d_i(d), e = sm.inst_e[i];
        int n = sm.inst_n[i], pb = sm.inst_pb[i];
        if (NV_HOT && HOT) { if (d & D_T1) { n -= 8; pb += 8; } else n = min(n, 8); }
        if (NV_HOT && HOT && NV_HOT_DELAY_US > 0 && b == 7 && !(d & D_G2) && !(d & D_T1) && sm.inst_n[i] > 8 && !hdl) {
          hdl = true; const unsigned long long t0 = gtime(); while (gtime() - t0 < 1000ull * NV_HOT_DELAY_US) {}
        }
        const uint32_t sl = slots + s * SLOTB;
        if (!(d & D_G2)) {
          if (MOE_R3_DELAY_US > 0 && b == 7 && it == 0) {
            const unsigned long long t0 = gtime();
            while (gtime() - t0 < 1000ull * MOE_R3_DELAY_US) {}
          }
          const float sc = sm.gsc1[e];
          const int u = d_u(d);
          float sct[2];
#pragma unroll
          for (int h = 0; h < 2; h++) {
            const int col = 2 * (lane & 3) + h;
            sct[h] = col < n ? sc * sm.rtok[sm.pair_tok[pb + col]] : sc;
          }
#pragma unroll
          for (int tk = 0; tk < 2; tk++) {
            const int task = lane + 32 * tk, w_ = task >> 4, gp = (task >> 2) & 3, t2 = task & 3;
            float ge[2][2] = {{0.f, 0.f}, {0.f, 0.f}}, up[2][2] = {{0.f, 0.f}, {0.f, 0.f}};
#pragma unroll
            for (int g = 0; g < 4; g++)
#pragma unroll
              for (int ff = 0; ff < 2; ff++) {
                const float4 v = lds4f(sl + ((4 * g + w_) * 32 + 4 * (2 * gp + ff) + t2) * 16);
                ge[ff][0] += v.x; ge[ff][1] += v.y; up[ff][0] += v.z; up[ff][1] += v.w;
              }
            const int f = 32 * u + 8 * w_ + 2 * gp;
#pragma unroll
            for (int h = 0; h < 2; h++) {
              const int col = 2 * t2 + h;
              if (col < n) {
                const __nv_bfloat162 pk = __floats2bfloat162_rn(silu_mul(ge[0][h] * sct[h], up[0][h] * sct[h]),
                                                                silu_mul(ge[1][h] * sct[h], up[1][h] * sct[h]));
                st_strong(inter_c + (size_t)(pb + col) * (H / 2) + f / 2, *(const unsigned*)&pk);
              }
            }
          }
        } else {







          const float sc = sm.gsc2[e];
          const int rb2 = d_u(d);
          for (int task = lane; task < 64 * n; task += 32) {
            const int c = task >> 6, q = task & 63, w_ = q >> 2, r0 = 4 * (q & 3);
            const int comp = (r0 >= 8 ? 2 : 0) + (c & 1), rr0 = r0 & 7, t2 = c >> 1;
            const uint32_t base = sl + (w_ * 32 + 4 * rr0 + t2) * 16 + 4 * comp;
            const float v0 = lds1f(base), v1 = lds1f(base + 64), v2 = lds1f(base + 128), v3 = lds1f(base + 192);
            red_v4(y_c + (size_t)(pb + c) * H + 256 * rb2 + 4 * q, v0 * sc, v1 * sc, v2 * sc, v3 * sc);
          }
        }
        __syncwarp();
        if (lane == 0) mb_arrive(rempty + 8 * s);
        if (!reset_done) reset_prev();
      }
      if (lane == 0 && b == 0) a.ctl->Pprev[gen & 1] = (unsigned)sm.P;
      if (!a.ctab) __threadfence();
      __syncwarp();
      if (lane == 0) {
        R3_STAMP(9);
        atomicAdd(&a.ctl->done, 1u);
        R3_STAMP(3);
      }













    }
    return;
  }
}
inline size_t smem_bytes(int NS) { return (size_t)(NS / 2) * PAIRB + (NS / 2) * 8 + 32 + 8 + 128 + 2 * SLOTB + 16; }
inline cudaError_t init_workspace(void* ws, cudaStream_t s) {
  Workspace w = carve(ws);
  cudaError_t e = cudaMemsetAsync(w.ctl, 0, CTL_BYTES, s);
  if (e == cudaSuccess) e = cudaMemsetAsync(w.inter, 0xFF, 2 * (size_t)MAXP * H * 2, s);
  if (e == cudaSuccess) e = cudaMemsetAsync(w.y, 0, 2 * (size_t)MAXP * H * 4, s);
  return e;
}
inline cudaError_t launch(const __nv_bfloat16* x, const int* ids, const float* tw, int T, int local_start, int E,
                          const uint8_t* w13w, const uint8_t* w2t, const float* gs13, const float* gs2,
                          const __nv_bfloat16* post_w, __nv_bfloat16* out, void* ws, cudaStream_t stream, bool pdl,
                          int NS = 6, unsigned long long* stamps = nullptr, int dbg = 0,
                          const unsigned long long* rw = nullptr, const unsigned* rgen = nullptr, unsigned long long* ctab = nullptr,
                          bool rs2 = false,
                          const FeArgs* fe = nullptr) {
  if (T < 1 || T > MAXT || E > MAXE || (NS & 1) || NS < 4) return cudaErrorInvalidValue;
  if (rs2 && (!rgen || !rw)) return cudaErrorInvalidValue;
  Workspace w = carve(ws);
  Args a{x, ids, tw, T, local_start, E, w13w, w2t, gs13, gs2, post_w, out, w.ctl, w.inter, w.y, rw, rgen, ctab, NS,
         stamps, dbg, rs2 ? w.rsp : nullptr};
  const size_t smem = smem_bytes(NS);
  static size_t attr_set = 0;
  if (attr_set < smem) {
    for (auto k : {moe_r3_kernel<false, false>, moe_r3_kernel<true, false>, moe_r3_kernel<false, true>, moe_r3_kernel<true, true>}) {
      cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    }
    attr_set = smem;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(NCTA); cfg.blockDim = dim3(NTHR); cfg.dynamicSmemBytes = smem; cfg.stream = stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = pdl ? 1 : 0;
  if (fe && fe->on && T <= 8 && !ctab) {
    a.fe = *fe;
    const size_t fsm = (size_t)fe_uoff(NS) + FE_UB + 32;
    static size_t fe_attr = 0;
    if (fe_attr < fsm) {
      for (auto k : {moe_r3_fe_kernel<false, false, 1>, moe_r3_fe_kernel<false, false, 2>, moe_r3_fe_kernel<false, false, 3>, moe_r3_fe_kernel<false, false, 4>}) {
        cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fsm);
        cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      }
      fe_attr = fsm;
    }
    cfg.dynamicSmemBytes = fsm;
    cudaLaunchAttribute at2[2];
    if (FE_CL2) {
      at2[0] = at[0];
      at2[1].id = cudaLaunchAttributeClusterDimension;
      at2[1].val.clusterDim.x = 2; at2[1].val.clusterDim.y = 1; at2[1].val.clusterDim.z = 1;
      cfg.attrs = at2; cfg.numAttrs = pdl ? 2 : 1;
      if (!pdl) at2[0] = at2[1];
    }
    if (FE_PADONLY) {
      static bool pa = false;
      cfg.dynamicSmemBytes = fsm - 2048;
      if (!pa) { cudaFuncSetAttribute(moe_r3_kernel<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fsm - 2048); pa = true; }
      a.fe.on = 0;
      return cudaLaunchKernelEx(&cfg, moe_r3_kernel<false, false>, a);
    }
    if (FE_CL2 && T == 1) return cudaLaunchKernelEx(&cfg, moe_r3_fe_kernel<false, false, 3>, a);
    if (FE_CL2) return cudaLaunchKernelEx(&cfg, moe_r3_fe_kernel<false, false, 4>, a);
    return (FE_LIN && T == 1) ? cudaLaunchKernelEx(&cfg, moe_r3_fe_kernel<false, false, 1>, a) : cudaLaunchKernelEx(&cfg, moe_r3_fe_kernel<false, false, 2>, a);
  }
  const bool cr = ctab || (TS_CR_ALL && T >= TS_CR_MINT), hot = NV_HOT && T > 8;
  return cr ? (hot ? cudaLaunchKernelEx(&cfg, moe_r3_kernel<true, true>, a) : cudaLaunchKernelEx(&cfg, moe_r3_kernel<true, false>, a))
            : (hot ? cudaLaunchKernelEx(&cfg, moe_r3_kernel<false, true>, a) : cudaLaunchKernelEx(&cfg, moe_r3_kernel<false, false>, a));
}
}

namespace pam_moe {
template <int NT> struct WG;
template <> struct WG<2> {
  __device__ __forceinline__ static void mma(float (&d)[8], const uint32_t (&a)[4], uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WG<3> {
  __device__ __forceinline__ static void mma(float (&d)[12], const uint32_t (&a)[4], uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WG<4> {
  __device__ __forceinline__ static void mma(float (&d)[16], const uint32_t (&a)[4], uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WG<5> {
  __device__ __forceinline__ static void mma(float (&d)[20], const uint32_t (&a)[4], uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, {%20,%21,%22,%23}, %24, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WG<6> {
  __device__ __forceinline__ static void mma(float (&d)[24], const uint32_t (&a)[4], uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WG<7> {
  __device__ __forceinline__ static void mma(float (&d)[28], const uint32_t (&a)[4], uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27}, {%28,%29,%30,%31}, %32, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WG<8> {
  __device__ __forceinline__ static void mma(float (&d)[32], const uint32_t (&a)[4], uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WG<9> {
  __device__ __forceinline__ static void mma(float (&d)[36], const uint32_t (&a)[4], uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WG<10> {
  __device__ __forceinline__ static void mma(float (&d)[40], const uint32_t (&a)[4], uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39}, {%40,%41,%42,%43}, %44, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WG<11> {
  __device__ __forceinline__ static void mma(float (&d)[44], const uint32_t (&a)[4], uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n88k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43}, {%44,%45,%46,%47}, %48, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WG<12> {
  __device__ __forceinline__ static void mma(float (&d)[48], const uint32_t (&a)[4], uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, {%48,%49,%50,%51}, %52, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
}





#define PMOE_WATCHDOG 1


#define PMOE_RW_DELAY_US 0


#define PMOE_XE_DELAY_US 0


#define PMOE_DELAY_US 0


#define PMOE_HEAD_NS 300





#define PTAB_TB_DELAY_US 0





#define PMOE_TAILT 4


#define PMOE_ROT 1


#define PMOE_TAILS 4


#define PMOE_L2POL 1




namespace pam_moe {
constexpr int H = 4096, I = 4096, TOPK = 8, MAXE = 32, NCTA = 132, NCW = 16, NTHR = 640;

#define PMOE_TILEN 96

constexpr int MAXT = 264, MAXP = MAXT * TOPK, MAXTILE = 64, TILEN = PMOE_TILEN;
static_assert(TILEN % 8 == 0 && TILEN <= 96, "tile width: wgmma N <= 96 here (registers), B of one stage <= PBB");
constexpr int MAXR = MAXP + 7 * MAXTILE;
constexpr int STAGE_W = 18432, NKS = 32, ROWB = NKS * 256;

#define PM6_TRI 1


#define PM6_TRI_MUT 0


#define PMOE_PBB 32768


#define PMOE_CFENCE 0

constexpr int PB0 = 2 * STAGE_W, PBB = PMOE_PBB, PTAIL = PB0 + PBB, PAIRB = (PTAIL + 128 + 1023) / 1024 * 1024;
constexpr unsigned SENT = 0xFFFFFFFFu;
constexpr unsigned D_G2 = 1u << 16, D_LAST = 1u << 17, D_STOP = 1u << 18, D_SINGLE = 1u << 19, D_TRIPLE = 1u << 20;
constexpr uint32_t PB3 = 3 * STAGE_W;
__device__ __forceinline__ uint32_t d_nst(unsigned d) { return (d & D_SINGLE) ? 1u : (d & D_TRIPLE) ? 3u : 2u; }
__device__ __forceinline__ int d_t(unsigned d) { return d & 63; }
__device__ __forceinline__ int d_rb(unsigned d) { return (d >> 6) & 31; }
__device__ __forceinline__ int d_ks(unsigned d) { return (d >> 11) & 31; }
struct Ctl {
  unsigned gen; unsigned pad0[31];
  unsigned done; unsigned pad1[31];
  unsigned claim[2]; unsigned Rprev[2]; unsigned Pprev[2]; unsigned pad2[26];
};
constexpr size_t CTL_BYTES = ((sizeof(Ctl) + 255) / 256) * 256;
inline size_t workspace_bytes() { return CTL_BYTES + 4 * (size_t)MAXR * ROWB + 2 * (size_t)MAXP * H * 4 + (size_t)MAXT * 16; }
struct Workspace { Ctl* ctl; uint8_t* bt; uint8_t* inter; float* y; unsigned long long* rw; };
inline Workspace carve(void* base) {
  uint8_t* p = (uint8_t*)base; Workspace w;
  w.ctl = (Ctl*)p; p += CTL_BYTES;
  w.bt = p; p += 2 * (size_t)MAXR * ROWB;
  w.inter = p; p += 2 * (size_t)MAXR * ROWB;
  w.y = (float*)p; p += 2 * (size_t)MAXP * H * 4;
  w.rw = (unsigned long long*)p;
  return w;
}
struct Smem {
  int cnt[MAXE], off[MAXE + 1];
  int t_e[MAXTILE], t_pb[MAXTILE], t_n[MAXTILE], t_np[MAXTILE], t_brow[MAXTILE], ord[MAXTILE];
  int ngpre[MAXTILE + 1];
  int ptc[3 * MAXE];
  short pair_tok[MAXP - 6 * MAXE];
  short slot_pair[MAXP];
  float rs[2][16][8];
  float twc[2][8];
  float gsc1[MAXE], gsc2[MAXE];
  float cfp[2][8];
  short sl_p[8]; signed char sl_k2[8], sl_j[8]; int nsl;
  float xr[2];
  float rr2[16];
  int xs_brow[16], xs_np[16], xs_n[16];
  int ntiles, P, R;
  unsigned gen;
};
struct Args {
  const float* rp;
  const float* bias;
  const float* wexp;
  float multiplier, route_scale, eps;
  const int* local_start;
  int* ids;
  int T; int E;
  const uint8_t* w13; const uint8_t* w2; const float* gs13; const float* gs2; const __nv_bfloat16* post_w;
  __nv_bfloat16* out; Ctl* ctl; uint8_t* bt; uint8_t* inter; float* y;
  unsigned long long* rw;
  const unsigned* rctr; const unsigned* rgen;
  int NS;
  unsigned long long* stamps;
  int dbg;
  unsigned long long* ctab;
  float* rpz;
  int rp16;
};
__device__ __forceinline__ uint32_t sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mb_init(uint32_t b, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(c)); }
__device__ __forceinline__ void mb_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(b) : "memory"); }
__device__ __forceinline__ void mb_expect(uint32_t b, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(tx) : "memory");
}
__device__ __forceinline__ void mb_wait(uint32_t b, uint32_t par) {
  asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}\n"
               :: "r"(b), "r"(par) : "memory");
}
__device__ __forceinline__ void bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void bulk_pol(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ uint64_t pol_evict_first() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
__device__ __forceinline__ uint64_t pol_evict_last() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p; }
__device__ __forceinline__ void red4p(float* p, float a0, float a1, float a2, float a3, int on) {
  asm volatile("{\n.reg .pred q;\nsetp.ne.s32 q, %5, 0;\n@q red.global.add.v4.f32 [%0], {%1,%2,%3,%4};\n}"
               :: "l"(p), "f"(a0), "f"(a1), "f"(a2), "f"(a3), "r"(on) : "memory");
}
__device__ __forceinline__ void red4(float* p, float a0, float a1, float a2, float a3) {
  asm volatile("red.global.add.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(p), "f"(a0), "f"(a1), "f"(a2), "f"(a3) : "memory");
}
__device__ __forceinline__ uint4 ld_strong4(const void* p) {
  uint4 v;
  asm volatile("ld.relaxed.gpu.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_strong(void* p, unsigned v) {
  asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void st_strong4(void* p, uint4 v) {
  asm volatile("st.relaxed.gpu.global.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void st_relaxed_b64(unsigned long long* p, unsigned long long v) {
  asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ unsigned long long ld_relaxed_b64(const unsigned long long* p) {
  unsigned long long v; asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void sts4(uint32_t a, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void sts32(uint32_t a, unsigned v) { asm volatile("st.shared.u32 [%0], %1;" :: "r"(a), "r"(v) : "memory"); }
__device__ __forceinline__ unsigned lds32u(uint32_t a) { unsigned v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a) : "memory"); return v; }
__device__ __forceinline__ uint4 lds4u(uint32_t a) {
  uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory"); return v;
}
__device__ __forceinline__ unsigned max_u16x2(unsigned a, unsigned b) { unsigned d; asm("max.u16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
__device__ __forceinline__ bool has_sent(unsigned m) { return (m & 0xFFFFu) == 0xFFFFu || (m >> 16) == 0xFFFFu; }
__device__ __forceinline__ unsigned chunk_max(uint4 v) { return max_u16x2(max_u16x2(v.x, v.y), max_u16x2(v.z, v.w)); }
__device__ __forceinline__ void red1(float* p, float v) { asm volatile("red.global.add.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory"); }
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }






#define PM_STAMP(k) do {} while (0)
#define PM_DBG(bit) 0

__device__ __forceinline__ void watchdog(unsigned long long t0) {
  if (PMOE_WATCHDOG && gtime() - t0 > 2000000000ull) __trap();
}
__device__ __forceinline__ float silu_mul(float g, float u) {
  float e, r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(-1.4426950408889634f * g));
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.f + e));
  return g * r * u;
}
__device__ __forceinline__ size_t bt_off(int brow, int Np, int n, int k) {
  const int ks = k >> 7, kk = k & 127;
  const int sc = kk >> 6, t = (kk >> 4) & 3, sl = (kk >> 2) & 3, m = kk & 3;
  const int c = m >> 1, i = 2 * t + (m & 1);
  return ((size_t)brow * NKS + (size_t)ks * Np) * 256 + sc * Np * 128 + n * 128 + (((2 * sl + c) ^ (n & 7)) * 16) + i * 2;
}
__device__ __forceinline__ size_t sw_off(int Np, int nn, int S, int c) {
  return (size_t)(S >> 2) * Np * 128 + nn * 128 + (((2 * (S & 3) + c) ^ (nn & 7)) * 16);
}
__device__ __forceinline__ uint64_t wg_hi(uint32_t lo) { return (uint64_t)lo | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62); }
__device__ __forceinline__ uint32_t wg_lo(uint32_t saddr) { return ((saddr & 0x3FFFF) >> 4) | (1u << 16); }
__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr) {
  return (uint64_t)(((saddr & 0x3FFFF) >> 4) | ((128 >> 4) << 16)) | ((uint64_t)(2048 >> 4) << 32);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
__device__ __forceinline__ void wg_wait1() { asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory"); }
template <int K> __device__ __forceinline__ void fence_acc(float (&d)[K]) {
#pragma unroll
  for (int i = 0; i < K; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
template <int NT>
__device__ __forceinline__ void stage_wg(const uint4 q0, const uint4 q1, uint32_t sw, uint32_t bd, float (&acc)[4 * NT]) {
  uint32_t bs0, bs1;
  moe_dq::scales(sw, bs0, bs1);
#pragma unroll
  for (int sc = 0; sc < 2; sc++) {
    const uint4 q = sc ? q1 : q0;
    const uint32_t bs = sc ? bs1 : bs0;
    uint32_t r[4][4];
    moe_dq::deq_word(q.x, bs, r[0]); moe_dq::deq_word(q.y, bs, r[1]); moe_dq::deq_word(q.z, bs, r[2]); moe_dq::deq_word(q.w, bs, r[3]);
    wg_fence(); fence_acc(acc);
#pragma unroll
    for (int s = 0; s < 4; s++) WG<NT>::mma(acc, r[s], wg_hi(bd + (uint32_t)(sc * NT * 64 + s * 2)));
    wg_commit(); fence_acc(acc); wg_wait0(); fence_acc(acc);
  }
}
template <int NT>
__device__ __forceinline__ void pair_wg(const uint4 qa0, const uint4 qa1, uint32_t swa, uint32_t da,
                                        const uint4 qb0, const uint4 qb1, uint32_t swb, uint32_t db, float (&acc)[4 * NT]) {
  uint32_t s00, s01, s10, s11;
  moe_dq::scales(swa, s00, s01); moe_dq::scales(swb, s10, s11);
  uint32_t r0[4][4], r1[4][4];
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const uint4 q = k == 0 ? qa0 : k == 1 ? qa1 : k == 2 ? qb0 : qb1;
    const uint32_t bs = k == 0 ? s00 : k == 1 ? s01 : k == 2 ? s10 : s11;
    const uint32_t d = (k < 2 ? da : db) + (uint32_t)((k & 1) * NT * 64);
    uint32_t (&r)[4][4] = (k & 1) ? r1 : r0;
    if (k >= 2) wg_wait1();
    moe_dq::deq_word(q.x, bs, r[0]); moe_dq::deq_word(q.y, bs, r[1]); moe_dq::deq_word(q.z, bs, r[2]); moe_dq::deq_word(q.w, bs, r[3]);
    wg_fence(); fence_acc(acc);
#pragma unroll
    for (int s = 0; s < 4; s++) WG<NT>::mma(acc, r[s], wg_hi(d + (uint32_t)(s * 2)));
    wg_commit(); fence_acc(acc);
  }
  wg_wait0(); fence_acc(acc);
}
__device__ __forceinline__ void stage_ms(const uint4 q0, const uint4 q1, uint32_t sw, uint32_t bl, uint32_t blb, float (&acc)[4], float (&acc2)[4]) {
  uint32_t bs0, bs1;
  moe_dq::scales(sw, bs0, bs1);
#pragma unroll
  for (int sc = 0; sc < 2; sc++) {
    const uint4 q = sc ? q1 : q0;
    const uint32_t bs = sc ? bs1 : bs0;
    uint32_t r[4][4], b0[4], b1[4];
    moe_dq::deq_word(q.x, bs, r[0]); moe_dq::deq_word(q.y, bs, r[1]); moe_dq::deq_word(q.z, bs, r[2]); moe_dq::deq_word(q.w, bs, r[3]);
    ldsm_x4(bl + sc * 1024, b0);
    ldsm_x4(blb + sc * 1024, b1);
    moe_dq::mma(acc, r[0][0], r[0][1], r[0][2], r[0][3], b0[0], b0[1]);
    moe_dq::mma(acc2, r[1][0], r[1][1], r[1][2], r[1][3], b0[2], b0[3]);
    moe_dq::mma(acc, r[2][0], r[2][1], r[2][2], r[2][3], b1[0], b1[1]);
    moe_dq::mma(acc2, r[3][0], r[3][1], r[3][2], r[3][3], b1[2], b1[3]);
  }
}
__device__ __forceinline__ unsigned pm_mix_index(unsigned c, bool mix, unsigned nH, unsigned span) {
  if (!mix) return c;
  const unsigned hc = c < span ? c * nH / span : nH;
  const bool heavy = c < span && (c + 1) * nH / span > hc;
  return heavy ? hc : nH + (c - hc);
}
__device__ __forceinline__ void pm_early_issue(const Args& a, const Smem& sm, uint32_t ring, uint32_t dbar, uint32_t bbar,
                                               int tile, int rb, unsigned c) {
  const unsigned gen = sm.gen;
  const uint8_t* bt_c = a.bt + (size_t)(gen & 1) * MAXR * ROWB;
  const uint64_t polW = pol_evict_first(), polB = pol_evict_last();
  const uint32_t bstage = (uint32_t)sm.t_np[tile] * 256u;
  const uint8_t* bsrc = bt_c + (size_t)sm.t_brow[tile] * ROWB;
  const uint8_t* base = a.w13 + ((size_t)(sm.t_e[tile] * 32 + rb) * NKS) * STAGE_W;
  const int rot = PMOE_ROT ? (int)((c * 7u) & 30u) : 0;
  const unsigned dbase = (unsigned)tile | ((unsigned)rb << 6);
#pragma unroll
  for (int i = 0; i < 2; i++) {
    const int j = rot + i;
    const uint32_t o = (uint32_t)i * PAIRB;
    sts32(ring + o + PTAIL + 16, dbase | ((unsigned)j << 11) | D_SINGLE);
    mb_arrive(dbar + 8 * i);
    mb_expect(bbar + 8 * i, bstage);
    if (PMOE_L2POL) bulk_pol(ring + o + PB0, bsrc + (size_t)j * bstage, bstage, bbar + 8 * i, polB);
    else bulk(ring + o + PB0, bsrc + (size_t)j * bstage, bstage, bbar + 8 * i);
    mb_expect(ring + o + PTAIL, STAGE_W);
    if (PMOE_L2POL) bulk_pol(ring + o, base + (size_t)j * STAGE_W, STAGE_W, ring + o + PTAIL, polW);
    else bulk(ring + o, base + (size_t)j * STAGE_W, STAGE_W, ring + o + PTAIL);
  }
}

struct CLane { uint32_t c0, c1, scw, bl, blb; bool leader; };
struct Acct { long long cw, cb[9]; int items; };
template <int NT>
__device__ __forceinline__ void run_unit(const Args& a, Smem& sm, const CLane& L, uint32_t ring, uint32_t endo,
                                         uint32_t& o, uint32_t& ph, unsigned d, uint8_t* inter_c, float* y_c, Acct& ac) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  constexpr int NA = NT == 1 ? 4 : 4 * NT;
  float acc[NA], acc2[4];
#pragma unroll
  for (int i = 0; i < NA; i++) acc[i] = 0.f;
#pragma unroll
  for (int i = 0; i < 4; i++) acc2[i] = 0.f;
  const int tile = d_t(d), Np = 8 * NT;
  for (;;) {



    const bool single = d & D_SINGLE;
    const uint32_t so = o;
    const uint32_t bimg = ring + so + PB0;
    if (!PM_DBG(1)) {
      if constexpr (NT == 1) {
        const bool tri = d & D_TRIPLE;
        const uint32_t bso = so + (tri ? PB3 - PB0 : 0u);
        stage_ms(moe_dq::lds128(L.c0 + so), moe_dq::lds128(L.c1 + so), moe_dq::lds32(L.scw + so), L.bl + bso, L.blb + bso, acc, acc2);
        if (!single)
          stage_ms(moe_dq::lds128(L.c0 + so + STAGE_W), moe_dq::lds128(L.c1 + so + STAGE_W), moe_dq::lds32(L.scw + so + STAGE_W),
                   L.bl + bso + Np * 256, L.blb + bso + Np * 256, acc, acc2);
        if (tri)
          stage_ms(moe_dq::lds128(L.c0 + so + 2 * STAGE_W), moe_dq::lds128(L.c1 + so + 2 * STAGE_W),
                   moe_dq::lds32(L.scw + so + 2 * STAGE_W), L.bl + bso + 2 * Np * 256, L.blb + bso + 2 * Np * 256, acc, acc2);
      } else {
        if (NT > 8 || single) {
          stage_wg<NT>(moe_dq::lds128(L.c0 + so), moe_dq::lds128(L.c1 + so), moe_dq::lds32(L.scw + so), wg_lo(bimg), acc);
        } else if constexpr (NT <= 8) {
          pair_wg<NT>(moe_dq::lds128(L.c0 + so), moe_dq::lds128(L.c1 + so), moe_dq::lds32(L.scw + so), wg_lo(bimg),
                      moe_dq::lds128(L.c0 + so + STAGE_W), moe_dq::lds128(L.c1 + so + STAGE_W), moe_dq::lds32(L.scw + so + STAGE_W),
                      wg_lo(bimg + Np * 256), acc);
        }
      }
    }
    __syncwarp();
    if (L.leader) mb_arrive(ring + so + PTAIL + 8);



    o += PAIRB;
    if (o == endo) { o = 0; ph ^= 1; }
    if (d & D_LAST) break;
    o = __shfl_sync(0xffffffffu, o, 0);



    mb_wait(ring + o + PTAIL, ph);



    if (PMOE_CFENCE) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    d = lds32u(ring + o + PTAIL + 16);
  }
  if constexpr (NT == 1) {
#pragma unroll
    for (int i = 0; i < 4; i++) acc[i] += acc2[i];
  }
  const long long ce0 = clock64();
  const int e = sm.t_e[tile], rb = d_rb(d);
  if (!(d & D_G2)) {
    if (PMOE_DELAY_US > 0 && blockIdx.x == 7) {
      if (tid == 0) { const unsigned long long t0 = gtime(); while (gtime() - t0 < 1000ull * PMOE_DELAY_US) {} }
      asm volatile("bar.sync 3, 512;" ::: "memory");
    }
    const float sc = sm.gsc1[e];
    const int brow = sm.t_brow[tile], f = 128 * rb + 8 * warp + g, fe = f & ~1;
    const bool odd = g & 1;
    uint8_t* const g1p = inter_c + bt_off(brow, Np, 2 * t + (odd ? 1 : 0), fe);
#pragma unroll
    for (int j = 0; j < NT; j++) {
      const float v0 = silu_mul(acc[4 * j + 0] * sc, acc[4 * j + 2] * sc), v1 = silu_mul(acc[4 * j + 1] * sc, acc[4 * j + 3] * sc);
      const float x = __shfl_xor_sync(0xffffffffu, odd ? v0 : v1, 4);
      const __nv_bfloat162 pk = odd ? __floats2bfloat162_rn(x, v1) : __floats2bfloat162_rn(v0, x);
      st_strong(g1p + 1024 * j, *(const unsigned*)&pk);
    }
  } else {
    const float sc = sm.gsc2[e];
    const int nreal = sm.t_n[tile], pb = sm.t_pb[tile], s4 = g & 3;
    const int row = 256 * rb + 16 * warp + 4 * (g >> 2) + 8 * (s4 >> 1);
    const int tok0 = 2 * t + (s4 & 1);
    float* const g2p = y_c + (size_t)(pb + tok0) * H + row;
    if (!PM_DBG(8))
#pragma unroll
    for (int j = 0; j < NT; j++) {
      float v[4] = {acc[4 * j + 0] * sc, acc[4 * j + 1] * sc, acc[4 * j + 2] * sc, acc[4 * j + 3] * sc};
      float o4[4];
      {
        const bool b0 = s4 & 1, b1 = s4 & 2;
        float r_, s_;
        s_ = b0 ? v[0] : v[1]; r_ = __shfl_xor_sync(0xffffffffu, s_, 4); v[0] = b0 ? r_ : v[0]; v[1] = b0 ? v[1] : r_;
        s_ = b0 ? v[2] : v[3]; r_ = __shfl_xor_sync(0xffffffffu, s_, 4); v[2] = b0 ? r_ : v[2]; v[3] = b0 ? v[3] : r_;
        s_ = b1 ? v[0] : v[2]; r_ = __shfl_xor_sync(0xffffffffu, s_, 8); o4[0] = b1 ? r_ : v[0]; o4[2] = b1 ? v[2] : r_;
        s_ = b1 ? v[1] : v[3]; r_ = __shfl_xor_sync(0xffffffffu, s_, 8); o4[1] = b1 ? r_ : v[1]; o4[3] = b1 ? v[3] : r_;
      }
      red4p(g2p + (size_t)(8 * j) * H, o4[0], o4[1], o4[2], o4[3], tok0 + 8 * j < nreal);
    }
  }
  ac.cb[0] += clock64() - ce0;
}
template <int TAILK> __global__ void __launch_bounds__(NTHR, 1) pam_moe_kernel(const Args a) {
  extern __shared__ __align__(1024) uint8_t dsm[];
  __shared__ Smem sm;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, b = blockIdx.x;
  const int NP = a.NS / 2;
  const uint32_t ring = sa(dsm), endo = (uint32_t)(NP * PAIRB);
  const uint32_t dbar = ring + endo, bbar = dbar + NP * 8;
  const uint32_t gobar = bbar + NP * 8;
  const uint32_t rbar = gobar + 8;
  const uint32_t w0bar = rbar + 16;
  if (tid == 0) PM_STAMP(0);
  if (tid < 3 * MAXE) sm.ptc[tid] = 0;
  if (warp == NCW + 3) {
    if (lane < NP) {
      mb_init(ring + lane * PAIRB + PTAIL, 1 + 32); mb_init(ring + lane * PAIRB + PTAIL + 8, NCW);
      mb_init(dbar + 8 * lane, 1); mb_init(bbar + 8 * lane, 1);
    }
    if (lane == 31) mb_init(gobar, 1);
    if (lane == 30) { mb_init(rbar, 1); mb_init(rbar + 8, 1); mb_init(w0bar, 1); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  const int ls = *a.local_start;
  const int ge = tid & 255;
  const float bias_e = __ldg(a.bias + ge);
  float wx[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) wx[i] = __ldg(a.wexp + (i >> 2) * 1024 + ge * 4 + (i & 3));
  if (tid < 2 * MAXE) {
    const int e = tid & (MAXE - 1);
    const float* gp = tid < MAXE ? a.gs13 : a.gs2;
    (tid < MAXE ? sm.gsc1 : sm.gsc2)[e] = e < a.E ? __ldg(gp + e) * 256.f : 0.f;
  }
  const bool early = a.rctr != nullptr;

  if (early) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (!early) asm volatile("griddepcontrol.wait;" ::: "memory");
  if (!early) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");




  if (tid == 0) PM_STAMP(29);
  if (tid == 0) {
    sm.gen = *(volatile unsigned*)&a.ctl->gen;
    if (early) {
      const unsigned target = 1024u * *(volatile const unsigned*)a.rgen;
      unsigned v;
      asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(a.rctr) : "memory");

      const unsigned long long tc0 = gtime();
      while ((int)(v - target) < 0) {
        __nanosleep(128);
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(a.rctr) : "memory");
        watchdog(tc0);
      }

      PM_STAMP(28);
    }
  }
  __syncthreads();
  const unsigned gen0 = sm.gen;
  float* const rsc = (float*)dsm + 8192;
  float* const rsb = rsc + 512;
  float* const rred = rsb + 512;
  __nv_bfloat16* const xst = (__nv_bfloat16*)(dsm + 49152);
  {
    const int g = tid >> 8, t = b + NCTA * g;
    const bool own = g < 2 && t < a.T;
    float pv[16];
    if (own) {
      const float* row = a.rp + (size_t)t * 4608;
      float hv, lv;
      if (early) {
        asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];" : "=f"(hv) : "l"(row + ge));
        asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];" : "=f"(lv) : "l"(row + 256 + ge));
      } else {
        hv = row[ge]; lv = row[256 + ge];
      }
      const float logit = hv + lv;
      const float sc = 1.0f / (1.0f + expf(-logit * a.multiplier));
      rsc[256 * g + ge] = sc;
      rsb[256 * g + ge] = sc + bias_e;
    }
    if (own && !early) {
      const float* row = a.rp + (size_t)t * 4608;
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float4 q;
        if (a.rp16) {
          const uint2 u = *reinterpret_cast<const uint2*>(reinterpret_cast<const __nv_bfloat16*>(row + 512) + i * 1024 + ge * 4);
          const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
          const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
          q = make_float4(lo.x, lo.y, hi.x, hi.y);
        } else {
          q = *reinterpret_cast<const float4*>(row + 512 + i * 1024 + ge * 4);
        }
        pv[4 * i] = q.x; pv[4 * i + 1] = q.y; pv[4 * i + 2] = q.z; pv[4 * i + 3] = q.w;
        ss += q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
      if (lane == 0) rred[8 * g + (warp & 7)] = ss;
    }
    __syncthreads();
    float r = 0.f;
    if (own && !early) {
      float tsum = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) tsum += rred[8 * g + i];
      r = rsqrtf(tsum * (1.0f / 4096) + 1e-5f);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int c = i * 1024 + ge * 4;
        *reinterpret_cast<__nv_bfloat162*>(xst + 4096 * g + c) = __floats2bfloat162_rn(pv[4 * i] * r * wx[4 * i], pv[4 * i + 1] * r * wx[4 * i + 1]);
        *reinterpret_cast<__nv_bfloat162*>(xst + 4096 * g + c + 2) =
            __floats2bfloat162_rn(pv[4 * i + 2] * r * wx[4 * i + 2], pv[4 * i + 3] * r * wx[4 * i + 3]);
      }
    }
    if (own && (warp & 7) == 0) {
      float v[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = rsb[256 * g + lane + 32 * i];
      float tot = 0.f;
      int my = 0;
#pragma unroll 1
      for (int k = 0; k < 8; ++k) {
        float bv = v[0]; int bi = 0;
#pragma unroll
        for (int i = 1; i < 8; ++i) if (v[i] > bv) { bv = v[i]; bi = i; }
        const unsigned u = __float_as_uint(bv), key = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
        const unsigned kmax = __reduce_max_sync(0xffffffffu, key);
        const int bidx = __reduce_min_sync(0xffffffffu, key == kmax ? lane + 32 * bi : 0x7fffffff);
        {
          const int hl = (bidx & 31) == lane ? (bidx >> 5) : -1;
#pragma unroll
          for (int i = 0; i < 8; ++i) v[i] = i == hl ? -INFINITY : v[i];
        }
        tot += rsc[256 * g + bidx];
        if (lane == k) my = bidx;
      }
      if (lane < 8) {
        a.ids[t * 8 + lane] = my;
        sm.twc[g][lane] = rsc[256 * g + my] / (tot + a.eps) * a.route_scale;
      }
      unsigned pk = (unsigned)(my & 255) << (8 * (lane & 3));
      pk |= __shfl_xor_sync(0xffffffffu, pk, 1);
      pk |= __shfl_xor_sync(0xffffffffu, pk, 2);
      if (PMOE_RW_DELAY_US > 0 && b == 5) { const unsigned long long t0 = gtime(); while (gtime() - t0 < 1000ull * PMOE_RW_DELAY_US) {} }
      if (lane == 0 || lane == 4)
        st_relaxed_b64(a.rw + 2 * t + (lane >> 2), ((unsigned long long)gen0 << 32) | pk);
    }
  }
  if (tid == 0) PM_STAMP(32);
  if (!early) __syncthreads();
  unsigned xw[2][4];
  if (!early) {
    const int q = tid & 511, ks = q >> 4, S = (q >> 1) & 7, c = q & 1;
    const int k0 = 128 * ks + 64 * (S >> 2) + 4 * (S & 3) + 2 * c;
#pragma unroll
    for (int g = 0; g < 2; g++)
#pragma unroll
      for (int tt = 0; tt < 4; tt++) {
        unsigned w = *(const unsigned*)(xst + 4096 * g + k0 + 16 * tt);
        if ((w & 0xFFFFu) == 0xFFFFu) w ^= 1u;
        if ((w >> 16) == 0xFFFFu) w ^= 0x10000u;
        xw[g][tt] = w;
      }
  }
  {
    const int n8 = a.T * TOPK, R0 = b >> 2, R1 = (b + NCTA) >> 2;
    const unsigned lt = (1u << lane) - 1;
    unsigned long long v[4];
#pragma unroll
    for (int r = 0; r < 4; r++) { const int e = tid + NTHR * r; if (e < n8) v[r] = ld_relaxed_b64(a.rw + (e >> 2)); }
#pragma unroll
    for (int r = 0; r < 4; r++) {
      if (NTHR * r + 32 * warp >= n8) break;
      const int e = tid + NTHR * r;
      int l = -1;
      if (e < n8) {
        unsigned long long w = v[r];

        if ((unsigned)(w >> 32) != gen0) {
          const unsigned long long tw0 = gtime();
          do { __nanosleep(64); w = ld_relaxed_b64(a.rw + (e >> 2)); watchdog(tw0); } while ((unsigned)(w >> 32) != gen0);
        }

        l = ((int)((w >> (8 * (e & 3))) & 255u) - ls) & 255;
        if (l >= a.E) l = -1;
      }
      const unsigned m = __match_any_sync(0xffffffffu, l);
      if (l >= 0 && (m & lt) == 0) {
        const int row = warp + 20 * r, cn = __popc(m);
        atomicAdd(&sm.ptc[l], cn);
        if (row < R0) atomicAdd(&sm.ptc[MAXE + l], cn);
        if (row < R1) atomicAdd(&sm.ptc[2 * MAXE + l], cn);
      }
      const int te = e >> 3;
      if (te == b || te == b + NCTA) { const int k = (te == b ? 0 : 8) + (e & 7); sm.xs_n[k] = l; sm.xs_np[k] = __popc(m & lt); }
    }
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  if (tid == 0) PM_STAMP(33);
  const bool eiok = NP >= 3;
  if (warp == 10 || warp == 11) {
    const unsigned F = 0xffffffffu, lt = (1u << lane) - 1;
    const unsigned rg = a.ctab && lane < 16 ? *(volatile const unsigned*)a.rgen : 0u;
    const int c = sm.ptc[lane], pr0 = sm.ptc[MAXE + lane], pr1 = sm.ptc[2 * MAXE + lane];
    sm.cnt[lane] = c;
    const int ntl = (c + TILEN - 1) / TILEN, q = ntl ? (c + ntl - 1) / ntl : 0, q8 = (q + 7) & ~7;
    const int S = ntl ? (ntl - 1) * q8 + ((c - (ntl - 1) * q + 7) & ~7) : 0;
    const unsigned pk = (unsigned)c | ((unsigned)ntl << 12) | ((unsigned)S << 19);
    unsigned incl = pk;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const unsigned v = __shfl_up_sync(F, incl, o); if (lane >= o) incl += v; }
    const unsigned ex = incl - pk, tot = __shfl_sync(F, incl, 31);
    const int off = (int)(ex & 4095u), tb = (int)((ex >> 12) & 127u), bb = (int)(ex >> 19), ntiles = (int)((tot >> 12) & 127u);
    if (warp == 10) {
    sm.off[lane] = off;
    for (int k = 0; k < ntl; k++) {
      const int nn = min(q, c - k * q);
      sm.t_e[tb + k] = lane; sm.t_pb[tb + k] = off + k * q; sm.t_n[tb + k] = nn; sm.t_np[tb + k] = (nn + 7) & ~7;
      sm.t_brow[tb + k] = bb + k * q8;
    }
    if (lane == 31) { sm.off[MAXE] = (int)(tot & 4095u); sm.P = (int)(tot & 4095u); sm.ntiles = ntiles; sm.R = (int)(tot >> 19); }
    }
    if (warp == 11) {
      if (PTAB_TB_DELAY_US > 0 && b == 7 && lane == 0) { const unsigned long long t0 = gtime(); while (gtime() - t0 < 1000ull * PTAB_TB_DELAY_US) {} }
      const int g = (lane >> 3) & 1, j = lane & 7, t = b + NCTA * g;
      const bool ok = lane < 16 && t < a.T;
      const int l = ok ? sm.xs_n[lane] : -1, ir = ok ? sm.xs_np[lane] : 0, ls_ = l >= 0 ? l : 0;
      const int s0 = __shfl_sync(F, pr0, ls_), s1 = __shfl_sync(F, pr1, ls_), offl = __shfl_sync(F, off, ls_);
      const int ql = __shfl_sync(F, q, ls_), q8l = __shfl_sync(F, q8, ls_), bbl = __shfl_sync(F, bb, ls_), cl = __shfl_sync(F, c, ls_);
      if (lane < 16) {
        int br = 0, np = 0, nn = -1;
        if (t < a.T) {
          int p = -1;
          if (l >= 0) {
            const int rk = (g ? s1 : s0) + ir;
            p = offl + rk;
            const int ntl_l = (cl + TILEN - 1) / TILEN;
            for (int kt = 0; kt < ntl_l; kt++)
              if (rk >= kt * ql && rk < kt * ql + min(ql, cl - kt * ql)) { nn = rk - kt * ql; br = bbl + kt * q8l; np = (min(ql, cl - kt * ql) + 7) & ~7; }
          }
          sm.slot_pair[t * TOPK + j] = (short)p;
        }
        sm.xs_brow[lane] = br; sm.xs_np[lane] = np; sm.xs_n[lane] = nn;



        if (a.ctab && t < a.T && !(TS_CTAB_LATE_US && b == 0)) {
          const unsigned long long tg = (unsigned long long)rg << 32;
          const int p = sm.slot_pair[t * TOPK + j];
          const unsigned o = p >= 0 ? (unsigned)((sm.gen & 1) * MAXP * H + (unsigned)p * H) : 0xFFFFFFFFu;
          const unsigned wv = p >= 0 ? __float_as_uint(sm.twc[g][j]) : 0u;
          asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" :: "l"(a.ctab + t * TOPK + j), "l"(tg | o) : "memory");
          asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" :: "l"(a.ctab + 256 + t * TOPK + j), "l"(tg | wv) : "memory");
        }
      }
    }
    if (lane == 0) PM_STAMP(24);
    if (warp == 10) {
    __syncwarp();
    const int nt0 = lane < ntiles ? sm.t_np[lane] >> 3 : 0, nt1 = lane + 32 < ntiles ? sm.t_np[lane + 32] >> 3 : 0;

    const int i0 = nt0 - 1, i1 = nt1 - 1;
    const unsigned h0 = nt0 ? 1u << (8 * (i0 & 3)) : 0u, h1 = nt1 ? 1u << (8 * (i1 & 3)) : 0u;
    const unsigned A0 = __reduce_add_sync(F, (nt0 && (i0 >> 2) == 0 ? h0 : 0u) + (nt1 && (i1 >> 2) == 0 ? h1 : 0u));
    const unsigned A1 = __reduce_add_sync(F, (nt0 && (i0 >> 2) == 1 ? h0 : 0u) + (nt1 && (i1 >> 2) == 1 ? h1 : 0u));
    const unsigned A2 = __reduce_add_sync(F, (nt0 && (i0 >> 2) == 2 ? h0 : 0u) + (nt1 && (i1 >> 2) == 2 ? h1 : 0u));
    const unsigned B0 = __reduce_add_sync(F, nt0 && (i0 >> 2) == 0 ? h0 : 0u), B1 = __reduce_add_sync(F, nt0 && (i0 >> 2) == 1 ? h0 : 0u),
                   B2 = __reduce_add_sync(F, nt0 && (i0 >> 2) == 2 ? h0 : 0u);
    const unsigned m0 = __match_any_sync(F, nt0), m1 = __match_any_sync(F, nt1);
    auto bsum = [](unsigned x) { return (int)((x * 0x01010101u) >> 24); };
    auto greater = [&](int i) {
      const int wi = i >> 2, bi = i & 3;
      const unsigned aw = wi == 0 ? A0 : wi == 1 ? A1 : A2;
      const int hi = wi == 0 ? bsum(A1) + bsum(A2) : wi == 1 ? bsum(A2) : 0;
      return hi + (bi == 3 ? 0 : bsum(aw >> (8 * (bi + 1))));
    };
    const int rk0 = nt0 ? greater(i0) + __popc(m0 & lt) : 0;
    const unsigned bw1 = (i1 >> 2) == 0 ? B0 : (i1 >> 2) == 1 ? B1 : B2;
    const int rk1 = nt1 ? greater(i1) + (int)((bw1 >> (8 * (i1 & 3))) & 255u) + __popc(m1 & lt) : 0;
    if (lane < ntiles) sm.ord[rk0] = lane;
    if (lane + 32 < ntiles) sm.ord[rk1] = lane + 32;
    }
  }



  __syncthreads();

  if (tid == 0) PM_STAMP(21);
  if (tid < NCW * 32 && !early) {
    const int q = tid, ks = q >> 4, S = (q >> 1) & 7, c = q & 1;
    if (PMOE_XE_DELAY_US > 0 && b == 9) {
      if (tid == 0) { const unsigned long long t0 = gtime(); while (gtime() - t0 < 1000ull * PMOE_XE_DELAY_US) {} }
      asm volatile("bar.sync 4, 512;" ::: "memory");
    }
    uint8_t* const bt0 = a.bt + (size_t)(gen0 & 1) * MAXR * ROWB;
#pragma unroll
    for (int g = 0; g < 2; g++) {
      if (b + NCTA * g >= a.T) break;
#pragma unroll 1
      for (int j = 0; j < TOPK; j++) {
        const int nn = sm.xs_n[8 * g + j];
        if (nn < 0) continue;
        const int Np = sm.xs_np[8 * g + j], br = sm.xs_brow[8 * g + j];
        st_strong4(bt0 + ((size_t)br * NKS + (size_t)ks * Np) * 256 + sw_off(Np, nn, S, c),
                   make_uint4(xw[g][0], xw[g][1], xw[g][2], xw[g][3]));
      }
    }
    if (b < sm.ntiles) {
      const int tl = b, Np = sm.t_np[tl], br = sm.t_brow[tl];
      for (int nn = sm.t_n[tl]; nn < Np; nn++)
        st_strong4(bt0 + ((size_t)br * NKS + (size_t)ks * Np) * 256 + sw_off(Np, nn, S, c),
                   make_uint4(0u, 0u, 0u, 0u));
    }
    if (tid == 0) PM_STAMP(17);
  }
  if (tid == 0) PM_STAMP(1);
  const unsigned gen = sm.gen;
  const int ntiles = sm.ntiles, U1 = 32 * ntiles, TT = min(PMOE_TAILT, ntiles), UB = 32 * (ntiles - TT);
  const int NW = U1 + UB + 128 * TT;
  uint8_t* const bt_c = a.bt + (size_t)(gen & 1) * MAXR * ROWB;
  uint8_t* const inter_c = a.inter + (size_t)(gen & 1) * MAXR * ROWB;
  float* const y_c = a.y + (size_t)(gen & 1) * MAXP * H;
  if (warp >= NCW) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 64;" ::: "memory");
    if (warp == NCW) {
      const unsigned nHw = __popc(__ballot_sync(0xffffffffu, lane < ntiles && sm.t_np[sm.ord[lane]] >= 16)) +
                           __popc(__ballot_sync(0xffffffffu, lane + 32 < ntiles && sm.t_np[sm.ord[lane + 32]] >= 16));
      if (lane == 0) {
        const bool ei = eiok && b < (unsigned)U1;
        uint32_t o = ei ? 2 * PAIRB : 0, ph = 0, k = ei ? 2 : 0, pidx = ei ? 2 : 0;
        if (o == endo) { o = 0; ph ^= 1; pidx = 0; }
        PM_STAMP(4);
        const uint64_t polW = pol_evict_first(), polB = pol_evict_last();



        const uint8_t* bsrc = nullptr;
        uint32_t bstage = 0;
        bool w0done = false;
        auto issue = [&](unsigned d, const uint8_t* src, const uint8_t* bs) {



          if (k >= (uint32_t)NP) mb_wait(ring + o + PTAIL + 8, ph ^ 1);



          sts32(ring + o + PTAIL + 16, d);
          mb_arrive(dbar + 8 * pidx);
          if (src) {
            const uint32_t ns = d_nst(d), bo = ns == 3 ? PB3 : (uint32_t)PB0;
            if (PM_DBG(2)) { mb_arrive(bbar + 8 * pidx); }
            else {
              const uint32_t bb = ns * bstage;
              mb_expect(bbar + 8 * pidx, bb);
              if (PMOE_L2POL) bulk_pol(ring + o + bo, bs, bb, bbar + 8 * pidx, polB);
              else bulk(ring + o + bo, bs, bb, bbar + 8 * pidx);
            }
            const uint32_t nb = ns * STAGE_W;
            mb_expect(ring + o + PTAIL, nb);
            if (PMOE_L2POL) bulk_pol(ring + o, src, nb, ring + o + PTAIL, polW);
            else bulk(ring + o, src, nb, ring + o + PTAIL);
          } else {
            mb_arrive(ring + o + PTAIL);
          }
          if (k == 0) PM_STAMP(2);
          if (!w0done && k + 1 == (uint32_t)NP) { mb_arrive(w0bar); w0done = true; }
          k++; o += PAIRB; pidx++;
          if (o == endo) { o = 0; ph ^= 1; pidx = 0; }
        };
        unsigned* const ctr = &a.ctl->claim[gen & 1];
        const bool mix = a.T >= 128;
        unsigned nHt = 0;
        if (mix) nHt = nHw;
        const unsigned nH1 = 32u * nHt, span1 = (unsigned)U1;
        const unsigned nH2 = 32u * min(nHt, (unsigned)(ntiles - TT)), span2 = max(nH2, (unsigned)UB);
        unsigned c = b, cn = 0;
        bool have_next = false;
        bool first = true;
        while (c < (unsigned)NW) {
          int tile, rb, ks0, nst;
          const uint8_t* base;
          bool g2;
          if (c < (unsigned)U1) {
            { const unsigned ix = pm_mix_index(c, mix, nH1, span1); tile = sm.ord[ix >> 5]; rb = ix & 31; }
            ks0 = 0; nst = NKS; g2 = false;
            base = a.w13 + ((size_t)(sm.t_e[tile] * 32 + rb) * NKS) * STAGE_W;
          } else if (c < (unsigned)(U1 + UB)) {
            const unsigned c2 = pm_mix_index(c - U1, mix, nH2, span2), r = c2 & 31;
            tile = sm.ord[c2 >> 5]; rb = r & 15; ks0 = 16 * (r >> 4); nst = 16; g2 = true;
            base = a.w2 + ((size_t)(sm.t_e[tile] * 16 + rb) * NKS + ks0) * STAGE_W;
          } else {
            const unsigned c2 = c - U1 - UB, r = c2 & 127;
            tile = sm.ord[ntiles - TT + (c2 >> 7)]; rb = r & 15; ks0 = 4 * (r >> 4); nst = 4; g2 = true;
            base = a.w2 + ((size_t)(sm.t_e[tile] * 16 + rb) * NKS + ks0) * STAGE_W;
          }
          const bool sing = sm.t_np[tile] * 512 > PBB;
          const unsigned dbase = (unsigned)tile | ((unsigned)rb << 6) | (g2 ? D_G2 : 0u);
          {
            const int Np = sm.t_np[tile];
            bstage = (uint32_t)Np * 256u;
            bsrc = (g2 ? inter_c : bt_c) + (size_t)sm.t_brow[tile] * ROWB + (size_t)ks0 * bstage;
          }
          const int rot = (PMOE_ROT && nst >= 16) ? (int)((c * 7u) & (unsigned)(nst - 2)) : 0;
          int done_st = 0;
          if (first && ei) { done_st = 2; first = false; }
          if (first) {
            issue(dbase | ((unsigned)(ks0 + rot) << 11) | D_SINGLE, base + (size_t)rot * STAGE_W, bsrc + (size_t)rot * bstage);
            if (PMOE_HEAD_NS > 0) { const unsigned long long t0 = gtime(); while (gtime() - t0 < PMOE_HEAD_NS) {} }
            const int j1 = rot + 1;
            issue(dbase | ((unsigned)(ks0 + j1) << 11) | D_SINGLE | (nst == 2 ? D_LAST : 0u), base + (size_t)j1 * STAGE_W,
                  bsrc + (size_t)j1 * bstage);
            done_st = 2;
            first = false;
          }
          const bool tri3 = PM6_TRI && sm.t_np[tile] == 8;
          while (done_st < nst) {
            const int j = (rot + done_st) & (nst - 1);
            const bool one = sing || j == nst - 1;
            const int step = one ? 1 : (tri3 ? min(3, min(nst - j, nst - done_st)) : 2);
            const unsigned dd = dbase | ((unsigned)(ks0 + j) << 11) | (step == 1 ? D_SINGLE : 0u) | (step == 3 ? D_TRIPLE : 0u) |
                                (done_st + step == nst ? D_LAST : 0u);
            issue(dd, base + (size_t)j * STAGE_W, bsrc + (size_t)j * bstage);
            if (!have_next) { cn = NCTA + atomicAdd(ctr, 1u); have_next = true; }
            done_st += step;
          }
          c = cn; have_next = false;
        }
        PM_STAMP(5);



        if (!w0done) { mb_arrive(w0bar); w0done = true; }
        issue(D_STOP, nullptr, nullptr);
        issue(D_STOP, nullptr, nullptr);
      }
    } else if (warp == NCW + 1 || warp == NCW + 2) {
      const int q = warp - NCW - 1;
      if (early) asm volatile("griddepcontrol.wait;" ::: "memory");
      uint32_t pidx = q, ph = 0, rph = 0;
      for (;;) {
        const uint32_t o = ring + pidx * PAIRB;
        mb_wait(dbar + 8 * pidx, ph);
        const unsigned d = lds32u(o + PTAIL + 16);
        if (d & D_STOP) { mb_arrive(o + PTAIL); break; }
        const int tile = d_t(d), Np = sm.t_np[tile];
        const uint32_t bytes = (PM6_TRI_MUT && (d & D_TRIPLE) ? 1u : d_nst(d)) * (uint32_t)Np * 256u, bo = (d & D_TRIPLE) ? PB3 : (uint32_t)PB0;
        const uint8_t* src = ((d & D_G2) ? inter_c : bt_c) + (size_t)sm.t_brow[tile] * ROWB + (size_t)d_ks(d) * Np * 256;
        mb_wait(bbar + 8 * pidx, ph);
        if (!PM_DBG(2)) {

          const int nch = bytes / 16;
          unsigned mx = 0;
          for (int ch = lane; ch < nch; ch += 32) mx = max_u16x2(mx, chunk_max(lds4u(o + bo + 16 * ch)));
          const unsigned long long tb0 = gtime();
          while (__any_sync(0xffffffffu, has_sent(mx))) {
            watchdog(tb0);
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if (lane == 0) { mb_expect(rbar + 8 * q, bytes); bulk(o + bo, src, bytes, rbar + 8 * q); }
            mb_wait(rbar + 8 * q, rph);
            rph ^= 1;
            mx = 0;
            for (int ch = lane; ch < nch; ch += 32) mx = max_u16x2(mx, chunk_max(lds4u(o + bo + 16 * ch)));
          }

          __syncwarp();
        }
        mb_arrive(o + PTAIL);
        pidx += 2;
        if (pidx >= (uint32_t)NP) { pidx -= NP; ph ^= 1; }
      }
    } else {
      if (eiok && b < U1) {
        const bool mix = 1 && a.T >= 128;
        const unsigned hv = __popc(__ballot_sync(0xffffffffu, lane < ntiles && sm.t_np[lane] >= 16)) +
                            __popc(__ballot_sync(0xffffffffu, lane + 32 < ntiles && sm.t_np[lane + 32] >= 16));
        const unsigned nH1 = mix ? 32u * hv : 0u;
        unsigned ix = b;
        if (mix) { const unsigned hc = ix * nH1 / (unsigned)U1; ix = (ix + 1) * nH1 / (unsigned)U1 > hc ? hc : nH1 + (ix - hc); }
        if (lane == 0) pm_early_issue(a, sm, ring, dbar, bbar, sm.ord[ix >> 5], (int)(ix & 31), b);
      }
      if (early) asm volatile("griddepcontrol.wait;" ::: "memory");
      const unsigned par = (gen & 1) ^ 1;

      if (lane == 0 && b == 0) a.ctl->claim[par] = 0;

      mb_wait(gobar, 0);
      const int rp = (int)*(volatile unsigned*)&a.ctl->Rprev[par], pp = (int)*(volatile unsigned*)&a.ctl->Pprev[par];

      {
        const uint4 sv = make_uint4(SENT, SENT, SENT, SENT);
        uint4* const b0 = (uint4*)(a.bt + (size_t)par * MAXR * ROWB);
        uint4* const i0 = (uint4*)(a.inter + (size_t)par * MAXR * ROWB);
        for (int r = b; r < rp; r += NCTA)
          for (int c = lane; c < ROWB / 16; c += 32) { b0[(size_t)r * (ROWB / 16) + c] = sv; i0[(size_t)r * (ROWB / 16) + c] = sv; }
      }


      {
        float4* const yo = (float4*)(a.y + (size_t)par * MAXP * H);
        if (*(volatile unsigned*)&a.ctl->pad2[par] != gen + 1)
        for (int r = b; r < pp; r += NCTA)
          for (int c = lane; c < H / 4; c += 32) yo[(size_t)r * (H / 4) + c] = make_float4(0.f, 0.f, 0.f, 0.f);
      }


      if (a.rpz) {



        for (int g = 0; g < 2; ++g) {
          const int t = b + NCTA * g;
          if (t < a.T) {
            float4* const z = (float4*)(a.rpz + (size_t)t * 4608);
            for (int c = lane; c < 4608 / 4; c += 32) z[c] = make_float4(0.f, 0.f, 0.f, 0.f);
          }
        }
      }

      __threadfence();
      asm volatile("bar.arrive 2, 544;" ::: "memory");
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 104;" ::: "memory");
  if (early) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if (tid == 0) PM_STAMP(34);
    {
      const int g = tid >> 8, t = b + NCTA * g;
      if (t < a.T) {
        const float* row = a.rp + (size_t)t * 4608;
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float4 q = *reinterpret_cast<const float4*>(row + 512 + i * 1024 + ge * 4);
          ss += q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (lane == 0) sm.rr2[8 * g + (warp & 7)] = ss;
      }
    }
    asm volatile("bar.sync 6, 512;" ::: "memory");
    const int q = tid, ks = q >> 4, S = (q >> 1) & 7, c = q & 1;
    const int k0 = 128 * ks + 64 * (S >> 2) + 4 * (S & 3) + 2 * c;
    unsigned xe[2][4];
#pragma unroll
    for (int g = 0; g < 2; g++) {
      const int t = b + NCTA * g;
      if (t >= a.T) break;
      float tsum = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) tsum += sm.rr2[8 * g + i];
      const float r = rsqrtf(tsum * (1.0f / 4096) + 1e-5f);
      const float* row = a.rp + (size_t)t * 4608 + 512;
#pragma unroll
      for (int tt = 0; tt < 4; tt++) {
        const int k = k0 + 16 * tt;
        const float2 pv = *reinterpret_cast<const float2*>(row + k);
        const float2 wv = make_float2(__ldg(a.wexp + k), __ldg(a.wexp + k + 1));
        const __nv_bfloat162 x2 = __floats2bfloat162_rn(pv.x * r * wv.x, pv.y * r * wv.y);
        unsigned w = *reinterpret_cast<const unsigned*>(&x2);
        if ((w & 0xFFFFu) == 0xFFFFu) w ^= 1u;
        if ((w >> 16) == 0xFFFFu) w ^= 0x10000u;
        xe[g][tt] = w;
      }
    }
    if (PMOE_XE_DELAY_US > 0 && b == 9) {
      if (tid == 0) { const unsigned long long t0 = gtime(); while (gtime() - t0 < 1000ull * PMOE_XE_DELAY_US) {} }
      asm volatile("bar.sync 6, 512;" ::: "memory");
    }
    uint8_t* const bt0 = a.bt + (size_t)(gen0 & 1) * MAXR * ROWB;
#pragma unroll
    for (int g = 0; g < 2; g++) {
      if (b + NCTA * g >= a.T) break;
#pragma unroll 1
      for (int j = 0; j < TOPK; j++) {
        const int nn = sm.xs_n[8 * g + j];
        if (nn < 0) continue;
        const int Np = sm.xs_np[8 * g + j], br = sm.xs_brow[8 * g + j];
        st_strong4(bt0 + ((size_t)br * NKS + (size_t)ks * Np) * 256 + sw_off(Np, nn, S, c),
                   make_uint4(xe[g][0], xe[g][1], xe[g][2], xe[g][3]));
      }
    }
    if (b < sm.ntiles) {
      const int tl = b, Np = sm.t_np[tl], br = sm.t_brow[tl];
      for (int nn = sm.t_n[tl]; nn < Np; nn++)
        st_strong4(bt0 + ((size_t)br * NKS + (size_t)ks * Np) * 256 + sw_off(Np, nn, S, c),
                   make_uint4(0u, 0u, 0u, 0u));
    }
    if (tid == 0) PM_STAMP(17);
  }
  if (tid == 0) PM_STAMP(31);
  const uint32_t ln = lane, tp = (uint32_t)warp * 32 + ln, hh = (ln >> 2) & 1;
  CLane L;
  L.c0 = moe_dq::pin(ring + tp * 32 + 16 * hh); L.c1 = moe_dq::pin(ring + tp * 32 + 16 - 16 * hh);
  L.scw = moe_dq::pin(ring + 16384 + tp * 4);
  {
    const uint32_t n7 = ln & 7, ch = (2 * (ln >> 4) + ((ln >> 3) & 1)) ^ n7;
    L.bl = moe_dq::pin(ring + PB0 + n7 * 128 + ch * 16);
    L.blb = moe_dq::pin(ring + PB0 + n7 * 128 + (ch ^ 4) * 16);
  }
  L.leader = moe_dq::pin(ln) == 0;
  uint32_t o = 0, ph = 0;
  bool go = true;
  Acct ac;
  ac.cw = 0; ac.items = 0;
#pragma unroll
  for (int k = 0; k < 9; k++) ac.cb[k] = 0;



  for (;;) {
    o = __shfl_sync(0xffffffffu, o, 0);



    mb_wait(ring + o + PTAIL, ph);



    if (go) { go = false; if (tp == 0) { mb_arrive(gobar); PM_STAMP(6); } }
    if (PMOE_CFENCE) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    const unsigned d = lds32u(ring + o + PTAIL + 16);
    if (d & D_STOP) break;
    switch (sm.t_np[d_t(d)] >> 3) {
      case 1: run_unit<1>(a, sm, L, ring, endo, o, ph, d, inter_c, y_c, ac); break;
      case 2: run_unit<2>(a, sm, L, ring, endo, o, ph, d, inter_c, y_c, ac); break;
      case 3: run_unit<3>(a, sm, L, ring, endo, o, ph, d, inter_c, y_c, ac); break;
      case 4: run_unit<4>(a, sm, L, ring, endo, o, ph, d, inter_c, y_c, ac); break;
      case 5: run_unit<5>(a, sm, L, ring, endo, o, ph, d, inter_c, y_c, ac); break;
      case 6: run_unit<6>(a, sm, L, ring, endo, o, ph, d, inter_c, y_c, ac); break;
      case 7: run_unit<7>(a, sm, L, ring, endo, o, ph, d, inter_c, y_c, ac); break;
      case 8: run_unit<8>(a, sm, L, ring, endo, o, ph, d, inter_c, y_c, ac); break;
      case 9: run_unit<9>(a, sm, L, ring, endo, o, ph, d, inter_c, y_c, ac); break;
      case 10: run_unit<10>(a, sm, L, ring, endo, o, ph, d, inter_c, y_c, ac); break;
      case 11: run_unit<11>(a, sm, L, ring, endo, o, ph, d, inter_c, y_c, ac); break;
      default: run_unit<12>(a, sm, L, ring, endo, o, ph, d, inter_c, y_c, ac); break;
    }
  }
  if (tp == 0) PM_STAMP(7);

  if (tp == 0 && ac.cb[0] == 0x7fffffffffffffffll) sm.ntiles = 0;








  if (!a.ctab) __threadfence();
  asm volatile("bar.sync 2, 544;" ::: "memory");
  if (tid == 0) {
    if (b == 0) { a.ctl->Rprev[gen & 1] = (unsigned)sm.R; a.ctl->Pprev[gen & 1] = (unsigned)sm.P; }
    if (!a.ctab) __threadfence();
    const unsigned old = atomicAdd(&a.ctl->done, 1u);
    if (old + 1 == NCTA * gen) a.ctl->gen = gen + 1;
    PM_STAMP(3);
  }
  if (b >= a.T) return;











  if (a.ctab) return;
  if constexpr (TAILK == 0) {
  const int c8 = 8 * tid;
  float pw[8];
  {
    const uint4 r = *(const uint4*)(a.post_w + c8);
    const __nv_bfloat162* h2 = (const __nv_bfloat162*)&r;
#pragma unroll
    for (int q2 = 0; q2 < 4; q2++) { const float2 f2 = __bfloat1622float2(h2[q2]); pw[2 * q2] = 1.f + f2.x; pw[2 * q2 + 1] = 1.f + f2.y; }
  }
  if (tid < 2 * TOPK) {
    const int t0 = b + NCTA * (tid >> 3), j = tid & 7;
    if (!(t0 < a.T && sm.slot_pair[t0 * TOPK + j] >= 0)) sm.twc[tid >> 3][j] = 0.f;
  }
  for (int k2 = 0; k2 < 2; k2++) {
    const int t0 = b + NCTA * k2;
    if (t0 < a.T && (tid & 3) == 0)
      for (int j = 0; j < TOPK; j++) {
        const int p = sm.slot_pair[t0 * TOPK + j];
        if (p >= 0) asm volatile("prefetch.global.L2 [%0];" :: "l"(y_c + (size_t)p * H + c8));
      }
  }
  if (a.T > NCTA && tid == 0) {
    int n = 0;
#pragma unroll 1
    for (int k2 = 0; k2 < 2; k2++) {
      const int t0 = b + NCTA * k2;
      if (t0 >= a.T) break;
#pragma unroll 1
      for (int j = 0; j < TOPK; j++) {
        const int p = sm.slot_pair[t0 * TOPK + j];
        if (p >= 0) { if (n < TOPK) { sm.sl_p[n] = (short)p; sm.sl_k2[n] = (signed char)k2; sm.sl_j[n] = (signed char)j; } n++; }
      }
    }
    sm.nsl = n;
  }
  if (tid == 0) {
    PM_STAMP(10);

    const unsigned target = NCTA * gen;
    unsigned v;
    const unsigned long long td0 = gtime();
    do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(&a.ctl->done) : "memory"); watchdog(td0); } while ((int)(v - target) < 0);

    PM_STAMP(16);
  }
  asm volatile("bar.sync 1, 512;" ::: "memory");
  const bool one_pass = a.T > NCTA && sm.nsl <= TOPK;
  if (one_pass) {
    const int nsl = sm.nsl;
    float4 ya[TOPK], yb[TOPK];
#pragma unroll
    for (int i = 0; i < TOPK; i++) {
      if (i < nsl) { const float4* yp = (const float4*)(y_c + (size_t)sm.sl_p[i] * H + c8); ya[i] = yp[0]; yb[i] = yp[1]; }
      else { ya[i] = make_float4(0.f, 0.f, 0.f, 0.f); yb[i] = ya[i]; }
    }
    {
      float x[TOPK];
#pragma unroll
      for (int i = 0; i < TOPK; i++) {
        const float vv[8] = {ya[i].x, ya[i].y, ya[i].z, ya[i].w, yb[i].x, yb[i].y, yb[i].z, yb[i].w};
        float ss = 0.f;
#pragma unroll
        for (int q2 = 0; q2 < 8; q2++) { const float z = vv[q2] * pw[q2]; ss += z * z; }
        x[i] = ss;
      }
      const bool b4 = lane & 16, b3 = lane & 8, b2 = lane & 4;
#pragma unroll
      for (int j = 0; j < 4; j++) x[j] = (b4 ? x[j + 4] : x[j]) + __shfl_xor_sync(0xffffffffu, b4 ? x[j] : x[j + 4], 16);
#pragma unroll
      for (int j = 0; j < 2; j++) x[j] = (b3 ? x[j + 2] : x[j]) + __shfl_xor_sync(0xffffffffu, b3 ? x[j] : x[j + 2], 8);
      x[0] = (b2 ? x[1] : x[0]) + __shfl_xor_sync(0xffffffffu, b2 ? x[0] : x[1], 4);
      x[0] += __shfl_xor_sync(0xffffffffu, x[0], 2);
      x[0] += __shfl_xor_sync(0xffffffffu, x[0], 1);
      if ((lane & 3) == 0) sm.rs[0][warp][(lane >> 2) & 7] = x[0];
    }
    asm volatile("bar.sync 1, 512;" ::: "memory");
    if (tid < TOPK) {
      float s2 = 0.f;
#pragma unroll
      for (int w = 0; w < NCW; w++) s2 += sm.rs[0][w][tid];
      sm.cfp[0][tid] = tid < nsl ? sm.twc[sm.sl_k2[tid]][sm.sl_j[tid]] * rsqrtf(s2 / (float)H + 1e-8f) : 0.f;
    }
    asm volatile("bar.sync 1, 512;" ::: "memory");
    float o8[2][8] = {{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int i = 0; i < TOPK; i++) {
      const float cf = sm.cfp[0][i], ca = sm.sl_k2[i] == 0 ? cf : 0.f, cb = cf - ca;
      const float vv[8] = {ya[i].x, ya[i].y, ya[i].z, ya[i].w, yb[i].x, yb[i].y, yb[i].z, yb[i].w};
#pragma unroll
      for (int q2 = 0; q2 < 8; q2++) { const float z = vv[q2] * pw[q2]; o8[0][q2] += ca * z; o8[1][q2] += cb * z; }
    }
#pragma unroll
    for (int k2 = 0; k2 < 2; k2++) {
      const int t0 = b + NCTA * k2;
      if (t0 < a.T) {
        uint4 ob;
        __nv_bfloat162* o2 = (__nv_bfloat162*)&ob;
#pragma unroll
        for (int q2 = 0; q2 < 4; q2++) o2[q2] = __floats2bfloat162_rn(o8[k2][2 * q2], o8[k2][2 * q2 + 1]);
        *(uint4*)(a.out + (size_t)t0 * H + c8) = ob;
      }
    }
  }
#pragma unroll 1
  for (int k2 = 0; k2 < (one_pass ? 0 : 2); k2++) {
    const int t0 = b + NCTA * k2;
    if (t0 >= a.T) break;
    float4 ya[TOPK], yb[TOPK];
#pragma unroll
    for (int j = 0; j < TOPK; j++) {
      const int p = sm.slot_pair[t0 * TOPK + j];
      if (p >= 0) { const float4* yp = (const float4*)(y_c + (size_t)p * H + c8); ya[j] = yp[0]; yb[j] = yp[1]; }
      else { ya[j] = make_float4(0.f, 0.f, 0.f, 0.f); yb[j] = ya[j]; }
    }
    {
      float x[TOPK];
#pragma unroll
      for (int j = 0; j < TOPK; j++) {
        const float vv[8] = {ya[j].x, ya[j].y, ya[j].z, ya[j].w, yb[j].x, yb[j].y, yb[j].z, yb[j].w};
        float ss = 0.f;
#pragma unroll
        for (int q2 = 0; q2 < 8; q2++) { const float z = vv[q2] * pw[q2]; ss += z * z; }
        x[j] = ss;
      }
      const bool b4 = lane & 16, b3 = lane & 8, b2 = lane & 4;
#pragma unroll
      for (int j = 0; j < 4; j++) x[j] = (b4 ? x[j + 4] : x[j]) + __shfl_xor_sync(0xffffffffu, b4 ? x[j] : x[j + 4], 16);
#pragma unroll
      for (int j = 0; j < 2; j++) x[j] = (b3 ? x[j + 2] : x[j]) + __shfl_xor_sync(0xffffffffu, b3 ? x[j] : x[j + 2], 8);
      x[0] = (b2 ? x[1] : x[0]) + __shfl_xor_sync(0xffffffffu, b2 ? x[0] : x[1], 4);
      x[0] += __shfl_xor_sync(0xffffffffu, x[0], 2);
      x[0] += __shfl_xor_sync(0xffffffffu, x[0], 1);
      if ((lane & 3) == 0) sm.rs[k2][warp][(lane >> 2) & 7] = x[0];
    }
    asm volatile("bar.sync 1, 512;" ::: "memory");
    if (tid < TOPK) {
      float s2 = 0.f;
#pragma unroll
      for (int w = 0; w < NCW; w++) s2 += sm.rs[k2][w][tid];
      sm.cfp[k2][tid] = sm.twc[k2][tid] * rsqrtf(s2 / (float)H + 1e-8f);
    }
    asm volatile("bar.sync 1, 512;" ::: "memory");
    if (tid == 0 && k2 == 0) PM_STAMP(9);
    float o8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int j = 0; j < TOPK; j++) {
      const int p = sm.slot_pair[t0 * TOPK + j];
      if (p >= 0) {
        const float cf = sm.cfp[k2][j];
        const float vv[8] = {ya[j].x, ya[j].y, ya[j].z, ya[j].w, yb[j].x, yb[j].y, yb[j].z, yb[j].w};
#pragma unroll
        for (int q2 = 0; q2 < 8; q2++) o8[q2] += cf * vv[q2] * pw[q2];
      }
    }
    uint4 ob;
    __nv_bfloat162* o2 = (__nv_bfloat162*)&ob;
#pragma unroll
    for (int q2 = 0; q2 < 4; q2++) o2[q2] = __floats2bfloat162_rn(o8[2 * q2], o8[2 * q2 + 1]);
    *(uint4*)(a.out + (size_t)t0 * H + c8) = ob;
    if (tid == 0 && k2 == 0) PM_STAMP(20);
  }
  } else {
  const int c8 = 8 * tid;
  float pw[8];
  {
    const uint4 r = *(const uint4*)(a.post_w + c8);
    const __nv_bfloat162* h2 = (const __nv_bfloat162*)&r;
#pragma unroll
    for (int q2 = 0; q2 < 4; q2++) { const float2 f2 = __bfloat1622float2(h2[q2]); pw[2 * q2] = 1.f + f2.x; pw[2 * q2 + 1] = 1.f + f2.y; }
  }
  if (tid == 32) {
    int k = 0;
    for (int j = 0; j < TOPK; j++) {
      const int pp = sm.slot_pair[b * TOPK + j];
      if (pp >= 0) { sm.xs_brow[k] = pp; (&sm.cfp[0][0])[k] = sm.twc[0][j]; k++; }
    }
    sm.xs_n[0] = k;
  }
  if ((tid & 3) == 2)
    for (int j = 0; j < TOPK; j++) {
      const int p = sm.slot_pair[b * TOPK + j];
      if (p >= 0) asm volatile("prefetch.global.L2 [%0];" :: "l"(y_c + (size_t)p * H + c8));
    }
  if (tid == 0) {
    PM_STAMP(10);

    const unsigned target = NCTA * gen;
    unsigned v;
    const unsigned long long td0 = gtime();
    do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(&a.ctl->done) : "memory"); watchdog(td0); } while ((int)(v - target) < 0);

    PM_STAMP(16);
  }
  asm volatile("bar.sync 1, 512;" ::: "memory");
  const int n = sm.xs_n[0];
  float o8[8];
#pragma unroll
  for (int u = 0; u < 8; u++) o8[u] = 0.f;
#pragma unroll 1
  for (int i = 0; i < n; i += PMOE_TAILS) {
    float v[PMOE_TAILS][8], ss[PMOE_TAILS];
#pragma unroll
    for (int j = 0; j < PMOE_TAILS; j++) {
      const float4* r = (const float4*)(y_c + (size_t)sm.xs_brow[i + j < n ? i + j : i] * H + c8);
      const float4 a0 = r[0], a1 = r[1];
      v[j][0] = a0.x * pw[0]; v[j][1] = a0.y * pw[1]; v[j][2] = a0.z * pw[2]; v[j][3] = a0.w * pw[3];
      v[j][4] = a1.x * pw[4]; v[j][5] = a1.y * pw[5]; v[j][6] = a1.z * pw[6]; v[j][7] = a1.w * pw[7];
    }
#pragma unroll
    for (int j = 0; j < PMOE_TAILS; j++) {
      float t = 0.f;
#pragma unroll
      for (int u = 0; u < 8; u++) t += v[j][u] * v[j][u];
      ss[j] = t;
    }
    if (PMOE_TAILS == 8) {
      const bool b4 = lane & 16, b3 = lane & 8, b2 = lane & 4;
#pragma unroll
      for (int j = 0; j < PMOE_TAILS / 2; j++) ss[j] = (b4 ? ss[j + PMOE_TAILS / 2] : ss[j]) + __shfl_xor_sync(0xffffffffu, b4 ? ss[j] : ss[j + PMOE_TAILS / 2], 16);
#pragma unroll
      for (int j = 0; j < PMOE_TAILS / 4; j++) ss[j] = (b3 ? ss[j + PMOE_TAILS / 4] : ss[j]) + __shfl_xor_sync(0xffffffffu, b3 ? ss[j] : ss[j + PMOE_TAILS / 4], 8);
      ss[0] = (b2 ? ss[PMOE_TAILS / 8] : ss[0]) + __shfl_xor_sync(0xffffffffu, b2 ? ss[0] : ss[PMOE_TAILS / 8], 4);
      ss[0] += __shfl_xor_sync(0xffffffffu, ss[0], 2);
      ss[0] += __shfl_xor_sync(0xffffffffu, ss[0], 1);
      if ((lane & 3) == 0) sm.rs[0][warp][(lane >> 2) & 7] = ss[0];
    } else {
      const bool b4 = lane & 16, b3 = lane & 8;
#pragma unroll
      for (int j = 0; j < 2; j++) ss[j] = (b4 ? ss[j + 2] : ss[j]) + __shfl_xor_sync(0xffffffffu, b4 ? ss[j] : ss[j + 2], 16);
      ss[0] = (b3 ? ss[1] : ss[0]) + __shfl_xor_sync(0xffffffffu, b3 ? ss[0] : ss[1], 8);
#pragma unroll
      for (int o = 4; o > 0; o >>= 1) ss[0] += __shfl_xor_sync(0xffffffffu, ss[0], o);
      if ((lane & 7) == 0) sm.rs[0][warp][lane >> 3] = ss[0];
    }
    asm volatile("bar.sync 1, 512;" ::: "memory");
    if (tid < PMOE_TAILS) {
      float t = 0.f;
#pragma unroll
      for (int w = 0; w < NCW; w++) t += sm.rs[0][w][tid];
      sm.rr2[tid] = i + tid < n ? sm.cfp[0][i + tid] * rsqrtf(t / (float)H + 1e-8f) : 0.f;
    }
    asm volatile("bar.sync 1, 512;" ::: "memory");
#pragma unroll
    for (int j = 0; j < PMOE_TAILS; j++) {
      const float wj = sm.rr2[j];
#pragma unroll
      for (int u = 0; u < 8; u++) o8[u] += wj * v[j][u];
    }
  }
  {
    uint4 ob;
    __nv_bfloat162* o2 = (__nv_bfloat162*)&ob;
#pragma unroll
    for (int q2 = 0; q2 < 4; q2++) o2[q2] = __floats2bfloat162_rn(o8[2 * q2], o8[2 * q2 + 1]);
    *(uint4*)(a.out + (size_t)b * H + c8) = ob;
  }
  }









  if (tid == 0) PM_STAMP(11);
}
inline size_t smem_bytes(int NS) { return (size_t)(NS / 2) * PAIRB + (NS / 2) * 16 + 16 + 24 + 128; }
inline cudaError_t init_workspace(void* ws, cudaStream_t s) {
  Workspace w = carve(ws);
  cudaError_t e = cudaMemsetAsync(w.ctl, 0, CTL_BYTES, s);
  const unsigned one = 1;
  if (e == cudaSuccess) e = cudaMemcpyAsync(&w.ctl->gen, &one, 4, cudaMemcpyHostToDevice, s);
  if (e == cudaSuccess) e = cudaStreamSynchronize(s);
  if (e == cudaSuccess) e = cudaMemsetAsync(w.bt, 0xFF, 2 * (size_t)MAXR * ROWB, s);
  if (e == cudaSuccess) e = cudaMemsetAsync(w.inter, 0xFF, 2 * (size_t)MAXR * ROWB, s);
  if (e == cudaSuccess) e = cudaMemsetAsync(w.y, 0, 2 * (size_t)MAXP * H * 4, s);
  if (e == cudaSuccess) e = cudaMemsetAsync(w.rw, 0, (size_t)MAXT * 16, s);
  return e;
}
inline cudaError_t launch(const float* rp, const float* bias, const float* wexp, float multiplier, float route_scale,
                          float eps, const int* local_start, int* ids, int T, int E,
                          const uint8_t* w13, const uint8_t* w2, const float* gs13, const float* gs2,
                          const __nv_bfloat16* post_w, __nv_bfloat16* out, void* ws, cudaStream_t stream, bool pdl,
                          int NS = 6, unsigned long long* stamps = nullptr, int dbg = 0, const unsigned* rctr = nullptr,
                          const unsigned* rgen = nullptr, unsigned long long* ctab = nullptr, float* rpz = nullptr, int rp16 = 0) {
  if (T < 1 || T > MAXT || E > MAXE || (NS & 1) || NS < 4) return cudaErrorInvalidValue;
  if (rpz && (rctr || T > 2 * NCTA)) return cudaErrorInvalidValue;
  Workspace w = carve(ws);
  Args a{rp, bias, wexp, multiplier, route_scale, eps, local_start, ids, T, E, w13, w2, gs13, gs2, post_w, out, w.ctl,
         w.bt, w.inter, w.y, w.rw, rctr, rgen, NS, stamps, dbg, ctab, rpz, rp16};
  const size_t smem = smem_bytes(NS);
  static size_t attr_set = 0;
  if (attr_set < smem) {
    cudaFuncSetAttribute(pam_moe_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    cudaFuncSetAttribute(pam_moe_kernel<0>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(pam_moe_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    cudaFuncSetAttribute(pam_moe_kernel<1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    attr_set = smem;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(NCTA); cfg.blockDim = dim3(NTHR); cfg.dynamicSmemBytes = smem; cfg.stream = stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = pdl ? 1 : 0;
  return T <= NCTA ? cudaLaunchKernelEx(&cfg, pam_moe_kernel<1>, a) : cudaLaunchKernelEx(&cfg, pam_moe_kernel<0>, a);
}
}



namespace pam_glue {
constexpr int H = 8192;
__device__ __forceinline__ float block_sum16(float v, float* red) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  __syncthreads();
  if (lane == 0) red[warp] = v;
  __syncthreads();
  float t = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) t += red[i];
  return t;
}
__global__ void __launch_bounds__(512, 2) boundary2w_kernel(const float* yf, int nf, const float* s1,
                                                             const float* __restrict__ wpost, const float* __restrict__ al,
                                                             const float* __restrict__ be, const float* __restrict__ wnext,
                                                             float* __restrict__ s2, __nv_bfloat16* __restrict__ hid) {
  __shared__ float red[16];
  const size_t t = blockIdx.x;
  const int c0 = threadIdx.x * 4;
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  float sv[16];

#pragma unroll
  for (int q = 0; q < 4; ++q) *reinterpret_cast<float4*>(sv + 4 * q) = __ldcg(reinterpret_cast<const float4*>(s1 + t * H + 2048 * q + c0));
  asm volatile("griddepcontrol.wait;" ::: "memory");





  float f[16];
  float ss = 0.f;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int c = 2048 * q + c0;
    float4 y = make_float4(0.f, 0.f, 0.f, 0.f);
    if (c < nf) y = __ldcg(reinterpret_cast<const float4*>(yf + t * nf + c));
    const float4 w = *reinterpret_cast<const float4*>(wpost + c);
    f[4 * q] = y.x * w.x; f[4 * q + 1] = y.y * w.y; f[4 * q + 2] = y.z * w.z; f[4 * q + 3] = y.w * w.w;
  }
#pragma unroll
  for (int i = 0; i < 16; ++i) ss += f[i] * f[i];
  const float rf = rsqrtf(block_sum16(ss, red) * (1.0f / H) + 1e-8f);
  float s2s = 0.f;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int c = 2048 * q + c0;
    const float4 a4 = *reinterpret_cast<const float4*>(al + c), b4 = *reinterpret_cast<const float4*>(be + c);
    const float av[4] = {a4.x, a4.y, a4.z, a4.w}, bv[4] = {b4.x, b4.y, b4.z, b4.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      sv[4 * q + i] = av[i] * sv[4 * q + i] + bv[i] * f[4 * q + i] * rf;
      s2s += sv[4 * q + i] * sv[4 * q + i];
    }
  }
  const float r = rsqrtf(block_sum16(s2s, red) * (1.0f / H) + 1e-5f);
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int c = 2048 * q + c0;
    const float4 w = *reinterpret_cast<const float4*>(wnext + c);
    *reinterpret_cast<float4*>(s2 + t * H + c) = make_float4(sv[4 * q], sv[4 * q + 1], sv[4 * q + 2], sv[4 * q + 3]);
    __nv_bfloat162 p0 = __floats2bfloat162_rn(sv[4 * q] * r * w.x, sv[4 * q + 1] * r * w.y);
    __nv_bfloat162 p1 = __floats2bfloat162_rn(sv[4 * q + 2] * r * w.z, sv[4 * q + 3] * r * w.w);
    *reinterpret_cast<__nv_bfloat162*>(hid + t * H + c) = p0;
    *reinterpret_cast<__nv_bfloat162*>(hid + t * H + c + 2) = p1;
  }
}

__global__ void __launch_bounds__(512, 2) boundary2w16_kernel(const __nv_bfloat16* yf, int nf, const float* s1,
                                                             const float* __restrict__ wpost, const float* __restrict__ al,
                                                             const float* __restrict__ be, const float* __restrict__ wnext,
                                                             float* __restrict__ s2, __nv_bfloat16* __restrict__ hid, const float* __restrict__ sin = nullptr,
                                                             const __nv_bfloat16* __restrict__ ain = nullptr, const float* __restrict__ rain = nullptr,
                                                             const float* __restrict__ al1 = nullptr, const float* __restrict__ be1 = nullptr) {
  __shared__ float red[16];
  const size_t t = blockIdx.x;
  const int c0 = threadIdx.x * 4;
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  float sv[16];

  if (sin) {
    const float ra = __ldcg(rain + t);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int c = 2048 * q + c0;
      const float4 s4 = __ldcg(reinterpret_cast<const float4*>(sin + t * H + c));
      const uint2 u = __ldcg(reinterpret_cast<const uint2*>(ain + t * H + c));
      const float4 a4 = *reinterpret_cast<const float4*>(al1 + c), b4 = *reinterpret_cast<const float4*>(be1 + c);
      const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
      const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
      sv[4 * q] = a4.x * s4.x + b4.x * p0.x * ra; sv[4 * q + 1] = a4.y * s4.y + b4.y * p0.y * ra;
      sv[4 * q + 2] = a4.z * s4.z + b4.z * p1.x * ra; sv[4 * q + 3] = a4.w * s4.w + b4.w * p1.y * ra;
    }
  } else {
#pragma unroll
    for (int q = 0; q < 4; ++q) *reinterpret_cast<float4*>(sv + 4 * q) = __ldcg(reinterpret_cast<const float4*>(s1 + t * H + 2048 * q + c0));
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");





  float f[16];
  float ss = 0.f;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int c = 2048 * q + c0;
    float4 y = make_float4(0.f, 0.f, 0.f, 0.f);
    if (c < nf) {
      const uint2 u = __ldcg(reinterpret_cast<const uint2*>(yf + t * nf + c));
      const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
      const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
      y = make_float4(lo.x, lo.y, hi.x, hi.y);
    }
    const float4 w = *reinterpret_cast<const float4*>(wpost + c);
    f[4 * q] = y.x * w.x; f[4 * q + 1] = y.y * w.y; f[4 * q + 2] = y.z * w.z; f[4 * q + 3] = y.w * w.w;
  }
#pragma unroll
  for (int i = 0; i < 16; ++i) ss += f[i] * f[i];
  const float rf = rsqrtf(block_sum16(ss, red) * (1.0f / H) + 1e-8f);
  float s2s = 0.f;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int c = 2048 * q + c0;
    const float4 a4 = *reinterpret_cast<const float4*>(al + c), b4 = *reinterpret_cast<const float4*>(be + c);
    const float av[4] = {a4.x, a4.y, a4.z, a4.w}, bv[4] = {b4.x, b4.y, b4.z, b4.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      sv[4 * q + i] = av[i] * sv[4 * q + i] + bv[i] * f[4 * q + i] * rf;
      s2s += sv[4 * q + i] * sv[4 * q + i];
    }
  }
  const float r = rsqrtf(block_sum16(s2s, red) * (1.0f / H) + 1e-5f);
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int c = 2048 * q + c0;
    const float4 w = *reinterpret_cast<const float4*>(wnext + c);
    *reinterpret_cast<float4*>(s2 + t * H + c) = make_float4(sv[4 * q], sv[4 * q + 1], sv[4 * q + 2], sv[4 * q + 3]);
    __nv_bfloat162 p0 = __floats2bfloat162_rn(sv[4 * q] * r * w.x, sv[4 * q + 1] * r * w.y);
    __nv_bfloat162 p1 = __floats2bfloat162_rn(sv[4 * q + 2] * r * w.z, sv[4 * q + 3] * r * w.w);
    *reinterpret_cast<__nv_bfloat162*>(hid + t * H + c) = p0;
    *reinterpret_cast<__nv_bfloat162*>(hid + t * H + c + 2) = p1;
  }
}

__global__ void __launch_bounds__(512, 1) boundary2w16k_kernel(const __nv_bfloat16* yf, int nf, const float* s1,
                                                             const float* __restrict__ wpost, const float* __restrict__ al,
                                                             const float* __restrict__ be, const float* __restrict__ wnext,
                                                             float* __restrict__ s2, __nv_bfloat16* __restrict__ hid, const float* __restrict__ sin = nullptr,
                                                             const __nv_bfloat16* __restrict__ ain = nullptr, const float* __restrict__ rain = nullptr,
                                                             const float* __restrict__ al1 = nullptr, const float* __restrict__ be1 = nullptr) {
  __shared__ float red[16];
  const size_t t = blockIdx.x;
  const int c0 = threadIdx.x * 4;
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  float sv[16];

  if (sin) {
    const float ra = __ldcg(rain + t);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int c = 2048 * q + c0;
      const float4 s4 = __ldcg(reinterpret_cast<const float4*>(sin + t * H + c));
      const uint2 u = __ldcg(reinterpret_cast<const uint2*>(ain + t * H + c));
      const float4 a4 = *reinterpret_cast<const float4*>(al1 + c), b4 = *reinterpret_cast<const float4*>(be1 + c);
      const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
      const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
      sv[4 * q] = a4.x * s4.x + b4.x * p0.x * ra; sv[4 * q + 1] = a4.y * s4.y + b4.y * p0.y * ra;
      sv[4 * q + 2] = a4.z * s4.z + b4.z * p1.x * ra; sv[4 * q + 3] = a4.w * s4.w + b4.w * p1.y * ra;
    }
  } else {
#pragma unroll
    for (int q = 0; q < 4; ++q) *reinterpret_cast<float4*>(sv + 4 * q) = __ldcg(reinterpret_cast<const float4*>(s1 + t * H + 2048 * q + c0));
  }
  float wpk[16], alk[16], bek[16], wnk[16];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int c = 2048 * q + c0;
    *reinterpret_cast<float4*>(wpk + 4 * q) = *reinterpret_cast<const float4*>(wpost + c);
    *reinterpret_cast<float4*>(alk + 4 * q) = *reinterpret_cast<const float4*>(al + c);
    *reinterpret_cast<float4*>(bek + 4 * q) = *reinterpret_cast<const float4*>(be + c);
    *reinterpret_cast<float4*>(wnk + 4 * q) = *reinterpret_cast<const float4*>(wnext + c);
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");





  float f[16];
  float ss = 0.f;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int c = 2048 * q + c0;
    float4 y = make_float4(0.f, 0.f, 0.f, 0.f);
    if (c < nf) {
      const uint2 u = __ldcg(reinterpret_cast<const uint2*>(yf + t * nf + c));
      const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
      const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
      y = make_float4(lo.x, lo.y, hi.x, hi.y);
    }
    const float4 w = *reinterpret_cast<const float4*>(wpk + 4 * q);
    f[4 * q] = y.x * w.x; f[4 * q + 1] = y.y * w.y; f[4 * q + 2] = y.z * w.z; f[4 * q + 3] = y.w * w.w;
  }
#pragma unroll
  for (int i = 0; i < 16; ++i) ss += f[i] * f[i];
  const float rf = rsqrtf(block_sum16(ss, red) * (1.0f / H) + 1e-8f);
  float s2s = 0.f;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int c = 2048 * q + c0;
    const float4 a4 = *reinterpret_cast<const float4*>(alk + 4 * q), b4 = *reinterpret_cast<const float4*>(bek + 4 * q);
    const float av[4] = {a4.x, a4.y, a4.z, a4.w}, bv[4] = {b4.x, b4.y, b4.z, b4.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      sv[4 * q + i] = av[i] * sv[4 * q + i] + bv[i] * f[4 * q + i] * rf;
      s2s += sv[4 * q + i] * sv[4 * q + i];
    }
  }
  const float r = rsqrtf(block_sum16(s2s, red) * (1.0f / H) + 1e-5f);
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int c = 2048 * q + c0;
    const float4 w = *reinterpret_cast<const float4*>(wnk + 4 * q);
    *reinterpret_cast<float4*>(s2 + t * H + c) = make_float4(sv[4 * q], sv[4 * q + 1], sv[4 * q + 2], sv[4 * q + 3]);
    __nv_bfloat162 p0 = __floats2bfloat162_rn(sv[4 * q] * r * w.x, sv[4 * q + 1] * r * w.y);
    __nv_bfloat162 p1 = __floats2bfloat162_rn(sv[4 * q + 2] * r * w.z, sv[4 * q + 3] * r * w.w);
    *reinterpret_cast<__nv_bfloat162*>(hid + t * H + c) = p0;
    *reinterpret_cast<__nv_bfloat162*>(hid + t * H + c + 2) = p1;
  }
}
}
namespace moe_small { constexpr int MAXT = 0; }




namespace dl {



constexpr int G_BK = 64;
constexpr int G_STAGES = 4;
constexpr int G_PAD = 72;
__device__ __forceinline__ void cp_async16_zfill(uint32_t saddr, const void* g, bool valid) {
  const int n = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(saddr), "l"(g), "r"(n));
}
__device__ __forceinline__ void cp_async_commit_() { asm volatile("cp.async.commit_group;"); }
template <int N> __device__ __forceinline__ void cp_async_wait_() { asm volatile("cp.async.wait_group %0;" ::"n"(N)); }
constexpr int G_L2PF = 0;
__device__ __forceinline__ void l2_prefetch_bytes(const void* p, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p), "r"(bytes) : "memory");
}
__device__ __forceinline__ void red_add_v4(float* p, float4 v) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
__device__ __forceinline__ void signal_done(unsigned* done) {
  __threadfence();
  atomicAdd(done, 1u);
}
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
template <typename... KArgs, typename... Args>
inline void launch_pdl(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = smem; cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...);
}
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void mma_bf16_16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                               uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
struct Epi {
  int kind;
  unsigned* counter;
  const float *s, *al, *be, *g1, *bias, *g2;
  float* s_out;
  __nv_bfloat16* h_out;
  const int* local_start;
  int *ids, *lids;
  float* tw;
  float mult, rscale, reps;
  int zero;
};
constexpr int TS = 8;
inline bool dl_tma_mw8 = true;
inline bool dl_tma_force_mw8 = false;
__device__ __forceinline__ void mbar_init(uint32_t a, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(a), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t a, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(a), "r"(tx) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t a) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(a) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n"
      " mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      " @!p bra WAIT_%=;\n}\n" ::"r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t mbar) {
  asm volatile("{.reg .b64 pol; createpolicy.fractional.L2::evict_first.b64 pol, 1.0; cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], pol;}"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(mbar) : "memory");
}
template <int NT, int MW, int NS, bool EPI = false>
__global__ void __launch_bounds__(32 * (MW + 1)) gemm_bf16_tma_kernel(const __nv_bfloat16* __restrict__ Wsw,
                                                                    const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
                                                                    int N, int K, int T, int units_per_cta, Epi epi, unsigned* done,
                                                                    int prefill, int ldy, unsigned* ready) {
  constexpr int TN = 8 * NT, WB = 64 * G_BK * 2, XR = G_PAD * 2;
  constexpr int Q = MW / 4, R = 16 * MW, WBS = Q * WB, SOR = R + 4, NCT = 32 * MW;
  extern __shared__ __align__(1024) uint8_t t_smem[];
  uint8_t* sW = t_smem;
  uint8_t* sX = t_smem + NS * WBS;
  uint64_t* bar = reinterpret_cast<uint64_t*>(sX + NS * TN * XR);
  float* sO = reinterpret_cast<float*>(sX + NS * TN * XR + 2 * NS * 8);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int kblocks = K / G_BK, ntiles_n = N / R;
  const int total = kblocks * ntiles_n;
  const int u0 = blockIdx.x * units_per_cta;
  const int u1 = min(total, u0 + units_per_cta);
  const int nu = u1 > u0 ? u1 - u0 : 0;
  const uint32_t sW0 = (uint32_t)__cvta_generic_to_shared(sW), sX0 = (uint32_t)__cvta_generic_to_shared(sX);
  const uint32_t full0 = (uint32_t)__cvta_generic_to_shared(bar), empty0 = full0 + NS * 8;
  for (int i = tid; i < NS * TN * XR / 16; i += blockDim.x) reinterpret_cast<uint4*>(sX)[i] = make_uint4(0, 0, 0, 0);
  if (tid == 0) {
    for (int s = 0; s < NS; ++s) { mbar_init(full0 + s * 8, 1 + 32); mbar_init(empty0 + s * 8, MW); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  pdl_trigger();
  if (warp == MW) {
    if (nu > 0) {
      const uint32_t txb = WBS;
      auto wcopy = [&](int i, int st) {
        const int u = u0 + i, tile = u / kblocks, kb = u - tile * kblocks;
#pragma unroll
        for (int q = 0; q < Q; ++q)
          bulk_g2s(sW0 + st * WBS + q * WB,
                   reinterpret_cast<const uint8_t*>(Wsw) + ((size_t)(tile * Q + q) * kblocks + kb) * WB, WB, full0 + st * 8);
      };
      auto xcopy = [&](int i, int st) {
        const int kb = (u0 + i) % kblocks;
        for (int c = lane; c < TN * 8; c += 32) {
          const int row = c >> 3, seg = c & 7;
          const bool v = row < T;
          cp_async16_zfill(sX0 + (st * TN + row) * XR + seg * 16, X + (size_t)(v ? row : 0) * K + kb * G_BK + seg * 8, v);
        }
        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(full0 + st * 8) : "memory");
      };
      const int pro = nu < NS ? nu : NS;
      const int pre = (ready && blockIdx.x == 0) ? 0 : (prefill < pro ? prefill : pro);
      if (lane == 0)
        for (int i = 0; i < pre; ++i) {
          mbar_expect_tx(full0 + i * 8, txb);
          wcopy(i, i);
        }
      __syncwarp();
      pdl_wait();
      if (ready && blockIdx.x == 0 && lane == 0) {
        unsigned v;
        asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ready) : "memory");
        asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ready), "r"(v + 1u) : "memory");
      }
      if (lane == 0)
        for (int i = pre; i < pro; ++i) {
          mbar_expect_tx(full0 + i * 8, txb);
          wcopy(i, i);
        }
      __syncwarp();
      for (int i = 0; i < pro; ++i) xcopy(i, i);
      for (int i = NS; i < nu; ++i) {
        const int st = i % NS;
        mbar_wait(empty0 + st * 8, ((i / NS) - 1) & 1);
        if (lane == 0) {
          mbar_expect_tx(full0 + st * 8, txb);
          wcopy(i, st);
        }
        __syncwarp();
        xcopy(i, st);
      }
    } else {
      pdl_wait();
    }
    return;
  }
  pdl_wait();
  const int g = lane >> 2, t = lane & 3;
  float acc[NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
  const int arow = (warp & 3) * 16 + (lane & 15);
  const uint32_t wq = (uint32_t)((warp >> 2) * WB + arow * 128);
  for (int i = 0; i < nu; ++i) {
    const int st = i % NS;
    mbar_wait(full0 + st * 8, (i / NS) & 1);
    const uint32_t wst = sW0 + st * WBS + wq;
#pragma unroll
    for (int kp = 0; kp < 2; ++kp) {
      uint32_t a[2][4];
      const int c0 = kp * 4 + (lane >> 4);
      ldsm_x4(wst + ((c0 ^ (arow & 7)) << 4), a[0][0], a[0][1], a[0][2], a[0][3]);
      ldsm_x4(wst + (((c0 + 2) ^ (arow & 7)) << 4), a[1][0], a[1][1], a[1][2], a[1][3]);
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        uint32_t b0, b1, b2, b3;
        ldsm_x4(sX0 + (st * TN + j * 8 + (lane & 7)) * XR + (kp * 32 + (lane >> 3) * 8) * 2, b0, b1, b2, b3);
        mma_bf16_16816(acc[j], a[0][0], a[0][1], a[0][2], a[0][3], b0, b1);
        mma_bf16_16816(acc[j], a[1][0], a[1][1], a[1][2], a[1][3], b2, b3);
      }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(empty0 + st * 8);
    const int u = u0 + i, tile = u / kblocks;
    if (i + 1 == nu || (u + 1) / kblocks != tile) {
      const int n0 = (tile % ntiles_n) * R, rl = warp * 16 + g;
#pragma unroll
      for (int j = 0; j < NT; ++j) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int tl = j * 8 + 2 * t + h;
          sO[tl * SOR + rl] = acc[j][h];
          sO[tl * SOR + rl + 8] = acc[j][2 + h];
        }
        acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
      }
      asm volatile("bar.sync 1, %0;" ::"n"(NCT) : "memory");
      for (int idx = tid; idx < T * (R / 4); idx += NCT) {
        const int tl = idx / (R / 4), r4 = idx % (R / 4);
        red_add_v4(Y + (size_t)tl * ldy + n0 + r4 * 4, *reinterpret_cast<const float4*>(sO + tl * SOR + r4 * 4));
      }
      asm volatile("bar.sync 1, %0;" ::"n"(NCT) : "memory");
    }
  }
  if (done) {
    asm volatile("bar.sync 1, %0;" ::"n"(NCT) : "memory");
    if (threadIdx.x == 0) signal_done(done);
  }
}
inline int gemm_bf16_tma(const __nv_bfloat16* Wsw, const __nv_bfloat16* X, float* Y, int N, int K, int T, int nsm,
                         cudaStream_t stream, const Epi& epi = Epi{}, unsigned* done = nullptr, int max_per_sm = 4,
                         int prefill = 64, int ldy = 0, unsigned* ready = nullptr) {
  const int nt = T <= 8 ? 1 : T <= 16 ? 2 : 4;
  const int mw = (((T > 16 && dl_tma_mw8) || dl_tma_force_mw8) && N % 128 == 0 && epi.kind == 0) ? 8 : 4;
  const int ns = mw == 8 ? 4 : TS;
  const int R = 16 * mw;
  const int total = (K / G_BK) * (N / R);
  const size_t smem = (size_t)ns * (mw / 4 * 64 * G_BK * 2 + 8 * nt * G_PAD * 2) + 2 * ns * 8 + (size_t)8 * nt * (R + 4) * 4;
  int per_sm = (int)((227 * 1024) / (smem + 1024));
  if (per_sm > max_per_sm) per_sm = max_per_sm;
  if (per_sm < 1) per_sm = 1;
  int ctas = nsm * per_sm;
  int upc = (total + ctas - 1) / ctas;
  if (upc < 2) upc = 2;
  ctas = (total + upc - 1) / upc;
#define DL_TMA_CASE(NTV, MWV, NSV, EV) \
  if (nt == NTV && mw == MWV && (epi.kind != 0) == EV) { \
    cudaFuncSetAttribute(gemm_bf16_tma_kernel<NTV, MWV, NSV, EV>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem); cudaFuncSetAttribute(gemm_bf16_tma_kernel<NTV, MWV, NSV, EV>, cudaFuncAttributePreferredSharedMemoryCarveout, 100); \
    launch_pdl(gemm_bf16_tma_kernel<NTV, MWV, NSV, EV>, dim3(ctas), dim3(32 * (MWV + 1)), smem, stream, Wsw, X, Y, N, K, T, \
               upc, epi, done, prefill, ldy > 0 ? ldy : N, ready); \
  }
  DL_TMA_CASE(1, 4, TS, false) DL_TMA_CASE(2, 4, TS, false) DL_TMA_CASE(4, 4, TS, false) DL_TMA_CASE(4, 8, 4, false)
  DL_TMA_CASE(1, 8, 4, false) DL_TMA_CASE(2, 8, 4, false)
#undef DL_TMA_CASE
  return done ? ctas : -1;
}
}




namespace dl {





#define STAMP(i) do { } while (0)

constexpr int H = 8192, DE = 4096, NE = 256;
template <int NWARP>
__device__ __forceinline__ float block_sum(float v, float* red) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  __syncthreads();
  if (lane == 0) red[warp] = v;
  __syncthreads();
  float t = 0.f;
#pragma unroll
  for (int i = 0; i < NWARP; ++i) t += red[i];
  return t;
}
__global__ void __launch_bounds__(1024) boundary1_kernel(float* __restrict__ a, int zero, const float* __restrict__ s,
                                                          const float* __restrict__ al, const float* __restrict__ be,
                                                          const float* __restrict__ wpre, float* __restrict__ s1,
                                                          __nv_bfloat16* __restrict__ h, float* __restrict__ zr = nullptr, int zn = 0) {
  __shared__ float red[32];
  const size_t t = blockIdx.x;
  const int c0 = threadIdx.x * 4, c1 = 4096 + threadIdx.x * 4;
  STAMP(0);

  pdl_trigger();

  float sv[8], alv[8], bev[8], wv[8];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int c = hh ? c1 : c0;
    *reinterpret_cast<float4*>(sv + 4 * hh) = *reinterpret_cast<const float4*>(s + t * H + c);
    *reinterpret_cast<float4*>(alv + 4 * hh) = *reinterpret_cast<const float4*>(al + c);
    *reinterpret_cast<float4*>(bev + 4 * hh) = *reinterpret_cast<const float4*>(be + c);
    *reinterpret_cast<float4*>(wv + 4 * hh) = *reinterpret_cast<const float4*>(wpre + c);
  }




  if (zr)
    for (int i = threadIdx.x; i < zn / 4; i += blockDim.x) reinterpret_cast<float4*>(zr + t * zn)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
  pdl_wait();
  STAMP(1);
  const float4 a0 = *reinterpret_cast<const float4*>(a + t * H + c0), a1 = *reinterpret_cast<const float4*>(a + t * H + c1);
  if (zero) {
    *reinterpret_cast<float4*>(a + t * H + c0) = make_float4(0.f, 0.f, 0.f, 0.f);
    *reinterpret_cast<float4*>(a + t * H + c1) = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  const float ssa = block_sum<32>(a0.x * a0.x + a0.y * a0.y + a0.z * a0.z + a0.w * a0.w +
                                  a1.x * a1.x + a1.y * a1.y + a1.z * a1.z + a1.w * a1.w, red);
  STAMP(2);
  const float ra = rsqrtf(ssa * (1.0f / H) + 1e-8f);
  float v[8];
  const float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    v[i] = alv[i] * sv[i] + bev[i] * av[i] * ra;
    ss += v[i] * v[i];
  }
  const float r = rsqrtf(block_sum<32>(ss, red) * (1.0f / H) + 1e-5f);
  STAMP(3);
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int c = half ? c1 : c0;
    const float* w4 = wv + 4 * half;
    *reinterpret_cast<float4*>(s1 + t * H + c) = make_float4(v[4 * half], v[4 * half + 1], v[4 * half + 2], v[4 * half + 3]);
    __nv_bfloat162 p0 = __floats2bfloat162_rn(v[4 * half] * r * w4[0], v[4 * half + 1] * r * w4[1]);
    __nv_bfloat162 p1 = __floats2bfloat162_rn(v[4 * half + 2] * r * w4[2], v[4 * half + 3] * r * w4[3]);
    *reinterpret_cast<__nv_bfloat162*>(h + t * H + c) = p0;
    *reinterpret_cast<__nv_bfloat162*>(h + t * H + c + 2) = p1;
  }
  STAMP(4);



}

__global__ void __launch_bounds__(1024) boundary1b16_kernel(const __nv_bfloat16* __restrict__ a, int zero, const float* __restrict__ s,
                                                          const float* __restrict__ al, const float* __restrict__ be,
                                                          const float* __restrict__ wpre, float* __restrict__ s1,
                                                          __nv_bfloat16* __restrict__ h, float* __restrict__ zr = nullptr, int zn = 0, float* __restrict__ rao = nullptr) {
  __shared__ float red[32];
  const size_t t = blockIdx.x;
  const int c0 = threadIdx.x * 4, c1 = 4096 + threadIdx.x * 4;
  STAMP(0);

  pdl_trigger();

  float sv[8], alv[8], bev[8], wv[8];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int c = hh ? c1 : c0;
    *reinterpret_cast<float4*>(sv + 4 * hh) = *reinterpret_cast<const float4*>(s + t * H + c);
    *reinterpret_cast<float4*>(alv + 4 * hh) = *reinterpret_cast<const float4*>(al + c);
    *reinterpret_cast<float4*>(bev + 4 * hh) = *reinterpret_cast<const float4*>(be + c);
    *reinterpret_cast<float4*>(wv + 4 * hh) = *reinterpret_cast<const float4*>(wpre + c);
  }




  if (zr)
    for (int i = threadIdx.x; i < zn / 4; i += blockDim.x) reinterpret_cast<float4*>(zr + t * zn)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
  pdl_wait();
  STAMP(1);
  float4 a0, a1;
  {
    const uint2 u0 = *reinterpret_cast<const uint2*>(a + t * H + c0), u1 = *reinterpret_cast<const uint2*>(a + t * H + c1);
    const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.x));
    const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.y));
    const float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.x));
    const float2 p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.y));
    a0 = make_float4(p0.x, p0.y, p1.x, p1.y); a1 = make_float4(p2.x, p2.y, p3.x, p3.y);
  }
  const float ssa = block_sum<32>(a0.x * a0.x + a0.y * a0.y + a0.z * a0.z + a0.w * a0.w +
                                  a1.x * a1.x + a1.y * a1.y + a1.z * a1.z + a1.w * a1.w, red);
  STAMP(2);
  const float ra = rsqrtf(ssa * (1.0f / H) + 1e-8f);







  if (rao && threadIdx.x == 0 && !S1B_MUTANT) rao[t] = ra;
  float v[8];
  const float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    v[i] = alv[i] * sv[i] + bev[i] * av[i] * ra;
    ss += v[i] * v[i];
  }
  const float r = rsqrtf(block_sum<32>(ss, red) * (1.0f / H) + 1e-5f);
  STAMP(3);
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int c = half ? c1 : c0;
    const float* w4 = wv + 4 * half;
    if (!rao) *reinterpret_cast<float4*>(s1 + t * H + c) = make_float4(v[4 * half], v[4 * half + 1], v[4 * half + 2], v[4 * half + 3]);
    __nv_bfloat162 p0 = __floats2bfloat162_rn(v[4 * half] * r * w4[0], v[4 * half + 1] * r * w4[1]);
    __nv_bfloat162 p1 = __floats2bfloat162_rn(v[4 * half + 2] * r * w4[2], v[4 * half + 3] * r * w4[3]);
    *reinterpret_cast<__nv_bfloat162*>(h + t * H + c) = p0;
    *reinterpret_cast<__nv_bfloat162*>(h + t * H + c + 2) = p1;
  }
  STAMP(4);



}
__global__ void __launch_bounds__(256) routing_kernel(float* __restrict__ lg, int ldl, int lo_off, int zero,
                                                       float* __restrict__ pp, int ldp, const float* __restrict__ bias,
                                                       float multiplier, float route_scale, float eps,
                                                       const int* __restrict__ local_start, const float* __restrict__ wexp,
                                                       int* __restrict__ ids, int* __restrict__ lids, float* __restrict__ tw,
                                                       __nv_bfloat16* __restrict__ xmoe) {
  __shared__ float sb[NE], ssc[NE], red[8];
  const size_t t = blockIdx.x;
  const int e = threadIdx.x, lane = e & 31, warp = e >> 5;
  pdl_trigger();
  const float bias_e = bias[e];
  float wx[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) wx[i] = wexp[(i >> 2) * 1024 + e * 4 + (i & 3)];
  const int ls = *local_start;
  pdl_wait();
  float* row = lg + t * ldl;
  const float logit = lo_off ? row[e] + row[lo_off + e] : row[e];
  if (zero) {
    row[e] = 0.f;
    if (lo_off) row[lo_off + e] = 0.f;
  }
  const float sc = 1.0f / (1.0f + expf(-logit * multiplier));
  ssc[e] = sc;
  sb[e] = sc + bias_e;
  float* p = pp + t * ldp;
  float pv[16];
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float4 q = *reinterpret_cast<const float4*>(p + i * 1024 + e * 4);
    if (zero) *reinterpret_cast<float4*>(p + i * 1024 + e * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
    pv[4 * i] = q.x; pv[4 * i + 1] = q.y; pv[4 * i + 2] = q.z; pv[4 * i + 3] = q.w;
    ss += q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
  }
  const float r = rsqrtf(block_sum<8>(ss, red) * (1.0f / DE) + 1e-5f);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int c = i * 1024 + e * 4;
    __nv_bfloat162 a = __floats2bfloat162_rn(pv[4 * i] * r * wx[4 * i], pv[4 * i + 1] * r * wx[4 * i + 1]);
    __nv_bfloat162 b = __floats2bfloat162_rn(pv[4 * i + 2] * r * wx[4 * i + 2], pv[4 * i + 3] * r * wx[4 * i + 3]);
    *reinterpret_cast<__nv_bfloat162*>(xmoe + t * DE + c) = a;
    *reinterpret_cast<__nv_bfloat162*>(xmoe + t * DE + c + 2) = b;
  }
  if (warp == 0) {
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = sb[lane + 32 * i];
    int sel[8];
    float tot = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float bv = v[0]; int bi = 0;
#pragma unroll
      for (int i = 1; i < 8; ++i) if (v[i] > bv) { bv = v[i]; bi = i; }
      int bidx = lane + 32 * bi;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bidx, o);
        if (ov > bv || (ov == bv && oi < bidx)) { bv = ov; bidx = oi; }
      }
      sel[k] = bidx;
      if ((bidx & 31) == lane) {
#pragma unroll
        for (int i = 0; i < 8; ++i) if (i == (bidx >> 5)) v[i] = -INFINITY;
      }
      tot += ssc[bidx];
    }
    if (lane < 8) {
      int my = sel[0];
#pragma unroll
      for (int k = 1; k < 8; ++k) if (lane == k) my = sel[k];
      const int d = (my - ls) & (NE - 1);
      ids[t * 8 + lane] = my;
      lids[t * 8 + lane] = d < 32 ? d : -1;
      tw[t * 8 + lane] = ssc[my] / (tot + eps) * route_scale;
    }
  }
}
__global__ void __launch_bounds__(1024) boundary2_kernel(float* __restrict__ yf, int nf, int zero, const float* __restrict__ s1,
                                                          const float* __restrict__ wpost, const float* __restrict__ al,
                                                          const float* __restrict__ be, const float* __restrict__ wnext,
                                                          float* __restrict__ s2, __nv_bfloat16* __restrict__ hid) {
  __shared__ float red[32];
  const size_t t = blockIdx.x;
  STAMP(8);
  pdl_trigger();
  int cs[8];
  float s1v[8], wpv[8], alv[8], bev[8], wnv[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) cs[i] = (i < 4 ? 0 : 4096) + threadIdx.x * 4 + (i & 3);
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int c = cs[4 * hh];
    *reinterpret_cast<float4*>(s1v + 4 * hh) = *reinterpret_cast<const float4*>(s1 + t * H + c);
    *reinterpret_cast<float4*>(wpv + 4 * hh) = *reinterpret_cast<const float4*>(wpost + c);
    *reinterpret_cast<float4*>(alv + 4 * hh) = *reinterpret_cast<const float4*>(al + c);
    *reinterpret_cast<float4*>(bev + 4 * hh) = *reinterpret_cast<const float4*>(be + c);
    *reinterpret_cast<float4*>(wnv + 4 * hh) = *reinterpret_cast<const float4*>(wnext + c);
  }
  pdl_wait();
  STAMP(9);
  float f[8];
  float ss = 0.f;
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int c = cs[4 * hh];
    float4 y = make_float4(0.f, 0.f, 0.f, 0.f);
    if (c < nf) {
      y = *reinterpret_cast<const float4*>(yf + t * nf + c);
      if (zero) *reinterpret_cast<float4*>(yf + t * nf + c) = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    f[4 * hh] = y.x * wpv[4 * hh]; f[4 * hh + 1] = y.y * wpv[4 * hh + 1];
    f[4 * hh + 2] = y.z * wpv[4 * hh + 2]; f[4 * hh + 3] = y.w * wpv[4 * hh + 3];
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) ss += f[i] * f[i];
  const float rf = rsqrtf(block_sum<32>(ss, red) * (1.0f / H) + 1e-8f);
  float v[8];
  float s2s = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    v[i] = alv[i] * s1v[i] + bev[i] * f[i] * rf;
    s2s += v[i] * v[i];
  }
  const float r = rsqrtf(block_sum<32>(s2s, red) * (1.0f / H) + 1e-5f);
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int c = cs[4 * half];
    const float* w4 = wnv + 4 * half;
    *reinterpret_cast<float4*>(s2 + t * H + c) = make_float4(v[4 * half], v[4 * half + 1], v[4 * half + 2], v[4 * half + 3]);
    __nv_bfloat162 p0 = __floats2bfloat162_rn(v[4 * half] * r * w4[0], v[4 * half + 1] * r * w4[1]);
    __nv_bfloat162 p1 = __floats2bfloat162_rn(v[4 * half + 2] * r * w4[2], v[4 * half + 3] * r * w4[3]);
    *reinterpret_cast<__nv_bfloat162*>(hid + t * H + c) = p0;
    *reinterpret_cast<__nv_bfloat162*>(hid + t * H + c + 2) = p1;
  }
  STAMP(12);
}
}





namespace dl {
namespace cgx = cooperative_groups;
constexpr int CL = 8;
__device__ __forceinline__ void wait_producer(const unsigned* gate, unsigned expected) {
  if (gate) {
    cgx::cluster_group cl = cgx::this_cluster();
    if (cl.block_rank() == 0 && threadIdx.x == 0) {
      unsigned v;
      asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(gate) : "memory");
      while (v < expected) {
        __nanosleep(512);
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(gate) : "memory");
      }
      __threadfence();
    }
    cl.sync();
    __threadfence();
  } else {
    pdl_wait();
  }
}
__device__ __forceinline__ void release_gate(unsigned* gate, unsigned* gctr) {
  if (gate && threadIdx.x == 0) {
    if (atomicAdd(gctr, 1u) == gridDim.x - 1) { *gctr = 0u; atomicExch(gate, 0u); }
  }
}
__device__ __forceinline__ float cluster_sum(float v, float* red, int slot) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  __shared__ float part[2];
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  if (threadIdx.x == 0) {
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) s += red[i];
    part[slot] = s;
  }
  cgx::cluster_group cl = cgx::this_cluster();
  cl.sync();
  float tot = 0.f;
#pragma unroll
  for (int r = 0; r < CL; ++r) tot += *cl.map_shared_rank(&part[slot], r);
  return tot;
}
__global__ void __cluster_dims__(CL, 1, 1) __launch_bounds__(128)
routing_cl_kernel(float* __restrict__ lg, int ldl, int lo_off, int zero, float* __restrict__ pp, int ldp,
                  const float* __restrict__ bias, float multiplier, float route_scale, float eps,
                  const int* __restrict__ local_start, const float* __restrict__ wexp, int* __restrict__ ids,
                  int* __restrict__ lids, float* __restrict__ tw, __nv_bfloat16* __restrict__ xmoe, unsigned* gate,
                  unsigned expected, unsigned* gctr) {
  __shared__ float red[8], sb[256], ssc[256];
  __shared__ float part[1];
  const size_t t = blockIdx.x / CL;
  const int rank = blockIdx.x % CL, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int c = rank * 512 + tid * 4;
  pdl_trigger();
  const float4 wx = *reinterpret_cast<const float4*>(wexp + c);
  float b0 = 0.f, b1 = 0.f;
  if (rank == 0) { b0 = bias[tid]; b1 = bias[tid + 128]; }
  const int ls = *local_start;
  wait_producer(gate, expected);
  float* prow = pp + t * ldp;
  const float4 pv = *reinterpret_cast<const float4*>(prow + c);
  if (zero) *reinterpret_cast<float4*>(prow + c) = make_float4(0.f, 0.f, 0.f, 0.f);
  float ss = pv.x * pv.x + pv.y * pv.y + pv.z * pv.z + pv.w * pv.w;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if (lane == 0) red[warp] = ss;
  if (rank == 0) {
    float* row = lg + t * ldl;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int e = tid + 128 * k;
      const float logit = lo_off ? row[e] + row[lo_off + e] : row[e];
      if (zero) { row[e] = 0.f; if (lo_off) row[lo_off + e] = 0.f; }
      const float sc = 1.0f / (1.0f + expf(-logit * multiplier));
      ssc[e] = sc;
      sb[e] = sc + (k ? b1 : b0);
    }
  }
  __syncthreads();
  if (tid == 0) part[0] = red[0] + red[1] + red[2] + red[3];
  cgx::cluster_group cl = cgx::this_cluster();
  cl.sync();
  float tot = 0.f;
#pragma unroll
  for (int r = 0; r < CL; ++r) tot += *cl.map_shared_rank(&part[0], r);
  const float rr = rsqrtf(tot * (1.0f / 4096) + 1e-5f);
  __nv_bfloat162* xp = reinterpret_cast<__nv_bfloat162*>(xmoe + t * 4096 + c);
  xp[0] = __floats2bfloat162_rn(pv.x * rr * wx.x, pv.y * rr * wx.y);
  xp[1] = __floats2bfloat162_rn(pv.z * rr * wx.z, pv.w * rr * wx.w);
  if (rank == 0 && warp == 0) {
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = sb[lane + 32 * i];
    int sel[8];
    float tsum = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float bv = v[0]; int bi = 0;
#pragma unroll
      for (int i = 1; i < 8; ++i) if (v[i] > bv) { bv = v[i]; bi = i; }
      int bidx = lane + 32 * bi;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bidx, o);
        if (ov > bv || (ov == bv && oi < bidx)) { bv = ov; bidx = oi; }
      }
      sel[k] = bidx;
      if ((bidx & 31) == lane) {
#pragma unroll
        for (int i = 0; i < 8; ++i) if (i == (bidx >> 5)) v[i] = -INFINITY;
      }
      tsum += ssc[bidx];
    }
    if (lane < 8) {
      int my = sel[0];
#pragma unroll
      for (int k = 1; k < 8; ++k) if (lane == k) my = sel[k];
      const int d = (my - ls) & 255;
      ids[t * 8 + lane] = my;
      lids[t * 8 + lane] = d < 32 ? d : -1;
      tw[t * 8 + lane] = ssc[my] / (tsum + eps) * route_scale;
    }
  }
  cl.sync();
  release_gate(gate, gctr);
}
}
#define WG_NEWPLAN 0
#define WG_BN256 0

#include <cuda.h>




namespace bf16proj {
__device__ __forceinline__ uint32_t wg_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void wg_mbar_wait(uint32_t mb, uint32_t par) {
  asm volatile("{ .reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra W; }"
               :: "r"(mb), "r"(par) : "memory");
}
__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wgmma_n128(float* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(da), "l"(db), "r"(scale_d));
}
__device__ __forceinline__ void wgmma_n256(float* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %130, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, %128, %129, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
      : "l"(da), "l"(db), "r"(scale_d));
}
template <int BN> __device__ __forceinline__ void wgmma_bn(float* d, uint64_t da, uint64_t db, int sc) {
  if constexpr (BN == 128) wgmma_n128(d, da, db, sc);
  else wgmma_n256(d, da, db, sc);
}
template <bool F32OUT>
__device__ __forceinline__ void wg_store(void* out, size_t i, float v) {
  if (F32OUT) ((float*)out)[i] = v;
  else ((__nv_bfloat16*)out)[i] = __float2bfloat16_rn(v);
}
template <bool F32OUT>
__device__ __forceinline__ void wg_store8(void* out, size_t i, float4 a, float4 b) {
  if (F32OUT) {
    ((float4*)((float*)out + i))[0] = a;
    ((float4*)((float*)out + i))[1] = b;
  } else {
    __nv_bfloat162 h[4] = {__floats2bfloat162_rn(a.x, a.y), __floats2bfloat162_rn(a.z, a.w),
                           __floats2bfloat162_rn(b.x, b.y), __floats2bfloat162_rn(b.z, b.w)};
    *(uint4*)((__nv_bfloat16*)out + i) = *(uint4*)h;
  }
}
__device__ __forceinline__ void wg_cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__global__ void wg_repack_kernel(const __nv_bfloat16* __restrict__ W, int n, int kw, uint4* __restrict__ out) {
  const long t = blockIdx.x * (long)blockDim.x + threadIdx.x;
  const int nkb = kw / 64;
  const long total = (long)n * kw / 8;
  if (t >= total) return;
  const int j = t & 7, i = (t >> 3) & 127;
  const long tk = t >> 10;
  const int r = (int)(tk / nkb), kb = (int)(tk % nkb);
  const int src_chunk = j ^ (i & 7);
  out[t] = *(const uint4*)(W + (size_t)(r * 128 + i) * kw + kb * 64 + src_chunk * 8);
}
inline void wg_repack(const __nv_bfloat16* W, int n, int kw, void* out, cudaStream_t st) {
  long total = (long)n * kw / 8;
  wg_repack_kernel<<<(unsigned)((total + 255) / 256), 256, 0, st>>>(W, n, kw, (uint4*)out);
}
struct WgParams {
  const __nv_bfloat16* wt;
  void* out;
  float* ws;
  unsigned* arrive;
  unsigned* gen;
  int m, n, kx, kw, S;
  int cluster;
  int pb16 = 0;
};
constexpr int WG_BM = 128, WG_BK = 64, WG_PS = WG_BM + 4;
constexpr uint32_t WG_ABYTES = WG_BM * WG_BK * 2;
template <int BN> __host__ __device__ constexpr int wg_st() { return BN == 256 ? 4 : 6; }
template <int BN> __host__ __device__ constexpr uint32_t wg_bbytes() { return BN * WG_BK * 2; }
template <int BN> __host__ __device__ constexpr size_t wg_smem() {
  return (size_t)wg_st<BN>() * (WG_ABYTES + wg_bbytes<BN>()) + 1024 + 2 * 8 * wg_st<BN>();
}
template <int BN, bool F32OUT>
__global__ void __launch_bounds__(384, 1) wg_kernel(const __grid_constant__ CUtensorMap tmX, const WgParams p) {
  constexpr int ST = wg_st<BN>();
  constexpr uint32_t WG_BBYTES = wg_bbytes<BN>();
  extern __shared__ __align__(1024) unsigned char wg_smem_raw[];
  unsigned char* sm = wg_smem_raw + ((1024u - ((uint32_t)wg_smem_u32(wg_smem_raw) & 1023u)) & 1023u);
  const uint32_t sA = wg_smem_u32(sm), sB = sA + ST * WG_ABYTES;
  const uint32_t full = sB + ST * WG_BBYTES, empty = full + ST * 8;
  const int tile = blockIdx.x, s = blockIdx.y;
  const int nkb = p.kw / WG_BK;
  const int kb0 = (int)((long)s * nkb / p.S), kb1 = (int)((long)(s + 1) * nkb / p.S), nk = kb1 - kb0;
  const int wg = threadIdx.x >> 7;
  const bool gsplit = p.S > 1 && p.cluster == 0;
  const int t0 = blockIdx.z * BN, mm = min(BN, p.m - t0);
  const size_t obase = (size_t)t0 * p.n;
  const int gid = blockIdx.z * gridDim.x + tile;
  float* part = (float*)sm;
  asm volatile("griddepcontrol.launch_dependents;");
  if (threadIdx.x == 0) {
    for (int i = 0; i < ST; i++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 2;" :: "r"(full + i * 8));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 2;" :: "r"(empty + i * 8));
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (p.cluster == 1) wg_cluster_sync();
  if (wg == 0) {
    if (threadIdx.x == 0) {
      for (int i = 0; i < nk; i++) {
        const int st = i % ST;
        if (i >= ST) wg_mbar_wait(empty + st * 8, ((i / ST) - 1) & 1);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(full + st * 8), "r"(WG_ABYTES) : "memory");
        const __nv_bfloat16* src = p.wt + ((size_t)tile * nkb + kb0 + i) * (WG_BM * WG_BK);
        asm volatile("{.reg .b64 pol; createpolicy.fractional.L2::evict_first.b64 pol, 1.0; cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], pol;}"
                     :: "r"(sA + st * WG_ABYTES), "l"(src), "r"(WG_ABYTES), "r"(full + st * 8) : "memory");
      }
    } else if (threadIdx.x == 32) {
      asm volatile("griddepcontrol.wait;" ::: "memory");
      for (int i = 0; i < nk; i++) {
        const int st = i % ST;
        if (i >= ST) wg_mbar_wait(empty + st * 8, ((i / ST) - 1) & 1);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(full + st * 8), "r"(WG_BBYTES) : "memory");
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                     :: "r"(sB + st * WG_BBYTES), "l"(&tmX), "r"(((kb0 + i) * WG_BK) % p.kx), "r"(t0), "r"(full + st * 8) : "memory");
      }
    }
  } else {
    const int c = wg - 1;
    float acc[BN / 2];
#pragma unroll
    for (int i = 0; i < BN / 2; i++) acc[i] = 0.f;
    for (int i = 0; i < nk; i++) {
      const int st = i % ST;
      wg_mbar_wait(full + st * 8, (i / ST) & 1);
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      uint64_t da = wg_desc(sA + st * WG_ABYTES + c * 64 * 128), db = wg_desc(sB + st * WG_BBYTES);
#pragma unroll
      for (int kk = 0; kk < WG_BK / 16; kk++) wgmma_bn<BN>(acc, da + 2 * kk, db + 2 * kk, 1);
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      if (i > 0 && (threadIdx.x & 127) == 0)
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(empty + ((i - 1) % ST) * 8) : "memory");
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
    for (int r = 0; r < BN / 2; r++) asm volatile("" : "+f"(acc[r])::"memory");
    const int w4 = (threadIdx.x >> 5) & 3, lane = threadIdx.x & 31;
    const int rl = c * 64 + w4 * 16 + (lane >> 2);
    if (gsplit) {
      asm volatile("griddepcontrol.wait;" ::: "memory");
      float* dst = p.ws + (size_t)s * p.m * p.n + obase + tile * WG_BM;
#pragma unroll
      for (int j = 0; j < BN / 8; j++)
#pragma unroll
        for (int e = 0; e < 4; e++) {
          int tok = j * 8 + (lane & 3) * 2 + (e & 1);
          if (tok < mm) __stcg(dst + (size_t)tok * p.n + rl + (e >> 1) * 8, acc[j * 4 + e]);
        }
    } else {
      asm volatile("bar.sync 1, 256;" ::: "memory");
#pragma unroll
      for (int j = 0; j < BN / 8; j++)
#pragma unroll
        for (int e = 0; e < 4; e++) {
          int tok = j * 8 + (lane & 3) * 2 + (e & 1);
          part[tok * WG_PS + rl + (e >> 1) * 8] = acc[j * 4 + e];
        }
    }
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (!gsplit) {
    __syncthreads();
    if (F32OUT && p.cluster == 2 && p.pb16 && tile >= 4) {
      for (int e = threadIdx.x; e < mm * (WG_BM / 8); e += blockDim.x) {
        int tok = e / (WG_BM / 8), r = (e - tok * (WG_BM / 8)) * 8;
        const float4 v0 = *(const float4*)(part + tok * WG_PS + r), v1 = *(const float4*)(part + tok * WG_PS + r + 4);
        __nv_bfloat162 b[4] = {__floats2bfloat162_rn(v0.x, v0.y), __floats2bfloat162_rn(v0.z, v0.w),
                               __floats2bfloat162_rn(v1.x, v1.y), __floats2bfloat162_rn(v1.z, v1.w)};
        const uint32_t* bw = reinterpret_cast<const uint32_t*>(b);
        __nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>((float*)p.out + obase + (size_t)tok * p.n + 512) + (tile - 4) * WG_BM + r;
        asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};" :: "l"(o), "r"(bw[0]), "r"(bw[1]), "r"(bw[2]), "r"(bw[3])
                     : "memory");
      }
      return;
    }
    if (F32OUT && p.cluster == 2) {
      for (int e = threadIdx.x; e < mm * (WG_BM / 4); e += blockDim.x) {
        int tok = e / (WG_BM / 4), r = (e - tok * (WG_BM / 4)) * 4;
        const float4 v = *(const float4*)(part + tok * WG_PS + r);
        float* o = (float*)p.out + obase + (size_t)tok * p.n + tile * WG_BM + r;
        asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(o), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                     : "memory");
      }
      return;
    }
    if (p.S == 1) {
      for (int e = threadIdx.x; e < mm * (WG_BM / 8); e += blockDim.x) {
        int tok = e / (WG_BM / 8), r = (e - tok * (WG_BM / 8)) * 8;
        const float4* src = (const float4*)(part + tok * WG_PS + r);
        wg_store8<F32OUT>(p.out, obase + (size_t)tok * p.n + tile * WG_BM + r, src[0], src[1]);
      }
      return;
    }
    wg_cluster_sync();
    const int tot = WG_BM / 4 * mm, share = (tot + p.S - 1) / p.S;
    const int ea = s * share, eb = min(tot, ea + share);
    for (int e = ea + threadIdx.x; e < eb; e += blockDim.x) {
      int tok = e / (WG_BM / 4), r = (e - tok * (WG_BM / 4)) * 4;
      uint32_t la = wg_smem_u32(part + tok * WG_PS + r);
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int j = 0; j < p.S; j++) {
        uint32_t ra;
        float4 x;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(la), "r"(j));
        asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(x.x), "=f"(x.y), "=f"(x.z), "=f"(x.w) : "r"(ra) : "memory");
        v.x += x.x; v.y += x.y; v.z += x.z; v.w += x.w;
      }
      const size_t o = obase + (size_t)tok * p.n + tile * WG_BM + r;
      if (F32OUT) *(float4*)((float*)p.out + o) = v;
      else {
        __nv_bfloat162 h[2] = {__floats2bfloat162_rn(v.x, v.y), __floats2bfloat162_rn(v.z, v.w)};
        *(uint2*)((__nv_bfloat16*)p.out + o) = *(uint2*)h;
      }
    }
    wg_cluster_sync();
    return;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned g0, old;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(g0) : "l"(p.gen + gid) : "memory");
    asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;" : "=r"(old) : "l"(p.arrive + gid), "r"((unsigned)(p.S - 1)) : "memory");
    if (old == (unsigned)(p.S - 1)) {
      asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(p.gen + gid) : "memory");
    } else {
      unsigned gv;
      do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(gv) : "l"(p.gen + gid) : "memory");
      } while (gv == g0);
    }
  }
  __syncthreads();
  const int tot = WG_BM / 4 * mm, share = (tot + p.S - 1) / p.S;
  const int ea = s * share, eb = min(tot, ea + share);
  const size_t sstride = (size_t)p.m * p.n;
  for (int e = ea + threadIdx.x; e < eb; e += blockDim.x) {
    int tok = e / (WG_BM / 4), r = tile * WG_BM + (e - tok * (WG_BM / 4)) * 4;
    const float* src = p.ws + (size_t)(t0 + tok) * p.n + r;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    int j = 0;
    for (; j + 8 <= p.S; j += 8) {
      float4 x[8];
#pragma unroll
      for (int u = 0; u < 8; u++) x[u] = __ldcg((const float4*)(src + (size_t)(j + u) * sstride));
#pragma unroll
      for (int u = 0; u < 8; u++) { v.x += x[u].x; v.y += x[u].y; v.z += x[u].z; v.w += x[u].w; }
    }
    for (; j < p.S; j++) {
      float4 x = __ldcg((const float4*)(src + (size_t)j * sstride));
      v.x += x.x; v.y += x.y; v.z += x.z; v.w += x.w;
    }
    const size_t o = obase + (size_t)tok * p.n + r;
    if (F32OUT) *(float4*)((float*)p.out + o) = v;
    else {
      __nv_bfloat162 h[2] = {__floats2bfloat162_rn(v.x, v.y), __floats2bfloat162_rn(v.z, v.w)};
      *(uint2*)((__nv_bfloat16*)p.out + o) = *(uint2*)h;
    }
  }
}
typedef CUresult (*TmEncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                               const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                               CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
inline TmEncodeFn tm_encode_fn() {
  static TmEncodeFn fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&fn, 12000, cudaEnableDefault, &q);
  }
  return fn;
}
inline bool tm_2d(CUtensorMap* tm, const void* base, int rows, int cols, int box_rows) {
  cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows}, strides[1] = {(cuuint64_t)cols * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_rows}, es[2] = {1, 1};
  return tm_encode_fn()(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)base, dims, strides, box, es,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}
inline int wg_max_clusters(int cs) {
  static int cache[9] = {0};
  if (cs < 1 || cs > 8) return 0;
  if (!cache[cs]) {
    auto k = wg_kernel<128, false>;
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)wg_smem<128>()); cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(cs * 16);
    cfg.blockDim = dim3(384);
    cfg.dynamicSmemBytes = wg_smem<128>();
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = cs;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    int n = 0;
    if (cudaOccupancyMaxActiveClusters(&n, k, &cfg) != cudaSuccess) n = -1;
    cache[cs] = n;
  }
  return cache[cs];
}
inline void wg_plan(int mc, int n, int kw, int nsm, size_t ws_floats, int BN, int& S, int& cluster, bool f32out) {
  const int tiles = n / WG_BM * ((mc + BN - 1) / BN), nkb = kw / WG_BK;
  if (WG_NEWPLAN && !f32out && mc <= 128) {
    S = std::max(1, std::min(nkb / 4, std::min(nsm, 128) / tiles));
    while (S > 1 && (size_t)S * mc * n > ws_floats) S--;
    cluster = S > 1 && S <= 2 && wg_max_clusters(S) >= tiles ? 1 : 0;
    return;
  }
  cluster = 0;
  S = std::max(1, std::min(nkb / 16, nsm / tiles));
  if (S > 8) {
    S = std::max(1, std::min(nkb / 4, nsm / tiles));
    while (S > 1 && (size_t)S * mc * n > ws_floats) S--;
    return;
  }
  for (; S > 1; S--)
    if (wg_max_clusters(S) >= tiles) break;
  cluster = S > 1;
}
template <int BN, bool F32>
inline void wg_launch(const CUtensorMap& tx, const WgParams& p, int tiles, int tt, bool pdl,
                      cudaStream_t st) {
  static bool attr = false;
  auto k = wg_kernel<BN, F32>;
  if (!attr) {
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)wg_smem<BN>()); cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    attr = true;
  }
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(tiles, p.S, tt);
  cfg.blockDim = dim3(384);
  cfg.dynamicSmemBytes = wg_smem<BN>();
  cfg.stream = st;
  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 1;
  at[0].val.clusterDim.y = p.cluster == 1 ? p.S : 1;
  at[0].val.clusterDim.z = 1;
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = pdl ? 2 : 1;
  cudaLaunchKernelEx(&cfg, k, tx, p);
}
static bool wgss_nomemset = false;
static bool wg_pool16 = false, wg_pool16_used = false;
inline bool wg_gemm(const __nv_bfloat16* Wt, const __nv_bfloat16* x, void* out, bool f32out, float* ws, size_t ws_floats,
                    unsigned* sync, int m, int n, int kx, int kw, int nsm, cudaStream_t st, bool pdl = false,
                    const int* forced = nullptr, int xrows = 0) {
  if (n % WG_BM || kw % WG_BK || kx % WG_BK) return false;
  for (int m0 = 0; m0 < m; m0 += 256) {
    const int mc = std::min(256, m - m0), tiles = n / WG_BM;
    int BN = WG_BN256 && mc > 128 ? 256 : 128;
    if (forced) BN = forced[2];
    const int tt = (mc + BN - 1) / BN;
    int S, cluster;
    wg_plan(mc, n, kw, nsm, ws_floats, BN, S, cluster, f32out);
    if (f32out && !cluster && S > 1) cluster = 2;
    if (forced) { S = forced[0]; cluster = forced[1]; }
    if (cluster == 2 && !f32out) return false;
    if (S > 1 && cluster == 0 && tiles * tt * S > nsm) return false;
    if (cluster == 2 && !wgss_nomemset) cudaMemsetAsync((float*)out + (size_t)m0 * n, 0, (size_t)mc * n * sizeof(float), st);
    CUtensorMap tx;
    if (!tm_2d(&tx, x + (size_t)m0 * kx, (xrows && m <= 256) ? xrows : mc, kx, BN)) return false;
    WgParams p;
    p.out = f32out ? (void*)((float*)out + (size_t)m0 * n) : (void*)((__nv_bfloat16*)out + (size_t)m0 * n);
    p.wt = Wt; p.ws = ws; p.arrive = sync; p.gen = sync + nsm;
    p.m = mc; p.n = n; p.kx = kx; p.kw = kw; p.S = S; p.cluster = cluster;
    p.pb16 = (wg_pool16 && f32out && cluster == 2 && n == 4608 && m <= 256) ? 1 : 0;
    wg_pool16_used = p.pb16;
    if (BN == 128) { if (f32out) wg_launch<128, true>(tx, p, tiles, tt, pdl, st); else wg_launch<128, false>(tx, p, tiles, tt, pdl, st); }
    else { if (f32out) wg_launch<256, true>(tx, p, tiles, tt, pdl, st); else wg_launch<256, false>(tx, p, tiles, tt, pdl, st); }
  }
  return true;
}
}





namespace bf16proj {
constexpr int SM_BK = 64, SM_TS = 8, SM_PAD = 72;
constexpr int SM_NCW = 8, SM_NCT = 32 * SM_NCW;
__device__ __forceinline__ void sm_mbar_wait(uint32_t a, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}\n"
               :: "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void sm_ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void sm_mma(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                       uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__global__ void sm_repack_kernel(const __nv_bfloat16* __restrict__ W, int n, int kw, uint4* __restrict__ out) {
  const long t = blockIdx.x * (long)blockDim.x + threadIdx.x;
  if (t >= (long)n * kw / 8) return;
  const int nkb = kw / 64, c = t & 7, i = (t >> 3) & 63;
  const long blk = t >> 9;
  const int r = (int)(blk / nkb), kb = (int)(blk % nkb);
  out[t] = *(const uint4*)(W + (size_t)(r * 64 + i) * kw + kb * 64 + (c ^ (i & 7)) * 8);
}
inline void sm_repack(const __nv_bfloat16* W, int n, int kw, void* out, cudaStream_t st) {
  long total = (long)n * kw / 8;
  sm_repack_kernel<<<(unsigned)((total + 255) / 256), 256, 0, st>>>(W, n, kw, (uint4*)out);
}
struct SmParams {
  const __nv_bfloat16* w;
  const __nv_bfloat16* x;
  void* out;
  float* acc;
  unsigned* cnt;
  int n, kw, kx, T, upc;
  int S;
};
template <int NT, int TS = SM_TS, bool CL = false>
constexpr size_t sm_smem() {
  return (size_t)TS * (64 * SM_BK * 2 + 8 * NT * SM_PAD * 2) + 2 * TS * 8 + (size_t)8 * NT * 68 * 4 + 32 +
         (CL ? ((size_t)8 * NT * 16 + 8) * 16 : 0);
}
template <int NT, bool F32OUT, bool CL, int TS>
__global__ void __launch_bounds__(SM_NCT + 32) sm_kernel(const SmParams p) {
  constexpr int TN = 8 * NT, WB = 64 * SM_BK * 2, XR = SM_PAD * 2;
  extern __shared__ __align__(1024) uint8_t sm_raw[];
  uint8_t* sW = sm_raw;
  uint8_t* sX = sm_raw + TS * WB;
  float* sO = (float*)(sX + TS * TN * XR + 2 * TS * 8);
  volatile int* sflag = (volatile int*)(sO + TN * 68);
  const uint32_t pbar = (uint32_t)__cvta_generic_to_shared(sO + TN * 68) + 8;
  float4* slots = (float4*)(sO + TN * 68 + 8);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int kblocks = p.kw / SM_BK, total = kblocks * (p.n / 64);
  int u0, u1;
  if (CL) {
    const int tl = blockIdx.x / p.S, sl = blockIdx.x % p.S;
    u0 = tl * kblocks + (int)((long)sl * kblocks / p.S);
    u1 = tl * kblocks + (int)((long)(sl + 1) * kblocks / p.S);
  } else {
    u0 = blockIdx.x * p.upc;
    u1 = min(total, u0 + p.upc);
  }
  const int nu = max(0, u1 - u0);
  const uint32_t sW0 = (uint32_t)__cvta_generic_to_shared(sW), sX0 = (uint32_t)__cvta_generic_to_shared(sX);
  const uint32_t full0 = (uint32_t)__cvta_generic_to_shared(sX + TS * TN * XR), empty0 = full0 + TS * 8;
  for (int i = tid; i < TS * TN * XR / 16; i += blockDim.x) ((uint4*)sX)[i] = make_uint4(0, 0, 0, 0);
  if (tid == 0) {
    for (int s = 0; s < TS; ++s) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(full0 + s * 8), "r"(1 + 32));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(empty0 + s * 8), "r"(4));
    }
    if (CL && p.S > 1) {
      const int items = p.T * 16, share = (items + p.S - 1) / p.S, sl = blockIdx.x % p.S;
      const int mine = max(0, min(items, (sl + 1) * share) - sl * share);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(pbar));
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(pbar), "r"((unsigned)(mine * 16 * (p.S - 1))) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  if (CL && p.S > 1) asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;");
  if (warp == SM_NCW) {
    if (nu > 0) {
      const uint8_t* wbase = (const uint8_t*)p.w + (size_t)u0 * WB;
      int kb_x = u0 % kblocks;
      auto xcopy = [&](int st) {
        const int kc = (kb_x * SM_BK) % p.kx;
        for (int c = lane; c < TN * 8; c += 32) {
          const int row = c >> 3, seg = c & 7;
          const bool v = row < p.T;
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                       :: "r"(sX0 + (st * TN + row) * XR + seg * 16),
                          "l"(p.x + (size_t)(v ? row : 0) * p.kx + kc + seg * 8), "r"(v ? 16 : 0));
        }
        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(full0 + st * 8) : "memory");
        if (++kb_x == kblocks) kb_x = 0;
      };
      auto wcopy = [&](int i, int st) {
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(full0 + st * 8), "r"(WB) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     :: "r"(sW0 + st * WB), "l"(wbase + (size_t)i * WB), "r"(WB), "r"(full0 + st * 8) : "memory");
      };
      const int pro = min(nu, TS);
      if (lane == 0)
        for (int i = 0; i < pro; ++i) wcopy(i, i);
      __syncwarp();
      asm volatile("griddepcontrol.wait;" ::: "memory");
      for (int i = 0; i < pro; ++i) xcopy(i);
      for (int i = TS; i < nu; ++i) {
        const int st = i % TS;
        sm_mbar_wait(empty0 + st * 8, ((i / TS) - 1) & 1);
        if (lane == 0) wcopy(i, st);
        __syncwarp();
        xcopy(st);
      }
    } else {
      asm volatile("griddepcontrol.wait;" ::: "memory");
    }
    if (!CL) return;
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (CL && warp == SM_NCW) {
    if (p.S > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    return;
  }
  const int g = lane >> 2, t4 = lane & 3, grp = warp >> 2;
  auto stage_acc = [&](float (&a)[NT][4]) {
    const int rl = (warp & 3) * 16 + g;
    for (int pass = 1; pass >= 0; --pass) {
      if (grp == pass) {
#pragma unroll
        for (int j = 0; j < NT; ++j) {
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int tl = j * 8 + 2 * t4 + h;
            if (pass) { sO[tl * 68 + rl] = a[j][h]; sO[tl * 68 + rl + 8] = a[j][2 + h]; }
            else { sO[tl * 68 + rl] += a[j][h]; sO[tl * 68 + rl + 8] += a[j][2 + h]; }
          }
          a[j][0] = a[j][1] = a[j][2] = a[j][3] = 0.f;
        }
      }
      if (pass) asm volatile("bar.sync 1, %0;" :: "n"(SM_NCT) : "memory");
    }
  };
  float acc[NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
  const int arow = (warp & 3) * 16 + (lane & 15);
  int kb = u0 % kblocks, tile = u0 / kblocks, seg_units = 0;
  for (int i = 0; i < nu; ++i) {
    const int st = i % TS;
    if (((i % TS) & 1) == grp) {
    sm_mbar_wait(full0 + st * 8, (i / TS) & 1);
    const uint32_t wst = sW0 + st * WB + arow * 128;
#pragma unroll
    for (int kp = 0; kp < 2; ++kp) {
      uint32_t a[2][4];
      const int c0 = kp * 4 + (lane >> 4);
      sm_ldsm_x4(wst + ((c0 ^ (arow & 7)) << 4), a[0][0], a[0][1], a[0][2], a[0][3]);
      sm_ldsm_x4(wst + (((c0 + 2) ^ (arow & 7)) << 4), a[1][0], a[1][1], a[1][2], a[1][3]);
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        uint32_t b0, b1, b2, b3;
        sm_ldsm_x4(sX0 + (st * TN + j * 8 + (lane & 7)) * XR + (kp * 32 + (lane >> 3) * 8) * 2, b0, b1, b2, b3);
        sm_mma(acc[j], a[0][0], a[0][1], a[0][2], a[0][3], b0, b1);
        sm_mma(acc[j], a[1][0], a[1][1], a[1][2], a[1][3], b2, b3);
      }
    }
    __syncwarp();
    if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(empty0 + st * 8) : "memory");
    }
    ++seg_units;
    const bool tile_end = (++kb == kblocks);
    if (CL) continue;
    if (tile_end || i + 1 == nu) {
      const int n0 = tile * 64;
      stage_acc(acc);
      asm volatile("bar.sync 1, %0;" :: "n"(SM_NCT) : "memory");
      for (int idx = tid; idx < p.T * 16; idx += SM_NCT) {
        const int tl = idx >> 4, r4 = idx & 15;
        const float4 v = *(const float4*)(sO + tl * 68 + r4 * 4);
        asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                     :: "l"(p.acc + (size_t)tl * p.n + n0 + r4 * 4), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
      }
      asm volatile("bar.sync 1, %0;" :: "n"(SM_NCT) : "memory");
      if (tid == 0) {
        __threadfence();
        const unsigned old = atomicAdd(p.cnt + tile, (unsigned)seg_units);
        const int last = old + seg_units == (unsigned)kblocks;
        if (last) __threadfence();
        *sflag = last;
      }
      asm volatile("bar.sync 1, %0;" :: "n"(SM_NCT) : "memory");
      if (*sflag) {
        for (int idx = tid; idx < p.T * 16; idx += SM_NCT) {
          const int tl = idx >> 4, r4 = idx & 15;
          float* a = p.acc + (size_t)tl * p.n + n0 + r4 * 4;
          const float4 v = __ldcg((const float4*)a);
          __stcg((float4*)a, make_float4(0.f, 0.f, 0.f, 0.f));
          const size_t o = (size_t)tl * p.n + n0 + r4 * 4;
          if (F32OUT) *(float4*)((float*)p.out + o) = v;
          else {
            __nv_bfloat162 hh[2] = {__floats2bfloat162_rn(v.x, v.y), __floats2bfloat162_rn(v.z, v.w)};
            *(uint2*)((__nv_bfloat16*)p.out + o) = *(uint2*)hh;
          }
        }
        if (tid == 0) p.cnt[tile] = 0u;
      }
      seg_units = 0;
      if (tile_end) { kb = 0; ++tile; }
    }
  }
  if (CL) {
    stage_acc(acc);
    asm volatile("bar.sync 1, %0;" :: "n"(SM_NCT) : "memory");
    const int sl = blockIdx.x % p.S, n0 = (blockIdx.x / p.S) * 64;
    auto store4 = [&](int idx, float4 v) {
      const int tl = idx >> 4, r4 = idx & 15;
      const size_t o = (size_t)tl * p.n + n0 + r4 * 4;
      if (F32OUT) *(float4*)((float*)p.out + o) = v;
      else {
        __nv_bfloat162 hh[2] = {__floats2bfloat162_rn(v.x, v.y), __floats2bfloat162_rn(v.z, v.w)};
        *(uint2*)((__nv_bfloat16*)p.out + o) = *(uint2*)hh;
      }
    };
    const int items = p.T * 16;
    if (p.S == 1) {
      for (int idx = tid; idx < items; idx += SM_NCT) store4(idx, *(const float4*)(sO + (idx >> 4) * 68 + (idx & 15) * 4));
      return;
    }
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    const int share = (items + p.S - 1) / p.S;
    for (int e = tid; e < items; e += SM_NCT) {
      const int q = e / share;
      if (q == sl) continue;
      const int slot = (sl < q ? sl : sl - 1) * share + (e - q * share);
      const float4 v = *(const float4*)(sO + (e >> 4) * 68 + (e & 15) * 4);
      uint32_t ra, rb;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"((uint32_t)__cvta_generic_to_shared(slots + slot)), "r"(q));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(pbar), "r"(q));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rb) : "memory");
    }
    sm_mbar_wait(pbar, 0);
    const int ea = sl * share, eb = min(items, ea + share);
    for (int e = ea + tid; e < eb; e += SM_NCT) {
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int q = 0; q < p.S; ++q) {
        const float4 y = q == sl ? *(const float4*)(sO + (e >> 4) * 68 + (e & 15) * 4)
                                 : slots[(q < sl ? q : q - 1) * share + (e - ea)];
        v.x += y.x; v.y += y.y; v.z += y.z; v.w += y.w;
      }
      store4(e, v);
    }
  }
}
inline bool sm_gemm(const void* w, const __nv_bfloat16* x, void* out, bool f32out, float* acc, unsigned* cnt, int m, int n,
                    int kx, int kw, int nsm, cudaStream_t st, bool pdl = false, int force_ctas = 0, int force_S = -1) {
  if (n % 64 || kw % 64 || kx % 64) return false;
  for (int m0 = 0; m0 < m; m0 += 64) {
    const int T = std::min(64, m - m0), NT = T <= 8 ? 1 : T <= 16 ? 2 : T <= 32 ? 4 : 8;
    const size_t smem0 = NT == 1 ? sm_smem<1>() : NT == 2 ? sm_smem<2>() : NT == 4 ? sm_smem<4>() : sm_smem<8>();
    const int total = (kw / SM_BK) * (n / 64);
    int per_sm = std::max(1, std::min(4, (int)((227 * 1024) / (smem0 + 1024))));
    int ctas = force_ctas > 0 ? force_ctas : nsm * per_sm;
    int upc = std::max(2, (total + ctas - 1) / ctas);
    ctas = (total + upc - 1) / upc;
    SmParams p;
    p.w = (const __nv_bfloat16*)w;
    p.x = x + (size_t)m0 * kx;
    p.out = f32out ? (void*)((float*)out + (size_t)m0 * n) : (void*)((__nv_bfloat16*)out + (size_t)m0 * n);
    p.acc = acc; p.cnt = cnt;
    p.n = n; p.kw = kw; p.kx = kx; p.T = T; p.upc = upc;
    const int tiles = n / 64, kb = kw / SM_BK;
    p.S = tiles >= 96 ? (kb <= 16 ? 1 : 2) : (tiles >= 24 && tiles < 48) ? (T <= 16 ? 5 : 6) : 0;
    if (force_S >= 0 && (force_ctas || force_S)) p.S = force_S;
    if (p.S > 0) ctas = tiles * p.S;
    const bool ts7 = p.S > 0 && NT == 4;
    const size_t smem = ts7 ? sm_smem<4, 7, true>()
                        : p.S <= 0 ? smem0
                        : NT == 1 ? sm_smem<1, SM_TS, true>() : NT == 2 ? sm_smem<2, SM_TS, true>() : sm_smem<8, SM_TS, true>();
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(ctas);
    cfg.blockDim = dim3(SM_NCT + 32);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = st;
    cudaLaunchAttribute at[2];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = p.S > 0 ? p.S : 1;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[1].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    cfg.numAttrs = pdl ? 2 : 1;
#define BF16PROJ_SM_CASE(NTV) \
  case NTV: { \
    auto k = p.S > 0 ? (f32out ? sm_kernel<NTV, true, true, SM_TS> : sm_kernel<NTV, false, true, SM_TS>) \
                     : (f32out ? sm_kernel<NTV, true, false, SM_TS> : sm_kernel<NTV, false, false, SM_TS>); \
    if (NTV == 4 && ts7) k = f32out ? sm_kernel<4, true, true, 7> : sm_kernel<4, false, true, 7>; \
    if (p.S > 8) cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); \
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem); cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, 100); \
    cudaLaunchKernelEx(&cfg, k, p); \
    break; \
  }
    switch (NT) { BF16PROJ_SM_CASE(1) BF16PROJ_SM_CASE(2) BF16PROJ_SM_CASE(4) BF16PROJ_SM_CASE(8) }
#undef BF16PROJ_SM_CASE
  }
  return true;
}
}




namespace g_tma {
typedef CUresult (*EncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                                  const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                  CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
inline EncodeTiledFn encode_fn() {
  static EncodeTiledFn fn = nullptr;
  if (!fn) {
    void* f = nullptr;
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &f, 12000, cudaEnableDefault, &q) == cudaSuccess &&
        q == cudaDriverEntryPointSuccess)
      fn = (EncodeTiledFn)f;
  }
  return fn;
}
inline bool make_x_map(CUtensorMap* m, const void* x, int rows, int cols, int box_rows) {
  const EncodeTiledFn f = encode_fn();
  if (!f) return false;
  const cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  const cuuint64_t strides[1] = {(cuuint64_t)cols * 2};
  const cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  const cuuint32_t es[2] = {1, 1};
  return f(m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(x), dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
           CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}
__device__ __forceinline__ void load_x(uint32_t dst, const CUtensorMap* m, int c0, int r0, uint32_t mbar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"(reinterpret_cast<uint64_t>(m)), "r"(c0), "r"(r0), "r"(mbar) : "memory");
}
__device__ __forceinline__ uint32_t xaddr(uint32_t base, int r, int c) { return base + r * 128 + ((c ^ (r & 7)) << 4); }
}


namespace g_bn {
constexpr int BN_H = 8192;
constexpr float BN_EPS_X = 1e-8f, BN_EPS_S = 1e-5f;
struct Part { float D, A, B, C; };
__device__ __forceinline__ void bn_add(Part& q, float s, float x, float al, float be) {
  const float bx = be * x, as = al * s;
  q.D += x * x; q.A += bx * bx; q.B += as * bx; q.C += as * as;
}
__device__ __forceinline__ void bn_finish(const Part& t, float& rx, float& r) {
  rx = rsqrtf(t.D * (1.0f / BN_H) + BN_EPS_X);
  const float ss = t.C + 2.0f * rx * t.B + rx * rx * t.A;
  r = rsqrtf(ss * (1.0f / BN_H) + BN_EPS_S);
}
__device__ __forceinline__ float bn_stream(float s, float x, float al, float be, float rx) { return al * s + be * x * rx; }
__device__ __forceinline__ float bn_out(float s_out, float r, float g) { return s_out * r * g; }
__device__ __forceinline__ void bn_word(unsigned long long* p, float v, unsigned tag) {
  const unsigned long long w = ((unsigned long long)tag << 32) | __float_as_uint(v);
  asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" :: "l"(p), "l"(w) : "memory");
}
__device__ __forceinline__ void bn_ld2(const unsigned long long* p, unsigned long long& a, unsigned long long& b) {
  asm volatile("ld.relaxed.gpu.global.v2.b64 {%0, %1}, [%2];" : "=l"(a), "=l"(b) : "l"(p) : "memory");
}
__device__ __forceinline__ bool bn_tag_ok(unsigned long long w, unsigned tag) { return (unsigned)(w >> 32) == tag; }
__device__ __forceinline__ float bn_payload(unsigned long long w) { return __uint_as_float((unsigned)w); }
__device__ __forceinline__ unsigned bn_ld_gen(const unsigned* p) {
  unsigned v;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void bn_st_gen(unsigned* p, unsigned v) {
  asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
}





namespace dlwg {
using namespace bf16proj;
constexpr int OB_BN = 128, OB_N = 8192, OB_TILES = OB_N / WG_BM, OB_KW = 1024;
constexpr int OB_MAXT = 256;
struct ObParams {
  const float* s;
  const float* al;
  const float* be;
  const float* wpre;
  float* s1;
  __nv_bfloat16* h;
  unsigned long long* xb;
  unsigned long long* xr;
  unsigned* gen;
  float4* zr = nullptr;
  int zn4 = 0;
  float4* zr2 = nullptr;
  int zn42 = 0;
};
__device__ __forceinline__ void ob_backoff() { __nanosleep(200); }
constexpr int OBB_ST = 4;
inline size_t obb_smem() { return (size_t)OBB_ST * (WG_ABYTES + wg_bbytes<OB_BN>()) + (size_t)OB_BN * 128 * 4 + 1024 + 2 * 8 * OBB_ST + 16; }
__global__ void __launch_bounds__(384, 1) wg_ob1b_kernel(const __grid_constant__ CUtensorMap tmX, const WgParams p,
                                                          const ObParams q) {
  constexpr int BN = OB_BN, ST = OBB_ST;
  constexpr uint32_t WG_BBYTES = wg_bbytes<BN>();
  extern __shared__ __align__(1024) unsigned char wg_smem_raw[];
  unsigned char* sm = wg_smem_raw + ((1024u - ((uint32_t)wg_smem_u32(wg_smem_raw) & 1023u)) & 1023u);
  const uint32_t sA = wg_smem_u32(sm), sB = sA + ST * WG_ABYTES;
  float* sS = (float*)(sm + ST * (WG_ABYTES + WG_BBYTES));
  const uint32_t sS0 = wg_smem_u32(sS);
  const uint32_t full = sS0 + BN * 128 * 4, empty = full + ST * 8, sbar = empty + ST * 8;
  const int tile = blockIdx.x, sl = blockIdx.y, S = p.S;
  const int nkb = p.kw / WG_BK;
  const int kb0 = (int)((long)sl * nkb / S), kb1 = (int)((long)(sl + 1) * nkb / S), nk = kb1 - kb0;
  const int wg = threadIdx.x >> 7;
  const int z = blockIdx.z, t0 = z * BN, mm = min(BN, p.m - t0);
  const int per = (mm + S - 1) / S, ta = min(mm, sl * per), tb = min(mm, ta + per), nmy = tb - ta;
  const int cid = tile * S + sl, ncta = gridDim.x * S;
  float* part = (float*)sm;
  float* srx = part + BN * WG_PS;
  float* sr = srx + BN;
  const unsigned tag = g_bn::bn_ld_gen(q.gen + z) + 1;
  const int col = tile * WG_BM + (threadIdx.x & 31) * 4;
  const float4 al4 = *(const float4*)(q.al + col), be4 = *(const float4*)(q.be + col), wp4 = *(const float4*)(q.wpre + col);
  asm volatile("griddepcontrol.launch_dependents;");
  if (threadIdx.x == 0) {
    for (int i = 0; i < ST; i++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 2;" :: "r"(full + i * 8));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 2;" :: "r"(empty + i * 8));
    }
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(sbar));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (S > 1) wg_cluster_sync();
  if (wg == 0) {
    if (threadIdx.x == 0) {
      for (int i = 0; i < nk; i++) {
        const int st = i % ST;
        if (i >= ST) wg_mbar_wait(empty + st * 8, ((i / ST) - 1) & 1);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(full + st * 8), "r"(WG_ABYTES) : "memory");
        const __nv_bfloat16* src = p.wt + ((size_t)tile * nkb + kb0 + i) * (WG_BM * WG_BK);
        asm volatile("{.reg .b64 pol; createpolicy.fractional.L2::evict_first.b64 pol, 1.0; cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], pol;}"
                     :: "r"(sA + st * WG_ABYTES), "l"(src), "r"(WG_ABYTES), "r"(full + st * 8) : "memory");
      }
    } else if (threadIdx.x == 32) {
      asm volatile("griddepcontrol.wait;" ::: "memory");
      for (int i = 0; i < nk; i++) {
        const int st = i % ST;
        if (i >= ST) wg_mbar_wait(empty + st * 8, ((i / ST) - 1) & 1);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(full + st * 8), "r"(WG_BBYTES) : "memory");
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                     :: "r"(sB + st * WG_BBYTES), "l"(&tmX), "r"((kb0 + i) * WG_BK), "r"(t0), "r"(full + st * 8) : "memory");
      }
    } else if (threadIdx.x == 64) {
      if (nmy > 0) {
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(sbar), "r"((uint32_t)(nmy * 512)) : "memory");
        for (int t = 0; t < nmy; t++)
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 512, [%2];"
                       :: "r"(sS0 + t * 512), "l"(q.s + (size_t)(t0 + ta + t) * OB_N + tile * WG_BM), "r"(sbar) : "memory");
      } else {
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(sbar) : "memory");
      }
    }
  } else {
    const int c = wg - 1;
    float acc[BN / 2];
#pragma unroll
    for (int i = 0; i < BN / 2; i++) acc[i] = 0.f;
    for (int i = 0; i < nk; i++) {
      const int st = i % ST;
      wg_mbar_wait(full + st * 8, (i / ST) & 1);
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      uint64_t da = wg_desc(sA + st * WG_ABYTES + c * 64 * 128), db = wg_desc(sB + st * WG_BBYTES);
#pragma unroll
      for (int kk = 0; kk < WG_BK / 16; kk++) wgmma_bn<BN>(acc, da + 2 * kk, db + 2 * kk, 1);
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      if (i > 0 && (threadIdx.x & 127) == 0)
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(empty + ((i - 1) % ST) * 8) : "memory");
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
    for (int r = 0; r < BN / 2; r++) asm volatile("" : "+f"(acc[r])::"memory");
    const int w4 = (threadIdx.x >> 5) & 3, lane = threadIdx.x & 31;
    const int rl = c * 64 + w4 * 16 + (lane >> 2);
    asm volatile("bar.sync 1, 256;" ::: "memory");
#pragma unroll
    for (int j = 0; j < BN / 8; j++)
#pragma unroll
      for (int e = 0; e < 4; e++) {
        int tok = j * 8 + (lane & 3) * 2 + (e & 1);
        part[tok * WG_PS + rl + (e >> 1) * 8] = acc[j * 4 + e];
      }
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  __syncthreads();
  if (S > 1) wg_cluster_sync();
  wg_mbar_wait(sbar, 0);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const uint32_t la0 = wg_smem_u32(part);
  float* sAr = sr + BN;
  auto atile = [&](int tok) {
    const float4 own = *(const float4*)(part + tok * WG_PS + lane * 4);
    if (S == 1) return own;
    float4 x;
    uint32_t ra;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(la0 + (uint32_t)(tok * WG_PS + lane * 4) * 4), "r"(sl ^ 1));
    asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(x.x), "=f"(x.y), "=f"(x.z), "=f"(x.w) : "r"(ra) : "memory");
    const float4 a0 = sl == 0 ? own : x, a1 = sl == 0 ? x : own;
    return make_float4(a0.x + a1.x, a0.y + a1.y, a0.z + a1.z, a0.w + a1.w);
  };
  for (int tok = ta + warp; tok < tb; tok += 12) {
    const float4 a4 = atile(tok);
    if (S > 1) *(float4*)(sAr + (tok - ta) * 128 + lane * 4) = a4;
    const float4 s4 = *(const float4*)(sS + (tok - ta) * 128 + lane * 4);
    g_bn::Part pp{0.f, 0.f, 0.f, 0.f};
    g_bn::bn_add(pp, s4.x, a4.x, al4.x, be4.x); g_bn::bn_add(pp, s4.y, a4.y, al4.y, be4.y);
    g_bn::bn_add(pp, s4.z, a4.z, al4.z, be4.z); g_bn::bn_add(pp, s4.w, a4.w, al4.w, be4.w);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      pp.D += __shfl_xor_sync(0xffffffffu, pp.D, o); pp.A += __shfl_xor_sync(0xffffffffu, pp.A, o);
      pp.B += __shfl_xor_sync(0xffffffffu, pp.B, o); pp.C += __shfl_xor_sync(0xffffffffu, pp.C, o);
    }
    if (lane < 4) {
      const float v = lane == 0 ? pp.D : lane == 1 ? pp.A : lane == 2 ? pp.B : pp.C;
      g_bn::bn_word(q.xb + ((size_t)(t0 + tok) * 4 + lane) * OB_TILES + tile, v, tag);
    }
  }
  __syncthreads();
  if (q.zr && threadIdx.x >= 128) {
    if (DSK_ZDELAY_US) {
      unsigned long long t0_, t1_;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0_));
      do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1_)); } while (t1_ - t0_ < 1000ull * DSK_ZDELAY_US);
    }
    const int nc = gridDim.x * gridDim.y * gridDim.z, ci = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
    for (int i = (int)((long)ci * q.zn4 / nc) + (int)threadIdx.x - 128, b = (int)((long)(ci + 1) * q.zn4 / nc); i < b; i += 256)
      q.zr[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (q.zr2)
      for (int i = (int)((long)ci * q.zn42 / nc) + (int)threadIdx.x - 128, b = (int)((long)(ci + 1) * q.zn42 / nc); i < b; i += 256)
        q.zr2[i] = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  for (int tl = cid + ncta * warp; tl < mm && warp < 4; tl += ncta * 4) {
    const int k = lane >> 3, tb8 = (lane & 7) * 8;
    const unsigned long long* src = q.xb + ((size_t)(t0 + tl) * 4 + k) * OB_TILES + tb8;
    unsigned long long w[8];
    bool ok;
    do {
      ok = true;
#pragma unroll
      for (int u = 0; u < 4; u++) {
        g_bn::bn_ld2(src + 2 * u, w[2 * u], w[2 * u + 1]);
        ok = ok && g_bn::bn_tag_ok(w[2 * u], tag) && g_bn::bn_tag_ok(w[2 * u + 1], tag);
      }
      ok = __all_sync(0xffffffffu, ok);
      if (!ok) ob_backoff();
    } while (!ok);
    float v = 0.f;
#pragma unroll
    for (int u = 0; u < 8; u++) v += g_bn::bn_payload(w[u]);
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    g_bn::Part t;
    t.D = __shfl_sync(0xffffffffu, v, 0); t.A = __shfl_sync(0xffffffffu, v, 8);
    t.B = __shfl_sync(0xffffffffu, v, 16); t.C = __shfl_sync(0xffffffffu, v, 24);
    float rx, r;
    g_bn::bn_finish(t, rx, r);
    if (lane < 2) g_bn::bn_word(q.xr + (size_t)(t0 + tl) * 2 + lane, lane == 0 ? rx : r, tag);
  }
  const int wa = cid == 0 ? 0 : ta, wb = cid == 0 ? mm : tb;
  if (threadIdx.x < wb - wa) {
    const int tok = wa + threadIdx.x;
    unsigned long long w0, w1;
    for (;;) {
      g_bn::bn_ld2(q.xr + (size_t)(t0 + tok) * 2, w0, w1);
      if (g_bn::bn_tag_ok(w0, tag) && g_bn::bn_tag_ok(w1, tag)) break;
      ob_backoff();
    }
    srx[tok] = g_bn::bn_payload(w0);
    sr[tok] = g_bn::bn_payload(w1);
  }
  __syncthreads();
  if (cid == 0 && threadIdx.x == 0) g_bn::bn_st_gen(q.gen + z, tag);
  for (int tok = ta + warp; tok < tb; tok += 12) {
    const float4 a4 = S > 1 ? *(const float4*)(sAr + (tok - ta) * 128 + lane * 4) : atile(tok);
    const float4 s4 = *(const float4*)(sS + (tok - ta) * 128 + lane * 4);
    const size_t o = (size_t)(t0 + tok) * OB_N + col;
    const float rx = srx[tok], r = sr[tok];
    float4 v;
    v.x = g_bn::bn_stream(s4.x, a4.x, al4.x, be4.x, rx); v.y = g_bn::bn_stream(s4.y, a4.y, al4.y, be4.y, rx);
    v.z = g_bn::bn_stream(s4.z, a4.z, al4.z, be4.z, rx); v.w = g_bn::bn_stream(s4.w, a4.w, al4.w, be4.w, rx);
    *(float4*)(q.s1 + o) = v;
    __nv_bfloat162 hh[2] = {__floats2bfloat162_rn(g_bn::bn_out(v.x, r, wp4.x), g_bn::bn_out(v.y, r, wp4.y)),
                            __floats2bfloat162_rn(g_bn::bn_out(v.z, r, wp4.z), g_bn::bn_out(v.w, r, wp4.w))};
    *(uint2*)(q.h + o) = *(uint2*)hh;
  }
  if (S > 1) wg_cluster_sync();
}
inline bool wg_ob1b(const __nv_bfloat16* Wt, const __nv_bfloat16* x, int m, const ObParams& q, cudaStream_t st,
                    bool pdl = true) {
  if (m > OB_MAXT || m < 1) return false;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(wg_ob1b_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)obb_smem()); cudaFuncSetAttribute(wg_ob1b_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    attr = true;
  }
  CUtensorMap tx;
  if (!tm_2d(&tx, x, m > 32 ? (m + OB_BN - 1) / OB_BN * OB_BN : m, OB_KW, OB_BN)) return false;
  const int tt = (m + OB_BN - 1) / OB_BN, S = tt == 1 ? 2 : 1;
  WgParams p{};
  p.wt = Wt; p.m = m; p.n = OB_N; p.kx = OB_KW; p.kw = OB_KW; p.S = S; p.cluster = S > 1;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(OB_TILES, S, tt);
  cfg.blockDim = dim3(384);
  cfg.dynamicSmemBytes = obb_smem();
  cfg.stream = st;
  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 1; at[0].val.clusterDim.y = S; at[0].val.clusterDim.z = 1;
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = pdl ? 2 : 1;
  return cudaLaunchKernelEx(&cfg, wg_ob1b_kernel, tx, p, q) == cudaSuccess;
}
}








#define W7_RING_KB 200
#define W7_STMAX 16
#define W7_EXP 0

#define W7_MUTANT 0

#define W7_ROT 0
#define W7_SPLIT_BF16 1
#define W7_FENCE_EACH 1
namespace bf16wg7 {
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_wait(uint32_t mb, uint32_t par) {
  asm volatile("{ .reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra W; }"
               :: "r"(mb), "r"(par) : "memory");
}
#define W7_RARRIVE 0
__device__ __forceinline__ void w7_rarrive(uint32_t remote) {
  if (W7_RARRIVE == 2) asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(remote) : "memory");
  else if (W7_RARRIVE == 1) asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];" :: "r"(remote) : "memory");
  else asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(remote) : "memory");
}
__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ void wgmma_n8(float* d, uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile(
      "{\n.reg .b64 da, db;\n.reg .pred p;\nsetp.eq.u32 p, 1, 1;\nmov.b64 da, {%4, %5};\nmov.b64 db, {%6, %7};\n"
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, da, db, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi));
}
__device__ __forceinline__ void wgmma_n16(float* d, uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile(
      "{\n.reg .b64 da, db;\n.reg .pred p;\nsetp.eq.u32 p, 1, 1;\nmov.b64 da, {%8, %9};\nmov.b64 db, {%10, %11};\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, da, db, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi));
}
__device__ __forceinline__ void wgmma_n32(float* d, uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile(
      "{\n.reg .b64 da, db;\n.reg .pred p;\nsetp.eq.u32 p, 1, 1;\nmov.b64 da, {%16, %17};\nmov.b64 db, {%18, %19};\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, da, db, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi));
}
__device__ __forceinline__ void wgmma_n64(float* d, uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile(
      "{\n.reg .b64 da, db;\n.reg .pred p;\nsetp.eq.u32 p, 1, 1;\nmov.b64 da, {%32, %33};\nmov.b64 db, {%34, %35};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, da, db, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi));
}
__device__ __forceinline__ void wgmma_n128(float* d, uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile(
      "{\n.reg .b64 da, db;\n.reg .pred p;\nsetp.eq.u32 p, 1, 1;\nmov.b64 da, {%64, %65};\nmov.b64 db, {%66, %67};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, da, db, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi));
}
template <int N> __device__ __forceinline__ void wgmma_n(float* d, uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (N == 8) wgmma_n8(d, alo, ahi, blo, bhi);
  else if constexpr (N == 16) wgmma_n16(d, alo, ahi, blo, bhi);
  else if constexpr (N == 32) wgmma_n32(d, alo, ahi, blo, bhi);
  else if constexpr (N == 64) wgmma_n64(d, alo, ahi, blo, bhi);
  else wgmma_n128(d, alo, ahi, blo, bhi);
}
struct P7 {
  const __nv_bfloat16* wt = nullptr;
  __nv_bfloat16* out = nullptr;
  int m = 0, n = 0, k = 0;
  int S = 1;
  int wfirst = 0;
  unsigned long long* stamps = nullptr;
  float* out32 = nullptr;
  int nf32 = 0;
  int nmain = 0, tsl = 0;
  float* tws = nullptr;
  unsigned* tcnt = nullptr;
};
struct W7Tile {
  const float* part;
  int ps, bm, bn;
  int row0, t0, mm;
  int tile, z;
  unsigned rank;
  unsigned char* scratch;
  unsigned scratch_bytes;
};
struct W7Plain { struct Params {}; };
struct W7StoreBf16 {
  struct Params { __nv_bfloat16* out; int n; };
  __device__ static void run(const W7Tile& t, const Params& q) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    for (int e = threadIdx.x; e < t.mm * (t.bm / 8); e += blockDim.x) {
      const int tok = e / (t.bm / 8), r = (e - tok * (t.bm / 8)) * 8;
      const float4 a = *(const float4*)(t.part + tok * t.ps + r), b = *(const float4*)(t.part + tok * t.ps + r + 4);
      __nv_bfloat162 h[4] = {__floats2bfloat162_rn(a.x, a.y), __floats2bfloat162_rn(a.z, a.w),
                             __floats2bfloat162_rn(b.x, b.y), __floats2bfloat162_rn(b.z, b.w)};
      *(uint4*)(q.out + (size_t)(t.t0 + tok) * q.n + t.row0 + r) = *(uint4*)h;
    }
  }
};
struct W7SplitStore {
  struct Params { __nv_bfloat16* out; int n; float* out32 = nullptr; int nf32 = 0; };
  __device__ static void run(const W7Tile& t, const Params& q) {
    constexpr int SMAX = 8;
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    const int S = gridDim.y, sl = blockIdx.y;
    const int per = t.bm / 8, items = t.mm * per, share = (items + S - 1) / S;
    const int ea = sl * share, eb = min(items, ea + share);
    const uint32_t la = smem_u32(t.part);
    uint32_t rb[SMAX];
#pragma unroll
    for (int j = 0; j < SMAX; j++)
      if (j < S) asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb[j]) : "r"(la), "r"(j));
    asm volatile("griddepcontrol.wait;" ::: "memory");
    for (int e = ea + (int)threadIdx.x; e < eb; e += blockDim.x) {
      const int tok = e / per, r = (e - tok * per) * 8;
      float4 a[SMAX], b[SMAX];
      if (W7_SPLIT_BF16) {
        const uint32_t off = (uint32_t)(tok * t.ps + r) * 2;
        uint4 h[SMAX];
#pragma unroll
        for (int j = 0; j < SMAX; j++)
          if (j < S) asm volatile("ld.shared::cluster.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(h[j].x), "=r"(h[j].y), "=r"(h[j].z), "=r"(h[j].w) : "r"(rb[j] + off) : "memory");
#pragma unroll
        for (int j = 0; j < SMAX; j++)
          if (j < S) {
            const float2 f0 = __bfloat1622float2(*(__nv_bfloat162*)&h[j].x), f1 = __bfloat1622float2(*(__nv_bfloat162*)&h[j].y);
            const float2 f2 = __bfloat1622float2(*(__nv_bfloat162*)&h[j].z), f3 = __bfloat1622float2(*(__nv_bfloat162*)&h[j].w);
            a[j] = make_float4(f0.x, f0.y, f1.x, f1.y);
            b[j] = make_float4(f2.x, f2.y, f3.x, f3.y);
          }
      } else {
        const uint32_t off = (uint32_t)(tok * t.ps + r) * 4;
#pragma unroll
        for (int j = 0; j < SMAX; j++)
          if (j < S) {
            asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(a[j].x), "=f"(a[j].y), "=f"(a[j].z), "=f"(a[j].w) : "r"(rb[j] + off) : "memory");
            asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(b[j].x), "=f"(b[j].y), "=f"(b[j].z), "=f"(b[j].w) : "r"(rb[j] + off + 16) : "memory");
          }
      }
      float4 u = a[0], v = b[0];
#pragma unroll
      for (int j = 1; j < SMAX; j++)
        if (j < S) {
          u.x += a[j].x; u.y += a[j].y; u.z += a[j].z; u.w += a[j].w;
          v.x += b[j].x; v.y += b[j].y; v.z += b[j].z; v.w += b[j].w;
        }
      if (t.row0 + r < q.nf32) {
        float* o = q.out32 + (size_t)(t.t0 + tok) * q.nf32 + t.row0 + r;
        *(float4*)o = u;
        *(float4*)(o + 4) = v;
      } else {
        __nv_bfloat162 h[4] = {__floats2bfloat162_rn(u.x, u.y), __floats2bfloat162_rn(u.z, u.w),
                               __floats2bfloat162_rn(v.x, v.y), __floats2bfloat162_rn(v.z, v.w)};
        *(uint4*)(q.out + (size_t)(t.t0 + tok) * q.n + t.row0 + r) = *(uint4*)h;
      }
    }
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  }
};
template <int BM, int BN> __host__ __device__ constexpr uint32_t w7_sbytes() { return (uint32_t)(BM + BN) * 64 * 2; }
template <int BM, int BN> __host__ __device__ constexpr int w7_st() {
  return (int)((W7_RING_KB * 1024u) / w7_sbytes<BM, BN>()) < W7_STMAX ? (int)((W7_RING_KB * 1024u) / w7_sbytes<BM, BN>()) : W7_STMAX;
}
template <int BM, int BN> __host__ __device__ constexpr size_t w7_smem() {
  return (size_t)w7_st<BM, BN>() * w7_sbytes<BM, BN>() + 1024 + 16 * w7_st<BM, BN>();
}



#define W7_STAMP(i, who) do { } while (0)

template <int BM, int BN, int MC, class Epi>
__global__ void __launch_bounds__(384, 1) w7_kernel(const __grid_constant__ CUtensorMap tmX, const P7 p,
                                                     const typename Epi::Params q) {
  constexpr bool PLAIN = std::is_same<Epi, W7Plain>::value;
  constexpr int ST = w7_st<BM, BN>();
  constexpr int NW = BM == 128 ? BN : BN / 2;
  constexpr uint32_t AB = BM * 64 * 2, BB = BN * 64 * 2, SB = AB + BB;
  constexpr int RS = 144;
  constexpr int PS = BM + 4;
  static_assert(ST >= 2, "ring");
  static_assert(2 * NW * 272 + BN * 32 <= ST * SB && BN * PS * 4 <= ST * SB, "the epilogue tile fits the ring");
  extern __shared__ __align__(1024) unsigned char w7_raw[];
  unsigned char* sm = w7_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(w7_raw) & 1023u)) & 1023u);
  const uint32_t sA = smem_u32(sm), sB = sA + ST * AB;
  const uint32_t full = sB + ST * BB, empty = full + ST * 8;
  const int wg = __shfl_sync(0xffffffffu, (int)(threadIdx.x >> 7), 0);
  const int rt = blockIdx.x, t0 = blockIdx.z * BN;
  const int pS = p.S > 0 ? p.S : 1;
  const int nkt = p.k >> 6, kb0 = (int)((long)blockIdx.y * nkt / pS), nk = (int)((long)(blockIdx.y + 1) * nkt / pS) - kb0;
  const int tsl = PLAIN ? p.tsl : 0;
  const int trt = tsl ? p.nmain + rt / tsl : 0, tq = tsl ? rt % tsl : 0, tT = tsl ? (rt / tsl) * gridDim.z + blockIdx.z : 0;
  const int kq0 = tsl ? tq * nkt / tsl : 0, ntl = tsl ? (tq + 1) * nkt / tsl - kq0 : 0;
  const int NT = ntl + nk;
  uint32_t rank = 0;
  if (MC) asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  W7_STAMP(0, 0);
  asm volatile("griddepcontrol.launch_dependents;");
  if (threadIdx.x == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&tmX) : "memory");
    for (int i = 0; i < ST; i++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(full + i * 8));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(empty + i * 8), "r"(MC && W7_MUTANT != 1 ? 4 : 2));
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (MC) asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");







  W7_STAMP(1, 0);

  if (wg == 0) {
    if (threadIdx.x == 0) {
      const char* wsrc = (const char*)p.wt + ((size_t)(BM == 128 ? rt : rt >> 1) * nkt + kb0) * 16384 + (BM == 128 ? 0 : (rt & 1) * 8192);
      const int rot = W7_ROT ? (int)(((unsigned)(MC == 2 ? rt >> 1 : rt) * (unsigned)W7_ROT) % (unsigned)nk) : 0;
      auto rk = [&](int i) { const int v = i + rot; return v >= nk ? v - nk : v; };
      const char* wtail = (const char*)p.wt + ((size_t)(BM == 128 ? trt : trt >> 1) * nkt + kq0) * 16384 + (BM == 128 ? 0 : (trt & 1) * 8192);
      auto issue_w = [&](int i, int s) {
        const char* src = i < ntl ? wtail + (size_t)i * 16384 : wsrc + (size_t)rk(i - ntl) * 16384;
        if (MC == 1)
          asm volatile("{.reg .b64 pol; createpolicy.fractional.L2::evict_first.b64 pol, 1.0; cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.L2::cache_hint [%0], [%1], %2, [%3], %4, pol;}"
                       :: "r"(sA + s * AB + rank * (AB / 2)), "l"(src + rank * (AB / 2)), "r"(AB / 2), "r"(full + s * 8),
                          "h"((unsigned short)3) : "memory");
        else
          asm volatile("{.reg .b64 pol; createpolicy.fractional.L2::evict_first.b64 pol, 1.0; cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], pol;}"
                       :: "r"(sA + s * AB), "l"(src), "r"(AB), "r"(full + s * 8) : "memory");
      };
      auto xcol = [&](int i) { return (i < ntl ? kq0 + i : kb0 + rk(i - ntl)) << 6; };
      auto issue_x = [&](int i, int s) {
        if (MC == 2)
          asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;"
                       :: "r"(sB + s * BB + rank * (BB / 2)), "l"(&tmX), "r"(xcol(i)), "r"(t0 + (int)rank * (BN / 2)),
                          "r"(full + s * 8), "h"((unsigned short)3) : "memory");
        else
          asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                       :: "r"(sB + s * BB), "l"(&tmX), "r"(xcol(i)), "r"(t0), "r"(full + s * 8) : "memory");
      };
      const int pre = W7_EXP == 2 ? 0 : min(p.wfirst, min(ST, NT));
      for (int i = 0; i < pre; i++) {
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(full + i * 8), "r"(SB) : "memory");
        issue_w(i, i);
      }
      asm volatile("griddepcontrol.wait;" ::: "memory");
      int s = 0;
      uint32_t ph = 0;
      for (int i = 0; i < NT; i++) {
        if (i < pre) {
          issue_x(i, s);
        } else {
          if (i >= ST) mbar_wait(empty + s * 8, ph ^ 1);
          if (W7_EXP == 2) {
            asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(full + s * 8) : "memory");
          } else {
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(full + s * 8), "r"(SB) : "memory");
            issue_x(i, s);
            issue_w(i, s);
          }
        }
        if (++s == ST) { s = 0; ph ^= 1; }
      }
      if (MC)
        for (int j = NT > ST ? NT - ST : 0; j < NT; j++) mbar_wait(empty + (j % ST) * 8, (j / ST) & 1);
    }
    __syncwarp();
    if constexpr (requires { Epi::kIdle; }) {
      if (threadIdx.x >= 32) Epi::idle(q, (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x, gridDim.x * gridDim.y * gridDim.z);
    }
    if (PLAIN && tsl && (threadIdx.x >> 5) == 1) {
      asm volatile("bar.sync 4, 288;" ::: "memory");
      if (threadIdx.x == 32) asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(p.tcnt + tT) : "memory");
    }
    if (PLAIN) return;
  } else {
    const int c = wg - 1;
    const uint32_t aoff = BM == 128 ? c * 64 * 128 : 0, boff = BM == 128 ? 0 : c * (BN / 2) * 128;
    const uint32_t alo0 = ((sA + aoff) & 0x3FFFF) >> 4 | (1u << 16), blo0 = ((sB + boff) & 0x3FFFF) >> 4 | (1u << 16);
    const uint32_t dhi = (1024u >> 4) | (1u << 30);
    uint32_t peer_empty = 0;
    if (MC) asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(peer_empty) : "r"(empty), "r"(rank ^ 1u));
    const bool rel = (threadIdx.x & 127) == 0;
    float acc[NW / 2];
#pragma unroll
    for (int i = 0; i < NW / 2; i++) acc[i] = 0.f;
    if (!W7_FENCE_EACH) asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    int s = 0, sp = 0;
    bool pend = false;
    uint32_t ph = 0;
    for (int i = 0; i < NT; i++) {
      mbar_wait(full + s * 8, ph);
      if (i == 0) W7_STAMP(2, 128);
      if (i == NT / 2) W7_STAMP(3, 128);
      if (i == NT - 1) W7_STAMP(4, 128);
      if (W7_FENCE_EACH) asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      const uint32_t alo = alo0 + s * (AB >> 4), blo = blo0 + s * (BB >> 4);
#pragma unroll
      for (int kk = 0; kk < 4; kk++)
        if (W7_EXP != 1) wgmma_n<NW>(acc, alo + 2 * kk, dhi, blo + 2 * kk, dhi);
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      if (W7_MUTANT == 2 && rel) {
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(empty + s * 8) : "memory");
        if (MC) w7_rarrive(peer_empty + s * 8);
      }
      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      if (W7_MUTANT != 2 && pend && rel) {
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(empty + sp * 8) : "memory");
        if (MC && W7_MUTANT != 1) w7_rarrive(peer_empty + sp * 8);
      }
      sp = s;
      pend = true;
      if (PLAIN && i == ntl - 1) {
        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
        if (rel) {
          asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(empty + s * 8) : "memory");
          if (MC) w7_rarrive(peer_empty + s * 8);
        }
        pend = false;
#pragma unroll
        for (int r = 0; r < NW / 2; r++) asm volatile("" : "+f"(acc[r])::"memory");
        const int w4t = (threadIdx.x >> 5) & 3, lnt = threadIdx.x & 31;
        const int rb = (BM == 128 ? c * 64 : 0) + w4t * 16 + (lnt >> 2), tb = (BM == 128 ? 0 : c * (BN / 2)) + (lnt & 3) * 2;
        float* dst = p.tws + (size_t)(tT * tsl + tq) * (BM * BN);
#pragma unroll
        for (int j = 0; j < NW / 8; j++) {
          *(float2*)(dst + (size_t)rb * BN + tb + j * 8) = make_float2(acc[4 * j], acc[4 * j + 1]);
          *(float2*)(dst + (size_t)(rb + 8) * BN + tb + j * 8) = make_float2(acc[4 * j + 2], acc[4 * j + 3]);
        }
#pragma unroll
        for (int r = 0; r < NW / 2; r++) acc[r] = 0.f;
        asm volatile("bar.arrive 4, 288;" ::: "memory");
        if (W7_FENCE_EACH == 0) asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      }
      if (++s == ST) { s = 0; ph ^= 1; }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    if (W7_MUTANT != 2 && pend && rel) {
      asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(empty + sp * 8) : "memory");
      if (MC && W7_MUTANT != 1) w7_rarrive(peer_empty + sp * 8);
    }
    W7_STAMP(5, 128);
#pragma unroll
    for (int r = 0; r < NW / 2; r++) asm volatile("" : "+f"(acc[r])::"memory");
    asm volatile("bar.sync 1, 256;" ::: "memory");
    const int w4 = (threadIdx.x >> 5) & 3, lane = threadIdx.x & 31;
    if constexpr (PLAIN) {
      const uint32_t stg = sA + c * NW * 272;
      const int r0 = rt * BM + (BM == 128 ? c * 64 : 0), tw = t0 + (BM == 128 ? 0 : c * (BN / 2));
      const int tl = threadIdx.x & 127;
      if (r0 < p.nf32) {
        const int rb = w4 * 16 + (lane >> 2), tb = (lane & 3) * 2;
#pragma unroll
        for (int j = 0; j < NW / 8; j++)
#pragma unroll
          for (int e = 0; e < 4; e++)
            asm volatile("st.shared.f32 [%0], %1;" :: "r"(stg + ((tb + j * 8 + (e & 1)) * 68 + rb + (e >> 1) * 8) * 4), "f"(acc[j * 4 + e]) : "memory");
        asm volatile("bar.sync %0, 128;" :: "r"(2 + c) : "memory");
        asm volatile("griddepcontrol.wait;" ::: "memory");
        for (int q = tl; q < NW * 16; q += 128) {
          const int tok = q >> 4, ch = q & 15;
          if (tw + tok < p.m) {
            float4 v;
            asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(stg + tok * 272 + ch * 16));
            *(float4*)(p.out32 + (size_t)(tw + tok) * p.nf32 + r0 + ch * 4) = v;
          }
        }
      } else {
        const int qm = lane >> 3, rr = lane & 7;
        const uint32_t a0 = stg + (8 * (qm >> 1) + rr) * RS + (16 * w4 + 8 * (qm & 1)) * 2;
#pragma unroll
        for (int j2 = 0; j2 < NW / 16; j2++) {
          uint32_t r[4];
#pragma unroll
          for (int u = 0; u < 4; u++) {
            __nv_bfloat162 h = __floats2bfloat162_rn(acc[8 * j2 + 2 * u], acc[8 * j2 + 2 * u + 1]);
            r[u] = *(uint32_t*)&h;
          }
          asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                       :: "r"(a0 + j2 * 16 * RS), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
        }
        if constexpr ((NW / 8) % 2) {
          constexpr int j = NW / 8 - 1;
          uint32_t r[2];
#pragma unroll
          for (int u = 0; u < 2; u++) {
            __nv_bfloat162 h = __floats2bfloat162_rn(acc[4 * j + 2 * u], acc[4 * j + 2 * u + 1]);
            r[u] = *(uint32_t*)&h;
          }
          asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};"
                       :: "r"(stg + (8 * j + rr) * RS + (16 * w4 + 8 * (qm & 1)) * 2), "r"(r[0]), "r"(r[1]) : "memory");
        }
      asm volatile("bar.sync %0, 128;" :: "r"(2 + c) : "memory");
      W7_STAMP(6, 128);
      asm volatile("griddepcontrol.wait;" ::: "memory");
      for (int qq = tl; qq < NW * 8; qq += 128) {
        const int tok = qq >> 3, ch = qq & 7;
        if (tw + tok < p.m) {
          uint4 v;
          asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(stg + tok * RS + ch * 16));
          *(uint4*)(p.out + (size_t)(tw + tok) * p.n + r0 + ch * 8) = v;
        }
      }
      }
      W7_STAMP(7, 128);
      if (PLAIN && tsl) {
        const int ct = threadIdx.x - 128;
        const int ntt = (p.n / BM - p.nmain) * gridDim.z;
        if (ct == 0) {
          unsigned v;
          do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p.tcnt + tT) : "memory"); } while (v < (unsigned)tsl);
        }
        asm volatile("bar.sync 1, 256;" ::: "memory");
        const int R = BM / tsl, rr0 = tq * R;
        const uint32_t stg2 = sA + 2 * NW * 272;
        const bool f32 = trt * BM + rr0 < p.nf32;
        for (int e = ct; e < R * (BN / 4); e += 256) {
          const int row = rr0 + e / (BN / 4), tok = (e % (BN / 4)) * 4;
          float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
          for (int j = 0; j < tsl; j++) {
            const float4 v = __ldcg((const float4*)(p.tws + ((size_t)(tT * tsl + j) * BM + row) * BN + tok));
            a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
          }
          const float f[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
          for (int u = 0; u < 4; u++) {
            if (f32) {
              asm volatile("st.shared.f32 [%0], %1;" :: "r"(stg2 + (tok + u) * 32 + (row - rr0) * 4), "f"(f[u]));
            } else {
              const __nv_bfloat16 h = __float2bfloat16_rn(f[u]);
              asm volatile("st.shared.b16 [%0], %1;" :: "r"(stg2 + (tok + u) * 16 + (row - rr0) * 2), "h"(*(const unsigned short*)&h));
            }
          }
        }
        asm volatile("bar.sync 1, 256;" ::: "memory");
        if (f32) {
          if (t0 + (ct >> 1) < p.m) {
            uint4 v;
            asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(stg2 + ct * 16));
            *(uint4*)(p.out32 + (size_t)(t0 + (ct >> 1)) * p.nf32 + (size_t)trt * BM + rr0 + (ct & 1) * 4) = v;
          }
        } else if (ct < BN && t0 + ct < p.m) {
          uint4 v;
          asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(stg2 + ct * 16));
          *(uint4*)(p.out + (size_t)(t0 + ct) * p.n + (size_t)trt * BM + rr0) = v;
        }
        if (ct == 0) {
          unsigned old;
          asm volatile("atom.relaxed.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(p.tcnt + ntt + tT) : "memory");
          if (old == (unsigned)tsl - 1) {
            p.tcnt[tT] = 0;
            p.tcnt[ntt + tT] = 0;
          }
        }
      }
      return;
    } else if constexpr (std::is_same<Epi, W7SplitStore>::value && W7_SPLIT_BF16) {
      constexpr int LS = (BM + 8) * 2;
      const int qm = lane >> 3, rr = lane & 7, ro = BM == 128 ? c * 64 : 0, to = BM == 128 ? 0 : c * (BN / 2);
      const uint32_t a0 = sA + (to + 8 * (qm >> 1) + rr) * LS + (ro + 16 * w4 + 8 * (qm & 1)) * 2;
#pragma unroll
      for (int j2 = 0; j2 < NW / 16; j2++) {
        uint32_t r[4];
#pragma unroll
        for (int u = 0; u < 4; u++) {
          __nv_bfloat162 h = __floats2bfloat162_rn(acc[8 * j2 + 2 * u], acc[8 * j2 + 2 * u + 1]);
          r[u] = *(uint32_t*)&h;
        }
        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                     :: "r"(a0 + j2 * 16 * LS), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
      }
      if constexpr ((NW / 8) % 2) {
        constexpr int j = NW / 8 - 1;
        uint32_t r[2];
#pragma unroll
        for (int u = 0; u < 2; u++) {
          __nv_bfloat162 h = __floats2bfloat162_rn(acc[4 * j + 2 * u], acc[4 * j + 2 * u + 1]);
          r[u] = *(uint32_t*)&h;
        }
        asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};"
                     :: "r"(sA + (to + 8 * j + rr) * LS + (ro + 16 * w4 + 8 * (qm & 1)) * 2), "r"(r[0]), "r"(r[1]) : "memory");
      }
    } else {
      float* part = (float*)sm;
      const int rb = (BM == 128 ? c * 64 : 0) + w4 * 16 + (lane >> 2), tb = (BM == 128 ? 0 : c * (BN / 2)) + (lane & 3) * 2;
#pragma unroll
      for (int j = 0; j < NW / 8; j++)
#pragma unroll
        for (int e = 0; e < 4; e++) part[(tb + j * 8 + (e & 1)) * PS + rb + (e >> 1) * 8] = acc[j * 4 + e];
    }
  }
  if constexpr (!PLAIN) {
    __syncthreads();
    W7_STAMP(6, 128);
    W7Tile t;
    t.part = (const float*)sm; t.ps = (std::is_same<Epi, W7SplitStore>::value && W7_SPLIT_BF16) ? BM + 8 : PS; t.bm = BM; t.bn = BN;
    t.row0 = rt * BM; t.t0 = t0; t.mm = min(BN, p.m - t0);
    t.tile = rt; t.z = blockIdx.z; t.rank = rank;
    t.scratch = sm + ((BN * PS * 4 + 15) & ~15);
    t.scratch_bytes = ST * SB - ((BN * PS * 4 + 15) & ~15);
    Epi::run(t, q);
    W7_STAMP(7, 128);
  }
}
typedef CUresult (*TmEncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                               const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                               CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
inline TmEncodeFn tm_encode_fn() {
  static TmEncodeFn fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&fn, 12000, cudaEnableDefault, &q);
  }
  return fn;
}
inline bool w7_tmap(CUtensorMap* tm, const void* x, int m, int k, int BN, int MC) {
  cuuint64_t dims[2] = {(cuuint64_t)k, (cuuint64_t)m}, strides[1] = {(cuuint64_t)k * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)(MC == 2 ? BN / 2 : BN)}, es[2] = {1, 1};
  return tm_encode_fn()(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)x, dims, strides, box, es,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}
template <int BM, int BN, int MC, class Epi>
inline cudaError_t w7_launch(const CUtensorMap& tx, const P7& p, const typename Epi::Params& q, bool pdl, cudaStream_t st) {
  static bool attr = false;
  auto k = w7_kernel<BM, BN, MC, Epi>;
  if (!attr) {
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)w7_smem<BM, BN>()); cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    attr = true;
  }
  const int tt = (p.m + BN - 1) / BN;
  if ((MC == 1 && (tt & 1)) || (MC == 2 && ((p.n / BM) & 1)) || (p.S > 1 && MC) || (p.nf32 % 64) || p.nf32 > p.n)
    return cudaErrorInvalidConfiguration;
  cudaLaunchConfig_t cfg{};
  const int pS = p.S > 0 ? p.S : 1;
  cfg.gridDim = dim3(p.tsl ? p.nmain : p.n / BM, pS, tt);
  cfg.blockDim = dim3(384);
  cfg.dynamicSmemBytes = w7_smem<BM, BN>();
  cfg.stream = st;
  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = MC == 2 ? 2 : 1;
  at[0].val.clusterDim.y = pS;
  at[0].val.clusterDim.z = MC == 1 ? 2 : 1;
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = pdl ? 2 : 1;
  return cudaLaunchKernelEx(&cfg, k, tx, p, q);
}
inline int w7_max_clusters(int cs) {
  static int cache[9] = {0};
  if (cs < 1 || cs > 8) return 0;
  if (!cache[cs]) {
    auto k = w7_kernel<128, 128, 0, W7SplitStore>;
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)w7_smem<128, 128>()); cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(cs * 16);
    cfg.blockDim = dim3(384);
    cfg.dynamicSmemBytes = w7_smem<128, 128>();
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = cs;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    int n = 0;
    if (cudaOccupancyMaxActiveClusters(&n, k, &cfg) != cudaSuccess) n = -1;
    cache[cs] = n;
  }
  return cache[cs];
}
struct W7Cfg { int BM, BN, MC, S, nmain, tsl; };
inline W7Cfg w7_plan(int m, int n, int nsm = 132, bool tail_ok = false, int k = 0) {
  if (m <= 32) {
    const int tiles = n / 64;
    W7Cfg d{64, m <= 16 ? 16 : 32, k >= 2048 ? 2 : 0, 1, 0, 0};
    if (tiles >= 96 && tiles <= nsm) return d;
    if (tiles < 48 && w7_max_clusters(3) >= n / 128) { d.BM = 128; d.BN = 32; d.MC = 0; d.S = 3; return d; }
    const int s = std::min(3, nsm / tiles);
    if (s >= 2 && w7_max_clusters(s) >= tiles) { d.MC = 0; d.S = s; }
    return d;
  }
  W7Cfg c{128, m <= 128 ? 64 : 128, 0, 1, 0, 0};
  const int tt = (m + c.BN - 1) / c.BN;
  c.MC = (tt & 1) ? 0 : 1;
  c.BM = n / 128 * tt >= 96 ? 128 : 64;
  if (n / c.BM * tt > nsm) {
    const int nt = n / 64;
    if (tail_ok && c.BM == 64 && nt % 9 == 0 && nt / 9 * 8 * tt <= nsm) { c.nmain = nt / 9 * 8; c.tsl = 8; return c; }
    c.BM = 128;
  }
  if ((c.BM == 64 || n / c.BM * tt < 96) && (m <= 128 || (size_t)n * k * 2 <= ((size_t)40 << 20))) {
    const int t2 = (m + 127) / 128;
    for (int bm = 64; bm <= 128; bm += 64) {
      const int tiles = n / bm * t2, s = std::min(3, nsm / tiles);
      if (s >= 2 && w7_max_clusters(s) >= tiles) { c.BM = bm; c.BN = 128; c.MC = 0; c.S = s; return c; }
    }
  }
  return c;
}
inline size_t w7_tail_floats(int m, int n) { return (size_t)(n / 64) * 128 * 8 * ((m + 127) / 128) * 64 / 9 + 64 * 128 * 8; }
inline cudaError_t w7_gemm(const __nv_bfloat16* Wt, const __nv_bfloat16* x, __nv_bfloat16* out, int m, int n, int k,
                           cudaStream_t st, bool pdl = false, const W7Cfg* cfg = nullptr,
                           unsigned long long* stamps = nullptr, float* tws = nullptr, unsigned* tcnt = nullptr,
                           float* out32 = nullptr, int nf32 = 0) {
  if (n % 128 || k % 64 || m < 1) return cudaErrorInvalidValue;
  W7Cfg c = cfg ? *cfg : w7_plan(m, n, 132, tws && tcnt, k);
  int BM = c.BM, BN = c.BN, MC = c.MC, S = c.S;
  const int tt = (m + BN - 1) / BN;
  if (MC == 1 && (tt & 1)) MC = 0;
  if (MC == 2 && ((n / BM) & 1)) MC = 0;
  if (S > 1) MC = 0;
  if (S > 1 && (S > 8 || w7_max_clusters(S) < n / BM * tt)) return cudaErrorInvalidConfiguration;
  if (c.tsl && (!tws || !tcnt || S > 1 || BM / c.tsl != 8 || (n / BM - c.nmain) * c.tsl != c.nmain)) return cudaErrorInvalidConfiguration;
  CUtensorMap tx;
  if (!w7_tmap(&tx, x, m, k, BN, MC)) return cudaErrorInvalidValue;
  P7 p{};
  p.wt = Wt; p.out = out; p.m = m; p.n = n; p.k = k; p.S = S; p.wfirst = pdl ? W7_STMAX : 0; p.stamps = stamps;
  p.nmain = c.tsl ? c.nmain : n / BM; p.tsl = c.tsl; p.tws = tws; p.tcnt = tcnt;
  p.out32 = out32; p.nf32 = out32 ? nf32 : 0;
  W7Plain::Params q;
  W7SplitStore::Params qs{out, n, out32, out32 ? nf32 : 0};
#define W7_L(bm, bn) \
  if (BM == bm && BN == bn) { \
    if (S > 1) return w7_launch<bm, bn, 0, W7SplitStore>(tx, p, qs, pdl, st); \
    if (MC == 0) return w7_launch<bm, bn, 0, W7Plain>(tx, p, q, pdl, st); \
    if (MC == 1) return w7_launch<bm, bn, 1, W7Plain>(tx, p, q, pdl, st); \
    return w7_launch<bm, bn, 2, W7Plain>(tx, p, q, pdl, st); \
  }
  W7_L(128, 64) W7_L(128, 128) W7_L(64, 64) W7_L(64, 128) W7_L(64, 16) W7_L(64, 32) W7_L(128, 32)
#undef W7_L
  return cudaErrorInvalidValue;
}
}






#define WB_RING_KB 200
#define WB_STMAX 12
namespace bf16wgb {
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_wait(uint32_t mb, uint32_t par) {
  asm volatile("{ .reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra W; }"
               :: "r"(mb), "r"(par) : "memory");
}
__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ void wgb_n16(float* d, uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile(
      "{\n.reg .b64 da, db;\n.reg .pred p;\nsetp.eq.u32 p, 1, 1;\nmov.b64 da, {%8, %9};\nmov.b64 db, {%10, %11};\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, da, db, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi));
}
__device__ __forceinline__ void wgb_n24(float* d, uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile(
      "{\n.reg .b64 da, db;\n.reg .pred p;\nsetp.eq.u32 p, 1, 1;\nmov.b64 da, {%12, %13};\nmov.b64 db, {%14, %15};\n"
      "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, da, db, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi));
}
__device__ __forceinline__ void wgb_n32(float* d, uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile(
      "{\n.reg .b64 da, db;\n.reg .pred p;\nsetp.eq.u32 p, 1, 1;\nmov.b64 da, {%16, %17};\nmov.b64 db, {%18, %19};\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, da, db, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi));
}
__device__ __forceinline__ void wgb_n40(float* d, uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile(
      "{\n.reg .b64 da, db;\n.reg .pred p;\nsetp.eq.u32 p, 1, 1;\nmov.b64 da, {%20, %21};\nmov.b64 db, {%22, %23};\n"
      "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, da, db, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi));
}
__device__ __forceinline__ void wgb_n48(float* d, uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile(
      "{\n.reg .b64 da, db;\n.reg .pred p;\nsetp.eq.u32 p, 1, 1;\nmov.b64 da, {%24, %25};\nmov.b64 db, {%26, %27};\n"
      "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, da, db, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi));
}
__device__ __forceinline__ void wgb_n56(float* d, uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile(
      "{\n.reg .b64 da, db;\n.reg .pred p;\nsetp.eq.u32 p, 1, 1;\nmov.b64 da, {%28, %29};\nmov.b64 db, {%30, %31};\n"
      "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, da, db, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi));
}
__device__ __forceinline__ void wgb_n64(float* d, uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile(
      "{\n.reg .b64 da, db;\n.reg .pred p;\nsetp.eq.u32 p, 1, 1;\nmov.b64 da, {%32, %33};\nmov.b64 db, {%34, %35};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, da, db, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi));
}
__device__ __forceinline__ void wgb_n72(float* d, uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile(
      "{\n.reg .b64 da, db;\n.reg .pred p;\nsetp.eq.u32 p, 1, 1;\nmov.b64 da, {%36, %37};\nmov.b64 db, {%38, %39};\n"
      "wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, da, db, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi));
}
__device__ __forceinline__ void wgb_n80(float* d, uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile(
      "{\n.reg .b64 da, db;\n.reg .pred p;\nsetp.eq.u32 p, 1, 1;\nmov.b64 da, {%40, %41};\nmov.b64 db, {%42, %43};\n"
      "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39}, da, db, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi));
}
__device__ __forceinline__ void wgb_n96(float* d, uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile(
      "{\n.reg .b64 da, db;\n.reg .pred p;\nsetp.eq.u32 p, 1, 1;\nmov.b64 da, {%48, %49};\nmov.b64 db, {%50, %51};\n"
      "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, da, db, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi));
}
__device__ __forceinline__ void wgb_n112(float* d, uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile(
      "{\n.reg .b64 da, db;\n.reg .pred p;\nsetp.eq.u32 p, 1, 1;\nmov.b64 da, {%56, %57};\nmov.b64 db, {%58, %59};\n"
      "wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55}, da, db, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi));
}
__device__ __forceinline__ void wgb_n128(float* d, uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile(
      "{\n.reg .b64 da, db;\n.reg .pred p;\nsetp.eq.u32 p, 1, 1;\nmov.b64 da, {%64, %65};\nmov.b64 db, {%66, %67};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, da, db, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi));
}
template <int N> __device__ __forceinline__ void wgb_mma(float* d, uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (N == 16) wgb_n16(d, alo, ahi, blo, bhi);
  else if constexpr (N == 24) wgb_n24(d, alo, ahi, blo, bhi);
  else if constexpr (N == 32) wgb_n32(d, alo, ahi, blo, bhi);
  else if constexpr (N == 40) wgb_n40(d, alo, ahi, blo, bhi);
  else if constexpr (N == 48) wgb_n48(d, alo, ahi, blo, bhi);
  else if constexpr (N == 56) wgb_n56(d, alo, ahi, blo, bhi);
  else if constexpr (N == 64) wgb_n64(d, alo, ahi, blo, bhi);
  else if constexpr (N == 72) wgb_n72(d, alo, ahi, blo, bhi);
  else if constexpr (N == 80) wgb_n80(d, alo, ahi, blo, bhi);
  else if constexpr (N == 96) wgb_n96(d, alo, ahi, blo, bhi);
  else if constexpr (N == 112) wgb_n112(d, alo, ahi, blo, bhi);
  else if constexpr (N == 128) wgb_n128(d, alo, ahi, blo, bhi);
  else static_assert(N == 0, "wgmma N");
}
struct PB {
  __nv_bfloat16* out = nullptr;
  float* out32 = nullptr;
  int m = 0, n = 0, k = 0, nf32 = 0;
  int wfirst = 0;
  unsigned long long* stamps = nullptr;
};
template <int TM, int N> __host__ __device__ constexpr uint32_t wb_sbytes() { return (uint32_t)(TM + N) * 128; }
template <int TM, int N> __host__ __device__ constexpr int wb_st() {
  return (int)((WB_RING_KB * 1024u) / wb_sbytes<TM, N>()) < WB_STMAX ? (int)((WB_RING_KB * 1024u) / wb_sbytes<TM, N>()) : WB_STMAX;
}
template <int TM, int N> __host__ __device__ constexpr size_t wb_smem() { return (size_t)wb_st<TM, N>() * wb_sbytes<TM, N>() + 1024 + 16 * wb_st<TM, N>(); }



#define WB_STAMP(i, who) do { } while (0)

template <int TM, int N, int CZ>
__global__ void __launch_bounds__(384, 1) wb_kernel(const __grid_constant__ CUtensorMap tmX, const __grid_constant__ CUtensorMap tmW,
                                                     const PB p) {
  constexpr int ST = wb_st<TM, N>();
  constexpr int NW = TM == 128 ? N : N / 2;
  constexpr uint32_t XB = TM * 128, WB = N * 128, SB = XB + WB;
  constexpr int RS = NW * 4 + 16;
  static_assert(NW % 8 == 0 && (TM == 128 || (N / 2) % 8 == 0), "N");
  static_assert(XB % 1024 == 0 && WB % 1024 == 0, "1024 B aligned stage parts");
  static_assert(2 * 64 * RS <= ST * SB, "staging fits the ring");
  static_assert(NW % 8 == 0, "8-row chunks");
  extern __shared__ __align__(1024) unsigned char wb_raw[];
  unsigned char* sm = wb_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(wb_raw) & 1023u)) & 1023u);
  const uint32_t sX = smem_u32(sm), sW = sX + ST * XB;
  const uint32_t full = sW + ST * WB, empty = full + ST * 8;
  const int wg = __shfl_sync(0xffffffffu, (int)(threadIdx.x >> 7), 0);
  const int r0 = blockIdx.x * N, t0 = blockIdx.z * TM;
  const int nk = p.k >> 6;
  uint32_t rank = 0;
  constexpr bool MC = CZ > 1;
  if (MC) asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  WB_STAMP(0, 0);
  asm volatile("griddepcontrol.launch_dependents;");
  if (threadIdx.x == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&tmX) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&tmW) : "memory");
    for (int i = 0; i < ST; i++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(full + i * 8));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(empty + i * 8), "r"(2 * CZ));
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (MC) asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  WB_STAMP(1, 0);
  if (wg == 0) {
    if (threadIdx.x == 0) {
      auto issue_w = [&](int i, int s) {
        if (MC) {
          if ((i & (CZ - 1)) == (int)rank)
            asm volatile("{.reg .b64 pol; createpolicy.fractional.L2::evict_first.b64 pol, 1.0; cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5, pol;}"
                         :: "r"(sW + s * WB), "l"(&tmW), "r"(i << 6), "r"(r0), "r"(full + s * 8), "h"((unsigned short)((1 << CZ) - 1)) : "memory");
        } else {
          asm volatile("{.reg .b64 pol; createpolicy.fractional.L2::evict_first.b64 pol, 1.0; cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], pol;}"
                       :: "r"(sW + s * WB), "l"(&tmW), "r"(i << 6), "r"(r0), "r"(full + s * 8) : "memory");
        }
      };
      auto issue_x = [&](int i, int s) {
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                     :: "r"(sX + s * XB), "l"(&tmX), "r"(i << 6), "r"(t0), "r"(full + s * 8) : "memory");
      };
      const int pre = min(p.wfirst, min(ST, nk));
      for (int i = 0; i < pre; i++) {
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(full + i * 8), "r"(SB) : "memory");
        issue_w(i, i);
      }
      asm volatile("griddepcontrol.wait;" ::: "memory");
      int s = 0;
      uint32_t ph = 0;
      for (int i = 0; i < nk; i++) {
        if (i < pre) {
          issue_x(i, s);
        } else {
          if (i >= ST) mbar_wait(empty + s * 8, ph ^ 1);
          asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(full + s * 8), "r"(SB) : "memory");
          issue_x(i, s);
          issue_w(i, s);
        }
        if (++s == ST) { s = 0; ph ^= 1; }
      }
      if (MC)
        for (int j = nk > ST ? nk - ST : 0; j < nk; j++) mbar_wait(empty + (j % ST) * 8, (j / ST) & 1);
    }
    __syncwarp();
    return;
  }
  const int c = wg - 1;
  const uint32_t xoff = TM == 128 ? c * 64 * 128 : 0, woff = TM == 128 ? 0 : c * (N / 2) * 128;
  const uint32_t alo0 = ((sX + xoff) & 0x3FFFF) >> 4 | (1u << 16), blo0 = ((sW + woff) & 0x3FFFF) >> 4 | (1u << 16);
  const uint32_t dhi = (1024u >> 4) | (1u << 30);
  const bool rel = (threadIdx.x & 127) == 0;
  auto release = [&](int st) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(empty + st * 8) : "memory");
#pragma unroll
    for (int q = 1; q < CZ; q++) {
      uint32_t pe;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(pe) : "r"(empty + st * 8), "r"(rank ^ (uint32_t)q));
      asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(pe) : "memory");
    }
  };
  float acc[NW / 2];
#pragma unroll
  for (int i = 0; i < NW / 2; i++) acc[i] = 0.f;
  int s = 0, sp = 0;
  uint32_t ph = 0;
  for (int i = 0; i < nk; i++) {
    mbar_wait(full + s * 8, ph);
    if (i == 0) WB_STAMP(2, 128);
    if (i == nk / 2) WB_STAMP(3, 128);
    if (i == nk - 1) WB_STAMP(4, 128);
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    const uint32_t alo = alo0 + s * (XB >> 4), blo = blo0 + s * (WB >> 4);
#pragma unroll
    for (int kk = 0; kk < 4; kk++) wgb_mma<NW>(acc, alo + 2 * kk, dhi, blo + 2 * kk, dhi);
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    if (i > 0 && rel) release(sp);
    sp = s;
    if (++s == ST) { s = 0; ph ^= 1; }
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  if (rel) release(sp);
  WB_STAMP(5, 128);
#pragma unroll
  for (int r = 0; r < NW / 2; r++) asm volatile("" : "+f"(acc[r])::"memory");
  asm volatile("bar.sync 1, 256;" ::: "memory");
  const int w4 = (threadIdx.x >> 5) & 3, lane = threadIdx.x & 31;
  const uint32_t stg = sX + c * 64 * RS;
  {
    const int tk = 16 * w4 + (lane >> 2), rc = 2 * (lane & 3);
#pragma unroll
    for (int j = 0; j < NW / 8; j++) {
      asm volatile("st.shared.v2.f32 [%0], {%1, %2};" :: "r"(stg + tk * RS + (8 * j + rc) * 4), "f"(acc[4 * j]), "f"(acc[4 * j + 1]) : "memory");
      asm volatile("st.shared.v2.f32 [%0], {%1, %2};" :: "r"(stg + (tk + 8) * RS + (8 * j + rc) * 4), "f"(acc[4 * j + 2]), "f"(acc[4 * j + 3]) : "memory");
    }
  }
  asm volatile("bar.sync %0, 128;" :: "r"(2 + c) : "memory");
  WB_STAMP(6, 128);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const int tw = t0 + (TM == 128 ? c * 64 : 0), rw = r0 + (TM == 128 ? 0 : c * (N / 2));
  const int tl = threadIdx.x & 127;
  constexpr int CH = NW / 8;
  for (int q = tl; q < 64 * CH; q += 128) {
    const int tok = q / CH, ch = q - tok * CH, row = rw + ch * 8;
    if (tw + tok < p.m && row < p.n) {
      float4 a, b;
      asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(a.x), "=f"(a.y), "=f"(a.z), "=f"(a.w) : "r"(stg + tok * RS + ch * 32));
      asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(b.x), "=f"(b.y), "=f"(b.z), "=f"(b.w) : "r"(stg + tok * RS + ch * 32 + 16));
      if (row < p.nf32) {
        float* o = p.out32 + (size_t)(tw + tok) * p.nf32 + row;
        *(float4*)o = a;
        *(float4*)(o + 4) = b;
      } else {
        __nv_bfloat162 h[4] = {__floats2bfloat162_rn(a.x, a.y), __floats2bfloat162_rn(a.z, a.w),
                               __floats2bfloat162_rn(b.x, b.y), __floats2bfloat162_rn(b.z, b.w)};
        *(uint4*)(p.out + (size_t)(tw + tok) * p.n + row) = *(uint4*)h;
      }
    }
  }
  WB_STAMP(7, 128);
}
typedef CUresult (*TmEncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                               const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                               CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
inline TmEncodeFn tm_encode_fn() {
  static TmEncodeFn fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&fn, 12000, cudaEnableDefault, &q);
  }
  return fn;
}
inline bool tm_rows(CUtensorMap* tm, const void* base, int rows, int cols, int box_rows) {
  cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows}, strides[1] = {(cuuint64_t)cols * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_rows}, es[2] = {1, 1};
  return tm_encode_fn()(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)base, dims, strides, box, es,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}
template <int TM, int N, int CZ>
inline cudaError_t wb_launch(const CUtensorMap& tx, const CUtensorMap& tw, const PB& p, bool pdl, cudaStream_t st) {
  static bool attr = false;
  auto k = wb_kernel<TM, N, CZ>;
  if (!attr) {
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)wb_smem<TM, N>()); cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    attr = true;
  }
  const int tt = (p.m + TM - 1) / TM;
  if (tt % CZ) return cudaErrorInvalidConfiguration;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3((p.n + N - 1) / N, 1, tt);
  cfg.blockDim = dim3(384);
  cfg.dynamicSmemBytes = wb_smem<TM, N>();
  cfg.stream = st;
  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 1;
  at[0].val.clusterDim.y = 1;
  at[0].val.clusterDim.z = CZ;
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = pdl ? 2 : 1;
  return cudaLaunchKernelEx(&cfg, k, tx, tw, p);
}
struct WBCfg { int TM, N, MC; };
inline WBCfg wb_plan(int m, int n) {
  if (n % 72 == 0 && n / 72 * ((m + 127) / 128) <= 132 && m > 128) return {128, 72, 1};
  return {64, 96, 1};
}
inline cudaError_t wb_gemm(const __nv_bfloat16* W, const __nv_bfloat16* x, __nv_bfloat16* out, int m, int n, int k,
                           cudaStream_t st, bool pdl = false, const WBCfg* cfg = nullptr, unsigned long long* stamps = nullptr,
                           float* out32 = nullptr, int nf32 = 0, int xrows = 0) {
  if (k % 64 || n % 8 || m < 1 || (out32 && (nf32 % 8 || nf32 > n))) return cudaErrorInvalidValue;
  WBCfg c = cfg ? *cfg : wb_plan(m, n);
  const int tt = (m + c.TM - 1) / c.TM;
  if (c.MC == 4 && tt % 4) c.MC = 1;
  if (c.MC == 1 && tt % 2) c.MC = 0;
  CUtensorMap tx, tw;
  if (!tm_rows(&tx, x, xrows ? xrows : m, k, c.TM) || !tm_rows(&tw, W, n, k, c.N)) return cudaErrorInvalidValue;
  PB p;
  p.out = out; p.m = m; p.n = n; p.k = k; p.wfirst = pdl ? WB_STMAX : 0; p.stamps = stamps;
  p.out32 = out32; p.nf32 = out32 ? nf32 : 0;
#define WB_L(tm, nn) \
  if (c.TM == tm && c.N == nn) { \
    if (c.MC == 4) return wb_launch<tm, nn, 4>(tx, tw, p, pdl, st); \
    if (c.MC) return wb_launch<tm, nn, 2>(tx, tw, p, pdl, st); \
    return wb_launch<tm, nn, 1>(tx, tw, p, pdl, st); \
  }
  WB_L(128, 72) WB_L(128, 80) WB_L(128, 64) WB_L(128, 48) WB_L(128, 40) WB_L(64, 96) WB_L(64, 80) WB_L(64, 128) WB_L(64, 64)
#undef WB_L
  return cudaErrorInvalidValue;
}
}

namespace dlwg7 {
struct F32Store7 {
  struct Params { float* out; int ldo; };
  __device__ static void run(const bf16wg7::W7Tile& t, const Params& q) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    const int nq = t.bm / 4;
    for (int e = threadIdx.x; e < t.mm * nq; e += blockDim.x) {
      const int tok = e / nq, r = (e - tok * nq) * 4;
      *(float4*)(q.out + (size_t)(t.t0 + tok) * q.ldo + t.row0 + r) = *(const float4*)(t.part + tok * t.ps + r);
    }
  }
};
constexpr int OB_N = 8192, OB_TILES = 64;
inline cudaError_t w7_f32(const __nv_bfloat16* Wt, const __nv_bfloat16* x, float* out, int ldo, int m, int n, int k,
                          cudaStream_t st, bool pdl = true, int xrows = 0) {
  if (n % 128 || k % 64 || m < 1 || m > 256) return cudaErrorInvalidValue;
  const int BN = m <= 128 ? 64 : 128, tt = (m + BN - 1) / BN, MC = (tt & 1) ? 0 : 1;
  const int BM = n / 128 * tt >= 96 ? 128 : 64;
  if (n / BM * tt > 132) return cudaErrorInvalidConfiguration;
  CUtensorMap tx;
  if (!bf16wg7::w7_tmap(&tx, x, xrows ? xrows : m, k, BN, MC)) return cudaErrorInvalidValue;
  bf16wg7::P7 p{};
  p.wt = Wt; p.out = nullptr; p.m = m; p.n = n; p.k = k; p.S = 1; p.nmain = n / BM; p.wfirst = pdl ? 2 : 0;
  F32Store7::Params q{out, ldo};
#define W7F_L(bm, bn) \
  if (BM == bm && BN == bn) { \
    if (MC == 0) return bf16wg7::w7_launch<bm, bn, 0, F32Store7>(tx, p, q, pdl, st); \
    if (MC == 1) return bf16wg7::w7_launch<bm, bn, 1, F32Store7>(tx, p, q, pdl, st); \
  }
  W7F_L(128, 64) W7F_L(128, 128) W7F_L(64, 64) W7F_L(64, 128)
#undef W7F_L
  return cudaErrorInvalidValue;
}

struct F16Store7 {
  struct Params { __nv_bfloat16* out; int ldo; float* yz; unsigned* yctl; };
  static constexpr bool kIdle = true;

  __device__ static void idle(const Params& q, int cta, int ncta) {
    if (!q.yz) return;
    asm volatile("griddepcontrol.wait;" ::: "memory");




    const unsigned g = *(volatile const unsigned*)q.yctl;
    const int half = (int)((g - 1u) & 1u);
    const int P = (int)*(volatile const unsigned*)(q.yctl + 68 + half);
    float4* const y = reinterpret_cast<float4*>(q.yz + (size_t)half * pam_moe::MAXP * 4096);
    const long n4 = (long)P * 1024;
    if (!PMOE_YZ_MUTANT)
      for (long i = (long)cta * 96 + (threadIdx.x - 32); i < n4; i += (long)ncta * 96) y[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (cta == 0 && threadIdx.x == 32) q.yctl[70 + half] = g + 1u;
  }
  __device__ static void run(const bf16wg7::W7Tile& t, const Params& q) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    const int nq = t.bm / 4;
    for (int e = threadIdx.x; e < t.mm * nq; e += blockDim.x) {
      const int tok = e / nq, r = (e - tok * nq) * 4;
      const float4 v = *(const float4*)(t.part + tok * t.ps + r);
      const __nv_bfloat162 p0 = __floats2bfloat162_rn(v.x, v.y), p1 = __floats2bfloat162_rn(v.z, v.w);
      uint2 u; u.x = *reinterpret_cast<const unsigned*>(&p0); u.y = *reinterpret_cast<const unsigned*>(&p1);
      *(uint2*)(q.out + (size_t)(t.t0 + tok) * q.ldo + t.row0 + r) = u;
    }
  }
};
inline cudaError_t w7_b16(const __nv_bfloat16* Wt, const __nv_bfloat16* x, __nv_bfloat16* out, int ldo, int m, int n, int k,
                          cudaStream_t st, bool pdl = true, int xrows = 0, float* yz = nullptr, unsigned* yctl = nullptr) {
  if (n % 128 || k % 64 || m < 1 || m > 256) return cudaErrorInvalidValue;
  const int BN = m <= 128 ? 64 : 128, tt = (m + BN - 1) / BN, MC = (tt & 1) ? 0 : 1;
  const int BM = n / 128 * tt >= 96 ? 128 : 64;
  if (n / BM * tt > 132) return cudaErrorInvalidConfiguration;
  CUtensorMap tx;
  if (!bf16wg7::w7_tmap(&tx, x, xrows ? xrows : m, k, BN, MC)) return cudaErrorInvalidValue;
  bf16wg7::P7 p{};
  p.wt = Wt; p.out = nullptr; p.m = m; p.n = n; p.k = k; p.S = 1; p.nmain = n / BM; p.wfirst = pdl ? 2 : 0;
  F16Store7::Params q{out, ldo, yz, yctl};
#define W7H_L(bm, bn) \
  if (BM == bm && BN == bn) { \
    if (MC == 0) return bf16wg7::w7_launch<bm, bn, 0, F16Store7>(tx, p, q, pdl, st); \
    if (MC == 1) return bf16wg7::w7_launch<bm, bn, 1, F16Store7>(tx, p, q, pdl, st); \
  }
  W7H_L(128, 64) W7H_L(128, 128) W7H_L(64, 64) W7H_L(64, 128)
#undef W7H_L
  return cudaErrorInvalidValue;
}
}





namespace g_ob1 {
constexpr int BK = 64, PAD = 72, NCW = 8, NCT = 32 * NCW, NTHR = NCT + 32;
constexpr int N = 8192, K = 1024, KB = K / BK, NTILE = N / 64;
constexpr int MAXT = 32;

#define G_POLL_NS 200

#define G_XBULK 0
#define G_XTMA 2
template <int NT> __host__ __device__ constexpr bool xt_on() { return G_XTMA == 1 || (G_XTMA == 2 && NT >= 2); }
struct Params {
  const void* w;
  const __nv_bfloat16* x;
  const float* s;
  const float* al;
  const float* be;
  const float* wpre;
  float* s1;
  __nv_bfloat16* h;
  unsigned long long* part;
  unsigned* gen;
  unsigned long long* stamps;
  int T;
  alignas(64) CUtensorMap xmap;
};
template <int NT> __host__ __device__ constexpr int xrb() { return xt_on<NT>() ? 128 : PAD * 2; }
template <int NT, int CL, int TS, bool SPL = false>
constexpr size_t smem_bytes() {
  return (size_t)TS * (64 * BK * 2 + 8 * NT * xrb<NT>()) + 2 * TS * 8 + 16 + (size_t)8 * NT * 68 * 4 +
         (CL > 1 ? (size_t)(CL - 1) * 8 * NT * 16 : 0) + (SPL ? (size_t)8 * NT * 8 : 0);
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ unsigned long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}\n"
               :: "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void mma(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
using g_bn::bn_word;
using g_bn::bn_ld2;
using g_bn::bn_tag_ok;
using g_bn::bn_payload;
__device__ __forceinline__ float sel4(const float4& v, int k) { return k == 0 ? v.x : k == 1 ? v.y : k == 2 ? v.z : v.w; }
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
template <int NT, int CL, int TS, bool SPL = false>
__global__ void __launch_bounds__(NTHR) o_b1_kernel(const __grid_constant__ Params p) {
  constexpr int TN = 8 * NT, WB = 64 * BK * 2, XR = xrb<NT>(), NG = NTILE / CL, GPL = (NG + 31) / 32;
  constexpr bool XT = xt_on<NT>();
  static_assert(NG % 32 == 0 || NG < 32, "groups per lane");
  static_assert(TS % 2 == 0, "even ring: each group owns every other stage (empty count 4)");
  static_assert(!SPL || (CL == 2 && NT >= 2), "split exchange: a pair, two token halves");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sW = smem;
  uint8_t* sX = smem + TS * WB;
  uint8_t* sB = sX + TS * TN * XR;
  float* sO = (float*)(sB + 2 * TS * 8 + 16);
  float4* slots = (float4*)(sO + TN * 68);
  float2* stat = (float2*)(slots + (CL > 1 ? (CL - 1) * TN : 0));
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int tile = blockIdx.x, n0 = tile * 64, T = p.T;
  const uint32_t sW0 = smem_u32(sW), sX0 = smem_u32(sX), full0 = smem_u32(sB), empty0 = full0 + TS * 8;
  const uint32_t pbar = full0 + 2 * TS * 8, sbar = pbar + 8;
  if (XT && (sX0 & 1023u)) __trap();
  unsigned rank = 0;
  if (CL > 1) asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  unsigned long long* stp = p.stamps ? p.stamps + tile * 8 : nullptr;
  if (stp && tid == 0) stp[0] = gtime();
  for (int i = tid; i < TS * TN * XR / 16; i += NTHR) ((uint4*)sX)[i] = make_uint4(0, 0, 0, 0);
  if (tid == 0) {
    for (int s = 0; s < TS; ++s) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(full0 + s * 8), "r"((G_XBULK || XT) ? 1 : 1 + 32));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(empty0 + s * 8), "r"(4));
    }
    if (CL > 1 && rank == 0) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(pbar));
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(pbar), "r"((unsigned)((CL - 1) * T * 16)) : "memory");
    }
    if (SPL) {
      unsigned n = 0;
      for (int t = 0; t < T; ++t) n += ((t >> 3) & 1) != (int)rank;
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(sbar));
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(sbar), "r"(n * 8) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  if (CL > 1) asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;");
  if (warp == NCW) {
    const uint8_t* wbase = (const uint8_t*)p.w + (size_t)tile * KB * WB;
    const unsigned stage_tx = WB + (XT ? TN * 128 : G_XBULK ? T * 128 : 0);
    auto wcopy = [&](int i, int stg) {
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(full0 + stg * 8), "r"(stage_tx) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   :: "r"(sW0 + stg * WB), "l"(wbase + (size_t)i * WB), "r"(WB), "r"(full0 + stg * 8) : "memory");
    };
    auto xcopy = [&](int kb, int stg) {
      if constexpr (XT) {
        if (lane == 0) g_tma::load_x(sX0 + stg * TN * XR, &p.xmap, kb * BK, 0, full0 + stg * 8);
        return;
      }
      if (G_XBULK) {
        if (lane < T)
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 128, [%2];"
                       :: "r"(sX0 + (stg * TN + lane) * XR), "l"(p.x + (size_t)lane * K + kb * BK), "r"(full0 + stg * 8) : "memory");
        return;
      }
      for (int c = lane; c < TN * 8; c += 32) {
        const int row = c >> 3, seg = c & 7;
        const bool v = row < T;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(sX0 + (stg * TN + row) * XR + seg * 16),
                        "l"(p.x + (size_t)(v ? row : 0) * K + kb * BK + seg * 8), "r"(v ? 16 : 0));
      }
      asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(full0 + stg * 8) : "memory");
    };
    if (lane == 0)
      for (int i = 0; i < TS; ++i) wcopy(i, i);
    __syncwarp();
    asm volatile("griddepcontrol.wait;" ::: "memory");
    for (int i = 0; i < TS; ++i) xcopy(i, i);
    for (int i = TS; i < KB; ++i) {
      const int stg = i % TS;
      mbar_wait(empty0 + stg * 8, ((i / TS) - 1) & 1);
      if (lane == 0) wcopy(i, stg);
      __syncwarp();
      xcopy(i, stg);
    }
    if (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    return;
  }
  if (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");



  const unsigned expected = g_bn::bn_ld_gen(p.gen) + 1;

  const int cc = n0 + 2 * lane;
  const float2 alv = *(const float2*)(p.al + cc), bev = *(const float2*)(p.be + cc), wv = *(const float2*)(p.wpre + cc);
  float2 sv[NT];
#pragma unroll
  for (int i = 0; i < NT; ++i) {
    const int t = warp + 8 * i;
    sv[i] = t < T ? *(const float2*)(p.s + (size_t)t * N + cc) : make_float2(0.f, 0.f);
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (stp && tid == 0) stp[1] = gtime();
  const int g = lane >> 2, t4 = lane & 3, grp = warp >> 2;
  float acc[NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
  const int arow = (warp & 3) * 16 + (lane & 15);
  for (int i = 0; i < KB; ++i) {
    const int stg = i % TS;
    if (((i % TS) & 1) != grp) continue;
    mbar_wait(full0 + stg * 8, (i / TS) & 1);
    const uint32_t wst = sW0 + stg * WB + arow * 128;
#pragma unroll
    for (int kp = 0; kp < 2; ++kp) {
      uint32_t a[2][4];
      const int c0 = kp * 4 + (lane >> 4);
      ldsm_x4(wst + ((c0 ^ (arow & 7)) << 4), a[0][0], a[0][1], a[0][2], a[0][3]);
      ldsm_x4(wst + (((c0 + 2) ^ (arow & 7)) << 4), a[1][0], a[1][1], a[1][2], a[1][3]);
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        uint32_t b0, b1, b2, b3;
        if constexpr (XT) ldsm_x4(g_tma::xaddr(sX0 + stg * TN * XR, j * 8 + (lane & 7), kp * 4 + (lane >> 3)), b0, b1, b2, b3);
        else ldsm_x4(sX0 + (stg * TN + j * 8 + (lane & 7)) * XR + (kp * 32 + (lane >> 3) * 8) * 2, b0, b1, b2, b3);
        mma(acc[j], a[0][0], a[0][1], a[0][2], a[0][3], b0, b1);
        mma(acc[j], a[1][0], a[1][1], a[1][2], a[1][3], b2, b3);
      }
    }
    __syncwarp();
    if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(empty0 + stg * 8) : "memory");
  }
  {
    const int rl = (warp & 3) * 16 + g;
    for (int pass = 1; pass >= 0; --pass) {
      if (grp == pass) {
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int tl = j * 8 + 2 * t4 + hh;
            if (pass) { sO[tl * 68 + rl] = acc[j][hh]; sO[tl * 68 + rl + 8] = acc[j][2 + hh]; }
            else { sO[tl * 68 + rl] += acc[j][hh]; sO[tl * 68 + rl + 8] += acc[j][2 + hh]; }
          }
      }
      asm volatile("bar.sync 1, %0;" :: "n"(NCT) : "memory");
    }
  }
  if (stp && tid == 0) stp[2] = gtime();
  if (stp && tid == 32) stp[7] = gtime();
  float2 av[NT];
  float q[NT][4];
#pragma unroll
  for (int i = 0; i < NT; ++i) {
    const int t = warp + 8 * i;
    av[i] = *(const float2*)(sO + (t < TN ? t : 0) * 68 + 2 * lane);
    g_bn::Part pt{0.f, 0.f, 0.f, 0.f};
    g_bn::bn_add(pt, sv[i].x, av[i].x, alv.x, bev.x);
    g_bn::bn_add(pt, sv[i].y, av[i].y, alv.y, bev.y);
    q[i][0] = warp_sum(pt.D); q[i][1] = warp_sum(pt.A); q[i][2] = warp_sum(pt.B); q[i][3] = warp_sum(pt.C);
  }
  const int grpi = tile / CL;
  if (CL == 1 || rank == 0) {
    if (CL > 1) mbar_wait(pbar, 0);
    if (stp && tid == 0) stp[6] = gtime();
    if (lane < 4) {
#pragma unroll
      for (int i = 0; i < NT; ++i) {
        const int t = warp + 8 * i;
        if (t >= T) continue;
        float v = sel4(make_float4(q[i][0], q[i][1], q[i][2], q[i][3]), lane);
#pragma unroll
        for (int r = 1; r < CL; ++r) v += sel4(slots[(r - 1) * T + t], lane);
        bn_word(p.part + ((size_t)t * NG + grpi) * 4 + lane, v, expected);
      }
    }
  } else if (lane == 0) {
#pragma unroll
    for (int i = 0; i < NT; ++i) {
      const int t = warp + 8 * i;
      if (t >= T) continue;
      uint32_t ra, rb;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(smem_u32(slots + (rank - 1) * T + t)), "r"(0));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(pbar), "r"(0));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(ra), "f"(q[i][0]), "f"(q[i][1]), "f"(q[i][2]), "f"(q[i][3]), "r"(rb) : "memory");
    }
  }
  if (stp && tid == 0) stp[3] = gtime();
  asm volatile("bar.sync 1, %0;" :: "n"(NCT) : "memory");
  float tot[NT][4];
  {
    unsigned long long wd[NT][GPL][4];
    while (true) {
      bool ok = true;
#pragma unroll
      for (int i = 0; i < NT; ++i) {
        const int t = warp + 8 * i;
        if (t >= T || (SPL && (i & 1) != (int)rank)) continue;
#pragma unroll
        for (int j = 0; j < GPL; ++j) {
          const int gi = lane + 32 * j;
          if (gi >= NG) continue;
          const unsigned long long* src = p.part + ((size_t)t * NG + gi) * 4;
          bn_ld2(src, wd[i][j][0], wd[i][j][1]);
          bn_ld2(src + 2, wd[i][j][2], wd[i][j][3]);
#pragma unroll
          for (int k = 0; k < 4; ++k) ok &= bn_tag_ok(wd[i][j][k], expected);
        }
      }



      if (__all_sync(0xffffffffu, ok)) break;
      __nanosleep(G_POLL_NS);
    }
#pragma unroll
    for (int i = 0; i < NT; ++i) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float v = 0.f;
#pragma unroll
        for (int j = 0; j < GPL; ++j)
          if (lane + 32 * j < NG && warp + 8 * i < T) v += bn_payload(wd[i][j][k]);
        tot[i][k] = warp_sum(v);
      }
    }
  }
  if (stp && tid == 0) stp[4] = gtime();
  if (tile == 0 && tid == 0) g_bn::bn_st_gen(p.gen, expected);
  if constexpr (SPL) {
    const unsigned pr = rank ^ 1u;
#pragma unroll
    for (int i = 0; i < NT; ++i) {
      const int t = warp + 8 * i;
      if (t >= T || (i & 1) != (int)rank) continue;
      float ra, r;
      g_bn::bn_finish(g_bn::Part{tot[i][0], tot[i][1], tot[i][2], tot[i][3]}, ra, r);
      if (lane == 0) {
        stat[t] = make_float2(ra, r);
        uint32_t da, db;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(da) : "r"(smem_u32(stat + t)), "r"(pr));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(db) : "r"(sbar), "r"(pr));
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
                     :: "r"(da), "f"(ra), "f"(r), "r"(db) : "memory");
      }
    }

    mbar_wait(sbar, 0);

    asm volatile("bar.sync 1, %0;" :: "n"(NCT) : "memory");
  }
#pragma unroll
  for (int i = 0; i < NT; ++i) {
    const int t = warp + 8 * i;
    if (t >= T) continue;
    float ra, r;
    if constexpr (SPL) { const float2 sr = stat[t]; ra = sr.x; r = sr.y; }
    else g_bn::bn_finish(g_bn::Part{tot[i][0], tot[i][1], tot[i][2], tot[i][3]}, ra, r);
    const float2 v = make_float2(g_bn::bn_stream(sv[i].x, av[i].x, alv.x, bev.x, ra), g_bn::bn_stream(sv[i].y, av[i].y, alv.y, bev.y, ra));
    *(float2*)(p.s1 + (size_t)t * N + cc) = v;
    *(__nv_bfloat162*)(p.h + (size_t)t * N + cc) =
        __floats2bfloat162_rn(g_bn::bn_out(v.x, r, wv.x), g_bn::bn_out(v.y, r, wv.y));
  }
  if (stp && tid == 0) stp[5] = gtime();
}
template <int NT, int CL, int TS, bool SPL = false>
inline cudaError_t launch_t(const Params& p, cudaStream_t stream) {
  constexpr size_t smem = smem_bytes<NT, CL, TS, SPL>();
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(o_b1_kernel<NT, CL, TS, SPL>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem); cudaFuncSetAttribute(o_b1_kernel<NT, CL, TS, SPL>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(NTILE);
  cfg.blockDim = dim3(NTHR);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = CL; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 2;
  static int resident = -1;
  if (resident < 0) cudaOccupancyMaxActiveClusters(&resident, o_b1_kernel<NT, CL, TS, SPL>, &cfg);
  if (resident < NTILE / CL) return cudaErrorCooperativeLaunchTooLarge;
  return cudaLaunchKernelEx(&cfg, o_b1_kernel<NT, CL, TS, SPL>, p);
}
inline int cl_sel[2][3] = {{2, 2, 2}, {2, 2, 2}};
inline int ts_sel[2][3] = {{6, 8, 8}, {8, 8, 8}};
inline bool spl_sel = true;
template <int NT, int CL>
inline cudaError_t launch_ts(const Params& p, cudaStream_t st, int ts) {
  if constexpr (CL == 2 && NT >= 2) {
    if (spl_sel && ts == 8) return launch_t<NT, CL, 8, true>(p, st);
    if (spl_sel && ts == 16) return launch_t<NT, CL, 16, true>(p, st);
  }
  if (ts == 16) return launch_t<NT, CL, 16>(p, st);
  if (ts == 6) return launch_t<NT, CL, 6>(p, st);
  return launch_t<NT, CL, 8>(p, st);
}
inline cudaError_t launch(const Params& p0, cudaStream_t st, bool full = false) {
  if (p0.T < 1 || p0.T > MAXT) return cudaErrorInvalidValue;
  const int c = p0.T <= 8 ? 0 : p0.T <= 16 ? 1 : 2, cl = cl_sel[full][c], ts = ts_sel[full][c];
  Params p = p0;
  if ((G_XTMA == 1 || c > 0) && !g_tma::make_x_map(&p.xmap, p.x, p.T, K, 8 << c)) return cudaErrorInvalidValue;
  if (c == 0) return cl == 1 ? launch_ts<1, 1>(p, st, ts) : launch_ts<1, 2>(p, st, ts);
  if (c == 1) return launch_ts<2, 2>(p, st, ts);
  return cl == 2 ? launch_ts<4, 2>(p, st, ts) : cl == 4 ? launch_ts<4, 4>(p, st, ts) : launch_ts<4, 8>(p, st, ts);
}
}


namespace bf12 {
constexpr uint32_t D_MASK = 0x87FF87FFu;
constexpr uint32_t K_BITS = 0x38003800u;
constexpr int FU_BYTES = 1536;
constexpr int FU_BYTES_RAW = 2048;
constexpr int E_BASE = 112;
__device__ __forceinline__ uint32_t rotr(uint32_t x, uint32_t n) {
  uint32_t d;
  asm("shf.r.wrap.b32 %0, %1, %1, %2;" : "=r"(d) : "r"(x), "r"(n));
  return d;
}
__device__ __forceinline__ uint32_t lop_and_or(uint32_t a, uint32_t k) {
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "n"(D_MASK), "r"(k));
  return d;
}
__device__ __forceinline__ uint32_t xor3(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}
__device__ __forceinline__ void decode_frag(uint32_t A, uint32_t B, uint32_t C, uint32_t kreg, uint32_t (&r)[4]) {
  r[0] = lop_and_or(A, kreg);
  r[1] = lop_and_or(B, kreg);
  r[2] = lop_and_or(C, kreg);
  r[3] = lop_and_or(xor3(rotr(A, 12), rotr(B, 8), rotr(C, 4)), kreg);
}
__device__ __forceinline__ void load_decode_fu(const uint8_t* fu_smem, int lane, uint32_t kreg, uint32_t (&r)[4][4]) {
  const uint4* p = reinterpret_cast<const uint4*>(fu_smem) + lane;
  const uint4 v0 = p[0], v1 = p[32], v2 = p[64];
  decode_frag(v0.x, v0.y, v0.z, kreg, r[0]);
  decode_frag(v0.w, v1.x, v1.y, kreg, r[1]);
  decode_frag(v1.z, v1.w, v2.x, kreg, r[2]);
  decode_frag(v2.y, v2.z, v2.w, kreg, r[3]);
}
__device__ __forceinline__ void load_fu_raw(const uint8_t* fu_smem, int lane, uint32_t (&r)[4][4]) {
  const uint4* p = reinterpret_cast<const uint4*>(fu_smem) + lane;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const uint4 v = p[32 * j];
    r[j][0] = v.x; r[j][1] = v.y; r[j][2] = v.z; r[j][3] = v.w;
  }
}
__device__ __forceinline__ float row_scale(int e0) { return __int_as_float((e0 - E_BASE + 127) << 23); }
__device__ __forceinline__ float row_v0(int e0) { return __int_as_float(e0 << 23); }
__device__ __forceinline__ float escape_fix(float out, float x, float w, float v0) {
  return __fmaf_rn(x, w, __fmaf_rn(-x, v0, out));
}
__device__ __forceinline__ float bf16_bits_to_f32(uint16_t b) { return __int_as_float((uint32_t)b << 16); }
struct Escapes {
  const int* rowptr;
  const int* col;
  const int16_t* val;
};
template <int TMAX, typename XF>
__device__ __forceinline__ void fix_row(const Escapes& e, int row, int e0, int t0, int tstep, int m, float (&out)[TMAX], XF xrow) {
  const float v0 = row_v0(e0);
  const int b = e.rowptr[row], en = e.rowptr[row + 1];
  for (int i = b; i < en; i++) {
    const int k = e.col[i];
    const float w = bf16_bits_to_f32((uint16_t)e.val[i]);
#pragma unroll
    for (int j = 0; j < TMAX; j++) {
      const int t = t0 + j * tstep;
      if (t < m) out[j] = escape_fix(out[j], xrow(t, k), w, v0);
    }
  }
}
}






#define QKV_MUTANT 0


#define QKV_DELAY_US 0

namespace qkvc {
__device__ __forceinline__ void probe_delay(int b) {
  if (QKV_DELAY_US > 0 && b % 3 == 0) {
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); } while (t - t0 < (unsigned long long)QKV_DELAY_US * 1000ull);
  }
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t a, uint32_t n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(n)); }
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n @!p bra W_%=;\n}\n"
               :: "r"(a), "r"(parity), "n"(1000000) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory"); }
__device__ __forceinline__ void mbar_expect(uint32_t a, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("{.reg .b64 pol; createpolicy.fractional.L2::evict_first.b64 pol, 1.0; cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], pol;}"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma3d_g2s(uint32_t dst, const CUtensorMap* tm, int c0, int c1, int c2, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
               :: "r"(dst), "l"(tm), "r"(c0), "r"(c1), "r"(c2), "r"(bar) : "memory");
}
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t lds32(uint32_t a) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v; }
__device__ __forceinline__ float lds_f32(uint32_t a) { float v; asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(a)); return v; }
__device__ __forceinline__ void sts_f32(uint32_t a, float v) { asm volatile("st.shared.f32 [%0], %1;" :: "r"(a), "f"(v) : "memory"); }
__device__ __forceinline__ void sts_u32(uint32_t a, uint32_t v) { asm volatile("st.shared.u32 [%0], %1;" :: "r"(a), "r"(v) : "memory"); }
__device__ __forceinline__ void lds_decode_fu12(uint32_t fu, int lane, uint32_t (&r)[4][4]) {
  uint32_t w[12];
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3]) : "r"(fu + lane * 16));
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w[4]), "=r"(w[5]), "=r"(w[6]), "=r"(w[7]) : "r"(fu + 512 + lane * 16));
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w[8]), "=r"(w[9]), "=r"(w[10]), "=r"(w[11]) : "r"(fu + 1024 + lane * 16));
#pragma unroll
  for (int sp = 0; sp < 4; sp++) bf12::decode_frag(w[3 * sp], w[3 * sp + 1], w[3 * sp + 2], bf12::K_BITS, r[sp]);
}
__device__ __forceinline__ void st_tagged(unsigned long long* p, float v, uint32_t tag) {
  const unsigned long long w = ((unsigned long long)tag << 32) | __float_as_uint(v);
  asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" :: "l"(p), "l"(w) : "memory");
}
__device__ __forceinline__ unsigned long long ld_tagged(const unsigned long long* p) {
  unsigned long long w;
  asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(w) : "l"(p) : "memory");
  return w;
}
__device__ __forceinline__ void esc_rows(const int* __restrict__ rowptr, const uint32_t* __restrict__ ent,
                                         const int* __restrict__ e0, const __nv_bfloat16* x, int K, int r0, int nr,
                                         int T, float* c, int cld, int lane) {
  for (int i = lane; i < nr * cld; i += 32) c[i] = 0.f;
  if (QKV_MUTANT & 8) { asm volatile("griddepcontrol.wait;" ::: "memory"); return; }
  const int rp = __ldg(rowptr + r0 + (lane <= nr ? lane : nr));
  const float v0 = lane < nr ? __int_as_float(__ldg(e0 + r0 + lane) << 23) : 0.f;
  const int e_beg = __shfl_sync(0xFFFFFFFFu, rp, 0), e_end = __shfl_sync(0xFFFFFFFFu, rp, nr);
  constexpr int ME = 2, MI = 8;
  bool waited = false;
  for (int eb = e_beg; eb < e_end; eb += 32 * ME) {
    const int n = min(e_end - eb, 32 * ME);
    uint32_t en[ME];
    float dw[ME];
    int row[ME];
#pragma unroll
    for (int m = 0; m < ME; m++) {
      const int e = eb + lane + 32 * m;
      en[m] = e < e_end ? __ldg(ent + e) : 0u;
      int rw = 0;
      for (int i = 1; i < nr; i++) rw = (__shfl_sync(0xFFFFFFFFu, rp, i) <= e) ? i : rw;
      row[m] = rw;
      dw[m] = __uint_as_float(en[m] << 16) - __shfl_sync(0xFFFFFFFFu, v0, rw);
    }
    if (!waited) {
      asm volatile("griddepcontrol.wait;" ::: "memory");
      waited = true;
    }
    for (int ib = 0; ib < n * T; ib += 32 * MI) {
      float xv[MI], dv[MI];
      int ci[MI];
#pragma unroll
      for (int j = 0; j < MI; j++) {
        const int it = ib + lane + 32 * j;
        const int le = it / T, t = it - le * T;
        uint32_t k = 0;
        float d = 0.f;
        int r = 0;
#pragma unroll
        for (int m = 0; m < ME; m++) {
          const uint32_t km = __shfl_sync(0xFFFFFFFFu, en[m], le & 31) >> 16;
          const float dm = __shfl_sync(0xFFFFFFFFu, dw[m], le & 31);
          const int rm = __shfl_sync(0xFFFFFFFFu, row[m], le & 31);
          if ((le >> 5) == m) { k = km; d = dm; r = rm; }
        }
        ci[j] = it < n * T ? r * cld + t : -1;
        dv[j] = d;
        uint16_t xb = 0;
        if (it < n * T) asm volatile("ld.relaxed.gpu.global.u16 %0, [%1];" : "=h"(xb) : "l"(x + (size_t)t * K + k));
        xv[j] = __uint_as_float((uint32_t)xb << 16);
      }
#pragma unroll
      for (int j = 0; j < MI; j++)
        if (ci[j] >= 0) atomicAdd(c + ci[j], xv[j] * dv[j]);
    }
  }
  if (!waited) asm volatile("griddepcontrol.wait;" ::: "memory");
}
typedef CUresult (*TmEncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                               const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                               CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
inline TmEncodeFn tm_encode() {
  static TmEncodeFn fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult qr;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&fn, 12000, cudaEnableDefault, &qr);
  }
  return fn;
}
inline bool x_tmap(CUtensorMap* tm, const void* x, int T, int nkb) {
  cuuint64_t dims[3] = {64, (cuuint64_t)T, 128};
  cuuint64_t strides[2] = {8192 * 2, 128};
  cuuint32_t box[3] = {64, (cuuint32_t)T, (cuuint32_t)nkb}, es[3] = {1, 1, 1};
  TmEncodeFn fn = tm_encode();
  return fn && fn(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(x), dims, strides, box, es,
                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}
}


namespace qkv8 {
constexpr int C = 128, NST = 18, FUB = 1536, SW = 8 * FUB;
constexpr int N_OUT = 2304, MAIN_ROWS = 2048, K = 8192;
constexpr int NSMAX = 6, NPW = 3, NCW = 8, NHW = 2, NTHR = (NCW + NPW + NHW) * 32;
struct Args {
  const uint8_t* w;
  const int* e0;
  const int* esc_rowptr;
  const uint32_t* esc_ent;
  const __nv_bfloat16* x;
  unsigned long long* part;
  unsigned* ctr;
  __nv_bfloat16* out;
  unsigned long long* st;
  int T;
  int trig_stage;
};




#define Q8_ST(i) ((void)0)

__device__ __forceinline__ int stage_kb0(int j, int pp) { return j < 2 ? 16 * pp + 8 * j : 8 * (j - 2); }
__global__ void __launch_bounds__(NTHR, 2) qkv8_kernel(const __grid_constant__ CUtensorMap tmX, const __grid_constant__ Args a) {
  using namespace qkvc;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);



  constexpr int TRIG = QKV_TRIGGER_STAGE;
  if (TRIG < 0) asm volatile("griddepcontrol.launch_dependents;");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int b = blockIdx.x, pe = b >> 3, pp = b & 7;
  const int T = a.T, NS = T <= 4 ? 6 : 4;
  const uint32_t XB = (uint32_t)(T * 8 * 128), SLOT = (SW + XB + 1023) & ~1023u;
  const uint32_t ring = smem_u32(smem);
  const uint32_t red = ring + NS * SLOT;
  const uint32_t corr = red + NCW * 16 * 8 * 4;
  const uint32_t scs = corr + 32 * 8 * 4;
  const uint32_t bars = scs + 32 * 4;
  const uint32_t full0 = bars, empty0 = bars + 8 * NSMAX, epw = bars + 16 * NSMAX;
  auto fill = [&](int j, int sl) {
    const uint32_t sb = ring + sl * SLOT;
    mbar_expect(full0 + 8 * sl, SW + XB);
    tma3d_g2s(sb + SW, &tmX, 0, 0, stage_kb0(j, pp), full0 + 8 * sl);
    bulk_g2s(sb, a.w + ((size_t)j * C + b) * SW, SW, full0 + 8 * sl);
  };
  const int p = warp - NCW;
  if (p >= 0 && p < NPW) {
    if (p == 0 && lane == 0) {
      Q8_ST(0);



      for (int i = 0; i < NS; i++) {
        mbar_init(full0 + 8 * i, 1);
        mbar_init(empty0 + 8 * i, NCW);
      }
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    asm volatile("bar.sync 2, %0;" :: "n"(NPW * 32) : "memory");
    if (lane == 0) {
      asm volatile("prefetch.tensormap [%0];" :: "l"(&tmX) : "memory");
      asm volatile("griddepcontrol.wait;" ::: "memory");
      for (int j = p; j < NS; j += NPW) fill(j, j);
      if (p == 0) {
        const unsigned ep = a.ctr[b] + 1;
        a.ctr[b] = ep;
        sts_u32(epw, ep);
        Q8_ST(1);
      }
    }
    __syncwarp();
  } else if (warp == NCW + NPW) {
    const int row = lane < 16 ? MAIN_ROWS + 16 * pe + lane : 16 * b + (lane - 16);
    sts_f32(scs + 4 * lane, __int_as_float((__ldg(a.e0 + row) - 112 + 127) << 23));
  }
  __syncthreads();
  const int gq = lane >> 2, q = lane & 3;
  const uint32_t ep = lds32(epw);
  if (p >= 0 && p < NPW) {
    if (lane == 0) {
      int sl = NS % NS, ph = 0;
      for (int j = NS; j < NST; j++) {
        sl = j % NS;
        ph = ((j / NS) - 1) & 1;
        if (sl % NPW != p) continue;
        mbar_wait(empty0 + 8 * sl, ph);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        fill(j, sl);
      }
    }
    __syncwarp();
  } else if (warp >= NCW + NPW) {
    float* c = reinterpret_cast<float*>(smem + (corr - ring));
    if (warp == NCW + NPW) {
      esc_rows(a.esc_rowptr, a.esc_ent, a.e0, a.x, K, 16 * b, 16, T, c + 16 * 8, 8, lane);
    } else if (pp == 0) {
      esc_rows(a.esc_rowptr, a.esc_ent, a.e0, a.x, K, MAIN_ROWS + 16 * pe, 16, T, c, 8, lane);
      __syncwarp();
      for (int v = lane; v < 16 * T; v += 32) {
        const int row = v / T, t = v - row * T;
        unsigned long long w[8];
#pragma unroll
        for (int sp = 0; sp < 8; sp++) w[sp] = ld_tagged(a.part + ((size_t)(pe * 8 + sp) * 16 + row) * 8 + t);
        float sum = 0.f;
#pragma unroll
        for (int sp = 0; sp < 8; sp++) {
          const unsigned long long* pq = a.part + ((size_t)(pe * 8 + sp) * 16 + row) * 8 + t;
          while (!(QKV_MUTANT & 1) && (uint32_t)(w[sp] >> 32) != ep) w[sp] = ld_tagged(pq);
          sum += __uint_as_float((uint32_t)w[sp]);
        }
        sum += c[row * 8 + t];
        a.out[(size_t)t * N_OUT + MAIN_ROWS + 16 * pe + row] = __float2bfloat16_rn(sum);
      }
    }
    asm volatile("bar.arrive 1, %0;" :: "n"((NCW + NHW) * 32) : "memory");
  } else {
    float acc[2][4];
    acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = acc[1][0] = acc[1][1] = acc[1][2] = acc[1][3] = 0.f;
    const int mi = lane >> 3;
    int t8 = lane & 7;
    t8 = t8 < T ? t8 : T - 1;
    const int r = warp * T + t8;
    int sl = 0, ph = 0;
    for (int j = 0; j < NST; j++) {
      mbar_wait(full0 + 8 * sl, ph);
      if (tid == 0 && j == 0) Q8_ST(2);



      if (tid == 0 && j == (a.trig_stage > 0 ? a.trig_stage : TRIG)) asm volatile("griddepcontrol.launch_dependents;");
      const uint32_t sb = ring + sl * SLOT;
      uint32_t bf[4][2], ra[4][4];
#pragma unroll
      for (int sp = 0; sp < 4; sp += 2)
        ldsm_x4(sb + SW + r * 128 + ((((2 * sp + mi)) ^ (r & 7)) << 4), bf[sp][0], bf[sp][1], bf[sp + 1][0], bf[sp + 1][1]);
      lds_decode_fu12(sb + warp * FUB, lane, ra);
#pragma unroll
      for (int sp = 0; sp < 4; sp++) mma16816(acc[sp & 1], ra[sp], bf[sp][0], bf[sp][1]);
      __syncwarp();
      if (lane == 0) mbar_arrive(empty0 + 8 * sl);
      if (++sl == NS) { sl = 0; ph ^= 1; }
      if (j == 1 || j == NST - 1) {
#pragma unroll
        for (int hh = 0; hh < 4; hh++)
          sts_f32(red + 4 * ((warp * 16 + gq + 8 * (hh >> 1)) * 8 + 2 * q + (hh & 1)), acc[0][hh] + acc[1][hh]);
        acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = acc[1][0] = acc[1][1] = acc[1][2] = acc[1][3] = 0.f;
        const bool piece = j == 1;
        if (piece) asm volatile("bar.sync 3, %0;" :: "n"(NCW * 32) : "memory");
        else asm volatile("bar.sync 1, %0;" :: "n"((NCW + NHW) * 32) : "memory");
        if (piece) probe_delay(b);
        else if (QA_DELAY_US > 0 && b % 3 == 0) {
          unsigned long long t0_, t_;
          asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0_));
          do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); } while (t_ - t0_ < (unsigned long long)QA_DELAY_US * 1000ull);
        }
        for (int v = tid; v < 16 * T; v += NCW * 32) {
          const int row = v / T, t = v - row * T;
          float sum = 0.f;
#pragma unroll
          for (int ww = 0; ww < NCW; ww++) sum += lds_f32(red + 4 * ((ww * 16 + row) * 8 + t));
          if (piece) {
            st_tagged(a.part + ((size_t)(pe * 8 + pp) * 16 + row) * 8 + t, sum * lds_f32(scs + 4 * row), ep);
          } else {
            const float val = __fmaf_rn(sum, lds_f32(scs + 4 * (16 + row)), lds_f32(corr + 4 * ((16 + row) * 8 + t)));
            a.out[(size_t)t * N_OUT + 16 * b + row] = __float2bfloat16_rn(val);
          }
        }
        if (piece) asm volatile("bar.sync 3, %0;" :: "n"(NCW * 32) : "memory");
      }
    }
    if (tid == 0) Q8_ST(3);
  }
  __syncthreads();
  if (tid == 0) Q8_ST(4);
  if (tid == 0) Q8_ST(5);
}
inline size_t smem_bytes(int T) {
  const size_t slot = (SW + T * 8 * 128 + 1023) & ~1023;
  return 1024 + (T <= 4 ? 6 : 4) * slot + NCW * 16 * 8 * 4 + 32 * 8 * 4 + 32 * 4 + 16 * NSMAX + 16;
}
inline cudaError_t launch(const Args& a, cudaStream_t st, bool pdl = true) {
  const int T = a.T;
  if (T < 1 || T > 8) return cudaErrorInvalidValue;
  CUtensorMap tm;
  if (!qkvc::x_tmap(&tm, a.x, T, 8)) return cudaErrorInvalidValue;
  const size_t smem = smem_bytes(T);
  cudaError_t e = cudaFuncSetAttribute(qkv8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  if (e != cudaSuccess) return e;
  cudaFuncSetAttribute(qkv8_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(C);
  cfg.blockDim = dim3(NTHR);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = pdl ? 1 : 0;
  return cudaLaunchKernelEx(&cfg, qkv8_kernel, tm, a);
}
}


namespace qkv32 {
constexpr int G = 16, S = 8, TPC = 9, KBS = 16, C = G * S, ROWS = TPC * 16;

#define QKV32_CL 1




constexpr int N_OUT = 2304, K = 8192, FUB = 1536, SW = TPC * FUB;
constexpr int NS = 5, NPW = 3, NCW = TPC, NTHR = (NCW + NPW + 1) * 32;
struct Args {
  const uint8_t* w;
  const int* e0;
  const int* esc_rowptr;
  const uint32_t* esc_ent;
  const __nv_bfloat16* x;
  float* part;
  unsigned* ctr;
  unsigned* flag;
  __nv_bfloat16* out;
  unsigned long long* st;
  int T;
};




#define Q32_ST(i) ((void)0)

template <int NT>
__global__ void __launch_bounds__(NTHR, 2) qkv32_kernel(const __grid_constant__ CUtensorMap tmX, const __grid_constant__ Args a) {
  using namespace qkvc;
  constexpr int NCH = NT == 1 ? 2 : 1;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);






  constexpr int TRIG = QKV32_TRIGGER_STAGE < KBS ? QKV32_TRIGGER_STAGE : KBS + 99;
  if (TRIG < 0) asm volatile("griddepcontrol.launch_dependents;");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int bl = blockIdx.x, g = QKV32_CL ? bl / S : bl % G, s = QKV32_CL ? bl % S : bl / G, b = s * G + g;
  const int T = a.T;
  const uint32_t XB = (uint32_t)(T * 128), SLOT = (XB + SW + 1023) & ~1023u;
  const uint32_t ring = smem_u32(smem);
  const uint32_t corr = ring + NS * SLOT;
  const uint32_t scs = corr + 18 * 32 * 4;
  const uint32_t bars = scs + ROWS * 4;
  const uint32_t full0 = bars, empty0 = bars + 8 * NS, epw = bars + 16 * NS;
  const uint32_t rbar = epw + 8, recv = epw + 16;
  auto fill = [&](int j, int sl) {
    const uint32_t sb = ring + sl * SLOT;
    mbar_expect(full0 + 8 * sl, SW + XB);
    tma3d_g2s(sb, &tmX, 0, 0, s * KBS + j, full0 + 8 * sl);
    bulk_g2s(sb + XB, a.w + ((size_t)j * C + b) * SW, SW, full0 + 8 * sl);
  };
  const int p = warp - NCW;
  if (p >= 0 && p < NPW) {
    if (p == 0 && lane == 0) {
      Q32_ST(0);
      for (int i = 0; i < NS; i++) {
        mbar_init(full0 + 8 * i, 1);
        mbar_init(empty0 + 8 * i, NCW);
      }
      if (QKV32_CL) {
        mbar_init(rbar, 1);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(rbar), "r"((unsigned)((S - 1) * 18 * T * 4)) : "memory");
      }
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    asm volatile("bar.sync 2, %0;" :: "n"(NPW * 32) : "memory");
    if (lane == 0) {
      asm volatile("prefetch.tensormap [%0];" :: "l"(&tmX) : "memory");
      asm volatile("griddepcontrol.wait;" ::: "memory");
      for (int j = p; j < NS; j += NPW) fill(j, j);
      if (p == 0) {
        const unsigned ep = a.ctr[b] + 1;
        a.ctr[b] = ep;
        sts_u32(epw, ep);
        Q32_ST(1);
      }
    }
    __syncwarp();
  } else if (warp == NCW + NPW) {
    for (int i = lane; i < ROWS; i += 32) sts_f32(scs + 4 * i, __int_as_float((__ldg(a.e0 + g * ROWS + i) - 112 + 127) << 23));
  }
  __syncthreads();
  if (QKV32_CL) asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  const int gq = lane >> 2, q = lane & 3;
  const uint32_t ep = lds32(epw);
  if (p >= 0 && p < NPW) {
    if (lane == 0) {
      for (int j = NS; j < KBS; j++) {
        const int sl = j % NS;
        if (sl % NPW != p) continue;
        mbar_wait(empty0 + 8 * sl, ((j / NS) - 1) & 1);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        fill(j, sl);
      }
    }
    __syncwarp();
  } else if (warp == NCW + NPW) {
    esc_rows(a.esc_rowptr, a.esc_ent, a.e0, a.x, K, g * ROWS + 18 * s, 18, T,
             reinterpret_cast<float*>(smem + (corr - ring)), 32, lane);
  } else {
    float acc[NCH][NT][4];
#pragma unroll
    for (int c = 0; c < NCH; c++)
#pragma unroll
      for (int jn = 0; jn < NT; jn++) acc[c][jn][0] = acc[c][jn][1] = acc[c][jn][2] = acc[c][jn][3] = 0.f;
    const int mi = lane >> 3;
    int sl = 0, ph = 0;
    for (int j = 0; j < KBS; j++) {
      mbar_wait(full0 + 8 * sl, ph);
      if (tid == 0 && j == 0) Q32_ST(2);
      if (TRIG >= 0 && tid == 0 && j == TRIG) asm volatile("griddepcontrol.launch_dependents;");
      const uint32_t sb = ring + sl * SLOT;
      uint32_t bf[NT][4][2], ra[4][4];
#pragma unroll
      for (int jn = 0; jn < NT; jn++) {
        int t = 8 * jn + (lane & 7);
        t = t < T ? t : T - 1;
#pragma unroll
        for (int sp = 0; sp < 4; sp += 2)
          ldsm_x4(sb + t * 128 + ((((2 * sp + mi)) ^ (t & 7)) << 4), bf[jn][sp][0], bf[jn][sp][1], bf[jn][sp + 1][0], bf[jn][sp + 1][1]);
      }
      lds_decode_fu12(sb + XB + warp * FUB, lane, ra);
#pragma unroll
      for (int sp = 0; sp < 4; sp++)
#pragma unroll
        for (int jn = 0; jn < NT; jn++) mma16816(acc[sp % NCH][jn], ra[sp], bf[jn][sp][0], bf[jn][sp][1]);
      __syncwarp();
      if (lane == 0) mbar_arrive(empty0 + 8 * sl);
      if (++sl == NS) { sl = 0; ph ^= 1; }
    }
    if (tid == 0) Q32_ST(3);
    if ((QKV_MUTANT & 4) && tid == 0) asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(a.flag + b), "r"(ep) : "memory");
    probe_delay(b);
    float* part = a.part + (size_t)b * ROWS * T;
    const int ra_ = warp * 16 + gq, rb_ = ra_ + 8;
    const float sca = lds_f32(scs + 4 * ra_), scb = lds_f32(scs + 4 * rb_);
    if (QKV32_CL) {




      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#pragma unroll
      for (int jn = 0; jn < NT; jn++)
#pragma unroll
        for (int hh = 0; hh < 4; hh++) {
          const int row = (hh >> 1) ? rb_ : ra_, t = 8 * jn + 2 * q + (hh & 1);
          float v = acc[0][jn][hh];
          if (NCH == 2) v += acc[NCH - 1][jn][hh];
          v *= (hh >> 1) ? scb : sca;
          if (t < T) {
            const int dst = row / 18;
            const uint32_t la = recv + 4u * (uint32_t)((s * 18 + row % 18) * T + t);
            if (dst == s) sts_f32(la, v);
            else {
              uint32_t ra, rr;
              asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(la), "r"(dst));
              asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rr) : "r"(rbar), "r"(dst));
              asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" :: "r"(ra), "r"(__float_as_uint(v)), "r"(rr) : "memory");
            }
          }
        }
    } else {
#pragma unroll
    for (int jn = 0; jn < NT; jn++)
#pragma unroll
      for (int hh = 0; hh < 4; hh++) {
        const int row = (hh >> 1) ? rb_ : ra_, t = 8 * jn + 2 * q + (hh & 1);
        float v = acc[0][jn][hh];
        if (NCH == 2) v += acc[NCH - 1][jn][hh];
        if (t < T) part[(size_t)row * T + t] = v * ((hh >> 1) ? scb : sca);
      }
    }
  }
  if (QKV32_CL && ((p >= 0 && p < NPW) || warp == NCW + NPW)) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  __syncthreads();
  if (QKV32_CL) {

    if (warp == 0) {
      asm volatile("{\n .reg .pred pq;\n WQ_%=:\n mbarrier.try_wait.parity.shared::cta.b64 pq, [%0], 0;\n @!pq bra WQ_%=;\n}\n" :: "r"(rbar) : "memory");
    }

    __syncthreads();
    for (int v = tid; v < 18 * T; v += NTHR) {
      const int r = v / T, t = v - r * T;
      float sum = 0.f;
#pragma unroll
      for (int sp = 0; sp < S; sp++) sum += lds_f32(recv + 4u * (uint32_t)((sp * 18 + r) * T + t));
      sum += lds_f32(corr + 4 * (r * 32 + t));
      a.out[(size_t)t * N_OUT + g * ROWS + 18 * s + r] = __float2bfloat16_rn(sum);
    }
    if (tid == 0) Q32_ST(5);
    return;
  }
  if (tid == 0) {
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(a.flag + b), "r"(ep) : "memory");
    Q32_ST(4);
  }
  if (warp == 0) {
    if (lane < S) {
      const unsigned* fp = a.flag + lane * G + g;
      unsigned f;
      do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(f) : "l"(fp) : "memory"); } while (!(QKV_MUTANT & 2) && f != ep);
    }
    __syncwarp();
  }
  __syncthreads();
  for (int v = tid; v < 18 * T; v += NTHR) {
    const int r = v / T, t = v - r * T;
    const float* pq = a.part + ((size_t)g * ROWS + 18 * s + r) * T + t;
    float xs[S];
#pragma unroll
    for (int sp = 0; sp < S; sp++) xs[sp] = __ldcg(pq + (size_t)sp * G * ROWS * T);
    float sum = 0.f;
#pragma unroll
    for (int sp = 0; sp < S; sp++) sum += xs[sp];
    sum += lds_f32(corr + 4 * (r * 32 + t));
    a.out[(size_t)t * N_OUT + g * ROWS + 18 * s + r] = __float2bfloat16_rn(sum);
  }
  if (tid == 0) Q32_ST(5);
}
inline size_t smem_bytes(int T) {
  const size_t slot = (SW + T * 128 + 1023) & ~1023;
  return 1024 + NS * slot + 18 * 32 * 4 + ROWS * 4 + 16 * NS + 16 + (QKV32_CL ? 16 + (size_t)S * 18 * T * 4 : 0);
}
template <int NT>
inline cudaError_t launch_t(const CUtensorMap& tm, const Args& a, cudaStream_t st, bool pdl) {
  auto k = qkv32_kernel<NT>;
  const size_t smem = smem_bytes(a.T);
  cudaError_t e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  if (e != cudaSuccess) return e;
  cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(C);
  cfg.blockDim = dim3(NTHR);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  at[1].id = cudaLaunchAttributeClusterDimension;
  at[1].val.clusterDim.x = QKV32_CL ? S : 1; at[1].val.clusterDim.y = 1; at[1].val.clusterDim.z = 1;
  cfg.attrs = pdl ? at : at + 1;
  cfg.numAttrs = pdl ? 2 : 1;
  return cudaLaunchKernelEx(&cfg, k, tm, a);
}
inline cudaError_t launch(const Args& a, cudaStream_t st, bool pdl = true) {
  const int T = a.T;
  if (T < 1 || T > 32) return cudaErrorInvalidValue;
  CUtensorMap tm;
  if (!qkvc::x_tmap(&tm, a.x, T, 1)) return cudaErrorInvalidValue;
  switch ((T + 7) / 8) {
    case 1: return launch_t<1>(tm, a, st, pdl);
    case 2: return launch_t<2>(tm, a, st, pdl);
    case 3: return launch_t<3>(tm, a, st, pdl);
    default: return launch_t<4>(tm, a, st, pdl);
  }
}
}


namespace bf12p {
struct Table {
  const int* off;
  const unsigned long long* ent;
  int units;
};
constexpr int MAXW = 64;
constexpr int NOUNIT = 0x7fffffff;
struct Stage {
  unsigned long long ent[8][MAXW];
};
struct Cursor {
  const unsigned long long* p;
  int n, c;
  int nu;
  uint32_t w;
};
__device__ __forceinline__ Cursor open(const Table& t, int sel, int ua, int nu, unsigned long long* slot, int lane) {
  const int* o = t.off + (size_t)sel * (t.units + 1);
  const int b = __ldg(o + ua), n = __ldg(o + ua + nu) - b;
  Cursor c;
  c.n = n;
  c.c = 0;
  if (n <= MAXW) {
    for (int i = lane; i < n; i += 32) slot[i] = __ldg(t.ent + b + i);
    c.p = slot;
  } else {
    c.p = t.ent + b;
  }
  __syncwarp();
  const unsigned long long x = n > 0 ? c.p[0] : 0ull;
  c.nu = n > 0 ? (int)(x >> 32) : NOUNIT;
  c.w = (uint32_t)x;
  return c;
}
template <int NT, typename XAT>
__device__ __forceinline__ void correct(float (&cor)[NT][4], Cursor& c, int u, int lane, XAT xat) {
  const int g = lane >> 2, t4 = lane & 3;
  while (c.nu <= u) {
    const uint32_t w = c.w;
    if (c.nu == u && (int)((w >> 18) & 7u) == g) {
      const int rg = (w >> 21) & 3, kk = ((w >> 24) & 3) * 16 + (rg >> 1) * 8 + ((w >> 16) & 3) * 2 + ((w >> 23) & 1);
      const float d = __uint_as_float((w & 0xFFFFu) << 16) - 3.0517578125e-05f;
      const int h2 = (rg & 1) * 2;
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        const float x0 = xat(j * 8 + 2 * t4, kk), x1 = xat(j * 8 + 2 * t4 + 1, kk);
        if (h2) { cor[j][2] = __fmaf_rn(x0, d, cor[j][2]); cor[j][3] = __fmaf_rn(x1, d, cor[j][3]); }
        else { cor[j][0] = __fmaf_rn(x0, d, cor[j][0]); cor[j][1] = __fmaf_rn(x1, d, cor[j][1]); }
      }
    }
    if (++c.c < c.n) {
      const unsigned long long x = c.p[c.c];
      c.nu = (int)(x >> 32);
      c.w = (uint32_t)x;
    } else {
      c.nu = NOUNIT;
    }
  }
}
}




namespace g_ob1c {
constexpr int BK = 64, PAD = 72, NCW = 8, NCT = 32 * NCW, NTHR = NCT + 32;
constexpr int N = 8192, K = 1024, KB = K / BK, NTILE = N / 64;
constexpr int MAXT = 32;



template <int NT> __host__ __device__ constexpr bool xt_on() { return G_XTMA == 1 || (G_XTMA == 2 && NT >= 2); }
struct Params {
  const uint8_t* w;
  long long kb_stride;
  const int64_t* tile_off;
  const int* e0;
  bf12p::Table pt;
  const __nv_bfloat16* x;
  const float* s;
  const float* al;
  const float* be;
  const float* wpre;
  float* s1;
  __nv_bfloat16* h;
  unsigned long long* part;
  unsigned* gen;
  unsigned long long* stamps;
  int T; __nv_bfloat16* x2; float* af; float* part2;
  alignas(64) CUtensorMap xmap;
};
template <int NT> __host__ __device__ constexpr int xrb() { return xt_on<NT>() ? 128 : PAD * 2; }
template <int NT, int CL, int TS, bool SPL = false>
constexpr size_t smem_bytes() {
  return (size_t)TS * (4 * bf12::FU_BYTES + 8 * NT * xrb<NT>()) + 2 * TS * 8 + 16 + (size_t)8 * NT * 68 * 4 +
         (CL > 1 ? (size_t)(CL - 1) * 8 * NT * 16 : 0) + (SPL && NT >= 2 ? (size_t)8 * NT * 8 : 0) + sizeof(bf12p::Stage);
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ unsigned long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}\n"
               :: "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void mma(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
using g_bn::bn_word;
using g_bn::bn_ld2;
using g_bn::bn_tag_ok;
using g_bn::bn_payload;
__device__ __forceinline__ float sel4(const float4& v, int k) { return k == 0 ? v.x : k == 1 ? v.y : k == 2 ? v.z : v.w; }



__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

template <int M>
__device__ __forceinline__ float tsum(float (&x)[M], int lane) {
  static_assert(M >= 1 && M <= 32 && (M & (M - 1)) == 0, "tsum: power of two <= 32");
#pragma unroll
  for (int st = 0; (M >> (st + 1)) >= 1; ++st) {
    const int h = M >> (st + 1), sh = 16 >> st;
    const bool b = (lane & sh) != 0;
#pragma unroll
    for (int j = 0; j < h; ++j) x[j] = (b ? x[j + h] : x[j]) + __shfl_xor_sync(0xffffffffu, b ? x[j] : x[j + h], sh);
  }
#pragma unroll
  for (int sh = 16 / M; sh >= 1; sh >>= 1) x[0] += __shfl_xor_sync(0xffffffffu, x[0], sh);
  return x[0];
}
template <int NT, int CL, int TS, bool SPL = false>
__global__ void __launch_bounds__(NTHR) o_b1_kernel(const __grid_constant__ Params p) {
  constexpr int TN = 8 * NT, WB = 4 * bf12::FU_BYTES, XR = xrb<NT>(), NG = NTILE / CL, GPL = (NG + 31) / 32;
  constexpr bool XT = xt_on<NT>();
  static_assert(NG % 32 == 0 || NG < 32, "groups per lane");
  static_assert(TS % 2 == 0, "even ring: each group owns every other stage (empty count 4)");
  static_assert(TS <= KB, "at most the tile's k-blocks");
  static_assert(!SPL || CL == 2, "split exchange: a pair, two token halves (SPL at NT 1 = lin4p6's T 1 lin instance)");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sW = smem;
  uint8_t* sX = smem + TS * WB;
  uint8_t* sB = sX + TS * TN * XR;
  float* sO = (float*)(sB + 2 * TS * 8 + 16);
  float4* slots = (float4*)(sO + TN * 68);
  float2* stat = (float2*)(slots + (CL > 1 ? (CL - 1) * TN : 0));
  bf12p::Stage* ps = (bf12p::Stage*)(stat + (SPL && NT >= 2 ? TN : 0));
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int tile = blockIdx.x, n0 = tile * 64, T = p.T;
  const uint32_t sW0 = smem_u32(sW), sX0 = smem_u32(sX), full0 = smem_u32(sB), empty0 = full0 + TS * 8;
  const uint32_t pbar = full0 + 2 * TS * 8, sbar = pbar + 8;
  if (XT && (sX0 & 1023u)) __trap();
  unsigned rank = 0;
  if (CL > 1) asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  unsigned long long* stp = p.stamps ? p.stamps + tile * 8 : nullptr;
  if (stp && tid == 0) stp[0] = gtime();
  for (int i = tid; i < TS * TN * XR / 16; i += NTHR) ((uint4*)sX)[i] = make_uint4(0, 0, 0, 0);
  if (tid == 0) {
    for (int s = 0; s < TS; ++s) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(full0 + s * 8), "r"((G_XBULK || XT) ? 1 : 1 + 32));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(empty0 + s * 8), "r"(4));
    }
    if (CL > 1 && rank == 0) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(pbar));
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(pbar), "r"((unsigned)((CL - 1) * T * 16)) : "memory");
    }
    if (SPL && NT >= 2) {
      unsigned n = 0;
      for (int t = 0; t < T; ++t) n += ((t >> 3) & 1) != (int)rank;
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(sbar));
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(sbar), "r"(n * 8) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  if (CL > 1) asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;");
  if (warp == NCW) {
    const uint8_t* wbase = p.w + p.tile_off[tile];
    const unsigned stage_tx = WB + (XT ? TN * 128 : G_XBULK ? T * 128 : 0);
    auto wcopy = [&](int i, int stg) {
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(full0 + stg * 8), "r"(stage_tx) : "memory");
      asm volatile("{.reg .b64 pol; createpolicy.fractional.L2::evict_first.b64 pol, 1.0; cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], pol;}"
                   :: "r"(sW0 + stg * WB), "l"(wbase + (size_t)i * p.kb_stride), "r"(WB), "r"(full0 + stg * 8) : "memory");
    };
    auto xcopy = [&](int kb, int stg) {
      if constexpr (XT) {
        if (lane == 0) g_tma::load_x(sX0 + stg * TN * XR, &p.xmap, kb * BK, 0, full0 + stg * 8);
        return;
      }
      if (G_XBULK) {
        if (lane < T)
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 128, [%2];"
                       :: "r"(sX0 + (stg * TN + lane) * XR), "l"(p.x + (size_t)lane * K + kb * BK), "r"(full0 + stg * 8) : "memory");
        return;
      }
      for (int c = lane; c < TN * 8; c += 32) {
        const int row = c >> 3, seg = c & 7;
        const bool v = row < T;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(sX0 + (stg * TN + row) * XR + seg * 16),
                        "l"(p.x + (size_t)(v ? row : 0) * K + kb * BK + seg * 8), "r"(v ? 16 : 0));
      }
      asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(full0 + stg * 8) : "memory");
    };
    if (lane == 0)
      for (int i = 0; i < TS; ++i) wcopy(i, i);
    __syncwarp();
    asm volatile("griddepcontrol.wait;" ::: "memory");
    for (int i = 0; i < TS; ++i) xcopy(i, i);
    for (int i = TS; i < KB; ++i) {
      const int stg = i % TS;
      mbar_wait(empty0 + stg * 8, ((i / TS) - 1) & 1);
      if (lane == 0) wcopy(i, stg);
      __syncwarp();
      xcopy(i, stg);
    }
    if (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    return;
  }
  if (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");



  const unsigned expected = g_bn::bn_ld_gen(p.gen) + 1;

  const int cc = n0 + 2 * lane;
  const float2 alv = *(const float2*)(p.al + cc), bev = *(const float2*)(p.be + cc), wv = *(const float2*)(p.wpre + cc);
  float2 sv[NT];
#pragma unroll
  for (int i = 0; i < NT; ++i) {
    const int t = warp + 8 * i;
    sv[i] = t < T ? *(const float2*)(p.s + (size_t)t * N + cc) : make_float2(0.f, 0.f);
  }
  bf12p::Cursor pc = bf12p::open(p.pt, warp & 3, tile * KB, KB, ps->ent[warp], lane);
  const int2 e0v = *(const int2*)(p.e0 + cc);
  const float2 scv = make_float2(bf12::row_scale(e0v.x), bf12::row_scale(e0v.y));
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (stp && tid == 0) stp[1] = gtime(); if constexpr (SPL && NT == 1) { if (warp < T) *(__nv_bfloat162*)(p.x2 + (size_t)warp * N + cc) = __floats2bfloat162_rn(alv.x * wv.x * sv[0].x, alv.y * wv.y * sv[0].y); }
  const int g = lane >> 2, t4 = lane & 3, grp = warp >> 2;
  float acc[NT][4], cor[NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = cor[j][0] = cor[j][1] = cor[j][2] = cor[j][3] = 0.f;
  const uint32_t kreg = bf12::K_BITS;
  const int fuo = (warp & 3) * bf12::FU_BYTES;
  {

    float acc2[NT][4];
#pragma unroll
    for (int j = 0; j < NT; ++j) acc2[j][0] = acc2[j][1] = acc2[j][2] = acc2[j][3] = 0.f;

    const uint32_t wl = sW0 + fuo + lane * 16;
    const uint32_t xr = XT ? sX0 + (lane & 7) * 128 : sX0 + (lane & 7) * XR + (lane >> 3) * 16;
    const uint32_t xc0 = XT ? (uint32_t)(((lane >> 3) ^ (lane & 7)) << 4) : 0u;
    const uint32_t xc1 = XT ? (uint32_t)(((4 + (lane >> 3)) ^ (lane & 7)) << 4) : 64u;
    int stg = grp;
    uint32_t par = 0;







#pragma unroll 1

    for (int i = grp; i < KB; i += 2) {



      mbar_wait(full0 + stg * 8, par);



      uint32_t r[4][4];
      {
        const uint32_t wa = wl + stg * WB;
        uint32_t w[12];
        asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3]) : "r"(wa));
        asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(w[4]), "=r"(w[5]), "=r"(w[6]), "=r"(w[7]) : "r"(wa + 512));
        asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(w[8]), "=r"(w[9]), "=r"(w[10]), "=r"(w[11]) : "r"(wa + 1024));
        bf12::decode_frag(w[0], w[1], w[2], kreg, r[0]);
        bf12::decode_frag(w[3], w[4], w[5], kreg, r[1]);
        bf12::decode_frag(w[6], w[7], w[8], kreg, r[2]);
        bf12::decode_frag(w[9], w[10], w[11], kreg, r[3]);
      }
      const uint32_t xs = xr + stg * (TN * XR);
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        uint32_t b0, b1, b2, b3;
        ldsm_x4(xs + j * 8 * (XT ? 128 : XR) + xc0, b0, b1, b2, b3);
        mma(acc[j], r[0][0], r[0][1], r[0][2], r[0][3], b0, b1);

        mma(acc2[j], r[1][0], r[1][1], r[1][2], r[1][3], b2, b3);



        ldsm_x4(xs + j * 8 * (XT ? 128 : XR) + xc1, b0, b1, b2, b3);
        mma(acc[j], r[2][0], r[2][1], r[2][2], r[2][3], b0, b1);

        mma(acc2[j], r[3][0], r[3][1], r[3][2], r[3][3], b2, b3);



      }
      if (pc.nu <= tile * KB + i) {
        const uint32_t xb = sX0 + stg * TN * XR;
        bf12p::correct<NT>(cor, pc, tile * KB + i, lane, [&](int tk, int kk) {
          const uint32_t a = XT ? g_tma::xaddr(xb, tk, kk >> 3) + (kk & 7) * 2 : xb + tk * XR + kk * 2;
          unsigned short v;
          asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(a));
          return __uint_as_float((uint32_t)v << 16);
        });
      }
      __syncwarp();
      if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(empty0 + stg * 8) : "memory");
      stg += 2;
      if (stg >= TS) { stg -= TS; par ^= 1u; }



    }







#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[j][e] += acc2[j][e];

  }
#pragma unroll
  for (int j = 0; j < NT; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e) acc[j][e] += cor[j][e];
  {
    const int rl = (warp & 3) * 16 + g;
    for (int pass = 1; pass >= 0; --pass) {
      if (grp == pass) {
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int tl = j * 8 + 2 * t4 + hh;
            if (pass) { sO[tl * 68 + rl] = acc[j][hh]; sO[tl * 68 + rl + 8] = acc[j][2 + hh]; }
            else { sO[tl * 68 + rl] += acc[j][hh]; sO[tl * 68 + rl + 8] += acc[j][2 + hh]; }
          }
      }
      asm volatile("bar.sync 1, %0;" :: "n"(NCT) : "memory");
    }
  }
  if (stp && tid == 0) stp[2] = gtime();
  if (stp && tid == 32) stp[7] = gtime();
  float2 av[NT];
  float q[NT][4];
#pragma unroll
  for (int i = 0; i < NT; ++i) {
    const int t = warp + 8 * i;
    av[i] = *(const float2*)(sO + (t < TN ? t : 0) * 68 + 2 * lane);
    av[i].x *= scv.x; av[i].y *= scv.y;
    g_bn::Part pt{0.f, 0.f, 0.f, 0.f};
    g_bn::bn_add(pt, sv[i].x, av[i].x, alv.x, bev.x);
    g_bn::bn_add(pt, sv[i].y, av[i].y, alv.y, bev.y);
    q[i][0] = pt.D; q[i][1] = pt.A; q[i][2] = pt.B; q[i][3] = pt.C;
  }
  const int grpi = tile / CL;
  if constexpr (NT <= 2) {
  constexpr int QM = 4 * NT, QG = 32 / QM;
  float qx[QM];
#pragma unroll
  for (int m = 0; m < QM; ++m) qx[m] = q[m >> 2][m & 3];
  const float qs = tsum<QM>(qx, lane);
  const int qm = lane / QG, qk = qm & 3, qt = warp + 8 * (qm >> 2);
  const bool qpub = (lane % QG) == 0 && qt < T; if constexpr (SPL && NT == 1) { if (warp < T) { *(__nv_bfloat162*)(p.x2 + (size_t)(T + warp) * N + cc) = __floats2bfloat162_rn(bev.x * wv.x * av[0].x, bev.y * wv.y * av[0].y); *(float2*)(p.af + (size_t)warp * N + cc) = av[0]; } if (qpub) p.part2[((size_t)qt * NTILE + tile) * 4 + qk] = qs; if (stp && tid == 0) { stp[3] = gtime(); stp[4] = stp[3]; stp[5] = stp[3]; } return; }
  if (CL == 1 || rank == 0) {

    if (CL > 1) mbar_wait(pbar, 0);

    if (stp && tid == 0) stp[6] = gtime();
    if (qpub) {
      float v = qs;
#pragma unroll
      for (int r = 1; r < CL; ++r) v += reinterpret_cast<const float*>(slots + (r - 1) * T + qt)[qk];
      bn_word(p.part + ((size_t)qt * NG + grpi) * 4 + qk, v, expected);
    }
  } else if (qpub) {



    uint32_t ra, rb;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(smem_u32(reinterpret_cast<float*>(slots + (rank - 1) * T + qt) + qk)), "r"(0));
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(pbar), "r"(0));
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" :: "r"(ra), "r"(__float_as_uint(qs)), "r"(rb) : "memory");
  }
  } else if constexpr (NT == 4) {
  float qs2[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    float qx[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) qx[m] = q[2 * h + (m >> 2)][m & 3];
    qs2[h] = tsum<8>(qx, lane);
  }
  const int qm = lane >> 2, qk = qm & 3;
  const bool qp0 = (lane & 3) == 0;
  if (CL == 1 || rank == 0) {

    if (CL > 1) mbar_wait(pbar, 0);

    if (stp && tid == 0) stp[6] = gtime();
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int qt = warp + 8 * (2 * h + (qm >> 2));
      if (qp0 && qt < T) {
        float v = qs2[h];
#pragma unroll
        for (int r = 1; r < CL; ++r) v += reinterpret_cast<const float*>(slots + (r - 1) * T + qt)[qk];
        bn_word(p.part + ((size_t)qt * NG + grpi) * 4 + qk, v, expected);
      }
    }
  } else {



#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int qt = warp + 8 * (2 * h + (qm >> 2));
      if (qp0 && qt < T) {
        uint32_t ra, rb;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(smem_u32(reinterpret_cast<float*>(slots + (rank - 1) * T + qt) + qk)), "r"(0));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(pbar), "r"(0));
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" :: "r"(ra), "r"(__float_as_uint(qs2[h])), "r"(rb) : "memory");
      }
    }
  }
  } else {
    static_assert(NT == 1 || NT == 2 || NT == 4, "o_b1: NT 1 / 2 / 4 only");
  }
  if (stp && tid == 0) stp[3] = gtime();
  asm volatile("bar.sync 1, %0;" :: "n"(NCT) : "memory");
  float tot[NT][4];
  {
    unsigned long long wd[NT][GPL][4];
    while (true) {
      bool ok = true;
#pragma unroll
      for (int i = 0; i < NT; ++i) {
        const int t = warp + 8 * i;
        if (t >= T || (SPL && (i & 1) != (int)rank)) continue;
#pragma unroll
        for (int j = 0; j < GPL; ++j) {
          const int gi = lane + 32 * j;
          if (gi >= NG) continue;
          const unsigned long long* src = p.part + ((size_t)t * NG + gi) * 4;
          bn_ld2(src, wd[i][j][0], wd[i][j][1]);
          bn_ld2(src + 2, wd[i][j][2], wd[i][j][3]);
#pragma unroll
          for (int k = 0; k < 4; ++k) ok &= bn_tag_ok(wd[i][j][k], expected);
        }
      }



      if (__all_sync(0xffffffffu, ok)) break;
      __nanosleep(G_POLL_NS);
    }
    if constexpr (NT == 4) {
      if constexpr (SPL) {
        float x[8];
#pragma unroll
        for (int ii = 0; ii < 2; ++ii)
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            float v = 0.f;
#pragma unroll
            for (int di = 0; di < 2; ++di)
#pragma unroll
              for (int j = 0; j < GPL; ++j)
                if (lane + 32 * j < NG && warp + 8 * (2 * ii + di) < T && di == (int)rank) v += bn_payload(wd[2 * ii + di][j][k]);
            x[ii * 4 + k] = v;
          }
        const float ts = tsum<8>(x, lane);
#pragma unroll
        for (int m = 0; m < 8; ++m) { const float u = __shfl_sync(0xffffffffu, ts, m * 4); tot[2 * (m >> 2)][m & 3] = u; tot[2 * (m >> 2) + 1][m & 3] = u; }
      } else {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          float x[8];
#pragma unroll
          for (int m = 0; m < 8; ++m) {
            float v = 0.f;
#pragma unroll
            for (int j = 0; j < GPL; ++j)
              if (lane + 32 * j < NG && warp + 8 * (2 * h + (m >> 2)) < T) v += bn_payload(wd[2 * h + (m >> 2)][j][m & 3]);
            x[m] = v;
          }
          const float ts = tsum<8>(x, lane);
#pragma unroll
          for (int m = 0; m < 8; ++m) tot[2 * h + (m >> 2)][m & 3] = __shfl_sync(0xffffffffu, ts, m * 4);
        }
      }
    } else {
      float x[4 * NT];
#pragma unroll
      for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          float v = 0.f;
#pragma unroll
          for (int j = 0; j < GPL; ++j)
            if (lane + 32 * j < NG && warp + 8 * i < T && !(SPL && (i & 1) != (int)rank)) v += bn_payload(wd[i][j][k]);
          x[i * 4 + k] = v;
        }
      const float ts = tsum<4 * NT>(x, lane);
#pragma unroll
      for (int m = 0; m < 4 * NT; ++m) tot[m >> 2][m & 3] = __shfl_sync(0xffffffffu, ts, m * (32 / (4 * NT)));
    }
  }
  if (stp && tid == 0) stp[4] = gtime();
  if (tile == 0 && tid == 0) g_bn::bn_st_gen(p.gen, expected);
  if constexpr (SPL) {
    const unsigned pr = rank ^ 1u;
#pragma unroll
    for (int i = 0; i < NT; ++i) {
      const int t = warp + 8 * i;
      if (t >= T || (i & 1) != (int)rank) continue;
      float ra, r;
      g_bn::bn_finish(g_bn::Part{tot[i][0], tot[i][1], tot[i][2], tot[i][3]}, ra, r);
      if (lane == 0) {
        stat[t] = make_float2(ra, r);
        uint32_t da, db;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(da) : "r"(smem_u32(stat + t)), "r"(pr));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(db) : "r"(sbar), "r"(pr));
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
                     :: "r"(da), "f"(ra), "f"(r), "r"(db) : "memory");
      }
    }

    mbar_wait(sbar, 0);

    asm volatile("bar.sync 1, %0;" :: "n"(NCT) : "memory");
  }
#pragma unroll
  for (int i = 0; i < NT; ++i) {
    const int t = warp + 8 * i;
    if (t >= T) continue;
    float ra, r;
    if constexpr (SPL) { const float2 sr = stat[t]; ra = sr.x; r = sr.y; }
    else g_bn::bn_finish(g_bn::Part{tot[i][0], tot[i][1], tot[i][2], tot[i][3]}, ra, r);
    const float2 v = make_float2(g_bn::bn_stream(sv[i].x, av[i].x, alv.x, bev.x, ra), g_bn::bn_stream(sv[i].y, av[i].y, alv.y, bev.y, ra));
    *(float2*)(p.s1 + (size_t)t * N + cc) = v;
    *(__nv_bfloat162*)(p.h + (size_t)t * N + cc) =
        __floats2bfloat162_rn(g_bn::bn_out(v.x, r, wv.x), g_bn::bn_out(v.y, r, wv.y));
  }
  if (stp && tid == 0) stp[5] = gtime();
}
template <int NT, int CL, int TS, bool SPL = false>
inline cudaError_t launch_t(const Params& p, cudaStream_t stream) {
  constexpr size_t smem = smem_bytes<NT, CL, TS, SPL>();
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(o_b1_kernel<NT, CL, TS, SPL>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    cudaFuncSetAttribute(o_b1_kernel<NT, CL, TS, SPL>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(NTILE);
  cfg.blockDim = dim3(NTHR);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = CL; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 2;
  static int resident = -1;
  if (resident < 0) cudaOccupancyMaxActiveClusters(&resident, o_b1_kernel<NT, CL, TS, SPL>, &cfg);
  if (resident < NTILE / CL) return cudaErrorCooperativeLaunchTooLarge;
  return cudaLaunchKernelEx(&cfg, o_b1_kernel<NT, CL, TS, SPL>, p);
}
inline int cl_sel[2][3] = {{2, 2, 2}, {2, 2, 2}};

#define G_OB1_TS {{16, 10, 10}, {12, 16, 10}}

inline int ts_sel[2][3] = G_OB1_TS;
inline int ts_t8[2] = {16, 16};
inline bool spl_sel = true;
inline int ts_force = 0;
template <int NT, int CL>
inline cudaError_t launch_ts(const Params& p, cudaStream_t st, int ts) {
  if constexpr (CL == 2 && NT >= 2) {
    if (spl_sel && ts == 8) return launch_t<NT, CL, 8, true>(p, st);
    if (spl_sel && ts == 12) return launch_t<NT, CL, 12, true>(p, st);
    if (spl_sel && !(NT == 2 && ts == 16)) return launch_t<NT, CL, 10, true>(p, st);
  }
  if constexpr (NT == 1) {
    if (ts == 4) return launch_t<NT, CL, 4>(p, st);
  }
  if (ts == 16) return launch_t<NT, CL, 16>(p, st);
  if (ts == 8) return launch_t<NT, CL, 8>(p, st);
  if (ts == 12) return launch_t<NT, CL, 12>(p, st);
  return launch_t<NT, CL, 10>(p, st);
}
inline cudaError_t launch(const Params& p0, cudaStream_t st, bool full = false) {
  if (p0.T < 1 || p0.T > MAXT) return cudaErrorInvalidValue;
  const int c = p0.T <= 8 ? 0 : p0.T <= 16 ? 1 : 2, cl = cl_sel[full][c], ts = ts_force > 0 ? ts_force : (c == 0 && p0.T >= 5 ? ts_t8[full] : ts_sel[full][c]);
  Params p = p0;
  if ((G_XTMA == 1 || c > 0) && !g_tma::make_x_map(&p.xmap, p.x, p.T, K, 8 << c)) return cudaErrorInvalidValue;
  if (p.x2) return (c == 0 && cl == 2 && p.T <= 4 && ts == 16) ? launch_t<1, 2, 16, true>(p, st) : (c == 0 && cl == 2 && p.T <= 4 && ts == 12) ? launch_t<1, 2, 12, true>(p, st) : cudaErrorInvalidValue; if (c == 0) return cl == 1 ? launch_ts<1, 1>(p, st, ts) : launch_ts<1, 2>(p, st, ts);
  if (c == 1) return launch_ts<2, 2>(p, st, ts);
  return cl == 2 ? launch_ts<4, 2>(p, st, ts) : cl == 4 ? launch_ts<4, 4>(p, st, ts) : launch_ts<4, 8>(p, st, ts);
}
}





#define TS_UB2_POLL_NS 32


#define TS_PEND 1


#define TS_PREW 8


#define TS_LATECW 1


#define TS_UB2_SILP 1


#define T32_SG 1





#define T32_SG_MINNT 2

namespace g_ub2c {
using namespace g_ob1c;
constexpr int KU = 4096, KBU = KU / BK;
constexpr int SL = 8;
constexpr int NFS = 1024;
constexpr int ZC = (N - NFS) / NTILE;
struct Params {
  const uint8_t* w;
  long long kb_stride;
  const int64_t* tile_off;
  const int* e0;
  bf12p::Table pt;
  bf12p::Table pt2;
  const __nv_bfloat16* y;
  const float* s1;
  const float* wpost;
  const float* al;
  const float* be;
  const float* wnext;
  float* s2;
  __nv_bfloat16* hid;
  float* zr; int zrn;
  unsigned long long* part;
  unsigned* gen;
  unsigned long long* stamps;
  int T;
  alignas(64) CUtensorMap xmap;
};
template <int NT, int CL, int TS, bool SM, bool WD = false, bool SPL = false>
constexpr size_t smem_bytes() {
  return (size_t)TS * ((WD ? 2 : 1) * 4 * bf12::FU_BYTES + 8 * NT * xrb<NT>()) + 2 * TS * 8 + 32 + (size_t)8 * NT * 68 * 4 +
         (SPL ? (size_t)8 * NT * 8 : 0) +
         (CL > 1 ? (size_t)(CL - 1) * 8 * NT * 16 : 0) + (SM ? (size_t)(CL - 1) * 8 * NT * 64 * 4 : 0) +
         (WD ? (size_t)8 * NT * (132 + 64) * 4 : 0) + sizeof(bf12p::Stage) +
         ((T32_SG && WD && NT >= T32_SG_MINNT) ? (size_t)8 * NT * 8 + 16 : 0);
}
template <int NT, int CL, int TS, bool SM, bool WD = false, bool SPL = false, bool CMB = false>
__global__ void __launch_bounds__(NTHR, SM ? 2 : 1) u_b2_kernel(const __grid_constant__ Params p) {
  constexpr int TN = 8 * NT, WB = 4 * bf12::FU_BYTES, XR = xrb<NT>(), NG = NTILE / CL, GPL = (NG + 31) / 32;
  constexpr bool XT = xt_on<NT>();
  constexpr int WBS = WD ? 2 * WB : WB;
  constexpr int KBC = SM ? KBU / SL : WD ? KBU / 2 : KBU;
  static_assert(!SM || (CL == SL && NT == 1 && TS == KBC), "mode S: one tile per cluster of 8, T <= 8, all stages");
  static_assert(!WD || (CL == 2 && !SM), "mode W: the cluster of 2 is the tile's two k-halves");
  static_assert(!SPL || (CL == 2 && NT >= 2 && !SM), "split exchange: a pair, two token halves");
  static_assert(NG % 32 == 0 || NG < 32, "groups per lane");
  static_assert(TS % 2 == 0, "even ring: each group owns every other stage (empty count 4)");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sW = smem;
  uint8_t* sX = smem + TS * WBS;
  uint8_t* sB = sX + TS * TN * XR;
  float* sO = (float*)(sB + 2 * TS * 8 + 32);
  float4* slots = (float4*)(sO + TN * 68);
  float* tslots = (float*)(slots + (CL > 1 ? (CL - 1) * TN : 0));
  float* sO2 = tslots + (SM ? (CL - 1) * TN * 64 : 0);
  float* recv = sO2 + (WD ? TN * 132 : 0);
  float2* stat = (float2*)(recv + (WD ? TN * 64 : 0));
  bf12p::Stage* ps = (bf12p::Stage*)(stat + (SPL ? TN : 0));
  constexpr bool SG = T32_SG && WD && NT >= T32_SG_MINNT;
  float2* const qst = (float2*)(ps + 1);
  const uint32_t qbar = smem_u32(qst + TN);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, T = p.T;
  unsigned rank = 0;
  if (CL > 1) asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  const int tile = SM ? blockIdx.x / SL : WD ? (blockIdx.x / 2) * 2 + (int)rank : blockIdx.x;
  const int wt0 = WD ? (blockIdx.x / 2) * 2 : tile;
  const int ks0 = (SM || WD) ? (int)rank * KBC : 0;
  const int n0 = tile * 64;
  const uint32_t sW0 = smem_u32(sW), sX0 = smem_u32(sX), full0 = smem_u32(sB), empty0 = full0 + TS * 8;
  const uint32_t pbar = full0 + 2 * TS * 8, rbar = pbar + 8, sbar = pbar + 16;
  if (XT && (sX0 & 1023u)) __trap();
  unsigned long long* stp = p.stamps ? p.stamps + blockIdx.x * 8 : nullptr;
  if (stp && tid == 0) stp[0] = gtime();
  const int cc = n0 + 2 * lane;
  const bool own_tile = !SM || rank == 0;
  const int ua = WD ? (wt0 / 2) * KBU + ks0 : tile * KBU + ks0;
  float2 wpv = make_float2(0.f, 0.f), alv = wpv, bev = wpv, wnv = wpv, s1v[NT];
  float za[2] = {0.f, 0.f}, zw[2] = {0.f, 0.f}, zs1[2] = {0.f, 0.f};
  int2 e0v = make_int2(0, 0);
  int eb = 0, ee = 0;
  unsigned gen_ld = 0;
  const bf12p::Table& ptab = WD ? p.pt2 : p.pt;
  if (warp != NCW) {



    gen_ld = g_bn::bn_ld_gen(p.gen);

    {
      const int* o = ptab.off + (size_t)(WD ? warp : warp & 3) * (ptab.units + 1);
      eb = __ldg(o + ua); ee = __ldg(o + ua + KBC);
    }
    if (own_tile) {
      wpv = *(const float2*)(p.wpost + cc); alv = *(const float2*)(p.al + cc);
      bev = *(const float2*)(p.be + cc); wnv = *(const float2*)(p.wnext + cc);
      e0v = *(const int2*)(p.e0 + cc);
    }
#pragma unroll
    for (int i = 0; i < NT; ++i) {
      const int t = warp + 8 * i;
      s1v[i] = own_tile && t < T ? *(const float2*)(p.s1 + (size_t)t * N + cc) : make_float2(0.f, 0.f);
    }
    if (SM && warp < T) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int c = lane + 32 * h;
        if (c < ZC) {
          const int col = NFS + blockIdx.x * ZC + c;
          za[h] = p.al[col]; zw[h] = p.wnext[col]; zs1[h] = p.s1[(size_t)warp * N + col];
        }
      }
    }
  }
  for (int i = tid; i < TS * TN * XR / 16; i += NTHR) ((uint4*)sX)[i] = make_uint4(0, 0, 0, 0);
  static_assert(TS <= NCW, "one ring stage per warp");
  if (lane == 0 && warp < TS) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(full0 + warp * 8), "r"((G_XBULK || XT) ? 1 : 1 + 32));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(empty0 + warp * 8), "r"(WD ? 8 : 4));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (SG && tid == NCW * 32) {
    int np_ = 0;
    for (int i = 0; i < NT; ++i) if ((i & 1) != (int)(rank & 1u)) np_ += max(0, min(8, T - 8 * i));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(qbar));
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(qbar), "r"((unsigned)(np_ * 8)) : "memory");
  }
  if (tid == NCW * 32) {
    if (WD) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(rbar));
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(rbar), "r"((unsigned)(T * 256)) : "memory");
    }
    if (CL > 1 && rank == 0) {
      const unsigned bytes = (unsigned)((CL - 1) * T * 16 + (SM ? (CL - 1) * T * 64 * 4 : 0));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(pbar));
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(pbar), "r"(bytes) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  if (CL > 1) asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;");
  if (warp == NCW) {
    const uint8_t* wb0 = p.w + p.tile_off[wt0];
    const unsigned stage_tx = WBS + (XT ? TN * 128 : G_XBULK ? T * 128 : 0);
    auto wcopy = [&](int i, int stg) {
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(full0 + stg * 8), "r"(stage_tx) : "memory");
      asm volatile("{.reg .b64 pol; createpolicy.fractional.L2::evict_first.b64 pol, 1.0; cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], pol;}"
                   :: "r"(sW0 + stg * WBS), "l"(wb0 + (size_t)(ks0 + i) * p.kb_stride), "r"(WBS), "r"(full0 + stg * 8) : "memory");
    };
    auto xcopy = [&](int i, int stg) {
      const int kb = ks0 + i;
      if constexpr (XT) {
        if (lane == 0) g_tma::load_x(sX0 + stg * TN * XR, &p.xmap, kb * BK, 0, full0 + stg * 8);
        return;
      }
      if (G_XBULK) {
        if (lane < T)
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 128, [%2];"
                       :: "r"(sX0 + (stg * TN + lane) * XR), "l"(p.y + (size_t)lane * KU + kb * BK), "r"(full0 + stg * 8) : "memory");
        return;
      }
      for (int c = lane; c < TN * 8; c += 32) {
        const int row = c >> 3, seg = c & 7;
        const bool v = row < T;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(sX0 + (stg * TN + row) * XR + seg * 16),
                        "l"(p.y + (size_t)(v ? row : 0) * KU + kb * BK + seg * 8), "r"(v ? 16 : 0));
      }
      asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(full0 + stg * 8) : "memory");
    };
    constexpr int PREW = WD ? (TS_PREW < TS ? TS_PREW : TS) : TS;
    if (lane == 0)
      for (int i = 0; i < PREW; ++i) wcopy(i, i);
    __syncwarp();
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if (PREW < TS && lane == 0)
      for (int i = PREW; i < TS; ++i) wcopy(i, i);
    __syncwarp();
    for (int i = 0; i < TS; ++i) xcopy(i, i);
    for (int i = TS; i < KBC; ++i) {
      const int stg = i % TS;
      mbar_wait(empty0 + stg * 8, ((i / TS) - 1) & 1);
      if (lane == 0) wcopy(i, stg);
      __syncwarp();
      xcopy(i, stg);
    }
    if (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    return;
  }
  if (CL > 1 && !(WD && TS_LATECW)) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  const unsigned expected = gen_ld + 1;
  float zs[2] = {0.f, 0.f}, zC = 0.f;
  if (SM) {
#pragma unroll
    for (int h = 0; h < 2; ++h) { zs[h] = za[h] * zs1[h]; zC += zs[h] * zs[h]; }
    zC = warp_sum(zC);
  }
  bf12p::Cursor pc;
  {
    unsigned long long* slot = ps->ent[warp];
    const int n = ee - eb;
    pc.n = n; pc.c = 0;
    if (n <= bf12p::MAXW) {
      for (int i = lane; i < n; i += 32) slot[i] = __ldg(ptab.ent + eb + i);
      pc.p = slot;
    } else {
      pc.p = ptab.ent + eb;
    }
    __syncwarp();
    const unsigned long long x = n > 0 ? pc.p[0] : 0ull;
    pc.nu = n > 0 ? (int)(x >> 32) : bf12p::NOUNIT;
    pc.w = (uint32_t)x;
  }
  if (own_tile) { wpv.x *= bf12::row_scale(e0v.x); wpv.y *= bf12::row_scale(e0v.y); }
  if (stp && tid == 0) p.stamps[1024 + blockIdx.x * 16] = gtime();
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (stp && tid == 0) stp[1] = gtime();
  if (p.zr) {
    float4* z = (float4*)p.zr;
    for (int i = blockIdx.x * NCT + tid; i < T * p.zrn / 4; i += gridDim.x * NCT) z[i] = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  const int g = lane >> 2, t4 = lane & 3, grp = warp >> 2;
  float acc[NT][4], cor[NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = cor[j][0] = cor[j][1] = cor[j][2] = cor[j][3] = 0.f;
  const uint32_t kreg = bf12::K_BITS;
  const int fuo = (WD ? grp * WB : 0) + (warp & 3) * bf12::FU_BYTES;
  if constexpr (SM && TS_UB2_SILP && !XT) {
    float a4[KBC / 2][4];
#pragma unroll
    for (int s4 = 0; s4 < KBC / 2; ++s4) {
      const int stg = 2 * s4 + grp;
      a4[s4][0] = a4[s4][1] = a4[s4][2] = a4[s4][3] = 0.f;
      mbar_wait(full0 + stg * 8, 0);
      if (stp && s4 == 0 && tid == 0) stp[6] = gtime();
      uint32_t r[4][4];
      bf12::load_decode_fu(sW + stg * WBS + fuo, lane, kreg, r);
#pragma unroll
      for (int kp = 0; kp < 2; ++kp) {
        uint32_t b0, b1, b2, b3;
        ldsm_x4(sX0 + (stg * TN + (lane & 7)) * XR + (kp * 32 + (lane >> 3) * 8) * 2, b0, b1, b2, b3);
        mma(a4[s4], r[2 * kp][0], r[2 * kp][1], r[2 * kp][2], r[2 * kp][3], b0, b1);
        mma(a4[s4], r[2 * kp + 1][0], r[2 * kp + 1][1], r[2 * kp + 1][2], r[2 * kp + 1][3], b2, b3);
      }
    }
#pragma unroll
    for (int s4 = 0; s4 < KBC / 2; ++s4) {
      const int stg = 2 * s4 + grp;
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[0][e] += a4[s4][e];
      const uint32_t xb = sX0 + stg * TN * XR;
      bf12p::correct<NT>(cor, pc, ua + stg, lane, [&](int tk, int kk) {
        unsigned short v;
        asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(xb + tk * XR + kk * 2));
        return __uint_as_float((uint32_t)v << 16);
      });
      __syncwarp();
    }
  } else {
  for (int i = 0; i < KBC; ++i) {
    const int stg = i % TS;
    if (!WD && ((i % TS) & 1) != grp) continue;
    mbar_wait(full0 + stg * 8, (i / TS) & 1);
    if (stp && i == 0 && tid == 0) stp[6] = gtime();
    uint32_t r[4][4];
    bf12::load_decode_fu(sW + stg * WBS + fuo, lane, kreg, r);
#pragma unroll
    for (int kp = 0; kp < 2; ++kp) {
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        uint32_t b0, b1, b2, b3;
        if constexpr (XT) ldsm_x4(g_tma::xaddr(sX0 + stg * TN * XR, j * 8 + (lane & 7), kp * 4 + (lane >> 3)), b0, b1, b2, b3);
        else ldsm_x4(sX0 + (stg * TN + j * 8 + (lane & 7)) * XR + (kp * 32 + (lane >> 3) * 8) * 2, b0, b1, b2, b3);
        mma(acc[j], r[2 * kp][0], r[2 * kp][1], r[2 * kp][2], r[2 * kp][3], b0, b1);
        mma(acc[j], r[2 * kp + 1][0], r[2 * kp + 1][1], r[2 * kp + 1][2], r[2 * kp + 1][3], b2, b3);
      }
    }
    {
      const uint32_t xb = sX0 + stg * TN * XR;
      bf12p::correct<NT>(cor, pc, ua + i, lane, [&](int tk, int kk) {
        const uint32_t a = XT ? g_tma::xaddr(xb, tk, kk >> 3) + (kk & 7) * 2 : xb + tk * XR + kk * 2;
        unsigned short v;
        asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(a));
        return __uint_as_float((uint32_t)v << 16);
      });
    }
    __syncwarp();
    if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(empty0 + stg * 8) : "memory");
  }
  }
#pragma unroll
  for (int j = 0; j < NT; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e) acc[j][e] += cor[j][e];
  if (stp && tid == 0) stp[7] = gtime();
  if constexpr (WD) {
    const int rl = grp * 64 + (warp & 3) * 16 + g;
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int tl = j * 8 + 2 * t4 + hh;
        sO2[tl * 132 + rl] = acc[j][hh]; sO2[tl * 132 + rl + 8] = acc[j][2 + hh];
      }
    asm volatile("bar.sync 1, %0;" :: "n"(NCT) : "memory");
    if (TS_LATECW) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    const unsigned pr = rank ^ 1u;
    uint32_t rb;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(rbar), "r"(pr));
    for (int e = tid; e < T * 16; e += NCT) {
      const float4 v = *(const float4*)(sO2 + (e >> 4) * 132 + 64 * pr + (e & 15) * 4);
      uint32_t ra;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(smem_u32(recv + (e >> 4) * 64 + (e & 15) * 4)), "r"(pr));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rb) : "memory");
    }

    mbar_wait(rbar, 0);

    for (int e = tid; e < T * 64; e += NCT) {
      const int t = e >> 6, c = e & 63;
      const float mine = sO2[t * 132 + 64 * rank + c], peer = recv[t * 64 + c];
      sO[t * 68 + c] = rank == 0 ? mine + peer : peer + mine;
    }
    asm volatile("bar.sync 1, %0;" :: "n"(NCT) : "memory");
  } else {
    const int rl = (warp & 3) * 16 + g;
    for (int pass = 1; pass >= 0; --pass) {
      if (grp == pass) {
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int tl = j * 8 + 2 * t4 + hh;
            if (pass) { sO[tl * 68 + rl] = acc[j][hh]; sO[tl * 68 + rl + 8] = acc[j][2 + hh]; }
            else { sO[tl * 68 + rl] += acc[j][hh]; sO[tl * 68 + rl + 8] += acc[j][2 + hh]; }
          }
      }
      asm volatile("bar.sync 1, %0;" :: "n"(NCT) : "memory");
    }
  }
  if (stp && tid == 0) stp[2] = gtime();
  if (SM && rank != 0) {
    uint32_t rb;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(pbar), "r"(0));
    for (int e = tid; e < T * 16; e += NCT) {
      const float4 v = *(const float4*)(sO + (e >> 4) * 68 + (e & 15) * 4);
      uint32_t ra;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(smem_u32(tslots + ((rank - 1) * T + (e >> 4)) * 64 + (e & 15) * 4)), "r"(0));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rb) : "memory");
    }
    if (lane == 0 && warp < T) {
      uint32_t ra;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(smem_u32(slots + (rank - 1) * T + warp)), "r"(0));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(ra), "f"(0.f), "f"(0.f), "f"(0.f), "f"(zC), "r"(rb) : "memory");
    }
  }
  if (SM && rank == 0) {
    mbar_wait(pbar, 0);
    for (int e = tid; e < T * 64; e += NCT) {
      const int t = e >> 6, c = e & 63;
      float v = sO[t * 68 + c];
#pragma unroll
      for (int r = 1; r < CL; ++r) v += tslots[((r - 1) * T + t) * 64 + c];
      sO[t * 68 + c] = v;
    }
    asm volatile("bar.sync 1, %0;" :: "n"(NCT) : "memory");
  }
  float2 fv[NT];
  float q[NT][4];
#pragma unroll
  for (int i = 0; i < NT; ++i) {
    const int t = warp + 8 * i;
    const float2 yv = *(const float2*)(sO + t * 68 + 2 * lane);
    fv[i] = own_tile ? make_float2(yv.x * wpv.x, yv.y * wpv.y) : make_float2(0.f, 0.f);
    g_bn::Part pt{0.f, 0.f, 0.f, 0.f};
    g_bn::bn_add(pt, s1v[i].x, fv[i].x, alv.x, bev.x);
    g_bn::bn_add(pt, s1v[i].y, fv[i].y, alv.y, bev.y);
    if constexpr (SM || (NT > 2 && NT != 4)) {
    q[i][0] = warp_sum(pt.D); q[i][1] = warp_sum(pt.A); q[i][2] = warp_sum(pt.B);
    q[i][3] = warp_sum(pt.C) + (SM ? zC : 0.f);
    } else {
      q[i][0] = pt.D; q[i][1] = pt.A; q[i][2] = pt.B; q[i][3] = pt.C;
    }
  }
  const int grpi = blockIdx.x / CL;
  if constexpr (!SM && NT <= 2) {
    constexpr int QM = 4 * NT, QG = 32 / QM;
    float qx[QM];
#pragma unroll
    for (int m = 0; m < QM; ++m) qx[m] = q[m >> 2][m & 3];
    const int qm = lane / QG, qk = qm & 3, qt = warp + 8 * (qm >> 2);
    const float qs = tsum<QM>(qx, lane) + (SM && qk == 3 ? zC : 0.f);
    const bool qpub = (lane % QG) == 0 && qt < T;
    if (CL == 1 || rank == 0) {

      if (CL > 1) mbar_wait(pbar, 0);

      if (qpub) {
        float v = qs;
#pragma unroll
        for (int r = 1; r < CL; ++r) v += reinterpret_cast<const float*>(slots + (r - 1) * T + qt)[qk];
        bn_word(p.part + ((size_t)qt * NG + grpi) * 4 + qk, v, expected);
      }
    } else if (!SM && qpub) {



      uint32_t ra, rb;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(smem_u32(reinterpret_cast<float*>(slots + (rank - 1) * T + qt) + qk)), "r"(0));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(pbar), "r"(0));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" :: "r"(ra), "r"(__float_as_uint(qs)), "r"(rb) : "memory");
    }
  } else if constexpr (!SM && NT == 4) {
    float qs2[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float qx[8];
#pragma unroll
      for (int m = 0; m < 8; ++m) qx[m] = q[2 * h + (m >> 2)][m & 3];
      qs2[h] = tsum<8>(qx, lane);
    }
    const int qm = lane >> 2, qk = qm & 3;
    const bool qp0 = (lane & 3) == 0;
    if (CL == 1 || rank == 0) {

      if (CL > 1) mbar_wait(pbar, 0);

#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int qt = warp + 8 * (2 * h + (qm >> 2));
        if (qp0 && qt < T) {
          float v = qs2[h];
#pragma unroll
          for (int r = 1; r < CL; ++r) v += reinterpret_cast<const float*>(slots + (r - 1) * T + qt)[qk];
          bn_word(p.part + ((size_t)qt * NG + grpi) * 4 + qk, v, expected);
        }
      }
    } else {



#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int qt = warp + 8 * (2 * h + (qm >> 2));
        if (qp0 && qt < T) {
          uint32_t ra, rb;
          asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(smem_u32(reinterpret_cast<float*>(slots + (rank - 1) * T + qt) + qk)), "r"(0));
          asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(pbar), "r"(0));
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" :: "r"(ra), "r"(__float_as_uint(qs2[h])), "r"(rb) : "memory");
        }
      }
    }
  } else
  if (CL == 1 || rank == 0) {
    if (CL > 1 && !SM) mbar_wait(pbar, 0);
    if (lane < 4) {
#pragma unroll
      for (int i = 0; i < NT; ++i) {
        const int t = warp + 8 * i;
        if (t >= T) continue;
        float v = sel4(make_float4(q[i][0], q[i][1], q[i][2], q[i][3]), lane);
#pragma unroll
        for (int r = 1; r < CL; ++r) v += sel4(slots[(r - 1) * T + t], lane);
        bn_word(p.part + ((size_t)t * NG + grpi) * 4 + lane, v, expected);
      }
    }
  } else if (!SM && lane == 0) {
#pragma unroll
    for (int i = 0; i < NT; ++i) {
      const int t = warp + 8 * i;
      if (t >= T) continue;
      uint32_t ra, rb;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(smem_u32(slots + (rank - 1) * T + t)), "r"(0));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(pbar), "r"(0));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(ra), "f"(q[i][0]), "f"(q[i][1]), "f"(q[i][2]), "f"(q[i][3]), "r"(rb) : "memory");
    }
  }
  if (stp && tid == 0) stp[3] = gtime();
  asm volatile("bar.sync 1, %0;" :: "n"(NCT) : "memory");
  float tot[NT][4];
  {
    unsigned long long wd[NT][GPL][4];
    unsigned pend = 0xFFFFFFFFu;
    while (true) {
      bool ok = true;
#pragma unroll
      for (int i = 0; i < NT; ++i) {
        const int t = warp + 8 * i;
        if (t >= T || (SG && (i & 1) != (int)(rank & 1u))) continue;
#pragma unroll
        for (int j = 0; j < GPL; ++j) {
          const int gi = lane + 32 * j;
          if (gi >= NG) continue;
          if (TS_PEND && !(pend >> (i * GPL + j) & 1u)) continue;
          const unsigned long long* src = p.part + ((size_t)t * NG + gi) * 4;
          bn_ld2(src, wd[i][j][0], wd[i][j][1]);
          bn_ld2(src + 2, wd[i][j][2], wd[i][j][3]);
          bool okj = true;
#pragma unroll
          for (int k = 0; k < 4; ++k) okj &= bn_tag_ok(wd[i][j][k], expected);
          if (okj) pend &= ~(1u << (i * GPL + j));
          ok &= okj;
        }
      }



      if (__all_sync(0xffffffffu, ok)) break;
      __nanosleep(TS_UB2_POLL_NS);
    }
    if constexpr (!SM && NT == 4) {
      if constexpr (SG) {
        float x[8];
#pragma unroll
        for (int ii = 0; ii < 2; ++ii)
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            float v = 0.f;
#pragma unroll
            for (int di = 0; di < 2; ++di)
#pragma unroll
              for (int j = 0; j < GPL; ++j)
                if (lane + 32 * j < NG && warp + 8 * (2 * ii + di) < T && di == (int)(rank & 1u)) v += bn_payload(wd[2 * ii + di][j][k]);
            x[ii * 4 + k] = v;
          }
        const float ts = tsum<8>(x, lane);
#pragma unroll
        for (int m = 0; m < 8; ++m) { const float u = __shfl_sync(0xffffffffu, ts, m * 4); tot[2 * (m >> 2)][m & 3] = u; tot[2 * (m >> 2) + 1][m & 3] = u; }
      } else {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          float x[8];
#pragma unroll
          for (int m = 0; m < 8; ++m) {
            float v = 0.f;
#pragma unroll
            for (int j = 0; j < GPL; ++j)
              if (lane + 32 * j < NG && warp + 8 * (2 * h + (m >> 2)) < T) v += bn_payload(wd[2 * h + (m >> 2)][j][m & 3]);
            x[m] = v;
          }
          const float ts = tsum<8>(x, lane);
#pragma unroll
          for (int m = 0; m < 8; ++m) tot[2 * h + (m >> 2)][m & 3] = __shfl_sync(0xffffffffu, ts, m * 4);
        }
      }
    } else if constexpr (SM || NT > 2) {
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float v = 0.f;
#pragma unroll
        for (int j = 0; j < GPL; ++j)
          if (lane + 32 * j < NG && warp + 8 * i < T) v += bn_payload(wd[i][j][k]);
        tot[i][k] = warp_sum(v);
      }
    } else {
      float x[4 * NT];
#pragma unroll
      for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          float v = 0.f;
#pragma unroll
          for (int j = 0; j < GPL; ++j)
            if (lane + 32 * j < NG && warp + 8 * i < T && !(SG && (i & 1) != (int)(rank & 1u))) v += bn_payload(wd[i][j][k]);
          x[i * 4 + k] = v;
        }
      const float ts = tsum<4 * NT>(x, lane);
#pragma unroll
      for (int m = 0; m < 4 * NT; ++m) tot[m >> 2][m & 3] = __shfl_sync(0xffffffffu, ts, m * (32 / (4 * NT)));
    }
  }
  if (stp && tid == 0) stp[4] = gtime();
  if (blockIdx.x == 0 && tid == 0) g_bn::bn_st_gen(p.gen, expected);
  if constexpr (SG) {
    const unsigned pr_ = rank ^ 1u;
#pragma unroll
    for (int i = 0; i < NT; ++i) {
      const int t = warp + 8 * i;
      if (t >= T || (i & 1) != (int)(rank & 1u)) continue;
      float rf, r;
      g_bn::bn_finish(g_bn::Part{tot[i][0], tot[i][1], tot[i][2], tot[i][3]}, rf, r);
      if (lane == 0) {



        qst[t] = make_float2(rf, r);
        uint32_t da, db;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(da) : "r"(smem_u32(qst + t)), "r"(pr_));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(db) : "r"(qbar), "r"(pr_));
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
                     :: "r"(da), "f"(rf), "f"(r), "r"(db) : "memory");
      }
    }

    mbar_wait(qbar, 0);

    asm volatile("bar.sync 1, %0;" :: "n"(NCT) : "memory");
  }
#pragma unroll
  for (int i = 0; i < NT; ++i) {
    const int t = warp + 8 * i;
    if (t >= T) continue;
    float rf, r;
    if constexpr (SG) { const float2 q2 = qst[t]; rf = q2.x; r = q2.y; }
    else g_bn::bn_finish(g_bn::Part{tot[i][0], tot[i][1], tot[i][2], tot[i][3]}, rf, r);
    if (own_tile) {
      const float2 v = make_float2(g_bn::bn_stream(s1v[i].x, fv[i].x, alv.x, bev.x, rf), g_bn::bn_stream(s1v[i].y, fv[i].y, alv.y, bev.y, rf));
      *(float2*)(p.s2 + (size_t)t * N + cc) = v;
      *(__nv_bfloat162*)(p.hid + (size_t)t * N + cc) =
          __floats2bfloat162_rn(g_bn::bn_out(v.x, r, wnv.x), g_bn::bn_out(v.y, r, wnv.y));
    }
    if (SM) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int c = lane + 32 * h;
        if (c < ZC) {
          const size_t o = (size_t)t * N + NFS + blockIdx.x * ZC + c;
          p.s2[o] = zs[h];
          p.hid[o] = __float2bfloat16_rn(g_bn::bn_out(zs[h], r, zw[h]));
        }
      }
    }
  }
  if (stp && tid == 0) stp[5] = gtime();
}
template <int NT, int CL, int TS, bool SM, bool WD = false, bool SPL = false, bool CMB = false>
inline cudaError_t launch_t(const Params& p, cudaStream_t stream) {
  constexpr size_t smem = smem_bytes<NT, CL, TS, SM, WD, SPL>();
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(u_b2_kernel<NT, CL, TS, SM, WD, SPL, CMB>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    cudaFuncSetAttribute(u_b2_kernel<NT, CL, TS, SM, WD, SPL, CMB>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(NTILE);
  cfg.blockDim = dim3(NTHR);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = CL; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 2;
  static int resident = -1;
  if (resident < 0) cudaOccupancyMaxActiveClusters(&resident, u_b2_kernel<NT, CL, TS, SM, WD, SPL, CMB>, &cfg);
  if (resident < NTILE / CL) return cudaErrorCooperativeLaunchTooLarge;
  return cudaLaunchKernelEx(&cfg, u_b2_kernel<NT, CL, TS, SM, WD, SPL, CMB>, p);
}
inline int md_sel[2] = {2, 2};
inline bool covers(int T) { return T >= 1 && T <= MAXT; }
inline cudaError_t launch(const Params& p0, cudaStream_t st) {
  if (!covers(p0.T)) return cudaErrorInvalidValue;
  Params p = p0;
  if ((G_XTMA == 1 || p.T > 8) && !g_tma::make_x_map(&p.xmap, p.y, p.T, KU, p.T <= 8 ? 8 : p.T <= 16 ? 16 : 32)) return cudaErrorInvalidValue;
  if (p.T <= 8) {
    return launch_t<1, SL, KBU / SL, true>(p, st);
  }
  return p.T <= 16 ? launch_t<2, 2, 8, false, true>(p, st) : launch_t<4, 2, 8, false, true>(p, st);
}
}

namespace moe_r3 {
__device__ __forceinline__ unsigned long long fe_ldw(const unsigned long long* p) {
  unsigned long long v;
  asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void fe_stw(unsigned long long* p, unsigned tag, float v) {
  const unsigned long long w = ((unsigned long long)tag << 32) | __float_as_uint(v);
  asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" :: "l"(p), "l"(w) : "memory");
}

__device__ __forceinline__ float fe_wait(const unsigned long long* p, unsigned tag) {
  unsigned long long w = fe_ldw(p);

  while ((unsigned)(w >> 32) != tag) { __nanosleep(32); w = fe_ldw(p); }

  return __uint_as_float((unsigned)w);
}

__device__ __forceinline__ float fe_gather7(const unsigned long long* p, unsigned tag, float own) {
  unsigned long long w[8];
#pragma unroll
  for (int r = 0; r < 8; ++r) w[r] = r == FE_OWN ? 0ull : fe_ldw(p + (size_t)r * FE_REC);

  for (;;) {
    bool ok = true;
#pragma unroll
    for (int r = 0; r < 8; ++r)
      if (r != FE_OWN && (unsigned)(w[r] >> 32) != tag) { ok = false; w[r] = fe_ldw(p + (size_t)r * FE_REC); }
    if (ok) break;
    __nanosleep(32);
  }

  float t = 0.f;
#pragma unroll
  for (int r = 0; r < 8; ++r) t += r == FE_OWN ? own : __uint_as_float((unsigned)w[r]);
  return t;
}

__device__ __forceinline__ void fe_gather7x2(const unsigned long long* p, bool hp, float pown, float& pt,
                                             const unsigned long long* q, bool hq, float qown, float& qt, unsigned tag) {
  unsigned long long w[8], v[8];
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    w[r] = (r != FE_OWN && hp) ? fe_ldw(p + (size_t)r * FE_REC) : ((unsigned long long)tag << 32);
    v[r] = (r != FE_OWN && hq) ? fe_ldw(q + (size_t)r * FE_REC) : ((unsigned long long)tag << 32);
  }

  for (;;) {
    bool ok = true;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      if ((unsigned)(w[r] >> 32) != tag) { ok = false; w[r] = fe_ldw(p + (size_t)r * FE_REC); }
      if ((unsigned)(v[r] >> 32) != tag) { ok = false; v[r] = fe_ldw(q + (size_t)r * FE_REC); }
    }
    if (ok) break;
    __nanosleep(32);
  }

  float a = 0.f, c = 0.f;
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    a += r == FE_OWN ? pown : __uint_as_float((unsigned)w[r]);
    c += r == FE_OWN ? qown : __uint_as_float((unsigned)v[r]);
  }
  pt = hp ? a : 0.f;
  qt = hq ? c : 0.f;
}
__device__ __forceinline__ void fe_bar() { asm volatile("bar.sync 1, 512;" ::: "memory"); }
__device__ __forceinline__ void fe_delay(int cond) {



}



#define FE_ST(k) do {} while (0)

template <int V, class SM>
__device__ FE_INL void fe_end(const Args& a, SM& sm, uint8_t* dsm, uint32_t ring, uint32_t ureg, uint32_t ubar,
                                       uint32_t genbar, int b, int tid) {



  using g_ob1c::ldsm_x4;
  using g_ob1c::mma;
  using g_ob1c::warp_sum;
  const FeArgs& f = a.fe;
  const int warp = tid >> 5, lane = tid & 31, T = a.T;
  const int tile = b >> 3, rank = b & 7, n0 = tile * 64;
  constexpr bool lin = V == 1;
  const int ncol = lin ? 8 : T;
  const int q4 = warp & 3, kq = warp >> 2;
  const uint32_t sX = ring;
  unsigned long long* cslot = reinterpret_cast<unsigned long long*>(dsm + FE_SC_OFF) + warp * bf12p::MAXW;
  float* sR = reinterpret_cast<float*>(dsm + FE_SR_OFF);
  float* sO = reinterpret_cast<float*>(dsm + FE_SO_OFF);
  float* sV = reinterpret_cast<float*>(dsm + FE_SV_OFF);
  FE_ST(0);

  mb_wait(genbar, 0);
  const unsigned gen = sm.gen;
  const bf12p::Table ut{f.uoff, f.uent, f.uunits};
  const int ua = tile * 64 + 8 * rank + 2 * kq;
  bf12p::Cursor pc = bf12p::open(ut, q4, ua, 2, cslot, lane);
  const int cr = n0 + 8 * rank + (lane & 7);
  float wp1 = 0.f, al1 = 0.f, be1 = 0.f, wn1 = 0.f, s11 = 0.f;
  float zs[2] = {0.f, 0.f}, zw[2] = {0.f, 0.f}, zC = 0.f;
  if (warp < T) {
    if (lane < 8) {
      wp1 = f.wpost[cr] * bf12::row_scale(f.ue0[cr]);
      al1 = f.al[cr]; be1 = f.be[cr]; wn1 = f.wnext[cr];
      s11 = f.s1[(size_t)warp * 8192 + cr];
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int c = lane + 32 * h;
      if (c < 56) {
        const int col = 1024 + b * 56 + c;
        zs[h] = f.al[col] * f.s1[(size_t)warp * 8192 + col];
        zw[h] = f.wnext[col];
        zC += zs[h] * zs[h];
      }
    }
    zC = warp_sum(zC);
  }
  for (int i = tid; i < 8 * 8 * FE_XR / 16; i += 512) ((uint4*)dsm)[i] = make_uint4(0, 0, 0, 0);
  uint2 pwr[2] = {make_uint2(0u, 0u), make_uint2(0u, 0u)};
  if constexpr (lin) {
#pragma unroll
    for (int r2 = 0; r2 < 2; ++r2) pwr[r2] = *(const uint2*)(a.post_w + 512 * rank + 4 * ((tid + 512 * r2) & 127));
  }

  mb_wait(ubar, 0);
  FE_ST(1);
  if (tid == 0) {
    const unsigned target = NCTA * gen;
    unsigned v;
    do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(&a.ctl->done) : "memory"); } while ((int)(v - target) < 0);
  }
  fe_bar();
  FE_ST(2);
  const float* const y_c = a.y + (size_t)(gen & 1) * MAXP * H;

  if constexpr (lin) {

#pragma unroll
    for (int r2 = 0; r2 < 2; ++r2) {
      const int i = tid + 512 * r2, j = i >> 7, c4 = i & 127, k = 512 * rank + 4 * c4;
      const int p = sm.slot_pair[j];
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (p >= 0) v = __ldcg((const float4*)(y_c + (size_t)p * H + k));
      const uint2 pr = pwr[r2];
      const float2 p01 = __bfloat1622float2(*(const __nv_bfloat162*)&pr.x), p23 = __bfloat1622float2(*(const __nv_bfloat162*)&pr.y);
      const float z0 = v.x * (1.f + p01.x), z1 = v.y * (1.f + p01.y), z2 = v.z * (1.f + p23.x), z3 = v.w * (1.f + p23.y);
      const float ss = warp_sum(z0 * z0 + z1 * z1 + z2 * z2 + z3 * z3);
      if (lane == 0) sV[16 + 2 * warp + r2] = ss;
      __nv_bfloat162 h01 = __floats2bfloat162_rn(z0, z1), h23 = __floats2bfloat162_rn(z2, z3);
      uint2 hv; hv.x = *(const uint32_t*)&h01; hv.y = *(const uint32_t*)&h23;
      *(uint2*)(dsm + ((c4 >> 4) * 8 + j) * FE_XR + (c4 & 15) * 8) = hv;
    }
    fe_bar();
    if (tid < 8) {
      const int r2 = tid >> 2, w0 = 4 * (tid & 3);
      sV[tid] = ((sV[16 + 2 * w0 + r2] + sV[16 + 2 * (w0 + 1) + r2]) + sV[16 + 2 * (w0 + 2) + r2]) + sV[16 + 2 * (w0 + 3) + r2];
    }
  } else {
    if (b < T) {

      const int t0 = b, c8 = 8 * tid;
      float pw[8];
      {
        const uint4 r = *(const uint4*)(a.post_w + c8);
        const __nv_bfloat162* h2 = (const __nv_bfloat162*)&r;
#pragma unroll
        for (int q2 = 0; q2 < 4; q2++) { const float2 f2 = __bfloat1622float2(h2[q2]); pw[2 * q2] = 1.f + f2.x; pw[2 * q2 + 1] = 1.f + f2.y; }
      }
      float4 ya[TOPK], yb[TOPK];
#pragma unroll
      for (int j = 0; j < TOPK; j++) {
        const int p = sm.slot_pair[t0 * TOPK + j];
        if (p >= 0) { const float4* yp = (const float4*)(y_c + (size_t)p * H + c8); ya[j] = __ldcg(yp); yb[j] = __ldcg(yp + 1); }
        else { ya[j] = make_float4(0.f, 0.f, 0.f, 0.f); yb[j] = ya[j]; }
      }
      {
        float x[TOPK];
#pragma unroll
        for (int j = 0; j < TOPK; j++) {
          const float vv[8] = {ya[j].x, ya[j].y, ya[j].z, ya[j].w, yb[j].x, yb[j].y, yb[j].z, yb[j].w};
          float ss = 0.f;
#pragma unroll
          for (int q2 = 0; q2 < 8; q2++) { const float z = vv[q2] * pw[q2]; ss += z * z; }
          x[j] = ss;
        }
        const bool b4 = lane & 16, b3 = lane & 8, b2 = lane & 4;
#pragma unroll
        for (int j = 0; j < 4; j++) x[j] = (b4 ? x[j + 4] : x[j]) + __shfl_xor_sync(0xffffffffu, b4 ? x[j] : x[j + 4], 16);
#pragma unroll
        for (int j = 0; j < 2; j++) x[j] = (b3 ? x[j + 2] : x[j]) + __shfl_xor_sync(0xffffffffu, b3 ? x[j] : x[j + 2], 8);
        x[0] = (b2 ? x[1] : x[0]) + __shfl_xor_sync(0xffffffffu, b2 ? x[0] : x[1], 4);
        x[0] += __shfl_xor_sync(0xffffffffu, x[0], 2);
        x[0] += __shfl_xor_sync(0xffffffffu, x[0], 1);
        if ((lane & 3) == 0) sm.rs[warp][(lane >> 2) & 7] = x[0];
      }
      fe_bar();
      if (tid < TOPK) {
        float s = 0.f;
        for (int w = 0; w < NCW; w++) s += sm.rs[w][tid];
        sm.rq[tid] = rsqrtf(s / (float)H + 1e-8f);
      }
      fe_bar();
      float o8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int j = 0; j < TOPK; j++) {
        const int p = sm.slot_pair[t0 * TOPK + j];
        if (p >= 0) {
          const float cf = sm.pair_w[p] * sm.rq[j];
          const float vv[8] = {ya[j].x, ya[j].y, ya[j].z, ya[j].w, yb[j].x, yb[j].y, yb[j].z, yb[j].w};
#pragma unroll
          for (int q2 = 0; q2 < 8; q2++) o8[q2] += cf * vv[q2] * pw[q2];
        }
      }
      uint4 ob;
      __nv_bfloat162* o2 = (__nv_bfloat162*)&ob;
#pragma unroll
      for (int q2 = 0; q2 < 4; q2++) o2[q2] = __floats2bfloat162_rn(o8[2 * q2], o8[2 * q2 + 1]);
      fe_delay(FE_MUTANT == 3 || FE_MUTANT == 0 ? (b == 1 && tid == 0) : 0);
      *(uint4*)(a.out + (size_t)t0 * H + c8) = ob;
      fe_bar();
      FE_ST(8);
      if (tid == 0) {
        __threadfence();
        asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(f.fl + t0), "l"((unsigned long long)gen) : "memory");
      }
      FE_ST(9);
    }
    if (warp == 0) {

      for (;;) {
        unsigned long long v = 0;
        if (lane < T) asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(f.fl + lane) : "memory");
        if (__all_sync(0xffffffffu, lane >= T || (unsigned)v == gen)) break;
      }

    }
    FE_ST(10);
    fe_bar();
    for (int i = tid; i < T * 64; i += 512) {
      const int t = i >> 6, c = i & 63;
      const uint4 v = __ldcg((const uint4*)(a.out + (size_t)t * H + 512 * rank + 8 * c));
      *(uint4*)(dsm + ((c >> 3) * 8 + t) * FE_XR + (c & 7) * 16) = v;
    }
  }
  fe_bar();
  FE_ST(3);

  float a0[4] = {0.f, 0.f, 0.f, 0.f}, a1[4] = {0.f, 0.f, 0.f, 0.f}, cor[1][4] = {{0.f, 0.f, 0.f, 0.f}};
  {
    const uint32_t kreg = bf12::K_BITS;
    uint32_t r[4][4];
    bf12::load_decode_fu(dsm + (ureg - ring) + (2 * kq) * 6144 + q4 * 1536, lane, kreg, r);
#pragma unroll
    for (int kp = 0; kp < 2; ++kp) {
      uint32_t b0, b1, b2, b3;
      ldsm_x4(sX + ((2 * kq) * 8 + (lane & 7)) * FE_XR + (kp * 32 + (lane >> 3) * 8) * 2, b0, b1, b2, b3);
      mma(a0, r[2 * kp][0], r[2 * kp][1], r[2 * kp][2], r[2 * kp][3], b0, b1);
      mma(a0, r[2 * kp + 1][0], r[2 * kp + 1][1], r[2 * kp + 1][2], r[2 * kp + 1][3], b2, b3);
    }
    bf12::load_decode_fu(dsm + (ureg - ring) + (2 * kq + 1) * 6144 + q4 * 1536, lane, kreg, r);
#pragma unroll
    for (int kp = 0; kp < 2; ++kp) {
      uint32_t b0, b1, b2, b3;
      ldsm_x4(sX + ((2 * kq + 1) * 8 + (lane & 7)) * FE_XR + (kp * 32 + (lane >> 3) * 8) * 2, b0, b1, b2, b3);
      mma(a1, r[2 * kp][0], r[2 * kp][1], r[2 * kp][2], r[2 * kp][3], b0, b1);
      mma(a1, r[2 * kp + 1][0], r[2 * kp + 1][1], r[2 * kp + 1][2], r[2 * kp + 1][3], b2, b3);
    }
#pragma unroll
    for (int s2 = 0; s2 < 2; ++s2) {
      const uint32_t xb = sX + (2 * kq + s2) * 8 * FE_XR;
      bf12p::correct<1>(cor, pc, ua + s2, lane, [&](int tk, int kk) {
        unsigned short v;
        asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(xb + tk * FE_XR + kk * 2));
        return __uint_as_float((uint32_t)v << 16);
      });
    }
  }
  FE_ST(11);
  {
    float* my = sR + (warp * 32 + lane) * 4;
#pragma unroll
    for (int e = 0; e < 4; ++e) my[e] = (a0[e] + a1[e]) + cor[0][e];
  }
  fe_bar();

  const int row = tid >> 3, col = tid & 7, qq = row >> 4, rr = row & 15;
  const int lnr = (rr & 7) * 4 + (col >> 1), er = (rr >> 3) * 2 + (col & 1);
  float z = ((sR[((qq + 0) * 32 + lnr) * 4 + er] + sR[((qq + 4) * 32 + lnr) * 4 + er]) + sR[((qq + 8) * 32 + lnr) * 4 + er]) +
            sR[((qq + 12) * 32 + lnr) * 4 + er];
  FE_ST(4);
  unsigned long long* const rec0 = f.pw + (size_t)(tile * 8) * FE_REC;
  float* const sP = reinterpret_cast<float*>(dsm + FE_SP_OFF);
  float* const sF = reinterpret_cast<float*>(dsm + FE_SF_OFF);
  fe_delay(FE_MUTANT == 1 || FE_MUTANT == 0 ? (rank == 3 && tid == 0) : 0);
  if (col < ncol) fe_stw(rec0 + (size_t)rank * FE_REC + row * 8 + col, gen, z);
  if (lin && tid < 8) fe_stw(rec0 + (size_t)rank * FE_REC + 512 + tid, gen, sV[tid]);
  if ((row >> 3) == rank && col < ncol) sP[(rank * 8 + (row & 7)) * 8 + col] = z;
  if (lin && tid < 8) sP[512 + rank * 8 + tid] = sV[tid];
  FE_ST(13);

  {
    const unsigned long long* src = nullptr;
    int dst = 0;
    if (tid < 448) {
      const int p = tid >> 6, pr = p < rank ? p : p + 1, r8 = (tid >> 3) & 7, c8 = tid & 7;
      if (c8 < ncol) { src = rec0 + (size_t)pr * FE_REC + (8 * rank + r8) * 8 + c8; dst = (pr * 8 + r8) * 8 + c8; }
    } else if (lin && tid < 504) {
      const int q = tid - 448, p = q >> 3, pr = p < rank ? p : p + 1, j = q & 7;
      src = rec0 + (size_t)pr * FE_REC + 512 + j; dst = 512 + pr * 8 + j;
    }
    if (src) {
      unsigned long long w = fe_ldw(src);

      while ((unsigned)(w >> 32) != gen) { __nanosleep(32); w = fe_ldw(src); }

      sP[dst] = __uint_as_float((unsigned)w);
    }
  }
  fe_bar();
  FE_ST(5);
  if (tid < 64) {
    const int r8 = tid >> 3, c8 = tid & 7;
    float v = 0.f;
#pragma unroll
    for (int r2 = 0; r2 < 8; ++r2) v += sP[(r2 * 8 + r8) * 8 + c8];
    if constexpr (lin) {
      float ssj = 0.f;
#pragma unroll
      for (int r2 = 0; r2 < 8; ++r2) ssj += sP[512 + r2 * 8 + c8];
      const int p = sm.slot_pair[c8];
      const float cj = p >= 0 ? sm.pair_w[p] * rsqrtf(ssj * (1.f / (float)H) + 1e-8f) : 0.f;
      float fz = cj * v;
      fz += __shfl_xor_sync(0xffffffffu, fz, 1);
      fz += __shfl_xor_sync(0xffffffffu, fz, 2);
      fz += __shfl_xor_sync(0xffffffffu, fz, 4);
      if (c8 == 0) sF[r8] = fz;
    } else if (c8 < T) {
      sF[c8 * 8 + r8] = v;
    }
  }
  fe_bar();

  float xs = 0.f;
  if (warp < T) {
    g_bn::Part pt{0.f, 0.f, 0.f, 0.f};
    if (lane < 8) { xs = sF[warp * 8 + lane] * wp1; g_bn::bn_add(pt, s11, xs, al1, be1); }
    const float q0 = warp_sum(pt.D), q1 = warp_sum(pt.A), q2 = warp_sum(pt.B), q3 = warp_sum(pt.C) + zC;
    fe_delay(FE_MUTANT == 2 || FE_MUTANT == 0 ? (b == 37 && lane == 0) : 0);
    if (lane < 4) fe_stw(f.xw + ((size_t)warp * FE_NCTA + b) * 4 + lane, gen, lane == 0 ? q0 : lane == 1 ? q1 : lane == 2 ? q2 : q3);
  }
  FE_ST(6);
  if (warp < T) {
    unsigned long long wv[4][4];
    const unsigned long long* src = f.xw + (size_t)warp * FE_NCTA * 4;
#pragma unroll
    for (int g4 = 0; g4 < 4; ++g4) {
      g_bn::bn_ld2(src + (lane + 32 * g4) * 4, wv[g4][0], wv[g4][1]);
      g_bn::bn_ld2(src + (lane + 32 * g4) * 4 + 2, wv[g4][2], wv[g4][3]);
    }
    for (;;) {
      bool ok = true;
#pragma unroll
      for (int g4 = 0; g4 < 4; ++g4) {
        const bool okg = (unsigned)(wv[g4][0] >> 32) == gen && (unsigned)(wv[g4][1] >> 32) == gen &&
                         (unsigned)(wv[g4][2] >> 32) == gen && (unsigned)(wv[g4][3] >> 32) == gen;
        if (!okg) {
          ok = false;
          g_bn::bn_ld2(src + (lane + 32 * g4) * 4, wv[g4][0], wv[g4][1]);
          g_bn::bn_ld2(src + (lane + 32 * g4) * 4 + 2, wv[g4][2], wv[g4][3]);
        }
      }



      if (__all_sync(0xffffffffu, ok)) break;
      __nanosleep(32);
    }
    float tq[4];
#pragma unroll
    for (int k = 0; k < 4; ++k)
      tq[k] = warp_sum(((__uint_as_float((unsigned)wv[0][k]) + __uint_as_float((unsigned)wv[1][k])) + __uint_as_float((unsigned)wv[2][k])) +
                       __uint_as_float((unsigned)wv[3][k]));
    float rf, r;
    g_bn::bn_finish(g_bn::Part{tq[0], tq[1], tq[2], tq[3]}, rf, r);
    if (lane < 8) {
      const float v = g_bn::bn_stream(s11, xs, al1, be1, rf);
      f.s2[(size_t)warp * 8192 + cr] = v;
      f.hid[(size_t)warp * 8192 + cr] = __float2bfloat16_rn(g_bn::bn_out(v, r, wn1));
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int c = lane + 32 * h;
      if (c < 56) {
        const size_t o = (size_t)warp * 8192 + 1024 + b * 56 + c;
        f.s2[o] = zs[h];
        f.hid[o] = __float2bfloat16_rn(g_bn::bn_out(zs[h], r, zw[h]));
      }
    }
  }
  FE_ST(7);
}
}
namespace moe_r3 {




constexpr int F3_SX = 0, F3_SC = 36864, F3_SR = 45056, F3_SV = 53504, F3_SQ = 54272, F3_SF = 55296, F3_SW = 55552;
template <int V, class SM>
__device__ FE_INL void fe_end3(const Args& a, SM& sm, uint8_t* dsm, uint32_t ring, uint32_t ureg, uint32_t ubar,
                               uint32_t genbar, int b, int tid) {
  using g_ob1c::ldsm_x4;
  using g_ob1c::mma;
  using g_ob1c::warp_sum; using g_ob1c::tsum;
  const FeArgs& f = a.fe;
  const int warp = tid >> 5, lane = tid & 31;
  unsigned rank;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  const int c16 = b >> 1, t64 = c16 >> 2, q = c16 & 3, n16 = c16 * 16;
  const uint32_t sX = ring + F3_SX, dbar2 = ubar + 8;
  unsigned long long* cslot = reinterpret_cast<unsigned long long*>(dsm + F3_SC) + warp * bf12p::MAXW;
  float* sR = reinterpret_cast<float*>(dsm + F3_SR);
  float* sV = reinterpret_cast<float*>(dsm + F3_SV);
  float* sQ = reinterpret_cast<float*>(dsm + F3_SQ);
  float* sF = reinterpret_cast<float*>(dsm + F3_SF);
  float* sW = reinterpret_cast<float*>(dsm + F3_SW);
  FE_ST(0);
  mb_wait(genbar, 0);
  const unsigned gen = sm.gen;
  const bf12p::Table ut{f.uoff, f.uent, f.uunits};
  const int ua = t64 * 64 + 32 * (int)rank + 2 * warp;
  bf12p::Cursor pc = bf12p::open(ut, q, ua, 2, cslot, lane);
  float wp1 = 0.f, al1 = 0.f, be1 = 0.f, wn1 = 0.f, s11 = 0.f;
  float zs[2] = {0.f, 0.f}, zw[2] = {0.f, 0.f}, zC = 0.f;
  const int cr = n16 + (lane & 15);
  if (warp == 0) {
    if (rank == 0 && lane < 16) {
      wp1 = f.wpost[cr] * bf12::row_scale(f.ue0[cr]);
      al1 = f.al[cr]; be1 = f.be[cr]; wn1 = f.wnext[cr]; s11 = f.s1[cr];
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int c = lane + 32 * h;
      if (c < 56) {
        const int col = 1024 + b * 56 + c;
        zs[h] = f.al[col] * f.s1[col];
        zw[h] = f.wnext[col];
        zC += zs[h] * zs[h];
      }
    }
    zC = warp_sum(zC);
    if (lane == 0) sV[8] = zC;
  }
  const uint2 pwr = *(const uint2*)(a.post_w + 2048 * rank + 4 * tid);
  mb_wait(ubar, 0);
  FE_ST(1);

  if (tid == 0) {
    const unsigned target = NCTA * gen;
    unsigned v;
    do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(&a.ctl->done) : "memory"); } while ((int)(v - target) < 0);
  }

  fe_bar();
  FE_ST(2);
  const float* const y_c = a.y + (size_t)(gen & 1) * MAXP * H;

  float4 yv[8]; float sx[8];
#pragma unroll
  for (int r2 = 0; r2 < 8; ++r2) {
    const int p = sm.slot_pair[r2];
    yv[r2] = p >= 0 ? __ldcg((const float4*)(y_c + (size_t)p * H + 2048 * rank + 4 * tid)) : make_float4(0.f, 0.f, 0.f, 0.f);
  }
#pragma unroll
  for (int r2 = 0; r2 < 8; ++r2) {
    const float4 v = yv[r2];
    const float2 p01 = __bfloat1622float2(*(const __nv_bfloat162*)&pwr.x), p23 = __bfloat1622float2(*(const __nv_bfloat162*)&pwr.y);
    const float z0 = v.x * (1.f + p01.x), z1 = v.y * (1.f + p01.y), z2 = v.z * (1.f + p23.x), z3 = v.w * (1.f + p23.y);
    sx[r2] = z0 * z0 + z1 * z1 + z2 * z2 + z3 * z3;

    __nv_bfloat162 h01 = __floats2bfloat162_rn(z0, z1), h23 = __floats2bfloat162_rn(z2, z3);
    uint2 hv; hv.x = *(const uint32_t*)&h01; hv.y = *(const uint32_t*)&h23;
    *(uint2*)(dsm + F3_SX + ((tid >> 4) * 8 + r2) * FE_XR + (tid & 15) * 8) = hv;
  }
  { const float ssq = tsum<8>(sx, lane); if ((lane & 3) == 0) sW[warp * 8 + (lane >> 2)] = ssq; } fe_bar();
  if (tid < 8) {
    float t = 0.f;
#pragma unroll
    for (int w = 0; w < 16; ++w) t += sW[w * 8 + tid];
    sV[tid] = t;
  }
  FE_ST(3);

  float a0[4] = {0.f, 0.f, 0.f, 0.f}, a1[4] = {0.f, 0.f, 0.f, 0.f}, cor[1][4] = {{0.f, 0.f, 0.f, 0.f}};
  {
    const uint32_t kreg = bf12::K_BITS;
    uint32_t r[4][4];
#pragma unroll
    for (int s2 = 0; s2 < 2; ++s2) {
      const int kb = 2 * warp + s2;
      bf12::load_decode_fu(dsm + (ureg - ring) + kb * 1536, lane, kreg, r);
#pragma unroll
      for (int kp = 0; kp < 2; ++kp) {
        uint32_t b0, b1, b2, b3;
        ldsm_x4(sX + (kb * 8 + (lane & 7)) * FE_XR + (kp * 32 + (lane >> 3) * 8) * 2, b0, b1, b2, b3);
        if (s2 == 0) {
          mma(a0, r[2 * kp][0], r[2 * kp][1], r[2 * kp][2], r[2 * kp][3], b0, b1);
          mma(a0, r[2 * kp + 1][0], r[2 * kp + 1][1], r[2 * kp + 1][2], r[2 * kp + 1][3], b2, b3);
        } else {
          mma(a1, r[2 * kp][0], r[2 * kp][1], r[2 * kp][2], r[2 * kp][3], b0, b1);
          mma(a1, r[2 * kp + 1][0], r[2 * kp + 1][1], r[2 * kp + 1][2], r[2 * kp + 1][3], b2, b3);
        }
      }
    }
#pragma unroll
    for (int s2 = 0; s2 < 2; ++s2) {
      const uint32_t xb = sX + (2 * warp + s2) * 8 * FE_XR;
      bf12p::correct<1>(cor, pc, ua + s2, lane, [&](int tk, int kk) {
        unsigned short v;
        asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(xb + tk * FE_XR + kk * 2));
        return __uint_as_float((uint32_t)v << 16);
      });
    }
  }
  {
    float* my = sR + (warp * 32 + lane) * 4;
#pragma unroll
    for (int e = 0; e < 4; ++e) my[e] = (a0[e] + a1[e]) + cor[0][e];
  }
  fe_bar();
  FE_ST(4);

  float z = 0.f;
  if (tid < 128) {
    const int row = tid >> 3, col = tid & 7;
    const int lnr = (row & 7) * 4 + (col >> 1), er = (row >> 3) * 2 + (col & 1);
#pragma unroll
    for (int w = 0; w < 16; ++w) z += sR[(w * 32 + lnr) * 4 + er];
  }
  if (rank == 1) {

    fe_delay(FE_MUTANT == 1 || FE_MUTANT == 0 ? (c16 == 9 && tid == 0) : 0);
    const float v = tid < 128 ? z : sV[tid - 128];
    if (tid < 137) {
      uint32_t ra, rb;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"((uint32_t)__cvta_generic_to_shared(sQ + tid)), "r"(0));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(dbar2), "r"(0));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" :: "r"(ra), "r"(__float_as_uint(v)), "r"(rb) : "memory");
    }
    FE_ST(13);
  } else {

    mb_wait(dbar2, 0);

    FE_ST(5);
    if (tid < 128) {
      const int col = tid & 7;
      const int p = sm.slot_pair[col];
      const float cj = p >= 0 ? sm.pair_w[p] * rsqrtf((sV[col] + sQ[128 + col]) * (1.f / (float)H) + 1e-8f) : 0.f;
      float fz = cj * (z + sQ[tid]);
      fz += __shfl_xor_sync(0xffffffffu, fz, 1);
      fz += __shfl_xor_sync(0xffffffffu, fz, 2);
      fz += __shfl_xor_sync(0xffffffffu, fz, 4);
      if (col == 0) sF[tid >> 3] = fz;
    }
    fe_bar();
    if (warp == 0) {
      g_bn::Part pt{0.f, 0.f, 0.f, 0.f};
      float xs = 0.f;
      if (lane < 16) { xs = sF[lane] * wp1; g_bn::bn_add(pt, s11, xs, al1, be1); }
      float qx[4] = {pt.D, pt.A, pt.B, pt.C}; const int qk = lane >> 3; const float qs = tsum<4>(qx, lane) + (qk == 3 ? zC + sQ[136] : 0.f);
      fe_delay(FE_MUTANT == 2 || FE_MUTANT == 0 ? (c16 == 21 && lane == 0) : 0);
      if ((lane & 7) == 0) fe_stw(f.xw + (size_t)c16 * 4 + qk, gen, qs);
      wp1 = xs;
    }
  }
  FE_ST(6);
  if (warp == 0) {
    unsigned long long wv[2][4];
#pragma unroll
    for (int g2 = 0; g2 < 2; ++g2) {
      g_bn::bn_ld2(f.xw + (lane + 32 * g2) * 4, wv[g2][0], wv[g2][1]);
      g_bn::bn_ld2(f.xw + (lane + 32 * g2) * 4 + 2, wv[g2][2], wv[g2][3]);
    }
    for (;;) {
      bool ok = true;
#pragma unroll
      for (int g2 = 0; g2 < 2; ++g2) {
        const bool okg = (unsigned)(wv[g2][0] >> 32) == gen && (unsigned)(wv[g2][1] >> 32) == gen &&
                         (unsigned)(wv[g2][2] >> 32) == gen && (unsigned)(wv[g2][3] >> 32) == gen;
        if (!okg) {
          ok = false;
          g_bn::bn_ld2(f.xw + (lane + 32 * g2) * 4, wv[g2][0], wv[g2][1]);
          g_bn::bn_ld2(f.xw + (lane + 32 * g2) * 4 + 2, wv[g2][2], wv[g2][3]);
        }
      }



      if (__all_sync(0xffffffffu, ok)) break;
      __nanosleep(32);
    }
    float tq[4] = {__uint_as_float((unsigned)wv[0][0]) + __uint_as_float((unsigned)wv[1][0]), __uint_as_float((unsigned)wv[0][1]) + __uint_as_float((unsigned)wv[1][1]), __uint_as_float((unsigned)wv[0][2]) + __uint_as_float((unsigned)wv[1][2]), __uint_as_float((unsigned)wv[0][3]) + __uint_as_float((unsigned)wv[1][3])};
    const float tqs = tsum<4>(tq, lane);
    _Pragma("unroll") for (int k = 0; k < 4; ++k) tq[k] = __shfl_sync(0xffffffffu, tqs, 8 * k);
    float rf, r;
    g_bn::bn_finish(g_bn::Part{tq[0], tq[1], tq[2], tq[3]}, rf, r);
    if (rank == 0 && lane < 16) {
      const float v = g_bn::bn_stream(s11, wp1, al1, be1, rf);
      f.s2[cr] = v;
      f.hid[cr] = __float2bfloat16_rn(g_bn::bn_out(v, r, wn1));
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int c = lane + 32 * h;
      if (c < 56) {
        const size_t o = (size_t)1024 + b * 56 + c;
        f.s2[o] = zs[h];
        f.hid[o] = __float2bfloat16_rn(g_bn::bn_out(zs[h], r, zw[h]));
      }
    }
  }
  FE_ST(7);
}





template <int V, class SM>
__device__ FE_INL void fe_end4(const Args& a, SM& sm, uint8_t* dsm, uint32_t ring, uint32_t ureg, uint32_t ubar,
                               uint32_t genbar, int b, int tid) {
  using g_ob1c::ldsm_x4;
  using g_ob1c::mma;
  using g_ob1c::warp_sum;
  const FeArgs& f = a.fe;
  const int warp = tid >> 5, lane = tid & 31, T = a.T;
  unsigned rank;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  const int c16 = b >> 1, t64 = c16 >> 2, q = c16 & 3, n16 = c16 * 16;
  const uint32_t sX = ring + F3_SX, dbar2 = ubar + 8, dbar3 = ubar + 16;
  unsigned long long* cslot = reinterpret_cast<unsigned long long*>(dsm + F3_SC) + warp * bf12p::MAXW;
  float* sR = reinterpret_cast<float*>(dsm + F3_SR);
  float* sV = reinterpret_cast<float*>(dsm + F3_SV);
  float* sQ = reinterpret_cast<float*>(dsm + F3_SQ);
  float* sF = reinterpret_cast<float*>(dsm + F3_SF);
  float* sW = reinterpret_cast<float*>(dsm + F3_SW);
  unsigned long long* const fl = f.pw;
  FE_ST(0);
  mb_wait(genbar, 0);
  const unsigned gen = sm.gen;
  const bf12p::Table ut{f.uoff, f.uent, f.uunits};
  const int ua = t64 * 64 + 32 * (int)rank + 2 * warp;
  bf12p::Cursor pc = bf12p::open(ut, q, ua, 2, cslot, lane);
  const int cr = n16 + (lane & 15);
  float wp1 = 0.f, al1 = 0.f, be1 = 0.f, wn1 = 0.f, s11 = 0.f;
  float zs[2] = {0.f, 0.f}, zw[2] = {0.f, 0.f};
  if (warp < T) {
    if (rank == 0 && lane < 16) {
      wp1 = f.wpost[cr] * bf12::row_scale(f.ue0[cr]);
      al1 = f.al[cr]; be1 = f.be[cr]; wn1 = f.wnext[cr]; s11 = f.s1[(size_t)warp * 8192 + cr];
    }
    float zC = 0.f;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int c = lane + 32 * h;
      if (c < 56) {
        const int col = 1024 + b * 56 + c;
        zs[h] = f.al[col] * f.s1[(size_t)warp * 8192 + col];
        zw[h] = f.wnext[col];
        zC += zs[h] * zs[h];
      }
    }
    zC = warp_sum(zC);
    if (lane == 0) sV[8 + warp] = zC;
  }
  const bool cmb = c16 < T;
  const uint2 pwr = *(const uint2*)(a.post_w + 2048 * rank + 4 * tid);
  for (int i = tid; i < 32 * 8 * FE_XR / 16; i += 512) *(uint4*)(dsm + F3_SX + 16 * i) = make_uint4(0, 0, 0, 0);
  mb_wait(ubar, 0);
  FE_ST(1);

  if (tid == 0) {
    const unsigned target = NCTA * gen;
    unsigned v;
    do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(&a.ctl->done) : "memory"); } while ((int)(v - target) < 0);
  }

  fe_bar();
  FE_ST(2);
  const float* const y_c = a.y + (size_t)(gen & 1) * MAXP * H;
  if (cmb) {
    const int t = c16, k = 2048 * rank + 4 * tid;
    float4 yv[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int p = sm.slot_pair[t * 8 + j];
      yv[j] = p >= 0 ? __ldcg((const float4*)(y_c + (size_t)p * H + k)) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    const float2 p01 = __bfloat1622float2(*(const __nv_bfloat162*)&pwr.x), p23 = __bfloat1622float2(*(const __nv_bfloat162*)&pwr.y);
    const float w0 = 1.f + p01.x, w1 = 1.f + p01.y, w2 = 1.f + p23.x, w3 = 1.f + p23.y;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float z0 = yv[j].x * w0, z1 = yv[j].y * w1, z2 = yv[j].z * w2, z3 = yv[j].w * w3;
      const float ss = warp_sum(z0 * z0 + z1 * z1 + z2 * z2 + z3 * z3);
      if (lane == 0) sW[warp * 8 + j] = ss;
    }
    fe_bar();
    if (tid < 8) {
      float sj = 0.f;
#pragma unroll
      for (int w = 0; w < 16; ++w) sj += sW[w * 8 + tid];
      sV[tid] = sj;
      uint32_t ra, rb;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"((uint32_t)__cvta_generic_to_shared(sV + 16 + tid)), "r"(rank ^ 1u));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(dbar3), "r"(rank ^ 1u));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" :: "r"(ra), "r"(__float_as_uint(sj)), "r"(rb) : "memory");
    }
    mb_wait(dbar3, 0);
    fe_bar();
    float o4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int p = sm.slot_pair[t * 8 + j];
      if (p >= 0) {
        const float ssj = rank == 0 ? sV[j] + sV[16 + j] : sV[16 + j] + sV[j];
        const float cf = sm.pair_w[p] * rsqrtf(ssj * (1.f / (float)H) + 1e-8f);
        o4[0] += cf * yv[j].x * w0; o4[1] += cf * yv[j].y * w1; o4[2] += cf * yv[j].z * w2; o4[3] += cf * yv[j].w * w3;
      }
    }
    __nv_bfloat162 h01 = __floats2bfloat162_rn(o4[0], o4[1]), h23 = __floats2bfloat162_rn(o4[2], o4[3]);
    uint2 hv; hv.x = *(const uint32_t*)&h01; hv.y = *(const uint32_t*)&h23;
    fe_delay(FE_MUTANT == 3 || FE_MUTANT == 0 ? (t == 1 && rank == 1 && tid == 0) : 0);
    *(uint2*)(a.out + (size_t)t * H + k) = hv;
    fe_bar();
    if (tid == 0) {
      __threadfence();
      asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(fl + 2 * t + rank), "l"((unsigned long long)gen) : "memory");
    }
  }
  FE_ST(8);
  if (warp == 0) {

    for (;;) {
      unsigned long long v = 0;
      if (lane < T) asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(fl + 2 * lane + rank) : "memory");
      if (__all_sync(0xffffffffu, lane >= T || (unsigned)v == gen)) break;
    }

  }
  fe_bar();
  FE_ST(10);
  for (int i = tid; i < T * 256; i += 512) {
    const int t = i >> 8, c = i & 255;
    const uint4 v = __ldcg((const uint4*)(a.out + (size_t)t * H + 2048 * rank + 8 * c));
    *(uint4*)(dsm + F3_SX + ((c >> 3) * 8 + t) * FE_XR + (c & 7) * 16) = v;
  }
  fe_bar();
  FE_ST(3);
  float a0[4] = {0.f, 0.f, 0.f, 0.f}, a1[4] = {0.f, 0.f, 0.f, 0.f}, cor[1][4] = {{0.f, 0.f, 0.f, 0.f}};
  {
    const uint32_t kreg = bf12::K_BITS;
    uint32_t r[4][4];
#pragma unroll
    for (int s2 = 0; s2 < 2; ++s2) {
      const int kb = 2 * warp + s2;
      bf12::load_decode_fu(dsm + (ureg - ring) + kb * 1536, lane, kreg, r);
#pragma unroll
      for (int kp = 0; kp < 2; ++kp) {
        uint32_t b0, b1, b2, b3;
        ldsm_x4(sX + (kb * 8 + (lane & 7)) * FE_XR + (kp * 32 + (lane >> 3) * 8) * 2, b0, b1, b2, b3);
        if (s2 == 0) {
          mma(a0, r[2 * kp][0], r[2 * kp][1], r[2 * kp][2], r[2 * kp][3], b0, b1);
          mma(a0, r[2 * kp + 1][0], r[2 * kp + 1][1], r[2 * kp + 1][2], r[2 * kp + 1][3], b2, b3);
        } else {
          mma(a1, r[2 * kp][0], r[2 * kp][1], r[2 * kp][2], r[2 * kp][3], b0, b1);
          mma(a1, r[2 * kp + 1][0], r[2 * kp + 1][1], r[2 * kp + 1][2], r[2 * kp + 1][3], b2, b3);
        }
      }
    }
#pragma unroll
    for (int s2 = 0; s2 < 2; ++s2) {
      const uint32_t xb = sX + (2 * warp + s2) * 8 * FE_XR;
      bf12p::correct<1>(cor, pc, ua + s2, lane, [&](int tk, int kk) {
        unsigned short v;
        asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(xb + tk * FE_XR + kk * 2));
        return __uint_as_float((uint32_t)v << 16);
      });
    }
  }
  {
    float* my = sR + (warp * 32 + lane) * 4;
#pragma unroll
    for (int e = 0; e < 4; ++e) my[e] = (a0[e] + a1[e]) + cor[0][e];
  }
  fe_bar();
  FE_ST(4);
  float z = 0.f;
  if (tid < 128) {
    const int row = tid >> 3, col = tid & 7;
    const int lnr = (row & 7) * 4 + (col >> 1), er = (row >> 3) * 2 + (col & 1);
#pragma unroll
    for (int w = 0; w < 16; ++w) z += sR[(w * 32 + lnr) * 4 + er];
  }
  if (rank == 1) {
    fe_delay(FE_MUTANT == 1 || FE_MUTANT == 0 ? (c16 == 9 && tid == 0) : 0);
    if (tid < 136) {
      const float v = tid < 128 ? z : sV[8 + (tid - 128)];
      uint32_t ra, rb;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"((uint32_t)__cvta_generic_to_shared(sQ + tid)), "r"(0));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(dbar2), "r"(0));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" :: "r"(ra), "r"(__float_as_uint(v)), "r"(rb) : "memory");
    }
    FE_ST(13);
  } else {

    mb_wait(dbar2, 0);

    FE_ST(5);
    if (tid < 128) sF[(tid & 7) * 16 + (tid >> 3)] = z + sQ[tid];
    fe_bar();
    if (warp < T) {
      g_bn::Part pt{0.f, 0.f, 0.f, 0.f};
      float xs = 0.f;
      if (lane < 16) { xs = sF[warp * 16 + lane] * wp1; g_bn::bn_add(pt, s11, xs, al1, be1); }
      const float q0 = warp_sum(pt.D), q1 = warp_sum(pt.A), q2 = warp_sum(pt.B), q3 = warp_sum(pt.C) + (sV[8 + warp] + sQ[128 + warp]);
      fe_delay(FE_MUTANT == 2 || FE_MUTANT == 0 ? (c16 == 21 && lane == 0) : 0);
      if (lane < 4) fe_stw(f.xw + ((size_t)warp * 64 + c16) * 4 + lane, gen, lane == 0 ? q0 : lane == 1 ? q1 : lane == 2 ? q2 : q3);
      wp1 = xs;
    }
  }
  FE_ST(6);
  if (warp < T) {
    unsigned long long wv[2][4];
    const unsigned long long* src = f.xw + (size_t)warp * 64 * 4;
#pragma unroll
    for (int g2 = 0; g2 < 2; ++g2) {
      g_bn::bn_ld2(src + (lane + 32 * g2) * 4, wv[g2][0], wv[g2][1]);
      g_bn::bn_ld2(src + (lane + 32 * g2) * 4 + 2, wv[g2][2], wv[g2][3]);
    }
    for (;;) {
      bool ok = true;
#pragma unroll
      for (int g2 = 0; g2 < 2; ++g2) {
        const bool okg = (unsigned)(wv[g2][0] >> 32) == gen && (unsigned)(wv[g2][1] >> 32) == gen &&
                         (unsigned)(wv[g2][2] >> 32) == gen && (unsigned)(wv[g2][3] >> 32) == gen;
        if (!okg) {
          ok = false;
          g_bn::bn_ld2(src + (lane + 32 * g2) * 4, wv[g2][0], wv[g2][1]);
          g_bn::bn_ld2(src + (lane + 32 * g2) * 4 + 2, wv[g2][2], wv[g2][3]);
        }
      }



      if (__all_sync(0xffffffffu, ok)) break;
      __nanosleep(32);
    }
    float tq[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) tq[k] = warp_sum(__uint_as_float((unsigned)wv[0][k]) + __uint_as_float((unsigned)wv[1][k]));
    float rf, r;
    g_bn::bn_finish(g_bn::Part{tq[0], tq[1], tq[2], tq[3]}, rf, r);
    if (rank == 0 && lane < 16) {
      const float v = g_bn::bn_stream(s11, wp1, al1, be1, rf);
      f.s2[(size_t)warp * 8192 + cr] = v;
      f.hid[(size_t)warp * 8192 + cr] = __float2bfloat16_rn(g_bn::bn_out(v, r, wn1));
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int c = lane + 32 * h;
      if (c < 56) {
        const size_t o = (size_t)warp * 8192 + 1024 + b * 56 + c;
        f.s2[o] = zs[h];
        f.hid[o] = __float2bfloat16_rn(g_bn::bn_out(zs[h], r, zw[h]));
      }
    }
  }
  FE_ST(7);
}
template <int V, class SM>
__device__ FE_INL void fe_dispatch(const Args& a, SM& sm, uint8_t* dsm, uint32_t ring, uint32_t ureg, uint32_t ubar,
                                   uint32_t genbar, int b, int tid) {
  if constexpr (V == 3) fe_end3<V>(a, sm, dsm, ring, ureg, ubar, genbar, b, tid);
  else if constexpr (V == 4) fe_end4<V>(a, sm, dsm, ring, ureg, ubar, genbar, b, tid);
  else fe_end<V>(a, sm, dsm, ring, ureg, ubar, genbar, b, tid);
}
}

#define S2_ON 1


#define S2_MUTANT 0





#define S2_STAMPS nullptr





namespace ub2s3 {


constexpr int NT = 512, UB = 64 * 1536, XR = 144, NP = 32;
constexpr int O_U = 0, O_X = UB, O_C = O_X + 32 * 8 * XR, O_R = O_C + 16 * 64 * 8, O_Q = O_R + 16 * 32 * 4 * 4,
              O_F = O_Q + 272 * 4, O_V = O_F + 8 * 32 * 4, O_B = O_V + 64, SMEM = O_B + 16;
struct Params {
  const uint8_t* w; long long kb_stride; const int* e0; bf12p::Table pt;
  const __nv_bfloat16* y; const float* s1; const float* wpost; const float* al; const float* be; const float* wnext;
  float* s2; __nv_bfloat16* hid;
  unsigned long long* xw;
  unsigned* gen;
  unsigned long long* st;
  int T;
};
#define S3_ST(k) do { if (p.st && tid == 0) p.st[b * 8 + (k)] = g_ob1c::gtime(); } while (0)
__device__ __forceinline__ void delay_us(int cond) {



}

__device__ __forceinline__ float tsum4(float x0, float x1, float x2, float x3, int lane) {
  const bool b0 = lane & 1, b1 = lane & 2;
  const float y0 = (b0 ? x2 : x0) + __shfl_xor_sync(0xffffffffu, b0 ? x0 : x2, 1);
  const float y1 = (b0 ? x3 : x1) + __shfl_xor_sync(0xffffffffu, b0 ? x1 : x3, 1);
  float v = (b1 ? y1 : y0) + __shfl_xor_sync(0xffffffffu, b1 ? y0 : y1, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 8);
  v += __shfl_xor_sync(0xffffffffu, v, 16);
  return v;
}
__global__ void __launch_bounds__(NT, 1) s3_kernel(const __grid_constant__ Params p) {
  using g_ob1c::ldsm_x4;
  using g_ob1c::mma;
  using g_ob1c::warp_sum;
  using g_ob1c::mbar_wait;
  extern __shared__ __align__(1024) uint8_t dsm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, T = p.T, b = blockIdx.x;
  unsigned rank;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  const int c32 = b >> 1, t64 = c32 >> 1, q0 = 2 * (c32 & 1), n32 = c32 * 32;
  S3_ST(0);
  const uint32_t base = g_ob1c::smem_u32(dsm), ubar = base + O_B, dbar = ubar + 8, sX = base + O_X;
  unsigned long long* cslot = reinterpret_cast<unsigned long long*>(dsm + O_C) + warp * bf12p::MAXW;
  float* sR = reinterpret_cast<float*>(dsm + O_R);
  float* sQ = reinterpret_cast<float*>(dsm + O_Q);
  float* sF = reinterpret_cast<float*>(dsm + O_F);
  float* sV = reinterpret_cast<float*>(dsm + O_V);
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(ubar));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(dbar));
    if (rank == 0) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(dbar), "r"(264 * 4) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(ubar), "r"(UB) : "memory");
    uint64_t pw;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
    const uint8_t* us = p.w + (size_t)(t64 * 6144 + q0 * 1536) + (size_t)(32 * rank) * p.kb_stride;
#pragma unroll 1
    for (int i = 0; i < 32; ++i)
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                   :: "r"(base + O_U + i * 3072), "l"(us + (size_t)i * p.kb_stride), "r"(3072), "r"(ubar), "l"(pw) : "memory");
  }
  for (int i = tid; i < 32 * 8 * XR / 16; i += NT) *(uint4*)(dsm + O_X + 16 * i) = make_uint4(0, 0, 0, 0);
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  const unsigned expected = g_bn::bn_ld_gen(p.gen) + 1;

  const int j = warp >> 3, kw = warp & 7;
  const int ua = t64 * 64 + 32 * (int)rank + 4 * kw;
  bf12p::Cursor pc = bf12p::open(p.pt, q0 + j, ua, 4, cslot, lane);
  const int cr = n32 + lane;
  float wp1 = 0.f, al1 = 0.f, be1 = 0.f, wn1 = 0.f, s11 = 0.f;
  float zs[4] = {0.f, 0.f, 0.f, 0.f}, zw[4] = {0.f, 0.f, 0.f, 0.f};
  if (warp < T) {
    if (rank == 0) {
      wp1 = p.wpost[cr] * bf12::row_scale(p.e0[cr]);
      al1 = p.al[cr]; be1 = p.be[cr]; wn1 = p.wnext[cr]; s11 = p.s1[(size_t)warp * 8192 + cr];
    }
    float zC = 0.f;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const int c = lane + 32 * h;
      if (c < 112) {
        const int col = 1024 + b * 112 + c;
        zs[h] = p.al[col] * p.s1[(size_t)warp * 8192 + col];
        zw[h] = p.wnext[col];
        zC += zs[h] * zs[h];
      }
    }
    zC = warp_sum(zC);
    if (lane == 0) sV[warp] = zC;
  }

  uint32_t rpd[4][4][4];
  mbar_wait(ubar, 0);
  {
    const uint32_t kreg = bf12::K_BITS;
#pragma unroll
    for (int s2 = 0; s2 < 4; ++s2) bf12::load_decode_fu(dsm + O_U + (4 * kw + s2) * 3072 + j * 1536, lane, kreg, rpd[s2]);
  }
  static_assert(NT == 512, "PDA: two token rows per pass");
  const int xc = tid & 255, xt0 = tid >> 8;
  const uint32_t xd0 = sX + (uint32_t)(((xc >> 3) * 8 + xt0) * XR + (xc & 7) * 16);
  const char* const xs0 = reinterpret_cast<const char*>(p.y + (size_t)xt0 * 4096 + 2048 * rank + 8 * xc);
  const uint32_t xpm = (xt0 < T ? 1u : 0u) | (xt0 + 2 < T ? 2u : 0u) | (xt0 + 4 < T ? 4u : 0u) | (xt0 + 6 < T ? 8u : 0u);
  {
    uint32_t xr = 0u;
#pragma unroll
    for (int s2 = 0; s2 < 4; ++s2)
#pragma unroll
      for (int q = 0; q < 4; ++q) xr ^= rpd[s2][q][0] ^ rpd[s2][q][1] ^ rpd[s2][q][2] ^ rpd[s2][q][3];
    xr ^= xd0 ^ (uint32_t)(uintptr_t)xs0 ^ (uint32_t)((uintptr_t)xs0 >> 32) ^ xpm;
    if (xr == 0x7FC00001u + (uint32_t)T)
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(base + O_V + 60), "r"(xr) : "memory");
  }
  S3_ST(2);
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
  S3_ST(1);
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    if (xpm & (1u << q))
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(xd0 + (uint32_t)(2 * q * XR)), "l"(xs0 + 16384 * q) : "memory");
  }
  asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();
  S3_ST(6);
  float a0[4] = {0.f, 0.f, 0.f, 0.f}, a1[4] = {0.f, 0.f, 0.f, 0.f}, cor[1][4] = {{0.f, 0.f, 0.f, 0.f}};
  {
    const uint32_t kreg = bf12::K_BITS;
#pragma unroll
    for (int s2 = 0; s2 < 4; ++s2) {
      const int kb = 4 * kw + s2;
      uint32_t (&r)[4][4] = rpd[s2];
#pragma unroll
      for (int kp = 0; kp < 2; ++kp) {
        uint32_t b0, b1, b2, b3;
        ldsm_x4(sX + (kb * 8 + (lane & 7)) * XR + (kp * 32 + (lane >> 3) * 8) * 2, b0, b1, b2, b3);
        if ((s2 & 1) == 0) {
          mma(a0, r[2 * kp][0], r[2 * kp][1], r[2 * kp][2], r[2 * kp][3], b0, b1);
          mma(a0, r[2 * kp + 1][0], r[2 * kp + 1][1], r[2 * kp + 1][2], r[2 * kp + 1][3], b2, b3);
        } else {
          mma(a1, r[2 * kp][0], r[2 * kp][1], r[2 * kp][2], r[2 * kp][3], b0, b1);
          mma(a1, r[2 * kp + 1][0], r[2 * kp + 1][1], r[2 * kp + 1][2], r[2 * kp + 1][3], b2, b3);
        }
      }
    }
#pragma unroll
    for (int s2 = 0; s2 < 4; ++s2) {
      const uint32_t xb = sX + (4 * kw + s2) * 8 * XR;
      bf12p::correct<1>(cor, pc, ua + s2, lane, [&](int tk, int kk) {
        unsigned short v;
        asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(xb + tk * XR + kk * 2));
        return __uint_as_float((uint32_t)v << 16);
      });
    }
  }
  {
    float* my = sR + (warp * 32 + lane) * 4;
#pragma unroll
    for (int e = 0; e < 4; ++e) my[e] = (a0[e] + a1[e]) + cor[0][e];
  }
  __syncthreads();
  S3_ST(7);
  float z = 0.f;
  if (tid < 256) {
    const int row = tid >> 3, col = tid & 7, jj = row >> 4, rr = row & 15;
    const int lnr = (rr & 7) * 4 + (col >> 1), er = (rr >> 3) * 2 + (col & 1);
#pragma unroll
    for (int w = 0; w < 8; ++w) z += sR[((8 * jj + w) * 32 + lnr) * 4 + er];
  }
  if (rank == 1) {
    delay_us(S2_MUTANT == 1 || S2_MUTANT == 0 ? (c32 == 9 && tid == 0) : 0);
    if (tid < 264) {
      const float v = tid < 256 ? z : sV[tid - 256];
      uint32_t ra, rb;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(g_ob1c::smem_u32(sQ + tid)), "r"(0));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(dbar), "r"(0));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" :: "r"(ra), "r"(__float_as_uint(v)), "r"(rb) : "memory");
    }
  } else {

    mbar_wait(dbar, 0);

    if (tid < 256) sF[(tid & 7) * 32 + (tid >> 3)] = z + sQ[tid];
    __syncthreads();
    if (warp < T) {
      g_bn::Part pt{0.f, 0.f, 0.f, 0.f};
      const float xs = sF[warp * 32 + lane] * wp1;
      g_bn::bn_add(pt, s11, xs, al1, be1);
      const int mo = 2 * (lane & 1) + ((lane >> 1) & 1);
      float qv = tsum4(pt.D, pt.A, pt.B, pt.C, lane);
      if (mo == 3) qv += sV[warp] + sQ[256 + warp];
      if (warp == 0) S3_ST(3);
      delay_us(S2_MUTANT == 2 || S2_MUTANT == 0 ? (c32 == 21 && lane == 0) : 0);
      if (lane < 4) g_bn::bn_word(p.xw + ((size_t)warp * NP + c32) * 4 + mo, qv, expected);
      wp1 = xs;
    }
  }
  if (warp < T) {
    unsigned long long wv[4];
    const unsigned long long* src = p.xw + ((size_t)warp * NP + lane) * 4;
    g_bn::bn_ld2(src, wv[0], wv[1]);
    g_bn::bn_ld2(src + 2, wv[2], wv[3]);
    for (;;) {
      bool ok = (unsigned)(wv[0] >> 32) == expected && (unsigned)(wv[1] >> 32) == expected &&
                (unsigned)(wv[2] >> 32) == expected && (unsigned)(wv[3] >> 32) == expected;



      if (__all_sync(0xffffffffu, ok)) break;
      if (!ok) { g_bn::bn_ld2(src, wv[0], wv[1]); g_bn::bn_ld2(src + 2, wv[2], wv[3]); }
      __nanosleep(32);
    }
    float tq[4];
    {
      const float v = tsum4(__uint_as_float((unsigned)wv[0]), __uint_as_float((unsigned)wv[1]),
                            __uint_as_float((unsigned)wv[2]), __uint_as_float((unsigned)wv[3]), lane);
      tq[0] = __shfl_sync(0xffffffffu, v, 0); tq[1] = __shfl_sync(0xffffffffu, v, 2);
      tq[2] = __shfl_sync(0xffffffffu, v, 1); tq[3] = __shfl_sync(0xffffffffu, v, 3);
    }
    float rf, r;
    g_bn::bn_finish(g_bn::Part{tq[0], tq[1], tq[2], tq[3]}, rf, r);
    if (rank == 0) {
      const float v = g_bn::bn_stream(s11, wp1, al1, be1, rf);
      p.s2[(size_t)warp * 8192 + cr] = v;
      p.hid[(size_t)warp * 8192 + cr] = __float2bfloat16_rn(g_bn::bn_out(v, r, wn1));
    }
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const int c = lane + 32 * h;
      if (c < 112) {
        const size_t o = (size_t)warp * 8192 + 1024 + b * 112 + c;
        p.s2[o] = zs[h];
        p.hid[o] = __float2bfloat16_rn(g_bn::bn_out(zs[h], r, zw[h]));
      }
    }
    if (b == 0 && warp == 0 && lane == 0) g_bn::bn_st_gen(p.gen, expected);
  }
  S3_ST(5);
}
inline cudaError_t launch(const Params& p, cudaStream_t st) {
  if (p.T < 2 || p.T > 8) return cudaErrorInvalidValue;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(s3_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    cudaFuncSetAttribute(s3_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(64); cfg.blockDim = dim3(NT); cfg.dynamicSmemBytes = SMEM; cfg.stream = st;
  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 2; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = 2;
  return cudaLaunchKernelEx(&cfg, s3_kernel, p);
}
}




namespace ts_cmb {

#define TS_CMB_CARVE 1




constexpr int H = 4096, TOPK = 8, NTH = 256, MAXT = 32;
struct Args {
  const float* y;
  const unsigned long long* ctab;
  const __nv_bfloat16* post_w;
  __nv_bfloat16* out;
  const unsigned* rgen;
  int T;
  unsigned long long* stamps;
};
__device__ __forceinline__ void stamp(unsigned long long* s, int k) {
  if (s) { unsigned long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); s[blockIdx.x * 8 + k] = t_; }
}
__device__ __forceinline__ unsigned long long ld_rlx(const unsigned long long* p) {
  unsigned long long v;
  asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
template <int G>
__global__ void __launch_bounds__(NTH) cmb_kernel(const __grid_constant__ Args a) {
  constexpr int C = H / G, NC = C / NTH;
  static_assert(NC == 2 || NC == 4, "column split");
  __shared__ float rs[NTH / 32][TOPK];
  __shared__ float cs[TOPK];
  __shared__ float sp[G * TOPK];
  __shared__ int soff[TOPK];
  __shared__ float swt[TOPK];
  __shared__ __align__(8) unsigned long long rbar;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  unsigned rank;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  const int t = blockIdx.x / G, c0 = (int)rank * C + tid * NC;
  const uint32_t rb = su32(&rbar);
  unsigned long long* const stp = tid == 0 ? a.stamps : nullptr;
  stamp(stp, 0);
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(rb));
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(rb), "r"((unsigned)((G - 1) * TOPK * 4)) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;");
  float pw[NC];
  {
    if constexpr (NC == 4) {
      const uint2 r = *(const uint2*)(a.post_w + c0);
      const float2 f0 = __bfloat1622float2(*(const __nv_bfloat162*)&r.x), f1 = __bfloat1622float2(*(const __nv_bfloat162*)&r.y);
      pw[0] = 1.f + f0.x; pw[1] = 1.f + f0.y; pw[2] = 1.f + f1.x; pw[3] = 1.f + f1.y;
    } else {
      const float2 f0 = __bfloat1622float2(*(const __nv_bfloat162*)(a.post_w + c0));
      pw[0] = 1.f + f0.x; pw[1] = 1.f + f0.y;
    }
  }
  if (tid < 2 * TOPK) {
    const unsigned gen = *(const volatile unsigned*)a.rgen;
    const unsigned long long* src = a.ctab + (tid >> 3) * 256 + t * TOPK + (tid & 7);
    unsigned long long v = ld_rlx(src);

    while ((unsigned)(v >> 32) != gen) { __nanosleep(64); v = ld_rlx(src); }

    if (tid < TOPK) soff[tid] = (int)(unsigned)v;
    else swt[tid - TOPK] = __uint_as_float((unsigned)v);
  }
  __syncthreads();
  stamp(stp, 1);
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");

  asm volatile("griddepcontrol.wait;" ::: "memory");

  stamp(stp, 2);
  float v[TOPK][NC];
#pragma unroll
  for (int j = 0; j < TOPK; ++j) {
    const int o = soff[j];
    if (o >= 0) {
      const float* yp = a.y + o + c0;
      if constexpr (NC == 4) { const float4 f = *(const float4*)yp; v[j][0] = f.x; v[j][1] = f.y; v[j][2] = f.z; v[j][3] = f.w; }
      else { const float2 f = *(const float2*)yp; v[j][0] = f.x; v[j][1] = f.y; }
    } else {
#pragma unroll
      for (int c = 0; c < NC; ++c) v[j][c] = 0.f;
    }
  }
  {
    float x[TOPK];
#pragma unroll
    for (int j = 0; j < TOPK; ++j) {
      float s = 0.f;
#pragma unroll
      for (int c = 0; c < NC; ++c) { const float z = v[j][c] * pw[c]; s += z * z; }
      x[j] = s;
    }
    const bool b4 = lane & 16, b3 = lane & 8, b2 = lane & 4;
#pragma unroll
    for (int j = 0; j < 4; j++) x[j] = (b4 ? x[j + 4] : x[j]) + __shfl_xor_sync(0xffffffffu, b4 ? x[j] : x[j + 4], 16);
#pragma unroll
    for (int j = 0; j < 2; j++) x[j] = (b3 ? x[j + 2] : x[j]) + __shfl_xor_sync(0xffffffffu, b3 ? x[j] : x[j + 2], 8);
    x[0] = (b2 ? x[1] : x[0]) + __shfl_xor_sync(0xffffffffu, b2 ? x[0] : x[1], 4);
    x[0] += __shfl_xor_sync(0xffffffffu, x[0], 2);
    x[0] += __shfl_xor_sync(0xffffffffu, x[0], 1);
    if ((lane & 3) == 0) rs[warp][(lane >> 2) & 7] = x[0];
  }
  __syncthreads();
  stamp(stp, 3);
  if (tid < TOPK) {
    float s = 0.f;
#pragma unroll
    for (int w = 0; w < NTH / 32; ++w) s += rs[w][tid];




    const uint32_t la = su32(&sp[rank * TOPK + tid]);
    sp[rank * TOPK + tid] = s;
#pragma unroll
    for (int r = 0; r < G; ++r) {
      if (r == (int)rank) continue;
      uint32_t ra, rr;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(la), "r"(r));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rr) : "r"(rb), "r"(r));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" :: "r"(ra), "r"(__float_as_uint(s)), "r"(rr) : "memory");
    }
  }
  if (warp == 0) {

    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n @!p bra W_%=;\n}\n" :: "r"(rb) : "memory");

    __syncwarp();
    if (lane < TOPK) {
      float s = 0.f;
#pragma unroll
      for (int p = 0; p < G; ++p) s += sp[p * TOPK + lane];
      cs[lane] = soff[lane] >= 0 ? swt[lane] * rsqrtf(s * (1.0f / H) + 1e-8f) : 0.f;
    }
    stamp(stp, 4);
  }
  __syncthreads();
  float o[NC];
#pragma unroll
  for (int c = 0; c < NC; ++c) o[c] = 0.f;
#pragma unroll
  for (int j = 0; j < TOPK; ++j) {
    const float cf = cs[j];
#pragma unroll
    for (int c = 0; c < NC; ++c) o[c] += cf * v[j][c] * pw[c];
  }
  __nv_bfloat16* op = a.out + (size_t)t * H + c0;
  if constexpr (NC == 4) {
    uint2 r;
    *(__nv_bfloat162*)&r.x = __floats2bfloat162_rn(o[0], o[1]);
    *(__nv_bfloat162*)&r.y = __floats2bfloat162_rn(o[2], o[3]);
    *(uint2*)op = r;
  } else {
    *(__nv_bfloat162*)op = __floats2bfloat162_rn(o[0], o[1]);
  }
  stamp(stp, 5);
}
constexpr int G = 4;
template <int G>
inline cudaError_t launch_g(const Args& a, cudaStream_t st) {
  static bool attr = false;
  if (TS_CMB_CARVE && !attr) { cudaFuncSetAttribute(cmb_kernel<G>, cudaFuncAttributePreferredSharedMemoryCarveout, 100); attr = true; }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(a.T * G);
  cfg.blockDim = dim3(NTH);
  cfg.stream = st;
  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = G; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 2;
  return cudaLaunchKernelEx(&cfg, cmb_kernel<G>, a);
}
inline cudaError_t launch(const Args& a, cudaStream_t st) {
  if (a.T < 1 || a.T > MAXT) return cudaErrorInvalidValue;
  return launch_g<G>(a, st);
}
}

namespace dl {
struct Bf12W {
  const uint8_t* w;
  long long kb_stride;
  const int* e0;
  bf12p::Table pt64;
  bf12p::Table pt128;
};



template <int NT, int MW, int NS>
__global__ void __launch_bounds__(32 * (MW + 1)) gemm_bf12_tma_kernel(const Bf12W W, const __nv_bfloat16* __restrict__ X,
                                                                    float* __restrict__ Y, int N, int K, int T,
                                                                    int units_per_cta, int prefill, int ldy) {
  constexpr int TN = 8 * NT, WB = 4 * bf12::FU_BYTES, XR = G_PAD * 2;
  constexpr int Q = MW / 4, R = 16 * MW, WBS = Q * WB, SOR = R + 4, NCT = 32 * MW;
  extern __shared__ __align__(1024) uint8_t t_smem[];
  uint8_t* sW = t_smem;
  uint8_t* sX = t_smem + NS * WBS;
  uint64_t* bar = reinterpret_cast<uint64_t*>(sX + NS * TN * XR);
  float* sO = reinterpret_cast<float*>(sX + NS * TN * XR + 2 * NS * 8);
  bf12p::Stage* ps = reinterpret_cast<bf12p::Stage*>(sO + TN * SOR);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int kblocks = K / G_BK, ntiles_n = N / R;
  const int total = kblocks * ntiles_n;
  const int u0 = blockIdx.x * units_per_cta;
  const int u1 = min(total, u0 + units_per_cta);
  const int nu = u1 > u0 ? u1 - u0 : 0;
  const uint32_t sW0 = (uint32_t)__cvta_generic_to_shared(sW), sX0 = (uint32_t)__cvta_generic_to_shared(sX);
  const uint32_t full0 = (uint32_t)__cvta_generic_to_shared(bar), empty0 = full0 + NS * 8;
  for (int i = tid; i < NS * TN * XR / 16; i += blockDim.x) reinterpret_cast<uint4*>(sX)[i] = make_uint4(0, 0, 0, 0);
  if (tid == 0) {
    for (int s = 0; s < NS; ++s) { mbar_init(full0 + s * 8, 1 + 32); mbar_init(empty0 + s * 8, MW); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  pdl_trigger();




  if (warp == MW) {
    if (nu > 0) {
      auto wcopy = [&](int i, int st) {
        const int u = u0 + i, tile = u / kblocks, kb = u - tile * kblocks;
        mbar_expect_tx(full0 + st * 8, WBS);
        bulk_g2s(sW0 + st * WBS, W.w + (size_t)kb * W.kb_stride + (size_t)tile * WBS, WBS, full0 + st * 8);
      };
      auto xcopy = [&](int i, int st) {
        const int kb = (u0 + i) % kblocks;
        for (int c = lane; c < TN * 8; c += 32) {
          const int row = c >> 3, seg = c & 7;
          const bool v = row < T;
          cp_async16_zfill(sX0 + (st * TN + row) * XR + seg * 16, X + (size_t)(v ? row : 0) * K + kb * G_BK + seg * 8, v);
        }
        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(full0 + st * 8) : "memory");
      };
      const int pro = nu < NS ? nu : NS;
      const int pre = prefill < pro ? prefill : pro;
      if (lane == 0)
        for (int i = 0; i < pre; ++i) wcopy(i, i);
      __syncwarp();
      pdl_wait();
      if (lane == 0)
        for (int i = pre; i < pro; ++i) wcopy(i, i);
      __syncwarp();
      for (int i = 0; i < pro; ++i) xcopy(i, i);
      for (int i = NS; i < nu; ++i) {
        const int st = i % NS;
        mbar_wait(empty0 + st * 8, ((i / NS) - 1) & 1);
        if (lane == 0) wcopy(i, st);
        __syncwarp();
        xcopy(i, st);
      }
    } else {
      pdl_wait();
    }
    return;
  }
  const int g = lane >> 2, t = lane & 3;
  bf12p::Cursor pc{nullptr, 0, 0, bf12p::NOUNIT, 0u};
  if (nu > 0) pc = bf12p::open(R == 64 ? W.pt64 : W.pt128, warp, u0, nu, ps->ent[warp], lane);
  const int tA = u0 / kblocks;
  float sca[2], scb[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int n = min(tA + j, ntiles_n - 1) * R + warp * 16 + g;
    sca[j] = bf12::row_scale(__ldg(W.e0 + n));
    scb[j] = bf12::row_scale(__ldg(W.e0 + n + 8));
  }
  pdl_wait();
  float acc[NT][4], cor[NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = cor[j][0] = cor[j][1] = cor[j][2] = cor[j][3] = 0.f;
  const uint32_t kreg = bf12::K_BITS;
  for (int i = 0; i < nu; ++i) {
    const int st = i % NS;
    const int u = u0 + i, tile = u / kblocks, kb = u - tile * kblocks;
    const int run = tile - tA;
    mbar_wait(full0 + st * 8, (i / NS) & 1);
    uint32_t r[4][4];
    bf12::load_decode_fu(sW + st * WBS + warp * bf12::FU_BYTES, lane, kreg, r);
#pragma unroll
    for (int kp = 0; kp < 2; ++kp) {
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        uint32_t b0, b1, b2, b3;
        ldsm_x4(sX0 + (st * TN + j * 8 + (lane & 7)) * XR + (kp * 32 + (lane >> 3) * 8) * 2, b0, b1, b2, b3);
        mma_bf16_16816(acc[j], r[2 * kp][0], r[2 * kp][1], r[2 * kp][2], r[2 * kp][3], b0, b1);
        mma_bf16_16816(acc[j], r[2 * kp + 1][0], r[2 * kp + 1][1], r[2 * kp + 1][2], r[2 * kp + 1][3], b2, b3);
      }
    }
    {
      const uint8_t* xs = sX + (size_t)st * TN * XR;
      bf12p::correct<NT>(cor, pc, u, lane, [&](int tk, int kk) {
        return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(xs + tk * XR + kk * 2));
      });
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(empty0 + st * 8);
    if (i + 1 == nu || (u + 1) / kblocks != tile) {
      float sa, sb;
      if (run < 2) { sa = run == 0 ? sca[0] : sca[1]; sb = run == 0 ? scb[0] : scb[1]; }
      else {
        const int n = tile * R + warp * 16 + g;
        sa = bf12::row_scale(__ldg(W.e0 + n));
        sb = bf12::row_scale(__ldg(W.e0 + n + 8));
      }
      const int n0 = tile * R, rl = warp * 16 + g;
#pragma unroll
      for (int j = 0; j < NT; ++j) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int tl = j * 8 + 2 * t + h;
          sO[tl * SOR + rl] = (acc[j][h] + cor[j][h]) * sa;
          sO[tl * SOR + rl + 8] = (acc[j][2 + h] + cor[j][2 + h]) * sb;
        }
        acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = cor[j][0] = cor[j][1] = cor[j][2] = cor[j][3] = 0.f;
      }
      asm volatile("bar.sync 1, %0;" ::"n"(NCT) : "memory");
      for (int idx = tid; idx < T * (R / 4); idx += NCT) {
        const int tl = idx / (R / 4), r4 = idx % (R / 4);
        red_add_v4(Y + (size_t)tl * ldy + n0 + r4 * 4, *reinterpret_cast<const float4*>(sO + tl * SOR + r4 * 4));
      }
      asm volatile("bar.sync 1, %0;" ::"n"(NCT) : "memory");
    }
  }










}
inline bool dl_bf12_mw8 = true;
inline int dl_bf12_ns8 = 4;
inline void gemm_bf12_tma(const Bf12W& W, const __nv_bfloat16* X, float* Y, int N, int K, int T, int nsm, cudaStream_t stream,
                          int max_per_sm = 4, int prefill = 64, int ldy = 0) {
  const int nt = T <= 8 ? 1 : T <= 16 ? 2 : 4;
  const int mw = (T > 16 && N % 128 == 0 && dl_bf12_mw8) ? 8 : 4;
  const int ns = mw == 8 ? dl_bf12_ns8 : TS;
  const int R = 16 * mw;
  const int total = (K / G_BK) * (N / R);
  const size_t smem = (size_t)ns * (mw / 4 * 4 * bf12::FU_BYTES + 8 * nt * G_PAD * 2) + 2 * ns * 8 + (size_t)8 * nt * (R + 4) * 4 +
                      sizeof(bf12p::Stage);
  int per_sm = (int)((227 * 1024) / (smem + 1024));
  if (per_sm > max_per_sm) per_sm = max_per_sm;
  if (per_sm < 1) per_sm = 1;
  int ctas = nsm * per_sm;
  int upc = (total + ctas - 1) / ctas;
  if (upc < 2) upc = 2;
  ctas = (total + upc - 1) / upc;
#define DL_BF12_CASE(NTV, MWV, NSV) \
  if (nt == NTV && mw == MWV) { \
    cudaFuncSetAttribute(gemm_bf12_tma_kernel<NTV, MWV, NSV>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem); \
    cudaFuncSetAttribute(gemm_bf12_tma_kernel<NTV, MWV, NSV>, cudaFuncAttributePreferredSharedMemoryCarveout, 100); \
    launch_pdl(gemm_bf12_tma_kernel<NTV, MWV, NSV>, dim3(ctas), dim3(32 * (MWV + 1)), smem, stream, W, X, Y, N, K, T, \
               upc, prefill, ldy > 0 ? ldy : N); \
  }
  if (mw == 8 && ns != 4 && ns != 6 && ns != 8) return;
  DL_BF12_CASE(1, 4, TS) DL_BF12_CASE(2, 4, TS) DL_BF12_CASE(4, 4, TS)
  if (mw == 8 && ns == 4) { DL_BF12_CASE(4, 8, 4) }
  if (mw == 8 && ns == 6) { DL_BF12_CASE(4, 8, 6) }
  if (mw == 8 && ns == 8) { DL_BF12_CASE(4, 8, 8) }
#undef DL_BF12_CASE
}
}

namespace hs_rp {
using namespace dl;
constexpr int NROWS = 4608, NRR = 512, KBLK = 128;






struct Args {
  Bf12W W;
  const __nv_bfloat16* X;
  float* Y;
  int T;
  unsigned* rgen;
  unsigned* rctr;
  int prefill;
  int early;
  int wl;
  const uint4* pk;
};
__device__ __forceinline__ unsigned long long hs_gt() {



  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}



#define HSRP_ST(k) do {} while (0)

template <int R>
__device__ __forceinline__ void runs(int c, int C, int E, int wl, int& rs, int& nr, int& ps, int& np) {
  constexpr int RU = NRR / R * KBLK, TOT = NROWS / R * KBLK;  if (R == 128 && wl < 0) { const int no = -wl, k = c - E; const bool o = k >= 0 && k < no; const int rq = RU / no, rr = RU % no; nr = o ? rq + (k < rr ? 1 : 0) : 0; rs = o ? k * rq + min(k, rr) : RU; const int nsp = C - no, j = k < 0 ? c : c - no; constexpr int NL = (TOT - RU) / KBLK; const long long m1 = nsp - 1; const int t = j % NL, q = j / NL; auto cw = [&](long long x) { return x * (1052ll * m1 - 104ll * t - 52ll * NL * (x - 1)); }; const long long Wn = cw((nsp - 1 - t) / NL + 1); const int s0 = (int)((KBLK * cw(q) + Wn / 2) / Wn), s1 = (int)((KBLK * cw(q + 1) + Wn / 2) / Wn); np = o ? 0 : s1 - s0; ps = RU + (o ? 0 : t * KBLK + s0); return; }

  const int CR = E > 0 && E < C ? E : C;



  const int rq = RU / CR, rr = RU % CR;
  nr = c < CR ? rq + (c < rr ? 1 : 0) : 0;
  rs = c < CR ? c * rq + min(c, rr) : RU;
  const long long W = 1024ll * min(E, C) + (long long)wl * max(0, C - E);
  auto bound = [&](int k) { return (int)((long long)TOT * (1024ll * min(k, E) + (long long)wl * max(0, k - E)) / W); };
  const int s0 = bound(c), s1 = bound(c + 1);
  np = (s1 - s0) - nr;
  ps = RU + s0 - rs;
}
__device__ __forceinline__ void open2(const bf12p::Table& t, int sel, int ua, int na, int ub, int nb, unsigned long long* slot,
                                      int lane, bf12p::Cursor& c1, bf12p::Cursor& c2) {
  const int* o = t.off + (size_t)sel * (t.units + 1);
  const int b1 = na > 0 ? __ldg(o + ua) : 0, n1 = na > 0 ? __ldg(o + ua + na) - b1 : 0;
  const int b2 = nb > 0 ? __ldg(o + ub) : 0, n2 = nb > 0 ? __ldg(o + ub + nb) - b2 : 0;
  c1.n = n1; c1.c = 0; c2.n = n2; c2.c = 0;
  if (n1 <= bf12p::MAXW) {
    for (int i = lane; i < n1; i += 32) slot[i] = __ldg(t.ent + b1 + i);
    c1.p = slot;
  } else {
    c1.p = t.ent + b1;
  }
  const int o2 = n1 <= bf12p::MAXW ? n1 : 0;
  if (o2 + n2 <= bf12p::MAXW) {
    for (int i = lane; i < n2; i += 32) slot[o2 + i] = __ldg(t.ent + b2 + i);
    c2.p = slot + o2;
  } else {
    c2.p = t.ent + b2;
  }
  __syncwarp();
  const unsigned long long x1 = n1 > 0 ? c1.p[0] : 0ull, x2 = n2 > 0 ? c2.p[0] : 0ull;
  c1.nu = n1 > 0 ? (int)(x1 >> 32) : bf12p::NOUNIT; c1.w = (uint32_t)x1;
  c2.nu = n2 > 0 ? (int)(x2 >> 32) : bf12p::NOUNIT; c2.w = (uint32_t)x2;
}





__device__ __forceinline__ void open_pk(const bf12p::Table& t, const uint4& e, const int4& h, unsigned long long* slot,
                                        int lane, bf12p::Cursor& c1, bf12p::Cursor& c2) {
  reinterpret_cast<uint4*>(slot)[lane] = e;
  const int n1 = h.x, n2 = h.y, o2 = n1 <= bf12p::MAXW ? n1 : 0;
  c1.n = n1; c1.c = 0; c2.n = n2; c2.c = 0;
  c1.p = n1 <= bf12p::MAXW ? slot : t.ent + h.z;
  c2.p = o2 + n2 <= bf12p::MAXW ? slot + o2 : t.ent + h.w;
  __syncwarp();
  const unsigned long long x1 = n1 > 0 ? c1.p[0] : 0ull, x2 = n2 > 0 ? c2.p[0] : 0ull;
  c1.nu = n1 > 0 ? (int)(x1 >> 32) : bf12p::NOUNIT; c1.w = (uint32_t)x1;
  c2.nu = n2 > 0 ? (int)(x2 >> 32) : bf12p::NOUNIT; c2.w = (uint32_t)x2;
}




#define RPF_NIF 4

template <int NT, int MW, int NS, int G>
__global__ void __launch_bounds__(32 * (G * MW + 2), MW == 4 ? 3 : 2) rp_rr_kernel(const __grid_constant__ Args a) {



  constexpr int Q = MW / 4, TN = 8 * NT, WB = Q * 4 * bf12::FU_BYTES, XR = G_PAD * 2;
  constexpr int R = 16 * MW, SOR = R + 4, NCT = 32 * MW * G, PW = G * MW;
  constexpr int K = 8192, KBL = K / G_BK, N = NROWS;
  static_assert(KBL == 128, "KBL");
  extern __shared__ __align__(1024) uint8_t t_smem[];
  uint8_t* sW = t_smem;
  uint8_t* sX = t_smem + NS * WB;
  uint64_t* bar = reinterpret_cast<uint64_t*>(sX + NS * TN * XR);
  float* sO = reinterpret_cast<float*>(sX + NS * TN * XR + 2 * NS * 8);
  bf12p::Stage* ps = reinterpret_cast<bf12p::Stage*>(sO + TN * SOR);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  uint4 pke = make_uint4(0u, 0u, 0u, 0u);
  int4 pkh = make_int4(0, 0, 0, 0);
  constexpr bool PKON = MW == 8;
  if (PKON && a.pk != nullptr && warp < PW) {



    const uint4* rec = a.pk + ((size_t)blockIdx.x * MW + warp % MW) * 33;

    pke = __ldg(rec + lane);
    pkh = __ldg(reinterpret_cast<const int4*>(rec + 32));
  }
  const int T = a.T;
  int rs, nr, pst, np;
  runs<R>(blockIdx.x, gridDim.x, a.early, a.wl, rs, nr, pst, np);
  const int nu = nr + np;
  const uint32_t sW0 = (uint32_t)__cvta_generic_to_shared(sW), sX0 = (uint32_t)__cvta_generic_to_shared(sX);
  const uint32_t full0 = (uint32_t)__cvta_generic_to_shared(bar), empty0 = full0 + NS * 8;
  HSRP_ST(0);
  for (int i = tid; i < NS * TN * XR / 16; i += blockDim.x) reinterpret_cast<uint4*>(sX)[i] = make_uint4(0, 0, 0, 0);
  if (tid == 0) {
    for (int s = 0; s < NS; ++s) { mbar_init(full0 + s * 8, 1 + 32); mbar_init(empty0 + s * 8, MW); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  if (warp == PW) {
    auto unitp = [&](int i) { return (unsigned)(i < nr ? rs + i : pst + (i - nr)); };
    auto wcopy = [&](unsigned u, int st) {
      mbar_expect_tx(full0 + st * 8, WB);
      bulk_g2s(sW0 + st * WB, a.W.w + (size_t)(u & (KBL - 1)) * a.W.kb_stride + (size_t)(u / KBL) * WB, WB, full0 + st * 8);
    };
    const int nx = T * 8;
    auto xcopy = [&](unsigned u, int st) {
      const __nv_bfloat16* xs = a.X + (size_t)(u & (KBL - 1)) * G_BK;
#pragma unroll
      for (int q = 0; q < TN * 8 / 32; ++q) {
        const int c = lane + 32 * q;
        const int row = c >> 3, seg = c & 7;
        if (c < nx) cp_async16_zfill(sX0 + (st * TN + row) * XR + seg * 16, xs + (size_t)row * K + seg * 8, true);
      }
      asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(full0 + st * 8) : "memory");
    };
    const int pro = nu < NS ? nu : NS;
    const int pre = a.prefill < pro ? a.prefill : pro;
    if (lane == 0)
      for (int i = 0; i < pre; ++i) wcopy(unitp(i), i);
    __syncwarp();
    pdl_wait();




    if (MW == 8) {
      for (int i = 0; i < pro; ++i) {
        if (i >= pre && lane == 0) wcopy(unitp(i), i);
        __syncwarp();
        xcopy(unitp(i), i);
      }
    } else {
      if (lane == 0)
        for (int i = pre; i < pro; ++i) wcopy(unitp(i), i);
      __syncwarp();
      for (int i = 0; i < pro; ++i) xcopy(unitp(i), i);
    }
    int st = 0;
    unsigned par = 0;
    for (int i = NS; i < nu; ++i) {



      mbar_wait(empty0 + st * 8, par);

      {
        const int j = i - RPF_NIF;
        mbar_wait(full0 + (j % NS) * 8, (unsigned)(j / NS) & 1u);
      }




      const unsigned u = unitp(i);
      if (lane == 0) wcopy(u, st);
      __syncwarp();
      xcopy(u, st);
      if (++st == NS) { st = 0; par ^= 1u; }



    }






    return;
  }
  if (warp == PW + 1) {
    if (nr > 0) {
      asm volatile("bar.sync 2, %0;" ::"n"(NCT + 32) : "memory");
      if (lane == 0) {




        __threadfence();

        atomicAdd(a.rctr, (unsigned)(nr * Q));



      }
    }
    return;
  }
  const int g = lane >> 2, t = lane & 3, grp = warp / MW, wq = warp % MW;
  bf12p::Cursor pc1{nullptr, 0, 0, bf12p::NOUNIT, 0u}, pc2{nullptr, 0, 0, bf12p::NOUNIT, 0u};
  if (PKON && a.pk != nullptr) open_pk(R == 64 ? a.W.pt64 : a.W.pt128, pke, pkh, ps->ent[warp], lane, pc1, pc2);
  else open2(R == 64 ? a.W.pt64 : a.W.pt128, wq, rs, nr, pst, np, ps->ent[warp], lane, pc1, pc2);
  pdl_wait();
  if (tid == 0) {
    if (blockIdx.x == 0) {
      const unsigned gn = *(volatile unsigned*)a.rgen + 1u;
      *(volatile unsigned*)a.rgen = gn;
      __threadfence();
    }
    pdl_trigger();
  }
  HSRP_ST(1);









  float acc[NT][4];

  float acc2[NT][4];

#pragma unroll
  for (int j = 0; j < NT; ++j) {
    acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;

    acc2[j][0] = acc2[j][1] = acc2[j][2] = acc2[j][3] = 0.f;

  }
  const uint32_t kreg = bf12::K_BITS;
  const uint8_t* wbase = sW + wq * bf12::FU_BYTES + lane * 16;
  const uint32_t xbase = sX0 + (lane & 7) * XR + (lane >> 3) * 16;
  int st = grp;
  unsigned par = 0;
  bf12p::Cursor pc = pc1;
  for (int s0 = 0; s0 < nu;) {
    const bool r1 = s0 < nr;
    if (s0 == nr) pc = pc2;
    const int u0 = r1 ? rs + s0 : pst + (s0 - nr);
    const int tile = u0 >> 7;
    const int lim = r1 ? nr - 1 : nu - 1;
    const int s1e = s0 + (KBL - 1 - (u0 & (KBL - 1)));
    const int s1 = s1e < lim ? s1e : lim;
    const int n = tile * R + wq * 16 + g;
    const int e0a = __ldg(a.W.e0 + n), e0b = __ldg(a.W.e0 + n + 8);
    for (int i = s0 + (G == 1 ? 0 : ((grp - s0) % G + G) % G); i <= s1; i += G) {



      mbar_wait(full0 + st * 8, par);






      uint32_t r[4][4];
      {
        const uint4* p = reinterpret_cast<const uint4*>(wbase + st * WB);
        const uint4 v0 = p[0], v1 = p[32], v2 = p[64];
        bf12::decode_frag(v0.x, v0.y, v0.z, kreg, r[0]);
        bf12::decode_frag(v0.w, v1.x, v1.y, kreg, r[1]);
        bf12::decode_frag(v1.z, v1.w, v2.x, kreg, r[2]);
        bf12::decode_frag(v2.y, v2.z, v2.w, kreg, r[3]);
      }
      const uint32_t xa = xbase + st * (TN * XR);
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        uint32_t b0, b1, b2, b3;
        ldsm_x4(xa + j * 8 * XR, b0, b1, b2, b3);
        mma_bf16_16816(acc[j], r[0][0], r[0][1], r[0][2], r[0][3], b0, b1);

        mma_bf16_16816(acc2[j], r[1][0], r[1][1], r[1][2], r[1][3], b2, b3);



        ldsm_x4(xa + j * 8 * XR + 64, b0, b1, b2, b3);
        mma_bf16_16816(acc[j], r[2][0], r[2][1], r[2][2], r[2][3], b0, b1);

        mma_bf16_16816(acc2[j], r[3][0], r[3][1], r[3][2], r[3][3], b2, b3);



      }
      {
        const int u = u0 + (i - s0);
        if (pc.nu <= u) {
          auto xat = [&](int tk, int kk) {
            return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(sX + (size_t)st * TN * XR + tk * XR + kk * 2));
          };
          bf12p::correct<NT>(acc, pc, u, lane, xat);
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(empty0 + st * 8);
      st += G;
      if (st >= NS) { st -= NS; par ^= 1u; }



    }



    {
      const float sa = bf12::row_scale(e0a), sb = bf12::row_scale(e0b);






      const int rl = wq * 16 + g;
#pragma unroll
      for (int pass = G - 1; pass >= 0; --pass) {
        if (grp == pass) {
#pragma unroll
          for (int j = 0; j < NT; ++j) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const int tl = j * 8 + 2 * t + h;

              const float va = (acc[j][h] + acc2[j][h]) * sa, vb = (acc[j][2 + h] + acc2[j][2 + h]) * sb;



              if (pass == G - 1) { sO[tl * SOR + rl] = va; sO[tl * SOR + rl + 8] = vb; }
              else { sO[tl * SOR + rl] += va; sO[tl * SOR + rl + 8] += vb; }
            }
          }
        }
        asm volatile("bar.sync 1, %0;" ::"n"(NCT) : "memory");
      }
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;

        acc2[j][0] = acc2[j][1] = acc2[j][2] = acc2[j][3] = 0.f;

      }
      const int ctid = tid;
      for (int idx = ctid; idx < T * (R / 4); idx += NCT) {
        const int tl = idx / (R / 4), r4 = idx % (R / 4);
        red_add_v4(a.Y + (size_t)tl * N + tile * R + r4 * 4, *reinterpret_cast<const float4*>(sO + tl * SOR + r4 * 4));
      }
      asm volatile("bar.sync 1, %0;" ::"n"(NCT) : "memory");
    }
    if (s1 + 1 == nr) {
      HSRP_ST(2);
      asm volatile("bar.arrive 2, %0;" ::"n"(NCT + 32) : "memory");
    }



    s0 = s1 + 1;
  }
  HSRP_ST(4);






}

#define HS_RP_NS {{0, 0, 0}, {0, 0, 0}}


#define HS_RP_CAP 4

inline int ns_sel[2][3] = HS_RP_NS;
inline int per_sm_cap = HS_RP_CAP;



inline int late_w = HS_RP_LATEW; inline int o3 = 72;

#define HS_RP_LATEW16 1024

inline int late_w16 = HS_RP_LATEW16;

#define HS_RP_G 1

inline int groups4 = HS_RP_G;

#define HS_RP_NS8 4

inline int ns8 = HS_RP_NS8;
struct Geom {
  int nt, mw, ns, gr, ctas, E, wl;
  size_t smem;
};
inline Geom geom(int T, int nsm, int ob1_smem) {
  Geom q;
  const int nt = T <= 8 ? 1 : T <= 16 ? 2 : 4, mw = T <= 16 ? 4 : 8;
  const int ns = mw == 8 ? ns8 : TS, gr = mw == 4 && (groups4 == 2 || (groups4 == 1 && nt == 1)) ? 2 : 1;
  const size_t smem = (size_t)ns * (mw / 4 * 4 * bf12::FU_BYTES + 8 * nt * G_PAD * 2) + 2 * ns * 8 +
                      (size_t)8 * nt * (16 * mw + 4) * 4 + sizeof(bf12p::Stage);
  int per_sm = (int)((227 * 1024) / (smem + 1024));
  if (per_sm > per_sm_cap) per_sm = per_sm_cap;
  if (per_sm < 1) per_sm = 1;
  const int ctas = nsm * per_sm;
  const int early_slots = ob1_smem > 0 ? (233472 - (ob1_smem + 1024)) / ((int)smem + 1024) : per_sm;
  const int E = early_slots >= 0 && early_slots < per_sm ? 128 * early_slots + (nsm - 128) * per_sm : ctas;
  q.nt = nt; q.mw = mw; q.ns = ns; q.gr = gr; q.ctas = ctas; q.E = E; q.wl = T > 16 ? late_w : late_w16; q.smem = smem;  if (mw == 8 && o3 > 0 && ctas > 2 * o3) { const int e8 = std::min(std::max(0, (nsm - 128) * per_sm), ctas - 2 * o3); q.E = e8; q.wl = -o3; }
  return q;
}
inline bool launch(const Bf12W& W, const __nv_bfloat16* X, float* Y, int T, int nsm, unsigned* rgen, unsigned* rctr,
                   cudaStream_t stream, int prefill = 64, bool full = false, int ob1_smem = 0, const uint4* pk = nullptr) {
  if (T < 1 || T > 32) return false;
  (void)full;
  const Geom q = geom(T, nsm, ob1_smem);
  const int nt = q.nt, mw = q.mw, ns = q.ns, gr = q.gr, ctas = q.ctas, E = q.E;
  const size_t smem = q.smem;
  Args a{W, X, Y, T, rgen, rctr, prefill, E, q.wl, pk};
#define HS_RP_CASE(NTV, MWV, NSV, GV) \
  if (nt == NTV && mw == MWV && ns == NSV && gr == GV) { \
    static size_t at = 0; \
    if (at < smem) { \
      cudaFuncSetAttribute(rp_rr_kernel<NTV, MWV, NSV, GV>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem); \
      cudaFuncSetAttribute(rp_rr_kernel<NTV, MWV, NSV, GV>, cudaFuncAttributePreferredSharedMemoryCarveout, 100); \
      at = smem; \
    } \
    launch_pdl(rp_rr_kernel<NTV, MWV, NSV, GV>, dim3(ctas), dim3(32 * (GV * MWV + 2)), smem, stream, a); \
  }
  HS_RP_CASE(1, 4, TS, 1) HS_RP_CASE(2, 4, TS, 1) HS_RP_CASE(1, 4, TS, 2) HS_RP_CASE(2, 4, TS, 2) HS_RP_CASE(4, 8, 4, 1)
  HS_RP_CASE(4, 8, 6, 1)
#undef HS_RP_CASE
  return true;
}
constexpr int PK_REC = 33;
template <int MW>
__global__ void pk_kernel(bf12p::Table t, int C, int E, int wl, uint4* out) {
  constexpr int R = 16 * MW;
  const int c = blockIdx.x, wq = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int rs, nr, pst, np;
  runs<R>(c, C, E, wl, rs, nr, pst, np);
  const int* o = t.off + (size_t)wq * (t.units + 1);
  const int b1 = nr > 0 ? o[rs] : 0, n1 = nr > 0 ? o[rs + nr] - b1 : 0;
  const int b2 = np > 0 ? o[pst] : 0, n2 = np > 0 ? o[pst + np] - b2 : 0;
  const int o2 = n1 <= bf12p::MAXW ? n1 : 0;
  uint4* rec = out + ((size_t)c * MW + wq) * PK_REC;
  unsigned long long* e = reinterpret_cast<unsigned long long*>(rec);
  for (int i = lane; i < bf12p::MAXW; i += 32) {
    unsigned long long v = 0ull;
    if (n1 <= bf12p::MAXW && i < n1) v = t.ent[b1 + i];
    else if (o2 + n2 <= bf12p::MAXW && i >= o2 && i < o2 + n2) v = t.ent[b2 + (i - o2)];
    e[i] = v;
  }



  if (lane == 0) reinterpret_cast<int4*>(rec + 32)[0] = make_int4(n1, n2, b1, b2);

}
}

namespace hs_rt {
using namespace dl;



__device__ __forceinline__ unsigned long long gt() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}



#define HSRT_ST(k) do {} while (0)

__global__ void __cluster_dims__(CL, 1, 1) __launch_bounds__(128)
route_rr_kernel(float* lg, float* pp, int ldp, const float* __restrict__ bias, float multiplier, float route_scale, float eps,
                const int* __restrict__ local_start, const float* __restrict__ wexp, int* ids, int* lids, float* tw,
                __nv_bfloat16* xmoe, const unsigned* rgen, const unsigned* rctr, unsigned long long* rw, unsigned* claim) {
  __shared__ float red[8], sb[256], ssc[256];
  __shared__ float part[1];
  const size_t t = blockIdx.x / CL;
  const int rank = blockIdx.x % CL, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int c = rank * 512 + tid * 4;
  pdl_trigger();
  HSRT_ST(0);
  const float4 wx = *reinterpret_cast<const float4*>(wexp + c);
  if (rank == 0) {
    const float b0 = bias[tid], b1 = bias[tid + 128];
    const int ls = *local_start;
    const unsigned gen = *(volatile const unsigned*)rgen;
    if (tid == 0) {
      const unsigned target = 1024u * gen;
      unsigned v;
      asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(rctr) : "memory");
      while ((int)(v - target) < 0) {
        __nanosleep(256);
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(rctr) : "memory");
      }
    }
    __syncthreads();
    HSRT_ST(1);
    float* row = lg + t * ldp;
    float hv[2], lv[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];" : "=f"(hv[k]) : "l"(row + tid + 128 * k));
      asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];" : "=f"(lv[k]) : "l"(row + 256 + tid + 128 * k));
    }
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int e = tid + 128 * k;
      const float logit = hv[k] + lv[k];
      row[e] = 0.f; row[256 + e] = 0.f;
      const float sc = 1.0f / (1.0f + expf(-logit * multiplier));
      ssc[e] = sc;
      sb[e] = sc + (k ? b1 : b0);
    }
    __syncthreads();
    if (warp == 0) {
      float v[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = sb[lane + 32 * i];
      int sel[8];
      float tsum = 0.f;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        float bv = v[0]; int bi = 0;
#pragma unroll
        for (int i = 1; i < 8; ++i) if (v[i] > bv) { bv = v[i]; bi = i; }
        int bidx = lane + 32 * bi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
          const int oi = __shfl_xor_sync(0xffffffffu, bidx, o);
          if (ov > bv || (ov == bv && oi < bidx)) { bv = ov; bidx = oi; }
        }
        sel[k] = bidx;
        if ((bidx & 31) == lane) {
#pragma unroll
          for (int i = 0; i < 8; ++i) if (i == (bidx >> 5)) v[i] = -INFINITY;
        }
        tsum += ssc[bidx];
      }
      if (lane < 8) {
        int my = sel[0];
#pragma unroll
        for (int k = 1; k < 8; ++k) if (lane == k) my = sel[k];
        const int d = (my - ls) & 255;
        const int ld = d < 32 ? d : -1;
        const float wv = ssc[my] / (tsum + eps) * route_scale;
        ids[t * 8 + lane] = my;
        lids[t * 8 + lane] = ld;
        tw[t * 8 + lane] = wv;



        const unsigned long long word = (unsigned long long)__float_as_uint(wv) |
                                        ((unsigned long long)(((unsigned)ld & 0xFFu) | (gen << 8)) << 32);
        asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" :: "l"(rw + t * 8 + lane), "l"(word) : "memory");
      }
    }
    HSRT_ST(2);
  }
  pdl_wait();
  HSRT_ST(3);




  if (claim && blockIdx.x == 0 && tid == 0) *(volatile unsigned*)claim = 0u;

  float* prow = pp + t * ldp;
  const float4 pv = *reinterpret_cast<const float4*>(prow + c);
  *reinterpret_cast<float4*>(prow + c) = make_float4(0.f, 0.f, 0.f, 0.f);
  float ss = pv.x * pv.x + pv.y * pv.y + pv.z * pv.z + pv.w * pv.w;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  if (tid == 0) part[0] = red[0] + red[1] + red[2] + red[3];
  cgx::cluster_group cl = cgx::this_cluster();
  cl.sync();
  float tot = 0.f;
#pragma unroll
  for (int r = 0; r < CL; ++r) tot += *cl.map_shared_rank(&part[0], r);
  const float rr = rsqrtf(tot * (1.0f / 4096) + 1e-5f);
  __nv_bfloat162* xp = reinterpret_cast<__nv_bfloat162*>(xmoe + t * 4096 + c);
  xp[0] = __floats2bfloat162_rn(pv.x * rr * wx.x, pv.y * rr * wx.y);
  xp[1] = __floats2bfloat162_rn(pv.z * rr * wx.z, pv.w * rr * wx.w);
  cl.sync();
  HSRT_ST(4);
}

struct RtLin { const float4* part; const float* a; const float* s; const float* al; const float* be; float* s1; }; template <class A> __device__ __forceinline__ const A& lin1(const A& x) { return x; } template <bool LIN = false, class... LX> __global__ void __launch_bounds__(160)
rt2_kernel(float* lg, float* pp, int ldp, const float* __restrict__ bias, float multiplier, float route_scale, float eps,
                const int* __restrict__ local_start, const float* __restrict__ wexp, int* ids, int* lids, float* tw,
                __nv_bfloat16* xmoe, const unsigned* rgen, const unsigned* rctr, unsigned long long* rw, unsigned long long* rsp, LX... lx) {
  __shared__ float red[8], sb[256], ssc[256];
  const size_t t = blockIdx.x / CL;
  const int rank = blockIdx.x % CL, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const bool act = tid < 128;
  const int c = rank * 512 + (act ? tid : 0) * 4;
  pdl_trigger();
  HSRT_ST(0);
  const float4 wx = *reinterpret_cast<const float4*>(wexp + c);
  const unsigned gen_ = *(volatile const unsigned*)rgen; float4 lq = make_float4(0.f, 0.f, 0.f, 0.f); float lra = 0.f, lrs = 1.f; if constexpr (LIN) { if (act) lq = __ldcg(lin1(lx...).part + t * 128 + tid); } auto lin_red = [&]() { float4 v = lq; for (int o = 16; o > 0; o >>= 1) { v.x += __shfl_xor_sync(0xffffffffu, v.x, o); v.y += __shfl_xor_sync(0xffffffffu, v.y, o); v.z += __shfl_xor_sync(0xffffffffu, v.z, o); v.w += __shfl_xor_sync(0xffffffffu, v.w, o); } if (lane == 0 && act) { sb[4 * warp] = v.x; sb[4 * warp + 1] = v.y; sb[4 * warp + 2] = v.z; sb[4 * warp + 3] = v.w; } __syncthreads(); g_bn::bn_finish(g_bn::Part{(sb[0] + sb[4]) + (sb[8] + sb[12]), (sb[1] + sb[5]) + (sb[9] + sb[13]), (sb[2] + sb[6]) + (sb[10] + sb[14]), (sb[3] + sb[7]) + (sb[11] + sb[15])}, lra, lrs); __syncthreads(); };
  if (rank == 0) {
    const float b0 = act ? bias[tid] : 0.f, b1 = act ? bias[tid + 128] : 0.f;
    const int ls = *local_start;
    const unsigned gen = *(volatile const unsigned*)rgen;
    if (tid == 0) {
      const unsigned target = 1024u * gen;
      unsigned v;
      asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(rctr) : "memory");
      while ((int)(v - target) < 0) {
        __nanosleep(256);
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(rctr) : "memory");
      }
    }
    __syncthreads();
    HSRT_ST(1);
    float* row = lg + t * ldp;
    float hv[2] = {0.f, 0.f}, lv[2] = {0.f, 0.f}; float hv2[2] = {0.f, 0.f}, lv2[2] = {0.f, 0.f}; float* const rowv = lg + (gridDim.x / CL + t) * ldp;
#pragma unroll
    for (int k = 0; k < 2; ++k) if (act) {
      asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];" : "=f"(hv[k]) : "l"(row + tid + 128 * k));
      asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];" : "=f"(lv[k]) : "l"(row + 256 + tid + 128 * k)); if constexpr (LIN) { asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];" : "=f"(hv2[k]) : "l"(rowv + tid + 128 * k)); asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];" : "=f"(lv2[k]) : "l"(rowv + 256 + tid + 128 * k)); }
    } if constexpr (LIN) lin_red();
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int e = tid + 128 * k;
      if (!act) break;
      const float logit = LIN ? lrs * ((hv[k] + lv[k]) + lra * (hv2[k] + lv2[k])) : hv[k] + lv[k];
      row[e] = 0.f; row[256 + e] = 0.f; if constexpr (LIN) { rowv[e] = 0.f; rowv[256 + e] = 0.f; }
      const float sc = 1.0f / (1.0f + expf(-logit * multiplier));
      ssc[e] = sc;
      sb[e] = sc + (k ? b1 : b0);
    }
    __syncthreads();
    if (warp == 0) {
      float v[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = sb[lane + 32 * i];
      int sel[8];
      float tsum = 0.f;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        float bv = v[0]; int bi = 0;
#pragma unroll
        for (int i = 1; i < 8; ++i) if (v[i] > bv) { bv = v[i]; bi = i; }

        const unsigned u_ = __float_as_uint(bv), key = (u_ & 0x80000000u) ? ~u_ : (u_ | 0x80000000u);
        const unsigned kmax = __reduce_max_sync(0xffffffffu, key);
        const int bidx = (int)__reduce_min_sync(0xffffffffu, key == kmax ? (unsigned)(lane + 32 * bi) : 0x7fffffffu);
        sel[k] = bidx;
        {
          const int hl = (bidx & 31) == lane ? (bidx >> 5) : -1;
#pragma unroll
          for (int i = 0; i < 8; ++i) v[i] = i == hl ? -INFINITY : v[i];
        }
        tsum += ssc[bidx];
      }
      if (lane < 8) {
        int my = sel[0];
#pragma unroll
        for (int k = 1; k < 8; ++k) if (lane == k) my = sel[k];
        const int d = (my - ls) & 255;
        const int ld = d < 32 ? d : -1;
        const float wv = ssc[my] / (tsum + eps) * route_scale;
        ids[t * 8 + lane] = my;
        lids[t * 8 + lane] = ld;
        tw[t * 8 + lane] = wv;



        const unsigned long long word = (unsigned long long)__float_as_uint(wv) |
                                        ((unsigned long long)(((unsigned)ld & 0xFFu) | (gen << 8)) << 32);
        asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" :: "l"(rw + t * 8 + lane), "l"(word) : "memory");
      }
    }
    HSRT_ST(2);
  }
  if constexpr (LIN) { if (rank != 0) { const RtLin L_ = lin1(lx...); const float4* const lpart = L_.part; const float* const la = L_.a; const float* const ls = L_.s; const float* const lal = L_.al; const float* const lbe = L_.be; float* const ls1 = L_.s1; (void)lpart; lin_red(); const int cb = act ? 1024 * rank + 8 * tid : rank <= 4 ? 256 * (rank - 1) + 8 * lane : -1; if (cb >= 0) { const size_t o = t * 8192 + cb; const float4 s0 = *reinterpret_cast<const float4*>(ls + o), s1_ = *reinterpret_cast<const float4*>(ls + o + 4); const float4 a0 = __ldcg(reinterpret_cast<const float4*>(la + o)), a1 = __ldcg(reinterpret_cast<const float4*>(la + o + 4)); const float4 l0 = *reinterpret_cast<const float4*>(lal + cb), l1 = *reinterpret_cast<const float4*>(lal + cb + 4); const float4 b0 = *reinterpret_cast<const float4*>(lbe + cb), b1_ = *reinterpret_cast<const float4*>(lbe + cb + 4); const float4 r0 = make_float4(g_bn::bn_stream(s0.x, a0.x, l0.x, b0.x, lra), g_bn::bn_stream(s0.y, a0.y, l0.y, b0.y, lra), g_bn::bn_stream(s0.z, a0.z, l0.z, b0.z, lra), g_bn::bn_stream(s0.w, a0.w, l0.w, b0.w, lra)); const float4 r1 = make_float4(g_bn::bn_stream(s1_.x, a1.x, l1.x, b1_.x, lra), g_bn::bn_stream(s1_.y, a1.y, l1.y, b1_.y, lra), g_bn::bn_stream(s1_.z, a1.z, l1.z, b1_.z, lra), g_bn::bn_stream(s1_.w, a1.w, l1.w, b1_.w, lra)); *reinterpret_cast<float4*>(ls1 + o) = r0; *reinterpret_cast<float4*>(ls1 + o + 4) = r1; } } } pdl_wait();
  HSRT_ST(3);
  float* prow = pp + t * ldp;
  float4 pv = act ? *reinterpret_cast<const float4*>(prow + c) : make_float4(0.f, 0.f, 0.f, 0.f);
  if (act) *reinterpret_cast<float4*>(prow + c) = make_float4(0.f, 0.f, 0.f, 0.f); if constexpr (LIN) { float* const prow2 = pp + (gridDim.x / CL + t) * ldp; const float4 pw = act ? *reinterpret_cast<const float4*>(prow2 + c) : make_float4(0.f, 0.f, 0.f, 0.f); if (act) *reinterpret_cast<float4*>(prow2 + c) = make_float4(0.f, 0.f, 0.f, 0.f); pv.x = lrs * (pv.x + lra * pw.x); pv.y = lrs * (pv.y + lra * pw.y); pv.z = lrs * (pv.z + lra * pw.z); pv.w = lrs * (pv.w + lra * pw.w); }
  float ss = pv.x * pv.x + pv.y * pv.y + pv.z * pv.z + pv.w * pv.w;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if (lane == 0 && act) red[warp] = ss;
  if (act) {
    __nv_bfloat162* xp = reinterpret_cast<__nv_bfloat162*>(xmoe + t * 4096 + c);
    xp[0] = __floats2bfloat162_rn(pv.x * wx.x, pv.y * wx.y);
    xp[1] = __floats2bfloat162_rn(pv.z * wx.z, pv.w * wx.w);
  }
  __syncthreads();






  if (tid == 0) {
    const float part = red[0] + red[1] + red[2] + red[3];
    const unsigned long long w = ((unsigned long long)gen_ << 32) | __float_as_uint(part);
    asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" :: "l"(rsp + t * CL + rank), "l"(w) : "memory");
  }
  HSRT_ST(4);
}
}




namespace g_ub2 {
using namespace g_ob1;
constexpr int KU = 4096, KBU = KU / BK;
constexpr int SL = 8;
constexpr int NFS = 1024;
constexpr int ZC = (N - NFS) / NTILE;
struct Params {
  const void* w;
  const __nv_bfloat16* y;
  const float* s1;
  const float* wpost;
  const float* al;
  const float* be;
  const float* wnext;
  float* s2;
  __nv_bfloat16* hid;
  float* zr; int zrn;
  unsigned long long* part;
  unsigned* gen;
  unsigned long long* stamps;
  int T;
  const __nv_bfloat16* yr;
  const float* cw;
  const float* ss;
  const __nv_bfloat16* post_exp;
  alignas(64) CUtensorMap xmap;
};
template <int NT, int CL, int TS, bool SM, bool WD = false, bool SPL = false>
constexpr size_t smem_bytes() {
  return (size_t)TS * ((WD ? 2 : 1) * 64 * BK * 2 + 8 * NT * xrb<NT>()) + 2 * TS * 8 + 32 + (size_t)8 * NT * 68 * 4 +
         (SPL ? (size_t)8 * NT * 8 : 0) +
         (CL > 1 ? (size_t)(CL - 1) * 8 * NT * 16 : 0) + (SM ? (size_t)(CL - 1) * 8 * NT * 64 * 4 : 0) +
         (WD ? (size_t)8 * NT * (132 + 64) * 4 : 0);
}
template <int NT, int CL, int TS, bool SM, bool WD = false, bool SPL = false, bool CMB = false>
__global__ void __launch_bounds__(NTHR, SM ? 2 : 1) u_b2_kernel(const __grid_constant__ Params p) {
  constexpr int TN = 8 * NT, WB = 64 * BK * 2, XR = xrb<NT>(), NG = NTILE / CL, GPL = (NG + 31) / 32;
  constexpr bool XT = xt_on<NT>();
  constexpr int WBS = WD ? 2 * WB : WB;
  constexpr int KBC = SM ? KBU / SL : WD ? KBU / 2 : KBU;
  static_assert(!SM || (CL == SL && NT == 1 && TS == KBC), "mode S: one tile per cluster of 8, T <= 8, all stages");
  static_assert(!WD || (CL == 2 && !SM), "mode W: the cluster of 2 is the tile's two k-halves");
  static_assert(!SPL || (CL == 2 && NT >= 2 && !SM), "split exchange: a pair, two token halves");
  static_assert(NG % 32 == 0 || NG < 32, "groups per lane");
  static_assert(TS % 2 == 0, "even ring: each group owns every other stage (empty count 4)");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sW = smem;
  uint8_t* sX = smem + TS * WBS;
  uint8_t* sB = sX + TS * TN * XR;
  float* sO = (float*)(sB + 2 * TS * 8 + 32);
  float4* slots = (float4*)(sO + TN * 68);
  float* tslots = (float*)(slots + (CL > 1 ? (CL - 1) * TN : 0));
  float* sO2 = tslots + (SM ? (CL - 1) * TN * 64 : 0);
  float* recv = sO2 + (WD ? TN * 132 : 0);
  float2* stat = (float2*)(recv + (WD ? TN * 64 : 0));
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, T = p.T;
  unsigned rank = 0;
  if (CL > 1) asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  const int tile = SM ? blockIdx.x / SL : WD ? (blockIdx.x / 2) * 2 + (int)rank : blockIdx.x;
  const int wt0 = WD ? (blockIdx.x / 2) * 2 : tile;
  const int ks0 = (SM || WD) ? (int)rank * KBC : 0;
  const int n0 = tile * 64;
  const uint32_t sW0 = smem_u32(sW), sX0 = smem_u32(sX), full0 = smem_u32(sB), empty0 = full0 + TS * 8;
  const uint32_t pbar = full0 + 2 * TS * 8, rbar = pbar + 8, sbar = pbar + 16;
  constexpr bool cmb = SM && CMB;
  if (XT && (sX0 & 1023u)) __trap();
  unsigned long long* stp = p.stamps ? p.stamps + blockIdx.x * 8 : nullptr;
  if (stp && tid == 0) stp[0] = gtime();
  for (int i = tid; i < TS * TN * XR / 16; i += NTHR) ((uint4*)sX)[i] = make_uint4(0, 0, 0, 0);
  if (tid == 0) {
    for (int s = 0; s < TS; ++s) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(full0 + s * 8), "r"((G_XBULK || XT || cmb) ? 1 : 1 + 32));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(empty0 + s * 8), "r"(WD ? 8 : 4));
    }
    if (WD) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(rbar));
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(rbar), "r"((unsigned)(T * 256)) : "memory");
    }
    if (SPL) {
      unsigned n = 0;
      for (int t = 0; t < T; ++t) n += ((t >> 3) & 1) != (int)rank;
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(sbar));
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(sbar), "r"(n * 8) : "memory");
    }
    if (CL > 1 && rank == 0) {
      const unsigned bytes = (unsigned)((CL - 1) * T * 16 + (SM ? (CL - 1) * T * 64 * 4 : 0));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(pbar));
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(pbar), "r"(bytes) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  if (CL > 1) asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;");
  if (warp == NCW) {
    const uint8_t* wbase = (const uint8_t*)p.w + ((size_t)wt0 * KBU + ks0) * WB;
    const unsigned stage_tx = WBS + (cmb ? 0 : XT ? TN * 128 : G_XBULK ? T * 128 : 0);
    auto wcopy = [&](int i, int stg) {
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(full0 + stg * 8), "r"(stage_tx) : "memory");
#pragma unroll
      for (int q = 0; q < WBS / WB; ++q)
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     :: "r"(sW0 + stg * WBS + q * WB), "l"(wbase + ((size_t)q * KBU + i) * WB), "r"(WB), "r"(full0 + stg * 8) : "memory");
    };
    auto xcopy = [&](int i, int stg) {
      const int kb = ks0 + i;
      if constexpr (XT) {
        if (lane == 0) g_tma::load_x(sX0 + stg * TN * XR, &p.xmap, kb * BK, 0, full0 + stg * 8);
        return;
      }
      if (G_XBULK) {
        if (lane < T)
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 128, [%2];"
                       :: "r"(sX0 + (stg * TN + lane) * XR), "l"(p.y + (size_t)lane * KU + kb * BK), "r"(full0 + stg * 8) : "memory");
        return;
      }
      for (int c = lane; c < TN * 8; c += 32) {
        const int row = c >> 3, seg = c & 7;
        const bool v = row < T;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(sX0 + (stg * TN + row) * XR + seg * 16),
                        "l"(p.y + (size_t)(v ? row : 0) * KU + kb * BK + seg * 8), "r"(v ? 16 : 0));
      }
      asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(full0 + stg * 8) : "memory");
    };
    if (lane == 0)
      for (int i = 0; i < TS; ++i) wcopy(i, i);
    __syncwarp();
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if (!cmb)
      for (int i = 0; i < TS; ++i) xcopy(i, i);
    for (int i = TS; i < KBC; ++i) {
      const int stg = i % TS;
      mbar_wait(empty0 + stg * 8, ((i / TS) - 1) & 1);
      if (lane == 0) wcopy(i, stg);
      __syncwarp();
      xcopy(i, stg);
    }
    if (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    return;
  }
  if (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");



  const unsigned expected = g_bn::bn_ld_gen(p.gen) + 1;

  const int cc = n0 + 2 * lane;
  float2 wpv = make_float2(0.f, 0.f), alv = wpv, bev = wpv, wnv = wpv, s1v[NT];
  const bool own_tile = !SM || rank == 0;
  if (own_tile) {
    wpv = *(const float2*)(p.wpost + cc); alv = *(const float2*)(p.al + cc);
    bev = *(const float2*)(p.be + cc); wnv = *(const float2*)(p.wnext + cc);
  }
#pragma unroll
  for (int i = 0; i < NT; ++i) {
    const int t = warp + 8 * i;
    s1v[i] = own_tile && t < T ? *(const float2*)(p.s1 + (size_t)t * N + cc) : make_float2(0.f, 0.f);
  }
  float zs[2] = {0.f, 0.f}, za[2] = {0.f, 0.f}, zw[2] = {0.f, 0.f}, zC = 0.f;
  if (SM) {
    const int t = warp;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int c = lane + 32 * h;
      if (c < ZC && t < T) {
        const int col = NFS + blockIdx.x * ZC + c;
        za[h] = p.al[col]; zw[h] = p.wnext[col];
        zs[h] = za[h] * p.s1[(size_t)t * N + col];
        zC += zs[h] * zs[h];
      }
    }
    zC = warp_sum(zC);
  }
  float pg[2][8];
  if constexpr (cmb) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint4 u = *(const uint4*)(p.post_exp + ks0 * BK + (lane + 32 * h) * 8);
      const __nv_bfloat162* b = (const __nv_bfloat162*)&u;
#pragma unroll
      for (int q = 0; q < 4; ++q) { const float2 f = __bfloat1622float2(b[q]); pg[h][2 * q] = 1.f + f.x; pg[h][2 * q + 1] = 1.f + f.y; }
    }
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (stp && tid == 0) stp[1] = gtime();
  if constexpr (cmb) {
    const int t = warp;
    if (t < T) {
      const int j4 = lane >> 2;
      const float4 sq = *(const float4*)(p.ss + ((size_t)t * 8 + j4) * 16 + (lane & 3) * 4);
      const float cwv = p.cw[t * 8 + j4];
      float sum = (sq.x + sq.y) + (sq.z + sq.w);
      sum += __shfl_xor_sync(0xffffffffu, sum, 1);
      sum += __shfl_xor_sync(0xffffffffu, sum, 2);
      const float cme = cwv != 0.f ? cwv * rsqrtf(sum * (1.0f / KU) + 1e-8f) : 0.f;
      float c[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) c[j] = __shfl_sync(0xffffffffu, cme, 4 * j);
#pragma unroll 1
      for (int h = 0; h < 2; ++h) {
        uint4 yv[8];
#pragma unroll
        for (int j = 0; j < 8; ++j)
          yv[j] = c[j] != 0.f ? *(const uint4*)(p.yr + ((size_t)t * 8 + j) * KU + ks0 * BK + (lane + 32 * h) * 8) : make_uint4(0, 0, 0, 0);
        float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          if (c[j] == 0.f) continue;
          const __nv_bfloat162* b = (const __nv_bfloat162*)&yv[j];
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const float2 f = __bfloat1622float2(b[q]);
            a[2 * q] += c[j] * f.x; a[2 * q + 1] += c[j] * f.y;
          }
        }
        __nv_bfloat162 o[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) o[q] = __floats2bfloat162_rn(a[2 * q] * pg[h][2 * q], a[2 * q + 1] * pg[h][2 * q + 1]);
        const int gk = lane + 32 * h;
        if constexpr (XT) *(uint4*)(sX + (gk >> 3) * TN * XR + t * 128 + (((gk & 7) ^ (t & 7)) << 4)) = *(const uint4*)o;
        else *(uint4*)(sX + ((gk >> 3) * TN + t) * XR + (gk & 7) * 16) = *(const uint4*)o;
      }
    }
    asm volatile("bar.sync 1, %0;" :: "n"(NCT) : "memory");
  }
  if (p.zr) {
    float4* z = (float4*)p.zr;
    for (int i = blockIdx.x * NCT + tid; i < T * p.zrn / 4; i += gridDim.x * NCT) z[i] = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  const int g = lane >> 2, t4 = lane & 3, grp = warp >> 2;
  float acc[NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
  const int arow = (warp & 3) * 16 + (lane & 15);
  for (int i = 0; i < KBC; ++i) {
    const int stg = i % TS;
    if (!WD && ((i % TS) & 1) != grp) continue;
    mbar_wait(full0 + stg * 8, (i / TS) & 1);
    const uint32_t wst = sW0 + stg * WBS + (WD ? grp * WB : 0) + arow * 128;
#pragma unroll
    for (int kp = 0; kp < 2; ++kp) {
      uint32_t a[2][4];
      const int c0 = kp * 4 + (lane >> 4);
      ldsm_x4(wst + ((c0 ^ (arow & 7)) << 4), a[0][0], a[0][1], a[0][2], a[0][3]);
      ldsm_x4(wst + (((c0 + 2) ^ (arow & 7)) << 4), a[1][0], a[1][1], a[1][2], a[1][3]);
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        uint32_t b0, b1, b2, b3;
        if constexpr (XT) ldsm_x4(g_tma::xaddr(sX0 + stg * TN * XR, j * 8 + (lane & 7), kp * 4 + (lane >> 3)), b0, b1, b2, b3);
        else ldsm_x4(sX0 + (stg * TN + j * 8 + (lane & 7)) * XR + (kp * 32 + (lane >> 3) * 8) * 2, b0, b1, b2, b3);
        mma(acc[j], a[0][0], a[0][1], a[0][2], a[0][3], b0, b1);
        mma(acc[j], a[1][0], a[1][1], a[1][2], a[1][3], b2, b3);
      }
    }
    __syncwarp();
    if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(empty0 + stg * 8) : "memory");
  }
  if constexpr (WD) {
    const int rl = grp * 64 + (warp & 3) * 16 + g;
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int tl = j * 8 + 2 * t4 + hh;
        sO2[tl * 132 + rl] = acc[j][hh]; sO2[tl * 132 + rl + 8] = acc[j][2 + hh];
      }
    asm volatile("bar.sync 1, %0;" :: "n"(NCT) : "memory");
    const unsigned pr = rank ^ 1u;
    uint32_t rb;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(rbar), "r"(pr));
    for (int e = tid; e < T * 16; e += NCT) {
      const float4 v = *(const float4*)(sO2 + (e >> 4) * 132 + 64 * pr + (e & 15) * 4);
      uint32_t ra;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(smem_u32(recv + (e >> 4) * 64 + (e & 15) * 4)), "r"(pr));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rb) : "memory");
    }

    mbar_wait(rbar, 0);

    for (int e = tid; e < T * 64; e += NCT) {
      const int t = e >> 6, c = e & 63;
      const float mine = sO2[t * 132 + 64 * rank + c], peer = recv[t * 64 + c];
      sO[t * 68 + c] = rank == 0 ? mine + peer : peer + mine;
    }
    asm volatile("bar.sync 1, %0;" :: "n"(NCT) : "memory");
  } else {
    const int rl = (warp & 3) * 16 + g;
    for (int pass = 1; pass >= 0; --pass) {
      if (grp == pass) {
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int tl = j * 8 + 2 * t4 + hh;
            if (pass) { sO[tl * 68 + rl] = acc[j][hh]; sO[tl * 68 + rl + 8] = acc[j][2 + hh]; }
            else { sO[tl * 68 + rl] += acc[j][hh]; sO[tl * 68 + rl + 8] += acc[j][2 + hh]; }
          }
      }
      asm volatile("bar.sync 1, %0;" :: "n"(NCT) : "memory");
    }
  }
  if (stp && tid == 0) stp[2] = gtime();
  if (SM && rank != 0) {
    uint32_t rb;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(pbar), "r"(0));
    for (int e = tid; e < T * 16; e += NCT) {
      const float4 v = *(const float4*)(sO + (e >> 4) * 68 + (e & 15) * 4);
      uint32_t ra;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(smem_u32(tslots + ((rank - 1) * T + (e >> 4)) * 64 + (e & 15) * 4)), "r"(0));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rb) : "memory");
    }
    if (lane == 0 && warp < T) {
      uint32_t ra;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(smem_u32(slots + (rank - 1) * T + warp)), "r"(0));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(ra), "f"(0.f), "f"(0.f), "f"(0.f), "f"(zC), "r"(rb) : "memory");
    }
  }
  if (SM && rank == 0) {
    mbar_wait(pbar, 0);
    for (int e = tid; e < T * 64; e += NCT) {
      const int t = e >> 6, c = e & 63;
      float v = sO[t * 68 + c];
#pragma unroll
      for (int r = 1; r < CL; ++r) v += tslots[((r - 1) * T + t) * 64 + c];
      sO[t * 68 + c] = v;
    }
    asm volatile("bar.sync 1, %0;" :: "n"(NCT) : "memory");
  }
  float2 fv[NT];
  float q[NT][4];
#pragma unroll
  for (int i = 0; i < NT; ++i) {
    const int t = warp + 8 * i;
    const float2 yv = *(const float2*)(sO + t * 68 + 2 * lane);
    fv[i] = own_tile ? make_float2(yv.x * wpv.x, yv.y * wpv.y) : make_float2(0.f, 0.f);
    g_bn::Part pt{0.f, 0.f, 0.f, 0.f};
    g_bn::bn_add(pt, s1v[i].x, fv[i].x, alv.x, bev.x);
    g_bn::bn_add(pt, s1v[i].y, fv[i].y, alv.y, bev.y);
    q[i][0] = warp_sum(pt.D); q[i][1] = warp_sum(pt.A); q[i][2] = warp_sum(pt.B);
    q[i][3] = warp_sum(pt.C) + (SM ? zC : 0.f);
  }
  const int grpi = blockIdx.x / CL;
  if (CL == 1 || rank == 0) {
    if (CL > 1 && !SM) mbar_wait(pbar, 0);
    if (lane < 4) {
#pragma unroll
      for (int i = 0; i < NT; ++i) {
        const int t = warp + 8 * i;
        if (t >= T) continue;
        float v = sel4(make_float4(q[i][0], q[i][1], q[i][2], q[i][3]), lane);
#pragma unroll
        for (int r = 1; r < CL; ++r) v += sel4(slots[(r - 1) * T + t], lane);
        bn_word(p.part + ((size_t)t * NG + grpi) * 4 + lane, v, expected);
      }
    }
  } else if (!SM && lane == 0) {
#pragma unroll
    for (int i = 0; i < NT; ++i) {
      const int t = warp + 8 * i;
      if (t >= T) continue;
      uint32_t ra, rb;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(smem_u32(slots + (rank - 1) * T + t)), "r"(0));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(pbar), "r"(0));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(ra), "f"(q[i][0]), "f"(q[i][1]), "f"(q[i][2]), "f"(q[i][3]), "r"(rb) : "memory");
    }
  }
  if (stp && tid == 0) stp[3] = gtime();
  asm volatile("bar.sync 1, %0;" :: "n"(NCT) : "memory");
  float tot[NT][4];
  {
    unsigned long long wd[NT][GPL][4];
    while (true) {
      bool ok = true;
#pragma unroll
      for (int i = 0; i < NT; ++i) {
        const int t = warp + 8 * i;
        if (t >= T || (SPL && (i & 1) != (int)rank)) continue;
#pragma unroll
        for (int j = 0; j < GPL; ++j) {
          const int gi = lane + 32 * j;
          if (gi >= NG) continue;
          const unsigned long long* src = p.part + ((size_t)t * NG + gi) * 4;
          bn_ld2(src, wd[i][j][0], wd[i][j][1]);
          bn_ld2(src + 2, wd[i][j][2], wd[i][j][3]);
#pragma unroll
          for (int k = 0; k < 4; ++k) ok &= bn_tag_ok(wd[i][j][k], expected);
        }
      }



      if (__all_sync(0xffffffffu, ok)) break;
      __nanosleep(G_POLL_NS);
    }
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float v = 0.f;
#pragma unroll
        for (int j = 0; j < GPL; ++j)
          if (lane + 32 * j < NG && warp + 8 * i < T) v += bn_payload(wd[i][j][k]);
        tot[i][k] = warp_sum(v);
      }
  }
  if (stp && tid == 0) stp[4] = gtime();
  if (blockIdx.x == 0 && tid == 0) g_bn::bn_st_gen(p.gen, expected);
  if constexpr (SPL) {
    const unsigned pr = rank ^ 1u;
#pragma unroll
    for (int i = 0; i < NT; ++i) {
      const int t = warp + 8 * i;
      if (t >= T || (i & 1) != (int)rank) continue;
      float rf, r;
      g_bn::bn_finish(g_bn::Part{tot[i][0], tot[i][1], tot[i][2], tot[i][3]}, rf, r);
      if (lane == 0) {
        stat[t] = make_float2(rf, r);
        uint32_t da, db;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(da) : "r"(smem_u32(stat + t)), "r"(pr));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(db) : "r"(sbar), "r"(pr));
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
                     :: "r"(da), "f"(rf), "f"(r), "r"(db) : "memory");
      }
    }

    mbar_wait(sbar, 0);

    asm volatile("bar.sync 1, %0;" :: "n"(NCT) : "memory");
  }
#pragma unroll
  for (int i = 0; i < NT; ++i) {
    const int t = warp + 8 * i;
    if (t >= T) continue;
    float rf, r;
    if constexpr (SPL) { const float2 sr = stat[t]; rf = sr.x; r = sr.y; }
    else g_bn::bn_finish(g_bn::Part{tot[i][0], tot[i][1], tot[i][2], tot[i][3]}, rf, r);
    if (own_tile) {
      const float2 v = make_float2(g_bn::bn_stream(s1v[i].x, fv[i].x, alv.x, bev.x, rf), g_bn::bn_stream(s1v[i].y, fv[i].y, alv.y, bev.y, rf));
      *(float2*)(p.s2 + (size_t)t * N + cc) = v;
      *(__nv_bfloat162*)(p.hid + (size_t)t * N + cc) =
          __floats2bfloat162_rn(g_bn::bn_out(v.x, r, wnv.x), g_bn::bn_out(v.y, r, wnv.y));
    }
    if (SM) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int c = lane + 32 * h;
        if (c < ZC) {
          const size_t o = (size_t)t * N + NFS + blockIdx.x * ZC + c;
          p.s2[o] = zs[h];
          p.hid[o] = __float2bfloat16_rn(g_bn::bn_out(zs[h], r, zw[h]));
        }
      }
    }
  }
  if (stp && tid == 0) stp[5] = gtime();
}
constexpr int S2_CTA = NFS / 16, S2_ZC = (N - NFS) / S2_CTA;
constexpr size_t S2_SMEM = (size_t)KBU * 2048 + (size_t)KBU * 8 * PAD * 2 + (size_t)NCW * 8 * 16 * 4 + (size_t)8 * 16 * 4 + 16;
__global__ void __launch_bounds__(NTHR) u_s2_kernel(const __grid_constant__ Params p) {
  constexpr int XR = PAD * 2, NG = S2_CTA, GPL = NG / 32;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sW = smem;
  uint8_t* sX = sW + KBU * 2048;
  float* red = (float*)(sX + KBU * 8 * XR);
  float* sF = red + NCW * 8 * 16;
  uint64_t* wbar = (uint64_t*)(sF + 8 * 16);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, T = p.T, c = blockIdx.x;
  const uint32_t sW0 = smem_u32(sW), sX0 = smem_u32(sX), wb = smem_u32(wbar);
  unsigned long long* stp = p.stamps ? p.stamps + c * 8 : nullptr;
  if (stp && tid == 0) stp[0] = gtime();
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(wb));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;");
  if (tid == 0) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(wb), "r"((unsigned)(KBU * 2048)) : "memory");
    const uint8_t* src = (const uint8_t*)p.w + (size_t)(c / 4) * KBU * 8192 + (c % 4) * 2048;
    for (int kb = 0; kb < KBU; ++kb)
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 2048, [%2];"
                   :: "r"(sW0 + kb * 2048), "l"(src + (size_t)kb * 8192), "r"(wb) : "memory");
  }



  const unsigned expected = g_bn::bn_ld_gen(p.gen) + 1;

  const int t = warp;
  const bool tv = warp < NCW && t < T;
  const int fc = 16 * c + (lane & 15);
  float fal = 0.f, fbe = 0.f, fwp = 0.f, fwn = 0.f, fs1 = 0.f;
  if (tv && lane < 16) { fal = p.al[fc]; fbe = p.be[fc]; fwp = p.wpost[fc]; fwn = p.wnext[fc]; fs1 = p.s1[(size_t)t * N + fc]; }
  float zs[4], zw[4], zC = 0.f;
#pragma unroll
  for (int h = 0; h < 4; ++h) {
    const int zc = lane + 32 * h;
    zs[h] = 0.f; zw[h] = 0.f;
    if (tv && zc < S2_ZC) {
      const int col = NFS + c * S2_ZC + zc;
      zs[h] = p.al[col] * p.s1[(size_t)t * N + col];
      zw[h] = p.wnext[col];
      zC += zs[h] * zs[h];
    }
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (stp && tid == 0) stp[1] = gtime();
  if (p.zr) {
    float4* z = (float4*)p.zr;
    for (int i = c * NTHR + tid; i < T * p.zrn / 4; i += gridDim.x * NTHR) z[i] = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  for (int e = tid; e < KBU * 8 * 8; e += NTHR) {
    const int kb = e >> 6, row = (e >> 3) & 7, seg = e & 7;
    const bool v = row < T;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(sX0 + (kb * 8 + row) * XR + seg * 16), "l"(p.y + (size_t)(v ? row : 0) * KU + kb * BK + seg * 8), "r"(v ? 16 : 0));
  }
  asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();
  if (warp < NCW) {
    mbar_wait(wb, 0);
    const int g = lane >> 2, t4 = lane & 3, arow = lane & 15;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 2
    for (int k = 0; k < KBU / NCW; ++k) {
      const int kb = warp * (KBU / NCW) + k;
      const uint32_t wst = sW0 + kb * 2048 + arow * 128;
#pragma unroll
      for (int kp = 0; kp < 2; ++kp) {
        uint32_t a[2][4], b0, b1, b2, b3;
        const int c0 = kp * 4 + (lane >> 4);
        ldsm_x4(wst + ((c0 ^ (arow & 7)) << 4), a[0][0], a[0][1], a[0][2], a[0][3]);
        ldsm_x4(wst + (((c0 + 2) ^ (arow & 7)) << 4), a[1][0], a[1][1], a[1][2], a[1][3]);
        ldsm_x4(sX0 + (kb * 8 + (lane & 7)) * XR + (kp * 32 + (lane >> 3) * 8) * 2, b0, b1, b2, b3);
        mma(acc, a[0][0], a[0][1], a[0][2], a[0][3], b0, b1);
        mma(acc, a[1][0], a[1][1], a[1][2], a[1][3], b2, b3);
      }
    }
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      red[(warp * 8 + 2 * t4 + hh) * 16 + g] = acc[hh];
      red[(warp * 8 + 2 * t4 + hh) * 16 + g + 8] = acc[2 + hh];
    }
  }
  __syncthreads();
  if (tid < 8 * 16) {
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < NCW; ++w) v += red[w * 128 + tid];
    sF[tid] = v * p.wpost[16 * c + (tid & 15)];
  }
  __syncthreads();
  if (stp && tid == 0) stp[2] = gtime();
  float q[4] = {0.f, 0.f, 0.f, 0.f}, fv = 0.f;
  if (tv) {
    g_bn::Part pt{0.f, 0.f, 0.f, 0.f};
    if (lane < 16) { fv = sF[t * 16 + lane]; g_bn::bn_add(pt, fs1, fv, fal, fbe); }
    q[0] = warp_sum(pt.D); q[1] = warp_sum(pt.A); q[2] = warp_sum(pt.B); q[3] = warp_sum(pt.C + zC);
    if (lane < 4) bn_word(p.part + ((size_t)t * NG + c) * 4 + lane, sel4(make_float4(q[0], q[1], q[2], q[3]), lane), expected);
  }
  if (stp && tid == 0) stp[3] = gtime();
  __syncthreads();
  float tot[4] = {0.f, 0.f, 0.f, 0.f};
  if (tv) {
    unsigned long long wd[GPL][4];
    while (true) {
      bool ok = true;
#pragma unroll
      for (int j = 0; j < GPL; ++j) {
        const unsigned long long* src = p.part + ((size_t)t * NG + lane + 32 * j) * 4;
        bn_ld2(src, wd[j][0], wd[j][1]);
        bn_ld2(src + 2, wd[j][2], wd[j][3]);
#pragma unroll
        for (int k = 0; k < 4; ++k) ok &= bn_tag_ok(wd[j][k], expected);
      }



      if (__all_sync(0xffffffffu, ok)) break;
      __nanosleep(G_POLL_NS);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float v = 0.f;
#pragma unroll
      for (int j = 0; j < GPL; ++j) v += bn_payload(wd[j][k]);
      tot[k] = warp_sum(v);
    }
  }
  if (stp && tid == 0) stp[4] = gtime();
  if (c == 0 && tid == 0) g_bn::bn_st_gen(p.gen, expected);
  if (tv) {
    float rf, r;
    g_bn::bn_finish(g_bn::Part{tot[0], tot[1], tot[2], tot[3]}, rf, r);
    if (lane < 16) {
      const float v = g_bn::bn_stream(fs1, fv, fal, fbe, rf);
      p.s2[(size_t)t * N + fc] = v;
      p.hid[(size_t)t * N + fc] = __float2bfloat16_rn(g_bn::bn_out(v, r, fwn));
    }
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const int zc = lane + 32 * h;
      if (zc < S2_ZC) {
        const size_t o = (size_t)t * N + NFS + c * S2_ZC + zc;
        p.s2[o] = zs[h];
        p.hid[o] = __float2bfloat16_rn(g_bn::bn_out(zs[h], r, zw[h]));
      }
    }
  }
  if (stp && tid == 0) stp[5] = gtime();
}
inline cudaError_t launch_s2(const Params& p, cudaStream_t stream) {
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(u_s2_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)S2_SMEM); cudaFuncSetAttribute(u_s2_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(S2_CTA);
  cfg.blockDim = dim3(NTHR);
  cfg.dynamicSmemBytes = S2_SMEM;
  cfg.stream = stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  return cudaLaunchKernelEx(&cfg, u_s2_kernel, p);
}
template <int NT, int CL, int TS, bool SM, bool WD = false, bool SPL = false, bool CMB = false>
inline cudaError_t launch_t(const Params& p, cudaStream_t stream) {
  constexpr size_t smem = smem_bytes<NT, CL, TS, SM, WD, SPL>();
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(u_b2_kernel<NT, CL, TS, SM, WD, SPL, CMB>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem); cudaFuncSetAttribute(u_b2_kernel<NT, CL, TS, SM, WD, SPL, CMB>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(NTILE);
  cfg.blockDim = dim3(NTHR);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = CL; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 2;
  static int resident = -1;
  if (resident < 0) cudaOccupancyMaxActiveClusters(&resident, u_b2_kernel<NT, CL, TS, SM, WD, SPL, CMB>, &cfg);
  if (resident < NTILE / CL) return cudaErrorCooperativeLaunchTooLarge;
  return cudaLaunchKernelEx(&cfg, u_b2_kernel<NT, CL, TS, SM, WD, SPL, CMB>, p);
}
inline int md_sel[2] = {1, 1};
inline int cl_sel[2] = {2, 2};
inline int ts_sel[2] = {16, 16};
inline bool covers(int T) { return T >= 1 && T <= MAXT && (T <= 8 || md_sel[T <= 16 ? 0 : 1] != 0); }
inline bool spl_sel = false;
inline int s_sel = 1;
template <int NT, int CL>
inline cudaError_t launch_f(const Params& p, cudaStream_t st, int ts) {
  if constexpr (CL == 2) {
    if (spl_sel) return ts == 16 ? launch_t<NT, CL, 16, false, false, true>(p, st) : launch_t<NT, CL, 8, false, false, true>(p, st);
  }
  return ts == 16 ? launch_t<NT, CL, 16, false>(p, st) : launch_t<NT, CL, 8, false>(p, st);
}
inline cudaError_t launch(const Params& p0, cudaStream_t st) {
  if (!covers(p0.T)) return cudaErrorInvalidValue;
  Params p = p0;
  if ((G_XTMA == 1 || p.T > 8) && !g_tma::make_x_map(&p.xmap, p.y, p.T, KU, p.T <= 8 ? 8 : p.T <= 16 ? 16 : 32)) return cudaErrorInvalidValue;
  if (p.T <= 8) {
    if (p.yr) return launch_t<1, SL, KBU / SL, true, false, false, true>(p, st);
    return s_sel == 2 ? launch_s2(p, st) : launch_t<1, SL, KBU / SL, true>(p, st);
  }
  const int c = p.T <= 16 ? 0 : 1;
  if (md_sel[c] == 2) {
    if (spl_sel) return c == 0 ? launch_t<2, 2, 8, false, true, true>(p, st) : launch_t<4, 2, 8, false, true, true>(p, st);
    return c == 0 ? launch_t<2, 2, 8, false, true>(p, st) : launch_t<4, 2, 8, false, true>(p, st);
  }
  if (c == 0) return cl_sel[0] == 4 ? launch_f<2, 4>(p, st, ts_sel[0]) : launch_f<2, 2>(p, st, ts_sel[0]);
  return cl_sel[1] == 8 ? launch_f<4, 8>(p, st, ts_sel[1]) : cl_sel[1] == 4 ? launch_f<4, 4>(p, st, ts_sel[1]) : launch_f<4, 2>(p, st, ts_sel[1]);
}
}














template <int L>
static cudaError_t attn_launch_pdl(const muse_attn::AttnParams& p, cudaStream_t stream) {
  muse_attn::attn_set_attr<L>();
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(p.nsplit, p.hkv / 2, p.batch);
  cfg.blockDim = dim3(muse_attn::NTHREADS, 1, 1);
  cfg.dynamicSmemBytes = sizeof(muse_attn::Smem);
  cfg.stream = stream;
  cudaLaunchAttribute at[2];
  int n = 0;
  if (p.cluster) {
    at[n].id = cudaLaunchAttributeClusterDimension;
    at[n].val.clusterDim.x = p.cluster; at[n].val.clusterDim.y = 1; at[n].val.clusterDim.z = 1;
    ++n;
  }
  at[n].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[n].val.programmaticStreamSerializationAllowed = 1;
  ++n;
  cfg.attrs = at; cfg.numAttrs = n;
  return cudaLaunchKernelEx(&cfg, muse_attn::attn_kernel<L>, p);
}
torch::Tensor sm_tile(torch::Tensor w) {
  auto out = torch::empty_like(w);
  bf16proj::sm_repack(reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()), (int)w.size(0), (int)w.size(1), out.data_ptr(),
                      at::cuda::getCurrentCUDAStream());
  return out;
}










namespace dsk {

#define DSK_ST 4


#define DSK_F 6


#define DSK_RINGFL 1

constexpr int ST = DSK_ST, MAXG = 160;
constexpr uint32_t WB = 128 * 128, XB = 256 * 128, SB = WB + XB;
constexpr int PS = 132;
constexpr uint32_t STG = 64 * PS * 4;
constexpr size_t SMEM = (size_t)ST * SB + STG + 1024 + 2 * ST * 8;




#define DSKST(i) ((void)0)

__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mwait(uint32_t mb, uint32_t par) {
  asm volatile("{ .reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra W; }" :: "r"(mb), "r"(par) : "memory");
}
__device__ __forceinline__ void mma256(float* d, uint32_t alo, uint32_t blo, uint32_t hi, int sc) {
  asm volatile(
      "{\n.reg .b64 da, db;\n.reg .pred p;\nsetp.ne.b32 p, %131, 0;\nmov.b64 da, {%128, %130};\nmov.b64 db, {%129, %130};\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, da, db, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
      : "r"(alo), "r"(blo), "r"(hi), "r"(sc));
}
struct Params {
  float* out;
  float4* zr;
  int zn4, T, ldo, lg, sb, zw, x2, xnw, pb16;
  uint32_t xbytes;
  int u0[MAXG + 1];
};


template <bool OB16, int TQ>
__device__ __forceinline__ void flush_tile(const float (&acc)[128], float* sb, int q, const Params& p, int tile, int rl, int lane,
                                           int ct) {
  asm volatile("bar.sync 1, 256;" ::: "memory");
#pragma unroll
  for (int jj = 0; jj < TQ / 8; jj++)
#pragma unroll
    for (int e = 0; e < 4; e++)
      sb[(8 * jj + 2 * (lane & 3) + (e & 1)) * PS + rl + (e >> 1) * 8] = acc[4 * ((TQ / 8) * q + jj) + e];
  asm volatile("bar.sync 1, 256;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if constexpr (OB16) {

    __nv_bfloat16* o16 = p.pb16 ? reinterpret_cast<__nv_bfloat16*>(p.out) + 1024 + (tile - 4) * 128
                                : reinterpret_cast<__nv_bfloat16*>(p.out) + tile * 128;
    const int ld16 = p.pb16 ? 2 * p.ldo : p.ldo;
#pragma unroll 4
    for (int e = ct; e < TQ * 16; e += 256) {
      const int tok = e >> 4, r8 = (e & 15) * 8, t = TQ * q + tok;
      if (t < p.T) {
        const float4 v0 = *reinterpret_cast<const float4*>(sb + tok * PS + r8);
        const float4 v1 = *reinterpret_cast<const float4*>(sb + tok * PS + r8 + 4);
        __nv_bfloat162 b[4] = {__floats2bfloat162_rn(v0.x, v0.y), __floats2bfloat162_rn(v0.z, v0.w),
                               __floats2bfloat162_rn(v1.x, v1.y), __floats2bfloat162_rn(v1.z, v1.w)};
        const uint32_t* bw = reinterpret_cast<const uint32_t*>(b);
        asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};" :: "l"(o16 + (size_t)t * ld16 + r8), "r"(bw[0]),
                     "r"(bw[1]), "r"(bw[2]), "r"(bw[3]) : "memory");
      }
    }
  } else {
    float* ob = p.out + tile * 128;
#pragma unroll 4
    for (int e = ct; e < TQ * 32; e += 256) {
      const int tok = e >> 5, r4 = (e & 31) * 4, t = TQ * q + tok;
      if (t < p.T) {
        const float4 v = *reinterpret_cast<const float4*>(sb + tok * PS + r4);
        asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(ob + (size_t)t * p.ldo + r4), "f"(v.x), "f"(v.y),
                     "f"(v.z), "f"(v.w) : "memory");
      }
    }
  }
}
template <bool OB16>
__global__ void __launch_bounds__(384, 1) dsk_kernel(const __grid_constant__ CUtensorMap tmX, const __grid_constant__ CUtensorMap tmX1,
                                                     const __grid_constant__ CUtensorMap tmW, const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) unsigned char raw[];
  unsigned char* sm = raw + ((1024u - (su32(raw) & 1023u)) & 1023u);
  const uint32_t sW = su32(sm), sX = sW + WB;
  float* stg = reinterpret_cast<float*>(sm + ST * SB);
  const uint32_t full = sW + ST * SB + STG, empty = full + ST * 8;
  const int u0 = p.u0[blockIdx.x], u1 = p.u0[blockIdx.x + 1];
  const int n = u1 - u0, lg = p.lg, um = (1 << lg) - 1;
  const int wg = __shfl_sync(0xffffffffu, (int)(threadIdx.x >> 7), 0);
  if (threadIdx.x == 0) DSKST(0);
  asm volatile("griddepcontrol.launch_dependents;");
  if (threadIdx.x == 0) {
    for (int i = 0; i < ST; i++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 2;" :: "r"(full + i * 8));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 2;" :: "r"(empty + i * 8));
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
    if (threadIdx.x == 0) {
      asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&tmW) : "memory");
      int s = 0;
      uint32_t ph = 0;
      for (int i = 0; i < n; i++) {
        if (i >= ST) mwait(empty + s * 8, ph ^ 1);
        const int u = u0 + i;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(full + s * 8), "r"(WB) : "memory");
        asm volatile("{.reg .b64 pol; createpolicy.fractional.L2::evict_first.b64 pol, 1.0; cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], pol;}"
                     :: "r"(sW + s * SB), "l"(&tmW), "r"((u & um) << 6), "r"((u >> lg) << 7), "r"(full + s * 8) : "memory");
        if (++s == ST) { s = 0; ph ^= 1; }
      }
    } else if (threadIdx.x == 32) {
      asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&tmX) : "memory");
      if (p.x2) asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&tmX1) : "memory");
      if (!p.xnw) asm volatile("griddepcontrol.wait;" ::: "memory");
      DSKST(1);
      int s = 0;
      uint32_t ph = 0;
      for (int i = 0; i < n; i++) {
        if (i >= ST) mwait(empty + s * 8, ph ^ 1);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(full + s * 8), "r"(p.xbytes) : "memory");
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                     :: "r"(sX + s * SB), "l"(&tmX), "r"(((u0 + i) & um) << 6), "r"(0), "r"(full + s * 8) : "memory");
        if (p.x2)
          asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                       :: "r"(sX + s * SB + 128 * 128), "l"(&tmX1), "r"(((u0 + i) & um) << 6), "r"(128), "r"(full + s * 8) : "memory");
        if (++s == ST) { s = 0; ph ^= 1; }
      }
    } else if (threadIdx.x >= 64 && p.zr) {
      if (p.zw) asm volatile("griddepcontrol.wait;" ::: "memory");
      if (n > 0) mwait(full, 0);
      const int a = (int)((long)blockIdx.x * p.zn4 / gridDim.x), b = (int)((long)(blockIdx.x + 1) * p.zn4 / gridDim.x);
      for (int i = a + (int)threadIdx.x - 64; i < b; i += 64) p.zr[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");
  const int c = wg - 1;
  float acc[128];
  const uint32_t alo0 = ((sW + c * 64 * 128) & 0x3FFFF) >> 4 | (1u << 16), blo0 = (sX & 0x3FFFF) >> 4 | (1u << 16);
  const uint32_t dhi = (1024u >> 4) | (1u << 30);
  const bool rel = (threadIdx.x & 127) == 0;
  const int w4 = (threadIdx.x >> 5) & 3, lane = threadIdx.x & 31, ct = threadIdx.x - 128;
  int s = 0, sp = 0, u = u0;
  uint32_t ph = 0;
  bool pend = false;
  while (u < u1) {
    const int tile = u >> lg, ue = min(u1, (tile + 1) << lg), us = u;
    for (; u < ue; u++) {
      mwait(full + s * 8, ph);
      if (u == u0 && threadIdx.x == 128) DSKST(2);
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      const uint32_t alo = alo0 + s * (SB >> 4), blo = blo0 + s * (SB >> 4);
#pragma unroll
      for (int kk = 0; kk < 4; kk++) mma256(acc, alo + 2 * kk, blo + 2 * kk, dhi, (u != us) | kk);
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      if (pend && rel) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(empty + sp * 8) : "memory");
      sp = s;
      pend = true;
      if (++s == ST) { s = 0; ph ^= 1; }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    if (rel) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(empty + sp * 8) : "memory");
    pend = false;
#pragma unroll
    for (int r = 0; r < 128; r++) asm volatile("" : "+f"(acc[r])::"memory");
    if (u == u1 && threadIdx.x == 128) DSKST(3);


    const int rl = c * 64 + w4 * 16 + (lane >> 2);
    const bool b16 = OB16 || (p.pb16 && tile >= 4);
    if (b16 && u == u1 && DSK_RINGFL) flush_tile<true, 256>(acc, reinterpret_cast<float*>(sm), 0, p, tile, rl, lane, ct);
    else if (b16) {
#pragma unroll
      for (int q = 0; q < 4; q++) flush_tile<true, 64>(acc, stg, q, p, tile, rl, lane, ct);
    } else {
#pragma unroll
      for (int q = 0; q < 4; q++) flush_tile<false, 64>(acc, stg, q, p, tile, rl, lane, ct);
    }
  }
  if (threadIdx.x == 128) DSKST(4);
}
inline bool tmap(CUtensorMap* tm, const void* base, int rows, int cols, int box_rows) {
  cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows}, strides[1] = {(cuuint64_t)cols * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_rows}, es[2] = {1, 1};
  return bf16proj::tm_encode_fn()(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)base, dims, strides, box, es,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

inline void partition(int nt, int lg, int G, int F, int* u0) {
  const int U = nt << lg;
  auto cost = [&](int a, int b) { return (b - a) + F * (((b - 1) >> lg) - (a >> lg)); };
  auto fill = [&](int C, int* o) {
    int u = 0, g = 0;
    if (o) o[0] = 0;
    while (u < U) {
      int e = u + 1;
      while (e < U && cost(u, e + 1) <= C) e++;
      u = e;
      g++;
      if (o && g <= G) o[g] = u;
    }
    return g;
  };
  int lo = (U + G - 1) / G, hi = lo + F + 2;
  while (fill(hi, nullptr) > G) hi += F;
  while (lo < hi) {
    const int m = (lo + hi) / 2;
    if (fill(m, nullptr) <= G) hi = m; else lo = m + 1;
  }
  const int g = fill(lo, u0);
  for (int i = g + 1; i <= G; i++) u0[i] = U;
}



inline cudaError_t launch(const __nv_bfloat16* W, int n, int K, const __nv_bfloat16* x, int xrows, float* out, int ldo, int T,
                          int nsm, cudaStream_t st, float* zr = nullptr, long zn4 = 0, int sb = 0, bool out16 = false,
                          bool zwait = false, bool xnowait = false, bool pool16 = false) {
  if (pool16 && (out16 || n != 4608)) return cudaErrorInvalidValue;
  int lg = 0;
  while ((64 << lg) < K) lg++;
  const bool x2 = xrows < 256;
  if (T < 1 || T > 256 || (x2 && (xrows != T || T <= 128)) || n % 128 || (64 << lg) != K || nsm > MAXG) return cudaErrorInvalidValue;
  static bool attr[2] = {false, false};
  if (!attr[out16]) {
    auto kf = out16 ? dsk_kernel<true> : dsk_kernel<false>;
    cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM);
    cudaFuncSetAttribute(kf, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    attr[out16] = true;
  }
  CUtensorMap tx, tx1, tw;
  if (!tmap(&tx, x, xrows, K, x2 ? 128 : 256) || !tmap(&tw, W, n, K, 128)) return cudaErrorInvalidValue;
  if (x2 && !tmap(&tx1, x, xrows, K, T - 128)) return cudaErrorInvalidValue;
  if (!x2) tx1 = tx;
  static std::map<std::array<int, 4>, std::vector<int>> plans;
  const std::array<int, 4> key{n, lg, nsm, DSK_F};
  if (!plans.count(key)) {
    std::vector<int> v(nsm + 1);
    partition(n / 128, lg, nsm, DSK_F, v.data());
    plans[key] = v;
  }
  Params p{};
  p.out = out; p.zr = reinterpret_cast<float4*>(zr); p.zn4 = zr ? (int)zn4 : 0; p.T = T; p.ldo = ldo; p.lg = lg; p.sb = sb;
  p.zw = zwait; p.x2 = x2; p.xnw = xnowait; p.pb16 = pool16; p.xbytes = x2 ? (uint32_t)T * 128 : XB;
  const std::vector<int>& v = plans[key];
  for (int i = 0; i <= nsm; i++) p.u0[i] = v[i];
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(nsm, 1, 1);
  cfg.blockDim = dim3(384);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  return out16 ? cudaLaunchKernelEx(&cfg, dsk_kernel<true>, tx, tx1, tw, p) : cudaLaunchKernelEx(&cfg, dsk_kernel<false>, tx, tx1, tw, p);
}
}







static int g_wg_plan[5][2][3] = {
    {{0, 0, 0}, {0, 0, 0}}, {{0, 0, 0}, {0, 0, 0}}, {{0, 0, 0}, {0, 0, 0}}, {{3, 1, 128}, {3, 1, 256}}, {{0, 0, 0}, {2, 1, 256}}};
void set_wg_plan(int64_t site, int64_t tclass, int64_t S, int64_t cluster, int64_t BN) {
  g_wg_plan[site][tclass][0] = (int)S; g_wg_plan[site][tclass][1] = (int)cluster; g_wg_plan[site][tclass][2] = (int)BN;
}
int64_t w7_tail_floats(int64_t m, int64_t n) { return (int64_t)bf16wg7::w7_tail_floats((int)m, (int)n); }
int64_t moe_small_ws_bytes() { return 0; }
int64_t moe_small37_ws_bytes() { return 0; }
int64_t moe_large_ws_bytes(int64_t max_tokens) { return (int64_t)moe_large::workspace_bytes((int)max_tokens * 8, (int)max_tokens); }
int64_t moe_r3_ws_bytes() { return (int64_t)moe_r3::workspace_bytes(); }
int64_t pam_moe_ws_bytes() { return (int64_t)pam_moe::workspace_bytes(); }
void pam_moe_init(torch::Tensor ws) {
  TORCH_CHECK(pam_moe::init_workspace(ws.data_ptr(), at::cuda::getCurrentCUDAStream()) == cudaSuccess, "pam_moe init");
}
void moe_r3_init(torch::Tensor ws) {
  TORCH_CHECK(moe_r3::init_workspace(ws.data_ptr(), at::cuda::getCurrentCUDAStream()) == cudaSuccess, "moe_r3 init");
}
void moe_small_init(torch::Tensor) {}
void moe_small37_init(torch::Tensor) {}
torch::Tensor wg_tile(torch::Tensor w) {
  auto out = torch::empty_like(w);
  bf16proj::wg_repack(reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()), (int)w.size(0), (int)w.size(1),
                      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), at::cuda::getCurrentCUDAStream());
  return out;
}
static const __nv_bfloat16* bp(const torch::Tensor& t) { return reinterpret_cast<const __nv_bfloat16*>(t.data_ptr()); }
static __nv_bfloat16* bpm(torch::Tensor& t) { return reinterpret_cast<__nv_bfloat16*>(t.data_ptr()); }
static const float* fp(const torch::Tensor& t) { return t.data_ptr<float>(); }
static bf12p::Table b12t(const std::vector<torch::Tensor>& w, int i, int nsel) {
  return bf12p::Table{w[i].data_ptr<int>(), reinterpret_cast<const unsigned long long*>(w[i + 1].data_ptr<int64_t>()),
                      (int)(w[i].numel() / nsel) - 1};
}
static int hs_ob1_smem(int T, bool full) {
  const int c = T <= 8 ? 0 : T <= 16 ? 1 : 2, NT = 1 << c, cl = g_ob1c::cl_sel[full][c];
  int ts = c == 0 && T >= 5 ? g_ob1c::ts_t8[full] : g_ob1c::ts_sel[full][c];
  const bool spl = cl == 2 && NT >= 2 && g_ob1c::spl_sel && !(c == 1 && ts == 16);
  if (spl) ts = ts == 8 ? 8 : ts == 12 ? 12 : 10;
  else if (ts != 16 && ts != 8 && ts != 12) ts = 10;
  const int XR = NT >= 2 ? 128 : 144;
  return ts * (4 * 1536 + 8 * NT * XR) + 2 * ts * 8 + 16 + 8 * NT * 68 * 4 + (cl > 1 ? (cl - 1) * 8 * NT * 16 : 0) +
         (spl ? 8 * NT * 8 : 0) + (int)sizeof(bf12p::Stage);
}


constexpr int RPK_MINT = 17;
static int rpk_slot(int T, bool full, int nsm, int* nslots = nullptr, long long* stride = nullptr) {
  int keys[64][4], n = 0, found = -1;
  long long st = 0;
  for (int t = RPK_MINT; t <= 32; ++t)
    for (int f = 0; f < 2; ++f) {
      const hs_rp::Geom q = hs_rp::geom(t, nsm, hs_ob1_smem(t, f != 0));
      const int k[4] = {q.mw, q.ctas, q.E, q.wl};
      int j = 0;
      while (j < n && !(keys[j][0] == k[0] && keys[j][1] == k[1] && keys[j][2] == k[2] && keys[j][3] == k[3])) ++j;
      if (j == n) { for (int i = 0; i < 4; ++i) keys[n][i] = k[i]; ++n; }
      st = std::max(st, (long long)q.ctas * q.mw * hs_rp::PK_REC);
      if (t == T && f == (int)full) found = j;
    }
  if (nslots) *nslots = n;
  if (stride) *stride = st;
  return found;
}
int64_t rp_pk_bytes() {
  int n = 0;
  long long st = 0;
  rpk_slot(RPK_MINT, false, at::cuda::getCurrentDeviceProperties()->multiProcessorCount, &n, &st);
  return (int64_t)n * st * 16;
}
void rp_pk_build(torch::Tensor off64, torch::Tensor ent64, torch::Tensor off128, torch::Tensor ent128, torch::Tensor out) {
  const int nsm = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  int n = 0;
  long long st = 0;
  rpk_slot(RPK_MINT, false, nsm, &n, &st);
  TORCH_CHECK(out.numel() == (int64_t)n * st * 16, "rp_pk_build: size");
  const bf12p::Table t64{off64.data_ptr<int>(), reinterpret_cast<const unsigned long long*>(ent64.data_ptr<int64_t>()),
                         (int)(off64.numel() / 4) - 1};
  const bf12p::Table t128{off128.data_ptr<int>(), reinterpret_cast<const unsigned long long*>(ent128.data_ptr<int64_t>()),
                          (int)(off128.numel() / 8) - 1};
  uint4* base = reinterpret_cast<uint4*>(out.data_ptr<uint8_t>());
  auto stream = at::cuda::getCurrentCUDAStream();
  for (int t = RPK_MINT; t <= 32; ++t)
    for (int f = 0; f < 2; ++f) {
      const hs_rp::Geom q = hs_rp::geom(t, nsm, hs_ob1_smem(t, f != 0));
      uint4* o = base + (size_t)rpk_slot(t, f != 0, nsm) * st;
      if (q.mw == 4) hs_rp::pk_kernel<4><<<q.ctas, 128, 0, stream>>>(t64, q.ctas, q.E, q.wl, o);
      else hs_rp::pk_kernel<8><<<q.ctas, 256, 0, stream>>>(t128, q.ctas, q.E, q.wl, o);
    }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "rp_pk_build");
}
std::vector<torch::Tensor> layer_forward(
    torch::Tensor attn_input, torch::Tensor stream, torch::Tensor k_cache, torch::Tensor v_cache,
    torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor seq_lens, torch::Tensor page_table,
    torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor local_start, std::vector<torch::Tensor> w,
    torch::Tensor buf, torch::Tensor tickets,
    int64_t B, int64_t L, int64_t window, int64_t page_size, double rope_theta, double sm_scale, double qk_factor,
    double multiplier, double route_scale, double route_eps, int64_t moe_max_tokens) {
  const int T = (int)(B * L);
  auto st = at::cuda::getCurrentCUDAStream();
  const int nsm = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  auto of = stream.options();
  auto ob = attn_input.options();
  auto oi = local_start.options();
  float* qkvf = buf.data_ptr<float>();
  float* af = qkvf + (size_t)T * 2304;
  float* rpf = af + (size_t)T * 8192;
  float* yff = rpf + (size_t)T * 4608;
  const bool wg = T > 32;
  const bool nps = DL_NO_PROJSM == 1 || (DL_NO_PROJSM == 2 && T > 16);
  float* wws = w[23].data_ptr<float>();
  const size_t wws_n = (size_t)w[23].numel() / 5;
  unsigned* wsync = reinterpret_cast<unsigned*>(w[24].data_ptr<int>());
  auto wgg = [&](int site, const torch::Tensor& W, const __nv_bfloat16* x, void* out, bool f32, int n, int kx, int kw, int xr = 0) {
    const int* pl = g_wg_plan[site][T > 128 ? 1 : 0];
    TORCH_CHECK(bf16proj::wg_gemm(bp(W), x, out, f32, wws + site * wws_n, wws_n, wsync + site * 2 * nsm, T, n, kx, kw, nsm, st, true,
                                  pl[2] ? pl : nullptr, xr), "wg_gemm site ", site);
  };


  const bool cb256 = DL_CB256 && T > 128 && T <= 256 && w.size() > 114 && w[114].numel() > 0;

  const bool cbbig = DL_CBBIG && T > 256 && w.size() > 116 && w[116].numel() > 0;
  const bool w7o = DL_W7_O && T > 64 && T <= 128;

  const bool dskq = DL_DSK && T > 128 && T <= 256 && moe_max_tokens >= 0 && w.size() > 114 && w[113].numel() > 0 &&
                    w[63].numel() > 0 && DL_WG_OB1 && T <= dlwg::OB_MAXT;
  const bool dskq16 = dskq && DL_DSK_QKV;
  bool rp16wg = false;

  const bool rpz = WS_RPZ && DL_RP_ONE && wg && T > 64 && T <= 256 && moe_max_tokens >= 0 && !dskq16 && T <= pam_moe::MAXT &&
                   w.size() > 100 && w[100].numel() > 0;
  auto qkv = dskq16 ? torch::from_blob(qkvf, {T, 2304}, ob) : torch::empty({T, 2304}, ob);




  if (dskq16) {
    const cudaError_t e = dsk::launch(bp(w[113]), 2304, 8192, bp(attn_input), T, qkvf, 2304, T, nsm, st, nullptr,
                                      0, 0, true, false, true);
    TORCH_CHECK(e == cudaSuccess, "dsk qkv: ", cudaGetErrorString(e));
  } else if (cb256 || cbbig) {
    at::mm_out(qkv, attn_input, w[113].t());
  } else if (wg && DL_W11_QKV2 && T > 64 && T <= 128) {
    const cudaError_t e = bf16wg7::w7_gemm(bp(w[25]), bp(attn_input), bpm(qkv), T, 2304, 8192, st, true);
    TORCH_CHECK(e == cudaSuccess, "w8 qkv: ", cudaGetErrorString(e));
  } else if (wg) {
    wgg(0, w[25], bp(attn_input), qkv.data_ptr(), false, 2304, 8192, 8192);
  } else {
    if (DL_QKV8 && T <= 8 && w.size() > 107 && w[102].numel() > 0) {
      qkv8::Args qa{};
      qa.w = w[102].data_ptr<uint8_t>(); qa.e0 = w[103].data_ptr<int>(); qa.esc_rowptr = w[104].data_ptr<int>();
      qa.esc_ent = reinterpret_cast<const uint32_t*>(w[105].data_ptr<int>()); qa.x = bp(attn_input);
      qa.part = reinterpret_cast<unsigned long long*>(w[106].data_ptr<int64_t>());
      qa.ctr = reinterpret_cast<unsigned*>(w[107].data_ptr<int>()); qa.out = bpm(qkv); qa.st = nullptr; qa.T = T;
      qa.trig_stage = (QA_EARLY && (window > 0 || QA_FULL)) ? (L == 1 ? QA_TRIG_D : L == 8 ? QA_TRIG_V : 0) : 0;
      const cudaError_t e = qkv8::launch(qa, st, true);
      TORCH_CHECK(e == cudaSuccess, "qkv8: ", cudaGetErrorString(e));
    } else if (DL_QKV32 && T <= DL_QKV32_MAXT && w.size() > 110 && w[108].numel() > 0) {
      qkv32::Args qa{};
      qa.w = w[108].data_ptr<uint8_t>(); qa.e0 = w[103].data_ptr<int>(); qa.esc_rowptr = w[104].data_ptr<int>();
      qa.esc_ent = reinterpret_cast<const uint32_t*>(w[105].data_ptr<int>()); qa.x = bp(attn_input);
      qa.part = w[109].data_ptr<float>(); qa.ctr = reinterpret_cast<unsigned*>(w[107].data_ptr<int>());
      qa.flag = reinterpret_cast<unsigned*>(w[110].data_ptr<int>()); qa.out = bpm(qkv); qa.st = nullptr; qa.T = T;
      const cudaError_t e = qkv32::launch(qa, st, true);
      TORCH_CHECK(e == cudaSuccess, "qkv32: ", cudaGetErrorString(e));
    } else {
      const bool ok = bf16proj::sm_gemm(w[41].data_ptr(), bp(attn_input), qkv.data_ptr(), false, w[42].data_ptr<float>(),
                                        reinterpret_cast<unsigned*>(w[43].data_ptr<int>()), T, 2304, 8192, 8192, nsm, st, true);
      TORCH_CHECK(ok, "sm_gemm qkv");
    }
  }
















  const int max_kv = (int)page_table.size(1) * (int)page_size;
  static std::map<std::array<int, 4>, std::array<int, 2>> attn_plans;
  const std::array<int, 4> akey{(int)B, (int)L, (int)window, max_kv};
  if (!attn_plans.count(akey)) {
    int ns = 1, cl = 0;
    muse_attn::attn_plan((int)B, (int)L, 2, (int)window, max_kv, nsm, &ns, &cl);
    if (DL_V1S_NS && L == 8 && window && B == 1) { ns = DL_V1S_NS; cl = 0; }
    attn_plans[akey] = {ns, cl};
  }
  const int nsplit = attn_plans[akey][0], cluster = attn_plans[akey][1];
  bool sv_dec = false;
  TORCH_CHECK((int64_t)muse_attn::attn_ticket_count((int)B, 2, nsplit) <= tickets.numel(), "attention tickets");
  auto aws = torch::empty({(int64_t)std::max<size_t>(1, muse_attn::attn_workspace_floats((int)B, (int)L, 2, nsplit, cluster))}, of);
  TORCH_CHECK((int64_t)muse_attn::attn_ticket_count((int)B, 2, nsplit) <= tickets.numel(), "tickets");
  auto oin = torch::empty({(T > 32 && T <= 256) ? (T + 127) / 128 * 128 : T, 1024}, ob);
  {
    muse_attn::AttnParams p{};
    p.qkv = bp(qkv); p.qkv_stride = 2304;
    p.positions = positions.data_ptr<int64_t>(); p.cache_loc = cache_loc.data_ptr<int64_t>();
    p.page_table = page_table.data_ptr<int32_t>(); p.pt_stride = (int)page_table.stride(0);
    p.seq_lens = seq_lens.data_ptr<int32_t>();
    p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr()); p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
    p.k_scale = fp(k_scale); p.v_scale = fp(v_scale); p.out = bpm(oin);
    p.batch = (int)B; p.q_len = (int)L; p.hq = 16; p.hkv = 2; p.page_size = (int)page_size; p.window = (int)window;
    p.rope_theta = (float)rope_theta; p.qk_scale = (float)qk_factor; p.sm_scale = (float)sm_scale;
    p.nsplit = nsplit; p.cluster = cluster; p.ws = aws.data_ptr<float>(); p.tickets = tickets.data_ptr<int32_t>();
    p.probe = nullptr;
    p.pdl = 1;
    cudaError_t e;
    const int r3c = window ? 2 : B >= 2 ? 1 : 4;
    static std::map<std::array<int, 4>, std::pair<bool, sv2::Plan>> sv_plans;
    if (DL_SV2 && L == 8 && !sv_plans.count(akey)) {
      sv2::Plan pl{};
      const bool ok = ((window > 0 && B <= DL_SV2_MAXB) || (window == 0 && B == 1)) && page_size > 0 && (page_size & (page_size - 1)) == 0 &&
                      sv2::make_plan((int)B, 2, (int)window, nsm, 0, 0, pl, max_kv) && B <= tickets.numel();
      sv_plans[akey] = {ok, pl};
    }
    if (DL_SV2 && L == 8 && sv_plans[akey].first) {
      const sv2::Plan& svp = sv_plans[akey].second;
      sv2::Params q{};
      q.qkv = bp(qkv); q.qkv_stride = 2304; q.cache_loc = cache_loc.data_ptr<int64_t>();
      q.page_table = page_table.data_ptr<int32_t>(); q.pt_stride = (int)page_table.stride(0);
      q.seq_lens = seq_lens.data_ptr<int32_t>();
      q.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr()); q.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
      q.k_scale = fp(k_scale); q.v_scale = fp(v_scale); q.out = bpm(oin);
      auto sws = torch::empty({(int64_t)B * svp.S * 128 * 34}, of);
      q.ws = sws.data_ptr<float>(); q.tickets = tickets.data_ptr<int32_t>();
      q.hq = 16; q.hkv = 2; q.window = (int)window;
      int ps = 0; while ((1 << ps) < page_size) ++ps;
      q.pshift = ps;
      q.sscale = (float)(qk_factor * sm_scale * 1.4426950408889634);
      q.pdl = 1; q.probe = nullptr;
      q.mhalf = (SV_MHALF && T > 32 && window > 0) ? 1 : 0;
      for (int i = 0; i < 32; ++i)
        q.inv_freq[i] = rope_theta != 0.0 ? 1.0f / powf((float)rope_theta, (float)(2 * i) / 64.0f) : 0.0f;
      sv_dec = window == 0;
      e = sv2::launch(q, svp, (int)B, st);
    } else if (DL_R3 && L == 8 && (DL_R3_SEL & r3c) && attn_r3::supported(p)) {
      auto vws = torch::empty({(int64_t)attn_r3::workspace_floats()}, of);
      TORCH_CHECK((int64_t)attn_r3::ticket_count() <= tickets.numel(), "r3 tickets");
      p.ws = vws.data_ptr<float>();
      for (int i = 0; i < 32; ++i)
        p.inv_freq[i] = p.rope_theta != 0.0f ? 1.0f / powf(p.rope_theta, (float)(2 * i) / 64.0f) : 0.0f;
      e = attn_r3::launch(p, max_kv, st);
    } else if (L == 8) {
      {
      attn_verify::Plan vpl = attn_verify::make_plan((int)B, 2, (int)window, max_kv);
      auto vws = torch::empty({(int64_t)std::max<size_t>(1, attn_verify::workspace_floats(vpl))}, of);
      TORCH_CHECK((int64_t)attn_verify::ticket_count(vpl) <= tickets.numel(), "verify tickets");
      p.ws = vws.data_ptr<float>();
      e = attn_verify::launch(p, vpl, st);
      }
    } else {
      e = L == 1 ? muse_attn::attn_launch(p, st) : attn_launch_pdl<8>(p, st);
    }
    TORCH_CHECK(e == cudaSuccess, "attn_launch: ", cudaGetErrorString(e));
  }
  if (moe_max_tokens < 0) return {qkv, oin, oin};
  unsigned* ctr = reinterpret_cast<unsigned*>(w[33].data_ptr<int>());
  int g_rp = -1;
  auto gate = [&](int, int) { return (unsigned*)nullptr; };
  auto s1 = torch::empty({T, 8192}, of);
  auto h = torch::empty({(T > 32 && T <= 256) ? (T + 127) / 128 * 128 : T, 8192}, ob);
  const bool ob1 = wg && DL_WG_OB1 && T <= dlwg::OB_MAXT && !w7o; const bool lin = T == 1 && !wg && !nps && w.size() > 120 && w[120].numel() >= 512 && w[66].numel() > 0 && DL_HS_F2 && DL_MOE_R3 && DL_RS2 && T <= DL_MOE_R3_MAXT && T <= moe_r3::MAXT && T < DL_PAM_MINT && w[90].numel() > 0 && w[111].numel() >= 256 && FE_ON && !FE_PADONLY && T <= FE_TMAX && T < TS_CMB_MINT && w[118].numel() >= FE6_WORDS && w[74].numel() > 0; auto x2 = lin ? torch::empty({2 * (int64_t)T, 8192}, ob) : h; float* const lin_part = lin ? w[120].data_ptr<float>() : nullptr;
  const bool w7 = T > 32 && T <= 256;

  const bool a16 = WS_A16 && w7o;
  auto a16t = a16 ? torch::empty({T, 8192}, ob) : torch::empty({0}, ob);

  const bool s1b = WS_S1B && WS_B2PRE && a16 && WS_F16 && DL_W7_UNP && T <= 128;
  auto s1ra = torch::empty({s1b ? T : 1}, of);
  if (ob1) {
    dlwg::ObParams q{};
    q.s = stream.data_ptr<float>(); q.al = fp(w[6]); q.be = fp(w[7]); q.wpre = fp(w[8]);
    q.s1 = s1.data_ptr<float>(); q.h = bpm(h);
    unsigned long long* xw = reinterpret_cast<unsigned long long*>(w[45].data_ptr<int64_t>());
    q.xb = xw; q.xr = xw + (size_t)dlwg::OB_MAXT * 4 * dlwg::OB_TILES;
    q.gen = reinterpret_cast<unsigned*>(w[46].data_ptr<int>());
    if (dskq && !DSK_MUTANT_NOZERO && !rpz) {
      q.zr = reinterpret_cast<float4*>(rpf); q.zn4 = T * 4608 / 4;
      if (dskq16) { q.zr2 = reinterpret_cast<float4*>(qkvf); q.zn42 = T * 2304 * 2 / 16; }
    }
    TORCH_CHECK(dlwg::wg_ob1b(bp(w[26]), bp(oin), T, q, st, true), "wg_ob1b");
  } else if (a16) {
    const cudaError_t e = dlwg7::w7_b16(bp(w[26]), bp(oin), bpm(a16t), 8192, T, 8192, 1024, st, true, (T > 32 && T <= 256) ? (T + 127) / 128 * 128 : T);
    TORCH_CHECK(e == cudaSuccess, "w7 o bf16: ", cudaGetErrorString(e));
  } else if (w7o) {
    const cudaError_t e = dlwg7::w7_f32(bp(w[26]), bp(oin), af, 8192, T, 8192, 1024, st, true, (T > 32 && T <= 256) ? (T + 127) / 128 * 128 : T);
    TORCH_CHECK(e == cudaSuccess, "w7 o: ", cudaGetErrorString(e));
  } else if (cbbig) {
    auto av = buf.narrow(0, (int64_t)T * 2304, (int64_t)T * 8192).view({(int64_t)T, 8192});
    at::mm_out(av, oin, w[115].t(), at::kFloat);
  } else if (wg) wgg(1, w[26], bp(oin), af, true, 8192, 1024, 1024);
  if (ob1) {}
  else if (!nps && !wg && T <= 32 && w[66].numel() > 0) {
    g_ob1c::Params op{};
    op.w = w[66].data_ptr<uint8_t>(); op.kb_stride = (long long)(w[66].numel() / 16);
    op.tile_off = w[67].data_ptr<int64_t>(); op.e0 = w[69].data_ptr<int>();
    op.pt = b12t(w, 70, 4);
    op.x = bp(oin); op.s = stream.data_ptr<float>();
    op.al = fp(w[6]); op.be = fp(w[7]); op.wpre = fp(w[8]);
    op.s1 = s1.data_ptr<float>(); op.h = bpm(h);
    op.part = reinterpret_cast<unsigned long long*>(w[49].data_ptr<int64_t>());
    op.gen = reinterpret_cast<unsigned*>(w[50].data_ptr<int>());
    op.stamps = nullptr;
    op.T = T; op.x2 = lin ? bpm(x2) : nullptr; op.af = af; op.part2 = lin_part;
    g_ob1c::ts_force = (OB1_V1F_TS > 0 && sv_dec && T == 8 && L == 8 && B == 1) ? OB1_V1F_TS : 0;
    const cudaError_t e = g_ob1c::launch(op, st, window == 0);
    TORCH_CHECK(e == cudaSuccess, "g_ob1c launch: ", cudaGetErrorString(e));
  }
  else if (!nps && !wg && T <= 32) {
    g_ob1::Params op{};
    op.w = w[35].data_ptr(); op.x = bp(oin); op.s = stream.data_ptr<float>();
    op.al = fp(w[6]); op.be = fp(w[7]); op.wpre = fp(w[8]);
    op.s1 = s1.data_ptr<float>(); op.h = bpm(h);
    op.part = reinterpret_cast<unsigned long long*>(w[49].data_ptr<int64_t>());
    op.gen = reinterpret_cast<unsigned*>(w[50].data_ptr<int>());
    op.stamps = nullptr;
    op.T = T;
    const cudaError_t e = g_ob1::launch(op, st, window == 0);
    TORCH_CHECK(e == cudaSuccess, "g_ob1 launch: ", cudaGetErrorString(e));
  }
  else if (a16) dl::launch_pdl(dl::boundary1b16_kernel, dim3(T), dim3(1024), 0, st, (const __nv_bfloat16*)a16t.data_ptr(), 0, stream.data_ptr<float>(), fp(w[6]), fp(w[7]),
                      fp(w[8]), s1.data_ptr<float>(), bpm(h), (wg && T > 64 && T <= 128 && WGSS_RED && !WGSS_MUTANT_NOZERO && !rpz) ? rpf : nullptr, 4608, s1b ? s1ra.data_ptr<float>() : nullptr);
  else dl::launch_pdl(dl::boundary1_kernel, dim3(T), dim3(1024), 0, st, af, 0, stream.data_ptr<float>(), fp(w[6]), fp(w[7]),
                      fp(w[8]), s1.data_ptr<float>(), bpm(h), (wg && T > 64 && T <= 128 && WGSS_RED && !WGSS_MUTANT_NOZERO && !rpz) ? rpf : nullptr, 4608);
  const bool hsf = DL_HS_F2 && !wg && !nps && T <= 16 && DL_MOE_R3 && T <= DL_MOE_R3_MAXT && T < DL_PAM_MINT &&
                   w.size() > 112 && w[90].numel() > 0 && w[111].numel() >= 256;
  const bool hsp = DL_HS_F2P && !wg && !nps && T >= DL_PAM_MINT && T <= 32 && w.size() > 112 && w[90].numel() > 0 &&
                   w[111].numel() >= 256;
  unsigned* hs_rgen = (hsf || hsp) ? reinterpret_cast<unsigned*>(w[112].data_ptr<int>()) : nullptr;
  unsigned* hs_rctr = (hsf || hsp) ? hs_rgen + 32 : nullptr;
  unsigned long long* hs_rw = hsf ? reinterpret_cast<unsigned long long*>(w[111].data_ptr<int64_t>()) : nullptr;
  if (dskq) {
    const cudaError_t e = dsk::launch(bp(w[63]), 4608, 8192, bp(h), 256, rpf, 4608, T, nsm, st, nullptr, 0, 160, false, false, false,
                                      WS_RP16 && rpz);
    TORCH_CHECK(e == cudaSuccess, "dsk rp: ", cudaGetErrorString(e));
  } else if (wg && DL_RP_ONE && DL_W10_RP && T > 128 && T <= 256) {
    const bf16wgb::WBCfg c{128, 72, 1};
    const cudaError_t e = bf16wgb::wb_gemm(bp(w[63]), bp(h), nullptr, T, 4608, 8192, st, true, &c, nullptr, rpf, 4608,
                                           (T + 127) / 128 * 128);
    TORCH_CHECK(e == cudaSuccess, "w10 rp: ", cudaGetErrorString(e));
  } else if (cbbig) {
    auto rv = buf.narrow(0, (int64_t)T * (2304 + 8192), (int64_t)T * 4608).view({(int64_t)T, 4608});
    at::mm_out(rv, h, w[116].t(), at::kFloat);
  } else if (wg) {

    const bool rpred = WGSS_RED && T > 64 && T <= 128;
    const int cl0 = g_wg_plan[3][0][1];
    if (rpred) g_wg_plan[3][0][1] = 2;
    bf16proj::wgss_nomemset = rpred;
    bf16proj::wg_pool16 = WS_RP16 && rpred && rpz;
    bf16proj::wg_pool16_used = false;
    wgg(3, w[44], bp(h), rpf, true, 4608, 8192, 8192, (T > 32 && T <= 256) ? (T + 127) / 128 * 128 : 0);
    bf16proj::wgss_nomemset = false;
    bf16proj::wg_pool16 = false;
    rp16wg = bf16proj::wg_pool16_used;
    g_wg_plan[3][0][1] = cl0;
  } else {
    if (T <= 32 && w[90].numel() > 0) {
      const dl::Bf12W wr{w[90].data_ptr<uint8_t>(), (long long)(w[90].numel() / 128), w[93].data_ptr<int>(), b12t(w, 94, 4),
                         b12t(w, 96, 8)};
      if (hsf || hsp) {
        const uint4* rpk = nullptr;
        if (w.size() > 119 && w[119].numel() > 0) {
          int n_ = 0;
          long long st_ = 0;
          const int j_ = rpk_slot(T, window == 0, nsm, &n_, &st_);
          if (j_ >= 0 && (int64_t)n_ * st_ * 16 == w[119].numel())
            rpk = reinterpret_cast<const uint4*>(w[119].data_ptr<uint8_t>()) + (size_t)j_ * st_;
        }
        TORCH_CHECK(hsf || !lin, "lin: hsf"); TORCH_CHECK(hs_rp::launch(wr, lin ? bp(x2) : bp(h), rpf, lin ? 2 * T : T, nsm, hs_rgen, hs_rctr, st, T > 16 ? 1 : 64, window == 0,
                                  hs_ob1_smem(T, window == 0), rpk), "rp_rr");
      } else {
        dl::gemm_bf12_tma(wr, bp(h), rpf, 4608, 8192, T, nsm, st);
      }
    }
    else g_rp = dl::gemm_bf16_tma(bp(w[30]), bp(h), rpf, 4608, 8192, T, nsm, st, dl::Epi{}, nullptr);
  }
  const bool pam = ((wg && DL_RP_ONE) || (!wg && T >= DL_PAM_MINT)) && T <= pam_moe::MAXT && w.size() > 100 && w[100].numel() > 0;
  const bool r3moe = !pam && DL_MOE_R3 && !wg && T <= DL_MOE_R3_MAXT && T <= moe_r3::MAXT;
  auto ids = torch::empty({T, 8}, oi);
  auto lids = torch::empty({T, 8}, oi);
  auto tw = torch::empty({T, 8}, of);
  auto xmoe = torch::empty({T, 4096}, ob);
  if (pam) {}
  else if (wg && DL_RP_ONE) dl::launch_pdl(dl::routing_kernel, dim3(T), dim3(256), 0, st, rpf, 4608, 256, 0, rpf + 512, 4608, fp(w[9]),
                         (float)multiplier, (float)route_scale, (float)route_eps, local_start.data_ptr<int>(), fp(w[10]),
                         ids.data_ptr<int>(), lids.data_ptr<int>(), tw.data_ptr<float>(), bpm(xmoe));
  else if (hsf && DL_RS2 && lin) dl::launch_pdl(&hs_rt::rt2_kernel<true, hs_rt::RtLin>, dim3(T * dl::CL), dim3(RT2_NTHR), 0, st, rpf, rpf + 512, 4608, fp(w[9]), (float)multiplier, (float)route_scale, (float)route_eps, local_start.data_ptr<int>(), fp(w[10]), ids.data_ptr<int>(), lids.data_ptr<int>(), tw.data_ptr<float>(), bpm(xmoe), (const unsigned*)hs_rgen, (const unsigned*)hs_rctr, hs_rw, moe_r3::carve(w[99].data_ptr()).rsp, hs_rt::RtLin{(const float4*)lin_part, (const float*)af, (const float*)stream.data_ptr<float>(), fp(w[6]), fp(w[7]), s1.data_ptr<float>()}); else if (hsf && DL_RS2) dl::launch_pdl(&hs_rt::rt2_kernel<false>, dim3(T * dl::CL), dim3(RT2_NTHR), 0, st, rpf, rpf + 512, 4608, fp(w[9]),
                               (float)multiplier, (float)route_scale, (float)route_eps, local_start.data_ptr<int>(), fp(w[10]),
                               ids.data_ptr<int>(), lids.data_ptr<int>(), tw.data_ptr<float>(), bpm(xmoe), (const unsigned*)hs_rgen,
                               (const unsigned*)hs_rctr, hs_rw, moe_r3::carve(w[99].data_ptr()).rsp);
  else if (hsf) dl::launch_pdl(hs_rt::route_rr_kernel, dim3(T * dl::CL), dim3(128), 0, st, rpf, rpf + 512, 4608, fp(w[9]),
                               (float)multiplier, (float)route_scale, (float)route_eps, local_start.data_ptr<int>(), fp(w[10]),
                               ids.data_ptr<int>(), lids.data_ptr<int>(), tw.data_ptr<float>(), bpm(xmoe), (const unsigned*)hs_rgen,
                               (const unsigned*)hs_rctr, hs_rw, (unsigned*)nullptr);
  else dl::launch_pdl(dl::routing_cl_kernel, dim3(T * dl::CL), dim3(128), 0, st, rpf, 4608, 256, 1, rpf + 512, 4608, fp(w[9]),
                      (float)multiplier, (float)route_scale, (float)route_eps, local_start.data_ptr<int>(), fp(w[10]),
                      ids.data_ptr<int>(), lids.data_ptr<int>(), tw.data_ptr<float>(), bpm(xmoe), gate(g_rp, 2), (unsigned)g_rp, ctr + 3);
  auto ymoe = torch::empty({(T > 32 && T <= 256) ? (T + 127) / 128 * 128 : T, 4096}, ob);
  auto s2 = torch::empty({T, 8192}, of);
  auto hid = torch::empty({T, 8192}, ob);
  bool fe_used = false;
  const bool tcmb = (hsf || hsp) && T >= TS_CMB_MINT && T <= 32 && !nps && !wg && g_ub2c::covers(T) && w.size() > 117 &&
                    w[117].numel() >= 512;
  unsigned long long* const ctab = tcmb ? reinterpret_cast<unsigned long long*>(w[117].data_ptr<int64_t>()) : nullptr;
  if (pam) {
    const cudaError_t e = pam_moe::launch(rpf, fp(w[9]), fp(w[10]), (float)multiplier, (float)route_scale, (float)route_eps,
                                          local_start.data_ptr<int>(), ids.data_ptr<int>(), T, 32, w[58].data_ptr<uint8_t>(),
                                          w[59].data_ptr<uint8_t>(), fp(w[13]), fp(w[14]), bp(w[15]), bpm(ymoe), w[100].data_ptr(),
                                          st, true, 6,
                                          w[101].numel() ? reinterpret_cast<unsigned long long*>(w[101].data_ptr<int64_t>()) : nullptr,
                                          0, hsp ? hs_rctr : nullptr, hsp ? hs_rgen : nullptr, ctab,
                                          (rpz && !(dskq ? DSK_MUTANT_NOZERO : WGSS_MUTANT_NOZERO)) ? rpf : nullptr,
                                          ((WS_RP16 && rpz && dskq) || rp16wg) ? 1 : 0);
    TORCH_CHECK(e == cudaSuccess, "pam_moe launch: ", cudaGetErrorString(e));
  } else if (r3moe) {
    moe_r3::FeArgs fa{};
    const bool fe6 = FE_ON && hsf && T <= FE_TMAX && !ctab && w.size() > 118 && w[118].numel() >= FE6_WORDS && w[74].numel() > 0;
    if (fe6) {
      fa.uw = w[74].data_ptr<uint8_t>(); fa.ukb = (long long)(w[74].numel() / 64); fa.utoff = w[75].data_ptr<int64_t>();
      fa.ue0 = w[77].data_ptr<int>();
      { const bf12p::Table t = b12t(w, 78, 4); fa.uoff = t.off; fa.uent = t.ent; fa.uunits = t.units; }
      fa.s1 = s1.data_ptr<float>(); fa.wpost = fp(w[16]); fa.al = fp(w[17]); fa.be = fp(w[18]); fa.wnext = fp(w[19]);
      fa.s2 = s2.data_ptr<float>(); fa.hid = bpm(hid);
      unsigned long long* fw = reinterpret_cast<unsigned long long*>(w[118].data_ptr<int64_t>());
      fa.xw = fw; fa.pw = fw + 8 * 128 * 4; fa.fl = fa.pw + 16 * 8 * moe_r3::FE_REC;
      fa.st = FE6_STAMPS; fa.on = 1;
      fe_used = !FE_PADONLY;
    }
    const cudaError_t e = moe_r3::launch(bp(xmoe), lids.data_ptr<int>(), tw.data_ptr<float>(), T, 0, 32, w[98].data_ptr<uint8_t>(),
                                         w[59].data_ptr<uint8_t>(), fp(w[13]), fp(w[14]), bp(w[15]), bpm(ymoe), w[99].data_ptr(),
                                         st, true, 6, hsf ? HS_MOE_STAMPS : nullptr, 0, hs_rw, hs_rgen, ctab,
                                         hsf && DL_RS2, fe6 ? &fa : nullptr);
    TORCH_CHECK(e == cudaSuccess, "moe_r3 launch: ", cudaGetErrorString(e)); TORCH_CHECK(fe_used || !lin, "lin: FE");
  }
  else {
    cudaError_t e = moe_large::launch(bp(xmoe), ids.data_ptr<int>(), tw.data_ptr<float>(), T, 0, local_start.data_ptr<int>(),
                                      32, w[58].data_ptr<uint8_t>(), w[59].data_ptr<uint8_t>(), fp(w[13]), fp(w[14]),
                                      bp(w[15]), bpm(ymoe), w[22].data_ptr(), (int)moe_max_tokens * 8, (int)moe_max_tokens, st,
                                      99, true);
    TORCH_CHECK(e == cudaSuccess, "moe launch: ", cudaGetErrorString(e));
  }
  if (tcmb) {
    ts_cmb::Args ca{};
    ca.y = pam ? pam_moe::carve(w[100].data_ptr()).y : moe_r3::carve(w[99].data_ptr()).y;
    ca.ctab = ctab; ca.post_w = bp(w[15]); ca.out = bpm(ymoe);
    ca.rgen = hs_rgen; ca.T = T; ca.stamps = TS_CMB_STAMPS;
    const cudaError_t e = ts_cmb::launch(ca, st);
    TORCH_CHECK(e == cudaSuccess, "ts_cmb launch: ", cudaGetErrorString(e));
  }
  const int nf = T <= 8 ? 1024 : 8192;
  if (fe_used) {
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {hid, s2, ids};
  }
  const bool gub2 = !nps && !wg && g_ub2c::covers(T);
  const bool ubc = w[74].numel() > 0 && w[82].numel() > 0;
  const bool zl = pam && !wg;

  const bool f16 = WS_F16 && wg && nf == 8192 && T <= 256 && ((cb256 && !cbbig) || (DL_W7_UNP && w7));
  auto f16t = f16 ? torch::empty({T, 8192}, ob) : torch::empty({0}, ob);
  if (gub2 && ubc && S2_ON && T >= 2 && T <= 8 && w.size() > 118 && w[118].numel() >= FE6_WORDS && w[74].numel() > 0) {
    ub2s3::Params sp{};
    sp.w = w[74].data_ptr<uint8_t>(); sp.kb_stride = (long long)(w[74].numel() / 64); sp.e0 = w[77].data_ptr<int>();
    sp.pt = b12t(w, 78, 4);
    sp.y = bp(ymoe); sp.s1 = s1.data_ptr<float>();
    sp.wpost = fp(w[16]); sp.al = fp(w[17]); sp.be = fp(w[18]); sp.wnext = fp(w[19]);
    sp.s2 = s2.data_ptr<float>(); sp.hid = bpm(hid);
    unsigned long long* fw = reinterpret_cast<unsigned long long*>(w[118].data_ptr<int64_t>());
    sp.xw = fw + 8 * 128 * 4;
    sp.gen = reinterpret_cast<unsigned*>(fw + 8 * 128 * 4 + 16 * 8 * 528);
    sp.T = T; sp.st = S2_STAMPS;
    const cudaError_t e = ub2s3::launch(sp, st);
    TORCH_CHECK(e == cudaSuccess, "ub2s3 launch: ", cudaGetErrorString(e));
  } else if (gub2 && ubc) {
    g_ub2c::Params up{};
    const int ub = T <= 8 ? 74 : 82;
    up.w = w[ub].data_ptr<uint8_t>(); up.kb_stride = (long long)(w[ub].numel() / 64);
    up.tile_off = w[ub + 1].data_ptr<int64_t>(); up.e0 = w[ub + 3].data_ptr<int>();
    up.pt = b12t(w, ub + 4, 4); up.pt2 = b12t(w, 88, 8);
    up.y = bp(ymoe); up.s1 = s1.data_ptr<float>();
    up.wpost = fp(w[16]); up.al = fp(w[17]); up.be = fp(w[18]); up.wnext = fp(w[19]);
    up.s2 = s2.data_ptr<float>(); up.hid = bpm(hid);
    up.zr = zl ? rpf : nullptr; up.zrn = zl ? 4608 : 0;
    up.part = reinterpret_cast<unsigned long long*>(w[51].data_ptr<int64_t>());
    up.gen = reinterpret_cast<unsigned*>(w[52].data_ptr<int>());
    up.stamps = nullptr;
    up.T = T;
    const cudaError_t e = g_ub2c::launch(up, st);
    TORCH_CHECK(e == cudaSuccess, "g_ub2c launch: ", cudaGetErrorString(e));
  } else if (gub2) {
    g_ub2::Params up{};
    up.w = w[31].data_ptr(); up.y = bp(ymoe); up.s1 = s1.data_ptr<float>();
    up.wpost = fp(w[16]); up.al = fp(w[17]); up.be = fp(w[18]); up.wnext = fp(w[19]);
    up.s2 = s2.data_ptr<float>(); up.hid = bpm(hid);
    up.zr = zl ? rpf : nullptr; up.zrn = zl ? 4608 : 0;
    up.part = reinterpret_cast<unsigned long long*>(w[51].data_ptr<int64_t>());
    up.gen = reinterpret_cast<unsigned*>(w[52].data_ptr<int>());
    up.stamps = nullptr;
    up.T = T;
    const cudaError_t e = g_ub2::launch(up, st);
    TORCH_CHECK(e == cudaSuccess, "g_ub2 launch: ", cudaGetErrorString(e));
  } else if (f16 && cb256 && !WS_U7) {
    at::mm_out(f16t, ymoe.narrow(0, 0, T), w[114].t());
  } else if (f16) {
    const bool yz = WS_YZ && pam && wg;
    const cudaError_t e = dlwg7::w7_b16(bp(w[29]), bp(ymoe), bpm(f16t), nf, T, nf, 4096, st, true, (T > 32 && T <= 256) ? (T + 127) / 128 * 128 : T,
                                        yz ? pam_moe::carve(w[100].data_ptr()).y : nullptr,
                                        yz ? reinterpret_cast<unsigned*>(pam_moe::carve(w[100].data_ptr()).ctl) : nullptr);
    TORCH_CHECK(e == cudaSuccess, "w7 unpooler bf16: ", cudaGetErrorString(e));
  } else if ((cb256 || cbbig) && nf == 8192) {
    auto yv = buf.narrow(0, (int64_t)T * (2304 + 8192 + 4608), (int64_t)T * 8192).view({(int64_t)T, 8192});
    at::mm_out(yv, ymoe.narrow(0, 0, T), w[114].t(), at::kFloat);
  } else if (wg && DL_W7_UNP && w7) {
    const cudaError_t e = dlwg7::w7_f32(bp(w[29]), bp(ymoe), yff, nf, T, nf, 4096, st, true, (T > 32 && T <= 256) ? (T + 127) / 128 * 128 : T);
    TORCH_CHECK(e == cudaSuccess, "w7 unpooler: ", cudaGetErrorString(e));
  } else if (wg) wgg(4, w[29], bp(ymoe), yff, true, nf, 4096, 4096);
  if (gub2) {}
  else if (f16) dl::launch_pdl((WS_B2K && WS_B2PRE && T <= 128) ? pam_glue::boundary2w16k_kernel : pam_glue::boundary2w16_kernel, dim3(T), dim3(512), 0, st, (const __nv_bfloat16*)f16t.data_ptr(), nf,
                               (const float*)s1.data_ptr<float>(), fp(w[16]), fp(w[17]), fp(w[18]), fp(w[19]),
                               s2.data_ptr<float>(), bpm(hid), s1b ? (const float*)stream.data_ptr<float>() : (const float*)nullptr,
                               s1b ? (const __nv_bfloat16*)a16t.data_ptr() : (const __nv_bfloat16*)nullptr,
                               s1b ? (const float*)s1ra.data_ptr<float>() : (const float*)nullptr,
                               (const float*)fp(w[6]), (const float*)fp(w[7]));
  else if (wg) dl::launch_pdl(pam_glue::boundary2w_kernel, dim3(T), dim3(512), 0, st, (const float*)yff, nf,
                                         (const float*)s1.data_ptr<float>(), fp(w[16]), fp(w[17]), fp(w[18]), fp(w[19]),
                                         s2.data_ptr<float>(), bpm(hid));
  else dl::launch_pdl(dl::boundary2_kernel, dim3(T), dim3(1024), 0, st, yff, nf, 0, s1.data_ptr<float>(), fp(w[16]), fp(w[17]),
                      fp(w[18]), fp(w[19]), s2.data_ptr<float>(), bpm(hid));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {hid, s2, ids};
}
"""

CPP_SRC = r"""
torch::Tensor sm_tile(torch::Tensor w);
torch::Tensor wg_tile(torch::Tensor w);
int64_t moe_small_ws_bytes();
int64_t moe_small37_ws_bytes();
void moe_small37_init(torch::Tensor ws);
int64_t w7_tail_floats(int64_t m, int64_t n);
int64_t moe_large_ws_bytes(int64_t max_tokens);
void moe_small_init(torch::Tensor ws);
int64_t moe_r3_ws_bytes();
void moe_r3_init(torch::Tensor ws);
int64_t pam_moe_ws_bytes();
int64_t rp_pk_bytes();
void rp_pk_build(torch::Tensor off64, torch::Tensor ent64, torch::Tensor off128, torch::Tensor ent128, torch::Tensor out);
void pam_moe_init(torch::Tensor ws);
void set_wg_plan(int64_t site, int64_t tclass, int64_t S, int64_t cluster, int64_t BN);
std::vector<torch::Tensor> layer_forward(
    torch::Tensor attn_input, torch::Tensor stream, torch::Tensor k_cache, torch::Tensor v_cache,
    torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor seq_lens, torch::Tensor page_table,
    torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor local_start, std::vector<torch::Tensor> w,
    torch::Tensor buf, torch::Tensor tickets,
    int64_t B, int64_t L, int64_t window, int64_t page_size, double rope_theta, double sm_scale, double qk_factor,
    double multiplier, double route_scale, double route_eps, int64_t moe_max_tokens);
"""

_ext = load_inline(
    name="dl_l085L2_" + hashlib.sha1(CUDA_SRC.encode()).hexdigest()[:12],
    cpp_sources=CPP_SRC,
    cuda_sources=CUDA_SRC,
    functions=["layer_forward", "wg_tile", "sm_tile", "set_wg_plan", "moe_small_ws_bytes", "moe_small37_ws_bytes", "moe_small37_init", "w7_tail_floats", "moe_large_ws_bytes", "moe_small_init", "moe_r3_ws_bytes", "moe_r3_init", "pam_moe_ws_bytes", "pam_moe_init", "rp_pk_bytes", "rp_pk_build"],
    extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo", "-Xcompiler", "-fno-gnu-unique"],
    extra_cflags=["-O3", "-std=c++20", "-fno-gnu-unique"],
    verbose=False,
)

ROUTER_MULTIPLIER = 0.1767766952966369
ROUTE_SCALE = 1.0
ROUTE_EPS = 1e-15
RESIDUAL_TEMPERATURE = 0.3
RESIDUAL_GATE_EPS = 1e-3
MOE_MAX_TOKENS = 256
BF12_O = True
BF12_UNP = True
BF12_RP = True


import torch as _ml2_torch


_ML2_ENTRIES = (
    (0, 0, (6, 7, 8), 15), (0, 1, (22, 23, 24), 31),
    (8, 0, (2, 3, 4), 11), (8, 1, (18, 19, 20), 27),
    (0, 2, (28, 29, 30), 5), (0, 3, (12, 13, 14), 21),
    (8, 2, (0, 1, 10), 9), (8, 3, (16, 17, 26), 25),
)


def moe_layout2_xor_encode(o):
    x = o
    x = x ^ ((x >> 8) & (1 << 17))
    x = x ^ ((x >> 8) & (1 << 9))
    x = x ^ ((x >> 8) & (1 << 1))
    x = x ^ ((x >> 8) & ((1 << 0) | (1 << 16)))
    x = x ^ ((x << 8) & ((1 << 10) | (1 << 26)))
    return x


def moe_layout2_scale_word(b0, b1, b2, b3):
    return (b0 << 4) | (b1 << 20) | (b2 >> 4) | ((b2 & 15) << 28) | (b3 << 12)


def _ml2_ar(n, dim, nd, dev):
    shape = [1] * nd
    shape[dim] = n
    return _ml2_torch.arange(n, device=dev).view(shape)


def moe_layout2_w13_perm(R, device):
    r = _ml2_torch.arange(R, device=device)
    u, w, j = r // 256, (r // 16) % 16, r % 16
    f = 128 * u + 8 * w + (j % 8)
    return _ml2_torch.where(j < 8, f, R // 2 + f)


def moe_layout2_repack(codes, sf, perm=None):
    E, R, K2 = codes.shape
    K = 2 * K2
    dev = codes.device
    RB, NKS = R // 256, K // 128
    if perm is None:
        perm = _ml2_torch.arange(R, device=dev)
    nd = 7
    rb, ks, w, g, t, sc, s = (_ml2_ar(n, i, nd, dev) for i, n in enumerate((RB, NKS, 16, 8, 4, 2, 4)))
    row0 = rb * 256 + w * 16 + g
    k0 = ks * 128 + sc * 64 + t * 16 + s * 4
    idx = [perm[row0 + ra] * K + (k0 + ka) for ra, ka, _, _ in _ML2_ENTRIES]
    nd2 = 6
    rb2, ks2, w2, g2, t2, j2 = (_ml2_ar(n, i, nd2, dev) for i, n in enumerate((RB, NKS, 16, 8, 4, 4)))
    srow = perm[rb2 * 256 + w2 * 16 + g2 + 8 * (j2 % 2)]
    sblk = ks2 * 8 + 4 * (j2 // 2) + t2
    sidx = (srow * (K // 16) + sblk).reshape(RB, NKS, -1)
    out = _ml2_torch.empty((E, RB, NKS, 18432), dtype=_ml2_torch.uint8, device=dev)
    for e in range(E):
        q = codes[e]
        nib = _ml2_torch.stack((q & 0xF, q >> 4), dim=-1).reshape(-1).to(_ml2_torch.int64)
        word = _ml2_torch.zeros(idx[0].shape, dtype=_ml2_torch.int64, device=dev)
        for (ra, ka, mpos, spos), ix in zip(_ML2_ENTRIES, idx):
            c = nib[ix]
            for b in range(3):
                word |= ((c >> b) & 1) << mpos[b]
            word |= ((c >> 3) & 1) << spos
        word = moe_layout2_xor_encode(word)
        word = word.reshape(RB, NKS, 16, 8, 4, 2, 4)
        word = _ml2_torch.cat((word[:, :, :, 0::2].unsqueeze(4), word[:, :, :, 1::2].flip(5).unsqueeze(4)), dim=4)
        word = word.reshape(RB, NKS, 16, 8, 4, 2, 4)
        wb = word.to(_ml2_torch.int32).reshape(RB, NKS, -1).contiguous().view(_ml2_torch.uint8)
        out[e, :, :, :16384] = wb
        sb = sf[e].view(_ml2_torch.uint8).reshape(-1)[sidx].reshape(RB, NKS, 512, 4).to(_ml2_torch.int64)
        sw = moe_layout2_scale_word(sb[..., 0], sb[..., 1], sb[..., 2], sb[..., 3])
        out[e, :, :, 16384:] = sw.to(_ml2_torch.int32).contiguous().view(_ml2_torch.uint8).reshape(RB, NKS, 2048)
    return out


def wide_from_tall(img):
    E, RB, NKS, SB = img.shape
    out = torch.empty((E, RB * 4, NKS // 4, SB), dtype=torch.uint8, device=img.device)
    for e0 in range(0, E, 16):
        x = img[e0:e0 + 16]
        n = x.shape[0]
        codes = x[..., :16384].reshape(n, RB, NKS // 4, 4, 4, 4, 1024).permute(0, 1, 4, 2, 3, 5, 6)
        out[e0:e0 + n, :, :, :16384] = codes.reshape(n, RB * 4, NKS // 4, 16384)
        sc = x[..., 16384:].reshape(n, RB, NKS // 4, 4, 4, 4, 128).permute(0, 1, 4, 2, 3, 5, 6)
        out[e0:e0 + n, :, :, 16384:] = sc.reshape(n, RB * 4, NKS // 4, 2048)
    return out


D_MASK = 0x87FF87FF
K_BITS = 0x38003800
MASK_A = 0x80078007
MASK_B = 0x00780078
MASK_C = 0x07800780
M32 = 0xFFFFFFFF
E_BASE = 112


def _rotr(x, n):
    return ((x >> n) | (x << (32 - n))) & M32


def _rotl(x, n):
    return ((x << n) | (x >> (32 - n))) & M32


def _frag_regs(h):
    n, k = h.shape
    t = h.view(n // 16, 2, 8, k // 64, 4, 2, 4, 2)

    def reg(rowhalf, khalf):
        x = t[:, rowhalf, :, :, :, khalf, :, :]
        x = x.permute(0, 2, 3, 1, 4, 5)
        x = x.reshape(n // 16, k // 64, 4, 32, 2)
        return x[..., 0] | (x[..., 1] << 16)

    return reg(0, 0), reg(1, 0), reg(0, 1), reg(1, 1)


def encode_bf12(w: torch.Tensor, esc_threshold: float = 0.005, block_rows: int = 64):
    assert w.dtype == torch.bfloat16 and w.dim() == 2
    n, k = w.shape
    assert n % block_rows == 0 and k % 64 == 0 and block_rows % 16 == 0
    dev = w.device
    bits = w.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
    e = (bits >> 7) & 0xFF
    rows = torch.arange(n, device=dev, dtype=torch.int64).unsqueeze(1)
    hist = torch.bincount((rows * 256 + e).flatten(), minlength=n * 256).view(n, 256)
    hist[:, 0] = 0
    hist[:, 255] = 0
    cs = torch.cat([torch.zeros(n, 1, dtype=hist.dtype, device=dev), hist.cumsum(1)], 1)
    a = torch.arange(1, 240, device=dev)
    win = cs[:, a + 16] - cs[:, a]
    e0 = (win.argmax(1) + 1).to(torch.int64)
    e0c = e0.unsqueeze(1)
    inw = (e >= e0c) & (e <= e0c + 15)
    s = bits >> 15
    m = bits & 0x7F
    code = torch.where(inw, e - e0c, torch.zeros_like(e))
    dh = torch.where(inw, (s << 15) | (code << 7) | m, torch.zeros_like(e))
    esc = ~inw
    nblk = n // block_rows
    esc_blk = esc.view(nblk, block_rows * k).sum(1)
    raw_block = esc_blk > esc_threshold * block_rows * k
    raw_row = raw_block.repeat_interleave(block_rows)
    r0, r1, r2, r3 = _frag_regs(dh)
    e_fix = (_rotr(r0, 12) ^ _rotr(r1, 8) ^ _rotr(r2, 4) ^ r3) & D_MASK
    wa = r0 | _rotl(e_fix & MASK_A, 12)
    wb = r1 | _rotl(e_fix & MASK_B, 8)
    wc = r2 | _rotl(e_fix & MASK_C, 4)
    w12 = torch.stack([wa, wb, wc], dim=-1)
    w12 = w12.permute(0, 1, 3, 2, 4).reshape(n // 16, k // 64, 32, 3, 4)
    fu12 = w12.permute(0, 1, 3, 2, 4).contiguous()
    q0, q1, q2, q3 = _frag_regs(bits)
    rawr = torch.stack([q0, q1, q2, q3], dim=-1)
    fu16 = rawr.contiguous()
    nb16 = n // 16
    raw16 = raw_row.view(nb16, 16)[:, 0]
    sizes = torch.where(raw16, torch.full_like(raw16, 2048, dtype=torch.int64), torch.full_like(raw16, 1536, dtype=torch.int64))
    fu_off = torch.cumsum(sizes, 0) - sizes
    kb_stride = int(sizes.sum())
    kb = k // 64
    out = torch.empty(kb, kb_stride // 4, dtype=torch.int64, device=dev)
    b12 = (~raw16).nonzero().flatten()
    b16 = raw16.nonzero().flatten()
    o12 = (fu_off[b12] // 4).unsqueeze(1) + torch.arange(384, device=dev)
    o16 = (fu_off[b16] // 4).unsqueeze(1) + torch.arange(512, device=dev)
    for kbi in range(kb):
        if len(b12):
            out[kbi].index_put_((o12.flatten(),), fu12[b12, kbi].reshape(-1))
        if len(b16):
            out[kbi].index_put_((o16.flatten(),), fu16[b16, kbi].reshape(-1))
    stream = out.flatten().to(torch.int64)
    stream = torch.where(stream >= 2**31, stream - 2**32, stream).to(torch.int32).view(torch.uint8)
    esc_b = esc & ~raw_row.unsqueeze(1)
    cnt = esc_b.sum(1)
    rowptr = torch.zeros(n + 1, dtype=torch.int64, device=dev)
    rowptr[1:] = cnt.cumsum(0)
    ri, ci = esc_b.nonzero(as_tuple=True)
    vals = bits[ri, ci]
    vals = torch.where(vals >= 2**15, vals - 2**16, vals).to(torch.int16)
    return dict(stream=stream, N=n, K=k, kb_stride=kb_stride, fu_off=fu_off, raw_block=raw_block,
                block_rows=block_rows, e0=e0.to(torch.int32), esc_rowptr=rowptr.to(torch.int32),
                esc_col=ci.to(torch.int32), esc_val=vals, n_esc=int(cnt.sum()),
                esc_frac=float(esc.sum()) / (n * k), n_raw_blocks=int(raw_block.sum()))


def decode_bf12_ref(enc):
    n, k = enc["N"], enc["K"]
    dev = enc["stream"].device
    kb, nb16 = k // 64, n // 16
    words = enc["stream"].view(torch.int32).to(torch.int64) & M32
    words = words.view(kb, enc["kb_stride"] // 4)
    raw16 = enc["raw_block"].repeat_interleave(enc["block_rows"]).view(nb16, 16)[:, 0]
    regs = torch.empty(nb16, kb, 4, 32, 4, dtype=torch.int64, device=dev)
    off = enc["fu_off"] // 4
    for rb in range(nb16):
        o = int(off[rb])
        if bool(raw16[rb]):
            fu = words[:, o:o + 512].view(kb, 4, 32, 4)
            regs[rb] = fu
        else:
            fu = words[:, o:o + 384].view(kb, 3, 32, 4).permute(0, 2, 1, 3).reshape(kb, 32, 12)
            a = fu[..., 0::3]
            b = fu[..., 1::3]
            c = fu[..., 2::3]
            r0 = (a & D_MASK) | K_BITS
            r1 = (b & D_MASK) | K_BITS
            r2 = (c & D_MASK) | K_BITS
            r3 = ((_rotr(a, 12) ^ _rotr(b, 8) ^ _rotr(c, 4)) & D_MASK) | K_BITS
            regs[rb] = torch.stack([r0, r1, r2, r3], -1).permute(0, 2, 1, 3)
    h = torch.empty(nb16, 2, 8, kb, 4, 2, 4, 2, dtype=torch.int64, device=dev)
    rr = regs.view(nb16, kb, 4, 8, 4, 4)
    for ri, (rowhalf, khalf) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        x = rr[..., ri].permute(0, 3, 1, 2, 4)
        h[:, rowhalf, :, :, :, khalf, :, 0] = x & 0xFFFF
        h[:, rowhalf, :, :, :, khalf, :, 1] = (x >> 16) & 0xFFFF
    h = h.view(n, k)
    e0 = enc["e0"].to(torch.int64).unsqueeze(1)
    raw_row = enc["raw_block"].repeat_interleave(enc["block_rows"]).unsqueeze(1)
    ed = (h >> 7) & 0xFF
    true_bits = (h & 0x807F) | ((ed - E_BASE + e0) << 7)
    out = torch.where(raw_row, h, true_bits)
    rp = enc["esc_rowptr"].to(torch.int64)
    rows = torch.repeat_interleave(torch.arange(n, device=dev), rp[1:] - rp[:-1])
    out[rows, enc["esc_col"].to(torch.int64)] = enc["esc_val"].to(torch.int64) & 0xFFFF
    out = torch.where(out >= 2**15, out - 2**16, out).to(torch.int16)
    return out.view(torch.bfloat16)


def selfcheck(w, enc):
    d = decode_bf12_ref(enc)
    bad = int((d.view(torch.int16) != w.contiguous().view(torch.int16)).sum())
    if bad:
        raise RuntimeError(f"BF12 self-check failed: {bad} of {w.numel()} weights differ")
    return True

def bf12_patches(enc, rows):
    n, k = enc["N"], enc["K"]
    kbn = k // 64
    dev = enc["e0"].device
    rp = enc["esc_rowptr"].to(torch.int64)
    row = torch.repeat_interleave(torch.arange(n, device=dev), rp[1:] - rp[:-1])
    col = enc["esc_col"].to(torch.int64)
    bits = enc["esc_val"].to(torch.int64) & 0xFFFF
    sh = 112 - enc["e0"].to(torch.int64)[row]
    pow2 = lambda e: ((e + 1023) << 52).view(torch.float64)
    f32 = torch.where(bits >= 0x8000, (bits << 16) - (1 << 32), bits << 16).to(torch.int32).view(torch.float32)
    ws = f32.to(torch.float64) * pow2(sh)
    wsb = ws.to(torch.float32).to(torch.bfloat16)
    back = (wsb.to(torch.float64) * pow2(-sh)).to(torch.float32).to(torch.bfloat16)
    if not torch.equal(back.view(torch.int16).to(torch.int64) & 0xFFFF, bits) or not torch.equal(wsb.to(torch.float64), ws):
        return None
    kb, kk = col // 64, col % 64
    r16, k16 = row % 16, kk % 16
    sel = ((row % rows) // 64) * 4 + (row % 64) // 16
    word = ((wsb.view(torch.int16).to(torch.int64) & 0xFFFF) | (((r16 % 8) * 4 + (k16 % 8) // 2) << 16)
            | ((r16 // 8 + 2 * (k16 // 8)) << 21) | ((k16 % 2) << 23) | ((kk // 16) << 24) | (sel << 26))
    units = (n // rows) * kbn
    nsel = rows // 16
    unit = (row // rows) * kbn + kb
    key = sel * units + unit
    order = torch.argsort(key, stable=True)
    cnt = torch.bincount(key, minlength=nsel * units).view(nsel, units)
    off = torch.zeros(nsel, units + 1, dtype=torch.int64, device=dev)
    off[:, 1:] = cnt.cumsum(1)
    off += (cnt.sum(1).cumsum(0) - cnt.sum(1)).unsqueeze(1)
    return [off.flatten().to(torch.int32), ((unit << 32) | word)[order].contiguous()]


def bf12_block(wt, on=True):
    wt = wt.contiguous()
    none = [torch.empty(0, dtype=torch.int32, device=wt.device) for _ in range(8)]
    if not on:
        return none
    enc = encode_bf12(wt)
    selfcheck(wt, enc)
    assert enc["block_rows"] == 64 and enc["kb_stride"] * (enc["K"] // 64) == enc["stream"].numel()
    if enc["n_raw_blocks"]:
        return none
    t64, t128 = bf12_patches(enc, 64), bf12_patches(enc, 128)
    if t64 is None or t128 is None:
        return none
    return [enc["stream"], enc["fu_off"][0::4].to(torch.int64).contiguous(), enc["raw_block"].to(torch.int32).contiguous(),
            enc["e0"]] + t64 + t128

Q8_C, Q8_NST, Q8_EHDR = 128, 18, 80


def qkv8_pack(enc):
    assert enc["N"] == 2304 and enc["K"] == 8192 and enc["n_raw_blocks"] == 0
    f = enc["stream"].view(128, 144, 1536)
    dev = f.device
    b = torch.arange(Q8_C, device=dev)
    out = torch.empty(Q8_NST, Q8_C, 8, 1536, dtype=torch.uint8, device=dev)
    for j in range(Q8_NST):
        if j < 2:
            tile, kb0 = 128 + b // 8, 16 * (b % 8) + 8 * j
        else:
            tile, kb0 = b, torch.full_like(b, 8 * (j - 2))
        kbs = kb0.unsqueeze(1) + torch.arange(8, device=dev).unsqueeze(0)
        out[j] = f[kbs, tile.unsqueeze(1).expand(-1, 8)]
    return out.view(-1)


BQ_G, BQ_S, BQ_TPC, BQ_KBS = 16, 8, 9, 16


def bf12q_pack(enc):
    assert enc["N"] == BQ_G * BQ_TPC * 16 and enc["K"] == BQ_S * BQ_KBS * 64 and enc["n_raw_blocks"] == 0
    f = enc["stream"].view(BQ_S, BQ_KBS, BQ_G, BQ_TPC, 1536)
    return f.permute(1, 0, 2, 3, 4).contiguous().view(-1)


def _residual(gate):
    w = gate.float() / RESIDUAL_TEMPERATURE
    beta = torch.sigmoid(w)
    alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=RESIDUAL_GATE_EPS))
    return alpha.contiguous(), beta.contiguous()


def _tiles(w):
    n, k = w.shape
    return w.reshape(n // 64, 64, k // 64, 64).permute(0, 2, 1, 3).contiguous().view(n, k)


def _swz(wt):
    n, k = wt.shape
    b = wt.reshape(-1, 64, 8, 8)
    r = torch.arange(64, device=wt.device)[:, None]
    c = torch.arange(8, device=wt.device)[None, :]
    return b[:, r, c ^ (r & 7)].reshape(n, k).contiguous()


def _qkv_bf12(wq):
    dev = wq.device
    enc = encode_bf12(wq.contiguous(), esc_threshold=1.0)
    selfcheck(wq, enc)
    ent = (enc["esc_col"].to(torch.int64) << 16) | (enc["esc_val"].to(torch.int64) & 0xFFFF)
    ent = torch.where(ent >= 2**31, ent - 2**32, ent).to(torch.int32)
    if ent.numel() == 0:
        ent = torch.zeros(1, dtype=torch.int32, device=dev)
    return [qkv8_pack(enc), enc["e0"].contiguous(), enc["esc_rowptr"].contiguous(), ent.contiguous(),
            torch.zeros(16 * 8 * 16 * 8, dtype=torch.int64, device=dev), torch.zeros(128, dtype=torch.int32, device=dev),
            bf12q_pack(enc), torch.zeros(128 * 144 * 32, dtype=torch.float32, device=dev),
            torch.zeros(128, dtype=torch.int32, device=dev)]


def prepare(weights):
    dev = weights["qkv_gate"].device
    nsm = torch.cuda.get_device_properties(dev).multi_processor_count
    one = lambda v: (1.0 + v.float()).contiguous()
    al1, be1 = _residual(weights["attn_residual_gate"])
    al2, be2 = _residual(weights["ffn_residual_gate"])
    router = weights["router"].float()
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    rp = torch.cat((hi, lo, weights["pooler"].to(torch.bfloat16)), 0)
    w = [_tiles(weights["qkv_gate"]), _tiles(weights["o"]), _tiles(rp), _tiles(weights["unpooler"]), None, None,
         al1, be1, one(weights["pre_ffn_norm"]), weights["router_bias"].float().contiguous(), one(weights["pre_expert_norm"]),
         None, None,
         weights["w13_gs"].float().contiguous(), weights["w2_gs"].float().contiguous(),
         weights["post_expert_norm"].contiguous(), one(weights["post_ffn_norm"]), al2, be2,
         one(weights["next_pre_attn_norm"]), None, None,
         None,
         torch.zeros(5 * (6 << 20), dtype=torch.float32, device=dev),
         torch.zeros(5 * 2 * nsm, dtype=torch.int32, device=dev),
         _ext.wg_tile(weights["qkv_gate"].contiguous()), _ext.wg_tile(weights["o"].contiguous()),
         _ext.wg_tile(torch.cat((hi, lo), 1).contiguous()),
         _ext.wg_tile(weights["pooler"].contiguous()), _ext.wg_tile(weights["unpooler"].contiguous()),
         None, None, None,
         torch.zeros(8, dtype=torch.int32, device=dev),
         None,
         _ext.sm_tile(weights["o"].contiguous()), _ext.sm_tile(weights["unpooler"][:1024].contiguous()),
         torch.zeros(64 * 8192, dtype=torch.float32, device=dev), torch.zeros(8192 // 64, dtype=torch.int32, device=dev),
         torch.zeros(64 * 1024, dtype=torch.float32, device=dev), torch.zeros(1024 // 64, dtype=torch.int32, device=dev),
         _ext.sm_tile(weights["qkv_gate"].contiguous()), torch.zeros(64 * 2304, dtype=torch.float32, device=dev),
         torch.zeros(2304 // 64, dtype=torch.int32, device=dev),
         _ext.wg_tile(rp.contiguous()),
         torch.zeros(256 * 4 * 64 + 256 * 2, dtype=torch.int64, device=dev), torch.zeros(2, dtype=torch.int32, device=dev),
         torch.zeros(256 * 4 * 64 + 256 * 2, dtype=torch.int64, device=dev), torch.zeros(2, dtype=torch.int32, device=dev),
         torch.zeros(32 * 128 * 4, dtype=torch.int64, device=dev), torch.zeros(4, dtype=torch.int32, device=dev),
         torch.zeros(32 * 128 * 4, dtype=torch.int64, device=dev), torch.zeros(4, dtype=torch.int32, device=dev),
         None,
         torch.zeros(_ext.moe_small_ws_bytes(), dtype=torch.uint8, device=dev),
         torch.zeros(0, dtype=torch.int64, device=dev),
         torch.zeros(256 * 4 * 64 + 256 * 2, dtype=torch.int64, device=dev), torch.zeros(4, dtype=torch.int32, device=dev),
         moe_layout2_repack(weights["w13"], weights["w13_sf"], moe_layout2_w13_perm(weights["w13"].shape[1], dev)),
         moe_layout2_repack(weights["w2"], weights["w2_sf"]),
         torch.empty(_ext.w7_tail_floats(256, 4608), dtype=torch.float32, device=dev),
         torch.zeros(128, dtype=torch.int32, device=dev),
         torch.zeros(_ext.moe_small37_ws_bytes(), dtype=torch.uint8, device=dev),
         rp.contiguous(),
         torch.zeros(256 * 4 * 64 + 256 * 2, dtype=torch.int64, device=dev), torch.zeros(4, dtype=torch.int32, device=dev)]
    w += bf12_block(weights["o"], BF12_O)
    w += bf12_block(weights["unpooler"][:1024], BF12_UNP)
    w += bf12_block(weights["unpooler"], BF12_UNP)
    w += bf12_block(rp, BF12_RP)
    w += [wide_from_tall(w[58]), torch.empty(_ext.moe_r3_ws_bytes(), dtype=torch.uint8, device=dev)]
    w += [torch.empty(_ext.pam_moe_ws_bytes(), dtype=torch.uint8, device=dev)]
    w += [torch.zeros(0, dtype=torch.int64, device=dev)]
    w += _qkv_bf12(weights["qkv_gate"])
    w += [torch.zeros(32 * 8, dtype=torch.int64, device=dev), torch.zeros(64, dtype=torch.int32, device=dev)]
    w += [weights["qkv_gate"].contiguous(), weights["unpooler"].contiguous()]
    w += [weights["o"].to(torch.bfloat16).contiguous(), rp.contiguous()]
    w += [torch.zeros(512, dtype=torch.int64, device=dev)]
    w += [torch.zeros(8 * 128 * 4 + 16 * 8 * 528 + 8, dtype=torch.int64, device=dev)]
    w += [torch.zeros(_ext.rp_pk_bytes() if w[90].numel() > 0 and w[94].numel() > 0 else 0, dtype=torch.uint8, device=dev)]
    if w[119].numel() > 0:
        _ext.rp_pk_build(w[94], w[95], w[96], w[97], w[119])
    w += [torch.zeros(4 * 128 * 4, dtype=torch.float32, device=dev)]
    _ext.pam_moe_init(w[100])
    _ext.moe_r3_init(w[99])
    _ext.moe_small_init(w[54])
    _ext.moe_small37_init(w[62])
    w[22] = torch.zeros(_ext.moe_large_ws_bytes(MOE_MAX_TOKENS), dtype=torch.uint8, device=dev)
    w[32] = _swz(w[1])
    w[34] = _swz(w[0])
    w[30] = _swz(w[2])
    w[31] = _swz(w[3])
    w = [t if t is not None else torch.empty(0, device=dev) for t in w]
    torch.cuda.synchronize()
    return {"w": w, "moe_max": MOE_MAX_TOKENS, "bufs": {}, "old_ws": []}


def _split_q(data, state):
    cfg = data["config"]
    B, L, H = cfg["batch"], cfg["q_len"], cfg["hidden"]
    T, dev = B * L, data["stream"].device
    out = torch.empty(T, H, dtype=torch.bfloat16, device=dev)
    st = torch.empty(T, H, dtype=torch.float32, device=dev)
    ids = torch.empty(T, 8, dtype=torch.int32, device=dev)
    sl = data["seq_lens"]
    ar = lambda n: torch.arange(n, device=dev)
    if cfg["window"] == 0:
        nv = L if (L > 8 or (T <= 8) == (8 * B <= 8)) else 0
    else:
        nv = L if L % 8 == 0 else (0 if T <= 264 else 8 * (L // 8))
    for kind in ("v", "d"):
        if kind == "v":
            if nv == 0:
                continue
            m = -(-nv // 8)
            n_req, q = B * m, 8
            k = 1 if (T <= 8) == (8 * n_req <= 8) else 2
            tok = (ar(8 * m).clamp(max=nv - 1)).view(m, 8)
            src = (ar(B)[:, None, None] * L + tok).reshape(-1)
            d_sl = sl if m == 1 else (sl[:, None] + 8 * ar(m).to(sl.dtype)).reshape(-1)
            idx = (ar(B)[:, None] * L + ar(nv)).reshape(-1)
            keep = (ar(B)[:, None] * (8 * m) + ar(nv)).reshape(-1)
            rows = m
        else:
            nd = L - nv
            if nd == 0:
                continue
            n_req, q = B * nd, 1
            k = 1 if (T <= 8) == (n_req <= 8) else -(-9 // n_req)
            src = (ar(B)[:, None] * L + nv + ar(nd)).reshape(-1)
            d_sl = ((sl + nv)[:, None] + ar(nd).to(sl.dtype)).reshape(-1)
            idx = src
            keep = ar(n_req)
            rows = nd
        d = dict(data)
        rep = src.repeat(k)
        for key in ("attn_input", "stream", "positions", "cache_loc"):
            d[key] = data[key].index_select(0, rep)
        d["seq_lens"] = d_sl.repeat(k)
        pt = data["page_table"] if rows == 1 else data["page_table"].repeat_interleave(rows, dim=0)
        d["page_table"] = pt.repeat(k, 1)
        d["config"] = {**cfg, "batch": k * n_req, "q_len": q, "tokens": k * n_req * q}
        if rows > 1:
            kernel_fn({**d, "_front": 1}, state)
            d["seq_lens"] = d["seq_lens"].clone()
        o, s2, e = kernel_fn(d, state)
        out.index_copy_(0, idx, o.index_select(0, keep))
        st.index_copy_(0, idx, s2.index_select(0, keep))
        ids.index_copy_(0, idx, e.index_select(0, keep))
    return out, st, ids


CALL_MAXT = 1024


def _chunked(data, state, nb):
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    outs = []
    for b0 in range(0, B, nb):
        b1 = min(B, b0 + nb)
        d = dict(data)
        for key in ("attn_input", "stream", "positions", "cache_loc"):
            d[key] = data[key][b0 * L:b1 * L].clone()
        d["seq_lens"] = data["seq_lens"][b0:b1].clone()
        d["page_table"] = data["page_table"][b0:b1].clone()
        d["config"] = {**cfg, "batch": b1 - b0, "tokens": (b1 - b0) * L}
        outs.append(kernel_fn(d, state))
    return tuple(torch.cat([o[i] for o in outs], 0) for i in range(3))


def kernel_fn(data, state):
    cfg = data["config"]
    L = cfg["q_len"]
    per = L if L in (1, 8) else 8 * (-(-L // 8))
    if cfg["batch"] * per > CALL_MAXT and cfg["batch"] > 1:
        n = -(-cfg["batch"] // max(1, CALL_MAXT // per))
        return _chunked(data, state, -(-cfg["batch"] // n))
    if L not in (1, 8):
        return _split_q(data, state)
    assert cfg["head_dim"] == 64 and cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2
    T = cfg["tokens"]
    if T not in state["bufs"]:
        dev = data["stream"].device
        state["bufs"][T] = (torch.zeros(T * (2304 + 8192 + 4608 + 8192), dtype=torch.float32, device=dev),
                            torch.zeros(256 * cfg["batch"] + 1024, dtype=torch.int32, device=dev))
    buf, tickets = state["bufs"][T]
    if T > state["moe_max"]:
        mt = 1 << (T - 1).bit_length()
        state["moe_max"] = mt
        state["old_ws"].append(state["w"][22])
        state["w"][22] = torch.zeros(_ext.moe_large_ws_bytes(mt), dtype=torch.uint8, device=data["stream"].device)
    kc, vc, pt, ps = data["k_cache"], data["v_cache"], data["page_table"], cfg["page_size"]
    if ps & (ps - 1):
        idx = torch.arange(pt.shape[1] * ps, device=pt.device, dtype=torch.int64)
        pg = pt[:, idx // ps].to(torch.int64)
        pt = torch.where(pg >= 0, pg * ps + idx % ps, torch.full_like(pg, -1)).to(torch.int32).contiguous()
        kc = kc.view(-1, 1, kc.shape[2], kc.shape[3])
        vc = vc.view(-1, 1, vc.shape[2], vc.shape[3])
        ps = 1
    return tuple(_ext.layer_forward(
        data["attn_input"].contiguous(), data["stream"].contiguous(), kc, vc,
        data["positions"], data["cache_loc"], data["seq_lens"], pt, data["k_scale"],
        data["v_scale"], data["local_start"], state["w"], buf, tickets, cfg["batch"], cfg["q_len"], cfg["window"],
        ps, cfg["rope_theta"], cfg["sm_scale"], cfg["qk_scale_factor"],
        ROUTER_MULTIPLIER, ROUTE_SCALE, ROUTE_EPS, -1 if data.get("_front") else state["moe_max"]))
