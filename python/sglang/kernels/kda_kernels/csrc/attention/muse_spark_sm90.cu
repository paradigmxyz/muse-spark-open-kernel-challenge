// Muse Spark attention on SM90: target verify and full-attention prefill.
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include "../muse_spark_sm90_common.cuh"
#include <cooperative_groups.h>
#include <cstdint>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#define DEVI __device__ __forceinline__

namespace verify {

constexpr int G = 8;
constexpr int BN = 64;
constexpr int RING = BN * 128;

struct Params {
  const __nv_bfloat16* qkv;
  uint8_t* kc;
  uint8_t* vc;
  const int* pt;
  const int* seq_lens;
  const int64_t* loc;
  const float* inv_freq;
  const float* k_scale;
  const float* v_scale;
  __nv_bfloat16* out;
  float* pacc;
  float* pm;
  float* pl;
  int* cnt;
  int max_pages, splits, hq, hkv, window, rope, mode;
  int batch, fw, pen;
  float scale_log2;
};

DEVI uint32_t ldg_now(const void* ptr) {
  uint32_t v;
  asm volatile("ld.global.b32 %0, [%1];" : "=r"(v) : "l"(ptr));
  return v;
}
DEVI __nv_bfloat162 ldg_bf2(const void* ptr) {
  const uint32_t v = ldg_now(ptr);
  return *reinterpret_cast<const __nv_bfloat162*>(&v);
}
DEVI int64_t ldg64_now(const void* ptr) {
  int64_t v;
  asm volatile("ld.global.b64 %0, [%1];" : "=l"(v) : "l"(ptr));
  return v;
}
DEVI uint4 ldg128_now(const void* ptr) {
  uint4 v;
  asm volatile("ld.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
  return v;
}
DEVI void cp16(uint32_t dst, const void* src, int bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
}
DEVI void cp4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(dst), "l"(src) : "memory");
}
DEVI void cp_commit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}
template <int N>
DEVI void cp_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}
DEVI void ldsm4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}
DEVI void ldsm4t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}
DEVI void stsm4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile(
      "stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
      : "memory");
}
DEVI uint32_t lds32(uint32_t addr) {
  uint32_t v;
  asm volatile("ld.shared.b32 %0, [%1];" : "=r"(v) : "r"(addr));
  return v;
}
DEVI void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};"
      : ACC4(c, 0)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEVI void cp_mbar_arrive(uint32_t bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(bar) : "memory");
}
DEVI void named_sync(int id, int threads) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(threads) : "memory");
}
template <int N>
DEVI void fence_regs(float (&d)[N][4]) {
#pragma unroll
  for (int n = 0; n < N; ++n)
#pragma unroll
    for (int e = 0; e < 4; ++e)
      asm volatile("" : "+f"(d[n][e])::"memory");
}
#define D32(d)                                                                                                 \
  "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]),     \
      "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), \
      "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), \
      "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), \
      "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
#define DLIST                                                                                                       \
  "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, " \
  "%24, %25, %26, %27, %28, %29, %30, %31}"
template <int ACC>
DEVI void wg_ss8(float (&d)[8][4], uint64_t da, uint64_t db) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %34, 0;\n"
      " wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " DLIST ", %32, %33, p, 1, 1;\n}\n"
      : D32(d)
      : "l"(da), "l"(db), "n"(ACC));
}
DEVI void wg_rs8(float (&d)[9][4], const uint32_t (&a)[4], uint64_t db) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %41, 0;\n"
      " wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, "
      "%11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
      "%32, %33, %34, %35}, {%36, %37, %38, %39}, %40, p, 1, 1;\n}\n"
      : D32(d), "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
DEVI float sigmoid(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(1.f + ex2(-1.44269504088896341f * x)));
  return y;
}
DEVI uint32_t h2(float lo, float hi) {
  __half2 v = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}
DEVI void cvt4(uint32_t w, uint32_t& lo, uint32_t& hi) {
  asm("{\n .reg .b16 a, b;\n mov.b32 {a, b}, %2;\n cvt.rn.f16x2.e4m3x2 %0, a;\n cvt.rn.f16x2.e4m3x2 %1, b;\n}"
      : "=r"(lo), "=r"(hi)
      : "r"(w));
}
DEVI uint32_t fp8x2_to_h2(uint16_t two) {
  uint32_t r;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(two));
  return r;
}
DEVI uint16_t f2_to_fp8x2(float lo, float hi) {
  return static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3));
}
DEVI float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
DEVI float quad_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
DEVI float quad_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v + __shfl_xor_sync(0xffffffffu, v, 2);
}
DEVI uint32_t at128(uint32_t base, int row, int chunk) {
  return base + row * 128 + ((chunk ^ (row & 7)) << 4);
}
DEVI uint32_t at256(uint32_t base, int row, int chunk) {
  return base + row * 256 + ((chunk ^ (row & 7)) << 4);
}

template <int VT>
struct VSL {
  static constexpr int L = 8;
  static constexpr int GL = G * L;
  static constexpr int MTH = GL / 16;
  static constexpr int WARPS = 2 * MTH;
  static constexpr int THREADS = WARPS * 32;
  static constexpr int STAGES = 4;
  static constexpr int DIST = STAGES - 2;
  static constexpr int QROWS = 2 * MTH * 16;
  static constexpr int OFF_VT = STAGES * 2 * RING;
  static constexpr int VTB = 72 * 128;
  static constexpr int VTILES = VT;
  static constexpr int IDXR = 2 * STAGES;
  static constexpr int OFF_IDX = OFF_VT + VTILES * VTB;
  static constexpr int OFF_ROPE = OFF_IDX + IDXR * BN * 4;
  static constexpr int OFF_NEW = OFF_ROPE + 8 * 32 * 8;
  static constexpr int GPRE = VT == 2 ? 4 : 0;
  static constexpr int OFF_GATE = OFF_NEW + 16 * 128;
  static constexpr int OFF_QS = OFF_GATE + GPRE * WARPS * 32 * 4;
  static_assert(OFF_QS % 1024 == 0, "swizzled Q tile");
  static constexpr int SMEM = OFF_QS + 64 * 128 + 1024;
  static constexpr int ROWS = 2 * GL;
  static constexpr int PART = 68;
  static_assert(ROWS * PART * 4 <= STAGES * 2 * RING, "partial state inside the ring");
};
using VS = VSL<2>;

DEVI float2 norm_rope_tab(float x0, float x1, const float2* cs, int rope) {
  const float inv = rsqrtf(warp_sum(x0 * x0 + x1 * x1) / 64.f + 1e-5f);
  x0 = bf16r(x0 * inv);
  x1 = bf16r(x1 * inv);
  if (rope) {
    const float2 r = *cs;
    const float y0 = x0 * r.x - x1 * r.y;
    x1 = bf16r(x0 * r.y + x1 * r.x);
    x0 = bf16r(y0);
  }
  return make_float2(x0, x1);
}

struct State {
  float m_lo = -INFINITY, m_hi = -INFINITY;
  float acc[9][4];
};

constexpr float PK = 8.f;
constexpr float LAG = 0.75f;

template <int NT, bool MASK, bool TAIL, bool APPLY = true>
DEVI void softmax_step(
    State& st,
    float (&s)[NT][4],
    int kb,
    int lane,
    int base_pos,
    int hi,
    int window,
    int old_lo,
    int old_hi,
    int jlo,
    int jhi,
    float scale,
    float& c_lo,
    float& c_hi) {
  const int t4 = lane & 3;
  float mx_lo = -INFINITY, mx_hi = -INFINITY;
#pragma unroll
  for (int n = 0; n < NT; ++n) {
    if (MASK) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int k = kb + n * 8 + 2 * t4 + (e & 1);
        bool ok;
        if (TAIL) {
          ok = k < VS::L && k <= (e < 2 ? jlo : jhi);
        } else {
          const int t = base_pos + k;
          ok = t < hi && (window == 0 || t >= (e < 2 ? old_lo : old_hi));
        }
        s[n][e] = ok ? s[n][e] : -INFINITY;
      }
    }
    mx_lo = fmaxf(mx_lo, fmaxf(s[n][0], s[n][1]));
    mx_hi = fmaxf(mx_hi, fmaxf(s[n][2], s[n][3]));
  }
  const float mn_lo = fmaxf(st.m_lo, quad_max(mx_lo) * scale), mn_hi = fmaxf(st.m_hi, quad_max(mx_hi) * scale);
  const float b_lo = mn_lo == -INFINITY ? 0.f : mn_lo, b_hi = mn_hi == -INFINITY ? 0.f : mn_hi;
  const float a_lo = ex2(st.m_lo - b_lo), a_hi = ex2(st.m_hi - b_hi);
  st.m_lo = mn_lo;
  st.m_hi = mn_hi;
#pragma unroll
  for (int n = 0; n < NT; ++n)
#pragma unroll
    for (int e = 0; e < 4; ++e)
      s[n][e] = ex2(fmaf(s[n][e], scale, PK - (e < 2 ? b_lo : b_hi)));
  c_lo = a_lo;
  c_hi = a_hi;
  if constexpr (APPLY) {
#pragma unroll
    for (int n = 0; n < 9; ++n) {
      st.acc[n][0] *= a_lo;
      st.acc[n][1] *= a_lo;
      st.acc[n][2] *= a_hi;
      st.acc[n][3] *= a_hi;
    }
  }
}

template <bool MASK, bool APPLY = true>
DEVI bool softmax_lag(
    State& st,
    float (&s)[8][4],
    int lane,
    int base_pos,
    int hi,
    int window,
    int old_lo,
    int old_hi,
    float scale,
    float& c_lo,
    float& c_hi) {
  if (__any_sync(0xffffffffu, st.m_lo == -INFINITY || st.m_hi == -INFINITY)) {
    softmax_step<8, MASK, false, APPLY>(st, s, 0, lane, base_pos, hi, window, old_lo, old_hi, 0, 0, scale, c_lo, c_hi);
    return true;
  }
  const int t4 = lane & 3;
  const float b_lo = PK - st.m_lo, b_hi = PK - st.m_hi;
  float mx_lo = -INFINITY, mx_hi = -INFINITY;
#pragma unroll
  for (int n = 0; n < 8; ++n) {
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      if (MASK) {
        const int t = base_pos + n * 8 + 2 * t4 + (e & 1);
        if (!(t < hi && (window == 0 || t >= (e < 2 ? old_lo : old_hi)))) s[n][e] = -INFINITY;
      }
      if (e < 2)
        mx_lo = fmaxf(mx_lo, s[n][e]);
      else
        mx_hi = fmaxf(mx_hi, s[n][e]);
      s[n][e] = ex2(fmaf(s[n][e], scale, e < 2 ? b_lo : b_hi));
    }
  }
  mx_lo = quad_max(mx_lo) * scale;
  mx_hi = quad_max(mx_hi) * scale;
  const bool resc = !__all_sync(0xffffffffu, mx_lo <= st.m_lo + LAG && mx_hi <= st.m_hi + LAG);
  if (resc) {
    const float mn_lo = fmaxf(st.m_lo, mx_lo), mn_hi = fmaxf(st.m_hi, mx_hi);
    c_lo = ex2(st.m_lo - mn_lo);
    c_hi = ex2(st.m_hi - mn_hi);
    st.m_lo = mn_lo;
    st.m_hi = mn_hi;
#pragma unroll
    for (int n = 0; n < 9; ++n) {
      if (n < 8) {
        s[n][0] *= c_lo;
        s[n][1] *= c_lo;
        s[n][2] *= c_hi;
        s[n][3] *= c_hi;
      }
      if constexpr (APPLY) {
        st.acc[n][0] *= c_lo;
        st.acc[n][1] *= c_lo;
        st.acc[n][2] *= c_hi;
        st.acc[n][3] *= c_hi;
      }
    }
  }
  return resc;
}

DEVI void rescale(float (&acc)[9][4], float c_lo, float c_hi) {
#pragma unroll
  for (int n = 0; n < 9; ++n) {
    acc[n][0] *= c_lo;
    acc[n][1] *= c_lo;
    acc[n][2] *= c_hi;
    acc[n][3] *= c_hi;
  }
}

DEVI void pack_p8(const float (&s)[8][4], uint32_t (&pa)[2][4]) {
#pragma unroll
  for (int kk = 0; kk < 2; ++kk)
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int n = 4 * kk + 2 * c;
      pa[kk][2 * c] = e4m3x4(s[n][0], s[n][1], s[n + 1][0], s[n + 1][1]);
      pa[kk][2 * c + 1] = e4m3x4(s[n][2], s[n][3], s[n + 1][2], s[n + 1][3]);
    }
}

DEVI void qk_wg(float (&s)[8][4], uint32_t qh, uint32_t kh) {
  wg_fence();
  wg_ss8<0>(s, desc_k(qh), desc_k(kh));
  wg_ss8<1>(s, desc_k(qh + 32), desc_k(kh + 32));
  wg_commit();
}
DEVI void pv_wg(float (&acc)[9][4], const uint32_t (&pa)[2][4], uint32_t vt) {
  wg_fence();
  wg_rs8(acc, pa[0], desc_k(vt));
  wg_rs8(acc, pa[1], desc_k(vt + 32));
  wg_commit();
}
template <int ROWS>
DEVI bool cross_cluster(
    const Params& p,
    int bp,
    int orow,
    int lane,
    float& mmax,
    float& lsum,
    float& o0,
    float& o1,
    int ncl,
    int cl,
    int64_t off = 0) {
  const int64_t prow = off + ((int64_t)bp * ncl + cl) * ROWS + orow;
  if (lane == 0) {
    p.pm[prow] = mmax;
    p.pl[prow] = lsum;
  }
  reinterpret_cast<float2*>(p.pacc + prow * 64)[lane] = make_float2(o0, o1);
  __threadfence();
  __syncwarp();
  int prev = 0;
  if (lane == 0) prev = atomicAdd(p.cnt + bp * ROWS + orow, 1);
  prev = __shfl_sync(0xffffffffu, prev, 0);
  if (prev != ncl - 1) return false;
  __threadfence();
  const int64_t base = off + (int64_t)bp * ncl * ROWS + orow;
  float mq = -INFINITY, lq = 0.f;
  if (lane < ncl) {
    mq = __ldcg(p.pm + base + (int64_t)lane * ROWS);
    lq = __ldcg(p.pl + base + (int64_t)lane * ROWS);
  }
  float2 a[16];
#pragma unroll
  for (int q = 0; q < 16; ++q)
    a[q] = q < ncl ? __ldcg(reinterpret_cast<const float2*>(p.pacc + (base + (int64_t)q * ROWS) * 64) + lane)
                   : make_float2(0.f, 0.f);
  float mm = mq;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    mm = fmaxf(mm, __shfl_xor_sync(0xffffffffu, mm, o));
  const float wq = lane < ncl && mq != -INFINITY ? ex2(mq - mm) : 0.f;
  lsum = warp_sum(lq * wq);
  o0 = o1 = 0.f;
#pragma unroll
  for (int q = 0; q < 16; ++q) {
    const float w = __shfl_sync(0xffffffffu, wq, q);
    o0 += a[q].x * w;
    o1 += a[q].y * w;
  }
  mmax = mm;
  if (lane == 0) p.cnt[bp * ROWS + orow] = 0;
  return true;
}

template <int PAGE>
__global__ void __launch_bounds__(VS::THREADS, 2) attn_kernel(Params p) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
  using S = VS;
  constexpr int L = S::L;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  const uint32_t sbase = smem_u32(smem);
  const uint32_t svt = sbase + S::OFF_VT, sqs = sbase + S::OFF_QS;
  const int split = blockIdx.x, b = blockIdx.y, pair = blockIdx.z;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int kv0 = 2 * pair;
  const int row_w = p.hkv * 64;
  const int qkv_w = (2 * p.hq + 2 * p.hkv) * 64;
  const int seq = static_cast<int>(ldg_now(p.seq_lens + b));
  static_assert(S::QROWS == 2 * S::GL && S::THREADS == 2 * S::QROWS, "two threads per query row");
  const int qp = tid >> 1, qhalf = tid & 1;
  const int q_hq = qp / S::GL, q_g = qp % G, q_j = (qp / G) % L, q_r = q_g * L + q_j;
  uint4 xq4[4];
  {
    const uint4* src = reinterpret_cast<const uint4*>(
        p.qkv + (int64_t)(b * L + q_j) * qkv_w + ((kv0 + q_hq) * G + q_g) * 64 + 32 * qhalf);
#pragma unroll
    for (int c = 0; c < 4; ++c)
      xq4[c] = ldg128_now(src + c);
  }
  const bool last = split == p.splits - 1;
  constexpr int NPW = (2 * L + S::WARPS - 1) / S::WARPS;
  __nv_bfloat162 xk[NPW], xv[NPW];
#pragma unroll
  for (int k = 0; k < NPW; ++k) {
    const int nr = warp + k * S::WARPS;
    if (last && nr < 2 * L) {
      const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(p.qkv + ((int64_t)b * L + (nr >> 1)) * qkv_w);
      xk[k] = ldg_bf2(src + ((p.hq + kv0 + (nr & 1)) * 64) / 2 + lane);
      xv[k] = ldg_bf2(src + ((p.hq + p.hkv + kv0 + (nr & 1)) * 64) / 2 + lane);
    }
  }
  int64_t locv[NPW];
#pragma unroll
  for (int k = 0; k < NPW; ++k) {
    const int nr = warp + k * S::WARPS;
    locv[k] = last && nr < 2 * L ? ldg64_now(p.loc + (int64_t)b * L + (nr >> 1)) : 0;
  }
  const float k_scale = __uint_as_float(ldg_now(p.k_scale)), v_scale = __uint_as_float(ldg_now(p.v_scale));
  const float invf = p.rope ? __uint_as_float(ldg_now(p.inv_freq + tid % 32)) : 0.f;
  const float scale = k_scale * p.scale_log2;
  const uint32_t sgate = sbase + S::OFF_GATE;
  {
    namespace cg = cooperative_groups;
    const int ranks = static_cast<int>(cg::this_cluster().num_blocks()),
              rank = static_cast<int>(cg::this_cluster().block_rank());
#pragma unroll
    for (int k = 0; k < S::GPRE; ++k) {
      const int orow = rank + (warp + k * S::WARPS) * ranks;
      if (p.mode != 2 && orow < S::ROWS) {
        const int oh = orow / S::GL, r = orow % S::GL;
        cp4(sgate + ((warp + k * S::WARPS) * 32 + lane) * 4,
            p.qkv + ((int64_t)b * L + r % L) * qkv_w + (p.hq + 2 * p.hkv + (kv0 + oh) * G + r / L) * 64 + 2 * lane);
      }
    }
  }

  const int first = p.window > 0 ? max(seq - p.window + 1, 0) : 0;
  const int chunk = ((seq - first + p.splits - 1) / p.splits + BN - 1) / BN * BN;
  const int lo = first + split * chunk;
  const int hi = min(seq, lo + chunk);
  const int n_st = hi > lo ? (hi - lo + BN - 1) / BN : 0;
  const int* pages0 = p.pt + (int64_t)b * p.max_pages;
  int rowp[S::STAGES];
#pragma unroll
  for (int st = 0; st < S::STAGES; ++st) {
    const int t = lo + st * BN + tid / (S::THREADS / BN);
    rowp[st] = -1;
    if (st < n_st && t < hi)
      rowp[st] = PAGE == 1 ? static_cast<int>(ldg_now(pages0 + t))
                           : static_cast<int>(ldg_now(pages0 + t / PAGE)) * PAGE + t % PAGE;
  }

  constexpr int TPK = S::THREADS / BN;
  constexpr int CH = 8 / TPK;
  const int my_key = tid / TPK, my_c0 = (tid % TPK) * CH;
  const int* pages = p.pt + (int64_t)b * p.max_pages;
  const uint32_t sidx = sbase + S::OFF_IDX;
  const int* idx_s = reinterpret_cast<const int*>(smem + S::OFF_IDX);
  auto issue_idx = [&](int st) {
    if (PAGE == 1 && st < n_st && tid < BN) {
      const int t = lo + st * BN + tid;
      if (t < hi) cp4(sidx + ((st % S::IDXR) * BN + tid) * 4, pages + t);
    }
  };
  auto row_of = [&](int st) -> int {
    const int t = lo + st * BN + my_key;
    if (st >= n_st || t >= hi) return -1;
    if (PAGE == 1) return idx_s[(st % S::IDXR) * BN + my_key];
    return pages[t / PAGE] * PAGE + t % PAGE;
  };
  auto issue = [&](int st, int row) {
    const uint32_t kd = sbase + (st % S::STAGES) * 2 * RING, vd = kd + RING;
    const int64_t off = (int64_t)max(row, 0) * row_w + kv0 * 64;
    const int bytes = row >= 0 ? 16 : 0;
#pragma unroll
    for (int c = 0; c < CH; ++c) {
      cp16(at128(kd, my_key, my_c0 + c), p.kc + off + (my_c0 + c) * 16, bytes);
      cp16(at128(vd, my_key, my_c0 + c), p.vc + off + (my_c0 + c) * 16, bytes);
    }
  };
  static_assert(S::WARPS == 8, "8 warps x 2 items cover a stage's 2 x 64 x 64 bytes");
  const uint32_t v_src = RING + at128(0, 32 * (warp >> 2) + lane, warp & 3);
  const uint32_t v_dst = at128(0, 16 * (warp & 3) + (lane & 15), 2 * (warp >> 2) + (lane >> 4));

  const int h = warp / S::MTH;
  const int mt = warp % S::MTH;
  const int t4 = lane & 3, r8 = lane >> 2;
  const int rlo = mt * 16 + r8, rhi = rlo + 8;
  const int jlo = (rlo % S::GL) % L, jhi = (rhi % S::GL) % L;
  const int old_lo = seq + jlo - p.window + 1, old_hi = seq + jhi - p.window + 1;
  const int old_max = seq + (L - 1) - p.window + 1;

  State state;
#pragma unroll
  for (int n = 0; n < 9; ++n)
    state.acc[n][0] = state.acc[n][1] = state.acc[n][2] = state.acc[n][3] = 0.f;
  uint32_t qa[4][4];

  const float2* rope_tab = reinterpret_cast<const float2*>(smem + S::OFF_ROPE);
  static_assert(L * 32 == S::THREADS, "one angle per thread");
  if (p.rope) {
    float sn, cs;
    sincosf(float(seq + tid / 32) * invf, &sn, &cs);
    reinterpret_cast<float2*>(smem + S::OFF_ROPE)[tid] = make_float2(cs, sn);
  }
  reinterpret_cast<uint2*>(smem + S::OFF_VT + (tid >> 7) * S::VTB + 64 * 128)[tid & 127] =
      make_uint2(0x38383838u, 0x38383838u);
  __syncthreads();
  {
    float x[32];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const uint32_t w[4] = {xq4[c].x, xq4[c].y, xq4[c].z, xq4[c].w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[i]));
        x[8 * c + 2 * i] = f.x;
        x[8 * c + 2 * i + 1] = f.y;
      }
    }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i)
      ss = fmaf(x[i], x[i], ss);
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    const float qsc = rsqrtf(ss / 64.f + 1e-5f);
    uint32_t q8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float y0 = bf16r(x[4 * i] * qsc), y1 = bf16r(x[4 * i + 1] * qsc), y2 = bf16r(x[4 * i + 2] * qsc),
            y3 = bf16r(x[4 * i + 3] * qsc);
      if (p.rope) {
        const float4 cs = *reinterpret_cast<const float4*>(rope_tab + q_j * 32 + 16 * qhalf + 2 * i);
        const float r0 = y0 * cs.x - y1 * cs.y, r2 = y2 * cs.z - y3 * cs.w;
        y1 = bf16r(y0 * cs.y + y1 * cs.x);
        y3 = bf16r(y2 * cs.w + y3 * cs.z);
        y0 = bf16r(r0);
        y2 = bf16r(r2);
      }
      q8[i] = e4m3x4(y0, y1, y2, y3);
    }
#pragma unroll
    for (int c = 0; c < 2; ++c)
      asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" ::"r"(at128(sqs, q_r, q_hq * 4 + 2 * qhalf + c)),
                   "r"(q8[4 * c]),
                   "r"(q8[4 * c + 1]),
                   "r"(q8[4 * c + 2]),
                   "r"(q8[4 * c + 3])
                   : "memory");
  }
#pragma unroll
  for (int k = 0; k < NPW; ++k) {
    const int nr = warp + k * S::WARPS;
    if (last && nr < 2 * L) {
      const int i = nr >> 1, hh = nr & 1;
      const float2 y = norm_rope_tab(__low2float(xk[k]), __high2float(xk[k]), rope_tab + i * 32 + lane, p.rope);
      const uint16_t k8 = f2_to_fp8x2(bf16r(y.x / k_scale), bf16r(y.y / k_scale));
      const uint16_t v8 = f2_to_fp8x2(__low2float(xv[k]) / v_scale, __high2float(xv[k]) / v_scale);
      const int64_t dst = locv[k] * row_w + (kv0 + hh) * 64 + 2 * lane;
      *reinterpret_cast<uint16_t*>(p.kc + dst) = k8;
      *reinterpret_cast<uint16_t*>(p.vc + dst) = v8;
      reinterpret_cast<uint16_t*>(smem + S::OFF_NEW + nr * 128)[lane] = k8;
      reinterpret_cast<uint16_t*>(smem + S::OFF_NEW + nr * 128 + 64)[lane] = v8;
    }
  }
#pragma unroll
  for (int st = 0; st < S::DIST; ++st) {
    if (st < n_st) issue(st, rowp[st]);
    issue_idx(st + S::STAGES);
    cp_commit();
  }
  fence_proxy_async();
  __syncthreads();
  {
    const uint8_t* nrow = smem + S::OFF_NEW;
    float sc[1][4] = {{0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const uint8_t* q0 = smem + S::OFF_QS + at128(0, rlo, h * 4 + ks) + 2 * t4;
      const uint8_t* q1 = smem + S::OFF_QS + at128(0, rhi, h * 4 + ks) + 2 * t4;
      const uint8_t* kr = nrow + (2 * r8 + h) * 128 + ks * 16 + 2 * t4;
      qa[ks][0] = fp8x2_to_h2(*reinterpret_cast<const uint16_t*>(q0));
      qa[ks][1] = fp8x2_to_h2(*reinterpret_cast<const uint16_t*>(q1));
      qa[ks][2] = fp8x2_to_h2(*reinterpret_cast<const uint16_t*>(q0 + 8));
      qa[ks][3] = fp8x2_to_h2(*reinterpret_cast<const uint16_t*>(q1 + 8));
      const uint32_t b0 = fp8x2_to_h2(*reinterpret_cast<const uint16_t*>(kr));
      const uint32_t b1 = fp8x2_to_h2(*reinterpret_cast<const uint16_t*>(kr + 8));
      mma(sc[0], qa[ks], b0, b1);
    }
    float a_lo, a_hi;
    softmax_step<1, true, true>(
        state, sc, 0, lane, seq, hi, p.window, old_lo, old_hi, last ? jlo : -1, last ? jhi : -1, scale, a_lo, a_hi);
    const uint32_t pa[4] = {h2(sc[0][0], sc[0][1]), h2(sc[0][2], sc[0][3]), 0u, 0u};
    const uint8_t* v0 = nrow + (4 * t4 + h) * 128 + 64 + 2 * r8;
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      const int d = 16 * (n >> 1) + (n & 1);
      const uint32_t b0 = last ? fp8x2_to_h2(static_cast<uint16_t>(v0[d] | (v0[d + 256] << 8))) : 0u;
      mma(state.acc[n], pa, b0, 0u);
    }
    mma(state.acc[8], pa, 0x3C003C00u, 0u);
  }
  auto vtile = [&](int st) -> uint32_t { return svt + (st & 1) * S::VTB; };
  auto vsrc = [&](int st) -> uint32_t { return sbase + (st % S::STAGES) * 2 * RING + v_src; };
  auto transpose_load = [&](uint32_t src, uint32_t (&r)[2][4]) {
#pragma unroll
    for (int hh = 0; hh < 2; ++hh)
      ldsm4t(src ^ (hh * 64), r[hh][0], r[hh][1], r[hh][2], r[hh][3]);
  };
  auto transpose_store = [&](uint32_t dst, const uint32_t (&r)[2][4]) {
#pragma unroll
    for (int hh = 0; hh < 2; ++hh)
      stsm4(
          dst ^ (hh * 64),
          __byte_perm(r[hh][0], r[hh][1], 0x6420),
          __byte_perm(r[hh][0], r[hh][1], 0x7531),
          __byte_perm(r[hh][2], r[hh][3], 0x6420),
          __byte_perm(r[hh][2], r[hh][3], 0x7531));
  };
  auto transpose = [&](int st) {
    const uint32_t src = vsrc(st), dst = vtile(st) + v_dst;
    uint32_t r[2][4];
    transpose_load(src, r);
    transpose_store(dst, r);
  };
  __syncthreads();
  if (n_st > 0) {
    cp_wait<S::DIST - 1>();
    fence_proxy_async();
    __syncthreads();
    transpose(0);
  }

  const uint32_t qh = sqs + h * 64;
  float s[8][4];
  for (int st = 0; st < n_st; ++st) {
    const uint32_t slot = sbase + (st % S::STAGES) * 2 * RING, vbuf = vtile(st);
    const int sn = st + S::DIST;
    static_assert(S::STAGES == 4 && S::DIST == 2, "the rows of stages 2, 3 in registers");
    if (sn < n_st) issue(sn, sn == 2 ? rowp[2] : sn == 3 ? rowp[3] : row_of(sn));
    issue_idx(sn + S::STAGES);
    cp_commit();
    cp_wait<S::DIST - 1>();
    wg_wait<0>();
    fence_regs(state.acc);
    qk_wg(s, qh, slot + h * 64);
    fence_proxy_async();
    __syncthreads();
    wg_wait<0>();
    fence_regs(s);
    const int base_pos = lo + st * BN;
    const bool inner = base_pos + BN <= hi && (p.window == 0 || base_pos >= old_max);
    float c_lo, c_hi;
    if (inner)
      softmax_lag<false>(state, s, lane, base_pos, hi, p.window, old_lo, old_hi, scale, c_lo, c_hi);
    else
      softmax_lag<true>(state, s, lane, base_pos, hi, p.window, old_lo, old_hi, scale, c_lo, c_hi);
    uint32_t pa[2][4];
    pack_p8(s, pa);
    fence_regs(state.acc);
    pv_wg(state.acc, pa, vbuf + h * 64);
    if (st + 1 < n_st) transpose(st + 1);
  }
  wg_wait<0>();
  fence_regs(state.acc);
  cp_wait<0>();

  const float l_lo = state.acc[8][0], l_hi = state.acc[8][2];
  const int bp = b * (p.hkv / 2) + pair;
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int r = half ? rhi : rlo;
    const int orow = h * S::GL + r;
    const float m = half ? state.m_hi : state.m_lo, l = half ? l_hi : l_lo;
    const int64_t prow = ((int64_t)bp * p.splits + split) * S::ROWS + orow;
    if (t4 == 0) {
      p.pm[prow] = m;
      p.pl[prow] = l;
    }
#pragma unroll
    for (int q = 0; q < 4; ++q)
      *reinterpret_cast<float4*>(p.pacc + prow * 64 + 16 * q + 4 * t4) = make_float4(
          state.acc[2 * q][2 * half],
          state.acc[2 * q + 1][2 * half],
          state.acc[2 * q][2 * half + 1],
          state.acc[2 * q + 1][2 * half + 1]);
  }
  if (p.mode == 2) return;

  namespace cg = cooperative_groups;
  cg::cluster_group cluster = cg::this_cluster();
  const int ranks = static_cast<int>(cluster.num_blocks());
  const int rank = static_cast<int>(cluster.block_rank());
  cluster.sync();
  const int64_t pbase = ((int64_t)bp * p.splits + (split - rank)) * S::ROWS;
  const int64_t coff = (int64_t)gridDim.y * gridDim.z * p.splits * S::ROWS;
  int fin = 0;
  for (int orow = rank + warp * ranks; orow < S::ROWS; orow += S::WARPS * ranks, ++fin) {
    float mq = -INFINITY, lq = 0.f;
    if (lane < ranks) {
      mq = __ldcg(p.pm + pbase + (int64_t)lane * S::ROWS + orow);
      lq = __ldcg(p.pl + pbase + (int64_t)lane * S::ROWS + orow);
    }
    float2 a[16];
#pragma unroll
    for (int q = 0; q < 16; ++q)
      a[q] = q < ranks
                 ? __ldcg(reinterpret_cast<const float2*>(p.pacc + (pbase + (int64_t)q * S::ROWS + orow) * 64) + lane)
                 : make_float2(0.f, 0.f);
    float mmax = mq;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
      mmax = fmaxf(mmax, __shfl_xor_sync(0xffffffffu, mmax, o));
    const float wq = lane < ranks && mq != -INFINITY ? ex2(mq - mmax) : 0.f;
    float lsum = warp_sum(lq * wq);
    float o0 = 0.f, o1 = 0.f;
#pragma unroll
    for (int q = 0; q < 16; ++q) {
      const float w = __shfl_sync(0xffffffffu, wq, q);
      o0 += a[q].x * w;
      o1 += a[q].y * w;
    }
    if (p.mode == 3 &&
        !cross_cluster<S::ROWS>(p, bp, orow, lane, mmax, lsum, o0, o1, p.splits / ranks, split / ranks, coff))
      continue;
    const int oh = orow / S::GL, r = orow % S::GL, g = r / L, j = r % L;
    const int qhead = (kv0 + oh) * G + g;
    const int64_t tok = (int64_t)b * L + j;
    const float lv = __fdividef(lsum, v_scale);
    const float inv = rsqrtf(fmaf(warp_sum(o0 * o0 + o1 * o1), 1.f / 64.f, 1e-5f * lv * lv));
    __nv_bfloat162 gt;
    if (fin < S::GPRE) {
      const uint32_t gw = lds32(sgate + ((warp + fin * S::WARPS) * 32 + lane) * 4);
      gt = *reinterpret_cast<const __nv_bfloat162*>(&gw);
    } else {
      gt = reinterpret_cast<const __nv_bfloat162*>(p.qkv + tok * qkv_w + (p.hq + 2 * p.hkv + qhead) * 64)[lane];
    }
    const float g0 = sigmoid(__low2float(gt)), g1 = sigmoid(__high2float(gt));
    reinterpret_cast<__nv_bfloat162*>(p.out + tok * (p.hq * 64) + qhead * 64)[lane] =
        __floats2bfloat162_rn(o0 * inv * g0, o1 * inv * g1);
  }
}

struct RL {
  static constexpr int L = 8, GL = G * L, MTH = GL / 16, WARPS = 2 * MTH, THREADS = WARPS * 32, QROWS = 2 * MTH * 16;
  static constexpr int NS = 5;
  static constexpr int DIST = 2;
  static constexpr int VOFF = RING;
  static constexpr int SLOT = 2 * RING + 8 * 128;
  static constexpr int OFF_ROPE = NS * SLOT;
  static constexpr int OFF_NEW = OFF_ROPE + 8 * 32 * 8;
  static constexpr int GPRE = 4;
  static constexpr int OFF_GATE = OFF_NEW + 16 * 128;
  static constexpr int OFF_QS = OFF_GATE + GPRE * WARPS * 32 * 4;
  static_assert(SLOT % 1024 == 0 && OFF_QS % 1024 == 0, "swizzled tiles");
  static constexpr int OFF_BAR = OFF_QS + 64 * 128;
  static constexpr int SMEM = OFF_BAR + 8 * NS + 1024;
  static_assert(SMEM <= 112 * 1024, "two CTAs per SM");
  static constexpr int ROWS = 2 * GL;
};

template <int PAGE>
__global__ void __launch_bounds__(RL::THREADS, 2) res_kernel(Params p) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
  using S = RL;
  constexpr int L = S::L;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  const uint32_t sbase = smem_u32(smem);
  const uint32_t sqs = sbase + S::OFF_QS, sbar = sbase + S::OFF_BAR;
  const int split = blockIdx.x, b = blockIdx.y, pair = blockIdx.z;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int kv0 = 2 * pair;
  const int row_w = p.hkv * 64;
  const int qkv_w = (2 * p.hq + 2 * p.hkv) * 64;
  const int seq = static_cast<int>(ldg_now(p.seq_lens + b));
  static_assert(S::QROWS == 2 * S::GL && S::THREADS == 2 * S::QROWS, "two threads per query row");
  const int qp = tid >> 1, qhalf = tid & 1;
  const int q_hq = qp / S::GL, q_g = qp % G, q_j = (qp / G) % L, q_r = q_g * L + q_j;
  uint4 xq4[4];
  {
    const uint4* src = reinterpret_cast<const uint4*>(
        p.qkv + (int64_t)(b * L + q_j) * qkv_w + ((kv0 + q_hq) * G + q_g) * 64 + 32 * qhalf);
#pragma unroll
    for (int c = 0; c < 4; ++c)
      xq4[c] = ldg128_now(src + c);
  }
  const bool last = split == p.splits - 1;
  constexpr int NPW = (2 * L + S::WARPS - 1) / S::WARPS;
  __nv_bfloat162 xk[NPW], xv[NPW];
#pragma unroll
  for (int k = 0; k < NPW; ++k) {
    const int nr = warp + k * S::WARPS;
    if (last && nr < 2 * L) {
      const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(p.qkv + ((int64_t)b * L + (nr >> 1)) * qkv_w);
      xk[k] = ldg_bf2(src + ((p.hq + kv0 + (nr & 1)) * 64) / 2 + lane);
      xv[k] = ldg_bf2(src + ((p.hq + p.hkv + kv0 + (nr & 1)) * 64) / 2 + lane);
    }
  }
  int64_t locv[NPW];
#pragma unroll
  for (int k = 0; k < NPW; ++k) {
    const int nr = warp + k * S::WARPS;
    locv[k] = last && nr < 2 * L ? ldg64_now(p.loc + (int64_t)b * L + (nr >> 1)) : 0;
  }
  const float k_scale = __uint_as_float(ldg_now(p.k_scale)), v_scale = __uint_as_float(ldg_now(p.v_scale));
  const float invf = p.rope ? __uint_as_float(ldg_now(p.inv_freq + tid % 32)) : 0.f;
  const float scale = k_scale * p.scale_log2;
  const uint32_t sgate = sbase + S::OFF_GATE;
  {
    namespace cg = cooperative_groups;
    const int ranks = static_cast<int>(cg::this_cluster().num_blocks()),
              rank = static_cast<int>(cg::this_cluster().block_rank());
#pragma unroll
    for (int k = 0; k < S::GPRE; ++k) {
      const int orow = rank + (warp + k * S::WARPS) * ranks;
      if (p.mode != 2 && orow < S::ROWS) {
        const int oh = orow / S::GL, r = orow % S::GL;
        cp4(sgate + ((warp + k * S::WARPS) * 32 + lane) * 4,
            p.qkv + ((int64_t)b * L + r % L) * qkv_w + (p.hq + 2 * p.hkv + (kv0 + oh) * G + r / L) * 64 + 2 * lane);
      }
    }
  }

  const int first = p.window > 0 ? max(seq - p.window + 1, 0) : 0;
  const int chunk = ((seq - first + p.splits - 1) / p.splits + BN - 1) / BN * BN;
  const int lo = first + split * chunk;
  const int hi = min(seq, lo + chunk);
  const int n_st = hi > lo ? (hi - lo + BN - 1) / BN : 0;
  const int* pages0 = p.pt + (int64_t)b * p.max_pages;
  int rowp[S::NS];
#pragma unroll
  for (int st = 0; st < S::NS; ++st) {
    const int t = lo + st * BN + tid / (S::THREADS / BN);
    rowp[st] = -1;
    if (st < n_st && t < hi)
      rowp[st] = PAGE == 1 ? static_cast<int>(ldg_now(pages0 + t))
                           : static_cast<int>(ldg_now(pages0 + t / PAGE)) * PAGE + t % PAGE;
  }

  constexpr int TPK = S::THREADS / BN;
  constexpr int CH = 8 / TPK;
  const int my_key = tid / TPK, my_c0 = (tid % TPK) * CH;
  auto issue = [&](int st, int row) {
    const uint32_t kd = sbase + st * S::SLOT, vd = kd + S::VOFF;
    const int64_t off = (int64_t)max(row, 0) * row_w + kv0 * 64;
    const int bytes = row >= 0 ? 16 : 0;
#pragma unroll
    for (int c = 0; c < CH; ++c) {
      cp16(at128(kd, my_key, my_c0 + c), p.kc + off + (my_c0 + c) * 16, bytes);
      cp16(at128(vd, my_key, my_c0 + c), p.vc + off + (my_c0 + c) * 16, bytes);
    }
  };
  static_assert(S::WARPS == 8, "two warpgroups of 4 warps x 2 items cover a stage's 2 x 64 x 64 bytes");
  const int h = warp / S::MTH;
  const int mt = warp % S::MTH;
  const int t4 = lane & 3, r8 = lane >> 2;
  const int rlo = mt * 16 + r8, rhi = rlo + 8;
  const int jlo = (rlo % S::GL) % L, jhi = (rhi % S::GL) % L;
  const int old_lo = seq + jlo - p.window + 1, old_hi = seq + jhi - p.window + 1;
  const int old_max = seq + (L - 1) - p.window + 1;

  State state;
#pragma unroll
  for (int n = 0; n < 9; ++n)
    state.acc[n][0] = state.acc[n][1] = state.acc[n][2] = state.acc[n][3] = 0.f;
  uint32_t qa[4][4];

  const float2* rope_tab = reinterpret_cast<const float2*>(smem + S::OFF_ROPE);
  static_assert(L * 32 == S::THREADS, "one angle per thread");
  if (p.rope) {
    float sn, cs;
    sincosf(float(seq + tid / 32) * invf, &sn, &cs);
    reinterpret_cast<float2*>(smem + S::OFF_ROPE)[tid] = make_float2(cs, sn);
  }
  for (int i = tid; i < S::NS * 128; i += S::THREADS)
    reinterpret_cast<uint2*>(smem + (i >> 7) * S::SLOT + S::VOFF + 64 * 128)[i & 127] =
        make_uint2(0x38383838u, 0x38383838u);
  if (tid == 0)
#pragma unroll
    for (int st = 0; st < S::NS; ++st)
      mbar_init(sbar + 8 * st, S::THREADS);
  __syncthreads();
  {
    float x[32];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const uint32_t w[4] = {xq4[c].x, xq4[c].y, xq4[c].z, xq4[c].w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[i]));
        x[8 * c + 2 * i] = f.x;
        x[8 * c + 2 * i + 1] = f.y;
      }
    }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i)
      ss = fmaf(x[i], x[i], ss);
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    const float qsc = rsqrtf(ss / 64.f + 1e-5f);
    uint32_t q8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float y0 = bf16r(x[4 * i] * qsc), y1 = bf16r(x[4 * i + 1] * qsc), y2 = bf16r(x[4 * i + 2] * qsc),
            y3 = bf16r(x[4 * i + 3] * qsc);
      if (p.rope) {
        const float4 cs = *reinterpret_cast<const float4*>(rope_tab + q_j * 32 + 16 * qhalf + 2 * i);
        const float r0 = y0 * cs.x - y1 * cs.y, r2 = y2 * cs.z - y3 * cs.w;
        y1 = bf16r(y0 * cs.y + y1 * cs.x);
        y3 = bf16r(y2 * cs.w + y3 * cs.z);
        y0 = bf16r(r0);
        y2 = bf16r(r2);
      }
      q8[i] = e4m3x4(y0, y1, y2, y3);
    }
#pragma unroll
    for (int c = 0; c < 2; ++c)
      asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" ::"r"(at128(sqs, q_r, q_hq * 4 + 2 * qhalf + c)),
                   "r"(q8[4 * c]),
                   "r"(q8[4 * c + 1]),
                   "r"(q8[4 * c + 2]),
                   "r"(q8[4 * c + 3])
                   : "memory");
  }
#pragma unroll
  for (int k = 0; k < NPW; ++k) {
    const int nr = warp + k * S::WARPS;
    if (last && nr < 2 * L) {
      const int i = nr >> 1, hh = nr & 1;
      const float2 y = norm_rope_tab(__low2float(xk[k]), __high2float(xk[k]), rope_tab + i * 32 + lane, p.rope);
      const uint16_t k8 = f2_to_fp8x2(bf16r(y.x / k_scale), bf16r(y.y / k_scale));
      const uint16_t v8 = f2_to_fp8x2(__low2float(xv[k]) / v_scale, __high2float(xv[k]) / v_scale);
      const int64_t dst = locv[k] * row_w + (kv0 + hh) * 64 + 2 * lane;
      *reinterpret_cast<uint16_t*>(p.kc + dst) = k8;
      *reinterpret_cast<uint16_t*>(p.vc + dst) = v8;
      reinterpret_cast<uint16_t*>(smem + S::OFF_NEW + nr * 128)[lane] = k8;
      reinterpret_cast<uint16_t*>(smem + S::OFF_NEW + nr * 128 + 64)[lane] = v8;
    }
  }
#pragma unroll
  for (int st = 0; st < S::DIST; ++st)
    if (st < n_st) {
      issue(st, rowp[st]);
      cp_mbar_arrive(sbar + 8 * st);
    }
  fence_proxy_async();
  __syncthreads();
  {
    const uint8_t* nrow = smem + S::OFF_NEW;
    float sc[1][4] = {{0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const uint8_t* q0 = smem + S::OFF_QS + at128(0, rlo, h * 4 + ks) + 2 * t4;
      const uint8_t* q1 = smem + S::OFF_QS + at128(0, rhi, h * 4 + ks) + 2 * t4;
      const uint8_t* kr = nrow + (2 * r8 + h) * 128 + ks * 16 + 2 * t4;
      qa[ks][0] = fp8x2_to_h2(*reinterpret_cast<const uint16_t*>(q0));
      qa[ks][1] = fp8x2_to_h2(*reinterpret_cast<const uint16_t*>(q1));
      qa[ks][2] = fp8x2_to_h2(*reinterpret_cast<const uint16_t*>(q0 + 8));
      qa[ks][3] = fp8x2_to_h2(*reinterpret_cast<const uint16_t*>(q1 + 8));
      const uint32_t b0 = fp8x2_to_h2(*reinterpret_cast<const uint16_t*>(kr));
      const uint32_t b1 = fp8x2_to_h2(*reinterpret_cast<const uint16_t*>(kr + 8));
      mma(sc[0], qa[ks], b0, b1);
    }
    float a_lo, a_hi;
    softmax_step<1, true, true>(
        state, sc, 0, lane, seq, hi, p.window, old_lo, old_hi, last ? jlo : -1, last ? jhi : -1, scale, a_lo, a_hi);
    const uint32_t pa[4] = {h2(sc[0][0], sc[0][1]), h2(sc[0][2], sc[0][3]), 0u, 0u};
    const uint8_t* v0 = nrow + (4 * t4 + h) * 128 + 64 + 2 * r8;
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      const int d = 16 * (n >> 1) + (n & 1);
      const uint32_t b0 = last ? fp8x2_to_h2(static_cast<uint16_t>(v0[d] | (v0[d + 256] << 8))) : 0u;
      mma(state.acc[n], pa, b0, 0u);
    }
    mma(state.acc[8], pa, 0x3C003C00u, 0u);
  }
  const int wi = warp & 3;
  const uint32_t t_src0 = at128(0, lane, wi) ^ (h * 64), t_src1 = at128(0, 32 + lane, wi) ^ (h * 64);
  const uint32_t t_dst0 = at128(0, 16 * wi + (lane & 15), lane >> 4) ^ (h * 64),
                 t_dst1 = at128(0, 16 * wi + (lane & 15), 2 + (lane >> 4)) ^ (h * 64);
  auto land_transpose = [&](int st) {
    mbar_wait(sbar + 8 * st, 0);
    const uint32_t vb = sbase + st * S::SLOT + S::VOFF;
    uint32_t r0[4], r1[4];
    ldsm4t(vb + t_src0, r0[0], r0[1], r0[2], r0[3]);
    ldsm4t(vb + t_src1, r1[0], r1[1], r1[2], r1[3]);
    named_sync(1 + h, 128);
    stsm4(
        vb + t_dst0,
        __byte_perm(r0[0], r0[1], 0x6420),
        __byte_perm(r0[0], r0[1], 0x7531),
        __byte_perm(r0[2], r0[3], 0x6420),
        __byte_perm(r0[2], r0[3], 0x7531));
    stsm4(
        vb + t_dst1,
        __byte_perm(r1[0], r1[1], 0x6420),
        __byte_perm(r1[0], r1[1], 0x7531),
        __byte_perm(r1[2], r1[3], 0x6420),
        __byte_perm(r1[2], r1[3], 0x7531));
    fence_proxy_async();
    named_sync(1 + h, 128);
  };
  const uint32_t qh = sqs + h * 64;
  float s[8][4];
  float c_lo = 1.f, c_hi = 1.f;
  bool resc = false;
  auto softmax = [&](int st) {
    const int base_pos = lo + st * BN;
    const bool inner = base_pos + BN <= hi && (p.window == 0 || base_pos >= old_max);
    resc = inner ? softmax_lag<false, false>(state, s, lane, base_pos, hi, p.window, old_lo, old_hi, scale, c_lo, c_hi)
                 : softmax_lag<true, false>(state, s, lane, base_pos, hi, p.window, old_lo, old_hi, scale, c_lo, c_hi);
  };
  if (n_st > 0) {
    land_transpose(0);
    qk_wg(s, qh, sbase + h * 64);
    wg_wait<0>();
    fence_regs(s);
    softmax(0);
  }
  for (int st = 0; st < n_st; ++st) {
    if (st + S::DIST < n_st) {
      const int sn = st + S::DIST;
      static_assert(S::NS == 5 && S::DIST == 2, "the rows of stages 2 .. 4");
      issue(sn, sn == 2 ? rowp[2] : sn == 3 ? rowp[3] : rowp[4]);
      cp_mbar_arrive(sbar + 8 * sn);
    }
    if (st + 1 < n_st) land_transpose(st + 1);
    fence_regs(state.acc);
    if (resc) rescale(state.acc, c_lo, c_hi);
    uint32_t pa[2][4];
    pack_p8(s, pa);
    fence_regs(state.acc);
    qk_wg(s, qh, sbase + ((st + 1) % S::NS) * S::SLOT + h * 64);
    pv_wg(state.acc, pa, sbase + st * S::SLOT + S::VOFF + h * 64);
    wg_wait<1>();
    fence_regs(s);
    if (st + 1 < n_st) softmax(st + 1);
    wg_wait<0>();
  }
  fence_regs(state.acc);
  cp_commit();
  cp_wait<0>();

  const float l_lo = state.acc[8][0], l_hi = state.acc[8][2];
  const int bp = b * (p.hkv / 2) + pair;
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int r = half ? rhi : rlo;
    const int orow = h * S::GL + r;
    const float m = half ? state.m_hi : state.m_lo, l = half ? l_hi : l_lo;
    const int64_t prow = ((int64_t)bp * p.splits + split) * S::ROWS + orow;
    if (t4 == 0) {
      p.pm[prow] = m;
      p.pl[prow] = l;
    }
#pragma unroll
    for (int q = 0; q < 4; ++q)
      *reinterpret_cast<float4*>(p.pacc + prow * 64 + 16 * q + 4 * t4) = make_float4(
          state.acc[2 * q][2 * half],
          state.acc[2 * q + 1][2 * half],
          state.acc[2 * q][2 * half + 1],
          state.acc[2 * q + 1][2 * half + 1]);
  }
  if (p.mode == 2) return;

  namespace cg = cooperative_groups;
  cg::cluster_group cluster = cg::this_cluster();
  const int ranks = static_cast<int>(cluster.num_blocks());
  const int rank = static_cast<int>(cluster.block_rank());
  cluster.sync();
  const int64_t pbase = ((int64_t)bp * p.splits + (split - rank)) * S::ROWS;
  const int64_t coff = (int64_t)gridDim.y * gridDim.z * p.splits * S::ROWS;
  int fin = 0;
  for (int orow = rank + warp * ranks; orow < S::ROWS; orow += S::WARPS * ranks, ++fin) {
    float mq = -INFINITY, lq = 0.f;
    if (lane < ranks) {
      mq = __ldcg(p.pm + pbase + (int64_t)lane * S::ROWS + orow);
      lq = __ldcg(p.pl + pbase + (int64_t)lane * S::ROWS + orow);
    }
    float2 a[16];
#pragma unroll
    for (int q = 0; q < 16; ++q)
      a[q] = q < ranks
                 ? __ldcg(reinterpret_cast<const float2*>(p.pacc + (pbase + (int64_t)q * S::ROWS + orow) * 64) + lane)
                 : make_float2(0.f, 0.f);
    float mmax = mq;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
      mmax = fmaxf(mmax, __shfl_xor_sync(0xffffffffu, mmax, o));
    const float wq = lane < ranks && mq != -INFINITY ? ex2(mq - mmax) : 0.f;
    float lsum = warp_sum(lq * wq);
    float o0 = 0.f, o1 = 0.f;
#pragma unroll
    for (int q = 0; q < 16; ++q) {
      const float w = __shfl_sync(0xffffffffu, wq, q);
      o0 += a[q].x * w;
      o1 += a[q].y * w;
    }
    if (p.mode == 3 &&
        !cross_cluster<S::ROWS>(p, bp, orow, lane, mmax, lsum, o0, o1, p.splits / ranks, split / ranks, coff))
      continue;
    const int oh = orow / S::GL, r = orow % S::GL, g = r / L, j = r % L;
    const int qhead = (kv0 + oh) * G + g;
    const int64_t tok = (int64_t)b * L + j;
    const float lv = __fdividef(lsum, v_scale);
    const float inv = rsqrtf(fmaf(warp_sum(o0 * o0 + o1 * o1), 1.f / 64.f, 1e-5f * lv * lv));
    __nv_bfloat162 gt;
    if (fin < S::GPRE) {
      const uint32_t gw = lds32(sgate + ((warp + fin * S::WARPS) * 32 + lane) * 4);
      gt = *reinterpret_cast<const __nv_bfloat162*>(&gw);
    } else {
      gt = reinterpret_cast<const __nv_bfloat162*>(p.qkv + tok * qkv_w + (p.hq + 2 * p.hkv + qhead) * 64)[lane];
    }
    const float g0 = sigmoid(__low2float(gt)), g1 = sigmoid(__high2float(gt));
    reinterpret_cast<__nv_bfloat162*>(p.out + tok * (p.hq * 64) + qhead * 64)[lane] =
        __floats2bfloat162_rn(o0 * inv * g0, o1 * inv * g1);
  }
}

template <int PAGE>
__global__ void __launch_bounds__(VS::THREADS, 2) fly_kernel(Params p) {
  constexpr bool FLY = true;
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
  using S = VSL<FLY ? 3 : 2>;
  constexpr int L = S::L;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  const uint32_t sbase = smem_u32(smem);
  const uint32_t svt = sbase + S::OFF_VT, sqs = sbase + S::OFF_QS;
  const int split = blockIdx.x, b = blockIdx.y, pair = blockIdx.z;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int kv0 = 2 * pair;
  const int row_w = p.hkv * 64;
  const int qkv_w = (2 * p.hq + 2 * p.hkv) * 64;
  const int seq = static_cast<int>(ldg_now(p.seq_lens + b));
  constexpr int RPW = S::QROWS / S::WARPS;
  __nv_bfloat162 xq[RPW];
#pragma unroll
  for (int k = 0; k < RPW; ++k) {
    const int qr = warp + k * S::WARPS, hq_ = qr / (S::MTH * 16), r = qr % (S::MTH * 16);
    xq[k] = __floats2bfloat162_rn(0.f, 0.f);
    if (r < S::GL)
      xq[k] = ldg_bf2(
          reinterpret_cast<const __nv_bfloat162*>(
              p.qkv + (int64_t)(b * L + r % L) * qkv_w + ((kv0 + hq_) * G + r / L) * 64) +
          lane);
  }
  const bool last = split == p.splits - 1;
  constexpr int NPW = (2 * L + S::WARPS - 1) / S::WARPS;
  __nv_bfloat162 xk[NPW], xv[NPW];
#pragma unroll
  for (int k = 0; k < NPW; ++k) {
    const int nr = warp + k * S::WARPS;
    if (last && nr < 2 * L) {
      const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(p.qkv + ((int64_t)b * L + (nr >> 1)) * qkv_w);
      xk[k] = ldg_bf2(src + ((p.hq + kv0 + (nr & 1)) * 64) / 2 + lane);
      xv[k] = ldg_bf2(src + ((p.hq + p.hkv + kv0 + (nr & 1)) * 64) / 2 + lane);
    }
  }
  __nv_bfloat162 gate_pre[2];
  {
    namespace cg = cooperative_groups;
    const int ranks = static_cast<int>(cg::this_cluster().num_blocks()),
              rank = static_cast<int>(cg::this_cluster().block_rank());
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int orow = rank + (warp + k * S::WARPS) * ranks;
      gate_pre[k] = __floats2bfloat162_rn(0.f, 0.f);
      if (p.mode != 2 && orow < S::ROWS) {
        const int oh = orow / S::GL, r = orow % S::GL;
        gate_pre[k] = ldg_bf2(
            reinterpret_cast<const __nv_bfloat162*>(
                p.qkv + ((int64_t)b * L + r % L) * qkv_w + (p.hq + 2 * p.hkv + (kv0 + oh) * G + r / L) * 64) +
            lane);
      }
    }
  }

  const float k_scale = *p.k_scale, v_scale = *p.v_scale;
  const float scale = k_scale * p.scale_log2;

  const int first = p.window > 0 ? max(seq - p.window + 1, 0) : 0;
  const int chunk = ((seq - first + p.splits - 1) / p.splits + BN - 1) / BN * BN;
  const int lo = first + split * chunk;
  const int hi = min(seq, lo + chunk);
  const int n_st = hi > lo ? (hi - lo + BN - 1) / BN : 0;

  constexpr int TPK = S::THREADS / BN;
  constexpr int CH = 8 / TPK;
  const int my_key = tid / TPK, my_c0 = FLY ? tid % TPK : (tid % TPK) * CH;
  constexpr int CSTEP = FLY ? TPK : 1;
  const int* pages = p.pt + (int64_t)b * p.max_pages;
  const uint32_t sidx = sbase + S::OFF_IDX;
  const int* idx_s = reinterpret_cast<const int*>(smem + S::OFF_IDX);
  auto issue_idx = [&](int st) {
    if (PAGE == 1 && st < n_st && tid < BN) {
      const int t = lo + st * BN + tid;
      if (t < hi) cp4(sidx + ((st % S::IDXR) * BN + tid) * 4, pages + t);
    }
  };
  auto row_of = [&](int st) -> int {
    const int t = lo + st * BN + my_key;
    if (st >= n_st || t >= hi) return -1;
    if (PAGE == 1) return idx_s[(st % S::IDXR) * BN + my_key];
    return pages[t / PAGE] * PAGE + t % PAGE;
  };
  auto issue = [&](int st, int row) {
    const uint32_t kd = sbase + (st % S::STAGES) * 2 * RING, vd = kd + RING;
    const int64_t off = (int64_t)max(row, 0) * row_w + kv0 * 64;
    const int bytes = row >= 0 ? 16 : 0;
#pragma unroll
    for (int c = 0; c < CH; ++c) {
      cp16(at128(kd, my_key, my_c0 + c * CSTEP), p.kc + off + (my_c0 + c * CSTEP) * 16, bytes);
      cp16(at128(vd, my_key, my_c0 + c * CSTEP), p.vc + off + (my_c0 + c * CSTEP) * 16, bytes);
    }
  };
  static_assert(S::WARPS == 8, "8 warps x 2 items cover a stage's 2 x 64 x 64 bytes");
  const uint32_t v_src = RING + at128(0, 32 * (warp >> 2) + lane, warp & 3);
  const uint32_t v_dst = at128(0, 16 * (warp & 3) + (lane & 15), 2 * (warp >> 2) + (lane >> 4));

  const int h = warp / S::MTH;
  const int mt = warp % S::MTH;
  const int t4 = lane & 3, r8 = lane >> 2;
  const int rlo = mt * 16 + r8, rhi = rlo + 8;
  const int jlo = (rlo % S::GL) % L, jhi = (rhi % S::GL) % L;
  const int old_lo = seq + jlo - p.window + 1, old_hi = seq + jhi - p.window + 1;
  const int old_max = seq + (L - 1) - p.window + 1;

  State state;
#pragma unroll
  for (int n = 0; n < 9; ++n)
    state.acc[n][0] = state.acc[n][1] = state.acc[n][2] = state.acc[n][3] = 0.f;
  uint32_t qa[4][4];

#pragma unroll
  for (int st = 0; st < S::STAGES; ++st)
    issue_idx(st);
  cp_commit();
  const float2* rope_tab = reinterpret_cast<const float2*>(smem + S::OFF_ROPE);
  if (p.rope) {
    for (int it = tid; it < L * 32; it += S::THREADS) {
      float sn, cs;
      sincosf(float(seq + it / 32) * p.inv_freq[it % 32], &sn, &cs);
      reinterpret_cast<float2*>(smem + S::OFF_ROPE)[it] = make_float2(cs, sn);
    }
  }
  cp_wait<0>();
  __syncthreads();
#pragma unroll
  for (int st = 0; st < S::DIST; ++st) {
    if (st < n_st) issue(st, row_of(st));
    issue_idx(st + S::STAGES);
    cp_commit();
  }
  float qx[RPW], qy[RPW], qs[RPW];
#pragma unroll
  for (int k = 0; k < RPW; ++k) {
    qx[k] = __low2float(xq[k]);
    qy[k] = __high2float(xq[k]);
    qs[k] = qx[k] * qx[k] + qy[k] * qy[k];
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
#pragma unroll
    for (int k = 0; k < RPW; ++k)
      qs[k] += __shfl_xor_sync(0xffffffffu, qs[k], o);
#pragma unroll
  for (int k = 0; k < RPW; ++k) {
    const int qr = warp + k * S::WARPS, hq_ = qr / (S::MTH * 16), r = qr % (S::MTH * 16);
    const float inv = rsqrtf(qs[k] / 64.f + 1e-5f);
    float x0 = bf16r(qx[k] * inv), x1 = bf16r(qy[k] * inv);
    if (p.rope) {
      const float2 cs = rope_tab[(r % L) * 32 + lane];
      const float y0 = x0 * cs.x - x1 * cs.y;
      x1 = bf16r(x0 * cs.y + x1 * cs.x);
      x0 = bf16r(y0);
    }
    *reinterpret_cast<uint16_t*>(smem + S::OFF_QS + at128(0, r, hq_ * 4 + (lane >> 3)) + (lane & 7) * 2) =
        f2_to_fp8x2(x0, x1);
  }
#pragma unroll
  for (int k = 0; k < NPW; ++k) {
    const int nr = warp + k * S::WARPS;
    if (last && nr < 2 * L) {
      const int i = nr >> 1, hh = nr & 1;
      const float2 y = norm_rope_tab(__low2float(xk[k]), __high2float(xk[k]), rope_tab + i * 32 + lane, p.rope);
      const uint16_t k8 = f2_to_fp8x2(bf16r(y.x / k_scale), bf16r(y.y / k_scale));
      const uint16_t v8 = f2_to_fp8x2(__low2float(xv[k]) / v_scale, __high2float(xv[k]) / v_scale);
      const int64_t dst = p.loc[(int64_t)b * L + i] * row_w + (kv0 + hh) * 64 + 2 * lane;
      *reinterpret_cast<uint16_t*>(p.kc + dst) = k8;
      *reinterpret_cast<uint16_t*>(p.vc + dst) = v8;
      reinterpret_cast<uint16_t*>(smem + S::OFF_NEW + nr * 128)[lane] = k8;
      reinterpret_cast<uint16_t*>(smem + S::OFF_NEW + nr * 128 + 64)[lane] = v8;
    }
  }
  if constexpr (FLY) {
    for (int i = tid; i < S::VTILES * 128; i += S::THREADS)
      reinterpret_cast<uint2*>(smem + S::OFF_VT + (i >> 7) * S::VTB + 64 * 128)[i & 127] =
          make_uint2(0x38383838u, 0x38383838u);
  } else {
    reinterpret_cast<uint2*>(smem + S::OFF_VT + (tid >> 7) * S::VTB + 64 * 128)[tid & 127] =
        make_uint2(0x38383838u, 0x38383838u);
  }
  fence_proxy_async();
  __syncthreads();
  {
    const uint8_t* nrow = smem + S::OFF_NEW;
    float sc[1][4] = {{0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const uint8_t* q0 = smem + S::OFF_QS + at128(0, rlo, h * 4 + ks) + 2 * t4;
      const uint8_t* q1 = smem + S::OFF_QS + at128(0, rhi, h * 4 + ks) + 2 * t4;
      const uint8_t* kr = nrow + (2 * r8 + h) * 128 + ks * 16 + 2 * t4;
      qa[ks][0] = fp8x2_to_h2(*reinterpret_cast<const uint16_t*>(q0));
      qa[ks][1] = fp8x2_to_h2(*reinterpret_cast<const uint16_t*>(q1));
      qa[ks][2] = fp8x2_to_h2(*reinterpret_cast<const uint16_t*>(q0 + 8));
      qa[ks][3] = fp8x2_to_h2(*reinterpret_cast<const uint16_t*>(q1 + 8));
      const uint32_t b0 = fp8x2_to_h2(*reinterpret_cast<const uint16_t*>(kr));
      const uint32_t b1 = fp8x2_to_h2(*reinterpret_cast<const uint16_t*>(kr + 8));
      mma(sc[0], qa[ks], b0, b1);
    }
    float a_lo, a_hi;
    softmax_step<1, true, true>(
        state, sc, 0, lane, seq, hi, p.window, old_lo, old_hi, last ? jlo : -1, last ? jhi : -1, scale, a_lo, a_hi);
    const uint32_t pa[4] = {h2(sc[0][0], sc[0][1]), h2(sc[0][2], sc[0][3]), 0u, 0u};
    const uint8_t* v0 = nrow + (4 * t4 + h) * 128 + 64 + 2 * r8;
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      const int d = 16 * (n >> 1) + (n & 1);
      const uint32_t b0 = last ? fp8x2_to_h2(static_cast<uint16_t>(v0[d] | (v0[d + 256] << 8))) : 0u;
      mma(state.acc[n], pa, b0, 0u);
    }
    mma(state.acc[8], pa, 0x3C003C00u, 0u);
  }
  auto vtile = [&](int st) -> uint32_t {
    if constexpr (FLY)
      return svt + (static_cast<unsigned>(st) % S::VTILES) * S::VTB;
    else
      return svt + (st & 1) * S::VTB;
  };
  auto vsrc = [&](int st) -> uint32_t { return sbase + (st % S::STAGES) * 2 * RING + v_src; };
  auto transpose_load = [&](uint32_t src, uint32_t (&r)[2][4]) {
#pragma unroll
    for (int hh = 0; hh < 2; ++hh)
      ldsm4t(src ^ (hh * 64), r[hh][0], r[hh][1], r[hh][2], r[hh][3]);
  };
  auto transpose_store = [&](uint32_t dst, const uint32_t (&r)[2][4]) {
#pragma unroll
    for (int hh = 0; hh < 2; ++hh)
      stsm4(
          dst ^ (hh * 64),
          __byte_perm(r[hh][0], r[hh][1], 0x6420),
          __byte_perm(r[hh][0], r[hh][1], 0x7531),
          __byte_perm(r[hh][2], r[hh][3], 0x6420),
          __byte_perm(r[hh][2], r[hh][3], 0x7531));
  };
  auto transpose = [&](int st) {
    const uint32_t src = vsrc(st), dst = vtile(st) + v_dst;
    uint32_t r[2][4];
    transpose_load(src, r);
    transpose_store(dst, r);
  };
  __syncthreads();
  if (n_st > 0) {
    cp_wait<S::DIST - 1>();
    fence_proxy_async();
    __syncthreads();
    transpose(0);
  }

  if constexpr (FLY) {
    const uint32_t qh = sqs + h * 64;
    float s[8][4];
    float c_lo = 1.f, c_hi = 1.f;
    bool resc = false;
    auto softmax = [&](int st) {
      const int base_pos = lo + st * BN;
      const bool inner = base_pos + BN <= hi && (p.window == 0 || base_pos >= old_max);
      resc = inner
                 ? softmax_lag<false, false>(state, s, lane, base_pos, hi, p.window, old_lo, old_hi, scale, c_lo, c_hi)
                 : softmax_lag<true, false>(state, s, lane, base_pos, hi, p.window, old_lo, old_hi, scale, c_lo, c_hi);
    };
    if (n_st > 0) {
      if (S::DIST < n_st) issue(S::DIST, row_of(S::DIST));
      issue_idx(S::DIST + S::STAGES);
      cp_commit();
      cp_wait<S::DIST - 1>();
      qk_wg(s, qh, sbase + h * 64);
      fence_proxy_async();
      __syncthreads();
      wg_wait<0>();
      fence_regs(s);
      softmax(0);
    }
    for (int st = 0; st < n_st; ++st) {
      const int sn = st + 1 + S::DIST;
      if (sn < n_st) issue(sn, row_of(sn));
      issue_idx(sn + S::STAGES);
      cp_commit();
      uint32_t vr[2][4];
      const bool tr = st + 1 < n_st;
      if (tr) transpose_load(vsrc(st + 1), vr);
      fence_regs(state.acc);
      if (resc) rescale(state.acc, c_lo, c_hi);
      uint32_t pa[2][4];
      pack_p8(s, pa);
      if (tr) transpose_store(vtile(st + 1) + v_dst, vr);
      fence_regs(state.acc);
      qk_wg(s, qh, sbase + ((st + 1) % S::STAGES) * 2 * RING + h * 64);
      pv_wg(state.acc, pa, vtile(st) + h * 64);
      cp_wait<S::DIST - 1>();
      fence_proxy_async();
      __syncthreads();
      wg_wait<1>();
      fence_regs(s);
      if (st + 1 < n_st) softmax(st + 1);
      wg_wait<0>();
    }
  } else {
    const uint32_t qh = sqs + h * 64;
    float s[8][4];
    for (int st = 0; st < n_st; ++st) {
      const uint32_t slot = sbase + (st % S::STAGES) * 2 * RING, vbuf = vtile(st);
      const int sn = st + S::DIST;
      if (sn < n_st) issue(sn, row_of(sn));
      issue_idx(sn + S::STAGES);
      cp_commit();
      cp_wait<S::DIST - 1>();
      wg_wait<0>();
      fence_regs(state.acc);
      qk_wg(s, qh, slot + h * 64);
      fence_proxy_async();
      __syncthreads();
      wg_wait<0>();
      fence_regs(s);
      const int base_pos = lo + st * BN;
      const bool inner = base_pos + BN <= hi && (p.window == 0 || base_pos >= old_max);
      float c_lo, c_hi;
      if (inner)
        softmax_lag<false>(state, s, lane, base_pos, hi, p.window, old_lo, old_hi, scale, c_lo, c_hi);
      else
        softmax_lag<true>(state, s, lane, base_pos, hi, p.window, old_lo, old_hi, scale, c_lo, c_hi);
      uint32_t pa[2][4];
      pack_p8(s, pa);
      fence_regs(state.acc);
      pv_wg(state.acc, pa, vbuf + h * 64);
      if (st + 1 < n_st) transpose(st + 1);
    }
    wg_wait<0>();
  }
  fence_regs(state.acc);
  cp_wait<0>();

  __syncthreads();

  float* scratch = reinterpret_cast<float*>(smem);
  const float l_lo = state.acc[8][0], l_hi = state.acc[8][2];

  const int bp = b * (p.hkv / 2) + pair;
  float* part = scratch;
  {
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int r = half ? rhi : rlo;
      if (r >= S::GL) continue;
      const int orow = h * S::GL + r;
      const float m = half ? state.m_hi : state.m_lo, l = half ? l_hi : l_lo;
      if (p.mode == 2) {
        const int64_t prow = ((int64_t)bp * p.splits + split) * S::ROWS + orow;
        if (t4 == 0) {
          p.pm[prow] = m;
          p.pl[prow] = l;
        }
#pragma unroll
        for (int q = 0; q < 4; ++q)
          *reinterpret_cast<float4*>(p.pacc + prow * 64 + 16 * q + 4 * t4) = make_float4(
              state.acc[2 * q][2 * half],
              state.acc[2 * q + 1][2 * half],
              state.acc[2 * q][2 * half + 1],
              state.acc[2 * q + 1][2 * half + 1]);
      } else {
        float* row = part + orow * S::PART;
        if (t4 == 0) {
          row[0] = m;
          row[1] = l;
        }
#pragma unroll
        for (int q = 0; q < 4; ++q)
          *reinterpret_cast<float4*>(row + 4 + 16 * q + 4 * t4) = make_float4(
              state.acc[2 * q][2 * half],
              state.acc[2 * q + 1][2 * half],
              state.acc[2 * q][2 * half + 1],
              state.acc[2 * q + 1][2 * half + 1]);
      }
    }
  }
  if (p.mode == 2) return;

  namespace cg = cooperative_groups;
  cg::cluster_group cluster = cg::this_cluster();
  const int ranks = static_cast<int>(cluster.num_blocks());
  const int rank = static_cast<int>(cluster.block_rank());
  cluster.sync();
  int fin = 0;
  for (int orow = rank + warp * ranks; orow < S::ROWS; orow += S::WARPS * ranks, ++fin) {
    float mq = -INFINITY, lq = 0.f;
    if (lane < ranks) {
      const float* row = cluster.map_shared_rank(part, lane) + orow * S::PART;
      mq = row[0];
      lq = row[1];
    }
    float2 a[16];
#pragma unroll
    for (int q = 0; q < 16; ++q)
      a[q] = q < ranks ? reinterpret_cast<const float2*>(cluster.map_shared_rank(part, q) + orow * S::PART + 4)[lane]
                       : make_float2(0.f, 0.f);
    float mmax = mq;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
      mmax = fmaxf(mmax, __shfl_xor_sync(0xffffffffu, mmax, o));
    const float wq = lane < ranks ? ex2(mq - mmax) : 0.f;
    float lsum = warp_sum(lq * wq);
    float o0 = 0.f, o1 = 0.f;
#pragma unroll
    for (int q = 0; q < 16; ++q) {
      const float w = __shfl_sync(0xffffffffu, wq, q);
      o0 += a[q].x * w;
      o1 += a[q].y * w;
    }
    if (p.mode == 3 && !cross_cluster<S::ROWS>(p, bp, orow, lane, mmax, lsum, o0, o1, p.splits / ranks, split / ranks))
      continue;
    const int oh = orow / S::GL, r = orow % S::GL, g = r / L, j = r % L;
    const int qhead = (kv0 + oh) * G + g;
    const int64_t tok = (int64_t)b * L + j;
    const float lv = __fdividef(lsum, v_scale);
    const float inv = rsqrtf(fmaf(warp_sum(o0 * o0 + o1 * o1), 1.f / 64.f, 1e-5f * lv * lv));
    const __nv_bfloat162 gt =
        fin == 0 ? gate_pre[0]
        : fin == 1
            ? gate_pre[1]
            : reinterpret_cast<const __nv_bfloat162*>(p.qkv + tok * qkv_w + (p.hq + 2 * p.hkv + qhead) * 64)[lane];
    const float g0 = sigmoid(__low2float(gt)), g1 = sigmoid(__high2float(gt));
    reinterpret_cast<__nv_bfloat162*>(p.out + tok * (p.hq * 64) + qhead * 64)[lane] =
        __floats2bfloat162_rn(o0 * inv * g0, o1 * inv * g1);
  }
  cluster.sync();
}

template <int PAGE>
__global__ void __launch_bounds__(VS::THREADS, 2) flyb_kernel(Params p) {
  __shared__ int s_ticket;
  const int nh = gridDim.x / 2;
  if (threadIdx.x == 0) {
    unsigned wid;
    asm volatile("mov.u32 %0, %%warpid;" : "=r"(wid));
    int role = wid >= 8;
    int* pool = p.cnt + 320 + 2 * blockIdx.z;
    int t = atomicAdd(pool + role, 1);
    if (t >= nh) {
      role ^= 1;
      t = atomicAdd(pool + role, 1);
    }
    s_ticket = role * nh + t;
  }
  const int pen = p.pen;
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  using S = VSL<3>;
  constexpr int L = S::L;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  const uint32_t sbase = smem_u32(smem);
  const uint32_t svt = sbase + S::OFF_VT, sqs = sbase + S::OFF_QS;
  const int tid = threadIdx.x & (S::THREADS - 1), lane = tid & 31, warp = tid >> 5;
  const int bar_id = 1;
  const int sq = lane < p.batch ? static_cast<int>(ldg_now(p.seq_lens + lane)) : 0;
  named_sync(bar_id, S::THREADS);
  const int pair = blockIdx.z, slot = s_ticket;
  constexpr int WIN = 0, ROPE = 0;
  const int kv0 = 2 * pair;
  const int row_w = p.hkv * 64;
  const int qkv_w = (2 * p.hq + 2 * p.hkv) * 64;

  const int stg = lane < p.batch ? max(1, (sq + BN - 1) / BN) + pen : 0;
  int inc = stg;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, inc, o);
    if (lane >= o) inc += v;
  }
  const uint32_t T = static_cast<uint32_t>(__shfl_sync(0xffffffffu, inc, 31));
  auto cumw = [&](int s) -> uint32_t {
    return static_cast<uint32_t>(s < nh ? s * p.fw : nh * p.fw + (s - nh) * (32 - p.fw));
  };
  const uint32_t W = 32u * nh;
  const int a0 = static_cast<int>(T * cumw(slot) / W);
  const int a1 = static_cast<int>(T * cumw(slot + 1) / W);
  const int bf = __popc(__ballot_sync(0xffffffffu, lane < p.batch && inc <= a0));
  const int bl = __popc(__ballot_sync(0xffffffffu, lane < p.batch && inc <= max(a0, a1 - 1)));
  const int nvis = a0 < static_cast<int>(T) ? bl - bf + 1 : 0;

  for (int vis = 0; vis < nvis; ++vis) {
    const int b = bf + vis;
    const int seq = __shfl_sync(0xffffffffu, sq, b);
    const int eb = __shfl_sync(0xffffffffu, inc - stg, b) + pen, ee = __shfl_sync(0xffffffffu, inc, b);
    const int s0 = max(a0, eb), s1 = min(a1, ee);
    const bool nonempty = s1 > s0;
    if (!nonempty && a1 > a0) continue;
    const bool last = nonempty && s1 == ee;
    const int vid = slot + b;
    constexpr int RPW = S::QROWS / S::WARPS;
    __nv_bfloat162 xq[RPW];
#pragma unroll
    for (int k = 0; k < RPW; ++k) {
      const int qr = warp + k * S::WARPS, hq_ = qr / (S::MTH * 16), r = qr % (S::MTH * 16);
      xq[k] = __floats2bfloat162_rn(0.f, 0.f);
      if (r < S::GL)
        xq[k] = ldg_bf2(
            reinterpret_cast<const __nv_bfloat162*>(
                p.qkv + (int64_t)(b * L + r % L) * qkv_w + ((kv0 + hq_) * G + r / L) * 64) +
            lane);
    }
    constexpr int NPW = (2 * L + S::WARPS - 1) / S::WARPS;
    __nv_bfloat162 xk[NPW], xv[NPW];
#pragma unroll
    for (int k = 0; k < NPW; ++k) {
      const int nr = warp + k * S::WARPS;
      if (last && nr < 2 * L) {
        const __nv_bfloat162* src =
            reinterpret_cast<const __nv_bfloat162*>(p.qkv + ((int64_t)b * L + (nr >> 1)) * qkv_w);
        xk[k] = ldg_bf2(src + ((p.hq + kv0 + (nr & 1)) * 64) / 2 + lane);
        xv[k] = ldg_bf2(src + ((p.hq + p.hkv + kv0 + (nr & 1)) * 64) / 2 + lane);
      }
    }

    const float k_scale = *p.k_scale, v_scale = *p.v_scale;
    const float scale = k_scale * p.scale_log2;

    const int lo = (s0 - eb) * BN;
    const int hi = nonempty ? min(seq, (s1 - eb) * BN) : lo;
    const int n_st = hi > lo ? (hi - lo + BN - 1) / BN : 0;

    constexpr int TPK = S::THREADS / BN;
    constexpr int CH = 8 / TPK;
    const int my_key = tid / TPK, my_c0 = tid % TPK;
    constexpr int CSTEP = TPK;
    const int* pages = p.pt + (int64_t)b * p.max_pages;
    const uint32_t sidx = sbase + S::OFF_IDX;
    const int* idx_s = reinterpret_cast<const int*>(smem + S::OFF_IDX);
    auto issue_idx = [&](int st) {
      if (PAGE == 1 && st < n_st && tid < BN) {
        const int t = lo + st * BN + tid;
        if (t < hi) cp4(sidx + ((st % S::IDXR) * BN + tid) * 4, pages + t);
      }
    };
    auto row_of = [&](int st) -> int {
      const int t = lo + st * BN + my_key;
      if (st >= n_st || t >= hi) return -1;
      if (PAGE == 1) return idx_s[(st % S::IDXR) * BN + my_key];
      return pages[t / PAGE] * PAGE + t % PAGE;
    };
    auto issue = [&](int st, int row) {
      const uint32_t kd = sbase + (st % S::STAGES) * 2 * RING, vd = kd + RING;
      const int64_t off = (int64_t)max(row, 0) * row_w + kv0 * 64;
      const int bytes = row >= 0 ? 16 : 0;
#pragma unroll
      for (int c = 0; c < CH; ++c) {
        cp16(at128(kd, my_key, my_c0 + c * CSTEP), p.kc + off + (my_c0 + c * CSTEP) * 16, bytes);
        cp16(at128(vd, my_key, my_c0 + c * CSTEP), p.vc + off + (my_c0 + c * CSTEP) * 16, bytes);
      }
    };
    static_assert(S::WARPS == 8, "8 warps x 2 items cover a stage's 2 x 64 x 64 bytes");
    const uint32_t v_src = RING + at128(0, 32 * (warp >> 2) + lane, warp & 3);
    const uint32_t v_dst = at128(0, 16 * (warp & 3) + (lane & 15), 2 * (warp >> 2) + (lane >> 4));

    const int h = warp / S::MTH;
    const int mt = warp % S::MTH;
    const int t4 = lane & 3, r8 = lane >> 2;
    const int rlo = mt * 16 + r8, rhi = rlo + 8;
    const int jlo = (rlo % S::GL) % L, jhi = (rhi % S::GL) % L;
    const int old_lo = seq + jlo - WIN + 1, old_hi = seq + jhi - WIN + 1;
    const int old_max = seq + (L - 1) - WIN + 1;

    State state;
#pragma unroll
    for (int n = 0; n < 9; ++n)
      state.acc[n][0] = state.acc[n][1] = state.acc[n][2] = state.acc[n][3] = 0.f;
    uint32_t qa[4][4];

#pragma unroll
    for (int st = 0; st < S::STAGES; ++st)
      issue_idx(st);
    cp_commit();
    const float2* rope_tab = reinterpret_cast<const float2*>(smem + S::OFF_ROPE);
    if (ROPE) {
      for (int it = tid; it < L * 32; it += S::THREADS) {
        float sn, cs;
        sincosf(float(seq + it / 32) * p.inv_freq[it % 32], &sn, &cs);
        reinterpret_cast<float2*>(smem + S::OFF_ROPE)[it] = make_float2(cs, sn);
      }
    }
    cp_wait<0>();
    named_sync(bar_id, S::THREADS);
#pragma unroll
    for (int st = 0; st < S::DIST; ++st) {
      if (st < n_st) issue(st, row_of(st));
      issue_idx(st + S::STAGES);
      cp_commit();
    }
    float qx[RPW], qy[RPW], qs[RPW];
#pragma unroll
    for (int k = 0; k < RPW; ++k) {
      qx[k] = __low2float(xq[k]);
      qy[k] = __high2float(xq[k]);
      qs[k] = qx[k] * qx[k] + qy[k] * qy[k];
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
#pragma unroll
      for (int k = 0; k < RPW; ++k)
        qs[k] += __shfl_xor_sync(0xffffffffu, qs[k], o);
#pragma unroll
    for (int k = 0; k < RPW; ++k) {
      const int qr = warp + k * S::WARPS, hq_ = qr / (S::MTH * 16), r = qr % (S::MTH * 16);
      const float inv = rsqrtf(qs[k] / 64.f + 1e-5f);
      float x0 = bf16r(qx[k] * inv), x1 = bf16r(qy[k] * inv);
      if (ROPE) {
        const float2 cs = rope_tab[(r % L) * 32 + lane];
        const float y0 = x0 * cs.x - x1 * cs.y;
        x1 = bf16r(x0 * cs.y + x1 * cs.x);
        x0 = bf16r(y0);
      }
      *reinterpret_cast<uint16_t*>(smem + S::OFF_QS + at128(0, r, hq_ * 4 + (lane >> 3)) + (lane & 7) * 2) =
          f2_to_fp8x2(x0, x1);
    }
#pragma unroll
    for (int k = 0; k < NPW; ++k) {
      const int nr = warp + k * S::WARPS;
      if (last && nr < 2 * L) {
        const int i = nr >> 1, hh = nr & 1;
        const float2 y = norm_rope_tab(__low2float(xk[k]), __high2float(xk[k]), rope_tab + i * 32 + lane, ROPE);
        const uint16_t k8 = f2_to_fp8x2(bf16r(y.x / k_scale), bf16r(y.y / k_scale));
        const uint16_t v8 = f2_to_fp8x2(__low2float(xv[k]) / v_scale, __high2float(xv[k]) / v_scale);
        const int64_t dst = p.loc[(int64_t)b * L + i] * row_w + (kv0 + hh) * 64 + 2 * lane;
        *reinterpret_cast<uint16_t*>(p.kc + dst) = k8;
        *reinterpret_cast<uint16_t*>(p.vc + dst) = v8;
        reinterpret_cast<uint16_t*>(smem + S::OFF_NEW + nr * 128)[lane] = k8;
        reinterpret_cast<uint16_t*>(smem + S::OFF_NEW + nr * 128 + 64)[lane] = v8;
      }
    }
    for (int i = tid; i < S::VTILES * 128; i += S::THREADS)
      reinterpret_cast<uint2*>(smem + S::OFF_VT + (i >> 7) * S::VTB + 64 * 128)[i & 127] =
          make_uint2(0x38383838u, 0x38383838u);
    fence_proxy_async();
    named_sync(bar_id, S::THREADS);
    {
      const uint8_t* nrow = smem + S::OFF_NEW;
      float sc[1][4] = {{0.f, 0.f, 0.f, 0.f}};
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const uint8_t* q0 = smem + S::OFF_QS + at128(0, rlo, h * 4 + ks) + 2 * t4;
        const uint8_t* q1 = smem + S::OFF_QS + at128(0, rhi, h * 4 + ks) + 2 * t4;
        const uint8_t* kr = nrow + (2 * r8 + h) * 128 + ks * 16 + 2 * t4;
        qa[ks][0] = fp8x2_to_h2(*reinterpret_cast<const uint16_t*>(q0));
        qa[ks][1] = fp8x2_to_h2(*reinterpret_cast<const uint16_t*>(q1));
        qa[ks][2] = fp8x2_to_h2(*reinterpret_cast<const uint16_t*>(q0 + 8));
        qa[ks][3] = fp8x2_to_h2(*reinterpret_cast<const uint16_t*>(q1 + 8));
        const uint32_t b0 = fp8x2_to_h2(*reinterpret_cast<const uint16_t*>(kr));
        const uint32_t b1 = fp8x2_to_h2(*reinterpret_cast<const uint16_t*>(kr + 8));
        mma(sc[0], qa[ks], b0, b1);
      }
      float a_lo, a_hi;
      softmax_step<1, true, true>(
          state, sc, 0, lane, seq, hi, WIN, old_lo, old_hi, last ? jlo : -1, last ? jhi : -1, scale, a_lo, a_hi);
      const uint32_t pa[4] = {h2(sc[0][0], sc[0][1]), h2(sc[0][2], sc[0][3]), 0u, 0u};
      const uint8_t* v0 = nrow + (4 * t4 + h) * 128 + 64 + 2 * r8;
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        const int d = 16 * (n >> 1) + (n & 1);
        const uint32_t b0 = last ? fp8x2_to_h2(static_cast<uint16_t>(v0[d] | (v0[d + 256] << 8))) : 0u;
        mma(state.acc[n], pa, b0, 0u);
      }
      mma(state.acc[8], pa, 0x3C003C00u, 0u);
    }
    auto vtile = [&](int st) -> uint32_t { return svt + (static_cast<unsigned>(st) % S::VTILES) * S::VTB; };
    auto vsrc = [&](int st) -> uint32_t { return sbase + (st % S::STAGES) * 2 * RING + v_src; };
    auto transpose_load = [&](uint32_t src, uint32_t (&r)[2][4]) {
#pragma unroll
      for (int hh = 0; hh < 2; ++hh)
        ldsm4t(src ^ (hh * 64), r[hh][0], r[hh][1], r[hh][2], r[hh][3]);
    };
    auto transpose_store = [&](uint32_t dst, const uint32_t (&r)[2][4]) {
#pragma unroll
      for (int hh = 0; hh < 2; ++hh)
        stsm4(
            dst ^ (hh * 64),
            __byte_perm(r[hh][0], r[hh][1], 0x6420),
            __byte_perm(r[hh][0], r[hh][1], 0x7531),
            __byte_perm(r[hh][2], r[hh][3], 0x6420),
            __byte_perm(r[hh][2], r[hh][3], 0x7531));
    };
    auto transpose = [&](int st) {
      const uint32_t src = vsrc(st), dst = vtile(st) + v_dst;
      uint32_t r[2][4];
      transpose_load(src, r);
      transpose_store(dst, r);
    };
    named_sync(bar_id, S::THREADS);
    if (n_st > 0) {
      cp_wait<S::DIST - 1>();
      fence_proxy_async();
      named_sync(bar_id, S::THREADS);
      transpose(0);
    }
    {
      const uint32_t qh = sqs + h * 64;
      float s[8][4];
      float c_lo = 1.f, c_hi = 1.f;
      bool resc = false;
      auto softmax = [&](int st) {
        const int base_pos = lo + st * BN;
        const bool inner = base_pos + BN <= hi && (WIN == 0 || base_pos >= old_max);
        resc = inner ? softmax_lag<false, false>(state, s, lane, base_pos, hi, WIN, old_lo, old_hi, scale, c_lo, c_hi)
                     : softmax_lag<true, false>(state, s, lane, base_pos, hi, WIN, old_lo, old_hi, scale, c_lo, c_hi);
      };
      if (n_st > 0) {
        if (S::DIST < n_st) issue(S::DIST, row_of(S::DIST));
        issue_idx(S::DIST + S::STAGES);
        cp_commit();
        cp_wait<S::DIST - 1>();
        qk_wg(s, qh, sbase + h * 64);
        fence_proxy_async();
        named_sync(bar_id, S::THREADS);
        wg_wait<0>();
        fence_regs(s);
        softmax(0);
      }
      for (int st = 0; st < n_st; ++st) {
        const int sn = st + 1 + S::DIST;
        if (sn < n_st) issue(sn, row_of(sn));
        issue_idx(sn + S::STAGES);
        cp_commit();
        uint32_t vr[2][4];
        const bool tr = st + 1 < n_st;
        if (tr) transpose_load(vsrc(st + 1), vr);
        fence_regs(state.acc);
        if (resc) rescale(state.acc, c_lo, c_hi);
        uint32_t pa[2][4];
        pack_p8(s, pa);
        if (tr) transpose_store(vtile(st + 1) + v_dst, vr);
        fence_regs(state.acc);
        qk_wg(s, qh, sbase + ((st + 1) % S::STAGES) * 2 * RING + h * 64);
        pv_wg(state.acc, pa, vtile(st) + h * 64);
        cp_wait<S::DIST - 1>();
        fence_proxy_async();
        named_sync(bar_id, S::THREADS);
        wg_wait<1>();
        fence_regs(s);
        if (st + 1 < n_st) softmax(st + 1);
        wg_wait<0>();
      }
    }
    fence_regs(state.acc);
    cp_wait<0>();
    named_sync(bar_id, S::THREADS);

    const float l_lo = state.acc[8][0], l_hi = state.acc[8][2];
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int r = hf ? rhi : rlo;
      if (r >= S::GL) continue;
      const int orow = h * S::GL + r;
      const float m = hf ? state.m_hi : state.m_lo, l = hf ? l_hi : l_lo;
      const int64_t prow = ((int64_t)pair * p.splits + vid) * S::ROWS + orow;
      if (t4 == 0) {
        p.pm[prow] = m;
        p.pl[prow] = l;
      }
#pragma unroll
      for (int q = 0; q < 4; ++q)
        *reinterpret_cast<float4*>(p.pacc + prow * 64 + 16 * q + 4 * t4) = make_float4(
            state.acc[2 * q][2 * hf],
            state.acc[2 * q + 1][2 * hf],
            state.acc[2 * q][2 * hf + 1],
            state.acc[2 * q + 1][2 * hf + 1]);
    }
  }
}

template <int L>
__global__ void __launch_bounds__(128) combine_kernel(Params p) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
  using S = VS;
  __shared__ float red[128];
  __shared__ float4 accs[8][16];
  __shared__ float lsums[8];
  const int bp = blockIdx.x / S::ROWS, orow = blockIdx.x % S::ROWS;
  const int t = threadIdx.x, dg = t & 15, sl = t >> 4;
  const float* pm = p.pm + (int64_t)bp * p.splits * S::ROWS + orow;
  const float* pl = p.pl + (int64_t)bp * p.splits * S::ROWS + orow;
  const float* pacc = p.pacc + ((int64_t)bp * p.splits * S::ROWS + orow) * 64 + dg * 4;
  float mx = -INFINITY;
  for (int q = t; q < p.splits; q += 128)
    mx = fmaxf(mx, pm[(int64_t)q * S::ROWS]);
  red[t] = mx;
  __syncthreads();
  for (int o = 64; o > 0; o >>= 1) {
    if (t < o) red[t] = fmaxf(red[t], red[t + o]);
    __syncthreads();
  }
  const float mall = red[0];
  float lsum = 0.f;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 4
  for (int q = sl; q < p.splits; q += 8) {
    const float w = ex2(pm[(int64_t)q * S::ROWS] - mall);
    lsum += pl[(int64_t)q * S::ROWS] * w;
    const float4 a = *reinterpret_cast<const float4*>(pacc + (int64_t)q * S::ROWS * 64);
    acc.x += a.x * w;
    acc.y += a.y * w;
    acc.z += a.z * w;
    acc.w += a.w * w;
  }
  accs[sl][dg] = acc;
  if (dg == 0) lsums[sl] = lsum;
  __syncthreads();
  if (t < 32) {
    float l = 0.f;
#pragma unroll
    for (int q = 0; q < 8; ++q)
      l += lsums[q];
    float x0 = 0.f, x1 = 0.f;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      const float* a = reinterpret_cast<const float*>(&accs[q][t >> 1]) + (t & 1) * 2;
      x0 += a[0];
      x1 += a[1];
    }
    const float lv = __fdividef(l, *p.v_scale);
    const float inv = rsqrtf(fmaf(warp_sum(x0 * x0 + x1 * x1), 1.f / 64.f, 1e-5f * lv * lv));
    const int b = bp / (p.hkv / 2), pair = bp % (p.hkv / 2);
    const int oh = orow / S::GL, r = orow % S::GL, g = r / L, j = r % L;
    const int qhead = (2 * pair + oh) * G + g;
    const int qkv_w = (2 * p.hq + 2 * p.hkv) * 64;
    const int64_t tok = (int64_t)b * L + j;
    const __nv_bfloat162 gt =
        reinterpret_cast<const __nv_bfloat162*>(p.qkv + tok * qkv_w + (p.hq + 2 * p.hkv + qhead) * 64)[t];
    const float g0 = sigmoid(__low2float(gt)), g1 = sigmoid(__high2float(gt));
    reinterpret_cast<__nv_bfloat162*>(p.out + tok * (p.hq * 64) + qhead * 64)[t] =
        __floats2bfloat162_rn(x0 * inv * g0, x1 * inv * g1);
  }
}

__global__ void __launch_bounds__(256) combw_kernel(Params p) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  using S = VS;
  constexpr int L = S::L, CQ = 24;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int bp = row / S::ROWS, orow = row % S::ROWS;
  const int npair = p.hkv / 2, b = bp / npair, pair = bp % npair;
  const int oh = orow / S::GL, r = orow % S::GL, g = r / L, j = r % L;
  const int qhead = (2 * pair + oh) * G + g;
  const int qkv_w = (2 * p.hq + 2 * p.hkv) * 64;
  const int64_t tok = (int64_t)b * L + j;
  const __nv_bfloat162 gt =
      __ldcg(reinterpret_cast<const __nv_bfloat162*>(p.qkv + tok * qkv_w + (p.hq + 2 * p.hkv + qhead) * 64) + lane);
  const int sq = lane < p.batch ? __ldcg(p.seq_lens + lane) : 0;
  const int stg = lane < p.batch ? max(1, (sq + BN - 1) / BN) + p.pen : 0;
  int inc = stg;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, inc, o);
    if (lane >= o) inc += v;
  }
  const uint32_t T = static_cast<uint32_t>(__shfl_sync(0xffffffffu, inc, 31));
  const int nh = (p.splits - p.batch) / 2;
  const uint32_t W = 32u * nh;
  auto n_lt = [&](int x) -> int {
    if (x <= 0) return 0;
    const int k = static_cast<int>((static_cast<uint32_t>(x) * W - 1u) / T);
    return min(2 * nh, k < nh * p.fw ? k / p.fw + 1 : nh + (k - nh * p.fw) / (32 - p.fw) + 1);
  };
  const int ee = __shfl_sync(0xffffffffu, inc, b), eb = ee - __shfl_sync(0xffffffffu, stg, b) + p.pen;
  const int q0 = n_lt(eb + 1) - 1 + b, q1 = n_lt(ee) + b;
  const int64_t base = (int64_t)pair * p.splits * S::ROWS + orow;
  asm volatile("griddepcontrol.wait;" ::: "memory");  // the partials are complete from here
  if (blockIdx.x == 0 && threadIdx.x < p.hkv) p.cnt[320 + threadIdx.x] = 0;
  float mm = -INFINITY, lsum = 0.f, o0 = 0.f, o1 = 0.f;
  for (int q = q0; q < q1; q += CQ) {
    const int nq = min(CQ, q1 - q);
    float mq = -INFINITY, lq = 0.f;
    if (lane < nq) {
      mq = __ldcg(p.pm + base + (int64_t)(q + lane) * S::ROWS);
      lq = __ldcg(p.pl + base + (int64_t)(q + lane) * S::ROWS);
    }
    float2 a[CQ];
#pragma unroll
    for (int u = 0; u < CQ; ++u)
      a[u] = u < nq ? __ldcg(reinterpret_cast<const float2*>(p.pacc + (base + (int64_t)(q + u) * S::ROWS) * 64) + lane)
                    : make_float2(0.f, 0.f);
    float mc = mq;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
      mc = fmaxf(mc, __shfl_xor_sync(0xffffffffu, mc, o));
    const float mn = fmaxf(mm, mc);
    if (mm != -INFINITY && mm != mn) {
      const float c = ex2(mm - mn);
      lsum *= c;
      o0 *= c;
      o1 *= c;
    }
    mm = mn;
    const float w = mq == -INFINITY ? 0.f : ex2(mq - mm);
    lsum += lq * w;
#pragma unroll
    for (int u = 0; u < CQ; ++u) {
      const float wu = __shfl_sync(0xffffffffu, w, u);
      o0 += a[u].x * wu;
      o1 += a[u].y * wu;
    }
  }
  lsum = warp_sum(lsum);
  const float lv = __fdividef(lsum, *p.v_scale);
  const float inv = rsqrtf(fmaf(warp_sum(o0 * o0 + o1 * o1), 1.f / 64.f, 1e-5f * lv * lv));
  const float g0 = sigmoid(__low2float(gt)), g1 = sigmoid(__high2float(gt));
  reinterpret_cast<__nv_bfloat162*>(p.out + tok * (p.hq * 64) + qhead * 64)[lane] =
      __floats2bfloat162_rn(o0 * inv * g0, o1 * inv * g1);
}

template <int L, int PAGE, int KIND = 0>
constexpr auto kernel_of() {
  if constexpr (KIND == 3)
    return flyb_kernel<PAGE>;
  else if constexpr (KIND == 1)
    return fly_kernel<PAGE>;
  else if constexpr (KIND == 2)
    return res_kernel<PAGE>;
  else
    return attn_kernel<PAGE>;
}
template <int L, int KIND = 0>
constexpr int smem_of() {
  return KIND == 1 || KIND == 3 ? VSL<3>::SMEM : KIND == 2 ? RL::SMEM : VS::SMEM;
}
template <int L, int KIND = 0>
constexpr int threads_of() {
  return VS::THREADS;
}

template <int L, int PAGE, int KIND = 0>
void configure() {
  static bool done = false;
  if (!done) {
    cudaFuncSetAttribute(kernel_of<L, PAGE, KIND>(), cudaFuncAttributeMaxDynamicSharedMemorySize, smem_of<L, KIND>());
    cudaFuncSetAttribute(kernel_of<L, PAGE, KIND>(), cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    done = true;
  }
}

template <int L, int PAGE>
int max_clusters(int size) {
  configure<L, PAGE>();
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(size, 1, 1);
  cfg.blockDim = dim3(threads_of<L>());
  cfg.dynamicSmemBytes = smem_of<L>();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = size;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  int n = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveClusters(&n, kernel_of<L, PAGE>(), &cfg));
  return n;
}

template <int L, int PAGE, int KIND = 0>
void launch(const Params& p, int batch, int pairs) {
  using S = VS;
  auto kernel = kernel_of<L, PAGE, KIND>();
  configure<L, PAGE, KIND>();
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = p.mode == 4 ? dim3(p.splits - batch, 1, pairs) : dim3(p.splits, batch, pairs);
  cfg.blockDim = dim3(threads_of<L, KIND>());
  cfg.dynamicSmemBytes = smem_of<L, KIND>();
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = p.mode == 2 || p.mode == 4 ? 1 : p.mode == 3 ? 16 : p.splits;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 2;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, p));
  if (p.mode == 2 || p.mode == 4) {
    cudaLaunchConfig_t cc = {};
    cc.gridDim = dim3(batch * pairs * S::ROWS);
    cc.blockDim = dim3(128);
    cc.stream = cfg.stream;
    cc.attrs = attr + 1;
    cc.numAttrs = 1;
    if (p.mode == 4) {
      cc.gridDim = dim3(batch * pairs * S::ROWS / 8);
      cc.blockDim = dim3(256);
      C10_CUDA_CHECK(cudaLaunchKernelEx(&cc, combw_kernel, p));
    } else {
      C10_CUDA_CHECK(cudaLaunchKernelEx(&cc, combine_kernel<L>, p));
    }
  }
}

constexpr int64_t FLY_KEYS = 2048;

}  // namespace verify

void attention(
    torch::Tensor qkv,
    torch::Tensor kc,
    torch::Tensor vc,
    torch::Tensor pt,
    torch::Tensor seq_lens,
    torch::Tensor loc,
    torch::Tensor inv_freq,
    torch::Tensor k_scale,
    torch::Tensor v_scale,
    torch::Tensor out,
    torch::Tensor pacc,
    torch::Tensor pm,
    torch::Tensor pl,
    torch::Tensor cnt,
    int64_t batch,
    int64_t q_len,
    int64_t page,
    int64_t hq,
    int64_t hkv,
    int64_t window,
    int64_t rope,
    int64_t splits,
    int64_t mode,
    double scale_log2) {
  using namespace verify;
  Params p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.pt = pt.data_ptr<int>();
  p.seq_lens = seq_lens.data_ptr<int>();
  p.loc = loc.data_ptr<int64_t>();
  p.inv_freq = inv_freq.data_ptr<float>();
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.pacc = pacc.data_ptr<float>();
  p.pm = pm.data_ptr<float>();
  p.pl = pl.data_ptr<float>();
  p.cnt = cnt.data_ptr<int>();
  p.max_pages = static_cast<int>(pt.size(1));
  p.splits = static_cast<int>(splits);
  p.hq = static_cast<int>(hq);
  p.hkv = static_cast<int>(hkv);
  p.window = static_cast<int>(window);
  p.rope = static_cast<int>(rope);
  p.mode = static_cast<int>(mode & 0xff);
  p.fw = static_cast<int>((mode >> 8) & 0xff);
  p.pen = static_cast<int>(mode >> 16);

  p.batch = static_cast<int>(batch);
  p.scale_log2 = static_cast<float>(scale_log2);
  const int pairs = static_cast<int>(hkv / 2);
  TORCH_CHECK(hq == 8 * hkv && hkv % 2 == 0, "8 query heads per KV head, KV heads in pairs");
  const int64_t capacity = pt.size(1) * page, keys = window ? std::min(capacity, window) : capacity;
  const bool fly = keys >= FLY_KEYS * splits;
  const bool res = !fly && (keys + splits - 1) / splits <= RL::NS * BN;
  if (p.mode == 4) {
    TORCH_CHECK(
        q_len == 8 && window == 0 && rope == 0 && batch <= 32 && (splits - batch) % 2 == 0 && p.fw > 0 && p.fw < 32,
        "MODE 4: verify, full layers");
    page == 1 ? launch<8, 1, 3>(p, batch, pairs) : launch<8, 64, 3>(p, batch, pairs);
  } else if (q_len == 8 && page == 1)
    fly ? launch<8, 1, 1>(p, batch, pairs) : res ? launch<8, 1, 2>(p, batch, pairs) : launch<8, 1>(p, batch, pairs);
  else {
    TORCH_CHECK(q_len == 8 && page == 64);
    fly ? launch<8, 64, 1>(p, batch, pairs) : res ? launch<8, 64, 2>(p, batch, pairs) : launch<8, 64>(p, batch, pairs);
  }
}

int64_t max_clusters(int64_t q_len, int64_t page, int64_t size) {
  using namespace verify;
  TORCH_CHECK(q_len == 8, "verify only");
  return page == 1 ? max_clusters<8, 1>(size) : max_clusters<8, 64>(size);
}

#undef D32
#undef DLIST

namespace opa {

constexpr int NCW = 3;
constexpr int NCT = 128 * NCW;
constexpr int THREADS = NCT + 128;
constexpr int PROD_REGS = 24;
constexpr int CONS_REGS = ((65536 - 128 * PROD_REGS) / NCT) & ~7;
static_assert(CONS_REGS <= 255 && CONS_REGS * NCT + PROD_REGS * 128 <= 65536, "registers");
constexpr int QB = 8 * NCW;
constexpr int KB = 160;
constexpr int KPAD = 320;
constexpr int NKC = KB / 32;
constexpr int NKST = 8, NVST = 4;
static_assert(NKST >= NVST && (NKST & (NKST - 1)) == 0 && (NVST & (NVST - 1)) == 0, "stages");
constexpr int NR = 64 * NCW;
constexpr int PART_FLOATS = NR * 66;
constexpr int MAX_GRID = 256;
constexpr int MINB = 4;
constexpr int MAXB = 1024;
constexpr float PK = 8.f;

constexpr int OFF_Q = 0;
constexpr int KSLOT = KB * 64;
constexpr int VSLOT = KB * 64;
constexpr int OFF_K = NCW * 8192;
constexpr int OFF_V = OFF_K + NKST * KSLOT;
constexpr int OFF_BAR = OFF_V + NVST * VSLOT;
constexpr int OFF_FLAG = OFF_BAR + 8 * 2 * NVST;
constexpr int OFF_ISS = OFF_FLAG + 16;
constexpr int SMEM_BYTES = OFF_ISS + 32 + 1024;
static_assert(SMEM_BYTES <= 232448, "smem");

constexpr int HDR_INTS = 16;
constexpr int SEG_W = 4;
struct Meta {
  int* hdr;
  int4* req;
  int* first_unit;
  int* cta_start;
  int* counters;
  int4* units;
};

DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
DEVI void tma3d(uint32_t dst, const CUtensorMap* map, int x, int y, int z, uint32_t bar) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];" ::
          "r"(dst),
      "l"(reinterpret_cast<uint64_t>(map)),
      "r"(x),
      "r"(y),
      "r"(z),
      "r"(bar)
      : "memory");
}
DEVI uint4 lds128(uint32_t addr) {
  uint4 v;
  asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
  return v;
}
DEVI void sts128(uint32_t addr, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}
DEVI void sts32(uint32_t addr, uint32_t v) {
  asm volatile("st.shared.b32 [%0], %1;" ::"r"(addr), "r"(v) : "memory");
}
DEVI uint32_t lds32(uint32_t addr) {
  uint32_t v;
  asm volatile("ld.shared.b32 %0, [%1];" : "=r"(v) : "r"(addr) : "memory");
  return v;
}
DEVI uint4 ldg128(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DEVI void pdl_trigger() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
DEVI void pdl_wait() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}
DEVI uint64_t desc_k64(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
DEVI uint64_t desc_v32(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
}
#define D32(d)                                                                                                 \
  "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]),     \
      "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), \
      "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), \
      "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), \
      "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
#define D32W(d)                                                                                                \
  "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]),     \
      "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), \
      "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), \
      "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), \
      "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3])
#define APF_S80                                                                      \
  "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "           \
  "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, " \
  "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, " \
  "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, " \
  "%64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79"
template <int ACC>
DEVI void wg_ss8n160(float (&s)[20][4], uint64_t da, uint64_t db) {
  if constexpr (ACC == 0) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 0, 0;\n"
        " wgmma.mma_async.sync.aligned.m64n160k32.f32.e4m3.e4m3 {" APF_S80 "}, %80, %81, p, 1, 1;\n}\n"
        : "=f"(s[0][0]),
          "=f"(s[0][1]),
          "=f"(s[0][2]),
          "=f"(s[0][3]),
          "=f"(s[1][0]),
          "=f"(s[1][1]),
          "=f"(s[1][2]),
          "=f"(s[1][3]),
          "=f"(s[2][0]),
          "=f"(s[2][1]),
          "=f"(s[2][2]),
          "=f"(s[2][3]),
          "=f"(s[3][0]),
          "=f"(s[3][1]),
          "=f"(s[3][2]),
          "=f"(s[3][3]),
          "=f"(s[4][0]),
          "=f"(s[4][1]),
          "=f"(s[4][2]),
          "=f"(s[4][3]),
          "=f"(s[5][0]),
          "=f"(s[5][1]),
          "=f"(s[5][2]),
          "=f"(s[5][3]),
          "=f"(s[6][0]),
          "=f"(s[6][1]),
          "=f"(s[6][2]),
          "=f"(s[6][3]),
          "=f"(s[7][0]),
          "=f"(s[7][1]),
          "=f"(s[7][2]),
          "=f"(s[7][3]),
          "=f"(s[8][0]),
          "=f"(s[8][1]),
          "=f"(s[8][2]),
          "=f"(s[8][3]),
          "=f"(s[9][0]),
          "=f"(s[9][1]),
          "=f"(s[9][2]),
          "=f"(s[9][3]),
          "=f"(s[10][0]),
          "=f"(s[10][1]),
          "=f"(s[10][2]),
          "=f"(s[10][3]),
          "=f"(s[11][0]),
          "=f"(s[11][1]),
          "=f"(s[11][2]),
          "=f"(s[11][3]),
          "=f"(s[12][0]),
          "=f"(s[12][1]),
          "=f"(s[12][2]),
          "=f"(s[12][3]),
          "=f"(s[13][0]),
          "=f"(s[13][1]),
          "=f"(s[13][2]),
          "=f"(s[13][3]),
          "=f"(s[14][0]),
          "=f"(s[14][1]),
          "=f"(s[14][2]),
          "=f"(s[14][3]),
          "=f"(s[15][0]),
          "=f"(s[15][1]),
          "=f"(s[15][2]),
          "=f"(s[15][3]),
          "=f"(s[16][0]),
          "=f"(s[16][1]),
          "=f"(s[16][2]),
          "=f"(s[16][3]),
          "=f"(s[17][0]),
          "=f"(s[17][1]),
          "=f"(s[17][2]),
          "=f"(s[17][3]),
          "=f"(s[18][0]),
          "=f"(s[18][1]),
          "=f"(s[18][2]),
          "=f"(s[18][3]),
          "=f"(s[19][0]),
          "=f"(s[19][1]),
          "=f"(s[19][2]),
          "=f"(s[19][3])
        : "l"(da), "l"(db));
    return;
  }
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
      " wgmma.mma_async.sync.aligned.m64n160k32.f32.e4m3.e4m3 {" APF_S80 "}, %80, %81, p, 1, 1;\n}\n"
      : "+f"(s[0][0]),
        "+f"(s[0][1]),
        "+f"(s[0][2]),
        "+f"(s[0][3]),
        "+f"(s[1][0]),
        "+f"(s[1][1]),
        "+f"(s[1][2]),
        "+f"(s[1][3]),
        "+f"(s[2][0]),
        "+f"(s[2][1]),
        "+f"(s[2][2]),
        "+f"(s[2][3]),
        "+f"(s[3][0]),
        "+f"(s[3][1]),
        "+f"(s[3][2]),
        "+f"(s[3][3]),
        "+f"(s[4][0]),
        "+f"(s[4][1]),
        "+f"(s[4][2]),
        "+f"(s[4][3]),
        "+f"(s[5][0]),
        "+f"(s[5][1]),
        "+f"(s[5][2]),
        "+f"(s[5][3]),
        "+f"(s[6][0]),
        "+f"(s[6][1]),
        "+f"(s[6][2]),
        "+f"(s[6][3]),
        "+f"(s[7][0]),
        "+f"(s[7][1]),
        "+f"(s[7][2]),
        "+f"(s[7][3]),
        "+f"(s[8][0]),
        "+f"(s[8][1]),
        "+f"(s[8][2]),
        "+f"(s[8][3]),
        "+f"(s[9][0]),
        "+f"(s[9][1]),
        "+f"(s[9][2]),
        "+f"(s[9][3]),
        "+f"(s[10][0]),
        "+f"(s[10][1]),
        "+f"(s[10][2]),
        "+f"(s[10][3]),
        "+f"(s[11][0]),
        "+f"(s[11][1]),
        "+f"(s[11][2]),
        "+f"(s[11][3]),
        "+f"(s[12][0]),
        "+f"(s[12][1]),
        "+f"(s[12][2]),
        "+f"(s[12][3]),
        "+f"(s[13][0]),
        "+f"(s[13][1]),
        "+f"(s[13][2]),
        "+f"(s[13][3]),
        "+f"(s[14][0]),
        "+f"(s[14][1]),
        "+f"(s[14][2]),
        "+f"(s[14][3]),
        "+f"(s[15][0]),
        "+f"(s[15][1]),
        "+f"(s[15][2]),
        "+f"(s[15][3]),
        "+f"(s[16][0]),
        "+f"(s[16][1]),
        "+f"(s[16][2]),
        "+f"(s[16][3]),
        "+f"(s[17][0]),
        "+f"(s[17][1]),
        "+f"(s[17][2]),
        "+f"(s[17][3]),
        "+f"(s[18][0]),
        "+f"(s[18][1]),
        "+f"(s[18][2]),
        "+f"(s[18][3]),
        "+f"(s[19][0]),
        "+f"(s[19][1]),
        "+f"(s[19][2]),
        "+f"(s[19][3])
      : "l"(da), "l"(db));
}
#undef APF_S80
DEVI void wg_rs8(float (&d)[8][4], const uint32_t (&a)[4], uint64_t db) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %37, 0;\n"
      " wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, "
      "%11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, "
      "%31}, {%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
      : D32(d)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
DEVI float inv_sum(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return (x == 0.f || x != x) ? 0.f : y;
}

DEVI int cta_find(const int* cs, int G, int x) {
  int lo = 0, hi = G;
  while (hi - lo > 1) {
    const int mid = (lo + hi) >> 1;
    if (__ldg(cs + mid) <= x)
      lo = mid;
    else
      hi = mid;
  }
  return lo;
}

DEVI void warp_scan(const int* in, int* out, int n, int lane) {
  int run = 0;
  for (int base = 0; base < n; base += 32) {
    const int i = base + lane;
    const int v = i < n ? in[i] : 0;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int y = __shfl_up_sync(0xffffffffu, x, o);
      if (lane >= o) x += y;
    }
    if (i < n) out[i] = run + x - v;
    run += __shfl_sync(0xffffffffu, x, 31);
  }
  if (lane == 0) out[n] = run;
}

struct GParams {
  const uint8_t* kc;
  const uint8_t* vc;
  const int* pt;
  const int* cs;
  const int* cu;
  uint8_t* kd;
  uint8_t* vd;
  Meta m;
  int B, W, umax, ga;
  long long C;
};

constexpr int GPOS = 64;
constexpr int GRS = 132, GVS = 80;

DEVI void load_requests(const GParams& p, int* s_q, int* s_len, int* s_pl, int* s_koff) {
  const int tid = threadIdx.x;
  for (int b = tid; b < p.B; b += blockDim.x) {
    const int q = p.cu[b + 1] - p.cu[b];
    const int L = min(p.cs[b], p.W);
    s_q[b] = q;
    s_len[b] = L;
    s_pl[b] = q > 0 ? (L + KPAD - 1) / KPAD * KPAD : 0;
  }
  __syncthreads();
  if (tid < 32) warp_scan(s_pl, s_koff, p.B, tid);
  __syncthreads();
}

DEVI void plan(const GParams& p, int* s_q, int* s_len, int* s_pl, int* s_koff, int* s_ub, int* s_tmp) {
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  for (int b = tid; b < p.B; b += blockDim.x) {
    const bool fit = s_pl[b] > 0 && (long long)s_koff[b + 1] <= p.C;
    s_tmp[b] = fit ? 2 * ((s_q[b] + QB - 1) / QB) : 0;
    p.m.req[b] = make_int4(p.cu[b], s_q[b], s_len[b], fit ? s_koff[b] : -1);
  }
  __syncthreads();
  if (tid < 32) warp_scan(s_tmp, s_ub, p.B, lane);
  __syncthreads();
  const int U = min(s_ub[p.B], p.umax);
  const int per = (U + blockDim.x - 1) / blockDim.x;
  const int u0 = min(U, tid * per), u1 = min(U, u0 + per);
  auto unit = [&](int k, int& bh, int& qb, int& nkb) {
    int lo = 0, hi = p.B;
    while (hi - lo > 1) {
      const int mid = (lo + hi) >> 1;
      if (s_ub[mid] <= k)
        lo = mid;
      else
        hi = mid;
    }
    const int b = lo, q = s_q[b], nqb = (q + QB - 1) / QB, loc = k - s_ub[b];
    const int h = loc / nqb;
    qb = loc - h * nqb;
    bh = b * 2 + h;
    const int q0 = qb * QB, nq = min(QB, q - q0);
    const int kv_end = s_len[b] - q + q0 + nq;
    nkb = max(1, (kv_end + KB - 1) / KB);
  };
  int sum = 0;
  for (int k = u0; k < u1; ++k) {
    int bh, qb, nkb;
    unit(k, bh, qb, nkb);
    sum += nkb;
  }
  __shared__ int s_w[8];
  int x = sum;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, x, o);
    if (lane >= o) x += y;
  }
  if (lane == 31) s_w[wid] = x;
  __syncthreads();
  int wbase = 0, TB = 0;
  for (int w = 0; w < 8; ++w) {
    if (w < wid) wbase += s_w[w];
    TB += s_w[w];
  }
  int run = wbase + x - sum;
  const int G = TB > 0 ? min(p.ga, (TB + MINB - 1) / MINB) : 0;
  const long long TC = (long long)TB + (long long)SEG_W * U;
  for (int k = u0; k < u1; ++k) {
    int bh, qb, nkb;
    unit(k, bh, qb, nkb);
    p.m.units[k] = make_int4(bh, qb, run, nkb);
    p.m.counters[k] = 0;
    const long long cst = (long long)run + (long long)SEG_W * k, cend = cst + SEG_W + nkb;
    for (long long i = (cst * G + TC - 1) / TC; i < G && i * TC / G < cend; ++i) {
      p.m.cta_start[i] = run + (int)max(0ll, i * TC / G - cst - SEG_W);
      p.m.first_unit[i] = k;
    }
    run += nkb;
  }
  if (tid == 0) p.m.cta_start[G] = TB;
  if (tid == 0) {
    int skipped = 0;
    for (int b = 0; b < p.B; ++b)
      skipped += (s_pl[b] > 0 && (long long)s_koff[b + 1] > p.C) ? 1 : 0;
    p.m.hdr[0] = TB;
    p.m.hdr[1] = G;
    p.m.hdr[2] = U;
    p.m.hdr[3] = skipped;
    p.m.hdr[4] = s_koff[p.B];
  }
}

__global__ void __launch_bounds__(256) gather_kernel(const __grid_constant__ GParams p) {
  __shared__ int s_q[MAXB], s_len[MAXB], s_pl[MAXB], s_koff[MAXB + 1];
  __shared__ __align__(16) uint8_t sraw[GPOS * GRS];
  __shared__ __align__(16) uint8_t sv[128 * GVS];
  pdl_trigger();
  pdl_wait();
  load_requests(p, s_q, s_len, s_pl, s_koff);
  if (blockIdx.x == 0) {
    int* s_ub = reinterpret_cast<int*>(sv);
    int* s_tmp = reinterpret_cast<int*>(sraw);
    static_assert(4 * (MAXB + 1) <= 128 * GVS && 4 * MAXB <= GPOS * GRS, "plan arrays");
    plan(p, s_q, s_len, s_pl, s_koff, s_ub, s_tmp);
    return;
  }
  int total = 0;
  {
    int lo = 0, hi = p.B;
    if ((long long)s_koff[p.B] <= p.C)
      total = s_koff[p.B];
    else {
      lo = 0;
      hi = p.B;
      while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if ((long long)s_koff[mid] <= p.C)
          lo = mid;
        else
          hi = mid - 1;
      }
      total = s_koff[lo];
    }
  }
  const int tid = threadIdx.x;
  const uint32_t sr = smem_u32(sraw), svb = smem_u32(sv);
  const int nch = total / GPOS;
  for (int ch = blockIdx.x - 1; ch < nch; ch += gridDim.x - 1) {
    const int X = ch * GPOS;
    int lo = 0, hi = p.B;
    while (hi - lo > 1) {
      const int mid = (lo + hi) >> 1;
      if (s_koff[mid] <= X)
        lo = mid;
      else
        hi = mid;
    }
    const int b = lo, len = s_len[b], cs = X - s_koff[b];
    const int* ptab = p.pt + (size_t)b * p.W;
    uint4 kv[2], vv[2];
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = tid + 256 * it, pos = cs + (idx >> 3), c = idx & 7;
      kv[it] = vv[it] = make_uint4(0u, 0u, 0u, 0u);
      if (pos < len) {
        const long long row = (long long)ptab[pos];
        kv[it] = ldg128(p.kc + row * 128 + 16 * c);
        vv[it] = ldg128(p.vc + row * 128 + 16 * c);
      }
    }
    __syncthreads();
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = tid + 256 * it, kp = idx >> 3, c = idx & 7;
      *reinterpret_cast<uint4*>(p.kd + ((size_t)(c >> 2) * p.C + X + kp) * 64 + 16 * (c & 3)) = kv[it];
      const uint32_t a = sr + kp * GRS + 16 * c;
      sts32(a, vv[it].x);
      sts32(a + 4, vv[it].y);
      sts32(a + 8, vv[it].z);
      sts32(a + 12, vv[it].w);
    }
    __syncthreads();
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = tid + 256 * it, quad = idx & 15, wi = idx >> 4;
      const int k0 = (quad & 8) * 4 + (quad & 4) * 4 + (quad & 3) * 2;
      const uint32_t w0 = lds32(sr + k0 * GRS + 4 * wi), w1 = lds32(sr + (k0 + 1) * GRS + 4 * wi);
      const uint32_t w2 = lds32(sr + (k0 + 8) * GRS + 4 * wi), w3 = lds32(sr + (k0 + 9) * GRS + 4 * wi);
      const uint32_t t0 = __byte_perm(w0, w1, 0x5140), t1 = __byte_perm(w0, w1, 0x7362);
      const uint32_t t2 = __byte_perm(w2, w3, 0x5140), t3 = __byte_perm(w2, w3, 0x7362);
      const uint32_t d = svb + (4 * wi) * GVS + 4 * quad;
      sts32(d, __byte_perm(t0, t2, 0x5410));
      sts32(d + GVS, __byte_perm(t0, t2, 0x7632));
      sts32(d + 2 * GVS, __byte_perm(t1, t3, 0x5410));
      sts32(d + 3 * GVS, __byte_perm(t1, t3, 0x7632));
    }
    __syncthreads();
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = tid + 256 * it, row = idx >> 2, part = idx & 3;
      const uint4 x = lds128(svb + row * GVS + 16 * part);
      const size_t tile = (size_t)(row >> 6) * (p.C / 32) + X / 32 + (part >> 1);
      *reinterpret_cast<uint4*>(p.vd + (tile * 64 + (row & 63)) * 32 + 16 * (part & 1)) = x;
    }
  }
}

struct AParams {
  CUtensorMap kmap;
  CUtensorMap vmap;
  const uint8_t* q;
  __nv_bfloat16* out;
  Meta m;
  float* part;
  const float* qd;
  const float* kd;
  const float* vd;
  int qds, kds, vds;
  int qdh, kdh, vdh;
  int c32;
  float c_log2;
};

DEVI void fence9(float (&d)[8][4]) {
#pragma unroll
  for (int n = 0; n < 8; ++n)
#pragma unroll
    for (int e = 0; e < 4; ++e)
      asm volatile("" : "+f"(d[n][e])::"memory");
}
DEVI void fence_s(float (&d)[20][4]) {
#pragma unroll
  for (int n = 0; n < 20; ++n)
#pragma unroll
    for (int e = 0; e < 4; ++e)
      asm volatile("" : "+f"(d[n][e])::"memory");
}
DEVI void fence_pf(uint32_t (&pf)[NKC][4]) {
#pragma unroll
  for (int k = 0; k < NKC; ++k)
#pragma unroll
    for (int e = 0; e < 4; ++e)
      asm volatile("" : "+r"(pf[k][e])::"memory");
}
template <int ID, int N>
DEVI void nbar() {
  asm volatile("bar.sync %0, %1;" ::"n"(ID), "n"(N) : "memory");
}
DEVI void sched_sync(uint32_t cw) {
  asm volatile("bar.sync %0, 256;" ::"r"(4 + cw) : "memory");
}
DEVI void sched_arrive(uint32_t cw) {
  asm volatile("bar.arrive %0, 256;" ::"r"(4 + (cw + 1 == NCW ? 0 : cw + 1)) : "memory");
}
DEVI void wg_bar(int cw) {
  if (cw == 0)
    nbar<1, 128>();
  else if (cw == 1)
    nbar<2, 128>();
  else
    nbar<3, 128>();
}
DEVI void mask160(float (&s)[20][4], int lim_hi) {
  const int c0 = 2 * (threadIdx.x & 3);
#pragma unroll
  for (int j = 0; j < 20; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e)
      if (8 * j + c0 + (e & 1) > lim_hi) s[j][e] = -INFINITY;
}
DEVI void pack_p8(const float (&s)[20][4], uint32_t (&pf)[NKC][4]) {
#pragma unroll
  for (int kk = 0; kk < NKC; ++kk)
#pragma unroll
    for (int cc = 0; cc < 2; ++cc) {
      const int n = 4 * kk + 2 * cc;
      pf[kk][2 * cc] = e4m3x4(s[n][0], s[n][1], s[n + 1][0], s[n + 1][1]);
      pf[kk][2 * cc + 1] = e4m3x4(s[n][2], s[n][3], s[n + 1][2], s[n + 1][3]);
    }
}
DEVI float rmax_quad(float x) {
  x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 2));
  return fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 1));
}
template <bool MASK>
DEVI bool
softmax160(float (&s)[20][4], float& m0, float& m1, float& l0, float& l1, float& al0, float& al1, float c, int lim_hi) {
  if constexpr (MASK) mask160(s, lim_hi);
  float a[4], b[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    a[j] = fmaxf(fmaxf(s[j][0], s[j][1]), fmaxf(s[j + 4][0], s[j + 4][1]));
    b[j] = fmaxf(fmaxf(s[j][2], s[j][3]), fmaxf(s[j + 4][2], s[j + 4][3]));
#pragma unroll
    for (int r = 8; r < 20; r += 4) {
      a[j] = fmaxf(a[j], fmaxf(s[j + r][0], s[j + r][1]));
      b[j] = fmaxf(b[j], fmaxf(s[j + r][2], s[j + r][3]));
    }
  }
  const float mx0 = rmax_quad(fmaxf(fmaxf(a[0], a[1]), fmaxf(a[2], a[3])));
  const float mx1 = rmax_quad(fmaxf(fmaxf(b[0], b[1]), fmaxf(b[2], b[3])));
  al0 = al1 = 1.f;
  const float n0 = fmaxf(m0, mx0), n1 = fmaxf(m1, mx1);
  const bool resc = __any_sync(0xffffffffu, n0 != m0 || n1 != m1);
  if (resc) {
    al0 = ex2(__fmul_rn(__fsub_rn(m0, n0 == -INFINITY ? 0.f : n0), c));
    al1 = ex2(__fmul_rn(__fsub_rn(m1, n1 == -INFINITY ? 0.f : n1), c));
    m0 = n0;
    m1 = n1;
  }
  const float ms0 = m0 == -INFINITY ? 0.f : fmaf(m0, c, -PK), ms1 = m1 == -INFINITY ? 0.f : fmaf(m1, c, -PK);
#pragma unroll
  for (int j = 0; j < 20; ++j) {
    s[j][0] = ex2(fmaf(s[j][0], c, -ms0));
    s[j][1] = ex2(fmaf(s[j][1], c, -ms0));
    s[j][2] = ex2(fmaf(s[j][2], c, -ms1));
    s[j][3] = ex2(fmaf(s[j][3], c, -ms1));
  }
  float a0 = s[0][0] + s[0][1], a1 = s[1][0] + s[1][1], a2 = s[2][0] + s[2][1], a3 = s[3][0] + s[3][1];
  float b0 = s[0][2] + s[0][3], b1 = s[1][2] + s[1][3], b2 = s[2][2] + s[2][3], b3 = s[3][2] + s[3][3];
#pragma unroll
  for (int j = 4; j < 20; j += 4) {
    a0 += s[j][0] + s[j][1];
    a1 += s[j + 1][0] + s[j + 1][1];
    a2 += s[j + 2][0] + s[j + 2][1];
    a3 += s[j + 3][0] + s[j + 3][1];
    b0 += s[j][2] + s[j][3];
    b1 += s[j + 1][2] + s[j + 1][3];
    b2 += s[j + 2][2] + s[j + 2][3];
    b3 += s[j + 3][2] + s[j + 3][3];
  }
  l0 = fmaf(l0, al0, (a0 + a1) + (a2 + a3));
  l1 = fmaf(l1, al1, (b0 + b1) + (b2 + b3));
  return resc;
}

struct Iss {
  int t, x, u, end, koff, h, first;
};
DEVI void iss_load(Iss& is, const AParams& p, int X1) {
  const int4 un = p.m.units[is.u];
  {
    const int4 rq0 = p.m.req[un.x >> 1];
    const int q0 = un.y * QB, nq = min(QB, rq0.y - q0);
    const uint8_t* base = p.q + ((size_t)(rq0.x + q0) * 1024 + (un.x & 1) * 512);
    for (int k = 0; k < nq; ++k)
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], 512;" ::"l"(base + (size_t)k * 1024) : "memory");
  }
  is.end = min(un.z + un.w, X1);
  is.koff = p.m.req[un.x >> 1].w + (un.z + un.w - 1) * KB;
  is.h = un.x & 1;
  is.first = 1;
}
DEVI void iss_issue(Iss& is, const AParams& p, uint32_t sb, int X1) {
  const uint32_t KVFULL = sb + OFF_BAR, VEMPTY = KVFULL + 8 * NVST;
  const int t = is.t, vs = t & (NVST - 1);
  const bool next = is.x + 1 < is.end;
  mbar_wait(VEMPTY + 8 * vs, ((t / NVST) & 1) ^ 1);
  const int y = is.koff - is.x * KB;
  mbar_expect_tx(KVFULL + 8 * vs, VSLOT + (next ? KSLOT : 0) + (is.first ? KSLOT : 0));
  if (is.first) tma3d(sb + OFF_K + (t & (NKST - 1)) * KSLOT, &p.kmap, 0, y, is.h, KVFULL + 8 * vs);
  if (next) tma3d(sb + OFF_K + ((t + 1) & (NKST - 1)) * KSLOT, &p.kmap, 0, y - KB, is.h, KVFULL + 8 * vs);
  tma3d(sb + OFF_V + vs * VSLOT, &p.vmap, 0, 0, is.h * p.c32 + y / 32, KVFULL + 8 * vs);
  ++is.t;
  ++is.x;
  is.first = 0;
  if (is.x == is.end && is.x < X1) {
    ++is.u;
    iss_load(is, p, X1);
  }
}

struct C2 {
  float o[8][4];
  float s[20][4];
  uint32_t pf[NKC][4];
  float m0, m1;
  float l0, l1;
};
struct X2 {
  uint32_t kvfull, vempty;
  uint64_t dq, dk0, dv0;
  float c;
  int kbt, gb, P0w, g, lane, X0;
};

template <bool NEXT>
DEVI void citer(C2& st, const X2& x, int j, Iss& is, const AParams& p, uint32_t sb, int X1) {
  const int gj = x.gb + j;
  const int k0 = (x.kbt - j) * KB;
  const bool need_mask = k0 + KB - 1 > x.P0w;
  const int lim_hi = x.P0w + x.g - k0;
  float al0, al1;
  const bool resc = need_mask ? softmax160<true>(st.s, st.m0, st.m1, st.l0, st.l1, al0, al1, x.c, lim_hi)
                              : softmax160<false>(st.s, st.m0, st.m1, st.l0, st.l1, al0, al1, x.c, lim_hi);
  wg_wait<0>();
  fence9(st.o);
  fence_pf(st.pf);
  if (j > 0) {
    __syncwarp();
    if (x.lane == 0) mbar_arrive(x.vempty + 8 * ((gj - 1) & (NVST - 1)));
  }
  pack_p8(st.s, st.pf);
  const int vs = gj & (NVST - 1);
  mbar_wait(x.kvfull + 8 * vs, (gj / NVST) & 1);
  uint32_t cwt;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(cwt));
  cwt >>= 7;
  sched_sync(cwt);
  if constexpr (NEXT) {
    const int ks = (gj + 1) & (NKST - 1);
    fence_s(st.s);
    wg_fence();
    wg_ss8n160<0>(st.s, x.dq, x.dk0 + ks * (KSLOT >> 4));
    wg_ss8n160<1>(st.s, x.dq + 2, x.dk0 + ks * (KSLOT >> 4) + 2);
    wg_commit();
  }
  if (resc) {
#pragma unroll
    for (int jj = 0; jj < 8; ++jj) {
      st.o[jj][0] *= al0;
      st.o[jj][1] *= al0;
      st.o[jj][2] *= al1;
      st.o[jj][3] *= al1;
    }
  }
  fence9(st.o);
  fence_pf(st.pf);
  wg_fence();
  const uint64_t dv = x.dv0 + vs * (VSLOT >> 4);
#pragma unroll
  for (int kk = 0; kk < NKC; ++kk)
    wg_rs8(st.o, st.pf[kk], dv + kk * (2048 >> 4));
  wg_commit();
  sched_arrive(cwt);
  if constexpr (NEXT) {
    wg_wait<1>();
    fence_s(st.s);
  }
}

__global__ void __launch_bounds__(THREADS, 1) attn_kernel(const __grid_constant__ AParams p) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t sb = (smem_u32(smem_raw) + 1023u) & ~1023u;
  const uint32_t KVFULL = sb + OFF_BAR, VEMPTY = KVFULL + 8 * NVST;
  const uint32_t FLAG = sb + OFF_FLAG;
  if (threadIdx.x == 0) {
    for (int k = 0; k < NVST; ++k) {
      mbar_init(KVFULL + 8 * k, 1);
      mbar_init(VEMPTY + 8 * k, 4 * NCW);
    }
  }
  pdl_trigger();
  pdl_wait();
  const int G = p.m.hdr[1];
  if ((int)blockIdx.x >= G) return;
  const int X0 = p.m.cta_start[blockIdx.x], X1 = p.m.cta_start[blockIdx.x + 1];
  __syncthreads();
  if (threadIdx.x >= NCT) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(PROD_REGS));
    if (threadIdx.x == NCT && X1 > X0) {
      Iss& is = *reinterpret_cast<Iss*>(smem_raw + (sb - smem_u32(smem_raw)) + OFF_ISS);
      is.t = 0;
      is.x = X0;
      is.u = p.m.first_unit[blockIdx.x];
      iss_load(is, p, X1);
#pragma unroll 1
      for (int t = 0; t < X1 - X0; ++t)
        iss_issue(is, p, sb, X1);
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(CONS_REGS));

  const int cw = threadIdx.x >> 7, lane = threadIdx.x & 31;
  const uint32_t qs = sb + OFF_Q + cw * 8192;
  if (cw == 0) asm volatile("bar.arrive 4, 256;" ::: "memory");  // warpgroup 0 issues first
  X2 x;
  x.kvfull = KVFULL;
  x.vempty = VEMPTY;
  x.dq = desc_k(qs);
  x.dk0 = desc_k64(sb + OFF_K);
  x.dv0 = desc_v32(sb + OFF_V);
  x.X0 = X0;
  Iss& is = *reinterpret_cast<Iss*>(smem_raw + (sb - smem_u32(smem_raw)) + OFF_ISS);
  int u = p.m.first_unit[blockIdx.x], xs = X0, gb = 0;
#pragma unroll 1
  while (xs < X1) {
    uint32_t tid_o;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid_o));
    const int cwo = (int)(tid_o >> 7);
    const int tid = (int)(tid_o & 127), w = tid >> 5, g = (tid & 31) >> 2, t4 = tid & 3;
    const int R0 = cwo * 64 + 16 * w + g, R1 = R0 + 8;
    x.g = g;
    x.lane = tid & 31;
    const int4 un = p.m.units[u];
    const int b = un.x >> 1, h = un.x & 1, qb = un.y, U0 = un.z, nkb = un.w;
    const int4 rq = p.m.req[b];
    const int kb0 = xs - U0, n = min(U0 + nkb, X1) - xs;
    const int q0 = qb * QB, nq = min(QB, rq.y - q0);
    const int P0 = rq.z - rq.y + q0;
    wg_bar(cw);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int row = (tid >> 2) + 32 * k, ch = tid & 3;
      const int qq = 8 * cwo + (row & 7), hh = row >> 3;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (qq < nq) v = ldg128(p.q + ((size_t)(rq.x + q0 + qq) * 1024 + (8 * h + hh) * 64 + ch * 16));
      sts128(qs + row * 128 + ((ch ^ (row & 7)) << 4), v.x, v.y, v.z, v.w);
    }
    fence_proxy_async();
    wg_bar(cw);
    x.c = p.c_log2 * (__ldg(p.qd + b * p.qds + h * p.qdh) * __ldg(p.kd + b * p.kds + h * p.kdh));
    x.kbt = nkb - 1 - kb0;
    x.gb = gb;
    x.P0w = P0 + 8 * cwo;
    const float vsc = __ldg(p.vd + b * p.vds + h * p.vdh);

    C2 st;
#pragma unroll
    for (int j = 0; j < 8; ++j)
      st.o[j][0] = st.o[j][1] = st.o[j][2] = st.o[j][3] = 0.f;
    st.m0 = st.m1 = -INFINITY;
    st.l0 = st.l1 = 0.f;
    fence9(st.o);
    mbar_wait(KVFULL + 8 * (gb & (NVST - 1)), (gb / NVST) & 1);
    wg_fence();
    wg_ss8n160<0>(st.s, x.dq, x.dk0 + (gb & (NKST - 1)) * (KSLOT >> 4));
    wg_ss8n160<1>(st.s, x.dq + 2, x.dk0 + (gb & (NKST - 1)) * (KSLOT >> 4) + 2);
    wg_commit();
    wg_wait<0>();
    fence_s(st.s);
#pragma unroll 1
    for (int j = 0; j + 1 < n; ++j)
      citer<true>(st, x, j, is, p, sb, X1);
    citer<false>(st, x, n - 1, is, p, sb, X1);
    wg_wait<0>();
    fence9(st.o);
    __syncwarp();
    if (lane == 0) mbar_arrive(VEMPTY + 8 * ((gb + n - 1) & (NVST - 1)));

    float l0 = st.l0, l1 = st.l1;
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    float (&o)[8][4] = st.o;
    const int c0 = cta_find(p.m.cta_start, G, U0), c1 = cta_find(p.m.cta_start, G, U0 + nkb - 1);
    const int qi = 8 * cwo + g;
    bool store = true;
    float f0, f1;
    if (c0 == c1) {
      f0 = inv_sum(l0) * vsc;
      f1 = inv_sum(l1) * vsc;
    } else {
      {
        float* part = p.part + ((size_t)blockIdx.x * 2 + (xs == X0 ? 0 : 1)) * PART_FLOATS;
#pragma unroll
        for (int jj = 0; jj < 8; ++jj) {
          *reinterpret_cast<float2*>(part + R0 * 64 + 8 * jj + 2 * t4) = make_float2(o[jj][0], o[jj][1]);
          *reinterpret_cast<float2*>(part + R1 * 64 + 8 * jj + 2 * t4) = make_float2(o[jj][2], o[jj][3]);
        }
        if (t4 == 0) {
          part[NR * 64 + R0] = st.m0 * x.c;
          part[NR * 64 + R1] = st.m1 * x.c;
          part[NR * 65 + R0] = l0;
          part[NR * 65 + R1] = l1;
        }
      }
      __threadfence();
      nbar<9, NCT>();
      if (threadIdx.x == 0) {
        const int old = atomicAdd(p.m.counters + u, 1);
        sts32(FLAG, old == c1 - c0 ? 1u : 0u);
      }
      nbar<9, NCT>();
      store = lds32(FLAG) != 0u;
      if (store) {
        __threadfence();
        const bool first0 = p.m.cta_start[c0] == U0;
        auto slot = [&](int c) { return p.part + ((size_t)c * 2 + (c > c0 || first0 ? 0 : 1)) * PART_FLOATS; };
        float M0 = -INFINITY, M1 = -INFINITY;
        for (int c = c0; c <= c1; ++c) {
          const float* ps_ = slot(c);
          M0 = fmaxf(M0, __ldcg(ps_ + NR * 64 + R0));
          M1 = fmaxf(M1, __ldcg(ps_ + NR * 64 + R1));
        }
        const float Mu0 = M0 == -INFINITY ? 0.f : M0, Mu1 = M1 == -INFINITY ? 0.f : M1;
        float L0 = 0.f, L1 = 0.f;
#pragma unroll
        for (int jj = 0; jj < 8; ++jj)
          o[jj][0] = o[jj][1] = o[jj][2] = o[jj][3] = 0.f;
        for (int c = c0; c <= c1; ++c) {
          const float* ps_ = slot(c);
          const float w0 = ex2(__ldcg(ps_ + NR * 64 + R0) - Mu0), w1 = ex2(__ldcg(ps_ + NR * 64 + R1) - Mu1);
          L0 += w0 * __ldcg(ps_ + NR * 65 + R0);
          L1 += w1 * __ldcg(ps_ + NR * 65 + R1);
#pragma unroll
          for (int jj = 0; jj < 8; ++jj) {
            const float2 a = __ldcg(reinterpret_cast<const float2*>(ps_ + R0 * 64 + 8 * jj + 2 * t4));
            const float2 d = __ldcg(reinterpret_cast<const float2*>(ps_ + R1 * 64 + 8 * jj + 2 * t4));
            o[jj][0] += w0 * a.x;
            o[jj][1] += w0 * a.y;
            o[jj][2] += w1 * d.x;
            o[jj][3] += w1 * d.y;
          }
        }
        f0 = inv_sum(L0) * vsc;
        f1 = inv_sum(L1) * vsc;
      }
    }
    if (store && qi < nq) {
      __nv_bfloat16* op = p.out + (size_t)(rq.x + q0 + qi) * 1024 + (8 * h + 2 * w) * 64 + 2 * t4;
#pragma unroll
      for (int jj = 0; jj < 8; ++jj) {
        *reinterpret_cast<__nv_bfloat162*>(op + 8 * jj) = __floats2bfloat162_rn(o[jj][0] * f0, o[jj][1] * f0);
        *reinterpret_cast<__nv_bfloat162*>(op + 64 + 8 * jj) = __floats2bfloat162_rn(o[jj][2] * f1, o[jj][3] * f1);
      }
    }
    gb += n;
    xs += n;
    ++u;
  }
}

template <typename... KArgs, typename... Args>
void launch_pdl(void (*k)(KArgs...), dim3 grid, unsigned block, size_t smem, cudaStream_t st, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = dim3(block, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k, static_cast<KArgs>(args)...));
}

}  // namespace opa

static CUtensorMap opa_map3(void* ptr, int64_t d0, int64_t d1, int64_t nz, int b0, int b1, int b2) {
  using namespace opa;
  CUtensorMap map;
  const cuuint64_t dims[3] = {(cuuint64_t)d0, (cuuint64_t)d1, (cuuint64_t)nz};
  const cuuint64_t strides[2] = {(cuuint64_t)d0, (cuuint64_t)(d0 * d1)};
  const cuuint32_t box[3] = {(cuuint32_t)b0, (cuuint32_t)b1, (cuuint32_t)b2};
  const cuuint32_t estr[3] = {1, 1, 1};
  const CUresult r = cuTensorMapEncodeTiled(
      &map,
      CU_TENSOR_MAP_DATA_TYPE_UINT8,
      3,
      ptr,
      dims,
      strides,
      box,
      estr,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      b0 == 128  ? CU_TENSOR_MAP_SWIZZLE_128B
      : b0 == 64 ? CU_TENSOR_MAP_SWIZZLE_64B
                 : CU_TENSOR_MAP_SWIZZLE_32B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  return map;
}

static int64_t opa_umax(int64_t T, int64_t B) {
  return 2 * ((T + opa::QB - 1) / opa::QB + B);
}

int64_t attn_prefill_meta_ints(int64_t T, int64_t B) {
  using namespace opa;
  const int64_t umax = opa_umax(T, B);
  return opa::HDR_INTS + 4 * B + opa::MAX_GRID + (opa::MAX_GRID + 4) + ((umax + 3) & ~(int64_t)3) + 4 * umax;
}

int64_t attn_prefill_part_floats() {
  return (int64_t)2 * opa::MAX_GRID * opa::PART_FLOATS;
}

static void opa_run(
    torch::Tensor q,
    torch::Tensor k_cache,
    torch::Tensor v_cache,
    torch::Tensor page_table,
    torch::Tensor cache_seqlens,
    torch::Tensor cu_seqlens_q,
    torch::Tensor q_descale,
    torch::Tensor k_descale,
    torch::Tensor v_descale,
    torch::Tensor out,
    torch::Tensor kd,
    torch::Tensor vd,
    torch::Tensor meta,
    torch::Tensor part,
    double softmax_scale,
    bool attn) {
  using namespace opa;
  TORCH_CHECK(
      q.is_cuda() && q.element_size() == 1 && q.dim() == 3 && q.size(1) == 16 && q.size(2) == 64 && q.is_contiguous(),
      "q: E4M3 [T, 16, 64] contiguous");
  TORCH_CHECK(
      out.scalar_type() == at::kBFloat16 && out.is_contiguous() && out.numel() == q.numel(),
      "out: BF16 [T, 16, 64] contiguous");
  TORCH_CHECK(
      k_cache.element_size() == 1 && v_cache.element_size() == 1 && k_cache.is_contiguous() &&
          v_cache.is_contiguous() && k_cache.size(-1) == 64 && k_cache.size(-2) == 2 && v_cache.size(-1) == 64 &&
          v_cache.size(-2) == 2,
      "caches: E4M3 [slots, (1,) 2, 64] contiguous (page size 1)");
  TORCH_CHECK(
      page_table.scalar_type() == at::kInt && page_table.dim() == 2 && page_table.is_contiguous(),
      "page_table int32 [B, W]");
  const int64_t B = page_table.size(0), W = page_table.size(1), T = q.size(0);
  TORCH_CHECK(B <= opa::MAXB, "at most ", opa::MAXB, " requests");
  TORCH_CHECK(
      cache_seqlens.scalar_type() == at::kInt && cache_seqlens.numel() >= B && cu_seqlens_q.scalar_type() == at::kInt &&
          cu_seqlens_q.numel() >= B + 1 && cache_seqlens.is_contiguous() && cu_seqlens_q.is_contiguous(),
      "cache_seqlens int32 [B], cu_seqlens_q int32 [B + 1]");
  auto ds = [&](const torch::Tensor& t, const char* name) {
    TORCH_CHECK(
        t.scalar_type() == at::kFloat && t.is_contiguous() && (t.numel() == 1 || t.numel() == 2 || t.numel() >= 2 * B),
        name,
        ": float32 [B, 2], [1, 2] or one value");
    return t.numel() == 1 || (t.numel() == 2 && B > 1) ? 0 : 2;
  };
  const int qds = ds(q_descale, "q_descale"), kds = ds(k_descale, "k_descale"), vds = ds(v_descale, "v_descale");
  TORCH_CHECK(
      kd.is_contiguous() && vd.is_contiguous() && kd.element_size() == 1 && vd.element_size() == 1 &&
          kd.numel() == vd.numel() && kd.numel() % (2 * 64 * opa::KPAD) == 0,
      "kd, vd: 2 * C * 64 bytes each, C % 320 == 0");
  const int64_t C = kd.numel() / 128;
  TORCH_CHECK(C < (1ll << 31) - opa::KB, "C too large");
  TORCH_CHECK(
      meta.scalar_type() == at::kInt && meta.is_contiguous() && meta.numel() >= attn_prefill_meta_ints(T, B),
      "meta: int32 >= attn_prefill_meta_ints(T, B)");
  TORCH_CHECK(
      part.scalar_type() == at::kFloat && part.is_contiguous() && part.numel() >= attn_prefill_part_floats(),
      "part: float32 >= attn_prefill_part_floats()");
  if (T == 0 || B == 0) return;
  int dev = 0, sms = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  const int ga = std::min(sms, opa::MAX_GRID);
  const int64_t umax = opa_umax(T, B);
  int* mp = meta.data_ptr<int>();
  opa::Meta m;
  m.hdr = mp;
  m.req = reinterpret_cast<int4*>(mp + opa::HDR_INTS);
  m.first_unit = mp + opa::HDR_INTS + 4 * B;
  m.cta_start = m.first_unit + opa::MAX_GRID;
  m.counters = m.cta_start + opa::MAX_GRID + 4;
  m.units = reinterpret_cast<int4*>(m.counters + ((umax + 3) & ~(int64_t)3));
  TORCH_CHECK((reinterpret_cast<uintptr_t>(mp) & 15) == 0, "meta 16-byte aligned");
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  opa::GParams gp;
  gp.kc = reinterpret_cast<const uint8_t*>(k_cache.data_ptr());
  gp.vc = reinterpret_cast<const uint8_t*>(v_cache.data_ptr());
  gp.pt = page_table.data_ptr<int>();
  gp.cs = cache_seqlens.data_ptr<int>();
  gp.cu = cu_seqlens_q.data_ptr<int>();
  gp.kd = reinterpret_cast<uint8_t*>(kd.data_ptr());
  gp.vd = reinterpret_cast<uint8_t*>(vd.data_ptr());
  gp.m = m;
  gp.B = (int)B;
  gp.W = (int)W;
  gp.umax = (int)umax;
  gp.ga = ga;
  gp.C = C;
  const int64_t chunks = std::min<int64_t>(C, B * ((W + opa::KPAD - 1) / opa::KPAD) * opa::KPAD) / opa::GPOS;
  const unsigned gcount = (unsigned)std::max<int64_t>(1, std::min<int64_t>(chunks, (int64_t)sms * 8)) + 1;
  opa::launch_pdl(opa::gather_kernel, dim3(gcount), 256, 0, stream, gp);
  if (!attn) return;

  opa::AParams p;
  p.kmap = opa_map3(kd.data_ptr(), 64, C, 2, 64, opa::KB, 1);
  p.vmap = opa_map3(vd.data_ptr(), 32, 64, 2 * (C / 32), 32, 64, opa::NKC);
  p.c32 = (int)(C / 32);
  p.q = reinterpret_cast<const uint8_t*>(q.data_ptr());
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
  p.m = m;
  p.part = part.data_ptr<float>();
  p.qd = q_descale.data_ptr<float>();
  p.kd = k_descale.data_ptr<float>();
  p.vd = v_descale.data_ptr<float>();
  p.qds = qds;
  p.qdh = q_descale.numel() == 1 ? 0 : 1;
  p.kdh = k_descale.numel() == 1 ? 0 : 1;
  p.vdh = v_descale.numel() == 1 ? 0 : 1;
  p.kds = kds;
  p.vds = vds;
  p.c_log2 = (float)(softmax_scale * 1.4426950408889634);
  static bool attr = false;
  if (!attr) {
    C10_CUDA_CHECK(
        cudaFuncSetAttribute(opa::attn_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, opa::SMEM_BYTES));
    attr = true;
  }
  opa::launch_pdl(opa::attn_kernel, dim3((unsigned)ga), opa::THREADS, opa::SMEM_BYTES, stream, p);
}

void attn_prefill_full(
    torch::Tensor q,
    torch::Tensor k_cache,
    torch::Tensor v_cache,
    torch::Tensor page_table,
    torch::Tensor cache_seqlens,
    torch::Tensor cu_seqlens_q,
    torch::Tensor q_descale,
    torch::Tensor k_descale,
    torch::Tensor v_descale,
    torch::Tensor out,
    torch::Tensor kd,
    torch::Tensor vd,
    torch::Tensor meta,
    torch::Tensor part,
    double softmax_scale) {
  using namespace opa;
  opa_run(
      q,
      k_cache,
      v_cache,
      page_table,
      cache_seqlens,
      cu_seqlens_q,
      q_descale,
      k_descale,
      v_descale,
      out,
      kd,
      vd,
      meta,
      part,
      softmax_scale,
      true);
}

#undef D32
#undef D32W
#undef APF_S80

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("attention", &attention);
  m.def("max_clusters", static_cast<int64_t (*)(int64_t, int64_t, int64_t)>(&max_clusters));
  m.def("attn_prefill_full", &attn_prefill_full);
  m.def("attn_prefill_meta_ints", &attn_prefill_meta_ints);
  m.def("attn_prefill_part_floats", &attn_prefill_part_floats);
}
