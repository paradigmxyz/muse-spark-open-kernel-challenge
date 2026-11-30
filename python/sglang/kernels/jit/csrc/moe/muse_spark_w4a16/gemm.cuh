#pragma once
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <algorithm>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
namespace sglang::muse_spark_w4a16 {
namespace {
constexpr int K = 4096;
constexpr bool USE_MMA_TAIL = true;
constexpr int KT = 128;
constexpr int NKT = K / KT;
constexpr int WSTAGE = 9216;
constexpr int GROUP = 1152;
constexpr int TSTR = NKT * WSTAGE;
constexpr int CPAIR = 2 * GROUP;
constexpr int WTAIL = (WSTAGE - 4 * 2048) / 16;
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_async16_hint(uint32_t dst, const void* src, uint64_t policy) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "l"(policy));
}
__device__ __forceinline__ uint64_t evict_first_policy() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}
__device__ __forceinline__ void named_sync(int nthreads) {
  asm volatile("bar.sync 1, %0;\n" ::"r"(nthreads) : "memory");
}
__device__ __forceinline__ int named_popc(int nthreads, bool p) {
  int r;
  asm volatile("{\n.reg .pred q;\nsetp.ne.u32 q, %1, 0;\nbar.red.popc.u32 %0, 1, %2, q;\n}\n"
               : "=r"(r)
               : "r"(static_cast<int>(p)), "r"(nthreads)
               : "memory");
  return r;
}
__device__ __forceinline__ void grid_dep_wait() {
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
}
__device__ __forceinline__ void grid_dep_launch() {
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
}
__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}
template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
__device__ __forceinline__ uint32_t rotr(uint32_t x, int s) {
  return __funnelshift_r(x, x, s);
}
__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ void ldmatrix_x4(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x2(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void dequant8(uint32_t q, uint32_t* a) {
  constexpr uint32_t M = 0x81C081C0u;
  a[0] = q & M;
  a[1] = (q << 4) & M;
  a[2] = rotr(q, 6) & M;
  a[3] = ((q << 6) & 0x80C080C0u) | ((q >> 2) & 0x01000100u);
}
template <bool LEA = false>
__device__ __forceinline__ uint32_t scale_word(uint32_t w, int odd) {
  return __byte_perm(w, 0, 0x4040 + odd * 0x202 + 0x100) * (LEA ? 0x10u : 15u + gridDim.y) + 0x70007000u;
}
__host__ __device__ __forceinline__ int lps_k(int p) {
  return ((p >> 1) & 3) << 5 | ((p >> 4) & 7) << 2 | ((p >> 3) & 1) << 1 | (p & 1);
}
__host__ __device__ __forceinline__ int lps_pos(int c) {
  return ((c >> 2) & 7) << 4 | ((c >> 1) & 1) << 3 | ((c >> 5) & 3) << 1 | (c & 1);
}
template <bool LEA = false>
__device__ __forceinline__ uint4 lane_scales(const uint8_t* wsb, int g, int t) {
  const uint32_t r0 = *reinterpret_cast<const uint32_t*>(wsb + 1024 + g * 16 + t * 4);
  const uint32_t r1 = *reinterpret_cast<const uint32_t*>(wsb + GROUP + 1024 + g * 16 + t * 4);
  return make_uint4(scale_word<LEA>(r0, 0), scale_word<LEA>(r0, 1), scale_word<LEA>(r1, 0), scale_word<LEA>(r1, 1));
}
template <bool LEA = false>
__device__ __forceinline__ uint4 block_scales(const uint8_t* blk, int warp, int lane) {
  return lane_scales<LEA>(blk + warp * 2 * GROUP, lane >> 2, lane & 3);
}
__device__ __forceinline__ uint32_t bmul2_lo(uint32_t x, uint32_t s) {
  uint32_t d;
  asm("{\n.reg .b16 l, h;\n.reg .b32 b;\nmov.b32 {l, h}, %2;\nmov.b32 b, {l, l};\nmul.rn.bf16x2 %0, %1, b;\n}\n"
      : "=r"(d)
      : "r"(x), "r"(s));
  return d;
}
__device__ __forceinline__ uint32_t bmul2_hi(uint32_t x, uint32_t s) {
  uint32_t d;
  asm("{\n.reg .b16 l, h;\n.reg .b32 b;\nmov.b32 {l, h}, %2;\nmov.b32 b, {h, h};\nmul.rn.bf16x2 %0, %1, b;\n}\n"
      : "=r"(d)
      : "r"(x), "r"(s));
  return d;
}
constexpr int W13_SHIFT = 200;
template <int KS, int ST, bool GATED, int MINB, int GRID = 0>
__global__ void __launch_bounds__(32 * KS, MINB) bs1_gemm_kernel(
    const uint8_t* __restrict__ wpack,
    const __nv_bfloat16* __restrict__ X,
    const int* __restrict__ ids,
    int lo,
    const float* __restrict__ gscale,
    __nv_bfloat16* __restrict__ out) {
  constexpr int NCT = GATED ? 64 : 32;
  constexpr int UNITS = NCT * 4;
  constexpr int S = NKT / KS;
  constexpr int WBYTES = 2 * GROUP;
  constexpr int SBYTES = KS * (WBYTES + 256);
  constexpr bool FIXED = S % ST == 0;
  constexpr unsigned FULL = 0xffffffffu;
  static_assert(ST - 1 <= S, "the copies run at most one unit ahead");
  if (GATED) grid_dep_wait();
  grid_dep_launch();
  const uint64_t wpol = evict_first_policy();
  const int lane = threadIdx.x & 31, kg = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  extern __shared__ uint4 smem4[];
  uint8_t* smem = reinterpret_cast<uint8_t*>(smem4);
  float* red = reinterpret_cast<float*>(smem + ST * SBYTES);
  const int G = GRID > 0 ? GRID : gridDim.x;
  const int first = GATED ? (static_cast<int>(blockIdx.x) + G - W13_SHIFT) % G : static_cast<int>(blockIdx.x);
  const int idv = ids[lane & 7] - lo;
  const unsigned local = __ballot_sync(FULL, lane < 8 && idv >= 0 && idv < 32);
  uint32_t slots = 0;
  for (int l = 0, j = 0; l < 8; ++l)
    if ((local >> l) & 1) slots |= l << (4 * j++);
  const int nunits = __popc(local) * UNITS;
  const int nu = first < nunits ? (nunits - 1 - first) / G + 1 : 0;
  struct Src {
    const uint8_t* w;
    const __nv_bfloat16* x;
    int e;
  };
  auto unit_src = [&](int b) {
    const int u = b % UNITS, slot = (slots >> (4 * (b / UNITS))) & 15;
    const int e = __shfl_sync(FULL, idv, slot);
    const __nv_bfloat16* x0 = X + (GATED ? 0 : slot * K) + kg * KT + lane * 8;
    return Src{
        wpack + (static_cast<size_t>(e * NCT + (u >> 2)) * NKT + kg) * WSTAGE + (u & 3) * WBYTES + lane * 16, x0, e};
  };
  const uint32_t wdst = smem_u32(smem) + kg * WBYTES + lane * 16;
  const uint32_t xdst = smem_u32(smem) + KS * WBYTES + kg * 256 + lane * 16;
  auto copy_w = [&](const Src& src, int it, int slot) {
    const uint8_t* s0 = src.w + it * KS * WSTAGE;
    const uint32_t d = wdst + slot * SBYTES;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      cp_async16_hint(d + j * 512, s0 + j * 512, wpol);
    if (lane < 16) cp_async16_hint(d + 4 * 512, s0 + 4 * 512, wpol);
  };
  const int xk0 = lps_k(2 * lane) - lane * 8, xk1 = lps_k(2 * lane + 64) - lane * 8;
  auto copy_x = [&](const __nv_bfloat16* x, int it, int slot) {
    if constexpr (GATED) {
      const uint32_t d = xdst - lane * 12 + slot * SBYTES;
      cp_async4(d, x + it * KS * KT + xk0);
      cp_async4(d + 128, x + it * KS * KT + xk1);
    } else if (lane < 16) {
      cp_async16(xdst + slot * SBYTES, x + it * KS * KT, 16);
    }
  };
  Src cur{}, nxt{};
  if (nu > 0) cur = unit_src(first);
  if (nu > 1) nxt = unit_src(first + G);
  if (!GATED && nu > 0) {
#pragma unroll
    for (int s = 0; s < ST - 1; ++s)
      copy_w(cur, s, s);
  }
  if (!GATED) grid_dep_wait();
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) {
    if (nu > 0) {
      if (GATED) copy_w(cur, s, s);
      copy_x(cur.x, s, s);
    }
    cp_async_commit();
  }
  int ls = ST - 1, cs = 0;
  float acc[2][4] = {};
  for (int k = 0; k < nu; ++k) {
    const bool more = k + 1 < nu;
    const float gs = gscale[cur.e];
#pragma unroll 1
    for (int it = 0; it < S; ++it) {
      cp_async_wait<ST - 2>();
      __syncwarp();
      const int li = it + ST - 1;
      const int lsl = FIXED ? li % ST : ls;
      if (li < S) {
        copy_w(cur, li, lsl);
        copy_x(cur.x, li, lsl);
      } else if (more) {
        copy_w(nxt, li - S, lsl);
        copy_x(nxt.x, li - S, lsl);
      }
      cp_async_commit();
      const int csl = FIXED ? it % ST : cs;
      if (!FIXED) {
        ls = ls == ST - 1 ? 0 : ls + 1;
        cs = cs == ST - 1 ? 0 : cs + 1;
      }
      const uint8_t* wsb = smem + csl * SBYTES + kg * WBYTES;
      const uint32_t xsb = smem_u32(smem) + csl * SBYTES + KS * WBYTES + kg * 256;
      const uint4 cv = lane_scales(wsb, g, t);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint4 cw[2];
#pragma unroll
        for (int mf = 0; mf < 2; ++mf)
          cw[mf] = *reinterpret_cast<const uint4*>(wsb + mf * GROUP + h * 512 + lane * 16);
#pragma unroll
        for (int kk = 0; kk < 4; kk += 2) {
          uint32_t bx[4];
          ldmatrix_x4(bx, xsb + (((h * 4 + kk) * 2 + (lane >> 3)) << 4));
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const int ks = h * 4 + kk + j;
#pragma unroll
            for (int mf = 0; mf < 2; ++mf) {
              uint32_t a[4];
              dequant8((&cw[mf].x)[kk + j], a);
              const uint32_t sr = (&cv.x)[mf * 2 + (ks >> 2)];
              a[0] = bmul2_lo(a[0], sr);
              a[2] = bmul2_lo(a[2], sr);
              a[1] = bmul2_hi(a[1], sr);
              a[3] = bmul2_hi(a[3], sr);
              mma16816(acc[mf], a, bx[2 * j], bx[2 * j + 1]);
            }
          }
        }
      }
    }
    if (t == 0)
      *reinterpret_cast<float4*>(red + kg * 32 + g * 4) = make_float4(acc[0][0], acc[0][2], acc[1][0], acc[1][2]);
#pragma unroll
    for (int mf = 0; mf < 2; ++mf)
#pragma unroll
      for (int i = 0; i < 4; ++i)
        acc[mf][i] = 0.f;
    __syncthreads();
    if (kg == 0) {
      const int b = first + k * G, u = b % UNITS, slot = (slots >> (4 * (b / UNITS))) & 15;
      __nv_bfloat16* o = out + slot * K;
      if (GATED) {
        if (lane < 16) {
          const int gi = (lane & 7) * 4 + (lane >> 3);
          float gt = 0.f, up = 0.f;
#pragma unroll
          for (int q = 0; q < KS; ++q) {
            gt += red[q * 32 + gi];
            up += red[q * 32 + gi + 2];
          }
          gt *= gs;
          up *= gs;
          o[(u >> 2) * 64 + (u & 3) * 16 + 2 * (lane & 7) + (lane >> 3)] =
              __float2bfloat16(gt / (1.f + __expf(-gt)) * up);
        }
      } else {
        const int vi = (lane & 7) * 4 + (lane >> 4) * 2 + ((lane >> 3) & 1);
        float v = 0.f;
#pragma unroll
        for (int q = 0; q < KS; ++q)
          v += red[q * 32 + vi];
        o[(u >> 2) * 128 + (u & 3) * 32 + 4 * (lane & 7) + 2 * ((lane >> 3) & 1) + (lane >> 4)] =
            __float2bfloat16(v * gs);
      }
    }
    cur = nxt;
    if (k + 2 < nu) nxt = unit_src(first + (k + 2) * G);
    __syncthreads();
  }
}
__device__ __forceinline__ void fence_proxy_async() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
__device__ __forceinline__ void wgmma_fence() {
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void wgmma_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}
__device__ __forceinline__ void fence_operand(float& r) {
  asm volatile("" : "+f"(r)::"memory");
}
__device__ __forceinline__ uint4 lds128_volatile(const void* p) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "r"(smem_u32(p)));
  return v;
}
__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {
  return static_cast<uint64_t>((addr & 0x3FFFF) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
template <int NF>
__device__ __forceinline__ void wgmma_rs(float* d, const uint32_t* a, uint64_t desc);
template <>
__device__ __forceinline__ void wgmma_rs<1>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3}, "
      "{%4,%5,%6,%7}, %8, 1, 1, 1, 0;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <>
__device__ __forceinline__ void wgmma_rs<2>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, "
      "{%8,%9,%10,%11}, %12, 1, 1, 1, 0;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <>
__device__ __forceinline__ void wgmma_rs<3>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, "
      "{%12,%13,%14,%15}, %16, 1, 1, 1, 0;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]),
        "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <>
__device__ __forceinline__ void wgmma_rs<4>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
      "{%16,%17,%18,%19}, %20, 1, 1, 1, 0;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]),
        "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]),
        "+f"(d[14]), "+f"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <>
__device__ __forceinline__ void wgmma_rs<5>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, "
      "{%20,%21,%22,%23}, %24, 1, 1, 1, 0;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]),
        "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]),
        "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <>
__device__ __forceinline__ void wgmma_rs<6>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, "
      "{%24,%25,%26,%27}, %28, 1, 1, 1, 0;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]),
        "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]),
        "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]),
        "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <>
__device__ __forceinline__ void wgmma_rs<7>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27}, "
      "{%28,%29,%30,%31}, %32, 1, 1, 1, 0;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]),
        "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]),
        "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]),
        "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <>
__device__ __forceinline__ void wgmma_rs<8>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%"
      "30,%31}, "
      "{%32,%33,%34,%35}, %36, 1, 1, 1, 0;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]),
        "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]),
        "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]),
        "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
        "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <>
__device__ __forceinline__ void wgmma_rs<9>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%"
      "30,%31,%32,%33,%34,%35}, "
      "{%36,%37,%38,%39}, %40, 1, 1, 1, 0;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]),
        "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]),
        "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]),
        "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
        "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]),
        "+f"(d[35])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <>
__device__ __forceinline__ void wgmma_rs<10>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%"
      "30,%31,%32,%33,%34,%35,%36,%37,%38,%39}, "
      "{%40,%41,%42,%43}, %44, 1, 1, 1, 0;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]),
        "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]),
        "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]),
        "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
        "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]),
        "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <>
__device__ __forceinline__ void wgmma_rs<11>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n88k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%"
      "30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43}, "
      "{%44,%45,%46,%47}, %48, 1, 1, 1, 0;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]),
        "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]),
        "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]),
        "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
        "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]),
        "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]),
        "+f"(d[42]), "+f"(d[43])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <>
__device__ __forceinline__ void wgmma_rs<12>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%"
      "30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, "
      "{%48,%49,%50,%51}, %52, 1, 1, 1, 0;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]),
        "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]),
        "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]),
        "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
        "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]),
        "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]),
        "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <>
__device__ __forceinline__ void wgmma_rs<13>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n104k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,"
          "%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,"
          "%45,%46,%47,%48,%49,%50,%51}, "
      "{%52,%53,%54,%55}, %56, 1, 1, 1, 0;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
        "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
        "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]),
        "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
        "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
        "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]),
        "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
        "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <>
__device__ __forceinline__ void wgmma_rs<14>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,"
          "%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,"
          "%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55}, "
      "{%56,%57,%58,%59}, %60, 1, 1, 1, 0;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
        "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
        "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]),
        "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
        "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
        "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]),
        "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
        "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]),
        "+f"(d[54]), "+f"(d[55])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <>
__device__ __forceinline__ void wgmma_rs<15>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n120k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,"
          "%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,"
          "%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59}, "
      "{%60,%61,%62,%63}, %64, 1, 1, 1, 0;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
        "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
        "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]),
        "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
        "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
        "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]),
        "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
        "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]),
        "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <>
__device__ __forceinline__ void wgmma_rs<16>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,"
          "%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,"
          "%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
      "{%64,%65,%66,%67}, %68, 1, 1, 1, 0;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
        "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
        "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]),
        "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
        "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
        "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]),
        "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
        "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]),
        "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
        "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int NT>
struct WgLayout {
  static constexpr int XBYTES = NT * 256;
  static constexpr int STAGE = WSTAGE + XBYTES;
  static_assert(STAGE % 1024 == 0 && (NT * 128) % 1024 == 0, "swizzle atoms need 1024 B alignment");
};
constexpr int SPLIT_CTAS = 4096;
constexpr int WSP_GEMM = SPLIT_CTAS * 2 * 2 * 128;
__host__ __device__ __forceinline__ int pick_split(int total, int slots, int smax, bool tail = true) {
  int s = 1;
  while (
      s < smax && total * s * 2 <= SPLIT_CTAS &&
      (total * s * 4 < slots * 3 || (tail && (smax <= 4 || s < 4) && total * s > slots && total * s * 2 < 3 * slots)))
    s *= 2;
  return s;
}
template <int NT>
__host__ __device__ __forceinline__ int staged_split2(int nchunks, int slots, int smax) {
  const int s = pick_split(32 * nchunks, slots, smax);
  if (NT == 16 && s == 1 && smax >= 4 && 32 * nchunks * 6 < 5 * slots) return 4;
  return NT == 8 && s == 2 && smax >= 4 && 32 * nchunks * 4 < 2 * slots ? 4 : s;
}
struct WgItem {
  int e, c, nt, base, slice, item, unit, need;
  bool gated;
};
constexpr int RDY_INTS = 32 * 4;
constexpr int MAXF = 4;
constexpr int RDY_F_INTS = MAXF * 4;
constexpr int FUNITS_INTS = 4 + MAXF * 4;
__device__ __forceinline__ void fence_acq_rel() {
  asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
}
__device__ __forceinline__ void red_relaxed_add(int* p, int v) {
  asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ int ld_relaxed(const int* p) {
  int v;
  asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
template <int NFU, int S, int NT, int ST, int MODE, bool MMA_SYNC = false, bool KPAIR = false>
__device__ __forceinline__ void wgsplit_body(
    const WgItem& w,
    const uint8_t* __restrict__ wpack,
    int nctiles,
    const __nv_bfloat16* __restrict__ X,
    const int* __restrict__ pairs,
    const float* __restrict__ gscale,
    __nv_bfloat16* __restrict__ out,
    int* __restrict__ ctr,
    float4* __restrict__ wsp,
    int* __restrict__ rdy) {
  constexpr bool STAGED = MODE == 2;
  const bool gated = MMA_SYNC ? false : STAGED ? w.gated : MODE == 1;
  constexpr int KP = KPAIR ? 2 : 1;
  constexpr int XNT = KPAIR ? NFU * 8 : NT;
  constexpr int STAGE = KP * (WSTAGE + XNT * 256);
  constexpr int PARTQ = 2 * (NT / 8) * 128;
  static_assert(ST >= 2, "the prologue fills ST - 1 stages");
  static_assert(!MMA_SYNC || (STAGED && NFU == 1), "the mma.sync loop runs one n8 fragment of a staged W2 unit");
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int slice = w.slice;
  extern __shared__ __align__(1024) uint8_t smem[];
  int* prs = reinterpret_cast<int*>(smem + ST * STAGE);
  if (tid < NFU * 8) prs[tid] = tid < w.nt ? pairs[w.base + tid] : -1;
  const int xr = tid >> 4, xch = tid & 15;
  int xoff[NFU];
#pragma unroll
  for (int j = 0; j < NFU; ++j) {
    const int i = xr + 8 * j;
    xoff[j] = i < w.nt ? (pairs[w.base + i] >> (gated ? 3 : 0)) * K + xch * 8 : -1;
  }
  constexpr int n = NKT / (S * KP);
  const int it0 = slice * n * KP;
  const uint8_t* wtile = wpack + static_cast<size_t>(w.e * nctiles + w.c) * TSTR;
  const uint8_t* wsrc = wtile + it0 * WSTAGE + tid * 16;
  const uint32_t sbase = smem_u32(smem);
  const uint32_t xdst = sbase + KP * WSTAGE + (xch >> 3) * XNT * 128 + xr * 128 + (((xch & 7) ^ xr) << 4);
  const uint32_t wdst = __shfl_sync(~0u, sbase + tid * 16, lane);
  const uint64_t wpol = evict_first_policy();
  const __nv_bfloat16* xsrc = X + it0 * KT;
  auto load_w = [&](int buf) {
#pragma unroll
    for (int kh = 0; kh < KP; ++kh) {
      const uint32_t dst = wdst + buf * STAGE + kh * WSTAGE;
#pragma unroll
      for (int j = 0; j < 4; ++j)
        cp_async16_hint(dst + j * 2048, wsrc + j * 2048, wpol);
      if (tid < WTAIL) cp_async16_hint(dst + 4 * 2048, wsrc + 4 * 2048, wpol);
      wsrc += WSTAGE;
    }
  };
  auto load_x = [&](int buf) {
#pragma unroll
    for (int kh = 0; kh < KP; ++kh) {
#pragma unroll
      for (int j = 0; j < NFU; ++j)
        if (xoff[j] >= 0) cp_async16(xdst + buf * STAGE + kh * XNT * 256 + j * 1024, xsrc + xoff[j], 16);
      xsrc += KT;
    }
  };
  if (!gated) {
#pragma unroll
    for (int s = 0; s < ST - 1; ++s)
      load_w(s);
    if constexpr (STAGED) {
      constexpr int NQ = S >= 4 ? 1 : 4 / S;
      if (warp == 0) {
        const int* r = rdy + w.e * 4 + slice * 4 / S + (lane < NQ ? lane : 0);
        if (!__all_sync(~0u, lane >= NQ || ld_acquire(r) >= w.need)) {
          while (!__all_sync(~0u, lane >= NQ || ld_relaxed(r) >= w.need))
            __nanosleep(128);
          if (lane < NQ) (void)ld_acquire(r);
        }
      }
      named_sync(128);
    } else {
      grid_dep_wait();
    }
  }
  if constexpr (NT >= 48) {
#pragma unroll
    for (int j = 0; j < NFU; ++j)
      if (xoff[j] < 0)
        for (int b = 0; b < ST; ++b)
#pragma unroll
          for (int kh = 0; kh < KP; ++kh)
            *reinterpret_cast<uint4*>(smem + (xdst - sbase) + b * STAGE + kh * XNT * 256 + j * 1024) =
                make_uint4(0, 0, 0, 0);
  }
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) {
    if (gated) load_w(s);
    load_x(s);
    cp_async_commit();
  }
  float acc[2][NFU * 4];
#pragma unroll
  for (int mf = 0; mf < 2; ++mf)
#pragma unroll
    for (int i = 0; i < NFU * 4; ++i)
      acc[mf][i] = 0.f;
  constexpr bool DRAIN_AT_BAR = NT >= 48;
  int buf = 0, lbuf = ST - 1;
  for (int it = 0; it < n; ++it) {
    cp_async_wait<ST - 2>();
    if constexpr (!MMA_SYNC) fence_proxy_async();
    if constexpr (DRAIN_AT_BAR) wgmma_wait<0>();
    __syncthreads();
    if (it + ST - 1 < n) {
      load_w(lbuf);
      load_x(lbuf);
    }
    cp_async_commit();
    lbuf = lbuf == ST - 1 ? 0 : lbuf + 1;
#pragma unroll
    for (int kh = 0; kh < KP; ++kh) {
      const uint8_t* wsb = smem + buf * STAGE + kh * WSTAGE + warp * CPAIR;
      const uint64_t xdesc = desc_sw128(sbase + buf * STAGE + KP * WSTAGE + kh * XNT * 256);
      const uint4 cv = block_scales<(NT > 48)>(smem + buf * STAGE + kh * WSTAGE, warp, lane);
      constexpr bool CODES_AHEAD = NT == 48;
      uint4 cw16_second;
      if constexpr (NT == 16) cw16_second = lds128_volatile(wsb + 512 + lane * 16);
      uint4 cw48[2][2];
      if constexpr (CODES_AHEAD) {
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int mf = 0; mf < 2; ++mf)
            cw48[h][mf] = lds128_volatile(wsb + mf * GROUP + h * 512 + lane * 16);
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint4 cw[2];
#pragma unroll
        for (int mf = 0; mf < 2; ++mf) {
          if constexpr (CODES_AHEAD)
            cw[mf] = cw48[h][mf];
          else if (NT == 16 && h == 1 && mf == 0)
            cw[mf] = cw16_second;
          else
            cw[mf] = *reinterpret_cast<const uint4*>(wsb + mf * GROUP + h * 512 + lane * 16);
        }
#pragma unroll
        for (int kk = 0; kk < 4; kk += 2) {
          uint32_t a[2][2][4];
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const int ks = h * 4 + kk + j;
#pragma unroll
            for (int mf = 0; mf < 2; ++mf) {
              uint32_t* f = a[j][mf];
              dequant8((&cw[mf].x)[kk + j], f);
              const uint32_t sr = (&cv.x)[mf * 2 + (ks >> 2)];
              f[0] = bmul2_lo(f[0], sr);
              f[2] = bmul2_lo(f[2], sr);
              f[1] = bmul2_hi(f[1], sr);
              f[3] = bmul2_hi(f[3], sr);
            }
          }
          if constexpr (MMA_SYNC) {
            const uint32_t xb = sbase + buf * STAGE + WSTAGE;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              const int ks = h * 4 + kk + j;
              const int mat = lane >> 3, r = lane & 7, kc = ks * 2 + (mat & 1);
              const uint32_t ad = xb + (kc >> 3) * NT * 128 + (r + 8 * (mat >> 1)) * 128 + (((kc & 7) ^ r) << 4);
              uint32_t b[2];
              ldmatrix_x2(b, ad);
#pragma unroll
              for (int mf = 0; mf < 2; ++mf)
                mma16816(acc[mf], a[j][mf], b[0], b[1]);
            }
          } else {
            wgmma_fence();
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              const int ks = h * 4 + kk + j;
              const uint64_t desc = xdesc + (((ks >> 2) * XNT * 128 + (ks & 3) * 32) >> 4);
#pragma unroll
              for (int mf = 0; mf < 2; ++mf)
                wgmma_rs<NFU>(acc[mf], a[j][mf], desc);
            }
            wgmma_commit();
            wgmma_wait<1>();
          }
        }
      }
    }
    if constexpr (!MMA_SYNC && !DRAIN_AT_BAR) wgmma_wait<0>();
    buf = buf == ST - 1 ? 0 : buf + 1;
  }
  if constexpr (DRAIN_AT_BAR) wgmma_wait<0>();
#pragma unroll
  for (int mf = 0; mf < 2; ++mf)
#pragma unroll
    for (int i = 0; i < NFU * 4; ++i)
      fence_operand(acc[mf][i]);
  if constexpr (S > 1) {
    if (slice != S - 1) {
      float4* part = wsp + static_cast<size_t>(w.unit) * PARTQ;
#pragma unroll
      for (int q = 0; q < 2 * NFU; ++q) {
        const float* a = &acc[q / NFU][(q % NFU) * 4];
        if ((q % NFU) * 8 + 2 * t < w.nt) __stcg(&part[q * 128 + tid], make_float4(a[0], a[1], a[2], a[3]));
      }
      named_sync(128);
      if (tid == 0) {
        fence_acq_rel();
        red_relaxed_add(&ctr[w.item], 1);
      }
      return;
    }
    if (tid == 0) {
      const int* r = ctr + w.item;
      if (ld_acquire(r) < S - 1) {
        while (ld_relaxed(r) < S - 1)
          __nanosleep(64);
        (void)ld_acquire(r);
      }
      ctr[w.item] = 0;
    }
    named_sync(128);
    const float4* p0 = wsp + static_cast<size_t>(w.item * S) * PARTQ;
#pragma unroll
    for (int q = 0; q < 2 * NFU; ++q) {
      if ((q % NFU) * 8 + 2 * t >= w.nt) continue;
      float* a = &acc[q / NFU][(q % NFU) * 4];
      const float4 own = make_float4(a[0], a[1], a[2], a[3]);
      float4 sum = __ldcg(&p0[q * 128 + tid]);
#pragma unroll
      for (int j = 1; j < S; ++j) {
        const float4 v = j == S - 1 ? own : __ldcg(&p0[static_cast<size_t>(j) * PARTQ + q * 128 + tid]);
        sum.x += v.x;
        sum.y += v.y;
        sum.z += v.z;
        sum.w += v.w;
      }
      a[0] = sum.x;
      a[1] = sum.y;
      a[2] = sum.z;
      a[3] = sum.w;
    }
  }
  const float gs = gscale[w.e];
  auto token_values = [&](int nf, int tp, float* v) {
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const int i = tp + 2 * rh;
      if (gated) {
        const float gate = acc[0][nf * 4 + i] * gs, up = acc[1][nf * 4 + i] * gs;
        v[rh] = gate / (1.f + __expf(-gate)) * up;
      } else {
        v[2 * rh] = acc[0][nf * 4 + i] * gs;
        v[2 * rh + 1] = acc[1][nf * 4 + i] * gs;
      }
    }
  };
  if constexpr (NT >= 48) {
#pragma unroll
    for (int nf = 0; nf < NFU; ++nf) {
      const int2 pp = *reinterpret_cast<const int2*>(prs + nf * 8 + 2 * t);
      uint32_t u[2][2];
#pragma unroll
      for (int tp = 0; tp < 2; ++tp) {
        float v[4];
        token_values(nf, tp, v);
        const __nv_bfloat162 lo = __floats2bfloat162_rn(v[0], v[1]), hi = __floats2bfloat162_rn(v[2], v[3]);
        u[tp][0] = *reinterpret_cast<const uint32_t*>(&lo);
        u[tp][1] = *reinterpret_cast<const uint32_t*>(&hi);
      }
      if (gated) {
#pragma unroll
        for (int tp = 0; tp < 2; ++tp) {
          const int p = tp ? pp.y : pp.x;
          if (p >= 0)
            *reinterpret_cast<uint32_t*>(out + static_cast<size_t>(p) * K + w.c * 64 + warp * 16 + 2 * g) = u[tp][0];
        }
      } else {
#pragma unroll
        for (int tp = 0; tp < 2; ++tp) {
          const int p = tp ? pp.y : pp.x;
          if (p >= 0)
            *reinterpret_cast<uint2*>(out + static_cast<size_t>(p) * K + w.c * 128 + warp * 32 + 4 * g) =
                make_uint2(u[tp][0], u[tp][1]);
        }
      }
    }
  } else {
#pragma unroll
    for (int nf = 0; nf < NFU; ++nf) {
#pragma unroll
      for (int tp = 0; tp < 2; ++tp) {
        const int p = prs[nf * 8 + 2 * t + tp];
        if (p < 0) continue;
        float v[4];
        token_values(nf, tp, v);
        if (gated) {
          *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(p) * K + w.c * 64 + warp * 16 + 2 * g) =
              __floats2bfloat162_rn(v[0], v[1]);
        } else {
          const __nv_bfloat162 lo = __floats2bfloat162_rn(v[0], v[1]), hi = __floats2bfloat162_rn(v[2], v[3]);
          *reinterpret_cast<uint2*>(out + static_cast<size_t>(p) * K + w.c * 128 + warp * 32 + 4 * g) =
              make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
        }
      }
    }
  }
  if (STAGED && gated) {
    named_sync(128);
    if (tid == 0) {
      fence_acq_rel();
      red_relaxed_add(rdy + w.e * 4 + (w.c >> 4), 1);
    }
  }
}
template <int ST>
__device__ __forceinline__ void wgsplit_column_pair(
    const WgItem& w,
    const uint8_t* __restrict__ wpack,
    int nctiles,
    const __nv_bfloat16* __restrict__ X,
    const int* __restrict__ pairs,
    const float* __restrict__ gscale,
    __nv_bfloat16* __restrict__ out,
    int* __restrict__ ctr,
    float4* __restrict__ wsp,
    int* __restrict__ rdy) {
  constexpr int NFU = 1, S = 1, NT = 48, MODE = 2;
  constexpr bool MMA_SYNC = false, KPAIR = false;
  constexpr bool STAGED = true;
  const bool gated = true;
  constexpr int KP = KPAIR ? 2 : 1;
  constexpr int XNT = 8;
  constexpr int STAGE = 2 * WSTAGE + XNT * 256;
  constexpr int PARTQ = 2 * (NT / 8) * 128;
  static_assert(ST >= 2, "the prologue fills ST - 1 stages");
  static_assert(!MMA_SYNC || (STAGED && NFU == 1), "the mma.sync loop runs one n8 fragment of a staged W2 unit");
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int slice = w.slice;
  extern __shared__ __align__(1024) uint8_t smem[];
  int* prs = reinterpret_cast<int*>(smem + ST * STAGE);
  if (tid < NFU * 8) prs[tid] = tid < w.nt ? pairs[w.base + tid] : -1;
  const int xr = tid >> 4, xch = tid & 15;
  int xoff[NFU];
#pragma unroll
  for (int j = 0; j < NFU; ++j) {
    const int i = xr + 8 * j;
    xoff[j] = i < w.nt ? (pairs[w.base + i] >> (gated ? 3 : 0)) * K + xch * 8 : -1;
  }
  constexpr int n = NKT / (S * KP);
  const int it0 = slice * n * KP;
  const uint8_t* wsrc[2];
#pragma unroll
  for (int col = 0; col < 2; ++col)
    wsrc[col] = wpack + static_cast<size_t>(w.e * nctiles + w.c + col) * TSTR + it0 * WSTAGE + tid * 16;
  const uint32_t sbase = smem_u32(smem);
  const uint32_t xdst = sbase + 2 * WSTAGE + (xch >> 3) * XNT * 128 + xr * 128 + (((xch & 7) ^ xr) << 4);
  const uint32_t wdst = __shfl_sync(~0u, sbase + tid * 16, lane);
  const uint64_t wpol = evict_first_policy();
  const __nv_bfloat16* xsrc = X + it0 * KT;
  auto load_w = [&](int buf) {
#pragma unroll
    for (int col = 0; col < 2; ++col) {
      const uint32_t dst = wdst + buf * STAGE + col * WSTAGE;
#pragma unroll
      for (int j = 0; j < 4; ++j)
        cp_async16_hint(dst + j * 2048, wsrc[col] + j * 2048, wpol);
      if (tid < WTAIL) cp_async16_hint(dst + 4 * 2048, wsrc[col] + 4 * 2048, wpol);
      wsrc[col] += WSTAGE;
    }
  };
  auto load_x = [&](int buf) {
#pragma unroll
    for (int kh = 0; kh < KP; ++kh) {
#pragma unroll
      for (int j = 0; j < NFU; ++j)
        if (xoff[j] >= 0) cp_async16(xdst + buf * STAGE + kh * XNT * 256 + j * 1024, xsrc + xoff[j], 16);
      xsrc += KT;
    }
  };
  if (!gated) {
#pragma unroll
    for (int s = 0; s < ST - 1; ++s)
      load_w(s);
    if constexpr (STAGED) {
      constexpr int NQ = S >= 4 ? 1 : 4 / S;
      if (warp == 0) {
        const int* r = rdy + w.e * 4 + slice * 4 / S + (lane < NQ ? lane : 0);
        if (!__all_sync(~0u, lane >= NQ || ld_acquire(r) >= w.need)) {
          while (!__all_sync(~0u, lane >= NQ || ld_relaxed(r) >= w.need))
            __nanosleep(128);
          if (lane < NQ) (void)ld_acquire(r);
        }
      }
      named_sync(128);
    } else {
      grid_dep_wait();
    }
  }
  if constexpr (NT >= 48) {
#pragma unroll
    for (int j = 0; j < NFU; ++j)
      if (xoff[j] < 0)
        for (int b = 0; b < ST; ++b)
#pragma unroll
          for (int kh = 0; kh < KP; ++kh)
            *reinterpret_cast<uint4*>(smem + (xdst - sbase) + b * STAGE + kh * XNT * 256 + j * 1024) =
                make_uint4(0, 0, 0, 0);
  }
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) {
    if (gated) load_w(s);
    load_x(s);
    cp_async_commit();
  }
  float accs[2][2][NFU * 4];
#pragma unroll
  for (int col = 0; col < 2; ++col)
#pragma unroll
    for (int mf = 0; mf < 2; ++mf)
#pragma unroll
      for (int i = 0; i < NFU * 4; ++i)
        accs[col][mf][i] = 0.f;
  constexpr bool DRAIN_AT_BAR = NT >= 48;
  int buf = 0, lbuf = ST - 1;
  for (int it = 0; it < n; ++it) {
    cp_async_wait<ST - 2>();
    if constexpr (!MMA_SYNC) fence_proxy_async();
    if constexpr (DRAIN_AT_BAR) wgmma_wait<0>();
    __syncthreads();
    if (it + ST - 1 < n) {
      load_w(lbuf);
      load_x(lbuf);
    }
    cp_async_commit();
    lbuf = lbuf == ST - 1 ? 0 : lbuf + 1;
    const uint64_t xdesc = desc_sw128(sbase + buf * STAGE + 2 * WSTAGE);
    uint4 scales[2], codes[2][2][2];
#pragma unroll
    for (int col = 0; col < 2; ++col) {
      const uint8_t* wsb = smem + buf * STAGE + col * WSTAGE + warp * CPAIR;
      scales[col] = block_scales<false>(smem + buf * STAGE + col * WSTAGE, warp, lane);
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int mf = 0; mf < 2; ++mf)
          codes[col][h][mf] = lds128_volatile(wsb + mf * GROUP + h * 512 + lane * 16);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int kk = 0; kk < 4; kk += 2) {
        uint32_t a[2][2][2][4];
#pragma unroll
        for (int col = 0; col < 2; ++col)
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const int ks = h * 4 + kk + j;
#pragma unroll
            for (int mf = 0; mf < 2; ++mf) {
              uint32_t* f = a[col][j][mf];
              dequant8((&codes[col][h][mf].x)[kk + j], f);
              const uint32_t sr = (&scales[col].x)[mf * 2 + (ks >> 2)];
              f[0] = bmul2_lo(f[0], sr);
              f[2] = bmul2_lo(f[2], sr);
              f[1] = bmul2_hi(f[1], sr);
              f[3] = bmul2_hi(f[3], sr);
            }
          }
        wgmma_fence();
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int ks = h * 4 + kk + j;
          const uint64_t desc = xdesc + (((ks >> 2) * XNT * 128 + (ks & 3) * 32) >> 4);
#pragma unroll
          for (int col = 0; col < 2; ++col)
#pragma unroll
            for (int mf = 0; mf < 2; ++mf)
              wgmma_rs<NFU>(accs[col][mf], a[col][j][mf], desc);
        }
        wgmma_commit();
        wgmma_wait<1>();
      }
    }
    if constexpr (!MMA_SYNC && !DRAIN_AT_BAR) wgmma_wait<0>();
    buf = buf == ST - 1 ? 0 : buf + 1;
  }
  if constexpr (DRAIN_AT_BAR) wgmma_wait<0>();
#pragma unroll
  for (int col = 0; col < 2; ++col) {
    auto& acc = accs[col];
#pragma unroll
    for (int mf = 0; mf < 2; ++mf)
#pragma unroll
      for (int i = 0; i < NFU * 4; ++i)
        fence_operand(acc[mf][i]);
    if constexpr (S > 1) {
      if (slice != S - 1) {
        float4* part = wsp + static_cast<size_t>(w.unit) * PARTQ;
#pragma unroll
        for (int q = 0; q < 2 * NFU; ++q) {
          const float* a = &acc[q / NFU][(q % NFU) * 4];
          if ((q % NFU) * 8 + 2 * t < w.nt) __stcg(&part[q * 128 + tid], make_float4(a[0], a[1], a[2], a[3]));
        }
        named_sync(128);
        if (tid == 0) {
          fence_acq_rel();
          red_relaxed_add(&ctr[w.item], 1);
        }
        return;
      }
      if (tid == 0) {
        const int* r = ctr + w.item;
        if (ld_acquire(r) < S - 1) {
          while (ld_relaxed(r) < S - 1)
            __nanosleep(64);
          (void)ld_acquire(r);
        }
        ctr[w.item] = 0;
      }
      named_sync(128);
      const float4* p0 = wsp + static_cast<size_t>(w.item * S) * PARTQ;
#pragma unroll
      for (int q = 0; q < 2 * NFU; ++q) {
        if ((q % NFU) * 8 + 2 * t >= w.nt) continue;
        float* a = &acc[q / NFU][(q % NFU) * 4];
        const float4 own = make_float4(a[0], a[1], a[2], a[3]);
        float4 sum = __ldcg(&p0[q * 128 + tid]);
#pragma unroll
        for (int j = 1; j < S; ++j) {
          const float4 v = j == S - 1 ? own : __ldcg(&p0[static_cast<size_t>(j) * PARTQ + q * 128 + tid]);
          sum.x += v.x;
          sum.y += v.y;
          sum.z += v.z;
          sum.w += v.w;
        }
        a[0] = sum.x;
        a[1] = sum.y;
        a[2] = sum.z;
        a[3] = sum.w;
      }
    }
    const float gs = gscale[w.e];
    auto token_values = [&](int nf, int tp, float* v) {
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        const int i = tp + 2 * rh;
        if (gated) {
          const float gate = acc[0][nf * 4 + i] * gs, up = acc[1][nf * 4 + i] * gs;
          v[rh] = gate / (1.f + __expf(-gate)) * up;
        } else {
          v[2 * rh] = acc[0][nf * 4 + i] * gs;
          v[2 * rh + 1] = acc[1][nf * 4 + i] * gs;
        }
      }
    };
    if constexpr (NT >= 48) {
#pragma unroll
      for (int nf = 0; nf < NFU; ++nf) {
        const int2 pp = *reinterpret_cast<const int2*>(prs + nf * 8 + 2 * t);
        uint32_t u[2][2];
#pragma unroll
        for (int tp = 0; tp < 2; ++tp) {
          float v[4];
          token_values(nf, tp, v);
          const __nv_bfloat162 lo = __floats2bfloat162_rn(v[0], v[1]), hi = __floats2bfloat162_rn(v[2], v[3]);
          u[tp][0] = *reinterpret_cast<const uint32_t*>(&lo);
          u[tp][1] = *reinterpret_cast<const uint32_t*>(&hi);
        }
        if (gated) {
#pragma unroll
          for (int tp = 0; tp < 2; ++tp) {
            const int p = tp ? pp.y : pp.x;
            if (p >= 0)
              *reinterpret_cast<uint32_t*>(out + static_cast<size_t>(p) * K + (w.c + col) * 64 + warp * 16 + 2 * g) =
                  u[tp][0];
          }
        } else {
#pragma unroll
          for (int tp = 0; tp < 2; ++tp) {
            const int p = tp ? pp.y : pp.x;
            if (p >= 0)
              *reinterpret_cast<uint2*>(out + static_cast<size_t>(p) * K + (w.c + col) * 128 + warp * 32 + 4 * g) =
                  make_uint2(u[tp][0], u[tp][1]);
          }
        }
      }
    } else {
#pragma unroll
      for (int nf = 0; nf < NFU; ++nf) {
#pragma unroll
        for (int tp = 0; tp < 2; ++tp) {
          const int p = prs[nf * 8 + 2 * t + tp];
          if (p < 0) continue;
          float v[4];
          token_values(nf, tp, v);
          if (gated) {
            *reinterpret_cast<__nv_bfloat162*>(
                out + static_cast<size_t>(p) * K + (w.c + col) * 64 + warp * 16 + 2 * g) =
                __floats2bfloat162_rn(v[0], v[1]);
          } else {
            const __nv_bfloat162 lo = __floats2bfloat162_rn(v[0], v[1]), hi = __floats2bfloat162_rn(v[2], v[3]);
            *reinterpret_cast<uint2*>(out + static_cast<size_t>(p) * K + (w.c + col) * 128 + warp * 32 + 4 * g) =
                make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
          }
        }
      }
    }
  }
  if (STAGED && gated) {
    named_sync(128);
    if (tid == 0) {
      fence_acq_rel();
      red_relaxed_add(rdy + w.e * 4 + (w.c >> 4), 2);
    }
  }
}
template <int S, int NT, int ST>
__device__ __noinline__ void wgsplit_body_mma_sync(
    const WgItem w,
    const uint8_t* __restrict__ wpack,
    int nctiles,
    const __nv_bfloat16* __restrict__ X,
    const int* __restrict__ pairs,
    const float* __restrict__ gscale,
    __nv_bfloat16* __restrict__ out,
    int* __restrict__ ctr,
    float4* __restrict__ wsp,
    int* __restrict__ rdy) {
  wgsplit_body<1, S, NT, ST, 2, true>(w, wpack, nctiles, X, pairs, gscale, out, ctr, wsp, rdy);
}
template <int NFU, int S, int NT, int ST, int MODE>
__device__ __forceinline__ void wgsplit_dispatch(
    int nfu,
    const WgItem& w,
    const uint8_t* wpack,
    int nctiles,
    const __nv_bfloat16* X,
    const int* pairs,
    const float* gscale,
    __nv_bfloat16* out,
    int* ctr,
    float4* wsp,
    int* rdy) {
  if constexpr (NFU < NT / 8) {
    if (nfu > NFU)
      return wgsplit_dispatch<NFU + 1, S, NT, ST, MODE>(nfu, w, wpack, nctiles, X, pairs, gscale, out, ctr, wsp, rdy);
  }
  if constexpr (USE_MMA_TAIL && MODE == 2 && NFU == 1 && NT <= 16 && S <= 4) {
    if (!w.gated) return wgsplit_body_mma_sync<S, NT, ST>(w, wpack, nctiles, X, pairs, gscale, out, ctr, wsp, rdy);
  }
  if constexpr (MODE == 2 && NT == 48 && NFU == 1 && S == 1) {
    if (w.gated) {
      if (w.c & 1) return;
      return wgsplit_column_pair<3>(w, wpack, nctiles, X, pairs, gscale, out, ctr, wsp, rdy);
    }
  }
  if constexpr (MODE == 2 && NT == 48 && NFU <= 3 && S == 1) {
    return wgsplit_body<NFU, S, NT, (NFU == 1 ? 3 : 2), MODE, false, true>(
        w, wpack, nctiles, X, pairs, gscale, out, ctr, wsp, rdy);
  }
  wgsplit_body<NFU, S, NT, ST, MODE>(w, wpack, nctiles, X, pairs, gscale, out, ctr, wsp, rdy);
}
template <
    int NT,
    int ST,
    int GS,
    int NTH = 0,
    int STH = 2,
    int TAIL = 0,
    int TS = 2,
    int MINB = std::max(1, 233472 / (std::max(
                                 ST * WgLayout<NT>::STAGE + NT * 4,
                                 NTH > 0 ? STH * WgLayout<NTH>::STAGE + NTH * 4 : 0) + 1024))>
__global__ void __launch_bounds__(128, MINB) staged_gemm_kernel(
    const uint8_t* __restrict__ w13p,
    const uint8_t* __restrict__ w2p,
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ inter,
    __nv_bfloat16* __restrict__ y,
    const int* __restrict__ counts,
    const int* __restrict__ offsets,
    const int* __restrict__ pairs,
    const float* __restrict__ gs13,
    const float* __restrict__ gs2,
    int slots,
    int* __restrict__ ctr,
    float4* __restrict__ wsp,
    int* __restrict__ rdy,
    const int* __restrict__ units) {
  constexpr unsigned FULL = 0xffffffffu;
  constexpr int PARTQ = 2 * (NT / 8) * 128;
  static_assert(ST - 1 <= NKT / GS, "a split slice must cover the prologue");
  static_assert(TAIL == 0 || GS == 1, "tail splits need unsplit GEMMs");
  static_assert(TS * TAIL * PARTQ <= WSP_GEMM, "tail partials must fit W13's half of wsp");
  static_assert(NTH == 0 || NTH <= 128, "hot tiles above 128 tokens need a multi-wgmma body");
  grid_dep_wait();
  const int lane = threadIdx.x & 31;
  int cnt_l, nch_l, cs_l = NT, incl, nchunks, light, mg_l = 0, off_l = 0;
  if constexpr (NTH > 0) {
    const int4 hd = __ldca(reinterpret_cast<const int4*>(units));
    const int4 te = __ldca(reinterpret_cast<const int4*>(units + 4) + lane);
    cnt_l = te.z;
    if (blockIdx.x >= hd.x && cnt_l >= 0) return;
    incl = te.x & 0xffff;
    nch_l = static_cast<int>(static_cast<unsigned>(te.x) >> 16);
    mg_l = te.y;
    off_l = te.w & 0xffffff;
    cs_l = static_cast<int>(static_cast<unsigned>(te.w) >> 24);
    nchunks = hd.y;
    light = hd.z;
  } else {
    cnt_l = __ldca(counts + lane);
    nch_l = (cnt_l + NT - 1) / NT;
    incl = nch_l;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int o = __shfl_up_sync(FULL, incl, d);
      if (lane >= d) incl += o;
    }
    nchunks = __shfl_sync(FULL, incl, 31);
    light = nchunks;
  }
  const int s13 = pick_split(64 * nchunks, slots, GS, false), s2 = staged_split2<NT>(nchunks, slots, GS);
  const int u13 = 64 * nchunks * s13;
  const int ntail = TAIL > 0 ? min(TAIL, 32 * light) : 0, t0 = 32 * nchunks - ntail;
  if (blockIdx.x >= u13 + 32 * nchunks * s2 + (TS - 1) * ntail) return;
  grid_dep_launch();
  const bool gated = blockIdx.x < u13;
  int S = gated ? s13 : s2;
  const int nct = gated ? 64 : 32;
  WgItem w;
  w.unit = gated ? blockIdx.x : blockIdx.x - u13;
  if (TAIL > 0 && !gated && w.unit >= t0) {
    S = TS;
    w.item = t0 + (w.unit - t0) / TS;
    w.slice = (w.unit - t0) % TS;
  } else {
    w.item = w.unit / S;
    w.slice = w.unit % S;
  }
  w.e = __ffs(__ballot_sync(FULL, w.item < nct * incl && (NTH == 0 || w.item >= nct * (incl - nch_l)))) - 1;
  const int local = w.item - nct * (__shfl_sync(FULL, incl, w.e) - __shfl_sync(FULL, nch_l, w.e));
  const int nch = __shfl_sync(FULL, nch_l, w.e);
  int chunk, cs, base0;
  if constexpr (NTH > 0) {
    w.c = static_cast<int>(__umulhi(static_cast<unsigned>(local) << 1, __shfl_sync(FULL, mg_l, w.e)));
    chunk = local - w.c * nch;
    cs = __shfl_sync(FULL, cs_l, w.e);
    base0 = __shfl_sync(FULL, off_l, w.e);
  } else {
    chunk = local % nch;
    w.c = local / nch;
    cs = NT;
    base0 = offsets[w.e];
  }
  w.nt = min(cs, __shfl_sync(FULL, cnt_l, w.e) - chunk * cs);
  w.base = base0 + chunk * cs;
  w.need = 16 * nch;
  w.gated = gated;
  const int nfu = (w.nt + 7) >> 3;
  const uint8_t* wp = gated ? w13p : w2p;
  const __nv_bfloat16* xin = gated ? X : inter;
  const float* gs = gated ? gs13 : gs2;
  __nv_bfloat16* o = gated ? inter : y;
  int* c = gated ? ctr : ctr + SPLIT_CTAS / 2;
  float4* ws = gated ? wsp : wsp + static_cast<size_t>(SPLIT_CTAS) * PARTQ;
  if constexpr (NTH > 0) {
    if (nfu > NT / 8)
      return wgsplit_dispatch<NT / 8 + 1, 1, NTH, STH, 2>(nfu, w, wp, nct, xin, pairs, gs, o, c, ws, rdy);
  }
  if constexpr (TAIL > 0) {
    if (S == TS) {
      w.item -= t0;
      w.unit = TS * w.item + w.slice;
      return wgsplit_dispatch<1, TS, NT, ST, 2>(nfu, w, wp, nct, xin, pairs, gs, o, ctr + SPLIT_CTAS / 2, wsp, rdy);
    }
  }
  if (GS >= 8 && S == 8)
    wgsplit_dispatch<1, GS >= 8 ? 8 : 1, NT, ST, 2>(nfu, w, wp, nct, xin, pairs, gs, o, c, ws, rdy);
  else if (GS >= 4 && S == 4)
    wgsplit_dispatch<1, GS >= 4 ? 4 : 1, NT, ST, 2>(nfu, w, wp, nct, xin, pairs, gs, o, c, ws, rdy);
  else if (GS >= 2 && S == 2)
    wgsplit_dispatch<1, GS >= 2 ? 2 : 1, NT, ST, 2>(nfu, w, wp, nct, xin, pairs, gs, o, c, ws, rdy);
  else
    wgsplit_dispatch<1, 1, NT, ST, 2>(nfu, w, wp, nct, xin, pairs, gs, o, c, ws, rdy);
}
template <
    int NT,
    int ST,
    int GS,
    int NTH,
    int STH = 2,
    int MINB = std::max(1, 233472 / (std::max(
                                 ST * WgLayout<NT>::STAGE + NT * 4,
                                 STH * WgLayout<NTH>::STAGE + NTH * 4) + 1024))>
__global__ void __launch_bounds__(128, MINB) staged_fgemm_kernel(
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ inter,
    __nv_bfloat16* __restrict__ y,
    const int* __restrict__ pairs,
    int* __restrict__ ctr,
    float4* __restrict__ wsp,
    int* __restrict__ frdy,
    const int* __restrict__ funits,
    const uint8_t* __restrict__ w13s,
    const uint8_t* __restrict__ w2s,
    const float* __restrict__ gs13s,
    const float* __restrict__ gs2s) {
  static_assert(GS == 1 && NTH > 0, "lean split foreign kernel needs KS==1 and NTH>0");
  constexpr unsigned FULL = 0xffffffffu;
  constexpr int PARTQ = 2 * (NT / 8) * 128;
  const int4 fh = __ldca(reinterpret_cast<const int4*>(funits));
  if (fh.y <= 0) return;
  const int lane = threadIdx.x & 31;
  const int4 fte = lane < MAXF ? __ldca(reinterpret_cast<const int4*>(funits + 4) + lane) : make_int4(0, 0, 0, 0);
  const int u13 = 64 * fh.y;
  const int utot = 96 * fh.y;
  for (int u = blockIdx.x; u < utot; u += gridDim.x) {
    const bool gated = u < u13;
    const int nct = gated ? 64 : 32;
    const int it = gated ? u : u - u13;
    const int t_incl = fte.x & 0xffff;
    const int t_nch_l = static_cast<int>(static_cast<unsigned>(fte.x) >> 16);
    WgItem w;
    w.unit = it;
    w.item = it;
    w.slice = 0;
    w.e = __ffs(__ballot_sync(FULL, lane < MAXF && t_nch_l > 0 && it < nct * t_incl && it >= nct * (t_incl - t_nch_l))) - 1;
    const int nch = __shfl_sync(FULL, t_nch_l, w.e);
    const int local = it - nct * (__shfl_sync(FULL, t_incl, w.e) - nch);
    w.c = static_cast<int>(__umulhi(static_cast<unsigned>(local) << 1, __shfl_sync(FULL, fte.y, w.e)));
    const int chunk = local - w.c * nch;
    const int cs = __shfl_sync(FULL, static_cast<int>(static_cast<unsigned>(fte.w) >> 24), w.e);
    const int base0 = __shfl_sync(FULL, fte.w & 0xffffff, w.e);
    w.nt = min(cs, __shfl_sync(FULL, fte.z, w.e) - chunk * cs);
    w.base = base0 + chunk * cs;
    w.need = 16 * nch;
    w.gated = gated;
    const int nfu = (w.nt + 7) >> 3;
    const uint8_t* wp = gated ? w13s : w2s;
    const __nv_bfloat16* xin = gated ? X : inter;
    const float* gs = gated ? gs13s : gs2s;
    __nv_bfloat16* o = gated ? inter : y;
    int* c = gated ? ctr : ctr + SPLIT_CTAS / 2;
    float4* ws = gated ? wsp : wsp + static_cast<size_t>(SPLIT_CTAS) * PARTQ;
    if (nfu > NT / 8)
      wgsplit_dispatch<NT / 8 + 1, 1, NTH, STH, 2>(nfu, w, wp, nct, xin, pairs, gs, o, c, ws, frdy);
    else
      wgsplit_dispatch<1, 1, NT, ST, 2>(nfu, w, wp, nct, xin, pairs, gs, o, c, ws, frdy);
  }
}
template <int NT = 0, int NTH = 0, int TAIL = 0, int TS = 2, bool SKIP_COPY = false, bool FLIP = false>
__global__ void route_kernel(
    const int* __restrict__ ids,
    int npairs,
    int lo,
    int* __restrict__ counts,
    int* __restrict__ offsets,
    int* __restrict__ pairs,
    int* __restrict__ rdy,
    int* __restrict__ units,
    int slots,
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ Xp,
    int xchunks,
    int fbase = 0,
    int* __restrict__ frdy = nullptr,
    int* __restrict__ funits = nullptr) {
  static_assert(NT == 0 || NTH > NT, "the unit count follows the plan of rows with hot chunks");
  __shared__ int cnt[32 + MAXF], off[32 + MAXF], cur[32 + MAXF];
  const int tid = threadIdx.x;
  grid_dep_launch();
  if (blockIdx.x > 0) {
    if (SKIP_COPY) return;
    const int i = (blockIdx.x - 1) * blockDim.x + tid;
    if (i < xchunks) {
      const int u = i & 15;
      const uint4 v = __ldg(reinterpret_cast<const uint4*>(X) + i);
      uint32_t* dst = reinterpret_cast<uint32_t*>(Xp + (static_cast<size_t>(i >> 4) << 7));
      const int q = (u & 3) << 5 | (u >> 2) << 1;
      dst[(q >> 1) + 0] = v.x;
      dst[(q >> 1) + 4] = v.y;
      dst[(q >> 1) + 8] = v.z;
      dst[(q >> 1) + 12] = v.w;
    }
    return;
  }
  if (tid < RDY_INTS) rdy[tid] = 0;
  if constexpr (FLIP) {
    if (tid < RDY_F_INTS) frdy[tid] = 0;
  }
  if (tid < 32 + (FLIP ? MAXF : 0)) {
    cnt[tid] = 0;
    cur[tid] = 0;
  }
  __syncthreads();
  for (int i = tid; i < npairs; i += blockDim.x) {
    const int id = ids[i], e = id - lo;
    if (e >= 0 && e < 32) atomicAdd(&cnt[e], 1);
    else if constexpr (FLIP) {
      const int fs = id - fbase;
      if (fs >= 0 && fs < MAXF) atomicAdd(&cnt[32 + fs], 1);
    }
  }
  __syncthreads();
  if (tid < 32) {
    const int v = cnt[tid];
    int s = v;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int o = __shfl_up_sync(0xffffffffu, s, d);
      if (tid >= d) s += o;
    }
    off[tid] = s - v;
    counts[tid] = v;
    offsets[tid] = s - v;
    if constexpr (FLIP && NT > 0) {
      const int res_tot = __shfl_sync(0xffffffffu, s, 31);
      const int fv = tid < MAXF ? cnt[32 + tid] : 0;
      const bool fhot = fv > NT;
      const int fnc = fv == 0 ? 0 : (fhot ? (fv + NTH - 1) / NTH : (fv + NT - 1) / NT);
      const int fcs = fhot ? ((fv + fnc - 1) / fnc + 7) & ~7 : NT;
      int fs_v = fv, fs_c = fnc, fnf = fv > 0 ? 1 : 0;
#pragma unroll
      for (int d = 1; d < MAXF; d <<= 1) {
        const int ov = __shfl_up_sync(0xffffffffu, fs_v, d);
        const int oc = __shfl_up_sync(0xffffffffu, fs_c, d);
        const int on = __shfl_up_sync(0xffffffffu, fnf, d);
        if (tid >= d) { fs_v += ov; fs_c += oc; fnf += on; }
      }
      if (tid < MAXF) {
        const int foff = res_tot + fs_v - fv;
        off[32 + tid] = foff;
        reinterpret_cast<int4*>(funits + 4)[tid] = make_int4(
            fs_c | (fnc << 16), fnc > 0 ? static_cast<int>((1u << 31) / fnc + 1) : 0, fv, foff | (fcs << 24));
        if (tid == MAXF - 1) *reinterpret_cast<int4*>(funits) = make_int4(0, fs_c, 0, fnf);
      }
    }
  } else if (NT > 0 && tid < 64) {
    const int l = tid - 32;
    const int v = cnt[l];
    const int nch = (v + NT - 1) / NT, nhot = v > NT ? (v + NTH - 1) / NTH : nch;
    const bool hot = v > NT, fallback = 32 * __reduce_add_sync(0xffffffffu, nhot) * 4 < slots * 3;
    const int nc = hot && !fallback ? nhot : nch;
    const int cs = hot ? ((v + nc - 1) / nc + 7) & ~7 : NT;
    static_assert(NTH < 256, "the plan table's cs field is 8 bits");
    int h = hot ? nc : 0, r = hot ? 0 : nc, s = v;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int oh = __shfl_up_sync(0xffffffffu, h, d), orr = __shfl_up_sync(0xffffffffu, r, d),
                os = __shfl_up_sync(0xffffffffu, s, d);
      if (l >= d) {
        h += oh;
        r += orr;
        s += os;
      }
    }
    const int nh = __shfl_sync(0xffffffffu, h, 31), light = __shfl_sync(0xffffffffu, r, 31);
    reinterpret_cast<int4*>(units + 4)[l] = make_int4(
        (hot ? h : nh + r) | nc << 16, nc > 0 ? static_cast<int>((1u << 31) / nc + 1) : 0, v, (s - v) | cs << 24);
    if (l == 0)
      *reinterpret_cast<int4*>(units) =
          make_int4(96 * (nh + light) + (TS - 1) * min(TAIL, 32 * light), nh + light, light, 0);
  }
  __syncthreads();
  for (int i = tid; i < npairs; i += blockDim.x) {
    const int id = ids[i], e = id - lo;
    if (e >= 0 && e < 32) pairs[off[e] + atomicAdd(&cur[e], 1)] = i;
    else if constexpr (FLIP) {
      const int fs = id - fbase;
      if (fs >= 0 && fs < MAXF) pairs[off[32 + fs] + atomicAdd(&cur[32 + fs], 1)] = i;
    }
  }
}
template <bool WARM = false, bool PACK_SLOTS = false, bool FLIP = false>
__global__ void __launch_bounds__(256) finalize_kernel(
    const __nv_bfloat16* __restrict__ Y,
    const int* __restrict__ ids,
    const float* __restrict__ tw,
    const float* __restrict__ normw,
    int lo,
    float eps,
    __nv_bfloat16* __restrict__ out,
    int fbase = 0) {
  constexpr int GS = 2;
  __shared__ float red[2][GS][8];
  const int m = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int nloc = 0, sl[8];
  uint32_t packed_slots = 0;
#pragma unroll
  for (int slot = 0; slot < 8; ++slot) {
    const int id = ids[m * 8 + slot];
    const int e = id - lo;
    if ((e >= 0 && e < 32) || (FLIP && id >= fbase && id < fbase + MAXF)) {
      if constexpr (PACK_SLOTS)
        packed_slots |= static_cast<uint32_t>(slot) << (4 * nloc);
      else
        sl[nloc] = slot;
      ++nloc;
    }
  }
  if (nloc == 0) {
    const uint4 z = make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(out + static_cast<size_t>(m) * K + tid * 8) = z;
    *reinterpret_cast<uint4*>(out + static_cast<size_t>(m) * K + 2048 + tid * 8) = z;
    return;
  }
  float nw[16];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const float4 a = __ldg(reinterpret_cast<const float4*>(normw + h * 2048 + tid * 8));
    const float4 b = __ldg(reinterpret_cast<const float4*>(normw + h * 2048 + tid * 8 + 4));
    nw[h * 8 + 0] = a.x; nw[h * 8 + 1] = a.y; nw[h * 8 + 2] = a.z; nw[h * 8 + 3] = a.w;
    nw[h * 8 + 4] = b.x; nw[h * 8 + 5] = b.y; nw[h * 8 + 6] = b.z; nw[h * 8 + 7] = b.w;
  }
  auto slot_at = [&](int i) {
    if constexpr (PACK_SLOTS)
      return static_cast<int>((packed_slots >> (4 * i)) & 15u);
    else
      return sl[i];
  };
  const __nv_bfloat16* yrow = Y + static_cast<size_t>(m) * 8 * K + tid * 8;
  for (int j = 0; j < nloc; ++j)
#pragma unroll
    for (int h = 0; h < 2; ++h)
      asm volatile("prefetch.global.L2 [%0];\n" ::"l"(yrow + slot_at(j) * K + h * 2048));
  if constexpr (!WARM) {
    if constexpr (!FLIP) grid_dep_wait();
    float o[16];
#pragma unroll
    for (int i = 0; i < 16; ++i)
      o[i] = 0.f;
    for (int g0 = 0, par = 0; g0 < nloc; g0 += GS, par ^= 1) {
      uint4 raw[GS][2];
      float w[GS];
#pragma unroll
      for (int j = 0; j < GS; ++j)
        if (g0 + j < nloc) {
          const int slot = slot_at(g0 + j);
          w[j] = tw[m * 8 + slot];
#pragma unroll
          for (int h = 0; h < 2; ++h)
            raw[j][h] = __ldca(reinterpret_cast<const uint4*>(yrow + slot * K + h * 2048));
        }
      auto value = [&](int j, int i) {
        const float2 f = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&raw[j][i >> 3])[(i & 7) >> 1]);
        return ((i & 1) ? f.y : f.x) * nw[i];
      };
#pragma unroll
      for (int j = 0; j < GS; ++j) {
        if (g0 + j >= nloc) continue;
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          const float v = value(j, i);
          ss += v * v;
        }
#pragma unroll
        for (int d = 16; d > 0; d >>= 1)
          ss += __shfl_xor_sync(0xffffffffu, ss, d);
        if (lane == 0) red[par][j][warp] = ss;
      }
      __syncthreads();
#pragma unroll
      for (int j = 0; j < GS; ++j) {
        if (g0 + j >= nloc) continue;
        float tot = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k)
          tot += red[par][j][k];
        const float scale = w[j] * rsqrtf(tot / K + eps);
#pragma unroll
        for (int i = 0; i < 16; ++i)
          o[i] += scale * value(j, i);
      }
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint4 r;
      __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(&r);
#pragma unroll
      for (int i = 0; i < 4; ++i)
        p2[i] = __floats2bfloat162_rn(o[h * 8 + 2 * i], o[h * 8 + 2 * i + 1]);
      *reinterpret_cast<uint4*>(out + static_cast<size_t>(m) * K + h * 2048 + tid * 8) = r;
    }
  } else {
    float o[16];
#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
      int real;
      asm volatile("mov.b32 %0, %1;" : "=r"(real) : "r"(pass));
      if (real) grid_dep_wait();
      __syncthreads();
      const __nv_bfloat16* src = real ? yrow : reinterpret_cast<const __nv_bfloat16*>(normw) + tid * 8;
      const int stride = real ? K : 0;
#pragma unroll
      for (int i = 0; i < 16; ++i)
        o[i] = 0.f;
      for (int g0 = 0, par = 0; g0 < nloc; g0 += GS, par ^= 1) {
        uint4 raw[GS][2];
        float w[GS];
#pragma unroll
        for (int j = 0; j < GS; ++j)
          if (g0 + j < nloc) {
            const int slot = sl[g0 + j];
            w[j] = tw[m * 8 + slot];
#pragma unroll
            for (int h = 0; h < 2; ++h)
              raw[j][h] = __ldca(reinterpret_cast<const uint4*>(src + slot * stride + h * 2048));
          }
        auto value = [&](int j, int i) {
          const float2 f = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&raw[j][i >> 3])[(i & 7) >> 1]);
          return ((i & 1) ? f.y : f.x) * nw[i];
        };
#pragma unroll
        for (int j = 0; j < GS; ++j) {
          if (g0 + j >= nloc) continue;
          float ss = 0.f;
#pragma unroll
          for (int i = 0; i < 16; ++i) {
            const float v = value(j, i);
            ss += v * v;
          }
#pragma unroll
          for (int d = 16; d > 0; d >>= 1)
            ss += __shfl_xor_sync(0xffffffffu, ss, d);
          if (lane == 0) red[par][j][warp] = ss;
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < GS; ++j) {
          if (g0 + j >= nloc) continue;
          float tot = 0.f;
#pragma unroll
          for (int k = 0; k < 8; ++k)
            tot += red[par][j][k];
          const float scale = w[j] * rsqrtf(tot / K + eps);
#pragma unroll
          for (int i = 0; i < 16; ++i)
            o[i] += scale * value(j, i);
        }
      }
      if (real) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          uint4 r;
          __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(&r);
#pragma unroll
          for (int i = 0; i < 4; ++i)
            p2[i] = __floats2bfloat162_rn(o[h * 8 + 2 * i], o[h * 8 + 2 * i + 1]);
          *reinterpret_cast<uint4*>(out + static_cast<size_t>(m) * K + h * 2048 + tid * 8) = r;
        }
      }
    }
  }
}
template <typename... Params, typename... Args>
cudaError_t launch(void (*kernel)(Params...), dim3 grid, dim3 block, int smem, cudaStream_t stream, Args... args) {
  cudaLaunchAttribute attr;
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  return cudaLaunchKernelEx(&cfg, kernel, static_cast<Params>(args)...);
}
#define MUSE_W4A16_CK(x)                                \
  do {                                                  \
    const cudaError_t e_ = (x);                         \
    if (e_ != cudaSuccess) return static_cast<int>(e_); \
  } while (0)
struct StagedCall {
  int m, lo;
  const __nv_bfloat16* x;
  const int* ids;
  const float* tw;
  const uint8_t* w13p;
  const uint8_t* w2p;
  const float* gs13;
  const float* gs2;
  const float* normw;
  int* ctr;
  int* meta;
  __nv_bfloat16* inter;
  __nv_bfloat16* y;
  __nv_bfloat16* out;
  float4* wsp;
  __nv_bfloat16* xin;
  cudaStream_t stream;
};
constexpr int META_INTS = 196 + RDY_INTS;
template <int NT, int WARPS, int KS, int ST, int NTH = 0, int STH = 2, int TAIL = 0, int TS = 2, bool SKIP_COPY = false>
int launch_staged(const StagedCall& c) {
  static_assert(WARPS == 4 && (KS == 1 || KS == 2 || KS == 4 || KS == 8), "one warpgroup per CTA, K splits of 1-8");
  static_assert(NTH == 0 || KS == 1, "hot chunks run unsplit");
  constexpr int SMEM = std::max(
      std::max(ST * WgLayout<NT>::STAGE + NT * 4, NTH > 0 ? STH * WgLayout<NTH>::STAGE + NTH * 4 : 0),
      NT == 48 ? 67584 + 32 : 0);
  auto kern = staged_gemm_kernel<NT, ST, KS, NTH, STH, TAIL, TS>;
  static int slots = 0;
  if (!slots) {
    MUSE_W4A16_CK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    int dev, sms, per_sm;
    MUSE_W4A16_CK(cudaGetDevice(&dev));
    MUSE_W4A16_CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    MUSE_W4A16_CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, 128, SMEM));
    slots = sms * per_sm;
  }
  const int m = c.m, npairs = 8 * m;
  // Universal chunk bound: NTH-wide hot chunks, one chunk per light expert.
  const int max_chunks = NTH > 0
      ? std::min(32 * ((m + NT - 1) / NT),
                 std::min((8 * m + NT - 1) / NT + 32, (npairs + 127 * 32) / NTH + 64))
      : std::min(32 * ((m + NT - 1) / NT), (8 * m + NT - 1) / NT + 32);
  int grid = 0;
  for (int t = 1; t <= max_chunks; ++t)
    grid = std::max(grid, 64 * t * pick_split(64 * t, slots, KS, false) + 32 * t * staged_split2<NT>(t, slots, KS));
  grid += (TS - 1) * TAIL;
  const int xchunks = m * (K / 8);
  int *counts = c.meta, *offsets = c.meta + 32, *rdy = c.meta + 64, *units = rdy + RDY_INTS,
      *pairs = c.meta + META_INTS;
  route_kernel<(NTH > 0 ? NT : 0), NTH, TAIL, TS, SKIP_COPY><<<1 + (xchunks + 1023) / 1024, 1024, 0, c.stream>>>(
      c.ids, npairs, c.lo, counts, offsets, pairs, rdy, units, slots, c.x, c.xin, xchunks);
  MUSE_W4A16_CK(cudaGetLastError());
  MUSE_W4A16_CK(launch(
      kern,
      dim3(grid),
      dim3(128),
      SMEM,
      c.stream,
      c.w13p,
      c.w2p,
      c.xin,
      c.inter,
      c.y,
      counts,
      offsets,
      pairs,
      c.gs13,
      c.gs2,
      slots,
      c.ctr,
      c.wsp,
      rdy,
      units));
  return 0;
}

constexpr int META_INTS_FLIP = META_INTS + RDY_F_INTS + FUNITS_INTS;
__global__ void flip_hist_rewrite_kernel(
    const int* __restrict__ ids,
    int npairs,
    const int* __restrict__ plan_tgt,
    const int* __restrict__ plan_slot,
    int lo,
    int rank,
    int fbase,
    int* __restrict__ hist_out,
    int* __restrict__ ids_out) {
  __shared__ int cnt[256];
  for (int i = threadIdx.x; i < 256; i += blockDim.x) cnt[i] = 0;
  __syncthreads();
  const int stride = gridDim.x * blockDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < npairs; i += stride) {
    const int e = ids[i];
    int out_e = e;
    if (e >= 0 && e < 256) {
      atomicAdd(&cnt[e], 1);
      const int t = plan_tgt[e];
      if (t >= 0 && ((i >> 3) & 1)) {
        if (e >= lo && e < lo + 32) out_e = -1;
        else if (t == rank) out_e = fbase + plan_slot[e];
      }
    }
    ids_out[i] = out_e;
  }
  __syncthreads();
  for (int i = threadIdx.x; i < 256; i += blockDim.x) {
    if (cnt[i]) atomicAdd(&hist_out[i], cnt[i]);
  }
}
template <int NT, int KS, int ST, int NTH, int STH, int TAIL, int TS, bool SKIP_COPY = false>
int launch_staged_flip(
    const StagedCall& c,
    const uint8_t* w13s,
    const uint8_t* w2s,
    const float* gs13s,
    const float* gs2s,
    int fbase) {
  static_assert(KS == 1 && NTH > 0, "flip requires KS==1 and NTH>0");
  constexpr int SMEM = std::max(
      std::max(ST * WgLayout<NT>::STAGE + NT * 4, STH * WgLayout<NTH>::STAGE + NTH * 4),
      NT == 48 ? 67584 + 32 : 0);
  auto kern = staged_gemm_kernel<NT, ST, KS, NTH, STH, TAIL, TS>;
  auto fkern = staged_fgemm_kernel<NT, ST, KS, NTH, STH>;
  static int slots = 0, fgrid = 0;
  if (!slots) {
    MUSE_W4A16_CK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    MUSE_W4A16_CK(cudaFuncSetAttribute(fkern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    int dev, sms, per_sm, fper = 0;
    MUSE_W4A16_CK(cudaGetDevice(&dev));
    MUSE_W4A16_CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    MUSE_W4A16_CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, 128, SMEM));
    MUSE_W4A16_CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&fper, fkern, 128, SMEM));
    slots = sms * per_sm;
    fgrid = sms * std::max(1, fper);
  }
  const int m = c.m, npairs = 8 * m;
  const int max_chunks = std::min(32 * ((m + NT - 1) / NT),
      std::min((8 * m + NT - 1) / NT + 32, (npairs + 127 * 32) / NTH + 64));
  int grid = 0;
  for (int t = 1; t <= max_chunks; ++t)
    grid = std::max(grid, 64 * t * pick_split(64 * t, slots, KS, false) + 32 * t * staged_split2<NT>(t, slots, KS));
  grid += (TS - 1) * TAIL;
  const int xchunks = m * (K / 8);
  int *counts = c.meta, *offsets = c.meta + 32, *rdy = c.meta + 64, *units = rdy + RDY_INTS,
      *frdy = units + 4 + 32 * 4, *funits = frdy + RDY_F_INTS, *pairs = c.meta + META_INTS_FLIP;
  route_kernel<NT, NTH, TAIL, TS, SKIP_COPY, true><<<1 + (xchunks + 1023) / 1024, 1024, 0, c.stream>>>(
      c.ids, npairs, c.lo, counts, offsets, pairs, rdy, units, slots, c.x, c.xin, xchunks, fbase, frdy, funits);
  MUSE_W4A16_CK(cudaGetLastError());
  MUSE_W4A16_CK(launch(
      kern, dim3(grid), dim3(128), SMEM, c.stream,
      c.w13p, c.w2p, c.xin, c.inter, c.y, counts, offsets, pairs,
      c.gs13, c.gs2, slots, c.ctr, c.wsp, rdy, units));
  MUSE_W4A16_CK(launch(
      fkern, dim3(fgrid), dim3(128), SMEM, c.stream,
      c.xin, c.inter, c.y, pairs, c.ctr, c.wsp, frdy, funits, w13s, w2s, gs13s, gs2s));
  return 0;
}
template <int CAP, int KS, int ST, bool GATED, int GRID = 0>
int launch_bs1(
    const uint8_t* wpack,
    const __nv_bfloat16* X,
    const int* ids,
    int lo,
    const float* gscale,
    __nv_bfloat16* out,
    cudaStream_t stream) {
  constexpr int SMEM0 = ST * KS * (2 * GROUP + 256) + KS * 32 * 4;
  constexpr int SMEM = CAP > 1 && SMEM0 < 233472 / CAP - 1024 ? 233472 / CAP - 1024 : SMEM0;
  constexpr int MINB = CAP > 1 ? CAP : 1;
  static auto kern = bs1_gemm_kernel<KS, ST, GATED, MINB>;
  static int resident = 0;
  if (!resident) {
    auto run_time = bs1_gemm_kernel<KS, ST, GATED, MINB>, fixed = bs1_gemm_kernel<KS, ST, GATED, MINB, GRID>;
    int dev, sms, per_sm, per_sm_fixed = 0;
    MUSE_W4A16_CK(cudaFuncSetAttribute(run_time, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    MUSE_W4A16_CK(cudaGetDevice(&dev));
    MUSE_W4A16_CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    MUSE_W4A16_CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, run_time, 32 * KS, SMEM));
    const int r = sms * per_sm;
    if (GATED && r < W13_SHIFT) return -1;
    if (GRID > 0 && r == GRID) {
      MUSE_W4A16_CK(cudaFuncSetAttribute(fixed, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
      MUSE_W4A16_CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm_fixed, fixed, 32 * KS, SMEM));
    }
    kern = sms * per_sm_fixed == GRID ? fixed : run_time;
    resident = r;
  }
  MUSE_W4A16_CK(launch(kern, dim3(resident), dim3(32 * KS), SMEM, stream, wpack, X, ids, lo, gscale, out));
  return 0;
}
}
}
#undef MUSE_W4A16_CK
namespace sglang::muse_spark_w4a16 {
using tvm::ffi::TensorView;
inline void check_call(int rc, const char* what) {
  host::RuntimeCheck(
      rc == 0,
      what,
      " failed: ",
      rc > 0 ? cudaGetErrorString(static_cast<cudaError_t>(rc)) : "bs1 grid below W13_SHIFT");
}
inline int64_t check_io(const TensorView& x, const TensorView& ids, const TensorView& tw, const TensorView& out) {
  using namespace host;
  SymbolicSize M{"num_tokens"};
  SymbolicDevice device;
  device.set_options<kDLCUDA>();
  TensorMatcher({M, K}).with_dtype<bf16_t>().with_device(device).verify(x);
  TensorMatcher({M, 8}).with_dtype<int32_t>().with_device(device).verify(ids);
  TensorMatcher({M, 8}).with_dtype<float>().with_device(device).verify(tw);
  TensorMatcher({M, K}).with_dtype<bf16_t>().with_device(device).verify(out);
  return M.unwrap();
}
template <typename T>
T* ptr(const TensorView& t) {
  return static_cast<T*>(t.data_ptr());
}
template <int NT, int KS, int ST, int NTH, int STH, int TAIL, int TS, bool SKIP_COPY = false>
void staged_moe(
    TensorView x,
    TensorView ids,
    TensorView tw,
    TensorView w13p,
    TensorView w2p,
    TensorView gs13,
    TensorView gs2,
    TensorView normw,
    TensorView ctr,
    TensorView meta,
    TensorView inter,
    TensorView y,
    TensorView wsp,
    TensorView xin,
    TensorView out,
    int64_t local_start,
    double eps) {
  const int64_t m = check_io(x, ids, tw, out);
  host::RuntimeCheck(m >= 2, "staged path needs at least 2 tokens");
  host::RuntimeCheck(
      meta.numel() >= META_INTS + 8 * m && inter.numel() >= 8 * m * K && y.numel() >= 8 * m * K,
      "meta / inter / y too small");
  host::RuntimeCheck(
      wsp.numel() >= 2 * WSP_GEMM * 4 && xin.numel() >= m * K && ctr.numel() >= 4096, "wsp / xin / ctr too small");
  const StagedCall c{
      .m = static_cast<int>(m),
      .lo = static_cast<int>(local_start),
      .x = ptr<const __nv_bfloat16>(x),
      .ids = ptr<const int>(ids),
      .tw = ptr<const float>(tw),
      .w13p = ptr<const uint8_t>(w13p),
      .w2p = ptr<const uint8_t>(w2p),
      .gs13 = ptr<const float>(gs13),
      .gs2 = ptr<const float>(gs2),
      .normw = ptr<const float>(normw),
      .ctr = ptr<int>(ctr),
      .meta = ptr<int>(meta),
      .inter = ptr<__nv_bfloat16>(inter),
      .y = ptr<__nv_bfloat16>(y),
      .out = ptr<__nv_bfloat16>(out),
      .wsp = ptr<float4>(wsp),
      .xin = ptr<__nv_bfloat16>(xin),
      .stream = host::LaunchKernel::resolve_device(x.device()),
  };
  check_call(launch_staged<NT, 4, KS, ST, NTH, STH, TAIL, TS, SKIP_COPY>(c), "muse_spark_w4a16 staged GEMM");
  check_call(
      launch(
          finalize_kernel<false, true>,
          dim3(c.m),
          dim3(256),
          0,
          c.stream,
          c.y,
          c.ids,
          c.tw,
          c.normw,
          c.lo,
          static_cast<float>(eps),
          c.out,
          0),
      "muse_spark_w4a16 finalize");
}

template <int NT, int KS, int ST, int NTH, int STH, int TAIL, int TS, bool SKIP_COPY = false>
void staged_moe_flip(
    TensorView x,
    TensorView ids,
    TensorView tw,
    TensorView w13p,
    TensorView w2p,
    TensorView gs13,
    TensorView gs2,
    TensorView normw,
    TensorView ctr,
    TensorView meta,
    TensorView inter,
    TensorView y,
    TensorView wsp,
    TensorView xin,
    TensorView out,
    TensorView w13s,
    TensorView w2s,
    TensorView gs13s,
    TensorView gs2s,
    TensorView plan_tgt,
    TensorView plan_slot,
    TensorView hist_dev,
    TensorView ids_rw,
    int64_t hist_host_addr,
    int64_t local_start,
    int64_t rank,
    int64_t fbase,
    double eps) {
  const int64_t m = check_io(x, ids, tw, out);
  host::RuntimeCheck(m >= 2, "staged flip needs m >= 2");
  host::RuntimeCheck(
      meta.numel() >= META_INTS_FLIP + 8 * m && inter.numel() >= 8 * m * K && y.numel() >= 8 * m * K,
      "meta / inter / y too small");
  host::RuntimeCheck(
      wsp.numel() >= 2 * WSP_GEMM * 4 && xin.numel() >= m * K && ctr.numel() >= 4096, "wsp / xin / ctr too small");
  const cudaStream_t stream = host::LaunchKernel::resolve_device(x.device());
  const int npairs = static_cast<int>(8 * m);
  int* hd = ptr<int>(hist_dev);
  int* irw = ptr<int>(ids_rw);
  const int hgrid = std::min(128, (npairs + 255) / 256);
  flip_hist_rewrite_kernel<<<hgrid, 256, 0, stream>>>(
      ptr<const int>(ids), npairs, ptr<const int>(plan_tgt), ptr<const int>(plan_slot),
      static_cast<int>(local_start), static_cast<int>(rank), static_cast<int>(fbase), hd, irw);
  check_call(cudaGetLastError(), "flip_hist_rewrite");
  (void)hist_host_addr;
  const StagedCall c{
      .m = static_cast<int>(m),
      .lo = static_cast<int>(local_start),
      .x = ptr<const __nv_bfloat16>(x),
      .ids = irw,
      .tw = ptr<const float>(tw),
      .w13p = ptr<const uint8_t>(w13p),
      .w2p = ptr<const uint8_t>(w2p),
      .gs13 = ptr<const float>(gs13),
      .gs2 = ptr<const float>(gs2),
      .normw = ptr<const float>(normw),
      .ctr = ptr<int>(ctr),
      .meta = ptr<int>(meta),
      .inter = ptr<__nv_bfloat16>(inter),
      .y = ptr<__nv_bfloat16>(y),
      .out = ptr<__nv_bfloat16>(out),
      .wsp = ptr<float4>(wsp),
      .xin = ptr<__nv_bfloat16>(xin),
      .stream = stream,
  };
  check_call(
      launch_staged_flip<NT, KS, ST, NTH, STH, TAIL, TS, SKIP_COPY>(
          c, ptr<const uint8_t>(w13s), ptr<const uint8_t>(w2s), ptr<const float>(gs13s), ptr<const float>(gs2s),
          static_cast<int>(fbase)),
      "muse_spark_w4a16 staged flip");
  finalize_kernel<false, true, true><<<dim3(c.m), dim3(256), 0, c.stream>>>(
      c.y, c.ids, c.tw, c.normw, c.lo, static_cast<float>(eps), c.out, static_cast<int>(fbase));
  check_call(cudaGetLastError(), "muse_spark_w4a16 flip finalize");
}
template <int G13, int G2>
void bs1_moe(
    TensorView x,
    TensorView ids,
    TensorView tw,
    TensorView w13p,
    TensorView w2p,
    TensorView gs13,
    TensorView gs2,
    TensorView normw,
    TensorView inter,
    TensorView y,
    TensorView out,
    int64_t local_start,
    double eps) {
  const int64_t m = check_io(x, ids, tw, out);
  host::RuntimeCheck(m == 1, "bs1 path takes one token");
  host::RuntimeCheck(inter.numel() >= 8 * K && y.numel() >= 8 * K, "inter / y too small");
  const cudaStream_t stream = host::LaunchKernel::resolve_device(x.device());
  const int lo = static_cast<int>(local_start);
  const auto* idp = ptr<const int>(ids);
  check_call(
      launch_bs1<4, 4, 3, true, G13>(
          ptr<const uint8_t>(w13p),
          ptr<const __nv_bfloat16>(x),
          idp,
          lo,
          ptr<const float>(gs13),
          ptr<__nv_bfloat16>(inter),
          stream),
      "muse_spark_w4a16 bs1 W13");
  check_call(
      launch_bs1<2, 8, 3, false, G2>(
          ptr<const uint8_t>(w2p),
          ptr<const __nv_bfloat16>(inter),
          idp,
          lo,
          ptr<const float>(gs2),
          ptr<__nv_bfloat16>(y),
          stream),
      "muse_spark_w4a16 bs1 W2");
  check_call(
      launch(
          finalize_kernel<true>,
          dim3(1),
          dim3(256),
          0,
          stream,
          ptr<const __nv_bfloat16>(y),
          idp,
          ptr<const float>(tw),
          ptr<const float>(normw),
          lo,
          static_cast<float>(eps),
          ptr<__nv_bfloat16>(out),
          0),
      "muse_spark_w4a16 finalize");
}
}
