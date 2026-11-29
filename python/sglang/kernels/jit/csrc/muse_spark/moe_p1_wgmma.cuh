// Output = prefill-deq's compact contract: y_c [rows, H] in work-list order + slot_rows [M * top_k] (-1 = not local).
#pragma once
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <type_traits>
namespace sglang::muse_moe_p1 {
constexpr int kE = 32;
constexpr int kBM = 128;
constexpr int kStages = 6;
constexpr int kLag = 3;
constexpr int kThreads = 384;
constexpr int kBBytes = kBM * 128;
constexpr int kSub = 2;
constexpr int kABytes = 2 * kSub * 4 * 512;
constexpr int kSBytes = 2 * kSub * 4 * 64;
constexpr int kOutPitch = 256 + 16;
constexpr int kSmem = kStages * (kBBytes + kABytes + kSBytes) + kBM * kOutPitch + 2 * kStages * 8 + 16 + 64 + 1024;
struct Params {
  const int32_t* topk_ids;
  int M, top_k, local_start, cap;
  int32_t* cnt;
  int32_t* lst;
  int32_t* blk_off;
  int32_t* next;  // M1b: 4 claim counters, then sblk[kE + 1], sorder[kE]
  int32_t* sblk;
  int32_t* sorder;
  int slot;
  int32_t* slot_rows;
  const __nv_bfloat16* x;
  __nv_bfloat16* xs;
  __nv_bfloat16* inter;
  __nv_bfloat16* y;
  const uint32_t* w13;
  const uint8_t* s13;
  const float* gs13;
  const uint32_t* w2;
  const uint8_t* s2;
  const float* gs2;
  int H, I;
  int* safe;
  int pred, force;
};
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ uint32_t fe2m1x2(uint32_t x) { return (x & 0x80008000u) | ((x & 0x70007000u) >> 6); }
__device__ __forceinline__ uint32_t scale_bits(uint32_t q) { return ((q & 0x8000u) >> 1) | ((q & 0x7F00u) >> 4); }
__device__ __forceinline__ uint32_t hmul2_u32(uint32_t a, uint32_t s) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&s));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ void bar_init(uint64_t* b, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(b)), "r"(count) : "memory");
}
__device__ __forceinline__ void bar_arrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ bool bar_try(uint64_t* b, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n.reg .pred q;\nmbarrier.try_wait.parity.shared::cta.b64 q, [%1], %2;\nselp.u32 %0, 1, 0, q;\n}\n"
               : "=r"(ok) : "r"(smem_u32(b)), "r"(parity) : "memory");
  return ok;
}
__device__ __forceinline__ uint32_t gtime() {
  uint32_t t;
  asm volatile("mov.u32 %0, %%globaltimer_lo;" : "=r"(t));
  return t;
}
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}
template <int NR = 64>
__device__ __forceinline__ void fence_acc(float* d) {
#pragma unroll
  for (int i = 0; i < NR; ++i) asm volatile("" : "+f"(d[i])::"memory");
}
__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
__device__ __forceinline__ void wgmma_m64n128k16_rs(float* d, const uint32_t* a, uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,"
      "%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,"
      "%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, %68, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
        "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),
        "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
        "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]),
        "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]),
        "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]),
        "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]),
        "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
__device__ __forceinline__ void wgmma_m64n64k16_rs(float* d, const uint32_t* a, uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,"
      "%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
        "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),
        "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
        "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
__device__ __forceinline__ void wgmma_m64n32k16_rs(float* d, const uint32_t* a, uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
        "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
__device__ __forceinline__ int item_rows(const Params& p, int e, int mb) {
  const int live = p.cnt[e] - mb * kBM;
  return live <= kBM / 4 ? kBM / 4 : (live <= kBM / 2 ? kBM / 2 : kBM);
}
__global__ void __launch_bounds__(1024) route_plan_kernel(Params p) {
  __shared__ int s_cnt[kE], s_off[kE];
  const int slots = p.M * p.top_k;
  for (int i = threadIdx.x; i < kE; i += blockDim.x) s_cnt[i] = 0;
  __syncthreads();
  for (int i0 = threadIdx.x; i0 < slots; i0 += 8 * blockDim.x) {  // 8 independent id loads in flight, then the atomics
    int e[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int i = i0 + u * blockDim.x;
      e[u] = i < slots ? __ldg(p.topk_ids + i) - p.local_start : -1;
      if (i < slots) p.slot_rows[i] = -1;
    }
#pragma unroll
    for (int u = 0; u < 8; ++u)
      if (e[u] >= 0 && e[u] < kE) p.lst[e[u] * p.cap + atomicAdd(&s_cnt[e[u]], 1)] = i0 + u * blockDim.x;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    int off = 0;
    for (int e = 0; e < kE; ++e) {
      p.cnt[e] = s_cnt[e];
      p.blk_off[e] = s_off[e] = off;
      off += (s_cnt[e] + kBM - 1) / kBM;
    }
    p.blk_off[kE] = off;
    int ord[kE];  // M1b: largest expert first (tile count desc, ties by index); stable insertion sort of 32
    for (int e = 0; e < kE; ++e) {
      int k = e;
      for (; k > 0 && (s_cnt[ord[k - 1]] + kBM - 1) / kBM < (s_cnt[e] + kBM - 1) / kBM; --k) ord[k] = ord[k - 1];
      ord[k] = e;
    }
    for (int k = 0, so = 0; k <= kE; ++k) {
      p.sblk[k] = so;
      if (k < kE) p.sorder[k] = ord[k], so += (s_cnt[ord[k]] + kBM - 1) / kBM;
    }
    for (int k = 0; k < 4; ++k) p.next[k] = 0;
  }
  __syncthreads();
  for (int e = 0; e < kE; ++e)  // M1a: tile row of every slot (lst order; the fused gather reads x through the same list)
    for (int j = threadIdx.x; j < s_cnt[e]; j += blockDim.x) p.slot_rows[p.lst[e * p.cap + j]] = s_off[e] * kBM + j;
}
__device__ __forceinline__ void item_of(const Params& p, int it, int nft, int& e, int& mb, int& ft) {  // sorted order
  ft = it % nft;
  const int u = it / nft;
  int k = 0;
  while (k + 1 < kE && p.sblk[k + 1] <= u) ++k;
  e = p.sorder[k];
  mb = u - p.sblk[k];
}
__device__ __forceinline__ void bar_wait_s(uint64_t* b, uint32_t parity, volatile int* dead, const Params& p) {
  {
    if (*dead) return;
    if (!p.force) {
      if (bar_try(b, parity)) return;
      const uint32_t t0 = gtime();
      do {
        if (*dead || bar_try(b, parity)) return;
      } while (gtime() - t0 < 200000000u);
    }
    *dead = 1;
    atomicExch(p.safe, 1);
    atomicExch(p.safe + 1, 1);
  }
}
template <bool G13, bool W1 = true>
__global__ void __launch_bounds__(kThreads, 1) gemm_kernel(Params p) {
  constexpr int ST = kStages, LAG = kLag, BB = kBBytes, BM = kBM;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024 - (smem_u32(smem_raw) & 1023)) & 1023);
  unsigned char* sB = smem;
  unsigned char* sA = sB + ST * BB;
  unsigned char* sS = sA + ST * kABytes;
  unsigned char* sOut = sS + ST * kSBytes;
  uint64_t* full = reinterpret_cast<uint64_t*>(sOut + BM * kOutPitch);
  uint64_t* empty = full + ST;
  volatile int* dead = reinterpret_cast<volatile int*>(empty + ST);
  volatile int* s_item = dead + 4;  // M1b: item id per stage (ST <= 12), then the claim broadcast slot
  const int K = G13 ? p.H : p.I;
  const int N = G13 ? 2 * p.I : p.H;
  const int ntw = N / 64, nks = K / 64;
  const int nft = G13 ? p.I / (64 * kSub) : p.H / (128 * kSub);
  const uint32_t* wq = G13 ? p.w13 : p.w2;
  const uint8_t* ws = G13 ? p.s13 : p.s2;
  const float* gs = G13 ? p.gs13 : p.gs2;
  const int64_t wq_e = static_cast<int64_t>(K / 16) * ntw * 128, ws_e = static_cast<int64_t>(K / 16) * ntw * 64;
  const int total = p.blk_off[kE] * nft;
  const int wg = threadIdx.x >> 7, t = threadIdx.x & 127;
  if (threadIdx.x == 0) {
    for (int s = 0; s < ST; ++s) {
      bar_init(&full[s], 128);
      bar_init(&empty[s], 2);
    }
    const int ab = *reinterpret_cast<volatile int*>(p.safe);
    dead[0] = 0, dead[1] = W1 ? ab : (p.pred && !ab);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (dead[1]) return;
  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    int n = 0;
    for (;;) {
      if (t == 0) s_item[ST] = atomicAdd(p.next + p.slot, 1);
      named_sync(2, 128);
      const int it = s_item[ST];
      named_sync(2, 128);
      if (it >= total || dead[0]) break;
      int e, mb, ft;
      item_of(p, it, nft, e, mb, ft);
      const int rows = item_rows(p, e, mb);
      const int row0 = (p.blk_off[e] + mb) * kBM;
      auto ntile = [&](int i, int s) { return G13 ? kSub * ft + s + (i ? ntw / 2 : 0) : 2 * kSub * ft + kSub * i + s; };
      const uint32_t* wqe = wq + e * wq_e;
      const uint8_t* wse = ws + e * ws_e;
      const int pos = mb * kBM + t;  // M1a: this column's place in expert e's slot list
      const bool ld = t < rows && (!G13 || pos < p.cnt[e]);  // live rows only; never past the tile
      const __nv_bfloat16* bsrc = G13 ? p.x + static_cast<int64_t>(ld ? p.lst[e * p.cap + pos] / p.top_k : 0) * K
                                      : p.inter + static_cast<int64_t>(row0 + t) * K;
      const unsigned char* brow = reinterpret_cast<const unsigned char*>(bsrc);
      for (int ks = 0; ks < nks; ++ks, ++n) {
        const int q = n % ST;
        bar_wait_s(&empty[q], ((n / ST) & 1) ^ 1, dead, p);
        if (ks == 0 && t == 0) s_item[q] = it;
        const uint32_t b = smem_u32(sB + q * BB) + t * 128;
#pragma unroll
        for (int c = 0; c < 8; ++c)
          if (ld) cp_async16(b + ((c ^ (t & 7)) << 4), brow + ks * 128 + c * 16);
#pragma unroll
        for (int h = 0; h < 2 * kSub; ++h) {
          const int ch = t + 128 * h, wgi = ch >> 8, sub = (ch >> 7) & 1, j = (ch >> 5) & 3, c = ch & 31;
          const int s = 4 * ks + j, nt = ntile(wgi, sub);
          cp_async16(smem_u32(sA + q * kABytes + ((wgi * kSub + sub) * 4 + j) * 512 + c * 16), wqe + (static_cast<int64_t>(s) * ntw + nt) * 128 + c * 4);
        }
        if (t < 16 * 2 * kSub) {
          const int wgi = t >> 5, sub = (t >> 4) & 1, j = (t >> 2) & 3, c = t & 3;
          const int s = 4 * ks + j, nt = ntile(wgi, sub);
          cp_async16(smem_u32(sS + q * kSBytes + ((wgi * kSub + sub) * 4 + j) * 64 + c * 16), wse + (static_cast<int64_t>(s) * ntw + nt) * 64 + c * 16);
        }
        cp_async_commit();
        if (n >= LAG) {
          cp_async_wait<LAG>();
          fence_proxy_async();
          bar_arrive(&full[(n - LAG) % ST]);
        }
      }
    }
    bar_wait_s(&empty[n % ST], ((n / ST) & 1) ^ 1, dead, p);  // one extra stage carries the end marker
    if (t == 0) s_item[n % ST] = -1;
    cp_async_wait<0>();
    fence_proxy_async();
    for (int m = (n > LAG ? n - LAG : 0); m <= n; ++m) bar_arrive(&full[m % ST]);
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
  const int c = wg - 1, w = t >> 5, l = t & 31, g = l >> 2, tq = l & 3;
  const int soff = g * 8 + (w >> 1) * 4 + (w & 1);
  const uint32_t ssel = 0x4040u | (w & 1) | (((w & 1) + 2) << 8);
  float acc[kSub][64];
  uint32_t a[kSub][4][4];
  int n = 0;
  int e, mb, ft, row0;
  auto item = [&](auto nr_c) {
    constexpr int NR = decltype(nr_c)::value;
#pragma unroll
    for (int s = 0; s < kSub; ++s)
#pragma unroll
      for (int i = 0; i < NR; ++i) acc[s][i] = 0.f;
    auto decode = [&](int q, int s) {
      const uint32_t* aw = reinterpret_cast<const uint32_t*>(sA + q * kABytes) + (c * kSub + s) * 4 * 128;
      const uint8_t* sc = sS + q * kSBytes + (c * kSub + s) * 4 * 64;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t word = aw[j * 128 + l * 4 + w];
        uint32_t sg, sg8;
        if constexpr (W1) {
          const uint32_t sw = *reinterpret_cast<const uint32_t*>(sc + j * 64 + (soff & ~3));
          const uint32_t q2 = __byte_perm(sw, 0, ssel);
          const uint32_t x = ((q2 & 0x00800080u) << 7) | ((q2 & 0x007F007Fu) << 4);
          sg = __byte_perm(x, 0, 0x1010);
          sg8 = __byte_perm(x, 0, 0x3232);
        } else {
          const uint32_t s0 = scale_bits(uint32_t(sc[j * 64 + soff]) << 8), s8 = scale_bits(uint32_t(sc[j * 64 + soff + 2]) << 8);
          sg = s0 | (s0 << 16), sg8 = s8 | (s8 << 16);
        }
        a[s][j][0] = hmul2_u32(fe2m1x2(word << 12), sg);
        a[s][j][1] = hmul2_u32(fe2m1x2(word << 4), sg8);
        a[s][j][2] = hmul2_u32(fe2m1x2(word << 8), sg);
        a[s][j][3] = hmul2_u32(fe2m1x2(word), sg8);
      }
    };
    auto mma = [&](int s, int j, uint32_t bbase) {
      if constexpr (NR == 64) wgmma_m64n128k16_rs(acc[s], a[s][j], desc_sw128(bbase + j * 32), 1);
      else if constexpr (NR == 32) wgmma_m64n64k16_rs(acc[s], a[s][j], desc_sw128(bbase + j * 32), 1);
      else wgmma_m64n32k16_rs(acc[s], a[s][j], desc_sw128(bbase + j * 32), 1);
    };
    if constexpr (W1) {
#pragma unroll
      for (int s = 0; s < kSub; ++s) fence_acc<NR>(acc[s]);
      for (int ks = 0; ks < nks; ++ks, ++n) {
        const int q = n % ST;
        bar_wait_s(&full[q], (n / ST) & 1, dead, p);
        const uint32_t bbase = smem_u32(sB + q * BB);
#pragma unroll
        for (int s = 0; s < kSub; ++s) {
          decode(q, s);
#pragma unroll
          for (int j = 0; j < 4; ++j) asm volatile("" : "+r"(a[s][j][0]), "+r"(a[s][j][1]), "+r"(a[s][j][2]), "+r"(a[s][j][3])::"memory");
          wgmma_fence();
#pragma unroll
          for (int j = 0; j < 4; ++j) mma(s, j, bbase);
          wgmma_commit();
          wgmma_wait<1>();
          if (s == 0 && ks > 0 && t == 0) bar_arrive(&empty[(n - 1) % ST]);
        }
      }
      wgmma_wait<0>();
      if (t == 0) bar_arrive(&empty[(n - 1) % ST]);
#pragma unroll
      for (int s = 0; s < kSub; ++s) fence_acc<NR>(acc[s]);
    } else {
    for (int ks = 0; ks < nks; ++ks, ++n) {
      const int q = n % kStages;
      bar_wait_s(&full[q], (n / kStages) & 1, dead, p);
#pragma unroll
      for (int s = 0; s < kSub; ++s) decode(q, s);
#pragma unroll
      for (int s = 0; s < kSub; ++s)
#pragma unroll
        for (int j = 0; j < 4; ++j) asm volatile("" : "+r"(a[s][j][0]), "+r"(a[s][j][1]), "+r"(a[s][j][2]), "+r"(a[s][j][3])::"memory");
#pragma unroll
      for (int s = 0; s < kSub; ++s) fence_acc<NR>(acc[s]);
      wgmma_fence();
      const uint32_t bbase = smem_u32(sB + q * kBBytes);
#pragma unroll
      for (int s = 0; s < kSub; ++s)
#pragma unroll
        for (int j = 0; j < 4; ++j) mma(s, j, bbase);
      wgmma_commit();
      wgmma_wait<0>();
#pragma unroll
      for (int s = 0; s < kSub; ++s) fence_acc<NR>(acc[s]);
      if (t == 0) bar_arrive(&empty[q]);
    }
    }
    const float gse = gs[e];
#pragma unroll
    for (int s = 0; s < kSub; ++s) {
    if (G13) {
      __nv_bfloat16* park = reinterpret_cast<__nv_bfloat16*>(sOut);
      if (c == 0) {
#pragma unroll
        for (int r = 0; r < NR; ++r) park[r * 128 + t] = __float2bfloat16(__bfloat162float(__float2bfloat16(acc[s][r])) * gse);
      }
      named_sync(1, 256);
      if (c == 1) {
#pragma unroll
        for (int r = 0; r < NR; ++r) {
          const float gt = __bfloat162float(park[r * 128 + t]);
          const float up = __bfloat162float(__float2bfloat16(__bfloat162float(__float2bfloat16(acc[s][r])) * gse));
          acc[s][r] = gt / (1.0f + expf(-gt)) * up;
        }
      }
      named_sync(1, 256);
      if (c == 1) {
#pragma unroll
        for (int r = 0; r < NR; ++r) {
          const int f = 16 * w + g + 8 * ((r >> 1) & 1), tok = 8 * (r >> 2) + 2 * tq + (r & 1);
          *reinterpret_cast<__nv_bfloat16*>(sOut + tok * kOutPitch + f * 2) = __float2bfloat16(acc[s][r]);
        }
      }
      named_sync(1, 256);
      const int tt = threadIdx.x - 128;
#pragma unroll
      for (int k = 0; k < NR / 16; ++k) {
        const int ch = tt + 256 * k, row = ch >> 3, cc = ch & 7;
        *reinterpret_cast<int4*>(p.inter + static_cast<int64_t>(row0 + row) * p.I + (kSub * ft + s) * 64 + cc * 8) =
            *reinterpret_cast<const int4*>(sOut + row * kOutPitch + cc * 16);
      }
    } else {
#pragma unroll
      for (int r = 0; r < NR; ++r) {
        const int f = c * 64 + 16 * w + g + 8 * ((r >> 1) & 1), tok = 8 * (r >> 2) + 2 * tq + (r & 1);
        *reinterpret_cast<__nv_bfloat16*>(sOut + tok * kOutPitch + f * 2) =
            __float2bfloat16(__bfloat162float(__float2bfloat16(acc[s][r])) * gse);
      }
      named_sync(1, 256);
      const int tt = threadIdx.x - 128;
#pragma unroll
      for (int k = 0; k < NR / 8; ++k) {
        const int ch = tt + 256 * k, row = ch >> 4, cc = ch & 15;
        *reinterpret_cast<int4*>(p.y + static_cast<int64_t>(row0 + row) * p.H + (2 * kSub * ft + kSub * (cc >> 3) + s) * 64 + (cc & 7) * 8) =
            *reinterpret_cast<const int4*>(sOut + row * kOutPitch + cc * 16);
      }
    }
    named_sync(1, 256);
    }
  };
  for (;;) {
    bar_wait_s(&full[n % ST], (n / ST) & 1, dead, p);  // bounded on both paths (BOUND)
    const int it = s_item[n % ST];
    if (it < 0 || dead[0]) break;  // end marker (its stage is never released: the producer is done)
    item_of(p, it, nft, e, mb, ft);
    const int rows = item_rows(p, e, mb);
    row0 = (p.blk_off[e] + mb) * kBM;
    if (rows == kBM / 4) item(std::integral_constant<int, 16>());
    else if (rows == kBM / 2) item(std::integral_constant<int, 32>());
    else item(std::integral_constant<int, 64>());
  }
}
struct MuseMoeP1 {
  static void run(const tvm::ffi::TensorView x, const tvm::ffi::TensorView topk_ids, const tvm::ffi::TensorView w13,
                  const tvm::ffi::TensorView s13, const tvm::ffi::TensorView gs13, const tvm::ffi::TensorView w2,
                  const tvm::ffi::TensorView s2, const tvm::ffi::TensorView gs2, const tvm::ffi::TensorView ws_i32,
                  const tvm::ffi::TensorView xs, const tvm::ffi::TensorView inter, const tvm::ffi::TensorView y,
                  const tvm::ffi::TensorView slot_rows, const tvm::ffi::TensorView safe, int64_t local_start,
                  int64_t ctas) {
    using namespace host;
    auto M_ = SymbolicSize{"M"}, H_ = SymbolicSize{"H"}, K_ = SymbolicSize{"top_k"}, R_ = SymbolicSize{"rows"};
    auto I_ = SymbolicSize{"I"}, E_ = SymbolicSize{"E"}, W_ = SymbolicSize{"ws"}, S_ = SymbolicSize{"slots"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M_, H_}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({M_, K_}).with_dtype<int32_t>().with_device(device).verify(topk_ids);
    TensorMatcher({R_, H_}).with_dtype<bf16_t>().with_device(device).verify(xs);
    TensorMatcher({R_, I_}).with_dtype<bf16_t>().with_device(device).verify(inter);
    TensorMatcher({R_, H_}).with_dtype<bf16_t>().with_device(device).verify(y);
    TensorMatcher({E_}).with_dtype<fp32_t>().with_device(device).verify(gs13);
    TensorMatcher({E_}).with_dtype<fp32_t>().with_device(device).verify(gs2);
    TensorMatcher({W_}).with_dtype<int32_t>().with_device(device).verify(ws_i32);
    TensorMatcher({S_}).with_dtype<int32_t>().with_device(device).verify(slot_rows);
    const int M = static_cast<int>(M_.unwrap()), H = static_cast<int>(H_.unwrap()), I = static_cast<int>(I_.unwrap());
    const int topk = static_cast<int>(K_.unwrap());
    const int64_t R = R_.unwrap(), slots = static_cast<int64_t>(M) * topk, cap = slots;
    RuntimeCheck(E_.unwrap() == kE, "muse moe p1: built for ", kE, " local experts");
    RuntimeCheck(topk >= 1 && topk <= 16 && M >= 1, "muse moe p1: top_k in [1, 16]");
    RuntimeCheck(H % 256 == 0 && I % 128 == 0, "muse moe p1: H % 256 and I % 128 (K slabs, 2 sub-tiles per item)");
    RuntimeCheck(S_.unwrap() == slots, "muse moe p1: slot_rows must be [M * top_k]");
    RuntimeCheck(R >= slots + static_cast<int64_t>(kE) * kBM, "muse moe p1: row buffers smaller than M*top_k + E*BM");
    RuntimeCheck(W_.unwrap() >= 2 * kE + 1 + kE * cap + 4 + 2 * kE + 1, "muse moe p1: int32 workspace too small");
    RuntimeCheck(w13.numel() * w13.dtype().bits / 8 == static_cast<int64_t>(kE) * H * 2 * I / 2, "w13 size");
    RuntimeCheck(w2.numel() * w2.dtype().bits / 8 == static_cast<int64_t>(kE) * I * H / 2, "w2 size");
    RuntimeCheck(s13.numel() == static_cast<int64_t>(kE) * (H / 16) * 2 * I && s2.numel() == static_cast<int64_t>(kE) * (I / 16) * H,
                 "scale sizes");
    Params p{};
    auto* ws = static_cast<int32_t*>(ws_i32.data_ptr());
    p.topk_ids = static_cast<const int32_t*>(topk_ids.data_ptr());
    p.M = M, p.top_k = topk, p.local_start = static_cast<int>(local_start), p.cap = static_cast<int>(cap);
    p.cnt = ws, p.blk_off = ws + kE, p.lst = ws + 2 * kE + 1;
    p.next = p.lst + kE * cap, p.sblk = p.next + 4, p.sorder = p.sblk + kE + 1, p.slot = 0;
    p.slot_rows = static_cast<int32_t*>(slot_rows.data_ptr());
    p.safe = static_cast<int*>(safe.data_ptr()), p.pred = 0, p.force = 0;
    p.x = static_cast<const __nv_bfloat16*>(x.data_ptr());
    p.xs = static_cast<__nv_bfloat16*>(xs.data_ptr());
    p.inter = static_cast<__nv_bfloat16*>(inter.data_ptr());
    p.y = static_cast<__nv_bfloat16*>(y.data_ptr());
    p.w13 = static_cast<const uint32_t*>(w13.data_ptr()), p.s13 = static_cast<const uint8_t*>(s13.data_ptr());
    p.gs13 = static_cast<const float*>(gs13.data_ptr());
    p.w2 = static_cast<const uint32_t*>(w2.data_ptr()), p.s2 = static_cast<const uint8_t*>(s2.data_ptr());
    p.gs2 = static_cast<const float*>(gs2.data_ptr());
    p.H = H, p.I = I;
    const auto dev = device.unwrap();
    int sms = 0;
    RuntimeDeviceCheck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev.device_id));
    const bool w0 = ctas > 0 && (ctas & (1 << 30)), force = ctas > 0 && (ctas & (1 << 29)),
               force2 = ctas > 0 && (ctas & (1 << 28));
    if (ctas > 0) ctas &= ~int64_t(63 << 25);
    if (ctas > 0 && ctas < sms) sms = static_cast<int>(ctas);
    static const bool attrs_set = [] {
      RuntimeDeviceCheck(cudaFuncSetAttribute(gemm_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
      RuntimeDeviceCheck(cudaFuncSetAttribute(gemm_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
      RuntimeDeviceCheck(cudaFuncSetAttribute(gemm_kernel<true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
      RuntimeDeviceCheck(cudaFuncSetAttribute(gemm_kernel<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
      return true;
    }();
    (void)attrs_set;
    LaunchKernel(dim3(1), 1024, dev)(route_plan_kernel, p);
    if (!w0) {
      p.force = force, p.slot = 0;
      LaunchKernel(dim3(sms), kThreads, dev, kSmem)(gemm_kernel<true>, p);
      p.force = force || force2, p.slot = 1;
      LaunchKernel(dim3(sms), kThreads, dev, kSmem)(gemm_kernel<false>, p);
      p.force = 0, p.pred = 1;
    }
    p.slot = 2;
    LaunchKernel(dim3(sms), kThreads, dev, kSmem)(gemm_kernel<true, false>, p);
    p.slot = 3;
    LaunchKernel(dim3(sms), kThreads, dev, kSmem)(gemm_kernel<false, false>, p);
  }
};
}
