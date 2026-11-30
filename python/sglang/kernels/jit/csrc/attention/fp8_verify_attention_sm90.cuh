#pragma once
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.cuh>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>
namespace sglang::fp8_verify_sm90 {
constexpr int kQLen = 8;
constexpr int kGroup = 8;
constexpr int kRows = kQLen * kGroup;
constexpr int kHeadDim = 64;
constexpr int kKeys = 128;
constexpr int kStages = 5;
constexpr int kRowBytes = 2 * kHeadDim;
constexpr int kTileBytes = kKeys * kRowBytes;
constexpr int kStepBytes = 2 * kTileBytes;
constexpr int kVtBytes = kHeadDim * kKeys;
constexpr int kQBytes = kRows * kRowBytes;
constexpr int kMaxSegments = 1024;
constexpr int kThreads = 384;
constexpr int kOffVt = kStages * kStepBytes;
constexpr int kOffQ = kOffVt + 4 * kVtBytes;
constexpr int kOffBar = kOffQ + kQBytes;
constexpr int kOffSeg = kOffBar + 2 * kStages * 8;
constexpr int kOffSegKey = kOffSeg + (kMaxSegments + 1) * 4;
constexpr int kOffSegN = kOffSegKey + kMaxSegments * 4;
constexpr int kSmemBytes = kOffSegN + kMaxSegments * 4 + 1024;
constexpr int kTurnBarrier = 3;
constexpr int kAhead = 4;
static_assert(kVtBytes % 1024 == 0 && kOffVt % 1024 == 0 && kOffQ % 1024 == 0, "swizzled tiles need 1 KB alignment");
static_assert(kSmemBytes <= 232448, "shared-memory budget");
struct Params {
  const __nv_bfloat16* q;
  const uint8_t* k_cache;
  const uint8_t* v_cache;
  const int32_t* page_table;
  const int32_t* cache_seqlens;
  __nv_bfloat16* out;
  float* ws_o;
  float* ws_lse;
  int32_t* ws_seg;
  int64_t kv_slot_stride;
  int64_t q_token_stride;
  int64_t out_token_stride;
  int batch;
  int head_pairs;
  int page_table_stride;
  int page_shift;
  int window_left;
  float scale_log2;
  int q_e4m3;
};
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count));
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, 10000000;\n"
      " @p bra DONE_%=;\n bra WAIT_%=;\n DONE_%=:\n}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp_async_arrive(uint32_t bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void named_barrier_sync(int id, int threads) {
  asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(threads) : "memory");
}
__device__ __forceinline__ void named_barrier_arrive(int id, int threads) {
  asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(threads) : "memory");
}
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_wait_all() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ uint32_t e4m3x2(float lo, float hi) {
  uint16_t d;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(d) : "f"(hi), "f"(lo));
  return d;
}
template <typename T>
__device__ __forceinline__ void keep(T& r) {
  asm volatile("" : "+r"(r)::"memory");
}
__device__ __forceinline__ void keep(float& r) { asm volatile("" : "+f"(r)::"memory"); }
__device__ __forceinline__ uint64_t desc(uint32_t smem_addr) {
  uint64_t d;
  asm volatile("mov.b64 %0, {%1, %2};\n" : "=l"(d) : "r"((smem_addr >> 4) | 0x10000u), "r"(0x40000040u));
  return d;
}
__device__ __forceinline__ void wgmma_qk(float (&d)[64], uint64_t da, uint64_t db, int accumulate) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,"
      "%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,"
      "%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
        "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),
        "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
        "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]),
        "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]),
        "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]),
        "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]),
        "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(da), "l"(db), "r"(accumulate));
}
__device__ __forceinline__ void wgmma_pv(float (&o)[32], const uint32_t (&a)[4], uint64_t db) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,"
      "%29,%30,%31}, {%32,%33,%34,%35}, %36, 1, 1, 1;\n"
      : "+f"(o[0]), "+f"(o[1]), "+f"(o[2]), "+f"(o[3]), "+f"(o[4]), "+f"(o[5]), "+f"(o[6]), "+f"(o[7]), "+f"(o[8]),
        "+f"(o[9]), "+f"(o[10]), "+f"(o[11]), "+f"(o[12]), "+f"(o[13]), "+f"(o[14]), "+f"(o[15]), "+f"(o[16]),
        "+f"(o[17]), "+f"(o[18]), "+f"(o[19]), "+f"(o[20]), "+f"(o[21]), "+f"(o[22]), "+f"(o[23]), "+f"(o[24]),
        "+f"(o[25]), "+f"(o[26]), "+f"(o[27]), "+f"(o[28]), "+f"(o[29]), "+f"(o[30]), "+f"(o[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
__device__ __forceinline__ void request_keys(const Params& p, int r, int& lo, int& n) {
  n = p.cache_seqlens[r];
  lo = p.window_left >= 0 ? max(0, n - kQLen - p.window_left) : 0;
}
__device__ __forceinline__ int cta_first_step(int c, int total, int ctas) {
  return (int)floor((double)c * (double)total / (double)ctas);
}
__device__ void segment_prefix(const Params& p, int32_t* seg, int32_t* seg_key0, int32_t* seg_n, int nseg) {
  const int tid = threadIdx.x;
  if (tid < 32) {
    const int per = (nseg + 31) / 32, first = tid * per, last = min(nseg, first + per);
    int run = 0;
    for (int s = first; s < last; ++s) {
      int lo, n;
      request_keys(p, s / p.head_pairs, lo, n);
      const int steps = n > lo ? (n - lo + kKeys - 1) / kKeys : 0;
      seg[s + 1] = steps;
      seg_key0[s] = lo;
      seg_n[s] = n;
      run += steps;
    }
    int incl = run;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int t = __shfl_up_sync(0xffffffffu, incl, o);
      if (tid >= o) incl += t;
    }
    int base = incl - run;
    if (tid == 0) seg[0] = 0;
    for (int s = first; s < last; ++s) {
      base += seg[s + 1];
      seg[s + 1] = base;
    }
  }
}
__global__ void __launch_bounds__(kThreads, 1) fp8_verify_attention_kernel(const __grid_constant__ Params p) {
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  const uint32_t ring = smem_u32(smem);
  const uint32_t bar_full = ring + kOffBar, bar_empty = bar_full + kStages * 8;
  int32_t* seg = reinterpret_cast<int32_t*>(smem + kOffSeg);
  int32_t* seg_key0 = reinterpret_cast<int32_t*>(smem + kOffSegKey);
  int32_t* seg_n = reinterpret_cast<int32_t*>(smem + kOffSegN);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nseg = p.batch * p.head_pairs;
  if (tid == 32) {
    for (int s = 0; s < kStages; ++s) {
      mbar_init(bar_full + 8 * s, 128);
      mbar_init(bar_empty + 8 * s, 8);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  segment_prefix(p, seg, seg_key0, seg_n, nseg);
  __syncthreads();
  const int total = seg[nseg];
  if (blockIdx.x == 0)
    for (int s = tid; s <= nseg; s += kThreads) p.ws_seg[s] = seg[s];
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  const int s_begin = (int)cta_first_step(blockIdx.x, total, gridDim.x);
  const int s_end = (int)cta_first_step(blockIdx.x + 1, total, gridDim.x);
  if (s_begin >= s_end) return;
  const int role = __shfl_sync(0xffffffffu, tid / 128, 0);
  if (role == 0) {
    const int chunk = tid & 7, kg = tid >> 3;
    const int pmask = (1 << p.page_shift) - 1;
    const uint32_t swz = (uint32_t)((chunk ^ (kg & 7)) << 4);
    struct Cursor {
      int seg = -1, end = 0, pos = 0, n = 0;
      const int32_t* pt = nullptr;
      int64_t head_off = 0;
    };
    auto advance = [&](Cursor& c, int s) {
      if (s >= c.end) {
        do ++c.seg; while (seg[c.seg + 1] <= s);
        c.end = seg[c.seg + 1];
        const int r = c.seg / p.head_pairs;
        c.pt = p.page_table + (int64_t)r * p.page_table_stride;
        c.n = seg_n[c.seg];
        c.pos = seg_key0[c.seg] + (s - seg[c.seg]) * kKeys + kg;
        c.head_off = (int64_t)(c.seg - r * p.head_pairs) * kRowBytes + chunk * 16;
      } else {
        c.pos += kKeys;
      }
    };
    auto load_entries = [&](const Cursor& c, int (&ent)[8]) {
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const int pos = c.pos + 16 * u;
        ent[u] = pos < c.n ? __ldg(c.pt + (pos >> p.page_shift)) : 0;
      }
    };
    Cursor ci, cl;
    int entry[kAhead][8];
#pragma unroll
    for (int d = 0; d < kAhead; ++d) {
      if (s_begin + d < s_end) {
        advance(cl, s_begin + d);
        load_entries(cl, entry[d]);
      }
    }
    for (int s0 = s_begin; s0 < s_end; s0 += kAhead) {
#pragma unroll
      for (int d = 0; d < kAhead; ++d) {
        const int s = s0 + d;
        if (s >= s_end) break;
        advance(ci, s);
        int ent[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) ent[u] = entry[d][u];
        if (s + kAhead < s_end) {
          advance(cl, s + kAhead);
          load_entries(cl, entry[d]);
        }
        const int ls = s - s_begin, stage = ls % kStages;
        const uint32_t dst = ring + stage * kStepBytes + kg * kRowBytes + swz;
        const uint8_t* kbase = p.k_cache + ci.head_off;
        const uint8_t* vbase = p.v_cache + ci.head_off;
        mbar_wait(bar_empty + 8 * stage, ((ls / kStages) & 1) ^ 1);
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          const int pos = ci.pos + 16 * u;
          const bool valid = pos < ci.n;
          const uint32_t slot = valid ? ((uint32_t)ent[u] << p.page_shift) | (uint32_t)(pos & pmask) : 0u;
          const int64_t off = (int64_t)slot * p.kv_slot_stride;
          cp_async16(dst + 16 * u * kRowBytes, kbase + off, valid);
          cp_async16(dst + 16 * u * kRowBytes + kTileBytes, vbase + off, valid);
        }
        cp_async_arrive(bar_full + 8 * stage);
      }
    }
    return;
  }
  const int h = role - 1, ww = warp & 3, wtid = tid & 127;
  const int g8 = lane >> 2, q4 = lane & 3;
  const int bar_id = 1 + h;
  const uint32_t q_tile = ring + kOffQ;
  const uint32_t vt = ring + kOffVt + 2 * h * kVtBytes;
  const uint32_t vt_store = vt + (16 * ww + 8 * ((lane >> 3) & 1) + (lane & 7)) * kKeys + ((((lane >> 4) & 1) ^ (lane & 7)) << 4);
  const uint32_t v_load = ring + kTileBytes + lane * kRowBytes + (((4 * h + ww) ^ (lane & 7)) << 4);
  float o[32], lsum[2], S[64];
  uint32_t pa[4][4];
  if (h == 1) named_barrier_arrive(kTurnBarrier, 256);
  int cur = 0;
  int ls = 0;
  for (int s = s_begin; s < s_end;) {
    while (seg[cur + 1] <= s) ++cur;
    const int seg_lo = seg[cur], seg_hi = seg[cur + 1];
    const int run_end = min(seg_hi, s_end);
    const int r = cur / p.head_pairs, hp = cur - r * p.head_pairs;
    const int lo = seg_key0[cur], n = seg_n[cur];
    const int kv_head = 2 * hp + h;
    named_barrier_sync(bar_id, 128);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int task = wtid + 128 * i, row = task >> 3, part = task & 7;
      const int64_t off =
          (int64_t)(r * kQLen + (row >> 3)) * p.q_token_stride + (kv_head * kGroup + (row & 7)) * kHeadDim + part * 8;
      uint2 w;
      if (p.q_e4m3) {
        w = __ldg(reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(p.q) + off));
      } else {
        const uint4 u = __ldg(reinterpret_cast<const uint4*>(p.q + off));
        const __nv_bfloat162* e = reinterpret_cast<const __nv_bfloat162*>(&u);
        float2 f0 = __bfloat1622float2(e[0]), f1 = __bfloat1622float2(e[1]), f2 = __bfloat1622float2(e[2]),
               f3 = __bfloat1622float2(e[3]);
        w.x = e4m3x2(f0.x, f0.y) | (e4m3x2(f1.x, f1.y) << 16);
        w.y = e4m3x2(f2.x, f2.y) | (e4m3x2(f3.x, f3.y) << 16);
      }
      const int chunk = 4 * h + (part >> 1);
      *reinterpret_cast<uint2*>(smem + kOffQ + row * kRowBytes + ((chunk ^ (row & 7)) << 4) + (part & 1) * 8) = w;
    }
    fence_proxy_async();
    named_barrier_sync(bar_id, 128);
    float m[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int i = 0; i < 32; ++i) o[i] = 0.f;
    lsum[0] = lsum[1] = 0.f;
    const uint64_t dq0 = desc(q_tile + h * kHeadDim), dq1 = desc(q_tile + h * kHeadDim + 32);
    auto step = [&](int k, auto first_tag) {
      constexpr bool kFirst = decltype(first_tag)::value;
      const int stage = ls % kStages;
      const uint32_t ktile = ring + stage * kStepBytes;
      const int k0 = lo + (k - seg_lo) * kKeys;
      mbar_wait(bar_full + 8 * stage, (ls / kStages) & 1);
      if constexpr (!kFirst) named_barrier_sync(bar_id, 128);
#pragma unroll
      for (int i = 0; i < 64; ++i) keep(S[i]);
      wgmma_fence();
      wgmma_qk(S, dq0, desc(ktile + h * kHeadDim), 0);
      wgmma_qk(S, dq1, desc(ktile + h * kHeadDim + 32), 1);
      if constexpr (!kFirst) {
        const uint64_t dv = desc(vt + ((ls - 1) & 1) * kVtBytes);
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) wgmma_pv(o, pa[kk], dv + 2 * kk);
      }
      wgmma_commit();
      wgmma_wait_all();
#pragma unroll
      for (int i = 0; i < 64; ++i) keep(S[i]);
#pragma unroll
      for (int i = 0; i < 32; ++i) keep(o[i]);
      {
        const uint32_t vts = vt_store + (ls & 1) * kVtBytes;
#pragma unroll
        for (int t = 0; t < 2; ++t) {
          const uint32_t la = v_load + stage * kStepBytes + t * (kTileBytes / 2);
          uint32_t x[8];
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3])
                       : "r"(la));
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(x[4]), "=r"(x[5]), "=r"(x[6]), "=r"(x[7])
                       : "r"(la + 4096));
          const uint32_t sa = vts ^ ((uint32_t)t << 6);
#pragma unroll
          for (int c = 0; c < 2; ++c)
            asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" ::"r"(sa ^ (c << 5)),
                         "r"(__byte_perm(x[4 * c], x[4 * c + 1], 0x6420)), "r"(__byte_perm(x[4 * c], x[4 * c + 1], 0x7531)),
                         "r"(__byte_perm(x[4 * c + 2], x[4 * c + 3], 0x6420)), "r"(__byte_perm(x[4 * c + 2], x[4 * c + 3], 0x7531))
                         : "memory");
        }
        fence_proxy_async();
        __syncwarp();
        if (lane == 0) mbar_arrive(bar_empty + 8 * stage);
      }
      const bool tail = k0 + kKeys > n - kQLen;
      const bool head = p.window_left >= 0 && k0 < n - 1 - p.window_left;
      if (tail || head) {
#pragma unroll
        for (int j = 0; j < 16; ++j)
#pragma unroll
          for (int e = 0; e < 2; ++e)
#pragma unroll
            for (int c = 0; c < 2; ++c) {
              const int key = k0 + 8 * j + 2 * q4 + c, qpos = n - kQLen + 2 * ww + e;
              if (key > qpos || (p.window_left >= 0 && key < qpos - p.window_left)) S[4 * j + 2 * e + c] = -INFINITY;
            }
      }
      named_barrier_sync(kTurnBarrier + h, 256);
      float mx[2];
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        float t4[4];
#pragma unroll
        for (int t = 0; t < 4; ++t) t4[t] = fmaxf(S[4 * t + 2 * e], S[4 * t + 2 * e + 1]);
#pragma unroll
        for (int j = 4; j < 16; ++j) t4[j & 3] = fmaxf(t4[j & 3], fmaxf(S[4 * j + 2 * e], S[4 * j + 2 * e + 1]));
        mx[e] = fmaxf(fmaxf(t4[0], t4[1]), fmaxf(t4[2], t4[3]));
      }
#pragma unroll
      for (int e = 0; e < 2; ++e) mx[e] = fmaxf(mx[e], __shfl_xor_sync(0xffffffffu, mx[e], 1));
#pragma unroll
      for (int e = 0; e < 2; ++e) mx[e] = fmaxf(mx[e], __shfl_xor_sync(0xffffffffu, mx[e], 2));
      float alpha[2], base[2];
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const float m_new = fmaxf(m[e], mx[e] * p.scale_log2);
        const float m_use = m_new == -INFINITY ? 0.f : m_new;
        alpha[e] = ex2(m[e] - m_use);
        base[e] = m_use - 8.f;
        m[e] = m_new;
      }
      if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
          for (int i = 0; i < 4; ++i) o[4 * j + i] *= alpha[i >> 1];
      }
      float rs[2][2] = {{0.f, 0.f}, {0.f, 0.f}};
      uint32_t code[2][16];
#pragma unroll
      for (int j = 0; j < 16; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const float p0 = ex2(fmaf(S[4 * j + 2 * e], p.scale_log2, -base[e]));
          const float p1 = ex2(fmaf(S[4 * j + 2 * e + 1], p.scale_log2, -base[e]));
          rs[e][j & 1] += p0 + p1;
          code[e][j] = e4m3x2(p0, p1);
        }
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        lsum[e] = lsum[e] * alpha[e] + (rs[e][0] + rs[e][1]);
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          pa[kk][e] = code[e][4 * kk] | (code[e][4 * kk + 1] << 16);
          pa[kk][2 + e] = code[e][4 * kk + 2] | (code[e][4 * kk + 3] << 16);
        }
      }
      if (h == 0 || ls != s_end - s_begin - 1) named_barrier_arrive(kTurnBarrier + (h ^ 1), 256);
    };
    step(s, std::true_type{});
    ++ls;
    for (int k = s + 1; k < run_end; ++k, ++ls) step(k, std::false_type{});
    named_barrier_sync(bar_id, 128);
#pragma unroll
    for (int i = 0; i < 32; ++i) keep(o[i]);
    wgmma_fence();
    {
      const uint64_t dv = desc(vt + ((ls - 1) & 1) * kVtBytes);
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) wgmma_pv(o, pa[kk], dv + 2 * kk);
    }
    wgmma_commit();
    wgmma_wait_all();
#pragma unroll
    for (int i = 0; i < 32; ++i) keep(o[i]);
    const bool split = seg_lo < s_begin || seg_hi > s_end;
    const int slot = s == s_begin ? 0 : 1;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int row = 16 * ww + g8 + 8 * e;
      float l = lsum[e];
      l += __shfl_xor_sync(0xffffffffu, l, 1);
      l += __shfl_xor_sync(0xffffffffu, l, 2);
      const float inv = l > 0.f ? 1.f / l : 0.f;
      if (!split) {
        __nv_bfloat16* dst = p.out + (int64_t)(r * kQLen + (row >> 3)) * p.out_token_stride + (kv_head * kGroup + (row & 7)) * kHeadDim + 4 * q4;
#pragma unroll
        for (int jp = 0; jp < 4; ++jp) {
          const __nv_bfloat162 lo2 = __floats2bfloat162_rn(o[8 * jp + 2 * e] * inv, o[8 * jp + 4 + 2 * e] * inv);
          const __nv_bfloat162 hi2 = __floats2bfloat162_rn(o[8 * jp + 2 * e + 1] * inv, o[8 * jp + 4 + 2 * e + 1] * inv);
          uint2 w;
          w.x = *reinterpret_cast<const uint32_t*>(&lo2);
          w.y = *reinterpret_cast<const uint32_t*>(&hi2);
          *reinterpret_cast<uint2*>(dst + 16 * jp) = w;
        }
      } else {
        const int64_t prow = ((int64_t)(blockIdx.x * 2 + slot) * 2 + h) * kRows + row;
        float* dst = p.ws_o + prow * kHeadDim + 4 * q4;
#pragma unroll
        for (int jp = 0; jp < 4; ++jp)
          *reinterpret_cast<float4*>(dst + 16 * jp) =
              make_float4(o[8 * jp + 2 * e] * inv, o[8 * jp + 4 + 2 * e] * inv, o[8 * jp + 2 * e + 1] * inv, o[8 * jp + 4 + 2 * e + 1] * inv);
        if (q4 == 0) {
          const float m_use = m[e] == -INFINITY ? 0.f : m[e];
          p.ws_lse[prow] = l > 0.f ? __log2f(l) + m_use - 8.f : -INFINITY;
        }
      }
    }
    s = run_end;
  }
}
constexpr int kMaxCtas = 256;
template <int R>
__global__ void __launch_bounds__(256) fp8_verify_combine_kernel(const __grid_constant__ Params p, int num_ctas) {
  static_assert(R == 1 || R == 2 || R == 4 || R == 8, "one warp per row for the max and sum");
  constexpr int kGroups = 16 / R, kBlocks = kRows / R;
  __shared__ int64_t base[kMaxCtas];
  __shared__ float weight[kMaxCtas][R];
  __shared__ float row_sum[R];
  __shared__ float4 red[R][kGroups][16];
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  const int nseg = p.batch * p.head_pairs;
  const int sg = blockIdx.x / (2 * kBlocks), h = (blockIdx.x / kBlocks) & 1, row0 = (blockIdx.x % kBlocks) * R;
  const int total = p.ws_seg[nseg], first = p.ws_seg[sg], last = p.ws_seg[sg + 1];
  if (last <= first) return;
  const int G = num_ctas;
  const int c_lo = (int)floor(((double)(first + 1) * G - 1.0) / total), c_hi = (int)floor(((double)last * G - 1.0) / total);
  if (c_lo == c_hi) return;
  const int np = c_hi - c_lo + 1, tid = threadIdx.x;
  for (int t = tid; t < np; t += blockDim.x) {
    const int c = c_lo + t;
    const int st = cta_first_step(c, total, G), en = cta_first_step(c + 1, total, G);
    const int slot = (c == c_lo && st < first) ? 1 : 0;
    const int64_t b = st < en ? ((int64_t)(c * 2 + slot) * 2 + h) * kRows + row0 : -1;
    base[t] = b;
#pragma unroll
    for (int e = 0; e < R; ++e) weight[t][e] = b >= 0 ? p.ws_lse[b + e] : -INFINITY;
  }
  __syncthreads();
  const int warp = tid >> 5, lane = tid & 31;
  if (warp < R) {
    float mx = -INFINITY;
    for (int t = lane; t < np; t += 32) mx = fmaxf(mx, weight[t][warp]);
#pragma unroll
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    float sum = 0.f;
    for (int t = lane; t < np; t += 32) {
      const float w = mx == -INFINITY ? 0.f : exp2f(weight[t][warp] - mx);
      weight[t][warp] = w;
      sum += w;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) row_sum[warp] = sum;
  }
  __syncthreads();
  const int e = tid / (16 * kGroups), grp = (tid >> 4) % kGroups, dq = tid & 15;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 4
  for (int t = grp; t < np; t += kGroups) {
    const int64_t b = base[t];
    if (b < 0) continue;
    const float w = weight[t][e];
    const float4 v = __ldcg(reinterpret_cast<const float4*>(p.ws_o + (b + e) * kHeadDim) + dq);
    acc.x = fmaf(w, v.x, acc.x);
    acc.y = fmaf(w, v.y, acc.y);
    acc.z = fmaf(w, v.z, acc.z);
    acc.w = fmaf(w, v.w, acc.w);
  }
  red[e][grp][dq] = acc;
  __syncthreads();
  if (grp == 0) {
    float4 sum = red[e][0][dq];
#pragma unroll
    for (int g = 1; g < kGroups; ++g) {
      const float4 v = red[e][g][dq];
      sum.x += v.x;
      sum.y += v.y;
      sum.z += v.z;
      sum.w += v.w;
    }
    const float inv = row_sum[e] > 0.f ? 1.f / row_sum[e] : 0.f;
    const int row = row0 + e;
    const int r = sg / p.head_pairs, kv_head = 2 * (sg - r * p.head_pairs) + h;
    __nv_bfloat16* dst = p.out + (int64_t)(r * kQLen + (row >> 3)) * p.out_token_stride + (kv_head * kGroup + (row & 7)) * kHeadDim + 4 * dq;
    const __nv_bfloat162 lo2 = __floats2bfloat162_rn(sum.x * inv, sum.y * inv), hi2 = __floats2bfloat162_rn(sum.z * inv, sum.w * inv);
    uint2 w;
    w.x = *reinterpret_cast<const uint32_t*>(&lo2);
    w.y = *reinterpret_cast<const uint32_t*>(&hi2);
    *reinterpret_cast<uint2*>(dst) = w;
  }
}
inline void run(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView k_cache,
    tvm::ffi::TensorView v_cache,
    tvm::ffi::TensorView page_table,
    tvm::ffi::TensorView cache_seqlens,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView ws_o,
    tvm::ffi::TensorView ws_lse,
    tvm::ffi::TensorView ws_seg,
    int64_t page_size,
    int64_t window_left,
    double softmax_scale,
    int64_t num_ctas) {
  using namespace host;
  RuntimeCheck(q.dim() == 3 && q.size(2) == kHeadDim && q.stride(2) == 1 && q.stride(1) == kHeadDim, "q must be [tokens, heads, 64], head-contiguous");
  RuntimeCheck(q.dtype() == DLDataType{DLDataTypeCode::kDLBfloat, 16, 1} ||
                   q.dtype() == DLDataType{DLDataTypeCode::kDLFloat8_e4m3fn, 8, 1},
               "q must be BF16 or E4M3");
  RuntimeCheck(out.dim() == 3 && out.size(0) == q.size(0) && out.size(1) == q.size(1) && out.stride(2) == 1 && out.stride(1) == kHeadDim, "out must match q");
  const int64_t batch = cache_seqlens.size(0);
  const int64_t kv_heads = q.size(1) / kGroup;
  RuntimeCheck(q.size(0) == batch * kQLen && q.size(1) == kv_heads * kGroup && kv_heads % 2 == 0, "q must be [batch * 8, 8 * kv_heads] with even kv_heads");
  RuntimeCheck(batch * (kv_heads / 2) <= kMaxSegments, "too many requests");
  RuntimeCheck(num_ctas > 0 && num_ctas <= kMaxCtas, "num_ctas out of range");
  RuntimeCheck(k_cache.stride(-1) == 1 && v_cache.stride(-1) == 1 && k_cache.stride(-2) == kHeadDim && k_cache.size(-2) == kv_heads, "kv cache must be [..., kv_heads, 64] contiguous rows");
  RuntimeCheck(page_table.stride(1) == 1 && page_table.size(0) >= batch, "page table rows must be contiguous");
  RuntimeCheck(page_size > 0 && (page_size & (page_size - 1)) == 0, "page size must be a power of two");
  int page_shift = 0;
  while ((int64_t(1) << page_shift) < page_size) ++page_shift;
  RuntimeCheck(ws_o.size(0) >= num_ctas * 2 * 2 * kRows * kHeadDim && ws_lse.size(0) >= num_ctas * 2 * 2 * kRows && ws_seg.size(0) >= batch * (kv_heads / 2) + 1, "workspace too small");
  Params p{};
  p.q = static_cast<const __nv_bfloat16*>(q.data_ptr());
  p.k_cache = static_cast<const uint8_t*>(k_cache.data_ptr());
  p.v_cache = static_cast<const uint8_t*>(v_cache.data_ptr());
  p.page_table = static_cast<const int32_t*>(page_table.data_ptr());
  p.cache_seqlens = static_cast<const int32_t*>(cache_seqlens.data_ptr());
  p.out = static_cast<__nv_bfloat16*>(out.data_ptr());
  p.ws_o = static_cast<float*>(ws_o.data_ptr());
  p.ws_lse = static_cast<float*>(ws_lse.data_ptr());
  p.ws_seg = static_cast<int32_t*>(ws_seg.data_ptr());
  p.kv_slot_stride = k_cache.stride(-3);
  p.q_token_stride = q.stride(0);
  p.out_token_stride = out.stride(0);
  p.batch = static_cast<int>(batch);
  p.head_pairs = static_cast<int>(kv_heads / 2);
  p.page_table_stride = static_cast<int>(page_table.stride(0));
  p.page_shift = page_shift;
  p.window_left = static_cast<int>(window_left);
  p.scale_log2 = static_cast<float>(softmax_scale * 1.4426950408889634);
  p.q_e4m3 = q.dtype() == DLDataType{DLDataTypeCode::kDLFloat8_e4m3fn, 8, 1} ? 1 : 0;
  RuntimeCheck(v_cache.stride(-3) == p.kv_slot_stride, "k and v caches must share a layout");
  const auto device = q.device();
  RuntimeDeviceCheck(cudaFuncSetAttribute(fp8_verify_attention_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
  LaunchKernel(dim3(static_cast<unsigned>(num_ctas)), dim3(kThreads), device, kSmemBytes)
      .enable_pdl(true)(fp8_verify_attention_kernel, p);
  const int64_t heads = batch * (kv_heads / 2) * 2;
  const int rows = (heads == 2 && num_ctas > 64) ? 1 : (heads == 32 ? 4 : (heads * (kRows / 8) >= num_ctas ? 8 : heads * (kRows / 4) >= num_ctas ? 4 : 2));
  auto combine = rows == 8 ? fp8_verify_combine_kernel<8> : rows == 4 ? fp8_verify_combine_kernel<4> : rows == 2 ? fp8_verify_combine_kernel<2> : fp8_verify_combine_kernel<1>;
  LaunchKernel(dim3(static_cast<unsigned>(heads * (kRows / rows))), dim3(256), device)
      .enable_pdl(true)(combine, p, static_cast<int>(num_ctas));
}
}
