// Decode-size routed-expert MoE for Muse Spark on SM90, reading Humming's repacked NVFP4 weights in place.
//
// One launch runs a whole layer's routed experts for small batches (up to 2048 local slots): routing,
// gate/up GEMM with SwiGLU, and the down GEMM. NVFP4 stays NVFP4 (e2m1 codes, e4m3 group-16 scales, one FP32
// global scale per expert), activations stay BF16 and every GEMM accumulates in FP32; e2m1 x e4m3 products are
// exact in BF16, so only the accumulation order differs from Humming's own kernels.
//
// Weight layout (Humming 0.1.12 SM90 repack: WGMMA mini-blocks, interleave mode 3), per expert:
//   weight [K/16][N/64][32 lanes] uint4: lane (g, t)'s word w holds rows 16w+g and 16w+g+8 at k 2t, 2t+1, 2t+8,
//   2t+9 of that 16-k block, so nibbles q and q+4 form the m16n8k16 A register a_q.
//   scale  [K/16][N] e4m3, each 64-row chunk permuted so lane g's 8 bytes are rows g, g+8, ..., g+56.
//
// Work: every CTA builds the routing in shared memory, then claims units from a global counter. Phase A unit =
// (expert, 64 gate + 64 up rows, chunk of up to 8T routed slots), epilogue SwiGLU into `act`; phase B unit =
// (expert, 128 down rows, chunk) into `y`. Phase B units of an expert wait for all of that expert's phase A units.
// Claims are handed out in order, so any unit a CTA waits on is held by a CTA that is already running and never
// waits itself: no co-residency is needed. The last CTA to finish returns the counters to zero, so the launch is
// CUDA-graph safe. Within a unit the 8 warps split K and are reduced in a fixed order: outputs are deterministic.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>

#include <cstdint>

namespace sglang {
namespace muse_spark_dmoe {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kMaxExperts = 32;
constexpr int kMaxSlots = 2048;
// sync[0]: next unit, sync[1]: CTAs done, sync[2 + e]: finished phase A units of local expert e
constexpr int kSyncWords = 2 + kMaxExperts;

struct Params {
  const __nv_bfloat16* __restrict__ x;  // [tokens, hidden]
  const int32_t* __restrict__ ids;      // [slots] local expert id, or < 0 / >= num_experts for another rank
  const uint4* __restrict__ w13;
  const uint2* __restrict__ s13;
  const float* __restrict__ g13;  // [E] FP32 global scale (gate column)
  const uint4* __restrict__ w2;
  const uint2* __restrict__ s2;
  const float* __restrict__ g2;
  __nv_bfloat16* act;  // [slots, inter]
  __nv_bfloat16* y;    // [slots, hidden]
  int* sync;
  unsigned long long* timeline;  // optional, for profiling: [0] entry count, then 6 words per entry
  int timeline_cap;
  int num_slots;
  int top_k;
  int num_experts;
  int hidden;
  int inter;
};

__device__ __forceinline__ uint32_t bmul(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}

__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ unsigned long long global_ns() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// One timeline entry (CTA, unit or ~0 for the CTA itself, three timestamps, tag).
__device__ __forceinline__ void timeline_put(const Params& p, unsigned long long a, unsigned long long b,
                                             unsigned long long c, unsigned long long d, unsigned long long e) {
  const unsigned long long i = atomicAdd(p.timeline, 1ull);
  if (i < static_cast<unsigned long long>(p.timeline_cap)) {
    unsigned long long* q = p.timeline + 8 + 6 * i;
    q[0] = blockIdx.x, q[1] = a, q[2] = b, q[3] = c, q[4] = d, q[5] = e;
  }
}

constexpr uint32_t kMag = 0x01C001C0u;   // e2m1 exponent+mantissa at bf16 bits 6..8 (value x 2^-126)
constexpr uint32_t kSign = 0x80008000u;  // bf16 sign bits

// e2m1 nibbles q and q+4 of v -> bf16x2 bits (value x 2^-126, exact for the subnormal 0.5 too).
template <int Q>
__device__ __forceinline__ uint32_t e2m1_pair(uint32_t v) {
  const uint32_t lo = Q == 0 ? (v << 6) : Q == 1 ? (v << 2) : Q == 2 ? (v >> 2) : (v >> 6);
  const uint32_t sg = Q == 0 ? (v << 12) : Q == 1 ? (v << 8) : Q == 2 ? (v << 4) : v;
  return (lo & kMag) | (sg & kSign);
}

// Exact for every e4m3 scale (zero and subnormal included): 4 bytes -> (b0, b2) and (b1, b3) as bf16x2 x 2^119
// (bit placement gives x 2^-120 exactly, then two exact power-of-two multiplies); products are w x s x 2^-7.
__device__ __forceinline__ void scales4_exact(uint32_t x, uint32_t& p, uint32_t& q) {
  p = bmul(bmul((x << 4) & 0x07F007F0u, 0x7F007F00u), 0x77807780u);
  q = bmul(bmul((x >> 4) & 0x07F007F0u, 0x7F007F00u), 0x77807780u);
}

// Byte J of x replicated into both bf16 halves as s x 2^104 by bit placement alone. For a normal non-negative
// e4m3 scale (0x08 <= byte <= 0x7E, checked when the layer is bound) the bf16 exponent is e + 224 = 0xE0 | e, so
// adding 0x7000 to the placed bits is exact; products are w x s x 2^-22, exact and normal in BF16. The multiplier
// 0x00100010 (place + replicate) keeps the op an IMAD on the FMA pipe.
template <int J>
__device__ __forceinline__ uint32_t scale_normal(uint32_t x) {
  return __byte_perm(x, 0u, 0x4440u + J) * 0x00100010u + 0x70007000u;
}

template <bool kNormalScales>
constexpr float epilogue_factor() {
  return kNormalScales ? 4194304.f : 128.f;  // 2^22 or 2^7
}

// One 16-k block of the 4 16-row words of both 64-row chunks, for T 8-slot tiles.
template <int T, bool kNormalScales>
__device__ __forceinline__ void compute_kb(float (&c)[T][8][4], const uint4 (&w)[2], const uint2 (&s)[2],
                                           const uint32_t (&b0)[T], const uint32_t (&b1)[T]) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    uint32_t slo[4], shi[4];  // scale pairs of rows g (a0, a2) and g + 8 (a1, a3) of each word
    if constexpr (kNormalScales) {
      slo[0] = scale_normal<0>(s[h].x), shi[0] = scale_normal<1>(s[h].x);
      slo[1] = scale_normal<2>(s[h].x), shi[1] = scale_normal<3>(s[h].x);
      slo[2] = scale_normal<0>(s[h].y), shi[2] = scale_normal<1>(s[h].y);
      slo[3] = scale_normal<2>(s[h].y), shi[3] = scale_normal<3>(s[h].y);
    } else {
      uint32_t p01, q01, p23, q23;
      scales4_exact(s[h].x, p01, q01);
      scales4_exact(s[h].y, p23, q23);
      slo[0] = __byte_perm(p01, p01, 0x1010u), shi[0] = __byte_perm(q01, q01, 0x1010u);
      slo[1] = __byte_perm(p01, p01, 0x3232u), shi[1] = __byte_perm(q01, q01, 0x3232u);
      slo[2] = __byte_perm(p23, p23, 0x1010u), shi[2] = __byte_perm(q23, q23, 0x1010u);
      slo[3] = __byte_perm(p23, p23, 0x3232u), shi[3] = __byte_perm(q23, q23, 0x3232u);
    }
#pragma unroll
    for (int ww = 0; ww < 4; ++ww) {
      const uint32_t v = (&w[h].x)[ww];
      const uint32_t a0 = bmul(e2m1_pair<0>(v), slo[ww]), a1 = bmul(e2m1_pair<1>(v), shi[ww]);
      const uint32_t a2 = bmul(e2m1_pair<2>(v), slo[ww]), a3 = bmul(e2m1_pair<3>(v), shi[ww]);
#pragma unroll
      for (int u = 0; u < T; ++u) mma16816(c[u][h * 4 + ww], a0, a1, a2, a3, b0[u], b1[u]);
    }
  }
}

template <int T>
constexpr int red_bytes() {
  return kWarps * T * 8 * 32 * 16;
}

// One unit: rows of 64-row chunks c0 and c1 of expert e over all of K, for routed slots list[base, base + nt).
template <int T, int C, bool kNormalScales, bool kGated>
__device__ __forceinline__ void run_unit(const Params& p, float4* red, const int* list, int base, int nt, int e,
                                         int tile) {
  static_assert(T * 4 <= kWarps, "one reduction slot per warp");
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int N = kGated ? 2 * p.inter : p.hidden;
  const int K = kGated ? p.hidden : p.inter;
  const int KB = K / 16, KBW = KB / kWarps;
  const int c0 = kGated ? tile : 2 * tile;
  const int c1 = kGated ? tile + p.inter / 64 : 2 * tile + 1;
  const size_t wrow = (size_t)N * 8;  // weight bytes per 16-k block
  const size_t srow = (size_t)N;      // scale bytes per 16-k block
  const int kb0 = warp * KBW;
  // byte pointers: one 64-bit add per load (uniform kb * row offsets)
  const char* W = reinterpret_cast<const char*>(kGated ? p.w13 : p.w2) + ((size_t)e * KB + kb0) * wrow + lane * 16;
  const char* SF = reinterpret_cast<const char*>(kGated ? p.s13 : p.s2) + ((size_t)e * KB + kb0) * srow + g * 8;
  const char* wp0 = W + c0 * 512;
  const char* wp1 = W + c1 * 512;
  const char* sp0 = SF + c0 * 64;
  const char* sp1 = SF + c1 * 64;
  const __nv_bfloat16* src = kGated ? p.x : p.act;
  const uint32_t* xr[T];
#pragma unroll
  for (int u = 0; u < T; ++u) {  // slots past nt read a valid row; their columns are never stored
    const int slot = list[base + min(8 * u + g, nt - 1)];
    const int row = kGated ? slot / p.top_k : slot;
    xr[u] = reinterpret_cast<const uint32_t*>(src + (size_t)row * K) + kb0 * 8 + t;
  }

  float c[T][8][4];
#pragma unroll
  for (int u = 0; u < T; ++u)
#pragma unroll
    for (int b = 0; b < 8; ++b) c[u][b][0] = c[u][b][1] = c[u][b][2] = c[u][b][3] = 0.f;

  // Two register buffers of C 16-k blocks, ping-ponged by code position: 2C blocks of loads in flight.
  struct Buf {
    uint4 w[C][2];
    uint2 s[C][2];
    uint32_t b0[C][T], b1[C][T];
  };
  auto fetch = [&](Buf& f, int i0) {
#pragma unroll
    for (int cc = 0; cc < C; ++cc) {
      const int kb = i0 + cc;
      f.w[cc][0] = __ldg(reinterpret_cast<const uint4*>(wp0 + kb * wrow));
      f.w[cc][1] = __ldg(reinterpret_cast<const uint4*>(wp1 + kb * wrow));
      f.s[cc][0] = __ldg(reinterpret_cast<const uint2*>(sp0 + kb * srow));
      f.s[cc][1] = __ldg(reinterpret_cast<const uint2*>(sp1 + kb * srow));
#pragma unroll
      for (int u = 0; u < T; ++u) {
        if constexpr (kGated) {
          f.b0[cc][u] = __ldg(xr[u] + kb * 8);
          f.b1[cc][u] = __ldg(xr[u] + kb * 8 + 4);
        } else {  // written by phase A of this launch: read through L2, not the non-coherent path
          f.b0[cc][u] = __ldcg(xr[u] + kb * 8);
          f.b1[cc][u] = __ldcg(xr[u] + kb * 8 + 4);
        }
      }
    }
  };
  auto compute = [&](const Buf& f) {
#pragma unroll
    for (int cc = 0; cc < C; ++cc) compute_kb<T, kNormalScales>(c, f.w[cc], f.s[cc], f.b0[cc], f.b1[cc]);
  };
  Buf f0, f1;
  fetch(f0, 0);
#pragma unroll 1
  for (int i = 0; i < KBW; i += 2 * C) {
    fetch(f1, i + C);
    compute(f0);
    if (i + 2 * C < KBW) fetch(f0, i + 2 * C);
    compute(f1);
  }

#pragma unroll
  for (int u = 0; u < T; ++u)
#pragma unroll
    for (int b = 0; b < 8; ++b)
      red[(warp * T * 8 + u * 8 + b) * 32 + lane] = make_float4(c[u][b][0], c[u][b][1], c[u][b][2], c[u][b][3]);
  __syncthreads();
  if (warp < T * 4) {
    // Warp s reduces slot (u, ww) = (s / 4, s % 4) over the 8 K warps in a fixed order.
    const int u = warp / 4, ww = warp % 4;
    float r[2][4];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      r[h][0] = r[h][1] = r[h][2] = r[h][3] = 0.f;
#pragma unroll
      for (int q = 0; q < kWarps; ++q) {
        const float4 v = red[(q * T * 8 + u * 8 + h * 4 + ww) * 32 + lane];
        r[h][0] += v.x;
        r[h][1] += v.y;
        r[h][2] += v.z;
        r[h][3] += v.w;
      }
    }
    // the scales carry 2^119 (exact path) or 2^104 (normal-scale path) against the codes' 2^-126
    const float gsc = (kGated ? p.g13[e] : p.g2[e]) * epilogue_factor<kNormalScales>();
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int tk = 8 * u + 2 * t + j;
      if (tk < nt) {
        const int slot = list[base + tk];
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {  // rows g (c0, c1) and g + 8 (c2, c3) of word ww
          const int row = 16 * ww + g + 8 * hh;
          if constexpr (kGated) {
            // GEMM1's BF16 output, then silu_and_mul's FP32 math on it
            const float gt = __bfloat162float(__float2bfloat16_rn(r[0][2 * hh + j] * gsc));
            const float up = __bfloat162float(__float2bfloat16_rn(r[1][2 * hh + j] * gsc));
            const float o = gt / (1.0f + expf(-gt)) * up;  // IEEE expf: stock runs this under fast math
            p.act[(size_t)slot * p.inter + c0 * 64 + row] = __float2bfloat16_rn(o);
          } else {
            p.y[(size_t)slot * p.hidden + c0 * 64 + row] = __float2bfloat16_rn(r[0][2 * hh + j] * gsc);
            p.y[(size_t)slot * p.hidden + c1 * 64 + row] = __float2bfloat16_rn(r[1][2 * hh + j] * gsc);
          }
        }
      }
    }
  }
  if constexpr (kGated) __threadfence();  // act rows before this unit is counted
  __syncthreads();
}

template <int T, int C, bool kNormalScales, int kCtasPerSm>
__global__ void __launch_bounds__(kThreads, kCtasPerSm) decode_moe_kernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(16) float4 red[];
  __shared__ int8_t s_ids[kMaxSlots];
  __shared__ int s_list[kMaxSlots];
  __shared__ int s_cnt[kMaxExperts];
  __shared__ int s_act[kMaxExperts];
  __shared__ int s_nch[kMaxExperts];
  __shared__ int s_ub[2][kMaxExperts + 1];
  __shared__ int s_off[kMaxExperts];         // first s_list entry of each expert
  __shared__ int s_fill[kMaxExperts];        // entries placed so far (sort)
  __shared__ int s_wc[kWarps][kMaxExperts];  // per-warp counts of one sort round
  __shared__ int s_info[4];                  // n_active, units A, units B
  __shared__ int s_next;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int ns = p.num_slots, E = p.num_experts;
  const bool timed = p.timeline != nullptr;
  const unsigned long long t_start = timed ? global_ns() : 0ull;
  const int tiles_a = p.inter / 64, tiles_b = p.hidden / 128;

  if (tid < kMaxExperts) s_cnt[tid] = 0;
  __syncthreads();
  for (int s = tid; s < ns; s += kThreads) {
    const int e = p.ids[s];
    const bool v = static_cast<unsigned>(e) < static_cast<unsigned>(E);
    s_ids[s] = v ? static_cast<int8_t>(e) : static_cast<int8_t>(-1);
    if (v) atomicAdd(&s_cnt[e], 1);
  }
  if (tid == 0) s_next = atomicAdd(&p.sync[0], 1);
  __syncthreads();
  if (warp == 0) {
    const int cnt = lane < E ? s_cnt[lane] : 0;
    const int nch = (cnt + 8 * T - 1) / (8 * T);
    int off = cnt;
#pragma unroll
    for (int sh = 1; sh < 32; sh <<= 1) {
      const int x = __shfl_up_sync(~0u, off, sh);
      if (lane >= sh) off += x;
    }
    s_off[lane] = off - cnt;
    s_fill[lane] = 0;
    const unsigned m = __ballot_sync(~0u, nch > 0);
    const int a = __popc(m & ((1u << lane) - 1u));
    int ua = nch * tiles_a, ub = nch * tiles_b;
#pragma unroll
    for (int sh = 1; sh < 32; sh <<= 1) {
      const int xa = __shfl_up_sync(~0u, ua, sh), xb = __shfl_up_sync(~0u, ub, sh);
      if (lane >= sh) ua += xa, ub += xb;
    }
    if (nch > 0) {
      s_act[a] = lane;
      s_nch[a] = nch;
      s_ub[0][a + 1] = ua;
      s_ub[1][a + 1] = ub;
    }
    if (lane == 0) s_ub[0][0] = s_ub[1][0] = 0;
    if (lane == 31) s_info[0] = __popc(m), s_info[1] = ua, s_info[2] = ub;
  }
  __syncthreads();
  // Every expert's routed slots in slot order, the same in every CTA (units of one expert split its list by
  // position, so all CTAs must agree on it): rounds of 256 slots, ranked within each warp by match_any.
  for (int r0 = 0; r0 < ns; r0 += kThreads) {
    const int s = r0 + tid;
    const int e = s < ns ? s_ids[s] : -1;
    const unsigned m = __match_any_sync(~0u, e);
    s_wc[warp][lane] = 0;
    __syncwarp();
    if (e >= 0 && lane == __ffs(m) - 1) s_wc[warp][e] = __popc(m);
    __syncthreads();
    if (e >= 0) {
      int pos = s_off[e] + s_fill[e] + __popc(m & ((1u << lane) - 1u));
      for (int w2 = 0; w2 < warp; ++w2) pos += s_wc[w2][e];
      s_list[pos] = s;
    }
    __syncthreads();
    if (tid < kMaxExperts) {
      int n = 0;
      for (int w2 = 0; w2 < kWarps; ++w2) n += s_wc[w2][tid];
      s_fill[tid] += n;
    }
    __syncthreads();
  }
  const int n_active = s_info[0], units_a = s_info[1], total = units_a + s_info[2];
  const unsigned long long t_routed = timed ? global_ns() : 0ull;

  while (true) {
    const int u = s_next;
    if (u >= total) break;
    const unsigned long long t_unit = timed ? global_ns() : 0ull;
    int nxt = 0;
    if (tid == 0) nxt = atomicAdd(&p.sync[0], 1);  // the next claim, used after this unit
    const bool phase_b = u >= units_a;
    const int uu = phase_b ? u - units_a : u;
    const int* ub = s_ub[phase_b ? 1 : 0];
    int a = 0;
    while (a + 1 < n_active && ub[a + 1] <= uu) ++a;
    const int e = s_act[a], nch = s_nch[a], local = uu - ub[a];
    const int tile = local / nch, chunk = local % nch;
    const int* list = s_list + s_off[e];
    const int base = chunk * 8 * T, nt = min(8 * T, s_cnt[e] - base);
    if (phase_b) {
      if (tid == 0) {
        const int need = tiles_a * nch;
        while (ld_acquire(&p.sync[2 + e]) < need) __nanosleep(128);
      }
      __syncthreads();
    }
    const unsigned long long t_ready = timed ? global_ns() : 0ull;
    if (phase_b) {
      run_unit<T, C, kNormalScales, false>(p, red, list, base, nt, e, tile);
    } else {
      run_unit<T, C, kNormalScales, true>(p, red, list, base, nt, e, tile);
      if (tid == 0) atomicAdd(&p.sync[2 + e], 1);
    }
    if (timed && tid == 0) timeline_put(p, u, t_unit, t_ready, global_ns(), (e << 16) | nt);
    if (tid == 0) s_next = nxt;
    __syncthreads();
  }

  if (timed && tid == 0) timeline_put(p, ~0ull, t_start, t_routed, global_ns(), total);
  if (tid == 0) {
    __threadfence();
    if (atomicAdd(&p.sync[1], 1) == static_cast<int>(gridDim.x) - 1) {
      for (int i = 0; i < kSyncWords; ++i) p.sync[i] = 0;
      __threadfence();
    }
  }
}

}  // namespace muse_spark_dmoe

/// \brief Runs one MoE layer's routed experts on Humming's repacked NVFP4 tensors (decode-size batches).
/// \tparam T 8-slot tiles per unit pass; C 16-k blocks per register buffer; kNormalScales: all e4m3 scales are
///         normal and non-negative (faster scale path; the exact path takes any scale); kCtasPerSm: occupancy.
/// \param x [tokens, hidden] bf16; ids [slots] int32 local expert ids (-1: another rank);
///        w13 [E, hidden/16, 4*inter] int32, s13 [E, hidden/16, 2*inter] uint8 (e4m3 bits), g13 [E] fp32;
///        w2 [E, inter/16, 2*hidden] int32, s2 [E, inter/16, hidden] uint8, g2 [E] fp32;
///        act [slots, inter] and y [slots, hidden] bf16 outputs (other ranks' slots are not written);
///        sync [>= 34] int32, zero before the first launch (the kernel leaves it zero); grid = SMs x occupancy;
///        timeline: optional int64 profiling buffer.
template <int T, int C, bool kNormalScales, int kCtasPerSm>
void decode_moe_forward(tvm::ffi::TensorView x, tvm::ffi::TensorView ids, tvm::ffi::TensorView w13,
                        tvm::ffi::TensorView s13, tvm::ffi::TensorView g13, tvm::ffi::TensorView w2,
                        tvm::ffi::TensorView s2, tvm::ffi::TensorView g2, tvm::ffi::TensorView act,
                        tvm::ffi::TensorView y, tvm::ffi::TensorView sync, int64_t top_k, int64_t grid,
                        tvm::ffi::Optional<tvm::ffi::TensorView> timeline) {
  using namespace host;
  using namespace muse_spark_dmoe;

  SymbolicSize M{"tokens"}, S{"slots"}, H{"hidden"}, I{"inter"}, E{"experts"};
  SymbolicSize KB1{"hidden_blocks"}, KB2{"inter_blocks"}, W13N{"w13_words"}, W2N{"w2_words"}, N13{"w13_rows"};
  SymbolicSize SW{"sync_words"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();
  TensorMatcher({M, H}).with_dtype<bf16_t>().with_device(device_).verify(x);
  TensorMatcher({S}).with_dtype<int32_t>().with_device(device_).verify(ids);
  TensorMatcher({E, KB1, W13N}).with_dtype<int32_t>().with_device(device_).verify(w13);
  TensorMatcher({E, KB1, N13}).with_dtype<uint8_t>().with_device(device_).verify(s13);
  TensorMatcher({E}).with_dtype<fp32_t>().with_device(device_).verify(g13);
  TensorMatcher({E, KB2, W2N}).with_dtype<int32_t>().with_device(device_).verify(w2);
  TensorMatcher({E, KB2, H}).with_dtype<uint8_t>().with_device(device_).verify(s2);
  TensorMatcher({E}).with_dtype<fp32_t>().with_device(device_).verify(g2);
  TensorMatcher({S, I}).with_dtype<bf16_t>().with_device(device_).verify(act);
  TensorMatcher({S, H}).with_dtype<bf16_t>().with_device(device_).verify(y);
  TensorMatcher({SW}).with_dtype<int32_t>().with_device(device_).verify(sync);

  const int hidden = static_cast<int>(H.unwrap()), inter = static_cast<int>(I.unwrap());
  const int slots = static_cast<int>(S.unwrap()), experts = static_cast<int>(E.unwrap());
  RuntimeCheck(static_cast<int>(KB1.unwrap()) * 16 == hidden, "w13 K blocks do not match hidden");
  RuntimeCheck(static_cast<int>(KB2.unwrap()) * 16 == inter, "w2 K blocks do not match inter");
  RuntimeCheck(static_cast<int>(N13.unwrap()) == 2 * inter && static_cast<int>(W13N.unwrap()) == 4 * inter,
               "w13 must hold gate and up rows");
  RuntimeCheck(static_cast<int>(W2N.unwrap()) == 2 * hidden, "w2 rows must equal hidden");
  RuntimeCheck(hidden % 128 == 0 && inter % 64 == 0, "rows not a multiple of the unit tile");
  constexpr int k_step = 16 * kWarps * 2 * C;
  RuntimeCheck(hidden % k_step == 0 && inter % k_step == 0, "K not a multiple of the warp split");
  RuntimeCheck(experts <= kMaxExperts, "too many local experts");
  RuntimeCheck(slots <= kMaxSlots, "too many routed slots");
  RuntimeCheck(static_cast<int>(SW.unwrap()) >= kSyncWords, "sync buffer too small");
  RuntimeCheck(slots == static_cast<int>(M.unwrap()) * static_cast<int>(top_k), "slots != tokens * top_k");
  if (slots == 0) return;

  const Params params{
      .x = static_cast<const __nv_bfloat16*>(x.data_ptr()),
      .ids = static_cast<const int32_t*>(ids.data_ptr()),
      .w13 = static_cast<const uint4*>(w13.data_ptr()),
      .s13 = static_cast<const uint2*>(s13.data_ptr()),
      .g13 = static_cast<const float*>(g13.data_ptr()),
      .w2 = static_cast<const uint4*>(w2.data_ptr()),
      .s2 = static_cast<const uint2*>(s2.data_ptr()),
      .g2 = static_cast<const float*>(g2.data_ptr()),
      .act = static_cast<__nv_bfloat16*>(act.data_ptr()),
      .y = static_cast<__nv_bfloat16*>(y.data_ptr()),
      .sync = static_cast<int*>(sync.data_ptr()),
      .timeline = timeline.has_value() ? static_cast<unsigned long long*>(timeline.value().data_ptr()) : nullptr,
      .timeline_cap = timeline.has_value() ? static_cast<int>((timeline.value().numel() - 8) / 6) : 0,
      .num_slots = slots,
      .top_k = static_cast<int>(top_k),
      .num_experts = experts,
      .hidden = hidden,
      .inter = inter,
  };
  constexpr int smem = red_bytes<T>();
  static bool attr_set = false;
  if (!attr_set) {
    RuntimeDeviceCheck(cudaFuncSetAttribute(decode_moe_kernel<T, C, kNormalScales, kCtasPerSm>,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    attr_set = true;
  }
  LaunchKernel(static_cast<unsigned>(grid), kThreads, device_.unwrap(), smem)(
      decode_moe_kernel<T, C, kNormalScales, kCtasPerSm>, params);
}

/// \brief CTAs of decode_moe_kernel<T, C, kNormalScales, kCtasPerSm> resident per SM (launches use SMs x this).
template <int T, int C, bool kNormalScales, int kCtasPerSm>
int64_t decode_moe_occupancy() {
  using namespace muse_spark_dmoe;
  constexpr int smem = red_bytes<T>();
  host::RuntimeDeviceCheck(cudaFuncSetAttribute(decode_moe_kernel<T, C, kNormalScales, kCtasPerSm>,
                                                cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  int n = 0;
  host::RuntimeDeviceCheck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &n, decode_moe_kernel<T, C, kNormalScales, kCtasPerSm>, kThreads, smem));
  return n;
}

}  // namespace sglang
