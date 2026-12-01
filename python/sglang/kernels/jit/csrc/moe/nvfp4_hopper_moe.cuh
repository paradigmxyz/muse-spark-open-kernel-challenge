// NVFP4 MoE experts on Hopper from a decode-friendly packing of the same bytes.
//
// Layout. After the weights are loaded and packed for Marlin, each expert's
// weights and scales are re-packed in place (repack_kernel below) into a
// layout whose 4-bit codes decode with 9 integer instructions per 32-bit word
// (Marlin's packing needs about twice that, and decoding is what bounds the
// expert GEMMs at small batches on Hopper). Rows are grouped in tiles of 16
// (gated: 8 gate rows 8j..8j+7, then the matching 8 up rows), K in chunks of
// 64, and tiles in row blocks of kTpu:
//   weights [E][R / (16 kTpu)][K / 64][kTpu tiles][32 lanes][16 B]
//   scales  [E][R / (16 kTpu)][K / 64][kTpu tiles][32 lanes][2 B]
// Lane (g, t) of a (tile, chunk) holds rows g and g + 8 of the tile at
// K = 64 c + 16 t .. + 16 (four words: row g K 0-7, row g K 8-15, row g + 8 ...)
// and the two FP8 block scales of those rows for that K group. In a word, the
// code of K offset 2i + h sits at bits kPos[i][h] (sign, e1, e0, m). Scales are
// raw E4M3 codes (positive normal values only; other layers keep Marlin's path).
//
// Values are Marlin's. A weight decodes to e2m1 * 2^-126 (BF16), a scale to
// sf * 2^118 (BF16), and their __hmul2 product is exact: e2m1 * sf * 2^-8, which
// is Marlin's operand times 2^111. Products accumulate in FP32; the sum is
// scaled back by 2^-111 (exact), rounded to BF16 and multiplied by Marlin's BF16
// global scale, as Marlin's epilogue does; SiLU-and-mul is SGLang's arithmetic.
// Only the FP32 summation order differs from Marlin, and it is fixed: results
// do not depend on scheduling or on the order of rows.
//
// Small batches (ks_gemm_kernel): pairs routed to local experts are grouped by
// expert into segments of at most 16 rows. A round
// is 2 tiles of one segment x 8 K parts; warp w owns tile w & 1 and K part
// w >> 1 (8 chunks = 4 KB of weights per round, streamed through a register
// ring that prefetches the warp's next round). Rounds are split across CTAs in
// contiguous ranges (weighted by the rows per segment). The 8 K parts of a tile
// are added in shared memory in a fixed order by a rotating reducer, one round
// behind, with an mbarrier per scratch slot, so no warp waits for the others
// within a round. Larger batches use the wgmma engine (nvfp4_hopper_moe_wg.cuh).

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>

#include <cstdint>

#include "../elementwise/activation.cuh"

namespace sglang {

namespace nvfp4_hopper_moe {

constexpr int kDim = 4096;            // hidden and intermediate size: K of both GEMMs
constexpr int kChunks = kDim / 64;    // 64-K chunks per row
constexpr int kTpu = 16;              // tiles per row block in the packed layout
constexpr int kChunkStride = kTpu * 32;  // uint4 (or uint16 for scales) between chunks of one tile
constexpr int kThreads = 512;
constexpr int kSegRows = 16;          // rows per segment (two n8 MMA tiles)
constexpr int kRs16 = kDim / 8 + 1;   // uint4 per staged activation row (+1: no bank conflicts)
constexpr int kSegTab = 64;           // segments cached in shared memory
constexpr int kAllStage = 16;         // up GEMM with at most this many tokens: stage every token row once
constexpr int kW2Prefetch = 2;        // down GEMM: rounds prefetched into L2 before the PDL wait
constexpr int kSegOff = 16;           // meta: [0] = segments; int4 segments (expert, p0, rows, k) from here
constexpr int kRedSlot = 8 * 2 * 32;  // float4 per (tile, slot): 8 K parts x 2 n-tiles x 32 lanes
constexpr size_t kSmemBytes = size_t(kSegRows) * kRs16 * 16 + size_t(2) * 3 * kRedSlot * 16;
constexpr int kPlanThreads = 1024;
// The operands built here are Marlin's times 2^111 (see the top of the file).
constexpr float kUnscale = 0x1p-111f;

// Bit positions (sign, e1, e0, m) of the code at K offset 2i + h of a word.
__host__ __device__ constexpr int pos_bit(int i, int h, int b) {
  constexpr int kPos[4][2][4] = {{{15, 0, 7, 6}, {31, 16, 23, 22}},
                                 {{11, 4, 3, 2}, {27, 20, 19, 18}},
                                 {{5, 30, 29, 28}, {21, 14, 13, 12}},
                                 {{1, 26, 25, 24}, {17, 10, 9, 8}}};
  return kPos[i][h][b];
}

// ---------------------------------------------------------------------------
// Small helpers.
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint4 ldg_stream(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p));
  return r;
}
__device__ __forceinline__ uint4 ldg_act(const uint4* p) {
  uint4 r;
  asm("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
// The 8 chunks' scale words of a lane, 2 bytes per chunk, as one uint4.
__device__ __forceinline__ uint4 ldg_scales(const uint16_t* s) {
  uint32_t v[8];
#pragma unroll
  for (int i = 0; i < 8; i++) {
    uint16_t x;
    asm volatile("ld.global.nc.L1::no_allocate.u16 %0, [%1];" : "=h"(x) : "l"(s + i * kChunkStride));
    v[i] = x;
  }
  return make_uint4(v[0] | (v[1] << 16), v[2] | (v[3] << 16), v[4] | (v[5] << 16), v[6] | (v[7] << 16));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
__device__ __forceinline__ uint32_t hmul2(uint32_t a, __nv_bfloat162 b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), b);
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void pdl_wait() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}
__device__ __forceinline__ void pdl_trigger() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
// FP32 multiply that keeps subnormals (the module is built with --use_fast_math
// for SiLU's arithmetic, which would flush them).
__device__ __forceinline__ float mul_keep_subnormals(float a, float b) {
  float c;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(c) : "f"(a), "f"(b));
  return c;
}

// Decode: the code pair (K offsets 2i, 2i + 1) of a word as BF16x2 of e2m1 * 2^-126.
__device__ __forceinline__ uint32_t rg0(uint32_t w) {
  return (w & 0x80C080C0u) | ((w << 8) & 0x01000100u);
}
__device__ __forceinline__ uint32_t rg1(uint32_t w) {
  return (w << 4) & 0x81C081C0u;
}
__device__ __forceinline__ uint32_t rg2(uint32_t w) {
  return __funnelshift_l(w, w, 10) & 0x81C081C0u;
}
__device__ __forceinline__ uint32_t rg3(uint32_t w) {
  return __funnelshift_l(w, w, 14) & 0x81C081C0u;
}

// Weights / scales of (expert e, tile j, chunk c) for this lane.
__device__ __forceinline__ size_t tile_chunk(int e, int tiles, int j, int c) {
  return ((size_t)(e * (tiles / kTpu) + j / kTpu) * kChunks + c) * kChunkStride + (j % kTpu) * 32;
}

// One 64-K chunk: 4 MMAs (16 rows x up to 16 tokens x 16 K each) on the weights
// of lane word q and the chunk's scale word, against activation fragments xv.
// A lane's 16 K values are consecutive in both operands, a consistent
// relabelling of K within the chunk (the products are the same).
template <int NT>
__device__ __forceinline__ void mma_chunk(const uint4& q, uint32_t sw, int i, const uint4 (&xv)[2][2],
                                          float (&acc)[2][4], float (&acc2)[2][4]) {
  // Scale codes of rows g and g + 8 for this chunk -> BF16 sf * 2^118.
  const uint32_t scx = prmt(sw, 0u, (i & 1) ? 0x4342u : 0x4140u) * 16u + 0x77007700u;
  const __nv_bfloat162 sg = __low2bfloat162(*reinterpret_cast<const __nv_bfloat162*>(&scx));
  const __nv_bfloat162 sg8 = __high2bfloat162(*reinterpret_cast<const __nv_bfloat162*>(&scx));
  const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
  for (int st4 = 0; st4 < 4; st4++) {
    const uint32_t qg = qw[st4 >> 1], qg8 = qw[2 + (st4 >> 1)];
    uint32_t a0, a1, a2, a3;
    if (st4 & 1) {
      a0 = hmul2(rg2(qg), sg);
      a2 = hmul2(rg3(qg), sg);
      a1 = hmul2(rg2(qg8), sg8);
      a3 = hmul2(rg3(qg8), sg8);
    } else {
      a0 = hmul2(rg0(qg), sg);
      a2 = hmul2(rg1(qg), sg);
      a1 = hmul2(rg0(qg8), sg8);
      a3 = hmul2(rg1(qg8), sg8);
    }
#pragma unroll
    for (int nt = 0; nt < NT; nt++) {
      const uint4& xa = xv[nt][st4 >> 1];
      const uint32_t b0 = (st4 & 1) ? xa.z : xa.x;
      const uint32_t b1 = (st4 & 1) ? xa.w : xa.y;
      if (st4 & 1)
        mma16816(acc2[nt], a0, a1, a2, a3, b0, b1);
      else
        mma16816(acc[nt], a0, a1, a2, a3, b0, b1);
    }
  }
}

// A warp's round: its 8 chunks (already in wb / sb) against activation rows
// row0 (n-tile 0) and row1 (n-tile 1, if NT == 2), refilling wb / sb with the
// next round's chunks from wn / sn. Returns the partial sums.
template <int NT>
__device__ __forceinline__ void ks_compute(uint4 (&wb)[8], uint4& sb, const uint4* __restrict__ wn,
                                           const uint16_t* __restrict__ sn, bool more, const uint4* __restrict__ row0,
                                           const uint4* __restrict__ row1, float4 (&part)[2]) {
  float acc[2][4] = {}, acc2[2][4] = {};
  uint4 sbn = sb;
  if (more) sbn = ldg_scales(sn);
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const uint32_t sw = (i < 2) ? sb.x : (i < 4) ? sb.y : (i < 6) ? sb.z : sb.w;
    uint4 xv[2][2];
    xv[0][0] = row0[8 * i];
    xv[0][1] = row0[8 * i + 1];
    if constexpr (NT > 1) {
      xv[1][0] = row1[8 * i];
      xv[1][1] = row1[8 * i + 1];
    }
    mma_chunk<NT>(wb[i], sw, i, xv, acc, acc2);
    if (more) wb[i] = ldg_stream(wn + i * kChunkStride);
  }
  sb = sbn;
#pragma unroll
  for (int nt = 0; nt < NT; nt++)
    part[nt] = make_float4(acc[nt][0] + acc2[nt][0], acc[nt][1] + acc2[nt][1], acc[nt][2] + acc2[nt][2],
                           acc[nt][3] + acc2[nt][3]);
}

__device__ __forceinline__ void mbar_init(uint64_t* b, int cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"((uint32_t)__cvta_generic_to_shared(b)), "r"(cnt)
               : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(b) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t b, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n" ::"r"(
          b),
      "r"(parity)
      : "memory");
}

struct GemmParams {
  const uint4* __restrict__ w;              // packed weights
  const uint16_t* __restrict__ s;           // packed scales
  const __nv_bfloat16* __restrict__ gscale; // [E] Marlin's BF16 global scales
  const __nv_bfloat16* __restrict__ act;    // up: hidden [tokens, K]; down: inter [pairs, K] by sorted position
  const int* __restrict__ meta;             // segments (plan)
  const int* __restrict__ pair_tok;         // sorted position -> token
  const int* __restrict__ pair_orig;        // sorted position -> pair index (token * top_k + slot)
  __nv_bfloat16* __restrict__ out;          // up: inter [pairs, K]; down: [pairs, K] by pair index
  int seg_cap;                              // segments the meta buffer holds
  int tokens;                               // up GEMM with all-token staging: rows of `act`
};

// Sum of the 8 K parts of a tile (fixed order), Marlin's epilogue, and the
// store. MODE 1 (up, gated): tile j holds gate columns 8j + g (rows 0-7) and the
// matching up columns (rows 8-15); writes silu(gate) * up to inter[p]. MODE 2
// (down): tile j holds columns 16j + g and 16j + g + 8; writes out[pair].
template <int NT, int MODE>
__device__ __forceinline__ void ks_reduce(const float4* __restrict__ slot, int lane, __nv_bfloat16 gs, int j, int p0,
                                          int ntok, const GemmParams& p) {
  float acc[2][4] = {};
#pragma unroll
  for (int k = 0; k < 8; k++)
#pragma unroll
    for (int nt = 0; nt < NT; nt++) {
      const float4 v = slot[(k * 2 + nt) * 32 + lane];
      acc[nt][0] += v.x, acc[nt][1] += v.y, acc[nt][2] += v.z, acc[nt][3] += v.w;
    }
  const int g = lane >> 2, t = lane & 3;
  auto marlin = [&](float x) { return __hmul(__float2bfloat16_rn(mul_keep_subnormals(x, kUnscale)), gs); };
#pragma unroll
  for (int nt = 0; nt < NT; nt++)
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int n = nt * 8 + 2 * t + h;
      if (n >= ntok) continue;
      const int pos = p0 + n;
      const __nv_bfloat16 lo = marlin(acc[nt][h]), hi = marlin(acc[nt][2 + h]);
      if constexpr (MODE == 1) {
        // SGLang's silu_and_mul: bf16(silu(float(gate)) * float(up)).
        const float y = apply_activation_f32<ActivationKind::kSiLU>(__bfloat162float(lo)) * __bfloat162float(hi);
        p.out[(size_t)pos * kDim + 8 * j + g] = device::cast<bf16_t>(y);
      } else {
        __nv_bfloat16* o = p.out + (size_t)p.pair_orig[pos] * kDim + 16 * j + g;
        o[0] = lo;
        o[8] = hi;
      }
    }
}

template <int MODE, bool kAllTokens>
__global__ void __launch_bounds__(kThreads, 1) ks_gemm_kernel(const GemmParams __grid_constant__ p) {
  extern __shared__ uint4 sact[];
  float4* red = reinterpret_cast<float4*>(sact + kSegRows * kRs16);  // [tile 2][slot 3][kRedSlot]
  __shared__ __align__(8) uint64_t fullb[2][3];
  __shared__ int4 segtab[kSegTab];
  __shared__ int ptok_s[kAllTokens ? 8 * kAllStage : 1];
  static_assert(!kAllTokens || MODE == 1, "all-token staging is for the up GEMM");
  constexpr int kTiles = (MODE == 1) ? 2 * kDim / 16 : kDim / 16;
  constexpr int R = kTiles / 2;  // rounds per segment
  if (MODE == 1) pdl_wait();
  pdl_trigger();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int tile = warp & 1, kp = warp >> 1;
  const int Q = p.meta[0];
  const int4* segs = reinterpret_cast<const int4*>(p.meta + kSegOff);
  auto seg = [&](int qq) { return qq < kSegTab ? segtab[qq] : segs[qq]; };
  if constexpr (kAllTokens) {
    if ((int)threadIdx.x < 8 * p.tokens) ptok_s[threadIdx.x] = p.pair_tok[threadIdx.x];
    // Stage every token row once (one uint4 column per thread).
    for (int rb = 0; rb < p.tokens; rb++)
      sact[rb * kRs16 + threadIdx.x] = ldg_act(reinterpret_cast<const uint4*>(p.act + (size_t)rb * kDim) + threadIdx.x);
  }
  if (threadIdx.x < min(Q, kSegTab)) segtab[threadIdx.x] = segs[threadIdx.x];
  const int U = Q * R;
  int u0 = (int)((long long)blockIdx.x * U / gridDim.x);
  int u1 = (int)((long long)(blockIdx.x + 1) * U / gridDim.x);
  if (threadIdx.x < 6) mbar_init(&fullb[threadIdx.x / 3][threadIdx.x % 3], 8);
  __syncthreads();
  // Partition weighted by segment cost: a round of a 16-row segment costs
  // 10/8 of an 8-row one (one warp-wide prefix sum over at most 64 segments).
  if (Q > 1 && Q <= 64) {
    constexpr int WA = 8, WB = 10;
    const bool h0 = lane < Q && seg(lane).z > 8;
    const bool h1 = lane + 32 < Q && seg(lane + 32).z > 8;
    if (__any_sync(0xffffffffu, h0 || h1)) {
      const int c0 = (lane < Q) ? R * (h0 ? WB : WA) : 0;
      const int c1 = (lane + 32 < Q) ? R * (h1 ? WB : WA) : 0;
      int i0 = c0, i1 = c1;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int y0 = __shfl_up_sync(0xffffffffu, i0, o), y1 = __shfl_up_sync(0xffffffffu, i1, o);
        if (lane >= o) i0 += y0, i1 += y1;
      }
      i1 += __shfl_sync(0xffffffffu, i0, 31);
      const unsigned TT = (unsigned)__shfl_sync(0xffffffffu, i1, 31);
      auto x2u = [&](int x) -> int {  // cost x -> first round at or after it
        if ((unsigned)x >= TT) return Q * R;
        const int qq = __popc(__ballot_sync(0xffffffffu, i0 <= x)) + __popc(__ballot_sync(0xffffffffu, i1 <= x));
        const int d = x - __shfl_sync(0xffffffffu, (qq >= 32) ? i1 - c1 : i0 - c0, qq & 31);
        return qq * R + min(R, (seg(qq).z > 8) ? (d + WB / 2) / WB : (d + WA / 2) / WA);
      };
      u0 = x2u((int)((unsigned long long)blockIdx.x * TT / gridDim.x));
      u1 = x2u((int)((unsigned long long)(blockIdx.x + 1) * TT / gridDim.x));
    }
  }
  if (u0 >= u1) {
    if (MODE == 2) pdl_wait();
    return;
  }
  const int n = u1 - u0;
  int q = u0 / R, r = u0 - q * R;
  int e = seg(q).x;
  auto wptr = [&](int ee, int rr) { return p.w + tile_chunk(ee, kTiles, 2 * rr + tile, 8 * kp) + lane; };
  auto sptr = [&](int ee, int rr) { return p.s + tile_chunk(ee, kTiles, 2 * rr + tile, 8 * kp) + lane; };
  uint4 wb[8], sb;
  const uint4* wcur = wptr(e, r);
  const uint16_t* scur = sptr(e, r);
#pragma unroll
  for (int i = 0; i < 8; i++) wb[i] = ldg_stream(wcur + i * kChunkStride);
  sb = ldg_scales(scur);
  if (MODE == 2) {
    // Warm L2 with the next rounds' weights while the up GEMM finishes.
    int qq = q, rr = r;
    for (int k = 1; k <= kW2Prefetch && k < n; k++) {
      if (++rr == R) rr = 0, qq++;
      const uint4* wt = wptr(seg(qq).x, rr);
#pragma unroll
      for (int c = 0; c < 8; c++) asm volatile("prefetch.global.L2 [%0];" ::"l"(wt + c * kChunkStride));
    }
    pdl_wait();
  }
  float4* rt = red + tile * (3 * kRedSlot);
  float4* mine = rt + (kp * 2) * 32 + lane;
  const uint32_t fb = (uint32_t)__cvta_generic_to_shared(&fullb[tile][0]);
  int qs = -1, p0 = 0, ntok = 0;
  __nv_bfloat16 gs = __float2bfloat16(0.f);
  const uint4* ab0 = sact;
  const uint4* ab1 = sact;
  int pj = 0, pp0 = 0, pntok = 0;  // round i-1's epilogue
  __nv_bfloat16 pg = gs;
  int sl = 0, ph = 0, psl = 0, pph = 0;  // scratch slot / phase of round i and i-1
  for (int i = 0; i < n; i++) {
    if (q != qs) {
      if (!kAllTokens) __syncthreads();  // everyone is done reading the previous segment's rows
      const int4 sg = seg(q);
      p0 = sg.y, ntok = sg.z;
      gs = p.gscale[e];
      const int ko = 64 * kp + 2 * (lane & 3), g = lane >> 2;
      if constexpr (kAllTokens) {
        const int r0 = (g < ntok) ? ptok_s[p0 + g] : 0, r1 = (g + 8 < ntok) ? ptok_s[p0 + g + 8] : 0;
        ab0 = sact + r0 * kRs16 + ko;
        ab1 = sact + r1 * kRs16 + ko;
      } else {
        // Stage the segment's rows (full K, one uint4 column per thread).
        const int nrows = ntok > 8 ? 16 : 8;
        for (int rb = 0; rb < nrows; rb += 8) {
          uint4 v[8];
#pragma unroll
          for (int k = 0; k < 8; k++) {
            const int nn = rb + k;
            v[k] = make_uint4(0u, 0u, 0u, 0u);
            if (nn < ntok) {
              const int row = (MODE == 2) ? (p0 + nn) : p.pair_tok[p0 + nn];
              v[k] = ldg_act(reinterpret_cast<const uint4*>(p.act + (size_t)row * kDim) + threadIdx.x);
            }
          }
#pragma unroll
          for (int k = 0; k < 8; k++) sact[(rb + k) * kRs16 + threadIdx.x] = v[k];
        }
        __syncthreads();
        ab0 = sact + g * kRs16 + ko;
        ab1 = sact + (g + 8) * kRs16 + ko;
      }
      qs = q;
    }
    const bool cross = r + 1 == R;  // the next round is round 0 of segment q + 1
    const bool more = i + 1 < n;
    const int e_next = cross ? (q + 1 < Q ? seg(q + 1).x : e) : e;
    const int r_next = cross ? 0 : r + 1;
    const uint4* wn = wptr(e_next, r_next);
    const uint16_t* sn = sptr(e_next, r_next);
    const bool nt2 = ntok > 8;
    float4 part[2];
    if (nt2)
      ks_compute<2>(wb, sb, wn, sn, more, ab0, ab1, part);
    else
      ks_compute<1>(wb, sb, wn, sn, more, ab0, ab1, part);
    // Lagged reduction: wait for round i-1's slot, store round i, and let round
    // i-1's reducer (K part (i - 1) & 7) finish it.
    if (i > 0) mbar_wait(fb + 8 * psl, (uint32_t)pph);
    float4* slot = mine + sl * kRedSlot;
    slot[0] = part[0];
    if (nt2) slot[32] = part[1];
    __syncwarp();
    if (lane == 0) mbar_arrive(fb + 8 * sl);
    if (i > 0 && kp == ((i - 1) & 7)) {
      const float4* ps = rt + psl * kRedSlot;
      if (pntok > 8)
        ks_reduce<2, MODE>(ps, lane, pg, pj, pp0, pntok, p);
      else
        ks_reduce<1, MODE>(ps, lane, pg, pj, pp0, pntok, p);
    }
    pj = 2 * r + tile, pp0 = p0, pntok = ntok, pg = gs, psl = sl, pph = ph;
    if (++sl == 3) sl = 0, ph ^= 1;
    if (cross) {
      r = 0, q++;
      e = e_next;
    } else {
      r++;
    }
  }
  mbar_wait(fb + 8 * psl, (uint32_t)pph);
  if (kp == ((n - 1) & 7)) {
    const float4* ps = rt + psl * kRedSlot;
    if (pntok > 8)
      ks_reduce<2, MODE>(ps, lane, pg, pj, pp0, pntok, p);
    else
      ks_reduce<1, MODE>(ps, lane, pg, pj, pp0, pntok, p);
  }
}

// ---------------------------------------------------------------------------
// Plan: group the (token, slot) pairs routed to local experts by expert, in
// segments of at most 16 rows. One CTA; up to kPlanThreads - 1 local experts.
// ---------------------------------------------------------------------------
struct PlanParams {
  const int32_t* __restrict__ ids;  // [pairs] local expert id; < 0 or >= E: not local
  int32_t* __restrict__ meta;
  int32_t* __restrict__ pair_tok;
  int32_t* __restrict__ pair_orig;
  int num_pairs, num_experts, top_k;
};

__global__ void __launch_bounds__(kPlanThreads) plan_kernel(const PlanParams __grid_constant__ p) {
  __shared__ int count[kPlanThreads];
  __shared__ int sums[2][32];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  pdl_wait();  // the routing ids
  count[tid] = 0;
  __syncthreads();
  for (int i = tid; i < p.num_pairs; i += kPlanThreads) {
    const int e = p.ids[i];
    if (e >= 0 && e < p.num_experts) atomicAdd(&count[e], 1);
  }
  __syncthreads();
  // Block-wide exclusive scans of rows and segments (one expert per thread).
  const int rows = count[tid], nseg = (rows + kSegRows - 1) / kSegRows;
  int a = rows, b = nseg;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int x = __shfl_up_sync(0xffffffffu, a, o), y = __shfl_up_sync(0xffffffffu, b, o);
    if (lane >= o) a += x, b += y;
  }
  if (lane == 31) sums[0][warp] = a, sums[1][warp] = b;
  __syncthreads();
  if (warp == 0) {
    int x = sums[0][lane], y = sums[1][lane];
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int u = __shfl_up_sync(0xffffffffu, x, o), v = __shfl_up_sync(0xffffffffu, y, o);
      if (lane >= o) x += u, y += v;
    }
    sums[0][lane] = x - sums[0][lane];
    sums[1][lane] = y - sums[1][lane];
  }
  __syncthreads();
  const int row0 = a - rows + sums[0][warp], seg0 = b - nseg + sums[1][warp];
  int4* segs = reinterpret_cast<int4*>(p.meta + kSegOff);
  for (int k = 0; k < nseg; k++) segs[seg0 + k] = make_int4(tid, row0 + kSegRows * k, min(kSegRows, rows - kSegRows * k), k);
  if (tid == kPlanThreads - 1) p.meta[0] = seg0 + nseg;
  __syncthreads();
  count[tid] = row0;  // cursor
  __syncthreads();
  for (int i = tid; i < p.num_pairs; i += kPlanThreads) {
    const int e = p.ids[i];
    if (e >= 0 && e < p.num_experts) {
      const int pos = atomicAdd(&count[e], 1);
      p.pair_tok[pos] = i / p.top_k;
      p.pair_orig[pos] = i;
    }
  }
  // The GEMMs launch now; the down GEMM reads the plan before its own wait, so
  // make the plan visible first.
  __threadfence();
  __syncthreads();
  pdl_trigger();
}

// ---------------------------------------------------------------------------
// Re-packing from Marlin's NVFP4 layout (one expert, src -> dst), and decoding
// the packed layout to the BF16 values Marlin computes with.
// Marlin (gptq_marlin_repack, 4-bit): per expert [K / 16][2 R] int32 in tiles of
// 16 (k) x 64 (n); int w = 4 th + warp of a tile holds nibble i of element
// (k = 2 (th % 4) + kOff[m % 4], n = 16 warp + th / 4 + 8 (m / 4)), m = kPack[i].
// Marlin's scale byte of (n, k / 16): row k / 16 of [K / 16][R], within a 64-wide
// column chunk at q = 8 (n % 8) + n / 8, each group of 4 permuted by [0, 2, 1, 3];
// it equals the raw E4M3 code + 0x78 for positive normal scales.
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t marlin_code(const uint32_t* __restrict__ qw, int rows, int n, int k) {
  constexpr int kNibble[8] = {0, 4, 1, 5, 2, 6, 3, 7};  // inverse of kPack
  const int kk = k % 16, nn = n % 64, r = nn % 16;
  const int th = 4 * (r % 8) + (kk % 8) / 2;
  const int m = 4 * (r / 8) + (kk & 1) + 2 * (kk / 8);
  const uint32_t word = qw[(size_t)(k / 16) * 2 * rows + (n / 64) * 128 + 4 * th + nn / 16];
  return (word >> (4 * kNibble[m])) & 0xF;
}
__device__ __forceinline__ uint32_t marlin_scale(const uint8_t* __restrict__ sc, int rows, int n, int k) {
  constexpr int kPerm4[4] = {0, 2, 1, 3};
  const int nn = n % 64, qq = 8 * (nn % 8) + nn / 8;
  return sc[(size_t)(k / 16) * rows + (n / 64) * 64 + ((qq & ~3) | kPerm4[qq & 3])];
}
// Row of the weight matrix held by row h * 8 + g of tile j.
__device__ __forceinline__ int tile_row(int j, int h, int g, int rows, bool gated) {
  return gated ? h * (rows / 2) + 8 * j + g : 16 * j + 8 * h + g;
}

struct RepackParams {
  const uint32_t* __restrict__ src_w;  // Marlin, one expert
  const uint8_t* __restrict__ src_s;
  uint4* __restrict__ dst_w;           // packed, one expert
  uint16_t* __restrict__ dst_s;
  int rows, k;
  bool gated;
};

// One thread per (tile, chunk, lane): its 16 weight bytes and 2 scale bytes.
__global__ void repack_kernel(const RepackParams __grid_constant__ p) {
  const int tiles = p.rows / 16;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= tiles * (p.k / 64) * 32) return;
  const int lane = idx % 32, c = (idx / 32) % (p.k / 64), j = idx / 32 / (p.k / 64);
  const int g = lane / 4, t = lane % 4;
  uint32_t words[4];
#pragma unroll
  for (int w = 0; w < 4; w++) {
    const int n = tile_row(j, w / 2, g, p.rows, p.gated);
    const int k0 = 64 * c + 16 * t + 8 * (w % 2);
    uint32_t v = 0;
#pragma unroll
    for (int el = 0; el < 8; el++) {
      const uint32_t code = marlin_code(p.src_w, p.rows, n, k0 + el);
#pragma unroll
      for (int b = 0; b < 4; b++) v |= ((code >> (3 - b)) & 1u) << pos_bit(el / 2, el % 2, b);
    }
    words[w] = v;
  }
  const size_t at = ((size_t)(j / kTpu) * (p.k / 64) + c) * kChunkStride + (j % kTpu) * 32 + lane;
  p.dst_w[at] = make_uint4(words[0], words[1], words[2], words[3]);
  const uint32_t s0 = marlin_scale(p.src_s, p.rows, tile_row(j, 0, g, p.rows, p.gated), 64 * c + 16 * t) - 0x78u;
  const uint32_t s1 = marlin_scale(p.src_s, p.rows, tile_row(j, 1, g, p.rows, p.gated), 64 * c + 16 * t) - 0x78u;
  p.dst_s[at] = static_cast<uint16_t>(s0 | (s1 << 8));
}

struct DequantParams {
  const uint4* __restrict__ w;       // packed weights [E, ...]
  const uint16_t* __restrict__ s;
  const int32_t* __restrict__ offsets;  // [E + 1] rows per expert (skip experts without rows), or null
  __nv_bfloat16* __restrict__ out;   // [group, rows, k]
  int first_expert, num_experts, rows, k;
  bool gated;
};

// BF16 [rows, k] per expert of e2m1 * sf * 2^-119: the operands Marlin computes
// with (its global scale is applied after the GEMM). One thread per (tile,
// chunk, lane); writes 4 x 8 values.
__global__ void dequant_kernel(const DequantParams __grid_constant__ p) {
  const int expert = p.first_expert + blockIdx.y;
  if (expert >= p.num_experts) return;
  if (p.offsets != nullptr && p.offsets[expert + 1] == p.offsets[expert]) return;
  const int tiles = p.rows / 16, kc = p.k / 64;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= tiles * kc * 32) return;
  const int lane = idx % 32, c = (idx / 32) % kc, j = idx / 32 / kc;
  const int g = lane / 4, t = lane % 4;
  const size_t at = ((size_t)(expert * (tiles / kTpu) + j / kTpu) * kc + c) * kChunkStride + (j % kTpu) * 32 + lane;
  const uint4 q = p.w[at];
  const uint32_t sw = p.s[at];
  const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
  __nv_bfloat16* out = p.out + (size_t)blockIdx.y * p.rows * p.k;
#pragma unroll
  for (int w = 0; w < 4; w++) {
    const int h = w / 2;
    // Marlin's scale byte (code + 0x78) as BF16 sf * 2^7 (dequant_fp8_scales).
    const uint32_t sb = ((sw >> (8 * h)) & 0xFF) + 0x78u;
    const __nv_bfloat16 scale = __ushort_as_bfloat16(static_cast<unsigned short>(((sb & 0x80u) << 7) | ((sb & 0x7Fu) << 4)));
    alignas(16) __nv_bfloat16 v[8];
#pragma unroll
    for (int el = 0; el < 8; el++) {
      uint32_t code = 0;
#pragma unroll
      for (int b = 0; b < 4; b++) code |= ((qw[w] >> pos_bit(el / 2, el % 2, b)) & 1u) << (3 - b);
      // Marlin's E2M1 placement (dequant<bf16, kFE2M1f, true>): e2m1 * 2^-126.
      const __nv_bfloat16 x = __ushort_as_bfloat16(static_cast<unsigned short>(((code & 0x8u) << 12) | ((code & 0x7u) << 6)));
      v[el] = __hmul(x, scale);
    }
    const int n = tile_row(j, h, g, p.rows, p.gated), k0 = 64 * c + 16 * t + 8 * (w % 2);
    *reinterpret_cast<uint4*>(out + (size_t)n * p.k + k0) = *reinterpret_cast<const uint4*>(v);
  }
}

}  // namespace nvfp4_hopper_moe

namespace nvfp4_hopper_moe_wg {
#include "nvfp4_hopper_moe_wg.cuh"
}  // namespace nvfp4_hopper_moe_wg

struct Nvfp4HopperMoeKernel {
  using TensorView = tvm::ffi::TensorView;

  static void plan(TensorView ids, TensorView meta, TensorView pair_tok, TensorView pair_orig, int64_t num_experts,
                   int64_t top_k) {
    using namespace host;
    using namespace nvfp4_hopper_moe;
    RuntimeCheck(is_type<int32_t>(ids.dtype()) && ids.is_contiguous(), "ids must be contiguous int32");
    RuntimeCheck(num_experts > 0 && num_experts < kPlanThreads, "unsupported number of experts");
    const int pairs = static_cast<int>(ids.numel());
    RuntimeCheck(pair_tok.numel() >= pairs && pair_orig.numel() >= pairs, "pair buffers too small");
    RuntimeCheck(meta.numel() >= kSegOff + 4 * (pairs / kSegRows + std::min<int64_t>(pairs, num_experts) + 1),
                 "meta too small");
    const auto params = PlanParams{
        .ids = static_cast<const int32_t*>(ids.data_ptr()),
        .meta = static_cast<int32_t*>(meta.data_ptr()),
        .pair_tok = static_cast<int32_t*>(pair_tok.data_ptr()),
        .pair_orig = static_cast<int32_t*>(pair_orig.data_ptr()),
        .num_pairs = pairs,
        .num_experts = static_cast<int>(num_experts),
        .top_k = static_cast<int>(top_k),
    };
    LaunchKernel(1, kPlanThreads, ids.device()).enable_pdl(true)(plan_kernel, params);
  }

  // mode 1: inter = silu_and_mul(act @ W13^T) by sorted position; mode 2: out =
  // inter @ W2^T by pair index. K = N = 4096.
  static void gemm(int64_t mode, TensorView w, TensorView s, TensorView gscale, TensorView act, TensorView meta,
                   TensorView pair_tok, TensorView pair_orig, TensorView out, int64_t tokens) {
    using namespace host;
    using namespace nvfp4_hopper_moe;
    RuntimeCheck(is_type<bf16_t>(act.dtype()) && is_type<bf16_t>(out.dtype()) && is_type<bf16_t>(gscale.dtype()),
                 "bf16 activations and global scales expected");
    RuntimeCheck(act.size(-1) == kDim && out.size(-1) == kDim, "K and N must be 4096");
    const bool all_tokens = mode == 1 && tokens * 8 <= 8 * kAllStage && pair_tok.numel() <= 8 * kAllStage;
    const auto params = GemmParams{
        .w = static_cast<const uint4*>(w.data_ptr()),
        .s = static_cast<const uint16_t*>(s.data_ptr()),
        .gscale = static_cast<const __nv_bfloat16*>(gscale.data_ptr()),
        .act = static_cast<const __nv_bfloat16*>(act.data_ptr()),
        .meta = static_cast<const int*>(meta.data_ptr()),
        .pair_tok = static_cast<const int*>(pair_tok.data_ptr()),
        .pair_orig = static_cast<const int*>(pair_orig.data_ptr()),
        .out = static_cast<__nv_bfloat16*>(out.data_ptr()),
        .seg_cap = static_cast<int>((meta.numel() - kSegOff) / 4),
        .tokens = static_cast<int>(tokens),
    };
    const auto device = act.device();
    const auto sms = runtime::get_sm_count(device.device_id);
    auto launch = [&](auto kernel) {
      RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
      LaunchKernel(sms, kThreads, device, kSmemBytes).enable_pdl(true)(kernel, params);
    };
    if (mode == 1)
      all_tokens ? launch(ks_gemm_kernel<1, true>) : launch(ks_gemm_kernel<1, false>);
    else
      launch(ks_gemm_kernel<2, false>);
  }

  // wgmma engine (32 local experts at most, top-k 8): plan, then mode 1 (gather
  // + up GEMM + SiLU into the chunked inter buffer) and mode 2 (down GEMM into
  // out by pair index). counters: zero-initialized, reset by each launch.
  // The prep CTAs exchange counts through a spin on a global counter, so all of them must be resident at once: more
  // than one CTA is launched only as a cooperative launch (co-resident or refused, also under MPS / MIG limits) and
  // capped by occupancy; if the launch is refused, one CTA does the whole table.
  static void wg_plan(TensorView ids, TensorView meta, TensorView pair_tok, TensorView pair_orig, TensorView counters,
                      int64_t top_k, int64_t chunk_tokens) {
    using namespace host;
    using namespace nvfp4_hopper_moe_wg;
    RuntimeCheck(meta.numel() >= BCNT_OFF + 32 * kPrepCtas, "meta too small");
    const auto device = ids.device();
    static int cap[64] = {};
    int& c = cap[device.device_id & 63];
    if (c == 0) {
      int blocks = 0;
      if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, wg_prep_kernel, 1024, 0) != cudaSuccess) blocks = 0;
      cudaGetLastError();
      c = std::max(1, blocks * static_cast<int>(runtime::get_sm_count(device.device_id)));
    }
    int n = static_cast<int>(ids.numel()), nmax = static_cast<int>(chunk_tokens), k = static_cast<int>(top_k);
    int ctas = std::min({kPrepCtas, std::max(1, (n + 4095) / 4096), c});
    const int* ip = static_cast<const int*>(ids.data_ptr());
    int* mp = static_cast<int*>(meta.data_ptr());
    int* tp = static_cast<int*>(pair_tok.data_ptr());
    int* op = static_cast<int*>(pair_orig.data_ptr());
    int* cp = static_cast<int*>(counters.data_ptr());
    if (ctas > 1) {
      cudaLaunchAttribute attr = {};
      attr.id = cudaLaunchAttributeCooperative;
      attr.val.cooperative = 1;
      cudaLaunchConfig_t cfg = {};
      cfg.gridDim = dim3(ctas);
      cfg.blockDim = dim3(1024);
      cfg.stream = LaunchKernel::resolve_device(device);
      cfg.attrs = &attr;
      cfg.numAttrs = 1;
      if (cudaLaunchKernelEx(&cfg, wg_prep_kernel, ip, n, k, nmax, mp, tp, op, cp) == cudaSuccess) return;
      cudaGetLastError();
    }
    LaunchKernel(1, 1024, device)(wg_prep_kernel, ip, n, k, nmax, mp, tp, op, cp);
  }

  // The wgmma kernels' CTAs wait on each other through global counters (the
  // up GEMM's gather barrier, the down GEMM's per-chunk flags), so every CTA of
  // a launch must be resident at once: the grid is one CTA per SM, which needs
  // an SM's shared memory to hold a CTA, and no other kernel may hold SMs while
  // waiting on these (SGLang runs the expert stage on one stream). Returns
  // whether a CTA fits on an SM and a cooperative launch of one such CTA per SM
  // is accepted, i.e. the process has every SM (not an MPS / green-context
  // share); if not, callers use the mma.sync kernels. (A cooperative launch of
  // the GEMMs themselves would cost ~5% at 753 tokens: it delays their start.)
  static int64_t wg_fits(int64_t device_id) {
    using namespace host;
    using namespace nvfp4_hopper_moe_wg;
    const size_t smem = (size_t)WG_ST * (WG_ASLOT + WG_WSLOT) + WG_ATILES + 1024;
    int ok = 1;
    using Kernel = decltype(&wg_gemm_kernel<1, false, false>);
    const Kernel kernels[6] = {&wg_gemm_kernel<1, false, false>, &wg_gemm_kernel<2, false, false>,
                               &wg_gemm_kernel<1, true, false>,  &wg_gemm_kernel<2, true, false>,
                               &wg_gemm_kernel<1, false, true>,  &wg_gemm_kernel<2, false, true>};
    for (const Kernel kernel : kernels) {
      int blocks = 0;
      RuntimeDeviceCheck(cudaSetDevice(static_cast<int>(device_id)));
      if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess ||
          cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, WG_THREADS, smem) != cudaSuccess)
        blocks = 0;
      ok &= blocks >= 1;
    }
    if (ok) {
      cudaLaunchAttribute attr = {};
      attr.id = cudaLaunchAttributeCooperative;
      attr.val.cooperative = 1;
      cudaLaunchConfig_t cfg = {};
      cfg.gridDim = dim3(runtime::get_sm_count(static_cast<int>(device_id)));
      cfg.blockDim = dim3(WG_THREADS);
      cfg.dynamicSmemBytes = smem;
      cfg.attrs = &attr;
      cfg.numAttrs = 1;
      ok = cudaFuncSetAttribute(wg_probe_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) == cudaSuccess &&
           cudaLaunchKernelEx(&cfg, wg_probe_kernel) == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess;
    }
    cudaGetLastError();
    return ok;
  }

  static void wg_gemm(int64_t mode, TensorView w, TensorView s, TensorView gscale, TensorView act, TensorView meta,
                      TensorView counters, TensorView inter, TensorView out, TensorView x, TensorView pair_tok,
                      TensorView pair_orig, int64_t ppad, int64_t pmax, int64_t chunk_tokens, int64_t slots) {
    using namespace host;
    using namespace nvfp4_hopper_moe_wg;
    RuntimeCheck(counters.numel() >= WG_GFLAGS_OFF + 32768, "counters too small");
    RuntimeCheck(pmax / 8 + 32 <= 32768 && ppad >= pmax + 128, "pair buffers");
    const size_t smem = (size_t)WG_ST * (WG_ASLOT + WG_WSLOT) + WG_ATILES + 1024;
    const int rb = (mode == 1) ? 512 / WG_TPU : 256 / WG_TPU;
    const auto device = x.device();
    // Chunks of kTwoChainTokens rows: two accumulator chains; WG_NMAX: one; kWideTokens: one, N up to 128.
    RuntimeCheck(chunk_tokens == kTwoChainTokens || chunk_tokens == WG_NMAX || chunk_tokens == kWideTokens,
                 "wgmma chunk of 32, 64 or 128 tokens");
    const auto kernel = chunk_tokens == kTwoChainTokens ? (mode == 1 ? wg_gemm_kernel<1, true, false> : wg_gemm_kernel<2, true, false>)
                        : chunk_tokens == WG_NMAX       ? (mode == 1 ? wg_gemm_kernel<1, false, false> : wg_gemm_kernel<2, false, false>)
                                                        : (mode == 1 ? wg_gemm_kernel<1, false, true> : wg_gemm_kernel<2, false, true>);
    RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    LaunchKernel(runtime::get_sm_count(device.device_id), WG_THREADS, device, smem)
        .enable_pdl(true)(kernel, static_cast<const uint8_t*>(w.data_ptr()), static_cast<const uint8_t*>(s.data_ptr()),
                          static_cast<const __nv_bfloat16*>(gscale.data_ptr()), static_cast<const uint8_t*>(act.data_ptr()),
                          static_cast<const int*>(meta.data_ptr()), static_cast<int*>(counters.data_ptr()),
                          static_cast<__nv_bfloat16*>(inter.data_ptr()), static_cast<__nv_bfloat16*>(out.data_ptr()), rb,
                          static_cast<int>(ppad), static_cast<int>(pmax), static_cast<const uint32_t*>(x.data_ptr()),
                          static_cast<const int*>(pair_tok.data_ptr()), static_cast<const int*>(pair_orig.data_ptr()),
                          reinterpret_cast<const int64_t*>(slots));
  }

  // Re-pack one expert from Marlin's layout (src) into the packed layout (dst).
  static void repack(TensorView src_w, TensorView src_s, TensorView dst_w, TensorView dst_s, int64_t rows, int64_t k,
                     bool gated) {
    using namespace host;
    using namespace nvfp4_hopper_moe;
    RuntimeCheck(rows % (16 * kTpu) == 0 && k % 64 == 0, "rows must be a multiple of 256 and K of 64");
    RuntimeCheck(src_w.numel() * (src_w.dtype().bits / 8) == rows * k / 2, "weight size");
    RuntimeCheck(src_s.numel() * (src_s.dtype().bits / 8) == rows * k / 16, "scale size");
    const auto params = RepackParams{
        .src_w = static_cast<const uint32_t*>(src_w.data_ptr()),
        .src_s = static_cast<const uint8_t*>(src_s.data_ptr()),
        .dst_w = static_cast<uint4*>(dst_w.data_ptr()),
        .dst_s = static_cast<uint16_t*>(dst_s.data_ptr()),
        .rows = static_cast<int>(rows),
        .k = static_cast<int>(k),
        .gated = gated,
    };
    const int threads = static_cast<int>(rows / 16 * (k / 64) * 32);
    LaunchKernel((threads + 255) / 256, 256, src_w.device())(repack_kernel, params);
  }

  static void dequant(TensorView w, TensorView s, TensorView offsets, TensorView out, int64_t first_expert,
                      int64_t rows, int64_t k, bool gated) {
    using namespace host;
    using namespace nvfp4_hopper_moe;
    const auto params = DequantParams{
        .w = static_cast<const uint4*>(w.data_ptr()),
        .s = static_cast<const uint16_t*>(s.data_ptr()),
        .offsets = offsets.numel() ? static_cast<const int32_t*>(offsets.data_ptr()) : nullptr,
        .out = static_cast<__nv_bfloat16*>(out.data_ptr()),
        .first_expert = static_cast<int>(first_expert),
        .num_experts = static_cast<int>(w.size(0)),
        .rows = static_cast<int>(rows),
        .k = static_cast<int>(k),
        .gated = gated,
    };
    const int threads = static_cast<int>(rows / 16 * (k / 64) * 32);
    LaunchKernel(dim3((threads + 255) / 256, out.size(0)), 256, w.device())(dequant_kernel, params);
  }
};

}  // namespace sglang
