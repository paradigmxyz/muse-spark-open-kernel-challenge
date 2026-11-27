// Muse Spark NVFP4 routed experts for decode and verify batches (up to 256 tokens per GPU) on SM90, reading the Marlin
// weights that prepare_moe_nvfp4_layer_for_marlin leaves in memory, and fusing the whole expert block of
// MuseSpark1xFp4Experts._forward_marlin: gate/up GEMM, SiLU * up, down GEMM, the post-expert RMSNorm (weight
// first) and the routing-weighted sum over this GPU's experts. The output is what
// fused_post_expert_norm_weighted_sum returns, before the expert all-reduce.
//
// Why a separate kernel: at decode and speculative-verify sizes Marlin pads each expert's few tokens to a 8-64 row
// block and runs the two GEMMs, SiLU and the norm as separate launches. Here one persistent CTA per SM streams
// each expert's weights once per step and keeps the intermediate rows in L2.
//
// Layout and work split:
//  - Marlin tiles are 16 (K) x 64 (N) with 512 B each; a lane's 16 bytes of a tile are the m16n8k16 A fragments of
//    the tile's four 16-row blocks for one k16 step (gptq_marlin_repack). A unit is 128 output rows over the full
//    K: phase A pairs gate tile u with up tile 64 + u (so a unit yields 64 columns of SiLU(gate) * up), phase B
//    takes down-projection tiles 2u and 2u + 1. A stage is 32 k-tiles (512 K) of both tiles, fetched by TMA 3-D
//    copies, plus the job's token rows for that K.
//  - Warp w of 8 takes all 64 rows of tile (w & 1) for the k16 steps of quarter (w >> 1) of each stage, so one
//    16-byte load feeds four MMAs; the quarters' partial sums meet in shared memory at the end of the unit.
//  - Decode: with kPrescatter (SGLANG_ENABLE_MARLIN_NVFP4_MOE_PRESCATTER, see marlin_utils_fp4.py) one rotation and mask
//    per register, otherwise Marlin's own bit order; both give Marlin's dequantized values exactly. Scales and the
//    global scale are applied as Marlin applies them (bf16 multiply of the operand; bf16(acc) * global in bf16).
//  - Phase B of a job waits for its phase A units (a per-job counter); after a grid-wide barrier each CTA forms
//    the output of some tokens: sum over the token's local slots of w * rmsnorm(y * norm_weight) as stock does.
//    The launch is cooperative, so every CTA is resident before any waits.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>

#include <cstdint>
#include <type_traits>

namespace sglang {

namespace muse_spark_moe_small {

constexpr int kHidden = 4096, kLocal = 32, kWarps = 8, kThreads = kWarps * 32, kStages = 8, kXRow = 1040;
constexpr int kCodeTile = 16384, kScaleTile = 2048;                  // one n-tile's 32 k-tiles: codes, scales
constexpr int kStageBytes = 2 * kCodeTile + 2 * kScaleTile;          // 36864
constexpr int kSlotBytes = kStageBytes + 16 * kXRow, kSlots = 3, kUnitsA = 64, kUnitsB = 32;
constexpr int kRedStride = 132, kRedQuarter = 16 * kRedStride;       // partials [quarter][token][row], rows padded
constexpr int kMaxTokens = 256, kMaxEntries = kMaxTokens * 8, kMaxJobs = kLocal + kMaxEntries / 8;
constexpr unsigned long long kEvictFirst = 0x12F0000000000000ull;

struct Params {
  const __nv_bfloat16* x;           // [M][4096]
  const int* ids;                   // [M][8] local expert ids, -1 (or any value outside [0, 32)) when not local
  const float* topk_w;              // [M][8]
  const __nv_bfloat16* gs13;        // [32] Marlin-processed global scales
  const __nv_bfloat16* gs2;         // [32]
  const __nv_bfloat16* norm_w;      // [4096] effective post-expert norm weight
  __nv_bfloat16* inter;             // [kMaxEntries][4096]
  __nv_bfloat16* ybuf;              // [kMaxEntries][4096]
  float* ssp;                       // [kMaxEntries][kUnitsB] sums of squares per phase B unit
  int* done2;                       // [2][kMaxJobs], the launch's parity half is zero at entry
  int* ctr;                         // grid barrier generation counter
  __nv_bfloat16* out;               // [M][4096]
  float eps;
  int M;
};

struct Smem {
  uint64_t full[kSlots], empty[kSlots];
  int count[kLocal], off[kLocal], run[kLocal];
  int njobs, UA, U;
  short jE[kMaxJobs], jS[kMaxJobs], jN[kMaxJobs];
  int relq[16];
  short list[kMaxEntries];
  short rpos[kMaxEntries];
  float wsum[kWarps][8];
};

inline constexpr std::size_t smem_bytes() {
  return ((sizeof(Smem) + 1023) / 1024) * 1024 + (std::size_t)kSlots * kSlotBytes +
         (std::size_t)4 * kRedQuarter * sizeof(float);
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nW%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@p bra D%=;\nbra W%=;\nD%=:\n}\n"
               ::"r"(smem_u32(bar)), "r"(parity) : "memory");
}
__device__ __forceinline__ bool mbar_test(uint64_t* bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(smem_u32(bar)), "r"(parity) : "memory");
  return ok != 0;
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_copy(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void tma_3d(void* dst, const CUtensorMap* tm, int c0, int c1, int c2, uint64_t* bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
               "[%0], [%1, {%2, %3, %4}], [%5], %6;\n"
               ::"r"(smem_u32(dst)), "l"(reinterpret_cast<uint64_t>(tm)), "r"(c0), "r"(c1), "r"(c2), "r"(smem_u32(bar)),
                 "l"(kEvictFirst) : "memory");
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void ldsm_x4(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {  // a * (b.lo, b.lo)
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {  // a * (b.hi, b.hi)
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t opaque(uint32_t v) {  // keeps a power-of-two multiply an IMAD (FMA pipe)
  asm volatile("" : "+r"(v));
  return v;
}

// One weight word -> the A fragment {a01, a23, a45, a67} of its 16-row block (e2m1 * 2^-126 in bf16, as Marlin's
// dequant<nv_bfloat162, kFE2M1f, true>). Pairs (p_i, p_i+4) of nibbles: p0 rows g, k 2t..; p1 rows g, k 2t+8..;
// p2 rows g+8, k 2t..; p3 rows g+8, k 2t+8...
template <bool kPrescatter>
__device__ __forceinline__ void decode(uint32_t q, uint32_t& a01, uint32_t& a23, uint32_t& a45, uint32_t& a67, uint32_t k16) {
  if constexpr (kPrescatter) {
    constexpr uint32_t M = 0x81C081C0u;
    a01 = q & M;
    a23 = (q * k16) & M;
    a45 = __funnelshift_l(q, q, 10) & M;
    a67 = (__funnelshift_l(q, q, 6) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
  } else {  // Marlin's bit order: sign and payload of a nibble need different shifts
    a01 = ((q << 12) & 0x80008000u) | ((q << 6) & 0x01C001C0u);
    a45 = ((q << 8) & 0x80008000u) | ((q << 2) & 0x01C001C0u);
    a23 = ((q << 4) & 0x80008000u) | ((q >> 2) & 0x01C001C0u);
    a67 = (q & 0x80008000u) | ((q >> 6) & 0x01C001C0u);
  }
}
// Marlin's dequant_fp8_scales<nv_bfloat162> on a lane's 4 scale bytes: bytes 0 and 2 -> even, 1 and 3 -> odd.
// A lane's 8 bytes of a tile row (nvfp4_marlin_process_scales layout) give blocks 0 and 1 (lo), 2 and 3 (hi), each
// as (scale of row g, scale of row g + 8).
__device__ __forceinline__ void decode_scales(uint32_t q, uint32_t& even, uint32_t& odd) {
  odd = ((q >> 1) & 0x40004000u) | ((q >> 4) & 0x07F007F0u);
  even = ((q << 7) & 0x40004000u) | ((q << 4) & 0x07F007F0u);
}
__device__ __forceinline__ float bf16r(float v) { return __bfloat162float(__float2bfloat16(v)); }

template <bool kPrescatter>
__global__ void __launch_bounds__(kThreads + 32, 1)
    moe_small_kernel(const __grid_constant__ CUtensorMap tc13, const __grid_constant__ CUtensorMap tc2,
                     const __grid_constant__ CUtensorMap ts13, const __grid_constant__ CUtensorMap ts2,
                     const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  Smem& S = *reinterpret_cast<Smem*>(smem_raw);
  unsigned char* ring = smem_raw + ((sizeof(Smem) + 1023) / 1024) * 1024;
  float* red = reinterpret_cast<float*>(ring + (std::size_t)kSlots * kSlotBytes);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int G = gridDim.x, c = blockIdx.x;
  const int E = p.M * 8;
  const int par = (ld_acquire(p.ctr) / G) & 1;
  int* const done = p.done2 + par * kMaxJobs;

  // ---- routing: every CTA builds the same tables (entries of an expert in increasing entry order)
  if (tid < kLocal) { S.count[tid] = 0; S.run[tid] = 0; }
  if (tid == 0) {
    for (int i = 0; i < kSlots; ++i) { mbar_init(&S.full[i], 1); mbar_init(&S.empty[i], kWarps); }
    for (int i = 0; i < 16; ++i) S.relq[i] = 0;
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  __syncthreads();
  for (int i = tid; i < E; i += kThreads + 32) {
    const int e = __ldg(p.ids + i);
    if (e >= 0 && e < kLocal) atomicAdd(&S.count[e], 1);
  }
  __syncthreads();
  if (tid == 0) {
    int o = 0, nj = 0;
    for (int e = 0; e < kLocal; ++e) {
      S.off[e] = o;
      const int n = S.count[e];
      for (int s = 0; s < n; s += 16) { S.jE[nj] = e; S.jS[nj] = o + s; S.jN[nj] = min(16, n - s); ++nj; }
      o += n;
    }
    S.njobs = nj;
    S.UA = nj * kUnitsA;
    S.U = nj * (kUnitsA + kUnitsB);
  }
  __syncthreads();
  if (warp == 0) {
    for (int b = 0; b < E; b += 32) {
      const int i = b + lane;
      const int e = i < E ? __ldg(p.ids + i) : -1;
      const bool ok = e >= 0 && e < kLocal;
      const unsigned m = __match_any_sync(0xffffffffu, e);
      const int rank = __popc(m & ((1u << lane) - 1u));
      int pos = -1;
      if (ok) { pos = S.off[e] + S.run[e] + rank; S.list[pos] = (short)i; }
      if (i < E) S.rpos[i] = (short)pos;
      __syncwarp();
      if (ok && rank == 0) S.run[e] += __popc(m);
      __syncwarp();
    }
  }
  __syncthreads();
  const int UA = S.UA, U = S.U;

  if (warp == kWarps) {
    // ---- producer: per stage two code boxes and two scale boxes (TMA), then the job's token rows
    if (lane == 0) {
      int n = 0, rel_n = 0;
      auto service = [&]() {  // one queued phase A release: the consumers' stores precede it (their barrier)
        const int v = *reinterpret_cast<volatile int*>(&S.relq[rel_n & 15]);
        if (v != 0) {
          __threadfence();
          atomicAdd(done + (v - 1), 1);
          *reinterpret_cast<volatile int*>(&S.relq[rel_n & 15]) = 0;
          ++rel_n;
        }
      };
      for (int g = c; g < U; g += G) {
        const bool pb = g >= UA;
        const int h = pb ? g - UA : g;
        const int j = h / (pb ? kUnitsB : kUnitsA), u = h % (pb ? kUnitsB : kUnitsA);
        const int e = S.jE[j], jn = S.jN[j], js = S.jS[j];
        const int nt0 = pb ? 2 * u : u, nt1 = pb ? 2 * u + 1 : 64 + u;
        const CUtensorMap* tc = pb ? &tc2 : &tc13;
        const CUtensorMap* ts = pb ? &ts2 : &ts13;
        for (int st = 0; st < kStages; ++st, ++n) {
          const int s = n % kSlots;
          if (n >= kSlots) { while (!mbar_test(&S.empty[s], ((n / kSlots) - 1) & 1)) { service(); __nanosleep(40); } }
          unsigned char* slot = ring + (std::size_t)s * kSlotBytes;
          mbar_expect_tx(&S.full[s], kStageBytes + jn * 1024);
          tma_3d(slot, tc, nt0 * 128, st * 32, e, &S.full[s]);
          tma_3d(slot + kCodeTile, tc, nt1 * 128, st * 32, e, &S.full[s]);
          tma_3d(slot + 2 * kCodeTile, ts, nt0 * 64, st * 32, e, &S.full[s]);
          tma_3d(slot + 2 * kCodeTile + kScaleTile, ts, nt1 * 64, st * 32, e, &S.full[s]);
          if (pb && st == 0) {  // the weights are in flight; the intermediate rows need the job's phase A
            while (ld_acquire(done + j) < kUnitsA) { service(); __nanosleep(64); }
            asm volatile("fence.proxy.async.global;\n" ::: "memory");
          }
          for (int r = 0; r < jn; ++r) {
            const __nv_bfloat16* src = pb ? p.inter + (std::size_t)(js + r) * kHidden + st * 512
                                          : p.x + (std::size_t)(S.list[js + r] >> 3) * kHidden + st * 512;
            bulk_copy(slot + kStageBytes + r * kXRow, src, 1024, &S.full[s]);
          }
        }
      }
      int nA = 0;
      for (int g = c; g < UA; g += G) ++nA;
      while (rel_n < nA) { service(); __nanosleep(100); }
    }
  } else {
    // ---- consumers: warp = (k quarter kq, tile tt)
    const int g8 = lane >> 2, t4 = lane & 3;
    const int tt = warp & 1, kq = warp >> 1;
    const uint32_t k16 = opaque(16u);
    int n = 0, qn = 0;
    for (int g = c; g < U; g += G) {
      const bool pb = g >= UA;
      const int h = pb ? g - UA : g;
      const int j = h / (pb ? kUnitsB : kUnitsA), u = h % (pb ? kUnitsB : kUnitsA);
      const int e = S.jE[j], jn = S.jN[j], js = S.jS[j];
      const bool two = jn > 8;
      float acc[4][4], acc1[4][4];
#pragma unroll
      for (int b = 0; b < 4; ++b)
#pragma unroll
        for (int i = 0; i < 4; ++i) { acc[b][i] = 0.f; acc1[b][i] = 0.f; }
      auto stages = [&](auto two_t) {
        constexpr bool TWO = decltype(two_t)::value;
        for (int st = 0; st < kStages; ++st, ++n) {
          const int s = n % kSlots;
          mbar_wait(&S.full[s], (n / kSlots) & 1);
          const unsigned char* slot = ring + (std::size_t)s * kSlotBytes;
          const unsigned char* cq = slot + tt * kCodeTile + (kq * 8) * 512 + lane * 16;
          const unsigned char* sq = slot + 2 * kCodeTile + tt * kScaleTile + (kq * 8) * 64 + g8 * 8;
          // ldmatrix rows: lane gives token row (lane & 7) of matrix (lane >> 3): k half (m & 1), step (m >> 1)
          const uint32_t xa = smem_u32(slot + kStageBytes) + (lane & 7) * kXRow + ((lane >> 3) & 1) * 16 +
                              (lane >> 4) * 32 + kq * 256;
#pragma unroll
          for (int pr = 0; pr < 4; ++pr) {
            uint32_t xr[4], xr1[4] = {0u, 0u, 0u, 0u};
            ldsm_x4(xr, xa + pr * 64);
            if (TWO) ldsm_x4(xr1, xa + 8 * kXRow + pr * 64);
#pragma unroll
            for (int hs = 0; hs < 2; ++hs) {
              const int step = 2 * pr + hs;
              const uint4 q4 = *reinterpret_cast<const uint4*>(cq + step * 512);
              const uint2 s8 = *reinterpret_cast<const uint2*>(sq + step * 64);
              uint32_t sc[4];
              decode_scales(s8.x, sc[0], sc[1]);
              decode_scales(s8.y, sc[2], sc[3]);
              const uint32_t qs[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
              for (int b = 0; b < 4; ++b) {
                uint32_t d01, d23, d45, d67;
                decode<kPrescatter>(qs[b], d01, d23, d45, d67, k16);
                const uint32_t a0 = bmul2l(d01, sc[b]), a1 = bmul2h(d23, sc[b]), a2 = bmul2l(d45, sc[b]),
                               a3 = bmul2h(d67, sc[b]);
                mma_bf16(acc[b], a0, a1, a2, a3, xr[2 * hs], xr[2 * hs + 1]);
                if (TWO) mma_bf16(acc1[b], a0, a1, a2, a3, xr1[2 * hs], xr1[2 * hs + 1]);
              }
            }
          }
          __syncwarp();
          if (lane == 0) mbar_arrive(&S.empty[s]);
        }
      };
      if (two) stages(std::true_type{}); else stages(std::false_type{});
      // ---- unit epilogue: partials to red[kq][token][row], then all consumer threads finish the unit
      {
        float* rk = red + kq * kRedQuarter;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          const int r0 = tt * 64 + b * 16 + g8, r1 = r0 + 8, t0 = 2 * t4;
          rk[t0 * kRedStride + r0] = acc[b][0]; rk[(t0 + 1) * kRedStride + r0] = acc[b][1];
          rk[t0 * kRedStride + r1] = acc[b][2]; rk[(t0 + 1) * kRedStride + r1] = acc[b][3];
          if (two) {
            rk[(t0 + 8) * kRedStride + r0] = acc1[b][0]; rk[(t0 + 9) * kRedStride + r0] = acc1[b][1];
            rk[(t0 + 8) * kRedStride + r1] = acc1[b][2]; rk[(t0 + 9) * kRedStride + r1] = acc1[b][3];
          }
        }
      }
      asm volatile("bar.sync 1, %0;\n" ::"n"(kThreads) : "memory");
      if (!pb) {
        const float gs = __bfloat162float(p.gs13[e]);
        const int col = tid & 63, tq = tid >> 6;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int t = tq + 4 * k;
          if (t < jn) {
            float ga = 0.f, up = 0.f;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              ga += red[q * kRedQuarter + t * kRedStride + col];
              up += red[q * kRedQuarter + t * kRedStride + 64 + col];
            }
            const float hg = bf16r(bf16r(ga) * gs), hu = bf16r(bf16r(up) * gs);  // Marlin: bf16(acc) * gs in bf16
            p.inter[(std::size_t)(js + t) * kHidden + u * 64 + col] = __float2bfloat16(hg / (1.f + __expf(-hg)) * hu);
          }
        }
      } else {
        const float gs = __bfloat162float(p.gs2[e]);
        const int row = tid & 127, tq = tid >> 7;
        const int orow = u * 128 + row;
        const float nw = __bfloat162float(p.norm_w[orow]);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int t = tq + 2 * k;
          float sq = 0.f;
          if (t < jn) {
            float y = 0.f;
#pragma unroll
            for (int q = 0; q < 4; ++q) y += red[q * kRedQuarter + t * kRedStride + row];
            const float yb = bf16r(bf16r(y) * gs);
            p.ybuf[(std::size_t)(js + t) * kHidden + orow] = __float2bfloat16(yb);
            const float yw = yb * nw;  // stock: y = x * w, then the sum of y * y
            sq = yw * yw;
          }
#pragma unroll
          for (int o = 1; o < 32; o <<= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
          if (lane == 0) S.wsum[warp][k] = sq;
        }
      }
      asm volatile("bar.sync 1, %0;\n" ::"n"(kThreads) : "memory");
      if (pb && tid < 16 && tid < jn) {  // fixed order: the token's four warps here, the units in the final pass
        const int t = tid, h2 = (t & 1) * 4, k = t >> 1;
        p.ssp[(std::size_t)(js + t) * kUnitsB + u] = (S.wsum[h2][k] + S.wsum[h2 + 1][k]) + (S.wsum[h2 + 2][k] + S.wsum[h2 + 3][k]);
      }
      if (!pb && tid == 0) {  // release this unit to the job's phase B (through the producer lane)
        while (*reinterpret_cast<volatile int*>(&S.relq[qn & 15]) != 0) __nanosleep(100);
        __threadfence_block();
        *reinterpret_cast<volatile int*>(&S.relq[qn & 15]) = j + 1;
        ++qn;
      }
    }
  }
  __syncthreads();
  // ---- grid barrier: a generation counter that is never reset (launches alternate parity halves)
  if (tid == 0) {
    __threadfence();
    const int old = atomicAdd(p.ctr, 1);
    const int target = (old / G + 1) * G;
    while (ld_acquire(p.ctr) < target) {
    }
  }
  __syncthreads();
  {
    int* dn = p.done2 + (par ^ 1) * kMaxJobs;
    for (int i = c * (kThreads + 32) + tid; i < kMaxJobs; i += G * (kThreads + 32)) dn[i] = 0;
  }
  // ---- final: out[t] = sum over local slots of w * (y * nw) * rsqrt(mean((y * nw)^2) + eps), as stock (weight first)
  for (int t = c; t < p.M; t += G) {
    if (tid < kThreads) {
      const int col0 = tid * 16;
      float acc[16], nw[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) acc[i] = 0.f;
      {
        const uint4* nwp = reinterpret_cast<const uint4*>(p.norm_w + col0);
        uint4 a = nwp[0], b = nwp[1];
        const __nv_bfloat16* ha = reinterpret_cast<const __nv_bfloat16*>(&a);
        const __nv_bfloat16* hb = reinterpret_cast<const __nv_bfloat16*>(&b);
#pragma unroll
        for (int i = 0; i < 8; ++i) { nw[i] = __bfloat162float(ha[i]); nw[8 + i] = __bfloat162float(hb[i]); }
      }
      for (int sl = 0; sl < 8; ++sl) {
        const int pos = S.rpos[t * 8 + sl];
        if (pos < 0) continue;
        const float s = __ldg(p.topk_w + t * 8 + sl);
        float ssum = 0.f;
        const float4* sp = reinterpret_cast<const float4*>(p.ssp + (std::size_t)pos * kUnitsB);
#pragma unroll
        for (int i = 0; i < kUnitsB / 4; ++i) { const float4 v = sp[i]; ssum += (v.x + v.y) + (v.z + v.w); }
        const float r = rsqrtf(ssum / (float)kHidden + p.eps);
        const uint4* yp = reinterpret_cast<const uint4*>(p.ybuf + (std::size_t)pos * kHidden + col0);
        uint4 a = yp[0], b = yp[1];
        const __nv_bfloat16* ha = reinterpret_cast<const __nv_bfloat16*>(&a);
        const __nv_bfloat16* hb = reinterpret_cast<const __nv_bfloat16*>(&b);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          acc[i] += ((__bfloat162float(ha[i]) * nw[i]) * r) * s;
          acc[8 + i] += ((__bfloat162float(hb[i]) * nw[8 + i]) * r) * s;
        }
      }
      uint4 o[2];
      __nv_bfloat16* ho = reinterpret_cast<__nv_bfloat16*>(o);
#pragma unroll
      for (int i = 0; i < 16; ++i) ho[i] = __float2bfloat16(acc[i]);
      uint4* op = reinterpret_cast<uint4*>(p.out + (std::size_t)t * kHidden + col0);
      op[0] = o[0];
      op[1] = o[1];
    }
  }
}

// cuTensorMapEncodeTiled through the runtime's driver entry point (as kvcacheio/hicache_tma.cuh does), so the module
// needs no -lcuda.
inline PFN_cuTensorMapEncodeTiled_v12000 encode_tiled_fn() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = [] {
    void* sym = nullptr;
    cudaDriverEntryPointQueryResult status;
    host::RuntimeDeviceCheck(
        cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &sym, 12000, cudaEnableDefault, &status));
    host::RuntimeCheck(status == cudaDriverEntryPointSuccess && sym != nullptr, "cuTensorMapEncodeTiled unavailable");
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(sym);
  }();
  return fn;
}

// A box is one n-tile's 32 k-tiles of one expert: codes int32 [experts, K/16, 2N], scales bytes [experts, K/16, N].
inline CUtensorMap encode_box(const tvm::ffi::TensorView& t, CUtensorMapDataType dt, int elem, uint32_t box0) {
  CUtensorMap tm;
  cuuint64_t gdim[3] = {(cuuint64_t)t.size(2), (cuuint64_t)t.size(1), (cuuint64_t)t.size(0)};
  cuuint64_t gstride[2] = {(cuuint64_t)t.stride(1) * elem, (cuuint64_t)t.stride(0) * elem};
  cuuint32_t box[3] = {box0, 32, 1};
  cuuint32_t estr[3] = {1, 1, 1};
  const CUresult r = encode_tiled_fn()(&tm, dt, 3, t.data_ptr(), gdim, gstride, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                       CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                       CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  host::RuntimeCheck(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", static_cast<int>(r));
  return tm;
}

}  // namespace muse_spark_moe_small

template <bool kPrescatter>
void muse_spark_nvfp4_moe_small(
    tvm::ffi::TensorView x,         // [M, 4096] bf16, the pre-expert-normed hidden states
    tvm::ffi::TensorView ids,       // [M, 8] int32 local expert ids (-1 when not on this GPU)
    tvm::ffi::TensorView topk_w,    // [M, 8] fp32
    tvm::ffi::TensorView w13,       // [32, 256, 16384] int32 Marlin codes
    tvm::ffi::TensorView w2,        // [32, 256, 8192] int32
    tvm::ffi::TensorView s13,       // [32, 256, 8192] uint8 Marlin scale bytes
    tvm::ffi::TensorView s2,        // [32, 256, 4096] uint8
    tvm::ffi::TensorView gs13,      // [32] bf16 Marlin global scales
    tvm::ffi::TensorView gs2,       // [32] bf16
    tvm::ffi::TensorView norm_w,    // [4096] bf16 effective post-expert norm weight
    tvm::ffi::TensorView inter,     // [kMaxEntries, 4096] bf16 workspace
    tvm::ffi::TensorView ybuf,      // [kMaxEntries, 4096] bf16 workspace
    tvm::ffi::TensorView ssp,       // [kMaxEntries, 32] fp32 workspace
    tvm::ffi::TensorView done,      // [2 * kMaxJobs] int32 workspace, zero before the first launch
    tvm::ffi::TensorView ctr,       // [>= 1] int32 workspace, zero before the first launch
    tvm::ffi::TensorView out,       // [M, 4096] bf16
    double eps) {
  using namespace host;
  namespace ms = muse_spark_moe_small;

  SymbolicSize M{"num_tokens"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();
  TensorMatcher({M, ms::kHidden}).with_dtype<bf16_t>().with_device(device_).verify(x);
  TensorMatcher({M, 8}).with_dtype<int32_t>().with_device(device_).verify(ids);
  TensorMatcher({M, 8}).with_dtype<fp32_t>().with_device(device_).verify(topk_w);
  TensorMatcher({ms::kLocal, 256, 16384}).with_dtype<int32_t>().with_device(device_).verify(w13);
  TensorMatcher({ms::kLocal, 256, 8192}).with_dtype<int32_t>().with_device(device_).verify(w2);
  TensorMatcher({ms::kLocal, 256, 8192}).with_dtype<uint8_t>().with_device(device_).verify(s13);
  TensorMatcher({ms::kLocal, 256, 4096}).with_dtype<uint8_t>().with_device(device_).verify(s2);
  TensorMatcher({ms::kLocal}).with_dtype<bf16_t>().with_device(device_).verify(gs13);
  TensorMatcher({ms::kLocal}).with_dtype<bf16_t>().with_device(device_).verify(gs2);
  TensorMatcher({ms::kHidden}).with_dtype<bf16_t>().with_device(device_).verify(norm_w);
  TensorMatcher({ms::kMaxEntries, ms::kHidden}).with_dtype<bf16_t>().with_device(device_).verify(inter);
  TensorMatcher({ms::kMaxEntries, ms::kHidden}).with_dtype<bf16_t>().with_device(device_).verify(ybuf);
  TensorMatcher({ms::kMaxEntries, ms::kUnitsB}).with_dtype<fp32_t>().with_device(device_).verify(ssp);
  TensorMatcher({2 * ms::kMaxJobs}).with_dtype<int32_t>().with_device(device_).verify(done);
  TensorMatcher({M, ms::kHidden}).with_dtype<bf16_t>().with_device(device_).verify(out);
  const int num_tokens = static_cast<int>(M.unwrap());
  RuntimeCheck(num_tokens <= ms::kMaxTokens, "muse_spark_nvfp4_moe_small takes up to ", ms::kMaxTokens, " tokens");
  if (num_tokens == 0) return;
  const DLDevice device = device_.unwrap();

  const CUtensorMap tc13 = ms::encode_box(w13, CU_TENSOR_MAP_DATA_TYPE_INT32, 4, 128);
  const CUtensorMap tc2 = ms::encode_box(w2, CU_TENSOR_MAP_DATA_TYPE_INT32, 4, 128);
  const CUtensorMap ts13 = ms::encode_box(s13, CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, 64);
  const CUtensorMap ts2 = ms::encode_box(s2, CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, 64);
  const ms::Params params{
      .x = static_cast<const __nv_bfloat16*>(x.data_ptr()),
      .ids = static_cast<const int*>(ids.data_ptr()),
      .topk_w = static_cast<const float*>(topk_w.data_ptr()),
      .gs13 = static_cast<const __nv_bfloat16*>(gs13.data_ptr()),
      .gs2 = static_cast<const __nv_bfloat16*>(gs2.data_ptr()),
      .norm_w = static_cast<const __nv_bfloat16*>(norm_w.data_ptr()),
      .inter = static_cast<__nv_bfloat16*>(inter.data_ptr()),
      .ybuf = static_cast<__nv_bfloat16*>(ybuf.data_ptr()),
      .ssp = static_cast<float*>(ssp.data_ptr()),
      .done2 = static_cast<int*>(done.data_ptr()),
      .ctr = static_cast<int*>(ctr.data_ptr()),
      .out = static_cast<__nv_bfloat16*>(out.data_ptr()),
      .eps = static_cast<float>(eps),
      .M = num_tokens,
  };

  auto kernel = ms::moe_small_kernel<kPrescatter>;
  int sms = 0;
  RuntimeDeviceCheck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device.device_id));
  static bool attr_set = false;  // per process; the kernel's shared memory need is fixed
  if (!attr_set) {
    RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)ms::smem_bytes()));
    attr_set = true;
  }
  // One CTA per SM, launched cooperatively: the grid barrier and the phase handoff need every CTA resident.
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(sms);
  config.blockDim = dim3(ms::kThreads + 32);
  config.dynamicSmemBytes = ms::smem_bytes();
  config.stream = LaunchKernel::resolve_device(device);
  cudaLaunchAttribute attrs[1];
  attrs[0].id = cudaLaunchAttributeCooperative;
  attrs[0].val.cooperative = 1;
  config.attrs = attrs;
  config.numAttrs = 1;
  RuntimeDeviceCheck(cudaLaunchKernelEx(&config, kernel, tc13, tc2, ts13, ts2, params));
}

}  // namespace sglang
