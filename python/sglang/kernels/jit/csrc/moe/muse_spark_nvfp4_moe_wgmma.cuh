// Muse Spark NVFP4 routed experts for verify batches of 33-256 tokens per GPU on SM90. Same contract as
// muse_spark_nvfp4_moe_small.cuh (the Marlin weights that prepare_moe_nvfp4_layer_for_marlin leaves in memory; the
// gate/up GEMM, SiLU * up, the down GEMM, the post-expert RMSNorm (weight first) and the routing-weighted sum over
// this GPU's experts, before the expert all-reduce), with both GEMMs on register-sourced wgmma.
//
// Why a second kernel: the mma.sync kernel runs 16-token jobs and re-reads each job's token slice per 16 weight
// rows, so above 32 tokens a hot expert streams its weights once per 16 tokens and its consumers become the bound.
// Here a job is up to 64 tokens (the wgmma N) and the decoded weights go from registers to the tensor cores.
//
// Layout and work split:
//  - A Marlin tile is 16 (K) x 64 (N), 512 B; a lane's 16 bytes are the m16n8k16 A fragments of the tile's four
//    16-row blocks for one k16 step, its 8 scale bytes of the tile row the blocks' (row g, row g + 8) scales. A
//    register-sourced wgmma m64nNk16 takes rows 16 w .. 16 w + 15 from warp w of the warpgroup, so a warpgroup covers
//    two tiles per k16 step: warps 0, 1 tile X, warps 2, 3 tile Y, each warp half of the lane's granule (blocks
//    2 (w & 1) and 2 (w & 1) + 1, one 8-byte load) and two wgmmas, one per block (two accumulator sets).
//  - A unit is 256 output rows (4 Marlin n-tiles) of one job over the full K; warpgroup h takes tile h of each of two
//    2-tile boxes. Phase A unit u: gate tiles 2u, 2u + 1 and up tiles 64 + 2u, 64 + 2u + 1, so a warpgroup holds a
//    gate tile and its up tile, and the gate and up warps holding the same blocks exchange half of their values
//    through shared memory to form SiLU(gate) * up. Phase B unit u: down tiles 4u .. 4u + 3. 32 + 16 units per job.
//  - A stage is 16 k-tiles (256 K) of the unit's tiles: two TMA 4-D boxes of codes and two of scales (36 KB, read
//    from the Marlin tensors as they are) plus the job's token slice as a K-major, 128-byte-swizzled tile (the wgmma
//    B operand) from a route-ordered copy of x gathered at kernel start (phase A) or from the intermediate rows
//    (phase B). Three 68 KB ring slots; to fit them, the routing scratch lives in the ring and exchange areas and the
//    entry -> route table in global memory.
//  - 384 threads: one producer warpgroup (one lane issues the copies) hands its registers to the two consumer
//    warpgroups with setmaxnreg. Two k16 steps (four wgmmas) per commit group with one group in flight (A fragments
//    double-buffered). ptxas keeps the wgmmas pipelined only if a stage slot is released by a predicated all-lane
//    arrive (a divergent lane-0 arrive inside the in-flight window serializes every wgmma) and if each N (8, 16, 32,
//    64 tokens) has its own accumulators and epilogue (accumulators shared across N serialize too).
//  - Decode, scales and rounding as the mma.sync kernel, so as Marlin and the stock path. The norm's sums of squares
//    are per-unit partials summed in a fixed order, so repeat runs are bit-identical.
//  - Two grid barriers per launch (the gathered x is complete; every unit is done), and phase B of a job waits for
//    its phase A units (a per-job counter). The launch is cooperative, so every CTA is resident before any waits.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>

#include <cstdint>

namespace sglang {

namespace muse_spark_moe_wgmma {

constexpr int kHidden = 4096, kLocal = 32;
constexpr int kConsumerWarpgroups = 2, kConsumerWarps = 4 * kConsumerWarpgroups, kConsumerThreads = kConsumerWarps * 32;
constexpr int kThreads = kConsumerThreads + 128;        // plus one producer warpgroup (setmaxnreg moves whole warpgroups)
constexpr int kConsumerRegs = 232, kProducerRegs = 40;  // 2 x 128 x 232 + 128 x 40 <= 64K registers
constexpr int kKTiles = 16;                             // Marlin k-tiles (16 K each) per stage
constexpr int kStageK = kKTiles * 16;
constexpr int kStages = kHidden / kStageK;              // stages per unit
constexpr int kCodeBox = 2 * kKTiles * 512;             // 2 n-tiles x kKTiles k-tiles, smem [k-tile][tile][512 B]
constexpr int kScaleBox = 2 * kKTiles * 64;             // smem [k-tile][tile][64 B]
constexpr int kWeightBytes = 2 * kCodeBox + 2 * kScaleBox;
constexpr int kGroupSteps = 2;                          // k16 steps per wgmma commit group
constexpr int kJobTokens = 64;                          // tokens per job (wgmma N <= 64)
constexpr int kXChunks = kStageK / 64;                  // 64-K chunks of the token tile per stage
constexpr int kXBytes = kJobTokens * kStageK * 2;
constexpr int kSlotBytes = kWeightBytes + kXBytes, kSlots = 3;
constexpr int kUnitsA = 32, kUnitsB = 16;               // 256-row units per job
constexpr int kMaxTokens = 256, kMaxEntries = kMaxTokens * 8, kMaxJobs = kLocal + kMaxEntries / kJobTokens;
constexpr int kXchgWords = 16;                          // bf16x2 words per thread per exchanged accumulator set (N 64)
constexpr int kXchgBytes = kConsumerWarpgroups * 2 * 2 * kXchgWords * 32 * 4;  // [wg][pair][dir][word][lane]
constexpr unsigned long long kEvictFirst = 0x12F0000000000000ull;
static_assert(kSlotBytes % 1024 == 0 && kWeightBytes % 1024 == 0, "128B-swizzled token tiles need 1 KB alignment");
static_assert(kHidden % kStageK == 0 && kStageK % 64 == 0 && kKTiles % kGroupSteps == 0, "stage K");

struct Params {
  const __nv_bfloat16* x;           // [M][4096]
  __nv_bfloat16* xg;                // [kMaxEntries][4096] route-ordered copy of x
  const int* ids;                   // [M][8] local expert ids, -1 (or any value outside [0, 32)) when not local
  const float* topk_w;              // [M][8]
  const __nv_bfloat16* gs13;        // [32] Marlin-processed global scales
  const __nv_bfloat16* gs2;         // [32]
  const __nv_bfloat16* norm_w;      // [4096] effective post-expert norm weight
  __nv_bfloat16* inter;             // [kMaxEntries][4096]
  __nv_bfloat16* ybuf;              // [kMaxEntries][4096]
  float* ssp;                       // [kMaxEntries][kUnitsB] sums of squares per phase B unit
  short* rposg;                     // [kMaxEntries] entry -> route position, -1 if not local (CTA 0 writes it)
  int* done2;                       // [2][kMaxJobs] phase A units done per job, the launch's parity half is zero at entry
  int* ctr;                         // grid barrier generation counter (two barriers per launch)
  __nv_bfloat16* out;               // [M][4096]
  float eps;
  int M;
};

struct Smem {
  uint64_t full[kSlots], empty[kSlots];
  int count[kLocal], off[kLocal], run[kLocal];
  int njobs, UA, U;
  short jE[kMaxJobs], jS[kMaxJobs], jN[kMaxJobs];
  int ucnt[16];                     // per phase A unit of this CTA (ring of 16): consumer warps whose stores are done
  float sq[2][kConsumerWarps][kJobTokens];  // phase B: per-warp sums of squares per token, two units deep
};

inline constexpr std::size_t smem_bytes() {
  return ((sizeof(Smem) + 1023) / 1024) * 1024 + (std::size_t)kSlots * kSlotBytes + (std::size_t)kXchgBytes;
}

// Register-sourced wgmma m64nNk16, bf16 in, fp32 accumulate, B K-major from a shared memory descriptor; one
// specialization per n8-tile count (N = 8, 16, 32, 64 tokens).
template <int kTiles>
struct Wgmma;
template <>
struct Wgmma<1> {
  static __device__ __forceinline__ void mma(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 1, 1, 1, 0;\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <>
struct Wgmma<2> {
  static __device__ __forceinline__ void mma(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, "
                 "{%8, %9, %10, %11}, %12, 1, 1, 1, 0;\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <>
struct Wgmma<4> {
  static __device__ __forceinline__ void mma(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, "
                 "%8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 1, 1, 1, 0;\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                   "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <>
struct Wgmma<8> {
  static __device__ __forceinline__ void mma(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, "
                 "%8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, "
                 "%24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 1, 1, 1, 0;\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                   "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                   "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
                   "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};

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
// Every consumer lane arrives (the barrier counts kConsumerThreads), predicated rather than branched: see the header.
__device__ __forceinline__ void mbar_arrive_if(uint64_t* bar, bool pred) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %1, 0;\n@p mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n"
               ::"r"(smem_u32(bar)), "r"((int)pred) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void tma_4d(void* dst, const CUtensorMap* tm, int c0, int c1, int c2, int c3, uint64_t* bar) {
  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
               "[%0], [%1, {%2, %3, %4, %5}], [%6], %7;\n"
               ::"r"(smem_u32(dst)), "l"(reinterpret_cast<uint64_t>(tm)), "r"(c0), "r"(c1), "r"(c2), "r"(c3),
                 "r"(smem_u32(bar)), "l"(kEvictFirst) : "memory");
}
__device__ __forceinline__ void tma_2d(void* dst, const CUtensorMap* tm, int k0, int row0, uint64_t* bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
               ::"r"(smem_u32(dst)), "l"(reinterpret_cast<uint64_t>(tm)), "r"(k0), "r"(row0), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {  // a * (b.lo, b.lo) in bf16
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {  // a * (b.hi, b.hi) in bf16
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}

// One weight word -> the A fragment {a01, a23, a45, a67} of its 16-row block (e2m1 * 2^-126 in bf16, as Marlin's
// dequant<nv_bfloat162, kFE2M1f, true>); the same code as muse_spark_nvfp4_moe_small.cuh. With kPrescatter
// (SGLANG_ENABLE_MARLIN_NVFP4_MOE_PRESCATTER, see marlin_utils_fp4.py) one rotation and mask per register, otherwise
// Marlin's own bit order. k16 is an opaque 16, so the rotation by 4 stays an IMAD.
template <bool kPrescatter>
__device__ __forceinline__ void decode(uint32_t q, uint32_t& a01, uint32_t& a23, uint32_t& a45, uint32_t& a67, uint32_t k16) {
  if constexpr (kPrescatter) {
    constexpr uint32_t M = 0x81C081C0u;
    a01 = q & M;
    a23 = (q * k16) & M;  // rotl 4 (the kept bits never wrap)
    a45 = __funnelshift_l(q, q, 10) & M;
    a67 = (__funnelshift_l(q, q, 6) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
  } else {  // Marlin's bit order: sign and payload of a nibble need different shifts
    a01 = ((q << 12) & 0x80008000u) | ((q << 6) & 0x01C001C0u);
    a45 = ((q << 8) & 0x80008000u) | ((q << 2) & 0x01C001C0u);
    a23 = ((q << 4) & 0x80008000u) | ((q >> 2) & 0x01C001C0u);
    a67 = (q & 0x80008000u) | ((q >> 6) & 0x01C001C0u);
  }
}
// Marlin's dequant_fp8_scales<nv_bfloat162> on a lane's 4 scale bytes: bytes 0 and 2 -> even, 1 and 3 -> odd, each
// as (scale of row g, scale of row g + 8). kFastScales: the same values from one byte permute and one IMAD, exact only
// when every scale byte of the layer has bit 7 set ((b << 4) + 0x3800 == ((b << 7) & 0x4000) | ((b << 4) & 0x07F0)).
template <bool kFastScales>
__device__ __forceinline__ void decode_scales(uint32_t q, uint32_t& even, uint32_t& odd, uint32_t k16) {
  if constexpr (kFastScales) {
    even = __byte_perm(q, 0u, 0x4240) * k16 + 0x38003800u;
    odd = __byte_perm(q, 0u, 0x4341) * k16 + 0x38003800u;
  } else {
    odd = ((q >> 1) & 0x40004000u) | ((q >> 4) & 0x07F007F0u);
    even = ((q << 7) & 0x40004000u) | ((q << 4) & 0x07F007F0u);
  }
}
__device__ __forceinline__ float bf16r(float v) { return __bfloat162float(__float2bfloat16(v)); }
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  __nv_bfloat162 r = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&r);
}
// Global unit g -> (phase B?, job, unit within the phase): all phase A units first, then all phase B units.
__device__ __forceinline__ void unit_of(int g, int UA, bool& pb, int& j, int& u) {
  pb = g >= UA;
  const int h = pb ? g - UA : g;
  j = h / (pb ? kUnitsB : kUnitsA);
  u = h % (pb ? kUnitsB : kUnitsA);
}
// A generation counter that is never reset: each launch passes two barriers, so it starts at a multiple of 2 G.
__device__ __forceinline__ void grid_barrier(int* ctr, int G) {
  __threadfence();
  const int old = atomicAdd(ctr, 1);
  const int target = (old / G + 1) * G;
  while (ld_acquire(ctr) < target) {
  }
}

// All stages of one unit for a job of kTiles n8-tiles: this warpgroup's 2 Marlin tiles x 4096 K. Per k16 step a warp
// loads its half of the tile granule (8 bytes: blocks 2 (w & 1) and 2 (w & 1) + 1) and its 4 scale bytes, forms two A
// fragments, and the warpgroup issues two wgmmas (one per accumulator set). kGroupSteps steps per commit group, one
// group in flight across groups and stages; a stage's slot is released after the next stage's first commit and wait.
template <int kTiles, bool kPrescatter, bool kFastScales>
__device__ __forceinline__ void unit_stages(Smem& S, unsigned char* ring, int& n, float (*d)[kTiles * 4], int coff, int soff,
                                            int lane, uint32_t k16, int xstride) {
  uint32_t af[2][kGroupSteps][2][4];
  for (int st = 0; st < kStages; ++st, ++n) {
    const int s = n % kSlots;
    const int sprev = (n + kSlots - 1) % kSlots;  // the previous stage's slot
    mbar_wait(&S.full[s], (n / kSlots) & 1);
    const unsigned char* slot = ring + (std::size_t)s * kSlotBytes;
    const unsigned char* cq = slot + coff + lane * 16;        // + k-tile * 1024
    const unsigned char* sq = slot + soff + (lane >> 2) * 8;  // + k-tile * 128
    const uint32_t xbase = smem_u32(slot + kWeightBytes);
    // K-major B, 128-byte swizzle: start address >> 4, LBO 1 (unused), SBO 1024 B (8 rows x 128 B), layout bit 62
    const uint64_t desc0 = (uint64_t)((xbase >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
    uint2 q[kGroupSteps];
    uint32_t sw[kGroupSteps];
#pragma unroll
    for (int si = 0; si < kGroupSteps; ++si) {
      q[si] = *reinterpret_cast<const uint2*>(cq + si * 1024);
      sw[si] = *reinterpret_cast<const uint32_t*>(sq + si * 128);
    }
#pragma unroll
    for (int grp = 0; grp < kKTiles / kGroupSteps; ++grp) {
      uint2 qn[kGroupSteps];
      uint32_t swn[kGroupSteps];
#pragma unroll
      for (int si = 0; si < kGroupSteps; ++si) {  // the next group's codes and scales before this group's math
        qn[si] = q[si];
        swn[si] = sw[si];
        if (grp + 1 < kKTiles / kGroupSteps) {
          qn[si] = *reinterpret_cast<const uint2*>(cq + ((grp + 1) * kGroupSteps + si) * 1024);
          swn[si] = *reinterpret_cast<const uint32_t*>(sq + ((grp + 1) * kGroupSteps + si) * 128);
        }
      }
      uint32_t(*a)[2][4] = af[grp % 2];
#pragma unroll
      for (int si = 0; si < kGroupSteps; ++si) {
        uint32_t sv[2];
        decode_scales<kFastScales>(sw[si], sv[0], sv[1], k16);  // (row g, row g + 8) scales of this warp's two blocks
        const uint32_t qs[2] = {q[si].x, q[si].y};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          uint32_t d01, d23, d45, d67;
          decode<kPrescatter>(qs[j], d01, d23, d45, d67, k16);
          a[si][j][0] = bmul2l(d01, sv[j]);
          a[si][j][1] = bmul2h(d23, sv[j]);
          a[si][j][2] = bmul2l(d45, sv[j]);
          a[si][j][3] = bmul2h(d67, sv[j]);
        }
      }
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
      for (int si = 0; si < kGroupSteps; ++si) {
        const int kt = grp * kGroupSteps + si;
        const uint64_t desc = desc0 + (uint64_t)((((kt >> 2) * xstride) + (kt & 3) * 32) >> 4);
#pragma unroll
        for (int j = 0; j < 2; ++j) Wgmma<kTiles>::mma(d[j], a[si][j][0], a[si][j][1], a[si][j][2], a[si][j][3], desc);
      }
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
      if (grp == 0) mbar_arrive_if(&S.empty[sprev], st > 0);  // the previous stage's last group has retired
#pragma unroll
      for (int si = 0; si < kGroupSteps; ++si) { q[si] = qn[si]; sw[si] = swn[si]; }
    }
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  mbar_arrive_if(&S.empty[(n + kSlots - 1) % kSlots], true);
}

// One unit of a job of kTiles n8-tiles (N = 8 kTiles tokens, padded): the stages, then the epilogue. Warp w4 of
// warpgroup wg: tile X (box 0, w4 < 2) or Y (box 1), blocks 2 (w4 & 1) + j for accumulator set j; element
// 4 i + 2 hr + hh of set j is tile row 16 (2 (w4 & 1) + j) + g8 + 8 hr, token 8 i + 2 t4 + hh.
template <int kTiles, bool kPrescatter, bool kFastScales>
__device__ __forceinline__ void run_unit(const Params& p, Smem& S, unsigned char* ring, uint32_t* xchg, int& n, int& qn,
                                         int& qb, bool pb, int e, int u, int jn, int js, int wg, int warp, int lane,
                                         uint32_t k16, int xstride, int coff, int soff) {
  const int tid = warp * 32 + lane, w4 = warp & 3, g8 = lane >> 2, t4 = lane & 3;
  const int pair = w4 & 1;  // which half of the tile's blocks: {0, 1} or {2, 3}
  float d[2][kTiles * 4];
#pragma unroll
  for (int a = 0; a < 2; ++a)
#pragma unroll
    for (int i = 0; i < kTiles * 4; ++i) d[a][i] = 0.f;
  unit_stages<kTiles, kPrescatter, kFastScales>(S, ring, n, d, coff, soff, lane, k16, xstride);
  if (!pb) {
    // ---- phase A: X = gate tile 2u + wg, Y = up tile 64 + 2u + wg. Gate warp w4 (0, 1) and up warp w4 + 2 hold the
    // same blocks; the gate warp finishes set 0 (gets the up values), the up warp set 1 (gets the gate values).
    asm volatile("bar.sync %0, 128;\n" ::"r"(2 + wg) : "memory");  // the previous unit's exchange reads are done
    const float gs = __bfloat162float(p.gs13[e]);
    const bool gate_w = w4 < 2;
    uint32_t* X = xchg + (std::size_t)(wg * 2 + pair) * (2 * kXchgWords * 32);  // [dir][word][lane]
    {
      const int dir = gate_w ? 0 : 1;  // gate warps send set 1, up warps set 0 (value selects: d stays in registers)
#pragma unroll
      for (int i = 0; i < kTiles; ++i)
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
          const int k = 4 * i + 2 * hr;
          const float a0 = gate_w ? d[1][k] : d[0][k], a1 = gate_w ? d[1][k + 1] : d[0][k + 1];
          const float v0 = bf16r(bf16r(a0) * gs), v1 = bf16r(bf16r(a1) * gs);  // Marlin: bf16(acc) * gs in bf16
          X[(dir * kXchgWords + 2 * i + hr) * 32 + lane] = pack_bf16x2(v0, v1);
        }
    }
    asm volatile("bar.sync %0, 128;\n" ::"r"(2 + wg) : "memory");
    {
      const int dir = gate_w ? 1 : 0;
      const int blk = 2 * pair + (gate_w ? 0 : 1);
      const int colb = 64 * (2 * u + wg) + 16 * blk + g8;  // gate n-tile 2u + wg = intermediate column tile
#pragma unroll
      for (int i = 0; i < kTiles; ++i)
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
          const uint32_t o = X[(dir * kXchgWords + 2 * i + hr) * 32 + lane];
          const __nv_bfloat162 ob = *reinterpret_cast<const __nv_bfloat162*>(&o);
          const float o0 = __low2float(ob), o1 = __high2float(ob);
          const int k = 4 * i + 2 * hr;
          const float a0 = gate_w ? d[0][k] : d[1][k], a1 = gate_w ? d[0][k + 1] : d[1][k + 1];
          const float m0 = bf16r(bf16r(a0) * gs), m1 = bf16r(bf16r(a1) * gs);
          const float hg0 = gate_w ? m0 : o0, hu0 = gate_w ? o0 : m0;
          const float hg1 = gate_w ? m1 : o1, hu1 = gate_w ? o1 : m1;
          const int col = colb + 8 * hr;
          const int tok = 8 * i + 2 * t4;
          if (tok < jn) p.inter[(std::size_t)(js + tok) * kHidden + col] = __float2bfloat16(hg0 / (1.f + __expf(-hg0)) * hu0);
          if (tok + 1 < jn) p.inter[(std::size_t)(js + tok + 1) * kHidden + col] = __float2bfloat16(hg1 / (1.f + __expf(-hg1)) * hu1);
        }
    }
    __syncwarp();  // this warp's intermediate stores are done: count it (the producer releases the unit at 8 warps)
    if (lane == 0) { __threadfence_block(); atomicAdd(&S.ucnt[qn & 15], 1); }
    ++qn;
  } else {
    // ---- phase B: X = tile 4u + wg, Y = tile 4u + 2 + wg. y = bf16(bf16(acc) * gs) to ybuf; per-token sums of squares
    // of y * nw in a fixed order (this thread's 4 rows, then the 8 row lanes, then the 8 warps)
    const float gs = __bfloat162float(p.gs2[e]);
    const int rbase = 64 * (4 * u + 2 * (w4 >> 1) + wg) + 32 * pair + g8;  // + 16 j + 8 hr
    float nw[2][2];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) nw[a][hr] = __bfloat162float(p.norm_w[rbase + 16 * a + 8 * hr]);
    const int ub = qb & 1;
#pragma unroll
    for (int i = 0; i < kTiles; ++i)
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int tok = 8 * i + 2 * t4 + hh;
        float sq = 0.f;
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
          for (int hr = 0; hr < 2; ++hr) {
            const float yb = bf16r(bf16r(d[a][4 * i + 2 * hr + hh]) * gs);
            if (tok < jn) p.ybuf[(std::size_t)(js + tok) * kHidden + rbase + 16 * a + 8 * hr] = __float2bfloat16(yb);
            const float yw = yb * nw[a][hr];  // stock: y = x * w, then the sum of y * y
            sq += yw * yw;
          }
#pragma unroll
        for (int o = 4; o < 32; o <<= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if (g8 == 0) S.sq[ub][warp][tok] = sq;
      }
    asm volatile("bar.sync 1, %0;\n" ::"n"(kConsumerThreads) : "memory");
    if (tid < jn) {
      const float(*q8)[kJobTokens] = S.sq[ub];
      const float s = ((q8[0][tid] + q8[1][tid]) + (q8[2][tid] + q8[3][tid])) + ((q8[4][tid] + q8[5][tid]) + (q8[6][tid] + q8[7][tid]));
      p.ssp[(std::size_t)(js + tid) * kUnitsB + u] = s;
    }
    ++qb;
  }
}

template <bool kPrescatter, bool kFastScales>
__global__ void __launch_bounds__(kThreads, 1)
    moe_wgmma_kernel(const __grid_constant__ CUtensorMap tcA, const __grid_constant__ CUtensorMap tcB,
                     const __grid_constant__ CUtensorMap tsA, const __grid_constant__ CUtensorMap tsB,
                     const __grid_constant__ CUtensorMap tx8, const __grid_constant__ CUtensorMap tx32,
                     const __grid_constant__ CUtensorMap tx64, const __grid_constant__ CUtensorMap ti8,
                     const __grid_constant__ CUtensorMap ti32, const __grid_constant__ CUtensorMap ti64,
                     const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  Smem& S = *reinterpret_cast<Smem*>(smem_raw);
  unsigned char* ring = smem_raw + ((sizeof(Smem) + 1023) / 1024) * 1024;
  uint32_t* xchg = reinterpret_cast<uint32_t*>(ring + (std::size_t)kSlots * kSlotBytes);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int G = gridDim.x, c = blockIdx.x;
  const int E = p.M * 8;
  const int par = ((ld_acquire(p.ctr) / G) >> 1) & 1;  // two grid barriers per launch
  int* const done = p.done2 + par * kMaxJobs;

  // ---- routing: every CTA builds the same tables (entries of an expert in increasing entry order), with all warps and
  // deterministically. Scratch: the per-chunk expert histograms and the parked expert ids in the ring's first slot
  // (the producer starts after the routing), the route list (route position -> entry, read by the gather) in the
  // phase A exchange area (first used after the first unit's stages).
  short(*hist)[kLocal] = reinterpret_cast<short(*)[kLocal]>(ring);
  short* park = reinterpret_cast<short*>(ring + kMaxEntries / 32 * kLocal * 2);
  short* list = reinterpret_cast<short*>(xchg);
  if (tid < kLocal) { S.count[tid] = 0; S.run[tid] = 0; }
  const int nch = (E + 31) / 32;
  for (int i = tid; i < nch * kLocal; i += kThreads) (&hist[0][0])[i] = 0;
  if (tid == 0) {
    for (int i = 0; i < kSlots; ++i) { mbar_init(&S.full[i], 1); mbar_init(&S.empty[i], kConsumerThreads); }
    for (int i = 0; i < 16; ++i) S.ucnt[i] = 0;
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  __syncthreads();
  constexpr int kAllWarps = kThreads / 32, kChunksPerWarp = (kMaxEntries / 32 + kAllWarps - 1) / kAllWarps;
#pragma unroll 1
  for (int k = 0; k < kChunksPerWarp; ++k) {  // pass 1: per-chunk expert counts; the expert id is parked for pass 3
    const int b = warp + k * kAllWarps, i = b * 32 + lane;
    const int v = (b < nch && i < E) ? __ldg(p.ids + i) : -1;
    const int e = (v >= 0 && v < kLocal) ? v : -1;
    if (b < nch && i < E) park[i] = (short)e;
    const unsigned m = __match_any_sync(0xffffffffu, e);
    if (e >= 0 && (m & ((1u << lane) - 1u)) == 0) { hist[b][e] = (short)__popc(m); atomicAdd(&S.count[e], __popc(m)); }
  }
  __syncthreads();
  if (tid == 0) {
    int o = 0, nj = 0;
    for (int e = 0; e < kLocal; ++e) {
      S.off[e] = o;
      const int n = S.count[e];
      for (int s = 0; s < n; s += kJobTokens) { S.jE[nj] = e; S.jS[nj] = o + s; S.jN[nj] = min(kJobTokens, n - s); ++nj; }
      o += n;
    }
    S.njobs = nj;
    S.UA = nj * kUnitsA;
    S.U = nj * (kUnitsA + kUnitsB);
  }
  if (tid >= 32 && tid < 32 + kLocal) {  // pass 2: exclusive prefix of the chunk counts per expert
    const int e = tid - 32;
    int acc = 0;
    for (int b = 0; b < nch; ++b) { const int h = hist[b][e]; hist[b][e] = (short)acc; acc += h; }
  }
  __syncthreads();
#pragma unroll 1
  for (int k = 0; k < kChunksPerWarp; ++k) {  // pass 3: positions in increasing entry order per expert
    const int b = warp + k * kAllWarps, i = b * 32 + lane;
    const int e = (b < nch && i < E) ? (int)park[i] : -1;
    const unsigned m = __match_any_sync(0xffffffffu, e);
    const int rank = __popc(m & ((1u << lane) - 1u));
    if (b < nch && i < E) {
      int pos = -1;
      if (e >= 0) { pos = S.off[e] + hist[b][e] + rank; list[pos] = (short)i; }
      if (c == 0) p.rposg[i] = (short)pos;
    }
  }
  __syncthreads();
  const int UA = S.UA, U = S.U;
  const int R = S.off[kLocal - 1] + S.count[kLocal - 1];

  if (warp >= kConsumerWarps) {
    // ---- producer warpgroup: gives its registers to the consumers. One lane issues, per stage, 2 code boxes and
    // 2 scale boxes (TMA 4-D on the Marlin tensors), then the job's token tile (after the gather barrier for phase A,
    // after the job's phase A for phase B). The warpgroup exits when done; the rest runs on the consumer threads only.
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(kProducerRegs));
    if (warp == kConsumerWarps && lane == 0) {
      int n = 0, rel_n = 0;
      bool barrier_done = false;
      auto service = [&]() {  // release the oldest finished phase A unit of this CTA to its job's counter
        if (*reinterpret_cast<volatile int*>(&S.ucnt[rel_n & 15]) == kConsumerWarps) {
          const int jk = (c + rel_n * G) / kUnitsA;
          __threadfence();
          atomicAdd(done + jk, 1);
          *reinterpret_cast<volatile int*>(&S.ucnt[rel_n & 15]) = 0;
          ++rel_n;
        }
      };
      for (int g = c; g < U; g += G) {
        bool pb;
        int j, u;
        unit_of(g, UA, pb, j, u);
        const int e = S.jE[j], jn = S.jN[j], js = S.jS[j];
        const int npad = (jn + 7) & ~7;
        const int xrows = npad <= 16 ? npad : (npad <= 32 ? 32 : 64);
        const CUtensorMap* tc = pb ? &tcB : &tcA;
        const CUtensorMap* ts = pb ? &tsB : &tsA;
        const int t0 = pb ? 4 * u : 2 * u, t1 = pb ? 4 * u + 2 : 64 + 2 * u;  // first n-tile of each 2-tile box
        for (int st = 0; st < kStages; ++st, ++n) {
          const int s = n % kSlots;
          if (n >= kSlots) { while (!mbar_test(&S.empty[s], ((n / kSlots) - 1) & 1)) { service(); __nanosleep(40); } }
          unsigned char* slot = ring + (std::size_t)s * kSlotBytes;
          mbar_expect_tx(&S.full[s], kWeightBytes + xrows * 128 * kXChunks);
          tma_4d(slot, tc, 0, t0, st * kKTiles, e, &S.full[s]);
          tma_4d(slot + kCodeBox, tc, 0, t1, st * kKTiles, e, &S.full[s]);
          tma_4d(slot + 2 * kCodeBox, ts, 0, t0, st * kKTiles, e, &S.full[s]);
          tma_4d(slot + 2 * kCodeBox + kScaleBox, ts, 0, t1, st * kKTiles, e, &S.full[s]);
          if (pb && st == 0) {  // the weights are in flight; the intermediate rows need the job's phase A
            while (ld_acquire(done + j) < kUnitsA) { service(); __nanosleep(64); }
            asm volatile("fence.proxy.async.global;\n" ::: "memory");
          }
          if (!barrier_done && !pb) {  // the gathered x is complete once every CTA passed the first barrier
            const int target = ((ld_acquire(p.ctr) / (2 * G)) * 2 + 1) * G;
            while (ld_acquire(p.ctr) < target) {
            }
            asm volatile("fence.proxy.async.global;\n" ::: "memory");
            barrier_done = true;
          }
          if (npad <= 16) {
            const CUtensorMap* tm = pb ? &ti8 : &tx8;
            for (int ch = 0; ch < kXChunks; ++ch)
              for (int rg = 0; rg < npad / 8; ++rg)
                tma_2d(slot + kWeightBytes + ch * xrows * 128 + rg * 1024, tm, st * kStageK + ch * 64, js + rg * 8, &S.full[s]);
          } else {
            const CUtensorMap* tm = npad <= 32 ? (pb ? &ti32 : &tx32) : (pb ? &ti64 : &tx64);
            for (int ch = 0; ch < kXChunks; ++ch)
              tma_2d(slot + kWeightBytes + ch * xrows * 128, tm, st * kStageK + ch * 64, js, &S.full[s]);
          }
        }
      }
      int nA = 0;
      for (int g = c; g < UA; g += G) ++nA;
      while (rel_n < nA) { service(); __nanosleep(100); }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(kConsumerRegs));
  {
    // ---- consumers: gather x into route order (all 256 threads), first grid barrier, then the units
    {
      uint4* dst = reinterpret_cast<uint4*>(p.xg);
      const uint4* src = reinterpret_cast<const uint4*>(p.x);
      for (int pos = c; pos < R; pos += G) {
        const int t = list[pos] >> 3;
#pragma unroll
        for (int i = 0; i < (kHidden / 8) / kConsumerThreads; ++i)
          dst[(std::size_t)pos * (kHidden / 8) + tid + i * kConsumerThreads] = src[(std::size_t)t * (kHidden / 8) + tid + i * kConsumerThreads];
      }
    }
    asm volatile("bar.sync 1, %0;\n" ::"n"(kConsumerThreads) : "memory");
    if (tid == 0) grid_barrier(p.ctr, G);
    asm volatile("bar.sync 1, %0;\n" ::"n"(kConsumerThreads) : "memory");
    const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);  // provably warp-uniform warpgroup index
    const int w4 = warp & 3;
    uint32_t k16;
    asm volatile("mov.u32 %0, 16;\n" : "=r"(k16));  // opaque 16: keeps the shifts IMADs
    int n = 0, qn = 0, qb = 0;
    for (int g = c; g < U; g += G) {
      bool pb;
      int j, u;
      unit_of(g, UA, pb, j, u);
      const int e = S.jE[j], jn = S.jN[j], js = S.jS[j];
      const int npad = (jn + 7) & ~7, tiles = npad >> 3;
      const int xstride = (npad <= 16 ? npad : (npad <= 32 ? 32 : 64)) * 128;
      // this warp's tile: box (w4 >> 1) (X, Y), tile wg of the box; its half of the granule and of the scale bytes
      const int box = w4 >> 1;
      const int coff = box * kCodeBox + wg * 512 + (w4 & 1) * 8;
      const int soff = 2 * kCodeBox + box * kScaleBox + wg * 64 + (w4 & 1) * 4;
      // wgmma N 8, 16, 32 (3 tiles padded) or 64 (5-8 tiles padded)
      if (tiles == 1)
        run_unit<1, kPrescatter, kFastScales>(p, S, ring, xchg, n, qn, qb, pb, e, u, jn, js, wg, warp, lane, k16, xstride, coff, soff);
      else if (tiles == 2)
        run_unit<2, kPrescatter, kFastScales>(p, S, ring, xchg, n, qn, qb, pb, e, u, jn, js, wg, warp, lane, k16, xstride, coff, soff);
      else if (tiles <= 4)
        run_unit<4, kPrescatter, kFastScales>(p, S, ring, xchg, n, qn, qb, pb, e, u, jn, js, wg, warp, lane, k16, xstride, coff, soff);
      else
        run_unit<8, kPrescatter, kFastScales>(p, S, ring, xchg, n, qn, qb, pb, e, u, jn, js, wg, warp, lane, k16, xstride, coff, soff);
    }
  }
  // ---- (consumer threads only) second grid barrier, zero the other parity's counters, form the output
  asm volatile("bar.sync 1, %0;\n" ::"n"(kConsumerThreads) : "memory");
  if (tid == 0) grid_barrier(p.ctr, G);
  asm volatile("bar.sync 1, %0;\n" ::"n"(kConsumerThreads) : "memory");
  {
    int* dn = p.done2 + (par ^ 1) * kMaxJobs;
    for (int i = c * kConsumerThreads + tid; i < kMaxJobs; i += G * kConsumerThreads) dn[i] = 0;
  }
  // out[t] = sum over the token's local slots of w * (y * nw) * rsqrt(mean((y * nw)^2) + eps), as stock (weight first)
  for (int t = c; t < p.M; t += G) {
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
      const int pos = p.rposg[t * 8 + sl];
      if (pos < 0) continue;
      const float s = __ldg(p.topk_w + t * 8 + sl);
      const float4* sp = reinterpret_cast<const float4*>(p.ssp + (std::size_t)pos * kUnitsB);
      const float4 v0 = sp[0], v1 = sp[1], v2 = sp[2], v3 = sp[3];
      const float ssum = (((v0.x + v0.y) + (v0.z + v0.w)) + ((v1.x + v1.y) + (v1.z + v1.w))) +
                         (((v2.x + v2.y) + (v2.z + v2.w)) + ((v3.x + v3.y) + (v3.z + v3.w)));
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

// The Marlin tensors viewed 4-D: (element within a tile row, n-tile, k-tile, expert). Codes int32 [experts, K/16,
// 128 * n-tiles], scales bytes [experts, K/16, 64 * n-tiles]; a box is 2 n-tiles x kKTiles k-tiles of one expert.
inline CUtensorMap encode_marlin(const tvm::ffi::TensorView& t, CUtensorMapDataType dt, int elem, int tile_elems) {
  CUtensorMap tm;
  cuuint64_t gdim[4] = {(cuuint64_t)tile_elems, (cuuint64_t)(t.size(2) / tile_elems), (cuuint64_t)t.size(1), (cuuint64_t)t.size(0)};
  cuuint64_t gstride[3] = {(cuuint64_t)tile_elems * elem, (cuuint64_t)t.stride(1) * elem, (cuuint64_t)t.stride(0) * elem};
  cuuint32_t box[4] = {(cuuint32_t)tile_elems, 2, (cuuint32_t)kKTiles, 1};
  cuuint32_t estr[4] = {1, 1, 1, 1};
  const CUresult r = encode_tiled_fn()(&tm, dt, 4, t.data_ptr(), gdim, gstride, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                       CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                       CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  host::RuntimeCheck(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (Marlin) failed: ", static_cast<int>(r));
  return tm;
}
// Token tiles: rows of xg / inter, boxes of 64 K x box_rows rows, 128-byte swizzle (the wgmma B operand, K-major).
inline CUtensorMap encode_rows(const tvm::ffi::TensorView& t, uint32_t box_rows) {
  CUtensorMap tm;
  cuuint64_t gdim[2] = {(cuuint64_t)t.size(1), (cuuint64_t)t.size(0)};
  cuuint64_t gstride[1] = {(cuuint64_t)t.stride(0) * 2};
  cuuint32_t box[2] = {64, box_rows};
  cuuint32_t estr[2] = {1, 1};
  const CUresult r = encode_tiled_fn()(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, t.data_ptr(), gdim, gstride, box, estr,
                                       CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                       CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  host::RuntimeCheck(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (rows) failed: ", static_cast<int>(r));
  return tm;
}

}  // namespace muse_spark_moe_wgmma

template <bool kPrescatter, bool kFastScales>
void muse_spark_nvfp4_moe_wgmma(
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
    tvm::ffi::TensorView xg,        // [kMaxEntries, 4096] bf16 workspace
    tvm::ffi::TensorView inter,     // [kMaxEntries, 4096] bf16 workspace
    tvm::ffi::TensorView ybuf,      // [kMaxEntries, 4096] bf16 workspace
    tvm::ffi::TensorView ssp,       // [kMaxEntries, 16] fp32 workspace
    tvm::ffi::TensorView rposg,     // [kMaxEntries] int16 workspace
    tvm::ffi::TensorView done,      // [2 * kMaxJobs] int32 workspace, zero before the first launch
    tvm::ffi::TensorView ctr,       // [>= 1] int32 workspace, zero before the first launch, used by this kernel only
    tvm::ffi::TensorView out,       // [M, 4096] bf16
    double eps) {
  using namespace host;
  namespace mw = muse_spark_moe_wgmma;

  SymbolicSize M{"num_tokens"};
  SymbolicSize C{"ctr_size"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();
  TensorMatcher({M, mw::kHidden}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(16).verify(x);
  TensorMatcher({M, 8}).with_dtype<int32_t>().with_device(device_).verify(ids);
  TensorMatcher({M, 8}).with_dtype<fp32_t>().with_device(device_).verify(topk_w);
  TensorMatcher({mw::kLocal, 256, 16384}).with_dtype<int32_t>().with_device(device_).ensure_alignment(16).verify(w13);
  TensorMatcher({mw::kLocal, 256, 8192}).with_dtype<int32_t>().with_device(device_).ensure_alignment(16).verify(w2);
  TensorMatcher({mw::kLocal, 256, 8192}).with_dtype<uint8_t>().with_device(device_).ensure_alignment(16).verify(s13);
  TensorMatcher({mw::kLocal, 256, 4096}).with_dtype<uint8_t>().with_device(device_).ensure_alignment(16).verify(s2);
  TensorMatcher({mw::kLocal}).with_dtype<bf16_t>().with_device(device_).verify(gs13);
  TensorMatcher({mw::kLocal}).with_dtype<bf16_t>().with_device(device_).verify(gs2);
  TensorMatcher({mw::kHidden}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(16).verify(norm_w);
  TensorMatcher({mw::kMaxEntries, mw::kHidden}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(16).verify(xg);
  TensorMatcher({mw::kMaxEntries, mw::kHidden}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(16).verify(inter);
  TensorMatcher({mw::kMaxEntries, mw::kHidden}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(16).verify(ybuf);
  TensorMatcher({mw::kMaxEntries, mw::kUnitsB}).with_dtype<fp32_t>().with_device(device_).ensure_alignment(16).verify(ssp);
  TensorMatcher({mw::kMaxEntries}).with_dtype<int16_t>().with_device(device_).verify(rposg);
  TensorMatcher({2 * mw::kMaxJobs}).with_dtype<int32_t>().with_device(device_).verify(done);
  TensorMatcher({C}).with_dtype<int32_t>().with_device(device_).verify(ctr);
  TensorMatcher({M, mw::kHidden}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(16).verify(out);
  const int num_tokens = static_cast<int>(M.unwrap());
  RuntimeCheck(num_tokens <= mw::kMaxTokens, "muse_spark_nvfp4_moe_wgmma takes up to ", mw::kMaxTokens, " tokens");
  RuntimeCheck(C.unwrap() >= 1, "muse_spark_nvfp4_moe_wgmma needs a grid barrier counter");
  if (num_tokens == 0) return;
  const DLDevice device = device_.unwrap();

  // encoded at every call from the tensors given (no device address outlives the call)
  const CUtensorMap tcA = mw::encode_marlin(w13, CU_TENSOR_MAP_DATA_TYPE_INT32, 4, 128);
  const CUtensorMap tcB = mw::encode_marlin(w2, CU_TENSOR_MAP_DATA_TYPE_INT32, 4, 128);
  const CUtensorMap tsA = mw::encode_marlin(s13, CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, 64);
  const CUtensorMap tsB = mw::encode_marlin(s2, CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, 64);
  const CUtensorMap tx8 = mw::encode_rows(xg, 8), tx32 = mw::encode_rows(xg, 32), tx64 = mw::encode_rows(xg, 64);
  const CUtensorMap ti8 = mw::encode_rows(inter, 8), ti32 = mw::encode_rows(inter, 32), ti64 = mw::encode_rows(inter, 64);
  const mw::Params params{
      .x = static_cast<const __nv_bfloat16*>(x.data_ptr()),
      .xg = static_cast<__nv_bfloat16*>(xg.data_ptr()),
      .ids = static_cast<const int*>(ids.data_ptr()),
      .topk_w = static_cast<const float*>(topk_w.data_ptr()),
      .gs13 = static_cast<const __nv_bfloat16*>(gs13.data_ptr()),
      .gs2 = static_cast<const __nv_bfloat16*>(gs2.data_ptr()),
      .norm_w = static_cast<const __nv_bfloat16*>(norm_w.data_ptr()),
      .inter = static_cast<__nv_bfloat16*>(inter.data_ptr()),
      .ybuf = static_cast<__nv_bfloat16*>(ybuf.data_ptr()),
      .ssp = static_cast<float*>(ssp.data_ptr()),
      .rposg = static_cast<short*>(rposg.data_ptr()),
      .done2 = static_cast<int*>(done.data_ptr()),
      .ctr = static_cast<int*>(ctr.data_ptr()),
      .out = static_cast<__nv_bfloat16*>(out.data_ptr()),
      .eps = static_cast<float>(eps),
      .M = num_tokens,
  };

  auto kernel = mw::moe_wgmma_kernel<kPrescatter, kFastScales>;
  int sms = 0;
  RuntimeDeviceCheck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device.device_id));
  static bool attr_set = false;  // per process; the kernel's shared memory need is fixed
  if (!attr_set) {
    RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)mw::smem_bytes()));
    attr_set = true;
  }
  // One CTA per SM, launched cooperatively: the grid barriers and the phase handoff need every CTA resident.
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(sms);
  config.blockDim = dim3(mw::kThreads);
  config.dynamicSmemBytes = mw::smem_bytes();
  config.stream = LaunchKernel::resolve_device(device);
  cudaLaunchAttribute attrs[1];
  attrs[0].id = cudaLaunchAttributeCooperative;
  attrs[0].val.cooperative = 1;
  config.attrs = attrs;
  config.numAttrs = 1;
  RuntimeDeviceCheck(cudaLaunchKernelEx(&config, kernel, tcA, tcB, tsA, tsB, tx8, tx32, tx64, ti8, ti32, ti64, params));
}

}  // namespace sglang
