/**
 * \brief BF16 GEMM for few rows on SM90: out[m, n] = x[m, k] @ w[n, k]^T with m <= 32 (decode / speculative verify).
 *
 * At these sizes the GEMM is a weight stream. A CTA owns 16 weight rows; a producer warp streams them through a
 * shared-memory ring in 1 KB-per-row bulk copies (cp.async.bulk, completion on an mbarrier), and 4 consumer warps
 * each take a quarter of every stage with mma.sync (weight rows as the MMA's M side, tokens as its N side; the
 * tokens come from global memory, where they stay cached). K is split further across the CTAs of a cluster. Partials
 * are summed in a fixed order (warps in shared memory, then cluster ranks through distributed shared memory), so
 * results are deterministic and independent of m. The producer starts before waiting on the previous kernel (PDL),
 * since the weight does not depend on it.
 * Arithmetic: BF16 products, FP32 accumulation, one BF16 rounding of the result; only the summation order differs
 * from cuBLAS.
 * split2_gemm_kernel below reuses this weight stream for FP32 router logits from an FP32 weight split into BF16 halves.
 */

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/mbarrier.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace sglang::skinny_gemm {

using device::ptx::mbar_arrive;
using device::ptx::mbar_arrive_expect_tx;
using device::ptx::mbar_init;
using device::ptx::mbar_wait_parity;
using device::ptx::to_shared;

constexpr int kWarps = 4;  // consumer warps; one more warp produces
constexpr int kThreads = (kWarps + 1) * 32;
constexpr int kRows = 16;                 // weight rows per CTA (one MMA M tile)
constexpr int kStageK = 512;              // K elements per row per stage: 1 KB bulk copies
constexpr int kWarpK = kStageK / kWarps;  // 128 per consumer warp: 4 chunks of 32
constexpr int kChunk = 32;                // two m16n8k16 steps
constexpr int kStages = 3;
// Row pitch 1 KB + 64 B: the 8 rows of one 16-byte-per-lane load fall on alternate bank halves (4 wavefronts).
constexpr int kRowPitch = kStageK * 2 + 64;
constexpr int kStageBytes = kRows * kRowPitch;
constexpr int kSmemBytes = kStages * kStageBytes + 2 * kStages * 8;
constexpr int kMaxSplits = 8;  // portable cluster size
constexpr int kMaxTokens = 32;

struct Params {
  const __nv_bfloat16* x;  // [m, k]
  const __nv_bfloat16* w;  // [n, k]
  __nv_bfloat16* out;      // [m, n]
  int m, n, k, k_per_split;
};

__device__ __forceinline__ void bulk_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t policy) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::
          "r"(to_shared(dst)),
      "l"(src),
      "r"(bytes),
      "r"(to_shared(bar)),
      "l"(policy)
      : "memory");
}

__device__ __forceinline__ uint64_t evict_first_policy() {  // the weight is read once per call
  uint64_t policy;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
  return policy;
}

__device__ __forceinline__ uint4 ld_act(const void* p) {  // re-read by every CTA
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

__device__ __forceinline__ uint4 lds128(const void* p) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "r"(to_shared(p))
               : "memory");
  return v;
}

__device__ __forceinline__ void
mma_bf16(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t word(const uint4& v, int i) {
  return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}

// Lane (g, t) = (lane / 4, lane % 4) of a consumer holds elements 8t .. 8t + 7 of a 32-element K chunk of weight rows
// g and g + 8 and of token g of each 8-token tile. MMA step s uses words 2s and 2s + 1: fragment k (2t, 2t + 1) is
// chunk element 8t + 4s + (0, 1) and fragment k (2t + 8, 2t + 9) is 8t + 4s + (2, 3), the same map for both operands.
template <int kTiles>
__device__ __forceinline__ void consume_stage(
    float (&acc)[kTiles][4],
    const uint8_t* ring,
    const __nv_bfloat16* const (&xr)[kTiles],
    const bool (&live)[kTiles],
    uint64_t* full,
    uint64_t* empty,
    int step,
    int warp,
    int lane) {
  constexpr int kChunks = kWarpK / kChunk;
  const int g = lane / 4, t = lane % 4;
  uint4 b[kChunks][kTiles];
#pragma unroll
  for (int u = 0; u < kChunks; ++u) {
#pragma unroll
    for (int j = 0; j < kTiles; ++j) {
      b[u][j] = live[j] ? ld_act(xr[j] + step * kStageK + u * kChunk) : make_uint4(0, 0, 0, 0);
    }
  }
  const int slot = step % kStages;
  mbar_wait_parity(&full[slot], (step / kStages) & 1);
  const uint8_t* a_base = ring + slot * kStageBytes + warp * kWarpK * 2 + 16 * t;
#pragma unroll
  for (int u = 0; u < kChunks; ++u) {
    const uint4 a0 = lds128(a_base + g * kRowPitch + u * kChunk * 2);
    const uint4 a1 = lds128(a_base + (g + 8) * kRowPitch + u * kChunk * 2);
#pragma unroll
    for (int s = 0; s < 2; ++s) {
#pragma unroll
      for (int j = 0; j < kTiles; ++j) {
        mma_bf16(
            acc[j],
            word(a0, 2 * s),
            word(a1, 2 * s),
            word(a0, 2 * s + 1),
            word(a1, 2 * s + 1),
            word(b[u][j], 2 * s),
            word(b[u][j], 2 * s + 1));
      }
    }
  }
  __syncwarp();
  if (lane == 0) mbar_arrive(&empty[slot]);
}

template <int kTiles, bool kUsePDL>
__global__ void __launch_bounds__(kThreads) skinny_gemm_kernel(const __grid_constant__ Params p) {
  constexpr int kTok = kTiles * 8;
  constexpr int kPitch = kTok + 1;
  extern __shared__ __align__(128) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + kStages * kStageBytes);
  uint64_t* empty = full + kStages;

  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int row0 = blockIdx.x * kRows;
  const int split = blockIdx.y;  // == rank in the cluster, which spans gridDim.y
  const int k0 = split * p.k_per_split;
  const int steps = p.k_per_split / kStageK;

  if (threadIdx.x == 0) {
    for (int s = 0; s < kStages; ++s) {
      mbar_init(&full[s], 1);
      mbar_init(&empty[s], kWarps);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  device::PDLTriggerSecondary<kUsePDL>();

  float acc[kTiles][4] = {};
  if (warp == kWarps) {
    if (lane < kRows) {  // one weight row per lane
      const uint64_t policy = evict_first_policy();
      const __nv_bfloat16* src = p.w + static_cast<int64_t>(row0 + lane) * p.k + k0;
      for (int step = 0; step < steps; ++step) {
        const int slot = step % kStages;
        if (step >= kStages) {
          mbar_wait_parity(&empty[slot], (step / kStages - 1) & 1);
          // The consumers read the slot through the generic proxy; those reads must be ordered before the bulk
          // copy's async-proxy writes, or a refill can overwrite data still being read.
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        }
        if (lane == 0) mbar_arrive_expect_tx(&full[slot], kRows * kStageK * 2);
        bulk_load(smem + slot * kStageBytes + lane * kRowPitch, src + step * kStageK, kStageK * 2, &full[slot], policy);
      }
    }
    device::PDLWaitPrimary<kUsePDL>();  // this warp also writes out below
  } else {
    const int g = lane / 4, t = lane % 4;
    const __nv_bfloat16* xr[kTiles];
    bool live[kTiles];
#pragma unroll
    for (int j = 0; j < kTiles; ++j) {
      const int tok = 8 * j + g;
      live[j] = tok < p.m;
      xr[j] = p.x + static_cast<int64_t>(live[j] ? tok : 0) * p.k + k0 + warp * kWarpK + 8 * t;
    }
    device::PDLWaitPrimary<kUsePDL>();  // x and out belong to the previous kernels
    for (int step = 0; step < steps; ++step)
      consume_stage<kTiles>(acc, smem, xr, live, full, empty, step, warp, lane);
  }
  __syncthreads();  // every stage was consumed, so every bulk copy has landed: the ring is free for the partials

  float* warp_part = reinterpret_cast<float*>(smem);      // [kWarps][kRows][kPitch]
  float* cta_part = warp_part + kWarps * kRows * kPitch;  // [kTok][kRows], summed over warps
  if (warp < kWarps) {
    const int g = lane / 4, t = lane % 4;
    // Accumulator c[e] of tile j is (weight row g + 8 * (e / 2), token 8j + 2t + e % 2).
#pragma unroll
    for (int j = 0; j < kTiles; ++j) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        warp_part[(warp * kRows + g + 8 * (e / 2)) * kPitch + 8 * j + 2 * t + e % 2] = acc[j][e];
      }
    }
  }
  __syncthreads();
  for (int idx = threadIdx.x; idx < kTok * kRows; idx += kThreads) {
    const int tok = idx / kRows, r = idx % kRows;
    float sum = 0.f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w)
      sum += warp_part[(w * kRows + r) * kPitch + tok];
    cta_part[idx] = sum;
  }
  cluster_sync();

  // Each cluster rank writes a slice of the m x 16 outputs, summing the ranks' partials in rank order.
  const int splits = gridDim.y, outputs = p.m * kRows;
  const int per_rank = (outputs + splits - 1) / splits;
  const int end = min(outputs, (split + 1) * per_rank);
  const uint32_t base = to_shared(cta_part);
  for (int idx = split * per_rank + threadIdx.x; idx < end; idx += kThreads) {
    const uint32_t addr = base + static_cast<uint32_t>(idx) * 4;
    float sum = 0.f;
#pragma unroll
    for (int q = 0; q < kMaxSplits; ++q) {
      if (q < splits) {
        uint32_t remote;
        float v;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(addr), "r"(q));
        asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(remote) : "memory");
        sum += v;
      }
    }
    const int tok = idx / kRows, r = idx % kRows;
    p.out[static_cast<int64_t>(tok) * p.n + row0 + r] = __float2bfloat16_rn(sum);
  }
  cluster_sync();  // keep every rank's partials alive until all reads are done
}

template <int kTiles, bool kUsePDL>
void launch(const Params& p, int splits, DLDevice device) {
  using namespace host;
  const dim3 grid(static_cast<unsigned>(p.n / kRows), static_cast<unsigned>(splits));
  const dim3 cluster(1, static_cast<unsigned>(splits), 1);
  LaunchKernel(grid, kThreads, device, kSmemBytes)
      .config({.use_pdl = kUsePDL, .cluster_dim = cluster})(skinny_gemm_kernel<kTiles, kUsePDL>, p);
}

template <int kTiles, bool kUsePDL>
void allow_smem() {
  host::RuntimeDeviceCheck(cudaFuncSetAttribute(
      skinny_gemm_kernel<kTiles, kUsePDL>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
}

// Router logits from an FP32 weight w split into BF16 halves hi = bf16(w), lo = bf16(w - hi):
// out[m, n] = x @ hi^T + x @ lo^T in FP32. The same weight stream, with the CTA's 16 FP32 rows in each stage; the
// consumers split each weight as they load it, accumulate the two dot products separately, reduce them separately
// (warps, then cluster ranks, in a fixed order) and add them once. Rows of x come in chunks of kSplit2ChunkTokens over
// gridDim.z; with more than one chunk every chunk re-reads the weight, so it is then kept in L2 (evict_last).
constexpr int kF32RowPitch = kStageK * 4 + 64;  // 2 KB of FP32 per row and stage, + 64 B as kRowPitch
constexpr int kSplit2StageBytes = kRows * kF32RowPitch;
// Two stages: a router's K slice per CTA is usually 2 stages (8192 / 8 splits), and 68 KB of shared memory leaves room
// for 3 CTAs per SM next to the kernels it overlaps on the router's side stream.
constexpr int kSplit2Stages = 2;
constexpr int kSplit2SmemBytes = kSplit2Stages * kSplit2StageBytes + 2 * kSplit2Stages * 8;
constexpr int kSplit2ChunkTokens = 32;  // rows of x per CTA (blockIdx.z picks the chunk)
constexpr int kSplit2MaxTokens = 256;

struct Split2Params {
  const __nv_bfloat16* x;  // [m, k]
  const float* w;          // [n, k]
  float* out;              // [m, n]
  int m, n, k, k_per_split;
};

// 8 FP32 weights -> their BF16 halves, packed as lds128 packs 8 BF16 (element 2i in the low half of word i).
// hi = bf16(w) and lo = bf16(w - float(hi)), round to nearest even, as torch's .to(torch.bfloat16).
__device__ __forceinline__ void split_weights(const uint8_t* p, uint4& hi, uint4& lo) {
  const uint4 v0 = lds128(p), v1 = lds128(p + 16);
  const float f[8] = {
      __uint_as_float(v0.x),
      __uint_as_float(v0.y),
      __uint_as_float(v0.z),
      __uint_as_float(v0.w),
      __uint_as_float(v1.x),
      __uint_as_float(v1.y),
      __uint_as_float(v1.z),
      __uint_as_float(v1.w)};
  uint32_t h[4], l[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const __nv_bfloat162 hb = __floats2bfloat162_rn(f[2 * i], f[2 * i + 1]);
    const float2 hf = __bfloat1622float2(hb);
    const __nv_bfloat162 lb = __floats2bfloat162_rn(__fsub_rn(f[2 * i], hf.x), __fsub_rn(f[2 * i + 1], hf.y));
    h[i] = *reinterpret_cast<const uint32_t*>(&hb);
    l[i] = *reinterpret_cast<const uint32_t*>(&lb);
  }
  hi = make_uint4(h[0], h[1], h[2], h[3]);
  lo = make_uint4(l[0], l[1], l[2], l[3]);
}

__device__ __forceinline__ uint64_t evict_last_policy() {
  uint64_t policy;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
  return policy;
}

template <int kTiles>
__device__ __forceinline__ void consume_stage_split2(
    float (&acc_hi)[kTiles][4],
    float (&acc_lo)[kTiles][4],
    const uint8_t* ring,
    const __nv_bfloat16* const (&xr)[kTiles],
    const bool (&live)[kTiles],
    uint64_t* full,
    uint64_t* empty,
    int step,
    int warp,
    int lane) {
  constexpr int kChunks = kWarpK / kChunk;
  const int g = lane / 4, t = lane % 4;
  uint4 b[kChunks][kTiles];
#pragma unroll
  for (int u = 0; u < kChunks; ++u) {
#pragma unroll
    for (int j = 0; j < kTiles; ++j) {
      b[u][j] = live[j] ? ld_act(xr[j] + step * kStageK + u * kChunk) : make_uint4(0, 0, 0, 0);
    }
  }
  const int slot = step % kSplit2Stages;
  mbar_wait_parity(&full[slot], (step / kSplit2Stages) & 1);
  const uint8_t* a_base = ring + slot * kSplit2StageBytes + warp * kWarpK * 4 + 32 * t;
#pragma unroll
  for (int u = 0; u < kChunks; ++u) {
    uint4 h0, h1, l0, l1;
    split_weights(a_base + g * kF32RowPitch + u * kChunk * 4, h0, l0);
    split_weights(a_base + (g + 8) * kF32RowPitch + u * kChunk * 4, h1, l1);
#pragma unroll
    for (int s = 0; s < 2; ++s) {
#pragma unroll
      for (int j = 0; j < kTiles; ++j) {
        const uint32_t b0 = word(b[u][j], 2 * s), b1 = word(b[u][j], 2 * s + 1);
        mma_bf16(acc_hi[j], word(h0, 2 * s), word(h1, 2 * s), word(h0, 2 * s + 1), word(h1, 2 * s + 1), b0, b1);
        mma_bf16(acc_lo[j], word(l0, 2 * s), word(l1, 2 * s), word(l0, 2 * s + 1), word(l1, 2 * s + 1), b0, b1);
      }
    }
  }
  __syncwarp();
  if (lane == 0) mbar_arrive(&empty[slot]);
}

template <int kTiles, bool kUsePDL>
__global__ void __launch_bounds__(kThreads) split2_gemm_kernel(const __grid_constant__ Split2Params p) {
  static_assert(kTiles * 8 <= kSplit2ChunkTokens);
  constexpr int kTok = kTiles * 8;
  constexpr int kPitch = kTok + 1;
  extern __shared__ __align__(128) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + kSplit2Stages * kSplit2StageBytes);
  uint64_t* empty = full + kSplit2Stages;

  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int row0 = blockIdx.x * kRows;
  const int split = blockIdx.y;  // == rank in the cluster, which spans gridDim.y
  const int tok0 = blockIdx.z * kSplit2ChunkTokens;
  const int m = min(kSplit2ChunkTokens, p.m - tok0);
  const int k0 = split * p.k_per_split;
  const int steps = p.k_per_split / kStageK;

  if (threadIdx.x == 0) {
    for (int s = 0; s < kSplit2Stages; ++s) {
      mbar_init(&full[s], 1);
      mbar_init(&empty[s], kWarps);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  device::PDLTriggerSecondary<kUsePDL>();

  float acc_hi[kTiles][4] = {};
  float acc_lo[kTiles][4] = {};
  if (warp == kWarps) {
    if (lane < kRows) {  // one FP32 weight row per lane
      // One chunk reads the weight once, like skinny_gemm_kernel; more chunks re-read it.
      const uint64_t policy = gridDim.z > 1 ? evict_last_policy() : evict_first_policy();
      const float* src = p.w + static_cast<int64_t>(row0 + lane) * p.k + k0;
      for (int step = 0; step < steps; ++step) {
        const int slot = step % kSplit2Stages;
        if (step >= kSplit2Stages) {
          mbar_wait_parity(&empty[slot], (step / kSplit2Stages - 1) & 1);
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // see skinny_gemm_kernel
        }
        if (lane == 0) mbar_arrive_expect_tx(&full[slot], kRows * kStageK * 4);
        uint8_t* dst = smem + slot * kSplit2StageBytes + lane * kF32RowPitch;
        bulk_load(dst, src + step * kStageK, kStageK * 4, &full[slot], policy);
      }
    }
    device::PDLWaitPrimary<kUsePDL>();  // this warp also writes out below
  } else {
    const int g = lane / 4, t = lane % 4;
    const __nv_bfloat16* xr[kTiles];
    bool live[kTiles];
#pragma unroll
    for (int j = 0; j < kTiles; ++j) {
      const int tok = 8 * j + g;
      live[j] = tok < m;
      xr[j] = p.x + static_cast<int64_t>(tok0 + (live[j] ? tok : 0)) * p.k + k0 + warp * kWarpK + 8 * t;
    }
    device::PDLWaitPrimary<kUsePDL>();  // x and out belong to the previous kernels
    for (int step = 0; step < steps; ++step)
      consume_stage_split2<kTiles>(acc_hi, acc_lo, smem, xr, live, full, empty, step, warp, lane);
  }
  __syncthreads();  // every stage was consumed: the ring is free for the partials

  float* warp_part = reinterpret_cast<float*>(smem);          // [2][kWarps][kRows][kPitch]: hi, then lo
  float* cta_part = warp_part + 2 * kWarps * kRows * kPitch;  // [2][kTok][kRows], summed over warps
  if (warp < kWarps) {
    const int g = lane / 4, t = lane % 4;
#pragma unroll
    for (int j = 0; j < kTiles; ++j) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int at = (warp * kRows + g + 8 * (e / 2)) * kPitch + 8 * j + 2 * t + e % 2;
        warp_part[at] = acc_hi[j][e];
        warp_part[kWarps * kRows * kPitch + at] = acc_lo[j][e];
      }
    }
  }
  __syncthreads();
  for (int idx = threadIdx.x; idx < 2 * kTok * kRows; idx += kThreads) {
    const int which = idx / (kTok * kRows), tok = idx % (kTok * kRows) / kRows, r = idx % kRows;
    const float* part = warp_part + which * kWarps * kRows * kPitch;
    float sum = 0.f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w)
      sum += part[(w * kRows + r) * kPitch + tok];
    cta_part[idx] = sum;
  }
  cluster_sync();

  // Each cluster rank writes a slice of the m x 16 outputs: each half summed over the ranks in rank order, then added.
  const int splits = gridDim.y, outputs = m * kRows;
  const int per_rank = (outputs + splits - 1) / splits;
  const int end = min(outputs, (split + 1) * per_rank);
  const uint32_t base = to_shared(cta_part);
  for (int idx = split * per_rank + threadIdx.x; idx < end; idx += kThreads) {
    float sum[2] = {0.f, 0.f};
#pragma unroll
    for (int which = 0; which < 2; ++which) {
      const uint32_t addr = base + static_cast<uint32_t>(which * kTok * kRows + idx) * 4;
#pragma unroll
      for (int q = 0; q < kMaxSplits; ++q) {
        if (q < splits) {
          uint32_t remote;
          float v;
          asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(addr), "r"(q));
          asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(remote) : "memory");
          sum[which] += v;
        }
      }
    }
    const int tok = idx / kRows, r = idx % kRows;
    p.out[static_cast<int64_t>(tok0 + tok) * p.n + row0 + r] = sum[0] + sum[1];
  }
  cluster_sync();  // keep every rank's partials alive until all reads are done
}

template <int kTiles, bool kUsePDL>
void launch_split2(const Split2Params& p, int splits, DLDevice device) {
  using namespace host;
  const unsigned chunks = static_cast<unsigned>((p.m + kSplit2ChunkTokens - 1) / kSplit2ChunkTokens);
  const dim3 grid(static_cast<unsigned>(p.n / kRows), static_cast<unsigned>(splits), chunks);
  const dim3 cluster(1, static_cast<unsigned>(splits), 1);
  LaunchKernel(grid, kThreads, device, kSplit2SmemBytes)
      .config({.use_pdl = kUsePDL, .cluster_dim = cluster})(split2_gemm_kernel<kTiles, kUsePDL>, p);
}

template <int kTiles, bool kUsePDL>
void allow_smem_split2() {
  host::RuntimeDeviceCheck(cudaFuncSetAttribute(
      split2_gemm_kernel<kTiles, kUsePDL>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSplit2SmemBytes));
}

}  // namespace sglang::skinny_gemm

namespace sglang {

/// \brief Raise the dynamic shared memory limit of every kernel variant on the current device; called once when the
///        module is loaded (at startup, outside graph capture), before any launch.
template <bool kUsePDL>
void bf16_skinny_gemm_prepare() {
  skinny_gemm::allow_smem<1, kUsePDL>();
  skinny_gemm::allow_smem<2, kUsePDL>();
  skinny_gemm::allow_smem<3, kUsePDL>();
  skinny_gemm::allow_smem<4, kUsePDL>();
  skinny_gemm::allow_smem_split2<1, kUsePDL>();
  skinny_gemm::allow_smem_split2<2, kUsePDL>();
  skinny_gemm::allow_smem_split2<3, kUsePDL>();
  skinny_gemm::allow_smem_split2<4, kUsePDL>();
}

/// \brief out = x @ w^T for 1 <= m <= 32 rows of x on SM90 (BF16 in and out, FP32 accumulation).
/// \tparam kUsePDL  wait on the previous kernel with programmatic dependent launch
/// \param x       [m, k] BF16, contiguous, 16-byte aligned
/// \param w       [n, k] BF16, contiguous, 16-byte aligned, n % 16 == 0
/// \param out     [m, n] BF16, contiguous
/// \param splits  K splits across a cluster: 1, 2, 4 or 8, with k % (512 * splits) == 0
template <bool kUsePDL>
void bf16_skinny_gemm(tvm::ffi::TensorView x, tvm::ffi::TensorView w, tvm::ffi::TensorView out, int64_t splits) {
  using namespace host;
  using namespace skinny_gemm;
  SymbolicSize M{"m"}, N{"n"}, K{"k"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();
  TensorMatcher({M, K}).with_dtype<bf16_t>().with_device(device_).verify(x);
  TensorMatcher({N, K}).with_dtype<bf16_t>().with_device(device_).verify(w);
  TensorMatcher({M, N}).with_dtype<bf16_t>().with_device(device_).verify(out);
  const int64_t m = M.unwrap(), n = N.unwrap(), k = K.unwrap();
  RuntimeCheck(m >= 1 && m <= kMaxTokens, "m must be 1..32, got ", m);
  RuntimeCheck(splits == 1 || splits == 2 || splits == 4 || splits == 8, "splits must be 1, 2, 4 or 8");
  RuntimeCheck(n % kRows == 0 && k % (kStageK * splits) == 0, "need n % 16 == 0 and k % (512 * splits) == 0");
  RuntimeCheck(
      reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
      "x and w must be 16-byte aligned");

  Params p{};
  p.x = static_cast<const __nv_bfloat16*>(x.data_ptr());
  p.w = static_cast<const __nv_bfloat16*>(w.data_ptr());
  p.out = static_cast<__nv_bfloat16*>(out.data_ptr());
  p.m = static_cast<int>(m);
  p.n = static_cast<int>(n);
  p.k = static_cast<int>(k);
  p.k_per_split = static_cast<int>(k / splits);
  const DLDevice device = device_.unwrap();
  const int s = static_cast<int>(splits);
  switch ((m + 7) / 8) {
    case 1:
      launch<1, kUsePDL>(p, s, device);
      break;
    case 2:
      launch<2, kUsePDL>(p, s, device);
      break;
    case 3:
      launch<3, kUsePDL>(p, s, device);
      break;
    default:
      launch<4, kUsePDL>(p, s, device);
      break;
  }
}

/// \brief out = x @ hi^T + x @ lo^T for 1 <= m <= 256 rows of x on SM90, with the FP32 weight w split into BF16
///        halves hi = bf16(w), lo = bf16(w - hi): each dot product accumulated in FP32, the two added in FP32.
/// \tparam kUsePDL  wait on the previous kernel with programmatic dependent launch
/// \param x       [m, k] BF16, contiguous, 16-byte aligned
/// \param w       [n, k] FP32, contiguous, 16-byte aligned, n % 16 == 0
/// \param out     [m, n] FP32, contiguous
/// \param splits  K splits across a cluster: 1, 2, 4 or 8, with k % (512 * splits) == 0
template <bool kUsePDL>
void bf16_split2_gemm_f32(tvm::ffi::TensorView x, tvm::ffi::TensorView w, tvm::ffi::TensorView out, int64_t splits) {
  using namespace host;
  using namespace skinny_gemm;
  SymbolicSize M{"m"}, N{"n"}, K{"k"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();
  TensorMatcher({M, K}).with_dtype<bf16_t>().with_device(device_).verify(x);
  TensorMatcher({N, K}).with_dtype<fp32_t>().with_device(device_).verify(w);
  TensorMatcher({M, N}).with_dtype<fp32_t>().with_device(device_).verify(out);
  const int64_t m = M.unwrap(), n = N.unwrap(), k = K.unwrap();
  RuntimeCheck(m >= 1 && m <= kSplit2MaxTokens, "m must be 1..256, got ", m);
  RuntimeCheck(splits == 1 || splits == 2 || splits == 4 || splits == 8, "splits must be 1, 2, 4 or 8");
  RuntimeCheck(n % kRows == 0 && k % (kStageK * splits) == 0, "need n % 16 == 0 and k % (512 * splits) == 0");
  RuntimeCheck(
      reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
      "x and w must be 16-byte aligned");

  Split2Params p{};
  p.x = static_cast<const __nv_bfloat16*>(x.data_ptr());
  p.w = static_cast<const float*>(w.data_ptr());
  p.out = static_cast<float*>(out.data_ptr());
  p.m = static_cast<int>(m);
  p.n = static_cast<int>(n);
  p.k = static_cast<int>(k);
  p.k_per_split = static_cast<int>(k / splits);
  const DLDevice device = device_.unwrap();
  const int s = static_cast<int>(splits);
  switch (m > kSplit2ChunkTokens ? 4 : (m + 7) / 8) {
    case 1:
      launch_split2<1, kUsePDL>(p, s, device);
      break;
    case 2:
      launch_split2<2, kUsePDL>(p, s, device);
      break;
    case 3:
      launch_split2<3, kUsePDL>(p, s, device);
      break;
    default:
      launch_split2<4, kUsePDL>(p, s, device);
      break;
  }
}

}  // namespace sglang
