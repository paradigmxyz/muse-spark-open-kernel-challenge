
// lab:: slice of work/labs/common.cu, verbatim (tools/assemble.py)
#include <cstdint>
#include <cstring>
#include <utility>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

#define LAB_TIMEOUT_NS 50000000ull
#define LAB_NST 12  // u64 stamps per (stream, CTA): gt[0..4], smid[5], ck[6..10], spare[11]

namespace lab {

enum Stamp { ST_START = 0, ST_WAIT = 1, ST_FIRST = 2, ST_LAST = 3, ST_END = 4, ST_SMID = 5, ST_CK = 6 };
enum Err { E_FULL = 1, E_EMPTY = 2, E_BAR = 4, E_IDX = 8, E_HAND = 16, E_GATHER = 32 };

__device__ __forceinline__ uint64_t gtimer() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ uint64_t clk() { uint64_t t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)); return t; }
__device__ __forceinline__ uint32_t smid() { uint32_t s; asm volatile("mov.u32 %0, %%smid;" : "=r"(s)); return s; }
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

// Records point `k` (0..4) of stamp row `row`: globaltimer for cross-CTA order, clock64 for intra-CTA deltas.
__device__ __forceinline__ void stamp(uint64_t* row, int k) { row[k] = gtimer(); row[ST_CK + k] = clk(); }

__device__ __forceinline__ bool aborted(const int* err) { return *(volatile const int*)err != 0; }
__device__ __forceinline__ void fail(int* err, int code) { atomicOr(err, code); }

__device__ __forceinline__ uint64_t split_at(uint64_t n, uint32_t parts, uint32_t i) { return n * i / parts; }

// ---- mbarrier ----
__device__ __forceinline__ void mb_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mb_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
__device__ __forceinline__ void mb_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mb_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ bool mb_try(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n\tselp.u32 %0, 1, 0, p;\n}"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok != 0;
}
// False on timeout (sets `code`) or when another thread already failed.
__device__ __noinline__ bool mb_wait_slow(uint32_t bar, uint32_t parity, int* err, int code) {
  const uint64_t t0 = gtimer();
  for (uint32_t it = 1;; ++it) {
    if (mb_try(bar, parity)) return true;
    if ((it & 7) == 0) {
      if (aborted(err)) return false;
      if (gtimer() - t0 > LAB_TIMEOUT_NS) { fail(err, code); return false; }
    }
  }
}
__device__ __forceinline__ bool mb_wait(uint32_t bar, uint32_t parity, int* err, int code) {
  return mb_try(bar, parity) || mb_wait_slow(bar, parity, err, code);
}

// ---- bulk copies (TMA 1D) ----
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void bulk_prefetch_l2(const void* src, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(src), "r"(bytes) : "memory");
}

// ---- PDL ----
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

// ---- misc memory ops ----
__device__ __forceinline__ void named_sync(uint32_t id, uint32_t nthreads) {
  asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(nthreads) : "memory");
}
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
__device__ __forceinline__ uint4 ldg_stream(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint32_t ld_relaxed(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ uint32_t ld_acquire(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_release(uint32_t* p, uint32_t v) {
  asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void red_release_add(uint32_t* p, uint32_t v) {
  asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

// ---- Ring: S stages in smem fed by cp.async.bulk from one producer lane, released per consumer warp ----
// smem layout from `base`: S*stage data bytes, then S full and S empty mbarriers (8 B each).
template <int S>
struct Ring {
  uint32_t data, stage, full, empty;
  __device__ __forceinline__ Ring(uint32_t base, uint32_t stage_bytes)
      : data(base), stage(stage_bytes), full(base + S * stage_bytes), empty(base + S * stage_bytes + 8 * S) {}
  static constexpr uint32_t bytes(uint32_t stage_bytes) { return S * stage_bytes + 16 * S; }
  __device__ __forceinline__ void init(uint32_t consumer_warps) const {  // one thread, then __syncthreads
    for (int s = 0; s < S; ++s) { mb_init(full + 8 * s, 1); mb_init(empty + 8 * s, consumer_warps); }
    mb_fence_init();
  }
  __device__ __forceinline__ uint32_t slot(uint32_t i) const { return data + (i % S) * stage; }
  // Producer lane: load #i (0, 1, 2, ...) of `n` bytes (multiple of 16) from `src`.
  __device__ __forceinline__ bool produce(uint32_t i, const void* src, uint32_t n, int* err) const {
    if (i >= S && !mb_wait(empty + 8 * (i % S), ((i / S) + 1) & 1, err, E_EMPTY)) return false;
    mb_expect_tx(full + 8 * (i % S), n);
    bulk_g2s(slot(i), src, n, full + 8 * (i % S));
    return true;
  }
  __device__ __forceinline__ bool acquire(uint32_t i, int* err) const {
    return mb_wait(full + 8 * (i % S), (i / S) & 1, err, E_FULL);
  }
  __device__ __forceinline__ void release(uint32_t i) const {  // all lanes of each consumer warp
    __syncwarp();
    if ((threadIdx.x & 31) == 0) mb_arrive(empty + 8 * (i % S));
  }
};

}  // namespace lab

// ---- shared (trackb/cuda/ep_local.cu) ----
// Expert-parallel local ids: one definition for E0's align (assembled with its local-id line calling this) and
// Track B's plan; the decode layer gets it with the lab:: slice (work/muse_decode_layer/v2/tools/sync_trackb.py).
namespace ep {

// Local expert of global id `id` on the rank owning [local_start, local_start + n_local) (mod n_experts), else -1.
// Negative ids are never local: SGLang's EP expert_map writes -1 for routes owned by other ranks, and padded graph
// rows arrive as -1. Without the guard, (-1 - 224) mod 256 = 31 would route them to the last rank's expert 255.
__host__ __device__ __forceinline__ int local_expert(int id, int local_start, int n_local, int n_experts) {
  if (id < 0) return -1;
  const int l = ((id - local_start) % n_experts + n_experts) % n_experts;
  return l < n_local ? l : -1;
}

}  // namespace ep

// ---- E0 (work/muse_moe_w4a16/e0/submission.py CUDA_SRC, verbatim except its align's local-id line, which calls ep::local_expert) ----

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>

#include <c10/cuda/CUDAStream.h>
#include <torch/types.h>

namespace mmx {

__device__ __forceinline__ float2 bf2_to_f2(uint32_t u) {
  __nv_bfloat162 h;
  memcpy(&h, &u, 4);
  return __bfloat1622float2(h);
}

__device__ __forceinline__ uint32_t f2_to_bf2(float a, float b) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  uint32_t u;
  memcpy(&u, &h, 4);
  return u;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// ---------------------------------------------------------------------------------------------
// Local expert ids and Marlin's block alignment, one block. Local id = (id - local_start) mod E, -1 outside
// [0, n_local) (as expert_map). Per local expert its pairs in ascending flat order, padded to bsm with the
// sentinel P = T * topk; blocks ordered by expert; non-local pairs are left out (Marlin skips expert -1
// blocks, silu_and_mul and the finalize skip id -1 rows). ntpp counts live blocks only, so Marlin never
// scans past an invalid block. Deterministic: ballot prefix sums, no atomics.
struct AlignParams {
  const int* topk_ids;
  int* local_ids;
  int* sorted_ids;
  int* expert_ids;
  int* ntpp;
  int local_start, n_local, n_experts, bsm, P;
  int cap, nblk;  // sorted_ids / expert_ids lengths, sized as moe_align_block_size sizes them
};

__global__ void __launch_bounds__(1024) moe_align_kernel(const AlignParams p) {
  __shared__ int cnt[64], boff[64], s_run;
  extern __shared__ int lid[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nw = blockDim.x >> 5;
  const int P = p.P;
  for (int i = tid; i < P; i += blockDim.x) {
    const int m = ep::local_expert(p.topk_ids[i], p.local_start, p.n_local, p.n_experts);
    lid[i] = m;
    p.local_ids[i] = m;
  }
  __syncthreads();
  for (int e = warp; e < p.n_local; e += nw) {
    int c = 0;
    for (int base = 0; base < P; base += 32) {
      const bool hit = base + lane < P && lid[base + lane] == e;
      c += __popc(__ballot_sync(0xffffffffu, hit));
    }
    if (lane == 0) cnt[e] = c;
  }
  __syncthreads();
  if (tid == 0) {
    int run = 0;
    for (int e = 0; e < p.n_local; ++e) {
      boff[e] = run;
      run += (cnt[e] + p.bsm - 1) / p.bsm;
    }
    *p.ntpp = run * p.bsm;
    s_run = run;
  }
  __syncthreads();
  // Past the live blocks, the stock align's padding: sentinel rows and expert -1.
  for (int i = s_run * p.bsm + tid; i < p.cap; i += blockDim.x) p.sorted_ids[i] = P;
  for (int b = s_run + tid; b < p.nblk; b += blockDim.x) p.expert_ids[b] = -1;
  for (int e = warp; e < p.n_local; e += nw) {
    const int nb = (cnt[e] + p.bsm - 1) / p.bsm;
    for (int b = lane; b < nb; b += 32) p.expert_ids[boff[e] + b] = e;
    int* out = p.sorted_ids + (size_t)boff[e] * p.bsm;
    int pos = 0;
    for (int base = 0; base < P; base += 32) {
      const bool hit = base + lane < P && lid[base + lane] == e;
      const unsigned m = __ballot_sync(0xffffffffu, hit);
      if (hit) out[pos + __popc(m & ((1u << lane) - 1u))] = base + lane;
      pos += __popc(m);
    }
    for (int i = cnt[e] + lane; i < nb * p.bsm; i += 32) out[i] = P;
  }
}

// ---------------------------------------------------------------------------------------------
// Post-expert finalize, as SGLang's Triton kernel (and its torch fallback below 32 tokens):
// per live slot f = y * w (fp32), f *= rsqrt(mean(f^2) + eps), acc += f * weight; dead slots
// (expert outside [local_start, local_start + n_local)) are skipped; one bf16 rounding at the end.
// One block per token, D / 8 threads; a token with no live slot stores zeros, the bits of the empty sum.
struct FinalizeParams {
  const __nv_bfloat16* y;  // [T, topk, D]
  const float* wts;
  const int* topk_ids;  // [T, topk] global expert ids, -1 = none
  int local_start, n_local;
  const __nv_bfloat16* w;
  __nv_bfloat16* out;      // [T, D]
  int T, D;
  float eps;
};

template <int TOPK>
__global__ void __launch_bounds__(512, 3) finalize_kernel(const FinalizeParams p) {
  __shared__ float red[16][TOPK];
  const int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nw = blockDim.x >> 5;
  bool live[TOPK], any_live = false;
#pragma unroll
  for (int k = 0; k < TOPK; ++k) {
    live[k] = (unsigned)(__ldg(p.topk_ids + t * TOPK + k) - p.local_start) < (unsigned)p.n_local;
    any_live |= live[k];
  }
  // Uniform per block (one token), so no thread of it reaches the __syncthreads below.
  if (!any_live) {
    reinterpret_cast<uint4*>(p.out + (size_t)t * p.D)[tid] = make_uint4(0u, 0u, 0u, 0u);
    return;
  }
  const uint4 wv = __ldg(reinterpret_cast<const uint4*>(p.w) + tid);
  const uint32_t w4[4] = {wv.x, wv.y, wv.z, wv.w};
  // y is read twice (sum of squares, then output) instead of held in 32 registers: 3 blocks per SM instead of 1.
  const uint4* yrow = reinterpret_cast<const uint4*>(p.y + (size_t)t * TOPK * p.D) + tid;
#pragma unroll
  for (int k = 0; k < TOPK; ++k) {
    // A dead slot's red entry is never read; each slot has its own accumulator, so live sums keep their order.
    if (!live[k]) continue;
    const uint4 yv = __ldg(yrow + (size_t)k * (p.D / 8));
    const uint32_t y4[4] = {yv.x, yv.y, yv.z, yv.w};
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 v = bf2_to_f2(y4[j]);
      const float2 wf = bf2_to_f2(w4[j]);
      const float f0 = v.x * wf.x, f1 = v.y * wf.y;
      ss = fmaf(f0, f0, ss);
      ss = fmaf(f1, f1, ss);
    }
    ss = warp_sum(ss);
    if (lane == 0) red[warp][k] = ss;
  }
  __syncthreads();
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int k = 0; k < TOPK; ++k) {
    if (!live[k]) continue;
    float tot = 0.0f;
    for (int i = 0; i < nw; ++i) tot += red[i][k];
    const float rs = rsqrtf(tot / (float)p.D + p.eps);
    const float s = __ldg(p.wts + t * TOPK + k);
    const uint4 yv = __ldg(yrow + (size_t)k * (p.D / 8));
    const uint32_t y4[4] = {yv.x, yv.y, yv.z, yv.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 v = bf2_to_f2(y4[j]);
      const float2 wf = bf2_to_f2(w4[j]);
      acc[2 * j] += ((v.x * wf.x) * rs) * s;
      acc[2 * j + 1] += ((v.y * wf.y) * rs) * s;
    }
  }
  reinterpret_cast<uint4*>(p.out + (size_t)t * p.D)[tid] =
      make_uint4(f2_to_bf2(acc[0], acc[1]), f2_to_bf2(acc[2], acc[3]), f2_to_bf2(acc[4], acc[5]),
                 f2_to_bf2(acc[6], acc[7]));
}

}  // namespace mmx

// ---------------------------------------------------------------------------------------------
// Torch bindings. Every pointer comes from a tensor at call time; nothing is cached across calls.
namespace {
inline cudaStream_t cur_stream() { return c10::cuda::getCurrentCUDAStream().stream(); }
inline void check(cudaError_t e, const char* what) {
  TORCH_CHECK(e == cudaSuccess, "e0 ", what, ": ", cudaGetErrorString(e));
}
template <typename T>
inline T* ptr(const torch::Tensor& t) {
  return reinterpret_cast<T*>(t.data_ptr());
}
}  // namespace

void mmx_align(torch::Tensor topk_ids, torch::Tensor local_ids, torch::Tensor sorted_ids, torch::Tensor expert_ids,
               torch::Tensor ntpp, int64_t local_start, int64_t n_local, int64_t n_experts, int64_t bsm) {
  mmx::AlignParams p{};
  p.topk_ids = ptr<const int>(topk_ids);
  p.local_ids = ptr<int>(local_ids);
  p.sorted_ids = ptr<int>(sorted_ids);
  p.expert_ids = ptr<int>(expert_ids);
  p.ntpp = ptr<int>(ntpp);
  p.local_start = (int)local_start;
  p.n_local = (int)n_local;
  p.n_experts = (int)n_experts;
  p.bsm = (int)bsm;
  p.P = (int)topk_ids.numel();
  p.cap = (int)sorted_ids.numel();
  p.nblk = (int)expert_ids.numel();
  mmx::moe_align_kernel<<<1, 1024, (size_t)p.P * sizeof(int), cur_stream()>>>(p);
  check(cudaGetLastError(), "align");
}

void mmx_finalize(torch::Tensor y, torch::Tensor wts, torch::Tensor topk_ids, torch::Tensor w, torch::Tensor out,
                  int64_t T, int64_t D, int64_t local_start, int64_t n_local, double eps) {
  TORCH_CHECK(topk_ids.scalar_type() == torch::kInt32 && topk_ids.is_contiguous() && topk_ids.numel() == T * 8,
              "mmx_finalize: int32 [T, 8] topk_ids");
  mmx::FinalizeParams p{};
  p.y = ptr<const __nv_bfloat16>(y);
  p.wts = ptr<const float>(wts);
  p.topk_ids = ptr<const int>(topk_ids);
  p.local_start = (int)local_start;
  p.n_local = (int)n_local;
  p.w = ptr<const __nv_bfloat16>(w);
  p.out = ptr<__nv_bfloat16>(out);
  p.T = (int)T;
  p.D = (int)D;
  p.eps = (float)eps;
  mmx::finalize_kernel<8><<<(unsigned)T, (unsigned)(D / 8), 0, cur_stream()>>>(p);
  check(cudaGetLastError(), "finalize");
}

// ===================================================================================================
// Track B stage 2.2: both NVFP4 W4A16 expert GEMMs of a pass in one persistent kernel (design: NOTES.md).
//   tb_moe<S>    grid = #SMs, 1 CTA/SM. Every CTA builds the same plan from topk_ids (local ids, per-expert
//                route lists, jobs heaviest first, K splits); no CTA waits for another to plan. A producer
//                warp streams 256-row x 256-k weight units (+ their token rows) through lab::Ring<S> to
//                8 consumer warps: weights are the mma M side, tokens N in groups of 8. Work items
//                (job, tile, K slice) come from one queue, every GEMM1 item before every GEMM2 item. A GEMM2
//                item streams its weights at once but copies its inter rows only after the GEMM1 tiles of
//                its K range are published (epoch flags). A K split ends in a last-arriver fixup that sums
//                the fp32 partials in K order, so there is no reduce kernel and the result is deterministic.
//   tb_finalize  E0's finalize arithmetic behind griddepcontrol.wait, launched with PDL behind tb_moe; optional, so a
//                caller with its own finalize (the decode layer) takes y and local_ids instead.
// Split mode runs GEMM1 and GEMM2 as two tb_moe launches (the second with PDL) instead of one.
// K split (s2.1, from check c5c1e24a): only when the routing has fewer GEMM1 tiles than SMs (jobs x 32 < #SMs);
// otherwise every item is a whole tile, since the per-item split-K protocol cost more than the tail it saved.
// The plan never depends on which GEMMs a launch runs, so split and fused launches compute the same sums.
// S = 3 ring stages, or 4 when the token rows fit (T <= 32, kModeStages4). Neither S nor the stage's token rows
// (xrows, from T) changes a single output bit: they size the ring, the plan decides the arithmetic.
// One launch takes up to kMaxPairs pairs (the plan's scratch in the ring) and holds up to kMaxLocal of them on this
// rank (the route list in static smem). T <= kMaxLocal / 8 = 768 always fits; above that a routing with more local
// pairs fails with E_IDX and computes nothing, so callers slice at T_MAX = 768.
// Launch bookkeeping lives in one int32 `sync` tensor (zeroed once in prepare()): every CTA of every launch
// takes a ticket, so ticket / grid numbers the launches (the epoch); the queue and split-K arrival counters
// are double-buffered by epoch parity and each launch zeroes the other parity for the next one; GEMM1 tile
// flags hold the epoch that published them. Nothing needs a reset kernel and an aborted launch cannot
// poison the next one.
// Needs only lab:: (a verbatim slice of work/labs/common.cu) + ep::local_expert (cuda/ep_local.cu), both ahead of
// E0's block, and the binding helpers cur_stream/check/ptr (E0's, or the decode layer's), so the layer can take this
// block as is (work/muse_decode_layer/v2/tools/sync_trackb.py carries ep:: along with lab::).
// ===================================================================================================

namespace tb {

constexpr int kK = 4096;                // both GEMMs reduce over 4096
constexpr int kNKC = kK / 256;          // K units per tile
constexpr uint32_t kCodeBytes = 32768;  // 256 rows x 256 k x 4 bit
constexpr uint32_t kUnitBytes = 36864;  // + 256 rows x 16 E4M3 block scales
constexpr uint32_t kXRowBytes = 512;    // one token's 256 bf16 of a unit
constexpr uint32_t kXStride = 528;      // +16 B makes compute()'s LDS.128 pattern bank-conflict free
constexpr int kConsumers = 8;           // 8 warps x 32 rows = one 256-row tile
constexpr int kThreads = 32 * (1 + kConsumers);
constexpr int kTopK = 8;
constexpr int kNLocal = 32;             // experts in the bank
constexpr int kNT1 = 32, kNT2 = 16;     // 256-row tiles per expert: GEMM1 (2 x 4096 rows), GEMM2 (4096 rows)
constexpr int kJobTok = 64;             // tokens per job, so NG <= 8 groups of 8
constexpr int kMaxPairs = 32768;        // pairs per launch (T <= 4096): the plan's 3 B/pair scratch in the ring
constexpr int kMaxLocal = 6144;         // local pairs per launch (route list): T_MAX(768) * top-k always fits
constexpr int kMaxJobs = kNLocal + kMaxLocal / kJobTok;
constexpr int kBlockF4 = 512;           // one 8 KB partial block = 8 warps x 2 m16 x 32 lanes x float4
constexpr uint32_t kEnd = 0xFFFFFFFFu;
constexpr int kProf = 16;               // u64 stamps per CTA per launch
template <int S>
constexpr uint32_t kMaxRows = S == 3 ? 64 : 32;  // token rows per stage that S stages leave room for
template <int S>
constexpr uint32_t kMaxDyn = S * (kUnitBytes + kMaxRows<S> * kXStride) + 16 * S;
constexpr uint32_t kMinDyn = 118 * 1024;  // more than half of the SM's 228 KB: one CTA per SM
// The plan's scratch (lid + chunk counts, 3 B per pair) must fit the smallest ring data area: S = 3, 8 token rows.
static_assert(3 * kMaxPairs <= 3 * (kUnitBytes + 8 * kXStride), "plan scratch exceeds the ring data area");
static_assert(kMaxPairs <= 65536 && kMaxLocal <= kMaxPairs, "route entries are uint16 pair indices");
// tb_gemm's mode bits. Stages4: 4 ring stages when T <= 32. Prefetch: the producer also prefetches the weight unit
// kPrefetch units ahead of the one it loads into L2. AlwaysSplit: K splits from the targets even with enough tiles.
constexpr int kModeSplit = 1, kModePdlFin = 2, kModePdlMain = 4, kModeStages4 = 8, kModePrefetch = 16,
              kModeAlwaysSplit = 32;
constexpr int kPrefetch = 2;

// sync tensor (int32): ticket, queue[2], plan summary for the host, arrival counters[2], GEMM1 tile flags.
constexpr int kSyncTicket = 0, kSyncQueue = 1, kSyncInfo = 4, kSyncCnt = 16;
constexpr int kCnt = kMaxJobs * (kNT1 + kNT2);  // per parity: GEMM1 (pos, tile) then GEMM2 (pos, tile)
constexpr int kSyncFlag = kSyncCnt + 2 * kCnt;
constexpr int kSyncInts = kSyncFlag + kMaxJobs * kNT1;

struct Mul {
  uint32_t m1, m3, m5, m6;  // 2, 8, 32, 64 at run time: opaque multipliers for the TB_SHL_IMAD variant
};

struct Args {
  const uint8_t* w1;           // repacked banks [32][nt][16][kUnitBytes]
  const uint8_t* w2;
  const __nv_bfloat16* gsb1;   // [32] bf16(global scale) * 256, as Marlin's bf16 global scale
  const __nv_bfloat16* gsb2;
  const __nv_bfloat16* x;      // hidden [T][4096]
  const int* topk_ids;         // [T][8], global expert ids
  __nv_bfloat16* inter;        // [P][4096]
  __nv_bfloat16* y;            // [P][4096]
  __nv_bfloat16* hdbg;         // GEMM1 debug: h [P][8192] (gate | up, Marlin's cache1 layout), or null
  int* local_ids;              // [P] for the finalize, as E0's align writes them
  float* scratch;              // [cap_blocks][2048] fp32 partials
  int* sync;                   // [kSyncInts]
  int* err;                    // sticky error word (lab::Err bits)
  unsigned long long* prof;    // [grid][kProf] for this launch, or null
  int P, phases, local_start, n_local, n_experts;
  int target1, target2;        // when the plan splits K: work items >= target x #SMs per GEMM
  int ks1_force, ks2_force, cap_blocks, xrows, l2ef;
  int prefetch, always_split;  // kModePrefetch, kModeAlwaysSplit
  Mul mul;
};

// Jobs are (expert, up to 64 of its tokens), ordered heaviest first by position. A work item is
// (GEMM, position, 256-row tile, K slice). Built identically by every CTA from topk_ids.
struct Plan {
  int cnt[32], roff[32], jb[33];
  int je[kMaxJobs], joff[kMaxJobs], jn[kMaxJobs];  // by job (expert order)
  int ord[kMaxJobs], goff[kMaxJobs];               // by position: job, token-group prefix
  int nj, ks1, ks2, n1, n2, gtot, p2base, epoch, par;
  uint16_t route[kMaxLocal];  // local pair indices: per expert ascending (E0 align's order), experts in order
  __nv_bfloat16 gsb[2][32];
};

struct Item {
  int g1, pos, tile, ks, nks, e, off, n, ng, kc0, nkc;
};

__host__ __device__ __forceinline__ int ng_class(int n) { return n <= 8 ? 1 : n <= 16 ? 2 : n <= 32 ? 4 : 8; }

// Partial blocks of position p of one GEMM: [goff * nt * ks, (goff + ng) * nt * ks), 8 KB each.
__device__ __forceinline__ int partial_block(int goff, int nt, int ks, int tile, int k, int ng) {
  return (goff * nt + tile * ng) * ks + k * ng;
}

__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.global;" ::: "memory"); }
__device__ __forceinline__ void fence_acq_rel() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }

__device__ __forceinline__ uint64_t l2_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}

__device__ __forceinline__ void bulk_g2s_hint(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar,
                                              uint64_t policy) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
      :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(policy) : "memory");
}

// ---- plan (all threads; 5 barriers). tmp = the ring's data area, unused until the plan's last barrier:
// lid int8 [kMaxPairs], then cc uint16 [kMaxPairs / 32][32] (per 32-pair chunk and expert: count, then offset).
__device__ void build_plan(Plan& s, const Args& a, uint8_t* tmp, uint32_t ticket) {
  int8_t* lid = reinterpret_cast<int8_t*>(tmp);
  uint16_t* cc = reinterpret_cast<uint16_t*>(tmp + kMaxPairs);
  const int tid = threadIdx.x, nthr = blockDim.x, warp = tid >> 5, lane = tid & 31, nwarp = nthr >> 5;
  const int P = a.P, nch = (P + 31) >> 5;
  const uint32_t below = (1u << lane) - 1u;
  if (tid < 32) s.cnt[tid] = 0;
  for (int q = tid; q < nch * 16; q += nthr) reinterpret_cast<uint32_t*>(cc)[q] = 0u;
  const int wlo = (int)((long long)P * blockIdx.x / gridDim.x), whi = (int)((long long)P * (blockIdx.x + 1) / gridDim.x);
  constexpr int U = 8;  // ids loads in flight per thread
  for (int p0 = tid; p0 < P; p0 += U * nthr) {
    int v[U];
#pragma unroll
    for (int u = 0; u < U; ++u) v[u] = p0 + u * nthr < P ? __ldcg(a.topk_ids + p0 + u * nthr) : 0;  // L2: may be a predecessor's output
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int p = p0 + u * nthr;
      if (p < P) {
        const int l = ep::local_expert(v[u], a.local_start, a.n_local, a.n_experts);
        lid[p] = (int8_t)l;
        if ((a.phases & 1) && p >= wlo && p < whi) a.local_ids[p] = l;
      }
    }
  }
  __syncthreads();
  for (int c = warp; c < nch; c += nwarp) {  // chunk counts per expert and expert totals
    const int p = c * 32 + lane;
    const int l = p < P ? lid[p] : -1;
    const uint32_t m = __match_any_sync(~0u, l);
    if (l >= 0 && (m & below) == 0) {
      cc[c * 32 + l] = (uint16_t)__popc(m);
      atomicAdd(&s.cnt[l], __popc(m));
    }
  }
  __syncthreads();
  if (warp == 0) {  // route offsets, jobs per expert, the job table
    const int c = s.cnt[lane], nje = (c + kJobTok - 1) / kJobTok;
    int ic = c, ij = nje;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int vc = __shfl_up_sync(~0u, ic, o), vj = __shfl_up_sync(~0u, ij, o);
      if (lane >= o) { ic += vc; ij += vj; }
    }
    s.roff[lane] = ic - c;
    s.jb[lane] = ij - nje;
    const int nj = __shfl_sync(~0u, ij, 31), nloc = __shfl_sync(~0u, ic, 31);
    if (lane == 31) s.jb[32] = ij;
    __syncwarp();
    if (nj > kMaxJobs || nloc > kMaxLocal) {  // more local pairs than the route list holds: the caller slices
      if (lane == 0) {
        lab::fail(a.err, lab::E_IDX);
        s.nj = 0;
      }
    } else {
      bool fits = true;
      for (int j = lane; j < nj; j += 32) {
        int e = 0;
        while (s.jb[e + 1] <= j) ++e;
        const int ce = s.cnt[e], k = s.jb[e + 1] - s.jb[e], b = j - s.jb[e];
        const int lo = b * ce / k, hi = (b + 1) * ce / k;
        s.je[j] = e;
        s.joff[j] = s.roff[e] + lo;
        s.jn[j] = hi - lo;
        fits &= hi - lo <= a.xrows;
      }
      fits = __all_sync(~0u, fits);
      if (!fits && lane == 0) lab::fail(a.err, lab::E_IDX);  // a job with more tokens than the ring stage holds
      if (lane == 0) s.nj = fits ? nj : 0;
    }
  } else if (warp == 1) {  // per expert (lane), exclusive prefix of the chunk counts
    int run = 0;
    for (int c = 0; c < nch; ++c) {
      const int v = cc[c * 32 + lane];
      cc[c * 32 + lane] = (uint16_t)run;
      run += v;
    }
  }
  __syncthreads();
  const int nj = s.nj;
  for (int c = warp; nj > 0 && c < nch; c += nwarp) {  // route lists: pair p at its expert's offset + earlier pairs
    const int p = c * 32 + lane;
    const int l = p < P ? lid[p] : -1;
    const uint32_t m = __match_any_sync(~0u, l);
    if (l >= 0) s.route[s.roff[l] + cc[c * 32 + l] + __popc(m & below)] = (uint16_t)p;
  }
  for (int j = tid; j < nj; j += nthr) {  // heaviest first, ties by job index
    const int n = s.jn[j];
    int r = 0;
    for (int q = 0; q < nj; ++q) r += (s.jn[q] > n) || (s.jn[q] == n && q < j);
    s.ord[r] = j;
  }
  __syncthreads();
  if (warp == 0) {
    const int per = (nj + 31) / 32, lo = min(nj, lane * per), hi = min(nj, lo + per);
    int sum = 0;
    for (int q = lo; q < hi; ++q) sum += ng_class(s.jn[s.ord[q]]);
    int inc = sum;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(~0u, inc, o);
      if (lane >= o) inc += v;
    }
    int run = inc - sum;
    for (int q = lo; q < hi; ++q) {
      s.goff[q] = run;
      run += ng_class(s.jn[s.ord[q]]);
    }
    const int gtot = __shfl_sync(~0u, inc, 31);
    if (lane == 0) {
      const int grid = (int)gridDim.x;
      int ks1 = 1, ks2 = 1;
      if (nj > 0 && (nj * kNT1 < grid || a.always_split)) {  // too few GEMM1 tiles to give every SM one: split K
        while (ks1 < kNKC && nj * kNT1 * ks1 < a.target1 * grid) ks1 <<= 1;
        while (ks2 < kNKC && nj * kNT2 * ks2 < a.target2 * grid) ks2 <<= 1;
      }
      if (a.ks1_force > 0) ks1 = a.ks1_force;
      if (a.ks2_force > 0) ks2 = a.ks2_force;
      int b1 = 0;
      for (;;) {  // both GEMMs' partials must fit the scratch, whichever GEMMs this launch runs: halve the larger
        b1 = ks1 > 1 ? gtot * kNT1 * ks1 : 0;
        const int b2 = ks2 > 1 ? gtot * kNT2 * ks2 : 0;
        if (b1 + b2 <= a.cap_blocks) break;
        if (ks2 > 1 && (b2 >= b1 || ks1 == 1))
          ks2 >>= 1;
        else
          ks1 >>= 1;
      }
      s.gtot = gtot;
      s.ks1 = ks1;
      s.ks2 = ks2;
      s.p2base = b1;
      s.n1 = (a.phases & 1) ? nj * kNT1 * ks1 : 0;
      s.n2 = (a.phases & 2) ? nj * kNT2 * ks2 : 0;
      s.epoch = (int)(ticket / gridDim.x) + 1;
      s.par = s.epoch & 1;
      if (blockIdx.x == 0) {
        int* info = a.sync + kSyncInfo;
        info[0] = nj;
        info[1] = ks1;
        info[2] = ks2;
        info[3] = nj * kNT1 * ks1;
        info[4] = nj * kNT2 * ks2;
        info[5] = s.epoch;
        info[6] = gtot;
      }
    }
  }
  __syncthreads();
}

__device__ __forceinline__ Item item_at(const Plan& s, int item) {
  Item it;
  it.g1 = item < s.n1;
  const int b = it.g1 ? item : item - s.n1;
  const int nt = it.g1 ? kNT1 : kNT2;
  it.nks = it.g1 ? s.ks1 : s.ks2;
  const int per = nt * it.nks;
  it.pos = b / per;
  const int rem = b - it.pos * per;
  it.tile = rem / it.nks;
  it.ks = rem - it.tile * it.nks;
  const int j = s.ord[it.pos];
  it.e = s.je[j];
  it.off = s.joff[j];
  it.n = s.jn[j];
  it.ng = ng_class(it.n);
  it.nkc = kNKC / it.nks;
  it.kc0 = it.ks * it.nkc;
  return it;
}

// ---- dequant + mma ----
__device__ __forceinline__ __nv_bfloat162 u2b(uint32_t u) {
  __nv_bfloat162 r;
  memcpy(&r, &u, 4);
  return r;
}
__device__ __forceinline__ uint32_t b2u(__nv_bfloat162 r) {
  uint32_t u;
  memcpy(&u, &r, 4);
  return u;
}

#ifndef TB_SHL_IMAD
#define TB_SHL_IMAD 0
#endif
template <int N>
__device__ __forceinline__ uint32_t shl(uint32_t q, uint32_t m) {
#if TB_SHL_IMAD
  uint32_t d;
  asm("mad.lo.u32 %0, %1, %2, 0;" : "=r"(d) : "r"(q), "r"(m));
  return d;
#else
  return q << N;
#endif
}

// lee101's L14 E2M1 decode (refs/lee101_openkernels, muse_moe_w4a16 v14), modified: the repack stores each word
// through a GF(2) inverse (_XDEC_COL), so the four views {q, q << 4, rotl(q, 10), (q >> 2) ^ (q << 6)} masked by MS
// place every code bit where L14 did: 8 integer ops per word instead of 11, bit-identical pairs. Each pair is
// e2m1 * 2^-126 in bf16; times the scale pair (E4M3 * 2^118) it is e2m1 * scale * 2^-8, exact in bf16.
// Pair 0/2 belong to row g (low scale half), pair 1/3 to row g + 8 (high half).
__device__ __forceinline__ void dequant_word(uint32_t q, uint32_t s2, const Mul& a, uint32_t (&f)[4]) {
  constexpr uint32_t MS = 0x81C081C0u, SS = 0x80008000u;
  const __nv_bfloat162 slo = __low2bfloat162(u2b(s2)), shi = __high2bfloat162(u2b(s2)), nz = u2b(SS);
  f[0] = b2u(__hfma2(u2b(q & MS), slo, nz));
  f[1] = b2u(__hfma2(u2b((q << 4) & MS), shi, nz));
  f[2] = b2u(__hfma2(u2b(__funnelshift_l(q, q, 10) & MS), slo, nz));
  f[3] = b2u(__hfma2(u2b(((q >> 2) ^ (q << 6)) & MS), shi, nz));
}

// Two E4M3 bytes (rows g, g + 8) -> bf16x2 of scale * 2^118: the byte lands in bf16 bits 10:4 and the
// exponent gains 238. Exact for every normal E4M3; prepare() routes subnormal/NaN banks to Marlin.
__device__ __forceinline__ uint32_t scale_pair(uint32_t w, uint32_t sel) {
  return __byte_perm(w, 0u, sel) * 16u + 0x77007700u;
}

__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// One unit for consumer warp cw: rows [32 cw, 32 cw + 32) of the tile as m16 i = 0, 1. Sub-chunk c covers
// k [64 c, 64 c + 64); lane (g, t) holds k 64 c + 16 t + [0, 16) of rows g / g + 8, one scale block per row.
// Its 4 words j are the mma steps; within step j, logical k (2t, 2t+1, 2t+8, 2t+9) is physical
// 16 t + 4 j + (0, 1, 2, 3), the same for the token rows read below, so the permutation cancels in the sum.
template <int NG>
__device__ __forceinline__ void compute(uint32_t slot, int cw, int lane, const Mul& a, float (&acc)[2][NG][4]) {
  const uint4 sc = lab::lds128(slot + kCodeBytes + cw * 512 + lane * 16);
  const uint32_t scw[4] = {sc.x, sc.y, sc.z, sc.w};
  const uint32_t xa = slot + kUnitBytes + (lane >> 2) * kXStride + (lane & 3) * 32;
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const uint32_t wa = slot + (uint32_t)(c * kConsumers + cw) * 1024 + lane * 16;
    const uint4 q0 = lab::lds128(wa), q1 = lab::lds128(wa + 512);
    const uint32_t s0 = scale_pair(scw[c], 0x4140u), s1 = scale_pair(scw[c], 0x4342u);
    uint32_t A[2][4][4];
    dequant_word(q0.x, s0, a, A[0][0]);
    dequant_word(q0.y, s0, a, A[0][1]);
    dequant_word(q0.z, s0, a, A[0][2]);
    dequant_word(q0.w, s0, a, A[0][3]);
    dequant_word(q1.x, s1, a, A[1][0]);
    dequant_word(q1.y, s1, a, A[1][1]);
    dequant_word(q1.z, s1, a, A[1][2]);
    dequant_word(q1.w, s1, a, A[1][3]);
#pragma unroll
    for (int n = 0; n < NG; ++n) {
      const uint32_t xr = xa + n * 8 * kXStride + c * 128;
      const uint4 v0 = lab::lds128(xr), v1 = lab::lds128(xr + 16);
      const uint32_t b[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        mma(acc[0][n], A[0][j], b[2 * j], b[2 * j + 1]);
        mma(acc[1][n], A[1][j], b[2 * j], b[2 * j + 1]);
      }
    }
  }
}

// ---- epilogue: Marlin's rounding points (bf16(acc), then a bf16 multiply by bf16(gs)) and SGLang's
// silu_and_mul (bf16 in, fp32 x / (1 + expf(-x)) * up, bf16 out) ----
__device__ __forceinline__ void g1_store(__nv_bfloat16* out, __nv_bfloat16* hdbg, int r, int col, float gate,
                                         float up, __nv_bfloat16 gsb) {
  if (r < 0) return;
  const __nv_bfloat16 hg = __hmul(__float2bfloat16_rn(gate), gsb), hu = __hmul(__float2bfloat16_rn(up), gsb);
  const float gf = __bfloat162float(hg);
  out[(size_t)r * kK + col] = __float2bfloat16_rn(gf / (1.0f + expf(-gf)) * __bfloat162float(hu));
  if (hdbg) {
    hdbg[(size_t)r * 2 * kK + col] = hg;
    hdbg[(size_t)r * 2 * kK + kK + col] = hu;
  }
}

__device__ __forceinline__ void g2_store(__nv_bfloat16* out, int r, int row, float lo, float hi, __nv_bfloat16 gsb) {
  if (r < 0) return;
  out[(size_t)r * kK + row] = __hmul(__float2bfloat16_rn(lo), gsb);
  out[(size_t)r * kK + row + 8] = __hmul(__float2bfloat16_rn(hi), gsb);
}

// C fragment of (m16 i, group n): c0/c1 = row g, tokens 8n + 2t, 8n + 2t + 1; c2/c3 = row g + 8.
// GEMM1 m16 = 8 gate rows over 8 up rows of the same 8 intermediate columns (prepare()'s interleave).
template <int NG>
__device__ void epilogue(const Args& a, const Plan& s, const Item& it, int cw, int lane, const float (&acc)[2][NG][4]) {
  const int g = lane >> 2, t = lane & 3;
  const uint16_t* routes = s.route + it.off;
  const __nv_bfloat16 gsb = s.gsb[it.g1 ? 0 : 1][it.e];
#pragma unroll
  for (int n = 0; n < NG; ++n) {
    const int q = n * 8 + 2 * t;
    const int r0 = q < it.n ? (int)routes[q] : -1;
    const int r1 = q + 1 < it.n ? (int)routes[q + 1] : -1;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      if (it.g1) {
        const int col = it.tile * 128 + cw * 16 + i * 8 + g;
        g1_store(a.inter, a.hdbg, r0, col, acc[i][n][0], acc[i][n][2], gsb);
        g1_store(a.inter, a.hdbg, r1, col, acc[i][n][1], acc[i][n][3], gsb);
      } else {
        const int row = it.tile * 256 + cw * 32 + i * 16 + g;
        g2_store(a.y, r0, row, acc[i][n][0], acc[i][n][2], gsb);
        g2_store(a.y, r1, row, acc[i][n][1], acc[i][n][3], gsb);
      }
    }
  }
}

// Partial k of (position, tile): blk + k * NG blocks; block n holds token group n, fragment-native float4.
template <int NG>
__device__ __forceinline__ void store_partial(float4* p, int cw, int lane, const float (&acc)[2][NG][4]) {
#pragma unroll
  for (int n = 0; n < NG; ++n)
#pragma unroll
    for (int i = 0; i < 2; ++i)
      __stcg(p + n * kBlockF4 + (cw * 2 + i) * 32 + lane, make_float4(acc[i][n][0], acc[i][n][1], acc[i][n][2], acc[i][n][3]));
}

// acc = sum of the nks partials in K order, the last arriver's own included (read back), so the sum does not
// depend on which CTA arrived last. U partials' loads are in flight at once.
template <int NG>
__device__ __forceinline__ void sum_partials(const float4* blk, int nks, int cw, int lane, float (&acc)[2][NG][4]) {
  constexpr int U = NG <= 2 ? 4 : NG == 4 ? 2 : 1;
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int n = 0; n < NG; ++n) acc[i][n][0] = acc[i][n][1] = acc[i][n][2] = acc[i][n][3] = 0.0f;
  for (int k0 = 0; k0 < nks; k0 += U) {
    float4 v[U][NG][2];
#pragma unroll
    for (int u = 0; u < U; ++u)
#pragma unroll
      for (int n = 0; n < NG; ++n)
#pragma unroll
        for (int i = 0; i < 2; ++i)
          v[u][n][i] = k0 + u < nks ? __ldcg(blk + ((k0 + u) * NG + n) * kBlockF4 + (cw * 2 + i) * 32 + lane)
                                    : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int u = 0; u < U; ++u)
      if (k0 + u < nks)
#pragma unroll
        for (int n = 0; n < NG; ++n)
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            acc[i][n][0] += v[u][n][i].x;
            acc[i][n][1] += v[u][n][i].y;
            acc[i][n][2] += v[u][n][i].z;
            acc[i][n][3] += v[u][n][i].w;
          }
  }
}

// ---- producer: one warp; lane 0 owns the ring barriers, all lanes issue the token-row copies ----

// A fused GEMM2 item: every lane acquires the flags of the GEMM1 tiles [2 kc0, 2 kc0 + 2 nkc) of its job
// (lane t checks tile 2 kc0 + t), then fences the async proxy before its cp.async.bulk reads of inter.
__device__ bool wait_tiles(const Args& a, const Plan& s, const Item& it, int lane, unsigned long long& hand) {
  const int nf = 2 * it.nkc;
  const uint32_t* f = reinterpret_cast<const uint32_t*>(a.sync + kSyncFlag) + it.pos * kNT1 + 2 * it.kc0 + lane;
  const uint32_t e = (uint32_t)s.epoch;
  uint64_t t0 = 0;
  for (uint32_t k = 0;; ++k) {
    const bool done = lane >= nf || lab::ld_acquire(f) == e;
    if (__all_sync(~0u, done)) break;
    if (k == 0) t0 = lab::gtimer();
    if ((k & 7) == 7) {
      const bool late = __any_sync(~0u, lab::gtimer() - t0 > LAB_TIMEOUT_NS);
      if (late || __any_sync(~0u, lab::aborted(a.err))) {
        if (late && lane == 0) lab::fail(a.err, lab::E_HAND);
        return false;
      }
      __nanosleep(64);
    }
  }
  if (t0) hand += lab::gtimer() - t0;
  fence_proxy_async();
  return true;
}

template <int S>
__device__ bool produce_unit(const Args& a, const Plan& s, const lab::Ring<S>& ring, uint32_t* meta, uint32_t i,
                             uint32_t tag, const uint8_t* wsrc, const Item& it, int kc, int lane, uint64_t policy,
                             bool dep, unsigned long long& hand) {
  const uint32_t slot = i % S, full = ring.full + 8 * slot;
  bool ok = true;
  if (lane == 0) {
    if (i >= S) ok = lab::mb_wait(ring.empty + 8 * slot, ((i / S) + 1) & 1, a.err, lab::E_EMPTY);
    if (ok) {
      meta[slot] = tag;
      lab::mb_expect_tx(full, kUnitBytes + (uint32_t)it.n * kXRowBytes);
      if (a.l2ef)
        bulk_g2s_hint(ring.slot(i), wsrc, kUnitBytes, full, policy);
      else
        lab::bulk_g2s(ring.slot(i), wsrc, kUnitBytes, full);
      if (a.prefetch && kc + kPrefetch < it.kc0 + it.nkc)
        lab::bulk_prefetch_l2(wsrc + kPrefetch * kUnitBytes, kUnitBytes);
    }
  }
  if (!__shfl_sync(~0u, ok, 0)) return false;
  if (dep && !wait_tiles(a, s, it, lane, hand)) return false;
  const uint32_t xs = ring.slot(i) + kUnitBytes;
  const uint16_t* route = s.route + it.off;
  const __nv_bfloat16* src = it.g1 ? a.x : a.inter;
  const int sh = it.g1 ? 3 : 0;  // GEMM1 rows are tokens (pair / top-k), GEMM2 rows are pairs
  for (int q = lane; q < it.n; q += 32)
    lab::bulk_g2s(xs + q * kXStride, src + (size_t)(route[q] >> sh) * kK + kc * 256, kXRowBytes, full);
  return true;
}

template <int S>
__device__ void producer(const Args& a, const Plan& s, const lab::Ring<S>& ring, uint32_t* meta,
                         unsigned long long* pf) {
  const int lane = threadIdx.x & 31;
  const uint64_t policy = l2_evict_first();
  const int ntot = s.n1 + s.n2;
  const bool fused = a.phases == 3;
  int* queue = a.sync + kSyncQueue + s.par;
  unsigned long long hand = 0;
  uint32_t i = 0;
  int item = (int)blockIdx.x;  // first item static; the queue hands out #SMs, #SMs + 1, ...
  bool ok = true;
  while (ok && item < ntot) {
    int next = 0;
    if (lane == 0) next = (int)gridDim.x + atomicAdd(queue, 1);  // claimed now, used after this item
    const Item it = item_at(s, item);
    const uint8_t* wt = (it.g1 ? a.w1 : a.w2) + (size_t)(it.e * (it.g1 ? kNT1 : kNT2) + it.tile) * kNKC * kUnitBytes;
    for (int u = 0; ok && u < it.nkc; ++u, ++i) {
      const int kc = it.kc0 + u;
      ok = produce_unit<S>(a, s, ring, meta, i, (uint32_t)item << 4 | (uint32_t)kc, wt + (size_t)kc * kUnitBytes, it,
                           kc, lane, policy, fused && !it.g1 && u == 0, hand);
    }
    item = __shfl_sync(~0u, next, 0);
  }
  if (ok && lane == 0) {
    const uint32_t slot = i % S;
    if (i < S || lab::mb_wait(ring.empty + 8 * slot, ((i / S) + 1) & 1, a.err, lab::E_EMPTY)) {
      meta[slot] = kEnd;
      lab::mb_arrive(ring.full + 8 * slot);
    }
  }
  if (pf && lane == 0) {
    pf[8] = hand;
    pf[13] = lab::gtimer();
  }
}

// ---- consumers ----

// The 8 consumer warps' barrier: an mbarrier, so a wait is bounded like every other wait (a named barrier
// would hang the other warps if one warp left on an error).
struct CBar {
  uint32_t bar, phase;
  __device__ __forceinline__ bool sync(int* err) {
    __syncwarp();
    if ((threadIdx.x & 31) == 0) lab::mb_arrive(bar);
    const bool ok = lab::mb_wait(bar, phase, err, lab::E_BAR);
    phase ^= 1u;
    return __all_sync(~0u, ok);
  }
};

template <int S, int NG>
__device__ bool run_item(const Args& a, const Plan& s, const lab::Ring<S>& ring, const uint32_t* meta, const Item& it,
                         uint32_t tag0, uint32_t& i, int cw, int lane, CBar& cb, int* bcast, unsigned long long* pf) {
  float acc[2][NG][4];
#pragma unroll
  for (int m = 0; m < 2; ++m)
#pragma unroll
    for (int n = 0; n < NG; ++n) acc[m][n][0] = acc[m][n][1] = acc[m][n][2] = acc[m][n][3] = 0.0f;
  for (int u = 0; u < it.nkc; ++u, ++i) {
    if (u > 0) {
      if (!ring.acquire(i, a.err)) return false;
      if (meta[i % S] != tag0 + (uint32_t)u) {
        lab::fail(a.err, lab::E_IDX);
        return false;
      }
    }
    compute<NG>(ring.slot(i), cw, lane, a.mul, acc);
    ring.release(i);
  }
  const bool lead = pf && cw == 0 && lane == 0;
  if (lead) pf[it.g1 ? 3 : 6] = lab::gtimer();
  if (it.nks > 1) {
    const int nt = it.g1 ? kNT1 : kNT2;
    float4* blk = reinterpret_cast<float4*>(a.scratch) +
                  (size_t)((it.g1 ? 0 : s.p2base) + partial_block(s.goff[it.pos], nt, it.nks, it.tile, 0, NG)) * kBlockF4;
    store_partial<NG>(blk + it.ks * NG * kBlockF4, cw, lane, acc);
    fence_acq_rel();  // release: this thread's partial before the arrival below
    if (!cb.sync(a.err)) return false;
    if (cw == 0 && lane == 0) {
      int* cnt = a.sync + kSyncCnt + s.par * kCnt + (it.g1 ? it.pos * kNT1 : kMaxJobs * kNT1 + it.pos * kNT2) + it.tile;
      *bcast = atomicAdd(cnt, 1);
      fence_acq_rel();  // acquire: the earlier arrivals' partials
    }
    if (!cb.sync(a.err)) return false;
    if (*bcast != it.nks - 1) return true;  // another CTA's slice arrives later and finishes the tile
    fence_acq_rel();
    sum_partials<NG>(blk, it.nks, cw, lane, acc);
    if (lead) pf[10] += 1;
  }
  epilogue<NG>(a, s, it, cw, lane, acc);
  if (it.g1 && a.phases == 3) {  // publish the tile to fused GEMM2 items (their inter reads are async-proxy)
    fence_proxy_async();
    fence_acq_rel();
    if (!cb.sync(a.err)) return false;
    if (cw == 0 && lane == 0)
      lab::st_release(reinterpret_cast<uint32_t*>(a.sync + kSyncFlag) + it.pos * kNT1 + it.tile, (uint32_t)s.epoch);
  }
  if (lead) pf[it.g1 ? 4 : 7] = lab::gtimer();
  return true;
}

template <int S>
__device__ void consumer(const Args& a, const Plan& s, const lab::Ring<S>& ring, const uint32_t* meta, uint32_t cbar,
                         int* bcast, unsigned long long* pf) {
  const int cw = (int)(threadIdx.x >> 5) - 1, lane = threadIdx.x & 31, ct = (int)threadIdx.x - 32;
  {  // the next launch's queue and arrival counters (the other parity), before any wait of this launch
    int* cnt = a.sync + kSyncCnt + (s.par ^ 1) * kCnt;
    const int lo = (int)((long long)kCnt * blockIdx.x / gridDim.x), hi = (int)((long long)kCnt * (blockIdx.x + 1) / gridDim.x);
    for (int q = lo + ct; q < hi; q += 32 * kConsumers) cnt[q] = 0;
    if (blockIdx.x == 0 && ct == 0) a.sync[kSyncQueue + (s.par ^ 1)] = 0;
  }
  const bool lead = pf && cw == 0 && lane == 0;
  CBar cb{cbar, 0u};
  uint32_t i = 0;
  bool first2 = true;
  for (;;) {
    if (!ring.acquire(i, a.err)) return;
    const uint32_t tag = meta[i % S];
    if (tag == kEnd) break;
    const Item it = item_at(s, (int)(tag >> 4));
    if ((int)(tag & 15u) != it.kc0) {
      lab::fail(a.err, lab::E_IDX);
      return;
    }
    if (lead) {
      if (i == 0) pf[2] = lab::gtimer();
      if (!it.g1 && first2) pf[5] = lab::gtimer();
    }
    first2 &= (bool)it.g1;
    bool ok;
    switch (it.ng) {
      case 1: ok = run_item<S, 1>(a, s, ring, meta, it, tag, i, cw, lane, cb, bcast, pf); break;
      case 2: ok = run_item<S, 2>(a, s, ring, meta, it, tag, i, cw, lane, cb, bcast, pf); break;
      case 4: ok = run_item<S, 4>(a, s, ring, meta, it, tag, i, cw, lane, cb, bcast, pf); break;
      default: ok = run_item<S, 8>(a, s, ring, meta, it, tag, i, cw, lane, cb, bcast, pf); break;
    }
    if (!ok) return;
    if (lead) pf[9] += 1;
  }
  if (lead) pf[12] = lab::gtimer();
}

// Stamps (prof row of the CTA, globaltimer ns unless noted): 0 start, 1 plan done, 2 first unit landed,
// 3 / 4 last GEMM1 compute / finish (epilogue or fixup + publish), 5 first GEMM2 unit, 6 / 7 last GEMM2
// compute / finish, 8 producer flag-wait ns, 9 items, 10 fixups, 11 smid, 12 consumers done, 13 producer done.
template <int S>
__global__ void __launch_bounds__(kThreads, 1) tb_moe(const __grid_constant__ Args a) {
  extern __shared__ __align__(128) uint8_t smem[];
  __shared__ Plan s;
  __shared__ uint32_t meta[S];
  __shared__ __align__(8) uint64_t cbar;
  __shared__ int bcast;
  unsigned long long* pf = a.prof ? a.prof + (size_t)blockIdx.x * kProf : nullptr;
  const lab::Ring<S> ring(lab::smem_u32(smem), kUnitBytes + (uint32_t)a.xrows * kXStride);
  if (threadIdx.x == 0) {
    lab::mb_init(lab::smem_u32(&cbar), kConsumers);
    ring.init(kConsumers);
  }
  if (threadIdx.x < 64) s.gsb[threadIdx.x >> 5][threadIdx.x & 31] = (threadIdx.x < 32 ? a.gsb1 : a.gsb2)[threadIdx.x & 31];
  if (pf && threadIdx.x == 0) {
    for (int k = 0; k < kProf; ++k) pf[k] = 0;
    pf[11] = lab::smid();
  }
  lab::pdl_wait();  // split mode's GEMM2 launch: GEMM1 is complete. Routing and bookkeeping only after this.
  if (pf && threadIdx.x == 0) pf[0] = lab::gtimer();
  uint32_t ticket = 0;
  if (threadIdx.x == 0) ticket = atomicAdd(reinterpret_cast<unsigned*>(a.sync) + kSyncTicket, 1u);
  build_plan(s, a, smem, ticket);
  lab::pdl_trigger();
  if (pf && threadIdx.x == 0) pf[1] = lab::gtimer();
  if (threadIdx.x < 32)
    producer<S>(a, s, ring, meta, pf);
  else
    consumer<S>(a, s, ring, meta, lab::smem_u32(&cbar), &bcast, pf);
}

// E0's finalize_kernel<8> (the same arithmetic in the same order) behind griddepcontrol.wait: launched with PDL it
// is resident before tb_moe ends. Only the norm weight, a prepare() constant, is read before the wait; local ids
// and y (tb_moe's outputs) are read through L2. Stamps: pf[2t] start, pf[2t + 1] end of block t.
struct FinParams {
  const __nv_bfloat16* y;  // [T * top-k][4096]
  const float* wts;        // [T][top-k]
  const int* local_ids;    // [T * top-k], -1 = not on this rank (slot skipped)
  const __nv_bfloat16* w;  // [4096] effective norm weight (1 + w)
  __nv_bfloat16* out;      // [T][4096]
  float eps;
};

__device__ __forceinline__ float2 bf2_f2(uint32_t u) { return __bfloat1622float2(u2b(u)); }
__device__ __forceinline__ uint32_t f2_bf2(float a, float b) { return b2u(__floats2bfloat162_rn(a, b)); }

__global__ void __launch_bounds__(512) tb_finalize(const FinParams p, unsigned long long* pf) {
  __shared__ float red[16][kTopK];
  const int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nw = blockDim.x >> 5;
  const uint4 wv = __ldg(reinterpret_cast<const uint4*>(p.w) + tid);
  lab::pdl_wait();
  if (pf && tid == 0) pf[2 * t] = lab::gtimer();
  const uint32_t w4[4] = {wv.x, wv.y, wv.z, wv.w};
  bool live[kTopK], any_live = false;
  uint4 yv[kTopK];
#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    live[k] = __ldcg(p.local_ids + t * kTopK + k) >= 0;
    any_live |= live[k];
  }
  // Uniform per block (one token): zeros are the bits of the empty sum, and no thread reaches the __syncthreads.
  if (!any_live) {
    reinterpret_cast<uint4*>(p.out + (size_t)t * kK)[tid] = make_uint4(0u, 0u, 0u, 0u);
    if (pf && tid == 0) pf[2 * t + 1] = lab::gtimer();
    return;
  }
#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    yv[k] = make_uint4(0u, 0u, 0u, 0u);
    if (live[k]) yv[k] = __ldcg(reinterpret_cast<const uint4*>(p.y + ((size_t)t * kTopK + k) * kK) + tid);
  }
  float ss[kTopK];
#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    const uint32_t y4[4] = {yv[k].x, yv[k].y, yv[k].z, yv[k].w};
    ss[k] = 0.0f;
    // A dead slot's sum is never read; each slot has its own accumulator, so live sums keep their order.
    if (!live[k]) continue;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 v = bf2_f2(y4[j]);
      const float2 wf = bf2_f2(w4[j]);
      const float f0 = v.x * wf.x, f1 = v.y * wf.y;
      ss[k] = fmaf(f0, f0, ss[k]);
      ss[k] = fmaf(f1, f1, ss[k]);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) ss[k] += __shfl_xor_sync(0xffffffffu, ss[k], o);
  }
  if (lane == 0) {
#pragma unroll
    for (int k = 0; k < kTopK; ++k) red[warp][k] = ss[k];
  }
  __syncthreads();
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    if (!live[k]) continue;
    float tot = 0.0f;
    for (int i = 0; i < nw; ++i) tot += red[i][k];
    const float rs = rsqrtf(tot / (float)kK + p.eps);
    const float sw = __ldg(p.wts + t * kTopK + k);
    const uint32_t y4[4] = {yv[k].x, yv[k].y, yv[k].z, yv[k].w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 v = bf2_f2(y4[j]);
      const float2 wf = bf2_f2(w4[j]);
      acc[2 * j] += ((v.x * wf.x) * rs) * sw;
      acc[2 * j + 1] += ((v.y * wf.y) * rs) * sw;
    }
  }
  reinterpret_cast<uint4*>(p.out + (size_t)t * kK)[tid] =
      make_uint4(f2_bf2(acc[0], acc[1]), f2_bf2(acc[2], acc[3]), f2_bf2(acc[4], acc[5]), f2_bf2(acc[6], acc[7]));
  if (pf && tid == 0) pf[2 * t + 1] = lab::gtimer();
}

}  // namespace tb

// ---------------------------------------------------------------------------------------------
// Track B bindings (cur_stream / check / ptr come from E0's binding block above).
namespace {
int g_tb_sms = 0;

template <typename... KArgs, typename... Args>
void tb_launch(void (*k)(KArgs...), unsigned grid, unsigned block, size_t smem, bool pdl, const char* what,
               Args&&... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(block);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = cur_stream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = pdl ? at : nullptr;
  cfg.numAttrs = pdl ? 1 : 0;
  check(cudaLaunchKernelEx(&cfg, k, std::forward<Args>(args)...), what);
}
}  // namespace

int64_t tb_setup() {
  int dev = 0;
  check(cudaGetDevice(&dev), "tb_setup device");
  check(cudaDeviceGetAttribute(&g_tb_sms, cudaDevAttrMultiProcessorCount, dev), "tb_setup sms");
  check(cudaFuncSetAttribute(tb::tb_moe<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)tb::kMaxDyn<3>),
        "tb_setup smem 3");
  check(cudaFuncSetAttribute(tb::tb_moe<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)tb::kMaxDyn<4>),
        "tb_setup smem 4");
  return g_tb_sms;
}

// One pass of T tokens (T <= 768 always fits; up to 4096 when <= kMaxLocal pairs are local, else E_IDX and no work):
// tb_moe (fused, or GEMM1 then GEMM2 with PDL in split mode), then the finalize into
// out, or no finalize when out is empty (the caller finalizes from y and local_ids). Mode bits: kModeSplit,
// kModePdlFin (finalize behind PDL), kModePdlMain (the first tb_moe behind PDL, for a caller whose previous kernel
// writes topk_ids), kModeStages4, kModePrefetch, kModeAlwaysSplit (experiments). Every launch uses grid = #SMs: the
// sync tensor's ticket arithmetic depends on it.
void tb_gemm(int64_t mode, torch::Tensor w1, torch::Tensor gsb1, torch::Tensor w2, torch::Tensor gsb2, torch::Tensor x,
             torch::Tensor topk_ids, torch::Tensor topk_weights, torch::Tensor norm_w, torch::Tensor out,
             torch::Tensor inter, torch::Tensor y, torch::Tensor local_ids, torch::Tensor hdbg, torch::Tensor scratch,
             torch::Tensor sync, torch::Tensor err, torch::Tensor prof, int64_t local_start, int64_t n_local,
             int64_t n_experts, int64_t target1, int64_t target2, int64_t ks1_force, int64_t ks2_force,
             int64_t l2_evict_first, double eps) {
  TORCH_CHECK(g_tb_sms > 0, "tb_gemm: call tb_setup() first");
  const int64_t T = x.size(0), P = topk_ids.numel();
  const bool fin = out.numel() != 0;
  TORCH_CHECK(x.size(1) == tb::kK && P == T * tb::kTopK && P >= 1 && P <= tb::kMaxPairs, "tb_gemm: token count");
  TORCH_CHECK(n_local == tb::kNLocal && n_experts >= n_local, "tb_gemm: 32 local experts");
  TORCH_CHECK(w1.numel() == (int64_t)tb::kNLocal * tb::kNT1 * tb::kNKC * tb::kUnitBytes &&
                  w2.numel() == (int64_t)tb::kNLocal * tb::kNT2 * tb::kNKC * tb::kUnitBytes,
              "tb_gemm: weight bank sizes");
  TORCH_CHECK(gsb1.numel() == tb::kNLocal && gsb2.numel() == tb::kNLocal, "tb_gemm: global scales");
  TORCH_CHECK(inter.size(0) >= P && inter.size(1) == tb::kK && y.size(0) >= P && y.size(1) == tb::kK &&
                  local_ids.numel() >= P, "tb_gemm: inter/y/local_ids shapes");
  TORCH_CHECK(!fin || (out.size(0) == T && out.size(1) == tb::kK && topk_weights.numel() == P &&
                       norm_w.numel() == tb::kK), "tb_gemm: finalize shapes");
  TORCH_CHECK(hdbg.numel() == 0 || hdbg.numel() >= P * 2 * tb::kK, "tb_gemm: hdbg size");
  TORCH_CHECK(sync.numel() >= tb::kSyncInts && err.numel() >= 1, "tb_gemm: sync/err sizes");
  TORCH_CHECK(ks1_force == 0 || (ks1_force > 0 && ks1_force <= tb::kNKC && (ks1_force & (ks1_force - 1)) == 0),
              "tb_gemm: ks1_force must be 0 or a power of two <= 16");
  TORCH_CHECK(ks2_force == 0 || (ks2_force > 0 && ks2_force <= tb::kNKC && (ks2_force & (ks2_force - 1)) == 0),
              "tb_gemm: ks2_force must be 0 or a power of two <= 16");
  TORCH_CHECK(target1 >= 1 && target2 >= 1, "tb_gemm: item targets >= 1");
  const int grid = g_tb_sms;
  const bool split = (mode & tb::kModeSplit) != 0, pdl_fin = (mode & tb::kModePdlFin) != 0;
  const bool pdl_main = (mode & tb::kModePdlMain) != 0;
  TORCH_CHECK(prof.numel() == 0 || prof.numel() >= (int64_t)2 * grid * tb::kProf + 2 * T, "tb_gemm: prof size");
  tb::Args a{};
  a.w1 = ptr<const uint8_t>(w1);
  a.w2 = ptr<const uint8_t>(w2);
  a.gsb1 = ptr<const __nv_bfloat16>(gsb1);
  a.gsb2 = ptr<const __nv_bfloat16>(gsb2);
  a.x = ptr<const __nv_bfloat16>(x);
  a.topk_ids = ptr<const int>(topk_ids);
  a.inter = ptr<__nv_bfloat16>(inter);
  a.y = ptr<__nv_bfloat16>(y);
  a.hdbg = hdbg.numel() ? ptr<__nv_bfloat16>(hdbg) : nullptr;
  a.local_ids = ptr<int>(local_ids);
  a.scratch = ptr<float>(scratch);
  a.sync = ptr<int>(sync);
  a.err = ptr<int>(err);
  unsigned long long* pf = prof.numel() ? ptr<unsigned long long>(prof) : nullptr;
  a.prof = pf;
  a.P = (int)P;
  a.local_start = (int)local_start;
  a.n_local = (int)n_local;
  a.n_experts = (int)n_experts;
  a.target1 = (int)target1;
  a.target2 = (int)target2;
  a.ks1_force = (int)ks1_force;
  a.ks2_force = (int)ks2_force;
  a.cap_blocks = (int)(scratch.numel() / (4 * tb::kBlockF4));
  a.xrows = 8 * tb::ng_class((int)std::min<int64_t>(T, tb::kJobTok));
  a.l2ef = l2_evict_first ? 1 : 0;
  a.mul = tb::Mul{2u, 8u, 32u, 64u};
  a.prefetch = (mode & tb::kModePrefetch) != 0;
  a.always_split = (mode & tb::kModeAlwaysSplit) != 0;
  const bool four = (mode & tb::kModeStages4) && (uint32_t)a.xrows <= tb::kMaxRows<4>;
  const uint32_t stage = tb::kUnitBytes + (uint32_t)a.xrows * tb::kXStride;
  const uint32_t dyn = std::max<uint32_t>(four ? lab::Ring<4>::bytes(stage) : lab::Ring<3>::bytes(stage), tb::kMinDyn);
  void (*kern)(tb::Args) = four ? tb::tb_moe<4> : tb::tb_moe<3>;
  if (split) {
    a.phases = 1;
    tb_launch(kern, grid, tb::kThreads, dyn, pdl_main, "tb_moe g1", a);
    a.phases = 2;
    a.prof = pf ? pf + (size_t)grid * tb::kProf : nullptr;
    tb_launch(kern, grid, tb::kThreads, dyn, true, "tb_moe g2", a);
  } else {
    a.phases = 3;
    tb_launch(kern, grid, tb::kThreads, dyn, pdl_main, "tb_moe", a);
  }
  if (!fin) return;
  tb::FinParams f{};
  f.y = ptr<const __nv_bfloat16>(y);
  f.wts = ptr<const float>(topk_weights);
  f.local_ids = ptr<const int>(local_ids);
  f.w = ptr<const __nv_bfloat16>(norm_w);
  f.out = ptr<__nv_bfloat16>(out);
  f.eps = (float)eps;
  unsigned long long* pff = pf ? pf + (size_t)2 * grid * tb::kProf : nullptr;
  tb_launch(tb::tb_finalize, (unsigned)T, (unsigned)(tb::kK / 8), 0, pdl_fin, "tb_finalize", f, pff);
}
