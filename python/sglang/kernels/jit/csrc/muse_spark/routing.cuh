// Fused MuseSpark MoE routing: normalize -> bias -> iterative top-k -> renormalize.
//
// Drop-in replacement for the Triton `fused_muse_spark_routing_kernel_topk8`
// (python/sglang/kernels/ops/moe/muse_spark_routing.py). One warp owns one token
// row; the whole row lives in registers (kExpertsPerLane per lane), each lane
// sorts its slice once, and each of the kTopK rounds pops one head.
//
// Bit-exactness with Triton is a hard requirement (the emitted expert ids must
// match, so every float op must round identically). The float helpers below
// reproduce the exact PTX Triton emits for `tl.sigmoid` / `tl.exp` / `/`.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <cstdint>

namespace sglang {

namespace muse_spark {

inline constexpr float kNegInf = -__builtin_huge_valf();
// fp32(log2(e)) == 0x3FB8AA3B, the constant Triton folds into tl.exp.
inline constexpr float kLog2e = 1.4426950408889634f;

SGL_DEVICE float ex2_approx(float x) {
  float r;
  asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

// Triton lowers `a / b` on fp32 to div.full.f32, not the div.rn.f32 nvcc emits.
SGL_DEVICE float div_full(float a, float b) {
  float r;
  asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

// triton/language/standard.py:50 -- `1 / (1 + exp(-x))`, lowered as
// sub.f32 / mul.f32 / ex2.approx.f32 / add.f32 / div.full.f32.
SGL_DEVICE float triton_sigmoid(float x) {
  return div_full(1.0f, ex2_approx((0.0f - x) * kLog2e) + 1.0f);
}

SGL_DEVICE float triton_exp(float x) {
  return ex2_approx(x * kLog2e);
}

// kExpertsPerLane must be a multiple of 4 (128-bit row loads) and covers
// kExpertsPerLane * 32 experts. Lane `l` holds expert v*128 + l*4 + j at
// register slot v*4 + j, monotone in the slot -- both the stable sort and the
// group-ballot tie-break rely on that to reproduce tl.argmax.
template <int kTopK_, int kExpertsPerLane_, int kNormMode_, int kWarpsPerBlock_>
struct RoutingTrait {
  static constexpr int kTopK = kTopK_;
  static constexpr int kExpertsPerLane = kExpertsPerLane_;
  static constexpr int kVecsPerLane = kExpertsPerLane_ / 4;
  static constexpr int kNormMode = kNormMode_;  // 0 = sigmoid, 1 = softmax
  static constexpr int kWarpsPerBlock = kWarpsPerBlock_;
  static constexpr int kMaxExperts = kExpertsPerLane_ * 32;

  static_assert(kExpertsPerLane_ % 4 == 0);
  static_assert(kTopK_ >= 1 && kTopK_ <= 32);
};

struct RoutingParams {
  const float* __restrict__ gating_output;
  const float* __restrict__ bias;
  float* __restrict__ topk_weights;
  int32_t* __restrict__ topk_ids;
  int32_t* __restrict__ packed_topk_ids;             // nullptr => not requested
  const int32_t* __restrict__ local_expert_mapping;  // nullptr => identity
  const int32_t* __restrict__ num_valid_tokens;      // nullptr => all rows real
  int32_t* __restrict__ expert_load;                 // nullptr => no load counting
  int num_tokens;
  int num_experts;
  int64_t stride_gm;
  int64_t stride_wm;
  int64_t stride_im;
  int64_t stride_pm;
  float router_output_multiplier;
  float route_scale;
  float division_eps;
};

/// \brief TRT-LLM packed routing slot: expert id in the high half, the bf16 bits
/// of the weight in the low half. Matches ``_pack_id_weight`` in the Triton op.
SGL_DEVICE int32_t pack_id_weight(int32_t expert_id, float weight) {
  const auto w = DTypeTrait<bf16_t>::from(weight);
  uint16_t bits;
  __builtin_memcpy(&bits, &w, sizeof(bits));
  return (expert_id << 16) | static_cast<int32_t>(bits);
}

/// One token row per warp; shared by routing_kernel and routing_align_kernel (bit-identical routes).
template <typename Trait, bool kUsePDL, bool kSmemIds = false>
SGL_DEVICE void route_token(const RoutingParams& params, const int token, int* s_ids = nullptr) {
  using namespace device;
  constexpr int kEPL = Trait::kExpertsPerLane;
  constexpr int kTopK = Trait::kTopK;
  constexpr int kGroupExperts = 4 * kWarpThreads;

  const int lane = threadIdx.x % kWarpThreads;

  // Read before the PDL wait: num_valid_tokens comes from an earlier kernel.
  if (params.num_valid_tokens != nullptr && token >= *params.num_valid_tokens) {
    if (lane < kTopK) {
      params.topk_ids[token * params.stride_im + lane] = -1;
      // Zero weights too: finalizers that sum every slot must not read NaN garbage.
      params.topk_weights[token * params.stride_wm + lane] = 0.f;
      // The Triton op emits the id sentinel with a zero weight half.
      if (params.packed_topk_ids != nullptr) {
        params.packed_topk_ids[token * params.stride_pm + lane] = -1 << 16;
      }
      if constexpr (kSmemIds) s_ids[token * kTopK + lane] = -1;
    }
    return;
  }

  PDLWaitPrimary<kUsePDL>();

  const float* __restrict__ row = params.gating_output + static_cast<int64_t>(token) * params.stride_gm;
  float score[kEPL];
  int expert[kEPL];

#pragma unroll
  for (int v = 0; v < Trait::kVecsPerLane; ++v) {
    const int base = v * kGroupExperts + lane * 4;
    float4 g = make_float4(kNegInf, kNegInf, kNegInf, kNegInf);
    if (base < params.num_experts) g = *reinterpret_cast<const float4*>(row + base);
    score[v * 4 + 0] = g.x;
    score[v * 4 + 1] = g.y;
    score[v * 4 + 2] = g.z;
    score[v * 4 + 3] = g.w;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      expert[v * 4 + j] = base + j;
  }

#pragma unroll
  for (int s = 0; s < kEPL; ++s)
    score[s] *= params.router_output_multiplier;

  if constexpr (Trait::kNormMode == 0) {
#pragma unroll
    for (int s = 0; s < kEPL; ++s)
      score[s] = triton_sigmoid(score[s]);
  } else {
    float lane_max = kNegInf;
#pragma unroll
    for (int s = 0; s < kEPL; ++s)
      if (expert[s] < params.num_experts && score[s] > lane_max) lane_max = score[s];
    const float row_max = warp::reduce_max(lane_max);
    float lane_sum = 0.0f;
#pragma unroll
    for (int s = 0; s < kEPL; ++s) {
      score[s] = (expert[s] < params.num_experts) ? triton_exp(score[s] - row_max) : 0.0f;
      lane_sum += score[s];
    }
    const float row_sum = warp::reduce_sum(lane_sum);
#pragma unroll
    for (int s = 0; s < kEPL; ++s)
      score[s] = div_full(score[s], row_sum);
  }

  float biased[kEPL];
#pragma unroll
  for (int v = 0; v < Trait::kVecsPerLane; ++v) {
    const int base = v * kGroupExperts + lane * 4;
    float4 b = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (base < params.num_experts) b = *reinterpret_cast<const float4*>(params.bias + base);
    biased[v * 4 + 0] = b.x;
    biased[v * 4 + 1] = b.y;
    biased[v * 4 + 2] = b.z;
    biased[v * 4 + 3] = b.w;
  }

  PDLTriggerSecondary<kUsePDL>();

  float key[kEPL];
#pragma unroll
  for (int s = 0; s < kEPL; ++s) {
    if (expert[s] < params.num_experts) {
      key[s] = biased[s] + score[s];
    } else {
      score[s] = 0.0f;
      key[s] = kNegInf;
    }
  }

  // Must be a stable sort: equal keys keep their slot order and slots are
  // monotone in expert id, which is tl.argmax's lowest-index-wins tie-break.
#pragma unroll
  for (int r = 0; r < kEPL; ++r) {
#pragma unroll
    for (int i = r % 2; i + 1 < kEPL; i += 2) {
      const bool swap = key[i + 1] > key[i];
      const float k0 = swap ? key[i + 1] : key[i];
      const float k1 = swap ? key[i] : key[i + 1];
      const int e0 = swap ? expert[i + 1] : expert[i];
      const int e1 = swap ? expert[i] : expert[i + 1];
      const float s0 = swap ? score[i + 1] : score[i];
      const float s1 = swap ? score[i] : score[i + 1];
      key[i] = k0;
      key[i + 1] = k1;
      expert[i] = e0;
      expert[i + 1] = e1;
      score[i] = s0;
      score[i + 1] = s1;
    }
  }

  float score_sum = 0.0f;
  int out_id = 0;
  float out_score = 0.0f;

#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    const float round_max = warp::reduce_max(key[0]);
    const bool is_head = key[0] == round_max;

    // Lowest expert id among the tied heads: within one kGroupExperts-wide
    // group the id is monotone in the lane, so the lowest set bit of the lowest
    // non-empty group's ballot owns the round.
    unsigned owners = 0;
#pragma unroll
    for (int g = Trait::kVecsPerLane - 1; g >= 0; --g) {
      const unsigned m = __ballot_sync(warp::kFullMask, is_head && expert[0] / kGroupExperts == g);
      owners = (m != 0u) ? m : owners;
    }
    const int owner = __ffs(owners) - 1;
    const int winner = __shfl_sync(warp::kFullMask, expert[0], owner);
    const float selected = __shfl_sync(warp::kFullMask, score[0], owner);

    // Tapered pop: after round k a lane can be popped at most kTopK-1-k more
    // times, so slots past that can never surface and need not be maintained.
    const bool pop = expert[0] == winner;
#pragma unroll
    for (int s = 0; s + 1 < kEPL; ++s)
      if (s + k <= kTopK - 2) {
        key[s] = pop ? key[s + 1] : key[s];
        expert[s] = pop ? expert[s + 1] : expert[s];
        score[s] = pop ? score[s + 1] : score[s];
      }
    // Only reachable when kTopK > kEPL: a lane popped kEPL times is exhausted
    // and must stop winning rounds.
    if (kEPL - 1 + k <= kTopK - 2) key[kEPL - 1] = pop ? kNegInf : key[kEPL - 1];

    score_sum += selected;
    if (lane == k) {
      out_id = winner;
      out_score = selected;
    }
  }

  score_sum += params.division_eps;
  const float inv_sum_scaled = div_full(params.route_scale, score_sum);
  if (lane < kTopK) {
    const int32_t id =
        (params.local_expert_mapping != nullptr) ? params.local_expert_mapping[out_id] : static_cast<int32_t>(out_id);
    const float weight = out_score * inv_sum_scaled;
    params.topk_ids[token * params.stride_im + lane] = id;
    params.topk_weights[token * params.stride_wm + lane] = weight;
    if constexpr (kSmemIds) s_ids[token * kTopK + lane] = id;
    if (params.packed_topk_ids != nullptr) {
      params.packed_topk_ids[token * params.stride_pm + lane] = pack_id_weight(id, weight);
    }
    // Per-expert route counts (emitted ids; -1 = not on this rank) for EPLB.
    if (params.expert_load != nullptr && id >= 0) atomicAdd(params.expert_load + id, 1);
  }
}

template <typename Trait, bool kUsePDL>
__global__ void routing_kernel(const RoutingParams __grid_constant__ params) {
  const int token = blockIdx.x * Trait::kWarpsPerBlock + static_cast<int>(threadIdx.x / device::kWarpThreads);
  if (token >= params.num_tokens) return;
  route_token<Trait, kUsePDL>(params, token);
}

// Routing + Marlin route alignment in one launch (decode): _moe_align_small_numel_kernel's tables (bucket 0 = id -1,
// buckets ascending, padded to block_size, pad slots = numel), routes in (token, slot) order up to kAlignMaxPairs.

inline constexpr int kAlignMaxPairs = 256;    // tokens * topk
inline constexpr int kAlignMaxBuckets = 512;  // experts + 1
inline constexpr int kAlignThreads = 512;     // per CTA: >= buckets, so the align has one bucket per thread
inline constexpr int kAlignMaxWarps = kAlignThreads / 32;
inline constexpr int kAlignMaxCtas = 8;       // portable cluster size
inline constexpr int kAlignMaxRoutes = 2048;  // > kAlignMaxPairs: no cluster, the last CTA aligns

struct MarlinAlignParams {
  int32_t* __restrict__ sorted_token_ids;
  int32_t* __restrict__ expert_ids;
  int32_t* __restrict__ num_tokens_post_pad;  // [1], or [2] with the inactive-prefix count
  int num_buckets;                            // align experts + 1
  int block_size;
  int write_inactive_prefix_count;
  int tokens_per_cta;                         // routing warps per CTA
  int* ticket;                                // [1], zero between launches (> kAlignMaxPairs routes)
};

/// Bucket `tid` holds `cnt` routes: block expert ids, padded total and pad slots; s_excl = first slot per bucket.
SGL_DEVICE void marlin_align_tables(const MarlinAlignParams& ap, int cnt, int numel, int* s_excl, int* s_warp_sum) {
  const int tid = static_cast<int>(threadIdx.x), lane = tid % device::kWarpThreads, warp = tid / device::kWarpThreads;
  const int bm = ap.block_size, nblk = (cnt + bm - 1) / bm, padded = nblk * bm;
  // Exclusive scan of the padded populations in bucket order.
  int incl = padded;
#pragma unroll
  for (int d = 1; d < device::kWarpThreads; d <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, incl, d);
    if (lane >= d) incl += v;
  }
  if (lane == device::kWarpThreads - 1) s_warp_sum[warp] = incl;
  __syncthreads();
  int excl = incl - padded, total = 0;
#pragma unroll 1
  for (int w = 0; w < kAlignMaxWarps; ++w) {
    const int v = s_warp_sum[w];
    excl += (w < warp) ? v : 0;
    total += v;
  }
  if (tid < ap.num_buckets) {
    s_excl[tid] = excl;
    if (numel <= kAlignMaxPairs) {
#pragma unroll 1
      for (int q = 0; q < nblk; ++q) ap.expert_ids[excl / bm + q] = tid - 1;  // bucket 0 -> -1 (inactive)
    }
  }
  if (tid == 0) {
    ap.num_tokens_post_pad[0] = total;
    if (ap.write_inactive_prefix_count) ap.num_tokens_post_pad[1] = nblk;  // bucket 0's blocks
  }
  // Pad slots first, then the routes over them (the barrier orders the two).
#pragma unroll 1
  for (int i = tid; i < total; i += kAlignThreads) ap.sorted_token_ids[i] = numel;
  __syncthreads();
#pragma unroll 1
  for (int q = tid; numel > kAlignMaxPairs && q * bm < total; q += kAlignThreads) {  // last bucket starting <= block q
    int lo = 0, hi = ap.num_buckets - 1;
    while (lo < hi) {
      const int mid = (lo + hi + 1) / 2;
      if (s_excl[mid] <= q * bm) lo = mid; else hi = mid - 1;
    }
    ap.expert_ids[q] = lo - 1;  // bucket 0 -> -1 (inactive)
  }
}

/// Whole-CTA alignment of s_ids, one bucket per thread; kept compact (runs once, fetched cold from L2).
template <int kTopK>
SGL_DEVICE void marlin_align_cta(const RoutingParams& params, const MarlinAlignParams& ap, const int* s_ids) {
  constexpr int kMaxChunks = kAlignMaxPairs / device::kWarpThreads;  // 8
  __shared__ int s_chunk_cnt[kMaxChunks][kAlignMaxBuckets];         // per 32-route chunk bucket counts
  __shared__ int s_excl[kAlignMaxBuckets];
  __shared__ int s_warp_sum[kAlignMaxWarps];

  const int tid = static_cast<int>(threadIdx.x);
  const int nthreads = static_cast<int>(blockDim.x);
  const int lane = tid % device::kWarpThreads;
  const int warp = tid / device::kWarpThreads;
  const int numel = params.num_tokens * kTopK;
  const int nchunks = (numel + device::kWarpThreads - 1) / device::kWarpThreads;

#pragma unroll 1
  for (int i = tid; i < nchunks * kAlignMaxBuckets; i += nthreads) (&s_chunk_cnt[0][0])[i] = 0;
  __syncthreads();
  // Chunk c = routes [32c, 32c + 32) on warp c: rank among equal buckets by lane.
  const int pr = tid;  // route handled by this thread (warps < nchunks)
  const int my_b = (pr < numel) ? s_ids[pr] + 1 : -1;
  int my_rank = 0;
  if (warp < nchunks) {
    const unsigned mm = __match_any_sync(0xffffffffu, my_b);
    const unsigned lt = mm & ((1u << lane) - 1u);
    my_rank = __popc(lt);
    if (pr < numel && lt == 0u) s_chunk_cnt[warp][my_b] = __popc(mm);
  }
  __syncthreads();
  // Bucket `tid`: padded population, and the route's rank among the bucket's routes in earlier chunks.
  int cnt = 0;
#pragma unroll 1
  for (int c = 0; c < nchunks; ++c) {
    if (tid < ap.num_buckets) cnt += s_chunk_cnt[c][tid];
    if (pr < numel && c < warp) my_rank += s_chunk_cnt[c][my_b];
  }
  marlin_align_tables(ap, cnt, numel, s_excl, s_warp_sum);
  if (pr < numel) ap.sorted_token_ids[s_excl[my_b] + my_rank] = pr;
}

/// The CTA that routes last (atomic ticket; no CTA waits) aligns every route. Routes of one bucket land in
/// atomic order, which Marlin's outputs do not depend on (rows are independent).
template <int kTopK>
SGL_DEVICE void marlin_align_last_cta(const RoutingParams& params, const MarlinAlignParams& ap) {
  constexpr int kPer = kAlignMaxRoutes / kAlignThreads;
  __shared__ int s_cnt[kAlignMaxBuckets], s_excl[kAlignMaxBuckets], s_warp_sum[kAlignMaxWarps], s_last;
  const int tid = static_cast<int>(threadIdx.x), numel = params.num_tokens * kTopK;
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    s_last = atomicAdd(ap.ticket, 1) == static_cast<int>(gridDim.x) - 1;
    if (s_last) *ap.ticket = 0;
    __threadfence();
  }
  __syncthreads();
  if (!s_last) return;
  for (int b = tid; b < kAlignMaxBuckets; b += kAlignThreads) s_cnt[b] = 0;
  __syncthreads();
  int my_b[kPer], my_r[kPer];
#pragma unroll
  for (int j = 0; j < kPer; ++j) {  // all loads in flight first
    const int pr = tid + j * kAlignThreads;
    my_b[j] = pr < numel ? __ldcg(params.topk_ids + (pr / kTopK) * params.stride_im + pr % kTopK) + 1 : -1;
  }
  const int lane = tid % device::kWarpThreads;
#pragma unroll
  for (int j = 0; j < kPer; ++j) {  // one atomic per (warp, bucket): bucket 0 holds most routes
    const unsigned mm = __match_any_sync(0xffffffffu, my_b[j]);
    const int leader = __ffs(mm) - 1;
    int base = 0;
    if (lane == leader && my_b[j] >= 0) base = atomicAdd(s_cnt + my_b[j], __popc(mm));
    my_r[j] = __shfl_sync(0xffffffffu, base, leader) + __popc(mm & ((1u << lane) - 1u));
  }
  __syncthreads();
  marlin_align_tables(ap, tid < ap.num_buckets ? s_cnt[tid] : 0, numel, s_excl, s_warp_sum);
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    const int pr = tid + j * kAlignThreads;
    if (pr < numel) ap.sorted_token_ids[s_excl[my_b[j]] + my_r[j]] = pr;
  }
}

template <typename Trait, bool kUsePDL>
__global__ void __launch_bounds__(kAlignThreads, 1)
    routing_align_kernel(const RoutingParams __grid_constant__ params, const MarlinAlignParams __grid_constant__ ap) {
  // CTA r routes tokens [r * tpc, (r + 1) * tpc); CTA 0 gathers the others' ids over DSMEM and aligns.
  constexpr int kTopK = Trait::kTopK;
  __shared__ int s_ids[kAlignMaxPairs];
  const int warp = static_cast<int>(threadIdx.x / device::kWarpThreads);
  const int rank = static_cast<int>(blockIdx.x);
  const int tpc = ap.tokens_per_cta;
  const int token = rank * tpc + warp;
  if (warp < tpc && token < params.num_tokens)
    route_token<Trait, kUsePDL, true>(params, token, s_ids - rank * tpc * kTopK);
  if (params.num_tokens * kTopK > kAlignMaxPairs) {
    marlin_align_last_cta<kTopK>(params, ap);
    return;
  }
  if (gridDim.x > 1) {
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (rank != 0) {
      // Keep this CTA's shared memory alive until CTA 0 has read it (relaxed: nothing to publish; a release arrive
      // costs a GPU-scope membar).
      asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
      return;
    }
    const int numel = params.num_tokens * kTopK;
    for (int pr = tpc * kTopK + static_cast<int>(threadIdx.x); pr < numel; pr += kAlignThreads) {
      const int src = pr / (tpc * kTopK);
      const uint32_t local = static_cast<uint32_t>(__cvta_generic_to_shared(s_ids + (pr - src * tpc * kTopK)));
      uint32_t remote;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(local), "r"(src));
      int v;
      asm volatile("ld.shared::cluster.u32 %0, [%1];" : "=r"(v) : "r"(remote) : "memory");
      s_ids[pr] = v;
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");  // done reading the peers
  }
  __syncthreads();
  marlin_align_cta<kTopK>(params, ap, s_ids);
  if (gridDim.x > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

}  // namespace muse_spark

namespace muse_spark_host {

/// Validates the routing tensors and fills RoutingParams (shared by both entry points).
template <typename Trait>
inline muse_spark::RoutingParams make_routing_params(
    tvm::ffi::TensorView gating_output,                        // [T, E] fp32
    tvm::ffi::TensorView bias,                                 // [E] fp32
    tvm::ffi::TensorView topk_weights,                         // [T, K] fp32 (out)
    tvm::ffi::TensorView topk_ids,                             // [T, K] int32 (out)
    tvm::ffi::Optional<tvm::ffi::TensorView> packed_topk_ids,  // [T, K] int32 (out)
    tvm::ffi::Optional<tvm::ffi::TensorView> local_expert_mapping,
    tvm::ffi::Optional<tvm::ffi::TensorView> num_valid_tokens,
    tvm::ffi::Optional<tvm::ffi::TensorView> expert_load,  // [>= max emitted id + 1] int32 (accumulated)
    double router_output_multiplier,
    double route_scale,
    double division_eps) {
  using namespace host;
  constexpr int kTopK = Trait::kTopK;
  SymbolicSize T{"num_tokens"};
  SymbolicSize E{"num_experts"};
  SymbolicSize K{"topk"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();

  TensorMatcher({T, E}).with_dtype<fp32_t>().with_device(device_).verify(gating_output);
  TensorMatcher({E}).with_dtype<fp32_t>().with_device(device_).verify(bias);
  TensorMatcher({T, K}).with_dtype<fp32_t>().with_device(device_).verify(topk_weights);
  TensorMatcher({T, K}).with_dtype<int32_t>().with_device(device_).verify(topk_ids);

  const int num_tokens = static_cast<int>(T.unwrap());
  const int num_experts = static_cast<int>(E.unwrap());

  RuntimeCheck(static_cast<int>(K.unwrap()) == kTopK, "topk mismatch: got ", K.unwrap(), ", compiled for ", kTopK);
  RuntimeCheck(num_experts <= Trait::kMaxExperts, "num_experts ", num_experts, " exceeds ", Trait::kMaxExperts);
  // 128-bit row loads: rows must stay 16B aligned and whole vectors in-bounds.
  RuntimeCheck(num_experts % 4 == 0, "num_experts must be a multiple of 4, got ", num_experts);
  RuntimeCheck(gating_output.stride(0) % 4 == 0, "gating_output row stride must be a multiple of 4");
  RuntimeCheck(gating_output.stride(1) == 1 && bias.stride(0) == 1, "gating_output / bias must be row-contiguous");
  RuntimeCheck(topk_weights.stride(1) == 1 && topk_ids.stride(1) == 1, "topk outputs must be row-contiguous");

  muse_spark::RoutingParams params{
      .gating_output = static_cast<const float*>(gating_output.data_ptr()),
      .bias = static_cast<const float*>(bias.data_ptr()),
      .topk_weights = static_cast<float*>(topk_weights.data_ptr()),
      .topk_ids = static_cast<int32_t*>(topk_ids.data_ptr()),
      .packed_topk_ids = nullptr,
      .local_expert_mapping = nullptr,
      .num_valid_tokens = nullptr,
      .num_tokens = num_tokens,
      .num_experts = num_experts,
      .stride_gm = gating_output.stride(0),
      .stride_wm = topk_weights.stride(0),
      .stride_im = topk_ids.stride(0),
      .stride_pm = 0,
      .router_output_multiplier = static_cast<float>(router_output_multiplier),
      .route_scale = static_cast<float>(route_scale),
      .division_eps = static_cast<float>(division_eps),
  };

  if (packed_topk_ids.has_value()) {
    const auto& packed = packed_topk_ids.value();
    TensorMatcher({T, K}).with_dtype<int32_t>().with_device(device_).verify(packed);
    RuntimeCheck(packed.stride(1) == 1, "packed_topk_ids must be row-contiguous");
    params.packed_topk_ids = static_cast<int32_t*>(packed.data_ptr());
    params.stride_pm = packed.stride(0);
  }
  if (local_expert_mapping.has_value()) {
    TensorMatcher({E}).with_dtype<int32_t>().with_device(device_).verify(local_expert_mapping.value());
    params.local_expert_mapping = static_cast<const int32_t*>(local_expert_mapping.value().data_ptr());
  }
  if (num_valid_tokens.has_value()) {
    SymbolicSize One{"num_valid_numel"};
    TensorMatcher({One}).with_dtype<int32_t>().with_device(device_).verify(num_valid_tokens.value());
    RuntimeCheck(One.unwrap() == 1, "num_valid_tokens must be a 1-element tensor");
    params.num_valid_tokens = static_cast<const int32_t*>(num_valid_tokens.value().data_ptr());
  }
  if (expert_load.has_value()) {
    SymbolicSize N{"num_load_slots"};
    TensorMatcher({N}).with_dtype<int32_t>().with_device(device_).verify(expert_load.value());
    // Emitted ids index it: local slots under a local mapping, else logical experts.
    RuntimeCheck(local_expert_mapping.has_value() || N.unwrap() >= num_experts,
                 "expert_load needs a slot per emitted expert id");
    params.expert_load = static_cast<int32_t*>(expert_load.value().data_ptr());
  }
  return params;
}

}  // namespace muse_spark_host

template <int kTopK, int kExpertsPerLane, int kNormMode, int kWarpsPerBlock, bool kUsePDL>
void fused_muse_spark_routing(
    tvm::ffi::TensorView gating_output,
    tvm::ffi::TensorView bias,
    tvm::ffi::TensorView topk_weights,
    tvm::ffi::TensorView topk_ids,
    tvm::ffi::Optional<tvm::ffi::TensorView> packed_topk_ids,
    tvm::ffi::Optional<tvm::ffi::TensorView> local_expert_mapping,
    tvm::ffi::Optional<tvm::ffi::TensorView> num_valid_tokens,
    tvm::ffi::Optional<tvm::ffi::TensorView> expert_load,
    double router_output_multiplier,
    double route_scale,
    double division_eps) {
  using namespace host;
  using Trait = muse_spark::RoutingTrait<kTopK, kExpertsPerLane, kNormMode, kWarpsPerBlock>;
  const muse_spark::RoutingParams params = muse_spark_host::make_routing_params<Trait>(
      gating_output, bias, topk_weights, topk_ids, packed_topk_ids, local_expert_mapping, num_valid_tokens,
      expert_load, router_output_multiplier, route_scale, division_eps);
  const DLDevice device = gating_output.device();
  const int num_tokens = params.num_tokens;
  if (num_tokens == 0) return;

  const dim3 grid(static_cast<unsigned>((num_tokens + kWarpsPerBlock - 1) / kWarpsPerBlock));
  LaunchKernel(grid, kWarpsPerBlock * device::kWarpThreads, device, 0)
      .enable_pdl(kUsePDL)(muse_spark::routing_kernel<Trait, kUsePDL>, params);
}

/// Routing + Marlin route alignment; tokens * topk <= 2048, buffers sized like moe_align_block_size's.
template <int kTopK, int kExpertsPerLane, int kNormMode, bool kUsePDL>
void fused_muse_spark_routing_align(
    tvm::ffi::TensorView gating_output,
    tvm::ffi::TensorView bias,
    tvm::ffi::TensorView topk_weights,
    tvm::ffi::TensorView topk_ids,
    tvm::ffi::Optional<tvm::ffi::TensorView> packed_topk_ids,
    tvm::ffi::Optional<tvm::ffi::TensorView> local_expert_mapping,
    tvm::ffi::Optional<tvm::ffi::TensorView> num_valid_tokens,
    tvm::ffi::Optional<tvm::ffi::TensorView> expert_load,
    double router_output_multiplier,
    double route_scale,
    double division_eps,
    tvm::ffi::TensorView sorted_token_ids,     // [>= padded total] int32 (out)
    tvm::ffi::TensorView expert_ids,           // [>= padded total / block_size] int32 (out)
    tvm::ffi::TensorView num_tokens_post_pad,  // [1] or [2] int32 (out)
    int64_t align_num_experts,
    int64_t block_size,
    bool write_inactive_prefix_count,
    int64_t tokens_per_cta,
    tvm::ffi::TensorView ticket) {
  using namespace host;
  using Trait = muse_spark::RoutingTrait<kTopK, kExpertsPerLane, kNormMode, 1>;
  const muse_spark::RoutingParams params = muse_spark_host::make_routing_params<Trait>(
      gating_output, bias, topk_weights, topk_ids, packed_topk_ids, local_expert_mapping, num_valid_tokens,
      expert_load, router_output_multiplier, route_scale, division_eps);
  const DLDevice device = gating_output.device();
  const int num_tokens = params.num_tokens;
  const int64_t numel = static_cast<int64_t>(num_tokens) * kTopK;
  const bool cluster = numel <= muse_spark::kAlignMaxPairs;
  RuntimeCheck(numel <= muse_spark::kAlignMaxRoutes, "routing+align covers tokens * topk <= ",
               muse_spark::kAlignMaxRoutes, ", got ", numel);
  RuntimeCheck(align_num_experts + 1 <= muse_spark::kAlignMaxBuckets, "align experts ", align_num_experts, " > ",
               muse_spark::kAlignMaxBuckets - 1);
  RuntimeCheck(block_size >= 1, "block_size");
  // Upper bound of the padded total (moe_align_block_size's buffer size).
  const int64_t max_padded =
      numel < align_num_experts + 1 ? numel * block_size : numel + (align_num_experts + 1) * (block_size - 1);
  RuntimeCheck(sorted_token_ids.numel() >= max_padded && sorted_token_ids.is_contiguous(), "sorted_token_ids size");
  RuntimeCheck(expert_ids.numel() >= div_ceil(max_padded, block_size) && expert_ids.is_contiguous(), "expert_ids size");
  RuntimeCheck(num_tokens_post_pad.numel() == (write_inactive_prefix_count ? 2 : 1), "num_tokens_post_pad size");
  const auto is_i32 = [](const tvm::ffi::TensorView& t) {
    return t.dtype().code == kDLInt && t.dtype().bits == 32 && t.dtype().lanes == 1;
  };
  RuntimeCheck(is_i32(sorted_token_ids) && is_i32(expert_ids) && is_i32(num_tokens_post_pad),
               "alignment buffers must be int32");
  if (num_tokens == 0) return;

  const muse_spark::MarlinAlignParams ap{
      .sorted_token_ids = static_cast<int32_t*>(sorted_token_ids.data_ptr()),
      .expert_ids = static_cast<int32_t*>(expert_ids.data_ptr()),
      .num_tokens_post_pad = static_cast<int32_t*>(num_tokens_post_pad.data_ptr()),
      .num_buckets = static_cast<int>(align_num_experts + 1),
      .block_size = static_cast<int>(block_size),
      .write_inactive_prefix_count = write_inactive_prefix_count ? 1 : 0,
      .tokens_per_cta = static_cast<int>(tokens_per_cta),
      .ticket = static_cast<int32_t*>(ticket.data_ptr()),
  };
  RuntimeCheck(tokens_per_cta >= 1 && tokens_per_cta <= muse_spark::kAlignMaxWarps, "tokens_per_cta");
  const int ctas = static_cast<int>(div_ceil(num_tokens, tokens_per_cta));
  RuntimeCheck(!cluster || ctas <= muse_spark::kAlignMaxCtas, "routing+align: ", ctas, " CTAs > cluster limit");
  LaunchKernel(dim3(ctas), muse_spark::kAlignThreads, device, 0)
      .config({.use_pdl = kUsePDL, .cluster_dim = dim3(cluster ? ctas : 1)})(
          muse_spark::routing_align_kernel<Trait, kUsePDL>, params, ap);
}

}  // namespace sglang
