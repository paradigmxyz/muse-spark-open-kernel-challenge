// Fused bf16 PushPlane all-reduce + post-norm + gated residual + pre-norm (+ router_out).
//   - M <= 32: 1-shot NVLS multicast push + SM90 DSMEM cluster (C=8 / C=4), zero barriers.
//   - M > 32:  2-shot column-sliced push + exact 2-pass CTA reduction (C=1), zero barriers.
#pragma once

#include <sgl_kernel/distributed/communicator.cuh>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include "norm_residual.cuh"

#include <algorithm>
#include <cstdint>

namespace sglang {

namespace muse_ar_norm {

using device::distributed::PushWorkSpace;

template <uint32_t kWorld>
struct Params {
  PushWorkSpace<kWorld> ws;
  uint32_t num_counters;
  uint32_t rank;
  uint32_t num_rows;
  const bf16_t* local_partial;
  NormResidualParams norm;
};

template <int kNumThreads, uint32_t kWorld>
SGL_DEVICE uint32_t begin_phase(const Params<kWorld>& p) {
  const uint32_t phase = p.ws.counter[blockIdx.x].get() & 1;
  if (blockIdx.x == 0) {
    for (uint32_t i = gridDim.x + threadIdx.x; i < p.num_counters; i += kNumThreads) {
      p.ws.counter[i].set(phase ^ 1);
    }
  }
  return phase;
}

// 3-SHFL Z_32 bijection for 100%-coalesced 128B sector fp32x8 loads/stores (kFParts == 2).
SGL_DEVICE uint4 shfl_u4(uint4 v, uint32_t src) {
  return {
      __shfl_sync(0xffffffffu, v.x, src),
      __shfl_sync(0xffffffffu, v.y, src),
      __shfl_sync(0xffffffffu, v.z, src),
      __shfl_sync(0xffffffffu, v.w, src),
  };
}

SGL_DEVICE uint4 shfl_xor_u4(uint4 v, int mask) {
  return {
      __shfl_xor_sync(0xffffffffu, v.x, mask),
      __shfl_xor_sync(0xffffffffu, v.y, mask),
      __shfl_xor_sync(0xffffffffu, v.z, mask),
      __shfl_xor_sync(0xffffffffu, v.w, mask),
  };
}

template <int kFParts, typename F32Vec>
SGL_DEVICE void load_f32x8_coal(const fp32_t* base, int vec_idx, F32Vec out[kFParts], uint64_t pol) {
  if constexpr (kFParts == 2) {
    const uint32_t lane = threadIdx.x & 31u;
    const int64_t f4_base = static_cast<int64_t>(vec_idx & ~31) * 2;
    uint4 f_lo, f_hi;
    device::ptx::ld_na_l2_16B(f_lo, base, f4_base + lane, pol);
    device::ptx::ld_na_l2_16B(f_hi, base, f4_base + 32 + lane, pol);
    const uint32_t src = ((lane & 15u) << 1) | (lane >> 4);
    const bool lo = (lane < 16u);
    const uint4 e = shfl_u4(f_lo, src);
    const uint4 o = shfl_u4(f_hi, src);
    const uint4 sw = shfl_xor_u4(lo ? o : e, 16);
    const uint4 p0 = lo ? e : sw;
    const uint4 p1 = lo ? sw : o;
    out[0] = *reinterpret_cast<const F32Vec*>(&p0);
    out[1] = *reinterpret_cast<const F32Vec*>(&p1);
  } else {
#pragma unroll
    for (int j = 0; j < kFParts; ++j) out[j].load(base, vec_idx * kFParts + j);
  }
}

template <int kFParts, typename F32Vec>
SGL_DEVICE void store_f32x8_coal(fp32_t* base, int vec_idx, const F32Vec in[kFParts], uint64_t pol) {
  if constexpr (kFParts == 2) {
    const uint32_t lane = threadIdx.x & 31u;
    const int64_t f4_base = static_cast<int64_t>(vec_idx & ~31) * 2;
    const bool lo = (lane < 16u);
    const uint4 p0 = *reinterpret_cast<const uint4*>(&in[0]);
    const uint4 p1 = *reinterpret_cast<const uint4*>(&in[1]);
    const uint4 tmp = shfl_xor_u4(lo ? p1 : p0, 16);
    const uint4 a = lo ? p0 : tmp;
    const uint4 b = lo ? tmp : p1;
    const uint32_t src = ((lane & 1u) << 4) | (lane >> 1);
    const uint4 f_lo = shfl_u4(a, src);
    const uint4 f_hi = shfl_u4(b, src);
    device::ptx::st_na_l2_16B(f_lo, base, f4_base + lane, pol);
    device::ptx::st_na_l2_16B(f_hi, base, f4_base + 32 + lane, pol);
  } else {
#pragma unroll
    for (int j = 0; j < kFParts; ++j) in[j].store(base, vec_idx * kFParts + j);
  }
}

template <
    int64_t kHidden,
    uint32_t kWorld,
    int kNumThreads,
    int kClusterSize,
    bool kUsePDL,
    bool kPostNormIsInputScale,
    bool kPostWeight,
    bool kGate,
    bool kHasRouter>
__global__ void __launch_bounds__(kNumThreads, 2)
    muse_spark_ar1_norm_residual_cluster_kernel(const __grid_constant__ Params<kWorld> params) {
  using namespace device;
  using namespace device::norm_residual;
  using namespace device::norm_residual_cluster;

  constexpr int kTotalThreads = kNumThreads * kClusterSize;
  constexpr int kPacks = static_cast<int>(kHidden) / (kTotalThreads * kVec);
  constexpr int kNumWarps = kNumThreads / kWarpThreads;
  constexpr float kInvHidden = 1.0f / static_cast<float>(kHidden);
  constexpr int64_t kRowVecs = kHidden / kVec;
  static_assert(kClusterSize == 4 || kClusterSize == 8);
  static_assert(kHidden % (kTotalThreads * kVec) == 0);

  using BF16Vec = AlignedVector<bf16x2_t, kPairs>;
  using F32Vec = AlignedVector<fp32x2_t, kFPairs>;
  using Lamport = distributed::LamportTrait<bf16_t, kVec, /*kAtom=*/4>;

  const auto& norm = params.norm;
  const int cluster_rank = cooperative_groups::this_cluster().block_rank();
  const int row = static_cast<int>(blockIdx.x) / kClusterSize;
  const int64_t base = static_cast<int64_t>(row) * kHidden;
  const auto local_row = params.local_partial + base;
  const auto stream = static_cast<const fp32_t*>(norm.stream) + base;
  const auto out = static_cast<bf16_t*>(norm.output) + base;
  const auto new_stream = static_cast<fp32_t*>(norm.new_stream) + base;
  const auto router = static_cast<fp32_t*>(norm.router_out) + (kHasRouter ? base : 0);
  const auto post_weight = static_cast<const bf16_t*>(norm.post_weight);
  const auto pre_weight = static_cast<const bf16_t*>(norm.pre_weight);
  const auto alpha_ptr = static_cast<const fp32_t*>(norm.alpha);
  const auto beta_ptr = static_cast<const fp32_t*>(norm.beta);
  const bool channel_wise = kGate && norm.gate_channel_wise;
  const bool has_pre_weight = norm.has_pre_weight;

  __shared__ ReductionStorage4<kClusterSize, kNumWarps> reduction;
  if (threadIdx.x == 0) {
    ptx::mbar_init(&reduction.barrier, 1);
    ptx::mbar_arrive_expect_tx(&reduction.barrier, (kClusterSize - 1) * sizeof(float4));
    ptx::publish_cluster_barriers();
  }
  ptx::cluster_arrive_relaxed();

  PDLWaitPrimary<kUsePDL>();
  const uint32_t phase = begin_phase<kNumThreads>(params);
  const uint32_t slot_b = static_cast<uint32_t>(params.ws.slot_bytes);
  const uint32_t epoch_stride = phase * slot_b * kWorld;
  const uint32_t r = params.rank;
  void* mc_dst = params.ws.mc_workspace + epoch_stride + r * slot_b;
  uint8_t* const local_epoch_base = params.ws.workspaces[r] + epoch_stride;

#pragma unroll
  for (int pack = 0; pack < kPacks; ++pack) {
    const int index = cluster_rank * kNumThreads + threadIdx.x + pack * kTotalThreads;
    BF16Vec lv;
    lv.load(local_row, index);
    Lamport::clear_pos_zero(lv.data());
    ptx::st_multimem_16B(lv, mc_dst, static_cast<int64_t>(row) * kRowVecs + index);
  }

  BF16Vec values_bf16[kPacks];
  fp32x2_t residual_terms[kPacks][kPairs];
  float branch_sum = 0.0f, residual_sum = 0.0f, cross_sum = 0.0f, scaled_branch_sum = 0.0f;
  fp32x2_t gate_a = {1.0f, 1.0f};
  fp32x2_t gate_b = {1.0f, 1.0f};
  if constexpr (kGate) {
    if (!channel_wise) {
      gate_a.x = gate_a.y = *alpha_ptr;
      gate_b.x = gate_b.y = *beta_ptr;
    }
  }

#pragma unroll
  for (int pack = 0; pack < kPacks; ++pack) {
    const int index = cluster_rank * kNumThreads + threadIdx.x + pack * kTotalThreads;
    const int64_t vid = static_cast<int64_t>(row) * kRowVecs + index;
    BF16Vec branch_values;
    {
      BF16Vec peer_vecs[kWorld];
      do {
        bool has_zero = false;
#pragma unroll
        for (uint32_t i = 0; i < kWorld; ++i) {
          ptx::ld_relaxed_16B(peer_vecs[i], local_epoch_base + i * slot_b, vid);
        }
#pragma unroll
        for (uint32_t i = 0; i < kWorld; ++i) {
          has_zero |= Lamport::has_pos_zero(peer_vecs[i].data());
        }
        if (!has_zero) break;
      } while (true);
      branch_values = reduce_vec(peer_vecs);
      BF16Vec pz{};
      Lamport::fill_pos_zero(pz.data());
#pragma unroll
      for (uint32_t i = 0; i < kWorld; ++i) {
        ptx::st_global_16B(pz, local_epoch_base + i * slot_b, vid);
      }
    }

    F32Vec stream_values[kFParts];
    load_f32x8_coal<kFParts>(stream, index, stream_values, ptx::l2_policy_evict_first());
    BF16Vec post_w_v;
    if constexpr (kPostWeight) post_w_v.load(post_weight, index);
    F32Vec alpha_values[kFParts], beta_vector[kFParts];
    if constexpr (kGate) {
      if (channel_wise) {
        const uint64_t pel = ptx::l2_policy_evict_last();
        load_f32x8_coal<kFParts>(alpha_ptr, index, alpha_values, pel);
        load_f32x8_coal<kFParts>(beta_ptr, index, beta_vector, pel);
      }
    }

#pragma unroll
    for (int pair = 0; pair < kPairs; ++pair) {
      const int part = pair / kFPairs;
      const int lane = pair % kFPairs;
      auto value = cast<fp32x2_t>(branch_values[pair]);
      fp32x2_t pw = {1.0f, 1.0f};
      if constexpr (kPostWeight) {
        pw = cast<fp32x2_t>(post_w_v[pair]);
        if constexpr (kPostNormIsInputScale) {
          value.x *= pw.x;
          value.y *= pw.y;
          value = round_bf16(value);
        }
      }
      values_bf16[pack][pair] = cast<bf16x2_t>(value);
      auto moment_value = value;
      if constexpr (!kPostNormIsInputScale && kPostWeight) {
        moment_value.x *= pw.x;
        moment_value.y *= pw.y;
      }
      const auto stream_value = stream_values[part][lane];
      auto alpha_value = gate_a;
      auto beta_value = gate_b;
      if constexpr (kGate) {
        if (channel_wise) {
          alpha_value = alpha_values[part][lane];
          beta_value = beta_vector[part][lane];
        }
      }
      const fp32x2_t residual = {alpha_value.x * stream_value.x, alpha_value.y * stream_value.y};
      const fp32x2_t scaled_branch = {
          beta_value.x * moment_value.x, beta_value.y * moment_value.y};
      residual_terms[pack][pair] = residual;
      branch_sum = fmaf(value.x, value.x, branch_sum);
      branch_sum = fmaf(value.y, value.y, branch_sum);
      residual_sum = fmaf(residual.x, residual.x, residual_sum);
      residual_sum = fmaf(residual.y, residual.y, residual_sum);
      cross_sum = fmaf(residual.x, scaled_branch.x, cross_sum);
      cross_sum = fmaf(residual.y, scaled_branch.y, cross_sum);
      scaled_branch_sum = fmaf(scaled_branch.x, scaled_branch.x, scaled_branch_sum);
      scaled_branch_sum = fmaf(scaled_branch.y, scaled_branch.y, scaled_branch_sum);
    }
  }

  local_reduce(branch_sum, residual_sum, cross_sum, scaled_branch_sum, reduction);
  ptx::cluster_wait();
  dsmem_reduce(branch_sum, residual_sum, cross_sum, scaled_branch_sum, reduction, cluster_rank);
  const float post_rstd = math::rsqrt(branch_sum * kInvHidden + norm.post_eps);
  const float pre_sum =
      fmaf(post_rstd, fmaf(post_rstd, scaled_branch_sum, 2.0f * cross_sum), residual_sum);
  const float pre_rstd = math::rsqrt(fmaxf(pre_sum, 0.0f) * kInvHidden + norm.pre_eps);

#pragma unroll
  for (int pack = 0; pack < kPacks; ++pack) {
    const int index = cluster_rank * kNumThreads + threadIdx.x + pack * kTotalThreads;
    const uint64_t pel = ptx::l2_policy_evict_last();
    BF16Vec post_w_v, pre_w_v;
    if constexpr (!kPostNormIsInputScale && kPostWeight) post_w_v.load(post_weight, index);
    if (has_pre_weight) pre_w_v.load(pre_weight, index);
    F32Vec beta_v[kFParts];
    if constexpr (kGate) {
      if (channel_wise) load_f32x8_coal<kFParts>(beta_ptr, index, beta_v, pel);
    }
    BF16Vec output_values;
    F32Vec new_stream_values[kFParts];
    F32Vec router_values[kFParts];
#pragma unroll
    for (int pair = 0; pair < kPairs; ++pair) {
      const int part = pair / kFPairs;
      const int lane = pair % kFPairs;
      auto normed = cast<fp32x2_t>(values_bf16[pack][pair]);
      normed.x *= post_rstd;
      normed.y *= post_rstd;
      if constexpr (!kPostNormIsInputScale && kPostWeight) {
        const auto pw = cast<fp32x2_t>(post_w_v[pair]);
        normed.x *= pw.x;
        normed.y *= pw.y;
      }
      normed = round_bf16(normed);
      const fp32x2_t beta_value = (kGate && channel_wise) ? beta_v[part][lane] : gate_b;
      const auto residual = residual_terms[pack][pair];
      const fp32x2_t updated = {
          fmaf(beta_value.x, normed.x, residual.x),
          fmaf(beta_value.y, normed.y, residual.y),
      };
      new_stream_values[part][lane] = updated;
      fp32x2_t normalized = {updated.x * pre_rstd, updated.y * pre_rstd};
      if (has_pre_weight) {
        const auto weight = cast<fp32x2_t>(pre_w_v[pair]);
        normalized.x *= weight.x;
        normalized.y *= weight.y;
      }
      output_values[pair] = cast<bf16x2_t>(normalized);
      if constexpr (kHasRouter) router_values[part][lane] = normalized;
    }
    output_values.store(out, index);
    store_f32x8_coal<kFParts>(new_stream, index, new_stream_values, pel);
    if constexpr (kHasRouter) store_f32x8_coal<kFParts>(router, index, router_values, pel);
  }

  PDLTriggerSecondary<kUsePDL>();
  __syncthreads();
  if (threadIdx.x == 0) params.ws.counter[blockIdx.x].set(phase ^ 1);
}

// 2-shot column-sliced push + exact 2-pass norm_residual (<=80 regs, 0 spills, Z_32 coalesced).
template <
    int64_t kHidden,
    uint32_t kWorld,
    int kNumThreads,
    bool kUsePDL,
    bool kPostNormIsInputScale,
    bool kPostWeight,
    bool kGate,
    bool kHasRouter>
__global__ void __launch_bounds__(kNumThreads, 3)
    muse_spark_ar2_norm_residual_row_kernel(const __grid_constant__ Params<kWorld> params) {
  using namespace device;
  using namespace device::norm_residual;

  constexpr int kPacks = static_cast<int>(kHidden) / (kNumThreads * kVec);
  constexpr int kNumWarps = kNumThreads / kWarpThreads;
  constexpr uint32_t kTotalVecs = static_cast<uint32_t>(kHidden) / kVec;
  constexpr uint32_t kLocalVecs = kTotalVecs / kWorld;
  constexpr uint32_t kRanksPerPack = kNumThreads / kLocalVecs;
  constexpr float kInvHidden = 1.0f / static_cast<float>(kHidden);
  static_assert(kHidden % (kNumThreads * kVec) == 0);
  static_assert(kTotalVecs % kWorld == 0);
  static_assert(kNumThreads % kLocalVecs == 0);
  static_assert(kPacks * kRanksPerPack == kWorld);

  using BF16Vec = AlignedVector<bf16x2_t, kPairs>;
  using F32Vec = AlignedVector<fp32x2_t, kFPairs>;
  using Lamport = distributed::LamportTrait<bf16_t, kVec, /*kAtom=*/4>;

  const auto& norm = params.norm;
  const auto post_weight = static_cast<const bf16_t*>(norm.post_weight);
  const auto pre_weight = static_cast<const bf16_t*>(norm.pre_weight);
  const auto alpha_ptr = static_cast<const fp32_t*>(norm.alpha);
  const auto beta_ptr = static_cast<const fp32_t*>(norm.beta);
  const bool channel_wise = kGate && norm.gate_channel_wise;
  const bool has_pre_weight = norm.has_pre_weight;

  __shared__ float smem[2 * kNumWarps];
  // Stage updated fp32 stream in bank-conflict-free SMEM (32 KB <= 48 KB static) to slash -32 regs.
  __shared__ F32Vec s_new[kPacks][kFParts][kNumThreads];

  PDLWaitPrimary<kUsePDL>();
  const uint32_t phase = begin_phase<kNumThreads>(params);
  const uint32_t slot_b = static_cast<uint32_t>(params.ws.slot_bytes);
  const uint32_t epoch_stride = phase * slot_b * kWorld;
  const uint32_t r = params.rank;
  const uint32_t tid = threadIdx.x;
  const uint32_t sub_rank = tid / kLocalVecs;
  const uint32_t col = tid % kLocalVecs;
  const bool am_owner = (sub_rank == (r % kRanksPerPack));
  const uint32_t phase2_base = params.num_rows * kLocalVecs;

  uint8_t* const local_epoch_base = params.ws.workspaces[r] + epoch_stride;
  void* const mc_dst_r = params.ws.mc_workspace + epoch_stride + r * slot_b;

  for (uint32_t row = blockIdx.x; row < params.num_rows; row += gridDim.x) {
    const int64_t base = static_cast<int64_t>(row) * kHidden;
    const uint32_t row_off = row * kLocalVecs + col;
    const uint32_t p2_off = phase2_base + row_off;

    // Phase 1: Reduce-scatter column slices to each slice's owner rank.
    BF16Vec own_vec{};
    {
      const auto local_row = params.local_partial + base;
#pragma unroll
      for (int p = 0; p < kPacks; ++p) {
        const uint32_t dst = static_cast<uint32_t>(p) * kRanksPerPack + sub_rank;
        BF16Vec lv{};
        lv.load(local_row, tid + p * kNumThreads);
        if (dst == r) {
          own_vec = lv;
        } else {
          Lamport::clear_pos_zero(lv.data());
          ptx::st_relaxed_16B(lv, params.ws.workspaces[dst] + epoch_stride + r * slot_b, row_off);
        }
      }
    }

    // Phase 2: Owner rank polls remote partials, reduces with own_vec, multicasts sum.
    if (am_owner) {
      BF16Vec peer_vecs[kWorld];
      do {
        bool has_zero = false;
#pragma unroll
        for (uint32_t i = 0; i < kWorld; ++i) {
          if (i != r) ptx::ld_relaxed_16B(peer_vecs[i], local_epoch_base + i * slot_b, row_off);
        }
#pragma unroll
        for (uint32_t i = 0; i < kWorld; ++i) {
          has_zero |= ((i != r) & Lamport::has_pos_zero(peer_vecs[i].data()));
        }
        if (!has_zero) break;
      } while (true);
#pragma unroll
      for (uint32_t i = 0; i < kWorld; ++i) {
        if (i == r) peer_vecs[i] = own_vec;
      }
      BF16Vec sum_vec = reduce_vec(peer_vecs);
      Lamport::clear_pos_zero(sum_vec.data());
      ptx::st_multimem_16B(sum_vec, mc_dst_r, p2_off);
      BF16Vec pz{};
      Lamport::fill_pos_zero(pz.data());
#pragma unroll
      for (uint32_t i = 0; i < kWorld; ++i) {
        if (i != r) ptx::st_global_16B(pz, local_epoch_base + i * slot_b, row_off);
      }
    }

    // Phase 3 / Pass 1: Poll reduced slices, stage packed bf16 in s_new[p][0][tid] (0 regs).
    float sum_sq = 0.0f;
#pragma unroll 1
    for (int p = 0; p < kPacks; ++p) {
      const int idx = static_cast<int>(tid) + p * kNumThreads;
      const uint32_t src = static_cast<uint32_t>(p) * kRanksPerPack + sub_rank;
      void* src_ptr = local_epoch_base + src * slot_b;
      BF16Vec bv{};
      do {
        ptx::ld_relaxed_16B(bv, src_ptr, p2_off);
      } while (Lamport::has_pos_zero(bv.data()));
      BF16Vec pz{};
      Lamport::fill_pos_zero(pz.data());
      ptx::st_global_16B(pz, src_ptr, p2_off);

      BF16Vec wv;
      if constexpr (kPostNormIsInputScale && kPostWeight) wv.load(post_weight, idx);
#pragma unroll
      for (int q = 0; q < kPairs; ++q) {
        auto v = cast<fp32x2_t>(bv[q]);
        if constexpr (kPostNormIsInputScale && kPostWeight) {
          const auto pw = cast<fp32x2_t>(wv[q]);
          v.x *= pw.x;
          v.y *= pw.y;
          v = round_bf16(v);
          bv[q] = cast<bf16x2_t>(v);
        }
        sum_sq = fmaf(v.x, v.x, sum_sq);
        sum_sq = fmaf(v.y, v.y, sum_sq);
      }
      *reinterpret_cast<BF16Vec*>(&s_new[p][0][tid]) = bv;
    }

    sum_sq = cta::reduce_sum<kNumThreads>(sum_sq, smem);
    const float post_rstd = math::rsqrt(sum_sq * kInvHidden + norm.post_eps);

    // Pass 2: Deferred coalesced stream load (1 pack at a time, unroll 1) + SMEM stage + write.
    float pre_sum_sq = 0.0f;
    {
      const auto stream = static_cast<const fp32_t*>(norm.stream) + base;
      const auto new_stream = static_cast<fp32_t*>(norm.new_stream) + base;
      fp32x2_t gate_a = {1.0f, 1.0f};
      fp32x2_t gate_b = {1.0f, 1.0f};
      if constexpr (kGate) {
        if (!channel_wise) {
          gate_a.x = gate_a.y = *alpha_ptr;
          gate_b.x = gate_b.y = *beta_ptr;
        }
      }
#pragma unroll 1
      for (int p = 0; p < kPacks; ++p) {
        const int idx = static_cast<int>(tid) + p * kNumThreads;
        const BF16Vec bv = *reinterpret_cast<const BF16Vec*>(&s_new[p][0][tid]);
        F32Vec stream_v[kFParts];
        load_f32x8_coal<kFParts>(stream, idx, stream_v, ptx::l2_policy_evict_first());
        if constexpr (kGate) {
          if (channel_wise) {
            F32Vec alpha_v[kFParts];
            load_f32x8_coal<kFParts>(alpha_ptr, idx, alpha_v, ptx::l2_policy_evict_last());
#pragma unroll
            for (int q = 0; q < kPairs; ++q) {
              const int h = q / kFPairs, l = q % kFPairs;
              stream_v[h][l].x *= alpha_v[h][l].x;
              stream_v[h][l].y *= alpha_v[h][l].y;
            }
          } else {
#pragma unroll
            for (int q = 0; q < kPairs; ++q) {
              const int h = q / kFPairs, l = q % kFPairs;
              stream_v[h][l].x *= gate_a.x;
              stream_v[h][l].y *= gate_a.y;
            }
          }
        }
        BF16Vec wv;
        if constexpr (!kPostNormIsInputScale && kPostWeight) wv.load(post_weight, idx);
        F32Vec beta_v[kFParts];
        if constexpr (kGate) {
          if (channel_wise) {
            load_f32x8_coal<kFParts>(beta_ptr, idx, beta_v, ptx::l2_policy_evict_last());
          }
        }
#pragma unroll
        for (int q = 0; q < kPairs; ++q) {
          const int h = q / kFPairs;
          const int l = q % kFPairs;
          fp32x2_t normed_b = cast<fp32x2_t>(bv[q]);
          normed_b.x *= post_rstd;
          normed_b.y *= post_rstd;
          if constexpr (!kPostNormIsInputScale && kPostWeight) {
            const auto pw = cast<fp32x2_t>(wv[q]);
            normed_b.x *= pw.x;
            normed_b.y *= pw.y;
          }
          normed_b = round_bf16(normed_b);
          fp32x2_t new_s = stream_v[h][l];
          if constexpr (kGate) {
            const fp32x2_t gb = channel_wise ? beta_v[h][l] : gate_b;
            new_s.x = fmaf(gb.x, normed_b.x, new_s.x);
            new_s.y = fmaf(gb.y, normed_b.y, new_s.y);
          } else {
            new_s.x += normed_b.x;
            new_s.y += normed_b.y;
          }
          stream_v[h][l] = new_s;
          pre_sum_sq = fmaf(new_s.x, new_s.x, pre_sum_sq);
          pre_sum_sq = fmaf(new_s.y, new_s.y, pre_sum_sq);
        }
#pragma unroll
        for (int j = 0; j < kFParts; ++j) s_new[p][j][tid] = stream_v[j];
        store_f32x8_coal<kFParts>(new_stream, idx, stream_v, ptx::l2_policy_evict_last());
      }
    }

    pre_sum_sq = cta::reduce_sum<kNumThreads>(pre_sum_sq, smem + kNumWarps);
    const float pre_rstd = math::rsqrt(pre_sum_sq * kInvHidden + norm.pre_eps);

    {
      const auto out = static_cast<bf16_t*>(norm.output) + base;
      const auto router = static_cast<fp32_t*>(norm.router_out) + (kHasRouter ? base : 0);
#pragma unroll 1
      for (int p = 0; p < kPacks; ++p) {
        const int idx = static_cast<int>(tid) + p * kNumThreads;
        BF16Vec weight_v;
        if (has_pre_weight) weight_v.load(pre_weight, idx);
        F32Vec staged[kFParts];
#pragma unroll
        for (int j = 0; j < kFParts; ++j) staged[j] = s_new[p][j][tid];
        BF16Vec out_v;
        F32Vec router_v[kFParts];
#pragma unroll
        for (int q = 0; q < kPairs; ++q) {
          fp32x2_t v = staged[q / kFPairs][q % kFPairs];
          v.x *= pre_rstd;
          v.y *= pre_rstd;
          if (has_pre_weight) {
            const auto wf = cast<fp32x2_t>(weight_v[q]);
            v.x *= wf.x;
            v.y *= wf.y;
          }
          out_v[q] = cast<bf16x2_t>(v);
          if constexpr (kHasRouter) router_v[q / kFPairs][q % kFPairs] = v;
        }
        out_v.store(out, idx);
        if constexpr (kHasRouter) store_f32x8_coal<kFParts>(router, idx, router_v, ptx::l2_policy_evict_last());
      }
    }
    if (row + gridDim.x < params.num_rows) __syncthreads();
  }

  PDLTriggerSecondary<kUsePDL>();
  __syncthreads();
  if (threadIdx.x == 0) params.ws.counter[blockIdx.x].set(phase ^ 1);
}

}  // namespace muse_ar_norm

template <
    int64_t kHidden,
    uint32_t kWorld,
    bool kUsePDL,
    bool kPostNormIsInputScale,
    bool kHasPostWeight,
    bool kHasGate>
struct MuseSparkAllReduceNormResidual {
  template <bool kHasRouter>
  static void run_impl(
      host::distributed::CommunicatorRef ref,
      const tvm::ffi::TensorView local_partial,
      const tvm::ffi::TensorView stream,
      const tvm::ffi::TensorView output,
      const tvm::ffi::TensorView new_stream,
      const tvm::ffi::Optional<tvm::ffi::TensorView> router_out,
      const tvm::ffi::Optional<tvm::ffi::TensorView> post_weight,
      const tvm::ffi::Optional<tvm::ffi::TensorView> pre_weight,
      const tvm::ffi::Optional<tvm::ffi::TensorView> alpha,
      const tvm::ffi::Optional<tvm::ffi::TensorView> beta,
      double post_eps,
      double pre_eps) {
    using namespace host;
    const auto& push = ref.get()->get_push_obj();

    auto M = SymbolicSize{"num_tokens"};
    auto H = SymbolicSize{"hidden_size"};
    auto G = SymbolicSize{"gate_dim"};
    auto dev = SymbolicDevice{};
    H.set_value(kHidden);
    dev.set_options<kDLCUDA>();

    TensorMatcher({M, H}).with_dtype<bf16_t>().with_device(dev).verify(local_partial);
    TensorMatcher({M, H}).with_dtype<fp32_t>().with_device(dev).verify(stream);
    TensorMatcher({M, H}).with_dtype<bf16_t>().with_device(dev).verify(output);
    TensorMatcher({M, H}).with_dtype<fp32_t>().with_device(dev).verify(new_stream);
    if constexpr (kHasRouter) {
      RuntimeCheck(router_out.has_value(), "router_out required when kHasRouter is true");
      TensorMatcher({M, H}).with_dtype<fp32_t>().with_device(dev).verify(router_out.value());
    }
    if (post_weight.has_value()) {
      TensorMatcher({H}).with_dtype<bf16_t>().with_device(dev).verify(post_weight.value());
    }
    if (pre_weight.has_value()) {
      TensorMatcher({H}).with_dtype<bf16_t>().with_device(dev).verify(pre_weight.value());
    }
    const bool gate = alpha.has_value();
    RuntimeCheck(gate == beta.has_value(), "alpha and beta must both be present or absent");
    RuntimeCheck(post_weight.has_value() == kHasPostWeight, "post_weight mismatch");
    RuntimeCheck(gate == kHasGate, "gate mismatch");
    bool gate_channel_wise = false;
    if (gate) {
      TensorMatcher({G}).with_dtype<fp32_t>().with_device(dev).verify(alpha.value());
      TensorMatcher({G}).with_dtype<fp32_t>().with_device(dev).verify(beta.value());
      const auto n = G.unwrap();
      RuntimeCheck(n == 1 || n == kHidden, "alpha/beta must have 1 or hidden_size elements");
      gate_channel_wise = (n == kHidden);
    }

    const auto num_rows = static_cast<uint32_t>(M.unwrap());
    RuntimeCheck(num_rows >= 1, "all_reduce_norm_residual requires M >= 1");
    RuntimeCheck(push.world_size == kWorld, "compiled for TP", kWorld);
    RuntimeCheck(push.mc_workspace != nullptr, "requires multicast-capable push plane");

    const int64_t one_shot_bytes = int64_t(num_rows) * kHidden * 2;
    const int64_t two_shot_bytes = 2 * int64_t(num_rows) * (kHidden / kWorld) * 2;
    const bool use_c8 =
        num_rows <= 16 &&
        int64_t(num_rows) * 8 <= int64_t(push.num_blocks) &&
        one_shot_bytes <= push.slot_bytes;
    const bool use_c4 =
        !use_c8 &&
        num_rows <= 32 &&
        int64_t(num_rows) * 4 <= int64_t(push.num_blocks) &&
        one_shot_bytes <= push.slot_bytes;
    const int64_t req_bytes = (use_c8 || use_c4) ? one_shot_bytes : two_shot_bytes;
    RuntimeCheck(req_bytes <= push.slot_bytes, "payload exceeds push slot size");

    const auto params = muse_ar_norm::Params<kWorld>{
        .ws = push.get_workspace<kWorld>(req_bytes),
        .num_counters = push.num_blocks,
        .rank = push.rank,
        .num_rows = num_rows,
        .local_partial = static_cast<const bf16_t*>(local_partial.data_ptr()),
        .norm =
            NormResidualParams{
                .branch = nullptr,
                .stream = stream.data_ptr(),
                .output = output.data_ptr(),
                .new_stream = new_stream.data_ptr(),
                .router_out = (kHasRouter && router_out.has_value()) ? router_out.value().data_ptr() : nullptr,
                .post_weight = post_weight.has_value() ? post_weight.value().data_ptr() : nullptr,
                .pre_weight = pre_weight.has_value() ? pre_weight.value().data_ptr() : nullptr,
                .alpha = gate ? alpha.value().data_ptr() : nullptr,
                .beta = gate ? beta.value().data_ptr() : nullptr,
                .post_eps = static_cast<float>(post_eps),
                .pre_eps = static_cast<float>(pre_eps),
                .num_rows = static_cast<int>(num_rows),
                .gate_channel_wise = gate_channel_wise,
                .has_pre_weight = pre_weight.has_value(),
                .pre_norm_bf16 = false,
            },
    };
    const auto device = dev.unwrap();
    if (use_c8) {
      constexpr int kC = 8, kT = 128;
      constexpr auto kernel = muse_ar_norm::muse_spark_ar1_norm_residual_cluster_kernel<
          kHidden, kWorld, kT, kC, kUsePDL, kPostNormIsInputScale, kHasPostWeight, kHasGate, kHasRouter>;
      LaunchKernel(num_rows * kC, kT, device)
          .config({.use_pdl = kUsePDL, .cluster_dim = dim3(kC, 1, 1)})(kernel, params);
    } else if (use_c4) {
      constexpr int kC = 4, kT = 256;
      constexpr auto kernel = muse_ar_norm::muse_spark_ar1_norm_residual_cluster_kernel<
          kHidden, kWorld, kT, kC, kUsePDL, kPostNormIsInputScale, kHasPostWeight, kHasGate, kHasRouter>;
      LaunchKernel(num_rows * kC, kT, device)
          .config({.use_pdl = kUsePDL, .cluster_dim = dim3(kC, 1, 1)})(kernel, params);
    } else {
      constexpr int kT = 256;
      const uint32_t grid = std::min<uint32_t>(num_rows, push.num_blocks);
      constexpr auto kernel = muse_ar_norm::muse_spark_ar2_norm_residual_row_kernel<
          kHidden, kWorld, kT, kUsePDL, kPostNormIsInputScale, kHasPostWeight, kHasGate, kHasRouter>;
      LaunchKernel(grid, kT, device).config({.use_pdl = kUsePDL})(kernel, params);
    }
  }

  static void run(
      host::distributed::CommunicatorRef ref, const tvm::ffi::TensorView lp,
      const tvm::ffi::TensorView s, const tvm::ffi::TensorView o, const tvm::ffi::TensorView ns,
      const tvm::ffi::Optional<tvm::ffi::TensorView> ro,
      const tvm::ffi::Optional<tvm::ffi::TensorView> pw, const tvm::ffi::Optional<tvm::ffi::TensorView> prw,
      const tvm::ffi::Optional<tvm::ffi::TensorView> a, const tvm::ffi::Optional<tvm::ffi::TensorView> b,
      double pe, double pre) {
    run_impl<false>(ref, lp, s, o, ns, ro, pw, prw, a, b, pe, pre);
  }

  static void run_router(
      host::distributed::CommunicatorRef ref, const tvm::ffi::TensorView lp,
      const tvm::ffi::TensorView s, const tvm::ffi::TensorView o, const tvm::ffi::TensorView ns,
      const tvm::ffi::Optional<tvm::ffi::TensorView> ro,
      const tvm::ffi::Optional<tvm::ffi::TensorView> pw, const tvm::ffi::Optional<tvm::ffi::TensorView> prw,
      const tvm::ffi::Optional<tvm::ffi::TensorView> a, const tvm::ffi::Optional<tvm::ffi::TensorView> b,
      double pe, double pre) {
    run_impl<true>(ref, lp, s, o, ns, ro, pw, prw, a, b, pe, pre);
  }
};

}  // namespace sglang
