// Fused post-expert RMSNorm + top-k weighted sum + 1-shot multicast push AR
// over CustomAllReduceV2's PushPlane for Hopper/Blackwell Marlin & Triton MoE.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <sgl_kernel/distributed/communicator.cuh>

#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cstdint>

namespace sglang {

namespace muse_marlin_finalize_ar {

using device::distributed::Counter;

constexpr uint32_t kBlock = 256;
constexpr uint32_t kVec = 8;  // 8 bf16 = 16B per thread vector

struct Params {
  uint8_t* ws_local;      // LOCAL VA of push workspace base
  uint8_t* ws_mc;         // Multicast VA of push workspace base
  Counter* counter;       // Per-block phase counters
  uint32_t num_counters;  // PushPlane::num_blocks
  uint32_t slot_bytes;    // Per-rank slot capacity in bytes
  uint32_t half_bytes;    // world_size * slot_bytes
  uint32_t rank;
  uint32_t num_rows;      // M (tokens)
  float eps;
  bool weight_first;
  const nv_bfloat16* __restrict__ expert_out;  // [M, top_k, H]
  const float* __restrict__ topk_scores;       // [M, top_k]
  const int32_t* __restrict__ local_topk_ids;  // [M, top_k] (<0 skip)
  const nv_bfloat16* __restrict__ norm_weight; // [H]
  nv_bfloat16* __restrict__ out;               // [M, H]
};

SGL_DEVICE bool vector_pending(uint4 raw) {
  return (raw.x & 0xffffu) == 0 || (raw.x >> 16) == 0 ||
         (raw.y & 0xffffu) == 0 || (raw.y >> 16) == 0 ||
         (raw.z & 0xffffu) == 0 || (raw.z >> 16) == 0 ||
         (raw.w & 0xffffu) == 0 || (raw.w >> 16) == 0;
}

SGL_DEVICE void clear_pos_zero_bf16x8(uint4& raw) {
  uint32_t* w = reinterpret_cast<uint32_t*>(&raw);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if ((w[j] & 0xffffu) == 0) w[j] |= 0x8000u;
    if ((w[j] >> 16) == 0) w[j] |= 0x80000000u;
  }
}

template <uint32_t kHidden, uint32_t kTopK, uint32_t kWorld, bool kUsePDL>
__global__ __launch_bounds__(kBlock) void marlin_finalize_push_ar_kernel(
    const __grid_constant__ Params params) {
  static_assert(kHidden == 4096, "specialized for H = 4096 (2 x 16B/thread)");
  __shared__ float s_warp_ssq[kBlock / 32];
  __shared__ float s_inv_rms;

  const uint32_t bx = blockIdx.x;
  const uint32_t tx = threadIdx.x;
  const uint32_t warp_id = tx >> 5;
  const uint32_t lane = tx & 31;

  device::PDLWaitPrimary<kUsePDL>();

  uint32_t phase = 0;
  uint32_t half_off = 0;
  if constexpr (kWorld > 1) {
    phase = params.counter[bx].get() & 1u;
    if (bx == 0) {
      for (uint32_t i = gridDim.x + tx; i < params.num_counters; i += kBlock) {
        params.counter[i].set(phase ^ 1u);
      }
    }
    half_off = phase * params.half_bytes;
  }

  // Preload effective RMSNorm weight [4096] across 256 threads (2 uint4s/thread).
  float w0[8], w1[8];
  {
    const uint4 wv0 =
        __ldg(reinterpret_cast<const uint4*>(params.norm_weight + tx * kVec));
    const uint4 wv1 = __ldg(reinterpret_cast<const uint4*>(
        params.norm_weight + (tx + kBlock) * kVec));
    const nv_bfloat16* wp0 = reinterpret_cast<const nv_bfloat16*>(&wv0);
    const nv_bfloat16* wp1 = reinterpret_cast<const nv_bfloat16*>(&wv1);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      w0[c] = __bfloat162float(wp0[c]);
      w1[c] = __bfloat162float(wp1[c]);
    }
  }

  // Pass 1: compute post-expert RMSNorm + weighted sum and multicast-push.
  for (uint32_t tok = bx; tok < params.num_rows; tok += gridDim.x) {
    float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

#pragma unroll
    for (uint32_t slot = 0; slot < kTopK; ++slot) {
      const int32_t lid = params.local_topk_ids[tok * kTopK + slot];
      if (lid < 0) continue;

      const nv_bfloat16* row_ptr =
          params.expert_out +
          (static_cast<size_t>(tok) * kTopK + slot) * kHidden;
      const uint4 xv0 =
          __ldg(reinterpret_cast<const uint4*>(row_ptr + tx * kVec));
      const uint4 xv1 =
          __ldg(reinterpret_cast<const uint4*>(row_ptr + (tx + kBlock) * kVec));
      const nv_bfloat16* xp0 = reinterpret_cast<const nv_bfloat16*>(&xv0);
      const nv_bfloat16* xp1 = reinterpret_cast<const nv_bfloat16*>(&xv1);

      float x0[8], x1[8];
      float local_ssq = 0.f;
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        float v0 = __bfloat162float(xp0[c]);
        float v1 = __bfloat162float(xp1[c]);
        if (params.weight_first) {
          v0 *= w0[c];
          v1 *= w1[c];
        }
        x0[c] = v0;
        x1[c] = v1;
        local_ssq += v0 * v0 + v1 * v1;
      }

#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        local_ssq += __shfl_xor_sync(0xffffffffu, local_ssq, offset);
      }
      if (lane == 0) s_warp_ssq[warp_id] = local_ssq;
      __syncthreads();

      if (warp_id == 0) {
        float sum = (lane < (kBlock / 32)) ? s_warp_ssq[lane] : 0.f;
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
          sum += __shfl_xor_sync(0xffffffffu, sum, offset);
        }
        if (lane == 0) {
          s_inv_rms = rsqrtf(sum * (1.0f / static_cast<float>(kHidden)) + params.eps);
        }
      }
      __syncthreads();

      const float scale = s_inv_rms * params.topk_scores[tok * kTopK + slot];
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        float y0 = x0[c] * scale;
        float y1 = x1[c] * scale;
        if (!params.weight_first) {
          y0 *= w0[c];
          y1 *= w1[c];
        }
        acc0[c] += y0;
        acc1[c] += y1;
      }
      __syncthreads();
    }

    uint4 raw0, raw1;
    nv_bfloat16* p0 = reinterpret_cast<nv_bfloat16*>(&raw0);
    nv_bfloat16* p1 = reinterpret_cast<nv_bfloat16*>(&raw1);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      p0[c] = __float2bfloat16(acc0[c]);
      p1[c] = __float2bfloat16(acc1[c]);
    }

    if constexpr (kWorld == 1) {
      *reinterpret_cast<uint4*>(params.out + tok * kHidden + tx * kVec) = raw0;
      *reinterpret_cast<uint4*>(
          params.out + tok * kHidden + (tx + kBlock) * kVec) = raw1;
    } else {
      clear_pos_zero_bf16x8(raw0);
      clear_pos_zero_bf16x8(raw1);
      const uint32_t rank_base = half_off + params.rank * params.slot_bytes;
      const uint32_t off0 =
          rank_base + (tok * kHidden + tx * kVec) * sizeof(nv_bfloat16);
      const uint32_t off1 = rank_base +
                            (tok * kHidden + (tx + kBlock) * kVec) *
                                sizeof(nv_bfloat16);
      device::ptx::st_multimem_16B(raw0, params.ws_mc + off0, 0);
      device::ptx::st_multimem_16B(raw1, params.ws_mc + off1, 0);
    }
  }

  device::PDLTriggerSecondary<kUsePDL>();

  if constexpr (kWorld > 1) {
    device::AlignedVector<uint32_t, 4> zero;
    zero.fill(0);
    for (uint32_t tok = bx; tok < params.num_rows; tok += gridDim.x) {
#pragma unroll
      for (uint32_t pack = 0; pack < 2; ++pack) {
        const uint32_t col = (tx + pack * kBlock) * kVec;
        const uint32_t elem_bytes = (tok * kHidden + col) * sizeof(nv_bfloat16);
        uint4 raws[kWorld];
        bool pending;
        do {
          pending = false;
#pragma unroll
          for (uint32_t p = 0; p < kWorld; ++p) {
            const uint8_t* src =
                params.ws_local + half_off + p * params.slot_bytes + elem_bytes;
            device::ptx::ld_relaxed_16B(raws[p], src, 0);
            pending |= vector_pending(raws[p]);
          }
        } while (pending);

        float sum[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (uint32_t p = 0; p < kWorld; ++p) {
          const nv_bfloat16* bp = reinterpret_cast<const nv_bfloat16*>(&raws[p]);
#pragma unroll
          for (int c = 0; c < 8; ++c) {
            sum[c] += __bfloat162float(bp[c]);
          }
          uint8_t* src =
              params.ws_local + half_off + p * params.slot_bytes + elem_bytes;
          zero.store(src);
        }

        uint4 out_v;
        nv_bfloat16* op = reinterpret_cast<nv_bfloat16*>(&out_v);
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          op[c] = __float2bfloat16(sum[c]);
        }
        *reinterpret_cast<uint4*>(params.out + tok * kHidden + col) = out_v;
      }
    }
    __syncthreads();
    if (tx == 0) params.counter[bx].set(phase ^ 1u);
  }
}

}  // namespace muse_marlin_finalize_ar

using host::distributed::CommunicatorRef;

template <uint32_t kHidden, uint32_t kTopK, uint32_t kWorld, bool kUsePDL>
struct MuseSparkMarlinFinalizePushAR {
  using TensorView = tvm::ffi::TensorView;

  static void run(
      CommunicatorRef ref,
      TensorView expert_out,
      TensorView topk_scores,
      TensorView local_topk_ids,
      TensorView norm_weight,
      TensorView out,
      double eps,
      bool weight_first) {
    using namespace host;
    auto M = SymbolicSize{"num_tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, kTopK, kHidden})
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(expert_out);
    TensorMatcher({M, kTopK})
        .with_dtype<float>()
        .with_device(device)
        .verify(topk_scores);
    TensorMatcher({M, kTopK})
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(local_topk_ids);
    TensorMatcher({kHidden})
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(norm_weight);
    TensorMatcher({M, kHidden})
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(out);

    const uint32_t num_rows = static_cast<uint32_t>(M.unwrap());
    if (num_rows == 0) return;

    muse_marlin_finalize_ar::Params params{};
    params.num_rows = num_rows;
    params.eps = static_cast<float>(eps);
    params.weight_first = weight_first;
    params.expert_out = static_cast<const nv_bfloat16*>(expert_out.data_ptr());
    params.topk_scores = static_cast<const float*>(topk_scores.data_ptr());
    params.local_topk_ids =
        static_cast<const int32_t*>(local_topk_ids.data_ptr());
    params.norm_weight = static_cast<const nv_bfloat16*>(norm_weight.data_ptr());
    params.out = static_cast<nv_bfloat16*>(out.data_ptr());

    uint32_t num_blocks = num_rows;
    if constexpr (kWorld > 1) {
      const auto& push = ref.get()->get_push_obj();
      CHECK_HOST(push.world_size == kWorld);
      CHECK_HOST(int64_t(num_rows) * kHidden * 2 <= push.slot_bytes);
      CHECK_HOST(push.mc_workspace != nullptr);
      params.ws_local = push.workspaces[push.rank];
      params.ws_mc = push.mc_workspace;
      params.counter = push.counter;
      params.num_counters = push.num_blocks;
      params.slot_bytes = static_cast<uint32_t>(push.slot_bytes);
      params.half_bytes =
          static_cast<uint32_t>(push.slot_bytes * push.world_size);
      params.rank = push.rank;
      num_blocks = std::min(num_rows, push.num_blocks);
    }

    const auto kernel = muse_marlin_finalize_ar::
        marlin_finalize_push_ar_kernel<kHidden, kTopK, kWorld, kUsePDL>;
    LaunchKernel(num_blocks, muse_marlin_finalize_ar::kBlock, device.unwrap())
        .enable_pdl(kUsePDL)(kernel, params);
  }
};

}  // namespace sglang
