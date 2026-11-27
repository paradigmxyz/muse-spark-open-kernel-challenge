#pragma once
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/distributed/communicator.cuh>
#include <algorithm>
#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>
#include <cuda_bf16.h>
#include <cstdint>
namespace sglang {
namespace muse_moe_finalize_sm90 {
__device__ __forceinline__ void unpack_u4_f32(uint4 uv, float* dst8) {
  const uint32_t w[4] = {uv.x, uv.y, uv.z, uv.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    dst8[2 * i] = __uint_as_float(w[i] << 16);
    dst8[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
  }
}
template <int H_DIM>
__device__ __forceinline__ float block_reduce_rstd_256(
    int tid, float sum_sq, float eps, float* s_warp_sq) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
  }
  if ((tid & 31) == 0) {
    s_warp_sq[tid >> 5] = sum_sq;
  }
  __syncthreads();
  float total = 0.0f;
  if (tid < 32) {
    total = (tid < 8) ? s_warp_sq[tid] : 0.0f;
    total += __shfl_xor_sync(0xffffffffu, total, 4);
    total += __shfl_xor_sync(0xffffffffu, total, 2);
    total += __shfl_xor_sync(0xffffffffu, total, 1);
    if (tid == 0) {
      s_warp_sq[0] = rsqrtf(total * (1.0f / static_cast<float>(H_DIM)) + eps);
    }
  }
  __syncthreads();
  return s_warp_sq[0];
}
struct MoeFinalizePostNormParams {
  const __nv_bfloat16* __restrict__ expert_out;
  const float* __restrict__ topk_scores;
  const int32_t* __restrict__ local_topk_ids;
  const __nv_bfloat16* __restrict__ post_norm_w;
  __nv_bfloat16* __restrict__ output;
  int num_tokens;
  int top_k;
  float eps;
};
template <int H_DIM, bool WEIGHT_FIRST, bool kUsePDL = true>
__global__ void __launch_bounds__(256, 2)
    finalize_moe_post_norm_kernel(const __grid_constant__ MoeFinalizePostNormParams p) {
  static_assert(H_DIM % (256 * 8) == 0, "H_DIM must be divisible by 2048");
  constexpr int kVecs = H_DIM / (256 * 8);
  const int tid = static_cast<int>(threadIdx.x);
  __shared__ float s_warp_sq[2][8];
  uint4 wf_raw[kVecs];
#pragma unroll
  for (int v = 0; v < kVecs; ++v) {
    wf_raw[v] = __ldg(reinterpret_cast<const uint4*>(p.post_norm_w + (v * 256 + tid) * 8));
  }
  device::PDLWaitPrimary<kUsePDL>();
  int red_buf = 0;
  for (int tok = static_cast<int>(blockIdx.x); tok < p.num_tokens;
       tok += static_cast<int>(gridDim.x)) {
    float acc[kVecs * 8];
#pragma unroll
    for (int i = 0; i < kVecs * 8; ++i) acc[i] = 0.0f;
    const int64_t slot_base = static_cast<int64_t>(tok) * p.top_k;
    for (int k = 0; k < p.top_k; ++k) {
      if (p.local_topk_ids[slot_base + k] < 0) continue;
      const float route = p.topk_scores[slot_base + k];
      const __nv_bfloat16* slot_ptr = p.expert_out + (slot_base + k) * H_DIM;
      float vals[kVecs * 8];
      float sum_sq = 0.0f;
#pragma unroll
      for (int v = 0; v < kVecs; ++v) {
        unpack_u4_f32(*reinterpret_cast<const uint4*>(slot_ptr + (v * 256 + tid) * 8), vals + v * 8);
        float w8[8];
        if constexpr (WEIGHT_FIRST) unpack_u4_f32(wf_raw[v], w8);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          float s = vals[v * 8 + j];
          if constexpr (WEIGHT_FIRST) {
            s *= w8[j];
            vals[v * 8 + j] = s;
          }
          sum_sq = fmaf(s, s, sum_sq);
        }
      }
      const float rstd_route =
          block_reduce_rstd_256<H_DIM>(tid, sum_sq, p.eps, s_warp_sq[red_buf]) * route;
      red_buf ^= 1;
#pragma unroll
      for (int v = 0; v < kVecs; ++v) {
        float w8[8];
        if constexpr (!WEIGHT_FIRST) unpack_u4_f32(wf_raw[v], w8);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int i = v * 8 + j;
          if constexpr (WEIGHT_FIRST) {
            acc[i] = fmaf(vals[i], rstd_route, acc[i]);
          } else {
            acc[i] = fmaf(vals[i] * w8[j], rstd_route, acc[i]);
          }
        }
      }
    }
    __nv_bfloat16* row_out = p.output + static_cast<int64_t>(tok) * H_DIM;
#pragma unroll
    for (int v = 0; v < kVecs; ++v) {
      __nv_bfloat162 b0 = __floats2bfloat162_rn(acc[v * 8 + 0], acc[v * 8 + 1]);
      __nv_bfloat162 b1 = __floats2bfloat162_rn(acc[v * 8 + 2], acc[v * 8 + 3]);
      __nv_bfloat162 b2 = __floats2bfloat162_rn(acc[v * 8 + 4], acc[v * 8 + 5]);
      __nv_bfloat162 b3 = __floats2bfloat162_rn(acc[v * 8 + 6], acc[v * 8 + 7]);
      uint4 packed;
      packed.x = *reinterpret_cast<const uint32_t*>(&b0);
      packed.y = *reinterpret_cast<const uint32_t*>(&b1);
      packed.z = *reinterpret_cast<const uint32_t*>(&b2);
      packed.w = *reinterpret_cast<const uint32_t*>(&b3);
      *reinterpret_cast<uint4*>(row_out + (v * 256 + tid) * 8) = packed;
    }
  }
  device::PDLTriggerSecondary<kUsePDL>();
}
template <int H_DIM, bool kUsePDL = true>
void launch_moe_finalize_post_norm(
    tvm::ffi::TensorView expert_out,
    tvm::ffi::TensorView topk_scores,
    tvm::ffi::TensorView local_topk_ids,
    tvm::ffi::TensorView post_norm_w,
    tvm::ffi::TensorView output,
    double eps,
    bool weight_first) {
  using namespace host;
  const DLDevice dev = output.device();
  const cudaStream_t stream = LaunchKernel::resolve_device(dev);
  const int num_tokens = static_cast<int>(output.size(0));
  if (num_tokens == 0) return;
  const int top_k = static_cast<int>(local_topk_ids.size(1));
  MoeFinalizePostNormParams fp{
      .expert_out = static_cast<const __nv_bfloat16*>(expert_out.data_ptr()),
      .topk_scores = static_cast<const float*>(topk_scores.data_ptr()),
      .local_topk_ids = static_cast<const int32_t*>(local_topk_ids.data_ptr()),
      .post_norm_w = static_cast<const __nv_bfloat16*>(post_norm_w.data_ptr()),
      .output = static_cast<__nv_bfloat16*>(output.data_ptr()),
      .num_tokens = num_tokens,
      .top_k = top_k,
      .eps = static_cast<float>(eps),
  };
  int sm_count = 132;
  cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev.device_id);
  const int max_ctas = 2 * sm_count;
  const unsigned grid = static_cast<unsigned>(num_tokens < max_ctas ? num_tokens : max_ctas);
  const bool use_pdl = kUsePDL && (num_tokens <= 1024);
  if (use_pdl) {
    if (weight_first) {
      LaunchKernel(dim3(grid), dim3(256), stream).enable_pdl(true)(
          finalize_moe_post_norm_kernel<H_DIM, true, true>, fp);
    } else {
      LaunchKernel(dim3(grid), dim3(256), stream).enable_pdl(true)(
          finalize_moe_post_norm_kernel<H_DIM, false, true>, fp);
    }
  } else {
    if (weight_first) {
      LaunchKernel(dim3(grid), dim3(256), stream).enable_pdl(false)(
          finalize_moe_post_norm_kernel<H_DIM, true, false>, fp);
    } else {
      LaunchKernel(dim3(grid), dim3(256), stream).enable_pdl(false)(
          finalize_moe_post_norm_kernel<H_DIM, false, false>, fp);
    }
  }
}

template <uint32_t kWorld>
struct MoeFinalize2ShotArParams {
  MoeFinalizePostNormParams fin;
  device::distributed::PushWorkSpace<kWorld> ws;
  uint32_t num_counters;
  uint32_t rank;
};

template <int H_DIM, uint32_t kWorld, bool WEIGHT_FIRST, bool kUsePDL>
__global__ void __launch_bounds__(256, 3)
    finalize_moe_post_norm_2shot_ar_kernel(
        const __grid_constant__ MoeFinalize2ShotArParams<kWorld> p) {
  using namespace device;
  constexpr int kVecs = H_DIM / (256 * 8);
  constexpr uint32_t kTotalVecs = static_cast<uint32_t>(H_DIM) / 8;
  constexpr uint32_t kLocalVecs = kTotalVecs / kWorld;
  constexpr uint32_t kRanksPerVec = 256 / kLocalVecs;
  static_assert(kVecs == 2, "finalize_2shot_ar expects H_DIM == 4096");
  static_assert(kTotalVecs % kWorld == 0 && 256 % kLocalVecs == 0);
  static_assert(kVecs * kRanksPerVec == kWorld);

  using vec_t = AlignedVector<bf16x2_t, 4>;
  using Lamport = distributed::LamportTrait<bf16_t, 8, /*kAtom=*/4>;

  const uint32_t tid = threadIdx.x;
  const uint32_t r = p.rank;
  const uint32_t dst0 = tid / kLocalVecs;
  const uint32_t dst1 = kRanksPerVec + dst0;
  const uint32_t col = tid % kLocalVecs;
  const bool am_owner = (dst0 == (r % kRanksPerVec));

  __shared__ float s_warp_sq[2][8];

  // Hoist post_norm_w into L1 via SMEM (256 * 32 B = 8 KB) above PDL wait so it stays
  // zero-register across Phase 1/2/3 (eliminates all spills at <= 80 regs / 3 CTAs/SM).
  __shared__ uint4 s_wf[kVecs][256];
#pragma unroll
  for (int v = 0; v < kVecs; ++v) {
    s_wf[v][tid] = __ldg(reinterpret_cast<const uint4*>(p.fin.post_norm_w + (v * 256 + tid) * 8));
  }

  PDLWaitPrimary<kUsePDL>();

  const uint32_t phase = p.ws.counter[blockIdx.x].get() & 1;
  if (blockIdx.x == 0) {
    for (uint32_t i = gridDim.x + tid; i < p.num_counters; i += 256) {
      p.ws.counter[i].set(phase ^ 1);
    }
  }
  const uint32_t slot_b = static_cast<uint32_t>(p.ws.slot_bytes);
  const uint32_t epoch_stride = phase * slot_b * kWorld;
  const uint32_t phase2_base = static_cast<uint32_t>(p.fin.num_tokens) * kLocalVecs;
  uint8_t* const local_epoch_base = p.ws.workspaces[r] + epoch_stride;

  int red_buf = 0;
  for (int tok = static_cast<int>(blockIdx.x); tok < p.fin.num_tokens; tok += static_cast<int>(gridDim.x)) {
    float acc[kVecs * 8];
#pragma unroll
    for (int i = 0; i < kVecs * 8; ++i) acc[i] = 0.0f;

    const int64_t slot_base = static_cast<int64_t>(tok) * p.fin.top_k;
    for (int k = 0; k < p.fin.top_k; ++k) {
      if (p.fin.local_topk_ids[slot_base + k] < 0) continue;
      const float route = p.fin.topk_scores[slot_base + k];
      const __nv_bfloat16* slot_ptr = p.fin.expert_out + (slot_base + k) * H_DIM;
      float vals[kVecs * 8];
      float sum_sq = 0.0f;
#pragma unroll
      for (int v = 0; v < kVecs; ++v) {
        unpack_u4_f32(*reinterpret_cast<const uint4*>(slot_ptr + (v * 256 + tid) * 8), vals + v * 8);
        float w8[8];
        if constexpr (WEIGHT_FIRST) unpack_u4_f32(s_wf[v][tid], w8);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          float s = vals[v * 8 + j];
          if constexpr (WEIGHT_FIRST) {
            s *= w8[j];
            vals[v * 8 + j] = s;
          }
          sum_sq = fmaf(s, s, sum_sq);
        }
      }
      const float rstd_route =
          block_reduce_rstd_256<H_DIM>(static_cast<int>(tid), sum_sq, p.fin.eps, s_warp_sq[red_buf]) * route;
      red_buf ^= 1;
#pragma unroll
      for (int v = 0; v < kVecs; ++v) {
        float w8[8];
        if constexpr (!WEIGHT_FIRST) unpack_u4_f32(s_wf[v][tid], w8);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int i = v * 8 + j;
          if constexpr (WEIGHT_FIRST) {
            acc[i] = fmaf(vals[i], rstd_route, acc[i]);
          } else {
            acc[i] = fmaf(vals[i] * w8[j], rstd_route, acc[i]);
          }
        }
      }
    }

    const uint32_t row_off = static_cast<uint32_t>(tok) * kLocalVecs + col;
    const uint32_t p2_off = phase2_base + row_off;

    vec_t own_vec{};
    {
      vec_t p0;
#pragma unroll
      for (int q = 0; q < 4; ++q) p0[q] = __floats2bfloat162_rn(acc[q * 2], acc[q * 2 + 1]);
      if (dst0 != r) {
        Lamport::clear_pos_zero(p0.data());
        ptx::st_relaxed_16B(p0, p.ws.workspaces[dst0] + epoch_stride + r * slot_b, row_off);
      } else {
        own_vec = p0;
      }
    }
    {
      vec_t p1;
#pragma unroll
      for (int q = 0; q < 4; ++q) p1[q] = __floats2bfloat162_rn(acc[8 + q * 2], acc[8 + q * 2 + 1]);
      if (dst1 != r) {
        Lamport::clear_pos_zero(p1.data());
        ptx::st_relaxed_16B(p1, p.ws.workspaces[dst1] + epoch_stride + r * slot_b, row_off);
      } else {
        own_vec = p1;
      }
    }

    if (am_owner) {
      vec_t vecs[kWorld];
      do {
        bool has_zero = false;
#pragma unroll
        for (uint32_t i = 0; i < kWorld; ++i) {
          if (i != r) ptx::ld_relaxed_16B(vecs[i], local_epoch_base + i * slot_b, row_off);
        }
#pragma unroll
        for (uint32_t i = 0; i < kWorld; ++i) {
          has_zero |= ((i != r) & Lamport::has_pos_zero(vecs[i].data()));
        }
        if (!has_zero) break;
      } while (true);
#pragma unroll
      for (uint32_t i = 0; i < kWorld; ++i) {
        if (i == r) vecs[i] = own_vec;
      }
      vec_t out_vec = reduce_vec(vecs);
      Lamport::clear_pos_zero(out_vec.data());
      ptx::st_multimem_16B(out_vec, p.ws.mc_workspace + epoch_stride + r * slot_b, p2_off);
      vec_t pz{};
      Lamport::fill_pos_zero(pz.data());
#pragma unroll
      for (uint32_t i = 0; i < kWorld; ++i) {
        if (i != r) ptx::st_global_16B(pz, local_epoch_base + i * slot_b, row_off);
      }
    }

    __nv_bfloat16* row_out = p.fin.output + static_cast<int64_t>(tok) * H_DIM;
    vec_t pz{};
    Lamport::fill_pos_zero(pz.data());
    void* p2_ptr0 = local_epoch_base + dst0 * slot_b;
    vec_t g0{};
    do {
      ptx::ld_relaxed_16B(g0, p2_ptr0, p2_off);
    } while (Lamport::has_pos_zero(g0.data()));
    g0.store(row_out, tid);
    ptx::st_global_16B(pz, p2_ptr0, p2_off);

    void* p2_ptr1 = local_epoch_base + dst1 * slot_b;
    vec_t g1{};
    do {
      ptx::ld_relaxed_16B(g1, p2_ptr1, p2_off);
    } while (Lamport::has_pos_zero(g1.data()));
    g1.store(row_out, 256 + tid);
    ptx::st_global_16B(pz, p2_ptr1, p2_off);
  }

  PDLTriggerSecondary<kUsePDL>();
  __syncthreads();
  if (tid == 0) p.ws.counter[blockIdx.x].set(phase ^ 1);
}

template <int H_DIM, uint32_t kWorld, bool kUsePDL = true>
void launch_moe_finalize_post_norm_2shot_ar(
    host::distributed::CommunicatorRef ref,
    tvm::ffi::TensorView expert_out,
    tvm::ffi::TensorView topk_scores,
    tvm::ffi::TensorView local_topk_ids,
    tvm::ffi::TensorView post_norm_w,
    tvm::ffi::TensorView output,
    double eps,
    bool weight_first) {
  using namespace host;
  const auto& push = ref.get()->get_push_obj();
  const DLDevice dev = output.device();
  const cudaStream_t stream = LaunchKernel::resolve_device(dev);
  const int num_tokens = static_cast<int>(output.size(0));
  if (num_tokens == 0) return;
  const int top_k = static_cast<int>(local_topk_ids.size(1));
  RuntimeCheck(push.world_size == kWorld, "compiled for TP", kWorld);
  RuntimeCheck(push.mc_workspace != nullptr, "requires multicast-capable push plane");
  const int64_t req_bytes = 2 * int64_t(num_tokens) * (H_DIM / static_cast<int>(kWorld)) * 2;
  RuntimeCheck(req_bytes <= push.slot_bytes, "finalize_2shot_ar payload exceeds push slot size");

  const uint32_t grid = std::min<uint32_t>(static_cast<uint32_t>(num_tokens), push.num_blocks);
  const auto params = MoeFinalize2ShotArParams<kWorld>{
      .fin =
          MoeFinalizePostNormParams{
              .expert_out = static_cast<const __nv_bfloat16*>(expert_out.data_ptr()),
              .topk_scores = static_cast<const float*>(topk_scores.data_ptr()),
              .local_topk_ids = static_cast<const int32_t*>(local_topk_ids.data_ptr()),
              .post_norm_w = static_cast<const __nv_bfloat16*>(post_norm_w.data_ptr()),
              .output = static_cast<__nv_bfloat16*>(output.data_ptr()),
              .num_tokens = num_tokens,
              .top_k = top_k,
              .eps = static_cast<float>(eps),
          },
      .ws = push.get_workspace<kWorld>(req_bytes),
      .num_counters = push.num_blocks,
      .rank = push.rank,
  };
  const bool use_pdl = kUsePDL && (num_tokens <= 1024);
  if (use_pdl) {
    if (weight_first) {
      LaunchKernel(dim3(grid), dim3(256), stream).enable_pdl(true)(
          finalize_moe_post_norm_2shot_ar_kernel<H_DIM, kWorld, true, true>, params);
    } else {
      LaunchKernel(dim3(grid), dim3(256), stream).enable_pdl(true)(
          finalize_moe_post_norm_2shot_ar_kernel<H_DIM, kWorld, false, true>, params);
    }
  } else {
    if (weight_first) {
      LaunchKernel(dim3(grid), dim3(256), stream).enable_pdl(false)(
          finalize_moe_post_norm_2shot_ar_kernel<H_DIM, kWorld, true, false>, params);
    } else {
      LaunchKernel(dim3(grid), dim3(256), stream).enable_pdl(false)(
          finalize_moe_post_norm_2shot_ar_kernel<H_DIM, kWorld, false, false>, params);
    }
  }
}

}  // namespace muse_moe_finalize_sm90

template <int H_DIM, bool kUsePDL = true>
struct MuseSparkMoeFinalizeSm90 {
  static void finalize(
      tvm::ffi::TensorView expert_out,
      tvm::ffi::TensorView topk_scores,
      tvm::ffi::TensorView local_topk_ids,
      tvm::ffi::TensorView post_norm_w,
      tvm::ffi::TensorView output,
      double eps,
      bool weight_first) {
    if constexpr (H_DIM % (256 * 8) == 0) {
      muse_moe_finalize_sm90::launch_moe_finalize_post_norm<H_DIM, kUsePDL>(
          expert_out, topk_scores, local_topk_ids, post_norm_w, output, eps, weight_first);
    } else {
      host::RuntimeCheck(false, "H_DIM must be divisible by 2048 for finalize");
    }
  }
};

template <int H_DIM, uint32_t kWorld, bool kUsePDL = true>
struct MuseSparkMoeFinalizeSm90Ar {
  static void finalize_2shot_ar(
      host::distributed::CommunicatorRef ref,
      tvm::ffi::TensorView expert_out,
      tvm::ffi::TensorView topk_scores,
      tvm::ffi::TensorView local_topk_ids,
      tvm::ffi::TensorView post_norm_w,
      tvm::ffi::TensorView output,
      double eps,
      bool weight_first) {
    muse_moe_finalize_sm90::launch_moe_finalize_post_norm_2shot_ar<H_DIM, kWorld, kUsePDL>(
        ref, expert_out, topk_scores, local_topk_ids, post_norm_w, output, eps, weight_first);
  }
};

}  // namespace sglang
