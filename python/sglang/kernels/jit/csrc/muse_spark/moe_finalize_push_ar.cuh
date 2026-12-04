// Fused Muse-Spark MoE finalize (post-expert RMSNorm + top-k weighted sum)
// with the one-shot Lamport push all-reduce, for the Hopper Marlin/WGS path.
//
// Replaces, per NVFP4 MoE layer per decode/verify step, the pair
//   fused_post_expert_norm_weighted_sum  -> [M, K] bf16 round trip through gmem
//   tensor_model_parallel_all_reduce     -> custom-AR launch over the same [M, K]
// with one kernel: each rank finalizes its local partial in registers and
// pushes it straight into every peer's push-plane slot, then polls and reduces.
// The peer exchange reuses the push protocol of all_reduce_1shot_push_kernel
// (distributed/custom_all_reduce.cuh) bit-for-bit, so the rank-reduction
// arithmetic matches the stock all-reduce; only the finalize's block-level
// sum-of-squares tree differs from the Triton finalize it replaces.
//
// Mechanism adapted from the in-tree CuTe-DSL finalize-AR fusion
// (fi_trtllm_moe_finalize_with_rmsnorm_cutedsl.py, FlashInfer path), with the
// TRT-LLM reference (feat/musespark-open, musespark_open_finalize_ar.py) and
// upstream sglang#46724 used as cross-checks.
#include <sgl_kernel/ffi.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/distributed/communicator.cuh>

#include <cstdint>

namespace sglang {

using device::distributed::PushWorkSpace;
using host::distributed::CommunicatorRef;

template <uint32_t kWorldSize>
struct MoeFinalizePushARParams {
  const void* __restrict__ expert_outputs;  // [tokens, topk, hidden] bf16
  const void* __restrict__ topk_scores;     // [tokens, topk] fp32
  const void* __restrict__ slot_ids;        // [tokens, topk] int32; < 0 = non-local
  const void* __restrict__ norm_weight;     // [hidden] bf16
  void* __restrict__ output;                // [tokens, hidden] bf16, reduced
  uint32_t num_tokens;
  uint32_t rank;
  float eps;
  PushWorkSpace<kWorldSize> ws;
};

/// One CTA (of the push-counter-pinned grid) handles one token per iteration:
/// finalize the token's top-k rows, push the [hidden] partial to every peer,
/// poll all peers, reduce, and clear the slots. Grid and per-thread vector
/// ownership are identical on every rank, so a polled vector is always the one
/// its peer's matching thread pushed for the same token.
template <typename T, uint32_t kWorldSize, uint32_t kTopK, uint32_t kHidden, uint32_t kBlockThreads, bool kUsePDL>
__global__ __launch_bounds__(kBlockThreads) void moe_finalize_push_ar_kernel(
    const __grid_constant__ MoeFinalizePushARParams<kWorldSize> params) {
  using namespace device;
  constexpr uint32_t kVecSize = 16 / (sizeof(T) * 2);  // packed pairs per 16B vec
  constexpr uint32_t kVecElems = 16 / sizeof(T);       // scalars per vec
  constexpr uint32_t kVecsPerRow = kHidden / kVecElems;
  constexpr uint32_t kIters = kVecsPerRow / kBlockThreads;
  using vec_t = AlignedVector<packed_t<T>, kVecSize>;
  using Lamport = distributed::LamportTrait<T, kVecSize * 2, /*kAtom=*/4>;
  static_assert(kHidden % (kBlockThreads * kVecElems) == 0, "hidden must fill the block exactly");
  static_assert(kTopK <= kBlockThreads, "one thread per top-k slot");

  const auto tx = threadIdx.x;
  const auto warp = tx / kWarpThreads;
  constexpr uint32_t kWarps = kBlockThreads / kWarpThreads;

  __shared__ float smem_scores[kTopK];
  __shared__ int32_t smem_ids[kTopK];
  __shared__ float smem_warp_sums[kWarps];
  __shared__ float smem_inv[kTopK];

  // The norm weight is a load-time constant, so it is safe to read before the
  // PDL wait (the preceding kernel never writes it).
  float w[kIters][kVecElems];
  {
    vec_t wv[kIters];
#pragma unroll
    for (uint32_t it = 0; it < kIters; ++it) wv[it].load(params.norm_weight, tx + it * kBlockThreads);
#pragma unroll
    for (uint32_t it = 0; it < kIters; ++it)
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j) {
        const auto [x, y] = cast<fp32x2_t>(wv[it][j]);
        w[it][2 * j] = x;
        w[it][2 * j + 1] = y;
      }
  }

  PDLWaitPrimary<kUsePDL>();
  const auto epoch = distributed::PushEpoch<kWorldSize>{params.ws};
  const auto r = params.rank;
  void* push_ptrs[kWorldSize];
  void* poll_ptrs[kWorldSize];
#pragma unroll
  for (uint32_t i = 0; i < kWorldSize; ++i) {
    push_ptrs[i] = epoch.slot_ptr(/*dst=*/i, /*src=*/r);
    poll_ptrs[i] = epoch.slot_ptr(/*dst=*/r, /*src=*/i);
  }

  for (uint32_t token = blockIdx.x; token < params.num_tokens; token += gridDim.x) {
    if (tx < kTopK) {
      smem_ids[tx] = static_cast<const int32_t*>(params.slot_ids)[token * kTopK + tx];
      smem_scores[tx] = static_cast<const float*>(params.topk_scores)[token * kTopK + tx];
    }
    __syncthreads();

    float acc[kIters][kVecElems];
#pragma unroll
    for (uint32_t it = 0; it < kIters; ++it)
#pragma unroll
      for (uint32_t j = 0; j < kVecElems; ++j) acc[it][j] = 0.f;

    // Norm each valid slot's row (weight-first), then accumulate the routed
    // weighted sum, in top-k order -- the stock finalize's order class.
#pragma unroll
    for (uint32_t k = 0; k < kTopK; ++k) {
      if (smem_ids[k] < 0) continue;  // non-local expert: contributes nothing
      const uint64_t row = (static_cast<uint64_t>(token) * kTopK + k) * kVecsPerRow;
      vec_t xv[kIters];
      float y[kIters][kVecElems];
      float sq = 0.f;
#pragma unroll
      for (uint32_t it = 0; it < kIters; ++it)
        xv[it].load(params.expert_outputs, row + tx + it * kBlockThreads);
#pragma unroll
      for (uint32_t it = 0; it < kIters; ++it)
#pragma unroll
        for (uint32_t j = 0; j < kVecSize; ++j) {
          const auto [x0, x1] = cast<fp32x2_t>(xv[it][j]);
          y[it][2 * j] = x0 * w[it][2 * j];
          y[it][2 * j + 1] = x1 * w[it][2 * j + 1];
          sq += y[it][2 * j] * y[it][2 * j];
          sq += y[it][2 * j + 1] * y[it][2 * j + 1];
        }
      sq = warp::reduce_sum(sq);
      if ((tx & (kWarpThreads - 1)) == 0) smem_warp_sums[warp] = sq;
      __syncthreads();
      if (warp == 0) {
        const float v = tx < kWarps ? smem_warp_sums[tx] : 0.f;
        const float total = warp::reduce_sum(v);
        if (tx == 0) smem_inv[k] = total;
      }
      __syncthreads();
      const float inv = math::rsqrt<fp32_t>(smem_inv[k] / kHidden + params.eps);
      const float score = smem_scores[k];
#pragma unroll
      for (uint32_t it = 0; it < kIters; ++it)
#pragma unroll
        for (uint32_t j = 0; j < kVecElems; ++j) acc[it][j] += (y[it][j] * inv) * score;
    }

    // Round the partial to bf16 first, exactly where the stock finalize
    // writes its output, then exchange and reduce with the stock one-shot
    // push arithmetic (reduce_vec, fp32 accumulate, rank order).
    vec_t part[kIters];
#pragma unroll
    for (uint32_t it = 0; it < kIters; ++it) {
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j)
        part[it][j] = cast<packed_t<T>>(fp32x2_t{acc[it][2 * j], acc[it][2 * j + 1]});
      Lamport::clear_pos_zero(part[it].data());
    }
    const uint64_t base = static_cast<uint64_t>(token) * kVecsPerRow;
#pragma unroll
    for (uint32_t it = 0; it < kIters; ++it) {
      const auto vid = base + tx + it * kBlockThreads;
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) ptx::st_relaxed_16B(part[it], push_ptrs[i], vid);
    }

    vec_t pos_zero_vec;
    Lamport::fill_pos_zero(pos_zero_vec.data());
#pragma unroll
    for (uint32_t it = 0; it < kIters; ++it) {
      const auto vid = base + tx + it * kBlockThreads;
      vec_t vecs[kWorldSize];
      do {
        bool has_zero = false;
#pragma unroll
        for (uint32_t i = 0; i < kWorldSize; ++i) ptx::ld_relaxed_16B(vecs[i], poll_ptrs[i], vid);
#pragma unroll
        for (uint32_t i = 0; i < kWorldSize; ++i) has_zero |= Lamport::has_pos_zero(vecs[i].data());
        if (!has_zero) break;
      } while (true);
      const auto out_vec = reduce_vec(vecs);
      out_vec.store(params.output, vid);
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) ptx::st_global_16B(pos_zero_vec, poll_ptrs[i], vid);
    }
    __syncthreads();  // smem ids/scores are rewritten on the next iteration
  }

  PDLTriggerSecondary<kUsePDL>();
  __syncthreads();
  epoch.flip();
}

template <typename T, uint32_t kWorldSize, uint32_t kTopK, uint32_t kHidden, uint32_t kBlockThreads, bool kUsePDL>
struct MoeFinalizePushAR {
  /// \brief Fuse the MoE finalize with the one-shot push all-reduce.
  ///
  /// \param comm           TP communicator with a push plane (CustomAllReduceV2)
  /// \param expert_outputs [tokens, topk, hidden] bf16, uncombined expert rows
  /// \param topk_scores    [tokens, topk] fp32 routing weights
  /// \param slot_ids       [tokens, topk] int32 local expert ids (< 0 = non-local)
  /// \param norm_weight    [hidden] bf16 post-expert norm weight
  /// \param eps             post-expert norm epsilon
  /// \return [tokens, hidden] bf16, the TP-reduced finalize output
  static tvm::ffi::Tensor run(
      const CommunicatorRef comm,
      const tvm::ffi::Tensor expert_outputs,
      const tvm::ffi::Tensor topk_scores,
      const tvm::ffi::Tensor slot_ids,
      const tvm::ffi::Tensor norm_weight,
      const float eps) {
    using namespace host;
    const auto& push = comm.get()->get_push_obj();
    CHECK_HOST(push.world_size == kWorldSize) << push.world_size;
    auto M = SymbolicSize{"num_tokens"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    TensorMatcher({M, kTopK, kHidden})
        .with_device<kDLCUDA>(device_)
        .ensure_alignment(16)
        .with_dtype<T>()
        .verify(expert_outputs);
    TensorMatcher({M, kTopK})
        .with_dtype<fp32_t>()
        .with_device<kDLCUDA>(device_)
        .ensure_alignment(16)
        .verify(topk_scores);
    TensorMatcher({M, kTopK})
        .with_dtype<int32_t>()
        .with_device<kDLCUDA>(device_)
        .ensure_alignment(16)
        .verify(slot_ids);
    TensorMatcher({kHidden})
        .with_device<kDLCUDA>(device_)
        .ensure_alignment(16)
        .with_dtype<T>()
        .verify(norm_weight);
    const auto device = device_.unwrap();
    const auto num_tokens = static_cast<uint32_t>(M.unwrap());
    ffi::Tensor out = ffi::empty({num_tokens, kHidden}, expert_outputs.dtype(), device);
    if (num_tokens == 0) return out;
    const auto nbytes = static_cast<int64_t>(num_tokens) * kHidden * sizeof(T);
    const auto params = MoeFinalizePushARParams<kWorldSize>{
        .expert_outputs = expert_outputs.data_ptr(),
        .topk_scores = topk_scores.data_ptr(),
        .slot_ids = slot_ids.data_ptr(),
        .norm_weight = norm_weight.data_ptr(),
        .output = out.data_ptr(),
        .num_tokens = num_tokens,
        .rank = push.rank,
        .eps = eps,
        .ws = push.get_workspace<kWorldSize>(nbytes),
    };
    // The grid is pinned to the counter array so every controller flips once.
    LaunchKernel(push.num_blocks, kBlockThreads, device).enable_pdl(kUsePDL)(
        moe_finalize_push_ar_kernel<T, kWorldSize, kTopK, kHidden, kBlockThreads, kUsePDL>, params);
    return out;
  }
};

}  // namespace sglang
