// Fused TP all-reduce + post-norm + gated residual + pre-norm (Muse Spark attention boundary).
//
// Every rank holds its [T, kHidden] bf16 o_proj partial. One block per row sums the row across
// ranks over the push plane, with the slots, phase counters and Lamport markers of
// distributed/all_reduce_fusion.cuh's plain input, then runs norm_residual's boundary_row on the
// sum in registers. The thread map is the standalone boundary kernel's, so both RMS reductions
// associate the same way. Built for this boundary only: a weightless standard post-norm, gated.
#include <sgl_kernel/distributed/communicator.cuh>
#include <sgl_kernel/distributed/ptx.cuh>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include "norm_residual.cuh"
#include <cstdint>

namespace sglang {

template <uint32_t kWorldSize>
struct AttnBoundaryAllReduceParams {
  const bf16_t* partial;        // [num_rows, kHidden], this rank's o_proj output
  NormResidualParams boundary;  // .branch is unused: the reduced row arrives in registers
  uint32_t rank;
  uint32_t num_rows;
  uint32_t num_push_counters;  // full counter array size (bumper range end)
  device::distributed::PushWorkSpace<kWorldSize> ws;
};

// Grid: one block per row, blockIdx.x is the row and its phase counter, plus a bumper block
// (blockIdx.x == num_rows) that flips the counters no row owns.
//
// kTwoShot: row t is owned by rank t % kWorldSize. The other ranks push their partial to the
// owner only (slot `src = r`); the owner reduces and pushes the bf16 sum to slot `src = owner` of
// every other rank. A non-owner never receives a partial for the row, so that slot is free.
template <
    uint32_t kWorldSize,
    int64_t kHidden,
    int kNumThreads,
    bool kUsePDL,
    bool kPrefetchWeights,
    bool kHasRouter,
    bool kTwoShot>
__global__ void __launch_bounds__(kNumThreads)
    attn_boundary_all_reduce_kernel(const __grid_constant__ AttnBoundaryAllReduceParams<kWorldSize> params) {
  using namespace device;
  using Lamport = distributed::LamportTrait<bf16_t, 8, /*kAtom=*/4>;
  using Vec = AlignedVector<bf16x2_t, 4>;
  constexpr uint32_t kRowVecs = kHidden / 8;
  constexpr int kPacks = kRowVecs / kNumThreads;
  static_assert(kRowVecs % kNumThreads == 0);

  const uint32_t row = blockIdx.x;
  // The epoch is read after the wait: a predecessor all-reduce on this plane may be mid-flip.
  PDLWaitPrimary<kUsePDL>();
  const auto epoch = distributed::PushEpoch<kWorldSize>{params.ws};
  if (row == params.num_rows) {
    __syncthreads();
    epoch.unsafe_flip_range(row, params.num_push_counters);
    return PDLTriggerSecondary<kUsePDL>();
  }

  const uint32_t r = params.rank;
  const uint32_t owner = row % kWorldSize;
  const bool is_owner = !kTwoShot || owner == r;
  const auto partial = params.partial + static_cast<int64_t>(row) * kHidden;
  const uint32_t vid0 = row * kRowVecs + threadIdx.x;

  // stage 1: push this rank's row to every peer (two-shot: to the row's owner only)
  Vec own[kTwoShot ? kPacks : 1];
#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
    const uint32_t vid = vid0 + p * kNumThreads;
    Vec staged;
    staged.load(partial, threadIdx.x + p * kNumThreads);
    Lamport::clear_pos_zero(staged.data());
    if constexpr (kTwoShot) {
      if (is_owner) {
        own[p] = staged;
      } else {
        ptx::st_relaxed_16B(staged, epoch.slot_ptr(/*dst=*/owner, /*src=*/r), vid);
      }
    } else {
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        ptx::st_relaxed_16B(staged, epoch.slot_ptr(/*dst=*/i, /*src=*/r), vid);
      }
    }
  }

  // stage 2: poll this rank's slots, reduce in rank order
  Vec red[kPacks];
#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
    const uint32_t vid = vid0 + p * kNumThreads;
    if (is_owner) {
      Vec vec[kWorldSize];
      bool has_zero;
      do {
        has_zero = false;
#pragma unroll
        for (uint32_t i = 0; i < kWorldSize; ++i) {
          if (!kTwoShot || i != r) {
            ptx::ld_relaxed_16B(vec[i], epoch.slot_ptr(/*dst=*/r, /*src=*/i), vid);
            // the producer remapped +0.0 words, so a written word is never 0:
            // word == 0 <=> the slot still holds the empty marker
            has_zero |= Lamport::has_pos_zero(vec[i].data());
          }
        }
      } while (has_zero);
      if constexpr (kTwoShot) {
#pragma unroll
        for (uint32_t i = 0; i < kWorldSize; ++i) {
          if (i == r) vec[i] = own[p];
        }
      }
      red[p] = reduce_vec(vec);
      if constexpr (kTwoShot) {
        // the same -0.0 remap the peers receive keeps every rank bit-identical
        Lamport::clear_pos_zero(red[p].data());
#pragma unroll
        for (uint32_t i = 0; i < kWorldSize; ++i) {
          if (i != r) ptx::st_relaxed_16B(red[p], epoch.slot_ptr(/*dst=*/i, /*src=*/r), vid);
        }
      }
    } else {
      do {
        ptx::ld_relaxed_16B(red[p], epoch.slot_ptr(/*dst=*/r, /*src=*/owner), vid);
      } while (Lamport::has_pos_zero(red[p].data()));
    }
  }

  // Its reductions are block barriers: every thread has read the epoch before thread 0 flips it.
  norm_residual::boundary_row<
      kHidden,
      kNumThreads,
      kPrefetchWeights,
      /*kPostNormIsInputScale=*/false,
      kHasRouter,
      /*kPostWeight=*/false,
      /*kGate=*/true>(params.boundary, row, [&](Vec& vec, int p) { vec = red[p]; });
  PDLTriggerSecondary<kUsePDL>();

  // re-establish the empty markers for the next same-phase round
  Vec zero_vec;
  Lamport::fill_pos_zero(zero_vec.data());
#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
    const uint32_t vid = vid0 + p * kNumThreads;
    if (is_owner) {
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        if (!kTwoShot || i != r) ptx::st_global_16B(zero_vec, epoch.slot_ptr(/*dst=*/r, /*src=*/i), vid);
      }
    } else {
      ptx::st_global_16B(zero_vec, epoch.slot_ptr(/*dst=*/r, /*src=*/owner), vid);
    }
  }
  epoch.flip();
}

/// \brief The attention boundary of a TP rank's o_proj partial: all-reduce, post-norm, gated
/// residual, pre-norm. Every rank calls it with the same shapes and `two_shot`.
/// \tparam kNumThreads, kPrefetchWeights the standalone boundary kernel's launch config.
template <uint32_t kWorldSize, int64_t kHidden, int kNumThreads, bool kUsePDL, bool kPrefetchWeights>
struct AttnBoundaryAllReduce {
  /// \param partial [M, kHidden] bf16; \param stream, new_stream [M, kHidden] fp32.
  /// \param output [M, kHidden] bf16; \param router_out [M, kHidden] fp32 or absent.
  /// \param pre_weight [kHidden] bf16; \param alpha, beta [1] or [kHidden] fp32.
  /// \param two_shot each row goes through its owner rank (two hops) instead of to every peer.
  static void
  run(host::distributed::CommunicatorRef ref,
      const tvm::ffi::TensorView partial,
      const tvm::ffi::TensorView stream,
      const tvm::ffi::TensorView output,
      const tvm::ffi::TensorView new_stream,
      const tvm::ffi::Optional<tvm::ffi::TensorView> router_out,
      const tvm::ffi::Optional<tvm::ffi::TensorView> pre_weight,
      const tvm::ffi::TensorView alpha,
      const tvm::ffi::TensorView beta,
      double post_eps,
      double pre_eps,
      bool pre_norm_bf16,
      bool two_shot) {
    using namespace host;
    const auto& push = ref.get()->get_push_obj();

    auto M = SymbolicSize{"num_tokens"};
    auto G = SymbolicSize{"gate_dim"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    TensorMatcher({M, kHidden}).with_dtype<bf16_t>().with_device(device_).verify(partial).verify(output);
    TensorMatcher({M, kHidden}).with_dtype<fp32_t>().with_device(device_).verify(stream).verify(new_stream);
    if (router_out.has_value()) {
      TensorMatcher({M, kHidden}).with_dtype<fp32_t>().with_device(device_).verify(router_out.value());
    }
    if (pre_weight.has_value()) {
      TensorMatcher({kHidden}).with_dtype<bf16_t>().with_device(device_).verify(pre_weight.value());
    }
    TensorMatcher({G}).with_dtype<fp32_t>().with_device(device_).verify(alpha).verify(beta);
    RuntimeCheck(G.unwrap() == 1 || G.unwrap() == kHidden, "alpha/beta must have 1 or hidden_size elements");

    const auto num_rows = static_cast<uint32_t>(M.unwrap());
    const int64_t nbytes = num_rows * kHidden * int64_t(sizeof(bf16_t));
    RuntimeCheck(num_rows >= 1, "the fused attention boundary requires M >= 1");
    RuntimeCheck(push.world_size == kWorldSize, "the kernel is compiled for TP", kWorldSize);
    // rows are staged by vector index into one push slot, each with its own phase counter
    RuntimeCheck(nbytes <= int64_t(push.slot_bytes), "the rows exceed the push slot");
    RuntimeCheck(num_rows <= push.num_blocks, "more rows than push phase counters");
    RuntimeCheck(reinterpret_cast<uintptr_t>(partial.data_ptr()) % 16 == 0, "partial must be 16B aligned");

    const auto params = AttnBoundaryAllReduceParams<kWorldSize>{
        .partial = static_cast<const bf16_t*>(partial.data_ptr()),
        .boundary =
            NormResidualParams{
                .branch = nullptr,
                .stream = stream.data_ptr(),
                .output = output.data_ptr(),
                .new_stream = new_stream.data_ptr(),
                .router_out = router_out.has_value() ? router_out.value().data_ptr() : nullptr,
                .post_weight = nullptr,
                .pre_weight = pre_weight.has_value() ? pre_weight.value().data_ptr() : nullptr,
                .alpha = alpha.data_ptr(),
                .beta = beta.data_ptr(),
                .post_eps = static_cast<float>(post_eps),
                .pre_eps = static_cast<float>(pre_eps),
                .num_rows = static_cast<int>(num_rows),
                .gate_channel_wise = G.unwrap() == kHidden,
                .has_pre_weight = pre_weight.has_value(),
                .pre_norm_bf16 = pre_norm_bf16,
            },
        .rank = push.rank,
        .num_rows = num_rows,
        .num_push_counters = push.num_blocks,
        .ws = push.template get_workspace<kWorldSize>(nbytes),
    };
    // the bumper block is launched only when counters are left over for it to flip
    const uint32_t num_blocks = num_rows + (num_rows < push.num_blocks ? 1 : 0);
    const auto launch = [&]<bool kHasRouter, bool kTwoShot>() {
      LaunchKernel(num_blocks, kNumThreads, device_.unwrap())
          .enable_pdl(kUsePDL)(
              attn_boundary_all_reduce_kernel<
                  kWorldSize,
                  kHidden,
                  kNumThreads,
                  kUsePDL,
                  kPrefetchWeights,
                  kHasRouter,
                  kTwoShot>,
              params);
    };
    if (router_out.has_value()) {
      two_shot ? launch.template operator()<true, true>() : launch.template operator()<true, false>();
    } else {
      two_shot ? launch.template operator()<false, true>() : launch.template operator()<false, false>();
    }
  }
};

}  // namespace sglang
