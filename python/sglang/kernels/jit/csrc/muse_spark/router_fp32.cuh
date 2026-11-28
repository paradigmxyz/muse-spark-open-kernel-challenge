/**
 * \brief Muse Spark router logits in fp32 at decode / verify batch sizes: out[T, E] = x[T, K] @ w[E, K]^T.
 *
 * x:   [T, K] fp32, 1 <= T <= kMaxTokens (the residual-boundary router input).
 * w:   [E, K] fp32, the checkpoint's own layout (no transposed or split copy is kept).
 * out: [T, E] fp32.
 * workspace: fp32 partials [kSplitK, kMaxTokens, E] followed by int32 counters [E / (kWarps * kRowsPerWarp)].
 *
 * Grid (E / (kWarps * kRowsPerWarp)) x kSplitK: the weight is read once over all SMs, x slices from shared memory.
 * The last CTA of an expert group sums the kSplitK partials in a fixed order: the result is deterministic and does
 * not depend on the batch composition, and the self-resetting counters keep the launch graph-replayable.
 * All products and sums are fp32 FMAs (no TF32, no BF16 split).
 */

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

struct RouterFp32Params {
  const float* __restrict__ x;
  const float* __restrict__ w;
  float* __restrict__ out;
  float* __restrict__ partials;
  int* __restrict__ counters;
  int num_tokens;
};

template <int kMaxTokens, int kHidden, int kExperts, int kSplitK, int kWarps, int kRowsPerWarp, int kTokenGroup, bool kUsePDL>
__global__ void __launch_bounds__(kWarps * 32)
    muse_spark_router_fp32_kernel(const __grid_constant__ RouterFp32Params params) {
  using namespace device;
  constexpr int kSlice = kHidden / kSplitK;
  constexpr int kVecs = kSlice / (32 * 4);
  constexpr int kExpertsPerBlock = kWarps * kRowsPerWarp;
  static_assert(kSlice % (32 * 4) == 0 && kExperts % kExpertsPerBlock == 0);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int group = blockIdx.x;
  const int split = blockIdx.y;
  const int expert0 = group * kExpertsPerBlock + warp * kRowsPerWarp;
  const int64_t k0 = static_cast<int64_t>(split) * kSlice;
  const int T = params.num_tokens;
  __shared__ int is_last;
  float4 wv[kRowsPerWarp][kVecs];
#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r) {
    const float* w_row = params.w + static_cast<int64_t>(expert0 + r) * kHidden + k0;
#pragma unroll
    for (int j = 0; j < kVecs; ++j) {
      wv[r][j] = __ldg(reinterpret_cast<const float4*>(w_row + (j * 32 + lane) * 4));
    }
  }
  PDLWaitPrimary<kUsePDL>();
  __shared__ __align__(16) float4 x_s[kTokenGroup * kSlice / 4];
  float* partial = params.partials + static_cast<int64_t>(split) * kMaxTokens * kExperts;
  for (int t0 = 0; t0 < T; t0 += kTokenGroup) {
    const int nt = min(kTokenGroup, T - t0);
    __syncthreads();
    for (int i = threadIdx.x; i < nt * kSlice / 4; i += kWarps * 32) {
      const int u = i / (kSlice / 4), c = i % (kSlice / 4);
      x_s[i] = *reinterpret_cast<const float4*>(params.x + static_cast<int64_t>(t0 + u) * kHidden + k0 + 4 * c);
    }
    __syncthreads();
    for (int u = 0; u < nt; ++u) {
      float s[kRowsPerWarp];
#pragma unroll
      for (int r = 0; r < kRowsPerWarp; ++r) s[r] = 0.0f;
#pragma unroll
      for (int j = 0; j < kVecs; ++j) {
        const float4 a = x_s[u * (kSlice / 4) + j * 32 + lane];
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
          s[r] = fmaf(a.x, wv[r][j].x, s[r]);
          s[r] = fmaf(a.y, wv[r][j].y, s[r]);
          s[r] = fmaf(a.z, wv[r][j].z, s[r]);
          s[r] = fmaf(a.w, wv[r][j].w, s[r]);
        }
      }
#pragma unroll
      for (int r = 0; r < kRowsPerWarp; ++r) {
#pragma unroll
        for (int d = 16; d; d >>= 1) s[r] += __shfl_xor_sync(0xffffffffu, s[r], d);
        if (lane == 0) partial[(t0 + u) * kExperts + expert0 + r] = s[r];
      }
    }
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    const int prev = atomicAdd(params.counters + group, 1);
    is_last = (prev == kSplitK - 1);
    if (is_last) params.counters[group] = 0;
  }
  __syncthreads();
  if (!is_last) return;
  __threadfence();
  for (int i = threadIdx.x; i < T * kExpertsPerBlock; i += kWarps * 32) {
    const int t = i / kExpertsPerBlock;
    const int e = group * kExpertsPerBlock + i % kExpertsPerBlock;
    float s = 0.0f;
#pragma unroll
    for (int sp = 0; sp < kSplitK; ++sp) {
      s += __ldcg(params.partials + (static_cast<int64_t>(sp) * kMaxTokens + t) * kExperts + e);
    }
    params.out[t * kExperts + e] = s;
  }
  PDLTriggerSecondary<kUsePDL>();
}

template <int kMaxTokens, int kHidden, int kExperts, int kSplitK, int kWarps, int kRowsPerWarp, int kTokenGroup, bool kUsePDL>
struct MuseSparkRouterFp32 {
  static void
  run(const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView workspace) {
    using namespace host;
    auto T = SymbolicSize{"num_tokens"};
    auto K = SymbolicSize{"hidden_size"};
    K.set_value(kHidden);
    auto E = SymbolicSize{"num_experts"};
    E.set_value(kExperts);
    auto W = SymbolicSize{"workspace"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    TensorMatcher({T, K}).with_dtype<fp32_t>().with_device(device_).verify(x);
    TensorMatcher({E, K}).with_dtype<fp32_t>().with_device(device_).verify(w);
    TensorMatcher({T, E}).with_dtype<fp32_t>().with_device(device_).verify(out);
    TensorMatcher({W}).with_dtype<fp32_t>().with_device(device_).verify(workspace);
    const auto num_tokens = static_cast<int>(T.unwrap());
    RuntimeCheck(num_tokens >= 1 && num_tokens <= kMaxTokens);
    constexpr int64_t kGroups = kExperts / (kWarps * kRowsPerWarp);
    constexpr int64_t kPartials = static_cast<int64_t>(kSplitK) * kMaxTokens * kExperts;
    RuntimeCheck(W.unwrap() >= kPartials + kGroups);
    auto* ws = static_cast<float*>(workspace.data_ptr());
    const auto params = RouterFp32Params{
        .x = static_cast<const float*>(x.data_ptr()),
        .w = static_cast<const float*>(w.data_ptr()),
        .out = static_cast<float*>(out.data_ptr()),
        .partials = ws,
        .counters = reinterpret_cast<int*>(ws + kPartials),
        .num_tokens = num_tokens,
    };
    const dim3 grid(static_cast<unsigned>(kGroups), kSplitK);
    LaunchKernel(grid, kWarps * 32, device_.unwrap())
        .enable_pdl(kUsePDL)(
            muse_spark_router_fp32_kernel<kMaxTokens, kHidden, kExperts, kSplitK, kWarps, kRowsPerWarp, kTokenGroup, kUsePDL>,
            params);
  }
};

}
