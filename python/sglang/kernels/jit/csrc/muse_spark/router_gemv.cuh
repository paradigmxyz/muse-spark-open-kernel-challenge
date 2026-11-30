#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cstdint>
namespace sglang {
struct RouterGemvParams {
  const float* __restrict__ x;
  const float* __restrict__ w;
  float* __restrict__ out;
  float* __restrict__ partials;
  int* __restrict__ counters;
  int num_tokens;
  int64_t k;
  int64_t n;
};
template <int kMaxTokens, int kHidden, int kSplitK, int kRowsPerWarp, int kThreads, bool kUsePDL>
__global__ void __launch_bounds__(kThreads)
    muse_spark_router_gemv_kernel(const __grid_constant__ RouterGemvParams params) {
  using namespace device;
  constexpr int kWarps = kThreads / 32;
  constexpr int kRowsCta = kWarps * kRowsPerWarp;
  constexpr int kRows = kHidden / kSplitK;
  constexpr int kChunks = kRows / 4;
  constexpr int kCpl = kChunks / 32;
  static_assert(kChunks % 32 == 0 && kRows % 4 == 0);
  const int split = blockIdx.x;
  const int n_tile = blockIdx.y;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int k0 = split * kRows;
  const int T = params.num_tokens;
  __shared__ int is_last;
  float4 wv[kRowsPerWarp][kCpl];
#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r) {
    const float* w_row =
        params.w + static_cast<int64_t>(n_tile * kRowsCta + warp * kRowsPerWarp + r) * params.k + k0;
#pragma unroll
    for (int c = 0; c < kCpl; ++c) {
      wv[r][c] = __ldg(reinterpret_cast<const float4*>(w_row + (lane + c * 32) * 4));
    }
  }
  PDLWaitPrimary<kUsePDL>();
  float acc[kRowsPerWarp][kMaxTokens];
#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r)
#pragma unroll
    for (int t = 0; t < kMaxTokens; ++t) acc[r][t] = 0.f;
#pragma unroll
  for (int t = 0; t < kMaxTokens; ++t) {
    if (t >= T) break;
    const float* xt = params.x + static_cast<int64_t>(t) * params.k + k0;
#pragma unroll
    for (int c = 0; c < kCpl; ++c) {
      const float4 xv = __ldg(reinterpret_cast<const float4*>(xt + (lane + c * 32) * 4));
#pragma unroll
      for (int r = 0; r < kRowsPerWarp; ++r) {
        acc[r][t] = fmaf(xv.x, wv[r][c].x, acc[r][t]);
        acc[r][t] = fmaf(xv.y, wv[r][c].y, acc[r][t]);
        acc[r][t] = fmaf(xv.z, wv[r][c].z, acc[r][t]);
        acc[r][t] = fmaf(xv.w, wv[r][c].w, acc[r][t]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r)
#pragma unroll
    for (int t = 0; t < kMaxTokens; ++t) {
#pragma unroll
      for (int s = 4; s >= 0; --s)
        acc[r][t] += __shfl_xor_sync(0xffffffffu, acc[r][t], 1u << s);
    }
  float* partial = params.partials + static_cast<int64_t>(split) * kMaxTokens * params.n;
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
      const int64_t row = n_tile * kRowsCta + warp * kRowsPerWarp + r;
#pragma unroll
      for (int t = 0; t < kMaxTokens; ++t)
        if (t < T) partial[t * params.n + row] = acc[r][t];
    }
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    const int prev = atomicAdd(params.counters + n_tile, 1);
    is_last = (prev == kSplitK - 1);
    if (is_last) params.counters[n_tile] = 0;
  }
  __syncthreads();
  if (!is_last) return;
  __threadfence();
  for (int i = threadIdx.x; i < T * (kRowsCta / 4); i += kThreads) {
    const int t = i / (kRowsCta / 4);
    const int q = i - t * (kRowsCta / 4);
    const int64_t idx = static_cast<int64_t>(t) * params.n + n_tile * kRowsCta + q * 4;
    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 8
    for (int sp = 0; sp < kSplitK; ++sp) {
      const float4 v = __ldcg(reinterpret_cast<const float4*>(
          params.partials + static_cast<int64_t>(sp) * kMaxTokens * params.n + idx));
      s.x += v.x;
      s.y += v.y;
      s.z += v.z;
      s.w += v.w;
    }
    *reinterpret_cast<float4*>(params.out + idx) = s;
  }
  PDLTriggerSecondary<kUsePDL>();
}
template <int kMaxTokens, int kHidden, int kSplitK, int kRowsPerWarp, int kThreads, bool kUsePDL>
struct MuseSparkRouterGemv {
  static void
  run(const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView workspace) {
    using namespace host;
    auto T = SymbolicSize{"num_tokens"};
    auto K = SymbolicSize{"hidden_size"};
    K.set_value(kHidden);
    auto N = SymbolicSize{"num_experts"};
    auto W = SymbolicSize{"workspace"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    TensorMatcher({T, K}).with_dtype<fp32_t>().with_device(device_).verify(x);
    TensorMatcher({N, K}).with_dtype<fp32_t>().with_device(device_).verify(w);
    TensorMatcher({T, N}).with_dtype<fp32_t>().with_device(device_).verify(out);
    TensorMatcher({W}).with_dtype<fp32_t>().with_device(device_).verify(workspace);
    const auto num_tokens = static_cast<int>(T.unwrap());
    const auto k = K.unwrap();
    const auto n = N.unwrap();
    constexpr int kRowsCta = (kThreads / 32) * kRowsPerWarp;
    RuntimeCheck(num_tokens >= 1 && num_tokens <= kMaxTokens, "num_tokens must be in [1, ", kMaxTokens, "]");
    RuntimeCheck(n % kRowsCta == 0, "num_experts must be a multiple of ", kRowsCta);
    const int64_t n_tiles = n / kRowsCta;
    const int64_t partial_elems = static_cast<int64_t>(kSplitK) * kMaxTokens * n;
    RuntimeCheck(
        W.unwrap() >= partial_elems + n_tiles, "workspace too small: need ", partial_elems + n_tiles, " floats");
    auto* ws = static_cast<float*>(workspace.data_ptr());
    const auto params = RouterGemvParams{
        .x = static_cast<const float*>(x.data_ptr()),
        .w = static_cast<const float*>(w.data_ptr()),
        .out = static_cast<float*>(out.data_ptr()),
        .partials = ws,
        .counters = reinterpret_cast<int*>(ws + partial_elems),
        .num_tokens = num_tokens,
        .k = k,
        .n = n,
    };
    const dim3 grid(kSplitK, static_cast<unsigned>(n_tiles));
    LaunchKernel(grid, kThreads, device_.unwrap())
        .enable_pdl(kUsePDL)(
            muse_spark_router_gemv_kernel<kMaxTokens, kHidden, kSplitK, kRowsPerWarp, kThreads, kUsePDL>, params);
  }
};
}
