/**
 * \brief Decode-sized fp32 router GEMV: out[T, N] = x[T, K] @ w[N, K]^T.
 *
 * x:   [T, K] fp32, T <= kMaxTokens.
 * w:   [N, K] fp32 row-major (the linear layout, [experts, hidden]).
 * out: [T, N] fp32.
 * workspace: fp32 partials [kSplitK, kMaxTokens, N] followed by int32 counters [N / kRows].
 *
 * At a handful of tokens the product is bound by reading the weight once, so the
 * kernel is laid out for that: a CTA owns kRows weight rows over a K / kSplitK
 * column chunk, and every thread owns kCols 16-byte weight columns of that chunk
 * for all of the CTA's rows. The weight loads go out before the PDL wait (they
 * do not depend on the producer); x is read through the cache. Products are
 * fp32 FMAs. The reduction order is fixed: a thread's columns in index order, a warp
 * shuffle tree, the CTA's warps in index order, then the kSplitK chunks in index
 * order by the last CTA to finish a row tile (self-resetting counters, so the
 * launch is replayable in a CUDA graph).
 */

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
  int n;
};

template <int kMaxTokens, int kHidden, int kSplitK, int kRows, int kCols, bool kUsePDL>
__global__ void __launch_bounds__(kHidden / kSplitK / (4 * kCols))
    muse_spark_router_gemv_kernel(const __grid_constant__ RouterGemvParams params) {
  using namespace device;
  constexpr int kChunk = kHidden / kSplitK;
  constexpr int kThreads = kChunk / (4 * kCols);
  constexpr int kWarps = kThreads / 32;
  static_assert(kHidden % (kSplitK * kCols * 128) == 0, "a CTA's column chunk must be whole warps of 16-byte columns");

  const int split = blockIdx.x;
  const int tile = blockIdx.y;
  const int n0 = tile * kRows;
  const int64_t col = static_cast<int64_t>(split) * kChunk + threadIdx.x * 4;
  constexpr int kStride = kThreads * 4;  // between a thread's columns: a warp reads 512 contiguous bytes per load
  const int T = params.num_tokens;

  __shared__ float red[kWarps * kMaxTokens * kRows];
  __shared__ int is_last;

  float4 wv[kCols][kRows];
#pragma unroll
  for (int c = 0; c < kCols; ++c) {
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      wv[c][r] = __ldg(
          reinterpret_cast<const float4*>(params.w + static_cast<int64_t>(n0 + r) * kHidden + col + c * kStride));
    }
  }

  PDLWaitPrimary<kUsePDL>();

  float acc[kMaxTokens][kRows];
#pragma unroll
  for (int t = 0; t < kMaxTokens; ++t) {
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      acc[t][r] = 0.0f;
    }
    if (t < T) {
#pragma unroll
      for (int c = 0; c < kCols; ++c) {
        const float4 xv =
            *reinterpret_cast<const float4*>(params.x + static_cast<int64_t>(t) * kHidden + col + c * kStride);
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
          float a = acc[t][r];
          a = fmaf(xv.x, wv[c][r].x, a);
          a = fmaf(xv.y, wv[c][r].y, a);
          a = fmaf(xv.z, wv[c][r].z, a);
          a = fmaf(xv.w, wv[c][r].w, a);
          acc[t][r] = a;
        }
      }
    }
  }

  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
#pragma unroll
  for (int t = 0; t < kMaxTokens; ++t) {
    if (t < T) {
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        float a = acc[t][r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          a += __shfl_xor_sync(0xffffffffu, a, off);
        }
        if (lane == 0) red[(warp * kMaxTokens + t) * kRows + r] = a;
      }
    }
  }
  __syncthreads();

  float* partial = params.partials + static_cast<int64_t>(split) * kMaxTokens * params.n;
  if (threadIdx.x < T * kRows) {
    const int t = threadIdx.x / kRows;
    const int r = threadIdx.x - t * kRows;
    float s = red[t * kRows + r];
#pragma unroll
    for (int wp = 1; wp < kWarps; ++wp) {
      s += red[(wp * kMaxTokens + t) * kRows + r];
    }
    partial[t * params.n + n0 + r] = s;
    __threadfence();  // only the threads that stored
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    const int prev = atomicAdd(params.counters + tile, 1);
    is_last = (prev == kSplitK - 1);
    if (is_last) params.counters[tile] = 0;
  }
  __syncthreads();
  if (!is_last) return;

  // The chunks in index order, whichever CTA comes last: the sum is deterministic.
  if (threadIdx.x < T * kRows) {
    __threadfence();
    const int t = threadIdx.x / kRows;
    const int r = threadIdx.x - t * kRows;
    const int64_t idx = static_cast<int64_t>(t) * params.n + n0 + r;
    float s = 0.0f;
#pragma unroll
    for (int sp = 0; sp < kSplitK; ++sp) {
      s += __ldcg(params.partials + static_cast<int64_t>(sp) * kMaxTokens * params.n + idx);
    }
    params.out[idx] = s;
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <int kMaxTokens, int kHidden, int kSplitK, int kRows, int kCols, bool kUsePDL>
struct MuseSparkRouterGemv {
  static_assert(kMaxTokens * kRows <= kHidden / kSplitK / (4 * kCols), "one thread per (token, row) in the reduction");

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
    const auto n = static_cast<int>(N.unwrap());
    RuntimeCheck(num_tokens >= 1 && num_tokens <= kMaxTokens, "num_tokens must be in [1, ", kMaxTokens, "]");
    RuntimeCheck(n % kRows == 0, "num_experts must be a multiple of ", kRows);
    const int64_t n_tiles = n / kRows;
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
        .n = n,
    };

    const dim3 grid(kSplitK, static_cast<unsigned>(n_tiles));
    LaunchKernel(grid, kHidden / kSplitK / (4 * kCols), device_.unwrap())
        .enable_pdl(kUsePDL)(
            muse_spark_router_gemv_kernel<kMaxTokens, kHidden, kSplitK, kRows, kCols, kUsePDL>, params);
  }
};

}  // namespace sglang
