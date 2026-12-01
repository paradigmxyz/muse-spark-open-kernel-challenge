/**
 * \brief Skinny fp32 router GEMM for MuseSpark v1.2 decode: out[T, N] = x[T, K] @ w[K, N].
 *
 * x:   [T, K] fp32, T <= kMaxTokens, 16-byte aligned.
 * w:   [K, N] fp32 row-major (checkpoint-native [hidden, experts]).
 * out: [T, N] fp32.
 * workspace: fp32 partials [kSplitK, kMaxTokens, N] followed by int32 counters [N / kNTile].
 *
 * The weight is read exactly once, spread over kSplitK x (N / kNTile) CTAs; the
 * last CTA to finish a column tile sums that tile's kSplitK partials in a fixed
 * order, so the result is deterministic and no second launch is needed. The
 * counters are self-resetting, which is what makes the launch graph-replayable.
 */

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda.h>

namespace sglang {

struct RouterGemmParams {
  const float* __restrict__ x;
  const float* __restrict__ w;
  float* __restrict__ out;
  float* __restrict__ partials;
  int* __restrict__ counters;
  int num_tokens;
  int64_t k;
  int64_t n;
};

template <int kMaxTokens, int kHidden, int kSplitK, int kNTile, int kThreads, bool kUsePDL>
__global__ void __launch_bounds__(kThreads)
    muse_spark_router_gemm_kernel(const __grid_constant__ RouterGemmParams params) {
  using namespace device;
  constexpr int kColGroups = kNTile / 4;
  constexpr int kPhases = kThreads / kColGroups;
  constexpr int kRows = kHidden / kSplitK;
  constexpr int kIters = kRows / kPhases;
  constexpr int kRedPhases = kPhases / 2;
  static_assert(kThreads % kColGroups == 0 && kRows % kPhases == 0 && kPhases % 2 == 0);

  const int split = blockIdx.x;
  const int n_tile = blockIdx.y;
  const int group = threadIdx.x % kColGroups;
  const int phase = threadIdx.x / kColGroups;
  const int n = n_tile * kNTile + group * 4;
  const int64_t k0 = static_cast<int64_t>(split) * kRows;
  const int T = params.num_tokens;

  __shared__ __align__(16) float x_s[kMaxTokens * kRows];
  __shared__ __align__(16) float4 red[kRedPhases * kMaxTokens * kColGroups];
  __shared__ int is_last;

  // All weight loads go out before the PDL wait; one load per iteration was 2x slower.
  float4 wv[kIters];
  const float* w_col = params.w + k0 * params.n + n;
#pragma unroll
  for (int i = 0; i < kIters; ++i) {
    wv[i] = __ldg(reinterpret_cast<const float4*>(w_col + static_cast<int64_t>(phase + i * kPhases) * params.n));
  }

  PDLWaitPrimary<kUsePDL>();

  // Stage x with cp.async: all copies in flight (one round trip), no registers used.
  constexpr int kRowVecs = kRows / 4;
  constexpr int kXCopies = (kMaxTokens * kRowVecs + kThreads - 1) / kThreads;
  static_assert(kRows % 4 == 0);
#pragma unroll
  for (int j = 0; j < kXCopies; ++j) {
    const int i = threadIdx.x + j * kThreads;
    if (i < T * kRowVecs) {
      const int t = i / kRowVecs;
      const int kk = (i - t * kRowVecs) * 4;
      const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(x_s + t * kRows + kk));
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(params.x + t * params.k + k0 + kk)
                   : "memory");
    }
  }
  asm volatile("cp.async.wait_all;\n" ::: "memory");
  __syncthreads();

  float4 acc[kMaxTokens];
#pragma unroll
  for (int t = 0; t < kMaxTokens; ++t)
    acc[t] = make_float4(0.f, 0.f, 0.f, 0.f);

#pragma unroll
  for (int i = 0; i < kIters; ++i) {
    const int kk = phase + i * kPhases;
#pragma unroll
    for (int t = 0; t < kMaxTokens; ++t) {
      if (t < T) {
        const float xv = x_s[t * kRows + kk];
        acc[t].x = fmaf(xv, wv[i].x, acc[t].x);
        acc[t].y = fmaf(xv, wv[i].y, acc[t].y);
        acc[t].z = fmaf(xv, wv[i].z, acc[t].z);
        acc[t].w = fmaf(xv, wv[i].w, acc[t].w);
      }
    }
  }

  if (phase >= kRedPhases) {
#pragma unroll
    for (int t = 0; t < kMaxTokens; ++t)
      if (t < T) red[((phase - kRedPhases) * kMaxTokens + t) * kColGroups + group] = acc[t];
  }
  __syncthreads();
  if (phase < kRedPhases) {
#pragma unroll
    for (int t = 0; t < kMaxTokens; ++t) {
      if (t < T) {
        const float4 o = red[(phase * kMaxTokens + t) * kColGroups + group];
        acc[t].x += o.x;
        acc[t].y += o.y;
        acc[t].z += o.z;
        acc[t].w += o.w;
        red[(phase * kMaxTokens + t) * kColGroups + group] = acc[t];
      }
    }
  }
  __syncthreads();

  float* partial = params.partials + static_cast<int64_t>(split) * kMaxTokens * params.n;
  if (phase == 0) {
#pragma unroll
    for (int t = 0; t < kMaxTokens; ++t) {
      if (t < T) {
        float4 s = red[t * kColGroups + group];
#pragma unroll
        for (int p = 1; p < kRedPhases; ++p) {
          const float4 o = red[(p * kMaxTokens + t) * kColGroups + group];
          s.x += o.x;
          s.y += o.y;
          s.z += o.z;
          s.w += o.w;
        }
        *reinterpret_cast<float4*>(partial + t * params.n + n) = s;
      }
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

  // Fixed summation order keeps the result deterministic; partials load before the sum.
  constexpr int kOutPasses = (kMaxTokens * kNTile + kThreads - 1) / kThreads;
#pragma unroll
  for (int j = 0; j < kOutPasses; ++j) {
    const int i = threadIdx.x + j * kThreads;
    if (i < T * kNTile) {
      const int t = i / kNTile;
      const int c = i - t * kNTile;
      const int64_t idx = static_cast<int64_t>(t) * params.n + n_tile * kNTile + c;
      float p[kSplitK];
#pragma unroll
      for (int sp = 0; sp < kSplitK; ++sp) {
        p[sp] = __ldcg(params.partials + static_cast<int64_t>(sp) * kMaxTokens * params.n + idx);
      }
      float s = 0.0f;
#pragma unroll
      for (int sp = 0; sp < kSplitK; ++sp) {
        s += p[sp];
      }
      params.out[idx] = s;
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

namespace router_sm90 {
#include "../gemm/sm90_mbarrier.cuh"
}  // namespace router_sm90

/// SM90 config (16, 32, 128): the sums of the kernel above, in its order, on 2 * kThreads threads. TMA loads the weight tile
/// and x slice (rows >= T zero); a warp holds phases p and p + kRedPhases of one token half (sums meet by shuffle);
/// the split CTAs of a column tile are a cluster, and CTA r sums the kOwn float4 outputs [r * kOwn, ...) (tokens x
/// column groups) that every split pushes to it by st.async.
template <int kMaxTokens, int kHidden, int kSplitK, int kNTile, int kThreads, bool kUsePDL>
__global__ void __launch_bounds__(2 * kThreads) muse_spark_router_gemm_sm90_kernel(
    const __grid_constant__ CUtensorMap w_map, const __grid_constant__ CUtensorMap x_map, float* out, int T, int n) {
  using namespace router_sm90;
  constexpr int kColGroups = kNTile / 4, kPhases = kThreads / kColGroups, kRows = kHidden / kSplitK;
  constexpr int kRedPhases = kPhases / 2, kOwn = kMaxTokens * kColGroups / kSplitK;
  static_assert(kMaxTokens == 8 && kColGroups == 8 && kRows % 256 == 0 && kSplitK * kOwn == kMaxTokens * kColGroups);
  extern __shared__ __align__(128) float w_s[];           // [kRows][kNTile]
  float* const x_s = w_s + kRows * kNTile;                // [kRows / 256][kMaxTokens][256]
  float4* const x_t = reinterpret_cast<float4*>(x_s + kMaxTokens * kRows);  // [kRows][2 token halves]
  float4* const red = x_t + 2 * kRows;                    // [kRedPhases][kMaxTokens][kColGroups]
  float4* const inbox = red + kRedPhases * kMaxTokens * kColGroups;  // [kSplitK][kOwn]
  const uint32_t bar = smem_u32(inbox + kSplitK * kOwn);  // loads; inbox at bar + 8
  const int split = blockIdx.x, n_tile = blockIdx.y, half = threadIdx.x & 1, group = threadIdx.x / 2 % kColGroups;
  const int phase = threadIdx.x / 32 + threadIdx.x / 16 % 2 * kRedPhases;
  const bool owns = split * kOwn / kColGroups < T;
  if (threadIdx.x == 0) {
    mbar_init(bar, 1), mbar_init(bar + 8, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(bar, (kNTile + kMaxTokens) * kRows * 4);
    auto load = [&](const float* dst, const CUtensorMap* map, int c0, int c1) {
      asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                   ::"r"(smem_u32(dst)), "l"(map), "r"(c0), "r"(c1), "r"(bar) : "memory");
    };
    for (int j = 0; j < kRows / 256; ++j) load(w_s + j * 256 * kNTile, &w_map, n_tile * kNTile, split * kRows + j * 256);
    device::PDLWaitPrimary<kUsePDL>();  // only x depends on the previous kernel
    for (int j = 0; j < kRows / 256; ++j) load(x_s + j * 256 * kMaxTokens, &x_map, split * kRows + j * 256, 0);
    if (owns) mbar_expect_tx(bar + 8, kSplitK * kOwn * 16);
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");  // peers may push to our inbox (fence above)
  mbar_wait(bar, 0);
  device::PDLTriggerSecondary<kUsePDL>();
  for (int kk = threadIdx.x; kk < kRows; kk += 2 * kThreads) {  // x by row: 4 tokens per 16-byte load below
    float v[kMaxTokens];
    for (int t = 0; t < kMaxTokens; ++t) v[t] = x_s[kk / 256 * 256 * kMaxTokens + t * 256 + kk % 256];
    x_t[kk * 2] = make_float4(v[0], v[1], v[2], v[3]), x_t[kk * 2 + 1] = make_float4(v[4], v[5], v[6], v[7]);
  }
  __syncthreads();
  auto add = [](float4& a, const float4& b) { a.x += b.x, a.y += b.y, a.z += b.z, a.w += b.w; };
  float4 acc[4] = {};
#pragma unroll
  for (int i = 0; i < kRows / kPhases; ++i) {
    const int kk = phase + i * kPhases;
    const float4 w = reinterpret_cast<const float4*>(w_s)[kk * kColGroups + group], x = x_t[kk * 2 + half];
    const float xs[4] = {x.x, x.y, x.z, x.w};
    for (int t = 0; t < 4; ++t) {
      acc[t].x = fmaf(xs[t], w.x, acc[t].x), acc[t].y = fmaf(xs[t], w.y, acc[t].y);
      acc[t].z = fmaf(xs[t], w.z, acc[t].z), acc[t].w = fmaf(xs[t], w.w, acc[t].w);
    }
  }
  for (int t = 0; t < 4; ++t) {  // phase p + phase p + kRedPhases, then phases in order
    add(acc[t], make_float4(__shfl_xor_sync(~0u, acc[t].x, 16), __shfl_xor_sync(~0u, acc[t].y, 16),
                            __shfl_xor_sync(~0u, acc[t].z, 16), __shfl_xor_sync(~0u, acc[t].w, 16)));
    if (phase < kRedPhases) red[(phase * kMaxTokens + half * 4 + t) * kColGroups + group] = acc[t];
  }
  __syncthreads();
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  for (int t = half * 4; phase == 0 && t < min(T, half * 4 + 4); ++t) {
    float4 s = red[t * kColGroups + group];
    for (int p = 1; p < kRedPhases; ++p) add(s, red[(p * kMaxTokens + t) * kColGroups + group]);
    const int f = t * kColGroups + group;
    uint32_t dst = smem_u32(inbox + split * kOwn + f % kOwn), rbar;
    asm volatile("mapa.shared::cluster.u32 %0, %0, %2;\nmapa.shared::cluster.u32 %1, %3, %2;"
                 : "+r"(dst), "=r"(rbar) : "r"(f / kOwn), "r"(bar + 8));
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                 ::"r"(dst), "f"(s.x), "f"(s.y), "f"(s.z), "f"(s.w), "r"(rbar) : "memory");
  }
  if (threadIdx.x >= kOwn || !owns) return;
  asm volatile("{\n.reg .pred p;\nW%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n@!p bra W%=;\n}"
               ::"r"(bar + 8) : "memory");
  float4 s = {};  // 0 + split 0 + split 1 + ..., as the kernel above
  for (int sp = 0; sp < kSplitK; ++sp) add(s, inbox[sp * kOwn + threadIdx.x]);
  const int f = split * kOwn + threadIdx.x;
  reinterpret_cast<float4*>(out + f / kColGroups * n + n_tile * kNTile)[f % kColGroups] = s;
}

template <int kMaxTokens, int kHidden, int kSplitK, int kNTile, int kThreads, bool kUsePDL>
struct MuseSparkRouterGemm {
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
    TensorMatcher({K, N}).with_dtype<fp32_t>().with_device(device_).verify(w);
    TensorMatcher({T, N}).with_dtype<fp32_t>().with_device(device_).verify(out);
    TensorMatcher({W}).with_dtype<fp32_t>().with_device(device_).verify(workspace);

    const auto num_tokens = static_cast<int>(T.unwrap());
    const auto k = K.unwrap();
    const auto n = N.unwrap();
    RuntimeCheck(num_tokens >= 1 && num_tokens <= kMaxTokens, "num_tokens must be in [1, ", kMaxTokens, "]");
    RuntimeCheck(n % kNTile == 0, "num_experts must be a multiple of ", kNTile);
    RuntimeCheck(
        reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && k % 4 == 0,
        "x must be 16-byte aligned with K a multiple of 4 (float4 staging)");
    const int64_t n_tiles = n / kNTile;
    if constexpr (kSplitK == 16 && kNTile == 32 && kThreads == 128) {  // the SM90 config: cluster kernel, no workspace
      constexpr auto kernel = muse_spark_router_gemm_sm90_kernel<kMaxTokens, kHidden, kSplitK, kNTile, kThreads, kUsePDL>;
      constexpr int kSmem = ((kNTile + 2 * kMaxTokens) * kHidden / kSplitK + (kThreads / kNTile * 2 + 1) * kMaxTokens * kNTile) * 4 + 16;
      runtime::init_per_device(device_.unwrap(), [] {
        runtime::set_max_dynamic_smem(kernel, kSmem);
        CHECK_CUDA(cudaFuncSetAttribute(reinterpret_cast<const void*>(kernel), cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
      });
      auto map = [](void* base, uint64_t cols, uint64_t rows, uint32_t box_cols, uint32_t box_rows) {
        CUtensorMap m{};  // fp32 [rows, cols], rows past `rows` zero-filled
        cuuint64_t dims[2] = {cols, rows}, strides[1] = {cols * 4};
        cuuint32_t box[2] = {box_cols, box_rows}, ones[2] = {1, 1};
        RuntimeCheck(cuTensorMapEncodeTiled(&m, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, base, dims, strides, box, ones,
                                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS,
                     "cuTensorMapEncodeTiled failed");
        return m;
      };
      LaunchKernel(dim3(kSplitK, n_tiles), 2 * kThreads, device_.unwrap(), kSmem)
          .config({.use_pdl = kUsePDL, .cluster_dim = dim3(kSplitK, 1, 1)})(
              kernel, map(w.data_ptr(), n, k, kNTile, 256), map(x.data_ptr(), k, num_tokens, 256, kMaxTokens),
              static_cast<float*>(out.data_ptr()), num_tokens, static_cast<int>(n));
      return;
    }
    const int64_t partial_elems = static_cast<int64_t>(kSplitK) * kMaxTokens * n;
    RuntimeCheck(
        W.unwrap() >= partial_elems + n_tiles, "workspace too small: need ", partial_elems + n_tiles, " floats");

    auto* ws = static_cast<float*>(workspace.data_ptr());
    const auto params = RouterGemmParams{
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
            muse_spark_router_gemm_kernel<kMaxTokens, kHidden, kSplitK, kNTile, kThreads, kUsePDL>, params);
  }
};

}  // namespace sglang
