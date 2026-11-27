/**
 * \brief Decode-sized TF32 router logits: out[T, N] = x[T, K] @ w[N, K]^T, T <= 8.
 *
 * The numerics of cuBLAS's TF32 GEMM (what F.linear runs for 2..8 fp32 rows when
 * TF32 matmuls are allowed): both operands rounded to TF32, products summed in
 * fp32. Only the summation order differs from cuBLAS.
 *
 * Grid (kSplit, N / 16) in clusters of kSplit CTAs along K. Each warp runs
 * mma.m16n8k8 over 16 experts x 8 tokens x K / (kSplit * kWarps); warps, then
 * CTAs (through distributed shared memory), are summed in a fixed order, so the
 * result is deterministic and needs no workspace or second launch.
 */

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cooperative_groups.h>
#include <cstdint>

namespace sglang {

struct RouterTf32Params {
  const float* __restrict__ x;
  const float* __restrict__ w;
  float* __restrict__ out;
  int num_tokens;
  int64_t x_stride;
  int64_t n;
};

namespace router_tf32 {

// Round to nearest even, as cuBLAS's TF32 kernels convert fp32 operands (cvt.rn.tf32 needs no newer PTX this way).
__device__ __forceinline__ uint32_t to_tf32(float v) {
  const uint32_t b = __float_as_uint(v);
  return (b + 0xFFFu + ((b >> 13) & 1u)) & ~0x1FFFu;
}

__device__ __forceinline__ float4 ld_stream(const float* p) {
  float4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ void
mma_tf32(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

}  // namespace router_tf32

template <int kHidden, int kSplit, int kWarps, bool kUsePDL>
__global__ void __launch_bounds__(kWarps * 32)
    muse_spark_router_tf32_kernel(const __grid_constant__ RouterTf32Params params) {
  using namespace device;
  using namespace router_tf32;
  constexpr int kMaxTokens = 8;
  constexpr int kTileN = 16;
  // A lane-quad covers 32 consecutive k per chunk: lane t holds k = 4t..4t+3 and 16+4t..16+4t+3,
  // so each of a row's two 64-byte halves is one coalesced load instruction.
  constexpr int kChunk = 32;
  constexpr int kWarpK = kHidden / (kSplit * kWarps);
  constexpr int kChunks = kWarpK / kChunk;
  static_assert(kHidden % (kSplit * kWarps * kChunk) == 0);
  static_assert(kTileN * kMaxTokens % kSplit == 0);

  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int g = lane / 4;  // expert row (and g + 8) of A, token column of B
  const int t = lane % 4;
  const int rank = blockIdx.x;  // == cluster rank: the cluster spans gridDim.x
  const int64_t k0 = static_cast<int64_t>(rank) * (kHidden / kSplit) + warp * kWarpK + 4 * t;
  const float* w0 = params.w + (static_cast<int64_t>(blockIdx.y) * kTileN + g) * kHidden + k0;
  const float* w1 = w0 + 8 * kHidden;

  // Every weight load is in flight before the producer wait.
  float4 wa[kChunks][2], wb[kChunks][2], xv[kChunks][2];
#pragma unroll
  for (int c = 0; c < kChunks; ++c) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      wa[c][h] = ld_stream(w0 + c * kChunk + 16 * h);
      wb[c][h] = ld_stream(w1 + c * kChunk + 16 * h);
    }
  }

  PDLWaitPrimary<kUsePDL>();

  const bool has_token = g < params.num_tokens;
  const float* xr = params.x + static_cast<int64_t>(g) * params.x_stride + k0;
#pragma unroll
  for (int c = 0; c < kChunks; ++c) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      xv[c][h] = has_token ? __ldg(reinterpret_cast<const float4*>(xr + c * kChunk + 16 * h))
                           : make_float4(0.f, 0.f, 0.f, 0.f);
    }
  }

  float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int c = 0; c < kChunks; ++c) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      // A's column t and B's row t carry the same k, likewise t + 4.
      mma_tf32(acc, to_tf32(wa[c][h].x), to_tf32(wb[c][h].x), to_tf32(wa[c][h].y),
               to_tf32(wb[c][h].y), to_tf32(xv[c][h].x), to_tf32(xv[c][h].y));
      mma_tf32(acc, to_tf32(wa[c][h].z), to_tf32(wb[c][h].z), to_tf32(wa[c][h].w),
               to_tf32(wb[c][h].w), to_tf32(xv[c][h].z), to_tf32(xv[c][h].w));
    }
  }

  // acc: (expert g, token 2t), (g, 2t + 1), (g + 8, 2t), (g + 8, 2t + 1).
  __shared__ __align__(16) float4 warp_part[kWarps][32];
  __shared__ __align__(16) float cta_sum[kTileN * kMaxTokens];  // [expert][token]
  warp_part[warp][lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
  __syncthreads();
  if (threadIdx.x < 32) {
    float4 s = warp_part[0][lane];
#pragma unroll
    for (int i = 1; i < kWarps; ++i) {
      const float4 o = warp_part[i][lane];
      s.x += o.x;
      s.y += o.y;
      s.z += o.z;
      s.w += o.w;
    }
    cta_sum[g * kMaxTokens + 2 * t] = s.x;
    cta_sum[g * kMaxTokens + 2 * t + 1] = s.y;
    cta_sum[(g + 8) * kMaxTokens + 2 * t] = s.z;
    cta_sum[(g + 8) * kMaxTokens + 2 * t + 1] = s.w;
  }

  auto cluster = cooperative_groups::this_cluster();
  cluster.sync();
  constexpr int kPerRank = kTileN * kMaxTokens / kSplit;
  if (threadIdx.x < kPerRank) {
    const int idx = rank * kPerRank + threadIdx.x;
    const int expert = idx / kMaxTokens;
    const int token = idx % kMaxTokens;
    float s = 0.f;
#pragma unroll
    for (int r = 0; r < kSplit; ++r) s += cluster.map_shared_rank(cta_sum, r)[idx];
    if (token < params.num_tokens) {
      params.out[static_cast<int64_t>(token) * params.n + blockIdx.y * kTileN + expert] = s;
    }
  }
  PDLTriggerSecondary<kUsePDL>();
  cluster.sync();  // peers may still be reading this CTA's cta_sum
}

template <int kHidden, int kSplit, int kWarps, bool kUsePDL>
struct MuseSparkRouterTf32 {
  static void
  run(const tvm::ffi::TensorView x, const tvm::ffi::TensorView w, const tvm::ffi::TensorView out) {
    using namespace host;

    auto T = SymbolicSize{"num_tokens"};
    auto XS = SymbolicSize{"x_stride"};
    auto K = SymbolicSize{"hidden_size"};
    K.set_value(kHidden);
    auto N = SymbolicSize{"num_experts"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();

    TensorMatcher({T, K}).with_strides({XS, 1}).with_dtype<fp32_t>().with_device(device_).verify(x);
    TensorMatcher({N, K}).with_dtype<fp32_t>().with_device(device_).verify(w);
    TensorMatcher({T, N}).with_dtype<fp32_t>().with_device(device_).verify(out);

    const auto num_tokens = static_cast<int>(T.unwrap());
    const auto n = N.unwrap();
    RuntimeCheck(num_tokens >= 1 && num_tokens <= 8, "num_tokens must be in [1, 8]");
    RuntimeCheck(n % 16 == 0, "num_experts must be a multiple of 16");
    RuntimeCheck(XS.unwrap() % 4 == 0, "x row stride must be a multiple of 4");

    const auto params = RouterTf32Params{
        .x = static_cast<const float*>(x.data_ptr()),
        .w = static_cast<const float*>(w.data_ptr()),
        .out = static_cast<float*>(out.data_ptr()),
        .num_tokens = num_tokens,
        .x_stride = XS.unwrap(),
        .n = n,
    };
    LaunchKernel(dim3(kSplit, static_cast<unsigned>(n / 16)), kWarps * 32, device_.unwrap())
        .config({.use_pdl = kUsePDL, .cluster_dim = dim3(kSplit, 1, 1)})(
            muse_spark_router_tf32_kernel<kHidden, kSplit, kWarps, kUsePDL>, params);
  }
};

}  // namespace sglang
