/**
 * \brief Skinny fp32 router GEMM for MuseSpark v1.2 decode: out[T, N] = x[T, K] @ w[K, N].
 *
 * x:   [T, K] fp32 or bf16, T <= kMaxTokens.
 * w:   [K, N] fp32 row-major (checkpoint-native [hidden, experts]).
 * out: [T, N] fp32.
 * workspace: fp32 partials [kSplitK, kMaxTokens, N] followed by int32 counters [N / kNTile].
 *
 * tf32_mode rounds the operands before the FP32 FMA: 0 none; TF32 1 truncate, 2 nearest (ties away),
 * 3 nearest (ties to even); 4 x to BF16 and w to a BF16 hi + lo pair. Modes 1-3 match a TF32 cuBLAS
 * GEMM, mode 4 the BF16 split router (two BF16 GEMMs with FP32 accumulation).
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

namespace sglang {

struct RouterGemmParams {
  const void* __restrict__ x;
  const float* __restrict__ w;
  float* __restrict__ out;
  float* __restrict__ partials;
  int* __restrict__ counters;
  int num_tokens;
  int tf32_mode;
  int x_bf16;
  int64_t k;
  int64_t n;
  int early_trig;
};

__device__ __forceinline__ uint32_t router_bf16_rne_bits(uint32_t b) {
  return (b + 0x7FFFu + ((b >> 16) & 1u)) & 0xFFFF0000u;
}

// Operand rounding for x (is_weight false) and w. Modes 1-3 round both to TF32. Mode 4 is
__device__ __forceinline__ float router_operand_round(float v, int mode, bool is_weight) {
  uint32_t b = __float_as_uint(v);
  if (mode == 1) b &= 0xFFFFE000u;
  if (mode == 2) b = (b + 0x1000u) & 0xFFFFE000u;
  if (mode == 3) b = (b + 0xFFFu + ((b >> 13) & 1u)) & 0xFFFFE000u;
  if (mode == 4) {
    const uint32_t hi = router_bf16_rne_bits(b);
    if (!is_weight) return __uint_as_float(hi);
    const float lo = __uint_as_float(router_bf16_rne_bits(__float_as_uint(v - __uint_as_float(hi))));
    return __uint_as_float(hi) + lo;
  }
  return __uint_as_float(b);
}

template <int kMaxTokens, int kHidden, int kSplitK, int kNTile, int kThreads, bool kUsePDL>
__global__ void __launch_bounds__(kThreads, kMaxTokens > 8 ? 2 : 1)
    muse_spark_router_gemm_kernel(const __grid_constant__ RouterGemmParams params) {
  using namespace device;
  constexpr int kColGroups = kNTile / 4;
  constexpr int kPhases = kThreads / kColGroups;
  constexpr int kRows = kHidden / kSplitK;
  constexpr int kIters = kRows / kPhases;
  // Tokens per accumulation pass: 8 float4 accumulators keep 2 CTAs per SM (<= 128 registers).
  constexpr int kChunk = kMaxTokens < 8 ? kMaxTokens : 8;
  constexpr int kWarps = kThreads / 32;
  constexpr int kRedWarps = kWarps / 2;
  static_assert(kThreads % kColGroups == 0 && kRows % kPhases == 0 && kMaxTokens % kChunk == 0);
  static_assert(32 % kColGroups == 0 && kWarps % 2 == 0 && kChunk * kColGroups <= kThreads);

  const int split = blockIdx.x;
  const int n_tile = blockIdx.y;
  const int group = threadIdx.x % kColGroups;
  const int phase = threadIdx.x / kColGroups;
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int n = n_tile * kNTile + group * 4;
  const int64_t k0 = static_cast<int64_t>(split) * kRows;
  const int T = params.num_tokens;

  __shared__ __align__(16) float x_s[kMaxTokens * kRows];
  __shared__ __align__(16) float4 red[kRedWarps * kChunk * kColGroups];
  __shared__ int is_last;

  // All weight copies go out before the PDL wait, as cp.async: ptxas hoists griddepcontrol.wait
  extern __shared__ __align__(16) float4 w_ring[];  // [kIters][kThreads]
  const float* w_col = params.w + k0 * params.n + n;
#pragma unroll
  for (int i = 0; i < kIters; ++i) {
    const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(w_ring + i * kThreads + threadIdx.x));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst),
                 "l"(w_col + static_cast<int64_t>(phase + i * kPhases) * params.n));
  }
  asm volatile("cp.async.commit_group;\n" ::: "memory");

  PDLWaitPrimary<kUsePDL>();
  if constexpr (kUsePDL)
    asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %0, 0;\n @q griddepcontrol.launch_dependents;\n}\n" ::"r"(params.early_trig) : "memory");

  // x as 16-byte vectors (8 bf16 or 4 fp32): a scalar loop serializes T / 4 round trips.
  constexpr int kVecBf16 = kRows / 8, kVecF32 = kRows / 4;
  if (params.x_bf16) {
#pragma unroll 4
    for (int i = threadIdx.x; i < T * kVecBf16; i += kThreads) {
      const int t = i / kVecBf16, kk = (i - t * kVecBf16) * 8;
      const uint4 raw = *reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(params.x) + t * params.k + k0 + kk);
      const uint32_t u[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        x_s[t * kRows + kk + 2 * j] = router_operand_round(__uint_as_float(u[j] << 16), params.tf32_mode, false);
        x_s[t * kRows + kk + 2 * j + 1] = router_operand_round(__uint_as_float(u[j] & 0xFFFF0000u), params.tf32_mode, false);
      }
    }
  } else {
    for (int i = threadIdx.x; i < T * kVecF32; i += kThreads) {
      const int t = i / kVecF32, kk = (i - t * kVecF32) * 4;
      float4 v = *reinterpret_cast<const float4*>(static_cast<const float*>(params.x) + t * params.k + k0 + kk);
      v.x = router_operand_round(v.x, params.tf32_mode, false);
      v.y = router_operand_round(v.y, params.tf32_mode, false);
      v.z = router_operand_round(v.z, params.tf32_mode, false);
      v.w = router_operand_round(v.w, params.tf32_mode, false);
      *reinterpret_cast<float4*>(x_s + t * kRows + kk) = v;
    }
  }
  __syncthreads();

  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
  float4 wv[kIters];
#pragma unroll
  for (int i = 0; i < kIters; ++i)
    wv[i] = w_ring[i * kThreads + threadIdx.x];

  if (params.tf32_mode != 0) {
#pragma unroll
    for (int i = 0; i < kIters; ++i) {
      wv[i].x = router_operand_round(wv[i].x, params.tf32_mode, true);
      wv[i].y = router_operand_round(wv[i].y, params.tf32_mode, true);
      wv[i].z = router_operand_round(wv[i].z, params.tf32_mode, true);
      wv[i].w = router_operand_round(wv[i].w, params.tf32_mode, true);
    }
  }

  float* partial = params.partials + static_cast<int64_t>(split) * kMaxTokens * params.n;
#pragma unroll 1
  for (int c0 = 0; c0 < T; c0 += kChunk) {
    float4 acc[kChunk];
#pragma unroll
    for (int t = 0; t < kChunk; ++t)
      acc[t] = make_float4(0.f, 0.f, 0.f, 0.f);

#pragma unroll
    for (int i = 0; i < kIters; ++i) {
      const int kk = phase + i * kPhases;
#pragma unroll
      for (int t = 0; t < kChunk; ++t) {
        if (c0 + t < T) {
          const float xv = x_s[(c0 + t) * kRows + kk];
          acc[t].x = fmaf(xv, wv[i].x, acc[t].x);
          acc[t].y = fmaf(xv, wv[i].y, acc[t].y);
          acc[t].z = fmaf(xv, wv[i].z, acc[t].z);
          acc[t].w = fmaf(xv, wv[i].w, acc[t].w);
        }
      }
    }

    // Sum the phases inside each warp, then the warps through shared memory, in a fixed order.
#pragma unroll
    for (int t = 0; t < kChunk; ++t) {
#pragma unroll
      for (int off = kColGroups; off < 32; off *= 2) {
        acc[t].x += __shfl_xor_sync(0xFFFFFFFFu, acc[t].x, off);
        acc[t].y += __shfl_xor_sync(0xFFFFFFFFu, acc[t].y, off);
        acc[t].z += __shfl_xor_sync(0xFFFFFFFFu, acc[t].z, off);
        acc[t].w += __shfl_xor_sync(0xFFFFFFFFu, acc[t].w, off);
      }
    }
    if (warp >= kRedWarps && lane < kColGroups) {
#pragma unroll
      for (int t = 0; t < kChunk; ++t)
        if (c0 + t < T) red[((warp - kRedWarps) * kChunk + t) * kColGroups + group] = acc[t];
    }
    __syncthreads();
    if (warp < kRedWarps && lane < kColGroups) {
#pragma unroll
      for (int t = 0; t < kChunk; ++t) {
        if (c0 + t < T) {
          float4& r = red[(warp * kChunk + t) * kColGroups + group];
          const float4 o = r;
          r = make_float4(acc[t].x + o.x, acc[t].y + o.y, acc[t].z + o.z, acc[t].w + o.w);
        }
      }
    }
    __syncthreads();
    if (threadIdx.x < kChunk * kColGroups) {
      const int t = threadIdx.x / kColGroups;
      const int g = threadIdx.x % kColGroups;
      if (c0 + t < T) {
        float4 s = red[t * kColGroups + g];
#pragma unroll
        for (int w = 1; w < kRedWarps; ++w) {
          const float4 o = red[(w * kChunk + t) * kColGroups + g];
          s.x += o.x;
          s.y += o.y;
          s.z += o.z;
          s.w += o.w;
        }
        *reinterpret_cast<float4*>(partial + static_cast<int64_t>(c0 + t) * params.n + n_tile * kNTile + g * 4) = s;
      }
    }
    __syncthreads();  // red is reused by the next chunk
  }

  // One thread fences for the CTA (the barrier orders the other threads' stores before it).
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    const int prev = atomicAdd(params.counters + n_tile, 1);
    is_last = (prev == kSplitK - 1);
    if (is_last) {
      params.counters[n_tile] = 0;
      __threadfence();
    }
  }
  __syncthreads();
  if (!is_last) return;

  // Fixed summation order keeps the result deterministic; every split's load is in flight at once.
  constexpr int kVecTile = kNTile / 4;
  for (int i = threadIdx.x; i < T * kVecTile; i += kThreads) {
    const int t = i / kVecTile;
    const int c = (i - t * kVecTile) * 4;
    const int64_t idx = static_cast<int64_t>(t) * params.n + n_tile * kNTile + c;
    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int sp = 0; sp < kSplitK; ++sp) {
      const float4 v =
          __ldcg(reinterpret_cast<const float4*>(params.partials + static_cast<int64_t>(sp) * kMaxTokens * params.n + idx));
      s.x += v.x;
      s.y += v.y;
      s.z += v.z;
      s.w += v.w;
    }
    *reinterpret_cast<float4*>(params.out + idx) = s;
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <int kMaxTokens, int kHidden, int kSplitK, int kNTile, int kThreads, bool kUsePDL>
struct MuseSparkRouterGemm {
  static void
  run(const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView workspace,
      int64_t tf32_mode,
      int64_t early_trig) {
    using namespace host;

    auto T = SymbolicSize{"num_tokens"};
    auto K = SymbolicSize{"hidden_size"};
    K.set_value(kHidden);
    auto N = SymbolicSize{"num_experts"};
    auto W = SymbolicSize{"workspace"};
    auto device_ = SymbolicDevice{};
    auto x_dtype = SymbolicDType{};
    device_.set_options<kDLCUDA>();

    TensorMatcher({T, K}).with_dtype<fp32_t, bf16_t>(x_dtype).with_device(device_).verify(x);
    TensorMatcher({K, N}).with_dtype<fp32_t>().with_device(device_).verify(w);
    TensorMatcher({T, N}).with_dtype<fp32_t>().with_device(device_).verify(out);
    TensorMatcher({W}).with_dtype<fp32_t>().with_device(device_).verify(workspace);

    const auto num_tokens = static_cast<int>(T.unwrap());
    const auto k = K.unwrap();
    const auto n = N.unwrap();
    RuntimeCheck(num_tokens >= 1 && num_tokens <= kMaxTokens, "num_tokens must be in [1, ", kMaxTokens, "]");
    RuntimeCheck(n % kNTile == 0, "num_experts must be a multiple of ", kNTile);
    RuntimeCheck(tf32_mode >= 0 && tf32_mode <= 4, "tf32_mode must be in [0, 4]");
    const int64_t n_tiles = n / kNTile;
    const int64_t partial_elems = static_cast<int64_t>(kSplitK) * kMaxTokens * n;
    RuntimeCheck(
        W.unwrap() >= partial_elems + n_tiles, "workspace too small: need ", partial_elems + n_tiles, " floats");

    auto* ws = static_cast<float*>(workspace.data_ptr());
    const auto params = RouterGemmParams{
        .x = x.data_ptr(),
        .w = static_cast<const float*>(w.data_ptr()),
        .out = static_cast<float*>(out.data_ptr()),
        .partials = ws,
        .counters = reinterpret_cast<int*>(ws + partial_elems),
        .num_tokens = num_tokens,
        .tf32_mode = static_cast<int>(tf32_mode),
        .x_bf16 = x_dtype.is_type<bf16_t>() ? 1 : 0,
        .k = k,
        .n = n,
        .early_trig = static_cast<int>(early_trig),
    };

    const dim3 grid(kSplitK, static_cast<unsigned>(n_tiles));
    constexpr int kRingBytes = kHidden / kSplitK / (kThreads / (kNTile / 4)) * kThreads * 16;
    auto kernel = muse_spark_router_gemm_kernel<kMaxTokens, kHidden, kSplitK, kNTile, kThreads, kUsePDL>;
    RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kRingBytes));
    LaunchKernel(grid, kThreads, device_.unwrap(), kRingBytes).enable_pdl(kUsePDL)(kernel, params);
  }
};

}  // namespace sglang
