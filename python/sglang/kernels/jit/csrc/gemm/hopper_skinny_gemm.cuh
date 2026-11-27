/**
 * \brief Small-M bf16 GEMM for decode / verify linears: out[M, N] = x[M, K] @ w[N, K]^T, 1 <= M <= 32.
 *
 * The checkpoint layout w[N, K] is kept; mma.sync m16n8k16 with swapped operands (16 weight rows on the M side, up
 * to 32 tokens as four n8 tiles). K is split over kWarpsK warps and gridDim.y CTAs, the fp32 partials summed in a
 * fixed order (warps, then splits, by the last CTA of a row group) and rounded once to bf16.
 *
 * The result is deterministic, and row t of the output depends only on x[t] and w (the K order and the reduction
 * order do not depend on M), so it is batch invariant. Products are exact and sums are fp32 (tensor-core fp32
 * accumulation), the precision class of cuBLAS's split-K kernels.
 *
 * workspace (only when gridDim.y > 1): fp32 partials [S, 32, N] followed by int32 counters [N / kRowsPerCta]; the
 * counters are zero on entry and reset by the CTA that consumes them, so the launch is graph-replayable.
 */

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

namespace skinny_gemm {

constexpr int kMaxTokens = 32;
constexpr int kBlockK = 64;

struct Params {
  const bf16_t* __restrict__ x;
  const bf16_t* __restrict__ w;
  bf16_t* __restrict__ out;
  float* __restrict__ partials;
  int* __restrict__ counters;
  int num_tokens;
  int n;
  int k;
};

__device__ __forceinline__ uint4 load_streaming(const bf16_t* p) {
  return __ldcs(reinterpret_cast<const uint4*>(p));
}

__device__ __forceinline__ uint4 load_cached(const bf16_t* p) {
  return __ldg(reinterpret_cast<const uint4*>(p));
}

__device__ __forceinline__ uint32_t word(const uint4 (&v)[2], int i) {
  const uint4& h = v[i >> 2];
  switch (i & 3) {
    case 0:
      return h.x;
    case 1:
      return h.y;
    case 2:
      return h.z;
    default:
      return h.w;
  }
}

__device__ __forceinline__ void mma_bf16_16816(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int kRowTiles, int kWarpsRow, int kWarpsK, int kTokenTiles, int kStages, bool kUsePDL>
__global__ void __launch_bounds__(kWarpsRow* kWarpsK * 32) hopper_skinny_gemm_kernel(const __grid_constant__ Params p) {
  constexpr int kRowsPerWarp = kRowTiles * 16;
  constexpr int kRowsPerCta = kWarpsRow * kRowsPerWarp;
  constexpr int kThreads = kWarpsRow * kWarpsK * 32;
  constexpr int kPitch = kRowsPerCta + 4;
  __shared__ float red[kWarpsK * kMaxTokens * kPitch];
  __shared__ int is_last;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int wr = warp % kWarpsRow;
  const int wk = warp / kWarpsRow;
  const int g = lane >> 2;
  const int q = lane & 3;
  const int M = p.num_tokens;
  const int N = p.n;
  const int K = p.k;
  const int splits = gridDim.y;
  const int k_warp = K / (splits * kWarpsK);
  const int num_blocks = k_warp / kBlockK;
  const int64_t k0 = static_cast<int64_t>(blockIdx.y * kWarpsK + wk) * k_warp + 8 * q;
  const int row0 = blockIdx.x * kRowsPerCta + wr * kRowsPerWarp;
  const bf16_t* w_row[kRowTiles][2];
#pragma unroll
  for (int t = 0; t < kRowTiles; ++t) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      w_row[t][h] = p.w + static_cast<int64_t>(row0 + 16 * t + 8 * h + g) * K + k0;
    }
  }
  uint4 wv[kStages][kRowTiles][2][2];
  uint4 xv[kStages][kTokenTiles][2];
  auto load_w = [&](uint4(&dst)[kRowTiles][2][2], int b) {
#pragma unroll
    for (int t = 0; t < kRowTiles; ++t) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        dst[t][h][0] = load_streaming(w_row[t][h] + b * kBlockK);
        dst[t][h][1] = load_streaming(w_row[t][h] + b * kBlockK + 32);
      }
    }
  };
  const int token_tiles = (M + 7) >> 3;
  auto load_x = [&](uint4(&dst)[kTokenTiles][2], int b) {
#pragma unroll
    for (int j = 0; j < kTokenTiles; ++j) {
      const int t = 8 * j + g;
      if (j < token_tiles) {
        if (t < M) {
          const bf16_t* src = p.x + static_cast<int64_t>(t) * K + k0 + b * kBlockK;
          dst[j][0] = load_cached(src);
          dst[j][1] = load_cached(src + 32);
        } else {
          dst[j][0] = dst[j][1] = make_uint4(0, 0, 0, 0);
        }
      }
    }
  };

#pragma unroll
  for (int s = 0; s < kStages; ++s) {
    if (s < num_blocks) load_w(wv[s], s);
  }
  device::PDLWaitPrimary<kUsePDL>();

#pragma unroll
  for (int s = 0; s < kStages; ++s) {
    if (s < num_blocks) load_x(xv[s], s);
  }
  float acc[kRowTiles][kTokenTiles][4];
#pragma unroll
  for (int t = 0; t < kRowTiles; ++t) {
#pragma unroll
    for (int j = 0; j < kTokenTiles; ++j) {
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[t][j][c] = 0.0f;
    }
  }
  for (int b0 = 0; b0 < num_blocks; b0 += kStages) {
#pragma unroll
    for (int s = 0; s < kStages; ++s) {
      if (b0 + s >= num_blocks) break;
#pragma unroll
      for (int step = 0; step < 4; ++step) {
#pragma unroll
        for (int t = 0; t < kRowTiles; ++t) {
          const uint32_t a0 = word(wv[s][t][0], 2 * step);
          const uint32_t a1 = word(wv[s][t][1], 2 * step);
          const uint32_t a2 = word(wv[s][t][0], 2 * step + 1);
          const uint32_t a3 = word(wv[s][t][1], 2 * step + 1);
#pragma unroll
          for (int j = 0; j < kTokenTiles; ++j) {
            if (j < token_tiles) {
              mma_bf16_16816(acc[t][j], a0, a1, a2, a3, word(xv[s][j], 2 * step), word(xv[s][j], 2 * step + 1));
            }
          }
        }
      }
      const int next = b0 + s + kStages;
      if (next < num_blocks) {
        load_w(wv[s], next);
        load_x(xv[s], next);
      }
    }
  }
  device::PDLTriggerSecondary<kUsePDL>();
  float* red_w = red + wk * kMaxTokens * kPitch;
  const int r_cta = wr * kRowsPerWarp;
#pragma unroll
  for (int t = 0; t < kRowTiles; ++t) {
#pragma unroll
    for (int j = 0; j < kTokenTiles; ++j) {
      if (j < token_tiles) {
        const int tok = 8 * j + 2 * q;
        const int r = r_cta + 16 * t + g;
        red_w[tok * kPitch + r] = acc[t][j][0];
        red_w[(tok + 1) * kPitch + r] = acc[t][j][1];
        red_w[tok * kPitch + r + 8] = acc[t][j][2];
        red_w[(tok + 1) * kPitch + r + 8] = acc[t][j][3];
      }
    }
  }
  __syncthreads();
  const int n0 = blockIdx.x * kRowsPerCta;
  const int count = M * kRowsPerCta;
  if (splits == 1) {
    for (int i = threadIdx.x; i < count; i += kThreads) {
      const int tok = i / kRowsPerCta;
      const int r = i % kRowsPerCta;
      float v = red[tok * kPitch + r];
#pragma unroll
      for (int u = 1; u < kWarpsK; ++u) v += red[(u * kMaxTokens + tok) * kPitch + r];
      p.out[static_cast<int64_t>(tok) * N + n0 + r] = __float2bfloat16_rn(v);
    }
    return;
  }
  constexpr int kVecRows = kRowsPerCta / 4;
  const int count4 = M * kVecRows;
  float4* partial = reinterpret_cast<float4*>(p.partials + static_cast<int64_t>(blockIdx.y) * kMaxTokens * N);
  for (int i = threadIdx.x; i < count4; i += kThreads) {
    const int tok = i / kVecRows;
    const int r = 4 * (i % kVecRows);
    float v[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      v[c] = red[tok * kPitch + r + c];
#pragma unroll
      for (int u = 1; u < kWarpsK; ++u) v[c] += red[(u * kMaxTokens + tok) * kPitch + r + c];
    }
    partial[(static_cast<int64_t>(tok) * N + n0 + r) / 4] = make_float4(v[0], v[1], v[2], v[3]);
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    const int prev = atomicAdd(p.counters + blockIdx.x, 1);
    is_last = (prev == splits - 1);
    if (is_last) p.counters[blockIdx.x] = 0;
  }
  __syncthreads();
  if (!is_last) return;
  __threadfence();
  const float4* parts = reinterpret_cast<const float4*>(p.partials);
  const int64_t split_stride = static_cast<int64_t>(kMaxTokens) * N / 4;
  for (int i = threadIdx.x; i < count4; i += kThreads) {
    const int tok = i / kVecRows;
    const int64_t idx = (static_cast<int64_t>(tok) * N + n0 + 4 * (i % kVecRows)) / 4;
    float4 v = __ldcg(parts + idx);
    constexpr int kChunk = 8;
    for (int s0 = 1; s0 < splits; s0 += kChunk) {
      float4 t[kChunk];
#pragma unroll
      for (int c = 0; c < kChunk; ++c) {
        if (s0 + c < splits) t[c] = __ldcg(parts + (s0 + c) * split_stride + idx);
      }
#pragma unroll
      for (int c = 0; c < kChunk; ++c) {
        if (s0 + c < splits) {
          v.x += t[c].x;
          v.y += t[c].y;
          v.z += t[c].z;
          v.w += t[c].w;
        }
      }
    }
    __nv_bfloat162* o = reinterpret_cast<__nv_bfloat162*>(p.out + idx * 4);
    o[0] = __floats2bfloat162_rn(v.x, v.y);
    o[1] = __floats2bfloat162_rn(v.z, v.w);
  }
}

}

template <int kRowTiles, int kWarpsRow, int kWarpsK, int kTokenTiles, int kStages, bool kUsePDL>
struct HopperSkinnyGemm {
  static constexpr int kRowsPerCta = kWarpsRow * kRowTiles * 16;
  static void
  run(const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView workspace,
      int64_t splits) {
    using namespace host;
    using skinny_gemm::kBlockK;
    using skinny_gemm::kMaxTokens;
    auto M = SymbolicSize{"num_tokens"};
    auto N = SymbolicSize{"n"};
    auto K = SymbolicSize{"k"};
    auto W = SymbolicSize{"workspace"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    TensorMatcher({M, K}).with_dtype<bf16_t>().with_device(device_).verify(x);
    TensorMatcher({N, K}).with_dtype<bf16_t>().with_device(device_).verify(w);
    TensorMatcher({M, N}).with_dtype<bf16_t>().with_device(device_).verify(out);
    TensorMatcher({W}).with_dtype<fp32_t>().with_device(device_).verify(workspace);
    const int64_t m = M.unwrap(), n = N.unwrap(), k = K.unwrap();
    RuntimeCheck(m >= 1 && m <= kMaxTokens);
    RuntimeCheck(n % kRowsPerCta == 0);
    RuntimeCheck(splits >= 1 && splits <= 65535);
    RuntimeCheck(m <= 8 * kTokenTiles);
    const int64_t per_split = splits * kWarpsK * kBlockK;
    RuntimeCheck(k % per_split == 0);
    RuntimeCheck(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0);
    const int64_t groups = n / kRowsPerCta;
    if (splits > 1) {
      RuntimeCheck(W.unwrap() >= splits * kMaxTokens * n + groups);
    }
    auto* ws = static_cast<float*>(workspace.data_ptr());
    const auto params = skinny_gemm::Params{
        .x = static_cast<const bf16_t*>(x.data_ptr()),
        .w = static_cast<const bf16_t*>(w.data_ptr()),
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .partials = ws,
        .counters = reinterpret_cast<int*>(ws + splits * kMaxTokens * n),
        .num_tokens = static_cast<int>(m),
        .n = static_cast<int>(n),
        .k = static_cast<int>(k),
    };
    const dim3 grid(static_cast<unsigned>(groups), static_cast<unsigned>(splits));
    LaunchKernel(grid, kWarpsRow * kWarpsK * 32, device_.unwrap())
        .enable_pdl(kUsePDL)(
            skinny_gemm::hopper_skinny_gemm_kernel<kRowTiles, kWarpsRow, kWarpsK, kTokenTiles, kStages, kUsePDL>, params);
  }
};

}
