/**
 * \brief Router logits for MuseSpark v1.2 in one pass: out[T, N] = x[T, K] @ w[N, K]^T.
 *
 * x:   [T, K] bf16 (the FFN input; the fp32 router reads exactly these values upcast),
 *      or fp32 with kSplitX (the router's own fp32 input, which is not rounded to bf16).
 * w:   [N, K] fp32, the checkpoint's router weight in its own layout.
 * out: [T, N] fp32.
 * workspace: fp32 partials [kSplitK, T, N]; its last floats hold int32 counters.
 *
 * Every weight is split in registers into kTerms bf16 terms (hi, mid, lo) whose
 * sum is the fp32 value exactly for kTerms = 3 (see split_pair), and each term
 * goes through a bf16 tensor-core MMA with fp32 accumulation. The bf16
 * activations are exact, so no bit of either operand is dropped before the
 * multiply, while the weight is read once, as fp32, at every token count.
 *
 * An fp32 x (kSplitX) is split the same way and every weight term meets every x
 * term, kTerms * kTerms MMAs, so again no operand bit is dropped. A tensor core
 * truncates its fp32 accumulation, so each hi * hi MMA, which carries nearly
 * all of the sum, starts from zero, and those sums, the warps' and the K
 * splits' are added by pairs with ordinary fp32 adds (round to nearest); the
 * smaller products share one accumulator. Against fp64 the logits are then
 * about as accurate as cuBLAS's fp32 GEMV and GEMM give them on typical data
 * (the sums are in another order, so not input by input).
 *
 * MMA rows are experts and columns are tokens: one m16n8k16 covers 16 experts
 * by 8 tokens. A CTA owns 16 experts, a kWarps * 128 slice of K and kTiles * 8
 * tokens; each warp takes 128 of that K. Sums are reduced across warps in
 * shared memory and across the kSplitK CTAs of a tile by the last one to
 * finish, in a fixed order, so the result is deterministic. The counters reset
 * themselves, which keeps the launch graph-replayable.
 */

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <type_traits>

namespace sglang {

struct RouterGemmParams {
  const void* __restrict__ x;
  const float* __restrict__ w;
  float* __restrict__ out;
  float* __restrict__ partials;
  int* __restrict__ counters;
  int num_tokens;
  int64_t n;
};

namespace router_gemm {

constexpr int kTileN = 16;  // experts per MMA (its M)
constexpr int kTileT = 8;  // tokens per MMA (its N)
constexpr int kStepK = 32;  // K per lane load step: two k16 MMAs
constexpr int kWarpK = 128;

// Splits (a, b) into kTerms packed bf16 pairs, each term the bf16 rounding of what the terms
// before it left. Three terms sum to a value v exactly for 2^-110 <= |v| < 0x1.ffp127 (and for 0):
// a smaller v loses its bits below bf16's 2^-133, a larger one's first term is Inf (NaN logits).
template <int kTerms>
SGL_DEVICE void split_pair(float a, float b, uint32_t (&parts)[kTerms]) {
#pragma unroll
  for (int i = 0; i < kTerms; ++i) {
    const bf16x2_t h = __floats2bfloat162_rn(a, b);
    parts[i] = *(const uint32_t*)(&h);
    if (i + 1 < kTerms) {
      a -= __low2float(h);
      b -= __high2float(h);
    }
  }
}

SGL_DEVICE void mma_bf16_16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <bool kPairwise, int n>
SGL_DEVICE float reduce_sum(float (&v)[n]) {
  if constexpr (kPairwise) {
#pragma unroll
    for (int level = 0; (1 << level) < n; ++level) {
#pragma unroll
      for (int i = 0; i + (1 << level) < n; i += 2 << level)
        v[i] += v[i + (1 << level)];
    }
    return v[0];
  } else {
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < n; ++i)
      sum += v[i];
    return sum;
  }
}

}  // namespace router_gemm

template <int kHidden, int kTiles, int kWarps, int kTerms, bool kSplitX, bool kUsePDL, bool kPark>
__global__ void __launch_bounds__(kWarps * 32)
    muse_spark_router_gemm_kernel(const __grid_constant__ RouterGemmParams params) {
  using namespace device;
  using namespace router_gemm;
  using x_t = std::conditional_t<kSplitX, float, bf16_t>;
  constexpr int kThreads = kWarps * 32;
  constexpr int kSteps = kWarpK / kStepK;
  constexpr int kLoads = kSplitX ? 2 : 1;  // 16-byte loads of x per lane and step
  constexpr int kHiMmas = kSplitX ? 2 * kSteps : 1;  // hi * hi MMAs per warp, each with its own sum
  constexpr int kChunk = kTiles * kTileT;
  constexpr int kSplitK = kHidden / (kWarps * kWarpK);
  static_assert(kHidden % (kWarps * kWarpK) == 0);
  // Steps whose x is loaded together.
  constexpr int kXSteps = !kPark ? 1 : kTiles * kLoads <= 4 ? kSteps : kSteps / 2;

  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int g = lane / 4;  // fragment row (expert) and column (token) group
  const int q = lane % 4;
  const int split = blockIdx.x;
  const int e0 = blockIdx.y * kTileN;
  const int t0 = blockIdx.z * kChunk;
  const int T = params.num_tokens;
  const int chunk_tokens = min(kChunk, T - t0);
  // A lane reads 8 consecutive k per step, so both operands permute the MMA's k alike: logical
  // k {2q, 2q+1, 2q+8, 2q+9} of a step's u-th k16 MMA is physical k 8q + 4u + {0, 1, 2, 3}.
  const int64_t k0 = int64_t(split) * (kWarps * kWarpK) + warp * kWarpK + q * 8;

  // The weight does not depend on the previous kernel: load all of it ahead of the PDL wait.
  extern __shared__ __align__(16) float4 w_park[];
  float4 wv[kSteps][4];
  const float* w_row0 = params.w + int64_t(e0 + g) * kHidden + k0;
  const float* w_row1 = w_row0 + 8 * kHidden;
#pragma unroll
  for (int s = 0; s < kSteps; ++s) {
    wv[s][0] = __ldg((const float4*)(w_row0 + s * kStepK));
    wv[s][1] = __ldg((const float4*)(w_row0 + s * kStepK + 4));
    wv[s][2] = __ldg((const float4*)(w_row1 + s * kStepK));
    wv[s][3] = __ldg((const float4*)(w_row1 + s * kStepK + 4));
  }
  if constexpr (kPark) {
#pragma unroll
    for (int i = 0; i < kSteps * 4; ++i)
      w_park[i * kThreads + threadIdx.x] = wv[i / 4][i % 4];
    __syncthreads();
  }

  PDLWaitPrimary<kUsePDL>();

  // Token columns past the last token point at the last token's row; their sums are dropped.
  const x_t* x_row[kTiles];
#pragma unroll
  for (int j = 0; j < kTiles; ++j) {
    const int t = min(t0 + j * kTileT + g, T - 1);
    x_row[j] = (const x_t*)(params.x) + int64_t(t) * kHidden + k0;
  }

  float acc[kTiles][4];
  float hi[kHiMmas][kTiles][4];
#pragma unroll
  for (int j = 0; j < kTiles; ++j) {
    acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
#pragma unroll
    for (int m = 0; m < kHiMmas; ++m)
      hi[m][j][0] = hi[m][j][1] = hi[m][j][2] = hi[m][j][3] = 0.0f;
  }

#pragma unroll
  for (int s0 = 0; s0 < kSteps; s0 += kXSteps) {
    uint4 xs[kXSteps][kTiles][kLoads];
#pragma unroll
    for (int ss = 0; ss < kXSteps; ++ss) {
#pragma unroll
      for (int j = 0; j < kTiles; ++j) {
        if (j * kTileT < chunk_tokens) {
#pragma unroll
          for (int v = 0; v < kLoads; ++v)  // the second load: the next 4 fp32
            xs[ss][j][v] = *(const uint4*)(x_row[j] + (s0 + ss) * kStepK + 4 * v);
        }
      }
    }
#pragma unroll
    for (int ss = 0; ss < kXSteps; ++ss) {
      const int s = s0 + ss;
      const auto& xv = xs[ss];
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const float4 r0 = kPark ? w_park[(s * 4 + u) * kThreads + threadIdx.x] : wv[s][u];
        const float4 r1 = kPark ? w_park[(s * 4 + 2 + u) * kThreads + threadIdx.x] : wv[s][2 + u];
        uint32_t p0[kTerms], p1[kTerms], p2[kTerms], p3[kTerms];
        split_pair<kTerms>(r0.x, r0.y, p0);
        split_pair<kTerms>(r1.x, r1.y, p1);
        split_pair<kTerms>(r0.z, r0.w, p2);
        split_pair<kTerms>(r1.z, r1.w, p3);
#pragma unroll
        for (int j = 0; j < kTiles; ++j) {
          if (j * kTileT < chunk_tokens) {
            if constexpr (kSplitX) {
              const uint4 f = xv[j][u];
              uint32_t b0[kTerms], b1[kTerms];
              split_pair<kTerms>(__uint_as_float(f.x), __uint_as_float(f.y), b0);
              split_pair<kTerms>(__uint_as_float(f.z), __uint_as_float(f.w), b1);
              // Weight term i times x term d - i is about 2^(-8 d) of the product: smallest
              // first, and hi * hi (d = 0) last, into registers of its own.
#pragma unroll
              for (int d = 2 * kTerms - 2; d >= 0; --d) {
#pragma unroll
                for (int i = 0; i < kTerms; ++i) {
                  if (d - i >= 0 && d - i < kTerms) {
                    const uint32_t a[4] = {p0[i], p1[i], p2[i], p3[i]};
                    mma_bf16_16816(d == 0 ? hi[2 * s + u][j] : acc[j], a, b0[d - i], b1[d - i]);
                  }
                }
              }
            } else {
              const uint32_t b0 = u == 0 ? xv[j][0].x : xv[j][0].z;
              const uint32_t b1 = u == 0 ? xv[j][0].y : xv[j][0].w;
              // Smallest term first.
#pragma unroll
              for (int i = kTerms - 1; i >= 0; --i) {
                const uint32_t a[4] = {p0[i], p1[i], p2[i], p3[i]};
                mma_bf16_16816(acc[j], a, b0, b1);
              }
            }
          }
        }
      }
    }
  }
  if constexpr (kSplitX) {
#pragma unroll
    for (int j = 0; j < kTiles; ++j) {
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        float v[kHiMmas];
#pragma unroll
        for (int m = 0; m < kHiMmas; ++m)
          v[m] = hi[m][j][c];
        acc[j][c] += reduce_sum<true, kHiMmas>(v);
      }
    }
  }

  __shared__ __align__(16) float red[kWarps][kTiles][32][4];
  __shared__ int is_last;
#pragma unroll
  for (int j = 0; j < kTiles; ++j) {
    if (j * kTileT < chunk_tokens)
      *(float4*)(red[warp][j][lane]) = make_float4(acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
  }
  __syncthreads();

  float* partial = params.partials + int64_t(split) * T * params.n;
  for (int i = threadIdx.x; i < chunk_tokens * kTileN; i += kThreads) {
    const int t = i / kTileN;  // token within the chunk
    const int e = i % kTileN;  // expert within the tile
    // The MMA's accumulator fragment keeps (expert e, token t) in lane l, element c.
    const int j = t / kTileT;
    const int l = 4 * (e % 8) + (t % kTileT) / 2;
    const int c = 2 * (e / 8) + t % 2;
    float v[kWarps];
#pragma unroll
    for (int w = 0; w < kWarps; ++w)
      v[w] = red[w][j][l][c];
    partial[int64_t(t0 + t) * params.n + e0 + e] = reduce_sum<kSplitX, kWarps>(v);
  }

  // Partials are published before the count: the CTA that counts last sums them and resets it.
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    int* counter = params.counters + blockIdx.z * gridDim.y + blockIdx.y;
    const int prev = atomicAdd(counter, 1);
    is_last = prev == kSplitK - 1;
    if (is_last) *counter = 0;
  }
  __syncthreads();
  if (!is_last) return;
  __threadfence();

  for (int i = threadIdx.x; i < chunk_tokens * kTileN; i += kThreads) {
    const int64_t idx = int64_t(t0 + i / kTileN) * params.n + e0 + i % kTileN;
    float v[kSplitK];
#pragma unroll
    for (int sp = 0; sp < kSplitK; ++sp)
      v[sp] = __ldcg(params.partials + int64_t(sp) * T * params.n + idx);
    params.out[idx] = reduce_sum<kSplitX, kSplitK>(v);
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <int kHidden, int kTiles, int kWarps, int kTerms, bool kSplitX, bool kUsePDL, bool kPark>
struct MuseSparkRouterGemm {
  static constexpr int kChunk = kTiles * router_gemm::kTileT;
  static constexpr int kSplitK = kHidden / (kWarps * router_gemm::kWarpK);
  static_assert(kUsePDL || !kPark);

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

    if constexpr (kSplitX) {
      TensorMatcher({T, K}).with_dtype<fp32_t>().with_device(device_).verify(x);
    } else {
      TensorMatcher({T, K}).with_dtype<bf16_t>().with_device(device_).verify(x);
    }
    TensorMatcher({N, K}).with_dtype<fp32_t>().with_device(device_).verify(w);
    TensorMatcher({T, N}).with_dtype<fp32_t>().with_device(device_).verify(out);
    TensorMatcher({W}).with_dtype<fp32_t>().with_device(device_).verify(workspace);

    const auto num_tokens = int64_t(T.unwrap());
    const auto n = int64_t(N.unwrap());
    RuntimeCheck(num_tokens >= 1, "num_tokens must be positive");
    RuntimeCheck(n % router_gemm::kTileN == 0, "num_experts must be a multiple of ", router_gemm::kTileN);
    const int64_t n_tiles = n / router_gemm::kTileN;
    const int64_t chunks = (num_tokens + kChunk - 1) / kChunk;
    const int64_t partial_elems = int64_t(kSplitK) * num_tokens * n;
    const int64_t workspace_elems = int64_t(W.unwrap());
    RuntimeCheck(
        workspace_elems >= partial_elems + chunks * n_tiles,
        "workspace too small: need ",
        partial_elems + chunks * n_tiles,
        " floats");

    auto* ws = (float*)(workspace.data_ptr());
    const auto params = RouterGemmParams{
        .x = x.data_ptr(),
        .w = (const float*)(w.data_ptr()),
        .out = (float*)(out.data_ptr()),
        .partials = ws,
        .counters = (int*)(ws + workspace_elems - chunks * n_tiles),
        .num_tokens = int(num_tokens),
        .n = n,
    };

    const dim3 grid(kSplitK, (unsigned)(n_tiles), (unsigned)(chunks));
    constexpr auto kernel = muse_spark_router_gemm_kernel<kHidden, kTiles, kWarps, kTerms, kSplitX, kUsePDL, kPark>;
    // The parked weight: 16 loads of 16 bytes per thread.
    constexpr std::size_t kParkBytes = kPark ? (router_gemm::kWarpK / router_gemm::kStepK) * 4 * kWarps * 32 * 16 : 0;
    if (kParkBytes > 0) runtime::set_max_dynamic_smem_per_device<kernel>(device_.unwrap(), kParkBytes);
    LaunchKernel(grid, kWarps * 32, device_.unwrap(), kParkBytes).enable_pdl(kUsePDL)(kernel, params);
  }
};

}  // namespace sglang
