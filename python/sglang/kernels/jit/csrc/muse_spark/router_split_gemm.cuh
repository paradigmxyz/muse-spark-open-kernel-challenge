/**
 * \brief Split-BF16 router logits for MuseSpark decode: out[T, N] = x[T, K] @ hi[K, N] + x[T, K] @ lo[K, N].
 *
 * x:      [T, K] bf16, row-major, T <= 64 * m-groups (see the Python wrapper's buckets).
 * hi, lo: [K, N] bf16, row-major: the BF16 halves of the FP32 router weight (hi = w.bf16,
 *         lo = (w - hi).bf16) that the model's split-BF16 router keeps.
 * out:    [T, N] fp32.
 * workspace: int32 counters [kCounterSlots] (all zero between launches), then fp32
 *         partials [kSplits, T, N].
 *
 * Both halves multiply the same x fragment on BF16 tensor cores (mma.sync m16n8k16) into one
 * FP32 accumulator, so every logit is an FP32 sum of exact BF16 products, as in the two-GEMM
 * reference. A CTA owns kTileN experts x kMTiles * 16 tokens over one K slice. Its warps split
 * the k-steps when it has fewer m-tiles than warps and add their accumulators in warp order;
 * the last CTA of an output tile then sums the kSplits slice partials in split order. The
 * result is deterministic, needs no second launch, and the counters reset themselves, which
 * is what makes the launch graph-replayable.
 */

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

namespace router_split_gemm {

constexpr int kThreads = 128;
constexpr int kWarps = kThreads / 32;
constexpr int kChunkK = 64;  // K elements per pipeline stage
constexpr int kStaticSmemBytes = 48 * 1024;
constexpr int kStepsPerChunk = kChunkK / 16;
// Counter slots at the head of the workspace; one per output tile of the largest grid.
constexpr int kCounterSlots = 1024;

SGL_DEVICE uint32_t smem_u32(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

SGL_DEVICE void cp_async_16(uint32_t dst, const void* src, int src_bytes) {
  // src_bytes = 0 zero-fills the destination without reading src.
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}

SGL_DEVICE void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}

template <int kPending>
SGL_DEVICE void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(kPending));
}

SGL_DEVICE void ldmatrix_x4(uint32_t addr, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}

SGL_DEVICE void ldmatrix_x4_trans(uint32_t addr, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}

SGL_DEVICE void mma_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

/// Byte offset of 16-byte chunk `chunk` of row `row` in a tile of kChunks chunks per row.
/// The XOR swizzle puts any 8 consecutive rows of one chunk column in 8 distinct bank groups,
/// which is what an ldmatrix phase reads.
template <int kChunks>
SGL_DEVICE int swizzled_offset(int row, int chunk) {
  static_assert(kChunks == 2 || kChunks == 4 || kChunks == 8);
  return (row * kChunks + (chunk ^ ((row / (8 / kChunks)) % kChunks))) * 16;
}

struct Params {
  const bf16_t* __restrict__ x;
  const bf16_t* __restrict__ hi;
  const bf16_t* __restrict__ lo;
  float* __restrict__ out;
  float* __restrict__ partials;
  int* __restrict__ counters;
  int num_tokens;
  int n;
  int k;
};

template <int kMTiles, int kTileN, int kSplits, bool kUsePDL>
__global__ void __launch_bounds__(kThreads) kernel(const __grid_constant__ Params params) {
  using namespace device;
  constexpr int kTileM = kMTiles * 16;
  constexpr int kKGroups = kWarps / kMTiles;
  constexpr int kNTiles = kTileN / 8;
  constexpr int kXChunks = kChunkK / 8;
  constexpr int kWChunks = kTileN / 8;
  constexpr int kXStage = kTileM * kChunkK * 2;
  constexpr int kWStage = kChunkK * kTileN * 2;
  constexpr int kRedFloats = kKGroups > 1 ? (kKGroups - 1) * kTileM * kTileN : 1;
  // Three stages where they fit the static shared memory, else double buffering.
  constexpr int kStages = 3 * (kXStage + 2 * kWStage) + 4 * kRedFloats + 16 <= kStaticSmemBytes ? 3 : 2;
  static_assert(kWarps % kMTiles == 0 && kNTiles % 2 == 0);
  static_assert(kStepsPerChunk % kKGroups == 0);
  static_assert(kStages * (kXStage + 2 * kWStage) + 4 * kRedFloats + 16 <= kStaticSmemBytes);

  __shared__ __align__(128) uint8_t smem_x[kStages][kXStage];
  __shared__ __align__(128) uint8_t smem_hi[kStages][kWStage];
  __shared__ __align__(128) uint8_t smem_lo[kStages][kWStage];
  __shared__ float red[kRedFloats];
  __shared__ int is_last;

  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int n0 = blockIdx.x * kTileN;
  const int m0 = blockIdx.y * kTileM;
  const int split = blockIdx.z;
  const int T = params.num_tokens;
  const int k_slice = params.k / kSplits;
  const int k_begin = split * k_slice;
  const int num_chunks = k_slice / kChunkK;

  PDLWaitPrimary<kUsePDL>();

  const auto load_stage = [&](int stage, int chunk) {
    const int k0 = k_begin + chunk * kChunkK;
    for (int i = threadIdx.x; i < kTileM * kXChunks; i += kThreads) {
      const int row = i / kXChunks;
      const int c = i % kXChunks;
      const int t = m0 + row;
      const bool valid = t < T;
      const bf16_t* src = params.x + static_cast<int64_t>(valid ? t : 0) * params.k + k0 + c * 8;
      cp_async_16(smem_u32(smem_x[stage] + swizzled_offset<kXChunks>(row, c)), src, valid ? 16 : 0);
    }
    for (int i = threadIdx.x; i < kChunkK * kWChunks; i += kThreads) {
      const int row = i / kWChunks;
      const int c = i % kWChunks;
      const int64_t src = static_cast<int64_t>(k0 + row) * params.n + n0 + c * 8;
      const int dst = swizzled_offset<kWChunks>(row, c);
      cp_async_16(smem_u32(smem_hi[stage] + dst), params.hi + src, 16);
      cp_async_16(smem_u32(smem_lo[stage] + dst), params.lo + src, 16);
    }
  };

#pragma unroll
  for (int s = 0; s < kStages - 1; ++s) {
    if (s < num_chunks) load_stage(s, s);
    cp_async_commit();
  }

  const int mt = warp % kMTiles;
  const int kg = warp / kMTiles;
  // ldmatrix.x4 lane roles: matrix q = lane / 8 takes its row r = lane % 8.
  const int q = lane / 8;
  const int r = lane % 8;
  float acc[kNTiles][4] = {};

  for (int chunk = 0; chunk < num_chunks; ++chunk) {
    cp_async_wait<kStages - 2>();
    __syncthreads();
    const int next = chunk + kStages - 1;
    if (next < num_chunks) load_stage(next % kStages, next);
    cp_async_commit();

    const int stage = chunk % kStages;
#pragma unroll
    for (int ks = kg; ks < kStepsPerChunk; ks += kKGroups) {
      uint32_t a[4];
      {
        // a0..a3 = (rows 0-7 | 8-15) x (k 0-7 | 8-15) of the warp's 16-token tile.
        const int row = mt * 16 + r + 8 * (q & 1);
        ldmatrix_x4(smem_u32(smem_x[stage] + swizzled_offset<kXChunks>(row, ks * 2 + (q >> 1))), a);
      }
#pragma unroll
      for (int j = 0; j < kNTiles; j += 2) {
        // b0, b1 of expert tiles j and j + 1, transposed from the [k][n] weight tile.
        const int krow = ks * 16 + r + 8 * (q & 1);
        const int offset = swizzled_offset<kWChunks>(krow, j + (q >> 1));
        uint32_t bh[4], bl[4];
        ldmatrix_x4_trans(smem_u32(smem_hi[stage] + offset), bh);
        ldmatrix_x4_trans(smem_u32(smem_lo[stage] + offset), bl);
        mma_bf16(acc[j], a, bh[0], bh[1]);
        mma_bf16(acc[j], a, bl[0], bl[1]);
        mma_bf16(acc[j + 1], a, bh[2], bh[3]);
        mma_bf16(acc[j + 1], a, bl[2], bl[3]);
      }
    }
  }
  cp_async_wait<0>();

  // Accumulator element e of expert tile j: row lane / 4 (+ 8 for e >= 2), column 2 * (lane % 4) + e % 2.
  const auto tile_index = [&](int j, int e) {
    const int row = mt * 16 + lane / 4 + 8 * (e / 2);
    const int col = j * 8 + 2 * (lane % 4) + e % 2;
    return row * kTileN + col;
  };
  if constexpr (kKGroups > 1) {
    if (kg > 0) {
#pragma unroll
      for (int j = 0; j < kNTiles; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e)
          red[(kg - 1) * kTileM * kTileN + tile_index(j, e)] = acc[j][e];
    }
    __syncthreads();
    if (kg == 0) {
      // Fixed warp order keeps the result deterministic.
      for (int g = 1; g < kKGroups; ++g)
#pragma unroll
        for (int j = 0; j < kNTiles; ++j)
#pragma unroll
          for (int e = 0; e < 4; ++e)
            acc[j][e] += red[(g - 1) * kTileM * kTileN + tile_index(j, e)];
    }
  }

  float* partial = params.partials + static_cast<int64_t>(split) * T * params.n;
  if (kg == 0) {
#pragma unroll
    for (int j = 0; j < kNTiles; ++j) {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int t = m0 + mt * 16 + lane / 4 + 8 * half;
        if (t < T) {
          const int col = n0 + j * 8 + 2 * (lane % 4);
          *reinterpret_cast<float2*>(partial + static_cast<int64_t>(t) * params.n + col) =
              make_float2(acc[j][2 * half], acc[j][2 * half + 1]);
        }
      }
    }
  }

  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    int* counter = params.counters + blockIdx.y * gridDim.x + blockIdx.x;
    const int prev = atomicAdd(counter, 1);
    is_last = (prev == kSplits - 1);
    if (is_last) *counter = 0;
  }
  __syncthreads();
  if (!is_last) return;
  __threadfence();

  // Fixed split order keeps the result deterministic.
  for (int i = threadIdx.x; i < kTileM * kTileN; i += kThreads) {
    const int t = m0 + i / kTileN;
    if (t >= T) continue;
    const int64_t idx = static_cast<int64_t>(t) * params.n + n0 + i % kTileN;
    float s = __ldcg(params.partials + idx);
#pragma unroll
    for (int sp = 1; sp < kSplits; ++sp) {
      s += __ldcg(params.partials + static_cast<int64_t>(sp) * T * params.n + idx);
    }
    params.out[idx] = s;
  }

  PDLTriggerSecondary<kUsePDL>();
}

}  // namespace router_split_gemm

template <int kMTiles, int kTileN, int kSplits, bool kUsePDL>
struct MuseSparkRouterSplitGemm {
  static void
  run(const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView hi,
      const tvm::ffi::TensorView lo,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView workspace) {
    using namespace host;
    namespace rs = router_split_gemm;
    constexpr int kTileM = kMTiles * 16;

    auto T = SymbolicSize{"num_tokens"};
    auto K = SymbolicSize{"hidden_size"};
    auto N = SymbolicSize{"num_experts"};
    auto W = SymbolicSize{"workspace"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();

    TensorMatcher({T, K}).with_dtype<bf16_t>().with_device(device_).verify(x);
    TensorMatcher({K, N}).with_dtype<bf16_t>().with_device(device_).verify(hi);
    TensorMatcher({K, N}).with_dtype<bf16_t>().with_device(device_).verify(lo);
    TensorMatcher({T, N}).with_dtype<fp32_t>().with_device(device_).verify(out);
    TensorMatcher({W}).with_dtype<fp32_t>().with_device(device_).verify(workspace);

    const auto num_tokens = static_cast<int>(T.unwrap());
    const auto k = static_cast<int>(K.unwrap());
    const auto n = static_cast<int>(N.unwrap());
    RuntimeCheck(num_tokens >= 1, "num_tokens must be positive");
    RuntimeCheck(n % kTileN == 0, "num_experts must be a multiple of ", kTileN);
    RuntimeCheck(k % (kSplits * rs::kChunkK) == 0, "hidden_size must be a multiple of ", kSplits * rs::kChunkK);
    const int m_groups = (num_tokens + kTileM - 1) / kTileM;
    const int64_t tiles = static_cast<int64_t>(n / kTileN) * m_groups;
    RuntimeCheck(tiles <= rs::kCounterSlots, "too many output tiles: ", tiles);
    const int64_t partial_elems = static_cast<int64_t>(kSplits) * num_tokens * n;
    RuntimeCheck(
        W.unwrap() >= rs::kCounterSlots + partial_elems,
        "workspace too small: need ",
        rs::kCounterSlots + partial_elems,
        " floats");

    auto* ws = static_cast<float*>(workspace.data_ptr());
    const auto params = rs::Params{
        .x = static_cast<const bf16_t*>(x.data_ptr()),
        .hi = static_cast<const bf16_t*>(hi.data_ptr()),
        .lo = static_cast<const bf16_t*>(lo.data_ptr()),
        .out = static_cast<float*>(out.data_ptr()),
        .partials = ws + rs::kCounterSlots,
        .counters = reinterpret_cast<int*>(ws),
        .num_tokens = num_tokens,
        .n = n,
        .k = k,
    };

    const dim3 grid(static_cast<unsigned>(n / kTileN), static_cast<unsigned>(m_groups), kSplits);
    LaunchKernel(grid, rs::kThreads, device_.unwrap())
        .enable_pdl(kUsePDL)(rs::kernel<kMTiles, kTileN, kSplits, kUsePDL>, params);
  }
};

}  // namespace sglang
