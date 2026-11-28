// Decode / verify bf16 GEMM on sm90, out[M, N] = x[M, K] @ W[N, K]^T for M = 1..128: a CTA owns 128 weight rows for
// ALL tokens, so weights cross HBM and L2 once. The S CTAs of a cluster split K and sum FP32 partials over DSMEM
// in rank order, independent of M; so a row does not depend on the other rows. A gather of more than 128 rows
// runs 128-token tiles on grid z, each with its own clusters.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/mbarrier.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cooperative_groups.h>
#include <cuda.h>

#include <algorithm>
#include <cstdint>

#include "all_gather.cuh"
#include "mma.cuh"

namespace sglang::wide_gemm {

using namespace device::ptx;
using namespace muse_mma;

constexpr uint32_t kTileN = 128;      // weight rows per CTA: 64 per consumer warpgroup (wgmma m64)
constexpr uint32_t kBlockK = 64;      // one 128-B swizzle row of bf16
constexpr uint32_t kMaxTokens = 128;  // measured on H200: from ~176 tokens cuBLAS is faster
constexpr uint32_t kMaxSplits = 16;   // non-portable cluster limit
constexpr uint32_t kWBytes = kTileN * kBlockK * 2;
constexpr uint32_t kRingBytes = 192 * 1024;         // 11 stages at 8 tokens, 6 at 128
constexpr uint32_t kSmemBytes = kRingBytes + 1024;  // + slack to align the ring to the 1024-B swizzle atom
constexpr uint32_t kPitch = kTileN + 4;             // floats per partial row: 132 = 4 mod 32 spreads the lanes
constexpr uint32_t kThreads = 384;                  // warpgroup 0 loads, 1 and 2 multiply
static_assert(kMaxTokens * kPitch * 4 <= kRingBytes, "partials reuse the ring");

struct Params {
  CUtensorMap x_map;  // [M, K]: box 64 x tokens, rows >= M load as zeros
  CUtensorMap w_map;  // [N, K]: box 64 x 128 rows; kWT: [K, N], box 64 x 64
  bf16_t* out;        // [M, N]
  float* out_f32;     // FP32 rows instead of `out`
  uint32_t num_tokens;
  uint32_t n;
  uint32_t k_blocks;
  // kGatherN > 0: the rows go to every rank's push slots ([world][M][n]) for all_gather_kernel to read, not to `out`
  uint8_t* ws_mc;
  const device::distributed::Counter* counter;
  uint32_t half_bytes, rank;
  const uint8_t* prefetch;  // to L2 before griddepcontrol.wait: the next GEMM's weights
  uint32_t prefetch_bytes;
};

SGL_DEVICE uint32_t pack_marked(float lo, float hi) {
  const auto pair = __floats2bfloat162_rn(lo, hi);
  uint32_t bits = *reinterpret_cast<const uint32_t*>(&pair);
  // +0.0: the "not arrived" marker; -0.0 is numerically identical
  if ((bits & 0xffffu) == 0) bits |= 0x8000u;
  if ((bits >> 16) == 0) bits |= 0x80000000u;
  return bits;
}

SGL_DEVICE void tma_load(void* dst, const CUtensorMap* map, uint32_t k, uint32_t row, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::
          "r"(to_shared(dst)), "l"(map), "r"(k), "r"(row), "r"(to_shared(bar))
      : "memory");
}

// d[64 weight rows x N tokens] += A[64 rows x 16] * B[N tokens x 16]^T, K-major in shared memory (A: MN if kTransA).
template <uint32_t N, uint32_t kTransA = 0>
SGL_DEVICE void wgmma(float* d, uint64_t a, uint64_t b);
// Operands: N / 2 accumulators as %0.., then the two descriptors and the scale-d flag.
#define WIDE_WGMMA_T(N, T, D, A, B, P, ...) \
  template <> \
  SGL_DEVICE void wgmma<N, T>(float* d, uint64_t a, uint64_t b) { \
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %" #P ", 0;\nwgmma.mma_async.sync.aligned.m64n" #N \
                 "k16.f32.bf16.bf16 {" D "}, %" #A ", %" #B ", p, 1, 1, " #T ", 0;\n}\n" \
                 : __VA_ARGS__ \
                 : "l"(a), "l"(b), "r"(1)); \
  }
#define WIDE_WGMMA(N, ...) WIDE_WGMMA_T(N, 0, __VA_ARGS__) WIDE_WGMMA_T(N, 1, __VA_ARGS__)
WIDE_WGMMA(8, MMA_D4, 4, 5, 6, MMA_ACC4(0))
WIDE_WGMMA(16, MMA_D8, 8, 9, 10, MMA_ACC8(0))
WIDE_WGMMA(32, MMA_D16, 16, 17, 18, MMA_ACC16(0))
WIDE_WGMMA(64, MMA_D32, 32, 33, 34, MMA_ACC32(0))
WIDE_WGMMA(128, MMA_D64, 64, 65, 66, MMA_ACC64(0))

template <uint32_t kTokens, uint32_t kGatherN, bool kWT = false>
__global__ __launch_bounds__(kThreads, 1) void wide_gemm_kernel(const __grid_constant__ Params p) {
  constexpr uint32_t kStageBytes = kWBytes + kTokens * kBlockK * 2;
  constexpr uint32_t kStages = kRingBytes / kStageBytes;
  static_assert(kStageBytes % 1024 == 0, "stages keep the swizzle atom aligned");
  extern __shared__ uint8_t smem_raw[];
  __shared__ uint64_t full[kStages], empty[kStages];
  __shared__ uint32_t s_phase;
  uint8_t* ring = smem_raw + (1024 - to_shared(smem_raw) % 1024) % 1024;
  float* part = reinterpret_cast<float*>(ring);  // [token][kPitch], once the ring is drained

  auto cluster = cooperative_groups::this_cluster();
  const uint32_t rank = cluster.block_rank(), splits = cluster.num_blocks();
  const uint32_t kb0 = rank * p.k_blocks / splits, num_kb = (rank + 1) * p.k_blocks / splits - kb0;
  const uint32_t n0 = blockIdx.y * kTileN, m0 = blockIdx.z * kTokens;
  if (threadIdx.x == 0) {
    for (uint32_t s = 0; s < kStages; ++s) {
      mbar_init(&full[s], 1);
      mbar_init(&empty[s], 2);  // one arrival per consumer warpgroup
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    const auto load_w = [&](uint32_t s, uint32_t i) {
      uint8_t* dst = ring + s * kStageBytes;
      if constexpr (kWT) {  // one 64-row half per consumer warpgroup
        tma_load(dst, &p.w_map, n0, (kb0 + i) * kBlockK, &full[s]);
        tma_load(dst + kWBytes / 2, &p.w_map, n0 + 64, (kb0 + i) * kBlockK, &full[s]);
      } else {
        tma_load(dst, &p.w_map, (kb0 + i) * kBlockK, n0, &full[s]);
      }
    };
    const uint32_t first = std::min(num_kb, kStages);
    for (uint32_t i = 0; i < first; ++i) {  // weights never depend on the previous kernel
      mbar_arrive_expect_tx(&full[i], kStageBytes);
      load_w(i, i);
    }
    // This CTA's share of `prefetch`, while HBM idles until the primary ends; evict_last: other lines go first.
    const uint32_t share = p.prefetch_bytes / (gridDim.x * gridDim.y * gridDim.z) / 16 * 16;
    const uint8_t* pf = p.prefetch + ((blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) * share;
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
    for (uint32_t a = 0; a < share; a += 65536)
      asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;" ::"l"(pf + a),
                   "r"(std::min(share - a, 65536u)), "l"(policy)
                   : "memory");
    device::PDLWaitPrimary<true>();
    if constexpr (kGatherN > 0) s_phase = p.counter[0].get() & 1;  // before the trigger: the consumer flips it
    for (uint32_t i = 0; i < num_kb; ++i) {
      const uint32_t s = i % kStages;
      if (i >= first) {
        mbar_wait_parity(&empty[s], (i / kStages - 1) & 1);
        mbar_arrive_expect_tx(&full[s], kStageBytes);
        load_w(s, i);
      }
      tma_load(ring + s * kStageBytes + kWBytes, &p.x_map, (kb0 + i) * kBlockK, m0, &full[s]);
    }
    // A dependent may write x's memory before its own griddepcontrol.wait, so trigger once every x load landed.
    for (uint32_t i = num_kb - first; i < num_kb; ++i)
      mbar_wait_parity(&full[i % kStages], (i / kStages) & 1);
    device::PDLTriggerSecondary<true>();
  } else if (threadIdx.x >= 128) {
    const uint32_t warpgroup = threadIdx.x / 128 - 1, t = threadIdx.x % 128;
    // A gather of <= 32 tokens runs 512 K (8 k-blocks) per CTA as 4 chains of 128, summed in order: the rounding
    // of the mma.sync producer this replaced (4 warps x 128 K), bit for bit.
    constexpr uint32_t kChains = kGatherN > 0 && kTokens <= 32 ? 4 : 1;
    float acc[kChains][kTokens / 2] = {};
    const auto stage = [&](float* d, uint32_t i) {
      const uint32_t s = i % kStages;
      mbar_wait_parity(&full[s], (i / kStages) & 1);
      const uint64_t a = wgmma_smem_desc(to_shared(ring + s * kStageBytes + warpgroup * kWBytes / 2));
      const uint64_t b = wgmma_smem_desc(to_shared(ring + s * kStageBytes + kWBytes));
      if constexpr (kChains > 1) {  // pin the chain before the fence; else ptxas fences (serializes) every wgmma
#pragma unroll
        for (uint32_t j = 0; j < kTokens / 2; ++j) asm volatile("" : "+f"(d[j])::"memory");
      }
      wg_fence();
#pragma unroll
      for (uint32_t k = 0; k < kBlockK / 16; ++k)
        wgmma<kTokens, kWT>(d, a + (kWT ? 128 : 2) * k, b + 2 * k);  // +16 along K
      wg_commit();
      wg_wait<1>();  // the previous stage is read
      if (i > 0 && t == 0) mbar_arrive(&empty[(i - 1) % kStages]);
    };
    if constexpr (kChains > 1) {
#pragma unroll  // 8 k-blocks, 2 per chain
      for (uint32_t i = 0; i < 2 * kChains; ++i) stage(acc[i / 2], i);
    } else {
      for (uint32_t i = 0; i < num_kb; ++i) stage(acc[0], i);
    }
    wg_wait<0>();
#pragma unroll
    for (uint32_t c = 1; c < kChains; ++c) {
#pragma unroll
      for (uint32_t j = 0; j < kTokens / 2; ++j) acc[0][j] += acc[c][j];
    }
    asm volatile("bar.sync 1, 256;" ::: "memory");  // both warpgroups are done reading the ring
    // Fragment of wgmma m64nN: thread (warp w, lane 4g + q) holds weight rows 16w + g (d[4j], d[4j + 1]) and
    // 16w + g + 8 (d[4j + 2], d[4j + 3]) of tokens 8j + 2q and 8j + 2q + 1.
    const uint32_t row = 64 * warpgroup + t / 32 * 16 + t % 32 / 4, token = 2 * (t % 4);
#pragma unroll
    for (uint32_t j = 0; j < kTokens / 8; ++j) {
      float* dst = part + (8 * j + token) * kPitch + row;
      dst[0] = acc[0][4 * j];
      dst[kPitch] = acc[0][4 * j + 1];
      dst[8] = acc[0][4 * j + 2];
      dst[kPitch + 8] = acc[0][4 * j + 3];
    }
  }
  cluster.sync();  // every K split's partial is in its CTA's shared memory

  // CTA `rank` finishes tokens rank, rank + S, ..., summed in rank order.
  for (uint32_t e = threadIdx.x - 128; threadIdx.x >= 128; e += 256) {
    const uint32_t tile_token = rank + splits * (e / 32), token = m0 + tile_token, col = 4 * (e % 32);
    if (tile_token >= kTokens || token >= p.num_tokens) break;
    const float4* mine = reinterpret_cast<const float4*>(part + tile_token * kPitch + col);
    float4 v[kMaxSplits];  // every peer's load in flight before the first add
#pragma unroll
    for (uint32_t s = 0; s < kMaxSplits; ++s)
      if (s < splits) v[s] = *cluster.map_shared_rank(mine, s);
#pragma unroll
    for (uint32_t s = 1; s < kMaxSplits; ++s) {
      if (s < splits) v[0] = make_float4(v[0].x + v[s].x, v[0].y + v[s].y, v[0].z + v[s].z, v[0].w + v[s].w);
    }
    if constexpr (kGatherN > 0) {  // lane pairs join their 4 columns into one 16-B multicast store
      const uint32_t a = pack_marked(v[0].x, v[0].y), b = pack_marked(v[0].z, v[0].w);
      const uint4 q = make_uint4(a, b, __shfl_down_sync(~0u, a, 1), __shfl_down_sync(~0u, b, 1));
      const auto slots = reinterpret_cast<bf16_t*>(p.ws_mc + s_phase * p.half_bytes);
      if (e % 2 == 0) st_multimem_16B(q, slots + (p.rank * p.num_tokens + token) * p.n + n0 + col, 0);
    } else if (p.out_f32 != nullptr) {
      *reinterpret_cast<float4*>(p.out_f32 + static_cast<size_t>(token) * p.n + n0 + col) = v[0];
    } else {
      const bf16x2_t lo = __floats2bfloat162_rn(v[0].x, v[0].y), hi = __floats2bfloat162_rn(v[0].z, v[0].w);
      *reinterpret_cast<uint2*>(p.out + static_cast<size_t>(token) * p.n + n0 + col) =
          make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
    }
  }
  cluster.sync();  // keep this CTA's partial alive until every peer has read it
}

}  // namespace sglang::wide_gemm

namespace sglang {

// sm90 only, so PDL always.
struct MuseSparkWideGemm {
  static CUtensorMap make_map(const void* base, uint64_t k, uint64_t rows, uint32_t box_rows) {
    CUtensorMap map{};
    uint64_t dim[2] = {k, rows}, stride[1] = {k * 2};
    uint32_t box[2] = {wide_gemm::kBlockK, box_rows}, elem_stride[2] = {1, 1};
    host::RuntimeDeviceCheck(cuTensorMapEncodeTiled(
        &map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(base), dim, stride, box, elem_stride,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    return map;
  }

  // Tokens round up to a power of two from 8 to 128: the wgmma n and the x map's box. kGatherN: 0 for out = x @ W^T,
  // else the all-gather's N, which keeps each gather JIT module's kernels and one-time setup (a process-wide
  // static) apart: modules sharing them crash the second one's launch.
  template <uint32_t kGatherN, bool kWT = false, uint32_t kTokens = 8>
  static void launch(wide_gemm::Params params, const void* x, uint32_t splits, DLDevice device, uint32_t tiles = 1) {
    using namespace host;
    if constexpr (kTokens < wide_gemm::kMaxTokens) {
      if (params.num_tokens > kTokens * tiles)
        return launch<kGatherN, kWT, 2 * kTokens>(params, x, splits, device, tiles);
    }
    constexpr auto kernel = wide_gemm::wide_gemm_kernel<kTokens, kGatherN, kWT>;
    [[maybe_unused]] static const bool configured = [] {
      RuntimeDeviceCheck(
          cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, wide_gemm::kSmemBytes));
      RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
      return true;
    }();
    params.x_map = make_map(x, params.k_blocks * wide_gemm::kBlockK, params.num_tokens, kTokens);
    const dim3 grid(splits, params.n / wide_gemm::kTileN, div_ceil(params.num_tokens, kTokens));
    LaunchKernel(grid, wide_gemm::kThreads, device, wide_gemm::kSmemBytes)
        .config({.use_pdl = true, .cluster_dim = dim3(splits, 1, 1)})(kernel, params);
  }

  /// \brief out = x @ weight^T for 1..128 tokens; K is split over a cluster of `splits` CTAs per 128 weight rows.
  /// `weight_kn`: weight is [K, N]; out is bf16 or FP32.
  static void run(tvm::ffi::TensorView x, tvm::ffi::TensorView weight, tvm::ffi::TensorView out, int64_t splits,
                  bool weight_kn) {
    using namespace host;
    auto M = SymbolicSize{"num_tokens"};
    auto N = SymbolicSize{"n"};
    auto K = SymbolicSize{"k"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, K}).with_dtype<bf16_t>().with_device(device).verify(x);
    if (weight_kn) {
      TensorMatcher({K, N}).with_dtype<bf16_t>().with_device(device).verify(weight);
    } else {
      TensorMatcher({N, K}).with_dtype<bf16_t>().with_device(device).verify(weight);
    }
    TensorMatcher({M, N}).with_dtype<bf16_t, fp32_t>().with_device(device).verify(out);
    const bool f32 = is_type<fp32_t>(out.dtype());
    // The caller holds wide_gemm_supported: 1..128 tokens, N % 128 == 0, K % 64 == 0, 1..16 splits.
    const auto m = static_cast<uint32_t>(M.unwrap()), n = static_cast<uint32_t>(N.unwrap());
    const auto k = static_cast<uint32_t>(K.unwrap());
    const void* w = weight.data_ptr();
    const wide_gemm::Params params{
        .w_map = weight_kn ? make_map(w, n, k, 64) : make_map(w, k, n, wide_gemm::kTileN),
        .out = f32 ? nullptr : static_cast<bf16_t*>(out.data_ptr()),
        .out_f32 = f32 ? static_cast<float*>(out.data_ptr()) : nullptr,
        .num_tokens = m,
        .n = n,
        .k_blocks = k / wide_gemm::kBlockK,
    };
    if (weight_kn) return launch<0, true>(params, x.data_ptr(), static_cast<uint32_t>(splits), device.unwrap());
    launch<0>(params, x.data_ptr(), static_cast<uint32_t>(splits), device.unwrap());
  }
};

// gemm_ag for 1..256 rows: this rank's weight slice through the kGatherN kernel, then the consumer.
template <uint32_t N, uint32_t kWorld>
struct MuseSparkWideGemmAg : MuseSparkWideGemm {
  static void run(CommunicatorRef ref, tvm::ffi::TensorView x, tvm::ffi::TensorView w_slice,
                  std::optional<tvm::ffi::TensorView> out, int64_t splits, int64_t tiles,
                  std::optional<tvm::ffi::TensorView> prefetch) {
    using namespace host;
    const auto& push = ref.get()->get_push_obj();
    auto M = SymbolicSize{"num_tokens"};
    auto K = SymbolicSize{"k"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, K}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({N / kWorld, K}).with_dtype<bf16_t>().with_device(device).verify(w_slice);
    const auto m = static_cast<uint32_t>(M.unwrap()), k = static_cast<uint32_t>(K.unwrap());
    const wide_gemm::Params params{
        .w_map = make_map(w_slice.data_ptr(), k, N / kWorld, wide_gemm::kTileN),
        .num_tokens = m,
        .n = N / kWorld,
        .k_blocks = k / wide_gemm::kBlockK,
        .ws_mc = push.mc_workspace,
        .counter = push.counter,
        .half_bytes = static_cast<uint32_t>(push.slot_bytes * push.world_size),
        .rank = push.rank,
        .prefetch = prefetch ? static_cast<const uint8_t*>(prefetch->data_ptr()) : nullptr,
        .prefetch_bytes = prefetch ? static_cast<uint32_t>(prefetch->numel() * prefetch->dtype().bits / 8) : 0u,
    };
    RuntimeCheck(m > 32 || k == 512 * splits, "a gather of <= 32 tokens takes 512 K per CTA");
    launch<N>(params, x.data_ptr(), static_cast<uint32_t>(splits), device.unwrap(), static_cast<uint32_t>(tiles));
    if (!out) return;  // all_gather_norm_residual consumes
    TensorMatcher({M, N}).with_dtype<bf16_t>().with_device(device).verify(*out);
    // all_gather_kernel as a consumer only: the GEMM multicast-stored every slice with its markers.
    const muse_all_gather::Params<kWorld> gather{
        .ws_local = push.workspaces[push.rank],
        .counter = push.counter,
        .num_counters = push.num_blocks,
        .half_bytes = params.half_bytes,
        .out = static_cast<bf16_t*>(out->data_ptr()),
        .num_rows = m,
    };
    const auto num_vecs = m * N / muse_all_gather::kVec;
    const auto num_work_blocks = std::min(div_ceil(num_vecs, muse_all_gather::kBlock), push.num_blocks - 1);
    LaunchKernel(num_work_blocks + 1, muse_all_gather::kBlock, device.unwrap())
        .enable_pdl(true)(muse_all_gather::all_gather_kernel<N, kWorld, false, false, true>, gather);
  }
};

}  // namespace sglang
