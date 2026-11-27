// Muse Spark MoE entry for verify batches of up to 8 rows on Hopper TP8, in one
// launch: this rank's pooler (pre-expert projection) columns and its 32 router
// experts, an all-gather of both, and the top-k routing.
//
// GEMMs follow small_m_gemm (a CTA: 16 weight rows x 1024 of K, weights loaded
// before griddepcontrol.wait; a cluster of 8 covers K, summed in a fixed order),
// so the pooler output is bit-identical to it. Router CTAs add the products of
// the BF16 hi and lo halves of the FP32 router. Rank 0 of a cluster multicasts
// its tile to every rank (Lamport: +0.0 = not arrived); the last cluster routes
// (the routing kernel's own code) and copies the gathered pooler output out.
#include <sgl_kernel/mbarrier.cuh>

#include <sgl_kernel/distributed/communicator.cuh>

#include "../gemm/hopper_small_m_gemm.cuh"
#include "norm_residual.cuh"
#include "routing.cuh"

namespace sglang::muse_pool_route {

using namespace device;
using small_m_gemm::load_after_wait;
using small_m_gemm::mma_bf16;

constexpr uint32_t kWorld = 8, kRows = 8, kHidden = 8192, kPool = 4096, kExperts = 256;
constexpr uint32_t kPoolSlice = kPool / kWorld, kExpertSlice = kExperts / kWorld;
constexpr uint32_t kWarps = 4, kThreads = kWarps * 32, kSplit = kHidden / 1024, kSteps = 8;
constexpr uint32_t kPoolTiles = kPoolSlice / 16, kRouterTiles = kExpertSlice / 16;
constexpr uint32_t kTiles = kPoolTiles + kRouterTiles + 1;  // + the gathering cluster
constexpr uint32_t kRouteCtas = kRows / kWarps;            // of the gathering cluster
// Push slot: [rows][512] bf16 pooler slice, then [rows][32] fp32 logits.
constexpr uint32_t kLogitOffset = kRows * kPoolSlice * 2;
constexpr uint32_t kPushBytes = kLogitOffset + kRows * kExpertSlice * 4;

struct Params {
  const bf16_t* x;         // [rows][8192]
  const bf16_t* pool_w;    // [512][8192]
  const bf16_t* router_w;  // [64][8192]: hi then lo rows of experts 16t..16t+15
  uint8_t* ws_local;
  uint8_t* ws_mc;
  uint32_t slot_bytes, rank;
  uint32_t* state;  // [0] launch generation, [32] exit count
  bf16_t* expert_input;
  uint32_t rows;
  muse_spark::RoutingParams routing;
};

// The other 7 K slices st.async their sums into rank 0 (one mbarrier).
struct ClusterSum {
  alignas(16) float incoming[kSplit][32][4];
  float partial[kWarps][32][4];
  alignas(8) uint64_t barrier;
};

SGL_DEVICE uint4 poll_and_clear(uint8_t* p, bool bf16) {
  auto missing = [bf16](uint32_t w) { return bf16 ? (w & 0xffffu) == 0 || (w >> 16) == 0 : w == 0; };
  uint4 v;
  do {
    ptx::ld_relaxed_16B(v, p, 0);
  } while (missing(v.x) || missing(v.y) || missing(v.z) || missing(v.w));
  *reinterpret_cast<uint4*>(p) = make_uint4(0, 0, 0, 0);
  return v;
}

SGL_DEVICE void load_tile(uint4 (&wa)[kSteps], uint4 (&wb)[kSteps], const bf16_t* w, uint32_t row0, uint32_t k0) {
  const bf16_t* pa = w + static_cast<size_t>(row0 + threadIdx.x % 32 / 4) * kHidden + k0;
#pragma unroll
  for (uint32_t s = 0; s < kSteps; ++s) {
    wa[s] = __ldcs(reinterpret_cast<const uint4*>(pa + s * 32));
    wb[s] = __ldcs(reinterpret_cast<const uint4*>(pa + 8 * kHidden + s * 32));
  }
}

SGL_DEVICE void tile_mma(float (&acc)[4], const uint4 (&wa)[kSteps], const uint4 (&wb)[kSteps], const uint4 (&xv)[kSteps]) {
#pragma unroll
  for (uint32_t s = 0; s < kSteps; ++s) {
    mma_bf16(acc, wa[s].x, wb[s].x, wa[s].y, wb[s].y, xv[s].x, xv[s].y);
    mma_bf16(acc, wa[s].z, wb[s].z, wa[s].w, wb[s].w, xv[s].z, xv[s].w);
  }
}

__global__ void __launch_bounds__(kThreads) pool_route_kernel(const __grid_constant__ Params p) {
  __shared__ ClusterSum cs;
  __shared__ float stage[kRows][16];
  __shared__ float logits[kRows][kExperts];
  __shared__ uint32_t gen_s;
  const uint32_t tile = blockIdx.x / kSplit, krank = blockIdx.x % kSplit;
  const uint32_t lane = threadIdx.x % 32, warp = threadIdx.x / 32, g = lane / 4, c = lane % 4;
  const uint32_t k0 = krank * 1024 + warp * 256 + c * 8;
  const bool is_pool = tile < kPoolTiles, is_router = !is_pool && tile < kPoolTiles + kRouterTiles;

  uint4 wa[kSteps], wb[kSteps], la[kSteps], lb[kSteps];
  if (is_pool || is_router) {
    if (threadIdx.x == 0) {
      ptx::mbar_init(&cs.barrier, 1);
      ptx::mbar_arrive_expect_tx(&cs.barrier, (kSplit - 1) * 32 * sizeof(float4));
      ptx::publish_cluster_barriers();
    }
    ptx::cluster_arrive_relaxed();
    const uint32_t row0 = is_pool ? tile * 16 : (tile - kPoolTiles) * 32;
    load_tile(wa, wb, is_pool ? p.pool_w : p.router_w, row0, k0);
    if (is_router) load_tile(la, lb, p.router_w, row0 + 16, k0);
  }
  PDLTriggerSecondary<true>();
  PDLWaitPrimary<true>();
  // Every earlier launch has finished, and no CTA of this one has exited yet.
  if (threadIdx.x == 0) gen_s = *reinterpret_cast<volatile uint32_t*>(p.state);
  __syncthreads();
  const uint32_t half = gen_s & 1, rows = p.rows;
  auto slot = [&](uint32_t src) { return p.ws_local + (half * kWorld + src) * p.slot_bytes; };

  if (is_pool || is_router) {
    uint4 xv[kSteps];
#pragma unroll
    for (uint32_t s = 0; s < kSteps; ++s) {
      xv[s] = g < rows ? load_after_wait(p.x + static_cast<size_t>(g) * kHidden + k0 + s * 32) : make_uint4(0, 0, 0, 0);
    }
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    tile_mma(acc, wa, wb, xv);
    if (is_router) {
      float lo[4] = {0.f, 0.f, 0.f, 0.f};
      tile_mma(lo, la, lb, xv);
#pragma unroll
      for (uint32_t i = 0; i < 4; ++i) acc[i] += lo[i];
    }
    // Warps in order, then K slices in order (small_m_gemm's order).
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) cs.partial[warp][lane][i] = acc[i];
    __syncthreads();
    float v[4];
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
      v[i] = cs.partial[0][lane][i];
#pragma unroll
      for (uint32_t q = 1; q < kWarps; ++q) v[i] += cs.partial[q][lane][i];
    }
    ptx::cluster_wait();  // every CTA of the cluster has initialized its barrier
    if (warp == 0 && krank != 0) ptx::st_async_remote4(&cs.incoming[krank][lane][0], v[0], v[1], v[2], v[3], &cs.barrier, 0);
    if (warp == 0 && krank == 0) {
      ptx::mbar_wait_parity_acquire_cluster(&cs.barrier);
      for (uint32_t r = 1; r < kSplit; ++r) {
#pragma unroll
        for (uint32_t i = 0; i < 4; ++i) v[i] += cs.incoming[r][lane][i];
      }
      // C fragment: weight rows g / g + 8 (output columns), tokens 2c / 2c + 1.
      stage[2 * c][g] = v[0];
      stage[2 * c + 1][g] = v[1];
      stage[2 * c][g + 8] = v[2];
      stage[2 * c + 1][g + 8] = v[3];
      __syncwarp();
      uint8_t* mc = p.ws_mc + (half * kWorld + p.rank) * p.slot_bytes;
      const uint32_t token = is_pool ? lane / 2 : lane / 4, part = is_pool ? lane % 2 : lane % 4;
      if (token < rows && (is_router || lane < 2 * kRows)) {
        uint32_t w[4];
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
          if (is_pool) {
            const auto pair = cast<bf16x2_t>(fp32x2_t{stage[token][part * 8 + 2 * j], stage[token][part * 8 + 2 * j + 1]});
            w[j] = *reinterpret_cast<const uint32_t*>(&pair);
            w[j] |= ((w[j] & 0xffffu) == 0 ? 0x8000u : 0) | ((w[j] >> 16) == 0 ? 0x80000000u : 0);
          } else {
            w[j] = __float_as_uint(stage[token][part * 4 + j]);
            w[j] = w[j] == 0 ? 0x80000000u : w[j];
          }
        }
        const uint32_t off = is_pool ? (token * kPoolSlice + tile * 16 + part * 8) * 2
                                     : kLogitOffset + (token * kExpertSlice + (tile - kPoolTiles) * 16 + part * 4) * 4;
        ptx::st_multimem_16B(make_uint4(w[0], w[1], w[2], w[3]), mc + off, 0);
      }
    }
  } else if (krank < kRouteCtas) {
    // Gather the logits and route, one warp per token.
    const uint32_t token = krank * kWarps + warp;
    if (token < rows) {
      for (uint32_t v = lane; v < kExperts / 4; v += 32) {
        const uint32_t src = v / (kExpertSlice / 4), j = v % (kExpertSlice / 4);
        const uint4 raw = poll_and_clear(slot(src) + kLogitOffset + (token * kExpertSlice + j * 4) * 4, false);
        *reinterpret_cast<uint4*>(&logits[token][v * 4]) = raw;
      }
      __syncwarp();
      muse_spark::RoutingParams rp = p.routing;
      rp.gating_output = &logits[0][0];
      rp.stride_gm = kExperts;
      muse_spark::route_token<muse_spark::RoutingTrait<8, kExperts / 32, 0, 1>, false>(rp, token);
    }
  } else {
    // The gathered pooler output, 512 columns per rank.
    for (uint32_t v = (krank - kRouteCtas) * kThreads + threadIdx.x; v < rows * kPool / 8; v += (kSplit - kRouteCtas) * kThreads) {
      const uint32_t token = v / (kPool / 8), col = (v % (kPool / 8)) * 8;
      const uint4 raw = poll_and_clear(slot(col / kPoolSlice) + (token * kPoolSlice + col % kPoolSlice) * 2, true);
      *reinterpret_cast<uint4*>(p.expert_input + token * kPool + col) = raw;
    }
  }
  // The last CTA to finish advances the generation (every CTA has read it).
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    if (atomicAdd(p.state + 32, 1u) + 1 == (gen_s + 1) * gridDim.x) atomicExch(p.state, gen_s + 1);
  }
}

}  // namespace sglang::muse_pool_route

namespace sglang {

struct MusePoolRoute {
  using TensorView = tvm::ffi::TensorView;

  static int64_t push_bytes() {
    return muse_pool_route::kPushBytes;
  }

  static void run(host::distributed::CommunicatorRef comm, TensorView state, TensorView x, TensorView pool_w,
                  TensorView router_w, TensorView bias, TensorView expert_input, TensorView topk_weights,
                  TensorView topk_ids, TensorView packed_topk_ids, double router_multiplier, double route_scale,
                  double division_eps) {
    using namespace muse_pool_route;
    const auto& push = comm.get()->get_push_obj();
    const auto rows = static_cast<uint32_t>(x.size(0));
    host::RuntimeCheck(push.world_size == kWorld && push.mc_workspace && push.slot_bytes >= kPushBytes, "pool_route: plane");
    host::RuntimeCheck(rows >= 1 && rows <= kRows && x.size(1) == kHidden && x.is_contiguous(), "pool_route: x");
    host::RuntimeCheck(pool_w.size(0) == kPoolSlice && router_w.size(0) == 2 * kExpertSlice, "pool_route: weights");
    Params p{static_cast<const bf16_t*>(x.data_ptr()), static_cast<const bf16_t*>(pool_w.data_ptr()),
             static_cast<const bf16_t*>(router_w.data_ptr()), push.workspaces[push.rank], push.mc_workspace,
             static_cast<uint32_t>(push.slot_bytes), push.rank, static_cast<uint32_t*>(state.data_ptr()),
             static_cast<bf16_t*>(expert_input.data_ptr()), rows};
    p.routing = muse_spark::RoutingParams{
        .bias = static_cast<const float*>(bias.data_ptr()),
        .topk_weights = static_cast<float*>(topk_weights.data_ptr()),
        .topk_ids = static_cast<int32_t*>(topk_ids.data_ptr()),
        .packed_topk_ids = static_cast<int32_t*>(packed_topk_ids.data_ptr()),
        .num_tokens = static_cast<int>(rows),
        .num_experts = static_cast<int>(kExperts),
        .stride_wm = topk_weights.stride(0),
        .stride_im = topk_ids.stride(0),
        .stride_pm = packed_topk_ids.stride(0),
        .router_output_multiplier = static_cast<float>(router_multiplier),
        .route_scale = static_cast<float>(route_scale),
        .division_eps = static_cast<float>(division_eps),
    };
    host::LaunchKernel(kTiles * kSplit, kThreads, x.device())
        .enable_pdl(true)
        .enable_cluster(dim3(kSplit, 1, 1))(pool_route_kernel, p);
  }
};

}  // namespace sglang
