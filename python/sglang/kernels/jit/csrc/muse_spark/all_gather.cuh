// bf16 all-gather of a [M, N / world] column slice into [M, N] (+ b) (+ c),
// through the CustomAllReduceV2 push workspace (same phase / Lamport protocol
// as all_reduce_1shot_push). Each rank multicast-stores its slice into every
// peer's workspace, then spins its full rows together. Any TP world size.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <sgl_kernel/distributed/communicator.cuh>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/stl.h>

#include <algorithm>
#include <cstdint>
#include <optional>

namespace sglang {

namespace muse_all_gather {

using device::distributed::Counter;

constexpr uint32_t kBlock = 128;
constexpr uint32_t kVec = 16 / sizeof(bf16_t);  // 8 bf16 (16B) per thread

template <uint32_t kWorld>
struct Params {
  uint8_t* ws_local;      // LOCAL VA of the push workspace base (poll + reset)
  uint8_t* ws_mc;         // multicast VA of the push workspace base (push)
  uint8_t* ws_peers[kWorld];
  Counter* counter;       // per-block phase counters
  uint32_t num_counters;  // PushPlane::num_blocks
  uint32_t half_bytes;    // world_size * slot_bytes
  uint32_t rank;
  const bf16_t* local;  // [M, N / world]
  const bf16_t* b;      // [M, N] or null
  const bf16_t* c;      // [M, N] or null
  bf16_t* out;          // [M, N]
  uint32_t num_rows;
};

// Slot layout inside a phase half: dense [world][M][N / world] bf16.
template <uint32_t N, uint32_t kWorld, bool kHasB, bool kHasC, bool kUsePDL>
__global__ __launch_bounds__(kBlock) void all_gather_kernel(const __grid_constant__ Params<kWorld> params) {
  using namespace device;
  using vec_t = AlignedVector<bf16x2_t, kVec / 2>;
  constexpr uint32_t kNLocal = N / kWorld;
  static_assert(N % kVec == 0 && kNLocal % kVec == 0, "a vector must never cross a rank block");
  const auto bx = blockIdx.x;
  const auto tx = threadIdx.x;
  const uint32_t tid = bx * kBlock + tx;
  PDLWaitPrimary<kUsePDL>();
  const uint32_t phase = params.counter[bx].get() & 1;
  const uint32_t half_off = phase * params.half_bytes;

  // the last block flips its own counter and every one past the grid
  if (const auto num_blocks = gridDim.x; bx == num_blocks - 1) {
    [[unlikely]];
    PDLTriggerSecondary<kUsePDL>();
    __syncthreads();
    for (uint32_t i = num_blocks - 1 + tx; i < params.num_counters; i += kBlock) {
      params.counter[i].set(phase ^ 1);
    }
    return void();
  }

  // Warp-coalesced (remote_peer, local_vec) push across all work CTAs; skip self-push, zero runtime div.
  const uint32_t stride_v = (gridDim.x - 1) * kBlock;
  const uint32_t stride = stride_v * kVec;
  const uint32_t num_local_vecs = (params.num_rows * kNLocal) / kVec;
  const uint32_t num_warps_tot = ((gridDim.x - 1) * kBlock) >> 5;
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31;
  const uint32_t num_vwarps = (num_local_vecs + 31) >> 5;
  const uint32_t total_wjobs = num_vwarps * (kWorld - 1);
  const uint32_t rank_base_bytes = half_off + params.rank * params.num_rows * kNLocal * sizeof(bf16_t);
  for (uint32_t wj = warp_id; wj < total_wjobs; wj += num_warps_tot) {
    const uint32_t vw = wj / (kWorld - 1);
    const uint32_t p_idx = wj - vw * (kWorld - 1);
    const uint32_t v = (vw << 5) + lane;
    if (v < num_local_vecs) {
      const uint32_t local_elem = v * kVec;
      uint4 raw = *reinterpret_cast<const uint4*>(params.local + local_elem);
      uint32_t* w = reinterpret_cast<uint32_t*>(&raw);
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        if ((w[j] & 0xffffu) == 0) w[j] |= 0x8000u;
        if ((w[j] >> 16) == 0) w[j] |= 0x80000000u;
      }
      const uint32_t p = (params.rank + 1 + p_idx) % kWorld;
      ptx::st_relaxed_16B(raw, params.ws_peers[p] + rank_base_bytes + local_elem * sizeof(bf16_t), 0);
    }
  }
  PDLTriggerSecondary<kUsePDL>();

  for (uint32_t elem = tid * kVec; elem < params.num_rows * N; elem += stride) {
    const auto row = elem / N;
    const auto col = elem % N;
    const uint32_t src_rank = col / kNLocal;
    const uint32_t local_col = col - src_rank * kNLocal;
    vec_t b_vec, c_vec;
    if constexpr (kHasB) b_vec.load(params.b + elem);
    if constexpr (kHasC) c_vec.load(params.c + elem);
    uint4 raw;
    if (src_rank == params.rank) {
      raw = *reinterpret_cast<const uint4*>(params.local + row * kNLocal + local_col);
    } else {
      const auto base = reinterpret_cast<bf16_t*>(params.ws_local + half_off);
      const auto src = base + (src_rank * params.num_rows + row) * kNLocal + local_col;
      do {
        ptx::ld_relaxed_16B(raw, src, 0);
      } while ((raw.x & 0xffffu) == 0 || (raw.x >> 16) == 0 || (raw.y & 0xffffu) == 0 || (raw.y >> 16) == 0 ||
               (raw.z & 0xffffu) == 0 || (raw.z >> 16) == 0 || (raw.w & 0xffffu) == 0 || (raw.w >> 16) == 0);
      AlignedVector<uint32_t, 4> zero;
      zero.fill(0);
      zero.store(src);
    }
    const auto& gathered = *reinterpret_cast<const vec_t*>(&raw);
    vec_t out_vec;
#pragma unroll
    for (uint32_t j = 0; j < kVec / 2; ++j) {
      using Trait = DTypeTrait<bf16x2_t>;
      out_vec[j] = gathered[j];
      if constexpr (kHasB) out_vec[j] = Trait::add(out_vec[j], b_vec[j]);
      if constexpr (kHasC) out_vec[j] = Trait::add(out_vec[j], c_vec[j]);
    }
    out_vec.store(params.out + elem);
  }
  __syncthreads();
  if (tx == 0) params.counter[bx].set(phase ^ 1);
}

}  // namespace muse_all_gather

using host::distributed::CommunicatorRef;

template <uint32_t N, uint32_t kWorld, bool kUsePDL>
struct MuseSparkAllGather {
  using TensorView = tvm::ffi::TensorView;
  static constexpr uint32_t kNLocal = N / kWorld;

  template <bool kHasB, bool kHasC>
  static constexpr auto kernel = muse_all_gather::all_gather_kernel<N, kWorld, kHasB, kHasC, kUsePDL>;

  static void
  run(CommunicatorRef ref, TensorView local, std::optional<TensorView> b, std::optional<TensorView> c, TensorView out) {
    using namespace host;
    const auto& push = ref.get()->get_push_obj();

    auto M = SymbolicSize{"num_tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, kNLocal}).with_dtype<bf16_t>().with_device(device).verify(local);
    if (b.has_value()) TensorMatcher({M, N}).with_dtype<bf16_t>().with_device(device).verify(b.value());
    if (c.has_value()) TensorMatcher({M, N}).with_dtype<bf16_t>().with_device(device).verify(c.value());
    TensorMatcher({M, N}).with_dtype<bf16_t>().with_device(device).verify(out);
    const auto num_tokens = static_cast<uint32_t>(M.unwrap());
    CHECK_HOST(num_tokens >= 1);
    CHECK_HOST(push.world_size == kWorld) << "the kernel is compiled for TP" << kWorld;
    CHECK_HOST(int64_t(num_tokens) * N * 2 <= push.slot_bytes)
        << "gathered rows exceed the push slot size " << push.slot_bytes;

    muse_all_gather::Params<kWorld> params{
        .ws_local = push.workspaces[push.rank],
        .ws_mc = push.mc_workspace,
        .ws_peers = {},
        .counter = push.counter,
        .num_counters = push.num_blocks,
        .half_bytes = static_cast<uint32_t>(push.slot_bytes * push.world_size),
        .rank = push.rank,
        .local = static_cast<const bf16_t*>(local.data_ptr()),
        .b = b.has_value() ? static_cast<const bf16_t*>(b.value().data_ptr()) : nullptr,
        .c = c.has_value() ? static_cast<const bf16_t*>(c.value().data_ptr()) : nullptr,
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .num_rows = num_tokens,
    };
    CHECK_HOST(kWorld <= push.workspaces.size());
    for (uint32_t p = 0; p < kWorld; ++p) params.ws_peers[p] = push.workspaces[p];
    const auto num_vecs = num_tokens * N / muse_all_gather::kVec;
    CHECK_HOST(push.num_blocks >= 2) << "gather needs a work block and a counter-update block";
    const auto num_work_blocks = std::min(host::div_ceil(num_vecs, muse_all_gather::kBlock), push.num_blocks - 1);
    const auto fn =
        b.has_value() ? (c.has_value() ? kernel<1, 1> : kernel<1, 0>) : (c.has_value() ? kernel<0, 1> : kernel<0, 0>);
    host::LaunchKernel(num_work_blocks + 1, muse_all_gather::kBlock, device.unwrap()).enable_pdl(kUsePDL)(fn, params);
  }
};


template <uint32_t kWorld>
struct AgNormPermParams {
  uint8_t* ws_local;
  uint8_t* ws_peers[kWorld];
  device::distributed::Counter* counter;
  uint32_t num_counters, half_bytes, rank, num_rows;
  const bf16_t* local;
  const bf16_t* weight;
  bf16_t* out;
  float eps;
};

template <uint32_t N, uint32_t kWorld, bool kUsePDL, bool kHasWeight>
__global__ void __launch_bounds__(512)
    all_gather_rmsnorm_permute_kernel(const __grid_constant__ AgNormPermParams<kWorld> params) {
  using namespace device;
  constexpr uint32_t kVec = 8, kNLocal = N / kWorld;
  const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, half = (lane >> 4) & 1, l16 = lane & 15;
  __shared__ float smem_red[16];
  __shared__ uint32_t perm_smem[16][2][16][5];
  PDLWaitPrimary<kUsePDL>();
  const uint32_t phase = params.counter[blockIdx.x].get() & 1;
  if (blockIdx.x == 0) {
    for (uint32_t i = gridDim.x + tid; i < params.num_counters; i += 512) params.counter[i].set(phase ^ 1);
  }
  const uint32_t half_off = phase * params.half_bytes;
  const uint32_t num_local_vecs = (params.num_rows * kNLocal) / kVec;
  const uint32_t num_warps_tot = gridDim.x * 16;
  const uint32_t gwarp = blockIdx.x * 16 + warp;
  const uint32_t total_wjobs = ((num_local_vecs + 31) >> 5) * (kWorld - 1);
  const uint32_t rank_base = half_off + params.rank * params.num_rows * kNLocal * sizeof(bf16_t);
  for (uint32_t wj = gwarp; wj < total_wjobs; wj += num_warps_tot) {
    const uint32_t vw = wj / (kWorld - 1), p_idx = wj - vw * (kWorld - 1), v = (vw << 5) + lane;
    if (v < num_local_vecs) {
      const uint32_t elem = v * kVec;
      uint4 raw = *reinterpret_cast<const uint4*>(params.local + elem);
      uint32_t* w = reinterpret_cast<uint32_t*>(&raw);
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        if ((w[j] & 0xffffu) == 0) w[j] |= 0x8000u;
        if ((w[j] >> 16) == 0) w[j] |= 0x80000000u;
      }
      const uint32_t p = (params.rank + 1 + p_idx) % kWorld;
      ptx::st_relaxed_16B(raw, params.ws_peers[p] + rank_base + elem * sizeof(bf16_t), 0);
    }
  }
  PDLTriggerSecondary<kUsePDL>();
  const uint32_t col = tid * kVec, sr = col / kNLocal, lc = col - sr * kNLocal;
  AlignedVector<bf16x2_t, 4> w_vec;
  if constexpr (kHasWeight) w_vec.load(params.weight, tid);
  const auto gathered = reinterpret_cast<bf16_t*>(params.ws_local + half_off);
  for (uint32_t row = blockIdx.x; row < params.num_rows; row += gridDim.x) {
    uint4 raw;
    if (sr == params.rank) {
      raw = *reinterpret_cast<const uint4*>(params.local + row * kNLocal + lc);
    } else {
      bf16_t* src = gathered + (sr * params.num_rows + row) * kNLocal + lc;
      do {
        ptx::ld_relaxed_16B(raw, src, 0);
      } while ((raw.x & 0xffffu) == 0 || (raw.x >> 16) == 0 || (raw.y & 0xffffu) == 0 || (raw.y >> 16) == 0 ||
               (raw.z & 0xffffu) == 0 || (raw.z >> 16) == 0 || (raw.w & 0xffffu) == 0 || (raw.w >> 16) == 0);
      AlignedVector<uint32_t, 4> zero;
      zero.fill(0);
      zero.store(src);
    }
    const auto& bv = *reinterpret_cast<const AlignedVector<bf16x2_t, 4>*>(&raw);
    fp32x2_t fv[4];
    float ss = 0.0f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      fv[q] = cast<fp32x2_t>(bv[q]);
      ss = fmaf(fv[q].x, fv[q].x, ss);
      ss = fmaf(fv[q].y, fv[q].y, ss);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) smem_red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
      float v = (lane < 16) ? smem_red[lane] : 0.0f;
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) smem_red[0] = rsqrtf(v * (1.0f / static_cast<float>(N)) + params.eps);
    }
    __syncthreads();
    const float rstd = smem_red[0];
    uint32_t p[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      fp32x2_t y = {fv[q].x * rstd, fv[q].y * rstd};
      if constexpr (kHasWeight) {
        const auto wf = cast<fp32x2_t>(w_vec[q]);
        y.x *= wf.x;
        y.y *= wf.y;
      }
      const bf16x2_t yb = cast<bf16x2_t>(y);
      p[q] = *reinterpret_cast<const uint32_t*>(&yb);
    }
    perm_smem[warp][half][l16][0] = p[0];
    perm_smem[warp][half][l16][1] = p[1];
    perm_smem[warp][half][l16][2] = p[2];
    perm_smem[warp][half][l16][3] = p[3];
    __syncwarp();
    const uint32_t b = l16 >> 2, d = l16 & 3;
    uint4 out_u4 = {
        perm_smem[warp][half][0 * 4 + b][d],
        perm_smem[warp][half][1 * 4 + b][d],
        perm_smem[warp][half][2 * 4 + b][d],
        perm_smem[warp][half][3 * 4 + b][d],
    };
    *reinterpret_cast<uint4*>(params.out + static_cast<int64_t>(row) * N + col) = out_u4;
  }
  __syncthreads();
  if (tid == 0) params.counter[blockIdx.x].set(phase ^ 1);
}

template <uint32_t N, uint32_t kWorld, bool kUsePDL, bool kHasWeight>
struct MuseSparkAllGatherRmsNormPermute {
  static void run(
      host::distributed::CommunicatorRef ref,
      const tvm::ffi::TensorView local,
      const tvm::ffi::Optional<tvm::ffi::TensorView> weight,
      const tvm::ffi::TensorView out,
      double eps) {
    const auto& push = ref.get()->get_push_obj();
    const auto num_rows = static_cast<uint32_t>(local.size(0));
    const uint32_t grid = std::min<uint32_t>(num_rows, push.num_blocks);
    AgNormPermParams<kWorld> params{
        push.workspaces[push.rank], {}, push.counter, push.num_blocks,
        static_cast<uint32_t>(push.slot_bytes * push.world_size), push.rank, num_rows,
        static_cast<const bf16_t*>(local.data_ptr()),
        weight.has_value() ? static_cast<const bf16_t*>(weight.value().data_ptr()) : nullptr,
        static_cast<bf16_t*>(out.data_ptr()), static_cast<float>(eps),
    };
    for (uint32_t p = 0; p < kWorld; ++p) params.ws_peers[p] = push.workspaces[p];
    host::LaunchKernel(grid, 512, local.device()).config({.use_pdl = kUsePDL})(
        all_gather_rmsnorm_permute_kernel<N, kWorld, kUsePDL, kHasWeight>, params);
  }
};

}  // namespace sglang
