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

constexpr uint32_t kVec = 16 / sizeof(bf16_t);  // 8 bf16 (16B) per thread
// Small gathers are latency bound: 128 threads, one vector each. Large ones
// (once small blocks would loop kLargeMinIters times) keep more bytes in
// flight: on 4 x H200, 1024 x 2 reaches ~295 GB/s NVLink ingress, 128 x 1 ~200.
constexpr uint32_t kSmallBlock = 128;
constexpr uint32_t kLargeBlock = 1024;
constexpr uint32_t kLargeUnroll = 2;
constexpr uint32_t kLargeMinIters = 4;

template <uint32_t kWorld>
struct Params {
  uint8_t* ws_local;      // LOCAL VA of the push workspace base (poll + reset)
  uint8_t* ws_mc;         // multicast VA of the push workspace base (push)
  uint8_t* peer[kWorld];  // every rank's push workspace base (unicast push)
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

SGL_DEVICE bool arrived(const uint4& raw) {
  return (raw.x & 0xffffu) != 0 && (raw.x >> 16) != 0 && (raw.y & 0xffffu) != 0 && (raw.y >> 16) != 0 &&
         (raw.z & 0xffffu) != 0 && (raw.z >> 16) != 0 && (raw.w & 0xffffu) != 0 && (raw.w >> 16) != 0;
}

// Slot layout inside a phase half: dense [world][M][N / world] bf16.
// kMulticast: one multimem store reaches every rank. Otherwise each rank
// unicasts its slice to the peers and reads its own columns from `local`.
template <
    uint32_t N,
    uint32_t kWorld,
    uint32_t kBlock,
    uint32_t kUnroll,
    bool kMulticast,
    bool kHasB,
    bool kHasC,
    bool kUsePDL>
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

  // Bound the grid to the existing AR counters; larger batches use a stride.
  const uint32_t stride = (gridDim.x - 1) * kBlock * kVec;
  const uint32_t num_local = params.num_rows * kNLocal;
  const uint32_t push_base = half_off + params.rank * num_local * sizeof(bf16_t);
  for (uint32_t first = tid * kVec; first < num_local; first += stride * kUnroll) {
    uint4 raw[kUnroll];
#pragma unroll
    for (uint32_t u = 0; u < kUnroll; ++u) {
      const uint32_t local_elem = first + u * stride;
      if (local_elem < num_local) raw[u] = *reinterpret_cast<const uint4*>(params.local + local_elem);
    }
#pragma unroll
    for (uint32_t u = 0; u < kUnroll; ++u) {
      const uint32_t local_elem = first + u * stride;
      if (local_elem >= num_local) continue;
      // +0.0 is the "not arrived" marker; -0.0 is numerically identical
      uint32_t* w = reinterpret_cast<uint32_t*>(&raw[u]);
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        if ((w[j] & 0xffffu) == 0) w[j] |= 0x8000u;
        if ((w[j] >> 16) == 0) w[j] |= 0x80000000u;
      }
      const uint32_t byte_off = push_base + local_elem * sizeof(bf16_t);
      if constexpr (kMulticast) {
        ptx::st_multimem_16B(raw[u], params.ws_mc + byte_off, 0);
      } else {
#pragma unroll
        for (uint32_t i = 1; i < kWorld; ++i) {
          const uint32_t peer = (params.rank + i) % kWorld;
          ptx::st_global_16B(raw[u], params.peer[peer] + byte_off, 0);
        }
      }
    }
  }
  PDLTriggerSecondary<kUsePDL>();

  // Every producer finishes its local pushes before polling output vectors.
  const auto base = reinterpret_cast<bf16_t*>(params.ws_local + half_off);
  const uint32_t num_elems = params.num_rows * N;
  for (uint32_t first = tid * kVec; first < num_elems; first += stride * kUnroll) {
    bf16_t* src[kUnroll];
    uint4 raw[kUnroll];
    bool pending[kUnroll];
    bool own[kUnroll];
#pragma unroll
    for (uint32_t u = 0; u < kUnroll; ++u) {
      const uint32_t elem = first + u * stride;
      pending[u] = elem < num_elems;
      const auto row = elem / N;
      const auto col = elem % N;
      own[u] = !kMulticast && col / kNLocal == params.rank;
      if (own[u]) {
        src[u] = const_cast<bf16_t*>(params.local) + row * kNLocal + col % kNLocal;
      } else {
        src[u] = base + ((col / kNLocal) * params.num_rows + row) * kNLocal + col % kNLocal;
      }
    }
    bool any_pending;
    do {
      // Issue every outstanding poll before testing any of them.
#pragma unroll
      for (uint32_t u = 0; u < kUnroll; ++u) {
        if (pending[u]) {
          if (own[u]) {
            raw[u] = *reinterpret_cast<const uint4*>(src[u]);
          } else {
            ptx::ld_relaxed_16B(raw[u], src[u], 0);
          }
        }
      }
      any_pending = false;
#pragma unroll
      for (uint32_t u = 0; u < kUnroll; ++u) {
        if (pending[u] && (own[u] || arrived(raw[u]))) {
          const uint32_t elem = first + u * stride;
          vec_t b_vec, c_vec;
          if constexpr (kHasB) b_vec.load(params.b + elem);
          if constexpr (kHasC) c_vec.load(params.c + elem);
          const auto& gathered = *reinterpret_cast<const vec_t*>(&raw[u]);
          vec_t out_vec;
#pragma unroll
          for (uint32_t j = 0; j < kVec / 2; ++j) {
            using Trait = DTypeTrait<bf16x2_t>;
            out_vec[j] = gathered[j];
            if constexpr (kHasB) out_vec[j] = Trait::add(out_vec[j], b_vec[j]);
            if constexpr (kHasC) out_vec[j] = Trait::add(out_vec[j], c_vec[j]);
          }
          out_vec.store(params.out + elem);
          if (!own[u]) {
            AlignedVector<uint32_t, 4> zero;
            zero.fill(0);
            zero.store(src[u]);
          }
          pending[u] = false;
        }
        any_pending |= pending[u];
      }
    } while (any_pending);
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

  template <uint32_t kBlock, uint32_t kUnroll, bool kMulticast, bool kHasB, bool kHasC>
  static constexpr auto kernel =
      muse_all_gather::all_gather_kernel<N, kWorld, kBlock, kUnroll, kMulticast, kHasB, kHasC, kUsePDL>;

  template <uint32_t kBlock, uint32_t kUnroll, bool kMulticast>
  static void launch(
      const muse_all_gather::Params<kWorld>& params,
      uint32_t num_vecs,
      uint32_t num_counters,
      bool has_b,
      bool has_c,
      DLDevice device) {
    using namespace host;
    const auto num_work_blocks = std::min(div_ceil(num_vecs, kBlock * kUnroll), num_counters - 1);
    const auto fn =
        has_b ? (has_c ? kernel<kBlock, kUnroll, kMulticast, 1, 1> : kernel<kBlock, kUnroll, kMulticast, 1, 0>)
              : (has_c ? kernel<kBlock, kUnroll, kMulticast, 0, 1> : kernel<kBlock, kUnroll, kMulticast, 0, 0>);
    LaunchKernel(num_work_blocks + 1, kBlock, device).enable_pdl(kUsePDL)(fn, params);
  }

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
    CHECK_HOST(int64_t(num_tokens) * N * 2 <= int64_t(push.slot_bytes) * kWorld)
        << "gathered rows exceed the push phase size " << int64_t(push.slot_bytes) * kWorld;
    CHECK_HOST(push.mc_workspace != nullptr) << "requires a multicast-capable push plane";

    muse_all_gather::Params<kWorld> params{
        .ws_local = push.workspaces[push.rank],
        .ws_mc = push.mc_workspace,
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
    for (uint32_t i = 0; i < kWorld; ++i) {
      params.peer[i] = push.workspaces[i];
    }
    const auto num_vecs = num_tokens * N / muse_all_gather::kVec;
    CHECK_HOST(push.num_blocks >= 2) << "gather needs a work block and a counter-update block";
    const auto small_grid_vecs = (push.num_blocks - 1) * muse_all_gather::kSmallBlock;
    if (num_vecs <= small_grid_vecs * muse_all_gather::kLargeMinIters) {
      launch<muse_all_gather::kSmallBlock, 1, true>(
          params, num_vecs, push.num_blocks, b.has_value(), c.has_value(), device.unwrap());
    } else {
      launch<muse_all_gather::kLargeBlock, muse_all_gather::kLargeUnroll, false>(
          params, num_vecs, push.num_blocks, b.has_value(), c.has_value(), device.unwrap());
    }
  }
};

}  // namespace sglang
