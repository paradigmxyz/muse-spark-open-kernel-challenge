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

  // Bound the grid to the existing AR counters; larger batches use a stride.
  const uint32_t stride = (gridDim.x - 1) * kBlock * kVec;
  for (uint32_t local_elem = tid * kVec; local_elem < params.num_rows * kNLocal; local_elem += stride) {
    uint4 raw = *reinterpret_cast<const uint4*>(params.local + local_elem);
    // +0.0 is the "not arrived" marker; -0.0 is numerically identical
    uint32_t* w = reinterpret_cast<uint32_t*>(&raw);
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      if ((w[j] & 0xffffu) == 0) w[j] |= 0x8000u;
      if ((w[j] >> 16) == 0) w[j] |= 0x80000000u;
    }
    const uint32_t byte_off = half_off + (params.rank * params.num_rows * kNLocal + local_elem) * sizeof(bf16_t);
    ptx::st_multimem_16B(raw, params.ws_mc + byte_off, 0);
  }
  PDLTriggerSecondary<kUsePDL>();

  // Every producer finishes its local pushes before polling output vectors.
  for (uint32_t elem = tid * kVec; elem < params.num_rows * N; elem += stride) {
    const auto row = elem / N;
    const auto col = elem % N;
    const auto base = reinterpret_cast<bf16_t*>(params.ws_local + half_off);
    const auto src = base + ((col / kNLocal) * params.num_rows + row) * kNLocal + col % kNLocal;
    vec_t b_vec, c_vec;
    if constexpr (kHasB) b_vec.load(params.b + elem);
    if constexpr (kHasC) c_vec.load(params.c + elem);
    uint4 raw;
    do {
      ptx::ld_relaxed_16B(raw, src, 0);
    } while ((raw.x & 0xffffu) == 0 || (raw.x >> 16) == 0 || (raw.y & 0xffffu) == 0 || (raw.y >> 16) == 0 ||
             (raw.z & 0xffffu) == 0 || (raw.z >> 16) == 0 || (raw.w & 0xffffu) == 0 || (raw.w >> 16) == 0);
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
    AlignedVector<uint32_t, 4> zero;
    zero.fill(0);
    zero.store(src);
  }
  __syncthreads();
  if (tx == 0) params.counter[bx].set(phase ^ 1);
}

// Split all-gather in 32-bit words: each rank's row block is [kA 16-bit units of `a` | kB 16-bit units of `b`]
// (e.g. its BF16 pooler slice and its FP32 router logits), gathered into two outputs, out_a [M, world * kA] and
// out_b [M, world * kB] units. The "not arrived" marker is a zero 32-bit word, so a word is changed on the wire only
// when it is +0.0 (FP32) / two +0.0 halves (BF16), and then only in its sign bit: every other bit pattern (denormals,
// NaN payloads, -0.0) is carried exactly.
SGL_DEVICE uint4 ag32_encode(uint4 raw) {
  raw.x = raw.x ? raw.x : 0x80000000u;
  raw.y = raw.y ? raw.y : 0x80000000u;
  raw.z = raw.z ? raw.z : 0x80000000u;
  raw.w = raw.w ? raw.w : 0x80000000u;
  return raw;
}

SGL_DEVICE bool ag32_arrived(const uint4& raw) {
  return raw.x != 0 && raw.y != 0 && raw.z != 0 && raw.w != 0;
}

template <uint32_t kA, uint32_t kB, uint32_t kWorld, bool kUsePDL>
__global__ __launch_bounds__(kBlock) void all_gather_split_kernel(
    const __grid_constant__ Params<kWorld> params, const uint16_t* local_b, uint16_t* out_b) {
  using namespace device;
  constexpr uint32_t kRow = kA + kB;  // 16-bit units of one rank's row block
  static_assert(kA % kVec == 0 && kB % kVec == 0, "a vector must never cross the a / b boundary");
  const auto bx = blockIdx.x;
  const auto tx = threadIdx.x;
  const uint32_t tid = bx * kBlock + tx;
  PDLWaitPrimary<kUsePDL>();
  const uint32_t phase = params.counter[bx].get() & 1;
  const uint32_t half_off = phase * params.half_bytes;

  if (const auto num_blocks = gridDim.x; bx == num_blocks - 1) {
    [[unlikely]];
    PDLTriggerSecondary<kUsePDL>();
    __syncthreads();
    for (uint32_t i = num_blocks - 1 + tx; i < params.num_counters; i += kBlock) {
      params.counter[i].set(phase ^ 1);
    }
    return void();
  }

  const uint32_t stride = (gridDim.x - 1) * kBlock * kVec;
  const auto* local_a = reinterpret_cast<const uint16_t*>(params.local);
  for (uint32_t e = tid * kVec; e < params.num_rows * kRow; e += stride) {
    const uint32_t row = e / kRow, col = e % kRow;
    const uint16_t* src = col < kA ? local_a + row * kA + col : local_b + row * kB + (col - kA);
    const uint4 raw = ag32_encode(*reinterpret_cast<const uint4*>(src));
    const uint32_t byte_off = half_off + (params.rank * params.num_rows * kRow + e) * sizeof(uint16_t);
    ptx::st_multimem_16B(raw, params.ws_mc + byte_off, 0);
  }
  PDLTriggerSecondary<kUsePDL>();

  auto* out_a = reinterpret_cast<uint16_t*>(params.out);
  const auto* base = reinterpret_cast<const uint16_t*>(params.ws_local + half_off);
  for (uint32_t e = tid * kVec; e < kWorld * params.num_rows * kRow; e += stride) {
    const uint32_t rank = e / (params.num_rows * kRow), rem = e % (params.num_rows * kRow);
    const uint32_t row = rem / kRow, col = rem % kRow;
    uint4 raw;
    do {
      ptx::ld_relaxed_16B(raw, base + e, 0);
    } while (!ag32_arrived(raw));
    uint16_t* dst = col < kA ? out_a + (row * kWorld + rank) * kA + col : out_b + (row * kWorld + rank) * kB + (col - kA);
    *reinterpret_cast<uint4*>(dst) = raw;
    AlignedVector<uint32_t, 4> zero;
    zero.fill(0);
    zero.store(const_cast<uint16_t*>(base + e));
  }
  __syncthreads();
  if (tx == 0) params.counter[bx].set(phase ^ 1);
}

}  // namespace muse_all_gather

using host::distributed::CommunicatorRef;

/// \brief All-gather of two per-rank column blocks through the CustomAllReduceV2 push plane, 32-bit exact.
/// \param kA, kB 16-bit units per rank of `a` (e.g. BF16 [M, kA]) and `b` (e.g. FP32 [M, kB / 2])
template <uint32_t kA, uint32_t kB, uint32_t kWorld, bool kUsePDL>
struct MuseSparkAllGatherSplit {
  using TensorView = tvm::ffi::TensorView;

  static void run(CommunicatorRef ref, TensorView a, TensorView b, TensorView out_a, TensorView out_b) {
    using namespace host;
    const auto& push = ref.get()->get_push_obj();
    auto M = SymbolicSize{"num_tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, kA}).with_dtype<bf16_t>().with_device(device).verify(a);
    TensorMatcher({M, kB / 2}).with_dtype<float>().with_device(device).verify(b);
    TensorMatcher({M, kA * kWorld}).with_dtype<bf16_t>().with_device(device).verify(out_a);
    TensorMatcher({M, kB / 2 * kWorld}).with_dtype<float>().with_device(device).verify(out_b);
    const auto num_tokens = static_cast<uint32_t>(M.unwrap());
    CHECK_HOST(num_tokens >= 1);
    CHECK_HOST(push.world_size == kWorld) << "the kernel is compiled for TP" << kWorld;
    CHECK_HOST(int64_t(num_tokens) * (kA + kB) * kWorld * 2 <= push.slot_bytes)
        << "gathered rows exceed the push slot size " << push.slot_bytes;
    CHECK_HOST(push.mc_workspace != nullptr) << "requires a multicast-capable push plane";
    CHECK_HOST(push.num_blocks >= 2) << "gather needs a work block and a counter-update block";

    muse_all_gather::Params<kWorld> params{
        .ws_local = push.workspaces[push.rank],
        .ws_mc = push.mc_workspace,
        .counter = push.counter,
        .num_counters = push.num_blocks,
        .half_bytes = static_cast<uint32_t>(push.slot_bytes * push.world_size),
        .rank = push.rank,
        .local = static_cast<const bf16_t*>(a.data_ptr()),
        .b = nullptr,
        .c = nullptr,
        .out = static_cast<bf16_t*>(out_a.data_ptr()),
        .num_rows = num_tokens,
    };
    const auto num_vecs = num_tokens * (kA + kB) * kWorld / muse_all_gather::kVec;
    const auto num_work_blocks = std::min(host::div_ceil(num_vecs, muse_all_gather::kBlock), push.num_blocks - 1);
    host::LaunchKernel(num_work_blocks + 1, muse_all_gather::kBlock, device.unwrap())
        .enable_pdl(kUsePDL)(muse_all_gather::all_gather_split_kernel<kA, kB, kWorld, kUsePDL>, params,
                             static_cast<const uint16_t*>(b.data_ptr()), static_cast<uint16_t*>(out_b.data_ptr()));
  }
};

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
    const auto num_vecs = num_tokens * N / muse_all_gather::kVec;
    CHECK_HOST(push.num_blocks >= 2) << "gather needs a work block and a counter-update block";
    const auto num_work_blocks = std::min(host::div_ceil(num_vecs, muse_all_gather::kBlock), push.num_blocks - 1);
    const auto fn =
        b.has_value() ? (c.has_value() ? kernel<1, 1> : kernel<1, 0>) : (c.has_value() ? kernel<0, 1> : kernel<0, 0>);
    host::LaunchKernel(num_work_blocks + 1, muse_all_gather::kBlock, device.unwrap()).enable_pdl(kUsePDL)(fn, params);
  }
};

}  // namespace sglang
