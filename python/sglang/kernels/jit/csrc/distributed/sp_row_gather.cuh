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

namespace sp_row_gather {

using device::distributed::Counter;

constexpr uint32_t kVecWords = 8;  // one 16 B vector = 8 bf16 words
constexpr uint32_t kSideVals = 3;  // 32-bit side values carried by one vector

struct Params {
  uint8_t* ws_local;        // LOCAL VA of the push workspace base (poll + reset)
  uint8_t* ws_mc;           // multicast VA of the push workspace base (push)
  Counter* counter;         // per-block phase counters
  uint32_t num_counters;    // PushPlane::num_blocks
  uint32_t half_bytes;      // world_size * slot_bytes
  uint32_t rank;
  uint32_t num_rows;        // M, the rows of one shard
  const bf16_t* local;      // [M, N]
  bf16_t* out;              // [world * M, N]
  const uint32_t* side_a;   // [M, K] or null
  const uint32_t* side_b;   // [M, K] or null
  uint32_t* out_a;          // [world * M, K] or null
  uint32_t* out_b;          // [world * M, K] or null
};

// A word of all zero bits is the "not arrived" marker, so no sent word may be zero.
SGL_DEVICE uint4 mark_bf16(uint4 raw) {
  uint32_t* w = reinterpret_cast<uint32_t*>(&raw);
#pragma unroll
  for (uint32_t j = 0; j < 4; ++j) {
    if ((w[j] & 0xffffu) == 0) w[j] |= 0x8000u;
    if ((w[j] >> 16) == 0) w[j] |= 0x80000000u;
  }
  return raw;
}

SGL_DEVICE uint4 pack_side(uint32_t v0, uint32_t v1, uint32_t v2) {
  uint32_t v[3] = {v0, v1, v2};
  uint32_t flags = 0x80008000u;
#pragma unroll
  for (uint32_t j = 0; j < 3; ++j) {
    if ((v[j] & 0xffffu) == 0) {
      v[j] |= 0xffffu;
      flags |= 1u << (2 * j);
    }
    if ((v[j] >> 16) == 0) {
      v[j] |= 0xffff0000u;
      flags |= 2u << (2 * j);
    }
  }
  return make_uint4(v[0], v[1], v[2], flags);
}

SGL_DEVICE uint32_t unpack_side(uint32_t v, uint32_t flags, uint32_t j) {
  if (flags & (1u << (2 * j))) v &= 0xffff0000u;
  if (flags & (2u << (2 * j))) v &= 0x0000ffffu;
  return v;
}

SGL_DEVICE bool arrived(const uint4& raw) {
  return (raw.x & 0xffffu) != 0 && (raw.x >> 16) != 0 && (raw.y & 0xffffu) != 0 && (raw.y >> 16) != 0 &&
         (raw.z & 0xffffu) != 0 && (raw.z >> 16) != 0 && (raw.w & 0xffffu) != 0 && (raw.w >> 16) != 0;
}

template <uint32_t N, uint32_t kWorld, uint32_t kSide, uint32_t kBlock, bool kUsePDL>
__global__ __launch_bounds__(kBlock) void row_gather_kernel(const __grid_constant__ Params params) {
  using namespace device;
  constexpr uint32_t kDataVecs = N / kVecWords;
  constexpr uint32_t kSideVecs = (2 * kSide + kSideVals - 1) / kSideVals;
  constexpr uint32_t kRowVecs = kDataVecs + kSideVecs;
  static_assert(N % kVecWords == 0, "a row must be whole 16 B vectors");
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

  const uint32_t stride = (gridDim.x - 1) * kBlock;
  const uint32_t shard_vecs = params.num_rows * kRowVecs;
  for (uint32_t v = tid; v < shard_vecs; v += stride) {
    const uint32_t row = v / kRowVecs;
    const uint32_t col = v - row * kRowVecs;
    uint4 raw;
    if (col < kDataVecs) {
      raw = mark_bf16(*reinterpret_cast<const uint4*>(params.local + (size_t(row) * N + col * kVecWords)));
    } else {
      uint32_t vals[kSideVals];
#pragma unroll
      for (uint32_t j = 0; j < kSideVals; ++j) {
        const uint32_t i = (col - kDataVecs) * kSideVals + j;
        vals[j] = i < kSide ? params.side_a[size_t(row) * kSide + i]
                            : (i < 2 * kSide ? params.side_b[size_t(row) * kSide + (i - kSide)] : 0u);
      }
      raw = pack_side(vals[0], vals[1], vals[2]);
    }
    ptx::st_multimem_16B(raw, params.ws_mc + half_off, int64_t(params.rank) * shard_vecs + v);
  }
  PDLTriggerSecondary<kUsePDL>();

  const auto gathered = reinterpret_cast<uint4*>(params.ws_local + half_off);
  for (uint32_t v = tid; v < kWorld * shard_vecs; v += stride) {
    const uint32_t row = v / kRowVecs;  // row of the gathered [world * M] sequence
    const uint32_t col = v - row * kRowVecs;
    uint4 raw;
    do {
      ptx::ld_relaxed_16B(raw, gathered, v);
    } while (!arrived(raw));
    if (col < kDataVecs) {
      *reinterpret_cast<uint4*>(params.out + (size_t(row) * N + col * kVecWords)) = raw;
    } else {
      const uint32_t vals[kSideVals] = {raw.x, raw.y, raw.z};
#pragma unroll
      for (uint32_t j = 0; j < kSideVals; ++j) {
        const uint32_t i = (col - kDataVecs) * kSideVals + j;
        const uint32_t value = unpack_side(vals[j], raw.w, j);
        if (i < kSide) {
          params.out_a[size_t(row) * kSide + i] = value;
        } else if (i < 2 * kSide) {
          params.out_b[size_t(row) * kSide + (i - kSide)] = value;
        }
      }
    }
    gathered[v] = make_uint4(0, 0, 0, 0);
  }
  __syncthreads();
  if (tx == 0) params.counter[bx].set(phase ^ 1);
}

}  // namespace sp_row_gather

using host::distributed::CommunicatorRef;

template <uint32_t N, uint32_t kWorld, uint32_t kSide, uint32_t kBlock, bool kUsePDL>
struct SpRowGather {
  using TensorView = tvm::ffi::TensorView;
  static constexpr uint32_t kRowVecs =
      N / sp_row_gather::kVecWords + (2 * kSide + sp_row_gather::kSideVals - 1) / sp_row_gather::kSideVals;

  static void run(
      CommunicatorRef ref,
      TensorView local,
      TensorView out,
      std::optional<TensorView> side_a,
      std::optional<TensorView> side_b,
      std::optional<TensorView> out_a,
      std::optional<TensorView> out_b) {
    using namespace host;
    const auto& push = ref.get()->get_push_obj();

    auto M = SymbolicSize{"shard_rows"};
    auto G = SymbolicSize{"gathered_rows"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, N}).with_dtype<bf16_t>().with_device(device).verify(local);
    TensorMatcher({G, N}).with_dtype<bf16_t>().with_device(device).verify(out);
    const bool has_side = side_a.has_value();
    CHECK_HOST(has_side == (kSide > 0)) << "side tensors must match the compiled side width " << kSide;
    CHECK_HOST(has_side == side_b.has_value() && has_side == out_a.has_value() && has_side == out_b.has_value());
    if (has_side) {
      TensorMatcher({M, kSide}).with_dtype<int32_t>().with_device(device).verify(side_a.value());
      TensorMatcher({M, kSide}).with_dtype<int32_t>().with_device(device).verify(side_b.value());
      TensorMatcher({G, kSide}).with_dtype<int32_t>().with_device(device).verify(out_a.value());
      TensorMatcher({G, kSide}).with_dtype<int32_t>().with_device(device).verify(out_b.value());
    }
    const auto num_rows = static_cast<uint32_t>(M.unwrap());
    CHECK_HOST(num_rows >= 1);
    CHECK_HOST(push.world_size == kWorld) << "the kernel is compiled for TP" << kWorld;
    CHECK_HOST(G.unwrap() == int64_t(num_rows) * kWorld) << "the output holds one shard per rank";
    CHECK_HOST(int64_t(num_rows) * kRowVecs * 16 <= push.slot_bytes)
        << "a row shard exceeds the push slot size " << push.slot_bytes;
    CHECK_HOST(push.mc_workspace != nullptr) << "requires a multicast-capable push plane";
    CHECK_HOST(reinterpret_cast<uintptr_t>(local.data_ptr()) % 16 == 0 &&
               reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0)
        << "rows must be 16 B aligned";

    const auto side_ptr = [](const std::optional<TensorView>& t) {
      return t.has_value() ? static_cast<uint32_t*>(t.value().data_ptr()) : nullptr;
    };
    sp_row_gather::Params params{
        .ws_local = push.workspaces[push.rank],
        .ws_mc = push.mc_workspace,
        .counter = push.counter,
        .num_counters = push.num_blocks,
        .half_bytes = static_cast<uint32_t>(push.slot_bytes * push.world_size),
        .rank = push.rank,
        .num_rows = num_rows,
        .local = static_cast<const bf16_t*>(local.data_ptr()),
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .side_a = side_ptr(side_a),
        .side_b = side_ptr(side_b),
        .out_a = side_ptr(out_a),
        .out_b = side_ptr(out_b),
    };
    const auto num_vecs = num_rows * kRowVecs * kWorld;
    CHECK_HOST(push.num_blocks >= 2) << "gather needs a work block and a counter-update block";
    const auto num_work_blocks = std::min(host::div_ceil(num_vecs, kBlock), push.num_blocks - 1);
    host::LaunchKernel(num_work_blocks + 1, kBlock, device.unwrap())
        .enable_pdl(kUsePDL)(sp_row_gather::row_gather_kernel<N, kWorld, kSide, kBlock, kUsePDL>, params);
  }
};

}  // namespace sglang
