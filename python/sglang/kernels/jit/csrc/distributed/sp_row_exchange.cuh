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

namespace sglang {

namespace sp_row_exchange {

using device::distributed::Counter;

constexpr uint32_t kVecWords = 8;  // one 16 B vector = 8 bf16 words

template <uint32_t kWorld>
struct Params {
  uint8_t* ws[kWorld];    // push workspace base of every rank (ws[rank] is local)
  Counter* counter;       // per-block phase counters
  uint32_t num_counters;  // PushPlane::num_blocks
  uint32_t half_bytes;    // world_size * slot_bytes
  uint32_t rank;
  uint32_t num_rows;      // M, the rows of one block
  const bf16_t* input;    // [world * M, N]
  bf16_t* out;            // reduce: [M, N]; swap: [M, world * N]
};

using vec_t = device::AlignedVector<bf16x2_t, kVecWords / 2>;

// A word of all zero bits is the "not arrived" marker: +0.0 travels as -0.0.
SGL_DEVICE uint4 mark_bf16(uint4 raw) {
  uint32_t* w = reinterpret_cast<uint32_t*>(&raw);
#pragma unroll
  for (uint32_t j = 0; j < 4; ++j) {
    if ((w[j] & 0xffffu) == 0) w[j] |= 0x8000u;
    if ((w[j] >> 16) == 0) w[j] |= 0x80000000u;
  }
  return raw;
}

SGL_DEVICE bool arrived(const uint4& raw) {
  return (raw.x & 0xffffu) != 0 && (raw.x >> 16) != 0 && (raw.y & 0xffffu) != 0 && (raw.y >> 16) != 0 &&
         (raw.z & 0xffffu) != 0 && (raw.z >> 16) != 0 && (raw.w & 0xffffu) != 0 && (raw.w >> 16) != 0;
}

template <uint32_t N, uint32_t kWorld, bool kReduce, uint32_t kBlock, bool kUsePDL, bool kRotate>
__global__ __launch_bounds__(kBlock) void row_exchange_kernel(const __grid_constant__ Params<kWorld> params) {
  using namespace device;
  constexpr uint32_t kRowVecs = N / kVecWords;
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
  const uint32_t block_vecs = params.num_rows * kRowVecs;
  const auto input = reinterpret_cast<const uint4*>(params.input);
  for (uint32_t v = tid; v < kWorld * block_vecs; v += stride) {
    // Each rank starts at a different owner, so one time slice never sends from all ranks into one GPU.
    const uint32_t step = v / block_vecs;
    const uint32_t dst = kRotate ? (step + params.rank) % kWorld : step;
    const uint32_t off = v - step * block_vecs;
    const uint4 raw = mark_bf16(input[dst * block_vecs + off]);
    ptx::st_relaxed_16B(raw, params.ws[dst] + half_off, int64_t(params.rank) * block_vecs + off);
  }
  PDLTriggerSecondary<kUsePDL>();

  const auto received = reinterpret_cast<uint4*>(params.ws[params.rank] + half_off);
  const uint4 empty = make_uint4(0, 0, 0, 0);
  if constexpr (kReduce) {
    for (uint32_t v = tid; v < block_vecs; v += stride) {
      vec_t parts[kWorld];
#pragma unroll
      for (uint32_t r = 0; r < kWorld; ++r) {
        uint4 raw;
        do {
          ptx::ld_relaxed_16B(raw, received, int64_t(r) * block_vecs + v);
        } while (!arrived(raw));
        parts[r] = *reinterpret_cast<const vec_t*>(&raw);
      }
      reduce_vec(parts).store(params.out + size_t(v) * kVecWords);
#pragma unroll
      for (uint32_t r = 0; r < kWorld; ++r) {
        received[size_t(r) * block_vecs + v] = empty;
      }
    }
  } else {
    for (uint32_t v = tid; v < kWorld * block_vecs; v += stride) {
      const uint32_t src = v / block_vecs;
      const uint32_t rem = v - src * block_vecs;
      const uint32_t row = rem / kRowVecs;
      const uint32_t col = rem - row * kRowVecs;
      uint4 raw;
      do {
        ptx::ld_relaxed_16B(raw, received, v);
      } while (!arrived(raw));
      *reinterpret_cast<uint4*>(params.out + ((size_t(row) * kWorld + src) * N + col * kVecWords)) = raw;
      received[v] = empty;
    }
  }
  __syncthreads();
  if (tx == 0) params.counter[bx].set(phase ^ 1);
}

}  // namespace sp_row_exchange

using host::distributed::CommunicatorRef;

template <uint32_t N, uint32_t kWorld, bool kReduce, uint32_t kBlock, bool kUsePDL, bool kRotate>
struct SpRowExchange {
  using TensorView = tvm::ffi::TensorView;

  static void run(CommunicatorRef ref, TensorView input, TensorView out) {
    using namespace host;
    const auto& push = ref.get()->get_push_obj();

    auto G = SymbolicSize{"sequence_rows"};
    auto M = SymbolicSize{"block_rows"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({G, N}).with_dtype<bf16_t>().with_device(device).verify(input);
    TensorMatcher({M, kReduce ? N : N * kWorld}).with_dtype<bf16_t>().with_device(device).verify(out);
    const auto num_rows = static_cast<uint32_t>(M.unwrap());
    CHECK_HOST(num_rows >= 1);
    CHECK_HOST(push.world_size == kWorld) << "the kernel is compiled for TP" << kWorld;
    CHECK_HOST(G.unwrap() == int64_t(num_rows) * kWorld) << "the input holds one row block per rank";
    CHECK_HOST(int64_t(num_rows) * N * 2 <= push.slot_bytes)
        << "a row block exceeds the push slot size " << push.slot_bytes;
    CHECK_HOST(reinterpret_cast<uintptr_t>(input.data_ptr()) % 16 == 0 &&
               reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0)
        << "rows must be 16 B aligned";

    sp_row_exchange::Params<kWorld> params{
        .ws = {},
        .counter = push.counter,
        .num_counters = push.num_blocks,
        .half_bytes = static_cast<uint32_t>(push.slot_bytes * push.world_size),
        .rank = push.rank,
        .num_rows = num_rows,
        .input = static_cast<const bf16_t*>(input.data_ptr()),
        .out = static_cast<bf16_t*>(out.data_ptr()),
    };
    for (uint32_t i = 0; i < kWorld; ++i) {
      params.ws[i] = push.workspaces[i];
    }
    const auto num_vecs = num_rows * (N / sp_row_exchange::kVecWords) * kWorld;
    CHECK_HOST(push.num_blocks >= 2) << "exchange needs a work block and a counter-update block";
    const auto num_work_blocks = std::min(host::div_ceil(num_vecs, kBlock), push.num_blocks - 1);
    host::LaunchKernel(num_work_blocks + 1, kBlock, device.unwrap())
        .enable_pdl(kUsePDL)(sp_row_exchange::row_exchange_kernel<N, kWorld, kReduce, kBlock, kUsePDL, kRotate>, params);
  }
};

}  // namespace sglang
