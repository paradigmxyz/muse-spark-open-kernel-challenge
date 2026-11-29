// Sequence-parallel experts: a row of the expert input is needed only on the ranks that hold one of its experts.
// These kernels send every row of a rank's shard to those ranks only, over symmetric memory.
//
//   need_rows: need[row] gets bit k set if the rank at ring position k, rank (own + 1 + k) % world, holds an
//              expert of the row.
//   push_rows: stores each row of this rank's shard into the gathered buffer of every rank that needs it, or
//              (a launch of its own) the scores and ids of every row into every rank's buffer. A barrier of
//              the group must follow a launch before a rank reads what it sent.
//   pull_rows: the reduce-scatter of the ranks' partial outputs for this rank's shard, read from the same
//              buffers after the experts wrote them there (and a barrier): only the ranks that hold an expert
//              of a row are read.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/distributed/ptx.cuh>

#include <cstdint>

namespace sglang {

namespace device::masked_rows {

inline constexpr int kMaxWorld = 8;

// One thread per row. An expert's rank is its physical slot / per_rank; placement maps a routed id to its slot.
__global__ void need_rows_kernel(
    const int32_t* ids, const int64_t* placement, int64_t placement_stride, uint8_t* need, int32_t rows, int32_t topk,
    int32_t per_rank, int32_t world, int32_t rank) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows) return;
  uint32_t bits = 0;
  for (int k = 0; k < topk; ++k) {
    const int64_t id = ids[static_cast<int64_t>(row) * topk + k];
    if (id < 0) continue;
    const int64_t slot = placement != nullptr ? placement[id * placement_stride] : id;
    if (slot < 0) continue;
    bits |= 1u << ((slot / per_rank - rank - 1 + world) % world);
  }
  need[row] = static_cast<uint8_t>(bits);
}

struct PushParams {
  uint8_t* gathered[kMaxWorld];   // by ring position: the place of this rank's shard in that rank's rows
  uint8_t* routed[kMaxWorld];     // and in that rank's scores; its ids lie ids_gap bytes behind them
  const uint4* local;             // [rows, vecs] this rank's shard
  const uint8_t* need;            // [rows]
  const uint4* scores;            // [rows, route_vecs] 16-byte pieces of the rows' scores
  const uint4* ids;               // [rows, route_vecs] and of their ids
  int64_t ids_gap;
  int32_t rows, vecs, route_vecs, world;
};

__global__ void push_rows_kernel(const PushParams p) {
  const int64_t total = static_cast<int64_t>(p.rows) * p.vecs;
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t vid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; vid < total; vid += step) {
    const uint32_t need = p.need[vid / p.vecs];
    uint4 vec;
    ptx::ld_global_16B(vec, p.local, vid);
#pragma unroll
    for (int k = 0; k < kMaxWorld; ++k) {
      if (k < p.world && (need >> k & 1)) ptx::st_relaxed_16B(vec, p.gathered[k], vid);
    }
  }
  const int64_t pieces = static_cast<int64_t>(p.rows) * p.route_vecs;
  for (int64_t vid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; vid < pieces; vid += step) {
    uint4 score, id;
    ptx::ld_global_16B(score, p.scores, vid);
    ptx::ld_global_16B(id, p.ids, vid);
#pragma unroll
    for (int k = 0; k < kMaxWorld; ++k) {
      if (k < p.world) {
        ptx::st_relaxed_16B(score, p.routed[k], vid);
        ptx::st_relaxed_16B(id, p.routed[k] + p.ids_gap, vid);
      }
    }
  }
}

struct PullParams {
  const uint4* partial[kMaxWorld];   // by ring position (the own rank last): this rank's shard in that rank's rows
  const uint8_t* need;               // [rows]
  uint4* out;                        // [rows, vecs]
  int32_t rows, valid, vecs, world;
};

// A BF16 sum as a reduction over the group makes it: both terms widened, one FP32 add, rounded to nearest even.
SGL_DEVICE uint32_t add_bf16(uint32_t a, uint32_t b) {
  const uint32_t sum = __float_as_uint(__uint_as_float(a << 16) + __uint_as_float(b << 16));
  return (sum + 0x7FFFu + ((sum >> 16) & 1u)) >> 16;
}

SGL_DEVICE uint32_t add_bf16x2(uint32_t a, uint32_t b) {
  return add_bf16(a & 0xFFFFu, b & 0xFFFFu) | (add_bf16(a >> 16, b >> 16) << 16);
}

// x + (+0) for two BF16 values: -0 becomes +0, every other value stays.
SGL_DEVICE uint32_t plus_zero_x2(uint32_t a) {
  if ((a & 0xFFFFu) == 0x8000u) a &= 0xFFFF0000u;
  if ((a >> 16) == 0x8000u) a &= 0x0000FFFFu;
  return a;
}

// out[row] = the partials of the row added in ring order from the next rank on, the own rank last, as NCCL's
// reduce-scatter adds them. A rank without an expert of the row has a zero partial there, and x + 0 = x: it is
// not read. One case needs care: NCCL's sum with such a +0 in it is never -0, so where a rank was left out a
// result of -0 becomes +0. Rows from `valid` on are the padding of the sequence and come out zero.
__global__ void pull_rows_kernel(const PullParams p) {
  const int64_t total = static_cast<int64_t>(p.rows) * p.vecs;
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t vid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; vid < total; vid += step) {
    const int64_t row = vid / p.vecs;
    const uint32_t need = row < p.valid ? p.need[row] : 0u;
    uint4 acc = make_uint4(0u, 0u, 0u, 0u);
    bool first = true;
#pragma unroll
    for (int k = 0; k < kMaxWorld; ++k) {
      if (k < p.world && (need >> k & 1)) {
        uint4 vec;
        ptx::ld_relaxed_16B(vec, p.partial[k], vid);
        if (first) {
          acc = vec;
          first = false;
        } else {
          acc = make_uint4(
              add_bf16x2(acc.x, vec.x), add_bf16x2(acc.y, vec.y), add_bf16x2(acc.z, vec.z), add_bf16x2(acc.w, vec.w));
        }
      }
    }
    if (need != (1u << p.world) - 1u) {
      acc = make_uint4(plus_zero_x2(acc.x), plus_zero_x2(acc.y), plus_zero_x2(acc.z), plus_zero_x2(acc.w));
    }
    ptx::st_global_16B(acc, p.out, vid);
  }
}

}  // namespace device::masked_rows

// ids [rows, topk] int32 (routed expert ids), placement [experts, replicas] int64 with its row stride in
// elements, or empty -> need [rows] uint8.
inline void masked_rows_need(
    tvm::ffi::TensorView ids, tvm::ffi::TensorView placement, int64_t placement_stride, tvm::ffi::TensorView need,
    int64_t per_rank, int64_t world, int64_t rank) {
  using namespace host;
  auto device = SymbolicDevice{};
  auto rows = SymbolicSize{"rows"};
  device.set_options<kDLCUDA>();
  TensorMatcher({rows, -1}).with_dtype<int32_t>().with_device(device).verify(ids);
  TensorMatcher({rows}).with_dtype<uint8_t>().with_device(device).verify(need);
  RuntimeCheck(ids.is_contiguous() && per_rank >= 1, "contiguous ids");
  RuntimeCheck(world >= 1 && world <= device::masked_rows::kMaxWorld && rank >= 0 && rank < world, "unsupported group");
  const int64_t* slots = nullptr;
  if (placement.numel() > 0) {
    TensorMatcher({-1, -1}).with_dtype<int64_t>().with_device(device).verify(placement);
    slots = static_cast<const int64_t*>(placement.data_ptr());
  }
  const int64_t num_rows = rows.unwrap();
  if (num_rows == 0) return;
  cudaStream_t stream = LaunchKernel::resolve_device(device.unwrap());
  device::masked_rows::need_rows_kernel<<<static_cast<unsigned>((num_rows + 255) / 256), 256, 0, stream>>>(
      static_cast<const int32_t*>(ids.data_ptr()), slots, placement_stride, static_cast<uint8_t*>(need.data_ptr()),
      static_cast<int32_t>(num_rows), static_cast<int32_t>(ids.size(1)), static_cast<int32_t>(per_rank),
      static_cast<int32_t>(world), static_cast<int32_t>(rank));
}

// A rank's symmetric buffer holds `capacity` rows of row_bytes, then their scores, then their ids.
// buffers: the group's symmetric buffer addresses in this process, by rank.

// local [rows, width] bf16 -> rows [rank * rows, (rank + 1) * rows) of the buffers of the ranks that need them.
inline void masked_rows_push(
    tvm::ffi::TensorView local, tvm::ffi::TensorView need, tvm::ffi::TensorView buffers, int64_t rank, int64_t blocks,
    int64_t threads) {
  using namespace host;
  auto device = SymbolicDevice{};
  auto rows = SymbolicSize{"rows"};
  device.set_options<kDLCUDA>();
  TensorMatcher({rows, -1}).with_dtype<bf16_t>().with_device(device).verify(local);
  TensorMatcher({rows}).with_dtype<uint8_t>().with_device(device).verify(need);
  const int64_t world = buffers.numel();
  RuntimeCheck(local.is_contiguous() && local.size(1) % 8 == 0, "rows of whole 16-byte vectors");
  RuntimeCheck(world >= 1 && world <= device::masked_rows::kMaxWorld && rank >= 0 && rank < world, "unsupported group");
  const int64_t num_rows = rows.unwrap();
  if (num_rows == 0) return;
  device::masked_rows::PushParams p{};
  p.local = static_cast<const uint4*>(local.data_ptr());
  p.need = static_cast<const uint8_t*>(need.data_ptr());
  p.rows = static_cast<int32_t>(num_rows);
  p.vecs = static_cast<int32_t>(local.size(1) / 8);
  p.world = static_cast<int32_t>(world);
  const auto* base = static_cast<const int64_t*>(buffers.data_ptr());   // host tensor of addresses
  for (int64_t k = 0; k < world; ++k) {
    p.gathered[k] = reinterpret_cast<uint8_t*>(base[(rank + 1 + k) % world]) + rank * num_rows * local.size(1) * 2;
  }
  cudaStream_t stream = LaunchKernel::resolve_device(device.unwrap());
  device::masked_rows::push_rows_kernel<<<static_cast<unsigned>(blocks), static_cast<unsigned>(threads), 0, stream>>>(p);
}

// Rows [rank * rows, (rank + 1) * rows) of the ranks' buffers hold their partials -> out [rows, width] bf16, the
// reduce-scatter's result for this rank; the first `valid` rows are rows of the sequence.
inline void masked_rows_pull(
    tvm::ffi::TensorView out, tvm::ffi::TensorView need, tvm::ffi::TensorView buffers, int64_t rank, int64_t valid,
    int64_t blocks, int64_t threads) {
  using namespace host;
  auto device = SymbolicDevice{};
  auto rows = SymbolicSize{"rows"};
  device.set_options<kDLCUDA>();
  TensorMatcher({rows, -1}).with_dtype<bf16_t>().with_device(device).verify(out);
  TensorMatcher({rows}).with_dtype<uint8_t>().with_device(device).verify(need);
  const int64_t world = buffers.numel();
  RuntimeCheck(out.is_contiguous() && out.size(1) % 8 == 0, "rows of whole 16-byte vectors");
  RuntimeCheck(world >= 1 && world <= device::masked_rows::kMaxWorld && rank >= 0 && rank < world, "unsupported group");
  const int64_t num_rows = rows.unwrap();
  if (num_rows == 0) return;
  device::masked_rows::PullParams p{};
  p.out = static_cast<uint4*>(out.data_ptr());
  p.need = static_cast<const uint8_t*>(need.data_ptr());
  p.rows = static_cast<int32_t>(num_rows);
  p.valid = static_cast<int32_t>(valid < 0 ? 0 : (valid > num_rows ? num_rows : valid));
  p.vecs = static_cast<int32_t>(out.size(1) / 8);
  p.world = static_cast<int32_t>(world);
  const auto* base = static_cast<const int64_t*>(buffers.data_ptr());   // host tensor of addresses
  for (int64_t k = 0; k < world; ++k) {
    p.partial[k] = reinterpret_cast<const uint4*>(
        reinterpret_cast<const uint8_t*>(base[(rank + 1 + k) % world]) + rank * num_rows * out.size(1) * 2);
  }
  cudaStream_t stream = LaunchKernel::resolve_device(device.unwrap());
  device::masked_rows::pull_rows_kernel<<<static_cast<unsigned>(blocks), static_cast<unsigned>(threads), 0, stream>>>(p);
}

// scores [rows, topk] fp32 and ids [rows, topk] int32 -> rows [rank * rows, (rank + 1) * rows) of every rank's
// scores and ids.
inline void masked_rows_route(
    tvm::ffi::TensorView scores, tvm::ffi::TensorView ids, tvm::ffi::TensorView buffers, int64_t rank,
    int64_t capacity, int64_t row_bytes, int64_t blocks, int64_t threads) {
  using namespace host;
  auto device = SymbolicDevice{};
  auto rows = SymbolicSize{"rows"};
  device.set_options<kDLCUDA>();
  TensorMatcher({rows, -1}).with_dtype<float>().with_device(device).verify(scores);
  TensorMatcher({rows, -1}).with_dtype<int32_t>().with_device(device).verify(ids);
  const int64_t world = buffers.numel();
  const int64_t route_bytes = scores.size(1) * 4;
  RuntimeCheck(scores.is_contiguous() && ids.is_contiguous() && ids.size(1) == scores.size(1), "routing of the rows");
  RuntimeCheck(route_bytes % 16 == 0 && row_bytes % 16 == 0, "rows of whole 16-byte vectors");
  RuntimeCheck(world >= 1 && world <= device::masked_rows::kMaxWorld && rank >= 0 && rank < world, "unsupported group");
  const int64_t num_rows = rows.unwrap();
  if (num_rows == 0) return;
  RuntimeCheck(num_rows * world <= capacity, "the buffers hold fewer rows");
  device::masked_rows::PushParams p{};
  p.scores = static_cast<const uint4*>(scores.data_ptr());
  p.ids = static_cast<const uint4*>(ids.data_ptr());
  p.rows = static_cast<int32_t>(num_rows);
  p.route_vecs = static_cast<int32_t>(route_bytes / 16);
  p.world = static_cast<int32_t>(world);
  p.ids_gap = capacity * route_bytes;
  const auto* base = static_cast<const int64_t*>(buffers.data_ptr());   // host tensor of addresses
  for (int64_t k = 0; k < world; ++k) {
    p.routed[k] =
        reinterpret_cast<uint8_t*>(base[(rank + 1 + k) % world]) + capacity * row_bytes + rank * num_rows * route_bytes;
  }
  cudaStream_t stream = LaunchKernel::resolve_device(device.unwrap());
  device::masked_rows::push_rows_kernel<<<static_cast<unsigned>(blocks), static_cast<unsigned>(threads), 0, stream>>>(p);
}

}  // namespace sglang
