/*
 * Producers of the stage-ordered activations the wgmma expert GEMM reads (moe_wna16_wgmma_layout.h).
 *
 * The GEMM reads a block in groups of 64 rows, only the groups that hold routes (valid rows come first).
 * Padding rows of those groups are zero-filled; groups without a route are left untouched.
 *
 * The SwiGLU arithmetic is act_and_mul_kernel's; build this file with the activation module's flags so
 * both give identical bits.
 */

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include "../../elementwise/activation.cuh"
#include "moe_wna16_wgmma_layout.h"

namespace sglang {

namespace device::moe_wgmma {

// Input of the gate/up GEMM: the routed activation rows in stage order, out[block][stage][row][64 values].
__global__ void moe_wna16_wgmma_gather_kernel(
    const uint4* __restrict__ a,  // [rows, K] BF16
    uint4* __restrict__ out,
    const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ num_routes_padded,
    int max_positions,  // whole blocks in sorted_ids; bounds the padded count
    int route_divisor,  // activation row of route r is r / route_divisor
    int num_routes,
    int prob_k,
    int block_rows) {
  const int chunks_per_row = prob_k / 8;  // 16-byte chunks
  const int stages = prob_k / kStageK;
  const int64_t total = static_cast<int64_t>(min(num_routes_padded[0], max_positions)) * chunks_per_row;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += stride) {
    const int position = static_cast<int>(i / chunks_per_row);
    const int chunk = static_cast<int>(i - static_cast<int64_t>(position) * chunks_per_row);
    const int block = position / block_rows, row = position % block_rows;
    const int stage = chunk >> 3;
    const int route = sorted_ids[position];
    uint4 value = make_uint4(0, 0, 0, 0);
    if (route < num_routes) {
      value = a[static_cast<int64_t>(route / route_divisor) * chunks_per_row + chunk];
    } else if (sorted_ids[position & ~63] >= num_routes) {
      continue;  // a 64-row group without a route: the GEMM does not read it
    }
    const int64_t offset = (static_cast<int64_t>(block) * stages + stage) * stage_bytes(block_rows) +
                           stage_chunk_offset(row, chunk & 7);
    out[offset >> 4] = value;
  }
}

// Input of the down GEMM: out = silu(gate) * up of the routed rows, stage-ordered.
__global__ void moe_wna16_wgmma_swiglu_kernel(
    const void* __restrict__ input,  // [positions, 2 * hidden] BF16: (gate, up) pairs
    void* __restrict__ out,          // stage-ordered [positions, hidden] BF16
    const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ num_routes_padded,
    int max_positions,
    int num_routes,  // routes >= num_routes are padding; their rows are zero-filled
    int hidden,
    int block_rows) {
  using vec_t = AlignedVector<bf16_t, kMaxVecBytes / sizeof(bf16_t)>;
  constexpr int kVecSize = kMaxVecBytes / sizeof(bf16_t);
  static_assert(kVecSize == 8, "stage chunks are eight BF16 values");
  const int chunks_per_row = hidden / kVecSize;
  const int stages = hidden / kStageK;
  const int64_t total = static_cast<int64_t>(min(num_routes_padded[0], max_positions)) * chunks_per_row;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += stride) {
    const int position = static_cast<int>(i / chunks_per_row);
    const int chunk = static_cast<int>(i - static_cast<int64_t>(position) * chunks_per_row);
    const int block = position / block_rows, row = position % block_rows;
    vec_t result;
    if (sorted_ids[position] < num_routes) {
      const int64_t input_offset = static_cast<int64_t>(position) * (chunks_per_row * 2) + chunk * 2;
      const vec_t pairs[2] = {device::load_as<vec_t>(input, input_offset),
                              device::load_as<vec_t>(input, input_offset + 1)};
#pragma unroll
      for (int j = 0; j < kVecSize; ++j) {
        const float gate_f32 = device::cast<fp32_t>(pairs[j / 4][2 * (j % 4)]);
        const float up_f32 = device::cast<fp32_t>(pairs[j / 4][2 * (j % 4) + 1]);
        result[j] = device::cast<bf16_t>(apply_activation_f32<ActivationKind::kSiLU>(gate_f32) * up_f32);
      }
    } else if (sorted_ids[position & ~63] < num_routes) {
#pragma unroll
      for (int j = 0; j < kVecSize; ++j) result[j] = device::cast<bf16_t>(0.0f);
    } else {
      continue;
    }
    const int64_t offset = (static_cast<int64_t>(block) * stages + (chunk >> 3)) * stage_bytes(block_rows) +
                           stage_chunk_offset(row, chunk & 7);
    device::store_as<vec_t>(out, result, offset >> 4);
  }
}

inline constexpr int kAlignExperts = 64;

// Marlin routing tables of expert-parallel local ids, one thread block: the routes of expert ids[i] fill whole
// blocks of block_size rows (a power of two), experts ascending, unused rows = numel. Other ids (-1: a route of
// another rank) are left out; the caller checks that a rank holds at most kAlignExperts local experts.
__global__ void moe_align_local_kernel(
    const int32_t* __restrict__ ids,
    int32_t* __restrict__ sorted_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ num_routes_padded,
    int numel,
    int capacity,
    int block_size) {
  __shared__ int32_t count[kAlignExperts], start[kAlignExperts];
  const int tid = threadIdx.x;
  // Nothing before the wait depends on the kernel in front (the router's top-k): it overlaps with it.
  if (tid < kAlignExperts) count[tid] = 0;
  for (int i = tid; i < capacity; i += blockDim.x) sorted_ids[i] = numel;
  PDLWaitPrimary<true>();
  __syncthreads();
  for (int i = tid; i < numel; i += blockDim.x) {
    const uint32_t expert = ids[i];
    if (expert < kAlignExperts) atomicAdd(&count[expert], 1);
  }
  __syncthreads();
  if (tid < kAlignExperts / 2) {
    // The first warp, two experts per lane: one scan of their padded rows gives every expert's first row.
    static_assert(kAlignExperts == 64, "one warp scans two experts per lane");
    const int rows[2] = {
        (count[2 * tid] + block_size - 1) & -block_size, (count[2 * tid + 1] + block_size - 1) & -block_size};
    const int end = warp::inclusive_sum(rows[0] + rows[1]);
    int offset = end - rows[0] - rows[1];  // padded rows of the experts below 2 * tid
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int expert = 2 * tid + j;
      for (int i = offset; i < offset + count[expert]; i += block_size) expert_ids[i / block_size] = expert;
      start[expert] = offset;
      offset += rows[j];
    }
    if (tid == kAlignExperts / 2 - 1) *num_routes_padded = end;
  }
  __syncthreads();
  for (int i = tid; i < numel; i += blockDim.x) {
    const uint32_t expert = ids[i];
    if (expert < kAlignExperts) sorted_ids[atomicAdd(&start[expert], 1)] = i;
  }
}

// Routed rows in table order for a grouped GEMM that reads row by row: out[position] is the route's row
// (zero for padding), slot_rows[route] its position (preset -1), ends[expert] one past its last route (preset 0).
__global__ void moe_table_rows_kernel(
    const uint4* __restrict__ a,  // [rows, K] BF16
    uint4* __restrict__ out,  // [capacity, K] BF16
    const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_routes_padded,
    int32_t* __restrict__ ends,
    int32_t* __restrict__ slot_rows,
    int capacity,
    int route_divisor,
    int num_routes,
    int prob_k,
    int block_rows) {
  const int chunks_per_row = prob_k / 8;  // 16-byte chunks
  const int padded = min(num_routes_padded[0], capacity);
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t first = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  for (int64_t i = first; i < padded; i += stride) {
    const int route = sorted_ids[i];
    if (route >= num_routes) continue;
    slot_rows[route] = static_cast<int>(i);
    // An expert's routes come first in its blocks: the last is followed by padding or a block end.
    if ((i + 1) % block_rows == 0 || sorted_ids[i + 1] >= num_routes) {
      atomicMax(&ends[expert_ids[i / block_rows]], static_cast<int>(i) + 1);
    }
  }
  for (int64_t i = first; i < static_cast<int64_t>(padded) * chunks_per_row; i += stride) {
    const int64_t position = i / chunks_per_row;
    const int route = sorted_ids[position];
    out[i] = route < num_routes
                 ? a[static_cast<int64_t>(route / route_divisor) * chunks_per_row + (i - position * chunks_per_row)]
                 : make_uint4(0, 0, 0, 0);
  }
}

// ends -> the layout of a grouped GEMM whose groups start on a block: an empty group ends where it starts.
__global__ void moe_group_ends_kernel(int32_t* __restrict__ ends, int num_groups, int block_rows) {
  int start = 0;
  for (int g = 0; g < num_groups; ++g) {
    if (ends[g] == 0) {
      ends[g] = start;
    } else {
      start = (ends[g] + block_rows - 1) / block_rows * block_rows;
    }
  }
}

inline constexpr int kCountExperts = 1024;

// Local ids of routed expert ids and the routes of every expert in one pass: out[i] = map[slot], slot the id or,
// with a placement table, the first column of its row; -1 for an id outside [0, num_experts) or a negative slot.
// counts[id] grows by the ids found (the caller zeroes it): one histogram per thread block, added at the end.
__global__ void moe_map_count_kernel(
    const int32_t* __restrict__ ids,
    int32_t* __restrict__ out,
    const int32_t* __restrict__ map,
    const int64_t* __restrict__ placement,  // or nullptr
    int placement_stride,
    int32_t* __restrict__ counts,
    int numel,
    int num_experts) {
  __shared__ int32_t found[kCountExperts];
  for (int e = threadIdx.x; e < num_experts; e += blockDim.x) found[e] = 0;
  __syncthreads();
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < numel; i += stride) {
    const int id = ids[i];
    int64_t slot = -1;
    if (id >= 0 && id < num_experts) {
      atomicAdd(&found[id], 1);
      slot = placement != nullptr ? placement[static_cast<int64_t>(id) * placement_stride] : id;
    }
    out[i] = slot >= 0 ? map[slot] : -1;
  }
  __syncthreads();
  for (int e = threadIdx.x; e < num_experts; e += blockDim.x) {
    if (found[e] != 0) atomicAdd(&counts[e], found[e]);
  }
}

}  // namespace device::moe_wgmma

// Host entry of the gather; block_rows is the routing block of the tables.
inline void moe_wna16_wgmma_gather(
    tvm::ffi::TensorView a,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView sorted_token_ids,
    tvm::ffi::TensorView num_tokens_post_padded,
    int64_t route_divisor,
    int64_t num_routes,
    int64_t block_rows) {
  using namespace host;
  namespace wg = device::moe_wgmma;

  auto device = SymbolicDevice{};
  auto size_k = SymbolicSize{"size_k"};
  device.set_options<kDLCUDA>();
  TensorMatcher({-1, size_k}).with_dtype<bf16_t>().with_device(device).verify(a);
  TensorMatcher({-1, size_k}).with_dtype<bf16_t>().with_device(device).verify(out);
  TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(sorted_token_ids);
  TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(num_tokens_post_padded);
  const int64_t k = size_k.unwrap();
  RuntimeCheck(a.is_contiguous() && out.is_contiguous(), "activations must be contiguous");
  RuntimeCheck(k % wg::kStageK == 0 && wg::is_block_rows(block_rows), "unsupported K or routing block");
  RuntimeCheck(route_divisor >= 1 && a.size(0) * route_divisor >= num_routes, "route/row shape mismatch");
  RuntimeCheck(out.size(0) >= sorted_token_ids.size(0), "stage buffer is smaller than the routing table");
  RuntimeCheck(num_routes < (int64_t{1} << 31), "too many routes");
  for (const void* pointer : {a.data_ptr(), out.data_ptr()}) {
    RuntimeCheck(reinterpret_cast<uintptr_t>(pointer) % 16 == 0, "tensors must be 16-byte aligned");
  }

  DLDevice dl_device = device.unwrap();
  int sms = 0;
  RuntimeDeviceCheck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dl_device.device_id));
  cudaStream_t stream = LaunchKernel::resolve_device(dl_device);
  wg::moe_wna16_wgmma_gather_kernel<<<sms * 8, 256, 0, stream>>>(
      static_cast<const uint4*>(a.data_ptr()),
      static_cast<uint4*>(out.data_ptr()),
      static_cast<const int32_t*>(sorted_token_ids.data_ptr()),
      static_cast<const int32_t*>(num_tokens_post_padded.data_ptr()),
      static_cast<int>(sorted_token_ids.size(0) / block_rows * block_rows),
      static_cast<int>(route_divisor),
      static_cast<int>(num_routes),
      static_cast<int>(k),
      static_cast<int>(block_rows));
  RuntimeDeviceCheck(cudaGetLastError());
}

// Host entry of the SwiGLU; the input rows are [position][(gate, up) pairs].
inline void moe_wna16_wgmma_swiglu(
    tvm::ffi::TensorView input,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView sorted_token_ids,
    tvm::ffi::TensorView num_tokens_post_padded,
    int64_t num_routes,
    int64_t block_rows) {
  using namespace host;
  namespace wg = device::moe_wgmma;

  auto device = SymbolicDevice{};
  auto hidden = SymbolicSize{"hidden"};
  device.set_options<kDLCUDA>();
  TensorMatcher({-1, hidden}).with_dtype<bf16_t>().with_device(device).verify(out);
  TensorMatcher({-1, hidden.unwrap() * 2}).with_dtype<bf16_t>().with_device(device).verify(input);
  TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(sorted_token_ids);
  TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(num_tokens_post_padded);
  RuntimeCheck(input.is_contiguous() && out.is_contiguous(), "activations must be contiguous");
  RuntimeCheck(
      hidden.unwrap() % wg::kStageK == 0 && wg::is_block_rows(block_rows), "unsupported hidden size or routing block");
  RuntimeCheck(
      input.size(0) >= sorted_token_ids.size(0) && out.size(0) >= sorted_token_ids.size(0),
      "buffers are smaller than the routing table");
  RuntimeCheck(num_routes < (int64_t{1} << 31), "too many routes");

  DLDevice dl_device = device.unwrap();
  int sms = 0;
  RuntimeDeviceCheck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dl_device.device_id));
  cudaStream_t stream = LaunchKernel::resolve_device(dl_device);
  wg::moe_wna16_wgmma_swiglu_kernel<<<sms * 8, 256, 0, stream>>>(
      input.data_ptr(),
      out.data_ptr(),
      static_cast<const int32_t*>(sorted_token_ids.data_ptr()),
      static_cast<const int32_t*>(num_tokens_post_padded.data_ptr()),
      static_cast<int>(sorted_token_ids.size(0) / block_rows * block_rows),
      static_cast<int>(num_routes),
      static_cast<int>(hidden.unwrap()),
      static_cast<int>(block_rows));
  RuntimeDeviceCheck(cudaGetLastError());
}

// Host entry of the aligner (a PDL launch; 256 threads take up to 512 routes, two each, 1024 threads more).
inline void moe_align_local(
    tvm::ffi::TensorView ids,
    tvm::ffi::TensorView sorted_token_ids,
    tvm::ffi::TensorView expert_ids,
    tvm::ffi::TensorView num_tokens_post_padded,
    int64_t block_size) {
  using namespace host;
  namespace wg = device::moe_wgmma;

  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  for (const auto& table : {ids, sorted_token_ids, expert_ids, num_tokens_post_padded}) {
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(table);
  }
  const int numel = ids.size(0), capacity = sorted_token_ids.size(0), block = block_size;
  RuntimeCheck(
      block > 0 && (block & (block - 1)) == 0 && capacity >= numel + wg::kAlignExperts * (block - 1) &&
          expert_ids.size(0) >= capacity / block,
      "routing block not a power of two or tables too small");
  auto data = [](tvm::ffi::TensorView view) { return static_cast<int32_t*>(view.data_ptr()); };
  LaunchKernel(dim3(1), dim3(numel > 512 ? 1024 : 256), device.unwrap())
      .enable_pdl()(
          wg::moe_align_local_kernel, data(ids), data(sorted_token_ids), data(expert_ids),
          data(num_tokens_post_padded), numel, capacity, block);
}

// Host entry of the row-by-row gather (routing blocks of any size); ends: zeros [experts].
inline void moe_table_rows(
    tvm::ffi::TensorView a,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView sorted_token_ids,
    tvm::ffi::TensorView expert_ids,
    tvm::ffi::TensorView num_tokens_post_padded,
    tvm::ffi::TensorView ends,
    tvm::ffi::TensorView slot_rows,
    int64_t route_divisor,
    int64_t block_rows) {
  using namespace host;
  namespace wg = device::moe_wgmma;

  auto device = SymbolicDevice{};
  auto size_k = SymbolicSize{"size_k"};
  device.set_options<kDLCUDA>();
  for (const auto& rows : {a, out}) {
    TensorMatcher({-1, size_k}).with_dtype<bf16_t>().with_device(device).verify(rows);
    RuntimeCheck(rows.is_contiguous() && reinterpret_cast<uintptr_t>(rows.data_ptr()) % 16 == 0, "unaligned rows");
  }
  for (const auto& table : {sorted_token_ids, expert_ids, num_tokens_post_padded, ends, slot_rows}) {
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(table);
  }
  const int64_t k = size_k.unwrap(), capacity = out.size(0), num_routes = slot_rows.size(0);
  RuntimeCheck(
      k % 8 == 0 && route_divisor >= 1 && a.size(0) * route_divisor >= num_routes && block_rows >= 1 &&
          capacity % block_rows == 0 && sorted_token_ids.size(0) >= capacity &&
          expert_ids.size(0) >= capacity / block_rows && capacity < (int64_t{1} << 31) &&
          num_routes < (int64_t{1} << 31),
      "rows, tables and routes do not fit together");
  auto data = [](tvm::ffi::TensorView view) { return static_cast<int32_t*>(view.data_ptr()); };
  const int block = block_rows;
  LaunchKernel(1024, 256, device.unwrap())(
      wg::moe_table_rows_kernel, static_cast<const uint4*>(a.data_ptr()), static_cast<uint4*>(out.data_ptr()),
      data(sorted_token_ids), data(expert_ids), data(num_tokens_post_padded), data(ends), data(slot_rows),
      static_cast<int>(capacity), static_cast<int>(route_divisor), static_cast<int>(num_routes), static_cast<int>(k),
      block);
  LaunchKernel(1, 1, device.unwrap())(wg::moe_group_ends_kernel, data(ends), static_cast<int>(ends.size(0)), block);
}

// Host entry of the id mapping with route counts; ids, out: [routes]; map: [slots]; counts: [experts].
inline void moe_map_count(
    tvm::ffi::TensorView ids,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView map,
    tvm::ffi::Optional<tvm::ffi::TensorView> placement,
    tvm::ffi::TensorView counts) {
  using namespace host;
  namespace wg = device::moe_wgmma;

  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  for (const auto& table : {ids, out, map, counts}) {
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(table);
  }
  const int64_t numel = ids.size(0), experts = counts.size(0);
  const int64_t* placement_data = nullptr;
  auto width = SymbolicSize{"width"};
  if (placement.has_value()) {
    TensorMatcher({experts, width}).with_dtype<int64_t>().with_device(device).verify(placement.value());
    placement_data = static_cast<const int64_t*>(placement.value().data_ptr());
  }
  RuntimeCheck(
      out.size(0) == numel && numel < (int64_t{1} << 31) && experts <= wg::kCountExperts &&
          (placement_data != nullptr || map.size(0) >= experts),
      "id tables of different sizes, or too many experts");
  if (numel == 0) return;
  auto data = [](tvm::ffi::TensorView view) { return static_cast<int32_t*>(view.data_ptr()); };
  LaunchKernel(128, 256, device.unwrap())(
      wg::moe_map_count_kernel, data(ids), data(out), data(map), placement_data,
      placement_data != nullptr ? static_cast<int>(width.unwrap()) : 0, data(counts), static_cast<int>(numel),
      static_cast<int>(experts));
}

}  // namespace sglang
