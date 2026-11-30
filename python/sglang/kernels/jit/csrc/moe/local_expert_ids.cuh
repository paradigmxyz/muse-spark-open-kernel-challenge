#pragma once

#include <sgl_kernel/tensor.h>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <limits>

namespace sglang::moe {

template <typename T>
struct LocalExpertIds {
  const T* global_ids;
  int32_t* local_ids;
  int64_t slot_stride;
  int64_t row_gap;
  uint32_t topk;
  int32_t start;
  int32_t end;

  static LocalExpertIds make(
      const tvm::ffi::TensorView global,
      const tvm::ffi::TensorView local,
      int32_t start,
      int32_t count,
      host::SymbolicDevice& device) {
    host::RuntimeCheck(
        start >= 0 && count > 0 && start <= std::numeric_limits<int32_t>::max() - count,
        "Invalid local expert range");
    auto tokens = host::SymbolicSize{"tokens"};
    auto topk = host::SymbolicSize{"topk"};
    host::TensorMatcher({tokens, topk}).with_strides({-1, -1}).with_dtype<T>().with_device(device).verify(global);
    host::TensorMatcher({tokens, topk}).with_dtype<int32_t>().with_device(device).verify(local);
    return {
        static_cast<const T*>(global.data_ptr()),
        static_cast<int32_t*>(local.data_ptr()),
        global.stride(1),
        global.stride(0) - topk.unwrap() * global.stride(1),
        static_cast<uint32_t>(topk.unwrap()),
        start,
        start + count,
    };
  }

  template <bool kSingleToken = false>
  __device__ __forceinline__ int32_t load(uint32_t i) const {
    int64_t offset = i * slot_stride;
    if constexpr (!kSingleToken) {
      if (row_gap != 0) offset += (i / topk) * row_gap;
    }
    const T id = global_ids[offset];
    return id >= start && id < end ? static_cast<int32_t>(id - start) : -1;
  }

  template <bool kSingleToken = false>
  __device__ __forceinline__ int32_t load_and_store(uint32_t i) const {
    const int32_t id = load<kSingleToken>(i);
    local_ids[i] = id;
    return id;
  }
};

template <typename T>
struct AdaptiveLocalExpertIds : LocalExpertIds<T> {
  int32_t* selected_block_size;

  __device__ __forceinline__ int32_t select_block_size(
      const int32_t* counts, int32_t num_buckets, int32_t num_tokens, int32_t fallback) const {
    int32_t local_routes = 0;
    int32_t largest_expert = 0;
    for (int32_t bucket = 1; bucket < num_buckets; ++bucket) {
      local_routes += counts[bucket];
      largest_expert = max(largest_expert, counts[bucket]);
    }
    const int32_t selected = local_routes * 2 <= num_tokens * 3 && largest_expert <= 32 ? 32 : fallback;
    *selected_block_size = selected;
    return selected;
  }
};

inline void check_local_align_outputs(
    const tvm::ffi::TensorView sorted_ids,
    const tvm::ffi::TensorView expert_ids,
    const tvm::ffi::TensorView num_post,
    int64_t max_padded,
    int32_t block_size,
    host::SymbolicDevice& device,
    int64_t max_blocks = -1) {
  using namespace host;
  if (max_blocks < 0) max_blocks = (max_padded + block_size - 1) / block_size;
  RuntimeCheck(max_padded <= std::numeric_limits<int32_t>::max(), "Route table is too large");
  TensorMatcher({max_padded}).with_dtype<int32_t>().with_device(device).verify(sorted_ids);
  TensorMatcher({max_blocks}).with_dtype<int32_t>().with_device(device).verify(expert_ids);
  TensorMatcher({2}).with_dtype<int32_t>().with_device(device).ensure_alignment(8).verify(num_post);
}

}  // namespace sglang::moe
