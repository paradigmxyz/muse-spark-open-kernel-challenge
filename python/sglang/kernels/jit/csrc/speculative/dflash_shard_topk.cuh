#pragma once

#include <sgl_kernel/tensor.h>

namespace dflash_shard_topk {
constexpr int kThreads = 1024;
constexpr int kWarps = kThreads / 32;
constexpr int kCapacity = 1024;

template <typename T>
SGL_DEVICE float to_float(T v);
template <>
SGL_DEVICE float to_float<float>(float v) {
  return v;
}
template <>
SGL_DEVICE float to_float<__nv_bfloat16>(__nv_bfloat16 v) {
  return __bfloat162float(v);
}

SGL_DEVICE uint32_t ordered_bits(float v) {
  const uint32_t u = __float_as_uint(v);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
SGL_DEVICE float from_ordered_bits(uint32_t o) {
  return __uint_as_float((o & 0x80000000u) ? (o & 0x7fffffffu) : ~o);
}

SGL_DEVICE uint64_t make_key(float v, uint32_t col) {
  return (static_cast<uint64_t>(ordered_bits(v)) << 32) | static_cast<uint64_t>(~col);
}

struct Params {
  const void* logits;
  int64_t row_stride;
  int n;
  int k;
  int64_t vocab_start;
  float* out_vals;
  int64_t* out_ids;
};

SGL_DEVICE uint32_t block_sum(uint32_t v, uint32_t* s_red) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  __syncthreads();
  if (lane == 0) s_red[warp] = v;
  __syncthreads();
  uint32_t total = 0;
  for (int w = 0; w < kWarps; ++w) total += s_red[w];
  return total;
}

template <typename T>
__global__ void __launch_bounds__(kThreads) shard_topk_kernel(const Params p) {
  __shared__ uint64_t s_keys[kCapacity];
  __shared__ uint64_t s_warp_max[kWarps];
  __shared__ uint32_t s_red[kWarps];
  __shared__ uint64_t s_bound;
  __shared__ uint32_t s_count;

  const int row = blockIdx.x;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const T* x = static_cast<const T*>(p.logits) + static_cast<int64_t>(row) * p.row_stride;
  const int n = p.n, k = p.k;
  const auto key_at = [&](int c) { return make_key(to_float<T>(x[c]), static_cast<uint32_t>(c)); };

  uint64_t local_max = 0;
#pragma unroll 4
  for (int c = tid; c < n; c += kThreads) {
    const uint64_t key = key_at(c);
    local_max = key > local_max ? key : local_max;
  }
  for (int o = 16; o > 0; o >>= 1) {
    const uint64_t other = __shfl_xor_sync(0xffffffffu, local_max, o);
    local_max = other > local_max ? other : local_max;
  }
  if (lane == 0) s_warp_max[warp] = local_max;
  if (tid == 0) {
    s_bound = 0;
    s_count = 0;
  }
  __syncthreads();
  if (tid < kWarps) {
    const uint64_t mine = s_warp_max[tid];
    int rank = 0;
    for (int w = 0; w < kWarps; ++w) rank += s_warp_max[w] > mine ? 1 : 0;
    if (rank == k - 1) s_bound = mine;
  }
  __syncthreads();
  uint64_t bound = s_bound;

#pragma unroll 4
  for (int c = tid; c < n; c += kThreads) {
    const uint64_t key = key_at(c);
    if (key >= bound) {
      const uint32_t slot = atomicAdd(&s_count, 1u);
      if (slot < kCapacity) s_keys[slot] = key;
    }
  }
  __syncthreads();
  uint32_t count = s_count;
  if (count > kCapacity) {
    uint64_t prefix = 0;
    for (int bit = 63; bit >= 0; --bit) {
      const uint64_t trial = prefix | (1ull << bit);
      uint32_t mine = 0;
      for (int c = tid; c < n; c += kThreads) {
        mine += key_at(c) >= trial ? 1u : 0u;
      }
      if (block_sum(mine, s_red) >= static_cast<uint32_t>(k)) prefix = trial;
    }
    bound = prefix;
    __syncthreads();
    if (tid == 0) s_count = 0;
    __syncthreads();
    for (int c = tid; c < n; c += kThreads) {
      const uint64_t key = key_at(c);
      if (key >= bound) s_keys[atomicAdd(&s_count, 1u)] = key;
    }
    __syncthreads();
    count = s_count;
  }

  for (uint32_t i = tid; i < count; i += kThreads) {
    const uint64_t key = s_keys[i];
    uint32_t rank = 0;
    for (uint32_t j = 0; j < count; ++j) rank += s_keys[j] > key ? 1u : 0u;
    if (rank < static_cast<uint32_t>(k)) {
      const int64_t out = static_cast<int64_t>(row) * k + rank;
      p.out_vals[out] = from_ordered_bits(static_cast<uint32_t>(key >> 32));
      p.out_ids[out] = static_cast<int64_t>(~static_cast<uint32_t>(key)) + p.vocab_start;
    }
  }
}

template <typename T>
inline cudaError_t launch(const Params& p, int rows, cudaStream_t stream) {
  shard_topk_kernel<T><<<rows, kThreads, 0, stream>>>(p);
  return cudaGetLastError();
}

}

namespace sglang {
using tvm::ffi::TensorView;
inline void dflash_shard_topk(TensorView logits, TensorView vals, TensorView ids, int64_t vocab_start) {
  using namespace host;
  const int64_t rows = logits.size(0), n = logits.size(1), k = vals.size(1);
  RuntimeCheck(n <= 0x7fffffff, "dflash_shard_topk: row too long");
  if (rows == 0) return;

  const dflash_shard_topk::Params params{logits.data_ptr(), logits.stride(0), static_cast<int>(n), static_cast<int>(k),
      vocab_start, static_cast<float*>(vals.data_ptr()), static_cast<int64_t*>(ids.data_ptr())};
  const auto stream = LaunchKernel::resolve_device(logits.device());
  const bool is_bf16 = logits.dtype().code == kDLBfloat;
  const int r = static_cast<int>(rows);
  const cudaError_t status = is_bf16 ? dflash_shard_topk::launch<__nv_bfloat16>(params, r, stream)
                                     : dflash_shard_topk::launch<float>(params, r, stream);
  RuntimeCheck(status == cudaSuccess, "dflash_shard_topk: launch failed: ", cudaGetErrorString(status));
}

}
