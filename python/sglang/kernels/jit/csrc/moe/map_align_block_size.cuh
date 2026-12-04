// Fused local-expert mapping and Marlin MoE block-size alignment kernels.

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <climits>
#include <cstdint>

namespace sglang {

template <typename scalar_t, bool kHasExpertMap>
struct MapAlignSingleTokenParams {
  const scalar_t* __restrict__ topk_ids;   // [1, topk]
  const int32_t* __restrict__ expert_map;  // [global_num_experts] or nullptr
  int32_t* __restrict__ local_topk_ids;    // [1, topk]
  int32_t* __restrict__ sorted_ids;        // [topk * block_size]
  int32_t* __restrict__ expert_ids;        // [topk]
  int32_t* __restrict__ num_post;          // [2]
  int64_t num_global_experts;
  uint32_t topk;
  uint32_t block_size;
};

template <typename scalar_t, bool kHasExpertMap, bool kUsePDL>
__global__ void map_align_single_token_kernel(
    const MapAlignSingleTokenParams<scalar_t, kHasExpertMap> __grid_constant__ params) {
  using namespace device;
  const uint32_t lane = threadIdx.x;
  const uint32_t topk = params.topk;
  const uint32_t bs = params.block_size;

  PDLWaitPrimary<kUsePDL>();

  int32_t lid = INT32_MAX;
  if (lane < topk) {
    const scalar_t gid = params.topk_ids[lane];
    if constexpr (kHasExpertMap) {
      lid = (gid < 0 || static_cast<int64_t>(gid) >= params.num_global_experts)
                ? -1
                : __ldg(&params.expert_map[gid]);
    } else {
      lid = static_cast<int32_t>(gid);
    }
    params.local_topk_ids[lane] = lid;
  }

  uint32_t rank = 0;
  for (uint32_t j = 0; j < topk; ++j) {
    const int32_t other = __shfl_sync(0xffffffff, lid, j);
    if (other < lid || (other == lid && j < lane)) {
      rank++;
    }
  }

  if (lane < topk) {
    params.expert_ids[rank] = lid;
    params.sorted_ids[rank * bs] = static_cast<int32_t>(lane);
  }
  for (uint32_t p = lane; p < topk * bs; p += 32) {
    if (p % bs != 0) {
      params.sorted_ids[p] = static_cast<int32_t>(topk);
    }
  }
  const uint32_t inactive = __ballot_sync(0xffffffff, lane < topk && lid < 0);
  if (lane == 0) {
    *reinterpret_cast<int2*>(params.num_post) = make_int2(topk * bs, __popc(inactive));
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <typename scalar_t, bool kHasExpertMap, bool kUsePDL>
struct FusedMapAlignSingleTokenKernel {
  static constexpr auto kernel = map_align_single_token_kernel<scalar_t, kHasExpertMap, kUsePDL>;

  static void
  run(const tvm::ffi::TensorView topk_ids,
      const tvm::ffi::TensorView expert_map,
      const tvm::ffi::TensorView local_topk_ids,
      const tvm::ffi::TensorView sorted_ids,
      const tvm::ffi::TensorView expert_ids,
      const tvm::ffi::TensorView num_post,
      int64_t block_size) {
    using namespace host;

    auto One_ = SymbolicSize{"one"};
    auto K_ = SymbolicSize{"topk"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({One_, K_}).with_dtype<scalar_t>().with_device(device).verify(topk_ids);
    TensorMatcher({One_, K_}).with_dtype<int32_t>().with_device(device).verify(local_topk_ids);
    TensorMatcher({2}).with_dtype<int32_t>().with_device(device).ensure_alignment(8).verify(num_post);

    const auto topk = static_cast<uint32_t>(K_.unwrap());
    RuntimeCheck(One_.unwrap() == 1, "fused_map_align_single_token requires M == 1");
    RuntimeCheck(topk <= 32, "fused_map_align_single_token requires topk <= 32");
    RuntimeCheck(block_size > 0, "block_size must be positive");
    RuntimeCheck(sorted_ids.size(0) >= static_cast<int64_t>(topk) * block_size);
    RuntimeCheck(expert_ids.size(0) >= static_cast<int64_t>(topk));

    const int32_t* expert_map_ptr = nullptr;
    int64_t num_global_experts = 0;
    if constexpr (kHasExpertMap) {
      auto G_ = SymbolicSize{"num_global_experts"};
      TensorMatcher({G_}).with_dtype<int32_t>().with_device(device).verify(expert_map);
      expert_map_ptr = static_cast<const int32_t*>(expert_map.data_ptr());
      num_global_experts = G_.unwrap();
    }

    const auto params = MapAlignSingleTokenParams<scalar_t, kHasExpertMap>{
        .topk_ids = static_cast<const scalar_t*>(topk_ids.data_ptr()),
        .expert_map = expert_map_ptr,
        .local_topk_ids = static_cast<int32_t*>(local_topk_ids.data_ptr()),
        .sorted_ids = static_cast<int32_t*>(sorted_ids.data_ptr()),
        .expert_ids = static_cast<int32_t*>(expert_ids.data_ptr()),
        .num_post = static_cast<int32_t*>(num_post.data_ptr()),
        .num_global_experts = num_global_experts,
        .topk = topk,
        .block_size = static_cast<uint32_t>(block_size),
    };

    LaunchKernel(1, 32, device.unwrap()).enable_pdl(kUsePDL)(kernel, params);
  }
};

static constexpr int kMaxSmallBuckets = 129;  // num_local_experts <= 128 plus -1 bucket
static constexpr int kHistStride = 132;

template <typename scalar_t, bool kHasExpertMap, bool kUsePDL>
__global__ void fused_map_align_small_kernel(
    const scalar_t* __restrict__ topk_ids,
    const int32_t* __restrict__ expert_map,
    int32_t* __restrict__ local_topk_ids,
    int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ total_tokens_post_pad,
    int64_t num_global_experts,
    int32_t num_buckets,
    int32_t block_size,
    int32_t numel,
    int32_t max_num_tokens_padded) {
  using namespace device;

  extern __shared__ int32_t smem[];
  int32_t* s_hist = smem;
  int32_t* s_prefix = s_hist + kHistStride;
  uint16_t* s_rank = reinterpret_cast<uint16_t*>(s_prefix + kHistStride);
  uint8_t* s_bucket = reinterpret_cast<uint8_t*>(s_rank + ((numel + 1) & ~1));

  const int tid = threadIdx.x;

  PDLWaitPrimary<kUsePDL>();

  if (tid < num_buckets) {
    s_hist[tid] = 0;
  }
  __syncthreads();

  // Map to local experts, build per-bucket counts, and assign intra-bucket rank.
  // Warp-level aggregation collapses shared-memory atomics (critical when EP drops ~7/8 tokens).
  for (int base = 0; base < numel; base += 256) {
    const int i = base + tid;
    const bool valid = (i < numel);
    int32_t bucket = -1;
    if (valid) {
      const scalar_t gid = topk_ids[i];
      int32_t lid;
      if constexpr (kHasExpertMap) {
        lid = (gid < 0 || static_cast<int64_t>(gid) >= num_global_experts)
                  ? -1
                  : __ldg(&expert_map[gid]);
      } else {
        lid = static_cast<int32_t>(gid);
      }
      local_topk_ids[i] = lid;
      bucket = lid + 1;
      if (bucket < 0 || bucket >= num_buckets) {
        bucket = 0;
      }
      s_bucket[i] = static_cast<uint8_t>(bucket);
    }

    const uint32_t peers = __match_any_sync(0xffffffff, bucket);
    if (valid) {
      const uint32_t lane = static_cast<uint32_t>(tid) & 31u;
      const uint32_t leader = static_cast<uint32_t>(__ffs(peers) - 1);
      const uint32_t intra = static_cast<uint32_t>(__popc(peers & ((1u << lane) - 1)));
      int32_t warp_base = 0;
      if (lane == leader) {
        warp_base = atomicAdd(&s_hist[bucket], static_cast<int32_t>(__popc(peers)));
      }
      warp_base = __shfl_sync(peers, warp_base, leader);
      s_rank[i] = static_cast<uint16_t>(warp_base + intra);
    }
  }
  __syncthreads();

  // Warp 0 scans padded bucket counts while warps 1..7 pre-fill sorted_token_ids with numel.
  if (tid < 32) {
    int32_t running = 0;
    for (int base = 0; base < num_buckets; base += 32) {
      const int b = base + tid;
      const int32_t val =
          (b < num_buckets) ? (((s_hist[b] + block_size - 1) / block_size) * block_size) : 0;
      int32_t incl = val;
#pragma unroll
      for (int offset = 1; offset < 32; offset <<= 1) {
        const int32_t up = __shfl_up_sync(0xffffffff, incl, offset);
        if (tid >= offset) {
          incl += up;
        }
      }
      const int32_t excl = incl - val;
      if (b < num_buckets) {
        s_prefix[b] = running + excl;
      }
      running += __shfl_sync(0xffffffff, incl, 31);
    }
    if (tid == 0) {
      s_prefix[num_buckets] = running;
      const int32_t inactive_blocks = s_prefix[1] / block_size;
      *reinterpret_cast<int2*>(total_tokens_post_pad) = make_int2(running, inactive_blocks);
    }
  } else {
    const int4 fill_vec = make_int4(numel, numel, numel, numel);
    int4* out_vec = reinterpret_cast<int4*>(sorted_token_ids);
    const int total_vecs = max_num_tokens_padded >> 2;
    for (int v = tid - 32; v < total_vecs; v += 224) {
      out_vec[v] = fill_vec;
    }
  }
  __syncthreads();

  // Scatter token indices and populate block expert_ids.
  for (int i = tid; i < numel; i += 256) {
    const int b = static_cast<int>(s_bucket[i]);
    sorted_token_ids[s_prefix[b] + static_cast<int>(s_rank[i])] = i;
  }
  const int32_t num_blocks = s_prefix[num_buckets] / block_size;
  for (int32_t blk = tid; blk < num_blocks; blk += 256) {
    const int32_t block_start = blk * block_size;
    int left = 0;
    int right = num_buckets;
    while (left < right) {
      const int mid = (left + right) >> 1;
      if (s_prefix[mid] <= block_start) {
        left = mid + 1;
      } else {
        right = mid;
      }
    }
    expert_ids[blk] = left - 2;
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <typename scalar_t, bool kHasExpertMap, bool kUsePDL>
struct FusedMapAlignSmallKernel {
  static constexpr auto kernel = fused_map_align_small_kernel<scalar_t, kHasExpertMap, kUsePDL>;

  static void
  run(const tvm::ffi::TensorView topk_ids,
      const tvm::ffi::TensorView expert_map,
      const tvm::ffi::TensorView local_topk_ids,
      const tvm::ffi::TensorView sorted_ids,
      const tvm::ffi::TensorView expert_ids,
      const tvm::ffi::TensorView num_post,
      int64_t num_local_experts,
      int64_t block_size,
      int64_t max_num_tokens_padded) {
    using namespace host;

    auto M_ = SymbolicSize{"num_tokens"};
    auto K_ = SymbolicSize{"topk"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({M_, K_}).with_dtype<scalar_t>().with_device(device).verify(topk_ids);
    TensorMatcher({M_, K_}).with_dtype<int32_t>().with_device(device).verify(local_topk_ids);
    TensorMatcher({2}).with_dtype<int32_t>().with_device(device).ensure_alignment(8).verify(num_post);

    const int64_t numel64 = M_.unwrap() * K_.unwrap();
    const int64_t num_buckets = num_local_experts + 1;
    RuntimeCheck(numel64 > 0 && numel64 <= 4096, "fused_map_align_small requires 0 < numel <= 4096");
    RuntimeCheck(num_buckets >= 2 && num_buckets <= kMaxSmallBuckets, "too many local experts for small align");
    RuntimeCheck(block_size > 0 && (max_num_tokens_padded % 4 == 0));
    RuntimeCheck(sorted_ids.size(0) >= max_num_tokens_padded);

    const int32_t* expert_map_ptr = nullptr;
    int64_t num_global_experts = 0;
    if constexpr (kHasExpertMap) {
      auto G_ = SymbolicSize{"num_global_experts"};
      TensorMatcher({G_}).with_dtype<int32_t>().with_device(device).verify(expert_map);
      expert_map_ptr = static_cast<const int32_t*>(expert_map.data_ptr());
      num_global_experts = G_.unwrap();
    }

    const int32_t numel = static_cast<int32_t>(numel64);
    const size_t smem_bytes =
        static_cast<size_t>(kHistStride * 2) * sizeof(int32_t) +
        static_cast<size_t>((numel + 1) & ~1) * sizeof(uint16_t) +
        static_cast<size_t>(numel) * sizeof(uint8_t);

    LaunchKernel(dim3(1), dim3(256), device.unwrap(), smem_bytes).enable_pdl(kUsePDL)(
        kernel,
        static_cast<const scalar_t*>(topk_ids.data_ptr()),
        expert_map_ptr,
        static_cast<int32_t*>(local_topk_ids.data_ptr()),
        static_cast<int32_t*>(sorted_ids.data_ptr()),
        static_cast<int32_t*>(expert_ids.data_ptr()),
        static_cast<int32_t*>(num_post.data_ptr()),
        num_global_experts,
        static_cast<int32_t>(num_buckets),
        static_cast<int32_t>(block_size),
        numel,
        static_cast<int32_t>(max_num_tokens_padded));
  }
};

template <typename scalar_t, bool kUsePDL>
__global__ void map_topk_ids_kernel(
    const scalar_t* __restrict__ topk_ids,
    const int32_t* __restrict__ expert_map,
    int32_t* __restrict__ local_topk_ids,
    int64_t num_global_experts,
    int64_t numel) {
  using namespace device;
  PDLWaitPrimary<kUsePDL>();
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < numel) {
    const scalar_t gid = topk_ids[idx];
    local_topk_ids[idx] =
        (gid < 0 || static_cast<int64_t>(gid) >= num_global_experts) ? -1 : __ldg(&expert_map[gid]);
  }
  PDLTriggerSecondary<kUsePDL>();
}

template <typename scalar_t, bool kUsePDL>
struct MapTopkIdsKernel {
  static constexpr auto kernel = map_topk_ids_kernel<scalar_t, kUsePDL>;

  static void
  run(const tvm::ffi::TensorView topk_ids,
      const tvm::ffi::TensorView expert_map,
      const tvm::ffi::TensorView local_topk_ids) {
    using namespace host;

    auto M_ = SymbolicSize{"num_tokens"};
    auto K_ = SymbolicSize{"topk"};
    auto G_ = SymbolicSize{"num_global_experts"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({M_, K_}).with_dtype<scalar_t>().with_device(device).verify(topk_ids);
    TensorMatcher({G_}).with_dtype<int32_t>().with_device(device).verify(expert_map);
    TensorMatcher({M_, K_}).with_dtype<int32_t>().with_device(device).verify(local_topk_ids);

    const int64_t numel = M_.unwrap() * K_.unwrap();
    if (numel == 0) {
      return;
    }
    const int64_t grid = (numel + 255) / 256;
    LaunchKernel(static_cast<uint32_t>(grid), 256, device.unwrap()).enable_pdl(kUsePDL)(
        kernel,
        static_cast<const scalar_t*>(topk_ids.data_ptr()),
        static_cast<const int32_t*>(expert_map.data_ptr()),
        static_cast<int32_t*>(local_topk_ids.data_ptr()),
        G_.unwrap(),
        numel);
  }
};

}  // namespace sglang
