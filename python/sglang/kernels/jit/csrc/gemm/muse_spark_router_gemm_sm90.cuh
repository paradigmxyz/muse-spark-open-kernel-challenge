// MuseSpark decode router on SM90: logits[T, 256] = x[T, 8192] @ w[256, 8192]^T in FP32, for
// 1 <= T <= 32, with x in BF16 and the FP32 weight split into BF16 hi + lo halves.
//
// The weight is read in the fragment order made by `pack_router_weight` in
// muse_spark_router_gemm_sm90.py: every 16-byte load lands straight in the A operand of an
// m16n8k16 mma.sync, so there is no shared-memory staging. One cluster of 16 CTAs owns one block
// of 16 experts; each of the 8 warps of each CTA owns one 64-wide K tile (16 x 8 x 64 = 8192).
// Each CTA adds its warps' sums, then pushes them with st.async into one of 8 owner CTAs of the
// cluster, which add the 16 pieces in rank order and store the logits. The summation order is
// fixed, so results are deterministic.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>

#include <algorithm>
#include <cstdint>

namespace sglang {

namespace muse_spark_router_gemm {

inline constexpr int kHidden = 8192;
inline constexpr int kExperts = 256;
inline constexpr int kMaxTokens = 32;
inline constexpr int kClusterSize = 16;
inline constexpr int kWarps = 8;
inline constexpr int kOwners = 8;
inline constexpr int kKTiles = kHidden / 64;
inline constexpr int kRowBlocks = kExperts / 16;
inline constexpr int64_t kPackedElems = int64_t{2} * kExperts * kHidden;
inline constexpr int kMaxDevices = 64;

static_assert(kKTiles == kClusterSize * kWarps, "one 64-wide K tile per warp");
static_assert(kOwners <= kClusterSize, "owners are cluster ranks");

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// The weight is streamed once per call; keeping it out of L1 leaves L1 to x, which all 16 row
// blocks re-read.
__device__ __forceinline__ uint4 load_streaming(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ uint4 load_readonly(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ void mbarrier_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes)
               : "memory");
}

// Remote st.async completions release at cluster scope, so the receiving wait acquires there.
__device__ __forceinline__ void mbarrier_wait_cluster(uint32_t bar, uint32_t parity) {
  uint32_t done = 0;
  while (!done) {
    asm volatile(
        "{\n.reg .pred p;\n"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n"
        "selp.u32 %0, 1, 0, p;\n}"
        : "=r"(done)
        : "r"(bar), "r"(parity)
        : "memory");
  }
}

// The initialized barrier must be visible to the cluster and to the async proxy, which
// completes st.async transactions, before any push can land on it.
__device__ __forceinline__ void fence_mbarrier_init() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

__device__ __forceinline__ void cluster_arrive_relaxed() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}

__device__ __forceinline__ void cluster_wait() {
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

__device__ __forceinline__ uint32_t map_to_rank(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}

__device__ __forceinline__ void store_async(uint32_t remote_addr, float4 v, uint32_t remote_bar) {
  asm volatile(
      "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 "
      "[%0], {%1, %2, %3, %4}, [%5];"
      :
      : "r"(remote_addr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(remote_bar)
      : "memory");
}

__device__ __forceinline__ void mma_bf16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <int kTokenGroups>
constexpr int smem_bytes() {
  constexpr int items = kTokenGroups * 32;
  return (kClusterSize * (items / kOwners) + kWarps * items) * 16 + 16;
}

// kTokenGroups groups of 8 tokens (one mma N tile each). Output item i = n * 32 + l is the C
// fragment of lane l for token group n: experts 16 * row_block + (l >> 2) and + 8, tokens
// 8 * n + 2 * (l & 3) and + 1.
template <int kTokenGroups>
__global__ void __launch_bounds__(kWarps * 32) router_gemm_kernel(
    const uint4* __restrict__ w_packed,
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ out,
    int num_tokens) {
  constexpr int kItems = kTokenGroups * 32;
  constexpr int kOwn = kItems / kOwners;
  static_assert(kItems % kOwners == 0 && kItems <= kWarps * 32, "bad token group count");

  extern __shared__ __align__(16) unsigned char smem[];
  float4* recv = reinterpret_cast<float4*>(smem);
  float4* part = recv + kClusterSize * kOwn;
  const uint32_t recv_bar = smem_addr(part + kWarps * kItems);
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int rank = static_cast<int>(blockIdx.x) % kClusterSize;
  const int row_block = static_cast<int>(blockIdx.x) / kClusterSize;
  const int k_tile = rank * kWarps + warp;
  const bool owner = rank < kOwners;

  // Fragments 0-3 are the hi tiles of the four 16-wide K chunks, 4-7 the lo tiles.
  uint4 w[8];
  const uint4* w_tile =
      w_packed + static_cast<size_t>(row_block * kKTiles + k_tile) * 8 * 32;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    w[j] = load_streaming(w_tile + j * 32 + lane);
  }
  // The packing permutes K inside a tile so that a lane's B operands for all four chunks are
  // 16 contiguous x values. Rows past num_tokens read the last row; their sums are not stored.
  uint4 xv[kTokenGroups][2];
#pragma unroll
  for (int n = 0; n < kTokenGroups; ++n) {
    const int t = min(n * 8 + (lane >> 2), num_tokens - 1);
    const __nv_bfloat16* p =
        x + static_cast<size_t>(t) * kHidden + k_tile * 64 + (lane & 3) * 16;
    xv[n][0] = load_readonly(p);
    xv[n][1] = load_readonly(p + 8);
  }

  if (owner && tid == 0) {
    mbarrier_init(recv_bar, 1);
    fence_mbarrier_init();
    // A peer's push may complete before this expect; the phase still cannot complete early,
    // since its pending arrival count stays 1 until this arrive.
    mbarrier_arrive_expect_tx(recv_bar, (kClusterSize - 1) * kOwn * 16);
  }
  __syncwarp();
  // Every receive barrier is initialized before any CTA of the cluster pushes into it.
  cluster_arrive_relaxed();

  float acc[2][kTokenGroups][4] = {};
#pragma unroll
  for (int n = 0; n < kTokenGroups; ++n) {
    const uint32_t b[8] = {
        xv[n][0].x, xv[n][0].y, xv[n][0].z, xv[n][0].w,
        xv[n][1].x, xv[n][1].y, xv[n][1].z, xv[n][1].w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      mma_bf16(acc[0][n], reinterpret_cast<const uint32_t*>(&w[q]), b[2 * q], b[2 * q + 1]);
      mma_bf16(acc[1][n], reinterpret_cast<const uint32_t*>(&w[4 + q]), b[2 * q], b[2 * q + 1]);
    }
  }
#pragma unroll
  for (int n = 0; n < kTokenGroups; ++n) {
    part[warp * kItems + n * 32 + lane] = make_float4(
        acc[0][n][0] + acc[1][n][0],
        acc[0][n][1] + acc[1][n][1],
        acc[0][n][2] + acc[1][n][2],
        acc[0][n][3] + acc[1][n][3]);
  }
  __syncthreads();
  cluster_wait();

  if (tid < kItems) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int k = 0; k < kWarps; ++k) {
      const float4 u = part[k * kItems + tid];
      v.x += u.x;
      v.y += u.y;
      v.z += u.z;
      v.w += u.w;
    }
    // Slot (rank, tid % kOwn) of owner tid / kOwn has this one writer. The PTX ISA does not say
    // st.async may target the issuing CTA, so the own share is a plain shared store.
    const int dst = tid / kOwn;
    const int slot = rank * kOwn + tid % kOwn;
    if (dst == rank) {
      recv[slot] = v;
    } else {
      store_async(map_to_rank(smem_addr(recv + slot), dst), v, map_to_rank(recv_bar, dst));
    }
  }
  __syncthreads();
  if (owner && tid < kOwn) {
    mbarrier_wait_cluster(recv_bar, 0);
  }
  __syncwarp();
  // The exit barrier keeps every CTA alive until its pushes have landed: an owner arrives only
  // after its receive wait saw all bytes pushed into it, and no CTA leaves before all arrive.
  cluster_arrive_relaxed();
  if (owner && tid < kOwn) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int r = 0; r < kClusterSize; ++r) {
      const float4 u = recv[r * kOwn + tid];
      v.x += u.x;
      v.y += u.y;
      v.z += u.z;
      v.w += u.w;
    }
    const int i = rank * kOwn + tid;
    const int l = i & 31;
    const int expert = row_block * 16 + (l >> 2);
    const int t = (i >> 5) * 8 + 2 * (l & 3);
    if (t < num_tokens) {
      out[static_cast<size_t>(t) * kExperts + expert] = v.x;
      out[static_cast<size_t>(t) * kExperts + expert + 8] = v.z;
    }
    if (t + 1 < num_tokens) {
      out[static_cast<size_t>(t + 1) * kExperts + expert] = v.y;
      out[static_cast<size_t>(t + 1) * kExperts + expert + 8] = v.w;
    }
  }
  cluster_wait();
}

// A 16-CTA cluster is non-portable, so the attribute is set once per device and kernel before
// the first launch, which keeps that host call out of CUDA graph capture.
template <int kTokenGroups>
inline void launch(
    const uint4* w_packed, const __nv_bfloat16* x, float* out, int num_tokens, DLDevice device) {
  static bool configured[kMaxDevices] = {};
  const int id = device.device_id;
  host::RuntimeCheck(id < kMaxDevices, "device id ", id, " out of range");
  if (!configured[id]) {
    host::RuntimeDeviceCheck(cudaFuncSetAttribute(
        router_gemm_kernel<kTokenGroups>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
    configured[id] = true;
  }
  constexpr int kSmem = smem_bytes<kTokenGroups>();
  host::LaunchKernel(dim3(kRowBlocks * kClusterSize), dim3(kWarps * 32), device, kSmem)
      .enable_cluster(dim3(kClusterSize))(
          router_gemm_kernel<kTokenGroups>, w_packed, x, out, num_tokens);
}

}  // namespace muse_spark_router_gemm

void muse_spark_router_gemm_sm90(
    tvm::ffi::TensorView x,         // [T, 8192] bf16, 1 <= T <= 32
    tvm::ffi::TensorView w_packed,  // [2 * 256 * 8192] bf16 from pack_router_weight
    tvm::ffi::TensorView out) {     // [T, 256] fp32
  using namespace host;
  namespace k = muse_spark_router_gemm;

  SymbolicSize T{"num_tokens"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();
  TensorMatcher({T, k::kHidden}).with_dtype<bf16_t>().with_device(device_).verify(x);
  TensorMatcher({k::kPackedElems}).with_dtype<bf16_t>().with_device(device_).verify(w_packed);
  TensorMatcher({T, k::kExperts}).with_dtype<fp32_t>().with_device(device_).verify(out);

  const int num_tokens = static_cast<int>(T.unwrap());
  RuntimeCheck(num_tokens <= k::kMaxTokens, "num_tokens ", num_tokens, " above ", k::kMaxTokens);
  if (num_tokens == 0) {
    return;
  }
  const DLDevice device = device_.unwrap();
  const auto* wp = static_cast<const uint4*>(w_packed.data_ptr());
  const auto* xp = static_cast<const __nv_bfloat16*>(x.data_ptr());
  auto* op = static_cast<float*>(out.data_ptr());
  if (num_tokens <= 8) {
    k::launch<1>(wp, xp, op, num_tokens, device);
  } else if (num_tokens <= 16) {
    k::launch<2>(wp, xp, op, num_tokens, device);
  } else {
    k::launch<4>(wp, xp, op, num_tokens, device);
  }
}

}  // namespace sglang
