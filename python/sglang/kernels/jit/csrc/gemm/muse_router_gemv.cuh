// Muse Spark router logits at decode sizes: out[M, 256] = x[M, 8192] @ w[256, 8192]^T in FP32 (M <= 8).
// Grid = 16 K-splits x 8 expert tiles of 32 rows; each block streams 64 KB of the FP32 weight with coalesced
// float4 loads along K. The last block of each expert tile sums the 16 partials in a fixed order (deterministic).
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_runtime.h>

#include <cstdint>

namespace muse_router_gemv {

constexpr int kN = 256, kK = 8192, kSplits = 16, kKC = kK / kSplits, kRowsPerTile = 32, kTiles = kN / kRowsPerTile;
constexpr int kThreads = 256, kWarps = kThreads / 32, kRowsPerWarp = kRowsPerTile / kWarps;
constexpr int kVecPerLane = kKC / 4 / 32;  // float4 loads per lane per row

template <int M>
__global__ void __launch_bounds__(kThreads) router_gemv_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                                               float* __restrict__ part, unsigned* __restrict__ counters,
                                                               float* __restrict__ out) {
  __shared__ float4 xs[M][kKC / 4];
  __shared__ bool last;
  const int split = blockIdx.x, tile = blockIdx.y;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int k0 = split * kKC;
  for (int e = threadIdx.x; e < M * (kKC / 4); e += kThreads) {
    const int m = e / (kKC / 4), v = e % (kKC / 4);
    xs[m][v] = __ldg(reinterpret_cast<const float4*>(x + (size_t)m * kK + k0) + v);
  }
  __syncthreads();
  float4 wv[kRowsPerWarp][kVecPerLane];
#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r) {
    const int n = tile * kRowsPerTile + warp * kRowsPerWarp + r;
    const float4* wr = reinterpret_cast<const float4*>(w + (size_t)n * kK + k0);
#pragma unroll
    for (int i = 0; i < kVecPerLane; ++i) wv[r][i] = __ldg(wr + lane + 32 * i);
  }
#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r) {
    const int n = tile * kRowsPerTile + warp * kRowsPerWarp + r;
#pragma unroll
    for (int m = 0; m < M; ++m) {
      float acc = 0.f;
#pragma unroll
      for (int i = 0; i < kVecPerLane; ++i) {
        const float4 a = xs[m][lane + 32 * i], b = wv[r][i];
        acc = fmaf(a.x, b.x, acc);
        acc = fmaf(a.y, b.y, acc);
        acc = fmaf(a.z, b.z, acc);
        acc = fmaf(a.w, b.w, acc);
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
      if (lane == 0) part[((size_t)split * M + m) * kN + n] = acc;
    }
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) last = atomicAdd(counters + tile, 1u) == kSplits - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  if (threadIdx.x < M * kRowsPerTile) {
    const int m = threadIdx.x / kRowsPerTile, n = tile * kRowsPerTile + threadIdx.x % kRowsPerTile;
    float s = 0.f;
#pragma unroll
    for (int sp = 0; sp < kSplits; ++sp) s += __ldcg(part + ((size_t)sp * M + m) * kN + n);
    out[(size_t)m * kN + n] = s;
  }
  if (threadIdx.x == 0) counters[tile] = 0u;
}

}  // namespace muse_router_gemv

namespace sglang {

template <int M>
inline void muse_router_gemv_run(tvm::ffi::TensorView x, tvm::ffi::TensorView w, tvm::ffi::TensorView part,
                                 tvm::ffi::TensorView counters, tvm::ffi::TensorView out) {
  using namespace host;
  using namespace muse_router_gemv;
  SymbolicSize Mx{"tokens"}, N{"experts"}, K{"k"}, P{"partials"}, T{"tiles"};
  SymbolicDevice device;
  device.set_options<kDLCUDA>();
  TensorMatcher({Mx, K}).with_dtype<float>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(x);
  TensorMatcher({N, K}).with_dtype<float>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(w);
  TensorMatcher({P}).with_dtype<float>().with_device<kDLCUDA>(device).verify(part);
  TensorMatcher({T}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(counters);
  TensorMatcher({Mx, N}).with_dtype<float>().with_device<kDLCUDA>(device).verify(out);
  RuntimeCheck(Mx.unwrap() == M && N.unwrap() == kN && K.unwrap() == kK, "muse_router_gemv: shape mismatch");
  RuntimeCheck(P.unwrap() >= (int64_t)kSplits * M * kN && T.unwrap() == kTiles, "muse_router_gemv: workspace size");
  LaunchKernel(dim3(kSplits, kTiles), kThreads, device.unwrap(), 0)(
      router_gemv_kernel<M>, static_cast<const float*>(x.data_ptr()), static_cast<const float*>(w.data_ptr()),
      static_cast<float*>(part.data_ptr()), static_cast<unsigned*>(counters.data_ptr()),
      static_cast<float*>(out.data_ptr()));
}

}  // namespace sglang
