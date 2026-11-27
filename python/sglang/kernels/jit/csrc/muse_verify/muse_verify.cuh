// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 SGLang Team. All Rights Reserved.
// Credits and sources: see the notes in muse_verify/common.cuh.
// Launchers of the Muse verify attention kernels.

#pragma once

#include "common.cuh"
#include "full.cuh"
#include "sliding.cuh"
#include "sliding_single.cuh"

#include <stdexcept>
#include <string>

namespace sglang {
namespace muse_verify {

inline Params make_params(tvm::ffi::TensorView qkv, tvm::ffi::TensorView cache_seqlens, tvm::ffi::TensorView cache_loc,
                          tvm::ffi::TensorView k_cache, tvm::ffi::TensorView v_cache, tvm::ffi::TensorView page_table,
                          tvm::ffi::TensorView out, double scale_log2) {
  Params p = {};
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.cache_seqlens = reinterpret_cast<const int*>(cache_seqlens.data_ptr());
  p.cache_loc = reinterpret_cast<const int64_t*>(cache_loc.data_ptr());
  p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  p.page_table = reinterpret_cast<const int*>(page_table.data_ptr());
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.batch = static_cast<int>(page_table.size(0));
  p.page_stride = static_cast<int>(page_table.stride(0));
  p.scale_log2 = static_cast<float>(scale_log2);
  return p;
}

// A cluster launch that cannot be placed raises, so the caller can stay on FA3.
template <typename Kernel>
void launch_cluster(Kernel kernel, const Params& p, dim3 grid, int threads, int smem, int cluster, cudaStream_t stream) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = dim3(threads, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = static_cast<unsigned>(cluster);
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;  // PDL: see pdl_wait
  attr[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 2;
  const cudaError_t e = cudaLaunchKernelEx(&cfg, kernel, p);
  if (e != cudaSuccess) {
    (void)cudaGetLastError();
    throw std::runtime_error(std::string(cudaGetErrorString(e)) + ": cluster " + std::to_string(cluster) + ", " +
                             std::to_string(smem) + " B smem");
  }
}

template <int CS>
void launch_batched(const Params& p, cudaStream_t stream) {
  const int smem = static_cast<int>(sizeof(K9S<CS == 2 ? 17 : 11, CS - 1>)) + 1024;
  static const bool configured = [smem] {
    CHECK_CUDA(cudaFuncSetAttribute(k9_kernel<CS>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    CHECK_CUDA(cudaFuncSetAttribute(k9_kernel<CS>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
    return true;
  }();
  (void)configured;
  launch_cluster(k9_kernel<CS>, p, dim3(CS, p.batch, 2), 640, smem, CS, stream);
}

// Sliding layer: one request or a batch.
inline void sliding_verify(tvm::ffi::TensorView qkv, tvm::ffi::TensorView cache_seqlens, tvm::ffi::TensorView cache_loc,
                           tvm::ffi::TensorView k_cache, tvm::ffi::TensorView v_cache, tvm::ffi::TensorView page_table,
                           tvm::ffi::TensorView cos_sin, tvm::ffi::TensorView out, double scale_log2, int cluster_size,
                           int64_t early_trig) {
  Params p = make_params(qkv, cache_seqlens, cache_loc, k_cache, v_cache, page_table, out, scale_log2);
  p.early_trig = static_cast<int>(early_trig);
  p.cos_sin = reinterpret_cast<const float*>(cos_sin.data_ptr());
  const cudaStream_t stream = host::LaunchKernel::resolve_device(qkv.device());
  if (cluster_size == 2) {
    launch_batched<2>(p, stream);
  } else if (cluster_size == 3) {
    launch_batched<3>(p, stream);
  } else {
    const int smem = static_cast<int>(sizeof(VP2Smem)) + 1024;
    static const bool configured = [smem] {
      cudaFuncSetAttribute(single_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
      cudaFuncSetAttribute(single_kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
      return true;
    }();
    (void)configured;
    launch_cluster(single_kernel, p, dim3(64, p.batch, 1), 256, smem, 16, stream);
  }
}

// 16-CTA clusters of single_kernel the device holds at once: the batch it serves in one wave.
inline int64_t single_max_active_clusters() {
  const int smem = static_cast<int>(sizeof(VP2Smem)) + 1024;
  if (cudaFuncSetAttribute(single_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess ||
      cudaFuncSetAttribute(single_kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(64, 4, 1);
  cfg.blockDim = dim3(256, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = 16;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  int clusters = 0;
  if (cudaOccupancyMaxActiveClusters(&clusters, single_kernel, &cfg) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
  return clusters;
}

// Full layer. The grid must be resident: the finalize waits for every CTA.
inline int full_grid_limit() {
  const int smem = static_cast<int>(sizeof(FullSmem)) + 1024;
  static const int limit = [smem] {
    cudaFuncSetAttribute(full_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    int per_sm = 0, sms = 0, device = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, full_kernel, kThreads, smem);
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    return per_sm * sms;
  }();
  return limit;
}

inline void full_verify(tvm::ffi::TensorView qkv, tvm::ffi::TensorView cache_seqlens, tvm::ffi::TensorView cache_loc,
                        tvm::ffi::TensorView k_cache, tvm::ffi::TensorView v_cache, tvm::ffi::TensorView page_table,
                        tvm::ffi::TensorView out, tvm::ffi::TensorView ws_acc, tvm::ffi::TensorView ws_l,
                        tvm::ffi::TensorView ws_cnt, double scale_log2, int64_t early_trig) {
  Params p = make_params(qkv, cache_seqlens, cache_loc, k_cache, v_cache, page_table, out, scale_log2);
  p.early_trig = static_cast<int>(early_trig);
  p.ws_acc = reinterpret_cast<float*>(ws_acc.data_ptr());
  p.ws_l = reinterpret_cast<float*>(ws_l.data_ptr());
  p.ws_cnt = reinterpret_cast<int*>(ws_cnt.data_ptr());
  const int grid = full_grid_limit();
  const int smem = static_cast<int>(sizeof(FullSmem)) + 1024;
  const cudaStream_t stream = host::LaunchKernel::resolve_device(qkv.device());
  // PDL: see pdl_wait. CTAs that start while the previous kernel still holds SMs join the grid
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid, 1, 1);
  cfg.blockDim = dim3(kThreads, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  const cudaError_t e = cudaLaunchKernelEx(&cfg, full_kernel, p);
  if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

}  // namespace muse_verify
}  // namespace sglang
