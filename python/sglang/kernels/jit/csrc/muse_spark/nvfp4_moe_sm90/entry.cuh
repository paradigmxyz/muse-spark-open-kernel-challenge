/* Copyright 2026 SGLang Team. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

// JIT entry for the Hopper NVFP4 W4A16 routed-expert kernel (kernel.cuh).
// Shapes, dtypes, alignment and scratch sizes are validated by the Python wrapper
// (sglang/kernels/ops/muse_spark_v12/nvfp4_moe_sm90.py).
#pragma once

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include "kernel.cuh"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

namespace sglang {

inline size_t muse_nvfp4_moe_sm90_smem() {
  using namespace muse_moe;
  return ((sizeof(Smem) + 127) / 128) * 128 + (size_t)WGS_NS * UNIT_BYTES + (size_t)WGS_NX * WGS_XS;
}

inline int64_t muse_nvfp4_moe_sm90_smem_bytes() {
  return (int64_t)muse_nvfp4_moe_sm90_smem();
}

// One launch for <= 384 tokens.
//   w13, w2: packed experts (uint8); gs13, gs2: fp32 [num_local] global dequant scales;
//   normw: bf16 [4096] effective post-expert-norm weight;
//   scratch_i32 / scratch_f32 / scratch_bf16: the persistent scratch (counters and flags, y rows and stream-K partials,
//   x / inter staging); x bf16 [M, 4096]; topk_ids int32 [M, 8] (16 B aligned); topk_weights fp32 [M, 8];
//   out bf16 [M, 4096].
inline void muse_nvfp4_moe_sm90_run(
    tvm::ffi::TensorView w13,
    tvm::ffi::TensorView w2,
    tvm::ffi::TensorView gs13,
    tvm::ffi::TensorView gs2,
    tvm::ffi::TensorView normw,
    tvm::ffi::TensorView scratch_i32,
    tvm::ffi::TensorView scratch_f32,
    tvm::ffi::TensorView scratch_bf16,
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView topk_ids,
    tvm::ffi::TensorView topk_weights,
    tvm::ffi::TensorView out,
    int64_t local_start,
    int64_t num_local,
    int64_t grid,
    int64_t cuda_stream) {
  using namespace muse_moe;
  Params p;
  p.wAs = static_cast<const unsigned char*>(w13.data_ptr());
  p.wBs = static_cast<const unsigned char*>(w2.data_ptr());
  p.gsA = static_cast<const float*>(gs13.data_ptr());
  p.gsB = static_cast<const float*>(gs2.data_ptr());
  p.normw = static_cast<const __nv_bfloat16*>(normw.data_ptr());
  p.zero = 0;
  p.x = static_cast<const __nv_bfloat16*>(x.data_ptr());
  p.topk_ids = static_cast<const int*>(topk_ids.data_ptr());
  p.topk_w = static_cast<const float*>(topk_weights.data_ptr());
  p.M = (int)x.size(0);
  p.lo = (int)local_start;
  p.nloc = (int)num_local;
  // scratch_i32: [8 counters | 1024 doneA | EMAX ss copy 1 | MF_INTS completion flags (two launch parities)]
  int* ib = static_cast<int*>(scratch_i32.data_ptr());
  p.ctr = ib;
  p.doneA = ib + 8;
  p.ss1 = reinterpret_cast<float*>(ib + 8 + 1024);
  p.mfl = ib + 8 + 1024 + EMAX;
  p.xready = p.mfl + MF_XR;
  p.doneAs = p.mfl + MF_DA;
  // scratch_f32: [EMAX ss copy 0 | EMAX x HD y rows | stream-K partials]
  p.ss = static_cast<float*>(scratch_f32.data_ptr());
  p.ybuf = p.ss + EMAX;
  // scratch_bf16: [EMAX x ID (unused head) | xA | xB], x and inter in the per-stage wgmma B layout
  p.inter = static_cast<__nv_bfloat16*>(scratch_bf16.data_ptr());
  p.xA = p.inter + (size_t)EMAX * HD;
  p.xB = p.xA + (size_t)WGS_XROWS * HD;
  p.out = static_cast<__nv_bfloat16*>(out.data_ptr());

  const DLDevice dev = x.device();
  cudaSetDevice(dev.device_id);
  const size_t smem = muse_nvfp4_moe_sm90_smem();
  static bool smem_set[64] = {};
  if (dev.device_id < 64 && !smem_set[dev.device_id]) {
    cudaFuncSetAttribute(moe_fused, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    smem_set[dev.device_id] = true;
  }
  moe_fused<<<(unsigned)grid, NTL, smem, reinterpret_cast<cudaStream_t>(cuda_stream)>>>(p);
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    fprintf(stderr, "muse_nvfp4_moe_sm90: launch failed: %s\n", cudaGetErrorString(err));
    abort();
  }
}

}  // namespace sglang
