/*
From PyTorch:

Copyright (c) 2016-     Facebook, Inc            (Adam Paszke)
Copyright (c) 2014-     Facebook, Inc            (Soumith Chintala)
Copyright (c) 2011-2014 Idiap Research Institute (Ronan Collobert)
Copyright (c) 2012-2014 Deepmind Technologies    (Koray Kavukcuoglu)
Copyright (c) 2011-2012 NEC Laboratories America (Koray Kavukcuoglu)
Copyright (c) 2011-2013 NYU                      (Clement Farabet)
Copyright (c) 2006-2010 NEC Laboratories America (Ronan Collobert, Leon Bottou, Iain Melvin, Jason Weston)
Copyright (c) 2006      Idiap Research Institute (Samy Bengio)
Copyright (c) 2001-2004 Idiap Research Institute (Ronan Collobert, Samy Bengio, Johnny Mariethoz)

From Caffe2:

Copyright (c) 2016-present, Facebook Inc. All rights reserved.

All contributions by Facebook:
Copyright (c) 2016 Facebook Inc.

All contributions by Google:
Copyright (c) 2015 Google Inc.
All rights reserved.

All contributions by Yangqing Jia:
Copyright (c) 2015 Yangqing Jia
All rights reserved.

All contributions by Kakao Brain:
Copyright 2019-2020 Kakao Brain

All contributions by Cruise LLC:
Copyright (c) 2022 Cruise LLC.
All rights reserved.

All contributions by Tri Dao:
Copyright (c) 2024 Tri Dao.
All rights reserved.

All contributions by Arm:
Copyright (c) 2021, 2023-2025 Arm Limited and/or its affiliates

All contributions from Caffe:
Copyright(c) 2013, 2014, 2015, the respective contributors
All rights reserved.

All other contributions:
Copyright(c) 2015, 2016 the respective contributors
All rights reserved.

Caffe2 uses a copyright model similar to Caffe: each contributor holds
copyright over their contributions to Caffe2. The project versioning records
all such contribution and copyright details. If a contributor wants to further
mark their specific copyright on a particular contribution, they should
indicate their copyright solely in the commit message of the change when it is
committed.

All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

3. Neither the names of Facebook, Deepmind Technologies, NYU, NEC Laboratories America
   and IDIAP Research Institute nor the names of its contributors may be
   used to endorse or promote products derived from this software without
   specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
*/
// RMS sum/update order follows PyTorch 5c4886908584 layer_norm_kernel.cu.
// Adaptations: round FP32 residuals to BF16 in registers, retain those bits,
// specialize N8192, omit unused statistics outputs, and shorten the same tree.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

__device__ __forceinline__ float norm_float(float x) { return x; }

template <typename T>
__global__ void final_norm(const T* input, const __nv_bfloat16* weight,
                          __nv_bfloat16* output, float eps) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int row = blockIdx.x;
  __shared__ float sums[4];
  __shared__ float scale;
  uint2 packed[16];
  float sum = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int col = (tid + i * 128) * 4;
    alignas(8) __nv_bfloat16 rounded[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float v = norm_float(input[(size_t)row * 8192 + col + k]);
      rounded[k] = __float2bfloat16_rn(v);
      const float x = __bfloat162float(rounded[k]);
      sum = fmaf(x, x, sum);
    }
    packed[i] = *reinterpret_cast<uint2*>(rounded);
  }
#pragma unroll
  for (int d = 16; d; d >>= 1)
    sum = __fadd_rn(sum, __shfl_down_sync(0xffffffffu, sum, d));
    // Control retains the native inter-warp publication/merge sequence.
#pragma unroll
    for (int offset = 2; offset; offset >>= 1) {
      if (!lane && warp >= offset && warp < 2 * offset)
        sums[warp - offset] = sum;
      __syncthreads();
      if (!lane && warp < offset) sum = __fadd_rn(sum, sums[warp]);
      __syncthreads();
    }
    if (!tid) scale = rsqrtf(__fadd_rn(__fmul_rn(sum, 0x1p-13f), eps));
    __syncthreads();
  const float r = scale;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int col = (tid + i * 128) * 4;
    alignas(8) __nv_bfloat16 rounded[4], out[4];
    *reinterpret_cast<uint2*>(rounded) = packed[i];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float a = __fmul_rn(r, __bfloat162float(rounded[k]));
      out[k] = __float2bfloat16_rn(__fmul_rn(__bfloat162float(weight[col + k]), a));
    }
    *reinterpret_cast<uint2*>(output + (size_t)row * 8192 + col) = *reinterpret_cast<uint2*>(out);
  }
}

torch::Tensor okc_final_norm(torch::Tensor x, torch::Tensor weight, double eps) {
  TORCH_CHECK(x.is_cuda() && weight.is_cuda() && x.device() == weight.device(), "CUDA device mismatch");
  TORCH_CHECK(x.dim() == 2 && x.size(1) == 8192 && x.is_contiguous() && x.scalar_type() == torch::kFloat32, "expected contiguous FP32 rows8192");
  TORCH_CHECK(weight.numel() == 8192 && weight.is_contiguous() && weight.scalar_type() == torch::kBFloat16, "expected BF16 weight8192");
  auto out = torch::empty(x.sizes(), x.options().dtype(torch::kBFloat16));
  if (x.size(0)) final_norm<float><<<x.size(0),128,0,at::cuda::getCurrentCUDAStream()>>>(x.data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (float)eps);
  return out;
}
