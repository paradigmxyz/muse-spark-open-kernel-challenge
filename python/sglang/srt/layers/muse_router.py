"""Decode router logits (<= 8 rows): one fixed-order FP32 GEMV over W [256, 8192] in place of the TF32 cuBLAS GEMM."""
import logging

import torch

logger = logging.getLogger(__name__)

_SRC = r"""
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>
constexpr int H4 = 2048, PER = H4 / 256;  // 8192 FP32 = 2048 float4 per row; 256 threads x 8 each
__global__ void __launch_bounds__(256) router_gemv(const float4* __restrict__ x, const float4* __restrict__ w, float* __restrict__ out, int m) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, e0 = blockIdx.x * 2;
  float4 wa[PER], wb[PER];
#pragma unroll
  for (int i = 0; i < PER; ++i) wa[i] = __ldg(w + (size_t)e0 * H4 + tid + 256 * i), wb[i] = __ldg(w + (size_t)(e0 + 1) * H4 + tid + 256 * i);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // the next kernel may load its weights now
  __shared__ float red[2][8];
  for (int t = 0; t < m; ++t) {
    float a = 0.f, b = 0.f;
#pragma unroll
    for (int i = 0; i < PER; ++i) {
      const float4 v = x[(size_t)t * H4 + tid + 256 * i];
      a = fmaf(v.x, wa[i].x, fmaf(v.y, wa[i].y, fmaf(v.z, wa[i].z, fmaf(v.w, wa[i].w, a))));
      b = fmaf(v.x, wb[i].x, fmaf(v.y, wb[i].y, fmaf(v.z, wb[i].z, fmaf(v.w, wb[i].w, b))));
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o), b += __shfl_xor_sync(0xffffffffu, b, o);
    if (lane == 0) red[0][warp] = a, red[1][warp] = b;
    __syncthreads();
    if (tid < 2) {
      float s = 0.f;
#pragma unroll
      for (int k = 0; k < 8; ++k) s += red[tid][k];
      out[(size_t)t * 256 + e0 + tid] = s;
    }
    __syncthreads();
  }
}
void router_gemv_run(at::Tensor x, at::Tensor w, at::Tensor out) {
  cudaLaunchAttribute a[1];
  a[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  a[0].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t lc = {dim3(128), dim3(256), 0, at::cuda::getCurrentCUDAStream(), a, 1};
  C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, router_gemv, (const float4*)x.data_ptr(), (const float4*)w.data_ptr(), (float*)out.data_ptr(), (int)x.size(0)));
}
"""
_mod = None


def warm() -> bool:
    global _mod
    if _mod is None:
        try:
            from sglang.srt.layers.okc_moe import _load_locked

            _mod = _load_locked("muse_router", "void router_gemv_run(at::Tensor x, at::Tensor w, at::Tensor out);", _SRC,
                ["router_gemv_run"], ["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
        except Exception:
            logger.exception("muse_router build failed; the router stays on the stock GEMM")
            _mod = False
    return _mod is not False


def eligible(x: torch.Tensor, w: torch.Tensor) -> bool:
    return (_mod is not False and x.is_cuda and x.dtype == w.dtype == torch.float32 and x.dim() == 2 and 0 < x.shape[0] <= 8 and x.shape[1] == 8192
        and tuple(w.shape) == (256, 8192) and x.is_contiguous() and w.is_contiguous()
        and x.data_ptr() % 16 == 0
        and w.data_ptr() % 16 == 0 and warm())


def router_logits(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    warm()
    out = torch.empty(x.shape[0], 256, dtype=torch.float32, device=x.device)
    _mod.router_gemv_run(x, w, out)
    return out
