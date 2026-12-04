"""The MoE's pre-expert RMSNorm (F.rms_norm, BF16 [T, 4096], BF16 weight) as an exact single-pass replica of ATen's
vectorized_layer_norm_kernel<BFloat16, float, rms_norm=true>, in one launch instead of ATen's two passes.

ATen (torch 2.14.1, aten/src/ATen/native/cuda/layer_norm_kernel.cu): one block per row, blockDim (32, 4); thread
thrx = x + 32 y walks the row's 4-element vectors i = thrx, thrx + 128, ... adding val * val to a float sum in element
order; a shuffle-down tree over the warp (offsets 16..1); a shared-memory tree over the 4 warps (y += y + 2, then
y0 += y1); sigma2 = sum / N; rstd = rsqrtf(sigma2 + eps); y = BF16(float(gamma) * (rstd * float(x))). The replica keeps
the same partition, order and roundings (float addition is commutative, so only the trees matter) and holds the row in
registers instead of reading it twice. It runs only where ATen takes that vectorized path (N % 4 == 0, 8-byte aligned
rows and weight). Whether ATen's per-element step is fused (fmaf) cannot change the result: a BF16 x BF16 product is
exact in FP32. Checked bitwise against F.rms_norm on real activations and 819,200 random rows over 8 decades of scale.
"""
from __future__ import annotations

import logging
import time

import torch

logger = logging.getLogger(__name__)

_EXT = None
_EXT_ERROR = None
FMA = True   # ATen's `sigma2 + val * val` as compiled (fused; either form gives the same bits for BF16 inputs)

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/util/BFloat16.h>

// N = 4096: 1024 vectors of 4, 8 per thread (blockDim 32 x 4 = 128 threads), as ATen's vectorized kernel walks them.
template <bool FMA_>
__global__ void __launch_bounds__(128) prenorm_kernel(const c10::BFloat16* __restrict__ X,
        const c10::BFloat16* __restrict__ G, c10::BFloat16* __restrict__ Y, float eps) {
    constexpr int N = 4096, NV = N / 4, PER = NV / 128;
    __shared__ float buf[4];
    const int tx = threadIdx.x, ty = threadIdx.y, thrx = tx + ty * 32;
    const c10::BFloat16* xr = X + (size_t)blockIdx.x * N;
    uint2 v[PER];
#pragma unroll
    for (int k = 0; k < PER; ++k) v[k] = reinterpret_cast<const uint2*>(xr)[thrx + 128 * k];
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        const uint32_t h[4] = {v[k].x & 0xFFFFu, v[k].x >> 16, v[k].y & 0xFFFFu, v[k].y >> 16};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float f = __uint_as_float(h[i] << 16);
            s = FMA_ ? __fmaf_rn(f, f, s) : __fadd_rn(s, __fmul_rn(f, f));
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) s = __fadd_rn(s, __shfl_down_sync(0xffffffffu, s, off));
    // ATen's inter-warp tree for blockDim.y = 4: offset 2 (y0 += y2, y1 += y3), then offset 1 (y0 += y1)
    if (tx == 0 && ty >= 2) buf[ty - 2] = s;
    __syncthreads();
    if (tx == 0 && ty < 2) s = __fadd_rn(s, buf[ty]);
    __syncthreads();
    if (tx == 0 && ty == 1) buf[0] = s;
    __syncthreads();
    if (tx == 0 && ty == 0) buf[1] = __fdiv_rn(__fadd_rn(s, buf[0]), (float)N);
    __syncthreads();
    const float rstd = rsqrtf(__fadd_rn(buf[1], eps));
    const c10::BFloat16* gr = G;
    c10::BFloat16* yr = Y + (size_t)blockIdx.x * N;
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        const int i = thrx + 128 * k;
        const uint2 gw = reinterpret_cast<const uint2*>(gr)[i];
        const uint32_t h[4] = {v[k].x & 0xFFFFu, v[k].x >> 16, v[k].y & 0xFFFFu, v[k].y >> 16};
        const uint32_t g[4] = {gw.x & 0xFFFFu, gw.x >> 16, gw.y & 0xFFFFu, gw.y >> 16};
        uint32_t o[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float y = __fmul_rn(__uint_as_float(g[e] << 16), __fmul_rn(rstd, __uint_as_float(h[e] << 16)));
            o[e] = c10::BFloat16(y).x;   // round to nearest even, as static_cast<BFloat16>(float)
        }
        reinterpret_cast<uint2*>(yr)[i] = make_uint2(o[0] | (o[1] << 16), o[2] | (o[3] << 16));
    }
}

void prenorm(torch::Tensor x, torch::Tensor g, torch::Tensor y, double eps, bool fma) {
    const int M = (int)x.size(0);
    if (M == 0) return;
    const dim3 grid(M), block(32, 4);
    auto st = at::cuda::getCurrentCUDAStream();
    auto xp = reinterpret_cast<const c10::BFloat16*>(x.data_ptr());
    auto gp = reinterpret_cast<const c10::BFloat16*>(g.data_ptr());
    auto yp = reinterpret_cast<c10::BFloat16*>(y.data_ptr());
    if (fma) prenorm_kernel<true><<<grid, block, 0, st>>>(xp, gp, yp, (float)eps);
    else     prenorm_kernel<false><<<grid, block, 0, st>>>(xp, gp, yp, (float)eps);
}
"""

_CPP_SRC = "void prenorm(torch::Tensor x, torch::Tensor g, torch::Tensor y, double eps, bool fma);\n"


def _ext():
    global _EXT, _EXT_ERROR
    if _EXT is None and _EXT_ERROR is None:
        from torch.utils.cpp_extension import load_inline

        from sglang.kernels.ops.moe.muse_spark_w4a16_moe import build_directory

        t0 = time.time()
        try:
            _EXT = load_inline(name="muse_spark_prenorm", build_directory=build_directory("muse_spark_prenorm"),
                               cpp_sources=[_CPP_SRC], cuda_sources=[_CUDA_SRC], functions=["prenorm"],
                               extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_cflags=["-O3"])
            logger.info("Muse pre-expert norm replica ready in %.1f s", time.time() - t0)
        except Exception as exc:
            _EXT_ERROR = f"{type(exc).__name__}: {str(exc)[-2000:]}"
            logger.error("Muse pre-expert norm replica unavailable, keeping F.rms_norm: %s", _EXT_ERROR)
    return _EXT


def fits(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Where ATen takes the vectorized kernel the replica copies: BF16 [M, 4096] contiguous rows, BF16 weight [4096],
    8-byte aligned (its can_vec checks)."""
    return (x.dim() == 2 and x.shape[1] == 4096 and x.dtype == torch.bfloat16 and x.is_contiguous()
            and weight is not None and weight.dtype == torch.bfloat16 and weight.dim() == 1 and weight.numel() == 4096
            and weight.is_contiguous() and x.data_ptr() % 8 == 0 and weight.data_ptr() % 8 == 0)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """F.rms_norm(x, (4096,), weight, eps) bit for bit (call only where fits())."""
    y = torch.empty_like(x)
    _ext().prenorm(x, weight, y, eps, FMA)
    return y
