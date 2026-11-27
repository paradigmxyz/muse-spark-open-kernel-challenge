"""BF16 K/V rows -> FP8 E4M3 KV cache in one launch.

Stock's MHATokenToKVPool.set_kv_buffer runs `cache_k.to(fp8)`, `cache_v.to(fp8)` and then the store_cache kernel: three
launches per attention layer. This kernel converts and scatters both rows in one, with the conversion torch's
.to(torch.float8_e4m3fn) gives (c10's RNE conversion without saturation; every NaN -> 0x7F) and
store_cache's index rule (rows whose slot equals reserved_skip_index are not written). Bitwise equal by construction;
checked on all 65,536 BF16 bit patterns and on stored cache rows (eager and CUDA graph) against stock's sequence.
"""
from __future__ import annotations

import logging
import time

import torch

logger = logging.getLogger(__name__)

_EXT = None
_EXT_ERROR = None

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/util/BFloat16.h>
#include <c10/util/Float8_e4m3fn.h>

// BF16 -> E4M3 exactly as torch's .to(torch.float8_e4m3fn) on CUDA: c10's conversion (RNE, no saturation) for every
// non-NaN input; every NaN (either sign, any payload) becomes 0x7F, which is what torch writes (checked on all 65,536
// BF16 patterns; c10's cast alone keeps a NaN's sign).
__device__ __forceinline__ c10::Float8_e4m3fn to_e4m3(c10::BFloat16 b) {
    const float f = static_cast<float>(b);
    if (f != f) return c10::Float8_e4m3fn(0x7F, c10::Float8_e4m3fn::from_bits());
    return static_cast<c10::Float8_e4m3fn>(b);
}

// One warp per token row: K and V elements converted by to_e4m3, written to row `index` of each cache unless
// index == skip (store_cache's reserved slot).
__device__ __forceinline__ uint32_t pack4(uint2 w) {   // 4 BF16 (little-endian halves) -> 4 E4M3 bytes, in order
    const uint32_t h[4] = {w.x & 0xFFFFu, w.x >> 16, w.y & 0xFFFFu, w.y >> 16};
    uint32_t r = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const c10::BFloat16 b(static_cast<uint16_t>(h[i]), c10::BFloat16::from_bits());
        r |= static_cast<uint32_t>(to_e4m3(b).x) << (8 * i);
    }
    return r;
}

template <typename TLoc, bool VEC>
__global__ void kv_cast_store_kernel(const c10::BFloat16* __restrict__ k, const c10::BFloat16* __restrict__ v,
                                     int64_t sk, int64_t sv, int dk, int dv,
                                     c10::Float8_e4m3fn* __restrict__ kc, c10::Float8_e4m3fn* __restrict__ vc,
                                     int64_t skc, int64_t svc, const TLoc* __restrict__ loc, int n, int64_t skip) {
    const int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= n) return;
    const int64_t index = (int64_t)loc[row];
    if (index == skip) return;
    const c10::BFloat16* kr = k + row * sk;
    const c10::BFloat16* vr = v + row * sv;
    c10::Float8_e4m3fn* kd = kc + index * skc;
    c10::Float8_e4m3fn* vd = vc + index * svc;
    if (VEC) {   // 4 elements per lane: one 8-byte load, the same per-element conversion, one 4-byte store
        for (int j = lane * 4; j < dk; j += 128) {
            const uint2 w = *reinterpret_cast<const uint2*>(kr + j);
            *reinterpret_cast<uint32_t*>(kd + j) = pack4(w);
        }
        for (int j = lane * 4; j < dv; j += 128) {
            const uint2 w = *reinterpret_cast<const uint2*>(vr + j);
            *reinterpret_cast<uint32_t*>(vd + j) = pack4(w);
        }
    } else {
        for (int j = lane; j < dk; j += 32) kd[j] = to_e4m3(kr[j]);
        for (int j = lane; j < dv; j += 32) vd[j] = to_e4m3(vr[j]);
    }
}

__global__ void cast_all_kernel(const c10::BFloat16* __restrict__ x, c10::Float8_e4m3fn* __restrict__ y, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = to_e4m3(x[i]);
}

void kv_cast_store(torch::Tensor k, torch::Tensor v, torch::Tensor kc, torch::Tensor vc, torch::Tensor loc,
                   int64_t skip) {
    const int n = (int)k.size(0);
    if (n == 0) return;
    const int dk = (int)k.size(1), dv = (int)v.size(1);
    const int warps = 4;
    const dim3 grid((n + warps - 1) / warps), block(32 * warps);
    // vector path: every row start (inputs and cache rows) 8 / 4-byte aligned and widths multiples of 4
    const bool vec = dk % 4 == 0 && dv % 4 == 0 && k.stride(0) % 4 == 0 && v.stride(0) % 4 == 0
        && kc.stride(0) % 4 == 0 && vc.stride(0) % 4 == 0
        && ((uintptr_t)k.data_ptr() & 7) == 0 && ((uintptr_t)v.data_ptr() & 7) == 0
        && ((uintptr_t)kc.data_ptr() & 3) == 0 && ((uintptr_t)vc.data_ptr() & 3) == 0;
    auto stream = at::cuda::getCurrentCUDAStream();
    auto kp = reinterpret_cast<const c10::BFloat16*>(k.data_ptr());
    auto vp = reinterpret_cast<const c10::BFloat16*>(v.data_ptr());
    auto kcp = reinterpret_cast<c10::Float8_e4m3fn*>(kc.data_ptr());
    auto vcp = reinterpret_cast<c10::Float8_e4m3fn*>(vc.data_ptr());
#define KVCS_LAUNCH(T_, V_) kv_cast_store_kernel<T_, V_><<<grid, block, 0, stream>>>(kp, vp, k.stride(0), v.stride(0), \
        dk, dv, kcp, vcp, kc.stride(0), vc.stride(0), loc.data_ptr<T_>(), n, skip)
    if (loc.scalar_type() == torch::kInt64) { if (vec) KVCS_LAUNCH(int64_t, true); else KVCS_LAUNCH(int64_t, false); }
    else                                    { if (vec) KVCS_LAUNCH(int32_t, true); else KVCS_LAUNCH(int32_t, false); }
#undef KVCS_LAUNCH
}

void cast_all(torch::Tensor x, torch::Tensor y) {   // test hook: the same conversion on a flat tensor
    const int64_t n = x.numel();
    cast_all_kernel<<<(unsigned)((n + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const c10::BFloat16*>(x.data_ptr()), reinterpret_cast<c10::Float8_e4m3fn*>(y.data_ptr()), n);
}
"""

_CPP_SRC = """
void kv_cast_store(torch::Tensor k, torch::Tensor v, torch::Tensor kc, torch::Tensor vc, torch::Tensor loc, int64_t skip);
void cast_all(torch::Tensor x, torch::Tensor y);
"""


def _ext():
    """Build once per process (per-device build directory); None after a failure (stock's path then runs)."""
    global _EXT, _EXT_ERROR
    if _EXT is None and _EXT_ERROR is None:
        from torch.utils.cpp_extension import load_inline

        from sglang.kernels.ops.moe.muse_spark_w4a16_moe import build_directory

        t0 = time.time()
        try:
            _EXT = load_inline(name="muse_spark_kv_store", build_directory=build_directory("muse_spark_kv_store"),
                               cpp_sources=[_CPP_SRC], cuda_sources=[_CUDA_SRC], functions=["kv_cast_store"],
                               extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_cflags=["-O3"])
            logger.info("Muse fused KV cast-store ready in %.1f s", time.time() - t0)
        except Exception as exc:
            _EXT_ERROR = f"{type(exc).__name__}: {str(exc)[-2000:]}"
            logger.error("Muse fused KV cast-store unavailable, keeping stock's convert + store_cache: %s", _EXT_ERROR)
    return _EXT


def rows(t: torch.Tensor):
    """[N, H, D] or [N, H*D] BF16 with contiguous rows -> a [N, H*D] view, else None."""
    if t.dim() == 3:
        if t.stride(2) != 1 or t.stride(1) != t.shape[2]:
            return None
        return t.as_strided((t.shape[0], t.shape[1] * t.shape[2]), (t.stride(0), 1))
    if t.dim() == 2 and t.stride(1) == 1:
        return t
    return None


def cast_store(k: torch.Tensor, v: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, loc: torch.Tensor,
               skip_index: int = 0) -> bool:
    """Write FP8(k) / FP8(v) rows into k_cache / v_cache rows `loc` (FP8 or uint8 views, [slots, row]); False when this
    call does not fit (the caller then runs stock's path)."""
    ext = _ext()
    if ext is None or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16 or loc.dtype not in (torch.int32, torch.int64):
        return False
    k2, v2 = rows(k), rows(v)
    if k2 is None or v2 is None or loc.dim() != 1 or not loc.is_contiguous() or loc.numel() != k2.shape[0]:
        return False
    kc = k_cache.view(k_cache.shape[0], -1)
    vc = v_cache.view(v_cache.shape[0], -1)
    if kc.element_size() != 1 or vc.element_size() != 1 or kc.stride(1) != 1 or vc.stride(1) != 1 \
            or kc.shape[1] != k2.shape[1] or vc.shape[1] != v2.shape[1]:
        return False
    ext.kv_cast_store(k2, v2, kc, vc, loc, skip_index)
    return True
