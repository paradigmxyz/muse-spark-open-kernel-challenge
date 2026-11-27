"""Fuse Tensor.to-style FP8 Q/K/V conversion with a token-major KV write."""

from functools import lru_cache

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import is_arch_support_pdl


@triton.jit
def _fp8_e4m3fn_bits(value, NATIVE_FP8: tl.constexpr = False):
    # PyTorch's round-to-nearest-even conversion, including unsaturated
    # overflow to NaN, subnormals and signed zero.
    bits = value.to(tl.float32).to(tl.uint32, bitcast=True)
    sign = (bits >> 24) & 0x80
    magnitude = bits & 0x7FFFFFFF
    if NATIVE_FP8:
        encoded = value.to(tl.float32).to(
            tl.float8e4nv, fp_downcast_rounding="rtne"
        ).to(tl.uint8, bitcast=True)
        # Native conversion saturates. Tensor.to instead produces NaN above
        # the 464 halfway boundary; this mask also handles Inf and every NaN.
        return tl.where(magnitude > 0x43E80000, sign | 0x7F, encoded).to(tl.uint8)
    normal_magnitude = tl.maximum(magnitude, 121 << 23)
    normal = (
        normal_magnitude - (120 << 23) + 0x7FFFF + ((magnitude >> 20) & 1)
    ) >> 20
    # FP32's spacing at 2**14 equals FP8's subnormal spacing, 2**-9.
    denormal = (magnitude.to(tl.float32, bitcast=True) + 16384.0).to(
        tl.uint32, bitcast=True
    ) - (141 << 23)
    result = tl.where(magnitude < (121 << 23), denormal, normal)
    result = tl.where(magnitude >= (1087 << 20), 0x7F, result)
    return (result | sign).to(tl.uint8)


@triton.jit
def _cast_qkv_store_kernel(
    q_ptr, k_ptr, v_ptr, q_out, k_cache, v_cache, locations,
    q_stride, k_stride, v_stride, capacity,
    Q_WIDTH: tl.constexpr, KV_WIDTH: tl.constexpr,
    BLOCK: tl.constexpr, USE_PDL: tl.constexpr,
    NATIVE_FP8: tl.constexpr,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    is_q = cols < Q_WIDTH
    is_k = (cols >= Q_WIDTH) & (cols < Q_WIDTH + KV_WIDTH)
    is_v = (cols >= Q_WIDTH + KV_WIDTH) & (cols < Q_WIDTH + 2 * KV_WIDTH)
    q = tl.load(q_ptr + row * q_stride + cols, is_q, other=0).to(tl.float32)
    k = tl.load(k_ptr + row * k_stride + cols - Q_WIDTH, is_k, other=0).to(tl.float32)
    v = tl.load(v_ptr + row * v_stride + cols - Q_WIDTH - KV_WIDTH, is_v, other=0).to(tl.float32)
    encoded = _fp8_e4m3fn_bits(tl.where(is_q, q, tl.where(is_k, k, v)), NATIVE_FP8)
    loc = tl.load(locations + row).to(tl.int64)
    tl.device_assert((loc >= 0) & (loc < capacity), "KV cache slot out of bounds")
    tl.store(q_out + row * Q_WIDTH + cols, encoded, is_q)
    # Slot zero is reserved for CUDA-graph padding, as in the native writer.
    tl.store(k_cache + loc * KV_WIDTH + cols - Q_WIDTH, encoded, is_k & (loc != 0))
    tl.store(v_cache + loc * KV_WIDTH + cols - Q_WIDTH - KV_WIDTH, encoded, is_v & (loc != 0))
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@lru_cache(maxsize=None)
def _supports_native_fp8(device):
    return (
        device.type == "cuda"
        and torch.version.hip is None
        and torch.cuda.get_device_capability(device)[0] >= 9
    )


def cast_qkv_store(q, k, v, kv_store):
    """Return FP8 Q and write FP8 K/V, leaving norm/RoPE computation unchanged."""
    k_cache, v_cache, locations = kv_store
    assert q.ndim == k.ndim == v.ndim == 2 and k.shape == v.shape
    assert q.shape[0] == k.shape[0] and locations.numel() >= q.shape[0]
    assert q.dtype == k.dtype == v.dtype
    assert q.dtype in (torch.bfloat16, torch.float16, torch.float32)
    assert q.stride(1) == k.stride(1) == v.stride(1) == 1
    assert k_cache.ndim == v_cache.ndim == 2 and k_cache.shape == v_cache.shape
    assert k_cache.shape[1] == k.shape[1]
    assert k_cache.dtype == v_cache.dtype == torch.float8_e4m3fn
    assert k_cache.is_contiguous() and v_cache.is_contiguous()
    assert locations.dtype in (torch.int32, torch.int64)
    assert q.device == k.device == v.device == k_cache.device == v_cache.device == locations.device
    out = torch.empty(q.shape, dtype=torch.float8_e4m3fn, device=q.device)
    if q.shape[0]:
        pdl = is_arch_support_pdl()
        _cast_qkv_store_kernel[(q.shape[0], triton.cdiv(q.shape[1] + 2 * k.shape[1], 256))](
            q, k, v, out.view(torch.uint8), k_cache.view(torch.uint8), v_cache.view(torch.uint8),
            locations[: q.shape[0]].contiguous(), q.stride(0), k.stride(0), v.stride(0),
            k_cache.shape[0], Q_WIDTH=q.shape[1], KV_WIDTH=k.shape[1], BLOCK=256,
            USE_PDL=pdl, NATIVE_FP8=_supports_native_fp8(q.device),
            num_warps=4, debug=True, launch_pdl=pdl,
        )
    return out
