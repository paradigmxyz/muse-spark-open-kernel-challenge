"""BF16-to-E4M3 conversion for the fused prefill query packer."""

from functools import lru_cache

import torch
import triton
import triton.language as tl

from sglang.srt.utils.common import get_cuda_version


@triton.jit
def _bf16_to_fp8_bits(bits, SATURATES: tl.constexpr, NATIVE_FP8: tl.constexpr):
    if NATIVE_FP8 and SATURATES:
        # Match CUDA's BF16-to-E4M3 intrinsic, including its NaN handling.
        value = (bits.to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        return value.to(tl.float8e4nv).to(tl.uint8, bitcast=True)

    # A BF16 magnitude has seven mantissa bits. E4M3 keeps three of them.
    mag = (bits & 0x7FFF).to(tl.int32)
    sign = (bits >> 8) & 0x80
    even_bias = 7 + ((mag >> 4) & 1)
    normal = (mag - 0x3C00 + even_bias) >> 4

    # Subnormals are integer multiples of 2**-9. The BF16 significand
    # expressed in those units is (128 + mantissa) * 2**(exponent - 125).
    shift = tl.maximum(1, tl.minimum(31, 125 - (mag >> 7)))
    significand = 128 + (mag & 0x7F)
    floor = significand >> shift
    half = 1 << (shift - 1)
    subnormal = (significand + half - 1 + (floor & 1)) >> shift
    magnitude = tl.where(mag < 0x3C80, subnormal, normal)
    if SATURATES:
        magnitude = tl.where(mag > 0x7F80, 0x7F, tl.minimum(0x7E, magnitude))
    else:
        magnitude = tl.where(mag > 0x43E8, 0x7F, magnitude)
    return (magnitude | sign).to(tl.uint8)


@lru_cache(maxsize=None)
def _supports_native_fp8(device: torch.device) -> bool:
    return get_cuda_version() >= (13, 0) and torch.cuda.get_device_capability(device) == (9, 0)
