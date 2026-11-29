"""Lossless bit placement for packed NVFP4 Marlin weights."""
import torch
import triton
import triton.language as tl

# Four BF16x2 fragments consume codes (0,4), (1,5), (2,6), (3,7).
# Each code's (mantissa, exponent0, exponent1, sign) maps to (6,7,8,15)
# in its BF16 half after the corresponding cheap shift/rotation.
_PACKED_BIT_POSITIONS = (
    6, 7, 8, 15, 2, 3, 4, 11, 28, 29, 30, 5, 0, 1, 26, 9,
    22, 23, 24, 31, 18, 19, 20, 27, 12, 13, 14, 21, 16, 17, 10, 25,
)


@triton.jit
def _repack_bits(source, destination, count, POSITIONS: tl.constexpr, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    word = tl.load(source + offset, offset < count, other=0).to(tl.uint32)
    packed = tl.full((BLOCK,), 0, tl.uint32)
    for bit in tl.static_range(32):
        packed |= ((word >> bit) & 1) << POSITIONS[bit]
    tl.store(destination + offset, packed.to(tl.int32), offset < count)


def repack_marlin_fp4_bits(weight: torch.Tensor) -> torch.Tensor:
    """Permute bits without changing code values, scales, shape or storage size.

    The result is a distinct weight layout and must be paired with its decoder.
    Call once during weight preparation, outside serving and CUDA graph capture.
    """
    if weight.dtype != torch.int32 or not weight.is_cuda or not weight.is_contiguous():
        raise ValueError("Expected contiguous packed int32 CUDA weights")
    result = torch.empty_like(weight)
    with torch.cuda.device(weight.device):
        if weight.numel():
            _repack_bits[(triton.cdiv(weight.numel(), 256),)](
                weight, result, weight.numel(), _PACKED_BIT_POSITIONS, 256,
            )
    return result
