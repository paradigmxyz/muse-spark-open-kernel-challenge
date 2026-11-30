"""Dequantize Marlin-repacked NVFP4 MoE weights into Marlin's own BF16 operands.

The index and value math mirrors ``dequant_marlin_nvfp4_reference`` in
``sglang.test.kernels.marlin_nvfp4`` line for line; change both together.
"""

import torch
import triton
import triton.language as tl

# Marlin's FP4 bit trick yields fp4 * 2^-126; the 2^119 lives in the global scale.
_FP4_OPERAND_OFFSET = tl.constexpr(2.0**-126)


@triton.jit
def _dequant_marlin_nvfp4_kernel(
    q_ptr,
    s_ptr,
    out_ptr,
    size_n,
    size_k,
    q_expert_stride,
    s_expert_stride,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    expert = tl.program_id(2).to(tl.int64)
    n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)[:, None]
    k = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)[None, :]

    nt, nl, kt, kl = n // 64, n % 64, k // 16, k % 16
    t = (nl % 8) * 4 + (kl % 8) // 2
    j = (nl % 16 // 8) * 4 + kl % 2 + 2 * (kl // 8)
    word = kt * (2 * size_n) + nt * 128 + t * 4 + nl // 16
    shift = ((j % 2) * 4 + j // 2) * 4
    p = 8 * (nl % 8) + nl // 8
    scale = kt * size_n + nt * 64 + 4 * (p // 4) + (p % 2) * 2 + (p % 4) // 2

    nib = (tl.load(q_ptr + expert * q_expert_stride + word) >> shift) & 15
    byte = tl.load(s_ptr + expert * s_expert_stride + scale).to(tl.int32)

    exp = (nib >> 1) & 3
    twice_fp4 = ((exp > 0).to(tl.int32) * 2 + (nib & 1)) << (tl.maximum(exp, 1) - 1)
    sign = tl.where((nib & 8) != 0, -1.0, 1.0)
    scale_bits = ((byte & 0x80) << 7) | ((byte & 0x7F) << 4)
    marlin_scale = scale_bits.to(tl.int16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    value = (sign * twice_fp4.to(tl.float32) * 0.5 * marlin_scale) * _FP4_OPERAND_OFFSET

    out = out_ptr + expert * size_n * size_k + n * size_k + k
    tl.store(out, value.to(tl.bfloat16))


def dequant_marlin_nvfp4(
    qweight: torch.Tensor, scales: torch.Tensor, out: torch.Tensor
) -> None:
    """Write ``out[e, n, k]`` (BF16) from Marlin ``qweight`` and processed ``scales``.

    ``qweight`` is ``[E, K / 16, 2 * N]`` int32 from ``gptq_marlin_repack`` and
    ``scales`` is ``[E, K / 16, N]`` from ``nvfp4_marlin_process_scales``.
    """
    num_experts, size_n, size_k = out.shape
    assert size_n % 64 == 0 and size_k % 64 == 0, (size_n, size_k)
    assert qweight.is_contiguous() and scales.is_contiguous() and out.is_contiguous()
    grid = (size_n // 64, size_k // 64, num_experts)
    _dequant_marlin_nvfp4_kernel[grid](
        qweight,
        scales.view(torch.uint8),
        out,
        size_n,
        size_k,
        qweight.stride(0),
        scales.stride(0),
        BLOCK_N=64,
        BLOCK_K=64,
    )
