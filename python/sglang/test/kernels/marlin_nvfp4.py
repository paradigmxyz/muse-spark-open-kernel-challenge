"""Torch oracles for the Marlin NVFP4 dequant kernel and the dense MoE epilogue.

``dequant_marlin_nvfp4_reference`` mirrors
``sglang.kernels.ops.quantization.marlin_nvfp4_dequant`` line for line.
"""

import torch


def _marlin_nvfp4_index(n: torch.Tensor, k: torch.Tensor, size_n: int):
    """Invert gptq_marlin_repack and marlin_permute_scales for logical (n, k)."""
    nt, nl, kt, kl = n // 64, n % 64, k // 16, k % 16
    t = (nl % 8) * 4 + (kl % 8) // 2
    j = (nl % 16 // 8) * 4 + kl % 2 + 2 * (kl // 8)
    word = kt * (2 * size_n) + nt * 128 + t * 4 + nl // 16
    shift = ((j % 2) * 4 + j // 2) * 4
    p = 8 * (nl % 8) + nl // 8
    scale = kt * size_n + nt * 64 + 4 * (p // 4) + (p % 2) * 2 + (p % 4) // 2
    return word, shift, scale


def _marlin_nvfp4_operand(nib: torch.Tensor, byte: torch.Tensor) -> torch.Tensor:
    """Marlin's BF16 operand: dequant.h's FP4 bits times its FP8-scale bits."""
    exp = (nib >> 1) & 3
    twice_fp4 = ((exp > 0).int() * 2 + (nib & 1)) << (exp.clamp(min=1) - 1)
    sign = torch.where((nib & 8) != 0, -1.0, 1.0)
    scale_bits = ((byte & 0x80) << 7) | ((byte & 0x7F) << 4)
    marlin_scale = scale_bits.to(torch.int16).view(torch.bfloat16).float()
    value = (sign * twice_fp4.float() * 0.5 * marlin_scale) * 2.0**-126
    return value.to(torch.bfloat16)


def dequant_marlin_nvfp4_reference(
    qweight: torch.Tensor, scales: torch.Tensor, *, size_n: int, size_k: int
) -> torch.Tensor:
    """Torch twin of ``dequant_marlin_nvfp4``; returns ``[E, size_n, size_k]``."""
    num_experts = qweight.shape[0]
    n = torch.arange(size_n, device=qweight.device)[:, None]
    k = torch.arange(size_k, device=qweight.device)[None, :]
    word, shift, scale = _marlin_nvfp4_index(n, k, size_n)
    nib = (qweight.reshape(num_experts, -1)[:, word] >> shift) & 15
    byte = scales.view(torch.uint8).reshape(num_experts, -1)[:, scale].int()
    return _marlin_nvfp4_operand(nib, byte)


def dense_epilogue_reference(acc: torch.Tensor, route_scale: torch.Tensor):
    """``fused_moe_kernel`` with ROUND_BEFORE_ROUTED_WEIGHT: FP32 acc to BF16 output."""
    return (acc.to(torch.bfloat16).float() * route_scale.float()).to(torch.bfloat16)
