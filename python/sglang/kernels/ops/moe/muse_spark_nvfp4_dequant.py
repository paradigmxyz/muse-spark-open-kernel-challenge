"""Expand Marlin-repacked NVFP4 MoE weights to dense BF16 on the GPU.

Inputs are the int32 weights and encoded block scales left by
``prepare_moe_nvfp4_layer_for_marlin``. With ``restore_exponent=False`` each
output element is bit-identical to the BF16 operand the Marlin kernel builds on
the fly, tiny scales and signed zeros included, keeping Marlin's 2**-119
exponent offset: Marlin applies the global scale only after rounding the GEMM
result to BF16, so GEMMs that must round where Marlin does keep the offset.
The default (True) removes the offset and returns the plain dequantized values.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _dequant_marlin_nvfp4(
    W,
    S,
    O,
    N: tl.constexpr,
    K: tl.constexpr,
    N0: tl.constexpr,
    N1: tl.constexpr,
    RESTORE: tl.constexpr,
):
    KT: tl.constexpr = 8
    expert = tl.program_id(2)
    nt = N0 // 64 + tl.program_id(0)
    kg = tl.program_id(1) * KT + tl.arange(0, KT)
    words = tl.arange(0, 128)
    packed = tl.load(
        W + (expert * (K // 16) + kg[:, None]) * (N * 2) + nt * 128 + words[None, :],
        kg[:, None] < K // 16,
        0,
    ).to(tl.uint32)
    # Load each packed word once, then transpose the inverse-repack axes into
    # contiguous K.
    code = (packed[:, :, None] >> (4 * tl.arange(0, 8)[None, None, :])) & 15
    code = (
        code.reshape(KT, 8, 4, 4, 2, 2, 2)
        .permute(3, 5, 1, 0, 6, 2, 4)
        .reshape(64, KT * 16)
    )
    n = nt * 64 + tl.arange(0, 64)
    if K == 16:
        # group_size == K uses marlin_utils.get_scale_perms()[1].
        a = n % 32
        c = 8 * ((a % 8) // 2) + 2 * (a // 8) + a % 2
        base = n // 32 * 32
    else:
        a = n % 64
        c = 8 * (a % 8) + a // 8
        base = n // 64 * 64
    p = base + c // 4 * 4 + ((c % 4 & 1) << 1) + ((c % 4) >> 1)
    scale = tl.load(
        S + (expert * (K // 16) + kg[None, :]) * N + p[:, None],
        kg[None, :] < K // 16,
        0,
    ).to(tl.uint32)
    scale = tl.broadcast_to(scale[:, :, None], (64, KT, 16)).reshape(64, KT * 16)
    d = ((code & 7) << 6) | ((code & 8) << 12)
    s = ((scale & 128) << 7) | ((scale & 127) << 4)
    # Use the same BF16 multiply as Marlin, including its tiny-scale behavior.
    bits = (
        tl.inline_asm_elementwise(
            "mul.rn.bf16x2 $0, $1, $2;",
            constraints="=r,r,r",
            args=[d, s],
            dtype=tl.uint32,
            is_pure=True,
            pack=1,
        )
        & 65535
    )
    if RESTORE:
        bits += tl.where((bits & 32767) != 0, 119 << 7, 0)
    k = tl.program_id(1) * KT * 16 + tl.arange(0, KT * 16)
    offset = (expert * (N1 - N0) + n[:, None] - N0) * K + k[None, :]
    valid = (n[:, None] >= N0) & (n[:, None] < N1) & (k[None, :] < K)
    tl.store(O + offset, bits.to(tl.uint16).to(tl.bfloat16, bitcast=True), valid)


def dequant_marlin_nvfp4(
    weight, scales, n_start=0, n_end=None, out=None, *, restore_exponent=True
):
    """Return BF16 [E, n_end-n_start, K] from contiguous Marlin NVFP4 storage.

    Scales are the encoded bytes produced by prepare_moe_nvfp4_layer_for_marlin,
    not numerical FP8 values. Global expert scales are deliberately excluded.
    By default, remove Marlin's internal 2**-119 scale. Set restore_exponent=False
    to retain it through the GEMM and apply the stored global scale afterwards.
    An optional contiguous output supports scratch reuse and CUDA graph capture.
    """
    if type(restore_exponent) is not bool:
        raise ValueError("restore_exponent must be a bool")
    if weight.ndim != 3 or scales.ndim != 3 or weight.dtype != torch.int32:
        raise ValueError(
            "Expected rank-3 int32 Marlin weights and rank-3 encoded scales"
        )
    if scales.dtype not in (torch.float8_e4m3fn, torch.uint8):
        raise ValueError(
            "Expected NVFP4 encoded scales in float8_e4m3fn or uint8 storage"
        )
    if weight.device.type != "cuda" or scales.device != weight.device:
        raise ValueError("Weights and scales must share a CUDA device")
    if not weight.is_contiguous() or not scales.is_contiguous():
        raise ValueError("Marlin weights and scales must be contiguous")
    e, groups, packed_n = weight.shape
    n, k = packed_n // 2, groups * 16
    if e <= 0 or groups <= 0 or packed_n % 2 or n % 64 or n == 0:
        raise ValueError("Invalid Marlin NVFP4 dimensions: N must be divisible by 64")
    if scales.shape != (e, groups, n):
        raise ValueError("Encoded scale shape must be [E, K/16, N]")
    n_end = n if n_end is None else n_end
    if (
        type(n_start) is not int
        or type(n_end) is not int
        or not 0 <= n_start < n_end <= n
    ):
        raise ValueError(
            "Expected a nonempty N slice within the physical Marlin dimensions"
        )
    shape = (e, n_end - n_start, k)
    if out is None:
        out = torch.empty(shape, dtype=torch.bfloat16, device=weight.device)
    elif (
        out.shape != shape or out.dtype != torch.bfloat16 or out.device != weight.device
    ):
        raise ValueError(
            "Output must have the requested shape, BF16 dtype, and CUDA device"
        )
    if not out.is_contiguous():
        raise ValueError("Output must be contiguous")
    if out.untyped_storage().data_ptr() in (
        weight.untyped_storage().data_ptr(),
        scales.untyped_storage().data_ptr(),
    ):
        raise ValueError("Output must not alias packed inputs")
    grid = (triton.cdiv(n_end, 64) - n_start // 64, triton.cdiv(k, 128), e)
    _dequant_marlin_nvfp4[grid](
        weight,
        scales.view(torch.uint8),
        out,
        n,
        k,
        n_start,
        n_end,
        restore_exponent,
        num_warps=4,
    )
    return out
