import torch
import triton
import triton.language as tl

_BLOCK_D = 1024


@triton.jit
def _scale_rows_silu_and_mul_kernel(
    x_ptr,
    out_ptr,
    expert_scales_ptr,
    row_experts_ptr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = offs < D
    scale = tl.load(expert_scales_ptr + tl.load(row_experts_ptr + row)).to(tl.float32)
    dtype = out_ptr.dtype.element_ty
    base = row.to(tl.int64) * 2 * D
    gate = tl.load(x_ptr + base + offs, mask=mask).to(tl.float32)
    up = tl.load(x_ptr + base + D + offs, mask=mask).to(tl.float32)
    gate = (gate * scale).to(dtype).to(tl.float32)
    up = (up * scale).to(dtype).to(tl.float32)
    out = gate / (1.0 + tl.exp(-gate)) * up
    tl.store(out_ptr + row.to(tl.int64) * D + offs, out.to(dtype), mask=mask)


def scale_rows_silu_and_mul(
    x: torch.Tensor,
    expert_scales: torch.Tensor,
    row_experts: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """``silu_and_mul`` of ``x[r] * expert_scales[row_experts[r]]``, in one pass.

    The scaled row is rounded once to x's dtype first. The product of two BF16
    values is exact in FP32, so this rounds like a BF16 multiply (``__hmul2``),
    as in Marlin's global-scale epilogue. SiLU and the product then run in FP32
    as in ``silu_and_mul``.
    """
    rows, dim = x.shape[0], x.shape[1] // 2
    if rows == 0:
        return out
    _scale_rows_silu_and_mul_kernel[(rows, triton.cdiv(dim, _BLOCK_D))](
        x,
        out,
        expert_scales,
        row_experts,
        D=dim,
        BLOCK_D=_BLOCK_D,
        num_warps=4,
    )
    return out
