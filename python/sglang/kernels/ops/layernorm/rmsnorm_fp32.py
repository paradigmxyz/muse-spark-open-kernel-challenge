"""Out-of-place RMSNorm with FP32 statistics and weight multiplication."""

import torch
import triton
import triton.language as tl


WEIGHT_FIRST_CALLS = 0
RESOURCES = {}


@triton.jit
def _rmsnorm_fp32_kernel(X, W, Y, D: tl.constexpr, EPS: tl.constexpr, B: tl.constexpr,
                        HAS_WEIGHT: tl.constexpr = True, WEIGHT_FIRST: tl.constexpr = False):
    row = tl.program_id(0)
    col = tl.arange(0, B)
    x = tl.load(X + row * D + col, col < D, 0).to(tl.float32)
    weight = tl.full((B,), 1, tl.float32)
    if HAS_WEIGHT:
        weight = tl.load(W + col, col < D, 0).to(tl.float32)
    if WEIGHT_FIRST:
        
        x = (x * weight).to(X.dtype.element_ty).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / D + EPS)
    normalized = x * inv_rms
    if not WEIGHT_FIRST:
        normalized = normalized * weight
    tl.store(Y + row * D + col, normalized, col < D)


def rmsnorm_fp32(x: torch.Tensor, weight: torch.Tensor | None, eps: float, *, weight_first: bool = False) -> torch.Tensor:
    """Match ``weight * (x.float() * rsqrt(mean(x.float()**2) + eps))``."""
    assert x.is_cuda and x.is_contiguous()
    assert x.dtype in (torch.bfloat16, torch.float32)
    if weight is not None:
        assert weight.dtype in (torch.bfloat16, torch.float32) and weight.is_contiguous()
        assert x.device == weight.device and weight.shape == (x.shape[-1],)
    output = torch.empty_like(x)
    dim = x.shape[-1]
    rows = x.numel() // dim
    if rows:
        kernel = _rmsnorm_fp32_kernel[(rows,)](
            x,
            weight if weight is not None else x,
            output,
            dim,
            eps,
            triton.next_power_of_2(dim),
            weight is not None,
            weight_first,
            num_warps=4,
            enable_fp_fusion=False,
        )
        global WEIGHT_FIRST_CALLS
        WEIGHT_FIRST_CALLS += int(weight_first)
        key = f"{dim}{'b' if x.dtype == torch.bfloat16 else 'f'}{'s' if weight_first else 'n'}{int(weight is not None)}"
        RESOURCES[key] = f"{getattr(kernel, 'n_regs', '?')}r/{getattr(kernel, 'n_spills', '?')}sp"
    return output
