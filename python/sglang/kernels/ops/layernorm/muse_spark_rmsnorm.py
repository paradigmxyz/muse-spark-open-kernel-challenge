from __future__ import annotations
import torch
import triton
import triton.language as tl
from sglang.kernels.jit.utils import is_arch_support_pdl
@triton.jit
def _muse_spark_rmsnorm_kernel(
    X,
    W,
    OUT,
    eps,
    H: tl.constexpr,
    BH: tl.constexpr,
    HAS_W: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0)
    cols = tl.arange(0, BH)
    mask = cols < H
    x = tl.load(X + row * H + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(tl.where(mask, x * x, 0.0)) / H
    rstd = tl.rsqrt(var + eps)
    if HAS_W:
        w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
        y = (x * rstd) * w
    else:
        y = x * rstd
    tl.store(OUT + row * H + cols, y.to(tl.bfloat16), mask=mask)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
def muse_spark_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor | None, eps: float
) -> torch.Tensor:
    M, H = x.shape
    out = torch.empty_like(x)
    pdl = is_arch_support_pdl()
    _muse_spark_rmsnorm_kernel[(M,)](
        x,
        weight if weight is not None else x,
        out,
        eps,
        H,
        triton.next_power_of_2(H),
        HAS_W=weight is not None,
        USE_PDL=pdl,
        num_warps=8,
        **({"launch_pdl": True} if pdl else {}),
    )
    return out
@triton.jit
def _muse_spark_rmsnorm_permute_kernel(
    X,
    W,
    OUT,
    XP,
    eps,
    H: tl.constexpr,
    BH: tl.constexpr,
    HAS_W: tl.constexpr,
    WRITE_OUT: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0)
    cols = tl.arange(0, BH)
    mask = cols < H
    x = tl.load(X + row * H + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(tl.where(mask, x * x, 0.0)) / H
    rstd = tl.rsqrt(var + eps)
    if HAS_W:
        w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
        y = (x * rstd) * w
    else:
        y = x * rstd
    yb = y.to(tl.bfloat16)
    if WRITE_OUT:
        tl.store(OUT + row * H + cols, yb, mask=mask)
    y5 = tl.reshape(yb, (BH // 128, 4, 4, 4, 2))
    yp = tl.trans(y5, 0, 2, 3, 1, 4)
    tl.store(XP + row * H + cols, tl.reshape(yp, (BH,)), mask=mask)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
def muse_spark_rmsnorm_permute(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
    xp: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    M, H = x.shape
    assert xp.shape == x.shape and xp.dtype == x.dtype
    assert H % 128 == 0
    pdl = is_arch_support_pdl()
    _muse_spark_rmsnorm_permute_kernel[(M,)](
        x,
        weight if weight is not None else x,
        out if out is not None else x,
        xp,
        eps,
        H,
        triton.next_power_of_2(H),
        HAS_W=weight is not None,
        WRITE_OUT=out is not None,
        USE_PDL=pdl,
        num_warps=8,
        **({"launch_pdl": True} if pdl else {}),
    )
    return xp
