"""RMS norm of a few wide BF16 rows on Hopper, each row split over a cluster.

A decode-sized ``[M, H]`` RMS norm with one CTA per row is that CTA's serial walk
over a wide row while most SMs sit idle. This kernel splits each row over the CTAs
of a thread-block cluster, which exchange their partial sums of squares through
distributed shared memory, as the row-split form of the fused norm-residual
boundary does (``muse_spark_norm_residual_jit``). Same arithmetic as the
one-CTA-per-row kernel: FP32 sum of squares, one rsqrt, one rounding to BF16.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.kernels.ops.layernorm.muse_spark_norm_residual_jit import (
    hopper_row_ctas_for_num_tokens,
    hopper_row_split_threads,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_module(hidden_size, num_threads, row_ctas, vec):
    # Two CTAs per row (above 64 rows): no early launch, waiting CTAs hold SMs the route plan needs.
    args = make_cpp_args(
        hidden_size, num_threads, row_ctas, vec, row_ctas > 2 and is_arch_support_pdl()
    )
    return load_jit(
        "muse_spark_rms_norm_rows",
        *args,
        cuda_files=["muse_spark/rms_norm_rows.cuh"],
        cuda_wrappers=[("run", f"MuseSparkRmsNormRows<{args}>::run")],
    )


def rms_norm_rows_supported(x, weight):
    """Whether ``rms_norm_rows`` takes this launch: contiguous BF16 rows on sm_90,
    few enough that splitting them engages idle SMs, or 65 to 256 rows of width 4096."""
    return (
        weight is not None
        and x.is_cuda
        and x.dim() == 2
        and x.shape[0] > 0
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and weight.dim() == 1
        and weight.shape[0] == x.shape[1]
        and x.is_contiguous()
        and weight.is_contiguous()
        and torch.cuda.get_device_capability(x.device)[0] == 9
        and (hopper_row_ctas_for_num_tokens(x.shape[1], x.shape[0]) > 1 or (x.shape[1] == 4096 and 64 < x.shape[0] <= 256))
    )


def rms_norm_rows(
    x,
    weight,
    eps,
    out=None,
):
    """``x * rsqrt(mean(x^2) + eps) * weight`` for ``[M, H]`` BF16 rows."""
    num_rows, hidden_size = x.shape
    if out is None:
        out = torch.empty_like(x)
    row_ctas = max(hopper_row_ctas_for_num_tokens(hidden_size, num_rows), 2)
    num_threads, vec = hopper_row_split_threads(hidden_size, row_ctas)
    _jit_module(hidden_size, num_threads, row_ctas, vec).run(x, weight, out, float(eps))
    return out
