# SPDX-License-Identifier: Apache-2.0
"""Muse Spark decode / verify NVFP4 experts on SM90, one persistent kernel (bank: muse_spark_moe.prepare)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Sequence

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    import torch
    from tvm_ffi.module import Module


@cache_once
def moe_wgs_module(scale_bits: int = 8) -> Module:
    """Build for ``scale_bits``-bit block scales (8 or 6); raises if this GPU cannot run it."""
    module = load_jit(
        "muse_spark_moe_wgs",
        scale_bits,
        cuda_files=["muse_spark/moe_wgs.cuh"],
        cuda_wrappers=[("init", "msp::init"), ("run", "msp::run")],
        extra_cuda_cflags=["-lineinfo", f"-DMSP_SCALE_BITS={scale_bits}"],
    )
    module.init()
    return module


def moe_wgs(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    out: torch.Tensor,
    *,
    bank: Sequence[torch.Tensor],
    global_scales: Sequence[torch.Tensor],
    post_norm_weight: torch.Tensor,
    scratch: Sequence[torch.Tensor],
    local_start: int,
    scale_bits: int = 8,
    use_pdl: bool = False,
    keep: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``out`` = this rank's routed experts on ``x`` [T <= 384, 4096] (global ``topk_ids``), normed and weighted.

    ``keep`` (bool [>= T], read by address, so it may change between graph replays): tokens whose flag is 0 get no
    experts (their ``out`` rows are 0)."""
    moe_wgs_module(scale_bits).run(
        *bank,
        *global_scales,
        post_norm_weight,
        *scratch,
        x,
        topk_ids,
        topk_weights,
        out,
        local_start,
        0 if keep is None else keep.data_ptr(),
        use_pdl,
    )
    return out
