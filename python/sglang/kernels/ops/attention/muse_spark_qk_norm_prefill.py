"""Muse prefill QK norm in one kernel: e4m3 q, k (normed; RoPE when given) and raw v, bitwise to the stock prefill chain
(Triton FusedQKNorm at T * 18 >= 8192, FA3's q cast, set_kv_buffer's k / v casts). jit/csrc/muse_spark/qk_norm_prefill.cuh."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_module(rope: bool) -> Module:
    # No PDL: with SP async TP, the qkv_proj before it is torch's fused_all_gather_matmul, which ends in a cross-GPU
    # symm_mem barrier; as its PDL dependent, this kernel's waiting CTAs could hold SMs that barrier still needs.
    args = make_cpp_args(rope, False)
    return load_jit(
        "muse_spark_qk_norm_prefill",
        *args,
        cuda_files=["muse_spark/qk_norm_prefill.cuh"],
        cuda_wrappers=[("run", f"muse_spark_qk_norm_prefill<{args}>")],
    )


def qk_norm_prefill(qkv: torch.Tensor, positions: Optional[torch.Tensor], cos_sin_cache: Optional[torch.Tensor], eps: float):
    t, f8 = qkv.shape[0], torch.float8_e4m3fn
    q = torch.empty(t, 1024, dtype=f8, device=qkv.device)
    k = torch.empty(t, 128, dtype=f8, device=qkv.device)
    v = torch.empty(t, 128, dtype=f8, device=qkv.device)
    _jit_module(cos_sin_cache is not None).run(qkv, q, k, v, positions, cos_sin_cache, float(eps))
    return q, k, v
