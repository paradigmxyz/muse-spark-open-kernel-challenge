from __future__ import annotations

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args


@cache_once
def _module(k: int):
    args = make_cpp_args(k)
    return load_jit(
        "hopper_bf16_cluster",
        *args,
        cuda_files=["gemm/hopper_bf16_cluster.cuh"],
        cuda_wrappers=[("run", f"sglang::HopperBf16ClusterKernel<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def use_hopper_bf16_cluster(x: torch.Tensor, w: torch.Tensor) -> bool:
    return (
        x.ndim == 2
        and w.ndim == 2
        and x.dtype == w.dtype == torch.bfloat16
        and x.is_cuda
        and x.device == w.device
        and 1 <= x.shape[0] <= 8
        and x.shape[1] == w.shape[1]
        and x.shape[1] in (2048, 4096, 8192, 16384)
        and 0 < w.shape[0] <= 2048
        and w.shape[0] % 16 == 0
        and x.is_contiguous()
        and w.is_contiguous()
        and x.data_ptr() % 16 == 0
        and w.data_ptr() % 16 == 0
        and torch.cuda.get_device_capability(x.device)[0] == 9
    )


def hopper_bf16_cluster(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Small-M Hopper BF16 GEMM with FP32 intra-cluster split-K reduction.

    Inputs must satisfy use_hopper_bf16_cluster; other shapes stay on the normal
    dispatcher. Compilation is lazy and uses the normal SGLang JIT/stream path.
    """
    out = torch.empty((x.shape[0], w.shape[0]), device=x.device, dtype=x.dtype)
    _module(x.shape[1]).run(x, w, out)
    return out
