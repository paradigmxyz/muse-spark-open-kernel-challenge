"""Hopper router logits for 9 to 32 tokens: BF16 hi + lo planes on tensor cores, one launch.

The kernel in ``gemm/muse_spark_router_mma.cuh`` forms the same BF16 products with FP32 accumulation
in one launch and adds them in another order.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

HIDDEN = 8192
EXPERTS = 256
MIN_TOKENS = 9
MAX_TOKENS = 32
_INSTANCES = {16: (2, 1, 128, 8, 0, 1), 32: (4, 1, 128, 4, 3, 2)}


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "muse_spark_router_mma",
        cuda_files=["gemm/muse_spark_router_mma.cuh"],
        cuda_wrappers=[
            (f"m{cap}", f"muse_spark_router_mma<{make_cpp_args(*cfg)}>")
            for cap, cfg in _INSTANCES.items()
        ],
    )


def router_mma_instance(num_tokens: int) -> int:
    """The largest token count of the instance that serves ``num_tokens``."""
    return 16 if num_tokens <= 16 else 32


def router_mma_pack(w: torch.Tensor) -> torch.Tensor:
    """Both BF16 planes of the FP32 ``[256, 8192]`` weight in the kernel's layout."""
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    arrange = lambda t: t.view(16, 2, 8, 256, 4, 8).permute(0, 3, 1, 2, 4, 5)  # noqa: E731
    return torch.stack((arrange(hi), arrange(lo)), dim=2).contiguous().view(-1)


def router_mma_fits(x: torch.Tensor) -> bool:
    """A BF16 ``[9..32, 8192]`` input."""
    return (
        x.dim() == 2
        and MIN_TOKENS <= x.shape[0] <= MAX_TOKENS
        and x.shape[1] == HIDDEN
        and x.dtype == torch.bfloat16
    )


def router_mma(x: torch.Tensor, packed: torch.Tensor) -> torch.Tensor:
    """``x @ (hi + lo).T`` as FP32 ``[M, 256]`` for ``router_mma_fits`` inputs."""
    out = torch.empty((x.shape[0], EXPERTS), dtype=torch.float32, device=x.device)
    getattr(_jit_module(), f"m{router_mma_instance(x.shape[0])}")(packed, x, out)
    return out
