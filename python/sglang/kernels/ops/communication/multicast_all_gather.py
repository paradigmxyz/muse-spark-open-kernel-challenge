"""All-gather by multicast stores into a symmetric buffer. The buffer, its multicast
address and the barrier after the stores are the caller's
(``srt/layers/communication/multicast_all_gather.py``)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def jit_module() -> Module:
    return load_jit(
        "multicast_all_gather",
        cuda_files=["distributed/multicast_all_gather.cuh"],
        cuda_wrappers=[("store", "multicast_all_gather_store")],
    )


def multicast_all_gather_store(
    src: torch.Tensor, mc_dst: int, num_blocks: int = 0
) -> None:
    """Store contiguous ``src`` (a multiple of 16 bytes) to the multicast address
    ``mc_dst``, i.e. into every rank's copy of the buffer at that offset."""
    jit_module().store(src, src.numel() * src.element_size(), mc_dst, num_blocks)
