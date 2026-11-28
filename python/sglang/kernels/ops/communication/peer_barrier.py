"""A barrier between ranks that have mapped each other's buffers (cudaIpc).
"""

import torch

from sglang.kernels.jit.utils import cache_once, load_jit


@cache_once
def _load_peer_barrier():
    return load_jit(
        "peer_barrier",
        cuda_files=["distributed/peer_barrier.cuh"],
        cuda_wrappers=[("barrier", "peer_barrier::barrier")],
    )


def peer_barrier(counters: torch.Tensor, arrays: torch.Tensor, rank: int) -> None:
    """Return (on the current stream) once every rank has reached this barrier."""
    _load_peer_barrier().barrier(counters, arrays, rank)
