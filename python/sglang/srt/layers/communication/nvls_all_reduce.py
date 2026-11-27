"""Copy-free NVLS collectives on producer-written symmetric activation buffers.

``all_reduce`` uses K3's two-shot pull: ``multimem.ld_reduce`` sums each rank's
shard with FP32 accumulation in NVSwitch, then ``multimem.st`` broadcasts it.
This moves (N + 1) / N of the message per link direction versus NCCL ring's
2 (N - 1) / N. Small messages retain CustomAllReduceV2's copy-free push path.
Above that range, writing directly into ``buffer`` avoids pull staging copies.
"""

import functools
from typing import Optional

import torch

from sglang.srt.layers.communication import k3_ar_fusion
from sglang.srt.runtime_context import get_exec, get_forward, get_parallel

NUM_BLOCKS, UNROLL = 4, 8
# (CTA budget, threads), tuned on SM90 TP8: scatter alone, beside gather, direct gather.
SCATTER_ALONE, SCATTER_BESIDE, GATHER_DIRECT = (64, 512), (32, 512), (16, 512)
SCATTER_MIN_BYTES = 32 << 20  # row-sharded prefill measured from 4096 rows of 4096 up; smaller ones are all-reduced


@functools.cache
def _comm():
    from sglang.kernels.ops.communication import all_reduce_residual
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import CustomAllReduceV2

    if get_exec().deterministic.enable_deterministic_inference:
        return None  # stock all-reduce, as for the FlashInfer fusion: the switch order is unspecified
    comm = get_parallel().tp_group.ca_comm
    if not (isinstance(comm, CustomAllReduceV2) and not comm.disabled and comm.has_multicast and comm.pull_enabled):
        return None
    from sglang.kernels.ops.communication import sp_collective

    all_reduce_residual.register_comm(comm.obj)
    sp_collective.register_comm(comm.obj)
    return comm


def buffer(rows: int, width: int) -> Optional[torch.Tensor]:
    """A [rows, width] bf16 view of this width's symmetric buffer, or None (attention DP, SP, no multicast, or a
    message the custom all-reduce pushes without copies). Every rank of the TP group must ask for the same shape."""
    p = get_parallel()
    if (
        rows > k3_ar_fusion._max_buffer_rows()
        or p.attn_tp_size != p.tp_size
        or torch.compiler.is_compiling()
        or getattr(get_forward(), "sp_active", False)
        or (comm := _comm()) is None
        or _uses_push(comm, rows * width * 2)
    ):
        return None
    return k3_ar_fusion.symm_buffer(f"nvls_all_reduce_{width}", rows, width, torch.bfloat16)


def _uses_push(comm, nbytes: int) -> bool:
    """Whether the communicator selects push for this size (SM90 TP8 default through 4 MiB)."""
    return comm.uses_one_shot_push(nbytes) or comm.uses_two_shot_push(nbytes)


def owns(x: torch.Tensor) -> bool:
    return k3_ar_fusion.find_mc_ptr(x) is not None


def all_reduce(x: torch.Tensor) -> torch.Tensor:
    """Sum ``x``, a view from :func:`buffer`, over the TP group in place and return it."""
    from sglang.kernels.ops.communication import all_reduce_residual

    return all_reduce_residual.all_reduce_pull_res(
        _comm().world_size, x, input_mc_ptr=k3_ar_fusion.get_mc_ptr(x), num_blocks=NUM_BLOCKS, unroll=UNROLL
    )


def reduce_scatter(x: torch.Tensor, out: torch.Tensor, *, beside_other_work: bool = False) -> torch.Tensor:
    """Sum rank r's ``1 / world`` row slice of ``x`` (a :func:`buffer` view, left unchanged) into ``out`` with the
    same ``multimem.ld_reduce`` as :func:`all_reduce`. ``beside_other_work`` leaves the upper pull semaphores to
    :func:`all_gather`.
    """
    from sglang.kernels.ops.communication import sp_collective

    comm = _comm()
    limit = comm.config.num_pull_blocks
    if beside_other_work and limit >= 2:
        limit -= min(GATHER_DIRECT[0], limit // 2)
    blocks, threads = SCATTER_BESIDE if beside_other_work else SCATTER_ALONE
    tuning = sp_collective.Tuning(min(blocks, limit), threads)
    mc_ptr = k3_ar_fusion.get_mc_ptr(x)
    return sp_collective.reduce_scatter_pull(comm.world_size, x, out, input_mc_ptr=mc_ptr, tuning=tuning)


def all_gather(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Multicast-store each rank's ``x`` into its slice of ``out`` (a :func:`buffer` view)."""
    from sglang.kernels.ops.communication import sp_collective

    comm = _comm()
    tuning = sp_collective.Tuning(min(GATHER_DIRECT[0], comm.config.num_pull_blocks // 2), GATHER_DIRECT[1])
    sp_collective.all_gather_direct(comm.world_size, x, out, output_mc_ptr=k3_ar_fusion.get_mc_ptr(out), tuning=tuning)
    return out
