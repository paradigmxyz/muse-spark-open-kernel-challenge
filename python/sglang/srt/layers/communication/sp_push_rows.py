"""K3 push collectives on eight SM90 ranks (SM100/SM103 in k3_sp_collective).

For 1-4 MiB BF16 shards on H200, push beats NCCL gather and custom all-reduce. Reduce-scatter sums in rank
order in FP32 and rounds once to BF16. Both kernels clear their slots. Gather can turn +0.0 into -0.0 because
an all-zero word marks an empty slot.
"""

import torch

from sglang.srt.environ import envs

SLOT = 4 << 20
_REGISTERED = []


def _comm(group):
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    comm = group.ca_comm
    ok = (
        group.world_size == 8
        and isinstance(comm, CustomAllReduceV2)
        and not comm.disabled
    )
    return comm if ok and torch.cuda.get_device_capability() == (9, 0) else None


def reserve(group):
    """Request SLOT bytes at model build, in the same order on all ranks."""
    comm = _comm(group)
    if comm is not None:
        comm.reserve_push_capacity(SLOT)


def _ops(group, shard, blocks):
    comm, nbytes = _comm(group), shard.numel() * shard.element_size()
    if (
        comm is None
        or shard.dtype != torch.bfloat16
        or not shard.is_contiguous()
        or nbytes % 16
        or not 1 << 20 <= nbytes <= min(SLOT, comm.max_push_size)
        or blocks >= comm._push_counter.numel()  # An extra block advances the counters.
        or envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get()
        or torch.compiler.is_compiling()
        or (_REGISTERED and _REGISTERED[0] is not comm.obj)
    ):
        return None
    from sglang.kernels.ops.communication import sp_collective

    # Slot growth can replace comm.obj before first use.
    if not _REGISTERED:
        sp_collective.register_comm(comm.obj)
        _REGISTERED.append(comm.obj)
    return sp_collective


def all_gather(group, shard):
    """Gather [rows, width] shards in rank order. Push requires multicast. None selects fallback."""
    ops = shard.dim() == 2 and _ops(group, shard, 128)
    if ops:
        out = shard.new_empty((shard.shape[0] * group.world_size, shard.shape[1]))
        return ops.all_gather(group.world_size, shard, out, tuning=ops.Tuning(128, 512))


def reduce_scatter(group, out, full):
    """Write this rank's rows of the custom all-reduce of full into out. Return whether it ran."""
    ops = (
        full.dtype == out.dtype
        and full.is_contiguous()
        and full.numel() == out.numel() * group.world_size
        and group._resolve_outplace_all_reduce_method(full) == "ca"
        and _ops(group, out, 64)
    )
    if ops:
        ops.reduce_scatter_res(group.world_size, full, out, tuning=ops.Tuning(64, 512))
    return bool(ops)
