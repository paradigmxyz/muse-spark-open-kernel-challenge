"""SP prefill MoE without the all-gather: each rank publishes its expert-input shard into a symmetric buffer and the
large-M MoE gather reads the routed rows straight from the owner ranks (kernels/jit/csrc/moe/muse_spark_nvfp4/
muse_nvfp4_moe_large.cuh, moe_large_gather_t<true>).

Two slots alternate by MoE-layer ordinal (the model has an even number of MoE layers, so consecutive layers, also
across chunks, never share one). One barrier after each publish makes the shards visible, and since every rank must
pass layer L + 1's barrier, nobody still reads slot L % 2 when layer L + 2 overwrites it.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch

from sglang.srt.environ import envs

_HD = 4096
_SLOTS = 2


class _Region:
    def __init__(self, *, rows: int, group_name: str, world: int, device: torch.device, ):
        from torch._C._distributed_c10d import _SymmetricMemory

        # Outside inference mode: an inference tensor rejects the in-place write under graph capture.
        slot_rows = rows
        with torch.inference_mode(False):
            flat = _SymmetricMemory.empty_strided_p2p(
                (_SLOTS * slot_rows * _HD,), [1], torch.bfloat16, device, group_name
            )
        self.handle = _SymmetricMemory.rendezvous(flat)
        assert self.handle is not None
        self.slots = flat.view(_SLOTS, slot_rows, _HD)
        slot_bytes = slot_rows * _HD * 2
        bases = getattr(self.handle, "buffer_ptrs", None)
        if bases is None:
            bases = [self.handle.get_buffer(r, [1], torch.uint8).data_ptr() for r in range(world)]
        tables = []
        for slot in range(_SLOTS):
            ptrs = [int(bases[r]) + slot * slot_bytes for r in range(world)]
            tables.append(torch.tensor(ptrs, dtype=torch.int64, device=device))
        self.tables = tables
        self.rows = rows


_regions: Dict[torch.device, _Region] = {}
_pending: Dict[Tuple[int, Tuple[int, ...]], tuple] = {}


def enabled() -> bool:
    return envs.SGLANG_MUSE_SPARK_SP_REMOTE_GATHER.get()


# Measured on 8xH200 (modal/logs/sp_moe_overlap1.log): 16 SMs at 16K tokens -123 us/layer vs the all-gather path,
# but overlap loses at 752 tokens (+46 us), so small prefills run the gather first.
_OVERLAP_MIN_TOKENS = 8192


def overlap_sms(num_tokens: int) -> int:
    """SMs the remote gather keeps while the first expert GEMM runs on the rest (0: run them one after another)."""
    return int(envs.SGLANG_MUSE_SPARK_SP_MOE_OVERLAP_SMS.get()) if num_tokens >= _OVERLAP_MIN_TOKENS else 0


def setup(*, max_shard_rows: int) -> None:
    """Allocate and rendezvous the symmetric slots (collective: every TP rank calls it once at init)."""
    from sglang.srt.runtime_context import get_parallel

    tp = get_parallel().tp_group
    device = torch.device("cuda", torch.cuda.current_device())
    if device in _regions or tp.world_size <= 1:
        return
    _regions[device] = _Region(
        rows=max_shard_rows, group_name=tp.cpu_group.group_name, world=tp.world_size, device=device
    )


def publish(shard: torch.Tensor, *, ordinal: int) -> Optional[torch.Tensor]:
    """Publish this rank's [rows, 4096] shard; return a [rows * world, 4096] placeholder for the MoE call, or None
    when the slots cannot take it (the caller all-gathers instead). The placeholder is never read."""
    region = _regions.get(shard.device)
    if region is None or shard.dtype != torch.bfloat16 or shard.dim() != 2 or shard.shape[1] != _HD:
        return None
    rows = shard.shape[0]
    if rows == 0 or rows > region.rows:
        return None
    slot = ordinal % _SLOTS
    region.slots[slot, :rows].copy_(shard)
    region.handle.barrier(channel=0)
    world = region.tables[slot].numel()
    placeholder = shard.new_empty((rows * world, _HD))
    _pending[(placeholder.data_ptr(), tuple(placeholder.shape))] = (region.tables[slot], rows)
    return placeholder


def lookup(hidden_states: torch.Tensor) -> Optional[tuple]:
    """(peer table, shard rows) for a published placeholder, consumed once; None otherwise."""
    return _pending.pop((hidden_states.data_ptr(), tuple(hidden_states.shape)), None)


def is_placeholder(hidden_states: torch.Tensor) -> bool:
    return (hidden_states.data_ptr(), tuple(hidden_states.shape)) in _pending
