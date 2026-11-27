from __future__ import annotations
import contextlib
import torch
def pynccl_on(group):
    comm = group.pynccl_comm
    return comm.change_state(enable=True) if comm is not None else contextlib.nullcontext()
def tp_vote(values, op=None, group=None) -> list:
    if group is None:
        from sglang.srt.distributed import get_tp_group
        group = get_tp_group()
    t = torch.tensor([float(v) for v in values], dtype=torch.float64)
    if group.world_size > 1:
        torch.distributed.all_reduce(t, op=op or torch.distributed.ReduceOp.MAX, group=group.cpu_group)
    return t.tolist()
