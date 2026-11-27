import logging
from dataclasses import dataclass
from typing import Optional

import torch

from sglang.kernels.ops.communication import nvlink_comm as _nc
from sglang.srt.layers.muse_spark import hopper as _sw
from sglang.srt.layers.muse_spark.hopper.sp import hopper_sp
from sglang.srt.runtime_context import get_forward, get_parallel

logger = logging.getLogger(__name__)


@dataclass
class _CollectiveContext:
    initialized: bool = False
    buffer: Optional[torch.Tensor] = None
    pull_ptr: Optional[int] = None


def _context() -> _CollectiveContext:
    sp = hopper_sp()
    sp.coll = sp.coll or _CollectiveContext()
    return sp.coll


def agree(ok) -> bool:
    import torch.distributed as dist

    flag = torch.tensor([1 if ok else 0], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=get_parallel().tp_group.cpu_group)
    return bool(flag.item())


def agreed(step):
    try:
        r = step()
    except Exception as e:
        logger.warning("symm-mem setup failed: %r", e)
        r = None
    return r if agree(r is not None) else None


def symm_ok() -> bool:
    return hopper_sp().symm_ok


def mc_alloc(group_name, device, *shape, dtype):
    import torch.distributed._symmetric_memory as symm_mem

    def handle():
        h = symm_mem.rendezvous(t, group_name)
        return h if int(getattr(h, "multicast_ptr", 0) or 0) else None

    t = agreed(lambda: symm_mem.empty(*shape, dtype=dtype, device=device))
    h = t is not None and agreed(handle)
    return (t, h) if h else None


def _comm():
    ca = get_parallel().tp_group.ca_comm
    ok = ca is not None and not ca.disabled and ca.has_multicast
    return ca.obj if ok and ca.obj.pull is not None else None


def _pull_rs_ok(buf, hdl):
    w = hdl.world_size
    full = buf[: 16 * w].view(2 * w, 8).fill_(hdl.rank + 1)
    out = full.new_empty((2, 8))
    _nc.reduce_scatter_pull(_comm(), full, out, in_mc_ptr=hdl.multicast_ptr)
    return bool((out == w * (w + 1) // 2).all()) or None


def _buffer(g, dev):
    context = _context()
    if context.initialized:
        return context.buffer
    if torch.cuda.is_current_stream_capturing():
        return None
    st, dt = None, torch.bfloat16
    if symm_ok() and (a := mc_alloc(g, dev, _sw.EXT_BUF_BYTES // 2, dtype=dt)):
        buf, hdl = a
        w = hdl.world_size

        def ok():
            src = torch.full((8,), hdl.rank, dtype=dt, device=dev)
            torch.ops.symm_mem.multimem_all_gather_out(src, g, buf[: 8 * w])
            want = torch.arange(w, dtype=dt, device=dev).repeat_interleave(8)
            return torch.equal(buf[: 8 * w], want) or None

        if agreed(ok):
            st = buf
            if agreed(lambda: _comm() and _nc._jit_pull_module(dt, 4) or None) and (
                agreed(lambda: _pull_rs_ok(buf, hdl))
            ):
                context.pull_ptr = hdl.multicast_ptr
    context.buffer = st
    context.initialized = True
    return context.buffer


def all_gather(shard, group_name, world, at=0):
    n = world * shard.numel()
    if (
        shard.dtype is not torch.bfloat16
        or shard.ndim != 2
        or world <= 1
        or (at + n) * 2 > _sw.EXT_AG_MAX_BYTES
        or at % 8
        or (st := _buffer(group_name, shard.device)) is None
    ):
        return None
    out = st[at : at + n]
    torch.ops.symm_mem.multimem_all_gather_out(
        shard.contiguous().view(-1), group_name, out
    )
    return out.view(world * shard.shape[0], shard.shape[1])


def rows_topk(x, scores, ids, group, early=None):
    g, w, i32 = group.device_group.group_name, group.world_size, torch.int32
    out = None
    if {scores.element_size(), ids.element_size()} == {4}:
        k, pair = ids.shape[1], torch.cat([scores.view(i32), ids.view(i32)], dim=1)
        if (
            full := all_gather(pair.view(torch.bfloat16), g, w, w * x.numel())
        ) is not None:
            v = full.view(i32)
            out = (
                v[:, :k].contiguous().view(scores.dtype),
                v[:, k:].contiguous().view(ids.dtype),
            )
            if early is not None:
                early(out[1])
    return all_gather(x, g, w), out


def matmul_reduce_scatter(x, weight, group, out=None):
    g, world = group.device_group.group_name, group.world_size
    rows, n = x.shape[0], x.shape[-1] if weight is None else weight.shape[0]
    if (
        {x.dtype, (x if weight is None else weight).dtype} != {torch.bfloat16}
        or x.ndim != 2
        or rows % world
        or rows * n * 2 > _sw.EXT_AG_MAX_BYTES
        or (st := _buffer(g, x.device)) is None
    ):
        return None
    full = st[: rows * n]
    if weight is None:
        full.view(rows, n).copy_(x)
    else:
        torch.mm(x, weight.t(), out=full.view(rows, n))
    out = full.new_empty((rows // world, n)) if out is None else out
    if pull_ptr := _context().pull_ptr:
        _nc.reduce_scatter_pull(_comm(), full.view(rows, n), out, in_mc_ptr=pull_ptr)
    else:
        torch.ops.symm_mem.reduce_scatter_out(full, g, False, out.view(-1))
    return out


def _agree_mc_capability(comm) -> "bool":
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    local = (
        isinstance(comm, CustomAllReduceV2)
        and not comm.disabled
        and getattr(getattr(comm, "config", None), "num_mc_blocks", None) is not None
    )
    return agree(local)


def _mc_stage(fb, rows: "int", cols: "int"):
    c = get_parallel().tp_group.ca_comm
    if (
        fb is None
        or not fb.forward_mode.is_target_verify()
        # Against push all-reduce on 8 H200s, staging cost 0.27 us at 32 rows and
        # saved 0.27, 2.5 and 5.7 us at 64, 128 and 256 rows (the largest measured).
        or not 64 <= rows <= 256
        or get_forward().sp_active
        or not hopper_sp().mc
        or getattr(getattr(c, "config", None), "num_mc_blocks", None) is None
        or rows * cols * 2 > c.max_pull_size
        or not torch.cuda.is_current_stream_capturing()
    ):
        return None
    return c.pull_workspace[: rows * cols * 2].view(torch.bfloat16).view(rows, cols)


def _mc_all_reduce(x):
    from sglang.kernels.ops.communication import all_reduce as ar

    c = get_parallel().tp_group.ca_comm.obj
    m = ar.get_all_reduce_module(x.dtype, c.world_size)
    m.all_reduce(c, x, "2shot_pull_early_pdl", None, True)
    return x


def all_reduce_policy(comm):
    from sglang.srt.distributed.device_communicators import custom_all_reduce_v2 as car
    from sglang.srt.distributed.device_communicators.configs import (
        custom_all_reduce_v2 as cfg,
    )

    if not isinstance(comm, car.CustomAllReduceV2) or comm.disabled:
        return None
    if comm.world_size != 8:
        return comm, comm.config
    mb = 1 << 20
    comm.reserve_push_capacity(cfg.two_shot_push_slot_bytes(4 * mb, 8))
    g = comm.config.graph._replace(
        # At 128 KiB on H200 TP8, one-shot push took 5.49 us and two-shot took
        # 4.49 us. End the inclusive one-shot range one 16-byte vector earlier.
        one_shot_push_threshold=128 * 1024 - 16,
        two_shot_push_threshold=4 * mb,
        mc=cfg.Range(2 * mb, 128 * mb),
    )
    c = comm.config._replace(
        graph=g.clip(
            max_push_bytes=comm.max_push_size,
            max_pull_bytes=comm.max_pull_size,
            world_size=8,
        )
    )
    return comm, c
