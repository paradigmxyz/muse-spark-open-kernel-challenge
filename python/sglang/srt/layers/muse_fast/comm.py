
from __future__ import annotations

import logging
import math
from typing import Dict, Optional, Sequence

import torch

logger = logging.getLogger(__name__)

T_MAX = 16640
_SEM_BYTES = 128
_NUM_SEMS = 128


class SymBuf:

    def __init__(self, handle, base: torch.Tensor, offset: int, nbytes: int):
        self.handle, self.base, self.offset, self.nbytes = handle, base, offset, nbytes
        self.local = base[offset : offset + nbytes]
        self.rank, self.world = int(handle.rank), int(handle.world_size)
        self.peer_ptrs = [int(p) + offset for p in handle.buffer_ptrs]
        mc = int(handle.multicast_ptr)
        self.mc_ptr = mc + offset if mc else 0
        self.peer_ptrs_dev = torch.tensor(self.peer_ptrs, dtype=torch.uint64, device=base.device)

    def sub(self, offset: int, nbytes: int) -> "SymBuf":
        assert 0 <= offset and offset + nbytes <= self.nbytes
        return SymBuf(self.handle, self.base, self.offset + offset, nbytes)

    def view(self, dtype: torch.dtype, shape: Sequence[int], offset: int = 0) -> torch.Tensor:
        n = math.prod(shape) * dtype.itemsize
        assert offset % dtype.itemsize == 0 and offset + n <= self.nbytes, (shape, dtype, self.nbytes)
        return self.local[offset : offset + n].view(dtype).view(shape)

    def peer(self, rank: int, dtype: torch.dtype, shape: Sequence[int], offset: int = 0) -> torch.Tensor:
        off = self.offset + offset
        assert off % dtype.itemsize == 0 and offset + math.prod(shape) * dtype.itemsize <= self.nbytes
        return self.handle.get_buffer(rank, tuple(shape), dtype, off // dtype.itemsize)

    def contains(self, t: torch.Tensor) -> bool:
        p = t.data_ptr() - self.peer_ptrs[self.rank]
        return 0 <= p and p + t.numel() * t.element_size() <= self.nbytes

    def mc_of(self, t: torch.Tensor) -> int:
        return self.mc_ptr + (t.data_ptr() - self.peer_ptrs[self.rank])


def _alloc(group_name: str, nbytes: int) -> SymBuf:
    from torch._C._distributed_c10d import _SymmetricMemory

    dev = torch.device("cuda", torch.cuda.current_device())
    with torch.inference_mode(False):
        t = _SymmetricMemory.empty_strided_p2p((nbytes,), (1,), torch.uint8, dev, group_name)
        t.zero_()
    return SymBuf(_SymmetricMemory.rendezvous(t), t, 0, nbytes)


def _align(n: int, a: int = 4096) -> int:
    return (n + a - 1) // a * a


class MuseComm:

    _inst: Optional["MuseComm"] = None

    @classmethod
    def get(cls) -> "MuseComm":
        if cls._inst is None:
            cls._inst = cls()
        return cls._inst

    @classmethod
    def init(cls, **kwargs) -> "MuseComm":
        assert cls._inst is None, "MuseComm already built"
        cls._inst = cls(**kwargs)
        return cls._inst

    def __init__(
        self,
        group=None,
        t_max: int = T_MAX,
        hidden: int = 8192,
        ar_rows: int = 256,
        cols_rows: int = 256,
        bytes_per_token: int = 256,
        flags_bytes: int = 1 << 20,
        use_multicast: Optional[bool] = None,
    ):
        from sglang.kernels.ops.communication import nvlink_comm
        from sglang.kernels.ops.communication.all_reduce import (
            AllReduceAlgo,
            Communicator,
            PullPlane,
            PushPlane,
            custom_all_reduce,
        )
        from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import CustomAllReduceV2
        from sglang.srt.runtime_context import get_parallel

        assert not torch.cuda.is_current_stream_capturing(), "MuseComm must be built outside graph capture"
        self.tp = tp = group or get_parallel().tp_group
        self.rank, self.world = tp.rank_in_group, tp.world_size
        ca = tp.ca_comm
        self.ca = ca if isinstance(ca, CustomAllReduceV2) and not ca.disabled else None
        self._nv, self._car, self._algo = nvlink_comm, custom_all_reduce, AllReduceAlgo
        self._gname = tp.cpu_group.group_name
        self.t_max, self.hidden = t_max, hidden
        W = self.world
        dev = torch.device("cuda", torch.cuda.current_device())
        self.ag = _alloc(self._gname, _align(t_max * hidden * 2))
        self.rs = _alloc(self._gname, _align(t_max * hidden * 2))
        self.slot = _align(cols_rows * hidden * 2)
        sem_off = 2 * W * self.slot
        arb_off = _align(sem_off + _NUM_SEMS * _SEM_BYTES)
        agb_off = arb_off + _align(ar_rows * hidden * 2)
        flags_off = agb_off + _align(t_max * bytes_per_token)
        self.ctl = _alloc(self._gname, flags_off + _align(flags_bytes))
        self.arb = self.ctl.sub(arb_off, agb_off - arb_off)
        self.agb = self.ctl.sub(agb_off, flags_off - agb_off)
        self.flags = self.ctl.sub(flags_off, self.ctl.nbytes - flags_off)
        self._bufs: Dict[str, SymBuf] = dict(ag=self.ag, rs=self.rs, arb=self.arb, agb=self.agb, flags=self.flags)
        self._data = [self.arb, self.ag, self.rs, self.agb]
        has_mc = all(b.mc_ptr != 0 for b in (self.ag, self.rs, self.ctl))
        self.mc = has_mc if use_multicast is None else (use_multicast and has_mc)
        push = None
        if self.mc and cols_rows:
            n_ctr = 4 * torch.cuda.get_device_properties(dev).multi_processor_count + 1
            self._counter = torch.zeros((n_ctr,), dtype=torch.uint32, device=dev)
            push = PushPlane(
                self.rank,
                W,
                workspaces=[self.ctl.peer(r, torch.uint8, (2 * W, self.slot)) for r in range(W)],
                counter=self._counter.view(-1, 1).view(torch.uint8),
                mc_workspace=self.ctl.mc_ptr,
            )
        pull = PullPlane(
            self.rank,
            W,
            semaphores=[self.ctl.peer(r, torch.uint8, (_NUM_SEMS, _SEM_BYTES), sem_off) for r in range(W)],
            mc_semaphore=self.ctl.mc_ptr + sem_off if self.mc else None,
        )
        self.cobj = Communicator(push=push, pull=pull)
        if self.ca is not None:
            self.cobj.set_pull_blocks(self.ca.config.num_pull_blocks)
        if self.mc:
            nvlink_comm._jit_pull_module(torch.bfloat16, 4)
            if push is not None:
                from sglang.kernels.ops.communication.muse_spark_all_gather import _jit_module

                for n in (hidden // 2, hidden):
                    _jit_module(n, W)
        torch.cuda.synchronize()
        torch.distributed.barrier(group=tp.cpu_group)
        if self.rank == 0:
            logger.info(
                "muse_fast comm: multicast=%s (available=%s); AG/RS/AG-bytes via %s, AG-cols via %s, AR via %s; "
                "symmetric %.1f MB per rank",
                self.mc,
                has_mc,
                "nvlink_comm pull" if self.mc else "NCCL",
                "MuseSparkAllGather push plane" if push is not None else "NCCL",
                "CA v2" if self.ca is not None else "NCCL",
                sum(b.nbytes for b in (self.ag, self.rs, self.ctl)) / 2**20,
            )


    def alloc(self, name: str, nbytes: int) -> SymBuf:
        assert name not in self._bufs and not torch.cuda.is_current_stream_capturing()
        torch.cuda.empty_cache()
        b = self._bufs[name] = _alloc(self._gname, _align(nbytes))
        torch.cuda.synchronize()
        torch.distributed.barrier(group=self.tp.cpu_group)
        return b

    def sym(self, name: str) -> SymBuf:
        return self._bufs[name]

    def _sym_of(self, t: torch.Tensor) -> Optional[SymBuf]:
        for b in self._data:
            if b.contains(t):
                return b
        return None


    def ar_input(self, T: int, h: int, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return self.arb.view(dtype, (T, h))

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        b = self._sym_of(x)
        if b is not None and not x.is_contiguous():
            x, b = x.contiguous(), None
        if b is not None and self.ca is not None:
            cfg = self.ca._pick_config(x.numel() * x.element_size(), True)
            if cfg is not None and cfg.algo is self._algo.ONE_SHOT_PUSH:
                return self.ca.custom_all_reduce(x)
            if x.data_ptr() == b.peer_ptrs[self.rank] and cfg is not None:
                return self._car(self.cobj, x, self._algo.TWO_SHOT_PULL, graph_params=b.peer_ptrs_dev)
            x = x.clone()
        if self.ca is not None and self.ca.should_custom_ar(x):
            return self.ca.custom_all_reduce(x)
        return self.tp.all_reduce(x)

    def all_gather_cols(self, x: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        T, n = x.shape
        N = n * self.world
        if out is None:
            out = torch.empty((T, N), dtype=x.dtype, device=x.device)
        if self.cobj.push is None:
            out.copy_(self.tp.all_gather(x, dim=-1))
            return out
        from sglang.kernels.ops.communication.muse_spark_all_gather import _jit_module

        assert x.dtype == torch.bfloat16 and out.is_contiguous()
        x = x.contiguous()
        mod = _jit_module(N, self.world)
        step = self.slot // (N * 2)
        for i in range(0, T, step):
            mod.run(self.cobj, x[i : i + step], None, None, out[i : i + step])
        return out


    def ag_output(self, tp_rows: int, h: int, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return self.ag.view(dtype, (tp_rows, h))

    def rs_input(self, tp_rows: int, h: int, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return self.rs.view(dtype, (tp_rows, h))

    def all_gather_tokens(self, x: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        m, h = x.shape
        if out is None:
            out = self.ag_output(m * self.world, h, x.dtype)
        if not self.mc:
            self.tp.all_gather_into_tensor(out, x.contiguous())
            return out
        b = self._sym_of(out)
        assert b is not None and b.mc_ptr and out.is_contiguous(), "all_gather_tokens: out must be a MuseComm buffer"
        nbk = _ag_blocks(x.numel() * x.element_size())
        self._nv.all_gather_pull(self.cobj, x.contiguous(), out, out_mc_ptr=b.mc_of(out), num_blocks_hint=nbk)
        return out

    def reduce_scatter_tokens(self, x: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        tp_rows, h = x.shape
        assert tp_rows % self.world == 0
        if out is None:
            out = torch.empty((tp_rows // self.world, h), dtype=x.dtype, device=x.device)
        m = tp_rows // self.world
        b = self._sym_of(x) if x.is_contiguous() else None
        if b is not None and self.ca is not None and x.data_ptr() == b.peer_ptrs[self.rank]:
            y = self._car(self.cobj, x, self._algo.TWO_SHOT_PULL, graph_params=b.peer_ptrs_dev)
            out.copy_(y[self.rank * m : (self.rank + 1) * m])
            return out
        if self.ca is not None and x.numel() * x.element_size() <= self.ca.max_size:
            out.copy_(self.all_reduce(x)[self.rank * m : (self.rank + 1) * m])
            return out
        cw = max(8, min(h, (16 << 20) // tp_rows // 8 * 8))
        for c in range(0, h, cw):
            o32 = torch.empty((m, min(cw, h - c)), dtype=torch.float32, device=x.device)
            self.tp.reduce_scatter_tensor(o32, x[:, c : c + cw].float().contiguous())
            out[:, c : c + cw].copy_(o32)
        return out

    def all_gather_bytes(self, x: torch.Tensor) -> torch.Tensor:
        T, nb = x.shape
        assert x.dtype == torch.uint8 and nb % 16 == 0
        out = self.agb.view(torch.uint8, (self.world * T, nb))
        if not self.mc:
            self.tp.all_gather_into_tensor(out, x.contiguous())
        else:
            v = out.view(torch.bfloat16)
            nbk = _ag_blocks(T * nb)
            self._nv.all_gather_pull(
                self.cobj, x.contiguous().view(torch.bfloat16), v, out_mc_ptr=self.agb.mc_of(out), num_blocks_hint=nbk
            )
        return out.view(self.world, T, nb)


def _ag_blocks(shard_bytes: int) -> int:
    return 4 if shard_bytes <= 4 << 20 else 16


