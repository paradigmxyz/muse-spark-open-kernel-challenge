import logging
from typing import Optional

import torch

logger = logging.getLogger(__name__)


class CopyEngineAllGather:
    def __init__(self, group, max_bytes: int):
        self.group, self.max_bytes, self.capacity = group, max_bytes, 0

    def warm_up(self) -> bool:
        for step in (self._allocate, self._connect, self._self_test):
            try:
                err = step(self.group.device)
            except Exception as e:  # noqa: BLE001 -- any failure falls back
                err = repr(e)
            ok = torch.tensor([int(err is None)], dtype=torch.int32)
            torch.distributed.all_reduce(
                ok, op=torch.distributed.ReduceOp.MIN, group=self.group.cpu_group
            )
            if not ok.item():
                logger.warning("Copy-engine all-gather off: %s", err or "a peer failed")
                self.capacity, self.buf, self.handle, self.peers = 0, None, None, None
                return False
        return True

    def _allocate(self, device) -> None:
        import torch.distributed._symmetric_memory as symm

        self.capacity = 1 << (self.max_bytes - 1).bit_length()
        self.buf = symm.empty(self.capacity, dtype=torch.uint8, device=device)
        self.rank, self.world = self.group.rank_in_group, self.group.world_size

    def _connect(self, device) -> None:
        import torch.distributed._symmetric_memory as symm

        self.handle = symm.rendezvous(self.buf, self.group.device_group)
        self.peers = [
            self.handle.get_buffer(r, (self.capacity,), torch.uint8)
            for r in range(self.world)
        ]

    def _self_test(self, device) -> Optional[str]:
        got = torch.empty(self.world, 256, dtype=torch.int32, device=device)
        self._gather(got, torch.full_like(got[0], self.rank))
        if got[:, 0].tolist() != list(range(self.world)):
            return "self-test gathered wrong bytes"
        return None

    def all_gather(self, output: torch.Tensor, shard: torch.Tensor) -> bool:
        nbytes = shard.numel() * shard.element_size()
        if not 0 < nbytes <= self.capacity or not shard.is_contiguous():
            return False
        self._gather(output, shard)
        return True

    def exchange_rows(self, x: torch.Tensor) -> Optional[torch.Tensor]:
        m, k = x.shape
        nbytes = x.numel() * x.element_size()
        if not self.capacity or nbytes > self.capacity or m % self.world:
            return None
        n = nbytes // self.world
        blocks = x.new_empty(self.world, m // self.world, k)
        self._pull(x.contiguous(), blocks, slice(self.rank * n, (self.rank + 1) * n))
        return blocks.transpose(0, 1).reshape(m // self.world, self.world * k)

    def _gather(self, output: torch.Tensor, shard: torch.Tensor) -> None:
        self._pull(shard, output, slice(0, shard.numel() * shard.element_size()))

    def _pull(self, src: torch.Tensor, out: torch.Tensor, at: slice) -> None:
        src = src.view(-1).view(torch.uint8)
        out = out.view(-1).view(torch.uint8).view(self.world, -1)
        self.buf[: src.numel()].copy_(src)
        self.handle.barrier(channel=0)
        for i in range(self.world):
            r = (self.rank + i) % self.world
            out[r].copy_(src[at] if r == self.rank else self.peers[r][at])
        self.handle.barrier(channel=0)
