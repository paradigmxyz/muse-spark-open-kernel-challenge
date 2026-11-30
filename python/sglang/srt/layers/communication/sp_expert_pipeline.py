"""SP expert all-gather / reduce-scatter on the copy engines, overlapped with
the experts (``nvfp4_w4a16_moe_sm90(phases=...)``): shards are cut into row
segments [0, a), [a, b), [b, rows); the experts start on segment 0 while 1-2
are pulled, and segments 0-1 are pushed to the peers' inboxes while the GEMMs
of segment 2 run. Inboxes are summed in FP32 and rounded to BF16 once.

Every rank makes the same calls with equal ``rows``, each with two barriers
(side stream before the pulls, main stream after the pushes): a rank rewrites
its shard only after the previous call's second barrier (peers' pulls done),
and a peer's inbox only after this call's first barrier (its sum done).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Callable, Optional

import torch

# Segment bounds as fractions of the shard rows.
SPLITS = (0.25, 0.75)
_ALIGN = 16


class SPExpertPipeline:
    """One symmetric buffer per TP group: this rank's shard [max_rows, h],
    then its inbox [world, max_rows, h]; a side stream for the P2P copies."""

    @classmethod
    def create(
        cls, group, *, max_tokens: int, width: int, dtype: torch.dtype, all_gather
    ) -> Optional["SPExpertPipeline"]:
        """Collective, before capture. ``all_gather(out, inp)``: the routing."""
        world = group.size()
        max_rows = -(-max_tokens // world)
        numel = (1 + world) * max_rows * width
        if world == 1 or max_rows <= 0 or numel * dtype.itemsize > 2**29:
            return None
        import torch.distributed._symmetric_memory as symm_mem

        self = cls()
        self.world, self.max_rows, self.width, self.dtype = world, max_rows, width, dtype
        self.all_gather = all_gather
        self.handle = symm_mem.rendezvous(
            symm_mem.empty(numel, dtype=dtype, device="cuda"), group.group_name
        )
        self.rank = self.handle.rank
        self.stream = torch.cuda.Stream()
        return self

    def supports(self, shard: torch.Tensor) -> bool:
        return (
            2 * _ALIGN <= shard.shape[0] <= self.max_rows
            and shard.shape[1] == self.width
            and shard.dtype == self.dtype
        )

    def _view(self, rank: int, row: int, shape) -> torch.Tensor:
        return self.handle.get_buffer(rank, shape, self.dtype, row * self.width)

    def run(
        self, shard: torch.Tensor, routing: torch.Tensor, experts: Callable, splits=SPLITS
    ) -> torch.Tensor:
        """Gather ``shard`` [rows, h] and ``routing`` [rows, k], run
        ``experts(x, routing, phases)`` once on the gathered rows and return
        the sum over ranks of this shard's rows."""
        world, rank, width = self.world, self.rank, self.width
        rows = shard.shape[0]
        a, b = (int(f * rows / _ALIGN + 0.5) * _ALIGN for f in splits)
        a = min(max(a, _ALIGN), rows - _ALIGN)
        b = min(max(b, a), rows - _ALIGN)
        bounds = [(0, a), (a, b), (b, rows)]
        peers = [(rank + step) % world for step in range(1, world)]
        main, side = torch.cuda.current_stream(), self.stream
        shard = shard.contiguous()
        # Allocated on main, alive until the side stream rejoins.
        gathered = shard.new_empty((world * rows, width))
        output = shard.new_empty((rows, width))
        inbox = self._view(rank, self.max_rows, (world, rows, width))

        def block(t: torch.Tensor, start: int, end: int, peer: int) -> torch.Tensor:
            return t[world * start + peer * (end - start) :][: end - start]

        # Local copies stay on the main stream (they may need SMs, which the
        # experts' persistent GEMMs hold); the side stream only copies P2P.
        self._view(rank, 0, (rows, width)).copy_(shard)
        for start, end in bounds:
            block(gathered, start, end, rank).copy_(shard[start:end])
        pulled = [torch.cuda.Event(), torch.cuda.Event()]
        side.wait_stream(main)
        with torch.cuda.stream(side):
            self.handle.barrier()
            for i, (start, end) in enumerate(bounds):
                for peer in peers:
                    src = self._view(peer, start, (end - start, width))
                    block(gathered, start, end, peer).copy_(src)
                if i != 1:
                    pulled[i // 2].record(side)

        def push(part: int, partial: torch.Tensor) -> None:
            ready = torch.cuda.Event()
            ready.record(main)
            with torch.cuda.stream(side):
                side.wait_event(ready)
                for start, end in bounds[:2] if part == 0 else bounds[2:]:
                    slot = self.max_rows + rank * rows + start
                    for peer in peers:
                        dst = self._view(peer, slot, (end - start, width))
                        dst.copy_(block(partial, start, end, peer))

        full = routing.new_empty((world * rows, routing.shape[1]))
        self.all_gather(full, routing.contiguous())
        full = full.view(world, rows, -1)
        full = torch.cat([full[:, start:end].flatten(0, 1) for start, end in bounds])
        phases = SimpleNamespace(
            input_split=world * a,
            output_split=world * b,
            wait_input=lambda part: main.wait_event(pulled[part]),
            output_ready=push,
        )
        partial = experts(gathered, full, phases)
        for start, end in bounds:
            inbox[rank, start:end].copy_(block(partial, start, end, rank))
        main.wait_stream(side)
        self.handle.barrier()
        torch.sum(inbox, dim=0, out=output)  # FP32 accumulation, one rounding
        return output
