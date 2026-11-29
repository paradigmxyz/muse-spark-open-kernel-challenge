"""Copy-engine qkv all-gather and o_proj all-to-all for sequence-parallel prefill.

qkv pulls the peers' staged input shards in ring order after one barrier,
feeding the shard GEMMs; o_proj pushes the attention output to the token owners
and runs one GEMM against the whole o_proj weight, which the copy stream
gathers from the peers' symmetric-memory shards during the qkv GEMMs. Copies
are whole blocks (graph dedup cannot update 2-D copies). Barriers keep the
rings in step (copies meeting at one GPU share its links). One buffer per rank
holds its staged shard, then the rows pushed to it: the o_proj entry barrier
follows every rank's qkv GEMMs, i.e. its pulls, and the next staging follows
this rank's o_proj, which waited for all rows.
"""

import torch

_STAGED, _PUSH, _ROWS_IN = 0, 1, 2  # signal channels (_ROWS_IN + row block)
_SLOTS = 3  # pulled qkv input shards in flight
_BLOCKS = 4  # o_proj row blocks; one's GEMM starts once its rows have landed
MIN_TOKENS = 24576  # below it the weight gather outlasts the qkv GEMMs


class SPProjections:
    """Buffers and streams of one device's TP group for up to ``max_rows``
    tokens per rank; every layer's o_proj weight moves to symmetric memory."""

    def __init__(self, group, max_rows: int, o_weights: list):
        import torch.distributed._symmetric_memory as symm_mem

        self.world, self.rank = group.world_size, group.rank_in_group
        self.max_rows = max_rows
        self.hidden, self.o_in = o_weights[0].shape
        dtype, device = o_weights[0].dtype, o_weights[0].device
        # Allocations and handles stay referenced (views do not).
        self.buffer = symm_mem.empty(max_rows * self.hidden, dtype=dtype, device=device)
        self.handle = symm_mem.rendezvous(self.buffer, group.device_group)
        size = self.hidden * self.o_in
        self.weight_buffer = symm_mem.empty(len(o_weights) * size, dtype=dtype, device=device)
        self.weight_handle = symm_mem.rendezvous(self.weight_buffer, group.device_group)
        self.weights = [
            [self.weight_handle.get_buffer(p, w.shape, dtype, i * size) for i, w in enumerate(o_weights)]
            for p in range(self.world)
        ]
        for local, w in zip(self.weights[self.rank], o_weights):
            local.copy_(w.data)
            w.data = local
        self.gathered = None  # (layer, its o_proj shards [world, hidden, o_in])
        self.copy_stream = torch.cuda.Stream(device=device)
        self.push_stream = torch.cuda.Stream(device=device)
        self.gemm_stream = torch.cuda.Stream(device=device)
        self._views = {}

    def _view(self, peer: int, *shape) -> torch.Tensor:
        key = (peer, shape)
        if key not in self._views:
            self._views[key] = self.handle.get_buffer(peer, shape, torch.bfloat16)
        return self._views[key]

    def _gather_weight(self, layer: int, shards: torch.Tensor) -> None:
        """Pull the peers' o_proj shards of ``layer`` on the copy stream (ring
        order). Local copies stay off copy streams: they may run on SMs."""
        with torch.cuda.stream(self.copy_stream):
            for step in range(1, self.world):
                peer = (self.rank + step) % self.world
                shards[peer].copy_(self.weights[peer][layer])
        self.gathered = (layer, shards)

    def qkv(self, shard: torch.Tensor, weight: torch.Tensor, layer: int) -> torch.Tensor:
        """all_gather(shard) @ weight.T; also gathers ``layer``'s o_proj weight."""
        rows, world, rank = shard.shape[0], self.world, self.rank
        main, pull = torch.cuda.current_stream(), self.copy_stream
        streams = (main, self.gemm_stream)
        self._view(rank, rows, self.hidden).copy_(shard)
        out = shard.new_empty(world * rows, weight.shape[0])
        slots = [shard.new_empty(rows, self.hidden) for _ in range(_SLOTS)]
        shards = shard.new_empty(world, self.hidden, self.o_in)
        pull.wait_stream(main)
        self.gemm_stream.wait_stream(main)
        with torch.cuda.stream(pull):
            self.handle.barrier(channel=_STAGED)
        torch.mm(shard, weight.t(), out=out[rank * rows : (rank + 1) * rows])
        done = []
        for k in range(world - 1):
            peer, slot, gemm = (rank + 1 + k) % world, slots[k % _SLOTS], streams[(k + 1) % 2]
            if k >= _SLOTS:
                pull.wait_event(done[k - _SLOTS])
            with torch.cuda.stream(pull):
                slot.copy_(self._view(peer, rows, self.hidden))
            gemm.wait_event(pull.record_event())
            with torch.cuda.stream(gemm):
                torch.mm(slot, weight.t(), out=out[peer * rows : (peer + 1) * rows])
            done.append(gemm.record_event())
        self._gather_weight(layer, shards)
        main.wait_stream(pull)
        main.wait_stream(self.gemm_stream)
        return out

    def o_proj(self, x: torch.Tensor, layer: int) -> torch.Tensor:
        """reduce_scatter(x @ W_o.T): this rank's ceil(tokens / world) rows."""
        world, rank, o_in = self.world, self.rank, self.o_in
        rows = -(-x.shape[0] // world)
        main, push = torch.cuda.current_stream(), self.push_stream
        if self.gathered is None or self.gathered[0] != layer:
            shards = x.new_empty(world, self.hidden, o_in)
            self.copy_stream.wait_stream(main)
            self._gather_weight(layer, shards)
            main.wait_stream(self.copy_stream)
        bounds = [rows * i // _BLOCKS for i in range(_BLOCKS + 1)]
        landed = []
        push.wait_stream(main)
        with torch.cuda.stream(push):
            self.handle.barrier(channel=_PUSH)
            entered = push.record_event()
            for block in range(_BLOCKS):
                lo, hi = bounds[block], bounds[block + 1]
                for step in range(1, world):
                    peer = (rank + step) % world
                    src = x[peer * rows + lo : peer * rows + hi]
                    if src.shape[0]:
                        self._view(peer, world, rows, o_in)[rank, lo : lo + src.shape[0]].copy_(src)
                self.handle.barrier(channel=_ROWS_IN + block)  # every rank's rows landed
                landed.append(push.record_event())
        # The weight side by side, and this rank's own rows once no peer still
        # pulls its staged shard.
        shards = self.gathered[1]
        self.gathered = None
        shards[rank].copy_(self.weights[rank][layer])
        weight = torch.cat(shards.unbind(), dim=1)
        inbox = self._view(rank, world, rows, o_in)
        real = min(max(x.shape[0] - rank * rows, 0), rows)
        main.wait_event(entered)
        inbox[rank, :real].copy_(x[rank * rows : rank * rows + real])
        if real < rows:
            inbox[:, real:].zero_()
        out = x.new_empty(rows, self.hidden)
        for block in range(_BLOCKS):
            lo, hi = bounds[block], bounds[block + 1]
            main.wait_event(landed[block])
            rows_in = torch.cat(inbox[:, lo:hi].unbind(), dim=1)
            torch.mm(rows_in, weight.t(), out=out[lo:hi])
        return out
