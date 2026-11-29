"""Two-stage peer gather for sequence-parallel expert inputs."""

import torch

GATHER_BARRIER_TIMEOUT_MS = 30_000


class MoeGather:
    """Gather expert inputs into rank-ordered token shards."""

    def __init__(self, local, symm_mem, copy_stream, group_name, rank, world):
        self.storage = symm_mem.empty(
            local.shape, dtype=local.dtype, device=local.device
        )
        self.handle = symm_mem.rendezvous(self.storage, group=group_name)
        self.buffers = [
            self.handle.get_buffer(peer, local.shape, local.dtype)
            for peer in range(world)
        ]
        self.copy = copy_stream
        self.rank, self.world = rank, world

    def start(self, local):
        """Start gathering and return the output with per-stage waits."""
        full = local.new_empty((self.world * local.shape[0], local.shape[1]))
        shards = full.chunk(self.world)
        half = self.world // 2
        first = 0 if self.rank < half else half
        self.copy.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.copy):
            self.buffers[self.rank].copy_(local)
            self.handle.barrier(channel=1, timeout_ms=GATHER_BARRIER_TIMEOUT_MS)
            self._pull(shards, local, first, half)
            first_ready = self.copy.record_event()
            self._pull(shards, local, half - first, half)

        def wait_first():
            # Wait for the first stage while leaving the copy stream forked.
            torch.cuda.current_stream().wait_event(first_ready)

        def wait_full():
            torch.cuda.current_stream().wait_stream(self.copy)
            # Every peer has finished reading before the next call publishes.
            self.handle.barrier(channel=0, timeout_ms=GATHER_BARRIER_TIMEOUT_MS)

        return full, (half * local.shape[0], first == 0, wait_first, wait_full)

    def _pull(self, shards, local, base, count):
        # Rotate within each half to spread concurrent source traffic.
        for step in range(count):
            peer = base + (self.rank + step) % count
            source = local if peer == self.rank else self.buffers[peer]
            shards[peer].copy_(source)
