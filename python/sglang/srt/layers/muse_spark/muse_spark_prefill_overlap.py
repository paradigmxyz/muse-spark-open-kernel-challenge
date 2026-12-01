"""Muse Spark prefill SP collectives on a side stream under other token parts' GEMMs.

The side stream rejoins before whole-batch attention (breakable CUDA graphs). Rank r
holds rows [r*n, (r+1)*n) of each part (n = part / tp). Persistent GEMMs hold every SM,
so collectives are peer copies into symmetric-memory buffers between barriers.
"""

from __future__ import annotations

import contextlib
import logging
from typing import Callable, Sequence

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)


@contextlib.contextmanager
def cublas_free_sms():
    """Have cuBLAS GEMMs leave one SM free for the barrier kernels (CUDA graphs capture it)."""
    torch._C._set_sm_carveout_experimental(1)
    try:
        yield
    finally:
        torch._C._set_sm_carveout_experimental(None)


class _SymmetricBuffer:
    """A flat symmetric-memory buffer and every rank's view of it."""

    def __init__(self, numel: int, dtype: torch.dtype, group_name: str):
        import torch.distributed._symmetric_memory as symm_mem

        self.local = symm_mem.empty(numel, dtype=dtype, device=torch.cuda.current_device())
        self.handle = symm_mem.rendezvous(self.local, group_name)
        self.peers = [
            self.handle.get_buffer(rank, (numel,), dtype)
            for rank in range(self.handle.world_size)
        ]


class Pending:
    """A side-stream collective; ``wait()`` joins it. Holds the inputs until then (their memory
    is reusable only once ordered after the side stream's reads)."""

    def __init__(self, event, result: Callable, inputs: Sequence[torch.Tensor]):
        self.event = event
        self.result = result
        self.inputs = inputs

    def wait(self):
        torch.cuda.current_stream().wait_event(self.event)
        self.inputs = None
        return self.result()


class PrefillOverlapComm:
    """Side-stream all-gathers / reduce-scatters of token parts over the TP group; every
    rank issues the same calls (sizes depend only on the token count)."""

    def __init__(
        self, tp_group, parts: int, max_tokens: int, hidden_size: int, expert_width: int
    ):
        self.world = tp_group.world_size
        self.rank = tp_group.rank_in_group
        self.parts = parts
        self.max_tokens = max_tokens
        self.stream = torch.cuda.Stream(priority=-1)
        # Expert halves interleaved with their neighbours' collectives (see forward_overlapped).
        self.interleave = False
        name = tp_group.device_group.group_name
        # attention input; reduce-scatter staging; expert input
        self.x = _SymmetricBuffer(max_tokens * hidden_size, torch.bfloat16, name)
        self.rs = _SymmetricBuffer(max_tokens * hidden_size, torch.bfloat16, name)
        self.experts = _SymmetricBuffer(max_tokens * expert_width, torch.bfloat16, name)
        logger.info(
            "Muse Spark prefill overlap: %d parts, up to %d tokens, %d MiB symmetric buffers",
            parts,
            max_tokens,
            max_tokens * (4 * hidden_size + 2 * expert_width) // 2**20,
        )

    def _issue(self, body: Callable[[], Callable], inputs: Sequence[torch.Tensor]) -> Pending:
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            result = body()
            event = torch.cuda.Event()
            event.record(self.stream)
        return Pending(event, result, inputs)

    def _push(
        self, buf: _SymmetricBuffer, start: int, blocks: Sequence[torch.Tensor], result: Callable, inputs
    ) -> Pending:
        """Write ``blocks[dst]`` at element ``start`` of rank dst's ``buf``, then barrier. The
        local block is an SM copy on this stream; a region's last peer reader preceded a barrier."""
        size = blocks[0].numel()
        buf.peers[self.rank][start : start + size].view_as(blocks[0]).copy_(blocks[self.rank])

        def push() -> Callable:
            for step in range(1, self.world):
                dst = (self.rank + step) % self.world
                buf.peers[dst][start : start + size].view_as(blocks[0]).copy_(blocks[dst])
            buf.handle.barrier(channel=0)
            return result

        return self._issue(push, inputs)

    def all_gather(self, part: int, shard: torch.Tensor, part_tokens: int) -> Pending:
        """Gather the ``[n, d]`` shard into the part's ``[part_tokens, d]`` rows."""
        n, width = shard.shape
        rows = self.x.local[part * part_tokens * width : (part + 1) * part_tokens * width]
        start = (part * part_tokens + self.rank * n) * width
        return self._push(self.x, start, [shard] * self.world, lambda: rows.view(part_tokens, width), (shard,))

    def expert_groups(self, num_tokens: int) -> int:
        """Expert runs per batch: two halves of the parts from SPLIT_MIN_TOKENS tokens on."""
        split = num_tokens >= envs.SGLANG_MUSE_SPARK_PREFILL_OVERLAP_EXPERT_SPLIT_MIN_TOKENS.get()
        return 2 if split and self.parts % 2 == 0 else 1

    def gather_experts(self, part: int, shard: torch.Tensor, groups: int) -> Pending:
        """All-gather a part's ``[n, d]`` expert input into its group of parts, rank-major as one
        gather of each rank's parts in the group would; the group's sums reduce-scatter back as one part."""
        per = self.parts // groups
        group, index = divmod(part, per)
        n, width = shard.shape
        rows = n * self.world * per
        start = (group * rows + (self.rank * per + index) * n) * width
        view = self.experts.local[group * rows * width : (group + 1) * rows * width].view(rows, width)
        return self._push(self.experts, start, [shard] * self.world, lambda: view, (shard,))

    def reduce_scatter(self, part: int, partial: torch.Tensor) -> Pending:
        """Sum a part's ``[part_tokens, d]`` partials over the ranks into this rank's ``[n, d]`` rows."""
        part_tokens, width = partial.shape
        n = part_tokens // self.world
        base = part * part_tokens * width
        slots = self.rs.local[base : base + part_tokens * width].view(self.world, n, width)
        start = base + self.rank * n * width
        return self._push(self.rs, start, partial.split(n), lambda: slots.sum(dim=0), (partial,))
