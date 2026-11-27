"""Two-half schedule for row-sharded prefill layers (MuseSpark1xModel._two_half).

The chunk's row blocks are cut into two halves: one half's collectives run while the other half computes. Attention,
router and experts stay one call over every row. Compute stays on one stream in a fixed order; reduce-scatters
go to one stream and gathers to another, in the same order on every rank.
"""

from __future__ import annotations

import contextlib
import functools
from typing import List, NamedTuple, Optional, Sequence

import torch


class Half(NamedTuple):
    blocks: range  # indices into RowShards.blocks
    rows: slice  # the half's token rows of the chunk
    own: slice  # this rank's rows of the half in its stream shard


# Tuned on SM90 at TP8, hidden 8192. For 8192..16384 rows in steps of 512, each half starts with
# a 4096-row block (512 local rows), above the norm's 192-row crossover.
# Warm-up compares region outputs bitwise.
WORLD, BLOCK_ROWS, MIN_ROWS, MAX_ROWS, STEP = 8, 4096, 8192, 16384, 512


def validated_rows(num_tokens: int) -> bool:
    return MIN_ROWS <= num_tokens <= MAX_ROWS and num_tokens % STEP == 0


def split_halves(shards) -> Optional[List[Half]]:
    """Two halves of whole ``shards.blocks`` (the second takes any partial block), or None outside that geometry."""
    blocks = shards.blocks
    if (not validated_rows(shards.num_tokens) or shards.comm.world_size != WORLD
            or blocks[0][0].stop - blocks[0][0].start != BLOCK_ROWS):
        return None
    cut = len(blocks) // 2
    halves = []
    for index in (range(0, cut), range(cut, len(blocks))):
        first, last = blocks[index[0]], blocks[index[-1]]
        halves.append(Half(index, slice(first[0].start, last[0].stop), slice(first[2].start, last[2].stop)))
    return halves


@functools.cache
def collective_streams(device: torch.device):
    """(reduce-scatter, gather, router) streams; high priority: their few CTAs never queue behind compute."""
    return tuple(torch.cuda.Stream(device, priority=-1) for _ in range(3))


@functools.cache
def compute_stream(device: torch.device) -> torch.cuda.Stream:
    """Warmed in the preflight (cuBLAS workspace), unlike the caller's."""
    return torch.cuda.Stream(device)


class EventBank:
    """Events recorded in turn, never created at replay: every wait follows its record within one layer (<= 22
    records) plus the joins, so no slot is re-recorded before its wait."""

    def __init__(self):
        self.events, self.next = [torch.cuda.Event() for _ in range(64)], 0

    def record(self, stream) -> torch.cuda.Event:
        event, self.next = self.events[self.next], (self.next + 1) % len(self.events)
        event.record(stream)  # an existing native event: cudaEventRecord only
        return event


@functools.cache
def event_bank(device: torch.device) -> EventBank:
    return EventBank()


def warm(device: torch.device) -> None:
    """Create the streams and every banked event's native handle (preflight, before the vote)."""
    collective_streams(device)
    for event in event_bank(device).events:
        event.record(compute_stream(device))


def _record(stream) -> torch.cuda.Event:
    return event_bank(stream.device).record(stream)


@contextlib.contextmanager
def on_compute_stream(device: torch.device):
    """Run the region on compute_stream, after the caller's work and before what the caller issues next."""
    caller, compute = torch.cuda.current_stream(), compute_stream(device)
    compute.wait_event(_record(caller))
    try:
        with torch.cuda.stream(compute):
            yield
    finally:
        caller.wait_event(_record(compute))


def run_layer(stages, halves: Sequence[Half], ready: Sequence[Optional[torch.cuda.Event]]) -> List[torch.cuda.Event]:
    """Issue one layer of ``stages`` for both halves. ``ready``: per half, the event completing its attention input
    (or None); returns the next layer's."""
    main = torch.cuda.current_stream()
    scatter, gather, router = collective_streams(main.device)
    for half, event in zip(halves, ready):
        if event is not None:
            main.wait_event(event)
        stages.attention_input(half)
    stages.attention()
    reduced = []
    for half in halves:
        stages.attention_output(half)
        scatter.wait_event(_record(main))
        with torch.cuda.stream(scatter):
            stages.reduce_attention(half)
            reduced.append(_record(scatter))
    expert_inputs = []
    for half, event in zip(halves, reduced):
        main.wait_event(event)
        stages.attention_boundary(half)
        bounded = _record(main)
        gather.wait_event(bounded)
        with torch.cuda.stream(gather):
            stages.gather_expert_input(half)
            expert_inputs.append(_record(gather))
    # One router call over the rank's rows of both halves: a call per half rounds differently.
    router.wait_event(bounded)
    with torch.cuda.stream(router):
        stages.route()
        expert_inputs.append(_record(router))
    for event in expert_inputs:
        main.wait_event(event)
    stages.experts()
    scatter.wait_event(_record(main))
    next_ready = []
    for half in halves:
        for i in half.blocks:
            with torch.cuda.stream(scatter):
                stages.ffn_reduce(i)
                block_reduced = _record(scatter)
            main.wait_event(block_reduced)
            stages.ffn_unpool(i)
            gather.wait_event(_record(main))
            with torch.cuda.stream(gather):
                stages.ffn_gather(i)
                gathered = _record(gather)
        next_ready.append(gathered)
    return next_ready


def join(device: torch.device, ready: Sequence[torch.cuda.Event]) -> None:
    """Make the current stream wait for both halves and every collective stream."""
    main = torch.cuda.current_stream()
    for event in ready:
        main.wait_event(event)
    for stream in collective_streams(device):
        main.wait_event(_record(stream))
