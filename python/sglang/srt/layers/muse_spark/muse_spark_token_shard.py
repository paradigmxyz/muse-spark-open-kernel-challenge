"""Token-row sharding of Muse Spark's per-token work over TP (zero-padded last blocks)."""

from __future__ import annotations

import contextlib
import functools
from typing import Callable, Optional, Sequence

import msgspec
import torch
import torch.nn.functional as F

from sglang.srt.distributed.parallel_state import GroupCoordinator
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.common import ceil_div

# Default threshold and minimum piece: 2x the ~128 rows a pooler GEMM is weight-bound below.
MIN_TOKEN_SHARD_ROWS_PER_RANK = 256
# Tuning value: with 4 pieces ~1/4 of each collective stays exposed.
MAX_TOKEN_SHARD_PIECES = 4

# Callback on one piece: (row slice, the piece's rows of the operand).
PieceFn = Callable[[slice, torch.Tensor], None]
RowsFn = Callable[[slice], None]


def token_shard_min_tokens(world_size: int) -> int:
    if tokens := get_parallel().muse_spark_prefill_sequence_parallel_min_tokens:
        return max(tokens, world_size)
    return MIN_TOKEN_SHARD_ROWS_PER_RANK * world_size


def token_shard_num_pieces(*, num_tokens: int, world_size: int) -> int:
    """Pieces whose per-rank blocks stay at least the minimum shard size."""
    rows_per_rank = ceil_div(num_tokens, world_size)
    pieces = rows_per_rank // MIN_TOKEN_SHARD_ROWS_PER_RANK
    return max(1, min(MAX_TOKEN_SHARD_PIECES, pieces))


@contextlib.contextmanager
def _sm_carveout(sms: Optional[int]):
    previous = torch._C._get_sm_carveout_experimental()
    torch._C._set_sm_carveout_experimental(sms)
    try:
        yield
    finally:
        torch._C._set_sm_carveout_experimental(previous)


class TokenShardLayout(msgspec.Struct, frozen=True, kw_only=True):
    """Piece-major row blocks: rank ``r`` owns block ``r`` of each of ``num_pieces`` runs."""

    num_tokens: int
    world_size: int
    rank: int
    num_pieces: int
    block_rows: int

    @classmethod
    def build(
        cls, *, num_tokens: int, world_size: int, rank: int, num_pieces: int
    ) -> TokenShardLayout:
        return cls(
            num_tokens=num_tokens,
            world_size=world_size,
            rank=rank,
            num_pieces=num_pieces,
            block_rows=ceil_div(num_tokens, world_size * num_pieces),
        )

    @property
    def piece_rows(self) -> int:
        return self.block_rows * self.world_size

    @property
    def padded_tokens(self) -> int:
        return self.piece_rows * self.num_pieces

    @property
    def local_rows(self) -> int:
        return self.block_rows * self.num_pieces

    def padded_piece(self, piece: int) -> slice:
        return slice(piece * self.piece_rows, (piece + 1) * self.piece_rows)

    def token_piece(self, piece: int) -> slice:
        """``padded_piece`` without the padding rows."""
        start = piece * self.piece_rows
        return slice(start, min(start + self.piece_rows, self.num_tokens))

    def local_piece(self, piece: int) -> slice:
        return slice(piece * self.block_rows, (piece + 1) * self.block_rows)

    def take(self, x: torch.Tensor) -> torch.Tensor:
        """This rank's ``[local_rows, ...]`` blocks of the replicated ``x``."""
        if x.shape[0] < self.padded_tokens:
            x = F.pad(x, (0, 0, 0, self.padded_tokens - x.shape[0]))
        blocks = x.reshape(self.num_pieces, self.world_size, self.block_rows, -1)
        return blocks[:, self.rank].reshape(self.local_rows, *x.shape[1:])


class ScatteredRows:
    """Reduce-scatter result still landing: read rows only after ``wait(rows)``."""

    def __init__(
        self,
        *,
        output: torch.Tensor,
        layout: TokenShardLayout,
        events: Sequence[Optional[torch.cuda.Event]],
        operand: torch.Tensor,
    ):
        self.output = output
        self.events = events
        self._layout = layout
        # Read by the comm stream until the last piece lands; freed after waiting for it.
        self._operand = operand

    def wait(self, rows: slice) -> None:
        """Make the current stream wait for the piece holding ``rows``."""
        piece = rows.start // self._layout.block_rows
        if self.events[piece] is not None:
            torch.cuda.current_stream().wait_event(self.events[piece])
        if piece == len(self.events) - 1:
            self._operand = None

    def join(self) -> None:
        """Wait for every piece."""
        self.wait(self._layout.local_piece(len(self.events) - 1))


class DirectCollectives:
    """Symmetric bf16 slots (``widths[i]``, one prefill chunk) for the stock multicast
    kernels on ``blocks[i]`` 1024-thread CTAs (0: NCCL): bitwise-NCCL gathers, fp32 RS."""

    def __init__(
        self,
        group: GroupCoordinator,
        widths: Sequence[int],
        blocks: Sequence[int],
        buffers: Sequence[int],
    ):
        from torch._C._distributed_c10d import _SymmetricMemory

        from sglang.kernels.ops.communication import all_reduce, sp_collective
        from sglang.srt.runtime_context import get_schedule

        world, schedule = group.world_size, get_schedule()
        tokens = schedule.chunked_prefill_size
        if not tokens or tokens < 0:
            tokens = schedule.max_prefill_tokens
        rows = world * MAX_TOKEN_SHARD_PIECES
        rows *= ceil_div(tokens, rows)
        sizes = [0] * len(widths)
        for w, b, i in zip(widths, blocks, buffers):
            sizes[i] = max(sizes[i], rows * w if b else 0)
        sems, cuda, nsem = 2 * sum(sizes), torch.cuda.current_device(), max(blocks)
        with torch.inference_mode(False):
            region = _SymmetricMemory.empty_strided_p2p(
                (sems + 128 * nsem,),
                [1],
                torch.uint8,
                torch.device("cuda", cuda),
                group.cpu_group.group_name,
            )
        handle = _SymmetricMemory.rendezvous(region)
        mc = handle.multicast_ptr
        region[sems:].zero_()
        torch.cuda.synchronize()
        ok = torch.tensor([int(mc != 0)], dtype=torch.int32, device="cpu")
        torch.distributed.all_reduce(
            ok, torch.distributed.ReduceOp.MIN, group.cpu_group
        )
        self.slots = []
        if not ok.item():  # rank-uniform NCCL fallback
            return
        flat = region[:sems].view(torch.bfloat16).split(sizes)
        self.slots = [
            flat[i][: rows * w].view(-1, w) if b else None
            for w, b, i in zip(widths, blocks, buffers)
        ]
        self.mc_delta, self.blocks = mc - region.data_ptr(), blocks
        semaphores = [
            handle.get_buffer(r, [sems + 128 * nsem], torch.uint8)[sems:]
            for r in range(world)
        ]
        pull = all_reduce.PullPlane(
            group.rank_in_group,
            world,
            semaphores=[t.view(nsem, 128) for t in semaphores],
            mc_semaphore=mc + sems,
        )
        self.comm = all_reduce.Communicator(pull=pull)
        self.module = sp_collective._jit_module(world)

    def output(self, slot: int, rows: int, like: torch.Tensor, width: int):
        """``rows`` rows of ``slot`` if it holds ``[rows, width]`` of ``like``'s dtype, or None."""
        out = self.slots[slot] if self.slots else None
        if out is None or len(out) < rows or out.shape[1] != width:
            return None
        return out[:rows] if like.dtype == out.dtype else None

    def gather(self, slot: int, out: torch.Tensor, block: torch.Tensor) -> None:
        mc = out.data_ptr() + self.mc_delta
        self.module.all_gather_direct(
            self.comm, block.view(-1), out.view(-1), mc, self.blocks[slot], 1024
        )

    def scatter(self, slot: int, out: torch.Tensor, full: torch.Tensor) -> None:
        """``out`` = this rank's block of the sum of every rank's ``full`` (in ``slot``)."""
        mc = full.data_ptr() + self.mc_delta
        self.module.reduce_scatter_pull(
            self.comm,
            full.view(-1),
            out.view(-1),
            None,
            False,
            mc,
            self.blocks[slot],
            1024,
        )


class SequenceShard:
    """A token-sharded batch's layout and per-piece collectives (on ``comm_stream``)."""

    def __init__(
        self,
        *,
        layout: TokenShardLayout,
        group: GroupCoordinator,
        comm_stream: Optional[torch.cuda.Stream],
        sm_carveout: int = 0,
        direct: Optional[DirectCollectives] = None,
    ):
        self.layout = layout
        self.group = group
        self.comm_stream = comm_stream
        self.sm_carveout = sm_carveout
        self.direct = direct

    def gemm_sms(self, overlapped: bool = True):
        """GEMMs overlapping a collective leave it ``sm_carveout`` SMs (unless not overlapped)."""
        if not self.sm_carveout:
            return contextlib.nullcontext()
        return _sm_carveout(self.sm_carveout if overlapped else None)

    def _comm_context(self):
        if self.comm_stream is None:
            return contextlib.nullcontext()
        self.comm_stream.wait_stream(torch.cuda.current_stream())
        return torch.cuda.stream(self.comm_stream)

    def _record_done(self) -> Optional[torch.cuda.Event]:
        if self.comm_stream is None:
            return None
        event = torch.cuda.Event()
        event.record(self.comm_stream)
        return event

    def _consume_each(
        self, events: Sequence[Optional[torch.cuda.Event]], consume: Callable
    ) -> None:
        for piece, event in enumerate(events):
            if event is not None:
                torch.cuda.current_stream().wait_event(event)
            with self.gemm_sms():
                consume(piece)

    def _join(self) -> None:
        # No record_stream: buffers outlive this join. Every method (and PieceGather.finish)
        # joins before returning, so graph capture never splits a fork.
        if self.comm_stream is not None:
            torch.cuda.current_stream().wait_stream(self.comm_stream)

    def all_gather(
        self,
        local: torch.Tensor,
        *,
        produce: Optional[PieceFn] = None,
        consume: Optional[PieceFn] = None,
        direct: Optional[int] = None,
    ) -> torch.Tensor:
        """Every rank's blocks of ``local`` as ``[num_tokens, ...]``; ``produce`` / ``consume``
        run per piece before / after its collective; ``direct``: symmetric slot."""
        gather = PieceGather(self, local, direct=direct)
        for piece in range(self.layout.num_pieces):
            if produce is not None:
                local_rows = self.layout.local_piece(piece)
                with self.gemm_sms():
                    produce(local_rows, local[local_rows])
            gather.issue(piece)
        return gather.finish(consume)

    def reduce_scatter(
        self,
        full: torch.Tensor,
        *,
        produce: Optional[PieceFn] = None,
        consume: Optional[PieceFn] = None,
        direct: Optional[int] = None,
    ) -> torch.Tensor:
        """Group sum of ``full``, this rank's blocks kept; arguments as in ``all_gather``."""
        layout = self.layout
        if full.shape[0] < layout.padded_tokens:
            full = F.pad(full, (0, 0, 0, layout.padded_tokens - full.shape[0]))
            direct = None
        scattered = self._scatter(full, produce=produce, direct=direct)
        if consume is None:
            self._join()
            return scattered.output

        def consume_piece(piece: int) -> None:
            rows = layout.local_piece(piece)
            consume(rows, scattered.output[rows])

        # Waits for every piece, not for collectives consumers queue (a chained PieceGather).
        self._consume_each(scattered.events, consume_piece)
        return scattered.output

    def _scatter(
        self,
        full: torch.Tensor,
        *,
        produce: Optional[PieceFn],
        direct: Optional[int] = None,
    ) -> ScatteredRows:
        layout = self.layout
        output = full.new_empty((layout.local_rows, *full.shape[1:]))
        scatter = self.group.reduce_scatter_tensor
        if direct is not None:
            scatter = functools.partial(self.direct.scatter, direct)
        events = []
        for piece in range(layout.num_pieces):
            if produce is not None:
                rows = layout.token_piece(piece)
                with self.gemm_sms():
                    produce(rows, full[rows])
            with self._comm_context():
                scatter(
                    output[layout.local_piece(piece)],
                    full[layout.padded_piece(piece)].contiguous(),
                )
            events.append(self._record_done())
        return ScatteredRows(output=output, layout=layout, events=events, operand=full)

    def _produced_operand(
        self, like: torch.Tensor, width: int, direct: Optional[int] = None
    ):
        """Zero-padded ``[padded_tokens, width]`` operand (in slot ``direct`` if it fits), slot."""
        layout = self.layout
        full = None
        if direct is not None and self.direct is not None:
            full = self.direct.output(direct, layout.padded_tokens, like, width)
        if full is None:
            direct, full = None, like.new_empty((layout.padded_tokens, width))
        full[layout.num_tokens :].zero_()
        return full, direct

    def reduce_scatter_produced(
        self,
        *,
        like: torch.Tensor,
        width: int,
        produce: PieceFn,
        consume: Optional[PieceFn] = None,
        direct: Optional[int] = None,
    ) -> torch.Tensor:
        """``reduce_scatter`` of a ``[num_tokens, width]`` operand built piece by piece."""
        full, direct = self._produced_operand(like, width, direct)
        return self.reduce_scatter(
            full, produce=produce, consume=consume, direct=direct
        )

    def scatter_produced(
        self,
        *,
        like: torch.Tensor,
        width: int,
        produce: PieceFn,
        direct: Optional[int] = None,
    ) -> ScatteredRows:
        """``reduce_scatter_produced`` that returns before the pieces land."""
        full, direct = self._produced_operand(like, width, direct)
        return self._scatter(full, produce=produce, direct=direct)

    def all_gather_packed(
        self, tensors: Sequence[Optional[torch.Tensor]]
    ) -> list[Optional[torch.Tensor]]:
        """Gather 2-D 32-bit row blocks bit-exactly in one int32 collective; Nones pass."""
        layout = self.layout
        present = [t for t in tensors if t is not None]
        packed = torch.cat([t.view(torch.int32) for t in present], dim=1)
        gathered = packed.new_empty((layout.padded_tokens, packed.shape[1]))
        # One latency-bound collective for all pieces, then rank-major to token order.
        with self._comm_context():
            self.group.all_gather_into_tensor(gathered, packed)
        self._join()
        gathered = gathered.view(
            layout.world_size, layout.num_pieces, layout.block_rows, -1
        ).transpose(0, 1)
        gathered = gathered.reshape(layout.padded_tokens, -1)[: layout.num_tokens]
        parts = iter(gathered.split([t.shape[1] for t in present], dim=1))
        return [
            None if t is None else next(parts).view(t.dtype).contiguous()
            for t in tensors
        ]


class PieceGather:
    """``SequenceShard.all_gather`` issued piece by piece, then consumed in ``finish``."""

    def __init__(
        self, shard: SequenceShard, local: torch.Tensor, direct: Optional[int] = None
    ):
        layout = shard.layout
        self.shard, self.local, self.events = shard, local, []
        output = None
        if direct is not None and shard.direct is not None and local.dim() == 2:
            output = shard.direct.output(
                direct, layout.padded_tokens, local, local.shape[1]
            )
        self.gather = shard.group.all_gather_into_tensor
        if output is None:
            output = local.new_empty((layout.padded_tokens, *local.shape[1:]))
        else:
            self.gather = functools.partial(shard.direct.gather, direct)
        self.output = output

    def issue(self, piece: int) -> None:
        """Gather the next piece once the current stream's work so far is done."""
        shard, layout = self.shard, self.shard.layout
        assert piece == len(self.events)
        with shard._comm_context():
            block = self.local[layout.local_piece(piece)].contiguous()
            self.gather(self.output[layout.padded_piece(piece)], block)
        self.events.append(shard._record_done())

    def finish(self, consume: Optional[PieceFn] = None) -> torch.Tensor:
        """The gathered ``[num_tokens, ...]`` rows; ``consume`` runs on each landed piece."""
        shard, layout = self.shard, self.shard.layout
        assert len(self.events) == layout.num_pieces
        if consume is not None:

            def consume_piece(piece: int) -> None:
                rows = layout.token_piece(piece)
                consume(rows, self.output[rows])

            shard._consume_each(self.events, consume_piece)
        shard._join()
        return self.output[: layout.num_tokens]
