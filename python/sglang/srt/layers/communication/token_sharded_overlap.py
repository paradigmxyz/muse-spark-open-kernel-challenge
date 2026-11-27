"""Token-sharded prefill in two micro-batches, collectives on a comm stream.

Transport: copy-engine pushes into symmetric buffers with stream-memop arrival flags (no SMs).
A rank's own rows never go through the copy engine: a same-GPU copy needs SMs, so on the comm stream it would hold
back the peer flags behind compute. The gather copies them on the compute stream; the reduce reads them in place.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Callable, List, Optional, Sequence, Tuple

import msgspec
import torch
import torch.nn.functional as F

from sglang.srt.utils.common import ceil_div

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

if TYPE_CHECKING:
    from sglang.srt.distributed.parallel_state import GroupCoordinator

NUM_MICRO_BATCHES = 2
TOKEN_SHARDED_OVERLAP_MIN_TOKENS = 8192
TOKEN_SHARDED_OVERLAP_MAX_TOKENS = 16384
_MAX_CALLS = 2048
_PROBE_TIMEOUT_S = 10.0


class Pending(msgspec.Struct):
    tensor: torch.Tensor
    event: torch.cuda.Event
    keep: Tuple[torch.Tensor, ...]
    slot: int = -1
    finish: Optional[Callable[[], torch.Tensor]] = None


class CopyEngine:
    """Per-rank symmetric buffers that peers push rows into, and one arrival flag per (call, source rank)."""

    def __init__(
        self,
        tp_group: GroupCoordinator,
        keys: Sequence[tuple],
        max_tokens: int = TOKEN_SHARDED_OVERLAP_MAX_TOKENS,
    ):
        import cuda.bindings.driver as cuda
        import torch.distributed._symmetric_memory as symm_mem

        self.cuda, self._symm, w = cuda, symm_mem, tp_group.world_size
        self.rank, self.w = tp_group.rank_in_group, w
        self._group = tp_group.device_group.group_name
        dev = torch.device("cuda", torch.cuda.current_device())
        rows = ceil_div(max_tokens, NUM_MICRO_BATCHES * w)
        self.bufs = {
            key: symm_mem.empty(
                NUM_MICRO_BATCHES * (1 if key[0] == "pair" else w) * rows * key[1],
                dtype=key[2],
                device=dev,
            )
            for key in keys
        }
        self.flags = symm_mem.empty(_MAX_CALLS * w, dtype=torch.int32, device=dev)
        self.calls, self._stream = 0, None

    def connect(self) -> None:
        handles, error = {}, None
        for key, buf in [*self.bufs.items(), (None, self.flags)]:
            try:
                handles[key] = self._symm.rendezvous(buf, self._group)
            except Exception as e:
                error = error or e
        if error is not None:
            raise error
        self._flag_handle = handles.pop(None)
        self.bufs = {k: (buf, handles[k].buffer_ptrs) for k, buf in self.bufs.items()}

    def begin(self) -> None:
        self.flags.zero_()
        self._flag_handle.barrier(channel=0)
        self.calls = 0

    def _call(self, fn, *args) -> None:
        (r,) = fn(*args)
        if r != self.cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"{fn.__name__}: {r}")

    def copy(self, dst: int, src: int, nbytes: int, stream) -> None:
        self._call(self.cuda.cuMemcpyDtoDAsync, dst, src, nbytes, stream)

    def signal(self, stream, rank: int, w: int) -> int:
        """After this stream's pushes: set this call's flag of `rank` on every peer (ordered after the copies)."""
        slot, self.calls = self.calls, self.calls + 1
        assert slot < _MAX_CALLS
        self._flag_peers(stream, slot, rank, w)
        return slot

    def _flag_peers(self, stream, slot: int, rank: int, w: int) -> None:
        ptrs = self._flag_handle.buffer_ptrs
        addrs = [ptrs[p] + (slot * w + rank) * 4 for p in range(w) if p != rank]
        self._mem_ops(stream, addrs, wait=False)

    def wait(self, stream, slot: int, rank: int, w: int) -> None:
        base = self.flags.data_ptr()
        addrs = [base + (slot * w + p) * 4 for p in range(w) if p != rank]
        self._mem_ops(stream, addrs, wait=True)

    def _mem_ops(self, stream, addrs: List[int], wait: bool) -> None:
        cu, params, t = self.cuda, [], self.cuda.CUstreamBatchMemOpType
        op = (
            t.CU_STREAM_MEM_OP_WAIT_VALUE_32
            if wait
            else t.CU_STREAM_MEM_OP_WRITE_VALUE_32
        )
        geq = int(cu.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_GEQ)
        for addr in addrs:
            p = cu.CUstreamBatchMemOpParams()
            p.operation = op
            v = p.waitValue if wait else p.writeValue
            v.operation, v.address = op, cu.CUdeviceptr(addr)
            v.value, v.flags = 1, geq if wait else 0
            params.append(p)
        self._call(cu.cuStreamBatchMemOp, stream, len(params), params, 0)

    def clear_probe(self) -> None:
        self.flags.zero_()
        for buf, _ in self.bufs.values():
            buf.view(torch.int32)[: 8 * self.w].zero_()
        torch.cuda.current_stream().synchronize()

    def probe(self) -> str:
        """An eager round, then a graph-replayed one; '' when every push, flag and stream wait lands in time."""
        main = torch.cuda.current_stream()
        try:
            self._stream = stream = torch.cuda.Stream()
            src = torch.arange(4, dtype=torch.int32, device=self.flags.device)
            self._srcs = [src + 64 * self.rank + 16 * i for i in range(2)]
            stream.wait_stream(main)
            with torch.cuda.stream(stream):
                self._probe_round(0)
            why = self._probe_landed(0)
            if not why:
                self._graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(
                    self._graph, stream=stream, capture_error_mode="thread_local"
                ):
                    self._probe_round(1)
                with torch.cuda.stream(stream):
                    self._graph.replay()
                why = self._probe_landed(1)
            return why
        except Exception as e:
            return f"probe: {e!r}"
        finally:
            torch.cuda.set_stream(main)

    def _probe_round(self, i: int) -> None:
        stream = self.cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        for _, ptrs in self.bufs.values():
            for p in peer_order(self.rank, self.w):
                dst = ptrs[p] + (i * self.w + self.rank) * 16
                self.copy(dst, self._srcs[i].data_ptr(), 16, stream)
        self._flag_peers(stream, _MAX_CALLS - 1 - i, self.rank, self.w)
        self.wait(stream, _MAX_CALLS - 1 - i, self.rank, self.w)

    def _probe_landed(self, i: int) -> str:
        w, slot = self.w, _MAX_CALLS - 1 - i
        flags = self.flags[slot * w : (slot + 1) * w]
        if not self._drained() or flags.cpu().tolist().count(1) != w - 1:
            return f"round {i}: flags {flags.cpu().tolist()} after {_PROBE_TIMEOUT_S} s"
        want = torch.cat(
            [torch.arange(4, dtype=torch.int32) + 64 * r for r in range(w)]
        )
        for key, (buf, _) in self.bufs.items():
            got = buf.view(torch.int32)[4 * w * i : 4 * w * (i + 1)].cpu()
            if not torch.equal(got, want + 16 * i):
                return f"round {i}: {key[:2]} holds {got.tolist()}"
        return ""

    def _drained(self) -> bool:
        deadline = time.monotonic() + _PROBE_TIMEOUT_S
        while not self._stream.query():
            if time.monotonic() > deadline:
                return False
            time.sleep(0.001)
        return True

    def unblock(self) -> bool:
        """After a failed probe: release this rank's own waits; True once its probe stream is idle."""
        self.flags.fill_(1)
        return self._stream is None or self._drained()


_UNSAFE_TO_FREE: List[CopyEngine] = []


def build_copy_engine(
    tp_group: GroupCoordinator,
    keys: Sequence[tuple],
    max_tokens: int = TOKEN_SHARDED_OVERLAP_MAX_TOKENS,
) -> Tuple[Optional[CopyEngine], str]:
    """A probed copy engine on every rank, or None and why on every rank: each step that can fail is agreed."""
    ce, why = None, ""
    try:
        ce = CopyEngine(tp_group, keys, max_tokens)
    except Exception as e:
        why = f"setup: {e!r}"
    if not agree(not why, tp_group):
        return None, why or "setup failed on a peer"
    try:
        ce.connect()
        ce.clear_probe()
    except Exception as e:
        why = f"rendezvous: {e!r}"
    if not agree(not why, tp_group):
        return None, why or "rendezvous failed on a peer"
    why = ce.probe()
    if agree(not why, tp_group):
        return ce, ""
    try:
        idle = ce.unblock()
    except Exception:
        idle = False
    if not agree(idle, tp_group):
        _UNSAFE_TO_FREE.append(ce)
    return None, why or "probe failed on a peer"


PUSH_ORDER = "rotated_own_local"


def peer_order(rank: int, w: int) -> List[int]:
    """Peers after this rank first, itself last: at each step every rank pushes to a different peer (no incast)."""
    return [(rank + k) % w for k in range(1, w + 1)]


class GatheredRows(msgspec.Struct):
    full: torch.Tensor
    parts: List[Pending]


class OverlapSplits(msgspec.Struct, frozen=True):
    qkv: bool


class OverlapPlan:
    def __init__(
        self,
        num_tokens: int,
        tp_group: GroupCoordinator,
        comm_stream: torch.cuda.Stream,
        ce: Optional[CopyEngine] = None,
    ):
        world = tp_group.world_size
        self.num_tokens = num_tokens
        self.tp_group = tp_group
        self.rank = tp_group.rank_in_group
        self.rows = ceil_div(num_tokens, NUM_MICRO_BATCHES * world)
        self.mb_tokens = self.rows * world
        self.padded_tokens = self.mb_tokens * NUM_MICRO_BATCHES
        self.main = torch.cuda.current_stream()
        self.comm = comm_stream
        self.ce = ce

    def begin(self) -> None:
        self.ce.begin()

    def start(self, j: int) -> int:
        return j * self.mb_tokens + self.rank * self.rows

    def mb_slice(self, j: int) -> slice:
        return slice(j * self.mb_tokens, (j + 1) * self.mb_tokens)

    def shard(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [_rows(x, self.start(j), self.rows) for j in range(NUM_MICRO_BATCHES)]
        )

    def pieces(self, local: torch.Tensor) -> List[torch.Tensor]:
        return list(local.split(self.rows))

    def mb_rows(self, x: torch.Tensor, j: int) -> torch.Tensor:
        return _rows(x, j * self.mb_tokens, self.mb_tokens)

    def gather_piece(
        self,
        gathers: Optional[List[GatheredRows]],
        pieces: Sequence[torch.Tensor],
        mb: int,
    ) -> List[GatheredRows]:
        if gathers is None:
            gathers = [GatheredRows(self._gather_buffer(p), []) for p in pieces]
        for gathered, piece in zip(gathers, pieces):
            out = gathered.full[self.mb_slice(mb)]
            key = ("ag", piece.shape[1], piece.dtype)
            gathered.parts.append(self._ce_gather(piece.contiguous(), out, mb, key))
        return gathers

    def _gather_buffer(self, piece: torch.Tensor) -> torch.Tensor:
        cols = piece.shape[1]
        buf = self.ce.bufs["ag", cols, piece.dtype][0]
        return buf[: self.padded_tokens * cols].view(self.padded_tokens, cols)

    def _ce_gather(self, piece, out, mb, key) -> Pending:
        nbytes = piece.numel() * piece.element_size()
        offset = self.start(mb) * piece.shape[1] * piece.element_size()
        ptrs = self.ce.bufs[key][1]

        def fn(stream):
            for p in peer_order(self.rank, self.tp_group.world_size)[:-1]:
                self.ce.copy(ptrs[p] + offset, piece.data_ptr(), nbytes, stream)

        pending = self._launch_ce(fn, out, (piece,))
        with torch.cuda.stream(self.main):
            out[self.rank * self.rows : (self.rank + 1) * self.rows].copy_(piece)
        return pending

    def _ce_reduce_scatter(self, x: torch.Tensor, mb: int, key) -> Pending:
        w, rows, cols = self.tp_group.world_size, self.rows, x.shape[1]
        block = rows * cols * x.element_size()
        buf, ptrs = self.ce.bufs[key]
        stage = buf[mb * w * rows * cols : (mb + 1) * w * rows * cols].view(
            w, rows, cols
        )
        own = x[self.rank * rows : (self.rank + 1) * rows]

        def fn(stream):
            for p in peer_order(self.rank, w)[:-1]:
                dst = ptrs[p] + mb * w * block + self.rank * block
                self.ce.copy(dst, x.data_ptr() + p * block, block, stream)

        return self._launch_ce(
            fn, stage, (x,), finish=lambda: rank_order_sum(stage, own, self.rank)
        )

    def _launch_ce(self, fn, out, keep, finish=None) -> Pending:
        self.comm.wait_stream(self.main)
        stream = self.ce.cuda.CUstream(self.comm.cuda_stream)
        with torch.cuda.stream(self.comm):
            fn(stream)
            slot = self.ce.signal(stream, self.rank, self.tp_group.world_size)
        event = torch.cuda.Event()
        event.record(self.comm)
        return Pending(out, event, keep + (out,), slot, finish)

    def reduce_scatter(self, x: torch.Tensor, mb: int) -> Pending:
        x = x.contiguous()
        key = ("rs", x.shape[1], x.dtype)
        return self._ce_reduce_scatter(x, mb, key)

    def all_to_all(self, x: torch.Tensor, mb: int, combine, g: int) -> Pending:
        """Copy engine: g row blocks of x to each rank of its class mod g; pends combine(slots [w / g, g * rows, cols])."""
        x = x.contiguous()
        w, rows, cols = self.tp_group.world_size, self.rows, x.shape[1]
        block = g * rows * cols * x.element_size()
        buf, ptrs = self.ce.bufs["rs", cols, x.dtype]
        slots = buf[mb * w * rows * cols : (mb + 1) * w * rows * cols].view(
            w // g, g * rows, cols
        )

        def fn(stream):
            for p in peer_order(self.rank, w)[g - 1 :: g][:-1]:
                dst = ptrs[p] + (mb * w + self.rank) // g * block
                self.ce.copy(dst, x.data_ptr() + p // g * block, block, stream)

        pending = self._launch_ce(fn, slots, (x,), finish=lambda: combine(slots))
        own = self.rank // g
        with torch.cuda.stream(self.main):
            slots[own].copy_(x[own * g * rows : (own + 1) * g * rows])
        return pending

    def swap(self, x: torch.Tensor, mb: int) -> Pending:
        """Copy engine: x ([rows, cols]) to the paired rank (rank ^ 1); pends the paired rank's x."""
        x = x.contiguous()
        buf, ptrs = self.ce.bufs["pair", x.shape[1], x.dtype]
        n = x.numel()
        size = n * x.element_size()
        dst = ptrs[self.rank ^ 1] + mb * size
        return self._launch_ce(
            lambda stream: self.ce.copy(dst, x.data_ptr(), size, stream),
            buf[mb * n : (mb + 1) * n].view_as(x),
            (x,),
        )

    def wait(self, pending: Pending) -> torch.Tensor:
        self.main.wait_event(pending.event)
        if pending.slot >= 0:
            stream = self.ce.cuda.CUstream(self.main.cuda_stream)
            self.ce.wait(stream, pending.slot, self.rank, self.tp_group.world_size)
        pending.keep = ()
        if pending.finish is not None:
            pending.tensor, pending.finish = pending.finish(), None
        return pending.tensor


def _rows(x: torch.Tensor, start: int, rows: int) -> torch.Tensor:
    start = min(start, x.shape[0])
    piece = x[start : start + rows]
    if piece.shape[0] < rows:
        piece = F.pad(piece, (0, 0, 0, rows - piece.shape[0]))
    return piece


def rows_match(
    fn: Callable[[torch.Tensor], torch.Tensor],
    probe: torch.Tensor,
    rows: int,
    starts: Sequence[int],
    ref_rows: Optional[int] = None,
) -> bool:
    """fn on rows-row blocks at starts equals fn on ref_rows-row blocks (default: all rows)."""
    ref_rows = ref_rows or probe.shape[0]
    ref = torch.cat(
        [fn(_rows(probe, s, ref_rows)) for s in range(0, probe.shape[0], ref_rows)]
    )
    for start in starts:
        real = min(rows, probe.shape[0] - start)
        if real > 0 and not torch.equal(
            fn(_rows(probe, start, rows))[:real], ref[start : start + real]
        ):
            return False
    return True


def seeded_probe(rows: int, cols: int, like: torch.Tensor) -> torch.Tensor:
    gen = torch.Generator(device=like.device).manual_seed(0)
    return torch.randn(
        (rows, cols), generator=gen, device=like.device, dtype=like.dtype
    )


def agree(ok: bool, tp_group: GroupCoordinator) -> bool:
    flag = torch.tensor([1 if ok else 0], dtype=torch.int32)
    torch.distributed.all_reduce(
        flag, op=torch.distributed.ReduceOp.MIN, group=tp_group.cpu_group
    )
    return bool(flag.item())


def gather_pieces(pieces: Sequence[torch.Tensor], plan: OverlapPlan) -> torch.Tensor:
    out = pieces[0].new_empty((plan.padded_tokens, *pieces[0].shape[1:]))
    for j, piece in enumerate(pieces):
        plan.tp_group.all_gather_into_tensor(out[plan.mb_slice(j)], piece.contiguous())
    return out[: plan.num_tokens]


def pack_routing(scores: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    return torch.cat([scores, ids.view(scores.dtype)], dim=1)


def unpack_routing(
    packed: torch.Tensor, top_k: int, ids_dtype: torch.dtype
) -> Tuple[torch.Tensor, torch.Tensor]:
    return packed[:, :top_k].contiguous(), packed[:, top_k:].contiguous().view(
        ids_dtype
    )


if triton is not None:

    @triton.jit
    def _rank_order_sum_kernel(
        src, own, out, n, RANK: tl.constexpr, W: tl.constexpr, BLOCK: tl.constexpr
    ):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        if RANK == 0:
            acc = tl.load(own + offs, mask=mask).to(tl.float32)
        else:
            acc = tl.load(src + offs, mask=mask).to(tl.float32)
        for r in tl.static_range(1, W):
            if r == RANK:
                acc += tl.load(own + offs, mask=mask).to(tl.float32)
            else:
                acc += tl.load(src + r * n + offs, mask=mask).to(tl.float32)
        tl.store(out + offs, acc.to(out.dtype.element_ty), mask=mask)


def rank_order_sum(stage: torch.Tensor, own: torch.Tensor, rank: int) -> torch.Tensor:
    """[world, rows, cols] -> [rows, cols]: FP32 sum in rank order 0..world-1, rounded once (custom AR v2's order).

    Slot `rank` is read from `own` ([rows, cols], contiguous), never from the stage.
    """
    w, rows, cols = stage.shape
    out = stage.new_empty((rows, cols))
    n = rows * cols
    _rank_order_sum_kernel[(triton.cdiv(n, 1024),)](
        stage, own, out, n, RANK=rank, W=w, BLOCK=1024
    )
    return out
