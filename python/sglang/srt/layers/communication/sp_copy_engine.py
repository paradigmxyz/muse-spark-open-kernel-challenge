"""Copy-engine collectives for the sequence-parallel prefill linears, overlapped with their GEMMs.

Under ``--enable-layernorm-sp`` without the fused collective GEMMs (Hopper), a participant linear runs NCCL around
one full-size GEMM: qkv / gate_up all-gather the ``[M / tp, K]`` sequence shards and then multiply ``[M, K]``;
o / down multiply ``[M, K]`` and then reduce-scatter the ``[M, N]`` partial sums. NCCL's kernels run on SMs, so
putting a collective on a side stream next to a full-GPU GEMM gives no overlap: the two share the SMs.

Here the bytes move over NVLink by the copy engines (``cudaMemcpyAsync`` between torch symmetric-memory buffers),
which use no SMs, and the GEMM is cut by source or destination rank so that it runs while the copies move the
other blocks:

``all_gather_matmul``
    Each rank copies its shard into its symmetric staging buffer, a barrier publishes it, and the copy streams
    pull every peer's shard (peers ``rank + 1, rank + 2, ...``). The GEMM of the local shard starts at once; the
    GEMM of each peer's shard waits only for that shard's copy.
``matmul_reduce_scatter``
    The GEMM runs on the rows owned by ``rank + 1, rank + 2, ...`` in turn; each finished block is pushed into
    its owner's receive slot ``[this rank]`` while the next block is computed, and the own block is written
    straight into its own slot. After a barrier each rank sums its ``tp`` slots in rank order ``0 .. tp - 1`` in
    FP32 and rounds once.

Every output row is the same GEMM as before, on fewer rows at a time (cuBLAS may pick another kernel for the
smaller M). The reduction is deterministic and does not depend on timing or on how the GEMM was cut. It is not
NCCL's ring order: NCCL rounds to BF16 at every hop, this rounds once, so results differ at BF16 rounding.

Streams: a fork (``copy.wait_stream(main)``), events between, and a join (``main.wait_stream(copy)``) before each
call returns, so the calls capture into CUDA graphs, including the breakable prefill graph, which tracks
``wait_stream`` forks and joins. Symmetric buffers cannot be allocated while capturing: a call that would need a
larger buffer during capture returns ``None`` and the caller keeps NCCL. Every rank sees the same shapes and so
makes the same choice. Buffers grow eagerly (prefill graph warmup runs every bucket before capture).

``all_gather_rowwise_reduce_scatter``
    The MoE stage without an A2A dispatcher: all-gather the expert input and its routing, run the local experts on
    every token, reduce-scatter the partial sums. The experts are a row-wise function, so they run per arrival
    group of source ranks: first the own rows (no wait), then a group of peers' rows that landed meanwhile, then
    the rest. Each group's output rows go back to their owners' receive slots while the next group computes, and
    the sum is the same rank-order FP32 sum as above. Few large groups, not one per rank: each extra MoE call
    costs the grouped kernel a fixed ~0.1-0.16 ms (w4moe: ~574 us at 4K routes vs ~1983 us at 16K, H200), more
    than one rank's copy takes.

Memory: an all-gather staging buffer of ``M / tp * K`` and reduce-scatter receive slots of ``M * N`` elements per
GPU (BF16 at M 16384, K = N = 8192: 32 MiB + 256 MiB), allocated on first use outside the KV pool budget. The MoE
stage reuses both buffers (its ``M / tp * 4096`` input plus routing and ``M * 4096`` slots fit inside them).

Changes: added ``all_gather_rowwise_reduce_scatter`` and ``sp_moe_peer_groups`` for the SP MoE stage's expert-input
all-gather and partial-sum reduce-scatter; buffer allocation is agreed over the TP group, so a symmetric-memory
failure on one rank disables the copy-engine path on every rank instead of leaving peers spinning in a barrier.
Barriers take a timeout (``SGLANG_SP_COPY_ENGINE_BARRIER_TIMEOUT_MS``), so a fault on one rank traps its peers
instead of hanging them.
"""

from __future__ import annotations

import contextlib
import logging
from typing import Callable, Dict, List, Optional, Sequence

import importlib

import torch

logger = logging.getLogger(__name__)

# out_block = x_block @ W.T, written into the given output block.
GemmInto = Callable[[torch.Tensor, torch.Tensor], None]

_ALIGN_BYTES = 32 << 20
_barrier_takes_timeout = True
# Set from SGLANG_SP_COPY_ENGINE_BARRIER_TIMEOUT_MS when the group is built; 0 = no limit.
barrier_timeout_ms = 120000


class SymmetricBuffer:
    """One torch symmetric-memory byte buffer per rank of ``group``, mapped on every rank."""

    def __init__(self, nbytes: int, group, device: torch.device, rendezvous: bool = True):
        import torch.distributed._symmetric_memory as symm_mem

        self.nbytes = nbytes
        self.group = group
        self.storage = symm_mem.empty(nbytes, dtype=torch.uint8, device=device)
        self.handle = None
        if rendezvous:
            self.rendezvous()

    def rendezvous(self) -> None:
        """Map every rank's buffer (collective over ``group``)."""
        import torch.distributed._symmetric_memory as symm_mem

        self.handle = symm_mem.rendezvous(self.storage, self.group)

    def view(self, rank: int, shape: Sequence[int], dtype: torch.dtype, offset: int = 0) -> torch.Tensor:
        """``rank``'s buffer as a ``shape`` tensor of ``dtype``, starting ``offset`` elements in."""
        return self.handle.get_buffer(rank, tuple(shape), dtype, offset)

    def barrier(self) -> None:
        """Device-side barrier of the group on the current stream (one small kernel).

        With ``barrier_timeout_ms`` set (``SGLANG_SP_COPY_ENGINE_BARRIER_TIMEOUT_MS``), a rank
        whose peers never arrive traps after that long instead of spinning forever. Builds of
        torch whose barrier takes no timeout keep the unbounded barrier (same on every rank)."""
        global _barrier_takes_timeout
        if barrier_timeout_ms > 0 and _barrier_takes_timeout:
            try:
                self.handle.barrier(channel=0, timeout_ms=barrier_timeout_ms)
                return
            except TypeError:
                _barrier_takes_timeout = False
        self.handle.barrier(channel=0)


def _on(stream):
    return torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext()


def _record(stream) -> Optional[torch.cuda.Event]:
    if stream is None:
        return None
    event = torch.cuda.Event()
    event.record(stream)
    return event


def _wait(stream, event) -> None:
    if stream is not None and event is not None:
        stream.wait_event(event)


def _wait_stream(stream, other) -> None:
    if stream is not None and other is not None:
        stream.wait_stream(other)


def _capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


_sum_kernel = None


def _get_sum_kernel():
    global _sum_kernel
    if _sum_kernel is None:
        import triton
        import triton.language as tl

        @triton.jit
        def _sum_ranks_kernel(src, dst, numel, WORLD: tl.constexpr, BLOCK: tl.constexpr):
            offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
            mask = offs < numel
            acc = tl.load(src + offs, mask=mask, other=0.0).to(tl.float32)
            for s in tl.static_range(1, WORLD):
                acc += tl.load(src + s * numel + offs, mask=mask, other=0.0).to(tl.float32)
            tl.store(dst + offs, acc.to(dst.dtype.element_ty), mask=mask)

        _sum_kernel = (_sum_ranks_kernel, triton.cdiv)
    return _sum_kernel


def sum_ranks(slots: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """``out = slots[0] + slots[1] + ... + slots[-1]``, added in that order in FP32 and rounded once to
    ``out.dtype``. The Triton kernel and the torch fallback give the same bits."""
    world = slots.shape[0]
    if slots.is_cuda and slots.is_contiguous() and out.is_contiguous():
        try:
            kernel, cdiv = _get_sum_kernel()
        except ImportError:
            kernel = None
        if kernel is not None:
            numel = out.numel()
            block = 2048
            kernel[(cdiv(numel, block),)](slots, out, numel, WORLD=world, BLOCK=block, num_warps=8)
            return out
    acc = slots[0].float()
    for s in range(1, world):
        acc += slots[s].float()
    out.copy_(acc)
    return out


class CopyEngineGroup:
    """Copy-engine all-gather + GEMM and GEMM + reduce-scatter over one TP group.

    ``num_copy_streams`` streams carry the peer copies (peer ``i`` on stream ``i % num_copy_streams``); the first
    one also runs the barriers. On CPU (tests) streams are absent and everything runs in program order.
    """

    def __init__(
        self,
        group,
        rank: int,
        world_size: int,
        device: torch.device,
        num_copy_streams: int = 2,
        buffer_cls=SymmetricBuffer,
    ):
        self.group = group
        self.rank = rank
        self.world_size = world_size
        self.device = device
        self.disabled = False
        self._buffer_cls = buffer_cls
        self._buffers: Dict[str, object] = {}
        self._retired: List[object] = []  # peers may still map a replaced buffer; keep it
        if device.type == "cuda":
            self.copy_streams = [torch.cuda.Stream(device=device) for _ in range(max(1, num_copy_streams))]
        else:
            self.copy_streams = [None]

    def _buffer(self, kind: str, nbytes: int):
        """The ``kind`` buffer with at least ``nbytes``, grown eagerly; None while capturing a graph that would
        need it to grow, or if symmetric memory failed."""
        buf = self._buffers.get(kind)
        if buf is not None and buf.nbytes >= nbytes:
            return buf
        if self.disabled or _capturing():
            return None
        if buf is not None:
            # Every rank reaches this point together (same shapes); fence peers' last use of the old buffer.
            buf.barrier()
            if self.device.type == "cuda":
                torch.cuda.current_stream().synchronize()
            self._retired.append(buf)
        size = -(-nbytes // _ALIGN_BYTES) * _ALIGN_BYTES
        # The allocation can fail on one rank only (e.g. out of memory). Every rank must then fall back together: a
        # rank left on the copy-engine path would spin forever in a barrier no peer reaches, or block in the
        # rendezvous. So allocate locally, agree over the group, and rendezvous only if every rank has memory.
        two_phase = isinstance(self._buffer_cls, type) and issubclass(self._buffer_cls, SymmetricBuffer)
        try:
            buf = self._buffer_cls(size, self.group, self.device, **({"rendezvous": False} if two_phase else {}))
            ok = True
        except Exception as e:  # noqa: BLE001
            logger.warning("SP copy-engine collectives disabled: symmetric memory failed on this rank (%r)", e)
            buf, ok = None, False
        if not self._all_ranks_agree(ok):
            if ok:
                logger.warning("SP copy-engine collectives disabled: symmetric memory failed on a peer rank")
            self.disabled = True
            return None
        if two_phase:
            try:
                buf.rendezvous()
            except Exception as e:  # noqa: BLE001
                # Not recoverable rank-locally (peers may have finished the rendezvous): fail loudly, never hang.
                raise RuntimeError(f"SP copy-engine symmetric-memory rendezvous failed: {e!r}") from e
        self._buffers[kind] = buf
        return buf

    def _all_ranks_agree(self, ok: bool) -> bool:
        """True iff ``ok`` holds on every rank of the group: a MIN all-reduce of one int over the device group
        (the scheduler may use the CPU group from another thread). Only reached outside graph capture, where every
        rank arrives together. Without a process group (tests) it is just ``ok``."""
        if self.world_size == 1 or self.device.type != "cuda" or isinstance(self.group, int):
            return ok
        import torch.distributed as dist

        flag = torch.full((1,), 1 if ok else 0, dtype=torch.int32, device=self.device)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=self.group)
        return bool(flag.item())

    def _used_streams(self) -> list:
        """The copy streams one call uses: no more than there are peers, so every stream joined was forked."""
        return self.copy_streams[: max(1, min(len(self.copy_streams), self.world_size - 1))]

    def _stream_for(self, i: int):
        used = self._used_streams()
        return used[i % len(used)]

    def _peers(self) -> List[int]:
        return [(self.rank + step) % self.world_size for step in range(1, self.world_size)]

    def all_gather_matmul(self, local: torch.Tensor, gemm_into: GemmInto, n: int) -> Optional[torch.Tensor]:
        """``all_gather(local, dim=0) @ W.T`` as ``[world * R, n]`` (rank-major rows), or None to fall back."""
        world, rank = self.world_size, self.rank
        rows, k = local.shape
        buf = self._buffer("ag", rows * k * local.element_size())
        if buf is None:
            return None
        local = local.contiguous()
        out = local.new_empty(world * rows, n)
        gathered = local.new_empty(world * rows, k)  # peer shards at their row offsets; the own block stays unused
        main = torch.cuda.current_stream() if local.is_cuda else None
        lead = self.copy_streams[0]
        _wait_stream(lead, main)
        with _on(lead):
            buf.view(rank, (rows, k), local.dtype).copy_(local)
            buf.barrier()  # every rank's shard is published (and each rank's previous pulls ended, see below)
        published = _record(lead)
        landed = {}
        for i, peer in enumerate(self._peers()):
            stream = self._stream_for(i)
            if stream is not lead and i < len(self._used_streams()):
                _wait(stream, published)
            with _on(stream):
                gathered[peer * rows : (peer + 1) * rows].copy_(buf.view(peer, (rows, k), local.dtype))
            landed[peer] = _record(stream)
        for stream in self._used_streams()[1:]:
            _wait_stream(lead, stream)
        with _on(lead):
            buf.barrier()  # every peer has read this rank's staging buffer: the next call may overwrite it
        gemm_into(local, out[rank * rows : (rank + 1) * rows])
        for peer in self._peers():
            _wait(main, landed[peer])
            gemm_into(gathered[peer * rows : (peer + 1) * rows], out[peer * rows : (peer + 1) * rows])
        _wait_stream(main, lead)
        return out

    def matmul_reduce_scatter(self, x: torch.Tensor, gemm_into: GemmInto, n: int) -> Optional[torch.Tensor]:
        """``reduce_scatter(x @ W.T, sum, dim=0)``: this rank's ``[M / world, n]`` rows, or None to fall back.
        ``x`` is ``[M, K]`` with M a multiple of the world size."""
        world, rank = self.world_size, self.rank
        m = x.shape[0]
        rows = m // world
        dtype = x.dtype
        buf = self._buffer("rs", world * rows * n * x.element_size())
        if buf is None:
            return None

        def slot(owner: int, src: int) -> torch.Tensor:
            return buf.view(owner, (rows, n), dtype, src * rows * n)

        partial = x.new_empty(m, n)  # blocks for the peers; the own block goes straight into its slot
        main = torch.cuda.current_stream() if x.is_cuda else None
        lead = self.copy_streams[0]
        _wait_stream(lead, main)
        with _on(lead):
            buf.barrier()  # every owner has summed its slots of the previous call
        free = _record(lead)
        for i, owner in enumerate(self._peers()):
            block = slice(owner * rows, (owner + 1) * rows)
            gemm_into(x[block], partial[block])
            done = _record(main)
            stream = self._stream_for(i)
            if stream is not lead and i < len(self._used_streams()):
                _wait(stream, free)
            _wait(stream, done)
            with _on(stream):
                slot(owner, rank).copy_(partial[block])
        gemm_into(x[rank * rows : (rank + 1) * rows], slot(rank, rank))
        for stream in self._used_streams()[1:]:
            _wait_stream(lead, stream)
        with _on(lead):
            buf.barrier()  # every peer's push into this rank's slots has landed
        _wait_stream(main, lead)
        return sum_ranks(buf.view(rank, (world, rows, n), dtype), x.new_empty(rows, n))


    def all_gather_rowwise_reduce_scatter(
        self,
        local: torch.Tensor,
        side: Optional[torch.Tensor],
        fn: Callable[[torch.Tensor, Optional[torch.Tensor]], torch.Tensor],
        n: int,
        peer_groups: Sequence[int],
    ) -> Optional[torch.Tensor]:
        """``reduce_scatter(fn(all_gather(local), all_gather(side)), sum, dim=0)``: this rank's ``[R, n]`` rows, or
        None to fall back. ``fn`` must be row-wise (output row i depends only on input rows i), return
        ``[rows, n]`` in ``local.dtype``, and run on the current stream. ``side`` (``[R, s]``, 4-byte elements) rides
        along with ``local``. ``fn`` runs once on the own rows, then once per entry of ``peer_groups``: the number
        of consecutive peers (``rank + 1, rank + 2, ...``) in each call; the entries sum to ``world - 1``."""
        world, rank = self.world_size, self.rank
        rows, k = local.shape
        dtype = local.dtype
        peers = self._peers()
        if sum(peer_groups) != len(peers) or min(peer_groups, default=1) < 1:
            raise ValueError(f"peer_groups {list(peer_groups)} must split {len(peers)} peers")
        s = 0 if side is None else side.shape[1]
        if side is not None and (side.shape[0] != rows or side.element_size() != 4):
            raise ValueError("side must be [R, s] with 4-byte elements")
        x_bytes = rows * k * local.element_size()
        ag = self._buffer("ag", x_bytes + rows * s * 4)
        rs = self._buffer("rs", world * rows * n * local.element_size())
        if ag is None or rs is None:
            return None
        local = local.contiguous()
        side32 = None if side is None else side.contiguous().view(torch.int32)

        def staged_x(r: int) -> torch.Tensor:
            return ag.view(r, (rows, k), dtype)

        def staged_side(r: int) -> torch.Tensor:
            return ag.view(r, (rows, s), torch.int32, x_bytes // 4)

        def slot(owner: int, src: int) -> torch.Tensor:
            return rs.view(owner, (rows, n), dtype, src * rows * n)

        # Peer i's rows at gx[i] (peer order, so one group is one contiguous slice).
        gx = local.new_empty(len(peers), rows, k)
        gside = local.new_empty(len(peers), rows, s, dtype=torch.int32) if s else None
        main = torch.cuda.current_stream() if local.is_cuda else None
        lead = self.copy_streams[0]
        used = self._used_streams()
        _wait_stream(lead, main)
        with _on(lead):
            staged_x(rank).copy_(local)
            if s:
                staged_side(rank).copy_(side32)
            # Every rank's input is published, and every rank has summed its slots of its previous call (its
            # sum ran on main before this call forked), so the slots are free for the pushes below.
            ag.barrier()
        published = _record(lead)
        landed = []
        for i, peer in enumerate(peers):
            stream = self._stream_for(i)
            if stream is not lead and i < len(used):
                _wait(stream, published)
            with _on(stream):
                gx[i].copy_(staged_x(peer))
                if s:
                    gside[i].copy_(staged_side(peer))
            landed.append(_record(stream))

        own = fn(local, side)
        if own.shape != (rows, n) or own.dtype != dtype:
            raise ValueError(f"fn returned {tuple(own.shape)} {own.dtype}, expected {(rows, n)} {dtype}")
        own_done = _record(main)
        _wait(lead, own_done)
        with _on(lead):
            slot(rank, rank).copy_(own)
        start = 0
        outs = []  # each group's output stays referenced until the join: the copy streams still read it
        for count in peer_groups:
            group = range(start, start + count)
            for i in group:
                _wait(main, landed[i])
            out = fn(
                gx[start : start + count].view(count * rows, k),
                None if not s else gside[start : start + count].view(count * rows, s).view(side.dtype),
            )
            outs.append(out)
            done = _record(main)
            for j, i in enumerate(group):
                stream = self._stream_for(i)  # after this peer's pull on the same stream
                _wait(stream, done)
                with _on(stream):
                    slot(peers[i], rank).copy_(out[j * rows : (j + 1) * rows])
            start += count
        for stream in used[1:]:
            _wait_stream(lead, stream)
        with _on(lead):
            # Every peer has pulled this rank's input and pushed its rows into this rank's slots.
            ag.barrier()
        _wait_stream(main, lead)
        return sum_ranks(rs.view(rank, (world, rows, n), dtype), local.new_empty(rows, n))


def sp_moe_peer_groups(world_size: int) -> List[int]:
    """Peers per MoE call after the own rows: ``SGLANG_SP_COPY_ENGINE_MOE_GROUPS`` (e.g. ``"5,2"``) if set and
    valid, else all but one peer, then the last one. The first group's copies land while the own rows compute; the
    last group's pushes are the only exposed copies. Ranks may differ here without changing results."""
    from sglang.srt.environ import envs

    peers = world_size - 1
    spec = envs.SGLANG_SP_COPY_ENGINE_MOE_GROUPS.get()
    if spec:
        try:
            groups = [int(v) for v in spec.split(",") if v.strip()]
        except ValueError:
            groups = []
        if groups and min(groups) >= 1 and sum(groups) == peers:
            return groups
        logger.warning("Ignoring SGLANG_SP_COPY_ENGINE_MOE_GROUPS=%r: must split %d peers", spec, peers)
    return [peers - 1, 1] if peers > 2 else [1] * peers


# ---- SGLang wiring ------------------------------------------------------------------------------------------------

_groups: Dict[int, object] = {}


def sp_copy_engine_group(x: torch.Tensor, rows_per_rank: int) -> Optional[CopyEngineGroup]:
    """The TP group's copy-engine collectives for an SP prefill linear with ``rows_per_rank`` rows per rank, or
    None for NCCL. On by default for Hopper (SM90) CUDA BF16/FP16 at TP 2, 4 or 8 with at least
    ``SGLANG_SP_COPY_ENGINE_MIN_ROWS`` rows per rank; the inputs of the decision are identical on every rank."""
    from sglang.srt.environ import envs

    global barrier_timeout_ms
    barrier_timeout_ms = envs.SGLANG_SP_COPY_ENGINE_BARRIER_TIMEOUT_MS.get()

    if (
        not envs.SGLANG_SP_COPY_ENGINE.get()
        or not x.is_cuda
        or x.dtype not in (torch.bfloat16, torch.float16)
        or rows_per_rank < envs.SGLANG_SP_COPY_ENGINE_MIN_ROWS.get()
        or torch.compiler.is_compiling()
        or torch.cuda.get_device_capability(x.device)[0] != 9
    ):
        return None
    from sglang.srt.runtime_context import get_parallel

    tp = get_parallel().tp_group
    if tp.world_size not in (2, 4, 8):
        return None
    group = _groups.get(id(tp))
    if group is None:
        try:
            importlib.import_module("torch.distributed._symmetric_memory")  # not `import torch.x`: that would make torch local here
        except ImportError:
            _groups[id(tp)] = False
            return None
        group = CopyEngineGroup(
            tp.device_group,
            tp.rank_in_group,
            tp.world_size,
            x.device,
            num_copy_streams=envs.SGLANG_SP_COPY_ENGINE_STREAMS.get(),
        )
        _groups[id(tp)] = group
    if not group or group.disabled:
        return None
    return group


__all__ = ["CopyEngineGroup", "SymmetricBuffer", "sp_copy_engine_group", "sp_moe_peer_groups", "sum_ranks"]
