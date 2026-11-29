"""Two-batch overlap for a row-sharded prefill (``MuseSpark1xModel``).

Attention runs per micro-batch on the FlashAttention backend: the second half's
queries read the first half's keys, which its attention has already stored.
"""

from __future__ import annotations

import contextlib
import copy
import ctypes
import logging

import torch
import torch.nn.functional as F

from sglang.srt.layers.attention.graph_utils import allocate_attention_outputs
from sglang.srt.layers.cp.utils import is_cp_active
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
)
from sglang.srt.model_executor.runner_utils.forward_batch import get_forward_batch
from sglang.srt.model_executor.runner_utils.prefill_graph import (
    is_in_full_prefill_graph,
    is_in_prefill_graph_scope,
)

logger = logging.getLogger(__name__)


def attention_supported(forward_batch) -> bool:
    """Whether attention can run per micro-batch: FA3 over a paged KV cache,
    plain causal or sliding-window extend. Static per configuration."""
    from sglang.srt.layers.attention.flashattention_backend import (
        FlashAttentionBackend,
    )

    backend = get_attn_backend()
    return (
        isinstance(backend, FlashAttentionBackend)
        and backend.fa_impl_ver == 3
        and not backend.use_mla
        and not backend.fa_skip_kv_cache
        and backend.local_attn_builder is None
        and backend._kv_shard_pool is None
        and forward_batch.forward_mode == ForwardMode.EXTEND
        and forward_batch.encoder_lens is None
        and forward_batch.extend_seq_lens_cpu is not None
        and not is_cp_active(forward_batch)
        and not is_in_full_prefill_graph()
    )


def part_attention(layer, q, k, v, forward_batch, start: int) -> torch.Tensor:
    """Attention of the micro-batch whose queries are rows ``[start, start +
    len(q))`` of the batch; stores their keys and values first."""
    k = k.view(-1, layer.tp_k_head_num, layer.qk_head_dim)
    v = v.view(-1, layer.tp_v_head_num, layer.v_head_dim)
    output, _ = allocate_attention_outputs(layer, q, v, None)
    _part_attention(layer, q, k, v, output, forward_batch, start)
    return output


@eager_on_graph
def _part_attention(layer, q, k, v, output, forward_batch, start: int) -> None:
    if is_in_prefill_graph_scope():
        forward_batch = get_forward_batch()
    end = min(start + q.shape[0], sum(forward_batch.extend_seq_lens_cpu))
    rows = max(end - start, 0)
    output[rows:].zero_()
    if rows == 0:
        return
    backend = get_attn_backend()
    metadata, batch_size = _part_metadata(backend, forward_batch, start, end)
    fb = forward_batch
    saved = (backend.forward_metadata, fb.out_cache_loc, fb._attn_output, fb.batch_size)
    backend.forward_metadata = metadata
    fb.out_cache_loc = saved[1][start:end]
    fb._attn_output = output[:rows]
    fb.batch_size = batch_size
    try:
        result = backend.forward(q[:rows], k[:rows], v[:rows], layer, fb, True)
    finally:
        backend.forward_metadata, fb.out_cache_loc, fb._attn_output, fb.batch_size = saved
    if result.data_ptr() != output.data_ptr():
        output[:rows].view(result.shape).copy_(result)


def _part_metadata(backend, forward_batch, start: int, end: int):
    """The batch's FA3 metadata narrowed to the queries of tokens ``[start,
    end)``: their requests' rows, a request cut at ``end`` reading only its
    keys up to there. Built once per forward, without host syncs."""
    metadata = backend.forward_metadata
    cache = getattr(backend, "_muse_spark_parts", None)
    if cache is None or cache[0] is not metadata or cache[1] is not forward_batch:
        cache = backend._muse_spark_parts = (metadata, forward_batch, {})
    if (start, end) not in cache[2]:
        first = last = None
        base = max_q = cut = 0
        for i, n in enumerate(forward_batch.extend_seq_lens_cpu):
            lo, hi = max(base, start), min(base + n, end)
            if lo < hi:
                first = i if first is None else first
                last, max_q, cut = i, max(max_q, hi - lo), base + n - hi
            base += n
        part = copy.copy(metadata)
        part.cu_seqlens_q = (metadata.cu_seqlens_q[first : last + 2] - start).clamp_(
            0, end - start
        )
        seq_lens = metadata.cache_seqlens_int32[first : last + 1].clone()
        if cut:
            seq_lens[-1:] -= cut
        part.cache_seqlens_int32 = seq_lens
        part.cu_seqlens_k = F.pad(torch.cumsum(seq_lens, 0, dtype=torch.int32), (1, 0))
        part.max_seq_len_q = max_q
        part.page_table = metadata.page_table[first : last + 1]
        if metadata.swa_page_table is not None:
            part.swa_page_table = metadata.swa_page_table[first : last + 1]
        if metadata.swa_out_cache_loc is not None:
            part.swa_out_cache_loc = metadata.swa_out_cache_loc[start:end]
        cache[2][(start, end)] = (part, last + 1 - first)
    return cache[2][(start, end)]


class _CopyEngine:
    """The lane's collectives as copies between GPUs (copy engines over
    NVLink), which unlike NCCL's kernels need no SM, so they run beside the
    other micro-batch's GEMMs instead of waiting for them. Gather rows are
    staged in symmetric memory for the peers to read; reduce-scatter row
    blocks go to their owner's receive buffer, summed there in FP32 and
    rounded once (a ring rounds at every hop). Ranks meet at barriers of
    stream memory operations. The local copies (which run as kernels) are
    made on the forward stream once the previous lane has finished, i.e. once
    the peers have read a staging slot (of two) or receive buffer again."""

    def __init__(self, group, stage: int, recv: int):
        from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
            _allocate_symmetric_memory,
        )

        self.world, self.rank = group.world_size, group.rank_in_group
        self.slot_size, self.recv, self.epoch, self.slot, self.last = stage, recv, 0, 0, None
        self.buf, symm = _allocate_symmetric_memory(
            4096 + 2 * stage + recv, group.device, group.cpu_group
        )
        self.bufs = [symm.get_buffer(r, [self.buf.numel()], torch.uint8) for r in range(self.world)]
        self.buf.zero_()
        lib = ctypes.CDLL("libcuda.so.1")
        self.memops = lib.cuStreamWriteValue32_v2, lib.cuStreamWaitValue32_v2
        for f in self.memops:
            f.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint]

    def _at(self, rank: int, offset: int, like: torch.Tensor) -> torch.Tensor:
        n = like.numel() * like.element_size()
        return self.bufs[rank][offset : offset + n].view(like.dtype).view(like.shape)

    def _barrier(self, stream) -> None:
        """Write the epoch into this rank's flag in every peer, then wait for
        every peer's flag here to reach it."""
        self.epoch = (self.epoch + 1) & 0xFFFFFFFF
        peers = [r for r in range(self.world) if r != self.rank]
        for op, ptr in [(0, self.bufs[r].data_ptr() + 4 * self.rank) for r in peers] + [
            (1, self.buf.data_ptr() + 4 * r) for r in peers
        ]:
            if self.memops[op](stream.cuda_stream, ptr, self.epoch, 0):
                raise RuntimeError("stream memory operation failed")

    def _split(self, issue):
        """Gathers, reduce-scatters and staging offsets of a lane, or None if it
        does not fit. Depends only on the shapes."""
        gathers = [op[1:] for op in issue if op[0]]
        reduces = [op[1:] for op in issue if not op[0]]
        sizes = [-(-x.numel() * x.element_size() // 256) * 256 for _, x in gathers]
        if (
            sum(sizes) > self.slot_size
            or len(reduces) > 1
            or not all(t.is_contiguous() for op in issue for t in op[1:])
            or any(o.shape != (self.world * x.shape[0], *x.shape[1:]) or o.dtype != x.dtype for o, x in gathers)
            or any(
                o.shape[0] * self.world != x.shape[0] or x.dtype != torch.bfloat16 or x.numel() * 2 > self.recv
                for o, x in reduces
            )
        ):
            return None
        base = 4096 + (self.slot ^ 1) * self.slot_size
        return gathers, reduces, [base + sum(sizes[:i]) for i in range(len(sizes))]

    def stage(self, issue) -> bool:
        """On the forward stream, before the lane: this rank's own rows, into
        the staging slot and the outputs; False (nothing done) if the lane
        does not fit."""
        split = self._split(issue)
        if split is None:
            return False
        if self.last is not None:
            torch.cuda.current_stream().wait_event(self.last)
        self.slot ^= 1
        me, recv = self.rank, 4096 + 2 * self.slot_size
        for (o, x), off in zip(split[0], split[2]):
            n = x.shape[0]
            self._at(me, off, x).copy_(x)
            o[me * n : (me + 1) * n].copy_(x)
        for o, x in split[1]:
            n = o.shape[0]
            self._at(me, recv + me * o.numel() * 2, o).copy_(x[me * n : (me + 1) * n])
        self.split = split
        return True

    def run(self, stream) -> None:
        """The staged lane's copies between GPUs on ``stream``."""
        (gathers, reduces, offs), world, me = self.split, self.world, self.rank
        recv = 4096 + 2 * self.slot_size
        self._barrier(stream)
        for k in range(1, world):
            r = (me + k) % world
            for (o, x), off in zip(gathers, offs):
                n = x.shape[0]
                o[r * n : (r + 1) * n].copy_(self._at(r, off, x))
            for o, x in reduces:
                n = o.shape[0]
                self._at(r, recv + me * o.numel() * 2, o).copy_(x[r * n : (r + 1) * n])
        for o, x in reduces:
            self._barrier(stream)
            torch.sum(self._at(me, recv, x).view(world, *o.shape), 0, out=o)
        self.last = torch.cuda.Event()
        self.last.record(stream)


_COPY_ENGINES = {}


def setup_copy_engine(group, rows: int, width: int) -> None:
    """Collective, before graph capture: a ``_CopyEngine`` for blocks of up to
    ``rows`` x ``width`` if on every rank its gathers return every rank's rows
    bit for bit and its reduce-scatters are exactly rounded (sums of BF16
    integers); else NCCL. The expected rows are generated locally, so the
    check opens no NCCL communicator before the KV pool is sized."""
    from sglang.srt.layers.communication.muse_spark_gemm_ag import _probe_values as values

    world, me, dev, n, ok = group.world_size, group.rank_in_group, group.device, 256, 0
    try:
        engine = _CopyEngine(group, 4 * rows * width, 2 * world * rows * width)
        torch.cuda.synchronize()
        torch.distributed.barrier(group=group.cpu_group)
        x = values(me, world * n, width, me * n, (me + 1) * n, dev)
        part = values(me, world * n, width, 0, world * n, dev).bfloat16()
        ops = [(True, x.new_empty(world * n, width, dtype=t), x.to(t)) for t in (torch.bfloat16, torch.float32)]
        ops.append((False, part[:n].clone(), part))
        stream = torch.cuda.current_stream()
        for lane in (ops[:2], ops[2:]) * 3:  # both staging slots
            assert engine.stage(lane)
            engine.run(stream)
        rows_all = torch.cat([values(r, world * n, width, r * n, (r + 1) * n, dev) for r in range(world)])
        want = sum(values(r, world * n, width, me * n, (me + 1) * n, dev) for r in range(world))
        ok = all(torch.equal(o, rows_all.to(o.dtype)) for _, o, _ in ops[:2])
        ok = ok and torch.equal(ops[2][1], want.float().bfloat16())
    except Exception as e:  # noqa: BLE001 -- any failure keeps NCCL
        logger.warning("Copy-engine collectives unavailable: %s", e)
    agreed = torch.tensor([int(ok)])
    torch.distributed.all_reduce(agreed, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group)
    if agreed.item():
        _COPY_ENGINES[group.unique_name] = engine
    torch.cuda.empty_cache()
    if me == 0:
        logger.info("Two-batch prefill collectives on %s", "copy engines" if agreed.item() else "NCCL")


@eager_on_graph
def _lane(group, stream, issue, done, wait) -> None:
    """Issue the collectives ``issue`` (``(gather, out, inp)``) on ``stream``
    after the work queued so far and record ``done``; then make the current
    stream wait for ``wait``."""
    main = torch.cuda.current_stream()
    if issue:
        engine = _COPY_ENGINES.get(group.unique_name)
        engine = engine if engine and engine.stage(issue) else None
        stream.wait_stream(main)
        nccl = group.pynccl_comm
        with torch.cuda.stream(stream), (
            nccl.change_state(enable=True) if nccl else contextlib.nullcontext()
        ):
            if engine:
                engine.run(stream)
            for gather, out, inp in () if engine else issue:
                if gather:
                    group.all_gather_into_tensor(out, inp)
                elif out.shape[0] != inp.shape[0]:
                    # A row block (muse_spark_gemm_ag.rows_reduce_buffer).
                    group.reduce_scatter_tensor(out, inp)
                else:
                    # All-reduce (as the replicated path does) into ``out``.
                    reduced = group.all_reduce(inp)
                    if reduced is not out:
                        out.copy_(reduced)
        done.record(stream)
    if wait is not None:
        main.wait_event(wait)


def run_two_batches(group, stream, programs) -> list:
    """Run ``n`` micro-batch generators in turns, each ``n - 1 / n`` steps behind
    the one before it (two: the first leads by two steps, then they alternate).
    A step runs a generator to its next yield: a tuple of collectives, issued
    before the next step of another generator and joined before this one's.
    Returns the generators' return values."""
    n = len(programs)
    results = [None] * n
    pending = [None] * n
    # Next turn of each running generator, in units of 1 / n step.
    turn = {i: i * (n * n - 1) for i in range(n)}
    issue = None
    while turn:
        i = min(turn, key=turn.get)
        turn[i] += n
        wait = pending[i][0] if pending[i] else None
        if issue or wait is not None:
            _lane(group, stream, issue[1] if issue else (), issue and issue[0], wait)
        issue = pending[i] = None
        try:
            ops = programs[i].send(None)
        except StopIteration as stop:
            results[i] = stop.value
            del turn[i]
            continue
        if ops:
            issue = pending[i] = (torch.cuda.Event(), ops)
    return results
