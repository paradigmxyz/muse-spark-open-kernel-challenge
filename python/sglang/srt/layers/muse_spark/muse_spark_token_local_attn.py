"""Muse Spark SP prefill: a sliding layer attends its rank's rows with all heads, on
weights pushed after every rank's last read, ordered by the SP MoE's main-stream
all-gathers: no async or one-sided routing all-gather, no two-batch overlap."""

from __future__ import annotations

import contextlib
import logging
import math
import weakref
from typing import Optional, Sequence

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from sglang.kernels.ops.attention.muse_spark_qk_norm_rope_store import FusedQKNorm
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
    get_req_to_token_pool,
    get_token_to_kv_pool,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.cuda_utils import (
    checkCudaErrors,
    rt,
)
from sglang.srt.model_executor.runner_utils.forward_batch import get_forward_batch
from sglang.srt.runtime_context import get_flags, get_forward, get_parallel
from sglang.srt.utils import (
    log_kernel_choice,
    multimem_all_gather,
    nvlink_peer_access,
    symmetric_buffer,
)

logger = logging.getLogger(__name__)

FEATURE = "Token-local sliding-window attention"


# K/V slots: [0] zero, [1, 1 + window) previous rank's halo, block rows, cached keys.
ZERO_SLOT = 0
# FA3's sm90 query tile at head dim 64 and 8 q heads per KV head. A row's output
# depends on its tile start, so the first segment starts on this grid (FA3 test).
Q_GRID = 24
# The o push (8 x 16 MiB, ~0.6 ms) hides under SP experts from ~2.6K tokens (8xH200).
SLIDING_ROW_LOCAL_MIN_ROWS = 320


def _segments(rank: int, block: int, num_tokens: int, extend_lens: Sequence[int]):
    """(request, first row of the request, first local row, end local row)."""
    lo, hi = rank * block, min((rank + 1) * block, num_tokens)
    row = 0
    for i, length in enumerate(extend_lens):
        start, end = max(row, lo), min(row + length, hi)
        if start < end:
            yield i, row, start, end
        row += length


def _words(t: torch.Tensor) -> torch.Tensor:
    # Copied as int64, bit for bit: torch's strided copy moves one element per thread.
    return t.view(torch.int64)


@triton.jit(do_not_specialize=["rank"])
def _push_kv(
    ptrs, rank, block, window, plane,
    TP: tl.constexpr, ROW: tl.constexpr, BROW: tl.constexpr, BCH: tl.constexpr,
    BR: tl.constexpr,
):
    # Program (rows, K or V, destination p) of this rank's K/V slot rows, in int64 words.
    # p < TP: p's heads to p's landing [K/V, rank * block + row, ROW / TP];
    # p == TP: the last window rows to the next rank's halo slots [1, 1 + window).
    i = tl.program_id(0) * BR + tl.arange(0, BR)
    kv, p = tl.program_id(1), tl.program_id(2)
    own = tl.load(ptrs + 2 * rank).to(tl.pointer_type(tl.int64)) + kv * plane
    src = own + (1 + window + i)[:, None] * ROW
    if p < TP:
        c = tl.arange(0, BCH)[None, :]
        mask = (i < block)[:, None] & (c < ROW // TP)
        dst = tl.load(ptrs + 2 * p + 1).to(tl.pointer_type(tl.int64))
        dst += ((kv * TP + rank) * block + i)[:, None] * (ROW // TP)
        tl.store(dst + c, tl.load(src + p * (ROW // TP) + c, mask), mask)
    elif rank + 1 < TP:
        c = tl.arange(0, BROW)[None, :]
        halo = i - (block - window)
        mask = ((halo >= 0) & (i < block))[:, None] & (c < ROW)
        dst = tl.load(ptrs + 2 * rank + 2).to(tl.pointer_type(tl.int64)) + kv * plane
        tl.store(dst + (1 + halo)[:, None] * ROW + c, tl.load(src + c, mask), mask)


@triton.jit
def _push_row_blocks(
    src, ptrs, n, block, col, pitch, W: tl.constexpr, BW: tl.constexpr, BR: tl.constexpr
):
    # Program (rows, destination p), int64 words: src rows p * block + i, all W words,
    # to row i of p's landing at word col.
    i = tl.program_id(0) * BR + tl.arange(0, BR)
    p = tl.program_id(1)
    c = tl.arange(0, BW)[None, :]
    mask = ((i < block) & (p * block + i < n))[:, None] & (c < W)
    x = tl.load(src + (p * block + i)[:, None].to(tl.int64) * W + c, mask)
    dst = tl.load(ptrs + p).to(tl.pointer_type(tl.int64))
    tl.store(dst + i[:, None].to(tl.int64) * pitch + col + c, x, mask)


def _memcpy_2d(dst: int, dpitch: int, src: int, spitch: int, width: int, height: int):
    kind = rt.cudaMemcpyKind.cudaMemcpyDeviceToDevice
    stream = torch.cuda.current_stream().cuda_stream
    checkCudaErrors(
        rt.cudaMemcpy2DAsync(dst, dpitch, src, spitch, width, height, kind, stream)
    )


def _views(regions, shapes, *, dtype):
    return [r.view(dtype)[: math.prod(x)].view(x) for r, x in zip(regions, shapes)]


class _Shared:
    """Full qkv / o_proj; K/V slots [2, slot, kv * dim], landing [2, rows, kv, dim]."""

    def __init__(self, attn, max_block: int):
        self.group = group = get_parallel().tp_group
        self.rank, self.tp = group.rank_in_group, group.world_size
        self.max_block, self.window = max_block, attn.attn.sliding_window_size
        kv_row = attn.num_kv_heads * self.tp * attn.head_dim
        qkv, o = attn.qkv_proj.weight, attn.o_proj.weight
        hidden = qkv.shape[1]
        self._shapes = (
            (qkv.shape[0] * self.tp, hidden),
            (hidden, o.shape[1] * self.tp),
            # 1 + window + block static slots, then 8 windows of cached-prefix tails.
            (2, 1 + max_block + 9 * self.window, kv_row),
            (self.tp, 2 * max_block * kv_row // self.tp),
        )
        # Exchange regions fit a 2-byte cache dtype; FP8 uses their first half.
        itemsizes = (qkv.element_size(), qkv.element_size(), 2, 2)
        sizes = [math.prod(x) * n for x, n in zip(self._shapes, itemsizes)]
        buffer, self.handle, _ = symmetric_buffer((sum(sizes),), group, torch.uint8)
        buffer.zero_()  # zero slot, and rank 0's halo: nothing writes them
        self._regions = [
            self.handle.get_buffer(p, (sum(sizes),), torch.uint8).split(sizes)
            for p in range(self.tp)
        ]
        weights = self._shapes[:2]
        self.qkv, self.o = _views(buffer.split(sizes), weights, dtype=qkv.dtype)
        self.peer_qkv, self.peer_o = zip(
            *(_views(regions, weights, dtype=qkv.dtype) for regions in self._regions)
        )
        # Per rank: its K/V slots' and landing's addresses, for _push_kv.
        ptrs = [[r.data_ptr() for r in regions[2:]] for regions in self._regions]
        self.exchange_ptrs = torch.tensor(ptrs, device="cuda")
        own = 1 + self.window
        # Front rows, for the query grid, store to the zero slot.
        self.own_locs = F.pad(
            torch.arange(own, own + max_block, device="cuda"), (Q_GRID - 1, 0)
        )
        self.copy_stream = torch.cuda.Stream()
        self._exchange_views = {}
        self._plan_key = self._plan = self.first = self.pos = None
        # Every rank's K and V of a window of cached-prefix tails, in a 2-byte cache dtype.
        tails, handle, _ = symmetric_buffer(
            (4 * self.window * kv_row,), group, torch.uint8
        )
        self.tails = tails if handle.multicast_ptr else None
        self.handle.barrier(channel=0)  # peers write only after every rank zeroed
        torch.cuda.current_stream().synchronize()

    def exchange(self, dtype):
        if dtype not in self._exchange_views:
            own = self._regions[self.rank][2:]
            self._exchange_views[dtype] = _views(own, self._shapes[2:], dtype=dtype)
        return self._exchange_views[dtype]

    def plan(self, block: int, backend, forward_batch):
        key = self._plan_key
        if (
            key is None
            or key[0]() is not forward_batch
            or key[1]() is not backend.forward_metadata
            or key[2] != block
        ):
            self._plan = _DevicePlan(self, block, forward_batch)
            self._plan_key = (
                weakref.ref(forward_batch),
                weakref.ref(backend.forward_metadata),
                block,
            )
        return self._plan


class _DevicePlan:
    def __init__(self, s: _Shared, block: int, forward_batch):
        device = forward_batch.out_cache_loc.device
        extend_lens = forward_batch.extend_seq_lens_cpu
        prefix_lens = forward_batch.extend_prefix_lens_cpu
        self.num_tokens = num_tokens = sum(extend_lens)
        assert len(extend_lens) == len(prefix_lens) and num_tokens <= s.tp * block
        # Cached-prefix keys (batch index, start, end) every rank gathers, in slot order.
        tail_spans, segments = [], []
        halo_row0 = s.rank * block - s.window
        self.q_pad = 0  # dropped query rows putting the first segment on the Q_GRID
        for r in range(s.tp):
            for i, row0, start, end in _segments(r, block, num_tokens, extend_lens):
                prefix = prefix_lens[i]
                key_start = max(0, prefix + start - row0 - s.window)
                tail = 1 + s.window + block - key_start
                if key_start < prefix:
                    tail += sum(e - b for _, b, e in tail_spans)
                    tail_spans.append((i, key_start, prefix))
                if r != s.rank:
                    continue
                if not segments:
                    self.q_pad = (start - row0) % Q_GRID
                chunk, seq_end = 1 + row0 - prefix - halo_row0, prefix + end - row0
                segments.append((end - start, prefix, tail, chunk, key_start, seq_end))
        # Per request with rows in this block, in row order: its rows, its prefix, slot =
        # position + tail (key_start <= position < prefix) or + chunk (position >= prefix),
        # the first absolute key position it reads, the end of its keys (cache_seqlens).
        self.q_lens, *host = tuple(zip(*segments)) or ((),) * 6
        # [segments, columns] int32: the slot of each absolute key position.
        # FA3 runs a window spanning the whole table as a different (causal) kernel.
        width = max(max(host[-1], default=0), s.window + 2)
        columns = torch.tensor(host, dtype=torch.int64).to(device, non_blocking=True)
        prefix, tail, chunk, key_start, seq_end = columns[..., None]  # [segments, 1]
        pos = torch.arange(width, device=device)
        slots = torch.where(pos < prefix, pos + tail, pos + chunk)
        unused = (pos < key_start) | (pos >= seq_end)
        self.page_table = slots.masked_fill_(unused, ZERO_SLOT).to(torch.int32)
        q_lens = [n + (self.q_pad if i == 0 else 0) for i, n in enumerate(self.q_lens)]
        self.max_seqlen_q = max(q_lens, default=0)
        lens = torch.tensor([0, *q_lens], dtype=torch.int32)
        lens = lens.cumsum(0, dtype=torch.int32)
        self.cu_seqlens_q = lens.to(device, non_blocking=True)
        lens = torch.tensor(host[-1], dtype=torch.int32)
        self.cache_seqlens = lens.to(device, non_blocking=True)
        req_to_token = get_req_to_token_pool().req_to_token
        rows = forward_batch.req_pool_indices
        tails = [
            req_to_token[rows[i : i + 1], start:end].view(-1)
            for i, start, end in tail_spans
        ]
        self.tail_locs = torch.cat(tails).long() if tails else None
        self.swa_tail_locs = None  # translated once per forward: the mapping is fixed by then


class WeightPush:
    """``pushes``: (gate, copies) pairs; a forward sends the first matching gate's."""

    def __init__(self, shared: _Shared, pushes):
        self.shared, self.pushes = shared, pushes
        self.event = torch.cuda.Event()

    @staticmethod
    def copies(s: _Shared, attn, o_only: bool = False):
        r, tp = s.rank, s.tp
        qkv, o = attn.qkv_proj.weight, attn.o_proj.weight
        row_bytes, width = qkv[0].nbytes, o[0].nbytes
        copies = []
        # Rotated: each slot has one writer at a time.
        for p in [(r + i) % tp for i in range(tp)]:
            dst_qkv, dst_o = s.peer_qkv[p], s.peer_o[p]
            row = 0
            # Parts [q | k | v | gate] each hold every rank's rows, in rank order.
            for rows in () if o_only else (attn.q_size, attn.kv_size, attn.kv_size, attn.q_size):
                dst, size = dst_qkv[tp * row + r * rows].data_ptr(), row_bytes * rows
                copies.append((dst, size, qkv[row].data_ptr(), size, size, 1))
                row += rows
            dst = dst_o[:, r * o.shape[1]].data_ptr()
            pitch = dst_o.stride(0) * o.element_size()
            copies.append((dst, pitch, o.data_ptr(), width, width, o.shape[0]))
        return copies

    @contextlib.contextmanager
    def during(self, rows: int):
        """Push to peers while the experts run; the next collective waits for it."""
        copies = next((c for gate, c in self.pushes if gate.applies(rows)), None)
        if copies is None:
            yield
            return
        main = torch.cuda.current_stream()
        self.event.record(main)
        yield
        stream = self.shared.copy_stream
        stream.wait_event(self.event)
        with torch.cuda.stream(stream):
            for copy in copies:
                _memcpy_2d(*copy)
        main.wait_stream(stream)


class _EverySPForward:
    """Runs every SP forward that fits on full weights: the slot's or ``weights``."""

    def __init__(self, attn, shared: _Shared, weights=None):
        self.attn, self.shared = attn, shared
        self.qkv, self.o = weights or (shared.qkv, shared.o)

    def applies(self, rows: int) -> bool:
        return get_forward().sp_active and rows <= self.shared.max_block


class TokenLocalAttention(_EverySPForward):
    def __init__(self, attn, shared: _Shared, weights=None):
        super().__init__(attn, shared, weights)
        tp = shared.tp
        self.head_dim = attn.head_dim
        self.num_heads = attn.num_heads * tp
        self.num_kv_heads = attn.num_kv_heads * tp
        self.qk_norm = FusedQKNorm(
            head_dim=self.head_dim,
            num_q_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            eps=attn.norm_eps,
        )

    def applies(self, rows: int) -> bool:
        # Token-local reproduces FA3's paged reads and writes of an unscaled cache.
        from sglang.srt.layers.attention.flashattention_backend import (
            FlashAttentionBackend,
        )

        return (
            super().applies(rows)
            and self.shared.window <= rows
            and isinstance(backend := get_attn_backend(), FlashAttentionBackend)
            and backend.fa_impl_ver == 3
            and backend.page_size == 1
            and not backend.fa_skip_kv_cache
            and not backend.kv_cache_is_mxfp8
            and backend.local_attn_builder is None
            and get_token_to_kv_pool().dtype in (torch.bfloat16, torch.float8_e4m3fn)
            and self.attn.attn.k_scale is None
            and self.attn.attn.v_scale is None
        )

    def forward(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        attn, s, block = self.attn, self.shared, hidden_states.shape[0]
        kv, _ = s.exchange(get_token_to_kv_pool().dtype)
        # Zero front rows: the attention call may start its queries there.
        front = Q_GRID - 1
        qkv = hidden_states.new_empty(front + block, self.qkv.shape[0])
        qkv[:front].zero_()
        torch.mm(hidden_states, self.qkv.t(), out=qkv[front:])
        # K and V land in this rank's slots in the cache dtype (q too, for FP8).
        store = (kv[0], kv[1], s.own_locs[: front + block])
        if self is s.first:  # once per forward, for every token-local layer
            pos = positions[s.rank * block :][:block]
            s.pos = F.pad(pos, (front, block - pos.shape[0]))
        if attn.rotary_emb is not None:
            pos = s.pos
            q, _ = self.qk_norm(qkv, pos, attn.rotary_emb.cos_sin_cache, kv_store=store)
        else:
            q, _ = self.qk_norm(qkv, kv_store=store)
        per_word = 8 // kv.dtype.itemsize
        row = kv.shape[2] // per_word
        _push_kv[(triton.cdiv(block, 32), 2, s.tp + 1)](
            s.exchange_ptrs, s.rank, block, s.window, kv.stride(0) // per_word,
            TP=s.tp, ROW=row,
            BROW=triton.next_power_of_2(row), BCH=triton.next_power_of_2(row // s.tp),
            BR=32,
        )
        s.handle.barrier(channel=0)
        output = hidden_states.new_empty(front + block, self.num_heads * self.head_dim)
        self._attend(q, output)
        gate = qkv[front:, -self.num_heads * self.head_dim :]
        return F.linear(attn._fused_o_norm_gate(output[front:], gate), self.o)

    @eager_on_graph
    def _attend(self, q, output) -> None:
        # Reads request state at run time: tensors are the graph's static buffers.
        from sglang.kernels.ops.attention.flash_attention import flash_attn_with_kvcache

        forward_batch, backend = get_forward_batch(), get_attn_backend()
        layer, pool, s = self.attn.attn, get_token_to_kv_pool(), self.shared
        front = Q_GRID - 1
        block = q.shape[0] - front
        plan = s.plan(block, backend, forward_batch)
        n = plan.num_tokens
        kv, landing = s.exchange(pool.dtype)
        # K/V [2, every rank's block rows, this rank's kv heads, dim], in token order.
        landed = (2, s.tp * block, self.num_kv_heads // s.tp, self.head_dim)
        new = landing.flatten()[: math.prod(landed)].view(landed)[:, :n]
        loc = KVWriteLoc.for_layer(
            forward_batch, layer, swa_loc=backend.forward_metadata.swa_out_cache_loc
        )
        swa = loc.swa_loc[:n] if loc.swa_loc is not None else None
        loc = KVWriteLoc(loc.loc[:n], swa, physical=loc.physical)
        pool.set_kv_buffer(layer, loc, new[0], new[1], None, None)
        page = (self.num_kv_heads, self.head_dim)
        slots = kv[:, : 1 + s.window + block].unflatten(2, page)
        if plan.tail_locs is not None:  # every rank joins the gather
            slots = self._with_tails(plan, pool, kv.unflatten(2, page), len(slots[0]))
        rows = sum(plan.q_lens)
        # Padding rows: the rest of the layer still reads them.
        output[front + rows :].zero_()
        if rows == 0:
            return
        start = front - plan.q_pad
        shape = (front + rows - start, self.num_heads, self.head_dim)
        q, *_ = backend.prepare_paged_mha_query(
            q[start : front + rows].view(shape),
            None,
            None,
            layer,
            logical_batch_size=len(plan.q_lens),
            kv_head_num=self.num_kv_heads,
            is_prefill=True,
        )
        flash_attn_with_kvcache(
            q=q,
            k_cache=slots[0].unsqueeze(1),
            v_cache=slots[1].unsqueeze(1),
            page_table=plan.page_table,
            cache_seqlens=plan.cache_seqlens,
            cu_seqlens_q=plan.cu_seqlens_q,
            max_seqlen_q=plan.max_seqlen_q,
            softmax_scale=layer.scaling,
            causal=True,
            window_size=(s.window, 0),
            softcap=layer.logit_cap,
            num_splits=backend.num_splits,
            out=output[start : front + rows].view(shape),
            ver=backend.fa_impl_ver,
        )

    def _with_tails(self, plan, pool, kv, base: int):
        # Cached-prefix keys: each rank reads its heads, an all-gather assembles them.
        from sglang.srt.layers.attention.flashattention_backend import _gather_kv_rows

        layer_id = self.attn.attn.layer_id
        locs = plan.tail_locs
        if isinstance(pool, SWAKVPool):
            if plan.swa_tail_locs is None:
                plan.swa_tail_locs = pool.translate_loc_from_full_to_swa(locs)
            locs = plan.swa_tail_locs
        k, v = (b.flatten(1).view(torch.uint8) for b in pool.get_kv_buffer(layer_id))
        own = k.new_empty(2, len(locs), k.shape[1])
        # torch.stack((k[locs], v[locs])) in one launch; a row (kv heads / tp x 64) is 2^k B
        _gather_kv_rows[(triton.cdiv(own[0].numel(), 8192),)](
            k, v, locs, own[0], own[1], len(locs), k.stride(0), v.stride(0), k.shape[1]
        )
        s = self.shared
        gathered = multimem_all_gather(own.view(-1), s.tails, s.group)
        # [rank, K/V, tokens, heads / tp, dim] -> the slots' int64 words [K/V, tokens, rank, words]
        tails = _words(gathered.view(s.tp, *own.shape[:2], -1)).movedim(0, -2)
        end = base + tails.shape[1]
        if end > kv.shape[1]:  # past the room behind the static slots [:, :base]: copy them
            kv = torch.cat((kv[:, :base], kv.new_empty((2, end - base) + kv.shape[2:])), 1)
        _words(kv[:, base:end].flatten(2)).view(tails.shape).copy_(tails)
        return kv[:, :end]


class RowLocalOProj(_EverySPForward):
    """o_proj on own rows: owners get all ranks' head columns, then one FP32 GEMM."""

    def __init__(self, attn, shared: _Shared, landing, min_rows=0, weights=None):
        super().__init__(attn, shared, weights)
        # [max_block, heads * head dim] per rank, shared by all layers; all ranks' ptrs.
        self.landing, _, self.landing_ptrs = landing
        self.min_rows = min_rows

    def applies(self, rows: int) -> bool:
        return super().applies(rows) and rows >= self.min_rows

    def forward(self, output: torch.Tensor, block: int) -> torch.Tensor:
        """``output``: [tokens, this rank's heads * head dim]; returns [block, hidden]."""
        s, n = self.shared, output.shape[0]
        words = _words(output.contiguous())
        width, pitch = words.shape[1], _words(self.landing).shape[1]
        _push_row_blocks[(triton.cdiv(block, 16), s.tp)](
            words, self.landing_ptrs, n, block, s.rank * width, pitch,
            W=width, BW=triton.next_power_of_2(width), BR=16,
        )
        own = max(0, min(block, n - s.rank * block))
        if own < block:  # padding rows, as the zero-padded reduce-scatter leaves them
            self.landing[own:block].zero_()
        s.handle.barrier(channel=0)
        return F.linear(self.landing[:block], self.o)


def _unavailable_reason(sliding, max_block: int) -> Optional[str]:
    if not sliding:
        return "no sliding-window layer follows an MoE layer"
    if max_block < sliding[0].attn.sliding_window_size:
        return "prefill chunks too short for a rank's rows to cover the window"
    if get_flags().sp.auto_min_tokens <= 0:
        return "needs SP prefill with experts that run every token on each rank"
    if any(a.qkv_proj.num_kv_head_replicas != 1 for a in sliding):
        return "needs the KV heads split across TP ranks"
    if any(a.head_dim != 64 or a.num_heads != 8 * a.num_kv_heads for a in sliding):
        return "needs head dim 64 and 8 q heads per KV head (Q_GRID)"
    return None


def setup_token_local_attention(layers, max_block: int) -> None:
    """TP collective: every rank, after weight processing, before KV cache sizing."""
    # Q_GRID is sm90 only, as on every rank of the node: stay stock, no collective.
    if torch.cuda.get_device_capability() != (9, 0):
        return
    after_moe = [
        (prev.mlp, layer.self_attn)
        for prev, layer in zip(layers, layers[1:])
        if prev.is_moe_layer
    ]
    swa = [a for _, a in after_moe if a.attn.sliding_window_size > 0]
    group = get_parallel().tp_group
    reason = _unavailable_reason(swa, max_block)
    if not nvlink_peer_access(group, FEATURE):
        reason = reason or "no NVLink peer access"
    log_kernel_choice(logger, FEATURE, reason)
    if reason is not None:
        return
    shared = _Shared(swa[0], max_block)
    landing = symmetric_buffer((max_block, shared.o.shape[1]), group, shared.o.dtype)
    for moe, attn in after_moe:
        sliding = attn.attn.sliding_window_size > 0
        min_rows = SLIDING_ROW_LOCAL_MIN_ROWS if sliding else 0
        attn.row_local_o_proj = RowLocalOProj(attn, shared, landing, min_rows)
        pushes = [(attn.row_local_o_proj, WeightPush.copies(shared, attn, True))]
        if sliding:
            attn.token_local = TokenLocalAttention(attn, shared)
            pushes.insert(0, (attn.token_local, WeightPush.copies(shared, attn)))
        moe.next_attn_push = WeightPush(shared, pushes)
    first = layers[0].self_attn
    if first.attn.sliding_window_size > 0:
        for copy in WeightPush.copies(shared, first):
            _memcpy_2d(*copy)
        torch.cuda.current_stream().synchronize()
        shared.handle.barrier(channel=0)  # every rank's copies landed
        # Layer 0 keeps its own copy: no MoE layer pushes it.
        weights = shared.qkv.clone(), shared.o.clone()
        # Every rank copied before a push writes the slot.
        shared.handle.barrier(channel=0)
        torch.cuda.current_stream().synchronize()
        first.token_local = TokenLocalAttention(first, shared, weights)
        first.row_local_o_proj = RowLocalOProj(first, shared, landing, 0, weights)
    # A forward runs the token-local layers in order: the first pads the positions.
    shared.first = next(filter(None, (x.self_attn.token_local for x in layers)))
