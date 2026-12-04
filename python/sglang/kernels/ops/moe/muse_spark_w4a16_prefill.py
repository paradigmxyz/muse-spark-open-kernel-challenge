# SPDX-License-Identifier: Apache-2.0
"""Persistent SM90 prefill experts reading the resident WGS weight allocation."""

import logging
import os
from functools import cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.base_dsl.ast_helpers import const_expr
from cutlass.cute.nvgpu import warpgroup
from cutlass.cutlass_dsl import T, dsl_user_op

from sglang.kernels.ops.moe import muse_spark_w4a16_cutedsl as a
from sglang.kernels.ops.moe import muse_spark_w4a16_layout as layout
from sglang.kernels.ops.moe.muse_spark_w4a16_ptx import _ptx_asm, _ptx_ex, _ptx_struct

logger = logging.getLogger(__name__)

# A pass holds at most this many compact rows (mid and y) per token of capacity.
_PASS_ROWS = 2
_RANGE_THREADS = 1024
# A slot holds 128 rows. A tile of 129..256 rows is wide: two adjacent slots, read as K blocks
# of 128.
_TILE = 128
_WIDE = 2 * _TILE
_CONSUMERS = 256
_THREADS = 384
_WBYTES = 2 * layout._lay_WGS_PIECE
_XBYTES = _TILE * 256 * 2
# Barriers and job descriptor, then the per-pass tables.
_TABLES = 128
# B4_QUEUE: barriers 0..13 (8 bytes each), entries of 32 bytes at _ENTRY, then the tables.
_TABLES_Q = 256
_ENTRY = 128
_GATHER_THREADS = 512
# Combine: a block of 16 warps covers the 4,096 columns, 8 per thread.
_COMBINE_THREADS = 512
_WARPS = _COMBINE_THREADS // 32
_WORKSPACES = {}
_STATES = {}


def _ring_store(slot, warp, stride):
    """Byte of the combine ring where `warp` stores its partial of `slot` (`stride` words per slot)."""
    return (slot * stride + warp) * 4


def _wide_bytes(count):
    """Bytes of an X slot (K block of 128, 256 bytes per row) a wide tile of `count` > 128 rows reads: rows to the next 32."""
    return (count + 31) // 32 * 32 * 256


# B4_GATHER: one work item is a tile and `_GATHER_STAGES` of its K steps of 256.
_GATHER_STAGES = 2
# B4_PLAN: iterations of `ranges` / `plan` whose ids are loaded together.
_PLAN_AHEAD = 4


def _gather_lane(q, w):
    """Operand lane (of 32) that holds word `w` of 16-byte chunk `q` (+ 8 c) of a row: gk = 4 q + w of x_block."""
    return (w & 1) + 2 * (q >> 1 & 1) + 4 * (q >> 2) + 8 * (w >> 1) + 16 * (q & 1)


def _xt_offset(row, lane, strides):
    """Byte of the 16-byte vector of `lane` for `row` (of 128) inside the K block of x_block; strides = (s_hi, s_lo, s_batch)."""
    return ((lane & 15) * 8 + (row & 7)) * 16 + (row >> 4) * strides[2] + (row >> 3 & 1) * strides[0] + (lane >> 4) * strides[1]


def _ring_slot(slot, stride):
    """Byte of the combine ring where `slot` starts; `ld.shared.v4` of 4 warp partials adds 16 per chunk."""
    return slot * (stride * 4)


def _header(experts, tab=_TABLES):
    # Per expert: tiles, tile prefix, row prefix, first slot (the prefixes hold one more word).
    return (tab + 4 * (4 * experts + 2) + 127) // 128 * 128


def _smem(experts, tab=_TABLES):
    return _header(experts, tab) + 2 * _WBYTES + 2 * _XBYTES


def _passes(topk):
    # A pass covers at least two slots whenever its row budget is at least 2 * tokens.
    return (topk + 1) // 2


def _one_pass(topk, tokens, budget):
    """Whether `ranges` puts every slot in the first pass, leaving the later passes empty.

    A slot holds at most one route per token, so the rows of all slots are at most topk * tokens.
    """
    return topk * tokens <= budget


def _meta_words(experts, capacity, topk):
    """Counts, the job counter, one W13 counter per tile a pass can hold, slot bounds."""
    tiles = experts + (_PASS_ROWS * capacity + _TILE - 1) // _TILE
    return experts + 1 + tiles + _passes(topk) + 1


def _tile_rows(experts, capacity):
    """Rows of the tile-padded X and mid blocks: every tile a pass can hold."""
    return ((_PASS_ROWS * capacity + _TILE - 1) // _TILE + experts) * _TILE


def reservation(geometry, capacity, a_bytes=None):
    """Bound combined A/C scratch, including A's shared output, before allocating."""
    per_token = (
        (4 * _PASS_ROWS + 4) * geometry.hidden
        + 2 * _PASS_ROWS * geometry.intermediate
        + 4 * (geometry.local_experts + geometry.topk)
    )
    if a_bytes is None:
        a_bytes = layout.workspace_bytes(capacity, geometry.hidden)
    available = 1_500_000_000 - a_bytes
    # Padding tiles of xt and mid, and the metadata, do not scale with capacity.
    fixed = (
        _TILE * geometry.local_experts * 2 * (geometry.hidden + geometry.intermediate)
    )
    fixed += 4 * _meta_words(geometry.local_experts, capacity, geometry.topk)
    limit = max(0, (available - fixed) // per_token)
    return min(capacity, limit) // _TILE * _TILE


class PrefillWgs(a.MainWgs):
    # Job order within an expert: all units of a tile together, else all tiles of a unit.
    _TILE_MAJOR = True

    def __init__(self, hidden, intermediate, experts, topk, eps, use_pdl, capacity, combine_wave=0, passes=None, b4=0):
        super().__init__(hidden, intermediate, experts, eps, use_pdl)
        # Feature bits (see `_b4`): each one a separate switch, 0 is the unchanged kernel.
        self.b4 = b4
        assert not b4 & (B4_WIDTHS | B4_QUEUE) or hidden == intermediate  # one main loop for W13 and W2
        # Floats between two slots of the combine ring: +4 spreads the 8 slots of a `ld.shared.v4` over distinct banks.
        self.ring_stride = _WARPS + 4 if b4 & B4_COMBINE else _WARPS
        # 0: one combine block per token; n > 0: n blocks per SM loop over the tokens (an empty pass then
        # launches n * SMs blocks instead of `tokens`). Same per-token arithmetic, same output bytes.
        self.combine_wave = combine_wave
        # Passes launched: all of them, or 1 for calls where `_one_pass` holds (the others would be empty).
        # The slot bounds and the meta layout keep every pass, so both variants share the workspace.
        self.launched = _passes(topk) if passes is None else passes
        assert 1 <= self.launched <= _passes(topk)
        # Combine: one lane per expert in a warp, eight columns per thread.
        assert experts <= 32 and hidden == 8 * _COMBINE_THREADS
        self.capacity = capacity
        self.topk = topk
        # B4_QUEUE: 6 more barriers and the two entries of the job queue before the tables.
        self.tab = _TABLES_Q if b4 & B4_QUEUE else _TABLES
        self.header = _header(experts, self.tab)
        # Meta words: per-expert counts, the job counter, W13 tile counters, slot bounds.
        self.done13 = experts + 1
        self.bounds = _meta_words(experts, capacity, topk) - _passes(topk) - 1
        self.tile_bound = self.bounds - self.done13

    @cute.jit
    def __call__(
        self,
        wa: cute.Tensor,
        wb: cute.Tensor,
        ga: cute.Tensor,
        gb: cute.Tensor,
        norm: cute.Tensor,
        x: cute.Tensor,
        ids: cute.Tensor,
        weights: cute.Tensor,
        out: cute.Tensor,
        mid: cute.Tensor,
        y: cute.Tensor,
        meta: cute.Tensor,
        routes: cute.Tensor,
        pos: cute.Tensor,
        accum: cute.Tensor,
        xt: cute.Tensor,
        tokens: cutlass.Int32,
        local_start: cutlass.Int32,
        grid: cutlass.Int32,
        gain: cutlass.Float32,
        add_gain: cutlass.Int32,
        budget: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        smem_bytes = self.header + 2 * _WBYTES + 2 * _XBYTES

        @cute.struct
        class Storage:
            data: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint8, smem_bytes], 128
            ]

        self.storage = Storage
        ptrs = tuple(
            t.iterator.toint()
            for t in (
                wa,
                wb,
                ga,
                gb,
                norm,
                x,
                ids,
                weights,
                out,
                y,
                mid,
                meta,
                routes,
                pos,
                accum,
                xt,
            )
        )
        self.ranges(ptrs, tokens, local_start, budget).launch(
            grid=[1, 1, 1],
            block=[_RANGE_THREADS, 1, 1],
            stream=stream,
            use_pdl=self.use_pdl,
        )
        # Passes follow slot order, preserving FP32 addition across passes.
        for route_pass in cutlass.range(self.launched, unroll=1):
            self.plan(ptrs, tokens, local_start, route_pass).launch(
                grid=[self.local_experts, 1, 1],
                block=[256, 1, 1],
                stream=stream,
                use_pdl=self.use_pdl,
            )
            # X of every tile, once, in the operand layout copied by the experts kernel.
            self.gather(ptrs, route_pass).launch(
                grid=[grid, 1, 1],
                block=[_GATHER_THREADS, 1, 1],
                stream=stream,
                use_pdl=self.use_pdl,
            )
            # One persistent launch runs every W13 job, then every W2 job, of the pass.
            self.experts(ptrs, route_pass).launch(
                grid=[grid, 1, 1],
                block=[_THREADS, 1, 1],
                stream=stream,
                use_pdl=self.use_pdl,
            )
            # One block per token: many tokens in flight on each SM.
            self.combine(ptrs, tokens, local_start, gain, add_gain, route_pass).launch(
                grid=[tokens if const_expr(self.combine_wave == 0) else grid * self.combine_wave, 1, 1],
                block=[_COMBINE_THREADS, 1, 1],
                stream=stream,
                use_pdl=self.use_pdl,
            )

    @cute.jit
    def slot_bounds(self, ptrs, route_pass):
        """First and end slot of a pass; an empty pass starts at topk."""
        at = ptrs[11] + cutlass.Int64(self.bounds + route_pass) * 4
        return a._ptx_ldg_u32(at), a._ptx_ldg_u32(at + 4)

    @cute.kernel
    def ranges(
        self,
        ptrs: tuple,
        tokens: cutlass.Int32,
        lo: cutlass.Int32,
        budget: cutlass.Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        topk = self.topk
        smem = cutlass.utils.SmemAllocator()
        warps = _RANGE_THREADS // 32
        counts = smem.allocate_tensor(cutlass.Int32, cute.make_layout((warps * topk,)))
        totals = smem.allocate_tensor(cutlass.Int32, cute.make_layout((topk,)))
        lane = tid & 31
        warp = tid >> 5
        # Local routes per slot, duplicates included: an upper bound on compact rows.
        c = cute.make_rmem_tensor(cute.make_layout((topk,)), cutlass.Int32)
        eids = cute.make_rmem_tensor(cute.make_layout((topk,)), cutlass.Int32)
        for s in cutlass.range_constexpr(topk):
            c[s] = cutlass.Int32(0)
        if const_expr(self.b4 & B4_PLAN != 0):
            # Four iterations' ids in flight together: one load round trip per four iterations.
            batch = cute.make_rmem_tensor(cute.make_layout((_PLAN_AHEAD * topk,)), cutlass.Int32)
            for start in cutlass.range(0, tokens, _PLAN_AHEAD * _RANGE_THREADS, unroll=1):
                for j in cutlass.range_constexpr(_PLAN_AHEAD):
                    token = start + j * _RANGE_THREADS + tid
                    for s in cutlass.range_constexpr(topk):
                        batch[j * topk + s] = cutlass.Int32(-1)
                    if token < tokens:
                        row = ptrs[6] + cutlass.Int64(token * topk) * 4
                        for s in cutlass.range_constexpr(topk):
                            batch[j * topk + s] = a._ptx_ldg_u32(row + s * 4) - lo
                for j in cutlass.range_constexpr(_PLAN_AHEAD):
                    for s in cutlass.range_constexpr(topk):
                        local = cutlass.Int32(0)
                        if batch[j * topk + s] >= 0 and batch[j * topk + s] < self.local_experts:
                            local = cutlass.Int32(1)
                        c[s] = c[s] + a._ptx_popc(cute.arch.vote_ballot_sync(local != 0))
        else:
            for start in cutlass.range(0, tokens, _RANGE_THREADS, unroll=1):
                token = start + tid
                for s in cutlass.range_constexpr(topk):
                    eids[s] = cutlass.Int32(-1)
                if token < tokens:
                    row = ptrs[6] + cutlass.Int64(token * topk) * 4
                    for s in cutlass.range_constexpr(topk):
                        eids[s] = a._ptx_ldg_u32(row + s * 4) - lo
                for s in cutlass.range_constexpr(topk):
                    local = cutlass.Int32(0)
                    if eids[s] >= 0 and eids[s] < self.local_experts:
                        local = cutlass.Int32(1)
                    c[s] = c[s] + a._ptx_popc(cute.arch.vote_ballot_sync(local != 0))
        if lane == 0:
            for s in cutlass.range_constexpr(topk):
                counts[warp * topk + s] = c[s]
        cute.arch.sync_threads()
        if tid < topk:
            total = cutlass.Int32(0)
            for w in cutlass.range(warps, unroll=1):
                total = total + counts[w * topk + tid]
            totals[tid] = total
        cute.arch.sync_threads()
        if tid == 0:
            # Greedy: each pass takes the longest slot run whose rows fit the budget.
            at = ptrs[11] + cutlass.Int64(self.bounds) * 4
            end = cutlass.Int32(0)
            a._ptx_stg_b32(at, end)
            for p in cutlass.range(_passes(topk), unroll=1):
                rows = cutlass.Int32(0)
                for s in cutlass.range(topk, unroll=1):
                    if s == end:
                        if rows + totals[s] <= budget:
                            rows = rows + totals[s]
                            end = s + 1
                a._ptx_stg_b32(at + (p + 1) * 4, end)

    @cute.kernel
    def plan(
        self,
        ptrs: tuple,
        tokens: cutlass.Int32,
        lo: cutlass.Int32,
        route_pass: cutlass.Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        expert, _, _ = cute.arch.block_idx()
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        topk = self.topk
        smem = cutlass.utils.SmemAllocator()
        counts = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout(((8 * _PLAN_AHEAD if self.b4 & B4_PLAN else 8),))
        )
        first, end = self.slot_bounds(ptrs, route_pass)
        # An empty pass (first == topk) leaves every buffer untouched.
        if first < topk:
            if expert == 0:
                # The job counter and every W13 tile counter restart with each pass.
                for i in cutlass.range(tid, self.tile_bound + 1, 256, unroll=1):
                    a._ptx_stg_b32(ptrs[11] + (self.local_experts + i) * 4, 0)
            lane = tid & 31
            warp = tid >> 5
            carry = cutlass.Int32(0)
            # Stable per-expert token order, without atomic insertion or a host readback.
            # Duplicate IDs in a pass share one compact row; each slot records its rank.
            if const_expr(self.b4 & B4_PLAN != 0):
                # Four blocks of 256 tokens per round: their ids are loaded together, one barrier publishes the
                # four warp-count rows, one more protects them. Same ranks, same stores, in token order.
                ids = cute.make_rmem_tensor(cute.make_layout((_PLAN_AHEAD * topk,)), cutlass.Int32)
                found = cute.make_rmem_tensor(cute.make_layout((_PLAN_AHEAD,)), cutlass.Int32)
                masks = cute.make_rmem_tensor(cute.make_layout((_PLAN_AHEAD,)), cutlass.Int32)
                for start in cutlass.range(0, tokens, _PLAN_AHEAD * 256, unroll=1):
                    for j in cutlass.range_constexpr(_PLAN_AHEAD):
                        token = start + j * 256 + tid
                        for slot in cutlass.range_constexpr(topk):
                            ids[j * topk + slot] = cutlass.Int32(-1)
                        if token < tokens:
                            row = ptrs[6] + cutlass.Int64(token * topk) * 4
                            for slot in cutlass.range_constexpr(topk):
                                if slot >= first and slot < end:
                                    ids[j * topk + slot] = a._ptx_ldg_u32(row + slot * 4)
                    for j in cutlass.range_constexpr(_PLAN_AHEAD):
                        hits = cutlass.Int32(0)
                        for slot in cutlass.range_constexpr(topk):
                            if ids[j * topk + slot] == lo + expert:
                                hits = hits | (1 << slot)
                        found[j] = hits
                        masks[j] = cute.arch.vote_ballot_sync(hits != 0)
                        if lane == 0:
                            counts[j * 8 + warp] = a._ptx_popc(masks[j])
                    cute.arch.sync_threads()
                    for j in cutlass.range_constexpr(_PLAN_AHEAD):
                        token = start + j * 256 + tid
                        hits = found[j]
                        rank = carry + a._ptx_popc(masks[j] & ((cutlass.Int32(1) << lane) - 1))
                        total = cutlass.Int32(0)
                        for w in cutlass.range_constexpr(8):
                            c = counts[j * 8 + w]
                            if warp > w:
                                rank = rank + c
                            total = total + c
                        if hits != 0:
                            a._ptx_stg_b32(
                                ptrs[12] + cutlass.Int64(expert * self.capacity + rank) * 4,
                                token,
                            )
                            ranks = ptrs[13] + cutlass.Int64(token * topk) * 4
                            while hits != 0:
                                a._ptx_stg_b32(ranks + a._ptx_ctz(hits) * 4, rank)
                                hits = hits & (hits - 1)
                        carry = carry + total
                    cute.arch.sync_threads()
            else:
                for start in cutlass.range(0, tokens, 256, unroll=1):
                    token = start + tid
                    hits = cutlass.Int32(0)
                    if token < tokens:
                        row = ptrs[6] + cutlass.Int64(token * topk) * 4
                        for slot in cutlass.range_constexpr(topk):
                            if slot >= first and slot < end:
                                if a._ptx_ldg_u32(row + slot * 4) == lo + expert:
                                    hits = hits | (1 << slot)
                    mask = cute.arch.vote_ballot_sync(hits != 0)
                    if lane == 0:
                        counts[warp] = a._ptx_popc(mask)
                    cute.arch.sync_threads()
                    rank = carry + a._ptx_popc(mask & ((cutlass.Int32(1) << lane) - 1))
                    total = cutlass.Int32(0)
                    for w in cutlass.range_constexpr(8):
                        c = counts[w]
                        if warp > w:
                            rank = rank + c
                        total = total + c
                    if hits != 0:
                        a._ptx_stg_b32(
                            ptrs[12] + cutlass.Int64(expert * self.capacity + rank) * 4,
                            token,
                        )
                        ranks = ptrs[13] + cutlass.Int64(token * topk) * 4
                        while hits != 0:
                            a._ptx_stg_b32(ranks + a._ptx_ctz(hits) * 4, rank)
                            hits = hits & (hits - 1)
                    carry = carry + total
                    cute.arch.sync_threads()
            if tid == 0:
                a._ptx_stg_b32(ptrs[11] + expert * 4, carry)

    @cute.kernel
    def gather(self, ptrs: tuple, route_pass: cutlass.Int32):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        grid, _, _ = cute.arch.grid_dim()
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        experts = self.local_experts
        smem = cutlass.utils.SmemAllocator()
        tables = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout((self.header // 4,))
        )
        base = tables.iterator.toint()
        first, _ = self.slot_bounds(ptrs, route_pass)
        if first < self.topk:
            if tid == 0:
                self.tables(base, ptrs)
            cute.arch.sync_threads()
            tp_at = base + self.tab + experts * 4
            rows_at = tp_at + (experts + 1) * 4
            slots_at = rows_at + (experts + 1) * 4
            t = tid & 127
            tokens = cute.make_rmem_tensor(
                cute.make_layout((_TILE // 8,)), cutlass.Int32
            )
            if const_expr(self.b4 & B4_GATHER != 0):
                self.gather_items(ptrs, base, bid, grid, tid)
            else:
                # Tiles are dealt statically; four thread groups share the K steps of a tile.
                for gtile in cutlass.range(bid, a._ptx_lds_s32(tp_at + experts * 4), grid):
                    expert = cutlass.Int32(0)
                    for e in cutlass.range_constexpr(1, experts):
                        if a._ptx_lds_s32(tp_at + e * 4) <= gtile:
                            expert = cutlass.Int32(e)
                    tile = gtile - a._ptx_lds_s32(tp_at + expert * 4)
                    row = tile * _WIDE
                    slot = a._ptx_lds_s32(slots_at + expert * 4) + 2 * tile
                    rowbase = a._ptx_lds_s32(rows_at + expert * 4)
                    count = a._ptx_imin(
                        _WIDE, a._ptx_lds_s32(rows_at + expert * 4 + 4) - rowbase - row
                    )
                    steps = self.hidden // 256
                    # A wide tile (more than 128 rows) is two halves of rows, each written as K
                    # blocks of 128: two blocks per K step of 256, 2048 bytes per 8 rows.
                    halves = cutlass.Int32(1)
                    per_step = cutlass.Int32(1)
                    s_hi = cutlass.Int32(4096)
                    s_lo = cutlass.Int32(2048)
                    s_batch = cutlass.Int32(8192)
                    if count > _TILE:
                        halves = cutlass.Int32(2)
                        per_step = cutlass.Int32(2)
                        s_hi = cutlass.Int32(2048)
                        s_lo = cutlass.Int32(_XBYTES)
                        s_batch = cutlass.Int32(4096)
                    for half in cutlass.range(halves, unroll=1):
                        rows = count - half * _TILE
                        limit = ((rows + 63) // 64) * 64
                        if count > _TILE:
                            # No row of a wide tile is left unwritten.
                            limit = cutlass.Int32(_TILE)
                        self.load_tokens(ptrs, expert, row + half * _TILE, rows, t, tokens)
                        for stage in cutlass.range(tid >> 7, steps, _GATHER_THREADS // 128):
                            at = cutlass.Int64((slot * steps + per_step * stage) * _XBYTES)
                            dst = ptrs[15] + at + half * (_XBYTES // 2)
                            self.x_block(
                                dst, ptrs, t, tokens, rows, stage, limit, (s_hi, s_lo, s_batch)
                            )

    @cute.jit
    def gather_items(self, ptrs, base, bid, grid, tid):
        """Tiles x K groups dealt to the CTAs; a thread reads 4 chunks of 16 bytes of a row and writes 4 vectors."""
        experts = self.local_experts
        tp_at = base + self.tab + experts * 4
        rows_at = tp_at + (experts + 1) * 4
        slots_at = rows_at + (experts + 1) * 4
        steps = self.hidden // 256
        groups = steps // _GATHER_STAGES
        r8 = tid >> 3
        q = tid & 7
        for item in cutlass.range(bid, a._ptx_lds_s32(tp_at + experts * 4) * groups, grid):
            gtile = item // groups
            kg = item - gtile * groups
            expert = cutlass.Int32(0)
            for e in cutlass.range_constexpr(1, experts):
                if a._ptx_lds_s32(tp_at + e * 4) <= gtile:
                    expert = cutlass.Int32(e)
            tile = gtile - a._ptx_lds_s32(tp_at + expert * 4)
            row = tile * _WIDE
            slot = a._ptx_lds_s32(slots_at + expert * 4) + 2 * tile
            rowbase = a._ptx_lds_s32(rows_at + expert * 4)
            count = a._ptx_imin(_WIDE, a._ptx_lds_s32(rows_at + expert * 4 + 4) - rowbase - row)
            # Same placement as x_block: a wide tile is K blocks of 128, two slots per K step.
            halves = cutlass.Int32(1)
            per_step = cutlass.Int32(1)
            s_hi = cutlass.Int32(4096)
            s_lo = cutlass.Int32(2048)
            s_batch = cutlass.Int32(8192)
            if count > _TILE:
                halves = cutlass.Int32(2)
                per_step = cutlass.Int32(2)
                s_hi = cutlass.Int32(2048)
                s_lo = cutlass.Int32(_XBYTES)
                s_batch = cutlass.Int32(4096)
            for half in cutlass.range(halves, unroll=1):
                rows = count - half * _TILE
                limit = ((rows + 63) // 64) * 64
                if count > _TILE:
                    limit = cutlass.Int32(_TILE)
                # 64 rows of 8 threads per pass; rows up to `limit` are written, those past `count` as zero.
                for pas in cutlass.range(limit // 64, unroll=1):
                    r = r8 + pas * 64
                    token = cutlass.Int32(0)
                    if r < rows:
                        token = a._ptx_ldg_u32(
                            ptrs[12] + cutlass.Int64(expert * self.capacity + row + half * _TILE + r) * 4
                        )
                    words = cute.make_rmem_tensor(cute.make_layout((16 * _GATHER_STAGES,)), cutlass.Int32)
                    for st in cutlass.range_constexpr(_GATHER_STAGES):
                        for c in cutlass.range_constexpr(4):
                            for w in cutlass.range_constexpr(4):
                                words[(st * 4 + c) * 4 + w] = cutlass.Int32(0)
                            if r < rows:
                                chunk = a._ptx_ldg_v4(
                                    ptrs[5]
                                    + cutlass.Int64(
                                        token * self.hidden + (_GATHER_STAGES * kg + st) * 256 + 8 * (q + 8 * c)
                                    )
                                    * 2
                                )
                                for w in cutlass.range_constexpr(4):
                                    words[(st * 4 + c) * 4 + w] = chunk[w]
                    for st in cutlass.range_constexpr(_GATHER_STAGES):
                        stage = _GATHER_STAGES * kg + st
                        dst = ptrs[15] + cutlass.Int64((slot * steps + per_step * stage) * _XBYTES) + half * (_XBYTES // 2)
                        for w in cutlass.range_constexpr(4):
                            a._ptx_stg_v4(
                                dst + _xt_offset(r, _gather_lane(q, w), (s_hi, s_lo, s_batch)),
                                tuple(words[(st * 4 + c) * 4 + w] for c in range(4)),
                            )

    @cute.jit
    def load_tokens(self, ptrs, expert, row, count, t, tokens):
        """Tokens of 128 rows of an expert; the thread holds rows r * 8 + t % 8."""
        for r in cutlass.range_constexpr(_TILE // 8):
            tokens[r] = cutlass.Int32(0)
            if r * 8 + (t & 7) < count:
                at = expert * self.capacity + row + r * 8 + (t & 7)
                tokens[r] = a._ptx_ldg_u32(ptrs[12] + cutlass.Int64(at) * 4)

    @cute.kernel
    def experts(self, ptrs: tuple, route_pass: cutlass.Int32):
        tid, _, _ = cute.arch.thread_idx()
        cute.arch.griddepcontrol_wait()
        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.storage)
        base = storage.data.data_ptr().toint()
        ring = base + self.header
        first, _ = self.slot_bounds(ptrs, route_pass)
        # An empty pass exits uniformly, before the role split and its register moves.
        if first < self.topk:
            if tid == 0:
                # W full/empty and X full/empty each have two independent slots.
                for b in cutlass.range_constexpr(14 if self.b4 & B4_QUEUE else 8):
                    arrivals = 8
                    if b < 2 or (b < 6 and b >= 4):
                        arrivals = 1
                    if b >= 8:
                        # entry full (the producer), empty (8 consumer warps and the publisher), job done (8 warps)
                        arrivals = 1 if b < 10 else (9 if b < 12 else 8)
                    a._ptx_mbar_init(base + b * 8, arrivals)
                a._ptx_fence_mbar_init()
                self.tables(base, ptrs)
            cute.arch.sync_threads()
            # Keep the entire job loop inside its role, including the sentinel path.
            if tid >= _CONSUMERS:
                # 256 * 224 + 128 * 56 registers are the 168 * 384 of the launch; an n256 tile
                # keeps 128 accumulators (208 registers serialize its wgmma).
                cute.arch.warpgroup_reg_dealloc(56)
                if const_expr(self.b4 & B4_QUEUE != 0):
                    self.queue_producer(base, ring, ptrs, tid - _CONSUMERS)
                else:
                    self.producer_loop(base, ring, ptrs, tid - _CONSUMERS)
            else:
                cute.arch.warpgroup_reg_alloc(224)
                if const_expr(self.b4 & B4_QUEUE != 0):
                    self.queue_consumer(base, ring, ptrs, tid)
                else:
                    self.consumer_loop(base, ring, ptrs, tid)

    @cute.jit
    def tables(self, base, ptrs):
        """Tile, compact-row and slot prefixes of the pass, built locally from the counts."""
        experts = self.local_experts
        counts = cute.make_rmem_tensor(cute.make_layout((experts,)), cutlass.Int32)
        for e in cutlass.range_constexpr(experts):
            counts[e] = a._ptx_ldg_u32(ptrs[11] + e * 4)
        tp = cutlass.Int32(0)
        rowbase = cutlass.Int32(0)
        slot = cutlass.Int32(0)
        for e in cutlass.range_constexpr(experts):
            tiles = (counts[e] + _WIDE - 1) // _WIDE
            a._ptx_sts_b32(base + self.tab + e * 4, tiles)
            a._ptx_sts_b32(base + self.tab + (experts + e) * 4, tp)
            a._ptx_sts_b32(base + self.tab + (2 * experts + 1 + e) * 4, rowbase)
            a._ptx_sts_b32(base + self.tab + (3 * experts + 2 + e) * 4, slot)
            tp = tp + tiles
            rowbase = rowbase + counts[e]
            slot = slot + (counts[e] + _TILE - 1) // _TILE
        a._ptx_sts_b32(base + self.tab + 2 * experts * 4, tp)
        a._ptx_sts_b32(base + self.tab + (3 * experts + 1) * 4, rowbase)

    @cute.jit
    def claim(self, base, ptrs, tid):
        if tid == 0:
            self.claim_job(base, ptrs, base + 64)
        # The previous job has joined before the producer can publish a new one.
        cute.arch.barrier(barrier_id=1, number_of_threads=_THREADS)

    @cute.jit
    def claim_job(self, base, ptrs, at):
        """Claims the next job of the pass and writes it at `at`: kind, then expert, unit, row, count, compact row, tile."""
        experts = self.local_experts
        tiles_at = base + self.tab
        tp_at = tiles_at + experts * 4
        rows_at = tp_at + (experts + 1) * 4
        slots_at = rows_at + (experts + 1) * 4
        u13 = 2 * self.intermediate // 128
        u2 = self.hidden // 128
        total = a._ptx_lds_s32(tp_at + experts * 4)
        # One queue: every W13 job of the pass, then every W2 job.
        job = a._ptx_atom_acq_rel_add_s32(ptrs[11] + experts * 4, 1)
        kind = cutlass.Int32(-1)
        units = cutlass.Int32(u13)
        if job < total * u13:
            kind = cutlass.Int32(0)
        elif job < total * (u13 + u2):
            kind = cutlass.Int32(1)
            job = job - total * u13
            units = cutlass.Int32(u2)
        if kind >= 0:
            expert = cutlass.Int32(0)
            for e in cutlass.range_constexpr(1, experts):
                if units * a._ptx_lds_s32(tp_at + e * 4) <= job:
                    expert = cutlass.Int32(e)
            first = a._ptx_lds_s32(tp_at + expert * 4)
            tiles = a._ptx_lds_s32(tiles_at + expert * 4)
            rowbase = a._ptx_lds_s32(rows_at + expert * 4)
            n = a._ptx_lds_s32(rows_at + expert * 4 + 4) - rowbase
            local = job - units * first
            if const_expr(self._TILE_MAJOR):
                tile = local // units
                unit = local % units
            else:
                unit = local // tiles
                tile = local % tiles
            row = tile * _WIDE
            count = a._ptx_imin(_WIDE, n - row)
            # The tile's first slot: a wide tile covers two, a tail of at most 128 rows one.
            gtile = a._ptx_lds_s32(slots_at + expert * 4) + 2 * tile
            if kind == 1:
                # Only this tile's W13 jobs are awaited; all were claimed already.
                done = ptrs[11] + cutlass.Int64(self.done13 + gtile) * 4
                while a._ptx_ld_acquire(done) < u13:
                    a._ptx_nanosleep(32)
                # The tile's mid blocks are then read through the async proxy.
                a._ptx_fence_proxy_async_global()
            for offset, value in (
                (4, expert),
                (8, unit),
                (12, row),
                (16, count),
                (20, rowbase + row),
                (24, gtile),
            ):
                a._ptx_sts_b32(at + offset, value)
        a._ptx_sts_b32(at, kind)

    @cute.jit
    def descriptor(self, base, entry=None):
        """Expert, unit, row, count, compact row and pass tile of the published job (B4_QUEUE: of the entry)."""
        if const_expr(entry is not None):
            return tuple(cute.arch.make_warp_uniform(a._ptx_lds_s32(entry + 4 + 4 * i)) for i in range(6))
        return tuple(
            cute.arch.make_warp_uniform(a._ptx_lds_s32(base + 68 + 4 * i))
            for i in range(6)
        )

    @cute.jit
    def producer_loop(self, base, ring, ptrs, tid):
        seq = cutlass.Int32(0)
        xseq = cutlass.Int32(0)
        active = cutlass.Int32(1)
        while active != 0:
            self.claim(base, ptrs, tid)
            kind = cute.arch.make_warp_uniform(a._ptx_lds_s32(base + 64))
            if kind < 0:
                active = cutlass.Int32(0)
            else:
                gtile = cute.arch.make_warp_uniform(a._ptx_lds_s32(base + 88))
                count = cute.arch.make_warp_uniform(a._ptx_lds_s32(base + 80))
                steps = self.hidden // 256
                if kind == 0:
                    self.produce(False, base, ring, ptrs, tid, seq, xseq)
                else:
                    steps = self.intermediate // 256
                    self.produce(True, base, ring, ptrs, tid, seq, xseq)
                seq = seq + steps
                # A wide tile takes two X slots per K step of 256.
                xseq = xseq + steps
                if count > _TILE:
                    xseq = xseq + steps
                cute.arch.barrier(barrier_id=2, number_of_threads=_THREADS)
                if kind == 0:
                    if tid == 0:
                        # Every mid store of this W13 job was issued before barrier 2.
                        a._ptx_fence_acq_rel_gpu()
                        a._ptx_red_release_add_s32(
                            ptrs[11] + cutlass.Int64(self.done13 + gtile) * 4, 1
                        )
        cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def consumer_loop(self, base, ring, ptrs, tid):
        seq = cutlass.Int32(0)
        xseq = cutlass.Int32(0)
        active = cutlass.Int32(1)
        while active != 0:
            cute.arch.barrier(barrier_id=1, number_of_threads=_THREADS)
            kind = cute.arch.make_warp_uniform(a._ptx_lds_s32(base + 64))
            if kind < 0:
                active = cutlass.Int32(0)
            else:
                count = cute.arch.make_warp_uniform(a._ptx_lds_s32(base + 80))
                # Six specializations: W13 or W2, with an n64, n128 or n256 token tail (B4_WIDTHS: n160, n192, n224).
                steps = self.hidden // 256
                if const_expr(self.b4 & B4_WIDTHS != 0):
                    self.consume_widths(count, base, ring, ptrs, tid, seq, xseq, None, kind)
                    if kind != 0:
                        steps = self.intermediate // 256
                elif kind == 0:
                    if count <= 64:
                        self.consume(False, 8, base, ring, ptrs, tid, seq, xseq)
                    elif count <= _TILE:
                        self.consume(False, 16, base, ring, ptrs, tid, seq, xseq)
                    else:
                        self.consume(False, 32, base, ring, ptrs, tid, seq, xseq)
                else:
                    steps = self.intermediate // 256
                    if count <= 64:
                        self.consume(True, 8, base, ring, ptrs, tid, seq, xseq)
                    elif count <= _TILE:
                        self.consume(True, 16, base, ring, ptrs, tid, seq, xseq)
                    else:
                        self.consume(True, 32, base, ring, ptrs, tid, seq, xseq)
                seq = seq + steps
                xseq = xseq + steps
                if count > _TILE:
                    xseq = xseq + steps
                cute.arch.barrier(barrier_id=2, number_of_threads=_THREADS)
        cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def entry_bar(self, base, entry, off):
        """Barrier of an entry of the job queue: off 0 full, 2 empty, 4 job done (index 8 + off + entry)."""
        return base + (8 + off) * 8 + (entry - base - _ENTRY) // 32 * 8

    @cute.jit
    def queue_producer(self, base, ring, ptrs, tid):
        """B4_QUEUE: warp 0 claims, publishes and copies (job after job, the rings never drain); warp 1 publishes done13."""
        warp = tid >> 5
        if warp == 0:
            if tid == 0:
                seq = cutlass.Int32(0)
                xseq = cutlass.Int32(0)
                job = cutlass.Int32(0)
                active = cutlass.Int32(1)
                while active != 0:
                    entry = base + _ENTRY + (job & 1) * 32
                    if job >= 2:
                        # The entry's last use (job - 2): both readers released it.
                        a._ptx_mbar_wait(self.entry_bar(base, entry, 2), (job >> 1 & 1) ^ 1)
                    # The next job is claimed once every stage of this one is issued: consumers still hold 2 stages.
                    self.claim_job(base, ptrs, entry)
                    a._ptx_mbar_arrive(self.entry_bar(base, entry, 0))
                    kind = a._ptx_lds_s32(entry)
                    if kind < 0:
                        active = cutlass.Int32(0)
                    else:
                        count = a._ptx_lds_s32(entry + 16)
                        steps = self.hidden // 256
                        if kind == 0:
                            self.produce(False, base, ring, ptrs, tid, seq, xseq, entry)
                        else:
                            steps = self.intermediate // 256
                            self.produce(True, base, ring, ptrs, tid, seq, xseq, entry)
                        seq = seq + steps
                        xseq = xseq + steps
                        if count > _TILE:
                            xseq = xseq + steps
                        job = job + 1
                cute.arch.griddepcontrol_launch_dependents()
        elif warp == 1:
            if (tid & 31) == 0:
                job = cutlass.Int32(0)
                active = cutlass.Int32(1)
                while active != 0:
                    entry = base + _ENTRY + (job & 1) * 32
                    a._ptx_mbar_wait(self.entry_bar(base, entry, 0), job >> 1 & 1)
                    kind = a._ptx_lds_s32(entry)
                    if kind < 0:
                        active = cutlass.Int32(0)
                    else:
                        gtile = a._ptx_lds_s32(entry + 24)
                        # All 8 consumer warps finished the epilogue (their stores precede their arrives).
                        a._ptx_mbar_wait(self.entry_bar(base, entry, 4), job >> 1 & 1)
                        if kind == 0:
                            a._ptx_fence_acq_rel_gpu()
                            a._ptx_red_release_add_s32(ptrs[11] + cutlass.Int64(self.done13 + gtile) * 4, 1)
                        a._ptx_mbar_arrive(self.entry_bar(base, entry, 2))
                        job = job + 1
                cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def consume_widths(self, count, base, ring, ptrs, tid, seq, xseq, entry, kind):
        """The specialization of `consume` for a tile of `count` rows, main loop shared by W13 and W2 (`kind` is dynamic).

        One main loop per width, not two: eight copies of the main loop make ptxas serialize every wgmma (C7512)."""
        if count <= 64:
            self.consume(None, 8, base, ring, ptrs, tid, seq, xseq, entry, kind)
        elif count <= _TILE:
            self.consume(None, 16, base, ring, ptrs, tid, seq, xseq, entry, kind)
        elif const_expr(self.b4 & B4_WIDTHS != 0) and count <= 160:
            self.consume(None, 20, base, ring, ptrs, tid, seq, xseq, entry, kind)
        elif const_expr(self.b4 & B4_WIDTHS != 0) and count <= 192:
            self.consume(None, 24, base, ring, ptrs, tid, seq, xseq, entry, kind)
        elif const_expr(self.b4 & B4_WIDTHS != 0) and count <= 224:
            self.consume(None, 28, base, ring, ptrs, tid, seq, xseq, entry, kind)
        else:
            self.consume(None, 32, base, ring, ptrs, tid, seq, xseq, entry, kind)

    @cute.jit
    def queue_consumer(self, base, ring, ptrs, tid):
        """B4_QUEUE: jobs come from the queue; no 384-thread barrier at either end of a job."""
        seq = cutlass.Int32(0)
        xseq = cutlass.Int32(0)
        job = cutlass.Int32(0)
        active = cutlass.Int32(1)
        while active != 0:
            entry = base + _ENTRY + (job & 1) * 32
            a._ptx_mbar_wait(self.entry_bar(base, entry, 0), job >> 1 & 1)
            kind = cute.arch.make_warp_uniform(a._ptx_lds_s32(entry))
            if kind < 0:
                active = cutlass.Int32(0)
            else:
                count = cute.arch.make_warp_uniform(a._ptx_lds_s32(entry + 16))
                steps = self.hidden // 256
                self.consume_widths(count, base, ring, ptrs, tid, seq, xseq, entry, kind)
                if kind != 0:
                    steps = self.intermediate // 256
                seq = seq + steps
                xseq = xseq + steps
                if count > _TILE:
                    xseq = xseq + steps
                job = job + 1
        cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def produce(self, pb: cutlass.Constexpr, base, ring, ptrs, tid, seq, xseq, entry=None):
        """One thread copies the weight piece and the X blocks of every K step of 256."""
        expert, unit, _, count, _, gtile = self.descriptor(base, entry)
        kdim = self.intermediate if pb else self.hidden
        # An n64 tile reads only the first half of each block.
        xbytes = _XBYTES // 2
        if count > 64:
            xbytes = _XBYTES
        # A wide tile reads its first `_wide_bytes(count)` bytes only: rows of a K block of 128 are 256 bytes.
        wbytes = _XBYTES
        if const_expr(self.b4 & B4_WIDTHS != 0):
            wbytes = _wide_bytes(count)
        if tid == 0:
            for stage in cutlass.range(kdim // 256, unroll=1):
                s = seq + stage
                slot = s % 2
                if s >= 2:
                    a._ptx_mbar_wait(base + (2 + slot) * 8, (s // 2 & 1) ^ 1)
                src = ptrs[1] if pb else ptrs[0]
                full_units = (self.hidden if pb else 2 * self.intermediate) // 256
                src = src + cutlass.Int64(
                    ((expert * full_units + unit // 2) * (kdim // 256) + stage)
                    * layout._lay_WGS_STG
                    + unit % 2 * _WBYTES
                )
                bar = base + slot * 8
                a._ptx_mbar_expect_tx(bar, _WBYTES)
                a._ptx_bulk_g2s(ring + slot * _WBYTES, src, _WBYTES, bar)
                if count > _TILE:
                    # Two K blocks of 128, each filling a slot of the X ring.
                    for half in cutlass.range_constexpr(2):
                        block = 2 * stage + half
                        xs = xseq + block
                        self.copy_x(pb, base, ring, ptrs, gtile, block, xs, wbytes)
                else:
                    self.copy_x(pb, base, ring, ptrs, gtile, stage, xseq + stage, xbytes)

    @cute.jit
    def copy_x(self, pb: cutlass.Constexpr, base, ring, ptrs, gtile, block, xs, nbytes):
        """Copies X block `block` of the tile into X ring slot xs % 2."""
        slot = xs % 2
        if xs >= 2:
            a._ptx_mbar_wait(base + (6 + slot) * 8, (xs // 2 & 1) ^ 1)
        kdim = self.intermediate if pb else self.hidden
        xsrc = (ptrs[10] if pb else ptrs[15]) + cutlass.Int64(
            gtile * (kdim // 256) + block
        ) * _XBYTES
        bar = base + (4 + slot) * 8
        a._ptx_mbar_expect_tx(bar, nbytes)
        a._ptx_bulk_g2s(ring + 2 * _WBYTES + slot * _XBYTES, xsrc, nbytes, bar)

    @cute.jit
    def x_block(self, dst, ptrs, tid, tokens, count, stage, limit, strides):
        """Writes one K step of 256 of 128 rows of a W13 tile in the WGMMA operand layout.

        `strides` place the 16-byte vectors: of two groups of 8 rows (u // 2), of two groups of
        16 K columns (u & 1) and of 16 rows (batch). A narrow tile has them in one slot, a wide
        tile in K blocks of 128. Rows up to `limit` are written, those past `count` as zero.
        """
        # Four independent vectors per thread before any vector is stored.
        for batch in cutlass.range_constexpr(_TILE // 16):
            if batch * 16 < limit:
                values = cute.make_rmem_tensor(cute.make_layout((16,)), cutlass.Int32)
                for u in cutlass.range_constexpr(4):
                    t = batch * 16 + u // 2 * 8 + (tid & 7)
                    lane = (tid >> 3) + (u & 1) * 16
                    for c in cutlass.range_constexpr(4):
                        values[u * 4 + c] = cutlass.Int32(0)
                    if t < count:
                        token = tokens[batch * 2 + u // 2]
                        gk = 8 * (lane >> 1 & 3) + 2 * (lane >> 3) + (lane & 1)
                        src = (
                            ptrs[5]
                            + cutlass.Int64(token * self.hidden + stage * 256 + gk * 2)
                            * 2
                        )
                        for c in cutlass.range_constexpr(4):
                            values[u * 4 + c] = a._ptx_ldg_u32(src + c * 128)
                for u in cutlass.range_constexpr(4):
                    at = tid * 16 + batch * strides[2] + (u // 2) * strides[0]
                    a._ptx_stg_v4(
                        dst + at + (u & 1) * strides[1],
                        tuple(values[u * 4 + c] for c in range(4)),
                    )

    @cute.jit
    def consume(
        self,
        pb: cutlass.Constexpr,
        ntt: cutlass.Constexpr,
        base,
        ring,
        ptrs,
        tid,
        seq,
        xseq,
        entry=None,
        kind=None,
    ):
        # `pb` None (B4_WIDTHS, B4_QUEUE): one main loop for both kinds, `kind` picks the epilogue (hidden == intermediate).
        # A wide tile (n256) reads X in K blocks of 128: 2048 bytes per 8 rows, two X slots per
        # K step of 256, each released when its eight k16 steps have completed.
        wide = const_expr(ntt > 16)
        expert, unit, _, count, mrow, gtile = self.descriptor(base, entry)
        warp = cute.arch.make_warp_uniform(tid >> 5)
        lane = tid & 31
        if const_expr(entry is not None):
            # The descriptor is in registers: the entry can be rewritten (entry empty barrier: `entry_bar(.., 2)`).
            if lane == 0:
                a._ptx_mbar_arrive(self.entry_bar(base, entry, 2))
        wg = warp >> 2
        wp = warp & 3
        xring = ring + 2 * _WBYTES
        desc = (
            cutlass.Int64(xring >> 4 & 16383)
            | cutlass.Int64(128 >> 4) << 16
            | cutlass.Int64((2048 if wide else 4096) >> 4) << 32
        )
        d = cute.make_rmem_tensor(cute.make_layout((4 * ntt,)), cutlass.Float32)
        d.fill(0.0)
        prev = cutlass.Int32(-1)
        for stage in cutlass.range(
            (self.intermediate if pb else self.hidden) // 256, unroll=1
        ):
            s = seq + stage
            ws = s % 2
            a._ptx_mbar_wait(base + ws * 8, s // 2 & 1)
            if const_expr(not wide):
                xs = xseq + stage
                xslot = xs % 2
                a._ptx_mbar_wait(base + (4 + xslot) * 8, xs // 2 & 1)
            pc = ring + ws * _WBYTES + wg * layout._lay_WGS_PIECE
            cwn = a._ptx_lds_v4(pc + (wp * 32 + lane) * 16)
            # These are the same SC6 exponent planes as MainWgs.stage.
            w = a._ptx_lds_s32(pc + 8192 + (wp * 32 + lane) * 4)
            h = a._ptx_lds_u16(pc + 8192 + 512 + (wp * 32 + lane) * 2)
            x = w & a._wgs_M_FC
            hm = h & 64764
            p6 = (w & 197379) * 68173824
            p7 = (h & 771 | w & 50331648) * 272629764
            scales = (
                cute.arch.prmt(x, cutlass.Int32(0), 16704) * 4 + 1610637312,
                cute.arch.prmt(x, cutlass.Int32(0), 17218) * 4 + 1610637312,
                cute.arch.prmt(hm, cutlass.Int32(0), 16704) * 4 + 1610637312,
                cute.arch.prmt(p6, p7, 1795) * 4 + 1610637312,
            )
            for lg in cutlass.range_constexpr(4):
                if const_expr(wide and lg % 2 == 0):
                    xs = xseq + 2 * stage + lg // 2
                    xslot = xs % 2
                    a._ptx_mbar_wait(base + (4 + xslot) * 8, xs // 2 & 1)
                codes = cwn
                if const_expr(lg < 3):
                    cwn = a._ptx_lds_v4(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16)
                elif lane == 0:
                    a._ptx_mbar_arrive(base + (2 + ws) * 8)
                for hh in cutlass.range_constexpr(2):
                    af = []
                    for jj in cutlass.range_constexpr(2):
                        js = hh * 2 + jj
                        r0, r1, r2, r3 = a._wgs_dq4(codes[js])
                        af.append(
                            (
                                a._ptx_hmul2_bcast(r0, scales[js], False),
                                a._ptx_hmul2_bcast(r1, scales[js], True),
                                a._ptx_hmul2_bcast(r2, scales[js], False),
                                a._ptx_hmul2_bcast(r3, scales[js], True),
                            )
                        )
                    warpgroup.fence()
                    for jj in cutlass.range_constexpr(2):
                        xd = (
                            desc
                            + cutlass.Int64(xslot * (_XBYTES >> 4))
                            + ((lg % 2 if wide else lg) * 4 + hh * 2 + jj) * 16
                        )
                        result = a._ptx_wgmma_rs(
                            ntt, tuple(d[i] for i in range(4 * ntt)), af[jj], xd
                        )
                        for i in cutlass.range_constexpr(4 * ntt):
                            d[i] = result[i]
                    warpgroup.commit_group()
                    warpgroup.wait_group(1)
                    if const_expr(hh == 0 and (lg == 0 or (wide and lg == 2))):
                        if prev >= 0:
                            if lane == 0:
                                a._ptx_mbar_arrive(base + (6 + prev) * 8)
                            prev = cutlass.Int32(-1)
                if const_expr((wide and lg % 2 == 1) or lg == 3):
                    prev = xslot
        warpgroup.wait_group(0)
        if lane == 0:
            a._ptx_mbar_arrive(base + (6 + prev) * 8)
        if const_expr(kind is None):
            self.epilogue(pb, ntt, ptrs, tid, expert, unit, count, mrow, gtile, d)
        elif kind == 0:
            self.epilogue(False, ntt, ptrs, tid, expert, unit, count, mrow, gtile, d)
        else:
            self.epilogue(True, ntt, ptrs, tid, expert, unit, count, mrow, gtile, d)
        if const_expr(entry is not None):
            # Every store of the warp is ordered before lane 0's arrive; the publisher (one thread) waits the 8 warps.
            cute.arch.sync_warp()
            if lane == 0:
                a._ptx_mbar_arrive(self.entry_bar(base, entry, 4))

    @cute.jit
    def epilogue(
        self,
        pb: cutlass.Constexpr,
        ntt: cutlass.Constexpr,
        ptrs,
        tid,
        expert,
        unit,
        count,
        mrow,
        gtile,
        d,
    ):
        warp = cute.arch.make_warp_uniform(tid >> 5)
        lane = tid & 31
        r16 = unit * 8 + (warp >> 2) * 4 + (warp & 3)
        g = lane >> 2
        t = lane & 3
        scale = a._ptx_ld_f32((ptrs[3] if pb else ptrs[2]) + expert * 4)
        for nt in cutlass.range_constexpr(ntt):
            for h in cutlass.range_constexpr(2):
                tk = nt * 8 + 2 * t + h
                if const_expr(not pb):
                    # mid is stored as ring-slot blocks; padding rows of the tile are zero.
                    value = cutlass.Int32(0)
                    if tk < count:
                        gate = self.scaled_output(d[4 * nt + h], scale)
                        up = self.scaled_output(d[4 * nt + 2 + h], scale)
                        value = a._ptx_cvt_bf16_rn(a._ptx_silu_div(gate, up))
                    block = r16 // 32
                    at = tk // 8 * 4096 + tk % 8 * 16 + r16 % 32 * 128 + g * 2
                    if const_expr(ntt > 16):
                        block = r16 // 16
                        at = tk // 8 * 2048 + tk % 8 * 16 + r16 % 16 * 128 + g * 2
                    dst = (
                        ptrs[10]
                        + cutlass.Int64(gtile * (self.intermediate // 256) + block)
                        * _XBYTES
                        + at
                    )
                    a._ptx_stg_b16_keep(dst, value)
                elif tk < count:
                    col = r16 * 16 + g
                    dst = ptrs[9] + (cutlass.Int64(mrow + tk) * self.hidden + col) * 2
                    a._ptx_stg_b16_keep(
                        dst,
                        a._ptx_cvt_bf16_rn(self.scaled_output(d[4 * nt + h], scale)),
                    )
                    a._ptx_stg_b16_keep(
                        dst + 16,
                        a._ptx_cvt_bf16_rn(
                            self.scaled_output(d[4 * nt + 2 + h], scale)
                        ),
                    )

    @cute.kernel
    def combine(
        self,
        ptrs: tuple,
        tokens: cutlass.Int32,
        lo: cutlass.Int32,
        gain: cutlass.Float32,
        add_gain: cutlass.Int32,
        route_pass: cutlass.Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        token, _, _ = cute.arch.block_idx()
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        smem = cutlass.utils.SmemAllocator()
        # Warp partials of each slot's squared norm; a slot's partials are contiguous.
        ring = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout(((2 if self.b4 & B4_COMBINE else 1) * self.ring_stride * self.topk,)), 16
        )
        first, end = self.slot_bounds(ptrs, route_pass)
        if const_expr(self.combine_wave == 0):
            if first < self.topk and token < tokens:
                self.combine_token(
                    ptrs,
                    token,
                    lo,
                    gain,
                    add_gain,
                    route_pass,
                    first,
                    end,
                    ring.iterator.toint(),
                    tid,
                )
        elif const_expr(self.b4 & B4_COMBINE != 0):
            if first < self.topk:
                gdim, _, _ = cute.arch.grid_dim()
                prefix = self.expert_prefix(ptrs, tid & 31)
                parity = cutlass.Int32(0)
                for t in cutlass.range(token, tokens, gdim, unroll=1):
                    # Two rings of slot norms, one per token parity: the barrier of a token separates its
                    # reads of one ring from the writes of the token after next.
                    at = ring.iterator.toint() + parity * (4 * self.ring_stride * self.topk)
                    self.combine_token(
                        ptrs, t, lo, gain, add_gain, route_pass, first, end, at, tid, prefix
                    )
                    parity = parity ^ 1
        elif first < self.topk:
            gdim, _, _ = cute.arch.grid_dim()
            for t in cutlass.range(token, tokens, gdim, unroll=1):
                self.combine_token(
                    ptrs, t, lo, gain, add_gain, route_pass, first, end, ring.iterator.toint(), tid
                )
                # The ring of slot norms is rewritten by the next token.
                cute.arch.sync_threads()

    @cute.jit
    def combine_token(
        self, ptrs, token, lo, gain, add_gain, route_pass, first, end, ring, tid, prefix=None
    ):
        """One token per block: its local routes in slot order, one barrier."""
        words = self.norm_words(ptrs, tid, gain, add_gain)
        rows, weights = self.route_rows(ptrs, token, lo, first, end, tid & 31, prefix)
        mask = cute.arch.vote_ballot_sync(rows >= 0)
        count = a._ptx_popc(mask)
        keep = None
        if const_expr(self.b4 & B4_KEEP != 0):
            keep = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Int32)
        if count > 0:
            # Two routed rows per step, their loads in flight together.
            for g in cutlass.range_constexpr(0, self.topk, 2):
                if g + 1 < count:
                    self.square_rows(ptrs, g, 2, mask, rows, words, ring, tid, keep)
                elif g < count:
                    self.square_rows(ptrs, g, 1, mask, rows, words, ring, tid, keep)
            if const_expr(prefix is None):
                cute.arch.sync_threads()
        if const_expr(prefix is not None):
            # Every token takes the barrier: the double-buffered ring depends on it.
            cute.arch.sync_threads()
        # A later pass without a local route of this token leaves its FP32 sum as it is.
        if count > 0 or end == self.topk or route_pass == 0:
            acc = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Float32)
            self.start_sum(ptrs, token, route_pass, tid, acc)
            if count > 0:
                inv = self.inverse_norm(ring, tid & 31)
                for g in cutlass.range_constexpr(0, self.topk, 2):
                    if g + 1 < count:
                        self.add_rows(
                            ptrs, g, 2, mask, rows, (inv, weights), words, tid, acc, keep
                        )
                    elif g < count:
                        self.add_rows(
                            ptrs, g, 1, mask, rows, (inv, weights), words, tid, acc, keep
                        )
            self.store_token(ptrs, token, end, tid, acc)

    @cute.jit
    def start_sum(self, ptrs, token, route_pass, tid, acc):
        """The first pass starts from zero; later passes resume the FP32 sum."""
        for i in cutlass.range_constexpr(8):
            acc[i] = cutlass.Float32(0.0)
        if route_pass > 0:
            at = ptrs[14] + (cutlass.Int64(token) * self.hidden + tid * 8) * 4
            for h in cutlass.range_constexpr(2):
                part = a._ptx_ldcg_v4_f32(at + h * 16)
                for k in cutlass.range_constexpr(4):
                    acc[4 * h + k] = part[k]

    @cute.jit
    def store_token(self, ptrs, token, end, tid, acc):
        # The pass that reaches the last slot rounds once to BF16.
        if end == self.topk:
            a._ptx_stg_v4(
                ptrs[8] + (cutlass.Int64(token) * self.hidden + tid * 8) * 2,
                tuple(
                    a._ptx_cvt_bf16x2_rn(acc[2 * i], acc[2 * i + 1]) for i in range(4)
                ),
            )
        else:
            accum = cute.make_tensor(
                cute.make_ptr(
                    cutlass.Float32, ptrs[14], cute.AddressSpace.gmem, assumed_align=16
                ),
                cute.make_layout((self.capacity * self.hidden,)),
            )
            for i in cutlass.range_constexpr(8):
                accum[token * self.hidden + tid * 8 + i] = acc[i]

    @cute.jit
    def norm_words(self, ptrs, tid, gain, add_gain):
        """The thread's eight norm weights as four BF16 pairs, as norm_values rounds them."""
        gain = a._ptx_bf16_to_f32(a._ptx_cvt_bf16_rn(gain))
        words = []
        for i in cutlass.range_constexpr(4):
            word = a._ptx_ldg_u32(ptrs[4] + cutlass.Int64(tid * 4 + i) * 4)
            if add_gain != 0:
                word = a._ptx_cvt_bf16x2_rn(
                    a._ptx_fadd(a._ptx_bf16_lo(word), gain),
                    a._ptx_fadd(a._ptx_bf16_hi(word), gain),
                )
            words.append(word)
        return tuple(words)

    def weighted_pairs(self, yr, words):
        values = []
        for i in range(4):
            values.append(a._ptx_fmul(a._ptx_bf16_lo(yr[i]), a._ptx_bf16_lo(words[i])))
            values.append(a._ptx_fmul(a._ptx_bf16_hi(yr[i]), a._ptx_bf16_hi(words[i])))
        return tuple(values)

    @cute.jit
    def route_rows(self, ptrs, token, lo, first, end, lane, prefix=None):
        """Lane s describes slot s: its compact row of y (-1 if not routed here) and weight."""
        at = cutlass.Int64(token * self.topk + lane % self.topk) * 4
        eid = a._ptx_ldg_u32(ptrs[6] + at) - lo
        pos = a._ptx_ldg_u32(ptrs[13] + at)
        weight = _f32_from_bits(a._ptx_ldg_u32(ptrs[7] + at))
        if const_expr(prefix is None):
            prefix = self.expert_prefix(ptrs, lane)
        base = a._ptx_shfl_idx(prefix, eid & 31)
        row = cutlass.Int32(-1)
        if lane < self.topk and lane >= first and lane < end:
            if eid >= 0 and eid < self.local_experts:
                row = base + pos
        return row, weight

    @cute.jit
    def expert_prefix(self, ptrs, lane):
        """Lane e: the compact rows of the experts before e (they start after those of the experts before)."""
        count = a._ptx_ldg_u32(ptrs[11] + cutlass.Int64(lane % self.local_experts) * 4)
        total = count
        for step in cutlass.range_constexpr(5):
            shifted = a._ptx_shfl_up(total, 1 << step)
            if lane >= (1 << step):
                total = total + shifted
        return total - count

    @cute.jit
    def load_rows(self, ptrs, g, n, mask, rows, tid, keep=None, reuse=False):
        """Slots and y rows of the routed slots g .. g + n - 1, loads issued together.

        With `keep`, the first step (g == 0) leaves its rows there (words u * 4 + i) and the adds (`reuse`) read them."""
        slots = []
        loaded = []
        for u in cutlass.range_constexpr(n):
            left = mask
            for _ in cutlass.range_constexpr(g + u):
                left = left & (left - 1)
            slot = a._ptx_ctz(left) & 31
            slots.append(slot)
            if const_expr(keep is not None and g == 0 and reuse):
                loaded.append(tuple(keep[u * 4 + i] for i in range(4)))
                continue
            row = a._ptx_ldg_v4(
                ptrs[9]
                + cutlass.Int64(a._ptx_shfl_idx(rows, slot)) * (self.hidden * 2)
                + tid * 16
            )
            if const_expr(keep is not None and g == 0):
                for i in cutlass.range_constexpr(4):
                    keep[u * 4 + i] = row[i]
            loaded.append(row)
        return tuple(slots), tuple(loaded)

    @cute.jit
    def square_rows(self, ptrs, g, n, mask, rows, words, ring, tid, keep=None):
        slots, loaded = self.load_rows(ptrs, g, n, mask, rows, tid, keep)
        for u in cutlass.range_constexpr(n):
            part = self.sumsq(self.weighted_pairs(loaded[u], words))
            for o in cutlass.range_constexpr(5):
                part = a._ptx_fadd(part, a._ptx_shfl_xor_f32(part, 16 >> o))
            if (tid & 31) == 0:
                a._ptx_sts_f32(ring + _ring_store(slots[u], tid >> 5, self.ring_stride), part)

    @cute.jit
    def add_rows(self, ptrs, g, n, mask, rows, scales, words, tid, acc, keep=None):
        slots, loaded = self.load_rows(ptrs, g, n, mask, rows, tid, keep, True)
        for u in cutlass.range_constexpr(n):
            inv = _shfl_f32(scales[0], slots[u])
            weight = _shfl_f32(scales[1], slots[u])
            values = self.weighted_pairs(loaded[u], words)
            for i in cutlass.range_constexpr(8):
                product = a._ptx_fmul(a._ptx_fmul(values[i], inv), weight)
                acc[i] = a._ptx_fadd(acc[i], product)

    @cute.jit
    def inverse_norm(self, ring, slot):
        """Per lane, for its slot: rsqrt of the mean square, warp partials added in warp order."""
        total = cutlass.Float32(0.0)
        for chunk in cutlass.range_constexpr(_WARPS // 4):
            partials = _lds_v4_f32(
                ring + _ring_slot(slot % self.topk, self.ring_stride) + chunk * 16
            )
            for k in cutlass.range_constexpr(4):
                total = a._ptx_fadd(total, partials[k])
        return a._ptx_rsqrt_approx(
            a._ptx_fadd(a._ptx_fmul(total, 1.0 / self.hidden), self.eps)
        )


@dsl_user_op
def _lds_v4_f32(addr, *, loc=None, ip=None):
    st = _ptx_asm(
        _ptx_struct("f32", "f32", "f32", "f32"),
        [addr],
        "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,r,~{memory}",
        loc,
        ip,
    )
    return _ptx_ex(st, 4, T.f32, cutlass.Float32)


@dsl_user_op
def _f32_from_bits(bits, *, loc=None, ip=None):
    return cutlass.Float32(
        _ptx_asm(T.f32(), [bits], "mov.b32 $0, $1;", "=f,r", loc, ip, side=False)
    )


@dsl_user_op
def _shfl_f32(v, lane, *, loc=None, ip=None):
    return cutlass.Float32(
        _ptx_asm(
            T.f32(),
            [v, lane],
            "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=f,f,r",
            loc,
            ip,
        )
    )


@cache
def _combine_wave():
    """SGLANG_MUSE_C2_COMBINE_WAVE (read at prepare): combine blocks per SM, 0 = one block per token.

    Default 4: a persistent combine over the tokens (same per-token code, same bytes) keeps empty passes to one small
    wave; measured on an H200 at 16,384 tokens: 4.26 -> 4.00 ms for the whole C2 call."""
    return max(0, int(os.environ.get("SGLANG_MUSE_C2_COMBINE_WAVE", "4") or 0))


# Feature bits of SGLANG_MUSE_C2_B4 (default 7 = COMBINE | WIDTHS | GATHER: same bytes as mask 0, measured faster; 0 = the
# kernels of the previous C2, byte for byte).
B4_COMBINE = 1  # combine: padded and double-buffered norm ring, hoisted per-pass expert prefix
B4_WIDTHS = 2  # experts: tile widths n160, n192 and n224 between n128 and n256
B4_GATHER = 4  # gather: 16-byte reads (x must be 16-byte aligned), items = tile x group of 2 K steps
B4_PLAN = 8  # ranges/plan: software-pipelined token loads
B4_QUEUE = 16  # experts: late claim by the producer, 2-entry job queue in shared memory, publisher thread
B4_KEEP = 32  # combine: the y rows of the first step stay in registers from the squares to the adds


@cache
def _b4():
    """SGLANG_MUSE_C2_B4 (read at prepare): bit mask of the B4 switches above, 0 = none."""
    return int(os.environ.get("SGLANG_MUSE_C2_B4", "7") or 0)


def _compile(shape, eps, pdl, capacity, combine_wave=0, passes=None, b4=0):
    hidden, intermediate, experts, topk = shape
    kinds = (
        cutlass.Uint8,
        cutlass.Uint8,
        cutlass.Float32,
        cutlass.Float32,
        cutlass.BFloat16,
        cutlass.BFloat16,
        cutlass.Int32,
        cutlass.Float32,
        cutlass.BFloat16,
        cutlass.BFloat16,
        cutlass.BFloat16,
        cutlass.Int32,
        cutlass.Int32,
        cutlass.Int32,
        cutlass.Float32,
        cutlass.BFloat16,
    )
    aligns = (16, 16, 4, 4, 4, 16, 16, 4, 16, 16, 16, 16, 16, 16, 16, 16)
    tensors = tuple(
        cute.runtime.make_fake_compact_tensor(
            dtype, (cute.sym_int64(),), stride_order=(0,), assumed_align=align
        )
        for dtype, align in zip(kinds, aligns)
    )
    return cute.compile(
        PrefillWgs(hidden, intermediate, experts, topk, eps, pdl, capacity, combine_wave, passes, b4),
        *tensors,
        cutlass.Int32(1),
        cutlass.Int32(0),
        cutlass.Int32(1),
        cutlass.Float32(0.0),
        cutlass.Int32(0),
        cutlass.Int32(2),
        cuda.CUstream(0),
    )


def prepare(state, eps, properties, minimum):
    """Compile and reserve once, without owning or transforming any weight tensor."""
    geometry = state["geometry"]
    capacity = reservation(
        geometry,
        state["capacity"],
        sum(t.numel() * t.element_size() for t in state["buffers"]),
    )
    if 0 < minimum <= layout._lay_MMAX:
        logger.warning(
            "Grouped WGS prefill threshold must exceed %d; retaining sliced WGS",
            layout._lay_MMAX,
        )
        return None
    if (
        minimum <= 0
        or capacity < minimum
        or properties.shared_memory_per_block_optin < _smem(geometry.local_experts, _TABLES_Q if _b4() & B4_QUEUE else _TABLES)
    ):
        return None
    shape = (
        geometry.hidden,
        geometry.intermediate,
        geometry.local_experts,
        geometry.topk,
    )
    wave = _combine_wave()
    b4 = _b4()
    jit = a._compilation_cache()
    # Every pass, and the first pass alone (calls where `_one_pass` holds); `run` picks one per call.
    variants = {}
    for passes in dict.fromkeys((_passes(geometry.topk), 1)):
        key = ("wgs-prefill-v8", "sm_90a", shape, eps, state["use_pdl"], capacity) + ((("combine_wave", wave),) if wave else ()) + ((("passes", passes),) if passes != _passes(geometry.topk) else ()) + ((("b4", b4),) if b4 else ())
        if key not in jit:
            jit[key] = _compile(shape, eps, state["use_pdl"], capacity, wave, passes, b4)
        variants[passes] = jit[key]
    device = state["keep"][0].device
    workspace_key = device.index
    if workspace_key in _WORKSPACES:
        old_shape, old_capacity, _ = _WORKSPACES[workspace_key]
        if old_shape != shape or old_capacity != capacity:
            logger.warning(
                "Grouped WGS prefill reservation differs; retaining sliced WGS"
            )
            return None
    if workspace_key not in _WORKSPACES:
        rows = _tile_rows(geometry.local_experts, capacity)
        mid = torch.empty(
            (rows, geometry.intermediate),
            dtype=torch.bfloat16,
            device=device,
        )
        y = torch.empty(
            (_PASS_ROWS * capacity, geometry.hidden),
            dtype=torch.bfloat16,
            device=device,
        )
        meta = torch.empty(
            _meta_words(geometry.local_experts, capacity, geometry.topk),
            dtype=torch.int32,
            device=device,
        )
        routes = torch.empty(
            (geometry.local_experts, capacity), dtype=torch.int32, device=device
        )
        pos = torch.empty((capacity, geometry.topk), dtype=torch.int32, device=device)
        accum = torch.empty(
            (capacity, geometry.hidden), dtype=torch.float32, device=device
        )
        xt = torch.empty((rows, geometry.hidden), dtype=torch.bfloat16, device=device)
        _WORKSPACES[workspace_key] = (
            shape,
            capacity,
            (mid, y, meta, routes, pos, accum, xt),
        )
        logger.info(
            "Grouped WGS prefill: minimum=%d, capacity=%d, shared scratch=%d bytes",
            minimum,
            capacity,
            sum(
                t.numel() * t.element_size()
                for t in (mid, y, meta, routes, pos, accum, xt)
            ),
        )
    buffers = _WORKSPACES[workspace_key][2]
    prepared = dict(
        ready=True,
        b4=b4,
        compiled=variants[_passes(geometry.topk)],
        one_pass=variants[1],
        capacity=capacity,
        minimum=minimum,
        buffers=buffers,
        tail=tuple(a._tensor(t, 16) for t in buffers),
    )

    _STATES.setdefault(workspace_key, []).append(prepared)
    return prepared


def warm(state, norm):
    """Exercise all three widths, one and several passes, without a full prefill allocation."""
    geometry = state["geometry"]
    device = state["keep"][0].device
    tokens = min(state["prefill"]["capacity"], _WIDE + 1)
    x = torch.zeros((tokens, geometry.hidden), dtype=torch.bfloat16, device=device)
    ids = (
        torch.arange(tokens * geometry.topk, device=device)
        .remainder(geometry.local_experts)
        .add(geometry.local_start)
        .to(torch.int32)
        .view(tokens, geometry.topk)
    )
    weights = torch.full(
        (tokens, geometry.topk),
        1.0 / geometry.topk,
        dtype=torch.float32,
        device=device,
    )
    norm_weight, gain, add_gain = layout.norm_source(norm)
    if norm_weight is None:
        norm_weight = state["buffers"][-2]
    norm_arg = a._tensor(norm_weight.detach(), 4)
    stream = cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)
    out = state["buffers"][-1][:tokens]
    # Load-time smoke bypasses the threshold; request-time dispatch is unchanged.
    # The smallest budget, 2 * tokens, splits eight local slots into four passes. The default budget
    # runs each routing with every pass launched, then as `run` picks (one pass when it fits).
    for routing, budget, one_pass in (
        (0, 2 * tokens, None),
        (0, None, False),
        (0, None, None),
        (1, None, False),
        (1, None, None),
        (2, None, False),
        (2, None, None),
    ):
        if routing == 1:
            ids.fill_(geometry.local_start)
        elif routing == 2:
            ids.fill_(-1)
        run(state, norm_arg, x, ids, weights, out, gain, add_gain, stream, budget, one_pass)
    if _b4() & B4_WIDTHS:
        # One expert holding 129..224 rows: the n160, n192 and n224 tiles run here, not inside a graph capture.
        ids.fill_(geometry.local_start)
        for rows in (150, 190, 220):
            if rows <= tokens:
                run(state, norm_arg, x[:rows], ids[:rows], weights[:rows], out[:rows], gain, add_gain, stream, None, False)


def release(device_index):
    """Invalidate all leases before releasing the shared C reservation."""
    for prepared in _STATES.pop(device_index, []):
        prepared.clear()
        prepared["ready"] = False
    _WORKSPACES.pop(device_index, None)


def run(state, norm_arg, x, ids, weights, out, gain, add_gain, stream, budget=None, one_pass=None):
    """`one_pass`: None picks from the shapes; False launches every pass; True requires `_one_pass`.

    The choice depends only on host values (token count, budget, topk), so a captured graph replays it.
    """
    prefill = state["prefill"]
    if prefill.get("b4", 0) & B4_GATHER:
        # The gather reads x in 16-byte vectors.
        assert x.data_ptr() % 16 == 0, "B4_GATHER needs a 16-byte aligned x"
    rows = _PASS_ROWS * prefill["capacity"]
    if budget is None:
        budget = rows
    # Each pass then advances by two slots or more, and its rows fit mid and y.
    assert 2 * x.shape[0] <= budget <= rows
    fits = _one_pass(state["geometry"].topk, x.shape[0], budget)
    if one_pass is None:
        one_pass = fits
    assert fits or not one_pass
    prefill["one_pass" if one_pass else "compiled"](
        *state["head"],
        norm_arg,
        *(
            a._tensor(t, align)
            for t, align in ((x, 16), (ids, 16), (weights, 4), (out, 16))
        ),
        *prefill["tail"],
        cutlass.Int32(x.shape[0]),
        cutlass.Int32(state["geometry"].local_start),
        cutlass.Int32(state["grid"]),
        cutlass.Float32(gain),
        cutlass.Int32(add_gain),
        cutlass.Int32(budget),
        stream,
    )
