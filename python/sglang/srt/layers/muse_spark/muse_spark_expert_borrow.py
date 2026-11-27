"""Per-batch expert borrowing in Muse Spark's prefill SP path: every rank plans alike from all
routes; a receiver copies whole packed experts from the owner (CUDA IPC) for a second call."""

from __future__ import annotations

import ctypes
import logging
from typing import List, Tuple

import torch
import triton
import triton.language as tl

from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)

# Borrowed experts per receiving rank and moves per layer; planner simulations on recorded 16K
# prefill chunks: K=2 / 8 moves take the busiest-rank excess from 0.30 to 0.015 of the mean.
_SLOTS = 2
_MOVES = 8
# Row capacity of the borrowed GEMM call per rank (8-row padded routes).
_ROW_CAP = 8192
# A move also costs the receiver this many rows: the ~27 MiB weight copy (~75 us) in H200 T11 rows.
_PULL_ROWS = 512
_MIN_TOKENS = 8192


@triton.jit
def _plan_kernel(counts_ptr, dst_ptr, slot_ptr, cap, pull_rows,
                 RANKS: tl.constexpr, PER: tl.constexpr, SLOTS: tl.constexpr, MOVES: tl.constexpr):
    ranks = tl.arange(0, RANKS)
    cols = tl.arange(0, PER)
    r2 = ranks[:, None]
    j2 = cols[None, :]
    c = tl.load(counts_ptr + r2 * PER + j2)
    load = tl.sum(c, axis=1)
    used = tl.zeros([RANKS], tl.int32)
    rows = tl.zeros([RANKS], tl.int32)
    dst = tl.full([RANKS, PER], -1, tl.int32)
    slot = tl.full([RANKS, PER], -1, tl.int32)
    big = 1 << 30
    for _ in tl.static_range(MOVES):
        top = tl.max(load, 0)
        s = tl.argmax(load, 0)
        open_load = tl.where((used < SLOTS) & (ranks != s), load, big)
        d = tl.argmin(open_load, 0)
        low = tl.min(open_load, 0)
        rows_d = tl.sum(tl.where(ranks == d, rows, 0), 0)
        cs = tl.sum(tl.where(r2 == s, c, 0), axis=0)
        moved = tl.sum(tl.where((r2 == s) & (dst >= 0), 1, 0), axis=0)
        ok = (cs > 0) & (moved == 0) & (rows_d + cs + 7 <= cap) & (low < big)
        after = tl.where(ok, tl.maximum(top - cs, low + cs + pull_rows), big)
        jj = tl.argmin(after, 0)
        take = tl.min(after, 0) < top
        cj = tl.sum(tl.where(cols == jj, cs, 0), 0)
        load += tl.where(take & (ranks == s), -cj, 0) + tl.where(take & (ranks == d), cj + pull_rows, 0)
        hit = take & (r2 == s) & (j2 == jj)
        dst = tl.where(hit, d, dst)
        slot = tl.where(hit, tl.sum(tl.where(ranks == d, used, 0), 0), slot)
        used += tl.where(take & (ranks == d), 1, 0)
        rows += tl.where(take & (ranks == d), (cj + 7) // 8 * 8, 0)
    tl.store(dst_ptr + r2 * PER + j2, dst)
    tl.store(slot_ptr + r2 * PER + j2, slot)


@triton.jit
def _remap_kernel(ids_ptr, dst_ptr, slot_ptr, own_ptr, borrowed_ptr, n, rank, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    e = tl.load(ids_ptr + offs, mask=m, other=0)
    d = tl.load(dst_ptr + e, mask=m, other=-1)
    tl.store(own_ptr + offs, tl.where(d < 0, e, -1), mask=m)
    tl.store(borrowed_ptr + offs, tl.where(d == rank, tl.load(slot_ptr + e, mask=m, other=-1), -1), mask=m)


@triton.jit
def _pull_kernel(dst_ptr, slot_ptr, peer_ptr, w13_ptr, w2_ptr, g13_ptr, g2_ptr, rank, n13, n2,
                 E: tl.constexpr, PER: tl.constexpr, BLOCK: tl.constexpr):
    k = tl.program_id(0)
    b = tl.program_id(1)
    nb = tl.num_programs(1)
    ids = tl.arange(0, E)
    hit = (tl.load(dst_ptr + ids) == rank) & (tl.load(slot_ptr + ids) == k)
    found = tl.sum(hit.to(tl.int32), 0) > 0
    e = tl.max(tl.where(hit, ids, 0), 0)
    src = e // PER
    le = (e % PER).to(tl.int64)
    p13 = tl.load(peer_ptr + src * 4 + 0).to(tl.pointer_type(tl.int64))
    p2 = tl.load(peer_ptr + src * 4 + 1).to(tl.pointer_type(tl.int64))
    end13 = tl.where(found, n13, 0)
    end2 = tl.where(found, n2, 0)
    for off in range(b * BLOCK, end13, nb * BLOCK):
        o = off + tl.arange(0, BLOCK)
        v = tl.load(p13 + le * n13 + o, mask=o < n13)
        tl.store(w13_ptr + k * n13 + o, v, mask=o < n13)
    for off in range(b * BLOCK, end2, nb * BLOCK):
        o = off + tl.arange(0, BLOCK)
        v = tl.load(p2 + le * n2 + o, mask=o < n2)
        tl.store(w2_ptr + k * n2 + o, v, mask=o < n2)
    if found & (b == 0):
        g13 = tl.load(peer_ptr + src * 4 + 2).to(tl.pointer_type(tl.float32))
        g2 = tl.load(peer_ptr + src * 4 + 3).to(tl.pointer_type(tl.float32))
        tl.store(g13_ptr + k, tl.load(g13 + le))
        tl.store(g2_ptr + k, tl.load(g2 + le))


# A process may open each peer allocation once; layers share the small ones.
_OPENED: dict = {}


def _peer_pointers(tensors: List[torch.Tensor], group) -> List[List[int]]:
    from sglang.srt.distributed.device_communicators.cuda_wrapper import (
        CudaRTLibrary,
        cudaIpcMemHandle_t,
    )

    lib = CudaRTLibrary()
    cuda = ctypes.CDLL("libcuda.so.1")
    get_range = cuda.cuMemGetAddressRange_v2
    get_range.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_size_t), ctypes.c_uint64]
    local = []
    for t in tensors:
        base, size = ctypes.c_uint64(), ctypes.c_size_t()
        if get_range(ctypes.byref(base), ctypes.byref(size), t.data_ptr()) != 0:
            raise RuntimeError("cuMemGetAddressRange failed")
        handle = lib.cudaIpcGetMemHandle(ctypes.c_void_p(base.value))
        local.append((bytes(handle), t.data_ptr() - base.value))
    gathered = [None] * group.world_size
    torch.distributed.all_gather_object(gathered, local, group=group.cpu_group)
    out = []
    for r, items in enumerate(gathered):
        row = []
        for (handle, offset), t in zip(items, tensors):
            if r == group.rank_in_group:
                row.append(t.data_ptr())
                continue
            if handle not in _OPENED:
                h = cudaIpcMemHandle_t.from_buffer_copy(handle)
                _OPENED[handle] = lib.cudaIpcOpenMemHandle(h).value
            row.append(_OPENED[handle] + offset)
        out.append(row)
    return out


class MuseSparkExpertBorrow:
    def __init__(self, moe_layers: list) -> None:
        self.moe_layers = moe_layers
        self.peers = None

    def _open(self) -> None:
        # Weights are packed after post_load_weights; the first large extend (a graph warmup) opens peers.
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Muse Spark expert borrow must open its peers before graph capture")
        group = get_parallel().tp_group
        self.rank, self.world = group.rank_in_group, group.world_size
        moes = [m for m in self.moe_layers if m.experts.fused_w4a16_weights is not None]
        w0 = moes[0].experts.fused_w4a16_weights
        dev = w0.w13.device
        self.per_rank = w0.w13.shape[0]
        self.peers = {}
        for moe in moes:
            w = moe.experts.fused_w4a16_weights
            ptrs = _peer_pointers([w.w13, w.w2, w.w13_scale_2, w.w2_scale_2], group)
            self.peers[moe.layer_idx] = torch.tensor(ptrs, dtype=torch.int64, device=dev)
        self.w13 = torch.empty((_SLOTS, w0.w13.shape[1]), dtype=torch.uint8, device=dev)
        self.w2 = torch.empty((_SLOTS, w0.w2.shape[1]), dtype=torch.uint8, device=dev)
        self.g13 = torch.ones((_SLOTS,), dtype=torch.float32, device=dev)
        self.g2 = torch.ones((_SLOTS,), dtype=torch.float32, device=dev)
        self.counts = torch.zeros((self.world * self.per_rank,), dtype=torch.int32, device=dev)
        logger.info("Muse Spark expert borrow on %d MoE layers", len(self.peers))

    def applies(self, moe, num_tokens: int) -> bool:
        if num_tokens < _MIN_TOKENS:
            return False
        if self.peers is None:
            self._open()
        return moe.layer_idx in self.peers

    def plan(self, layer_idx: int, topk_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        from sglang.kernels.ops.moe.moe_route_counts import accumulate_route_counts

        self.counts.zero_()
        accumulate_route_counts(topk_ids, self.counts)
        dst = torch.empty_like(self.counts)
        slot = torch.empty_like(self.counts)
        _plan_kernel[(1,)](
            self.counts, dst, slot, _ROW_CAP, _PULL_ROWS,
            RANKS=self.world, PER=self.per_rank, SLOTS=_SLOTS, MOVES=_MOVES, num_warps=4,
        )
        _pull_kernel[(_SLOTS, 128)](
            dst, slot, self.peers[layer_idx], self.w13.view(torch.int64), self.w2.view(torch.int64),
            self.g13, self.g2, self.rank, self.w13.shape[1] // 8, self.w2.shape[1] // 8,
            E=self.counts.numel(), PER=self.per_rank, BLOCK=1024, num_warps=4,
        )
        return dst, slot

    def run(self, experts, hidden: torch.Tensor, topk_scores: torch.Tensor,
            topk_ids: torch.Tensor, plan: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import (
            fused_post_expert_norm_weighted_sum,
        )

        if experts._post_expert_norm is not experts.post_expert_norm:
            experts.set_post_expert_norm(experts.post_expert_norm)
        dst, slot = plan
        own = torch.empty_like(topk_ids)
        borrowed = torch.empty_like(topk_ids)
        n = topk_ids.numel()
        _remap_kernel[(triton.cdiv(n, 1024),)](topk_ids, dst, slot, own, borrowed, n, self.rank, BLOCK=1024)
        w = experts.fused_w4a16_weights
        rows1, slots1, ids1, rows2, slots2, ids2, buf = _grouped_two_calls(
            hidden, own, borrowed, w, self.w13, self.w2, self.g13, self.g2, self.per_rank
        )
        live2 = ids2 >= 0
        return fused_post_expert_norm_weighted_sum(
            buf,
            topk_scores,
            norm_weight=experts._post_expert_norm_weight,
            eps=experts._post_expert_norm_eps,
            weight_first=experts._post_expert_norm_weight_first,
            slot_expert_ids=torch.where(live2, ids2, ids1),
            slot_rows=torch.where(live2, slots2 + rows1, slots1),
        )


def _grouped_two_calls(hidden, own, borrowed, w, w13b, w2b, g13b, g2b, num_local):
    """muse_spark_w4a16_grouped_experts over own then borrowed routes, into one row buffer."""
    from sglang.kernels.ops.moe.moe_align_local_experts import moe_align_local_experts
    from sglang.kernels.ops.moe.muse_spark_w4a16_moe import (
        _GROUPED_TILE_ROWS,
        HIDDEN,
        _jit_muse_spark_w4a16_grouped_module,
    )

    top_k = own.shape[1]
    ids1, sorted1, blocks1, num1 = moe_align_local_experts(
        own, 8, expert_offset=w.local_expert_offset, num_local_experts=num_local
    )
    ids2, sorted2, blocks2, num2 = moe_align_local_experts(
        borrowed, 8, expert_offset=0, num_local_experts=_SLOTS
    )
    rows1 = 8 * blocks1.numel()
    rows2 = _ROW_CAP
    blocks2 = blocks2[: rows2 // 8]
    device = hidden.device
    buf = torch.empty(((rows1 + rows2) * HIDDEN,), dtype=torch.bfloat16, device=device)
    module = _jit_muse_spark_w4a16_grouped_module(w.scale_offset is not None)
    sc = -1 if w.scale_offset is None else w.scale_offset
    out = []
    for xt, rows, sorted_ids, blocks, num, nloc, (w13, g13, w2, g2) in (
        (buf[: rows1 * HIDDEN], rows1, sorted1, blocks1, num1, num_local,
         (w.w13, w.w13_scale_2, w.w2, w.w2_scale_2)),
        (buf[rows1 * HIDDEN:], rows2, sorted2, blocks2, num2, _SLOTS, (w13b, g13b, w2b, g2b)),
    ):
        inter = torch.empty_like(xt)
        tiles = torch.empty((4 * (2 + rows // _GROUPED_TILE_ROWS + nloc),), dtype=torch.int32, device=device)
        slot_rows = torch.empty((own.numel(),), dtype=torch.int32, device=device)
        module.gather(hidden, sorted_ids, blocks, num, xt, slot_rows, tiles, top_k, nloc)
        module.gemm(w13, g13, w.scale_lut, xt, inter, tiles, True, sc)
        module.gemm(w2, g2, w.scale_lut, inter, xt, tiles, False, sc)
        out.append(slot_rows.view(-1, top_k))
    return rows1, out[0], ids1, rows2, out[1], ids2, buf.view(-1, HIDDEN)


def init_expert_borrow(layers, sp_on: bool) -> None:
    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts

    moes = [l.mlp for l in layers if l.is_moe_layer and isinstance(l.mlp.experts, MuseSpark1xFp4Experts)]
    moes = [m for m in moes if m.experts.use_fused_w4a16]
    if moes and moes[0].expert_borrow is not None:
        return
    parallel = get_parallel()
    if not sp_on or not moes or parallel.moe_ep_size != parallel.tp_size:
        raise ValueError("--enable-muse-spark-expert-borrow needs --enable-muse-spark-prefill-sp, "
                         "EP equal to TP and --enable-muse-spark-fused-w4a16-moe in effect")
    borrow = MuseSparkExpertBorrow(moes)
    for moe in moes:
        moe.expert_borrow = borrow
