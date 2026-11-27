import os
import weakref

import torch
import torch.distributed as dist
import triton
import triton.language as tl

_ALIGN = 256


@triton.jit
def _plan_kernel(counts_ptr, slot_ptr, plan_ptr, R: tl.constexpr, E: tl.constexpr, LOCAL: tl.constexpr, TILE: tl.constexpr, CAP: tl.constexpr,
    TILE_COST: tl.constexpr, PASS_COST: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_E: tl.constexpr):
    e = tl.arange(0, BLOCK_E)
    r = tl.arange(0, BLOCK_R)
    e_ok = e < E
    rows = tl.load(counts_ptr + e, mask=e_ok, other=0)
    owner = tl.load(slot_ptr + e, mask=e_ok, other=0) // LOCAL
    owned = (owner[None, :] == r[:, None]) & e_ok[None, :]
    load = tl.sum(tl.where(owned, (rows[None, :] + TILE - 1) // TILE, 0), axis=1) * TILE_COST
    load = tl.where(r < R, load, -1)
    free = r < R
    done = 0
    col = tl.arange(0, 4)
    for _ in tl.static_range(R - 1):
        busy = tl.argmax(load, axis=0)
        cand = tl.where(free & (r != busy), load, 2**30)
        thief = tl.argmin(cand, axis=0)
        expert = tl.argmax(tl.where((owner == busy) & e_ok, rows, -1), axis=0)
        left = tl.sum(tl.where(e == expert, rows, 0))
        gap = tl.sum(tl.where(r == busy, load, 0)) - tl.min(cand, axis=0)
        k = tl.minimum(tl.minimum(left // TILE, (gap - PASS_COST) // (2 * TILE_COST)), CAP)
        k = tl.where(done == 0, k, 0)
        done = tl.where(k < 1, 1, done)
        take = k > 0
        lo = left - k * TILE
        tl.store(plan_ptr + 3 * thief + col, tl.where(col == 0, expert, tl.where(col == 1, lo, left)), mask=col < tl.where(take, 3, 0))
        rows = tl.where((e == expert) & take, lo, rows)
        load = tl.where((r == busy) & take, load - k * TILE_COST, load)
        load = tl.where((r == thief) & take, load + k * TILE_COST + PASS_COST, load)
        free = free & ~((r == thief) & take)
@triton.jit
def _copy_bytes(src, dst, nbytes, pid, nprog, BLOCK: tl.constexpr):
    for start in range(pid * BLOCK, nbytes, nprog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        tl.store(dst + offs, tl.load(src + offs, mask=offs < nbytes), mask=offs < nbytes)
@triton.jit
def _pull_kernel(peers_ptr, plan_ptr, slot_ptr, scratch_ptr, rank, stride, LOCAL: tl.constexpr, off0, len0, dst0, off1, len1, dst1, off2, len2, dst2,
    off3, len3, dst3, off4, len4, dst4, off5, len5, dst5, BLOCK: tl.constexpr):
    expert = tl.load(plan_ptr + 3 * rank)
    if expert >= 0:
        slot = tl.load(slot_ptr + expert)
        src = peers_ptr + (slot // LOCAL).to(tl.int64) * stride
        i = (slot % LOCAL).to(tl.int64)
        pid, nprog = tl.program_id(0), tl.num_programs(0)
        _copy_bytes(src + off0 + i * len0, scratch_ptr + dst0, len0, pid, nprog, BLOCK)
        _copy_bytes(src + off1 + i * len1, scratch_ptr + dst1, len1, pid, nprog, BLOCK)
        _copy_bytes(src + off2 + i * len2, scratch_ptr + dst2, len2, pid, nprog, BLOCK)
        _copy_bytes(src + off3 + i * len3, scratch_ptr + dst3, len3, pid, nprog, BLOCK)
        _copy_bytes(src + off4 + i * len4, scratch_ptr + dst4, len4, pid, nprog, BLOCK)
        _copy_bytes(src + off5 + i * len5, scratch_ptr + dst5, len5, pid, nprog, BLOCK)
def plan_steals(counts, expert_slot, *, ranks, local, tile, cap):
    plan = torch.full((ranks, 3), -1, dtype=torch.int32, device=counts.device)
    _plan_kernel[(1,)](counts, expert_slot, plan, R=ranks, E=counts.numel(), LOCAL=local, TILE=tile, CAP=cap, TILE_COST=_TILE_COST,
        PASS_COST=_PASS_COST, BLOCK_R=triton.next_power_of_2(ranks), BLOCK_E=triton.next_power_of_2(counts.numel()))
    return plan
@triton.jit
def _hits(ids_ptr, plan_ptr, T, K: tl.constexpr, R: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_R: tl.constexpr):
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    k = tl.arange(0, BLOCK_K)
    r = tl.arange(0, BLOCK_R)
    ok = (t[:, None] < T) & (k[None, :] < K)
    ids = tl.load(ids_ptr + t[:, None] * K + k[None, :], mask=ok, other=-1)
    expert = tl.load(plan_ptr + 3 * r, mask=r < R, other=-1)
    return (ids[:, :, None] == expert[None, None, :]) & (expert >= 0)[None, None, :] & ok[:, :, None]
@triton.jit
def _count_kernel(ids_ptr, plan_ptr, counts_ptr, sorted_ptr, T, CAPACITY,
    K: tl.constexpr, R: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_R: tl.constexpr):
    pid = tl.program_id(0)
    hit = _hits(ids_ptr, plan_ptr, T, K, R, BLOCK_T, BLOCK_K, BLOCK_R)
    r = tl.arange(0, BLOCK_R)
    tl.store(counts_ptr + pid * BLOCK_R + r, tl.sum(tl.max(hit.to(tl.int32), axis=1), axis=0))
    share = tl.cdiv(CAPACITY, tl.num_programs(0))
    i = pid * share + tl.arange(0, BLOCK_T)
    for s in range(0, share, BLOCK_T):
        tl.store(sorted_ptr + i + s, T * K, mask=(i + s < CAPACITY) & (s + tl.arange(0, BLOCK_T) < share))
@triton.jit
def _split_kernel(ids_ptr, local_ptr, plan_ptr, counts_ptr, own_ptr, live_ptr, sorted_ptr, rows_ptr, T, rank,
    K: tl.constexpr, R: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_B: tl.constexpr):
    pid = tl.program_id(0)
    t = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    k = tl.arange(0, BLOCK_K)
    r = tl.arange(0, BLOCK_R)
    b = tl.arange(0, BLOCK_B)
    hit = _hits(ids_ptr, plan_ptr, T, K, R, BLOCK_T, BLOCK_K, BLOCK_R)
    before = tl.sum(tl.load(counts_ptr + b[:, None] * BLOCK_R + r[None, :], mask=(b < pid)[:, None], other=0), axis=0)
    tok = tl.max(hit.to(tl.int32), axis=1)
    pos = before[None, :] + tl.cumsum(tok, axis=0) - tok
    lo = tl.load(plan_ptr + 3 * r + 1, mask=r < R, other=0)
    hi = tl.load(plan_ptr + 3 * r + 2, mask=r < R, other=0)
    taken = (tok > 0) & (pos >= lo[None, :]) & (pos < hi[None, :])
    stolen = tl.max((hit & taken[:, None, :]).to(tl.int32), axis=2) > 0
    mine = tl.max((hit & (taken & (r == rank)[None, :])[:, None, :]).to(tl.int32), axis=2) > 0
    ok = (t[:, None] < T) & (k[None, :] < K)
    offs = t[:, None] * K + k[None, :]
    own = tl.where(stolen, -1, tl.load(local_ptr + offs, mask=ok, other=-1))
    tl.store(own_ptr + offs, own, mask=ok)
    tl.store(live_ptr + offs, tl.where(mine, 0, own), mask=ok)
    row = tl.sum(tl.where(r == rank, pos - lo, 0), axis=1)
    tl.store(sorted_ptr + row[:, None] + 0 * k[None, :], offs, mask=mine & ok)
    if pid == 0:
        mine_lo = tl.sum(tl.where(r == rank, lo, 0))
        mine_hi = tl.sum(tl.where(r == rank, hi, 0))
        tl.store(rows_ptr, tl.maximum(mine_hi - mine_lo, 0))


def split_routes(topk_ids, plan, local_ids, rank, capacity, block_t=128):
    tokens, topk = topk_ids.shape
    ranks = plan.shape[0]
    blocks = triton.cdiv(tokens, block_t)
    blk_r = triton.next_power_of_2(ranks)
    dev = topk_ids.device
    counts = torch.empty(blocks, blk_r, dtype=torch.int32, device=dev)
    own, live = torch.empty_like(local_ids), torch.empty_like(local_ids)
    sorted_ids = torch.empty(capacity, dtype=torch.int32, device=dev)
    rows = torch.empty(1, dtype=torch.int32, device=dev)
    const = dict(K=topk, R=ranks, BLOCK_T=block_t, BLOCK_K=triton.next_power_of_2(topk), BLOCK_R=blk_r)
    _count_kernel[(blocks,)](topk_ids, plan, counts, sorted_ids, tokens, capacity, **const)
    _split_kernel[(blocks,)](
        topk_ids, local_ids, plan, counts, own, live, sorted_ids, rows, tokens, rank, BLOCK_B=triton.next_power_of_2(blocks), **const
    )
    return own, live, sorted_ids, rows


class ExpertSteal:
    def __init__(self, peers, stride, segments, scratch, scratch_views, stream, rank, ranks, local, tile, cap):
        self.peers, self.stride, self.segments, self.stream = peers, stride, segments, stream
        self.scratch, self.scratch_views = scratch, scratch_views
        self.rank, self.ranks, self.local, self.tile, self.cap = rank, ranks, local, tile, cap
        self.blocks = torch.zeros(cap, dtype=torch.int32, device=scratch.device)
    def begin(self, topk_ids, local_ids, expert_slot, pull_after=None):
        bins = topk_ids.flatten().long() + 1
        counts = torch.zeros(expert_slot.numel() + 1, dtype=torch.int32, device=topk_ids.device)
        counts.scatter_add_(0, bins, torch.ones_like(bins, dtype=torch.int32))
        plan = plan_steals(counts[1:], expert_slot, ranks=self.ranks, local=self.local, tile=self.tile, cap=self.cap)
        own, live, sorted_ids, rows = split_routes(topk_ids, plan, local_ids, self.rank, self.cap * self.tile)
        self.stream.wait_stream(torch.cuda.current_stream())
        if pull_after is not None:
            self.stream.wait_stream(pull_after)
        with torch.cuda.stream(self.stream):
            _pull_kernel[(_PULL_PROGRAMS,)](self.peers, plan, expert_slot, self.scratch, self.rank, self.stride, self.local,
                *[x for seg in self.segments for x in seg], BLOCK=4096)
        self._plan = plan
        return own, live, (sorted_ids, self.blocks, rows)
    def finish(self):
        torch.cuda.current_stream().wait_stream(self.stream)
        self._plan = None

    def fill_replica(self, weights, replica_weights, owner, src_slot, dst_slot):
        from cuda.bindings import runtime as cudart
        stream = torch.cuda.current_stream().cuda_stream
        for weight, slots in zip(weights, replica_weights):
            nbytes = slots[dst_slot].nbytes
            (err,) = cudart.cudaMemcpyAsync(slots[dst_slot].data_ptr(), weight.data_ptr() + (owner - self.rank) * self.stride + src_slot * nbytes, nbytes,
                cudart.cudaMemcpyKind.cudaMemcpyDefault, stream)
            assert err == cudart.cudaError_t.cudaSuccess, err
_steals = weakref.WeakSet()
def peer_mapping(tensor):
    start = tensor.data_ptr()
    for steal in _steals:
        base = steal.span.base + steal.rank * steal.stride
        if base <= start and start + tensor.nbytes <= base + steal.stride:
            return steal.rank, steal.ranks, steal.stride, start - base
def replica_bytes():
    return sum(steal.replica_bytes for steal in _steals)
_TILE_COST, _PASS_COST = 4, 6
_PULL_PROGRAMS = 32
def replica_slots(even, held, num_layers):
    return [even or i * held // num_layers - (i - 1) * held // num_layers for i in range(num_layers)]
def setup_expert_steal(layers, group, tile, cap, replica_budget=0):
    from sglang.srt.utils.cuda_vmm_utils import (
        VmmReservation,
        _get_cuda_driver,
        align_up,
        check_drv,
        exchange_shareable_handles,
        get_device_granularity,
        import_peer_handle,
        make_device_allocation_prop,
        tensor_from_pointer
    )
    rank, ranks = dist.get_rank(group), dist.get_world_size(group)
    if ranks > torch.cuda.device_count():
        return
    device = torch.cuda.current_device()
    gran = get_device_granularity(device)
    prop = make_device_allocation_prop(device)
    weights0 = layers[0].placement_weights
    local = weights0[0].shape[0]
    expert_bytes = [w.numel() * w.element_size() // local for w in weights0]
    replicas = replica_budget // (len(layers) * sum(expert_bytes))
    layer_replicas = replica_slots(replicas, replica_budget // sum(expert_bytes), len(layers))
    def layout(slots, end=gran):
        offs, size = [], 0
        for n in expert_bytes:
            offs.append(size)
            size = align_up(size + n * slots, _ALIGN)
        return offs, align_up(size, end)
    scratch_offs, scratch_size = layout(1, _ALIGN)
    scratch = torch.empty(scratch_size, dtype=torch.uint8, device=device)
    scratch_views = [
        scratch[o : o + n].view(w.dtype).view((1,) + tuple(w.shape[1:]))
        for o, n, w in zip(scratch_offs, expert_bytes, weights0)
    ]
    stream = torch.cuda.Stream()
    spans, handles = [], []
    for layer, replicas in zip(layers, layer_replicas):
        offs, stride = layout(local + replicas)
        span = VmmReservation(stride * ranks, prop, device, alignment=gran)
        handles.append(int(span.map(rank * stride, stride, retain_handle=True)))
        base = span.base + rank * stride
        slots = []
        for w, o, n in zip(layer.placement_weights, offs, expert_bytes):
            view = tensor_from_pointer(
                base + o, n * (local + replicas), shape=(local + replicas, *w.shape[1:]), dtype=w.dtype, device_id=device
            )
            view[:local].copy_(w)
            w.data = view[:local]
            slots.append(view)
        if replicas:
            layer.replica_weights = slots
            expert_map = layer._expert_map[:-1]
            layer.replica_pick = (
                torch.full((ranks, replicas, 2), -1, dtype=torch.int32, device=view.device),
                torch.stack([expert_map, torch.arange(len(expert_map), dtype=torch.int32, device=expert_map.device)]),
            )
        torch.cuda.empty_cache()
        spans.append(span)

    use_fabric, peer_handles = exchange_shareable_handles(handles, group, rank, ranks)
    for i, (layer, span) in enumerate(zip(layers, spans)):
        offs, stride = layout(local + layer_replicas[i])
        for peer in range(ranks):
            if peer == rank:
                continue
            handle = peer_handles[(peer, i)]
            imported = import_peer_handle(
                handle if use_fabric else None, None if use_fabric else handle,
                use_fabric=use_fabric, peer_rank=peer
            )
            span.map_existing(peer * stride, stride, int(imported))
            check_drv(_get_cuda_driver().cuMemRelease(imported), "cuMemRelease(peer)")
        peers = tensor_from_pointer(span.base, stride * ranks, device_id=device)
        layer.expert_steal = ExpertSteal(peers, stride, list(zip(offs, expert_bytes, scratch_offs)),
            scratch, scratch_views, stream, rank, ranks, local, tile, cap)
        layer.expert_steal.span = span
        layer.expert_steal.replica_bytes = stride - layout(local)[1]
        _steals.add(layer.expert_steal)
    if not use_fabric:
        for fd in peer_handles.values():
            os.close(fd)
    dist.barrier(group=group)
