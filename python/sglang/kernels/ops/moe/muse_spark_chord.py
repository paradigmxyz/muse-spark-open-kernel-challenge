from __future__ import annotations

import logging

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import load_jit, make_cpp_args

logger = logging.getLogger(__name__)

TOP_K = 8
NUM_LOCAL_EXPERTS = 32
SIZE = 4096
_CONFIG = (128, 128, 128, 4, 1)
_DEFINES = ("CHUNKS=4", "PUNROLL=4")
_ROUTE_TILE = 512
_LOCAL = tl.constexpr(NUM_LOCAL_EXPERTS)
BALANCE_MOVES = 8
_COPY_ROWS = 768
_COMPACT = (32, 128, 4)
_PEER_COLUMNS = 2048
_COMBINE_COLUMNS = 1024
_GATHER_PROGRAMS = 264


def is_supported(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    props = torch.cuda.get_device_properties(device)
    return (props.major, props.minor) == (9, 0) and props.multi_processor_count == 132


_WGS_BUILD = {}


def _wgs_module(slots: int = 0):
    key, defines = f"module{slots}", _DEFINES + ((f"SLOTS={slots}",) if slots else ())
    if key not in _WGS_BUILD:
        try:
            args = make_cpp_args(*_CONFIG)
            _WGS_BUILD[key] = load_jit(
                "muse_spark_chord_gemm_wgs",
                *args,
                *(d.replace("=", "") for d in defines),
                cuda_files=["gemm/muse_spark_chord/chord_gemm.cuh"],
                cuda_wrappers=[
                    ("run", f"MuseSparkChordGemm<{args}>::run_wgs"),
                    ("run_silu", f"MuseSparkChordGemm<{args}>::run_wgs_silu"),
                    ("probe", f"MuseSparkChordGemm<{args}>::probe_wgs"),
                ],
                extra_dependencies=["cutlass"],
                extra_cuda_cflags=["-O3", "-ftz=false"] + [f"-DMUSE_CHORD_{d}" for d in defines],
            )
        except Exception as e:
            logger.warning("Muse Spark Chord WGS build failed; large batches keep the chunked WGS kernel: %s", e)
            _WGS_BUILD[key] = None
    return _WGS_BUILD[key]


def wgs_ready(device: torch.device) -> bool:
    if "ready" not in _WGS_BUILD:
        module = _wgs_module()
        try:
            if module is not None:
                module.probe(torch.empty(16, dtype=torch.uint8, device=device))
        except Exception as e:
            logger.warning("Muse Spark Chord WGS maps failed; large batches keep the chunked WGS kernel: %s", e)
            module = None
        _WGS_BUILD["ready"] = module is not None
    return _WGS_BUILD["ready"]


def warmup() -> None:
    _wgs_module()


@triton.jit
def _route_histogram(
    IDS, LOCAL, HIST, PAIRS, START, TILES, COUNT: tl.constexpr, B: tl.constexpr,
    PLAN=None, RANK=0, MOVES: tl.constexpr = 0,
):
    tile = tl.program_id(0)
    slots = tile * B + tl.arange(0, B)
    expert = tl.load(IDS + slots, slots < PAIRS, -1)
    ids = expert - START
    live = (slots < PAIRS) & (ids >= 0) & (ids < _LOCAL)
    for m in tl.static_range(MOVES):
        moved = (slots < PAIRS) & (expert == tl.load(PLAN + 4 * m)) & (tile >= tl.load(PLAN + 4 * m + 2))
        moved &= tile < tl.load(PLAN + 4 * m + 3)
        helper = tl.load(PLAN + 4 * m + 1) == RANK
        ids = tl.where(moved, _LOCAL, ids)
        live = tl.where(moved, helper, live)
    tl.store(LOCAL + slots, tl.where(live, ids, -1), slots < PAIRS)
    histogram = tl.histogram(ids, COUNT, mask=live)
    tl.store(HIST + tl.arange(0, COUNT) * TILES + tile, histogram)


@triton.jit
def _route_prefix(
    HIST,
    OFFSETS,
    COUNTS,
    ENDS,
    PADDED,
    TILES,
    COUNT: tl.constexpr,
    BT: tl.constexpr,
    BM: tl.constexpr,
):
    experts = tl.arange(0, COUNT)
    tiles = tl.arange(0, BT)
    histogram = tl.load(
        HIST + experts[:, None] * TILES + tiles[None, :], tiles[None, :] < TILES, 0
    )
    prefix = tl.cumsum(histogram, 1)
    counts = tl.sum(histogram, 1)
    padded = tl.cdiv(counts, BM) * BM
    ends = tl.cumsum(padded, 0)
    starts = ends - padded
    tl.store(
        OFFSETS + experts[:, None] * TILES + tiles[None, :],
        starts[:, None] + prefix - histogram,
        tiles[None, :] < TILES,
    )
    tl.store(COUNTS + experts, counts)
    tl.store(ENDS + experts, starts + counts)
    tl.store(PADDED, tl.sum(padded, 0))


@triton.jit
def _route_scatter(
    LOCAL,
    OFFSETS,
    COUNTS,
    ENDS,
    SORTED,
    EXPERTS,
    INVERSE,
    PAIRS,
    TILES,
    B: tl.constexpr,
    BM: tl.constexpr,
    MAXBLOCKS: tl.constexpr,
):
    tile = tl.program_id(0)
    expert = tl.program_id(1)
    slots = tile * B + tl.arange(0, B)
    ids = tl.load(LOCAL + slots, slots < PAIRS, -1)
    live = (slots < PAIRS) & (ids == expert)
    rank = tl.cumsum(live.to(tl.int32), 0) - 1
    base = tl.load(OFFSETS + expert * TILES + tile)
    tl.store(SORTED + base + rank, slots, live)
    tl.store(INVERSE + slots, base + rank, live)
    if tile == 0:
        count = tl.load(COUNTS + expert)
        start = tl.cdiv(tl.load(ENDS + expert - 1, expert > 0, 0), BM) * BM
        end = start + tl.cdiv(count, BM) * BM
        tail = start + count + tl.arange(0, BM)
        tl.store(SORTED + tail, PAIRS, tail < end)
        block = tl.arange(0, MAXBLOCKS)
        tl.store(EXPERTS + start // BM + block, expert, block < (end - start) // BM)


@triton.jit
def _expert_histogram(IDS, OUT, PAIRS, E: tl.constexpr, B: tl.constexpr):
    tile = tl.program_id(0)
    slots = tile * B + tl.arange(0, B)
    ids = tl.load(IDS + slots, slots < PAIRS, -1)
    tl.store(OUT + tile * E + tl.arange(0, E), tl.histogram(ids, E, mask=(ids >= 0) & (ids < E)))


@triton.jit
def _plan(
    HIST, TILES, PLAN, SCALES, REPLICA, RANK, E: tl.constexpr, RANKS: tl.constexpr, MOVES: tl.constexpr,
    COPY: tl.constexpr, BT: tl.constexpr, TP: tl.constexpr,
):
    e = tl.arange(0, E)
    counts = tl.zeros((E,), tl.int32)
    for t0 in range(0, TILES, BT):
        t = t0 + tl.arange(0, BT)
        counts += tl.sum(tl.load(HIST + t[:, None] * E + e[None, :], t[:, None] < TILES, 0), 0)
    r = tl.arange(0, RANKS)
    owner = e // (E // RANKS)
    mine = owner[None, :] == r[:, None]
    load = tl.sum(tl.where(mine, counts[None, :], 0), 1)
    end = tl.full((E,), 0, tl.int32) + TILES
    free = r >= 0
    k = tl.arange(0, TP)
    for m in tl.static_range(MOVES):
        heavy = tl.argmax(load, 0)
        light_load = tl.where(free & (r != heavy), load, 1 << 30)
        helper = tl.argmin(light_load, 0)
        left = tl.where(owner == heavy, counts, -1)
        expert = tl.argmax(left, 0)
        want = tl.minimum(tl.max(left, 0), (tl.max(load, 0) - tl.min(light_load, 0) - COPY) // 2)
        hi = tl.sum(tl.where(e == expert, end, 0), 0)
        tile = hi - 1 - k
        taken = tl.cumsum(tl.load(HIST + tile * E + expert, tile >= 0, 0), 0)
        n = tl.min(tl.where(taken >= want, k, TP), 0)
        rows = tl.sum(tl.where(k == n, taken, 0), 0)
        ok = (want >= COPY) & (n < TP)
        rows = tl.where(ok, rows, 0)
        load += tl.where(r == heavy, -rows, tl.where((r == helper) & ok, rows + COPY, 0))
        counts = tl.where(e == expert, counts - rows, counts)
        end = tl.where((e == expert) & ok, hi - 1 - n, end)
        free &= (r != helper) | ~ok
        tl.store(PLAN + 4 * m, tl.where(ok, expert, -1))
        tl.store(PLAN + 4 * m + 1, helper)
        tl.store(PLAN + 4 * m + 2, tl.where(ok, hi - 1 - n, hi))
        tl.store(PLAN + 4 * m + 3, hi)
        for j in tl.static_range(2):
            tl.store(REPLICA + j * (E // RANKS + 1) + E // RANKS, tl.load(SCALES + j * E + expert), ok & (helper == RANK))


@triton.jit
def _pull(PLAN, PEERS, SLOT, RANK, MOVES: tl.constexpr, W13: tl.constexpr, W2: tl.constexpr, B: tl.constexpr):
    src13 = tl.load(PEERS) * 0
    src2 = src13
    for m in tl.static_range(MOVES):
        expert = tl.load(PLAN + 4 * m)
        take = (expert >= 0) & (tl.load(PLAN + 4 * m + 1) == RANK)
        owner, local = expert // _LOCAL, (expert % _LOCAL).to(tl.int64)
        src13 = tl.where(take, tl.load(PEERS + 2 * owner, take, 0) + local * W13 * 8, src13)
        src2 = tl.where(take, tl.load(PEERS + 2 * owner + 1, take, 0) + local * W2 * 8, src2)
    if src13 != 0:
        p13 = src13.to(tl.pointer_type(tl.int64))
        p2 = src2.to(tl.pointer_type(tl.int64))
        for i in range(tl.program_id(0), W13 // B, tl.num_programs(0)):
            offs = i * B + tl.arange(0, B)
            tl.store(SLOT + offs, tl.load(p13 + offs))
        for i in range(tl.program_id(0), W2 // B, tl.num_programs(0)):
            offs = i * B + tl.arange(0, B)
            tl.store(SLOT + W13 + offs, tl.load(p2 + offs))


def pull(plan, peers, slot, rank, w13, w2):
    _pull[(32,)](plan, peers, slot.view(torch.int64), rank, BALANCE_MOVES, w13.numel() // 256, w2.numel() // 256,
                 4096, num_warps=8)


def _routes(topk_ids: torch.Tensor, start: int, block: int, plan=None):
    pairs = topk_ids.numel()
    device = topk_ids.device
    groups = NUM_LOCAL_EXPERTS + (plan is not None)
    width = triton.next_power_of_2(groups)
    capacity = pairs + groups * (block - 1)
    tiles = triton.cdiv(pairs, _ROUTE_TILE)
    local = torch.empty(pairs, device=device, dtype=torch.int32)
    histogram = torch.empty((width, tiles), device=device, dtype=torch.int32)
    offsets = torch.empty_like(histogram)
    inverse = torch.empty(pairs, device=device, dtype=torch.int32)
    counts = torch.empty(width, device=device, dtype=torch.int32)
    ends = torch.empty_like(counts)
    sorted_ids = torch.empty(capacity, device=device, dtype=torch.int32)
    experts = torch.empty(triton.cdiv(capacity, block), device=device, dtype=torch.int32)
    padded = torch.empty(1, device=device, dtype=torch.int32)
    moves = {} if plan is None else {"PLAN": plan, "RANK": start // NUM_LOCAL_EXPERTS, "MOVES": BALANCE_MOVES}
    _route_histogram[(tiles,)](
        topk_ids, local, histogram, pairs, start, tiles, width, _ROUTE_TILE, **moves,
        num_warps=4,
    )
    _route_prefix[(1,)](
        histogram, offsets, counts, ends, padded, tiles, width,
        triton.next_power_of_2(tiles), block, num_warps=8,
    )
    _route_scatter[(tiles, groups)](
        local, offsets, counts, ends, sorted_ids, experts, inverse, pairs, tiles,
        _ROUTE_TILE, block, triton.next_power_of_2(triton.cdiv(pairs, block)),
        num_warps=4,
    )
    return local, sorted_ids, padded, ends, inverse


@triton.jit
def _gather(
    X, SORTED, PADDED, OUT, CAP, K: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr
):
    total = tl.load(PADDED)
    for row_start in range(tl.program_id(0) * BR, total, tl.num_programs(0) * BR):
        rows = row_start + tl.arange(0, BR)
        cols = tl.program_id(1) * BC + tl.arange(0, BC)
        slots = tl.load(SORTED + rows, rows < total, CAP)
        val = tl.load(
            X + slots[:, None] // 8 * K + cols[None, :],
            (rows[:, None] < total) & (slots[:, None] < CAP) & (cols[None, :] < K),
            0.0,
        )
        tl.store(
            OUT + rows[:, None] * K + cols[None, :],
            val,
            (rows[:, None] < total) & (cols[None, :] < K),
        )


@triton.jit
def _peer_gather(
    PEERS, LOCAL, INVERSE, ENDS, OUT, T, SHARD, K: tl.constexpr, BC: tl.constexpr, BM: tl.constexpr,
):
    token = tl.program_id(0)
    cols = tl.program_id(1) * BC + tl.arange(0, BC)
    if token < T:
        slots = token * 8 + tl.arange(0, 8)
        if tl.max(tl.load(LOCAL + slots), 0) >= 0:
            src = tl.load(PEERS + token // SHARD).to(tl.pointer_type(tl.uint16))
            values = tl.load(src + (token % SHARD).to(tl.int64) * K + cols, cols < K)
            for k in tl.static_range(8):
                if tl.load(LOCAL + token * 8 + k) >= 0:
                    row = tl.load(INVERSE + token * 8 + k).to(tl.int64)
                    tl.store(OUT + row * K + cols, values, cols < K)
    else:
        end = tl.load(ENDS + (token - T) // (BM - 1))
        row = end + (token - T) % (BM - 1)
        if row < tl.cdiv(end, BM) * BM:
            tl.store(OUT + row.to(tl.int64) * K + cols, tl.zeros((BC,), tl.uint16), cols < K)


@triton.jit
def _finalize(
    Y,
    INVERSE,
    LOCAL,
    SCORES,
    WEIGHT,
    OUT,
    H: tl.constexpr,
    YS: tl.constexpr,
    EPS: tl.constexpr,
    BH: tl.constexpr,
    PEERS=None,
    RANK=0,
    SHARD=1,
    PUBLISH: tl.constexpr = False,
    FLAG_AT=0,
    PUSH: tl.constexpr = False,
):
    token = tl.program_id(0)
    dim = tl.arange(0, BH)
    weight = tl.load(WEIGHT + dim, dim < H, 0.0).to(tl.float32)
    acc = tl.zeros((BH,), tl.float32)
    for slot in tl.static_range(8):
        route = token * 8 + slot
        local = tl.load(LOCAL + route)
        if local >= 0:
            row = tl.load(INVERSE + route)
            y = tl.load(Y + row * YS + dim, dim < H, 0.0).to(tl.float32) * weight
            variance = tl.sum(y * y, 0) / H
            y = y * tl.rsqrt(variance + EPS)
            score = tl.load(SCORES + route).to(tl.float32)
            acc += y * score
    if PUBLISH:
        used = tl.max(tl.load(LOCAL + token * 8 + tl.arange(0, 8)), 0) >= 0
        owner, row = tl.load(PEERS + token // SHARD), RANK * SHARD + token % SHARD
        tl.store(owner.to(tl.pointer_type(tl.int8)) + FLAG_AT + row, used.to(tl.int8))
        if used:
            if PUSH:
                tl.store(owner.to(tl.pointer_type(OUT.dtype.element_ty)) + row.to(tl.int64) * H + dim, acc, dim < H)
            else:
                tl.store(OUT + token * H + dim, acc, dim < H)
    else:
        tl.store(OUT + token * H + dim, acc, dim < H)


@triton.jit
def _peer_combine(PEERS, FLAGS, OUT, T, SHARD, RANK, K: tl.constexpr, BC: tl.constexpr, RANKS: tl.constexpr):
    row = tl.program_id(0)
    token = RANK * SHARD + row
    cols = tl.program_id(1) * BC + tl.arange(0, BC)
    acc = tl.zeros((BC,), tl.float32)
    for s in tl.static_range(RANKS):
        read = tl.load(FLAGS + s * SHARD + row, token < T, 0) != 0
        src = tl.load(PEERS + s).to(tl.pointer_type(tl.bfloat16))
        acc += tl.load(src + token.to(tl.int64) * K + cols, (cols < K) & read, 0.0).to(tl.float32)
    tl.store(OUT + row.to(tl.int64) * K + cols, acc, cols < K)


def _own_rows(peer, step, first):
    step *= peer.storage.element_size()
    base = peer.storage.data_ptr() - first * step
    return torch.arange(base, base + peer.world * step, step, device=peer.storage.device)


def finalize(y, inverse, local, scores, norm_weight, norm_eps, out, peer=None):
    m, h = local.numel() // TOP_K, y.shape[1]
    args = (y, inverse, local, scores, norm_weight, out if peer is None else peer.storage, h, h, norm_eps,
            triton.next_power_of_2(h))
    if peer is None:
        _finalize[(m,)](*args, num_warps=8, num_stages=2)
        return out
    shard = -(-m // peer.world)
    rows = shard * peer.world if peer.push else m
    flag_at = rows * h * peer.storage.element_size()
    _finalize[(m,)](*args, peer.dst, peer.rank, shard, True, flag_at, peer.push, num_warps=8, num_stages=2)
    peer.handle.barrier(channel=0)
    result = y.new_empty((shard, h))
    flags = peer.storage.view(-1)[rows * h :].view(torch.int8)
    sources = _own_rows(peer, shard * h, peer.rank) if peer.push else peer.dst
    _peer_combine[(shard, triton.cdiv(h, _COMBINE_COLUMNS))](
        sources, flags, result, m, shard, peer.rank, h, _COMBINE_COLUMNS, peer.world, num_warps=4,
    )
    return result


def muse_spark_chord_experts_wgs(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w13_global_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_global_scale: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    local_expert_offset: int,
    balance=None,
    peer_input=None,
    peer_output=None,
) -> torch.Tensor:
    m, h = hidden_states.shape if peer_input is None else (peer_input[2], hidden_states.shape[1])
    i = SIZE
    assert m > 1024, "the GEMM's tile is for prefill-sized batches"
    block = _CONFIG[0]
    module, plan, w13r, w2r = None, None, w13, w2
    if balance is not None and (module := _wgs_module(1)) is not None:
        peers, scales, replica, slot = balance
        rank, experts = local_expert_offset // NUM_LOCAL_EXPERTS, scales.shape[1]
        tiles = triton.cdiv(topk_ids.numel(), _ROUTE_TILE)
        hist = torch.empty((tiles, experts), device=topk_ids.device, dtype=torch.int32)
        _expert_histogram[(tiles,)](topk_ids, hist, topk_ids.numel(), experts, _ROUTE_TILE, num_warps=4)
        plan = torch.empty(4 * BALANCE_MOVES, device=topk_ids.device, dtype=torch.int32)
        _plan[(1,)](hist, tiles, plan, scales, replica, rank, experts, peers.shape[0], BALANCE_MOVES,
                    _COPY_ROWS, 16, triton.next_power_of_2(tiles), num_warps=8)
        pull(plan, peers, slot, rank, w13, w2)
        w13r, w2r = slot[: w13.numel() // 32], slot[w13.numel() // 32 :]
        w13_global_scale, w2_global_scale = replica
    module = module or _wgs_module()
    local, sorted_ids, padded, ends, inverse = _routes(topk_ids, local_expert_offset, block, plan)
    rows = triton.cdiv(sorted_ids.numel(), block) * block
    dtype, device = hidden_states.dtype, hidden_states.device
    gathered = torch.empty((rows, h), device=device, dtype=dtype)
    br, bc, warps = _COMPACT
    if peer_input is not None:
        groups = NUM_LOCAL_EXPERTS + (plan is not None)
        _peer_gather[(m + groups * (block - 1), triton.cdiv(h, _PEER_COLUMNS))](
            peer_input[0], local, inverse, ends, gathered.view(torch.uint16), m, peer_input[1], h,
            _PEER_COLUMNS, block, num_warps=4,
        )
    else:
        _gather[(min(triton.cdiv(rows, br), _GATHER_PROGRAMS), triton.cdiv(h, bc))](
            hidden_states, sorted_ids, padded, gathered, m * TOP_K, h, br, bc,
            num_warps=warps,
        )
    mid = torch.empty((rows, i), device=device, dtype=dtype)
    module.run_silu(gathered, w13, w13r, w13_global_scale, mid, ends, rows, h)
    module.run(mid, w2, w2r, w2_global_scale, gathered, ends, rows, h, i, i, h)
    out = mid.view(-1)[: m * h].view(m, h)
    return finalize(gathered, inverse, local, topk_weights, norm_weight, norm_eps, out, peer_output)


_BF16_BLOCK = 16


def grouped_bf16_experts(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    local_expert_offset: int,
) -> torch.Tensor:
    from sglang.kernels.ops.activation.activation import silu_and_mul

    m, h = hidden_states.shape
    inter = w2.shape[2]
    pairs = topk_ids.numel()
    local, sorted_ids, padded, ends, inverse = _routes(topk_ids, local_expert_offset, _BF16_BLOCK)
    rows = sorted_ids.numel()
    device = hidden_states.device
    gathered = torch.empty((rows, h), device=device, dtype=hidden_states.dtype)
    br, bc, warps = _COMPACT
    _gather[(min(triton.cdiv(rows, br), _GATHER_PROGRAMS), triton.cdiv(h, bc))](
        hidden_states, sorted_ids, padded, gathered, pairs, h, br, bc, num_warps=warps,
    )
    offs = (ends[:NUM_LOCAL_EXPERTS] + _BF16_BLOCK - 1) // _BF16_BLOCK * _BF16_BLOCK
    gate_up = torch._grouped_mm(gathered, w13.transpose(1, 2), offs=offs)
    del gathered
    live = torch.where(torch.arange(rows, device=device, dtype=torch.int32) < padded, 0, -1).to(torch.int32)
    act = torch.empty((rows, inter), device=device, dtype=hidden_states.dtype)
    silu_and_mul(gate_up, act, live)
    del gate_up
    down = torch._grouped_mm(act, w2.transpose(1, 2), offs=offs)
    out = torch.empty((m, h), device=device, dtype=hidden_states.dtype)
    _finalize[(m,)](
        down, inverse, local, topk_weights, norm_weight, out, h, h, norm_eps,
        triton.next_power_of_2(h), num_warps=8, num_stages=2,
    )
    return out


__all__ = [
    "grouped_bf16_experts",
    "is_supported",
    "muse_spark_chord_experts_wgs",
    "warmup",
    "wgs_ready",
]
