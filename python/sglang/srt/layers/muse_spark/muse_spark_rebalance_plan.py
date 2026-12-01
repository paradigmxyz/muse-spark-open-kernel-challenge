import torch
import triton
import triton.language as tl

EXPERTS = 256
LOCAL = 32
RANKS = 8
PAIRS = 4
TOP_K = 8
TILE = 1024
N_EXPERTS = tl.constexpr(EXPERTS)
N_LOCAL = tl.constexpr(LOCAL)
N_RANKS = tl.constexpr(RANKS)
N_PAIRS = tl.constexpr(PAIRS)


@triton.jit(do_not_specialize=["N"])
def histogram_tiles(Ids, Tiles, N, B: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * B + tl.arange(0, B)
    ids = tl.load(Ids + i, i < N, other=-1)
    counts = tl.histogram(ids, N_EXPERTS)
    tl.store(Tiles + pid * N_EXPERTS + tl.arange(0, N_EXPERTS), counts)


@triton.jit(do_not_specialize=["TilesN"])
def reduce_histogram(Tiles, Counts, TilesN, BT: tl.constexpr):
    tile = tl.arange(0, BT)
    expert = tl.program_id(0) * 16 + tl.arange(0, 16)
    counts = tl.load(
        Tiles + tile[:, None] * N_EXPERTS + expert[None, :],
        tile[:, None] < TilesN,
        other=0,
    )
    tl.store(Counts + expert, tl.sum(counts, 0))


@triton.jit(do_not_specialize=["TailBase"])
def decide(
    Counts,
    Loads,
    Donors,
    Receivers,
    Hot,
    Take,
    Moved,
    Export,
    Roles,
    Rank: tl.constexpr,
    E: tl.constexpr,
    Cap: tl.constexpr,
    TailBase,
    Floor: tl.constexpr,
    Fixed: tl.constexpr,
):
    ranks = tl.arange(0, N_RANKS)
    local = tl.arange(0, N_LOCAL)
    all_counts = tl.load(Counts + ranks[:, None] * N_LOCAL + local[None, :])
    load = tl.sum(all_counts, 1)
    ordered = (
        N_RANKS
        - 1
        - tl.sort(load * N_RANKS + (N_RANKS - 1 - ranks), descending=True) % N_RANKS
    )
    pair = tl.arange(0, N_PAIRS)
    donor = tl.gather(ordered, pair, 0)
    recv = tl.gather(ordered, N_RANKS - 1 - pair, 0)
    donor_load = tl.gather(load, donor, 0)
    gap = donor_load - tl.gather(load, recv, 0)
    donor_counts = tl.load(Counts + donor[:, None] * N_LOCAL + local[None, :])
    encoded = tl.sort(
        donor_counts * N_LOCAL + (N_LOCAL - 1 - local[None, :]), descending=True
    )
    slot = tl.arange(0, E)
    lead = tl.gather(encoded, tl.broadcast_to(slot[None, :], (N_PAIRS, E)), 1)
    hot = N_LOCAL - 1 - lead % N_LOCAL
    hot_count = lead // N_LOCAL
    # TP8 slope (154 + 154 + 31) / 154; component times are ns/pair.
    # Fixed and Floor are empirical.
    want = (gap - Fixed * E) * 100 // 220
    amount = tl.minimum(tl.minimum(want, tl.sum(hot_count, 1)), Cap)
    amount = tl.where((amount >= Floor) & (donor_load - amount <= TailBase), amount, 0)
    preceding = tl.cumsum(hot_count, 1) - hot_count
    take = tl.minimum(tl.maximum(amount[:, None] - preceding, 0), hot_count)
    moved = tl.sum(take, 1)
    giving, receiving = donor == Rank, recv == Rank
    tl.store(Loads + ranks, load)
    tl.store(Donors + pair, donor)
    tl.store(Receivers + pair, recv)
    tl.store(Hot + pair[:, None] * E + slot[None, :], hot)
    tl.store(Take + pair[:, None] * E + slot[None, :], take)
    tl.store(Moved + pair, moved)
    tl.store(Export + slot, tl.sum(tl.where(giving[:, None], hot, 0), 0))
    tl.store(Roles + 0, tl.sum(tl.where(receiving, donor + 1, 0), 0) - 1)
    tl.store(Roles + 1, tl.sum(tl.where(receiving, moved, 0), 0))
    tl.store(Roles + 2, tl.sum(tl.where(giving, recv + 1, 0), 0) - 1)
    tl.store(Roles + 3, tl.sum(tl.where(giving, moved, 0), 0))


@triton.jit(do_not_specialize=["TilesN"])
def prefix_tiles(Tiles, Donors, Hot, Prefix, TilesN, BT: tl.constexpr, E: tl.constexpr):
    slot = tl.program_id(0)
    tile = tl.arange(0, BT)
    expert = tl.load(Donors + slot // E).to(tl.int32) * N_LOCAL + tl.load(
        Hot + slot
    ).to(tl.int32)
    counts = tl.load(Tiles + tile * N_EXPERTS + expert, tile < TilesN, other=0)
    tl.store(
        Prefix + slot * TilesN + tile, tl.cumsum(counts, 0) - counts, tile < TilesN
    )


@triton.jit(do_not_specialize=["N", "TilesN"])
def materialize_rows(
    Ids,
    Donors,
    Receivers,
    Hot,
    Take,
    Prefix,
    Owner,
    Helper,
    Return,
    N,
    B: tl.constexpr,
    TilesN,
    Rank: tl.constexpr,
    E: tl.constexpr,
):
    pid = tl.program_id(0)
    i = pid * B + tl.arange(0, B)
    ids = tl.load(Ids + i, i < N, other=-1)
    owner = ids
    helper = tl.full((B,), -1, tl.int32)
    returned = tl.full((B,), -1, tl.int32)
    for slot in tl.static_range(N_PAIRS * E):
        first = tl.load(Prefix + slot * TilesN + pid)
        take = tl.load(Take + slot).to(tl.int32)
        if first < take:
            donor = tl.load(Donors + slot // E).to(tl.int32)
            recv = tl.load(Receivers + slot // E).to(tl.int32)
            hot = tl.load(Hot + slot).to(tl.int32)
            hit = ids == donor * N_LOCAL + hot
            order = tl.cumsum(hit.to(tl.int32), 0) + first - 1
            moved = hit & (order < take)
            owner = tl.where(moved, -1, owner)
            helper = tl.where(moved & (recv == Rank), slot % E, helper)
            earlier = 0
            if slot % E:
                earlier = tl.load(Take + slot - 1).to(tl.int32)
            returned = tl.where(moved & (donor == Rank), order + earlier, returned)
    tl.store(Owner + i, owner, i < N)
    tl.store(Helper + i, helper, i < N)
    tl.store(Return + i, returned, i < N)


def plan_moves(ids, rank, *, cap=8192, per_donor=1, floor=512, fixed=860):
    rows = ids.shape[0]
    n = rows * TOP_K
    tiles_n = triton.cdiv(n, TILE)
    bt = triton.next_power_of_2(tiles_n)
    tail_base = n - cap
    two = (PAIRS, per_donor)
    device = ids.device
    tiles = torch.empty((tiles_n, EXPERTS), device=device, dtype=torch.int32)
    counts = torch.empty(EXPERTS, device=device, dtype=torch.int32)
    prefix = torch.empty((PAIRS * per_donor, tiles_n), device=device, dtype=torch.int32)
    alloc = {
        "loads": RANKS,
        "donors": PAIRS,
        "receivers": PAIRS,
        "hot_local": two,
        "take": two,
        "moved": PAIRS,
        "export": per_donor,
    }
    plan = {
        key: torch.empty(shape, device=device, dtype=torch.int64)
        for key, shape in alloc.items()
    }
    roles = torch.empty(4, device=device, dtype=torch.int32)
    owner, helper, returned = torch.empty(
        (3, n), device=device, dtype=torch.int32
    ).unbind()
    histogram_tiles[(tiles_n,)](ids, tiles, n, TILE)
    reduce_histogram[(EXPERTS // 16,)](tiles, counts, tiles_n, bt)
    decide[(1,)](
        counts, *plan.values(), roles, rank, per_donor, cap, tail_base, floor, fixed
    )
    prefix_tiles[(PAIRS * per_donor,)](
        tiles, plan["donors"], plan["hot_local"], prefix, tiles_n, bt, per_donor
    )
    materialize_rows[(tiles_n,)](
        ids,
        plan["donors"],
        plan["receivers"],
        plan["hot_local"],
        plan["take"],
        prefix,
        owner,
        helper,
        returned,
        n,
        TILE,
        tiles_n,
        rank,
        per_donor,
    )
    plan.update(
        owner_ids=owner.view(rows, TOP_K),
        helper_ids=helper.view(rows, TOP_K),
        donor_rows=returned,
        roles=roles,
        tail_base=tail_base,
    )
    return plan
