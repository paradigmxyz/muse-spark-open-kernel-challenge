from functools import partial

import torch

from sglang.srt.layers.muse_spark.hopper import (
    PG64_MAX_T,
    PG_NARROW_MAX_T,
    cuda_ext,
    sp_tp_ce,
)
from sglang.srt.layers.muse_spark.hopper.cuda_ext import (
    pg_ext,
    pg_narrow64_ext,
    pg_narrow_ext,
)
from sglang.srt.utils.common import cdiv

# Muse Spark's MoE (config: moe_hidden_size 4096, top-8 of 256 routed experts). pg.cuh
# compiles the same hidden size (NKT 64 x BK 64): change both together.
_BLOCK_M = 256
HIDDEN = 4096
TOP_K = 8
REP_EXPERTS = 256
LOCAL_SLOTS = 64
_B3 = (
    ((6, 7, 8, 15), (22, 23, 24, 31)),
    ((28, 29, 30, 5), (12, 13, 14, 21)),
    ((25, 26, 27, 2), (9, 10, 11, 18)),
    ((4, 0, 1, 3), (20, 16, 17, 19)),
)
_SERVING_KEY = "muse_spark_hopper.pg_moe.phase"


def _phase_buffers():
    from sglang.srt.runtime_context import get_resources

    return get_resources().buffers


def serve() -> None:
    _phase_buffers()[_SERVING_KEY] = "serving"


def fitted() -> bool:
    return (
        _phase_buffers().get(_SERVING_KEY) == "serving"
        and not torch.cuda.is_current_stream_capturing()
    )


def round_blocks(n_local: int) -> int:
    from sglang.srt.layers.muse_spark.hopper.sp import hopper_sp

    t = hopper_sp().chunk_tokens
    return t and (t * TOP_K + n_local * (_BLOCK_M - 1) + _BLOCK_M - 1) // _BLOCK_M


def room() -> int:
    from sglang.srt.model_executor.runner_utils import pool

    return max(0, pool.graph_pool_borrow_largest_run() - (64 << 20))


def workspace(make, nbytes: int, small):
    if not fitted():
        return make()
    from sglang.srt.model_executor.runner_utils import pool

    if pool.graph_pool_borrow_can_fit(nbytes):
        for _ in range(2):
            try:
                with pool.borrow_graph_pool("MoE workspace"):
                    return make()
            except torch.OutOfMemoryError:
                pass
            torch.cuda.synchronize()
        torch.cuda.empty_cache()
    return small()


def _sub_live(lv, n, s, j, k):
    ent = lv[1 : n + 1]
    # live[0]: block count; entries: block (bits 0-19) | item width in rows << 20 (pg.cuh).
    pm = ent & 0xFFFFF
    on = (torch.arange(n, device=lv.device) < lv[0]) & (pm >= s) & (pm < s + j)
    at = on.cumsum(0, dtype=torch.int32)
    sub = torch.zeros(k + 6, dtype=torch.int32, device=lv.device)
    sub.scatter_(0, torch.where(on, at, k + 5).long(), ent - s)
    sub[0] = at[-1]
    return sub[: j + 1]


def pack_wsf(w_u8, sf_u8, gated: bool):
    E, R, KB = w_u8.shape
    dev = w_u8.device
    NWT, NKT = R // 128, (2 * KB) // 64
    tid = torch.arange(256, device=dev)
    wg, lw, g, t = tid >> 7, (tid >> 5) & 3, (tid & 31) >> 2, tid & 3
    if gated:
        r0 = wg * 32 + 8 * lw + g
        r1, fm = R // 2 + r0, 64
    else:
        r0 = wg * 64 + 16 * lw + g
        r1, fm = r0 + 8, 128
    kb = (
        torch.arange(NKT, device=dev).view(NKT, 1, 1) * 64
        + torch.arange(4, device=dev).view(1, 1, 4) * 16
        + 2 * t.view(1, 256, 1)
    )
    wt = torch.arange(NWT, device=dev)
    rows = (
        torch.stack([r0, r1], -1).repeat(1, 4)[None, None, :, None, :]
        + wt.view(NWT, 1, 1, 1, 1) * fm
    ).expand(NWT, NKT, 256, 4, 8)
    ks = (kb.unsqueeze(-1) + torch.tensor([0, 0, 8, 8, 1, 1, 9, 9], device=dev))[
        None
    ].expand_as(rows)
    bidx = (rows.long() * KB + (ks >> 1)).reshape(-1, 8)
    shift = ((ks & 1) * 4).to(torch.uint8).reshape(-1, 8)
    wm = torch.empty((E, NWT, NKT, 256, 16), dtype=torch.uint8, device=dev)
    for e in range(E):
        nib = (w_u8[e].reshape(-1)[bidx] >> shift) & 0xF
        u32 = torch.zeros(bidx.shape[0], dtype=torch.int32, device=dev)
        # _B3's bit positions let pg.cuh's dq3 expand a u32 into 8 bf16 values by shift and mask.
        for s in range(8):
            c = nib[:, s].to(torch.int32)
            for i, pos in enumerate(_B3[s & 3][s >> 2]):
                u32 |= ((c >> i) & 1) << pos
        wm[e] = u32.view(torch.uint8).view(NWT, NKT, 256, 16)
    del bidx, shift
    pair_r = torch.stack([r0[::4], r1[::4]], -1)[None] + wt[:, None, None] * fm
    sfp = (
        sf_u8[:, pair_r.reshape(-1), :]
        .view(E, NWT, 64, 2, NKT, 4)
        .permute(0, 1, 4, 2, 5, 3)
        .reshape(E, NWT, NKT, 512)
    )
    return torch.cat([wm.view(E, NWT, NKT, 4096), sfp], dim=-1).contiguous()


def block_m(num_tokens: int) -> int:
    if num_tokens <= PG_NARROW_MAX_T:
        return 64 if num_tokens <= PG64_MAX_T else 128
    return _BLOCK_M


def _ext(bm: int):
    return (
        pg_ext()
        if bm == _BLOCK_M
        else pg_narrow_ext()
        if bm == 128
        else pg_narrow64_ext()
    )


def rep_table(home_rank, local_slot, rep_order=None, rep_rank=None):
    if isinstance(home_rank, dict):
        p, ids = home_rank, local_slot
        home_rank = p["home"]
        local_slot = [-1] * len(home_rank)
        for i, e in enumerate(ids):
            local_slot[e] = i
        if rep_order is None:
            rep_order, rep_rank = p["order"], p["rank"]
    if not len(home_rank) == len(local_slot) == REP_EXPERTS:
        raise ValueError(f"replica table: {len(home_rank)} != {REP_EXPERTS}")
    # pg.cuh reads an entry as: bits 0-7 local slot (255: none), 8-10 home rank,
    # 11 replicated, 12-14 the replica's rank. The replica order follows the 256 entries.
    tab = [(255 if s < 0 else s) | (h << 8) for s, h in zip(local_slot, home_rank)]
    for e, r in zip(rep_order, rep_rank):
        tab[e] |= (1 << 11) | (r << 12)
    return torch.tensor(tab + list(rep_order), dtype=torch.int32)


def align_routes(topk_ids, tab, rank, expert_map, n_local, cap=0, ordered=False):
    T, numel, dev = topk_ids.shape[0], topk_ids.numel(), topk_ids.device
    n_rep = 0 if tab is None else tab.numel() - REP_EXPERTS
    if n_rep < 0 or n_rep > 64:
        raise ValueError(f"pg align supports 0..64 replicas, got {n_rep}")
    sb = 64
    # 11,264 = pg_plan's 44 KiB of shared memory / 4 B a count (pg.cuh align): sb doubles till n_rep x blocks fit.
    while n_rep * cdiv(T, sb) > 11264:
        sb *= 2
    nblocks = (numel + n_local * (_BLOCK_M - 1) + _BLOCK_M - 1) // _BLOCK_M
    e = partial(torch.empty, dtype=torch.int32, device=dev)
    cap = cap if 0 < cap < nblocks else 0
    # Four extra int32s back each live view. After the active entries, pg_plan zeros
    # a work counter and a CTA completion counter for each GEMM (gate/up and down).
    if cap:
        live = e(cdiv(nblocks, cap) * (cap + 5))
    else:
        live = e(nblocks + 5)[: nblocks + 1]
    out = e(T, TOP_K), e(nblocks * _BLOCK_M), e(nblocks), live
    # Multi-round timing-weighted splits require M1RS (ordered home-rank slot sums);
    # single-round passes and other reductions use route counts for fixed rounding.
    w = sp_tp_ce.speeds() if cap and ordered else None
    pg_ext().align(
        topk_ids,
        e(0) if tab is None else tab,
        e(0) if expert_map is None else expert_map,
        torch.zeros((REP_EXPERTS,), dtype=torch.int32, device=dev),
        e(max(1, n_rep * cdiv(T, sb))),
        e(3 * REP_EXPERTS),
        e(n_local),
        *out,
        e(0) if w is None else w,
        rank,
        sb,
        n_local,
        n_local if expert_map is None else expert_map.shape[0],
        cap,
    )
    return out


def _run_experts(
    ext,
    xg,
    sids,
    bexp,
    live,
    n,
    bm,
    pdl,
    rs,
    wsf13,
    gs13,
    wsf2,
    gs2,
    inter=None,
    y=None,
):
    if inter is None:
        inter = torch.empty(xg.shape, dtype=torch.bfloat16, device=xg.device)
    ext.gg1(xg, wsf13, gs13, inter, bexp, live, n, pdl)
    if y is None:
        y = torch.empty(
            (n if rs is None else 1, HIDDEN), dtype=torch.bfloat16, device=xg.device
        )
    down_ext = ext if rs is None else cuda_ext.pg_rs_ext(bm != _BLOCK_M)
    m1 = (0, 0, 0) if rs is None else rs
    down_ext.gg2(inter, wsf2, gs2, y, sids, bexp, live, n, pdl, *m1)
    return y


def grouped_pg(
    x,
    sorted_ids,
    block_experts,
    live,
    *,
    wsf13,
    gs13,
    wsf2,
    gs2,
    bm=_BLOCK_M,
    rs=None,
    cap=0,
):
    numel, nb = x.shape[0] * TOP_K, block_experts.shape[0]
    cap = cap if 0 < cap < nb else nb
    blk, ext, w = bm * HIDDEN, _ext(bm), (wsf13, gs13, wsf2, gs2)

    def allocate_buffers(num_blocks):
        return [x.new_empty(num_blocks * blk) for _ in range(2)]

    xg_t, inter = workspace(
        lambda: allocate_buffers(cap),
        4 * cap * blk,
        lambda: allocate_buffers(min(cap, 64)),
    )
    k, y = xg_t.numel() // blk, None
    for lo in range(0, nb, cap):
        n = min(cap, nb - lo)
        at = lo // cap * (cap + 5)
        lv = live[at : at + n + 1] if cap < nb else live
        sid, be = sorted_ids[lo * bm :], block_experts[lo : lo + n]
        if k < n:
            sp_tp_ce.join_rows_gather()
            for i in range(0, n, k):
                j, si = min(k, n - i), sid[i * bm :]
                sl = _sub_live(lv, n, i, j, k)
                ext.gather(x, xg_t, si, sl, numel, 0, 1, 0, 1)
                m1 = rs if rs is None or i + j == n else (rs[0], 0, rs[2])
                y = _run_experts(
                    ext, xg_t, si, be[i : i + j], sl, numel, bm, 1, m1, *w, inter, y
                )
            continue
        if lo:
            ext.gather(x, xg_t, sid, lv, numel, 0, 1, 0, 1)
        else:
            s, b = sp_tp_ce.rows_half()
            if b:
                ext.gather(x, xg_t, sid, lv, numel, 0, s, 0, b)
            sp_tp_ce.join_rows_gather()
            ext.gather(x, xg_t, sid, lv, numel, 0, s, b, s)
        y = _run_experts(
            ext, xg_t, sid, be, lv, numel, bm, 1, rs, wsf13, gs13, wsf2, gs2, inter, y
        )
    return y


def route_ids(ids, expert_map, rep, nl, bm, pdl=0, x=None, w=None, eps=0.0, xg=None):
    numel, dev = ids.numel(), ids.device
    nb = nl + (numel + bm - 1) // bm
    e = partial(torch.empty, dtype=torch.int32, device=dev)
    out, none = (e(numel // TOP_K, TOP_K), e(nb * bm), e(nb), e(nb + 1)), e(0)
    rtab, me = rep if rep is not None else (none, 0)
    emap = expert_map if expert_map is not None else none
    n_global = expert_map.shape[0] if expert_map is not None else nl
    f = (x, w, xg) if x is not None else (none, none, none)
    _ext(bm).route(ids, emap, rtab, *out, *f, eps, numel, n_global, nl, pdl, me)
    return out


def route_front(ids, emap, rep, nl, cap=0, ordered=False):
    T = ids.shape[0]
    if T <= PG_NARROW_MAX_T:
        return route_ids(ids.int(), emap, rep, nl, block_m(T))
    return align_routes(ids, *(rep or (None, 0)), emap, nl, cap, ordered)


def grouped_pg_small(
    x,
    topk_ids,
    expert_map,
    *,
    norm_weight,
    norm_eps,
    wsf13,
    gs13,
    wsf2,
    gs2,
    pdl,
    bm=_BLOCK_M,
    rep=None,
    rs=None,
    routed=None,
):
    sp_tp_ce.join_rows_gather()
    T, nl, ext, p = x.shape[0], wsf13.shape[0], _ext(bm), int(bool(pdl))
    n = T * TOP_K
    nb = nl + (n + bm - 1) // bm
    fold = norm_weight is not None
    xg = torch.empty((nb * 64 * bm * 64,), dtype=torch.bfloat16, device=x.device)
    if routed is None or fold:
        f = (x, norm_weight, norm_eps, xg) if fold else ()
        # Route-ID PDL wins at T <= 32 (off above); gather, gg1 and gg2 keep caller pdl.
        routed = route_ids(topk_ids, expert_map, rep, nl, bm, p * (T <= 32), *f)
    lids, sids, bexp, live = routed
    if not fold:
        ext.gather(x, xg, sids, live, n, p, 1, 0, 1)
    return _run_experts(
        ext, xg, sids, bexp, live, n, bm, p, rs, wsf13, gs13, wsf2, gs2
    ), lids
