"""DFlash selector kernels: token trees of the most probable paths, their greedy accept, the TP top-k merge."""

import torch
import triton
import triton.language as tl

# The selector's scores are overconfident for best-first search; 1.4 measured best (code and prose).
_INV_TEMPERATURE: tl.constexpr = tl.constexpr(1 / 1.4)


@triton.jit
def _log_softmax(x):
    m = tl.max(x, axis=0)
    y = x - m - tl.log(tl.sum(tl.exp(x - m), axis=0))
    return tl.where(y == y, y, -float("inf"))


@triton.jit
def _selector_tree_kernel(
    scores_ptr,
    candidate_ptr,
    chain_ptr,
    use_tree_ptr,
    tokens_ptr,
    anc_ptr,
    depth_ptr,
    slots: tl.constexpr,
    top_k: tl.constexpr,
    NODES: tl.constexpr,
):
    """One program per request: the likeliest lattice paths, best first, as a tree of slots nodes under the anchor."""
    row = tl.program_id(0).to(tl.int64)
    nodes = tl.arange(0, NODES)
    ks = tl.arange(0, top_k)
    live = nodes <= slots
    if tl.load(use_tree_ptr + row) != 0:
        base = scores_ptr + row * slots * top_k * top_k
        flat = nodes[:, None] * top_k + ks[None, :]
        x = tl.load(base + ks).to(tl.float32)
        root = _log_softmax(tl.where(x == x, x * _INV_TEMPERATURE, -float("inf")))
        frontier = tl.where(nodes[:, None] == 0, root[None, :], -float("inf"))
        depth = tl.zeros([NODES], dtype=tl.int32)
        anc_bits = tl.where(nodes == 0, 1, 0)
        for t in tl.static_range(1, slots + 1):
            best = tl.max(tl.max(frontier, axis=1), axis=0)
            pick = tl.min(
                tl.min(tl.where(frontier == best, flat, NODES * top_k - 1), axis=1),
                axis=0,
            )
            parent = pick // top_k
            c = pick % top_k
            d = tl.sum(tl.where(nodes == parent, depth, 0), axis=0)
            tl.store(
                tokens_ptr + row * slots + t - 1,
                tl.load(candidate_ptr + (row * slots + d) * top_k + c),
            )
            anc_bits = tl.where(
                nodes == t,
                tl.sum(tl.where(nodes == parent, anc_bits, 0), axis=0) | (1 << t),
                anc_bits,
            )
            depth = tl.where(nodes == t, d + 1, depth)
            frontier = tl.where(flat == pick, -float("inf"), frontier)
            x = tl.load(
                base + ((d + 1) * top_k + c) * top_k + ks,
                mask=(ks < top_k) & (d + 1 < slots),
                other=-float("inf"),
            ).to(tl.float32)
            child = (
                _log_softmax(tl.where(x == x, x * _INV_TEMPERATURE, -float("inf")))
                + best
            )
            frontier = tl.where(nodes[:, None] == t, child[None, :], frontier)
        tl.store(anc_ptr + row * (slots + 1) + nodes, anc_bits.to(tl.uint8), mask=live)
        tl.store(depth_ptr + row * (slots + 1) + nodes, depth.to(tl.int64), mask=live)
    else:
        path = (nodes >= 1) & live
        tl.store(
            tokens_ptr + row * slots + nodes - 1,
            tl.load(chain_ptr + row * slots + nodes - 1, mask=path),
            mask=path,
        )
        tl.store(
            anc_ptr + row * (slots + 1) + nodes,
            ((2 << nodes) - 1).to(tl.uint8),
            mask=live,
        )
        tl.store(depth_ptr + row * (slots + 1) + nodes, nodes.to(tl.int64), mask=live)


def build_selector_tree(
    *, candidate_ids, scores, chain_tokens, use_tree, tokens_out, anc_out, depth_out
):
    """use_tree rows: a tree of the selector's best paths (parents first, node 0 the anchor); others chain_tokens.
    Out: tokens [bs * slots] (nodes 1..), anc_out uint8 [bs, slots + 1] (bit i of byte j: i is j or its ancestor), depth."""
    batch, slots, top_k = candidate_ids.shape
    assert slots < 8 and anc_out.dtype == torch.uint8, (
        "the ancestor bitmask holds 8 nodes"
    )
    _selector_tree_kernel[(batch,)](
        scores.contiguous(),
        candidate_ids.contiguous(),
        chain_tokens.contiguous(),
        use_tree,
        tokens_out,
        anc_out,
        depth_out,
        slots=slots,
        top_k=top_k,
        NODES=triton.next_power_of_2(slots + 1),
        num_warps=1,
    )


@triton.jit
def _dflash_tree_accept_kernel(
    candidates_ptr,
    target_top1_ptr,
    anc_ptr,
    prefix_lens_ptr,
    req_pool_indices_ptr,
    req_to_token_ptr,
    req_to_token_stride,
    accept_lens_out_ptr,
    commit_lens_out_ptr,
    bonus_ids_out_ptr,
    out_tokens_ptr,
    new_seq_lens_out_ptr,
    NODES: tl.constexpr,
):
    """Greedy accept down a token tree, then reorder the verify window: the accepted path's slots to 0..depth first."""
    row = tl.program_id(0).to(tl.int64)
    nodes = tl.arange(0, NODES)
    tok = tl.load(candidates_ptr + row * NODES + nodes)
    target = tl.load(target_top1_ptr + row * NODES + nodes)
    anc_bits = tl.load(anc_ptr + row * NODES + nodes).to(tl.int32)
    cur = tl.full((), 0, tl.int32)
    path = tl.full((), 1, tl.int32)
    depth = tl.full((), 0, tl.int32)
    for _ in tl.static_range(NODES - 1):
        want = tl.sum(tl.where(nodes == cur, target, 0), axis=0)
        hit = (
            (anc_bits == (path | (1 << nodes)))
            & ((path >> nodes) & 1 == 0)
            & (tok == want)
        )
        nxt = tl.min(tl.where(hit, nodes, NODES), axis=0)
        found = nxt < NODES
        cur = tl.where(found, nxt, cur)
        path = tl.where(
            found, tl.sum(tl.where(nodes == nxt, anc_bits, 0), axis=0), path
        )
        depth += found.to(tl.int32)
    bonus = tl.sum(tl.where(nodes == cur, target, 0), axis=0)
    on_path = ((path >> nodes) & 1).to(tl.int32)
    rank = tl.cumsum(on_path, axis=0) - on_path
    dest = tl.where(on_path != 0, rank, depth + 1 + nodes - rank)
    pick = (on_path[None, :] != 0) & (rank[None, :] == nodes[:, None] + 1)
    out = tl.sum(tl.where(pick, tok[None, :], 0), axis=1)
    tl.store(out_tokens_ptr + row * NODES + nodes, tl.where(nodes == depth, bonus, out))
    prefix = tl.load(prefix_lens_ptr + row)
    window = (
        req_to_token_ptr
        + tl.load(req_pool_indices_ptr + row).to(tl.int64) * req_to_token_stride
        + prefix
    )
    ids = tl.load(window + nodes)
    tl.store(
        window + nodes,
        tl.sum(tl.where(dest[None, :] == nodes[:, None], ids[None, :], 0), axis=1),
    )
    tl.store(accept_lens_out_ptr + row, depth)
    tl.store(commit_lens_out_ptr + row, depth + 1)
    tl.store(bonus_ids_out_ptr + row, bonus)
    tl.store(new_seq_lens_out_ptr + row, prefix + depth + 1)


def compute_dflash_tree_accept(
    *,
    candidates,
    target_top1,
    tree_mask,
    prefix_lens,
    req_pool_indices,
    req_to_token,
    accept_lens_out,
    commit_lens_out,
    bonus_ids_out,
    out_tokens_out,
    new_seq_lens_out,
):
    """Greedy accept of token trees: candidates [bs, n], tree_mask uint8 [>= bs, n], target_top1 [bs, n] per node."""
    batch, nodes = candidates.shape
    _dflash_tree_accept_kernel[(batch,)](
        candidates,
        target_top1,
        tree_mask,
        prefix_lens,
        req_pool_indices,
        req_to_token,
        req_to_token.stride(0),
        accept_lens_out,
        commit_lens_out,
        bonus_ids_out,
        out_tokens_out,
        new_seq_lens_out,
        NODES=nodes,
        num_warps=1,
    )


@triton.jit
def _merge_shard_topk_kernel(
    src_ptr,
    ids_out_ptr,
    vals_out_ptr,
    rows,
    stride,
    K: tl.constexpr,
    C: tl.constexpr,
    CP: tl.constexpr,
):
    """Per row, the K largest of C candidates, largest first; ties keep gathered order, so the set is torch.topk's."""
    row = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, CP)
    ok = c < C
    shard, j = c // K, c % K
    base = src_ptr + (shard * rows + row) * 3 * K
    lo = tl.load(base + 2 * j, mask=ok).to(tl.int32) & 0xFFFF
    ids = (tl.load(base + 2 * j + 1, mask=ok).to(tl.int32) << 16 | lo) + shard * stride
    val = (
        tl.load(base + 2 * K + j, mask=ok).to(tl.bfloat16, bitcast=True).to(tl.float32)
    )
    key = tl.where(ok, tl.where(val == val, val, float("inf")), -float("inf"))
    rank = tl.sum(
        (
            (key[None, :] > key[:, None])
            | ((key[None, :] == key[:, None]) & (c[None, :] < c[:, None]))
        ).to(tl.int32),
        axis=1,
    )
    keep = ok & (rank < K)
    tl.store(ids_out_ptr + row * K + rank, ids.to(tl.int64), mask=keep)
    tl.store(vals_out_ptr + row * K + rank, val, mask=keep)


def merge_shard_topk(gathered: torch.Tensor, rows: int, k: int, stride: int):
    """Shards' top-k (int16 [shards * rows, 3k]: k int32 local ids, k bf16 values) -> global ids int64, values fp32."""
    c = gathered.shape[0] // rows * k
    ids = torch.empty((rows, k), dtype=torch.int64, device=gathered.device)
    vals = torch.empty((rows, k), dtype=torch.float32, device=gathered.device)
    _merge_shard_topk_kernel[(rows,)](
        gathered,
        ids,
        vals,
        rows,
        stride,
        K=k,
        C=c,
        CP=triton.next_power_of_2(c),
        num_warps=4,
    )
    return ids, vals
