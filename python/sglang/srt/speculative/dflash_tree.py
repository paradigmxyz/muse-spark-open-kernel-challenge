"""Greedy DFLASH tree verify over the selector lattice, batched with static shapes (CUDA-graph safe).

Slot 0 of the verify block is the anchor; slots 1..budget hold best-first tree nodes in pop order, so every
node's ancestors sit in earlier slots. A node at lattice depth d has tree depth d + 1.
"""

from __future__ import annotations

import torch


class DraftTree:
    """tokens / parent: [bs, budget] (parent is a slot, 0 = anchor); depth / ancestors: [bs, budget + 1]."""

    def __init__(self, tokens, parent, depth, ancestors):
        self.tokens = tokens
        self.parent = parent
        self.depth = depth
        self.ancestors = ancestors


def build_tree(*, candidate_ids: torch.Tensor, scores: torch.Tensor, budget: int) -> DraftTree:
    """Best-first expansion of the lattice by cumulative log-probability.

    candidate_ids [bs, G, K]; scores [bs, G, K, K] (row = parent candidate at depth - 1; depth 0 reads row 0).
    """
    bs, gamma, width = candidate_ids.shape
    dev = candidate_ids.device
    lp = torch.log_softmax(scores.float(), dim=-1)
    lp_sorted, order = lp.sort(dim=-1, descending=True)
    frontier = 1 + 2 * budget
    neg_inf = torch.finfo(torch.float32).min
    f_score = torch.full((bs, frontier), neg_inf, dtype=torch.float32, device=dev)
    f_depth = torch.zeros((bs, frontier), dtype=torch.int64, device=dev)
    f_row = torch.zeros_like(f_depth)
    f_rank = torch.zeros_like(f_depth)
    f_parent = torch.zeros_like(f_depth)
    f_pscore = torch.zeros((bs, frontier), dtype=torch.float32, device=dev)
    f_score[:, 0] = lp_sorted[:, 0, 0, 0]
    rows = torch.arange(bs, device=dev)
    tokens = torch.zeros((bs, budget), dtype=torch.int64, device=dev)
    parent = torch.zeros((bs, budget), dtype=torch.int64, device=dev)
    depth = torch.zeros((bs, budget + 1), dtype=torch.int64, device=dev)
    ancestors = torch.zeros((bs, budget + 1), dtype=torch.int64, device=dev)
    ancestors[:, 0] = 1
    for i in range(budget):
        idx = f_score.argmax(dim=1)
        d, row, rank = f_depth[rows, idx], f_row[rows, idx], f_rank[rows, idx]
        par, score, pscore = f_parent[rows, idx], f_score[rows, idx], f_pscore[rows, idx]
        cand = order[rows, d, row, rank]
        slot = i + 1
        tokens[:, i] = candidate_ids[rows, d, cand]
        parent[:, i] = par
        depth[:, slot] = d + 1
        ancestors[:, slot] = ancestors[rows, par] | (1 << slot)
        f_score[rows, idx] = neg_inf
        sib = 1 + 2 * i
        has_sib = rank + 1 < width
        next_rank = torch.clamp(rank + 1, max=width - 1)
        f_score[:, sib] = torch.where(has_sib, pscore + lp_sorted[rows, d, row, next_rank], neg_inf)
        f_depth[:, sib], f_row[:, sib], f_rank[:, sib] = d, row, next_rank
        f_parent[:, sib], f_pscore[:, sib] = par, pscore
        child = 2 + 2 * i
        has_child = d + 1 < gamma
        next_d = torch.clamp(d + 1, max=gamma - 1)
        f_score[:, child] = torch.where(has_child, score + lp_sorted[rows, next_d, cand, 0], neg_inf)
        f_depth[:, child], f_row[:, child], f_rank[:, child] = next_d, cand, 0
        f_parent[:, child] = slot
        f_pscore[:, child] = score
    return DraftTree(tokens, parent, depth, ancestors)


def tree_accept(*, tree: DraftTree, target_predict: torch.Tensor):
    """Greedy acceptance. target_predict [bs, budget + 1] = target argmax at each slot.

    Returns accept_len [bs] (accepted drafts), bonus [bs], out_tokens [bs, budget + 1]
    (accepted drafts, then the bonus, as the chain commit lays them out), path_slots [bs, budget + 1]
    (slot of the token committed at each position: 0, then the accepted nodes, padded with unused slots).
    """
    bs, budget = tree.tokens.shape
    dev = tree.tokens.device
    rows = torch.arange(bs, device=dev)
    ok = torch.zeros((bs, budget + 1), dtype=torch.bool, device=dev)
    ok[:, 0] = True
    for i in range(budget):
        par = tree.parent[:, i]
        ok[:, i + 1] = ok[rows, par] & (tree.tokens[:, i] == target_predict[rows, par])
    final = torch.where(ok, tree.depth, -1).argmax(dim=1)
    accept_len = tree.depth[rows, final]
    bonus = target_predict[rows, final]
    slots = torch.arange(budget + 1, device=dev)
    on_path = ((tree.ancestors[rows, final][:, None] >> slots[None, :]) & 1).bool()
    # Ancestors of `final` sit in increasing slots, one per depth; unused slots follow in order.
    key = torch.where(on_path, slots[None, :], slots[None, :] + budget + 1)
    path_slots = key.argsort(dim=1)
    node_tok = torch.cat([torch.zeros((bs, 1), dtype=torch.int64, device=dev), tree.tokens], dim=1)
    out_tokens = node_tok.gather(1, path_slots[:, 1:])
    out_tokens = torch.cat([out_tokens, torch.zeros((bs, 1), dtype=torch.int64, device=dev)], dim=1)
    out_tokens.scatter_(1, accept_len[:, None], bonus[:, None])
    return accept_len, bonus, out_tokens, path_slots


def verify_tokens(*, anchor: torch.Tensor, tree: DraftTree) -> torch.Tensor:
    return torch.cat([anchor.view(-1, 1).to(torch.int64), tree.tokens], dim=1)


try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only installs keep the torch reference
    triton = None

if triton is not None:

    @triton.jit
    def _tree_build_kernel(
        lp_ptr, order_ptr, cand_ptr, tok_ptr, par_ptr, attn_ptr,
        G: tl.constexpr, K: tl.constexpr, B: tl.constexpr, F: tl.constexpr, S: tl.constexpr,
    ):
        b = tl.program_id(0)
        lp_b = lp_ptr + b * G * K * K
        ord_b = order_ptr + b * G * K * K
        offs = tl.arange(0, F)
        soffs = tl.arange(0, S)
        f_score = tl.where(offs == 0, tl.load(lp_b), float("-inf"))
        f_depth = tl.zeros([F], dtype=tl.int32)
        f_row = tl.zeros([F], dtype=tl.int32)
        f_rank = tl.zeros([F], dtype=tl.int32)
        f_par = tl.zeros([F], dtype=tl.int32)
        f_pscore = tl.zeros([F], dtype=tl.float32)
        depth = tl.zeros([S], dtype=tl.int32)
        anc = tl.where(soffs == 0, 1, 0).to(tl.int32)
        for i in tl.static_range(B):
            score = tl.max(f_score, axis=0)
            idx = tl.argmax(f_score, axis=0)
            sel = offs == idx
            d = tl.sum(tl.where(sel, f_depth, 0), axis=0)
            row = tl.sum(tl.where(sel, f_row, 0), axis=0)
            rank = tl.sum(tl.where(sel, f_rank, 0), axis=0)
            par = tl.sum(tl.where(sel, f_par, 0), axis=0)
            pscore = tl.sum(tl.where(sel, f_pscore, 0.0), axis=0)
            cand = tl.load(ord_b + (d * K + row) * K + rank).to(tl.int32)
            tok = tl.load(cand_ptr + (b * G + d) * K + cand)
            tl.store(tok_ptr + b * B + i, tok)
            tl.store(par_ptr + b * B + i, par.to(tl.int64))
            slot = i + 1
            par_anc = tl.sum(tl.where(soffs == par, anc, 0), axis=0)
            depth = tl.where(soffs == slot, d + 1, depth)
            anc = tl.where(soffs == slot, par_anc | (1 << slot), anc)
            f_score = tl.where(sel, float("-inf"), f_score)
            has_sib = rank + 1 < K
            nrank = tl.minimum(rank + 1, K - 1)
            s_score = tl.where(has_sib, pscore + tl.load(lp_b + (d * K + row) * K + nrank), float("-inf"))
            sp = offs == 1 + 2 * i
            f_score = tl.where(sp, s_score, f_score)
            f_depth = tl.where(sp, d, f_depth)
            f_row = tl.where(sp, row, f_row)
            f_rank = tl.where(sp, nrank, f_rank)
            f_par = tl.where(sp, par, f_par)
            f_pscore = tl.where(sp, pscore, f_pscore)
            has_child = d + 1 < G
            nd = tl.minimum(d + 1, G - 1)
            c_score = tl.where(has_child, score + tl.load(lp_b + (nd * K + cand) * K), float("-inf"))
            cp = offs == 2 + 2 * i
            f_score = tl.where(cp, c_score, f_score)
            f_depth = tl.where(cp, nd, f_depth)
            f_row = tl.where(cp, cand, f_row)
            f_rank = tl.where(cp, 0, f_rank)
            f_par = tl.where(cp, slot, f_par)
            f_pscore = tl.where(cp, score, f_pscore)
        valid = soffs <= B
        tl.store(attn_ptr + b * 2 * S + soffs, anc.to(tl.uint8), mask=valid)
        tl.store(attn_ptr + b * 2 * S + S + soffs, depth.to(tl.uint8), mask=valid)

    @triton.jit
    def _tree_accept_kernel(
        tok_ptr, par_ptr, attn_ptr, tp_ptr, loc_ptr, prefix_ptr, req_ptr, r2t_ptr, r2t_stride,
        accept_ptr, commit_ptr, bonus_ptr, out_ptr, path_ptr, new_seq_ptr,
        B: tl.constexpr, S: tl.constexpr,
    ):
        b = tl.program_id(0)
        s = tl.arange(0, S)
        node = (s >= 1) & (s <= B)
        tok = tl.load(tok_ptr + b * B + s - 1, mask=node, other=0)
        par = tl.load(par_ptr + b * B + s - 1, mask=node, other=0).to(tl.int32)
        anc = tl.load(attn_ptr + b * 2 * S + s).to(tl.int32)
        depth = tl.load(attn_ptr + b * 2 * S + S + s).to(tl.int32)
        tp = tl.load(tp_ptr + b * S + s)
        ok = (s == 0).to(tl.int32)
        for j in tl.static_range(1, B + 1):
            pj = tl.sum(tl.where(s == j, par, 0), axis=0)
            okp = tl.sum(tl.where(s == pj, ok, 0), axis=0)
            tpp = tl.sum(tl.where(s == pj, tp, 0), axis=0)
            tj = tl.sum(tl.where(s == j, tok, 0), axis=0)
            ok = tl.where(s == j, okp * (tj == tpp).to(tl.int32), ok)
        final = tl.argmax(tl.where(ok > 0, depth, -1), axis=0)
        acc = tl.sum(tl.where(s == final, depth, 0), axis=0)
        bonus = tl.sum(tl.where(s == final, tp, 0), axis=0)
        anc_f = tl.sum(tl.where(s == final, anc, 0), axis=0)
        on = ((anc_f >> s) & 1) > 0
        off = (~on).to(tl.int32)
        pos = tl.where(on, depth, acc + tl.cumsum(off, axis=0))  # on-path: its depth; others after the path, in slot order
        pos2 = pos[None, :]
        k = s[:, None]
        path = tl.sum(tl.where(pos2 == k, s[None, :], 0), axis=1)
        drafted = tl.sum(tl.where(on[None, :] & (depth[None, :] == k + 1), tok[None, :], 0), axis=1)
        out = tl.where(s == acc, bonus, tl.where(s < acc, drafted, 0))
        loc = tl.load(loc_ptr + b * S + s)
        new_loc = tl.sum(tl.where(path[:, None] == s[None, :], loc[None, :], 0), axis=1)
        prefix = tl.load(prefix_ptr + b)
        req = tl.load(req_ptr + b)
        tl.store(r2t_ptr + req.to(tl.int64) * r2t_stride + prefix + s, new_loc.to(r2t_ptr.dtype.element_ty))
        tl.store(path_ptr + b * S + s, path.to(tl.int64))
        tl.store(out_ptr + b * S + s, out)
        tl.store(accept_ptr + b, acc)
        tl.store(commit_ptr + b, acc + 1)
        tl.store(bonus_ptr + b, bonus)
        tl.store(new_seq_ptr + b, (prefix + acc + 1).to(new_seq_ptr.dtype.element_ty))


def build_tree_triton(*, candidate_ids, scores, budget, attn_out, tok_out, par_out):
    """In-graph tree build: writes tok_out / par_out [bs, budget] and the attention tree rows attn_out [bs, 16]."""
    bs, gamma, width = candidate_ids.shape
    assert budget + 1 == 8
    lp_sorted, order = torch.log_softmax(scores.float(), dim=-1).sort(dim=-1, descending=True)
    _tree_build_kernel[(bs,)](
        lp_sorted.contiguous(), order.contiguous(), candidate_ids.contiguous(), tok_out, par_out, attn_out,
        G=gamma, K=width, B=budget, F=16, S=8,
    )


def tree_accept_commit_triton(*, tok, par, attn, target_predict, loc2d, prefix_lens, req_pool_indices, req_to_token,
                              accept_len, commit_lens, bonus, out_tokens, path_slots, new_seq_lens):
    """Greedy tree accept + commit layout + req_to_token permutation of the 8-slot block, one program per request."""
    bs, budget = tok.shape
    _tree_accept_kernel[(bs,)](
        tok, par, attn, target_predict, loc2d, prefix_lens, req_pool_indices, req_to_token, req_to_token.stride(0),
        accept_len, commit_lens, bonus, out_tokens, path_slots, new_seq_lens, B=budget, S=8,
    )
