"""Greedy tree verify for DFlash2 drafts: the 7 draft slots take the best-first top-7 nodes of the selector's top-k
lattice (by path probability) instead of its greedy walk; 8 tokens per request with a tree mask and depth positions.
The target commits the deepest node on its own greedy path. Rows the n-gram drafter overrides keep their chain."""

import triton
import triton.language as tl

NEG = tl.constexpr(float("-inf"))


@triton.jit
def _tree_build_kernel(sc, cand, tok, par, dep, E: tl.constexpr, K: tl.constexpr):
    # sc [bs, E, K, K] (sc[:, 0, 0]: slot 0), cand [bs, E, K] -> tok / par / dep [bs, E] of nodes 1..E
    b = tl.program_id(0)
    r8 = tl.arange(0, 8)
    kk = tl.arange(0, K)
    base = sc + b * E * K * K
    x = tl.load(base + kk)
    x = x - tl.max(x, 0)
    tab = tl.where(r8[:, None] == 0, (x - tl.log(tl.sum(tl.exp(x), 0)))[None, :], NEG)  # row n: children of node n
    d8 = tl.zeros([8], tl.int32)
    for n in tl.static_range(1, E + 1):
        rm = tl.max(tab, 1)
        r = tl.argmax(rm, 0)
        v = tl.max(rm, 0)
        c = tl.argmax(tl.max(tl.where(r8[:, None] == r, tab, NEG), 0), 0)
        d = tl.max(tl.where(r8 == r, d8, 0), 0) + 1
        tl.store(tok + b * E + n - 1, tl.load(cand + (b * E + d - 1) * K + c))
        tl.store(par + b * E + n - 1, r)
        tl.store(dep + b * E + n - 1, d)
        d8 = tl.where(r8 == n, d, d8)
        tab = tl.where((r8[:, None] == r) & (kk[None, :] == c), NEG, tab)
        y = tl.load(base + (tl.minimum(d, E - 1) * K + c) * K + kk)
        y = y - tl.max(y, 0)
        y = v + y - tl.log(tl.sum(tl.exp(y), 0))
        tab = tl.where((r8[:, None] == n) & (d < E), y[None, :], tab)


@triton.jit
def _tree_merge_kernel(blk, dfl, tok, par, dep, pre, pos, parent, tree):
    # rows of blk (the block after the n-gram) still on DFlash's chain dfl take the tree
    b = tl.program_id(0)
    j = tl.arange(0, 8)
    m = j >= 1
    cur = tl.load(blk + b * 8 + j)
    ng = tl.sum(tl.where(m & (cur != tl.load(dfl + b * 7 + j - 1, mask=m, other=0)), 1, 0), 0) > 0
    t_tok = tl.load(tok + b * 7 + j - 1, mask=m, other=0)
    p = tl.where(m, tl.where(ng, j - 1, tl.load(par + b * 7 + j - 1, mask=m, other=0)), 0)
    d = tl.where(m, tl.where(ng, j, tl.load(dep + b * 7 + j - 1, mask=m, other=0)), 0)
    tl.store(blk + b * 8 + j, tl.where(m & ~ng, t_tok, cur))
    tl.store(parent + b * 8 + j, p)
    tl.store(pos + b * 8 + j, tl.load(pre + b) + d)
    anc = tl.where(j == 0, 1, 0)
    for n in tl.static_range(1, 8):
        pn = tl.sum(tl.where(j == n, p, 0), 0)
        anc = tl.where(j == n, tl.sum(tl.where(j == pn, anc, 0), 0) | (1 << n), anc)
    tl.store(tree + b * 8 + j, d | anc << 8)


@triton.jit
def _tree_accept_kernel(blk, tp, parent, pre, rpi, r2t, r2t_stride, acc_o, com_o, bon_o, out_o, nsl_o, perm_o):
    # walk the target's argmax from the root; req_to_token[pre + d] <- the d-th path node's slot (then the rest)
    b = tl.program_id(0)
    j = tl.arange(0, 8)
    tok = tl.load(blk + b * 8 + j)
    t = tl.load(tp + b * 8 + j)
    p = tl.load(parent + b * 8 + j)
    cur = 0
    acc = 0
    alive = 1
    dpos = tl.where(j == 0, 0, -1)
    for s in tl.static_range(7):
        want = tl.sum(tl.where(j == cur, t, 0), 0)
        hit = (j >= 1) & (p == cur) & (tok == want) & (alive > 0)
        has = tl.max(hit.to(tl.int32), 0)
        nxt = tl.argmax(hit.to(tl.int32), 0)
        alive = alive * has
        cur = tl.where(has > 0, nxt, cur)
        acc = acc + has
        dpos = tl.where((j == nxt) & (has > 0), acc, dpos)
    bonus = tl.sum(tl.where(j == cur, t, 0), 0)
    inp = dpos >= 0
    newpos = tl.where(inp, dpos, acc + tl.cumsum((~inp).to(tl.int32), 0))
    outv = tl.sum(tl.where(dpos[None, :] == j[:, None] + 1, tok[None, :], 0), 1)
    tl.store(out_o + b * 8 + j, tl.where(j == acc, bonus, tl.where(j < acc, outv, 0)))
    tl.store(perm_o + b * 8 + j, tl.sum(tl.where(newpos[None, :] == j[:, None], j[None, :], 0), 1))
    P = tl.load(pre + b)
    row = r2t + tl.load(rpi + b).to(tl.int64) * r2t_stride + P
    old = tl.load(row + j)
    tl.store(row + newpos, old)
    tl.store(acc_o + b, acc)
    tl.store(com_o + b, acc + 1)
    tl.store(bon_o + b, bonus)
    tl.store(nsl_o + b, P + acc + 1)
