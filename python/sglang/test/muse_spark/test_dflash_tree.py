"""DFLASH token trees: build_dflash_tree vs a best-first reference over the selector
lattice and the n-gram continuation (path probability; 1 - (1 - q) / m per n-gram
token), and dflash_tree_accept vs the deepest correct root path; exact."""

import heapq

import torch

from sglang.kernels.ops.speculative.dflash import build_dflash_tree, dflash_tree_accept
from sglang.test.kernels.muse_spark_sm90 import requires_sm90

N, K = 8, 16


def reference_tree(probs, cand, cont, m, miss=lambda q, m: (1 - q) / m):
    """(token, parent) of the N - 1 best nodes in order; parent 0 is the anchor.
    probs[s, c]: slot s's candidate probabilities after candidate c of slot s - 1."""
    heap, nodes = [], []

    def push(parent, slot, c, lat_score, ng_score):
        kids = {}
        if slot == 0 or c >= 0:
            for c2, p in enumerate(probs[slot, max(c, 0)].tolist()):
                kids[int(cand[slot, c2])] = [c2, lat_score * p, -1.0]
        if ng_score >= 0:
            kid = kids.setdefault(int(cont[slot]), [-1, 0.0, 0.0])
            q = probs[slot, max(c, 0), kid[0]].item() if kid[0] >= 0 else 0.0
            kid[2] = ng_score * (1 - miss(q, m))
        for tok, (c2, ls, ns) in kids.items():
            entry = (-max(ls, ns), len(heap), slot, tok, parent, c2, ls, ns)
            heapq.heappush(heap, entry)

    push(0, 0, -1, 1.0, 1.0 if m else -1.0)
    while len(nodes) < N - 1:
        _, _, slot, tok, parent, c, ls, ns = heapq.heappop(heap)
        nodes.append((tok, parent))
        if slot + 1 < N - 1:
            push(len(nodes), slot + 1, c, ls, ns)
    return nodes


def build(bs, seed, with_ngram=True):
    g = torch.Generator().manual_seed(seed)
    cand = torch.randperm(1000, generator=g)[: (N - 1) * K].view(N - 1, K)
    cand = cand.expand(bs, -1, -1).contiguous()
    scores = torch.randn((bs, N - 1, K, K), generator=g) * 3
    probs = scores.double().softmax(-1)
    cont = torch.randint(1000, 2000, (bs, N - 1), generator=g)
    match_lens = torch.randint(2, 33, (bs,), generator=g, dtype=torch.int32)
    match_lens[torch.rand(bs, generator=g) < 0.15] = 0
    for b in range(bs):
        c = 0
        for s in range(int(torch.randint(0, N, (1,), generator=g))):
            c = int(torch.multinomial(probs[b, s, c], 1, generator=g))
            cont[b, s] = cand[b, s, c]
    prefix = torch.randint(100, 200, (bs,))
    tokens = torch.zeros((bs, N), dtype=torch.long, device="cuda")
    pos = (prefix[:, None] + torch.arange(N)).cuda()
    mask = torch.empty(bs * N, dtype=torch.uint8, device="cuda")
    lattice = (cand.cuda(), scores.cuda())
    ngram = (cont.cuda(), match_lens.cuda()) if with_ngram else None
    build_dflash_tree(tokens, *lattice, pos, mask, ngram)
    lineage = mask.view(bs, N).tolist()
    depth = [[bin(x).count("1") - 1 for x in row] for row in lineage]
    assert (pos.cpu() - prefix[:, None]).tolist() == depth
    trees = [
        [
            (tokens[b, i].item(), (row[i] - (1 << i)).bit_length() - 1)
            for i in range(1, N)
        ]
        for b, row in enumerate(lineage)
    ]
    return trees, (probs, cand, cont, match_lens), (tokens, mask, prefix)


@requires_sm90()
def test_build():
    trees, (probs, cand, cont, m), _ = build(48, seed=0)
    for b, tree in enumerate(trees):
        assert tree == reference_tree(probs[b], cand[b], cont[b], int(m[b])), b
    assert any(tok >= 1000 for tree in trees for tok, _ in tree)  # off the lattice
    # Negative control: scoring n-gram nodes by q alone (no match length) changes trees.
    no_prior = lambda q, m: 1 - q  # noqa: E731
    rows = zip(probs, cand, cont, m.tolist())
    wrong = [reference_tree(*row[:3], row[3], no_prior) for row in rows]
    assert wrong != trees
    trees, (probs, cand, cont, _), _ = build(8, seed=0, with_ngram=False)
    assert trees == [reference_tree(*row, 0) for row in zip(probs, cand, cont)]


@requires_sm90()
def test_accept():
    bs = 32
    trees, _, (tokens, mask, prefix) = build(bs, seed=1)
    top1 = torch.randint(0, 1000, (bs, N))
    for b, tree in enumerate(trees):  # make some root paths correct
        for i, (tok, parent) in enumerate(tree, 1):
            if (b + i) % 3:
                top1[b, parent] = tok
    loc = torch.arange(bs * N, device="cuda").view(bs, N) + 1000
    r2t = torch.zeros((bs, 512), dtype=torch.int32, device="cuda")
    i32, i64 = (dict(dtype=d, device="cuda") for d in (torch.int32, torch.int64))
    outs = [torch.empty(bs, **i32), torch.empty(bs, **i32), torch.empty(bs, **i64)]
    outs += [torch.empty((bs, N), **i64), torch.empty(bs, **i64)]
    pool = (torch.arange(bs, device="cuda"), r2t, prefix.cuda())
    order = dflash_tree_accept(tokens, top1.cuda(), mask, loc, *pool, outs)
    accept, commit, bonus, out_tokens, seq_lens = (x.tolist() for x in outs)
    for b, tree in enumerate(trees):
        path = [0]  # the anchor, then the correct child of the last path node
        while kid := [
            i for i, (t, p) in enumerate(tree, 1) if p == path[-1] and t == top1[b, p]
        ]:
            path.append(kid[0])
        a, p, bonus_id = len(path) - 1, prefix[b].item(), top1[b, path[-1]].item()
        assert [accept[b], commit[b], bonus[b], seq_lens[b]] == [
            a,
            a + 1,
            bonus_id,
            p + a + 1,
        ]
        assert out_tokens[b][: a + 1] == [tree[i - 1][0] for i in path[1:]] + [bonus_id]
        assert order[b * N : b * N + a + 1].tolist() == [b * N + i for i in path]
        assert r2t[b, p : p + a + 1].tolist() == loc[b, path].tolist()
    assert (
        mask.tolist() == ((2 << torch.arange(N)) - 1).repeat(bs).tolist()
    )  # causal again
