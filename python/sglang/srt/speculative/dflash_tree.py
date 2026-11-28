"""Verify window: node i >= 1 at column gamma + i: KV commit targets are no sources."""

import math

import msgspec
import torch
import triton
import triton.language as tl


class DFlashTree(msgspec.Struct, frozen=True):
    # [bs, W], topological; node 0: the root (last bonus token).
    tokens: torch.Tensor
    parents: torch.Tensor  # -1 at the root
    depths: torch.Tensor
    anc_bits: torch.Tensor  # int32, bit j: node j is an ancestor-or-self
    positions: torch.Tensor  # [bs * W], prefix_len + depth
    window_loc: torch.Tensor


@triton.jit
def _log_softmax(ptr, k, mask):
    x = tl.load(ptr + k, mask=mask, other=0.0).to(tl.float32)
    x = x - tl.max(x, 0)
    return x - tl.log(tl.sum(tl.exp(x), 0))


@triton.jit
def _build_kernel(
    cand_ptr, score_ptr, walk_ptr, lookup_ptr, root_ptr, root_stride, log_discount, tok_ptr,
    par_ptr, dep_ptr, pos_ptr, anc_ptr, G: tl.constexpr, K: tl.constexpr, W: tl.constexpr,
    WP: tl.constexpr,
):
    # A fired row: the lookup's chain, then lattice nodes best first;
    # a taken node's children join the frontier, so every prefix is a tree.
    # A lattice node equal to the chain's next node takes no slot; children open there.
    # Levels below the first add log_discount: deeper conditionals are over-confident.
    b = tl.program_id(0).to(tl.int64)
    node, k = tl.arange(0, WP), tl.arange(0, K)
    link = (node >= 1) & (node <= G)
    look = tl.load(lookup_ptr + b * G + node - 1, mask=link, other=-1)
    walk = tl.load(walk_ptr + b * G + node - 1, mask=link, other=0)
    n = tl.min(tl.where(link & (look < 0), node, G + 1), 0)
    fired = tl.max((link & (node < n) & (look != walk)).to(tl.int32), 0)
    first = 1 + (n - 1) * fired
    head = node < first
    tok = tl.where(node == 0, tl.load(root_ptr + b * root_stride), look)
    par, dep = tl.where(head, node - 1, 0), tl.where(head, node, 0)
    anc = tl.where(head, (2 << node) - 1, 0)
    # frontier[r, c]: path log-prob of candidate c below node r; -inf if not open.
    lq = _log_softmax(score_ptr + b * G * K * K, k, k < K)
    frontier = tl.where(node[:, None] == 0, lq[None, :], float("-inf"))
    i = first
    for _ in range(W - 1 + G):
        best = tl.argmax(tl.reshape(frontier, [WP * K]), 0)
        val = tl.max(tl.reshape(frontier, [WP * K]), 0)
        r, c = best // K, best % K
        e = tl.sum(tl.where(node == r, dep, 0), 0)
        t = tl.load(cand_ptr + (b * G + e) * K + c)
        on = (r == e) & (e + 1 < first) & (t == tl.sum(tl.where(node == e + 1, tok, 0), 0))
        put = (i < W) & (on == 0)
        new = put & (node == i)
        tok = tl.where(new, t, tok)
        par, dep = tl.where(new, r, par), tl.where(new, e + 1, dep)
        anc = tl.where(new, tl.sum(tl.where(node == r, anc, 0), 0) | (1 << i), anc)
        taken = (on | put) & (node[:, None] == r) & (k[None, :] == c)
        frontier = tl.where(taken, float("-inf"), frontier)
        row = score_ptr + ((b * G + e + 1) * K + c) * K
        lq = val + log_discount + _log_softmax(row, k, e + 1 < G)
        dst = tl.where(on, e + 1, i)
        open_ = ((on | put) & (node == dst))[:, None] & (e + 1 < G)
        frontier = tl.where(open_, lq[None, :], frontier)
        i += put.to(tl.int32)
    cols = b * W + node
    tl.store(tok_ptr + cols, tok, mask=node < W)
    tl.store(par_ptr + cols, par, mask=node < W)
    tl.store(dep_ptr + cols, dep, mask=node < W)
    # The root's position, the prefix length, was staged.
    tl.store(pos_ptr + cols, tl.load(pos_ptr + b * W) + dep, mask=node < W)
    tl.store(anc_ptr + cols, anc, mask=node < W)


@triton.jit
def _accept_kernel(
    tok_ptr, par_ptr, dep_ptr, anc_ptr, target_ptr, prefix_ptr, num_correct_ptr, num_accept_ptr,
    bonus_ptr, out_ptr, seq_lens_ptr, path_ptr, win_ptr, win_stride, pairs_ptr, npad,
    G: tl.constexpr, GP: tl.constexpr, W: tl.constexpr, WP: tl.constexpr,
):
    # Deepest node whose root path matches the target; ties to the lowest index.
    b = tl.program_id(0).to(tl.int64)
    node = tl.arange(0, WP)
    m = node < W
    tok = tl.load(tok_ptr + b * W + node, mask=m, other=-1)
    par = tl.load(par_ptr + b * W + node, mask=m, other=0)
    dep = tl.load(dep_ptr + b * W + node, mask=m, other=0)
    anc = tl.load(anc_ptr + b * W + node, mask=m, other=0)
    want = tl.load(target_ptr + b * W + tl.maximum(par, 0), mask=m, other=-2)
    wrong = tl.sum(tl.where(m & (par >= 0) & (tok != want), 1 << node, 0), 0)
    key = tl.where(m & ((anc & wrong) == 0), dep * W + (W - 1 - node), -1)
    best = tl.argmax(key, 0)
    num_correct = tl.sum(tl.where(node == best, dep, 0), 0)
    on = (tl.sum(tl.where(node == best, anc, 0), 0) >> node) & 1
    bonus = tl.load(target_ptr + b * W + best)
    d = tl.arange(0, GP)
    at = (on[None, :] != 0) & (dep[None, :] == d[:, None])
    below = (on[None, :] != 0) & (dep[None, :] == d[:, None] + 1)
    path = tl.sum(tl.where(at, node[None, :], 0), 1)
    out = tl.sum(tl.where(below, tok[None, :], 0), 1)
    out = tl.where(d == num_correct, bonus, tl.where(d < num_correct, out, 0))
    tl.store(path_ptr + b * (G + 1) + d, path, mask=d <= G)
    tl.store(out_ptr + b * (G + 1) + d, out, mask=d <= G)
    tl.store(num_correct_ptr + b, num_correct)
    tl.store(num_accept_ptr + b, num_correct + 1)
    tl.store(bonus_ptr + b, bonus)
    tl.store(seq_lens_ptr + b, tl.load(prefix_ptr + b) + num_correct + 1)
    # KV commit pair (b, d) = window col d <- col G + path[d] while d is accepted, else
    # the sink 0 onto itself; so are the padding pairs, past bs * G.
    col, live = (d >= 1) & (d <= G), (d >= 1) & (d <= num_correct)
    tgt = tl.load(win_ptr + b * win_stride + d, mask=live, other=0)
    src = tl.load(win_ptr + b * win_stride + G + path, mask=live, other=0)
    tl.store(pairs_ptr + b * G + d - 1, tgt, mask=col)
    tl.store(pairs_ptr + npad + b * G + d - 1, src, mask=col)
    if b == 0:
        pad = tl.num_programs(0) * G + tl.arange(0, 256)
        tl.store(pairs_ptr + pad, tl.zeros([256], tl.int64), mask=pad < npad)
        tl.store(pairs_ptr + npad + pad, tl.zeros([256], tl.int64), mask=pad < npad)


def tree_accept(tree: DFlashTree, target_predict, prefix_lens, *, gamma: int,
                token_to_kv_pool, hidden):
    """Chain accept outputs + path [bs, gamma + 1]; commits its KV and hidden rows."""
    (bs, w), empty = tree.tokens.shape, tree.tokens.new_empty  # int64
    num_correct, num_accept = empty(bs, dtype=torch.int32), empty(bs, dtype=torch.int32)
    bonus, seq_lens, out, path = empty(bs), empty(bs), empty(bs, gamma + 1), empty(bs, gamma + 1)
    # KV commit pairs in whole blocks of 256 (chunks of the pool's copy): one compile.
    n = bs * gamma
    pairs = empty(2, n + -n % 256)
    _accept_kernel[(bs,)](
        tree.tokens, tree.parents, tree.depths, tree.anc_bits, target_predict.contiguous(),
        prefix_lens, num_correct, num_accept, bonus, out, seq_lens, path, tree.window_loc,
        tree.window_loc.stride(0), pairs, pairs.shape[1], G=gamma,
        GP=triton.next_power_of_2(gamma + 1), W=w, WP=triton.next_power_of_2(w), num_warps=1,
    )
    token_to_kv_pool.move_kv_cache(*pairs)
    lead_path_rows(hidden, path)
    return num_correct, num_accept, bonus, out, seq_lens, path


def lead_path_rows(hidden, path):
    """Path rows of ``hidden`` [bs * W, H] -> rows 1..depth, as a chain's."""
    (bs, g1), n = path.shape, hidden.shape[-1]
    assert hidden.stride(-1) == 1
    # Root, rows past the bonus, and rows already in place stay.
    _lead_path_kernel[(bs, triton.cdiv(n, 512))](
        hidden, path, hidden.stride(0) * (hidden.shape[0] // bs), hidden.stride(0), n, G1=g1,
        G1P=triton.next_power_of_2(g1), BLOCK=512, num_warps=4,
    )


@triton.jit
def _lead_path_kernel(h_ptr, path_ptr, req_stride, row_stride, n, G1: tl.constexpr,
                      G1P: tl.constexpr, BLOCK: tl.constexpr):
    b = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    d = tl.arange(0, G1P)
    p = tl.load(path_ptr + b * G1 + d, mask=d < G1, other=0)
    src = tl.where(p > 0, p, d)
    m = ((d < G1) & (src != d))[:, None] & (col < n)[None, :]
    base = h_ptr + b * req_stride + col[None, :]
    rows = tl.load(base + src[:, None] * row_stride, mask=m)
    tl.debug_barrier()  # every source row is read before any is overwritten
    tl.store(base + d[:, None] * row_stride, rows, mask=m)


def tree_of(spec_info):
    from sglang.srt.speculative.dflash_info import DFlashVerifyInput

    return spec_info.tree if isinstance(spec_info, DFlashVerifyInput) else None


class DFlashTreeDrafter:
    """Static buffers: lookup drafts (-1 = none) and the tree the graph builds."""

    def __init__(self, *, width: int, gamma: int, rows: int, device):
        self.width, self.gamma = width, gamma
        self.log_discount = math.log(0.8)
        self.lookup = torch.full((rows, gamma), -1, dtype=torch.long, device=device)
        self._lookup_stream = torch.cuda.Stream(device)
        self.out = torch.zeros((4, rows, width), dtype=torch.long, device=device)
        self.anc = torch.zeros((rows, width), dtype=torch.int32, device=device)
        # Verify writes as flat window indices.
        cols = torch.arange(gamma, gamma + width, device=device)
        cols = torch.where(cols > gamma, cols, 0)
        rows = torch.arange(rows, device=device)[:, None] * (width + gamma)
        self.verify_cols = (rows + cols).view(-1)

    def build(self, candidate_ids, scores, walk, root):
        bs, g = walk.shape
        _build_kernel[(bs,)](
            candidate_ids.contiguous(), scores.contiguous(), walk.contiguous(), self.lookup, root,
            root.stride(0), self.log_discount, *self.out, self.anc, G=g, K=candidate_ids.shape[-1],
            W=self.width, WP=triton.next_power_of_2(self.width), num_warps=2,
        )

    def stage(self, batch, prefix_lens, *, bonus_tokens, req_to_token, prompt_lookup):
        bs, w = prefix_lens.shape[0], self.width + self.gamma
        lookup = self.lookup[:bs]
        window = torch.empty(bs, w, dtype=req_to_token.dtype, device=prefix_lens.device)
        _stage_kernel[(bs,)](
            req_to_token, req_to_token.stride(0), batch.req_pool_indices, prefix_lens, window,
            lookup, self.out[3], W=w, WP=triton.next_power_of_2(w), G=self.gamma,
            GP=triton.next_power_of_2(self.gamma),
        )
        if prompt_lookup is not None:
            self._lookup_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self._lookup_stream):
                prompt_lookup.draft(batch, prefix_lens, bonus_tokens, drafts=lookup)
        return window

    def join(self):
        torch.cuda.current_stream().wait_stream(self._lookup_stream)

    def read(self, window_loc) -> DFlashTree:
        bs = window_loc.shape[0]
        tok, par, dep, pos = self.out[:, :bs]
        return DFlashTree(tok, par, dep, self.anc[:bs], pos.view(-1), window_loc)


@triton.jit
def _stage_kernel(r2t_ptr, r2t_stride, rpi_ptr, prefix_ptr, win_ptr, look_ptr, root_pos_ptr,
                  W: tl.constexpr, WP: tl.constexpr, G: tl.constexpr, GP: tl.constexpr):
    # window[b] = req_to_token[rpi[b], prefix[b] + 0..W); lookup[b] = -1; root position = prefix[b].
    b = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, WP)
    row = tl.load(rpi_ptr + b).to(tl.int64)
    pos = tl.load(prefix_ptr + b) + c
    v = tl.load(r2t_ptr + row * r2t_stride + pos, mask=c < W)
    tl.store(win_ptr + b * W + c, v, mask=c < W)
    g = tl.arange(0, GP)
    tl.store(look_ptr + b * G + g, tl.full([GP], -1, tl.int64), mask=g < G)
    tl.store(root_pos_ptr + b * (W - G), tl.load(prefix_ptr + b))
