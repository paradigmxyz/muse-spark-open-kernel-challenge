import logging

import torch
import triton
import triton.language as tl

from sglang.srt.runtime_context import get_parallel, get_spec
from sglang.srt.utils import print_info_once

logger = logging.getLogger(__name__)

N = 32
TAU, MIX = 2.0, 1.0
_TAU, _MIX = tl.constexpr(TAU), tl.constexpr(MIX)


@triton.jit
def _lsm(x, u):
    x = (x.to(tl.float32) + _MIX * u.to(tl.float32)) / _TAU
    m = tl.max(x, axis=0)
    return x - m - tl.log(tl.sum(tl.exp(x - m), axis=0))


@triton.jit
def _at(v, r, i):
    return tl.sum(tl.where(r == i, v, 0), axis=0)


@triton.jit
def _build(cand, sc, un, anchor, tree, mask, S: tl.constexpr, K: tl.constexpr):
    b = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, K)
    r = tl.arange(0, 8)
    cand += b * S * K
    sc += b * S * K * K
    un += b * S * K
    fl = r[:, None] * K + k[None, :]
    first = _lsm(tl.load(sc + k), tl.load(un + k))
    fr = tl.where(r[:, None] == 0, first[None, :], float("-inf"))
    slot = tl.full((8,), -1, tl.int64)
    par = slot
    bits = tl.where(r == 0, 1, 0).to(tl.int64)
    tok = tl.where(r == 0, tl.load(anchor + b).to(tl.int64), 0)
    for j in tl.static_range(1, 8):
        best = tl.max(tl.max(fr, axis=1), axis=0)
        p = tl.min(tl.min(tl.where(fr == best, fl, 8 * K), axis=1), axis=0)
        i = p // K
        c = p % K
        e = _at(slot, r, i) + 1
        fr = tl.where(fl == p, float("-inf"), fr)
        par = tl.where(r == j, i, par)
        slot = tl.where(r == j, e, slot)
        tok = tl.where(r == j, tl.load(cand + e * K + c).to(tl.int64), tok)
        bits = tl.where(r == j, _at(bits, r, i) | (1 << j), bits)
        if j < 7:
            ok = e + 1 < S
            x = tl.load(sc + (e + 1) * K * K + c * K + k, mask=ok, other=0.0)
            u = tl.load(un + (e + 1) * K + k, mask=ok, other=0.0)
            x = tl.where(ok, best + _lsm(x, u), float("-inf"))
            fr = tl.where(r[:, None] == j, x[None, :], fr)
    o = tree + b * 32 + r
    tl.store(o, tok)
    tl.store(o + 8, par)
    tl.store(o + 16, slot + 1)
    tl.store(mask + b * 8 + r, bits.to(tl.uint8))


@triton.jit
def _accept(tree, tgt, prefix, req, r2t, stride, acc, com, bonus, out, seq):
    b = tl.program_id(0).to(tl.int64)
    r = tl.arange(0, 8)
    t = tree + b * 32 + r
    tok = tl.load(t)
    par = tl.load(t + 8)
    want = tl.load(tgt + b * 8 + r).to(tl.int64)
    cur = tl.zeros((), tl.int64)
    alive = tl.full((), 1, tl.int1)
    rank = tl.where(r == 0, 0, 8).to(tl.int64)
    n = tl.zeros((), tl.int64)
    for d in tl.static_range(1, 8):
        hit = (par == cur) & (tok == _at(want, r, cur)) & alive
        found = tl.max(hit.to(tl.int32), axis=0) > 0
        nxt = tl.min(tl.where(hit, r, 8), axis=0).to(tl.int64)
        rank = tl.where(found & (r == nxt), d, rank)
        cur = tl.where(found, nxt, cur)
        n += found.to(tl.int64)
        alive = alive & found
    bon = _at(want, r, cur)
    key = tl.where(rank < 8, rank, 8 + r)
    pos = tl.sum((key[None, :] < key[:, None]).to(tl.int64), axis=1)
    tl.store(tree + b * 32 + 24 + pos, r.to(tl.int64))
    pl = r[None, :]
    drafted = tl.sum(tl.where((pos[:, None] == pl + 1) & (pl < n), tok[:, None], 0), 0)
    tl.store(out + b * 8 + r, tl.where(r == n, bon, drafted))
    p0 = tl.load(prefix + b).to(tl.int64)
    tl.store(acc + b, n.to(tl.int32))
    tl.store(com + b, (n + 1).to(tl.int32))
    tl.store(bonus + b, bon)
    tl.store(seq + b, p0 + n + 1)
    dst = r2t + tl.load(req + b).to(tl.int64) * stride + p0
    locs = tl.load(dst + r)
    tl.debug_barrier()
    tl.store(dst + pos, locs)


class VerifyTree:
    def __init__(self, req_to_token_pool, device):
        self.tree = torch.zeros((N, 4, 8), dtype=torch.int64, device=device)
        self.mask = torch.zeros((N, 8), dtype=torch.uint8, device=device)
        self.chain = (2 << torch.arange(8, device=device)) - 1
        self.drafts = torch.zeros((N, 8), dtype=torch.long, device=device)
        self.pool = req_to_token_pool

    def build(self, cand, scores, anchor, unary):
        bs, s, k = cand.shape
        args = cand.contiguous(), scores.contiguous(), unary.contiguous()
        args += (anchor.contiguous(),)
        _build[(min(bs, N),)](*args, self.tree, self.mask, S=s, K=k, num_warps=1)

    def pick(self, batch):
        bs, s = len(batch.seq_lens), batch.sampling_info
        if bs <= N and (s is None or s.is_all_greedy):
            if not (batch.has_grammar or batch.return_logprob):
                print_info_once("Using the DFlash2 verify tree inside the block's rows")
                return self.tree[:bs]
        self.mask.copy_(self.chain)
        return None

    def stage(self, tree, draft_tokens):
        chain = self.drafts[: len(tree)]
        chain.copy_(draft_tokens)
        draft_tokens[:, 1:].copy_(tree[:, 0, 1:])
        return chain

    def unstage(self, draft_tokens, chain):
        draft_tokens.copy_(chain)
        self.mask.copy_(self.chain)

    def accept(self, tree, target_predict, prefix_lens, req_pool_indices):
        bs, r2t = len(tree), self.pool.req_to_token
        a, c = tree.new_empty((2, bs), dtype=torch.int32)
        o = a, c, tree.new_empty(bs), tree.new_empty((bs, 8)), tree.new_empty(bs)
        args = tree, target_predict.contiguous(), prefix_lens, req_pool_indices
        _accept[(bs,)](*args, r2t, r2t.stride(0), *o, num_warps=1)
        return o


def setup(w):
    from sglang.srt.layers.attention.flashattention_backend import (
        FlashAttentionBackend,
    )

    if not get_spec().speculative_dflash_verify_tree:
        return None
    be = w.model_runner.attn_backend
    if not (
        w.selector is not None
        and w.lilicorr is None
        and not w._is_domino
        and w.block_size == 8
        and not w._need_mamba_verify_commit
        and not get_parallel().attn_dp_enabled
        and isinstance(be, FlashAttentionBackend)
        and be.fp8_verify_workspace is not None
    ):
        if get_parallel().tp_rank == 0:
            logger.warning("No DFlash2 verify tree here: verifying as a chain.")
        return None
    vt = VerifyTree(w.model_runner.req_to_token_pool, w.device)
    be.fp8_verify_tree_mask = vt.mask
    return vt
