"""Prompt-lookup (n-gram) assistance for DFlash drafts.

DFlash proposes a linear chain of ``block_size - 1`` draft tokens per request. Agentic coding output often copies
spans of its own context (file contents, identifiers, diffs), which a prompt lookup over the request's own tokens
predicts well. Per request and step we pick ONE chain: the n-gram continuation when the evidence for copying is
strong, otherwise DFlash's chain. Only the candidate token values change.

Lossless by construction: both verify rules in dflash_worker_v2 depend only on the candidate values -- greedy
accepts while candidates equal the target argmax, and target-only sampling (draft_probs = 0) accepts a candidate
with the target's own probability and resamples the residual -- so the committed tokens follow the target model's
distribution for any deterministic proposal, exactly as with DFlash's own chain. The selector/lilicorr sampling
path scores candidates with DFlash's q, so the assist is not used when that path is active (caller's job).

All drafting state lives on the GPU in a token-id history indexed by (req_pool_idx, position), mirroring
req_to_token; every op has fixed shapes and no host sync, so the step stays CUDA-graph and overlap friendly.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import torch

# Suffix lengths: a match of STRONG tokens alone selects the n-gram chain; a match of WEAK tokens selects it only
# when its first token agrees with DFlash's first draft token (then both agree on the most likely next token and
# the n-gram chain usually continues further).
NGRAM_STRONG = 8
NGRAM_WEAK = 3
# How far back the lookup scans (tokens). Fixed so the step has static shapes.
NGRAM_WINDOW = 32768
# The history mirrors req_to_token (rows x context length int32); refuse beyond this.
MAX_HISTORY_BYTES = 1 << 30


class NgramHistory:
    """GPU token-id history: hist[row, pos] = token id at position pos of the request in req pool row ``row``."""

    def __init__(self, num_rows: int, max_len: int, device, dtype=torch.int32):
        self.max_len = int(max_len)
        self.hist = torch.full((int(num_rows), self.max_len), -1, dtype=dtype, device=device)

    def write_prefix(self, row: int, token_ids: Sequence[int], start: int = 0) -> None:
        """Host-side write at prefill (not inside a graph): positions [start, start + len)."""
        n = min(len(token_ids) - start, self.max_len - start)
        if n <= 0:
            return
        src = torch.as_tensor(list(token_ids[start:start + n]), dtype=self.hist.dtype)
        self.hist[row, start:start + n].copy_(src, non_blocking=True)

    def write_current(self, rows: torch.Tensor, prefix_lens: torch.Tensor, cur_tokens: torch.Tensor) -> None:
        """The verify block's first token (the last bonus) sits at position prefix_len."""
        pos = prefix_lens.long().clamp(max=self.max_len - 1)
        self.hist[rows.long(), pos] = cur_tokens.to(self.hist.dtype)

    def commit(self, rows: torch.Tensor, prefix_lens: torch.Tensor, out_tokens: torch.Tensor,
               commit_lens: torch.Tensor) -> None:
        """After verify: out_tokens[:, i] (i < commit_len) is the token at position prefix_len + 1 + i."""
        bs, w = out_tokens.shape
        offs = torch.arange(w, device=out_tokens.device)
        pos = prefix_lens.long()[:, None] + 1 + offs[None, :]
        keep = (offs[None, :] < commit_lens.long()[:, None]) & (pos < self.max_len)
        r = rows.long()[:, None].expand(bs, w)
        # Masked-off lanes write their current value back (fixed-shape scatter, no host sync).
        posc = pos.clamp(max=self.max_len - 1)
        cur = self.hist[r, posc]
        self.hist[r, posc] = torch.where(keep, out_tokens.to(self.hist.dtype), cur)


def _last_match(win: torch.Tensor, valid: torch.Tensor, n: int, k: int):
    """win [bs, W] tokens ending with the current token; valid [bs, W] marks real history.
    Finds, per row, the latest start j < W - n with win[j : j+n] == win[W-n : W] (so a continuation exists; it
    may overlap the suffix itself).
    Returns (found [bs] bool, cont [bs, k] continuation tokens, cont_valid [bs, k])."""
    bs, W = win.shape
    suf = win[:, W - n:]
    m = W - n  # candidate starts 0 .. W-n-1
    eq = torch.ones((bs, m), dtype=torch.bool, device=win.device)
    for t in range(n):
        eq &= win[:, t:t + m] == suf[:, t:t + 1]
        eq &= valid[:, t:t + m]
    idx = torch.arange(m, device=win.device)
    score = torch.where(eq, idx[None, :], torch.full_like(idx, -1)[None, :])
    j = score.max(dim=1).values  # latest match start, -1 if none
    found = j >= 0
    cpos = (j.clamp(min=0) + n)[:, None] + torch.arange(k, device=win.device)[None, :]
    cont_valid = (cpos < W) & found[:, None]
    cont = torch.gather(win, 1, cpos.clamp(max=W - 1))
    return found, cont, cont_valid


def propose(hist: torch.Tensor, rows: torch.Tensor, cur_lens: torch.Tensor, dflash_next: torch.Tensor,
            strong: int = NGRAM_STRONG, weak: int = NGRAM_WEAK, window: int = NGRAM_WINDOW):
    """Returns (draft_next [bs, k] to use, use_ngram [bs] bool).

    hist: [R, L] history; rows: [bs] req pool rows; cur_lens: [bs] = prefix_len + 1 (history includes the current
    token); dflash_next: [bs, k] DFlash's drafts. Positions of the n-gram chain past the known history fall back to
    DFlash's tokens (they can only be accepted if they match the target anyway).
    """
    bs, k = dflash_next.shape
    L = hist.shape[1]
    W = min(int(window), L)
    end = cur_lens.long().clamp(min=1, max=L)
    offs = torch.arange(W, device=hist.device)
    pos = end[:, None] - W + offs[None, :]
    valid = pos >= 0
    win = hist[rows.long()[:, None], pos.clamp(min=0)].to(torch.int64)
    win = torch.where(valid, win, torch.full_like(win, -2))
    valid &= win >= 0
    f_s, c_s, v_s = _last_match(win, valid, int(strong), k)
    f_w, c_w, v_w = _last_match(win, valid, int(weak), k)
    dn = dflash_next.to(torch.int64)
    use_s = f_s & v_s[:, 0]
    use_w = (~use_s) & f_w & v_w[:, 0] & (c_w[:, 0] == dn[:, 0])
    cont = torch.where(use_s[:, None], c_s, c_w)
    cvalid = torch.where(use_s[:, None], v_s, v_w)
    use = use_s | use_w
    out = torch.where(use[:, None] & cvalid, cont, dn).to(dflash_next.dtype)
    return out, use


def reference_propose(histories: List[List[int]], dflash_next: List[List[int]], strong: int = NGRAM_STRONG,
                      weak: int = NGRAM_WEAK, window: int = NGRAM_WINDOW):
    """Plain-Python reference of ``propose`` for tests (histories include the current token)."""
    outs, uses = [], []
    for h, dn in zip(histories, dflash_next):
        h = h[-window:]
        k = len(dn)

        def last(n):
            if len(h) <= n:
                return None
            suf = h[-n:]
            for j in range(len(h) - n - 1, -1, -1):
                if h[j:j + n] == suf:
                    return h[j + n:j + n + k]
            return None

        cs, cw = last(strong), last(weak)
        if cs:
            c, use = cs, True
        elif cw and cw[0] == dn[0]:
            c, use = cw, True
        else:
            c, use = [], False
        outs.append([c[i] if use and i < len(c) else dn[i] for i in range(k)])
        uses.append(use)
    return outs, uses


# ----------------------------------------------------------------------------------------------- fused Triton path
try:
    import triton
    import triton.language as tl

    @triton.jit
    def _ngram_propose_kernel(hist_ptr, L, rows_ptr, lens_ptr, dn_ptr, out_ptr, use_ptr,
                              K: tl.constexpr, KP: tl.constexpr, STRONG: tl.constexpr, WEAK: tl.constexpr,
                              WINDOW: tl.constexpr, WLOOP: tl.constexpr, BLK: tl.constexpr):
        """One program per request: both suffix lookups, the choice and the draft write in a single launch."""
        b = tl.program_id(0)
        row = tl.load(rows_ptr + b).to(tl.int64)
        end = tl.minimum(tl.maximum(tl.load(lens_ptr + b).to(tl.int64), 1), L)
        base = hist_ptr + row * L
        lo = tl.maximum(end - WINDOW, 0)
        offs = tl.arange(0, BLK)
        best_s = tl.full((BLK,), -1, tl.int64)
        best_w = tl.full((BLK,), -1, tl.int64)
        for blk in range(0, WLOOP, BLK):
            j = lo + blk + offs                      # candidate match starts
            ok_s = (j < end - STRONG) & (end > STRONG)
            ok_w = (j < end - WEAK) & (end > WEAK)
            for t in tl.static_range(STRONG):
                st = tl.load(base + end - STRONG + t, mask=end - STRONG + t >= lo, other=-3)
                v = tl.load(base + j + t, mask=ok_s, other=-2)
                ok_s = ok_s & (v == st) & (v >= 0)
            for t in tl.static_range(WEAK):
                wt = tl.load(base + end - WEAK + t)
                v = tl.load(base + j + t, mask=ok_w, other=-2)
                ok_w = ok_w & (v == wt) & (v >= 0)
            best_s = tl.maximum(best_s, tl.where(ok_s, j, -1))
            best_w = tl.maximum(best_w, tl.where(ok_w, j, -1))
        js = tl.max(best_s, axis=0)
        jw = tl.max(best_w, axis=0)
        i = tl.arange(0, KP)
        km = i < K
        dn = tl.load(dn_ptr + b * K + i, mask=km, other=0)
        ps = js + STRONG + i
        pw = jw + WEAK + i
        vs = km & (js >= 0) & (ps < end)
        vw = km & (jw >= 0) & (pw < end)
        cs = tl.load(base + ps, mask=vs, other=-1).to(tl.int64)
        cw = tl.load(base + pw, mask=vw, other=-1).to(tl.int64)
        dn0 = tl.sum(tl.where(i == 0, dn.to(tl.int64), 0), axis=0)
        cw0 = tl.sum(tl.where(i == 0, cw, 0), axis=0)
        use_s = (js >= 0) & (js + STRONG < end)
        use_w = (~use_s) & (jw >= 0) & (jw + WEAK < end) & (cw0 == dn0)
        cont = tl.where(use_s, cs, cw)
        cval = tl.where(use_s, vs, vw)
        use = use_s | use_w
        out = tl.where(use & cval, cont, dn.to(tl.int64))
        tl.store(out_ptr + b * K + i, out.to(out_ptr.dtype.element_ty), mask=km)
        tl.store(use_ptr + b, use.to(tl.int8))

    _HAVE_TRITON = True
except Exception:  # noqa: BLE001
    _HAVE_TRITON = False


def propose_fused(hist: torch.Tensor, rows: torch.Tensor, cur_lens: torch.Tensor, dflash_next: torch.Tensor,
                  strong: int = NGRAM_STRONG, weak: int = NGRAM_WEAK, window: int = NGRAM_WINDOW, blk: int = 1024):
    """Single-launch equivalent of ``propose`` (same outputs)."""
    bs, k = dflash_next.shape
    L = hist.shape[1]
    W = min(int(window), L)
    blk = min(blk, triton.next_power_of_2(W))
    wloop = triton.cdiv(W, blk) * blk
    dn = dflash_next.contiguous()
    out = torch.empty_like(dn)
    use = torch.empty((bs,), dtype=torch.int8, device=dn.device)
    kp = triton.next_power_of_2(max(k, 2))
    _ngram_propose_kernel[(bs,)](hist, L, rows.contiguous(), cur_lens.contiguous(), dn, out, use,
                                 K=k, KP=kp, STRONG=int(strong), WEAK=int(weak), WINDOW=W, WLOOP=wloop,
                                 BLK=blk)
    return out, use.bool()
