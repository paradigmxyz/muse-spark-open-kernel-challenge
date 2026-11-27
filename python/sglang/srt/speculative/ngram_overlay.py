"""Prompt-lookup drafts on top of DFlash (greedy batches only).

Agentic coding outputs often copy text already in the conversation (file contents, paths, identifiers). For each
request, if the last NGRAM_K tokens also occur earlier in the request's own tokens (prompt and output), the 7
tokens that followed that earlier occurrence replace DFlash's draft. Verification is unchanged: under greedy
sampling only tokens equal to the target's argmax are accepted, so outputs are identical; only the number of
accepted tokens per step can change. Drafts use only the request's own tokens, as the serving rules allow.

State: a GPU token history per request-pool slot, kept exact without host syncs: prompts are copied in at
prefill, `append` writes each verify step's committed tokens, and `propose` writes the step's current token.
Both kernels are single Triton launches per step.
"""

import os

import torch
import triton
import triton.language as tl

NGRAM_K = int(os.environ.get("SGLANG_DFLASH_NGRAM_K", "12"))         # suffix length that must match
NGRAM_WINDOW = int(os.environ.get("SGLANG_DFLASH_NGRAM_WINDOW", "65536"))  # how far back to search


def enabled() -> bool:
    return os.environ.get("SGLANG_DFLASH_NGRAM", "1") != "0"


@triton.jit
def _ngram_propose_kernel(hist_ptr, hist_stride, pool_idx_ptr, cur_ptr, block_ptr, block_stride, window,
                          K: tl.constexpr, DRAFT: tl.constexpr, DP: tl.constexpr, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    r = tl.load(pool_idx_ptr + b).to(tl.int64)
    cur = tl.load(cur_ptr + b).to(tl.int64)          # position of the block's token 0 (the current last token)
    if (cur < 0) | (cur >= hist_stride):
        return
    row = hist_ptr + r * hist_stride
    b_row = block_ptr + b * block_stride
    tok0 = tl.load(b_row).to(tl.int32)
    tl.store(row + cur, tok0)
    if cur >= 2:
        # Longest-suffix match (up to K history tokens) + DFlash-guided anchor (d1, d2).
        # Unconditional override requires k_back == K; shorter suffixes (k_back >= 2)
        # require agreement with DFlash's top draft token d1 (and/or d2) so token 1 is
        # never clobbered while slots 2..DRAFT get the exact continuation.
        # A match may end anywhere before cur. With period p = cur - e < DRAFT the continuation is an
        # overlapping copy (hist[x] = hist[x - p] for x > cur), so follower i is hist[e + 1 + i % p] and never
        # lies past cur; such matches need the full K suffix. hist[cur] is tok0, taken from the register rather
        # than reloaded: the store above is not ordered before other lanes' loads.
        sv0 = tok0
        sv1 = tl.load(row + cur - 1)
        d1 = tl.load(b_row + 1).to(tl.int32)
        d2 = tl.load(b_row + 2, mask=(DRAFT >= 2), other=-2).to(tl.int32)
        lo = tl.maximum(cur - window, 1)
        best = tl.full((), -1, tl.int64)
        max_key = tl.full((), ((K + 2) * 4 + 2) * 2 + 1, tl.int64) << 32
        start = cur - 1
        while (start >= lo) & (best < max_key):
            e = start - tl.arange(0, BLOCK).to(tl.int64)
            ok = e >= lo
            p = tl.maximum(cur - e, 1)
            # Loads are masked on the 2-token match only (not on the running match), so they do not chain.
            hv0 = tl.load(row + e, mask=ok, other=-1)
            hv1 = tl.load(row + e - 1, mask=ok, other=-1)
            m2 = ok & (hv0 == sv0) & (hv1 == sv1)
            still = m2
            k_back = tl.where(m2, 2, 0).to(tl.int64)
            if tl.max(m2.to(tl.int32), axis=0) > 0:
                for t in tl.static_range(2, K):
                    has_t = (cur >= t) & (e >= t)
                    sv_t = tl.load(row + cur - t, mask=(cur >= t), other=-2)
                    hv_t = tl.load(row + e - t, mask=m2 & has_t, other=-1)
                    still = still & has_t & (hv_t == sv_t)
                    k_back = tl.where(still, t + 1, k_back)
            pos1 = e + 1
            pos2 = tl.where(p > 1, e + 2, e + 1)  # e + 1 + 1 % p
            h1 = tl.where(pos1 == cur, tok0, tl.load(row + pos1, mask=m2 & (pos1 < cur), other=-1))
            h2 = tl.where(pos2 == cur, tok0, tl.load(row + pos2, mask=m2 & (pos2 < cur), other=-1))
            f1 = m2 & (h1 == d1)
            f2 = f1 & (h2 == d2)
            k_fwd = tl.where(f2, 2, tl.where(f1, 1, 0)).to(tl.int64)
            total_len = k_back + k_fwd
            full = (p >= DRAFT).to(tl.int64)
            valid = (k_back >= K) | ((k_fwd >= 1) & (total_len >= 4) & (full == 1))
            # At equal match quality prefer DRAFT real followers over a periodic extension, then the latest e.
            score = tl.where(valid, (((total_len * 4 + k_fwd) * 2 + full) << 32) | e, -1)
            blk_best = tl.max(score, axis=0)
            best = tl.maximum(best, blk_best)
            start -= BLOCK
        if best >= 0:
            best_e = best & 0x7FFFFFFF
            d = tl.arange(0, DP)
            pos = best_e + 1 + d % (cur - best_e)
            follow = tl.where(pos == cur, tok0, tl.load(row + pos, mask=(d < DRAFT) & (pos < cur), other=0))
            tl.store(b_row + 1 + d, follow.to(tl.int64), mask=d < DRAFT)


@triton.jit
def _ngram_append_kernel(hist_ptr, hist_stride, pool_idx_ptr, cur_ptr, tok0_ptr, tok0_stride, out_ptr, out_stride,
                         commit_ptr, N: tl.constexpr):
    b = tl.program_id(0)
    r = tl.load(pool_idx_ptr + b).to(tl.int64)
    cur = tl.load(cur_ptr + b).to(tl.int64)
    if (cur < 0) | (cur >= hist_stride):
        return
    row = hist_ptr + r * hist_stride
    tl.store(row + cur, tl.load(tok0_ptr + b * tok0_stride).to(tl.int32))
    n = tl.load(commit_ptr + b)
    i = tl.arange(0, N)
    ok = (i < n) & (cur + 1 + i < hist_stride)
    tok = tl.load(out_ptr + b * out_stride + i, mask=ok, other=0)
    tl.store(row + cur + 1 + i, tok.to(tl.int32), mask=ok)


class NgramOverlay:
    def __init__(self, pool_size: int, max_len: int, block_size: int, device):
        self.block_size = int(block_size)
        self.draft = self.block_size - 1
        self.max_len = int(max_len) + self.block_size + 1
        self.hist = torch.full((int(pool_size), self.max_len), -1, dtype=torch.int32, device=device)
        self._slot_owner = {}
        self._disabled = False

    def write_prompts(self, reqs, req_pool_indices) -> None:
        """At prefill: copy each new request's known tokens (prompt, and outputs of a resumed request)."""
        if self._disabled:
            return
        try:
            idx = req_pool_indices.tolist() if torch.is_tensor(req_pool_indices) else list(req_pool_indices)
            for req, r in zip(reqs, idx):
                r = int(r)
                toks = list(req.origin_input_ids) + list(req.output_ids)
                n = min(len(toks), self.max_len)
                owner_key = (req.rid, n)
                if self._slot_owner.get(r) == owner_key:
                    continue
                if n:
                    self.hist[r, :n].copy_(torch.tensor(toks[:n], dtype=torch.int32), non_blocking=True)
                self._slot_owner[r] = owner_key
        except Exception:
            self._disabled = True

    def propose(self, req_pool_indices: torch.Tensor, cur: torch.Tensor, block: torch.Tensor) -> None:
        """block [bs, block_size] int64: token 0 is the current token; tokens 1.. are DFlash's draft, replaced
        in place where the last NGRAM_K tokens occurred before with block_size - 1 known followers."""
        bs = block.shape[0]
        if bs == 0 or self._disabled:
            return
        try:
            _ngram_propose_kernel[(bs,)](self.hist, self.hist.stride(0), req_pool_indices, cur, block, block.stride(0),
                                         NGRAM_WINDOW, K=NGRAM_K, DRAFT=self.draft,
                                         DP=triton.next_power_of_2(self.draft), BLOCK=1024)
        except Exception:
            self._disabled = True

    def append(self, req_pool_indices: torch.Tensor, cur: torch.Tensor, tok0: torch.Tensor, out_tokens: torch.Tensor,
               commit_lens: torch.Tensor) -> None:
        """After verify: token 0 at cur, then the commit_lens committed tokens at cur + 1 ..."""
        bs = out_tokens.shape[0]
        if bs == 0 or self._disabled:
            return
        try:
            _ngram_append_kernel[(bs,)](self.hist, self.hist.stride(0), req_pool_indices, cur, tok0, tok0.stride(0),
                                        out_tokens, out_tokens.stride(0), commit_lens, N=triton.next_power_of_2(out_tokens.shape[1]))
        except Exception:
            self._disabled = True
