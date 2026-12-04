"""Conversation prompt-lookup proposals mixed into DFlash's sampled draft block.

DFlash drafts the 7 tokens after the bonus token in one parallel pass, and the
selector samples them along a lattice path. Its per-position proposal ``q`` is
a sparse distribution over 16 candidate ids. In agentic coding a lot of the
output copies spans that already sit in the conversation (file contents, tool
output, earlier edits). There the target is close to deterministic, while the
draft's later block positions are diffuse, so the chain usually breaks early.

This module keeps every request's token history on the GPU, finds the longest
and most recent earlier occurrence of the context suffix (prompt lookup, i.e.
n-grams from the request itself), and turns each draft position into the
mixture proposal

    r_i = lam * delta(g_i) + (1 - lam) * q_i

where ``g_i`` is the token that followed the earlier occurrence. The drafted
token is ``g_i`` with probability ``lam`` and the selector's own sample
otherwise, and ``r_i`` replaces ``q_i`` in the verify. Speculative sampling
stays exact for any proposal that is fixed before the target's coins are
drawn and from which the drafted token was actually sampled, so the output
distribution is unchanged; only the acceptance length moves.

Everything runs on the device with fixed-size launches: no host syncs, so the
overlap scheduler is unaffected. Prompt tokens are staged once per prefill
chunk through pinned memory; decode commits are written by a small kernel.

Gates (all must hold for position i):
  * the suffix match length m >= min_match (lam grows with m, up to lam_max);
  * g_i is one of the selector's 16 candidates for position i, with
    q_i(g_i) >= tau, so a copy the drafter rules out entirely is not forced;
  * every earlier position of the block drafted its copy token, so g_i is
    still the continuation of what was actually drafted.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import numpy as np
import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

# Score layout: match length in the high bits, end position in the low 18 bits
# (positions are < 2**18 = 262144 > the 131072-token context).
_POS_BITS = 18
_POS_MASK = (1 << _POS_BITS) - 1


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def prompt_lookup_enabled() -> bool:
    return os.environ.get("SGLANG_DFLASH_PROMPT_LOOKUP", "1") == "1"


@triton.jit
def _pld_search_kernel(
    hist_ptr,
    hist_stride,
    rpi_ptr,
    seq_lens_ptr,
    anchor_ptr,
    anchor_stride,
    best_ptr,
    KMAX: tl.constexpr,
    BLOCK: tl.constexpr,
    NSPLIT: tl.constexpr,
):
    """best[b] = max over end positions p < n of (match_len << 18 | p).

    The context is hist[row, 0:n] followed by the anchor (the bonus token at
    position n). match_len counts how many tokens ending at p equal the
    context's suffix ending at n, capped at KMAX.
    """
    b = tl.program_id(0)
    split = tl.program_id(1)
    row = tl.load(rpi_ptr + b).to(tl.int64)
    n = tl.load(seq_lens_ptr + b).to(tl.int32)
    anchor = tl.load(anchor_ptr + b * anchor_stride).to(tl.int32)
    base = hist_ptr + row * hist_stride

    span = (n + NSPLIT - 1) // NSPLIT
    start = split * span
    end = tl.minimum(start + span, n)
    best = tl.zeros((), dtype=tl.int32)
    for p0 in range(start, end, BLOCK):
        p = p0 + tl.arange(0, BLOCK)
        valid = p < end
        tok0 = tl.load(base + p, mask=valid, other=-1)
        run = valid & (tok0 == anchor)
        m = run.to(tl.int32)
        for t in tl.static_range(1, KMAX):
            s_pos = n - t
            s_ok = s_pos >= 0
            suf = tl.load(base + tl.maximum(s_pos, 0))
            q = p - t
            tok = tl.load(base + q, mask=run & (q >= 0), other=-1)
            run = run & (q >= 0) & (tok == suf) & s_ok
            m += run.to(tl.int32)
        score = tl.where(m > 0, m * (1 << 18) + p, 0)
        best = tl.maximum(best, tl.max(score, axis=0))
    tl.atomic_max(best_ptr + b, best)


@triton.jit
def _pld_apply_kernel(
    best_ptr,
    hist_ptr,
    hist_stride,
    rpi_ptr,
    seq_lens_ptr,
    tok_ptr,
    tok_stride,
    cand_ptr,
    cand_sb,
    cand_sg,
    q_in_ptr,
    qi_sb,
    qi_sg,
    q_out_ptr,
    qo_sb,
    qo_sg,
    coin_ptr,
    coin_stride,
    min_match,
    lam_base,
    lam_step,
    lam_max,
    tau,
    G: tl.constexpr,
    TOPK: tl.constexpr,
):
    """Draft x_i ~ lam * delta(g_i) + (1 - lam) * q_i along the block; write r_i."""
    b = tl.program_id(0)
    best = tl.load(best_ptr + b)
    m = best >> 18
    p = best & ((1 << 18) - 1)
    row = tl.load(rpi_ptr + b).to(tl.int64)
    n = tl.load(seq_lens_ptr + b).to(tl.int32)
    anchor = tl.load(tok_ptr + b * tok_stride).to(tl.int64)
    lam = tl.minimum(lam_max, lam_base + lam_step * (m - min_match).to(tl.float32))
    active = (m >= min_match) & (lam > 0.0)
    lam = tl.where(active, lam, 0.0)
    ks = tl.arange(0, TOPK)

    for i in tl.static_range(1, G + 1):
        gpos = p + i
        in_hist = active & (gpos < n)
        g = tl.load(hist_ptr + row * hist_stride + gpos, mask=in_hist, other=-1).to(
            tl.int64
        )
        g = tl.where(gpos == n, anchor, g)
        g_ok = active & (gpos <= n)

        cands = tl.load(cand_ptr + b * cand_sb + (i - 1) * cand_sg + ks).to(tl.int64)
        q_row = tl.load(q_in_ptr + b * qi_sb + (i - 1) * qi_sg + ks).to(tl.float32)
        hit = (cands == g) & g_ok
        n_hit = tl.sum(hit.to(tl.int32), axis=0)
        q_g = tl.sum(tl.where(hit, q_row, 0.0), axis=0)
        use = g_ok & (n_hit == 1) & (q_g >= tau)

        coin = tl.load(coin_ptr + b * coin_stride + (i - 1))
        y = tl.load(tok_ptr + b * tok_stride + i)
        x = tl.where(use & (coin < lam), g, y)
        r_row = tl.where(use, (1.0 - lam) * q_row + tl.where(hit, lam, 0.0), q_row)
        tl.store(q_out_ptr + b * qo_sb + (i - 1) * qo_sg + ks, r_row)
        tl.store(tok_ptr + b * tok_stride + i, x)
        # The copy continues only while the drafted prefix still matches it.
        active = use & (x == g)


@triton.jit
def _pld_commit_kernel(
    hist_ptr,
    hist_stride,
    hist_width,
    rpi_ptr,
    seq_lens_ptr,
    tok_ptr,
    tok_stride,
    commit_lens_ptr,
    BLOCK: tl.constexpr,
):
    """hist[row, P : P + commit_len] = block tokens [bonus, accepted drafts...]."""
    b = tl.program_id(0)
    row = tl.load(rpi_ptr + b).to(tl.int64)
    start = tl.load(seq_lens_ptr + b).to(tl.int64)
    count = tl.load(commit_lens_ptr + b).to(tl.int64)
    j = tl.arange(0, BLOCK)
    pos = start + j
    mask = (j < count) & (pos < hist_width) & (pos >= 0)
    toks = tl.load(tok_ptr + b * tok_stride + j, mask=mask, other=0)
    tl.store(hist_ptr + row * hist_stride + pos, toks.to(tl.int32), mask=mask)


class DFlashPromptLookup:
    """Per-slot GPU token history plus the propose/commit launches."""

    def __init__(
        self,
        *,
        num_rows: int,
        width: int,
        block_size: int,
        device: torch.device,
    ) -> None:
        self.num_rows = int(num_rows)
        self.width = int(width)
        self.block_size = int(block_size)
        self.device = device
        self.kmax = max(2, _env_int("SGLANG_DFLASH_PLD_KMAX", 8))
        self.min_match = max(1, _env_int("SGLANG_DFLASH_PLD_MIN_MATCH", 4))
        self.lam_base = _env_float("SGLANG_DFLASH_PLD_LAMBDA", 0.5)
        self.lam_step = _env_float("SGLANG_DFLASH_PLD_LAMBDA_STEP", 0.075)
        self.lam_max = min(1.0, _env_float("SGLANG_DFLASH_PLD_LAMBDA_MAX", 0.8))
        self.tau = _env_float("SGLANG_DFLASH_PLD_TAU", 0.02)
        self.nsplit = max(1, _env_int("SGLANG_DFLASH_PLD_SPLITS", 16))
        assert self.width < (1 << _POS_BITS), "context too long for the score layout"
        self.hist = torch.zeros(
            (self.num_rows, self.width), dtype=torch.int32, device=device
        )
        self._best_cap = 0
        self._best: Optional[torch.Tensor] = None
        # Host bookkeeping per slot: which request wrote it, and how far.
        self._owner: list = [None] * self.num_rows
        self._written: list = [0] * self.num_rows
        self._pin = torch.cuda.is_available() and device.type == "cuda"
        logger.info(
            "DFLASH prompt lookup on: kmax=%d min_match=%d lam=%.3f+%.3f*(m-min)<=%.3f "
            "tau=%.3f history=%dx%d int32 (%.1f MB)",
            self.kmax,
            self.min_match,
            self.lam_base,
            self.lam_step,
            self.lam_max,
            self.tau,
            self.num_rows,
            self.width,
            self.num_rows * self.width * 4 / 2**20,
        )

    # ---- prefill: stage the request's tokens [a, end) into its history row ----
    def register_prefill(self, batch) -> None:
        reqs = getattr(batch, "reqs", None)
        prefix_lens = getattr(batch, "prefix_lens", None)
        extend_lens = getattr(batch, "extend_lens", None)
        if not reqs or prefix_lens is None or extend_lens is None:
            return
        pieces = []
        dests = []
        total = 0
        for i, req in enumerate(reqs):
            kv = getattr(req, "kv", None)
            slot = getattr(kv, "req_pool_idx", None)
            if slot is None or not (0 <= slot < self.num_rows):
                continue
            fill = getattr(req, "full_untruncated_fill_ids", None)
            if fill is None:
                continue
            prefix = int(prefix_lens[i])
            end = min(prefix + int(extend_lens[i]), len(fill), self.width)
            owner = req.rid
            written = self._written[slot] if self._owner[slot] == owner else 0
            start = min(written, prefix)
            self._owner[slot] = owner
            if end <= start:
                self._written[slot] = max(start, end)
                continue
            piece = np.asarray(fill[start:end], dtype=np.int64)
            pieces.append(piece)
            dests.append((slot, start, end, total))
            total += end - start
            self._written[slot] = end
        if not pieces:
            return
        host = torch.empty((total,), dtype=torch.int32, pin_memory=self._pin)
        host.copy_(torch.from_numpy(np.concatenate(pieces)))
        dev = host.to(self.device, non_blocking=self._pin)
        for slot, start, end, off in dests:
            self.hist[slot, start:end].copy_(dev[off : off + (end - start)])

    # ---- decode: mix the copy proposal into the drafted block ----
    def propose(
        self,
        *,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        draft_tokens: torch.Tensor,
        candidate_ids: torch.Tensor,
        q_rows: torch.Tensor,
    ) -> torch.Tensor:
        """Rewrites draft_tokens[:, 1:] in place; returns the proposal rows r."""
        bs = int(draft_tokens.shape[0])
        gamma = int(draft_tokens.shape[1]) - 1
        if bs == 0 or gamma <= 0:
            return q_rows
        topk = int(candidate_ids.shape[-1])
        if topk & (topk - 1) or candidate_ids.shape[:2] != (bs, gamma):
            return q_rows
        if self._best is None or self._best_cap < bs:
            self._best_cap = max(bs, 2 * self._best_cap)
            self._best = torch.empty(
                (self._best_cap,), dtype=torch.int32, device=self.device
            )
        best = self._best[:bs]
        best.zero_()
        rpi = req_pool_indices.view(-1)
        lens = seq_lens.view(-1)
        _pld_search_kernel[(bs, self.nsplit)](
            self.hist,
            self.hist.stride(0),
            rpi,
            lens,
            draft_tokens,
            draft_tokens.stride(0),
            best,
            KMAX=self.kmax,
            BLOCK=1024,
            NSPLIT=self.nsplit,
        )
        coins = torch.rand((bs, gamma), dtype=torch.float32, device=self.device)
        r_rows = torch.empty((bs, gamma, topk), dtype=torch.float32, device=self.device)
        _pld_apply_kernel[(bs,)](
            best,
            self.hist,
            self.hist.stride(0),
            rpi,
            lens,
            draft_tokens,
            draft_tokens.stride(0),
            candidate_ids,
            candidate_ids.stride(0),
            candidate_ids.stride(1),
            q_rows,
            q_rows.stride(0),
            q_rows.stride(1),
            r_rows,
            r_rows.stride(0),
            r_rows.stride(1),
            coins,
            coins.stride(0),
            self.min_match,
            self.lam_base,
            self.lam_step,
            self.lam_max,
            self.tau,
            G=gamma,
            TOPK=topk,
        )
        return r_rows

    def commit(
        self,
        *,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        draft_tokens: torch.Tensor,
        commit_lens: torch.Tensor,
    ) -> None:
        bs = int(draft_tokens.shape[0])
        if bs == 0:
            return
        _pld_commit_kernel[(bs,)](
            self.hist,
            self.hist.stride(0),
            self.width,
            req_pool_indices.view(-1),
            seq_lens.view(-1),
            draft_tokens,
            draft_tokens.stride(0),
            commit_lens.view(-1),
            BLOCK=triton.next_power_of_2(int(draft_tokens.shape[1])),
        )

    # ---- startup self-test: compiles the kernels and checks them on row 0 ----
    def self_test(self) -> bool:
        dev = self.device
        gamma = self.block_size - 1
        topk = 16
        if gamma < 2 or self.width < 64:
            return False
        ctx = [100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 200, 201]
        ctx += [100, 101, 102, 103]
        n = len(ctx)
        anchor = 104
        # The suffix 100..103 + anchor 104 last occurred ending at p = 4.
        exp_m = min(5, self.kmax)
        exp_best = (exp_m << _POS_BITS) | 4
        full = ctx + [anchor]
        g = [full[4 + i] if 4 + i <= n else -1 for i in range(1, gamma + 1)]
        try:
            self.hist[0, :n].copy_(torch.tensor(ctx, dtype=torch.int32, device=dev))
            rpi = torch.zeros((1,), dtype=torch.int64, device=dev)
            lens = torch.full((1,), n, dtype=torch.int64, device=dev)
            toks = torch.empty((1, gamma + 1), dtype=torch.int64, device=dev)
            toks[0, 0] = anchor
            toks[0, 1:] = torch.arange(5000, 5000 + gamma, device=dev)
            cand = torch.empty((1, gamma, topk), dtype=torch.int64, device=dev)
            q = torch.full((1, gamma, topk), 0.5 / (topk - 1), device=dev)
            q[:, :, 0] = 0.5
            for i in range(gamma):
                cand[0, i, 0] = g[i]
                cand[0, i, 1:] = torch.arange(
                    6000 + i * topk, 6000 + i * topk + topk - 1, device=dev
                )
            y = toks[0, 1:].clone()
            r = self.propose(
                req_pool_indices=rpi,
                seq_lens=lens,
                draft_tokens=toks,
                candidate_ids=cand,
                q_rows=q,
            )
            best = int(self._best[0].item())
            if best != exp_best:
                logger.warning("DFLASH prompt lookup self-test: best %d != %d", best, exp_best)
                return False
            m = exp_m
            lam = min(self.lam_max, self.lam_base + self.lam_step * (m - self.min_match))
            active = m >= self.min_match and lam > 0
            x = toks[0, 1:].tolist()
            r_h = r[0].tolist()
            q_h = q[0].tolist()
            for i in range(gamma):
                use = active and g[i] >= 0 and q_h[i][0] >= self.tau
                if use:
                    exp_r = [(1 - lam) * v for v in q_h[i]]
                    exp_r[0] += lam
                    ok_tok = x[i] in (g[i], int(y[i]))
                else:
                    exp_r = q_h[i]
                    ok_tok = x[i] == int(y[i])
                if not ok_tok or max(abs(a - b) for a, b in zip(r_h[i], exp_r)) > 1e-5:
                    logger.warning("DFLASH prompt lookup self-test: position %d mismatch", i)
                    return False
                active = use and x[i] == g[i]
            commit = torch.full((1,), 3, dtype=torch.int32, device=dev)
            self.commit(
                req_pool_indices=rpi, seq_lens=lens, draft_tokens=toks, commit_lens=commit
            )
            got = self.hist[0, n : n + 3].tolist()
            if got != [int(v) for v in toks[0, :3].tolist()]:
                logger.warning("DFLASH prompt lookup self-test: commit mismatch")
                return False
            return True
        except Exception as e:  # noqa: BLE001 - any failure just disables the feature
            logger.warning("DFLASH prompt lookup self-test failed: %s", e)
            return False
        finally:
            self.hist[0].zero_()
            self._owner[0] = None
            self._written[0] = 0
