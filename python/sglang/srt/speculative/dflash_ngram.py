"""Prompt-lookup chains for DFLASH, drawn from each request's own tokens.

DFLASH verifies one linear block per request: the bonus token plus
``block_size - 1`` drafted tokens. For every request this module also finds the
longest earlier occurrence of the request's current suffix in its own token
history (prompt and generated tokens) and takes the tokens that followed it as
an alternative chain.

Only one chain fits the verify block, so a small online gate picks it. Each
request has its own gate (reset when its slot gets a new request): a saturating
counter per (match-length bucket, first tokens agree) cell, so one request's
drafting never depends on another request.
After each verify, comparing the chain that was not verified against the
committed tokens tells exactly whether it would have accepted more, fewer or
the same number of tokens, so the gate learns from every step without
exploration. A request's gate starts from a fixed prior: +1 in the cells of
matches of at least GATE_PRIOR_MATCH tokens (the lookup chain is tried first
there), zero elsewhere (the DFLASH chain is kept until the lookup chain has
been winning in that cell).

Verification is untouched: the target model still checks every proposed token
and commits its own greedy choices through the same code as for the drafter's
blocks; a chain only changes which tokens are verified. Everything runs on the device without host syncs, and all
tensor-parallel ranks compute the same decisions from the same inputs.
"""

from __future__ import annotations

from array import array
from typing import List, Sequence

import numpy as np
import torch
import triton
import triton.language as tl

from sglang.srt.utils.common import is_pin_memory_available

# Matches are measured up to this many tokens.
MAX_MATCH = 64
# Lower edges of the match-length buckets of the gate.
MATCH_BUCKET_EDGES = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)
GATE_LIMIT = 32
# A request's gate starts at +1 in the cells of matches at least this long.
GATE_PRIOR_MATCH = 8
_SEARCH_CHUNK = 1024


@triton.jit
def _ngram_select(
    tokens_ptr,
    tokens_stride,
    req_pool_indices_ptr,
    prefix_lens_ptr,
    bid,
    best,
    chain_ptr,
    chain_stride,
    other_ptr,
    other_stride,
    cell_ptr,
    used_ptr,
    gate_ptr,
    gate_stride,
    edges_ptr,
    num_edges,
    unused_cell,
    NUM_DRAFT: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    """Build the lookup chain from the best match, let the gate choose, write the
    chosen chain into the verify block and keep the other one for the update."""
    p = tl.load(prefix_lens_ptr + bid).to(tl.int64)
    req = tl.load(req_pool_indices_ptr + bid).to(tl.int64)
    row = tokens_ptr + req * tokens_stride
    chain_row = chain_ptr + bid * chain_stride
    bonus = tl.load(chain_row).to(tl.int64)

    found = best >= 0
    match_len = tl.where(found, best >> 32, 0)
    q = tl.where(found, best & 0xFFFFFFFF, 0)
    # A match close to the end continues periodically: past the bonus token the
    # history repeats with period p - q.
    period = tl.maximum(p - q, 1)
    offs = tl.arange(0, BLOCK_D).to(tl.int64)
    dmask = offs < NUM_DRAFT
    idx = tl.where(q + 1 + offs <= p, q + 1 + offs, q + 1 + offs % period)
    looked = tl.load(row + idx, mask=dmask & found & (idx < p), other=0).to(tl.int64)
    lookup = tl.where(idx == p, bonus, looked)
    drafted = tl.load(chain_row + 1 + offs, mask=dmask, other=0)

    agree = tl.sum(tl.where((offs == 0) & (lookup == drafted), 1, 0), axis=0)
    eoffs = tl.arange(0, BLOCK_E)
    edges = tl.load(edges_ptr + eoffs, mask=eoffs < num_edges, other=1 << 30)
    bucket = tl.sum((edges <= match_len).to(tl.int32), axis=0)
    cell = (bucket + agree * (num_edges + 1)).to(tl.int32)
    score = tl.load(gate_ptr + req * gate_stride + cell)
    # Only ever propose real token ids (unfilled history slots hold -1).
    complete = tl.min(tl.where(dmask, lookup, 0), axis=0) >= 0
    use = found & complete & (score > 0)

    tl.store(chain_row + 1 + offs, lookup, mask=dmask & use)
    tl.store(
        other_ptr + bid * other_stride + offs,
        tl.where(use, drafted, lookup),
        mask=dmask,
    )
    tl.store(cell_ptr + bid, tl.where(found, cell, unused_cell))
    tl.store(used_ptr + bid, use.to(tl.int32))


@triton.jit(do_not_specialize=["num_chunks"])
def _ngram_propose_kernel(
    tokens_ptr,
    tokens_stride,
    req_pool_indices_ptr,
    prefix_lens_ptr,
    chain_ptr,
    chain_stride,
    best_ptr,
    arrived_ptr,
    num_chunks,
    other_ptr,
    other_stride,
    cell_ptr,
    used_ptr,
    gate_ptr,
    gate_stride,
    edges_ptr,
    num_edges,
    unused_cell,
    MAX_MATCH_LEN: tl.constexpr,
    CHUNK: tl.constexpr,
    NUM_DRAFT: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    """Grid (request, chunk of earlier positions q). Each program finds the longest
    match of the history ending at q with the history ending at the bonus token,
    packed as (match_len << 32) | q, and folds it into the request's running max
    (longest, then most recent). The last program of a request to arrive builds
    the chain and resets the request's max and arrival count for the next step."""
    bid = tl.program_id(0)
    cid = tl.program_id(1)
    p = tl.load(prefix_lens_ptr + bid).to(tl.int64)
    req = tl.load(req_pool_indices_ptr + bid).to(tl.int64)
    row = tokens_ptr + req * tokens_stride
    bonus = tl.load(chain_ptr + bid * chain_stride).to(tl.int32)

    q = cid * CHUNK + tl.arange(0, CHUNK).to(tl.int64)
    valid = q < p
    tok = tl.load(row + q, mask=valid, other=-1)
    alive = valid & (tok == bonus)
    match_len = alive.to(tl.int32)
    n_alive = tl.sum(alive.to(tl.int32), axis=0)
    j = 1
    while (n_alive > 0) & (j < MAX_MATCH_LEN):
        ref = tl.load(row + tl.maximum(p - j, 0))
        m = alive & (q >= j) & (p >= j)
        tok = tl.load(row + q - j, mask=m, other=-1)
        alive = m & (tok == ref)
        match_len += alive.to(tl.int32)
        n_alive = tl.sum(alive.to(tl.int32), axis=0)
        j += 1
    key = tl.where(match_len > 0, (match_len.to(tl.int64) << 32) | q, -1)
    tl.atomic_max(best_ptr + bid, tl.max(key, axis=0))
    # acq_rel: the last arrival sees every program's max.
    if tl.atomic_add(arrived_ptr + bid, 1) == num_chunks - 1:
        best = tl.atomic_xchg(best_ptr + bid, -1)
        tl.atomic_xchg(arrived_ptr + bid, 0)
        _ngram_select(
            tokens_ptr,
            tokens_stride,
            req_pool_indices_ptr,
            prefix_lens_ptr,
            bid,
            best,
            chain_ptr,
            chain_stride,
            other_ptr,
            other_stride,
            cell_ptr,
            used_ptr,
            gate_ptr,
            gate_stride,
            edges_ptr,
            num_edges,
            unused_cell,
            NUM_DRAFT,
            BLOCK_D,
            BLOCK_E,
        )


@triton.jit(do_not_specialize=["bs"])
def _ngram_commit_kernel(
    tokens_ptr,
    tokens_stride,
    tokens_width,
    req_pool_indices_ptr,
    prefix_lens_ptr,
    chain_ptr,
    chain_stride,
    out_tokens_ptr,
    out_tokens_stride,
    accept_lens_ptr,
    other_ptr,
    other_stride,
    used_ptr,
    cell_ptr,
    gate_ptr,
    gate_stride,
    bs,
    num_cells,
    gate_limit,
    BLOCK_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCK_B: tl.constexpr,
    UPDATE_GATE: tl.constexpr,
):
    """One program for the whole batch. Appends each request's bonus token and
    committed block to its history row (tokens past the commit length are
    rewritten by the next step before any read). With UPDATE_GATE, scores the
    unverified chain against the committed tokens -- +1 if the lookup chain would
    have accepted more, -1 if fewer -- and adds it, saturating, to the step's
    cell of the request's own gate row (requests occupy distinct slots, so the
    rows are independent and the result is identical on all ranks)."""
    offs = tl.arange(0, BLOCK)
    bmask = offs < BLOCK_SIZE
    for b0 in range(0, bs, BLOCK_B):
        rows = b0 + tl.arange(0, BLOCK_B)
        rmask = rows < bs
        p = tl.load(prefix_lens_ptr + rows, mask=rmask, other=0).to(tl.int64)
        req = tl.load(req_pool_indices_ptr + rows, mask=rmask, other=0).to(tl.int64)
        row = tokens_ptr + req * tokens_stride
        bonus = tl.load(chain_ptr + rows * chain_stride, mask=rmask, other=0)
        tl.store(row + p, bonus.to(tl.int32), mask=rmask & (p < tokens_width))
        omask = rmask[:, None] & bmask[None, :]
        out = tl.load(
            out_tokens_ptr + rows[:, None] * out_tokens_stride + offs[None, :],
            mask=omask,
            other=0,
        )
        pos = p[:, None] + 1 + offs[None, :]
        tl.store(
            row[:, None] + pos, out.to(tl.int32), mask=omask & (pos < tokens_width)
        )
        if UPDATE_GATE:
            accepted = tl.load(accept_lens_ptr + rows, mask=rmask, other=0).to(tl.int32)
            # The unverified chain is checked as far as the committed tokens reach.
            limit = tl.minimum(accepted + 1, BLOCK_SIZE - 1)
            other = tl.load(
                other_ptr + rows[:, None] * other_stride + offs[None, :],
                mask=rmask[:, None] & (offs < BLOCK_SIZE - 1)[None, :],
                other=0,
            )
            miss = (other != out) & (offs[None, :] < limit[:, None])
            other_len = tl.min(tl.where(miss, offs[None, :], limit[:, None]), axis=1)
            # The other chain accepts more iff it matched one past the verified one.
            more = (other_len == accepted + 1).to(tl.int32)
            less = (other_len < accepted).to(tl.int32)
            used = tl.load(used_ptr + rows, mask=rmask, other=0)
            delta = tl.where(used != 0, less - more, more - less)
            cell = tl.load(cell_ptr + rows, mask=rmask, other=num_cells)
            gmask = rmask & (cell < num_cells)
            gate = gate_ptr + req * gate_stride + cell
            score = tl.load(gate, mask=gmask, other=0) + delta
            score = tl.minimum(tl.maximum(score, -gate_limit), gate_limit)
            tl.store(gate, score, mask=gmask)


class DFlashNgramProposer:
    """Per-request token history and gate; see the module docstring."""

    def __init__(
        self,
        *,
        num_slots: int,
        max_context_len: int,
        block_size: int,
        device: torch.device | str,
    ):
        self.block_size = int(block_size)
        self.device = device
        # Room for one verify block past the context limit.
        self.width = int(max_context_len) + 2 * self.block_size
        self.tokens = torch.full(
            (int(num_slots), self.width), -1, dtype=torch.int32, device=device
        )
        self.num_edges = len(MATCH_BUCKET_EDGES)
        self.edges = torch.tensor(MATCH_BUCKET_EDGES, dtype=torch.int32, device=device)
        num_cells = 2 * (self.num_edges + 1)
        self.unused_cell = num_cells
        # One gate row per request slot; record_prefill resets a slot's row to the prior for a new request.
        first = sum(edge <= GATE_PRIOR_MATCH for edge in MATCH_BUCKET_EDGES)
        prior = [int(cell % (self.num_edges + 1) >= first) for cell in range(num_cells)] + [0]
        self._gate_prior = torch.tensor(prior, dtype=torch.int32, device=device)
        self.gate = self._gate_prior.repeat(int(num_slots), 1)
        self._cap = 0
        self._other = None
        self._cell = None
        self._used = None
        self._best = None
        self._arrived = None
        self._owner: dict = {}
        self._pin = is_pin_memory_available(device)
        self._proposed = False
        self._warmup()

    def _warmup(self) -> None:
        """Compile the kernels at startup instead of on the first decode step.
        Uses slot 0 (the pool's padding slot) and restores the state."""
        chain = torch.zeros((1, self.block_size), dtype=torch.int64, device=self.device)
        slot = torch.zeros((1,), dtype=torch.int64, device=self.device)
        lens = torch.ones((1,), dtype=torch.int64, device=self.device)
        self.propose(chain, slot, lens, 1)
        self.commit(chain, slot, lens, chain, lens.to(torch.int32))
        self.tokens[0].fill_(-1)
        self.gate.copy_(self._gate_prior.expand_as(self.gate))

    def _ensure(self, bs: int) -> None:
        if bs <= self._cap:
            return
        cap = max(bs, 2 * self._cap, 32)
        dev = self.device
        self._other = torch.zeros((cap, self.block_size - 1), dtype=torch.int64, device=dev)
        self._cell = torch.full((cap,), self.unused_cell, dtype=torch.int64, device=dev)
        self._used = torch.zeros((cap,), dtype=torch.int32, device=dev)
        # Per-request running max and arrival count of the propose kernel; the
        # last program of each request resets them.
        self._best = torch.full((cap,), -1, dtype=torch.int64, device=dev)
        self._arrived = torch.zeros((cap,), dtype=torch.int32, device=dev)
        self._cap = cap

    def record_prefill(
        self,
        reqs: Sequence,
        prefix_lens: Sequence[int],
        extend_lens: Sequence[int],
    ) -> None:
        """Copy the tokens a prefill (chunk) covers into each request's row; the
        whole prefix too when the row last belonged to another request."""
        for req, prefix_len, extend_len in zip(reqs, prefix_lens, extend_lens):
            slot = req.kv.req_pool_idx
            if slot is None:
                continue
            ids = getattr(req, "full_untruncated_fill_ids", None)
            if ids is None or len(ids) == 0:
                ids = array("q", list(req.origin_input_ids) + list(req.output_ids))
            start = int(prefix_len)
            if self._owner.get(slot) != req.rid:
                self._owner[slot] = req.rid
                start = 0
                self.gate[slot].copy_(self._gate_prior)
            end = min(int(prefix_len) + int(extend_len), len(ids), self.width)
            if end <= start:
                continue
            if isinstance(ids, array) and ids.itemsize == 8:
                src = np.frombuffer(ids, dtype=np.int64, count=end - start, offset=start * 8)
            else:
                src = np.asarray(ids[start:end], dtype=np.int64)
            host = torch.empty((end - start,), dtype=torch.int32, pin_memory=self._pin)
            host.numpy()[:] = src
            del src
            self.tokens[slot, start:end].copy_(host, non_blocking=self._pin)

    def propose(
        self,
        chain: torch.Tensor,
        req_pool_indices: torch.Tensor,
        prefix_lens: torch.Tensor,
        max_prefix_len: int,
    ) -> None:
        """Maybe replace ``chain[:, 1:]`` (the DFLASH drafts) by the lookup chain.

        ``chain`` is the [bs, block_size] verify block with the bonus token in
        column 0; ``max_prefix_len`` is a host-side upper bound on prefix_lens.
        """
        bs = int(chain.shape[0])
        self._proposed = False
        if bs == 0:
            return
        self._ensure(bs)
        num_chunks = max(
            1, triton.cdiv(min(int(max_prefix_len), self.width), _SEARCH_CHUNK)
        )
        _ngram_propose_kernel[(bs, num_chunks)](
            self.tokens,
            self.tokens.stride(0),
            req_pool_indices,
            prefix_lens,
            chain,
            chain.stride(0),
            self._best,
            self._arrived,
            num_chunks,
            self._other,
            self._other.stride(0),
            self._cell,
            self._used,
            self.gate,
            self.gate.stride(0),
            self.edges,
            self.num_edges,
            self.unused_cell,
            MAX_MATCH_LEN=MAX_MATCH,
            CHUNK=_SEARCH_CHUNK,
            NUM_DRAFT=self.block_size - 1,
            BLOCK_D=triton.next_power_of_2(self.block_size),
            BLOCK_E=triton.next_power_of_2(self.num_edges),
            num_warps=4,
        )
        self._proposed = True

    def commit(
        self,
        chain: torch.Tensor,
        req_pool_indices: torch.Tensor,
        prefix_lens: torch.Tensor,
        out_tokens: torch.Tensor,
        accept_lens: torch.Tensor,
    ) -> None:
        """Record the verified step: history rows always, the gate if this step
        was proposed by ``propose``."""
        bs = int(chain.shape[0])
        if bs == 0:
            return
        self._ensure(bs)
        update = self._proposed
        self._proposed = False
        _ngram_commit_kernel[(1,)](
            self.tokens,
            self.tokens.stride(0),
            self.width,
            req_pool_indices,
            prefix_lens,
            chain,
            chain.stride(0),
            out_tokens,
            out_tokens.stride(0),
            accept_lens,
            self._other,
            self._other.stride(0),
            self._used,
            self._cell,
            self.gate,
            self.gate.stride(0),
            bs,
            self.unused_cell,
            GATE_LIMIT,
            BLOCK_SIZE=self.block_size,
            BLOCK=triton.next_power_of_2(self.block_size),
            BLOCK_B=32,
            UPDATE_GATE=update,
            num_warps=4,
        )


def max_prefix_len_bound(
    seq_lens_cpu: torch.Tensor | None,
    reserved_lens_cpu: torch.Tensor | None,
    reqs: List,
    block_size: int,
) -> int:
    """Host upper bound on the device prefix lengths of a decode step. The host
    copy of the committed lengths may lag the device by one step."""
    if reserved_lens_cpu is not None and reserved_lens_cpu.numel() > 0:
        return int(reserved_lens_cpu.max())
    if seq_lens_cpu is not None and seq_lens_cpu.numel() > 0:
        return int(seq_lens_cpu.max()) + 2 * int(block_size)
    return max(int(r.kv.kv_allocated_len) for r in reqs) + 2 * int(block_size)
