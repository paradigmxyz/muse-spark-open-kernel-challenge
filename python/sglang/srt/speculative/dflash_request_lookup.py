# Modified by EdDiboi, 2026-11-05: new file. Request-local lookup drafting grafted
# onto the DFlash chain (prompt lookup over each request's own token history).
# Modified by EdDiboi, 2026-11-07: G2, rank history matches by agreement with the
# DFlash drafts first, then match length, then recency (int32 key, 23 position bits).
# Modified by EdDiboi, 2026-11-09: port to 297e54fd, exclude newer masks, fail closed on TP faults.
# Modified by EdDiboi, 2026-11-12: periodic rank-0 usage line (host counters, one sampled read).
# Modified by EdDiboi, 2026-11-12: greedy batches that return logprobs may graft too.
# Modified by EdDiboi, 2026-11-12: repeat the startup state at the first prefill batch.
# Modified by EdDiboi, 2026-11-13: reset a row's score without a host sync.
# Modified by EdDiboi, 2026-11-13: repeat the row-split note at the first prefill batch.
# Modified by EdDiboi, 2026-11-13: repeat the LayerNorm SP note at the first prefill.
# Modified by EdDiboi, 2026-11-13: repeat the EP expert re-placement note there too.
# Modified by EdDiboi, 2026-11-13: repeat the SP symm-mem note at the first prefill.
# Modified by EdDiboi, 2026-11-13: repeat the column-split and fused KV store notes.
"""Request-local lookup drafting for DFlash.

DFlash proposes ``block_size - 1`` tokens per step from a drafter that only
attends to a short window. Agentic and coding traffic copies long spans of its
own context (file text, tool output, identifiers), which a lookup over the
request's own tokens predicts well. This module keeps, per request slot, the
request's token ids on the device, finds matches of the current context tail
in them, and grafts the continuation of the best one onto the DFlash chain
before the target verifies it. Among all matches of at least ``KEY_MIN``
tokens the best one agrees longest with the DFlash drafts (its continuation's
common prefix with ``d``), then is the longest match, then the most recent.
The verify shape (``[bs, block_size]`` linear chain) does not change.

Losslessness: it is only used for batches whose verification is the greedy
prefix match against the target argmax. Every emitted token is then the
target's greedy token whatever was proposed, so only the number of accepted
tokens per step changes. Batches that sample, use grammars, custom logit
processors or output-dependent penalties keep the stock chain.

Merge policy per row, with ``d`` the DFlash drafts and ``l`` the lookup
continuation (both ``block_size - 1`` long) and ``q`` their common prefix:

* no match of at least ``KEY_MIN`` tokens, or ``q`` covers the whole chain:
  stock chain;
* ``q >= 1`` (DFlash agrees the copy is happening): keep ``d[:q]``, take
  ``l[q:]``;
* ``q == 0``: replace the whole chain only if the match is at least
  ``OVERRIDE_MIN_MATCH`` tokens long.

A per-request score arbitrates: at the first slot where ``d`` and ``l`` differ
the verified target token shows which source was right (for grafted and for
stock rows alike), and grafting pauses while the request's score is negative.

All state is on the device, indexed by ``req_pool_idx``; every step runs three
small Triton kernels with no host synchronization. Contents of the history
only affect proposals, never outputs.
"""

from __future__ import annotations

import logging
import sys
import time
from array import array
from typing import Optional

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

# Shortest suffix match of the context tail (ending at the bonus token) used.
KEY_MIN = 4
# Matches are measured up to this many tokens.
KEY_MAX = 16
# A match at least this long may replace the chain from its first draft slot.
OVERRIDE_MIN_MATCH = 12
# Per-request arbitration score.
SCORE_MIN, SCORE_MAX, SCORE_WIN, SCORE_LOSS = -4, 4, 1, 1
# Packed match = (agreement << (POS_BITS + LEN_BITS)) | (length << POS_BITS) | end
# position, in int32: 3 + 5 + 23 bits, so it stays positive. Agreement is capped at
# _AGREE_MAX (only longer chains than DFlash's 7 drafts hit the cap).
_POS_BITS = 23
_LEN_BITS = 5  # holds lengths up to KEY_MAX
_AGREE_MAX = 7
_MATCH_BLOCK = 1024
_MATCH_SPLITS = 16
# Upper bound on the history table; the width shrinks to fit.
_MAX_HISTORY_BYTES = 256 << 20
_MIN_WIDTH = 4096
_META_COLS = 4  # divergence slot, lookup token, draft token, grafted
# Arbitrary; only turns a hang after a failed self-test into a startup error.
_SELF_TEST_TIMEOUT_S = 120.0
# Decode steps between usage lines on the logging rank.
_STATS_EVERY = 1024
# Modules whose startup_note() the logging rank repeats at the first prefill batch.
_STARTUP_NOTE_MODULES = (
    "sglang.srt.layers.muse_spark.muse_spark_fp4_moe_prefill",
    "sglang.srt.layers.muse_spark.muse_spark_fp4_moe_small",
    "sglang.srt.layers.communication.row_split",
    "sglang.srt.layers.layernorm_sp",
    "sglang.srt.layers.muse_spark.muse_spark_expert_placement",
    "sglang.srt.layers.communication.sp_symm_mem",
    "sglang.srt.layers.communication.muse_spark_gemm_ag",
    "sglang.srt.models.muse_spark",
)


@triton.jit
def _lookup_match_kernel(
    hist_ptr,
    hist_stride,
    num_slots,
    width,
    slots_ptr,
    prefix_ptr,
    tokens_ptr,
    tokens_stride,
    best_ptr,
    N_DRAFT: tl.constexpr,
    KEY_MIN: tl.constexpr,
    KEY_MAX: tl.constexpr,
    POS_BITS: tl.constexpr,
    LEN_BITS: tl.constexpr,
    AGREE_MAX: tl.constexpr,
    BLOCK: tl.constexpr,
    SPLITS: tl.constexpr,
):
    """Atomic max of the packed (agreement, length, end) over ends e <= p - N_DRAFT."""
    row = tl.program_id(0)
    split = tl.program_id(1)
    slot = tl.load(slots_ptr + row).to(tl.int64)
    p = tl.load(prefix_ptr + row).to(tl.int64)
    c0 = tl.load(tokens_ptr + row * tokens_stride).to(tl.int32)
    valid = (slot >= 0) & (slot < num_slots) & (p >= 0) & (p < width)
    p = tl.where(valid, p, 0).to(tl.int32)
    last = tl.where(valid, p - N_DRAFT, -1)
    hist_row = hist_ptr + tl.where(valid, slot, 0) * hist_stride
    best = tl.zeros((BLOCK,), dtype=tl.int32)
    for start in range(split * BLOCK, last + 1, SPLITS * BLOCK):
        e = start + tl.arange(0, BLOCK)
        live = e <= last
        n = tl.zeros((BLOCK,), dtype=tl.int32)
        for j in tl.static_range(KEY_MAX):
            if j == 0:
                key = c0
            else:
                key = tl.load(hist_row + (p - j), mask=p - j >= 0, other=-1)
            ok = live & (e - j >= 0)
            h = tl.load(hist_row + (e - j), mask=ok, other=-1)
            live = ok & (h == key) & (h >= 0) & (p - j >= 0)
            n += live.to(tl.int32)
        found = n >= KEY_MIN
        # Agreement: common prefix of the continuation hist[e+1 ..] (c0 at p, as in
        # the merge) with the drafts tokens[row, 1:]. Skipped by blocks without a match.
        q = tl.zeros((BLOCK,), dtype=tl.int32)
        if tl.max(n, axis=0) >= KEY_MIN:
            alive = found
            for k in tl.static_range(N_DRAFT):
                d_k = tl.load(tokens_ptr + row * tokens_stride + 1 + k)
                pos = e + 1 + k
                h = tl.load(hist_row + pos, mask=alive & (pos < p), other=-1)
                h = tl.where(pos == p, c0, h)
                alive = alive & (h == d_k)
                q += alive.to(tl.int32)
        q = tl.minimum(q, AGREE_MAX)
        packed = tl.where(
            found, (q << (POS_BITS + LEN_BITS)) | (n << POS_BITS) | e, 0
        )
        best = tl.maximum(best, packed)
    tl.atomic_max(best_ptr + row, tl.max(best, axis=0))


@triton.jit
def _lookup_merge_kernel(
    hist_ptr,
    hist_stride,
    num_slots,
    width,
    slots_ptr,
    prefix_ptr,
    tokens_ptr,
    tokens_stride,
    best_ptr,
    score_ptr,
    meta_ptr,
    vocab_size,
    N_DRAFT: tl.constexpr,
    BLOCK_D: tl.constexpr,
    POS_BITS: tl.constexpr,
    LEN_BITS: tl.constexpr,
    OVERRIDE_MIN: tl.constexpr,
    META_COLS: tl.constexpr,
):
    """Graft the lookup continuation into tokens[row, 1:] in place; write meta."""
    row = tl.program_id(0)
    best = tl.load(best_ptr + row)
    tl.store(best_ptr + row, 0)
    slot = tl.load(slots_ptr + row).to(tl.int64)
    p = tl.load(prefix_ptr + row).to(tl.int64)
    valid = (slot >= 0) & (slot < num_slots) & (p >= 0) & (p < width)
    n = (best >> POS_BITS) & ((1 << LEN_BITS) - 1)
    e = (best & ((1 << POS_BITS) - 1)).to(tl.int64)
    has = valid & (n > 0) & (e + N_DRAFT <= p)
    safe_slot = tl.where(valid, slot, 0)
    hist_row = hist_ptr + safe_slot * hist_stride

    offs = tl.arange(0, BLOCK_D)
    in_d = offs < N_DRAFT
    pos = e + 1 + offs
    row_ptr = tokens_ptr + row * tokens_stride
    c0 = tl.load(row_ptr)
    lk = tl.load(hist_row + pos, mask=has & in_d & (pos < p), other=-1).to(tl.int64)
    lk = tl.where(pos == p, c0, lk)
    d = tl.load(row_ptr + 1 + offs, mask=in_d, other=-1)
    q = tl.min(tl.where(in_d & (d != lk), offs, N_DRAFT), axis=0)
    score = tl.load(score_ptr + safe_slot)
    differs = has & (q < N_DRAFT)
    agree = (q >= 1) | (n >= OVERRIDE_MIN)
    # Never graft an id the target cannot embed (a blank -1 or a multimodal pad id).
    bad = in_d & (offs >= q) & ((lk < 0) | (lk >= vocab_size))
    ids_ok = tl.sum(bad.to(tl.int32), axis=0) == 0
    graft = differs & (score >= 0) & agree & ids_ok
    tl.store(row_ptr + 1 + offs, lk, mask=in_d & graft & (offs >= q))

    lk_q = tl.sum(tl.where(offs == q, lk, 0), axis=0)
    d_q = tl.sum(tl.where(offs == q, d, 0), axis=0)
    meta = meta_ptr + row * META_COLS
    tl.store(meta + 0, tl.where(differs, q + 1, 0).to(tl.int64))
    tl.store(meta + 1, lk_q)
    tl.store(meta + 2, d_q)
    tl.store(meta + 3, graft.to(tl.int64))


@triton.jit
def _lookup_record_kernel(
    hist_ptr,
    hist_stride,
    num_slots,
    width,
    slots_ptr,
    prefix_ptr,
    c0_ptr,
    c0_stride,
    out_ptr,
    out_stride,
    commit_ptr,
    score_ptr,
    meta_ptr,
    BLOCK: tl.constexpr,
    HAS_COMMIT: tl.constexpr,
    ARBITRATE: tl.constexpr,
    META_COLS: tl.constexpr,
    SCORE_MIN: tl.constexpr,
    SCORE_MAX: tl.constexpr,
    SCORE_WIN: tl.constexpr,
    SCORE_LOSS: tl.constexpr,
):
    """Write the bonus at p and the committed tokens at p+1.., update the score."""
    row = tl.program_id(0)
    slot = tl.load(slots_ptr + row).to(tl.int64)
    p = tl.load(prefix_ptr + row).to(tl.int64)
    valid = (slot >= 0) & (slot < num_slots) & (p >= 0)
    safe_slot = tl.where(valid, slot, 0)
    hist_row = hist_ptr + safe_slot * hist_stride
    c0 = tl.load(c0_ptr + row * c0_stride)
    tl.store(hist_row + p, c0.to(tl.int32), mask=valid & (p < width))
    if HAS_COMMIT:
        commit = tl.load(commit_ptr + row).to(tl.int64)
        offs = tl.arange(0, BLOCK)
        take = offs < commit
        tok = tl.load(out_ptr + row * out_stride + offs, mask=take, other=0)
        pos = p + 1 + offs
        tl.store(hist_row + pos, tok.to(tl.int32), mask=valid & take & (pos < width))
        if ARBITRATE:
            meta = meta_ptr + row * META_COLS
            g = tl.load(meta + 0)
            known = valid & (g > 0) & (commit >= g)
            t = tl.load(out_ptr + row * out_stride + (g - 1), mask=known, other=-1)
            lk = tl.load(meta + 1)
            dk = tl.load(meta + 2)
            score = tl.load(score_ptr + safe_slot)
            score = tl.where(
                known & (t == lk),
                tl.minimum(score + SCORE_WIN, SCORE_MAX),
                tl.where(
                    known & (t == dk), tl.maximum(score - SCORE_LOSS, SCORE_MIN), score
                ),
            )
            tl.store(score_ptr + safe_slot, score, mask=valid)


def lookup_batch_is_lossless(sampling_info, reqs) -> bool:
    """Host-side flags only: is this batch verified by the plain greedy rule?

    Output-dependent penalties are applied once per verify block, so a different
    block alignment would change them; min-new-tokens is fine while its ban
    covers every token the request can still emit. Stop strings and regexes are
    matched over the tokens accepted in one step, so where a stop lands relative
    to an EOS can depend on the block alignment; those batches keep the stock chain.
    """
    for req in reqs:
        params = req.sampling_params
        if params.stop_strs or params.stop_regex_strs:
            return False
    if sampling_info is None:
        return True
    if not sampling_info.is_all_greedy or sampling_info.has_custom_logit_processor:
        return False
    if (
        getattr(sampling_info, "acc_linear_penalties", None) is not None
        or getattr(sampling_info, "grammar_mask", None) is not None
        or getattr(sampling_info, "logit_bias", None) is not None
        or getattr(sampling_info, "sampling_mask_batch_indices", None) is not None
    ):
        return False
    orchestrator = sampling_info.penalizer_orchestrator
    if orchestrator is None or not orchestrator.is_required:
        return True
    from sglang.srt.sampling.penaltylib.min_new_tokens import (
        BatchedMinNewTokensPenalizer,
    )

    for kind, penalizer in orchestrator.penalizers.items():
        if penalizer.is_prepared() and kind is not BatchedMinNewTokensPenalizer:
            return False
    for req in reqs:
        params = req.sampling_params
        if params.min_new_tokens > 0 and (
            params.max_new_tokens is None
            or params.min_new_tokens < params.max_new_tokens
        ):
            return False
    return True



def _device_fault(device) -> Optional[Exception]:
    """After a failed self-test: None if the device is healthy, else the error to raise.

    A CUDA error is sticky, so the next startup check on this context would fail too
    and name its own switch; a hang would stall startup.
    """
    try:
        done = torch.cuda.Event()
        done.record(torch.cuda.current_stream(device))
        deadline = time.monotonic() + _SELF_TEST_TIMEOUT_S
        while not done.query():
            if time.monotonic() > deadline:
                return RuntimeError(
                    "DFLASH request lookup self-test did not finish in "
                    f"{_SELF_TEST_TIMEOUT_S:.0f} s (device hang)"
                )
            time.sleep(0.001)
        torch.cuda.synchronize(device)
    except Exception as e:  # a sticky CUDA error
        return e
    return None

class DFlashRequestLookup:
    """Per-slot token history on the device plus the graft/record entry points."""

    def __init__(
        self,
        *,
        num_slots: int,
        width: int,
        block_size: int,
        vocab_size: int,
        min_batch_size: int,
        device,
    ):
        self.num_slots = int(num_slots)
        self.vocab_size = int(vocab_size)
        self.min_batch_size = max(1, int(min_batch_size))
        self.broken = False
        self.tp_size = 1  # ranks sharing the drafts; set by maybe_create
        self.log_stats = False  # one rank reports; set by maybe_create
        self._first_batch_logged = False
        self._stats: dict = {}
        self._stats_steps = 0
        # slot -> (rid, id(req)) whose tokens the row holds; never read for another request.
        self._row_owner: dict = {}
        self.width = int(width)
        self.block_size = int(block_size)
        self.n_draft = self.block_size - 1
        self.device = device
        self.hist = torch.zeros(
            (self.num_slots, self.width), dtype=torch.int32, device=device
        )
        self.score = torch.zeros((self.num_slots,), dtype=torch.int32, device=device)
        # Rows of a batch never exceed the slots in use.
        self.best = torch.zeros((self.num_slots,), dtype=torch.int32, device=device)
        self.meta = torch.zeros(
            (self.num_slots, _META_COLS), dtype=torch.int64, device=device
        )

    # --- construction -----------------------------------------------------

    @classmethod
    def maybe_create(
        cls, *, req_to_token_pool, block_size: int, vocab_size: int, device, group=None
    ) -> Optional["DFlashRequestLookup"]:
        """Build, self-test (compiling every kernel) and agree across ``group``.

        Returns None, silently falling back to stock DFlash, when disabled,
        unsupported or when any rank's self-test fails.
        """
        from sglang.srt.environ import envs

        ok = True
        lookup = None
        fault = None
        if not envs.SGLANG_ENABLE_DFLASH_REQUEST_LOOKUP.get():
            ok = False
        elif int(block_size) < 2 or not torch.cuda.is_available():
            ok = False
        else:
            try:
                req_to_token = req_to_token_pool.req_to_token
                num_slots = int(req_to_token.shape[0])
                width = min(int(req_to_token.shape[1]), (1 << _POS_BITS) - 1)
                width = min(width, _MAX_HISTORY_BYTES // (4 * max(num_slots, 1)))
                if width < _MIN_WIDTH:
                    ok = False
                else:
                    lookup = cls(
                        num_slots=num_slots,
                        width=width,
                        block_size=block_size,
                        vocab_size=vocab_size,
                        min_batch_size=envs.SGLANG_DFLASH_REQUEST_LOOKUP_MIN_BS.get(),
                        device=device,
                    )
                    ok = lookup.self_test()
            except Exception as e:
                logger.warning("DFLASH request lookup disabled: %s", e)
                ok = False
                fault = _device_fault(device)
        if group is not None and group.world_size > 1:
            flag = torch.tensor([1 if ok else 0], dtype=torch.int32)
            torch.distributed.all_reduce(
                flag, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group
            )
            ok = bool(flag.item())
        if fault is not None:
            # After the all-reduce, so the other ranks are not left waiting in it.
            logger.error(
                "DFLASH request lookup self-test faulted the CUDA context; restart "
                "with SGLANG_ENABLE_DFLASH_REQUEST_LOOKUP=0"
            )
            raise fault
        if not ok:
            return None
        if group is not None:
            lookup.tp_size = group.world_size
        lookup.log_stats = group is None or group.rank_in_group == 0
        if group is None or group.rank_in_group == 0:
            logger.info(
                "DFLASH request lookup on: %d slots x %d tokens, min batch size %d.",
                lookup.num_slots,
                lookup.width,
                lookup.min_batch_size,
            )
        return lookup


    def self_test(self) -> bool:
        """Run all kernels on a small synthetic history and check the graft."""
        D = self.n_draft
        slot = self.num_slots - 1
        seq = list(range(100, 164))
        # The tail [p-4..p] occurs at 9..13 (continuation seq[14..], which d1 agrees
        # with) and, one token longer, at 24..29 (continuation seq[30..], which it
        # does not). Agreement ranks first, so the older match is grafted.
        p = 40
        seq[p - 4 : p + 1] = seq[9:14]
        seq[24:30] = seq[p - 5 : p + 1]
        fill = torch.tensor(seq[:p], dtype=torch.int32, device=self.device)
        slots = torch.tensor([slot], dtype=torch.int64, device=self.device)
        prefix = torch.tensor([p], dtype=torch.int64, device=self.device)
        self.hist[slot, :p].copy_(fill)
        bonus = torch.tensor([seq[p]], dtype=torch.int64, device=self.device)
        self._record(slots=slots, prefix=prefix, c0=bonus, c0_stride=1)
        drafts = [seq[14]] + [-5] * (D - 1)
        tokens = torch.tensor(
            [[seq[p]] + drafts], dtype=torch.int64, device=self.device
        )
        self._graft(tokens, prefix, slots)
        expect = [seq[p]] + seq[14 : 14 + D]
        got = tokens.cpu().tolist()[0]
        meta = self.meta[0].cpu().tolist()
        commit = torch.tensor([D + 1], dtype=torch.int32, device=self.device)
        out = torch.tensor([seq[14 : 15 + D]], dtype=torch.int64, device=self.device)
        self._record(
            slots=slots,
            prefix=prefix,
            c0=tokens,
            c0_stride=tokens.stride(0),
            out=out,
            commit=commit,
            arbitrate=True,
        )
        score = int(self.score[slot].item())
        # Compile the non-arbitrating variant too; it rewrites the same tokens.
        self._record(
            slots=slots,
            prefix=prefix,
            c0=tokens,
            c0_stride=tokens.stride(0),
            out=out,
            commit=commit,
        )
        row = self.hist[slot, : p + 2 + D].cpu().tolist()
        self.hist[slot].zero_()
        self.score.zero_()
        passed = (
            got == expect
            and meta == [2, seq[15], -5, 1]
            and score == SCORE_WIN
            and row[p] == seq[p]
            and row[p + 1 : p + 2 + D] == seq[14 : 15 + D]
        )
        if not passed:
            logger.warning(
                "DFLASH request lookup self-test failed: %s, want %s, meta %s, score %s",
                got,
                expect,
                meta,
                score,
            )
        return passed

    # --- kernels ----------------------------------------------------------

    def _graft(self, tokens, prefix_lens, req_pool_indices) -> None:
        bs = tokens.shape[0]
        _lookup_match_kernel[(bs, _MATCH_SPLITS)](
            self.hist,
            self.hist.stride(0),
            self.num_slots,
            self.width,
            req_pool_indices,
            prefix_lens,
            tokens,
            tokens.stride(0),
            self.best,
            N_DRAFT=self.n_draft,
            KEY_MIN=KEY_MIN,
            KEY_MAX=KEY_MAX,
            POS_BITS=_POS_BITS,
            LEN_BITS=_LEN_BITS,
            AGREE_MAX=_AGREE_MAX,
            BLOCK=_MATCH_BLOCK,
            SPLITS=_MATCH_SPLITS,
            num_warps=4,
        )
        _lookup_merge_kernel[(bs,)](
            self.hist,
            self.hist.stride(0),
            self.num_slots,
            self.width,
            req_pool_indices,
            prefix_lens,
            tokens,
            tokens.stride(0),
            self.best,
            self.score,
            self.meta,
            self.vocab_size,
            N_DRAFT=self.n_draft,
            BLOCK_D=triton.next_power_of_2(self.n_draft),
            POS_BITS=_POS_BITS,
            LEN_BITS=_LEN_BITS,
            OVERRIDE_MIN=OVERRIDE_MIN_MATCH,
            META_COLS=_META_COLS,
            num_warps=1,
        )

    def _record(
        self, *, slots, prefix, c0, c0_stride, out=None, commit=None, arbitrate=False
    ) -> None:
        bs = slots.shape[0]
        has_commit = out is not None
        _lookup_record_kernel[(bs,)](
            self.hist,
            self.hist.stride(0),
            self.num_slots,
            self.width,
            slots,
            prefix,
            c0,
            c0_stride,
            out if has_commit else c0,
            out.stride(0) if has_commit else 0,
            commit if has_commit else prefix,
            self.score,
            self.meta,
            BLOCK=triton.next_power_of_2(self.block_size),
            HAS_COMMIT=has_commit,
            ARBITRATE=bool(arbitrate) and has_commit,
            META_COLS=_META_COLS,
            SCORE_MIN=SCORE_MIN,
            SCORE_MAX=SCORE_MAX,
            SCORE_WIN=SCORE_WIN,
            SCORE_LOSS=SCORE_LOSS,
            num_warps=1,
        )

    # --- worker hooks -----------------------------------------------------
    # Startup fallback is agreed over TP. Runtime failures must fail the run:
    # otherwise one rank could keep stock drafts while peers graft lookup drafts.
    # Single-rank execution can disable the optimization safely.

    def _disable(self, where: str, e: Exception) -> None:
        self.broken = True
        if self.tp_size > 1:
            raise RuntimeError(
                "DFLASH request lookup failed on this TP rank during "
                f"{where}; aborting to prevent divergent drafts. Restart with "
                "SGLANG_ENABLE_DFLASH_REQUEST_LOOKUP=0"
            ) from e
        logger.warning("DFLASH request lookup disabled after %s failed: %s", where, e)

    def _log_first_batch(self) -> None:
        # A capped server log keeps its end: repeat the startup state there, once.
        try:
            logger.info(
                "DFLASH request lookup on at the first prefill batch: %d slots x %d "
                "tokens, block size %d.",
                self.num_slots,
                self.width,
                self.block_size,
            )
            for name in _STARTUP_NOTE_MODULES:
                module = sys.modules.get(name)
                note = module.startup_note() if module is not None else ""
                if note:
                    logger.info("Startup note: %s", note)
        except Exception:  # noqa: BLE001 -- diagnostics only, never fails a request
            pass

    def record_prefill(self, *, batch, next_token_ids: torch.Tensor) -> None:
        """Copy each request's new token ids to its slot; write the first bonus."""
        bs = len(batch.reqs)
        if self.broken or bs == 0:
            return
        if self.log_stats and not self._first_batch_logged:
            self._first_batch_logged = True
            self._log_first_batch()
        try:
            if not (
                next_token_ids.shape[0] == bs
                and batch.req_pool_indices.shape[0] == bs
                and batch.seq_lens.shape[0] == bs
            ):
                return
            prefix_lens = batch.prefix_lens
            if prefix_lens is None or len(prefix_lens) != bs:
                prefix_lens = [0] * bs
            for req, prefix_len in zip(batch.reqs, prefix_lens):
                self._copy_fill_ids(req, prefix_len=int(prefix_len))
            # int64 keeps the kernel on the variant compiled by the self-test.
            bonus_tokens = next_token_ids.to(torch.int64)
            self._record(
                slots=batch.req_pool_indices,
                prefix=batch.seq_lens,
                c0=bonus_tokens,
                c0_stride=bonus_tokens.stride(0),
            )
        except Exception as e:
            self._disable("prefill record", e)

    def _claim(self, req, slot: int) -> bool:
        """Make ``req`` the row's owner; True when the row held another request."""
        owner = (req.rid, id(req))
        if self._row_owner.get(slot) == owner:
            return False
        self._row_owner[slot] = owner
        # Not `self.score[slot] = 0`: a Python scalar stored into a CUDA tensor is a blocking copy.
        self.score[slot : slot + 1].zero_()
        return True

    def _copy_fill_ids(self, req, *, prefix_len: int) -> None:
        slot = req.kv.req_pool_idx
        if slot is None or not 0 <= slot < self.num_slots:
            return
        ids = req.get_fill_ids()  # a private copy, so the view below pins nothing
        if not isinstance(ids, array) or ids.typecode != "q":
            ids = array("q", ids)
        n = min(len(ids), self.width)
        new_owner = self._claim(req, slot)
        # The owner's row already holds positions [0, prefix_len) and, under overlap
        # or mixed chunks, tokens recorded past the host's view; keep them.
        start = 0 if new_owner else max(0, min(prefix_len, n))
        if n > start:
            src = torch.frombuffer(
                ids, dtype=torch.int64, count=n - start, offset=start * ids.itemsize
            )
            try:
                staged = torch.empty((n - start,), dtype=torch.int32, pin_memory=True)
            except RuntimeError:
                staged = torch.empty((n - start,), dtype=torch.int32)
            staged.copy_(src)
            # The caching host allocator keeps a pinned block alive until this copy ends.
            self.hist[slot, start:n].copy_(staged, non_blocking=staged.is_pinned())
        if new_owner:
            # A position this request never writes must not show an old owner's token.
            self.hist[slot, n:].fill_(-1)

    def _claim_rows(self, reqs) -> None:
        """Blank the row of a request whose prefill was not recorded here."""
        for req in reqs:
            slot = req.kv.req_pool_idx
            if (
                slot is not None
                and 0 <= slot < self.num_slots
                and self._claim(req, slot)
            ):
                self.hist[slot].fill_(-1)

    def maybe_graft(self, *, batch, draft_tokens, prefix_lens, selector_active) -> bool:
        """Graft in place when the batch's verification is the greedy rule."""
        if self.broken:
            return False
        try:
            self._claim_rows(batch.reqs)
        except Exception as e:
            self._disable("row claim", e)
            return False
        skip = self._skip_reason(batch, draft_tokens, prefix_lens, selector_active)
        if self.log_stats:
            self._note(skip or "grafting", draft_tokens.shape[0])
        if skip is not None:
            return False
        try:
            self._graft(draft_tokens, prefix_lens, batch.req_pool_indices)
        except Exception as e:
            self._disable("graft", e)
            return False
        return True

    def _skip_reason(
        self, batch, draft_tokens, prefix_lens, selector_active
    ) -> Optional[str]:
        """Why this step keeps the stock chain (host flags only), or None."""
        bs = draft_tokens.shape[0]
        if (
            not self.min_batch_size <= bs <= self.num_slots
            or batch.req_pool_indices.shape[0] != bs
            or prefix_lens.shape[0] != bs
            or draft_tokens.shape[1] != self.block_size
        ):
            return "shape"
        if selector_active:
            return "sampled selector"
        if batch.has_grammar:
            return "grammar"
        # Logprobs are read from the verify logits of the committed positions,
        # whose inputs are the committed tokens whatever was proposed.
        if lookup_batch_is_lossless(batch.sampling_info, batch.reqs):
            return None
        info = batch.sampling_info
        if info is not None and not info.is_all_greedy:
            return "sampled"
        return "stops, penalties or masks"

    def _note(self, what: str, bs: int) -> None:
        """Count one decode step; every ``_STATS_EVERY`` steps log and reset."""
        self._stats[what] = self._stats.get(what, 0) + 1
        self._stats_steps += 1
        if self._stats_steps < _STATS_EVERY:
            return
        grafted = "n/a"
        try:
            if what == "grafting":
                # The only device read: this step's rows, once per interval.
                grafted = "%d of %d" % (int(self.meta[:bs, 3].sum().item()), bs)
        except Exception:
            pass
        logger.info(
            "DFLASH request lookup usage over %d decode steps: %s; rows grafted in "
            "the last step: %s.",
            self._stats_steps,
            ", ".join("%s %d" % kv for kv in sorted(self._stats.items())),
            grafted,
        )
        self._stats = {}
        self._stats_steps = 0

    def record_decode(
        self, *, batch, draft_tokens, prefix_lens, out_tokens, commit_lens, grafted
    ) -> None:
        """After accept: extend each request's history and update its score."""
        bs = draft_tokens.shape[0]
        if self.broken or not (
            bs <= self.num_slots
            and batch.req_pool_indices.shape[0] == bs
            and prefix_lens.shape[0] == bs
            and out_tokens.shape == (bs, self.block_size)
            and commit_lens.shape[0] == bs
        ):
            return
        try:
            self._record(
                slots=batch.req_pool_indices,
                prefix=prefix_lens,
                c0=draft_tokens,
                c0_stride=draft_tokens.stride(0),
                out=out_tokens,
                commit=commit_lens,
                arbitrate=grafted,
            )
        except Exception as e:
            self._disable("decode record", e)
