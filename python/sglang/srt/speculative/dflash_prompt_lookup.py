"""Prompt lookup for DFlash: drafts from the request's own earlier tokens.

DFlash drafts a whole block in one parallel step. When a request copies text that is already in its context (a
file it read, a path, a code span it edits), the latest earlier occurrence of its last tokens predicts the
continuation exactly, and further ahead than the drafter does.

History. The token id of every KV slot is kept on the GPU and written where the KV is written: prefill chunks (their
input ids, and the prefix the request starts from, so prefixes that hierarchical cache loaded back from host get
their ids too) and verify blocks. Later steps read only positions below the request's committed length.

Proposal. Each decode step finds, per request, the latest earlier occurrence of its last KEY_TOKENS tokens (the
bonus token included) and the tokens that followed it. Two cases:
  - the drafter's first token equals the occurrence's next one: the occurrence's tokens replace the drafter's from
    the second position on, unless this request has seen that lose;
  - they differ: the occurrence replaces the whole block only once this request has seen that win.

Learning. After verification, both drafts are scored on the committed tokens: how many leading tokens each would
have had accepted along the path that was taken (a lower bound where the path ends). The difference, lookup minus
drafter, feeds a per-request running score for each case (integer fixed point, so every TP rank computes the same),
seeded from a running score over all requests when a request starts. Untaken lookups are scored too. Case 1 learns
only from steps where the two drafts score differently: a tie (most often both fully accepted) says nothing about
the lookup, and counting ties pulled the score back to zero, reopening the gate where the drafter already copies.

Outputs keep the target model's distribution: verification is unchanged. Greedy verification accepts any draft.
Under sampled verification with DFlash2's candidate selector, a replaced position is a deterministic proposal, so
its q is set to one-hot on that token; whether a position is replaced depends only on the history, the running
scores and (for the second case's gate) the drafter's first token, which keeps its own q unless it is replaced.
Everything runs outside CUDA graphs with no host synchronization; the drafts are the same on every TP rank. On a
CUDA device each entry point is one or two Triton kernels (the torch ops below are the reference and the path for
other devices; a step of them is about 125 small kernels, whose launches cost more than their work). A Python error in any entry point logs once and turns the lookup off (the drafter's tokens are
used unchanged from then on). Set SGLANG_ENABLE_DFLASH_PROMPT_LOOKUP=0 to turn it off.
"""

import logging
from array import array
from typing import Optional, Sequence, Tuple

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Tokens that must match, the bonus token included. 10 over 6: on public code-editing transcripts in Muse's chat
# format, as many long copies are found with fewer false starts that cut a step short.
KEY_TOKENS = 10
WIDTH_ALIGN = 4096  # history columns scanned, rounded up to this
SCALE = 256  # running scores in 1/256 token
LIMIT = 8 * SCALE  # running scores are kept within +-8 tokens
AGREE_MIN = -SCALE // 4  # case 1 is taken while its score is at least -0.25 token
OVERRIDE_MIN = SCALE // 2  # case 2 is taken once its score reaches +0.5 token
_ITEM_DTYPE = {4: torch.int32, 8: torch.int64}


def enabled() -> bool:
    return envs.SGLANG_ENABLE_DFLASH_PROMPT_LOOKUP.get()


def _ema(old: torch.Tensor, new: torch.Tensor) -> torch.Tensor:
    return torch.div(3 * old + new, 4, rounding_mode="floor").clamp(-LIMIT, LIMIT)


try:
    import triton
    import triton.language as tl
except ImportError:  # the torch ops serve then
    triton = None

SCAN_CHUNK = 8192  # history columns per scan program
LOG_EVERY = 250  # decode steps between two statistics lines (TP rank 0, Triton path)
# statistics counters, int64 on the device: steps, request-steps, committed tokens, request-steps where the lookup
# replaced tokens, then per case (agree, differ): request-steps seen and their summed gain over the drafter
_ST_STEPS, _ST_ROWS, _ST_COMMIT, _ST_TAKEN, _ST_N1, _ST_G1, _ST_N2, _ST_G2 = range(8)
SCAN_TILE = 1024

if triton is not None:

    @triton.jit
    def _hist_at(ids_ptr, r2t_row, pos, mask, at, bonus, num_slots):
        """Token ids at history positions pos of one request; position `at` holds the bonus token."""
        slot = tl.load(r2t_row + pos, mask=mask, other=0).to(tl.int64)
        slot = tl.where((slot >= 0) & (slot < num_slots), slot, 0)
        tok = tl.load(ids_ptr + slot, mask=mask, other=0)
        return tl.where(pos == at, bonus, tok)

    @triton.jit
    def _floordiv(a, b):
        q = a // b
        return tl.where(
            q * b > a, q - 1, q
        )  # b > 0: floor whether // truncates or floors

    @triton.jit
    def _ema_tl(old, new, LIMIT: tl.constexpr):
        return tl.minimum(tl.maximum(_floordiv(3 * old + new, 4), -LIMIT), LIMIT)

    @triton.jit
    def _scan_kernel(
        ids_ptr,
        r2t_ptr,
        r2t_stride,
        rows_ptr,
        pre_ptr,
        draft_ptr,
        draft_stride,
        best_ptr,
        num_slots,
        W,
        KEY: tl.constexpr,
        KEY_P2: tl.constexpr,
        CHUNK: tl.constexpr,
        TILE: tl.constexpr,
    ):
        """Program (request b, chunk s): the latest column c < at in this chunk where the KEY tokens ending at c
        equal the KEY tokens ending at at; atomic max into best_ptr[b] (which starts at -1)."""
        b = tl.program_id(0)
        lo = tl.program_id(1).to(tl.int64) * CHUNK
        pre = tl.load(pre_ptr + b).to(tl.int64)
        at = tl.minimum(pre, W - 1)
        hi = tl.minimum(lo + CHUNK, at)
        if lo < hi:
            row = tl.load(rows_ptr + b).to(tl.int64)
            r2t_row = r2t_ptr + row * r2t_stride
            bonus = tl.load(draft_ptr + b * draft_stride).to(tl.int32)
            kk = tl.arange(0, KEY_P2)
            keys = _hist_at(
                ids_ptr, r2t_row, tl.maximum(at - kk, 0), kk < KEY, at, bonus, num_slots
            )
            best = tl.full((), -1, tl.int64)
            for t in range(lo, hi, TILE):
                c = t + tl.arange(0, TILE).to(tl.int64)
                m = (c < hi) & (c >= KEY - 1)
                for i in tl.static_range(KEY):
                    ki = tl.sum(tl.where(kk == i, keys, 0))
                    m = m & (
                        _hist_at(ids_ptr, r2t_row, c - i, m, at, bonus, num_slots) == ki
                    )
                best = tl.maximum(best, tl.max(tl.where(m, c, -1), axis=0))
            tl.atomic_max(best_ptr + b, best)

    @triton.jit
    def _finish_kernel(
        ids_ptr,
        r2t_ptr,
        r2t_stride,
        rows_ptr,
        pre_ptr,
        draft_ptr,
        draft_stride,
        best_ptr,
        agree_ptr,
        override_ptr,
        drafts_ptr,
        drafted_ptr,
        cont_ptr,
        known_ptr,
        replaced_ptr,
        case_ptr,
        stats_ptr,
        num_slots,
        W,
        vocab,
        KEY: tl.constexpr,
        BM1: tl.constexpr,
        BM1_P2: tl.constexpr,
        AGREE_MIN: tl.constexpr,
        OVERRIDE_MIN: tl.constexpr,
    ):
        """Program b: the continuation after the latest occurrence, the case and the gate, the new block."""
        b = tl.program_id(0)
        row = tl.load(rows_ptr + b).to(tl.int64)
        pre = tl.load(pre_ptr + b).to(tl.int64)
        at = tl.minimum(pre, W - 1)
        r2t_row = r2t_ptr + row * r2t_stride
        bonus = tl.load(draft_ptr + b * draft_stride).to(tl.int32)
        best = tl.load(best_ptr + b)
        j = tl.arange(0, BM1_P2)
        jm = j < BM1
        nxt = best + 1 + j
        known = (best >= 0) & (nxt <= at) & jm
        pos = tl.minimum(tl.maximum(nxt, 0), W - 1)
        cont = _hist_at(ids_ptr, r2t_row, pos, jm, at, bonus, num_slots).to(tl.int64)
        # ids outside the vocabulary (multimodal placeholders) end the known continuation
        first_bad = tl.min(
            tl.where(((cont >= 0) & (cont < vocab)) | (j >= BM1), BM1, j), axis=0
        )
        known = known & (j < first_bad)
        drafted = tl.load(draft_ptr + b * draft_stride + 1 + j, mask=jm, other=0).to(
            tl.int64
        )
        known0 = tl.sum(tl.where(j == 0, known.to(tl.int32), 0)) > 0
        agree = tl.sum(tl.where(j == 0, cont, 0)) == tl.sum(
            tl.where(j == 0, drafted, 0)
        )
        found = (pre < W) & (pre >= KEY - 1) & known0
        override = found & (tl.load(override_ptr + row) >= OVERRIDE_MIN)
        take = found & agree & (tl.load(agree_ptr + row) >= AGREE_MIN)
        replaced = (override | take) & known
        replaced = tl.where(j == 0, replaced & override, replaced)
        out = b * BM1 + j
        tl.store(drafts_ptr + out, tl.where(replaced, cont, drafted), mask=jm)
        tl.store(drafted_ptr + out, drafted, mask=jm)
        tl.store(cont_ptr + out, cont, mask=jm)
        tl.store(known_ptr + out, known, mask=jm)
        tl.store(replaced_ptr + out, replaced, mask=jm)
        tl.store(
            case_ptr + b, tl.where(found & agree, 1, tl.where(found, 2, 0)).to(tl.int8)
        )
        tl.atomic_add(stats_ptr + 3, tl.max(replaced.to(tl.int64), axis=0))  # _ST_TAKEN

    @triton.jit
    def _observe_kernel(
        rows_ptr,
        drafted_ptr,
        cont_ptr,
        known_ptr,
        case_ptr,
        out_ptr,
        out_stride,
        commit_ptr,
        agree_ptr,
        override_ptr,
        agree_prior_ptr,
        override_prior_ptr,
        stats_ptr,
        bs,
        BM1: tl.constexpr,
        BM1_P2: tl.constexpr,
        CH: tl.constexpr,
        SCALE: tl.constexpr,
        LIMIT: tl.constexpr,
    ):
        """One program: leading tokens each draft would have had accepted, per-request and prior running scores."""
        j = tl.arange(0, BM1_P2)[None, :]
        jm = j < BM1
        n1 = tl.full((), 0, tl.int64)
        s1 = tl.full((), 0, tl.int64)
        n2 = tl.full((), 0, tl.int64)
        s2 = tl.full((), 0, tl.int64)
        committed_sum = tl.full((), 0, tl.int64)
        for start in range(0, bs, CH):
            r = start + tl.arange(0, CH)
            rm = r < bs
            m = rm[:, None] & jm
            committed = tl.load(
                out_ptr + r[:, None] * out_stride + j, mask=m, other=0
            ).to(tl.int64)
            commit = tl.load(commit_ptr + r, mask=rm, other=0).to(tl.int64)
            committed_sum += tl.sum(commit)
            valid = j < commit[:, None]
            at2 = r[:, None] * BM1 + j
            ok_d = (tl.load(drafted_ptr + at2, mask=m, other=0) == committed) & valid
            ok_l = (tl.load(cont_ptr + at2, mask=m, other=0) == committed) & valid
            ok_l = ok_l & (tl.load(known_ptr + at2, mask=m, other=0) != 0)
            lead_d = tl.min(tl.where(ok_d | (j >= BM1), BM1, j), axis=1)
            lead_l = tl.min(tl.where(ok_l | (j >= BM1), BM1, j), axis=1)
            gain = (lead_l - lead_d).to(tl.int64) * SCALE
            case = tl.load(case_ptr + r, mask=rm, other=0)
            row = tl.load(rows_ptr + r, mask=rm, other=0).to(tl.int64)
            sel1 = (
                rm & (case == 1) & (gain != 0)
            )  # case 1 learns from steps where the two drafts differ
            sel2 = rm & (case == 2)
            old1 = tl.load(agree_ptr + row, mask=sel1, other=0)
            tl.store(agree_ptr + row, _ema_tl(old1, gain, LIMIT), mask=sel1)
            old2 = tl.load(override_ptr + row, mask=sel2, other=0)
            tl.store(override_ptr + row, _ema_tl(old2, gain, LIMIT), mask=sel2)
            n1 += tl.sum(sel1.to(tl.int64))
            s1 += tl.sum(tl.where(sel1, gain, 0))
            n2 += tl.sum(sel2.to(tl.int64))
            s2 += tl.sum(tl.where(sel2, gain, 0))
        # statistics (one program, stream-ordered with the next launch: plain read-modify-write)
        tl.store(stats_ptr + 0, tl.load(stats_ptr + 0) + 1)
        tl.store(stats_ptr + 1, tl.load(stats_ptr + 1) + bs)
        tl.store(stats_ptr + 2, tl.load(stats_ptr + 2) + committed_sum)
        tl.store(stats_ptr + 4, tl.load(stats_ptr + 4) + n1)
        tl.store(stats_ptr + 5, tl.load(stats_ptr + 5) + s1)
        tl.store(stats_ptr + 6, tl.load(stats_ptr + 6) + n2)
        tl.store(stats_ptr + 7, tl.load(stats_ptr + 7) + s2)
        p1 = tl.load(agree_prior_ptr)
        tl.store(
            agree_prior_ptr,
            tl.where(n1 > 0, _ema_tl(p1, _floordiv(s1, tl.maximum(n1, 1)), LIMIT), p1),
        )
        p2 = tl.load(override_prior_ptr)
        tl.store(
            override_prior_ptr,
            tl.where(n2 > 0, _ema_tl(p2, _floordiv(s2, tl.maximum(n2, 1)), LIMIT), p2),
        )

    @triton.jit
    def _record_kernel(ids_ptr, slots_ptr, tok_ptr, n, num_slots, BLOCK: tl.constexpr):
        i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = i < n
        s = tl.load(slots_ptr + i, mask=m, other=0).to(tl.int64)
        s = tl.where((s >= 0) & (s < num_slots), s, 0)
        tl.store(
            ids_ptr + s, tl.load(tok_ptr + i, mask=m, other=0).to(tl.int32), mask=m
        )


class DFlashPromptLookup:
    def __init__(
        self,
        *,
        num_slots: int,
        req_to_token: torch.Tensor,
        block_size: int,
        device,
        vocab_size: Optional[int] = None,
    ):
        if block_size < 3:
            raise ValueError(
                f"prompt lookup needs a draft block of 3 or more, got {block_size}"
            )
        self.num_slots = int(num_slots)
        self.vocab = (
            int(vocab_size) if vocab_size else 2**62
        )  # proposals use only ids below this
        self.req_to_token = req_to_token
        self.block_size = int(block_size)
        rows = req_to_token.shape[0]
        self.ids = torch.zeros(self.num_slots, dtype=torch.int32, device=device)
        self.cols = torch.arange(
            req_to_token.shape[1], dtype=torch.int32, device=device
        )
        self.key_back = torch.arange(KEY_TOKENS, dtype=torch.int64, device=device)
        self.ahead = torch.arange(1, self.block_size, dtype=torch.int64, device=device)
        # running scores: per request row and over all requests, for case 1 (agree) and case 2 (override)
        self.agree_score = torch.zeros(rows, dtype=torch.int64, device=device)
        self.override_score = torch.full(
            (rows,), -SCALE, dtype=torch.int64, device=device
        )
        self.agree_prior = torch.zeros((), dtype=torch.int64, device=device)
        self.override_prior = torch.full((), -SCALE, dtype=torch.int64, device=device)
        self.failed = False
        self.last_replaced: Optional[torch.Tensor] = (
            None  # [bs, block - 1] of the last propose(), for inspection
        )
        self._pending = None
        self._triton = triton is not None and self.ids.is_cuda
        # statistics: device counters, copied to pinned host memory every LOG_EVERY steps and printed one period
        # later, once an event says the copy is done (no host synchronization)
        self._stats = torch.zeros(8, dtype=torch.int64, device=device)
        self._stats_host = torch.zeros(
            8, dtype=torch.int64, pin_memory=self.ids.is_cuda
        )
        self._stats_event = None
        self._stats_last = [0] * 8
        self._observed = 0

    def _fail(self, where: str, exc: Exception) -> None:
        self.failed = True
        self._pending = None
        logger.warning(
            "DFLASH prompt lookup turned off after an error in %s: %r", where, exc
        )

    def _triton_off(self, where: str, exc: Exception) -> None:
        # The torch ops compute the same integers, so the drafts stay the same on every rank.
        self._triton = False
        logger.warning(
            "DFLASH prompt lookup: Triton kernels failed in %s (%r), using torch ops",
            where,
            exc,
        )

    def _on_device(self, t: torch.Tensor) -> torch.Tensor:
        t = t if t.device == self.ids.device else t.to(self.ids.device)
        return t if t.is_contiguous() else t.contiguous()

    # -- history --------------------------------------------------------------------------------------------------

    def _slots(self, slots: torch.Tensor) -> torch.Tensor:
        # Never expected out of range; slot 0 is the allocator's padding slot.
        slots = slots.to(device=self.ids.device, dtype=torch.int64)
        return torch.where(
            (slots >= 0) & (slots < self.num_slots), slots, torch.zeros_like(slots)
        )

    def _record(
        self, slots: Optional[torch.Tensor], tokens: Optional[torch.Tensor]
    ) -> None:
        if (
            slots is None
            or tokens is None
            or slots.numel() == 0
            or slots.numel() != tokens.numel()
        ):
            return
        if self._triton:
            try:
                slots, tokens = (
                    self._on_device(slots.reshape(-1)),
                    self._on_device(tokens.reshape(-1)),
                )
                n = slots.numel()
                _record_kernel[(triton.cdiv(n, 1024),)](
                    self.ids, slots, tokens, n, self.num_slots, BLOCK=1024
                )
                return
            except Exception as exc:
                self._triton_off("record", exc)
        tokens = tokens.reshape(-1).to(device=self.ids.device, dtype=torch.int32)
        self.ids[self._slots(slots.reshape(-1))] = tokens

    def record(
        self, slots: Optional[torch.Tensor], tokens: Optional[torch.Tensor]
    ) -> None:
        """Remember the token ids whose KV is written at these slots."""
        if self.failed:
            return
        try:
            self._record(slots, tokens)
        except Exception as exc:
            self._fail("record", exc)

    def on_prefill(
        self,
        out_cache_loc: Optional[torch.Tensor],
        input_ids: Optional[torch.Tensor],
        req_pool_indices: Optional[torch.Tensor],
        prefix_lens: Optional[Sequence[int]],
        origin_input_ids: Sequence,
    ) -> None:
        """A prefill chunk: its tokens at its slots, the prefix it starts from (from the request's own prompt), and
        fresh running scores for its requests."""
        if self.failed:
            return
        try:
            self._on_prefill(
                out_cache_loc,
                input_ids,
                req_pool_indices,
                prefix_lens,
                origin_input_ids,
            )
        except Exception as exc:
            self._fail("on_prefill", exc)

    def _on_prefill(
        self, out_cache_loc, input_ids, req_pool_indices, prefix_lens, origin_input_ids
    ) -> None:
        self._record(out_cache_loc, input_ids)
        if req_pool_indices is None or req_pool_indices.numel() == 0:
            return
        rows = req_pool_indices.to(device=self.ids.device, dtype=torch.int64)
        if prefix_lens is not None and len(prefix_lens) == rows.shape[0] == len(
            origin_input_ids
        ):
            for i, (n, ids) in enumerate(zip(prefix_lens, origin_input_ids)):
                n = int(n)
                if (
                    n <= 0
                    or not isinstance(ids, array)
                    or len(ids) < n
                    or ids.itemsize not in _ITEM_DTYPE
                ):
                    continue
                host = torch.frombuffer(
                    ids, dtype=_ITEM_DTYPE[ids.itemsize], count=n
                )  # a view of the prompt
                staged = torch.empty(n, dtype=torch.int32, pin_memory=self.ids.is_cuda)
                staged.copy_(host)
                del host  # release the array's buffer at once
                slots = self.req_to_token[
                    rows[i : i + 1], :n
                ]  # (a 1-element index: no host sync)
                self._record(slots, staged.to(self.ids.device, non_blocking=True))
        self.agree_score[rows] = self.agree_prior
        self.override_score[rows] = self.override_prior

    # -- proposal -------------------------------------------------------------------------------------------------

    def width(self, seq_lens_cpu: Optional[torch.Tensor]) -> int:
        """History columns to scan: a host upper bound of the prefix lengths, or the whole table."""
        cap = self.req_to_token.shape[1]
        if (
            seq_lens_cpu is None
            or seq_lens_cpu.numel() == 0
            or seq_lens_cpu.device.type != "cpu"
        ):
            return cap
        w = int(seq_lens_cpu.max()) + self.block_size + 1
        return min(cap, -(-w // WIDTH_ALIGN) * WIDTH_ALIGN)

    def propose(
        self,
        draft_tokens: torch.Tensor,
        req_pool_indices: torch.Tensor,
        prefix_lens: torch.Tensor,
        width: int,
        selector_sample: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Rewrite draft_tokens in place where a lookup is taken, and return the selector's sample to verify with.

        draft_tokens is [bs, block]: the bonus token (at position prefix_lens) and the drafter's block - 1 tokens.
        selector_sample is DFlash2's (candidate ids, q) [bs, block - 1, top_k] for sampled verification, or None;
        replaced positions come back with a one-hot q. observe() must follow with this step's committed tokens.
        Both outputs are computed before draft_tokens is written, so an error leaves the drafter's step as it was.
        """
        self._pending = None
        self.last_replaced = None
        if self.failed:
            return selector_sample
        try:
            drafts, sample = self._propose(
                draft_tokens, req_pool_indices, prefix_lens, int(width), selector_sample
            )
        except Exception as exc:
            self._fail("propose", exc)
            return selector_sample
        if drafts is not None:
            draft_tokens[:, 1:].copy_(drafts)
        return sample

    def _propose(self, draft_tokens, req_pool_indices, prefix_lens, W, selector_sample):
        bs, block = draft_tokens.shape
        if bs == 0 or block != self.block_size or W <= KEY_TOKENS:
            return None, selector_sample
        if (
            self._triton
            and draft_tokens.device == self.ids.device
            and draft_tokens.stride(1) == 1
        ):
            try:
                return self._propose_triton(
                    draft_tokens, req_pool_indices, prefix_lens, W, selector_sample
                )
            except Exception as exc:
                self._triton_off("propose", exc)
        rows = req_pool_indices.to(device=self.ids.device, dtype=torch.int64)
        hist = self.ids[
            self._slots(self.req_to_token[rows, :W])
        ]  # [bs, W]: tokens, valid below prefix_lens
        pre = prefix_lens.to(device=hist.device, dtype=torch.int64)
        at = pre.clamp(max=W - 1)
        hist.scatter_(
            1, at[:, None], draft_tokens[:, :1].to(torch.int32)
        )  # the bonus, at position prefix_lens
        key = hist.gather(
            1, (at[:, None] - self.key_back[None, :]).clamp(min=0)
        )  # key[:, i]: token at at - i
        cols = self.cols[:W][None, :]
        # match[b, c]: the KEY_TOKENS tokens ending at c (< at) equal the key
        match = (hist == key[:, :1]) & (cols < at[:, None]) & (cols >= KEY_TOKENS - 1)
        for i in range(1, KEY_TOKENS):
            match[:, i:] &= hist[:, :-i] == key[:, i : i + 1]
        end = (
            torch.where(match, cols, torch.full_like(cols, -1))
            .amax(dim=1)
            .to(torch.int64)
        )  # latest, -1: none
        nxt = end[:, None] + self.ahead[None, :]  # the positions after the occurrence
        known = (end[:, None] >= 0) & (
            nxt <= at[:, None]
        )  # the bonus position included
        cont = hist.gather(1, nxt.clamp(min=0, max=W - 1)).to(draft_tokens.dtype)
        known &= (
            ((cont >= 0) & (cont < self.vocab)).to(torch.int64).cumprod(dim=1).bool()
        )  # in-vocabulary prefix
        found = (pre < W) & (pre >= KEY_TOKENS - 1) & known[:, 0]
        drafted = draft_tokens[:, 1:].clone()
        agree = cont[:, 0] == drafted[:, 0]
        override = found & (self.override_score[rows] >= OVERRIDE_MIN)
        take = found & agree & (self.agree_score[rows] >= AGREE_MIN)
        replaced = (override | take)[:, None] & known
        replaced[:, 0] &= override
        drafts = torch.where(replaced, cont, drafted)
        sample = one_hot_replaced(selector_sample, drafts, replaced)
        self._pending = (rows, drafted, cont, known, found & agree, found & ~agree)
        self.last_replaced = replaced
        return drafts, sample

    def _propose_triton(
        self, draft_tokens, req_pool_indices, prefix_lens, W, selector_sample
    ):
        """_propose's torch ops above as two kernels: a scan over the history in chunks, then one program per
        request for the continuation, the gate and the new block."""
        bs, block = draft_tokens.shape
        dev, m, r2t = self.ids.device, block - 1, self.req_to_token
        rows, pre = self._on_device(req_pool_indices), self._on_device(prefix_lens)
        best = torch.full((bs,), -1, dtype=torch.int64, device=dev)
        _scan_kernel[(bs, triton.cdiv(W, SCAN_CHUNK))](
            self.ids,
            r2t,
            r2t.stride(0),
            rows,
            pre,
            draft_tokens,
            draft_tokens.stride(0),
            best,
            self.num_slots,
            W,
            KEY=KEY_TOKENS,
            KEY_P2=triton.next_power_of_2(KEY_TOKENS),
            CHUNK=SCAN_CHUNK,
            TILE=SCAN_TILE,
        )
        drafts = torch.empty((bs, m), dtype=draft_tokens.dtype, device=dev)
        drafted = torch.empty((bs, m), dtype=torch.int64, device=dev)
        cont = torch.empty((bs, m), dtype=torch.int64, device=dev)
        known = torch.empty((bs, m), dtype=torch.bool, device=dev)
        replaced = torch.empty((bs, m), dtype=torch.bool, device=dev)
        case = torch.empty(
            (bs,), dtype=torch.int8, device=dev
        )  # 1: first tokens agree, 2: they differ, 0: none
        _finish_kernel[(bs,)](
            self.ids,
            r2t,
            r2t.stride(0),
            rows,
            pre,
            draft_tokens,
            draft_tokens.stride(0),
            best,
            self.agree_score,
            self.override_score,
            drafts,
            drafted,
            cont,
            known,
            replaced,
            case,
            self._stats,
            self.num_slots,
            W,
            self.vocab,
            KEY=KEY_TOKENS,
            BM1=m,
            BM1_P2=triton.next_power_of_2(m),
            AGREE_MIN=AGREE_MIN,
            OVERRIDE_MIN=OVERRIDE_MIN,
        )
        sample = one_hot_replaced(selector_sample, drafts, replaced)
        self._pending = (rows, drafted, cont, known, case)
        self.last_replaced = replaced
        return drafts, sample

    def observe(self, out_tokens: torch.Tensor, commit_lens: torch.Tensor) -> None:
        """Score both drafts of the last propose() on the committed tokens [bs, block] (the accepted drafts, then the
        bonus) and update the running scores."""
        pending, self._pending = self._pending, None
        if pending is None or self.failed:
            return
        try:
            self._observe(pending, out_tokens, commit_lens)
        except Exception as exc:
            self._fail("observe", exc)

    def _log_stats(self) -> None:
        """Print the counters copied at the previous call (if that copy is done), then copy the current ones."""
        if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
            return
        if self._stats_event is not None and self._stats_event.query():
            now = self._stats_host.tolist()
            d = [a - b for a, b in zip(now, self._stats_last)]
            self._stats_last = now
            if d[_ST_ROWS] > 0:
                logger.info(
                    "DFLASH prompt lookup: %d steps, %.3f tokens committed per request step, lookup tokens used in "
                    "%.1f%% of request steps; gain over the drafter on the committed path (tokens, lower bound): "
                    "first tokens agree %.3f over %d, differ %.3f over %d",
                    d[_ST_STEPS],
                    d[_ST_COMMIT] / d[_ST_ROWS],
                    100.0 * d[_ST_TAKEN] / d[_ST_ROWS],
                    d[_ST_G1] / SCALE / max(d[_ST_N1], 1),
                    d[_ST_N1],
                    d[_ST_G2] / SCALE / max(d[_ST_N2], 1),
                    d[_ST_N2],
                )
        self._stats_host.copy_(self._stats, non_blocking=True)
        self._stats_event = torch.cuda.Event()
        self._stats_event.record()

    def _observe(self, pending, out_tokens, commit_lens) -> None:
        if out_tokens.shape[0] != pending[0].shape[0]:
            return
        if len(pending) == 5:  # from _propose_triton
            rows, drafted, cont, known, case = pending
            if self._triton:
                try:
                    out, commit = (
                        self._on_device(out_tokens),
                        self._on_device(commit_lens),
                    )
                    m = self.block_size - 1
                    _observe_kernel[(1,)](
                        rows,
                        drafted,
                        cont,
                        known,
                        case,
                        out,
                        out.stride(0),
                        commit,
                        self.agree_score,
                        self.override_score,
                        self.agree_prior,
                        self.override_prior,
                        self._stats,
                        rows.shape[0],
                        BM1=m,
                        BM1_P2=triton.next_power_of_2(m),
                        CH=32,
                        SCALE=SCALE,
                        LIMIT=LIMIT,
                    )
                    self._observed += 1
                    if self._observed % LOG_EVERY == 0:
                        self._log_stats()
                    return
                except Exception as exc:
                    self._triton_off("observe", exc)
            pending = (rows.to(torch.int64), drafted, cont, known, case == 1, case == 2)
        rows, drafted, cont, known, case1, case2 = pending
        committed = out_tokens[:, : self.block_size - 1].to(drafted.dtype)
        valid = (self.ahead[None, :] - 1) < commit_lens.to(torch.int64)[:, None]
        by_drafter = (
            ((drafted == committed) & valid).to(torch.int64).cumprod(dim=1).sum(dim=1)
        )
        by_lookup = (
            ((cont == committed) & valid & known)
            .to(torch.int64)
            .cumprod(dim=1)
            .sum(dim=1)
        )
        gain = (by_lookup - by_drafter) * SCALE
        for scores, prior, sel in (
            (
                self.agree_score,
                self.agree_prior,
                case1 & (gain != 0),
            ),  # case 1: only steps where the drafts differ
            (self.override_score, self.override_prior, case2),
        ):
            old = scores[rows]
            scores[rows] = torch.where(sel, _ema(old, gain), old)
            n = sel.sum()
            mean = torch.div(
                torch.where(sel, gain, torch.zeros_like(gain)).sum(),
                n.clamp(min=1),
                rounding_mode="floor",
            )
            prior.copy_(torch.where(n > 0, _ema(prior, mean), prior))


def one_hot_replaced(
    selector_sample: Optional[Tuple[torch.Tensor, torch.Tensor]],
    drafts: torch.Tensor,
    replaced: torch.Tensor,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """The selector's (candidate ids, q) [bs, block - 1, top_k] with each replaced position's proposal made
    deterministic: every candidate slot names the drafted token (drafts is [bs, block - 1]), with q 1, so the dense q
    is one-hot."""
    if selector_sample is None:
        return None
    candidate_ids, q_rows = selector_sample
    mask = replaced[:, :, None]
    drafted = drafts[:, :, None].to(candidate_ids.dtype).expand_as(candidate_ids)
    return (
        torch.where(mask, drafted, candidate_ids),
        torch.where(mask, torch.ones_like(q_rows), q_rows),
    )


def build(
    *,
    pool_size: int,
    page_size: int,
    req_to_token: torch.Tensor,
    vocab_size: int,
    block_size: int,
    device,
) -> Optional[DFlashPromptLookup]:
    """The lookup for a target KV pool of ``pool_size`` full-attention slots, or None when disabled."""
    if not enabled():
        return None
    # Slot ids run up to pool_size + page_size: the allocator's padding page.
    return DFlashPromptLookup(
        num_slots=pool_size + page_size + 1,
        req_to_token=req_to_token,
        block_size=block_size,
        device=device,
        vocab_size=vocab_size,
    )
