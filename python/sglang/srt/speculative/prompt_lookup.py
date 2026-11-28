"""Prompt-lookup drafting beside the DFLASH draft model.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from sglang.srt.runtime_context import get_spec
from sglang.srt.utils import async_h2d

_HASH_MUL = 0x9E3779B97F4A7C15
_HASH_MASK = (1 << 64) - 1
# A match is scored up to this many tokens, among this many candidates.
_MAX_MATCH = 64
_MAX_CANDIDATES = 256
# Decode steps a history is kept for after its request was last seen.
_IDLE_STEPS = 64


class PromptLookupState:
    """One request's tokens and an index of its ``min_match``-grams (sorted
    hashes for the prompt, a dict for generated tokens).
    """

    def __init__(self, tokens: Sequence[int], *, min_match: int) -> None:
        k = self.min_match = int(min_match)
        initial = np.asarray(tokens, dtype=np.int32)
        n = self._n = int(initial.shape[0])
        self._tok = np.empty(n + 4096, dtype=np.int32)
        self._tok[:n] = initial
        self._sorted_keys = np.empty(0, dtype=np.uint64)
        self._sorted_pos = np.empty(0, dtype=np.int32)
        if n >= k:
            keys = np.zeros(n - k + 1, dtype=np.uint64)
            for j in range(k):
                keys = keys * np.uint64(_HASH_MUL) + initial[j : n - k + 1 + j].astype(
                    np.uint64
                )
            order = np.argsort(keys, kind="stable")
            self._sorted_keys = keys[order]
            self._sorted_pos = (order + (k - 1)).astype(np.int32)
        self._tail_index: Dict[int, List[int]] = {}
        self._recent: List[int] = initial[-k:].tolist()
        self._recent_base = n - len(self._recent)
        self._drop = pow(_HASH_MUL, k - 1, 1 << 64)
        self._key = 0
        for token in self._recent:
            self._key = (self._key * _HASH_MUL + token) & _HASH_MASK
        self._src = -1
        self._match_len = 0

    def __len__(self) -> int:
        return self._n

    @property
    def last_token(self) -> int:
        return self._recent[-1]

    def extend(self, tokens: Sequence[int]) -> None:
        """Append generated tokens."""
        tokens = list(tokens)
        count = len(tokens)
        if count == 0:
            return
        start = self._n
        if start + count > self._tok.shape[0]:
            grown = np.empty(start + count + 4096, dtype=np.int32)
            grown[:start] = self._tok[:start]
            self._tok = grown
        self._tok[start : start + count] = tokens
        self._n = start + count
        src = self._src
        if src >= 0:
            if self._tok[src + 1 : src + 1 + count].tolist() == tokens:
                self._src = src + count
                self._match_len += count
            else:
                self._src = -1
                self._match_len = 0
        k = self.min_match
        recent = self._recent
        recent.extend(tokens)
        offset = self._recent_base
        key = self._key
        for pos in range(start, start + count):
            if pos >= k:
                key -= recent[pos - k - offset] * self._drop
            key = (key * _HASH_MUL + recent[pos - offset]) & _HASH_MASK
            if pos >= k - 1:
                self._tail_index.setdefault(key, []).append(pos)
        self._key = key

    def _candidates(self) -> np.ndarray:
        # End positions of earlier grams with the suffix's hash, ascending.
        found: List[int] = []
        tail = self._tail_index.get(self._key)
        if tail:
            found = tail[-(_MAX_CANDIDATES + 1) : -1]
        missing = _MAX_CANDIDATES - len(found)
        keys = self._sorted_keys
        if missing > 0 and keys.shape[0] > 0:
            key = np.uint64(self._key)
            lo = int(np.searchsorted(keys, key, side="left"))
            if lo < keys.shape[0] and keys[lo] == key:
                hi = int(np.searchsorted(keys, key, side="right"))
                prompt = self._sorted_pos[max(lo, hi - missing) : hi]
                if int(prompt[-1]) == self._n - 1:
                    prompt = prompt[:-1]
                return np.concatenate([prompt, found]).astype(np.int64)
        return np.asarray(found, dtype=np.int64)

    def match(self) -> int:
        """Length of the longest earlier occurrence of the suffix (the most
        recent among equals), 0 below ``min_match``."""
        if self._src >= 0:
            return self._match_len
        n = self._n
        cands = self._candidates() if n > self.min_match else ()
        if len(cands) == 0:
            return 0
        span = min(_MAX_MATCH, n - 1)
        offsets = np.arange(span, dtype=np.int64)
        idx = cands[:, None] - offsets[None, :]
        suffix = self._tok[n - 1 - offsets]
        differs = (self._tok[np.maximum(idx, 0)] != suffix[None, :]) | (idx < 0)
        lengths = np.where(differs.any(axis=1), differs.argmax(axis=1), span)
        best = int(lengths.max())
        if best >= self.min_match:  # else hash collisions only
            self._src = int(cands[int(np.flatnonzero(lengths == best)[-1])])
            self._match_len = best
        return self._match_len

    def agreement(self, limit: int, peer: int) -> Tuple[int, int, int]:
        """The other earlier occurrences of the last ``min_match`` tokens
        (the 16 most recent): their number, the largest number of next
        tokens, up to ``limit``, that one of them shares with the followed
        occurrence's continuation, and the smallest such number among those
        that also repeat the last ``peer`` tokens."""
        src, n, tok = self._src, self._n, self._tok
        cands = self._candidates() if src >= 0 else ()
        if len(cands):
            cands = cands[cands != src][-16:]
        if len(cands) == 0:
            return 0, 0, limit
        back = np.arange(max(peer, self.min_match), dtype=np.int64)
        behind = cands[:, None] - back[None, :]
        repeats = (tok[np.maximum(behind, 0)] == tok[n - 1 - back][None, :]) & (
            behind >= 0
        )
        real = repeats[:, : self.min_match].all(axis=1)  # not a hash collision
        if not real.any():
            return 0, 0, limit
        ahead = np.arange(1, limit + 1, dtype=np.int64)
        own = src + ahead
        other = cands[:, None] + ahead[None, :]
        same = (
            (tok[np.minimum(other, n - 1)] == tok[np.minimum(own, n - 1)][None, :])
            & (other < n)
            & (own < n)[None, :]
        )
        shared = np.where(same.all(axis=1), limit, (~same).argmax(axis=1))
        peers = real & repeats[:, :peer].all(axis=1)
        shortest = int(shared[peers].min()) if peers.any() else limit
        return int(real.sum()), int(shared[real].max()), shortest

    def continuation(self, num_tokens: int) -> List[int]:
        """The tokens after the matched occurrence; past the end of the
        history they continue into themselves (a periodic tail)."""
        start = self._src + 1
        out = self._tok[start : min(self._n, start + num_tokens)].tolist()
        for i in range(num_tokens - len(out)):
            out.append(out[i])
        return out


def lookup_max_tokens() -> int:
    """Widest verify window of a chain (0: off): at most four draft blocks."""
    spec = get_spec()
    if not spec.speculative_prompt_lookup or spec.speculative_algorithm != "DFLASH":
        return 0
    block = spec.speculative_num_draft_tokens
    return min(max(spec.speculative_prompt_lookup_max_tokens, block), 4 * block)


def lookup_verify_width(
    match_len: int,
    *,
    block_size: int,
    min_match: int,
    max_width: int,
    agreement: Optional[Tuple[int, int, int]] = None,
) -> int:
    """Verify width for a match of ``match_len`` tokens: 0 (the draft model's
    block) below ``min_match``, one block from there, two from 1.5x, four
    from 4x. With ``agreement`` the request's other occurrences count: one
    that continues alike for a block starts a chain below ``min_match`` and
    widens it; one that repeats as much and continues otherwise ends it with
    the block in which they part."""
    count, longest, shortest = agreement or (0, 0, 0)
    width = 0
    if match_len >= min_match or (count and longest >= block_size - 1):
        width = block_size
    if match_len >= min_match + min_match // 2 and 2 * block_size <= max_width:
        width = 2 * block_size
    if match_len >= 4 * min_match and 4 * block_size <= max_width:
        width = 4 * block_size
    if width and count:
        for blocks in (2, 4):
            if longest >= blocks * block_size - 1:
                width = max(width, blocks * block_size)
        width = min(width, block_size * (shortest // block_size + 1))
    return min(width, max_width // block_size * block_size)


class DFlashPromptLookup:
    """The requests' histories and the verify rows of each decode step."""

    def __init__(self, *, block_size: int, device):
        self.block_size = block_size
        self.min_match = get_spec().speculative_prompt_lookup_min_match
        self.agree = max(0, get_spec().speculative_prompt_lookup_agree)
        self.gram = min(self.min_match, self.agree or self.min_match)
        self.max_tokens = lookup_max_tokens()
        self.device = device
        self._histories: Dict[str, SimpleNamespace] = {}
        self._builder = ThreadPoolExecutor(max_workers=2)
        self._step = 0
        self._chain_width: Dict[str, int] = {}
        self._committed = None
        self._host = None

    def note_prefill(self, batch, next_token_ids: torch.Tensor) -> None:
        """Start the history of each request whose prompt this forward
        completes; its index is built off the scheduler thread during the
        prefill and joined at the first decode step."""
        decoding = {id(req) for req in (batch.decoding_reqs or ())}
        host = done = None
        for i, req in enumerate(batch.reqs):
            self._histories.pop(req.rid, None)
            fill_ids = req.full_untruncated_fill_ids
            if id(req) in decoding or req.extend_end != len(fill_ids):
                continue
            if host is None:
                host = torch.empty_like(next_token_ids, device="cpu", pin_memory=True)
                host.copy_(next_token_ids, non_blocking=True)
                done = torch.cuda.Event()
                done.record()
            self._histories[req.rid] = SimpleNamespace(
                state=None,
                building=self._builder.submit(
                    PromptLookupState,
                    np.array(fill_ids, dtype=np.int32),
                    min_match=self.gram,
                ),
                bonus=(host, i, done),
                last_step=self._step,
            )

    def note_step(self, batch, out_tokens, commit_lens, new_seq_lens) -> None:
        """Queue the step's committed tokens for the host, before it publishes."""
        self._drain()
        bs, stride = out_tokens.shape
        if self._host is None or self._host[1].shape[0] < bs:
            cap = max(bs, 32)
            self._host = (
                torch.empty(cap * self.max_tokens, dtype=torch.int64, pin_memory=True),
                torch.empty(cap, dtype=torch.int32, pin_memory=True),
                torch.empty(cap, dtype=torch.int64, pin_memory=True),
            )
        tokens, lens, seq_lens = self._host
        tokens[: bs * stride].view(bs, stride).copy_(out_tokens, non_blocking=True)
        lens[:bs].copy_(commit_lens, non_blocking=True)
        seq_lens[:bs].copy_(new_seq_lens, non_blocking=True)
        done = torch.cuda.Event()
        done.record()
        self._committed = ([req.rid for req in batch.reqs], bs, stride, done)

    def _drain(self) -> None:
        if self._committed is None:
            return
        rids, bs, stride, done = self._committed
        self._committed = None
        done.synchronize()
        tokens = self._host[0][: bs * stride].view(bs, stride).tolist()
        lens = self._host[1][:bs].tolist()
        seq_lens = self._host[2][:bs].tolist()
        for i, rid in enumerate(rids):
            history = self._histories.get(rid)
            if history is None or history.state is None:
                continue
            history.state.extend(tokens[i][: lens[i]])
            if len(history.state) != seq_lens[i] + 1:
                del self._histories[rid]

    def _state_of(self, rid: str) -> Optional[PromptLookupState]:
        history = self._histories.get(rid)
        if history is None:
            return None
        history.last_step = self._step
        if history.state is None:
            host, index, done = history.bonus
            done.synchronize()
            history.state = history.building.result()
            history.state.extend([int(host[index])])
            history.building = history.bonus = None
        return history.state

    def length_bounds(self, batch) -> torch.Tensor:
        """Host bounds of the lengths after this step's first block: committed
        + what the step in flight can add + one block.
        """
        block = self.block_size
        return torch.tensor(
            [
                req.kv.kv_committed_len
                + max(block, self._chain_width.get(req.rid, 0))
                + block
                for req in batch.reqs
            ],
            dtype=torch.int32,
        )

    def plan_step(self, batch, *, eligible: bool) -> Optional[SimpleNamespace]:
        """Update the histories and plan the step's verify rows: a chain of
        ``width`` tokens takes ``width / block_size`` rows, other requests one."""
        self._drain()
        self._step += 1
        if self._step % _IDLE_STEPS == 0:
            for rid in [
                rid
                for rid, history in self._histories.items()
                if self._step - history.last_step > _IDLE_STEPS
            ]:
                del self._histories[rid]

        block = self.block_size
        widths: List[int] = []
        chains: List[Optional[List[int]]] = []
        for req in batch.reqs:
            state = self._state_of(req.rid)
            width = 0
            chain = None
            if state is not None and eligible:
                match_len = state.match()
                width = lookup_verify_width(
                    match_len,
                    block_size=block,
                    min_match=self.min_match,
                    max_width=self.max_tokens,
                    agreement=(
                        state.agreement(
                            4 * block - 1, min(match_len, 2 * self.min_match)
                        )
                        if self.agree and match_len
                        else None
                    ),
                )
                if width:
                    chain = [state.last_token] + state.continuation(width - 1)
            widths.append(width)
            chains.append(chain)
        self._chain_width = {
            req.rid: width for req, width in zip(batch.reqs, widths) if width
        }
        if not self._chain_width:
            return None

        max_rows = max(widths) // block
        row_table = []
        req_table = []
        for i, (width, chain) in enumerate(zip(widths, chains)):
            rows_of_req = max(1, width // block)
            first = len(row_table)
            req_table.append(
                [rows_of_req * block]
                + [first + j if j < rows_of_req else first for j in range(max_rows)]
            )
            for j in range(rows_of_req):
                tokens = chain[j * block : (j + 1) * block] if chain else [0] * block
                row_table.append([i, j, int(chain is not None)] + tokens)
        rows = async_h2d(row_table, dtype=torch.int64, device=self.device)
        reqs = async_h2d(req_table, dtype=torch.int64, device=self.device)
        return SimpleNamespace(
            num_rows=len(row_table),
            row_req_cpu=[row[0] for row in row_table],
            row_block_cpu=[row[1] for row in row_table],
            row_req=rows[:, 0],
            row_block=rows[:, 1],
            row_is_lookup=rows[:, 2].to(torch.bool),
            row_tokens=rows[:, 3:],
            req_width=reqs[:, 0],
            req_rows=reqs[:, 1:],
            max_width=max_rows * block,
        )


def accept_lookup_rows(plan, row_tokens, target_predict, prefix_lens, block_size):
    """Greedy acceptance along each request's chained rows, as for one block."""
    bs = plan.req_width.shape[0]
    width = plan.max_width
    candidates = row_tokens[plan.req_rows].reshape(bs, width)
    predict = target_predict[plan.req_rows].reshape(bs, width)
    offsets = torch.arange(1, width, device=candidates.device)
    accepted = (candidates[:, 1:] == predict[:, :-1]) & (
        offsets[None, :] < plan.req_width[:, None]
    )
    accept_len = torch.cumprod(accepted.to(torch.int64), dim=1).sum(dim=1)
    bonus = predict.gather(1, accept_len[:, None]).squeeze(1)
    out_tokens = torch.zeros_like(candidates)
    out_tokens[:, :-1] = candidates[:, 1:]
    out_tokens.scatter_(1, accept_len[:, None], bonus[:, None])
    commit_lens = (accept_len + 1).to(torch.int32)
    new_seq_lens = prefix_lens + commit_lens.to(prefix_lens.dtype)
    row_commit_lens = (
        (accept_len + 1)[plan.row_req] - plan.row_block * block_size
    ).clamp_(0, block_size)
    return commit_lens, bonus, out_tokens, new_seq_lens, row_commit_lens.to(torch.int32)
