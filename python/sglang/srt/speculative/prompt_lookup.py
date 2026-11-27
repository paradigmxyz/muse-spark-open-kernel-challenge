"""Prompt lookup beside the DFlash draft model.

In a greedy, grammar-free DFlash batch, a row whose request ends with a span it
has already produced or read verifies the continuation of that span instead of
the draft model's block. Agentic and coding traffic re-emits its own earlier
turns, file contents and tool-call markup, where a copied block can commit the
whole block and the draft model often stops early.

Outputs are unchanged in exact arithmetic. Greedy verification commits a draft
only where it equals the target's own greedy token, so every step commits a
prefix of the target's greedy continuation whichever block was verified, and the
KV of a committed position is that of the same tokens. In floating point a
different block can move near-tie argmaxes, as a different batch already can.
The verify shape (bonus token plus block_size - 1 drafts per row), its graphs and
kernels stay as they are, and the draft model still drafts every step.

Each request has its own index over its prompt and output tokens, held only as
long as the request lives; nothing is shared between requests. The overlap
scheduler launches a step before the host has read the previous step's tokens,
so the kernel aligns the host's proposal on the device (prompt_lookup.cuh).
"""

from __future__ import annotations

import logging
import weakref
from array import array
from typing import TYPE_CHECKING, List, Optional, Sequence

import numpy as np
import torch

from sglang.kernels.ops.speculative.prompt_lookup import (
    build_prompt_lookup_draft,
    prompt_lookup_draft,
)
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_parallel
from sglang.srt.speculative.spec_tp_sync import SpecTpSync, SpecTpSyncSite
from sglang.srt.utils import is_cuda

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo

logger = logging.getLogger(__name__)

# A row substitutes once its suffix match plus the tokens the device confirms
# reaches this length. On public agentic-coding transcripts the estimated gain
# was flat from 4 to 8; larger values lose less where the draft model already
# predicts the copied text.
MIN_MATCH = 8
# A search tries suffix matches of 5, then 4, then 3 tokens, over the most recent
# occurrences of the suffix's 3-gram; arbitrary but cheap bounds.
_NGRAM_MIN, _NGRAM_MAX, _MATCH_CAP, _CANDIDATES = 3, 5, 32, 64
_K1, _K2, _K3, _MASK = 0x9E3779B1, 0x85EBCA77, 0xC2B2AE3D, 0xFFFFFFFF


def _hash3(tokens: np.ndarray) -> np.ndarray:
    t = tokens.astype(np.uint32)
    return (
        (t[:-2] * np.uint32(_K1))
        ^ (t[1:-1] * np.uint32(_K2))
        ^ (t[2:] * np.uint32(_K3))
    )


def _hash1(a: int, b: int, c: int) -> int:
    """_hash3 of one 3-gram, on Python ints: faster for the few tokens a step adds."""
    return ((a * _K1) ^ (b * _K2) ^ (c * _K3)) & _MASK


class _SuffixIndex:
    """One request's tokens, a hash per 3-gram, and its current suffix match."""

    __slots__ = (
        "num_prompt",
        "tokens",
        "keys",
        "match_end",
        "match_len",
        "continuation",
    )

    def __init__(self, prompt: Sequence[int], output: Sequence[int], look: int):
        self.num_prompt = len(prompt)
        self.tokens = array("q", prompt)
        self.tokens.extend(output)
        n = len(self.tokens)
        self.keys = np.empty(n + 1024, dtype=np.uint32)
        if n >= 3:
            self.keys[: n - 2] = _hash3(np.frombuffer(self.tokens, dtype=np.int64))
        self._search()
        self.continuation = self._continue(look)

    def advance(self, new_tokens: List[int], look: int) -> None:
        """Append tokens; follow the match if it predicted them, else search again."""
        cur, n = self.continuation, len(new_tokens)
        followed = cur is not None and n <= len(cur) and cur[:n].tolist() == new_tokens
        self._extend(new_tokens)
        if followed:
            self.match_end += n
            self.match_len = min(_MATCH_CAP, self.match_len + n)
        else:
            self._search()
        self.continuation = self._continue(look)

    def _extend(self, new_tokens: List[int]) -> None:
        tokens = self.tokens
        first = max(len(tokens) - 2, 0)
        tokens.extend(new_tokens)
        end = len(tokens) - 2
        if end > len(self.keys):
            grown = np.empty(2 * end + 1024, dtype=np.uint32)
            grown[:first] = self.keys[:first]
            self.keys = grown
        keys = self.keys
        for i in range(first, end):
            keys[i] = _hash1(tokens[i], tokens[i + 1], tokens[i + 2])

    def _search(self) -> None:
        """Longest suffix match (5, 4, then 3 tokens), most recent occurrence first."""
        tokens = self.tokens
        q = len(tokens)
        self.match_end, self.match_len = -1, 0
        if q <= _NGRAM_MIN:
            return
        m = q - _NGRAM_MIN
        hits = np.flatnonzero(self.keys[:m] == self.keys[m])
        a, b, c = tokens[m], tokens[m + 1], tokens[m + 2]
        best, n_best = -1, 0
        for i in reversed(hits[-_CANDIDATES:].tolist()):
            # Token checks: a hash collision is never a match.
            if tokens[i] != a or tokens[i + 1] != b or tokens[i + 2] != c:
                continue
            n = _NGRAM_MIN
            while (
                n < _NGRAM_MAX
                and i - n + 2 >= 0
                and tokens[i - n + 2] == tokens[q - n - 1]
            ):
                n += 1
            if n > n_best:
                best, n_best = i, n
                if n == _NGRAM_MAX:
                    break
        if best < 0:
            return
        n = n_best
        while (
            n < _MATCH_CAP
            and best - n + 2 >= 0
            and tokens[best - n + 2] == tokens[q - n - 1]
        ):
            n += 1
        self.match_end, self.match_len = best + _NGRAM_MIN, n

    def _continue(self, look: int) -> Optional[array]:
        """The `look` tokens after the match, repeating with its period past the end."""
        start, tokens = self.match_end, self.tokens
        if start < 0:
            return None
        if start + look <= len(tokens):
            return tokens[start : start + look]
        period = tokens[start:]
        return (period * (look // len(period) + 1))[:look]


class DFlashPromptLookup:
    """Per-step draft substitution for one DFlash worker, on every TP rank."""

    def __init__(self, *, block_size: int, tp_sync: SpecTpSync, pack_rows: bool):
        self._block_size = block_size
        # A row covers one block past a host that is one verify step behind.
        self._look = 2 * block_size - 1
        self._tp_sync = tp_sync
        # Ranks that receive rank 0's rows skip the host index.
        self._pack_rows = pack_rows
        self._indices: weakref.WeakKeyDictionary[Req, _SuffixIndex] = (
            weakref.WeakKeyDictionary()
        )
        self._no_proposal = array("q", [0] * (self._look + 2))
        # [request slots, 2 * block_size], allocated once the request pool exists.
        self._history: Optional[torch.Tensor] = None

    def substitute_drafts(
        self,
        *,
        reqs: List[Req],
        req_pool_indices: torch.Tensor,
        draft_tokens: torch.Tensor,
        prefix_lens: torch.Tensor,
        num_req_slots: int,
    ) -> None:
        """Swap row drafts in place; draft_tokens is [bs, block_size], bonus first."""
        if not reqs:
            return
        device = draft_tokens.device
        if self._history is None:
            self._history = torch.zeros(
                (num_req_slots, 2 * self._block_size), dtype=torch.int64, device=device
            )
        proposals = self._proposals(reqs=reqs, device=device)
        self._tp_sync.sync(SpecTpSyncSite.DFLASH_PROMPT_LOOKUP, proposals)
        prompt_lookup_draft(
            draft_tokens,
            proposals,
            req_pool_indices.to(torch.int64),
            prefix_lens.to(torch.int64),
            self._history,
            MIN_MATCH,
        )

    def _proposals(self, *, reqs: List[Req], device: torch.device) -> torch.Tensor:
        shape = (len(reqs), self._look + 2)
        if not self._pack_rows:
            return torch.empty(shape, dtype=torch.int64, device=device)
        rows = array("q")
        for req in reqs:
            rows.extend(self._proposal_row(req))
        host = torch.frombuffer(rows, dtype=torch.int64).view(shape).pin_memory()
        # The caching host allocator keeps the pinned block until this copy has run.
        return host.to(device, non_blocking=True)

    def _proposal_row(self, req: Req) -> array:
        """[continuation, base, match_len] for the request; see prompt_lookup.cuh."""
        prompt, output = req.origin_input_ids, req.output_ids
        index = self._indices.get(req)
        total = len(prompt) + len(output)
        if (
            index is None
            or index.num_prompt != len(prompt)
            or len(index.tokens) > total
        ):
            index = _SuffixIndex(prompt, output, self._look)
            self._indices[req] = index
        elif len(index.tokens) < total:
            index.advance(list(output[len(index.tokens) - len(prompt) :]), self._look)
        if index.continuation is None:
            return self._no_proposal
        row = array("q", index.continuation)
        row.append(len(index.tokens))
        row.append(index.match_len)
        return row


def verify_is_argmax(sampling_info: Optional[SamplingBatchInfo]) -> bool:
    """Greedy rows, no logit adjustment: verify accepts a draft iff it is the argmax.

    Penalties and custom processors are applied per verify step from the committed
    history, so under them the outputs would depend on where steps begin.
    """
    if sampling_info is None:
        return True
    penalizer = sampling_info.penalizer_orchestrator
    return (
        sampling_info.is_all_greedy
        and not sampling_info.has_custom_logit_processor
        and (penalizer is None or not penalizer.is_required)
        and sampling_info.logit_bias is None
        and sampling_info.sampling_mask_batch_indices is None
    )


def _refusal(*, block_size: int) -> Optional[str]:
    parallel = get_parallel()
    if not is_cuda():
        return "it needs CUDA"
    if parallel.attn_dp_enabled:
        return "DP attention is not supported"
    if parallel.pp_size > 1:
        return "pipeline parallelism is not supported"
    if not 2 <= block_size <= 64:
        return f"the draft block size {block_size} is outside 2..64"
    return None


def create_prompt_lookup(
    *, block_size: int, tp_sync: SpecTpSync
) -> Optional[DFlashPromptLookup]:
    """The DFlash worker's prompt-lookup hook, or None when it is off or unsupported."""
    if not envs.SGLANG_ENABLE_DFLASH_PROMPT_LOOKUP.get():
        return None
    reason = _refusal(block_size=block_size)
    tp_rank = get_parallel().tp_rank
    if reason is not None:
        if tp_rank == 0:
            logger.warning("DFlash prompt lookup stays off: %s.", reason)
        return None
    # Built at startup on every rank: a first-use build would stall a decode step.
    build_prompt_lookup_draft(block_size)
    if tp_rank == 0:
        logger.info("DFlash prompt lookup on (min match %d tokens).", MIN_MATCH)
    return DFlashPromptLookup(
        block_size=block_size,
        tp_sync=tp_sync,
        pack_rows=tp_rank == 0
        or not tp_sync.enabled(SpecTpSyncSite.DFLASH_PROMPT_LOOKUP),
    )
