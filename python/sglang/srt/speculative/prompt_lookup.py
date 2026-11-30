"""Per-request prompt lookup for fixed-block speculative decoding.

Each request slot keeps its own token history on the device, laid out like
``req_to_token``: the whole prompt is written when the request is prefilled
and every decode step appends its committed tokens. Before verify, a row whose
last ``min_match`` tokens occur earlier in its own history has its draft
tokens replaced by the tokens that followed the most recent such occurrence.

Matching reads only the request's own row and uses integer device ops, so it
adds no host synchronization and gives the same proposal on every rank.
Verification is unchanged, so the committed tokens are the same as without
lookup; only the number accepted per step can change.
"""

from typing import List, Optional

import torch


def propose_prompt_lookup(
    history: torch.Tensor,
    hist_lens: torch.Tensor,
    min_match: int,
    num_tokens: int,
):
    """Find each row's continuation of its last ``min_match`` tokens.

    Args:
        history: ``[bs, width]`` token ids; row ``i`` is valid on
            ``[0, hist_lens[i])`` and arbitrary after it.
        hist_lens: ``[bs]`` number of valid tokens per row.

    Returns:
        ``(tokens, valid)``, both ``[bs, num_tokens]``. ``valid[i, j]`` is true
        when row ``i`` has a match and the continuation reaches column ``j``
        before running into the current suffix.
    """
    bs, width = history.shape
    device = history.device
    hist_lens = hist_lens.to(torch.int64)
    suffix_start = hist_lens - min_match
    offsets = torch.arange(min_match, device=device)
    suffix_idx = (suffix_start[:, None] + offsets).clamp(0, width - 1)
    suffix = history.gather(1, suffix_idx)

    windows = history.unfold(1, min_match, 1)
    hit = (windows == suffix[:, None, :]).all(dim=-1)
    starts = torch.arange(hit.shape[1], device=device, dtype=torch.int32)
    # Only occurrences that start before the suffix itself count; this also
    # masks out stale tokens left past the end of a reused slot.
    hit &= starts[None, :] < suffix_start[:, None]
    best = torch.where(hit, starts, -1).amax(dim=1).to(torch.int64)

    src = best + min_match
    avail = (hist_lens - src).clamp(max=num_tokens)
    cols = torch.arange(num_tokens, device=device)
    tokens = history.gather(1, (src[:, None] + cols).clamp(0, width - 1))
    valid = (best >= 0)[:, None] & (cols[None, :] < avail[:, None])
    return tokens, valid


class PromptLookup:
    """Device token history per request slot plus the lookup over it."""

    def __init__(self, min_match: int, num_draft: int, pin_memory: bool = False):
        self.min_match = int(min_match)
        self.num_draft = int(num_draft)
        self.pin_memory = pin_memory
        self.tokens: Optional[torch.Tensor] = None

    def ensure(self, num_slots: int, width: int, device) -> None:
        if self.tokens is None:
            self.tokens = torch.zeros(
                (num_slots, width), dtype=torch.int32, device=device
            )

    def write_prefill(
        self,
        req_pool_indices: List[int],
        fill_ids: List,
        req_pool_indices_dev: torch.Tensor,
        seq_lens: torch.Tensor,
        next_token_ids: torch.Tensor,
    ) -> None:
        """Write each request's tokens so far, then its sampled next token.

        ``fill_ids`` holds every token the prefill forward covers, including the
        cached prefix. For a chunk that is not the last, the next token lands
        where the following chunk will write its own tokens.
        """
        width = self.tokens.shape[1]
        for idx, ids in zip(req_pool_indices, fill_ids):
            n = min(len(ids), width)
            if n == 0:
                continue
            if getattr(ids, "typecode", None) == "q":
                src = torch.frombuffer(ids, dtype=torch.int64, count=n)
            else:
                src = torch.tensor(ids[:n], dtype=torch.int64)
            host = torch.empty((n,), dtype=torch.int32, pin_memory=self.pin_memory)
            host.copy_(src)
            self.tokens[idx, :n].copy_(host, non_blocking=self.pin_memory)
        rows = req_pool_indices_dev.to(torch.int64)
        cols = seq_lens.to(torch.int64).clamp(max=width - 1)
        self.tokens[rows, cols] = next_token_ids.to(torch.int32)

    def append(
        self,
        req_pool_indices: torch.Tensor,
        prefix_lens: torch.Tensor,
        out_tokens: torch.Tensor,
    ) -> None:
        """Append a verify step's committed tokens.

        Row ``i`` of ``out_tokens`` holds the tokens at positions
        ``prefix_lens[i] + 1`` onward; columns past its commit length are
        written too and are overwritten by the next step.
        """
        if self.tokens is None:
            return
        width = self.tokens.shape[1]
        offsets = torch.arange(1, out_tokens.shape[1] + 1, device=out_tokens.device)
        cols = (prefix_lens.to(torch.int64)[:, None] + offsets).clamp(max=width - 1)
        rows = req_pool_indices.to(torch.int64)[:, None]
        self.tokens[rows, cols] = out_tokens.to(torch.int32)

    def apply(
        self,
        req_pool_indices: torch.Tensor,
        prefix_lens: torch.Tensor,
        draft_tokens: torch.Tensor,
    ) -> None:
        """Replace drafted tokens in place where a row's history has a match.

        ``draft_tokens[:, 0]`` is the last committed token, at position
        ``prefix_lens``; columns ``1:`` are the proposals.
        """
        if self.tokens is None:
            return
        history = self.tokens.index_select(0, req_pool_indices.to(torch.int64))
        tokens, valid = propose_prompt_lookup(
            history, prefix_lens + 1, self.min_match, self.num_draft
        )
        proposals = draft_tokens[:, 1:]
        proposals.copy_(torch.where(valid, tokens.to(proposals.dtype), proposals))
