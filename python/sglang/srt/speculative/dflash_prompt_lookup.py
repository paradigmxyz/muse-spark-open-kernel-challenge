"""Prompt lookup drafting for DFLASH: when a request's recent tokens already
occurred in its own prompt or output, propose what followed them there in place
of the draft model's block. The target verifies the block as usual."""

from array import array
from typing import List

import torch

from sglang.kernels.ops.speculative.context_lookup import propose_from_context
from sglang.srt.utils.common import flatten_arrays_to_int64_tensor

# Matches longer than this rank equal; a min match above it never fires.
PROMPT_LOOKUP_MAX_NGRAM = 16


class PromptLookupDrafter:
    """Owns a ``[num_req_slots, width]`` int32 token table on device. Row
    ``req_pool_idx`` holds the request's tokens by position: prompt, committed
    output and, at ``seq_len``, the pending bonus token."""

    def __init__(
        self,
        *,
        min_match: int,
        num_req_slots: int,
        max_context_len: int,
        block_size: int,
        device: torch.device,
    ):
        if not 1 <= min_match <= PROMPT_LOOKUP_MAX_NGRAM:
            raise ValueError(
                "--speculative-dflash-prompt-lookup-min must be in "
                f"[1, {PROMPT_LOOKUP_MAX_NGRAM}], got {min_match}."
            )
        self.min_match = min_match
        self.block_size = block_size
        # A verify writes up to block_size tokens past seq_len + 1.
        self.tokens = torch.zeros(
            (num_req_slots, max_context_len + 2 * block_size),
            dtype=torch.int32,
            device=device,
        )

    def record_prefill(
        self,
        *,
        fill_ids: List[array],
        req_pool_indices_cpu: List[int],
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        bonus_tokens: torch.Tensor,
    ) -> None:
        """Rewrite each row from the request's full token list, so a reused
        slot or a radix-cache prefix never leaves stale tokens behind."""
        flat = flatten_arrays_to_int64_tensor(
            fill_ids, device=self.tokens.device, pin=self.tokens.is_cuda
        )
        offset = 0
        for slot, ids in zip(req_pool_indices_cpu, fill_ids):
            self.tokens[slot, : len(ids)] = flat[offset : offset + len(ids)]
            offset += len(ids)
        self.tokens[req_pool_indices, seq_lens] = bonus_tokens.to(torch.int32)

    def propose(
        self,
        *,
        req_pool_indices: torch.Tensor,
        prefix_lens: torch.Tensor,
        draft_tokens: torch.Tensor,
    ) -> None:
        """Replace ``draft_tokens[:, 1:]`` in place for rows whose suffix match
        reaches ``min_match``; column 0 is the bonus token at ``prefix_lens``."""
        lookup_tokens, match_lens = propose_from_context(
            self.tokens,
            req_pool_indices,
            prefix_lens + 1,
            num_tokens=draft_tokens.shape[1] - 1,
            max_ngram=PROMPT_LOOKUP_MAX_NGRAM,
        )
        use_lookup = (match_lens >= self.min_match).unsqueeze(1)
        draft_tokens[:, 1:] = torch.where(
            use_lookup, lookup_tokens.to(draft_tokens.dtype), draft_tokens[:, 1:]
        )

    def record_verify(
        self,
        *,
        req_pool_indices: torch.Tensor,
        prefix_lens: torch.Tensor,
        out_tokens: torch.Tensor,
    ) -> None:
        """Store a verify's committed tokens and new bonus after the old bonus.
        Columns past the commit length land beyond the known length and are
        overwritten before they are read."""
        cols = prefix_lens.to(torch.int64)[:, None] + 1 + self._block_offsets()
        self.tokens[req_pool_indices.to(torch.int64)[:, None], cols] = out_tokens.to(
            torch.int32
        )

    def record_mixed_verify(
        self,
        *,
        fill_ids: List[array],
        req_pool_indices_cpu: List[int],
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        bonus_tokens: torch.Tensor,
        tail_prefix_lens: torch.Tensor,
        tail_out_tokens: torch.Tensor,
    ) -> None:
        """A mixed verify batch: its first ``len(fill_ids)`` rows are prefills
        (as ``record_prefill``), the rest running requests' verify blocks (as
        ``record_verify``). ``bonus_tokens`` covers the prefill rows only."""
        num_prefill = len(fill_ids)
        if num_prefill:
            self.record_prefill(
                fill_ids=fill_ids,
                req_pool_indices_cpu=req_pool_indices_cpu,
                req_pool_indices=req_pool_indices[:num_prefill],
                seq_lens=seq_lens[:num_prefill],
                bonus_tokens=bonus_tokens,
            )
        self.record_verify(
            req_pool_indices=req_pool_indices[num_prefill:],
            prefix_lens=tail_prefix_lens,
            out_tokens=tail_out_tokens,
        )

    def _block_offsets(self) -> torch.Tensor:
        return torch.arange(self.block_size, device=self.tokens.device)
