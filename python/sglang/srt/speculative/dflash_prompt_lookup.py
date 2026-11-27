"""Prompt-lookup drafts for DFlash.

When a request's last ``MIN_MATCH`` tokens (pending bonus token included) occurred earlier in its
own history, the tokens that followed replace the draft model's proposals for this step. A copied
draft is a deterministic one-hot proposal, so chain verification still yields the target distribution.
"""

import logging
from typing import List, Optional, Tuple

import torch

from sglang.kernels.ops.speculative.prompt_lookup import (
    prompt_lookup_draft,
    record_slot_tokens,
)
from sglang.srt.mem_cache.allocator.hisparse import HiSparseTokenToKVPoolAllocator
from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
from sglang.srt.mem_cache.allocator.unified_hybrid_swa import UnifiedSWAAllocatorBase
from sglang.srt.mem_cache.allocator.unified_mamba import (
    UnifiedMambaTokenToKVPoolAllocator,
)
from sglang.srt.utils import is_pin_memory_available

logger = logging.getLogger(__name__)

# Long enough that a match is a copied span (code, tool output), not a common phrase;
# also accepting 8-15-token matches measured the same end to end, so it is not sensitive.
MIN_MATCH = 16


def _kv_id_bound(allocator, page_size: int) -> int:
    """An upper bound on the KV ids `req_to_token` stores (full-attention ids)."""
    if isinstance(
        allocator, (UnifiedSWAAllocatorBase, UnifiedMambaTokenToKVPoolAllocator)
    ):
        n = allocator.draft_virtual_id_space
    elif isinstance(
        allocator, (SWATokenToKVPoolAllocator, HiSparseTokenToKVPoolAllocator)
    ):
        n = allocator.size_full
    else:
        n = allocator.size
    return int(n) + 2 * page_size


class DFlashPromptLookup:
    """Token ids per KV slot, and the lookup that drafts from them."""

    def __init__(self, *, allocator, page_size: int, max_bs: int, device):
        self._allocator = allocator
        self._page_size = page_size
        # -1 marks a slot whose token was never recorded; the lookup does not
        # match or copy those.
        self.slot_tokens = torch.full((0,), -1, dtype=torch.int32, device=device)
        self._match_end = torch.full((max_bs,), -1, dtype=torch.int32, device=device)
        self.hit = torch.zeros((max_bs,), dtype=torch.int32, device=device)
        self.fit_kv_id_space()

    def fit_kv_id_space(self) -> None:
        """Grow the table to the allocator's current id space (it grows when the
        KV pool is resized after CUDA graph capture)."""
        num_slots = _kv_id_bound(self._allocator, self._page_size)
        if num_slots > self.slot_tokens.numel():
            grown = torch.full(
                (num_slots,), -1, dtype=torch.int32, device=self.slot_tokens.device
            )
            grown[: self.slot_tokens.numel()] = self.slot_tokens
            self.slot_tokens = grown
            logger.info("DFLASH prompt lookup: %d KV slots tracked", num_slots)

    def record(self, *, kv_ids: torch.Tensor, token_ids: torch.Tensor) -> None:
        if kv_ids.numel() != token_ids.numel():
            return
        record_slot_tokens(
            self.slot_tokens,
            kv_ids.reshape(-1).contiguous(),
            token_ids.to(device=kv_ids.device, non_blocking=True)
            .reshape(-1)
            .contiguous(),
        )

    def record_host_loaded(
        self, *, reqs: List, prefix_lens: List[int], req_to_token: torch.Tensor
    ) -> None:
        """Record the prompt tokens whose KV an extend's admission loaded back from
        host memory into freshly allocated slots."""
        kv_ids, token_ids = [], []
        for req, prefix_len in zip(reqs, prefix_lens):
            end = min(int(prefix_len), len(req.origin_input_ids))
            start = max(end - req.host_loaded_length, 0)
            if start >= end:
                continue
            kv_ids.append(req_to_token[req.kv.req_pool_idx, start:end])
            prompt = torch.frombuffer(req.origin_input_ids, dtype=torch.int64)
            token_ids.append(prompt[start:end])
        if kv_ids:
            pin = is_pin_memory_available(req_to_token.device)
            host = torch.cat(token_ids).pin_memory() if pin else torch.cat(token_ids)
            self.record(
                kv_ids=torch.cat(kv_ids),
                token_ids=host.to(req_to_token.device, non_blocking=pin),
            )

    def draft(
        self,
        *,
        draft_tokens: torch.Tensor,
        pending_tokens: torch.Tensor,
        req_to_token: torch.Tensor,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        sampled_draft: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> None:
        """Overwrite ``draft_tokens[b, 1:]`` for the requests with a match; the
        contiguous ``pending_tokens[b]`` sits at position ``seq_lens[b]``. A sampled
        draft's (candidate ids, q) of those rows become one-hot at the copied tokens."""
        bs = draft_tokens.shape[0]
        candidate_ids, q_rows = sampled_draft or (None, None)
        if candidate_ids is not None and not (
            candidate_ids.is_contiguous() and q_rows.is_contiguous()
        ):
            self.hit[:bs].zero_()
            return
        prompt_lookup_draft(
            req_to_token=req_to_token,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            pending_tokens=pending_tokens,
            slot_tokens=self.slot_tokens,
            match_end=self._match_end[:bs],
            out=draft_tokens[:, 1:],
            hit=self.hit[:bs],
            min_match=MIN_MATCH,
            max_seq_len=req_to_token.shape[1],
            candidate_ids=candidate_ids,
            q_rows=q_rows,
        )
