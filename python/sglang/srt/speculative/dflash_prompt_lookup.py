from array import array
from typing import Dict, Optional, Tuple

import torch

from sglang.kernels.ops.speculative.prompt_lookup import prompt_lookup_append, prompt_lookup_propose
from sglang.srt.runtime_context import get_spec


def resolve_min_match(block_size: int) -> int:
    return block_size if get_spec().speculative_dflash_prompt_lookup else 0


def resolve_long_block(block_size: int) -> int:
    return 2 * block_size if resolve_min_match(block_size) > 0 else 0


class DFlashPromptLookup:
    def __init__(
        self, *, req_to_token: torch.Tensor, num_drafts: int, max_ngram: int, min_match: int, max_bs: int) -> None:
        device = req_to_token.device
        self.token_table = torch.zeros_like(req_to_token)
        self.width = int(req_to_token.shape[1])
        self.num_drafts = int(num_drafts)
        self.max_ngram = int(max_ngram)
        self.min_match = int(min_match)
        self.best_keys = torch.zeros((max_bs,), dtype=torch.int64, device=device)
        self._proposals = torch.zeros((max_bs, self.num_drafts), dtype=torch.int64, device=device)
        self._match_lens = torch.zeros((max_bs,), dtype=torch.int32, device=device)
        self._row_state: Dict[int, Tuple[str, int]] = {}

    def record_extend(self, *, reqs, next_token_ids: torch.Tensor) -> None:
        device = self.token_table.device
        rows, ends = [], []
        for req in reqs:
            row = int(req.kv.req_pool_idx)
            fill_ids = req.get_fill_ids()
            if fill_ids.typecode != "q":
                fill_ids = array("q", fill_ids)
            end = min(len(fill_ids), self.width - 1)
            owner, written = self._row_state.get(row, (None, 0))
            start = written if owner == req.rid and written <= end else 0
            if end > start:
                src = torch.frombuffer(memoryview(fill_ids)[start:end], dtype=torch.int64)
                self.token_table[row, start:end].copy_(src.pin_memory().to(device, non_blocking=True))
            self._row_state[row] = (req.rid, end)
            rows.append(row)
            ends.append(end)
        if not rows:
            return
        rows_t = torch.tensor(rows, dtype=torch.int64, pin_memory=True).to(device, non_blocking=True)
        ends_t = torch.tensor(ends, dtype=torch.int64, pin_memory=True).to(device, non_blocking=True)
        self.token_table[rows_t, ends_t] = next_token_ids[: len(rows)].to(torch.int32)

    def mask_unfilled(self, *, reqs, match_lens: torch.Tensor) -> None:
        unfilled = [
            i for i, req in enumerate(reqs) if self._row_state.get(int(req.kv.req_pool_idx), (None, 0))[0] != req.rid]
        if unfilled:
            index = torch.tensor(unfilled, dtype=torch.int64, pin_memory=True)
            match_lens[index.to(match_lens.device, non_blocking=True)] = 0

    def propose(
        self, *, req_pool_indices: torch.Tensor, prefix_lens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        bs = int(req_pool_indices.shape[0])
        proposals = self._proposals[:bs]
        match_lens = self._match_lens[:bs]
        prompt_lookup_propose(
            token_table=self.token_table, req_pool_indices=req_pool_indices, last_positions=prefix_lens,
            best_keys=self.best_keys, proposals_out=proposals, match_lens_out=match_lens, max_ngram=self.max_ngram,
            max_position=self.width)
        return proposals, match_lens

    def select(
        self, *, draft_next: torch.Tensor, proposals: torch.Tensor, match_lens: torch.Tensor,
        selector_sample: Optional[Tuple[torch.Tensor, torch.Tensor]], out: torch.Tensor) -> torch.Tensor:
        use_lookup = match_lens >= self.min_match
        proposals = proposals[:, : self.num_drafts]
        torch.where(use_lookup[:, None], proposals, draft_next, out=out)
        if selector_sample is not None:
            candidate_ids, q_rows = selector_sample
            rows = use_lookup[:, None, None]
            candidate_ids.copy_(torch.where(rows, proposals[:, :, None].expand_as(candidate_ids), candidate_ids))
            q_rows.copy_(torch.where(rows, torch.ones_like(q_rows), q_rows))
        return use_lookup

    def record_commit(
        self, *, req_pool_indices: torch.Tensor, prefix_lens: torch.Tensor, out_tokens: torch.Tensor,
        commit_lens: torch.Tensor) -> None:
        prompt_lookup_append(
            token_table=self.token_table, req_pool_indices=req_pool_indices, start_positions=prefix_lens + 1,
            tokens=out_tokens, num_tokens=commit_lens)
