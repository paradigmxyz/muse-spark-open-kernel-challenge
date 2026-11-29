from __future__ import annotations
import logging
from typing import Optional, Sequence
import numpy as np
import torch
from sglang.kernels.ops.speculative.prompt_lookup import (MAX_HISTORY_WIDTH, NUM_STATS, NUM_WIN_COUNTERS, SCAN_CHUNK,
    num_scan_chunks, prompt_lookup_propose, prompt_lookup_update)
from sglang.srt.utils.common import is_pin_memory_available
logger = logging.getLogger(__name__)
_MAX_MATCH = 16
_MIN_MATCH = 8
_COUNTER_CLAMP = 8
_STATS_LOG_INTERVAL_STEPS = 128
class PromptLookup:
    def __init__(self, *, mode: str, req_to_token: torch.Tensor, block_size: int, log_stats: bool) -> None:
        if mode not in ("adaptive", "always", "shadow", "ranked"):
            raise ValueError(f"Unsupported prompt lookup mode: {mode!r}")
        if req_to_token.shape[1] > MAX_HISTORY_WIDTH:
            raise ValueError(f"Prompt lookup supports at most {MAX_HISTORY_WIDTH} tokens per request.")
        device = req_to_token.device
        self._block_size = block_size
        self._min_match = _MIN_MATCH if mode == "always" else 1
        self._ranked = mode == "ranked"
        self._override_floor = {"adaptive": 0, "ranked": 0, "always": -(_COUNTER_CLAMP + 1),
            "shadow": _COUNTER_CLAMP + 1}[mode]
        self.token_history = torch.zeros_like(req_to_token, dtype=torch.int32)
        self._pin = is_pin_memory_available(device)
        self._total_chunks = num_scan_chunks(self.token_history.shape[1])
        self._win_counters = torch.zeros(NUM_WIN_COUNTERS, dtype=torch.int32, device=device)
        self._stats = torch.zeros(NUM_STATS, dtype=torch.int64, device=device)
        self._chunk_keys = self._drafter_tokens = self._lookup_tokens = self._match_buckets = None
        self._num_pending_rows = 0
        self._filled: dict[int, tuple[str, int]] = {}
        self._log_stats = log_stats
        self._num_steps = 0
        self._stats_host = torch.zeros(NUM_STATS, dtype=torch.int64, pin_memory=log_stats)
        self._stats_copied = torch.cuda.Event() if log_stats else None
    def _ensure_step_buffers(self, bs: int) -> None:
        if self._chunk_keys is not None and self._chunk_keys.shape[0] >= bs:
            return
        cap = bs if self._chunk_keys is None else max(bs, self._chunk_keys.shape[0] * 2)
        device = self.token_history.device
        self._chunk_keys = torch.zeros(cap, self._total_chunks, dtype=torch.int32, device=device)
        self._drafter_tokens = torch.zeros(cap, self._block_size, dtype=torch.int32, device=device)
        self._lookup_tokens = torch.zeros_like(self._drafter_tokens)
        self._match_buckets = torch.zeros(cap, dtype=torch.int32, device=device)
    def warm_up(self) -> None:
        device = self.token_history.device
        draft_tokens = torch.zeros(1, self._block_size, dtype=torch.int64, device=device)
        zeros = torch.zeros(1, dtype=torch.int64, device=device)
        ones = torch.ones(1, self._block_size - 1, device=device)
        for confidence in (None, ones):
            self.propose(draft_tokens=draft_tokens, prefix_lens=zeros, req_pool_indices=zeros, max_prefix_len=None,
                confidence=confidence)
            self.observe_verify(target_top1=draft_tokens, accept_lens=zeros)
        self._win_counters.zero_()
        self._stats.zero_()
    def write_prompt_tokens(self, *, rids: Sequence[str], req_pool_indices: Sequence[int],
            fill_ids: Sequence[Sequence[int]], prefix_lens: Sequence[int], extend_lens: Sequence[int]) -> None:
        width = self.token_history.shape[1]
        for rid, row, ids, prefix_len, extend_len in zip(rids, req_pool_indices, fill_ids, prefix_lens, extend_lens):
            if row is None:
                continue
            end = min(int(prefix_len) + int(extend_len), width)
            start = int(prefix_len) if self._filled.get(row) == (rid, prefix_len) else 0
            self._filled[row] = (rid, end)
            if end <= start:
                continue
            tokens = torch.from_numpy(np.asarray(ids[start:end], dtype=np.int32))
            self.token_history[row, start:end].copy_(tokens.pin_memory() if self._pin else tokens, non_blocking=True)
    def propose(self, *, draft_tokens: torch.Tensor, prefix_lens: torch.Tensor, req_pool_indices: torch.Tensor,
            max_prefix_len: Optional[int], confidence: Optional[torch.Tensor] = None,
            ragged_threshold: float = 0.0) -> None:
        bs = draft_tokens.shape[0]
        self._ensure_step_buffers(bs)
        if max_prefix_len is None:
            max_prefix_len = self._total_chunks * SCAN_CHUNK
        prompt_lookup_propose(token_history=self.token_history, req_pool_indices=req_pool_indices.contiguous(),
            prefix_lens=prefix_lens.contiguous(), draft_tokens=draft_tokens, confidence=confidence,
            chunk_keys=self._chunk_keys, win_counters=self._win_counters, drafter_tokens_out=self._drafter_tokens,
            lookup_tokens_out=self._lookup_tokens, match_buckets_out=self._match_buckets, max_prefix_len=max_prefix_len,
            max_match=_MAX_MATCH, min_match=self._min_match, override_floor=self._override_floor, ranked=self._ranked,
            ragged_threshold=ragged_threshold)
        self._num_pending_rows = bs
    def observe_verify(self, *, target_top1: torch.Tensor, accept_lens: torch.Tensor) -> None:
        bs, self._num_pending_rows = self._num_pending_rows, 0
        if bs == 0 or bs != target_top1.shape[0]:
            return
        prompt_lookup_update(drafter_tokens=self._drafter_tokens, lookup_tokens=self._lookup_tokens,
            match_buckets=self._match_buckets, target_top1=target_top1.contiguous(),
            accept_lens=accept_lens.contiguous(), win_counters=self._win_counters, stats=self._stats,
            counter_clamp=_COUNTER_CLAMP)
        self._maybe_log_stats()
    def _maybe_log_stats(self) -> None:
        self._num_steps += 1
        if not self._log_stats or self._num_steps % _STATS_LOG_INTERVAL_STEPS:
            return
        if self._num_steps > _STATS_LOG_INTERVAL_STEPS and self._stats_copied.query():
            s = self._stats_host.tolist()
            logger.info(
                "Prompt lookup: %d decode rows; per drafter confidence bin [matched "
                "rows, lookup won, drafter won, accepted drafts]: %s",
                s[0],
                [s[i : i + 4] for i in range(1, NUM_STATS, 4)],
            )
        self._stats_host.copy_(self._stats, non_blocking=True)
        self._stats_copied.record()
