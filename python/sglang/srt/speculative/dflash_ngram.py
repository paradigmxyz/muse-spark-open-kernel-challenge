"""Prompt-lookup drafts from each request's own conversation, spliced into DFlash blocks.

The DFlash drafter only attends to a 2048-token window, so it cannot copy text that
the target repeats from further back (re-emitted code, tool output, file paths).
``DFlashNgramSplicer`` keeps a device-side token history per request slot, finds the
longest recent n-gram match of the sequence's suffix, and overwrites the drafted
tokens of a block with the match's continuation. The verify width is unchanged, so
CUDA graphs and the accept path are untouched; greedy verification keeps outputs
identical because committed tokens are the target's own argmax.

All per-step work is device-side with no host sync, so it composes with overlap
scheduling: the history of step N+1 already contains step N's commit in stream order.
"""

import logging
from array import array
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from sglang.kernels.ops.speculative.dflash_ngram import (
    dflash_ngram_append,
    dflash_ngram_append_torch,
    dflash_ngram_scan,
    dflash_ngram_scan_torch,
    dflash_ngram_splice,
    dflash_ngram_splice_torch,
)

logger = logging.getLogger(__name__)


def plan_extend_upload(
    *,
    extend_reqs: Sequence[Tuple[str, int, Sequence[int], int, int]],
    slot_owner: Dict[int, str],
    slot_valid_len: Dict[int, int],
    hist_width: int,
) -> Optional[np.ndarray]:
    """Rows/cols/tokens ([3, n] int64) to write for an extend batch, or None.

    ``extend_reqs`` holds (rid, req_pool_idx, fill_ids, prefix_len, extend_len).
    A slot last filled by the same request only needs the tokens past what it
    already holds; any other slot is rewritten from position 0, which covers
    radix / HiCache prefix hits whose tokens this forward never saw.
    Updates ``slot_owner`` / ``slot_valid_len`` in place.
    """
    rows: List[np.ndarray] = []
    cols: List[np.ndarray] = []
    tokens: List[np.ndarray] = []
    for rid, slot, fill_ids, prefix_len, extend_len in extend_reqs:
        end = min(int(prefix_len) + int(extend_len), hist_width)
        start = slot_valid_len.get(slot, 0) if slot_owner.get(slot) == rid else 0
        start = min(start, int(prefix_len))
        if end > start:
            chunk = fill_ids[start:end]
            if isinstance(chunk, array) and chunk.typecode == "q":
                # Sliced arrays are copies, so no buffer export outlives this call.
                tokens.append(np.frombuffer(chunk, dtype=np.int64))
            else:
                tokens.append(np.asarray(chunk, dtype=np.int64))
            rows.append(np.full(end - start, slot, dtype=np.int64))
            cols.append(np.arange(start, end, dtype=np.int64))
        slot_owner[slot] = rid
        slot_valid_len[slot] = end
    if not tokens:
        return None
    return np.stack(
        [np.concatenate(rows), np.concatenate(cols), np.concatenate(tokens)]
    )


class DFlashNgramSplicer:
    def __init__(
        self,
        *,
        num_slots: int,
        max_context_len: int,
        block_size: int,
        device: torch.device,
        min_match: int,
        min_match_agree: int,
        max_match: int,
        splice_sampling_rows: bool,
        log_interval: int,
        use_triton: bool,
    ):
        device = torch.device(device)
        self.block_size = int(block_size)
        self.min_match = max(int(min_match), 1)
        # Agreement with the draft model's first draft may lower the bar, never raise it.
        self.min_match_agree = max(min(int(min_match_agree), self.min_match), 1)
        self.max_match = max(int(max_match), self.min_match)
        self.splice_sampling_rows = bool(splice_sampling_rows)
        self.log_interval = int(log_interval)
        self.device = device
        self._pin = device.type == "cuda"
        # Committed-sequence token ids by [req_pool_idx, position]; the slack
        # covers the verify block written past the last committed position.
        self.token_hist = torch.zeros(
            (int(num_slots), int(max_context_len) + 2 * self.block_size),
            dtype=torch.int32,
            device=device,
        )
        self._best_buf = torch.zeros((int(num_slots),), dtype=torch.int32, device=device)
        # [num rows spliced, sum of spliced match lengths], cumulative.
        self.stats = torch.zeros((2,), dtype=torch.int64, device=device)
        self._slot_owner: Dict[int, str] = {}
        self._slot_valid_len: Dict[int, int] = {}
        if use_triton:
            self._scan, self._splice, self._append = (
                dflash_ngram_scan,
                dflash_ngram_splice,
                dflash_ngram_append,
            )
        else:
            self._scan, self._splice, self._append = (
                dflash_ngram_scan_torch,
                dflash_ngram_splice_torch,
                dflash_ngram_append_torch,
            )
        self.enabled = True
        self._splice_call_ct = 0
        self._row_ct = 0

    @property
    def hist_width(self) -> int:
        return int(self.token_hist.shape[1])

    def warmup(self) -> None:
        """Compile every kernel variant decode launches, on scratch tensors.

        Measured on H200: the first scan JITs for ~1.2 s, splice/append ~0.1 s each.
        Dtypes, row width, strides and constexprs match decode's, including the
        splice's row-mask variant (greedy + sampled batches). No splicer state.
        """
        if not self.enabled:
            return
        try:
            device = self.device
            hist = torch.zeros((1, self.hist_width), dtype=torch.int32, device=device)
            req_pool_indices = torch.zeros((1,), dtype=torch.int64, device=device)
            prefix_lens = torch.full(
                (1,), 2 * self.block_size, dtype=torch.int64, device=device
            )
            best = torch.zeros((1,), dtype=torch.int32, device=device)
            draft_tokens = torch.zeros(
                (1, self.block_size), dtype=torch.int64, device=device
            )
            stats = torch.zeros((2,), dtype=torch.int64, device=device)
            self._scan(
                token_hist=hist,
                req_pool_indices=req_pool_indices,
                cur_pos=prefix_lens,
                best_out=best,
                min_match=self.min_match_agree,
                max_match=self.max_match,
            )
            for row_enable in (None, torch.ones((1,), dtype=torch.bool, device=device)):
                self._splice(
                    token_hist=hist,
                    req_pool_indices=req_pool_indices,
                    cur_pos=prefix_lens,
                    best=best,
                    draft_tokens=draft_tokens,
                    row_enable=row_enable,
                    stats=stats,
                    min_match=self.min_match,
                    min_match_agree=self.min_match_agree,
                )
            self._append(
                token_hist=hist,
                req_pool_indices=req_pool_indices,
                prefix_lens=prefix_lens,
                out_tokens=draft_tokens,
                commit_lens=torch.ones((1,), dtype=torch.int32, device=device),
            )
        except Exception as e:
            self._disable("warmup", e)

    def record_extend(
        self,
        *,
        reqs,
        prefix_lens: Sequence[int],
        extend_lens: Sequence[int],
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        next_token_ids: torch.Tensor,
    ) -> None:
        """Write the prompt tokens and the first sampled token of an extend batch."""
        if not self.enabled:
            return
        try:
            packed = plan_extend_upload(
                extend_reqs=[
                    (
                        req.rid,
                        int(req.kv.req_pool_idx),
                        req.full_untruncated_fill_ids,
                        int(prefix_len),
                        int(extend_len),
                    )
                    for req, prefix_len, extend_len in zip(
                        reqs, prefix_lens, extend_lens
                    )
                    if req.kv.req_pool_idx is not None
                ],
                slot_owner=self._slot_owner,
                slot_valid_len=self._slot_valid_len,
                hist_width=self.hist_width,
            )
            if packed is not None:
                packed_cpu = torch.from_numpy(packed)
                if self._pin:
                    packed_cpu = packed_cpu.pin_memory()
                packed_dev = packed_cpu.to(self.device, non_blocking=True)
                self.token_hist[packed_dev[0], packed_dev[1]] = packed_dev[2].to(
                    torch.int32
                )
            bs = int(req_pool_indices.shape[0])
            if bs > 0 and int(next_token_ids.shape[0]) == bs:
                # A non-final chunk's token lands where the next chunk rewrites it.
                pos = seq_lens.to(torch.int64).clamp(max=self.hist_width - 1)
                self.token_hist[req_pool_indices.to(torch.int64), pos] = (
                    next_token_ids.to(torch.int32)
                )
        except Exception as e:
            self._disable("record_extend", e)

    def record_commit(
        self,
        *,
        req_pool_indices: torch.Tensor,
        prefix_lens: torch.Tensor,
        out_tokens: torch.Tensor,
        commit_lens: torch.Tensor,
    ) -> None:
        """Append a verify step's committed tokens after the bonus token at prefix_len."""
        if not self.enabled:
            return
        try:
            self._append(
                token_hist=self.token_hist,
                req_pool_indices=req_pool_indices,
                prefix_lens=prefix_lens,
                out_tokens=out_tokens,
                commit_lens=commit_lens,
            )
        except Exception as e:
            self._disable("record_commit", e)

    def splice(
        self,
        *,
        draft_tokens: torch.Tensor,
        req_pool_indices: torch.Tensor,
        prefix_lens: torch.Tensor,
        sampling_info,
    ) -> None:
        """Overwrite draft_tokens[:, 1:] in place where an n-gram match is taken."""
        if not self.enabled:
            return
        bs = int(draft_tokens.shape[0])
        if bs == 0:
            return
        row_enable = self._row_enable(sampling_info)
        if row_enable is False:
            return
        try:
            if self._best_buf.shape[0] < bs:
                self._best_buf = torch.zeros(
                    (bs,), dtype=torch.int32, device=self.device
                )
            best = self._best_buf[:bs]
            self._scan(
                token_hist=self.token_hist,
                req_pool_indices=req_pool_indices,
                cur_pos=prefix_lens,
                best_out=best,
                min_match=self.min_match_agree,
                max_match=self.max_match,
            )
            self._splice(
                token_hist=self.token_hist,
                req_pool_indices=req_pool_indices,
                cur_pos=prefix_lens,
                best=best,
                draft_tokens=draft_tokens,
                row_enable=row_enable,
                stats=self.stats,
                min_match=self.min_match,
                min_match_agree=self.min_match_agree,
            )
        except Exception as e:
            self._disable("splice", e)
            return
        self._row_ct += bs
        self._splice_call_ct += 1
        if self.log_interval > 0 and self._splice_call_ct % self.log_interval == 0:
            self._log_stats()

    def _row_enable(self, sampling_info):
        """None splices every row, a device mask some, False none."""
        if sampling_info is None or sampling_info.is_all_greedy:
            return None
        if self.splice_sampling_rows:
            return None
        top_ks = sampling_info.top_ks
        if top_ks is None:
            return False
        # top_k == 1 rows verify greedily even on the sampling verify path.
        return (top_ks <= 1).view(-1)

    def _log_stats(self) -> None:
        # Host sync; only reached when the log interval knob is set.
        spliced, match_sum = self.stats.tolist()
        logger.info(
            "DFLASH n-gram splice: rows=%d spliced=%d (%.1f%%) mean_match=%.2f",
            self._row_ct,
            spliced,
            100.0 * spliced / max(self._row_ct, 1),
            match_sum / max(spliced, 1),
        )

    def _disable(self, where: str, error: Exception) -> None:
        self.enabled = False
        logger.warning(
            "DFLASH n-gram splice disabled after %s failed; drafts fall back to DFlash only: %s",
            where,
            error,
        )
