"""Prompt lookup for DFLASH: propose a block copied from the request's own prompt."""

from array import array
from typing import Optional, Tuple

import numpy as np
import torch

from sglang.kernels.ops.speculative.dflash import (
    prompt_lookup_triton,
    prompt_store_triton,
)
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_disagg
from sglang.srt.utils.common import is_pin_memory_available

# The n-gram hash is sum(token[j] * _WEIGHT ** (n - j)) mod 2 ** 64; _WEIGHT is odd.
_WEIGHT = 0x9E3779B97F4A7C15
# Most target rows one request verifies in a step: anchor + a chain of 63.
CHAIN_ROWS = 64


def lookup_ngram() -> int:
    """The lookup's n-gram length, 0 = off. Off under PD disaggregation: decode-side
    requests skip the prefill that stores their prompt, so a row keeps a stale one."""
    ngram = envs.SGLANG_DFLASH_PROMPT_LOOKUP_NGRAM.get()
    return ngram if ngram > 0 and get_disagg().disaggregation_mode == "null" else 0


def chain_rows() -> int:
    on = envs.SGLANG_DFLASH_PROMPT_LOOKUP_CHAIN.get() and lookup_ngram() > 0
    return CHAIN_ROWS if on else 0


class PromptLookup:
    """Per-request token rows on the device (never shared); a step binary-searches the
    row's prompt for its last `ngram` tokens. The target verify decides what commits."""

    def __init__(self, ngram: int, block_size: int, rows: int, width: int, device):
        if not 0 < ngram <= width:
            raise ValueError(f"prompt lookup needs 0 < ngram <= {width}, got {ngram}")
        self.ngram = ngram
        # A row per request slot; spare columns fit a full verify at the context end.
        spare = max(block_size, chain_rows())
        shape = (rows, width + spare)
        self.tokens = torch.zeros(shape, dtype=torch.int32, device=device)
        # Sorted keys hash << bits | start: a hash's largest key is its latest copy.
        self.index = torch.zeros(shape, dtype=torch.int64, device=device)
        self.bits = shape[1].bit_length()
        self.prompt_len = torch.zeros(rows, dtype=torch.long, device=device)
        # Position past each row's reply: prompt + max_new_tokens (unbounded until set).
        self.reply_end = torch.full((rows,), 1 << 40, dtype=torch.long, device=device)
        # Pinned staging rows: uploads queue behind device work, no wait, no allocation.
        self._stage = torch.zeros(
            shape, dtype=torch.int32, pin_memory=is_pin_memory_available(device)
        )
        weights = [pow(_WEIGHT, ngram - j, 1 << 64) for j in range(ngram)]
        self._powers = torch.tensor(
            [w - (w >> 63 << 64) for w in weights], dtype=torch.int64, device=device
        )
        self._ahead = torch.arange(spare, device=device)
        # Last copy length per row; host-mirror readers must wait for the propose.
        self.chain_len = torch.zeros(rows, dtype=torch.int32, device=device)
        self.chain_len_host = torch.zeros(
            rows, dtype=torch.int32, pin_memory=is_pin_memory_available(device)
        )
        self._starts = torch.arange(shape[1], device=device)

    def _key(self, code: torch.Tensor) -> torch.Tensor:
        return ((code >> (self.bits + 1)) & ((1 << (63 - self.bits)) - 1)) << self.bits

    def store_prompt(self, row: int, prompt: array, generated: array) -> None:
        prompt_len = len(prompt)
        end = prompt_len + len(generated)
        stage = self._stage[row]
        host = stage.numpy()
        host[:prompt_len] = np.frombuffer(prompt, dtype=np.int64)
        host[prompt_len:end] = np.frombuffer(generated, dtype=np.int64)
        tokens = self.tokens[row]
        tokens[:end].copy_(stage[:end], non_blocking=True)
        # fill_ only enqueues; `prompt_len[row] = int` would wait for the device.
        self.prompt_len[row].fill_(prompt_len)
        # Starts whose n-gram and next token lie in the prompt.
        limit = prompt_len - self.ngram
        if limit > 0:
            grams = tokens[:prompt_len].unfold(0, self.ngram, 1)[:limit]
            keys = self._key((grams * self._powers).sum(1)) | self._starts[:limit]
            self.index[row, :limit] = keys.sort().values

    def store_prompts(self, reqs) -> None:
        """Store each prefilled request's row. Media or embedding requests propose
        nothing: their placeholder ids (hashes for media) are not text to copy."""
        for req in reqs:
            row = req.kv.req_pool_idx
            if req.multimodal_inputs is None and req.input_embeds is None:
                self.store_prompt(row, req.origin_input_ids, req.output_ids)
                budget = req.sampling_params.max_new_tokens
                if not isinstance(budget, int):
                    budget = 1 << 40
                self.reply_end[row].fill_(len(req.origin_input_ids) + budget)
            else:
                # No copy source: propose never matches a row with no prompt.
                self.prompt_len[row].fill_(0)

    def store(
        self, rows: torch.Tensor, start: torch.Tensor, tokens: torch.Tensor
    ) -> None:
        if self.tokens.is_cuda:
            prompt_store_triton(self.tokens, rows, start, tokens.contiguous())
            return
        cols = start.view(-1, 1) + self._ahead[: tokens.shape[1]]
        self.tokens[rows.view(-1, 1), cols] = tokens.to(self.tokens.dtype)

    def propose(
        self,
        rows: torch.Tensor,
        last: torch.Tensor,
        drafts: torch.Tensor,
        limit: Optional[torch.Tensor] = None,
        extra: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Copy the prompt after each row's latest match of its last `ngram` tokens
        into `drafts`, then `extra`, up to `limit`; returns the written mask."""
        if self.tokens.is_cuda:
            used = prompt_lookup_triton(
                self.tokens,
                self.index,
                self._powers,
                rows,
                last,
                self.prompt_len,
                drafts,
                self.ngram,
                self.chain_len,
                limit,
                extra,
            )
            if limit is not None:
                self.chain_len_host.copy_(self.chain_len, non_blocking=True)
            return used
        n, low = self.ngram, (1 << self.bits) - 1
        head = drafts.shape[1]
        slots = head if extra is None else head + extra.shape[1]
        used = torch.zeros((drafts.shape[0], slots), dtype=torch.bool)
        for i, (row, newest) in enumerate(zip(rows.tolist(), last.tolist())):
            self.chain_len[row] = 0
            prompt_len = int(self.prompt_len[row])
            # As in the kernel.
            if prompt_len <= n or newest - (n - 1) < prompt_len:
                continue
            query = self.tokens[row, newest - (n - 1) : newest + 1]
            top = int(self._key((query * self._powers).sum())) | low
            keys = self.index[row, : prompt_len - n]
            at = int(torch.searchsorted(keys, top, right=True)) - 1
            key = int(keys[at]) if at >= 0 else -1
            start = key & low
            if key >> self.bits != top >> self.bits or not torch.equal(
                self.tokens[row, start : start + n], query
            ):
                continue
            room = slots if limit is None else min(slots, int(limit[i]))
            copied = self.tokens[row, start + n : prompt_len][:room]
            drafts[i, : min(copied.numel(), head)] = copied[:head]
            if copied.numel() > head:
                extra[i, : copied.numel() - head] = copied[head:]
            used[i, : copied.numel()] = True
            self.chain_len[row] = copied.numel()
        if limit is not None:
            self.chain_len_host.copy_(self.chain_len)
        return used

    @staticmethod
    def certain(
        used: torch.Tensor,
        drafts: torch.Tensor,
        candidate_ids: torch.Tensor,
        q_rows: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Proposals [bs, k, top_k] with all mass on the copy where `used` [bs, k]."""
        mask = used.unsqueeze(-1)
        return (
            torch.where(mask, drafts.unsqueeze(-1), candidate_ids),
            q_rows.masked_fill(mask, 1.0),
        )
