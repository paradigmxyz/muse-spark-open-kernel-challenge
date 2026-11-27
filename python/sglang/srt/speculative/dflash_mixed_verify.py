"""DFLASH verify blocks inside a mixed (prefill + decode) extend forward.

With ``--enable-mixed-chunk`` and ``SGLANG_ENABLE_DFLASH_MIXED_VERIFY``, each
running greedy DFLASH request rides a prefill forward as a ``block_size``-token
extend ``[bonus, drafts]`` at its committed length: the tokens, positions and KV
window a standalone TARGET_VERIFY step uses, under the same causal mask. The
target's logits for every block row feed the same greedy accept; prefill rows
keep their last-row logits. The decode tails sit after every prefill row.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, List, Sequence

import msgspec
import torch

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch


def is_plain_greedy_sampling(sampling_info: Any) -> bool:
    """Greedy with no logit adjustment, so the verify accept is a plain argmax
    (the sampling clause of DFlashWorkerV2._can_skip_verify_logits)."""
    if sampling_info is None:
        return True
    penalizer = sampling_info.penalizer_orchestrator
    return (
        sampling_info.is_all_greedy
        and not sampling_info.has_custom_logit_processor
        and (penalizer is None or not penalizer.is_required)
        and sampling_info.grammar_mask is None
        and sampling_info.logit_bias is None
        and sampling_info.sampling_mask_batch_indices is None
    )


def mixed_tail_len(*, block_size: int, running_batch: ScheduleBatch) -> int:
    """Tokens each decode tail adds to this mixed chunk: a verify block, or 1."""
    if block_size <= 1 or running_batch.is_empty():
        return 1
    # The tail rows of these outputs are laid out per token, not per block.
    if (
        running_batch.has_grammar
        or running_batch.return_logprob
        or running_batch.return_hidden_states
        or any(req.return_sampling_mask for req in running_batch.reqs)
    ):
        return 1
    if not is_plain_greedy_sampling(running_batch.sampling_info):
        return 1
    return block_size


def tail_window_cols(*, base_lens: torch.Tensor, tail_len: int) -> torch.Tensor:
    """``[n, tail_len]`` req_to_token columns of each tail's write window."""
    offsets = torch.arange(tail_len, dtype=base_lens.dtype, device=base_lens.device)
    return base_lens.unsqueeze(1) + offsets


class MixedVerifyLayout(msgspec.Struct, frozen=True):
    """Row layout of a mixed forward whose last ``num_tails`` rows are verify blocks."""

    num_prefill_rows: int
    num_prefill_tokens: int
    num_tails: int
    block_size: int

    @classmethod
    def from_extend_lens(
        cls, *, extend_lens: Sequence[int], num_tails: int, block_size: int
    ) -> MixedVerifyLayout:
        num_prefill_rows = len(extend_lens) - num_tails
        if num_tails <= 0 or num_prefill_rows <= 0:
            raise ValueError(
                f"mixed verify needs prefill rows and tails, got "
                f"{num_prefill_rows} and {num_tails}."
            )
        if any(int(n) != block_size for n in extend_lens[num_prefill_rows:]):
            raise ValueError(
                f"mixed verify tails must extend by {block_size} tokens, got "
                f"{list(extend_lens[num_prefill_rows:])}."
            )
        return cls(
            num_prefill_rows=num_prefill_rows,
            num_prefill_tokens=int(sum(extend_lens[:num_prefill_rows])),
            num_tails=num_tails,
            block_size=block_size,
        )

    @property
    def num_tail_tokens(self) -> int:
        return self.num_tails * self.block_size

    def tail_logits_rows(self, device) -> torch.Tensor:
        """Flat token rows of every tail block, in batch order."""
        start = self.num_prefill_tokens
        return torch.arange(
            start, start + self.num_tail_tokens, dtype=torch.int64, device=device
        )


def tail_accept_tokens(
    *, tokens: List[List[int]], accept_lens: List[int], tail_index: int
) -> List[int]:
    """The committed run (correct drafts + bonus) of one tail, host side."""
    return tokens[tail_index][: accept_lens[tail_index]]
