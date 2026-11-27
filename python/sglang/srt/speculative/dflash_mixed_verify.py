"""DFLASH mixed verify: running requests verify a full draft block inside a prefill batch.

With ``--speculative-dflash-mixed-verify`` a mixed-chunk batch carries each running
request as a ``block_size``-token extend row (its pending bonus token, then the draft
block) instead of a 1-token row. One target extend forward then serves both the
prefill rows and the verify rows; the verify rows' logits go through the same greedy
accept as a decode step, so a running request commits 1..block_size tokens per
prefill instead of stalling (plain scheduling) or committing one (mixed chunk).

Row layout of a mixed verify batch: prefill rows first, then the running requests
("tails"), each tail exactly ``block_size`` tokens long.
"""

import logging
from typing import List, Optional, Sequence

import torch

logger = logging.getLogger(__name__)


def resolve_mixed_verify_block_size(
    *, is_mixed_chunk: bool, is_hybrid_ssm: bool, spec
) -> Optional[int]:
    """Tail width of a mixed batch under mixed verify, or None to keep 1-token tails."""
    if not (
        is_mixed_chunk
        and spec.speculative_dflash_mixed_verify
        and spec.speculative_algorithm == "DFLASH"
    ):
        return None
    # A tail's verify block runs through the extend path, which keeps no
    # per-position SSM states and skips the compact draft cache's bookkeeping.
    unsupported = [
        name
        for name, present in (
            ("hybrid SSM models", is_hybrid_ssm),
            (
                "--speculative-draft-window-size",
                spec.speculative_draft_window_size is not None,
            ),
        )
        if present
    ]
    if unsupported:
        logger.warning(
            "DFLASH mixed verify is off: not supported with %s.", ", ".join(unsupported)
        )
        return None
    return int(spec.speculative_num_draft_tokens)


def is_plain_greedy(sampling_info) -> bool:
    """True when sampling is a plain argmax: no penalties, biases, masks or processors."""
    if sampling_info is None:
        return True
    penalizer = sampling_info.penalizer_orchestrator
    return (
        sampling_info.is_all_greedy
        and not sampling_info.has_custom_logit_processor
        and getattr(sampling_info, "acc_linear_penalties", None) is None
        and (penalizer is None or not penalizer.is_required)
        and getattr(sampling_info, "grammar_mask", None) is None
        and sampling_info.logit_bias is None
        and sampling_info.sampling_mask_batch_indices is None
    )


def tail_cache_locs(
    *,
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    base: torch.Tensor,
    width: int,
) -> torch.Tensor:
    """KV slots of each tail's ``width`` positions starting at ``base``, flattened row-major."""
    offsets = torch.arange(width, device=base.device, dtype=torch.int64)
    cols = base.to(torch.int64).unsqueeze(1) + offsets
    rows = req_pool_indices.to(torch.int64).unsqueeze(1).expand_as(cols)
    return req_to_token[rows, cols].reshape(-1)


def logits_row_indices(
    *, extend_lens: Sequence[int], num_tails: int, width: int, device
) -> torch.Tensor:
    """Hidden-state rows that need logits: each prefill row's last token, every tail token."""
    num_prefill = len(extend_lens) - num_tails
    assert num_prefill >= 0 and all(n == width for n in extend_lens[num_prefill:]), (
        "mixed verify tails must be block_size tokens each"
    )
    ends = torch.tensor(extend_lens[:num_prefill], dtype=torch.int64).cumsum(0) - 1
    tail_start = sum(extend_lens[:num_prefill])
    tails = torch.arange(tail_start, tail_start + num_tails * width, dtype=torch.int64)
    return torch.cat([ends, tails]).to(device, non_blocking=True)


def split_row_tokens(
    *,
    next_token_ids: List[int],
    accept_lens: Optional[List[int]],
    num_tails: int,
    width: int,
) -> list:
    """Per-request outputs of a mixed verify result: an int per prefill row, a list per tail.

    ``next_token_ids`` holds the prefill rows' sampled tokens followed by each tail's
    ``width``-wide verify output, of which the first ``accept_lens[i]`` are committed.
    """
    if not num_tails:
        return next_token_ids
    num_prefill = len(next_token_ids) - num_tails * width
    assert accept_lens is not None and len(accept_lens) == num_tails
    rows = list(next_token_ids[:num_prefill])
    for i, n in enumerate(accept_lens):
        start = num_prefill + i * width
        rows.append(list(next_token_ids[start : start + n]))
    return rows


def num_mixed_tail_tokens(
    *,
    running_bs: int,
    is_mixed_chunk: bool,
    mixed_verify_block_size: Optional[int],
    continues_chunked_req: bool,
    min_running_reqs: int,
) -> int:
    """Prefill budget held back for the running requests' rows of a mixed batch."""
    if not is_mixed_chunk:
        return 0
    if mixed_verify_block_size is None:
        return running_bs
    # Such a batch is never mixed (can_mix_verify); keep its chunk full size.
    if continues_chunked_req or running_bs < min_running_reqs:
        return 0
    return running_bs * mixed_verify_block_size


def can_mix_verify(
    *, new_batch, running_batch, carries_chunked_prefill: bool, min_running_reqs: int
) -> bool:
    """Whether the running batch may verify inside ``new_batch``: plain greedy rows only."""
    # A batch with any chunk of a chunked prefill runs alone: requests finishing
    # in it would queue new turns behind the rest of that prompt.
    return (
        not carries_chunked_prefill
        and running_batch.batch_size() >= min_running_reqs
        and not new_batch.has_grammar
        and not running_batch.has_grammar
        and not new_batch.return_hidden_states
        and not running_batch.return_hidden_states
        and is_plain_greedy(new_batch.sampling_info)
        and is_plain_greedy(running_batch.sampling_info)
    )
