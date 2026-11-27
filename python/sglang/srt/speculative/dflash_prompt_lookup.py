"""Request-local proposals enabled by SGLANG_ENABLE_DFLASH_PROMPT_LOOKUP.

The target still verifies every proposed token. Only wholly greedy batches with
host-visible committed histories participate; no external corpus is consulted.
"""

import torch


def lookup_prompt_suffix(tokens, limit: int) -> list[int]:
    """Prefer the longest suffix match, then its most recent prior occurrence.

    Only already observed request tokens are searchable. Bounded suffix/search
    windows avoid building a persistent corpus or retaining a departed request.
    """
    if limit <= 0 or len(tokens) < 4:
        return []
    tokens = list(tokens[-16384:])
    for width in range(min(16, len(tokens) - 1), 1, -1):
        suffix = tokens[-width:]
        for start in range(len(tokens) - width - 1, -1, -1):
            if tokens[start : start + width] == suffix:
                end = start + width
                return tokens[end : end + limit]
    return []


def augment_dflash_prompt_lookup(
    draft_tokens,
    requests,
    sampling_info,
    prefix_lens_cpu,
    *,
    enabled: bool,
    selector_sample,
) -> None:
    """Overwrite a draft prefix, never the seed or target acceptance policy.

    Mixed/stochastic batches and sampled proposal distributions stay untouched.
    Overlap can leave CPU histories behind the GPU seed; skip those rows rather
    than synchronizing device state. The device seed check is stream-ordered.
    """
    if (
        not enabled
        or sampling_info is None
        or not sampling_info.is_all_greedy
        or selector_sample is not None
        or prefix_lens_cpu is None
        or prefix_lens_cpu.device.type != "cpu"
        or len(requests) != draft_tokens.shape[0]
        or prefix_lens_cpu.numel() != len(requests)
        or draft_tokens.shape[1] < 2
        or any(
            req.sampling_params.temperature != 0 and req.sampling_params.top_k != 1
            for req in requests
        )
    ):
        return
    for row, req in enumerate(requests):
        if getattr(req, "multimodal_inputs", None) is not None:
            continue
        history_length = len(req.origin_input_ids) + len(req.output_ids)
        if history_length != int(prefix_lens_cpu[row]) + 1:
            continue
        history = list(req.output_ids[-16384:])
        if len(history) < 16384:
            history = list(req.origin_input_ids[-(16384 - len(history)) :]) + history
        proposal = lookup_prompt_suffix(history, draft_tokens.shape[1] - 1)
        if not proposal:
            continue
        vocab_size = getattr(req, "vocab_size", None)
        if any(
            token < 0 or (vocab_size is not None and token >= vocab_size)
            for token in proposal
        ):
            continue
        proposed = torch.tensor(
            proposal, dtype=draft_tokens.dtype, device=draft_tokens.device
        )
        destination = draft_tokens[row, 1 : 1 + len(proposal)]
        destination.copy_(
            torch.where(draft_tokens[row, 0] == history[-1], proposed, destination)
        )
