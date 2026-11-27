"""Prompt-lookup drafts from a request's own tokens, on device.

Each request keeps its token history (prompt, committed output and the pending
bonus token) in a row of a ``[num_req_slots, width]`` int32 table indexed by
``req_pool_idx``. The proposal for a request is the continuation of the most
recent earlier occurrence of its longest suffix (up to ``max_ngram`` tokens),
as in prompt lookup decoding. Nothing here syncs with the host, so it can run
between the draft forward and the target verify of an overlapped step.
"""

import torch
import triton
import triton.language as tl

_NUM_SPLITS = 32
_BLOCK = 1024


@triton.jit
def _longest_suffix_match_kernel(
    history_ptr,
    history_stride,
    req_pool_indices_ptr,
    known_lens_ptr,
    best_ptr,
    MAX_NGRAM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """best[req] = max over earlier end positions e of (match_len << 32 | e),
    where match_len is how many tokens ending at e equal the suffix ending at
    the last known token (capped at MAX_NGRAM). Ties go to the latest e."""
    req = tl.program_id(0)
    slot = tl.load(req_pool_indices_ptr + req).to(tl.int64)
    row_ptr = history_ptr + slot * history_stride
    last = tl.load(known_lens_ptr + req).to(tl.int32) - 1
    best = tl.full((), 0, tl.int64)
    for start in range(tl.program_id(1) * BLOCK, last, tl.num_programs(1) * BLOCK):
        ends = start + tl.arange(0, BLOCK)
        alive = ends < last
        num_match = tl.zeros((BLOCK,), tl.int64)
        for t in tl.static_range(MAX_NGRAM):
            alive = alive & (ends >= t)
            token = tl.load(row_ptr + ends - t, mask=alive, other=-1)
            # A live lane implies last > ends >= t, so the clamp only guards
            # the address of dead ones.
            suffix_token = tl.load(row_ptr + tl.maximum(last - t, 0))
            alive = alive & (token == suffix_token)
            num_match += alive.to(tl.int64)
        key = tl.where(num_match > 0, (num_match << 32) | ends.to(tl.int64), 0)
        best = tl.maximum(best, tl.max(key, axis=0))
    tl.atomic_max(best_ptr + req, best)


def propose_from_context(
    history: torch.Tensor,
    req_pool_indices: torch.Tensor,
    known_lens: torch.Tensor,
    num_tokens: int,
    max_ngram: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(tokens [bs, num_tokens], match_lens [bs])``.

    ``history[req_pool_indices[i], :known_lens[i]]`` is request i's known
    sequence. A continuation that runs into the suffix itself repeats with the
    match's period. ``match_lens`` is 0 where nothing matched; the tokens of
    such rows are arbitrary.
    """
    bs = req_pool_indices.shape[0]
    best = torch.zeros((bs,), dtype=torch.int64, device=history.device)
    if bs == 0:
        return history.new_empty((0, num_tokens)), best
    _longest_suffix_match_kernel[(bs, _NUM_SPLITS)](
        history,
        history.stride(0),
        req_pool_indices,
        known_lens,
        best,
        MAX_NGRAM=max_ngram,
        BLOCK=_BLOCK,
    )
    match_lens = best >> 32
    ends = best & 0xFFFFFFFF
    period = (known_lens.to(torch.int64) - 1 - ends).clamp_(min=1)
    offsets = torch.arange(num_tokens, device=history.device)
    cols = ends[:, None] + 1 + offsets[None, :] % period[:, None]
    tokens = history[req_pool_indices.to(torch.int64)[:, None], cols]
    return tokens, match_lens


def propose_from_context_reference(
    sequences: list[list[int]], num_tokens: int, max_ngram: int
) -> tuple[list[list[int]], list[int]]:
    """Plain-Python semantics of ``propose_from_context``, for tests."""
    all_tokens, all_lens = [], []
    for seq in sequences:
        last = len(seq) - 1
        best_len, best_end = 0, 0
        for end in range(last):
            n = 0
            while n < max_ngram and end - n >= 0 and seq[end - n] == seq[last - n]:
                n += 1
            if n > 0 and (n, end) >= (best_len, best_end):
                best_len, best_end = n, end
        period = max(last - best_end, 1)
        all_tokens.append(
            [seq[best_end + 1 + k % period] for k in range(num_tokens)]
            if best_len
            else None
        )
        all_lens.append(best_len)
    return all_tokens, all_lens
