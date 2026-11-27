"""DFlash prompt lookup: a request's draft tokens from its own tokens (prompt and output)."""

import torch
import triton
import triton.language as tl

MAX_TOKENS = 131072
MAX_CONTEXT = 16
_BLOCK = 1024


@triton.jit
def _match_kernel(
    tokens_ptr, slots_ptr, lens_ptr, best_ptr, NUM_COLS: tl.constexpr, NUM_BLOCKS: tl.constexpr, MIN_MATCH: tl.constexpr,
    MAX_CONTEXT: tl.constexpr, BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    block = tl.program_id(1)
    num_tokens = tl.load(lens_ptr + b)
    row = tokens_ptr + tl.load(slots_ptr + b) * NUM_COLS
    ends = block * BLOCK + tl.arange(0, BLOCK)
    alive = (ends <= num_tokens - 2) & (ends >= MAX_CONTEXT - 1) & (num_tokens > MAX_CONTEXT)
    context = tl.zeros((BLOCK,), dtype=tl.int64)
    for j in tl.static_range(MAX_CONTEXT):
        last = tl.load(row + tl.maximum(num_tokens - 1 - j, 0))
        alive = alive & (tl.load(row + ends - j, mask=alive, other=-1) == last)
        context += alive.to(tl.int64)
    score = tl.where(context >= MIN_MATCH, context * NUM_COLS + ends, 0)
    tl.store(best_ptr + b * NUM_BLOCKS + block, tl.max(score, axis=0))


def lookup_drafts(tokens: torch.Tensor, slots: torch.Tensor, lens: torch.Tensor, min_match: int, gamma: int):
    num_cols = tokens.shape[1]
    num_blocks = num_cols // _BLOCK
    best = torch.empty((slots.shape[0], num_blocks), dtype=torch.int64, device=tokens.device)
    _match_kernel[(slots.shape[0], num_blocks)](
        tokens, slots, lens, best, NUM_COLS=num_cols, NUM_BLOCKS=num_blocks, MIN_MATCH=min_match, MAX_CONTEXT=MAX_CONTEXT, BLOCK=_BLOCK)
    best = best.amax(dim=1, keepdim=True)
    last = best % num_cols
    follow = last + 1 + torch.arange(gamma, device=tokens.device)
    hits = (last > 0) & (follow < lens[:, None])
    return hits, tokens[slots[:, None], follow.clamp(max=num_cols - 1)].long(), best[:, 0] // num_cols
