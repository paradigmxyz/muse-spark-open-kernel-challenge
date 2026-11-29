"""Greedy token selection over softcapped logits of a vocab shard."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _softcap_row_argmax_kernel(
    logits_ptr,
    out_ptr,
    row_stride,
    valid_width,
    col_offset,
    softcapping_value,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    best_val = -float("inf")
    best_idx = 0
    for start in range(0, valid_width, BLOCK_SIZE):
        cols = start + tl.arange(0, BLOCK_SIZE)
        mask = cols < valid_width
        x = tl.load(logits_ptr + row * row_stride + cols, mask=mask, other=0.0)
        x = x / softcapping_value
        x = libdevice.tanh(x)
        x = x * softcapping_value
        x = tl.where(mask, x, -float("inf"))
        block_val, block_idx = tl.max(
            x, axis=0, return_indices=True, return_indices_tie_break_left=True
        )
        take = block_val > best_val
        best_idx = tl.where(take, start + block_idx, best_idx)
        best_val = tl.where(take, block_val, best_val)
    tl.store(out_ptr + row * 2, best_val)
    tl.store(out_ptr + row * 2 + 1, (best_idx + col_offset).to(tl.float32))


def softcap_row_argmax(logits, final_logit_softcapping, valid_width, col_offset):
    """Per row of a vocab shard: ``(max, first argmax + col_offset)`` of the
    softcapped logits over the first ``valid_width`` columns, as fp32 ``[rows, 2]``."""
    assert logits.dtype == torch.float32 and logits.stride(1) == 1
    assert col_offset + logits.shape[1] < 2**24
    out = torch.empty(logits.shape[0], 2, dtype=torch.float32, device=logits.device)
    _softcap_row_argmax_kernel[(logits.shape[0],)](
        logits,
        out,
        logits.stride(0),
        valid_width,
        col_offset,
        final_logit_softcapping,
        BLOCK_SIZE=4096,
        num_warps=8,
    )
    return out


@triton.jit
def _gathered_argmax_kernel(
    pairs_ptr, tokens_ptr, num_tokens, num_ranks, BLOCK_RANKS: tl.constexpr
):
    row = tl.program_id(0)
    ranks = tl.arange(0, BLOCK_RANKS)
    valid = ranks < num_ranks
    values = tl.load(pairs_ptr + (ranks * num_tokens + row) * 2, valid, 0.0)
    # torch.argmax chooses the first NaN, otherwise the first maximum.
    is_nan = valid & (values != values)
    has_nan = tl.max(is_nan.to(tl.int32), axis=0) != 0
    best = tl.max(tl.where(valid & ~is_nan, values, -float("inf")), axis=0)
    hit = valid & tl.where(has_nan, is_nan, values == best)
    winner = tl.min(tl.where(hit, ranks, BLOCK_RANKS), axis=0)
    token = tl.load(pairs_ptr + (winner * num_tokens + row) * 2 + 1)
    tl.store(tokens_ptr + row, token.to(tl.int64))


def _gathered_argmax(gathered):
    """Finish softcap_row_argmax's rank-major FP32 pairs without temporaries.

    The producer encodes exact, nonnegative vocabulary IDs below 2**24.
    Keep the original PyTorch path for other devices/layouts/dtypes.
    """
    if not (
        gathered.is_cuda
        and torch.version.hip is None
        and gathered.dtype == torch.float32
        and gathered.ndim == 3
        and gathered.shape[2] == 2
        and gathered.is_contiguous()
        and 0 < gathered.shape[0] <= 32
    ):
        best_rank = gathered[..., 0].argmax(dim=0, keepdim=True)
        return gathered[..., 1].gather(0, best_rank).squeeze(0).long()
    num_ranks, num_tokens, _ = gathered.shape
    tokens = torch.empty(num_tokens, dtype=torch.int64, device=gathered.device)
    if num_tokens:
        _gathered_argmax_kernel[(num_tokens,)](
            gathered, tokens, num_tokens, num_ranks,
            BLOCK_RANKS=triton.next_power_of_2(num_ranks), num_warps=1,
        )
    return tokens
