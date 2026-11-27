"""Fused Triton vocabulary-parallel embedding lookup."""

import torch
import triton
import triton.language as tl


@triton.jit
def _vocab_parallel_embedding_kernel(
    input_ptr,
    weight_ptr,
    out_ptr,
    # The scalar params are tl.constexpr on purpose: it lets the compiler fold
    # the vocab-window comparisons into a single range check (measured ~5%
    # faster at large token counts), and each embedding layer has one fixed
    # (hidden_dim, stride, shard-window) tuple, so the specialization costs one
    # compile per layer at warmup.
    hidden_dim: tl.constexpr,
    weight_stride0: tl.constexpr,
    org_vocab_start_index: tl.constexpr,
    org_vocab_end_index: tl.constexpr,
    num_org_vocab_padding: tl.constexpr,
    added_vocab_start_index: tl.constexpr,
    added_vocab_end_index: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_block = tl.program_id(1)
    cols = col_block * BLOCK_H + tl.arange(0, BLOCK_H)
    col_mask = cols < hidden_dim

    token = tl.load(input_ptr + row).to(tl.int64)
    org_vocab_mask = (token >= org_vocab_start_index) & (token < org_vocab_end_index)
    added_vocab_mask = (token >= added_vocab_start_index) & (
        token < added_vocab_end_index
    )
    valid = org_vocab_mask | added_vocab_mask

    added_offset = (
        added_vocab_start_index
        - (org_vocab_end_index - org_vocab_start_index)
        - num_org_vocab_padding
    )
    local_id = tl.where(
        org_vocab_mask, token - org_vocab_start_index, token - added_offset
    )
    local_id = tl.where(valid, local_id, 0)
    vals = tl.load(
        weight_ptr + local_id * weight_stride0 + cols,
        mask=col_mask & valid,
        other=0.0,
    )
    tl.store(out_ptr + row * hidden_dim + cols, vals, mask=col_mask)


def vocab_parallel_embedding(
    input_: torch.Tensor,
    weight: torch.Tensor,
    org_vocab_start_index: int,
    org_vocab_end_index: int,
    num_org_vocab_padding: int,
    added_vocab_start_index: int,
    added_vocab_end_index: int,
) -> torch.Tensor:
    assert input_.is_cuda
    assert input_.is_contiguous()
    assert input_.dtype in (torch.int32, torch.int64)
    assert weight.is_cuda
    assert weight.ndim == 2
    assert weight.stride(1) == 1

    hidden_dim = weight.shape[1]
    output = torch.empty(
        (*input_.shape, hidden_dim), dtype=weight.dtype, device=weight.device
    )
    n_tokens = input_.numel()
    if n_tokens == 0:
        return output

    block_h = min(1024, triton.next_power_of_2(hidden_dim))
    grid = (n_tokens, triton.cdiv(hidden_dim, block_h))
    _vocab_parallel_embedding_kernel[grid](
        input_,
        weight,
        output,
        hidden_dim,
        weight.stride(0),
        org_vocab_start_index,
        org_vocab_end_index,
        num_org_vocab_padding,
        added_vocab_start_index,
        added_vocab_end_index,
        BLOCK_H=block_h,
        num_warps=8,
    )
    return output
@triton.jit(do_not_specialize=["first", "num_tokens"], do_not_specialize_on_alignment=["input_ptr"])
def _vocab_parallel_embedding_pull_kernel(input_ptr, peer_weights_ptr, out_ptr, first, num_tokens, vocab_size, hidden_dim: tl.constexpr, rows_per_rank: tl.constexpr, BLOCK_H: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    col_mask = cols < hidden_dim
    token = tl.load(input_ptr + first + row, mask=first + row < num_tokens, other=-1).to(tl.int64)
    valid = (token >= 0) & (token < vocab_size)
    owner = tl.where(valid, token // rows_per_rank, 0)
    weight = tl.multiple_of(tl.load(peer_weights_ptr + owner).to(tl.pointer_type(out_ptr.dtype.element_ty)), 16)
    vals = tl.load(weight + (token - owner * rows_per_rank) * hidden_dim + cols, mask=col_mask & valid, other=0.0)
    tl.store(out_ptr + row.to(tl.int64) * hidden_dim + cols, vals + 0.0, mask=col_mask)
def vocab_parallel_embedding_pull(input_, first, num_rows, vocab_size, peer_weights, weight):
    output = weight.new_empty((num_rows, weight.shape[1]))
    block_h = min(1024, triton.next_power_of_2(weight.shape[1]))
    _vocab_parallel_embedding_pull_kernel[(num_rows, triton.cdiv(weight.shape[1], block_h))](input_, peer_weights, output, first, input_.numel(), vocab_size, weight.shape[1], weight.shape[0], BLOCK_H=block_h, num_warps=4)
    return output
