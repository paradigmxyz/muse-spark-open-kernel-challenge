"""Selector score fusion with BF16 boundaries and valid signed indices."""
import torch
import triton
import triton.language as tl


@triton.jit
def _lattice(PREDECESSOR, SUCCESSOR, CANDIDATES, UNARY, HIDDEN, ANCHOR, OUTPUT,
             EDGES: tl.constexpr, TOP_K: tl.constexpr, RANK: tl.constexpr,
             ANCHOR_STRIDE: tl.constexpr):
    batch = tl.program_id(0)
    edge = tl.program_id(1)
    previous = tl.arange(0, TOP_K)
    current = tl.arange(0, TOP_K)
    rank = tl.arange(0, RANK)
    anchor = tl.load(ANCHOR + batch * ANCHOR_STRIDE)
    previous_ids = tl.load(
        CANDIDATES + (batch * EDGES + edge - 1) * TOP_K + previous,
        mask=edge > 0, other=0,
    )
    previous_ids = tl.where(edge == 0, anchor, previous_ids)
    current_ids = tl.load(CANDIDATES + (batch * EDGES + edge) * TOP_K + current)
    # Match valid PyTorch negative indices before either table lookup.
    previous_ids = tl.where(previous_ids < 0, previous_ids + 202048, previous_ids)
    current_ids = tl.where(current_ids < 0, current_ids + 202048, current_ids)
    predecessor = tl.load(PREDECESSOR + previous_ids[:, None] * RANK + rank[None, :])
    hidden = tl.load(HIDDEN + (batch * EDGES + edge) * RANK + rank)
    # Preserve the stock BF16 product before the matrix multiplication.
    weighted = (predecessor.to(tl.float32) * hidden[None, :].to(tl.float32)).to(tl.bfloat16)
    successor = tl.load(SUCCESSOR + current_ids[None, :] * RANK + rank[:, None])
    dot = tl.dot(weighted, successor, input_precision="ieee")
    # Preserve the stock BF16 matrix output before the FP32 addition.
    rounded_dot = dot.to(tl.bfloat16).to(tl.float32)
    unary = tl.load(UNARY + (batch * EDGES + edge) * TOP_K + current)
    scores = rounded_dot + unary[None, :]
    offsets = ((batch * EDGES + edge) * TOP_K + previous[:, None]) * TOP_K + current[None, :]
    tl.store(OUTPUT + offsets, scores)


def score_edges(*, predecessor_table, successor_table, candidate_ids,
                unary_logits, hidden, anchor_token_ids, top_k=16):
    """Compute the released selector shape. This is not a serving dispatch."""
    tensors = (predecessor_table, successor_table, candidate_ids,
               unary_logits, hidden, anchor_token_ids)
    assert all(tensor.is_cuda and tensor.device == hidden.device for tensor in tensors)
    assert all(tensor.is_contiguous() for tensor in tensors[:-1])
    assert predecessor_table.dtype == successor_table.dtype == hidden.dtype == torch.bfloat16
    assert unary_logits.dtype == torch.float32
    assert candidate_ids.dtype == anchor_token_ids.dtype == torch.int64
    assert predecessor_table.ndim == successor_table.ndim == 2
    assert predecessor_table.shape == successor_table.shape
    assert hidden.ndim == candidate_ids.ndim == unary_logits.ndim == 3
    batch, edges, rank = hidden.shape
    assert batch > 0 and edges == 7 and rank == 256 and top_k == 16
    # The independent grid uses signed 32-bit element offsets.
    assert hidden.numel() <= 0x7FFFFFFF
    assert predecessor_table.shape == (202048, rank)
    assert candidate_ids.shape == unary_logits.shape == (batch, edges, top_k)
    assert anchor_token_ids.shape == (batch,)
    assert anchor_token_ids.stride(0) >= 0
    assert (batch - 1) * anchor_token_ids.stride(0) <= 0x7FFFFFFF
    output = torch.empty((batch, edges, top_k, top_k), dtype=torch.float32, device=hidden.device)
    _lattice[(batch, edges)](
        predecessor_table, successor_table, candidate_ids, unary_logits,
        hidden, anchor_token_ids, output, edges, top_k, rank, anchor_token_ids.stride(0),
        num_warps=4, num_stages=1, enable_fp_fusion=False,
    )
    return output
