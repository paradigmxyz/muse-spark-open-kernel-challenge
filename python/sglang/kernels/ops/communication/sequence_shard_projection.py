"""BF16 projections on sequence shards with destination-ordered exchanges."""
import torch
import triton
import triton.language as tl


@triton.jit
def _sum_blocks(parts, out, count, stride, RANKS: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    total = tl.full((BLOCK,), 0, tl.float32)
    for rank in tl.static_range(RANKS):
        values = tl.load(parts + rank * stride + offsets, offsets < count, other=0)
        total += values.to(tl.float32)
    tl.store(out + offsets, total, offsets < count)


def _gather_weight(group, weight):
    rows, cols = weight.shape
    ranks = group.world_size
    result = weight.new_empty((ranks * rows, cols))
    group.all_gather_into_tensor(result, weight)
    return result.view(ranks, rows, cols)


def project_input_shard(group, local, weight):
    """Compute each destination's columns from source-local token rows, then exchange."""
    weights = _gather_weight(group, weight)
    ranks, width, _ = weights.shape
    sends = torch.bmm(local.expand(ranks, -1, -1), weights.transpose(1, 2))
    sends = sends.view(-1, width)
    output = torch.empty_like(sends)
    group.all_to_all_single(output.view(-1), sends.view(-1))
    return output


def project_output_shard(group, x, weight):
    """Exchange input features, keep the BF16 partial dots and sum them locally in FP32."""
    ranks = group.world_size
    rows = x.shape[0] // ranks
    width, inner = weight.shape
    received = torch.empty_like(x)
    group.all_to_all_single(received.view(-1), x.view(-1))
    inputs = received.view(ranks, rows, inner)
    weights = _gather_weight(group, weight).transpose(1, 2)
    # Reuse at most 256 MiB of partial dots, independently of captured sequence length.
    max_partial_bytes = 256 * 1024 * 1024
    chunk = min(rows, max(1, max_partial_bytes // (x.element_size() * ranks * width)))
    partial = x.new_empty((ranks, chunk, width))
    output = x.new_empty((rows, width))
    for start in range(0, rows, chunk):
        stop = min(start + chunk, rows)
        batch_rows = stop - start
        torch.bmm(inputs[:, start:stop], weights, out=partial[:, :batch_rows])
        count = batch_rows * width
        _sum_blocks[(triton.cdiv(count, 512),)](
            partial, output[start:stop], count, chunk * width, ranks, 512
        )
    return output
