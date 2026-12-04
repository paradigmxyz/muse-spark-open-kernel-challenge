import torch
import triton
import triton.language as tl


@triton.jit
def _map_expert_ids_kernel(
    ids_ptr,
    mapping_ptr,
    output_ptr,
    numel,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < numel
    expert_ids = tl.load(ids_ptr + offsets, mask=mask, other=-1)
    local_ids = tl.load(
        mapping_ptr + tl.maximum(expert_ids, 0),
        mask=mask & (expert_ids >= 0),
        other=-1,
    )
    tl.store(output_ptr + offsets, local_ids, mask=mask)


def map_expert_ids(
    topk_ids: torch.Tensor, local_expert_mapping: torch.Tensor
) -> torch.Tensor:
    """Map contiguous integer IDs on CUDA, preserving negative IDs as -1.

    Nonnegative IDs must be smaller than local_expert_mapping.numel().
    The mapping must be a nonempty one-dimensional integer tensor.
    Both tensors must be contiguous and on the same CUDA device.
    """
    output = torch.empty(
        topk_ids.shape, dtype=local_expert_mapping.dtype, device=topk_ids.device
    )
    numel = topk_ids.numel()
    if numel:
        block_size = 256
        _map_expert_ids_kernel[(triton.cdiv(numel, block_size),)](
            topk_ids, local_expert_mapping, output, numel, BLOCK_SIZE=block_size
        )
    return output
