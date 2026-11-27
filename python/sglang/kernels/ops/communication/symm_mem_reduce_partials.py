"""Rank reduction of torch symmetric-memory reduce-scatter partials, with a runtime shard size.

torch 2.14's ``reduce_partials_first_dim_kernel`` (end of the eager SP prefill o_proj) makes the shard size constexpr:
each new prefill size compiles mid-serving and stalls the TP group. This one sums ranks in the same FP32 order.
"""

import torch
import triton
import triton.language as tl

# Parameters of torch 2.14's kernel: the replacement is installed only over this exact signature.
_TORCH_KERNEL_PARAMETERS = ["partials", "out", "shard_elems", "group_size", "do_avg", "BLOCK"]


@triton.jit
def reduce_partials_runtime_size_kernel(
    partials,  # [group_size, shard_elems], one partial per rank
    out,  # [shard_elems]
    shard_elems,
    group_size: tl.constexpr,
    do_avg: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < shard_elems
    rank_partial = partials + offsets
    acc = tl.zeros((BLOCK,), tl.float32)
    for _ in tl.static_range(group_size):
        acc += tl.load(rank_partial, mask=mask, other=0.0).to(tl.float32)
        rank_partial += shard_elems
    if do_avg:
        acc /= group_size
    tl.store(out + offsets, acc.to(out.dtype.element_ty), mask=mask)


def install_runtime_size_reduce_partials(group_size: int) -> None:
    """Make torch's symmetric-memory reduce-scatter use the kernel above, compiled now rather than while serving.

    torch imports the kernel from its module on every call, so swapping the attribute switches every launch;
    shard sizes divisible by 16 (tokens x hidden) share the binary compiled here.
    """
    import torch.distributed._symmetric_memory._triton_kernels as torch_kernels

    torch_kernel = getattr(torch_kernels, "reduce_partials_first_dim_kernel", None)
    if getattr(torch_kernel, "arg_names", None) != _TORCH_KERNEL_PARAMETERS:
        return  # a torch version this replacement was not checked against
    torch_kernels.reduce_partials_first_dim_kernel = reduce_partials_runtime_size_kernel

    partials = torch.zeros(group_size, 16, dtype=torch.bfloat16, device="cuda")
    reduce_partials_runtime_size_kernel[(1,)](partials, partials[0], 16, group_size, False, BLOCK=1024)
