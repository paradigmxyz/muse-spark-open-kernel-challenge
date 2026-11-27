"""Call-local token-row projections using ordinary TP collectives."""
import torch


def _gather_rows(local, tokens, group):
    gathered = torch.empty((local.shape[0] * group.world_size, local.shape[1]),
                           dtype=local.dtype, device=local.device)
    with group.pynccl_comm.change_state(enable=True):
        group.all_gather_into_tensor(gathered, local.contiguous())
    return gathered[:tokens]


def token_sliced_linear(x, weight, group, gemm):
    tokens = x.shape[0]
    share = (tokens + group.world_size - 1) // group.world_size
    lo = min(group.rank_in_group * share, tokens)
    hi = min(lo + share, tokens)
    if hi - lo == share:
        local = gemm(x[lo:hi], weight, None)
    else:
        local = torch.zeros((share, weight.shape[0]), dtype=x.dtype, device=x.device)
        if hi > lo:
            local[:hi-lo] = gemm(x[lo:hi], weight, None)
    return _gather_rows(local, tokens, group)


def reduce_scatter_linear_gather(partial, weight, group, gemm):
    tokens, width = partial.shape
    share = (tokens + group.world_size - 1) // group.world_size
    if share * group.world_size != tokens:
        padded = torch.zeros((share * group.world_size, width), dtype=partial.dtype, device=partial.device)
        padded[:tokens] = partial
        partial = padded
    summed = torch.empty((share, width), dtype=partial.dtype, device=partial.device)
    with group.pynccl_comm.change_state(enable=True):
        group.reduce_scatter_tensor(summed, partial.contiguous())
    return _gather_rows(gemm(summed, weight, None), tokens, group)
