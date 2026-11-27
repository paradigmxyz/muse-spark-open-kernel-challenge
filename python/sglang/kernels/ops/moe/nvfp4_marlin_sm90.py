import functools
import torch

from sglang.kernels.ops.moe.nvfp4_w4a16_sm90 import _module


@functools.cache
def _is_hopper(device_index):
    return torch.cuda.get_device_capability(device_index) == (9, 0)


def nvfp4_marlin_sm90_supported(x, w13, w2):
    hidden, intermediate, experts = x.shape[-1], w2[0].shape[1] * 16, w13[0].shape[0]
    return (
        x.is_cuda
        and _is_hopper(x.device.index)
        and x.dtype == torch.bfloat16
        and w13[2].dtype == torch.bfloat16
        and w13[1].dtype == torch.float8_e4m3fn
        and hidden % 256 == 0
        and intermediate % 128 == 0
        and experts <= 1024
        and w13[0].shape == (experts, hidden // 16, 4 * intermediate)
    )
def nvfp4_marlin_sm90_moe(x, topk_ids, w13, w2, zero_nonlocal=True, pick=None):
    """pick = (expert_slot, expert_map, plan, local ids out, rank, block_size): replica_pick_align's pick on global ids."""
    routes, experts = topk_ids.numel(), w13[0].shape[0]
    def new(*shape, dtype=torch.bfloat16):
        return torch.empty(shape, dtype=dtype, device=x.device)
    y = new(routes, x.shape[1])
    none = topk_ids.new_empty(0)
    _module().run_decode(x, topk_ids, w13[0], w13[1].view(torch.uint8), w13[2], w2[0], w2[1].view(torch.uint8), w2[2],
        new(9 * experts + 68 + routes // 128, dtype=torch.int32), new(routes, dtype=torch.int64),
        new(routes, x.shape[1]), new(routes, w2[0].shape[1] * 16), y, int(zero_nonlocal), *(pick or (none,) * 4 + (0, 0)))
    return y
