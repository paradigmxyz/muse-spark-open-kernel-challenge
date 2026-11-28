"""SM90 NVFP4 EP-skew relief using one spare expert slot per rank.

All ranks derive the same replica plan from gathered routing. The holder pulls the owner's
weights before executing that slot and pushes outputs to their original destination."""

import os

import torch

MIN_TOKENS = 2048
_NAMES = [f"{w}_sm90_{k}" for k in ("codes", "scales") for w in ("w13", "w2")]
_NAMES += ["w13_sm90_global_scale", "w2_sm90_global_scale"]


def extra_slots(num_local: int) -> int:
    """Replica slots after an SM90 NVFP4 layer's experts."""
    from sglang.srt.layers.moe.nvfp4_w4a16_sm90 import _is_sm90
    from sglang.srt.runtime_context import get_parallel

    if not (torch.distributed.is_initialized() and _is_sm90() and _ipc_exports()):
        return 0
    n = num_local * get_parallel().moe_ep_group.world_size
    return int(n > num_local and n & (n - 1) == 0)


def _ipc_exports() -> bool:
    """Whether the weights are cudaMalloc allocations (CUDA IPC), not VMM (expandable segments, memory saver)."""
    from sglang.srt.runtime_context import get_exec

    conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "") + os.environ.get(
        "PYTORCH_ALLOC_CONF", ""
    )
    vmm = "expandable_segments:True" in conf.replace(" ", "")
    return not (vmm or get_exec().features.enable_memory_saver)


def _exchange(group, emap: torch.Tensor, stacks: list):
    from cuda.bindings import driver

    from sglang.srt.distributed.device_communicators.cuda_wrapper import (
        CudaRTLibrary,
    )

    lib, mine = CudaRTLibrary(), []
    for t in stacks:
        # IPC exports whole cudaMalloc allocations (``_ipc_exports``).
        _, base, _ = driver.cuMemGetAddressRange(t.data_ptr())
        mine.append((lib.cudaIpcGetMemHandle(int(base)), t.data_ptr() - int(base)))
    every = [None] * group.world_size
    torch.distributed.all_gather_object(
        every, (emap.tolist(), mine), group=group.cpu_group
    )
    bases = []
    for r, (_, entries) in enumerate(every):
        for t, (handle, offset) in zip(stacks, entries):
            if r == group.rank_in_group:
                bases.append(t.data_ptr())
                continue
            # A process may open each allocation once.
            key = bytes(handle)
            if key not in _OPENED:
                _OPENED[key] = lib.cudaIpcOpenMemHandle(handle).value
            bases.append(_OPENED[key] + offset)
    return torch.tensor([m for m, _ in every]), torch.tensor(bases)


_OPENED = {}


def reserve(layer, params: dict) -> None:
    from sglang.srt.runtime_context import get_parallel

    group = get_parallel().moe_ep_group
    emap, E = layer._expert_map, layer.num_local_experts
    W, rank = group.world_size, group.rank_in_group
    # The segments follow global ids: local ids must ascend with them.
    if emap is None or emap[emap >= 0].tolist() != list(range(E)):
        return
    for key in _NAMES:
        t = params[key]
        full = t.new_empty(0).set_(t.untyped_storage()).view(-1, *t.shape[1:])
        params[key] = torch.cat((t, t[:1])) if t.dim() == 1 else full
    stacks = [params[key] for key in _NAMES]
    maps, bases = _exchange(group, emap, stacks)
    home, local = (maps >= 0).int().argmax(0), maps.amax(0)
    size = torch.tensor([t.nbytes // (E + 1) for t in stacks])
    src = bases.view(W, -1)[home] + local[:, None] * size
    slot = bases.view(W, -1)[rank] + E * size
    ring = torch.cat((src.new_full((1,), -1), slot, size, src.flatten()))
    layer._relief_ring = ring.to(emap.device)
    state = torch.cat((torch.full((3 * W,), 0), torch.tensor([rank]), home))
    layer._relief_state = state.int().to(emap.device)


def routes(layer, topk_ids: torch.Tensor, x_shard: torch.Tensor):
    """``nvfp4_w4a16_sm90.align`` with the moves (global ids first) where the push combine applies, else None;
    then the W13 GEMM's replica table."""
    from sglang.kernels.ops.moe.nvfp4_w4a16_helpers import align_routes_large
    from sglang.srt.layers.moe import sp_push_combine
    from sglang.srt.layers.moe.nvfp4_w4a16_sm90 import _block_size

    state, push = getattr(layer, "_relief_state", None), sp_push_combine.push_combine()
    T, ne = topk_ids.shape[0], layer._expert_map.numel()
    if state is None or T < MIN_TOKENS or not (push and push.applies(layer, x_shard)):
        return None
    block_size, ring = _block_size(T), layer._relief_ring
    routes = align_routes_large(topk_ids, None, ne, block_size, (state, ring))
    return *routes, block_size, ring
