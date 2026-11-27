"""EP relief ring at EP 2: routes moved to a pulled replica push the home rows bitwise,
and a wrong replica table changes them."""

from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch.distributed import _symmetric_memory as symm_mem

from sglang.kernels.ops.moe.nvfp4_w4a16_helpers import align_routes_large
from sglang.srt.layers.moe import ep_prefill_relief
from sglang.srt.layers.moe import nvfp4_w4a16_sm90 as sm90
from sglang.test.kernels import muse_spark_sm90 as fx

E, T, TOP_K, BLOCK = 8, 2048, 8, 128


def symmetric_rows(rows: int) -> tuple:
    """BF16 [rows, 4096] symmetric memory, (every rank's address, rows) as a pull or push
    target, and the handle."""
    t = symm_mem.empty((rows, 4096), dtype=torch.bfloat16, device="cuda")
    handle = symm_mem.rendezvous(t, dist.group.WORLD.group_name)
    return t, (torch.tensor(handle.buffer_ptrs, device="cuda"), rows), handle


def check_replica_ring(group):
    rank = group.rank_in_group
    torch.manual_seed(rank)
    sm90.small_batch_pdl = lambda num_tokens: False
    local = list(range(rank * E, rank * E + E))
    layer = SimpleNamespace(
        _expert_map=fx.expert_map(2 * E, local), num_local_experts=E
    )
    p, _ = fx.nvfp4_experts(tuple(local), slots=1)
    ep_prefill_relief.reserve(layer, p)
    vars(layer).update(p)
    ring, state = layer._relief_ring, layer._relief_state
    ids = fx.skewed_topk(T, 2 * E)
    x, pull, _ = symmetric_rows(T // 2)
    out, push, _ = symmetric_rows(T * TOP_K // 2)
    x.normal_()

    def run(relief):
        if relief:
            r = align_routes_large(ids, None, 2 * E, BLOCK, (state, ring))
        else:
            r = align_routes_large(ids, layer._expert_map, E, BLOCK)
        x_sorted = x.new_empty((r[2].numel() * BLOCK, 4096))
        out.fill_(float("nan"))
        torch.cuda.synchronize()
        dist.barrier()
        routes = (*r, BLOCK, pull, ring if relief else None)
        sm90.expert_outputs(
            layer, None, ids, routes=routes, x_sorted=x_sorted, push=push
        )
        torch.cuda.synchronize()
        dist.barrier()
        return out.clone()

    home = run(relief=False)
    for t in p.values():  # poison the slot: the relieved forward must pull
        t[-(len(t) // (E + 1)) :].view(torch.uint8).fill_(255)
    assert torch.equal(run(relief=True), home)
    held = int(ring[0])
    assert (held >= 0) == (rank == 1)
    if held >= 0:
        owner, _ = fx.nvfp4_experts((held,))
        assert all(torch.equal(p[k][-len(v) :], v) for k, v in owner.items())
    # wrong replica: table rows shifted
    ring[13:] = ring[13:].view(-1, 6).roll(1, 0).flatten()
    assert not torch.equal(run(relief=True), home) or rank == 0


@fx.requires_sm90(gpus=2)
def test_replica_ring():
    fx.run_on_ranks(check_replica_ring)
