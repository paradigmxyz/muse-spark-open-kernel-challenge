"""Muse Spark pooler + router + top-k for Hopper TP8 verify batches of up to 8
rows in one launch (csrc/muse_spark/pool_route.cuh)."""

from __future__ import annotations

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

MAX_TOKENS = 8
WORLD_SIZE = 8


@cache_once
def _module():
    return load_jit(
        "muse_spark_pool_route",
        cuda_files=["muse_spark/pool_route.cuh"],
        cuda_wrappers=[
            ("run", "sglang::MusePoolRoute::run"),
            ("push_bytes", "sglang::MusePoolRoute::push_bytes"),
        ],
    )


class PoolRouteWorkspace:
    """A push-only all-gather plane and the rank-local launch counters."""

    def __init__(self, tp_comm):
        from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
            CustomAllReduceV2,
        )

        self.comm = CustomAllReduceV2(
            tp_comm.group,
            tp_comm.device,
            max_pull_size=0,
            max_pull_blocks=0,
            max_push_size=int(_module().push_bytes()),
            max_push_blocks=1,
        )
        self.disabled = self.comm.disabled
        self.state = torch.zeros(64, dtype=torch.int32, device=tp_comm.device)


def router_slice(hi_t: torch.Tensor, lo_t: torch.Tensor, rank: int) -> torch.Tensor:
    """This rank's 32 experts of the ``[hidden, experts]`` BF16 hi / lo router
    split as ``[64, hidden]``: per 16 experts, their hi rows then their lo rows."""
    hi, lo = (t[:, rank * 32 : rank * 32 + 32].t() for t in (hi_t, lo_t))
    return torch.cat([hi[:16], lo[:16], hi[16:], lo[16:]]).contiguous()


def pool_route_supported(config, parallel) -> bool:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )
    from sglang.srt.layers.dp_attention import is_dp_attention_enabled

    comm = parallel.tp_group.ca_comm if parallel.tp_size > 1 else None
    return (
        torch.cuda.get_device_capability() == (9, 0)
        and parallel.tp_size == parallel.moe_ep_size == WORLD_SIZE
        and not is_dp_attention_enabled()
        and isinstance(comm, CustomAllReduceV2)
        and not comm.disabled
        and comm.has_multicast
        and (config.hidden_size, config.moe_hidden_size) == (8192, 4096)
        and (config.num_local_experts, config.num_experts_per_tok) == (256, 8)
    )


def pool_route(ws, x, pool_w, router_w, bias, multiplier, scale, eps):
    """``(expert_input [M, 4096], topk_weights, topk_ids, packed_topk_ids)``;
    ``pool_w`` is this rank's ``[512, 8192]`` rows of the pooler."""
    m = x.shape[0]
    expert_input = x.new_empty((m, 4096))
    topk_weights = torch.empty((m, 8), dtype=torch.float32, device=x.device)
    topk_ids = torch.empty((m, 8), dtype=torch.int32, device=x.device)
    packed = torch.empty_like(topk_ids)
    _module().run(ws.comm.obj, ws.state, x, pool_w, router_w, bias, expert_input,
                  topk_weights, topk_ids, packed, multiplier, scale, eps)
    return expert_input, topk_weights, topk_ids, packed
