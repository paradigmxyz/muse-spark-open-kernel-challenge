"""Expert-parallel work stealing for large MoE calls; design, numerics and preconditions in
``csrc/muse_spark/moe_ep_steal.cuh``. The top-k ids must be identical on every rank (SGLANG_DEBUG_EP_STEAL_PLAN_CHECK
counts calls where they are not). Per-process setup: ``sglang.srt.layers.muse_spark.muse_spark_ep_steal``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.moe.muse_spark_w4a16 import w4a16_expert_outputs

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# Mirrors moe_ep_steal.cuh.
_MAX_SLICES = 32
_SLICE_INTS = 7
_META_INTS = 1
_MAX_BLOCKS = 1024
# Rows per group of the W4A16 expert kernel (moe_w4a16.cuh, kGroupRows): the unit of its work and padding.
GROUP_ROWS = 64
# Staging slots per rank, each one borrowed expert's weight units (2 x 28 MB at Muse's shapes).
STEAL_SLOTS = 2
# A slice smaller than four of the kernel's row groups costs about as much (one more expert's weights streamed, up to
# one partly filled group) as it saves; the planner stops there.
MIN_SLICE_ROUTES = 4 * GROUP_ROWS
# Costs in the planner's unit (routes of expert work, ~0.19 us each on H200 at Muse's shapes): pulling one expert's
# weights (28 MB over NVLink, ~95 us) is charged to its helper as SLICE_COST_ROUTES, and a call only steals when the
# busiest rank's load drops by more than ENGAGE_MIN_ROUTES (the call's fixed cost). Both were set on 8 H200s for an
# earlier design that also returned the rows to the owner; this design was timed with them unchanged (it gains from
# 2,560 tokens on served routing) and not re-swept. Other GPUs or shapes need the same measurements.
SLICE_COST_ROUTES = 512
ENGAGE_MIN_ROUTES = 512
# CTAs per staging slot for the weight pull: ~320 GB/s over NVLink on 8 H200s, most SMs left to the expert GEMM.
_PULL_CHUNKS = 64


def ep_steal_applies(num_tokens: int, top_k: int, num_experts: int) -> bool:
    """Large calls only: at least 1.25 row groups of routes per expert on average (2,560 tokens at Muse's 256 experts
    and top-8). Below that the kernel is bound by streaming each touched expert's weights (which stealing does not
    remove), and the busiest rank's excess cannot pay for a stealing call. Measured on 8 H200s, served routing,
    slowest rank: -27 / -53 us per call at 2,560 / 3,072 tokens, +2..+48 us at 2,048."""
    return 4 * num_tokens * top_k >= 5 * GROUP_ROWS * num_experts


def token_block(num_tokens: int) -> int:
    """Slices are cut at multiples of this many tokens: 64, or more when the call has over 64K tokens."""
    return 64 * max(1, -(-num_tokens // (64 * _MAX_BLOCKS)))


@cache_once
def jit_module() -> Module:
    name = "sglang::muse_spark::ep_steal::EpSteal"
    return load_jit(
        "muse_spark_moe_ep_steal",
        cuda_files=["muse_spark/moe_ep_steal.cuh"],
        cuda_wrappers=[
            (fn, f"{name}::{fn}")
            for fn in (
                "count",
                "plan",
                "route_index",
                "pull",
            )
        ],
    )


def ep_steal_expert_outputs(
    x, topk_ids, *, weights: dict, experts, comm, local_offset: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """This rank's expert rows and slot ids, as ``w4a16_expert_outputs`` returns them, for its finalize: its own
    experts' routes minus the ones lent to helpers, plus the routes it borrowed (slot ids num_local + staging slot).
    ``comm`` / ``experts``: from ``muse_spark_ep_steal.ep_steal_state``."""
    m = jit_module()
    ids = topk_ids.to(torch.int32).contiguous()
    M = ids.shape[0]
    E = experts.gs13_all.numel()
    num_local = E // comm.world
    tb = token_block(M)
    nb = -(-M // tb)
    i32 = dict(dtype=torch.int32, device=ids.device)
    counts_t = torch.empty((E, nb), **i32)
    prefix = torch.empty((E, nb + 1), **i32)
    slices = torch.empty((_MAX_SLICES, _SLICE_INTS), **i32)
    meta = torch.empty((_META_INTS,), **i32)
    keep_ids = torch.empty_like(ids)
    m.count(ids, counts_t, prefix, tb)
    m.plan(
        prefix,
        slices,
        meta,
        M,
        tb,
        comm.world,
        STEAL_SLOTS,
        MIN_SLICE_ROUTES,
        SLICE_COST_ROUTES,
        ENGAGE_MIN_ROUTES,
    )
    if comm.plan_check is not None:
        comm.plan_check(slices, meta)
    m.route_index(ids, slices, meta, keep_ids, comm.rank, num_local)
    w13s, w2s, gs13s, gs2s = comm.slots
    m.pull(
        slices,
        meta,
        experts.peer_w13,
        experts.peer_w2,
        experts.gs13_all,
        experts.gs2_all,
        w13s,
        w2s,
        gs13s,
        gs2s,
        comm.rank,
        num_local,
        _PULL_CHUNKS,
    )
    return w4a16_expert_outputs(
        x,
        keep_ids,
        local_expert_offset=local_offset,
        **weights,
        second=dict(w13_units=w13s, w13_scale=gs13s, w2_units=w2s, w2_scale=gs2s),
    )


__all__ = [
    "ENGAGE_MIN_ROUTES",
    "GROUP_ROWS",
    "MIN_SLICE_ROUTES",
    "SLICE_COST_ROUTES",
    "STEAL_SLOTS",
    "ep_steal_applies",
    "ep_steal_expert_outputs",
    "jit_module",
    "token_block",
]
