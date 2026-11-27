"""Balancing expert work across expert-parallel ranks (see csrc/moe/ep_balance.cuh)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# Tensors of an expert that a helper copies.
NUM_PARTS = 6
# An expert's routes move in sixteenths of the token hash's range.
_SHARES = 16


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "ep_balance",
        cuda_files=["moe/ep_balance.cuh"],
        cuda_wrappers=[
            ("plan", "ep_balance::EpBalance::plan"),
            ("remap", "ep_balance::EpBalance::remap"),
            ("split", "ep_balance::EpBalance::split"),
            ("pull", "ep_balance::EpBalance::pull"),
            ("push", "ep_balance::EpBalance::push"),
            ("collect", "ep_balance::EpBalance::collect"),
        ],
    )


def ep_balance_plan(
    topk_ids: torch.Tensor,
    num_experts: int,
    ranks: int,
    num_slots: int,
    max_helpers: int,
    copy_routes: int,
    block_rows: int,
    helper_blocks: int,
    return_rows: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Which experts of a batch get a helper rank, from its global routing
    ``topk_ids`` ``[tokens, topk]`` (int32; ids outside ``[0, num_experts)`` are no
    routes), with experts ``r * num_experts // ranks ...`` on rank ``r``."""
    device = topk_ids.device
    counts = torch.zeros((num_experts, _SHARES), dtype=torch.int32, device=device)
    plan = torch.empty((num_experts, 4), dtype=torch.int32, device=device)
    slots = torch.empty((ranks, num_slots), dtype=torch.int32, device=device)
    _jit_module().plan(
        topk_ids,
        counts,
        plan,
        slots,
        max_helpers,
        copy_routes,
        block_rows,
        helper_blocks,
        return_rows,
    )
    return plan, slots


def ep_balance_remap(
    topk_ids: torch.Tensor, plan: torch.Tensor, ranks: int, rank: int
) -> torch.Tensor:
    """This rank's local expert of every route under ``plan``: its own experts
    without the routes that moved to a helper, the routes it helps with as
    experts ``num_experts // ranks + slot``, -1 otherwise."""
    local_ids = torch.empty_like(topk_ids)
    _jit_module().remap(topk_ids, plan, local_ids, ranks, rank)
    return local_ids


def ep_balance_split(
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    num_local_experts: int,
    block_rows: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """An alignment over a rank's own experts and its slots (numbered from
    ``num_local_experts``) as two: the ``[padded rows, inactive blocks]`` pair of
    its own experts' blocks and that of the slots' blocks, which come last."""
    split = torch.empty((2, 2), dtype=torch.int32, device=expert_ids.device)
    _jit_module().split(
        expert_ids, num_tokens_post_padded, split, num_local_experts, block_rows
    )
    return split[0], split[1]


def ep_balance_pull(
    slots: torch.Tensor,
    owners: torch.Tensor,
    scratch: Sequence[torch.Tensor],
    experts_per_rank: int,
) -> None:
    """Copy the experts named in this rank's ``slots`` ``[num_slots]`` into
    ``scratch`` (``NUM_PARTS`` tensors of ``num_slots`` experts each) from their
    owners: ``owners`` ``[ranks, NUM_PARTS]`` (int64) holds the address of each
    rank's tensor of each part, mapped into this process."""
    assert len(scratch) == NUM_PARTS
    _jit_module().pull(slots, owners, *scratch, experts_per_rank)


def ep_balance_push(
    slots: torch.Tensor,
    plan: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    owners: torch.Tensor,
    outputs: torch.Tensor,
    block_rows: int,
    experts_per_rank: int,
) -> None:
    """A helper returns what it computed: the rows of ``outputs`` ``[routes,
    width]`` of the experts in its ``slots`` (experts ``experts_per_rank + slot``
    of its alignment), with their route ids, go to their owners' return buffers
    (``owners`` ``[ranks, 3]``, int64: each rank's ids, rows and flags, mapped into
    this process) at the rows the plan gives, and the owners' flags are set."""
    _jit_module().push(
        slots,
        plan,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        owners,
        outputs,
        block_rows,
        experts_per_rank,
    )


def ep_balance_collect(
    plan: torch.Tensor,
    returned: Sequence[torch.Tensor],
    outputs: torch.Tensor,
    block_rows: int,
    max_helped: int,
) -> None:
    """An owner takes back its routes: waits until the helpers of its experts
    (``plan``: this rank's rows of the plan, of which at most ``max_helped`` have a
    helper) have set their flags, copies the rows in its return buffer
    (``returned``: ids, rows, flags) to their routes' rows of ``outputs`` and
    clears the flags."""
    _jit_module().collect(plan, *returned, outputs, block_rows, max_helped)
