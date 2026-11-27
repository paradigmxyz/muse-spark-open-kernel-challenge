"""Expert load balancing across expert-parallel ranks for Muse's NVFP4 experts.

A helper sends the outputs of the routes it took back to their owner, into a
return buffer of the owner's that it has mapped as well; the owner puts them
where its own GEMM would have and sums its experts' routes as without help. The
ranks' partial sums, and with them the layer's output, are then those of the
unbalanced layer bit for bit: a route's output does not depend on the rank that
computes it.
"""

from __future__ import annotations

import logging
from typing import List, NamedTuple, Optional, Sequence, Tuple

import torch

from sglang.kernels.ops.moe.ep_balance import (
    NUM_PARTS,
    ep_balance_collect,
    ep_balance_plan,
    ep_balance_pull,
    ep_balance_push,
    ep_balance_remap,
    ep_balance_split,
)

logger = logging.getLogger(__name__)

# Capacities, not tuning: the experts a rank can help with per batch (its scratch
# slots; about 27 MiB each for Muse) and the helpers per batch over all ranks.
# The plan is greedy and stops by itself when the next move no longer repays its
# copy; a rank's excess load sits in its few hottest experts, so a handful of
# moves is what a batch has use for.
_SLOTS_PER_RANK = 4
_MAX_HELPERS = 8
# What the links carry in the time the expert GEMMs take for one route (about
# 330 GB/s between two H200s behind an NVSwitch, 27 MiB in 92 us, against 0.17 us
# per route): prices a copy in routes of expert work for the plan, which does
# not make smaller moves.
_LINK_BYTES_PER_ROUTE = 56 << 10
# A rank's return buffer: the outputs its helpers send back per batch.
_RETURN_BYTES = 128 << 20
# Rows of other ranks' experts a rank computes per batch at most (its launches for
# them cover that many).
_HELPER_ROWS = 16384

# The weight tensors of an expert, as attributes of the experts module.
_PARTS = (
    "w13_weight",
    "w13_weight_scale",
    "w13_weight_scale_2",
    "w2_weight",
    "w2_weight_scale",
    "w2_weight_scale_2",
)
assert len(_PARTS) == NUM_PARTS

# Keeps the peer mappings open for the life of the process.
_ipc_manager = None


class HelpedRoutes(NamedTuple):
    """What a balanced batch adds to a rank's routes."""

    plan: torch.Tensor
    # The other ranks' experts for this rank's scratch slots (-1: none); the
    # alignment numbers them after the rank's own experts.
    slots: torch.Tensor


class ExpertBalance:
    """One layer's view: where every rank's copy of its expert tensors is, the
    scratch slots this rank copies into and the ranks' return buffers."""

    def __init__(
        self,
        rank: int,
        ranks: int,
        num_experts: int,
        owners: torch.Tensor,
        scratch: Tuple[torch.Tensor, ...],
        returned: Tuple[torch.Tensor, ...],
        return_owners: torch.Tensor,
    ):
        self.rank = rank
        self.ranks = ranks
        self.num_experts = num_experts
        self.experts_per_rank = num_experts // ranks
        self.owners = owners  # [ranks, NUM_PARTS] int64 addresses
        self.scratch = scratch
        self.num_slots = scratch[0].shape[0]
        expert_bytes = sum(t[0].numel() * t.element_size() for t in scratch)
        self.copy_routes = max(1, expert_bytes // _LINK_BYTES_PER_ROUTE)
        self.returned = returned
        self.return_owners = return_owners

    def assign(
        self, topk_ids: torch.Tensor, block_rows: int
    ) -> Tuple[torch.Tensor, HelpedRoutes]:
        """This rank's local expert per route of ``topk_ids`` (global ids) after
        balancing, slots numbered after its own experts, for an alignment in
        blocks of ``block_rows``."""
        plan, slots = ep_balance_plan(
            topk_ids,
            self.num_experts,
            self.ranks,
            self.num_slots,
            _MAX_HELPERS,
            self.copy_routes,
            block_rows,
            _HELPER_ROWS // block_rows,
            self.returned[1].shape[0],
        )
        local_ids = ep_balance_remap(topk_ids, plan, self.ranks, self.rank)
        return local_ids, HelpedRoutes(plan, slots[self.rank])

    def split(
        self,
        expert_ids: torch.Tensor,
        num_tokens_post_padded: torch.Tensor,
        block_rows: int,
    ) -> Tuple[Tuple[torch.Tensor, int], Tuple[torch.Tensor, int]]:
        """The alignment's blocks of this rank's own experts and of its slots:
        each a ``[padded rows, inactive blocks]`` pair and the most blocks it
        can hold."""
        own, helped = ep_balance_split(
            expert_ids, num_tokens_post_padded, self.experts_per_rank, block_rows
        )
        return (own, expert_ids.numel()), (helped, _HELPER_ROWS // block_rows)

    def pull(self, helped: HelpedRoutes) -> None:
        """Copy the experts for this rank's slots from their owners."""
        ep_balance_pull(
            helped.slots, self.owners, self.scratch, self.experts_per_rank
        )

    def pulled(self, weight: str) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The slots' weights, scales and global scales for ``w13`` or ``w2``."""
        first = 0 if weight == "w13" else 3
        return self.scratch[first : first + 3]

    def push(
        self,
        helped: HelpedRoutes,
        sorted_token_ids: torch.Tensor,
        expert_ids: torch.Tensor,
        num_tokens_post_padded: torch.Tensor,
        outputs: torch.Tensor,
        block_rows: int,
    ) -> None:
        """Send the slots' rows of ``outputs`` back to their owners."""
        ep_balance_push(
            helped.slots,
            helped.plan,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            self.return_owners,
            outputs,
            block_rows,
            self.experts_per_rank,
        )

    def collect(
        self, helped: HelpedRoutes, outputs: torch.Tensor, block_rows: int
    ) -> None:
        """Wait for this rank's helpers and put what they return into ``outputs``."""
        first = self.rank * self.experts_per_rank
        ep_balance_collect(
            helped.plan[first : first + self.experts_per_rank],
            self.returned,
            outputs,
            block_rows,
            _MAX_HELPERS,
        )


def setup_expert_balance(
    experts: Sequence[torch.nn.Module],
    rank: int,
    ranks: int,
    group: Optional[torch.distributed.ProcessGroup] = None,
) -> bool:
    """Give every experts module of ``experts`` (one per layer, the same list
    on every rank of ``group``) its ``ExpertBalance``.
    """
    global _ipc_manager
    import torch.distributed as dist

    from sglang.kernels.ops.communication.all_reduce import IPCManager

    if not experts or ranks < 2:
        return False
    if group is None and not dist.is_initialized():
        return False  # nothing to exchange the weights' handles over
    first = experts[0]
    tensors: List[torch.Tensor] = [
        getattr(module, name) for module in experts for name in _PARTS
    ]
    device = tensors[0].device
    usable = all(
        t.is_contiguous() and t.shape[0] == tensors[i % NUM_PARTS].shape[0]
        for i, t in enumerate(tensors)
    )
    dtype = first.w2_weight_scale_2.dtype
    rows = _RETURN_BYTES // (first.hidden_size * dtype.itemsize)
    returned = (
        torch.empty(rows, dtype=torch.int32, device=device),
        torch.empty((rows, first.hidden_size), dtype=dtype, device=device),
        torch.zeros(first.num_local_experts, dtype=torch.int32, device=device),
    )
    tensors = tensors + list(returned)
    manager = IPCManager()
    try:
        handles = manager.batch_get_handles([t.data_ptr() for t in tensors])
        local = [(list(handle), int(offset)) for handle, offset in handles]
    except Exception as exc:  # not cudaMalloc-backed (a VMM allocator)
        logger.warning("Expert balancing off: weights cannot be shared (%s)", exc)
        usable, local = False, []
    gathered: List[Optional[tuple]] = [None] * ranks
    dist.all_gather_object(gathered, (usable, local), group=group)
    addresses: List[List[int]] = []
    if all(ok for ok, _ in gathered):
        try:
            addresses = [
                (
                    [t.data_ptr() for t in tensors]
                    if peer == rank
                    else list(manager.batch_open_handles(remote))
                )
                for peer, (_, remote) in enumerate(gathered)
            ]
        except Exception as exc:  # no peer access between these devices
            logger.warning("Expert balancing off: cannot map a peer's weights (%s)", exc)
            addresses = []
    mapped: List[Optional[bool]] = [None] * ranks
    dist.all_gather_object(mapped, bool(addresses), group=group)
    if not all(mapped):
        return False
    _ipc_manager = manager

    scratch = tuple(
        getattr(first, name).new_empty(
            (_SLOTS_PER_RANK, *getattr(first, name).shape[1:])
        )
        for name in _PARTS
    )
    num_weights = len(experts) * NUM_PARTS
    return_owners = torch.tensor(
        [addresses[peer][num_weights:] for peer in range(ranks)],
        dtype=torch.int64,
        device=device,
    )
    num_experts = ranks * first.num_local_experts
    for layer, module in enumerate(experts):
        owners = torch.tensor(
            [
                addresses[peer][layer * NUM_PARTS : (layer + 1) * NUM_PARTS]
                for peer in range(ranks)
            ],
            dtype=torch.int64,
            device=device,
        )
        module.ep_balance = ExpertBalance(
            rank,
            ranks,
            num_experts,
            owners,
            scratch,
            returned,
            return_owners,
        )
    logger.info(
        "Expert balancing on: %d layers, %d slots of %.1f MiB and a %d MiB "
        "return buffer per rank",
        len(experts),
        _SLOTS_PER_RANK,
        sum(t[0].numel() * t.element_size() for t in scratch) / 2**20,
        _RETURN_BYTES >> 20,
    )
    return True
