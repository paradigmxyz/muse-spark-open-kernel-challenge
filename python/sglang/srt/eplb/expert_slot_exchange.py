"""Move expert slots to a new placement with the model's own TP collectives.

The updater in ``expert_location_updater`` sends each moved expert point to point on the default process
group. That needs a connection, and NCCL's buffers for it, between every pair of ranks, and scratch the size of
a whole layer. When every logical expert has exactly one physical slot, the same result can be had with the
all-gather the model already uses: memory is bounded by the round size, not by how many experts move.
"""

from typing import Callable, Dict, List, Sequence

import torch


def uses_tp_slot_exchange() -> bool:
    """The pairwise solver swaps single-owner slots inside one fixed full TP group."""
    from sglang.srt.runtime_context import get_device, get_exec, get_parallel
    from sglang.srt.utils import get_bool_env_var

    moe = get_exec().moe
    if not moe.enable_eplb or moe.eplb_algorithm != "pairwise_exchange":
        return False
    parallel = get_parallel()
    return (
        get_device().device == "cuda"
        and torch.distributed.get_backend() == "nccl"
        and moe.elastic_ep_backend is None
        and moe.ep_join_mode is None
        and moe.ep_num_redundant_experts == 0
        and parallel.nnodes == parallel.pp_size == 1
        and parallel.moe_ep_size == parallel.tp_size == torch.distributed.get_world_size()
        and parallel.tp_size > 1
        and list(parallel.tp_group.ranks) == list(range(parallel.tp_size))
        and not get_bool_env_var("SGLANG_EXPERT_LOCATION_UPDATER_LOG_METRICS")
    )


def exchange_expert_slots(
    routed_experts_weights: Sequence[torch.Tensor],
    old_physical_to_logical_map: Sequence[int],
    new_physical_to_logical_map: Sequence[int],
    *,
    num_local_physical_experts: int,
    rank: int,
    world_size: int,
    gather: Callable[[torch.Tensor], torch.Tensor],
    slots_per_round: int = 1,
) -> int:
    """Rearrange one layer's expert tensors in place for a new placement. Returns the number of rounds.

    Each tensor holds this rank's physical slots along dim 0. Both maps list the logical expert in every
    physical slot of every rank and must be permutations of each other without repeats. Every rank calls this
    with the same maps at the same point between forwards. ``gather(x)`` returns every rank's ``x``
    concatenated along dim 0 in rank order, for example ``lambda x: tp_group.all_gather(x, dim=0)``.

    A round sends at most ``slots_per_round`` leaving slots from each rank through one gather per tensor, so
    the scratch is ``(world_size + 1) * slots_per_round`` slots. A slot is overwritten only after its own
    contents have left or been copied, and tensor storage never moves.
    """
    local, per_round = num_local_physical_experts, slots_per_round
    old, new = list(old_physical_to_logical_map), list(new_physical_to_logical_map)
    if len(old) != local * world_size or len(new) != len(old) or per_round < 1:
        raise ValueError("placement maps must list every physical slot of every rank")
    if len(set(old)) != len(old) or set(old) != set(new):
        raise ValueError("slot exchange needs exactly one physical slot per logical expert")
    if any(tensor.shape[0] != local for tensor in routed_experts_weights):
        raise ValueError("every expert tensor must hold the local physical slots along dim 0")
    old_slot_of = {expert: position for position, expert in enumerate(old)}
    new_slot_of = {expert: position for position, expert in enumerate(new)}

    # Slots whose expert goes to another rank, in slot order; position i leaves in round i // per_round.
    send_turn: Dict[int, tuple] = {}
    rounds = 0
    for src_rank in range(world_size):
        leaving = [
            position
            for position in range(src_rank * local, (src_rank + 1) * local)
            if new_slot_of[old[position]] // local != src_rank
        ]
        for index, position in enumerate(leaving):
            send_turn[position] = divmod(index, per_round)
        rounds = max(rounds, -(-len(leaving) // per_round))

    first = rank * local
    mine = range(first, first + local)
    # A slot may be rewritten once its old contents were put in an outbox (-1: they never leave this rank).
    free_after = {position: send_turn[position][0] if position in send_turn else -1 for position in mine}
    held: Dict[int, List[torch.Tensor]] = {}

    def write(position: int, values: List[torch.Tensor]) -> None:
        for tensor, value in zip(routed_experts_weights, values):
            tensor[position - first].copy_(value)

    def release(round_index: int) -> None:
        for position in [p for p in held if free_after[p] <= round_index]:
            write(position, held.pop(position))

    # Moves inside this rank: copy every source first, because each source slot is itself rewritten.
    for position in mine:
        source = old_slot_of[new[position]]
        if source != position and source // local == rank:
            held[position] = [tensor[source - first].clone() for tensor in routed_experts_weights]
    release(-1)

    incoming: Dict[int, List[tuple]] = {}
    for position in mine:
        source = old_slot_of[new[position]]
        if source // local != rank:
            turn, index = send_turn[source]
            incoming.setdefault(turn, []).append((position, source // local * per_round + index))

    for turn in range(rounds):
        outgoing = [p for p in mine if p in send_turn and send_turn[p][0] == turn]
        gathered = []
        for tensor in routed_experts_weights:
            outbox = tensor.new_zeros((per_round,) + tuple(tensor.shape[1:]))
            for position in outgoing:
                outbox[send_turn[position][1]].copy_(tensor[position - first])
            gathered.append(gather(outbox))
        release(turn)
        for position, row in incoming.get(turn, ()):
            values = [rows[row] for rows in gathered]
            if free_after[position] <= turn:
                write(position, values)
            else:
                held[position] = [value.clone() for value in values]
    release(rounds)
    return rounds
