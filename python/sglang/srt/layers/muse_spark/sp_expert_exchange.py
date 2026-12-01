"""Routed-expert inputs and partial sums of a layernorm-SP prefill, exchanged through CUDA symmetric memory.

With gathered experts every rank runs its experts on all tokens of the forward. Instead of all-gathering the expert
inputs and reduce-scattering the partial sums, each rank keeps its own rows' inputs in a symmetric buffer, its experts
read the rows of the tokens routed to them from the owner ranks, it writes its partial sums for all tokens into its
own symmetric buffer, and each owner reads its rows' partial sums from the ranks with a route of them and adds them.

Precision: the owner sums in FP32, in rank order, and rounds to BF16 once. NCCL's ring reduce-scatter rounds the
running sum to BF16 at every hop, so this is the same sum in a fixed order at a higher intermediate precision. It is
deterministic: each output element is summed by one thread, no atomics. A rank without a route of a token wrote an exact +0 for it,
which the owner skips: with the accumulator starting at +0, adding +0 never changes it (not even a -0 partial, as
+0 + -0 = +0), so skipping changes nothing; NaN and Inf partials propagate as in any sum.

Two barriers per use. After the first, every rank's inputs are in place for the reads; after the second, every rank's
partial sums are in place for the owners. A rank rewrites its inputs only in its next use, after this use's second
barrier, which every rank reaches only after its experts (and so all its reads of inputs) have finished. It rewrites
its partial sums only after the next use's first barrier, which every rank reaches only after its owner sum.
The exchange serves only the MoE layers built for the fused kernel (agree_on_exchange_layers); the other layers never
touch its buffer or barriers and run their own NCCL all-gather / reduce-scatter in the same order on every rank, so
"next use" above is the next served layer, and these orderings hold whatever runs between two uses.
"""

from __future__ import annotations

import logging
import math
from typing import Callable, Optional, Sequence

import torch

from sglang.kernels.ops.moe import muse_spark_fp4_moe_sm90 as fused_sm90
from sglang.srt.layers import layernorm_sp
from sglang.srt.runtime_context import (
    get_flags,
    get_parallel,
    get_schedule,
    max_prefill_buffer_tokens,
)

logger = logging.getLogger(__name__)

# A rank that never reaches a barrier makes the others' barrier kernels trap (the process fails) after this long,
# instead of hanging; arbitrary, far above any skew between ranks in a forward.
_BARRIER_TIMEOUT_MS = 600_000

# This process's exchange buffer in MiB once one is created, for sp_state_summary.
_exchange_mib: Optional[float] = None
# (served, all) MoE layers, as agree_on_exchange_layers decided them, for sp_state_summary.
_exchange_layers: tuple[int, int] = (0, 0)


def sp_state_summary() -> str:
    """Layernorm SP as set up in this process, for the routed-experts log line; reads state only, no collective."""
    if not layernorm_sp.layernorm_sp_enabled():
        return "layernorm SP off"
    capable = layernorm_sp.tp_symm_mem_capable()
    experts = (
        "gathered experts" if get_flags().sp.gathered_experts else "all-to-all experts"
    )
    linears = "not probed" if capable is None else ("yes" if capable else "no")
    exchange = (
        "off"
        if _exchange_mib is None
        else f"{_exchange_mib:.1f} MiB per rank on {_exchange_layers[0]} of "
        f"{_exchange_layers[1]} MoE layers"
    )
    return (
        f"layernorm SP on: {experts}, symmetric-memory SP linears {linears}, "
        f"expert exchange {exchange}"
    )


class SpExpertExchange:
    """One symmetric buffer per TP rank, bf16: input rows [rows_capacity, hidden], then partial sums
    [world * rows_capacity, hidden] in token order."""

    def __init__(
        self,
        *,
        allocation: torch.Tensor,
        local_buffer: torch.Tensor,
        peer_buffer: Callable[[int, tuple], torch.Tensor],
        buffer_addresses: list[int],
        barrier: Callable[[], None],
        rank: int,
        world_size: int,
        rows_capacity: int,
        hidden_size: int,
        expert_offsets: list[int],
        num_local_experts: int,
    ):
        self.rank = rank
        self.world_size = world_size
        self.rows_capacity = rows_capacity
        self.hidden_size = hidden_size
        self.num_local_experts = num_local_experts
        self._allocation = allocation  # owns the symmetric memory local_buffer views
        self._local = local_buffer
        self._peer_buffer = peer_buffer
        self._barrier = barrier
        device = local_buffer.device
        self._input_addresses = torch.tensor(
            buffer_addresses, dtype=torch.int64, device=device
        )
        input_bytes = rows_capacity * hidden_size * local_buffer.element_size()
        self._partial_addresses = self._input_addresses + input_bytes
        self._expert_offsets = torch.tensor(
            expert_offsets, dtype=torch.int32, device=device
        )

    def fits(self, rows_per_rank: int) -> bool:
        # Depends only on the forward's token count, which every rank shares.
        return rows_per_rank <= self.rows_capacity

    def barrier(self) -> None:
        self._barrier()

    def inputs(self, rows_per_rank: int) -> torch.Tensor:
        return self._local[: rows_per_rank * self.hidden_size].view(
            rows_per_rank, self.hidden_size
        )

    def partials(self, num_tokens: int) -> torch.Tensor:
        start = self.rows_capacity * self.hidden_size
        return self._local[start : start + num_tokens * self.hidden_size].view(
            num_tokens, self.hidden_size
        )

    def peer_inputs(self, rows_per_rank: int) -> fused_sm90.PeerInputs:
        return fused_sm90.PeerInputs(
            addresses=self._input_addresses,
            rows_per_rank=rows_per_rank,
            rank=self.rank,
        )

    def pull_all_inputs(self, rows_per_rank: int, num_tokens: int) -> torch.Tensor:
        # Every rank's input rows, [num_tokens, hidden], for expert paths without in-kernel reads.
        shape = (rows_per_rank, self.hidden_size)
        rows = torch.cat([self._peer_buffer(r, shape) for r in range(self.world_size)])
        return rows[:num_tokens]

    def owner_sum(self, topk_ids: torch.Tensor, num_tokens: int) -> torch.Tensor:
        # This rank's rows ([R, hidden], topk_ids: their [R, top_k] global ids) of the summed partials.
        # The sum is FP32 in a fixed rank order with one rounding to BF16, so it is deterministic. The NCCL
        # reduce-scatter it replaces adds in the order of whichever algorithm NCCL picks for the size and topology,
        # so the two paths agree up to summation order, not bitwise.
        return fused_sm90.owner_sum(
            self._partial_addresses,
            topk_ids,
            self._expert_offsets,
            rank=self.rank,
            num_local_experts=self.num_local_experts,
            num_tokens=num_tokens,
        )


def _all_ranks_agree(value: bool, group) -> bool:
    flag = torch.tensor([int(value)], dtype=torch.int32)
    torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN, group=group)
    return bool(flag.item())


def _allocate_local(
    *, elems: int, dtype: torch.dtype, device: torch.device
) -> Optional[torch.Tensor]:
    """This rank's symmetric buffer, before any rendezvous; None if it cannot be allocated here."""
    import torch.distributed._symmetric_memory as symm_mem

    try:
        return symm_mem.empty(elems, dtype=dtype, device=device)
    except RuntimeError as e:  # e.g. torch.OutOfMemoryError
        logger.warning(
            "Muse Spark SP experts: symmetric buffer allocation failed: %s", e
        )
        return None


def agree_on_exchange_layers(in_kernel: Sequence[bool]) -> list[bool]:
    """Per MoE layer, whether the exchange serves it: built for the fused SM90 kernel on every rank.

    A collective over the TP CPU group at model construction, before weights load: in_kernel comes from the layer
    composition (expert dtype, shapes), which all ranks share, and the ranks AND it so that every rank takes the same
    path in every layer. A layer that loses the fused kernel at weight processing keeps the exchange (generic pull).
    """
    flags = torch.tensor([int(v) for v in in_kernel], dtype=torch.int32)
    torch.distributed.all_reduce(
        flags,
        op=torch.distributed.ReduceOp.MIN,
        group=get_parallel().tp_group.cpu_group,
    )
    agreed = [bool(v) for v in flags.tolist()]
    global _exchange_layers
    _exchange_layers = (sum(agreed), len(agreed))
    return agreed


def create_sp_expert_exchange(
    *,
    hidden_size: int,
    top_k: int,
    local_expert_offset: int,
    num_local_experts: int,
    in_kernel_experts: bool,
) -> Optional[SpExpertExchange]:
    """The exchange for this TP group, or None to keep the all-gather / reduce-scatter path.

    A collective over the TP group: every rank calls it at the same point of model construction. The decision depends
    only on values all ranks share (init_tp_symm_mem_capability, the model config, the configured token ceiling) and
    on checks every rank agrees on before the rendezvous. in_kernel_experts: some MoE layer is built for the fused SM90
    kernel on every rank (agree_on_exchange_layers), which reads its inputs in its own gather. The exchange serves only
    those layers: for the others the copies of a generic pull would cost more than the NCCL collectives save. A layer
    that loses the fused kernel at weight processing still works, through the generic pull.
    """
    if not layernorm_sp.init_tp_symm_mem_capability():
        return None
    # The fused gather's and the owner sum's row width and routes per token.
    if hidden_size != fused_sm90.HIDDEN_SIZE or top_k != fused_sm90.TOP_K:
        return None
    # Sized for a prefill chunk plus one row per running request; larger forwards take the all-gather.
    max_tokens = max_prefill_buffer_tokens()
    if max_tokens <= 0:
        return None
    max_tokens += get_schedule().max_running_requests or 0
    tp_group = get_parallel().tp_group
    world_size = tp_group.world_size
    rows_capacity = math.ceil(max_tokens / world_size)
    # Agreed by every rank before the rendezvous: the owner-sum kernel builds here (not in the first SP forward), and
    # this rank's symmetric-memory rank (its rank in the CPU group) is its SP row shard (its TP rank).
    ready = (
        in_kernel_experts
        and world_size <= fused_sm90.OWNER_SUM_MAX_WORLD
        and torch.distributed.get_rank(group=tp_group.cpu_group)
        == tp_group.rank_in_group
        and fused_sm90.prepare_owner_sum()
    )
    if not _all_ranks_agree(ready, tp_group.cpu_group):
        return None

    expert_offsets: list = [None] * world_size
    torch.distributed.all_gather_object(
        expert_offsets, local_expert_offset, group=tp_group.cpu_group
    )
    import torch.distributed._symmetric_memory as symm_mem

    dtype = torch.bfloat16
    elems = (1 + world_size) * rows_capacity * hidden_size
    group_name = tp_group.cpu_group.group_name
    if torch.__version__ < "2.11.0":  # as CustomAllReduceV2's allocation does
        symm_mem.enable_symm_mem_for_group(group_name)
    allocation = _allocate_local(elems=elems, dtype=dtype, device=tp_group.device)
    # Every rank enters the rendezvous or none does: one whose allocation failed would leave the others waiting in it.
    if not _all_ranks_agree(allocation is not None, tp_group.cpu_group):
        del allocation  # frees this rank's buffer, if it got one
        logger.warning(
            "Muse Spark SP experts: a rank could not allocate its %.1f MiB symmetric "
            "buffer; every rank keeps the all-gather / reduce-scatter path",
            elems * dtype.itemsize / 2**20,
        )
        return None
    handle = symm_mem.rendezvous(allocation, group_name)
    global _exchange_mib
    _exchange_mib = elems * dtype.itemsize / 2**20
    logger.info(
        "Muse Spark SP experts: inputs and partial sums exchanged through symmetric "
        "memory, %.1f MiB per rank (%d rows per rank)",
        elems * dtype.itemsize / 2**20,
        rows_capacity,
    )
    return SpExpertExchange(
        allocation=allocation,
        # This rank's buffer through the handle, as the kernels address it (buffer_ptrs).
        local_buffer=handle.get_buffer(handle.rank, [elems], dtype),
        peer_buffer=lambda rank, shape: handle.get_buffer(rank, list(shape), dtype),
        buffer_addresses=list(handle.buffer_ptrs),
        barrier=lambda: handle.barrier(channel=0, timeout_ms=_BARRIER_TIMEOUT_MS),
        rank=handle.rank,
        world_size=handle.world_size,
        rows_capacity=rows_capacity,
        hidden_size=hidden_size,
        expert_offsets=[int(o) for o in expert_offsets],
        num_local_experts=num_local_experts,
    )
