"""Online expert placement for Muse Spark EP: count the run's own routing, fit once, move experts between forwards."""

from __future__ import annotations

import logging
import zlib
from typing import List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from sglang.srt.layers.muse_spark import muse_spark_online_placement_plan as plan

logger = logging.getLogger(__name__)

# Layer code at the switch: 0 / 1 grouped NVFP4 with the fast / exact scale decode, 2 not movable.
_INELIGIBLE = 2


def _capturing() -> bool:
    from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
    from sglang.srt.runtime_context import get_flags

    return (
        get_is_capture_mode()
        or get_flags().dp.capturing_prefill_graph
        or (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    )


def _is_prefill(forward_mode) -> bool:
    return forward_mode.is_extend() and not forward_mode.is_target_verify()


def _prefill_rows(forward_batch) -> int:
    if forward_batch.extend_num_tokens is not None:
        return int(forward_batch.extend_num_tokens)
    return int(forward_batch.input_ids.shape[0])


def moe_row_bound() -> Optional[torch.Tensor]:
    """Device count of the real rows of this forward's MoE input (live under graph replay), or None."""
    from sglang.srt.model_executor.forward_context import (
        get_forward_context,
        has_forward_context,
    )

    if not has_forward_context():
        return None
    get_bound = get_forward_context().moe_num_token_non_padded
    return None if get_bound is None else get_bound()


@triton.jit
def _count_routes_kernel(
    counts_ptr,
    enable_ptr,
    ids_ptr,
    bound_ptr,
    numel,
    TOPK: tl.constexpr,
    EXPERTS: tl.constexpr,
    BINS: tl.constexpr,
    HAS_BOUND: tl.constexpr,
    BLOCK: tl.constexpr,
):
    enable = tl.load(enable_ptr)
    if enable != 0:
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        ids = tl.load(ids_ptr + offs, mask=offs < numel, other=-1).to(tl.int32)
        keep = (offs < numel) & (ids >= 0)
        if HAS_BOUND:
            keep = keep & (offs // TOPK < tl.load(bound_ptr).to(tl.int32))
        hist = tl.histogram(tl.where(keep, ids, EXPERTS), BINS)
        bins = tl.arange(0, BINS)
        # Integer adds: the same counts as the per-pair index_add in any order.
        tl.atomic_add(counts_ptr + bins, hist.to(tl.int64) * enable, mask=(bins < EXPERTS) & (hist > 0))


def count_routes(
    counts: torch.Tensor,
    enable: torch.Tensor,
    topk_ids: torch.Tensor,
    bound: Optional[torch.Tensor],
) -> None:
    """``counts[e] += enable`` per (row < bound, k) pair routed to physical expert e; device ops, capturable."""
    rows = topk_ids.shape[0]
    if topk_ids.is_cuda and rows:
        ids = topk_ids.reshape(-1)
        block = 4096
        _count_routes_kernel[(triton.cdiv(ids.numel(), block),)](
            counts,
            enable,
            ids,
            ids if bound is None else bound,
            ids.numel(),
            TOPK=ids.numel() // rows,
            EXPERTS=counts.numel(),
            BINS=triton.next_power_of_2(counts.numel() + 1),
            HAS_BOUND=bound is not None,
            BLOCK=block,
        )
        return
    ids = topk_ids.reshape(rows, -1).long()
    weight = enable.expand(rows)
    if bound is not None:
        weight = weight * (torch.arange(rows, device=ids.device) < bound.reshape(-1)[:1])
    weight = (weight.unsqueeze(1) * (ids >= 0)).reshape(-1)
    counts.index_add_(0, ids.clamp(min=0).reshape(-1), weight)


class OnlinePlacement:
    """Model-level controller: one histogram per eligible layer, the trigger, the fit and the mover."""

    def __init__(
        self,
        layers: Sequence[torch.nn.Module],
        *,
        group,
        ep_size: int,
        rows_to_switch: int,
        min_gain: Optional[float] = None,
        layers_per_step: Optional[int] = None,
    ):
        self.layers = list(layers)
        self.group = group
        self.ep_size = ep_size
        self.rank = group.rank_in_group
        self.rows_to_switch = rows_to_switch
        # Fit weight of prefill load vs decode hit chance; 1.0 balances prefill only.
        self.alpha = 0.5
        self.min_gain = 0.02 if min_gain is None else min_gain
        self.stay_slack = 0.02
        self.layers_per_step = max(1, 4 if layers_per_step is None else layers_per_step)
        num_experts = self.layers[0].num_experts
        device = self.layers[0].expert_l2p.device
        self.device = device
        self.counts = torch.zeros((len(self.layers), num_experts), dtype=torch.int64, device=device)
        self.count_enable = torch.zeros((1,), dtype=torch.int64, device=device)
        self._enable_value = 0
        self.p2l: List[torch.Tensor] = [
            layer.expert_p2l_dev.detach().to("cpu", torch.int64) for layer in self.layers
        ]
        for i, layer in enumerate(self.layers):
            layer.bind_route_counts(self.counts[i], self.count_enable, self)
        self.counting = True
        self.armed = False
        self.done = False
        self.rows_seen = 0
        self.pending: List[Tuple[int, List[plan.Round], torch.Tensor, torch.Tensor]] = []
        self._staging: Optional[torch.Tensor] = None
        self._stats = {"layers": 0, "rounds": 0, "moved": 0, "forwards": 0}

    def banner(self) -> str:
        return (
            f"Muse online expert placement enabled: {len(self.layers)} layers, switch after "
            f"{self.rows_to_switch} prefill rows, alpha {self.alpha}, min gain {self.min_gain}, "
            f"stay slack {self.stay_slack}, {self.layers_per_step} layers per forward"
        )

    def before_forward(self, forward_batch) -> None:
        if self.done:
            return
        if _capturing():
            self._set_enable(0)
            return
        mode = forward_batch.forward_mode
        if not self.armed:
            if mode.is_decode() or mode.is_target_verify():
                self.armed = True
                if self.rank == 0:
                    logger.warning(
                        "Muse online expert placement armed: counting prefill routes until %d rows",
                        self.rows_to_switch,
                    )
            return
        if self.pending:
            self._move_next_layers()
            return
        if not _is_prefill(mode):
            return
        if self.rows_seen >= self.rows_to_switch:
            self._set_enable(0)
            self.counting = False
            self._fit_and_plan()
            if not self.done:  # nothing to move finishes inside the fit
                self._move_next_layers()
            return
        self.rows_seen += _prefill_rows(forward_batch)
        self._set_enable(1)

    def _set_enable(self, value: int) -> None:
        if value != self._enable_value:
            self.count_enable.fill_(value)
            self._enable_value = value

    def _layer_codes(self) -> torch.Tensor:
        """0 / 1: grouped NVFP4 with the fast / exact scale decode; 2: not movable on this rank."""
        codes = []
        for layer in self.layers:
            experts = layer.experts
            if not experts.use_grouped_fp4:
                codes.append(_INELIGIBLE)
            else:
                codes.append(0 if experts.grouped_fp4_fast_scale else 1)
        return torch.tensor(codes, dtype=torch.int64)

    def _fit_and_plan(self) -> None:
        lo, hi = self._layer_codes(), self._layer_codes()
        dist.all_reduce(lo, op=dist.ReduceOp.MIN, group=self.group.cpu_group)
        dist.all_reduce(hi, op=dist.ReduceOp.MAX, group=self.group.cpu_group)
        movable = (lo == hi) & (hi < _INELIGIBLE)
        num_experts = self.counts.shape[1]
        new_rank = torch.full((len(self.layers), num_experts), -1, dtype=torch.int64)
        if self.rank == 0:
            physical = self.counts.cpu()
            for i in range(len(self.layers)):
                if not bool(movable[i]):
                    continue
                logical = torch.empty_like(physical[i])
                logical[self.p2l[i]] = physical[i]
                fitted = plan.fit_layer(
                    logical,
                    self.p2l[i],
                    ep_size=self.ep_size,
                    top_k=self.layers[i].top_k,
                    alpha=self.alpha,
                    min_gain=self.min_gain,
                    stay_slack=self.stay_slack,
                )
                if fitted is not None:
                    new_rank[i] = fitted
        dist.broadcast(new_rank, src=self.group.ranks[0], group=self.group.cpu_group)
        planned = []
        for i in range(len(self.layers)):
            if int(new_rank[i, 0]) >= 0:
                rounds, p2l = plan.plan_moves(self.p2l[i], new_rank[i], self.ep_size)
                planned.append((i, rounds, p2l))
        if planned:
            tables = torch.stack(
                [torch.stack((p2l, plan.invert(p2l))) for _, _, p2l in planned]
            ).to(self.device, torch.int32)
            self.pending = [
                (i, rounds, p2l, tables[j]) for j, (i, rounds, p2l) in enumerate(planned)
            ]
        if self.rank == 0:
            logger.warning(
                "Muse online expert placement switching after %d prefill rows: %d of %d layers re-placed, "
                "%d all-gather rounds, %d layers per forward",
                self.rows_seen,
                len(self.pending),
                len(self.layers),
                sum(len(r) for _, r, _, _ in self.pending),
                self.layers_per_step,
            )
        if not self.pending:
            self._finish()

    def _move_next_layers(self) -> None:
        with torch.no_grad():
            for _ in range(min(self.layers_per_step, len(self.pending))):
                i, rounds, p2l, table = self.pending.pop(0)
                self._move_layer(self.layers[i], rounds)
                self.layers[i].set_expert_placement(table[0], table[1])
                self.p2l[i] = p2l
                self._stats["layers"] += 1
                self._stats["rounds"] += len(rounds)
                self._stats["moved"] += sum(1 for step in rounds for r, _, _ in step if r == self.rank)
        self._stats["forwards"] += 1
        if not self.pending:
            self._finish()

    def _staging_buffer(self, slot_bytes: int, device: torch.device) -> torch.Tensor:
        need = slot_bytes * self.ep_size
        if self._staging is None or self._staging.numel() < need:
            self._staging = torch.empty((need,), dtype=torch.uint8, device=device)
        return self._staging[:need]

    def _gather_slot(self, tensor: torch.Tensor, slot: int, src: Optional[int]) -> None:
        """All-gather ``tensor[slot]`` of every rank; if ``src`` is set, refill our slot with rank ``src``'s."""
        piece = tensor[slot].reshape(-1)
        nbytes = piece.numel() * piece.element_size()
        buf = self._staging_buffer(nbytes, tensor.device).view(tensor.dtype)
        self.group.all_gather_into_tensor(buf, piece.contiguous())
        if src is not None:
            n = piece.numel()
            tensor[slot].reshape(-1).copy_(buf[src * n : (src + 1) * n])

    def _move_layer(self, layer: torch.nn.Module, rounds: List[plan.Round]) -> None:
        experts = layer.experts
        tensors = (
            experts.grouped_gate_up,
            experts.grouped_down,
            experts.grouped_gate_up_scale,
            experts.grouped_down_scale,
        )
        first_physical = self.rank * tensors[0].shape[0]
        for step in rounds:
            mine = next(
                ((slot - first_physical, src) for r, slot, src in step if r == self.rank),
                None,
            )
            slot, src = mine if mine is not None else (0, None)
            for tensor in tensors:
                self._gather_slot(tensor.data, slot, src)

    def _finish(self) -> None:
        self.pending = []
        self._staging = None
        self.done = True
        message = (
            "Muse online expert placement done: %d layers moved, %d all-gather rounds over %d forwards, "
            "%d experts received by rank %d, table crc32 %08x"
        )
        stats = self._stats
        args = (stats["layers"], stats["rounds"], stats["forwards"], stats["moved"], self.rank, self.table_checksum())
        log = logger.warning if self.rank == 0 else logger.info
        log(message, *args)

    def table_checksum(self) -> int:
        """crc32 of every layer's physical -> logical table: the same on every rank after the switch."""
        return zlib.crc32(torch.stack(self.p2l).to(torch.int64).numpy().tobytes())


def _parallel_value(parallel, name: str, default):
    try:
        return getattr(parallel, name)
    except (AttributeError, RuntimeError, ValueError):
        return default


def unsupported_layout_reason(parallel, group) -> Optional[str]:
    """Why placement must stay off, or None: all ranks must run the same batches and EP rank r be TP rank r."""
    if _parallel_value(parallel, "pp_size", 1) != 1:
        return "pipeline parallelism"
    if _parallel_value(parallel, "attn_dp_size", 1) != 1:
        return "DP attention (ranks run different batches)"
    if _parallel_value(parallel, "attn_cp_size", 1) != 1:
        return "attention context parallelism"
    if _parallel_value(parallel, "moe_tp_size", 1) != 1:
        return "expert tensor parallelism"
    if (
        _parallel_value(parallel, "moe_ep_size", 1) != group.world_size
        or _parallel_value(parallel, "moe_ep_rank", -1) != group.rank_in_group
    ):
        return "the EP group is not the TP group"
    try:
        from sglang.srt.runtime_context import get_exec

        if get_exec().moe.elastic_ep_backend is not None:
            return "elastic EP"
    except Exception:  # noqa: BLE001 - config not published (unit tests): not elastic
        pass
    return None


def build_online_placement(moe_layers: Sequence[torch.nn.Module]) -> Optional[OnlinePlacement]:
    """The controller over the layers that opted in at init, or None (no layer, unsupported layout)."""
    from sglang.srt.runtime_context import get_parallel

    if not moe_layers:
        return None
    parallel = get_parallel()
    group = parallel.tp_group
    layers = [m for m in moe_layers if m.online_placement_eligible]
    reason = (
        "no layer runs the grouped NVFP4 experts with EP > 1"
        if not layers
        else unsupported_layout_reason(parallel, group)
    )
    if reason is not None:
        if group.rank_in_group == 0:
            logger.warning("Muse online expert placement off: %s", reason)
        return None
    return OnlinePlacement(
        layers,
        group=group,
        ep_size=parallel.moe_ep_size,
        # 60k rows x top-8 / 256 experts = ~1,875 routes per expert; rank-load error ~0.4% < min gain.
        rows_to_switch=60000,
    )


__all__ = [
    "OnlinePlacement",
    "build_online_placement",
    "count_routes",
    "moe_row_bound",
    "unsupported_layout_reason",
]
