from __future__ import annotations

import logging
import math
import time
from typing import TYPE_CHECKING, Any, Callable, List

import torch.cuda
import torch.distributed as dist
from torch import nn

from sglang.srt.distributed.parallel_state import eplb_dist
from sglang.srt.elastic_ep.elastic_ep import ElasticEPStateManager
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import (compute_gpu_physical_count, get_global_expert_distribution_recorder)
from sglang.srt.eplb.expert_location import (
    ExpertLocationMetadata,
    format_expert_location_layout,
    format_expert_location_layout_diff,
    get_global_expert_location_metadata,
)
from sglang.srt.eplb.expert_location_updater import ExpertLocationUpdater
from sglang.srt.runtime_context import get_exec, get_model, get_parallel

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig

dist = eplb_dist
logger = logging.getLogger(__name__)


class EPLBManager:
    def __init__(
        self,
        *,
        model_config: ModelConfig,
        get_model: Callable[[], nn.Module],
        get_expert_location_updater: Callable[[], ExpertLocationUpdater],
        get_expert_backup_client: Callable[[], Any],
        get_weight_updater: Callable[[], Any],
    ):
        super().__init__()
        # These collaborators are set on ModelRunner AFTER EPLBManager is
        # constructed (model load, expert_backup_client, weight_updater), so
        # they are read through getters at rebalance time, not captured here.
        self._model_config = model_config
        self._get_model = get_model
        self._get_expert_location_updater = get_expert_location_updater
        self._get_expert_backup_client = get_expert_backup_client
        self._get_weight_updater = get_weight_updater
        self._rebalance_layers_per_chunk = (
            get_exec().moe.eplb_rebalance_layers_per_chunk
        )
        self._rebalance_num_iterations = get_exec().moe.eplb_rebalance_num_iterations
        self._rebalance_disabled_reason = None
        self._rebalance_disabled_logged = False
        self._pass_count = None
        self._pass_weight = None

        # Otherwise, the circular buffer will contain stale data. If the case is needed, it can be implemented.
        assert (
            get_exec().moe.eplb_rebalance_num_iterations
            >= get_exec().moe.expert_distribution_recorder_buffer_size
        ), (
            "eplb_rebalance_num_iterations must be greater than expert_distribution_recorder_buffer_size"
        )

        if not get_global_expert_distribution_recorder().recording:
            get_global_expert_distribution_recorder().start_record()

        logger.info(
            f"[EPLBManager] system started, will rebalance per {self._rebalance_num_iterations} iterations."
        )

        self._main_generator = self._entrypoint()

    def on_forward_pass_end(self):
        next(self._main_generator)

    def reset_generator(self):
        self._main_generator = self._entrypoint()

    def disable_rebalance(self, reason: str):
        self._rebalance_disabled_reason = reason
        self._rebalance_disabled_logged = False
        self.reset_generator()

    def enable_rebalance(self):
        self._rebalance_disabled_reason = None
        self._rebalance_disabled_logged = False
        self.reset_generator()

    # can be more complex if needed
    def _entrypoint(self):
        while True:
            for _ in range(self._rebalance_num_iterations):
                yield

            yield from self.rebalance()
            yield from self._refresh_pick_replicas()
    def _refresh_pick_replicas(self):
        if self._pass_count is None:
            return
        layers = getattr(self._get_model(), "pick_replica_layers", None) or {}
        layer_ids = sorted(i for i, layer in layers.items() if layer.replica_plan is None)
        if not layer_ids:
            return
        num_gpus = get_parallel().moe_ep_size
        experts = [layers[i] for i in layer_ids]
        p2l = get_global_expert_location_metadata().physical_to_logical_map[layer_ids]
        count = self._pass_count[:, layer_ids].to(p2l.device)
        weight = (self._pass_weight / self._pass_count.flatten(1).sum(1)).to(p2l.device)
        slots = experts[0].replica_weights[0].shape[0] - p2l.shape[1] // num_gpus
        plan = plan_pick_replicas(p2l, count, weight, num_gpus, slots)
        dist.broadcast(plan, src=0)
        for layer, new in zip(experts, plan):
            yield
            dist.all_reduce(torch.zeros(1, device=p2l.device))
            layer.set_hot_replicas(new)

    def rebalance(self):
        if self._rebalance_disabled_reason is not None:
            if not self._rebalance_disabled_logged:
                logger.debug(
                    "[EPLBManager] rebalance disabled: %s",
                    self._rebalance_disabled_reason,
                )
                self._rebalance_disabled_logged = True
            return

        elastic_state = ElasticEPStateManager.instance()
        is_post_scale_rebalance = elastic_state is not None and elastic_state.has_scaled
        # A failed later scale leaves the previously committed world serving.
        if is_post_scale_rebalance and (
            elastic_state.pending_ep_size is not None
            or elastic_state.scale_phase not in ("serving_expanded", "failed")
        ):
            return

        logger.info("[EPLBManager] rebalance start")

        enable_timing = self._rebalance_layers_per_chunk is None

        if enable_timing:
            torch.get_device_module().synchronize()
            time_start = time.time()

        dump_record_output = get_global_expert_distribution_recorder().dump_record(
            output_mode="object"
        )
        logical_count = dump_record_output["logical_count"]
        average_utilization_rate_over_window = dump_record_output[
            "average_utilization_rate_over_window"
        ]

        incremental = pass_count = None
        if (get_exec().moe.eplb_rebalance_max_swaps_per_layer is not None and not is_post_scale_rebalance and get_exec().moe.ep_num_redundant_experts == 0):
            incremental = self._pass_count is not None
            pass_count, pass_weight = self._accumulate_pass_count(logical_count)
            pass_cost = _expert_cost(pass_count)
            pass_weight = pass_weight / pass_count.flatten(1).sum(1)
            if incremental:
                average_utilization_rate_over_window = _window_utilization(pass_cost, list(self._get_model().routed_experts_weights_of_layer), pass_weight)
        # Check whether rebalancing is needed
        if not self._check_rebalance_needed(average_utilization_rate_over_window, logical_count):
            return

        update_layer_ids_chunks = self._compute_update_layer_ids_chunks()
        if incremental:
            old_map = get_global_expert_location_metadata().physical_to_logical_map
        else:
            expert_location_metadata = self._compute_expert_location_metadata(logical_count, broadcast_over_world=is_post_scale_rebalance)
            old_map = expert_location_metadata.physical_to_logical_map
        if pass_count is not None:
            layer_ids = [i for chunk in update_layer_ids_chunks for i in chunk]
            new_map = old_map.clone()
            new_map[layer_ids] = cut_experts_by_pass_cost(old_map[layer_ids], pass_cost[:, layer_ids].to(old_map.device), pass_weight.to(old_map.device),
                num_gpus=get_parallel().moe_ep_size, held_out=incremental)
            dist.broadcast(new_map, src=0)
            if incremental:
                changed = set((new_map != old_map).any(1).nonzero().view(-1).tolist())
                update_layer_ids_chunks = [c for c in ([i for i in chunk if i in changed] for chunk in update_layer_ids_chunks) if c]
                if not update_layer_ids_chunks:
                    return
            expert_location_metadata = ExpertLocationMetadata.init_by_mapping(self._model_config, new_map)

        from sglang.srt.model_executor.model_runner_components.moe_ep_setup import (
            init_lplb_solvers,
        )

        all_update_layer_ids = [
            layer_id for chunk in update_layer_ids_chunks for layer_id in chunk
        ]
        self._log_rebalance_layout_before_update(
            expert_location_metadata,
            update_layer_ids=all_update_layer_ids,
        )
        for chunk_layer_ids in update_layer_ids_chunks:
            if len(update_layer_ids_chunks) > 1:
                yield
            update_expert_location_with_recovery(
                expert_location_updater=self._get_expert_location_updater(),
                model=self._get_model(),
                new_expert_location_metadata=expert_location_metadata,
                update_layer_ids=chunk_layer_ids,
                tp_rank=(
                    self._elastic_global_rank()
                    if is_post_scale_rebalance
                    else get_parallel().tp_rank
                ),
                use_flat_topology=is_post_scale_rebalance,
                expert_backup_client=self._get_expert_backup_client(),
                update_weights_from_disk_callable=self._get_weight_updater().update_weights_from_disk,
                ep_dispatch_algorithm=get_exec().moe.ep_dispatch_algorithm,
                init_lplb_solvers_callable=lambda: init_lplb_solvers(
                    model_config=self._model_config
                ),
            )
            if is_post_scale_rebalance:
                # P2P waits only synchronize participating peers. Ranks without
                # moves must also install this chunk before NIXL resumes.
                dist.barrier()

        self._log_rebalance_layout_after_update(update_layer_ids=all_update_layer_ids)

        msg = f"[EPLBManager] rebalance end"
        if enable_timing:
            torch.get_device_module().synchronize()
            time_end = time.time()
            msg += f" time={time_end - time_start:.3f}s"
        logger.info(msg)

    def _compute_expert_location_metadata(
        self, logical_count, *, broadcast_over_world: bool
    ) -> ExpertLocationMetadata:
        if not broadcast_over_world:
            return ExpertLocationMetadata.init_by_eplb(
                self._model_config,
                logical_count,
            )

        current_metadata = get_global_expert_location_metadata()
        assert current_metadata is not None
        # One owner prevents process-local launch topology from influencing
        # the mapping chosen for the expanded world.
        if dist.get_rank() == 0:
            computed_metadata = ExpertLocationMetadata.init_by_eplb(
                self._model_config,
                logical_count,
                # Arbitrary append topologies may not preserve node divisibility.
                use_flat_topology=True,
            )
            physical_to_logical_map = (
                computed_metadata.physical_to_logical_map.contiguous()
            )
        else:
            physical_to_logical_map = torch.empty_like(
                current_metadata.physical_to_logical_map
            )

        dist.broadcast(physical_to_logical_map, src=0)
        return ExpertLocationMetadata.init_by_mapping(
            self._model_config,
            physical_to_logical_map,
            moe_ep_rank=self._elastic_global_rank(),
        )

    def _elastic_global_rank(self) -> int:
        return get_parallel().tp_rank + get_parallel().ep_join_rank_offset

    def _check_rebalance_needed(self, average_utilization_rate_over_window, logical_count):
        if average_utilization_rate_over_window is None:
            if math.isclose(get_exec().moe.eplb_min_rebalancing_utilization_threshold, 1.0):
                return True
            average_utilization_rate_over_window = _window_utilization(
                logical_count, list(self._get_model().routed_experts_weights_of_layer)
            )

        if (
            average_utilization_rate_over_window
            > get_exec().moe.eplb_min_rebalancing_utilization_threshold
        ):
            logger.info(
                f"[EPLBManager] Skipped ep rebalancing: current GPU utilization {average_utilization_rate_over_window:.2f} > minimum rebalance threshold {get_exec().moe.eplb_min_rebalancing_utilization_threshold:.2f}"
            )
            return False

        return True

    def _accumulate_pass_count(self, logical_count):
        if logical_count.dim() == 2:
            logical_count = logical_count[None]
        window = logical_count[logical_count.flatten(1).sum(1) > 0].float()
        weight = torch.ones(len(window), device=window.device)
        if self._pass_count is not None:
            window = torch.cat([self._pass_count, window])
            weight = torch.cat([_ACCUMULATED_COUNT_DECAY * self._pass_weight, weight])
        keep = get_exec().moe.expert_distribution_recorder_buffer_size
        self._pass_count, self._pass_weight = window[-keep:], weight[-keep:]
        return self._pass_count, self._pass_weight
    def _compute_update_layer_ids_chunks(self) -> List[List[int]]:
        all_layer_ids = sorted(
            list(self._get_model().routed_experts_weights_of_layer.keys())
        )
        chunk_size = self._rebalance_layers_per_chunk or 1000000
        return list(_chunk_list(all_layer_ids, chunk_size=chunk_size))

    def _should_log_expert_location_metadata(self) -> bool:
        return (
            get_parallel().tp_rank == 0
            and envs.SGLANG_LOG_EXPERT_LOCATION_METADATA.get()
        )

    def _log_rebalance_layout_before_update(
        self,
        new_expert_location_metadata: ExpertLocationMetadata,
        update_layer_ids: List[int],
    ):
        if not self._should_log_expert_location_metadata():
            return

        old_expert_location_metadata = get_global_expert_location_metadata()
        logger.info(
            "[EPLBManager] rebalance layout before:\n%s",
            format_expert_location_layout(
                old_expert_location_metadata,
                layer_ids=update_layer_ids,
            ),
        )
        logger.info(
            "[EPLBManager] rebalance layout target:\n%s",
            format_expert_location_layout(
                new_expert_location_metadata,
                layer_ids=update_layer_ids,
            ),
        )
        logger.info(
            "[EPLBManager] rebalance layout diff:\n%s",
            format_expert_location_layout_diff(
                old_expert_location_metadata,
                new_expert_location_metadata,
                layer_ids=update_layer_ids,
            ),
        )

    def _log_rebalance_layout_after_update(self, update_layer_ids: List[int]):
        if not self._should_log_expert_location_metadata():
            return

        logger.info(
            "[EPLBManager] rebalance layout after:\n%s",
            format_expert_location_layout(
                get_global_expert_location_metadata(),
                layer_ids=update_layer_ids,
            ),
        )


def update_expert_location_with_recovery(
    *,
    expert_location_updater: ExpertLocationUpdater,
    model: nn.Module,
    new_expert_location_metadata: ExpertLocationMetadata,
    update_layer_ids: List[int],
    tp_rank: int,
    use_flat_topology: bool = False,
    expert_backup_client,
    update_weights_from_disk_callable,
    ep_dispatch_algorithm: str,
    init_lplb_solvers_callable,
):
    p2p_missing_logical_experts = expert_location_updater.update(
        model.routed_experts_weights_of_layer,
        new_expert_location_metadata,
        update_layer_ids=update_layer_ids,
        nnodes=get_parallel().nnodes,
        rank=tp_rank,
        use_flat_topology=use_flat_topology,
    )

    if len(p2p_missing_logical_experts) > 0:
        # Load the missing expert weights from disk
        if callable(getattr(model, "generate_weight_name_filter", None)):
            # Filter and load only missing expert weights
            weight_name_filter = model.generate_weight_name_filter(
                p2p_missing_logical_experts
            )
        else:
            # Do a full reload from disk/DRAM
            logger.info(
                "[Elastic EP] Model does not implement generate_weight_name_filter. "
                "Performing full weight reload."
            )
            weight_name_filter = None

        if expert_backup_client is not None and expert_backup_client.use_backup:
            # Load the missing weights from the DRAM backup
            expert_backup_client.update_weights(weight_name_filter)
        else:
            # Load the missing weights from disk
            update_weights_from_disk_callable(
                get_model().model_path,
                get_model().load_format,
                weight_name_filter=weight_name_filter,
            )

    if (on_updated := getattr(model, "on_expert_location_updated", None)) is not None:
        on_updated(update_layer_ids)
    # Re-init LPLB solvers after expert location update
    if ep_dispatch_algorithm == "lp":
        init_lplb_solvers_callable()


_ACCUMULATED_COUNT_DECAY = 0.97
_MIN_CUT_GAIN = 0.05
_MIN_CUT_GAIN_HELD_OUT = 0.10
_CUT_MAX_SWEEPS = 1
_ACTIVE_EXPERT_COST_ROWS = 64
def _expert_cost(count):
    return count + _ACTIVE_EXPERT_COST_ROWS * (count > 0)
def plan_pick_replicas(physical_to_logical_map, pass_count, pass_weight, num_gpus, slots):
    num_layers, num_slots = physical_to_logical_map.shape
    device = physical_to_logical_map.device
    rows = (pass_weight.double()[:, None, None] * pass_count.double()).sum(0)
    slot_of = torch.empty_like(physical_to_logical_map)
    slot_of.scatter_(1, physical_to_logical_map, torch.arange(num_slots, device=device).expand(num_layers, -1))
    owner = slot_of // (num_slots // num_gpus)
    load = torch.zeros(num_layers, num_gpus, dtype=torch.double, device=device).scatter_add_(1, owner, rows)
    plan = torch.full((num_layers, num_gpus, slots, 2), -1, dtype=torch.int32, device=device)
    used = torch.zeros(num_layers, num_gpus, dtype=torch.long, device=device)
    layer = torch.arange(num_layers, device=device)
    for expert in rows.argsort(dim=1, descending=True, stable=True)[:, : num_gpus * slots].unbind(1):
        free = used < slots
        free[layer, owner[layer, expert]] = False
        holder = load.masked_fill(~free, float("inf")).argmin(1)
        placed = free.any(1) & (rows[layer, expert] > 0)
        on, to = layer[placed], holder[placed]
        plan[on, to, used[on, to], 0] = expert[placed].int()
        plan[on, to, used[on, to], 1] = 0
        used[on, to] += 1
    return plan
def _pass_cost(physical_to_logical_map, pass_cost, pass_weight, num_gpus):
    num_passes, num_layers, _ = pass_cost.shape
    index = physical_to_logical_map.expand(num_passes, -1, -1)
    gpu_load = pass_cost.gather(2, index).view(num_passes, num_layers, num_gpus, -1)
    return (pass_weight[:, None] * gpu_load.sum(-1).max(-1).values).sum(0)
def cut_experts_by_pass_cost(physical_to_logical_map, pass_cost, pass_weight, num_gpus, held_out=False):
    gate_cost, gate_weight = pass_cost, pass_weight
    if held_out:
        gate_cost, gate_weight = pass_cost[1::2], pass_weight[1::2]
        pass_cost, pass_weight = pass_cost[0::2], pass_weight[0::2]
    p2l = physical_to_logical_map.clone()
    num_layers, num_slots = p2l.shape
    per_gpu = num_slots // num_gpus
    device = p2l.device
    count = pass_cost.double()
    co = torch.einsum("p,pkx,pky->kxy", pass_weight.double(), count, count)
    co.diagonal(dim1=1, dim2=2).zero_()
    rows = torch.arange(num_layers, device=device)
    slot_of = torch.empty_like(p2l)
    slot_of.scatter_(1, p2l, torch.arange(num_slots, device=device).expand(num_layers, -1))
    owner = slot_of // per_gpu
    near = co @ torch.nn.functional.one_hot(owner, num_gpus).double()
    tol = 1e-9 * co.flatten(1).abs().amax(1)
    for _ in range(_CUT_MAX_SWEEPS):
        for a in range(num_slots):
            ga = owner[:, a]
            co_a, near_a = co[:, a], near[:, a]
            near_to_ga = near.gather(2, ga[:, None, None].expand(-1, num_slots, 1))[..., 0]
            near_to_own = near.gather(2, owner[..., None])[..., 0]
            delta = (near_a.gather(1, owner) - near_a.gather(1, ga[:, None]) + near_to_ga - near_to_own - 2 * co_a)
            delta[owner == ga[:, None]] = float("inf")
            best, b = delta.min(1)
            ok = best < -tol
            gb = owner[rows, b]
            step = (co[rows, b] - co_a) * ok[:, None]
            near[rows, :, ga] += step
            near[rows, :, gb] -= step
            sa, sb = slot_of[:, a], slot_of[rows, b]
            expt_a = torch.full_like(b, a)
            p2l[rows, sa], p2l[rows, sb] = torch.where(ok, b, expt_a), torch.where(ok, expt_a, b)
            slot_of[:, a], slot_of[rows, b] = torch.where(ok, sb, sa), torch.where(ok, sa, sb)
            owner[:, a], owner[rows, b] = torch.where(ok, gb, ga), torch.where(ok, ga, gb)
    keep = _pass_cost(p2l, gate_cost, gate_weight, num_gpus) > _pass_cost(physical_to_logical_map, gate_cost, gate_weight, num_gpus
        ) * (1 - (_MIN_CUT_GAIN_HELD_OUT if held_out else _MIN_CUT_GAIN))
    p2l[keep] = physical_to_logical_map[keep]
    return p2l
def _window_utilization(logical_count, layer_ids, pass_weight=None):
    metadata = get_global_expert_location_metadata()
    if logical_count.dim() == 2:
        logical_count = logical_count[None]
    if pass_weight is None:
        logical_count = logical_count.sum(0, keepdim=True)
        pass_weight = torch.ones(1, device=logical_count.device)
    logical_count = logical_count[:, layer_ids].float()
    p2l = metadata.physical_to_logical_map[layer_ids].to(logical_count.device)
    replicas = metadata.logical_to_all_physical_map_num_valid[layer_ids].to(logical_count.device)
    phys_cnt = logical_count.gather(2, p2l.expand(len(logical_count), -1, -1)) / replicas.gather(1, p2l)
    gpu_cnt = compute_gpu_physical_count(phys_cnt, num_gpu=metadata.ep_size)
    weight = pass_weight.to(gpu_cnt.device).float()[:, None]
    avg = (weight * gpu_cnt.mean(-1)).sum(0)
    peak = (weight * gpu_cnt.max(-1).values).sum(0)
    return torch.where(peak > 0, avg / peak, 1.0).mean().item()
def _chunk_list(items: List, chunk_size):
    for start_index in range(0, len(items), chunk_size):
        yield items[start_index : start_index + chunk_size]
