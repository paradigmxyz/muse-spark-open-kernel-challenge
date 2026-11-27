from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any, Callable, List

import torch.cuda
import torch.distributed as dist
from torch import nn

from sglang.srt.elastic_ep.elastic_ep import ElasticEPStateManager
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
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

        # Otherwise, the circular buffer will contain stale data. If the case is needed, it can be implemented.
        assert (
            get_exec().moe.eplb_rebalance_num_iterations
            >= get_exec().moe.expert_distribution_recorder_buffer_size
        ), (
            "eplb_rebalance_num_iterations must be greater than expert_distribution_recorder_buffer_size"
        )

        self._recorder_started = False
        self._model_load_ema = None
        self._need_solver = None
        self._need_applied = False
        self._forwards = 0
        self._decode_ema = None

        logger.info(
            f"[EPLBManager] system started, will rebalance per {self._rebalance_num_iterations} iterations."
        )

        self._main_generator = self._entrypoint()

    def on_forward_pass_end(self):
        self._forwards += 1
        if not self._recorder_started:
            self._recorder_started = True
            model = self._get_model()
            if getattr(model, "get_expert_load_for_eplb", None) is None:
                if not get_global_expert_distribution_recorder().recording:
                    get_global_expert_distribution_recorder().start_record()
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

        model = self._get_model()
        model_disabled_reason = getattr(model, "eplb_disabled_reason", None)
        if model_disabled_reason is not None:
            self.disable_rebalance(model_disabled_reason)
            return

        logger.info("[EPLBManager] rebalance start")

        enable_timing = self._rebalance_layers_per_chunk is None

        if enable_timing:
            torch.get_device_module().synchronize()
            time_start = time.time()

        if getattr(model, "get_expert_load_for_eplb", None) is not None:
            snapshot = getattr(model, "snapshot_expert_load_for_eplb", None)
            if snapshot is not None:
                snapshot()
                yield
            logical_count = self._model_expert_load(model)
            if logical_count is not None:
                yield from self._rebalance_in_place(model, logical_count)
            return

        dump_record_output = get_global_expert_distribution_recorder().dump_record(
            output_mode="object"
        )
        logical_count = dump_record_output["logical_count"]
        average_utilization_rate_over_window = dump_record_output[
            "average_utilization_rate_over_window"
        ]

        # Check whether rebalancing is needed
        if not self._check_rebalance_needed(average_utilization_rate_over_window):
            return

        expert_location_metadata = self._compute_expert_location_metadata(
            logical_count,
            broadcast_over_world=is_post_scale_rebalance,
        )

        from sglang.srt.model_executor.model_runner_components.moe_ep_setup import (
            init_lplb_solvers,
        )

        update_layer_ids_chunks = self._compute_update_layer_ids_chunks()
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

    _MIN_ROUTES_PER_EXPERT = 64
    _LOAD_DECAY = 0.5

    def _model_expert_load(self, model):
        """The model's load counts (rank 0's, blended with earlier windows); None if the window is too thin."""
        group = get_parallel().moe_ep_group
        window = model.get_expert_load_for_eplb().to(torch.float64).cpu()
        dist.broadcast(window, src=group.ranks[0], group=group.cpu_group)
        replicated = getattr(model, "eplb_replicated_load", None)
        if replicated is not None:
            fwd, self._forwards = float(self._forwards), 0
            rep = replicated.to(torch.float64)
            if self._decode_ema is not None:
                rep, fwd = self._decode_ema[0] * self._LOAD_DECAY + rep, self._decode_ema[1] * self._LOAD_DECAY + fwd
            self._decode_ema = (rep, fwd)
        if self._model_load_ema is None:
            load = window
        else:
            load = self._model_load_ema * self._LOAD_DECAY + window
        self._model_load_ema = load
        num_layers, num_logical = load.shape
        routes_per_layer = float(load.sum()) / num_layers
        if routes_per_layer < self._MIN_ROUTES_PER_EXPERT * num_logical:
            logger.info(
                "[EPLBManager] Skipped ep rebalancing: %.0f routes per layer in the "
                "window, need %d",
                routes_per_layer,
                self._MIN_ROUTES_PER_EXPERT * num_logical,
            )
            return None
        return load.unsqueeze(0)

    def _rebalance_in_place(self, model, logical_count):
        """No redundant experts: one chunk of layers per forward pass, solved, agreed on and moved in its own hook."""
        updater = self._get_expert_location_updater()
        updater._pending = []
        chunks = self._compute_update_layer_ids_chunks()
        target = self._need_aware_target(model)
        moved = 0
        for chunk_layer_ids in chunks:
            if len(chunks) > 1:
                yield
            rows = self._solve_chunk(logical_count, chunk_layer_ids, target)
            moved += updater.update_in_place(model, self._model_config, chunk_layer_ids, rows)
        updater.verify_in_place(model, self._model_config)
        self._log_rebalance_layout_after_update(update_layer_ids=sorted({i for c in chunks for i in c}))
        logger.info("[EPLBManager] rebalance moved %d layers", moved)

    def _need_aware_target(self, model):
        """need_aware, rank 0: the latest background solution as full rows, or None; never waits."""
        sample = getattr(model, "eplb_route_sample", None)
        if sample is None:
            return None
        from sglang.srt.eplb.eplb_algorithms.need_aware import NeedAwareSolver

        moe_args = get_exec().moe
        if self._need_solver is None:
            self._need_solver = NeedAwareSolver(decode_weight=moe_args.eplb_decode_weight)
        solved = self._need_solver.poll()
        target = None
        current = get_global_expert_location_metadata().physical_to_logical_map_cpu
        if solved is not None:
            target = current.clone()
            target[sample.layer_ids] = torch.from_numpy(solved).to(target.dtype)
            logger.info("[EPLBManager] need_aware placement: %d swaps", int((target != current).sum()) // 2)
        if not self._need_solver.busy:
            ids = sample.take()
            if ids is None:
                if sample.event is None:
                    sample.snapshot()
            elif ids.shape[1] >= sample.MIN_ROWS:
                touch = None
                if moe_args.eplb_decode_weight > 0 and self._decode_ema is not None:
                    rep, fwd = self._decode_ema
                    touch = (1 - torch.exp(-rep[sample.layer_ids] / max(fwd, 1.0))).numpy()
                self._need_solver.start(ids, current[sample.layer_ids].numpy(), touch)
        return target

    def _solve_chunk(self, logical_count, layer_ids, target=None):
        """The chunk's new physical-to-logical rows, solved on CPU; rank 0's result on every rank."""
        from sglang.srt.eplb import eplb_algorithms
        from sglang.srt.eplb.expert_location import ModelConfigForExpertLocation

        current = get_global_expert_location_metadata()
        index = torch.tensor(layer_ids, dtype=torch.long)
        previous = current.physical_to_logical_map_cpu[index]
        num_groups = ModelConfigForExpertLocation.from_model_config(
            self._model_config
        ).num_groups
        num_nodes = get_parallel().nnodes
        rows, _, _ = eplb_algorithms.rebalance_experts(
            tokens_per_expert=logical_count.cpu().index_select(-2, index),
            num_physical_experts=current.num_physical_experts,
            num_local_physical_experts=current.num_local_physical_experts,
            num_groups=num_groups,
            num_nodes=num_nodes,
            algorithm=eplb_algorithms.compute_algorithm(
                raw_algorithm=get_exec().moe.eplb_algorithm,
                num_groups=num_groups,
                num_nodes=num_nodes,
            ),
            previous_physical_to_logical_map=previous,
        )
        rows = rows.cpu()
        if target is not None:
            rows = target[index].to(rows.dtype)
            self._need_applied = True
        elif self._need_applied:
            rows = previous.to(rows.dtype)
        group = get_parallel().moe_ep_group
        dist.broadcast(rows, src=group.ranks[0], group=group.cpu_group)
        return rows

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

    def _check_rebalance_needed(self, average_utilization_rate_over_window):
        if average_utilization_rate_over_window is None:
            return True

        if (
            average_utilization_rate_over_window
            > get_exec().moe.eplb_min_rebalancing_utilization_threshold
        ):
            logger.info(
                f"[EPLBManager] Skipped ep rebalancing: current GPU utilization {average_utilization_rate_over_window:.2f} > minimum rebalance threshold {get_exec().moe.eplb_min_rebalancing_utilization_threshold:.2f}"
            )
            return False

        return True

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

    # Re-init LPLB solvers after expert location update
    if ep_dispatch_algorithm == "lp":
        init_lplb_solvers_callable()


def _chunk_list(items: List, chunk_size):
    for start_index in range(0, len(items), chunk_size):
        yield items[start_index : start_index + chunk_size]
