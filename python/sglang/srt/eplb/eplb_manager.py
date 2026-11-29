from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any, Callable, List

import torch.cuda
import torch.distributed as dist
from torch import nn

from sglang.srt.elastic_ep.elastic_ep import ElasticEPStateManager
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import (
    get_global_expert_distribution_recorder,
    is_prefill_pass,
)
from sglang.srt.eplb.expert_load_window import get_expert_load_window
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

        if not get_global_expert_distribution_recorder().recording:
            get_global_expert_distribution_recorder().start_record()

        logger.info(
            f"[EPLBManager] system started, will rebalance per {self._rebalance_num_iterations} iterations."
        )

        self._main_generator = self._entrypoint()

    def on_forward_pass_end(self, forward_batch=None, replayed: bool = False):
        """``replayed``: the pass was a CUDA graph replay (no model code ran)."""
        window = get_expert_load_window()
        if window is not None and forward_batch is not None:
            input_ids = getattr(forward_batch, "input_ids", None)
            if input_ids is not None:
                window.finish_pass(
                    input_ids.numel(),
                    is_prefill_pass(forward_batch.forward_mode),
                    replayed,
                )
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
        searches = 0
        while True:
            # With a load window a search is cheap and moves experts only for a
            # validated gain: the first ones come early, the later ones rarely.
            interval = self._rebalance_num_iterations
            if get_expert_load_window() is not None:
                interval = _search_interval(interval, searches)
            for _ in range(interval):
                yield

            if get_expert_load_window() is not None:
                searches += 1
                yield from self._rebalance_by_search()
            else:
                yield from self.rebalance()

    def _rebalance_by_search(self):
        """Rebalance from the expert load window (no expert replicas).

        The search fits every other recorded pass; a layer moves only if the
        busiest rank's load also falls by ``_SEARCH_MIN_GAIN_PERCENT`` percent
        on the passes left out.
        """
        if self._rebalance_disabled_reason is not None:
            return
        from sglang.kernels.ops.moe.expert_placement import expert_placement_search

        window = get_expert_load_window()
        metadata = get_global_expert_location_metadata()
        load = window.loads()
        window.decay()
        if load is None or load.shape[1] < 2 * _SEARCH_MIN_PASSES:
            return
        time_start = time.time()
        layer_ids = window.layer_ids
        num_local = metadata.num_local_physical_experts
        old_map = metadata.physical_to_logical_map_cpu[layer_ids].long()
        slot_of = torch.empty_like(old_map)
        slot_of.scatter_(1, old_map, torch.arange(old_map.shape[1]).expand_as(old_map))
        rank_of = (slot_of // num_local).to(load.device, torch.int32)
        fit, held_out = load[:, 0::2].contiguous(), load[:, 1::2].contiguous()
        new_rank_of, _ = expert_placement_search(
            fit, rank_of, metadata.ep_size, _SEARCH_SWEEPS
        )
        _, cost_old = expert_placement_search(held_out, rank_of, metadata.ep_size, 0)
        _, cost_new = expert_placement_search(held_out, new_rank_of, metadata.ep_size, 0)
        cost_old, cost_new = cost_old[:, 0].cpu(), cost_new[:, 0].cpu()
        better = cost_new * 100 <= cost_old * (100 - _SEARCH_MIN_GAIN_PERCENT)
        new_rank_of = new_rank_of.cpu().long()
        new_map = metadata.physical_to_logical_map_cpu.clone()
        update_layer_ids = []
        for i, layer_id in enumerate(layer_ids):
            if bool(better[i]) and not torch.equal(new_rank_of[i], slot_of[i] // num_local):
                new_map[layer_id] = _physical_to_logical_with_few_moves(
                    old_map[i], new_rank_of[i], num_local
                ).to(new_map.dtype)
                update_layer_ids.append(layer_id)
        checksum = int((new_map.long() * torch.arange(1, new_map.numel() + 1).view_as(new_map)).sum())
        if not _all_ranks_agree([checksum, len(update_layer_ids)]):
            logger.error("[EPLBManager] ranks disagree on the placement; nothing moved")
            return
        gain = 1.0 - float(cost_new[better].sum()) / max(float(cost_old[better].sum()), 1.0)
        if not update_layer_ids:
            logger.info(
                "[EPLBManager] placement search over %d passes: no layer gains %d%% "
                "on the passes left out (all layers: %.1f%%); nothing moved. time=%.3fs",
                load.shape[1],
                _SEARCH_MIN_GAIN_PERCENT,
                100.0 * (1.0 - float(cost_new.sum()) / max(float(cost_old.sum()), 1.0)),
                time.time() - time_start,
            )
            return
        # Without replicas every logical expert has one slot: the inverse of the
        # slot table. (init_by_mapping walks the table element by element.)
        device = metadata.physical_to_logical_map.device
        new_map_device = new_map.to(device)
        slots = torch.empty_like(new_map_device)
        slots.scatter_(
            1,
            new_map_device.long(),
            torch.arange(
                new_map.shape[1], device=device, dtype=new_map_device.dtype
            ).expand_as(new_map_device),
        )
        new_metadata = ExpertLocationMetadata._init_raw(
            ep_size=metadata.ep_size,
            physical_to_logical_map=new_map_device,
            logical_to_all_physical_map=slots.unsqueeze(-1).to(
                metadata.logical_to_all_physical_map.dtype
            ),
        )
        moved = int((new_map[update_layer_ids] != metadata.physical_to_logical_map_cpu[update_layer_ids]).sum())
        search_time = time.time() - time_start
        chunk_size = self._rebalance_layers_per_chunk or 1000000
        from sglang.srt.model_executor.model_runner_components.moe_ep_setup import (
            init_lplb_solvers,
        )

        for chunk_layer_ids in _chunk_list(update_layer_ids, chunk_size=chunk_size):
            if len(update_layer_ids) > chunk_size:
                yield
            update_expert_location_with_recovery(
                expert_location_updater=self._get_expert_location_updater(),
                model=self._get_model(),
                new_expert_location_metadata=new_metadata,
                update_layer_ids=chunk_layer_ids,
                tp_rank=get_parallel().tp_rank,
                expert_backup_client=self._get_expert_backup_client(),
                update_weights_from_disk_callable=self._get_weight_updater().update_weights_from_disk,
                ep_dispatch_algorithm=get_exec().moe.ep_dispatch_algorithm,
                init_lplb_solvers_callable=lambda: init_lplb_solvers(
                    model_config=self._model_config
                ),
            )
        torch.get_device_module().synchronize()
        logger.info(
            "[EPLBManager] placement search over %d passes: %d layers updated, %d "
            "experts moved, busiest rank -%.1f%% on the passes left out. "
            "search=%.3fs total=%.3fs",
            load.shape[1],
            len(update_layer_ids),
            moved,
            100.0 * gain,
            search_time,
            time.time() - time_start,
        )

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


# Placement search on the expert load window: sweeps over the experts (each a
# full round of pairwise swaps), passes needed on each side of the fit /
# held-out split, and the gain on the held-out passes from which a layer takes
# its new placement (a move stalls serving for the copy: noise must not cause one).
_SEARCH_SWEEPS = 4
_SEARCH_MIN_PASSES = 4
_SEARCH_MIN_GAIN_PERCENT = 2


def _search_interval(base: int, searches: int) -> int:
    """Forward passes before the next placement search, after ``searches`` of them: from a
    sixteenth of the configured interval, doubling to eight times it."""
    if searches < 4:
        return max(base >> (4 - searches), 1)
    return base << min(searches - 4, 3)


def _physical_to_logical_with_few_moves(
    old_map: torch.Tensor, new_rank_of: torch.Tensor, num_local: int
) -> torch.Tensor:
    """A slot table for ``new_rank_of`` that keeps every staying expert in place.

    ``old_map[slot]`` is the logical expert of a slot (rank ``slot // num_local``).
    The slots vacated on a rank are filled with its newcomers in ascending order.
    """
    new_map = old_map.clone()
    old_rank_of_slot = torch.arange(old_map.numel()) // num_local
    leaving = new_rank_of[old_map] != old_rank_of_slot
    slot_of = torch.empty_like(old_map)
    slot_of[old_map] = torch.arange(old_map.numel())
    for rank in range(old_map.numel() // num_local):
        free_slots = torch.nonzero(leaving & (old_rank_of_slot == rank)).flatten()
        arriving = torch.nonzero(
            (new_rank_of == rank) & (slot_of // num_local != rank)
        ).flatten()
        assert free_slots.numel() == arriving.numel()
        new_map[free_slots] = arriving
    return new_map


def _all_ranks_agree(values: List[int]) -> bool:
    """Whether every rank of the TP group holds the same integers."""
    from sglang.srt.distributed.parallel_state import get_tp_group

    group = get_tp_group()
    if group.world_size == 1:
        return True
    probe = torch.tensor([v for value in values for v in (value, -value)])
    dist.all_reduce(probe, op=dist.ReduceOp.MAX, group=group.cpu_group)
    return bool((probe[0::2] == -probe[1::2]).all())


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
