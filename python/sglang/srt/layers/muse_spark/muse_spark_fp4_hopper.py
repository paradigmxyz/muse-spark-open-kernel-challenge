"""Muse Spark NVFP4 experts on Hopper with expert parallelism: the fast path.

- Weights: the packed FP4 words get their code bits moved to the bf16 fields at
  load (``place_fp4_marlin_words``), which shortens every kernel's decode. Same
  values.
- Alignment: an expert's rows go to blocks of the size its own load calls for
  (``moe_align_tiered``), not to one size for the whole batch.
- Kernels: 8-row blocks on ``nvfp4_small_gemm``, full and large blocks on
  ``hopper_nvfp4_wide_gemm``, 16-row blocks on Marlin. All of them form the same
  bf16 products, accumulate in FP32 and round once, as Marlin does; they differ
  from it (and from each other) only in the order of the FP32 additions.
- Batches whose experts fill large blocks can be balanced across ranks
  (``muse_spark_ep_balance``).
"""

from __future__ import annotations

import contextlib
from typing import NamedTuple, Optional, Tuple

import torch
from torch import nn

from sglang.kernels.ops.layernorm.norm import (
    is_supported_jit_rmsnorm_hidden_size,
    rmsnorm,
)
from sglang.kernels.ops.moe.hopper_nvfp4_wide_gemm import (
    BLOCK_ROWS as WIDE_BLOCK_ROWS,
)
from sglang.kernels.ops.moe.hopper_nvfp4_wide_gemm import (
    LARGE_BLOCK_ROWS as WIDE_LARGE_BLOCK_ROWS,
)
from sglang.kernels.ops.moe.hopper_nvfp4_wide_gemm import (
    NARROWEST_ROWS as WIDE_NARROWEST_ROWS,
)
from sglang.kernels.ops.moe.hopper_nvfp4_wide_gemm import (
    hopper_nvfp4_wide_gemm,
    hopper_nvfp4_wide_gemm_supported,
)
from sglang.kernels.ops.moe.nvfp4_small_gemm import BLOCK_ROWS as SMALL_BLOCK_ROWS
from sglang.kernels.ops.moe.nvfp4_small_gemm import (
    nvfp4_small_gemm,
    nvfp4_small_gemm_supported,
)
from sglang.srt.layers.muse_spark.muse_spark_ep_balance import HelpedRoutes

_WIDE_BLOCK_SIZES = (WIDE_BLOCK_ROWS, WIDE_LARGE_BLOCK_ROWS)
# Marlin's tile for the lower tier of a mixed batch once experts average a block
# of the small kernel.
_MARLIN_TIER_ROWS = 16


class HopperRoutes(NamedTuple):
    """Routes mapped to local experts and block-aligned for the expert GEMMs."""

    local_topk_ids: torch.Tensor
    # One (block rows, sorted_token_ids, expert_ids, num_tokens_post_padded)
    # per GEMM launch.
    tiers: tuple
    # In a mixed batch (a lower tier and the wide kernel's): local_topk_ids with
    # the wide tier's routes at -1 as well (the routes another kernel activates).
    lower_topk_ids: Optional[torch.Tensor] = None
    # With expert balancing (the alignment then numbers the experts this rank
    # helps with after its own): the plan and this rank's slots; the alignment's
    # blocks of the rank's own experts and those of its slots, each a
    # ``[padded tokens, inactive blocks]`` pair and the most blocks it can
    # name; and the rank's own expert per route as without help.
    helped: Optional[HelpedRoutes] = None
    helped_split: Optional[Tuple[Tuple[torch.Tensor, int], ...]] = None
    owned_topk_ids: Optional[torch.Tensor] = None

    def tensors(self) -> tuple[torch.Tensor, ...]:
        extra = tuple(
            t
            for t in (self.lower_topk_ids, self.owned_topk_ids)
            + (self.helped or ())
            + tuple(part for part, _ in self.helped_split or ())
            if t is not None
        )
        return (
            (self.local_topk_ids,)
            + tuple(t for tier in self.tiers for t in tier[1:])
            + extra
        )


class HopperFp4ExpertsMixin:
    """The fast path of ``MuseSpark1xFp4Experts`` (its weights, sizes and expert
    map are the host class's)."""

    # Set at load by ``enable_hopper_path``.
    uses_hopper_path = False
    # A stream that is idle while the experts run; the model shares one.
    wide_stream = None
    # Set by setup_expert_balance when ranks may help each other.
    ep_balance = None
    _marlin_workspace = None

    def hopper_path_supported(self) -> bool:
        """Whether this module can take the fast path: an expert map (expert
        parallelism), bf16 activations and the kernels for its shapes."""
        return (
            self._expert_map is not None
            and self.w13_weight_scale_2.dtype == torch.bfloat16
            and hopper_nvfp4_wide_gemm_supported(
                self.hidden_size, self.intermediate_size_per_partition
            )
            and nvfp4_small_gemm_supported(
                self.hidden_size, self.intermediate_size_per_partition
            )
        )

    def enable_hopper_path(self) -> None:
        """Called once the weights hold placed FP4 words."""
        from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace

        self.register_buffer(
            "_hopper_expert_map",
            torch.cat((self._expert_map, self._expert_map.new_full((1,), -1))),
            persistent=False,
        )
        self._marlin_workspace = marlin_make_workspace(
            self.w13_weight.device, max_blocks_per_sm=4
        )
        self.uses_hopper_path = True

    def balances_across_ranks(self) -> bool:
        """Whether these experts can take part in expert balancing."""
        return self.uses_hopper_path

    def normalize_input(
        self, hidden_states: torch.Tensor, pre_expert_norm: nn.Module
    ) -> torch.Tensor:
        """The pre-expert RMSNorm of a BF16 expert input (the Marlin path)."""
        weight = self._pre_norm_weight(pre_expert_norm)
        if (
            weight is None
            or not hidden_states.is_cuda
            or hidden_states.dtype != weight.dtype
            or hidden_states.dim() != 2
            or not is_supported_jit_rmsnorm_hidden_size(hidden_states.shape[-1])
        ):
            return pre_expert_norm(hidden_states)
        output = torch.empty_like(hidden_states)
        rmsnorm(hidden_states, weight, output, pre_expert_norm.eps)
        return output

    def prepare_routes(self, topk_ids: torch.Tensor) -> HopperRoutes:
        """Map routes to local experts and block-align them."""
        from sglang.kernels.ops.moe.moe_align_tiered import (
            moe_align_tiered,
            moe_align_tiered_max_tokens,
        )

        num_tokens, topk = topk_ids.shape
        topk_ids = topk_ids.to(torch.int32).contiguous()
        num_routes = num_tokens * topk
        tiered = 1 < num_tokens <= moe_align_tiered_max_tokens(self.num_local_experts)
        all_wide = (
            self._experts_average_blocks(num_routes, WIDE_NARROWEST_ROWS, 2)
            or num_tokens > 1
            and not tiered
        )
        if tiered:
            if all_wide:
                block_sizes = (WIDE_BLOCK_ROWS,)
            elif num_routes / self.num_local_experts / SMALL_BLOCK_ROWS < 0.9:
                block_sizes = (SMALL_BLOCK_ROWS,)
            else:
                lower = (
                    _MARLIN_TIER_ROWS
                    if self._experts_average_blocks(num_routes, SMALL_BLOCK_ROWS, 1)
                    else SMALL_BLOCK_ROWS
                )
                block_sizes = (lower, WIDE_BLOCK_ROWS)
            mixed = len(block_sizes) > 1
            local_topk_ids, aligned, *lower_topk_ids = moe_align_tiered(
                topk_ids,
                self.num_local_experts,
                block_sizes,
                self.local_expert_offset,
                with_lower_ids=mixed,
            )
            tiers = tuple((size, *tier) for size, tier in zip(block_sizes, aligned))
            return HopperRoutes(
                local_topk_ids, tiers, lower_topk_ids[0] if mixed else None
            )

        large_blocks = all_wide and self._experts_average_blocks(
            num_routes, WIDE_LARGE_BLOCK_ROWS, 1
        )
        balance = self.ep_balance if large_blocks else None
        helped = owned_topk_ids = None
        num_aligned_experts = self.num_local_experts
        if balance is not None:
            local_topk_ids, helped = balance.assign(topk_ids, WIDE_LARGE_BLOCK_ROWS)
            num_aligned_experts += balance.num_slots
            owned_topk_ids = self._hopper_expert_map[topk_ids].contiguous()
        else:
            local_topk_ids = self._hopper_expert_map[topk_ids].contiguous()
        if num_tokens == 1 and topk <= 32:
            from sglang.kernels.ops.moe.moe_align_single_token import (
                moe_align_single_token,
            )

            block_rows = SMALL_BLOCK_ROWS
            aligned = moe_align_single_token(
                local_topk_ids, block_rows, return_inactive_prefix_count=True
            )
        else:
            from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size

            block_rows = WIDE_LARGE_BLOCK_ROWS if large_blocks else WIDE_BLOCK_ROWS
            if not all_wide:
                block_rows = SMALL_BLOCK_ROWS
            aligned = moe_align_block_size(
                local_topk_ids,
                block_rows,
                num_aligned_experts,
                return_inactive_prefix_count=True,
                rank_inactive_routes=False,
            )
        helped_split = None
        if balance is not None:
            _, expert_ids, counts = aligned
            helped_split = balance.split(expert_ids, counts, block_rows)
        return HopperRoutes(
            local_topk_ids,
            ((block_rows, *aligned),),
            helped=helped,
            helped_split=helped_split,
            owned_topk_ids=owned_topk_ids,
        )

    def _experts_average_blocks(
        self, num_routes: int, block_rows: int, blocks: int
    ) -> bool:
        """Whether the experts of all ranks average ``blocks`` blocks of routes."""
        num_experts = self._expert_map.numel()
        return num_routes >= blocks * num_experts * block_rows

    def _hopper_expert_outputs(
        self,
        hidden_states: torch.Tensor,
        topk_scores: torch.Tensor,
        topk_ids: torch.Tensor,
        prepared_routes: Optional[HopperRoutes] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Outputs ``[tokens, top_k, hidden]`` of this rank's routes (other slots are
        undefined; the finalization skips them) and the local expert per route."""
        hidden_states = hidden_states.contiguous()
        routes = prepared_routes
        if routes is None:
            routes = self.prepare_routes(topk_ids)
        if routes.lower_topk_ids is not None:
            outputs = self._mixed_batch(hidden_states, topk_scores, routes)
        elif routes.tiers[0][0] in _WIDE_BLOCK_SIZES:
            outputs = self._wide_batch(hidden_states, routes)
        else:
            outputs = self._small_batch(hidden_states, routes)
        num_tokens, topk = topk_ids.shape
        local_topk_ids = (
            routes.local_topk_ids if routes.helped is None else routes.owned_topk_ids
        )
        return outputs.view(num_tokens, topk, -1), local_topk_ids

    def _w13(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.w13_weight, self.w13_weight_scale, self.w13_weight_scale_2

    def _w2(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.w2_weight, self.w2_weight_scale, self.w2_weight_scale_2

    @staticmethod
    def _rows(like: torch.Tensor, rows: int, columns: int) -> torch.Tensor:
        return torch.empty((rows, columns), device=like.device, dtype=like.dtype)

    def _expert_gemm(
        self,
        tier: tuple,
        a: torch.Tensor,
        c: torch.Tensor,
        weights: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        top_k: int,
        topk_weights: Optional[torch.Tensor] = None,
        rung: bool = False,
        **wide_options,
    ) -> None:
        """One GEMM launch over a tier's blocks, on the kernel for their size."""
        block_rows, sorted_token_ids, expert_ids, num_post_padded = tier
        if block_rows in _WIDE_BLOCK_SIZES:
            hopper_nvfp4_wide_gemm(
                a,
                c,
                *weights,
                sorted_token_ids,
                expert_ids,
                num_post_padded,
                top_k,
                block_rows=block_rows,
                **wide_options,
            )
            return
        if block_rows == SMALL_BLOCK_ROWS:
            nvfp4_small_gemm(
                a,
                c,
                *weights,
                sorted_token_ids,
                expert_ids,
                num_post_padded,
                top_k,
                rung=rung,
            )
            return
        from sgl_kernel.scalar_type import scalar_types

        from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm

        weight, scale, scale_2 = weights
        moe_wna16_marlin_gemm(
            a,
            c,
            weight,
            None,
            scale,
            scale_2,
            None,
            None,
            None,
            self._marlin_workspace,
            sorted_token_ids,
            expert_ids,
            num_post_padded,
            topk_weights,
            moe_block_size=block_rows,
            top_k=top_k,
            mul_topk_weights=False,
            is_ep=False,
            b_q_type=scalar_types.float4_e2m1f,
            size_m=a.shape[0],
            size_n=c.shape[1],
            size_k=a.shape[1],
            is_k_full=True,
            use_atomic_add=False,
            use_fp32_reduce=True,
            is_zp_float=False,
            expert_ids_are_sorted=True,
            has_inactive_prefix_count=True,
            fp4_placed=True,
        )

    def _small_batch(
        self, hidden_states: torch.Tensor, routes: HopperRoutes
    ) -> torch.Tensor:
        """Experts hold a few rows each: one tier of small blocks."""
        from sglang.kernels.ops.activation.activation import silu_and_mul

        (tier,) = routes.tiers
        num_routes = routes.local_topk_ids.numel()
        topk = routes.local_topk_ids.shape[1]
        size_k = hidden_states.shape[1]
        size_n = self.intermediate_size_per_partition
        activated = self._rows(hidden_states, num_routes, size_n)
        buffer = self._rows(hidden_states, num_routes, max(2 * size_n, size_k))
        gate_up = buffer.view(-1)[: num_routes * 2 * size_n].view(-1, 2 * size_n)
        outputs = buffer.view(-1)[: num_routes * size_k].view(-1, size_k)
        self._expert_gemm(tier, hidden_states, gate_up, self._w13(), topk)
        silu_and_mul(
            gate_up, activated, expert_ids=routes.local_topk_ids.view(-1), expert_step=1
        )
        self._expert_gemm(tier, activated, outputs, self._w2(), 1)
        return outputs

    def _mixed_batch(
        self,
        hidden_states: torch.Tensor,
        topk_scores: torch.Tensor,
        routes: HopperRoutes,
    ) -> torch.Tensor:
        """A lower tier (small or Marlin blocks) and the wide tier."""
        from sglang.kernels.ops.activation.activation import silu_and_mul

        lower, wide = routes.tiers
        num_routes = routes.local_topk_ids.numel()
        topk = routes.local_topk_ids.shape[1]
        size_k = hidden_states.shape[1]
        size_n = self.intermediate_size_per_partition
        topk_weights = topk_scores.to(torch.float32).contiguous()
        activated = self._rows(hidden_states, num_routes, size_n)
        gate_up = self._rows(hidden_states, num_routes, 2 * size_n)
        outputs = self._rows(hidden_states, num_routes, size_k)
        wide_stream = self.wide_stream
        main_stream = torch.cuda.current_stream() if wide_stream is not None else None

        def on_wide_stream():
            if wide_stream is None:
                return contextlib.nullcontext()
            return torch.cuda.stream(wide_stream)

        if wide_stream is not None:
            wide_stream.wait_stream(main_stream)
        self._expert_gemm(
            lower, hidden_states, gate_up, self._w13(), topk, topk_weights, rung=True
        )
        with on_wide_stream():
            self._expert_gemm(
                wide, hidden_states, activated, self._w13(), topk, silu_and_mul=True
            )
        silu_and_mul(
            gate_up, activated, expert_ids=routes.lower_topk_ids.view(-1), expert_step=1
        )
        self._expert_gemm(
            lower, activated, outputs, self._w2(), 1, topk_weights, rung=True
        )
        with on_wide_stream():
            self._expert_gemm(wide, activated, outputs, self._w2(), 1)
        if wide_stream is not None:
            main_stream.wait_stream(wide_stream)
        return outputs

    def _wide_batch(
        self, hidden_states: torch.Tensor, routes: HopperRoutes
    ) -> torch.Tensor:
        """Every row on the wide kernel: GEMM with the activation, GEMM."""
        ((block_rows, sorted_token_ids, expert_ids, counts),) = routes.tiers
        num_routes = routes.local_topk_ids.numel()
        topk = routes.local_topk_ids.shape[1]
        block_order = block_rows == WIDE_LARGE_BLOCK_ROWS
        activated = self._rows(
            hidden_states,
            block_rows * expert_ids.numel() if block_order else num_routes,
            self.intermediate_size_per_partition,
        )
        outputs = self._rows(hidden_states, num_routes, hidden_states.shape[1])

        def first_gemm(counts, **options):
            self._expert_gemm(
                (block_rows, sorted_token_ids, expert_ids, counts),
                hidden_states,
                activated,
                self._w13(),
                topk,
                silu_and_mul=True,
                out_in_block_order=block_order,
                **options,
            )

        def second_gemm(counts, **options):
            self._expert_gemm(
                (block_rows, sorted_token_ids, expert_ids, counts),
                activated,
                outputs,
                self._w2(),
                1,
                rows_in_block_order=block_order,
                **options,
            )

        if routes.helped is None:
            first_gemm(counts)
            second_gemm(counts)
            return outputs

        balance = self.ep_balance
        (own, own_blocks), (slots, slot_blocks) = routes.helped_split
        w13_slots = dict(pulled=balance.pulled("w13"))
        w2_slots = dict(pulled=balance.pulled("w2"))
        wide_stream = self.wide_stream
        main_stream = torch.cuda.current_stream() if wide_stream is not None else None
        if wide_stream is not None:
            wide_stream.wait_stream(main_stream)
        with (
            torch.cuda.stream(wide_stream)
            if wide_stream is not None
            else contextlib.nullcontext()
        ):
            balance.pull(routes.helped)
        first_gemm(own, max_blocks=own_blocks, **w13_slots)
        if wide_stream is not None:
            main_stream.wait_stream(wide_stream)
        first_gemm(slots, max_blocks=slot_blocks, **w13_slots)
        second_gemm(slots, max_blocks=slot_blocks, **w2_slots)
        balance.push(
            routes.helped, sorted_token_ids, expert_ids, counts, outputs, block_rows
        )
        second_gemm(own, max_blocks=own_blocks, **w2_slots)
        balance.collect(routes.helped, outputs, block_rows)
        return outputs
