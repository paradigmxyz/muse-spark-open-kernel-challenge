"""SM90 NVFP4 route outputs pushed to their SP token owners (EP size equals TP size).

Each route is written once. After the barrier, combine uses fixed-k-order FP32 sums and
one BF16 rounding. The next routing all-gather fences buffer reuse on every rank."""

from __future__ import annotations

from typing import Optional

import torch

from sglang.srt.layers.layernorm_sp import SymmetricRows, nvlink_mesh


class SpPushCombine(SymmetricRows):

    def applies(self, experts, expert_input_shard: torch.Tensor) -> bool:
        from sglang.srt.layers.moe import nvfp4_w4a16_sm90

        rows, width = expert_input_shard.shape
        return (
            getattr(experts, "w13_sm90_codes", None) is not None
            and rows <= self.max_rows
            and width == self.hidden_size
            and expert_input_shard.dtype == self.buffer.dtype
            and nvfp4_w4a16_sm90.pushes_rows(rows * self.world_size)
        )

    def experts_and_combine(
        self,
        experts,
        topk_ids: torch.Tensor,
        topk_scores_shard: torch.Tensor,
        routes: Optional[tuple] = None,
        x_sorted: Optional[torch.Tensor] = None,
        hidden_states: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        from sglang.srt.layers.moe import nvfp4_w4a16_sm90

        rows, top_k = topk_scores_shard.shape
        assert (
            top_k == self.rows_per_token and topk_ids.shape[0] == rows * self.world_size
        )
        shard_routes = rows * top_k
        nvfp4_w4a16_sm90.expert_outputs(
            experts,
            hidden_states,
            topk_ids,
            routes=routes,
            x_sorted=x_sorted,
            push=(self.ptr_table, shard_routes),
        )
        # System-scope release / acquire: every rank's rows for this rank's tokens have landed.
        self.barrier(0)
        received = self.buffer[:shard_routes].view(rows, top_k, self.hidden_size)
        return experts.post_norm_weighted_sum(
            received, topk_scores_shard, experts.post_expert_norm, all_routes=True
        )


_push_combine: Optional[SpPushCombine] = None


def enable(*, tp_group, top_k: int, hidden_size: int, dtype: torch.dtype) -> bool:
    """Set up the receive buffer (collective: every TP rank at model init); False without a full NVLink mesh."""
    from sglang.srt.runtime_context import max_prefill_buffer_tokens

    global _push_combine
    max_tokens = max_prefill_buffer_tokens()
    if not nvlink_mesh(tp_group, "SM90 SP MoE push combine"):
        return False
    _push_combine = SpPushCombine(
        tp_group.device_group, max_tokens, top_k, hidden_size, dtype
    )
    return True


def push_combine() -> Optional[SpPushCombine]:
    return _push_combine
