"""Gather only expert-routed rows from symmetric NVLink buffers.

Routing all-gather/exchange precedes the align and fences reuse: a rank cannot overwrite
its rows until every peer has consumed the previous rows."""

from __future__ import annotations

from typing import Optional

import torch

from sglang.srt.layers.layernorm_sp import SymmetricRows, nvlink_mesh
from sglang.srt.utils.common import ceil_align

PEER_GATHER_MIN_TOKENS = 1536
ROUTING_PUSH_MIN_TOKENS = 2048


class RoutingExchange(SymmetricRows):
    """``all_gather_routing`` as one-shot NVLink pushes plus one barrier, which fences buffer reuse like the
    all-gather; layer i uses half i % 2, so a peer pushes into a half only after every rank has read it."""

    def __init__(self, group, max_tokens: int, top_k: int):
        super().__init__(group, max_tokens, 2 * group.size(), 2 * top_k, torch.int32)

    def applies(self, topk_ids) -> bool:
        rows, top_k = topk_ids.shape
        return (
            rows * self.world_size >= ROUTING_PUSH_MIN_TOKENS
            and rows <= self.max_rows
            and 2 * top_k == self.hidden_size
        )

    def all_gather(self, packed: torch.Tensor, layer_idx: int) -> torch.Tensor:
        from sglang.kernels.ops.communication.sp_one_shot import push

        rows, width = packed.shape
        start = (layer_idx % 2) * self.world_size * self.max_rows
        offset = (start + self.rank * rows) * width
        push(self, packed, offset)
        self.barrier(0)  # every rank's routing is in every buffer
        return self.buffer[start : start + self.world_size * rows]


class SpPeerRows(SymmetricRows):

    routing: RoutingExchange  # set by enable

    def all_gather_routing(self, group, topk_ids, topk_scores, layer_idx: int):
        top_k = topk_ids.shape[1]
        packed = torch.cat((topk_ids, topk_scores.view(torch.int32)), dim=1)
        if self.routing.applies(topk_ids):
            out = self.routing.all_gather(packed, layer_idx)
        else:
            out = packed.new_empty((packed.shape[0] * group.world_size, 2 * top_k))
            group.all_gather_into_tensor(out, packed)
        return out[:, :top_k], out[:, top_k:].view(topk_scores.dtype)

    def applies(self, x_shard, topk_ids, topk_scores, experts) -> bool:
        """Whether this call reads its rows from the peers (static per shape, same on every rank)."""
        rows, width = x_shard.shape
        return (
            rows * self.world_size >= PEER_GATHER_MIN_TOKENS
            and topk_ids.dtype == torch.int32
            and topk_scores.dtype.itemsize == 4
            and rows <= self.max_rows
            and width == self.hidden_size
            and x_shard.dtype == self.buffer.dtype
            and getattr(experts, "use_marlin", False)
            and getattr(experts, "w13_sm90_codes", None) is not None
        )

    def sorted_rows(
        self, x_shard, topk_ids, experts, pre_expert_norm, side_stream
    ) -> tuple[tuple, torch.Tensor]:
        """(routes, x_sorted) for the all-gathered ``topk_ids``, from every rank's ``x_shard`` (normed on the
        way). Collective; call right after the routing all-gather (the reuse fence)."""
        from sglang.srt.layers.moe import ep_prefill_relief, nvfp4_w4a16_sm90

        rows = x_shard.shape[0]
        main_stream = torch.cuda.current_stream()
        side_stream.wait_stream(main_stream)
        with torch.cuda.stream(side_stream):
            routes = ep_prefill_relief.routes(
                experts, topk_ids, x_shard
            ) or nvfp4_w4a16_sm90.align(experts, topk_ids)
        staged = self.buffer[:rows]
        if pre_expert_norm is None:
            staged.copy_(x_shard)
        else:
            pre_expert_norm(x_shard.contiguous(), out=staged)
        self.barrier(0)  # every rank's rows are in its buffer
        main_stream.wait_stream(side_stream)
        if not torch.cuda.is_current_stream_capturing():
            for tensor in routes[:4]:
                tensor.record_stream(main_stream)
        num_rows = ceil_align(routes[1].numel(), routes[4])
        x_sorted = staged.new_empty((num_rows, self.hidden_size))
        return (*routes[:5], (self.ptr_table, rows), *routes[5:]), x_sorted


_peer_rows: Optional[SpPeerRows] = None


def enable(*, tp_group, hidden_size: int, dtype: torch.dtype, top_k: int) -> bool:
    """Set up the shared buffers (collective: every rank at model init); False without a full NVLink mesh."""
    from sglang.srt.runtime_context import (
        get_schedule,
        get_spec,
        max_prefill_buffer_tokens,
    )

    global _peer_rows
    verify_rows = (get_schedule().max_running_requests or 0) * (
        get_spec().speculative_num_draft_tokens or 1
    )
    max_tokens = max_prefill_buffer_tokens() + verify_rows
    if max_tokens < PEER_GATHER_MIN_TOKENS or not nvlink_mesh(
        tp_group, "SM90 SP MoE peer gather"
    ):
        return False
    _peer_rows = SpPeerRows(tp_group.device_group, max_tokens, 1, hidden_size, dtype)
    _peer_rows.routing = RoutingExchange(tp_group.device_group, max_tokens, top_k)
    return True


def peer_rows() -> Optional[SpPeerRows]:
    return _peer_rows
