"""Muse Spark SP prefill o_proj with a gathered weight (AF), Hopper.

From MIN_ROWS tokens per pass, layer L's o_proj (L >= 1) runs as an all-to-all of its attention output plus one
full-K GEMM (layernorm_sp.af_o_proj) instead of the point-to-point matmul + reduce-scatter; both leave this rank's
[M / tp, hidden] rows. Layer L's full W_o is pulled through peer copy engines on a side stream started just before layer L-1's expert
kernel (or dense MLP), so it runs beside the experts, and the main stream waits for it just before layer L's
attention. The wait sits there because breakable prefill graphs run attention eagerly: a side stream still forked
across an attention call fails capture. Layer 0 has no previous layer to hide its gather behind and keeps the
reduce-scatter, as do passes below MIN_ROWS.

One full-W_o buffer is enough: layer L+1's gather is ordered after everything queued on the main stream when it
starts, which includes layer L's af_o_proj.
"""
from __future__ import annotations

from typing import List, Optional

import torch

from sglang.srt.layers.layernorm_sp import OProjWeightGather, af_o_proj
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.common import ceil_align, print_info_once

# Peer weight copies are hidden by expert work from this pass size onward;
# below it, keep the existing projection and reduce-scatter path.
MIN_ROWS = 4096


class OProjGatherSchedule:
    """One full-W_o buffer and the layer whose cyclic peer gather is in flight or ready."""

    def __init__(self, *, o_projs: List[torch.nn.Module], tp_group):
        shard = o_projs[0].weight
        self._tp_size = tp_group.world_size
        full_shape = (shard.shape[0], shard.shape[1] * self._tp_size)
        self._o_projs = o_projs
        self._gather = OProjWeightGather(tp_group)
        self._w_full = None
        try:
            self._w_full = torch.empty(full_shape, dtype=shard.dtype, device=shard.device)
        except torch.OutOfMemoryError:
            pass
        self.available = self._gather._all_ok(self._w_full is not None)
        if self.available:
            self.available = self._gather.prepare([linear.weight for linear in o_projs])
        self._active = False
        self._pending: Optional[int] = None
        self._ready: Optional[int] = None

    def begin_pass(self, *, sp_active: bool, num_tokens: int) -> None:
        self._active = sp_active and num_tokens >= MIN_ROWS
        self._pending = self._ready = None
        if self._active:
            print_info_once(f"SP o_proj with a gathered weight in use (from {MIN_ROWS} rows)")

    def start_next(self, layer_idx: int) -> None:
        """Start layer_idx + 1's gather; called just before layer_idx's experts (or dense MLP)."""
        if self._active and layer_idx + 1 < len(self._o_projs):
            self._pending = layer_idx + 1
            self._gather.start(self._o_projs[layer_idx + 1].weight, self._w_full)

    def before_attention(self, layer_idx: int) -> None:
        if self._pending == layer_idx:
            self._gather.wait()
            self._pending, self._ready = None, layer_idx

    def o_proj(self, layer_idx: int, attn_out: torch.Tensor) -> Optional[torch.Tensor]:
        """This rank's o_proj rows through AF, or None when this layer keeps the reduce-scatter."""
        if self._ready != layer_idx:
            return None
        self._ready = None
        x = attn_out.contiguous()
        padded = ceil_align(x.shape[0], self._tp_size)
        if padded != x.shape[0]:
            x = torch.nn.functional.pad(x, (0, 0, 0, padded - x.shape[0]))
        return af_o_proj(x, self._w_full)


def _eligible_projections(o_projs, *, gather_group, actual_tp_group, row_linear_type,
                unquantized_type, bf16_dtype):
    """Load-time checks. Caller must MIN-reduce on actual TP before AF setup.

    Identity intentionally rejects equivalent-but-distinct coordinators. It is
    sufficient for ordinary TP, where attention TP aliases the TP coordinator.
    No collectives, allocation, tensor reads or topology repair occurs here.
    """
    group = actual_tp_group
    if group is None or gather_group is not group or not o_projs:
        return False
    world = getattr(group, 'world_size', None)
    ranks = getattr(group, 'ranks', ())
    rank = getattr(group, 'rank_in_group', None)
    if (type(world) is not int or world <= 1 or len(ranks) != world
            or len(set(ranks)) != world or type(rank) is not int
            or not 0 <= rank < world or ranks[rank] != getattr(group, 'rank', None)
            or getattr(group, 'device_group', None) is None
            or getattr(group, 'cpu_group', None) is None):
        return False
    common = None
    for linear in o_projs:
        if (not isinstance(linear, row_linear_type)
                or linear.tp_group is not group
                or linear._sp_matmul != 'p2p_rs' or linear.bias is not None
                or not linear.input_is_parallel
                or not isinstance(linear.quant_method, unquantized_type)):
            return False
        inp, out, part = linear.input_size, linear.output_size, linear.input_size_per_partition
        if (any(type(v) is not int or v <= 0 for v in (inp, out, part))
                or inp != part * world):
            return False
        w = linear.weight
        if (tuple(w.shape) != (out, part) or w.dtype != bf16_dtype
                or not w.is_cuda or not w.is_contiguous()
                or getattr(w, 'input_dim', None) != 1
                or getattr(w, 'output_dim', None) != 0):
            return False
        layout = (tuple(w.shape), w.dtype, w.device)
        if common is not None and layout != common:
            return False
        common = layout
    return True


def _eligibility_consensus(eligible: bool, tp_group) -> bool:
    import torch.distributed as dist

    flag = torch.tensor([int(eligible)], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=tp_group.cpu_group)
    return bool(flag.item())


def build(layers, *, tp_group) -> Optional[OProjGatherSchedule]:
    """Use AF only for ordinary global-TP contiguous BF16 column shards."""
    actual_tp_group = get_parallel().tp_group
    o_projs = [layer.self_attn.o_proj for layer in layers]
    eligible = False
    try:
        from sglang.srt.layers.linear import RowParallelLinear
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

        eligible = _eligible_projections(
            o_projs, gather_group=tp_group, actual_tp_group=actual_tp_group,
            row_linear_type=RowParallelLinear, unquantized_type=UnquantizedLinearMethod,
            bf16_dtype=torch.bfloat16,
        )
    except Exception:
        pass
    # Even an empty/unsupported local projection list enters the same global
    # consensus. A rank-local return here could strand peers during preparation.
    if not _eligibility_consensus(eligible, actual_tp_group):
        return None
    schedule = OProjGatherSchedule(o_projs=o_projs, tp_group=tp_group)
    if not schedule.available:
        print_info_once("SP o_proj CE weight mapping unavailable; keeping the reduce-scatter path")
        return None
    for layer in layers:
        layer.self_attn.o_proj_gather = schedule
        layer.o_proj_gather = schedule
        if layer.is_moe_layer:
            layer.mlp.o_proj_gather = schedule
    return schedule
