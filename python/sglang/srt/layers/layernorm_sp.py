# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Megatron-style LayerNorm sequence parallelism (SP, arXiv:2205.05198).

Under pure tensor parallelism the row-parallel ``all_reduce`` is algebraically a
``reduce_scatter`` (g-bar) followed by an ``all_gather`` (g). Splitting it that
way lets the LayerNorm / residual regions run on sequence-sharded activations --
each rank holds 1/tp of the tokens -- which cuts the transient activation memory
of long-context prefill with no extra communication volume (all_reduce and
reduce_scatter+all_gather move the same bytes).

Everything SP lives here so the feature stays decoupled from model code and from
``dp_attention.py``:

  - which models opt in (the Qwen3-dense allowlist) and config validation,
  - the per-forward ``sp_active`` flag (a ForwardFlags bool) read at depth by the
    participant linears and the layer-boundary batch selector,
  - the entry-scatter / exit-gather collectives, and
  - the fused matmul + collective fast-paths for the participant linears.

SP runs for prefill (EXTEND) only and is off by default; with the flag off,
nothing in this module executes. A model whose SP experts run on all-gathered
rows (``SpFlags.gathered_experts``, no all-to-all dispatch) also runs it for MIXED
steps, but only on eager forwards larger than every captured prefill bucket.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import torch

from sglang.srt.runtime_context import (
    get_exec,
    get_flags,
    get_forward,
    get_parallel,
)
from sglang.srt.utils.common import ceil_align

logger = logging.getLogger(__name__)

# Architectures whose decoder layers route attention/MLP through
# layer boundaries with the standard participant linears, and for which SP
# has been validated. Other models reject --enable-layernorm-sp at construction.
# The mechanism is generic; extend the allowlist as families are validated.
MUSE_SP_ARCHITECTURES = frozenset({"MuseSparkForConditionalGeneration"})
SP_SUPPORTED_ARCHITECTURES = MUSE_SP_ARCHITECTURES | frozenset({"Qwen3ForCausalLM"})


def is_muse_spark_architecture(architecture: Optional[str]) -> bool:
    return architecture in MUSE_SP_ARCHITECTURES


def initialize_layernorm_sp(*, model_config) -> None:
    """Materialize ``flags.sp.enabled``; runs once per worker after distributed
    setup, alongside ``initialize_dp_attention``."""
    architectures = model_config.hf_config.architectures
    get_flags().sp.enabled = bool(
        get_parallel().enable_layernorm_sp
        and architectures
        and architectures[0] in SP_SUPPORTED_ARCHITECTURES
    )


def layernorm_sp_enabled() -> bool:
    return get_flags().sp.enabled


def runs_sp(forward_mode, num_tokens: Optional[int] = None) -> bool:
    """Whether this forward runs SP: an enabled model, prefill only.

    Code outside the CUDA-graph-captured region must use this and not
    ``get_forward().sp_active``: Python writes made inside that region do not
    re-execute on graph replay, so the flag is stale there.

    With gathered experts, MIXED steps qualify too (their decode rows are one-token
    rows like any other), ``num_tokens`` (the forward's unpadded token count) must
    exceed every captured prefill bucket (graphs hold the replicated path), and
    every all-reduce SP replaces must be one stock would run on NCCL.
    """
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    flags = get_flags().sp
    if not flags.enabled:
        return False
    if not flags.gathered_experts:
        return forward_mode == ForwardMode.EXTEND
    if forward_mode not in (ForwardMode.EXTEND, ForwardMode.MIXED):
        return False
    if num_tokens is None:
        raise ValueError("SP with gathered experts needs the forward's token count.")
    return num_tokens > _largest_captured_prefill_bucket() and (
        _replaced_all_reduces_use_nccl(num_tokens)
    )


def _replaced_all_reduces_use_nccl(num_tokens: int) -> bool:
    """SP turns the TP all-reduces of the attention, dense-MLP and expert outputs into
    reduce-scatters (NCCL's, or Torch's symmetric-memory one, which sums the bf16
    partials with torch.sum). Other all-reduce backends can be more precise than NCCL,
    whose bf16 rounding depends on its algorithm (e.g. the custom all-reduce
    accumulates in fp32), so SP runs only where these all-reduces use NCCL."""
    flags = get_flags().sp
    tp_group = get_parallel().tp_group
    return all(
        tp_group.all_reduce_uses_nccl(
            torch.empty(
                (num_tokens, width),
                dtype=flags.reduce_scatter_dtype,
                device=tp_group.device,
            )
        )
        for width in flags.reduce_scatter_widths
    )


def _largest_captured_prefill_bucket() -> int:
    """Token count of the largest prefill batch that may replay a CUDA graph, else 0."""
    from sglang.srt.model_executor.cuda_graph_config import Backend
    from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
        get_prefill_num_tokens_to_capture,
    )

    graph_config = get_exec().graph.cuda_graph_config
    prefill = graph_config.prefill if graph_config is not None else None
    if prefill is None or prefill.backend == Backend.DISABLED or not prefill.bs:
        return 0
    # The runner's own bound: buckets rounded up to the token-shard alignment.
    return max(get_prefill_num_tokens_to_capture(prefill.bs))


class _SPForwardState:
    """Real (unpadded) token count of the current SP forward.

    An instance attribute, not a ForwardFlags int slot: this is read inside
    torch.compile-traced linear code, where dynamo gives an attribute-source int
    automatic-dynamic, while a dict-slot int recompiles per sequence length.
    """

    num_tokens: int = 0


_sp_state = _SPForwardState()


def set_sp_num_tokens(num_tokens: int) -> None:
    _sp_state.num_tokens = num_tokens


def sp_num_tokens() -> int:
    return _sp_state.num_tokens


# --- entry scatter / exit gather (once per forward, at the boundary) ----------
def sp_entry_scatter(hidden_states: torch.Tensor) -> torch.Tensor:
    """Shard the replicated ``[M, h]`` hidden states along the token dim.

    Pads M up to a multiple of tp_size; the padding rows are dropped by the exit
    gather. The input is replicated across the TP group, so this is a local slice.
    """
    num_tokens = hidden_states.shape[0]
    set_sp_num_tokens(num_tokens)
    tp_group = get_parallel().tp_group
    tp_size = tp_group.world_size
    if tp_size == 1:
        return hidden_states
    padded = ceil_align(num_tokens, tp_size)
    if padded != num_tokens:
        hidden_states = torch.nn.functional.pad(
            hidden_states, (0, 0, 0, padded - num_tokens)
        )
    return hidden_states.tensor_split(tp_size)[tp_group.rank_in_group].contiguous()


def sp_exit_gather(hidden_states: torch.Tensor, num_tokens: int) -> torch.Tensor:
    """g: all-gather the per-rank shards back to the full sequence along dim 0,
    then narrow to ``num_tokens`` (dropping the entry-scatter padding)."""
    tp_group = get_parallel().tp_group
    tp_size = tp_group.world_size
    if tp_size == 1:
        return hidden_states[:num_tokens]
    hidden_states = hidden_states.contiguous()
    output = hidden_states.new_empty(
        (hidden_states.shape[0] * tp_size, *hidden_states.shape[1:])
    )
    tp_group.all_gather_into_tensor(output, hidden_states)
    return output[:num_tokens]


def maybe_exit_gather(
    *,
    hidden_states: torch.Tensor,
    hidden_states_before_norm: Optional[torch.Tensor],
    input_ids: Optional[torch.Tensor],
    forward_mode,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Undo the sequence sharding before the LM head, and leave the region.

    No-op unless this forward runs SP. The token count comes from ``input_ids``
    and the predicate from ``runs_sp``, so this stays correct on CUDA graph
    replay, where the writes made inside the captured region do not re-execute.
    """
    if input_ids is None or not runs_sp(forward_mode, num_tokens=input_ids.shape[0]):
        return hidden_states, hidden_states_before_norm
    num_tokens = input_ids.shape[0]
    hidden_states = sp_exit_gather(hidden_states, num_tokens=num_tokens)
    if hidden_states_before_norm is not None:
        hidden_states_before_norm = sp_exit_gather(
            hidden_states_before_norm, num_tokens=num_tokens
        )
    get_forward().set("sp_active", False)
    return hidden_states, hidden_states_before_norm


# --- fused matmul + collective fast-paths for the participant linears ---------
# Fused matmul+reduce-scatter (g-bar) and all-gather+matmul (g) overlap the
# collective with the GEMM. Availability is probed once at import; the fused ops
# register TP groups for symmetric memory on first use, so we only import the
# module to register the torch.ops.symm_mem namespace the probe checks.
try:
    import torch.distributed._symmetric_memory  # noqa: F401

    _HAS_TORCH_SYMM_MEM_FUSED = hasattr(
        torch.ops.symm_mem, "fused_matmul_reduce_scatter"
    ) and hasattr(torch.ops.symm_mem, "fused_all_gather_matmul")
except Exception:
    _HAS_TORCH_SYMM_MEM_FUSED = False

_tp_symm_mem_capable: Optional[bool] = None


def init_tp_symm_mem_capability() -> bool:
    """Decide once whether the TP group can use CUDA symmetric memory: Torch's fused
    ops exist and all ranks share one node with full NVLink and working P2P.

    A collective over the TP and world CPU groups; every rank must call it at the
    same point of initialization, before any symmetric-memory rendezvous. The ranks
    agree on the result (logical AND), so later collectives stay matched.
    """
    global _tp_symm_mem_capable
    if _tp_symm_mem_capable is None:
        tp_group = get_parallel().tp_group
        capable = tp_group.world_size > 1 and _tp_group_has_full_p2p(tp_group)
        capable = _all_ranks_agree(
            capable and _HAS_TORCH_SYMM_MEM_FUSED, tp_group.cpu_group
        )
        logger.info("TP symmetric memory for SP collectives: %s", capable)
        _tp_symm_mem_capable = capable
    return _tp_symm_mem_capable


def tp_symm_mem_capable() -> Optional[bool]:
    """init_tp_symm_mem_capability's result, or None if it has not run; no collective."""
    return _tp_symm_mem_capable


def _all_ranks_agree(value: bool, group) -> bool:
    flag = torch.tensor([int(value)], dtype=torch.int32)
    torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN, group=group)
    return bool(flag.item())


def _tp_group_has_full_p2p(tp_group) -> bool:
    """Whether every TP rank shares one node with full NVLink and working P2P, the
    checks the custom all-reduce makes, in phases every rank runs in the same order:
    the group's own collectives (same node, physical device ids) run only on
    conditions that hold for the whole group, and all ranks agree before can_p2p."""
    from sglang.srt.distributed.device_communicators.configs.custom_all_reduce_v2 import (
        get_supported_world_sizes,
    )
    from sglang.srt.distributed.device_communicators.custom_all_reduce_utils import (
        can_p2p,
        is_full_nvlink,
    )
    from sglang.srt.distributed.parallel_state import (
        get_world_group,
        in_the_same_node_as,
    )

    group, world_size = tp_group.cpu_group, tp_group.world_size
    full_nvlink = world_size in get_supported_world_sizes() and all(
        in_the_same_node_as(group, source_rank=0)
    )
    if full_nvlink:
        physical_ids = _gather_physical_device_ids(tp_group)
        full_nvlink = min(physical_ids) >= 0
        if full_nvlink:
            try:
                full_nvlink = is_full_nvlink(physical_ids, world_size)
            except Exception:  # e.g. NVML failing on this rank only
                full_nvlink = False
    # can_p2p may run a world-group barrier on its first call (a cold P2P cache), so
    # every rank of the world enters it or none does.
    if not _all_ranks_agree(full_nvlink, get_world_group().cpu_group):
        return False
    return can_p2p(torch.distributed.get_rank(group=group), world_size)


def _gather_physical_device_ids(tp_group) -> list[int]:
    """Every TP rank's physical CUDA device index (-1 where it cannot be read)."""
    try:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        device_ids = (
            [int(d) for d in visible.split(",")]
            if visible
            else list(range(torch.cuda.device_count()))
        )
        physical_id = device_ids[tp_group.device.index]
    except (ValueError, IndexError):  # e.g. UUIDs in CUDA_VISIBLE_DEVICES
        physical_id = -1
    gathered = [torch.zeros(1, dtype=torch.int32) for _ in range(tp_group.world_size)]
    torch.distributed.all_gather(
        gathered,
        torch.tensor([physical_id], dtype=torch.int32),
        group=tp_group.cpu_group,
    )
    return [int(t) for t in gathered]


def sp_fused_matmul_eligible(linear) -> bool:
    """Whether the selected fused matmul+collective path applies.

    Muse Spark selects CUTLASS on Blackwell and elsewhere the Torch
    symmetric-memory path only if its TP group is capable
    (init_tp_symm_mem_capability); other models keep the Torch path. Both require
    an unquantized, bias-free bf16/fp16 linear. The decision depends only on
    static layer properties and is identical across TP ranks.
    """
    use_torch_symm_mem = _HAS_TORCH_SYMM_MEM_FUSED and getattr(
        linear, "_sp_use_torch_symm_mem", True
    )
    if (
        not (use_torch_symm_mem or getattr(linear, "_sp_use_cutlass", False))
        or linear.bias is not None
    ):
        return False
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    if not isinstance(linear.quant_method, UnquantizedLinearMethod):
        return False
    return linear.weight.dtype in (torch.bfloat16, torch.float16)


def column_parallel_g_matmul(
    linear, input_parallel: torch.Tensor, bias
) -> torch.Tensor:
    """Megatron SP g for a ColumnParallelLinear participant (qkv / gate_up).

    The input is this rank's sequence shard ``[M_pad/tp, K]``; all-gather it back
    to the full sequence, matmul, and narrow to the real token count (recorded at
    the entry scatter). Eligible Muse Spark layers on Blackwell use one CUTLASS
    GEMM with tile-gated all-gather; other eligible layers use Torch's
    symmetric-memory fused all-gather + matmul.
    """
    num_tokens = sp_num_tokens()
    if sp_fused_matmul_eligible(linear):
        if getattr(linear, "_sp_use_cutlass", False):
            from sglang.kernels.ops.communication.sp_collective_gemm import (
                all_gather_matmul,
            )
            from sglang.srt.layers.communication.sp_collective_gemm_workspace import (
                sp_collective_gemm_workspace,
            )

            return all_gather_matmul(
                input_parallel.contiguous(),
                linear.weight,
                get_parallel().tp_group.device_group,
                workspace=sp_collective_gemm_workspace,
            )[:num_tokens]
        group_name = get_parallel().tp_group.device_group.group_name
        _, mm_outputs = torch.ops.symm_mem.fused_all_gather_matmul(
            input_parallel.contiguous(),
            [linear.weight.t()],
            gather_dim=0,
            group_name=group_name,
        )
        return mm_outputs[0][:num_tokens]
    gathered = sp_exit_gather(input_parallel, num_tokens=num_tokens)
    return linear.quant_method.apply(linear, gathered, bias)


def row_parallel_gbar_matmul(linear, input_: torch.Tensor, bias) -> torch.Tensor:
    """Megatron SP g-bar for a RowParallelLinear participant (o_proj / down).

    Computes ``input_ @ weight.T`` and reduce-scatters (sum) the result across the
    TP group along dim 0, leaving this rank's ``[M_pad/tp, h]`` shard. The token
    dim is padded to a multiple of tp_size (padding rows are zeros, dropped by the
    exit gather). Eligible Muse Spark layers on Blackwell use one CUTLASS GEMM
    with a multicast reduce-scatter epilogue; other eligible layers use Torch's
    symmetric-memory fused matmul + reduce-scatter.
    """
    tp_size = linear.tp_group.world_size if linear.tp_group is not None else 1
    x = input_.contiguous()
    num_tokens = x.shape[0]
    padded = ceil_align(num_tokens, tp_size)
    if padded != num_tokens:
        x = torch.nn.functional.pad(x, (0, 0, 0, padded - num_tokens))
    if sp_fused_matmul_eligible(linear):
        if getattr(linear, "_sp_use_cutlass", False):
            from sglang.kernels.ops.communication.sp_collective_gemm import (
                matmul_reduce_scatter,
            )
            from sglang.srt.layers.communication.sp_collective_gemm_workspace import (
                sp_collective_gemm_workspace,
            )

            return matmul_reduce_scatter(
                x,
                linear.weight,
                get_parallel().tp_group.device_group,
                workspace=sp_collective_gemm_workspace,
            )
        group_name = get_parallel().tp_group.device_group.group_name
        return torch.ops.symm_mem.fused_matmul_reduce_scatter(
            x,
            linear.weight.t(),
            "sum",
            scatter_dim=0,
            group_name=group_name,
        )
    return sp_reduce_scatter(linear.quant_method.apply(linear, x, bias))


def sp_reduce_scatter(partial: torch.Tensor) -> torch.Tensor:
    """g-bar for a replicated ``[M, h]`` partial sum: sum it across the TP group
    and keep this rank's ``[M_pad/tp, h]`` sequence shard (padding rows are zero)."""
    tp_group = get_parallel().tp_group
    tp_size = tp_group.world_size
    num_tokens = partial.shape[0]
    padded = ceil_align(num_tokens, tp_size)
    if padded != num_tokens:
        partial = torch.nn.functional.pad(partial, (0, 0, 0, padded - num_tokens))
    partial = partial.contiguous()
    output = partial.new_empty((padded // tp_size, *partial.shape[1:]))
    tp_group.reduce_scatter_tensor(output, partial)
    return output
