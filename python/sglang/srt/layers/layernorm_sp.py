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
nothing in this module executes.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import torch

from sglang.srt.runtime_context import (
    get_flags,
    get_forward,
    get_parallel,
)
from sglang.srt.utils.common import ceil_align

# Architectures whose decoder layers route attention/MLP through
# layer boundaries with the standard participant linears, and for which SP
# has been validated. Other models reject --enable-layernorm-sp at construction.
# The mechanism is generic; extend the allowlist as families are validated.
MUSE_SP_ARCHITECTURES = frozenset({"MuseSparkForConditionalGeneration"})
SP_SUPPORTED_ARCHITECTURES = MUSE_SP_ARCHITECTURES | frozenset({"Qwen3ForCausalLM"})


def is_muse_spark_architecture(architecture: Optional[str]) -> bool:
    return architecture in MUSE_SP_ARCHITECTURES


def check_muse_sp_tp_experts(*, sm90: bool, tp_size: int, ep_size: int) -> None:
    """Muse Spark SP with TP experts (no A2A backend) keeps the replicated forward's
    bits only while each sharded op returns the same rows for M / tp rows as for M;
    validated on SM90 at TP8/EP8. Argument validation and model init both call it."""
    if not (sm90 and (tp_size, ep_size) == (8, 8)):
        raise ValueError(
            "Muse Spark --enable-layernorm-sp with TP experts "
            "(--moe-a2a-backend none) supports SM90 with TP8/EP8 only: its "
            "row-invariance and multi-rank tests are validated there."
        )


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


def disable_layernorm_sp() -> None:
    """Turn SP off for this process when the model cannot run it after all. Every
    TP rank must decide the same, before the first forward and graph capture;
    entry and exits all read this flag, so they stay in agreement.
    """
    get_flags().sp.enabled = False


def runs_sp(forward_mode) -> bool:
    """Whether this forward runs SP: an enabled model, prefill only.

    Code outside the CUDA-graph-captured region must use this and not
    ``get_forward().sp_active``: Python writes made inside that region do not
    re-execute on graph replay, so the flag is stale there.
    """
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    return layernorm_sp_enabled() and forward_mode == ForwardMode.EXTEND


class _SPForwardState:
    """State SP reads at forward time.

    ``num_tokens``: real (unpadded) token count of the current SP forward. An
    instance attribute, not a ForwardFlags int slot: this is read inside
    torch.compile-traced linear code, where dynamo gives an attribute-source int
    automatic-dynamic, while a dict-slot int recompiles per sequence length.
    ``reduce_scatter``: the TP group's reduce-scatter for kept all-reduces;
    ``all_gather``: its multicast all-gather (both built once, see
    ``build_sp_collectives``), or None.
    """

    num_tokens: int = 0
    # The largest prefill the model runs, for full gathers sized to one block (0: exact).
    max_tokens: int = 0
    reduce_scatter = None
    reduce_scatter_factory = None
    all_gather = None
    all_gather_factory = None


_sp_state = _SPForwardState()


def set_sp_max_tokens(max_tokens: int) -> None:
    _sp_state.max_tokens = max_tokens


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
    set_sp_num_tokens(hidden_states.shape[0])
    return sp_local_shard(hidden_states)


def sp_local_shard(replicated: torch.Tensor) -> torch.Tensor:
    """This rank's sequence shard of a replicated ``[M, ...]`` tensor: a local
    slice, zero-padded like ``sp_entry_scatter``."""
    tp_group = get_parallel().tp_group
    tp_size = tp_group.world_size
    if tp_size == 1:
        return replicated
    num_tokens = replicated.shape[0]
    padded = ceil_align(num_tokens, tp_size)
    if padded != num_tokens:
        replicated = torch.nn.functional.pad(
            replicated, (0, 0) * (replicated.dim() - 1) + (0, padded - num_tokens)
        )
    return replicated.tensor_split(tp_size)[tp_group.rank_in_group].contiguous()


# --- reduce-scatter for kept all-reduces (built by the model) -----------------
def set_sp_reduce_scatter_factory(factory) -> None:
    """Register the TP group's ``PushReduceScatter`` factory (built by ``build_sp_reduce_scatter``)."""
    _sp_state.reduce_scatter = None
    _sp_state.reduce_scatter_factory = factory


def set_sp_all_gather_factory(factory) -> None:
    """Register the TP group's ``MulticastAllGather`` factory (built by ``build_sp_collectives``)."""
    _sp_state.all_gather = None
    _sp_state.all_gather_factory = factory


def build_sp_collectives() -> None:
    """Build the registered reduce-scatter and all-gather. Collective: call on
    every TP rank in lockstep, outside and before graph capture (what they keep
    is allocated before a post-capture KV sizing)."""
    factory = _sp_state.reduce_scatter_factory
    _sp_state.reduce_scatter_factory = None
    if factory is not None:
        reduce_scatter = factory()
        _sp_state.reduce_scatter = reduce_scatter if reduce_scatter.enabled else None
    factory = _sp_state.all_gather_factory
    _sp_state.all_gather_factory = None
    if factory is not None:
        all_gather = factory()
        _sp_state.all_gather = all_gather if all_gather.enabled else None


def sp_reduce_scatter_shard(partial: torch.Tensor) -> Optional[torch.Tensor]:
    """This rank's zero-padded shard (as ``sp_local_shard``) of the TP all-reduce
    of ``partial`` ([M, width]), computed as a reduce-scatter, or None where the
    reduce-scatter does not cover it (the caller all-reduces and slices).
    Collective."""
    reduce_scatter = _sp_state.reduce_scatter
    if (
        reduce_scatter is None
        or partial.dtype != torch.bfloat16
        or not partial.is_contiguous()
    ):
        return None
    tp_group = get_parallel().tp_group
    num_tokens, width = partial.shape
    rows = ceil_align(num_tokens, tp_group.world_size) // tp_group.world_size
    if not reduce_scatter.covers(partial.numel(), rows * width):
        return None
    first = min(num_tokens, tp_group.rank_in_group * rows)
    last = min(num_tokens, first + rows)
    out = torch.empty((rows, width), dtype=partial.dtype, device=partial.device)
    out[last - first :].zero_()
    reduce_scatter.reduce_scatter(
        partial.view(-1), rows * width, out[: last - first].view(-1)
    )
    return out


def sp_reduce_scatter_with(x: torch.Tensor, write) -> Optional[torch.Tensor]:
    """``sp_reduce_scatter_shard`` of the [M, width] partial that ``write(stage_ptrs_dev,
    rows, rank, world, flags_off)`` computes from ``x`` ([M, ..., width]) straight into
    the stagings: with ``flags_off`` > 0 only the rows with at least one live expert
    slot (the others are all +0.0) plus presence flags, with 0 every row. None where
    not covered (the caller computes the partial itself)."""
    reduce_scatter = _sp_state.reduce_scatter
    tp_group = get_parallel().tp_group
    world, rank = tp_group.world_size, tp_group.rank_in_group
    num_tokens, width = x.shape[0], x.shape[-1]
    rows = ceil_align(num_tokens, world) // world
    if (
        reduce_scatter is None
        or x.dtype != torch.bfloat16
        or not reduce_scatter.covers(num_tokens * width, rows * width)
    ):
        return None
    first = min(num_tokens, rank * rows)
    last = min(num_tokens, first + rows)
    out = x.new_empty((rows, width))
    out[last - first :].zero_()
    # Sparse only where the presence flags hold every row; dense otherwise.
    sparse = reduce_scatter.flags_cover(rows)
    flags_off = reduce_scatter.flags_off if sparse else 0
    reduce_scatter.reduce_scatter_with(
        lambda ptrs: write(ptrs, rows, rank, world, flags_off),
        num_tokens * width,
        rows * width,
        out[: last - first].view(-1),
        width=width if sparse else 0,
    )
    return out


def sp_exit_gather(
    hidden_states: torch.Tensor, num_tokens: int, max_tokens: int = 0
) -> torch.Tensor:
    """g: all-gather the per-rank shards back to the full sequence along dim 0,
    then narrow to ``num_tokens`` (dropping the entry-scatter padding).

    With ``max_tokens``, the output is a prefix of a block sized for that many tokens,
    so every call asks the caching allocator for one size: a large eager gather then
    reuses one cached block instead of caching a new one for each larger size."""
    tp_group = get_parallel().tp_group
    tp_size = tp_group.world_size
    if tp_size == 1:
        return hidden_states[:num_tokens]
    hidden_states = hidden_states.contiguous()
    rows = hidden_states.shape[0] * tp_size
    block_rows = max(rows, ceil_align(max_tokens, tp_size))
    output = hidden_states.new_empty((block_rows, *hidden_states.shape[1:]))[:rows]
    tp_group.all_gather_into_tensor(output, hidden_states)
    return output[:num_tokens]


def sp_exit_gather_slot(
    shards: Sequence[torch.Tensor], num_tokens: int, slot: int
) -> List[torch.Tensor]:
    """``sp_exit_gather`` of each shard, through the multicast all-gather's
    ``slot`` when it is built and holds them (one barrier for all). Collective."""
    shards = [s.contiguous() for s in shards]
    all_gather = _sp_state.all_gather
    gathered = None if all_gather is None else all_gather.gather(shards, slot)
    if gathered is None:
        return [sp_exit_gather(s, num_tokens=num_tokens) for s in shards]
    return [g[:num_tokens] for g in gathered]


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
    if not runs_sp(forward_mode) or input_ids is None:
        return hidden_states, hidden_states_before_norm
    num_tokens = input_ids.shape[0]
    max_tokens = _sp_state.max_tokens
    hidden_states = sp_exit_gather(
        hidden_states, num_tokens=num_tokens, max_tokens=max_tokens
    )
    if hidden_states_before_norm is not None:
        hidden_states_before_norm = sp_exit_gather(
            hidden_states_before_norm, num_tokens=num_tokens, max_tokens=max_tokens
        )
    get_forward().set("sp_active", False)
    return hidden_states, hidden_states_before_norm


def exit_gather_rows(hidden_states: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """``sp_exit_gather(hidden_states, n)[rows]`` for row indices ``rows`` (< n), gathering only those
    rows, and leave the region. Each rank sends the requested rows it holds (a placeholder row for
    the others); a gather copies bytes, so the rows are bitwise those of the full gather."""
    tp_group = get_parallel().tp_group
    get_forward().set("sp_active", False)
    if tp_group.world_size == 1:
        return hidden_states[rows]
    shard_rows = hidden_states.shape[0]
    local = (rows - tp_group.rank_in_group * shard_rows).clamp(0, shard_rows - 1)
    held = hidden_states[local]
    gathered = held.new_empty((tp_group.world_size * held.shape[0], *held.shape[1:]))
    tp_group.all_gather_into_tensor(gathered, held)
    owner = torch.div(rows, shard_rows, rounding_mode="floor")
    position = torch.arange(rows.shape[0], device=rows.device)
    return gathered.view(tp_group.world_size, *held.shape)[owner, position]


# --- fused matmul + collective fast-paths for the participant linears ---------
# Fused matmul+reduce-scatter (g-bar) and all-gather+matmul (g) overlap the
# collective with the GEMM. Availability is probed once at import; TP groups are
# registered for symmetric memory lazily by the fused ops on first use (the old
# enable_symm_mem_for_group is a deprecated no-op), so we only import the module
# to register the torch.ops.symm_mem namespace the probe checks. NVLink/NVSwitch.
try:
    import torch.distributed._symmetric_memory  # noqa: F401

    _HAS_TORCH_SYMM_MEM_FUSED = hasattr(
        torch.ops.symm_mem, "fused_matmul_reduce_scatter"
    ) and hasattr(torch.ops.symm_mem, "fused_all_gather_matmul")
except Exception:
    _HAS_TORCH_SYMM_MEM_FUSED = False


def torch_fused_matmul_available() -> bool:
    return _HAS_TORCH_SYMM_MEM_FUSED


def sp_fused_matmul_eligible(linear, shard_rows: int) -> bool:
    """Whether the selected fused matmul+collective path applies.

    CUTLASS for Muse Spark on Blackwell, else torch symmetric memory within
    ``linear.sp_fused_rows``; both need an unquantized, bias-free bf16/fp16 linear.
    Static layer properties and the shard shape only, so identical across ranks.
    """
    if (
        not (_HAS_TORCH_SYMM_MEM_FUSED or getattr(linear, "_sp_use_cutlass", False))
        or linear.bias is not None
    ):
        return False
    rows = linear.sp_fused_rows
    if rows is not None and not rows[0] <= shard_rows <= rows[1]:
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
    the entry scatter). Eligible Muse Spark layers use one CUTLASS GEMM with
    tile-gated all-gather; other models retain their existing implementation.
    """
    num_tokens = sp_num_tokens()
    if sp_fused_matmul_eligible(linear, input_parallel.shape[0]):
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
    exit gather). Eligible Muse Spark layers use one CUTLASS GEMM with a
    multicast reduce-scatter epilogue; other models retain their existing path.
    """
    tp_size = linear.tp_group.world_size if linear.tp_group is not None else 1
    x = input_.contiguous()
    num_tokens = x.shape[0]
    padded = ceil_align(num_tokens, tp_size)
    if padded != num_tokens:
        x = torch.nn.functional.pad(x, (0, 0, 0, padded - num_tokens))
    if sp_fused_matmul_eligible(linear, padded // tp_size):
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
    full = linear.quant_method.apply(linear, x, bias)
    output = full.new_empty((padded // tp_size, *full.shape[1:]))
    get_parallel().tp_group.reduce_scatter_tensor(output, full)
    return output
