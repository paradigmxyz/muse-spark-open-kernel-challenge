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

SP runs for prefill (EXTEND) only. It is off unless --enable-layernorm-sp is
given or a model default enables it (Muse Spark on Hopper with Marlin experts,
``arg_groups/muse_spark_hook.py``); while off, nothing in this module executes.
"""

from __future__ import annotations

from typing import Optional

import msgspec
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


def initialize_layernorm_sp(*, model_config) -> None:
    """Materialize ``flags.sp``; runs once per worker after distributed setup,
    alongside ``initialize_dp_attention``."""
    from sglang.srt.environ import envs

    architectures = model_config.hf_config.architectures
    get_flags().sp.enabled = bool(
        get_parallel().enable_layernorm_sp
        and architectures
        and architectures[0] in SP_SUPPORTED_ARCHITECTURES
    )
    # The environment wins; else a model default resolved with the arguments.
    if envs.SGLANG_LAYERNORM_SP_MIN_TOKENS.is_set():
        min_tokens = envs.SGLANG_LAYERNORM_SP_MIN_TOKENS.get()
    else:
        min_tokens = getattr(get_parallel(), "layernorm_sp_min_tokens", None) or 0
    get_flags().sp.min_tokens = max(min_tokens, 0)


def layernorm_sp_enabled() -> bool:
    return get_flags().sp.enabled


def runs_sp(forward_mode, num_tokens: Optional[int] = None) -> bool:
    """Whether this forward runs SP: an enabled model, prefill only, and at
    least ``flags.sp.min_tokens`` tokens when ``num_tokens`` is given.

    Code outside the CUDA-graph-captured region must use this (or
    ``sp_output_sharded``) and not ``get_forward().sp_active``: Python writes
    made inside that region do not re-execute on graph replay, so the flag is
    stale there.
    """
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    return (
        layernorm_sp_enabled()
        and forward_mode == ForwardMode.EXTEND
        and (num_tokens is None or num_tokens >= get_flags().sp.min_tokens)
    )


def sp_output_sharded(
    forward_mode, hidden_states: torch.Tensor, token_source: Optional[torch.Tensor]
) -> bool:
    """Whether the decoder stack left ``hidden_states`` sequence-sharded.

    For the eager tail after the stack. Without a token threshold every SP
    prefill is sharded. With one, the stack decided on the token count it ran
    with, which a padded CUDA-graph bucket can make differ from the tail's
    ``token_source``, so the shape decides: a shard holds ``ceil(M / tp)``
    rows, fewer than the ``M`` tokens of any forward the threshold admits.
    """
    if token_source is None or not runs_sp(forward_mode):
        return False
    if get_flags().sp.min_tokens <= 1:
        return True
    return hidden_states.shape[0] < token_source.shape[0]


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


def sp_all_gather(hidden_states: torch.Tensor) -> torch.Tensor:
    """g: all-gather the per-rank ``[M_pad/tp, ...]`` shards along dim 0 into the
    padded ``[M_pad, ...]`` sequence."""
    tp_group = get_parallel().tp_group
    tp_size = tp_group.world_size
    if tp_size == 1:
        return hidden_states
    hidden_states = hidden_states.contiguous()
    output = hidden_states.new_empty(
        (hidden_states.shape[0] * tp_size, *hidden_states.shape[1:])
    )
    tp_group.all_gather_into_tensor(output, hidden_states)
    return output


def sp_reduce_scatter(full: torch.Tensor) -> torch.Tensor:
    """g-bar: sum the per-rank ``[M_pad, ...]`` partials and keep this rank's
    ``[M_pad/tp, ...]`` shard."""
    tp_group = get_parallel().tp_group
    tp_size = tp_group.world_size
    if tp_size == 1:
        return full
    full = full.contiguous()
    output = full.new_empty((full.shape[0] // tp_size, *full.shape[1:]))
    tp_group.reduce_scatter_tensor(output, full)
    return output


def sp_exit_gather(hidden_states: torch.Tensor, num_tokens: int) -> torch.Tensor:
    """g: all-gather the per-rank shards back to the full sequence along dim 0,
    then narrow to ``num_tokens`` (dropping the entry-scatter padding)."""
    return sp_all_gather(hidden_states)[:num_tokens]


def maybe_exit_gather(
    *,
    hidden_states: torch.Tensor,
    hidden_states_before_norm: Optional[torch.Tensor],
    input_ids: Optional[torch.Tensor],
    forward_mode,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Undo the sequence sharding before the LM head, and leave the region.

    No-op unless the stack left the hidden states sharded. The token count comes
    from ``input_ids`` and the predicate from ``sp_output_sharded``, so this
    stays correct on CUDA graph replay, where the writes made inside the
    captured region do not re-execute.
    """
    if not sp_output_sharded(forward_mode, hidden_states, input_ids):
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


class SpFusedLimits(msgspec.Struct, frozen=True):
    """Padded token counts at which a participant takes the Torch fused path, and
    the symmetric workspace reserved for them before CUDA-graph capture."""

    token_counts: frozenset[int]
    workspace_bytes: int


def reserve_sp_fused_workspace(
    *, max_tokens: int, hidden_size: int, dtype: torch.dtype
) -> int:
    """Reserve the TP group's symmetric workspace of the Torch fused ops for
    ``[max_tokens, hidden_size]`` activations (collective); return its bytes."""
    from torch.distributed._symmetric_memory import get_symm_mem_workspace

    tp_group = get_parallel().tp_group
    rows = -(-max_tokens // tp_group.world_size)
    # The all-gather stages one [rows, hidden] shard, the reduce-scatter two.
    num_bytes = 2 * rows * hidden_size * dtype.itemsize
    get_symm_mem_workspace(
        group_name=tp_group.device_group.group_name, min_size=num_bytes
    )
    return num_bytes


def _torch_fused_admits(linear, *, num_tokens: int, workspace_bytes: int) -> bool:
    # A workspace that grew later would move under the captured graphs.
    limits = getattr(linear, "_sp_fused_limits", None)
    return limits is None or (
        num_tokens in limits.token_counts and workspace_bytes <= limits.workspace_bytes
    )


def sp_fused_matmul_eligible(linear) -> bool:
    """Whether the selected fused matmul+collective path applies.

    Muse Spark selects CUTLASS on Blackwell; on Hopper its attention
    participants take the Torch symmetric-memory path within
    ``_sp_fused_limits`` and everything else the plain NCCL collectives
    (``_sp_plain_collectives``); other models keep the Torch path. Both fused
    paths require an unquantized, bias-free bf16/fp16 linear. The decision
    depends only on static layer properties and is identical across TP ranks.
    """
    if getattr(linear, "_sp_plain_collectives", False):
        return False
    if (
        not (_HAS_TORCH_SYMM_MEM_FUSED or getattr(linear, "_sp_use_cutlass", False))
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
    the entry scatter). Eligible Muse Spark layers use one CUTLASS GEMM with
    tile-gated all-gather; other models retain their existing implementation.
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
        shard = input_parallel.contiguous()
        tp_group = get_parallel().tp_group
        if _torch_fused_admits(
            linear,
            num_tokens=shard.shape[0] * tp_group.world_size,
            workspace_bytes=shard.numel() * shard.element_size(),
        ):
            _, mm_outputs = torch.ops.symm_mem.fused_all_gather_matmul(
                shard,
                [linear.weight.t()],
                gather_dim=0,
                group_name=tp_group.device_group.group_name,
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
        # Torch stages two [padded / tp, N] output chunks in the workspace.
        chunk_bytes = (padded // tp_size) * linear.weight.shape[0] * x.element_size()
        if _torch_fused_admits(
            linear, num_tokens=padded, workspace_bytes=2 * chunk_bytes
        ):
            group_name = get_parallel().tp_group.device_group.group_name
            return torch.ops.symm_mem.fused_matmul_reduce_scatter(
                x,
                linear.weight.t(),
                "sum",
                scatter_dim=0,
                group_name=group_name,
            )
    return sp_reduce_scatter(linear.quant_method.apply(linear, x, bias))
