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

import logging
from typing import Optional

import torch

from sglang.srt.runtime_context import (
    get_flags,
    get_forward,
    get_parallel,
    get_schedule,
)
from sglang.srt.utils.common import ceil_align, is_cuda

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
    if get_flags().sp.enabled:
        _init_symm_mem_collectives(hidden_size=model_config.hidden_size)


class _SymmMemState:
    collectives = None


_symm_mem = _SymmMemState()


def _init_symm_mem_collectives(*, hidden_size: int) -> None:
    """Before the KV pool is sized, one symmetric buffer for the largest SP prefill;
    kept only if every rank's kernels give the NCCL reduce-scatter's bits."""
    tp_group = get_parallel().tp_group
    world = tp_group.world_size
    if not is_cuda() or not 1 < world <= 8:
        return
    from sglang.srt.distributed.device_communicators.symm_mem_sp import (
        SymmMemSPCollectives,
    )

    schedule = get_schedule()
    tokens = schedule.chunked_prefill_size
    if tokens is None or tokens <= 0:
        tokens = schedule.max_prefill_tokens
    collectives, ok = None, False
    try:
        collectives = SymmMemSPCollectives(
            device_group=tp_group.device_group,
            max_numel=ceil_align(tokens, world) * hidden_size,
            max_blocks=torch.cuda.get_device_properties().multi_processor_count,
        )
        ok = collectives.matches_nccl(
            reduce_scatter=tp_group.reduce_scatter_tensor,
            all_gather=tp_group.all_gather_into_tensor,
            width=hidden_size,
        )
    except Exception as e:
        logger.warning("SP symmetric-memory collectives unavailable: %s", e)
    agreed = torch.tensor([int(ok)])
    torch.distributed.all_reduce(
        agreed, op=torch.distributed.ReduceOp.MIN, group=tp_group.cpu_group
    )
    if agreed.item():
        _symm_mem.collectives = collectives
    logger.info(
        "SP reduce-scatter / all-gather: %s",
        "symmetric memory" if agreed.item() else "NCCL",
    )


def layernorm_sp_enabled() -> bool:
    return get_flags().sp.enabled


def runs_sp(forward_mode) -> bool:
    """Whether this forward runs SP: an enabled model, prefill only.

    Code outside the CUDA-graph-captured region must use this and not
    ``get_forward().sp_active``: Python writes made inside that region do not
    re-execute on graph replay, so the flag is stale there.
    """
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    return layernorm_sp_enabled() and forward_mode == ForwardMode.EXTEND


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


def sp_exit_gather(
    hidden_states: torch.Tensor, num_tokens: int, transient: bool = False
) -> torch.Tensor:
    """g: all-gather the per-rank shards back to the full sequence along dim 0,
    then narrow to ``num_tokens``. ``transient``: the result may live in a workspace
    the next SP collective overwrites."""
    tp_group = get_parallel().tp_group
    tp_size = tp_group.world_size
    if tp_size == 1:
        return hidden_states[:num_tokens]
    hidden_states = hidden_states.contiguous()
    collectives = _symm_mem.collectives
    if (
        transient
        and collectives is not None
        and collectives.fits(hidden_states, hidden_states.numel() * tp_size)
    ):
        return collectives.all_gather(hidden_states)[:num_tokens]
    output = hidden_states.new_empty(
        (hidden_states.shape[0] * tp_size, *hidden_states.shape[1:])
    )
    tp_group.all_gather_into_tensor(output, hidden_states)
    return output[:num_tokens]


def sp_reduce_scatter(full: torch.Tensor) -> torch.Tensor:
    """g-bar for a branch computed on the full sequence: sum the ``[M, h]`` partials
    across the TP group along dim 0 and keep this rank's ``[M_pad/tp, h]`` shard."""
    tp_group = get_parallel().tp_group
    tp_size = tp_group.world_size
    if tp_size == 1:
        return full
    num_tokens = full.shape[0]
    padded = ceil_align(num_tokens, tp_size)
    if padded != num_tokens:
        full = torch.nn.functional.pad(full, (0, 0, 0, padded - num_tokens))
    full = full.contiguous()
    ca_comm = tp_group.ca_comm
    # Without SP the group's all-reduce sums a tensor this size in fp32 and rounds once;
    # a ring rounds to bf16 at every hop.
    round_once = ca_comm is not None and ca_comm.should_custom_ar(full)
    output = full.new_empty((padded // tp_size, *full.shape[1:]))
    collectives = _symm_mem.collectives
    if round_once and collectives is not None and collectives.fits(full, full.numel()):
        collectives.reduce_scatter(output, full, round_once=True)
    elif round_once:
        return tp_group.all_reduce(full).tensor_split(tp_size)[tp_group.rank_in_group]
    else:
        tp_group.reduce_scatter_tensor(output, full)
    return output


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


def sp_fused_matmul_eligible(linear) -> bool:
    """Whether the selected fused matmul+collective path applies.

    Muse Spark selects CUTLASS; other models keep the Torch symmetric-memory
    path. Both require an unquantized, bias-free bf16/fp16 linear. The decision
    depends only on static layer properties and is identical across TP ranks.
    """
    if (
        not (_HAS_TORCH_SYMM_MEM_FUSED or getattr(linear, "_sp_use_cutlass", False))
        or linear.bias is not None
        or getattr(linear, "_sp_plain_collectives", False)
    ):
        return False
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    if not isinstance(linear.quant_method, UnquantizedLinearMethod):
        return False
    return linear.weight.dtype in (torch.bfloat16, torch.float16)


# Torch grows its per-group workspace by reallocation, freeing memory that captured
# graphs still address; every workspace a forward used stays allocated here.
_kept_symm_mem_workspaces = []


def _reserve_symm_mem_workspace(group_name: str, shard: torch.Tensor) -> None:
    """On first use, size the workspace for the largest prefill the server admits."""
    from torch.distributed import _symmetric_memory

    workspaces = getattr(_symmetric_memory, "_group_name_to_workspace_tensor", None)
    if workspaces is None or group_name in workspaces:
        return
    schedule = get_schedule()
    rows = schedule.chunked_prefill_size
    if rows is None or rows <= 0:
        rows = schedule.max_prefill_tokens or 0
    tp_size = get_parallel().tp_group.world_size
    row_bytes = shard.shape[-1] * shard.element_size()
    _symmetric_memory.get_symm_mem_workspace(
        group_name, ceil_align(max(rows, shard.shape[0] * tp_size), tp_size) // tp_size * row_bytes
    )


def _keep_symm_mem_workspace(group_name: str) -> None:
    from torch.distributed import _symmetric_memory

    ws = getattr(_symmetric_memory, "_group_name_to_workspace_tensor", {}).get(group_name)
    if ws is not None and all(ws is not k for k in _kept_symm_mem_workspaces):
        _kept_symm_mem_workspaces.append(ws)


def _reserve_symm_mem_rs_workspace(
    group_name: str, padded: int, out_cols: int, elem_size: int
) -> None:
    """Size torch's symm-mem workspace for full-chunk fused matmul+RS; keep any prior workspace alive."""
    from torch.distributed import _symmetric_memory

    _keep_symm_mem_workspace(group_name)
    schedule = get_schedule()
    rows = schedule.chunked_prefill_size
    if rows is None or rows <= 0:
        rows = schedule.max_prefill_tokens or 0
    tp_size = get_parallel().tp_group.world_size
    need = ceil_align(max(rows, padded), tp_size) * out_cols * elem_size
    workspaces = getattr(_symmetric_memory, "_group_name_to_workspace_tensor", None)
    cur = workspaces.get(group_name) if workspaces is not None else None
    if cur is None or cur.numel() * cur.element_size() < need:
        _symmetric_memory.get_symm_mem_workspace(group_name, need)
        _keep_symm_mem_workspace(group_name)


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
        if num_tokens >= getattr(linear, "_sp_fused_min_tokens", 0):
            group_name = get_parallel().tp_group.device_group.group_name
            _reserve_symm_mem_workspace(group_name, input_parallel)
            _, mm_outputs = torch.ops.symm_mem.fused_all_gather_matmul(
                input_parallel.contiguous(),
                [linear.weight.t()],
                gather_dim=0,
                group_name=group_name,
            )
            _keep_symm_mem_workspace(group_name)
            return mm_outputs[0][:num_tokens]
    gathered = sp_exit_gather(input_parallel, num_tokens=num_tokens, transient=True)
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
        if padded >= getattr(linear, "_sp_fused_min_tokens", 0):
            group_name = get_parallel().tp_group.device_group.group_name
            _reserve_symm_mem_rs_workspace(
                group_name, padded, linear.weight.shape[0], x.element_size()
            )
            out = torch.ops.symm_mem.fused_matmul_reduce_scatter(
                x,
                linear.weight.t(),
                "sum",
                scatter_dim=0,
                group_name=group_name,
            )
            _keep_symm_mem_workspace(group_name)
            return out
    return sp_reduce_scatter(linear.quant_method.apply(linear, x, bias))
