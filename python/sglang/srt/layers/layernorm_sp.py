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
nothing in this module executes. A model may also set a token minimum
(``flags.sp.min_tokens``) below which extend batches keep the all-reduce path.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch

from sglang.srt.runtime_context import (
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
    """Whether this forward runs SP: an enabled model, prefill only, and at
    least ``flags.sp.min_tokens`` tokens when the caller passes ``num_tokens``.

    Code outside the CUDA-graph-captured region must use this and not
    ``get_forward().sp_active``: Python writes made inside that region do not
    re-execute on graph replay, so the flag is stale there. A model that sets a
    token minimum must pass the same ``num_tokens`` (the forward's padded token
    count) at every call site, so the body and the eager tail agree.
    """
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    if not (layernorm_sp_enabled() and forward_mode == ForwardMode.EXTEND):
        return False
    return num_tokens is None or num_tokens >= get_flags().sp.min_tokens


def set_sp_min_tokens(num_tokens: int) -> None:
    get_flags().sp.min_tokens = max(0, int(num_tokens))


def min_tokens_past_custom_all_reduce(row_bytes: int) -> int:
    """Smallest token count whose row-parallel all-reduce exceeds the custom
    all-reduce capacity of the TP group.

    Below that size the all-reduce is one custom kernel, cheaper than the
    reduce-scatter + all-gather pair SP issues instead; above it the all-reduce
    already runs on NCCL and SP moves the same bytes. The capacity comes from
    static configuration, so every rank computes the same value.
    """
    tp_group = get_parallel().tp_group
    ca_comm = getattr(tp_group, "ca_comm", None)
    max_bytes = 0
    if ca_comm is not None and not getattr(ca_comm, "disabled", True):
        max_bytes = int(getattr(ca_comm, "max_size", 0) or 0)
    return max(tp_group.world_size, max_bytes // max(1, row_bytes) + 1)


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


def sp_reduce_scatter(hidden_states: torch.Tensor) -> torch.Tensor:
    """g-bar for a full-sequence partial sum: pad the token dim to a multiple of
    tp_size with zero rows, reduce-scatter (sum), and return this rank's
    ``[M_pad/tp, h]`` shard, the same rows the entry scatter assigned it."""
    tp_group = get_parallel().tp_group
    tp_size = tp_group.world_size
    if tp_size == 1:
        return hidden_states
    hidden_states = hidden_states.contiguous()
    num_tokens = hidden_states.shape[0]
    padded = ceil_align(num_tokens, tp_size)
    if padded != num_tokens:
        hidden_states = torch.nn.functional.pad(
            hidden_states, (0, 0, 0, padded - num_tokens)
        )
    output = hidden_states.new_empty((padded // tp_size, *hidden_states.shape[1:]))
    tp_group.reduce_scatter_tensor(output, hidden_states)
    return output


def sp_gather_topk(
    topk_weights: torch.Tensor, topk_ids: torch.Tensor, num_tokens: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """All-gather per-shard routing decisions to the full sequence in one
    collective: FP32 weights and INT32 ids travel bit-exact as one INT32 row."""
    top_k = topk_ids.shape[1]
    packed = torch.cat(
        (
            topk_weights.to(torch.float32).contiguous().view(torch.int32),
            topk_ids.to(torch.int32),
        ),
        dim=1,
    )
    gathered = sp_exit_gather(packed, num_tokens=num_tokens)
    weights = gathered[:, :top_k].contiguous().view(torch.float32)
    ids = gathered[:, top_k:].contiguous()
    return weights, ids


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
    if input_ids is None or not runs_sp(forward_mode, input_ids.shape[0]):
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

# Bytes of the TP group's symmetric-memory workspace reserved for the Torch
# fused ops by prepare_fused_matmul_workspace; None when nothing was reserved
# (the ops then size the workspace on first use, as before).
_fused_workspace_bytes: Optional[int] = None


def _fits_fused_workspace(num_bytes: int) -> bool:
    """Whether a Torch fused op needing ``num_bytes`` of workspace fits the
    reserved one. A larger request would make the op re-allocate the workspace,
    which frees the buffer that captured CUDA graphs still reference, so such
    forwards take the plain NCCL path instead. Depends only on the token count
    and static configuration, so every TP rank decides the same way."""
    return _fused_workspace_bytes is None or num_bytes <= _fused_workspace_bytes


def prepare_fused_matmul_workspace(max_num_tokens: int, row_bytes: int) -> bool:
    """Reserve the symmetric-memory workspace of the Torch fused all-gather +
    matmul and matmul + reduce-scatter ops for SP forwards of up to
    ``max_num_tokens`` tokens whose participant rows are at most ``row_bytes``.

    The ops cannot grow their workspace while a CUDA graph is capturing, so a
    model that relies on them inside captured prefill graphs reserves it here,
    before capture. The all-gather needs one ``[M_pad/tp, K]`` shard and the
    reduce-scatter two ``[M_pad/tp, N]`` chunks. Every TP rank attempts the
    allocation and the group agrees on the outcome, so no rank takes the fused
    path alone. Returns whether the fused path is usable on all ranks.
    """
    global _fused_workspace_bytes
    tp_group = get_parallel().tp_group
    tp_size = tp_group.world_size
    if tp_size == 1 or not _HAS_TORCH_SYMM_MEM_FUSED or max_num_tokens <= 0:
        return False
    rows = ceil_align(max_num_tokens, tp_size) // tp_size
    num_bytes = 2 * rows * row_bytes
    ok = 1
    try:
        from torch.distributed._symmetric_memory import get_symm_mem_workspace

        get_symm_mem_workspace(tp_group.device_group.group_name, min_size=num_bytes)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "LayerNorm SP: symmetric-memory workspace unavailable (%s); "
            "participant linears keep NCCL reduce-scatter / all-gather.",
            exc,
        )
        ok = 0
    agreed = torch.tensor([ok], dtype=torch.int32)
    torch.distributed.all_reduce(
        agreed, op=torch.distributed.ReduceOp.MIN, group=tp_group.cpu_group
    )
    if not agreed.item():
        return False
    _fused_workspace_bytes = num_bytes
    return True


def sp_fused_matmul_eligible(linear) -> bool:
    """Whether the selected fused matmul+collective path applies.

    Muse Spark selects CUTLASS; other models keep the Torch symmetric-memory
    path. Both require an unquantized, bias-free bf16/fp16 linear. The decision
    depends only on static layer properties and is identical across TP ranks.
    A linear marked ``_sp_disable_fused`` always takes the plain NCCL path.
    """
    if getattr(linear, "_sp_disable_fused", False):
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
        if _fits_fused_workspace(input_parallel.numel() * input_parallel.element_size()):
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
        chunk_bytes = (padded // tp_size) * linear.weight.shape[0] * x.element_size()
        if _fits_fused_workspace(2 * chunk_bytes):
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
