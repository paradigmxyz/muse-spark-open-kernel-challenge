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

SP runs for prefill (EXTEND / MIXED) only and is off by default; with the flag off,
nothing in this module executes.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch

from sglang.srt.runtime_context import (
    get_exec,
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


def runs_sp(forward_mode, num_tokens: int) -> bool:
    """Whether a forward runs SP: prefill above ``set_sp_above_tokens``.

    Code outside the CUDA-graph-captured region must use this and not
    ``get_forward().sp_active``: Python writes made inside that region do not
    re-execute on graph replay, so the flag is stale there.
    """
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    return (
        layernorm_sp_enabled()
        and forward_mode in (ForwardMode.EXTEND, ForwardMode.MIXED)
        and num_tokens > get_flags().sp.above_tokens
    )


def sp_local_rows(forward_mode, num_tokens: int) -> int:
    if not runs_sp(forward_mode, num_tokens):
        return num_tokens
    return -(-num_tokens // get_parallel().tp_group.world_size)


def use_plain_collectives(plain: bool) -> None:
    get_flags().sp.plain_collectives = plain


def set_sp_above_tokens(above_tokens: int) -> int:
    from sglang.srt.model_executor.cuda_graph_config import Backend

    cg = get_exec().graph.cuda_graph_config
    buckets = []
    if cg is not None and cg.prefill.backend != Backend.DISABLED:
        buckets = cg.prefill.bs or []
    get_flags().sp.above_tokens = min(
        (b for b in buckets if b >= above_tokens), default=above_tokens
    )
    return get_flags().sp.above_tokens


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


CE_GATHER_MIN_BYTES = 1 << 20
CE_ALL_GATHER_MIN_BYTES = 32 << 20
logger = logging.getLogger(__name__)
_ce_gather = None
_full_weights: dict = {}


def use_ce_gather(row_bytes: int) -> None:
    from sglang.srt.distributed.device_communicators.copy_engine_all_gather import (
        CopyEngineAllGather,
    )
    from sglang.srt.runtime_context import get_schedule

    global _ce_gather
    tp, chunk = get_parallel().tp_group, get_schedule().chunked_prefill_size
    n = max(-(-max(chunk, 1) // tp.world_size) * row_bytes, CE_GATHER_MIN_BYTES)
    _ce_gather = CopyEngineAllGather(tp, n)


def warm_up_ce_gather() -> None:
    comm = _ce_gather
    if comm is not None and comm.warm_up():
        logger.info(
            "Using the copy-engine all-gather for LayerNorm SP (%d B)", comm.max_bytes
        )


@torch.no_grad()
def use_o_proj_replica(linears) -> int:
    if _ce_gather is None or not get_parallel().enable_sp_o_proj_replica:
        return 0
    tp = get_parallel().tp_group
    for linear in linears:
        shard = linear.weight.contiguous()
        parts = shard.new_empty(tp.world_size, *shard.shape)
        tp.all_gather_into_tensor(parts, shard)
        _full_weights[linear] = parts.permute(1, 0, 2).reshape(shard.shape[0], -1)
    return len(_full_weights)


def _ce_all_gather(output: torch.Tensor, shard: torch.Tensor) -> bool:
    comm, nbytes = _ce_gather, shard.numel() * shard.element_size()
    if (
        comm is None
        or nbytes < CE_ALL_GATHER_MIN_BYTES
        or torch.compiler.is_compiling()
    ):
        return False
    return comm.all_gather(output, shard)


_ag_pipelined: set = set()


def pipeline_ag(linear) -> None:
    _ag_pipelined.add(linear)


def _ag_pipeline(linear, shard: torch.Tensor) -> bool:
    from sglang.kernels.ops.communication.sp_collective_gemm import (
        all_gather_matmul_takes,
    )
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    comm = _ce_gather
    return (
        linear in _ag_pipelined
        and get_flags().sp.plain_collectives
        and comm is not None
        and comm.capacity > 0
        and shard.numel() * shard.element_size() >= CE_GATHER_MIN_BYTES
        and not torch.compiler.is_compiling()
        and linear.bias is None
        and isinstance(linear.quant_method, UnquantizedLinearMethod)
        and all_gather_matmul_takes(linear.weight, shard)
    )


def _all_gather_matmul(linear, x: torch.Tensor, backend: str) -> torch.Tensor:
    from sglang.kernels.ops.communication.sp_collective_gemm import all_gather_matmul
    from sglang.srt.layers.communication.sp_collective_gemm_workspace import (
        sp_collective_gemm_workspace,
    )

    return all_gather_matmul(
        x.contiguous(),
        linear.weight,
        get_parallel().tp_group.device_group,
        workspace=sp_collective_gemm_workspace,
        backend=backend,
    )


_ag_pipeline_logged = False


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
    if not _ce_all_gather(output, hidden_states):
        tp_group.all_gather_into_tensor(output, hidden_states)
    return output[:num_tokens]


def sp_reduce_scatter(hidden_states: torch.Tensor) -> torch.Tensor:
    tp_group = get_parallel().tp_group
    tp_size = tp_group.world_size
    if tp_size == 1:
        return hidden_states
    num_tokens = hidden_states.shape[0]
    padded = ceil_align(num_tokens, tp_size)
    if padded != num_tokens:
        hidden_states = torch.nn.functional.pad(
            hidden_states, (0, 0, 0, padded - num_tokens)
        )
    output = hidden_states.new_empty((padded // tp_size, *hidden_states.shape[1:]))
    tp_group.reduce_scatter_tensor(output, hidden_states.contiguous())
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
    if input_ids is None or not runs_sp(forward_mode, input_ids.shape[0]):
        if input_ids is not None:
            get_forward().set("sp_active", False)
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

    Muse Spark: CUTLASS on Blackwell, else ``use_plain_collectives``. Both require
    an unquantized, bias-free bf16/fp16 linear. The decision
    depends only on static layer properties and is identical across TP ranks.
    """
    if get_flags().sp.plain_collectives:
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
    if _ag_pipeline(linear, input_parallel):
        global _ag_pipeline_logged
        if not _ag_pipeline_logged and get_parallel().tp_rank == 0:
            logger.info("LayerNorm SP: qkv's all-gather pipelined with its GEMM")
        _ag_pipeline_logged = True
        return _all_gather_matmul(linear, input_parallel, "cublas")[:num_tokens]
    if sp_fused_matmul_eligible(linear):
        if getattr(linear, "_sp_use_cutlass", False):
            return _all_gather_matmul(linear, input_parallel, "auto")[:num_tokens]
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
    full = _full_weights.get(linear)
    if full is not None and bias is None and not torch.compiler.is_compiling():
        rows = _ce_gather.exchange_rows(x)
        if rows is not None:
            return torch.nn.functional.linear(rows, full)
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
