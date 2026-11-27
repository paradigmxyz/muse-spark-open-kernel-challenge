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

from sglang.srt.environ import envs
from sglang.srt.layers import okc_gemm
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


_sp_min_tokens = 0
SP_FUSED_MIN_TOKENS = 8192


def initialize_layernorm_sp(*, model_config) -> None:
    """Materialize ``flags.sp.enabled``; runs once per worker after distributed
    setup, alongside ``initialize_dp_attention``."""
    global _sp_min_tokens
    architectures = model_config.hf_config.architectures
    architecture = architectures[0] if architectures else None
    explicit = bool(
        get_parallel().enable_layernorm_sp
        and architecture in SP_SUPPORTED_ARCHITECTURES
    )
    hopper = not explicit and _muse_hopper_sp_supported(architecture)
    get_flags().sp.enabled = explicit or hopper
    _sp_min_tokens = _hopper_sp_min_tokens() if hopper else 0
    if hopper:
        logger.info("Muse Spark SP prefill armed: EXTEND forwards above %d tokens", _sp_min_tokens)


def _muse_hopper_sp_supported(architecture: Optional[str]) -> bool:
    from sglang.srt.runtime_context import get_exec, get_spec

    parallel = get_parallel()
    spec = get_spec().speculative_algorithm
    return (
        is_muse_spark_architecture(architecture)
        and (spec is None or str(spec).upper() == "DFLASH")
        and envs.SGLANG_OPT_MUSE_SP_PREFILL_MIN_TOKENS.get() > 0
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability() == (9, 0)
        and parallel.tp_size == 8
        and parallel.attn_tp_size == parallel.tp_size
        and parallel.moe_ep_size == parallel.tp_size
        and parallel.pp_size == 1
        and get_exec().moe.moe_a2a_backend == "none"
    )


def _hopper_sp_min_tokens() -> int:
    from sglang.srt.arg_groups.cuda_graph_hook import (generate_prefill_cuda_graph_batch_sizes)

    want = envs.SGLANG_OPT_MUSE_SP_PREFILL_MIN_TOKENS.get()
    buckets = generate_prefill_cuda_graph_batch_sizes(2 * want + 4096)
    return next(s for s in buckets if s >= want)


def sp_min_tokens() -> int:
    return _sp_min_tokens


def layernorm_sp_enabled() -> bool:
    return get_flags().sp.enabled


def runs_sp(forward_mode, num_tokens: Optional[int] = None) -> bool:
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    if not (layernorm_sp_enabled() and forward_mode == ForwardMode.EXTEND):
        return False
    return _sp_min_tokens == 0 or (num_tokens is not None and num_tokens > _sp_min_tokens)


class _SPForwardState:
    """Real (unpadded) token count of the current SP forward.

    An instance attribute, not a ForwardFlags int slot: this is read inside
    torch.compile-traced linear code, where dynamo gives an attribute-source int
    automatic-dynamic, while a dict-slot int recompiles per sequence length.
    """

    num_tokens: int = 0
    num_valid: Optional[torch.Tensor] = None
    local_valid: Optional[torch.Tensor] = None


_sp_state = _SPForwardState()


def set_sp_num_tokens(num_tokens: int) -> None:
    _sp_state.num_tokens = num_tokens


def sp_num_tokens() -> int:
    return _sp_state.num_tokens


def set_sp_num_valid(num_valid: Optional[torch.Tensor], num_tokens: int = 0) -> None:
    _sp_state.num_valid, _sp_state.local_valid = num_valid, None
    if num_valid is not None and num_tokens:
        tp_group = get_parallel().tp_group
        rows = ceil_align(num_tokens, tp_group.world_size) // tp_group.world_size
        _sp_state.local_valid = torch.clamp(num_valid.reshape(1) - rows * tp_group.rank_in_group, 0, rows)


def sp_num_valid() -> Optional[torch.Tensor]:
    return _sp_state.num_valid


def sp_local_valid() -> Optional[torch.Tensor]:
    return _sp_state.local_valid


ROW_KEPT = 2**31 - 1
_row_limits: Optional[torch.Tensor] = None


def verify_row_limits(device) -> torch.Tensor:
    global _row_limits
    if _row_limits is None:
        _row_limits = torch.full((4096,), ROW_KEPT, dtype=torch.int32, device=device)
    return _row_limits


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


_sp_fused_tokens = 0
_sp_fused_captured = False


def _sp_fused_forward() -> bool:
    global _sp_fused_tokens, _sp_fused_captured
    tokens = sp_num_tokens()
    if not envs.SGLANG_OPT_MUSE_SP_FUSED_COLLECTIVES.get() or tokens < SP_FUSED_MIN_TOKENS:
        return False
    _sp_fused_captured = _sp_fused_captured or torch.cuda.is_current_stream_capturing()
    if tokens > _sp_fused_tokens:
        if _sp_fused_captured:
            return False
        _sp_fused_tokens = tokens
    return True


def keep_full_weight(linear, loaded_weight: torch.Tensor) -> None:
    if envs.SGLANG_OPT_MUSE_SP_O_PROJ_FULL.get() and layernorm_sp_enabled() and sp_min_tokens() > 0:
        linear.sp_full = loaded_weight.to(device=linear.weight.device, dtype=linear.weight.dtype).contiguous()
        if okc_gemm.SP_DENSE_LT:
            okc_gemm.prepare(linear.sp_full)


def sp_fused_matmul_eligible(linear) -> bool:
    """Whether the selected fused matmul+collective path applies.

    Muse Spark selects CUTLASS; other models keep the Torch symmetric-memory
    path. Both require an unquantized, bias-free bf16/fp16 linear. The decision
    depends only on static layer properties and is identical across TP ranks.
    """
    if (
        not (_HAS_TORCH_SYMM_MEM_FUSED or getattr(linear, "_sp_use_cutlass", False))
        or (getattr(linear, "_sp_use_nccl", False) and not _sp_fused_forward())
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
        group_name = get_parallel().tp_group.device_group.group_name
        _, mm_outputs = torch.ops.symm_mem.fused_all_gather_matmul(
            input_parallel.contiguous(),
            [linear.weight.t()],
            gather_dim=0,
            group_name=group_name,
        )
        return mm_outputs[0][:num_tokens]
    if getattr(linear, "_sp_use_nccl", False):
        from sglang.srt.layers import okc_moe_prefill

        if got := okc_moe_prefill.sp_gather(input_parallel, buf=0):
            return linear.quant_method.apply(linear, got[id(input_parallel)][:num_tokens], bias)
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
    full = getattr(linear, "sp_full", None)
    if full is not None:
        from sglang.srt.layers import okc_moe_prefill

        output = okc_moe_prefill.sp_o_full(x, full) if SP_FUSED_MIN_TOKENS <= sp_num_tokens() or okc_moe_prefill.sp_plane(padded) else None
        if output is not None:
            return output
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
    full = linear.quant_method.apply(linear, x, bias)
    output = full.new_empty((padded // tp_size, *full.shape[1:]))
    get_parallel().tp_group.reduce_scatter_tensor(output, full)
    return output
