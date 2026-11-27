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

import contextlib
import logging
import math
from typing import Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import (
    get_buffer,
    get_exec,
    get_flags,
    get_forward,
    get_parallel,
    get_schedule,
    get_spec,
)
from sglang.srt.utils.common import ceil_align

logger = logging.getLogger(__name__)

# Architectures whose decoder layers route attention/MLP through
# layer boundaries with the standard participant linears, and for which SP
# has been validated. Other models reject --enable-layernorm-sp at construction.
# The mechanism is generic; extend the allowlist as families are validated.
MUSE_SP_ARCHITECTURES = frozenset({"MuseSparkForConditionalGeneration"})
SP_SUPPORTED_ARCHITECTURES = MUSE_SP_ARCHITECTURES | frozenset({"Qwen3ForCausalLM"})

# --layernorm-sp-min-tokens default for Muse Spark without a MoE all-to-all. Custom
# all-reduce v2 takes the [T, 4096] bf16 MoE all-reduce up to the default 16 MiB
# cap, SGLANG_CUSTOM_ALL_REDUCE_V2_MAX_SIZE_KB (T = 2048); above it both stock
# all-reduces run on NCCL, which RS + AG match.
MUSE_REPLICATED_MOE_SP_MIN_TOKENS = 2048


def is_muse_spark_architecture(architecture: Optional[str]) -> bool:
    return architecture in MUSE_SP_ARCHITECTURES


def resolve_layernorm_sp_min_tokens(
    min_tokens: Optional[int], *, replicated_moe: bool
) -> int:
    """--layernorm-sp-min-tokens, or its default when unset: 0 (every extend runs
    SP), or MUSE_REPLICATED_MOE_SP_MIN_TOKENS for Muse SP with replicated-token MoE."""
    if min_tokens is not None:
        return min_tokens
    return MUSE_REPLICATED_MOE_SP_MIN_TOKENS if replicated_moe else 0


def uses_replicated_moe_sp() -> bool:
    """Muse SP without FlashInfer A2A or MegaMoE: every rank runs its local experts
    on the all-gathered tokens, as the non-SP replicated-token EP path does."""
    return (
        get_exec().moe.moe_a2a_backend == "none"
        and not get_parallel().enable_megamoe_for_layernorm_sp
    )


def projects_dflash_taps_on_token_shard() -> bool:
    """Whether a DFLASH draft's context projection runs on each rank's token
    shard of the target's captured taps under Muse prefill SP.

    The target then all-gathers the projected ``[T, hidden]`` draft context
    instead of the ``[T, taps * hidden]`` taps. The draft keeps its full ``fc``
    weight for it; its decode projection does not change.
    """
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    sp = get_flags().sp
    algorithm = SpeculativeAlgorithm.from_string(get_spec().speculative_algorithm)
    return sp.enabled and sp.replicated_moe and algorithm.is_dflash()


def initialize_layernorm_sp(*, model_config) -> None:
    """Materialize ``flags.sp``; runs once per worker after distributed setup,
    alongside ``initialize_dp_attention``."""
    architectures = model_config.hf_config.architectures
    sp = get_flags().sp
    sp.enabled = bool(
        get_parallel().enable_layernorm_sp
        and architectures
        and architectures[0] in SP_SUPPORTED_ARCHITECTURES
    )
    if not sp.enabled:
        return
    replicated_moe = (
        is_muse_spark_architecture(architectures[0]) and uses_replicated_moe_sp()
    )
    sp.min_tokens = resolve_layernorm_sp_min_tokens(
        get_parallel().layernorm_sp_min_tokens, replicated_moe=replicated_moe
    )
    if not replicated_moe:
        return
    sp.replicated_moe = True
    schedule = get_schedule()
    if schedule.chunked_prefill_size > 0:
        max_tokens = max(schedule.chunked_prefill_size, schedule.max_prefill_tokens)
        rows = ceil_align(max_tokens, get_parallel().tp_group.world_size)
        sp.gather_buffer_bytes = rows * model_config.hidden_size * 2
    logger.info(
        "Muse prefill SP on for extend batches above %d tokens (rank %d, %s).",
        sp.min_tokens,
        get_parallel().tp_group.rank_in_group,
        (
            "all-reduce: deterministic inference"
            if envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get()
            else "reduce-scatter"
        ),
    )
    if projects_dflash_taps_on_token_shard():
        logger.info(
            "Muse DFlash taps projected on the token shard under prefill SP (rank %d).",
            get_parallel().tp_group.rank_in_group,
        )


def layernorm_sp_enabled() -> bool:
    return get_flags().sp.enabled


def runs_sp(forward_mode, num_tokens: Optional[int] = None) -> bool:
    """Whether this forward runs SP: an enabled model, prefill only, and more
    than --layernorm-sp-min-tokens tokens. ``num_tokens`` is the replicated
    (pre-scatter) token count; for a captured prefill graph that is its padded
    bucket, at capture and replay. Every in-tree caller passes it, so the entry
    scatter and the exit gathers decide alike for one pass; the threshold is a
    captured bucket (``validate_layernorm_sp_min_tokens``), so a pass and its
    bucket fall on the same side of it. ``num_tokens=None`` means no token gate.

    Code outside the CUDA-graph-captured region must use this and not
    ``get_forward().sp_active``: Python writes made inside that region do not
    re-execute on graph replay, so the flag is stale there.
    """
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    sp = get_flags().sp
    return (
        sp.enabled
        and forward_mode == ForwardMode.EXTEND
        and (num_tokens is None or num_tokens > sp.min_tokens)
    )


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


_GATHER_BUFFER = "layernorm_sp_gather"


def _gather_workspace(shape, like: torch.Tensor) -> Optional[torch.Tensor]:
    """A ``shape`` view of the persistent gather buffer, or None if it is smaller."""
    nbytes = math.prod(shape) * like.element_size()
    capacity = get_flags().sp.gather_buffer_bytes
    if nbytes > capacity:
        return None
    buffer = get_buffer(
        _GATHER_BUFFER,
        lambda: torch.zeros(capacity, dtype=torch.uint8, device=like.device),
    )
    return buffer[:nbytes].view(like.dtype).view(shape)


def sp_gather_tokens(local: torch.Tensor, num_tokens: int) -> torch.Tensor:
    """``sp_exit_gather`` into one persistent buffer; the result is valid only
    until the next use of that buffer.

    For in-layer gathers that the next op on the same stream consumes (the qkv
    input, the MoE input): sharing one buffer keeps them out of the prefill CUDA
    graph pool. Falls back to a per-call output when the buffer is not sized.
    """
    tp_group = get_parallel().tp_group
    local = local.contiguous()
    output = _gather_workspace(
        (local.shape[0] * tp_group.world_size, *local.shape[1:]), local
    )
    if output is None:
        return sp_exit_gather(local, num_tokens=num_tokens)
    if tp_group.world_size == 1:
        output.copy_(local)
    else:
        tp_group.all_gather_into_tensor(output, local)
    return output[:num_tokens]


def sp_rowwise_at_replicated_shape(fn, local: torch.Tensor) -> torch.Tensor:
    """``fn(local)`` for a row-wise ``fn`` of this rank's token rows.

    It is evaluated on a ``[num_tokens, ...]`` operand that holds ``local`` in its
    leading rows: a GEMM then sees the non-SP row count and cuBLAS flags, picks
    stock's algorithm (at ``T / tp`` rows it may pick split-K) and returns stock's
    rows. The operand is the persistent gather buffer, so call it before the next
    gather.
    """
    operand = _gather_workspace((sp_num_tokens(), *local.shape[1:]), local)
    if operand is None:
        operand = local.new_empty((sp_num_tokens(), *local.shape[1:]))
    operand[: local.shape[0]].copy_(local)
    return fn(operand)[: local.shape[0]]


def sp_gather_routing(
    topk_scores: torch.Tensor, topk_ids: torch.Tensor, num_tokens: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """All-gather fp32 top-k weights and int32 top-k ids in one collective."""
    top_k = topk_ids.shape[-1]
    packed = torch.cat((topk_ids, topk_scores.view(torch.int32)), dim=-1)
    gathered = sp_exit_gather(packed, num_tokens=num_tokens)
    return (
        gathered[:, top_k:].contiguous().view(torch.float32),
        gathered[:, :top_k].contiguous(),
    )


def sp_reduce_scatter_tokens(full: torch.Tensor) -> torch.Tensor:
    """g-bar for a replicated-token partial sum: reduce ``[M, h]`` over the TP
    group and keep this rank's ``[M_pad/tp, h]`` shard, the rows
    ``sp_entry_scatter`` gives it (padding rows are zeros).

    The partial sum is zero-padded to a multiple of tp_size and reduce-scattered
    in place (NCCL's in-place mode): this rank's shard of the sum is written over
    its own rows of the partial sum, so the result is the view the all-reduce path
    returns and no output is allocated. This is the bf16 collective class of the
    non-SP all-reduce with half its bytes, summed in another order. With
    deterministic inference on, the ``[M, h]`` sum is all-reduced over the TP
    group instead and this rank's slice is kept.
    """
    tp_group = get_parallel().tp_group
    tp_size = tp_group.world_size
    padded = ceil_align(full.shape[0], tp_size)
    if tp_size > 1 and not envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get():
        if padded != full.shape[0]:
            full = torch.nn.functional.pad(full, (0, 0, 0, padded - full.shape[0]))
        full = full.contiguous()
        output = full.tensor_split(tp_size)[tp_group.rank_in_group]
        tp_group.reduce_scatter_tensor(output, full)
        return output
    if tp_size > 1:
        full = tp_group.all_reduce(full)
    if padded != full.shape[0]:
        full = torch.nn.functional.pad(full, (0, 0, 0, padded - full.shape[0]))
    return full.tensor_split(tp_size)[tp_group.rank_in_group]


@contextlib.contextmanager
def shard_gemm_precision(sp_active: bool):
    """Keep sequence-shard bf16 GEMMs at the replicated GEMM's precision class.

    At ``M = T / tp`` cuBLAS can choose split-K where the full-``T`` GEMM does
    not; disallowing reduced-precision reduction keeps its partial sums in fp32.
    """
    if not sp_active:
        yield
        return
    matmul = torch.backends.cuda.matmul
    previous = matmul.allow_bf16_reduced_precision_reduction
    matmul.allow_bf16_reduced_precision_reduction = False
    try:
        yield
    finally:
        matmul.allow_bf16_reduced_precision_reduction = previous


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


def sp_fused_matmul_eligible(linear) -> bool:
    """Whether the selected fused matmul+collective path applies.

    Muse Spark selects CUTLASS; other models keep the Torch symmetric-memory
    path. Both require an unquantized, bias-free bf16/fp16 linear. The decision
    depends only on static layer properties and is identical across TP ranks.
    The replicated-token MoE path keeps plain NCCL, the collective family of the
    all-reduce it replaces.
    """
    if (
        get_flags().sp.replicated_moe
        or not (_HAS_TORCH_SYMM_MEM_FUSED or getattr(linear, "_sp_use_cutlass", False))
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
    gathered = sp_gather_tokens(input_parallel, num_tokens=num_tokens)
    return linear.quant_method.apply(linear, gathered, bias)


def row_parallel_gbar_matmul(linear, input_: torch.Tensor, bias) -> torch.Tensor:
    """Megatron SP g-bar for a RowParallelLinear participant (o_proj / down).

    Computes ``input_ @ weight.T`` and reduce-scatters (sum) the result across the
    TP group along dim 0, leaving this rank's ``[M_pad/tp, h]`` shard. The token
    dim is padded to a multiple of tp_size (padding rows are zeros, dropped by the
    exit gather). Eligible Muse Spark layers use one CUTLASS GEMM with a
    multicast reduce-scatter epilogue; other models retain their existing path.
    """
    if get_flags().sp.replicated_moe:
        # The GEMM sees all M tokens, as without SP.
        return sp_reduce_scatter_tokens(
            linear.quant_method.apply(linear, input_.contiguous(), bias)
        )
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
    full = linear.quant_method.apply(linear, x, bias)
    output = full.new_empty((padded // tp_size, *full.shape[1:]))
    get_parallel().tp_group.reduce_scatter_tensor(output, full)
    return output
