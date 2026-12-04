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
nothing in this module executes. The exception is Muse Spark on Hopper (SM90)
with the Marlin MoE runner, where SP turns on without the flag
(SGLANG_OPT_MUSE_SPARK_PREFILL_SP) for large extend batches only, at the sizes a
startup check of the model binds (``set_sp_prefill_sizes``). There the
participant linears use the plain NCCL all-gather / reduce-scatter around the
stock GEMMs and the MoE all-gathers its input instead of the expert all-to-all.
"""

from __future__ import annotations

import logging
from typing import Iterable, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_flags,
    get_forward,
    get_lora,
    get_parallel,
    get_spec,
)
from sglang.srt.utils.common import ceil_align, get_device_capability, is_cuda

logger = logging.getLogger(__name__)

# Architectures whose decoder layers route attention/MLP through
# layer boundaries with the standard participant linears, and for which SP
# has been validated. Other models reject --enable-layernorm-sp at construction.
# The mechanism is generic; extend the allowlist as families are validated.
MUSE_SP_ARCHITECTURES = frozenset({"MuseSparkForConditionalGeneration"})
SP_SUPPORTED_ARCHITECTURES = MUSE_SP_ARCHITECTURES | frozenset({"Qwen3ForCausalLM"})


# Adapted from https://github.com/ZhimaoL/sglang commits efbc609c, 8d1527c2 (Apache-2.0)
# Muse Spark on Hopper runs SP for extend batches of at least this many tokens.
# Derived at TP8 on H200 (other TP sizes are unmeasured): from 8 x 192 = 1536 on,
# every rank's shard launches the norm-residual boundaries with the full batch's
# configuration (the kernel switches at 192 rows). Smaller batches gain little
# over the collectives. Above it SP runs only at the sizes set_sp_prefill_sizes
# publishes: those where the startup check of the MoE projection sharding
# (layers/communication/muse_spark_proj_shard.py) found every rank's row share of
# the pooler and unpooler GEMMs bit for bit equal to the full GEMM's rows.
MUSE_SPARK_HOPPER_SP_MIN_TOKENS = 1536
# How the row-parallel outputs (g-bar) are reduced when no fused collective GEMM
# applies, as on the plain-collective path. False: reduce-scatter, except where the
# unsharded path would sum the tensor in the custom all-reduce (FP32 accumulation),
# which SP then takes too. True: always the unsharded path's all-reduce, keeping
# this rank's rows; the same summation as without SP for twice the traffic.
SP_REDUCE_WITH_ALL_REDUCE = False


def is_muse_spark_architecture(architecture: Optional[str]) -> bool:
    return architecture in MUSE_SP_ARCHITECTURES


def initialize_layernorm_sp(*, model_config) -> None:
    """Materialize ``flags.sp``; runs once per worker after distributed setup,
    alongside ``initialize_dp_attention``."""
    architectures = model_config.hf_config.architectures
    architecture = architectures[0] if architectures else None
    sp = get_flags().sp
    sp.enabled = bool(
        get_parallel().enable_layernorm_sp
        and architecture in SP_SUPPORTED_ARCHITECTURES
    )
    sp.min_tokens = 0
    sp.plain_collectives = False
    sp.sizes = frozenset()
    if (
        sp.enabled
        or not is_muse_spark_architecture(architecture)
        or not envs.SGLANG_OPT_MUSE_SPARK_PREFILL_SP.get()
    ):
        return
    reason = _muse_spark_hopper_refusal(model_config)
    if reason is not None:
        logger.info("Muse Spark sequence-parallel prefill stays off: %s.", reason)
        return
    sp.enabled = True
    sp.min_tokens = MUSE_SPARK_HOPPER_SP_MIN_TOKENS
    sp.plain_collectives = True
    logger.info(
        "Muse Spark sequence-parallel prefill on Hopper for extend batches of "
        "%d+ tokens at the sizes its startup check binds (NCCL collectives, "
        "all-gathered experts).",
        sp.min_tokens,
    )


def _muse_spark_hopper_refusal(model_config) -> Optional[str]:
    """Why Muse Spark cannot run the plain-collective SP prefill, or None.

    Reads only the resolved configuration and the device model, which are the
    same on every TP rank, so every rank decides alike.
    """
    from sglang.srt.model_executor.cuda_graph_config import Backend

    parallel = get_parallel()
    exec_config = get_exec()
    if not is_cuda() or get_device_capability() != (9, 0):
        return "requires a Hopper (SM90) CUDA device"
    if model_config.quantization != "modelopt_fp4":
        return "requires the NVFP4 (modelopt_fp4) checkpoint"
    # "auto" resolves to Marlin for these experts below SM100.
    if exec_config.moe.moe_runner_backend not in ("auto", "marlin"):
        return "requires the Marlin MoE runner"
    if parallel.tp_size <= 1:
        return "requires tensor parallelism"
    if parallel.moe_ep_size != parallel.tp_size or parallel.moe_tp_size != 1:
        return "requires expert parallelism over the whole TP group"
    if parallel.attn_dp_size != 1 or parallel.attn_cp_size != 1:
        return "attention data / context parallelism"
    if parallel.pp_size != 1:
        return "pipeline parallelism"
    # The full backend's eager tail sees the raw token count while its captured
    # body decided at the padded bucket; breakable graphs replay at the bucket.
    prefill_backend = exec_config.graph.cuda_graph_config.prefill.backend
    if prefill_backend not in (Backend.BREAKABLE, Backend.DISABLED):
        return "the prefill CUDA graph backend must be breakable or disabled"
    if exec_config.deterministic.enable_deterministic_inference:
        return "deterministic inference"
    if (
        exec_config.overlap.enable_two_batch_overlap
        or exec_config.overlap.enable_single_batch_overlap
        or get_disagg().enable_pdmux
    ):
        return "batch overlap or PD multiplexing"
    # SP reduces the row-parallel outputs with NCCL's reduce-scatter, which sums
    # as stock's NCCL all-reduce does, or with the custom all-reduce where stock
    # would use it (sp_reduce_scatter). The other all-reduce backends can sum in
    # FP32 and round once, where the reduce-scatter rounds at every hop.
    comm = exec_config.comm
    if (
        comm.enable_torch_symm_mem
        or comm.enable_symm_mem
        or comm.enable_mscclpp
        or comm.enable_nccl_nvls
        or comm.flashinfer_allreduce_fusion_backend is not None
    ):
        return "a non-default all-reduce backend"
    if get_lora().enable_lora:
        return "LoRA"
    algorithm = get_spec().speculative_algorithm
    if algorithm is not None and str(algorithm).upper() not in ("NONE", "DFLASH"):
        return "only DFLASH gathers the sequence-sharded draft context"
    return None


def layernorm_sp_enabled() -> bool:
    return get_flags().sp.enabled


def sp_plain_collectives() -> bool:
    return get_flags().sp.plain_collectives


def runs_sp(forward_mode, num_tokens: Optional[int] = None) -> bool:
    """Whether this forward runs SP: an enabled model, prefill only.

    Code outside the CUDA-graph-captured region must use this and not
    ``get_forward().sp_active``: Python writes made inside that region do not
    re-execute on graph replay, so the flag is stale there.

    With a token floor (``flags.sp.min_tokens``) only batches of at least that
    many tokens run SP, and only at the sizes in ``flags.sp.sizes`` (published by
    ``set_sp_prefill_sizes``; empty until then), so the Muse Spark sites pass the
    row count of the batch they run on: the entry scatter and the exit gathers
    then decide alike. A call without a count (the stock layer-boundary entry)
    never runs a floored SP.
    """
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    sp = get_flags().sp
    if not (sp.enabled and forward_mode == ForwardMode.EXTEND):
        return False
    return sp.min_tokens == 0 or (
        num_tokens is not None
        and num_tokens >= sp.min_tokens
        and num_tokens in sp.sizes
    )


def set_sp_prefill_sizes(sizes: Iterable[int]) -> None:
    """Publish the extend batch sizes the floored (plain-collective) SP runs at.

    Muse Spark calls this once after load, before CUDA graph capture, with the
    captured prefill sizes where its startup check matched every rank's row share
    of the pooler / unpooler GEMMs bit for bit against the full GEMM (the bound
    table is the same on every rank, so every rank decides alike). Under SP each
    rank computes exactly those row shares. Any other size keeps the unsharded
    path."""
    sp = get_flags().sp
    if sp.enabled and sp.min_tokens > 0:
        sp.sizes = frozenset(int(t) for t in sizes if int(t) >= sp.min_tokens)


def sp_prefill_summary() -> Optional[str]:
    """One startup log line: how many captured prefill sizes run the floored SP,
    and which of them do not."""
    sp = get_flags().sp
    if not (sp.enabled and sp.min_tokens > 0):
        return None
    captured = get_exec().graph.cuda_graph_config.prefill.bs or ()
    sizes = sorted({int(t) for t in captured if int(t) >= sp.min_tokens})
    off = [t for t in sizes if t not in sp.sizes]
    return (
        f"Muse Spark sequence-parallel prefill at {len(sizes) - len(off)} of "
        f"{len(sizes)} captured prefill sizes of {sp.min_tokens}+ tokens; off at: "
        f"{', '.join(map(str, off)) or 'none'}"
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
    """
    if (
        not (_HAS_TORCH_SYMM_MEM_FUSED or getattr(linear, "_sp_use_cutlass", False))
        or linear.bias is not None
        or sp_plain_collectives()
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
        group_name = get_parallel().tp_group.device_group.group_name
        return torch.ops.symm_mem.fused_matmul_reduce_scatter(
            x,
            linear.weight.t(),
            "sum",
            scatter_dim=0,
            group_name=group_name,
        )
    return sp_reduce_scatter(linear.quant_method.apply(linear, x, bias))


def _custom_all_reduce_takes(tp_group, full: torch.Tensor) -> bool:
    """Whether the unsharded path's all-reduce would sum ``full`` in the custom
    all-reduce, which accumulates the ranks in FP32 and rounds once. NCCL's
    reduce-scatter rounds each hop's partial sum to the tensor's dtype, as NCCL's
    all-reduce does, so SP keeps stock's summation only by taking the same
    all-reduce wherever stock would."""
    ca_comm = getattr(tp_group, "ca_comm", None)
    return (
        ca_comm is not None and not ca_comm.disabled and ca_comm.should_custom_ar(full)
    )


def sp_reduce_scatter(full: torch.Tensor) -> torch.Tensor:
    """g-bar's collective: this rank's ``[M_pad/tp, ...]`` rows of the sum of
    ``full`` over the TP group, padding the rows to a multiple of tp_size."""
    tp_group = get_parallel().tp_group
    tp_size = tp_group.world_size
    num_tokens = full.shape[0]
    padded = ceil_align(num_tokens, tp_size)
    if padded != num_tokens:
        full = torch.nn.functional.pad(full, (0, 0, 0, padded - num_tokens))
    full = full.contiguous()
    if SP_REDUCE_WITH_ALL_REDUCE or _custom_all_reduce_takes(tp_group, full):
        return tp_group.all_reduce(full).tensor_split(tp_size)[tp_group.rank_in_group]
    output = full.new_empty((padded // tp_size, *full.shape[1:]))
    tp_group.reduce_scatter_tensor(output, full)
    return output
