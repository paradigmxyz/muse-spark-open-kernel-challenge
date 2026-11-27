# Modified by EdDiboi, 2026-11-13: Muse Spark SP without an A2A backend, above a floor.
# Modified by EdDiboi, 2026-11-13: Torch symm-mem ops for Muse qkv/o_proj on Hopper.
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

Muse Spark reaches its experts through the FlashInfer A2A or MegaMoE, or, with no
A2A backend, by all-gathering the normed expert input and the routes and
reduce-scattering the experts' output (gather mode). Gather mode runs SP only above
``flags.sp.min_tokens``, so smaller extends keep their custom all-reduce.

SP runs for prefill (EXTEND) only and is off by default; with the flag off, no SP
collective or kernel runs.
"""

from __future__ import annotations

from typing import Optional, Set

import torch

from sglang.srt.layers.communication.row_split import PREFILL_SPLIT_MIN_TOKENS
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

# For startup_note(): every token count SP ran at so far.
_sp_sizes: Set[int] = set()


def is_muse_spark_architecture(architecture: Optional[str]) -> bool:
    return architecture in MUSE_SP_ARCHITECTURES


def gathers_experts() -> bool:
    """Whether Muse Spark SP runs the experts on all-gathered rows (gather mode).

    Without MegaMoE or an A2A backend, every rank runs its local experts on all
    rows, as in TP prefill. Reads the config bags, so it is valid before
    ``initialize_moe_config``.
    """
    return (
        not get_parallel().enable_megamoe_for_layernorm_sp
        and get_exec().moe.moe_a2a_backend == "none"
    )


def initialize_layernorm_sp(*, model_config) -> None:
    """Materialize ``flags.sp``; runs once per worker after distributed
    setup, alongside ``initialize_dp_attention``."""
    architectures = model_config.hf_config.architectures
    flags = get_flags().sp
    flags.enabled = bool(
        get_parallel().enable_layernorm_sp
        and architectures
        and architectures[0] in SP_SUPPORTED_ARCHITECTURES
    )
    # Gather mode keeps extends of up to this many tokens on the custom all-reduce.
    flags.min_tokens = (
        PREFILL_SPLIT_MIN_TOKENS
        if flags.enabled
        and is_muse_spark_architecture(architectures[0])
        and gathers_experts()
        else 0
    )


def layernorm_sp_enabled() -> bool:
    return get_flags().sp.enabled


def runs_sp(forward_mode, *, num_tokens: Optional[int] = None) -> bool:
    """Whether this forward runs SP: an enabled model, prefill only, and more than
    ``flags.sp.min_tokens`` tokens when that floor is set.

    ``num_tokens`` is required once a floor is set. It must be the count the
    CUDA-graph-captured body saw (the capture bucket on replay), so the body and
    the eager tail take the same branch.
    Code outside the CUDA-graph-captured region must use this and not
    ``get_forward().sp_active``: Python writes made inside that region do not
    re-execute on graph replay, so the flag is stale there.
    """
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    if not (layernorm_sp_enabled() and forward_mode == ForwardMode.EXTEND):
        return False
    min_tokens = get_flags().sp.min_tokens
    if min_tokens == 0:
        return True
    if num_tokens is None:
        raise ValueError("runs_sp needs num_tokens when flags.sp.min_tokens is set")
    return num_tokens > min_tokens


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
    _sp_sizes.add(num_tokens)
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


def sp_all_gather(shard: torch.Tensor) -> torch.Tensor:
    """g: all-gather the per-rank shards, ``[rows, ...]``, to ``[rows * tp, ...]``."""
    tp_group = get_parallel().tp_group
    if tp_group.world_size == 1:
        return shard
    shard = shard.contiguous()
    output = shard.new_empty((shard.shape[0] * tp_group.world_size, *shard.shape[1:]))
    tp_group.all_gather_into_tensor(output, shard)
    return output


def sp_reduce_scatter(full: torch.Tensor) -> torch.Tensor:
    """g-bar: sum ``full`` over the TP group and keep this rank's shard of rows.

    The row count must be a multiple of tp_size; rank r keeps rows
    ``[r * rows / tp, (r + 1) * rows / tp)``.
    """
    tp_group = get_parallel().tp_group
    if tp_group.world_size == 1:
        return full
    output = full.new_empty((full.shape[0] // tp_group.world_size, *full.shape[1:]))
    tp_group.reduce_scatter_tensor(output, full.contiguous())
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

    No-op unless this forward runs SP. The token count comes from ``input_ids``
    and the predicate from ``runs_sp``, so this stays correct on CUDA graph
    replay, where the writes made inside the captured region do not re-execute.
    """
    if input_ids is None or not runs_sp(
        forward_mode=forward_mode, num_tokens=input_ids.shape[0]
    ):
        return hidden_states, hidden_states_before_norm
    num_tokens = input_ids.shape[0]
    hidden_states = sp_exit_gather(hidden_states, num_tokens=num_tokens)
    if hidden_states_before_norm is not None:
        hidden_states_before_norm = sp_exit_gather(
            hidden_states_before_norm, num_tokens=num_tokens
        )
    get_forward().set("sp_active", False)
    return hidden_states, hidden_states_before_norm


def startup_note() -> str:
    """SP on or off, its floor and expert mode, and the token counts SP ran at so
    far (CUDA graph capture runs before the note)."""
    flags = get_flags().sp
    if not flags.enabled:
        return "LayerNorm SP off"
    # Only gather mode sets a floor.
    if flags.min_tokens:
        scope = "above %d tokens, experts on all-gathered rows" % flags.min_tokens
    else:
        scope = "at every prefill size"
    sizes = sorted(_sp_sizes)
    return "LayerNorm SP on %s; SP ran at %d sizes so far: %s" % (
        scope,
        len(sizes),
        " ".join(str(size) for size in sizes) or "none",
    )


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


# Muse Spark's mark for the Torch symmetric-memory ops; only its startup check
# (layers/communication/sp_symm_mem.py) sets it, on Hopper qkv_proj and o_proj.
SYMM_MEM = "symm_mem"


def _model_collective(linear) -> Optional[str]:
    # "cutlass", "nccl" or SYMM_MEM: Muse Spark sets it on every participant linear;
    # other models leave it unset.
    return getattr(linear, "_sp_collective", None)


def _fusable(linear) -> bool:
    if linear.bias is not None:
        return False
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    if not isinstance(linear.quant_method, UnquantizedLinearMethod):
        return False
    return linear.weight.dtype in (torch.bfloat16, torch.float16)


def symm_mem_fused_eligible(linear) -> bool:
    """Whether Torch's symmetric-memory ops exist and fit ``linear``: unquantized,
    bias-free bf16/fp16."""
    return _HAS_TORCH_SYMM_MEM_FUSED and _fusable(linear)


def sp_fused_matmul_eligible(linear) -> bool:
    """Whether the selected fused matmul+collective path applies.

    Muse Spark selects CUTLASS on Blackwell. On Hopper its startup check may select
    the Torch symmetric-memory ops (SYMM_MEM) for qkv_proj and o_proj; every other
    Muse participant keeps plain NCCL. Other models keep the Torch symmetric-memory
    path. All require an unquantized, bias-free bf16/fp16 linear. The decision is
    identical across TP ranks: static layer properties plus the mark, which for
    SYMM_MEM comes from the TP-agreed startup check; ``_uses_fused_path`` adds the
    row counts that check validated.
    """
    collective = _model_collective(linear)
    if collective == "nccl":
        return False
    if collective == "cutlass":
        return _fusable(linear)
    return symm_mem_fused_eligible(linear)


def _uses_fused_path(linear, *, rows: int) -> bool:
    """sp_fused_matmul_eligible; SYMM_MEM also needs one of the row counts (padded
    tokens) its startup check validated and sized the symmetric workspace for."""
    if not sp_fused_matmul_eligible(linear):
        return False
    return _model_collective(linear) != SYMM_MEM or rows in linear._sp_symm_mem_rows


def torch_symm_mem_group_name(collective: Optional[str]) -> str:
    """The TP process group that keys the Torch symmetric workspace of a mark."""
    tp_group = get_parallel().tp_group
    if collective == SYMM_MEM:
        # As for custom all-reduce v2: a CPU-group rendezvous creates no NCCL
        # communicator before the KV cache is sized.
        return tp_group.cpu_group.group_name
    return tp_group.device_group.group_name


def column_parallel_g_matmul(
    linear, input_parallel: torch.Tensor, bias
) -> torch.Tensor:
    """Megatron SP g for a ColumnParallelLinear participant (qkv / gate_up).

    The input is this rank's sequence shard ``[M_pad/tp, K]``; all-gather it back
    to the full sequence, matmul, and narrow to the real token count (recorded at
    the entry scatter). Muse Spark layers marked "cutlass" use one CUTLASS GEMM with
    tile-gated all-gather; SYMM_MEM layers and other models use the Torch op.
    """
    num_tokens = sp_num_tokens()
    tp_size = get_parallel().tp_group.world_size
    if _uses_fused_path(linear, rows=input_parallel.shape[0] * tp_size):
        if _model_collective(linear) == "cutlass":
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
        group_name = torch_symm_mem_group_name(_model_collective(linear))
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
    exit gather). Muse Spark layers marked "cutlass" use one CUTLASS GEMM with a
    multicast reduce-scatter epilogue; SYMM_MEM layers and other models use the
    Torch op, which sums the bf16 partials in fp32.
    """
    tp_size = linear.tp_group.world_size if linear.tp_group is not None else 1
    x = input_.contiguous()
    num_tokens = x.shape[0]
    padded = ceil_align(num_tokens, tp_size)
    if padded != num_tokens:
        x = torch.nn.functional.pad(x, (0, 0, 0, padded - num_tokens))
    if _uses_fused_path(linear, rows=padded):
        if _model_collective(linear) == "cutlass":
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
        group_name = torch_symm_mem_group_name(_model_collective(linear))
        return torch.ops.symm_mem.fused_matmul_reduce_scatter(
            x,
            linear.weight.t(),
            "sum",
            scatter_dim=0,
            group_name=group_name,
        )
    return sp_reduce_scatter(linear.quant_method.apply(linear, x, bias))
