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

from typing import Optional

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


def use_plain_collectives(*, min_tokens: int) -> None:
    """Run SP on NCCL gathers and reduce-scatters only, above ``min_tokens`` tokens.

    For a model whose experts see every token (no A2A dispatch): below the floor the
    replicated path keeps its custom all-reduce, which the collectives would not beat.
    """
    sp = get_flags().sp
    sp.min_tokens = min_tokens
    sp.fused_matmul = False


def reduce_scatter_text_embedding() -> None:
    """Deliver the text embedding as each rank's row block instead of replicated.

    For a model whose SP entry scatter is the only reader of the embedding rows.
    """
    get_flags().sp.row_shard_embedding = True


def gather_last_tokens_at_exit() -> None:
    """Gather only each request's last token when the SP region ends.

    For a model whose logits processor and draft read nothing else of the final
    hidden states; forwards that do keep the full gather.
    """
    get_flags().sp.last_token_exit = True


# Per-shard gather + GEMM pays about 2 * tp_size extra launches per layer to hide one
# GEMM, which on an H200 is 0.87 ms at 16,384 rows and scales with the rows. Estimated
# from one-GPU timings to pay off near 4K tokens on 8 ranks; doubled, not measured there.
_GATHER_OVERLAP_MIN_TOKENS = 8192


def overlap_gather_with_matmul(linears) -> bool:
    """Run these participants' gather + GEMM one rank shard at a time.

    A rank multiplies its own rows at once and each peer's rows when their copy
    lands, so the copies overlap the GEMMs instead of preceding them. For plain
    collectives on NVLink GPUs, on forwards of ``_GATHER_OVERLAP_MIN_TOKENS`` or
    more. Returns False, changing nothing, when the CUDA driver bindings, the TP
    size or a layer do not allow it.
    """
    from sglang.kernels.ops.communication.sp_collective_gemm import _TILE_N
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    try:
        import cuda.bindings.driver  # noqa: F401
    except ImportError:
        return False
    if get_parallel().tp_group.world_size not in (2, 4, 8):
        return False
    if not all(
        linear.bias is None
        and isinstance(linear.quant_method, UnquantizedLinearMethod)
        and linear.weight.shape[0] % _TILE_N == 0
        and linear.weight.shape[1] % 8 == 0
        for linear in linears
    ):
        return False
    for linear in linears:
        linear._sp_overlaps_gather = True
    return True


def runs_sp(forward_mode, *, num_tokens: Optional[int] = None) -> bool:
    """Whether this forward runs SP: an enabled model, prefill only.

    Code outside the CUDA-graph-captured region must use this and not
    ``get_forward().sp_active``: Python writes made inside that region do not
    re-execute on graph replay, so the flag is stale there.

    ``num_tokens`` is the replicated token count of the forward. With a floor set,
    every caller must pass it so the entry scatter and the exit gathers agree.
    """
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    if not (layernorm_sp_enabled() and forward_mode == ForwardMode.EXTEND):
        return False
    min_tokens = get_flags().sp.min_tokens
    if min_tokens == 0:
        return True
    if num_tokens is None:
        raise ValueError("runs_sp needs num_tokens when SP has a token floor")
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
    if input_ids is None:
        return hidden_states, hidden_states_before_norm
    num_tokens = input_ids.shape[0]
    if not runs_sp(forward_mode, num_tokens=num_tokens):
        return hidden_states, hidden_states_before_norm
    hidden_states = sp_exit_gather(hidden_states, num_tokens=num_tokens)
    if hidden_states_before_norm is not None:
        hidden_states_before_norm = sp_exit_gather(
            hidden_states_before_norm, num_tokens=num_tokens
        )
    get_forward().set("sp_active", False)
    return hidden_states, hidden_states_before_norm


def embedding_arrives_row_sharded(forward_mode, *, num_tokens: int) -> bool:
    """Whether this forward's entry scatter reads only this rank's row block.

    The entry scatter reaches the same verdict from the same replicated token count.
    """
    return get_flags().sp.row_shard_embedding and runs_sp(
        forward_mode, num_tokens=num_tokens
    )


def exits_with_last_tokens(forward_mode, *, num_tokens: int) -> bool:
    return get_flags().sp.last_token_exit and runs_sp(
        forward_mode, num_tokens=num_tokens
    )


def sp_exit_gather_last_tokens(
    hidden_states: torch.Tensor, *, extend_seq_lens: torch.Tensor, num_tokens: int
) -> torch.Tensor:
    """Rows ``cumsum(extend_seq_lens) - 1`` of the gathered sequence; leaves the region.

    Every rank sends its candidate row for each request and the owner's copy is kept,
    so the result has the bits of ``sp_exit_gather(...)[last_index]``.
    """
    tp_group = get_parallel().tp_group
    tp_size = tp_group.world_size
    rows_per_rank = hidden_states.shape[0]
    # torch indexing wraps a negative index over the gathered length; keep that.
    last_index = torch.remainder(
        torch.cumsum(extend_seq_lens, dim=0, dtype=torch.long) - 1, num_tokens
    )
    get_forward().set("sp_active", False)
    if tp_size == 1:
        return hidden_states[last_index]
    owner = torch.div(last_index, rows_per_rank, rounding_mode="floor")
    local_index = (last_index - tp_group.rank_in_group * rows_per_rank).clamp_(
        0, rows_per_rank - 1
    )
    # A rank's row for a request it does not own is never selected below.
    candidates = hidden_states[local_index]
    num_requests = candidates.shape[0]
    gathered = candidates.new_empty((tp_size * num_requests, *candidates.shape[1:]))
    tp_group.all_gather_into_tensor(gathered, candidates)
    request = torch.arange(num_requests, device=last_index.device)
    return gathered.view(tp_size, num_requests, *candidates.shape[1:])[owner, request]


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
    if not get_flags().sp.fused_matmul:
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
        group_name = get_parallel().tp_group.device_group.group_name
        _, mm_outputs = torch.ops.symm_mem.fused_all_gather_matmul(
            input_parallel.contiguous(),
            [linear.weight.t()],
            gather_dim=0,
            group_name=group_name,
        )
        return mm_outputs[0][:num_tokens]
    if (
        getattr(linear, "_sp_overlaps_gather", False)
        and num_tokens >= _GATHER_OVERLAP_MIN_TOKENS
        and input_parallel.ndim == 2
        and input_parallel.dtype == linear.weight.dtype == torch.bfloat16
    ):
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
            backend="cublas",
        )[:num_tokens]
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
    full = linear.quant_method.apply(linear, x, bias)
    output = full.new_empty((padded // tp_size, *full.shape[1:]))
    get_parallel().tp_group.reduce_scatter_tensor(output, full)
    return output
