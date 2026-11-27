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
    get_exec,
    get_flags,
    get_forward,
    get_parallel,
    get_resources,
    max_prefill_buffer_tokens,
)
from sglang.srt.utils.common import ceil_align, ceil_div, get_cuda_graph_max_batch_size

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
    """Whether this forward runs SP: an enabled model, prefill only, and more
    than --layernorm-sp-min-tokens tokens (0 admits every pass).

    ``num_tokens`` is the pass's token count, before the entry scatter. Every
    in-tree caller passes it, so the entry scatter, the layer-boundary entry and
    the exit gathers take the same decision for one pass. In a captured prefill
    graph the entry decides on the bucket size while the exit gather outside
    the graph sees the real count; they agree because the threshold is a
    captured bucket (checked at resolution, ``handle_layernorm_sp``). A caller
    that asks only about decode / verify passes may omit the count: those
    never run SP. An extend pass without it raises.

    Code outside the CUDA-graph-captured region must use this and not
    ``get_forward().sp_active``: Python writes made inside that region do not
    re-execute on graph replay, so the flag is stale there.
    """
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    if not (layernorm_sp_enabled() and forward_mode == ForwardMode.EXTEND):
        return False
    if num_tokens is None:
        raise ValueError(
            "runs_sp needs num_tokens (the pass's token count) for an extend pass: "
            "without it the caller skips --layernorm-sp-min-tokens and, on a pass "
            "at or under the threshold, disagrees with the entry and exit gathers."
        )
    return num_tokens > get_parallel().layernorm_sp_min_tokens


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

    Muse Spark selects CUTLASS or, on the Marlin MoE runner, Torch's fused ops
    where start-up admits them and the plain NCCL collectives below elsewhere
    (``_sp_use_nccl``); other models keep the Torch symmetric-memory path.
    Both fused paths require an unquantized, bias-free bf16/fp16 linear. The
    decision depends only on static layer properties and is identical across
    TP ranks.
    """
    if (
        getattr(linear, "_sp_use_nccl", False)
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
    tile-gated all-gather, or on Marlin Torch's fused all-gather matmul; other
    models retain their existing implementation.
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


def use_fused_sp_matmuls(
    column_linears, column_switch, row_linears, row_switch
) -> None:
    """Put the column participants on torch's fused all-gather matmul and the
    row participants on its fused matmul reduce-scatter, each set on every TP
    rank or on none; once per process, after loading.

    Both ops take the group's one symmetric workspace, which torch replaces
    when a call needs more (and refuses to grow under capture): graphs captured
    before a replacement read freed memory. So it is allocated once, for the
    larger request at the largest pass (the chunked-prefill budget or the
    largest capture bucket; no budget, no op), then each op runs once at that
    pass. One vote, before any collective, covers per op what each rank can
    check alone: its switch (an env field), the op, the participants and the
    allocations made ahead of the call.
    """
    buffers = get_resources().buffers
    if "sp_fused_matmuls" in buffers:
        return
    tp_group = get_parallel().tp_group
    max_tokens = max_prefill_buffer_tokens()
    capture_tokens = get_exec().graph.cuda_graph_config.prefill.bs
    if max_tokens and capture_tokens:
        max_tokens = max(max_tokens, get_cuda_graph_max_batch_size(max(capture_tokens)))
    rows = ceil_div(max_tokens, tp_group.world_size)
    group_name = tp_group.device_group.group_name
    for linear in column_linears + row_linears:
        linear._sp_use_nccl = False
    # torch's symmetric requests: the gather's input shard, the scatter's two
    # output chunks (double-buffered).
    gather_w, scatter_w = column_linears[0].weight, row_linears[0].weight
    gather_bytes = rows * gather_w.shape[1] * gather_w.element_size()
    scatter_bytes = 2 * rows * scatter_w.shape[0] * scatter_w.element_size()
    gather = _stage_fused_op(
        kind="all-gather matmul",
        linears=column_linears,
        switch=column_switch,
        max_tokens=max_tokens,
        a_shape=(rows, gather_w.shape[1]),
        payload_bytes=gather_bytes,
    )
    scatter = _stage_fused_op(
        kind="matmul reduce-scatter",
        linears=row_linears,
        switch=row_switch,
        max_tokens=max_tokens,
        a_shape=(rows * tp_group.world_size, scatter_w.shape[1]),
        payload_bytes=scatter_bytes,
    )
    vote = torch.tensor(
        [gather is not None, scatter is not None], dtype=torch.int32, device="cpu"
    )
    torch.distributed.all_reduce(
        vote, op=torch.distributed.ReduceOp.MIN, group=tp_group.cpu_group
    )
    gather_fused, scatter_fused = map(bool, vote.tolist())
    workspace_bytes = max(
        gather_bytes if gather_fused else 0, scatter_bytes if scatter_fused else 0
    )
    # The scatter's request is the larger one here, so its warm-up allocates the
    # shared workspace and a failure there names its switch.
    if scatter_fused:
        _warm_up_fused_op(
            kind="matmul reduce-scatter",
            switch=row_switch,
            workspace_bytes=workspace_bytes,
            call=lambda: torch.ops.symm_mem.fused_matmul_reduce_scatter(
                scatter[0], scatter[1], "sum", scatter_dim=0, group_name=group_name
            ),
        )
    if gather_fused:
        _warm_up_fused_op(
            kind="all-gather matmul",
            switch=column_switch,
            workspace_bytes=workspace_bytes,
            call=lambda: torch.ops.symm_mem.fused_all_gather_matmul(
                gather[0], [gather[1]], gather_dim=0, group_name=group_name
            ),
        )
    buffers["sp_fused_matmuls"] = (gather_fused, scatter_fused)
    for kind, linears, fused in (
        ("all-gather", column_linears, gather_fused),
        ("reduce-scatter", row_linears, scatter_fused),
    ):
        for linear in linears:
            linear._sp_use_nccl = not fused
        logger.info(
            "LayerNorm SP: %d participants %s %s",
            len(linears),
            kind,
            f"in torch's fused op ({max_tokens} tokens)" if fused else "through NCCL",
        )


def _stage_fused_op(*, kind, linears, switch, max_tokens, a_shape, payload_bytes):
    """This rank's readiness for one fused op: zero operands for its warm-up,
    staged with a try of the op's symmetric payload, or None."""
    if not (
        switch.get() and max_tokens > 0 and all(map(sp_fused_matmul_eligible, linears))
    ):
        return None
    tp_group = get_parallel().tp_group
    weight, device = linears[0].weight, tp_group.device
    group_name = tp_group.device_group.group_name
    try:
        from torch._C._distributed_c10d import _SymmetricMemory

        a = torch.zeros(a_shape, dtype=weight.dtype, device=device)
        weight_t = torch.zeros(weight.shape, dtype=weight.dtype, device=device).t()
        _SymmetricMemory.empty_strided_p2p(
            (payload_bytes,), [1], torch.uint8, device, group_name
        )
        return a, weight_t
    except Exception as e:
        logger.warning("Fused %s unavailable: %r", kind, e)
        return None


def _warm_up_fused_op(*, kind, switch, workspace_bytes, call) -> None:
    # Past the vote every rank is in the op's rendezvous or GPU barriers, where
    # a failure cannot be agreed on: no fallback, start-up fails.
    tp_group = get_parallel().tp_group
    try:
        from torch.distributed._symmetric_memory import get_symm_mem_workspace

        # Sized for both ops before either runs: a later, larger request would
        # replace it under graphs already warmed or captured.
        get_symm_mem_workspace(
            tp_group.device_group.group_name, min_size=workspace_bytes
        )
        call()
        torch.cuda.synchronize(tp_group.device)
    except Exception as e:
        raise RuntimeError(
            f"Fused {kind} failed; {switch.name}=0 turns it off."
        ) from e


def row_parallel_gbar_matmul(linear, input_: torch.Tensor, bias) -> torch.Tensor:
    """Megatron SP g-bar for a RowParallelLinear participant (o_proj / down).

    Computes ``input_ @ weight.T`` and reduce-scatters (sum) the result across the
    TP group along dim 0, leaving this rank's ``[M_pad/tp, h]`` shard. The token
    dim is padded to a multiple of tp_size (padding rows are zeros, dropped by the
    exit gather). Eligible Muse Spark layers use one CUTLASS GEMM with a
    multicast reduce-scatter epilogue, or on Marlin Torch's fused matmul
    reduce-scatter; other models retain their existing path.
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
    # Muse Spark on Marlin gets here with BF16 partials; what that means for precision:
    # see MuseSpark1xMoE._forward_sp_experts_by_ownership. Other callers' dtypes vary.
    get_parallel().tp_group.reduce_scatter_tensor(output, full)
    return output
