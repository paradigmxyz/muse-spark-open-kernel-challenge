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

Muse Spark runs both collectives as the halves of CustomAllReduceV2's multicast
all-reduce inside the pull workspace, and NCCL's ring above it. Every sum is FP32
rounded once to BF16, except the pooler and unpooler projection slices, stock's own
BF16-output call, and the reduce-scatter above the workspace, so no sum is narrower
than stock's.
"""

from __future__ import annotations

from typing import Optional

import torch

from sglang.srt.runtime_context import (
    get_flags,
    get_forward,
    get_parallel,
)
from sglang.srt.utils.async_probe import maybe_detect_oob
from sglang.srt.utils.common import ceil_align

# Architectures whose decoder layers route attention/MLP through
# layer boundaries with the standard participant linears, and for which SP
# has been validated. Other models reject --enable-layernorm-sp at construction.
# The mechanism is generic; extend the allowlist as families are validated.
MUSE_SP_ARCHITECTURES = frozenset({"MuseSparkForConditionalGeneration"})
SP_SUPPORTED_ARCHITECTURES = MUSE_SP_ARCHITECTURES | frozenset({"Qwen3ForCausalLM"})


def is_muse_spark_architecture(architecture: Optional[str]) -> bool:
    return architecture in MUSE_SP_ARCHITECTURES


def muse_gathers_sp_experts(moe_a2a_backend: str, moe_runner_backend: str) -> bool:
    return moe_a2a_backend == "none" and moe_runner_backend != "flashinfer_trtllm"


def sp_reduce_scatter(full: torch.Tensor, shard_rows: int) -> torch.Tensor:
    tp_group = get_parallel().tp_group
    padded = shard_rows * tp_group.world_size
    if padded != full.shape[0]:
        full = torch.nn.functional.pad(full, (0, 0, 0, padded - full.shape[0]))
    return _reduce_scatter(tp_group, full.contiguous())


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
    """Whether this forward runs SP: an enabled model, prefill of sp.min_tokens up.

    Code outside the CUDA-graph-captured region must use this and not
    ``get_forward().sp_active``: Python writes made inside that region do not
    re-execute on graph replay, so the flag is stale there.
    """
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    return (
        layernorm_sp_enabled()
        and forward_mode == ForwardMode.EXTEND
        and (num_tokens is None or num_tokens >= get_flags().sp.min_tokens)
    )


def _is_v2(ca_comm) -> bool:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    return isinstance(ca_comm, CustomAllReduceV2)


def sp_extra_rounding_rows(width: int) -> int:
    tp_group = get_parallel().tp_group
    ca_comm = tp_group.ca_comm
    if ca_comm is None or ca_comm.disabled:
        return 0
    row_bytes = width * torch.bfloat16.itemsize
    stock_rows = ca_comm.max_size // row_bytes
    scatter_rows = 0
    if (
        _is_v2(ca_comm)
        and ca_comm.pull_enabled
        and ca_comm.config.num_mc_blocks is not None
    ):
        tp = tp_group.world_size
        scatter_rows = ca_comm.max_pull_size // row_bytes // tp * tp
    return 0 if scatter_rows >= stock_rows else stock_rows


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


def sp_entry_embed(embed, input_ids: torch.Tensor) -> torch.Tensor:
    """``sp_entry_scatter(embed(input_ids))`` by a reduce-scatter."""
    from sglang.srt.layers.layer_boundary import get_attn_tp_context

    tp_group = get_parallel().tp_group
    # stock's embedding all-reduces over the TP group only outside these layouts
    if (
        tp_group.world_size == 1
        or embed.tp_size != tp_group.world_size
        or embed.use_attn_tp_group
        or get_attn_tp_context().input_scattered
    ):
        return sp_entry_scatter(embed(input_ids))
    num_tokens = input_ids.shape[0]
    set_sp_num_tokens(num_tokens)
    maybe_detect_oob(
        input_ids, 0, embed.num_embeddings, "VocabParallelEmbedding input id"
    )
    padded = ceil_align(num_tokens, tp_group.world_size)
    partial = embed._embed_local_shard(
        torch.nn.functional.pad(input_ids, (0, padded - num_tokens))
    )
    partial[num_tokens:] = 0
    return _reduce_scatter(tp_group, partial)


def _custom_scatter_gather(tp_group, full: torch.Tensor):
    ca_comm = tp_group.ca_comm
    if (
        get_flags().sp.custom_collectives
        and _is_v2(ca_comm)
        and full.dtype == torch.bfloat16
        and ca_comm.supports_scatter_gather(full)
    ):
        return ca_comm
    return None


def _reduce_scatter(tp_group, full: torch.Tensor) -> torch.Tensor:
    ca_comm = _custom_scatter_gather(tp_group, full)
    if ca_comm is not None:
        return ca_comm.reduce_scatter(full)
    output = full.new_empty((full.shape[0] // tp_group.world_size, *full.shape[1:]))
    tp_group.reduce_scatter_tensor(output, full)
    return output


def sp_exit_gather(
    hidden_states: torch.Tensor,
    num_tokens: int,
    in_place: bool = False,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """g: all-gather the per-rank shards back to the full sequence along dim 0,
    then narrow to ``num_tokens`` (dropping the entry-scatter padding). Outside the
    pull workspace the gather writes into ``out``'s leading rows when given, so the
    result is valid only until the next gather into the same ``out``."""
    tp_group = get_parallel().tp_group
    tp_size = tp_group.world_size
    if tp_size == 1:
        return hidden_states[:num_tokens]
    hidden_states = hidden_states.contiguous()
    shape = (hidden_states.shape[0] * tp_size, *hidden_states.shape[1:])
    words = hidden_states
    if hidden_states.element_size() % 2 == 0:
        words = hidden_states.view(torch.bfloat16)
    ca_comm = _custom_scatter_gather(
        tp_group, words.new_empty((shape[0], *words.shape[1:]), device="meta")
    )
    if ca_comm is not None:
        gathered = ca_comm.all_gather(words, in_place)
        return gathered.view(hidden_states.dtype)[:num_tokens]
    output = hidden_states.new_empty(shape) if out is None else out[: shape[0]]
    tp_group.all_gather_into_tensor(output, hidden_states)
    return output[:num_tokens]


def sp_exit_gather_routing(
    tensors: list[torch.Tensor], num_tokens: int
) -> list[torch.Tensor]:
    words = torch.cat([t.contiguous().view(torch.int32) for t in tensors], dim=1)
    gathered = sp_exit_gather(words, num_tokens)
    out, col = [], 0
    for t in tensors:
        k = t.shape[1] * t.element_size() // 4
        out.append(gathered[:, col : col + k].contiguous().view(t.dtype))
        col += k
    return out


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
        or getattr(linear, "_sp_unfused", False)
        or linear.bias is not None
    ):
        return False
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    if not isinstance(linear.quant_method, UnquantizedLinearMethod):
        return False
    return linear.weight.dtype in (torch.bfloat16, torch.float16)


# below this shard row count cuBLAS's heuristic on sm_90 can pick another kernel, whose sum order changes bits
_FUSED_MIN_SHARD_ROWS = 1921


def _fuses_collective(linear, rows: int, width: int) -> bool:
    if not sp_fused_matmul_eligible(linear):
        return False
    if not getattr(linear, "_sp_fuse_above_workspace", False):
        return True
    ca_comm = get_parallel().tp_group.ca_comm
    return (
        _is_v2(ca_comm)
        and not ca_comm.disabled
        and ca_comm.pull_enabled
        and rows * width * linear.weight.element_size() > ca_comm.max_pull_size
        and rows // ca_comm.world_size >= _FUSED_MIN_SHARD_ROWS
    )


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
    rows = input_parallel.shape[0] * get_parallel().tp_group.world_size
    if _fuses_collective(linear, rows, input_parallel.shape[1]):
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
            return_A=False,
        )
        return mm_outputs[0][:num_tokens]
    in_place = getattr(linear, "_sp_gather_in_place", False)
    gathered = sp_exit_gather(input_parallel, num_tokens, in_place=in_place)
    return linear.quant_method.apply(linear, gathered, bias)


def match_gemm_in_workspace(linear, token_counts) -> frozenset:
    """Padded row counts at which ``torch.mm`` into the custom workspace is exact."""
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    tp_group = get_parallel().tp_group
    ca_comm = tp_group.ca_comm
    n, k = linear.weight.shape
    dtype = linear.weight.dtype
    if (
        not _is_v2(ca_comm)
        or linear.bias is not None
        or not isinstance(linear.quant_method, UnquantizedLinearMethod)
        or dtype != torch.bfloat16
    ):
        return frozenset()
    tp = tp_group.world_size
    counts = {ceil_align(t, tp) for t in token_counts}
    rows = sorted(
        r
        for r in counts
        if r >= get_flags().sp.min_tokens
        and ca_comm.supports_scatter_gather(
            torch.empty((r, n), dtype=dtype, device="meta")
        )
    )
    if not rows:
        return frozenset()
    device = ca_comm.device
    gen = torch.Generator(device=device).manual_seed(0)
    x = torch.randn(rows[-1], k, generator=gen, device=device, dtype=dtype)
    probe = torch.nn.Module()
    probe.weight = torch.nn.Parameter(
        torch.randn(n, k, generator=gen, device=device, dtype=dtype),
        requires_grad=False,
    )
    same = torch.zeros(len(rows), dtype=torch.int32, device=device)
    for i, r in enumerate(rows):
        want = linear.quant_method.apply(probe, x[:r], None)
        got = ca_comm.workspace_view((r, n), dtype)
        torch.mm(x[:r], probe.weight.t(), out=got)
        same[i] = torch.equal(want, got)
    torch.distributed.all_reduce(
        same, op=torch.distributed.ReduceOp.MIN, group=tp_group.device_group
    )
    return frozenset(r for r, ok in zip(rows, same.tolist(), strict=True) if ok)


def gather_full_weight(linear) -> None:
    """Keep ``linear``'s whole weight on this rank, input columns in rank order."""
    tp_group = get_parallel().tp_group
    shard = linear.weight.contiguous()
    width = shard.shape[1]
    parts = shard.new_empty((tp_group.world_size, *shard.shape))
    tp_group.all_gather_into_tensor(parts.view(-1), shard.view(-1))
    whole = parts.transpose(0, 1).reshape(shard.shape[0], -1)
    linear._sp_full_weight = whole
    start = tp_group.rank_in_group * width
    linear.weight.data = whole[:, start : start + width]


def _full_weight_matmul(
    tp_group, x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """g-bar without the reduce-scatter: every rank sends each rank its rows of ``x``."""
    tp = tp_group.world_size
    rows = x.shape[0] // tp
    received = torch.empty_like(x)
    with tp_group.pynccl_comm.change_state(enable=True):
        tp_group.all_to_all_single(received.view(-1), x.view(-1))
    stacked = torch.cat(received.view(tp, rows, x.shape[1]).unbind(0), dim=1)
    return torch.nn.functional.linear(stacked, weight)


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
    if _fuses_collective(linear, padded, linear.weight.shape[0]):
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
    tp_group = get_parallel().tp_group
    full_weight = getattr(linear, "_sp_full_weight", None)
    if full_weight is not None and bias is None:
        out = x.new_empty((padded, linear.weight.shape[0]), device="meta")
        if _custom_scatter_gather(tp_group, out) is None:
            return _full_weight_matmul(tp_group, x, full_weight)
    if padded in getattr(linear, "_sp_gemm_in_workspace", ()):
        full = tp_group.ca_comm.workspace_view(
            (padded, linear.weight.shape[0]), x.dtype
        )
        torch.mm(x, linear.weight.t(), out=full)
        return tp_group.ca_comm.reduce_scatter(full)
    full = linear.quant_method.apply(linear, x, bias)
    return _reduce_scatter(tp_group, full)
