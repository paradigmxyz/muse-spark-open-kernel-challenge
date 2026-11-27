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
nothing in this module executes unless a model enables automatic SP.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Optional

import torch

from sglang.srt.model_executor.runner_utils.pool import (
    borrow_graph_pool,
    graph_pool_borrow_can_fit,
)
from sglang.srt.runtime_context import (
    get_flags,
    get_forward,
    get_parallel,
)
from sglang.srt.utils.common import ceil_align, multimem_all_gather, symmetric_buffer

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
    """Whether this forward runs SP: an enabled model, prefill only.

    Code outside the CUDA-graph-captured region must use this and not
    ``get_forward().sp_active``: Python writes made inside that region do not
    re-execute on graph replay, so the flag is stale there.
    """
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    if min_tokens := get_flags().sp.auto_min_tokens:
        # Automatic SP; the token count is taken before the entry scatter.
        return forward_mode == ForwardMode.EXTEND and num_tokens > min_tokens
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


def sp_exit_rows(shards, rows, num_tokens: int, project) -> torch.Tensor:
    """sp_exit_gather(project(cat(shards, -1))) at ``rows`` [start, end) only."""
    group, n = get_parallel().tp_group, len(shards[0])
    pieces = [
        (r, max(s, r * n), min(e, r * n + n))
        for s, e in rows
        for r in range(s // n, (e - 1) // n + 1)
    ]
    out = shards[0].new_empty((num_tokens, shards[0].shape[1]))
    for r, a, b in pieces:
        if r == group.rank_in_group:
            a0, b0 = a - r * n, b - r * n
            # At least 384 rows, or the shard: on H200 every M >= 320 gives its bits.
            lo = max(0, min(a0, b0 - 384))
            y = project(torch.cat([x[lo : max(b0, lo + 384)] for x in shards], -1))
            out[a:b] = y[a0 - lo : b0 - lo]
    for r, a, b in pieces:
        group.broadcast(out[a:b], src=r)
    return out


def maybe_exit_gather(
    *,
    hidden_states: torch.Tensor,
    hidden_states_before_norm: Optional[torch.Tensor],
    input_ids: Optional[torch.Tensor],
    forward_mode,
    last_of: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Undo the sequence sharding before the LM head, and leave the region.

    No-op unless this forward runs SP. The token count comes from ``input_ids``
    and the predicate from ``runs_sp``, so this stays correct on CUDA graph
    replay, where the writes made inside the captured region do not re-execute.
    """
    if input_ids is None or not runs_sp(forward_mode, len(input_ids)):
        return hidden_states, hidden_states_before_norm
    num_tokens = input_ids.shape[0]
    if last_of is not None:  # extend lens: caller reads only each request's last row
        rows, local, group = last_of.cumsum(0) - 1, len(hidden_states), get_parallel().tp_group
        picked = hidden_states[rows % local]
        gathered = picked.new_empty((group.world_size, *picked.shape))
        group.all_gather_into_tensor(gathered.flatten(0, 1), picked)
        # The logits processor copies out the last rows and drops this before any replay.
        borrow = graph_pool_borrow_can_fit(num_tokens * picked[0].nbytes)
        with borrow_graph_pool(user="SP last rows") if borrow else nullcontext():
            hidden_states = picked.new_empty((num_tokens, picked.shape[1]))
        hidden_states[rows] = gathered[rows // local, torch.arange(len(rows), device=rows.device)]
    else:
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


# Torch fused ops cost ~0.45-0.55 ms a call at any size (TP8): they win from here up.
SYMM_MEM_AG_MATMUL_MIN_TOKENS = 8192
SYMM_MEM_MATMUL_RS_MIN_TOKENS = 16384
# Rows per rank per overlapped gather (the last takes the rest); 8xH200 sweep of 64-256
# rows at 1.5K-8K tokens: 64 is fastest, and two chunks lose to one gather.
SYMM_MEM_AG_CHUNK_ROWS = 64


def use_symm_mem_fused_matmul(
    ag_linears, rs_linears, max_tokens: int, hidden: int
) -> None:
    """Sizes the workspace before capture: captured graphs keep its address."""
    routes = [
        (linear, min_tokens)
        for linears, min_tokens in (
            (ag_linears, SYMM_MEM_AG_MATMUL_MIN_TOKENS),
            (rs_linears, SYMM_MEM_MATMUL_RS_MIN_TOKENS),
        )
        if min_tokens <= max_tokens
        for linear in linears
    ]
    if not (
        routes
        and _HAS_TORCH_SYMM_MEM_FUSED
        and all(_fusable_linear(linear) for linear, _ in routes)
    ):
        return
    import torch.distributed._symmetric_memory as symm_mem

    tp_group = get_parallel().tp_group
    rows = ceil_align(max_tokens, tp_group.world_size) // tp_group.world_size
    itemsize = routes[0][0].weight.dtype.itemsize
    symm_mem.get_symm_mem_workspace(
        tp_group.device_group.group_name, min_size=2 * rows * hidden * itemsize
    )
    for linear, min_tokens in routes:
        linear._sp_symm_mem_tokens = (min_tokens, max_tokens)


def sp_fused_matmul_eligible(linear) -> bool:
    """Whether the selected fused matmul+collective path applies.

    Muse Spark selects CUTLASS; other models keep the Torch symmetric-memory
    path. Both require an unquantized, bias-free bf16/fp16 linear. The decision
    depends only on static layer properties and is identical across TP ranks.
    """
    if token_range := getattr(linear, "_sp_symm_mem_tokens", None):
        # Same token count on every rank; a larger one would grow the workspace.
        min_tokens, max_tokens = token_range
        return min_tokens <= sp_num_tokens() <= max_tokens
    # Automatic SP keeps NCCL + GEMM unless the model chose CUTLASS.
    return layernorm_sp_enabled() and _fusable_linear(linear)


def _fusable_linear(linear) -> bool:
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
        # The gathered A is not read: return_A=False skips its own-shard copy.
        _, mm_outputs = torch.ops.symm_mem.fused_all_gather_matmul(
            input_parallel.contiguous(),
            [linear.weight.t()],
            gather_dim=0,
            group_name=group_name,
            return_A=False,
        )
        return mm_outputs[0][:num_tokens]
    shard, tp_group = input_parallel.contiguous(), get_parallel().tp_group
    out = _symm_rows(len(shard) * tp_group.world_size, shard.shape[-1], shard.dtype)
    chunk = len(shard) >= 3 * SYMM_MEM_AG_CHUNK_ROWS and tp_group.world_size == 8
    if out is not None and chunk:  # Checked at TP8 only; other sizes keep one gather.
        return _chunked_g_matmul(linear, shard, out, bias)[:num_tokens]
    gathered = multimem_all_gather(shard, out, tp_group)[:num_tokens]
    return linear.quant_method.apply(linear, gathered, bias)


def _chunked_g_matmul(linear, shard, out, bias) -> torch.Tensor:
    """all_gather(shard) @ weight.T, each chunk's GEMM under the next chunk's gather."""
    group, main, n = get_parallel().tp_group, torch.cuda.current_stream(), len(shard)
    world, step = group.world_size, SYMM_MEM_AG_CHUNK_ROWS
    bounds = [*range(0, n - step + 1, step), n]
    # Main issues only GEMMs until it joins the last gather: one symm-mem op at a time.
    _gather_stream.wait_stream(main)
    gathered = []
    with torch.cuda.stream(_gather_stream):
        for a, b in zip(bounds, bounds[1:]):
            rows = out[world * a : world * b]
            torch.ops.symm_mem.multimem_all_gather_out(
                shard[a:b], group.device_group.group_name, rows
            )
            gathered.append((rows, _gather_stream.record_event()))
    pieces = []
    for rows, landed in gathered:
        main.wait_event(landed)
        y = linear.quant_method.apply(linear, rows, bias)
        pieces.append(y.unflatten(0, (world, -1)))
    return torch.cat(pieces, dim=1).flatten(0, 1)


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
    terms = _symm_rows(padded, linear.weight.shape[0], x.dtype)
    if (
        terms is not None
        and bias is None
        and hasattr(linear.quant_method, "apply_into")
    ):
        # Each row's terms add in rank order, the same on every rank (NCCL: ring order).
        linear.quant_method.apply_into(linear, x, terms)
        output = terms.new_empty((padded // tp_size, terms.shape[1]))
        group_name = get_parallel().tp_group.device_group.group_name
        torch.ops.symm_mem.reduce_scatter_out(
            terms.view(-1), group_name, False, output.view(-1)
        )
        return output
    full = linear.quant_method.apply(linear, x, bias)
    output = full.new_empty((padded // tp_size, *full.shape[1:]))
    get_parallel().tp_group.reduce_scatter_tensor(output, full)
    return output


# --- symmetric-memory collectives below the fused ops' floors -----------------
# One buffer: kernels sit between cross-rank barriers, so ops interleave on one stream.
_symm_buffer = None
_gather_stream = None


def use_symm_mem_collectives(max_tokens: int, hidden: int, dtype) -> None:
    """TP collective, before capture: allocates the SP collectives' symmetric buffer."""
    global _symm_buffer, _gather_stream
    tp_group = get_parallel().tp_group
    world = tp_group.world_size
    # Torch's reduce-scatter kernel takes 2, 4 or 8 ranks of BF16 or FP32 terms.
    supported = world in (2, 4, 8) and dtype in (torch.bfloat16, torch.float32)
    if getattr(tp_group.ca_comm, "disabled", True) or not supported:
        return
    rows = ceil_align(max_tokens, world)
    with torch.inference_mode(False):
        buffer, handle, _ = symmetric_buffer((rows, hidden), tp_group, dtype)
    if handle.multicast_ptr:
        _symm_buffer = buffer
        _gather_stream = torch.cuda.Stream()


def _symm_rows(rows: int, width: int, dtype) -> Optional[torch.Tensor]:
    buffer = _symm_buffer
    fits = buffer is not None and rows <= len(buffer)
    if fits and (width, dtype) == (buffer.shape[1], buffer.dtype):
        return buffer[:rows]
    return None
