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
    """Whether this forward runs SP: an enabled model, prefill only, and, when
    the caller passes the forward's token count, at least ``sp_min_tokens()``
    tokens. Every call site of one forward must pass the same count.

    Code outside the CUDA-graph-captured region must use this and not
    ``get_forward().sp_active``: Python writes made inside that region do not
    re-execute on graph replay, so the flag is stale there.
    """
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    return (
        layernorm_sp_enabled()
        and forward_mode == ForwardMode.EXTEND
        and (num_tokens is None or num_tokens >= _sp_state.min_tokens)
    )


class _SPForwardState:
    """Real (unpadded) token count of the current SP forward, and the smallest
    forward that runs SP (0: every prefill).

    An instance attribute, not a ForwardFlags int slot: this is read inside
    torch.compile-traced linear code, where dynamo gives an attribute-source int
    automatic-dynamic, while a dict-slot int recompiles per sequence length.
    """

    num_tokens: int = 0
    min_tokens: int = 0


_sp_state = _SPForwardState()


class _SPChunkedLayout:
    """Token-chunked shard layout (``configure_sp_comm_overlap``).

    With C = ``sp_layout_chunks(num_tokens, tp)`` > 1 the padded token range is
    cut into C chunks and rank r holds slice r of every chunk, so the gather
    before a GEMM (qkv) and the reduce-scatter after one (o_proj) split into C
    pieces on contiguous token rows that overlap the GEMM's own chunks. C = 1:
    Megatron's contiguous shards. C depends on the token count only."""

    chunks: int = 1
    comm_stream: Optional[torch.cuda.Stream] = None
    # configure_sp_async_tp: TP group name of the async-TP participants, or None
    async_tp_group: Optional[str] = None


_sp_layout = _SPChunkedLayout()


def configure_sp_comm_overlap(chunks: int) -> None:
    """Select the shard layout, once, at model construction. Only for models
    whose SP collectives all go through this module's helpers and whose
    participants keep the plain NCCL path (``_sp_unfused``).

    A captured collective only overlaps a GEMM when NCCL puts no event nodes
    around it, so C > 1 needs the TP group's PyNccl communicator in
    graphUsageMode 1 (``parallel_state._pynccl_config``); otherwise the layout
    stays C = 1. The helpers below then issue TP-group collectives from the comm
    stream, ordered against the main stream by explicit waits."""
    if chunks <= 1:
        return
    tp_group = get_parallel().tp_group
    comm = getattr(tp_group, "pynccl_comm", None)
    if tp_group.world_size == 1 or getattr(comm, "graph_usage_mode", None) != 1:
        return
    _sp_layout.chunks = chunks
    # Highest priority; a replayed graph keeps it if instantiated with node priorities.
    _sp_layout.comm_stream = torch.cuda.Stream(
        priority=torch.cuda.Stream.priority_range()[1]
    )


# Smallest token chunk of the chunked layout (a forward overlaps from C x 4096
# tokens): two chunks measured faster on H200 at 8K, 12K and 16K tokens;
# smaller chunks are not measured, and small GEMMs may pick split-K kernels,
# which would change per-row results.
SP_OVERLAP_MIN_CHUNK_ROWS = 4096


def _splits(num_tokens: int, tp_size: int) -> bool:
    chunks = _sp_layout.chunks
    return (
        chunks > 1
        and ceil_align(num_tokens, tp_size * chunks) // chunks
        >= SP_OVERLAP_MIN_CHUNK_ROWS
    )


def sp_layout_chunks(num_tokens: int, tp_size: int) -> int:
    """Chunks of the shard layout for ``num_tokens`` tokens (the same for any
    count between it and its padded size). Async-TP forwards keep C = 1."""
    if _splits(num_tokens, tp_size) and _sp_layout.async_tp_group is None:
        return _sp_layout.chunks
    return 1


def sp_async_tp(num_tokens: int, tp_size: int) -> bool:
    """Whether the participants marked ``_sp_async_tp`` run torch's async-TP
    fused ops on this forward: the forwards the chunked layout would split."""
    return _sp_layout.async_tp_group is not None and _splits(num_tokens, tp_size)


def configure_sp_async_tp(max_tokens: int, width: int) -> bool:
    """Muse SM90: the forwards the chunked layout would split instead run the
    qkv / o_proj participants through torch's symmetric-memory async TP
    (fused_all_gather_matmul / fused_matmul_reduce_scatter) on the contiguous
    layout. Peer shards move by copy engine under the per-shard GEMMs, so no
    NCCL kernel takes SMs from them. Per row the GEMMs equal the chunked
    path's; the reduce-scatter sums the partials in FP32 and rounds once.

    Pre-sizes the group's workspace for ``max_tokens`` rows of ``width`` and
    runs both ops once, so graph capture neither allocates nor compiles.
    Enabled on every rank or on none. Call after configure_sp_comm_overlap."""
    if _sp_layout.chunks <= 1 or not _HAS_TORCH_SYMM_MEM_FUSED:
        return False
    tp_group = get_parallel().tp_group
    name, tp = tp_group.device_group.group_name, tp_group.world_size
    ok = True
    try:
        from torch.distributed._symmetric_memory import get_symm_mem_workspace

        rows = ceil_align(max_tokens, tp) // tp
        with torch.inference_mode(False):
            # RS: two [rows, width] slots; AG: one
            get_symm_mem_workspace(name, min_size=2 * rows * width * 2)
            # local_M * tp > 2048: the pipelined paths production takes
            a = torch.ones((2048, 64), dtype=torch.bfloat16, device="cuda")
            torch.ops.symm_mem.fused_all_gather_matmul(
                a, [a[:64]], gather_dim=0, group_name=name, return_A=False
            )
            torch.ops.symm_mem.fused_matmul_reduce_scatter(
                a, a[:64], "sum", scatter_dim=0, group_name=name
            )
        torch.cuda.synchronize()
    except Exception as e:  # noqa: BLE001
        logger.warning("SP async TP unavailable: %r", e)
        ok = False
    flag = torch.tensor([int(ok)])
    torch.distributed.all_reduce(
        flag, op=torch.distributed.ReduceOp.MIN, group=tp_group.cpu_group
    )
    if flag.item():
        _sp_layout.async_tp_group = name
        if tp_group.rank_in_group == 0:
            logger.info("SP async TP on (%d-row workspace shards)", rows)
    return _sp_layout.async_tp_group is not None


def _sp_collective_pieces(num_tokens: int, tp_size: int, shard_major: bool) -> int:
    """Collectives of one SP gather / reduce-scatter: one per layout chunk. A
    ``shard_major`` caller treats rows independently and takes them in rank
    order of the shards: ONE collective, provided the padding rows stay last,
    i.e. fit in the last slice of the last rank."""
    chunks = sp_layout_chunks(num_tokens, tp_size)
    if shard_major and chunks > 1:
        padded = ceil_align(num_tokens, tp_size * chunks)
        if padded - num_tokens <= padded // (tp_size * chunks):
            return 1
    return chunks


def sp_padded_tokens(num_tokens: int, tp_size: int) -> int:
    """Token count after the entry scatter's zero padding (a multiple of C * tp)."""
    return ceil_align(num_tokens, tp_size * sp_layout_chunks(num_tokens, tp_size))


def set_sp_num_tokens(num_tokens: int) -> None:
    _sp_state.num_tokens = num_tokens


def sp_num_tokens() -> int:
    return _sp_state.num_tokens


def set_sp_min_tokens(min_tokens: int) -> None:
    """Prefills of fewer tokens skip SP, where its extra collectives cost more
    than the sharded norm regions save. Set once at model construction."""
    _sp_state.min_tokens = min_tokens


def sp_min_tokens() -> int:
    return _sp_state.min_tokens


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
    padded = sp_padded_tokens(num_tokens, tp_size)
    if padded != num_tokens:
        hidden_states = torch.nn.functional.pad(
            hidden_states, (0, 0, 0, padded - num_tokens)
        )
    chunks = sp_layout_chunks(num_tokens, tp_size)
    if chunks == 1:
        return hidden_states.tensor_split(tp_size)[tp_group.rank_in_group].contiguous()
    # Slice r of every chunk: [C, tp, padded / (C * tp), ...] -> [:, r].
    tail = hidden_states.shape[1:]
    pieces = hidden_states.reshape(chunks, tp_size, -1, *tail)
    return pieces[:, tp_group.rank_in_group].reshape(-1, *tail)


def sp_exit_gather(
    hidden_states: torch.Tensor, num_tokens: int, shard_major: bool = False
) -> torch.Tensor:
    """g: all-gather the per-rank shards back to the full sequence along dim 0,
    then narrow to ``num_tokens`` (dropping the entry-scatter padding).
    ``shard_major``: rows in shard-major order (``_sp_collective_pieces``)."""
    tp_group = get_parallel().tp_group
    tp_size = tp_group.world_size
    if tp_size == 1:
        return hidden_states[:num_tokens]
    hidden_states = hidden_states.contiguous()
    output = hidden_states.new_empty(
        (hidden_states.shape[0] * tp_size, *hidden_states.shape[1:])
    )
    chunks = _sp_collective_pieces(num_tokens, tp_size, shard_major)
    if chunks == 1:
        tp_group.all_gather_into_tensor(output, hidden_states)
    else:
        # Chunk c of the output gathers slice c of every rank's shard.
        for out_c, in_c in zip(output.chunk(chunks), hidden_states.chunk(chunks)):
            tp_group.all_gather_into_tensor(out_c, in_c)
    return output[:num_tokens]


def sp_reduce_scatter(partial: torch.Tensor, shard_major: bool = False) -> torch.Tensor:
    """g-bar for a partial sum computed on every token: reduce-scatter (sum) the
    ``[M, ...]`` partials into this rank's ``[M_pad/tp, ...]`` shard, the layout
    of ``sp_entry_scatter``. The token dim is zero-padded to a multiple of
    tp_size first, so the padding rows of the shard are zeros.
    ``shard_major``: the rows are in the order of a shard-major gather."""
    tp_group = get_parallel().tp_group
    tp_size = tp_group.world_size
    if tp_size == 1:
        return partial
    num_tokens = partial.shape[0]
    padded = sp_padded_tokens(num_tokens, tp_size)
    if padded != num_tokens:
        partial = torch.nn.functional.pad(partial, (0, 0, 0, padded - num_tokens))
    output = partial.new_empty((padded // tp_size, *partial.shape[1:]))
    partial = partial.contiguous()
    chunks = _sp_collective_pieces(num_tokens, tp_size, shard_major)
    if chunks == 1:
        tp_group.reduce_scatter_tensor(output, partial)
    else:
        for out_c, in_c in zip(output.chunk(chunks), partial.chunk(chunks)):
            tp_group.reduce_scatter_tensor(out_c, in_c)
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
    A participant marked ``_sp_unfused`` (Muse Spark on SM9x, where the CUTLASS
    collectives do not run) keeps the plain NCCL gather / reduce-scatter around
    its GEMM.
    """
    if getattr(linear, "_sp_unfused", False):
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
    if _async_tp_eligible(linear, input_parallel, bias, num_tokens):
        _, outputs = torch.ops.symm_mem.fused_all_gather_matmul(
            input_parallel.contiguous(),
            [linear.weight.t()],
            gather_dim=0,
            group_name=_sp_layout.async_tp_group,
            return_A=False,
        )
        return outputs[0][:num_tokens]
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
    chunks = sp_layout_chunks(num_tokens, get_parallel().tp_group.world_size)
    if chunks > 1 and _overlap_eligible(linear, input_parallel, bias):
        return _overlapped_g_matmul(linear, input_parallel, num_tokens, chunks)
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
    padded = sp_padded_tokens(num_tokens, tp_size)
    chunks = sp_layout_chunks(num_tokens, tp_size)
    if _async_tp_eligible(linear, x, bias, num_tokens):
        if padded != num_tokens:
            x = torch.nn.functional.pad(x, (0, 0, 0, padded - num_tokens))
        return torch.ops.symm_mem.fused_matmul_reduce_scatter(
            x,
            linear.weight.t(),
            "sum",
            scatter_dim=0,
            group_name=_sp_layout.async_tp_group,
        )
    if (
        chunks > 1
        and not sp_fused_matmul_eligible(linear)
        and _overlap_eligible(linear, x, bias)
    ):
        return _overlapped_gbar_matmul(linear, x, padded, tp_size, chunks)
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
    return sp_reduce_scatter(full)


# --- comm/compute overlap for the plain participants (chunked layout) ---
def _async_tp_eligible(linear, x: torch.Tensor, bias, num_tokens: int) -> bool:
    return (
        getattr(linear, "_sp_async_tp", False)
        and sp_async_tp(num_tokens, get_parallel().tp_group.world_size)
        and _overlap_eligible(linear, x, bias)
    )


def _overlap_eligible(linear, x: torch.Tensor, bias) -> bool:
    """A bias-free 2-D BF16/FP16 CUDA linear that can write into a row slice of
    a caller-owned output. Static per layer: all ranks agree."""
    return (
        bias is None
        and x.dim() == 2
        and x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16)
        and hasattr(linear.quant_method, "apply_into")
        and linear.weight.dtype == x.dtype
    )


def _overlapped_g_matmul(
    linear, input_parallel: torch.Tensor, num_tokens: int, chunks: int
):
    """g with the all-gather of chunk c+1 on the comm stream under the GEMM of
    chunk c. Gathered chunk c is rows [c*L, (c+1)*L) of the full sequence, so
    each GEMM writes a contiguous row block of the output; per row the GEMM is
    the one ``apply`` runs on the whole gathered input."""
    tp_group = get_parallel().tp_group
    comm = _sp_layout.comm_stream
    x = input_parallel.contiguous()
    gathered = x.new_empty((x.shape[0] * tp_group.world_size, x.shape[1]))
    output = x.new_empty((num_tokens, linear.weight.shape[0]))
    pieces = list(zip(gathered.chunk(chunks), x.chunk(chunks)))
    rows = pieces[0][0].shape[0]
    main = torch.cuda.current_stream()
    comm.wait_stream(main)
    with torch.cuda.stream(comm):
        tp_group.all_gather_into_tensor(*pieces[0])
    for c in range(chunks):
        main.wait_stream(comm)  # gathered chunk c (later chunks not yet issued)
        if c + 1 < chunks:
            with torch.cuda.stream(comm):
                tp_group.all_gather_into_tensor(*pieces[c + 1])
        lo, hi = c * rows, min((c + 1) * rows, num_tokens)
        if lo < hi:
            linear.quant_method.apply_into(
                linear, pieces[c][0][: hi - lo], output[lo:hi]
            )
    return output


def _overlapped_gbar_matmul(
    linear, x: torch.Tensor, padded: int, tp_size: int, chunks: int
):
    """g-bar with the reduce-scatter of chunk c on the comm stream under the
    GEMM of chunk c+1. Padding rows are zeros, as from the zero-padded GEMM."""
    tp_group = get_parallel().tp_group
    comm = _sp_layout.comm_stream
    num_tokens = x.shape[0]
    full = x.new_empty((padded, linear.weight.shape[0]))
    if padded != num_tokens:
        full[num_tokens:].zero_()
    output = full.new_empty((padded // tp_size, full.shape[1]))
    pieces = list(zip(output.chunk(chunks), full.chunk(chunks)))
    rows = pieces[0][1].shape[0]
    main = torch.cuda.current_stream()
    for c in range(chunks):
        lo, hi = c * rows, min((c + 1) * rows, num_tokens)
        if lo < hi:
            linear.quant_method.apply_into(linear, x[lo:hi], full[lo:hi])
        comm.wait_stream(main)  # partial sums of chunk c (and its padding)
        with torch.cuda.stream(comm):
            tp_group.reduce_scatter_tensor(*pieces[c])
    main.wait_stream(comm)
    return output
