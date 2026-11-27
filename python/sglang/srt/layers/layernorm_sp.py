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
  - the entry-scatter / exit-gather collectives,
  - the fused matmul + collective fast-paths for the participant linears, and
  - the shard all-gather / all-reduce pair for a block that runs on the full
    sequence inside the region (Muse Spark's routed experts without A2A).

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
    _sp_state.min_tokens = 0
    _sp_state.peer_copy_gather = False
    _sp_state.exact_reduce_scatter = False
    _sp_state.reduce_overlap = False
    _sp_state.halves = False
    _sp_state.short_batches = False
    _reduce_orders.clear()
    _short_batches.clear()
    from sglang.srt.layers.communication.sp_peer_buffer import (
        set_peer_buffer_counter_barrier,
    )

    set_peer_buffer_counter_barrier(
        get_flags().sp.enabled
        and getattr(get_parallel(), "enable_layernorm_sp_counter_barrier", False)
    )


def layernorm_sp_enabled() -> bool:
    return get_flags().sp.enabled


def runs_sp(forward_mode, num_tokens: Optional[int] = None) -> bool:
    """Whether this forward runs SP: an enabled model, prefill only.

    Code outside the CUDA-graph-captured region must use this and not
    ``get_forward().sp_active``: Python writes made inside that region do not
    re-execute on graph replay, so the flag is stale there.

    ``num_tokens`` is the forward's token count as the decoder stack sees it
    (the capture bucket under a prefill CUDA graph). A model that sets a token
    floor (``set_sp_min_tokens``) passes it at every call site of a forward, so
    the region's entry and exit agree; without a floor it is ignored.
    """
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    if not layernorm_sp_enabled() or forward_mode != ForwardMode.EXTEND:
        return False
    return num_tokens is None or num_tokens >= _sp_state.min_tokens


class _SPForwardState:
    """Real (unpadded) token count of the current SP forward, and the floor.

    An instance attribute, not a ForwardFlags int slot: this is read inside
    torch.compile-traced linear code, where dynamo gives an attribute-source int
    automatic-dynamic, while a dict-slot int recompiles per sequence length.
    """

    num_tokens: int = 0
    # Forwards of fewer tokens stay replicated; see set_sp_min_tokens.
    min_tokens: int = 0
    # The separate-collective path's attention-input all-gather is copies from
    # the peers' buffers, pipelined with the GEMM; see enable_sp_peer_copy_gather.
    peer_copy_gather: bool = False
    # The separate-collective path's reductions are reduce-scatters that add in
    # the all-reduce's order; see enable_sp_exact_reduce_scatter.
    exact_reduce_scatter: bool = False
    # A participant GEMM in front of such a reduce-scatter is computed and sent
    # one destination shard at a time; see enable_sp_reduce_overlap.
    reduce_overlap: bool = False
    # A layer's reductions and expert-input gather run as a pipeline over two
    # halves of the shard; see enable_sp_halves.
    halves: bool = False
    # Row-wise GEMMs on a shard may run on a shorter batch than the sequence's
    # length where it returns the same bits; see sp_short_batch_rows.
    short_batches: bool = False


_sp_state = _SPForwardState()
# (shape, dtype) of a reduced tensor -> the all-reduce's fold order for it, or
# None where the all-reduce stays (see _reduce_order_for).
_reduce_orders = {}
# All-reduces of random data that an order must reproduce before it is used.
_REDUCE_ORDER_CHECKS = 2


def set_sp_min_tokens(min_tokens: int) -> None:
    """Token floor of the SP region, set once by the model at construction."""
    _sp_state.min_tokens = max(0, min_tokens)


def sp_min_tokens() -> int:
    return _sp_state.min_tokens


def enable_sp_peer_copy_gather(warm_up) -> bool:
    """Pipeline the separate-collective path's attention-input all-gather with
    the QKV projection.
    """
    from sglang.srt.layers.communication.sp_peer_buffer import (
        IPC,
        set_peer_buffer_transport,
    )

    _sp_state.peer_copy_gather = False
    if not torch.cuda.is_available():
        return False
    try:
        set_peer_buffer_transport(IPC)
        if not _device_has_stream_wait_values():
            raise RuntimeError("the device has no stream wait values")
        warm_up()
        available = True
    except Exception as e:
        logger.warning(
            "LayerNorm SP: peer-copy all-gather unavailable (%s: %s); "
            "using NCCL all-gathers.",
            type(e).__name__,
            e,
        )
        available = False
    tp_group = get_parallel().tp_group
    if tp_group.world_size > 1 and tp_group.cpu_group is not None:
        import torch.distributed as dist

        vote = torch.tensor([int(available)])
        dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=tp_group.cpu_group)
        available = bool(vote.item())
    _sp_state.peer_copy_gather = available
    return available


def enable_sp_exact_reduce_scatter() -> bool:
    """Reduce the separate-collective path's partial sums with a reduce-scatter
    that returns the all-reduce's bits: every rank receives only its rows and
    adds them in the all-reduce's order for those elements, which is asked of
    the all-reduce the first time a shape is reduced (``_reduce_order_for``).
    """
    from sglang.srt.layers.communication.sp_peer_buffer import (
        IPC,
        set_peer_buffer_transport,
    )

    _sp_state.exact_reduce_scatter = torch.cuda.is_available()
    if _sp_state.exact_reduce_scatter:
        set_peer_buffer_transport(IPC)
    return _sp_state.exact_reduce_scatter


# Shortest shard whose GEMM is cut by destination: from here a block of the
# row-parallel GEMMs returns the bits of the GEMM over all rows (cuBLAS picks
# other kernels for short blocks), as for the pipelined QKV GEMM.
SP_REDUCE_OVERLAP_MIN_SHARD_ROWS = 256


# (key, sequence rows, shard rows) -> rows of the batch that returned the
# sequence-length batch's bits for the shard; see sp_short_batch_rows.
_short_batches: dict = {}


def enable_sp_short_batches() -> None:
    """Called for ``--enable-layernorm-sp-short-router``; see ``sp_short_batch_rows``."""
    _sp_state.short_batches = True


def sp_short_batch_rows(
    gemm, like: torch.Tensor, rows: int, first: int, total: int, key
) -> int:
    """How many rows a batch needs for ``gemm`` (row-wise, ``[n, width] -> [n,
    ...]``) to return, for ``rows`` rows placed at its start, the bits it returns
    for them at ``first`` in a batch of ``total`` rows.
    """
    if not _sp_state.short_batches:
        return total
    case = (key, total, rows)
    batch = _short_batches.get(case)
    if batch is not None:
        return batch
    if torch.cuda.is_current_stream_capturing():
        return total
    generator = torch.Generator(device=like.device).manual_seed(total)
    probe = torch.randn(
        (rows, like.shape[1]), generator=generator, device=like.device
    ).to(like.dtype)

    def result(batch_rows: int, at: int) -> torch.Tensor:
        padded = probe.new_empty((batch_rows, probe.shape[1]))
        padded[at : at + rows] = probe
        return gemm(padded)[at : at + rows]

    wanted = result(total, first)
    batch, tried, size = total, {rows}, 1
    while size < total:
        tried.update(n for n in (size, size + size // 2) if rows < n <= total // 2)
        size *= 2
    for candidate in sorted(tried):
        if torch.equal(result(candidate, 0), wanted):
            batch = candidate
            break
    _short_batches[case] = batch
    logger.info(
        "LayerNorm SP: %s of %d of %d rows runs on a batch of %d rows.",
        key,
        rows,
        total,
        batch,
    )
    return batch


def enable_sp_reduce_overlap() -> bool:
    """Send the exact reduce-scatter's rows under the GEMM that produces them."""
    _sp_state.reduce_overlap = _sp_state.exact_reduce_scatter
    return _sp_state.reduce_overlap


def sp_reduce_overlap_serves(linear) -> bool:
    """Whether ``linear``'s GEMM can be cut by destination shard in front of the
    exact reduce-scatter (set as ``linear._sp_reduce_overlap``)."""
    from sglang.kernels.ops.communication.sp_matmul_reduce_scatter import (
        supports_matmul_exact_reduce_scatter,
    )

    return (
        _sp_state.reduce_overlap
        and _is_plain_half_linear(linear)
        and supports_matmul_exact_reduce_scatter(linear.weight)
    )


def _matmul_exact_reduce_scatter(linear, x: torch.Tensor) -> Optional[torch.Tensor]:
    """``sp_all_reduce_shard(x @ weight.T)`` with the rows sent under the GEMM,
    or None where the GEMM and the reduction stay separate: short shards, and
    shapes whose all-reduce has no reproduced order."""
    tp_group = get_parallel().tp_group
    if x.shape[0] // tp_group.world_size < SP_REDUCE_OVERLAP_MIN_SHARD_ROWS:
        return None
    order = _reduce_order_for(x.new_empty((x.shape[0], linear.weight.shape[0])))
    if order is None:
        return None
    from sglang.kernels.ops.communication.sp_matmul_reduce_scatter import (
        matmul_exact_reduce_scatter,
    )
    from sglang.srt.layers.communication.sp_reduce_scatter_workspace import (
        sp_reduce_scatter_workspace,
    )

    return matmul_exact_reduce_scatter(
        x,
        linear.weight,
        tp_group.device_group,
        order,
        workspace=sp_reduce_scatter_workspace,
    )


def _reduce_order_for(partial: torch.Tensor):
    """The all-reduce's order for tensors like ``partial``, or None to keep the
    all-reduce.
    """
    from sglang.kernels.ops.communication.sp_exact_reduce_scatter import (
        exact_reduce_scatter,
    )
    from sglang.kernels.ops.communication.sp_reduce_order import (
        discover_reduce_order,
    )
    from sglang.srt.layers.communication.sp_reduce_scatter_workspace import (
        sp_reduce_scatter_workspace,
    )

    key = (tuple(partial.shape), partial.dtype)
    if key in _reduce_orders:
        return _reduce_orders[key]
    if torch.cuda.is_current_stream_capturing():
        return None  # not seen eagerly yet: this graph keeps the all-reduce
    tp_group = get_parallel().tp_group
    world, rank = tp_group.world_size, tp_group.rank_in_group
    order, reproduced = None, False
    if partial.dim() == 2 and partial.dtype == torch.bfloat16 and world in (2, 4, 8):
        try:
            order = discover_reduce_order(
                tp_group.all_reduce, world, rank, partial.shape, partial.device
            )
            reproduced = order is not None
            rows = partial.shape[0] // world
            generator = torch.Generator(device=partial.device)
            for check in range(_REDUCE_ORDER_CHECKS if reproduced else 0):
                generator.manual_seed(1000 * check + rank)
                data = torch.randn(
                    partial.shape, generator=generator, device=partial.device
                )
                if check % 2:
                    data = data * torch.exp2(
                        torch.randint_like(data, -6, 7)
                    )
                data = data.to(partial.dtype)
                wanted = tp_group.all_reduce(data.clone())
                got = exact_reduce_scatter(
                    data,
                    tp_group.device_group,
                    order,
                    workspace=sp_reduce_scatter_workspace,
                )
                reproduced &= torch.equal(
                    got, wanted[rank * rows : (rank + 1) * rows]
                )
        except Exception as e:
            logger.warning("LayerNorm SP: reduce-scatter self-test, %s: %r", key[0], e)
            reproduced = False
    votes = tp_group.all_reduce(
        torch.tensor([float(reproduced)], device=partial.device)
    )
    if int(votes.item()) != world:
        if rank == 0:
            logger.warning(
                "LayerNorm SP: the all-reduce of %s is not reproduced by a "
                "reduce-scatter; keeping the all-reduce for this shape.",
                key[0],
            )
        order = None
    elif rank == 0:
        log = logger.debug if any(_reduce_orders.values()) else logger.info
        log(
            "LayerNorm SP: %s is reduced by a reduce-scatter in the all-reduce's "
            "order (%d addition trees of %d shape(s), cells of %d elements).",
            key[0],
            len(order.programs),
            len(order.shapes),
            order.cell_elements,
        )
    _reduce_orders[key] = order
    return order


# Shortest half of a shard.
SP_HALF_MIN_ROWS = 384


def enable_sp_halves() -> bool:
    """Run a layer's reductions and its expert-input gather as a pipeline over
    two halves of every rank's shard (``sp_half_pipeline``): needs the exact
    reduce-scatter, the peer-copy gather and counter barriers."""
    from sglang.srt.layers.communication.sp_peer_buffer import (
        peer_buffer_counter_barrier,
    )

    _sp_state.halves = (
        _sp_state.exact_reduce_scatter
        and _sp_state.peer_copy_gather
        and peer_buffer_counter_barrier()
    )
    return _sp_state.halves


def sp_halves_serve(like: torch.Tensor, num_tokens: int, widths) -> bool:
    """Whether a forward of ``num_tokens`` tokens can run in two halves: whole
    halves of enough rows (in eights, as the row-wise GEMMs were compared),
    and a reproduced order for the ``[num_tokens, width]`` reductions (asked
    of the all-reduce here, outside graph capture)."""
    tp_size = get_parallel().tp_group.world_size
    return (
        _sp_state.halves
        and num_tokens % (16 * tp_size) == 0
        and num_tokens // (2 * tp_size) >= SP_HALF_MIN_ROWS
        and all(
            _reduce_order_for(like.new_empty((num_tokens, width))) is not None
            for width in widths
        )
    )


def sp_half_pipeline(like: torch.Tensor, hidden_size: int):
    """The transfers of one layer of this forward, issued in two halves of the
    shard on the current stream."""
    from sglang.kernels.ops.communication.sp_half_pipeline import SPHalfPipeline
    from sglang.srt.layers.communication.sp_collective_gemm_workspace import (
        sp_collective_gemm_workspace,
    )
    from sglang.srt.layers.communication.sp_reduce_scatter_workspace import (
        sp_reduce_scatter_workspace,
    )

    group = get_parallel().tp_group.device_group
    rows = sp_num_tokens() // get_parallel().tp_group.world_size
    return SPHalfPipeline(
        group,
        rows,
        sp_collective_gemm_workspace("ag", group, rows, hidden_size, like),
        lambda width: sp_reduce_scatter_workspace(
            group, rows, width, like.dtype, like.device
        ),
    )


def sp_reduce_order(like: torch.Tensor, num_rows: int, width: int):
    """The reproduced order of a ``[num_rows, width]`` reduction (None: none)."""
    return _reduce_orders.get(((num_rows, width), like.dtype))


def _device_has_stream_wait_values() -> bool:
    """cuStreamWaitValue32, which orders the work on a tensor after its copies."""
    import cuda.bindings.driver as cuda

    _, device = cuda.cuDeviceGet(torch.cuda.current_device())
    _, supported = cuda.cuDeviceGetAttribute(
        cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_WAIT_VALUE_NOR,
        device,
    )
    return bool(supported)


def sp_peer_copy_gather_enabled() -> bool:
    return _sp_state.peer_copy_gather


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


# --- shard gather / reduction around a block on the full sequence -------------
def sp_all_gather_shards(*shards: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """g for several per-rank shards at once: each ``[M_pad/tp, ...]`` becomes
    the full ``[M_pad, ...]`` in rank order (the entry scatter's row order,
    padding rows included).
    """
    tp_group = get_parallel().tp_group
    if tp_group.world_size == 1:
        return shards
    shards = tuple(shard.contiguous() for shard in shards)
    if tp_group.pynccl_comm is not None:
        return tuple(tp_group.all_gatherv(list(shards)))
    outputs = []
    for shard in shards:
        output = shard.new_empty(
            (shard.shape[0] * tp_group.world_size, *shard.shape[1:])
        )
        tp_group.all_gather_into_tensor(output, shard)
        outputs.append(output)
    return tuple(outputs)


def sp_all_reduce_shard(partial: torch.Tensor) -> torch.Tensor:
    """g-bar for a per-rank partial result ``[M_pad, ...]`` whose reduction is a
    separate collective: the replicated forward's all-reduce, narrowed to this
    rank's ``[M_pad/tp, ...]`` shard.
    """
    tp_group = get_parallel().tp_group
    tp_size = tp_group.world_size
    if tp_size == 1:
        return partial
    if partial.shape[0] % tp_size:
        raise ValueError(
            "The SP reduction needs the padded sequence the entry scatter and "
            f"the shard gather produce; got {partial.shape[0]} rows for TP{tp_size}."
        )
    rows = partial.shape[0] // tp_size
    partial = partial.contiguous()
    if _sp_state.exact_reduce_scatter:
        order = _reduce_order_for(partial)
        if order is not None:
            from sglang.kernels.ops.communication.sp_exact_reduce_scatter import (
                exact_reduce_scatter,
            )
            from sglang.srt.layers.communication.sp_reduce_scatter_workspace import (
                sp_reduce_scatter_workspace,
            )

            return exact_reduce_scatter(
                partial,
                tp_group.device_group,
                order,
                workspace=sp_reduce_scatter_workspace,
            )
    reduced = tp_group.all_reduce(partial)
    return reduced.narrow(0, tp_group.rank_in_group * rows, rows)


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

    Muse Spark selects CUTLASS on Blackwell and keeps the GEMM and the
    collective separate elsewhere (``_sp_separate_collective``: an NCCL
    all-gather before the GEMM, the replicated all-reduce after it); other models
    keep the Torch symmetric-memory path. Both fused paths require an
    unquantized, bias-free bf16/fp16 linear. The decision depends only on
    static layer properties and is identical across TP ranks.
    """
    if not (
        _HAS_TORCH_SYMM_MEM_FUSED or getattr(linear, "_sp_use_cutlass", False)
    ) or getattr(linear, "_sp_separate_collective", False):
        return False
    return _is_plain_half_linear(linear)


# Shortest shard whose all-gather is pipelined with the GEMM.
_PIPELINED_GEMM_MIN_SHARD_ROWS = 512


def sp_peer_copy_gather_serves(linear) -> bool:
    """Whether the pipelined peer-copy all-gather + GEMM can replace this
    linear's all-gather + forward (set as ``linear._sp_peer_copy_gather``)."""
    from sglang.kernels.ops.communication.sp_collective_gemm import (
        supports_all_gather_matmul,
    )

    return (
        sp_peer_copy_gather_enabled()
        and _is_plain_half_linear(linear)
        and supports_all_gather_matmul(
            linear.weight, get_parallel().tp_group.world_size
        )
    )


def _is_plain_half_linear(linear) -> bool:
    """An unquantized, bias-free bf16/fp16 linear: its forward is one GEMM."""
    if linear.bias is not None:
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
        getattr(linear, "_sp_peer_copy_gather", False)
        and input_parallel.shape[0] >= _PIPELINED_GEMM_MIN_SHARD_ROWS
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
    multicast reduce-scatter epilogue; Muse Spark layers with a separate
    collective keep the replicated all-reduce (``sp_all_reduce_shard``); other
    models retain their existing path.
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
    if getattr(linear, "_sp_separate_collective", False):
        if getattr(linear, "_sp_reduce_overlap", False) and bias is None:
            reduced = _matmul_exact_reduce_scatter(linear, x)
            if reduced is not None:
                return reduced
        from sglang.srt.distributed.device_communicators.pynccl_allocator import (
            use_symmetric_memory,
        )

        with use_symmetric_memory(get_parallel().tp_group):
            full = linear.quant_method.apply(linear, x, bias)
        return sp_all_reduce_shard(full)
    full = linear.quant_method.apply(linear, x, bias)
    output = full.new_empty((padded // tp_size, *full.shape[1:]))
    get_parallel().tp_group.reduce_scatter_tensor(output, full)
    return output
