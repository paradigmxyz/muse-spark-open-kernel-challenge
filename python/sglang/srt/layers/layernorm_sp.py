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
import functools
import logging
import time
from typing import Optional

import msgspec
import torch

from sglang.srt.layers.layernorm_sp_pipeline import Pipeline, PullTransport
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
)
from sglang.srt.runtime_context import (
    get_flags,
    get_forward,
    get_parallel,
    get_schedule,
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


class _SPModelConfig(msgspec.Struct, frozen=True):
    """Per-model SP choices, bound once at model construction."""

    min_tokens: int = 0
    fused_collectives: bool = True
    eager_collectives: bool = False


_sp_config = _SPModelConfig()


def configure_sp(
    *, min_tokens: int, fused_collectives: bool, eager_collectives: bool = False
) -> None:
    global _sp_config
    _sp_config = _SPModelConfig(
        min_tokens=min_tokens,
        fused_collectives=fused_collectives,
        eager_collectives=eager_collectives,
    )


def runs_sp(forward_mode, num_tokens: Optional[int] = None) -> bool:
    """Whether this forward runs SP: an enabled model, prefill only.

    ``num_tokens`` is the forward's row count as the captured body sees it (the
    graph bucket on replay); every caller of one forward must pass the same value.

    Code outside the CUDA-graph-captured region must use this and not
    ``get_forward().sp_active``: Python writes made inside that region do not
    re-execute on graph replay, so the flag is stale there.
    """
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    if not (layernorm_sp_enabled() and forward_mode == ForwardMode.EXTEND):
        return False
    return num_tokens is None or num_tokens >= _sp_config.min_tokens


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


_MAX_PARTS = 8
_MIN_PART_TOKENS = 4096
_pipeline: Optional[Pipeline] = None


@contextlib.contextmanager
def _exchange():
    """Scope of one TP collective: a pipelined pass issues it on the running part's
    stream, giving the next part its turn meanwhile."""
    pipeline = _pipeline
    if pipeline is None:
        yield
        return
    main = torch.cuda.current_stream()
    side = pipeline.exchange_stream()
    side.wait_stream(main)
    with torch.cuda.stream(side):
        yield
    arrived = side.record_event()
    pipeline.hand_over()
    main.wait_event(arrived)


_pull_transport: Optional[PullTransport] = None
_PULL_MIN_RATE = 50e9


def _timed_exchange(capacity: int) -> float:
    """Milliseconds of an exchange of a full outbox."""
    tp_group = get_parallel().tp_group
    payload = torch.zeros(capacity, dtype=torch.uint8, device="cuda")
    received = payload.new_empty(capacity * tp_group.world_size)
    for _ in range(2):
        torch.distributed.barrier(group=tp_group.cpu_group)
        start = time.perf_counter()
        _pull_transport.exchange(
            pipeline=None, payload=payload, offset=0, into=received
        )
        torch.cuda.synchronize()
    return 1e3 * (time.perf_counter() - start)


def _part_tokens(num_tokens: int) -> int:
    """Rows of a part: the flag's, in whole multiples past ``_MAX_PARTS`` parts."""
    part = get_parallel().layernorm_sp_pipeline_part_tokens
    return part * -(-num_tokens // (part * _MAX_PARTS))


def pipeline_cuts(num_tokens: int) -> list[int]:
    """Rows a pipelined pass is cut at, where part-size chunks would end; a last part
    under ``_MIN_PART_TOKENS`` joins the one before it."""
    part = _part_tokens(num_tokens)
    return [
        cut
        for cut in range(part, num_tokens, part)
        if num_tokens - cut >= _MIN_PART_TOKENS
    ]


def pipeline_outboxes(max_tokens: int) -> tuple[int, int]:
    """Parts at most, and the longest part's rows, of passes of up to ``max_tokens``."""
    part = _part_tokens(max_tokens)
    return -(-max_tokens // part), part + _MIN_PART_TOKENS


def prepare_pull_transport(*, capacity: int, parts: int) -> None:
    """Outboxes of ``capacity`` bytes and CUDA IPC mappings of the peers', at load."""
    global _pull_transport
    tp_group = get_parallel().tp_group
    _pull_transport = PullTransport(
        tp_group=tp_group, capacity=capacity, ipc_manager=_ipc_manager(), parts=parts
    )
    usable = _pull_transport.usable
    if usable:
        millis = _min_over_ranks([_timed_exchange(capacity)])[0]
        limit = 1e3 * capacity * (tp_group.world_size - 1) / _PULL_MIN_RATE
        usable = millis <= limit
        logger.info(
            "SP pipeline exchange over CUDA IPC: %d B from each peer in %.3f ms "
            "(least of %d ranks)",
            capacity,
            millis,
            tp_group.world_size,
        )
    if not usable:
        logger.info("SP pipeline: CUDA IPC unusable, collectives stay")
        _pull_transport = None
    torch.cuda.empty_cache()


def _pulls(payload: torch.Tensor) -> bool:
    """Whether this exchange goes over CUDA IPC."""
    return (
        _pipeline is not None
        and _pull_transport is not None
        and payload.numel() * payload.element_size() <= _pull_transport.capacity
    )


def partial_out(*, rows: int, width: int, dtype: torch.dtype) -> Optional[torch.Tensor]:
    """Where to produce the ``[rows, width]`` operand of an ``sp_reduce_scatter`` that is
    the next exchange: the outbox a pipelined part sends it from, if it holds it."""
    if (
        _pipeline is None
        or _pull_transport is None
        or rows * width * dtype.itemsize > _pull_transport.capacity
    ):
        return None
    return _pull_transport.next_outbox(
        part=_pipeline.current_part(), rows=rows, width=width, dtype=dtype
    )


def keep_part_order(layer_idx: int) -> None:
    """A pipelined pass's later half starts a layer behind the earlier one, whose
    keys of that layer it attends to."""
    if _pipeline is not None:
        _pipeline.keep_order(layer_idx)


def _all_gather_into(output: torch.Tensor, shard: torch.Tensor) -> None:
    trim_cache()
    if _pulls(shard):
        rows = shard.shape[0]
        _pull_transport.exchange(
            pipeline=_pipeline, payload=shard, offset=0, into=output
        )
        rank = get_parallel().tp_group.rank_in_group
        output[rank * rows : (rank + 1) * rows].copy_(shard)
        return
    with _exchange():
        get_parallel().tp_group.all_gather_into_tensor(output, shard)


def _reduce_scatter_into(output: torch.Tensor, partial: torch.Tensor) -> None:
    if _pulls(partial):
        tp_group = get_parallel().tp_group
        rank, rows = tp_group.rank_in_group, output.shape[0]
        addends = partial.new_empty((tp_group.world_size, *output.shape))
        _pull_transport.exchange(
            pipeline=_pipeline,
            payload=partial,
            offset=rank * output.numel(),
            into=addends,
        )
        addends[rank].copy_(partial[rank * rows : (rank + 1) * rows])
        torch.sum(addends, dim=0, out=output)
        return
    with _exchange():
        get_parallel().tp_group.reduce_scatter_tensor(output, partial)


def _zero_output(output: torch.Tensor, *_) -> None:
    output.zero_()


_eager_all_gather_into = eager_on_graph(capture_stub=_zero_output)(_all_gather_into)
_eager_reduce_scatter_into = eager_on_graph(capture_stub=_zero_output)(
    _reduce_scatter_into
)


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
    if _sp_config.eager_collectives:
        _eager_all_gather_into(output, hidden_states)
    else:
        _all_gather_into(output=output, shard=hidden_states)
    return output[:num_tokens]


def sp_gather_into(output: torch.Tensor, shard: torch.Tensor) -> None:
    """All-gather the ranks' shards end to end into ``output`` ``[tp * rows, ...]``."""
    assert _sp_config.eager_collectives
    _eager_all_gather_into(output, shard.contiguous())


def pipelines_pass(forward_batch) -> bool:
    """Whether this SP pass runs as pipelined parts: eager, longer than a part,
    its reads in the request-to-token table."""
    return (
        get_parallel().layernorm_sp_pipeline_part_tokens is not None
        and forward_batch.input_ids is not None
        and bool(pipeline_cuts(forward_batch.input_ids.shape[0]))
        and forward_batch.extend_seq_lens_cpu is not None
        and get_parallel().tp_group.world_size > 1
        and not get_attn_backend().kv_index_translator.is_translating
        and not torch.cuda.is_current_stream_capturing()
        and not torch.compiler.is_compiling()
    )


@functools.cache
def _part_streams() -> tuple[torch.cuda.Stream, ...]:
    return tuple(torch.cuda.Stream() for _ in range(_MAX_PARTS))


def run_pipelined(parts: list) -> list:
    """Run a pass's parts (callables, one part's SP forward each) in turns."""
    global _pipeline
    backend = get_attn_backend()

    def save_state():
        return _sp_state.num_tokens, backend.forward_metadata

    def restore_state(state) -> None:
        _sp_state.num_tokens, backend.forward_metadata = state

    whole_pass = save_state()
    _pipeline = Pipeline(
        exchange_streams=list(_part_streams()[: len(parts)]),
        save_state=save_state,
        restore_state=restore_state,
    )
    try:
        return _pipeline.run(parts)
    finally:
        _pipeline = None
        restore_state(whole_pass)
        get_forward().set("sp_active", False)


_PASS_BYTES_PER_ROW = 160 * 1024
_pass_budget = 0
_reserved_bound = 0
_unreleasable = -1


def _cuda_bytes(kind: str) -> int:
    return torch.cuda.memory_stats_as_nested_dict()[kind]["all"]["current"]


def bound_pass_memory() -> None:
    """Start an eager SP pass's bound on reserved GPU memory."""
    global _pass_budget, _reserved_bound, _unreleasable
    schedule = get_schedule()
    rows = max(schedule.chunked_prefill_size or 0, schedule.max_prefill_tokens or 0)
    _pass_budget = rows * _PASS_BYTES_PER_ROW
    if _unreleasable < 0:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        _unreleasable = _cuda_bytes("reserved_bytes") - _cuda_bytes("allocated_bytes")
    live = _cuda_bytes("allocated_bytes") + _unreleasable
    _reserved_bound = live + _pass_budget
    trim_cache()


def trim_cache() -> None:
    """Return torch's unused CUDA blocks to the driver once the pass is over its
    bound: blocks cached by passes of other sizes rarely fit this one's tensors."""
    global _reserved_bound
    if _pass_budget and _reserved_bound < _cuda_bytes("reserved_bytes"):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        in_use = _cuda_bytes("reserved_bytes") + _pass_budget // 8
        _reserved_bound = max(_reserved_bound, in_use)


def is_sharded(rows: torch.Tensor, num_tokens: int) -> bool:
    """Whether an SP pass's ``rows`` are still a rank's shard (a tp_size-th of its
    tokens); a pipelined pass returns all."""
    return rows.shape[0] != num_tokens or get_parallel().tp_group.world_size == 1


def sp_reduce_scatter(partial: torch.Tensor) -> torch.Tensor:
    """g-bar: sum the per-rank ``[M_pad, h]`` partials across the TP group and
    keep this rank's ``[M_pad / tp, h]`` shard. ``M_pad`` is a multiple of tp_size."""
    partial = partial.contiguous()
    output = partial.new_empty(
        (partial.shape[0] // get_parallel().tp_group.world_size, *partial.shape[1:])
    )
    if _sp_config.eager_collectives:
        _eager_reduce_scatter_into(output, partial)
    else:
        _reduce_scatter_into(output=output, partial=partial)
    return output


def sp_gather_shards(shard: torch.Tensor) -> torch.Tensor:
    """All-gather the ranks' shards end to end (token order)."""
    return sp_exit_gather(
        shard, num_tokens=shard.shape[0] * get_parallel().tp_group.world_size
    )


def _min_over_ranks(millis: list[float]) -> list[float]:
    """Each timing's TP-group minimum: a rank's own includes its wait for the last."""
    tp_group = get_parallel().tp_group
    gathered = [None] * tp_group.world_size
    torch.distributed.all_gather_object(gathered, millis, group=tp_group.cpu_group)
    return [min(values) for values in zip(*gathered)]


_WARM_UP_SHARD_ELEMENTS = 2048 * 8192


def warm_up_collectives() -> None:
    """Create the TP group's NCCL communicator at load and run the eager collectives
    at a small and a large message size: NCCL connects a protocol at its first use,
    otherwise inside the first prefill of that size."""
    tp_group = get_parallel().tp_group
    if not _sp_config.eager_collectives or tp_group.world_size == 1:
        return
    device = torch.cuda.current_device()
    for elements in (1024, _WARM_UP_SHARD_ELEMENTS):
        shard = torch.zeros(elements, dtype=torch.bfloat16, device=device)
        gathered = shard.new_empty(elements * tp_group.world_size)
        tp_group.all_gather_into_tensor(gathered, shard)
        tp_group.reduce_scatter_tensor(shard, gathered)
        tp_group.all_reduce(shard)
    torch.cuda.synchronize()


@functools.cache
def _ipc_manager():
    from sglang.kernels.ops.communication.all_reduce import IPCManager

    return IPCManager()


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
    if is_sharded(hidden_states, num_tokens):
        hidden_states = sp_exit_gather(hidden_states, num_tokens=num_tokens)
    if hidden_states_before_norm is not None and is_sharded(
        hidden_states_before_norm, num_tokens
    ):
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
        not _sp_config.fused_collectives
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
    out = partial_out(rows=x.shape[0], width=linear.weight.shape[0], dtype=x.dtype)
    if out is not None:
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

        if isinstance(linear.quant_method, UnquantizedLinearMethod):
            linear.quant_method.apply_into(layer=linear, x=x, output=out, bias=bias)
            return sp_reduce_scatter(out)
    return sp_reduce_scatter(linear.quant_method.apply(linear, x, bias))
