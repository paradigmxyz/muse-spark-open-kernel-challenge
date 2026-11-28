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
    get_flags().sp.min_tokens = getattr(get_parallel(), "layernorm_sp_min_tokens", 0)
    _fused_gather.enabled = getattr(get_parallel(), "layernorm_sp_fused_gather", False)


def layernorm_sp_enabled() -> bool:
    return get_flags().sp.enabled


def runs_sp(forward_mode, num_tokens: int) -> bool:
    """Whether this forward runs SP: an enabled model, prefill only, with at
    least ``flags.sp.min_tokens`` tokens.

    ``num_tokens`` is the whole (unsharded) count, the same on every TP rank; a
    prefill CUDA graph and its eager tail both see the bucket's count.

    Code outside the CUDA-graph-captured region must use this and not
    ``get_forward().sp_active``: Python writes made inside that region do not
    re-execute on graph replay, so the flag is stale there.
    """
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    return (
        layernorm_sp_enabled()
        and forward_mode == ForwardMode.EXTEND
        and num_tokens >= get_flags().sp.min_tokens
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


def sp_reduce_scatter(partial: torch.Tensor) -> torch.Tensor:
    tp_group = get_parallel().tp_group
    tp_size = tp_group.world_size
    if tp_size == 1:
        return partial
    num_tokens = partial.shape[0]
    padded = ceil_align(num_tokens, tp_size)
    if padded != num_tokens:
        partial = torch.nn.functional.pad(partial, (0, 0, 0, padded - num_tokens))
    return _reduce_scatter_rows(partial.contiguous())


def _custom_all_reduce_takes(partial: torch.Tensor) -> bool:
    ca_comm = get_parallel().tp_group.ca_comm
    return (
        ca_comm is not None
        and not ca_comm.disabled
        and ca_comm.should_custom_ar(partial)
    )


def _reduce_scatter_rows(partial: torch.Tensor) -> torch.Tensor:
    group = get_parallel().tp_group
    rows = partial.shape[0] // group.world_size
    if _custom_all_reduce_takes(partial):
        start = group.rank_in_group * rows
        return group.all_reduce(partial)[start : start + rows]
    output = partial.new_empty((rows, *partial.shape[1:]))
    group.reduce_scatter_tensor(output, partial)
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
    A linear marked ``_sp_unfused`` never takes it.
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
    if _fused_gather.enabled and getattr(linear, "_sp_fused_gather", False):
        output = _fused_gather_matmul(linear, input_parallel, bias)
        if output is not None:
            return output[:num_tokens]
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
    if getattr(linear, "sp_replicated_weight", None) is not None:
        return replicated_row_parallel_matmul(linear, input_)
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
    return _reduce_scatter_rows(full)


_replicated_weight_bytes = 0


def record_replicated_weight_bytes(num_bytes: int) -> None:
    global _replicated_weight_bytes
    _replicated_weight_bytes = num_bytes


def replicated_weight_bytes() -> int:
    return _replicated_weight_bytes


def replicated_row_parallel_matmul(linear, input_: torch.Tensor) -> torch.Tensor:
    group = get_parallel().tp_group
    tp_size = group.world_size
    num_tokens, cols = input_.shape
    padded = ceil_align(num_tokens, tp_size)
    x = input_
    if padded != num_tokens:
        x = torch.nn.functional.pad(x, (0, 0, 0, padded - num_tokens))
    x = x.contiguous()
    received = torch.empty_like(x)
    comm = group.pynccl_comm
    if comm is not None and comm.available:
        with comm.change_state(enable=True):
            comm.all_to_all_single(received.view(-1), x.view(-1))
    else:
        group.all_to_all_single(received, x)
    rows = padded // tp_size
    shard_input = (
        received.view(tp_size, rows, cols).transpose(0, 1).reshape(rows, -1)
    )
    return _whole_weight_matmul(linear, shard_input)


def _whole_weight_matmul(linear, shard_input: torch.Tensor) -> torch.Tensor:
    matmul = torch.backends.cuda.matmul
    allow_reduced = matmul.allow_bf16_reduced_precision_reduction
    matmul.allow_bf16_reduced_precision_reduction = False
    try:
        return torch.nn.functional.linear(shard_input, linear.sp_replicated_weight)
    finally:
        matmul.allow_bf16_reduced_precision_reduction = allow_reduced



class _PeerMatrix:
    def __init__(self, storage, handle, dst, rank, world) -> None:
        self.storage, self.handle, self.dst = storage, handle, dst
        self.rank, self.world = rank, world
        self.logged = False


_peer_matrices: dict = {}


def _sp_max_tokens() -> int:
    from sglang.srt.runtime_context import get_schedule

    schedule = get_schedule()
    chunked = schedule.chunked_prefill_size
    if chunked is not None and chunked > 0:
        return int(chunked)
    return int(schedule.max_prefill_tokens or 0)


def _peer_matrix(use: str, rows: int, width: int, x: torch.Tensor):
    found = _peer_matrices.get(use)
    if found is not None or torch.cuda.is_current_stream_capturing():
        return found if isinstance(found, _PeerMatrix) else None
    group = get_parallel().tp_group
    error, failed = None, []
    for step in ("allocate", "map"):
        try:
            if step == "allocate":
                import torch.distributed._symmetric_memory as symm_mem

                storage = symm_mem.empty((rows, width), dtype=x.dtype, device=x.device)
            else:
                handle = symm_mem.rendezvous(storage, group.device_group)
                ptrs = [
                    handle.get_buffer(r, storage.shape, storage.dtype).data_ptr()
                    for r in range(group.world_size)
                ]
                if any(ptr % 256 for ptr in ptrs):
                    raise RuntimeError("peer matrices are not 256-byte aligned")
                dst = torch.tensor(ptrs, dtype=torch.int64, device=x.device)
        except Exception as exc:
            error = exc
        failed = _failed_ranks(error is None)
        if failed:
            break
    if failed:
        _peer_matrices[use] = "set-up failed on ranks %s (%r)" % (failed, error)
        logger.warning("LayerNorm SP %s off: %s", use, _peer_matrices[use])
        return None
    handle.barrier(channel=0)
    _peer_matrices[use] = _PeerMatrix(
        storage, handle, dst, group.rank_in_group, group.world_size
    )
    logger.info("LayerNorm SP %s: %d x %d per rank", use, rows, width)
    return _peer_matrices[use]


def _fits(matrix: _PeerMatrix, x: torch.Tensor, rows: int, width: int) -> bool:
    ok = rows <= matrix.storage.shape[0] and width == matrix.storage.shape[1]
    if not (ok and x.dtype == matrix.storage.dtype) and not matrix.logged:
        matrix.logged = True
        logger.info("LayerNorm SP peer matrix: %s does not fit", x.shape)
    return ok and x.dtype == matrix.storage.dtype


def gated_replicated_row_parallel_matmul(
    linear, norm_gate, x: torch.Tensor, gate: torch.Tensor
) -> Optional[torch.Tensor]:
    if (
        not get_forward().sp_active
        or getattr(linear, "sp_replicated_weight", None) is None
        or linear.tp_group is None
        or linear.tp_group.world_size < 2
        or torch.compiler.is_compiling()
        or not norm_gate.scatter_eligible(x, gate)
    ):
        return None
    num_tokens, cols = x.shape
    world = linear.tp_group.world_size
    rows = -(-num_tokens // world)
    cap = -(-max(_sp_max_tokens(), num_tokens) // world)
    matrix = _peer_matrix("o_proj gate write", cap, world * cols, x)
    if matrix is None or not _fits(matrix, x, rows, world * cols):
        return None
    local = matrix.storage[:rows]
    matrix.handle.barrier(channel=0)
    norm_gate.scatter_rows(x, gate, local, matrix.dst, matrix.rank)
    matrix.handle.barrier(channel=0)
    return _whole_weight_matmul(linear, local)


def sp_publish_shard(x: torch.Tensor, routes=None) -> Optional[tuple]:
    world = get_parallel().tp_group.world_size
    cap = -(-max(_sp_max_tokens(), x.shape[0] * world) // world)
    n = 0 if routes is None else routes.shape[1]
    matrix = _peer_matrix("expert input pack", cap - (-cap * 2 * n // x.shape[1]), x.shape[1], x)
    if matrix is not None and n and not hasattr(matrix, "routes"):
        start, shape, dtype = cap * x.shape[1], matrix.storage.shape, matrix.storage.dtype
        try:
            views = [
                matrix.handle.get_buffer(r, shape, dtype).view(-1)[start : start + cap * 2 * n]
                .view(torch.int32).view(cap, n)
                for r in range(world)
            ]
        except Exception:
            views = None
        matrix.routes = None if _failed_ranks(views is not None) else views
    if matrix is None or not _fits(matrix, x, x.shape[0], x.shape[1]):
        return None
    views = getattr(matrix, "routes", None) if n else None
    if views is not None and not (x.shape[0] <= len(views[0]) and n == views[0].shape[1]):
        views = None
    matrix.handle.barrier(channel=0)
    matrix.storage[: x.shape[0]].copy_(x)
    if views is not None:
        views[matrix.rank][: x.shape[0]].copy_(routes)
    matrix.handle.barrier(channel=0)
    return matrix.dst, x.shape[0], views and torch.cat([v[: x.shape[0]] for v in views])


def sp_combine_matrix(x: torch.Tensor, num_tokens: int) -> Optional[_PeerMatrix]:
    world, width = get_parallel().tp_group.world_size, x.shape[1]
    padded = ceil_align(num_tokens, world)
    meta = torch.empty((padded, width), dtype=x.dtype, device="meta")
    if world < 2 or _custom_all_reduce_takes(meta):
        return None
    cap = ceil_align(max(_sp_max_tokens(), num_tokens), world)
    rows = cap + -(-cap // (2 * width))
    matrix = _peer_matrix("expert output combine", rows, width, x)
    push = getattr(get_parallel(), "layernorm_sp_push_expert_combine", False)
    need = (padded if push else num_tokens) + -(-padded // (2 * width))
    if matrix is None or not _fits(matrix, x, need, width):
        return None
    matrix.push = push
    matrix.handle.barrier(channel=0)
    return matrix


def sp_agreed(owner, key: str, ok) -> bool:
    agreed = getattr(owner, key, None)
    if agreed is None:
        if torch.cuda.is_current_stream_capturing():
            return False
        agreed = not _failed_ranks(bool(ok()))
        setattr(owner, key, agreed)
    return agreed


def _failed_ranks(ok: bool) -> list:
    group = get_parallel().tp_group
    flags = torch.zeros(group.world_size, dtype=torch.int32)
    flags[group.rank_in_group] = 0 if ok else 1
    torch.distributed.all_reduce(flags, group=group.cpu_group)
    return [rank for rank, failed in enumerate(flags.tolist()) if failed]



class _SPFusedGather:
    def __init__(self) -> None:
        self.enabled = False
        self.capacity = 0
        self.captured = False
        self.off_reason: Optional[str] = None


_fused_gather = _SPFusedGather()


def _fused_gather_matmul(linear, x: torch.Tensor, bias) -> Optional[torch.Tensor]:
    from sglang.kernels.ops.communication import sp_collective_gemm as ops
    from sglang.srt.layers.communication.sp_collective_gemm_workspace import (
        sp_collective_gemm_workspace,
    )
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    group = get_parallel().tp_group
    weight = linear.weight
    if (
        _fused_gather.off_reason is not None
        or bias is not None
        or not isinstance(linear.quant_method, UnquantizedLinearMethod)
        or weight.shape[0] % ops._TILE_N
        or not ops._use_ag_cublas(x, group.world_size)
        or torch.compiler.is_compiling()
    ):
        return None
    capturing = torch.cuda.is_current_stream_capturing()
    align = ops._ag_tile(weight.shape[0])[0]
    rows = ceil_align(x.shape[0], align)
    if rows > _fused_gather.capacity:
        if capturing or _fused_gather.captured:
            return None
        error = None
        try:
            import cuda.bindings.driver  # noqa: F401

            ops._check_inputs(x, weight, group.device_group, "cublas")
            ws = sp_collective_gemm_workspace(
                "ag", group.device_group, rows, x.shape[1], x, align
            )
        except Exception as exc:
            error = exc
        failed = _failed_ranks(error is None)
        if failed:
            _fused_gather.off_reason = "setup failed on ranks %s (%r)" % (failed, error)
            logger.warning(
                "LayerNorm SP fused gather off: %s", _fused_gather.off_reason
            )
            return None
        _fused_gather.capacity = ws.capacity
        logger.info("LayerNorm SP fused gather: %d rows per rank", ws.capacity)
    _fused_gather.captured |= capturing
    return ops.all_gather_matmul(
        x,
        weight,
        group.device_group,
        workspace=sp_collective_gemm_workspace,
        backend="cublas",
    )
