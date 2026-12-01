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
    if get_flags().sp.enabled and _HAS_TORCH_SYMM_MEM_FUSED:
        # torch's reduce-scatter compiles its final reduction once per prefill size.
        from sglang.kernels.ops.communication.symm_mem_reduce_partials import (
            install_runtime_size_reduce_partials,
        )

        install_runtime_size_reduce_partials(get_parallel().tp_group.world_size)


def layernorm_sp_enabled() -> bool:
    return get_flags().sp.enabled


def runs_sp(forward_mode) -> bool:
    """Whether this forward runs SP: an enabled model, prefill only.

    Code outside the CUDA-graph-captured region must use this and not
    ``get_forward().sp_active``: Python writes made inside that region do not
    re-execute on graph replay, so the flag is stale there.
    """
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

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
    if not runs_sp(forward_mode) or input_ids is None:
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
    ):
        return False
    # NCCL below the linear's _sp_symm_mem_min_tokens and, for symm-mem capture-unsafe linears, in captured graphs.
    if sp_num_tokens() < getattr(linear, "_sp_symm_mem_min_tokens", 0) or (
        not getattr(linear, "_sp_symm_mem_capture_safe", True)
        and torch.cuda.is_current_stream_capturing()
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


def _uses_a2a(linear) -> bool:
    min_tokens = getattr(linear, "_sp_a2a_min_tokens", None)
    return (
        min_tokens is not None
        and hasattr(linear, "_sp_a2a_peers")
        and sp_num_tokens() >= min_tokens
        and sp_fused_matmul_eligible(linear)
    )


def share_a2a_weights(linears) -> None:
    """Move row-parallel weights into one symmetric buffer (one signal pad and 2 MB rounding, not one per weight) so
    prefetch_a2a_weight can pull the peers' shards with the copy engines: no SMs and, the weights being static, no
    barriers."""
    import torch.distributed._symmetric_memory as symm_mem

    group, w = get_parallel().tp_group, linears[0].weight
    ends = torch.tensor([x.weight.numel() for x in linears]).cumsum(0).tolist()
    buf = symm_mem.empty(ends[-1], dtype=w.dtype, device=w.device)
    handle = symm_mem.rendezvous(buf, group.device_group.group_name)
    peers = [handle.get_buffer(p, buf.shape, w.dtype) for p in range(group.world_size)]
    for x, end in zip(linears, ends):
        part, shape = slice(end - x.weight.numel(), end), x.weight.shape
        buf[part].view(shape).copy_(x.weight)
        x.weight.data, x._sp_a2a_handle = buf[part].view(shape), handle
        x._sp_a2a_peers = [peer[part].view(shape) for peer in peers]


_a2a_stream: Optional[torch.cuda.Stream] = None


def _pull_2d(
    dst: torch.Tensor, dst_pitch: int, src_ptr: int, src_pitch: int, rows: int
):
    """Copy-engine copy of rows x dst.shape[-1] elements from a peer pointer (no SMs)."""
    from cuda.bindings import runtime as cudart

    width = dst.shape[-1] * dst.element_size()
    (err,) = cudart.cudaMemcpy2DAsync(
        dst.data_ptr(), dst_pitch, src_ptr, src_pitch, width, rows,
        cudart.cudaMemcpyKind.cudaMemcpyDeviceToDevice, _a2a_stream.cuda_stream,
    )  # fmt: skip
    assert err == cudart.cudaError_t.cudaSuccess, err


def prefetch_a2a_weight(linear) -> None:
    """Start gathering the full weight [N, tp * K] for the all-to-all g-bar path on a
    side stream (copy-engine pulls), overlapping the kernels issued before it."""
    global _a2a_stream
    group = get_parallel().tp_group
    if not (get_forward().sp_active and group.world_size > 1 and _uses_a2a(linear)):
        return
    _a2a_stream = _a2a_stream or torch.cuda.Stream()
    n, k = linear.weight.shape
    full = linear.weight.new_empty((n, k * group.world_size))
    _a2a_stream.wait_stream(torch.cuda.current_stream())
    rank, pitch = group.rank_in_group, full.stride(0) * full.element_size()
    # The local block takes SMs: copy it on this stream now, before the attention.
    full[:, rank * k : (rank + 1) * k].copy_(linear.weight)
    for step in range(1, group.world_size):  # staggered: each rank serves one reader
        p = (rank + step) % group.world_size
        dst = full[:, p * k : (p + 1) * k]
        _pull_2d(
            dst, pitch, linear._sp_a2a_peers[p].data_ptr(), k * full.element_size(), n
        )
    done = torch.cuda.Event()
    done.record(_a2a_stream)
    linear._sp_a2a_weight = (full, done)


def _a2a_gbar_matmul(linear, x: torch.Tensor) -> torch.Tensor:
    """g-bar as an all-to-all of the input + one GEMM with the gathered weight.

    Rank d pulls every rank's input columns for its own rows (copy engines, through
    torch's symmetric workspace; no NCCL p2p buffers), so each output is one full-K
    dot product. The weight comes from prefetch_a2a_weight, ideally issued earlier.
    """
    from torch.distributed._symmetric_memory import get_symm_mem_workspace

    group = get_parallel().tp_group
    tp, rank = group.world_size, group.rank_in_group
    pending, linear._sp_a2a_weight = getattr(linear, "_sp_a2a_weight", None), None
    if pending is None:
        prefetch_a2a_weight(linear)
        pending, linear._sp_a2a_weight = linear._sp_a2a_weight, None
    rows, k = x.shape[0] // tp, x.shape[1]
    size = x.element_size()
    symm = get_symm_mem_workspace(group.device_group.group_name, x.numel() * size)
    symm.get_buffer(rank, x.shape, x.dtype).copy_(x)
    symm.barrier(channel=0)  # every rank's input is in its workspace
    x_full = x.new_empty((rows, tp * k))
    x_full[:, rank * k : (rank + 1) * k].copy_(x[rank * rows : (rank + 1) * rows])
    main = torch.cuda.current_stream()
    _a2a_stream.wait_stream(main)
    for step in range(1, tp):
        p = (rank + step) % tp
        src = symm.get_buffer(p, x.shape, x.dtype).data_ptr() + rank * rows * k * size
        _pull_2d(x_full[:, p * k : (p + 1) * k], tp * k * size, src, k * size, rows)
    pulled = torch.cuda.Event()
    pulled.record(_a2a_stream)
    with torch.cuda.stream(_a2a_stream):
        symm.barrier(channel=0)  # peers are done reading this rank's workspace
    main.wait_event(pending[1])
    main.wait_event(pulled)
    out = torch.mm(x_full, pending[0].t())
    main.wait_stream(_a2a_stream)
    return out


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
        if _uses_a2a(linear):
            return _a2a_gbar_matmul(linear, x)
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
