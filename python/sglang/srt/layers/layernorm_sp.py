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
    architecture = architectures[0] if architectures else None
    explicit = bool(
        get_parallel().enable_layernorm_sp
        and architecture in SP_SUPPORTED_ARCHITECTURES)
    by_default = not explicit and muse_spark_gathered_sp_default(architecture)
    get_flags().sp.enabled = explicit or by_default
    global _sp_min_tokens
    if by_default:
        from sglang.kernels.ops.communication.muse_spark_all_gather import MAX_TOKENS

        _sp_min_tokens = MAX_TOKENS + 1


def muse_spark_gathered_sp_default(architecture: Optional[str]) -> bool:
    from sglang.srt.runtime_context import get_exec, get_lora, get_model, get_spec
    from sglang.srt.utils import is_cuda

    parallel = get_parallel()
    return (
        is_muse_spark_architecture(architecture) and is_cuda() and torch.cuda.get_device_capability() == (9, 0)
        and get_model().quantization == "modelopt_fp4" and get_exec().moe.moe_runner_backend == "marlin"
        and get_exec().moe.moe_a2a_backend == "none" and parallel.tp_size in (4, 8)
        and parallel.moe_ep_size == parallel.tp_size and parallel.attn_dp_size == 1 and parallel.pp_size == 1
        and get_spec().speculative_algorithm in (None, "DFLASH")
        and not get_lora().enable_lora
    )


def layernorm_sp_enabled() -> bool:
    return get_flags().sp.enabled


_sp_min_tokens = 0


def align_sp_min_tokens(capture_num_tokens, architecture: Optional[str]) -> None:
    global _sp_min_tokens
    if not _sp_min_tokens or not is_muse_spark_architecture(architecture):
        return
    if max(capture_num_tokens, default=0) >= _sp_min_tokens:
        below = [n for n in capture_num_tokens if n < _sp_min_tokens]
        _sp_min_tokens = max(below) + 1 if below else 0
    logger.info("Muse Spark prefills under %d tokens run in the TP form (prefill buckets)", _sp_min_tokens)


def tp_form_max_tokens() -> int:
    return max(_sp_min_tokens - 1, 0)


def runs_sp(forward_mode, num_tokens: Optional[int] = None) -> bool:
    """Whether this forward runs SP: an enabled model, a prefill (or a prefill with running requests' rows mixed in).

    Code outside the CUDA-graph-captured region must use this and not
    ``get_forward().sp_active``: Python writes made inside that region do not
    re-execute on graph replay, so the flag is stale there.
    """
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    if num_tokens is not None and num_tokens < _sp_min_tokens:
        return False
    return layernorm_sp_enabled() and forward_mode in (ForwardMode.EXTEND, ForwardMode.MIXED)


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


def sp_reduce_scatter(output: torch.Tensor, full: torch.Tensor) -> None:
    tp_group = get_parallel().tp_group
    ca_comm = tp_group.ca_comm
    if ca_comm is not None and not ca_comm.disabled and ca_comm.should_custom_ar(full):
        reduced = tp_group.all_reduce(full)
        output.copy_(
            reduced.reshape(-1).narrow(0, tp_group.rank_in_group * output.numel(), output.numel()).view_as(output))
        return
    tp_group.reduce_scatter_tensor(output, full)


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
        or linear.bias is not None
    ):
        return False
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    if not isinstance(linear.quant_method, UnquantizedLinearMethod):
        return False
    return linear.weight.dtype in (torch.bfloat16, torch.float16)


def _fuses_matmul(linear, num_tokens: int) -> bool:
    return sp_fused_matmul_eligible(linear) and num_tokens >= getattr(linear, "_sp_fused_min_tokens", 0)


def ar_pull_view(group, shape: tuple[int, int], dtype, forward_batch, linear=None) -> Optional[torch.Tensor]:
    from sglang.srt.utils import is_cuda

    if not is_cuda():
        return None
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import CustomAllReduceV2
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    from sglang.srt.runtime_context import get_lora

    mode, parallel = forward_batch.forward_mode if forward_batch is not None else None, get_parallel()
    if (
        not isinstance(group.ca_comm, CustomAllReduceV2) or mode is None
        or dtype != torch.bfloat16 or get_lora().enable_lora or parallel.attn_tp_size != parallel.tp_size
        or (linear is not None and not isinstance(linear.quant_method, UnquantizedLinearMethod))):
        return None
    return group.ca_comm.pull_view(shape, dtype) if mode.is_decode() or mode.is_target_verify() else None


def sp_fused_input_slot(linear, x, boundary):
    if (
        not get_forward().sp_active or getattr(linear, "_sp_use_cutlass", False) or not boundary.jit_selected()
        or not _fuses_matmul(linear, sp_num_tokens())):
        return {}
    ws = _workspace(x)
    return {"output": ws.get_buffer(ws.rank, x.shape, x.dtype)}


def _workspace(x):
    from torch.distributed._symmetric_memory import get_symm_mem_workspace

    return get_symm_mem_workspace(get_parallel().tp_group.device_group.group_name, min_size=x.nbytes)


def _all_gather_matmul_in_slot(x, weight, ws):
    from torch.distributed._symmetric_memory import _get_backend_stream

    world, m = ws.world_size, x.shape[0]
    out = x.new_empty((world * m, weight.shape[0]))
    main, side = torch.cuda.current_stream(), _get_backend_stream()
    ws.barrier(channel=1)
    side.wait_stream(main)
    for step in range(world):
        peer = (ws.rank + step) % world
        with side if step % 2 else main:
            a = x.new_empty(x.shape).copy_(ws.get_buffer(peer, x.shape, x.dtype)) if step else x
            torch.mm(a, weight.t(), out=out[peer * m : (peer + 1) * m])
    main.wait_event(side.record_event())
    ws.barrier(channel=0)
    return out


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
    if _fuses_matmul(linear, num_tokens):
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
        x, ws = input_parallel.contiguous(), _workspace(input_parallel)
        if x.data_ptr() == ws.buffer_ptrs[ws.rank]:
            return _all_gather_matmul_in_slot(x, linear.weight, ws)[:num_tokens]
        _, mm_outputs = torch.ops.symm_mem.fused_all_gather_matmul(
            x,
            [linear.weight.t()],
            gather_dim=0,
            group_name=group_name,
            return_A=False,
        )
        return mm_outputs[0][:num_tokens]
    exchange = getattr(linear, "_sp_row_exchange", None)
    if (
        exchange is not None and input_parallel.dim() == 2
        and exchange.accepts(rows=input_parallel.shape[0], width=input_parallel.shape[1], dtype=input_parallel.dtype)):
        gathered = exchange.all_gather(input_parallel)[:num_tokens]
    else:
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
    if _fuses_matmul(linear, num_tokens):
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
    exchange = getattr(linear, "_sp_row_exchange", None)
    out = exchange.gemm_reduce_scatter(x, linear) if exchange is not None and bias is None else None
    if out is not None:
        return out
    full = linear.quant_method.apply(linear, x, bias)
    if (
        exchange is not None and full.dim() == 2
        and exchange.accepts(rows=padded // tp_size, width=full.shape[1], dtype=full.dtype)):
        return exchange.reduce_scatter(full)
    output = full.new_empty((padded // tp_size, *full.shape[1:]))
    sp_reduce_scatter(output, full)
    return output
