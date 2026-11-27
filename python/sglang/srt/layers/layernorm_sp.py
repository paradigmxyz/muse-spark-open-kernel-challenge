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
import os
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Callable, Optional, TypeVar

import torch

from sglang.srt.runtime_context import (
    get_flags,
    get_forward,
    get_parallel,
)
from sglang.srt.utils.common import ceil_align

T = TypeVar("T")


@dataclass
class TapProjection:
    weight: torch.Tensor | None
    applied: bool = False

    def prefill(self, forward: Callable[..., T], *args, **kwargs) -> T:
        token = tap_projection.set(self if self.weight is not None else None)
        try:
            return forward(*args, **kwargs)
        finally:
            tap_projection.reset(token)


tap_projection: ContextVar[TapProjection | None] = ContextVar(
    "dflash_taps", default=None
)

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
    """Whether this forward runs SP: an enabled model, prefill only.

    Code outside the CUDA-graph-captured region must use this and not
    ``get_forward().sp_active``: Python writes made inside that region do not
    re-execute on graph replay, so the flag is stale there.

    A model that set a floor with ``set_sp_min_tokens`` passes ``num_tokens``,
    the forward's token count as its body sees it, at every call.
    """
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    return (
        layernorm_sp_enabled()
        and forward_mode == ForwardMode.EXTEND
        and (num_tokens is None or num_tokens >= _sp_state.min_tokens)
    )


class _SPForwardState:
    """Real (unpadded) token count of the current SP forward.

    An instance attribute, not a ForwardFlags int slot: this is read inside
    torch.compile-traced linear code, where dynamo gives an attribute-source int
    automatic-dynamic, while a dict-slot int recompiles per sequence length.
    """

    num_tokens: int = 0
    # Prefills below this count keep the all-reduce path; set at model construction.
    min_tokens: int = 0


_sp_state = _SPForwardState()


def set_sp_min_tokens(min_tokens: int) -> None:
    _sp_state.min_tokens = max(min_tokens, 1)  # nonzero: a floor is set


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
    get_forward().set("sp_active", False)
    num_tokens = input_ids.shape[0]
    if num_tokens < _sp_state.min_tokens:  # the body kept the all-reduce path
        return hidden_states, hidden_states_before_norm
    hidden_states = sp_exit_gather(hidden_states, num_tokens=num_tokens)
    if hidden_states_before_norm is not None:
        hidden_states_before_norm = sp_exit_gather(
            hidden_states_before_norm, num_tokens=num_tokens
        )
    return hidden_states, hidden_states_before_norm


def sp_reduce_scatter(full: torch.Tensor) -> torch.Tensor:
    """g-bar: reduce-scatter (sum) the ``[M, h]`` partial sums every rank holds
    along dim 0, leaving this rank's ``[M_pad/tp, h]`` shard. M is padded to a
    multiple of tp_size with zero rows, the rows the entry scatter added."""
    tp_group = get_parallel().tp_group
    tp_size = tp_group.world_size
    padded = ceil_align(full.shape[0], tp_size)
    rows = padded // tp_size
    num_tokens = sp_num_tokens()
    real = full[:num_tokens]
    if _sp_state.min_tokens and not tp_group.all_reduce_is_plain_nccl(real):
        # A model with an SP floor adds this sum on the all-reduce below the floor, finer
        # than a reduce-scatter would (FP32 on the custom all-reduce): keep it there on
        # the real rows, then take this rank's. Without a floor: stock's collective.
        reduced = tp_group.all_reduce(real)
        if padded != num_tokens:
            reduced = torch.nn.functional.pad(reduced, (0, 0, 0, padded - num_tokens))
        return reduced.narrow(0, tp_group.rank_in_group * rows, rows)
    if padded != full.shape[0]:
        full = torch.nn.functional.pad(full, (0, 0, 0, padded - full.shape[0]))
    output = full.new_empty((rows, *full.shape[1:]))
    tp_group.reduce_scatter_tensor(output, full.contiguous())
    return output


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


def reserve_fused_workspace(num_tokens: int, width: int, dtype: torch.dtype) -> None:
    """Size Torch's symmetric-memory workspace for the fused collectives of a
    ``num_tokens`` prefill. Call it on every rank before CUDA graph capture.

    Torch grows the workspace on demand and every growth is a cross-rank
    rendezvous: one reservation keeps them out of serving. The fused ops address
    the workspace per peer, so it is made without an NVLink multicast object.
    """
    if not _HAS_TORCH_SYMM_MEM_FUSED:
        return
    from torch.distributed._symmetric_memory import get_symm_mem_workspace

    tp_group = get_parallel().tp_group
    rows = ceil_align(num_tokens, tp_group.world_size) // tp_group.world_size
    # fused_matmul_reduce_scatter asks for two output chunks, all-gather + matmul for one shard.
    min_size = 2 * rows * width * dtype.itemsize
    switch = "TORCH_SYMM_MEM_DISABLE_MULTICAST"  # Torch reads it at every rendezvous
    previous = os.environ.get(switch)
    os.environ[switch] = "1"
    try:
        get_symm_mem_workspace(tp_group.device_group.group_name, min_size=min_size)
        if tp_group.rank_in_group == 0:
            logger.info(
                "SP fused workspace: symmetric_memory = %.2f MB, multicast = False",
                min_size / 2**20,
            )
    finally:
        if previous is None:
            del os.environ[switch]
        else:
            os.environ[switch] = previous


def warm_fused_reduce(
    min_tokens: int, max_tokens: int, width: int, dtype, max_sizes: int
) -> None:
    """Build (no launch) Torch's fused reduce-scatter kernel for the largest
    ``max_sizes`` SP row counts: its shard size is a compile-time constant."""
    try:
        from torch.distributed._symmetric_memory._triton_kernels import (
            reduce_partials_first_dim_kernel as kernel,
        )
    except ImportError:
        return
    n = get_parallel().tp_group.world_size
    rows = range(ceil_align(min_tokens, n) // n, ceil_align(max_tokens, n) // n + 1)
    rows = rows[-max_sizes:]
    start = get_parallel().tp_group.rank_in_group * len(rows) // n
    t = torch.empty(1, dtype=dtype, device="cuda")
    try:
        for r in [*rows[start:], *rows[:start]]:
            kernel.warmup(t, t, r * width, n, False, BLOCK=1024, grid=(1,))
    except Exception as e:  # serve unwarmed
        logger.warning("SP fused warm-up stopped: %s", e)


def sp_fused_matmul_eligible(linear, num_tokens: int = 0) -> bool:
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
    # Torch's fused ops pay a fixed cost per call: a linear can set the token
    # count they win from; below it the plain collectives run.
    if not getattr(linear, "_sp_use_cutlass", False) and num_tokens < getattr(
        linear, "_sp_fused_min_tokens", 0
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
    if sp_fused_matmul_eligible(linear, num_tokens):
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
    if sp_fused_matmul_eligible(linear, num_tokens):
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
    return sp_reduce_scatter(linear.quant_method.apply(linear, x, bias))
