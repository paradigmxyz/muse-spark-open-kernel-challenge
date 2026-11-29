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


_muse_exact_sp = False
_muse_forward_sp = False
_muse_forward_rs = False
_muse_async_tp = False
_AGMM = []  # E1a (T2): NVLSAG 'g' split gather -> GEMM per half (installed by prefill_sp)
def muse_exact_sp_enabled() -> bool:
    return _muse_exact_sp
def set_muse_forward_sp(active: bool, *, rs: bool = False) -> None:
    global _muse_forward_sp, _muse_forward_rs
    _muse_forward_sp = active
    _muse_forward_rs = active and rs
def initialize_layernorm_sp(*, model_config) -> None:
    """Materialize ``flags.sp.enabled``; runs once per worker after distributed
    setup, alongside ``initialize_dp_attention``."""
    global _muse_exact_sp
    architectures = model_config.hf_config.architectures
    stock = bool(
        get_parallel().enable_layernorm_sp
        and architectures
        and architectures[0] in SP_SUPPORTED_ARCHITECTURES
    )
    from sglang.srt.layers.communication.muse_spark_prefill_sp import sp_env
    _muse_exact_sp = bool(
        architectures and is_muse_spark_architecture(architectures[0]) and sp_env()
    )
    assert not (stock and _muse_exact_sp), "--enable-layernorm-sp and SGLANG_ENABLE_MUSE_SPARK_PREFILL_SP: pick one"
    get_flags().sp.enabled = stock or _muse_exact_sp


def layernorm_sp_enabled() -> bool:
    return get_flags().sp.enabled


def runs_sp(forward_mode) -> bool:
    """Whether this forward runs SP: an enabled model, prefill only.

    Code outside the CUDA-graph-captured region must use this and not
    ``get_forward().sp_active``: Python writes made inside that region do not
    re-execute on graph replay, so the flag is stale there.
    """
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    if _muse_exact_sp:
        return _muse_forward_sp and forward_mode in (ForwardMode.EXTEND, ForwardMode.MIXED)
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
    if _muse_exact_sp:
        from sglang.srt.layers.communication.muse_spark_collectives import pynccl_on
        with pynccl_on(tp_group):
            tp_group.all_gather_into_tensor(output, hidden_states)
    else:
        tp_group.all_gather_into_tensor(output, hidden_states)
    return output[:num_tokens]
_GROUP_AG = []
def sp_exit_gather_many(tensors, num_tokens: int) -> tuple:
    tp_group = get_parallel().tp_group
    comm = tp_group.pynccl_comm
    if not (_muse_exact_sp and comm is not None and tp_group.world_size > 1) or _GROUP_AG == [False] or (
            not _GROUP_AG and torch.cuda.is_current_stream_capturing()):
        return tuple(sp_exit_gather(t, num_tokens) for t in tensors)
    ins = [t.contiguous() for t in tensors]
    outs = [t.new_empty((t.shape[0] * tp_group.world_size, *t.shape[1:])) for t in ins]
    with comm.change_state(enable=True):
        comm.group_start()
        try:
            for o, i in zip(outs, ins):
                comm.all_gather(o, i)
        finally:
            comm.group_end()
    outs = tuple(o[:num_tokens] for o in outs)
    if not _GROUP_AG:
        from sglang.srt.layers.communication.muse_spark_collectives import tp_vote
        ref = tuple(sp_exit_gather(t, num_tokens) for t in tensors)
        bad = tp_vote([float(not all(torch.equal(a, b) for a, b in zip(outs, ref)))], group=tp_group)[0]
        _GROUP_AG.append(not bad)
        from sglang.srt.layers.muse_spark import muse_spark_xray
        muse_spark_xray.record("sp-ag", "grouped (eager; SP never captures)" if not bad else "per-tensor (grouped mismatch)")
        if bad:
            return ref
    return outs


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
    sp = runs_sp(forward_mode)
    set_muse_forward_sp(False)
    if not sp or input_ids is None:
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
    if (_muse_exact_sp and not (_muse_forward_rs and _muse_async_tp)) or (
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
    if _AGMM and _muse_exact_sp and not torch.cuda.is_current_stream_capturing():  # SP prefill is eager-only
        w = linear.weight if bias is None and type(linear.quant_method).__name__ == "UnquantizedLinearMethod" else None  # mm(out=)
        y = _AGMM[0](input_parallel, num_tokens, lambda x: linear.quant_method.apply(linear, x, bias), w)
        if y is not None:
            return y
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
    if _muse_exact_sp and not sp_fused_matmul_eligible(linear):
        return _muse_gbar_matmul(linear, input_, bias)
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
    get_parallel().tp_group.reduce_scatter_tensor(output, full)
    return output
def _muse_gbar_matmul(linear, input_: torch.Tensor, bias) -> torch.Tensor:
    from sglang.srt.distributed.device_communicators.pynccl_allocator import (
        use_symmetric_memory,
    )
    from sglang.srt.layers.communication.muse_spark_prefill_sp import moe_dest, reduce_to_rows
    from sglang.srt.layers.dp_attention import is_allocation_symmetric
    tp_group = get_parallel().tp_group
    x, w = input_.contiguous(), linear.weight
    dest = None
    if _C2B[0] is not False and bias is None and x.dim() == 2 and x.dtype == w.dtype == torch.bfloat16:
        dest = moe_dest(x.shape[0], w.shape[0])
        if dest is not None and (dest.data_ptr() % 512 or (_C2B[0] is None and torch.cuda.is_current_stream_capturing())):
            dest = None
    if dest is not None:
        try:
            torch.mm(x, w.t(), out=dest)
        except Exception:  # noqa: BLE001 - C2b off, stock path below
            _C2B[0], dest = False, None
    if dest is not None and _C2B[0] is None:  # one-time bitwise check vs the stock apply (eager)
        with use_symmetric_memory(tp_group, disabled=not is_allocation_symmetric()):
            ref = linear.quant_method.apply(linear, x, bias=bias)
        _C2B[0] = bool(torch.equal(ref, dest))
        _c2b_xray("ON bitwise vs stock" if _C2B[0] else "OFF: not bitwise vs stock")
        if not _C2B[0]:
            return reduce_to_rows(ref, group=tp_group)
    if dest is not None:
        return reduce_to_rows(dest, group=tp_group)
    with use_symmetric_memory(tp_group, disabled=not is_allocation_symmetric()):
        full = linear.quant_method.apply(linear, x, bias=bias)
    return reduce_to_rows(full, group=tp_group)
_C2B = [None]  # C2b (T5): None = untested, then True / False for the process
def _c2b_xray(status: str) -> None:
    try:
        from sglang.srt.layers.muse_spark import muse_spark_xray
        muse_spark_xray.record("c2b", status)
    except Exception:  # noqa: BLE001 - diagnostics only
        pass
