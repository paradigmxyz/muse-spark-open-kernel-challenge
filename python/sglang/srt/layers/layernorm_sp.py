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

from sglang.srt.environ import envs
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
    if muse_sp_gather_path() and is_muse_spark_architecture(architectures[0]):
        tp_size = get_parallel().tp_group.world_size
        qkv_width = 2 * model_config.head_dim * (model_config.num_attention_heads // tp_size
            + model_config.get_num_kv_heads(tp_size))
        _init_copy_engine_gather(hidden_size=model_config.hidden_size, qkv_width=qkv_width, dtype=model_config.dtype)
        _reserve_pull_plane(_CE_GATHER_MIN_ROWS * model_config.hidden_size * 2)
_sp_pull_limit = None
def _reserve_pull_plane(nbytes: int) -> None:
    from sglang.srt.distributed.device_communicators import custom_all_reduce_v2 as v2
    global _sp_pull_limit
    ca = get_parallel().tp_group.ca_comm
    if isinstance(ca, v2.CustomAllReduceV2) and not ca.disabled:
        _sp_pull_limit = ca.max_pull_size
        ca.reserve_pull_capacity(nbytes)


def layernorm_sp_enabled() -> bool:
    return get_flags().sp.enabled


def muse_sp_gather_path() -> bool:
    return (layernorm_sp_enabled() and torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9)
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
sp_tap_projector = None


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
    if not sp_pull([hidden_states], [output], wide=True):
        tp_group.all_gather_into_tensor(output, hidden_states)
    return output[:num_tokens]


def sp_own_rows(rows: torch.Tensor, spans, shard_rows: int):
    first = shard_rows * get_parallel().tp_group.rank_in_group
    lo, hi = (sum(max(0, min(stop, x) - a) for a, stop in spans) for x in (first, first + shard_rows))
    return slice(lo, hi), rows[lo:hi] - first
def sp_exit_rows(picked: torch.Tensor, own: slice, rows: torch.Tensor, num_tokens: int) -> torch.Tensor:
    block = picked.new_zeros((rows.numel(), picked.shape[1]))
    block[own] = picked
    output = picked.new_zeros((num_tokens, picked.shape[1]))
    if rows.numel():
        output[rows] = get_parallel().tp_group.all_reduce(block)
    return output
_sp_pull_state = None
def sp_pull(ins: list, outs: list, wide: bool = False) -> bool:
    global _sp_pull_state
    if _sp_pull_state is None:
        _sp_pull_state = _init_sp_pull()
    if not _sp_pull_state:
        return False
    ca, module = _sp_pull_state
    need = max(sum(t.nbytes for t in ins), sum(t.nbytes for t in outs))
    rs = ins[0].nbytes > outs[0].nbytes
    limit = ca.max_pull_size if wide or _sp_pull_limit is None else _sp_pull_limit
    if need > limit or (rs and ins[0].dtype != torch.bfloat16):
        return False
    pad = [ins[0].new_empty(0)]
    module.sp_collective(ca.obj, ins[0], outs[0], (ins + pad)[1], (outs + pad)[1], False)
    return True
def _init_sp_pull():
    from sglang.kernels.jit.utils import is_arch_support_pdl, load_jit, make_cpp_args
    from sglang.srt.distributed.device_communicators import custom_all_reduce_v2 as v2
    from sglang.srt.utils.cuda_vmm_utils import all_ranks_ok
    group = get_parallel().tp_group
    ca, module = group.ca_comm, None
    on = isinstance(ca, v2.CustomAllReduceV2)
    if not on or ca.disabled or not ca.pull_enabled:
        return False
    args = make_cpp_args(torch.bfloat16, ca.world_size, is_arch_support_pdl())
    try:
        module = load_jit("custom_all_reduce_sp", *args, cuda_files=["distributed/custom_all_reduce.cuh"],
                          cuda_wrappers=[("sp_collective", f"AllReduceKernel<{args}>::sp")])
    except Exception as e:
        logger.warning("SP pull off, using NCCL: %r", e)
    return all_ranks_ok(group.cpu_group, module is not None) and (ca, module)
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
        getattr(linear, "_sp_plain", False)
        or not (_HAS_TORCH_SYMM_MEM_FUSED or getattr(linear, "_sp_use_cutlass", False))
        or linear.bias is not None
    ):
        return False
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    if not isinstance(linear.quant_method, UnquantizedLinearMethod):
        return False
    return linear.weight.dtype in (torch.bfloat16, torch.float16)


class _CopyEngineGather:
    ws = None
    rs = None
_ce_gather = _CopyEngineGather()
_CE_GATHER_MIN_ROWS = 2048
def _init_copy_engine_gather(*, hidden_size: int, qkv_width: int, dtype: torch.dtype) -> None:
    from sglang.srt.layers.communication.sp_collective_gemm_workspace import (sp_collective_gemm_workspace,)
    from sglang.srt.runtime_context import get_schedule, max_prefill_buffer_tokens
    from sglang.srt.utils.cuda_vmm_utils import all_ranks_ok
    tp_group = get_parallel().tp_group
    max_tokens = max_prefill_buffer_tokens() or get_schedule().max_prefill_tokens
    if (dtype != torch.bfloat16 or tp_group.world_size not in (2, 4, 8) or not max_tokens):
        return
    rows = -(-max_tokens // tp_group.world_size)
    ws, error = None, None
    try:
        ws = sp_collective_gemm_workspace("ag", tp_group.device_group, rows, hidden_size,
            torch.empty(0, dtype=dtype, device=torch.cuda.current_device()))
    except Exception as e:
        error = e
    if not all_ranks_ok(tp_group.cpu_group, ws is not None):
        logger.warning("SP copy-engine all-gather disabled, using NCCL: %s",
            error or "workspace allocation failed on another TP rank")
        return
    logger.info("SP copy-engine all-gather: %d rows per rank, %.0f MiB", ws.capacity,
        (ws.storage.nbytes + ws.gathered.nbytes) / (1 << 20))
    ws.tail = ws.c1h0 = None
    ws.c1 = envs.SGLANG_MUSE_SPARK_C1H0.get() and tuple(torch.cuda.Stream() for _ in range(ws.world - 1))
    _ce_gather.ws, _ce_gather.rs = _fastest(ws, n=-(-qkv_width // 128) * 128)
def _fastest(ws, *, n: int):
    from contextlib import nullcontext
    tp_group = get_parallel().tp_group
    like = {"dtype": ws.storage.dtype, "device": ws.storage.device}
    gen = torch.Generator(ws.storage.device).manual_seed(0)
    x = torch.randn(ws.storage.shape, generator=gen, **like)
    weight = torch.randn((n, x.shape[1]), generator=gen, **like)
    serial = (ws.copy_stream,)
    concurrent = serial + tuple(torch.cuda.Stream() for _ in range(ws.world - 2))
    def nccl():
        pynccl = tp_group.pynccl_comm
        with pynccl.change_state(enable=True) if pynccl else nullcontext():
            gathered = sp_exit_gather(x, num_tokens=x.shape[0] * ws.world)
        torch.nn.functional.linear(gathered, weight)
    def copy_engine(streams):
        ws.copy_streams = streams
        _copy_engine_all_gather_matmul(x, weight)
    x_o = x.view(-1, x.shape[1] // ws.world)
    w_o = torch.randn((x.shape[1], x_o.shape[1]), generator=gen, **like)
    def nccl_rs():
        full = torch.nn.functional.linear(x_o, w_o)
        pynccl = tp_group.pynccl_comm
        with pynccl.change_state(enable=True) if pynccl else nullcontext():
            tp_group.reduce_scatter_tensor(torch.empty_like(x), full)
    options = {"NCCL": nccl, "serial copy-engine": lambda: copy_engine(serial),
        "concurrent copy-engine": lambda: copy_engine(concurrent), "NCCL RS": nccl_rs,
        "serial push": lambda: _copy_engine_matmul_rs(x_o, w_o, ws, serial),
        "concurrent push": lambda: _copy_engine_matmul_rs(x_o, w_o, ws, concurrent)}
    for fn in options.values():
        fn()
    times = torch.tensor([_median_ms(fn) for fn in options.values()])
    torch.distributed.all_reduce(times, torch.distributed.ReduceOp.MAX, group=tp_group.cpu_group)
    choice = list(options)[int(times[:3].argmin())]
    rs = int(times[3:].argmin())
    ws.copy_streams = concurrent if choice.startswith("concurrent") else serial
    del x, weight, x_o, w_o
    torch.cuda.empty_cache()
    logger.info("SP all-gather + matmul at %d rows per rank, n=%d (ms): %s; using %s", ws.capacity, n,
        ", ".join(f"{name} {t:.3f}" for name, t in zip(options, times.tolist())), f"{choice}, {list(options)[3 + rs]}")
    rs_path = (ws, (serial, concurrent)[rs - 1]) if rs else None
    return None if choice == "NCCL" else ws, rs_path
def _copy_engine_matmul_rs(x, weight, ws, copy_streams, reduce=True):
    from sglang.kernels.ops.communication.sp_collective_gemm import (matmul_reduce_scatter_cublas,)
    return matmul_reduce_scatter_cublas(x, weight, ws=ws, copy_streams=copy_streams, reduce=reduce)
def copy_engine_gather_begin(rows, row_nbytes, aux_row_nbytes, dtype):
    from sglang.kernels.ops.communication.sp_collective_gemm import CopyEngineGather
    ws, rs = _ce_gather.ws, _ce_gather.rs
    if not (ws and rs) or dtype != ws.storage.dtype or rows * (row_nbytes + aux_row_nbytes) > ws.storage.nbytes:
        return None
    return CopyEngineGather(ws, rows, row_nbytes, pull_streams=ws.copy_streams, push_streams=rs[1])
def _copy_engine_gather_eligible(linear, input_parallel, ws, rows, width) -> bool:
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    return (ws is not None and getattr(linear, "_sp_plain", False) and width == ws.storage.shape[1]
        and _CE_GATHER_MIN_ROWS <= rows * ws.world and rows <= ws.capacity and linear.bias is None
        and input_parallel.dtype == linear.weight.dtype == torch.bfloat16 and linear.weight.shape[0] % 128 == 0
        and linear.weight.is_contiguous() and isinstance(linear.quant_method, UnquantizedLinearMethod))
def _median_ms(fn, reps: int = 3) -> float:
    events = [[torch.cuda.Event(enable_timing=True) for _ in range(2)] for _ in range(reps)]
    fn()
    for start, end in events:
        start.record()
        fn()
        end.record()
    torch.cuda.synchronize()
    return sorted(start.elapsed_time(end) for start, end in events)[reps // 2]
def _copy_engine_all_gather_matmul(x: torch.Tensor, weight: torch.Tensor):
    from sglang.kernels.ops.communication.sp_collective_gemm import (all_gather_matmul,)
    from sglang.srt.layers.communication.sp_collective_gemm_workspace import (sp_collective_gemm_workspace,)
    return all_gather_matmul(x, weight, get_parallel().tp_group.device_group, workspace=sp_collective_gemm_workspace,
        backend="cublas")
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
    if _copy_engine_gather_eligible(linear, input_parallel, _ce_gather.ws, *input_parallel.shape):
        return _copy_engine_all_gather_matmul(input_parallel, linear.weight)[:num_tokens]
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
    ws, copy_streams = _ce_gather.rs or (None, None)
    n = linear.weight.shape[0]
    if _copy_engine_gather_eligible(linear, x, ws, padded // tp_size, n):
        unsummed = getattr(linear, "_sp_unsummed", False)
        return _copy_engine_matmul_rs(x, linear.weight, ws, copy_streams, not unsummed)
    state, nbytes = _sp_pull_state, padded * n * 2
    if state and bias is None and x.dim() == 2 and x.dtype == torch.bfloat16 and nbytes <= state[0].max_pull_size and hasattr(linear.quant_method, "apply_into"):
        full = linear.quant_method.apply_into(linear, x, state[0]._pull_local[:nbytes].view(x.dtype).view(padded, n))
    else:
        full = linear.quant_method.apply(linear, x, bias)
    output = full.new_empty((padded // tp_size, *full.shape[1:]))
    if not sp_pull([full], [output], wide=True):
        get_parallel().tp_group.reduce_scatter_tensor(output, full)
    return output
