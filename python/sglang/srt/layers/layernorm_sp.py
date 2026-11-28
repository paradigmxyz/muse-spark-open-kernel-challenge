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
from sglang.srt.utils.common import ceil_div, temp_set_env
logger = logging.getLogger(__name__)

# Architectures whose decoder layers route attention/MLP through
# layer boundaries with the standard participant linears, and for which SP
# has been validated. Other models reject --enable-layernorm-sp at construction.
# The mechanism is generic; extend the allowlist as families are validated.
MUSE_SP_ARCHITECTURES = frozenset({"MuseSparkForConditionalGeneration"})
SP_SUPPORTED_ARCHITECTURES = MUSE_SP_ARCHITECTURES | frozenset({"Qwen3ForCausalLM"})


def is_muse_spark_architecture(architecture: Optional[str]) -> bool:
    return architecture in MUSE_SP_ARCHITECTURES

def _tp_group_or_none():
	try: return get_parallel().tp_group
	except RuntimeError: return None

def initialize_layernorm_sp(*, model_config) -> None:
    """Materialize ``flags.sp.enabled``; runs once per worker after distributed
    setup, alongside ``initialize_dp_attention``."""
    architectures = model_config.hf_config.architectures
    get_flags().sp.enabled = bool(
        get_parallel().enable_layernorm_sp
        and architectures
        and architectures[0] in SP_SUPPORTED_ARCHITECTURES
    )
    global _sp_comm
    _sp_comm = None
    if get_flags().sp.enabled:
        _reserve_fused_matmul_workspace(model_config)
        _init_sp_comm(model_config)
def reserve_after_kv_pool(*, model_config):
	if get_flags().sp.enabled and is_muse_spark_architecture(model_config.hf_config.architectures[0]):
		from sglang.srt.layers.muse_spark import muse_spark_sp_dispatch
		muse_spark_sp_dispatch.reserve(model_config)
def _reserve_fused_matmul_workspace(model_config):
	global _HAS_TORCH_SYMM_MEM_FUSED, _symm_mem_refused, _ce_ag
	tp_group = _tp_group_or_none()
	architecture = model_config.hf_config.architectures[0]
	if (not _HAS_TORCH_SYMM_MEM_FUSED or tp_group is None or tp_group.world_size == 1 or not torch.cuda.is_available() or (is_muse_spark_architecture(architecture) and torch.cuda.get_device_capability()[0] == 10)): return
	from torch.distributed._symmetric_memory import get_symm_mem_workspace
	from sglang.srt.runtime_context import max_prefill_buffer_tokens
	tokens = max_prefill_buffer_tokens()
	if tokens <= 0: return
	rows = ceil_align(ceil_div(tokens, tp_group.world_size), _FUSED_RS_ROW_BUCKET)
	itemsize = model_config.dtype.itemsize
	size = 2 * rows * model_config.hf_text_config.hidden_size * itemsize
	try:
		with temp_set_env(TORCH_SYMM_MEM_DISABLE_MULTICAST="1"):
			_symm_mem_allocatable_on_every_rank(tp_group, size)
			ws = get_symm_mem_workspace(tp_group.device_group.group_name, min_size=size)
		if is_muse_spark_architecture(architecture) and tp_group.world_size >= 4: _ce_ag = (ws, size, torch.cuda.Stream())
	except Exception as err:
		_HAS_TORCH_SYMM_MEM_FUSED, _symm_mem_refused = False, True
		logger.warning("SP prefill: symmetric memory unavailable (%s); NCCL collectives kept", err)
		return
def _symm_mem_allocatable_on_every_rank(tp_group, size):
	from torch.distributed import _symmetric_memory as symm_mem
	err = None
	try: symm_mem.empty(size, dtype=torch.uint8, device=torch.device("cuda", torch.cuda.current_device()))
	except Exception as e: err = e
	ok = torch.tensor([err is None], dtype=torch.int32)
	torch.distributed.all_reduce(ok, op=torch.distributed.ReduceOp.MIN, group=tp_group.cpu_group)
	if err is not None: raise err
	if not ok.item(): raise RuntimeError("refused on another rank of the TP group")
_sp_comm = None
def _init_sp_comm(model_config):
	global _sp_comm
	tp_group = _tp_group_or_none()
	if (get_flags().sp.enabled and not envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get() and is_muse_spark_architecture(model_config.hf_config.architectures[0]) and tp_group is not None and tp_group.pynccl_comm is not None and tp_group.pynccl_comm.available): _sp_comm = tp_group.pynccl_comm
_symm_mem_refused = False
_ce_ag, _ce_calls = None, 0
def symm_mem_refused():
	return _symm_mem_refused


def layernorm_sp_enabled() -> bool:
    return get_flags().sp.enabled


def runs_sp(forward_mode, num_tokens=None):
    """Whether this forward runs SP: an enabled model, prefill only, and (when the
    caller passes the forward's token count) at least ``flags.sp.min_tokens`` tokens.

    Code outside the CUDA-graph-captured region must use this and not
    ``get_forward().sp_active``: Python writes made inside that region do not
    re-execute on graph replay, so the flag is stale there.
    """
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    if not (layernorm_sp_enabled() and forward_mode == ForwardMode.EXTEND): return False
    return num_tokens is None or num_tokens >= get_flags().sp.min_tokens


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
    _all_gather(output, hidden_states)
    return output[:num_tokens]
def _all_gather(output, input_):
	if _sp_comm is not None:
		with _sp_comm.change_state(enable=True): _sp_comm.all_gather(output, input_)
	else: get_parallel().tp_group.all_gather_into_tensor(output, input_)
def exit_gather_rows(hidden_states, rows):
	get_forward().set("sp_active", False)
	tp_group = get_parallel().tp_group
	tp_size = tp_group.world_size
	if tp_size == 1 or rows.numel() == 0: return hidden_states[rows]
	shard_rows, num_rows = hidden_states.shape[0], rows.numel()
	if num_rows >= shard_rows:
		output = hidden_states.new_empty((tp_size * shard_rows, *hidden_states.shape[1:]))
		_all_gather(output, hidden_states)
		return output.index_select(0, rows)
	local = (rows - tp_group.rank_in_group * shard_rows).clamp_(0, shard_rows - 1)
	picked = hidden_states.index_select(0, local)
	output = picked.new_empty((tp_size * num_rows, *picked.shape[1:]))
	_all_gather(output, picked)
	owner = torch.div(rows, shard_rows, rounding_mode="floor")
	picks = owner.mul_(num_rows).add_(torch.arange(num_rows, device=rows.device, dtype=owner.dtype))
	return output.index_select(0, picks)
def sp_exit_gather_many(shards, num_tokens):
	if _sp_comm is None: return tuple(sp_exit_gather(shard, num_tokens=num_tokens) for shard in shards)
	tp_size = get_parallel().tp_group.world_size
	shards = [shard.contiguous() for shard in shards]
	outputs = []
	with _sp_comm.change_state(enable=True):
		_sp_comm.group_start()
		for shard in shards:
			output = shard.new_empty((shard.shape[0] * tp_size, *shard.shape[1:]))
			_sp_comm.all_gather(output, shard)
			outputs.append(output[:num_tokens])
		_sp_comm.group_end()
	return tuple(outputs)
def sp_reduce_scatter(partial):
	tp_group = get_parallel().tp_group
	tp_size = tp_group.world_size
	num_tokens = partial.shape[0]
	padded = ceil_align(num_tokens, tp_size)
	if tp_size == 1: return partial
	if padded != num_tokens: partial = torch.nn.functional.pad(partial, (0, 0, 0, padded - num_tokens))
	out = partial.new_empty((padded // tp_size, *partial.shape[1:]))
	_reduce_scatter(out, partial.contiguous())
	return out
def _reduce_scatter(output, input_):
	if _sp_comm is not None:
		with _sp_comm.change_state(enable=True): _sp_comm.reduce_scatter(output, input_)
	else: get_parallel().tp_group.reduce_scatter_tensor(output, input_)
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
    path. Both require an unquantized, bias-free bf16/fp16 linear and at least the
    linear's ``_sp_fused_min_tokens``. The decision depends only on layer properties
    and the forward's token count, so it is identical across TP ranks.
    """
    if (
        not (_HAS_TORCH_SYMM_MEM_FUSED or getattr(linear, "_sp_use_cutlass", False))
        or linear.bias is not None
        or sp_num_tokens() < getattr(linear, "_sp_fused_min_tokens", 0)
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
            return_A=input_parallel.shape[0] * get_parallel().tp_group.world_size <= 2048,
        )
        return mm_outputs[0][:num_tokens]
    x, w, floor = input_parallel.contiguous(), linear.weight, 4096
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    if (_ce_ag and 0 < floor <= num_tokens and bias is None and x.dtype == w.dtype == torch.bfloat16 and 2 * x.nbytes <= _ce_ag[1] and not torch.cuda.is_current_stream_capturing() and isinstance(linear.quant_method, UnquantizedLinearMethod)):
        return _ag_matmul_parts(x, w)[:num_tokens]
    gathered = sp_exit_gather(x, num_tokens=num_tokens)
    return linear.quant_method.apply(linear, gathered, bias)

def _ag_matmul_parts(x, w):
	global _ce_calls
	(ws, size, stream), tp = _ce_ag, get_parallel().tp_group
	n, r, (s, k) = tp.world_size, tp.rank_in_group, x.shape
	_ce_calls += 1
	off = (_ce_calls & 1) * (size // 2 // x.element_size())
	ws.get_buffer(r, x.shape, x.dtype, off).copy_(x)
	ws.barrier(channel=0, timeout_ms=10_000)
	main = torch.cuda.current_stream()
	stream.wait_stream(main)
	m = min(4, n - 1)
	out, g, parts, events = x.new_empty((s * n, w.shape[0])), x.new_empty((s * n, k)), [], []
	with torch.cuda.stream(stream):
		for i in range(m):
			j0, j1 = 1 + -(-(n - 1) * i // m), 1 + -(-(n - 1) * (i + 1) // m)
			for p in ((r + j) % n for j in range(j0, j1)): g[p * s : (p + 1) * s].copy_(ws.get_buffer(p, x.shape, x.dtype, off))
			parts.append((j0, j1))
			events.append(torch.cuda.Event())
			events[-1].record()
	torch.mm(x, w.t(), out=out[r * s : (r + 1) * s])
	for event, (j0, j1) in zip(events, parts):
		main.wait_event(event)
		a, b = (r + j0) % n, (r + j1 - 1) % n + 1
		for lo, hi in ((a, b),) if a < b else ((a, n), (0, b)): torch.mm(g[lo * s : hi * s], w.t(), out=out[lo * s : hi * s])
	return out
_FUSED_RS_ROW_BUCKET = 256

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
        rows = padded // tp_size
        bucket = ceil_align(rows, _FUSED_RS_ROW_BUCKET)
        if bucket != rows:
            x = torch.nn.functional.pad(x.view(tp_size, rows, x.shape[1]), (0, 0, 0, bucket - rows)).view(tp_size * bucket, x.shape[1])
        output = torch.ops.symm_mem.fused_matmul_reduce_scatter(
            x,
            linear.weight.t(),
            "sum",
            scatter_dim=0,
            group_name=group_name,
        )
        return output[:rows]
    full = linear.quant_method.apply(linear, x, bias)
    output = full.new_empty((padded // tp_size, *full.shape[1:]))
    _reduce_scatter(output, full)
    return output
