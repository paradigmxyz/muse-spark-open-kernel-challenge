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
import ctypes
import logging
import weakref
from typing import Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import (
    get_flags,
    get_forward,
    get_parallel,
    get_schedule, get_stream,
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
    if get_flags().sp.min_tokens or get_flags().sp.nccl_collectives:
        configure_sp_prefill(min_tokens=0, nccl_collectives=False)


def layernorm_sp_enabled() -> bool:
    return get_flags().sp.enabled


def runs_sp(forward_mode, num_tokens=None):
    """Whether this forward runs SP: an enabled model, prefill only.

    Code outside the CUDA-graph-captured region must use this and not
    ``get_forward().sp_active``: Python writes made inside that region do not
    re-execute on graph replay, so the flag is stale there.
    """
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    return (layernorm_sp_enabled() and forward_mode == ForwardMode.EXTEND and (num_tokens is None or num_tokens >= get_flags().sp.min_tokens))


def configure_sp_prefill(*, min_tokens, nccl_collectives):
    flags = get_flags().sp
    flags.min_tokens = min_tokens
    flags.nccl_collectives = nccl_collectives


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


def _sp_nccl():
    return (get_flags().sp.nccl_collectives and not envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get())


def _ca_takes(comm, x):
    return comm is not None and not comm.disabled and comm.should_custom_ar(x)


CUSTOM_AR_HALVES_MAX_ROWS = 2048


def custom_ar_takes_halves(group, rows, width):
    if group.world_size == 1:
        return True
    half = torch.empty((rows - rows // 2, width), dtype=torch.bfloat16, device="meta")
    return _ca_takes(group.ca_comm, half)


def all_reduce_halves(group, full):
    comm = group.ca_comm
    halves = full.tensor_split(2)
    if not all(_ca_takes(comm, half) for half in halves) or comm.should_custom_ar(full):
        return None
    return [group.all_reduce(half) for half in halves]


def copy_rows(parts, start, dest):
    stop, base = start + dest.shape[0], 0
    for part in parts:
        lo, hi = max(start, base), min(stop, base + part.shape[0])
        if lo < hi:
            src, dst = part[lo - base : hi - base], dest[lo - start : hi - start]
            if src.data_ptr() != dst.data_ptr():
                dst.copy_(src)
        base += part.shape[0]


def sp_sums_in_halves(rows):
    return (get_flags().muse_spark_sm90 and _sp_nccl() and rows <= CUSTOM_AR_HALVES_MAX_ROWS)


def sp_reduce_scatter(full):
    tp_group = get_parallel().tp_group
    tp_size = tp_group.world_size
    num_tokens = full.shape[0]
    padded = ceil_align(num_tokens, tp_size)
    if padded != num_tokens:
        full = torch.nn.functional.pad(full, (0, 0, 0, padded - num_tokens))
    output = full.new_empty((padded // tp_size, *full.shape[1:]))
    _sp_sum_scatter(output, full.contiguous())
    return output


def _sp_sum_scatter(output, full):
    tp_group = get_parallel().tp_group
    if _sp_nccl() and _ca_takes(tp_group.ca_comm, full):
        if _sp_mc_reduce_scatter(output, full):
            return
        reduced = tp_group.all_reduce(full)
        rows = output.shape[0]
        output.copy_(reduced.narrow(0, tp_group.rank_in_group * rows, rows))
    elif (sp_sums_in_halves(full.shape[0]) and (sums := all_reduce_halves(tp_group, full)) is not None):
        copy_rows(sums, tp_group.rank_in_group * output.shape[0], output)
    else:
        tp_group.reduce_scatter_tensor(output, full)


_SP_MC_MAX_ROWS = 2048


def _sp_mc_plane(nbytes):
    if not (_sp_nccl() and not torch.compiler.is_compiling()):
        return None
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (CustomAllReduceV2,)

    ca_comm = get_parallel().tp_group.ca_comm
    if (
        not isinstance(ca_comm, CustomAllReduceV2)
        or ca_comm.disabled
        or not ca_comm.pull_enabled
        or not ca_comm.has_multicast
        or ca_comm.config.num_mc_blocks is None
        or ca_comm.override_algo is not None
        or not 0 < nbytes <= ca_comm.max_pull_size
        or nbytes % 16
    ):
        return None
    offset = 2 * ca_comm.world_size * ca_comm.max_push_size
    buffer = ca_comm._symm_tensor[offset : offset + ca_comm.max_pull_size]
    return ca_comm, buffer, ca_comm._push_multicast_ptr + offset


def _sp_mc_reduce_scatter(output, full):
    tp_group = get_parallel().tp_group
    plane = _sp_mc_plane(full.numel() * full.element_size())
    if (
        plane is None
        or full.dim() != 2
        or not full.is_contiguous()
        or full.shape[0] > _SP_MC_MAX_ROWS
        or full.shape[1] * full.element_size() % 16
        or full.dtype not in (torch.bfloat16, torch.float16)
        or tp_group._can_use_flashinfer_allreduce(full)
        or tp_group._resolve_outplace_all_reduce_method(full) != "ca"
    ):
        return False
    ca_comm, buffer, mc_ptr = plane
    nbytes = full.numel() * full.element_size()
    config = ca_comm._pick_config(nbytes, ca_comm._can_use_graph())
    if config is None or not (config.algo.algo_name == "2shot_pull" and config.use_multicast):
        return False
    from sglang.kernels.ops.communication import nvlink_comm

    staged = buffer[:nbytes].view(full.dtype).view(full.shape)
    staged.copy_(full)
    nvlink_comm.reduce_scatter_pull(ca_comm.obj, staged, output, in_mc_ptr=mc_ptr, num_blocks_hint=0)
    return True


def sp_mc_prepare():
    if (layernorm_sp_enabled() and get_parallel().tp_group.world_size > 1 and get_flags().sp.min_tokens <= _SP_MC_MAX_ROWS and _sp_mc_plane(16) is not None):
        from sglang.kernels.ops.communication import nvlink_comm

        nvlink_comm._jit_pull_module(torch.bfloat16, 4)


def sp_mc_gather(shard, num_tokens, keep=None):
    tp_size = get_parallel().tp_group.world_size
    rows = shard.shape[0] * tp_size
    row_bytes = shard.shape[1] * shard.element_size() if shard.dim() == 2 else 0
    plane = (_sp_mc_plane(rows * row_bytes) if 1 < tp_size and rows <= _SP_MC_MAX_ROWS and row_bytes % 16 == 0 else None)
    if plane is None or not shard.is_contiguous() or shard.data_ptr() % 16:
        return None
    ca_comm, buffer, mc_ptr = plane
    offset = 0
    if keep is not None:
        start = keep.data_ptr() - buffer.data_ptr()
        if 0 <= start < buffer.numel():
            offset = ceil_align(start + keep.numel() * keep.element_size(), 1024)
    nbytes = rows * row_bytes
    if offset + nbytes > buffer.numel():
        return None
    from sglang.kernels.ops.communication import nvlink_comm

    out = buffer[offset : offset + nbytes].view(torch.bfloat16).view(rows, -1)
    nvlink_comm.all_gather_pull(ca_comm.obj, shard.view(torch.bfloat16), out, out_mc_ptr=mc_ptr + offset, num_blocks_hint=0)
    return out.view(shard.dtype)[:num_tokens]


def sp_gather(shard, num_tokens, keep=None):
    gathered = sp_mc_gather(shard, num_tokens, keep)
    return sp_exit_gather(shard, num_tokens) if gathered is None else gathered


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
    if get_flags().sp.nccl_collectives:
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


_SP_PIECES = 2
_SP_PIECE_MIN_ROWS = 16384
_SP_PIECE_LINEARS = weakref.WeakSet()


def use_sp_pieces(linears):
    for linear in linears:
        _SP_PIECE_LINEARS.add(linear)
        get_stream("sp_pieces")


def _sp_pieces_eligible(linear, x, bias, num_tokens):
    if (
        linear not in _SP_PIECE_LINEARS
        or not _sp_nccl()
        or get_parallel().tp_group.world_size != 8
        or num_tokens < _SP_PIECE_MIN_ROWS
        or num_tokens % (8 * _SP_PIECES)
        or bias is not None
        or linear.bias is not None
        or x.dtype != torch.bfloat16
        or linear.weight.dtype != torch.bfloat16
    ):
        return False
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    return isinstance(linear.quant_method, UnquantizedLinearMethod)


@contextlib.contextmanager
def _fp32_sums():
    matmul = torch.backends.cuda.matmul
    reduced = (matmul.allow_bf16_reduced_precision_reduction, matmul.allow_bf16_reduced_precision_reduction_split_k)
    matmul.allow_bf16_reduced_precision_reduction = (False, reduced[1])
    try:
        yield
    finally:
        matmul.allow_bf16_reduced_precision_reduction = reduced


def _sp_piece_gemm(linear, x):
    # FP32 partial sums and one rounding to BF16 at any row count: a tuned plan
    # by construction, the stock GEMM with reduced-precision reductions off.
    from sglang.srt.layers.quantization import unquant

    plan = unquant._hopper_bf16_cublaslt
    if plan is not None and (output := plan(x, linear.weight)) is not None:
        return output
    with _fp32_sums():
        return linear.quant_method.apply(linear, x, None)


def _sp_piece_matmul(linear, x):
    group = get_parallel().tp_group
    n = group.world_size
    x = x.contiguous()
    t = x.shape[0] // n
    w = t // _SP_PIECES
    width = linear.weight.shape[0]
    main = torch.cuda.current_stream()
    side = get_stream("sp_pieces")
    rows = x.view(n, t, x.shape[1])
    output = x.new_empty((t, width))
    touched = [output]
    for p in range(_SP_PIECES):
        piece = torch.cat([rows[r, p * w : (p + 1) * w] for r in range(n)])
        touched.append(_sp_piece_gemm(linear, piece))
        side.wait_stream(main)
        with torch.cuda.stream(side):
            group.reduce_scatter_tensor(output[p * w : (p + 1) * w], touched[-1])
    main.wait_stream(side)
    return output


_SP_HELD_MIN_ROWS = 2049
_SP_A2A_WARM_BYTES = 4 << 20


def sp_weight_source(linear):
    return getattr(linear, "_sp_weight_source", None)


class _SpHeldWeight:
    def __init__(self, weight, group_rows, quant_method=None):
        self.weight, self.group_rows, self.quant_method = (weight, group_rows, quant_method)
        self.kind = "group-held" if group_rows else "held"


def hold_sp_weights(linears, group_rows=0):
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    kind, g = ("group-held", group_rows) if group_rows else ("held", 1)
    linears = [x for x in linears if getattr(sp_weight_source(x), "kind", kind) == kind]
    if not (linears and layernorm_sp_enabled() and _sp_nccl()):
        return 0
    group = get_parallel().tp_group
    tp, me = group.world_size, group.rank_in_group
    if not (
        0 < g < tp
        and tp % g == 0
        and getattr(group, "pynccl_comm", None) is not None
        and getattr(group.pynccl_comm, "available", False)
        and all(
            getattr(x.tp_group, "world_size", 1) == tp
            and x.bias is None
            and x.weight.dtype == torch.bfloat16
            and isinstance(x.quant_method, UnquantizedLinearMethod)
            for x in linears
        )
    ):
        return 0

    def bank(linear):
        n, k = linear.weight.shape
        shape, held = (((tp // g, n, k) if group_rows else (n, tp * k)), sp_weight_source(linear))
        if held is None or held.weight.shape != shape or held.group_rows != group_rows:
            held = _SpHeldWeight(linear.weight.new_empty(shape), group_rows, linear.quant_method)
        return held

    vote = torch.ones(1)
    try:
        banks = [bank(linear) for linear in linears]
        gather = linears[0].weight.new_empty((tp * max(x.weight.numel() for x in linears),))
    except torch.cuda.OutOfMemoryError:
        vote.zero_()
    torch.distributed.all_reduce(vote, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group)
    if not vote.item():
        banks = gather = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.warning("SP weights not held (G %d): out of memory on a TP rank; %d layers keep the stock path", group_rows, len(linears))
        return 0
    cls, own = me % g, me // g
    for linear, held in zip(linears, banks):
        weight = linear.weight.contiguous()
        n, k = weight.shape
        parts = gather[: tp * n * k].view(tp, n, k)
        group.all_gather_into_tensor(parts.view(tp * n, k), weight)
        (held.weight if group_rows else held.weight.view(n, tp, k).transpose(0, 1)).copy_(parts[cls::g])
        if group_rows:
            linear.weight.data = held.weight[own]
        linear._sp_weight_source = held
        linear._derived_weight_cache_error = linear._weight_update_session_error = (
            "Online weight updates are not supported while SP holds weight banks built at load "
            "(layernorm_sp.hold_sp_weights)."
        )
    del parts, gather, weight
    warm = {}
    for held in banks if group_rows else []:
        warm.setdefault(held.weight.shape[1:], held)
    for held in warm.values():
        _sp_held_qkv_matmul(held, held.weight.new_zeros((_SP_HELD_QKV_WARM_ROWS, held.weight.shape[2])), _SP_HELD_QKV_WARM_ROWS * tp)
    if not group_rows:
        probe = banks[0].weight.new_zeros(tp * _SP_A2A_WARM_BYTES // banks[0].weight.element_size())
        _sp_all_to_all(group, torch.empty_like(probe), probe)
        del probe
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    return len(linears)


def _sp_all_to_all(group, output, input_):
    with group.pynccl_comm.change_state(enable=True):
        group.all_to_all_single(output, input_)


def _sp_row_owner_matmul(full, x, tp_size, ce=None):
    x = x.contiguous()
    t, k = x.shape[0] // tp_size, x.shape[1]
    ce = _sp_o_proj_ce["engine"] if ce is None else ce
    if ce is not None and ce.fits(tp_size * t * k, 0, x.element_size()):
        received = _sp_all_to_all_ce(ce, x, t)
    else:
        ce, received = None, torch.empty_like(x)
        _sp_all_to_all(get_parallel().tp_group, received.view(-1), x.view(-1))
    rows = received.view(tp_size, t, k).transpose(0, 1).reshape(t, tp_size * k)
    out = _sp_piece_gemm(full, rows)
    if ce is not None:
        torch.cuda.current_stream().wait_stream(get_stream("sp_held_ce"))
    return out


_sp_o_proj_ce = {"engine": None}


def use_sp_o_proj_ce(linears):
    ce = _sp_held_ce["engine"]
    fulls = [s for s in map(sp_weight_source, linears) if getattr(s, "kind", None) == "held"]
    group, chunk = get_parallel().tp_group, get_schedule().chunked_prefill_size or 0
    if not (ce is not None and fulls and chunk > 0):
        return False
    tp, w = group.world_size, fulls[0].weight
    t = -(-chunk // tp)
    shapes = list({s.weight.shape: s for s in fulls}.values())
    if not (
        all(ce.fits(tp * t * (s.weight.shape[1] // tp), 0, w.element_size()) for s in shapes)
        and _ce_start_check(
            "o_proj all-to-all stays", group, [(tp * t, s.weight.shape[1] // tp) for s in shapes], w, lambda i, x: _sp_row_owner_matmul(shapes[i], x, tp),
            lambda i, x: _sp_row_owner_matmul(shapes[i], x, tp, ce),
        )
    ):
        return False
    _sp_o_proj_ce["engine"] = ce
    return True


def _ce_give(ce, a, peers, at, src):
    side = get_stream("sp_held_ce")
    side.wait_stream(torch.cuda.current_stream())
    ce.wait(side, _HELD_CE_FREE, a, peers)
    for p in peers:
        ce.push(side, p, a, at, src(p) if callable(src) else src)
    ce.signal(side, _HELD_CE_DONE, a, peers)


def _sp_all_to_all_ce(ce, x, t):
    tp, me, k, size = ce.tp, ce.me, x.shape[1], x.element_size()
    peers = [(me + j) % tp for j in range(1, tp)]
    main = torch.cuda.current_stream()
    received = ce.view(0, x.dtype, tp * t, k)
    ce.signal(main, _HELD_CE_FREE, 0, peers)
    _ce_give(ce, 0, peers, me * t * k * size, lambda p: x[p * t : (p + 1) * t])
    received[me * t : (me + 1) * t].copy_(x[me * t : (me + 1) * t])
    ce.wait(main, _HELD_CE_DONE, 0, peers)
    return received


_SP_HELD_QKV_WARM_ROWS = 2048


def _sp_held_qkv_gemm(rows, held, own=None, dest=None, push=None, split=None):
    blocks, n, _ = held.weight.shape
    start = (0 if own is None else own) + (push is not None)
    cols = rows.new_empty((blocks, rows.shape[0], n))
    outs = [dest if i == own and dest is not None else cols[i] for i in range(blocks)]
    order, spans = [(start + s) % blocks for s in range(blocks)], [(0, rows.shape[0])]
    with _fp32_sums():
        if split is not None:
            x, m, landed = split
            lo, hi = m * x.shape[0], (m + 1) * x.shape[0]
            for i in order:
                torch.mm(x, held.weight[i].t(), out=outs[i][lo:hi])
            landed()
            spans = [(0, lo), (hi, rows.shape[0])]
        for i in order:
            for lo, hi in spans:
                if lo < hi:
                    torch.mm(rows[lo:hi], held.weight[i].t(), out=outs[i][lo:hi])
            if push is not None and i != own:
                push(i, cols[i])
    return cols


def _sp_held_qkv_matmul(held, x, num_tokens):
    group = get_parallel().tp_group
    comm = group.pynccl_comm
    tp, rank, g = group.world_size, group.rank_in_group, held.group_rows
    x = x.contiguous()
    t = x.shape[0]
    ce = _sp_held_ce["engine"]
    if ce is not None and ce.fits(g * t * x.shape[1], tp * t * held.weight.shape[1], x.element_size()):
        return _sp_held_qkv_ce(ce, held, x, num_tokens)
    first = rank - rank % g
    with comm.change_state(enable=True):
        if g > 1:
            rows = x.new_empty((g * t, x.shape[1]))
            rows[(rank - first) * t : (rank - first + 1) * t].copy_(x)
            comm.group_start()
            for peer in range(first, first + g):
                if peer != rank:
                    comm.send(x, peer)
                    comm.recv(rows[(peer - first) * t : (peer - first + 1) * t], peer)
            comm.group_end()
        else:
            rows = x
        own = rank // g
        out = x.new_empty((tp * t, held.weight.shape[1]))
        send = _sp_held_qkv_gemm(rows, held, own, out[own * g * t : (own + 1) * g * t])
        comm.group_start()
        for i in range(tp // g):
            if i != own:
                peer = rank % g + i * g
                comm.send(send[i], peer)
                comm.recv(out[i * g * t : (i + 1) * g * t], peer)
        comm.group_end()
    return out[:num_tokens]


# FREE[a, s] on r's page: s's arena a is free for r (s's compute stream, at its call's start);
# DONE[a, s] on r's page: s's rows have landed in r's arena a. A pass over the arenas: NCCL.
_HELD_CE_FREE, _HELD_CE_DONE = 0, 1
_sp_held_ce = {"engine": None}


class _CudaBytes:
    def __init__(self, ptr, nbytes):
        self.__cuda_array_interface__ = {"shape": (nbytes,), "typestr": "|u1", "data": (ptr, False), "version": 2, "strides": None}


class _HeldCopyEngineRefused(RuntimeError):
    pass


class _HeldCopyEngine:
    def __init__(self, group, rows_bytes, out_bytes):
        from sglang.srt.distributed.device_communicators.cuda_wrapper import (CudaRTLibrary,)

        tp, me, cpu, a = group.world_size, group.rank_in_group, group.cpu_group, 1 << 16
        self.tp, self.me, self.size = tp, me, (rows_bytes, out_bytes)
        self.off = (0, ceil_align(rows_bytes, a))
        self.flags = self.off[1] + ceil_align(out_bytes, a)
        self.bytes = self.flags + a
        self.base, mine, ok, self.split = [0] * tp, None, True, False
        try:
            self._lib = lib = CudaRTLibrary()
            drv, vp, ci = ctypes.CDLL("libcuda.so.1"), ctypes.c_void_p, ctypes.c_int
            self._copy, self._write, self._wait = (lib.lib.cudaMemcpyAsync, drv.cuStreamWriteValue32_v2, drv.cuStreamWaitValue32_v2)
            self._copy.argtypes, self._copy.restype = ([vp, vp, ctypes.c_size_t, ci, vp], ci)
            self._close = lib.lib.cudaIpcCloseMemHandle
            self._close.argtypes, self._close.restype = [vp], ci
            for fn in (self._write, self._wait):
                fn.argtypes, fn.restype = ([vp, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint], ci)
            ptr = lib.cudaMalloc(self.bytes)
            self.base[me] = ptr.value
            lib.cudaMemset(ctypes.c_void_p(ptr.value + self.flags), 0, a)
            torch.cuda.synchronize()
            probe = torch.cuda.Stream()
            for fn, value in ((self._write, 1), (self._wait, 1), (self._write, 0)):
                self._op(fn, probe, ptr.value + self.bytes - 4, value)
            probe.synchronize()
            mine = lib.cudaIpcGetMemHandle(ptr)
        except Exception as e:
            logger.warning("SP copy engines, rank %d: %s", me, e)
        every = [None] * tp
        torch.distributed.all_gather_object(every, mine, group=cpu)
        if not all(every):
            if self.base[me]:
                lib.cudaFree(ctypes.c_void_p(self.base[me]))
            raise _HeldCopyEngineRefused("a TP rank could not allocate or probe its arenas")
        try:
            for s, handle in enumerate(every):
                if s != me:
                    self.base[s] = lib.cudaIpcOpenMemHandle(handle).value
            self.arena = torch.as_tensor(_CudaBytes(self.base[me], self.bytes), device=torch.cuda.current_device())
        except Exception as e:
            ok = False
            logger.warning("SP copy engines, rank %d: %s", me, e)
        torch.distributed.all_gather_object(every, ok, group=cpu)
        if not all(every):
            self.release(cpu)
            raise _HeldCopyEngineRefused("a TP rank could not map its peers' arenas")

    def release(self, cpu):
        torch.cuda.synchronize()
        for s, ptr in enumerate(self.base):
            if s != self.me and ptr:
                self._lib.CUDART_CHECK(self._close(ctypes.c_void_p(ptr)))
        torch.distributed.barrier(group=cpu)
        self._lib.cudaFree(ctypes.c_void_p(self.base[self.me]))
        self.base = [0] * self.tp

    def _op(self, fn, stream, addr, value):
        if fn(stream.cuda_stream, addr, value, int(fn is self._wait)):
            raise RuntimeError("SP copy engines: stream memory operation failed")

    def fits(self, rows, out, size):
        return rows * size <= self.size[0] and out * size <= self.size[1]

    def view(self, a, dtype, rows, cols):
        return (self.arena[self.off[a] : self.off[a] + rows * cols * dtype.itemsize] .view(dtype) .view(rows, cols))

    def _word(self, rank, kind, a, writer):
        return self.base[rank] + self.flags + ((a * 2 + kind) * self.tp + writer) * 4

    def signal(self, stream, kind, a, peers):
        for p in peers:
            self._op(self._write, stream, self._word(p, kind, a, self.me), 1)

    def wait(self, stream, kind, a, peers):
        for p in peers:
            self._op(self._wait, stream, self._word(self.me, kind, a, p), 1)
            self._op(self._write, stream, self._word(self.me, kind, a, p), 0)

    def push(self, stream, peer, a, at, src):
        n = src.numel() * src.element_size()
        if self._copy(self.base[peer] + self.off[a] + at, src.data_ptr(), n, 3, stream.cuda_stream):
            raise RuntimeError("SP copy engines: cudaMemcpyAsync failed")


def _ce_start_check(name, group, shapes, like, nccl, ce):
    get_stream("sp_held_ce")
    same, gen = (torch.ones(1), torch.Generator(device=like.device).manual_seed(group.rank_in_group))
    for i, s in enumerate(shapes):
        x = torch.randn(s, generator=gen, device=like.device, dtype=like.dtype)
        same *= torch.equal(nccl(i, x).view(torch.uint8), ce(i, x).view(torch.uint8))
    torch.distributed.all_reduce(same, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group)
    x = None
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    if not same.item():
        logger.warning("SP %s on NCCL: the copy-engine start check differs on a TP rank", name)
        return False
    return True


def use_sp_held_ce(linears):
    helds = [s for s in map(sp_weight_source, linears) if getattr(s, "kind", None) == "group-held"]
    group, chunk = get_parallel().tp_group, get_schedule().chunked_prefill_size or 0
    if not (helds and chunk > 0 and group.world_size > 1 and torch.cuda.is_available()):
        return 0
    tp, w = group.world_size, helds[0].weight
    t = -(-chunk // tp)
    try:
        ce = _HeldCopyEngine(
            group, max(h.group_rows * h.weight.shape[2] for h in helds) * t * w.element_size(),
            max(h.weight.shape[1] for h in helds) * tp * t * w.element_size(),
        )
    except _HeldCopyEngineRefused as e:
        logger.warning("SP q/k/v/gate exchanges stay on NCCL: %s", e)
        return 0
    shapes = list({(h.weight.shape, h.group_rows): h for h in helds}.values())
    if not _ce_start_check(
        "q/k/v/gate exchanges stay", group, [(t, h.weight.shape[2]) for h in shapes], w, lambda i, x: _sp_held_qkv_matmul(shapes[i], x, t * tp),
        lambda i, x: _sp_held_qkv_ce(ce, shapes[i], x, t * tp),
    ):
        ce.release(group.cpu_group)
        return 0
    _sp_held_ce["engine"], ce.split = ce, True
    return ce.bytes


def _sp_held_qkv_ce(ce, held, x, num_tokens):
    tp, rank, g = ce.tp, ce.me, held.group_rows
    (t, k), n, size = x.shape, held.weight.shape[1], x.element_size()
    first, own = rank - rank % g, rank // g
    mates = [first + (rank - first + j) % g for j in range(1, g)]
    peers = [rank % g + i * g for i in range(tp // g) if i != own]
    main, side = torch.cuda.current_stream(), get_stream("sp_held_ce")
    out, rows, split = ce.view(1, x.dtype, tp * t, n), x, None
    ce.signal(main, _HELD_CE_FREE, 1, peers)
    if g > 1:
        rows = ce.view(0, x.dtype, g * t, k)
        ce.signal(main, _HELD_CE_FREE, 0, mates)
        _ce_give(ce, 0, mates, (rank - first) * t * k * size, x)
        if ce.split:
            split = (x, rank - first, lambda: ce.wait(main, _HELD_CE_DONE, 0, mates))
        else:
            rows[(rank - first) * t : (rank - first + 1) * t].copy_(x)
            ce.wait(main, _HELD_CE_DONE, 0, mates)

    def push(i, block):
        _ce_give(ce, 1, [rank % g + i * g], own * g * t * n * size, block)

    cols = _sp_held_qkv_gemm(rows, held, own, out[own * g * t : (own + 1) * g * t], push, split)
    ce.wait(main, _HELD_CE_DONE, 1, peers)
    main.wait_stream(side)
    del cols
    return out[:num_tokens]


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
    source = sp_weight_source(linear)
    if source is not None and bias is None and num_tokens >= _SP_HELD_MIN_ROWS:
        return _sp_held_qkv_matmul(source, input_parallel, num_tokens)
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
    return linear.quant_method.apply(linear, sp_gather(input_parallel, num_tokens), bias)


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
    source = sp_weight_source(linear)
    if source is not None and bias is None and num_tokens >= _SP_HELD_MIN_ROWS:
        return _sp_row_owner_matmul(source, x, tp_size)
    if _sp_pieces_eligible(linear, x, bias, num_tokens):
        return _sp_piece_matmul(linear, x)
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
    _sp_sum_scatter(output, full)
    return output
