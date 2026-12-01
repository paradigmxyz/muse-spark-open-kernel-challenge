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
    max_prefill_buffer_tokens,
)
from sglang.srt.utils.common import ceil_align, ceil_div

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
    get_flags().sp.enabled = bool(
        get_parallel().enable_layernorm_sp
        and architecture in SP_SUPPORTED_ARCHITECTURES
    )
    _sp_state.gather_experts = layernorm_sp_enabled() and _muse_gathers_experts(
        architecture
    )
    if _sp_state.gather_experts:
        from sglang.srt.environ import envs

        _sp_state.min_tokens = max(1, envs.SGLANG_MUSE_SPARK_SP_MIN_TOKENS.get())
        if envs.SGLANG_ENABLE_MUSE_SPARK_SP_FUSED_MATMUL.get():
            _sp_state.fused_matmul_workspace_bytes = _reserve_fused_matmul_workspace(
                hidden_size=model_config.hidden_size,
                itemsize=model_config.dtype.itemsize,
            )
            if _sp_state.fused_matmul_workspace_bytes:
                _sp_state.push_copy_stream = torch.cuda.Stream()


def _reserve_fused_matmul_workspace(*, hidden_size: int, itemsize: int) -> int:
    """Bytes of Torch symmetric-memory workspace reserved for the gather-mode fused
    matmuls at the largest prefill, or 0 (NCCL) when the group cannot set it up.

    Reserved before graph capture: Torch re-allocates a workspace that is too small,
    which would leave a captured graph pointing at the freed one.
    """
    tp_group = get_parallel().tp_group
    max_tokens = max_prefill_buffer_tokens()
    if not _HAS_TORCH_SYMM_MEM_FUSED or tp_group.world_size == 1 or max_tokens <= 0:
        return 0
    # The push reduce-scatter receives a hidden-state shard from every rank; the
    # all-gather + matmul's staged shard fits inside.
    shard_bytes = ceil_div(max_tokens, tp_group.world_size) * hidden_size * itemsize
    nbytes = tp_group.world_size * shard_bytes
    try:
        from torch.distributed._symmetric_memory import get_symm_mem_workspace

        get_symm_mem_workspace(tp_group.device_group.group_name, min_size=nbytes)
        reserved = 1
    except Exception as e:  # e.g. no P2P or IPC between the ranks
        logger.warning("Hopper SP fused matmuls off: %s", e)
        reserved = 0
    # Every rank must take the same path, or the collectives would not match.
    flag = torch.tensor([reserved], dtype=torch.int32)
    torch.distributed.all_reduce(
        flag, op=torch.distributed.ReduceOp.MIN, group=tp_group.cpu_group
    )
    return nbytes if flag.item() else 0


def _muse_gathers_experts(architecture: Optional[str]) -> bool:
    """Muse Spark SP without an A2A dispatcher or MegaMoE (Marlin experts).

    Each rank's experts see every token, between an all-gather of their inputs
    and a reduce-scatter of their outputs: the bytes of the all-reduce they replace.
    """
    from sglang.srt.layers.moe.utils import MoeA2ABackend, get_moe_a2a_backend

    return (
        is_muse_spark_architecture(architecture)
        and not getattr(get_parallel(), "enable_megamoe_for_layernorm_sp", False)
        and get_moe_a2a_backend() == MoeA2ABackend.NONE
    )


def gathers_experts() -> bool:
    """The experts all-gather their inputs instead of an A2A dispatch."""
    return _sp_state.gather_experts


def layernorm_sp_enabled() -> bool:
    return get_flags().sp.enabled


def runs_sp(forward_mode, num_tokens: Optional[int] = None) -> bool:
    """Whether this forward runs SP: an enabled model, prefill only, and with
    ``num_tokens`` (the unsharded extend, padded to its prefill-graph shape) at
    least the Muse Spark threshold.

    Code outside the CUDA-graph-captured region must use this and not
    ``get_forward().sp_active``: Python writes made inside that region do not
    re-execute on graph replay, so the flag is stale there.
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
    # Set once by initialize_layernorm_sp.
    gather_experts: bool = False
    min_tokens: int = 0
    # Symmetric-memory workspace reserved for the gather-mode fused matmuls; 0 keeps NCCL.
    fused_matmul_workspace_bytes: int = 0
    # Copy-engine stream of the push reduce-scatter, created with the workspace (not mid-capture).
    push_copy_stream: Optional[torch.cuda.Stream] = None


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
    if input_ids is None or not runs_sp(forward_mode, input_ids.shape[0]):
        return hidden_states, hidden_states_before_norm
    # Set by the sharded model's forward before its decoder body runs or replays:
    # another model's extend (the draft's) was not sharded.
    if _sp_state.gather_experts and not get_forward().sp_active:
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


def _plain_half_linear(linear) -> bool:
    """An unquantized, bias-free bf16/fp16 linear, which the fused paths require."""
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    return (
        linear.bias is None
        and isinstance(linear.quant_method, UnquantizedLinearMethod)
        and linear.weight.dtype in (torch.bfloat16, torch.float16)
    )


def sp_fused_matmul_eligible(linear) -> bool:
    """Whether the selected fused matmul+collective path applies.

    Muse Spark selects CUTLASS; other models keep the Torch symmetric-memory
    path. Both require an unquantized, bias-free bf16/fp16 linear. The decision
    depends only on static layer properties and is identical across TP ranks.
    Hopper SP (experts gathered) decides in ``_gather_fused_matmul_eligible``.
    """
    if _sp_state.gather_experts or not (
        _HAS_TORCH_SYMM_MEM_FUSED or getattr(linear, "_sp_use_cutlass", False)
    ):
        return False
    return _plain_half_linear(linear)


# Fewest tokens for the gather-mode fused matmuls. Measured on 8xH200, ms a layer in graph replay,
# NCCL vs fused: qkv 0.41 vs 0.31, o_proj 0.32 vs 0.28 at 4K tokens; 1.52 vs 0.90, 1.10 vs 0.81 at 16K.
_GATHER_FUSED_MATMUL_MIN_TOKENS = 4096


def _gather_fused_matmul_eligible(
    linear, *, num_tokens: int, workspace_bytes: int
) -> bool:
    """Hopper SP (experts gathered): whether a participant takes the symmetric-memory
    path (qkv: Torch's all-gather + matmul; o_proj: ``_push_matmul_reduce_scatter``),
    from ``_GATHER_FUSED_MATMUL_MIN_TOKENS`` when the call's ``workspace_bytes`` fit
    the workspace reserved at init. The inputs are identical across TP ranks.
    """
    return (
        _sp_state.gather_experts
        and num_tokens >= _GATHER_FUSED_MATMUL_MIN_TOKENS
        and workspace_bytes <= _sp_state.fused_matmul_workspace_bytes
        and _plain_half_linear(linear)
    )


def _push_matmul_reduce_scatter(linear, x: torch.Tensor, *, rows: int) -> torch.Tensor:
    """``x @ weight.T`` reduce-scattered over the TP group: multiply one destination's
    ``rows`` at a time, copy each partial into that rank's slot of the workspace on a
    side stream (copy engine), then one barrier and an fp32 sum of this rank's slots.

    Torch's fused matmul + reduce-scatter pulls instead and pays a barrier pair per
    step, about what its overlap hides on 8xH200.
    """
    from torch.distributed._symmetric_memory import get_symm_mem_workspace

    symm = get_symm_mem_workspace(
        get_parallel().tp_group.device_group.group_name,
        min_size=_sp_state.fused_matmul_workspace_bytes,
    )
    rank, world = symm.rank, symm.world_size
    cols = linear.weight.shape[0]
    # [source rank, rows, cols] on each rank: every rank's partial of that rank's rows.
    slots_shape = (world, rows, cols)
    weight_t = linear.weight.t()
    copy_stream = _sp_state.push_copy_stream
    current = torch.cuda.current_stream()
    stages = [x.new_empty((rows, cols)) for _ in range(2)]
    copied = [None, None]
    # Every peer has summed its slots of the previous call before they are written again.
    symm.barrier(channel=0)
    copy_stream.wait_stream(current)
    for step in range(1, world):
        # Each step's destinations form a permutation, so every rank receives one partial.
        dst = (rank + step) % world
        stage = stages[step % 2]
        if copied[step % 2] is not None:
            current.wait_event(copied[step % 2])
        torch.mm(x[dst * rows : (dst + 1) * rows], weight_t, out=stage)
        produced = torch.cuda.Event()
        produced.record(current)
        with torch.cuda.stream(copy_stream):
            copy_stream.wait_event(produced)
            symm.get_buffer(dst, slots_shape, x.dtype)[rank].copy_(stage)
            copied[step % 2] = torch.cuda.Event()
            copied[step % 2].record(copy_stream)
    local_slots = symm.get_buffer(rank, slots_shape, x.dtype)
    torch.mm(x[rank * rows : (rank + 1) * rows], weight_t, out=local_slots[rank])
    current.wait_stream(copy_stream)
    # Every rank's partials have landed in every slot.
    symm.barrier(channel=0)
    return local_slots.sum(dim=0)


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
    # Torch stages this rank's shard in the workspace.
    staged_bytes = input_parallel.numel() * input_parallel.element_size()
    if sp_fused_matmul_eligible(linear) or _gather_fused_matmul_eligible(
        linear, num_tokens=num_tokens, workspace_bytes=staged_bytes
    ):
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
    rows = padded // tp_size
    # The push reduce-scatter's slots hold one shard per rank.
    slots_bytes = padded * linear.weight.shape[0] * x.element_size()
    if _gather_fused_matmul_eligible(
        linear, num_tokens=num_tokens, workspace_bytes=slots_bytes
    ):
        return _push_matmul_reduce_scatter(linear, x, rows=rows)
    full = linear.quant_method.apply(linear, x, bias)
    output = full.new_empty((padded // tp_size, *full.shape[1:]))
    get_parallel().tp_group.reduce_scatter_tensor(output, full)
    return output


# --- expert all-gather / reduce-scatter (Hopper SP) ----------------------------
def sp_gather_expert_inputs(
    expert_input: torch.Tensor, topk_scores: torch.Tensor, topk_ids: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """g before the experts: every rank's [M_pad/tp] rows of the expert input and
    its routing, gathered to [M_pad] in token order. The routing travels as one
    int32 tensor (ids, then the fp32 score bits)."""
    tp_group = get_parallel().tp_group
    top_k = topk_ids.shape[1]
    routing = torch.cat(
        [topk_ids.to(torch.int32), topk_scores.to(torch.float32).view(torch.int32)],
        dim=1,
    )
    gathered = []
    for local in (expert_input.contiguous(), routing):
        full = local.new_empty(
            (local.shape[0] * tp_group.world_size, *local.shape[1:])
        )
        tp_group.all_gather_into_tensor(full, local)
        gathered.append(full)
    full_input, routing = gathered
    ids = routing[:, :top_k].to(topk_ids.dtype).contiguous()
    scores = routing[:, top_k:].contiguous().view(torch.float32).to(topk_scores.dtype)
    return full_input, scores, ids


def sp_reduce_scatter_rows(output: torch.Tensor) -> torch.Tensor:
    """g-bar after the experts: sum the per-rank [M_pad, h] partials (each rank's
    local experts) and keep this rank's [M_pad/tp, h] rows."""
    tp_group = get_parallel().tp_group
    output = output.contiguous()
    shard = output.new_empty(
        (output.shape[0] // tp_group.world_size, *output.shape[1:])
    )
    tp_group.reduce_scatter_tensor(shard, output)
    return shard
