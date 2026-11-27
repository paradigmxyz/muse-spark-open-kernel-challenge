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
        or linear._sp_use_nccl
    ):
        return False
    return is_plain_half_linear(linear)
_STORE_BARRIER_CHANNEL = 63
class SymmetricAllGather:
    def __init__(self, *, group, slot_bytes, device):
        import torch.distributed._symmetric_memory as symm_mem
        self._group_name = group.group_name
        self._world_size = group.size()
        self._rank = group.rank()
        self._slots = {}
        offset = 0
        for name, nbytes in slot_bytes.items():
            self._slots[name] = (offset, nbytes)
            offset += ceil_align(nbytes, 16)
        self._buffer = symm_mem.empty(offset, dtype=torch.uint8, device=device)
        self._handle = symm_mem.rendezvous(self._buffer, self._group_name)
        multicast = self._handle.multicast_ptr
        agreed = torch.tensor([int(multicast != 0)], dtype=torch.int32, device=device)
        torch.distributed.all_reduce(agreed, op=torch.distributed.ReduceOp.MIN, group=group)
        self.available = bool(agreed.item())
        self._peer_rows = {name: torch.tensor([self._handle.buffer_ptrs[r] + off for r in range(self._world_size)], dtype=torch.int64, device=device) for name, (off, _) in self._slots.items()}
    def fits(self, shard, slot):
        nbytes = shard.numel() * shard.element_size()
        return nbytes * self._world_size <= self._slots[slot][1] and nbytes % 16 == 0
    def gather(self, shard, slot):
        offset, _ = self._slots[slot]
        nbytes = shard.numel() * shard.element_size() * self._world_size
        output = (self._buffer[offset : offset + nbytes] .view(shard.dtype) .view(shard.shape[0] * self._world_size, *shard.shape[1:]))
        torch.ops.symm_mem.multimem_all_gather_out(shard.contiguous(), self._group_name, output)
        return output
    def own_rows(self, slot, like, shard_rows):
        start = self._slots[slot][0] + self._rank * shard_rows * like.shape[1] * like.element_size()
        return self._buffer[start:].view(like.dtype)[: shard_rows * like.shape[1]].view(shard_rows, like.shape[1])
    def gathered(self, slot, like, *, shard_rows):
        self._stores_done()
        rows, offset = shard_rows * self._world_size, self._slots[slot][0]
        nbytes = rows * like.shape[1] * like.element_size()
        return self._buffer[offset : offset + nbytes].view(like.dtype).view(rows, like.shape[1])
    def _stores_done(self):
        from sglang.srt.distributed.device_communicators.pipelined_matmul_rs import (BARRIER_TIMEOUT_MS)
        self._handle.barrier(channel=_STORE_BARRIER_CHANNEL, timeout_ms=BARRIER_TIMEOUT_MS)
    def peer_rows(self, slot):
        return self._peer_rows[slot]
    def stored_routes(self, slot, tokens, top_k, hidden):
        self._stores_done()
        offset, _ = self._slots[slot]
        rows = tokens * top_k
        data = self._buffer[offset : offset + rows * (hidden * 2 + 4)]
        routes = data[: rows * hidden * 2].view(torch.bfloat16).view(tokens, top_k, hidden)
        return routes, data[rows * hidden * 2 :].view(torch.int32).view(tokens, top_k)
    def has_slot(self, slot, nbytes):
        return slot in self._slots and nbytes <= self._slots[slot][1]
def create_symmetric_all_gather(*, slot_bytes, device):
    if not hasattr(torch.ops.symm_mem, "multimem_all_gather_out") or get_parallel().nnodes > 1:
        return None
    gather = SymmetricAllGather(group=get_parallel().tp_group.device_group, slot_bytes=slot_bytes, device=device)
    return gather if gather.available else None
class PipelinedAllGatherMatmul:
    min_tokens = 4096
    def __init__(self, *, group, max_shard_bytes):
        import torch.distributed._symmetric_memory as symm_mem
        self._group_name = group.group_name
        self._world_size = group.size()
        self._max_shard_bytes = max_shard_bytes
        own = symm_mem.empty(max_shard_bytes, dtype=torch.uint8, device=torch.cuda.current_device())
        self._workspaces = (symm_mem.get_symm_mem_workspace(self._group_name, min_size=max_shard_bytes), symm_mem.rendezvous(own, self._group_name))
        self._own = own
        self._slot_ptrs = [ws.get_buffer(ws.rank, (16,), torch.uint8).data_ptr() for ws in self._workspaces]
    def fits(self, shard):
        nbytes = shard.numel() * shard.element_size()
        return shard.shape[0] * self._world_size >= self.min_tokens and nbytes <= self._max_shard_bytes
    def staging(self, rows, width, dtype, layer):
        shard = torch.empty((rows, width), dtype=dtype, device="meta")
        if not self.fits(shard):
            return None
        ws = self._workspaces[layer % 2]
        return ws.get_buffer(ws.rank, shard.shape, dtype)
    def _staged_matmul(self, shard, weight, ws):
        from torch.distributed._symmetric_memory import _get_backend_stream
        world = self._world_size
        rank = ws.rank
        weight_t = weight.t()
        gathered = shard.new_empty(shard.shape[0] * world, shard.shape[1]).chunk(world)
        out = shard.new_empty(shard.shape[0] * world, weight.shape[0])
        out_shards = out.chunk(world)
        main_stream, backend_stream = torch.accelerator.current_stream(), _get_backend_stream()
        ws.barrier(channel=1)
        backend_stream.wait_stream(main_stream)
        torch.mm(shard, weight_t, out=out_shards[rank])
        for step in range(1, world):
            src = (step + rank) % world
            with main_stream if step % 2 == 0 else backend_stream:
                gathered[src].copy_(ws.get_buffer(src, shard.shape, shard.dtype))
                torch.mm(gathered[src], weight_t, out=out_shards[src])
        main_stream.wait_stream(backend_stream)
        return out
    def matmul(self, shard, weight):
        if shard.data_ptr() in self._slot_ptrs:
            return self._staged_matmul(shard, weight, self._workspaces[self._slot_ptrs.index(shard.data_ptr())])
        _, outputs = torch.ops.symm_mem.fused_all_gather_matmul(shard.contiguous(), [weight.t()], gather_dim=0, group_name=self._group_name, return_A=False)
        return outputs[0]
def create_pipelined_all_gather_matmul(*, qkv_projs, max_shard_bytes):
    if not _HAS_TORCH_SYMM_MEM_FUSED or get_parallel().nnodes > 1:
        return None
    pipelined = PipelinedAllGatherMatmul(group=get_parallel().tp_group.device_group, max_shard_bytes=max_shard_bytes)
    for linear in filter(is_plain_half_linear, qkv_projs):
        linear.sp_pipelined_all_gather_matmul = pipelined
    return pipelined
def create_two_stage_head_matmul(*, o_projs, max_rows, out_width):
    from sglang.srt.runtime_context import get_exec
    group = get_parallel().tp_group.device_group
    if (not _HAS_TORCH_SYMM_MEM_FUSED or get_parallel().nnodes > 1 or group.size() < 4 or group.size() % 2 or get_exec().deterministic.enable_deterministic_inference):
        return None
    from sglang.srt.distributed.device_communicators.pipelined_matmul_rs import (TwoStageHeadMatmul)
    if max_rows < TwoStageHeadMatmul.min_tokens or not all(is_plain_half_linear(linear) and linear.weight.dtype == torch.bfloat16 for linear in o_projs):
        return None
    return TwoStageHeadMatmul(group=group, o_projs=o_projs, max_rows=max_rows, out_width=out_width, device=torch.device("cuda", torch.cuda.current_device()))
def is_plain_half_linear(linear):
    if linear.bias is not None:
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
    pipelined = linear.sp_pipelined_all_gather_matmul
    if pipelined is not None and pipelined.fits(input_parallel):
        return pipelined.matmul(input_parallel, linear.weight)[:num_tokens]
    all_gather = linear.sp_all_gather
    if all_gather is not None and all_gather.fits(input_parallel, slot="hidden"):
        return linear.quant_method.apply(linear, all_gather.gather(input_parallel, slot="hidden")[:num_tokens], bias)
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
    two_stage = linear.sp_two_stage_head_matmul
    if two_stage is not None and linear.sp_pair_weight is not None and two_stage.fits(x, linear.sp_pair_weight):
        return two_stage.matmul(x, linear)
    full = linear.quant_method.apply(linear, x, bias)
    output = full.new_empty((padded // tp_size, *full.shape[1:]))
    get_parallel().tp_group.reduce_scatter_tensor(output, full)
    return output
