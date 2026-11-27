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
def _sp_exit(hidden_states, num_tokens, transient=False):
    return sp_all_gather(hidden_states, transient)[:num_tokens]
sp_exit_gather = _sp_exit
def _multimem_all_gather(shard, world_size):
    symm = _multimem_workspace(shard, world_size)
    if symm is None:
        return None
    group_name = get_parallel().tp_group.device_group.group_name
    shape = (shard.shape[0] * world_size, *shard.shape[1:])
    gathered = symm.get_buffer(symm.rank, shape, shard.dtype)
    torch.ops.symm_mem.multimem_all_gather_out(shard.view(-1), group_name, gathered.view(-1))
    return gathered
def sp_all_gather(shard: torch.Tensor, transient: bool = False) -> torch.Tensor:
    tp_group = get_parallel().tp_group
    if tp_group.world_size == 1:
        return shard
    shard = shard.contiguous()
    gathered = _multimem_all_gather(shard, tp_group.world_size)
    if gathered is not None:
        return gathered if transient else gathered.clone()
    output = shard.new_empty((shard.shape[0] * tp_group.world_size, *shard.shape[1:]))
    tp_group.all_gather_into_tensor(output, shard)
    return output
def sp_all_gather_is_transient(shard):
    world_size = get_parallel().tp_group.world_size
    return world_size > 1 and _multimem_workspace(shard, world_size) is not None
def _mcast_workspace(nbytes, world_size, max_bytes):
    if nbytes > max_bytes or nbytes % (16 * world_size):
        return None
    from torch.distributed._symmetric_memory import get_symm_mem_workspace
    group_name = get_parallel().tp_group.device_group.group_name
    symm = get_symm_mem_workspace(group_name, min_size=nbytes)
    return symm if symm.multicast_ptr else None
def _multimem_workspace(shard, world_size):
    if not (_HAS_TORCH_SYMM_MEM_MULTIMEM_AG and shard.is_cuda):
        return None
    nbytes = shard.numel() * shard.element_size() * world_size
    return _mcast_workspace(nbytes, world_size, _SYMM_MEM_MULTIMEM_AG_MAX_BYTES)


def sp_reduce_scatter(full):
    tp_group = get_parallel().tp_group
    if tp_group.world_size == 1:
        return full
    output = full.new_empty((full.shape[0] // tp_group.world_size, *full.shape[1:]))
    tp_group.reduce_scatter_tensor(output, full.contiguous())
    return output


def sp_exit_gather_rows(shard, rows):
    if get_parallel().tp_group.world_size == 1:
        return shard[rows]
    per_rank = shard.shape[0]
    candidates = sp_all_gather(shard[rows % per_rank], transient=True)
    owner = torch.div(rows, per_rank, rounding_mode="floor")
    slot = torch.arange(rows.shape[0], device=rows.device)
    return candidates[owner * rows.shape[0] + slot]


def _exit_gather(*, hidden_states, hidden_states_before_norm, input_ids, forward_mode, rows=None):
    if not runs_sp(forward_mode) or input_ids is None:
        if rows is None:
            return hidden_states, hidden_states_before_norm
        return hidden_states[rows], (None if hidden_states_before_norm is None else hidden_states_before_norm[rows])
    num_tokens = input_ids.shape[0]
    if rows is not None:
        rows = rows.remainder(num_tokens)

    def gather(shard):
        if rows is None:
            return sp_exit_gather(shard, num_tokens=num_tokens)
        return sp_exit_gather_rows(shard, rows)

    hidden_states = gather(hidden_states)
    if hidden_states_before_norm is not None:
        hidden_states_before_norm = gather(hidden_states_before_norm)
    get_forward().set("sp_active", False)
    return hidden_states, hidden_states_before_norm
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
maybe_exit_gather = _exit_gather


# --- fused matmul + collective fast-paths for the participant linears ---------
# Fused matmul+reduce-scatter (g-bar) and all-gather+matmul (g) overlap the
# collective with the GEMM. Availability is probed once at import; TP groups are
# registered for symmetric memory lazily by the fused ops on first use (the old
# enable_symm_mem_for_group is a deprecated no-op), so we only import the module
# to register the torch.ops.symm_mem namespace the probe checks. NVLink/NVSwitch.
try:
    import torch.distributed._symmetric_memory  # noqa: F401
    symm_mem = torch.distributed._symmetric_memory

    _HAS_TORCH_SYMM_MEM_FUSED = hasattr(
        torch.ops.symm_mem, "fused_matmul_reduce_scatter"
    ) and hasattr(torch.ops.symm_mem, "fused_all_gather_matmul")
    _HAS_TORCH_SYMM_MEM_MULTIMEM_AG = hasattr(torch.ops.symm_mem, "multimem_all_gather_out")
    _HAS_TORCH_SYMM_MEM_MULTIMEM_RS = hasattr(torch.ops.symm_mem, "multimem_one_shot_all_reduce_out")
except Exception:
    _HAS_TORCH_SYMM_MEM_FUSED = False
    _HAS_TORCH_SYMM_MEM_MULTIMEM_AG = _HAS_TORCH_SYMM_MEM_MULTIMEM_RS = False
_HAS_SIGNALED_RS = (_HAS_TORCH_SYMM_MEM_FUSED and hasattr(symm_mem, "reduce_partials") and hasattr(torch._C._distributed_c10d._SymmetricMemory, "put_signal"))
_SYMM_MEM_MULTIMEM_AG_MAX_BYTES = 40 << 20
_SYMM_MEM_MULTIMEM_RS_MAX_BYTES = 64 << 20
_SYMM_MEM_FUSED_MIN_TOKENS = 4096
_RS_SIGNAL_CHANNEL = 2
_rs_pull_streams = []
def _matmul_reduce_scatter_signaled(x, weight, group_name, world_size):
    from torch.distributed._symmetric_memory import (get_symm_mem_workspace, reduce_partials)
    if not _rs_pull_streams:
        _rs_pull_streams.extend(torch.cuda.Stream() for _ in range(2))
    rows, cols = x.shape[0] // world_size, weight.shape[0]
    slot = rows * cols
    symm = get_symm_mem_workspace(group_name, min_size=(world_size - 1) * slot * x.element_size())
    rank = symm.rank
    x_chunks = x.chunk(world_size)
    partials = x.new_empty((world_size, rows, cols))
    main = torch.cuda.current_stream()
    for stream in _rs_pull_streams:
        stream.wait_stream(main)
    for step in range(1, world_size):
        dst, src = (rank + step) % world_size, (rank - step) % world_size
        offset = (step - 1) * slot
        out = symm.get_buffer(rank, (rows, cols), x.dtype, offset)
        torch.mm(x_chunks[dst], weight.t(), out=out)
        symm.put_signal(dst, channel=_RS_SIGNAL_CHANNEL)
        with torch.cuda.stream(_rs_pull_streams[step % 2]):
            symm.wait_signal(src, channel=_RS_SIGNAL_CHANNEL)
            partials[src].copy_(symm.get_buffer(src, (rows, cols), x.dtype, offset))
    torch.mm(x_chunks[rank], weight.t(), out=partials[rank])
    for stream in _rs_pull_streams:
        main.wait_stream(stream)
    symm.barrier(channel=_RS_SIGNAL_CHANNEL)
    return reduce_partials(partials, dim=0, reduce_op="sum", output_dtype=x.dtype, group_size=world_size)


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
        if num_tokens > _SYMM_MEM_FUSED_MIN_TOKENS:
            group_name = get_parallel().tp_group.device_group.group_name
            _, mm_outs = torch.ops.symm_mem.fused_all_gather_matmul(input_parallel.contiguous(), [linear.weight.t()], gather_dim=0, group_name=group_name,
                return_A=False)
            return mm_outs[0][:num_tokens]
    gathered = sp_exit_gather(input_parallel, num_tokens=num_tokens, transient=True)
    return linear.quant_method.apply(linear, gathered, bias)


_TOKEN_SHARDED_MIN_TOKENS = 16384
_TOKEN_SHARDED_PULL_MAX_TOKENS = 16384
_token_sharded_chains = []
def _copy_2d(dst, src):
    from cuda.bindings import runtime as cuda_rt
    (err,) = cuda_rt.cudaMemcpy2DAsync(dst.data_ptr(), dst.stride(0) * dst.element_size(), src.data_ptr(), src.stride(0) * src.element_size(),
        src.shape[1] * src.element_size(), src.shape[0], cuda_rt.cudaMemcpyKind.cudaMemcpyDeviceToDevice, torch.cuda.current_stream().cuda_stream)
    if err != cuda_rt.cudaError_t.cudaSuccess:
        raise RuntimeError(f"cudaMemcpy2DAsync failed: {err}")
_TOK_SHARDED_BAR_TIMEOUT_MS = 300_000
class TokenShardedRowParallel:
    def __init__(self, linears: list, group, pull_rows: int = 0) -> None:
        import torch.distributed._symmetric_memory as symm_mem
        weight = linears[0].weight
        out_features, in_shard = weight.shape
        name = group.device_group.group_name
        self.shards = symm_mem.empty(len(linears), out_features, in_shard, dtype=weight.dtype, device=weight.device)
        self.load(linears)
        handle = symm_mem.rendezvous(self.shards, name)
        self.peer_shards = [handle.get_buffer(rank, self.shards.shape, self.shards.dtype) for rank in range(group.world_size)]
        self.full = weight.new_empty((2, out_features, group.world_size * in_shard))
        rows = -(-_TOKEN_SHARDED_MIN_TOKENS // group.world_size)
        symm_mem.get_symm_mem_workspace(name, min_size=(group.world_size - 1) * rows * out_features * weight.element_size())
        self.inputs = symm_mem.empty(2, ceil_align(max(_TOKEN_SHARDED_PULL_MAX_TOKENS, pull_rows), group.world_size), in_shard, dtype=weight.dtype,
            device=weight.device)
        self.inputs_symm = symm_mem.rendezvous(self.inputs, name)
        self.peer_inputs = [self.inputs_symm.get_buffer(rank, self.inputs.shape, self.inputs.dtype) for rank in range(group.world_size)]
        self.pull_streams = [torch.cuda.Stream() for _ in range(2)]
        self.group = group
        self.num_links = len(linears)
        self.stream = torch.cuda.Stream()
        self.next = None
        _token_sharded_chains.append(self)
    def load(self, linears):
        for link, linear in enumerate(linears):
            shard = self.shards[link]
            if linear.weight.data_ptr() != shard.data_ptr():
                shard.copy_(linear.weight)
                linear.weight.data = shard
            linear._sp_token_sharded = (self, link)
    def _gather(self, link):
        full = self.full[link % 2]
        world_size = len(self.peer_shards)
        for step in range(world_size):
            rank = (self.group.rank_in_group + step) % world_size
            shard = self.peer_shards[rank][link]
            _copy_2d(full[:, rank * shard.shape[1] : (rank + 1) * shard.shape[1]], shard)
    def _all_to_all(self, x, link):
        world_size = self.group.world_size
        rows, k = x.shape[0] // world_size, x.shape[1]
        if x.shape[0] > self.inputs.shape[1]:
            received = torch.empty_like(x)
            self.group.all_to_all_single(received.view(-1), x.view(-1))
            return received.view(world_size, rows, k).transpose(0, 1).reshape(rows, -1)
        if self.next is None or self.next[0] != link:
            self.inputs_symm.barrier(timeout_ms=_TOK_SHARDED_BAR_TIMEOUT_MS)
        if x.data_ptr() != self.inputs[link % 2].data_ptr():
            self.inputs[link % 2, : x.shape[0]].copy_(x)
        self.inputs_symm.barrier(timeout_ms=_TOK_SHARDED_BAR_TIMEOUT_MS)
        x_tokens = x.new_empty((rows, world_size * k))
        main = torch.cuda.current_stream()
        rank = self.group.rank_in_group
        for stream in self.pull_streams:
            stream.wait_stream(main)
        for step in range(world_size):
            peer = (rank + step) % world_size
            with torch.cuda.stream(self.pull_streams[step % 2]):
                _copy_2d(x_tokens[:, peer * k : (peer + 1) * k], self.peer_inputs[peer][link % 2, rank * rows : (rank + 1) * rows])
        for stream in self.pull_streams:
            main.wait_stream(stream)
        return x_tokens
    def slot(self, link, n):
        if (get_forward().sp_active and self.next is not None and self.next[0] == link
                and _TOKEN_SHARDED_MIN_TOKENS <= n <= self.inputs.shape[1] and n % self.group.world_size == 0):
            return self.inputs[link % 2, :n]
    def matmul(self, x, link):
        x_tokens = self._all_to_all(x, link)
        if self.next == (link, True):
            torch.cuda.current_stream().wait_stream(self.stream)
        else:
            self._gather(link)
        self.next = (link + 1, False) if link + 1 < self.num_links else None
        return torch.mm(x_tokens, self.full[link % 2].t())
def prefetch_token_sharded():
    for chain in _token_sharded_chains:
        if chain.next is not None and not chain.next[1]:
            link = chain.next[0]
            chain.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(chain.stream):
                chain._gather(link)
            chain.next = (link, True)
def shard_row_parallel_by_tokens(linears: list, pull_rows: int = 0) -> None:
    group = get_parallel().tp_group
    if (group.world_size == 1 or not _HAS_TORCH_SYMM_MEM_FUSED or not linears or len({linear.weight.shape for linear in linears}) != 1 or not all(
        sp_fused_matmul_eligible(linear) and linear.weight.is_cuda and not getattr(linear, "_sp_use_cutlass", False) for linear in linears)):
        return
    chained = getattr(linears[0], "_sp_token_sharded", None)
    if chained is not None:
        chained[0].load(linears)
        torch.cuda.synchronize()
        group.barrier()
    else:
        TokenShardedRowParallel(linears, group, pull_rows)
def _matmul_multimem_reduce_scatter(x, weight, world_size):
    if not (_HAS_TORCH_SYMM_MEM_MULTIMEM_RS and x.is_cuda):
        return None
    rows, cols = x.shape[0], weight.shape[0]
    symm = _mcast_workspace(rows * cols * x.element_size(), world_size, _SYMM_MEM_MULTIMEM_RS_MAX_BYTES)
    if symm is None:
        return None
    partials = symm.get_buffer(symm.rank, (rows, cols), x.dtype)
    torch.mm(x, weight.t(), out=partials)
    shard_rows = rows // world_size
    output = x.new_empty((shard_rows, cols))
    torch.ops.symm_mem.multimem_one_shot_all_reduce_out(partials[symm.rank * shard_rows : (symm.rank + 1) * shard_rows], "sum",
        get_parallel().tp_group.device_group.group_name, output)
    return output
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
        tok_sharded = getattr(linear, "_sp_token_sharded", None)
        if tok_sharded is not None and num_tokens >= _TOKEN_SHARDED_MIN_TOKENS:
            chain, link = tok_sharded
            return chain.matmul(x, link)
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
        if num_tokens > _SYMM_MEM_FUSED_MIN_TOKENS:
            group_name = get_parallel().tp_group.device_group.group_name
            if _HAS_SIGNALED_RS:
                return _matmul_reduce_scatter_signaled(x, linear.weight, group_name, tp_size)
            return torch.ops.symm_mem.fused_matmul_reduce_scatter(x, linear.weight.t(), "sum", scatter_dim=0, group_name=group_name)
        reduced = _matmul_multimem_reduce_scatter(x, linear.weight, tp_size)
        if reduced is not None:
            return reduced
    return sp_reduce_scatter(linear.quant_method.apply(linear, x, bias))
