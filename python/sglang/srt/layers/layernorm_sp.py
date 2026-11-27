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
nothing in this module executes unless a model opts in (``enable_for_marlin_experts``).
"""

from __future__ import annotations

import bisect
import contextlib
from typing import List, Optional

import torch

from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.cuda_utils import (
    checkCudaErrors,
)
from sglang.srt.runtime_context import (
    get_flags,
    get_forward,
    get_parallel,
    max_prefill_buffer_tokens,
)
from sglang.srt.utils.common import async_h2d, ceil_align, temp_set_env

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


def enable_for_marlin_experts() -> None:
    get_flags().sp.enabled = True
    get_flags().sp.gathered_experts = True


def gathered_experts() -> bool:
    return get_flags().sp.gathered_experts


def reduce_scatter_rows(full: torch.Tensor) -> torch.Tensor:
    """This rank's row shard of the TP sum of ``full``: the custom all-reduce's bits where stock's
    all-reduce would use it, else NCCL reduce-scatter (NCCL's BF16 sum, as stock's fallback)."""
    group = get_parallel().tp_group
    rows = full.shape[0] // group.world_size
    ca_comm = group.ca_comm
    if ca_comm is not None and not ca_comm.disabled and ca_comm.should_custom_ar(full):
        return group.all_reduce(full).narrow(0, group.rank_in_group * rows, rows)
    output = full.new_empty((rows, *full.shape[1:]))
    group.reduce_scatter_tensor(output, full)
    return output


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


def sp_exit_gather_packed(
    shards: List[torch.Tensor], num_tokens: int, transient: bool
) -> torch.Tensor:
    """Gather packed shards; transient buffers are caller-only and sized for the
    largest chunk, allowing reuse across chunk sizes."""
    tp_group = get_parallel().tp_group
    rows, tp_size = shards[0].shape[0], tp_group.world_size
    if tp_size == 1:
        return torch.cat(shards, dim=-1)[:num_tokens]
    capacity = rows
    if transient:
        capacity = max(rows, -(-max_prefill_buffer_tokens() // tp_size))
    width = sum(shard.shape[-1] for shard in shards)
    packed = shards[0].new_empty((capacity, width))[:rows]
    torch.cat(shards, dim=-1, out=packed)
    output = packed.new_empty((capacity * tp_size, width))
    tp_group.all_gather_into_tensor(output[: rows * tp_size], packed)
    return output[:num_tokens]


def sp_exit_gather_rows(
    shards: List[torch.Tensor], rows: List[int]
) -> Optional[torch.Tensor]:
    """g of ascending full-sequence ``rows`` of ``shards``, concatenated on the last dim; ranks
    send only their own rows. None when one would send over half its shard (use
    ``sp_exit_gather``)."""
    tp_group = get_parallel().tp_group
    tp_size, rank = tp_group.world_size, tp_group.rank_in_group
    shard_rows = shards[0].shape[0]
    # Host lengths only, so every rank picks the same gather size.
    bounds = [bisect.bisect_left(rows, i * shard_rows) for i in range(tp_size + 1)]
    counts = [hi - lo for lo, hi in zip(bounds, bounds[1:])]
    width = max(counts)
    if 2 * width > shard_rows:
        return None
    local = [row - rank * shard_rows for row in rows[bounds[rank] : bounds[rank + 1]]]
    local += [0] * (width - len(local))
    device = shards[0].device
    index = async_h2d(local, dtype=torch.int64, device=device)
    owned = torch.cat([shard.index_select(0, index) for shard in shards], dim=-1)
    gathered = sp_exit_gather(owned, num_tokens=tp_size * width)
    pick = [i * width + j for i, count in enumerate(counts) for j in range(count)]
    return gathered.index_select(0, async_h2d(pick, dtype=torch.int64, device=device))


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


# SM90 async-TP: overlap per-chunk GEMMs with shard gathers and partial-sum scatters.

_ASYNC_TP_MIN_TOKENS = 2048


def rendezvous_unicast(buffer: torch.Tensor, group_name: str):
    """Peer-pointer/signal-pad buffers need no multicast; avoid a one-rank
    cuMulticastAddDevice failure stranding peers in cuMulticastBindMem."""
    import torch.distributed._symmetric_memory as symm_mem

    with temp_set_env(TORCH_SYMM_MEM_DISABLE_MULTICAST="1"):  # read at each rendezvous
        return symm_mem.rendezvous(buffer, group_name)


class SymmetricRows:

    # Allow cold-JIT rank skew; on timeout the barrier reports peers and traps, avoiding an unobserved GPU spin.
    BARRIER_TIMEOUT_MS = 300_000

    def __init__(
        self,
        group,
        max_tokens: int,
        rows_per_token: int,
        hidden_size: int,
        dtype: torch.dtype,
    ):
        import torch.distributed._symmetric_memory as symm_mem

        self.world_size = group.size()
        self.rank = group.rank()
        self.rows_per_token = rows_per_token
        self.hidden_size = hidden_size
        self.max_rows = ceil_align(max_tokens, self.world_size) // self.world_size
        device = torch.device("cuda", torch.cuda.current_device())
        self.buffer = symm_mem.empty(
            (self.max_rows * rows_per_token, hidden_size), dtype=dtype, device=device
        )
        self.handle = rendezvous_unicast(self.buffer, group.group_name)
        self.ptr_table = torch.tensor(
            self.handle.buffer_ptrs, dtype=torch.int64, device=device
        )

    def barrier(self, channel: int) -> None:
        self.handle.barrier(channel=channel, timeout_ms=self.BARRIER_TIMEOUT_MS)


def nvlink_mesh(tp_group, user: str) -> bool:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_utils import (
        can_use_custom_all_reduce_with_nvlink,
    )

    return can_use_custom_all_reduce_with_nvlink(
        group=tp_group.cpu_group,
        device=torch.device("cuda", torch.cuda.current_device()),
        supported_world_size=[tp_group.world_size],
        cls_name=user,
    )


class _AsyncTPWorkspace(SymmetricRows):
    """Workspace regions: [0,MH) gather, [MH,2MH) reduce; >=M tokens use [0,world*R*H).
    o_proj heads start at 2MH, followed by the HH weight slot. These regions cannot
    overlap one-shot buffers: a rank may push one forward ahead of peers."""

    def __init__(self, group, max_tokens: int, hidden_size: int, dtype):
        super().__init__(group, max_tokens, group.size(), hidden_size, dtype)
        self.buffer = self.buffer.view(-1)
        self.group_name = group.group_name
        self.side_stream = torch.cuda.Stream()
        self.o_weights: Optional[torch.Tensor] = None
        self.o_slot: Optional[torch.Tensor] = None
        self.o_pulled_for = None
        self.o_heads_offset = 2 * _ASYNC_TP_MIN_TOKENS * hidden_size
        self.o_slot_offset = self.o_heads_offset + self.max_rows * hidden_size

    def all_gather_matmul(self, x_shard: torch.Tensor, weight: torch.Tensor):
        """g: ``all_gather(x_shard) @ weight.T``, rows in rank order."""
        world, rank, handle = self.world_size, self.rank, self.handle
        rows, k = x_shard.shape
        main = torch.cuda.current_stream()
        shard_slot = handle.get_buffer(rank, (rows, k), x_shard.dtype)
        # A producer may have written the shard in place (g_matmul_input_buffer).
        if x_shard.data_ptr() != shard_slot.data_ptr():
            shard_slot.copy_(x_shard)
        gathered = x_shard.new_empty(world * rows, k).split(rows)
        out = x_shard.new_empty(world * rows, weight.shape[0])
        out_chunks = out.split(rows)
        arrivals = []
        self.side_stream.wait_stream(main)
        with torch.cuda.stream(self.side_stream):
            self.barrier(0)  # every shard is in its owner's buffer
            for step in range(1, world):
                src = (rank + step) % world
                gathered[src].copy_(handle.get_buffer(src, (rows, k), x_shard.dtype))
                arrivals.append((src, torch.cuda.Event()))
                arrivals[-1][1].record()
            self.barrier(1)  # peers are done reading this rank's shard
        torch.mm(x_shard, weight.t(), out=out_chunks[rank])
        for src, arrived in arrivals:
            main.wait_event(arrived)
            torch.mm(gathered[src], weight.t(), out=out_chunks[src])
        main.wait_stream(self.side_stream)
        return out

    def matmul_reduce_scatter(
        self, x: torch.Tensor, weight: torch.Tensor, *, sum_partials: bool = True
    ):
        """g-bar: this rank's row block of ``sum_ranks(x @ weight.T)``; sum_partials=False: the
        [world, rows, n] partials summing to it, a buffer view valid until the next collective."""
        world, rank, handle = self.world_size, self.rank, self.handle
        rows, n = x.shape[0] // world, weight.shape[0]
        x_chunks = x.split(rows)
        main = torch.cuda.current_stream()
        slots = handle.get_buffer(rank, (world, rows, n), x.dtype)
        staged = x.new_empty(world - 1, rows, n)
        self.side_stream.wait_stream(main)
        with torch.cuda.stream(self.side_stream):
            self.barrier(0)  # peers have consumed their previous slots
        for step in range(1, world):
            dst = (rank + step) % world
            torch.mm(x_chunks[dst], weight.t(), out=staged[step - 1])
            produced = torch.cuda.Event()
            produced.record()
            with torch.cuda.stream(self.side_stream):
                self.side_stream.wait_event(produced)
                handle.get_buffer(dst, (world, rows, n), x.dtype)[rank].copy_(
                    staged[step - 1]
                )
        torch.mm(x_chunks[rank], weight.t(), out=slots[rank])
        with torch.cuda.stream(self.side_stream):
            self.barrier(1)  # every partial has landed
        main.wait_stream(self.side_stream)
        return slots.sum(dim=0) if sum_partials else slots

    # One-shot g / g-bar alternate per layer: a region is rewritten only after its readers' barrier.

    def one_shot_all_gather(self, *shards: torch.Tensor) -> list[torch.Tensor]:
        from sglang.kernels.ops.communication.sp_one_shot import push

        words, offset, gathered = self.buffer.view(torch.int32), 0, []
        for shard in shards:
            shard = shard.contiguous()
            n = shard.nbytes // 4
            push(self, shard, offset + self.rank * n)
            view = words[offset : offset + self.world_size * n].view(shard.dtype)
            gathered.append(view.view(-1, *shard.shape[1:]))
            offset += self.world_size * n
        assert offset <= _ASYNC_TP_MIN_TOKENS * self.hidden_size // 2
        self.barrier(0)
        return gathered

    def one_shot_reduce_scatter(self, full: torch.Tensor) -> torch.Tensor:
        from sglang.kernels.ops.communication.sp_one_shot import push, sum_slots

        full, region = full.contiguous(), _ASYNC_TP_MIN_TOKENS * self.hidden_size
        slot = full.numel() // self.world_size
        push(self, full, (region + self.rank * slot) // 2, to_owners=True)
        self.barrier(0)
        out = full.new_empty((full.shape[0] // self.world_size, *full.shape[1:]))
        return sum_slots(self.buffer[region:], out, slot, self.world_size)

    # o_proj head-to-token all-to-all: pull weights eagerly; cudaGraphExecUpdate cannot update 2-D copies.

    def share_o_proj_weights(self, weights: List[torch.Tensor]):
        """Symmetric copies of the o_proj shards, or None if unsupported. Collective."""
        import torch.distributed._symmetric_memory as symm_mem

        from sglang.kernels.ops.communication.sp_one_shot import pull_rows_supported

        n, k = weights[0].shape
        start = self.o_slot_offset
        if (
            k * self.world_size != n
            or start + n * n > self.buffer.numel()
            or not pull_rows_supported(k)
        ):
            return None
        self.o_weights = symm_mem.empty(
            (len(weights), n, k), dtype=weights[0].dtype, device=self.buffer.device
        )
        self.o_weights_handle = rendezvous_unicast(self.o_weights, self.group_name)
        for shard, weight in zip(self.o_weights, weights):
            shard.copy_(weight)
        self.o_slot = self.buffer[start : start + n * n].view(n, n)
        self.o_pull_streams = (torch.cuda.Stream(), torch.cuda.Stream())
        self.o_pulled = (torch.cuda.Event(), torch.cuda.Event())
        return list(self.o_weights)

    @eager_on_graph
    def pull_o_proj_weight(self, layer: int) -> None:
        _, n, k = self.o_weights.shape
        peers, local = self.o_pull_streams
        for stream in self.o_pull_streams:  # earlier GEMMs read the slot
            stream.wait_stream(torch.cuda.current_stream())
        for step in range(1, self.world_size + 1):
            src = (self.rank + step) % self.world_size
            shard = self.o_weights_handle.get_buffer(
                src, (n, k), self.o_weights.dtype, storage_offset=layer * n * k
            )
            dst = self.o_slot[:, src * k : (src + 1) * k]
            _copy_2d_async(dst, shard, local if src == self.rank else peers)
        for stream, pulled in zip(self.o_pull_streams, self.o_pulled):
            pulled.record(stream)

    @eager_on_graph
    def join_o_proj_weight(self) -> None:
        for pulled in self.o_pulled:
            torch.cuda.current_stream().wait_event(pulled)

    def head_to_token_matmul(self, x: torch.Tensor) -> torch.Tensor:
        from sglang.kernels.ops.communication.sp_one_shot import pull_rows

        world, rank, handle = self.world_size, self.rank, self.handle
        rows, k = x.shape[0] // world, x.shape[1]
        main = torch.cuda.current_stream()
        offset = self.o_heads_offset
        handle.get_buffer(rank, (world * rows, k), x.dtype, offset).copy_(x)
        gathered = x.new_empty(rows, world * k)
        out = x.new_empty(rows, self.o_slot.shape[0])
        n = max(1, min(_O_PROJ_A2A_MAX_PIECES, rows // _O_PROJ_A2A_PIECE_ROWS))
        bounds = [rows * i // n for i in range(n + 1)]
        pieces = list(zip(bounds[:-1], bounds[1:]))
        arrivals = []
        self.side_stream.wait_stream(main)
        with torch.cuda.stream(self.side_stream):
            self.barrier(0)  # every rank's heads are in its buffer
            for lo, hi in pieces:
                # SM loads gather straight into the GEMM's K order (no copy-engine start-up per peer).
                src_offset = offset + (rank * rows + lo) * k
                pull_rows(self, gathered[lo:hi], src_offset)
                arrivals.append(torch.cuda.Event())
                arrivals[-1].record()
            self.barrier(1)  # peers are done reading this rank's heads
        for (lo, hi), arrived in zip(pieces, arrivals):
            main.wait_event(arrived)
            torch.mm(gathered[lo:hi], self.o_slot.t(), out=out[lo:hi])
        main.wait_stream(self.side_stream)
        return out


def _copy_2d_async(dst: torch.Tensor, src: torch.Tensor, stream) -> None:
    from cuda.bindings import runtime as rt

    size = src.element_size()
    checkCudaErrors(
        rt.cudaMemcpy2DAsync(
            dst.data_ptr(),
            dst.stride(0) * size,
            src.data_ptr(),
            src.stride(0) * size,
            src.shape[1] * size,
            src.shape[0],
            rt.cudaMemcpyKind.cudaMemcpyDefault,
            stream.cuda_stream,
        )
    )


# H200 NVLink thresholds: >=512 rows per GEMM piece; o_proj weight-pull overlap from 12288 tokens.
_O_PROJ_A2A_PIECE_ROWS = 512
_O_PROJ_A2A_MAX_PIECES = 4
_O_PROJ_A2A_MIN_TOKENS = 12288

_async_tp: Optional[_AsyncTPWorkspace] = None
# Lowest T measured to beat NCCL (8xH200; smaller T untested); one-shot up to
# _ASYNC_TP_MIN_TOKENS.
_ONE_SHOT_MIN_TOKENS = 256


def one_shot_workspace(rows: int, width: int, dtype) -> Optional[_AsyncTPWorkspace]:
    ws = _async_tp
    if (
        ws is not None
        and _ONE_SHOT_MIN_TOKENS <= rows * ws.world_size < _ASYNC_TP_MIN_TOKENS
        and ws.buffer.numel() >= 2 * _ASYNC_TP_MIN_TOKENS * ws.hidden_size
        and width <= ws.hidden_size
        and dtype == ws.buffer.dtype
    ):
        return ws
    return None


def enable_sm90_async_tp(*, hidden_size: int, dtype) -> bool:
    global _async_tp
    max_tokens = max_prefill_buffer_tokens()
    tp_group = get_parallel().tp_group
    if max_tokens < _ASYNC_TP_MIN_TOKENS or not nvlink_mesh(
        tp_group, "SM90 SP async-TP"
    ):
        return False
    _async_tp = _AsyncTPWorkspace(tp_group.device_group, max_tokens, hidden_size, dtype)
    return True


def _async_tp_applies(linear, *, rows: int, width: int) -> bool:
    return (
        _async_tp is not None
        and getattr(linear, "_sp_async_tp", False)
        and rows * _async_tp.world_size >= _ASYNC_TP_MIN_TOKENS
        and rows <= _async_tp.max_rows
        and width == _async_tp.hidden_size
        and linear.weight.dtype == _async_tp.buffer.dtype
    )


def share_o_proj_weights(linears) -> bool:
    if _async_tp is None or not all(getattr(m, "_sp_async_tp", False) for m in linears):
        return False
    shards = _async_tp.share_o_proj_weights([m.weight for m in linears])
    for layer, (linear, shard) in enumerate(zip(linears, shards or ())):
        linear.weight.data = shard
        linear._sp_o_proj_layer = layer
    return shards is not None


def o_proj_a2a_applies(linear, *, rows: int) -> bool:
    return (
        getattr(linear, "_sp_o_proj_layer", None) is not None
        and rows * _async_tp.world_size >= _O_PROJ_A2A_MIN_TOKENS
        and _async_tp_applies(linear, rows=rows, width=linear.weight.shape[0])
    )


@contextlib.contextmanager
def o_proj_weight_pull(o_proj, *, rows: int):
    if not (get_forward().sp_active and o_proj_a2a_applies(o_proj, rows=rows)):
        yield
        return
    _async_tp.pull_o_proj_weight(o_proj._sp_o_proj_layer)
    try:
        yield
    finally:
        _async_tp.join_o_proj_weight()
    _async_tp.o_pulled_for = o_proj


def g_matmul_input_buffer(linear, *, rows: int, width: int) -> Optional[torch.Tensor]:
    """This rank's ``all_gather_matmul`` shard slot, or None; only under sp_active. Writable
    once the last g-bar partials are used."""
    if not _async_tp_applies(linear, rows=rows, width=width):
        return None
    return _async_tp.handle.get_buffer(
        _async_tp.rank, (rows, width), linear.weight.dtype
    )


def gbar_partials_apply(linear, *, rows: int) -> bool:
    return _async_tp_applies(
        linear, rows=rows, width=linear.weight.shape[0]
    ) and not o_proj_a2a_applies(linear, rows=rows)


def row_parallel_gbar_matmul_partials(linear, input_: torch.Tensor) -> torch.Tensor:
    """Async-TP g-bar partials (sum(dim=0) is the output), valid until the next SP collective."""
    tp_size = _async_tp.world_size
    x = input_.contiguous()
    num_tokens = x.shape[0]
    padded = ceil_align(num_tokens, tp_size)
    if padded != num_tokens:
        x = torch.nn.functional.pad(x, (0, 0, 0, padded - num_tokens))
    return _async_tp.matmul_reduce_scatter(x, linear.weight, sum_partials=False)


def sp_fused_matmul_eligible(linear) -> bool:
    """Whether the selected fused matmul+collective path applies.

    Muse Spark selects CUTLASS; other models keep the Torch symmetric-memory
    path. Both require an unquantized, bias-free bf16/fp16 linear. The decision
    depends only on static layer properties and is identical across TP ranks.
    """
    if (
        not (_HAS_TORCH_SYMM_MEM_FUSED or getattr(linear, "_sp_use_cutlass", False))
        or gathered_experts()  # SM90: NCCL all-gather / reduce-scatter around cuBLAS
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
    if _async_tp_applies(
        linear, rows=input_parallel.shape[0], width=input_parallel.shape[1]
    ):
        return _async_tp.all_gather_matmul(input_parallel.contiguous(), linear.weight)[
            :num_tokens
        ]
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
    ws = getattr(linear, "_sp_async_tp", False) and one_shot_workspace(
        *input_parallel.shape, input_parallel.dtype
    )
    if ws:
        (gathered,) = ws.one_shot_all_gather(input_parallel)
        return linear.quant_method.apply(linear, gathered[:num_tokens], bias)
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
    if _async_tp_applies(linear, rows=padded // tp_size, width=linear.weight.shape[0]):
        if _async_tp.o_pulled_for is linear:
            _async_tp.o_pulled_for = None
            return _async_tp.head_to_token_matmul(x)
        return _async_tp.matmul_reduce_scatter(x, linear.weight)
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
    ws = getattr(linear, "_sp_async_tp", False) and one_shot_workspace(
        padded // tp_size, full.shape[1], full.dtype
    )
    if ws:
        return ws.one_shot_reduce_scatter(full)
    if gathered_experts():
        return reduce_scatter_rows(full)
    output = full.new_empty((padded // tp_size, *full.shape[1:]))
    get_parallel().tp_group.reduce_scatter_tensor(output, full)
    return output
