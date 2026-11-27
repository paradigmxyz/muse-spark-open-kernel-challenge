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

SP runs for prefill (EXTEND) only, from an optional per-model token floor;
with the flag off no SP region opens.
"""

from __future__ import annotations

import enum
from typing import Callable, Optional

import torch

from sglang.srt.runtime_context import (
    get_exec,
    get_flags,
    get_forward,
    get_parallel,
)
from sglang.srt.utils.common import ceil_align, print_warning_once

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


def set_sp_min_tokens(num_tokens: int) -> bool:
    # Keeps prefills below ``num_tokens`` off SP; False, with SP off, if prefill graphs cannot honour that.
    if _full_prefill_graph_straddles_floor(
        min_tokens=num_tokens,
        cuda_graph_config=get_exec().graph.cuda_graph_config,
    ):
        print_warning_once(
            f"LayerNorm SP starts at {num_tokens} prefill tokens, but the full "
            f"prefill CUDA graph has no {num_tokens - 1}-token capture bucket; every "
            "prefill runs without SP. Add that bucket or use the breakable prefill "
            "backend to keep SP."
        )
        get_flags().sp.enabled = False
        return False
    get_flags().sp.min_tokens = num_tokens
    return True


def _full_prefill_graph_straddles_floor(*, min_tokens: int, cuda_graph_config) -> bool:
    # A full prefill graph freezes its bucket's SP verdict but its eager tail does not, so no bucket may straddle.
    from sglang.srt.model_executor.cuda_graph_config import Backend

    if cuda_graph_config is None or cuda_graph_config.prefill.backend != Backend.FULL:
        return False
    buckets = cuda_graph_config.prefill.bs or ()
    return max(buckets, default=0) >= min_tokens and min_tokens - 1 not in buckets


def runs_sp(forward_mode, *, num_tokens: Optional[int] = None) -> bool:
    """Whether this forward runs SP: an enabled model, prefill only, from ``set_sp_min_tokens``.
    ``num_tokens`` is the replicated (graph-padded) count, the same at every decision point; required under a floor.

    Code outside the CUDA-graph-captured region must use this and not
    ``get_forward().sp_active``: Python writes made inside that region do not
    re-execute on graph replay, so the flag is stale there.
    """
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    sp = get_flags().sp
    if not sp.enabled or forward_mode != ForwardMode.EXTEND:
        return False
    return sp.min_tokens == 0 or num_tokens >= sp.min_tokens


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


def sp_exit_gather(
    hidden_states: torch.Tensor, num_tokens: int, *, ephemeral: bool = False
) -> torch.Tensor:
    """g: all-gather the per-rank shards back to the full sequence along dim 0,
    then narrow to ``num_tokens`` (dropping the entry-scatter padding).
    An ``ephemeral`` result may be a view that the next SP collective or o_proj GEMM overwrites."""
    tp_group = get_parallel().tp_group
    tp_size = tp_group.world_size
    if tp_size == 1:
        return hidden_states[:num_tokens]
    hidden_states = hidden_states.contiguous()
    buffer = _custom_collective_buffer(shard=hidden_states) if ephemeral else None
    if buffer is not None:
        from sglang.kernels.ops.communication import sp_collective

        shape = (hidden_states.shape[0] * tp_size, *hidden_states.shape[1:])
        nbytes = hidden_states.numel() * hidden_states.element_size() * tp_size
        output = buffer.storage[:nbytes].view(hidden_states.dtype).view(shape)
        # A multicast copy of bits, so any dtype goes through as bf16 pairs.
        sp_collective.all_gather_direct(
            tp_size,
            hidden_states.view(torch.bfloat16),
            output.view(torch.bfloat16),
            output_mc_ptr=buffer.mc_ptr,
            tuning=_custom_collective_tuning(hidden_states),
        )
        return output[:num_tokens]
    output = hidden_states.new_empty(
        (hidden_states.shape[0] * tp_size, *hidden_states.shape[1:])
    )
    tp_group.all_gather_into_tensor(output, hidden_states)
    return output[:num_tokens]


def reduce_scatter_rows(partials: torch.Tensor) -> torch.Tensor:
    tp_group = get_parallel().tp_group
    tp_size = tp_group.world_size
    num_tokens = partials.shape[0]
    padded = ceil_align(num_tokens, tp_size)
    if padded != num_tokens:
        partials = torch.nn.functional.pad(partials, (0, 0, 0, padded - num_tokens))
    output = partials.new_empty((padded // tp_size, *partials.shape[1:]))
    staged = _reduce_scatter_input(
        rows=padded, width=partials[0].numel(), dtype=partials.dtype
    )
    if staged is None:
        tp_group.reduce_scatter_tensor(output, partials.contiguous())
        return output
    from sglang.kernels.ops.communication import sp_collective

    # Partials no GEMM wrote there are copied in (the BF16 expert layers).
    if staged.data_ptr() != partials.data_ptr():
        staged.copy_(partials.reshape(staged.shape))
    sp_collective.reduce_scatter_pull(
        tp_size,
        staged,
        output,
        input_mc_ptr=get_flags().sp.custom_collective_buffer.mc_ptr,
        tuning=_custom_collective_tuning(output),
    )
    return output


def _reduce_scatter_input(
    *, rows: int, width: int, dtype: torch.dtype
) -> Optional[torch.Tensor]:
    # ``[rows, width]`` of the SP collective buffer, where the pull reduce-scatter reads every rank's partials
    # through the switch (fp32 sum, the switch's own fixed order); None for NCCL.
    buffer = get_flags().sp.custom_collective_buffer
    nbytes = rows * width * dtype.itemsize
    if (
        buffer is None
        or dtype != torch.bfloat16
        or sp_num_tokens() > CUSTOM_COLLECTIVE_MAX_TOKENS
        or not 0 < nbytes <= buffer.storage.numel()
        or nbytes % (16 * get_parallel().tp_group.world_size)
    ):
        return None
    return buffer.storage[:nbytes].view(dtype).view(rows, width)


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
    if input_ids is None or not runs_sp(forward_mode, num_tokens=input_ids.shape[0]):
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

SYMM_MEM_FUSED_MIN_TOKENS = 8192


class SpCollective(enum.Enum):
    # One CUTLASS GEMM with the collective fused in; datacenter Blackwell only.
    CUTLASS = "cutlass"
    SYMM_MEM = "symm_mem"
    NCCL = "nccl"


def _workspace(min_size):
    return torch.distributed._symmetric_memory.get_symm_mem_workspace(
        get_parallel().tp_group.device_group.group_name, min_size=min_size
    )


def reserve_symm_mem_workspace(
    *, max_tokens: int, hidden_size: int, dtype: torch.dtype
) -> bool:
    """False unless all ranks have the fused ops. Collective; run before KV sizing, as graph capture cannot grow it."""
    # Agree first, so that either every rank enters the rendezvous or none does.
    if not _all_tp_ranks(_HAS_TORCH_SYMM_MEM_FUSED and max_tokens > 0):
        return False
    tp_group = get_parallel().tp_group
    rows_per_rank = ceil_align(max_tokens, tp_group.world_size) // tp_group.world_size
    _workspace(2 * rows_per_rank * hidden_size * dtype.itemsize)
    get_flags().sp.symm_mem_max_tokens = max_tokens
    return True


_CUSTOM_COLLECTIVE_THREADS = 512
# Estimated from NVLink bandwidth, not measured; sizes the buffer.
CUSTOM_COLLECTIVE_MAX_TOKENS = SYMM_MEM_FUSED_MIN_TOKENS - 1


class SpCollectiveBuffer:
    """Symmetric memory the custom-AR SP collectives land in. Collective; allocate before KV sizing."""

    def __init__(self, *, max_tokens: int, hidden_size: int, dtype: torch.dtype):
        tp_size = get_parallel().tp_group.world_size
        rows_per_rank = ceil_align(max_tokens, tp_size) // tp_size
        self.shard_bytes = rows_per_rank * hidden_size * dtype.itemsize
        # A plain tensor even under inference mode: the collectives' ops mutate it.
        with torch.inference_mode(False):
            self.storage, self._handle = tp_symm_mem_zeros(
                (tp_size * self.shard_bytes,),
                dtype=torch.uint8,
                what="the SP collective buffer",
            )
        bases = self._handle.buffer_ptrs
        offset = self.storage.data_ptr() - bases[self._handle.rank]
        mc_base = self._handle.multicast_ptr
        self.mc_ptr = mc_base + offset if mc_base else 0


def reserve_custom_collectives(*, hidden_size: int, dtype: torch.dtype) -> bool:
    """Reduce-scatters sum in fp32 in the switch's fixed order; False keeps NCCL. Collective; run before KV sizing."""
    from sglang.kernels.ops.communication import sp_collective
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    comm = get_parallel().tp_group.ca_comm
    if (
        not isinstance(comm, CustomAllReduceV2)
        or comm.disabled
        or not (comm.pull_enabled and comm.has_multicast)
    ):
        return False
    buffer = SpCollectiveBuffer(
        max_tokens=CUSTOM_COLLECTIVE_MAX_TOKENS, hidden_size=hidden_size, dtype=dtype
    )
    if not _all_tp_ranks(buffer.mc_ptr != 0):
        return False
    sp_collective.register_comm(comm.obj)
    get_flags().sp.custom_collective_buffer = buffer
    return True


def _custom_collective_buffer(*, shard: torch.Tensor) -> Optional[SpCollectiveBuffer]:
    # ``shard``: one rank's rows. None for NCCL: also past the small path under the 2,304 rows the pooler splits from.
    buffer = get_flags().sp.custom_collective_buffer
    nbytes = shard.numel() * shard.element_size()
    if (
        buffer is None
        or not 0 < nbytes <= buffer.shard_bytes
        or nbytes % 16
        or shard.data_ptr() % 16
        or CUSTOM_COLLECTIVE_MAX_TOKENS < sp_num_tokens()
        and shard.shape[0] < 2304
    ):
        return None
    return buffer


def _custom_collective_tuning(shard: torch.Tensor):
    from sglang.kernels.ops.communication import sp_collective

    num_vecs = shard.numel() * shard.element_size() // 16
    num_blocks = -(-num_vecs // _CUSTOM_COLLECTIVE_THREADS)
    # The pull plane's per-block semaphores bound the grid.
    max_blocks = get_parallel().tp_group.ca_comm.config.num_pull_blocks
    return sp_collective.Tuning(min(max_blocks, num_blocks), _CUSTOM_COLLECTIVE_THREADS)


def _all_tp_ranks(ok: bool) -> bool:
    flag = torch.tensor([int(ok)], dtype=torch.int32, device="cpu")
    torch.distributed.all_reduce(
        flag,
        op=torch.distributed.ReduceOp.MIN,
        group=get_parallel().tp_group.cpu_group,
    )
    return bool(flag.item())


def tp_symm_mem_zeros(
    shape: tuple[int, ...], *, dtype: torch.dtype, what: str
) -> tuple[torch.Tensor, torch.distributed._symmetric_memory._SymmetricMemory]:
    symm_mem = torch.distributed._symmetric_memory
    tensor, error = None, None
    try:
        tensor = symm_mem.empty(
            shape,
            dtype=dtype,
            device=torch.device("cuda", torch.cuda.current_device()),
        ).zero_()
    except Exception as exc:
        error = exc
    if not _all_tp_ranks(error is None):
        failed_on = "another TP rank" if error is None else "this TP rank"
        raise RuntimeError(
            f"Allocating {what} in Torch symmetric memory failed on {failed_on}."
        ) from error
    handle = symm_mem.rendezvous(
        tensor, get_parallel().tp_group.device_group.group_name
    )
    return tensor, handle


def copy_engine_gather_eligible(*, num_tokens: int) -> bool:
    return SYMM_MEM_FUSED_MIN_TOKENS <= num_tokens <= get_flags().sp.symm_mem_max_tokens


def copy_engine_all_gather(
    shard: torch.Tensor,
    *,
    num_tokens: int,
    streams: tuple[torch.cuda.Stream, torch.cuda.Stream],
    rest: Optional[Callable[[], torch.Tensor]] = None,
) -> tuple[torch.Tensor, tuple[torch.cuda.Stream, int, int]]:
    # Bitwise ``sp_exit_gather`` by copy-engine pulls; collective, wait on ``streams[1]`` to read. Also
    # (``streams[0]``, first row, rows): the rows, wrapping past the last shard, that are there once it is done.
    # ``shard`` may be this rank's first rows alone: ``rest()`` then gives the others, and runs under their pulls.
    tp_size = get_parallel().tp_group.world_size
    rows = ceil_align(num_tokens, tp_size) // tp_size
    shape = (rows, *shard.shape[1:])
    workspace = _workspace(rows * shard[0].numel() * shard.element_size())
    rank, world_size = workspace.rank, workspace.world_size
    # Peers may still be reading this rank's previous workspace contents.
    workspace.barrier(channel=0)
    output = shard.new_empty((rows * world_size, *shape[1:]))
    early = world_size * 3 // 4
    start = 0
    while shard is not None:
        head, stop = start, start + shard.shape[0]
        workspace.get_buffer(rank, shape, shard.dtype)[start:stop].copy_(shard)
        # Peers read these rows only behind this barrier; a rank writes them while its first rows are read.
        workspace.barrier(channel=1)
        streams[0].wait_stream(torch.cuda.current_stream())
        for step in range(1, world_size):
            # The second stream takes late shards of the last rows only: ``head`` rows of every shard are on the first.
            late = stop == rows and step >= early
            if late and step == early:
                streams[1].wait_stream(streams[0])
            # Staggered sources spread pulls over the peers' links; pulls side by side measured slower on H200.
            source = (rank + step) % world_size
            with torch.cuda.stream(streams[late]):
                output[source * rows :][start:stop].copy_(
                    workspace.get_buffer(source, shape, shard.dtype)[start:stop]
                )
        output[rank * rows :][start:stop].copy_(shard)
        start, shard = stop, rest() if stop < rows else None
    landed = (streams[0], rank * rows, early * rows + head)
    return output[:num_tokens], landed


class ExpertPushBuffer:
    """Symm-mem rows: all ranks' gathered SP experts store this rank's route outputs. Collective; before KV sizing."""

    def __init__(
        self, *, max_tokens: int, top_k: int, hidden_size: int, dtype: torch.dtype
    ):
        tp_size = get_parallel().tp_group.world_size
        rows_per_rank = ceil_align(max_tokens, tp_size) // tp_size
        # Zeroed, so rows that no route reaches (padding tokens) stay finite.
        self.rows, self._handle = tp_symm_mem_zeros(
            (rows_per_rank * top_k, hidden_size),
            dtype=dtype,
            what="the expert push rows",
        )
        bases = self._handle.buffer_ptrs
        offset = self.rows.data_ptr() - bases[self._handle.rank]
        self.peer_rows = torch.tensor(
            [base + offset for base in bases],
            dtype=torch.int64,
            device=self.rows.device,
        )

    def barrier(self) -> None:
        # Waits, on the current stream, until every rank's stores before it landed.
        self._handle.barrier(channel=0)


class MatmulInputExchange:
    """A row-parallel SP matmul + reduce-scatter that moves the ``[M, K]`` inputs. Collective; before KV sizing."""

    def __init__(
        self, *, max_tokens: int, shards_shape: tuple[int, int, int], dtype: torch.dtype
    ):
        tp_size = get_parallel().tp_group.world_size
        rows_per_rank = ceil_align(max_tokens, tp_size) // tp_size
        _, in_features, hidden_size = shards_shape
        self._slots, self._handle = tp_symm_mem_zeros(
            (tp_size, rows_per_rank, in_features),
            dtype=dtype,
            what="the matmul input exchange slots",
        )
        self._operands = torch.tensor(self._handle.buffer_ptrs, device="cuda")
        self._shards, self._shard_handle = tp_symm_mem_zeros(
            shards_shape, dtype=dtype, what="the matmul input exchange weights"
        )
        self._weights: list[torch.Tensor] = []
        self._full = self._shards.new_empty((tp_size * in_features, hidden_size))
        self._stream = torch.cuda.Stream()
        self._layer = -1
        self._joined = True

    def stage(self, weights: list[torch.Tensor]) -> None:
        """``weights``: this rank's ``[N, K]`` shards; an update skipping ``post_load_weights`` leaves it stale."""
        self._weights = weights
        for layer, weight in enumerate(weights):
            self._shards[layer].copy_(weight.t())
        torch.cuda.synchronize()

    def prefetch(self, layer: int, after: Optional[torch.cuda.Stream] = None) -> None:
        """Start pulling ``layer``'s weight into ``_full`` behind ``after``; ``join`` it in the same graph segment."""
        handle, shards = self._shard_handle, self._shards
        rank, tp_size, block = handle.rank, handle.world_size, shards.shape[1]
        self._stream.wait_stream(after or torch.cuda.current_stream())
        with torch.cuda.stream(self._stream):
            for step in range(tp_size):
                source = (rank + step) % tp_size
                self._full[source * block : (source + 1) * block].copy_(
                    handle.get_buffer(source, shards.shape, shards.dtype)[layer]
                )
        self._layer, self._joined = layer, False

    def join(self) -> None:
        if not self._joined:
            torch.cuda.current_stream().wait_stream(self._stream)
            self._joined = True

    def __call__(self, x: torch.Tensor, weight: torch.Tensor, *gate) -> torch.Tensor:
        """This rank's ``[M / tp, N]`` rows of the rank sum of ``x @ weight.T``, staged ``weight``; tp divides ``M``."""
        handle = self._handle
        rank, tp_size = handle.rank, handle.world_size
        rows = x.shape[0] // tp_size
        shape = (rows, tp_size * x.shape[1])
        layer = next((i for i, w in enumerate(self._weights) if w is weight), None)
        if layer is None:
            # Before the barrier and rank-uniform: every rank raises, none hangs.
            raise RuntimeError(
                "MatmulInputExchange: this weight was never staged (post_load_weights did not run); "
                "restart with SGLANG_ENABLE_MUSE_SPARK_SP_INPUT_EXCHANGE=0."
            )
        # Every owner has read its slots of the previous call.
        handle.barrier(channel=0)
        if self._layer != layer:
            # The first layer, or one whose predecessor started no prefetch: pull under the pushes.
            self.prefetch(layer)
        self._layer = -1
        from sglang.kernels.ops.communication import sp_collective

        blocks = 2 * torch.cuda.get_device_properties(x.device).multi_processor_count
        # gate: the output gate and its norm's eps; the push norms and gates the rows.
        gate = gate or (None, 0.0)
        sp_collective.push_columns(tp_size, x, self._operands, rank, blocks, *gate)
        # Every rank's rows have landed in every owner's slots.
        handle.barrier(channel=0)
        self.join()
        return torch.mm(handle.get_buffer(rank, shape, x.dtype), self._full)


def sp_fused_matmul_eligible(linear, *, num_tokens: int) -> bool:
    """Whether the pinned fused matmul+collective path applies; depends only on rank-uniform inputs."""
    collective = linear.sp_collective
    if collective is SpCollective.NCCL or linear.bias is not None:
        return False
    if collective is SpCollective.SYMM_MEM and not (
        SYMM_MEM_FUSED_MIN_TOKENS <= num_tokens <= get_flags().sp.symm_mem_max_tokens
    ):
        return False
    if collective is not SpCollective.CUTLASS and not _HAS_TORCH_SYMM_MEM_FUSED:
        return False
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    if not isinstance(linear.quant_method, UnquantizedLinearMethod):
        return False
    return linear.weight.dtype in (torch.bfloat16, torch.float16)


def stage_g_input(linear, like):
    # Collective: this rank's workspace rows for the shard ``linear`` gathers next, or None; written there, it is not copied there.
    if not (
        get_forward().sp_active
        and linear.sp_collective is SpCollective.SYMM_MEM
        and sp_fused_matmul_eligible(linear, num_tokens=sp_num_tokens())
    ):
        return None
    workspace = _workspace(like.nbytes)
    workspace.barrier(channel=0)
    return workspace.get_buffer(workspace.rank, like.shape, like.dtype)


def _symm_mem_g_matmul(shard, weight_t):
    # torch's fused_all_gather_matmul without A, launch for launch; rows ``stage_g_input`` gave are in place already.
    workspace = _workspace(shard.nbytes)
    rank, world_size = workspace.rank, workspace.world_size
    own = workspace.get_buffer(rank, shard.shape, shard.dtype)
    if shard.data_ptr() != own.data_ptr():
        workspace.barrier(channel=0)
        own.copy_(shard)
    workspace.barrier(channel=1)
    here = torch.accelerator.current_stream()
    side = torch.distributed._symmetric_memory._get_backend_stream()
    side.wait_stream(here)
    shards = shard.new_empty((world_size, *shard.shape))
    output = weight_t.new_empty((world_size, shard.shape[0], weight_t.shape[1]))
    torch.mm(shard, weight_t, out=output[rank])
    for step in range(1, world_size):
        source = (rank + step) % world_size
        with side if step % 2 else here:
            shards[source].copy_(workspace.get_buffer(source, shard.shape, shard.dtype))
            torch.mm(shards[source], weight_t, out=output[source])
    here.wait_stream(side)
    workspace.barrier(channel=0)
    return output.flatten(0, 1)


def column_parallel_g_matmul(
    linear, input_parallel: torch.Tensor, bias
) -> torch.Tensor:
    """Megatron SP g for a ColumnParallelLinear participant (qkv / gate_up).

    The input is this rank's sequence shard ``[M_pad/tp, K]``; all-gather it back
    to the full sequence, matmul, and narrow to the real token count (recorded at
    the entry scatter). Eligible Muse Spark layers use one CUTLASS GEMM with
    tile-gated all-gather on Blackwell and the Torch symmetric-memory pipeline on
    Hopper; other models retain their existing implementation.
    """
    num_tokens = sp_num_tokens()
    if sp_fused_matmul_eligible(linear, num_tokens=num_tokens):
        if linear.sp_collective is SpCollective.CUTLASS:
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
        if linear.sp_collective is SpCollective.SYMM_MEM:
            output = _symm_mem_g_matmul(input_parallel.contiguous(), linear.weight.t())
            return output[:num_tokens]
        group_name = get_parallel().tp_group.device_group.group_name
        _, mm_outputs = torch.ops.symm_mem.fused_all_gather_matmul(
            input_parallel.contiguous(),
            [linear.weight.t()],
            gather_dim=0,
            group_name=group_name,
        )
        return mm_outputs[0][:num_tokens]
    gathered = sp_exit_gather(input_parallel, num_tokens=num_tokens, ephemeral=True)
    return linear.quant_method.apply(linear, gathered, bias)


def row_parallel_gbar_matmul(linear, input_: torch.Tensor, bias, *gate) -> torch.Tensor:
    """Megatron SP g-bar for a RowParallelLinear participant (o_proj / down).

    Computes ``input_ @ weight.T`` and reduce-scatters (sum) the result across the
    TP group along dim 0, leaving this rank's ``[M_pad/tp, h]`` shard. The token
    dim is padded to a multiple of tp_size (padding rows are zeros, dropped by the
    exit gather). Eligible Muse Spark layers use one CUTLASS GEMM with a
    multicast reduce-scatter epilogue on Blackwell,
    the input exchange or the Torch fused op on Hopper;
    other models retain their existing path.
    """
    tp_size = linear.tp_group.world_size if linear.tp_group is not None else 1
    x = input_.contiguous()
    num_tokens = x.shape[0]
    padded = ceil_align(num_tokens, tp_size)
    if padded != num_tokens:
        x = torch.nn.functional.pad(x, (0, 0, 0, padded - num_tokens))
    if sp_fused_matmul_eligible(linear, num_tokens=num_tokens):
        if linear.sp_collective is SpCollective.CUTLASS:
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
        if linear.sp_input_exchange is not None:
            return linear.sp_input_exchange(x, linear.weight, *gate)
        group_name = get_parallel().tp_group.device_group.group_name
        return torch.ops.symm_mem.fused_matmul_reduce_scatter(
            x,
            linear.weight.t(),
            "sum",
            scatter_dim=0,
            group_name=group_name,
        )
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    partials = None
    if bias is None and isinstance(linear.quant_method, UnquantizedLinearMethod):
        partials = _reduce_scatter_input(
            rows=padded, width=linear.weight.shape[0], dtype=x.dtype
        )
    if partials is None:
        return reduce_scatter_rows(linear.quant_method.apply(linear, x, bias))
    return reduce_scatter_rows(linear.quant_method.apply_into(linear, x, partials))
