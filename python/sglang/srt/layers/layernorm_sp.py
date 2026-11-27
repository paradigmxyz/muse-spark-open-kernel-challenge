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


def sp_gather_rows(hidden_states: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """``rows`` of the sequence-sharded ``hidden_states``: every rank sends a candidate for each row, and each
    row is taken from the rank that holds it, so the values are copies."""
    tp_group = get_parallel().tp_group
    shard = hidden_states.shape[0]
    sent = hidden_states[(rows - tp_group.rank_in_group * shard).clamp(0, shard - 1)]
    out = sent.new_empty((tp_group.world_size, *sent.shape))
    tp_group.all_gather_into_tensor(out.view(-1, *sent.shape[1:]), sent)
    return out[rows // shard, torch.arange(rows.numel(), device=rows.device)]


def maybe_exit_gather(
    *,
    hidden_states: torch.Tensor,
    hidden_states_before_norm: Optional[torch.Tensor],
    input_ids: Optional[torch.Tensor],
    forward_mode,
    by_rows: bool = False,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Undo the sequence sharding before the LM head, and leave the region.

    No-op unless this forward runs SP. The token count comes from ``input_ids``
    and the predicate from ``runs_sp``, so this stays correct on CUDA graph
    replay, where the writes made inside the captured region do not re-execute.
    With ``by_rows``, ``hidden_states`` stays sharded for ``sp_gather_rows``.
    """
    if not runs_sp(forward_mode) or input_ids is None:
        return hidden_states, hidden_states_before_norm
    num_tokens = input_ids.shape[0]
    for gather in _row_weight_gathers:
        gather.join()  # the next forward's first weight, inside this capture
    if not by_rows:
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
    depends only on static layer properties and the token count, both identical
    across TP ranks (on graph replay, the captured bucket's count).
    """
    if sp_num_tokens() < getattr(linear, "_sp_fused_min_tokens", 0):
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
        piece = getattr(linear, "_sp_ag_piece_rows", 0)
        if piece and input_parallel.shape[0] > piece:
            group = get_parallel().tp_group.device_group
            return sp_ag_pieces(group, input_parallel).matmul(input_parallel.contiguous(), linear.weight, piece)[
                :num_tokens]
        group_name = get_parallel().tp_group.device_group.group_name
        _, mm_outputs = torch.ops.symm_mem.fused_all_gather_matmul(
            input_parallel.contiguous(),
            [linear.weight.t()],
            gather_dim=0,
            group_name=group_name,
            return_A=False,
        )
        return mm_outputs[0][:num_tokens]
    nvls = sp_nvls("all_gather", input_parallel, input_parallel.shape[0] * get_parallel().tp_group.world_size)
    if nvls is not None:
        gathered = nvls[0].all_gather(input_parallel.contiguous(), nvls[1])[:num_tokens]
    else:
        gathered = sp_exit_gather(input_parallel, num_tokens=num_tokens)
    return linear.quant_method.apply(linear, gathered, bias)


class SPNvlsCollectives:
    """Token-shard all-gather and reduce-scatter on CustomAllReduceV2's NVLS plane; one multicast buffer holds the
    gathered input, then the row-parallel partial sums (each kernel's entry and exit barriers order the ranks)."""

    def __init__(self, comm, rows: int, hidden: int):
        import torch.distributed._symmetric_memory as symm_mem

        _ops().register_comm(comm.obj)
        self.world, self.hidden = comm.world_size, hidden
        self.buf = symm_mem.empty((rows, hidden), dtype=torch.bfloat16, device="cuda")
        self.mc = symm_mem.rendezvous(self.buf, get_parallel().tp_group.device_group.group_name).multicast_ptr

    def all_gather(self, x: torch.Tensor, tuning) -> torch.Tensor:
        out = self.buf[: x.shape[0] * self.world]
        return _ops().all_gather_direct(self.world, x, out, output_mc_ptr=self.mc, tuning=tuning)

    def matmul_reduce_scatter(self, linear, x: torch.Tensor, bias, tuning) -> torch.Tensor:
        full = linear.quant_method.apply_into(linear, x, self.buf[: x.shape[0]], bias)
        out = full.new_empty((x.shape[0] // self.world, full.shape[1]))
        return _ops().reduce_scatter_pull(self.world, full, out, input_mc_ptr=self.mc, tuning=tuning)


_sp_nvls: list = []  # the last is the largest; captured graphs hold the earlier ones' addresses
_sp_nvls_ids: list = []  # the same for the route ids


def _ops():
    from sglang.kernels.ops.communication import sp_collective

    return sp_collective


def _nvls_buffer(pool: list, rows: int, width: int) -> Optional[SPNvlsCollectives]:
    """The prefill graphs' warmup runs the largest shape first, so the first buffer serves every captured shape."""
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import CustomAllReduceV2

    if not pool or pool[-1].buf.shape[0] < rows or pool[-1].hidden != width:
        comm = get_parallel().tp_group.ca_comm
        if not (isinstance(comm, CustomAllReduceV2) and not comm.disabled and comm.has_multicast
                and comm.pull_enabled) or torch.cuda.is_current_stream_capturing():
            return None
        pool.append(SPNvlsCollectives(comm, rows, width))
    return pool[-1]


def sp_nvls(kind: str, x: torch.Tensor, num_tokens: int, hidden: Optional[int] = None):
    """(SPNvlsCollectives, tuning) when sp_collective's table picks the NVLS kernel for these bf16 rows, else None."""
    hidden = hidden or x.shape[-1]
    world = get_parallel().tp_group.world_size
    dispatch = _ops().get_dispatch(kind, world, hidden, num_tokens, x.device)
    if x.dtype != torch.bfloat16 or dispatch is None or dispatch.strategy not in ("direct", "pull"):
        return None
    nvls = _nvls_buffer(_sp_nvls, num_tokens, hidden)
    return None if nvls is None else (nvls, dispatch.tuning)


def sp_gather_route_ids(ids: torch.Tensor) -> Optional[torch.Tensor]:
    """The MoE's route ids [rows, top_k] from every rank by a bitwise multimem gather."""
    world = get_parallel().tp_group.world_size
    x = ids.contiguous().view(ids.shape[0], -1).view(torch.bfloat16)
    nvls = _nvls_buffer(_sp_nvls_ids, x.shape[0] * world, x.shape[1]) if world > 1 and x.shape[1] % 8 == 0 else None
    if nvls is None:
        return None
    return nvls.all_gather(x, _ops().Tuning(8, 256)).view(ids.dtype).view(-1, ids.shape[1])


class SPRowWeightGather:
    """g-bar without the reduce-scatter: copy engines pull a layer's weight [N, K] from the peers two layers ahead
    (static, no sync); the input is all-to-alled, one GEMM. sp_prefetch_row_weights: joins a pull, starts the next."""

    def __init__(self, linears, group, min_tokens: int):
        import torch.distributed._symmetric_memory as symm_mem

        w = linears[0].weight
        self.slots = symm_mem.empty((len(linears), *w.shape), dtype=w.dtype, device=w.device)
        handle = symm_mem.rendezvous(self.slots, group.device_group)
        for i, linear in enumerate(linears):
            self.slots[i].copy_(linear.weight)
            linear.weight.data = self.slots[i]
            linear._sp_weight_gather = (self, i)
        self.rank, self.world = handle.rank, handle.world_size
        self.ptrs, self.group, self.min_tokens = list(handle.buffer_ptrs), group, min_tokens
        # Layer i uses buffer i % nb, which must differ from its two successors' (across the wrap to layer 0, 1).
        self.nb = next(n for n in range(3, 9) if len(linears) % n != 1)
        self.full = w.new_empty((self.nb, w.shape[0], w.shape[1] * self.world))
        self.streams = [torch.cuda.Stream() for _ in range(2)]
        self.held, self.unjoined, self.next = [None] * self.nb, set(), None
        handle.barrier(channel=0)
        self._pull(0)
        self._pull(1 % len(linears))
        self.join()
        _row_weight_gathers.append(self)

    def _pull(self, i: int) -> None:
        from cuda.bindings import runtime as rt

        n, k = self.slots.shape[1:]
        row = k * self.slots.element_size()
        for s in self.streams:
            s.wait_stream(torch.cuda.current_stream())  # after the GEMM that last read the buffer
        for j in range(self.world):
            src = (self.rank + j) % self.world
            (err,) = rt.cudaMemcpy2DAsync(
                self.full[i % self.nb].data_ptr() + src * row, row * self.world, self.ptrs[src] + i * n * row, row, row,
                n, rt.cudaMemcpyKind.cudaMemcpyDeviceToDevice, self.streams[j % len(self.streams)].cuda_stream)
            if err != rt.cudaError_t.cudaSuccess:
                raise RuntimeError(f"SP weight gather copy failed: {err}")
        self.held[i % self.nb] = i
        self.unjoined.add(i)

    def join(self) -> None:
        if self.unjoined:
            for s in self.streams:
                torch.cuda.current_stream().wait_stream(s)
            self.unjoined.clear()

    def prefetch(self) -> None:
        if self.next is not None:
            _advance_eager(self, self.next)
            self.next = None

    def a2a(self, x: torch.Tensor, i: int, ce: bool = False):
        """Layer i's all-to-all'd input [M / tp, K] (ce: by row chunks on the copy engines) and whole weight [N, K]."""
        if self.held[i % self.nb] != i or i in self.unjoined:
            _sync_eager(self, i)
        self.next = i
        if ce:
            return sp_ce_a2a(self.group.device_group, x), self.full[i % self.nb]
        y = x.new_empty((self.world, x.shape[0] // self.world, x.shape[1]))
        self.group.all_to_all_single(y.view(-1), x.view(-1))
        return torch.cat(y.unbind(0), dim=1), self.full[i % self.nb]  # cat: faster than a transpose copy (H200)


_row_weight_gathers: list = []


from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import eager_on_graph


# Graph breaks: the copies stay out of segment graphs (dedup cannot update 2D memcpy nodes), on the gather's streams.
@eager_on_graph
def _sync_eager(gather: SPRowWeightGather, i: int) -> None:
    if gather.held[i % gather.nb] != i:
        gather._pull(i)
    gather.join()


@eager_on_graph
def _advance_eager(gather: SPRowWeightGather, i: int) -> None:
    gather.join()  # layer i + 1's weight, pulled during layer i - 1
    gather._pull((i + 2) % len(gather.slots))


def sp_prefetch_row_weights() -> None:
    for gather in _row_weight_gathers:
        gather.prefetch()


def sp_row_weight_input(linear, x: torch.Tensor):
    """(all-to-all'd input, whole weight) of an SPRowWeightGather g-bar, or None."""
    g = getattr(linear, "_sp_weight_gather", None)
    if g is None or x.shape[0] < g[0].min_tokens:
        return None
    pad = -x.shape[0] % g[0].world
    x = torch.nn.functional.pad(x, (0, 0, 0, pad)) if pad else x.contiguous()
    return g[0].a2a(x, g[1], x.dtype == torch.bfloat16)


class SPMulticastGather:
    """Copy-engine token-shard all-gather into an NVLS multicast buffer; callers order reads before the next writes."""

    def __init__(self, group, rows: int, width: int):
        import torch.distributed._symmetric_memory as symm_mem

        self.name, self.rank, self.world, self.rows = group.group_name, group.rank(), group.size(), rows
        self.x = symm_mem.empty((self.world * rows, width), dtype=torch.bfloat16, device="cuda")
        self.handle = symm_mem.rendezvous(self.x, self.name)
        self.ok = bool(self.handle.multicast_ptr)
        self.stream, self.keep = torch.cuda.Stream(), []

    def put(self, src: torch.Tensor, row: int, rows: int) -> None:
        """Send rows [row, row + len(src)) of this rank's shard of rows, after the current stream's work."""
        self.stream.wait_stream(torch.cuda.current_stream())
        self.keep.append(src)
        with torch.cuda.stream(self.stream):
            off = (self.rank * rows + row) * src[0].numel() * src.element_size()
            torch.ops.symm_mem.memcpy_to_multicast_(self.x, src, off, self.name)

    def finish(self, rows: int):
        """Barrier after the last copy on the side stream; returns every rank's rows and a callback to wait for them."""
        cur = torch.cuda.current_stream()
        self.stream.wait_stream(cur)
        with torch.cuda.stream(self.stream):
            self.handle.barrier(channel=0)

        def rows_ready():
            cur.wait_stream(self.stream)
            self.keep.clear()

        return self.x[:self.world * rows], rows_ready


_mc_gathers: list = []  # graphs hold the addresses of earlier ones


def sp_multicast_gather(group, rows: int, width: int) -> Optional[SPMulticastGather]:
    if not _mc_gathers or _mc_gathers[-1].rows < rows:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Warm up the multicast token gather before CUDA graph capture")
        _mc_gathers.append(SPMulticastGather(group, max(rows, 16384 // group.size()), width))
    return _mc_gathers[-1] if _mc_gathers[-1].ok else None


class SPAllGatherPieces:
    """all_gather(x) @ W.T by GEMMs over pieces of <= `piece` rows, not per shard (shards can miss full-wave tiles)."""

    def __init__(self, group, rows: int, k: int, dtype):
        import torch.distributed._symmetric_memory as symm_mem

        self.rank, self.world, self.rows = group.rank(), group.size(), rows
        self.buf = symm_mem.empty((self.world * rows, k), dtype=dtype, device="cuda")
        self.handle = symm_mem.rendezvous(self.buf, group.group_name)
        self.stream = torch.cuda.Stream()
        self.events = [torch.cuda.Event() for _ in range(self.world)]

    def matmul(self, x: torch.Tensor, weight: torch.Tensor, piece: int) -> torch.Tensor:
        r, w, rank = x.shape[0], self.world, self.rank
        t, cur = w * r, torch.cuda.current_stream()
        out = x.new_empty((t, weight.shape[0]))
        self.handle.barrier(channel=0)  # every peer has copied this rank's previous shard
        self.buf[:r].copy_(x)
        self.handle.barrier(channel=1)  # every shard is published
        self.stream.wait_stream(cur)
        with torch.cuda.stream(self.stream):
            for i in range(1, w):
                src = self.handle.get_buffer((rank + i) % w, (r, x.shape[1]), x.dtype)
                self.buf[i * r:(i + 1) * r].copy_(src)
                self.events[i].record()
        wrap = (w - rank) % w * r  # ring row of global row 0
        for a, b in _ag_piece_bounds(t, r, piece):
            if (b - 1) // r:
                cur.wait_event(self.events[(b - 1) // r])
            g = (rank * r + a) % t
            if a < wrap < b:
                y = torch.mm(self.buf[a:b], weight.t())
                out[g:].copy_(y[:wrap - a])
                out[:b - wrap].copy_(y[wrap - a:])
            else:
                torch.mm(self.buf[a:b], weight.t(), out=out[g:g + b - a])
        cur.wait_stream(self.stream)
        return out


def _ag_piece_bounds(t: int, r: int, piece: int) -> list:
    """Equal pieces of <= `piece` of t ring-ordered rows; the first inside the local shard (r rows)."""
    n = -(-t // piece)
    bounds = [(t * i // n, t * (i + 1) // n) for i in range(n)]
    if bounds[0][1] > r:
        rest = t - r
        m = -(-rest // piece)
        bounds = [(0, r)] + [(r + rest * i // m, r + rest * (i + 1) // m) for i in range(m)]
    return bounds


_ag_pieces: list = []  # graphs hold the addresses of earlier ones


def sp_ag_pieces(group, x: torch.Tensor) -> SPAllGatherPieces:
    if not _ag_pieces or _ag_pieces[-1].rows < x.shape[0] or _ag_pieces[-1].buf.shape[1] != x.shape[1]:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Warm up the pieced all-gather matmul before CUDA graph capture")
        _ag_pieces.append(SPAllGatherPieces(group, x.shape[0], x.shape[1], x.dtype))
    return _ag_pieces[-1]


class SPChunkA2A:
    """Copy-engine all-to-all in sp_row_chunks, a barrier per chunk; a2a[r0:r1] waits: [r1 - r0, W K] (j at j K)."""

    def __init__(self, group, rows: int, k: int):
        import torch.distributed._symmetric_memory as symm_mem

        self.rank, self.world, self.rows = group.rank(), group.size(), rows
        self.x = symm_mem.empty((self.world, rows, k), dtype=torch.bfloat16, device="cuda")
        self.handle = symm_mem.rendezvous(self.x, group.group_name)
        self.peers = [self.handle.get_buffer(d, self.x.shape, self.x.dtype) for d in range(self.world)]
        self.stream = torch.cuda.Stream()

    def send(self, x: torch.Tensor):
        """x: this rank's [W R, k]; rank d gets its rows [d R, (d + 1) R)."""
        r = x.shape[0] // self.world
        self.chunks, self.done, self.src, self.shape = sp_row_chunks(r), [], x, (r, self.world * x.shape[1])
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):  # one stream: chunk 0 first (more streams measured slower)
            for r0, r1 in self.chunks:
                for j in range(1, self.world + 1):
                    d = (self.rank + j) % self.world
                    self.peers[d][self.rank, r0:r1].copy_(x[d * r + r0:d * r + r1])
                self.handle.barrier(channel=1)  # channel 0: the multicast gather's, maybe concurrent
                self.done.append(torch.cuda.Event())
                self.done[-1].record()
        return self

    def __getitem__(self, rows: slice) -> torch.Tensor:
        torch.cuda.current_stream().wait_event(self.done[self.chunks.index((rows.start, rows.stop))])
        return torch.cat(self.x[:, rows].unbind(0), dim=1)  # cat: as a2a's (same bytes)


_ce_a2as: list = []  # graphs hold the addresses of earlier ones


def sp_ce_a2a(group, x: torch.Tensor) -> SPChunkA2A:
    if not _ce_a2as or _ce_a2as[-1].rows < x.shape[0] // group.size() or _ce_a2as[-1].x.shape[2] != x.shape[1]:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Warm up the copy-engine all-to-all before CUDA graph capture")
        _ce_a2as.append(SPChunkA2A(group, max(x.shape[0], 16384) // group.size(), x.shape[1]))
    return _ce_a2as[-1].send(x)


def sp_row_chunks(rows: int) -> list:
    """Producer row chunks: >= 256 rows keep the GEMM / norm kernels' large-M choices (bitwise equal to one call).
    From 1542 rows the first and last are half size (> 256 rows: 256 take the decode norm policy): nothing hides the
    first all-to-all or the last multicast send."""
    w = [0, 1, 3, 5, 6] if rows >= 1542 else list(range(max(1, min(3, rows // 256)) + 1))
    return [(rows * a // w[-1], rows * b // w[-1]) for a, b in zip(w, w[1:])]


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
    gather = getattr(linear, "_sp_weight_gather", None)
    if gather is not None and num_tokens >= gather[0].min_tokens:
        y, w = gather[0].a2a(x, gather[1])
        return torch.mm(y, w.t())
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
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    unquant = isinstance(linear.quant_method, UnquantizedLinearMethod)
    nvls = sp_nvls("reduce_scatter", x, padded, linear.weight.shape[0]) if unquant else None
    if nvls is not None:
        return nvls[0].matmul_reduce_scatter(linear, x, bias, nvls[1])
    full = linear.quant_method.apply(linear, x, bias)
    output = full.new_empty((padded // tp_size, *full.shape[1:]))
    get_parallel().tp_group.reduce_scatter_tensor(output, full)
    return output
