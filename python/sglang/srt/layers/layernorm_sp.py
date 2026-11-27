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
import logging
from typing import Optional

import torch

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

# Hopper runs SP on prefill extends above the custom all-reduce's range only. Below it stock's two all-reduces
# are low-latency single kernels and SP's four collectives cost more than the replicated work they split; above
# it stock's all-reduces are NCCL too, carrying the bytes of SP's all-gathers and reduce-scatters.
# A prefill bucket boundary, so a raw count and its bucket always agree on the side they fall.
_HOPPER_SP_MIN_TOKENS = 1280


class _SPForwardState:
    """Real (unpadded) token count of the current SP forward.

    An instance attribute, not a ForwardFlags int slot: this is read inside
    torch.compile-traced linear code, where dynamo gives an attribute-source int
    automatic-dynamic, while a dict-slot int recompiles per sequence length.
    """

    num_tokens: int = 0
    # Muse Spark TP8/EP8 on Hopper, which has no CUTLASS collectives or FlashInfer A2A.
    hopper: bool = False
    # Hopper: the stream the projections' collectives run on (created on first use).
    side_stream: Optional[torch.cuda.Stream] = None
    # Hopper: the next qkv input gathered ahead (QkvPrefetch.publish): its pointer and
    # shape, the gathered rows and an event per qkv piece; taken by _hopper_g_matmul.
    pregathered: Optional[tuple] = None


_sp_state = _SPForwardState()


def is_muse_spark_architecture(architecture: Optional[str]) -> bool:
    return architecture in MUSE_SP_ARCHITECTURES


def initialize_layernorm_sp(*, model_config) -> None:
    """Materialize ``flags.sp.enabled``; runs once per worker after distributed
    setup, alongside ``initialize_dp_attention``."""
    architectures = model_config.hf_config.architectures
    parallel = get_parallel()
    get_flags().sp.enabled = bool(
        parallel.enable_layernorm_sp
        and architectures
        and architectures[0] in SP_SUPPORTED_ARCHITECTURES
    )
    _sp_state.hopper = bool(
        not get_flags().sp.enabled
        and architectures
        and is_muse_spark_architecture(architectures[0])
        and parallel.tp_size == 8
        and parallel.moe_ep_size == 8
        and not parallel.attn_dp_enabled
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] == 9
    )


def layernorm_sp_enabled() -> bool:
    return get_flags().sp.enabled


def runs_sp(forward_mode, num_tokens: Optional[int] = None) -> bool:
    """Whether this forward runs SP: an enabled model, prefill only.

    Code outside the CUDA-graph-captured region must use this and not
    ``get_forward().sp_active``: Python writes made inside that region do not
    re-execute on graph replay, so the flag is stale there.
    """
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    if _sp_state.hopper:
        return (
            forward_mode == ForwardMode.EXTEND
            and num_tokens is not None
            and num_tokens > _HOPPER_SP_MIN_TOKENS
        )
    return layernorm_sp_enabled() and forward_mode == ForwardMode.EXTEND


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
    _take_pregathered(None)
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


def sp_gather(shard: torch.Tensor) -> torch.Tensor:
    """Every rank's rows in rank order, entry-scatter padding included."""
    return sp_exit_gather(
        shard, num_tokens=shard.shape[0] * get_parallel().tp_group.world_size
    )


def sp_reduce_scatter(full: torch.Tensor) -> torch.Tensor:
    """g-bar on a tensor every rank holds in full: this rank's shard of the sum."""
    tp_group = get_parallel().tp_group
    output = full.new_empty((full.shape[0] // tp_group.world_size, *full.shape[1:]))
    tp_group.reduce_scatter_tensor(output, full.contiguous())
    return output


# --- Hopper: the attention projections' collectives overlapped with their GEMM -----
# Hopper has no collective GEMM (stock's fused paths are Blackwell CUTLASS), so the
# qkv all-gather and the o_proj reduce-scatter are pipelined by row pieces: NCCL runs
# on a side stream while the current stream multiplies the piece before (qkv) or
# after (o_proj). Each piece is the same rows of every rank's shard, so the
# collectives and the products are those of the one-shot path, in pieces.


def _hopper_side_stream() -> torch.cuda.Stream:
    # High priority: a collective's blocks are placed as soon as GEMM tiles retire,
    # instead of waiting behind the whole GEMM.
    stream = _sp_state.side_stream
    if stream is None:
        stream = _sp_state.side_stream = torch.cuda.Stream(priority=-1)
    return stream


# SMs a GEMM leaves to the collective it overlaps: cuBLAS's Hopper GEMMs keep one block
# per SM, so a collective beside one would wait for it. NCCL's ring here runs up to 32 blocks.
_OVERLAP_SM_CARVEOUT = 32
# Whether the SP projections and MoE run in pipelined pieces; tune_overlap() sets both.
_PIPELINED = True
# Whether qkv / o_proj run as torch's symmetric-memory GEMM + collective: copy engines
# move the rows, so the GEMMs keep every SM. tune_overlap() sets both.
_SYMM_QKV = False
_SYMM_OPROJ = False
# The TP group's symmetric workspace, allocated by tune_overlap() (torch cannot grow it
# during capture): o_proj's reduce-scatter takes two [2048, 8192] bf16 output chunks.
_SYMM_BYTES = 2 * 2048 * 8192 * 2
# torch's all-gather GEMM takes a multicast path at <= 2048 tokens, which is not timed.
_SYMM_MIN_ROWS = 1024
_TUNED_NOTE = ""


def _overlap_sm_carveout() -> int:
    # torch requires a carveout below the SM count; a quarter at most on smaller parts.
    sms = torch.cuda.get_device_properties(
        torch.cuda.current_device()
    ).multi_processor_count
    return min(_OVERLAP_SM_CARVEOUT, sms // 4)


@contextlib.contextmanager
def sp_overlap_carveout(enabled: bool = True):
    """Leave SMs free for a side-stream collective during the GEMMs issued inside."""
    if not enabled or _overlap_sm_carveout() == 0:
        yield
        return
    previous = torch._C._get_sm_carveout_experimental()
    torch._C._set_sm_carveout_experimental(_overlap_sm_carveout())
    try:
        yield
    finally:
        torch._C._set_sm_carveout_experimental(previous)


def sp_side_stream() -> torch.cuda.Stream:
    """The Hopper stream SP collectives overlap on."""
    return _hopper_side_stream()


def sp_overlap_bounds(rows: int) -> list[tuple[int, int]]:
    """Row ranges of a shard, one per pipelined piece."""
    return _overlap_bounds(rows)


def sp_reduce_scatter_into(output: torch.Tensor, full: torch.Tensor) -> None:
    """sp_reduce_scatter into a given [rows, ...] buffer, on the current stream."""
    get_parallel().tp_group.reduce_scatter_tensor(output, full.contiguous())


def sp_gather_into(output: torch.Tensor, shard: torch.Tensor) -> None:
    """sp_gather into a given [world * rows, ...] buffer, on the current stream."""
    get_parallel().tp_group.all_gather_into_tensor(output, shard.contiguous())


def _overlap_bounds(rows: int) -> list[tuple[int, int]]:
    """Row ranges of a shard, one per piece: 4 pieces from 1024 rows, 2 from 256."""
    if not _PIPELINED:
        return [(0, rows)]
    pieces = 4 if rows >= 1024 else 2 if rows >= 256 else 1
    step = ceil_align(-(-rows // pieces), 16)
    return [(start, min(start + step, rows)) for start in range(0, rows, step)]


def _qkv_bounds(rows: int) -> list[tuple[int, int]]:
    """Pieces of a column-parallel input shard: 8 from 2048 rows (each still a 2048-row
    GEMM over 8 ranks), so the first piece's gather, which nothing hides, is short."""
    if rows < 2048 or not _PIPELINED:
        return _overlap_bounds(rows)
    step = ceil_align(-(-rows // 8), 16)
    return [(start, min(start + step, rows)) for start in range(0, rows, step)]


# Row tile of the Hopper bf16 GEMMs (usual cuBLAS / CUTLASS tile, not queried).
_BATCHED_ROW_TILE = 128


def _plain_weight(linear, bias) -> Optional[torch.Tensor]:
    """The weight of an unquantized bias-free 16-bit linear, else None."""
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    if bias is not None or not isinstance(linear.quant_method, UnquantizedLinearMethod):
        return None
    weight = linear.weight
    return weight if weight.dtype in (torch.bfloat16, torch.float16) else None


def _take_pregathered(shard: Optional[torch.Tensor]):
    """The gathered pieces published for ``shard`` (gathered rows, events), else None.
    Unclaimed ones are dropped after joining the side stream that writes them."""
    pre, _sp_state.pregathered = _sp_state.pregathered, None
    if pre is None:
        return None
    ptr, shape, gathered, events = pre
    if shard is not None and ptr == shard.data_ptr() and shape == tuple(shard.shape):
        return gathered, events
    torch.cuda.current_stream().wait_stream(_hopper_side_stream())
    return None


def prefetches_qkv(rows: int) -> bool:
    """Whether a QkvPrefetch of a shard of ``rows`` rows can feed _hopper_g_matmul."""
    return _sp_state.hopper and not _SYMM_QKV and len(_qkv_bounds(rows)) > 1


def _symm_fits(rows: int, row_bytes: int) -> bool:
    return rows >= _SYMM_MIN_ROWS and 2 * rows * row_bytes <= _SYMM_BYTES


def _symm_group() -> str:
    return get_parallel().tp_group.device_group.group_name


class QkvPrefetch:
    """The next layer's qkv input built piece by piece, each qkv piece all-gathered on
    the side stream as soon as its rows exist (the layout _hopper_g_matmul gathers)."""

    def __init__(self, stream: torch.Tensor, dtype: torch.dtype):
        rows, hidden = stream.shape
        self.rows = rows
        self.world = get_parallel().tp_group.world_size
        self.next_input = stream.new_empty((rows, hidden), dtype=dtype)
        self.new_stream = torch.empty_like(stream)
        self.gathered = self.next_input.new_empty((self.world * rows, hidden))
        self.bounds = _qkv_bounds(rows)
        self.events = []
        self.done = 0

    def add(self, start: int, end: int, output: torch.Tensor, new_stream: torch.Tensor):
        """Rows start..end of the FFN boundary's outputs, in row order."""
        assert start == self.done, (start, self.done)
        self.next_input[start:end].copy_(output)
        self.new_stream[start:end].copy_(new_stream)
        self.done = end
        main, side = torch.cuda.current_stream(), _hopper_side_stream()
        tp_group = get_parallel().tp_group
        while len(self.events) < len(self.bounds):
            piece_start, piece_end = self.bounds[len(self.events)]
            if piece_end > end:
                break
            side.wait_stream(main)
            with torch.cuda.stream(side):
                tp_group.all_gather_into_tensor(
                    self.gathered[self.world * piece_start : self.world * piece_end],
                    self.next_input[piece_start:piece_end],
                )
            event = torch.cuda.Event()
            event.record(side)
            self.events.append(event)

    def publish(self) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        """(next layer's input, residual stream) once every row was added, with the
        gathered pieces left for the next _hopper_g_matmul; else None."""
        if self.done != self.rows or len(self.events) != len(self.bounds):
            if self.events:
                torch.cuda.current_stream().wait_stream(_hopper_side_stream())
            return None
        _sp_state.pregathered = (
            self.next_input.data_ptr(),
            tuple(self.next_input.shape),
            self.gathered,
            self.events,
        )
        return self.next_input, self.new_stream


def _hopper_g_matmul(
    linear, shard: torch.Tensor, bias, num_tokens: int
) -> torch.Tensor:
    """g for a column-parallel participant: all-gather piece by piece, multiply each."""
    rows = shard.shape[0]
    bounds = _qkv_bounds(rows)
    pre = _take_pregathered(shard)
    weight = _plain_weight(linear, bias)
    row_bytes = shard.shape[-1] * shard.element_size()
    if _SYMM_QKV and pre is None and weight is not None and _symm_fits(rows, row_bytes):
        _, (product,) = torch.ops.symm_mem.fused_all_gather_matmul(
            shard.contiguous(), [weight.t()], 0, _symm_group(), return_A=False
        )
        return product[:num_tokens]
    if len(bounds) == 1:
        gathered = sp_exit_gather(shard, num_tokens=num_tokens)
        return linear.quant_method.apply(linear, gathered, bias)
    tp_group = get_parallel().tp_group
    world = tp_group.world_size
    shard = shard.contiguous()
    # Piece j's rows of every rank, rank-major, at rows world * start .. world * end.
    gathered = (
        shard.new_empty((world * rows, *shard.shape[1:])) if pre is None else pre[0]
    )
    # [world, rows, N]: rank r's rows in token order; a plain linear's batched GEMM
    # writes each piece's [world, m, N] slice of it in place.
    output = None if weight is None else shard.new_empty((world, rows, weight.shape[0]))
    main, side = torch.cuda.current_stream(), _hopper_side_stream()
    side.wait_stream(main)
    for index, (start, end) in enumerate(bounds):
        piece = gathered[world * start : world * end]
        if pre is None:
            with torch.cuda.stream(side):
                tp_group.all_gather_into_tensor(piece, shard[start:end])
            main.wait_stream(side)
        else:
            main.wait_event(pre[1][index])
        # Beside the next piece's all-gather, except the last.
        with sp_overlap_carveout(index < len(bounds) - 1):
            # A batched GEMM pads each rank's rows to whole tiles: only m that fills them.
            if weight is not None and (end - start) % _BATCHED_ROW_TILE == 0:
                torch.bmm(
                    piece.view(world, end - start, -1),
                    weight.t().expand(world, -1, -1),
                    out=output[:, start:end],
                )
                continue
            product = linear.quant_method.apply(linear, piece, bias)
        if output is None:
            output = product.new_empty((world, rows, product.shape[-1]))
        output[:, start:end].copy_(product.view(world, end - start, -1))
    return output.view(world * rows, -1)[:num_tokens]


def _hopper_gbar_matmul(linear, x: torch.Tensor, bias) -> torch.Tensor:
    """g-bar for a row-parallel participant: multiply piece by piece, reduce-scatter each.

    x holds every rank's block of rows (padded to a multiple of the world size).
    """
    tp_group = get_parallel().tp_group
    world = tp_group.world_size
    rows = x.shape[0] // world
    weight = _plain_weight(linear, bias)
    if (
        _SYMM_OPROJ
        and weight is not None
        and _symm_fits(rows, weight.shape[0] * x.element_size())
    ):
        return torch.ops.symm_mem.fused_matmul_reduce_scatter(
            x.contiguous(), weight.t(), "sum", 0, _symm_group()
        )
    bounds = _overlap_bounds(rows)
    if len(bounds) == 1:
        full = linear.quant_method.apply(linear, x, bias)
        output = full.new_empty((rows, *full.shape[1:]))
        tp_group.reduce_scatter_tensor(output, full)
        return output
    blocks = x.view(world, rows, -1)
    main, side = torch.cuda.current_stream(), _hopper_side_stream()
    output = None
    products = []  # read by the side stream; alive until the current stream joins it
    for index, (start, end) in enumerate(bounds):
        m = end - start
        # Beside the previous piece's reduce-scatter, except the first.
        with sp_overlap_carveout(index > 0):
            if weight is not None and m % _BATCHED_ROW_TILE == 0:
                # blocks[:, j] is a strided batch of row-major matrices: read in place.
                product = blocks.new_empty((world, m, weight.shape[0]))
                torch.bmm(
                    blocks[:, start:end],
                    weight.t().expand(world, -1, -1),
                    out=product,
                )
                product = product.view(world * m, -1)
            else:
                rows_j = blocks[:, start:end].reshape(world * m, -1)
                product = linear.quant_method.apply(linear, rows_j, bias)
        if output is None:
            output = product.new_empty((rows, product.shape[-1]))
        products.append(product)
        side.wait_stream(main)
        with torch.cuda.stream(side):
            tp_group.reduce_scatter_tensor(output[start:end], product)
    main.wait_stream(side)
    return output


# --- Startup: pick the overlap on this node -------------------------------------------

_TUNE_REPS = 10
# A pipeline is kept only at <= this fraction of one-shot's time: end to end the pipelined
# chain lost 2-4% at c16 (26m, 27t checks, 18 Nov) where the projections alone show less.
_TUNE_MARGIN = 0.9
# (label, SM carveout); None is one-shot.
_TUNE_CHOICES = (
    ("one-shot", None),
    ("carveout 0", 0),
    ("carveout 16", 16),
    ("carveout 32", 32),
)


class _TuneLinear(torch.nn.Module):
    """A bias-free bf16 linear on the serving path's unquantized method."""

    def __init__(self, weight: torch.Tensor):
        super().__init__()
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

        self.weight = torch.nn.Parameter(weight, requires_grad=False)
        self.quant_method = UnquantizedLinearMethod()


def _tune_ms(fn, tp_group) -> float:
    for _ in range(2):
        fn()
    times = []
    for _ in range(_TUNE_REPS):
        torch.cuda.synchronize()
        tp_group.barrier()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return sorted(times)[len(times) // 2]


def _slowest_rank(times: list, tp_group) -> list:
    values = torch.tensor(times, dtype=torch.float32, device="cuda")
    torch.distributed.all_reduce(
        values, op=torch.distributed.ReduceOp.MAX, group=tp_group.device_group
    )
    return values.tolist()


def _tune_times(tp_group) -> list:
    """qkv + o_proj time (ms) of each choice at a 16384-token chunk's shapes, this rank."""
    global _PIPELINED, _OVERLAP_SM_CARVEOUT
    world, rows, hidden = tp_group.world_size, 2048, 8192
    kw = dict(device="cuda", dtype=torch.bfloat16)
    shard = torch.randn(rows, hidden, **kw)
    qkv = _TuneLinear(torch.randn(2304, hidden, **kw) * 0.02)
    attn = torch.randn(world * rows, 1024, **kw)
    o_proj = _TuneLinear(torch.randn(hidden, 1024, **kw) * 0.02)
    times = []
    for _, carveout in _TUNE_CHOICES:
        _PIPELINED = carveout is not None
        _OVERLAP_SM_CARVEOUT = carveout or 0
        times.append(
            _tune_ms(lambda: _hopper_g_matmul(qkv, shard, None, world * rows), tp_group)
            + _tune_ms(lambda: _hopper_gbar_matmul(o_proj, attn, None), tp_group)
        )
    return times


def _symm_values(tp_group) -> list:
    """This rank's qkv / o_proj ms on the chosen path, then on torch's symmetric-memory
    path, and the latter's largest relative difference (eager and captured) from the former."""
    global _SYMM_QKV, _SYMM_OPROJ
    import torch.distributed._symmetric_memory as symm_mem

    world, rows, hidden = tp_group.world_size, 2048, 8192
    kw = dict(device="cuda", dtype=torch.bfloat16)
    shard = torch.randn(rows, hidden, **kw)
    qkv = _TuneLinear(torch.randn(2304, hidden, **kw) * 0.02)
    attn = torch.randn(world * rows, 1024, **kw)
    o_proj = _TuneLinear(torch.randn(hidden, 1024, **kw) * 0.02)
    calls = (
        lambda: _hopper_g_matmul(qkv, shard, None, world * rows),
        lambda: _hopper_gbar_matmul(o_proj, attn, None),
    )
    symm_mem.get_symm_mem_workspace(_symm_group(), min_size=_SYMM_BYTES)
    want = [call() for call in calls]
    times = [_tune_ms(call, tp_group) for call in calls]
    _SYMM_QKV = _SYMM_OPROJ = True
    eager = [call() for call in calls]
    times += [_tune_ms(call, tp_group) for call in calls]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = [call() for call in calls]
    graph.replay()
    _SYMM_QKV = _SYMM_OPROJ = False
    error = max(
        ((out.float() - ref.float()).abs().max() / ref.float().abs().max()).item()
        for outs in (eager, captured)
        for out, ref in zip(outs, want)
    )
    return times + [error]


def _tune_symm(tp_group) -> str:
    """Keep torch's symmetric-memory path per projection where it matches the chosen
    path's results and takes <= _TUNE_MARGIN of its time on the slowest rank."""
    global _SYMM_QKV, _SYMM_OPROJ
    try:
        values = _symm_values(tp_group)
    except Exception as exc:  # every rank must reach the all-reduce below
        _SYMM_QKV = _SYMM_OPROJ = False
        logger.warning("SP symmetric-memory probe failed: %r", exc)
        values = [1.0, 1.0, 1.0, 1.0, 1.0]
    q_ref, o_ref, q_symm, o_symm, error = _slowest_rank(values, tp_group)
    _SYMM_QKV = error <= 0.02 and q_symm <= _TUNE_MARGIN * q_ref
    _SYMM_OPROJ = error <= 0.02 and o_symm <= _TUNE_MARGIN * o_ref
    return (
        f"qkv {q_ref:.3f} vs {q_symm:.3f}, o_proj {o_ref:.3f} vs {o_symm:.3f}, "
        f"error {error:.4f} -> qkv {_SYMM_QKV}, o_proj {_SYMM_OPROJ}"
    )


# Decode verify rows where the boundary's cluster policy splits rows (one CTA a row above 64).
_CLUSTER_TUNE_ROWS = (8, 16, 32, 64)
_CLUSTER_CALLS = 50


def _cluster_values(tp_group, rows: int) -> list:
    """This rank's us per boundary call at `rows`, one CTA a row then the capped cluster, and
    the cluster's largest relative difference over the kernel's four variants."""
    from sglang.kernels.ops.layernorm import muse_spark_norm_residual_jit as jit

    hidden = 8192
    cluster = jit._auto_cluster_size("cuda", hidden, rows)
    if cluster == 1:
        raise RuntimeError(f"no cluster at {rows} rows")
    kw = dict(device="cuda")
    branch = torch.randn(rows, hidden, dtype=torch.bfloat16, **kw)
    stream = torch.randn(rows, hidden, dtype=torch.float32, **kw)
    weights = dict(
        post_weight=torch.rand(hidden, dtype=torch.bfloat16, **kw) + 0.5,
        pre_weight=torch.rand(hidden, dtype=torch.bfloat16, **kw) + 0.5,
        alpha=torch.rand(hidden, dtype=torch.float32, **kw),
        beta=torch.rand(hidden, dtype=torch.float32, **kw),
    )

    def call(size, scale=False, router=False):
        return jit.fused_norm_residual(
            branch, stream, 1e-6, 1e-6, post_norm_is_input_scale=scale,
            want_router=router, cluster_size=size, **weights,
        )

    error = 0.0
    for scale in (False, True):
        for router in (False, True):
            ref, got = call(1, scale, router), call(cluster, scale, router)
            for r, g in zip(ref, got):
                if r is not None:
                    diff = (g.float() - r.float()).abs().max() / r.float().abs().max()
                    error = max(error, diff.item())
    times = []
    for size in (1, cluster):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(_CLUSTER_CALLS):
                call(size)
        times.append(1000 * _tune_ms(graph.replay, tp_group) / _CLUSTER_CALLS)
    return times + [error]


def tune_sm90_clusters(tp_group) -> str:
    """Open the boundary's cluster split on Hopper up to the largest prefix of
    _CLUSTER_TUNE_ROWS where it matches and takes <= _TUNE_MARGIN of the one-CTA time."""
    if torch.cuda.get_device_capability()[0] != 9:
        return "not Hopper"
    jit, values = None, []
    try:
        from sglang.kernels.ops.layernorm import muse_spark_norm_residual_jit as jit

        jit._SM90_CLUSTER_ROWS = _CLUSTER_TUNE_ROWS[-1]  # the probe's auto size
        for rows in _CLUSTER_TUNE_ROWS:
            values += _cluster_values(tp_group, rows)
    except Exception as exc:  # every rank must reach the all-reduce below
        logger.warning("SM90 cluster probe failed: %r", exc)
        values = [1.0, 1.0, 1.0] * len(_CLUSTER_TUNE_ROWS)
    if jit is not None:
        jit._SM90_CLUSTER_ROWS = 0
    values = _slowest_rank(values, tp_group)
    parts, opened, prefix = [], 0, True
    for i, rows in enumerate(_CLUSTER_TUNE_ROWS):
        one, cluster, error = values[3 * i : 3 * i + 3]
        parts.append(f"{rows} rows {one:.2f} vs {cluster:.2f} (error {error:.4f})")
        prefix = prefix and error <= 0.01 and cluster <= _TUNE_MARGIN * one
        if prefix:
            opened = rows
    if jit is not None:
        jit._SM90_CLUSTER_ROWS = opened
    return "us one CTA vs cluster: " + ", ".join(parts) + f" -> clusters up to {opened} rows"


def log_overlap_choice() -> None:
    """Log the tuning result (again after capture: the judge keeps the log's tail)."""
    if _TUNED_NOTE and get_parallel().tp_group.rank_in_group == 0:
        logger.info(_TUNED_NOTE)


def tune_overlap() -> None:
    """Startup, before CUDA graph capture, Hopper SP only (every TP rank at the same point):
    time qkv's and o_proj's paths one-shot and pipelined per SM carveout, and keep the
    choice whose slowest rank is fastest."""
    global _PIPELINED, _OVERLAP_SM_CARVEOUT, _TUNED_NOTE
    if not _sp_state.hopper:
        return
    tp_group = get_parallel().tp_group
    if tp_group.world_size < 2:
        return
    try:
        times = _slowest_rank(_tune_times(tp_group), tp_group)
    except Exception as exc:  # a measurement must not stop startup
        _PIPELINED, _OVERLAP_SM_CARVEOUT = True, 32
        logger.warning("SP overlap tuning failed, kept the defaults: %r", exc)
        return
    best = min(range(len(times)), key=times.__getitem__)
    if _TUNE_CHOICES[best][1] is not None and times[best] > _TUNE_MARGIN * times[0]:
        best = 0
    label, carveout = _TUNE_CHOICES[best]
    _PIPELINED = carveout is not None
    _OVERLAP_SM_CARVEOUT = carveout or 0
    symm = _tune_symm(tp_group)
    clusters = tune_sm90_clusters(tp_group)
    torch.cuda.empty_cache()
    _TUNED_NOTE = (
        "SP overlap tuned, 16384-token chunk, qkv + o_proj ms (slowest rank, median of "
        f"{_TUNE_REPS}): "
        + "; ".join(f"{n} {t:.3f}" for (n, _), t in zip(_TUNE_CHOICES, times))
        + f" -> {label}; symmetric memory: {symm}; SM90 clusters: {clusters}"
    )
    log_overlap_choice()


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
    if _sp_state.hopper:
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
        group_name = get_parallel().tp_group.device_group.group_name
        _, mm_outputs = torch.ops.symm_mem.fused_all_gather_matmul(
            input_parallel.contiguous(),
            [linear.weight.t()],
            gather_dim=0,
            group_name=group_name,
        )
        return mm_outputs[0][:num_tokens]
    if _sp_state.hopper:
        return _hopper_g_matmul(linear, input_parallel, bias, num_tokens)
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
    if _sp_state.hopper:
        return _hopper_gbar_matmul(linear, x, bias)
    full = linear.quant_method.apply(linear, x, bias)
    output = full.new_empty((padded // tp_size, *full.shape[1:]))
    get_parallel().tp_group.reduce_scatter_tensor(output, full)
    return output
