"""Large-batch NVFP4 Marlin experts on Hopper via exact BF16 grouped GEMMs.

Marlin's small-batch mixed-input kernel is slow at prefill sizes, so this path
copies the experts into BF16 (exact, see ``packed_to_bf16``) and runs grouped
BF16 GEMMs (DeepGEMM when installed, else ``torch._grouped_mm``). The
arithmetic matches Marlin's: each GEMM rounds its FP32 accumulator to BF16 and
then multiplies by the BF16 per-expert global scale, rounding again; the
activation and the finalize are the stock kernels. Only the FP32 summation
order inside the GEMMs differs. The path runs eagerly between breakable
CUDA-graph segments, so it can read the exact per-expert row counts.
"""

from __future__ import annotations

import functools
import logging
from typing import TYPE_CHECKING, Optional

import torch
import triton
import triton.language as tl

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_flags
from sglang.srt.layers.muse_spark.muse_spark_ep_balance import (
    OffloadExchange,
    create_communicator,
    plan_offload,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
)

if TYPE_CHECKING:
    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts

logger = logging.getLogger(__name__)

# Experts converted to BF16 at a time; bounds the BF16 weight buffer.
_EXPERTS_PER_CHUNK = 8
# Row buffers are allocated in multiples of this many rows, so block sizes recur.
_ROW_BUCKET = 1024


def _planned_routing(topk_ids: torch.Tensor, num_experts: int) -> torch.Tensor:
    """The routing a call plans its row buffers with: balanced during a graph
    capture, whose dummy batch routes every token to the same experts and
    whose pool would keep those buffers (its outputs are never read)."""
    if not get_flags().dp.capturing_prefill_graph:
        return topk_ids
    slots = torch.arange(topk_ids.numel(), dtype=topk_ids.dtype, device=topk_ids.device)
    return (slots % num_experts).view_as(topk_ids)


def _bucket_rows(rows: int) -> int:
    return -(-rows // _ROW_BUCKET) * _ROW_BUCKET


# The caching allocator keeps every block size it served, so buffers sized per
# routed-row count would each add a segment. Row buffers have one fixed capacity
# whenever the rows fit: this many times the mean rows per rank of a full-size
# batch, enough for the busiest rank after EP balancing. Larger counts round up
# to multiples of half the capacity.
_ROW_CAPACITY_FACTOR = 2.0


@functools.lru_cache(maxsize=None)
def _max_forward_tokens() -> int:
    """The largest prefill batch the scheduler forms, in tokens."""
    import sglang.srt.runtime_context as ctx

    schedule = ctx.get_schedule()
    if schedule.chunked_prefill_size is not None and schedule.chunked_prefill_size > 0:
        return int(schedule.chunked_prefill_size)
    return int(schedule.max_prefill_tokens or 0)


# The row buffers cover forwards of up to this many tokens.
_SUB_BATCH_TOKENS = 40960


@functools.lru_cache(maxsize=None)
def _row_capacity(top_k: int, num_local: int, num_global: int) -> int:
    tokens = min(_max_forward_tokens(), _SUB_BATCH_TOKENS)
    mean_rows = tokens * top_k * num_local // num_global
    return _bucket_rows(int(mean_rows * _ROW_CAPACITY_FACTOR))


def _buffer_rows(rows: int, capacity: int) -> int:
    """Rows to allocate for ``rows`` routed rows (see _ROW_CAPACITY_FACTOR)."""
    if rows <= capacity:
        return capacity
    step = max(capacity // 2, _ROW_BUCKET)
    return -(-rows // step) * step


@functools.lru_cache(maxsize=None)
def _deep_gemm():
    """DeepGEMM, when installed with its grouped BF16 GEMM, else None."""
    try:
        import deep_gemm
    except ImportError:
        return None
    if not hasattr(deep_gemm, "m_grouped_bf16_gemm_nt_contiguous"):
        return None
    return deep_gemm


def _deep_gemm_alignment() -> Optional[int]:
    """Row alignment of DeepGEMM's contiguous layout, or None for torch._grouped_mm.

    DeepGEMM picks its kernel from the row count, so every call passes the
    whole fixed-capacity buffer (with the psum layout's exact group ends): one
    kernel per weight shape, compiled at load time instead of mid-request."""
    if not envs.SGLANG_MUSE_SPARK_DENSE_PREFILL_DEEP_GEMM.get() or _DEEP_GEMM_FAILED:
        return None
    dg = _deep_gemm()
    return None if dg is None else dg.get_mk_alignment_for_contiguous_layout()


class _PaddedGroups:
    """DeepGEMM's psum layout: expert e's rows start aligned, ``shift[e]`` rows
    below their unpadded position, and end at ``psum[e]``. Built without a host
    synchronization; ``bound`` (host) is at least the padded rows."""

    def __init__(self, counts: torch.Tensor, ends: torch.Tensor, bound: int, capacity: int):
        align = _deep_gemm_alignment()
        padded = (counts + align - 1) // align * align
        start = torch.cumsum(padded, 0) - padded
        self.shift = (start - (ends - counts)).to(torch.int32)
        self.psum = (start + counts).to(torch.int32)
        self.bound, self.capacity = bound, capacity

    @staticmethod
    def for_layout(
        layout: "_GroupedLayout", rows: int, row_capacity: int, w13: torch.Tensor, w2: torch.Tensor
    ) -> Optional["_PaddedGroups"]:
        """The padded layout of ``rows`` routed rows in ``row_capacity``-row
        buffers, or None to use torch._grouped_mm."""
        align = _deep_gemm_alignment()
        if align is None or not (w13.is_contiguous() and w2.is_contiguous()):
            return None
        bound = rows + layout.num_local * (align - 1)
        if not rows or bound > row_capacity:
            return None
        return _PaddedGroups(layout.counts, layout.ends, bound, row_capacity)

    def gemm(self, a: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
        """out[rows of expert e] = a[rows of expert e] @ w[e]^T for every expert."""
        _deep_gemm().m_grouped_bf16_gemm_nt_contiguous(
            a,
            w,
            out,
            self.psum,
            use_psum_layout=True,
            expected_m_for_psum_layout=a.shape[0] // w.shape[0],
        )


def _dense_shape_supported(experts, num_tokens: int, x: torch.Tensor) -> bool:
    """The static part of the decision, shared by the next-layer prefetch and
    that layer's MoE call so both agree."""
    min_tokens = envs.SGLANG_MUSE_SPARK_DENSE_PREFILL_MIN_TOKENS.get()
    if min_tokens <= 0 or num_tokens < min_tokens:
        return False
    if x.dtype != torch.bfloat16 or not x.is_cuda:
        return False
    if torch.cuda.get_device_capability(x.device)[0] != 9:
        return False
    if experts.hidden_size % 256 or experts.intermediate_size_per_partition % 256:
        return False
    if getattr(experts, "_hopper_experts", None) is None:
        return False
    return hasattr(torch, "_grouped_mm")


def set_next_dense_prefill_experts(experts, nxt: "MuseSpark1xFp4Experts") -> None:
    """Let the dense prefill region of ``experts`` prefetch ``nxt``, the next
    MoE layer's experts. Stored as a plain attribute, not a child module."""
    object.__setattr__(experts, "_next_dense_experts", nxt)


def _start_fill(
    experts: "MuseSpark1xFp4Experts",
    device: torch.device,
    after: Optional[torch.cuda.Event] = None,
) -> None:
    """Refill the shared BF16 buffer on its side stream after ``after``
    (default: the current stream), which must cover every earlier read of it."""
    shared = _shared_weights(experts, device)
    if after is None:
        shared.stream.wait_stream(torch.cuda.current_stream())
    else:
        shared.stream.wait_event(after)
    with torch.cuda.stream(shared.stream):
        shared.fill(experts)


def _prefetch_next_layer(experts, num_tokens: int, x: torch.Tensor) -> None:
    """Start converting the next layer's experts once this region's reads of
    the shared buffer are queued. Only eager regions may fork it: a breakable
    CUDA graph joins side streams forked in a captured segment at its end."""
    nxt = getattr(experts, "_next_dense_experts", None)
    if (
        nxt is not None
        and envs.SGLANG_MUSE_SPARK_DENSE_PREFILL_PREFETCH.get()
        and _dense_shape_supported(nxt, num_tokens, x)
    ):
        _start_fill(nxt, x.device)


@triton.jit
def _gather_rows_kernel(
    X,
    ROW_TOKEN,
    OUT,
    ROW_EXPERT,
    ROW_SHIFT,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
    SHIFTED: tl.constexpr,
):
    """OUT[r] = X[token(r)], or zeros for padding rows; with SHIFTED, row r is
    stored ROW_SHIFT[expert(r)] rows further down (the padded group layout)."""
    row = tl.program_id(0)
    token = tl.load(ROW_TOKEN + row)
    dest = row.to(tl.int64)
    if SHIFTED:
        dest += tl.load(ROW_SHIFT + tl.load(ROW_EXPERT + row))
    for start in range(0, H, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        x = tl.load(X + token.to(tl.int64) * H + cols, mask=(cols < H) & (token >= 0), other=0.0)
        tl.store(OUT + dest * H + cols, x, mask=cols < H)


@triton.jit
def _scaled_silu_and_mul_kernel(
    X,
    ROW_EXPERT,
    SCALE,
    OUT,
    ROW_SHIFT,
    I: tl.constexpr,
    BLOCK: tl.constexpr,
    SHIFTED: tl.constexpr,
):
    """OUT[r] = SiLU(g) * u with g, u = bf16(X[r] halves * SCALE[e]): Marlin's
    global-scale epilogue and the stock act_and_mul in one pass. The stock
    kernel is built with --use_fast_math (fast expf and division, subnormals
    flushed); Triton's exp and fast_dividef lower to the same instructions and
    the flushes are explicit, so the result is bit-identical. With SHIFTED, row
    r lives ROW_SHIFT[expert(r)] rows further down in X and OUT."""
    row = tl.program_id(0)
    expert = tl.load(ROW_EXPERT + row)
    scale = tl.load(SCALE + tl.maximum(expert, 0)).to(tl.float32)
    row = row.to(tl.int64)
    if SHIFTED:
        row += tl.load(ROW_SHIFT + expert)
    for start in range(0, I, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        gate = tl.load(X + row * (2 * I) + cols).to(tl.float32)
        up = tl.load(X + row * (2 * I) + I + cols).to(tl.float32)
        if expert >= 0:
            gate = (gate * scale).to(tl.bfloat16).to(tl.float32)
            up = (up * scale).to(tl.bfloat16).to(tl.float32)
        gate = tl.where(tl.abs(gate) < 1.1754943508222875e-38, 0.0 * gate, gate)
        up = tl.where(tl.abs(up) < 1.1754943508222875e-38, 0.0 * up, up)
        out = tl.extra.cuda.libdevice.fast_dividef(gate, 1.0 + tl.exp(-gate)) * up
        out = tl.where(tl.abs(out) < 1.1754943508222875e-38, 0.0 * out, out)
        tl.store(OUT + row * I + cols, out.to(tl.bfloat16))


@triton.jit
def _rows_norm_weighted_sum_kernel(
    Y,
    SLOT_ROW,
    SLOT_EXPERT,
    SCALE,
    W,
    S,
    OUT,
    ROW_SHIFT,
    TOPK: tl.constexpr,
    H: tl.constexpr,
    eps,
    WEIGHT_FIRST: tl.constexpr,
    BLOCK_H: tl.constexpr,
    SHIFTED: tl.constexpr,
):
    """The stock post-expert finalize, reading each live slot's down row through
    SLOT_ROW (+ ROW_SHIFT[expert] with SHIFTED), global scale applied first."""
    tok = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    w = tl.load(W + offs, mask=mask, other=0.0).to(tl.float32)
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    for k in tl.static_range(TOPK):
        row = tl.load(SLOT_ROW + tok * TOPK + k)
        if row >= 0:
            expert = tl.load(SLOT_EXPERT + tok * TOPK + k)
            scale = tl.load(SCALE + expert).to(tl.float32)
            row = row.to(tl.int64)
            if SHIFTED:
                row += tl.load(ROW_SHIFT + expert)
            x = tl.load(Y + row * H + offs, mask=mask, other=0.0).to(tl.float32)
            x = (x * scale).to(tl.bfloat16).to(tl.float32)
            if WEIGHT_FIRST:
                y = x * w
                var = tl.sum(y * y, axis=0) / H
                y = y * tl.rsqrt(var + eps)
            else:
                var = tl.sum(x * x, axis=0) / H
                y = x * tl.rsqrt(var + eps) * w
            s = tl.load(S + tok * TOPK + k).to(tl.float32)
            acc += y * s
    tl.store(OUT + tok * H + offs, acc.to(OUT.dtype.element_ty), mask=mask)


class _DenseExpertWeights:
    """BF16 copies of one layer's local experts, shared by every layer on a
    device and refilled on a side stream; ``holds`` names the experts last queued."""

    def __init__(self, experts: "MuseSpark1xFp4Experts", device: torch.device):
        num_local = experts.num_local_experts
        inter = experts.intermediate_size_per_partition
        hidden = experts.hidden_size
        self.w13 = torch.empty(num_local, 2 * inter, hidden, dtype=torch.bfloat16, device=device)
        self.w2 = torch.empty(num_local, hidden, inter, dtype=torch.bfloat16, device=device)
        self.stream = torch.cuda.Stream(device=device)
        self.holds = None

    def fill(self, experts: "MuseSpark1xFp4Experts") -> None:
        _experts_to_bf16(experts, slice(None), self.w13, self.w2)
        self.holds = experts


_SHARED_WEIGHTS: dict = {}


def reserve_dense_prefill_weights(experts, device: torch.device) -> None:
    """Allocate the shared BF16 expert buffer and compile DeepGEMM while loading
    weights, before CUDA graph capture and KV sizing."""
    if (
        envs.SGLANG_MUSE_SPARK_DENSE_PREFILL_PREFETCH.get()
        and envs.SGLANG_MUSE_SPARK_DENSE_PREFILL_MIN_TOKENS.get() > 0
        and torch.cuda.get_device_capability(device)[0] == 9
    ):
        shared = _shared_weights(experts, device)
        _compile_deep_gemm(experts, shared.w13, shared.w2)
        group = _offload_group(experts)
        if group is not None:
            create_communicator(group)
        _reserve_exchange(experts, device)


_DEEP_GEMM_COMPILED: set = set()
# Set when the load-time compile fails; the dense path then uses torch._grouped_mm.
_DEEP_GEMM_FAILED = False


def _compile_deep_gemm(experts, w13: torch.Tensor, w2: torch.Tensor) -> None:
    """Compile DeepGEMM for these shapes now: one call per GEMM at the fixed row
    capacity with every expert empty. The buffers are freed before KV sizing."""
    global _DEEP_GEMM_FAILED
    num_local = experts.num_local_experts
    try:
        capacity = _row_capacity(experts.top_k, num_local, experts.global_num_experts)
    except ValueError:  # the scheduler config is not published yet
        return
    key = (w13.device, capacity, tuple(w13.shape), tuple(w2.shape))
    if _deep_gemm_alignment() is None or key in _DEEP_GEMM_COMPILED:
        return
    _DEEP_GEMM_COMPILED.add(key)
    empty = torch.zeros(num_local, dtype=torch.int64, device=w13.device)
    groups = _PaddedGroups(empty, empty, 0, capacity)
    hidden, inter = w13.shape[2], w2.shape[2]
    try:
        a = torch.empty(capacity, hidden, dtype=torch.bfloat16, device=w13.device)
        groups.gemm(a, w13, torch.empty(capacity, w13.shape[1], dtype=torch.bfloat16, device=w13.device))
        if inter != hidden:
            a = torch.empty(capacity, inter, dtype=torch.bfloat16, device=w13.device)
        groups.gemm(a, w2, torch.empty(capacity, w2.shape[1], dtype=torch.bfloat16, device=w13.device))
    except Exception as error:  # a JIT or launch failure: keep torch._grouped_mm
        _DEEP_GEMM_FAILED = True
        logger.warning("Dense prefill experts stay on torch._grouped_mm: DeepGEMM failed (%s)", error)


def _shared_weights(experts: "MuseSpark1xFp4Experts", device: torch.device) -> _DenseExpertWeights:
    key = (
        device,
        experts.num_local_experts,
        experts.intermediate_size_per_partition,
        experts.hidden_size,
    )
    weights = _SHARED_WEIGHTS.get(key)
    if weights is None:
        weights = _SHARED_WEIGHTS[key] = _DenseExpertWeights(experts, device)
    return weights


def _experts_to_bf16(
    experts, group: slice, w13: Optional[torch.Tensor], w2: Optional[torch.Tensor]
) -> None:
    """Exact BF16 weights of the local experts in ``group`` (either may be None)."""
    from sglang.kernels.ops.moe.muse_spark_hopper_layout import packed_to_bf16

    hopper = experts._hopper_experts
    if w13 is not None:
        packed_to_bf16(hopper.w_a[group], hopper.bases_a[group], w13, True)
    if w2 is not None:
        packed_to_bf16(hopper.w_b[group], hopper.bases_b[group], w2, False)


def _global_scales(experts: "MuseSpark1xFp4Experts") -> tuple[torch.Tensor, torch.Tensor]:
    hopper = experts._hopper_experts
    return hopper.global_scale_a, hopper.global_scale_b


class _GroupedLayout:
    """Routed slots grouped by local expert, in slot order within an expert.

    Sorting puts non-local slots (-1) first; ``slot_row`` maps each slot to its
    row among the valid ones or -1. Built without host synchronization (unlike
    torch.bincount); counts come from the sorted ids, not an atomic histogram."""

    def __init__(self, flat: torch.Tensor, num_local: int, topk: int):
        device = flat.device
        self.flat, self.num_local, self.topk = flat, num_local, topk
        num_slots = flat.numel()
        self.order = torch.argsort(flat, stable=True)
        self.sorted_expert = flat[self.order]
        # First sorted position of each local expert id 0..num_local.
        bounds = torch.searchsorted(
            self.sorted_expert,
            torch.arange(num_local + 1, dtype=flat.dtype, device=device),
        )
        self.counts = bounds[1:] - bounds[:-1]
        self.ends = bounds[1:] - bounds[0]
        position = torch.arange(num_slots, device=device) - bounds[0]
        self.slot_row = torch.empty(num_slots, dtype=torch.int64, device=device)
        self.slot_row.scatter_(0, self.order, torch.where(position >= 0, position, -1))
        self.sorted_token = torch.div(self.order, topk, rounding_mode="floor")

    def row_expert(self, total_rows: int) -> torch.Tensor:
        return self.sorted_expert[self.flat.numel() - total_rows :]

    def without_tails(self, keep: torch.Tensor) -> "_GroupedLayout":
        """Drop each expert's rows from position ``keep[e]`` on (in slot order)."""
        expert = self.flat.clamp(min=0).to(torch.int64)
        rank = self.slot_row - (self.ends - self.counts)[expert]
        moved = (self.flat >= 0) & (rank >= keep[expert])
        return _GroupedLayout(torch.where(moved, -1, self.flat), self.num_local, self.topk)


def _expert_rows(
    hidden_states: torch.Tensor,
    row_token: torch.Tensor,
    rows: int,
    w13: torch.Tensor,
    w2: Optional[torch.Tensor],
    offs: torch.Tensor,
    row_expert: torch.Tensor,
    gs13: torch.Tensor,
    experts=None,
    buffer_rows: Optional[int] = None,
    groups: Optional[_PaddedGroups] = None,
) -> torch.Tensor:
    """Down-projected rows ``[rows, H]`` of one expert group, before the down
    global scale. With ``groups`` they run on DeepGEMM and keep its padded layout."""
    hidden = hidden_states.shape[1]
    inter = w13.shape[1] // 2
    device, dtype = hidden_states.device, hidden_states.dtype
    if groups is not None:
        x = torch.empty(groups.capacity, hidden, dtype=dtype, device=device)
        _gather_rows_kernel[(rows,)](
            hidden_states, row_token, x, row_expert, groups.shift, H=hidden, BLOCK=1024, SHIFTED=True
        )
        gate_up = torch.empty(groups.capacity, 2 * inter, dtype=dtype, device=device)
        groups.gemm(x, w13, gate_up)
        act = x if inter == hidden else torch.empty(groups.capacity, inter, dtype=dtype, device=device)
        _scaled_silu_and_mul_kernel[(rows,)](
            gate_up, row_expert, gs13, act, groups.shift, I=inter, BLOCK=1024, SHIFTED=True
        )
        del gate_up
        down = torch.empty(groups.capacity, hidden, dtype=dtype, device=device)
        groups.gemm(act, w2, down)
        return down
    # Rows past offs[-1] stay unwritten; only the first ``rows`` are read back.
    padded = _bucket_rows(rows) if buffer_rows is None else buffer_rows
    x = torch.empty(padded, hidden, dtype=dtype, device=device)
    _gather_rows_kernel[(rows,)](
        hidden_states, row_token, x, row_expert, row_expert, H=hidden, BLOCK=1024, SHIFTED=False
    )
    gate_up = torch._grouped_mm(x, w13.transpose(-2, -1), offs=offs, out_dtype=x.dtype)
    act = x if inter == hidden else torch.empty(padded, inter, dtype=x.dtype, device=x.device)
    _scaled_silu_and_mul_kernel[(rows,)](
        gate_up, row_expert, gs13, act, row_expert, I=inter, BLOCK=1024, SHIFTED=False
    )
    del gate_up
    if w2 is None:
        module, group, weights = experts
        n_exp = w13.shape[0]
        w2 = weights[: n_exp * hidden * inter].view(n_exp, hidden, inter)
        _experts_to_bf16(module, group, None, w2)
    return torch._grouped_mm(act, w2.transpose(-2, -1), offs=offs, out_dtype=act.dtype)[:rows]


def dense_prefill_bf16_supported(experts, hidden_states: torch.Tensor) -> bool:
    """Large prefill batches of the BF16 expert layers on SM90."""
    min_tokens = envs.SGLANG_MUSE_SPARK_DENSE_PREFILL_MIN_TOKENS.get()
    return (
        min_tokens > 0
        and hidden_states.shape[0] >= min_tokens
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.is_cuda
        and torch.cuda.get_device_capability(hidden_states.device)[0] == 9
        and experts.gate_up_proj.dtype == torch.bfloat16
        and experts.expert_hidden_size % 256 == 0
        and experts.intermediate_size % 256 == 0
        and hasattr(torch, "_grouped_mm")
    )


def dense_prefill_bf16_moe(
    experts,
    hidden_states: torch.Tensor,
    topk_scores: torch.Tensor,
    topk_ids: torch.Tensor,
    norm: tuple,
) -> torch.Tensor:
    """BF16 experts with the Triton MoE path's arithmetic; ``norm`` is
    (weight, eps, weight_first)."""
    out = torch.empty_like(hidden_states)
    _dense_prefill_bf16_moe_into(experts, hidden_states, topk_scores, topk_ids, norm, out)
    return out


@eager_on_graph
def _dense_prefill_bf16_moe_into(
    experts,
    hidden_states: torch.Tensor,
    topk_scores: torch.Tensor,
    topk_ids: torch.Tensor,
    norm: tuple,
    out: torch.Tensor,
) -> None:
    num_tokens, hidden = hidden_states.shape
    if num_tokens == 0:
        return
    hidden_states = hidden_states.contiguous()
    # This layer does not read the shared NVFP4 buffer: the next one can start now.
    _prefetch_next_layer(experts, num_tokens, hidden_states)
    topk_ids = _planned_routing(topk_ids, experts.num_experts)
    topk = topk_ids.shape[1]
    offset, num_local = experts.local_expert_offset, experts.num_local_experts
    local_ids = torch.where(
        (topk_ids >= offset) & (topk_ids < offset + num_local), topk_ids - offset, -1
    ).to(torch.int32).contiguous()
    layout = _GroupedLayout(local_ids.view(-1), num_local, topk)
    total_rows = int(layout.ends[-1].item())  # the one host synchronization
    unit = getattr(experts, "_dense_prefill_unit_scales", None)
    if unit is None or unit.device != hidden_states.device:
        unit = torch.ones(num_local, dtype=torch.bfloat16, device=hidden_states.device)
        object.__setattr__(experts, "_dense_prefill_unit_scales", unit)
    groups = None
    if total_rows:
        row_capacity = _row_capacity(experts.top_k, num_local, experts.num_experts)
        groups = _PaddedGroups.for_layout(
            layout, total_rows, row_capacity, experts.gate_up_proj, experts.down_proj
        )
        down = _expert_rows(
            hidden_states,
            layout.sorted_token[local_ids.numel() - total_rows :],
            total_rows,
            experts.gate_up_proj,
            experts.down_proj,
            layout.ends.to(torch.int32),
            layout.row_expert(total_rows),
            unit,
            buffer_rows=_buffer_rows(total_rows, row_capacity),
            groups=groups,
        )
    else:
        down = hidden_states.new_empty((1, hidden))
    weight, eps, weight_first = norm
    block_h = triton.next_power_of_2(hidden)
    _rows_norm_weighted_sum_kernel[(num_tokens,)](
        down,
        layout.slot_row,
        local_ids.view(-1),
        unit,
        weight,
        topk_scores.contiguous(),
        out,
        layout.slot_row if groups is None else groups.shift,
        TOPK=topk,
        H=hidden,
        eps=eps,
        WEIGHT_FIRST=weight_first,
        BLOCK_H=block_h,
        SHIFTED=groups is not None,
        num_warps=8 if block_h >= 4096 else 4,
        num_stages=2,
    )


def _offload_group(experts: "MuseSpark1xFp4Experts"):
    """The group EP balancing moves this layer's experts within, or None."""
    if not envs.SGLANG_MUSE_SPARK_EP_OFFLOAD.get():
        return None
    if getattr(experts, "_hopper_experts", None) is None or not torch.distributed.is_initialized():
        return None
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    group = parallel.tp_group
    usable = (
        group.world_size > 1
        and parallel.moe_tp_size == 1
        and experts.global_num_experts == group.world_size * experts.num_local_experts
        and experts._expert_map is not None
    )
    if usable:
        first = group.rank_in_group * experts.num_local_experts
        expected = torch.arange(
            experts.num_local_experts, dtype=experts._expert_map.dtype, device=experts._expert_map.device
        )
        usable = bool(
            torch.equal(experts._expert_map[first : first + experts.num_local_experts], expected)
        )
    return group if usable else None


def _offload_exchange(experts: "MuseSpark1xFp4Experts") -> Optional[OffloadExchange]:
    """The layer's offload helper when EP balancing applies, else None."""
    exchange = getattr(experts, "_ep_offload_exchange", None)
    if exchange is not None:
        return exchange or None
    group = _offload_group(experts)
    exchange = (
        OffloadExchange(
            experts,
            experts._hopper_experts,
            group,
            envs.SGLANG_MUSE_SPARK_EP_OFFLOAD_MAX_PIECES.get(),
        )
        if group is not None
        else False
    )
    if exchange and exchange.peers is None:  # same answer on every rank
        exchange = False
    object.__setattr__(experts, "_ep_offload_exchange", exchange)
    return exchange or None


def dense_prefill_moe_gathered(
    experts: "MuseSpark1xFp4Experts",
    shard: torch.Tensor,
    topk_scores: torch.Tensor,
    topk_ids: torch.Tensor,
    group,
) -> torch.Tensor:
    """The dense prefill MoE for a sequence-parallel input shard, with the
    routing already gathered; the input is all-gathered inside the region."""
    out = shard.new_empty((topk_ids.shape[0], shard.shape[1]))
    _dense_prefill_moe_into(experts, None, topk_scores, topk_ids, out, (shard, group))
    return out


def dense_prefill_gathered_supported(experts, shard: torch.Tensor, num_tokens: int) -> bool:
    if getattr(experts, "_post_expert_norm_weight", None) is None:
        return False
    return _dense_shape_supported(experts, num_tokens, shard)


_PINNED_COUNTS: dict = {}


def _counts_to_host(bounds: torch.Tensor):
    """Start copying ``bounds`` to pinned host memory; returns it and an event."""
    key = (bounds.device, bounds.numel(), bounds.dtype)
    pinned = _PINNED_COUNTS.get(key)
    if pinned is None:
        pinned = _PINNED_COUNTS[key] = torch.empty(
            bounds.numel(), dtype=bounds.dtype, pin_memory=True
        )
    pinned.copy_(bounds, non_blocking=True)
    done = torch.cuda.Event()
    done.record()
    return pinned, done


@eager_on_graph
def _dense_prefill_moe_into(
    experts: "MuseSpark1xFp4Experts",
    hidden_states: Optional[torch.Tensor],
    topk_scores: torch.Tensor,
    topk_ids: torch.Tensor,
    out: torch.Tensor,
    gather,
) -> None:
    from sglang.srt.layers.moe.token_dispatcher.standard import (
        _map_topk_ids_to_local_experts,
    )

    device = out.device
    num_tokens, hidden = out.shape
    if hidden_states is not None:
        hidden_states = hidden_states.contiguous()
    topk = topk_ids.shape[1]
    inter = experts.intermediate_size_per_partition
    num_local = experts.num_local_experts
    num_slots = num_tokens * topk
    if num_tokens == 0:
        return

    topk_ids = _planned_routing(topk_ids, experts.global_num_experts)
    local_ids = topk_ids.to(torch.int32)
    if experts._expert_map is not None:
        local_ids = _map_topk_ids_to_local_experts(local_ids, experts._expert_map)
    local_ids = local_ids.contiguous()
    flat = local_ids.view(-1)
    layout = _GroupedLayout(flat, num_local, topk)

    prefetch = envs.SGLANG_MUSE_SPARK_DENSE_PREFILL_PREFETCH.get()
    offload = _offload_exchange(experts) if prefetch else None
    global_counts = None
    if offload is not None:
        ids_sorted = torch.sort(topk_ids.reshape(-1))[0]
        global_bounds = torch.searchsorted(
            ids_sorted,
            torch.arange(
                offload.world * num_local + 1, dtype=ids_sorted.dtype, device=device
            ),
        )
        global_counts = global_bounds[1:] - global_bounds[:-1]
    if prefetch:
        shared = _shared_weights(experts, device)
    else:
        weights = torch.empty(
            _EXPERTS_PER_CHUNK * max(2 * inter * hidden, hidden * inter),
            dtype=torch.bfloat16,
            device=device,
        )
        n0 = min(_EXPERTS_PER_CHUNK, num_local)
        # Convert the first experts while the host waits for the row counts.
        _experts_to_bf16(
            experts,
            slice(0, n0),
            weights[: n0 * 2 * inter * hidden].view(n0, 2 * inter, hidden),
            None,
        )
    group_size = num_local if prefetch else _EXPERTS_PER_CHUNK
    ends = layout.ends
    bounds = torch.cat((ends.new_zeros(1), ends[group_size - 1 :: group_size], ends[-1:]))
    if global_counts is not None:
        bounds = torch.cat((bounds, global_counts))
    if prefetch and shared.holds is not experts:
        # No earlier region queued this layer: convert it during the host wait.
        routed = torch.cuda.Event()
        routed.record()
        _start_fill(experts, device, after=routed)
    # The one host synchronization; a sharded input's all-gather runs during it.
    pinned, counted = _counts_to_host(bounds)
    if gather is not None:
        shard, group = gather
        rows = shard.shape[0] * group.world_size
        # One fixed-size buffer for every batch that fits (see _ROW_CAPACITY_FACTOR).
        gathered = shard.new_empty((max(rows, _max_forward_tokens()), hidden))[:rows]
        group.all_gather_into_tensor(gathered, shard.contiguous())
        hidden_states = gathered[:num_tokens]
    counted.synchronize()
    host = pinned.tolist()
    bounds_host = host[: len(host) - (0 if global_counts is None else global_counts.numel())]

    plan, received, pulled = [], {}, None
    if offload is not None:
        global_host = host[len(bounds_host) :]
        plan = plan_offload(
            global_host,
            offload.world,
            min_rows=envs.SGLANG_MUSE_SPARK_EP_OFFLOAD_MIN_ROWS.get(),
            transfer_rows=envs.SGLANG_MUSE_SPARK_EP_OFFLOAD_TRANSFER_ROWS.get(),
            max_pieces=envs.SGLANG_MUSE_SPARK_EP_OFFLOAD_MAX_PIECES.get(),
        )
        if plan:
            received, pulled = offload.exchange(plan)
            first_expert_id = offload.rank * num_local
            moved = [0] * num_local
            for piece in plan:
                if piece.owner == offload.rank:
                    moved[piece.expert - first_expert_id] += piece.end - piece.begin
            if any(moved):
                local_host = global_host[first_expert_id : first_expert_id + num_local]
                # From scalars: a host-to-device copy would wait for the exchange.
                keep = layout.counts.clone()
                for local, gone in enumerate(moved):
                    if gone:
                        keep[local : local + 1].sub_(gone)
                layout = layout.without_tails(keep)
                total = sum(local_host) - sum(moved)
                bounds_host = [0, total, total]

    total_rows = bounds_host[-1]
    row_capacity = _row_capacity(experts.top_k, num_local, experts.global_num_experts)
    groups = None
    if prefetch:  # one group of every local expert
        groups = _PaddedGroups.for_layout(layout, total_rows, row_capacity, shared.w13, shared.w2)
    gs13, gs2 = _global_scales(experts)
    row_expert = layout.row_expert(total_rows)
    sorted_token = layout.sorted_token
    first_valid = num_slots - total_rows
    down = None if group_size >= num_local else torch.empty(
        total_rows, hidden, dtype=hidden_states.dtype, device=device
    )
    if prefetch:
        # Wait only after the routing work and the all-gather are queued.
        torch.cuda.current_stream().wait_stream(shared.stream)
    for first_expert in range(0, num_local, group_size):
        n_exp = min(group_size, num_local - first_expert)
        group = slice(first_expert, first_expert + n_exp)
        index = first_expert // group_size
        lo, hi = bounds_host[index], bounds_host[index + 1]
        if hi == lo:
            continue
        offs = (layout.ends[group] - lo).to(torch.int32)
        if prefetch:
            w13, w2 = shared.w13[group], shared.w2[group]
        else:
            w13 = weights[: n_exp * 2 * inter * hidden].view(n_exp, 2 * inter, hidden)
            if first_expert:
                _experts_to_bf16(experts, group, w13, None)
        if not prefetch:
            w2 = None
        projected = _expert_rows(
            hidden_states,
            sorted_token[first_valid + lo :],
            hi - lo,
            w13,
            w2,
            offs,
            row_expert[lo:hi],
            gs13,
            experts=None if prefetch else (experts, group, weights),
            buffer_rows=_buffer_rows(hi - lo, row_capacity),
            groups=groups,
        )
        if hi - lo == total_rows:
            down = projected
        else:
            down[lo:hi] = projected
    if prefetch:
        # Every read of the shared buffer by this layer is queued.
        _prefetch_next_layer(experts, num_tokens, out)

    slot_row, slot_expert = layout.slot_row, local_ids.view(-1)
    if received:
        # Rows this rank computes for other ranks' experts, appended after its own.
        slot_expert = slot_expert.clone()
        helper_scales = [gs2]
        own_rows = total_rows if groups is None else groups.bound
        pieces_down = [down[:own_rows] if down is not None else hidden_states.new_empty((0, hidden))]
        global_order = torch.argsort(topk_ids.reshape(-1), stable=True)
        starts = [0]
        for count in global_host:
            starts.append(starts[-1] + count)
        torch.cuda.current_stream().wait_event(pulled)
        next_row = own_rows
        for slot_index, (index, (packed_a, packed_b)) in enumerate(sorted(received.items())):
            piece = plan[index]
            rows = piece.end - piece.begin
            slots = global_order[starts[piece.expert] + piece.begin : starts[piece.expert] + piece.end]
            w13 = torch.empty(1, 2 * inter, hidden, dtype=torch.bfloat16, device=device)
            w2 = torch.empty(1, hidden, inter, dtype=torch.bfloat16, device=device)
            expert_one = slice(piece.expert, piece.expert + 1)
            from sglang.kernels.ops.moe.muse_spark_hopper_layout import packed_to_bf16

            packed_to_bf16(packed_a.view(1, -1), offload.bases_a[expert_one], w13, True)
            packed_to_bf16(packed_b.view(1, -1), offload.bases_b[expert_one], w2, False)
            offs = torch.full((1,), rows, dtype=torch.int32, device=device)
            pieces_down.append(
                _expert_rows(
                    hidden_states,
                    torch.div(slots, topk, rounding_mode="floor"),
                    rows,
                    w13,
                    w2,
                    offs,
                    torch.zeros(rows, dtype=torch.int32, device=device),
                    offload.scale_a[expert_one],
                    # A smaller fixed size keeps every piece on one cached block.
                    buffer_rows=_buffer_rows(rows, row_capacity // 4),
                )
            )
            slot_row[slots] = torch.arange(next_row, next_row + rows, device=device)
            # Index assignment of a Python scalar synchronizes; index_fill_ does not.
            slot_expert.index_fill_(0, slots, num_local + slot_index)
            helper_scales.append(offload.scale_b[expert_one])
            next_row += rows
        rows_all = sum(piece.shape[0] for piece in pieces_down)
        down = torch.empty(
            _buffer_rows(rows_all, row_capacity),
            hidden,
            dtype=hidden_states.dtype,
            device=device,
        )
        torch.cat(pieces_down, out=down[:rows_all])
        gs2 = torch.cat(helper_scales)
    if down is None or down.shape[0] == 0:
        down = hidden_states.new_empty((1, hidden))  # every slot is computed elsewhere
    row_shift = slot_row
    if groups is not None:
        # Rows this rank computes for other ranks follow the padded block unshifted.
        row_shift = groups.shift
        if received:
            row_shift = torch.cat((row_shift, row_shift.new_zeros(len(received))))

    block_h = triton.next_power_of_2(hidden)
    _rows_norm_weighted_sum_kernel[(num_tokens,)](
        down,
        slot_row,
        slot_expert,
        gs2,
        experts._post_expert_norm_weight,
        topk_scores.contiguous(),
        out,
        row_shift,
        TOPK=topk,
        H=hidden,
        eps=experts._post_expert_norm_eps,
        WEIGHT_FIRST=experts._post_expert_norm_weight_first,
        BLOCK_H=block_h,
        SHIFTED=groups is not None,
        num_warps=8 if block_h >= 4096 else 4,
        num_stages=2,
    )


# Copy-engine expert exchange (sequence-parallel prefill): replaces the NCCL
# all-gather and reduce-scatter around the experts. Each rank stages its input
# shard in symmetric memory and pulls the peers' shards in ring order on a side
# stream while it plans the layer. Rows are laid out by expert, then by the ring
# position of their source shard, so the down projection runs in groups of ring
# positions: after a group's GEMM its tokens are final and their partial sums
# are pushed to the owners' inboxes while the next group computes. Every rank
# sums its partials in rank order in FP32. The layer's expert conversion runs
# beside the all-gather and the planning.

_EXCHANGES: dict = {}
# Tokens per program of the layout kernels (power of two).
_CHUNK = 256


class _ExpertExchange:
    """Symmetric staging and inbox slabs of one device's TP group.

    Slab 0 of a rank's buffer holds its staged input shard; slab i (1..world-1)
    receives the partial sums of its tokens from rank (rank + i) % world.
    Concurrent peer copies contend for the copy engines, so each direction has
    one stream."""

    def __init__(self, group, max_rows: int, hidden: int, device: torch.device):
        import torch.distributed._symmetric_memory as symm_mem

        self.world, self.rank = group.world_size, group.rank_in_group
        self.max_rows, self.hidden = max_rows, hidden
        self.buffer = symm_mem.empty(
            self.world * max_rows * hidden, dtype=torch.bfloat16, device=device
        )
        self.handle = symm_mem.rendezvous(self.buffer, group.device_group)
        self.pull_stream = torch.cuda.Stream(device=device)
        self.push_stream = torch.cuda.Stream(device=device)
        # Highest priority, so the concurrent expert conversion does not hold
        # the SMs; buffers still come from the current stream's pool.
        self.stream = torch.cuda.Stream(device=device, priority=-100)
        self._views: dict = {}

    def slabs(self, rows: int) -> list:
        """``slabs(rows)[peer][i]``: slab i of ``peer``'s buffer, ``rows`` rows."""
        views = self._views.get(rows)
        if views is None:
            size = self.max_rows * self.hidden
            views = self._views[rows] = [
                [
                    self.handle.get_buffer(peer, (rows, self.hidden), torch.bfloat16, i * size)
                    for i in range(self.world)
                ]
                for peer in range(self.world)
            ]
        return views

    def all_gather(self, shard: torch.Tensor, gathered: torch.Tensor) -> list:
        """Start gathering the peers' shards (not this rank's own) into
        ``gathered``; returns one arrival event per peer."""
        rows = shard.shape[0]
        slabs = self.slabs(rows)
        slabs[self.rank][0].copy_(shard)
        # Every rank has staged its shard and read its inbox for the last time.
        self.handle.barrier(channel=0)
        self.pull_stream.wait_stream(torch.cuda.current_stream())
        arrived = []
        with torch.cuda.stream(self.pull_stream):
            for step in range(1, self.world):
                peer = (self.rank + step) % self.world
                gathered[peer * rows : (peer + 1) * rows].copy_(slabs[peer][0])
                arrived.append(torch.cuda.Event())
                arrived[-1].record()
        return arrived

    def push(self, partial: torch.Tensor, rows: int, peers, ready: torch.cuda.Event) -> None:
        """After ``ready``, push ``peers``' partial sums and signal each peer."""
        slabs = self.slabs(rows)
        self.push_stream.wait_event(ready)
        with torch.cuda.stream(self.push_stream):
            for peer in peers:
                slabs[peer][(self.rank - peer) % self.world].copy_(
                    partial[peer * rows : (peer + 1) * rows]
                )
                self.handle.put_signal(peer, channel=1)

    def reduce(self, partial: torch.Tensor, rows: int, out: torch.Tensor) -> None:
        """out = this rank's shard of the sum of every rank's ``partial``."""
        for step in range(1, self.world):
            self.handle.wait_signal((self.rank + step) % self.world, channel=1)
        _sum_partials_kernel[(rows, triton.cdiv(self.hidden, 1024))](
            partial[self.rank * rows :],
            self.buffer,
            out,
            self.max_rows * self.hidden,
            H=self.hidden,
            RANK=self.rank,
            WORLD=self.world,
            BLOCK=1024,
        )
        torch.cuda.current_stream().wait_stream(self.push_stream)  # the pushes read ``partial``


@triton.jit
def _sum_partials_kernel(
    OWN, INBOX, OUT, SLAB, H: tl.constexpr, RANK: tl.constexpr, WORLD: tl.constexpr, BLOCK: tl.constexpr
):
    """OUT[row] = sum of ranks' partials of ``row`` in rank order in FP32 (own
    in OWN, rank r's in INBOX slab (r - RANK) % WORLD)."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < H
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for peer in tl.static_range(WORLD):
        if peer == RANK:
            x = tl.load(OWN + row * H + cols, mask=mask, other=0.0)
        else:
            slab = (peer - RANK + WORLD) % WORLD
            x = tl.load(INBOX + slab * SLAB + row * H + cols, mask=mask, other=0.0)
        acc += x.to(tl.float32)
    tl.store(OUT + row * H + cols, acc.to(OUT.dtype.element_ty), mask=mask)


@triton.jit
def _scaled_silu_and_mul_moved_kernel(
    X, ROW_EXPERT, SCALE, OUT, OUT_ROW, I: tl.constexpr, BLOCK: tl.constexpr
):
    """_scaled_silu_and_mul_kernel for X row r, stored to OUT row OUT_ROW[r]
    (skipped when negative)."""
    row = tl.program_id(0)
    dest = tl.load(OUT_ROW + row)
    if dest >= 0:
        scale = tl.load(SCALE + tl.load(ROW_EXPERT + row)).to(tl.float32)
        src = row.to(tl.int64) * (2 * I)
        for start in range(0, I, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            gate = tl.load(X + src + cols).to(tl.float32)
            up = tl.load(X + src + I + cols).to(tl.float32)
            gate = (gate * scale).to(tl.bfloat16).to(tl.float32)
            up = (up * scale).to(tl.bfloat16).to(tl.float32)
            gate = tl.where(tl.abs(gate) < 1.1754943508222875e-38, 0.0 * gate, gate)
            up = tl.where(tl.abs(up) < 1.1754943508222875e-38, 0.0 * up, up)
            out = tl.extra.cuda.libdevice.fast_dividef(gate, 1.0 + tl.exp(-gate)) * up
            out = tl.where(tl.abs(out) < 1.1754943508222875e-38, 0.0 * out, out)
            tl.store(OUT + dest * I + cols, out.to(tl.bfloat16))


def _exchange_group(experts):
    """The TP group the exchange runs over, or None."""
    if not envs.SGLANG_MUSE_SPARK_DENSE_PREFILL_EXCHANGE.get():
        return None
    from sglang.srt.layers import layernorm_sp
    from sglang.srt.runtime_context import get_parallel

    if not (layernorm_sp.layernorm_sp_enabled() and torch.distributed.is_initialized()):
        return None
    parallel = get_parallel()
    group = parallel.tp_group
    if group.world_size < 2 or parallel.moe_tp_size != 1:
        return None
    if experts.global_num_experts != group.world_size * experts.num_local_experts:
        return None
    return group


def _reserve_exchange(experts, device: torch.device) -> None:
    """Allocate the exchange's symmetric buffer before graph capture and KV sizing."""
    if device in _EXCHANGES or _deep_gemm_alignment() is None:
        return
    group = _exchange_group(experts)
    if group is None:
        return
    try:
        tokens = _max_forward_tokens()
    except ValueError:  # the scheduler config is not published yet
        return
    rows = -(-min(tokens, _SUB_BATCH_TOKENS) // group.world_size)
    _EXCHANGES[device] = exchange = _ExpertExchange(group, rows, experts.hidden_size, device)
    logger.info(
        "Dense prefill expert exchange: %.0f MiB of symmetric memory",
        exchange.buffer.numel() * exchange.buffer.element_size() / 2**20,
    )


def dense_prefill_exchange_supported(experts, shard: torch.Tensor, num_tokens: int) -> bool:
    exchange = _EXCHANGES.get(shard.device)
    return (
        exchange is not None
        and num_tokens <= _SUB_BATCH_TOKENS
        and shard.shape[0] <= exchange.max_rows
        and shard.shape[1] == exchange.hidden
        and shard.shape[0] * exchange.world >= num_tokens
        and experts._expert_map is not None
        # The layout kernels histogram the experts in power-of-two bins.
        and not experts.num_local_experts & (experts.num_local_experts - 1)
        and not experts.global_num_experts & (experts.global_num_experts - 1)
        and envs.SGLANG_MUSE_SPARK_DENSE_PREFILL_PREFETCH.get()
        and _deep_gemm_alignment() is not None
    )


def dense_prefill_moe_exchanged(
    experts: "MuseSpark1xFp4Experts",
    shard: torch.Tensor,
    topk_scores: torch.Tensor,
    topk_ids: torch.Tensor,
    num_tokens: int,
    group,
) -> torch.Tensor:
    """This rank's shard of the summed expert output. It is allocated here,
    inside the captured segment, so it comes from the graph pool."""
    out = torch.empty_like(shard)
    _dense_prefill_moe_exchange_into(
        experts, shard, topk_scores, topk_ids, num_tokens, group, out
    )
    return out


def _ring_splits(values, world: int) -> list:
    return sorted({int(v) for v in values if 0 < int(v) < world})


def _drop_tail(kept: list, expert: int, rows: int, world: int, rank: int) -> None:
    """Remove the expert's offloaded tail from its per-ring-position counts."""
    for source in range(world - 1, -1, -1):
        index = expert * world + (source - rank - 1) % world
        take = min(rows, kept[index])
        kept[index] -= take
        rows -= take
        if not rows:
            return


class _Segments:
    """Each expert's rows cut into groups at ``cuts[e]``, laid out group-major
    with each (group, expert) segment aligned: one psum layout per group."""

    def __init__(self, cuts: list, num_local: int, align: int):
        num_groups = len(cuts[0]) - 1
        self.cuts, self.segment, self.psum, self.base = cuts, [], [], []
        row = 0
        for g in range(num_groups):
            self.base.append(row)
            for expert in range(num_local):
                size = cuts[expert][g + 1] - cuts[expert][g]
                self.segment.append(row)
                self.psum.append(row - self.base[g] + size)
                row += -(-size // align) * align
        self.base.append(row)
        self.rows = row

    def table(self) -> list:
        return [c for cut in self.cuts for c in cut] + self.segment + self.psum


@triton.jit
def _segment_row(TABLE, seq, expert, NUM_LOCAL: tl.constexpr, GROUPS: tl.constexpr):
    """The buffer row of an expert's row ``seq`` in a _Segments table."""
    group = tl.zeros_like(seq)
    for g in tl.static_range(1, GROUPS):
        group += (seq >= tl.load(TABLE + expert * (GROUPS + 1) + g)).to(seq.dtype)
    cut = tl.load(TABLE + expert * (GROUPS + 1) + group)
    return tl.load(TABLE + NUM_LOCAL * (GROUPS + 1) + group * NUM_LOCAL + expert) + seq - cut


@triton.jit
def _chunk_tokens(rows, num_tokens, chunks, CHUNK: tl.constexpr):
    """Program c's tokens: chunk c % chunks of shard c // chunks, in token order."""
    c = tl.program_id(0)
    shard = c // chunks
    t = shard * rows + (c % chunks) * CHUNK + tl.arange(0, CHUNK)
    return c, shard, t, (t < num_tokens) & (t < (shard + 1) * rows)


_SIZES = ["num_tokens", "rows", "chunks", "rank"]  # one compiled kernel for every forward


@triton.jit(do_not_specialize=_SIZES)
def _route_counts_kernel(
    IDS, MAP, CHUNK_LOCAL, CHUNK_GLOBAL, COUNTS, num_tokens, rows, chunks, rank, WORLD: tl.constexpr,
    NUM_LOCAL: tl.constexpr, NUM_EXPERTS: tl.constexpr, TOPK: tl.constexpr, CHUNK: tl.constexpr,
):
    """A chunk's slots per local expert (CHUNK_LOCAL[c]) and per global expert
    (CHUNK_GLOBAL[c]), also added to COUNTS: the (local expert, ring position)
    block counts, then the global expert counts."""
    c, shard, t, valid = _chunk_tokens(rows, num_tokens, chunks, CHUNK)
    local = tl.zeros([NUM_LOCAL], dtype=tl.int32)
    glob = tl.zeros([NUM_EXPERTS], dtype=tl.int32)
    for k in tl.static_range(TOPK):
        g = tl.load(IDS + t * TOPK + k, mask=valid, other=-1)
        e = tl.load(MAP + g, mask=g >= 0, other=-1)
        glob += tl.histogram(g, NUM_EXPERTS, mask=g >= 0)
        local += tl.histogram(e, NUM_LOCAL, mask=e >= 0)
    tl.store(CHUNK_LOCAL + c * NUM_LOCAL + tl.arange(0, NUM_LOCAL), local)
    tl.store(CHUNK_GLOBAL + c * NUM_EXPERTS + tl.arange(0, NUM_EXPERTS), glob)
    position = (shard - rank - 1 + WORLD) % WORLD
    tl.atomic_add(COUNTS + tl.arange(0, NUM_LOCAL) * WORLD + position, local)
    tl.atomic_add(COUNTS + NUM_LOCAL * WORLD + tl.arange(0, NUM_EXPERTS), glob)


@triton.jit(do_not_specialize=_SIZES)
def _exchange_rows_kernel(
    IDS, MAP, CHUNK_LOCAL, TABLE, SLOT_ROW, SLOT_EXPERT, ROW_TOKEN, ROW_EXPERT, ROW_DEST,
    num_tokens, rows, chunks, rank, WORLD: tl.constexpr, NUM_LOCAL: tl.constexpr, TOPK: tl.constexpr,
    CHUNK: tl.constexpr, GATHER_GROUPS: tl.constexpr, DOWN_GROUPS: tl.constexpr,
):
    """For every slot of a chunk's tokens: its local expert SLOT_EXPERT, its down
    row SLOT_ROW (-1 when not local or offloaded) and, at its gate/up row r,
    ROW_TOKEN[r], ROW_EXPERT[r] and ROW_DEST[r] (its down row). A slot's place in
    its (expert, ring position) block counts the expert's earlier slots of the
    shard (a stable sort's order); offloaded slots are past the block's kept
    count. TABLE: rows before the block in its expert, kept rows, then the
    gate/up and down _Segments tables."""
    c, shard, t, valid = _chunk_tokens(rows, num_tokens, chunks, CHUNK)
    experts = tl.arange(0, NUM_LOCAL)
    base = tl.zeros([NUM_LOCAL], dtype=tl.int32)
    for i in range(0, chunks):
        earlier_chunk = (experts >= 0) & (i < c % chunks)
        base += tl.load(CHUNK_LOCAL + (shard * chunks + i) * NUM_LOCAL + experts, mask=earlier_chunk, other=0)
    hit = tl.zeros([CHUNK, NUM_LOCAL], dtype=tl.int32)
    for k in tl.static_range(TOPK):
        g = tl.load(IDS + t * TOPK + k, mask=valid, other=-1)
        e = tl.load(MAP + g, mask=g >= 0, other=-1)
        hit += (e[:, None] == experts[None, :]).to(tl.int32)
    # Slots of each expert in the shard's earlier tokens, then in this token's earlier slots.
    earlier = tl.cumsum(hit, axis=0) - hit + base[None, :]
    position = (shard - rank - 1 + WORLD) % WORLD
    gather = TABLE + 2 * NUM_LOCAL * WORLD
    down = gather + NUM_LOCAL * (3 * GATHER_GROUPS + 1)
    for k in tl.static_range(TOPK):
        g = tl.load(IDS + t * TOPK + k, mask=valid, other=-1)
        e = tl.load(MAP + g, mask=g >= 0, other=-1)
        mine = e[:, None] == experts[None, :]
        in_block = tl.sum(tl.where(mine, earlier, 0), axis=1)
        earlier += mine.to(tl.int32)
        local = e >= 0
        block = tl.maximum(e, 0) * WORLD + position
        keep = local & (in_block < tl.load(TABLE + NUM_LOCAL * WORLD + block, mask=local, other=0))
        seq = tl.load(TABLE + block, mask=local, other=0) + in_block
        gather_row = _segment_row(gather, seq, tl.maximum(e, 0), NUM_LOCAL, GATHER_GROUPS).to(tl.int64)
        down_row = _segment_row(down, seq, tl.maximum(e, 0), NUM_LOCAL, DOWN_GROUPS).to(tl.int64)
        tl.store(SLOT_EXPERT + t * TOPK + k, e, mask=valid)
        tl.store(SLOT_ROW + t * TOPK + k, tl.where(keep, down_row, -1), mask=valid)
        tl.store(ROW_TOKEN + gather_row, t, mask=keep)
        tl.store(ROW_EXPERT + gather_row, e, mask=keep)
        tl.store(ROW_DEST + gather_row, down_row, mask=keep)


@triton.jit(do_not_specialize=_SIZES + ["expert", "begin", "count", "first_row", "slot_expert"])
def _piece_rows_kernel(
    IDS, CHUNK_GLOBAL, TOKEN, SLOT_ROW, SLOT_EXPERT, expert, begin, count, first_row, slot_expert,
    num_tokens, rows, chunks, WORLD: tl.constexpr, NUM_EXPERTS: tl.constexpr, TOPK: tl.constexpr,
    CHUNK: tl.constexpr,
):
    """The slots of global ``expert`` at places [begin, begin + count) among its
    slots in slot order: place p's token goes to TOKEN[p - begin], its slot to
    down row first_row + p - begin with expert index ``slot_expert``."""
    c, shard, t, valid = _chunk_tokens(rows, num_tokens, chunks, CHUNK)
    base = tl.zeros([CHUNK], dtype=tl.int32)
    for i in range(0, WORLD * chunks):
        base += tl.load(CHUNK_GLOBAL + i * NUM_EXPERTS + expert + 0 * t, mask=valid & (i < c), other=0)
    hit = tl.zeros([CHUNK], dtype=tl.int32)
    for k in tl.static_range(TOPK):
        hit += (tl.load(IDS + t * TOPK + k, mask=valid, other=-1) == expert).to(tl.int32)
    place = base + tl.cumsum(hit, axis=0) - hit - begin
    for k in tl.static_range(TOPK):
        match = tl.load(IDS + t * TOPK + k, mask=valid, other=-1) == expert
        take = match & (place >= 0) & (place < count)
        tl.store(TOKEN + place, t, mask=take)
        tl.store(SLOT_ROW + t * TOPK + k, first_row + place, mask=take)
        tl.store(SLOT_EXPERT + t * TOPK + k, slot_expert, mask=take)
        place += match.to(tl.int32)


_PINNED_TABLES: dict = {}


def _table_to_device(values: list, device) -> torch.Tensor:
    """An int32 device copy without a host synchronization. The pinned buffer is
    rewritten only after the next layer's count copy, queued behind this one."""
    key = (device, len(values))
    pinned = _PINNED_TABLES.get(key)
    if pinned is None:
        pinned = _PINNED_TABLES[key] = torch.empty(len(values), dtype=torch.int32, pin_memory=True)
    pinned.copy_(torch.tensor(values, dtype=torch.int32))
    return pinned.to(device, non_blocking=True)


def _offloaded_rows(hidden_states, tokens, w13, w2, scale, out, buffer_rows: int) -> None:
    """``out`` = one offloaded expert's rows: the ``tokens``' rows through
    ``w13``, the scaled SiLU and ``w2`` ([2I, H] and [H, I]), each projection a
    dense GEMM; the down projection writes ``out`` in place."""
    count, hidden = out.shape
    inter = w2.shape[1]
    x = hidden_states.new_empty((buffer_rows, hidden))
    _gather_rows_kernel[(count,)](hidden_states, tokens, x, tokens, tokens, H=hidden, BLOCK=1024, SHIFTED=False)
    gate_up = x.new_empty((buffer_rows, 2 * inter))
    torch.mm(x[:count], w13.t(), out=gate_up[:count])
    act = x if inter == hidden else x.new_empty((buffer_rows, inter))
    zeros = torch.zeros(count, dtype=torch.int32, device=x.device)
    _scaled_silu_and_mul_kernel[(count,)](gate_up, zeros, scale, act, zeros, I=inter, BLOCK=1024, SHIFTED=False)
    torch.mm(act[:count], w2.t(), out=out)


@eager_on_graph
def _dense_prefill_moe_exchange_into(
    experts: "MuseSpark1xFp4Experts",
    shard: torch.Tensor,
    topk_scores: torch.Tensor,
    topk_ids: torch.Tensor,
    num_tokens: int,
    group,
    out: torch.Tensor,
) -> None:
    from sglang.kernels.ops.moe.muse_spark_hopper_layout import packed_to_bf16

    device = shard.device
    exchange = _EXCHANGES[device]
    world, rank = exchange.world, exchange.rank
    rows, hidden = shard.shape
    topk = topk_ids.shape[1]
    inter = experts.intermediate_size_per_partition
    num_local = experts.num_local_experts
    num_experts = experts.global_num_experts
    num_slots = num_tokens * topk
    num_blocks = num_local * world

    # The expert conversion needs no routing, so it starts at once. The routing
    # gather (it absorbs the ranks' skew), the per-chunk histograms (no sort),
    # the counts copy and the input staging run beside it on the priority
    # stream, which its grid cannot hold back; the host plans while the copy
    # engines gather.
    main = torch.cuda.current_stream()
    offload = _offload_exchange(experts)  # its first call runs collectives on this stream
    entry = main.record_event()
    exchange.stream.wait_stream(main)  # the previous layer's reads of the routing blocks
    with torch.cuda.stream(exchange.stream):
        routing = group.all_gatherv([topk_scores.contiguous(), topk_ids.contiguous()])
    shared = _shared_weights(experts, device)
    if shared.holds is not experts:
        _start_fill(experts, device, after=entry)
    scores = routing[0][:num_tokens]
    topk_ids = _planned_routing(routing[1][:num_tokens], num_experts)
    chunks = triton.cdiv(rows, _CHUNK)
    grid = (world * chunks,)
    layout = dict(CHUNK=_CHUNK, TOPK=topk)
    # No kernel on this stream may come first: the conversion's grid would hold it.
    counts = torch.empty(num_blocks + num_experts, dtype=torch.int32, device=device)
    chunk_local = torch.empty(grid[0], num_local, dtype=torch.int32, device=device)
    chunk_global = torch.empty(grid[0], num_experts, dtype=torch.int32, device=device)
    expert_map = experts._expert_map
    gathered = shard.new_empty((max(rows * world, _max_forward_tokens()), hidden))[: rows * world]
    shard = shard.contiguous()
    exchange.stream.wait_stream(main)
    with torch.cuda.stream(exchange.stream):
        counts.zero_()
        _route_counts_kernel[grid](
            topk_ids, expert_map, chunk_local, chunk_global, counts, num_tokens, rows, chunks, rank,
            WORLD=world, NUM_LOCAL=num_local, NUM_EXPERTS=num_experts, **layout,
        )
        pinned, counted = _counts_to_host(counts)
        arrived = exchange.all_gather(shard, gathered)
    hidden_states = gathered[:num_tokens]

    counted.synchronize()  # the one host synchronization of this layer
    host = pinned.tolist()
    kept = host[:num_blocks]

    plan, received, pulled = [], {}, None
    if offload is not None:
        global_host = host[num_blocks:]
        plan = plan_offload(
            global_host,
            offload.world,
            min_rows=envs.SGLANG_MUSE_SPARK_EP_OFFLOAD_MIN_ROWS.get(),
            transfer_rows=envs.SGLANG_MUSE_SPARK_EP_OFFLOAD_TRANSFER_ROWS.get(),
            max_pieces=envs.SGLANG_MUSE_SPARK_EP_OFFLOAD_MAX_PIECES.get(),
        )
        if plan:
            # Pulled after the expert input, on the same copy stream.
            received, pulled = offload.exchange(plan, exchange.pull_stream)
            for piece in plan:
                if piece.owner == offload.rank:
                    local = piece.expert - offload.rank * num_local
                    _drop_tail(kept, local, piece.end - piece.begin, world, rank)

    # The gate/up GEMM takes each expert's rows as one segment; down GEMM g
    # takes those of ring positions before down_splits[g], rounded up to the
    # alignment, so group g's tokens are final after it.
    align = _deep_gemm_alignment()
    down_splits = _ring_splits(envs.SGLANG_MUSE_SPARK_DENSE_PREFILL_EXCHANGE_SPLITS.get(), world)
    before, gather_cuts, down_cuts = [], [], []
    for expert in range(num_local):
        done, ends = 0, []
        for index in range(expert * world, (expert + 1) * world):
            before.append(done)
            done += kept[index]
            ends.append(done)
        gather_cuts.append([0, done])
        down_cuts.append([0, *[min(-(-ends[s - 1] // align) * align, done) for s in down_splits], done])
    gather_segments = _Segments(gather_cuts, num_local, align)
    down_segments = _Segments(down_cuts, num_local, align)
    padded_rows = down_segments.rows
    pieces = sorted(received)
    piece_rows = sum(plan[index].end - plan[index].begin for index in pieces)
    row_capacity = _row_capacity(experts.top_k, num_local, num_experts)
    buffer_rows = _buffer_rows(padded_rows, row_capacity)
    gather_table = gather_segments.table()
    table = _table_to_device(before + kept + gather_table + down_segments.table(), device)
    gather_psum = table[2 * num_blocks + len(gather_table) - len(gather_segments.psum) :][
        : len(gather_segments.psum)
    ]
    down_psum = table[-len(down_segments.psum) :]

    slot_row = torch.empty(num_slots, dtype=torch.int64, device=device)
    slot_expert = torch.empty(num_slots, dtype=torch.int32, device=device)
    row_token, row_dest = torch.empty((2, buffer_rows), dtype=torch.int64, device=device)
    row_expert = torch.empty(buffer_rows, dtype=torch.int32, device=device)
    piece_token = torch.empty(max(piece_rows, 1), dtype=torch.int32, device=device)
    x = torch.empty(buffer_rows, hidden, dtype=shard.dtype, device=device)
    exchange.stream.wait_stream(main)
    gathered_rows = torch.cuda.Event()
    with torch.cuda.stream(exchange.stream):
        row_token.fill_(-1)
        row_dest.fill_(-1)
        row_expert.zero_()
        _exchange_rows_kernel[grid](
            topk_ids, expert_map, chunk_local, table, slot_row, slot_expert, row_token, row_expert,
            row_dest, num_tokens, rows, chunks, rank, WORLD=world, NUM_LOCAL=num_local,
            GATHER_GROUPS=1, DOWN_GROUPS=len(down_splits) + 1, **layout,
        )
        next_row = 0
        for slot_index, index in enumerate(pieces):
            piece = plan[index]
            _piece_rows_kernel[grid](
                topk_ids, chunk_global, piece_token[next_row:], slot_row, slot_expert, piece.expert,
                piece.begin, piece.end - piece.begin, padded_rows + next_row, num_local + slot_index,
                num_tokens, rows, chunks, WORLD=world, NUM_EXPERTS=num_experts, **layout,
            )
            next_row += piece.end - piece.begin
        gathered[rank * rows : (rank + 1) * rows].copy_(shard)
        exchange.stream.wait_event(arrived[-1])  # every peer's shard
        if padded_rows:
            _gather_rows_kernel[(padded_rows,)](
                hidden_states, row_token, x, row_expert, row_expert, H=hidden, BLOCK=1024, SHIFTED=False
            )
        gathered_rows.record()

    gs13, gs2 = _global_scales(experts)
    dg = _deep_gemm()
    expected_m = row_capacity // num_local

    def grouped_gemm(a, w, d, segments, psum, g):
        if segments.psum[(g + 1) * num_local - 1]:
            dg.m_grouped_bf16_gemm_nt_contiguous(
                a[segments.base[g] :],
                w,
                d[segments.base[g] :],
                psum[g * num_local : (g + 1) * num_local],
                use_psum_layout=True,
                expected_m_for_psum_layout=expected_m,
            )

    gate_up = torch.empty(buffer_rows, 2 * inter, dtype=shard.dtype, device=device)
    main.wait_stream(shared.stream)  # this layer's BF16 experts
    main.wait_event(gathered_rows)
    grouped_gemm(x, shared.w13, gate_up, gather_segments, gather_psum, 0)
    act = x if inter == hidden else torch.empty(buffer_rows, inter, dtype=x.dtype, device=device)
    if padded_rows:
        _scaled_silu_and_mul_moved_kernel[(padded_rows,)](
            gate_up, row_expert, gs13, act, row_dest, I=inter, BLOCK=1024
        )
    del gate_up
    down = torch.empty(
        _buffer_rows(padded_rows + piece_rows, row_capacity), hidden, dtype=x.dtype, device=device
    )
    # One fixed-size buffer for every batch (see _ROW_CAPACITY_FACTOR).
    partial = shard.new_empty((max(rows * world, _max_forward_tokens()), hidden))[: rows * world]
    if num_tokens < rows * world:
        partial[num_tokens:].zero_()
    weight_first = experts._post_expert_norm_weight_first
    block_h = triton.next_power_of_2(hidden)
    for g in range(len(down_splits) + 1):
        grouped_gemm(act, shared.w2, down, down_segments, down_psum, g)
        if g == 0 and received:
            # Rows this rank computes for other ranks' experts, after its own.
            helper_scales = [gs2]
            next_row = padded_rows
            main.wait_event(pulled)
            for index in pieces:
                piece = plan[index]
                count = piece.end - piece.begin
                packed_a, packed_b = received[index]
                w13 = torch.empty(1, 2 * inter, hidden, dtype=torch.bfloat16, device=device)
                w2 = torch.empty(1, hidden, inter, dtype=torch.bfloat16, device=device)
                expert_one = slice(piece.expert, piece.expert + 1)
                packed_to_bf16(packed_a.view(1, -1), offload.bases_a[expert_one], w13, True)
                packed_to_bf16(packed_b.view(1, -1), offload.bases_b[expert_one], w2, False)
                _offloaded_rows(
                    hidden_states, piece_token[next_row - padded_rows :][:count], w13[0], w2[0],
                    offload.scale_a[expert_one], down[next_row : next_row + count],
                    _buffer_rows(count, row_capacity // 4),
                )
                helper_scales.append(offload.scale_b[expert_one])
                next_row += count
            gs2 = torch.cat(helper_scales)
        # The tokens of this group's shards are final: sum and push each.
        lo = down_splits[g - 1] if g else 0
        hi = down_splits[g] if g < len(down_splits) else world
        peers = [(rank + 1 + pos) % world for pos in range(lo, hi)]
        for peer in peers:
            first = peer * rows
            count = min(rows, num_tokens - first)
            if count > 0:
                _rows_norm_weighted_sum_kernel[(count,)](
                    down,
                    slot_row[first * topk :],
                    slot_expert[first * topk :],
                    gs2,
                    experts._post_expert_norm_weight,
                    scores[first:],
                    partial[first:],
                    slot_row,
                    TOPK=topk,
                    H=hidden,
                    eps=experts._post_expert_norm_eps,
                    WEIGHT_FIRST=weight_first,
                    BLOCK_H=block_h,
                    SHIFTED=False,
                    num_warps=8 if block_h >= 4096 else 4,
                    num_stages=2,
                )
            if peer != rank:  # each shard leaves as soon as it is summed
                exchange.push(partial, rows, [peer], main.record_event())
    exchange.reduce(partial, rows, out)
