"""Grouped-GEMM prefill path for Muse NVFP4 experts on the Marlin backend (SM90).

Marlin's W4A16 MoE GEMM runs on mma.sync tiles aimed at small batches; once M
is large, the same expert weights feed a grouped BF16 GEMM much better. This
path uses the same dtypes and weights, with FP32 accumulation. It reads the
same Marlin-packed expert tensors (no second copy of the
experts), dequantizes them to BF16 in bounded column chunks and runs grouped
BF16 GEMMs.

It keeps Marlin's rounding points (``moe_wna16_marlin`` epilogue): each GEMM
output is ``bf16(bf16(acc) * global_scale)``, with the stock ``silu_and_mul`` in
between. Routing weights are not applied in the GEMMs (Marlin runs with
``mul_topk_weights=False``). When w2 fits in ``MAX_FINALIZE_CHUNKS`` column
chunks (``layer._prefill_moe_fused_finalize``, fixed by ``prepare``), the w2
output is not scattered into a per-slot ``[tokens, top_k, hidden]`` buffer:
``finalize_sorted_rows`` reads the sorted rows and applies the post-expert
norm and the weighted top-k sum with the same operations and order as
``fused_post_expert_norm_weighted_sum``. Otherwise the path writes that
per-slot buffer and the stock finalize consumes it. The accumulation
inside the GEMM is torch's ``grouped_mm`` instead of Marlin's tiles, so the
results are not bit-identical to the Marlin path. Everything is shape-static
and free of host syncs, so it is captured in the prefill CUDA graph.

The w13 epilogue (global scale with one BF16 rounding, stock SiLU-and-mul,
store into the activation tile) runs as one JIT kernel,
``muse_prefill_scale_silu.cuh``, with the same rounding points as the
separate kernels; if it cannot be built, the separate kernels run.

The expert order is a stable counting sort of the slot keys (two Triton
passes, no atomics), equal to ``torch.sort(stable=True)``.

Each w13 chunk is dequantized on the consumer stream, into one buffer,
immediately before the grouped GEMM that reads it. Routed rows use the
same kernel and the same weight arguments. The kernel skips experts
with no routed rows, and the grouped GEMM does not read those tiles.

``prepare`` picks the path once per layer after the Marlin repack and
``use_for`` gates each pass on ``forward_mode.is_extend_without_speculative()``
plus the layer's padded-token threshold, so decode, verify, idle and draft
dispatches use Marlin. Set ``SGLANG_MUSE_PREFILL_MOE_DISABLE`` to keep Marlin
for prefill as well. The decision reads expert shapes and dtypes, static device
properties, the inherited environment and the shared ForwardBatch. These
inputs agree across ranks only on homogeneous nodes with identical
configuration. Heterogeneous nodes must disable this path; there is no construction-time consensus here.

Layout read here; it inverts ``prepare_moe_nvfp4_layer_for_marlin``
(layers/quantization/marlin_utils_fp4.py):
  * ``w13_weight``/``w2_weight``: int32 ``[E, K/16, 2N]`` from ``gptq_marlin_repack``
    (4-bit, no perm): 16x64 tiles, word ``th*4+w`` of a tile packs rows
    ``64nt+16w+th//4 (+8)`` and k ``16kt+2(th%4)+{0,1,8,9}`` in nibble order
    ``(k%2)*4 + hi*2 + k//8``.
  * ``*_weight_scale``: ``[E, K/16, N]`` bytes; the FP8 scale of (row n, group g)
    sits at flat ``g*N+n`` after an 8x8 transpose per 64 and a [0,2,1,3] swap
    per 4, stored as the high byte of ``half(s*128) << 1``. Marlin's BF16 decode
    gives ``s*128`` for ``s >= 1/64`` and underflows to 0 below.
  * ``*_weight_scale_2``: BF16 ``[E]``, ``bf16(gs) * 2**119`` (w13 holds the gate
    column only); the FP4 decode contributes ``2**-126``.
"""

from __future__ import annotations

import enum
import functools
import logging
import math
from typing import TYPE_CHECKING, Iterator, NamedTuple, Optional

import torch
import triton
import triton.language as tl

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

# Transient BF16 weight chunk shared by all local experts, allocated per call like
# Marlin's own intermediates (inside a CUDA graph it comes from the graph pool).
# _chunk_rows halves each weight's row span until one chunk per local expert
# fits this bound, so the extra weight memory stays bounded at any shape.
WBUF_BYTES = 512 << 20

_DQ_BKT = 8
_ROW_BD = 1024


class _RowOp(enum.IntEnum):
    """Row movement done by ``_rows_kernel`` (its MODE), for row r of the expert order."""

    GATHER = 0  # dst[r] = src[perm[r] // top_k]: token rows into expert order
    SCATTER = 1  # dst[perm[r]] = src[r]: back to the [token, slot] order
    COPY = 2  # dst[r] = src[r]


@triton.jit(do_not_specialize=["HALF", "BASE0", "BASE1"])
def _dequant_kernel(
    q_ptr,
    s_ptr,
    out_ptr,
    offs_ptr,
    N,
    K,
    NR,
    HALF,
    BASE0,
    BASE1,
    BKT: tl.constexpr,
):
    """out[e, j, k] = e2m1 * marlin_scale for weight row n(j) of expert e (exact in BF16).

    One program: 64 output rows (one Marlin n-tile) x BKT k-tiles of 16. Each k-tile of
    the n-tile is 128 contiguous int32: word tc*16 + tr*4 + w (tc = n%8) holds rows
    64nt + 16w + 8hi + tc and k = 16kt + 8b + 2tr + a in nibble a*4 + hi*2 + b
    (gptq_marlin_repack, num_bits=4, no perm). The words are loaded once, decoded in
    that order, and permuted in registers to row-major [64, BKT*16].
    """
    e = tl.program_id(0)
    end = tl.load(offs_ptr + e)
    start = tl.load(offs_ptr + tl.maximum(e - 1, 0))
    # Experts with no routed rows are skipped; the grouped GEMM never reads them.
    live = end > tl.where(e > 0, start, 0)
    row0 = tl.program_id(1) * 64
    nt = tl.where(row0 < HALF, BASE0 + row0, BASE1 + row0 - HALF) // 64
    kt0 = tl.program_id(2) * BKT
    e64 = e.to(tl.int64)

    i_kt = tl.arange(0, BKT)[:, None, None, None, None, None, None]
    i_tc = tl.arange(0, 8)[None, :, None, None, None, None, None]
    i_tr = tl.arange(0, 4)[None, None, :, None, None, None, None]
    i_w = tl.arange(0, 4)[None, None, None, :, None, None, None]
    i_a = tl.arange(0, 2)[None, None, None, None, :, None, None]
    i_hi = tl.arange(0, 2)[None, None, None, None, None, :, None]
    i_b = tl.arange(0, 2)[None, None, None, None, None, None, :]

    words = tl.load(
        q_ptr
        + e64 * (K // 16) * (2 * N)
        + (kt0 + i_kt) * (2 * N)
        + nt * 128
        + i_tc * 16
        + i_tr * 4
        + i_w,
        mask=live,
        other=0,
    )
    nib = words >> ((i_a * 4 + i_hi * 2 + i_b) * 4)
    # Marlin's BF16 placement (dequant.h): sign -> bit 31, e2m1 exponent/mantissa ->
    # bits 24..22,
    # i.e. e2m1 * 2**-126 (0.5 is subnormal; mul.f32 keeps it), then * 2**126 exactly.
    val = (((nib << 28) & -2147483648) | ((nib << 22) & 0x01C00000)).to(
        tl.float32, bitcast=True
    )
    val = val * 8.507059173023462e37

    # Block scale of (row 64nt + 8m + tc, k-tile kt), m = 2w + hi: byte kt*N + 64nt +
    # 8tc +
    # pos(m) after marlin_permute_scales (8x8 transpose) and the [0,2,1,3] swap.
    b = tl.load(
        s_ptr
        + e64 * (K // 16) * N
        + (kt0 + i_kt) * N
        + nt * 64
        + i_tc * 8
        + (i_w // 2) * 4
        + i_hi * 2
        + i_w % 2,
        mask=live,
        other=0,
    ).to(tl.int32)
    # Marlin's BF16 decode (dequant_fp8_scales): bit 7 -> exponent MSB, bits 6..0 ->
    # bits 10..4;
    # s*128 for s >= 1/64, and a product that underflows to 0 below.
    sbits = (((b & 127) << 4) | 16384) << 16
    sv = tl.where(b >= 128, sbits.to(tl.float32, bitcast=True), 0.0)
    wq = (val * sv).to(tl.bfloat16)

    # [kt, tc, tr, w, a, hi, b] -> [w, hi, tc | kt, b, tr, a] = [row in tile, k in
    # block].
    wq = tl.reshape(tl.permute(wq, (3, 5, 1, 0, 6, 2, 4)), (64, BKT * 16))
    rows = row0 + tl.arange(0, 64)[:, None]
    cols = kt0 * 16 + tl.arange(0, BKT * 16)[None, :]
    tl.store(out_ptr + e64 * NR * K + rows * K + cols, wq, mask=live)


# MODE takes _RowOp values.
@triton.jit
def _rows_kernel(
    src_ptr,
    dst_ptr,
    perm_ptr,
    key_ptr,
    g_ptr,
    offs_ptr,
    E_LAST,
    SRC_STRIDE,
    DST_STRIDE,
    DST_COL0,
    TOPK,
    D: tl.constexpr,
    MODE: tl.constexpr,
    SCALE: tl.constexpr,
    BD: tl.constexpr,
):
    """Row r of the expert-sorted order: gather / scatter / copy, optionally scaled
    by the per-expert global scale with one BF16 rounding (as Marlin's __hmul2)."""
    r = tl.program_id(0)
    live = r < tl.load(offs_ptr + E_LAST)
    if MODE == 2:
        src_row = r
        dst_row = r
    else:
        slot = tl.load(perm_ptr + r, mask=live, other=0)
        if MODE == 0:
            src_row = slot // TOPK
            dst_row = r
        else:
            src_row = r
            dst_row = slot
    if SCALE:
        eid = tl.load(key_ptr + r, mask=live, other=0)
        g = tl.load(g_ptr + eid, mask=live, other=0.0).to(tl.float32)
    src = src_ptr + src_row.to(tl.int64) * SRC_STRIDE
    dst = dst_ptr + dst_row.to(tl.int64) * DST_STRIDE + DST_COL0
    for d0 in range(0, D, BD):
        d = d0 + tl.arange(0, BD)
        m = live & (d < D)
        x = tl.load(src + d, mask=m, other=0.0)
        if SCALE:
            x = (x.to(tl.float32) * g).to(
                dst_ptr.dtype.element_ty, fp_downcast_rounding="rtne"
            )
        tl.store(dst + d, x, mask=m)


def _row_pass(
    op, src, dst, *, perm, sorted_ids, offs, rows, cols, dst_col0=0, top_k=1, scale=None
) -> None:
    """Move ``cols`` columns of every routed row (``op``), writing at column ``dst_col0``.

    ``scale`` is a per-expert BF16 vector applied with one BF16 rounding (as Marlin's
    __hmul2); without it the kernel never reads its scale pointer.
    """
    _rows_kernel[(rows,)](
        src,
        dst,
        perm,
        sorted_ids,
        scale if scale is not None else sorted_ids,
        offs,
        offs.numel() - 1,
        src.stride(0),
        dst.stride(0),
        dst_col0,
        top_k,
        D=cols,
        MODE=int(op),
        SCALE=scale is not None,
        BD=_ROW_BD,
        num_warps=4,
    )


def dequant_chunk(qweight, scales, out, offs, *, n_full, half, base0, base1) -> None:
    """Dequantize rows [base0, base0+half) and [base1, base1+out.shape[1]-half) of
    every expert into ``out`` [E, rows, K] (BF16, row-major)."""
    experts, rows, k = out.shape
    grid = (experts, rows // 64, k // (16 * _DQ_BKT))
    _dequant_kernel[grid](
        qweight,
        scales.view(torch.uint8),
        out,
        offs,
        n_full,
        k,
        rows,
        half,
        base0,
        base1,
        BKT=_DQ_BKT,
        num_warps=4,
    )


# Slots per program of the counting order: a tile of keys and its stable ranks.
_ORDER_BLOCK = 1024


@triton.jit(do_not_specialize=["R", "T"])
def _order_count_kernel(key_ptr, hist_ptr, R, T, E: tl.constexpr, B: tl.constexpr):
    """hist[e, t] = slots of tile t whose key is e (a negative key counts as E)."""
    e = tl.program_id(0)
    t = tl.program_id(1)
    r = t * B + tl.arange(0, B)
    key = tl.load(key_ptr + r, mask=r < R, other=-1)
    key = tl.where(key < 0, E, key)
    n = tl.sum(((r < R) & (key == e)).to(tl.int32), 0)
    tl.store(hist_ptr + e * T + t, n)


@triton.jit(do_not_specialize=["R", "T"])
def _order_place_kernel(
    key_ptr,
    prefix_ptr,
    ends_ptr,
    perm_ptr,
    sorted_ptr,
    slot_row_ptr,
    R,
    T,
    E: tl.constexpr,
    B: tl.constexpr,
):
    """Stable placement: slot r of key e lands after every earlier slot of key e.

    ``ends[e]`` are the cumulative slots of keys <= e and ``prefix[e, t]`` the
    cumulative slots of key e in tiles <= t, so the destinations of different
    (key, tile) programs are disjoint and need no atomics. ``slot_row`` is the
    inverse of ``perm``: the sorted row of each slot.
    """
    e = tl.program_id(0)
    t = tl.program_id(1)
    r = t * B + tl.arange(0, B)
    key = tl.load(key_ptr + r, mask=r < R, other=-1)
    key = tl.where(key < 0, E, key)
    match = (r < R) & (key == e)
    rank = tl.cumsum(match.to(tl.int32), 0) - 1
    tile_base = tl.load(prefix_ptr + e * T + t - 1, mask=t > 0, other=0)
    expert_base = tl.load(ends_ptr + e - 1, mask=e > 0, other=0)
    dst = expert_base + tile_base + rank
    tl.store(perm_ptr + dst, r, mask=match)
    tl.store(sorted_ptr + dst, e, mask=match)
    tl.store(slot_row_ptr + r, dst, mask=match)


def _expert_order(local_topk_ids: torch.Tensor, experts: int) -> _ExpertOrder:
    """The order of the slots that the stable sort of their keys gives.

    Non-local slots (negative ids) get key ``experts``: they land after every
    local slot, outside ``offs[-1]``. Shape-static, no host sync.
    """
    key = local_topk_ids.reshape(-1).to(torch.int32)
    rows = key.numel()
    if rows == 0:
        return _ExpertOrder(key, key.clone(), key.new_zeros((experts,)), key.clone())
    tiles = triton.cdiv(rows, _ORDER_BLOCK)
    grid = (experts + 1, tiles)
    hist = key.new_empty((experts + 1, tiles))
    _order_count_kernel[grid](
        key, hist, rows, tiles, E=experts, B=_ORDER_BLOCK, num_warps=4
    )
    prefix = torch.cumsum(hist, 1, dtype=torch.int32)
    ends = torch.cumsum(prefix[:, -1], 0, dtype=torch.int32)
    perm = torch.empty_like(key)
    key_sorted = torch.empty_like(key)
    slot_row = torch.empty_like(key)
    _order_place_kernel[grid](
        key,
        prefix,
        ends,
        perm,
        key_sorted,
        slot_row,
        rows,
        tiles,
        E=experts,
        B=_ORDER_BLOCK,
        num_warps=4,
    )
    return _ExpertOrder(key_sorted, perm, ends[:experts], slot_row)


def _grouped_mm_fn():
    return getattr(torch.nn.functional, "grouped_mm", None)


def _silu_and_mul():
    from sglang.kernels.ops.activation.activation import silu_and_mul

    return silu_and_mul


@functools.lru_cache(maxsize=1)
def _scale_silu_module():
    """The fused w13 epilogue (``elementwise/muse_prefill_scale_silu.cuh``), or None.

    Built by the stock JIT with the stock activation flags. Without it,
    ``expert_outputs`` runs the separate scale, ``silu_and_mul`` and copy
    kernels, which give the same bytes.
    """
    try:
        from sglang.kernels.jit.utils import get_activation_cuda_cflags, load_jit

        return load_jit(
            "muse_prefill_scale_silu",
            cuda_files=["elementwise/muse_prefill_scale_silu.cuh"],
            cuda_wrappers=[("run", "sglang::MusePrefillScaleSilu::run")],
            extra_cuda_cflags=get_activation_cuda_cflags(),
        )
    except Exception:
        logger.warning(
            "Fused prefill MoE epilogue unavailable; using separate kernels",
            exc_info=True,
        )
        return None


# Row granularity of a dequant chunk: the w13 pass moves the paired gate
# and up halves of a column tile together, the w2 pass a single projection.
_CHUNK_ROWS_PAIRED = 128
_CHUNK_ROWS_SINGLE = 64


def _chunk_rows(n_full: int, k: int, experts: int, paired: bool) -> int:
    """Largest halving of ``n_full`` whose per-expert BF16 chunk fits WBUF_BYTES.

    ``paired`` picks the granularity: the w13 chunk pairs the gate and up
    halves of each column tile (128-row unit), the w2 chunk holds one
    projection (64-row unit). ``n_full`` is a multiple of twice the unit at
    every call site (the shape contract keeps ``inter`` and ``hidden``
    multiples of 128), so halving preserves the gate/up alignment.
    """
    unit = _CHUNK_ROWS_PAIRED if paired else _CHUNK_ROWS_SINGLE
    rows = n_full
    while rows % (2 * unit) == 0 and experts * rows * k * 2 > WBUF_BYTES:
        rows //= 2
    return rows


def global_scales(layer) -> tuple[torch.Tensor, torch.Tensor]:
    """Marlin's BF16 global scales without the FP4 decode's 2**-126 (exact)."""
    return tuple(
        (s.float() * 2.0**-126).to(torch.bfloat16).contiguous()
        for s in (layer.w13_weight_scale_2, layer.w2_weight_scale_2)
    )


def expert_outputs(
    layer, hidden_states: torch.Tensor, local_topk_ids: torch.Tensor
) -> torch.Tensor:
    """Same contract as ``_marlin_expert_outputs``: [tokens, top_k, hidden] BF16;
    rows of non-local slots are left unwritten, as Marlin leaves them."""
    num_tokens, k = hidden_states.shape
    top_k = local_topk_ids.shape[1]
    rows = num_tokens * top_k
    _, g2 = layer._prefill_moe_global_scales
    order = _expert_order(local_topk_ids, layer.num_local_experts)
    moves = dict(
        perm=order.perm, sorted_ids=order.key_sorted, offs=order.offs, rows=rows
    )

    out = None
    for col0, y in _w2_column_chunks(layer, hidden_states, top_k, order):
        if out is None:
            # The generator has released x_sorted before yielding its first chunk.
            out = hidden_states.new_empty((rows + 1, k))
        _row_pass(
            _RowOp.SCATTER, y, out, cols=y.shape[1], dst_col0=col0, scale=g2, **moves
        )
        del y
    return out[:rows].view(num_tokens, top_k, k)


def use_for(
    layer, num_tokens: int, forward_batch: Optional[ForwardBatch] = None
) -> bool:
    """Per-step dispatch: an extend-style pass of at least ``min_tokens`` (padded) tokens.

    Only the forward mode and the padded token count are read, and both are
    fixed when a CUDA graph is captured: the decision made at capture time is
    what replays. The mode check is the upstream
    ``ForwardMode.is_extend_without_speculative()``: EXTEND, MIXED (chunked
    prefill), SPLIT_PREFILL and DLLM_EXTEND may take the path; DECODE,
    TARGET_VERIFY, IDLE and DRAFT_EXTEND_V2 never do, and a caller that
    passes no forward batch keeps Marlin.
    """
    min_tokens = getattr(layer, "_prefill_moe_min_tokens", 0)
    if min_tokens <= 0 or num_tokens < min_tokens:
        return False
    mode = getattr(forward_batch, "forward_mode", None)
    return mode is not None and mode.is_extend_without_speculative()


def _unsupported_reason(layer) -> Optional[str]:
    if not 1 <= getattr(layer, "top_k", 0) <= getattr(layer, "global_num_experts", 0):
        return "top_k must be between one and the global expert count"
    if _grouped_mm_fn() is None:
        return "torch has no grouped_mm"
    w13 = layer.w13_weight
    if (
        w13.device.type != "cuda"
        or torch.cuda.get_device_capability(w13.device)[0] != 9
    ):
        return "needs an SM90 CUDA device"
    if getattr(layer, "moe_tp_size", None) != 1:
        return "expert TP is not supported"
    e, k, inter = (
        layer.num_local_experts,
        layer.hidden_size,
        layer.intermediate_size_per_partition,
    )
    if k % (16 * _DQ_BKT) or inter % (16 * _DQ_BKT) or inter % 128:
        return f"unsupported shape hidden={k} intermediate={inter}"
    expected = {
        "w13_weight": ((e, k // 16, 4 * inter), torch.int32),
        "w2_weight": ((e, inter // 16, 2 * k), torch.int32),
        "w13_weight_scale": ((e, k // 16, 2 * inter), torch.float8_e4m3fn),
        "w2_weight_scale": ((e, inter // 16, k), torch.float8_e4m3fn),
        "w13_weight_scale_2": ((e,), torch.bfloat16),
        "w2_weight_scale_2": ((e,), torch.bfloat16),
    }
    for name, (shape, dtype) in expected.items():
        t = getattr(layer, name, None)
        if t is None or tuple(t.shape) != shape or t.dtype != dtype:
            return f"unexpected Marlin tensor {name}"
    return None


# First-order model: dequantizing every local expert is a fixed cost
# proportional to E_local*H*I, set against the saving per local routed
# row. The crossover scales with E_total/top_k, because one token
# contributes top_k*E_local/E_total local rows.
# Reference dense BF16 throughput divided by reference SM count and
# discounted by two for the estimate; scale by the live device SM count.
# These are cost priors, not architectural limits or device identification.
_SM90_BF16_FLOPS_PER_SM = 494e12 / 132 / 2
# Empirical utilization prior for this packed-to-BF16 dequant kernel class:
# A utilization prior, not a bandwidth guarantee on every device.
# Scale the prior by each device's clock/bus; missing metadata keeps stock.
_DRAM_UTILIZATION = 0.675
# Compare dequantization plus grouped BF16 GEMM with stock Marlin.
# Require 25% more amortizable work to allow for cost-model error; this
# safety policy is not a hardware constant or a guaranteed speedup.
# Apply the margin only after the layer passes the eligibility checks.
_BREAK_EVEN_MARGIN = 1.25


def _dram_rate(memory_clock_khz, bus_width_bits):
    """Estimate byte/s from DDR clock in kHz and physical bus width."""
    if not all(
        isinstance(v, (int, float)) and math.isfinite(v) and v > 0
        for v in (memory_clock_khz, bus_width_bits)
    ):
        return None
    return memory_clock_khz * 1000 * 2 * (bus_width_bits / 8) * _DRAM_UTILIZATION


@functools.lru_cache(maxsize=1)
def _sm90_device_rates() -> Optional[tuple[float, float]]:
    """(conservative BF16 flop/s, DRAM bytes/s) of this rank's device.

    ``None`` where the derivation cannot run: no CUDA, or a capability other
    than the SM90 the model's stock helper admits. Compute scales with SM
    count; DRAM peak comes from the rank's memory clock and bus width.
    These static estimates assume homogeneous devices across ranks.
    """
    if not torch.cuda.is_available():
        return None
    try:
        properties = torch.cuda.get_device_properties()
        from triton.runtime import driver

        memory = driver.active.utils.get_device_properties(torch.cuda.current_device())
        dram_bytes_s = _dram_rate(memory["mem_clock_rate"], memory["mem_bus_width"])
    except (RuntimeError, ValueError, KeyError, AttributeError, TypeError):
        return None
    if properties.major != 9 or dram_bytes_s is None:
        return None
    return (
        _SM90_BF16_FLOPS_PER_SM * properties.multi_processor_count,
        dram_bytes_s,
    )


def min_tokens_for(
    experts: int,
    global_experts: int,
    hidden: int,
    inter: int,
    top_k: int,
    flops_per_s: float,
    dram_bytes_per_s: float,
) -> int:
    """The padded token count where dequant + grouped GEMM amortizes.

    Every call pays a fixed dequantization of all local experts to BF16,
    a cost proportional to E_local*H*I, whatever the batch size. The
    crossover scales with E_total/top_k: one token contributes
    top_k*E_local/E_total local routed rows. The break-even is that fixed
    cost over the saving per local routed row, and the returned threshold
    applies the margin to it, in tokens. ``None``-free by construction:
    the saving is strictly positive, so the result is at least one.
    """
    packed = experts * ((2 * inter + inter) * (hidden // 2 + hidden // 16))
    bf16_out = 2 * experts * (2 * inter * hidden + inter * hidden)
    fixed_s = (packed + bf16_out) / dram_bytes_per_s
    row_flops = 2.0 * hidden * (2 * inter) + 2.0 * inter * hidden
    row_saving_s = row_flops / (2.0 * flops_per_s)
    rows = math.ceil(fixed_s / row_saving_s)
    return math.ceil(_BREAK_EVEN_MARGIN * rows * global_experts / (top_k * experts))


def prewarm(layer) -> None:
    """Compile the layer's finite dtype/constexpr classes without launching.

    Called from ``MuseSpark1xFp4Experts.after_marlin_repack`` when prepare()
    enabled the path. All production pointers are allocator bases or views
    with offsets in whole 64-column tiles, hence 16-byte aligned. Passing
    dtypes to warmup uses Triton's aligned MockTensor and allocates no
    tensor storage. Scalars below are the same shape-derived values passed
    by expert_outputs; the chunk offsets are multiples of 64 (zero has the
    same alignment key). HALF/BASE0/BASE1 explicitly do not specialize in
    the dequantizer. ``_sorted_finalize_kernel`` is left to compile on the
    first (warmup) pass, like the stock finalize it replaces: its routing
    score dtype and norm form are only known once the model runs.
    """
    e = layer.num_local_experts
    k = layer.hidden_size
    inter = layer.intermediate_size_per_partition
    top_k = layer.top_k
    nr1 = _chunk_rows(2 * inter, k, e, paired=True)
    nr2 = _chunk_rows(k, inter, e, paired=False)
    _scale_silu_module()  # build or load the JIT now, never inside a capture
    for n, width, nr in ((2 * inter, k, nr1), (k, inter, nr2)):
        _dequant_kernel.warmup(
            torch.int32,
            torch.uint8,
            torch.bfloat16,
            torch.int32,
            n,
            width,
            nr,
            nr // 2,
            0,
            0,
            BKT=_DQ_BKT,
            grid=(1,),
            num_warps=4,
        )

    def rows(op, src_stride, dst_stride, cols, *, scale=False, tk=1):
        _rows_kernel.warmup(
            torch.bfloat16,
            torch.bfloat16,
            torch.int32,
            torch.int32,
            torch.bfloat16 if scale else torch.int32,
            torch.int32,
            e - 1,
            src_stride,
            dst_stride,
            0,
            tk,
            D=cols,
            MODE=int(op),
            SCALE=scale,
            BD=_ROW_BD,
            grid=(1,),
            num_warps=4,
        )

    rows(_RowOp.GATHER, k, k, k, tk=top_k)
    rows(_RowOp.COPY, nr1, nr1, nr1, scale=True)
    if nr1 != 2 * inter:
        rows(_RowOp.COPY, nr1 // 2, inter, nr1 // 2)
    rows(_RowOp.SCATTER, nr2, k, nr2, scale=True)

    for kernel, pointers in ((_order_count_kernel, 2), (_order_place_kernel, 6)):
        kernel.warmup(
            *[torch.int32] * pointers,
            1,
            1,
            E=e,
            B=_ORDER_BLOCK,
            grid=(1,),
            num_warps=4,
        )


def prepare(layer) -> None:
    """Decide the path for this layer once Marlin has repacked it (idempotent).

    Reads configuration and device metadata, never weight values or free memory.
    Agreement without communication requires homogeneous devices and identical
    configuration across ranks. Unsupported inputs keep Marlin. This is not
    a consensus protocol for heterogeneous nodes.
    """
    layer._prefill_moe_fused_finalize = False
    layer._prefill_moe_min_tokens = 0
    layer._prefill_moe_global_scales = None
    # Leave the layer in its initialized Marlin state when disabled.
    if envs.SGLANG_MUSE_PREFILL_MOE_DISABLE.get():
        return
    reason = _unsupported_reason(layer)
    # The crossover depends on device rates as well as expert geometry.
    if reason is None:
        rates = _sm90_device_rates()
        if rates is None:
            reason = "device rates not derivable"
        else:
            threshold = min_tokens_for(
                layer.num_local_experts,
                layer.global_num_experts,
                layer.hidden_size,
                layer.intermediate_size_per_partition,
                layer.top_k,
                *rates,
            )
    if reason is not None:
        return
    layer._prefill_moe_global_scales = global_scales(layer)
    layer._prefill_moe_min_tokens = threshold
    layer._prefill_moe_fused_finalize = _w2_chunk_count(layer) <= MAX_FINALIZE_CHUNKS


MAX_FINALIZE_CHUNKS = 4


class _ExpertOrder(NamedTuple):
    """The stable expert order of the slots and its inverse (all int32)."""

    key_sorted: torch.Tensor  # key of sorted row r (``experts`` for non-local slots)
    perm: torch.Tensor  # slot of sorted row r
    offs: torch.Tensor  # offs[e]: cumulative routed rows of experts <= e
    slot_row: torch.Tensor  # sorted row of slot s (inverse of perm)


def _w2_column_chunks(
    layer, hidden_states: torch.Tensor, top_k: int, order: _ExpertOrder
) -> Iterator[tuple[int, torch.Tensor]]:
    """Run both projections in expert order; yield ``(col0, y)`` per w2 column chunk.

    ``y`` is ``[rows + 1, nr2]``: the raw w2 GEMM output (global scale not
    applied) of output columns ``col0 .. col0 + nr2`` in sorted-row order.
    """
    num_tokens, k = hidden_states.shape
    experts = layer.num_local_experts
    inter = layer.intermediate_size_per_partition
    rows = num_tokens * top_k
    g1, _ = layer._prefill_moe_global_scales
    gmm = _grouped_mm_fn()
    silu_and_mul = _silu_and_mul()
    dev = hidden_states.device
    key_sorted, offs = order.key_sorted, order.offs

    # The fused w13 epilogue reads the sorted keys; the separate kernels it
    # replaces filter on per-row expert ids instead.
    scale_silu = _scale_silu_module()
    if scale_silu is None:
        row_eid = torch.full((rows + 1,), -1, dtype=torch.int32, device=dev)
        row_eid[:rows] = key_sorted.masked_fill(key_sorted >= experts, -1)
    moves = dict(perm=order.perm, sorted_ids=key_sorted, offs=offs, rows=rows)

    # One spare row: grouped_mm wants offs[-1] < rows of A.
    x_sorted = hidden_states.new_empty((rows + 1, k))
    _row_pass(_RowOp.GATHER, hidden_states, x_sorted, cols=k, top_k=top_k, **moves)

    nr1 = _chunk_rows(2 * inter, k, experts, paired=True)
    nr2 = _chunk_rows(k, inter, experts, paired=False)
    # One buffer: each w13 chunk is dequantized here before its grouped GEMM.
    wbuf = hidden_states.new_empty((experts * max(nr1 * k, nr2 * inter),))
    h2 = hidden_states.new_empty((rows + 1, inter))
    half = nr1 // 2
    for c in range(2 * inter // nr1):
        w = wbuf[: experts * nr1 * k].view(experts, nr1, k)
        dequant_chunk(
            layer.w13_weight,
            layer.w13_weight_scale,
            w,
            offs,
            n_full=2 * inter,
            half=half,
            base0=c * half,
            base1=inter + c * half,
        )
        h1 = gmm(x_sorted, w.transpose(1, 2), offs=offs)
        if scale_silu is not None:
            # g1 scale, SiLU-and-mul and the store into h2's column tile, fused.
            scale_silu.run(h1, h2, g1, key_sorted, offs, c * half)
        else:
            _row_pass(_RowOp.COPY, h1, h1, cols=nr1, scale=g1, **moves)
            if nr1 == 2 * inter:
                silu_and_mul(h1, h2, expert_ids=row_eid, expert_step=1)
            else:
                act = h1.new_empty((rows + 1, half))
                silu_and_mul(h1, act, expert_ids=row_eid, expert_step=1)
                _row_pass(_RowOp.COPY, act, h2, cols=half, dst_col0=c * half, **moves)
                del act
        del h1
    del x_sorted

    for c in range(k // nr2):
        w = wbuf[: experts * nr2 * inter].view(experts, nr2, inter)
        dequant_chunk(
            layer.w2_weight,
            layer.w2_weight_scale,
            w,
            offs,
            n_full=k,
            half=nr2,
            base0=c * nr2,
            base1=0,
        )
        yield c * nr2, gmm(h2, w.transpose(1, 2), offs=offs)


@triton.jit
def _sorted_row(
    y0_ptr,
    y1_ptr,
    y2_ptr,
    y3_ptr,
    row,
    offs,
    mask,
    YS,
    CW: tl.constexpr,
    NCH: tl.constexpr,
):
    """Columns ``offs`` of sorted row ``row``, kept as NCH column chunks of width CW
    and row stride YS."""
    x = tl.load(y0_ptr + row * YS + offs, mask=mask & (offs < CW), other=0.0)
    if NCH > 1:
        m1 = mask & (offs >= CW) & (offs < 2 * CW)
        x1 = tl.load(y1_ptr + row * YS + offs - CW, mask=m1, other=0.0)
        x = tl.where(m1, x1, x)
    if NCH > 2:
        m2 = mask & (offs >= 2 * CW) & (offs < 3 * CW)
        x2 = tl.load(y2_ptr + row * YS + offs - 2 * CW, mask=m2, other=0.0)
        x = tl.where(m2, x2, x)
    if NCH > 3:
        m3 = mask & (offs >= 3 * CW)
        x3 = tl.load(y3_ptr + row * YS + offs - 3 * CW, mask=m3, other=0.0)
        x = tl.where(m3, x3, x)
    return x


@triton.jit
def _sorted_finalize_kernel(
    y0_ptr,
    y1_ptr,
    y2_ptr,
    y3_ptr,
    slot_row_ptr,
    ids_ptr,
    g_ptr,
    w_ptr,
    s_ptr,
    out_ptr,
    YS,
    TOPK: tl.constexpr,
    H: tl.constexpr,
    CW: tl.constexpr,
    NCH: tl.constexpr,
    eps,
    WEIGHT_FIRST: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """The scatter's scaling plus the stock post-expert norm and top-k sum, per token.

    Per live slot (local expert id >= 0): x = bf16(y[slot_row] * g[expert]),
    the value the scatter stored, then exactly
    ``_post_expert_norm_weighted_sum_kernel`` (APPLY_NORM, HAS_WEIGHT,
    HAS_IDS, no ROUND_PRODUCT): the same loads widened to FP32, the same
    operations in the same order, the same FP32 accumulation over the slots.
    """
    tok = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H

    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    acc = tl.zeros([BLOCK_H], dtype=tl.float32)

    for k in tl.static_range(TOPK):
        expert = tl.load(ids_ptr + tok * TOPK + k)
        if expert >= 0:
            row = tl.load(slot_row_ptr + tok * TOPK + k).to(tl.int64)
            raw = _sorted_row(
                y0_ptr, y1_ptr, y2_ptr, y3_ptr, row, offs, mask, YS, CW, NCH
            )
            g = tl.load(g_ptr + expert).to(tl.float32)
            # The scatter's scaling: one BF16 rounding (as Marlin's __hmul2).
            x = (raw.to(tl.float32) * g).to(
                y0_ptr.dtype.element_ty, fp_downcast_rounding="rtne"
            )
            x = x.to(tl.float32)

            if WEIGHT_FIRST:
                y = x * w
                var = tl.sum(y * y, axis=0) / H
                y = y * tl.rsqrt(var + eps)
            else:
                var = tl.sum(x * x, axis=0) / H
                y = x * tl.rsqrt(var + eps) * w

            s = tl.load(s_ptr + tok * TOPK + k).to(tl.float32)
            product = y * s
            acc += product

    tl.store(out_ptr + tok * H + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)


def _w2_chunk_count(layer) -> int:
    experts, k = layer.num_local_experts, layer.hidden_size
    inter = layer.intermediate_size_per_partition
    return k // _chunk_rows(k, inter, experts, paired=False)


def finalized_outputs(
    layer,
    hidden_states: torch.Tensor,
    local_topk_ids: torch.Tensor,
    topk_scores: torch.Tensor,
    *,
    norm_weight: torch.Tensor,
    eps: float,
    weight_first: bool,
) -> torch.Tensor:
    """``fused_post_expert_norm_weighted_sum(expert_outputs(...), topk_scores,
    norm_weight, eps, weight_first, slot_expert_ids=local_topk_ids)``, in bytes,
    without materializing the slot-order expert outputs: [tokens, hidden].

    Only for layers where ``prepare`` set ``_prefill_moe_fused_finalize``.
    """
    num_tokens, k = hidden_states.shape
    top_k = local_topk_ids.shape[1]
    if num_tokens == 0:
        return hidden_states.new_empty((0, k))
    _, g2 = layer._prefill_moe_global_scales
    order = _expert_order(local_topk_ids, layer.num_local_experts)
    # All w2 column chunks stay alive for the finalize; the w13 buffers are
    # gone by then, so the peak stays that of the w13 pass.
    ys = [y for _, y in _w2_column_chunks(layer, hidden_states, top_k, order)]
    out = hidden_states.new_empty((num_tokens, k))
    finalize_sorted_rows(
        ys,
        order.slot_row,
        local_topk_ids,
        g2,
        topk_scores,
        out,
        norm_weight=norm_weight,
        eps=eps,
        weight_first=weight_first,
    )
    return out


def finalize_sorted_rows(
    ys: list[torch.Tensor],
    slot_row: torch.Tensor,
    local_topk_ids: torch.Tensor,
    g2: torch.Tensor,
    topk_scores: torch.Tensor,
    out: torch.Tensor,
    *,
    norm_weight: torch.Tensor,
    eps: float,
    weight_first: bool,
) -> None:
    """Write into ``out`` [tokens, hidden] what the w2 scatter (scale ``g2``) and
    the stock finalize would give, reading row ``slot_row[s]`` of the sorted w2
    output for each live slot ``s``. ``ys`` are its column chunks, equal widths."""
    num_tokens, k = out.shape
    nch = len(ys)
    if (
        not 1 <= nch <= MAX_FINALIZE_CHUNKS
        or any(y.shape[1] * nch != k or y.stride() != ys[0].stride() for y in ys)
        or ys[0].stride(1) != 1
    ):
        raise ValueError(f"unsupported w2 chunking: {[tuple(y.shape) for y in ys]}")
    block_h = triton.next_power_of_2(k)
    _sorted_finalize_kernel[(num_tokens,)](
        *ys,
        *[ys[0]] * (MAX_FINALIZE_CHUNKS - nch),
        slot_row,
        local_topk_ids,
        g2,
        norm_weight.contiguous(),
        topk_scores.contiguous(),
        out,
        ys[0].stride(0),
        TOPK=local_topk_ids.shape[1],
        H=k,
        CW=k // nch,
        NCH=nch,
        eps=eps,
        WEIGHT_FIRST=weight_first,
        BLOCK_H=block_h,
        # Launch shape of the stock finalize for the same hidden size.
        num_warps=8 if block_h >= 4096 else 4,
        num_stages=2,
    )


def use_finalized_for(
    layer, num_tokens: int, forward_batch: Optional[ForwardBatch] = None
) -> bool:
    """``use_for`` on a layer whose w2 output fits the fused finalize."""
    return getattr(layer, "_prefill_moe_fused_finalize", False) and use_for(
        layer, num_tokens, forward_batch
    )
