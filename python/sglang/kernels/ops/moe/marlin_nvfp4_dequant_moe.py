"""Large-batch NVFP4 MoE on Marlin-packed experts: dequantize to BF16, then grouped BF16 GEMMs.

Marlin's W4A16 MoE kernel expands every weight to BF16 once per M block, so on prefill-sized batches it is bound by
that dequantization rather than by the tensor cores. From a few thousand tokens per call it is faster to expand each
routed expert once and run ``torch._grouped_mm`` on the expert-sorted rows. The expansion is exact: an E2M1 value
times its E4M3 group scale has at most six significant bits.

The experts stay in the layout ``prepare_moe_nvfp4_layer_for_marlin`` produced (it frees the original tensors), so the
dequant kernel (``jit/csrc/moe/marlin_nvfp4_dequant.cuh``) inverts ``gptq_marlin_repack``'s tile order and
``nvfp4_marlin_process_scales``' scale encoding. It reads whole Marlin tiles and writes whole rows of the BF16
expert, so it runs at HBM speed. A few experts are expanded at a time into a small scratch buffer, which keeps the
workspace near the Marlin path's own.

The rounding points follow Marlin's epilogue: each GEMM's FP32 accumulator is rounded to BF16, multiplied by the
expert's BF16 global scale and rounded again. Only the order of the K reduction differs from Marlin.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

# Tokens per call from which this path replaces Marlin. Measured per decoder layer on H200 with 32 local experts, one
# expansion of each routed expert (at HBM speed, about 43 us each) plus BF16 grouped GEMMs overtakes Marlin's per-block
# dequantization near 3.5K tokens per call when about half of the experts are routed; 4,096 is the smallest size
# measured faster. Decode and verify batches stay on Marlin.
DEQUANT_MOE_MIN_TOKENS = 4096
# Experts expanded per pass: a fixed scratch of this many BF16 experts, however many are routed. With 4, the scratch,
# gathered rows and GEMM outputs of a 16K-token call stay below the Marlin path's own buffers
# (T * top_k * (I + max(2I, H)) BF16 values).
_EXPERTS_PER_GROUP = 4
# Each expert's row count is padded to this multiple for the grouped GEMM.
_ROW_ALIGN = 16
# Marlin tiles (16 k x 64 n) each warp of the dequant kernel expands: 8 warps per CTA, so 8 * this many k tiles.
_DEQUANT_TILES_PER_WARP = 1
# Prefill CUDA graphs only: groups of _EXPERTS_PER_GROUP experts of the next decoder layer expanded to BF16 on a side
# stream while this layer's expert collectives run (see "side-stream expansion" below). 0 = off, nothing allocated.
SIDE_DEQUANT_GROUPS = 8
# Where the side stream forks: "reduce" = before the expert all-reduce (it and the all-gather after it overlap the
# expansion), "gather" = after the all-reduce (only the after-experts projection and its all-gather overlap it).
SIDE_DEQUANT_AT = "reduce"
# Next to this module's tree rather than resolved against the imported sglang's csrc/, so the kernel source always
# comes from the same tree as the code that calls it.
_DEQUANT_SOURCE = str(Path(__file__).resolve().parents[2] / "jit" / "csrc" / "moe" / "marlin_nvfp4_dequant.cuh")

_state = {"warmed": False, "disabled": False}


# ----------------------------------------------------------------------------------------------- dequant


@cache_once
def _dequant_module(tiles_per_warp: int) -> Module:
    args = make_cpp_args(tiles_per_warp)
    return load_jit(
        "marlin_nvfp4_dequant",
        *args,
        cuda_files=[_DEQUANT_SOURCE],
        cuda_wrappers=[("run", f"MarlinNvfp4Dequant<{args}>::run")],
    )


def dequant_marlin_nvfp4(
    q: torch.Tensor,
    scales: torch.Tensor,
    counts: torch.Tensor,
    out: torch.Tensor,
    e0: int,
    num: int,
) -> torch.Tensor:
    """Experts e0 .. e0 + num - 1 of a Marlin NVFP4 bank as bf16 ``[num, size_n, size_k]`` (without the global
    scale), written into ``out``. Experts whose ``counts`` entry is 0 are left unwritten. Needs size_n % 64 == 0
    and size_k % 128 == 0."""
    tiles_per_warp = _DEQUANT_TILES_PER_WARP
    if q.shape[1] % (8 * tiles_per_warp) != 0:
        tiles_per_warp = 1
    _dequant_module(tiles_per_warp).run(q, scales.view(torch.uint8), counts, out, e0, num)
    return out


# ----------------------------------------------------------------------------------------------- row kernels


@triton.jit
def _group_row(r, offs_ptr, pcnt_ptr, cnt_ptr, ustart_ptr, g, e0, n_group, EG: tl.constexpr):
    """Row r of group g's padded, expert-sorted rows: (row count of the group, whether r is a routed pair rather
    than padding, the pair's position in the sorted order, the expert's index within the group)."""
    j = tl.arange(0, EG)
    jm = j < n_group
    ends = tl.load(offs_ptr + g * EG + j, mask=jm, other=0)
    total = tl.max(tl.where(jm, ends, 0), axis=0)
    starts = ends - tl.load(pcnt_ptr + e0 + j, mask=jm, other=0)
    hit = jm & (r >= starts) & (r < ends)
    local = r - tl.sum(tl.where(hit, starts, 0), axis=0)
    count = tl.sum(tl.where(hit, tl.load(cnt_ptr + e0 + j, mask=jm, other=0), 0), axis=0)
    base = tl.sum(tl.where(hit, tl.load(ustart_ptr + e0 + j, mask=jm, other=0), 0), axis=0)
    expert = tl.sum(tl.where(hit, j, 0), axis=0)
    return total, local < count, base + local, expert


@triton.jit(do_not_specialize=["g", "e0", "n_group", "top_k", "hidden"])
def _gather_rows_kernel(
    x_ptr, order_ptr, a_ptr, offs_ptr, pcnt_ptr, cnt_ptr, ustart_ptr,
    g, e0, n_group, top_k, hidden,
    EG: tl.constexpr, BLOCK_H: tl.constexpr,
):
    r = tl.program_id(0)
    total, live, pos, _ = _group_row(r, offs_ptr, pcnt_ptr, cnt_ptr, ustart_ptr, g, e0, n_group, EG)
    if r < total:
        cols = tl.arange(0, BLOCK_H)
        cm = cols < hidden
        dst = a_ptr + r.to(tl.int64) * hidden + cols
        if live:
            token = tl.load(order_ptr + pos) // top_k
            tl.store(dst, tl.load(x_ptr + token * hidden + cols, mask=cm), mask=cm)
        else:
            tl.store(dst, tl.zeros((BLOCK_H,), dtype=a_ptr.dtype.element_ty), mask=cm)


@triton.jit(do_not_specialize=["g", "e0", "n_group", "inter"])
def _scaled_silu_and_mul_kernel(
    h_ptr, out_ptr, gs_ptr, offs_ptr, pcnt_ptr, cnt_ptr, ustart_ptr,
    g, e0, n_group, inter,
    EG: tl.constexpr, BLOCK_I: tl.constexpr,
):
    """out = silu(gate) * up, with gate and up first rounded to bf16(h * global scale) as Marlin's GEMM1 epilogue
    writes them; padding rows are zeroed."""
    r = tl.program_id(0)
    total, live, _, expert = _group_row(r, offs_ptr, pcnt_ptr, cnt_ptr, ustart_ptr, g, e0, n_group, EG)
    if r < total:
        cols = tl.arange(0, BLOCK_I)
        cm = cols < inter
        dst = out_ptr + r.to(tl.int64) * inter + cols
        if live:
            gs = tl.load(gs_ptr + e0 + expert)
            src = h_ptr + r.to(tl.int64) * (2 * inter) + cols
            gate = (tl.load(src, mask=cm, other=0.0).to(tl.float32) * gs).to(tl.bfloat16).to(tl.float32)
            up = (tl.load(src + inter, mask=cm, other=0.0).to(tl.float32) * gs).to(tl.bfloat16).to(tl.float32)
            y = gate / (1.0 + tl.exp(-gate)) * up
            tl.store(dst, y.to(out_ptr.dtype.element_ty), mask=cm)
        else:
            tl.store(dst, tl.zeros((BLOCK_I,), dtype=out_ptr.dtype.element_ty), mask=cm)


@triton.jit(do_not_specialize=["g", "e0", "n_group", "hidden"])
def _scaled_unpermute_kernel(
    y_ptr, order_ptr, out_ptr, gs_ptr, offs_ptr, pcnt_ptr, cnt_ptr, ustart_ptr,
    g, e0, n_group, hidden,
    EG: tl.constexpr, BLOCK_H: tl.constexpr,
):
    """out[pair] = bf16(y[row] * global scale), as Marlin's GEMM2 epilogue writes it, in [tokens * top_k] order."""
    r = tl.program_id(0)
    total, live, pos, expert = _group_row(r, offs_ptr, pcnt_ptr, cnt_ptr, ustart_ptr, g, e0, n_group, EG)
    if (r < total) & live:
        cols = tl.arange(0, BLOCK_H)
        cm = cols < hidden
        gs = tl.load(gs_ptr + e0 + expert)
        pair = tl.load(order_ptr + pos)
        y = tl.load(y_ptr + r.to(tl.int64) * hidden + cols, mask=cm, other=0.0).to(tl.float32) * gs
        tl.store(out_ptr + pair * hidden + cols, y.to(out_ptr.dtype.element_ty), mask=cm)


# ----------------------------------------------------------------------------------------------- the MoE


def marlin_global_scale_to_float(global_scale: torch.Tensor) -> torch.Tensor:
    """The per-expert global scale as float32, undoing nvfp4_marlin_process_global_scale's power-of-two factor
    (the value itself stays the activation-dtype rounding Marlin multiplies by)."""
    target_exponent = 8 if global_scale.dtype == torch.bfloat16 else 5
    exponent_bias = 2 ** (target_exponent - 1) - 2 ** (2 - 1)
    return global_scale.float() * 2.0 ** -(exponent_bias - 7)


def marlin_nvfp4_dequant_moe_supported(hidden_states: torch.Tensor) -> bool:
    return (
        not _state["disabled"]
        and hidden_states.is_cuda
        and torch.version.hip is None
        and hidden_states.dtype == torch.bfloat16
        and hasattr(torch, "_grouped_mm")
        and torch.cuda.get_device_capability(hidden_states.device)[0] >= 9
    )


def _expert_rows(local_topk_ids: torch.Tensor, num_experts: int, group: int):
    """Sort the routed (token, slot) pairs by local expert on the device: the sorted order, per-expert counts, padded
    counts and start in the sorted order, and each group's padded cumulative row ends (the grouped GEMM's offs).
    Pairs routed to other ranks (id -1) sort last and are not counted."""
    flat = local_topk_ids.reshape(-1)
    key = torch.where(flat >= 0, flat, num_experts)
    order = torch.argsort(key, stable=True)
    counts = torch.zeros(num_experts + 1, dtype=torch.int32, device=flat.device)
    counts.scatter_add_(0, key.long(), torch.ones_like(key, dtype=torch.int32))
    num_groups = triton.cdiv(num_experts, group)
    counts = torch.nn.functional.pad(counts[:num_experts], (0, num_groups * group - num_experts))
    padded = (counts + (_ROW_ALIGN - 1)) // _ROW_ALIGN * _ROW_ALIGN
    ustart = torch.cumsum(counts, 0, dtype=torch.int32) - counts
    offs = torch.cumsum(padded.view(num_groups, group), 1, dtype=torch.int32)
    return order, counts, padded, ustart, offs


def marlin_nvfp4_dequant_moe(
    hidden_states: torch.Tensor,
    local_topk_ids: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w13_global_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
) -> torch.Tensor:
    """Gated-SiLU expert outputs ``[tokens, top_k, hidden]`` for Marlin-packed NVFP4 experts, in the layout and
    rounding of the Marlin MoE path; slots routed to other ranks (``local_topk_ids == -1``) are left unwritten.
    Capturable: no host synchronization and no data-dependent shapes."""
    num_tokens, hidden = hidden_states.shape
    top_k = local_topk_ids.shape[1]
    num_experts = w13.shape[0]
    gemm1_n, inter = w13.shape[2] // 2, w2.shape[1] * 16
    assert w13.shape[1] * 16 == hidden and w2.shape[2] // 2 == hidden and gemm1_n == 2 * inter
    group = _EXPERTS_PER_GROUP
    num_groups = triton.cdiv(num_experts, group)
    # Groups of this bank already expanded on the side stream (prefill graphs only); 0 = none, every group is expanded
    # inline below exactly as without the side stream.
    hoisted = min(_side_take(w13), num_groups)
    device, dtype = hidden_states.device, hidden_states.dtype
    hidden_states = hidden_states.contiguous()

    order, counts, padded, ustart, offs = _expert_rows(local_topk_ids, num_experts, group)
    gs1 = marlin_global_scale_to_float(w13_global_scale)
    gs2 = marlin_global_scale_to_float(w2_global_scale)
    # Static bounds: a group receives at most min(top_k, group) routes per token, plus padding.
    cap = num_tokens * min(top_k, group) + group * (_ROW_ALIGN - 1)
    rows_buf = torch.empty(cap * max(hidden, inter), device=device, dtype=dtype)
    a = rows_buf[: cap * hidden].view(cap, hidden)
    act = rows_buf[: cap * inter].view(cap, inter)
    if hoisted < num_groups:
        w13_bf16 = torch.empty((group, gemm1_n, hidden), device=device, dtype=dtype)
        w2_bf16 = torch.empty((group, hidden, inter), device=device, dtype=dtype)
    out = torch.empty((num_tokens, top_k, hidden), device=device, dtype=dtype)
    block_h = triton.next_power_of_2(hidden)
    block_i = triton.next_power_of_2(inter)
    rows = dict(offs_ptr=offs, pcnt_ptr=padded, cnt_ptr=counts, ustart_ptr=ustart)

    for g in range(num_groups):
        e0 = g * group
        n_group = min(group, num_experts - e0)
        grp = dict(g=g, e0=e0, n_group=n_group, EG=group)
        if g < hoisted:
            # Every expert of the group, expanded by the same kernel from the same tensors; unrouted experts have no
            # GEMM rows, so their weights are never read.
            w13_g, w2_g = _side["w13"][g], _side["w2"][g]
        else:
            w13_g, w2_g = w13_bf16, w2_bf16
            dequant_marlin_nvfp4(w13, w13_scale, counts, w13_g, e0, n_group)
        _gather_rows_kernel[(cap,)](
            hidden_states, order, a, **rows, **grp, top_k=top_k, hidden=hidden, BLOCK_H=block_h, num_warps=4
        )
        h1 = torch._grouped_mm(a, w13_g[:n_group].transpose(1, 2), offs=offs[g, :n_group])
        _scaled_silu_and_mul_kernel[(cap,)](
            h1, act, gs1, **rows, **grp, inter=inter, BLOCK_I=block_i, num_warps=4
        )
        del h1
        if g >= hoisted:
            dequant_marlin_nvfp4(w2, w2_scale, counts, w2_g, e0, n_group)
        y = torch._grouped_mm(act, w2_g[:n_group].transpose(1, 2), offs=offs[g, :n_group])
        _scaled_unpermute_kernel[(cap,)](
            y, order, out, gs2, **rows, **grp, hidden=hidden, BLOCK_H=block_h, num_warps=4
        )
        del y
    return out


# ----------------------------------------------------------------------------------------------- side-stream expansion
#
# The expansion depends on the weights only, so in a prefill CUDA graph the next decoder layer's experts can be
# expanded on a side stream forked right before this layer's expert all-reduce: the expansion then runs while the GPU
# waits on the collectives, and the next layer's grouped GEMMs read ready BF16 weights. Same kernel, same launch shape
# (one call per group of _EXPERTS_PER_GROUP experts), same packed weights and scales, so the GEMM inputs are
# bit-identical to the inline path. The counts are all ones (the next layer's routing is not known yet): an expert
# with no routed token is expanded too, but it has no GEMM rows, so its weights are never read.
#
# Ordering (the slots are shared by every layer): the fork makes the side stream wait for the main stream, so an
# expansion starts after the GEMMs that read the previous layer's expansion; the consumer makes the main stream wait
# for the side stream before its first GEMM; at most one expansion is in flight. Graph capture only: eager forwards,
# decode and verify never fork. Off unless the start-up self-test passed on every TP rank.

_SIDE_BANK = (
    "w13_weight",
    "w13_weight_scale",
    "w13_weight_scale_2",
    "w2_weight",
    "w2_weight_scale",
    "w2_weight_scale_2",
)
# Self-test size and seed. Ids are drawn from twice the local expert count (about half the routes go to other ranks)
# without repeats within a token, as the router's are; expert 1 gets no route at all.
_SIDE_TEST_TOKENS = 256
_SIDE_TEST_UNROUTED = 1
_SIDE_TEST_SEED = 20261116

# Process state (a plain dict, never module attributes on an nn.Module).
_side = {
    "tested": False,  # prepare_side_dequant ran (once per process)
    "enabled": False,  # the self-test passed on every rank
    "stream": None,  # the side stream
    "groups": 0,  # groups expanded on it per layer
    "w13": [],  # per group, bf16 [_EXPERTS_PER_GROUP, 2 * inter, hidden]
    "w2": [],  # per group, bf16 [_EXPERTS_PER_GROUP, hidden, inter]
    "ones": None,  # int32 [experts]: expand every expert of a group
    "banks": {},  # decoder layer index -> the six Marlin tensors of its experts
    "by_ptr": {},  # w13 data_ptr -> decoder layer index
    "pending": None,  # decoder layer whose expansion is in flight
    "main": None,  # the stream that forked it
    "launched": 0,  # expansions forked / consumed in the current forward (capture time only)
    "taken": 0,
    "tokens": 0,
    "logged": False,
}


def _side_expand(bank, groups: int) -> None:
    # On the current (side) stream. Allocates nothing: the slots and the counts exist since start-up.
    w13, w13_scale, _, w2, w2_scale, _ = bank
    for g in range(groups):
        e0 = g * _EXPERTS_PER_GROUP
        dequant_marlin_nvfp4(w13, w13_scale, _side["ones"], _side["w13"][g], e0, _EXPERTS_PER_GROUP)
        dequant_marlin_nvfp4(w2, w2_scale, _side["ones"], _side["w2"][g], e0, _EXPERTS_PER_GROUP)


def _side_join_pending() -> None:
    """Make the current stream wait for the side stream if an expansion is in flight. Never raises."""
    s = _side
    if s["pending"] is None:
        return
    try:
        torch.cuda.current_stream().wait_stream(s["stream"])
    except Exception as e:  # noqa: BLE001
        logger.warning("Side-stream expert dequant: join raised %r", e)
    s["pending"] = None


def _side_disable(reason: str) -> None:
    # Joins what is in flight and stops forking for the rest of the process. The slots stay allocated: graphs captured
    # before may read them.
    s = _side
    s["enabled"] = False
    _side_join_pending()
    logger.warning("Disabling side-stream expert dequant (inline dequant stays in use): %s", reason)


def side_dequant_launch(layer_idx: int, num_tokens: int, at: str) -> None:
    """Fork the side stream and expand decoder layer ``layer_idx``'s experts on it. Called right before (``at`` =
    "reduce") and right after ("gather") the previous layer's expert all-reduce; acts only at the configured point,
    while a CUDA graph is captured, from DEQUANT_MOE_MIN_TOKENS tokens, for a layer with a registered bank. Never
    raises."""
    s = _side
    if not s["enabled"] or at != SIDE_DEQUANT_AT or num_tokens < DEQUANT_MOE_MIN_TOKENS:
        return
    bank = s["banks"].get(layer_idx)
    if bank is None:
        return
    try:
        if torch.compiler.is_compiling() or not torch.cuda.is_current_stream_capturing():
            return
        main = torch.cuda.current_stream()
        side = s["stream"]
        if s["pending"] is not None:
            # Never two expansions in flight: they share the slots.
            main.wait_stream(side)
            s["pending"] = None
        # Recorded before the fork, so a failure below still joins.
        s["pending"], s["main"] = layer_idx, main.cuda_stream
        # The slots' last readers, the previous expansion's GEMMs, are on the main stream.
        side.wait_stream(main)
        with torch.cuda.stream(side):
            _side_expand(bank, s["groups"])
        s["launched"] += 1
        s["tokens"] = num_tokens
    except Exception as e:  # noqa: BLE001
        _side_disable(f"launch raised {e!r}")


def _side_take(w13: torch.Tensor) -> int:
    """Groups of this bank expanded on the side stream (0 = none). Joins whatever is in flight first, so the main
    stream never runs ahead of an expansion, whoever consumes it."""
    s = _side
    idx = s["pending"]
    if idx is None:
        return 0
    try:
        cur = torch.cuda.current_stream()
        cur.wait_stream(s["stream"])
        s["pending"] = None
        if (
            not s["enabled"]
            or cur.cuda_stream != s["main"]
            or not torch.cuda.is_current_stream_capturing()
            or s["by_ptr"].get(w13.data_ptr()) != idx
        ):
            return 0
    except Exception as e:  # noqa: BLE001
        _side_disable(f"join raised {e!r}")
        return 0
    s["taken"] += 1
    return s["groups"]


def side_dequant_begin() -> None:
    """Start of the decoder stack's forward: nothing in flight can belong to this forward yet (a left-over could only
    come from a forward that raised mid-capture, whose graph is gone). Never raises."""
    s = _side
    if torch.compiler.is_compiling():
        return
    s["pending"] = None
    s["launched"] = s["taken"] = 0


def side_dequant_join() -> None:
    """End of the decoder stack's forward: join anything still in flight (a capture may not end with a forked stream).
    Logs once, for the first captured forward that forked, how many expansions it captured. Never raises."""
    s = _side
    if torch.compiler.is_compiling():
        return
    _side_join_pending()
    if s["launched"] and not s["logged"]:
        s["logged"] = True
        logger.info(
            "Side-stream expert dequant: first captured forward tokens=%d launched=%d taken=%d",
            s["tokens"],
            s["launched"],
            s["taken"],
        )
    s["launched"] = s["taken"] = 0


def _side_banks(layers) -> dict:
    """{decoder layer index: its six Marlin tensors} for every Marlin NVFP4 expert bank; raises on anything
    inconsistent (duplicate layer or weight, mixed shapes, a missing tensor)."""
    banks, ptrs, shapes = {}, set(), set()
    for idx, experts in layers:
        if not getattr(experts, "use_marlin", False):
            continue
        if getattr(experts, "w13_bias", None) is not None:
            raise ValueError(f"layer {idx}: experts with a bias")
        bank = tuple(getattr(experts, name, None) for name in _SIDE_BANK)
        missing = [n for n, t in zip(_SIDE_BANK, bank) if not isinstance(t, torch.Tensor) or not t.is_cuda]
        if missing:
            raise ValueError(f"layer {idx}: no CUDA tensor {missing[0]}")
        w13, w13_scale, _, w2, w2_scale, _ = bank
        if w13.dim() != 3 or w2.dim() != 3 or w13.dtype != torch.int32 or w2.dtype != torch.int32:
            raise ValueError(f"layer {idx}: not a Marlin NVFP4 bank")
        experts_n, hidden = w13.shape[0], w13.shape[1] * 16
        gemm1_n, inter = w13.shape[2] // 2, w2.shape[1] * 16
        if (
            w2.shape[0] != experts_n
            or experts_n % _EXPERTS_PER_GROUP
            or w2.shape[2] // 2 != hidden
            or gemm1_n != 2 * inter
            or tuple(w13_scale.shape) != (experts_n, w13.shape[1], gemm1_n)
            or tuple(w2_scale.shape) != (experts_n, w2.shape[1], hidden)
            or w13_scale.element_size() != 1
            or w2_scale.element_size() != 1
        ):
            raise ValueError(f"layer {idx}: unexpected bank shapes {tuple(w13.shape)} {tuple(w2.shape)}")
        if not isinstance(idx, int) or idx in banks or w13.data_ptr() in ptrs:
            raise ValueError(f"layer {idx}: duplicate layer index or weight")
        banks[idx] = bank
        ptrs.add(w13.data_ptr())
        shapes.add((tuple(w13.shape), tuple(w2.shape), w13.device))
    if len(shapes) > 1:
        raise ValueError("expert banks of different shapes or devices")
    if len(banks) < 2:
        raise ValueError(f"{len(banks)} Marlin NVFP4 expert banks")
    return banks


def _side_test_ids(tokens: int, top_k: int, experts_n: int, gen, device) -> torch.Tensor:
    # Distinct per token (the row bound `cap` of marlin_nvfp4_dequant_moe relies on it), -1 = another rank.
    keys = torch.rand((tokens, 2 * experts_n), generator=gen, device=device)
    ids = keys.argsort(dim=1)[:, :top_k]
    ids = torch.where((ids < experts_n) & (ids != _SIDE_TEST_UNROUTED), ids, -1)
    return ids.to(torch.int32)


def _side_selftest(banks: dict, top_k: int) -> Optional[str]:
    """Two layers' expansions on the side stream inside a real CUDA graph capture, against the inline path, over two
    replays with fresh inputs and zeroed slots. Returns the failure, or None."""
    s = _side
    ia, ib = sorted(banks)[:2]
    bank_a, bank_b = banks[ia], banks[ib]
    w13 = bank_a[0]
    experts_n, hidden, device = w13.shape[0], w13.shape[1] * 16, w13.device
    top_k = max(1, min(int(top_k), 2 * experts_n))
    gen = torch.Generator(device=device).manual_seed(_SIDE_TEST_SEED)
    x = torch.empty((_SIDE_TEST_TOKENS, hidden), device=device, dtype=torch.bfloat16)
    ids = torch.empty((_SIDE_TEST_TOKENS, top_k), device=device, dtype=torch.int32)

    def fresh_inputs():
        x.copy_(torch.randn(x.shape, generator=gen, device=device))
        ids.copy_(_side_test_ids(_SIDE_TEST_TOKENS, top_k, experts_n, gen, device))

    fresh_inputs()
    # Inline first: compiles and runs every kernel of the path outside the capture.
    marlin_nvfp4_dequant_moe(x, ids, *bank_a)
    marlin_nvfp4_dequant_moe(x, ids, *bank_b)
    torch.cuda.synchronize(device)

    graph = torch.cuda.CUDAGraph()
    outs, counts = [], (0, 0)
    s["enabled"], s["pending"], s["launched"], s["taken"] = True, None, 0, 0
    try:
        with torch.cuda.graph(graph, capture_error_mode="thread_local"):
            try:
                side_dequant_launch(ia, DEQUANT_MOE_MIN_TOKENS, SIDE_DEQUANT_AT)
                outs.append(marlin_nvfp4_dequant_moe(x, ids, *bank_a))
                side_dequant_launch(ib, DEQUANT_MOE_MIN_TOKENS, SIDE_DEQUANT_AT)
                outs.append(marlin_nvfp4_dequant_moe(x, ids, *bank_b))
                counts = (s["launched"], s["taken"])
            finally:
                _side_join_pending()  # a capture never ends with the side stream forked
        still_on = s["enabled"]
    finally:
        s["enabled"], s["pending"], s["launched"], s["taken"] = False, None, 0, 0
    if counts != (2, 2) or not still_on:
        return f"self-test capture forked {counts[0]} and consumed {counts[1]} expansions, expected 2 and 2"
    for rep in range(2):
        for slot in s["w13"] + s["w2"]:
            slot.zero_()
        fresh_inputs()
        ref_a = marlin_nvfp4_dequant_moe(x, ids, *bank_a)
        ref_b = marlin_nvfp4_dequant_moe(x, ids, *bank_b)
        graph.replay()
        torch.cuda.synchronize(device)
        routed = ids >= 0  # slots routed to other ranks are left unwritten on both paths
        if not bool(routed.any()):
            return "self-test drew no local route"
        if not (torch.equal(outs[0][routed], ref_a[routed]) and torch.equal(outs[1][routed], ref_b[routed])):
            return f"replay {rep}: side-stream expansion differs from the inline path"
    del graph, outs
    torch.cuda.synchronize(device)
    return None


def _side_prepare_local(get_layers) -> Optional[str]:
    """Local half of the start-up: banks, slots, stream, self-test. Returns the failure, or None; may raise."""
    s = _side
    if _state["disabled"]:
        return "the dequant + grouped GEMM path is disabled"
    layers = list(get_layers())
    banks = _side_banks(layers)
    top_k = next((getattr(e, "top_k", 8) for i, e in layers if i in banks), 8)
    w13, w2 = banks[min(banks)][0], banks[min(banks)][3]
    device = w13.device
    if device.type != "cuda" or device.index != torch.cuda.current_device():
        return "the experts are not on the current device"
    experts_n, hidden = w13.shape[0], w13.shape[1] * 16
    gemm1_n, inter = w13.shape[2] // 2, w2.shape[1] * 16
    if not marlin_nvfp4_dequant_moe_supported(torch.empty((1, hidden), device=device, dtype=torch.bfloat16)):
        return "the dequant + grouped GEMM path is not supported here"
    groups = min(SIDE_DEQUANT_GROUPS, experts_n // _EXPERTS_PER_GROUP)
    s["banks"] = banks
    s["by_ptr"] = {bank[0].data_ptr(): idx for idx, bank in banks.items()}
    s["groups"] = groups
    s["w13"] = [
        torch.empty((_EXPERTS_PER_GROUP, gemm1_n, hidden), device=device, dtype=torch.bfloat16) for _ in range(groups)
    ]
    s["w2"] = [
        torch.empty((_EXPERTS_PER_GROUP, hidden, inter), device=device, dtype=torch.bfloat16) for _ in range(groups)
    ]
    s["ones"] = torch.ones(experts_n, device=device, dtype=torch.int32)
    s["stream"] = torch.cuda.Stream(device=device)
    return _side_selftest(banks, top_k)


def _side_release() -> None:
    s = _side
    s.update(enabled=False, stream=None, groups=0, w13=[], w2=[], ones=None, banks={}, by_ptr={}, pending=None)


def prepare_side_dequant(get_layers, tp_group=None, vote=None) -> None:
    """Decide the side-stream expansion once per process, eagerly, before any CUDA graph capture. Never raises.

    ``get_layers()`` returns ``[(decoder layer index, experts module), ...]``; ``vote(tp_group, ok)`` is True only
    if every rank of the TP group voted ok. Every rank that gets past the configuration checks runs the local phase
    and then exactly one vote, whatever happened locally; on any failure on any rank, every rank stays on the inline
    expansion."""
    s = _side
    if s["tested"]:
        return
    s["tested"] = True
    if SIDE_DEQUANT_GROUPS <= 0:
        return
    if SIDE_DEQUANT_AT not in ("reduce", "gather") or tp_group is None or vote is None:
        # The patch and the launch configuration only, the same on every rank: no vote.
        logger.warning(
            "Disabling side-stream expert dequant (inline dequant stays in use): %s",
            "no TP group (it overlaps the expert all-reduce)" if tp_group is None else "configuration",
        )
        return
    t_start = time.perf_counter()
    rank = getattr(tp_group, "rank_in_group", 0)
    free0 = None
    try:
        if rank == 0:
            free0 = torch.cuda.mem_get_info()[0] / 2**30
    except Exception:  # noqa: BLE001
        free0 = None
    try:
        reason = _side_prepare_local(get_layers)
    except Exception as e:  # noqa: BLE001
        reason = f"local check raised {e!r}"
    try:
        all_ok = bool(vote(tp_group, reason is None))
    except Exception as e:  # noqa: BLE001
        all_ok, reason = False, reason or f"vote raised {e!r}"
    s["pending"], s["main"], s["launched"], s["taken"] = None, None, 0, 0
    if all_ok and reason is None:
        s["enabled"] = True
        mib = sum(t.numel() * t.element_size() for t in s["w13"] + s["w2"]) / 2**20
        logger.info(
            "Side-stream expert dequant enabled: groups=%d experts=%d layers=%d at=%s buffers=%.0f MiB",
            s["groups"],
            s["ones"].numel(),
            len(s["banks"]),
            SIDE_DEQUANT_AT,
            mib,
        )
    else:
        _side_release()
        logger.warning(
            "Disabling side-stream expert dequant (inline dequant stays in use): %s",
            reason or "another rank failed the self-test",
        )
    try:
        # Return the self-test's scratch to the driver before the KV cache is sized.
        torch.cuda.empty_cache()
        if free0 is not None:
            logger.info(
                "Side-stream expert dequant rank=0: self-test %.2f s, free GPU memory %.2f GB before, %.2f GB after",
                time.perf_counter() - t_start,
                free0,
                torch.cuda.mem_get_info()[0] / 2**30,
            )
    except Exception:  # noqa: BLE001
        pass


# ----------------------------------------------------------------------------------------------- warm-up


def _e2m1_decode_reference(packed: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
        dtype=torch.float32,
        device=packed.device,
    )
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2).long()
    return lut[codes]


def warmup_marlin_nvfp4_dequant_moe(device: torch.device, hidden: int, inter: int) -> bool:
    """Compile the kernels at load time and check the dequant against a direct decode of a small expert repacked by
    the loader's own Marlin helpers. On any failure the path is disabled (Marlin keeps serving) and a
    warning is logged. Runs once per process; returns whether the path is enabled."""
    if _state["warmed"] or _state["disabled"]:
        return not _state["disabled"]
    try:
        from sglang.srt.layers.quantization.marlin_utils_fp4 import (
            _permute_moe_fp4_scales_for_marlin,
            _repack_moe_fp4_weight_for_marlin,
            nvfp4_marlin_process_scales,
        )

        gen = torch.Generator(device=device).manual_seed(0)
        n, k = 128, 512  # two n tiles and several k chunks, as the model's experts have
        packed = torch.randint(0, 256, (1, n, k // 2), generator=gen, device=device, dtype=torch.uint8)
        scale = torch.rand((1, n, k // 16), generator=gen, device=device) * 448
        scale = scale.to(torch.float8_e4m3fn)
        q = _repack_moe_fp4_weight_for_marlin(
            packed, num_experts=1, size_n=n, size_k=k, perm=torch.empty(0, dtype=torch.int, device=device)
        )
        s = _permute_moe_fp4_scales_for_marlin(
            scale.to(torch.bfloat16), num_experts=1, size_n=n, size_k=k, group_size=16,
            process_scales=nvfp4_marlin_process_scales,
        )
        counts = torch.ones(1, dtype=torch.int32, device=device)
        got = dequant_marlin_nvfp4(q, s, counts, torch.empty((1, n, k), device=device, dtype=torch.bfloat16), 0, 1)
        want = _e2m1_decode_reference(packed) * scale.float().repeat_interleave(16, dim=-1)
        if not torch.equal(got.float(), want):
            raise RuntimeError("Marlin NVFP4 dequant does not reproduce the packed weights")

        # One tiny call of the whole path compiles the row kernels for the model's row widths.
        tokens, top_k, experts = 2, 2, 2
        x = torch.randn((tokens, hidden), generator=gen, device=device).to(torch.bfloat16)
        ids = torch.tensor([[0, -1], [1, 0]], dtype=torch.int32, device=device)
        packed1 = torch.randint(0, 256, (experts, 2 * inter, hidden // 2), generator=gen, device=device, dtype=torch.uint8)
        packed2 = torch.randint(0, 256, (experts, hidden, inter // 2), generator=gen, device=device, dtype=torch.uint8)
        ones1 = torch.ones((experts, 2 * inter, hidden // 16), device=device, dtype=torch.bfloat16)
        ones2 = torch.ones((experts, hidden, inter // 16), device=device, dtype=torch.bfloat16)
        perm = torch.empty(0, dtype=torch.int, device=device)
        w13 = _repack_moe_fp4_weight_for_marlin(packed1, num_experts=experts, size_n=2 * inter, size_k=hidden, perm=perm)
        w2 = _repack_moe_fp4_weight_for_marlin(packed2, num_experts=experts, size_n=hidden, size_k=inter, perm=perm)
        s13 = _permute_moe_fp4_scales_for_marlin(
            ones1, num_experts=experts, size_n=2 * inter, size_k=hidden, group_size=16,
            process_scales=nvfp4_marlin_process_scales,
        )
        s2 = _permute_moe_fp4_scales_for_marlin(
            ones2, num_experts=experts, size_n=hidden, size_k=inter, group_size=16,
            process_scales=nvfp4_marlin_process_scales,
        )
        gs = torch.ones(experts, device=device, dtype=torch.bfloat16) * 2.0**119
        marlin_nvfp4_dequant_moe(x, ids[:, :top_k], w13, s13, gs, w2, s2, gs)
        torch.cuda.synchronize(device)
        _state["warmed"] = True
        logger.info(
            "Dequant + grouped GEMM NVFP4 MoE path enabled for calls of %d tokens or more", DEQUANT_MOE_MIN_TOKENS
        )
    except Exception as e:  # noqa: BLE001
        _state["disabled"] = True
        logger.warning("Disabling the dequant + grouped GEMM NVFP4 MoE path (Marlin stays in use): %s", e)
    # Return the warm-up's scratch to the driver before the KV cache is sized.
    torch.cuda.empty_cache()
    return not _state["disabled"]


__all__ = [
    "DEQUANT_MOE_MIN_TOKENS",
    "SIDE_DEQUANT_AT",
    "SIDE_DEQUANT_GROUPS",
    "dequant_marlin_nvfp4",
    "marlin_global_scale_to_float",
    "marlin_nvfp4_dequant_moe",
    "marlin_nvfp4_dequant_moe_supported",
    "prepare_side_dequant",
    "side_dequant_begin",
    "side_dequant_join",
    "side_dequant_launch",
    "warmup_marlin_nvfp4_dequant_moe",
]
