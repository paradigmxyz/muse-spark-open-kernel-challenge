"""NVFP4-weight / BF16-activation routed experts on Hopper (SM90a wgmma).

``nvfp4_w4a16_moe_sm90`` computes, for every token ``t`` and each of its top-k
slots routed to a local expert ``e``::

    h = x[t] @ W13[e]^T                      # gate rows [0, I), up rows [I, 2I)
    inter = silu(h_gate * gs_gate[e]) * (h_up * gs_up[e])      # FP32, rounded once
    y = (inter @ W2[e]^T) * gs_2[e]                            # FP32
    out[t] += w[t, k] * post_norm(y)                           # FP32

with W = E2M1 code x E4M3 block scale (16 elements per block) and FP32
per-expert global scales, i.e. the ModelOpt NVFP4 checkpoint format.

The weights are first converted in place (same sizes and dtypes) by
:func:`repack_nvfp4_moe_weights_sm90_`: codes and scales permuted into
strip-major mma-fragment order and the block scales re-encoded losslessly as
e5m3 codes of ``scale * 2**7``. One layout serves every kernel:

* up to 256 (token, slot) pairs: one fused persistent launch (mma.sync);
* larger batches: route / gather / wgmma GEMMs (stream kernel, plus the wide
  path for hot experts) / finalize.

y is rounded to BF16 in the larger-batch path and kept in FP32 in the fused one.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# Keep in sync with the kernel (nvfp4_w4a16_moe_sm90.cuh).
_BLOCK_M = 128
_TILE_INTS = 8
# Routes per tile of the wide path, which runs two 128-row weight tiles per
# work item (weight rows and K in multiples of 256).
WIDE_N = 128
# Slots per routing CTA when the routing runs over many CTAs.
ROUTE_SEG_SLOTS = 4096
# Stream-kernel configurations (K chunks per slot, widest token tile, k16
# steps per commit group), narrowest first; see StreamConfig in the kernel.
STREAM_CONFIGS = ((4, 32, 2), (4, 64, 2))
# Expected routes per expert up to which the narrow stream configuration runs
# (measured on H200 between dense projections, busiest EP rank: its deeper
# weight ring outweighs splitting hot experts into 32-route tiles up to ~10
# expected routes, e.g. the 32-user verify step's 288 rows).
STREAM_NARROW_MAX_ROUTES = 10
# Per-expert split: above SPLIT_MIN_ROUTES expected routes per expert a call
# issues both kernels and the router picks a plan from the routing
# (route_plan_cost in the kernel): all routes on stream tiles; all on 128-route
# wide tiles; or per expert, wide tiles while more than 64 (or 96) of its
# routes remain and stream tiles for the rest (forced plans: SPLIT_HOT_ROWS /
# SPLIT_WIDE_MIN_ROWS). An empty tile list exits at once. Measured on H200 (both
# GEMMs): a wide tile costs 14.7 us, a stream tile 6.5 / 7.1 / 7.9 / 9.0 us at
# 8 / 16 / 32 / 64 routes; a stream launch with work at least ~45 us, a wide
# launch whole rounds of ~39 us work items (one round per SM count), and both
# ~20 us more. Below SPLIT_MIN_ROUTES the extra launches and plan pricing
# (~4 us) cost more than the split saves (real routing, busiest EP rank, up to
# 1,536 tokens: <= 0.8 %).
SPLIT_MIN_ROUTES = 48
SPLIT_WIDE_MIN_ROWS = 64
SPLIT_HOT_ROWS = 65


# Small-batch fused kernel (small_moe:: in the kernel).
_SMALL_MAX_SLOTS = 256  # tokens x top-k
_SMALL_K_ALIGN = 512
_SMALL_MAX_K = 4096
_SMALL_WS_INTS = 2 + 3 * 256 + 1  # kWsInts of the kernel

_workspaces: dict = {}


def _small_workspace(device: torch.device) -> torch.Tensor:
    """Per-device zeroed counters of the small-batch kernel (re-zeroed by every launch); the weight repack
    creates them outside graph capture, and every layer shares them."""
    key = (device.type, device.index if device.index is not None else torch.cuda.current_device())
    ws = _workspaces.get(key)
    if ws is None:
        ws = torch.zeros(_SMALL_WS_INTS, dtype=torch.int32, device=device)
        _workspaces[key] = ws
    return ws


def use_small_kernel(num_tokens: int, top_k: int, hidden: int, inter_size: int) -> bool:
    """The fused small-batch kernel serves up to 256 (token, slot) pairs (shape-only)."""
    return (
        num_tokens * top_k <= _SMALL_MAX_SLOTS
        and hidden % _SMALL_K_ALIGN == 0
        and inter_size % _SMALL_K_ALIGN == 0
        and hidden <= _SMALL_MAX_K
        and inter_size <= _SMALL_MAX_K
    )


@cache_once
def _jit_module() -> Module:
    wrappers = [
        ("route", "sglang::nvfp4_moe_sm90::route"),
        ("phase_tiles", "sglang::nvfp4_moe_sm90::phase_tiles"),
        ("gather", "sglang::nvfp4_moe_sm90::gather"),
        ("finalize", "sglang::nvfp4_moe_sm90::finalize"),
        ("fused_small", "sglang::nvfp4_moe_sm90::fused_small"),
    ]
    for sub, max_n, group in STREAM_CONFIGS:
        wrappers.append(
            (f"stream_n{max_n}", f"sglang::nvfp4_moe_sm90::stream_moe<{sub}, {max_n}, {group}>")
        )
    wrappers.append(("gemm1_wide", f"sglang::nvfp4_moe_sm90::grouped_gemm<{WIDE_N}, true, 2>"))
    wrappers.append(("gemm2_wide", f"sglang::nvfp4_moe_sm90::grouped_gemm<{WIDE_N}, false, 2>"))
    return load_jit(
        "nvfp4_w4a16_moe_sm90",
        cuda_files=["moe/nvfp4_w4a16_moe_sm90.cuh"],
        cuda_wrappers=wrappers,
    )


def is_supported(device: Optional[torch.device] = None) -> bool:
    """SM90 (wgmma) devices only."""
    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability(device) == (9, 0)


# ---------------------------------------------------------------------------
# Weight layout
# ---------------------------------------------------------------------------
def _gated_row_order(n_rows: int, device: torch.device) -> torch.Tensor:
    """Logical W13 row stored at each physical row.

    Physical row ``128 t + 64 w + 16 q + r`` holds gate column
    ``j = 64 t + 32 w + 8 q + (r % 8)`` for ``r < 8`` and up column ``j`` for
    ``r >= 8``, so every accumulator thread holds a gate/up pair.
    """
    inter = n_rows // 2
    p = torch.arange(n_rows, device=device)
    t, rem = p // 128, p % 128
    w, rem = rem // 64, rem % 64
    q, r = rem // 16, rem % 16
    j = 64 * t + 32 * w + 8 * q + (r % 8)
    return j + inter * (r >= 8).long()


def _unpack_nibbles(codes: torch.Tensor) -> torch.Tensor:
    lo = codes & 0x0F
    hi = codes >> 4
    return torch.stack((lo, hi), dim=-1).flatten(-2)


def _code_bit_positions(device: torch.device) -> torch.Tensor:
    """[8 codes, 4 bits] -> bit of the 32-bit word that stores it: the inverse of the kernel's decode
    (dequant_k16; code i -> BF16 lane i // 4 of A register i % 4, sign on bit 15, bits 2..0 on bits 8..6)."""
    pos = torch.empty((8, 4), dtype=torch.int64)
    for i in range(8):
        reg, lane = i % 4, i // 4
        for b in range(4):
            t = 16 * lane + (15 if b == 3 else 6 + b)
            if reg == 0:
                src = t
            elif reg == 1:
                src = t - 4
            elif reg == 2:
                src = (t - 10) % 32
            else:
                src = t - 6 if (t % 16) in (6, 7, 15) else (t - 14) % 32
            pos[i, b] = src
    assert sorted(pos.flatten().tolist()) == list(range(32))
    return pos.to(device)


def _repack_codes(codes: torch.Tensor, row_order: Optional[torch.Tensor]) -> torch.Tensor:
    """[n_rows, K/2] uint8 -> the same bits in (strip, stage, fragment) order."""
    n_rows, k = codes.shape[0], codes.shape[1] * 2
    nib = _unpack_nibbles(codes)
    if row_order is not None:
        nib = nib[row_order]
    # rows: (tile, w, q, row half, g); physical K: (stage, tq, kk, h, e)
    # (KPERM: lane tq's k16 step kk covers physical k 16 tq + 4 kk + 2 h + e).
    nib = nib.view(n_rows // 128, 2, 4, 2, 8, k // 64, 4, 4, 2, 2)
    # -> (strip = (tile, w, q), stage, g, tq, kk, e, h, row half): code i of a
    # thread's k16 word is row half + 2 * h + 4 * e.
    nib = nib.permute(0, 1, 2, 5, 4, 6, 7, 9, 8, 3).reshape(-1, 8)
    # Bit b of code i goes to bit pos[i, b] of its word, one bit at a time (a [words, 8, 4] int64 temporary
    # would be 32x the codes, the load-time memory peak).
    pos = _code_bit_positions(torch.device("cpu")).tolist()
    words = torch.zeros(nib.shape[0], dtype=torch.int64, device=nib.device)
    for i in range(8):
        code = nib[:, i].to(torch.int64)
        for b in range(4):
            words |= ((code >> b) & 1) << pos[i][b]
    # Little-endian bytes of the 32-bit words.
    return words.to(torch.int32).view(torch.uint8).view(n_rows, k // 2)


def _encode_scales(scales: torch.Tensor) -> torch.Tensor:
    """E4M3 block scales -> e5m3 codes of scale * 2^7 (exact; no subnormals)."""
    half = (scales.float() * 128.0).to(torch.float16)
    return ((half.view(torch.int16) >> 7) & 0xFF).to(torch.uint8)


def _repack_scales(scales: torch.Tensor, row_order: Optional[torch.Tensor]) -> torch.Tensor:
    n_rows, groups = scales.shape
    s = _encode_scales(scales)
    if row_order is not None:
        s = s[row_order]
    # rows: (tile, w, q, row half, g); groups: (stage, 16-block t)
    s = s.view(n_rows // 128, 2, 4, 2, 8, groups // 4, 4)
    # -> (strip = (tile, w, q), stage, g, t, row half): lane 4 g + t reads its
    # two rows' scales of block t as one 16-bit word.
    return s.permute(0, 1, 2, 5, 4, 6, 3).reshape(n_rows, groups)


def check_repackable(codes: torch.Tensor, scales: torch.Tensor) -> Optional[str]:
    """Why these weights can't take the SM90 layout, or None if they can."""
    if codes.dtype != torch.uint8 or scales.dtype != torch.float8_e4m3fn:
        return "expects uint8 E2M1 codes and float8_e4m3fn block scales"
    if codes.dim() != 3 or scales.dim() != 3:
        return "expects [experts, rows, K/2] codes and [experts, rows, K/16] scales"
    _, n_rows, half_k = codes.shape
    if n_rows % (2 * _BLOCK_M) or (2 * half_k) % (2 * _BLOCK_M):
        return f"rows ({n_rows}) and K ({2 * half_k}) must be multiples of 256"
    if scales.shape[:2] != codes.shape[:2] or scales.shape[2] * 16 != 2 * half_k:
        return "expects one block scale per 16 elements"
    return None


@torch.no_grad()
def scales_supported(scales: torch.Tensor) -> bool:
    """Whether every E4M3 block scale is non-negative and finite.

    The e5m3 re-encoding has no sign or NaN; ModelOpt NVFP4 scales are
    non-negative, so this only rejects unusual checkpoints.
    """
    sf = scales.view(torch.uint8)
    return not bool(((sf & 0x80) != 0).any() or ((sf & 0x7F) == 0x7F).any())


@torch.no_grad()
def repack_nvfp4_moe_weights_sm90_(
    codes: torch.Tensor, scales: torch.Tensor, *, gated: bool
) -> None:
    """Convert one expert stack to the kernel layout in place, one expert at a time.

    ``codes`` [E, rows, K/2] uint8 and ``scales`` [E, rows, K/16] float8_e4m3fn keep their storage, shapes and
    dtypes; ``scales`` then holds e5m3 codes for this kernel only. ``gated``: a W13 stack, rows [gate; up].
    """
    reason = check_repackable(codes, scales)
    if reason is not None:
        raise ValueError(f"NVFP4 SM90 MoE repack: {reason}")
    if not scales_supported(scales):
        raise ValueError("NVFP4 SM90 MoE repack: negative or non-finite block scales")
    _small_workspace(codes.device)
    row_order = (
        _gated_row_order(codes.shape[1], codes.device) if gated else None
    )
    for e in range(codes.shape[0]):
        c, s = codes[e], scales[e]
        # The e5m3 decode does not map scale code 0 to zero, so zero the codes of zero-scale blocks.
        zero_block = (s.view(torch.uint8) == 0).repeat_interleave(8, dim=-1)
        c = torch.where(zero_block, torch.zeros_like(c), c)
        packed_c = _repack_codes(c, row_order)
        packed_s = _repack_scales(s, row_order)
        codes[e].copy_(packed_c)
        scales[e].view(torch.uint8).copy_(packed_s)


# ---------------------------------------------------------------------------
# Forward
# ---------------------------------------------------------------------------
def choose_stream_n(num_tokens: int, top_k: int, num_global_experts: int) -> int:
    """Widest token tile of the stream kernel for this shape (from the
    expected routes per expert; shape-only)."""
    expected = num_tokens * top_k / max(num_global_experts, 1)
    if expected <= STREAM_NARROW_MAX_ROUTES:
        return STREAM_CONFIGS[0][1]
    return STREAM_CONFIGS[-1][1]


def choose_split(num_tokens: int, top_k: int, num_global_experts: int) -> bool:
    """Whether this shape runs the per-expert split of the stream kernel and
    the wide path (from the expected routes per expert; shape-only)."""
    return num_tokens * top_k / max(num_global_experts, 1) > SPLIT_MIN_ROUTES


def nvfp4_w4a16_moe_sm90(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w13_global_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
    *,
    num_global_experts: int,
    local_expert_start: int = 0,
    expert_map: Optional[torch.Tensor] = None,
    norm_weight: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-6,
    apply_norm: bool = True,
    norm_weight_first: bool = True,
    stream_n: Optional[int] = None,
    pre_norm_weight: Optional[torch.Tensor] = None,
    pre_norm_eps: float = 1e-6,
    split: Optional[bool] = None,
    hot_rows: Optional[int] = None,
    wide_min_rows: Optional[int] = None,
    phases=None,
    num_valid_tokens: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Routed experts with a per-expert post-norm and the top-k weighted sum.

    ``hidden_states`` [T, H] bf16; ``topk_ids`` [T, k] global expert ids;
    ``topk_weights`` [T, k]; ``w13`` / ``w2`` and their scales repacked with
    :func:`repack_nvfp4_moe_weights_sm90_`; ``w13_global_scale`` [E, 2]
    (gate, up) and ``w2_global_scale`` [E] FP32. Slots routed to experts that
    are not local contribute nothing. Returns [T, H] bf16 (this rank's partial
    sum under expert parallelism).

    ``stream_n`` (default: from the shape) runs the stream kernel with token
    tiles of up to 32 or 64 routes. ``split`` (default: from the shape, when
    ``stream_n`` is not given) also issues the wide path in the same call and
    lets the router pick the plan from the routing (see SPLIT_HOT_ROWS); with
    ``hot_rows`` / ``wide_min_rows`` given, the per-expert split with those
    thresholds is used as is. Every route is computed exactly once, in one
    tile, and the plan is a function of the routing alone.

    ``pre_norm_weight`` [H] bf16 applies an RMSNorm to ``hidden_states`` first
    (``F.rms_norm(x, (H,), pre_norm_weight, pre_norm_eps)``: FP32, rounded to
    BF16 once); every path folds it into its own activation loads. The local
    experts are global ids ``[local_expert_start, local_expert_start +
    num_local)`` modulo ``num_global_experts``. ``num_valid_tokens``, a device
    int32 scalar (e.g. CUDA-graph bucket padding's ``num_token_non_padded``),
    marks the later rows as padding: the larger-batch path routes them to no
    expert and leaves their output rows zero.

    ``phases`` (forces the per-expert split): tokens ``[0, phases.input_split)`` are
    read after ``phases.wait_input(0)``, the rest after ``wait_input(1)``; out
    rows ``[0, phases.output_split)`` are final at ``output_ready(0, out)``, the
    rest at ``output_ready(1, out)``; same tiles and outputs, in three passes.
    """
    num_tokens, hidden = hidden_states.shape
    top_k = topk_ids.shape[1]
    num_local, gemm1_rows = w13.shape[0], w13.shape[1]
    inter_size = gemm1_rows // 2
    device = hidden_states.device
    if out is None:  # else caller-owned [T, H] bf16 storage
        out = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device=device)
    if num_tokens == 0:
        return out
    split = True if phases is not None else split
    if stream_n is None and not split and use_small_kernel(num_tokens, top_k, hidden, inter_size):
        return _fused_small(
            hidden_states, topk_ids, topk_weights, w13, w13_scale, w13_global_scale,
            w2, w2_scale, w2_global_scale, out, num_global_experts, local_expert_start,
            expert_map, norm_weight, norm_eps, apply_norm, norm_weight_first,
            pre_norm_weight, pre_norm_eps,
        )
    if split is None:
        split = stream_n is None and choose_split(num_tokens, top_k, num_global_experts)
    if split:
        stream_n = STREAM_CONFIGS[-1][1]
    elif stream_n is None:
        stream_n = choose_stream_n(num_tokens, top_k, num_global_experts)
    if stream_n not in [cfg[1] for cfg in STREAM_CONFIGS]:
        raise ValueError(f"no stream-kernel configuration with token tiles of {stream_n}")
    num_slots = num_tokens * top_k
    max_tiles = (num_slots + stream_n - 1) // stream_n + num_local
    wide_n = WIDE_N if split else 0
    max_wide = (num_slots + WIDE_N - 1) // WIDE_N + num_local if split else 0

    sync_len = 1 + max_tiles
    tile_ints = (max_tiles + max_wide) * _TILE_INTS
    meta = torch.empty(
        2 * num_slots + tile_ints + 2 + sync_len,
        dtype=torch.int32,
        device=device,
    )
    slot_row = meta[:num_slots]
    route_token = meta[num_slots : 2 * num_slots]
    all_tiles = meta[2 * num_slots : 2 * num_slots + tile_ints].view(-1, _TILE_INTS)
    tiles, wide_tiles = all_tiles[:max_tiles], all_tiles[max_tiles:]
    num_tiles = meta[2 * num_slots + tile_ints :][:2]
    sync = meta[meta.numel() - sync_len :]
    inter = torch.empty((num_slots, inter_size), dtype=torch.bfloat16, device=device)
    # The gathered GEMM1 input is dead once GEMM1 is done, so GEMM2's output reuses it.
    xg_y = torch.empty((num_slots, hidden), dtype=torch.bfloat16, device=device)

    # Large slot counts route over many CTAs (counts, scan, assign).
    seg_slots = ROUTE_SEG_SLOTS if num_slots > ROUTE_SEG_SLOTS else 0
    num_blocks = (num_slots + ROUTE_SEG_SLOTS - 1) // ROUTE_SEG_SLOTS if seg_slots else 0
    block_counts = torch.empty(num_blocks * num_local, dtype=torch.int32, device=device)
    ids = topk_ids if topk_ids.dtype == torch.int32 else topk_ids.to(torch.int32)
    weights = (
        topk_weights if topk_weights.dtype == torch.float32 else topk_weights.float()
    )
    empty_i32 = meta[:0]
    module = _jit_module()
    module.route(
        ids.contiguous(),
        expert_map if expert_map is not None else empty_i32,
        slot_row,
        route_token,
        tiles,
        wide_tiles,
        num_tiles,
        sync,
        block_counts,
        num_global_experts,
        local_expert_start,
        num_local,
        stream_n,
        seg_slots,
        wide_n,
        SPLIT_WIDE_MIN_ROWS if wide_min_rows is None else wide_min_rows,
        SPLIT_HOT_ROWS if hot_rows is None else hot_rows,
        int(hot_rows is None and wide_min_rows is None),
        gemm1_rows // (2 * _BLOCK_M),
        hidden // (2 * _BLOCK_M),
        num_valid_tokens.view(1).to(torch.int32) if num_valid_tokens is not None else empty_i32,
    )
    x = hidden_states.contiguous()
    weights = weights.contiguous()
    pre_w = pre_norm_weight.to(torch.bfloat16).contiguous() if pre_norm_weight is not None else x[:0, 0]

    def gather(start: int, end: int) -> None:
        module.gather(
            x[start:end], slot_row[start * top_k : end * top_k], xg_y, pre_w, float(pre_norm_eps), top_k
        )

    def stream() -> None:
        getattr(module, f"stream_n{stream_n}")(
            xg_y, inter, w13, w13_scale, w13_global_scale,
            w2, w2_scale, w2_global_scale, tiles, num_tiles[:1], sync, max_tiles,
        )

    def wide(tile_list: torch.Tensor, count: torch.Tensor) -> None:
        # The hot experts' wide tiles: disjoint route rows of the same buffers.
        module.gemm1_wide(xg_y, w13, w13_scale, w13_global_scale, inter, tile_list, count, max_wide)
        module.gemm2_wide(inter, w2, w2_scale, w2_global_scale, xg_y, tile_list, count, max_wide)

    def finalize(start: int, end: int) -> None:
        module.finalize(
            xg_y,
            slot_row[start * top_k : end * top_k],
            weights[start:end],
            norm_weight if norm_weight is not None else x[:0, 0],
            out[start:end],
            float(norm_eps),
            bool(apply_norm),
            bool(norm_weight_first),
        )

    if phases is None:
        gather(0, num_tokens)
        stream()
        if split:
            wide(wide_tiles, num_tiles[1:2])
        finalize(0, num_tokens)
        return out
    split_in, split_out = phases.input_split, phases.output_split
    lists, sizes = wide_tiles.new_empty((4 * max_wide + 1, _TILE_INTS)), meta.new_empty(4)
    grid = torch.cuda.get_device_properties(device).multi_processor_count
    module.phase_tiles(wide_tiles, num_tiles[1:2], route_token, lists, sizes, split_in, split_out, hidden // (2 * _BLOCK_M), grid)
    early, mixed, late = [(lists[1 + i * max_wide :][:max_wide], sizes[i : i + 1]) for i in range(3)]
    phases.wait_input(0)
    gather(0, split_in)
    wide(*early)
    phases.wait_input(1)
    gather(split_in, num_tokens)
    stream()
    wide(*mixed)
    finalize(0, split_out)
    phases.output_ready(0, out)
    wide(*late)
    finalize(split_out, num_tokens)
    phases.output_ready(1, out)
    return out


def _fused_small(
    hidden_states, topk_ids, topk_weights, w13, w13_scale, w13_global_scale,
    w2, w2_scale, w2_global_scale, out, num_global_experts, local_expert_start,
    expert_map, norm_weight, norm_eps, apply_norm, norm_weight_first,
    pre_norm_weight=None, pre_norm_eps=1e-6,
) -> torch.Tensor:
    """One fused launch for up to 256 (token, slot) pairs (see small_moe:: in the kernel)."""
    num_tokens, hidden = hidden_states.shape
    top_k = topk_ids.shape[1]
    inter_size = w13.shape[1] // 2
    device = hidden_states.device
    num_slots = num_tokens * top_k
    inter = torch.empty((num_slots, inter_size), dtype=torch.bfloat16, device=device)
    y = torch.empty((num_slots, hidden), dtype=torch.float32, device=device)
    ss = torch.empty((num_slots, hidden // 16), dtype=torch.float32, device=device)
    empty_i32 = ss.view(torch.int32)[:0, 0]
    ids = topk_ids if topk_ids.dtype == torch.int32 else topk_ids.to(torch.int32)
    weights = topk_weights if topk_weights.dtype == torch.float32 else topk_weights.float()
    x = hidden_states.contiguous()
    if pre_norm_weight is not None:
        pre_norm_weight = pre_norm_weight.to(torch.bfloat16).contiguous()
        xn = torch.empty_like(x)
    else:
        pre_norm_weight = xn = x[:0, 0]
    _jit_module().fused_small(
        x, ids.contiguous(), weights.contiguous(),
        expert_map if expert_map is not None else empty_i32,
        w13, w13_scale, w13_global_scale, w2, w2_scale, w2_global_scale,
        norm_weight if norm_weight is not None else x[:0, 0],
        pre_norm_weight, xn, inter, y, ss, out, _small_workspace(device),
        num_global_experts, local_expert_start, float(norm_eps), float(pre_norm_eps), bool(apply_norm),
        bool(norm_weight_first),
    )
    return out


_WARMED_UP: set = set()


@torch.no_grad()
def warmup_nvfp4_w4a16_moe_sm90(
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w13_global_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
    *,
    num_global_experts: int,
    local_expert_start: int = 0,
    top_k: int = 8,
) -> None:
    """Build the JIT module and launch every kernel the forward can select once (at load time, after the
    repack), so that no compilation or first-launch setup happens while serving. Once per device and weight shape."""
    device = w13.device
    key = (device.index, tuple(w13.shape), tuple(w2.shape))
    if key in _WARMED_UP:
        return
    _jit_module()
    hidden = w2.shape[1]
    top_k = max(1, min(top_k, num_global_experts))
    norm_weight = torch.ones(hidden, dtype=torch.bfloat16, device=device)

    def run(num_tokens: int, **kw) -> None:
        x = torch.zeros((num_tokens, hidden), dtype=torch.bfloat16, device=device)
        # Every slot routes to the first local expert.
        ids = torch.full((num_tokens, top_k), local_expert_start, dtype=torch.int32, device=device)
        weights = torch.full((num_tokens, top_k), 1.0 / top_k, dtype=torch.float32, device=device)
        nvfp4_w4a16_moe_sm90(
            x, ids, weights, w13, w13_scale, w13_global_scale, w2, w2_scale, w2_global_scale,
            num_global_experts=num_global_experts, local_expert_start=local_expert_start,
            norm_weight=norm_weight, **kw,
        )

    run(1)  # the fused small-batch kernel
    for _, max_n, _ in STREAM_CONFIGS:
        run(4, stream_n=max_n)
    run(4, split=True)  # the routing's per-expert split and the wide path
    # More slots than one routing CTA takes: the many-CTA routing kernels.
    run(ROUTE_SEG_SLOTS // top_k + 1, split=True)
    torch.cuda.synchronize(device)
    _WARMED_UP.add(key)


__all__ = [
    "check_repackable",
    "choose_split",
    "choose_stream_n",
    "is_supported",
    "nvfp4_w4a16_moe_sm90",
    "repack_nvfp4_moe_weights_sm90_",
    "scales_supported",
    "use_small_kernel",
    "warmup_nvfp4_w4a16_moe_sm90",
]
