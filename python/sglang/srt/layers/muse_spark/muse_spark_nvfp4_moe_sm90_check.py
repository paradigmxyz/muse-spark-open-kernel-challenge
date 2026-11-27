"""Validate the SM90 expert kernel against FP64 references at load time."""

from __future__ import annotations

import logging
import math

import msgspec
import torch

from sglang.kernels.ops.moe.muse_spark_nvfp4_moe_sm90 import (
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    MIN_TILE_ROWS,
    NUM_LOCAL_EXPERTS,
    TOP_K,
    muse_spark_nvfp4_moe_sm90,
)
from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import (
    fused_post_expert_norm_weighted_sum,
)

logger = logging.getLogger(__name__)

# Both tolerances are relative to Marlin's modeled BF16 rounding error.
PARITY_MARGIN = 1.05
AGREEMENT_FRACTION = 0.5
_SEED = 20261113
# Each case pairs the token count with route counts per local expert.
# None balances seven slots across local experts and leaves one remote.
_LIGHT_RUNS = ((64, None),)
# Exercise the 8-, 16-, and 32-row boundaries with and without regular tiles.
_SMALL_TILE_RUNS = (
    (
        64,
        (1, 8, 9, 16, 17, 32, 33, 64, 0, 2, 7, 10, 15, 18, 31, 40)
        + (3, 4, 5, 6, 11, 12, 13, 14, 1, 8, 9, 16, 20, 24, 48, 0),
    ),
    (
        64,
        (1, 8, 9, 16, 17, 32, 25, 0, 0, 2, 7, 10, 15, 18, 31, 24)
        + (3, 4, 5, 6, 11, 12, 13, 14, 1, 8, 9, 16, 20, 24, 28, 0),
    ),
)
# Cover both remainder plans, including empty experts and skewed routes.
# fmt: off
_FULL_RUNS = (
    (8, None),
    (16, None),
    (
        600,
        (
            600, 0, 0, 1, 31, 32, 33, 0,
            63, 64, 65, 0, 127, 128, 129, 0,
            191, 192, 193, 223, 224, 225, 255, 256,
            257, 0, 0, 289, 321, 353, 384, 0,
        ),
    ),
    (
        1024,
        (
            1, 32, 33, 64, 65, 128, 129, 192,
            193, 224, 225, 256, 257, 288, 289, 320,
            321, 352, 353, 384, 385, 449, 512, 600,
            2, 17, 48, 96, 160, 208, 240, 100,
        ),
    ),
    (
        2048,
        (
            1, 32, 33, 64, 65, 128, 129, 160,
            161, 192, 193, 256, 257, 300, 416, 417,
            448, 449, 512, 513, 700, 1000, 2048, 3,
            20, 50, 100, 150, 180, 230, 640, 1500,
        ),
    ),
)
# fmt: on
_E2M1 = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


class CheckReport(msgspec.Struct, frozen=True):
    """Per-layer parity against exact and BF16-rounded references."""

    failure: str  # '' when the layer passed
    worst_parity: (
        float  # max over experts of relL2(kernel, exact) / relL2(reference, exact)
    )
    worst_agreement: (
        float  # max over experts of relL2(kernel, reference) / relL2(reference, exact)
    )
    stock_error: float  # median over experts of relL2(reference, exact)


def route_ids(num_tokens: int, counts, expert_map: torch.Tensor) -> torch.Tensor:
    """Assign each local expert its route count, at most once per token."""
    device = expert_map.device
    is_local = (expert_map >= 0) & (expert_map < NUM_LOCAL_EXPERTS)
    local = torch.nonzero(is_local).flatten()
    global_of = torch.empty((NUM_LOCAL_EXPERTS,), dtype=torch.long, device=device)
    global_of[expert_map[local].long()] = local
    remote = torch.nonzero(~is_local).flatten()
    if counts is None:
        counts = [
            (num_tokens * (TOP_K - 1) + NUM_LOCAL_EXPERTS - 1 - e) // NUM_LOCAL_EXPERTS
            for e in range(NUM_LOCAL_EXPERTS)
        ]
    if (
        len(counts) != NUM_LOCAL_EXPERTS
        or max(counts) > num_tokens
        or sum(counts) > TOP_K * num_tokens
    ):
        raise ValueError(f"route counts do not fit T={num_tokens}")
    # Consecutive slot-major positions visit each token once before repeating.
    p = torch.arange(TOP_K * num_tokens, device=device)
    ids = remote[(p % num_tokens + p // num_tokens) % remote.numel()]
    owner = torch.repeat_interleave(
        torch.arange(NUM_LOCAL_EXPERTS, device=device),
        torch.tensor(counts, device=device),
    )
    ids[: owner.numel()] = global_of[owner]
    return ids.view(TOP_K, num_tokens).t().contiguous()


_DECODE_ROWS = (
    1024  # Decode in chunks to bound FP64 scratch memory.
)


def _matmul_decoded(
    a: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    from sglang.srt.layers.muse_spark.muse_spark_nvfp4_moe_sm90 import (
        marlin_block_scales,
    )

    lut = torch.tensor(_E2M1, dtype=torch.float64, device=weight.device)
    n, k = weight.shape[0], 2 * weight.shape[1]
    out = torch.empty((a.shape[0], n), dtype=torch.float64, device=a.device)
    for n0 in range(0, n, _DECODE_ROWS):
        w, s = weight[n0 : n0 + _DECODE_ROWS], scale[n0 : n0 + _DECODE_ROWS]
        codes = torch.stack((w & 15, w >> 4), dim=-1).flatten(-2).long()
        decoded = lut[codes].view(-1, k // 16, 16) * marlin_block_scales(
            s
        ).double().unsqueeze(-1)
        out[:, n0 : n0 + w.shape[0]] = a @ decoded.view(-1, k).t()
    return out


def _round(x: torch.Tensor) -> torch.Tensor:
    return x.float().to(torch.bfloat16).double()


def _references(x, w13, s13, w2, s2, gs13: float, gs2: float):
    """Return exact and BF16-rounded FP64 expert references."""
    h = _matmul_decoded(x.double(), w13, s13)
    gate, up = h[:, :INTERMEDIATE_SIZE], h[:, INTERMEDIATE_SIZE:]
    exact = (
        _matmul_decoded(torch.nn.functional.silu(gate * gs13) * (up * gs13), w2, s2)
        * gs2
    )
    # Marlin rounds after each GEMM, scale product, and SwiGLU activation.
    gate_r, up_r = _round(_round(gate) * gs13), _round(_round(up) * gs13)
    act = _round(torch.nn.functional.silu(gate_r) * up_r)
    stock = _round(_round(_matmul_decoded(act, w2, s2)) * gs2)
    return exact, stock


def _rel(a: torch.Tensor, ref: torch.Tensor) -> float:
    return float((a - ref).norm() / ref.norm().clamp_min(1e-300))


def _run(runner, num_tokens: int, counts, gen: torch.Generator):
    ids = route_ids(num_tokens, counts, runner.expert_map)
    x = torch.randn((num_tokens, HIDDEN_SIZE), generator=gen, device=ids.device).to(
        torch.bfloat16
    )
    y, rows = runner.expert_outputs(x, ids)
    return x, ids, y, rows


def _route_map_failure(runner, runs) -> str:
    nmap = runner.expert_map.numel()
    for x, ids, _, rows in runs:
        mapped = runner.expert_map[ids.clamp(0, nmap - 1)]
        live = (ids >= 0) & (ids < nmap) & (mapped >= 0) & (mapped < NUM_LOCAL_EXPERTS)
        if not torch.equal(rows >= 0, live):
            return f"T={x.shape[0]}: routes placed for the wrong slots"
        used = rows[live]
        if used.numel() and used.unique().numel() != used.numel():
            return f"T={x.shape[0]}: two routes share a row"
    return ""


def _parity(runner, layer, runs) -> CheckReport:
    natives = (
        layer.gate_up_proj,
        layer.gate_up_proj_weight_scale,
        layer.down_proj,
        layer.down_proj_weight_scale,
    )
    worst_parity = worst_agreement = 0.0
    stock_errors = []
    for e in range(NUM_LOCAL_EXPERTS):
        xs, got = [], []
        for x, ids, y, rows in runs:
            sel = (runner.expert_map[ids.long()] == e).nonzero()
            xs.append(x[sel[:, 0]])
            got.append(y[rows[sel[:, 0], sel[:, 1]].long()])
        x_e, got_e = torch.cat(xs), torch.cat(got).double()
        if x_e.shape[0] == 0:
            continue
        if not bool(torch.isfinite(got_e).all()):
            return CheckReport(
                f"expert {e}: non-finite outputs", math.inf, math.inf, math.nan
            )
        w13, s13, w2, s2 = (t[e] for t in natives)
        exact, stock = _references(
            x_e,
            w13,
            s13,
            w2,
            s2,
            float(runner.w13_global_scale[e]),
            float(runner.w2_global_scale[e]),
        )
        stock_error = max(_rel(stock, exact), 1e-12)
        parity = _rel(got_e, exact) / stock_error
        agreement = _rel(got_e, stock) / stock_error
        stock_errors.append(stock_error)
        worst_parity, worst_agreement = (
            max(worst_parity, parity),
            max(worst_agreement, agreement),
        )
        if parity > PARITY_MARGIN or agreement > AGREEMENT_FRACTION:
            return CheckReport(
                f"expert {e}: error vs FP64 {parity:.4f}x Marlin's, distance to Marlin {agreement:.4f}x",
                worst_parity,
                worst_agreement,
                stock_error,
            )
    median = sorted(stock_errors)[len(stock_errors) // 2] if stock_errors else math.nan
    return CheckReport("", worst_parity, worst_agreement, median)


def _combine_failure(runs, gen: torch.Generator) -> str:
    """Check that row indexing preserves the dense combine bitwise."""
    _, _, y, rows = runs[-1]
    weight = torch.randn((HIDDEN_SIZE,), generator=gen, device=y.device).to(
        torch.bfloat16
    )
    for t in (16, 64):
        r = rows[:t].contiguous()
        scores = torch.rand((t, TOP_K), generator=gen, device=y.device)
        gathered = y.index_select(0, r.clamp(min=0).flatten()).view(
            t, TOP_K, HIDDEN_SIZE
        )
        for weight_first in (True, False):
            kw = dict(norm_weight=weight, eps=1e-8, weight_first=weight_first)
            got = fused_post_expert_norm_weighted_sum(y, scores, expert_rows=r, **kw)
            want = fused_post_expert_norm_weighted_sum(
                gathered, scores, slot_expert_ids=r, **kw
            )
            if not torch.equal(got, want):
                return f"combine T={t} differs from Marlin's"
    return ""


def _full_failure(runner, runs, gen: torch.Generator) -> str:
    x, ids, y, rows = runs[-1]
    y2, rows2 = runner.expert_outputs(x, ids)
    live = rows >= 0
    if not torch.equal(rows, rows2) or not torch.equal(
        y[rows[live].long()], y2[rows2[live].long()]
    ):
        return "two runs of the same batch differ"
    remote = torch.nonzero(runner.expert_map < 0).flatten()
    if remote.numel():
        ids = remote[
            torch.arange(16 * TOP_K, device=remote.device) % remote.numel()
        ].view(16, TOP_K)
        _, rows = runner.expert_outputs(
            torch.zeros((16, HIDDEN_SIZE), dtype=torch.bfloat16, device=ids.device), ids
        )
        if bool((rows >= 0).any()):
            return "an all-remote batch got local rows"
    return _combine_failure(runs, gen)


def _live_rows(runner, x: torch.Tensor, ids: torch.Tensor, min_tile_rows: int):
    y, rows = muse_spark_nvfp4_moe_sm90(
        x,
        ids,
        runner.expert_map,
        runner.w13,
        runner.w2,
        runner.w13_global_scale,
        runner.w2_global_scale,
        runner.num_ctas,
        min_tile_rows=min_tile_rows,
    )
    return rows >= 0, y[rows[rows >= 0].long()]


def exact_min_tile_rows(runner) -> int:
    """Keep small tiles if their sampled outputs match the regular tiles bitwise."""
    if runner.min_tile_rows >= MIN_TILE_ROWS:
        return runner.min_tile_rows
    gen = torch.Generator(device=runner.w13.device).manual_seed(_SEED)
    exact = True
    for num_tokens, counts in _SMALL_TILE_RUNS:
        ids = route_ids(num_tokens, counts, runner.expert_map)
        x = torch.randn((num_tokens, HIDDEN_SIZE), generator=gen, device=ids.device).to(
            torch.bfloat16
        )
        live, got = _live_rows(runner, x, ids, runner.min_tile_rows)
        live_regular, want = _live_rows(runner, x, ids, MIN_TILE_ROWS)
        exact = exact and torch.equal(live, live_regular) and torch.equal(got, want)
    if exact:
        return runner.min_tile_rows
    logger.error(
        "Muse SM90 fused MoE: SMALL TILES REJECTED, their rows differ from the 32-row plan's bits "
        "on this rank; every TP rank keeps 32-row tiles for this layer"
    )
    return MIN_TILE_ROWS


def check_layer(runner, layer, *, full: bool) -> CheckReport:
    """Check fused outputs against references from the checkpoint weights."""
    gen = torch.Generator(device=runner.w13.device).manual_seed(_SEED)
    runs = [
        _run(runner, t, counts, gen)
        for t, counts in (_FULL_RUNS if full else _LIGHT_RUNS)
    ]
    failure = _route_map_failure(runner, runs) or (
        _full_failure(runner, runs, gen) if full else ""
    )
    if failure:
        return CheckReport(failure, math.nan, math.nan, math.nan)
    return _parity(runner, layer, runs)


__all__ = ["CheckReport", "check_layer", "exact_min_tile_rows", "route_ids"]
