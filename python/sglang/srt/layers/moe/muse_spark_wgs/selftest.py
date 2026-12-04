"""Load-time arithmetic checks of one layer's fast path against an FP64 reference with stock's rounding points.

Every check either returns a short summary or raises AdmissionRejected (the layer then keeps stock Marlin).
Nonfinite outputs, references or statistics always reject. What these checks cannot see, by construction:
an error confined to one row (for example four grid steps on its largest channel), errors that are balanced
between steps away from and toward zero, other token widths than the ones run here, and anything the kernel
and this reference get wrong in the same way (global scales, rounding points).
"""

from __future__ import annotations

from typing import Callable

import torch

from sglang.srt.layers.moe.muse_spark_wgs import runner

_INTER = 4096
_POST_NORM_EPS = 1e-8
_E2M1_POS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1 = _E2M1_POS + tuple(-v for v in _E2M1_POS)  # code 8 is -0.0

# Block gate on iso1024 (32 rows per local expert, seed 8024), admit iff |bias| < b and excess < e for every
# expert block: the geometric midpoints of the worst clean value and the weakest planted defect measured on 21
# real-weight (layer, EP rank) items (about 3.6x and 9x margin on each side). The same bounds apply to iso1024 run
# as one runner call and as 32 runner calls of one expert's 32 rows (admission log tokens "t1024" and "t32").
MAIN_BLOCK_BOUNDS = (0.130, 2.70e-3)
_ISO_TOKENS = 1024
_ISO_SEED = 8024
# Mixed routes: worst row error over sqrt(H) x the row's local route weight sum. An engineering
# threshold, not a derived bound: its clean margin and the required negative controls (a dropped second
# local route, rotated weights, a swapped expert) were measured on real weights on an H200.
MIXED_BOUND = 2.0**-4
# Chunks 384 + 384 + 16 on one scratch set: a short tail after two full chunks.
_MIXED_TOKENS = 784
_MIXED_SEED = 4646
# Local route weights by local route count; non-local slots share what is left.
_MIXED_WEIGHTS = {1: (0.5,), 2: (0.75, 0.25), 3: (0.5, 0.375, 0.125)}
_EMPTY_TOKENS = (8, 40)  # a decode-width launch and a wider one
# The large-call path's check (admission runs it once per process and build): mixed-route tokens through
# runner.run_regrouped against the chunk loop, on mixed_statistic with the mixed check's bound. A plumbing check (a
# wrong row map or expert, a lost launch), not an agreement bound.
REGROUP_BOUND = MIXED_BOUND
_REGROUP_TOKENS = 1536
_REGROUP_SEED = 6161
_SIG = 2.0**-8  # significant elements: |ref| >= _SIG x the block maximum


class AdmissionRejected(RuntimeError):
    """A load-time check failed on an intact layer: keep stock Marlin for this layer."""

    def __init__(self, message: str, *, kind: str = "check"):
        super().__init__(message)
        self.kind = kind


# --------------------------------------------------------------------------------------------- checks
def run_selftest(fast, layer, *, check_time: Callable[[str], None]) -> str:
    """The per-layer checks (the mixed-route check is separate: admission runs it once per build)."""
    gs13, gs2 = fast.w13_global_scale, fast.w2_global_scale
    eff = 1.0 + fast.norm_weight.double()
    lo, n_glob, dev = fast.local_start, layer.global_num_experts, fast.device
    done = [_check_norm_semantics(layer._modules["post_expert_norm"], eff=eff)]
    done.append(_check_empty_routes(fast, n_glob=n_glob, lo=lo, dev=dev))
    ref_args = {
        "layer": layer,
        "gs13": gs13,
        "gs2": gs2,
        "eff": eff,
        "lo": lo,
        "check_time": check_time,
    }
    done.append(_check_blocks(fast, n_glob=n_glob, dev=dev, ref_args=ref_args))
    return " ".join(done)


def _check_norm_semantics(norm, *, eff: torch.Tensor) -> str:
    """Stock's own finalize (its Triton kernel, as stock Marlin runs it) on known rows vs this file's reference norm.

    One live slot per row (no cancellation), so FP32 vs FP64 can differ by at most one BF16 step per element.
    """
    from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import (
        fused_post_expert_norm_weighted_sum,
    )

    dev = eff.device
    gen = torch.Generator(device=dev).manual_seed(77)
    y = torch.randn((6, runner.TOP_K, runner.HIDDEN), generator=gen, device=dev)
    y[1, 0, int(eff.abs().argmax())] *= 64.0  # peaked row
    y[2] *= 2.0**-20  # mean square far below eps
    y[3, 0] = 0.0  # zero row
    y[4, 0] = 0.0
    y[4, 0, 7] = 1.0  # one nonzero element
    y[5, 1] = y[5, 0]  # two live slots, same direction
    y = y.to(torch.bfloat16)
    ids = torch.full((6, runner.TOP_K), -1, dtype=torch.int32, device=dev)
    ids[:, 0] = 0
    ids[5, 1] = 1
    scores = torch.full(
        (6, runner.TOP_K), 1.0e4, dtype=torch.float32, device=dev
    )  # dead slots must not leak
    scores[:, 0] = 0.625
    scores[5, :2] = torch.tensor((0.75, 0.25), device=dev)
    stock = fused_post_expert_norm_weighted_sum(
        y,
        scores,
        norm_weight=norm._get_effective_weight().detach().to(torch.bfloat16),
        eps=float(norm.eps),
        weight_first=True,
        slot_expert_ids=ids,
    )
    z = y.double() * eff
    z = z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + _POST_NORM_EPS)
    live = (ids >= 0).unsqueeze(-1)
    ref = (
        torch.where(live, z, torch.zeros_like(z)) * scores.double().unsqueeze(-1)
    ).sum(1)
    ref = ref.to(torch.float32).to(torch.bfloat16)
    if not bool(torch.isfinite(stock.float()).all()):
        raise AdmissionRejected(
            "norm known answer: stock finalize returned nonfinite values"
        )
    steps = (_ordinal(stock) - _ordinal(ref)).abs()
    if bool(stock[3].float().abs().amax() != 0) or int(steps.max()) > 1:
        raise AdmissionRejected(
            f"norm known answer: stock finalize and the reference norm differ by {int(steps.max())} steps"
        )
    return f"norm:{int((steps > 0).sum())}d"


def _check_empty_routes(fast, *, n_glob: int, lo: int, dev) -> str:
    """No local route: the output must be exactly zero (one launch per width)."""
    for t in _EMPTY_TOKENS:
        x, ids, tw = _synthetic(t, n_glob, lo, 999, dev)
        local = (ids >= lo) & (ids < lo + runner.LOCAL_EXPERTS)
        ids = torch.where(local, (ids + runner.LOCAL_EXPERTS) % n_glob, ids)
        out = runner.run(fast, x=x, ids=ids, tw=tw)
        if bool(out.float().abs().amax() != 0):
            raise AdmissionRejected(
                f"T{t} without local routes did not return exact zeros"
            )
    return "empty:0"


def _check_blocks(fast, *, n_glob: int, dev, ref_args: dict) -> str:
    """iso1024 as 32 runner calls of one local expert's 32 rows, then as one runner call (launches of 384 + 384 +
    256 tokens), both checked against MAIN_BLOCK_BOUNDS. The 32-row calls split stream-K units into three or more shares, as
    decode widths do; the one call does not."""
    x, ids, tw = _isolation(_ISO_TOKENS, n_glob, ref_args["lo"], _ISO_SEED, dev)
    ref = _reference(x=x, ids=ids, tw=tw, **ref_args)
    rows = _ISO_TOKENS // runner.LOCAL_EXPERTS
    t32 = torch.cat(
        [
            runner.run(
                fast, x=x[i : i + rows], ids=ids[i : i + rows], tw=tw[i : i + rows]
            )
            for i in range(0, _ISO_TOKENS, rows)
        ]
    )
    t1024 = runner.run(fast, x=x, ids=ids, tw=tw)
    bounds = MAIN_BLOCK_BOUNDS
    out = []
    for name, calls, got in (
        ("t1024", "one call", t1024),
        ("t32", "32-row calls", t32),
    ):
        bias, excess = block_stats(got, ref, blocks=runner.LOCAL_EXPERTS)
        worst = int(
            torch.argmax(torch.maximum(bias.abs() / bounds[0], excess / bounds[1]))
        )
        if not bool(((bias.abs() < bounds[0]) & (excess < bounds[1])).all()):
            raise AdmissionRejected(
                f"iso1024 in {calls}, local expert {worst}: |bias| {float(bias[worst].abs()):.3g} (bound {bounds[0]}), "
                f"excess {float(excess[worst]):.3g} (bound {bounds[1]})"
            )
        out.append(f"{name}:b{float(bias.abs().max()):.2g}/e{float(excess.max()):.2g}")
    return " ".join(out)


def check_mixed(fast, layer, *, check_time: Callable[[str], None]) -> str:
    """The loose mixed-route check: T784 with 0 to 3 local routes per token in every slot."""
    lo, dev = fast.local_start, fast.device
    x, ids, tw, n_local = mixed_batch(
        _MIXED_TOKENS, layer.global_num_experts, lo, _MIXED_SEED, dev
    )
    ref_args = {
        "layer": layer,
        "gs13": fast.w13_global_scale,
        "gs2": fast.w2_global_scale,
        "eff": 1.0 + fast.norm_weight.double(),
        "lo": lo,
        "check_time": check_time,
    }
    ref = _reference(x=x, ids=ids, tw=tw, **ref_args)
    out = runner.run(fast, x=x, ids=ids, tw=tw)
    worst = mixed_statistic(
        out=out, ref=ref, ids=ids, tw=tw, lo=ref_args["lo"], n_local=n_local
    )
    if not worst < MIXED_BOUND:
        raise AdmissionRejected(
            f"mixed routes: worst row error {worst:.3g} of its route weight (bound {MIXED_BOUND})"
        )
    return f"mixed:{worst:.2g}"


def regroup_statistic(fast, layer) -> float:
    """The regroup check's statistic: mixed_statistic of runner.run_regrouped against runner.run on 1,536 tokens
    with 0 to 3 local routes each (AdmissionRejected on a nonfinite value or a nonzero row without a local route)."""
    lo, dev = fast.local_start, fast.device
    x, ids, tw, n_local = mixed_batch(
        _REGROUP_TOKENS, layer.global_num_experts, lo, _REGROUP_SEED, dev
    )
    loop = runner.run(fast, x=x, ids=ids, tw=tw)
    got = torch.empty_like(loop)
    runner.run_regrouped(fast, x=x, ids=ids, tw=tw, out=got)
    return mixed_statistic(out=got, ref=loop, ids=ids, tw=tw, lo=lo, n_local=n_local)


def check_regroup(fast, layer, *, check_time: Callable[[str], None]) -> str:
    """The large-call path against the chunk loop; it also compiles finalize's kernel, inside the layer deadline."""
    check_time("regroup check")
    worst = regroup_statistic(fast, layer)
    if not worst < REGROUP_BOUND:
        raise AdmissionRejected(
            f"regrouped routes vs the chunk loop: worst row error {worst:.3g} of its route weight (bound {REGROUP_BOUND})",
            kind="regroup check",
        )
    return f"regroup:{worst:.2g}"


# ------------------------------------------------------------------------------------------ statistics
def _ordinal(b: torch.Tensor) -> torch.Tensor:
    """BF16 -> position on the ordered grid (+mag / -mag, so +0 == -0)."""
    bits = b.contiguous().view(torch.int16).to(torch.int64)
    mag = bits & 0x7FFF
    return torch.where(bits < 0, -mag, mag)


def _from_ordinal(o: torch.Tensor) -> torch.Tensor:
    mag = o.abs()
    bits = torch.where(o < 0, mag | 0x8000, mag)
    return (
        torch.where(bits >= 0x8000, bits - 0x10000, bits)
        .to(torch.int16)
        .view(torch.bfloat16)
    )


def block_stats(out: torch.Tensor, ref: torch.Tensor, *, blocks: int) -> tuple:
    """Per block of rows: (signed bias, excess), both FP64; nonfinite or zero-energy input rejects.

    bias: mean grid steps away from zero over significant elements; excess: L2 of the error beyond one grid
    step at each element, over the block's reference L2.
    """
    if not (
        bool(torch.isfinite(out.float()).all())
        and bool(torch.isfinite(ref.float()).all())
    ):
        raise AdmissionRejected("nonfinite kernel output or reference")
    o, r = _ordinal(out), _ordinal(ref)
    d = o - r
    rd, delta = ref.double(), out.double() - ref.double()
    step = (_from_ordinal(r + torch.sign(d)).double() - rd).abs()
    over = torch.where(
        d != 0, (delta.abs() - step).clamp_min(0.0), torch.zeros_like(delta)
    )
    move = torch.where(rd != 0, torch.sign(rd).to(torch.int64) * d, o.abs())
    shp = (blocks, -1)
    rd, over, move = rd.reshape(shp), over.reshape(shp), move.reshape(shp)
    sig = rd.abs() >= _SIG * rd.abs().amax(1, keepdim=True)
    bias = torch.where(sig, move, torch.zeros_like(move)).sum(1).double() / sig.sum(
        1
    ).clamp_min(1)
    norm = rd.pow(2).sum(1).sqrt()
    if bool((norm == 0).any()):
        raise AdmissionRejected("an expert block has no reference energy")
    excess = over.pow(2).sum(1).sqrt() / norm
    if not (bool(torch.isfinite(bias).all()) and bool(torch.isfinite(excess).all())):
        raise AdmissionRejected("nonfinite block statistic")
    return bias, excess


def mixed_statistic(*, out, ref, ids, tw, lo: int, n_local: torch.Tensor) -> float:
    """Worst row error over sqrt(H) x the row's local route weight; rows without a local route must be zero."""
    if not (
        bool(torch.isfinite(out.float()).all())
        and bool(torch.isfinite(ref.float()).all())
    ):
        raise AdmissionRejected("mixed routes: nonfinite kernel output or reference")
    empty = n_local == 0
    if bool((out.float().abs().amax(1) != 0)[empty].any()):
        raise AdmissionRejected(
            "mixed routes: a row without a local route is not exactly zero"
        )
    local = (ids >= lo) & (ids < lo + runner.LOCAL_EXPERTS)
    weight = torch.where(
        local, tw.double(), torch.zeros_like(tw, dtype=torch.float64)
    ).sum(1)
    if bool(empty.all()):
        return 0.0
    err = (out.double() - ref.double()).norm(dim=1)
    rel = err[~empty] / (weight[~empty] * runner.HIDDEN**0.5)
    worst = float(rel.max())
    if worst != worst:
        raise AdmissionRejected("mixed routes: nonfinite statistic")
    return worst


# ------------------------------------------------------------------------------------------- batches
def _synthetic(t: int, n_experts: int, lo: int, seed: int, dev):
    gen = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn((t, runner.HIDDEN), generator=gen, device=dev).to(torch.bfloat16)
    scores = torch.rand((t, n_experts), generator=gen, device=dev)
    scores[:, lo : lo + runner.LOCAL_EXPERTS] += (
        0.35  # most tokens keep a few local routes under EP
    )
    top = scores.topk(runner.TOP_K, dim=-1)
    return (
        x,
        top.indices.to(torch.int32),
        (top.values / top.values.sum(-1, keepdim=True)).float(),
    )


def _isolation(t: int, n_experts: int, lo: int, seed: int, dev):
    """t tokens in 32 equal blocks: block e routes slot 0 to local expert e and slots 1..7 outside the rank."""
    x, _, tw = _synthetic(t, n_experts, lo, seed, dev)
    gen = torch.Generator(device=dev).manual_seed(seed + 1)
    others = torch.cat(
        (
            torch.arange(0, lo, device=dev),
            torch.arange(lo + runner.LOCAL_EXPERTS, n_experts, device=dev),
        )
    )
    pick = torch.rand((t, others.numel()), generator=gen, device=dev).argsort(dim=1)[
        :, : runner.TOP_K - 1
    ]
    own = lo + torch.arange(t, device=dev) // (t // runner.LOCAL_EXPERTS)
    return (
        x,
        torch.cat((own[:, None], others[pick]), 1).to(torch.int32).contiguous(),
        tw,
    )


def mixed_batch(t: int, n_experts: int, lo: int, seed: int, dev):
    """Token i has i % 4 local routes in rotating slots (every slot carries local routes), distinct local
    experts (7 i + 13 j) % 32 and the fixed weights _MIXED_WEIGHTS; returns (x, ids, tw, local route count)."""
    gen = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn((t, runner.HIDDEN), generator=gen, device=dev).to(torch.bfloat16)
    outside = n_experts - runner.LOCAL_EXPERTS
    ids, tw = [], []
    for i in range(t):
        c, base = i % 4, (i // 4) % runner.TOP_K
        slots = {(base + 3 * j) % runner.TOP_K: j for j in range(c)}
        weights = _MIXED_WEIGHTS.get(c, ())
        rest = (1.0 - sum(weights)) / (runner.TOP_K - c)
        row_ids, row_tw = [], []
        for s in range(runner.TOP_K):
            if s in slots:
                row_ids.append(lo + (7 * i + 13 * slots[s]) % runner.LOCAL_EXPERTS)
                row_tw.append(weights[slots[s]])
            else:
                row_ids.append(
                    (lo + runner.LOCAL_EXPERTS + (i + 37 * s) % outside) % n_experts
                )
                row_tw.append(rest)
        ids.append(row_ids)
        tw.append(row_tw)
    ids = torch.tensor(ids, dtype=torch.int32, device=dev)
    tw = torch.tensor(tw, dtype=torch.float32, device=dev)
    return x, ids, tw, torch.tensor([i % 4 for i in range(t)], device=dev)


# ------------------------------------------------------------------------------------------ reference
def _dequant(codes: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    """codes uint8 [R, K/2] (low nibble first), sf e4m3 [R, K/16] -> [R, K] FP64 (global scale not applied)."""
    lut = torch.tensor(_E2M1, dtype=torch.float64, device=codes.device)
    c = codes.long()
    vals = torch.stack((lut[c & 15], lut[c >> 4]), -1).reshape(codes.shape[0], -1)
    return vals * sf.to(torch.float64).repeat_interleave(16, dim=1)


def _bf16(t: torch.Tensor) -> torch.Tensor:
    return t.to(torch.float32).to(torch.bfloat16).to(torch.float64)


def _stock_first(acc: torch.Tensor) -> torch.Tensor:
    """Stock Marlin's first rounding of a completed GEMM accumulator (true units): stock keeps it at 2^-119 x
    the true value, so below 2^-7 its BF16 is subnormal: round half to even on the 2^-14 grid."""
    return torch.where(
        acc.abs() < 2.0**-7, torch.round(acc * 2.0**14) * 2.0**-14, _bf16(acc)
    )


def _oracle_gemm(a, codes, sf, gs) -> torch.Tensor:
    """A completed expert GEMM on the BF16 grid: stock rounds the accumulator to BF16, then multiplies by the
    BF16 global scale in BF16 (both products are exact before their rounding)."""
    return _bf16(_stock_first(a @ _dequant(codes, sf).T) * gs.to(torch.float64))


def _oracle_expert(xe, w13, s13, w2, s2, gs13, gs2, eff) -> torch.Tensor:
    """One expert's normalized rows with stock's BF16 points: GEMM1, silu x up, GEMM2, weight-first norm."""
    h = _oracle_gemm(xe, w13, s13, gs13)
    gate, up = h[:, :_INTER], h[:, _INTER:]
    a = _bf16(gate / (1.0 + torch.exp(-gate)) * up)
    z = _oracle_gemm(a, w2, s2, gs2) * eff
    return z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + _POST_NORM_EPS)


def _reference(*, layer, x, ids, tw, gs13, gs2, eff, lo, check_time) -> torch.Tensor:
    """Per local route the reference expert output, weighted by its score and summed in FP64, then BF16."""
    out = torch.zeros((x.shape[0], runner.HIDDEN), dtype=torch.float64, device=x.device)
    xd = x.to(torch.float64)
    for e in torch.unique(ids).tolist():
        if not lo <= e < lo + runner.LOCAL_EXPERTS:
            continue
        check_time("self-test reference")
        le = e - lo
        tok, slot = (ids == e).nonzero(as_tuple=True)
        z = _oracle_expert(
            xd[tok],
            layer.gate_up_proj[le],
            layer.gate_up_proj_weight_scale[le],
            layer.down_proj[le],
            layer.down_proj_weight_scale[le],
            gs13[le],
            gs2[le],
            eff,
        )
        out.index_add_(0, tok, z * tw[tok, slot].to(torch.float64).unsqueeze(1))
    return out.to(torch.float32).to(torch.bfloat16)
