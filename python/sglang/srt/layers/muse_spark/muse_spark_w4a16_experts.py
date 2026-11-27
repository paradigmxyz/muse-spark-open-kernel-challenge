"""Muse Spark NVFP4 experts on the fused W4A16 kernel (Hopper, expert parallel).

At load, a layer whose experts the kernel supports is repacked once into the kernel's layout in place of
Marlin's (the model keeps one copy of the experts), and only after the kernel, its host-planned large-batch
form and the dense large-batch path have all reproduced the checkpoint math on probe batches. Every other layer
keeps the stock Marlin path, large batches included. An armed layer runs:

* up to ``max_tokens`` tokens (decode / verify): one kernel call, CUDA-graph capturable;
* larger batches, planned on the host: routes sorted by expert, ``max_tokens`` routes per call, so an expert's
  weights stream once per call it appears in rather than once per token slice; from the dense threshold on
  (``_DENSE_MIN_TOKENS`` tokens), one expansion per expert and cuBLAS GEMMs, the Marlin layers' large-batch
  path reading this layout.
"""

from __future__ import annotations

import logging
import math
import time
import weakref
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.ops.moe.muse_spark_w4a16_moe import (
    DEQUANT_SCALE,
    HIDDEN,
    INTERMEDIATE,
    MAX_LOCAL_EXPERTS,
    TOP_K,
    muse_spark_w4a16_dequant,
    muse_spark_w4a16_max_tokens,
    muse_spark_w4a16_moe,
    muse_spark_w4a16_workspace,
    pack_muse_spark_w4a16,
    wgs_scales_exact,
)

if TYPE_CHECKING:
    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts

logger = logging.getLogger(__name__)

# Tokens per kernel call. The kernel takes up to muse_spark_w4a16_max_tokens() (384); calls of up to 257
# tokens are what the kernel-track tests ran, and verify batches stay within 256 (32 requests x 8 tokens).
_MAX_TOKENS_PER_CALL = 256
# Load-time probes: (tokens, local-expert bias). A bias of 1 makes the rank's experts hot: most routes of a
# token are local, the first expert takes nearly every token (several jobs per call) and the 400 tokens span
# two calls (256 + 144). Bias 0 is plain random routing: tokens without a local route must come out zero.
_TOKEN_PROBES = ((8, 0.0), (400, 1.0))
_ROUTE_PROBE = (1000, 0.3)
_DENSE_PROBE = (512, 0.3)
# A probe passes when no output row deviates from the reference by more than this (relative L2 norm). The
# kernel matches the reference up to fp32 summation order and bf16 rounding (~1e-3); a wrong operand, scale
# or route is off by O(1).
_MAX_ROW_ERROR = 2e-2
# The dense path also rounds the gate/up product to bf16 before the activation, as Marlin does and the reference
# does not (~6e-3 on its own).
_MAX_DENSE_ROW_ERROR = 5e-2
# The probes above are small; a prefill chunk is not. The first layer that passes them also runs its large-batch
# paths on one batch of this many tokens: the dense path has to match the host-planned one there, and the startup
# report carries what each costs.
_LARGE_BATCH_TOKENS = 16384
# SMs the large-batch check offers the dequant of the overlapped dense loop (0: the GEMMs take every SM), and
# how much faster than no split a split has to be to be used. The grid of the strided-dequant exactness probe.
_SM_SPLITS = (0, 8, 16, 24, 32)
_SM_SPLIT_MIN_GAIN = 0.97
_STRIDED_DEQUANT_BLOCKS = 37
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


class _State:
    """Process-wide outcome of the load-time checks, reported once."""

    armed = 0
    route_major = 0
    dense = 0
    off = 0
    broken = False  # the kernel failed to build or launch, or its large-batch check failed: do not try again
    detail = ""  # the first armed layer's check result
    reason = ""  # why the first layer stayed on Marlin
    reported = 0  # bit 0: at the first forward, bit 1: at the first host-planned batch
    side_streams: dict[int, torch.cuda.Stream] = {}
    layers: weakref.WeakSet[FusedW4A16Experts] = weakref.WeakSet()  # the armed layers
    pipelined = True  # the dense loop the checks try first: dequant on a second stream, or in line
    large_batch = ""  # the large-batch check's result
    memory = (0, 0)  # bytes the caching allocator had allocated / reserved once the last layer was armed


def report_fused_w4a16(*, large_batch: bool = False) -> None:
    """Log the load-time outcome at the first forward (every layer has been processed by then), and once more
    at the first host-planned batch, which comes after the startup output."""
    state = _State
    key = 2 if large_batch else 1
    if state.reported & key:
        return
    state.reported |= key
    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import _DENSE_MIN_TOKENS

    if not (state.armed or state.off):
        return
    logger.info(
        "Muse NVFP4 experts: fused W4A16 kernel armed on %d layers (host-planned batches on %d, dense "
        "batches of >= %d tokens on %d), Marlin on %d%s%s",
        state.armed,
        state.route_major,
        _DENSE_MIN_TOKENS,
        state.dense,
        state.off,
        f" ({state.reason})" if state.reason else "",
        f"; check: {state.detail}" if state.detail else "",
    )


def fused_w4a16_status() -> str:
    """The armed layers for the startup report: what the load-time checks found, and what still holds now."""
    state = _State
    text = f"W4A16 experts armed {state.armed}, Marlin {state.off} ({state.reason or '-'})"
    if not state.armed:
        return text
    dense = sum(fused.dense_ready for fused in state.layers)
    route_major = sum(fused.route_major_ready for fused in state.layers)
    allocated, reserved = state.memory
    return (
        f"{text}, dense batches on {dense}, host-planned on {route_major}; check: {state.detail}; "
        f"{state.large_batch}; {allocated / 2**30:.1f} GiB allocated, {reserved / 2**30:.1f} reserved after arming"
    )


class FusedW4A16Experts:
    """One layer's experts in the fused kernel's layout, and the kernel paths that read it."""

    def __init__(
        self,
        *,
        w13: torch.Tensor,
        w2: torch.Tensor,
        gs13: torch.Tensor,
        gs2: torch.Tensor,
        local_expert_offset: int,
    ) -> None:
        self.w13 = w13  # uint8 [local experts, bytes], WGS layout
        self.w2 = w2
        self.gs13 = gs13  # fp32 [local experts]: Marlin's global scales (bf16 values)
        self.gs2 = gs2
        # The dense operand carries 2^-62; gs holds bf16 values, so these products are exact in bf16.
        self.dense_scale13 = (gs13 * DEQUANT_SCALE).to(torch.bfloat16)
        self.dense_scale2 = (gs2 * DEQUANT_SCALE).to(torch.bfloat16)
        self.local_expert_offset = local_expert_offset
        self.num_local_experts = w13.shape[0]
        self.max_tokens = min(muse_spark_w4a16_max_tokens(), _MAX_TOKENS_PER_CALL)
        muse_spark_w4a16_workspace(w13.device)  # resident: allocated here, on the caller's stream
        self.route_major_ready = False
        self.dense_ready = False
        self._dense_alphas: Optional[tuple[list[float], list[float]]] = None

    @property
    def dense_shape(self) -> tuple[int, int]:
        """(hidden, intermediate): an expert's dense operands are [2 * intermediate, hidden] and
        [hidden, intermediate]."""
        return HIDDEN, INTERMEDIATE

    def dense_alphas(self) -> tuple[list[float], list[float]]:
        """The dense scales as host floats (gate/up, down), for the GEMM epilogues; read once."""
        if self._dense_alphas is None:
            self._dense_alphas = (self.dense_scale13.float().tolist(), self.dense_scale2.float().tolist())
        return self._dense_alphas

    def dequant(self, gate_up: bool, expert: int, out: torch.Tensor, max_blocks: int = 0) -> None:
        """The dense bf16 operand of one expert (values times 2^-62), for the large-batch GEMMs; launched on
        the current torch stream, on at most ``max_blocks`` thread blocks when that is not 0."""
        muse_spark_w4a16_dequant(
            self.w13 if gate_up else self.w2, out, expert, gate_up=gate_up, max_blocks=max_blocks
        )

    def _call(self, x, ids, weights, out, norm_weight, eps) -> None:
        muse_spark_w4a16_moe(
            w13=self.w13,
            w2=self.w2,
            gs13=self.gs13,
            gs2=self.gs2,
            norm_weight=norm_weight,
            hidden_states=x,
            topk_ids=ids,
            topk_weights=weights,
            out=out,
            local_expert_offset=self.local_expert_offset,
            eps=eps,
        )

    def token_major(self, x, ids, weights, out, norm_weight, eps) -> None:
        """Token slices of ``max_tokens``: no host sync, so CUDA-graph capturable at any size."""
        for start in range(0, x.shape[0], self.max_tokens):
            end = min(x.shape[0], start + self.max_tokens)
            self._call(x[start:end], ids[start:end], weights[start:end], out[start:end], norm_weight, eps)

    def route_major(self, x, ids, weights, out, norm_weight, eps) -> None:
        """Routes sorted by expert, ``max_tokens`` per call, each route as a one-route row; the rows of a token
        are summed in fp32. Reads the route count on the host: eager only."""
        local = ids.view(-1) - self.local_expert_offset
        is_local = (local >= 0) & (local < self.num_local_experts)
        order = torch.argsort(torch.where(is_local, local, self.num_local_experts), stable=True)
        num_routes = int(is_local.sum().item())
        acc = torch.zeros((x.shape[0], HIDDEN), dtype=torch.float32, device=x.device)
        if num_routes:
            routes = order[:num_routes]
            tokens = torch.div(routes, TOP_K, rounding_mode="floor")
            route_ids = torch.full((num_routes, TOP_K), -1, dtype=torch.int32, device=x.device)
            route_ids[:, 0] = ids.view(-1)[routes]
            route_weights = torch.zeros((num_routes, TOP_K), dtype=torch.float32, device=x.device)
            route_weights[:, 0] = weights.view(-1)[routes]
            rows = torch.empty((self.max_tokens, HIDDEN), dtype=torch.float32, device=x.device)
            for start in range(0, num_routes, self.max_tokens):
                end = min(num_routes, start + self.max_tokens)
                chunk_tokens = tokens[start:end]
                self._call(
                    x.index_select(0, chunk_tokens),
                    route_ids[start:end],
                    route_weights[start:end],
                    rows[: end - start],
                    norm_weight,
                    eps,
                )
                acc.index_add_(0, chunk_tokens, rows[: end - start])
        out.copy_(acc)


# ------------------------------------------------------------------------------ arming at load
def _ineligible(layer: MuseSpark1xFp4Experts) -> Optional[str]:
    """Why the fused kernel cannot serve this layer, or None."""
    from sglang.srt.layers.moe.utils import get_moe_a2a_backend
    from sglang.srt.layers.muse_spark.muse_spark_layers import (
        MuseSpark1xRMSNormWithInputScale,
    )

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        return "needs sm_90"
    if (
        layer.params_dtype != torch.bfloat16
        or layer.hidden_size != HIDDEN
        or layer.intermediate_size_per_partition != INTERMEDIATE
        or layer.top_k != TOP_K
        or not layer.moe_runner_config.is_gated
        or layer.quant_config.group_size != 16
    ):
        return "shape or dtype"
    if not (
        layer.num_local_experts <= MAX_LOCAL_EXPERTS
        and layer.num_local_experts < layer.global_num_experts
        and layer.local_expert_offset + layer.num_local_experts <= layer.global_num_experts
    ):
        return "needs expert parallelism with at most 32 local experts"
    if getattr(layer, "inference_moe_w13_interleaved", False) or get_moe_a2a_backend().is_megamoe():
        return "checkpoint layout or all-to-all backend"
    norm = getattr(layer, "post_expert_norm", None)
    if not isinstance(norm, MuseSpark1xRMSNormWithInputScale) or norm._get_effective_weight() is None:
        return "needs the weighted, weight-first post-expert norm"
    e = layer.num_local_experts
    for name, shape, dtype in (
        ("gate_up_proj", (e, 2 * INTERMEDIATE, HIDDEN // 2), torch.uint8),
        ("down_proj", (e, HIDDEN, INTERMEDIATE // 2), torch.uint8),
        ("gate_up_proj_weight_scale", (e, 2 * INTERMEDIATE, HIDDEN // 16), torch.float8_e4m3fn),
        ("down_proj_weight_scale", (e, HIDDEN, INTERMEDIATE // 16), torch.float8_e4m3fn),
    ):
        param = getattr(layer, name, None)
        if param is None or tuple(param.shape) != shape or param.dtype != dtype or not param.is_cuda:
            return f"{name} layout"
    if not (
        wgs_scales_exact(layer.gate_up_proj.data, layer.gate_up_proj_weight_scale.data)
        and wgs_scales_exact(layer.down_proj.data, layer.down_proj_weight_scale.data)
    ):
        return "block scales outside the exact decode range"
    return None


def _global_scales(layer: MuseSpark1xFp4Experts) -> tuple[torch.Tensor, torch.Tensor]:
    """The per-expert global scales Marlin applies: the gate column for gate/up, rounded to bf16."""
    gs13 = layer.gate_up_proj_weight_scale_2.data
    if gs13.dim() == 2:
        gs13 = gs13[:, 0]
    gs2 = layer.down_proj_weight_scale_2.data
    return (
        gs13.to(torch.bfloat16).float().contiguous(),
        gs2.to(torch.bfloat16).float().contiguous(),
    )


class _Probe:
    """A random batch routed over all experts, and its reference output."""

    def __init__(self, num_tokens: int, bias: float, layer, generator, device) -> None:
        lo, n = layer.local_expert_offset, layer.num_local_experts
        scores = torch.rand((num_tokens, layer.global_num_experts), generator=generator, dtype=torch.float32)
        if bias:
            hot = min(n, 4)
            scores[:, lo : lo + hot] += bias * torch.tensor([1.0, 0.8, 0.6, 0.4][:hot], dtype=torch.float32)
            scores[:, lo + hot : lo + n] += bias * torch.rand(n - hot, generator=generator, dtype=torch.float32)
        weights = torch.rand((num_tokens, TOP_K), generator=generator, dtype=torch.float32) + 0.1
        self.x = torch.randn((num_tokens, HIDDEN), generator=generator, dtype=torch.float32).to(device, torch.bfloat16)
        self.ids = scores.topk(TOP_K, dim=1).indices.to(device=device, dtype=torch.int32)
        self.weights = (weights / weights.sum(1, keepdim=True)).to(device)
        self.ref = torch.zeros((num_tokens, HIDDEN), dtype=torch.float32, device=device)

    def error(self, out: torch.Tensor) -> float:
        """Largest relative L2 deviation of an output row from the reference (inf on a nonzero dead row)."""
        err = (out.float() - self.ref).norm(dim=1)
        norm = self.ref.norm(dim=1)
        if bool((err[norm == 0] > 0).any()):
            return math.inf
        live = norm > 0
        return float((err[live] / norm[live]).max()) if bool(live.any()) else 0.0


def _dequant_checkpoint(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """bf16 [rows, K] e2m1 * e4m3 of one expert's matrix (exact; global scale not applied)."""
    lut = torch.tensor(_E2M1 + tuple(-v for v in _E2M1), dtype=torch.bfloat16, device=codes.device)
    nib = torch.stack((codes & 0xF, codes >> 4), -1).reshape(-1).int()
    values = lut.index_select(0, nib).view(codes.shape[0], -1)
    return values * scales.to(torch.bfloat16).repeat_interleave(16, dim=1)


def _reference(layer, probes, gs13, gs2, norm_weight, eps) -> None:
    """Fill each probe's fp32 reference output from the checkpoint tensors, one expert at a time."""
    lo = layer.local_expert_offset
    for e in range(layer.num_local_experts):
        hits = [(p, (p.ids == lo + e).nonzero()) for p in probes]
        if not any(hit.numel() for _, hit in hits):
            continue
        w13 = _dequant_checkpoint(layer.gate_up_proj.data[e], layer.gate_up_proj_weight_scale.data[e]).float()
        w2 = _dequant_checkpoint(layer.down_proj.data[e], layer.down_proj_weight_scale.data[e]).float()
        for probe, hit in hits:
            if not hit.numel():
                continue
            tok, slot = hit[:, 0], hit[:, 1]
            h = (probe.x.index_select(0, tok).float() @ w13.t()) * gs13[e]
            inter = (torch.nn.functional.silu(h[:, :INTERMEDIATE]) * h[:, INTERMEDIATE:]).to(torch.bfloat16)
            v = (inter.float() @ w2.t()) * gs2[e] * norm_weight.float()
            v = v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + eps)
            probe.ref.index_add_(0, tok, v * probe.weights[tok, slot].unsqueeze(-1))


def _operand_exact(layer, fused: FusedW4A16Experts) -> bool:
    """The dense operand equals the checkpoint values (times 2^-62) bit for bit, first and last expert."""
    for e in sorted({0, fused.num_local_experts - 1}):
        for gate_up, codes, scales in (
            (True, layer.gate_up_proj.data[e], layer.gate_up_proj_weight_scale.data[e]),
            (False, layer.down_proj.data[e], layer.down_proj_weight_scale.data[e]),
        ):
            want = _dequant_checkpoint(codes, scales) * (1.0 / DEQUANT_SCALE)
            got = torch.empty_like(want)
            fused.dequant(gate_up, e, got)
            if not torch.equal(got.view(torch.int16), want.view(torch.int16)):
                return False
    return True


def _strided_dequant_exact(fused: FusedW4A16Experts) -> bool:
    """A dequant on a capped grid (each block striding over the pieces) equals the full-grid one, bit for bit."""
    for gate_up in (True, False):
        rows = 2 * INTERMEDIATE if gate_up else HIDDEN
        want = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=fused.w13.device)
        got = torch.full_like(want, math.nan)
        e = fused.num_local_experts - 1
        fused.dequant(gate_up, e, want)
        fused.dequant(gate_up, e, got, _STRIDED_DEQUANT_BLOCKS)
        if not torch.equal(got.view(torch.int16), want.view(torch.int16)):
            return False
    return True


def _check(layer, fused: FusedW4A16Experts, norm_weight, eps) -> tuple[bool, str]:
    """Every path of ``fused`` on probe batches against the checkpoint reference.

    Sets ``fused.route_major_ready`` / ``fused.dense_ready`` (and the layer's dense pipeline flag) by their
    probes; returns whether all of them passed, and the errors. ``layer._fused`` must be ``fused``. A layer
    whose large batches the fused layout cannot serve stays on Marlin, whose dense large-batch path is the
    faster one for a prefill chunk.
    """
    device = fused.w13.device
    generator = torch.Generator().manual_seed(0)
    token_probes = [_Probe(t, b, layer, generator, device) for t, b in _TOKEN_PROBES]
    route_probe = _Probe(*_ROUTE_PROBE, layer, generator, device)
    dense_probe = _Probe(*_DENSE_PROBE, layer, generator, device)
    _reference(layer, [*token_probes, route_probe, dense_probe], fused.gs13, fused.gs2, norm_weight, eps)

    def run(probe: _Probe, path) -> float:
        out = torch.empty((probe.x.shape[0], HIDDEN), dtype=torch.bfloat16, device=device)
        path(probe.x, probe.ids, probe.weights, out, norm_weight, eps)
        return probe.error(out)

    errors = [run(probe, fused.token_major) for probe in token_probes]
    detail = "kernel max row error " + "/".join(f"{err:.1e}" for err in errors)
    if not all(err <= _MAX_ROW_ERROR for err in errors):
        return False, detail
    route_err = run(route_probe, fused.route_major)
    fused.route_major_ready = route_err <= _MAX_ROW_ERROR
    detail += f", host-planned {route_err:.1e}"
    if not fused.route_major_ready:
        return False, detail
    if not _operand_exact(layer, fused):
        return False, detail + ", dense operand differs"
    for pipelined in (_State.pipelined, not _State.pipelined):
        layer.set_dense_pipeline(pipelined)
        dense_err = run(dense_probe, layer.fused_dense_into)
        if dense_err <= _MAX_DENSE_ROW_ERROR:
            fused.dense_ready = True
            return True, detail + f", dense {dense_err:.1e}" + ("" if pipelined else " (sequential)")
    layer.set_dense_pipeline(False)
    return False, detail + f", dense {dense_err:.1e}"


def _check_large_batch(layer, fused: FusedW4A16Experts, norm_weight, eps) -> tuple[bool, str]:
    """The dense path against the host-planned one on a batch of ``_LARGE_BATCH_TOKENS`` tokens, and their cost.

    Returns whether the two agree and the timings for the startup report: milliseconds until a (second, warm)
    call returns and until its kernels are done, per dense loop, and the dequant alone. The overlapped loop
    must also reproduce the sequential one bit for bit, as on the Marlin layers; the faster loop that passes
    becomes the one this layer runs and the later layers' checks try first.
    """
    device = fused.w13.device
    probe = _Probe(_LARGE_BATCH_TOKENS, 0.0, layer, torch.Generator().manual_seed(1), device)
    out = torch.empty((probe.x.shape[0], HIDDEN), dtype=torch.bfloat16, device=device)

    def timed(path, reps: int = 1) -> tuple[float, float]:
        """(host, total) milliseconds of the fastest of ``reps`` warm calls."""
        path(probe.x, probe.ids, probe.weights, out, norm_weight, eps)
        best = (math.inf, math.inf)
        for _ in range(reps):
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            path(probe.x, probe.ids, probe.weights, out, norm_weight, eps)
            returned = time.perf_counter()
            torch.cuda.synchronize(device)
            cost = ((returned - start) * 1e3, (time.perf_counter() - start) * 1e3)
            best = min(best, cost, key=lambda c: c[1])
        return best

    _, route_ms = timed(fused.route_major)
    probe.ref.copy_(out)
    pipelined = layer._dense_pipeline_armed
    costs, errors, results = {}, {}, {}
    for mode in (pipelined, not pipelined):
        layer.set_dense_pipeline(mode)
        costs[mode] = timed(layer.fused_dense_into)
        errors[mode] = probe.error(out)
        results[mode] = out.clone()
    passed = {mode: err <= _MAX_DENSE_ROW_ERROR for mode, err in errors.items()}
    exact = torch.equal(results[True].view(torch.int16), results[False].view(torch.int16))
    passed[True] = passed[True] and exact
    if passed[not pipelined] and not (passed[pipelined] and costs[pipelined][1] <= 1.1 * costs[not pipelined][1]):
        pipelined = not pipelined
    layer.set_dense_pipeline(pipelined)
    _State.pipelined = pipelined
    combine_text = _check_rows_combine(layer, probe, out, norm_weight, eps, results[pipelined])
    split_text = ""
    if pipelined and passed[pipelined]:
        try:
            strided = _strided_dequant_exact(fused)
        except Exception as exc:  # the capped-grid launch is refused: no split
            strided, split_text = False, f"; capped-grid dequant failed ({_short(exc)[:160]})"
        if strided:
            split_text = _choose_sm_split(layer, probe, out, timed)
        elif not split_text:
            split_text = "; capped-grid dequant differs, no SM split"
    prefetch_text = ""
    if passed[pipelined]:
        prefetch_text = _check_prefetch(layer, fused, probe, out, norm_weight, eps, results[pipelined])
    operands = [
        torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=device) for rows in (2 * INTERMEDIATE, HIDDEN)
    ]
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    for expert in range(fused.num_local_experts):
        fused.dequant(True, expert, operands[0])
        fused.dequant(False, expert, operands[1])
    torch.cuda.synchronize(device)
    dequant_us = (time.perf_counter() - start) * 1e6 / fused.num_local_experts
    text = (
        f"{_LARGE_BATCH_TOKENS}-token batch: dense {costs[True][1]:.1f} ms ({costs[True][0]:.1f} on the host) "
        f"overlapped{'' if exact else ' (not bit-exact)'}, {costs[False][1]:.1f} ({costs[False][0]:.1f}) sequential, "
        f"{'overlapped' if pipelined else 'sequential'} in use, host-planned {route_ms:.1f}, "
        f"dequant {dequant_us:.0f} us an expert, dense vs host-planned {errors[pipelined]:.1e}; "
        f"{combine_text}{split_text}{prefetch_text}"
    )
    return passed[pipelined], text


def _check_prefetch(layer, fused: FusedW4A16Experts, probe: _Probe, out, norm_weight, eps, want: torch.Tensor) -> str:
    """Keep the prefetched dense operands only if the dense loop gives the same bits from them; report its cost with them ready."""
    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts

    cls = MuseSpark1xFp4Experts
    if not cls._dense_prefetch:
        return ""
    device = fused.w13.device
    tokens = probe.x.shape[0]
    try:
        cls.alloc_dense_prefetch(fused)
        best = math.inf
        for _ in range(3):
            layer.prefetch_dense(tokens)
            if device.index not in cls._prefetch_pending:
                raise RuntimeError("the prefetch did not start")
            cls._join_prefetch(device)
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            layer.fused_dense_into(probe.x, probe.ids, probe.weights, out, norm_weight, eps)
            torch.cuda.synchronize(device)
            best = min(best, (time.perf_counter() - start) * 1e3)
        exact = torch.equal(out.view(torch.int16), want.view(torch.int16))
        # A call no prefetch precedes for this layer must not take the buffers: another layer owns them now.
        cls._prefetch_buffers[device.index][0].zero_()
        cls._prefetch_buffers[device.index][2].fill_(-1)
        split, cls._dense_sm_split = cls._dense_sm_split, 0  # ``want`` came from the loop without an SM split
        try:
            layer.fused_dense_into(probe.x, probe.ids, probe.weights, out, norm_weight, eps)
        finally:
            cls._dense_sm_split = split
        exact = exact and torch.equal(out.view(torch.int16), want.view(torch.int16))
    except Exception as exc:  # e.g. no memory for the buffers: expand in the loop, as before
        cls.release_dense_prefetch()
        return f"; prefetched operands off ({_short(exc)[:160]})"
    if not exact:
        cls.release_dense_prefetch()
        return "; prefetched operands differ, off"
    return f"; {best:.1f} ms with prefetched operands (exact)"


def _check_rows_combine(layer, probe: _Probe, out: torch.Tensor, norm_weight, eps, want: torch.Tensor) -> str:
    """Keep the row-map combine of the dense path only if it reproduces the buffered one bit for bit."""
    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts

    cls = MuseSpark1xFp4Experts
    if not cls._dense_rows_combine:  # it failed to run: the dense loop already fell back to the buffer
        return "row-map combine off (failed to run)"
    cls._dense_rows_combine = False
    layer.fused_dense_into(probe.x, probe.ids, probe.weights, out, norm_weight, eps)
    buffered = out.clone()
    cls._dense_rows_combine = True
    exact = torch.equal(buffered.view(torch.int16), want.view(torch.int16))
    if not exact:
        cls._dense_rows_combine = False
        logger.warning("Muse NVFP4 experts: row-map combine differs from the buffered one; keeping the buffer")
    return "row-map combine " + ("exact" if exact else "differs (buffered in use)")


def _choose_sm_split(layer, probe: _Probe, out: torch.Tensor, timed) -> str:
    """Time the overlapped dense loop with each SM split; keep the fastest that matches the reference."""
    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts

    cls = MuseSpark1xFp4Experts
    costs: dict[int, float] = {}
    notes = []
    for split in _SM_SPLITS:
        cls._dense_sm_split = split
        try:
            costs[split] = timed(layer.fused_dense_into, reps=3)[1]
            err = probe.error(out)
        except Exception as exc:  # e.g. the carve-out is refused: keep the splits that worked, try no larger one
            notes.append(f"{split} failed ({_short(exc)[:100]})")
            costs.pop(split, None)
            break
        if err > _MAX_DENSE_ROW_ERROR:
            notes.append(f"{split} off by {err:.1e}")
            costs.pop(split)
    best = 0
    if 0 in costs:
        for split, ms in costs.items():
            if ms <= _SM_SPLIT_MIN_GAIN * costs[0] and ms < costs.get(best, math.inf):
                best = split
    cls._dense_sm_split = best
    timing = ", ".join(f"{split} {ms:.2f}" for split, ms in costs.items())
    return (
        f"; SM split (ms by SMs left to the dequant, GEMMs on cuBLASLt with a carve-out): {timing}"
        f"{'; ' + ', '.join(notes) if notes else ''}; split {best} in use"
    )


def _short(exc: Exception) -> str:
    text = f"{type(exc).__name__}: {exc}"
    return text if len(text) <= 400 else f"{text[:200]} ... {text[-200:]}"


def _tp_agree(ok: bool) -> bool:
    """Whether every TP rank passed. An armed layer breaks a breakable prefill CUDA graph at batch sizes where
    a Marlin layer does not, and capture meets the ranks at every break, so a layer is armed on all ranks or
    on none."""
    from sglang.srt.runtime_context import get_parallel

    group = get_parallel().tp_group
    if group.world_size == 1:
        return ok
    flag = torch.tensor([int(ok)], dtype=torch.int32)
    torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group)
    return bool(flag.item())


def _pack_and_check(layer: MuseSpark1xFp4Experts) -> tuple[Optional[FusedW4A16Experts], str]:
    """Build the layer's experts in the kernel's layout and check every path; (experts or None, detail)."""
    device = layer.gate_up_proj.device
    e = layer.num_local_experts
    main = torch.cuda.current_stream(device)
    # The loader drops a layer's checkpoint tensors only after its post-load hook has returned, so the previous
    # layer's are still cached blocks here, larger than the packed copies: a copy carved out of one would pin the
    # rest of that block for good (224 MiB a layer). Hand the cache back first, so each copy gets a segment of
    # its own size.
    torch.cuda.empty_cache()
    # The packed copies are allocated before any temporary, on the current stream; the temporaries live on a
    # side stream, so none of them takes a cached block next to a resident tensor.
    w13 = torch.empty((e, 2 * INTERMEDIATE * HIDDEN * 9 // 16), dtype=torch.uint8, device=device)
    w2 = torch.empty((e, HIDDEN * INTERMEDIATE * 9 // 16), dtype=torch.uint8, device=device)
    gs13, gs2 = _global_scales(layer)
    norm = layer.post_expert_norm
    norm_weight = norm._get_effective_weight().detach().to(torch.bfloat16).contiguous()
    side = _State.side_streams.get(device.index)
    if side is None:
        side = _State.side_streams[device.index] = torch.cuda.Stream(device)
    fused = FusedW4A16Experts(
        w13=w13, w2=w2, gs13=gs13, gs2=gs2, local_expert_offset=layer.local_expert_offset
    )
    # After the constructor: it zero-fills the shared workspace and builds the dense scales on main.
    side.wait_stream(main)
    layer._fused = fused
    try:
        with torch.cuda.stream(side):
            pack_muse_spark_w4a16(
                layer.gate_up_proj.data, layer.gate_up_proj_weight_scale.data, w13, gate_up=True
            )
            pack_muse_spark_w4a16(layer.down_proj.data, layer.down_proj_weight_scale.data, w2, gate_up=False)
            ok, detail = _check(layer, fused, norm_weight, float(norm.eps))
            if ok and not _State.large_batch:
                ok, _State.large_batch = _check_large_batch(layer, fused, norm_weight, float(norm.eps))
                if not ok:
                    _State.broken = True  # the dense path is wrong at serving sizes: no layer may rely on it
                    detail = f"{detail}; {_State.large_batch}"
        side.synchronize()
    finally:
        main.wait_stream(side)
    return (fused if ok else None), detail


@torch.no_grad()
def arm_fused_w4a16(layer: MuseSpark1xFp4Experts) -> bool:
    """Repack the layer's experts for the fused kernel if it reproduces the checkpoint math on them.

    Called with the checkpoint's NVFP4 tensors in place, before any Marlin preparation, on every TP rank in
    the same layer order. On success (on all ranks) the tensors are replaced by the kernel's layout (same size)
    and the caller skips Marlin; otherwise nothing changes.
    """
    state = _State
    fused, detail = None, ""
    try:
        reason = "kernel unavailable" if state.broken else _ineligible(layer)
        if reason is None:
            fused, detail = _pack_and_check(layer)
            if fused is None:
                reason = f"self-check failed: {detail}"
    except Exception as exc:  # e.g. the kernel does not build on this toolchain; never skip the agreement
        state.broken = True
        fused, reason = None, f"self-check failed: {_short(exc)}"
    agreed = _tp_agree(fused is not None)  # every rank, every layer
    if fused is not None and not agreed:
        fused, reason = None, "another rank's check failed"
    if fused is None:
        layer._fused = None
        layer.set_dense_pipeline(False)
        torch.cuda.empty_cache()
        state.off += 1
        if not state.reason:
            state.reason = reason
            logger.warning("Muse NVFP4 experts: fused W4A16 kernel off for a layer (%s)", reason)
        return False
    layer.install_fused_w4a16(fused)
    state.armed += 1
    state.route_major += int(fused.route_major_ready)
    state.dense += int(fused.dense_ready)
    state.detail = state.detail or detail
    state.layers.add(fused)
    torch.cuda.empty_cache()  # the side stream's temporaries
    device = fused.w13.device
    state.memory = (torch.cuda.memory_allocated(device), torch.cuda.memory_reserved(device))
    return True
