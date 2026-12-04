"""Skinny dense projections for Muse Spark decode and verify (M <= 32 tokens).

Derived from the OKC 2026 kernel-track projection kernels of team adamleex
(okc-2026-muse-kernels, muse_bf16_proj.py, Apache-2.0), which build on
alygg77/okc-muse-spark-kernels (Apache-2.0), vjeux/okc-2026 (Apache-2.0, portions
Copyright vjeux) and NathenFernandes/muse-bf16-proj (MIT, Copyright (c) 2026
Nathen Fernandes). ``csrc/muse_spark/skinny_proj.cuh`` lists what was kept and
which kernel-track shortcuts were removed.

Routes ``x[M, K] @ w[N, K]^T`` for the BF16 attention qkv_gate and o projections
(the replicated pooler / unpooler already run TP-sharded in ``gemm_ag``) and the
FP32 router up to 8 tokens. FP32 accumulation, FP32 split-K partials, fixed reduction order. The
weights are read in place: nothing is repacked or copied.

``SGLANG_ENABLE_MUSE_SPARK_SKINNY_PROJ``: unset -> on for SM90 only, 1 -> on for
any SM80+ GPU (testing), 0 -> the stock paths. ``prepare_muse_spark`` runs once
after the weights load, before CUDA graph capture: it builds the JIT module,
checks every token count against FP64 and the stock call on the real weights
(plus one-hot rows, repeat calls and CUDA graph replay), times each token bucket
against the stock call, and routes only the buckets that pass and are faster.
Everything else keeps the stock path.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from sglang.kernels.jit.utils import cache_once, is_arch_support_pdl, load_jit
from sglang.srt.environ import envs

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

MAX_TOKENS = 32
ROUTER_MAX_TOKENS = 8

# (n, k) -> per 8-token tile count (1..4): (row_warps, k_warps, unroll, split_k).
# Every CTA has 4 warps; each warp streams 16 weight rows over its K range in
# 32 * unroll wide register stages. All fit 128 registers without spills on SM90.
_BF16_CONFIGS: Dict[Tuple[int, int], Tuple[Tuple[int, int, int, int], ...]] = {
    # qkv_gate [2304, 8192] per GPU: 72 row blocks x 4 K splits = 288 CTAs
    (2304, 8192): ((2, 2, 4, 4), (2, 2, 4, 4), (2, 2, 4, 4), (2, 2, 2, 4)),
    # o [8192, 1024] per GPU: 256 row blocks (M <= 16), 128 x 2 K splits above. Unroll 4 at
    # M <= 8: its two prefetched stages stay live across the PDL wait (unroll 8 spilled).
    (8192, 1024): ((2, 2, 4, 1), (2, 2, 4, 1), (4, 1, 2, 2), (4, 1, 2, 2)),
}
# FP32 router [256, 8192]: (rows_per_warp, warps, split_k); 16 row blocks x 8 splits.
_ROUTER_SHAPE = (256, 8192)
_ROUTER_CONFIG = (2, 8, 8)

# A bucket is routed only if it is at least this much faster than the stock call
# at both ends, timed back to back in a CUDA graph (which leaves out the PDL head
# start the routed kernels get behind the norm kernels in the real forward).
_MIN_SPEEDUP = 1.0

_routes: Dict[Tuple[int, int], frozenset] = {}
_router_routed = False
_workspaces: Dict[tuple, Tuple[torch.Tensor, torch.Tensor]] = {}


def _bf16_export(n: int, k: int, tiles: int) -> str:
    return f"bf16_n{n}_k{k}_t{tiles}"


@cache_once
def _module() -> Module:
    pdl = "true" if is_arch_support_pdl() else "false"
    wrappers = []
    for (n, k), configs in _BF16_CONFIGS.items():
        for tiles, (row_warps, k_warps, unroll, split_k) in enumerate(configs, 1):
            args = f"{tiles}, {row_warps}, {k_warps}, {unroll}, {split_k}, {k}, {pdl}"
            wrappers.append(
                (_bf16_export(n, k, tiles), f"sglang::MuseSparkSkinnyBf16<{args}>::run")
            )
    rows_per_warp, warps, split_k = _ROUTER_CONFIG
    args = f"{ROUTER_MAX_TOKENS}, {rows_per_warp}, {warps}, {split_k}, {_ROUTER_SHAPE[1]}, {pdl}"
    wrappers.append(("router_fp32", f"sglang::MuseSparkSkinnyFp32<{args}>::run"))
    return load_jit(
        "muse_spark_skinny_proj",
        pdl,
        cuda_files=["muse_spark/skinny_proj.cuh"],
        cuda_wrappers=wrappers,
    )


def _workspace(device: torch.device, n: int, k: int):
    """FP32 split-K partials and zeroed int32 counters; allocated before capture."""
    key = (device.index, n, k)
    ws = _workspaces.get(key)
    if ws is None:
        if (n, k) == _ROUTER_SHAPE:
            rows_per_warp, warps, split_k = _ROUTER_CONFIG
            partials = split_k * ROUTER_MAX_TOKENS * n
            counters = n // (rows_per_warp * warps)
        else:
            configs = _BF16_CONFIGS[(n, k)]
            partials = max(s * 8 * t for t, (_, _, _, s) in enumerate(configs, 1)) * n
            counters = n // min(16 * c[0] for c in configs)
        ws = (
            torch.empty(partials, dtype=torch.float32, device=device),
            torch.zeros(counters, dtype=torch.int32, device=device),
        )
        _workspaces[key] = ws
    return ws


def _aligned(t: torch.Tensor) -> bool:
    return t.is_contiguous() and t.data_ptr() % 16 == 0


def _run_bf16(x: torch.Tensor, w: torch.Tensor, tiles: int) -> torch.Tensor:
    n, k = w.shape
    partials, counters = _workspace(x.device, n, k)
    out = torch.empty((x.shape[0], n), dtype=torch.bfloat16, device=x.device)
    getattr(_module(), _bf16_export(n, k, tiles))(x, w, out, partials, counters)
    return out


def _run_router(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    partials, counters = _workspace(x.device, *_ROUTER_SHAPE)
    out = torch.empty((x.shape[0], w.shape[0]), dtype=torch.float32, device=x.device)
    _module().router_fp32(x, w, out, partials, counters)
    return out


def bf16_linear(x: torch.Tensor, w: torch.Tensor) -> Optional[torch.Tensor]:
    """``x @ w.T`` for a routed (shape, token count); None means: run the stock path."""
    if not _routes or x.dim() != 2 or w.dim() != 2:
        return None
    m, k = x.shape
    n = w.shape[0]
    tiles = (m + 7) // 8
    if not 1 <= m <= MAX_TOKENS or tiles not in _routes.get((n, k), ()):
        return None
    if (
        x.dtype != torch.bfloat16
        or w.dtype != torch.bfloat16
        or w.shape[1] != k
        or x.device != w.device
        or not _aligned(x)
        or not _aligned(w)
    ):
        return None
    return _run_bf16(x, w, tiles)


def router_fp32_linear(x: torch.Tensor, w: torch.Tensor) -> Optional[torch.Tensor]:
    """FP32 ``x @ w.T`` for the router up to 8 tokens; None means: run the stock path."""
    if not _router_routed or x.dim() != 2 or w.dim() != 2:
        return None
    if (
        tuple(w.shape) != _ROUTER_SHAPE
        or not 1 <= x.shape[0] <= ROUTER_MAX_TOKENS
        or x.shape[1] != w.shape[1]
        or x.dtype != torch.float32
        or w.dtype != torch.float32
        or x.device != w.device
        or not _aligned(x)
        or not _aligned(w)
    ):
        return None
    return _run_router(x, w)


_norm_ok = False  # rms_norm_rows is bitwise torch's F.rms_norm here (checked at load)


@cache_once
def _norm_module() -> Module:
    pdl = "true" if is_arch_support_pdl() else "false"
    wrapper = f"sglang::MuseRmsNormRows<4096, {pdl}>::run"
    return load_jit("muse_rms_norm_rows", pdl, cuda_files=["muse_spark/rms_norm_rows.cuh"], cuda_wrappers=[("run", wrapper)])


def rms_norm_rows(x: torch.Tensor, w: torch.Tensor, eps: float) -> Optional[torch.Tensor]:
    """F.rms_norm(x, (4096,), w, eps) for 1..64 BF16 rows; None: use torch."""
    if not (_norm_ok and w is not None and x.dim() == 2 and x.shape[1] == 4096 and 1 <= x.shape[0] <= 64):
        return None
    if not (x.dtype == w.dtype == torch.bfloat16 and _aligned(x) and _aligned(w)):
        return None
    out = torch.empty_like(x)
    _norm_module().run(x, w, out, eps)
    return out


@torch.no_grad()
def prepare_rms_norm_rows(w: torch.Tensor, eps: float) -> bool:
    global _norm_ok
    _norm_ok = w.dtype == torch.bfloat16 and tuple(w.shape) == (4096,) and enabled(w.device)
    try:
        gen = torch.Generator(device=w.device)
        gen.manual_seed(7)
        for m, c in ((8, 1.0), (1, 30.0), (13, 1e-3), (64, 1e3)) if _norm_ok else ():
            x = (torch.randn((m, 4096), generator=gen, device=w.device) * c).to(torch.bfloat16)
            _norm_ok = _norm_ok and torch.equal(rms_norm_rows(x, w, eps), F.rms_norm(x, (4096,), w, eps))
    except Exception as e:
        logger.warning("Muse pre-expert norm kernel failed, torch kept: %s", e)
        _norm_ok = False
    logger.info("Muse pre-expert norm kernel (bitwise torch rms_norm): %s", _norm_ok)
    return _norm_ok


def enabled(device: torch.device) -> bool:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    capability = torch.cuda.get_device_capability(device)
    env = envs.SGLANG_ENABLE_MUSE_SPARK_SKINNY_PROJ
    if env.is_set():
        return env.get() and capability >= (8, 0)
    return capability == (9, 0)


# --------------------------------------------------------------------------- checks


def _rel_err(out: torch.Tensor, ref: torch.Tensor) -> Tuple[float, float]:
    """Whole-output and worst-row relative L2 error against an FP64 reference."""
    diff = out.double() - ref
    whole = float(diff.norm() / ref.norm().clamp_min(1e-30))
    row_ref = ref.norm(dim=-1).clamp_min(float(ref.norm(dim=-1).mean()) * 0.1 + 1e-30)
    worst = float((diff.norm(dim=-1) / row_ref).max())
    return whole, worst


def _check(
    name: str,
    ours: Callable[[torch.Tensor], torch.Tensor],
    stock: Callable[[torch.Tensor], torch.Tensor],
    w: torch.Tensor,
    m: int,
    x_dtype: torch.dtype,
    gen: torch.Generator,
) -> Optional[str]:
    """None if ``ours`` matches the FP64 reference at least as well as the stock call."""
    k = w.shape[1]
    x = torch.randn((m, k), generator=gen, device=w.device, dtype=torch.float32)
    channels = torch.randperm(k, generator=gen, device=w.device)[: k // 100]
    x[:, channels] *= 30.0
    x = x.to(x_dtype)
    ref = x.double() @ w.double().t()
    out = ours(x)
    if tuple(out.shape) != (m, w.shape[0]) or out.dtype != stock(x).dtype:
        return f"{name} m={m}: bad output {tuple(out.shape)} {out.dtype}"
    if not torch.isfinite(out).all():
        return f"{name} m={m}: non-finite output"
    err, row = _rel_err(out, ref)
    stock_err, stock_row = _rel_err(stock(x), ref)
    if err > 1.25 * stock_err + 1e-6 or row > 2.0 * stock_row + 1e-6:
        return (
            f"{name} m={m}: error {err:.2e} (worst row {row:.2e}) vs stock "
            f"{stock_err:.2e} ({stock_row:.2e})"
        )
    for _ in range(2):
        if not torch.equal(ours(x), out):
            return f"{name} m={m}: repeat calls differ"
    # One-hot rows: each output row is a weight column, exact in any order.
    cols = (torch.arange(m, device=w.device) * 7919 + 13) % k
    onehot = torch.zeros((m, k), device=w.device, dtype=x_dtype)
    onehot[torch.arange(m, device=w.device), cols] = 1.0
    if not torch.equal(ours(onehot).float(), w[:, cols].t().float()):
        return f"{name} m={m}: one-hot rows are not exact"
    return None


def _graph_us(calls: Sequence[Callable[[], torch.Tensor]]) -> Tuple[float, torch.Tensor]:
    """Median time of one call, replayed in a CUDA graph; and the last call's output."""
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for call in calls:
            call()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, capture_error_mode="thread_local"):
        outs = [call() for call in calls]
    graph.replay()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(7):
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1e3 / len(calls))
    last = outs[-1].clone()
    del graph, outs
    return sorted(times)[len(times) // 2], last


def _decide(
    name: str,
    weights: List[torch.Tensor],
    ours_for: Callable[[int], Callable[[torch.Tensor, torch.Tensor], torch.Tensor]],
    stock: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    buckets: Sequence[Tuple[int, int]],
    x_dtype: torch.dtype,
) -> List[int]:
    """Indices of the token buckets (lo, hi) that pass every check and win on time."""
    w0 = weights[0]
    gen = torch.Generator(device=w0.device)
    gen.manual_seed(20261119)
    routed = []
    for index, (lo, hi) in enumerate(buckets):
        ours = ours_for(index)
        bad = None
        for m in range(lo, hi + 1):
            for w in (w0, weights[-1]):
                bad = _check(
                    name, lambda x: ours(x, w), lambda x: stock(x, w), w, m, x_dtype, gen
                )
                if bad:
                    break
            if bad:
                break
        timings = []
        for m in sorted({lo, hi}) if bad is None else ():
            x = torch.randn((m, w0.shape[1]), generator=gen, device=w0.device)
            x = x.to(x_dtype)
            t_ours, last = _graph_us([lambda w=w: ours(x, w) for w in weights])
            t_stock, _ = _graph_us([lambda w=w: stock(x, w) for w in weights])
            if not torch.equal(last, ours(x, weights[-1])):
                bad = f"{name} m={m}: CUDA graph replay differs from eager"
                break
            timings.append(f"m={m} {t_ours:.2f}/{t_stock:.2f}us")
            if t_ours * _MIN_SPEEDUP > t_stock:
                bad = f"{name} m={m}: not faster ({t_ours:.2f} vs stock {t_stock:.2f} us)"
                break
        if bad is None:
            routed.append(index)
            logger.info("Muse skinny proj: %s m=%d..%d ok (ours/stock %s)", name, lo, hi, ", ".join(timings))
        else:
            logger.info("Muse skinny proj: %s m=%d..%d stays stock: %s", name, lo, hi, bad)
    return routed


@torch.no_grad()
def prepare_muse_spark(
    groups: Dict[str, List[torch.Tensor]],
    router_weights: List[torch.Tensor],
    agree: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
) -> Dict[str, bool]:
    """Check, time and route; returns which named groups got at least one bucket.

    ``groups`` maps a name to the BF16 [N, K] weights (one per layer) of one
    projection; ``router_weights`` are the FP32 [256, 8192] router weights.
    ``agree`` min-reduces the int32 route flags over the TP group so that every
    rank takes the same routes (the router logits are replicated, so ranks must
    compute them identically); every enabled rank calls it exactly once.
    """
    global _router_routed
    from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl

    names = list(groups)
    result = {name: False for name in names + ["router"]}
    tensors = [w for ws in groups.values() for w in ws] + list(router_weights)
    if not tensors or not enabled(tensors[0].device):
        return result

    def stock_bf16(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return _bf16_gemm_dispatch_impl(x, w, None)

    tiles = MAX_TOKENS // 8
    buckets = [(8 * t - 7, 8 * t) for t in range(1, tiles + 1)]
    # flags[g * tiles + t - 1]: group g routes token bucket t; the last one: router.
    flags = torch.zeros(len(names) * tiles + 1, dtype=torch.int32, device="cpu")
    try:
        _module()
        for g, name in enumerate(names):
            weights = groups[name]
            key = tuple(weights[0].shape) if weights else None
            if (
                key not in _BF16_CONFIGS
                or weights[0].dtype != torch.bfloat16
                or not all(_aligned(w) and tuple(w.shape) == key for w in weights)
            ):
                continue
            _workspace(weights[0].device, *key)
            routed = _decide(
                f"{name}[{key[0]}x{key[1]}]",
                weights,
                lambda index: (lambda x, w, t=index + 1: _run_bf16(x, w, t)),
                stock_bf16,
                buckets,
                torch.bfloat16,
            )
            for index in routed:
                flags[g * tiles + index] = 1
        if router_weights and all(
            tuple(w.shape) == _ROUTER_SHAPE and w.dtype == torch.float32 and _aligned(w)
            for w in router_weights
        ):
            _workspace(router_weights[0].device, *_ROUTER_SHAPE)
            routed = _decide(
                "router[256x8192 fp32]",
                list(router_weights),
                lambda index: _run_router,
                F.linear,
                [(1, ROUTER_MAX_TOKENS)],
                torch.float32,
            )
            flags[-1] = 1 if routed else 0
        torch.cuda.synchronize()
    except Exception as e:
        logger.warning("Muse skinny proj: check failed, stock projections kept: %s", e)
        flags.zero_()
    if agree is not None:
        try:
            flags = agree(flags)
        except Exception as e:
            logger.warning("Muse skinny proj: route agreement failed, stock kept: %s", e)
            flags.zero_()
    _routes.clear()
    for g, name in enumerate(names):
        routed = frozenset(t for t in range(1, tiles + 1) if flags[g * tiles + t - 1])
        if routed and groups[name]:
            _routes[tuple(groups[name][0].shape)] = routed
            result[name] = True
    _router_routed = bool(flags[-1])
    result["router"] = _router_routed
    logger.info(
        "Muse skinny proj routes: %s, router %s",
        {key: sorted(t) for key, t in _routes.items()},
        _router_routed,
    )
    torch.cuda.empty_cache()
    return result
