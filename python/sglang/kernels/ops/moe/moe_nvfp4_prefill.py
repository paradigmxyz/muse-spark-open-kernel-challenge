"""NVFP4 MoE experts for long prefill batches on Hopper: grouped wgmma GEMMs (``moe/nvfp4_prefill_moe.cuh``).

A long prefill chunk routes hundreds of tokens to each local expert (compute bound). This path gathers each expert's
routes into row tiles, runs gate/up with SiLU and down as wgmma tiles in one persistent launch, then the post-expert
RMSNorm and the top-k sum. Its tile layout is written from the resident WGS layout by ``relayout`` into one buffer
shared by every layer (lossless); each call relayouts the next layer's experts on a side stream.

Derived from vjeux/okc-2026 (commit f35a41e, Apache-2.0), with changes by the Open Kernel Challenge team pegasus1134.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Dict, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

HIDDEN = 4096  # the MoE width and the expert intermediate size (compiled in)
TOP_K = 8
LOCAL_EXPERTS = 32
# Eager calls with at least this many tokens take this path: below it the per-layer relayout outweighs the saving.
PREFILL_MIN_TOKENS = 8192
_TILE_ROWS = 128  # weight rows per tile
_KSTAGES = 64  # 64-element k stages
_WBLK = 4608  # bytes per (tile, k stage): 4096 code bytes and 512 scale bytes
_MAX_PAD_ROWS = 256  # padding rows per expert, at most
_MIN_TILE_ROWS = 32
_TILE_SLACK = 64
_TILE_ORDER = 1  # tiles of the busiest experts first
_FINE_MIN_TOKENS = 2048  # from here remainder tiles round to 32 rows ("fine" plans)
# Rows reserved for the routed activations (gathered input, intermediate, expert output): twice this rank's average
# share of a 16K-token batch's routes plus the padding bound. A call that needs more allocates its own.
_RESERVED_ROWS = 2 * 16384 + LOCAL_EXPERTS * _MAX_PAD_ROWS

_weights: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
_rows: Dict[int, torch.Tensor] = {}
_ready: Dict[int, bool] = {}
# Per device: next layer's experts by this layer's w13 address, last layer registered, side stream, in-flight relayout.
_next: Dict[int, Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = {}
_last: Dict[int, torch.Tensor] = {}
_side: Dict[int, torch.cuda.Stream] = {}
_pending: Dict[int, Tuple[int, torch.cuda.Event]] = {}
_status: Dict[int, str] = {}


@cache_once
def _module() -> Module:
    # --use_fast_math: the device code these kernels were validated with (their SiLU / RMSNorm intrinsics).
    return load_jit(
        "moe_nvfp4_prefill",
        cuda_files=["moe/nvfp4_prefill_moe.cuh"],
        cuda_wrappers=[
            ("route_count", "nvfp4_prefill_moe_route_count"),
            ("gather_plan", "nvfp4_prefill_moe_gather_plan"),
            ("fused", "nvfp4_prefill_moe_fused"),
            ("combine", "nvfp4_prefill_moe_combine"),
        ],
        extra_cuda_cflags=["--use_fast_math"],
    )


@cache_once
def _relayout_module() -> Module:
    return load_jit(
        "moe_nvfp4_prefill_relayout",
        cuda_files=["moe/nvfp4_prefill_relayout.cuh"],
        cuda_wrappers=[("relayout", "muse_nvfp4_prefill_relayout_run")],
    )


def _index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.cuda.current_device()


def reserve_nvfp4_prefill_weights(device: torch.device) -> None:
    """Allocate the shared tile-layout buffer and the routed-row buffers (while loading weights, so the KV cache is
    sized after them and served batches allocate nothing large)."""
    index = _index(device)
    if index in _weights:
        return
    tiles13, tiles2 = 2 * HIDDEN // _TILE_ROWS, HIDDEN // _TILE_ROWS
    _weights[index] = (
        torch.empty((LOCAL_EXPERTS, tiles13, _KSTAGES, _WBLK), dtype=torch.uint8, device=device),
        torch.empty((LOCAL_EXPERTS, tiles2, _KSTAGES, _WBLK), dtype=torch.uint8, device=device),
    )
    _rows[index] = torch.empty((3, _RESERVED_ROWS, HIDDEN), dtype=torch.bfloat16, device=device)


def nvfp4_prefill_ready(device: torch.device) -> bool:
    """Whether the self-test passed on this device."""
    return _ready.get(_index(device), False)


def disable_nvfp4_prefill(device: torch.device, exc: Exception) -> None:
    """Turn the path off on this device after a failed call (moe_nvfp4_wgs then runs it on the sorted path)."""
    index = _index(device)
    _ready[index] = False
    _status[index] = f"off after a failed call ({exc!r})"
    logger.warning("moe_nvfp4_prefill disabled: %r", exc)


def nvfp4_prefill_status(device: torch.device) -> str:
    """On or off, with the self-test's errors or the failure, for the startup log."""
    return _status.get(_index(device), "not prepared")


def register_nvfp4_prefill_layer(w13: torch.Tensor, w2: torch.Tensor) -> None:
    """Record a MoE layer's experts, once per layer in model order (a call prefetches the next layer's)."""
    index = _index(w13.device)
    prev = _last.get(index)
    if prev is not None:
        _next.setdefault(index, {})[prev.data_ptr()] = (w13, w2)
    _last[index] = w13


def moe_nvfp4_prefill(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_global_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
    post_norm_weight: torch.Tensor,
    local_start: int,
    out: torch.Tensor,
) -> torch.Tensor:
    """``moe_nvfp4_wgs``'s output for an eager batch, from the grouped GEMMs: ``x`` [T, H] BF16 already through
    the pre-expert norm, ``topk_ids`` int32 / ``topk_weights`` FP32 [T, 8], ``w13`` / ``w2`` in the WGS layout
    (this rank's LOCAL_EXPERTS experts), ``out`` [T, H] BF16 receives this rank's partial sum."""
    dev = x.device
    index = _index(dev)
    mod = _module()
    tw13, tw2 = _weights[index]
    num_tokens = x.shape[0]
    main = torch.cuda.current_stream(dev)
    pending = _pending.pop(index, None)
    if pending is not None:
        main.wait_event(pending[1])  # the side stream's relayout into the shared buffer is complete
    if pending is None or pending[0] != w13.data_ptr():
        _relayout_module().relayout(w13, w2, tw13, tw2)
    max_tiles = num_tokens * TOP_K // _MIN_TILE_ROWS + _TILE_SLACK
    # One zeroed int32 workspace: the per-expert route counts, then the kernel's work and tile counters.
    ws = torch.zeros((LOCAL_EXPERTS + 1 + max_tiles,), dtype=torch.int32, device=dev)
    cnt, counter = ws[:LOCAL_EXPERTS], ws[LOCAL_EXPERTS:]
    lid = torch.empty((num_tokens, TOP_K), dtype=torch.int32, device=dev)
    pos = torch.empty((num_tokens, TOP_K), dtype=torch.int32, device=dev)
    mod.route_count(topk_ids, lid, pos, cnt, local_start, False)
    # Host sync: the local route count sizes the row buffers (eager calls only).
    num_routes = int(cnt.sum())
    if num_routes == 0:  # no local routes: this rank's partial sum is zero
        return out.zero_()
    rows = num_routes + LOCAL_EXPERTS * _MAX_PAD_ROWS
    reserved = _rows.get(index)
    if reserved is not None and rows <= reserved.shape[1]:
        xt, inter, y = reserved[0, :rows], reserved[1, :rows], reserved[2, :rows]
    else:  # more routes than the reserved rows hold (very uneven routing)
        xt, inter, y = (torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=dev) for _ in range(3))
    rrow = torch.empty((num_tokens, TOP_K), dtype=torch.int32, device=dev)
    offsets = torch.empty((LOCAL_EXPERTS,), dtype=torch.int32, device=dev)
    rows_per_expert = torch.empty((LOCAL_EXPERTS,), dtype=torch.int32, device=dev)
    tiles = torch.empty((max_tiles, 4), dtype=torch.int32, device=dev)
    ntiles = torch.empty((1,), dtype=torch.int32, device=dev)
    fine = num_tokens >= _FINE_MIN_TOKENS
    # x already went through the pre-expert norm, and post_norm_weight is the effective weight.
    mod.gather_plan(
        x, post_norm_weight, lid, pos, cnt, xt, rrow, offsets, rows_per_expert, tiles, ntiles,
        num_routes, _TILE_ORDER, fine, False, False,
    )
    mod.fused(
        tw13, tw2, w13_global_scale, w2_global_scale, xt, inter, y, tiles, ntiles, counter,
        num_tokens, num_routes, fine, 0, False,
    )
    mod.combine(y, rrow, lid, topk_weights, post_norm_weight, out, num_routes, False, False)
    nxt = _next.get(index, {}).get(w13.data_ptr())
    if nxt is not None:
        # Once this layer's kernels are done with the shared buffer, fill it with the next layer's experts.
        side = _side.get(index)
        if side is None:
            side = _side[index] = torch.cuda.Stream(device=dev)
        side.wait_stream(main)
        with torch.cuda.stream(side):
            _relayout_module().relayout(nxt[0], nxt[1], tw13, tw2)
        _pending[index] = (nxt[0].data_ptr(), side.record_event())
    return out


# Self-test route counts per local expert: the plan then holds every tile width, multi-tile and idle experts.
_SKEWED_COUNTS = (0, 1, 16, 31, 32, 33, 63, 64, 65, 100, 127, 128, 129, 150, 160, 161,
                  180, 192, 193, 230, 255, 256, 257, 300, 384, 448, 511, 512, 513, 640, 900, 1300)


def _uniform_ids(num_tokens: int, local_start: int, gen: torch.Generator, dev: torch.device) -> torch.Tensor:
    ids = torch.argsort(torch.rand((num_tokens, 256), device=dev, generator=gen), dim=1)[:, :TOP_K]
    return ids.to(torch.int32).contiguous()


def _skewed_ids(num_tokens: int, local_start: int, gen: torch.Generator, dev: torch.device) -> torch.Tensor:
    """8 distinct experts per token; local expert e gets exactly _SKEWED_COUNTS[e] routes."""
    ids = torch.full((num_tokens, TOP_K), -1, dtype=torch.int64, device=dev)
    fill = torch.zeros((num_tokens,), dtype=torch.int64, device=dev)
    for e, count in enumerate(_SKEWED_COUNTS):
        toks = torch.randperm(num_tokens, generator=gen, device=dev)
        toks = toks[fill[toks] < TOP_K][:count]
        ids[toks, fill[toks]] = local_start + e
        fill[toks] += 1
    others = torch.tensor(
        [e for e in range(256) if not local_start <= e < local_start + LOCAL_EXPERTS], device=dev
    )
    order = torch.argsort(torch.rand((num_tokens, others.numel()), device=dev, generator=gen), dim=1)
    cand = others[order[:, :TOP_K]]
    col = torch.arange(TOP_K, device=dev)[None, :] - fill[:, None]
    ids = torch.where(col >= 0, cand.gather(1, col.clamp(min=0)), ids)
    return ids.to(torch.int32).contiguous()


def _self_test(w13, w2, w13_global_scale, w2_global_scale, local_start, reference, routing, num_tokens) -> float:
    """The worst per-token relative error of this path against ``reference`` on one random batch."""
    dev = w13.device
    gen = torch.Generator(device=dev).manual_seed(0)
    x = torch.randn((num_tokens, HIDDEN), device=dev, generator=gen, dtype=torch.float32).to(torch.bfloat16)
    ids = routing(num_tokens, local_start, gen, dev)
    # Explicit dtypes: weight processing runs under the model's default dtype (BF16).
    tw = torch.rand((num_tokens, TOP_K), device=dev, generator=gen, dtype=torch.float32) + 0.05
    tw = (tw / tw.sum(dim=1, keepdim=True)).contiguous()
    norm_w = (1.0 + 0.2 * torch.randn((HIDDEN,), device=dev, generator=gen, dtype=torch.float32)).to(torch.bfloat16)
    want = reference(x, ids, tw, norm_w).float()
    got = moe_nvfp4_prefill(
        x, ids, tw, w13, w2, w13_global_scale, w2_global_scale, norm_w, local_start,
        torch.empty((num_tokens, HIDDEN), dtype=torch.bfloat16, device=dev),
    ).float()
    if not bool(torch.isfinite(got).all()):
        return float("inf")
    err = (got - want).norm(dim=1) / want.norm(dim=1).clamp_min(1e-6)
    return float(err.max())


# (routing, tokens): every tile width at the smallest size taken, and a full 16K prefill chunk.
_SELF_TESTS = ((_uniform_ids, 8192), (_skewed_ids, 8192), (_uniform_ids, 16384))


def prepare_nvfp4_prefill(
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_global_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
    local_start: int,
    reference,
    tolerance: float = 2e-2,
) -> bool:
    """Once per device: build the kernels, reserve the weight buffer and compare this path with ``reference``
    (moe_nvfp4_wgs) on uniform and skewed random batches. It turns on only if every token's relative error is
    within ``tolerance`` (the two differ by BF16 rounding, ~0.5%); any failure leaves it off and frees the buffer."""
    index = _index(w13.device)
    if index in _ready:
        return _ready[index]
    _ready[index] = False  # the reference must not take this path
    ok = False
    try:
        _module()
        _relayout_module()
        reserve_nvfp4_prefill_weights(w13.device)
        errs = [
            _self_test(w13, w2, w13_global_scale, w2_global_scale, local_start, reference, routing, num_tokens)
            for routing, num_tokens in _SELF_TESTS
        ]
        ok = all(math.isfinite(e) and e <= tolerance for e in errs)
        _status[index] = "%s (self-test worst per-token relative error %s)" % (
            "on" if ok else "off", ", ".join(f"{e:.2e}" for e in errs)
        )
        logger.info("moe_nvfp4_prefill %s", _status[index])
    except Exception as exc:  # noqa: BLE001 - any failure keeps the sorted moe_nvfp4_wgs path
        _status[index] = f"off ({exc!r})"
        logger.warning("moe_nvfp4_prefill disabled: %r", exc)
    if not ok:
        _weights.pop(index, None)
        _rows.pop(index, None)
    _ready[index] = ok
    torch.cuda.empty_cache()  # the self-test's temporaries, before the KV cache is sized
    return ok
