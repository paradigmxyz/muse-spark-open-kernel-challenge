"""Load-time gated fusions on the Muse Spark decode and verify paths.

Each removes launches that the decode and verify CUDA graphs replay in every
layer on every step, without changing a bit of the result:

* Fused KV store. An attention backend that exposes its paged K/V buffers
  (``get_fused_kv_write_buffers``) lets the QK-norm kernel write the cache rows,
  and for an FP8 cache the FP8 query, itself. This replaces the backend's casts
  of q, k and v and its cache scatter.
* Local expert ids. One gather maps global top-k ids to local experts, in place
  of the elementwise kernels of the ``torch.where`` formulation.
* Persistent Marlin locks. Each Marlin MoE layer keeps one lock workspace in
  place of a freshly zeroed one per call. The blocks of a Marlin slice take its
  lock in order and the last one resets it to zero (``barrier_release`` in
  marlin_template.h), so a call leaves every lock it used at zero.

At load, each is compared bit for bit with the operations it replaces, on this
device, and timed there in CUDA graphs. It is enabled only if it is identical
and faster, and any error disables it.
"""

from __future__ import annotations

import logging
import math
import statistics
from typing import Callable, Dict, List, Optional, Sequence

import torch
import triton
import triton.language as tl

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Token counts checked for the fused KV store: every decode and verify batch of
# up to 32 requests with 8 tokens each, plus one count in each larger tile range.
_KV_CHECK_TOKENS = tuple(
    sorted(set(range(1, 33)) | {8 * b for b in range(1, 65)} | {911, 2048, 7283})
)
_KV_TIMED_TOKENS = (8, 64, 256)
# Out-of-range values written into v, which the FP8 cast must turn into NaN
# (or round to 448) exactly as torch does.
_FP8_EDGE_VALUES = (448.0, 450.0, 464.0, 466.0, 480.0, 1.0e4, float("inf"))
_IDS_CHECK_TOKENS = (1, 7, 8, 56, 256, 1024, 8191)
_IDS_TIMED_TOKENS = (8, 256)
_LOCK_CHECK_TOKENS = (1, 8, 56, 256, 1024)
_LOCK_TIMED_TOKENS = (8, 256)
_IDS_BLOCK = 1024

# dtype -> whether the fused KV store matched the pool's writer for that cache.
_kv_store_ok: Dict[torch.dtype, bool] = {}
# Attention calls of decode and verify that took each path, and why the first
# call that kept the backend's store did so.
_kv_store_calls = {"fused": 0, "stock": 0}
_kv_store_reason: Optional[str] = None
# (kind, top_k, expert map) -> fused expert ids enabled.
_expert_ids_ok: Dict[tuple, bool] = {}
# id(layer) -> whether the layer uses the fused expert ids / persistent locks.
_ids_layers: Dict[int, bool] = {}
_lock_layers: Dict[int, bool] = {}
# Load-time timings by fusion, for the report.
_timings: Dict[str, str] = {}


@triton.jit(do_not_specialize=["num_ids"])
def _local_expert_ids_kernel(
    ids_ptr,
    map_ptr,
    out_ptr,
    num_ids,
    num_cols,
    stride_row,
    stride_col,
    num_experts,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < num_ids
    src = (offs // num_cols).to(tl.int64) * stride_row + (offs % num_cols) * stride_col
    ids = tl.load(ids_ptr + src, mask=mask, other=-1)
    routed = mask & (ids >= 0) & (ids < num_experts)
    local = tl.load(map_ptr + tl.where(routed, ids, 0), mask=routed, other=-1)
    tl.store(out_ptr + offs, local.to(tl.int32), mask=mask)


def map_local_expert_ids(
    topk_ids: torch.Tensor, expert_map: torch.Tensor
) -> torch.Tensor:
    """``expert_map[id]`` for each id in range and -1 for the rest, as int32.

    For the ids a router emits (below ``expert_map.numel()``) this equals
    ``torch.where(ids < 0, -1, expert_map[ids.clamp_min(0)])``. The result is a
    new contiguous tensor shaped like ``topk_ids``.
    """
    ids = topk_ids if topk_ids.dim() == 2 else topk_ids.reshape(-1, 1)
    out = torch.empty(topk_ids.shape, dtype=torch.int32, device=topk_ids.device)
    num_ids = ids.numel()
    if num_ids:
        _local_expert_ids_kernel[(triton.cdiv(num_ids, _IDS_BLOCK),)](
            ids,
            expert_map,
            out,
            num_ids,
            ids.shape[1],
            ids.stride(0),
            ids.stride(1),
            expert_map.numel(),
            BLOCK=_IDS_BLOCK,
            num_warps=4,
        )
    return out


# ---------------------------------------------------------------- measurement


def _graph_us(fns: Sequence[Callable[[], object]], inner: int = 20, rounds: int = 7):
    """Median microseconds per call of each fn, replayed in CUDA graphs.

    Each fn is captured ``inner`` times into its own graph, and the graphs
    replay in alternation, so clock and thermal drift reach every fn alike.
    """
    for fn in fns:  # Compile and warm up outside the capture.
        fn()
    torch.cuda.synchronize()
    graphs = []
    for fn in fns:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, capture_error_mode="thread_local"):
            for _ in range(inner):
                fn()
        graphs.append(graph)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples: List[List[float]] = [[] for _ in fns]
    for _ in range(rounds):
        for graph, times in zip(graphs, samples):
            graph.replay()
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            times.append(1000.0 * start.elapsed_time(end) / inner)
    del graphs
    return [statistics.median(times) for times in samples]


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Bitwise equality; for FP8 bytes, any two NaNs also count as equal."""
    if a.shape != b.shape or a.element_size() != b.element_size():
        return False
    if a.element_size() == 1:
        x, y = a.view(torch.uint8), b.view(torch.uint8)
        nan = ((x & 0x7F) == 0x7F) & ((y & 0x7F) == 0x7F)
        return bool(((x == y) | nan).all())
    width = {2: torch.int16, 4: torch.int32, 8: torch.int64}[a.element_size()]
    return torch.equal(a.view(width), b.view(width))


def _note(line: str, warn: bool = False) -> None:
    (logger.warning if warn else logger.info)(line)


def _fmt(pairs) -> str:
    return ", ".join(f"T={t} {a:.1f}->{b:.1f}" for t, a, b in pairs)


# ------------------------------------------------------------ fused KV store


def fused_kv_store_enabled() -> bool:
    return any(_kv_store_ok.values())


def fused_kv_store_rows(buffers, row_width: int, num_tokens: int):
    """2-D row views of an attention backend's K/V buffers, or None.

    ``buffers`` is what ``get_fused_kv_write_buffers`` returned. None keeps the
    store in the backend: the backend declined, the cache dtype was not
    verified at load, or the buffers do not have the layout the writer needs.
    """
    global _kv_store_reason
    reason = None
    if buffers is None:
        reason = "the attention backend keeps the store"
    else:
        k_cache, v_cache, cache_loc = buffers
        if not _kv_store_ok.get(k_cache.dtype, False):
            reason = f"{k_cache.dtype} cache not verified at load"
        elif not (
            k_cache.dim() >= 2
            and v_cache.shape == k_cache.shape
            and v_cache.dtype == k_cache.dtype
            and k_cache.is_contiguous()
            and v_cache.is_contiguous()
            and math.prod(k_cache.shape[1:]) == row_width
            and cache_loc.dim() == 1
            and cache_loc.shape[0] == num_tokens
            and cache_loc.dtype in (torch.int32, torch.int64)
        ):
            reason = "buffer layout"
    if reason is not None:
        _kv_store_calls["stock"] += 1
        _kv_store_reason = _kv_store_reason or reason
        return None
    _kv_store_calls["fused"] += 1
    return (
        k_cache.view(k_cache.shape[0], row_width),
        v_cache.view(v_cache.shape[0], row_width),
        cache_loc,
    )


def _rope_args(attn) -> tuple:
    return () if attn.rotary_emb is None else (attn.rotary_emb.cos_sin_cache,)


def _attention_inputs(attn, num_tokens: int):
    """A projection output from this layer's weights, and positions for it."""
    weight = attn.qkv_proj.weight
    device = weight.device
    width = attn.q_size + 2 * attn.kv_size
    if (
        weight.dim() == 2
        and weight.dtype == torch.bfloat16
        and weight.shape[0] >= width
        and weight.shape[1] == attn.hidden_size
    ):
        hidden = torch.randn(
            num_tokens, attn.hidden_size, dtype=torch.bfloat16, device=device
        )
        qkv = hidden @ weight.t()
        del hidden
    else:
        qkv = torch.randn(num_tokens, width, dtype=torch.bfloat16, device=device)
    # Values the FP8 cast must saturate or turn into NaN, in v only: k and q are
    # normed, so they cannot reach them.
    v = qkv[:, attn.q_size + attn.kv_size : width]
    edges = torch.tensor(_FP8_EDGE_VALUES, dtype=qkv.dtype, device=device)
    edges = torch.cat([edges, -edges])
    rows = torch.arange(edges.numel(), device=device) * 3 % num_tokens
    cols = torch.arange(edges.numel(), device=device) * 37 % attn.kv_size
    v[rows, cols] = edges
    positions = None
    if attn.rotary_emb is not None:
        max_pos = attn.rotary_emb.cos_sin_cache.shape[0]
        positions = torch.randint(0, max_pos, (num_tokens,), device=device)
    return qkv, positions


def _stock_kv_store(attn, qkv, positions, k_buffer, v_buffer, loc, dtype):
    """What the backend receives without the fusion: q, and k after the pool's
    cache write (MHATokenToKVPool.set_kv_buffer) and FA3's FP8 query cast."""
    from sglang.srt.mem_cache.memory_pool import _set_kv_buffer_impl

    op = attn._fused_qk_norm
    pos_args = () if positions is None else (positions,)
    q, k = op(qkv, *pos_args, *_rope_args(attn))
    heads, head_dim = attn.num_kv_heads, attn.head_dim
    v = qkv[:, attn.q_size + attn.kv_size : attn.q_size + 2 * attn.kv_size]
    cache_k, cache_v = k.view(-1, heads, head_dim), v.view(-1, heads, head_dim)
    if dtype != qkv.dtype:
        cache_k, cache_v = cache_k.to(dtype), cache_v.to(dtype)
    if k_buffer.dtype != dtype:
        cache_k, cache_v = cache_k.view(k_buffer.dtype), cache_v.view(k_buffer.dtype)
    _set_kv_buffer_impl(
        cache_k,
        cache_v,
        k_buffer,
        v_buffer,
        loc,
        row_dim=heads * head_dim,
        store_dtype=k_buffer.dtype,
        device_module=torch.cuda,
        size_limit=k_buffer.shape[0],
        v_row_dim=heads * head_dim,
    )
    if dtype == torch.float8_e4m3fn:
        q = q.to(dtype)
    return q, k


def _kv_store_case(attn, qkv, positions, dtype):
    """Buffers and both paths for one batch; returns (stock, fused, check)."""
    device = qkv.device
    num_tokens = qkv.shape[0]
    slots = 4 * num_tokens + 64
    # Distinct slots, with every fifth token padding (slot 0, never written).
    loc = torch.randperm(slots - 1, device=device)[:num_tokens] + 1
    loc[4::5] = 0
    loc = loc.to(torch.int64 if num_tokens % 2 else torch.int32)
    store_dtype = torch.uint8 if dtype == torch.float8_e4m3fn else dtype
    shape = (slots, attn.num_kv_heads, attn.head_dim)
    ref_k = torch.zeros(shape, dtype=store_dtype, device=device)
    ref_v, out_k, out_v = (torch.zeros_like(ref_k) for _ in range(3))
    kv_store = (
        out_k.view(dtype).view(slots, -1),
        out_v.view(dtype).view(slots, -1),
        loc,
    )
    pos_args = () if positions is None else (positions,)
    op = attn._fused_qk_norm

    def stock():
        return _stock_kv_store(attn, qkv, positions, ref_k, ref_v, loc, dtype)

    def fused():
        return op(
            qkv, *pos_args, *_rope_args(attn), kv_store=kv_store, saturate_fp8=False
        )

    def check() -> bool:
        q_ref, k_ref = stock()
        q, k = fused()
        # Slot 0 is the reserved padding slot, which no request reads.
        return (
            _same_bits(q, q_ref)
            and _same_bits(k, k_ref)
            and _same_bits(out_k[1:], ref_k[1:])
            and _same_bits(out_v[1:], ref_v[1:])
        )

    return stock, fused, check


def _check_fused_kv_store(layers) -> None:
    from sglang.kernels.fused_op import get_fused_op_backend

    if get_fused_op_backend() is not None:
        _note("Fused KV store off: a fused-op backend is forced.")
        return
    device = layers[0].qkv_proj.weight.device
    dtypes = [torch.bfloat16]
    if torch.cuda.get_device_capability(device) >= (8, 9):
        dtypes.append(torch.float8_e4m3fn)
    # The op depends on the head layout, eps and rope table, not on weights.
    groups = {}
    for attn in layers:
        rope = attn.rotary_emb
        key = (
            attn.num_heads,
            attn.num_kv_heads,
            attn.head_dim,
            attn.norm_eps,
            None if rope is None else rope.cos_sin_cache.data_ptr(),
        )
        groups.setdefault(key, attn)
    ok = {dtype: True for dtype in dtypes}
    cases = 0
    for attn in groups.values():
        qkv_all, pos_all = _attention_inputs(attn, max(_KV_CHECK_TOKENS))
        for num_tokens in _KV_CHECK_TOKENS:
            qkv = qkv_all[:num_tokens]
            positions = None if pos_all is None else pos_all[:num_tokens]
            for dtype in dtypes:
                if ok[dtype] and not _kv_store_case(attn, qkv, positions, dtype)[2]():
                    ok[dtype] = False
                    _note(
                        f"Fused KV store off for {dtype}: differs from the pool's "
                        f"writer at {num_tokens} tokens.",
                        warn=True,
                    )
                cases += 1
        del qkv_all, pos_all
    attn = next(iter(groups.values()))
    qkv_all, pos_all = _attention_inputs(attn, max(_KV_TIMED_TOKENS))
    for dtype in dtypes:
        if not ok[dtype]:
            continue
        pairs = []
        for num_tokens in _KV_TIMED_TOKENS:
            positions = None if pos_all is None else pos_all[:num_tokens]
            stock, fused, _ = _kv_store_case(
                attn, qkv_all[:num_tokens], positions, dtype
            )
            stock_us, fused_us = _graph_us([stock, fused])
            pairs.append((num_tokens, stock_us, fused_us))
        ok[dtype] = all(fused_us < stock_us for _, stock_us, fused_us in pairs)
        _timings[f"KV store {str(dtype)[6:]}"] = _fmt(pairs)
    _kv_store_ok.update(ok)
    _note(
        f"Fused KV store bit-exact checks: {cases} cases in {len(groups)} layer "
        "groups; enabled for "
        + (", ".join(str(d)[6:] for d, on in ok.items() if on) or "none")
        + "."
    )


def enable_fused_kv_store(attention_layers) -> None:
    """Check the fused KV store against the pool's writer and enable it if faster."""
    _kv_store_ok.clear()
    layers = [a for a in attention_layers if a._fused_qk_norm is not None]
    if not (
        layers
        and envs.SGLANG_ENABLE_MUSE_SPARK_FUSED_KV_STORE.get()
        and torch.cuda.is_available()
        and layers[0].qkv_proj.weight.is_cuda
    ):
        return
    try:
        with torch.no_grad():
            _check_fused_kv_store(layers)
    except Exception as e:
        _kv_store_ok.clear()
        logger.warning("Fused KV store check failed.", exc_info=True)
        _note(f"Fused KV store off: {type(e).__name__}: {str(e)[:200]}", warn=True)
    torch.cuda.empty_cache()


# --------------------------------------------------------- local expert ids


def _check_expert_ids(kind: str, expert_map, reference, top_k: int) -> bool:
    device = expert_map.device
    num_experts = expert_map.numel()
    for num_tokens in _IDS_CHECK_TOKENS:
        scores = torch.rand(num_tokens, num_experts, device=device)
        ids = scores.topk(min(top_k, num_experts), dim=1).indices
        ids[::3, 0] = -1  # Masked routes stay -1.
        for candidate in (ids, ids.to(torch.int32), ids.to(torch.int32).t()):
            if not torch.equal(
                map_local_expert_ids(candidate, expert_map), reference(candidate)
            ):
                _note(f"Fused expert ids off ({kind}): differ at {num_tokens}.")
                return False
    pairs = []
    for num_tokens in _IDS_TIMED_TOKENS:
        scores = torch.rand(num_tokens, num_experts, device=device)
        ids = scores.topk(min(top_k, num_experts), dim=1).indices.to(torch.int32)
        stock_us, fused_us = _graph_us(
            [lambda: reference(ids), lambda: map_local_expert_ids(ids, expert_map)]
        )
        pairs.append((num_tokens, stock_us, fused_us))
    _timings[f"expert ids {kind}"] = _fmt(pairs)
    return all(fused_us < stock_us for _, stock_us, fused_us in pairs)


def enable_fused_expert_ids(kind: str, layer, expert_map, reference) -> bool:
    """Whether ``map_local_expert_ids`` may replace ``reference`` on ``layer``.

    ``reference(topk_ids)`` is the layer's own mapping. The decision is made
    once per distinct map, on this device.
    """
    if not (
        envs.SGLANG_ENABLE_MUSE_SPARK_FUSED_EXPERT_IDS.get()
        and expert_map is not None
        and expert_map.is_cuda
        and expert_map.dtype == torch.int32
        and expert_map.dim() == 1
    ):
        return False
    key = (kind, layer.top_k, tuple(expert_map.tolist()))
    if key not in _expert_ids_ok:
        try:
            with torch.no_grad():
                _expert_ids_ok[key] = _check_expert_ids(
                    kind, expert_map, reference, layer.top_k
                )
        except Exception as e:
            logger.warning("Fused expert ids check failed.", exc_info=True)
            _note(f"Fused expert ids off ({kind}): {type(e).__name__}.", warn=True)
            _expert_ids_ok[key] = False
    _ids_layers[id(layer)] = _expert_ids_ok[key]
    return _expert_ids_ok[key]


# ---------------------------------------------------- persistent Marlin locks


def _check_marlin_locks(layer, locks: torch.Tensor, time_it: bool) -> bool:
    from sglang.srt.layers.muse_spark.nvfp4_marlin_dense import _random_routes

    def call(workspace, hidden, scores, ids):
        layer._marlin_locks = workspace
        return layer._marlin_expert_outputs(hidden, scores, ids)

    for num_tokens in _LOCK_CHECK_TOKENS:
        hidden, scores, ids = _random_routes(layer, num_tokens)
        ref, ref_ids = call(None, hidden, scores, ids)
        out, out_ids = call(locks, hidden, scores, ids)
        layer._marlin_locks = None
        # Checked before the next call, which would wait forever on a held lock.
        if bool(locks.any()):
            _note(f"Persistent Marlin locks off: held after {num_tokens}.", True)
            return False
        local = ref_ids >= 0
        if not (torch.equal(out_ids, ref_ids) and torch.equal(out[local], ref[local])):
            _note(f"Persistent Marlin locks off: differ at {num_tokens}.", True)
            return False
    if not time_it:
        return True
    from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace

    device = locks.device
    (memset_us,) = _graph_us([lambda: marlin_make_workspace(device, 4)])
    pairs = []
    for num_tokens in _LOCK_TIMED_TOKENS:
        hidden, scores, ids = _random_routes(layer, num_tokens)
        stock_us, persistent_us = _graph_us(
            [
                lambda: call(None, hidden, scores, ids),
                lambda: call(locks, hidden, scores, ids),
            ],
            inner=5,
        )
        layer._marlin_locks = None
        pairs.append((num_tokens, stock_us, persistent_us))
    if bool(locks.any()):
        _note("Persistent Marlin locks off: held after graph replays.", warn=True)
        return False
    _timings["Marlin lock memset"] = f"{memset_us:.1f}"
    _timings["Marlin experts"] = _fmt(pairs)
    # The persistent path launches a strict subset of the stock kernels; the
    # whole call is compared only to catch a regression beyond replay noise.
    return memset_us > 0 and all(p <= 1.01 * s for _, s, p in pairs)


def enable_persistent_marlin_locks(layer) -> None:
    """Give a Marlin MoE layer its own lock workspace if Marlin keeps it zeroed."""
    from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace

    layer._marlin_locks = None
    if not (
        envs.SGLANG_ENABLE_MUSE_SPARK_PERSISTENT_MARLIN_LOCKS.get()
        and layer.w13_weight.is_cuda
    ):
        return
    first = not _lock_layers
    _lock_layers[id(layer)] = False
    if not first and not any(_lock_layers.values()):
        return  # The first layer turned them off.
    try:
        with torch.no_grad():
            locks = marlin_make_workspace(layer.w13_weight.device, 4)
            if _check_marlin_locks(layer, locks, time_it=first):
                layer._marlin_locks = locks
                _lock_layers[id(layer)] = True
    except Exception as e:
        layer._marlin_locks = None
        logger.warning("Persistent Marlin locks check failed.", exc_info=True)
        _note(f"Persistent Marlin locks off: {type(e).__name__}.", warn=True)
    torch.cuda.empty_cache()


# ------------------------------------------------------------------ report


def fusion_report() -> List[str]:
    """A decision line for every rank, then the load-time measurements."""
    kv = ", ".join(str(d)[6:] for d, on in _kv_store_ok.items() if on) or "off"
    summary = (
        f"Muse decode fusions: fused KV store {kv} (attention calls fused "
        f"{_kv_store_calls['fused']}, stock {_kv_store_calls['stock']}"
        + (f"; first stock: {_kv_store_reason}" if _kv_store_reason else "")
        + f"); fused expert ids on {sum(_ids_layers.values())} of "
        f"{len(_ids_layers)} MoE layers; persistent Marlin locks on "
        f"{sum(_lock_layers.values())} of {len(_lock_layers)}."
    )
    lines = [summary]
    if _timings:
        lines.append(
            "Fusions at load, us per call in CUDA graphs, stock->fused: "
            + "; ".join(f"{name} {value}" for name, value in _timings.items())
            + "."
        )
    return lines
