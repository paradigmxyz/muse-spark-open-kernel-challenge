"""Muse Spark's gated attention for decode and speculative-verify steps on Hopper, one kernel per call (source:
``attention/muse_gated_attn_decode.cuh``).

Between the fused QKV-and-gate projection and the output projection, the kernel runs the QK RMSNorm (with RoPE on
sliding-window layers), stores the new tokens' K/V in the FP8 cache, attends over the paged cache (QK^T on FP8 MMAs
with the normalized query rounded to E4M3, as FA3's FP8 path does), and applies the output RMSNorm and the sigmoid
gate. Split-KV partials are merged in FP32 through a persistent workspace that the kernel zeroes after each call, so
calls are CUDA-graph capturable once the workspace exists.

Derived from vjeux/okc-2026 (commit f35a41e, Apache-2.0), with changes by the Open Kernel Challenge team pegasus1134.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Optional, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

HEAD_DIM = 64
Q_HEADS_PER_PAIR = 16  # query heads per KV-head pair, the kernel's unit of work
SUPPORTED_Q_LENS = (1, 8)
MAX_BATCH = 512
MAX_REQUEST_PAIRS = 4096  # batch * (num_kv_heads // 2)
TILE_KEYS = 64
# Split-KV workspace rows (batch * pairs * copies * q_len * 16) allocated on first use: 32 requests of 8 tokens on one
# KV pair with 8 copies. Larger calls grow it, outside CUDA-graph capture only.
WORKSPACE_ROWS = 1 << 15
LOG2E = 1.4426950408889634
COOP_BIT = 1  # mode bit 1: cooperative finalize
# The per-request grids run slightly below the CTA target, leaving headroom for the finalize tail.
PLAN_HEADROOM_NUM = 21
PLAN_HEADROOM_DEN = 22

# torch's extension builds compiled this kernel with these flags; keep the same device code. MUSE_ATTN_SPEC_LENGTH=0:
# the single-request kernels that read the length off the page table's width would always miss on SGLang's CUDA-graph
# page tables, which are as wide as the context.
_CUDA_FLAGS = [
    "-D__CUDA_NO_HALF_OPERATORS__",
    "-D__CUDA_NO_HALF_CONVERSIONS__",
    "-D__CUDA_NO_BFLOAT16_CONVERSIONS__",
    "-D__CUDA_NO_HALF2_OPERATORS__",
    "-lineinfo",
    "-DMUSE_ATTN_SPEC_LENGTH=0",
]

# Per-shape launch overrides measured on H200: (batch, q_len, sliding, kv pairs) -> plan fields.
_TUNED = {
    (32, 8, True, 1): dict(n_splits=4, nc=1, coop=1),
    (1, 1, False, 1): dict(nc=8, coop=1, n_splits=252),
}


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "muse_gated_attn_decode",
        cuda_files=["attention/muse_gated_attn_decode.cuh"],
        cuda_wrappers=[("run", "muse_attn_decode_run")],
        extra_cuda_cflags=_CUDA_FLAGS,
    )


@cache_once
def _is_sm90() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)


def supports_muse_gated_attn_decode(
    num_q_heads: int, num_kv_heads: int, head_dim: int, page_size: int
) -> bool:
    """Head layouts and pages the kernel covers (q_len and batch are checked per call)."""
    return (
        _is_sm90()
        and head_dim == HEAD_DIM
        and num_q_heads == 8 * num_kv_heads
        and num_kv_heads % 2 == 0
        and page_size > 0
        and (page_size & (page_size - 1)) == 0
    )


def call_supported(batch: int, q_len: int, num_kv_heads: int) -> bool:
    return (
        q_len in SUPPORTED_Q_LENS
        and 0 < batch <= MAX_BATCH
        and batch * (num_kv_heads // 2) <= MAX_REQUEST_PAIRS
    )


_WS: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_ONES: Dict[int, torch.Tensor] = {}
_NUM_SMS: Dict[int, int] = {}


def _device_index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.cuda.current_device()


def _workspace(rows: int, device: torch.device):
    """FP32 accumulators, row sums and counters, zero between calls (the last CTA of each request resets them)."""
    key = _device_index(device)
    ws = _WS.get(key)
    if ws is None or ws[1].numel() < rows:
        if ws is not None and torch.cuda.is_current_stream_capturing():
            return None
        n = max(rows, WORKSPACE_ROWS)
        ws = (
            torch.zeros(n * HEAD_DIM, dtype=torch.float32, device=device),
            torch.zeros(n, dtype=torch.float32, device=device),
            torch.zeros(n, dtype=torch.int32, device=device),
        )
        _WS[key] = ws
    return ws


def _ones(device: torch.device) -> torch.Tensor:
    key = _device_index(device)
    t = _ONES.get(key)
    if t is None:
        t = torch.ones(1, dtype=torch.float32, device=device)
        _ONES[key] = t
    return t


def _num_sms(device: torch.device) -> int:
    key = _device_index(device)
    n = _NUM_SMS.get(key)
    if n is None:
        n = torch.cuda.get_device_properties(key).multi_processor_count
        _NUM_SMS[key] = n
    return n


def _splits(tiles: int, quota: int) -> int:
    return max(1, min(tiles, quota))


def _copies(n: int, cap: int) -> int:
    return max(1, min(n, cap))


def _headroom(target: int) -> int:
    return (target * PLAN_HEADROOM_NUM) // PLAN_HEADROOM_DEN


def _plan(B: int, pairs: int, L: int, window: int, max_pages: int, P: int, sms: int) -> dict:
    """Launch plan: n_splits CTAs per (request, KV pair) or, flat, per KV pair over all requests; clusters of cs
    CTAs reduce through DSMEM (ncl clusters per request); nc workspace copies."""
    target = 2 * sms
    if not window and 1 < B <= MAX_BATCH:
        # Full layer, several requests: equal shares of all requests' keys, one CTA pass per SM pair.
        return dict(n_splits=max(1, target // pairs), flat=1, cs=0, ncl=1, nc=1)
    keys_max = min(window + L - 1, max_pages * P) if window else max_pages * P
    tiles = max(1, (keys_max + TILE_KEYS - 1) // TILE_KEYS)
    reqs = B * pairs
    if not window:
        # One long request: plain split-KV over 2 CTAs per SM (clusters slower here).
        if L == 8:
            n = _splits(tiles, _headroom(target) // reqs)
            return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=_copies(n, 8))
        n = _splits(tiles, target // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=_copies(n, 4), coop=0)
    if L == 1 and reqs < 24:
        # Few requests, sliding: plain split-KV with one tile per CTA and a single workspace copy.
        n = _splits(tiles, target // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1)
    if L == 8 and reqs < 16:
        # q_len 8, few requests: one tile per CTA and the cooperative finalize beat clusters.
        n = _splits(tiles, target // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1)
    if L == 8 and reqs >= 16:
        # q_len 8, many requests: about one CTA per SM, plus the cooperative finalize.
        n = _splits(tiles, (target if reqs >= 24 else sms) // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1)
    if reqs >= 24:
        # Many requests: clusters no longer fit one CTA per SM, so plain split-KV spreads evenly.
        n = _splits(tiles, target // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1)
    # Sliding window: one cluster per (request, KV pair), small enough that all clusters are resident at once.
    cs = 16
    limit = 2 * sms if L == 1 else sms
    if L == 8 and target == sms:
        limit = (sms * 15) // 16
    while cs > 4 and reqs * cs > limit:
        cs //= 2
    ncl = 1
    while cs * ncl > tiles and cs > 4:
        cs //= 2
    if cs * ncl > tiles or cs < 4:
        n = _splits(tiles, target // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=_copies(n, 4))
    return dict(n_splits=cs * ncl, flat=0, cs=cs, ncl=ncl, nc=_copies(ncl, 4))


def _launch_args(B: int, L: int, pairs: int, window: int, max_pages: int, P: int, sms: int):
    plan = _plan(B, pairs, L, window, max_pages, P, sms)
    tuned = _TUNED.get((B, L, bool(window), pairs))
    if tuned:
        plan = dict(plan, **tuned)
        if "n_splits" in tuned and "nc" not in tuned:
            plan["nc"] = 1 if plan["flat"] else _copies(plan["n_splits"], 4)
    n_splits, flat, cs, ncl, nc = plan["n_splits"], plan["flat"], plan["cs"], plan["ncl"], plan["nc"]
    # Cooperative finalize (whole grid resident; the launcher re-checks occupancy): for the long single-request
    # grids, whose last-CTA finalize would read and zero tens of KB from one SM.
    if flat:
        coop = int(plan.get("coop", int(L == 8 and n_splits * pairs <= 2 * sms)))
    else:
        coop = int(plan.get("coop", 0 if (cs > 1 or n_splits < 64) else int(n_splits * B * pairs <= 2 * sms)))
    if flat or cs <= 1:
        cs, ncl = 0, 1
    return n_splits, flat, cs, ncl, nc, coop << COOP_BIT


def muse_gated_attn_decode(
    qkv: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cache_loc: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    *,
    batch: int,
    q_len: int,
    num_q_heads: int,
    num_kv_heads: int,
    page_size: int,
    window: int,
    cos_sin_cache: Optional[torch.Tensor],
    softmax_scale: float,
    k_scale: Optional[torch.Tensor] = None,
    v_scale: Optional[torch.Tensor] = None,
    seq_offset: Optional[int] = None,
) -> Optional[torch.Tensor]:
    """One decode (q_len 1) or verify (q_len 8) step of gated attention; returns [batch * q_len, Hq * 64] BF16, or
    None when the workspace would have to grow inside CUDA-graph capture.

    qkv: [batch * q_len, >= (2 Hq + 2 Hkv) * 64] BF16 rows of q | k | v | gate.
    cache_seqlens: [>= batch] int32, each request's cached length after this step's tokens (FA3's cache_seqlens);
        seq_offset (default q_len) is subtracted to get the length before them.
    cache_loc: [batch * q_len] int64 cache rows of the new tokens, which the kernel writes.
    k_cache / v_cache: FP8 E4M3 caches, rows of Hkv * 64 bytes. page_table: [>= batch, max_pages] int32 page ids.
    window: keys a token attends, itself included (0 for full attention).
    cos_sin_cache: the layer's RoPE table, FP32 [positions, 64] (each position's 32 pair cosines, then sines), read
        at the new tokens' positions (the length before the step, plus j); None for no RoPE.
    softmax_scale: the logit scale on the normalized q.k (Muse's head_dim ** -0.5 * qk_scale_factor).
    k_scale / v_scale: per-tensor cache scales (stored = value / scale), 1 when None.
    """
    device = qkv.device
    pairs = num_kv_heads // 2
    sms = _num_sms(device)
    n_splits, flat, cs, ncl, nc, mode = _launch_args(
        batch, q_len, pairs, window, page_table.shape[1], page_size, sms
    )
    ws = _workspace(batch * pairs * nc * q_len * Q_HEADS_PER_PAIR, device)
    if ws is None:
        return None
    one = _ones(device)
    out = torch.empty((batch * q_len, num_q_heads * HEAD_DIM), dtype=torch.bfloat16, device=device)
    _jit_module().run(
        qkv,
        cache_seqlens,
        cache_loc,
        k_cache,
        v_cache,
        page_table,
        one if k_scale is None else k_scale,
        one if v_scale is None else v_scale,
        one if cos_sin_cache is None else cos_sin_cache,
        out,
        *ws,
        batch,
        q_len,
        num_q_heads,
        num_kv_heads,
        page_size,
        window,
        0 if cos_sin_cache is None else 1,
        n_splits,
        flat,
        nc,
        float(softmax_scale) * LOG2E,
        cs,
        ncl,
        mode,
        q_len if seq_offset is None else seq_offset,
    )
    return out
