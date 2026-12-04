"""Fused gated attention of Muse Spark decode and verify steps on SM90 (H100 / H200).

One launch per layer computes, for each request's block of ``q_len`` in {1, 8} new tokens,
``rmsnorm(softmax(q k^T * scale) v) * sigmoid(gate)`` over the request's paged FP8 KV cache plus
the block: the weightless q / k RMS norms, RoPE on rotary layers (from the module's cos/sin cache),
the block's K / V written to the cache in E4M3, attention, and the output norm and gate. q, k and
the attention output are rounded to BF16 where the unfused path rounds them (fused QK norm output,
FA3 output), so the cache holds the same bytes and the numerics stay at FA3's FP8 level. See
jit/csrc/muse_spark/attention_decode.cuh.

Adapted from vjeux's kernel for the Muse Spark Open Kernel Challenge (https://github.com/vjeux/okc-2026,
muse_attention_decode.py, Apache License 2.0).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Optional, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

HEAD_DIM = 64
Q_HEADS_PER_PAIR = 16
SUPPORTED_Q_LENS = (1, 8)
MAX_BATCH = 512
_TILE_KEYS = 64
_WORKSPACE_MIN_ROWS = 1 << 15
_LOG2E = 1.4426950408889634
_COOP_BIT = 1
_SPEC_BIT = 2
# The per-request grids run slightly below the CTA target, leaving headroom for the finalize tail.
_HEADROOM_NUM, _HEADROOM_DEN = 21, 22
# Per-shape launch overrides measured on H200 by the original author:
# (batch, q_len, sliding, kv pairs) -> plan fields.
_TUNED = {
    (32, 8, True, 1): dict(n_splits=4, nc=1, coop=1),
    (1, 1, False, 1): dict(nc=8, coop=1, n_splits=252),
}

_workspaces: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_constants: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
_num_sms: Dict[str, int] = {}


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "muse_attention_decode",
        cuda_files=["muse_spark/attention_decode.cuh"],
        cuda_wrappers=[("run", "MuseAttentionDecode::run")],
        extra_cuda_cflags=["-O3", "--expt-relaxed-constexpr"],
    )


def supported(
    num_q_heads: int, num_kv_heads: int, head_dim: int, q_len: int, page_size: int
) -> bool:
    return (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] == 9
        and head_dim == HEAD_DIM
        and num_q_heads == 8 * num_kv_heads
        and num_kv_heads % 2 == 0
        and q_len in SUPPORTED_Q_LENS
        and page_size > 0
        and (page_size & (page_size - 1)) == 0
    )


def _sms(device: torch.device) -> int:
    key = str(device)
    if key not in _num_sms:
        _num_sms[key] = torch.cuda.get_device_properties(device).multi_processor_count
    return _num_sms[key]


def warm_up(device: torch.device, max_batch: int = 32) -> None:
    """Build the kernel and allocate its buffers outside CUDA-graph capture."""
    _jit_module()
    _workspace(max_batch * 8 * 8 * Q_HEADS_PER_PAIR, device)
    _constants_for(device)
    _sms(device)


def _workspace(n_rows: int, device: torch.device):
    """FP32 accumulators that the kernel leaves zeroed after every call."""
    key = str(device)
    ws = _workspaces.get(key)
    if ws is None or ws[1].numel() < n_rows:
        assert not torch.cuda.is_current_stream_capturing(), "call warm_up() before graph capture"
        n = max(n_rows, _WORKSPACE_MIN_ROWS)
        ws = (
            torch.zeros(n * HEAD_DIM, dtype=torch.float32, device=device),
            torch.zeros(n, dtype=torch.float32, device=device),
            torch.zeros(n, dtype=torch.int32, device=device),
        )
        _workspaces[key] = ws
    return ws


def _constants_for(device: torch.device):
    """(unit KV scales [k, v], placeholder RoPE frequencies)."""
    key = str(device)
    c = _constants.get(key)
    if c is None:
        assert not torch.cuda.is_current_stream_capturing(), "call warm_up() before graph capture"
        c = (
            torch.ones(2, dtype=torch.float32, device=device),
            torch.zeros(HEAD_DIM // 2, dtype=torch.float32, device=device),
        )
        _constants[key] = c
    return c


def _plan(batch: int, pairs: int, q_len: int, window: int, max_pages: int, page_size: int, sms: int):
    """Launch plan: n_splits CTAs per (request, KV pair) or, flat, per KV pair over all requests;
    clusters of cs CTAs reduce through DSMEM (ncl clusters per request); nc workspace copies."""
    target = 2 * sms

    def splits(tiles, quota):
        return max(1, min(tiles, quota))

    def copies(n, cap):
        return max(1, min(n, cap))

    if not window and 1 < batch <= MAX_BATCH:
        return dict(n_splits=max(1, target // pairs), flat=1, cs=0, ncl=1, nc=1)
    keys_max = min(window + q_len - 1, max_pages * page_size) if window else max_pages * page_size
    tiles = max(1, (keys_max + _TILE_KEYS - 1) // _TILE_KEYS)
    reqs = batch * pairs
    if not window:
        if q_len == 8:
            n = splits(tiles, (target * _HEADROOM_NUM // _HEADROOM_DEN) // reqs)
            return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=copies(n, 8))
        n = splits(tiles, target // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=copies(n, 4), coop=0)
    if q_len == 1 and reqs < 24:
        return dict(n_splits=splits(tiles, target // reqs), flat=0, cs=0, ncl=1, nc=1)
    if q_len == 8 and reqs < 16:
        return dict(n_splits=splits(tiles, target // reqs), flat=0, cs=0, ncl=1, nc=1, coop=1)
    if q_len == 8:
        n = splits(tiles, (target if reqs >= 24 else sms) // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1)
    if reqs >= 24:
        return dict(n_splits=splits(tiles, target // reqs), flat=0, cs=0, ncl=1, nc=1)
    cs = 16
    limit = 2 * sms if q_len == 1 else sms
    while cs > 4 and reqs * cs > limit:
        cs //= 2
    ncl = 1
    while cs * ncl > tiles and cs > 4:
        cs //= 2
    if cs * ncl > tiles or cs < 4:
        n = splits(tiles, target // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=copies(n, 4))
    return dict(n_splits=cs * ncl, flat=0, cs=cs, ncl=ncl, nc=copies(ncl, 4))


def muse_attention_decode(
    qkv: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cache_loc: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    q_len: int,
    page_size: int,
    window: int,
    softmax_scale: float,
    cos_sin_cache: Optional[torch.Tensor],
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Gated attention output ``[batch * q_len, num_q_heads * 64]`` (BF16) of the blocks in ``qkv``
    (``[batch * q_len, (2 num_q_heads + 2 num_kv_heads) * 64]``: q | k | v | gate).

    ``cache_seqlens`` (int32 ``[batch]``) counts each request's keys including its block,
    ``page_table`` (int32 ``[batch, max_pages]``) maps positions to cache pages, ``cache_loc``
    (int64 ``[batch * q_len]``) is where the block's K / V go, and ``window`` (keys, 0 = full
    attention) bounds sliding layers. ``cos_sin_cache`` (fp32 ``[max_pos, 64]``, cos | sin) is
    given on rotary layers and None on the others.
    """
    batch = page_table.shape[0]
    device = qkv.device
    pairs = num_kv_heads // 2
    sms = _sms(device)
    plan = _plan(batch, pairs, q_len, window, page_table.shape[1], page_size, sms)
    tuned = _TUNED.get((batch, q_len, bool(window), pairs))
    if tuned:
        plan = dict(plan, **tuned)
        if "nc" not in tuned:
            plan["nc"] = 1 if plan["flat"] else max(1, min(plan["n_splits"], 4))
    n_splits, flat, cs, ncl, nc = (plan[k] for k in ("n_splits", "flat", "cs", "ncl", "nc"))
    if flat:
        coop = int(plan.get("coop", int(q_len == 8 and n_splits * pairs <= 2 * sms)))
    else:
        coop = int(plan.get("coop", 0 if (cs > 1 or n_splits < 64) else int(n_splits * batch * pairs <= 2 * sms)))
    if flat or cs <= 1:
        cs, ncl = 0, 1
    # The speculative-length build guesses a page table exactly as wide as one request's keys.
    spec_ok = int(batch == 1 and not torch.cuda.is_current_stream_capturing())
    mode = (coop << _COOP_BIT) | (spec_ok << _SPEC_BIT)
    ws_acc, ws_l, ws_cnt = _workspace(batch * pairs * nc * q_len * Q_HEADS_PER_PAIR, device)
    scales, inv_freq = _constants_for(device)
    if out is None:
        out = torch.empty((qkv.shape[0], num_q_heads * HEAD_DIM), dtype=torch.bfloat16, device=device)
    use_cos_sin = cos_sin_cache is not None
    _jit_module().run(
        qkv,
        cache_seqlens,
        cache_loc,
        k_cache,
        v_cache,
        page_table,
        scales[0:1],
        scales[1:2],
        inv_freq,
        cos_sin_cache if use_cos_sin else inv_freq,
        out,
        ws_acc,
        ws_l,
        ws_cnt,
        batch,
        q_len,
        num_q_heads,
        num_kv_heads,
        page_size,
        window,
        int(use_cos_sin),
        n_splits,
        flat,
        nc,
        softmax_scale * _LOG2E,
        cs,
        ncl,
        mode,
        int(use_cos_sin),
        q_len,
    )
    return out
