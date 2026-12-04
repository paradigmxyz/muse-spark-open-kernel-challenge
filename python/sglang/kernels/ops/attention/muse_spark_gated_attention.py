# Adapted from alygg77/okc-muse-spark-kernels (https://github.com/alygg77/okc-muse-spark-kernels, Apache-2.0),
# itself built on vjeux/okc-2026 (Apache-2.0); upstream notices kept below. Modifications by zientesit.
# Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e), licensed under the Apache License 2.0.
# Submitted by alygg77 under the Apache License 2.0 with this notice retained.
"""Fused gated decode / verify attention for Muse Spark on Hopper (one launch per layer).

Replaces, for a decode step (q_len 1) or a speculative verify block (q_len 8):
FusedQKNorm (+ interleaved RoPE) -> FP8 KV-cache store -> FP8 query cast ->
flash_attn_with_kvcache (FA3) -> rms_norm * sigmoid(gate), following that chain's
roundings: q and k normed in fp32, rounded to bf16, rotated with the stock
cos_sin_cache, rounded to bf16, then cast to E4M3 like v (torch's cast); FP32
softmax and accumulation; the attention output rounded to bf16 before the
norm-gate, whose rsqrt and sigmoid are the stock JIT kernel's.

The launch plan (splits per request, flat grid for several long requests,
workspace copies, cooperative finalize) depends on shapes only, so a call is
CUDA-graph capturable. The kernel resets its persistent workspace itself.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Dict, Optional, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

HEAD_DIM = 64
SUPPORTED_Q_LENS = (1, 8)
MAX_BATCH = 512
_TILE_KEYS = 64
_LOG2E = 1.4426950408889634
# Workspace rows of 64 FP32 (a row is one (request, kv pair, copy, token, head));
# the kernel also needs at least this many int32 counter slots.
_WORKSPACE_ROWS = 1 << 15


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "muse_spark_gated_attention",
        cuda_files=["muse_spark/gated_attention.cuh"],
        cuda_wrappers=[("run", "MuseSparkGatedAttention::run")],
    )


_workspaces: Dict[torch.device, Tuple[torch.Tensor, ...]] = {}
_no_rope_tables: Dict[torch.device, torch.Tensor] = {}
_kv_scales: Dict[torch.device, torch.Tensor] = {}
_num_sms: Dict[torch.device, int] = {}
_plans: Dict[tuple, Tuple[int, int, int, int]] = {}


def prepare(device: torch.device) -> None:
    """Allocate the persistent buffers on `device`. Must run outside CUDA graph
    capture (the buffers are long-lived and filled from the host)."""
    if device not in _workspaces:
        _workspaces[device] = (
            torch.zeros(_WORKSPACE_ROWS * HEAD_DIM, dtype=torch.float32, device=device),
            torch.zeros(_WORKSPACE_ROWS, dtype=torch.float32, device=device),
            torch.zeros(_WORKSPACE_ROWS, dtype=torch.int32, device=device),
        )
        _no_rope_tables[device] = torch.zeros(1, HEAD_DIM, dtype=torch.float32, device=device)
        _kv_scales[device] = torch.ones(2, dtype=torch.float32, device=device)
        _num_sms[device] = torch.cuda.get_device_properties(device).multi_processor_count


def is_prepared(device: torch.device) -> bool:
    return device in _workspaces


def _plan(batch: int, pairs: int, q_len: int, window: int, max_pages: int, page_size: int, sms: int):
    """(n_splits, flat, workspace copies, cooperative finalize) for one call shape.

    Tuned on H200 (132 SMs) for the Muse Spark Open TP8 shapes: ~two CTAs per SM.
    Full-attention layers with several requests run the flat kernel (all requests'
    keys cut into equal CTA shares); one request or a sliding window run split-KV.
    """
    key = (batch, pairs, q_len, window, max_pages, page_size, sms)
    plan = _plans.get(key)
    if plan is not None:
        return plan
    target = 2 * sms
    headroom = target * 21 // 22  # one-request grids stay slightly below the CTA target
    if not window and batch > 1:
        n = max(1, target // pairs)
        plan = (n, 1, 1, int(q_len == 8 and n * pairs <= target))
    else:
        keys_max = min(window + q_len - 1, max_pages * page_size) if window else max_pages * page_size
        tiles = max(1, -(-keys_max // _TILE_KEYS))
        reqs = batch * pairs

        def splits(quota: int) -> int:
            return max(1, min(tiles, quota))

        if not window:  # one long request
            if q_len == 8:
                n = splits(headroom // reqs)
                nc, coop = max(1, min(n, 8)), None
            elif pairs == 1:
                n, nc, coop = headroom, 8, 1
            else:
                n = splits(target // reqs)
                nc, coop = max(1, min(n, 4)), 0
        elif q_len == 8:
            if batch == 32 and pairs == 1:
                n = 4
            elif reqs < 16:
                n = splits(target // reqs)
            else:
                n = splits((target if reqs >= 24 else sms) // reqs)
            nc, coop = 1, 1
        else:
            n, nc, coop = splits(target // reqs), 1, None
        if coop is None:
            coop = 0 if n < 64 else int(n * reqs <= target)
        plan = (n, 0, nc, coop)
    _plans[key] = plan
    return plan


def muse_spark_gated_attention(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cache_loc: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    *,
    q_len: int,
    num_q_heads: int,
    num_kv_heads: int,
    page_size: int,
    window: int,
    cos_sin_cache: Optional[torch.Tensor],
    softmax_scale: float,
) -> torch.Tensor:
    """rmsnorm(softmax(q k^T * softmax_scale) v) * sigmoid(gate) for a decode / verify step.

    qkv: [B * q_len, (2 Hq + 2 Hkv) * 64] bf16, per token q | k | v | gate (q and k
    pre-norm, no RoPE). positions: [B * q_len] int64. cache_seqlens: [B] int32, the
    cached tokens including this block (FA3's cache_seqlens). cache_loc: [B * q_len]
    int64 cache rows of the new tokens, written here (FP8). k_cache / v_cache:
    [rows, Hkv * 64] uint8 views of the E4M3 cache (unit scales). page_table: [B, W]
    int32. window: keys a query sees on a sliding layer (0 = all). cos_sin_cache: the
    layer's RotaryEmbedding table, fp32 [positions, 64] (cos | sin), or None without
    RoPE. Returns [B * q_len, Hq * 64] bf16.
    """
    device = qkv.device
    batch = cache_seqlens.shape[0]
    n_splits, flat, nc, coop = _plan(
        batch, num_kv_heads // 2, q_len, window, page_table.shape[1], page_size, _num_sms[device]
    )
    ws_acc, ws_l, ws_cnt = _workspaces[device]
    out = qkv.new_empty((qkv.shape[0], num_q_heads * HEAD_DIM))
    _jit_module().run(
        qkv,
        positions,
        cache_seqlens,
        cache_loc,
        k_cache,
        v_cache,
        page_table,
        _kv_scales[device],
        cos_sin_cache if cos_sin_cache is not None else _no_rope_tables[device],
        out,
        ws_acc,
        ws_l,
        ws_cnt,
        q_len,
        num_q_heads,
        num_kv_heads,
        page_size,
        window,
        int(cos_sin_cache is not None),
        n_splits,
        flat,
        nc,
        coop,
        softmax_scale * _LOG2E,
        torch.cuda.current_stream(device).cuda_stream,
    )
    return out


def workspace_rows_needed(batch: int, num_kv_heads: int, q_len: int, window: int, max_pages: int, page_size: int, device) -> int:
    nc = _plan(batch, num_kv_heads // 2, q_len, window, max_pages, page_size, _num_sms[device])[2]
    return batch * (num_kv_heads // 2) * nc * q_len * 16


def workspace_rows() -> int:
    return _WORKSPACE_ROWS


# ---------------------------------------------------------------------------------------------
# Load-time self-check: the fused kernel against an FP32 reference of the stock chain, on
# synthetic caches laid out as the FA3 backend serves them (page size 1), covering every launch
# mode the plan picks. Bounds follow the attention kernel-track judge: relative L2 within
# 2.5 x the reference's own error with E4M3 queries + 1.5%, in [3%, 15%]; rows within 5x.
# ---------------------------------------------------------------------------------------------


def _rms(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def _bf16(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).float()


def _stock_qk(x: torch.Tensor, positions: torch.Tensor, cos_sin: Optional[torch.Tensor]) -> torch.Tensor:
    """FusedQKNorm on [T, H, 64] rows: fp32 RMS norm rounded to bf16, then interleaved RoPE
    with the cos | sin table row of each position, rounded to bf16."""
    x = _bf16(_rms(x))
    if cos_sin is None:
        return x
    rows = cos_sin[positions.long()]
    cos, sin = rows[:, None, : HEAD_DIM // 2], rows[:, None, HEAD_DIM // 2 :]
    even, odd = x[..., 0::2], x[..., 1::2]
    return _bf16(torch.stack([even * cos - odd * sin, even * sin + odd * cos], -1).flatten(-2))


def _rope_table(theta: float, rows: int, device: torch.device) -> torch.Tensor:
    """cos | sin rows as the stock RotaryEmbedding builds its cos_sin_cache."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float, device=device) / HEAD_DIM))
    freqs = torch.einsum("i,j -> ij", torch.arange(rows, dtype=torch.float, device=device), inv_freq)
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1)


def _reference(qkv, positions, cache_seqlens, page_table, k_cache, v_cache, new_k, new_v, *, q_len, hq, hkv,
               window, cos_sin, scale, fp8_query):
    t = qkv.shape[0]
    d = HEAD_DIM
    q, _, _, gate = qkv.float().split([hq * d, hkv * d, hkv * d, hq * d], -1)
    q = _stock_qk(q.reshape(t, hq, d), positions, cos_sin)
    if fp8_query:
        q = q.to(torch.float8_e4m3fn).float()
    kc = k_cache.view(torch.float8_e4m3fn).view(-1, hkv, d)
    vc = v_cache.view(torch.float8_e4m3fn).view(-1, hkv, d)
    out = torch.empty(t, hq, d, device=qkv.device)
    group = hq // hkv
    for b in range(cache_seqlens.shape[0]):
        seq = int(cache_seqlens[b]) - q_len
        rows = page_table[b, :seq].long()
        keys = torch.cat([kc[rows].float(), new_k[b * q_len:(b + 1) * q_len].float()])
        vals = torch.cat([vc[rows].float(), new_v[b * q_len:(b + 1) * q_len].float()])
        for j in range(q_len):
            p = seq + j
            lo = max(0, p - window + 1) if window else 0
            qj = q[b * q_len + j].view(hkv, group, d)
            att = torch.einsum("kgd,tkd->kgt", qj, keys[lo:p + 1]) * scale
            out[b * q_len + j] = torch.einsum("kgt,tkd->kgd", att.softmax(-1), vals[lo:p + 1]).reshape(hq, d)
    # FA3 returns bf16; the stock norm-gate normalizes that row and applies the gate
    out = _rms(_bf16(out)) * torch.sigmoid(gate.view(t, hq, d))
    return out.reshape(t, hq * d)


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm() / b.float().norm().clamp(min=1e-12))


def _row_err(a: torch.Tensor, b: torch.Tensor) -> float:
    """Worst token row's relative L2 error, against a floor of a tenth of the mean row norm."""
    a = a.float()
    b = b.float()
    ref = b.norm(dim=-1)
    floor = (0.1 * ref.mean()).clamp(min=1e-12)
    return float(((a - b).norm(dim=-1) / torch.maximum(ref, floor)).max())


def _check_case(device, gen, *, batch, q_len, ctx, window, cos_sin, width, hq=16, hkv=2):
    d = HEAD_DIM
    scale = d ** -0.5 * 5.4730064863875
    lens = torch.randint(int(ctx * 0.9), ctx + 1, (batch,), generator=gen, device=device)
    seq_lens = lens.long()
    total = int((seq_lens + q_len).sum()) + 1  # slot 0 stays unused, as SGLang reserves it
    perm = torch.randperm(total - 1, generator=gen, device=device).to(torch.int32) + 1
    page_table = torch.zeros(batch, width, dtype=torch.int32, device=device)
    offsets = torch.cumsum(seq_lens + q_len, 0) - (seq_lens + q_len)
    for b in range(batch):
        n = int(seq_lens[b]) + q_len
        page_table[b, :n] = perm[int(offsets[b]):int(offsets[b]) + n]
    # Keys share a direction per head (attention spreads but is not uniform); values N(0, 1).
    u = torch.randn(hkv, d, generator=gen, device=device)
    u = u * torch.rsqrt(u.pow(2).mean(-1, keepdim=True))
    keys = 0.6 * u + 0.8 * torch.randn(total, hkv, d, generator=gen, device=device)
    k_cache = keys.to(torch.float8_e4m3fn).view(torch.uint8).view(total, hkv * d)
    v_cache = torch.randn(total, hkv, d, generator=gen, device=device).to(torch.float8_e4m3fn)
    v_cache = v_cache.view(torch.uint8).view(total, hkv * d)
    qkv = torch.randn(batch * q_len, (2 * hq + 2 * hkv) * d, generator=gen, device=device)
    qkv[:, : hq * d] *= 2
    if window:
        # One query per kv head at each block's first token, so the keys planted below
        # dominate every query head of their group.
        first = qkv[::q_len, : hq * d].view(batch, hkv, hq // hkv, d)
        first.copy_(first[:, :, :1].expand_as(first).clone())
    qkv = qkv.to(torch.bfloat16)
    positions = (seq_lens[:, None] + torch.arange(q_len, device=device)).reshape(-1)
    if window:
        # The block's first query (normed, rotated) as a key: kv head 0 at the oldest key of
        # its window, kv head 1 just outside it, so a window edge off by one shows up.
        q0 = _stock_qk(qkv[::q_len, : hq * d].float().view(batch, hq, d)[:, :: hq // hkv], seq_lens, cos_sin)
        planted = q0.to(torch.float8_e4m3fn).view(torch.uint8).view(batch, hkv * d)
        for b in range(batch):
            seq = int(seq_lens[b])
            if seq - window + 1 >= 0:
                k_cache[int(page_table[b, seq - window + 1]), :d] = planted[b, :d]
            if seq - window >= 0:
                k_cache[int(page_table[b, seq - window]), d:] = planted[b, d:]
    cache_seqlens = (seq_lens + q_len).to(torch.int32)
    cache_loc = torch.gather(page_table.long(), 1, positions.view(batch, q_len)).reshape(-1)
    k_before, v_before = k_cache.clone(), v_cache.clone()

    out = muse_spark_gated_attention(
        qkv, positions, cache_seqlens, cache_loc, k_cache, v_cache, page_table,
        q_len=q_len, num_q_heads=hq, num_kv_heads=hkv, page_size=1, window=window,
        cos_sin_cache=cos_sin, softmax_scale=scale,
    )
    torch.cuda.synchronize(device)

    # New cache entries: the stock bf16 key / value rows cast to E4M3; nothing else written.
    k_ref = _stock_qk(qkv[:, hq * d:(hq + hkv) * d].float().view(-1, hkv, d), positions, cos_sin)
    v_ref = qkv[:, (hq + hkv) * d:(hq + 2 * hkv) * d].float().view(-1, hkv, d)
    new_k = k_cache[cache_loc].view(torch.float8_e4m3fn).view(-1, hkv, d)
    new_v = v_cache[cache_loc].view(torch.float8_e4m3fn).view(-1, hkv, d)
    # Share of new cache bytes that differ from the stock chain's; only last-ulp fp32 effects
    # (rsqrt, fused multiply-adds) may flip a rare byte.
    errs = {
        "new k": float((new_k.view(torch.uint8) != k_ref.to(torch.float8_e4m3fn).view(torch.uint8)).float().mean()),
        "new v": float((new_v.view(torch.uint8) != v_ref.to(torch.float8_e4m3fn).view(torch.uint8)).float().mean()),
    }
    others = torch.ones(total, dtype=torch.bool, device=device)
    others[cache_loc] = False
    if not (torch.equal(k_cache[others], k_before[others]) and torch.equal(v_cache[others], v_before[others])):
        return False, "wrote cache rows outside cache_loc", 0.0
    ref_kw = dict(q_len=q_len, hq=hq, hkv=hkv, window=window, cos_sin=cos_sin, scale=scale)
    ref = _reference(qkv, positions, cache_seqlens, page_table, k_before, v_before, new_k, new_v,
                     fp8_query=False, **ref_kw).to(torch.bfloat16)
    ref8 = _reference(qkv, positions, cache_seqlens, page_table, k_before, v_before, new_k, new_v,
                      fp8_query=True, **ref_kw).to(torch.bfloat16)
    bound = min(0.15, max(0.03, 2.5 * _rel_l2(ref8, ref) + 0.015))
    if not torch.isfinite(out.float()).all():
        return False, "non-finite output", 0.0
    err, row = _rel_l2(out, ref), _row_err(out, ref)
    ok = err <= bound and row <= 5 * bound and errs["new k"] <= 2e-3 and errs["new v"] <= 2e-3
    msg = (f"b{batch} q{q_len} {'w' if window else 'f'}{ctx}: err {err:.3f} (bound {bound:.3f}), row {row:.3f}, "
           f"new k bytes off {errs['new k']:.4f}, new v {errs['new v']:.4f}")
    return ok, msg, err / bound


# (batch, q_len, ctx, sliding): every launch mode the plan picks for the Muse Spark TP8
# shapes -- split-KV with one tile per split, with several (cooperative or not), the
# tuned 32-request verify plan, one long request with 8 workspace copies, flat grids --
# and contexts shorter than the window.
_CASES = (
    (3, 8, 300, True),
    (2, 8, 900, False),
    (4, 8, 4000, True),
    (16, 8, 3500, True),
    (32, 8, 2600, True),
    (1, 8, 80000, False),
    (8, 8, 6000, False),
    (1, 1, 5000, True),
    (32, 1, 2600, True),
    (1, 1, 20000, False),
    (4, 1, 8000, False),
)


def self_check(device: torch.device, cos_sin_cache: Optional[torch.Tensor], window: int) -> Tuple[bool, str]:
    """Run the fused kernel on synthetic data against the reference; (passed, summary).

    Sliding cases rotate with `cos_sin_cache` (the model's own table when it has one)."""
    gen = torch.Generator(device=device).manual_seed(1234)
    worst = 0.0
    with torch.no_grad():
        if cos_sin_cache is None:
            cos_sin_cache = _rope_table(10000.0, 8192, device)
        for batch, q_len, ctx, sliding in _CASES:
            width = max(ctx + q_len + _TILE_KEYS, 16384)
            ok, msg, ratio = _check_case(device, gen, batch=batch, q_len=q_len, ctx=ctx,
                                         window=window if sliding else 0,
                                         cos_sin=cos_sin_cache if sliding else None, width=width)
            if not ok:
                return False, msg
            worst = max(worst, ratio)
        ws_acc, ws_l, ws_cnt = _workspaces[device]
        if ws_acc.any() or ws_l.any() or ws_cnt[:4096].any():
            return False, "workspace not reset by the kernel"
    return True, f"{len(_CASES)} cases, worst err/bound {worst:.2f}"
