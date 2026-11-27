"""Dense BF16 projections on Hopper from a lossless 12-bit re-encoding of the weight.

m <= 32: the cw kernel (bf16_cw.cuh). Up to 128 tokens on the pooler and unpooler shapes: the w12 kernel
(bf16_w12.cuh), which reads the same code in its own chunk order (for the pooler the orders coincide, so one stream
serves both). From 129 to 256 tokens, w12 token split: both warpgroups decode one chunk and each runs half the tokens,
so the weight is read once.

Derived from adrian's Muse Spark open kernels (Apache-2.0), muse_bf16_proj (the kernel-track cw kernel and its
encoder, unchanged). Changes: SGLang JIT loading, weights registered at load by (N, K) plan, cuBLAS fallback, and
weights held only as code.

A weight is re-encoded once, at load, when its [N, K] has a plan below and the encoding is accepted (at most 64
values per (64-row tile, 16-row warp) fall below the exponent window). qkv_gate keeps its BF16 weight for larger
token counts. The pooler and unpooler keep only the code: above 256 tokens it is unpacked, exactly, into a buffer
shared by every layer (bf16_cw_unpack.py) that cuBLAS then reads. Results differ from cuBLAS only by FP32 summation
order: the weight bits reaching the MMA are the same.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.kernels.ops.gemm.bf16_cw_unpack import unpack_into, w12_chunk_positions

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

_CHUNK = 6144  # 12-bit bytes per (64-row tile, k64 block)
MAX_TOKENS = 128

# w12: (N, K) -> (m lo, m hi, 64-row chunks per stage, K parts per tile, config with per-lane escape records,
# config with cw's per-warp records)
_W12_PLANS = {(8192, 4096): (33, 128, 2, 2, 0, 2), (4096, 8192): (33, 128, 1, 2, 1, 3)}

# (N, K) -> [(m_lo, m_hi, (MT, KPS, ST, CS, G, NA, LR, ILV, MS))], tuned on H200 in the kernel track. Every row of a
# shape shares CS, ILV and (if CS > 1) KPS, so one encoded stream serves all of them.
_PLANS = {
    (8192, 1024): [
        (1, 8, (8, 1, 16, 1, 4, 4, 0, 0, 1)),
        (9, 16, (16, 1, 16, 1, 4, 4, 0, 0, 1)),
        (17, 32, (32, 2, 8, 1, 2, 4, 1, 0, 0)),
    ],
    (4096, 8192): [
        (1, 8, (8, 2, 8, 2, 4, 4, 0, 1, 1)),
        (9, 16, (16, 2, 8, 2, 2, 4, 1, 1, 0)),
        (17, 32, (32, 2, 8, 2, 2, 4, 1, 1, 0)),
    ],
    (2304, 8192): [
        (1, 8, (8, 2, 8, 3, 2, 4, 1, 0, 0)),
        (9, 16, (16, 2, 8, 3, 2, 4, 1, 0, 0)),
        (17, 32, (32, 2, 8, 3, 2, 4, 1, 0, 0)),
    ],
    (8192, 4096): [
        (9, 16, (16, 2, 8, 1, 2, 4, 1, 1, 0)),
        (17, 32, (32, 2, 8, 1, 2, 4, 1, 1, 0)),
    ],
}

# Shapes that keep their BF16 weight beside the 12-bit copy (larger token counts read the BF16 weight): qkv_gate,
# about 1.75 GB a GPU over Muse's 62 layers. The w12 shapes (pooler and unpooler) instead replace their BF16 weight
# with the code (see bf16_cw_take): every token count reads the code, through a shared unpacked buffer above
# _CHUNKED_MAX tokens.
_KEEP_SHAPES = {(2304, 8192)}
_CHUNKED_MAX = 2 * MAX_TOKENS  # up to here, w12 token split; above it, unpack then cuBLAS
_W12_TOKEN_SPLIT = {1: 4, 3: 5, 0: 6, 2: 7}  # w12 config -> its token-split config on the same stream

# (data_ptr, N, K) of a registered weight -> (its plan, (stream, rbase, recs) or None, w12 (cfg, stream, rbase, recs)
# or None, the smallest m w12 takes, unpack (chunk positions, cw's records) or None when the BF16 weight is kept)
_ENCODED: dict = {}
# (N, K) -> (shared BF16 buffer the taken weights view, weights taken so far)
_UNPACKED: dict = {}
_VIEW_STEP = 8  # elements between the taken weights' views: distinct data_ptr, 16-byte aligned


@cache_once
def _w12_module() -> Module:
    return load_jit(
        "bf16_w12",
        cuda_files=["gemm/bf16_w12.cuh"],
        cuda_wrappers=[("run", "sglang::bf16_w12_run")],
        extra_ldflags=["-lcuda"],
    )


@cache_once
def _module(cfg: tuple) -> Module:
    args = make_cpp_args(*cfg)
    return load_jit(
        "bf16_cw",
        *args,
        cuda_files=["gemm/bf16_cw.cuh"],
        cuda_wrappers=[("run", f"sglang::Bf16CwKernel<{args}>::run")],
        extra_ldflags=["-lcuda"],
    )


def _enabled(device: torch.device) -> bool:
    return (
        device.type == "cuda"
        and os.environ.get("SGLANG_DISABLE_BF16_CW", "0") != "1"
        and torch.cuda.get_device_capability(device) == (9, 0)
    )


def _eligible(weight: torch.Tensor) -> bool:
    return (
        weight.dim() == 2
        and weight.dtype == torch.bfloat16
        and weight.is_contiguous()
        and tuple(weight.shape) in _PLANS
        and _enabled(weight.device)
    )


def _encode(weight: torch.Tensor, keep: bool):
    """The registry entry of `weight`, or None if the encoding is refused."""
    shape = tuple(weight.shape)
    plan = _PLANS[shape]
    cfg = plan[0][2]
    plain = _cw_encode(weight)
    if plain is None:
        logger.warning("bf16_cw: weight %s has too many values below the window; it stays on cuBLAS", shape)
        return None
    enc = _cw_encode_ilv(plain, *shape, cfg[3], cfg[1] if cfg[3] > 1 else 1) if cfg[7] else plain
    w12, w12_lo, unpack = None, MAX_TOKENS + 1, None
    wp = _W12_PLANS.get(shape)
    if wp is not None:
        w12_lo, _, nch, parts, fast, slow = wp
        w12 = _w12_state(plain, *shape, nch, parts, fast, slow)
        if w12[1].shape == enc[0].shape and torch.equal(w12[1], enc[0]):
            w12 = (w12[0], enc[0], *w12[2:])  # same chunk order: share cw's stream
        elif not keep:
            plan, enc, w12_lo = [], None, 1  # one stream: w12 takes every m
        if not keep:
            unpack = (w12_chunk_positions(*shape, nch, parts, weight.device), plain[2])
        _w12_module()
    del plain
    for _, _, c in plan:
        _module(c)  # build before graph capture
    return plan, enc, w12, w12_lo, unpack


def _move(obj, device, seen: dict):
    """`obj` with its tensors on `device`; a tensor reached twice (cw and w12 sharing a stream) is moved once."""
    if torch.is_tensor(obj):
        if id(obj) not in seen:
            seen[id(obj)] = obj.to(device)
        return seen[id(obj)]
    if isinstance(obj, (tuple, list)):
        return type(obj)(_move(o, device, seen) for o in obj)
    return obj


def _restage(entry, device):
    """The encoder's temporaries leave cached blocks that its outputs then split, so freeing them strands memory the
    KV pool is later sized without. Stage the outputs on the host, release the cache, and copy them back whole."""
    host = _move(entry, "cpu", {})
    del entry
    torch.cuda.empty_cache()
    return _move(host, device, {})


@torch.no_grad()
def bf16_cw_register(weight: torch.Tensor) -> bool:
    """Encode `weight` ([N, K] BF16, contiguous) beside it for decode-sized calls, if its shape is one that keeps its
    BF16 weight. Call at load."""
    if not _eligible(weight) or tuple(weight.shape) not in _KEEP_SHAPES:
        return False
    key = (weight.data_ptr(), *weight.shape)
    if key in _ENCODED:
        return True
    entry = _encode(weight, keep=True)
    if entry is None:
        return False
    _ENCODED[key] = _restage(entry, weight.device)
    return True


@torch.no_grad()
def bf16_cw_take(param: torch.nn.Parameter) -> bool:
    """Replace a w12-shaped BF16 weight by its 12-bit code: `param` then views a buffer shared by every taken weight of
    its shape, which holds the BF16 weight only while a call above _CHUNKED_MAX tokens unpacks it. Call at load,
    after anything that needs the BF16 values (they are gone afterwards)."""
    weight = param.data
    shape = tuple(weight.shape)
    if not _eligible(weight) or shape not in _W12_PLANS:
        return False
    entry = _encode(weight, keep=False)
    if entry is None:
        return False
    buf, count = _UNPACKED.get(shape, (None, 0))
    if buf is None or (count + 1) * _VIEW_STEP > buf.numel() - weight.numel():
        buf = torch.empty(weight.numel() + 256 * _VIEW_STEP, dtype=torch.bfloat16, device=weight.device)
        count = 0
    view = buf.as_strided(shape, (shape[1], 1), count * _VIEW_STEP)
    _UNPACKED[shape] = (buf, count + 1)
    param.data = view
    del weight
    _ENCODED[(view.data_ptr(), *shape)] = _restage(entry, view.device)
    return True


def bf16_cw_registered() -> int:
    return len(_ENCODED)


def bf16_cw_unpack_weight(weight: torch.Tensor) -> None:
    """Make a taken weight's BF16 values readable (until the next unpack of its shape); no-op for any other tensor."""
    hit = _ENCODED.get((weight.data_ptr(), *weight.shape)) if weight.dim() == 2 else None
    if hit is not None and hit[4] is not None:
        unpack_into(weight, hit[2][1], hit[4][0], hit[2][2], hit[4][1])


def _small(x: torch.Tensor, entry, n: int, out: torch.Tensor) -> bool:
    """out = x @ W.T for 1 <= m <= MAX_TOKENS from the code, if some kernel takes this m."""
    plan, enc, w12, w12_lo, _ = entry
    m = x.shape[0]
    for lo, hi, cfg in plan:
        if lo <= m <= hi:
            _module(cfg).run(x, *enc, out)
            return True
    if w12 is not None and w12_lo <= m <= MAX_TOKENS:
        _w12_module().run(x, *w12[1:], out, w12[0])
        return True
    return False


def bf16_cw_try(x: torch.Tensor, weight: torch.Tensor) -> Optional[torch.Tensor]:
    """x @ weight.T from a registered weight's code, or None for the caller's own route (cuBLAS on `weight`). For a
    taken weight above _CHUNKED_MAX tokens, `weight` is unpacked first, so the caller's route reads the true values."""
    if not _ENCODED or x.dtype != torch.bfloat16:
        return None
    k = x.shape[-1]
    m = x.numel() // k if k else 0
    hit = _ENCODED.get((weight.data_ptr(), *weight.shape))
    if hit is None or weight.shape[1] != k or m < 1:
        return None
    n = weight.shape[0]
    if m > _CHUNKED_MAX or not x.is_contiguous() or x.data_ptr() % 16 or (m > MAX_TOKENS and hit[2] is None):
        bf16_cw_unpack_weight(weight)
        return None
    x2 = x.view(m, k)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    if m <= MAX_TOKENS:
        if not _small(x2, hit, n, out):
            bf16_cw_unpack_weight(weight)
            return None
        return out.view(*x.shape[:-1], n)
    # m in (MAX_TOKENS, _CHUNKED_MAX]: one token-split launch on the same stream (H200, 129..256 tokens: pooler
    # 28-30 us against 33-37 us for two 128-token launches, unpooler 31-33 against 33-35).
    _w12_module().run(x2, *hit[2][1:], out, _W12_TOKEN_SPLIT[hit[2][0]])
    return out.view(*x.shape[:-1], n)


def _cw_frag(a: torch.Tensor, t: int, kb: int) -> torch.Tensor:
    """[N, K] -> [T, KB, W, lane, s, i]: lane = 4 g + t4, i = 4 kh + 2 rh + p (wgmma / m16n8k16 A fragment order)."""
    # row = 64 T + 16 W + 8 rh + g ; k = 64 kb + 16 s + 8 kh + 2 t4 + p
    v = a.reshape(t, 4, 2, 8, kb, 4, 2, 4, 2)  # T, W, rh, g, kb, s, kh, t4, p
    v = v.permute(0, 4, 1, 3, 7, 5, 6, 2, 8)  # T, kb, W, g, t4, s, kh, rh, p
    return v.reshape(t, kb, 4, 32, 4, 8)


def _cw_encode(w: torch.Tensor, cap: int = 64):
    """Lossless 12-bit stream of a BF16 [N, K] weight: (stream uint8, rbase uint8 [N], recs int32 [N / 16, 64]),
    or None if some (64-row tile, 16-row warp) holds more than `cap` escapes."""
    assert w.dtype == torch.bfloat16 and w.dim() == 2
    n, k = w.shape
    assert n % 64 == 0 and k % 64 == 0 and k // 64 <= 254
    t, kb = n // 64, k // 64
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi = bits >> 8
    lo = bits & 0xFF
    sign = hi >> 7
    hi7 = hi & 0x7F
    base = (hi7.amax(dim=1) - 7).clamp(min=0)
    off = hi7 - base[:, None]
    exc = off < 0
    o = off.clamp(min=0)
    lo_f = _cw_frag(lo, t, kb)
    s_f = _cw_frag(sign, t, kb)
    o_f = _cw_frag(o, t, kb)
    lo_pl = lo_f.reshape(t, kb, 4, 32, 2, 16).permute(
        0, 1, 2, 4, 3, 5
    )  # T, kb, W, plane(A/B), lane, 16
    j = torch.arange(4, device=w.device)
    nbytes = (
        (s_f[..., j] << 7)
        | o_f[..., j]
        | (o_f[..., 4 + j] << 4)
        | (s_f[..., 4 + (j + 3) % 4] << 3)
    )
    nib = nbytes.reshape(t, kb, 4, 1, 32, 16)  # T, kb, W, 1, lane, 16
    stream = torch.cat([lo_pl, nib], dim=3).to(torch.uint8).contiguous().view(-1)
    del lo_f, s_f, o_f, lo_pl, nbytes, nib
    idx = exc.nonzero()
    r, kk = idx[:, 0], idx[:, 1]
    tw = (r // 64) * 4 + (r % 64) // 16
    rh, g = (r % 16) // 8, r % 8
    kbi, s, kh, t4, p = kk // 64, (kk % 64) // 16, (kk % 16) // 8, (kk % 8) // 2, kk % 2
    lane = g * 4 + t4
    q = 2 * s + kh
    jj = 2 * rh + p
    dv = (hi7[r, kk] - base[r]) & 0xFF
    rec = (kbi.to(torch.int64) << 24) | (lane << 19) | (q << 16) | (jj << 14) | dv
    counts = torch.bincount(tw, minlength=t * 4)
    if counts.numel() and int(counts.max()) > cap:
        return None
    order = torch.argsort(tw * 256 + kbi, stable=True)
    tw_s, rec_s = tw[order], rec[order]
    start = counts.cumsum(0) - counts
    pos = torch.arange(tw_s.numel(), device=w.device) - start[tw_s]
    recs = torch.full((t * 4, cap), 0xFF000000, dtype=torch.int64, device=w.device)
    recs[tw_s, pos] = rec_s
    recs = (recs & 0xFFFFFFFF).to(torch.int64)
    recs = torch.where(recs >= 2**31, recs - 2**32, recs).to(torch.int32).contiguous()
    return stream, base.to(torch.uint8).contiguous(), recs


def _cw_rank_chunks(kb: int, kps: int, cs: int, rank: int) -> tuple[int, int]:
    """[kb_lo, kb_hi) of cluster rank `rank`, exactly as cw_gemm computes it."""
    u = kb // kps
    return kps * ((rank * u) // cs), kps * (((rank + 1) * u) // cs)


def _cw_encode_ilv(enc, n: int, k: int, cs: int, kps: int):
    """The stream of `_cw_encode` re-laid for an ILV launch with clusters of cs and kps k64 blocks per stage: chunk c of CTA
    b = tile * cs + rank (6144 B: its k64 block kb_lo + c) at chunk index c * (tiles * cs) + b. Same bytes, permuted;
    unused slots (ranks with fewer chunks) are zero. rbase and recs are unchanged."""
    stream, rbase, recs = enc
    t, kb = n // 64, k // 64
    nct = t * cs
    rng = [_cw_rank_chunks(kb, kps, cs, r) for r in range(cs)]
    maxc = max(hi - lo for lo, hi in rng)
    src = stream.view(t, kb, _CHUNK)
    out = torch.zeros(maxc * nct, _CHUNK, dtype=torch.uint8, device=stream.device)
    for r, (lo, hi) in enumerate(rng):
        c = torch.arange(hi - lo, device=stream.device)
        tiles = torch.arange(t, device=stream.device)
        dst = (c[None, :] * nct + tiles[:, None] * cs + r).reshape(-1)
        out[dst] = src[:, lo:hi].reshape(-1, _CHUNK)
    return out.view(-1), rbase, recs


def _w12_layout(enc, n: int, k: int, nch: int, parts: int):
    """cw's plain stream [T64][KB][6144] -> w12's: stage `step` of CTA b = tile * parts + part (its nch 64-row chunks at
    k64 block kb_lo(part) + step; K split in units of two k64 blocks, as the kernel splits it) at index
    step * (tiles * parts) + b. Same bytes, permuted; the padding of shorter parts is zero. rbase and recs unchanged."""
    stream, rbase, recs = enc
    kb = k // 64
    tiles = n // (64 * nch)
    src = stream.view(tiles, nch, kb, _CHUNK)
    ku = kb // 2
    rng = [
        (2 * ((p * ku) // parts), 2 * (((p + 1) * ku) // parts)) for p in range(parts)
    ]
    out = torch.zeros(
        max(hi - lo for lo, hi in rng),
        tiles,
        parts,
        nch,
        _CHUNK,
        dtype=torch.uint8,
        device=stream.device,
    )
    for p, (lo, hi) in enumerate(rng):
        out[: hi - lo, :, p] = src[:, :, lo:hi].permute(2, 0, 1, 3)
    return out.view(-1), rbase, recs


_W12_LMAX = 6  # per-lane escape records per K part held in registers (w12b PLE)


def _w12_lane_recs(recs: torch.Tensor, n: int, k: int, parts: int):
    """cw's per-warp escape records [N / 16, cap] (kb << 24 | lane << 19 | q << 16 | jj << 14 | dv, 0xFF000000 empty)
    -> per-lane lists [parts][N / 16][LMAX][32] int32: each lane's records of K part p (the kernel's split in units of
    two k64 blocks), sorted by k block, padded with 0xFF000000. None if a lane holds more than LMAX in one part."""
    r = recs.reshape(n // 16, -1).to(torch.int64) & 0xFFFFFFFF
    kb = r >> 24
    valid = kb != 0xFF
    tw = torch.arange(n // 16, device=recs.device)[:, None].expand_as(r)[valid]
    rv, kb = r[valid], kb[valid]
    lane = (rv >> 19) & 31
    ku = (k // 64) // 2
    bounds = torch.tensor(
        [2 * (((p + 1) * ku) // parts) for p in range(parts)], device=recs.device
    )
    part = torch.searchsorted(bounds, kb, right=True)
    key = (part * (n // 16) + tw) * 32 + lane
    order = torch.argsort(key * 256 + kb)
    key, rv = key[order], rv[order]
    pos = torch.arange(key.numel(), device=recs.device) - torch.searchsorted(
        key, key, right=False
    )
    if pos.numel() and int(pos.max()) >= _W12_LMAX:
        return None
    out = torch.full(
        (parts * (n // 16) * 32, _W12_LMAX),
        0xFF000000,
        dtype=torch.int64,
        device=recs.device,
    )
    out[key, pos] = rv
    out = out.view(parts, n // 16, 32, _W12_LMAX).permute(0, 1, 3, 2).contiguous()
    return (
        torch.where(out >= 2**31, out - 2**32, out)
        .to(torch.int32)
        .contiguous()
        .view(-1)
    )


def _w12_state(enc, n: int, k: int, nch: int, parts: int, fast: int, slow: int):
    """(config index, w12 stream, rbase, escape records): the per-lane records with the fast config, or cw's per-warp
    records with production's config when a lane holds too many escapes."""
    stream, rbase, recs = _w12_layout(enc, n, k, nch, parts)
    lrec = _w12_lane_recs(recs, n, k, parts)
    return (
        (fast, stream, rbase, lrec) if lrec is not None else (slow, stream, rbase, recs)
    )
