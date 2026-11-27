"""Split-K BF16 GEMM with TMA loads for Muse Spark's pooler at m <= 32 (the ``sk_tma`` kind).

Ported from our ``muse_bf16_proj`` board entry (scored run ``0807446a``, commit ``0aed6ba``):
``_sk_tma`` and its in-kernel split-K fixup, without the router's hi/lo pair sum, the cooperative
fixup and the repacked-weight (``skt``) variants. ``skt`` needs a second copy of every weight
(4 GB per GPU for the 60 poolers) for 0.0 to 0.1 us of a 22 us call, so it is left out.

    out[M, N] = x[M, K] @ W[N, K]^T,  bf16 in, fp32 accumulate, bf16 out

``W`` is the MMA's A operand, so the weight streams through the tensor cores with no transpose,
read through TMA boxes of [BN, BK] (rows of x past M read as zero). Split-K is what makes a
small M fast: every CTA parks its fp32 partial tile in a workspace and bumps the tile's counter;
the last arrival sums the KS partials in a fixed order, writes the output and resets the
counter. No host-side zeroing, no second kernel, no data-dependent launch, so a CUDA graph can
capture it.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

try:  # Hopper TMA descriptors (host side)
    from triton.tools.tensor_descriptor import TensorDescriptor
except Exception:  # noqa: BLE001 - an older Triton: the kind is refused at install
    TensorDescriptor = None

__all__ = ["tma_linear", "buffers_for", "available"]

# One split-K workspace (fp32) and one set of tile counters per kind, allocated at install.
# The largest pinned plan needs 64 tiles x 4 splits x 64 x 32 = 0.5M floats.
_WS_ELEMS = 1 << 20      # 4 MB
_CNT_ELEMS = 1 << 12

_BUFFERS: dict = {}


def available() -> bool:
    return TensorDescriptor is not None


def _jit_nospec(*names):
    """Triton JIT with the named integer args left unspecialized (fewer recompiles)."""
    def deco(fn):
        try:
            return triton.jit(do_not_specialize=list(names))(fn)
        except Exception:  # noqa: BLE001 - older triton
            return triton.jit(fn)
    return deco


@triton.jit
def _epi_store(acc, out_ptr, M, N, pid_m, pid_n, BM: tl.constexpr, BN: tl.constexpr):
    """``acc`` is [BN, BM] (weight rows x tokens): out[m, n] = acc[n, m], bf16."""
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    ptrs = out_ptr + offs_m[None, :] * N + offs_n[:, None]
    tl.store(ptrs, acc.to(tl.bfloat16), mask=(offs_m < M)[None, :])


@_jit_nospec("M")
def _sk_tma(x_desc, w_desc, out_ptr, ws_ptr, cnt_ptr, M, N, K, K_CHUNK,
            BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, KS: tl.constexpr):
    """One K split (axis 0) of one [BN rows of W] x [BM tokens] tile; the last of the KS CTAs of
    a tile to arrive sums the parked partials in split order and stores the tile."""
    pid_k = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_m = tl.program_id(2)
    tile = pid_m * tl.num_programs(1) + pid_n
    if KS > 1:  # pull the tile's counter line into L2 while W streams
        tl.atomic_add(cnt_ptr + tile, 0, sem="relaxed", scope="gpu")
    off_m = pid_m * BM
    off_n = pid_n * BN
    k0 = pid_k * K_CHUNK
    acc = tl.zeros((BN, BM), dtype=tl.float32)
    for k in range(0, K_CHUNK, BK):
        w = w_desc.load([off_n, k0 + k])
        a = x_desc.load([off_m, k0 + k])
        acc = tl.dot(w, tl.trans(a), acc)
    if KS == 1:
        _epi_store(acc, out_ptr, M, N, pid_m, pid_n, BM, BN)
    else:
        TILE: tl.constexpr = BN * BM
        base = ws_ptr + tile.to(tl.int64) * (KS * TILE)
        offs = tl.arange(0, BN)[:, None] * BM + tl.arange(0, BM)[None, :]
        tl.store(base + pid_k * TILE + offs, acc)
        tl.debug_barrier()
        old = tl.atomic_add(cnt_ptr + tile, 1, sem="acq_rel", scope="gpu")
        if old == KS - 1:
            tl.debug_barrier()
            tot = tl.zeros((BN, BM), dtype=tl.float32)
            for s in tl.static_range(KS):
                tot += tl.load(base + s * TILE + offs, volatile=True)
            tl.store(cnt_ptr + tile, 0)
            _epi_store(tot, out_ptr, M, N, pid_m, pid_n, BM, BN)


def _fit(M: int, K: int, N: int, bm: int, bn: int, bk: int, ks: int):
    """(n_tiles, m_tiles), or ValueError: the plan must tile this call exactly and fit the buffers."""
    n_tiles, m_tiles = N // bn, triton.cdiv(M, bm)
    if N % bn or K % (bk * ks):
        raise ValueError("sk_tma plan %s does not tile N=%d K=%d" % ((bm, bn, bk, ks), N, K))
    if m_tiles * n_tiles > _CNT_ELEMS or m_tiles * n_tiles * ks * bn * bm > _WS_ELEMS:
        raise ValueError("sk_tma plan %s needs more workspace than allocated (M=%d)" % ((bm, bn, bk, ks), M))
    return n_tiles, m_tiles


def buffers_for(kind: str, device) -> None:
    """Allocate this kind's workspace and counters (install calls it, so a launch never allocates them)."""
    bufs = _BUFFERS.get(kind)
    if bufs is None or bufs[0].device != device:
        _BUFFERS[kind] = (torch.zeros(_WS_ELEMS, dtype=torch.float32, device=device),
                          torch.zeros(_CNT_ELEMS, dtype=torch.int32, device=device))


def tma_linear(x: torch.Tensor, w: torch.Tensor, plan, kind: str) -> torch.Tensor:
    """``x @ w.T`` (bf16 out) with plan ``(bm, bn, bk, nw, ns, ks)``; x and w contiguous bf16."""
    bm, bn, bk, nw, ns, ks = plan
    M, K = x.shape
    N = w.shape[0]
    n_tiles, m_tiles = _fit(M, K, N, bm, bn, bk, ks)
    ws, cnt = _BUFFERS[kind]
    out = torch.empty((M, N), device=x.device, dtype=torch.bfloat16)
    x_desc = TensorDescriptor.from_tensor(x, [bm, bk])
    w_desc = TensorDescriptor.from_tensor(w, [bn, bk])
    _sk_tma[(ks, n_tiles, m_tiles)](x_desc, w_desc, out, ws, cnt, M, N, K, K // ks, bm, bn, bk, ks,
                                    num_warps=nw, num_stages=ns)
    return out
