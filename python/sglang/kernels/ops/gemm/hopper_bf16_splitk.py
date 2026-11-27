"""Hopper SM90 split-K BF16 GEMM Triton kernel for Muse Spark decode shapes."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# fmt: off
_CONFIGS = {
    (2304, 8192): [(16, 64, 16, 128, 2, 4, 6), (32, 64, 32, 128, 2, 4, 6), (64, 64, 64, 128, 2, 4, 6)],
    (8192, 1024): [(16, 64, 16, 128, 1, 4, 6), (32, 64, 32, 128, 1, 4, 6), (64, 64, 64, 128, 1, 4, 6)],
    (1024, 4096): [(9, 64, 16, 64, 8, 4, 6), (16, 64, 16, 128, 8, 4, 3)],
    (1280, 8192): [(32, 64, 16, 128, 2, 4, 6), (64, 64, 32, 128, 2, 4, 6)],
    (7168, 8192): [(8, 64, 16, 128, 1, 4, 6), (16, 64, 16, 256, 1, 4, 4), (32, 64, 32, 256, 1, 4, 4)],
    (8192, 3584): [(8, 64, 16, 128, 1, 4, 6), (16, 64, 16, 256, 1, 4, 4), (32, 64, 32, 128, 1, 4, 6)],
    (1024, 40960): [(16, 64, 16, 128, 8, 4, 6), (32, 64, 32, 128, 8, 4, 6), (64, 64, 64, 128, 8, 4, 6)],
}
_counters, _capture_counters, _MAX_TILES = {}, {}, 4096
@triton.jit
def _splitk_gemm_kernel(x_p, w_p, o_p, p_p, c_p, M, N, K, BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, SPLIT_K: tl.constexpr):
    pm, pn, pk = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    on, om = pn * BLOCK_N + tl.arange(0, BLOCK_N), pm * BLOCK_M + tl.arange(0, BLOCK_M)
    kps = K // SPLIT_K
    ks = pk * kps + tl.arange(0, BLOCK_K)
    wp, xp = w_p + on[:, None] * K + ks[None, :], x_p + om[None, :] * K + ks[:, None]
    mm, acc = om[None, :] < M, tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    for _ in range(0, kps, BLOCK_K):
        acc = tl.dot(tl.load(wp, eviction_policy="evict_first"), tl.load(xp, mask=mm, other=0.0), acc)
        wp += BLOCK_K
        xp += BLOCK_K
    op = o_p + om[None, :] * N + on[:, None]
    if SPLIT_K == 1: tl.store(op, acc.to(o_p.dtype.element_ty), mask=mm)
    else:
        ti, el, nt = pn * tl.num_programs(0) + pm, BLOCK_N * BLOCK_M, tl.num_programs(0) * tl.num_programs(1)
        loc = tl.arange(0, BLOCK_N)[:, None] * BLOCK_M + tl.arange(0, BLOCK_M)[None, :]
        tl.store(p_p + (pk * nt + ti) * el + loc, acc, cache_modifier=".cg")
        tl.debug_barrier()
        tl.inline_asm_elementwise("fence.acq_rel.gpu;", "=r", [], dtype=tl.int32, is_pure=False, pack=1)
        if tl.atomic_add(c_p + ti, 1, sem="acq_rel", scope="gpu") == SPLIT_K - 1:
            tot = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
            for s in range(SPLIT_K): tot += tl.load(p_p + (s * nt + ti) * el + loc, cache_modifier=".cg")
            tl.store(op, tot.to(o_p.dtype.element_ty), mask=mm)
            tl.debug_barrier()
            tl.atomic_xchg(c_p + ti, 0, sem="release", scope="gpu")
def _config(m, n, k): return next((e[1:] for e in _CONFIGS.get((n, k), ()) if m <= e[0]), None)
def use_hopper_bf16_splitk(m, n, k): return m > 1 and _config(m, n, k) is not None
def _didx(dev): return dev.index if dev.index is not None else torch.cuda.current_device()
def init_hopper_bf16_splitk(device=None):
    dev = torch.device("cuda", torch.cuda.current_device()) if device is None else torch.device(device)
    if (di := _didx(dev)) not in _capture_counters:
        with torch.inference_mode(False): _capture_counters[di] = torch.zeros(_MAX_TILES, dtype=torch.int32, device=dev)
def _arrival_counters(dev):
    if torch.cuda.is_current_stream_capturing():
        if (c := _capture_counters.get(_didx(dev))) is None: raise RuntimeError("init_hopper_bf16_splitk must run before CUDA graph capture")
        return c
    if (c := _counters.get(k := (_didx(dev), torch.cuda.current_stream(dev).cuda_stream))) is None:
        with torch.inference_mode(False): _counters[k] = c = torch.zeros(_MAX_TILES, dtype=torch.int32, device=dev)
    return c
def hopper_bf16_splitk_gemm(x, w, config=None, out=None):
    (m, k), n = x.shape, w.shape[0]
    bn, bm, bk, sk, nw, ns = config or _config(m, n, k)
    assert n % bn == 0 and k % (sk * bk) == 0
    out, grid = (torch.empty((m, n), dtype=x.dtype, device=x.device) if out is None else out), (triton.cdiv(m, bm), n // bn, sk)
    assert sk == 1 or grid[0] * grid[1] <= _MAX_TILES
    pt, cnt = (torch.empty(sk * grid[0] * grid[1] * bn * bm, dtype=torch.float32, device=x.device), _arrival_counters(x.device)) if sk > 1 else (out, out)
    _splitk_gemm_kernel[grid](x, w, out, pt, cnt, m, n, k, BLOCK_N=bn, BLOCK_M=bm, BLOCK_K=bk, SPLIT_K=sk, num_warps=nw, num_stages=ns)
    return out
# fmt: on
