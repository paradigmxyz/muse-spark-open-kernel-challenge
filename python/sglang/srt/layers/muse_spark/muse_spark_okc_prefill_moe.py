"""Muse Spark NVFP4 routed experts at large prefill sizes: Triton GEMMs that expand the FP4 weights to BF16
in registers and multiply on Hopper's warpgroup MMA.

They read the weights in the layout ``muse_spark_okc_moe.relayout_experts_`` leaves (one copy, shared with
the CUDA kernels): per 16-row tile and 128-wide K step, a row's 16 code words are contiguous (64 bytes) and
its 8 E4M3 block scales sit at bytes {0, 1, 4, 5, 8, 9, 12, 13} after the row's first. Within a word, code pair q
(codes 2q, 2q + 1) is read back as rotl(word, (0, 3, 6, 29)[q]) & 0x01C001C0 | (word << q) & 0x80008000:
two BF16 bit patterns equal to the codes' E2M1 values times 2^-126. One fma.rn.bf16x2 (subnormals kept) by
the block scale times 2^118 makes each weight exact in BF16, scaled by 2^-8; the epilogue applies 2^8 times
the expert's FP32 global scale, as the CUDA kernels do.

Routes are sorted by local expert (count, plan and scatter kernels, all on the device), then cut into
tiles of up to ``BR`` routes of one expert. Each GEMM program computes ``BF`` output features of a tile
with the weights on the MMA's M side and the routes' activations on its N side. Programs are persistent
and walk (tile, feature block) pairs tile-major, so a tile's activations and its expert's weights stay in
L2. The down projection's outputs are BF16, as Marlin's are, and the combine applies the post-expert norm
and the route weights in FP32.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_CHUNK = 256  # routes per program in the sort kernels
_MAX_LOCAL = 64  # the sort kernels' expert histogram width

# A BF16 pair times the block scale pair, keeping subnormals (FP32 math might flush them).
_FMA_BF16X2 = tl.constexpr("{ .reg .b32 z; mov.b32 z, 0x80008000; fma.rn.bf16x2 $0, $1, $2, z; }")


@triton.jit
def _local_expert(ids_ptr, r, R, local_start, N_EXPERTS: tl.constexpr, N_LOCAL: tl.constexpr):
    """Each route's local expert, or N_LOCAL for another GPU's expert or past the end."""
    inside = r < R
    e = (tl.load(ids_ptr + r, mask=inside, other=0) - local_start + N_EXPERTS) % N_EXPERTS
    return tl.where(inside & (e < N_LOCAL), e, N_LOCAL)


@triton.jit(do_not_specialize=["R", "local_start"])
def _count_kernel(ids_ptr, hist_ptr, R, local_start, N_EXPERTS: tl.constexpr, N_LOCAL: tl.constexpr,
                  CHUNK: tl.constexpr):
    c = tl.program_id(0)
    key = _local_expert(ids_ptr, c * CHUNK + tl.arange(0, CHUNK), R, local_start, N_EXPERTS, N_LOCAL)
    ex = tl.arange(0, 64)
    onehot = (key[:, None] == ex[None, :]).to(tl.int32)
    tl.store(hist_ptr + c * 64 + ex, tl.sum(onehot, 0))


@triton.jit(do_not_specialize=["NCH"])
def _plan_kernel(hist_ptr, base_ptr, tiles_ptr, ntiles_ptr, NCH, N_LOCAL: tl.constexpr, BR: tl.constexpr):
    """Per chunk and expert, where the chunk's routes start in sorted order; per tile, (expert, first
    sorted row, rows). Chunks are read 64 at a time."""
    ch = tl.arange(0, 64)
    ex = tl.arange(0, 64)
    total = tl.zeros((64,), tl.int32)
    for c0 in range(0, NCH, 64):
        at = (c0 + ch[:, None]) * 64 + ex[None, :]
        total += tl.sum(tl.load(hist_ptr + at, mask=c0 + ch[:, None] < NCH, other=0), 0)
    total = tl.where(ex < N_LOCAL, total, 0)
    start = tl.cumsum(total, 0) - total
    run = start
    for c0 in range(0, NCH, 64):
        at = (c0 + ch[:, None]) * 64 + ex[None, :]
        live = c0 + ch[:, None] < NCH
        hist = tl.load(hist_ptr + at, mask=live, other=0)
        tl.store(base_ptr + at, tl.cumsum(hist, 0) - hist + run[None, :], mask=live)
        run += tl.sum(hist, 0)
    ntile = (total + BR - 1) // BR
    tstart = tl.cumsum(ntile, 0) - ntile
    tl.store(ntiles_ptr, tl.sum(ntile, 0))
    for e in range(N_LOCAL):
        sel = ex == e
        n = tl.sum(tl.where(sel, total, 0), 0)
        first = tl.sum(tl.where(sel, tstart, 0), 0)
        row0 = tl.sum(tl.where(sel, start, 0), 0)
        for q0 in range(0, tl.cdiv(n, BR), 256):
            q = q0 + tl.arange(0, 256)
            live = q * BR < n
            at = tiles_ptr + (first + q) * 3
            tl.store(at, tl.zeros_like(q) + e, mask=live)
            tl.store(at + 1, row0 + q * BR, mask=live)
            tl.store(at + 2, tl.minimum(n - q * BR, BR), mask=live)


@triton.jit(do_not_specialize=["R", "local_start"])
def _scatter_kernel(ids_ptr, base_ptr, slot_ptr, rows_ptr, R, local_start, TOPK: tl.constexpr,
                    N_EXPERTS: tl.constexpr, N_LOCAL: tl.constexpr, CHUNK: tl.constexpr):
    """slot[route] = its sorted row (-1 off this GPU); rows[sorted row] = its token."""
    c = tl.program_id(0)
    r = c * CHUNK + tl.arange(0, CHUNK)
    key = _local_expert(ids_ptr, r, R, local_start, N_EXPERTS, N_LOCAL)
    ex = tl.arange(0, 64)
    onehot = (key[:, None] == ex[None, :]).to(tl.int32)
    before = tl.cumsum(onehot, 0) - onehot
    base = tl.load(base_ptr + c * 64 + ex)
    pos = tl.sum(onehot * (before + base[None, :]), 1)
    local = key < N_LOCAL
    tl.store(slot_ptr + r, tl.where(local, pos, -1), mask=r < R)
    tl.store(rows_ptr + pos, r // TOPK, mask=local)


@triton.jit
def _e4m3_to_f32(byte):
    """E4M3 bit patterns (uint8) to FP32, exactly, by bit arithmetic (no FP8 load support needed)."""
    b = byte.to(tl.uint32)
    e = (b >> 3) & 0xF
    m = b & 0x7
    normal = (((e + 120) << 23) | (m << 20)).to(tl.float32, bitcast=True)
    mag = tl.where(e == 0, m.to(tl.float32) * 2.0**-9, normal)
    return tl.where((b & 0x80) != 0, -mag, mag)


@triton.jit
def _expand(words, scale, BF: tl.constexpr):
    """One K step's weights [BF, 128] BF16 (times 2^-8) from its code words [BF, 8, 2] (16-code group,
    word of the group) and E4M3 block scales [BF, 8] (uint8 bit patterns)."""
    q = tl.arange(0, 4)  # code pairs of a word
    w = words[:, :, :, None]
    rot = (q * 3 + (q == 3).to(tl.int32) * 20).to(tl.uint32)  # 0, 3, 6, 29
    bits = (((w << rot) | (w >> ((32 - rot) % 32))) & 0x01C001C0) | ((w << q.to(tl.uint32)) & 0x80008000)
    s = (_e4m3_to_f32(scale) * 2.0**118).to(tl.bfloat16)  # exact
    s16 = s.to(tl.uint16, bitcast=True).to(tl.uint32)
    pair = tl.inline_asm_elementwise(_FMA_BF16X2, "=r,r,r", [bits, (s16 | (s16 << 16))[:, :, None, None]],
                                     dtype=tl.uint32, is_pure=True, pack=1)
    even = (pair & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True)
    odd = (pair >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)
    # [BF, group, word, pair, code of the pair] -> code order
    return tl.reshape(tl.join(even, odd), (BF, 128))


@triton.jit
def _gemm_kernel(x_ptr, xrows_ptr, w_ptr, s_ptr, gs_ptr, out_ptr, tiles_ptr, ntiles_ptr,
                 N: tl.constexpr, K: tl.constexpr, GATED: tl.constexpr, BF: tl.constexpr, BR: tl.constexpr):
    """out[row, n] for each tile's sorted rows against the tile's expert's weights: x[xrows[row]] (GATED:
    silu(gate) * up from weight rows n and N + n) or x[row] (the down projection)."""
    NF: tl.constexpr = N // BF
    W_ROWS: tl.constexpr = 2 * N if GATED else N
    STEPS: tl.constexpr = K // 128
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = tl.load(ntiles_ptr) * NF
    f = tl.arange(0, BF)
    i = tl.arange(0, BR)
    k = tl.arange(0, 128)
    g = tl.arange(0, 8)
    h = tl.arange(0, 2)
    words_ptr = w_ptr.to(tl.pointer_type(tl.uint32), bitcast=True)
    for t in range(pid, total, nprog):
        tile = t // NF
        feats = (t % NF) * BF + f
        e = tl.load(tiles_ptr + tile * 3)
        row0 = tl.load(tiles_ptr + tile * 3 + 1)
        live = i < tl.load(tiles_ptr + tile * 3 + 2)
        rows = row0 + i
        if GATED:
            xr = tl.load(xrows_ptr + rows, mask=live, other=0)
        else:
            xr = tl.where(live, rows, 0)
        x_at = x_ptr + xr.to(tl.int64)[:, None] * K + k[None, :]
        # Tiled layout: row r of expert e is in 16-row tile (e * W_ROWS + r) // 16, half (r // 8) % 2, lane r % 8.
        wr = e.to(tl.int64) * W_ROWS + feats
        w_row = (wr // 16) * (STEPS * 256) + ((wr // 8) % 2) * 128 + (wr % 8) * 16  # in words
        s_row = (wr // 16) * (STEPS * 128) + ((wr // 8) % 2) * 2 + (wr % 8) * 16  # in bytes
        w_at = words_ptr + w_row[:, None, None] + g[None, :, None] * 2 + h[None, None, :]
        s_at = s_ptr + s_row[:, None] + (g // 2)[None, :] * 4 + (g % 2)[None, :]
        UP_W: tl.constexpr = (N // 16) * STEPS * 256
        UP_S: tl.constexpr = (N // 16) * STEPS * 128
        # Each step's block scales are loaded a step ahead, so their latency hides behind the step's MMA.
        scale = tl.load(s_at)
        acc = tl.zeros((BF, BR), tl.float32)
        if GATED:
            scale_up = tl.load(s_at + UP_S)
            acc_up = tl.zeros((BF, BR), tl.float32)
        for kb in range(0, STEPS):
            ahead = tl.minimum(kb + 1, STEPS - 1) * 128
            x_kb = tl.load(x_at + kb * 128, mask=live[:, None], other=0.0)
            next_scale = tl.load(s_at + ahead)
            acc = tl.dot(_expand(tl.load(w_at + kb * 256), scale, BF), tl.trans(x_kb), acc)
            scale = next_scale
            if GATED:
                next_up = tl.load(s_at + UP_S + ahead)
                acc_up = tl.dot(_expand(tl.load(w_at + UP_W + kb * 256), scale_up, BF), tl.trans(x_kb), acc_up)
                scale_up = next_up
        out_scale = tl.load(gs_ptr + e) * 256.0
        acc = acc * out_scale
        if GATED:
            acc = acc / (1.0 + tl.exp(-acc)) * (acc_up * out_scale)
        out_at = out_ptr + rows.to(tl.int64)[None, :] * N + feats[:, None]
        tl.store(out_at, acc.to(tl.bfloat16), mask=live[None, :])


@triton.jit
def _combine_kernel(y_ptr, slot_ptr, tw_ptr, gain_ptr, out_ptr, eps, D: tl.constexpr, TOPK: tl.constexpr):
    """out[t] = sum over t's local routes of weight * rmsnorm(y * gain)."""
    t = tl.program_id(0)
    d = tl.arange(0, D)
    gain = tl.load(gain_ptr + d).to(tl.float32)
    acc = tl.zeros((D,), tl.float32)
    for j in range(TOPK):
        row = tl.load(slot_ptr + t * TOPK + j)
        if row >= 0:
            y = tl.load(y_ptr + row.to(tl.int64) * D + d).to(tl.float32) * gain
            rstd = tl.rsqrt(tl.sum(y * y, 0) / D + eps)
            acc += (tl.load(tw_ptr + t * TOPK + j) * rstd) * y
    tl.store(out_ptr + t.to(tl.int64) * D + d, acc.to(tl.bfloat16))


# Tiles from timing on an H200 at 3K and 16K tokens (Muse Spark's H = I = 4096, 32 local experts): 128-route
# tiles; gate/up 128 features per program, one program per SM; down 128 features, two per SM.
_BR = 128
_UP = dict(BF=128, num_warps=8, num_stages=3, per_sm=1)
_DOWN = dict(BF=128, num_warps=8, num_stages=3, per_sm=2)


def supports(*, hidden_size: int, intermediate_size: int, num_local_experts: int) -> bool:
    return hidden_size == intermediate_size and hidden_size % 128 == 0 and num_local_experts < _MAX_LOCAL


def forward(experts, x: torch.Tensor, ids: torch.Tensor, wts: torch.Tensor, norm_weight: torch.Tensor,
            eps: float, out: torch.Tensor) -> None:
    """experts: an ``OkcExperts`` (re-laid weights). x BF16 [M, D] contiguous, ids int32 [M, k] global
    experts, wts FP32 [M, k] -> out BF16 [M, D], the local experts' weighted sum after the post-expert norm.
    Device-side only (no host sync), so CUDA graphs capture it."""
    M, topk = ids.shape
    D = x.shape[1]
    R = M * topk
    n_local = experts.E
    dev = x.device
    nch = triton.cdiv(R, _CHUNK)
    i32 = dict(dtype=torch.int32, device=dev)
    hist = torch.empty((nch, 64), **i32)
    base = torch.empty((nch, 64), **i32)
    tiles = torch.empty((triton.cdiv(R, _BR) + n_local, 3), **i32)
    ntiles = torch.empty((1,), **i32)
    slot = torch.empty((R,), **i32)
    rows = torch.empty((R,), **i32)
    common = dict(N_EXPERTS=experts.num_experts, N_LOCAL=n_local, CHUNK=_CHUNK)
    _count_kernel[(nch,)](ids, hist, R, experts.local_start, **common)
    _plan_kernel[(1,)](hist, base, tiles, ntiles, nch, N_LOCAL=n_local, BR=_BR, num_warps=8)
    _scatter_kernel[(nch,)](ids, base, slot, rows, R, experts.local_start, TOPK=topk, **common)

    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    inter = torch.empty((R, D), dtype=torch.bfloat16, device=dev)
    y = torch.empty((R, D), dtype=torch.bfloat16, device=dev)
    for src, dst, w, sf, gs, gated, cfg in (
        (x, inter, experts.w13, experts.w13_sf, experts.w13_gs, True, _UP),
        (inter, y, experts.w2, experts.w2_sf, experts.w2_gs, False, _DOWN),
    ):
        _gemm_kernel[(sms * cfg["per_sm"],)](
            src, rows, w, sf.view(torch.uint8), gs, dst, tiles, ntiles, N=D, K=D, GATED=gated, BF=cfg["BF"],
            BR=_BR, num_warps=cfg["num_warps"], num_stages=cfg["num_stages"])
    _combine_kernel[(M,)](y, slot, wts, norm_weight, out, eps, D=D, TOPK=topk, num_warps=8)
