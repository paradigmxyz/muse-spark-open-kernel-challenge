"""Triton kernels of the verify layers (verify.py): the small dense projections, the residual boundaries and the
routing with the pre-expert norm. Each can launch as a programmatic dependent of the one before it (PDL): it triggers
its own dependents first and waits for its predecessor (griddepcontrol.wait) before reading anything it wrote.
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

INTERPRET = os.environ.get("TRITON_INTERPRET", "0") == "1"


@triton.jit
def _gdc_wait(ON: tl.constexpr):
    if ON:
        tl.extra.cuda.gdc_wait()


@triton.jit
def _gdc_launch(ON: tl.constexpr):
    if ON:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _mm_zero(
    pid_n,
    offs_n,
    offs_m,
    m_mask,
    N,
    N_MAIN,
    out_ptr,
    stride_out,
    delta,
    BLOCK_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    EPI: tl.constexpr,
):
    """Zeros where the epilogue stores this tile's output, `delta` columns away (another rank's)."""
    if (
        EPI >= 2 and pid_n * BLOCK_N >= N_MAIN
    ):  # (router tiles: only EPI 3's are in out)
        if EPI == 3:
            e = (pid_n * BLOCK_N - N_MAIN) // 2 + tl.arange(0, BLOCK_N // 2)
            base = out_ptr + delta + N_MAIN + offs_m[None, :] * stride_out + e[:, None]
            zero = tl.zeros((BLOCK_N // 2, BLOCK_M), dtype=tl.bfloat16)
            tl.store(base, zero, mask=m_mask[None, :])
            tl.store(base + (N - N_MAIN) // 2, zero, mask=m_mask[None, :])
            tl.store(base + (N - N_MAIN), zero, mask=m_mask[None, :])
    else:
        tl.store(
            out_ptr + delta + offs_m[None, :] * stride_out + offs_n[:, None],
            tl.zeros((BLOCK_N, BLOCK_M), dtype=out_ptr.dtype.element_ty),
            mask=m_mask[None, :],
        )


@triton.jit
def _mm_epilogue(
    acc,
    pid_n,
    offs_n,
    offs_m,
    m_mask,
    N,
    N_MAIN,
    out_ptr,
    out2_ptr,
    stride_out,
    stride_out2,
    BLOCK_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    EPI: tl.constexpr,
):
    if (
        EPI >= 2
    ):  # pooler rows, then the router's hi / lo row pairs
        if pid_n * BLOCK_N < N_MAIN:
            tl.store(
                out_ptr + offs_m[None, :] * stride_out + offs_n[:, None],
                acc.to(tl.bfloat16),
                mask=m_mask[None, :],
            )
        else:
            logits = tl.sum(tl.reshape(acc, (BLOCK_N // 2, 2, BLOCK_M)), axis=1)
            e = (pid_n * BLOCK_N - N_MAIN) // 2 + tl.arange(0, BLOCK_N // 2)
            if EPI == 2:  # in out2
                tl.store(
                    out2_ptr + offs_m[None, :] * stride_out2 + e[:, None],
                    logits,
                    mask=m_mask[None, :],
                )
            else:  # three BF16 planes in out past the pooler's: hi + mid + lo == logits exactly
                hi = logits.to(tl.bfloat16)
                r = logits - hi.to(tl.float32)
                mid = r.to(tl.bfloat16)
                base = out_ptr + N_MAIN + offs_m[None, :] * stride_out + e[:, None]
                tl.store(base, hi, mask=m_mask[None, :])
                tl.store(base + (N - N_MAIN) // 2, mid, mask=m_mask[None, :])
                tl.store(
                    base + (N - N_MAIN),
                    (r - mid.to(tl.float32)).to(tl.bfloat16),
                    mask=m_mask[None, :],
                )
    else:
        tl.store(
            out_ptr + offs_m[None, :] * stride_out + offs_n[:, None],
            acc.to(out_ptr.dtype.element_ty),
            mask=m_mask[None, :],
        )


@triton.jit
def _mm_dot(w, x, acc, INTERP: tl.constexpr):
    if (
        INTERP
    ):  # the CPU interpreter's BF16 dot is unreliable; FP32 is exact for BF16 inputs
        return tl.dot(w.to(tl.float32), tl.trans(x.to(tl.float32)), acc)
    return tl.dot(w, tl.trans(x), acc)


@triton.jit
def _mm_kernel(
    x_ptr,
    w_ptr,
    w2_ptr,
    out_ptr,
    out2_ptr,
    ws_ptr,
    cnt_ptr,
    xlo_ptr,
    M,
    N,
    N_MAIN,
    stride_x,
    stride_w,
    stride_w2,
    stride_out,
    stride_out2,
    rank,
    chunk,
    K_SPLIT: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EPI: tl.constexpr,
    TWO_W: tl.constexpr,
    WAIT: tl.constexpr,
    LAUNCH: tl.constexpr,
    INTERP: tl.constexpr,
    LO: tl.constexpr,
    ZR: tl.constexpr,
):
    """out[m, n] = sum_k x[m, k] W[n, k], K split across CTAs (a tile's last sums the partials); TWO_W: the rows from
    N_MAIN on are w2's, read with x + xlo under LO."""
    _gdc_launch(LAUNCH)
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = pid_k * K_SPLIT + tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    if (
        TWO_W and pid_n * BLOCK_N >= N_MAIN
    ):  # (a tile is all one weight's: N_MAIN % BLOCK_N == 0)
        w_ptrs = w2_ptr + (offs_n - N_MAIN)[:, None] * stride_w2 + offs_k[None, :]
    else:
        w_ptrs = w_ptr + offs_n[:, None] * stride_w + offs_k[None, :]
    x_ptrs = x_ptr + offs_m[:, None] * stride_x + offs_k[None, :]
    _gdc_wait(WAIT)
    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    if LO and pid_n * BLOCK_N >= N_MAIN:
        xl_ptrs = xlo_ptr + offs_m[:, None] * stride_x + offs_k[None, :]
        for _ in range(0, K_SPLIT, BLOCK_K):
            w = tl.load(w_ptrs, eviction_policy="evict_first")
            acc = _mm_dot(
                w, tl.load(x_ptrs, mask=m_mask[:, None], other=0.0), acc, INTERP
            )
            acc = _mm_dot(
                w, tl.load(xl_ptrs, mask=m_mask[:, None], other=0.0), acc, INTERP
            )
            w_ptrs += BLOCK_K
            x_ptrs += BLOCK_K
            xl_ptrs += BLOCK_K
    else:
        for _ in range(0, K_SPLIT, BLOCK_K):
            w = tl.load(w_ptrs, eviction_policy="evict_first")
            x = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
            acc = _mm_dot(w, x, acc, INTERP)
            w_ptrs += BLOCK_K
            x_ptrs += BLOCK_K
    if (
        ZR > 1
    ):  # (after the wait: its memory may have been a predecessor's)
        for r in tl.static_range(ZR):
            if r != rank and pid_k == r % SPLIT_K:
                _mm_zero(
                    pid_n,
                    offs_n,
                    offs_m,
                    m_mask,
                    N,
                    N_MAIN,
                    out_ptr,
                    stride_out,
                    (r - rank) * chunk,
                    BLOCK_N,
                    BLOCK_M,
                    EPI,
                )
    if SPLIT_K == 1:
        _mm_epilogue(
            acc,
            pid_n,
            offs_n,
            offs_m,
            m_mask,
            N,
            N_MAIN,
            out_ptr,
            out2_ptr,
            stride_out,
            stride_out2,
            BLOCK_N,
            BLOCK_M,
            EPI,
        )
    else:
        # Partials in ws[SPLIT_K, tiles_m * BLOCK_M, N]; a tile's last CTA sums them and resets its counter.
        rows = tl.num_programs(2) * BLOCK_M
        ws_tile = ws_ptr + (offs_m[None, :] * N + offs_n[:, None])
        tl.store(ws_tile + pid_k * rows * N, acc)
        tl.debug_barrier()
        tile = pid_m * tl.num_programs(0) + pid_n
        arrived = tl.atomic_add(cnt_ptr + tile, 1, sem="acq_rel")
        if arrived == SPLIT_K - 1:
            total = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
            for s in range(SPLIT_K):
                total += tl.load(ws_tile + s * rows * N, cache_modifier=".cg")
            _mm_epilogue(
                total,
                pid_n,
                offs_n,
                offs_m,
                m_mask,
                N,
                N_MAIN,
                out_ptr,
                out2_ptr,
                stride_out,
                stride_out2,
                BLOCK_N,
                BLOCK_M,
                EPI,
            )
            tl.atomic_xchg(cnt_ptr + tile, 0)  # ready for the next call


def mm_fits(
    m: int, k: int, n: int, cfg: Tuple[int, ...], ws_floats: int, counters: int
) -> bool:
    """Whether mm() can run this shape with this config and workspace."""
    block_n, block_k, split_k = cfg[:3]
    block_m = max(16, min(triton.next_power_of_2(m), 128))
    tiles_m = triton.cdiv(m, block_m)
    if k % split_k or (k // split_k) % block_k or n % block_n:
        return False
    if split_k > 1 and (
        split_k * tiles_m * block_m * n > ws_floats
        or tiles_m * (n // block_n) > counters
    ):
        return False
    return True


def mm(
    x: torch.Tensor,
    w: torch.Tensor,
    out: torch.Tensor,
    cfg: Tuple[int, ...],
    ws: torch.Tensor,
    cnt: torch.Tensor,
    *,
    w2: Optional[torch.Tensor] = None,
    out2: Optional[torch.Tensor] = None,
    epi: int = 0,
    xlo: Optional[torch.Tensor] = None,
    wait: bool = True,
    launch: bool = True,
    pdl: bool = True,
    ranks: int = 0,
    rank: int = 0,
) -> torch.Tensor:
    """out = x @ w.T; with w2 (the router's hi / lo rows) EPI 2 also writes their FP32 pair sums to out2, EPI 3 as three
    exact BF16 planes in out[:, n_main:]. ranks > 1: out is our chunk of a padded all-reduce buffer; zeroes the rest."""
    pdl = pdl and not INTERPRET  # (the interpreter has no griddepcontrol)
    block_n, block_k, split_k, warps, stages = cfg[:5]
    m, k = x.shape
    n_main = w.shape[0]
    n = n_main + (w2.shape[0] if w2 is not None else 0)
    assert mm_fits(m, k, n, cfg, ws.numel(), cnt.numel()) and n_main % block_n == 0, (
        m,
        k,
        n,
        cfg,
    )
    assert w2 is None or (epi in (2, 3) and w2.shape[1] == k and w2.stride(1) == 1)
    assert epi != 3 or out.shape[1] == n_main + 3 * (n - n_main) // 2
    assert xlo is None or (
        w2 is not None and xlo.shape == x.shape and xlo.stride() == x.stride()
    )
    assert ranks <= 1 or (
        0 <= rank < ranks
        and out.stride(0) == ranks * out.shape[1]
        and out.stride(1) == 1
    )
    block_m = max(16, min(triton.next_power_of_2(m), 128))
    grid = (n // block_n, split_k, triton.cdiv(m, block_m))
    o2 = out2 if out2 is not None else out
    w2_ = w2 if w2 is not None else w
    _mm_kernel[grid](
        x,
        w,
        w2_,
        out,
        o2,
        ws,
        cnt,
        xlo if xlo is not None else x,
        m,
        n,
        n_main,
        x.stride(0),
        w.stride(0),
        w2_.stride(0),
        out.stride(0),
        o2.stride(0),
        rank,
        out.shape[1],
        K_SPLIT=k // split_k,
        SPLIT_K=split_k,
        BLOCK_N=block_n,
        BLOCK_M=block_m,
        BLOCK_K=block_k,
        EPI=epi,
        TWO_W=w2 is not None,
        WAIT=wait and pdl,
        LAUNCH=launch and pdl,
        INTERP=INTERPRET,
        LO=xlo is not None,
        ZR=ranks if ranks > 1 else 0,
        num_warps=warps,
        num_stages=stages,
        **_pdl_kw(pdl and wait),
    )
    return out


@triton.jit
def _boundary_kernel(
    branch_ptr,
    stream_ptr,
    alpha_ptr,
    beta_ptr,
    wpost_ptr,
    wpre_ptr,
    stream_out_ptr,
    out_ptr,
    lo_ptr,
    NB,
    stride_b,
    post_eps,
    pre_eps,
    H: tl.constexpr,
    POST_SCALE: tl.constexpr,
    STREAM_EARLY: tl.constexpr,
    WAIT: tl.constexpr,
    LAUNCH: tl.constexpr,
    LO: tl.constexpr,
    LATE: tl.constexpr,
):
    """FusedPostNormResidualPreNorm for one token (fused_norm_residual.py's Triton kernel, channel-wise gate): s' =
    alpha s + beta bf16(postnorm(branch)) in FP32, out = bf16(v), v = rmsnorm(s') w_pre; POST_SCALE: the branch times
    its norm weight, rounded to BF16, then normalized. STREAM_EARLY: s read before the wait (no kernel since the last
    wait wrote it); LO 1: lo = bf16(v - out), LO 2: lo = v (stock's FP32 router input); LATE: weights loaded at use."""
    _gdc_launch(LAUNCH)
    row = tl.program_id(0)
    offs = tl.arange(0, H)
    if not LATE:
        alpha = tl.load(alpha_ptr + offs)
        beta = tl.load(beta_ptr + offs)
        wpre = tl.load(wpre_ptr + offs).to(tl.float32)
    if STREAM_EARLY:
        s = tl.load(stream_ptr + row * H + offs)
        _gdc_wait(WAIT)
    else:
        _gdc_wait(WAIT)
        s = tl.load(stream_ptr + row * H + offs)
    b = tl.load(branch_ptr + row * stride_b + offs, mask=offs < NB, other=0.0).to(
        tl.float32
    )
    if POST_SCALE:
        wpost = tl.load(wpost_ptr + offs).to(tl.float32)
        b = (b * wpost).to(tl.bfloat16).to(tl.float32)
    r1 = tl.rsqrt(tl.sum(b * b, axis=0) / H + post_eps)
    if LATE:
        alpha = tl.load(alpha_ptr + offs)
        beta = tl.load(beta_ptr + offs)
    s = alpha * s + beta * (b * r1).to(tl.bfloat16).to(tl.float32)
    tl.store(stream_out_ptr + row * H + offs, s)
    r2 = tl.rsqrt(tl.sum(s * s, axis=0) / H + pre_eps)
    if LATE:
        wpre = tl.load(wpre_ptr + offs).to(tl.float32)
    v = s * r2 * wpre
    out = v.to(tl.bfloat16)
    tl.store(out_ptr + row * H + offs, out)
    if LO == 1:
        tl.store(lo_ptr + row * H + offs, (v - out.to(tl.float32)).to(tl.bfloat16))
    elif LO == 2:
        tl.store(lo_ptr + row * H + offs, v)


def boundary(
    branch: torch.Tensor,
    stream: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    wpost: Optional[torch.Tensor],
    wpre: torch.Tensor,
    post_eps: float,
    pre_eps: float,
    stream_out: torch.Tensor,
    out: torch.Tensor,
    *,
    post_scale: bool,
    stream_early: bool = False,
    warps: int = 16,
    wait: bool = True,
    launch: bool = True,
    pdl: bool = True,
    lo: Optional[torch.Tensor] = None,
    late: bool = False,
) -> None:
    """_boundary_kernel over branch [T, NB <= H] and stream [T, H] with stock's cached _cc_* weights."""
    pdl = pdl and not INTERPRET
    tokens, h = stream.shape
    _boundary_kernel[(tokens,)](
        branch,
        stream,
        alpha,
        beta,
        wpost if wpost is not None else wpre,
        wpre,
        stream_out,
        out,
        lo if lo is not None else out,
        branch.shape[1],
        branch.stride(0),
        post_eps,
        pre_eps,
        H=h,
        POST_SCALE=post_scale,
        STREAM_EARLY=stream_early and wait and pdl,
        WAIT=wait and pdl,
        LAUNCH=launch and pdl,
        LO=0 if lo is None else 1 if lo.dtype == torch.bfloat16 else 2,
        LATE=late,
        num_warps=warps,
        **_pdl_kw(pdl and wait),
    )


@triton.jit
def _route_norm_kernel(
    logit_ptr,
    bias_ptr,
    p_ptr,
    wn_ptr,
    ids_ptr,
    wts_ptr,
    x_ptr,
    stride_l,
    stride_p,
    mult,
    div_eps,
    eps,
    NE: tl.constexpr,
    D: tl.constexpr,
    TOPK: tl.constexpr,
    PAIRS: tl.constexpr,
    WAIT: tl.constexpr,
    LAUNCH: tl.constexpr,
    CH: tl.constexpr,
    CW: tl.constexpr,
):
    """For one token: FusedMuseSparkRouting (sigmoid(logits mult), the top TOPK by score + bias as repeated argmax
    picks them, the picked scores over their sum + div_eps) and the pre-expert RMSNorm of the pooler's BF16 row."""
    _gdc_launch(LAUNCH)
    t = tl.program_id(0)
    e = tl.arange(0, NE)
    offs = tl.arange(0, D)
    bias = tl.load(bias_ptr + e)
    wn = tl.load(wn_ptr + offs).to(tl.float32)
    _gdc_wait(WAIT)
    if CH > 0:
        epc: tl.constexpr = NE * CH // D  # (the experts a chunk)
        lp = p_ptr + t * stride_p + (e // epc) * CW + CH + e % epc
        logits = (
            tl.load(lp).to(tl.float32) + tl.load(lp + epc).to(tl.float32)
        ) + tl.load(lp + 2 * epc).to(tl.float32)
        p = tl.load(p_ptr + t * stride_p + (offs // CH) * CW + offs % CH).to(tl.float32)
    else:
        if PAIRS:
            logits = tl.load(logit_ptr + t * stride_l + 2 * e) + tl.load(
                logit_ptr + t * stride_l + 2 * e + 1
            )
        else:
            logits = tl.load(logit_ptr + t * stride_l + e)
        p = tl.load(p_ptr + t * stride_p + offs).to(tl.bfloat16).to(tl.float32)
    scores = tl.sigmoid(logits * mult)
    biased = scores + bias
    kk = tl.arange(0, TOPK)
    ids = tl.zeros((TOPK,), dtype=tl.int32)
    picked = tl.zeros((TOPK,), dtype=tl.float32)
    total = 0.0  # the picked scores summed in pick order, as stock's routing.cuh does: weights bit-equal to stock's
    for k in tl.static_range(TOPK):
        idx = tl.argmax(biased, axis=0)
        hit = e == idx
        score = tl.sum(tl.where(hit, scores, 0.0), axis=0)  # (exact: one non-zero term)
        picked = tl.where(kk == k, score, picked)
        total = total + score
        ids = tl.where(kk == k, idx, ids)
        biased = tl.where(hit, -float("inf"), biased)
    inv = 1.0 / (total + div_eps)
    tl.store(ids_ptr + t * TOPK + kk, ids)
    tl.store(wts_ptr + t * TOPK + kk, picked * inv)
    r = tl.rsqrt(tl.sum(p * p, axis=0) / D + eps)
    tl.store(x_ptr + t * D + offs, (p * r * wn).to(tl.bfloat16))


def route_norm(
    logits: torch.Tensor,
    bias: torch.Tensor,
    p: torch.Tensor,
    wn: torch.Tensor,
    ids: torch.Tensor,
    wts: torch.Tensor,
    x_out: torch.Tensor,
    mult: float,
    div_eps: float,
    eps: float,
    *,
    pairs: bool = False,
    chunk: int = 0,
    warps: int = 8,
    wait: bool = True,
    launch: bool = True,
    pdl: bool = True,
) -> None:
    """logits (or hi / lo pairs) and the pooler's output p -> ids [T, 8] (global expert ids), wts [T, 8], x_out (the
    experts' input); chunk > 0: the logits are in p, as mm's EPI 3 planes."""
    pdl = pdl and not INTERPRET
    tokens, d = p.shape[0], wn.shape[0]
    ne, top_k = bias.shape[0], ids.shape[1]
    ch = d * chunk // p.shape[1] if chunk else 0  # (p's columns a chunk)
    assert not chunk or (p.shape[1] % chunk == 0 and chunk == ch + 3 * ne * ch // d), (
        p.shape,
        chunk,
    )
    lg = p if chunk else logits
    _route_norm_kernel[(tokens,)](
        lg,
        bias,
        p,
        wn,
        ids,
        wts,
        x_out,
        lg.stride(0),
        p.stride(0),
        mult,
        div_eps,
        eps,
        NE=ne,
        D=d,
        TOPK=top_k,
        PAIRS=pairs,
        WAIT=wait and pdl,
        LAUNCH=launch and pdl,
        CH=ch,
        CW=chunk,
        num_warps=warps,
        **_pdl_kw(pdl and wait),
    )


def _pdl_kw(on: bool) -> dict:
    """launch_pdl: the kernel may start before its predecessor ends (it waits before reading)."""
    return {"launch_pdl": True} if on else {}
