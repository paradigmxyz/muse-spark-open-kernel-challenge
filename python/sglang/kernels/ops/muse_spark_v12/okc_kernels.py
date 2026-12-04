"""OKC submission kernels: the muse_bf16_proj split-K/two-stage projection
family (1.146x scored on the kernel problem) and the fused BF16 hi+lo router,
dispatched at small token counts where they beat cuBLAS. Big shapes keep the
stock cuBLAS path."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

ROUTER_N = 256
ROUTER_K = 8192


@triton.jit
def _proj_kernel(
    X, W, Y, M, N, K,
    stride_xm, stride_wn, stride_wk, stride_ym,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    EVEN_N: tl.constexpr, EVEN_K: tl.constexpr,
):
    """Y[:M, :N] = X @ W[:N].T; one program per n-tile, k-loop pipelined."""
    pid = tl.program_id(0)
    rm = tl.arange(0, BLOCK_M)
    rn = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mmask = rm[:, None] < M
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        if EVEN_K:
            x = tl.load(X + rm[:, None] * stride_xm + rk[None, :], mask=mmask, other=0.0)
        else:
            x = tl.load(X + rm[:, None] * stride_xm + rk[None, :],
                        mask=mmask & (rk < K)[None, :], other=0.0)
        if EVEN_N and EVEN_K:
            w = tl.load(W + rn[:, None] * stride_wn + rk[None, :] * stride_wk)
        else:
            w = tl.load(W + rn[:, None] * stride_wn + rk[None, :] * stride_wk,
                        mask=(rn < N)[:, None] & (rk < K)[None, :], other=0.0)
        acc = tl.dot(x, tl.trans(w), acc)
    if EVEN_N:
        tl.store(Y + rm[:, None] * stride_ym + rn[None, :],
                 acc.to(Y.dtype.element_ty), mask=mmask)
    else:
        tl.store(Y + rm[:, None] * stride_ym + rn[None, :],
                 acc.to(Y.dtype.element_ty), mask=mmask & (rn < N)[None, :])


@triton.jit
def _proj_splitk(
    X, W, P, M, N, K,
    stride_xm, stride_wn, stride_wk, stride_p,
    CHUNK: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr, NTILES: tl.constexpr, NSPLIT: tl.constexpr,
    EVEN_N: tl.constexpr, EVEN_K: tl.constexpr,
):
    """P[pid_k, :M, :N] = X @ W[:N].T over k-chunk pid_k and m-tile pid_m."""
    pid = tl.program_id(0)
    pid_m = pid // (NTILES * NSPLIT)
    rest = pid % (NTILES * NSPLIT)
    pid_n = rest % NTILES
    pid_k = rest // NTILES
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mmask = rows[:, None] < M
    nmask = rn < N
    k_base = pid_k * CHUNK
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, CHUNK, BLOCK_K):
        rk = k_base + k0 + tl.arange(0, BLOCK_K)
        if EVEN_K:
            x = tl.load(X + rows[:, None] * stride_xm + rk[None, :], mask=mmask, other=0.0)
            w = tl.load(W + rn[:, None] * stride_wn + rk[None, :] * stride_wk)
        else:
            km = rk < K
            x = tl.load(X + rows[:, None] * stride_xm + rk[None, :],
                        mask=mmask & km[None, :], other=0.0)
            w = tl.load(W + rn[:, None] * stride_wn + rk[None, :] * stride_wk,
                        mask=nmask[:, None] & km[None, :], other=0.0)
        acc = tl.dot(x, tl.trans(w), acc)
    if EVEN_N:
        tl.store(P + pid_k * stride_p + rows[:, None] * N + rn[None, :], acc, mask=mmask)
    else:
        tl.store(P + pid_k * stride_p + rows[:, None] * N + rn[None, :], acc,
                 mask=mmask & nmask[None, :])


@triton.jit
def _router_splitk(
    X, WHI, WLO, P, M,
    stride_xm, stride_p,
    K: tl.constexpr, N: tl.constexpr,
    CHUNK: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr, NTILES: tl.constexpr, NSPLIT: tl.constexpr,
):
    """P[pid_k, :M, :N] = X @ (WHI + WLO).T over k-chunk pid_k and m-tile pid_m."""
    pid = tl.program_id(0)
    pid_m = pid // (NTILES * NSPLIT)
    rest = pid % (NTILES * NSPLIT)
    pid_n = rest % NTILES
    pid_k = rest // NTILES
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mmask = rows[:, None] < M
    k_base = pid_k * CHUNK
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, CHUNK, BLOCK_K):
        rk = k_base + k0 + tl.arange(0, BLOCK_K)
        x = tl.load(X + rows[:, None] * stride_xm + rk[None, :], mask=mmask, other=0.0)
        hi = tl.load(WHI + rn[:, None] * K + rk[None, :])
        lo = tl.load(WLO + rn[:, None] * K + rk[None, :])
        acc = tl.dot(x, tl.trans(hi), acc)
        acc = tl.dot(x, tl.trans(lo), acc)
    tl.store(P + pid_k * stride_p + rows[:, None] * N + rn[None, :], acc,
             mask=mmask)


@triton.jit
def _fold(
    P, Y, N, stride_p, stride_ym,
    NTILES: tl.constexpr, BLOCK_N: tl.constexpr, NSPLIT: tl.constexpr,
):
    """Y[row, rn] = sum_sk P[sk, row, rn]; one program per (row, n-tile)."""
    pid = tl.program_id(0)
    row = pid // NTILES
    rn = (pid % NTILES) * BLOCK_N + tl.arange(0, BLOCK_N)
    nmask = rn < N
    acc = tl.load(P + 0 * stride_p + row * N + rn, mask=nmask, other=0.0)
    for sk in tl.static_range(1, NSPLIT):
        acc += tl.load(P + sk * stride_p + row * N + rn, mask=nmask, other=0.0)
    tl.store(Y + row * stride_ym + rn, acc.to(Y.dtype.element_ty), mask=nmask)


_SMALL_M_MAX = 32
_DIRECT_CFG = {
    "o": (32, 128, 4, 5),
    "o_m32": (64, 128, 8, 4),
    "unpooler": (32, 128, 4, 5),
}
_SPLITK_CFG = {
    "qkv_gate": (32, 4, 128, 4, 5),
    "pooler": (32, 2, 128, 4, 5),
    "unpooler_sliced": (32, 8, 128, 4, 4),
}
_FOLD_BN = 128


def _dense(x, w, layer, m, n, k, out=None):
    """The bf16_proj v11 dispatch, on [n, k] weights; may write into a strided
    `out` view (used to skip the unpooler slice's pad copy)."""
    if m <= 2:
        # T=1 layers: with a cold L2 the split-K partials cost more than they
        # fill; cuBLAS measured ahead at decode 1 on H200.
        if out is not None:
            out.copy_(F.linear(x, w))
            return out
        return F.linear(x, w)
    if m > _SMALL_M_MAX:
        if out is not None:
            torch.mm(x, w.t(), out=out)
            return out
        return F.linear(x, w)
    # m=32 dense shapes measured below cuBLAS parity on H200
    # (qkv 0.896x, o 0.973x, unpooler 0.996x) -- route to cuBLAS
    if m > 16 and layer in ("qkv_gate", "o", "unpooler") and n > 1024:
        if out is not None:
            torch.mm(x, w.t(), out=out)
            return out
        return F.linear(x, w)
    if layer == "qkv_gate":
        cfg = _SPLITK_CFG["qkv_gate"]
    elif layer == "o":
        if m <= 16:
            bn, bk, warps, stages = _DIRECT_CFG["o"]
            bm = 16
            y = torch.empty((m, n), dtype=x.dtype, device=x.device)
            _proj_kernel[(triton.cdiv(n, bn),)](
                x, w, y, m, n, k,
                x.stride(0), w.stride(0), w.stride(1), y.stride(0),
                BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
                EVEN_N=n % bn == 0, EVEN_K=k % bk == 0,
                num_warps=warps, num_stages=stages,
            )
            return y
        bn, bk, warps, stages = _DIRECT_CFG["o_m32"]
        bm = 32
        y = torch.empty((m, n), dtype=x.dtype, device=x.device)
        _proj_kernel[(triton.cdiv(n, bn),)](
            x, w, y, m, n, k,
            x.stride(0), w.stride(0), w.stride(1), y.stride(0),
            BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
            EVEN_N=n % bn == 0, EVEN_K=k % bk == 0,
            num_warps=warps, num_stages=stages,
        )
        return y
    elif layer == "pooler":
        cfg = _SPLITK_CFG["pooler"]
    else:  # unpooler
        if n <= 1024:
            cfg = _SPLITK_CFG["unpooler_sliced"]
        else:
            bn, bk, warps, stages = _DIRECT_CFG["unpooler"]
            bm = 16 if m <= 16 else 32
            y = torch.empty((m, n), dtype=x.dtype, device=x.device)
            _proj_kernel[(triton.cdiv(n, bn),)](
                x, w, y, m, n, k,
                x.stride(0), w.stride(0), w.stride(1), y.stride(0),
                BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
                EVEN_N=n % bn == 0, EVEN_K=k % bk == 0,
                num_warps=warps, num_stages=stages,
            )
            return y
    bn, sk, bk, warps, stages = cfg
    chunk = triton.cdiv(k, sk)
    bm = 16 if m <= 16 else 32
    ntiles = triton.cdiv(n, bn)
    grid = ntiles * sk * triton.cdiv(m, bm)
    p = torch.empty((sk, m, n), dtype=torch.float32, device=x.device)
    _proj_splitk[(grid,)](
        x, w, p, m, n, k,
        x.stride(0), w.stride(0), w.stride(1), p.stride(0),
        CHUNK=chunk, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
        NTILES=ntiles, NSPLIT=sk,
        EVEN_N=n % bn == 0,
        EVEN_K=n % bn == 0 and k % sk == 0 and (k // sk) % bk == 0,
        num_warps=warps, num_stages=stages,
    )
    if out is not None:
        y = out
    else:
        y = torch.empty((m, n), dtype=x.dtype, device=x.device)
    ftiles = triton.cdiv(n, _FOLD_BN)
    _fold[(m * ftiles,)](p, y, n, p.stride(0), y.stride(0),
                         NTILES=ftiles, BLOCK_N=_FOLD_BN, NSPLIT=sk, num_warps=1)
    return y


def _router(x, state):
    m = x.shape[0]
    if m <= 32:
        bm = 16 if m <= 16 else 32
        return _router_run(x, m, state, bm, sk=8, bk=128, warps=4, stages=4)
    if m <= 128:
        return _router_run(x, m, state, 128, sk=8, bk=128, warps=4, stages=4)
    return _router_run(x, m, state, 256, sk=8, bk=64, warps=4, stages=3)


def _router_run(x, m, state, bm, sk, bk, warps, stages):
    chunk = triton.cdiv(ROUTER_K, sk)
    ntiles = ROUTER_N // 16
    p = torch.empty((sk, m, ROUTER_N), dtype=torch.float32, device=x.device)
    _router_splitk[(ntiles * sk * triton.cdiv(m, bm),)](
        x, state["router_hi"], state["router_lo"], p, m,
        x.stride(0), p.stride(0),
        K=ROUTER_K, N=ROUTER_N,
        CHUNK=chunk, BLOCK_M=bm, BLOCK_N=16, BLOCK_K=bk,
        NTILES=ntiles, NSPLIT=sk, num_warps=warps, num_stages=stages,
    )
    y = torch.empty((m, ROUTER_N), dtype=torch.float32, device=x.device)
    ftiles = ROUTER_N // _FOLD_BN
    _fold[(m * ftiles,)](p, y, ROUTER_N, p.stride(0), y.stride(0),
                         NTILES=ftiles, BLOCK_N=_FOLD_BN, NSPLIT=sk, num_warps=1)
    return y




# Shape-keyed layer table for Muse Spark Open's per-GPU dense projections.
_SHAPE_LAYER = {
    (2304, 8192): "qkv_gate",
    (8192, 1024): "o",
    (4096, 8192): "pooler",
    (8192, 4096): "unpooler",
    (1024, 4096): "unpooler",  # the 1/8 slice at up to 8 tokens
}


def okc_dense_small(x, weight, bias=None):
    """Our split-K/two-stage projections at decode sizes; None to fall through."""
    if bias is not None or x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return None
    if x.dim() != 2:
        # reshape, not view: a non-contiguous activation (e.g. a slice) must not
        # raise here, and the copy is bounded by the m<=32 shapes above.
        x2 = x.reshape(-1, x.shape[-1])
    else:
        x2 = x
    m, k = x2.shape
    n = weight.shape[0]
    if m > 32 or weight.shape[1] != k:
        return None
    layer = _SHAPE_LAYER.get((n, k))
    if layer is None:
        return None
    out = _dense(x2, weight, layer, m, n, k)
    return out.view(*x.shape[:-1], n)


_ROUTER_CACHE = {}


def okc_router(x, w32):
    """Fused BF16 hi+lo split-K router (fp32 out) for the FP32 router weight."""
    # The split-K kernel indexes rows by x.stride(0), so only a 2D contiguous
    # input is safe; anything else falls back to the stock matmul.
    if x.dim() != 2 or not x.is_contiguous():
        return None
    # The split-K kernel indexes rows by x.stride(0), so only a 2D contiguous
    # input is safe; anything else falls back to the stock matmul.
    if x.dim() != 2 or not x.is_contiguous():
        return None
    # Only BF16 activations: tl.dot needs both operands in one dtype, and
    # quantizing an FP32 activation to BF16 on the way in would drop below the
    # TF32 GEMM stock runs there.
    if x.dtype != torch.bfloat16 or x.dim() != 2 or not x.is_contiguous():
        return None
    m = x.shape[0]
    if m > 32 or w32.dtype != torch.float32:
        return None
    key = w32.data_ptr()
    st = _ROUTER_CACHE.get(key)
    if st is None or st[0] is not w32 or st[1] != w32._version:
        hi = w32.to(torch.bfloat16)
        lo = (w32 - hi.float()).to(torch.bfloat16)
        st = (w32, w32._version, {"router_hi": hi, "router_lo": lo})
        _ROUTER_CACHE[key] = st
    return _router(x, st[2])



@triton.jit
def _cast_qkv_fp8(Q, K, QKV_V, Q8, K8, V8, k_scale, v_scale, v_col0,
                  HQD: tl.constexpr, KVD: tl.constexpr, QKV_ROW: tl.constexpr,
                  SCALED: tl.constexpr):
    """All three FP8 casts in one launch (q, k, v). V reads its slice of the
    fused qkv rows (stride QKV_ROW, offset v_col0). Saves ~2 launch overheads
    per attention layer per decode step."""
    t = tl.program_id(0)
    rq = tl.arange(0, HQD)
    q = tl.load(Q + t * HQD + rq).to(tl.float32)
    tl.store(Q8 + t * HQD + rq, q.to(tl.float8e4nv))
    rk = tl.arange(0, KVD)
    k = tl.load(K + t * KVD + rk).to(tl.float32)
    if SCALED:
        k = k / k_scale
    tl.store(K8 + t * KVD + rk, k.to(tl.float8e4nv))
    v = tl.load(QKV_V + t * QKV_ROW + v_col0 + rk).to(tl.float32)
    if SCALED:
        v = v / v_scale
    tl.store(V8 + t * KVD + rk, v.to(tl.float8e4nv))


@triton.jit
def _store_kv(
    QKV, POS, CLOC, K_CACHE, V_CACHE, COS_SIN,
    kv_scale,
    L, HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
    SCALED: tl.constexpr,
):
    """Per (token, kv head): norm + RoPE the key, cast the value, store both
    as E4M3. Runs before any attention program, so verify blocks can read the
    block's own rows safely."""
    pid = tl.program_id(0)
    token = pid // HKV
    kvh = pid % HKV
    p = tl.load(POS + token)
    rh = tl.arange(0, D // 2)
    rd = tl.arange(0, D)
    k_base = QKV + token * ((2 * HQ + 2 * HKV) * D) + (HQ + kvh) * D
    ke = tl.load(k_base + 2 * rh).to(tl.float32)
    ko = tl.load(k_base + 2 * rh + 1).to(tl.float32)
    ks = tl.rsqrt((tl.sum(ke * ke) + tl.sum(ko * ko)) / D + 1e-5)
    # Stock order: the BF16-rounded normalized row feeds RoPE, and the roped
    # row is BF16-rounded again before the FP8 store (fused_qk_norm's chain).
    ke = (ke * ks).to(tl.bfloat16).to(tl.float32)
    ko = (ko * ks).to(tl.bfloat16).to(tl.float32)
    cos = tl.load(COS_SIN + p * D + rh)
    sin = tl.load(COS_SIN + p * D + D // 2 + rh)
    ke, ko = ke * cos - ko * sin, ke * sin + ko * cos
    k = tl.reshape(tl.join(ke, ko), (D,)).to(tl.bfloat16).to(tl.float32)
    row = tl.load(CLOC + token)
    # Slot 0 is stock's CUDA-graph padding row: fused_qk_norm skips it, so
    # writing there would make the cache differ on exactly one row.
    if row != 0:
        kc = K_CACHE + (row * HKV + kvh) * D + rd
        vc = V_CACHE + (row * HKV + kvh) * D + rd
        v_off = QKV + token * ((2 * HQ + 2 * HKV) * D) + (HQ + HKV + kvh) * D + rd
        v = tl.load(v_off).to(tl.float32)
        # Stock's fused_qk_norm clamps to the E4M3 range before the FP8 store
        # (FP8_E4M3_MAX = 448); saturating instead of overflowing to NaN
        # matters for V, which is the raw projection output, not a normed row.
        if SCALED:
            tl.store(kc, tl.minimum(tl.maximum(k / kv_scale, -448.0), 448.0).to(tl.float8e4nv))
            tl.store(vc, tl.minimum(tl.maximum(v / kv_scale, -448.0), 448.0).to(tl.float8e4nv))
        else:
            tl.store(kc, tl.minimum(tl.maximum(k, -448.0), 448.0).to(tl.float8e4nv))
            tl.store(vc, tl.minimum(tl.maximum(v, -448.0), 448.0).to(tl.float8e4nv))


@triton.jit
def _fused_sliding_attn(
    QKV, POS, CLOC, K_CACHE, V_CACHE, PAGE_TABLE, COS_SIN,
    P_ACC, P_M, P_L, OUT,
    kv_scale, page_stride,
    qk_factor, sm_scale,
    L, HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
    PAGE: tl.constexpr, WINDOW: tl.constexpr, SCALED: tl.constexpr,
    GROUP: tl.constexpr, BLOCK_Q: tl.constexpr, BK: tl.constexpr,
    SPLITS: tl.constexpr,
):
    """Split s of (token, kv head): norm + RoPE + FP8 store (split 0 only),
    then its window chunk's online-softmax partials."""
    pid = tl.program_id(0)
    split = pid % SPLITS
    tk = pid // SPLITS
    token = tk // HKV
    kvh = tk % HKV
    b = token // L
    p = tl.load(POS + token)

    # --- norm (+ scale) the query group; RoPE from the table.
    rh = tl.arange(0, D // 2)
    rqh = tl.arange(0, BLOCK_Q)
    qmask = rqh[:, None] < GROUP
    q_base = QKV + token * ((2 * HQ + 2 * HKV) * D) + kvh * GROUP * D + rqh[:, None] * D
    qe = tl.load(q_base + (2 * rh)[None, :], mask=qmask, other=0.0).to(tl.float32)
    qo = tl.load(q_base + (2 * rh + 1)[None, :], mask=qmask, other=0.0).to(tl.float32)
    ss = (tl.sum(qe * qe, 1) + tl.sum(qo * qo, 1)) / D + 1e-5
    # Stock order: qk_scale_factor stays OUT of q; norm -> BF16 -> RoPE ->
    # BF16 -> FP8(E4M3), exactly the fused_qk_norm + FA3 rounding chain. The
    # factor is folded into the score scale instead (FP8(q*s) != FP8(q)*s).
    qe = (qe * tl.rsqrt(ss)[:, None]).to(tl.bfloat16).to(tl.float32)
    qo = (qo * tl.rsqrt(ss)[:, None]).to(tl.bfloat16).to(tl.float32)
    cos = tl.load(COS_SIN + p * D + rh)
    sin = tl.load(COS_SIN + p * D + D // 2 + rh)
    qe, qo = qe * cos[None, :] - qo * sin[None, :], qe * sin[None, :] + qo * cos[None, :]
    q = tl.reshape(tl.join(qe, qo), (BLOCK_Q, D)).to(tl.bfloat16).to(tl.float32)
    # E4M3 rounding with stock's saturation, as the fused_qk_norm kernel does.
    q = tl.minimum(tl.maximum(q, -448.0), 448.0).to(tl.float8e4nv)
    q = q.to(tl.float32).to(tl.bfloat16)
    rd = tl.arange(0, D)

    # --- this split's chunk of the window; every row was written by _store_kv.
    lo = p - (WINDOW - 1)
    lo_pos = tl.where(lo > 0, lo, 0)
    n_keys = p - lo_pos + 1
    CH: tl.constexpr = (WINDOW + SPLITS - 1) // SPLITS
    c_start = split * CH
    c_end = tl.minimum(c_start + CH, n_keys)
    rd = tl.arange(0, D)
    rk = tl.arange(0, BK)
    m_i = tl.full((BLOCK_Q,), float("-inf"), tl.float32)
    l_i = tl.zeros((BLOCK_Q,), tl.float32)
    acc = tl.zeros((BLOCK_Q, D), tl.float32)
    for c0 in range(c_start, c_end, BK):
        t = lo_pos + c0 + rk
        # Also bound by the table's width: a narrow table must not be indexed
        # past its rows (the resolver normally refuses that case already).
        valid = (t <= p) & (t < page_stride)
        rows = tl.load(PAGE_TABLE + b * page_stride + t // PAGE,
                       mask=valid, other=0) * PAGE + t % PAGE
        kt = tl.load(K_CACHE + (rows[:, None] * HKV + kvh) * D + rd[None, :],
                     mask=valid[:, None], other=0.0).to(tl.float32)
        vt = tl.load(V_CACHE + (rows[:, None] * HKV + kvh) * D + rd[None, :],
                     mask=valid[:, None], other=0.0).to(tl.float32)
        if SCALED:
            kt = kt * kv_scale
            vt = vt * kv_scale
        scores = tl.dot(q, tl.trans(kt.to(tl.bfloat16))) * (qk_factor * sm_scale)
        scores = tl.where(valid[None, :], scores, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(scores, 1))
        alpha = tl.exp(m_i - m_new)
        p_att = tl.exp(scores - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p_att, 1)
        acc = acc * alpha[:, None] + tl.dot(p_att.to(tl.bfloat16), vt.to(tl.bfloat16))
        m_i = m_new
    if SPLITS == 1:
        out = (acc / l_i[:, None]).to(tl.bfloat16).to(tl.float32)
        out = out * tl.rsqrt(tl.sum(out * out, 1)[:, None] / D + 1e-5)
        g_off = QKV + token * ((2 * HQ + 2 * HKV) * D) + (HQ + 2 * HKV) * D \
            + kvh * GROUP * D + rqh[:, None] * D + rd[None, :]
        gate = tl.load(g_off, mask=qmask, other=0.0).to(tl.float32)
        o = (out * tl.sigmoid(gate)).to(tl.bfloat16)
        tl.store(OUT + token * (HQ * D) + kvh * GROUP * D + rqh[:, None] * D + rd[None, :],
                 o, mask=qmask)
        return
    tl.store(P_ACC + pid * (BLOCK_Q * D) + rqh[:, None] * D + rd[None, :], acc)
    tl.store(P_M + pid * BLOCK_Q + rqh, m_i)
    tl.store(P_L + pid * BLOCK_Q + rqh, l_i)


@triton.jit
def _merge_gate(
    P_ACC, P_M, P_L, QKV, OUT,
    HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
    GROUP: tl.constexpr, BLOCK_Q: tl.constexpr, SPLITS: tl.constexpr,
):
    """Fold the splits (log-sum-exp), then rms-norm x sigmoid(gate) per head."""
    pid = tl.program_id(0)
    token = pid // HKV
    kvh = pid % HKV
    rqh = tl.arange(0, BLOCK_Q)
    rd = tl.arange(0, D)
    qmask = rqh[:, None] < GROUP

    base = (pid * SPLITS) * BLOCK_Q
    m = tl.load(P_M + base + rqh)
    for s in tl.static_range(1, SPLITS):
        m = tl.maximum(m, tl.load(P_M + (pid * SPLITS + s) * BLOCK_Q + rqh))
    l = tl.zeros((BLOCK_Q,), tl.float32)
    acc = tl.zeros((BLOCK_Q, D), tl.float32)
    for s in tl.static_range(0, SPLITS):
        ms = tl.load(P_M + (pid * SPLITS + s) * BLOCK_Q + rqh)
        ls = tl.load(P_L + (pid * SPLITS + s) * BLOCK_Q + rqh)
        a = tl.load(P_ACC + (pid * SPLITS + s) * (BLOCK_Q * D) + rqh[:, None] * D + rd[None, :])
        w = tl.exp(ms - m)
        l += ls * w
        acc += a * w[:, None]
    out = (acc / l[:, None]).to(tl.bfloat16).to(tl.float32)
    out = out * tl.rsqrt(tl.sum(out * out, 1)[:, None] / D + 1e-5)

    g_off = QKV + token * ((2 * HQ + 2 * HKV) * D) + (HQ + 2 * HKV) * D \
        + kvh * GROUP * D + rqh[:, None] * D + rd[None, :]
    gate = tl.load(g_off, mask=qmask, other=0.0).to(tl.float32)
    o = (out * tl.sigmoid(gate)).to(tl.bfloat16)
    tl.store(OUT + token * (HQ * D) + kvh * GROUP * D + rqh[:, None] * D + rd[None, :],
             o, mask=qmask)




def okc_sliding_attention(qkv, positions, inputs, attn_mod):
    """Fused sliding decode/verify attention over PRE-RESOLVED inputs.

    `inputs` is the model resolver's namespace: k_cache, v_cache, write_locs,
    page_table and seqlens all in ONE index space. The helper never re-derives
    tables from batch metadata (ForwardBatch carries none). Returns the gated
    output [T, q_size], or None when the step's shape is not ours (then the
    stock path runs unchanged). Implementation errors propagate -- unsupported
    configurations must be bypassed by the resolver before any launch."""

    if attn_mod is None or getattr(attn_mod, "rotary_emb", None) is None:
        return None  # full-attention layers keep FA3
    tokens = qkv.shape[0]
    if tokens == 0 or tokens > 32:
        return None
    page_table = inputs.page_table
    seqlens = inputs.seqlens
    if page_table is None or seqlens is None:
        return None
    k_cache2d, v_cache2d, cache_loc = inputs.k_cache, inputs.v_cache, inputs.write_locs
    d = attn_mod.head_dim
    hq = attn_mod.q_size // d
    hkv = attn_mod.kv_size // d
    if d != 64 or hq % hkv != 0:
        return None
    if qkv.shape[-1] != (2 * hq + 2 * hkv) * d:
        return None  # no-gate or fused-variant layouts: keep stock
    batch = page_table.shape[0]
    length = tokens // batch
    if batch * length != tokens or length not in (1, 2, 4, 8):
        return None
    cos_sin = attn_mod.rotary_emb.cos_sin_cache
    if cos_sin.dtype != torch.float32 or cos_sin.shape[-1] != d:
        return None
    # FA3 runs window_size=(sliding_window_size, 0), and the model already
    # subtracted one there, so the reach is sliding_window_size + 1 tokens
    # (2048 for this model). Derive it rather than hardcoding.
    _sw = getattr(getattr(attn_mod, "attn", None), "sliding_window_size", None)
    window = (_sw + 1) if (_sw is not None and _sw > -1) else 2048
    # Stock's own softmax scale: qk_scale_factor folded in, q left unscaled.
    sm_scale = float(getattr(attn_mod.attn, "scaling", d ** -0.5))

    out = torch.empty((tokens, hq * d), dtype=torch.bfloat16, device=qkv.device)
    dev = qkv.device
    group = hq // hkv
    bq = 16
    target = 512 if length == 1 else 1024
    splits = max(1, min(8, target // (tokens * hkv)))
    p_acc = torch.empty((tokens * hkv * splits, bq, d), dtype=torch.float32, device=dev)
    p_m = torch.empty((tokens * hkv * splits, bq), dtype=torch.float32, device=dev)
    p_l = torch.empty((tokens * hkv * splits, bq), dtype=torch.float32, device=dev)
    _store_kv[(tokens * hkv,)](
        qkv, positions, cache_loc,
        k_cache2d.view(-1), v_cache2d.view(-1), cos_sin,
        1.0, L=length, HQ=hq, HKV=hkv, D=d, SCALED=False, num_warps=1,
    )
    _fused_sliding_attn[(tokens * hkv * splits,)](
        qkv, positions, cache_loc,
        k_cache2d.view(-1), v_cache2d.view(-1), page_table, cos_sin,
        p_acc, p_m, p_l, out,
        1.0, page_table.stride(0),
        1.0, sm_scale,
        L=length, HQ=hq, HKV=hkv, D=d,
        PAGE=1, WINDOW=window, SCALED=False,
        GROUP=group, BLOCK_Q=bq, BK=128, SPLITS=splits,
        num_warps=4, num_stages=2,
    )
    if splits > 1:
        _merge_gate[(tokens * hkv,)](p_acc, p_m, p_l, qkv, out,
                                     HQ=hq, HKV=hkv, D=d, GROUP=group,
                                     BLOCK_Q=bq, SPLITS=splits, num_warps=1)
    return out
