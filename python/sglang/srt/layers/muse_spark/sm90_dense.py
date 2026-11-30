"""Small-batch (m <= 32) BF16 GEMMs for Muse Spark projections on sm_90.

m <= 16 qkv/expert-slice shapes use a register-direct GEMV; other PLANS shapes use a
Triton skinny GEMM with fixed-order split-K. run() returns None for unplanned shapes."""

from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)

MAX_M = 32

PLANS = {
    (2304, 8192, 8): (64, 128, 4, 4, 4),
    (2304, 8192, 16): (64, 128, 4, 4, 4),
    (2304, 8192, 32): (64, 128, 2, 4, 6),
    (4096, 8192, 8): (64, 256, 1, 4, 4),
    (4096, 8192, 16): (64, 256, 1, 4, 4),
    (4096, 8192, 32): (64, 256, 1, 4, 4),
    (8192, 1024, 8): (64, 256, 1, 4, 4),
    (8192, 1024, 16): (64, 256, 1, 4, 4),
    (8192, 1024, 32): (64, 128, 1, 4, 4),
    (8192, 4096, 8): (64, 256, 1, 4, 4),
    (8192, 4096, 16): (64, 256, 1, 4, 4),
    (8192, 4096, 32): (64, 128, 1, 4, 4),
    (1024, 4096, 8): (64, 128, 8, 4, 4),
    (1024, 4096, 16): (64, 128, 8, 4, 4),
    (1024, 4096, 32): (32, 128, 4, 4, 4),
    (512, 8192, 8): (32, 128, 8, 4, 4),
    (512, 8192, 16): (32, 128, 16, 4, 4),
    (512, 8192, 32): (32, 128, 8, 4, 4),
}

_K = []
_BUF = {}
_GEMV = []


def _kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def muse_spark_sm90_dense_skinny(
        x_ptr,
        w_ptr,
        out_ptr,
        add_ptr,
        ws_ptr,
        cnt_ptr,
        M,
        N,
        K,
        KS,
        BN: tl.constexpr,
        BK: tl.constexpr,
        MP: tl.constexpr,
        SPLIT: tl.constexpr,
        STAGES: tl.constexpr,
        ADD: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        rows = pid_n * BN + tl.arange(0, BN)
        toks = tl.arange(0, MP)
        kk = tl.arange(0, BK)
        k0 = pid_k * KS
        acc = tl.zeros((BN, MP), dtype=tl.float32)
        wp = w_ptr + rows[:, None].to(tl.int64) * K + (k0 + kk)[None, :]
        xp = x_ptr + toks[:, None].to(tl.int64) * K + (k0 + kk)[None, :]
        xm = toks[:, None] < M
        for _ in tl.range(0, KS, BK, num_stages=STAGES):
            w = tl.load(wp)
            xt = tl.load(xp, mask=xm, other=0.0)
            acc = tl.dot(w, tl.trans(xt), acc)
            wp += BK
            xp += BK
        omask = toks[None, :] < M
        oofs = toks[None, :].to(tl.int64) * N + rows[:, None]
        if SPLIT == 1:
            if ADD:
                acc += tl.load(add_ptr + oofs, mask=omask, other=0.0).to(tl.float32)
            tl.store(out_ptr + oofs, acc.to(out_ptr.dtype.element_ty), mask=omask)
        else:
            wsp = ws_ptr + (pid_k * N + rows[:, None]).to(tl.int64) * MP + toks[None, :]
            tl.store(wsp, acc)
            old = tl.atomic_add(cnt_ptr + pid_n, 1, sem="acq_rel")
            if old == SPLIT - 1:
                tot = tl.zeros((BN, MP), dtype=tl.float32)
                for s in range(SPLIT):
                    tot += tl.load(
                        ws_ptr
                        + (s * N + rows[:, None]).to(tl.int64) * MP
                        + toks[None, :],
                        cache_modifier=".cg",
                    )
                if ADD:
                    tot += tl.load(add_ptr + oofs, mask=omask, other=0.0).to(tl.float32)
                tl.store(out_ptr + oofs, tot.to(out_ptr.dtype.element_ty), mask=omask)
                tl.atomic_xchg(cnt_ptr + pid_n, 0)

    return muse_spark_sm90_dense_skinny


def _bucket(m):
    return 8 if m <= 8 else (16 if m <= 16 else 32)


def _buffers(n, k, bucket, device):
    key = (n, k, bucket, str(device))
    b = _BUF.get(key)
    if b is None:
        bn, bk, split, nw, ns = PLANS[(n, k, bucket)]
        mp = 16 if bucket <= 16 else 32
        ws = torch.empty((max(1, split) * n * mp,), dtype=torch.float32, device=device)
        cnt = torch.zeros((n // bn,), dtype=torch.int32, device=device)
        b = (ws, cnt)
        _BUF[key] = b
    return b


def supports(x, weight, bias, addend, *, m: int) -> bool:
    if not _K or bias is not None or not 1 <= m <= MAX_M:
        return False
    if (
        x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or not x.is_cuda
        or weight.dim() != 2
    ):
        return False
    if (
        not x.is_contiguous()
        or not weight.is_contiguous()
        or x.shape[-1] != weight.shape[1]
    ):
        return False
    key = (weight.shape[0], weight.shape[1], _bucket(m))
    if key not in PLANS or (key + (str(x.device),)) not in _BUF:
        return False
    if addend is not None and (
        addend.dtype != torch.bfloat16
        or not addend.is_contiguous()
        or addend.numel() != m * weight.shape[0]
    ):
        return False
    return True


def gemm(x2, weight, addend=None):
    m, k = x2.shape
    n = weight.shape[0]
    bucket = _bucket(m)
    bn, bk, split, nw, ns = PLANS[(n, k, bucket)]
    ws, cnt = _buffers(n, k, bucket, x2.device)
    out = (
        addend
        if addend is not None
        else torch.empty((m, n), dtype=torch.bfloat16, device=x2.device)
    )
    _K[0][(n // bn, split)](
        x2,
        weight,
        out,
        out,
        ws,
        cnt,
        m,
        n,
        k,
        k // split,
        BN=bn,
        BK=bk,
        MP=16 if bucket <= 16 else 32,
        SPLIT=split,
        STAGES=ns,
        ADD=addend is not None,
        num_warps=nw,
    )
    return out


def run(x, weight, bias, addend, *, m: int):
    x2 = x.view(m, x.shape[-1])
    if addend is None and _GEMV:
        mod, ext = _GEMV[0]
        inst = mod.plan(weight.shape[0], x2.shape[1], m)
        if inst is not None:
            out = mod.run(ext, inst, x2, weight, m)
            if out is not None:
                return out.view(*x.shape[:-1], weight.shape[0])
    if addend is not None:
        gemm(x2, weight, addend.view(m, weight.shape[0]))
        return addend
    return gemm(x2, weight).view(*x.shape[:-1], weight.shape[0])


def _selftest(dev):
    g = torch.Generator(device=dev).manual_seed(17)
    for n, k, bucket in PLANS:
        w = (
            torch.randn((n, k), generator=g, device=dev, dtype=torch.float32) / k**0.5
        ).to(torch.bfloat16)
        for m in sorted({bucket, max(1, bucket - 3)}):
            x = torch.randn((m, k), generator=g, device=dev, dtype=torch.float32).to(
                torch.bfloat16
            )
            ref = x.float() @ w.float().t()
            a = gemm(x, w)
            b = gemm(x, w)
            add = torch.randn((m, n), generator=g, device=dev, dtype=torch.float32).to(
                torch.bfloat16
            )
            c = gemm(x, w, add.clone())
            torch.cuda.synchronize()
            err = float((a.float() - ref).norm() / ref.norm())
            cref = ref + add.float()
            cerr = float((c.float() - cref).norm() / cref.norm())
            if not (torch.equal(a, b) and err < 5e-3 and cerr < 5e-3):
                raise RuntimeError(
                    f"muse_spark sm90 dense self-test n={n} k={k} m={m}: err {err:.2e} add {cerr:.2e} "
                    f"deterministic {torch.equal(a, b)}"
                )
    logger.info("muse_spark sm90 dense: self-test ok (%d plans)", len(PLANS))


def setup() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError("muse_spark sm90 dense needs an sm_90 GPU")
    dev = torch.device("cuda", torch.cuda.current_device())
    _K[:] = [_kernel()]
    for n, k, bucket in PLANS:
        _buffers(n, k, bucket, dev)
    try:
        _selftest(dev)
    except Exception:
        _K[:] = []
        raise
    # Optional backend probe: any failure leaves the Triton path only.
    try:
        _gemv_setup(dev)
    except Exception as exc:
        _GEMV[:] = []
        logger.warning("muse_spark sm90 dense GEMV disabled: %s", exc)


def _gemv_setup(dev):
    from sglang.kernels.ops.gemm import muse_spark_dense_sm90

    ext = muse_spark_dense_sm90.build()
    g = torch.Generator(device=dev).manual_seed(29)
    for (n, k, mt), inst in muse_spark_dense_sm90.PLAN.items():
        w = (
            torch.randn((n, k), generator=g, device=dev, dtype=torch.float32) / k**0.5
        ).to(torch.bfloat16)
        for m in sorted({8 * mt, 8 * mt - 3, 1 if mt == 1 else 9}):
            x = torch.randn((m, k), generator=g, device=dev, dtype=torch.float32).to(
                torch.bfloat16
            )
            a = muse_spark_dense_sm90.run(ext, inst, x, w, m)
            b = muse_spark_dense_sm90.run(ext, inst, x, w, m)
            torch.cuda.synchronize()
            if a is None or b is None or not torch.equal(a, b):
                raise RuntimeError(
                    f"self-test n={n} k={k} m={m}: launch failed or not deterministic"
                )
            ref = x.float() @ w.float().t()
            err = float((a.float() - ref).norm() / ref.norm())
            if not err < 5e-3:
                raise RuntimeError(f"self-test n={n} k={k} m={m}: err {err:.2e}")
    _GEMV[:] = [(muse_spark_dense_sm90, ext)]
    logger.info(
        "muse_spark sm90 dense GEMV: self-test ok (%d plans)",
        len(muse_spark_dense_sm90.PLAN),
    )
