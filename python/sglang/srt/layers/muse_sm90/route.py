"""FP32 router logits from the two BF16 hi / lo products in one split-K kernel, for 9..256 tokens on SM90.

The split-K partials are added with floating-point atomics, so the order of the additions is not fixed: the logits
are not bit-identical to the two `torch.mm` calls of `MuseSpark1xRouter.forward_split2`, nor from one call to the
next. `route` in SGLANG_MUSE_SPARK_STOCK_PATHS (read at import) turns the kernel off."""
import torch
import triton
import triton.language as tl

from sglang.srt.layers.muse_sm90.common import stock_path

_ON = not stock_path("route")
MAX_TOKENS = 256
MIN_TOKENS = 9  # stock's split threshold: up to 8 tokens the router stays an FP32 F.linear, as in stock


@triton.jit
def router_hilo_kernel(X, HI, LO, OUT, T, K: tl.constexpr, N: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                       BK: tl.constexpr, KS: tl.constexpr):
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    ks = tl.program_id(2)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    mm = rm < T
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(ks * (K // KS), (ks + 1) * (K // KS), BK):
        x = tl.load(X + rm[:, None] * K + (k0 + rk)[None, :], mask=mm[:, None], other=0.0)
        hi = tl.load(HI + (k0 + rk)[:, None] * N + rn[None, :])  # hi/lo stored K-major [K, N]
        lo = tl.load(LO + (k0 + rk)[:, None] * N + rn[None, :])
        acc = tl.dot(x, hi, acc)
        acc = tl.dot(x, lo, acc)
    tl.atomic_add(OUT + rm[:, None] * N + rn[None, :], acc, mask=mm[:, None], sem="relaxed")


def _router_hilo(x: torch.Tensor, hi_t: torch.Tensor, lo_t: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    t, k = x.shape
    n = hi_t.shape[1]
    # tiles from an H200 sweep (by token count, a shape-only choice)
    if t <= 16:
        bm, bn, bk, ks, nw, ns = 16, 32, 128, 32, 4, 3
    elif t <= 64:
        bm, bn, bk, ks, nw, ns = 64, 64, 128, 32, 4, 3
    elif t <= 128:
        bm, bn, bk, ks, nw, ns = 64, 64, 128, 16, 4, 4
    else:
        bm, bn, bk, ks, nw, ns = 64, 64, 128, 8, 4, 4
    if out is None:
        out = torch.zeros((t, n), dtype=torch.float32, device=x.device)
    router_hilo_kernel[(triton.cdiv(t, bm), n // bn, ks)](x, hi_t, lo_t, out, t, K=k, N=n, BM=bm, BN=bn, BK=bk, KS=ks,
                                                         num_warps=nw, num_stages=ns)
    return out


def muse_router_hilo(x: torch.Tensor, hi_t: torch.Tensor, lo_t: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor | None:
    """[T, 256] FP32 router logits for BF16 x [T, 8192] and the K-major BF16 hi / lo [8192, 256], or None: the caller
    then runs the two stock GEMMs. The three tensors must be on one SM90 device (the caller's gate)."""
    if (not _ON or x.dim() != 2 or not MIN_TOKENS <= x.shape[0] <= MAX_TOKENS or x.shape[1] != 8192
            or not x.is_cuda or x.dtype != torch.bfloat16 or hi_t.dtype != torch.bfloat16
            or lo_t.dtype != torch.bfloat16 or hi_t.shape != (8192, 256) or lo_t.shape != (8192, 256)
            or not (x.is_contiguous() and hi_t.is_contiguous() and lo_t.is_contiguous())):
        return None
    return _router_hilo(x, hi_t, lo_t, out)


_KEPT_ZERO: dict = {}


def kept_zero_logits(x: torch.Tensor) -> torch.Tensor | None:
    """The [T, 256] FP32 logits buffer of the router-first MoE front, or None. It is zero at rest: the router adds
    into it (`out`) and the caller zeroes it again behind top-k on the same stream, so the route chain starts
    without a fill launch. Up to 64 rows: on H200 -2.3 us to the expert input at 32 rows, +4 us at 248."""
    t = x.shape[0]
    if not _ON or stock_path("layerbound2") or not MIN_TOKENS <= t <= 64 or x.shape[1] != 8192 or not x.is_cuda:
        return None
    if (t, x.device) not in _KEPT_ZERO:
        if torch.cuda.is_current_stream_capturing():
            return None  # never cache a graph-pool allocation: the buffer is created by an eager call
        with torch.inference_mode(False):  # zeroed in place from no_grad paths (graph capture) later
            _KEPT_ZERO[t, x.device] = torch.zeros((t, 256), dtype=torch.float32, device=x.device)
    return _KEPT_ZERO[t, x.device]
