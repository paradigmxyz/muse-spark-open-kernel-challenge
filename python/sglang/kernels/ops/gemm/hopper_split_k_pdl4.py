"""Small-row BF16 projections and MoE router GEMMs on Hopper (SM90).

At small row counts cuBLAS may stream weights through few CTAs and launch a separate reduction. Split-K spreads
reads across SMs and sums per-call FP32 partials in split order. Programmatic dependent launch (PDL) lets the
next grid start early and wait for preceding writes before reading. Split linear GEMMs and hi/lo grids through
256 router rows use PDL. Larger router grids disable it to keep the reducer off SMs between waves.

``linear`` returns BF16. ``router_split2`` uses BF16 hi/lo weights for FP32 logits at 9-2048 eligible rows.
``router_fp32_rows`` uses MuseSparkRouterGemm at 2-8 FP32 rows. Other inputs, GPUs and modes use the ordinary paths.
"""

import logging

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.runtime_context import get_exec


@triton.jit
def _split_k_linear_kernel(
    X,
    W,
    P,
    Y,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BW: tl.constexpr,
    BK: tl.constexpr,
    S: tl.constexpr,
):
    if S > 1:
        tl.extra.cuda.gdc_launch_dependents()
    toks = tl.program_id(0) * BT + tl.arange(0, BT)
    rows = tl.program_id(1) * BW + tl.arange(0, BW)
    split = tl.program_id(2)
    KS: tl.constexpr = K // S
    kk = split * KS + tl.arange(0, BK)
    wp = W + rows[:, None] * K + kk[None, :]
    xp = X + toks[:, None] * K + kk[None, :]
    acc = tl.zeros((BW, BT), tl.float32)
    if S > 1:
        tl.extra.cuda.gdc_wait()
    for _ in range(KS // BK):
        w = tl.load(wp)
        x = tl.load(xp, toks[:, None] < M, other=0.0)
        acc = tl.dot(w, tl.trans(x), acc)
        wp += BK
        xp += BK
    offs = toks[None, :] * N + rows[:, None]
    if S == 1:
        tl.store(Y + offs, acc.to(tl.bfloat16), toks[None, :] < M)
    else:
        tl.store(P + split * M * N + offs, acc, toks[None, :] < M)


@triton.jit
def _router_hilo_kernel(
    X,
    HI,
    LO,
    P,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    S: tl.constexpr,
):
    # Accumulate [K, N] hi and lo weights separately in FP32, as in the two router GEMMs.
    tl.extra.cuda.gdc_launch_dependents()
    BW: tl.constexpr = 64
    toks = tl.program_id(0) * BT + tl.arange(0, BT)
    cols = tl.program_id(1) * BW + tl.arange(0, BW)
    split = tl.program_id(2)
    KS: tl.constexpr = K // S
    kk = split * KS + tl.arange(0, BK)
    hp = HI + kk[:, None] * N + cols[None, :]
    lp = LO + kk[:, None] * N + cols[None, :]
    xp = X + toks[:, None] * K + kk[None, :]
    acc_hi = tl.zeros((BW, BT), tl.float32)
    acc_lo = tl.zeros((BW, BT), tl.float32)
    tl.extra.cuda.gdc_wait()
    for _ in range(KS // BK):
        xt = tl.trans(tl.load(xp, toks[:, None] < M, other=0.0))
        if N % BW == 0:
            hi = tl.load(hp)
            lo = tl.load(lp)
        else:
            hi = tl.load(hp, cols[None, :] < N, other=0.0)
            lo = tl.load(lp, cols[None, :] < N, other=0.0)
        acc_hi = tl.dot(tl.trans(hi), xt, acc_hi)
        acc_lo = tl.dot(tl.trans(lo), xt, acc_lo)
        hp += BK * N
        lp += BK * N
        xp += BK
    offs = P + split * M * N + toks[None, :] * N + cols[:, None]
    if N % BW == 0:
        tl.store(offs, acc_hi + acc_lo, toks[None, :] < M)
    else:
        tl.store(offs, acc_hi + acc_lo, (toks[None, :] < M) & (cols[:, None] < N))


@triton.jit
def _split_k_reduce_kernel(
    P, Y, MN, S: tl.constexpr, BLOCK: tl.constexpr, BF16: tl.constexpr
):
    tl.extra.cuda.gdc_launch_dependents()
    tl.extra.cuda.gdc_wait()
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.load(P + offs, offs < MN, other=0.0)
    for split in tl.static_range(1, S):
        acc += tl.load(P + split * MN + offs, offs < MN, other=0.0)
    tl.store(Y + offs, acc.to(tl.bfloat16) if BF16 else acc, offs < MN)


# These tiles beat F.linear with cold weights on SM90. Keys are (N, K) and row bounds are inclusive.
_LINEAR_TILES = {
    (2304, 8192): [(1, 16, (16, 64, 128, 4, 4, 4)), (17, 32, (32, 128, 128, 4, 5, 4))],
    (8192, 1024): [(1, 16, (16, 64, 128, 1, 5, 4)), (17, 32, (32, 64, 128, 1, 5, 4))],
    (4096, 8192): [
        (1, 16, (16, 64, 128, 2, 5, 4)),
        (17, 32, (32, 64, 128, 2, 5, 4)),
        (33, 64, (64, 64, 128, 2, 4, 4)),
    ],
    (1024, 4096): [
        (1, 16, (16, 64, 128, 8, 4, 4)),
        (17, 32, (32, 64, 128, 8, 4, 4)),
        (33, 64, (64, 64, 128, 8, 4, 4)),
    ],
}


def split_k_linear_tile(m, n, k):
    """Return (BT, BW, BK, splits, stages, warps) for m rows, or None."""
    for low, high, tile in _LINEAR_TILES.get((n, k), ()):
        if low <= m <= high:
            return tile
    return None


def router_hilo_tile(m, n, k, sms):
    """Return (BT, BK, splits, stages) or None.

    At 9-256 rows, fit one wave with 256-1024 K terms per split. Through 128 rows, target 64 programs to leave
    room for the pooler when the 1024-term bound permits. At 257-2048 rows, K is 8192 and N a multiple of 64
    up to 256. Tiles span 64 rows (128 above 1536). Splits span 1024 terms through 768 rows, then 2048 with
    at least half the final wave occupied.
    """
    if not (n % 16 == 0 and 1024 <= k <= 8192 and k % 1024 == 0):
        return None
    if 256 < m <= 2048:
        if not (k == 8192 and n % 64 == 0 and n <= 256):
            return None
        bt, splits = (64 if m <= 1536 else 128), k // (1024 if m <= 768 else 2048)
        last = -(-m // bt) * (n // 64) * splits % sms
        if m > 768 and 0 < 2 * last < sms:
            return None
        return bt, 64, splits, 3
    if not 9 <= m <= 256:
        return None
    bt = 16 if m <= 16 else 32 if m <= 32 else 64
    tiles = -(-m // bt) * -(-n // 64)
    most = 64 if m <= 128 else sms
    splits = 1
    while (
        k % (256 * splits) == 0
        and 2 * tiles * splits <= sms
        and (k > 1024 * splits or (k > 256 * splits and 2 * tiles * splits <= most))
    ):
        splits *= 2
    if tiles * splits > sms or k > 1024 * splits:
        return None
    return bt, 64 if 32 < m <= 128 else 128, splits, 4


def _mode_supported(x, weight):
    """Preserve PyTorch dispatch, autocast, gradient and reproducibility semantics."""
    if (
        torch.compiler.is_compiling()
        or torch.jit.is_tracing()
        or is_batch_invariant_mode_enabled()
    ):
        return False
    if get_exec().deterministic.enable_deterministic_inference:
        return False
    if (
        torch._C._len_torch_dispatch_stack()
        or torch._C._is_torch_function_mode_enabled()
    ):
        return False
    return not (
        torch.is_autocast_enabled("cuda")
        or (torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad))
    )


def _linear_supported(x, weight, bias):
    """The bias-free kernel reads contiguous, 16-byte-aligned BF16 operands on one SM90 device."""
    if (
        bias is not None
        or type(x) is not torch.Tensor
        or type(weight) not in (torch.Tensor, torch.nn.Parameter)
    ):
        return False
    if not _mode_supported(x, weight):
        return False
    if not (
        x.is_cuda
        and x.device == weight.device
        and x.dtype == weight.dtype == torch.bfloat16
    ):
        return False
    if (
        weight.ndim != 2
        or x.ndim < 1
        or x.shape[-1] != weight.shape[1]
        or not weight.shape[1]
    ):
        return False
    if (
        not (x.is_contiguous() and weight.is_contiguous())
        or x.data_ptr() % 16
        or weight.data_ptr() % 16
    ):
        return False
    return torch.cuda.get_device_capability(x.device) == (9, 0)


def _reduce(partial, out, block, bf16, pdl=True):
    mn = out.numel()
    _split_k_reduce_kernel[(triton.cdiv(mn, block),)](
        partial,
        out,
        mn,
        partial.shape[0],
        block,
        bf16,
        num_warps=4,
        launch_pdl=pdl,
    )
    return out


def run_split_k_linear(x, weight, tile):
    """Return BF16 x @ weight.T using a split_k_linear_tile."""
    m, k = x.shape
    n = weight.shape[0]
    bt, bw, bk, splits, stages, warps = tile
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    partial = (
        torch.empty((splits, m, n), dtype=torch.float32, device=x.device)
        if splits > 1
        else out
    )
    _split_k_linear_kernel[(triton.cdiv(m, bt), n // bw, splits)](
        x,
        weight,
        partial,
        out,
        m,
        n,
        k,
        bt,
        bw,
        bk,
        splits,
        num_warps=warps,
        num_stages=stages,
        launch_pdl=splits > 1,
    )
    return _reduce(partial, out, 256, True) if splits > 1 else out


def run_router_hilo(x, hi, lo, tile):
    """Use a router_hilo_tile with BF16 x and [K, N] hi/lo weights. Return FP32 logits."""
    m, k = x.shape
    n = hi.shape[1]
    bt, bk, splits, stages = tile
    pdl = m <= 256
    partial = torch.empty((splits, m, n), dtype=torch.float32, device=x.device)
    _router_hilo_kernel[(triton.cdiv(m, bt), triton.cdiv(n, 64), splits)](
        x,
        hi,
        lo,
        partial,
        m,
        n,
        k,
        bt,
        bk,
        splits,
        num_warps=4,
        num_stages=stages,
        launch_pdl=pdl,
    )
    return _reduce(
        partial,
        torch.empty((m, n), dtype=torch.float32, device=x.device),
        128,
        False,
        pdl,
    )


def linear(x, weight, bias):
    """Accumulate BF16 products in FP32 and round once on eligible tiles. Otherwise call F.linear."""
    if _linear_supported(x, weight, bias):
        n, k = weight.shape
        m = x.numel() // k
        tile = split_k_linear_tile(m, n, k)
        if tile is not None:
            with torch.cuda.device(x.device):
                return run_split_k_linear(x.view(m, k), weight, tile).view(
                    *x.shape[:-1], n
                )
    return F.linear(x, weight, bias)


def _device(device):
    p = torch.cuda.get_device_properties(device)
    return (p.major, p.minor), p.multi_processor_count


def router_split2(router, x):
    """Return FP32 logits from BF16 hi/lo weights. Use two GEMMs when no split-K tile applies."""
    w = router.weight
    if (
        type(x) is torch.Tensor
        and type(w) in (torch.Tensor, torch.nn.Parameter)
        and x.is_cuda
        and x.device == w.device
        and x.dtype == torch.bfloat16
        and w.dtype == torch.float32
        and x.ndim == w.ndim == 2
        and x.shape[1] == w.shape[1]
        and x.is_contiguous()
        and x.data_ptr() % 16 == 0
        and _mode_supported(x, w)
    ):
        cap, sms = _device(x.device)
        tile = (
            router_hilo_tile(x.shape[0], w.shape[0], w.shape[1], sms)
            if cap == (9, 0)
            else None
        )
        if tile is not None:
            router._build_split2()
            with torch.cuda.device(x.device):
                return run_router_hilo(x, router._split2_hi, router._split2_lo, tile)
    router._build_split2()
    x = x.to(torch.bfloat16)
    out = torch.mm(x, router._split2_hi, out_dtype=torch.float32)
    out += torch.mm(x, router._split2_lo, out_dtype=torch.float32)
    return out


def router_fp32_rows(router, x):
    """Use FP32 fused multiply-adds for 2-8 eligible FP32 router rows. Return logits or None."""
    from sglang.kernels.jit.utils import get_jit_cuda_arch
    from sglang.kernels.ops.gemm import muse_spark_router_gemm as stock

    w = router.weight
    if not (
        type(x) is torch.Tensor
        and type(w) in (torch.Tensor, torch.nn.Parameter)
        and x.is_cuda
        and x.device == w.device
        and x.dtype == w.dtype == torch.float32
        and x.ndim == w.ndim == 2
        and 2 <= x.shape[0] <= stock.MAX_TOKENS
        and x.shape[1] == w.shape[1]
        and x.is_contiguous()
        and _mode_supported(x, w)
        and torch.get_float32_matmul_precision() != "highest"
    ):
        return None
    k, n = w.shape[1], w.shape[0]
    cap, sms = _device(x.device)
    target = get_jit_cuda_arch()
    if not (
        cap[0] == 9
        and (target.major, target.minor) == cap
        and target.suffix == "a"
        and k % (stock._SPLIT_K * stock._THREADS // (stock._N_TILE // 4)) == 0
        and n % stock._N_TILE == 0
        and sms <= 2 * stock._SPLIT_K * (n // stock._N_TILE)
        and stock._SPLIT_K * (n // stock._N_TILE) <= sms
    ):
        return None
    key = (w.data_ptr(), w.shape, w.stride(), w._version)
    if getattr(router, "_fp32_rows_key", None) != key:
        if torch.cuda.is_current_stream_capturing():
            return None
        try:
            stock._jit_module(stock.MAX_TOKENS, k)
        except Exception as e:
            # The caller uses F.linear for logits if the router kernel fails to load.
            logging.getLogger(__name__).warning(
                "FP32 router rows unavailable for %s: %s", target.target_name, e
            )
            return None
        router._fp32_rows_w = w.detach().t().contiguous()
        router._fp32_rows_key = key
    module = stock._jit_module(stock.MAX_TOKENS, k)
    out = x.new_empty((x.shape[0], n))
    tiles = n // stock._N_TILE
    ws = x.new_empty(stock._SPLIT_K * stock.MAX_TOKENS * n + tiles)
    ws[-tiles:].zero_()
    with torch.cuda.device(x.device):
        module.run(x, router._fp32_rows_w, out, ws)
    return out
