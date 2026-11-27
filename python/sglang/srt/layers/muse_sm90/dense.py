from typing import Optional

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
import triton.experimental.gluon.language as gl
from triton.experimental.gluon.language.nvidia.ampere import async_copy as gcp

from sglang.kernels.jit.utils.nvrtc import is_sm90
from sglang.srt.layers.muse_sm90.common import stock_path
from sglang.srt.layers.muse_sm90.dense2 import dense2

# not stock_path("dense") and is_sm90(), resolved at the first call: the capability query needs the CUDA runtime.
_ON = None
# The kernels below launch on SM90 only, where programmatic dependent launch is always available.
_PDL_KW = {"USE_PDL": True, "launch_pdl": True}


# (BN, BK, SPLIT, stages) per (N, K, M), swept on H200 (SM90) for M = 8..64; other shapes go to dense2 or stock.
SWAP_CFG = {(2304, 8192, 8): (128, 128, 4, 5), (2304, 8192, 16): (128, 128, 4, 4), (2304, 8192, 32): (128, 128, 4, 5),
            (8192, 1024, 8): (64, 256, 1, 5), (8192, 1024, 16): (64, 128, 1, 5), (8192, 1024, 32): (64, 128, 1, 5),
            (4096, 8192, 8): (64, 128, 4, 3), (4096, 8192, 16): (32, 256, 1, 5), (4096, 8192, 32): (64, 256, 1, 4),
            (8192, 4096, 16): (64, 128, 1, 5), (8192, 4096, 32): (64, 128, 1, 5)}


SWAP_CFG.update({(n, k, 24): c for (n, k), c in {
    (2304, 8192): (128, 128, 4, 5), (8192, 1024): (64, 128, 1, 5), (4096, 8192): (64, 128, 1, 6),
    (8192, 4096): (64, 128, 1, 5)}.items()})
SWAP_CFG.update({(n, k, m): c for m in (40, 48, 56) for (n, k), c in {
    (2304, 8192): (128, 128, 4, 4), (8192, 1024): (64, 128, 1, 4), (4096, 8192): (64, 128, 2, 4),
    (8192, 4096): (64, 128, 1, 5)}.items()})
SWAP_CFG.update({(n, k, 64): c for (n, k), c in {
    (2304, 8192): (128, 128, 4, 4), (8192, 1024): (64, 128, 1, 5), (4096, 8192): (64, 128, 1, 5),
    (8192, 4096): (64, 128, 1, 5)}.items()})


@triton.jit
def _gemm_swap_kernel(X, W, OUT, M, N: tl.constexpr, K: tl.constexpr, BN: tl.constexpr, BM: tl.constexpr,
                      BK: tl.constexpr, SPLIT: tl.constexpr = 1, USE_PDL: tl.constexpr = False):
    """OUT[:M] = X[:M] @ W^T (SPLIT==1 BF16, else FP32 partials P[split, M, N])."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    pn = tl.program_id(0)
    ps = 0 if SPLIT == 1 else tl.program_id(1)
    rn = pn * BN + tl.arange(0, BN)
    rm = tl.arange(0, BM)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BN, BM), tl.float32)
    KS: tl.constexpr = K // SPLIT
    for k0 in range(ps * KS, ps * KS + KS, BK):
        w = tl.load(W + rn[:, None] * K + (k0 + rk)[None, :])
        x = tl.load(X + rm[None, :] * K + (k0 + rk)[:, None], mask=rm[None, :] < M, other=0.0)
        acc = tl.dot(w, x, acc)
    if SPLIT == 1:
        tl.store(OUT + rm[None, :] * N + rn[:, None], acc.to(tl.bfloat16), mask=rm[None, :] < M)
    else:
        tl.store(OUT + ps * M * N + rm[None, :] * N + rn[:, None], acc, mask=rm[None, :] < M)


@gluon.jit
def _splitk_reduce_g(P, OUT, MN, SPLIT: gl.constexpr, BLOCK: gl.constexpr, NW: gl.constexpr,
                     USE_PDL: gl.constexpr = False):
    L: gl.constexpr = gl.BlockedLayout([BLOCK // (32 * NW)], [32], [NW], [0])
    smem = gl.allocate_shared_memory(gl.float32, [SPLIT, BLOCK], gl.SwizzledSharedLayout(1, 1, 1, [0]))
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    o = gl.program_id(0) * BLOCK + gl.arange(0, BLOCK, layout=L)
    m = o < MN
    for s in gl.static_range(SPLIT):
        gcp.async_copy_global_to_shared(smem.index(s), P + s * MN + o, mask=m)
    gcp.commit_group()
    gcp.wait_group(0)
    a = gl.zeros([BLOCK], gl.float32, layout=L)
    for s in gl.static_range(SPLIT):
        a += smem.index(s).load(L)
    gl.store(OUT + o, a.to(gl.bfloat16), mask=m)


def _gemm_swap(x: torch.Tensor, w: torch.Tensor, cfg: tuple, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """x @ w^T (BF16) on the swap-AB kernels with cfg = SWAP_CFG's (BN, BK, SPLIT, stages)."""
    m, k = x.shape
    n = w.shape[0]
    bn, bk, split, stages = cfg
    bm = max(16, triton.next_power_of_2(m))
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    if split == 1:
        _gemm_swap_kernel[(n // bn,)](x, w, out, m, N=n, K=k, BN=bn, BM=bm, BK=bk, num_warps=4, num_stages=stages,
                                      **_PDL_KW)
    else:
        p = torch.empty((split, m, n), dtype=torch.float32, device=x.device)
        _gemm_swap_kernel[(n // bn, split)](x, w, p, m, N=n, K=k, BN=bn, BM=bm, BK=bk, SPLIT=split,
                                            num_warps=4, num_stages=stages, **_PDL_KW)
        _splitk_reduce_g[(triton.cdiv(m * n, 1024),)](p, out, m * n, SPLIT=split, BLOCK=1024, NW=4, num_warps=4,
                                                      **_PDL_KW)
    return out


def muse_dense(x: torch.Tensor, weight: torch.Tensor, out: Optional[torch.Tensor] = None) -> Optional[torch.Tensor]:
    """Contiguous BF16 x@w.T on SM90: SWAP_CFG, then dense2, else None.
    FP32 split-K order varies with M; neither cross-batch nor cuBLAS bit-identity is implied."""
    global _ON
    if _ON is None:
        _ON = not stock_path("dense") and is_sm90()
    if not _ON or x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return None
    # The kernels read raw pointers with K taken from x: both operands must be [*, K] on one CUDA device.
    if (x.dim() != 2 or weight.dim() != 2 or x.shape[1] != weight.shape[1] or not x.is_cuda
            or x.device != weight.device or not x.is_contiguous() or not weight.is_contiguous()):
        return None
    if out is not None and (out.shape != (x.shape[0], weight.shape[0]) or out.dtype != x.dtype or not out.is_contiguous()):
        return None  # caller-owned storage the kernels cannot write
    cfg = SWAP_CFG.get((weight.shape[0], weight.shape[1], x.shape[0]))
    if cfg is None:
        return dense2(x, weight, out)  # no swept swap-AB config: the one-launch split-K kernel, or None
    return _gemm_swap(x, weight, cfg, out)
