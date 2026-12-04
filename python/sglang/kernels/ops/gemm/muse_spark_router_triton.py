"""FP32 router logits from BF16 activations and FP32 or split BF16 weights."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


MAX_TOKENS = 256
NUM_EXPERTS = 256
HIDDEN_SIZE = 8192


def router_launch_config(num_tokens: int, capability: tuple[int, int]):
    """Return launch parameters for supported batch ranges and devices."""
    if not 1 <= num_tokens <= MAX_TOKENS or capability not in ((9, 0), (12, 1)):
        return None
    if num_tokens == 1:
        return {"kind": "gemv", "warps": 16 if capability == (12, 1) else 8}
    if capability == (9, 0):
        if num_tokens > 32:
            # Reuse the accepted H200 router launch for 33 through 256 tokens.
            return {"kind": "split2", "bm": 64, "bn": 64, "bk": 64,
                    "split": 16, "warps": 4, "stages": 2}
        # The official H200 check favored fusion through 32 tokens.
        return {"kind": "split2", "bm": 16 if num_tokens <= 32 else 32,
                "bn": 32, "bk": 64, "split": 16 if num_tokens <= 32 else 4,
                "warps": 4, "stages": 2}
    # GB10 settings extend measured batch sizes to the adjacent batch ranges.
    if num_tokens <= 8:
        bm, bn, split = 16, 64, 16
    elif num_tokens <= 16:
        bm, bn, split = 16, 32, 8
    elif num_tokens <= 32:
        bm, bn, split = 32, 32, 16
    elif num_tokens <= 128:
        bm, bn, split = 32, 64, 8
    else:
        bm, bn, split = 32, 64, 4
    return {"kind": "split2", "bm": bm, "bn": bn, "bk": 64,
            "split": split, "warps": 4, "stages": 2}


def fused_router_triton_supported(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Check the activation, weight, shape, layout, and CUDA architecture."""
    if not (
        torch.version.hip is None
        and x.is_cuda
        and weight.is_cuda
        and x.device == weight.device
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.float32
        and x.ndim == 2
        and weight.ndim == 2
        and 1 <= x.shape[0] <= MAX_TOKENS
        and x.shape[1] == HIDDEN_SIZE
        and tuple(weight.shape) == (NUM_EXPERTS, HIDDEN_SIZE)
        and x.is_contiguous()
        and weight.is_contiguous()
    ):
        return False
    return router_launch_config(x.shape[0], torch.cuda.get_device_capability(x.device)) is not None


@triton.jit
def _router_gemv(X, W, OUT, N: tl.constexpr, K: tl.constexpr,
                 BLOCK_K: tl.constexpr):
    row = tl.program_id(0)
    kk = tl.arange(0, BLOCK_K)
    x = tl.load(X + kk, kk < K, 0).to(tl.float32)
    w = tl.load(W + row * K + kk, kk < K, 0)
    tl.store(OUT + row, tl.sum(x * w, 0))


@triton.jit
def _router_gemm(X, HI, LO, PART, M: tl.constexpr, N: tl.constexpr,
                 K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                 BK: tl.constexpr, SPLIT: tl.constexpr):
    mi, ni, si = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    rm = mi * BM + tl.arange(0, BM)
    rn = ni * BN + tl.arange(0, BN)
    rk = si * tl.cdiv(K, SPLIT * BK) * BK + tl.arange(0, BK)
    ah = tl.full((BM, BN), 0, tl.float32)
    al = tl.full((BM, BN), 0, tl.float32)
    for block in range(tl.cdiv(K, SPLIT * BK)):
        kk = rk + block * BK
        x = tl.load(X + rm[:, None] * K + kk[None, :],
                    (rm[:, None] < M) & (kk[None, :] < K), 0)
        hi = tl.load(HI + kk[:, None] * N + rn[None, :],
                     (kk[:, None] < K) & (rn[None, :] < N), 0)
        lo = tl.load(LO + kk[:, None] * N + rn[None, :],
                     (kk[:, None] < K) & (rn[None, :] < N), 0)
        ah = tl.dot(x, hi, ah)
        al = tl.dot(x, lo, al)
    offsets = si * M * N + rm[:, None] * N + rn[None, :]
    tl.store(PART + offsets, ah + al, (rm[:, None] < M) & (rn[None, :] < N))


@triton.jit
def _sum_parts(PART, OUT, SIZE: tl.constexpr, SPLIT: tl.constexpr,
               BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    splits = tl.arange(0, SPLIT)
    values = tl.load(PART + splits[:, None] * SIZE + offsets[None, :],
                     (splits[:, None] < SPLIT) & (offsets[None, :] < SIZE), 0)
    tl.store(OUT + offsets, tl.sum(values, 0), offsets < SIZE)


def fused_router_triton(
    x: torch.Tensor,
    weight: torch.Tensor,
    hi: torch.Tensor | None = None,
    lo: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute FP32 logits. Reuse the router's existing contiguous [K, N] split."""
    if not fused_router_triton_supported(x, weight):
        raise ValueError("Unsupported fused router input, weight, or CUDA architecture.")
    m, k = x.shape
    n = weight.shape[0]
    cfg = router_launch_config(m, torch.cuda.get_device_capability(x.device))
    out = torch.empty((m, n), device=x.device, dtype=torch.float32)
    if cfg["kind"] == "gemv":
        _router_gemv[(n,)](x, weight, out, n, k, triton.next_power_of_2(k),
                            num_warps=cfg["warps"])
        return out
    if any(t is None or t.dtype != torch.bfloat16 or t.device != x.device
           or tuple(t.shape) != (k, n) or not t.is_contiguous() for t in (hi, lo)):
        raise ValueError("The fused router requires contiguous BF16 hi/lo weights [K, N].")
    split = cfg["split"]
    partial = torch.empty((split, m, n), device=x.device, dtype=torch.float32)
    _router_gemm[(triton.cdiv(m, cfg["bm"]), triton.cdiv(n, cfg["bn"]), split)](
        x, hi, lo, partial, m, n, k, cfg["bm"], cfg["bn"], cfg["bk"], split,
        num_warps=cfg["warps"], num_stages=cfg["stages"])
    _sum_parts[(triton.cdiv(m * n, 256),)](partial, out, m * n, split, 256)
    return out
