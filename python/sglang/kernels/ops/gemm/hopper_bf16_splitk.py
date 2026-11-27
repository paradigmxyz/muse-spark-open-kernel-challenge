"""Skinny BF16 GEMMs on Hopper: ``out[M, N] = x[M, K] @ W[N, K].T`` for small M.

At decode and speculative-verify sizes (M <= 32 tokens) a projection is a pure
weight stream, and cuBLAS on SM90 picks 64x8 tiles plus a separate split-K
reduce kernel that leave part of the DRAM bandwidth unused. This kernel:

- swaps A and B (``W[BN, BK] @ x.T[BK, BM]``) so the token count only sets the
  narrow side of the MMA and N is tiled by the weight rows;
- splits K over CTAs so small-N layers still fill every SM;
- reduces the split-K partials in the same launch: each CTA writes its FP32
  partial to a workspace, takes a ticket on a per-tile counter, and the last
  CTA of a tile sums the partials in a fixed order (so the result does not
  depend on CTA timing), stores the output and resets the counter to zero.
  No memset is needed between calls, and the launch is CUDA-graph safe.

``hilo=True`` computes an FP32 GEMM ``x @ (W_hi + W_lo).T`` with FP32 output,
where ``W_hi + W_lo`` is a BF16 hi/lo split of an FP32 weight (the MuseSpark
router's split2 path), in one launch instead of two GEMMs and an add.
"""

from __future__ import annotations

import functools
from typing import Dict, Optional, Tuple

import torch
import triton
import triton.language as tl

# Above 32 tokens cuBLAS runs a BF16 projection near the DRAM roofline. The FP32
# hi/lo router still pays for two cuBLAS GEMMs plus an add, so it goes up to 256.
MAX_M = 32
MAX_M_HILO = 256
_NUM_COUNTERS = 4096  # tiles (N / BN * ceil(M / BM)) per split-K launch
# 1 MiB per stream: the largest tuned config needs exactly this. SGLang captures on
# one graph stream and MuseSpark shares one MoE side stream, so a few MiB per GPU.
_WORKSPACE_FLOATS = 1 << 18

# (BN, BK, SPLIT_K, num_warps, num_stages) per weight shape (N, K) and M bucket
# (8, 16, 32, ... tokens; BM is 16, 32 or 64 tokens). Measured on H100
# under CUDA graph replay with a cold L2. Shapes not listed use _default_config.
_CONFIGS: Dict[Tuple[int, int], Dict[int, Tuple[int, int, int, int, int]]] = {
    (2304, 8192): {8: (64, 128, 2, 4, 5), 16: (64, 256, 2, 4, 4), 32: (64, 256, 2, 4, 4)},
    (8192, 1024): {8: (64, 128, 1, 4, 4), 16: (64, 128, 1, 4, 4), 32: (64, 128, 1, 4, 5)},
    (512, 8192): {8: (32, 256, 8, 4, 4), 16: (16, 128, 8, 4, 5), 32: (32, 256, 8, 4, 4)},
    (1024, 4096): {8: (64, 256, 8, 4, 3), 16: (64, 256, 8, 4, 5), 32: (32, 128, 4, 4, 5)},
    (4096, 8192): {8: (64, 128, 2, 4, 5), 16: (64, 128, 2, 4, 5), 32: (64, 256, 2, 4, 3)},
    (8192, 4096): {8: (64, 128, 1, 4, 5), 16: (64, 256, 1, 4, 4), 32: (64, 128, 1, 4, 5)},
    # FP32 hi/lo router weight, [K, N] layout (two BF16 planes per tile).
    (256, 8192): {32: (16, 128, 8, 4, 4), 64: (16, 128, 8, 4, 5), 128: (32, 128, 8, 4, 5), 256: (32, 128, 4, 4, 4)},
}


@triton.jit
def _splitk_gemm_kernel(
    X, W, W_LO, OUT, WS, CNT, M, stride_xm, stride_wn, stride_wk, stride_om, K_SPLIT, SPLIT_K,
    BN: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
    HILO: tl.constexpr, OUT_F32: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_m = pid_m * BM + tl.arange(0, BM)
    m_mask = offs_m < M
    offs_k = pid_k * K_SPLIT + tl.arange(0, BK)
    w_ptrs = W + offs_n[:, None].to(tl.int64) * stride_wn + offs_k[None, :].to(tl.int64) * stride_wk
    w_lo_ptrs = W_LO + offs_n[:, None].to(tl.int64) * stride_wn + offs_k[None, :].to(tl.int64) * stride_wk
    x_ptrs = X + offs_m[None, :] * stride_xm + offs_k[:, None]

    acc = tl.zeros((BN, BM), dtype=tl.float32)
    for k in range(0, K_SPLIT, BK):
        xt = tl.load(x_ptrs + k, mask=m_mask[None, :], other=0.0)
        w = tl.load(w_ptrs + k * stride_wk, eviction_policy="evict_first")
        acc = tl.dot(w, xt, acc)
        if HILO:
            w_lo = tl.load(w_lo_ptrs + k * stride_wk, eviction_policy="evict_first")
            acc = tl.dot(w_lo, xt, acc)

    # acc[n, m] is out[m, n]: rows of the tile are output columns.
    out_ptrs = OUT + offs_m[None, :] * stride_om + offs_n[:, None]
    if SPLIT_K == 1:
        tl.store(out_ptrs, acc if OUT_F32 else acc.to(tl.bfloat16), mask=m_mask[None, :])
    else:
        tile = pid_m * tl.num_programs(0) + pid_n
        loc = tl.arange(0, BN)[:, None] * BM + tl.arange(0, BM)[None, :]
        ws_tile = WS + tile.to(tl.int64) * (SPLIT_K * BN * BM)
        tl.store(ws_tile + pid_k * (BN * BM) + loc, acc, cache_modifier=".cg")
        tl.debug_barrier()
        ticket = tl.atomic_add(CNT + tile, 1, sem="acq_rel", scope="gpu")
        if ticket == SPLIT_K - 1:
            total = tl.zeros((BN, BM), dtype=tl.float32)
            # Partials in a fixed order, four loads in flight per step.
            for s0 in range(0, SPLIT_K, 4):
                for u in tl.static_range(4):
                    total += tl.load(
                        ws_tile + (s0 + u) * (BN * BM) + loc,
                        mask=(loc >= 0) & (s0 + u < SPLIT_K),
                        other=0.0,
                        cache_modifier=".cg",
                    )
            tl.store(out_ptrs, total if OUT_F32 else total.to(tl.bfloat16), mask=m_mask[None, :])
            tl.atomic_xchg(CNT + tile, 0, sem="relaxed", scope="gpu")


def _m_bucket(m: int) -> int:
    return 8 if m <= 8 else max(16, triton.next_power_of_2(m))


def _block_m(m: int) -> int:
    return 16 if m <= 16 else 32 if m <= 32 else 64


def _num_sms(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def _default_config(m: int, n: int, k: int, num_sms: int) -> Tuple[int, int, int, int, int]:
    """64-row weight tiles; K split until the grid is about one CTA per SM."""
    bn = 64 if n % 64 == 0 else 32 if n % 32 == 0 else 16
    tiles = (n // bn) * triton.cdiv(m, _block_m(m))
    split = 1
    while tiles * split * 2 <= num_sms and k % (split * 512) == 0:
        split *= 2
    bk = 256 if (k // split) % 512 == 0 else 128
    return bn, bk, split, 4, 4


def get_config(m: int, n: int, k: int, device: torch.device) -> Tuple[int, int, int, int, int]:
    cfg = _CONFIGS.get((n, k), {}).get(_m_bucket(m))
    return cfg if cfg is not None else _default_config(m, n, k, _num_sms(device))


def use_hopper_bf16_splitk(m: int, n: int, k: int, max_m: int = MAX_M) -> bool:
    """Shapes this kernel handles: up to max_m tokens, N a multiple of 16, K of 256."""
    return 1 <= m <= max_m and n % 16 == 0 and n >= 16 and k % 256 == 0 and k > 0


def use_hopper_bf16_splitk_tuned(m: int, n: int, k: int) -> bool:
    """Linear-layer dispatch: supported shapes with a measured config only.

    Untuned shapes keep cuBLAS, which the default config does not always beat.
    """
    tuned = _CONFIGS.get((n, k), {})
    return use_hopper_bf16_splitk(m, n, k) and _m_bucket(m) in tuned


@functools.lru_cache(maxsize=None)
def _is_sm90(device_index: int) -> bool:
    return torch.cuda.get_device_capability(device_index)[0] == 9


def use_hopper_bf16_splitk_router(x: torch.Tensor, w_hi: torch.Tensor) -> bool:
    """The FP32 hi/lo router GEMM (``x @ (w_hi + w_lo).T``) on SM90."""
    return (
        x.is_cuda
        and x.dim() == 2
        and x.is_contiguous()
        and _is_sm90(x.device.index)
        and use_hopper_bf16_splitk(
            x.shape[0], w_hi.shape[0], w_hi.shape[1], max_m=MAX_M_HILO
        )
    )


_scratch: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]] = {}


def _split_k_scratch(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """(FP32 partials, zeroed tickets), one pair per (device, stream).

    Every launch leaves its tickets at zero, so launches on one stream share
    the pair; kernels on different streams may overlap, so each has its own.
    """
    key = (device.index, torch.cuda.current_stream(device).cuda_stream)
    scratch = _scratch.get(key)
    if scratch is None:
        scratch = (
            torch.empty(_WORKSPACE_FLOATS, dtype=torch.float32, device=device),
            torch.zeros(_NUM_COUNTERS, dtype=torch.int32, device=device),
        )
        _scratch[key] = scratch
    return scratch


def hopper_bf16_splitk_gemm(
    x: torch.Tensor,
    w: torch.Tensor,
    w_lo: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``x[M, K] @ w[N, K].T``; BF16 output, or FP32 output of ``x @ (w + w_lo).T``.

    x is BF16 with unit stride along K; w (and w_lo, same strides) is BF16 in
    either [N, K] row-major or a transposed view of a [K, N] buffer.
    See ``use_hopper_bf16_splitk`` for the supported sizes.
    """
    m, k = x.shape
    n = w.shape[0]
    hilo = w_lo is not None
    assert x.dtype == w.dtype == torch.bfloat16 and w.shape[1] == k
    assert x.stride(1) == 1 and 1 in w.stride()
    assert not hilo or (w_lo.shape == w.shape and w_lo.stride() == w.stride())
    bn, bk, split, warps, stages = get_config(m, n, k, x.device)
    bm = _block_m(m)
    # Hopper has 227 KiB of shared memory per CTA; keep the pipeline under 200 KiB.
    while stages > 2 and stages * (bn * (2 if hilo else 1) + bm) * bk * 2 > 200 * 1024:
        stages -= 1
    tiles = (n // bn) * triton.cdiv(m, bm)
    while split > 1 and tiles * split * bn * bm > _WORKSPACE_FLOATS:
        split //= 2
    grid = (n // bn, split, triton.cdiv(m, bm))
    if out is None:
        out = torch.empty((m, n), dtype=torch.float32 if hilo else torch.bfloat16, device=x.device)
    if split > 1:
        assert tiles <= _NUM_COUNTERS
        ws, cnt = _split_k_scratch(x.device)
    else:
        ws = cnt = out  # unused
    _splitk_gemm_kernel[grid](
        x, w, w_lo if hilo else w, out, ws, cnt, m, x.stride(0), w.stride(0), w.stride(1), out.stride(0),
        k // split, split, BN=bn, BM=bm, BK=bk, HILO=hilo, OUT_F32=hilo,
        num_warps=warps, num_stages=stages,
    )
    return out
