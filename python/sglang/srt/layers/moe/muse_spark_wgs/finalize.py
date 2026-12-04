"""The per-token sum of a regrouped call (runner.run_regrouped).

Each token's local routes are read through pos from the call's per-route FP32 rows (the kernel's ybuf rows: the
expert's down output times the norm gain 1 + w', rounded where stock rounds), RMS-normalized and weighted, in slot
order, with the operations of stock's _post_expert_norm_weighted_sum_kernel
(sglang/kernels/ops/moe/muse_spark_post_expert_finalize_triton.py: APPLY_NORM, weight-first, the weight already
applied), the same block size, warps and stages, one program per token. A token without a local route gets +0.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _weighted_row(
    tok,
    y_ptr,
    pos_ptr,
    s_ptr,
    out_ptr,
    TOPK: tl.constexpr,
    H: tl.constexpr,
    eps,
    BLOCK_H: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H

    acc = tl.zeros([BLOCK_H], dtype=tl.float32)

    for k in tl.static_range(TOPK):
        q = tl.load(pos_ptr + tok * TOPK + k)
        if q >= 0:
            y = tl.load(y_ptr + q.to(tl.int64) * H + offs, mask=mask, other=0.0)
            var = tl.sum(y * y, axis=0) / H
            y = y * tl.rsqrt(var + eps)

            s = tl.load(s_ptr + tok * TOPK + k).to(tl.float32)
            product = y * s
            acc += product

    tl.store(out_ptr + tok * H + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _route_norm_weighted_sum_kernel(
    y_ptr,
    pos_ptr,
    s_ptr,
    out_ptr,
    TOPK: tl.constexpr,
    H: tl.constexpr,
    eps,
    BLOCK_H: tl.constexpr,
):
    _weighted_row(
        tl.program_id(0), y_ptr, pos_ptr, s_ptr, out_ptr, TOPK, H, eps, BLOCK_H
    )


@triton.jit
def _pass_norm_kernel(
    y, pos, scores, out, bounds, K: tl.constexpr, H: tl.constexpr, eps
):
    first = tl.load(bounds)
    end = tl.load(bounds + 1)
    for tok in range(first + tl.program_id(0), end, tl.num_programs(0)):
        _weighted_row(tok, y, pos, scores, out, K, H, eps, H)


def route_norm_pass(y, pos, scores, out, bounds, *, eps, programs):
    """Finalize the active token interval of a planned pass on the current stream."""
    _pass_norm_kernel[(programs,)](
        y,
        pos,
        scores,
        out,
        bounds,
        pos.shape[1],
        y.shape[1],
        eps,
        num_warps=8,
        num_stages=2,
    )


def route_norm_weighted_sum(
    y: torch.Tensor,
    pos: torch.Tensor,
    scores: torch.Tensor,
    out: torch.Tensor,
    *,
    eps: float,
) -> None:
    """out[t] = sum over slots k with pos[t, k] >= 0 of scores[t, k] x rmsnorm(y[pos[t, k]]), in slot order (bf16).

    y: FP32 [rows, H]; pos: int32 [T, top_k]; scores: FP32 [T, top_k]; out: [T, H], written in place.
    """
    tokens, topk = pos.shape
    hidden = y.shape[1]
    if not (
        y.dtype == torch.float32
        and pos.dtype == torch.int32
        and scores.dtype == torch.float32
        and tuple(scores.shape) == (tokens, topk)
        and tuple(out.shape) == (tokens, hidden)
        and all(t.is_contiguous() for t in (y, pos, scores, out))
    ):
        raise RuntimeError(
            "route_norm_weighted_sum: want contiguous FP32 y [rows, H], int32 pos and FP32 scores [T, top_k], "
            f"out [T, H]; got {y.dtype} {tuple(y.shape)}, {pos.dtype} {tuple(pos.shape)}, "
            f"{scores.dtype} {tuple(scores.shape)}, {tuple(out.shape)}"
        )
    if tokens == 0:
        return
    block_h = triton.next_power_of_2(hidden)
    _route_norm_weighted_sum_kernel[(tokens,)](
        y,
        pos,
        scores,
        out,
        TOPK=topk,
        H=hidden,
        eps=eps,
        BLOCK_H=block_h,
        num_warps=8 if block_h >= 4096 else 4,
        num_stages=2,
    )
