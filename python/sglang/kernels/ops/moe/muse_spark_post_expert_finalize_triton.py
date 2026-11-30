from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

_MIN_TOKENS_FOR_FUSED = 32

# The rows-in-registers kernel (muse_spark/post_expert_finalize.cuh) is for
# latency-bound launches: decode and verify batches; send mode (dst) uses it at any size.
_ROWS_IN_REGISTERS_MAX_TOKENS = 256
_ROWS_IN_REGISTERS_THREADS = 256
# 16-byte accesses a thread may hold across the reductions (top_k * packs).
_ROWS_IN_REGISTERS_MAX_VECS = 16


@cache_once
def _jit_rows_in_registers_module(hidden_size: int, topk: int, weight_first: bool, pdl: bool = True):
    args = make_cpp_args(
        hidden_size,
        topk,
        _ROWS_IN_REGISTERS_THREADS,
        weight_first,
        pdl and is_arch_support_pdl(),
    )
    return load_jit(
        "muse_spark_post_expert_finalize",
        *args,
        cuda_files=["muse_spark/post_expert_finalize.cuh"],
        cuda_wrappers=[("run", f"MuseSparkPostExpertFinalize<{args}>::run")],
    )


def _rows_in_registers_supported(
    x: torch.Tensor,
    topk_scores: torch.Tensor,
    norm_weight: Optional[torch.Tensor],
    slot_expert_ids: Optional[torch.Tensor],
    max_tokens: int = _ROWS_IN_REGISTERS_MAX_TOKENS,
) -> bool:
    """Whether the rows-in-registers kernel takes this launch: the normed,
    id-masked form on BF16 rows, at most max_tokens tokens, on sm_90, and a row that
    256 threads cover in whole 16-byte accesses."""
    if norm_weight is None or slot_expert_ids is None or not x.is_cuda:
        return False
    tokens, topk, hidden = x.shape
    vec_elems = _ROWS_IN_REGISTERS_THREADS * 8
    return (
        tokens <= max_tokens
        and hidden % vec_elems == 0
        and topk * (hidden // vec_elems) <= _ROWS_IN_REGISTERS_MAX_VECS
        and x.dtype == torch.bfloat16
        and norm_weight.dtype == torch.bfloat16
        and norm_weight.shape == (hidden,)
        and norm_weight.is_contiguous()
        and topk_scores.dtype == torch.float32
        and topk_scores.shape == (tokens, topk)
        and topk_scores.is_contiguous()
        and slot_expert_ids.dtype == torch.int32
        and slot_expert_ids.numel() == tokens * topk
        and slot_expert_ids.is_contiguous()
        and torch.cuda.get_device_capability(x.device)[0] == 9
    )


@triton.jit
def _post_expert_norm_weighted_sum_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    out_ptr,
    ids_ptr,
    TOPK: tl.constexpr,
    H: tl.constexpr,
    eps,
    APPLY_NORM: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    WEIGHT_FIRST: tl.constexpr,
    HAS_IDS: tl.constexpr,
    ROUND_PRODUCT: tl.constexpr,
    BLOCK_H: tl.constexpr,
    dst_ptr,
    shard,
    rank,
    W: tl.constexpr,
):
    tok = tl.program_id(0)
    if W:  # the ranks' row shares in turn: every link carries sums at once
        tok = tok % W * shard + tok // W
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H

    if HAS_WEIGHT:
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    acc = tl.zeros([BLOCK_H], dtype=tl.float32)

    for k in tl.static_range(TOPK):
        base = (tok * TOPK + k) * H
        live = True
        if HAS_IDS:
            live = tl.load(ids_ptr + tok * TOPK + k) >= 0
        if live:
            x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)

            if APPLY_NORM:
                if HAS_WEIGHT and WEIGHT_FIRST:
                    y = x * w
                    var = tl.sum(y * y, axis=0) / H
                    y = y * tl.rsqrt(var + eps)
                elif HAS_WEIGHT:
                    var = tl.sum(x * x, axis=0) / H
                    y = x * tl.rsqrt(var + eps) * w
                else:
                    var = tl.sum(x * x, axis=0) / H
                    y = x * tl.rsqrt(var + eps)
            else:
                y = x

            s = tl.load(s_ptr + tok * TOPK + k).to(tl.float32)
            product = y * s
            if ROUND_PRODUCT:
                product = product.to(x_ptr.dtype.element_ty).to(tl.float32)
            acc += product

    out = acc.to(out_ptr.dtype.element_ty)
    if W:
        # A row with a route here goes to its owner's buffer (dst_ptr: the ranks', mapped here).
        # The owner reads it behind the barrier of the masked exchange, which every rank's
        # stream launches (without PDL) only after this kernel has completed.
        sent = tok < 0
        for k in tl.static_range(TOPK):
            sent |= tl.load(ids_ptr + tok * TOPK + k) >= 0
        if sent:
            to = tl.load(dst_ptr + tok // shard).to(tl.pointer_type(out_ptr.dtype.element_ty))
            tl.store(to + (rank * shard + tok % shard) * H + offs, out, mask=mask)
    else:
        tl.store(out_ptr + tok * H + offs, out, mask=mask)


def fused_post_expert_norm_weighted_sum(
    expert_output: torch.Tensor,
    topk_scores: torch.Tensor,
    norm_weight: Optional[torch.Tensor] = None,
    eps: float = 1e-8,
    weight_first: bool = True,
    apply_norm: bool = True,
    slot_expert_ids: Optional[torch.Tensor] = None,
    round_product: bool = False,
    out: Optional[torch.Tensor] = None,
    dst: Optional[tuple] = None,  # (the ranks' buffers' addresses, this rank): the sums go there
) -> torch.Tensor:
    """Normalize and combine experts without reading inactive slots.

    round_product preserves input-dtype multiplication before FP32 accumulation
    when combining an already normalized low-precision tensor.
    """
    x = expert_output.contiguous()
    tokens, topk, hidden = x.shape
    if out is None:
        out = torch.empty((tokens, hidden), dtype=x.dtype, device=x.device)
    if tokens == 0:
        return out
    if tokens < _MIN_TOKENS_FOR_FUSED and slot_expert_ids is None and not round_product:
        y = x
        if apply_norm:
            f = y.float()
            if norm_weight is not None and weight_first:
                f = f * norm_weight.float()
                f = f * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + eps)
            elif norm_weight is not None:
                f = f * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + eps)
                f = f * norm_weight.float()
            else:
                f = f * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + eps)
            y = f
        else:
            y = y.float()
        y = y * topk_scores.float().unsqueeze(-1)
        return y.sum(dim=1).to(x.dtype)

    if (
        apply_norm
        and not round_product
        and _rows_in_registers_supported(x, topk_scores, norm_weight, slot_expert_ids, tokens if dst else _ROWS_IN_REGISTERS_MAX_TOKENS)
    ):
        # The send (dst) is launched without PDL: it starts when the experts' rows are complete.
        _jit_rows_in_registers_module(hidden, topk, weight_first, not dst).run(
            x,
            norm_weight,
            topk_scores,
            slot_expert_ids.view(tokens, topk),
            out,
            float(eps),
            dst[0] if dst else out,
            dst[1] if dst else -1,
        )
        return out
    block_h = triton.next_power_of_2(hidden)
    _post_expert_norm_weighted_sum_kernel[(tokens,)](
        x,
        norm_weight.contiguous() if norm_weight is not None else x,
        topk_scores.contiguous(),
        out,
        slot_expert_ids.contiguous() if slot_expert_ids is not None else x,
        TOPK=topk,
        H=hidden,
        eps=eps,
        APPLY_NORM=apply_norm,
        HAS_WEIGHT=norm_weight is not None,
        WEIGHT_FIRST=weight_first,
        HAS_IDS=slot_expert_ids is not None,
        ROUND_PRODUCT=round_product,
        BLOCK_H=block_h,
        num_warps=8 if block_h >= 4096 else 4,
        num_stages=2,
        dst_ptr=dst[0] if dst else x,
        shard=tokens // len(dst[0]) if dst else 0,
        rank=dst[1] if dst else 0,
        W=len(dst[0]) if dst else 0,
    )
    return out


__all__ = ["fused_post_expert_norm_weighted_sum"]
