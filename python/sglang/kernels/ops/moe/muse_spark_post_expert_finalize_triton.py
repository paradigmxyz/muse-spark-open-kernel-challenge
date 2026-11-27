from typing import Optional

import torch
import triton
import triton.language as tl

_MIN_TOKENS_FOR_FUSED = 32


@triton.jit
def _post_expert_norm_weighted_sum_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    out_ptr,
    ids_ptr,
    rows_ptr,
    slots_ptr,
    expert_scales_ptr,
    row_experts_ptr,
    final_ptr,
    row_offset,
    num_rows,
    push_ptrs_ptr,
    push_rows,
    push_slot,
    push_epoch,
    push_flags_offset,
    TOPK: tl.constexpr,
    H: tl.constexpr,
    eps,
    APPLY_NORM: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    WEIGHT_FIRST: tl.constexpr,
    HAS_IDS: tl.constexpr,
    HAS_ROWS: tl.constexpr,
    ACCUMULATE: tl.constexpr,
    HAS_ROW_SCALE: tl.constexpr,
    HAS_FINAL: tl.constexpr,
    PUSH: tl.constexpr,
    ROUND_PRODUCT: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid = tl.program_id(0)
    if ACCUMULATE:
        # One program per permuted row; the token's lowest row in this part
        # combines and writes, the others exit once they know it.
        tok = tl.load(slots_ptr + pid) // TOPK
        owner = num_rows
        # The token's first and last permuted rows over all parts.
        first_row = row_offset + num_rows
        last_row = -1
        for k in tl.static_range(TOPK):
            permuted_row = tl.load(rows_ptr + tok * TOPK + k)
            row = permuted_row - row_offset
            live = (row >= 0) & (row < num_rows)
            owner = tl.minimum(owner, tl.where(live, row, num_rows))
            if HAS_FINAL:
                first_row = tl.minimum(
                    first_row, tl.where(permuted_row >= 0, permuted_row, first_row)
                )
                last_row = tl.maximum(last_row, permuted_row)
        if owner != pid:
            return
    else:
        tok = pid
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
        if HAS_ROWS:
            permuted_row = tl.load(rows_ptr + tok * TOPK + k)
            row = permuted_row - row_offset
            live = (row >= 0) & (row < num_rows)
            base = row.to(tl.int64) * H
        if live:
            x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
            if HAS_ROW_SCALE:
                # Rounded once, as Marlin's BF16 global-scale epilogue.
                expert = tl.load(row_experts_ptr + row)
                scale = tl.load(expert_scales_ptr + expert).to(tl.float32)
                x = (x * scale).to(x_ptr.dtype.element_ty).to(tl.float32)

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

    if ACCUMULATE:
        if HAS_FINAL:
            if first_row >= row_offset:
                total = acc + 0.0
            else:
                total = tl.load(out_ptr + tok * H + offs, mask=mask) + acc
            if last_row < row_offset + num_rows:
                final = total.to(final_ptr.dtype.element_ty)
                if PUSH:
                    # Row `push_slot + tok % push_rows` of rank `tok // push_rows`'s
                    # buffer and its flag; see `push_reduce_rows`.
                    dst = tl.load(push_ptrs_ptr + tok // push_rows)
                    push_row = push_slot + tok % push_rows
                    data = dst.to(tl.pointer_type(final_ptr.dtype.element_ty))
                    tl.store(
                        data + push_row.to(tl.int64) * H + offs, final, mask=mask
                    )
                    flags = (dst + push_flags_offset).to(tl.pointer_type(tl.int32))
                    tl.store(flags + push_row, push_epoch)
                else:
                    tl.store(final_ptr + tok * H + offs, final, mask=mask)
            else:
                tl.store(out_ptr + tok * H + offs, total, mask=mask)
        else:
            prev = tl.load(out_ptr + tok * H + offs, mask=mask, other=0.0)
            tl.store(out_ptr + tok * H + offs, prev + acc, mask=mask)
    else:
        tl.store(out_ptr + tok * H + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)


def fused_post_expert_norm_weighted_sum(
    expert_output: torch.Tensor,
    topk_scores: torch.Tensor,
    norm_weight: Optional[torch.Tensor] = None,
    eps: float = 1e-8,
    weight_first: bool = True,
    apply_norm: bool = True,
    slot_expert_ids: Optional[torch.Tensor] = None,
    round_product: bool = False,
    expanded_idx_to_permuted_idx: Optional[torch.Tensor] = None,
    permuted_row_offset: int = 0,
    permuted_idx_to_expanded_idx: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    accumulate: bool = False,
    expert_scales: Optional[torch.Tensor] = None,
    row_experts: Optional[torch.Tensor] = None,
    final_out: Optional[torch.Tensor] = None,
    push: Optional[tuple[torch.Tensor, int, int, int, int]] = None,
) -> torch.Tensor:
    """Normalize and combine experts without reading inactive slots.

    round_product preserves input-dtype multiplication before FP32 accumulation
    when combining an already normalized low-precision tensor.
    expanded_idx_to_permuted_idx [tokens, topk] gives each slot's permuted row,
    or -1; expert_output [rows, hidden] holds rows permuted_row_offset onward,
    and slots outside them are skipped. accumulate adds into an FP32 out, so
    the permuted rows can be combined in parts; it needs each row's slot,
    permuted_idx_to_expanded_idx, and runs one program per row.
    With final_out, out need not be zeroed: a token's first part starts from
    zero and its last part stores the rounded sum to final_out (rows of tokens
    without permuted rows are left as they are).
    expert_scales[row_experts[r]] multiplies permuted row r first, rounded to
    the input dtype (a global-scale epilogue).
    push (peer addresses, rows per rank, slot row, epoch, flags byte offset)
    stores token t's final_out row on rank t // rows per rank instead; see
    `push_reduce_rows`.
    """
    assert final_out is None or accumulate
    assert push is None or final_out is not None
    assert (expert_scales is None) == (row_experts is None)
    assert expert_scales is None or expanded_idx_to_permuted_idx is not None
    x = expert_output.contiguous()
    if expanded_idx_to_permuted_idx is None:
        tokens, topk, hidden = x.shape
    else:
        (tokens, topk), hidden = expanded_idx_to_permuted_idx.shape, x.shape[-1]
    if out is None:
        out = torch.empty((tokens, hidden), dtype=x.dtype, device=x.device)
    if tokens == 0:
        return out
    if (
        tokens < _MIN_TOKENS_FOR_FUSED
        and slot_expert_ids is None
        and expanded_idx_to_permuted_idx is None
        and not round_product
        and not accumulate
    ):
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
        return out.copy_(y.sum(dim=1))

    block_h = triton.next_power_of_2(hidden)
    _post_expert_norm_weighted_sum_kernel[(x.shape[0] if accumulate else tokens,)](
        x,
        norm_weight.contiguous() if norm_weight is not None else x,
        topk_scores.contiguous(),
        out,
        slot_expert_ids.contiguous() if slot_expert_ids is not None else x,
        (
            expanded_idx_to_permuted_idx.contiguous()
            if expanded_idx_to_permuted_idx is not None
            else x
        ),
        permuted_idx_to_expanded_idx if accumulate else x,
        expert_scales if expert_scales is not None else x,
        row_experts if row_experts is not None else x,
        final_out if final_out is not None else x,
        permuted_row_offset,
        x.shape[0],
        *(push if push is not None else (x, 1, 0, 0, 0)),
        TOPK=topk,
        H=hidden,
        eps=eps,
        APPLY_NORM=apply_norm,
        HAS_WEIGHT=norm_weight is not None,
        WEIGHT_FIRST=weight_first,
        HAS_IDS=slot_expert_ids is not None,
        HAS_ROWS=expanded_idx_to_permuted_idx is not None,
        ACCUMULATE=accumulate,
        HAS_ROW_SCALE=expert_scales is not None,
        HAS_FINAL=final_out is not None,
        PUSH=push is not None,
        ROUND_PRODUCT=round_product,
        BLOCK_H=block_h,
        num_warps=8 if block_h >= 4096 else 4,
        num_stages=2,
    )
    return out


@triton.jit
def _push_reduce_rows_kernel(
    buffer_ptr,
    flags,
    out_ptr,
    slot_row,
    rows_per_source,
    epoch,
    SOURCES: tl.constexpr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    for source in tl.static_range(SOURCES):
        src_row = slot_row + source * rows_per_source + row
        if tl.load(flags + src_row) == epoch:
            x = tl.load(buffer_ptr + src_row.to(tl.int64) * H + offs, mask=mask)
            acc += x.to(tl.float32)
    tl.store(out_ptr + row * H + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)


def push_reduce_rows(
    buffer: torch.Tensor,
    flags: torch.Tensor,
    out: torch.Tensor,
    *,
    slot_row: int,
    rows_per_source: int,
    epoch: int,
    sources: int,
) -> torch.Tensor:
    """out[r] = sum over sources s, in order, of `buffer` row slot_row + s *
    rows_per_source + r, counting only rows whose int32 `flags` entry equals
    `epoch`; FP32 sum, one rounding.
    """
    hidden = out.shape[1]
    block_h = triton.next_power_of_2(hidden)
    if out.shape[0]:
        _push_reduce_rows_kernel[(out.shape[0],)](
            buffer,
            flags,
            out,
            slot_row,
            rows_per_source,
            epoch,
            SOURCES=sources,
            H=hidden,
            BLOCK_H=block_h,
            num_warps=8 if block_h >= 4096 else 4,
        )
    return out


__all__ = ["fused_post_expert_norm_weighted_sum", "push_reduce_rows"]
