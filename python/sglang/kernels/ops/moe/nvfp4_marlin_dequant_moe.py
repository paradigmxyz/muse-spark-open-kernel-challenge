"""Large-batch path for NVFP4 MoE experts held in Marlin's repacked layout.

Marlin dequantizes the 4-bit weights inside every tile it multiplies, which
keeps small batches fast but leaves Hopper's BF16 tensor cores underused once
each expert sees thousands of tokens. For such batches this module instead
dequantizes a chunk of experts at a time into a BF16 scratch and runs both
expert GEMMs with ``torch.nn.functional.grouped_mm``.

The result follows Marlin's numerics step by step:

* Marlin feeds its MMA ``bf16(e2m1 * 2**-126 * S)``, where ``S`` is the scale
  byte written by ``nvfp4_marlin_process_scales``: its BF16 bits are
  ``(b & 0x7F) << 4`` plus the sign, so ``S = s * 2**7`` for ``s >= 2**-6``,
  and a block whose scale is an E4M3 subnormal (``b < 128``) contributes zero.
  The dequant writes the same values times ``2**119`` (``e2m1 * s``), which is
  exact in BF16 and leaves every product and FP32 partial sum the same up to
  that power of two.
* Marlin's epilogue is ``bf16(bf16(acc) * g)`` with the BF16 global scale
  ``g`` processed by ``nvfp4_marlin_process_global_scale``; for GEMM1 it uses
  the expert's single (gate) global scale for both halves. The activation and
  scatter kernels below apply the same rounding with ``g * 2**-119``.
* SiLU-and-mul is computed in FP32 and rounded once to BF16, as
  ``silu_and_mul`` does.

The only difference from Marlin is the FP32 accumulation order inside the two
GEMMs. Every accumulator is FP32 and every activation stays BF16.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

# Every expert segment is padded to a multiple of this many rows (and to at
# least this many), so no grouped-GEMM group is empty or misaligned.
_SEGMENT_ALIGN = 16
# The dequant writes ``e2m1 * s``; Marlin's operand is that value * 2**-119.
_SCALE_SHIFT = 119
_PROGRAMS_PER_SM = 4
_ROUTE_BLOCK = 128
_DEQUANT_BLOCK_K = 128


@triton.jit
def _decode_nvfp4(code, scale_byte):
    # Marlin's processed scale byte -> s * 2**-7 (zero below 128), times the
    # e2m1 value of the 4-bit code; exact in FP32.
    scale = tl.where(
        scale_byte >= 128,
        (1015021568 + ((scale_byte & 127) << 20)).to(tl.float32, bitcast=True),
        0.0,
    )
    magnitude = tl.where(
        (code & 6) == 0, (code & 1) * 1056964608, ((code & 7) << 22) + 1056964608
    )
    value = (magnitude | ((code & 8) << 28)).to(tl.float32, bitcast=True)
    return value * scale


@triton.jit
def _dequant_kernel(
    q_ptr,
    s_ptr,
    out_ptr,
    q_expert_stride,
    s_expert_stride,
    out_expert_stride,
    SIZE_N: tl.constexpr,
    SIZE_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # One program writes 64 (n) x BLOCK_K (k) of one expert. A Marlin tile is
    # 16 (k) x 64 (n): 128 int32 words at row k // 16, columns 128 * (n // 64).
    # Word 4 * (4 * tcc + kq) + w holds k = 16 * kt + 8 * dk_hi + 2 * kq + dk_lo
    # and n = 64 * nt + 16 * w + 8 * dnb + tcc in nibble dk_hi + 2 * dnb + 4 * dk_lo.
    # The scale of (kt, n) is byte kt * N + 64 * nt + 8 * tcc + 4 * (w // 2)
    # + 2 * dnb + w % 2 (marlin_permute_scales and the [0, 2, 1, 3] swap).
    expert = tl.program_id(2).to(tl.int64)
    nn = tl.arange(0, 64)
    k = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
    kt = k // 16
    kq = k % 16
    word_idx = (
        kt[None, :] * (2 * SIZE_N)
        + tl.program_id(0) * 128
        + (16 * (nn % 8) + nn // 16)[:, None]
        + (4 * ((kq % 8) // 2))[None, :]
    )
    word = tl.load(q_ptr + expert * q_expert_stride + word_idx)
    shift = 4 * ((4 * (kq % 2) + kq // 8)[None, :] + (2 * ((nn % 16) // 8))[:, None])
    code = (word >> shift) & 15
    col = 8 * (nn % 8) + 4 * ((nn // 16) // 2) + 2 * ((nn // 8) % 2) + (nn // 16) % 2
    scale_idx = kt[None, :] * SIZE_N + (tl.program_id(0) * 64 + col)[:, None]
    scale_byte = tl.load(s_ptr + expert * s_expert_stride + scale_idx).to(tl.int32)
    n = (tl.program_id(0) * 64 + nn).to(tl.int64)
    out = _decode_nvfp4(code, scale_byte & 255).to(tl.bfloat16)
    out_idx = n[:, None] * SIZE_K + k[None, :]
    tl.store(out_ptr + expert * out_expert_stride + out_idx, out)


def dequant_nvfp4_marlin(
    qweight: torch.Tensor, scales: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """Dequantize Marlin-repacked NVFP4 experts to BF16 ``e2m1 * block_scale``.

    ``qweight`` is ``[E, K / 16, 2 * N]`` int32 and ``scales`` the processed
    ``[E, K / 16, N]`` FP8 bytes; ``out`` is ``[E, N, K]`` BF16 (may be a view
    into a scratch buffer). Multiply by Marlin's processed global scale times
    ``2**-119`` to get the weights Marlin multiplies with.
    """
    num_experts, size_k_tiles, packed_n = qweight.shape
    size_n, size_k = packed_n // 2, size_k_tiles * 16
    assert out.shape == (num_experts, size_n, size_k) and out.stride(2) == 1
    assert size_n % 64 == 0 and size_k % _DEQUANT_BLOCK_K == 0
    scale_bytes = scales.view(torch.uint8)
    grid = (size_n // 64, size_k // _DEQUANT_BLOCK_K, num_experts)
    _dequant_kernel[grid](
        qweight,
        scale_bytes,
        out,
        qweight.stride(0),
        scale_bytes.stride(0),
        out.stride(0),
        SIZE_N=size_n,
        SIZE_K=size_k,
        BLOCK_K=_DEQUANT_BLOCK_K,
        num_warps=4,
    )
    return out


@triton.jit(do_not_specialize=["num_routes"])
def _route_rank_kernel(
    ids_ptr, rank_ptr, count_ptr, num_routes, E: tl.constexpr, BLOCK: tl.constexpr
):
    # rank of every local route within its expert, and the per-expert counts
    route = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_range = route < num_routes
    expert = tl.load(ids_ptr + route, mask=in_range, other=-1)
    valid = in_range & (expert >= 0) & (expert < E)
    expert = tl.where(valid, expert, -1)
    one_hot = (expert[:, None] == tl.arange(0, E)[None, :]).to(tl.int32)
    hist = tl.sum(one_hot, axis=0)
    base = tl.atomic_add(count_ptr + tl.arange(0, E), hist, mask=hist > 0)
    base = tl.where(hist > 0, base, 0)
    rank = tl.sum(one_hot * (tl.cumsum(one_hot, axis=0) - one_hot + base[None, :]), 1)
    tl.store(rank_ptr + route, tl.where(valid, rank, -1), mask=in_range)


@triton.jit(do_not_specialize=["rows"])
def _segment_kernel(
    count_ptr,
    start_ptr,
    offs_ptr,
    chunk_base_ptr,
    rows,
    E: tl.constexpr,
    EC: tl.constexpr,
    ALIGN: tl.constexpr,
):
    # Expert e = c * EC + j gets max(count rounded up to ALIGN, ALIGN) rows.
    # offs[e] is its end relative to chunk c (the grouped GEMM offsets, clamped
    # to the chunk window), start[e] its first global row, chunk_base[c] the
    # first global row of chunk c.
    NC: tl.constexpr = E // EC
    e = tl.arange(0, NC)[:, None] * EC + tl.arange(0, EC)[None, :]
    pad = tl.maximum((tl.load(count_ptr + e) + ALIGN - 1) // ALIGN * ALIGN, ALIGN)
    rel_end = tl.cumsum(pad, axis=1)
    total = tl.sum(pad, axis=1)
    chunk_base = tl.cumsum(total, axis=0) - total
    tl.store(offs_ptr + e, tl.minimum(rel_end, rows))
    tl.store(start_ptr + e, chunk_base[:, None] + rel_end - pad)
    tl.store(chunk_base_ptr + tl.arange(0, NC), chunk_base)


@triton.jit(do_not_specialize=["num_routes"])
def _row_route_kernel(
    ids_ptr, rank_ptr, start_ptr, row_route_ptr, num_routes, BLOCK: tl.constexpr
):
    # row_route[row] = the route stored in that row (padding rows keep -1)
    route = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    rank = tl.load(rank_ptr + route, mask=route < num_routes, other=-1)
    ok = rank >= 0
    expert = tl.load(ids_ptr + route, mask=ok, other=0)
    row = tl.load(start_ptr + expert, mask=ok, other=0) + rank
    tl.store(row_route_ptr + row, route, mask=ok)


@triton.jit(do_not_specialize=["chunk", "last_expert"])
def _gather_kernel(
    x_ptr,
    out_ptr,
    row_route_ptr,
    chunk_base_ptr,
    offs_ptr,
    chunk,
    last_expert,
    stride_x,
    stride_out,
    TOPK: tl.constexpr,
    K: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
):
    # out[r] = x[route(r) // TOPK] for the rows of one chunk (persistent loop)
    num_rows = tl.load(offs_ptr + last_expert)
    base = tl.load(chunk_base_ptr + chunk)
    col_blocks: tl.constexpr = K // BLOCK_C
    num_blocks = tl.cdiv(num_rows, BLOCK_R) * col_blocks
    for it in range(tl.program_id(0), num_blocks, NUM_PROGRAMS):
        r = (it // col_blocks) * BLOCK_R + tl.arange(0, BLOCK_R)
        col = (it % col_blocks) * BLOCK_C + tl.arange(0, BLOCK_C)
        route = tl.load(row_route_ptr + base + r, mask=r < num_rows, other=-1)
        ok = route >= 0
        src = (tl.where(ok, route, 0) // TOPK).to(tl.int64)
        v = tl.load(x_ptr + src[:, None] * stride_x + col[None, :], mask=ok[:, None])
        dst = out_ptr + r.to(tl.int64)[:, None] * stride_out + col[None, :]
        tl.store(dst, v, mask=ok[:, None])


@triton.jit(do_not_specialize=["chunk", "last_expert"])
def _scaled_silu_and_mul_kernel(
    h_ptr,
    out_ptr,
    row_route_ptr,
    ids_ptr,
    chunk_base_ptr,
    offs_ptr,
    gscale_ptr,
    chunk,
    last_expert,
    stride_h,
    stride_out,
    N: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
):
    # out[r] = silu(bf16(h[r, :N] * g)) * bf16(h[r, N:] * g), g = the expert's
    # GEMM1 global scale: Marlin's GEMM1 epilogue followed by silu_and_mul.
    num_rows = tl.load(offs_ptr + last_expert)
    base = tl.load(chunk_base_ptr + chunk)
    col_blocks: tl.constexpr = N // BLOCK_C
    num_blocks = tl.cdiv(num_rows, BLOCK_R) * col_blocks
    for it in range(tl.program_id(0), num_blocks, NUM_PROGRAMS):
        r = (it // col_blocks) * BLOCK_R + tl.arange(0, BLOCK_R)
        col = (it % col_blocks) * BLOCK_C + tl.arange(0, BLOCK_C)
        route = tl.load(row_route_ptr + base + r, mask=r < num_rows, other=-1)
        ok = route >= 0
        expert = tl.load(ids_ptr + route, mask=ok, other=0)
        g = tl.load(gscale_ptr + expert, mask=ok, other=0.0)[:, None]
        h = h_ptr + r.to(tl.int64)[:, None] * stride_h + col[None, :]
        gate = tl.load(h, mask=ok[:, None], other=0.0).to(tl.float32) * g
        up = tl.load(h + N, mask=ok[:, None], other=0.0).to(tl.float32) * g
        gate = gate.to(tl.bfloat16).to(tl.float32)
        up = up.to(tl.bfloat16).to(tl.float32)
        act = gate / (1.0 + tl.exp(-gate)) * up
        dst = out_ptr + r.to(tl.int64)[:, None] * stride_out + col[None, :]
        tl.store(dst, act.to(tl.bfloat16), mask=ok[:, None])


@triton.jit(do_not_specialize=["chunk", "last_expert"])
def _scaled_scatter_kernel(
    y_ptr,
    out_ptr,
    row_route_ptr,
    ids_ptr,
    chunk_base_ptr,
    offs_ptr,
    gscale_ptr,
    chunk,
    last_expert,
    stride_y,
    stride_out,
    K: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
):
    # out[route(r)] = bf16(y[r] * g), g = the expert's GEMM2 global scale
    num_rows = tl.load(offs_ptr + last_expert)
    base = tl.load(chunk_base_ptr + chunk)
    col_blocks: tl.constexpr = K // BLOCK_C
    num_blocks = tl.cdiv(num_rows, BLOCK_R) * col_blocks
    for it in range(tl.program_id(0), num_blocks, NUM_PROGRAMS):
        r = (it // col_blocks) * BLOCK_R + tl.arange(0, BLOCK_R)
        col = (it % col_blocks) * BLOCK_C + tl.arange(0, BLOCK_C)
        route = tl.load(row_route_ptr + base + r, mask=r < num_rows, other=-1)
        ok = route >= 0
        expert = tl.load(ids_ptr + route, mask=ok, other=0)
        g = tl.load(gscale_ptr + expert, mask=ok, other=0.0)[:, None]
        src = y_ptr + r.to(tl.int64)[:, None] * stride_y + col[None, :]
        v = tl.load(src, mask=ok[:, None], other=0.0).to(tl.float32) * g
        dst = out_ptr + tl.where(ok, route, 0).to(tl.int64)[:, None] * stride_out
        tl.store(dst + col[None, :], v.to(tl.bfloat16), mask=ok[:, None])


def _chunk_rows(num_tokens: int, topk: int, experts_per_chunk: int) -> int:
    # Top-k ids are distinct, so a chunk holds at most min(ec * T, T * topk)
    # routes; padding adds fewer than _SEGMENT_ALIGN rows per expert, or exactly
    # _SEGMENT_ALIGN for an expert without routes.
    rows = min(experts_per_chunk, topk) * num_tokens
    rows += experts_per_chunk * _SEGMENT_ALIGN
    return triton.cdiv(rows, 128) * 128


def scratch_bytes(
    num_tokens: int,
    topk: int,
    num_experts: int,
    size_n: int,
    size_k: int,
    experts_per_chunk: int,
) -> int:
    """Peak device bytes one call allocates (BF16 buffers and int32 routing)."""
    routes = num_tokens * topk
    rows = _chunk_rows(num_tokens, topk, experts_per_chunk)
    bf16_elems = (
        routes * size_k
        + rows * max(size_n, size_k)
        + rows * max(2 * size_n, size_k)
        + experts_per_chunk * 2 * size_n * size_k
    )
    return 2 * bf16_elems + 4 * (3 * routes + num_experts * (_SEGMENT_ALIGN + 4))


def plan_experts_per_chunk(
    num_tokens: int,
    topk: int,
    num_experts: int,
    size_n: int,
    size_k: int,
    max_scratch_bytes: int,
) -> Optional[int]:
    """Largest power-of-two chunk of experts whose scratch fits the budget."""
    experts_per_chunk = num_experts
    while experts_per_chunk >= 1:
        if num_experts % experts_per_chunk == 0 and (
            scratch_bytes(
                num_tokens, topk, num_experts, size_n, size_k, experts_per_chunk
            )
            <= max_scratch_bytes
        ):
            return experts_per_chunk
        experts_per_chunk //= 2
    return None


def nvfp4_marlin_dequant_moe(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    w13_weight: torch.Tensor,
    w13_weight_scale: torch.Tensor,
    w13_global_scale: torch.Tensor,
    w2_weight: torch.Tensor,
    w2_weight_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
    experts_per_chunk: int,
    weight_layout: str = "marlin",
) -> torch.Tensor:
    """Un-combined SwiGLU expert outputs for NVFP4 experts.

    ``topk_ids`` holds local expert ids (``-1`` for routes to other ranks).
    Returns ``[T * topk, K]`` BF16 with one row per route; rows of ``-1``
    routes are left undefined, as on the Marlin path. With ``weight_layout``
    ``"marlin"`` the weights and scales are the tensors
    ``prepare_moe_nvfp4_layer_for_marlin`` produces; with ``"grouped"`` they
    are those of ``repack_nvfp4_experts`` (nvfp4_grouped_layout.py), which
    dequantize to the same values. The global scales are Marlin's processed
    per-expert scales ``[E]`` in both cases. Every buffer size depends only on
    the shapes and ``experts_per_chunk``, and nothing synchronizes with the
    host, so the call can be captured in a CUDA graph.
    """
    num_tokens, size_k = hidden_states.shape
    topk = topk_ids.shape[1]
    num_experts = w13_weight.shape[0]
    if weight_layout == "marlin":
        size_n = w2_weight.shape[1] * 16

        def dequant(qweight, scales, out, gate_up):
            return dequant_nvfp4_marlin(qweight, scales, out)

    elif weight_layout == "grouped":
        from sglang.kernels.ops.moe.nvfp4_grouped_layout import (
            K_STEP,
            dequant_nvfp4_grouped,
        )

        size_n = w2_weight.shape[2] * K_STEP
        dequant = dequant_nvfp4_grouped
    else:
        raise ValueError(f"unknown NVFP4 weight layout {weight_layout!r}")
    assert num_experts & (num_experts - 1) == 0
    assert num_experts % experts_per_chunk == 0
    assert size_n % 256 == 0 and size_k % 512 == 0
    assert w13_global_scale.shape == (num_experts,)
    assert w2_global_scale.shape == (num_experts,)
    device, dtype = hidden_states.device, hidden_states.dtype
    num_routes = num_tokens * topk
    ids = topk_ids.reshape(-1).to(torch.int32).contiguous()
    rows = _chunk_rows(num_tokens, topk, experts_per_chunk)
    num_chunks = num_experts // experts_per_chunk
    # Marlin's epilogue scales, divided by the 2**119 the dequant multiplies in
    g13 = w13_global_scale.float() * 2.0**-_SCALE_SHIFT
    g2 = w2_global_scale.float() * 2.0**-_SCALE_SHIFT
    num_programs = (
        torch.cuda.get_device_properties(device).multi_processor_count
        * _PROGRAMS_PER_SM
    )

    counts = torch.zeros((num_experts,), dtype=torch.int32, device=device)
    rank = torch.empty((num_routes,), dtype=torch.int32, device=device)
    start = torch.empty((num_experts,), dtype=torch.int32, device=device)
    offs = torch.empty((num_experts,), dtype=torch.int32, device=device)
    chunk_base = torch.empty((num_chunks,), dtype=torch.int32, device=device)
    row_route = torch.full(
        (num_routes + num_experts * _SEGMENT_ALIGN,),
        -1,
        dtype=torch.int32,
        device=device,
    )
    route_grid = (triton.cdiv(num_routes, _ROUTE_BLOCK),)
    _route_rank_kernel[route_grid](
        ids, rank, counts, num_routes, E=num_experts, BLOCK=_ROUTE_BLOCK
    )
    _segment_kernel[(1,)](
        counts,
        start,
        offs,
        chunk_base,
        rows,
        E=num_experts,
        EC=experts_per_chunk,
        ALIGN=_SEGMENT_ALIGN,
        num_warps=1,
    )
    _row_route_kernel[route_grid](
        ids, rank, start, row_route, num_routes, BLOCK=_ROUTE_BLOCK
    )

    out = torch.empty((num_routes, size_k), dtype=dtype, device=device)
    rows_buf = torch.empty((rows, max(size_n, size_k)), dtype=dtype, device=device)
    gemm1_in, gemm2_in = rows_buf[:, :size_k], rows_buf[:, :size_n]
    weights = torch.empty(
        (experts_per_chunk * 2 * size_n * size_k,), dtype=dtype, device=device
    )
    for chunk in range(num_chunks):
        first = chunk * experts_per_chunk
        experts = slice(first, first + experts_per_chunk)
        last = first + experts_per_chunk - 1
        w13 = weights.view(experts_per_chunk, 2 * size_n, size_k)
        dequant(w13_weight[experts], w13_weight_scale[experts], w13, True)
        _gather_kernel[(num_programs,)](
            hidden_states,
            gemm1_in,
            row_route,
            chunk_base,
            offs,
            chunk,
            last,
            hidden_states.stride(0),
            gemm1_in.stride(0),
            TOPK=topk,
            K=size_k,
            BLOCK_R=16,
            BLOCK_C=512,
            NUM_PROGRAMS=num_programs,
        )
        h = F.grouped_mm(
            gemm1_in, w13.transpose(1, 2), offs=offs[experts], out_dtype=dtype
        )
        _scaled_silu_and_mul_kernel[(num_programs,)](
            h,
            gemm2_in,
            row_route,
            ids,
            chunk_base,
            offs,
            g13,
            chunk,
            last,
            h.stride(0),
            gemm2_in.stride(0),
            N=size_n,
            BLOCK_R=32,
            BLOCK_C=256,
            NUM_PROGRAMS=num_programs,
        )
        del h
        w2 = weights[: experts_per_chunk * size_k * size_n].view(
            experts_per_chunk, size_k, size_n
        )
        dequant(w2_weight[experts], w2_weight_scale[experts], w2, False)
        y = F.grouped_mm(
            gemm2_in, w2.transpose(1, 2), offs=offs[experts], out_dtype=dtype
        )
        _scaled_scatter_kernel[(num_programs,)](
            y,
            out,
            row_route,
            ids,
            chunk_base,
            offs,
            g2,
            chunk,
            last,
            y.stride(0),
            out.stride(0),
            K=size_k,
            BLOCK_R=16,
            BLOCK_C=512,
            NUM_PROGRAMS=num_programs,
        )
        del y
    return out
