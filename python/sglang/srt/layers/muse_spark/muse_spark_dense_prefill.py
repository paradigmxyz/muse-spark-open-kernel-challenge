"""Dense BF16 prefill of the Muse Spark routed experts on the Hopper MoE layout (``muse_spark_hopper_moe``).

For large eager prefill batches, the experts with enough routed rows are dequantized exactly into a bounded
BF16 scratch (an E2M1 value times an E4M3 block scale has at most six significant bits), two groups at a time
on a side stream, and run as cuBLAS GEMMs with FP32 reductions on two more streams, with Marlin's epilogue
order: round the accumulator to BF16, then one BF16 multiply by the expert's global scale, then SwiGLU.
Experts with few rows run on the Hopper MoE kernels. One host sync (the per-expert counts); the largest
experts come first and their dequant starts before it. For experts from ``_FUSED_MIN_ROWS`` rows, two
Triton kernels fuse the global-scale multiplies into the SwiGLU and into the output scatter, bit for bit
(checked at load). The output has the ``[tokens, top_k, hidden]`` layout of the Marlin path; slots of other
ranks' experts are left undefined, as there, and the finalize never reads them.
"""

from __future__ import annotations

import contextlib
import logging
from typing import Dict, Tuple

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_SIDE_STREAMS: Dict[Tuple[torch.device, int], torch.cuda.Stream] = {}
_WIDTH = 4096  # hidden = intermediate on the Hopper layout
_W, _B = tl.constexpr(_WIDTH), tl.constexpr(1024)
_FUSED_MIN_ROWS = 1 << 62  # until check_fused_epilogue passes


def _side_stream(device: torch.device, index: int = 0) -> torch.cuda.Stream:
    """0: the dequant; 1, 2: expert GEMMs, at top priority over the dequant."""
    stream = _SIDE_STREAMS.get((device, index))
    if stream is None:
        stream = torch.cuda.Stream(device=device, priority=-5 if index else 0)
        _SIDE_STREAMS[(device, index)] = stream
    return stream


@triton.jit
def _bf16_mul(x, s):  # torch's BF16 mul_ by a scalar (IEEE FP32 product, round to nearest even)
    return tl.inline_asm_elementwise(
        "{.reg .f32 t; mul.rn.f32 t, $1, $2; cvt.rn.bf16.f32 $0, t;}", "=h,f,f",
        [x, tl.full(x.shape, s, tl.float32)], dtype=tl.bfloat16, is_pure=True, pack=1)


@triton.jit
def _silu_kernel(h, act, s):
    # silu_and_mul(h.mul_(s)) bit for bit: activation.cuh's SiLU as nvcc --use_fast_math builds it (equal
    # on all 2^32 BF16 (gate, up) pairs)
    r = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1) * _B + tl.arange(0, _B)
    g = _bf16_mul(tl.load(h + r * 2 * _W + c).to(tl.float32), s).to(tl.float32)
    u = _bf16_mul(tl.load(h + r * 2 * _W + _W + c).to(tl.float32), s).to(tl.float32)
    tl.store(act + r * _W + c, tl.inline_asm_elementwise(
        "{.reg .f32 t; mul.ftz.f32 t, $1, 0fBFB8AA3B; ex2.approx.ftz.f32 t, t; add.ftz.f32 t, t, 0f3F800000;"
        " div.approx.ftz.f32 t, $1, t; mul.ftz.f32 t, t, $2; cvt.rn.bf16.f32 $0, t;}", "=h,f,f", [g, u],
        dtype=tl.bfloat16, is_pure=True, pack=1))


@triton.jit(do_not_specialize=["idx"])
def _scatter_kernel(y, idx, out, s):  # out[idx[r]] = y[r].mul_(s), bit for bit
    r = tl.program_id(0)
    c = tl.program_id(1) * _B + tl.arange(0, _B)
    v = _bf16_mul(tl.load(y + r.to(tl.int64) * _W + c).to(tl.float32), s)
    tl.store(out + tl.load(idx + r).to(tl.int64) * _W + c, v)


def check_fused_epilogue(device: torch.device) -> None:
    """At load: compile the fused kernels and compare them bit for bit with the unfused runtime ops on every
    BF16 gate value (16 x 4096, paired with a permutation of all BF16 up values) at two scales; experts
    from 384 rows use them only if all match."""
    global _FUSED_MIN_ROWS
    from sglang.kernels.ops.activation.activation import activation_module

    try:
        bits = torch.arange(65536, device=device)  # int64
        h0 = torch.cat([bits, bits * 40503 % 65536]).to(torch.int16).view(torch.bfloat16).view(2, 16, _WIDTH)
        h0, idx, ok = torch.cat([h0[0], h0[1]], dim=1), torch.arange(0, 32, 2, device=device), True
        for s in (1.0, 0.0172119140625):
            h, act, ref = h0.clone(), h0.new_empty((16, _WIDTH)), h0.new_empty((16, _WIDTH))
            out, ref_out = h0.new_zeros((32, _WIDTH)), h0.new_zeros((32, _WIDTH))
            _silu_kernel[(16, 4)](h, act, s)
            _scatter_kernel[(16, 4)](act, idx, out, s)
            activation_module(h.dtype).run_activation(h.mul_(s), ref, "silu")
            ref_out.view(torch.int64).index_copy_(0, idx, act.clone().mul_(s).view(torch.int64))
            ok = ok and torch.equal(act.view(torch.int16), ref.view(torch.int16))
            ok = ok and torch.equal(out.view(torch.int16), ref_out.view(torch.int16))
    except Exception as exc:  # noqa: BLE001 - keep the unfused ops
        ok = exc
    if ok is True:
        _FUSED_MIN_ROWS = 384
        logger.info("Muse Spark dense prefill: fused epilogue kernels enabled (bitwise check passed).")
    else:
        logger.warning("Muse Spark dense prefill: fused epilogue kernels off (%r).", ok)


@contextlib.contextmanager
def _fp32_reductions():
    """Keep cuBLAS BF16 GEMMs on FP32 reductions, as Marlin's FP32 reduce does.

    PyTorch lets cuBLAS use reduced-precision (BF16) split-K reductions by
    default; the dense path must not round partial sums more coarsely than the
    Marlin path it replaces.
    """
    matmul = torch.backends.cuda.matmul
    previous = matmul.allow_bf16_reduced_precision_reduction
    matmul.allow_bf16_reduced_precision_reduction = False
    try:
        yield
    finally:
        matmul.allow_bf16_reduced_precision_reduction = previous


@_fp32_reductions()
def dense_expert_outputs(layer, x, ids, group, kernel_rows, run_small, dequant_fn, scales) -> torch.Tensor:
    """Per-slot expert outputs ``[tokens, top_k, hidden]`` of the local routes (``ids``: local expert ids,
    -1 for other ranks'). ``dequant_fn(expert_ids, w13_out, w2_out)`` expands experts to BF16 ``[K, N]``;
    experts with fewer than ``kernel_rows`` rows take one ``run_small(rows, ids[rows, 1]) -> [rows, hidden]``
    call; ``scales``: the per-expert BF16 global scales (w13, w2) as floats. Eager only."""
    from sglang.kernels.ops.activation.activation import activation_module

    num_tokens, size_k = x.shape
    top_k, inter, num_experts = ids.shape[1], layer.intermediate_size_per_partition, layer.num_local_experts
    g13, g2 = scales
    min_dense = max(kernel_rows, 1)
    act_fn = activation_module(x.dtype).run_activation

    out = x.new_empty((num_tokens * top_k, size_k))
    out64 = out.view(torch.int64)
    flat = ids.reshape(-1)
    keys, order = torch.sort(flat, stable=True)  # other ranks' routes (-1) first
    # bounds[e + 1]: first route of local expert e
    bounds = torch.searchsorted(keys, torch.arange(-1, num_experts + 1, dtype=flat.dtype, device=x.device))
    dense_ids = torch.sort(bounds[2:] - bounds[1:-1], descending=True, stable=True)[1].int()
    main, side = torch.cuda.current_stream(x.device), _side_stream(x.device)
    gemm = [_side_stream(x.device, 1), _side_stream(x.device, 2)]
    ready, bufs = [None, None], []

    def dequant(slot, g0, g1, size=0):
        if size:
            bufs.append((x.new_empty((size, size_k, 2 * inter)), x.new_empty((size, inter, size_k))))
        with torch.cuda.stream(side):
            dequant_fn(dense_ids[g0:g1], *bufs[slot])
        ready[slot] = side.record_event()

    side.wait_stream(main)  # scratch blocks may have been used by earlier work on the main stream
    dequant(0, 0, group, group)  # the largest experts (group 0 if dense)
    b = bounds.tolist()  # the only host sync
    cnt = [b[e + 2] - b[e + 1] for e in range(num_experts)]
    start = [b[e + 1] - b[1] for e in range(num_experts)]
    dense = sorted((e for e in range(num_experts) if cnt[e] >= min_dense), key=lambda e: -cnt[e])
    small = [e for e in range(num_experts) if 0 < cnt[e] < min_dense]
    groups = [(g0, min(g0 + group, len(dense))) for g0 in range(0, len(dense), group)]
    if len(groups) > 1:
        dequant(1, *groups[1], group)
    if b[1] < flat.numel():
        pair_ids = order[b[1]:]
        x_sorted = x.index_select(0, pair_ids // top_k) if dense else None
        x_ready = main.record_event()
        if small:
            small_ids = torch.cat([pair_ids[start[e] : start[e] + cnt[e]] for e in small])
            y = run_small(x.index_select(0, small_ids // top_k), flat.index_select(0, small_ids).view(-1, 1))
            out64.index_copy_(0, small_ids, y.reshape(-1, size_k).view(torch.int64))
            del y
        free, n = [[], []], 0
        try:
            for gi, (g0, g1) in enumerate(groups):
                slot = gi % 2
                if 1 <= gi < len(groups) - 1:
                    for ev in free[1 - slot]:
                        side.wait_event(ev)
                    dequant(1 - slot, *groups[gi + 1])
                for stream in gemm:
                    stream.wait_event(x_ready)
                    stream.wait_event(ready[slot])
                for j, e in enumerate(dense[g0:g1]):
                    rows, s0, fused = cnt[e], start[e], cnt[e] >= _FUSED_MIN_ROWS
                    torch.cuda.set_stream(gemm[n % 2])
                    n += 1
                    h = torch.mm(x_sorted[s0 : s0 + rows], bufs[slot][0][j])
                    act = h.new_empty((rows, inter))
                    if fused:
                        _silu_kernel[(rows, 4)](h, act, g13[e])
                    else:
                        act_fn(h.mul_(g13[e]), act, "silu")
                    del h
                    y = torch.mm(act, bufs[slot][1][j])
                    del act
                    if fused:
                        _scatter_kernel[(rows, 4)](y, pair_ids[s0 : s0 + rows], out, g2[e])
                    else:
                        out64.index_copy_(0, pair_ids[s0 : s0 + rows], y.mul_(g2[e]).view(torch.int64))
                    del y
                free[slot] = [stream.record_event() for stream in gemm]
        finally:
            torch.cuda.set_stream(main)
        for stream in gemm:
            main.wait_stream(stream)
    main.wait_stream(side)
    return out.view(num_tokens, top_k, size_k)


__all__ = ["check_fused_epilogue", "dense_expert_outputs"]
