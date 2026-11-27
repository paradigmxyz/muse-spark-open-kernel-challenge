# Muse Spark Open NVFP4 routed experts for PREFILL-sized batches (hundreds to thousands of tokens): a persistent,
# warp-specialized grouped GEMM (both expert GEMMs in one launch, NVFP4 dequantized in registers as the wgmma A operand),
# reading the SAME single weight copy as muse_spark_wgs_moe.py (its WGS layout).
#
# Adapted by Patrick White and Claude (Anthropic), 2026-11, from the routed-expert (MoE) part of
# keell0renz/muse-open-kernel-challenge kernels/muse_prefill_layer.py (commit 890809c), Apache-2.0, which builds on
# vjeux/okc-2026 muse_prefill_layer.py as published by alygg77/okc-muse-spark-kernels. That file's prefill attention
# kernels (from ZhimaoL/sglang, Apache-2.0) are not used here.
# Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e),
# licensed under the Apache License 2.0.
# Submitted by alygg77 under the Apache License 2.0 with this notice retained.
# Licensed under the Apache License 2.0.
"""The callable half of Muse Spark Open's persistent grouped NVFP4 MoE for PREFILL-sized batches (hundreds to
thousands of tokens), on the WGS weight copy (kernels/ops/moe/muse_spark_wgs_moe.py: repack):

out[t] = sum over local routes (e, g) of t: g * rmsnorm_w1st(down_e(silu(gate_e(x[t])) * up_e(x[t])), post_norm_w)

The SGLang integration (which batches take it, the eager warm-up) lives in srt/layers/muse_spark/muse_spark_wgs_moe.py.
"""

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import cache_once, load_jit

TOP_K = 8
HIDDEN = 4096
MIN_TILE_ROWS = 32
MOE_TILE_SLACK = 64
MAX_PADDED_ROWS_PER_EXPERT = 256
EXACT_ROWS_MIN_T = 4096
FINE_MIN_T = 512
MOE_ORDER = 1
MOE_FINE_ORDER_SHIFT = 8
SMEM = 227 * 1024


@cache_once
def _jit_module(sc6: bool):
    """The prefill kernels (kernels/jit/csrc/muse_spark/prefill_moe.cuh) for the WGS copy's block-scale layout:
    6-bit (sc6, 8960-B blocks) or plain (9216 B)."""
    module = load_jit(
        "muse_spark_prefill_moe",
        "sc6" if sc6 else "plain",
        cuda_files=["muse_spark/prefill_moe.cuh"],
        cuda_wrappers=[
            ("init", "pf_init"),
            ("route", "pf_route"),
            ("gather", "pf_gather"),
            ("fused", "pf_fused"),
        ],
        extra_cuda_cflags=[f"-DPFM_SC6={int(sc6)}"],
    )
    module.init(SMEM)
    return module


@triton.jit
def _combine_kernel(y_ptr, rrow_ptr, lid_ptr, w_ptr, pw_ptr, out_ptr, H: tl.constexpr):
    offs = tl.arange(0, H)
    t = tl.program_id(0)
    pw = 1.0 + tl.load(pw_ptr + offs).to(tl.float32)
    acc = tl.zeros([H], dtype=tl.float32)
    for k in tl.static_range(8):
        lid = tl.load(lid_ptr + t * 8 + k)
        if lid >= 0:
            row = tl.load(rrow_ptr + t * 8 + k)
            y = tl.load(y_ptr + row.to(tl.int64) * H + offs).to(tl.float32) * pw
            rr = tl.rsqrt(tl.sum(y * y, 0) / H + 1e-8)
            acc += y * (rr * tl.load(w_ptr + t * 8 + k))
    tl.store(out_ptr + t.to(tl.int64) * H + offs, acc.to(tl.bfloat16))


def run(x, ids, tw, w13, w2, gs13, gs2, normw, lo, n, grid, sc6):
    """x [T, 4096] bf16 (after the pre-expert norm), ids int32 [T, 8] (global expert ids, 16-B aligned), tw fp32 [T, 8]; the
    experts' WGS copies, global scales, post-norm weight, lo / n / grid / sc6 exactly as the WGS kernel takes them
    (kernels/ops/moe/muse_spark_wgs_moe.py: repack).
    Under CUDA-graph capture (SGLang can capture prefill graphs) the row buffers are sized for the worst case (every
    route on this rank) with no host sync; that memory lives in the graph pool, reserved once. Eager batches above
    EXACT_ROWS_MIN_T (prefill graphs off, or a batch past the captured range) size them from this rank's real route
    count instead (one host sync): with experts spread over N ranks a rank sees about 1/N of the routes, so the buffers
    shrink by about that factor. Eager worst-case buffers on top of a graph pool can run out of memory on large
    chunks."""
    T = x.shape[0]
    dev = x.device
    module = _jit_module(sc6)
    maxrows = T * TOP_K + n * MAX_PADDED_ROWS_PER_EXPERT
    maxtiles = T * TOP_K // MIN_TILE_ROWS + MOE_TILE_SLACK
    fine = 1 if T >= FINE_MIN_T else 0
    lid = torch.empty((T, TOP_K), dtype=torch.int32, device=dev)
    pos = torch.empty((T, TOP_K), dtype=torch.int32, device=dev)
    rrow = torch.empty((T, TOP_K), dtype=torch.int32, device=dev)
    meta = torch.empty((maxtiles * 4 + n + n + 1,), dtype=torch.int32, device=dev)
    tiles = meta[: maxtiles * 4].view(
        maxtiles, 4
    )  # first: the kernels read it as int4 (16-B aligned)
    m0 = maxtiles * 4
    cnt, offsets, ntiles = (
        meta[m0 : m0 + n],
        meta[m0 + n : m0 + 2 * n],
        meta[m0 + 2 * n : m0 + 2 * n + 1],
    )
    rows = torch.empty((n,), dtype=torch.int32, device=dev)
    zb = torch.zeros((1 + maxtiles,), dtype=torch.int32, device=dev)
    module.route(ids, lid, pos, cnt, lo, n)
    if T > EXACT_ROWS_MIN_T and not torch.cuda.is_current_stream_capturing():
        maxrows = min(maxrows, int(cnt.sum().item()) + n * MAX_PADDED_ROWS_PER_EXPERT)
    xt = torch.empty((maxrows, HIDDEN), dtype=torch.bfloat16, device=dev)
    inter = torch.empty((maxrows, HIDDEN), dtype=torch.bfloat16, device=dev)
    order = MOE_ORDER | (fine << MOE_FINE_ORDER_SHIFT)
    module.gather(x, lid, pos, cnt, xt, rrow, offsets, tiles, ntiles, rows, order)
    # y aliases xt: a tile's GEMM2 items start only after all of its GEMM1 items (the only readers of its xt rows) finish,
    # and its y rows occupy exactly its xt rows' bytes
    module.fused(
        w13,
        w2,
        xt,
        inter,
        xt,
        tiles,
        ntiles,
        gs13,
        gs2,
        grid,
        SMEM,
        zb,
        fine << MOE_FINE_ORDER_SHIFT,
    )
    out = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev)
    _combine_kernel[(T,)](xt, rrow, lid, tw, normw, out, H=HIDDEN, num_warps=8)
    return out
