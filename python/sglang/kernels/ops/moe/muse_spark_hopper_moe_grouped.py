"""Grouped expert GEMM for Muse Spark Open's prefill chunks and long extends on Hopper: both NVFP4 x BF16 expert
GEMMs in one persistent warp-specialized launch, SwiGLU fused into GEMM1's epilogue, reading muse_spark_hopper_moe_fused's WGS
weight copy.

PORTED CODE. moe_grouped.cu is the expert part of rohanarun/Auto-research-agent
benchmarks/data/candidates/gemini-3.8-flash-opencode/kernel-muse_prefill_layer/submission.py @
018b7a102348ea3b73701e8be52d24f82d8c91ee. Copyright (c) 2026 Rohan Arun, MIT License (reproduced in moe_grouped.cu). That file includes code from vjeux/okc-2026 (Apache License, Version 2.0,
http://www.apache.org/licenses/LICENSE-2.0). The WGS layout it reads is keell0renz/muse-open-kernel-challenge's
(Apache License 2.0; muse_spark_hopper_moe_fused carries its NOTICE).

MODIFIED by kenryu42 (Nov 2026):
  1. The expert GEMMs read the WGS bytes (one code copy per warpgroup per ring stage, per-lane scale bytes once per
     256-K stage); the gather writes x with K permuted inside every 256-K stage.
  2. SiLU in SGLang's x / (1 + exp(-x)) form; weights stay NVFP4, activations BF16, fp32 accumulation.
  3. The gather takes the already-normed input; kernels this path does not run, comments and dead preprocessor
     branches are removed (identical SASS); the launchers are new and check every CUDA call.
  4. Routes come from SGLang's top-8 ids (deterministic token order); the combine is a Triton kernel (post-expert norm
     (1 + w) then RMS, eps 1e-8, weighted top-8 sum, fp32).
"""

import torch
import triton
import triton.language as tl

GROUPED_FLAGS = [
    "-O3",
    "-gencode=arch=compute_90a,code=sm_90a",
    "-std=c++20",
    "--use_fast_math",
    "-Xcompiler",
    "-fvisibility=hidden",
]
GROUPED_SMEM = 227 * 1024
D = 4096
LOCAL = 32
TOP_K = 8
GROUPED_FINE_MIN_T = 2048
GROUPED_ORDER = 1


def grouped_build():
    from sglang.kernels.jit.utils import KERNEL_PATH
    from sglang.srt.utils.cpp_extension_loader import load_extension_with_recovery

    src = KERNEL_PATH / "csrc" / "muse_spark_hopper"
    mod = load_extension_with_recovery(
        name="muse_spark_hopper_moe_grouped",
        sources=[str(src / "moe_grouped.cu"), str(src / "moe_grouped.cpp")],
        extra_cuda_cflags=GROUPED_FLAGS,
    )
    mod.grouped_init(GROUPED_SMEM)
    at = list(mod.grouped_attrs())
    if at[1] > 16 or at[3] > 16 or at[5] != 0:
        raise RuntimeError(
            f"Muse Spark Hopper grouped MoE: local memory above the verified build (regs, local) x 3 = {at}"
        )
    return mod


@triton.jit
def _grouped_combine_kernel(
    y_ptr, rrow_ptr, lid_ptr, w_ptr, pw_ptr, out_ptr, H: tl.constexpr
):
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


def grouped_forward(mod, w13, w2, gs13, gs2, pw, x, tw, ids, ls, nsm):
    T = x.shape[0]
    dev = x.device
    lid = torch.empty((T, TOP_K), dtype=torch.int32, device=dev)
    pos = torch.empty((T, TOP_K), dtype=torch.int32, device=dev)
    cnt = torch.empty((LOCAL,), dtype=torch.int32, device=dev)
    mod.grouped_routes(ids, ls, lid, pos, cnt)
    maxrows = T * TOP_K + LOCAL * 256
    maxtiles = T * TOP_K // 32 + 64
    fine = 1 if T >= GROUPED_FINE_MIN_T else 0
    offsets = torch.empty((LOCAL,), dtype=torch.int32, device=dev)
    rows = torch.empty((LOCAL,), dtype=torch.int32, device=dev)
    tiles = torch.empty((maxtiles, 4), dtype=torch.int32, device=dev)
    ntiles = torch.empty((1,), dtype=torch.int32, device=dev)
    xt = torch.empty((maxrows, D), dtype=torch.bfloat16, device=dev)
    rrow = torch.empty((T, TOP_K), dtype=torch.int32, device=dev)
    mod.grouped_gather_plan(
        x,
        lid,
        pos,
        cnt,
        xt,
        rrow,
        offsets,
        tiles,
        ntiles,
        rows,
        GROUPED_ORDER | (fine << 8),
    )
    inter = torch.empty((maxrows, D), dtype=torch.bfloat16, device=dev)
    y = torch.empty((maxrows, D), dtype=torch.bfloat16, device=dev)
    zb = torch.zeros((1 + maxtiles,), dtype=torch.int32, device=dev)
    mod.grouped_fused(
        w13,
        w2,
        xt,
        inter,
        y,
        tiles,
        ntiles,
        gs13,
        gs2,
        nsm,
        GROUPED_SMEM,
        zb,
        fine << 8,
    )
    out = torch.empty((T, D), dtype=torch.bfloat16, device=dev)
    _grouped_combine_kernel[(T,)](y, rrow, lid, tw, pw, out, H=D, num_warps=8)
    return out
