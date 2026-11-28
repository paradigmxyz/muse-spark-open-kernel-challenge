"""Skinny bf16 GEMMs for Muse Spark verify steps on SM90: ``out[M, N] = x[M, K] @ w[N, K].T`` for 8..256 tokens.

Both kernels read the plain row-major weight with bf16 products, fp32 accumulation and one bf16 rounding (cuBLAS's
precision, another fixed summation order):
- TMA + wgmma (Triton): a [BR, BK] weight strip is the A operand. With S > 1, S programs write fp32 K partials that a
  second kernel adds in order.
- register-direct mma.sync (csrc/muse_spark/skinny_gemm.cuh) for the two column slices at <= 8 tokens.
Plain launches: no PDL, no clusters, no atomics. SGLANG_MUSE_SPARK_SKINNY_GEMM=0 keeps cuBLAS.
"""

import os
from typing import Dict, Optional, Tuple

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args


@triton.jit(do_not_specialize=["M", "S", "TT", "NKB"])
def _gemm_kernel(out_ptr, M, N, NKB, S, TT, w_desc, x_desc, BR: tl.constexpr, BT: tl.constexpr, BK: tl.constexpr, DIRECT: tl.constexpr):
    pid = tl.program_id(0)
    pid_s = tl.program_id(1)
    r0 = (pid // TT) * BR
    t0 = (pid % TT) * BT
    acc = tl.zeros((BR, BT), dtype=tl.float32)
    for kb in range((pid_s * NKB) // S, ((pid_s + 1) * NKB) // S):
        acc = tl.dot(w_desc.load([r0, kb * BK]), tl.trans(x_desc.load([t0, kb * BK])), acc)
    rt = t0 + tl.arange(0, BT)
    offs = rt[None, :] * N + (r0 + tl.arange(0, BR))[:, None]
    if DIRECT:
        tl.store(out_ptr + offs, acc.to(tl.bfloat16), mask=rt[None, :] < M)
    else:
        tl.store(out_ptr + pid_s.to(tl.int64) * M * N + offs, acc, mask=rt[None, :] < M)


@triton.jit(do_not_specialize=["MN"])
def _reduce_kernel(ws_ptr, out_ptr, MN, S: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < MN
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in tl.static_range(S):
        acc += tl.load(ws_ptr + s * MN + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, acc.to(tl.bfloat16), mask=mask)


MIN_TOKENS = 8
# weight [N, K] -> ((max tokens, BR, BT, BK, S, num_stages), ...), tuned on H200. Past the last entry: cuBLAS.
_CFG: Dict[Tuple[int, int], tuple] = {
    (512, 8192): ((16, 64, 8, 128, 8, 5), (64, 64, 16, 128, 8, 5), (128, 64, 64, 128, 8, 5), (256, 64, 64, 128, 4, 5)),
    (1024, 4096): ((16, 64, 8, 128, 8, 5), (32, 64, 16, 128, 8, 5), (128, 64, 64, 128, 4, 5), (256, 64, 64, 128, 2, 5)),
    (2304, 8192): ((8, 128, 8, 128, 4, 5), (16, 128, 16, 128, 4, 5), (32, 128, 32, 128, 4, 5)),
    (8192, 1024): ((8, 64, 8, 128, 1, 5), (16, 64, 16, 128, 1, 5), (32, 64, 32, 128, 1, 5), (64, 64, 64, 128, 1, 5)),
}
# weight [N, K] -> warps per CTA of the register-direct kernel (<= 8 tokens)
_RD = {(1024, 4096): 32, (512, 8192): 16}
_ws: Dict[tuple, torch.Tensor] = {}
_enabled = os.environ.get("SGLANG_MUSE_SPARK_SKINNY_GEMM", "1") != "0"


@cache_once
def _rd_module(k: int, warps: int):
    args = make_cpp_args(k, warps, 1)
    return load_jit("muse_spark_skinny_gemm", *args, cuda_files=["muse_spark/skinny_gemm.cuh"],
                    cuda_wrappers=[("run", f"sglang::MuseSparkSkinnyGemm<{args}>::run")], extra_cuda_cflags=["-O3"])


def maybe_skinny_gemm(x: torch.Tensor, w: torch.Tensor, out: Optional[torch.Tensor] = None) -> Optional[torch.Tensor]:
    """``x @ w.T`` (into ``out`` when given), or None when the call is not covered (the caller keeps cuBLAS)."""
    cfgs = _CFG.get(tuple(w.shape)) if _enabled else None
    if cfgs is None or x.dim() != 2:
        return None
    m, k = x.shape
    n = w.shape[0]
    cfg = next((c for c in cfgs if m <= c[0]), None)
    if (
        cfg is None or m < MIN_TOKENS or x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16
        or not (x.is_cuda and x.is_contiguous() and w.is_contiguous()) or (out is not None and not out.is_contiguous())
        or x.data_ptr() % 16 or w.data_ptr() % 16 or torch.cuda.get_device_capability(x.device) != (9, 0)
    ):
        return None
    if out is None:
        out = torch.empty(m, n, dtype=x.dtype, device=x.device)
    if m <= 8 and (n, k) in _RD:
        _rd_module(k, _RD[(n, k)]).run(x, w, out)
        return out
    _, br, bt, bk, s, stages = cfg
    tt = -(-m // bt)
    grid = (tt * (n // br), s)
    w_desc = TensorDescriptor.from_tensor(w, [br, bk])
    x_desc = TensorDescriptor.from_tensor(x, [bt, bk])
    if s == 1:
        _gemm_kernel[grid](out, m, n, k // bk, 1, tt, w_desc, x_desc, BR=br, BT=bt, BK=bk, DIRECT=True, num_warps=4, num_stages=stages)
        return out
    key = (x.device, n, k)
    ws = _ws.get(key)
    if ws is None:  # fp32 partials; one buffer per weight shape (same-shape GEMMs are ordered on one stream)
        ws = _ws[key] = torch.empty(max(c[4] * c[0] for c in cfgs) * n, dtype=torch.float32, device=x.device)
    _gemm_kernel[grid](ws, m, n, k // bk, s, tt, w_desc, x_desc, BR=br, BT=bt, BK=bk, DIRECT=False, num_warps=4, num_stages=stages)
    _reduce_kernel[(-(-m * n // 512),)](ws, out, m * n, S=s, BLOCK=512, num_warps=4)
    return out


@triton.jit(do_not_specialize=["M"])
def _blk_kernel(a_desc, w_desc, c_desc, M, N: tl.constexpr, B: tl.constexpr, KB: tl.constexpr, BN: tl.constexpr):
    pid, tm = tl.program_id(0), tl.cdiv(M, 128)
    m0, n0 = pid % tm * 128, pid // tm * BN  # waves span all row tiles
    acc = tl.zeros((128, BN), dtype=tl.float32)
    for kb in range(B * KB):
        acc = tl.dot(a_desc.load([kb // KB * M + m0, kb % KB * 64]), w_desc.load([kb // KB * N + n0, kb % KB * 64]).T, acc)
    c_desc.store([m0, n0], acc.to(tl.bfloat16))


def blocked_gemm(a: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """sum_b a[b] @ w[b].T (a [B, M, K], w [B, N, K]), bit-equal to cuBLAS on the K-concatenated operands.
    128 x 256 tiles, or 128 x 128 when their last wave is fuller."""
    b, m, k = a.shape
    n = w.shape[1]
    t, sms = -(-m // 128), torch.cuda.get_device_properties(a.device).multi_processor_count
    bn = 256 if -(-t * n // 256 // sms) <= 0.52 * -(-t * n // 128 // sms) else 128
    out = a.new_empty((m, n))
    d = lambda x, r, c: TensorDescriptor.from_tensor(x, [r, c])
    _blk_kernel[(t * n // bn,)](d(a.view(-1, k), 128, 64), d(w.view(-1, k), bn, 64), d(out, 128, bn), m, n, b, k // 64, bn,
                                num_warps=bn // 32, num_stages=3 if bn > 128 else 4)
    return out
