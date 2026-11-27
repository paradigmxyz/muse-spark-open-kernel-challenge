# Copyright 2026 KarLex AI, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Muse Spark's BF16-expert MoE layers at prefill sizes on torch._grouped_mm (Hopper).

The checkpoint keeps the experts of its first and last MoE layers in BF16. At
prefill sizes stock runs them with the Triton fused-MoE kernel; here the routed
rows are gathered per local expert, both projections run as one grouped GEMM
each, and the rows are scattered back in stock's no-combine layout, so stock's
post-expert norm and weighted sum follow unchanged. The grouped GEMM gives the
same bits as the Triton kernel for these shapes.
"""

import logging

import torch
from cuda.bindings import driver as _cu

from sglang.srt.layers.muse_spark_hopper.kernels import nvrtc as _nv

logger = logging.getLogger(__name__)

N_LOCAL = 32
D = 4096
# Calls with at least this many tokens take this path; smaller ones keep stock's.
MIN_TOKENS = 2048

_SRC = r'''
typedef unsigned long long u64;
#define NE 32
extern "C" __global__ void __launch_bounds__(256) bf_route(const int* __restrict__ ids, int* __restrict__ lrank,
                                                          int* __restrict__ cnt, int T, int ls) {
  __shared__ int scnt[NE], sbase[NE];
  const int tid = threadIdx.x;
  if (tid < NE) scnt[tid] = 0;
  __syncthreads();
  const int t = blockIdx.x * 32 + (tid >> 3), slot = tid & 7;
  int le = -1, r = 0;
  if (t < T) {
    le = ids[t * 8 + slot] - ls;
    if ((unsigned)le < (unsigned)NE) r = atomicAdd(&scnt[le], 1); else le = -1;
  }
  __syncthreads();
  if (tid < NE && scnt[tid] > 0) sbase[tid] = atomicAdd(&cnt[tid], scnt[tid]);
  __syncthreads();
  if (t < T) lrank[t * 8 + slot] = le >= 0 ? ((le << 16) | (sbase[le] + r)) : -1;
}
extern "C" __global__ void bf_offs(int* __restrict__ cnt, int* __restrict__ start, int* __restrict__ end_) {
  const int e = threadIdx.x;
  const int n = cnt[e];
  cnt[e] = 0;
  int a = n;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int x = __shfl_up_sync(0xffffffffu, a, off);
    if (e >= off) a += x;
  }
  start[e] = a - n;
  end_[e] = a;
}
extern "C" __global__ void __launch_bounds__(128) bf_gather(const uint4* __restrict__ x, const int* __restrict__ lrank,
                                                           const int* __restrict__ start, uint4* __restrict__ A,
                                                           int* __restrict__ rowexp) {
  const int t = blockIdx.x;
  for (int s = 0; s < 8; ++s) {
    const int lr = lrank[t * 8 + s];
    if (lr < 0) continue;
    const int e = lr >> 16, row = start[e] + (lr & 0xFFFF);
    const uint4* src = x + (size_t)t * 512;
    uint4* dst = A + (size_t)row * 512;
#pragma unroll
    for (int i = 0; i < 4; ++i) dst[threadIdx.x + 128 * i] = src[threadIdx.x + 128 * i];
    if (threadIdx.x == 0) rowexp[row] = e;
  }
}
extern "C" __global__ void __launch_bounds__(128) bf_scatter(const uint4* __restrict__ Y, const int* __restrict__ lrank,
                                                            const int* __restrict__ start, uint4* __restrict__ out) {
  const int t = blockIdx.x;
  for (int s = 0; s < 8; ++s) {
    const int lr = lrank[t * 8 + s];
    if (lr < 0) continue;
    const int row = start[lr >> 16] + (lr & 0xFFFF);
    const uint4* src = Y + (size_t)row * 512;
    uint4* dst = out + ((size_t)t * 8 + s) * 512;
#pragma unroll
    for (int i = 0; i < 4; ++i) dst[threadIdx.x + 128 * i] = src[threadIdx.x + 128 * i];
  }
}
'''

FNS = ("bf_route", "bf_offs", "bf_gather", "bf_scatter")
_MOD = None
_STATE = {}
_WARNED = False


class _Module:
    def __init__(self):
        self.module = _nv.load_module(_nv.compile_cubin(_SRC, "muse_moe_bf16"))
        self.fns = {fn: _nv.check(_cu.cuModuleGetFunction(self.module, fn.encode())) for fn in FNS}

    def launch(self, fn, grid, block, stream, args):
        _nv.launch(self.fns[fn], grid, block, stream, _nv.pointers(args))


def build():
    global _MOD
    if _MOD is None:
        _MOD = _Module()
    return _MOD


def precompile(device=None) -> None:
    build()


def active(num_tokens: int) -> bool:
    """Whether a call with this many tokens takes this path (also inside CUDA graph capture);
    the route rows are packed in 16 bits, so at most 65,535 tokens."""
    return MIN_TOKENS <= num_tokens <= 0xFFFF


def _device_state(dev):
    key = (dev.type, dev.index)
    if key not in _STATE:
        _STATE[key] = {"cnt": torch.zeros(N_LOCAL, dtype=torch.int32, device=dev)}
    return _STATE[key]


def prepare_layer(gate_up_proj: torch.Tensor, down_proj: torch.Tensor):
    """At load time: transposed views of the local BF16 experts, or None to stay on stock's path."""
    global _WARNED
    shapes_ok = (tuple(gate_up_proj.shape) == (N_LOCAL, 2 * D, D) and tuple(down_proj.shape) == (N_LOCAL, D, D)
                 and gate_up_proj.dtype == down_proj.dtype == torch.bfloat16
                 and torch.cuda.get_device_capability(gate_up_proj.device) == (9, 0))
    if not shapes_ok:
        if not _WARNED:
            _WARNED = True
            logger.info("Muse Spark Hopper BF16 MoE: experts %s / %s %s (the path takes [%d, %d, %d] BF16 on SM90): "
                        "stock's Triton path", tuple(gate_up_proj.shape), tuple(down_proj.shape), gate_up_proj.dtype,
                        N_LOCAL, 2 * D, D)
        return None
    build()
    _device_state(gate_up_proj.device)
    return {"w13t": gate_up_proj.transpose(-2, -1), "w2t": down_proj.transpose(-2, -1)}


def run_no_combine(st: dict, x: torch.Tensor, topk_ids: torch.Tensor, local_start: int) -> torch.Tensor:
    """stock's fused_experts(no_combine=True) output [T, 8, 4096] BF16 on this rank's slots (other slots undefined)."""
    from sglang.kernels.ops.activation.activation import silu_and_mul

    T = x.shape[0]
    dev = x.device
    mod = build()
    ds = _device_state(dev)
    s = torch.cuda.current_stream(dev).cuda_stream
    lrank = torch.empty((T, 8), dtype=torch.int32, device=dev)
    start = torch.empty(N_LOCAL, dtype=torch.int32, device=dev)
    end_ = torch.empty(N_LOCAL, dtype=torch.int32, device=dev)
    rowexp = torch.full((T * 8,), -1, dtype=torch.int32, device=dev)
    a = torch.empty((T * 8, D), dtype=torch.bfloat16, device=dev)
    mod.launch("bf_route", (T + 31) // 32, 256, s, (topk_ids.data_ptr(), lrank.data_ptr(), ds["cnt"].data_ptr(), T,
                                                     local_start))
    mod.launch("bf_offs", 1, 32, s, (ds["cnt"].data_ptr(), start.data_ptr(), end_.data_ptr()))
    mod.launch("bf_gather", T, 128, s, (x.data_ptr(), lrank.data_ptr(), start.data_ptr(), a.data_ptr(),
                                        rowexp.data_ptr()))
    g1 = torch._grouped_mm(a, st["w13t"], offs=end_)
    del a
    act = torch.empty((T * 8, D), dtype=torch.bfloat16, device=dev)
    silu_and_mul(g1, act, expert_ids=rowexp, expert_step=1)
    del g1
    g3 = torch._grouped_mm(act, st["w2t"], offs=end_)
    del act
    out = torch.empty((T, 8, D), dtype=torch.bfloat16, device=dev)
    mod.launch("bf_scatter", T, 128, s, (g3.data_ptr(), lrank.data_ptr(), start.data_ptr(), out.data_ptr()))
    return out

