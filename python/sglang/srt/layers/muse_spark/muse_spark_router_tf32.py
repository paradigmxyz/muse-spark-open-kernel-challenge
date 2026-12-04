"""Muse Spark's FP32 router GEMM (logits = x @ W.T, W [256, 8192]) at 2 <= T <= 8 on H200, bitwise equal to stock.

Stock runs it as F.linear with TF32 ("high" matmul precision): cuBLAS picks cutlass_80_tensorop_s1688gemm (64x64_16x6
split-K 32 at T <= 3, 128x64_32x6 split-K 64 at T >= 4) plus a cublasLt splitKreduce kernel. Its arithmetic, as
measured bit for bit on H200:
  - both operands rounded to TF32 round-to-nearest-even;
  - split s covers k in [CH s, CH s + CH) (CH = K / splits), one mma.sync.m16n8k8 chain per split from 0 over k-steps
    of 8 contiguous k in ascending order (an mma's result does not depend on which slot holds which k);
  - the reduce sums the split partials in fp32 in ascending split order, from 0.
This kernel does the same in one launch: a cluster of CL CTAs per 16 experts, one split per warp (W streamed into
registers, the 8 tokens on the MMA N side), partials pushed into the leader CTA's shared memory (DSMEM), which sums
them in split order. No workspace, no second weight copy. Compiled with NVRTC on first use outside graph capture and
self-checked bitwise against F.linear with the real weight at every T; any mismatch or error keeps stock.
Kill switch: SGLANG_MUSE_ROUTER_BITWISE=0. T = 1 (cuBLAS GEMV, exact FP32) and T > 8 (split2 router) stay stock.
"""

import logging
from typing import Optional

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

E, K = 256, 8192
# T range -> (k per split, warps = splits per CTA): cuBLAS's split-K at that T, cluster = splits / warps = 8 CTAs.
CFG = {(2, 3): (256, 4), (4, 8): (128, 8)}

_SRC = r"""
constexpr int K = %(K)d, E = %(E)d, CH = %(CH)d, WPC = %(WPC)d, NSPLIT = K / CH, CL = NSPLIT / WPC, NSTEP = CH / 8;
constexpr int BATCH = 16;  // k-steps loaded per batch (W 2 x 16 float2, x 16 float2 per lane)

__device__ __forceinline__ unsigned tf32_rne(float f) {
  const unsigned u = __float_as_uint(f);
  return (u + 0xfffu + ((u >> 13) & 1u)) & 0xffffe000u;
}
__device__ __forceinline__ float2 ldg_nc(const float* p) {
  float2 v;
  asm volatile("ld.global.nc.L1::no_allocate.v2.f32 {%%0, %%1}, [%%2];" : "=f"(v.x), "=f"(v.y) : "l"(p));
  return v;
}

extern "C" __global__ void __cluster_dims__(CL, 1, 1) __launch_bounds__(WPC * 32, 1)
%(NAME)s(const float* __restrict__ W, const float* __restrict__ X, float* __restrict__ out, int T) {
  extern __shared__ float part[];  // leader only: [NSPLIT][16 experts][8 tokens]
  // the routing kernel (PDL) may launch now; it waits for this grid before reading the logits
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  // DSMEM needs every cluster CTA started: arrive now, wait just before the remote stores (as CUTLASS)
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  unsigned rank;
  asm volatile("mov.u32 %%0, %%%%cluster_ctarank;" : "=r"(rank));
  const int et = blockIdx.x / CL, s = rank * WPC + warp;
  const float* w0 = W + (size_t)(et * 16 + g) * K + s * CH + 2 * t;
  const float* w1 = w0 + 8 * (size_t)K;
  const float* xr = X + (size_t)g * K + s * CH + 2 * t;
  const bool xv = g < T;
  float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
#pragma unroll
  for (int b = 0; b < NSTEP; b += BATCH) {
    float2 wa[BATCH], wb[BATCH], xx[BATCH];
#pragma unroll
    for (int j = 0; j < BATCH; ++j) {
      wa[j] = ldg_nc(w0 + (b + j) * 8);
      wb[j] = ldg_nc(w1 + (b + j) * 8);
      xx[j] = xv ? *reinterpret_cast<const float2*>(xr + (b + j) * 8) : make_float2(0.f, 0.f);
    }
#pragma unroll
    for (int j = 0; j < BATCH; ++j) {
      // slot t <- k = 8 step + 2t, slot t + 4 <- 8 step + 2t + 1: the step's 8 k, as stock (slot order is free)
      asm volatile(
          "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%%0,%%1,%%2,%%3}, {%%4,%%5,%%6,%%7}, {%%8,%%9}, "
          "{%%0,%%1,%%2,%%3};"
          : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
          : "r"(tf32_rne(wa[j].x)), "r"(tf32_rne(wb[j].x)), "r"(tf32_rne(wa[j].y)), "r"(tf32_rne(wb[j].y)),
            "r"(tf32_rne(xx[j].x)), "r"(tf32_rne(xx[j].y)));
    }
  }
  // c0/c1: expert g, tokens 2t/2t+1; c2/c3: expert g + 8 -> the leader's part[s]
  unsigned base = (unsigned)__cvta_generic_to_shared(part), rb;
  asm volatile("mapa.shared::cluster.u32 %%0, %%1, 0;" : "=r"(rb) : "r"(base));
  const unsigned o0 = rb + (unsigned)(((s * 16 + g) * 8 + 2 * t) * 4), o1 = o0 + 8 * 8 * 4;
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  asm volatile("st.shared::cluster.v2.f32 [%%0], {%%1, %%2};" :: "r"(o0), "f"(c0), "f"(c1) : "memory");
  asm volatile("st.shared::cluster.v2.f32 [%%0], {%%1, %%2};" :: "r"(o1), "f"(c2), "f"(c3) : "memory");
  asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  if (rank == 0 && threadIdx.x < 128) {
    const int row = threadIdx.x >> 3, tok = threadIdx.x & 7;
    if (tok < T) {
      float acc = 0.f;
#pragma unroll 16
      for (int i = 0; i < NSPLIT; ++i) acc += part[i * 128 + threadIdx.x];  // ascending split order, as splitKreduce
      out[tok * E + et * 16 + row] = acc;
    }
  }
}
"""


def source(ch, wpc):
    name = f"muse_router_tf32_ch{ch}_w{wpc}"
    return name, _SRC % dict(K=K, E=E, CH=ch, WPC=wpc, NAME=name)


def _smem(ch):
    return (K // ch) * 128 * 4


_K = {}  # device index -> {(t_lo, t_hi): function}; {} = stock serves


def _run(fn, ch, wpc, x, w):
    from sglang.srt.layers.muse_spark.muse_spark_w4a16_moe import INT, P, _launch

    out = torch.empty((x.shape[0], E), dtype=torch.float32, device=x.device)
    args = [(w.data_ptr(), P), (x.data_ptr(), P), (out.data_ptr(), P), (x.shape[0], INT)]
    _launch("f", (E // 16 * (K // ch // wpc), 1, 1), wpc * 32, _smem(ch), args, ks={"f": fn}, pdl=False)
    return out


def _build(dev, w):
    from sglang.srt.layers.muse_spark.muse_spark_w4a16_moe import _check, driver, nvrtc

    major, minor = torch.cuda.get_device_capability(dev)
    out = {}
    for key, (ch, wpc) in CFG.items():
        name, src = source(ch, wpc)
        prog = _check(nvrtc.nvrtcCreateProgram(src.encode(), f"{name}.cu".encode(), 0, [], []), "nvrtcCreateProgram")
        opts = [f"--gpu-architecture=sm_{major}{minor}a".encode(), b"--std=c++17"]
        if int(nvrtc.nvrtcCompileProgram(prog, len(opts), opts)[0]) != 0:
            log = b" " * _check(nvrtc.nvrtcGetProgramLogSize(prog), "log size")
            nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError(f"NVRTC {name}:\n" + log.decode(errors="replace")[-3000:])
        cubin = b" " * _check(nvrtc.nvrtcGetCUBINSize(prog), "cubin size")
        _check(nvrtc.nvrtcGetCUBIN(prog, cubin), "get cubin")
        out[key] = _check(driver.cuModuleGetFunction(_check(driver.cuModuleLoadData(cubin), "load"), name.encode()), name)
    # self-check with the real weight: bitwise equal to stock's F.linear at every T, else stock serves
    gen = torch.Generator(device=dev).manual_seed(0)
    for (lo, hi), (ch, wpc) in CFG.items():
        for T in range(lo, hi + 1):
            for i in range(4):
                x = torch.randn(T, K, device=dev, generator=gen) * (8.0 if i % 2 else 1.0)
                if not torch.equal(_run(out[(lo, hi)], ch, wpc, x, w).view(torch.int32),
                                   torch.nn.functional.linear(x, w).view(torch.int32)):
                    raise RuntimeError(f"self-check T={T}: not bitwise equal to F.linear")
    torch.cuda.synchronize(dev)
    return out


def _kernels(dev, w) -> Optional[dict]:
    ks = _K.get(dev)
    if ks is None:
        if torch.cuda.is_current_stream_capturing():
            return None  # never compile under capture; warmup runs before capture build it
        ks = {}
        try:
            if torch.version.hip is None and torch.cuda.get_device_capability(dev) == (9, 0):
                ks = _build(dev, w)
                logger.info("muse bitwise TF32 router GEMM ready on cuda:%d", dev)
        except Exception as e:  # never take the server down: cuBLAS serves instead
            logger.warning("muse bitwise TF32 router GEMM disabled: %s: %s", type(e).__name__, e)
        _K[dev] = ks
    return ks


def router_linear(x: torch.Tensor, w: torch.Tensor) -> Optional[torch.Tensor]:
    """Stock F.linear(x, w) bits for FP32 x [2..8, 8192], w [256, 8192] under TF32; None: the caller runs F.linear."""
    if not (
        x.dim() == 2
        and 2 <= x.shape[0] <= 8
        and tuple(w.shape) == (E, K)
        and x.shape[1] == K
        and x.dtype == torch.float32
        and w.dtype == torch.float32
        and x.is_cuda
        and x.device == w.device
        and x.is_contiguous()
        and w.is_contiguous()
        and x.data_ptr() % 16 == 0
        and w.data_ptr() % 16 == 0
        and torch.get_float32_matmul_precision() == "high"  # stock is TF32 only then
        and not torch.compiler.is_compiling()
        and envs.SGLANG_MUSE_ROUTER_BITWISE.get()
    ):
        return None
    ks = _kernels(x.device.index, w)
    if not ks:
        return None
    T = x.shape[0]
    key = next(k for k in CFG if k[0] <= T <= k[1])
    return _run(ks[key], *CFG[key], x, w)
