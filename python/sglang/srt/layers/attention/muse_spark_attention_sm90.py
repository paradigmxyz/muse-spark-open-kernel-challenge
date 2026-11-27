"""Muse Spark gated attention on Hopper (sm90): the fast path of MuseSpark1xAttention.gated_attention.

Replaces stock's FusedQKNorm (with RoPE), set_kv_buffer, query cast, FA3 and rms_norm_gate for TP8 (16 query heads,
2 KV heads, head dim 64, a 2,048-token sliding window) on DFlash verify steps, the only target steps besides prefill
under --speculative-algorithm DFLASH. By step:
  sliding verify, 2..8 tokens, small batch: sliding_verify, one launch, a cluster per request, keys in registers.
  sliding 8-token verify, up to one wave of clusters: sliding_verify_wg, likewise, wgmma, DSMEM merge.
  other 8-token verify, batch <= 256: verify_prep (CUDA, or Triton), attn_verify (wgmma split-KV), verify_merge.
The last needs a power-of-two page size. Anything else (decode steps, prefill, mixed batches, other heads, backends or
GPUs) returns None and the layer runs stock. Numerics keep stock's rounding points: q and k BF16 after the norm and after
RoPE, new cache rows E4M3 as stock writes them, queries E4M3 as FA3 takes them (the mma.sync kernels hold those values
as exact FP16), FP32 softmax and accumulation, FA3's BF16 output before the gated RMSNorm.

SGLANG_MUSE_SPARK_SM90_ATTENTION=0 turns the fast path off; SGLANG_MUSE_SPARK_SM90_SV_SPLIT=0 keeps sliding_verify
stepping over past and new keys together (both read when the layer is built).

Memory: split-KV partials share one per-GPU workspace (~7 MB on an H200); verify batches above 64 allocate theirs
per call.

Credit: the split-KV partial-softmax combine is FlashAttention's (Tri Dao et al., BSD-3-Clause); FP8 wgmma attention
with an E4M3 P follows FlashAttention-3 (BSD-3-Clause); attn_verify's thresholded (lazy) rescale follows
FlashAttention-4's conditional softmax rescaling (BSD-3-Clause); the mma.sync kernels' m16n8k16 fragment layouts are
FlashAttention-2's (Tri Dao, BSD-3-Clause); MMA fragment layouts otherwise follow NVIDIA's PTX ISA, wgmma
operand descriptors CUTLASS's GMMA descriptors (BSD-3-Clause, NVIDIA).
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

HEAD_DIM, Q_HEADS, KV_HEADS = 64, 16, 2
QKV_WIDTH = (2 * Q_HEADS + 2 * KV_HEADS) * HEAD_DIM  # q | k | v | gate = 2304
ROW_BYTES = KV_HEADS * HEAD_DIM  # one token's FP8 cache row
RMS_EPS = 1e-5  # QK-norm and output-norm eps
VERIFY_TOKENS = 8  # attn_verify's 64-row tile: 8 heads x 8 tokens
SLIDING_MAX_WINDOW = 2048  # the sliding kernels' clusters: 16 x 128 (136) keys
VERIFY_MAX_BATCH = 256  # attn_verify's tile-start table
LOG2E = 1.4426950408889634
FP8 = torch.float8_e4m3fn
_CFLAGS = ["-O3", "-gencode=arch=compute_90a,code=sm_90a"]


_CUDA_COMMON = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ uint32_t mapa(uint32_t a, int rank) {  // local smem address -> rank's copy
  uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r;
}
// wgmma's 128B swizzle: a 128-byte row's 16-byte chunks XORed by row.
__device__ __forceinline__ int swz(int row, int c) { return row * 128 + ((c ^ (row & 7)) << 4); }
__device__ __forceinline__ uint8_t to_e4m3(float x) { return (uint8_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3); }
__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ void bf16r2(float& a, float& b) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  a = __low2float(h);
  b = __high2float(h);
}
__device__ __forceinline__ uint32_t fp8x2_to_h2(uint32_t x) {  // low 16 bits -> half2, exact
  __half2_raw r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(x & 0xffff), __NV_E4M3);
  return (uint32_t)r.x | ((uint32_t)r.y << 16);
}
// RoPE on a BF16 pair (2i, 2i + 1) as stock's FusedQKNorm: one FMA per output, then BF16.
__device__ __forceinline__ void rope_pair_stock(float& x0, float& x1, float c, float s) {
  const float a = x0;
  x0 = __fmaf_rn(a, c, -__fmul_rn(x1, s));
  x1 = __fmaf_rn(x1, c, __fmul_rn(a, s));
  bf16r2(x0, x1);
}
// A query pair as stock feeds FA3 (BF16, then E4M3), as an exact half2.
__device__ __forceinline__ uint32_t q_e4m3_h2(float a, float b) {
  bf16r2(a, b);
  return fp8x2_to_h2(__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3));
}
__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
  __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t pack_e4m3(float x0, float x1, float x2, float x3) {
  uint32_t r;
  asm("{\n.reg .b16 lo, hi;\ncvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\ncvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
      "mov.b32 %0, {lo, hi};\n}" : "=r"(r) : "f"(x0), "f"(x1), "f"(x2), "f"(x3));
  return r;
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
// wgmma descriptors: 128B swizzle, 8-row groups 1024 B apart; plain K-major, K/N core matrices 128/256 B apart.
__device__ __forceinline__ uint64_t desc_sw128(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ uint64_t desc_plain(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(256 >> 4) << 32);
}
// wgmma accumulators: undef_f marks them written (no zero-init), fence_f orders them.
template <int N> __device__ __forceinline__ void undef_f(float* r) {
#pragma unroll
  for (int i = 0; i < N; i++) asm volatile("" : "=f"(r[i]));
}
template <int N> __device__ __forceinline__ void fence_f(float* r) {
#pragma unroll
  for (int i = 0; i < N; i++) asm volatile("" : "+f"(r[i]) :: "memory");
}
// PDL launch (kernels order themselves with griddepcontrol.wait), clusters of `cluster` CTAs along x.
template <typename... KArgs, typename... Args>
static void launch_pdl(void (*k)(KArgs...), dim3 grid, dim3 block, size_t smem, int cluster, Args... args) {
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  attr[1].id = cudaLaunchAttributeClusterDimension;
  attr[1].val.clusterDim.x = cluster; attr[1].val.clusterDim.y = 1; attr[1].val.clusterDim.z = 1;
  cudaLaunchConfig_t cfg = {grid, block, smem, at::cuda::getCurrentCUDAStream(), attr, cluster > 1 ? 2u : 1u};
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k, static_cast<KArgs>(args)...));
}
"""


@triton.jit
def _prep_kernel(QKV, POS, LOC, COSSIN, KC, VC, QOUT, KSCALE, VSCALE,
                 ROPE: tl.constexpr, SCALED: tl.constexpr):
    """Per token: q/k RMSNorm, RoPE, E4M3 q, E4M3 k/v to the cache; triggers attn_verify's early start (PDL)."""
    tl.extra.cuda.gdc_launch_dependents()
    t = tl.program_id(0)
    h = tl.arange(0, 16)[:, None]
    d = tl.arange(0, 64)[None, :]
    base = QKV + t * 2304
    hk = tl.arange(0, 2)[:, None]
    q = tl.load(base + h * 64 + d).to(tl.float32)
    k = tl.load(base + 1024 + hk * 64 + d).to(tl.float32)
    v = tl.load(base + 1152 + hk * 64 + d).to(tl.float32)
    qr = tl.rsqrt(tl.sum(q * q, 1)[:, None] / 64 + 1e-5)
    kr = tl.rsqrt(tl.sum(k * k, 1)[:, None] / 64 + 1e-5)
    q = (q * qr).to(tl.bfloat16).to(tl.float32)  # stock rounding: BF16 normed, BF16 rotated, BF16 / scale
    k = (k * kr).to(tl.bfloat16).to(tl.float32)
    if ROPE:
        pos = tl.load(POS + t)
        cs = COSSIN + pos * 64 + d // 2
        cos = tl.load(cs)
        sin = tl.load(cs + 32)
        sin = tl.where(d % 2 == 0, -sin, sin)
        qp = (tl.load(base + h * 64 + (d ^ 1)).to(tl.float32) * qr).to(tl.bfloat16).to(tl.float32)
        kp = (tl.load(base + 1024 + hk * 64 + (d ^ 1)).to(tl.float32) * kr).to(tl.bfloat16).to(tl.float32)
        q = tl.fma(q, cos, qp * sin).to(tl.bfloat16).to(tl.float32)  # one FMA, as stock
        k = tl.fma(k, cos, kp * sin).to(tl.bfloat16).to(tl.float32)
    if SCALED:
        # stock's set_kv_buffer: divided (correctly rounded) by the cache scale, BF16
        k = tl.math.div_rn(k, tl.load(KSCALE)).to(tl.bfloat16).to(tl.float32)
        v = tl.math.div_rn(v, tl.load(VSCALE)).to(tl.bfloat16).to(tl.float32)
    tl.store(QOUT + t * 1024 + h * 64 + d, q.to(tl.float8e4nv))
    row = tl.load(LOC + t)
    tl.store(KC + row * 128 + hk * 64 + d, k.to(tl.float8e4nv))
    tl.store(VC + row * 128 + hk * 64 + d, v.to(tl.float8e4nv))


# verify_prep: _prep_kernel's bits in 4 warps x 32 regs, <= 1 CTA/SM: fits beside attn_verify's CTAs (1,024 regs/SMSP)
_VPREP_SRC = _CUDA_COMMON + r"""
__device__ __forceinline__ float vp_rs(float s) { return rsqrtf(__fadd_rn(__fmul_rn(s, 0.015625f), 1e-5f)); }
__device__ __forceinline__ float vp_sum(float s, int o) {
  for (; o; o >>= 1) s = __fadd_rn(s, __shfl_xor_sync(~0u, s, o));
  return s;
}
__device__ __forceinline__ void vp_pf(const void* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }
template <int ROPE>
__global__ void __launch_bounds__(128, 16) vprep(const __nv_bfloat16* qkv, const int64_t* pos, const int64_t* loc,
    const float* cs, uint8_t* kc, uint8_t* vc, uint8_t* qo, const float* ks, const float* vs, int T) {
  pdl_trigger();
  const int l = threadIdx.x & 31, w = threadIdx.x >> 5, qr = 4 * w + (l >> 3), ch = l & 7;
  for (int t = blockIdx.x; t < T; t += gridDim.x) {
    const __nv_bfloat16* x = qkv + (long)t * 2304;
    const int tn = t + gridDim.x;
    int64_t pn = 0;
    if (tn < T) {  // the next token's qkv row, cache index, RoPE row (below) to L2
      if (threadIdx.x < 20) vp_pf(qkv + (long)tn * 2304 + 64 * threadIdx.x);
      if (ROPE && (threadIdx.x == 32 || threadIdx.x == 64)) pn = pos[tn];
      if (threadIdx.x == 96) vp_pf(loc + tn);
    }
    uint4 u = __ldg(reinterpret_cast<const uint4*>(x + qr * 64 + 8 * ch));
    float a = __bfloat162float(x[1024 + w * 64 + l]), b = __bfloat162float(x[1056 + w * 64 + l]), e[8], p[4];
    const long row = loc[t];
    for (int j = 0; j < 4; j++) {
      const float2 f = __bfloat1622float2(reinterpret_cast<__nv_bfloat162*>(&u)[j]);
      e[2 * j] = f.x, e[2 * j + 1] = f.y, p[j] = __fmaf_rn(f.x, f.x, __fmul_rn(f.y, f.y));
    }
    float s = vp_rs(vp_sum(__fadd_rn(__fadd_rn(p[0], p[1]), __fadd_rn(p[2], p[3])), 4));
    for (int j = 0; j < 8; j++) e[j] = bf16r(__fmul_rn(s, e[j]));
    if (w < 2) {  // k: column l, l + 32
      s = vp_rs(__fadd_rn(vp_sum(__fmaf_rn(a, a, __shfl_xor_sync(~0u, __fmul_rn(a, a), 16)), 8),
                          vp_sum(__fmaf_rn(b, b, __shfl_xor_sync(~0u, __fmul_rn(b, b), 16)), 8)));
      a = bf16r(__fmul_rn(s, a)), b = bf16r(__fmul_rn(s, b));
    }
    if (ROPE) {
      const float* c = cs + pos[t] * 64;
      for (int j = 0; j < 4; j++) rope_pair_stock(e[2 * j], e[2 * j + 1], c[4 * ch + j], c[32 + 4 * ch + j]);
      if (w < 2) {
        const int i = l >> 1;
        const float sg = l & 1 ? 1.f : -1.f, pa = __shfl_xor_sync(~0u, a, 1), pb = __shfl_xor_sync(~0u, b, 1);
        a = bf16r(__fmaf_rn(a, c[i], __fmul_rn(pa, sg * c[32 + i])));
        b = bf16r(__fmaf_rn(b, c[16 + i], __fmul_rn(pb, sg * c[48 + i])));
      }
    }
    if (ks) a = bf16r(__fdiv_rn(a, w < 2 ? *ks : *vs)), b = bf16r(__fdiv_rn(b, w < 2 ? *ks : *vs));
    *reinterpret_cast<uint2*>(qo + (long)t * 1024 + qr * 64 + 8 * ch) =
        make_uint2(pack_e4m3(e[0], e[1], e[2], e[3]), pack_e4m3(e[4], e[5], e[6], e[7]));
    uint8_t* d = (w < 2 ? kc : vc) + row * 128 + (w & 1) * 64 + l;
    d[0] = to_e4m3(a), d[32] = to_e4m3(b);
    if (ROPE && tn < T && (threadIdx.x == 32 || threadIdx.x == 64)) vp_pf(cs + pn * 64 + threadIdx.x - 32);
  }
}
void verify_prep(torch::Tensor qkv, torch::Tensor pos, torch::Tensor loc, torch::Tensor cs, torch::Tensor kc,
                 torch::Tensor vc, torch::Tensor qo, torch::Tensor ks, torch::Tensor vs, int64_t rope, int64_t scaled) {
  auto k = rope ? vprep<1> : vprep<0>;
  C10_CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, 100));  // attn_verify's smem
  const int T = (int)qkv.size(0), sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  k<<<std::min(T, sms), 128, 0, at::cuda::getCurrentCUDAStream()>>>((const __nv_bfloat16*)qkv.data_ptr(),
      pos.data_ptr<int64_t>(), loc.data_ptr<int64_t>(), cs.data_ptr<float>(), kc.data_ptr<uint8_t>(),
      vc.data_ptr<uint8_t>(), (uint8_t*)qo.data_ptr(), scaled ? ks.data_ptr<float>() : nullptr, vs.data_ptr<float>(),
      T);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""


# ----------------------------------------------------------------------------------------------------------------
# attn_verify + verify_merge: verify blocks (q_len 8), full layers and sliding layers past sliding_verify_wg's wave.
# After _prep_kernel (QK-norm, RoPE on sliding layers, E4M3 q, FP8 K/V stores), persistent attn_verify splits the
# batch's 64-key tiles across CTAs: warps 0-1 gather K/V into mbarrier rings, warps 2-3 transpose V, four warpgroups
# run FP8 wgmma (QK^T m64n64k32, rows = 8 tokens x 8 query heads; E4M3 P for PV m64n72k32, 8 extra columns = row
# sums). The merge applies RMSNorm x sigmoid(gate). At page 1 the three launches chain with PDL.
# FP8 wgmma attention with an E4M3 P follows FlashAttention-3 (BSD-3-Clause); the split-KV combine is FlashAttention's.
# ----------------------------------------------------------------------------------------------------------------
def _vfull_wgmma_src():
    d32 = ", ".join(f"%{i}" for i in range(32))
    outs32 = ", ".join(f'"+f"(d[{i}])' for i in range(32))
    d36 = ", ".join(f"%{i}" for i in range(36))
    outs36 = ", ".join(f'"+f"(d[{i}])' for i in range(36))
    return f"""
__device__ __forceinline__ void wgmma_qk(float* d, uint64_t da, uint64_t db, int scale_d) {{
  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %34, 0;\\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {{{d32}}}, %32, %33, p, 1, 1;\\n}}\\n"
    : {outs32} : "l"(da), "l"(db), "r"(scale_d));
}}
__device__ __forceinline__ void wgmma_pv8(float* d, const uint32_t* a, uint64_t db) {{
  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %41, 0;\\n"
    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {{{d36}}}, {{%36, %37, %38, %39}}, %40, p, 1, 1;\\n}}\\n"
    : {outs36} : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}}
"""


# attn_verify ring depths: K (also the Layout template), V, transposed V; page-table tiles ahead.
VF_STAGES, VF_ST8, VF_ST16, VF_PD = 4, 3, 4, 3
# CTA split: a request start costs VF_SEG_COST quarter-tiles (partial write, Q reload, warmup: measured ~3 tiles).
VF_SEG_COST = 12
_VFULL_SRC = _CUDA_COMMON + r"""
namespace muse_verify {
// cp.async of 128-byte row `row` of base
__device__ __forceinline__ void cp_async16_row(uint32_t s, const uint8_t* base, uint32_t row, uint64_t pol) {
  asm volatile("{\n.reg .u64 a;\nmad.wide.u32 a, %1, 128, %2;\ncp.async.cg.shared.global.L2::cache_hint [%0], [a], 16, %3;\n}\n"
               ::"r"(s), "r"(row), "l"(base), "l"(pol) : "memory");
}
__device__ __forceinline__ void bar_sync(int id, int n) {
  asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void cp_async_arrive(uint32_t bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(bar) : "memory");
}
// Watchdog as the MoE kernels': trap only on a true deadlock (a lost arrival faults the kernel instead of hanging the
// GPU). Waits past 2^16 polls back off with a ~64 ns sleep, so 2^31 polls take minutes and a slowed or time-shared
// GPU (another context, a profiler, compute-sanitizer) never trips it; the ring's normal waits never sleep.
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  uint32_t ok = 0;
  for (unsigned it = 0; !ok; it++) {
    asm volatile(
        "{\n.reg .pred P1;\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2;\nselp.u32 %0, 1, 0, P1;\n}\n"
        : "=r"(ok)
        : "r"(bar), "r"(parity)
        : "memory");
    if (!ok && it >= (1u << 16)) {
      __nanosleep(64);
      if (it >= (1u << 31)) __trap();
    }
  }
}
__device__ __forceinline__ void sts128(uint32_t a, uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
  asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};\n" ::"r"(a), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}
WGMMA_FNS
constexpr int TN = 128;
constexpr int TILE_B = 64 * 128;
constexpr int STAGE_B = TN * 128;
constexpr int MAXB = 256;
constexpr int NTHR = 640;
constexpr float LAZY = 1.5f;
constexpr int VT_B = 72 * 128;
constexpr int STK = STK_, ST8 = ST8_, ST16 = ST16_;
constexpr int PD = PD_, NPT = PD_ + 2;
constexpr int SEG_COST = SEG_COST_;  // quarter-tiles
struct Layout {
  static constexpr int Q = 0;
  static constexpr int K = Q + 2 * TILE_B;
  static constexpr int V = K + STK * STAGE_B;
  static constexpr int V16 = V + ST8 * STAGE_B;
  static constexpr int PTR = V16 + ST16 * 2 * VT_B;
  static constexpr int BARS = PTR + NPT * TN * 4;
  static constexpr int TSTART = BARS + 16 * (STK + ST8 + ST16) + 8 * NPT;
  static constexpr int WC = (TSTART + 4 * (MAXB + 3) + 15) & ~15;  // key-half fold: 2 heads x 20 x 128 floats
  static constexpr int BYTES = WC + 2 * 20 * 128 * 4;
};
struct Params {
  const uint8_t* Q;
  const uint8_t* KC;
  const uint8_t* VC;
  const int* PT;
  int stride_pt;
  const int* SEQ;
  int B;
  float* OP;
  float* LSEP;
  const float* kscale;
  const float* vscale;
  float qk_scale_log2;
  int scaled;
  int window;
  int page_shift;  // log2 page size (PAGE == 0)
};
// First key of a verify block (8 tokens ending at n): 0 on full layers, else its window start.
__device__ __forceinline__ int first_key(int n, int window) { return window ? max(0, n - 8 - window + 1) : 0; }
// attn_verify: 8-token verify blocks after _prep_kernel (full layers up to batch 256; sliding layers past
// sliding_verify_wg's one wave, the window's first key from first_key()). A persistent grid splits the batch's key
// tiles evenly over CTAs (a request start costs SEG_COST quarter-tiles). Warps 0-1 gather K/V rows through the page
// table into mbarrier rings, warps 2-3 transpose V; four consumer warpgroups run E4M3 wgmma QK^T and PV with an E4M3 P
// (FA3's FP8 recipe), FP32 accumulate, lazy rescale (LAZY). The two key-half warpgroups of a head fold their partials in
// shared memory: out, (o, log2-sum-exp) partials, one slot per (CTA, request).
// PAGE: 1 = page size 1, 0 = power-of-two page size 1 << p.page_shift. PDLV > 0 (page 1, PDL chain): the producers
// wait on the prep from tile PDLV - 1 on, and the last tile triggers the merge.
template <int PAGE, int PDLV>
__global__ void __launch_bounds__(NTHR, 1) attn_verify(const Params p) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  using LY = Layout;
  constexpr int LZT = 8;
  constexpr float LZS = 1.f, LZD = 7.f - LZS;
  const uint32_t sbase = (smem_u32(smem_raw) + 1023) & ~1023u;
  uint8_t* sgen = smem_raw + (sbase - smem_u32(smem_raw));
  int* tstart = reinterpret_cast<int*>(sgen + LY::TSTART);
  const uint32_t kfull0 = sbase + LY::BARS, kempty0 = kfull0 + 8 * STK;
  const uint32_t v8full0 = kempty0 + 8 * STK, v8empty0 = v8full0 + 8 * ST8;
  const uint32_t v16full0 = v8empty0 + 8 * ST8, v16empty0 = v16full0 + 8 * ST16;
  const uint32_t ptfull0 = v16empty0 + 8 * ST16;
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = __shfl_sync(0xffffffff, tid >> 5, 0), wg = warp >> 2;
  const int B = p.B, G = gridDim.x, cta = blockIdx.x;
  if (warp == 0) {
    int carry = 0;
    for (int b0 = 0; b0 < B; b0 += 32) {
      int b = b0 + lane;
      int t = 0;
      if (b < B) {
        const int nb = p.SEQ[b];
        t = (nb - first_key(nb, p.window) + TN - 1) / TN;
      }
      int x = t;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        int y = __shfl_up_sync(0xffffffff, x, o);
        if (lane >= o) x += y;
      }
      if (b < B) tstart[b + 1] = carry + x;
      carry += __shfl_sync(0xffffffff, x, 31);
    }
    if (lane == 0) tstart[0] = 0;
    __syncwarp();
    {
      // Request b starts at quarter-tile 4 * tstart[b] + b * SEG_COST; CTAs split the quarter-tiles evenly.
      const unsigned Tv = 4u * tstart[B] + (unsigned)B * SEG_COST;  // fits 32 bits up to ~8M tiles
      const unsigned v0 = ((unsigned)cta * Tv) / G, v1 = ((unsigned)(cta + 1) * Tv) / G;
      int c0 = 0, c1 = 0;
      for (int b0 = 0; b0 < B; b0 += 32) {
        const int bb = b0 + lane + 1;
        const unsigned tv = bb <= B ? 4u * tstart[bb] + (unsigned)bb * SEG_COST : 0xFFFFFFFFu;
        c0 += __popc(__ballot_sync(0xffffffffu, tv <= v0));
        c1 += __popc(__ballot_sync(0xffffffffu, tv <= v1));
      }
      if (lane == 0) {
        auto real = [&](unsigned v, int lo) {
          if (lo >= B) return tstart[B];
          const int off = (int)(v - 4u * tstart[lo] - (unsigned)lo * SEG_COST) - SEG_COST;
          return tstart[lo] + (off <= 0 ? 0 : off >> 2);
        };
        tstart[MAXB + 1] = real(v0, c0);
        tstart[MAXB + 2] = real(v1, c1);
      }
    }
    if (lane == 0) {
      for (int s = 0; s < STK; s++) {
        mbar_init(kfull0 + 8 * s, 64);
        mbar_init(kempty0 + 8 * s, 16);
      }
      for (int s = 0; s < ST8; s++) {
        mbar_init(v8full0 + 8 * s, 64);
        mbar_init(v8empty0 + 8 * s, 2);
      }
      for (int s = 0; s < ST16; s++) {
        mbar_init(v16full0 + 8 * s, 2);
        mbar_init(v16empty0 + 8 * s, 16);
      }
      for (int s = 0; s < NPT; s++) mbar_init(ptfull0 + 8 * s, 64);
    }
  } else if (warp == 1) {
    for (int x = lane; x < ST16 * 2 * 64; x += 32)
      reinterpret_cast<uint4*>(sgen + LY::V16 + (x >> 6) * VT_B + 64 * 128)[x & 63] =
          make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
  }
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  fence_async_smem();
  __syncthreads();
  const int g0 = tstart[MAXB + 1], g1 = tstart[MAXB + 2];
  if (g0 >= g1) return;
  int b = 0;
  while (tstart[b + 1] <= g0) b++;
  if (wg == 0 && warp < 2) {
    const int ltid = tid, crow = ltid >> 3, cc = ltid & 7;
    int n = p.SEQ[b], tb = tstart[b], k0 = first_key(n, p.window);
    int bl = b, nl = n, tbl = tb, k0l = k0;
    const int* ptl = p.PT + (long)b * p.stride_pt;
    const uint8_t* kc = p.KC + cc * 16;
    const uint8_t* vc = p.VC + cc * 16;
    const int* ptr = reinterpret_cast<const int*>(sgen + LY::PTR);
    // Rows crow + 8k share one swizzle: dst = swz(crow, cc) + 1024 k.
    const uint32_t doff = crow * 128 + ((cc ^ crow) << 4);
    uint64_t kvpol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(kvpol));
    auto fetch = [&](int gl, int j) {
      if (gl >= g1) return;
      if (gl >= tstart[bl + 1]) {
        while (gl >= tstart[bl + 1]) bl++;
        nl = p.SEQ[bl];
        tbl = tstart[bl];
        k0l = first_key(nl, p.window);
        ptl = p.PT + (long)bl * p.stride_pt;
      }
      const int key0 = k0l + (gl - tbl) * TN, s = j % NPT;
      const uint32_t dst = sbase + LY::PTR + s * TN * 4;
#pragma unroll
      for (int k = 0; k < 2; k++) {
        // Past-end keys reload the last key's row (masked later): no copy predicate. Row r at (r & 7) * 16 + (r >> 3).
        const int r = ltid + 64 * k;
        int key = key0 + r;
        int kk = key < nl ? key : nl - 1;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst + 4 * ((r & 7) * 16 + (r >> 3))),
                     "l"(ptl + (PAGE == 1 ? kk : kk >> p.page_shift))
                     : "memory");
      }
      cp_async_arrive(ptfull0 + 8 * s);
    };
    for (int d = 0; d < PD; d++) fetch(g0 + d, d);
    bool waited = PDLV == 0;
    for (int g = g0, i = 0; g < g1; g++, i++) {
      if (g >= tstart[b + 1]) {
        b++;
        n = p.SEQ[b];
        tb = tstart[b];
        k0 = first_key(n, p.window);
      }
      const int key0 = k0 + (g - tb) * TN;
      bar_sync(12, 64);
      fetch(g + PD, i + PD);
      const int sp = i % NPT;
      mbar_wait(ptfull0 + 8 * sp, (i / NPT) & 1);
      const int4* pr4 = reinterpret_cast<const int4*>(ptr + sp * TN + crow * 16);
      uint32_t rows[16];
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const int4 v = pr4[q];
        rows[4 * q] = v.x;
        rows[4 * q + 1] = v.y;
        rows[4 * q + 2] = v.z;
        rows[4 * q + 3] = v.w;
      }
      if (PAGE != 1) {
#pragma unroll
        for (int k = 0; k < 16; k++)
          rows[k] = (rows[k] << p.page_shift) | (min(key0 + crow + 8 * k, n - 1) & ((1 << p.page_shift) - 1));
      }
      {
        const int s = i % STK;
        mbar_wait(kempty0 + 8 * s, ((i / STK) & 1) ^ 1);
        const uint32_t ks = sbase + LY::K + s * STAGE_B;
        if (PDLV && !waited && (i >= PDLV - 1 || key0 + TN > n - 8)) {
          pdl_wait();
          waited = true;
        }
#pragma unroll
        for (int k = 0; k < 16; k++) cp_async16_row(ks + doff + 1024 * k, kc, rows[k], kvpol);
        cp_async_arrive(kfull0 + 8 * s);
      }
      {
        const int s = i % ST8;
        mbar_wait(v8empty0 + 8 * s, ((i / ST8) & 1) ^ 1);
        const uint32_t vs = sbase + LY::V + s * STAGE_B;
        if (PDLV && !waited && (i >= (PDLV - 1 < ST8 ? PDLV - 1 : ST8) || key0 + TN > n - 8)) {
          pdl_wait();
          waited = true;
        }
#pragma unroll
        for (int k = 0; k < 16; k++) cp_async16_row(vs + doff + 1024 * k, vc, rows[k], kvpol);
        cp_async_arrive(v8full0 + 8 * s);
      }
    }
    if (PDLV && !waited) pdl_wait();
    return;
  }
  if (wg == 0) {
    // Warp 2 + h transposes head h's V: ldmatrix.trans gives lane (dp, q) dims 2dp, 2dp+1 of keys {2q, 2q+1} + 8m;
    // PRMT pairs reorder to P's key order (2q, 2q+1, 8+2q, 9+2q); stmatrix stores dim rows conflict-free.
    const int uh = warp - 2, lr = lane & 7, mi = lane >> 3;
    uint32_t lsrc[4], ldst[4];
#pragma unroll
    for (int cc = 0; cc < 4; cc++) lsrc[cc] = (8 * mi + lr) * 128 + (((4 * uh + cc) ^ lr) << 4);
    const int dl = 2 * lr + (((lr >> 2) ^ mi) & 1);
#pragma unroll
    for (int G = 0; G < 4; G++) ldst[G] = uh * VT_B + dl * 128 + (((2 * G + (mi >> 1)) ^ (dl & 7)) << 4);
    const uint32_t sel_a = (lane >> 2) < 4 ? 0x6420u : 0x7531u, sel_b = sel_a ^ (0x6420u ^ 0x7531u);
    const int nst = g1 - g0;
    for (int i = 0; i < nst; i++) {
      const int s8 = i % ST8, s16 = i % ST16;
      mbar_wait(v8full0 + 8 * s8, (i / ST8) & 1);
      mbar_wait(v16empty0 + 8 * s16, ((i / ST16) & 1) ^ 1);
      const uint32_t vsrc = sbase + LY::V + s8 * STAGE_B;
      const uint32_t vdst = sbase + LY::V16 + s16 * 2 * VT_B;
#pragma unroll
      for (int cc = 0; cc < 4; cc++) {
        uint32_t r[4][4];
#pragma unroll
        for (int G = 0; G < 4; G++)
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                       : "=r"(r[G][0]), "=r"(r[G][1]), "=r"(r[G][2]), "=r"(r[G][3])
                       : "r"(vsrc + lsrc[cc] + G * 4096));
#pragma unroll
        for (int G = 0; G < 4; G++)
          asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n" ::"r"(vdst + ldst[G] + cc * 2048),
                       "r"(prmt(r[G][0], r[G][1], sel_a)), "r"(prmt(r[G][0], r[G][1], sel_b)), "r"(prmt(r[G][2], r[G][3], sel_a)),
                       "r"(prmt(r[G][2], r[G][3], sel_b))
                       : "memory");
      }
      fence_async_smem();
      __syncwarp();
      if (lane == 0) {
        mbar_arrive(v8empty0 + 8 * s8);
        mbar_arrive(v16full0 + 8 * s16);
      }
    }
    return;
  }
  const int cwg = wg - 1, h = cwg & 1, w = cwg >> 1;
  const int wtid = tid & 127, cw = wtid >> 5;
  const int g = lane >> 2, c4 = lane & 3;
  const int tok0 = 2 * cw;
  float scale = p.qk_scale_log2;
  if (p.scaled) scale *= *p.kscale;
  const float vscale = p.scaled ? *p.vscale : 1.f;
  const uint32_t q_s = sbase + LY::Q + w * TILE_B + h * 64;
  const uint32_t vtbase = sbase + LY::V16 + h * VT_B + 64 * w;
  const uint64_t dq0 = desc_sw128(q_s), dq1 = desc_sw128(q_s + 32);
  const uint64_t dk0 = desc_sw128(sbase + LY::K + w * TILE_B + h * 64), dv0 = desc_sw128(vtbase);
  const int qh = h * 8 + g;
  float o[36], sa[32];
  uint32_t pa[8];
  int i = 0;
  for (int gs = g0; gs < g1; b++) {
    const int tb = tstart[b];
    const int ge = min(g1, tstart[b + 1]);
    const int nt = ge - gs, lt0 = gs - tb;
    const int slot = cta + b;
    const int n = p.SEQ[b];
    const int qpos0 = n - 8 + tok0, kfirst = first_key(n, p.window);
    if (PDLV && gs == g0) pdl_wait();
    bar_sync(1 + w, 256);
    {
      const int mt = h * 128 + wtid;
#pragma unroll
      for (int k = 0; k < 2; k++) {
        int idx = mt + k * 256, r = idx >> 3, c = idx & 7;
        int ti = r >> 3, gq = r & 7;
        int head = (c < 4) ? gq : 8 + gq;
        uint4 x = *reinterpret_cast<const uint4*>(p.Q + ((long)(b * 8 + ti) * 16 + head) * 64 + (c & 3) * 16);
        sts128(sbase + LY::Q + w * TILE_B + swz(r, c), x.x, x.y, x.z, x.w);
      }
    }
    fence_async_smem();
    bar_sync(1 + w, 256);
#pragma unroll
    for (int j = 0; j < 36; j++) o[j] = 0.f;
    float ref0 = -INFINITY, ref1 = -INFINITY;
    for (int t = 0; t < nt; t++) {
      const int ii = i + t;
      const int s = ii % STK;
      mbar_wait(kfull0 + 8 * s, (ii / STK) & 1);
      {
        const uint32_t kb = sbase + LY::K + s * STAGE_B + w * TILE_B + h * 64;
        undef_f<32>(sa);
        wg_fence();
        const uint64_t dk = dk0 + (uint64_t)((s * STAGE_B) >> 4);
        wgmma_qk(sa, dq0, dk, 0);
        wgmma_qk(sa, dq1, dk + 2, 1);
        wg_commit();
      }
      wg_wait<0>();
      fence_f<32>(sa);
      __syncwarp();
      if (lane == 0) mbar_arrive(kempty0 + 8 * s);
      const int key0 = kfirst + (lt0 + t) * TN + 64 * w;
      float a0 = 1.f, a1 = 1.f;
      bool lastv = false;
      // Masks: causal edge; window's old edge on sliding layers.
      const bool wedge = p.window && key0 <= n - 1 - p.window;
      if (key0 + 64 > n - 8 || wedge) {
#pragma unroll
        for (int j = 0; j < 8; j++) {
#pragma unroll
          for (int e = 0; e < 4; e++) {
            int key = key0 + 8 * j + 2 * c4 + (e & 1);
            const int qp = qpos0 + (e >> 1);
            if (!(key < n && key <= qp && (!p.window || key > qp - p.window))) sa[4 * j + e] = -INFINITY;
          }
        }
        // The draft-key tile undoes the +LZD rebase (else draft P underflows E4M3); overflow still takes the redo.
        if (t >= LZT && key0 + 64 > n - 8) {
          lastv = true;
          if (t > LZT) {
            a0 = 64.f;
            a1 = 64.f;
            ref0 -= LZD;
            ref1 -= LZD;
          }
        }
      }
      float r0, r1;
      if (t < LZT) {
        float m0[8], m1[8];
#pragma unroll
        for (int j = 0; j < 8; j++) {
          m0[j] = fmaxf(sa[4 * j], sa[4 * j + 1]);
          m1[j] = fmaxf(sa[4 * j + 2], sa[4 * j + 3]);
        }
#pragma unroll
        for (int k = 4; k > 0; k >>= 1)
#pragma unroll
          for (int j = 0; j < k; j++) {
            m0[j] = fmaxf(m0[j], m0[j + k]);
            m1[j] = fmaxf(m1[j], m1[j + k]);
          }
        float mx0 = m0[0], mx1 = m1[0];
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
        mx0 *= scale;
        mx1 *= scale;
        if (mx0 > ref0 + (7.f + LAZY)) {
          a0 = ex2(ref0 - (mx0 - 7.f));
          ref0 = mx0 - 7.f;
        }
        if (mx1 > ref1 + (7.f + LAZY)) {
          a1 = ex2(ref1 - (mx1 - 7.f));
          ref1 = mx1 - 7.f;
        }
        r0 = ref0 == -INFINITY ? 0.f : ref0;
        r1 = ref1 == -INFINITY ? 0.f : ref1;
      } else {
        if (t == LZT && !lastv) {
          const float sc = ex2(-LZD);
          if (ref0 != -INFINITY) ref0 += LZD;
          if (ref1 != -INFINITY) ref1 += LZD;
#pragma unroll
          for (int j = 0; j < 9; j++) {
            o[4 * j] *= sc;
            o[4 * j + 1] *= sc;
            o[4 * j + 2] *= sc;
            o[4 * j + 3] *= sc;
          }
        }
        r0 = ref0 == -INFINITY ? 0.f : ref0;
        r1 = ref1 == -INFINITY ? 0.f : ref1;
      }
#pragma unroll
      for (int j = 0; j < 8; j++) {
        sa[4 * j] = fmaf(sa[4 * j], scale, -r0);
        sa[4 * j + 1] = fmaf(sa[4 * j + 1], scale, -r0);
        sa[4 * j + 2] = fmaf(sa[4 * j + 2], scale, -r1);
        sa[4 * j + 3] = fmaf(sa[4 * j + 3], scale, -r1);
      }
      if (a0 != 1.f || a1 != 1.f) {
#pragma unroll
        for (int j = 0; j < 9; j++) {
          o[4 * j] *= a0;
          o[4 * j + 1] *= a0;
          o[4 * j + 2] *= a1;
          o[4 * j + 3] *= a1;
        }
      }
#pragma unroll
      for (int kk = 0; kk < 2; kk++) {
#pragma unroll
        for (int a = 0; a < 2; a++) {
          const int j = 4 * kk + 2 * a;
          pa[4 * kk + 2 * a] =
              pack_e4m3(ex2(sa[4 * j]), ex2(sa[4 * j + 1]), ex2(sa[4 * j + 4]), ex2(sa[4 * j + 5]));
          pa[4 * kk + 2 * a + 1] =
              pack_e4m3(ex2(sa[4 * j + 2]), ex2(sa[4 * j + 3]), ex2(sa[4 * j + 6]), ex2(sa[4 * j + 7]));
        }
      }
      if (t >= LZT) {
        uint32_t acc = 0;
#pragma unroll
        for (int q = 0; q < 8; q++) acc |= pa[q] + 0x02020202u;
        if (__any_sync(0xffffffff, (acc & 0x80808080u) != 0)) {
          // sa is finite log2 logits minus ref: the redo is exact for any late max
          float m0[8], m1[8];
#pragma unroll
          for (int j = 0; j < 8; j++) {
            m0[j] = fmaxf(sa[4 * j], sa[4 * j + 1]);
            m1[j] = fmaxf(sa[4 * j + 2], sa[4 * j + 3]);
          }
#pragma unroll
          for (int k = 4; k > 0; k >>= 1)
#pragma unroll
            for (int j = 0; j < k; j++) {
              m0[j] = fmaxf(m0[j], m0[j + k]);
              m1[j] = fmaxf(m1[j], m1[j + k]);
            }
          float px0 = m0[0], px1 = m1[0];
          px0 = fmaxf(px0, __shfl_xor_sync(0xffffffff, px0, 1));
          px0 = fmaxf(px0, __shfl_xor_sync(0xffffffff, px0, 2));
          px1 = fmaxf(px1, __shfl_xor_sync(0xffffffff, px1, 1));
          px1 = fmaxf(px1, __shfl_xor_sync(0xffffffff, px1, 2));
          float k0 = 1.f, k1 = 1.f, d0 = 0.f, d1 = 0.f;
          if (px0 > 8.6f) {
            d0 = px0 - LZS;
            k0 = ex2(-d0);
            ref0 = r0 + d0;
          }
          if (px1 > 8.6f) {
            d1 = px1 - LZS;
            k1 = ex2(-d1);
            ref1 = r1 + d1;
          }
#pragma unroll
          for (int j = 0; j < 8; j++) {
            sa[4 * j] -= d0;
            sa[4 * j + 1] -= d0;
            sa[4 * j + 2] -= d1;
            sa[4 * j + 3] -= d1;
          }
#pragma unroll
          for (int j = 0; j < 9; j++) {
            o[4 * j] *= k0;
            o[4 * j + 1] *= k0;
            o[4 * j + 2] *= k1;
            o[4 * j + 3] *= k1;
          }
#pragma unroll
          for (int kk = 0; kk < 2; kk++) {
#pragma unroll
            for (int a = 0; a < 2; a++) {
              const int j = 4 * kk + 2 * a;
              pa[4 * kk + 2 * a] =
                  pack_e4m3(ex2(sa[4 * j]), ex2(sa[4 * j + 1]), ex2(sa[4 * j + 4]), ex2(sa[4 * j + 5]));
              pa[4 * kk + 2 * a + 1] =
                  pack_e4m3(ex2(sa[4 * j + 2]), ex2(sa[4 * j + 3]), ex2(sa[4 * j + 6]), ex2(sa[4 * j + 7]));
            }
          }
        }
      }
      const int s16 = ii % ST16;
      mbar_wait(v16full0 + 8 * s16, (ii / ST16) & 1);
      {
        const uint32_t vt = vtbase + s16 * 2 * VT_B;
        wg_fence();
        const uint64_t dv = dv0 + (uint64_t)((s16 * 2 * VT_B) >> 4);
        wgmma_pv8(o, pa, dv);
        wgmma_pv8(o, pa + 4, dv + 2);
        wg_commit();
        wg_wait<0>();
        fence_f<36>(o);
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(v16empty0 + 8 * s16);
    }
    if (PDLV && ge == g1) pdl_trigger();
    // w = 1 hands (o, l, ref) to w = 0 in two rounds: o[0..15], l, ref; then o[16..31]
    float* xs = reinterpret_cast<float*>(sgen + LY::WC) + h * 20 * 128 + wtid;
    float s0[2], s1[2], L[2], M[2];
    if (w == 1) {
#pragma unroll
      for (int k = 0; k < 16; k++) xs[k * 128] = o[k];
      xs[16 * 128] = o[32];
      xs[17 * 128] = o[34];
      xs[18 * 128] = ref0;
      xs[19 * 128] = ref1;
    }
    bar_sync(3 + h, 256);
    if (w == 0) {
#pragma unroll
      for (int e = 0; e < 2; e++) {
        const float la = o[32 + 2 * e], ra = e ? ref1 : ref0, lb = xs[(16 + e) * 128], rb = xs[(18 + e) * 128];
        float m = -INFINITY;
        if (la > 0.f) m = ra;
        if (lb > 0.f) m = fmaxf(m, rb);
        s0[e] = la > 0.f ? ex2(ra - m) : 0.f;
        s1[e] = lb > 0.f ? ex2(rb - m) : 0.f;
        L[e] = la * s0[e] + lb * s1[e];
        M[e] = m;
      }
#pragma unroll
      for (int k = 0; k < 16; k++) o[k] = o[k] * s0[(k >> 1) & 1] + xs[k * 128] * s1[(k >> 1) & 1];
    }
    bar_sync(3 + h, 256);
    if (w == 1) {
#pragma unroll
      for (int k = 16; k < 32; k++) xs[(k - 16) * 128] = o[k];
    }
    bar_sync(3 + h, 256);
    if (w == 0) {
#pragma unroll
      for (int k = 16; k < 32; k++) o[k] = o[k] * s0[(k >> 1) & 1] + xs[(k - 16) * 128] * s1[(k >> 1) & 1];
#pragma unroll
      for (int e = 0; e < 2; e++) {
        const long base = (long)slot * 128 + (tok0 + e) * 16 + qh;
        const float inv = L[e] > 0.f ? vscale / L[e] : 0.f;
        float* dst = p.OP + base * 64;
#pragma unroll
        for (int j = 0; j < 8; j++)
          *reinterpret_cast<float2*>(dst + 8 * j + 2 * c4) =
              make_float2(o[4 * j + 2 * e] * inv, o[4 * j + 2 * e + 1] * inv);
        if (c4 == 0) p.LSEP[base] = L[e] > 0.f ? M[e] + __log2f(L[e]) : -INFINITY;
      }
    }
    if (ge < g1) bar_sync(3 + h, 256);  // w = 0 has read xs before w = 1's next hand-off
    i += nt;
    gs = ge;
  }
}
// verify_merge (every attn_verify batch): 32 / SG (token, head) rows per CTA, SG slot groups per row.
// PDL dependent at page 1: slot range and gate are read before griddepcontrol.wait.
// The combine is FlashAttention's split-KV merge (BSD-3-Clause); then RMSNorm(BF16 attention) x sigmoid(gate).
constexpr int CM_THR = 512, CM_CHUNK = 12;
// combine (M, den, a) with lane ^ 16's
__device__ __forceinline__ void comb_xor16(float& M, float& den, float& a0, float& a1, float& a2, float& a3) {
  const float M2 = __shfl_xor_sync(0xffffffff, M, 16), d2 = __shfl_xor_sync(0xffffffff, den, 16);
  const float b0 = __shfl_xor_sync(0xffffffff, a0, 16), b1 = __shfl_xor_sync(0xffffffff, a1, 16);
  const float b2 = __shfl_xor_sync(0xffffffff, a2, 16), b3 = __shfl_xor_sync(0xffffffff, a3, 16);
  const float mx = fmaxf(M, M2);
  const float s1 = M == -INFINITY ? 0.f : ex2(M - mx), s2 = M2 == -INFINITY ? 0.f : ex2(M2 - mx);
  den = den * s1 + d2 * s2;
  a0 = a0 * s1 + b0 * s2; a1 = a1 * s1 + b1 * s2; a2 = a2 * s1 + b2 * s2; a3 = a3 * s1 + b3 * s2;
  M = mx;
}
__global__ void __launch_bounds__(CM_THR) verify_merge(const float* __restrict__ OP, const float* __restrict__ LSEP,
    const int* __restrict__ SEQ, const __nv_bfloat16* __restrict__ QKV, __nv_bfloat16* __restrict__ OUT, int B,
    int G, int window, int SG) {
  __shared__ float red[CM_THR / 2 * 6];  // one record per (warp, quad)
  __shared__ int sred[2][CM_THR / 32];
  __shared__ unsigned char held[1024];  // held[j]: CTA lo + j ran tiles of b (G <= 1024)
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, q = tid & 15, sg = (tid >> 4) & (SG - 1), rr = (tid >> 4) / SG;
  const int row = blockIdx.x * (32 / SG) + rr;  // one token per CTA (32 / SG <= 16)
  const int t = row >> 4, hh = row & 15, b = t >> 3, R = (t & 7) * 16 + hh;
  uint2 gv = make_uint2(0u, 0u);
  if (sg == 0) gv = __ldg(reinterpret_cast<const uint2*>(QKV + (long)t * 2304 + 1280 + hh * 64 + 4 * q));
  // attn_verify's tstart[b] and T
  int before = 0, all = 0;
  for (int r = tid; r < B; r += CM_THR) {
  const int n = SEQ[r];
  const int nt = (n - first_key(n, window) + TN - 1) / TN;
  all += nt;
  if (r < b) before += nt;
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) { before += __shfl_xor_sync(0xffffffff, before, o); all += __shfl_xor_sync(0xffffffff, all, o); }
  if (lane == 0) { sred[0][wid] = before; sred[1][wid] = all; }
  __syncthreads();
  int t0 = 0, T = 0;
#pragma unroll
  for (int w = 0; w < CM_THR / 32; w++) { t0 += sred[0][w]; T += sred[1][w]; }
  const int nb_ = SEQ[b];
  const int t1 = t0 + (nb_ - first_key(nb_, window) + TN - 1) / TN;
  // CTAs lo..hi hold request b's first and last tile (some between may hold none when Tv / G < 4)
  const unsigned Tv = 4u * T + (unsigned)B * SEG_COST, first = 4u * t0 + (unsigned)b * SEG_COST + SEG_COST;
  const int NT4 = 4 * (t1 - t0);
  const int lo = (int)(((first + 4) * G + Tv - 1) / Tv) - 1, hi = (int)(((first + NT4) * G + Tv - 1) / Tv) - 1;
  const int ns = hi - lo + 1;  // one slot per CTA
  for (int j = tid; j <= hi - lo; j += CM_THR) {
  const unsigned c = lo + j;
  const int q0 = min(max((int)(c * Tv / G - first), 0), NT4) >> 2;
  const int q1 = min(max((int)((c + 1) * Tv / G - first), 0), NT4) >> 2;
  held[j] = q1 > q0;
  }
  __syncthreads();
  pdl_wait();
  float M = -INFINITY, den = 0.f, a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
  for (int s0 = sg; s0 < ns; s0 += SG * CM_CHUNK) {
  float l[CM_CHUNK];
  float4 v[CM_CHUNK];
#pragma unroll
  for (int k = 0; k < CM_CHUNK; k++) {
  const int s = s0 + k * SG;
  l[k] = -INFINITY;
  v[k] = make_float4(0.f, 0.f, 0.f, 0.f);
  if (s < ns && held[s]) {
  const long r = (long)(lo + s + b) * 128 + R;
  l[k] = __ldcg(LSEP + r);
  v[k] = __ldcg(reinterpret_cast<const float4*>(OP + r * 64) + q);
  }
  }
  float mx = M;
#pragma unroll
  for (int k = 0; k < CM_CHUNK; k++) mx = fmaxf(mx, l[k]);
  if (mx != -INFINITY) {
  const float sc = M == -INFINITY ? 0.f : ex2(M - mx);
  a0 *= sc; a1 *= sc; a2 *= sc; a3 *= sc; den *= sc;
#pragma unroll
  for (int k = 0; k < CM_CHUNK; k++) {
  const float wk = l[k] == -INFINITY ? 0.f : ex2(l[k] - mx);
  a0 = fmaf(v[k].x, wk, a0); a1 = fmaf(v[k].y, wk, a1); a2 = fmaf(v[k].z, wk, a2); a3 = fmaf(v[k].w, wk, a3);
  den += wk;
  }
  M = mx;
  }
  }
  // combine slot groups: sg ^ 1 by shuffle, then (SG >= 4) the row's SG / 2 warps via shared memory
  if (SG >= 2) comb_xor16(M, den, a0, a1, a2, a3);
  if (SG >= 4) {
    const int wpr = SG >> 1;
    if (lane < 16) {
      float* rw = red + (wid * 16 + q) * 6;
      rw[0] = M; rw[1] = den; rw[2] = a0; rw[3] = a1; rw[4] = a2; rw[5] = a3;
    }
    __syncthreads();
    if (wid & (wpr - 1)) return;
    float rm[CM_THR / 64], rs[CM_THR / 64][5];  // lane (q, h) takes the records of warps h, h + 2, ...
    float mx = -INFINITY;
#pragma unroll
    for (int k = 0; k < CM_THR / 64; k++) {
      const int w = 2 * k + (lane >> 4);
      const float* rq = red + ((wid + w) * 16 + q) * 6;
      rm[k] = w < wpr ? rq[0] : -INFINITY;
#pragma unroll
      for (int e = 0; e < 5; e++) rs[k][e] = w < wpr ? rq[1 + e] : 0.f;
      mx = fmaxf(mx, rm[k]);
    }
    den = a0 = a1 = a2 = a3 = 0.f;
    if (mx != -INFINITY) {
#pragma unroll
      for (int k = 0; k < CM_THR / 64; k++) {
        const float wq = rm[k] == -INFINITY ? 0.f : ex2(rm[k] - mx);
        den = fmaf(wq, rs[k][0], den);
        a0 = fmaf(wq, rs[k][1], a0); a1 = fmaf(wq, rs[k][2], a1); a2 = fmaf(wq, rs[k][3], a2); a3 = fmaf(wq, rs[k][4], a3);
      }
    }
    M = mx;
    comb_xor16(M, den, a0, a1, a2, a3);
  }
  const float id = den > 0.f ? 1.f / den : 0.f;
  const float x0 = __bfloat162float(__float2bfloat16_rn(a0 * id)), x1 = __bfloat162float(__float2bfloat16_rn(a1 * id));
  const float x2 = __bfloat162float(__float2bfloat16_rn(a2 * id)), x3 = __bfloat162float(__float2bfloat16_rn(a3 * id));
  float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
#pragma unroll
  for (int o = 8; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
  if (sg == 0) {
  const float r = rsqrtf(ss * (1.f / 64) + 1e-5f);
  const float g0 = __uint_as_float(gv.x << 16), g1 = __uint_as_float(gv.x & 0xffff0000u);
  const float g2 = __uint_as_float(gv.y << 16), g3 = __uint_as_float(gv.y & 0xffff0000u);
  __nv_bfloat162 y0 = __floats2bfloat162_rn(x0 * r / (1.f + __expf(-g0)), x1 * r / (1.f + __expf(-g1)));
  __nv_bfloat162 y1 = __floats2bfloat162_rn(x2 * r / (1.f + __expf(-g2)), x3 * r / (1.f + __expf(-g3)));
  *reinterpret_cast<uint2*>(OUT + (long)t * 1024 + hh * 64 + 4 * q) =
  make_uint2(*reinterpret_cast<uint32_t*>(&y0), *reinterpret_cast<uint32_t*>(&y1));
  }
}
}
void verify_merge(torch::Tensor op, torch::Tensor lsep, torch::Tensor seq, torch::Tensor qkv, torch::Tensor out,
                  int64_t grid, int64_t window, int64_t pdl) {
  const int B = (int)seq.size(0);
  // CM_CHUNK slots per group; a request has at most grid / B + 2 slots
  int SG = 1;
  while (SG < 32 && SG * muse_verify::CM_CHUNK < grid / B + 2) SG <<= 1;
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(B * 8 * 16 / (32 / SG));
  lc.blockDim = dim3(muse_verify::CM_THR);
  lc.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  lc.attrs = attr;
  lc.numAttrs = pdl ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, muse_verify::verify_merge, op.data_ptr<float>(), lsep.data_ptr<float>(),
      seq.data_ptr<int>(), reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), B, (int)grid, (int)window, SG));
}


void attn_verify(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq,
                 torch::Tensor op, torch::Tensor lsep, torch::Tensor ks, torch::Tensor vs,
                 double qk_scale_log2, int64_t scaled, int64_t page, int64_t grid, int64_t window) {
  TORCH_CHECK(seq.size(0) <= muse_verify::MAXB, "batch");
  muse_verify::Params p{q.data_ptr<uint8_t>(),
                  kc.data_ptr<uint8_t>(),
                  vc.data_ptr<uint8_t>(),
                  pt.data_ptr<int>(),
                  (int)pt.stride(0),
                  seq.data_ptr<int>(),
                  (int)seq.size(0),
                  op.data_ptr<float>(),
                  lsep.data_ptr<float>(),
                  ks.data_ptr<float>(),
                  vs.data_ptr<float>(),
                  (float)qk_scale_log2,
                  (int)scaled,
                  (int)window,
                  0};
  size_t smem = 1024 + muse_verify::Layout::BYTES;
  TORCH_CHECK(page >= 1 && page <= 4096 && (page & (page - 1)) == 0, "page size: a power of two");
  while ((1 << p.page_shift) < page) p.page_shift++;
  if (page == 1) {  // PDL chain: waits on the prep, triggers the merge
    auto k = muse_verify::attn_verify<1, 4>;
    C10_CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    launch_pdl(k, dim3((int)grid), dim3(muse_verify::NTHR), smem, 1, p);
    return;
  }
  auto k = muse_verify::attn_verify<0, 0>;
  C10_CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
  k<<<(int)grid, muse_verify::NTHR, smem, at::cuda::getCurrentCUDAStream()>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""
for _key, _val in (("SEG_COST_", VF_SEG_COST), ("WGMMA_FNS", _vfull_wgmma_src()), ("STK_", VF_STAGES), ("ST8_", VF_ST8),
                   ("ST16_", VF_ST16), ("PD_", VF_PD)):
    _VFULL_SRC = _VFULL_SRC.replace(_key, str(_val))


# Sliding-window verify, q_len 2..8, batch <= SLIDING_VERIFY_MAX_BATCH, one launch: a 16- or 8-CTA cluster per
# (request, KV head, 2-token tile) splits the window's 16-key steps; warps hold K/V in registers (no smem pipeline);
# partials merge over DSMEM. Time (us) vs attn_verify: batch 1 9.5 vs 14.5 (8.7 with 16 CTAs), 2 10.3 vs 16.5,
# 4 12.4 vs 15.0, 8 19.6 vs 17.4.
_SLIDING_VERIFY_SRC = _CUDA_COMMON + r"""
namespace muse_sliding_verify {
constexpr int D = 64;
constexpr int GROUP = 8;       // query heads per KV head
constexpr int TILE_TOK = 2;    // 16-row tile = 2 tokens x 8 heads
constexpr int MAX_L = 8;
constexpr int STEP = 16;       // m16n8k16 k-extent
constexpr int OS = D + 4;      // padded row stride
constexpr float LOG2E = 1.4426950408889634f;
constexpr float EPS = 1e-5f;

// m16n8k16 FP16 mma, FP32 accumulate (fragment layouts as in FlashAttention-2, BSD-3-Clause, Tri Dao).
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// sliding_verify: sliding-layer verify for q_len 2..8 at batch <= SLIDING_VERIFY_MAX_BATCH (any page size). Numerics:
// stock-rounded E4M3 q held as FP16, new K/V rows as stock writes them, FA3's BF16 out, then the gated RMSNorm.
// Grid (CL, tiles, B * Hkv), a cluster per (request, KV head, tile). Rank r's warp w takes key steps
// r * NW + w + i * CL * NW; rank r finishes rows r * RPR .. + RPR - 1. SP: steps over the past keys only (a 2,048
// window: 128), one warp per CTA adds the block's new keys from smem. CS: q_len 8, 16 query / 2 KV heads (the TP8
// verify block) as compile-time constants, the same code otherwise.
template <int NW, int MAXST, int CL, bool SP, bool CS = false>
__global__ void __launch_bounds__(NW * 32)
sliding_verify_kernel(const __nv_bfloat16* qkv, const int64_t* __restrict__ positions,
                      const int64_t* __restrict__ cache_loc, const int* __restrict__ page_table,
                      uint8_t* k_cache, uint8_t* v_cache, const float* __restrict__ k_scale_p,
                      const float* __restrict__ v_scale_p, const float* __restrict__ cos_sin,
                      __nv_bfloat16* __restrict__ out, int L, int hq, int hkv, int page, int pt_stride, int window,
                      float qk_factor, float sm_scale, int use_rope) {
  if (CS) {
    L = 8;
    hq = 16;
    hkv = 2;
  }
  constexpr int RPR = 16 / CL;
  __shared__ __align__(16) float part_o[NW][16][OS];
  __shared__ __align__(16) float recv[CL][RPR][OS];  // o, max, sum
  __shared__ float part_m[NW][16], part_l[NW][16];
  __shared__ __align__(16) __half qs[16][D];
  __shared__ __align__(16) uint8_t newk[MAX_L][D], newv[MAX_L][D];
  __shared__ __align__(8) uint64_t mbar;
  const int rank = blockIdx.x, tile = blockIdx.y;
  const int b = blockIdx.z / hkv, h = blockIdx.z % hkv;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, c = lane & 3;  // mma row group, column pair
  const bool writer = rank == 0 && tile == 0;

  const int row_stride = (2 * hq + 2 * hkv) * D;
  const int p0 = (int)positions[(size_t)b * L];
  const int start = max(0, p0 - window + 1);
  const int end = p0 + L;
  const int nsteps = ((SP ? p0 : end) - start + STEP - 1) / STEP;
  const int gw = rank * NW + warp;
  const float k_scale = *k_scale_p, v_scale = *v_scale_p;

  // RoPE factors need only positions: load them before pdl_wait.
  float2 kco = make_float2(0.f, 0.f), ksi = kco;
  float4 qco = make_float4(0.f, 0.f, 0.f, 0.f), qsi = qco;
  if (use_rope) {
    if (tid < MAX_L * 16) {
      const int kj = tid >> 4;
      const float* cs = cos_sin + (size_t)(p0 + (kj < L ? kj : 0)) * D + (tid & 15) * 2;
      kco = *reinterpret_cast<const float2*>(cs);
      ksi = *reinterpret_cast<const float2*>(cs + D / 2);
    }
    if (tid < 128) {
      const int j = tile * TILE_TOK + (tid >> 3) / 8;
      const float* cs = cos_sin + (size_t)(p0 + (j < L ? j : 0)) * D + (tid & 7) * 4;
      qco = *reinterpret_cast<const float4*>(cs);
      qsi = *reinterpret_cast<const float4*>(cs + D / 2);
    }
  }
  int prow[(MAXST + 1) / 2];
  {
    const int* pt = page_table + (size_t)b * pt_stride;
#pragma unroll
    for (int s2 = 0; s2 < (MAXST + 1) / 2; s2++) {
      const int e = s2 * 32 + lane;
      const int kp = min(start + (gw + (e / STEP) * CL * NW) * STEP + e % STEP, SP ? max(p0 - 1, 0) : end - 1);
      prow[s2] = pt[kp / page] * page + kp % page;
    }
  }
  // K: dims 16c .. +15 of keys g, 8 + g; V: dims 8g .. +7 of keys 2c, 2c + 1, 2c + 8, 2c + 9.
  uint4 kr[MAXST][2];
  uint2 vr[MAXST][4];
#pragma unroll
  for (int i = 0; i < MAXST; i++) {
#pragma unroll
    for (int t = 0; t < 2; t++)
      kr[i][t] = __ldg(reinterpret_cast<const uint4*>(
          k_cache + ((int64_t)__shfl_sync(0xffffffff, prow[i / 2], (i & 1) * STEP + t * 8 + g) * hkv + h) * D + 16 * c));
#pragma unroll
    for (int t = 0; t < 4; t++) {
      const int e = i * STEP + 2 * c + (t & 1) + (t >> 1) * 8;
      const int vrow = __shfl_sync(0xffffffff, prow[i / 2], (i & 1) * STEP + e % STEP);
      vr[i][t] = make_uint2(0u, 0u);
      if (start + (gw + i * CL * NW) * STEP + e % STEP < (SP ? p0 : end))
        vr[i][t] = __ldg(reinterpret_cast<const uint2*>(v_cache + ((int64_t)vrow * hkv + h) * D + 8 * g));
    }
  }
  // The new tokens' cache rows (step metadata), read before the wait so the writer's stores don't stall on them.
  int64_t new_row = 0;
  if (writer && tid < MAX_L * 16 && (tid >> 4) < L) new_row = cache_loc[b * L + (tid >> 4)];
  // Nothing above reads the projection output.
  pdl_wait();
  pdl_trigger();
  // An early q load spills at MAXST >= 3 (6 x 3 must stay <= 96 registers).
  constexpr bool EARLY_Q = MAXST <= 2;
  const int qr = tid >> 3, qd0 = (tid & 7) * 8, qj = tile * TILE_TOK + qr / 8;
  const uint4* qsrc = reinterpret_cast<const uint4*>(
      qkv + (size_t)(b * L + (qj < L ? qj : 0)) * row_stride + (h * GROUP + qr % 8) * D + qd0);
  uint4 qin = make_uint4(0u, 0u, 0u, 0u);
  if (EARLY_Q && tid < 128) qin = *qsrc;

  // Each rank gets RPR rows from every rank by st.async.
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(&mbar)));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(smem_u32(&mbar)), "r"(CL * RPR * (D + 2) * 4) : "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  // New K/V (one CTA stores them) and the tile's queries in one block, so their chains interleave. K: RMSNorm (+ RoPE),
  // E4M3 over the cache scales. Queries rounded as stock: BF16, then E4M3 as FA3 takes them (qk_factor is in the
  // softmax scale); row r = token 2 * tile + r / 8, head h * 8 + r % 8.
  static_assert(MAX_L * 16 == 128, "new K/V threads == query threads");
  if (tid < 128) {
    const int kj = tid >> 4, kd0 = (tid & 15) * 4;
    const bool live = kj < L;
    const __nv_bfloat16* src = qkv + (size_t)(b * L + (live ? kj : 0)) * row_stride;
    const uint2 kin = *reinterpret_cast<const uint2*>(src + (hq + h) * D + kd0);
    const uint2 vin = *reinterpret_cast<const uint2*>(src + (hq + hkv + h) * D + kd0);
    if (!EARLY_Q) qin = *qsrc;
    const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&kin);
    const __nv_bfloat16* vb = reinterpret_cast<const __nv_bfloat16*>(&vin);
    const __nv_bfloat16* qb = reinterpret_cast<const __nv_bfloat16*>(&qin);
    float x[4], ss = 0.f, y[8], qss = 0.f;
#pragma unroll
    for (int e = 0; e < 4; e++) { x[e] = __bfloat162float(kb[e]); ss += __fmul_rn(x[e], x[e]); }
#pragma unroll
    for (int e = 0; e < 8; e++) { y[e] = __bfloat162float(qb[e]); qss += __fmul_rn(y[e], y[e]); }
#pragma unroll
    for (int o = 8; o; o >>= 1) {
      ss += __shfl_xor_sync(0xffffffff, ss, o);
      if (o <= 4) qss += __shfl_xor_sync(0xffffffff, qss, o);
    }
    const float r = rsqrtf(ss / D + EPS), qrn = rsqrtf(qss / D + EPS);
#pragma unroll
    for (int e = 0; e < 4; e++) x[e] = bf16r(x[e] * r);
#pragma unroll
    for (int e = 0; e < 4; e++) { y[2 * e] *= qrn; y[2 * e + 1] *= qrn; bf16r2(y[2 * e], y[2 * e + 1]); }
    if (use_rope) {  // K interleaved pairs, rounded as stock's FusedQKNorm (BF16 out)
      const float cv[2] = {kco.x, kco.y}, sv[2] = {ksi.x, ksi.y};
#pragma unroll
      for (int e = 0; e < 2; e++) rope_pair_stock(x[2 * e], x[2 * e + 1], cv[e], sv[e]);
      const float qc[4] = {qco.x, qco.y, qco.z, qco.w}, qs4[4] = {qsi.x, qsi.y, qsi.z, qsi.w};
#pragma unroll
      for (int e = 0; e < 4; e++) rope_pair_stock(y[2 * e], y[2 * e + 1], qc[e], qs4[e]);
    }
    if (live) {  // stock's set_kv_buffer: divided by the cache scale, BF16, then E4M3 (unit scales: exact as is)
      const bool unit = k_scale == 1.f && v_scale == 1.f;
      uint32_t kw = 0, vw = 0;
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const float v = __bfloat162float(vb[e]);
        kw |= (uint32_t)to_e4m3(unit ? x[e] : bf16r(__fdiv_rn(x[e], k_scale))) << (8 * e);
        vw |= (uint32_t)to_e4m3(unit ? v : bf16r(__fdiv_rn(v, v_scale))) << (8 * e);
      }
      *reinterpret_cast<uint32_t*>(&newk[kj][kd0]) = kw;
      *reinterpret_cast<uint32_t*>(&newv[kj][kd0]) = vw;
      if (writer) {
        const int64_t row = new_row;
        *reinterpret_cast<uint32_t*>(k_cache + (row * hkv + h) * D + kd0) = kw;
        *reinterpret_cast<uint32_t*>(v_cache + (row * hkv + h) * D + kd0) = vw;
      }
    }
#pragma unroll
    for (int e = 0; e < 4; e++)
      *reinterpret_cast<uint32_t*>(&qs[qr][qd0 + 2 * e]) = qj < L ? q_e4m3_h2(y[2 * e], y[2 * e + 1]) : 0u;
  }
  // Gate logits, loaded early.
  const int mr = rank * RPR + warp;
  const int mj = tile * TILE_TOK + mr / 8;
  const bool mlive = warp < RPR && mj < L;
  const size_t mt = (size_t)(b * L + (mlive ? mj : 0));
  const __nv_bfloat162 gate = *reinterpret_cast<const __nv_bfloat162*>(
      qkv + mt * row_stride + (hq + 2 * hkv) * D + (h * GROUP + mr % 8) * D + 2 * lane);
  __syncthreads();
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");  // all mbarriers initialized (under the K/V gather)

#pragma unroll
  for (int i = 0; i < MAXST; i++) {
    const int base = start + (gw + i * CL * NW) * STEP;
    if (!SP && base + STEP - 1 >= p0) {
#pragma unroll
      for (int t = 0; t < 2; t++) {
        const int kp = base + t * 8 + g;
        if (kp >= p0 && kp < end) kr[i][t] = *reinterpret_cast<const uint4*>(&newk[kp - p0][16 * c]);
      }
#pragma unroll
      for (int t = 0; t < 4; t++) {
        const int kp = base + 2 * c + (t & 1) + (t >> 1) * 8;
        if (kp >= p0 && kp < end) vr[i][t] = *reinterpret_cast<const uint2*>(&newv[kp - p0][8 * g]);
      }
    }
  }
  // Head dims permuted (k-step s: dims 16c + 4s .. +3) to match the key bytes.
  uint32_t qa[4][4];
#pragma unroll
  for (int s = 0; s < 4; s++) {
    const int d = 16 * c + 4 * s;
    qa[s][0] = *reinterpret_cast<const uint32_t*>(&qs[g][d]);
    qa[s][1] = *reinterpret_cast<const uint32_t*>(&qs[g + 8][d]);
    qa[s][2] = *reinterpret_cast<const uint32_t*>(&qs[g][d + 2]);
    qa[s][3] = *reinterpret_cast<const uint32_t*>(&qs[g + 8][d + 2]);
  }
  // SP: the new keys (score cols 0..7), before the warp's gather lands.
  const bool xw = SP && gw == CL * NW - 1;
  float sx[4] = {0.f, 0.f, 0.f, 0.f};
  uint2 vx[2] = {make_uint2(0u, 0u), make_uint2(0u, 0u)};
  if (xw) {
    const uint4 kx = p0 + g < end ? *reinterpret_cast<const uint4*>(&newk[g][16 * c]) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int t = 0; t < 2; t++)
      if (p0 + 2 * c + t < end) vx[t] = *reinterpret_cast<const uint2*>(&newv[2 * c + t][8 * g]);
#pragma unroll
    for (int s = 0; s < 4; s++) {
      const uint32_t w = s == 0 ? kx.x : s == 1 ? kx.y : s == 2 ? kx.z : kx.w;
      mma16816(sx, qa[s], fp8x2_to_h2(w), fp8x2_to_h2(w >> 16));
    }
  }
  float sc[MAXST][2][4];
#pragma unroll
  for (int i = 0; i < MAXST; i++)
#pragma unroll
    for (int t = 0; t < 2; t++) {
      float sb[4] = {0.f, 0.f, 0.f, 0.f};  // SP: a second accumulator (permuted head dims 32..63)
#pragma unroll
      for (int e = 0; e < 4; e++) sc[i][t][e] = 0.f;
#pragma unroll
      for (int s = 0; s < 4; s++) {
        const uint32_t w = s == 0 ? kr[i][t].x : s == 1 ? kr[i][t].y : s == 2 ? kr[i][t].z : kr[i][t].w;
        mma16816(SP && s >= 2 ? sb : sc[i][t], qa[s], fp8x2_to_h2(w), fp8x2_to_h2(w >> 16));
      }
#pragma unroll
      for (int e = 0; e < 4; e++)
        if (SP) sc[i][t][e] += sb[e];
    }
  // Causal inside the block, window behind.
  const float scale = sm_scale * qk_factor * k_scale * LOG2E;
  const int qp0 = p0 + tile * TILE_TOK, qp1 = qp0 + 1;
  float m0 = -INFINITY, m1 = -INFINITY;
#pragma unroll
  for (int i = 0; i < MAXST; i++) {
    const int st = gw + i * CL * NW;
    const int base = start + st * STEP;
    // A step inside every row's causal window needs no per-key mask (same result). SP: scale in the exponent.
    const bool inner = st < nsteps && base + STEP - 1 <= (SP ? p0 - 1 : qp0) && base > qp1 - window;
#pragma unroll
    for (int t = 0; t < 2; t++) {
      if (inner) {
#pragma unroll
        for (int e = 0; e < 4; e++)
          if (!SP) sc[i][t][e] *= scale;
      } else {
#pragma unroll
        for (int e = 0; e < 4; e++) {
          const int kp = base + t * 8 + 2 * c + (e & 1), qp = e < 2 ? qp0 : qp1;
          const bool ok = st < nsteps && kp <= (SP ? p0 - 1 : qp) && kp > qp - window;
          sc[i][t][e] = ok ? (SP ? sc[i][t][e] : sc[i][t][e] * scale) : -INFINITY;
        }
      }
      m0 = fmaxf(m0, fmaxf(sc[i][t][0], sc[i][t][1]));
      m1 = fmaxf(m1, fmaxf(sc[i][t][2], sc[i][t][3]));
    }
  }
  if (xw) {  // new keys: causal in the block, window behind
#pragma unroll
    for (int e = 0; e < 4; e++) {
      const int kp = p0 + 2 * c + (e & 1), qp = e < 2 ? qp0 : qp1;
      sx[e] = kp < end && kp <= qp && kp > qp - window ? sx[e] : -INFINITY;
    }
    m0 = fmaxf(m0, fmaxf(sx[0], sx[1]));
    m1 = fmaxf(m1, fmaxf(sx[2], sx[3]));
  }
#pragma unroll
  for (int o = 1; o <= 2; o <<= 1) {
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, o));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, o));
  }
  if (SP) { m0 *= scale; m1 *= scale; }  // the max of the scaled scores (scale > 0)
  const float ms0 = m0 == -INFINITY ? 0.f : m0, ms1 = m1 == -INFINITY ? 0.f : m1;
  float l0 = 0.f, l1 = 0.f;
  float oacc[8][4];
#pragma unroll
  for (int j = 0; j < 8; j++)
#pragma unroll
    for (int e = 0; e < 4; e++) oacc[j][e] = 0.f;
#pragma unroll
  for (int i = 0; i < MAXST; i++) {
    float p[2][4];
#pragma unroll
    for (int t = 0; t < 2; t++)
#pragma unroll
      for (int e = 0; e < 4; e++)
        p[t][e] = ex2(SP ? fmaf(sc[i][t][e], scale, -(e < 2 ? ms0 : ms1)) : sc[i][t][e] - (e < 2 ? ms0 : ms1));
    l0 += p[0][0] + p[0][1] + p[1][0] + p[1][1];
    l1 += p[0][2] + p[0][3] + p[1][2] + p[1][3];
    const uint32_t pa[4] = {pack_h2(p[0][0], p[0][1]), pack_h2(p[0][2], p[0][3]), pack_h2(p[1][0], p[1][1]),
                            pack_h2(p[1][2], p[1][3])};
    // byte_perm pairs keys (2c, 2c + 1), (2c + 8, 2c + 9) per dim; n-tile half * 4 + n = dim 8g + half * 4 + n,
    // so output column 2c (2c + 1) is dim 16c + n (16c + 8 + n).
#pragma unroll
    for (int half = 0; half < 2; half++) {
      const uint32_t x0 = half ? vr[i][0].y : vr[i][0].x, x1 = half ? vr[i][1].y : vr[i][1].x;
      const uint32_t y0 = half ? vr[i][2].y : vr[i][2].x, y1 = half ? vr[i][3].y : vr[i][3].x;
      const uint32_t lo0 = __byte_perm(x0, x1, 0x5140), hi0 = __byte_perm(x0, x1, 0x7362);
      const uint32_t lo1 = __byte_perm(y0, y1, 0x5140), hi1 = __byte_perm(y0, y1, 0x7362);
      mma16816(oacc[half * 4 + 0], pa, fp8x2_to_h2(lo0), fp8x2_to_h2(lo1));
      mma16816(oacc[half * 4 + 1], pa, fp8x2_to_h2(lo0 >> 16), fp8x2_to_h2(lo1 >> 16));
      mma16816(oacc[half * 4 + 2], pa, fp8x2_to_h2(hi0), fp8x2_to_h2(hi1));
      mma16816(oacc[half * 4 + 3], pa, fp8x2_to_h2(hi0 >> 16), fp8x2_to_h2(hi1 >> 16));
    }
  }
  if (xw) {  // new keys 2c, 2c + 1 (cols 8.. lie past the block: P = 0, V = 0)
    float p[4];
#pragma unroll
    for (int e = 0; e < 4; e++) p[e] = ex2(fmaf(sx[e], scale, -(e < 2 ? ms0 : ms1)));
    l0 += p[0] + p[1];
    l1 += p[2] + p[3];
    const uint32_t pa[4] = {pack_h2(p[0], p[1]), pack_h2(p[2], p[3]), 0u, 0u};
#pragma unroll
    for (int half = 0; half < 2; half++) {
      const uint32_t x0 = half ? vx[0].y : vx[0].x, x1 = half ? vx[1].y : vx[1].x;
      const uint32_t lo0 = __byte_perm(x0, x1, 0x5140), hi0 = __byte_perm(x0, x1, 0x7362);
      mma16816(oacc[half * 4 + 0], pa, fp8x2_to_h2(lo0), 0u);
      mma16816(oacc[half * 4 + 1], pa, fp8x2_to_h2(lo0 >> 16), 0u);
      mma16816(oacc[half * 4 + 2], pa, fp8x2_to_h2(hi0), 0u);
      mma16816(oacc[half * 4 + 3], pa, fp8x2_to_h2(hi0 >> 16), 0u);
    }
  }
#pragma unroll
  for (int o = 1; o <= 2; o <<= 1) {
    l0 += __shfl_xor_sync(0xffffffff, l0, o);
    l1 += __shfl_xor_sync(0xffffffff, l1, o);
  }
#pragma unroll
  for (int j = 0; j < 8; j++) {
    part_o[warp][g][16 * c + j] = oacc[j][0];
    part_o[warp][g][16 * c + 8 + j] = oacc[j][1];
    part_o[warp][g + 8][16 * c + j] = oacc[j][2];
    part_o[warp][g + 8][16 * c + 8 + j] = oacc[j][3];
  }
  if (c == 0) {
    part_m[warp][g] = m0; part_m[warp][g + 8] = m1;
    part_l[warp][g] = l0; part_l[warp][g + 8] = l1;
  }
  __syncthreads();
  // Merge the warps' partials per row; push to the row's finishing rank.
  for (int idx = tid; idx < 16 * 16; idx += NW * 32) {
    const int r = idx >> 4, d0 = (idx & 15) * 4;
    float M = -INFINITY;
#pragma unroll
    for (int w = 0; w < NW; w++) M = fmaxf(M, part_m[w][r]);
    const float Ms = M == -INFINITY ? 0.f : M;
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
    float l = 0.f;
#pragma unroll
    for (int w = 0; w < NW; w++) {
      const float f = ex2(part_m[w][r] - Ms);
      const float4 v = *reinterpret_cast<const float4*>(&part_o[w][r][d0]);
      o.x += f * v.x; o.y += f * v.y; o.z += f * v.z; o.w += f * v.w;
      l += f * part_l[w][r];
    }
    const uint32_t dst = mapa(smem_u32(&recv[rank][r % RPR][0]), r / RPR);
    const uint32_t bar = mapa(smem_u32(&mbar), r / RPR);
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                 :: "r"(dst + d0 * 4), "f"(o.x), "f"(o.y), "f"(o.z), "f"(o.w), "r"(bar) : "memory");
    if (d0 == 0)
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
                   :: "r"(dst + D * 4), "f"(M), "f"(l), "r"(bar) : "memory");
  }
  // Wait for all rows, live or not: the CTA must outlive its peers' writes.
  if (warp >= RPR) return;
  asm volatile(
      "{\n.reg .pred p;\nWAIT_%=:\n"
      "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
      "@!p bra WAIT_%=;\n}\n" :: "r"(smem_u32(&mbar)) : "memory");
  if (!mlive) return;
  // Merge ranks, normalize, RMSNorm x sigmoid(gate).
  float mi[CL], M = -INFINITY;
#pragma unroll
  for (int q = 0; q < CL; q++) { mi[q] = recv[q][warp][D]; M = fmaxf(M, mi[q]); }
  float o0 = 0.f, o1 = 0.f, lsum = 0.f;
#pragma unroll
  for (int q = 0; q < CL; q++) {
    const float f = mi[q] == -INFINITY ? 0.f : ex2(mi[q] - M);
    const float2 v = *reinterpret_cast<const float2*>(&recv[q][warp][2 * lane]);
    o0 += f * v.x; o1 += f * v.y; lsum += f * recv[q][warp][D + 1];
  }
  const float inv = __fdividef(v_scale, lsum);
  o0 *= inv; o1 *= inv;
  bf16r2(o0, o1);  // FA3's BF16 output, which stock's rms_norm_gate reads
  float ss = o0 * o0 + o1 * o1;
#pragma unroll
  for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
  const float rn = rsqrtf(ss / D + EPS);
  const float g0 = __fdividef(1.f, 1.f + __expf(-__bfloat162float(gate.x)));
  const float g1 = __fdividef(1.f, 1.f + __expf(-__bfloat162float(gate.y)));
  *reinterpret_cast<__nv_bfloat162*>(out + mt * hq * D + (h * GROUP + mr % 8) * D + 2 * lane) =
      __floats2bfloat162_rn(o0 * rn * g0, o1 * rn * g1);
}

template <int NW, int MAXST, int CL, bool SP>
void launch(dim3 grid, const torch::Tensor& qkv, const torch::Tensor& positions,
            const torch::Tensor& cache_loc, const torch::Tensor& page_table, const torch::Tensor& k_cache,
            const torch::Tensor& v_cache, const torch::Tensor& k_scale, const torch::Tensor& v_scale,
            const torch::Tensor& cos_sin, torch::Tensor& out, int L, int hq, int hkv, int page, int window,
            float qk_factor, float sm_scale, int use_rope) {
  auto kfn = sliding_verify_kernel<NW, MAXST, CL, SP>;
  if constexpr (SP) {  // the split path serves; the unsplit one keeps runtime shapes only
    if (L == 8 && hq == 16 && hkv == 2) kfn = sliding_verify_kernel<NW, MAXST, CL, SP, true>;
  }
  if (CL > 8)  // non-portable size
    C10_CUDA_CHECK(cudaFuncSetAttribute(kfn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
  launch_pdl(kfn, grid, dim3(NW * 32), 0, CL, (const __nv_bfloat16*)qkv.data_ptr(),
             positions.data_ptr<int64_t>(), cache_loc.data_ptr<int64_t>(), page_table.data_ptr<int>(),
             (uint8_t*)k_cache.data_ptr(), (uint8_t*)v_cache.data_ptr(), k_scale.data_ptr<float>(),
             v_scale.data_ptr<float>(), cos_sin.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr(), L, hq, hkv, page,
             (int)page_table.stride(0), window, qk_factor, sm_scale, use_rope);
}
}  // namespace muse_sliding_verify

// qkv [B * L, (2 Hq + 2 Hkv) * 64] -> RMSNorm(attention) * sigmoid(gate), [B, L, Hq * 64] BF16; writes the new rows.
torch::Tensor sliding_verify(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc,
                             torch::Tensor page_table, torch::Tensor k_cache, torch::Tensor v_cache,
                             torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor cos_sin, int64_t B,
                             int64_t L, int64_t hq, int64_t hkv, int64_t page, int64_t window, double qk_factor,
                             double sm_scale, int64_t use_rope, int64_t split) {
  using namespace muse_sliding_verify;
  TORCH_CHECK(L >= 1 && L <= MAX_L && hq == GROUP * hkv && window >= 1, "sliding_verify: unsupported shape");
  TORCH_CHECK(page_table.stride(1) == 1, "sliding_verify: page_table rows must be contiguous");
  auto out = torch::empty({B, L, hq * D}, qkv.options());
  const int tiles = (L + TILE_TOK - 1) / TILE_TOK;
  const int steps = (window + L - 1 + STEP - 1) / STEP;
  static const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  // The post-load chain is per warp, so more ranks help: 16 x 5 x 2 while the grid is one CTA per SM, else 8 x 4 x 5
  // (fewer partials to merge; 1.05-1.09x over 8 x 6 x 3 at batch 2-4 once inner steps skip the mask).
  const dim3 grid16(16, tiles, B * hkv), grid8(8, tiles, B * hkv);
  const bool c16 = 16 * tiles * B * hkv <= sms, sp = split && window <= 8 * 4 * 4 * STEP + 1;  // split: 128 past steps
#define SV_ARGS qkv, positions, cache_loc, page_table, k_cache, v_cache, k_scale, v_scale, cos_sin, out, L, hq, hkv, \
    page, window, qk_factor, sm_scale, use_rope
  if (sp) {
    if (c16) launch<4, 2, 16, true>(grid16, SV_ARGS);
    else launch<4, 4, 8, true>(grid8, SV_ARGS);
  } else if (c16 && steps <= 16 * 5 * 2) {
    launch<5, 2, 16, false>(grid16, SV_ARGS);
  } else {
    TORCH_CHECK(steps <= 8 * 4 * 5, "sliding_verify: window too long");
    launch<4, 5, 8, false>(grid8, SV_ARGS);
  }
#undef SV_ARGS
  return out;
}
"""


# sliding_verify_wg: mid-batch sliding-window verify (q_len 8), one cluster per request; CTA r holds S sub-chunks of
# 136 keys (the last rank has the 8 new keys). FP8 keys, FP16 MN-major values, wgmma QK and P V with online softmax;
# partials go by cp.async.bulk to the finishing rank. S = 1 (16-CTA) while one wave fits, S = 2 (8-CTA) up to 30 on
# H200, else attn_verify.
# The split-softmax merge is FlashAttention's split-KV combine (FlashAttention, BSD-3-Clause, Tri Dao); wgmma
# operand layouts follow the PTX ISA and CUTLASS's GMMA descriptors (BSD-3-Clause, NVIDIA).
def _svw_wgmma_src():
    def regs(n, base=0):
        return ", ".join(f"%{i + base}" for i in range(n))

    def outs(n):
        return ", ".join(f'"+f"(d[{i}])' for i in range(n))
    return f"""
// S (+)= Q K^T in E4M3; operands K-major SW128 smem.
__device__ __forceinline__ void wgmma_qk(float* d, uint64_t da, uint64_t db, int scale_d) {{
  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %70, 0;\\n"
    "wgmma.mma_async.sync.aligned.m64n136k32.f32.e4m3.e4m3 {{{regs(68)}}}, %68, %69, p, 1, 1;\\n}}\\n"
    : {outs(68)} : "l"(da), "l"(db), "r"(scale_d));
}}
// O (+)= P V: P FP16 in registers, V MN-major SW128 smem.
__device__ __forceinline__ void wgmma_pv(float* d, const uint32_t* a, uint64_t db, int scale_d) {{
  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %37, 0;\\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {{{regs(32)}}}, {{%32, %33, %34, %35}}, %36, p, 1, 1, 1;\\n}}\\n"
    : {outs(32)} : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale_d));
}}
// l (+)= P 1: row sums of P.
__device__ __forceinline__ void wgmma_ones(float* d, const uint32_t* a, uint64_t db, int scale_d) {{
  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %9, 0;\\n"
    "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {{%0, %1, %2, %3}}, {{%4, %5, %6, %7}}, %8, p, 1, 1, 0;\\n}}\\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale_d));
}}
"""


_SLIDING_VERIFY_WG_SRC = _CUDA_COMMON + r"""
namespace muse_svw {
constexpr int D = 64;
constexpr int GROUP = 8;  // query heads per KV head
constexpr int L = 8;  // verify block tokens
constexpr int HKV = 2, HQ = HKV * GROUP;
constexpr int ROW = (2 * HQ + 2 * HKV) * D;  // qkv row: q | k | v | gate
constexpr int ROWS = L * GROUP;  // token * 8 + query head
constexpr int NS = 136;  // keys per sub-chunk; 16 x 136 >= 2048 + 7
constexpr int NP = 144;  // NS padded to 16-key PV steps
constexpr int PS = 72;  // partial row: o[64], m, l, pad
constexpr int NTHR = 256;
constexpr int KB = NS * 128;
constexpr int VS_BYTES = NP * 128; // one head's FP16 values; later partials
// smem: K, Q E4M3 SW128; V FP16 SW128 MN-major; VR raw E4M3 values of sub-chunks 1..; RECV FP32 partials.
template <int S> struct Layout {
  static constexpr int C = 16 / S, RPR = ROWS / C;
  static constexpr int K = 0;
  static constexpr int Q = K + S * KB;
  static constexpr int V = Q + 8192;
  static constexpr int VR = V + 2 * VS_BYTES;
  static constexpr int VR_END = VR + (S - 1) * KB;
  static constexpr int SLAB = RPR * PS * 4;
  static constexpr int RECV_BYTES = C * HKV * SLAB;
  static constexpr int RECV = (S * KB + 8192 >= RECV_BYTES) ? 0 : VR_END;  // overlays K and Q if it fits
  static constexpr int BAR = (RECV == 0 ? VR_END : RECV + RECV_BYTES);
  static constexpr int ONES = BAR + 64;
  static constexpr int PTE = ONES + 256;
  static constexpr int BYTES = PTE + 4 * S * NS + 1024;
};
constexpr float LOG2E = 1.4426950408889634f;
constexpr float EPS = 1e-5f;
__device__ __forceinline__ uint32_t ex2_h2(uint32_t x) { uint32_t r; asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(x)); return r; }
__device__ __forceinline__ uint32_t pack_h2_cvt(float lo, float hi) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ uint32_t e4m3x2_h2(uint32_t x) {  // low 16 bits -> half2, exact
  uint32_t r; asm("{\n.reg .b16 lo;\nmov.b32 {lo, _}, %1;\ncvt.rn.f16x2.e4m3x2 %0, lo;\n}" : "=r"(r) : "r"(x)); return r;
}
__device__ __forceinline__ void sts128(uint32_t a, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void widen16(uint4 x, uint4& lo, uint4& hi) {
  lo = make_uint4(e4m3x2_h2(x.x), e4m3x2_h2(x.x >> 16), e4m3x2_h2(x.y), e4m3x2_h2(x.y >> 16));
  hi = make_uint4(e4m3x2_h2(x.z), e4m3x2_h2(x.z >> 16), e4m3x2_h2(x.w), e4m3x2_h2(x.w >> 16));
}
// 16 dims of a head row (4 lanes per row) and their RoPE cos | sin.
struct Row { uint4 a, b; };
// cvt.rn.bf16x2 with a zero low half: the result is the rounded float (no unpack)
__device__ __forceinline__ float bf16r_z(float x) {
  uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(x), "f"(0.f)); return __uint_as_float(r);
}
__device__ __forceinline__ void bf16r2_z(float& a, float& b) { a = bf16r_z(a); b = bf16r_z(b); }
struct Rope { float4 c0, c1, s0, s1; };
__device__ __forceinline__ void load_cs(Rope& r, const float* cs, int d0) {
  if (!cs) return;
  r.c0 = *reinterpret_cast<const float4*>(cs + d0 / 2); r.c1 = *reinterpret_cast<const float4*>(cs + d0 / 2 + 4);
  r.s0 = *reinterpret_cast<const float4*>(cs + D / 2 + d0 / 2); r.s1 = *reinterpret_cast<const float4*>(cs + D / 2 + d0 / 2 + 4);
}
__device__ __forceinline__ void load_x(Row& r, const __nv_bfloat16* src) {
  r.a = *reinterpret_cast<const uint4*>(src); r.b = *reinterpret_cast<const uint4*>(src + 8);
}
// RMSNorm (+ RoPE) rounded as stock: normed and rotated pairs to BF16 (stock's FusedQKNorm: no contracted squares,
// one FMA per rotated value); KEY: then divided by the cache scale, BF16 (stock's set_kv_buffer).
template <bool KEY>
__device__ __forceinline__ void norm_rope16(const Row& in, const Rope& cs, int rope, float scale, float* y) {
  const __nv_bfloat16* pa = reinterpret_cast<const __nv_bfloat16*>(&in.a);
  const __nv_bfloat16* pb = reinterpret_cast<const __nv_bfloat16*>(&in.b);
  float ss = 0.f;
#pragma unroll
  for (int e = 0; e < 8; e++) { y[e] = __bfloat162float(pa[e]); y[8 + e] = __bfloat162float(pb[e]); }
#pragma unroll
  for (int e = 0; e < 16; e++) ss += __fmul_rn(y[e], y[e]);
  ss += __shfl_xor_sync(0xffffffff, ss, 1);
  ss += __shfl_xor_sync(0xffffffff, ss, 2);
  const float r = rsqrtf(ss / D + EPS);
#pragma unroll
  for (int e = 0; e < 8; e++) { y[2 * e] *= r; y[2 * e + 1] *= r; bf16r2_z(y[2 * e], y[2 * e + 1]); }
  if (rope) {
    const float cv[8] = {cs.c0.x, cs.c0.y, cs.c0.z, cs.c0.w, cs.c1.x, cs.c1.y, cs.c1.z, cs.c1.w};
    const float sv[8] = {cs.s0.x, cs.s0.y, cs.s0.z, cs.s0.w, cs.s1.x, cs.s1.y, cs.s1.z, cs.s1.w};
#pragma unroll
    for (int e = 0; e < 8; e++) rope_pair_stock(y[2 * e], y[2 * e + 1], cv[e], sv[e]);
  }
  if (KEY && scale != 1.f) {
#pragma unroll
    for (int e = 0; e < 8; e++) {
      y[2 * e] = __fdiv_rn(y[2 * e], scale);
      y[2 * e + 1] = __fdiv_rn(y[2 * e + 1], scale);
      bf16r2_z(y[2 * e], y[2 * e + 1]);
    }
  }
}
WGMMA_FNS
// One output row: rank x's partial (o[64], m, l) at y0 + x * XS; the split-softmax merge, then RMSNorm x sigmoid(gate).
template <int C, int XS>
__device__ __forceinline__ void merge_row(const float* y0, float v_scale, __nv_bfloat162 gate, int lane,
                                          __nv_bfloat16* dst) {
  float mi[C], M = -INFINITY;
#pragma unroll
  for (int x = 0; x < C; x++) { mi[x] = y0[x * XS + D]; M = fmaxf(M, mi[x]); }
  float o0 = 0.f, o1 = 0.f, lsum = 0.f;
#pragma unroll
  for (int x = 0; x < C; x++) {
    const float f = mi[x] == -INFINITY ? 0.f : ex2(mi[x] - M);
    const float* y = y0 + x * XS;
    const float2 v = *reinterpret_cast<const float2*>(y + 2 * lane);
    o0 += f * v.x; o1 += f * v.y; lsum += f * y[D + 1];
  }
  const float inv = __fdividef(v_scale, lsum);
  o0 *= inv; o1 *= inv;
  bf16r2_z(o0, o1);  // FA3's BF16 output, which stock's rms_norm_gate reads
  float ss = o0 * o0 + o1 * o1;
#pragma unroll
  for (int x = 16; x; x >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, x);
  const float rn = rsqrtf(ss / D + EPS);
  const float g0 = __fdividef(1.f, 1.f + __expf(-__bfloat162float(gate.x)));
  const float g1 = __fdividef(1.f, 1.f + __expf(-__bfloat162float(gate.y)));
  *reinterpret_cast<__nv_bfloat162*>(dst + 2 * lane) = __floats2bfloat162_rn(o0 * rn * g0, o1 * rn * g1);
}
// sliding_verify_wg: 8-token sliding verify above SLIDING_VERIFY_MAX_BATCH up to one wave of clusters (any page size).
// q and the new K/V rows rounded as stock (q E4M3 as FA3 takes it); E4M3 wgmma QK^T, FP16 PV (values widened exactly),
// FP32 softmax; partials to the finishing rank by cp.async.bulk. Out: FA3's BF16, then RMSNorm x sigmoid(gate).
// Grid (C, B), cluster C = 16 / S; warpgroup h: KV head h. Each CTA: S sub-chunks; the last rank ends at the new keys.
// NC: no cluster, one CTA per SM (no spill); the partials go to `out`, FP32 [B][C][HKV][64][PS], for svw_merge.
// CPG / CWN / CRP > 0: page size, window, RoPE as compile-time constants (NC's page-1 sliding layer); 0 = runtime.
template <int S, bool NC = false, int CPG = 0, int CWN = 0, int CRP = 0>
__global__ void __launch_bounds__(NTHR, NC ? 1 : 2)
svw_kernel(const __nv_bfloat16* qkv, const int64_t* __restrict__ positions,
           const int64_t* __restrict__ cache_loc, const int* __restrict__ page_table, int pt_stride,
           uint8_t* k_cache, uint8_t* v_cache, const float* __restrict__ k_scale_p,
           const float* __restrict__ v_scale_p, const float* __restrict__ cos_sin,
           __nv_bfloat16* __restrict__ out, int page, int window, float qk_factor, float sm_scale, int use_rope) {
  if (CPG) page = CPG;
  if (CWN) window = CWN;
  if (CRP) use_rope = 1;
  using LY = Layout<S>;
  constexpr int C = LY::C, RPR = LY::RPR, NI = (S * NS + 31) / 32;
  extern __shared__ uint8_t smem_raw[];
  const uint32_t sraw = smem_u32(smem_raw);
  const uint32_t sbase = (sraw + 1023) & ~1023u;
  uint8_t* sg = smem_raw + (sbase - sraw);
  const uint32_t bar = sbase + LY::BAR;
  const int rank = blockIdx.x, b = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int h = warp >> 2;
  if (!NC && tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(LY::RECV_BYTES) : "memory");
  }
  if (tid < 64) reinterpret_cast<uint32_t*>(sg + LY::ONES)[tid] = 0x3C003C00u;
  // Row i is key base + i; keys before kfirst are outside every query's window.
  const int p0 = (int)positions[(size_t)b * L];
  const int end = p0 + L;
  const int kfirst = max(0, p0 - window + 1);
  const int base = end - (C - rank) * S * NS;
  const float k_scale = *k_scale_p, v_scale = *v_scale_p;
  // Thread t: 16-byte chunk t % 8 of rows t / 8 + 32 i; sub-chunk 0's values to registers, the rest by cp.async.
  const int ch = tid & 7;
  // Page-table entries first (cp.async holds no registers across the wait).
  int* prow = reinterpret_cast<int*>(sg + LY::PTE);
  {
    const int* pt = page_table + (size_t)b * pt_stride;
    for (int r = tid; r < S * NS; r += NTHR) {
      const int key = base + r;
      if (key >= kfirst && key < p0)
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(sbase + LY::PTE + 4 * r), "l"(pt + key / page) : "memory");
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();
  }
  auto cache_row = [&](int r) {
    const int key = base + r;
    return r < S * NS && key >= kfirst && key < p0 ? prow[r] * page + key % page : -1;
  };
  uint4 vr[5];
#pragma unroll
  for (int i = 0; i < NI; i++) {
    const int r = (tid >> 3) + 32 * i;
    const int crow = cache_row(r);
    if (crow >= 0) {
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sbase + LY::K + swz(r, ch)),
                   "l"(k_cache + (int64_t)crow * 128 + ch * 16) : "memory");
      if (S > 1 && r >= NS)
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sbase + LY::VR + swz(r - NS, ch)),
                     "l"(v_cache + (int64_t)crow * 128 + ch * 16) : "memory");
    } else if (S > 1 && r >= NS && r < S * NS && !(rank == C - 1 && r >= p0 - base)) {
      // Zero values outside the window (E4M3 garbage may widen to NaN; 0 x NaN = NaN).
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;" :: "r"(sbase + LY::VR + swz(r - NS, ch)),
                   "l"(v_cache) : "memory");
    }
    if (i < 5) vr[i] = crow >= 0 && r < NS ? __ldg(reinterpret_cast<const uint4*>(v_cache + (int64_t)crow * 128 + ch * 16))
                                            : make_uint4(0, 0, 0, 0);
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
  int64_t crow_new = 0;  // new rows' slots
  if (rank == C - 1 && ((tid >> 2) & 7) < HKV) crow_new = cache_loc[b * L + (tid >> 5)];
  // Only cache and metadata above; the projection output only after the PDL wait.
  pdl_wait();
  pdl_trigger();
  const int r_new = p0 - base;
  // Thread t: token t / 32, dims 16 (t % 4).., query head (t / 4) % 8; on the last rank, (t / 4) % 8 < 2 also
  // takes that KV head's new key and value.
  const int qj = tid >> 5, qpart = tid & 3, qh = (tid >> 2) & 7;
  const bool kv_thread = rank == C - 1 && qh < HKV;
  Row qx[2], kx = {make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0)};
  Rope cs;
  uint4 va = make_uint4(0, 0, 0, 0), vb = va;
  load_cs(cs, use_rope ? cos_sin + (size_t)(p0 + qj) * D : nullptr, qpart * 16);
  const __nv_bfloat16* qrow = qkv + (size_t)(b * L + qj) * ROW;
#pragma unroll
  for (int it = 0; it < 2; it++) load_x(qx[it], qrow + (it * GROUP + qh) * D + qpart * 16);
  if (kv_thread) {
    const __nv_bfloat16* src = qrow + HQ * D + qh * D + qpart * 16;
    load_x(kx, src);
    va = *reinterpret_cast<const uint4*>(src + HKV * D);
    vb = *reinterpret_cast<const uint4*>(src + HKV * D + 8);
  }
  // Queries rounded as stock, then E4M3 (as FA3 takes them); row token * 8 + head % 8, bytes 64 * (head / 8).
#pragma unroll
  for (int it = 0; it < 2; it++) {
    float y[16];
    norm_rope16<false>(qx[it], cs, use_rope, 1.f, y);
    sts128(sbase + LY::Q + swz(qj * GROUP + qh, it * 4 + qpart),
           make_uint4(pack_e4m3(y[0], y[1], y[2], y[3]), pack_e4m3(y[4], y[5], y[6], y[7]),
                      pack_e4m3(y[8], y[9], y[10], y[11]), pack_e4m3(y[12], y[13], y[14], y[15])));
  }
  // New keys and values to E4M3 over the cache scales. All threads compute (the norm's shuffles need whole warps).
  float ky[16];
  if (S == 1 || rank == C - 1) norm_rope16<true>(kx, cs, use_rope, k_scale, ky);
  if (kv_thread) {
    const int part = qpart, kh = qh, j = qj;
    const float* y = ky;
    const uint4 kw = make_uint4(pack_e4m3(y[0], y[1], y[2], y[3]), pack_e4m3(y[4], y[5], y[6], y[7]),
                                pack_e4m3(y[8], y[9], y[10], y[11]), pack_e4m3(y[12], y[13], y[14], y[15]));
    const __nv_bfloat16* pa = reinterpret_cast<const __nv_bfloat16*>(&va);
    const __nv_bfloat16* pb = reinterpret_cast<const __nv_bfloat16*>(&vb);
    float v[16];  // stock's set_kv_buffer: BF16 values divided by the cache scale, BF16 (a unit scale: as is)
#pragma unroll
    for (int e = 0; e < 8; e++) { v[e] = __bfloat162float(pa[e]); v[8 + e] = __bfloat162float(pb[e]); }
    if (v_scale != 1.f) {
#pragma unroll
      for (int e = 0; e < 16; e++) v[e] = bf16r_z(__fdiv_rn(v[e], v_scale));
    }
    const uint4 vw = make_uint4(pack_e4m3(v[0], v[1], v[2], v[3]), pack_e4m3(v[4], v[5], v[6], v[7]),
                                pack_e4m3(v[8], v[9], v[10], v[11]), pack_e4m3(v[12], v[13], v[14], v[15]));
    const int row = r_new + j;
    sts128(sbase + LY::K + swz(row, kh * 4 + part), kw);
    if (S == 1) {
      uint4 lo, hi;
      widen16(vw, lo, hi);
      sts128(sbase + LY::V + kh * VS_BYTES + swz(row, 2 * part), lo);
      sts128(sbase + LY::V + kh * VS_BYTES + swz(row, 2 * part + 1), hi);
    } else {
      sts128(sbase + LY::VR + swz(row - NS, kh * 4 + part), vw);
    }
    *reinterpret_cast<uint4*>(k_cache + crow_new * 128 + kh * D + part * 16) = kw;
    *reinterpret_cast<uint4*>(v_cache + crow_new * 128 + kh * D + part * 16) = vw;
  }
  asm volatile("cp.async.wait_all;" ::: "memory");
  fence_async_smem();
  __syncthreads();
  const int wq = warp & 3, g = lane >> 2, c4 = lane & 3;
  const int r0 = 16 * wq + g;  // rows r0, r0 + 8: tokens 2 wq, 2 wq + 1
  const int qp0 = p0 + 2 * wq;
  const float scale = sm_scale * qk_factor * k_scale * LOG2E;
  const uint32_t vt = sbase + LY::V + h * VS_BYTES;
  const uint64_t dq = desc_sw128(sbase + LY::Q + h * 64), d1 = desc_plain(sbase + LY::ONES);
  float s[68], o[32], la[4];
  float m0 = -INFINITY, m1 = -INFINITY;
  auto issue_qk = [&](int c) {
    const uint64_t dk = desc_sw128(sbase + LY::K + c * NS * 128 + h * 64);
    undef_f<68>(s);
    wg_fence();
    wgmma_qk(s, dq, dk, 0);
    wgmma_qk(s, dq + 2, dk + 2, 1);
    wg_commit();
  };
  issue_qk(0);
  // Sub-chunk 0's values; rows past the keys and the pad are zero.
#pragma unroll
  for (int i = 0; i < 5; i++) {
    const int r = (tid >> 3) + 32 * i;
    const bool newrow = S == 1 && r >= r_new && r < r_new + L && rank == C - 1;
    if (r < NP && !newrow) {
      uint4 lo, hi;
      widen16(r < NS ? vr[i] : make_uint4(0, 0, 0, 0), lo, hi);
      const uint32_t v0 = sbase + LY::V + (ch >> 2) * VS_BYTES;
      sts128(v0 + swz(r, 2 * (ch & 3)), lo);
      sts128(v0 + swz(r, 2 * (ch & 3) + 1), hi);
    }
  }
  fence_async_smem();
  __syncthreads();
#pragma unroll
  for (int c = 0; c < S; c++) {
    if (c > 0) {
      // Sub-chunk c's raw values to FP16 (PV c - 1 is done with the tile).
#pragma unroll
      for (int i = 0; i < (NS * 4 + 127) / 128; i++) {
        const int u = (tid & 127) + 128 * i, r = u >> 2, part = u & 3;
        if (r < NS) {
          const uint4 x = *reinterpret_cast<const uint4*>(sg + LY::VR + (c - 1) * NS * 128 + swz(r, h * 4 + part));
          uint4 lo, hi;
          widen16(x, lo, hi);
          sts128(vt + swz(r, 2 * part), lo);
          sts128(vt + swz(r, 2 * part + 1), hi);
        }
      }
      fence_async_smem();
      asm volatile("bar.sync %0, 128;" :: "r"(1 + h) : "memory");
    }
    wg_wait<0>();
    fence_f<68>(s);
    if (!NC && c == S - 1) asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");  // done with K and Q
    const int lo = base + c * NS;
    if (lo < kfirst || lo + NS > p0 + 1 || lo <= p0 + L - 1 - window) {
#pragma unroll
      for (int j = 0; j < 17; j++)
#pragma unroll
        for (int e = 0; e < 4; e++) {
          const int key = lo + 8 * j + 2 * c4 + (e & 1), qp = qp0 + (e >> 1);
          if (!(key >= kfirst && key <= qp && key > qp - window)) s[4 * j + e] = -INFINITY;
        }
    }
    float x0 = -INFINITY, x1 = -INFINITY;
#pragma unroll
    for (int j = 0; j < 17; j++) {
      x0 = fmaxf(x0, fmaxf(s[4 * j], s[4 * j + 1]));
      x1 = fmaxf(x1, fmaxf(s[4 * j + 2], s[4 * j + 3]));
    }
    x0 = fmaxf(x0, __shfl_xor_sync(0xffffffff, x0, 1));
    x0 = fmaxf(x0, __shfl_xor_sync(0xffffffff, x0, 2));
    x1 = fmaxf(x1, __shfl_xor_sync(0xffffffff, x1, 1));
    x1 = fmaxf(x1, __shfl_xor_sync(0xffffffff, x1, 2));
    const float n0 = fmaxf(m0, x0 * scale), n1 = fmaxf(m1, x1 * scale);
    const float ms0 = n0 == -INFINITY ? 0.f : n0, ms1 = n1 == -INFINITY ? 0.f : n1;
    if (c > 0) {
      const float a0 = ex2(m0 - ms0), a1 = ex2(m1 - ms1);
#pragma unroll
      for (int j = 0; j < 8; j++) { o[4 * j] *= a0; o[4 * j + 1] *= a0; o[4 * j + 2] *= a1; o[4 * j + 3] *= a1; }
      la[0] *= a0; la[1] *= a0; la[2] *= a1; la[3] *= a1;
    }
    m0 = n0; m1 = n1;
    uint32_t pa[9][4];
#pragma unroll
    for (int kk = 0; kk < 9; kk++)
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const int idx = 8 * kk + 2 * q;
        const float m = (q & 1) ? ms1 : ms0;
                pa[kk][q] = idx < 68 ? ex2_h2(pack_h2_cvt(fmaf(s[idx], scale, -m), fmaf(s[idx + 1], scale, -m))) : 0u;
      }
    if (c == 0) { undef_f<32>(o); undef_f<4>(la); }
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 9; kk++) wgmma_pv(o, pa[kk], desc_sw128(vt + kk * 2048), c > 0 || kk > 0);
#pragma unroll
    for (int kk = 0; kk < 9; kk++) wgmma_ones(la, pa[kk], d1, c > 0 || kk > 0);
    wg_commit();
    wg_wait<0>();  // P's registers are read until PV completes
    fence_f<32>(o);
    fence_f<4>(la);
    if (c + 1 < S) issue_qk(c + 1);
  }
  const float l0 = la[0], l1 = la[2];
  // Stage partials (o, m, l) in the spent value tile; push rank d's RPR rows to it.
  float* stg = reinterpret_cast<float*>(sg + LY::V + h * VS_BYTES);
#pragma unroll
  for (int j = 0; j < 8; j++) {
    *reinterpret_cast<float2*>(stg + r0 * PS + 8 * j + 2 * c4) = make_float2(o[4 * j], o[4 * j + 1]);
    *reinterpret_cast<float2*>(stg + (r0 + 8) * PS + 8 * j + 2 * c4) = make_float2(o[4 * j + 2], o[4 * j + 3]);
  }
  if (c4 == 0) {
    *reinterpret_cast<float2*>(stg + r0 * PS + D) = make_float2(m0, l0);
    *reinterpret_cast<float2*>(stg + (r0 + 8) * PS + D) = make_float2(m1, l1);
  }
  fence_async_smem();
  asm volatile("bar.sync %0, 128;" :: "r"(1 + h) : "memory");
  if constexpr (NC) {
    if ((tid & 127) == 0) {
      asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                   :: "l"(reinterpret_cast<float*>(out) + ((size_t)(b * C + rank) * HKV + h) * 64 * PS),
                   "r"(sbase + LY::V + h * VS_BYTES), "r"(64 * PS * 4) : "memory");
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    }
    return;
  }
  // Gate logits, loaded late: held from the prologue they spill.
  constexpr int FR = 2 * RPR / 8;
  __nv_bfloat162 gate[FR];
#pragma unroll
  for (int k = 0; k < FR; k++) {
    const int q = warp + 8 * k, fh = q / RPR, frow = rank * RPR + q % RPR;
    gate[k] = *reinterpret_cast<const __nv_bfloat162*>(qkv + (size_t)(b * L + frow / GROUP) * ROW + (HQ + 2 * HKV) * D +
                                                       (fh * GROUP + frow % GROUP) * D + 2 * lane);
  }
  // All ranks' mbarriers are initialized and their K and Q free (the receive buffer may overlay them).
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  if ((tid & 127) < C) {
    const int d = tid & 127;
    const uint32_t src = sbase + LY::V + h * VS_BYTES + d * LY::SLAB;
    const uint32_t dst = mapa(sbase + LY::RECV + (rank * HKV + h) * LY::SLAB, d);
    asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(dst), "r"(src), "r"(LY::SLAB), "r"(mapa(bar, d)) : "memory");
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
  }
  // Wait for all rows (so the CTA outlives peers' pushes), then merge, RMSNorm x sigmoid(gate).
  asm volatile("{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
               "@!p bra WAIT_%=;\n}" :: "r"(bar) : "memory");
#pragma unroll
  for (int k = 0; k < FR; k++) {
    const int q = warp + 8 * k, fh = q / RPR, rr = q % RPR, frow = rank * RPR + rr;
    merge_row<C, HKV * RPR * PS>(reinterpret_cast<const float*>(sg + LY::RECV) + (fh * RPR + rr) * PS, v_scale, gate[k],
                                 lane, out + (size_t)(b * L + frow / GROUP) * HQ * D + (fh * GROUP + frow % GROUP) * D);
  }
}
// NC's combine, a warp per output row (request b, token j, query head hq): the cluster merge's order and rounding.
__global__ void __launch_bounds__(256) svw_merge(const float* __restrict__ part, const __nv_bfloat16* __restrict__ qkv,
                                                 const float* __restrict__ v_scale_p, __nv_bfloat16* __restrict__ out) {
  constexpr int C = Layout<2>::C;
  const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  const int b = row >> 7, j = (row >> 4) & 7, hq = row & 15;
  const __nv_bfloat162 gt = *reinterpret_cast<const __nv_bfloat162*>(qkv + (size_t)(b * L + j) * ROW + (HQ + 2 * HKV) * D +
                                                                      hq * D + 2 * lane);
  const float v_scale = *v_scale_p;
  pdl_wait();
  pdl_trigger();
  merge_row<C, HKV * 64 * PS>(part + ((size_t)b * C * HKV + hq / GROUP) * 64 * PS + (j * GROUP + hq % GROUP) * PS, v_scale,
                              gt, lane, out + (size_t)(b * L + j) * HQ * D + hq * D);
}
}  // namespace muse_svw
template <int S, bool NC = false, int CPG = 0, int CWN = 0, int CRP = 0>
static void set_attrs() {
  using namespace muse_svw;
  static bool done = false;
  if (done) return;
  C10_CUDA_CHECK(cudaFuncSetAttribute(svw_kernel<S, NC, CPG, CWN, CRP>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      Layout<S>::BYTES));
  if (!NC) C10_CUDA_CHECK(cudaFuncSetAttribute(svw_kernel<S>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
  done = true;
}

// Largest one-wave batch (ONE: with one CTA per SM).
template <int S, bool ONE = false>
static int max_batch() {
  using namespace muse_svw;
  static int n = -1;
  if (n >= 0) return n;
  set_attrs<S>();
  int bytes = Layout<S>::BYTES, dev = 0;
  if (ONE) {
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&bytes, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
    bytes = bytes / 2 + 1024;  // too much for two CTAs per SM
    C10_CUDA_CHECK(cudaFuncSetAttribute(svw_kernel<S>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(Layout<S>::C, 64);
  cfg.blockDim = dim3(NTHR);
  cfg.dynamicSmemBytes = bytes;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = Layout<S>::C;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveClusters(&n, svw_kernel<S>, &cfg));
  if (ONE) C10_CUDA_CHECK(cudaFuncSetAttribute(svw_kernel<S>, cudaFuncAttributeMaxDynamicSharedMemorySize, Layout<S>::BYTES));
  return n;
}

// The NC band: B above the 8-CTA clusters that land one CTA per SM, up to SMs / 8 (B = 16 on an H200, where 15 fit).
static bool use_nc(int64_t B) {
  static int hi = -1;
  if (hi < 0) {
    int dev = 0;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&hi, cudaDevAttrMultiProcessorCount, dev));
    hi /= muse_svw::Layout<2>::C;
  }
  return B > max_batch<1>() && B > max_batch<2, true>() && B <= hi;
}

template <int S, bool NC = false, int CPG = 0, int CWN = 0, int CRP = 0>
static void launch(const torch::Tensor& qkv, const torch::Tensor& positions, const torch::Tensor& cache_loc,
                   const torch::Tensor& page_table, const torch::Tensor& k_cache, const torch::Tensor& v_cache,
                   const torch::Tensor& k_scale, const torch::Tensor& v_scale, const torch::Tensor& cos_sin,
                   torch::Tensor& out, int64_t B, int64_t page, int64_t window, double qk_factor, double sm_scale,
                   int64_t use_rope) {
  using namespace muse_svw;
  set_attrs<S, NC, CPG, CWN, CRP>();
  launch_pdl(svw_kernel<S, NC, CPG, CWN, CRP>, dim3(Layout<S>::C, B), dim3(NTHR), Layout<S>::BYTES,
             NC ? 1 : Layout<S>::C,
             (const __nv_bfloat16*)qkv.data_ptr(), positions.data_ptr<int64_t>(), cache_loc.data_ptr<int64_t>(),
             page_table.data_ptr<int>(), (int)page_table.stride(0), (uint8_t*)k_cache.data_ptr(),
             (uint8_t*)v_cache.data_ptr(), k_scale.data_ptr<float>(), v_scale.data_ptr<float>(),
             cos_sin.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr(), (int)page, (int)window, (float)qk_factor,
             (float)sm_scale, (int)use_rope);
}

// Above this batch the caller uses attn_verify.
int64_t sliding_verify_wg_max_batch() { use_nc(1); return max_batch<2>(); }

// qkv [B * 8, (2 Hq + 2 Hkv) * 64] -> RMSNorm(attention) * sigmoid(gate), [B, 8, Hq * 64]; writes the new rows.
// S = 1 (16-CTA clusters, shortest chain) if B fits one wave, else S = 2 (8-CTA, ~2x per wave); in the NC band
// S = 2 without clusters, its partials on the workspace ws, then svw_merge.
torch::Tensor sliding_verify_wg(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc,
                                torch::Tensor page_table, torch::Tensor k_cache, torch::Tensor v_cache,
                                torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor cos_sin, int64_t B,
                                int64_t page, int64_t window, double qk_factor, double sm_scale, int64_t use_rope,
                                torch::Tensor ws) {
  using namespace muse_svw;
  TORCH_CHECK(window >= 1 && window + L - 1 <= 16 * NS, "sliding_verify_wg: window too long");
  TORCH_CHECK(B >= 1 && B <= max_batch<2>(), "sliding_verify_wg: batch over one wave");
  auto out = torch::empty({B, L, HQ * D}, qkv.options());
  if (use_nc(B)) {
    const int64_t n = B * Layout<2>::C * HKV * 64 * PS * 4;
    auto part = ws.numel() >= n ? ws : torch::empty({n}, ws.options());
    if (page == 1 && window == 2048 && use_rope)  // the sliding layer, constants in
      launch<2, true, 1, 2048, 1>(qkv, positions, cache_loc, page_table, k_cache, v_cache, k_scale, v_scale, cos_sin,
                                  part, B, page, window, qk_factor, sm_scale, use_rope);
    else
      launch<2, true>(qkv, positions, cache_loc, page_table, k_cache, v_cache, k_scale, v_scale, cos_sin, part, B, page,
                      window, qk_factor, sm_scale, use_rope);
    launch_pdl(svw_merge, dim3(B * 16), dim3(256), 0, 1, (const float*)part.data_ptr(), (const __nv_bfloat16*)qkv.data_ptr(),
               v_scale.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr());
  } else if (B <= max_batch<1>())
    launch<1>(qkv, positions, cache_loc, page_table, k_cache, v_cache, k_scale, v_scale, cos_sin, out, B, page, window,
              qk_factor, sm_scale, use_rope);
  else
    launch<2>(qkv, positions, cache_loc, page_table, k_cache, v_cache, k_scale, v_scale, cos_sin, out, B, page, window,
              qk_factor, sm_scale, use_rope);
  return out;
}
"""


SLIDING_VERIFY_MAX_BATCH = 4  # the wgmma kernel wins above (crossover 4..8)
# 8-token blocks with the past/new key split (SGLANG_MUSE_SPARK_SM90_SV_SPLIT, its 8 x 4 x 4 launch at batch 2..7):
# sliding_verify to batch 7, 1.02-1.14x over sliding_verify_wg at 5..7, 0.93x at 8 (split off: 0.81x at 6, so 4).
SLIDING_VERIFY_Q8_MAX_BATCH = 7
# Page 1: attn_verify wins above (b15 1.01x, b16 1.02x, b17..30 1.10-1.20x; b14 0.94x). Pages > 1: sliding_verify_wg
# to its one-wave batch (attn_verify's paged reads cost it: 0.78-0.93x at b15..30 on pages 2..128).
SLIDING_VERIFY_WG_MAX_BATCH = 14
VF_SPLITS = 1  # attn_verify partial-output slots per CTA (its key halves fold in the CTA)
# Shared workspace batch (covers concurrency <= 64); larger verify batches allocate per call.
WORKSPACE_MAX_BATCH = 64
_WORKSPACE_ALIGN = 256

_EXT = {}
_WORKSPACE = {}
_build_error: Optional[str] = None


_BUILDS = {
    "verify": lambda: (_VFULL_SRC, ["attn_verify", "verify_merge"], ["--use_fast_math"]),
    "sliding_verify": lambda: (_SLIDING_VERIFY_SRC, ["sliding_verify"], []),
    "sliding_verify_wg": lambda: (_SLIDING_VERIFY_WG_SRC.replace("WGMMA_FNS", _svw_wgmma_src()),
                                  ["sliding_verify_wg", "sliding_verify_wg_max_batch"], []),
    "verify_prep": lambda: (_VPREP_SRC, ["verify_prep"], []),
}


_EXT_LOCKS = {name: threading.Lock() for name in _BUILDS}
_build_pool: Optional[ThreadPoolExecutor] = None


def _ext(name: str):
    """A CUDA build, JIT-built on first use; its name hashes sources and flags (SGLang versions share torch's cache).
    Thread-safe: start_builds() runs the builds in the background, and a caller that needs one waits for it."""
    ext = _EXT.get(name)
    if ext is None:
        with _EXT_LOCKS[name]:
            if name not in _EXT:
                from torch.utils.cpp_extension import load_inline

                cuda, functions, flags = _BUILDS[name]()
                # bindings: the source's own signatures
                cpp = "\n".join(re.search(rf"^\w[\w:<>]* {f}\([^)]*\)", cuda, re.M).group(0) + ";" for f in functions)
                flags = _CFLAGS + flags
                digest = hashlib.sha1("\0".join([cpp, cuda, *functions, *flags]).encode()).hexdigest()[:12]
                _EXT[name] = load_inline(f"sglang_muse_attn_{name}_sm90_{digest}", cpp_sources=cpp, cuda_sources=cuda,
                                         functions=functions, extra_cuda_cflags=flags)
            ext = _EXT[name]
    return ext


def _builds_needed(cuda_prep: bool):
    """The builds a layer can launch: verify_prep only with its switch on (else the Triton prep runs)."""
    return [n for n in _BUILDS if n != "verify_prep" or cuda_prep]


def start_builds(device) -> None:
    """Start every build in the background (at model construction), so nvcc runs while the weights load; prepare()
    returns at once and finish_builds() (after the weights are loaded) waits."""
    global _build_pool
    if (_build_pool is None and enabled() and torch.cuda.is_available()
            and torch.cuda.get_device_capability(device) == (9, 0)):
        _build_pool = ThreadPoolExecutor(len(_BUILDS), thread_name_prefix="muse_attn_sm90_build")
        for name in _builds_needed(envs.SGLANG_MUSE_SPARK_SM90_CUDA_PREP.get()):
            _build_pool.submit(_ext, name)


def finish_builds(state: Optional[dict]) -> Optional[dict]:
    """Wait for the builds and complete a layer's state; at load time, not in a capture. A failed build (no nvcc, ...)
    is logged once and remembered: None, the layer runs the stock FA3 path."""
    global _build_error
    if state is None or _build_error is not None:
        return None
    try:
        for name in _builds_needed(state["cuda_prep"]):
            _ext(name)
        _wg_max_batch(state)
    except Exception as e:  # any build failure: stock attention
        _build_error = f"{type(e).__name__}: {str(e).strip()[:500]}"
        logger.warning("Muse attention on sm90 failed to build (%s); using the stock FA3 path.", _build_error)
        return None
    return state


def _wg_max_batch(state: dict) -> int:
    # sliding_verify_wg's largest batch: one wave of 8-CTA clusters (30 on an H200)
    wg = state.get("wg_max_batch")
    if wg is None:
        wg = state["wg_max_batch"] = int(_ext("sliding_verify_wg").sliding_verify_wg_max_batch())
    return wg


def enabled() -> bool:
    return envs.SGLANG_MUSE_SPARK_SM90_ATTENTION.get()


def unsupported_reason(num_heads: int, num_kv_heads: int, head_dim: int, eps: float, device) -> Optional[str]:
    """None if validated (sm90, TP8 heads, eps 1e-5), else the reason."""
    if not enabled():
        return "SGLANG_MUSE_SPARK_SM90_ATTENTION=0"
    if not torch.cuda.is_available():
        return "no CUDA"
    capability = torch.cuda.get_device_capability(device)
    checks = (
        (capability == (9, 0), f"sm{capability[0]}{capability[1]}, not sm90"),
        ((num_heads, num_kv_heads, head_dim) == (Q_HEADS, KV_HEADS, HEAD_DIM),
         f"{num_heads} q / {num_kv_heads} kv heads of {head_dim}, not {Q_HEADS} / {KV_HEADS} of {HEAD_DIM}"),
        (eps == RMS_EPS, f"norm eps {eps}, not {RMS_EPS}"),
    )
    return next((why for ok, why in checks if not ok), None)


def prepare(num_heads: int, num_kv_heads: int, head_dim: int, eps: float, device) -> Optional[dict]:
    """The layer's state, or None (logged on sm90); starts the kernel builds (finish_builds() completes the state)."""
    why = unsupported_reason(num_heads, num_kv_heads, head_dim, eps, device)
    if why is not None:
        if torch.cuda.is_available() and torch.cuda.get_device_capability(device) == (9, 0):
            logger.warning("Muse attention on sm90: %s, so this layer runs the stock FA3 path.", why)
        return None
    start_builds(device)  # in the background; finish_builds() waits, after the weights are loaded
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    return {
        "ones": torch.ones(1, dtype=torch.float32, device=device),  # unit cache scales
        "sms": sms,
        "workspace": _shared_workspace(device, sms),
        "sv_split": int(envs.SGLANG_MUSE_SPARK_SM90_SV_SPLIT.get()),
        "cuda_prep": envs.SGLANG_MUSE_SPARK_SM90_CUDA_PREP.get(),
    }


def _is_pow2(n: int) -> bool:
    return n > 0 and n & (n - 1) == 0


def _verify_scratch(sms: int, batch: int):
    """attn_verify's E4M3 queries and partials (VF_SPLITS slots per CTA and per request)."""
    slots = VF_SPLITS * (sms + batch)
    return [((batch * VERIFY_TOKENS, Q_HEADS * HEAD_DIM), FP8), ((slots, 128, HEAD_DIM), torch.float32),
            ((slots, 128), torch.float32)]


def _scratch_bytes(parts) -> int:
    return sum(-(-math.prod(shape) * dtype.itemsize // _WORKSPACE_ALIGN) * _WORKSPACE_ALIGN for shape, dtype in parts)


def _shared_workspace(device, sms: int) -> torch.Tensor:
    index = torch.device(device).index
    if index is None:
        index = torch.cuda.current_device()
    if index not in _WORKSPACE:
        size = max(_scratch_bytes(_verify_scratch(sms, b)) for b in range(1, WORKSPACE_MAX_BATCH + 1))
        _WORKSPACE[index] = torch.empty(size, dtype=torch.uint8, device=device)
    return _WORKSPACE[index]


def _carve(state, parts):
    """Tensors on the shared workspace, or a per-call buffer if they don't fit."""
    buf, size = state["workspace"], _scratch_bytes(parts)
    if size > buf.numel():
        buf = torch.empty(size, dtype=torch.uint8, device=buf.device)
    out, off = [], 0
    for shape, dtype in parts:
        n = math.prod(shape) * dtype.itemsize
        out.append(buf[off:off + n].view(dtype).view(shape))
        off += -(-n // _WORKSPACE_ALIGN) * _WORKSPACE_ALIGN
    return out


def _verify(state, qkv, positions, loc, page_table, cache_seqlens, k_cache, v_cache, k_scale, v_scale, scaled,
            cos_sin, window, page_size, qk_scale_log2):
    """8-token verify; sliding layers start at the oldest token's window, edge masked. Page 1 chains launches by PDL."""
    batch, tokens = cache_seqlens.shape[0], qkv.shape[0]
    rope = cos_sin is not None
    sms = state["sms"]
    qf, op, lsep = _carve(state, _verify_scratch(sms, batch))
    if state["cuda_prep"] and qkv.data_ptr() % 16 == 0:
        _ext("verify_prep").verify_prep(qkv, positions, loc, cos_sin if rope else k_scale, k_cache, v_cache, qf,
                                        k_scale, v_scale, int(rope), int(scaled))
    else:
        _prep_kernel[(tokens,)](qkv, positions, loc, cos_sin if rope else qkv, k_cache.view(FP8), v_cache.view(FP8),
                                qf, k_scale, v_scale, ROPE=rope, SCALED=scaled, num_warps=4)
    pdl = page_size == 1  # attn_verify waits on the prep, the merge on it
    _ext("verify").attn_verify(qf.view(torch.uint8), k_cache, v_cache, page_table, cache_seqlens, op, lsep,
                               k_scale, v_scale, qk_scale_log2, int(scaled), page_size, sms, window)
    out = torch.empty((tokens, Q_HEADS * HEAD_DIM), dtype=torch.bfloat16, device=qkv.device)
    # verify_merge reads its slots and gate under attn_verify's tail (PDL at page 1), then a row at once: 1.6x
    # Triton's per-(request, head) merge at batch 1 (full layer 15.8 vs 25.8 us), parity at 32 (167.3 vs 166.9 us).
    _ext("verify").verify_merge(op, lsep, cache_seqlens, qkv, out, sms, window, int(pdl))
    return out


def forward(state: dict, qkv: torch.Tensor, positions: torch.Tensor, loc: torch.Tensor, page_table: torch.Tensor,
            cache_seqlens: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
            k_scale: Optional[torch.Tensor], v_scale: Optional[torch.Tensor], cos_sin: Optional[torch.Tensor], *,
            q_len: int, window: int, page_size: int, qk_factor: float, sm_scale: float) -> Optional[torch.Tensor]:
    """gated_attention's output, BF16 [T, 1024], or None where stock must run (decode steps, q_len 1, included: under
    DFlash the target model runs none, so they keep stock's FA3 path). Inputs as stock's FA3 path takes them
    (cache_seqlens = cached + q_len); cos_sin: FP32 [positions, 64] (cos | sin) on sliding layers, else None; window:
    2048 sliding, 0 full; qk_factor scales the normed q."""
    batch, tokens = cache_seqlens.shape[0], qkv.shape[0]
    if (batch == 0 or q_len < 2 or tokens != batch * q_len or qkv.dtype != torch.bfloat16 or qkv.stride() != (QKV_WIDTH, 1)
            or positions.dtype != torch.int64 or positions.shape[0] < tokens
            or loc.dtype != torch.int64 or loc.shape[0] < tokens
            or page_table.dtype != torch.int32 or page_table.stride(1) != 1 or cache_seqlens.dtype != torch.int32
            or not (0 <= window <= SLIDING_MAX_WINDOW)):
        return None
    caches = []
    for c in (k_cache, v_cache):
        if c.dtype not in (torch.float8_e4m3fn, torch.uint8) or not c.is_contiguous() or c[0].numel() != ROW_BYTES:
            return None
        caches.append(c.view(torch.uint8).view(-1, ROW_BYTES))
    k_cache, v_cache = caches
    if (k_scale is None) != (v_scale is None):
        return None
    scaled = k_scale is not None
    if scaled:
        if (k_scale.numel() != 1 or v_scale.numel() != 1 or k_scale.dtype != torch.float32
                or v_scale.dtype != torch.float32):
            return None
        k_scale, v_scale = k_scale.reshape(1), v_scale.reshape(1)
    else:
        k_scale = v_scale = state["ones"]
    if cos_sin is not None and (cos_sin.dtype != torch.float32 or cos_sin.shape[-1] != HEAD_DIM
                                or not cos_sin.is_contiguous()):
        return None
    loc, positions = loc[:tokens], positions[:tokens]
    qk_scale_log2 = sm_scale * qk_factor * LOG2E
    rope = int(cos_sin is not None)
    table = cos_sin if rope else k_scale  # unread without RoPE
    sv_max = SLIDING_VERIFY_Q8_MAX_BATCH if q_len == VERIFY_TOKENS and state["sv_split"] else SLIDING_VERIFY_MAX_BATCH
    if window and 2 <= q_len <= VERIFY_TOKENS and batch <= sv_max:
        out = _ext("sliding_verify").sliding_verify(qkv, positions, loc, page_table, k_cache, v_cache, k_scale,
                                                    v_scale, table, batch, q_len, Q_HEADS, KV_HEADS, page_size,
                                                    window, qk_factor, sm_scale, rope, state["sv_split"])
        return out.view(tokens, -1)
    wg_max = _wg_max_batch(state) if page_size > 1 else min(_wg_max_batch(state), SLIDING_VERIFY_WG_MAX_BATCH)
    if window and q_len == VERIFY_TOKENS and batch <= wg_max:
        out = _ext("sliding_verify_wg").sliding_verify_wg(qkv, positions, loc, page_table, k_cache, v_cache, k_scale,
                                                          v_scale, table, batch, page_size, window, qk_factor,
                                                          sm_scale, rope, state["workspace"])
        return out.view(tokens, -1)
    if not _is_pow2(page_size) or page_size > 4096:  # attn_verify's page bound
        return None
    if q_len == VERIFY_TOKENS and batch <= VERIFY_MAX_BATCH:
        return _verify(state, qkv, positions, loc, page_table, cache_seqlens, k_cache, v_cache, k_scale, v_scale,
                       scaled, cos_sin, window, page_size, qk_scale_log2)
    return None
