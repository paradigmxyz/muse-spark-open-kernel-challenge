"""Routed experts of Muse Spark Open on Hopper: own NVFP4 W4A16 kernels in place of Marlin.

MuseSpark1xFp4Experts._forward_marlin calls forward_experts instead of Marlin once try_bind has
repacked a layer. Everything runs from one copy of the weights, at the size of the raw NVFP4 tensors
(the checkpoint's codes and scales, reordered losslessly; Marlin's copy is never built, because two
copies of the experts do not fit next to the KV pool on a 141 GB GPU):

  tokens <= 512  moe_route, ws_gather, moe_ws2 (G1), moe_ws2 (G2), moe_finalize
  tokens  > 512  moe_align_block_size, ws_gather, moe_ws4f (G1 + G2 in one launch), moe_finalize

Results are rounded exactly where stock rounds them (see marlin_out in the CUDA source), so outputs
differ from Marlin's only through FP32 summation order inside the GEMMs. All launches are CUDA graph
safe: no host syncs, shapes depend on the token count only, and the small path uses fixed scratch.

Fallback: if the CUDA source does not build, or the self-test against stock's Marlin path fails on
the first layer, every layer stays on Marlin. A layer whose scales are not representable (negative
or NaN) stays on Marlin alone. The build runs on a background thread during weight loading.
"""

from __future__ import annotations

import fcntl
import hashlib
import logging
import os
import tempfile
import threading
from types import SimpleNamespace
from typing import Optional

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

TOP_K = 8
HIDDEN = 4096
INTERMEDIATE = 4096
MAX_LOCAL_EXPERTS = 32  # moe_route and moe_finalize keep one counter per local expert in a warp
WS2_MAX_TOKENS = 512  # moe_route takes 4096 routes
WS2_BN = 64
WS4_BN = 128
MAXEC = 576  # moe_route's chunk table capacity (the CUDA source's MAXEC)
WS2_MAX_EC = 96  # chunks at 512 tokens: 4096 / 64 + 32
SCALE_SHIFT = 2.0**20  # 2^-126 of the code decode times 2^106 of the scale decode
SCALE_EXP_OFFSET = 2  # E5M3 exponent = E4M3 exponent + this, so E4M3 subnormals are normal here
SELF_TEST_TOKENS = (8, 96, 768)  # moe_ws2 on mma.sync, moe_ws2 on wgmma, moe_ws4f
SELF_TEST_MAX_ERR = 0.02  # relative L2; about 1e-3 is expected

_CUDA_A = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

// Weights live in 1152-byte units: one 16-row tile by one 128-wide k chunk. Bytes [0, 1024): two
// halves (rows g and g + 8), lane l = 4g + c owning 16 bytes of each, in the k order of wgmma's A
// fragments. Bytes [1024, 1152): the E5M3 block scales. See _pack below.
constexpr int UNIT = 1152;
constexpr int KC = 32;       // k chunks per row (K = 4096)
constexpr int MAXEC = 576;   // moe_route's (expert, chunk) capacity

__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}"
      :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_expect(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
__device__ __forceinline__ uint32_t bmul(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ uint32_t rotl(uint32_t x, int n) {
  uint32_t d;
  asm("shf.l.wrap.b32 %0, %1, %1, %2;" : "=r"(d) : "r"(x), "r"(n));
  return d;
}
// _pack stores each word's 8 E2M1 codes in four bit slots, so each slot becomes a bf16x2 of
// e2m1 * 2^-126 (sign at bit 15, magnitude at bits 6-8) in one to three integer ops.
template <int SLOT>
__device__ __forceinline__ uint32_t deq(uint32_t q) {
  // Plain shifts where no masked bit wraps around (same result as the rotates): ptxas can then issue
  // them as IMAD.SHL on the FMA pipe instead of SHF on the half-rate integer pipe. Slot 2 moves its
  // magnitude (<< 6) and sign (<< 1) bits with one multiply by 64 + 2: the four shifted copies land on
  // disjoint bits (no carries), and the final mask keeps the two wanted ones.
  if (SLOT == 0) return q & 0x81C081C0u;
  if (SLOT == 1) return (q << 3) & 0x81C081C0u;
  if (SLOT == 2) return ((q & 0x40074007u) * 66u) & 0x81C081C0u;
  return (rotl(q, 13) & 0x01C001C0u) | ((q << 2) & 0x80008000u);
}
__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint64_t wg_desc(uint32_t addr) {
  uint64_t d = (uint64_t)((addr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;           // leading byte offset (unused for swizzled K-major)
  d |= (uint64_t)(1024 >> 4) << 32;  // stride byte offset: 8 rows x 128 B
  d |= (uint64_t)1 << 62;            // 128B swizzle
  return d;
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory");
}
__device__ __forceinline__ void keep_r(uint32_t& r) { asm volatile("" : "+r"(r) :: "memory"); }
__device__ __forceinline__ void keep_f(float& f) { asm volatile("" : "+f"(f) :: "memory"); }

// Stock rounds GEMM results as Marlin's epilogue does, bf16(bf16(acc) * bf16 global scale), and SiLU
// as sglang's activation kernel built with --use_fast_math does. Both are reproduced here so that the
// only difference left is the FP32 summation order inside the GEMMs. gs carries the 2^20 of the scale
// decode as well: a power of two, so bf16 rounding of acc is unaffected and acc * gs stays exact.
__device__ __forceinline__ float rnd_bf16(float v) { return __bfloat162float(__float2bfloat16(v)); }
__device__ __forceinline__ float marlin_out(float acc, float gs) { return rnd_bf16(rnd_bf16(acc) * gs); }
__device__ __forceinline__ float silu_mul(float gt, float up) {
  float s;
  asm("div.full.ftz.f32 %0, %1, %2;" : "=f"(s) : "f"(gt), "f"(1.f + __expf(-gt)));
  return s * up;
}

// Groups this GPU's pairs by expert: pair_list holds pair ids grouped by local expert, and
// ec_tab = [n, then (expert, first index in pair_list, tokens) per chunk of at most T tokens].
__global__ void __launch_bounds__(1024)
moe_route_kernel(const int* __restrict__ topk, int npairs, int start, int count, int T,
                 int* __restrict__ pair_list, int* __restrict__ ec_tab) {
  __shared__ int cnt[32], off[33];
  if (threadIdx.x < 32) cnt[threadIdx.x] = 0;
  __syncthreads();
  int le[4], lp[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int i = threadIdx.x + j * 1024;
    le[j] = -1;
    if (i < npairs) {
      const int e = topk[i] - start;
      if (e >= 0 && e < count) { le[j] = e; lp[j] = atomicAdd(&cnt[e], 1); }
    }
  }
  __syncthreads();
  __shared__ int s_nfull;
  if (threadIdx.x == 0) {  // full chunks first ...
    int o = 0, n = 0;
    for (int e = 0; e < 32; ++e) {
      off[e] = o;
      for (int ch = 0; ch + T <= cnt[e] && n < MAXEC; ch += T, ++n) {
        ec_tab[1 + 3 * n] = e; ec_tab[2 + 3 * n] = o + ch; ec_tab[3 + 3 * n] = T;
      }
      o += cnt[e];
    }
    off[32] = o;
    s_nfull = n;
    ec_tab[1 + 3 * MAXEC] = 0; ec_tab[2 + 3 * MAXEC] = 0;  // moe_ws2's G1 / G2 work queues
  }
  __syncthreads();
  if (threadIdx.x < 32) {  // ... then each expert's partial chunk, largest first (ws2 runs items in this order)
    const int e = threadIdx.x, r = cnt[e] % T;
    int rank = 0;
    for (int j = 0; j < 32; ++j) {
      const int rj = cnt[j] % T;
      rank += rj > 0 && (rj > r || (rj == r && j < e));
    }
    const int nrem = __popc(__ballot_sync(~0u, r > 0)), idx = s_nfull + rank;
    if (r > 0 && idx < MAXEC) {
      ec_tab[1 + 3 * idx] = e; ec_tab[2 + 3 * idx] = off[e] + cnt[e] - r; ec_tab[3 + 3 * idx] = r;
    }
    if (e == 0) ec_tab[0] = min(s_nfull + nrem, MAXEC);
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < 4; ++j)
    if (le[j] >= 0) pair_list[off[le[j]] + lp[j]] = threadIdx.x + j * 1024;
}


// out[t] = sum over local pairs of topk_weight * rmsnorm(y[p] * norm_w), in stock's rounding order. One
// 256-thread block per token, 16 channels per thread; warp 0 compacts the token's local routes.
__global__ void __launch_bounds__(256)
moe_finalize_kernel(const __nv_bfloat16* __restrict__ y, const int* __restrict__ topk,
                    const float* __restrict__ tw, const __nv_bfloat16* __restrict__ normw,
                    __nv_bfloat16* __restrict__ out, int start, int count, float eps) {
  __shared__ int lp[8];
  __shared__ float lc[8];
  __shared__ int nl_s;
  __shared__ float red[8][2];
  __shared__ float fk[2];
  const int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (warp == 0) {
    int p = -1;
    float c = 0.f;
    if (lane < 8) {
      const int e = topk[t * 8 + lane] - start;
      if (e >= 0 && e < count) { p = t * 8 + lane; c = tw[t * 8 + lane]; }
    }
    const unsigned m = __ballot_sync(~0u, p >= 0);
    if (p >= 0) {
      const int r = __popc(m & ((1u << lane) - 1u));
      lp[r] = p; lc[r] = c;
    }
    if (lane == 0) nl_s = __popc(m);
  }
  float w[16];
  {
    const uint4* nw = reinterpret_cast<const uint4*>(normw) + 2 * tid;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const uint4 v = __ldg(nw + q);
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(h[j]);
        w[8 * q + 2 * j] = f.x; w[8 * q + 2 * j + 1] = f.y;
      }
    }
  }
  float acc[16];
#pragma unroll
  for (int j = 0; j < 16; ++j) acc[j] = 0.f;
  __syncthreads();
  const int nl = nl_s;
  asm volatile("griddepcontrol.wait;" ::: "memory");  // y is complete from here
  for (int base = 0; base < nl; base += 2) {
    uint4 raw[2][2];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      if (base + u < nl) {
        const uint4* src = reinterpret_cast<const uint4*>(y + (size_t)lp[base + u] * 4096) + 2 * tid;
        raw[u][0] = __ldcs(src); raw[u][1] = __ldcs(src + 1);
      } else {
        raw[u][0] = raw[u][1] = make_uint4(0, 0, 0, 0);
      }
    }
    float ss[2];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw[u][0]);
      float sacc = 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float2 f = __bfloat1622float2(h[j]);
        const float a = f.x * w[2 * j], b = f.y * w[2 * j + 1];
        sacc += a * a + b * b;
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) sacc += __shfl_xor_sync(~0u, sacc, o);
      ss[u] = sacc;
    }
    if (lane == 0) { red[warp][0] = ss[0]; red[warp][1] = ss[1]; }
    __syncthreads();
    if (tid < 2) {
      float sacc = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) sacc += red[i][tid];
      fk[tid] = rsqrtf(sacc / 4096.f + eps);
    }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const float f = fk[u], cw = base + u < nl ? lc[base + u] : 0.f;
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw[u][0]);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float2 v = __bfloat1622float2(h[j]);
        acc[2 * j] = fmaf((v.x * w[2 * j]) * f, cw, acc[2 * j]);
        acc[2 * j + 1] = fmaf((v.y * w[2 * j + 1]) * f, cw, acc[2 * j + 1]);
      }
    }
  }
  uint4 o[2];
  __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(o);
#pragma unroll
  for (int j = 0; j < 8; ++j) ob[j] = __floats2bfloat162_rn(acc[2 * j], acc[2 * j + 1]);
  uint4* dst = reinterpret_cast<uint4*>(out + (size_t)t * 4096) + 2 * tid;
  dst[0] = o[0]; dst[1] = o[1];
}

// Launch, optionally as a programmatic dependent of the previous kernel in the stream (PDL).
template <typename... P, typename... A>
static void launch(void (*kern)(P...), int grid, int block, int smem, bool pdl, A... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(block);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  cudaLaunchKernelEx(&cfg, kern, ((P)args)...);
}

void moe_route(torch::Tensor topk, torch::Tensor pair_list, torch::Tensor ec_tab, int64_t start, int64_t count,
               int64_t T) {
  moe_route_kernel<<<1, 1024, 0, at::cuda::getCurrentCUDAStream()>>>(
      topk.data_ptr<int>(), (int)topk.numel(), (int)start, (int)count, (int)T, pair_list.data_ptr<int>(),
      ec_tab.data_ptr<int>());
}

void moe_finalize(torch::Tensor y, torch::Tensor topk, torch::Tensor tw, torch::Tensor normw, torch::Tensor out,
                  int64_t start, int64_t count, double eps) {
  launch(moe_finalize_kernel, (int)out.size(0), 256, 0, true,
         reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()), topk.data_ptr<int>(), tw.data_ptr<float>(),
         reinterpret_cast<const __nv_bfloat16*>(normw.data_ptr()), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (int)start, (int)count, (float)eps);
}

constexpr int WS_XA = 128 * 128;            // one 64-k atom of a chunk image (128 rows x 128 B)
constexpr int WS_WB = 8 * UNIT;             // weight bytes per 128-k step of an item

template <int N> __device__ __forceinline__ void wsmma(float* d, const uint32_t* a, uint64_t desc);
"""

_CUDA_B = r"""
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void cons_sync() { asm volatile("bar.sync 1, 256;" ::: "memory"); }

// ---- moe_ws2: warp-specialized W4A16 grouped GEMM, chunks of <= 64 routes, 3 stages, 2 CTAs per SM ----
// One producer lane, 2 consumer warpgroups (setmaxnreg 32/104). An item is (chunk, 128 output rows):
// 9216 B of weights per 128-k step, activations as wgmma's 128B-swizzled K-major B tiles. Consumers
// dequantize their unit into register A fragments. Smem atoms hold 64 rows; chunk images keep 128-row
// strides (WS_XA) so moe_ws4f shares them.
constexpr int WS2_S = 3;
constexpr int WS2_XA = 64 * 128;
constexpr int WS2_STAGE = 2 * WS2_XA + WS_WB;  // 25600 = 25 KB, 1024-aligned
constexpr int WS2_EPI = 64 * 136 * 2;
constexpr int WS2_SMEM = WS2_S * WS2_STAGE + WS2_EPI + 2 * WS2_S * 8 + 1024;

__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
// wgmma smem descriptor from its low word (address >> 4 | 1 << 16, see wg_desc) and the fixed
// high word (stride 1024 B, 128B swizzle); adding (bytes >> 4) to the low word moves the start address.
__device__ __forceinline__ uint64_t desc_pack(uint32_t lo) {
  uint64_t d;
  asm("mov.b64 %0, {%1, %2};" : "=l"(d) : "r"(lo), "r"(64u | 0x40000000u));
  return d;
}
__device__ __forceinline__ uint32_t desc_lo(uint32_t addr) { return ((addr & 0x3FFFF) >> 4) | 0x10000u; }

template <bool G1, int N>
__device__ __forceinline__ void ws2_item(uint8_t* smem, uint32_t sbase, uint32_t full, uint32_t empty, int& gs,
                                        int wg, int wq, int lane, int ctid, int k, int grp, int e, int beg, int n,
                                        const float* __restrict__ gscale, const int* __restrict__ pair_list,
                                        uint8_t* __restrict__ out) {
  constexpr int NA = N / 2;
  const int g = lane >> 2, c = lane & 3;
  float acc[NA];
#pragma unroll
  for (int i = 0; i < NA; ++i) acc[i] = 0.f;
  uint32_t A[2][4][4];  // half-stage (4 k16 steps) of A fragments, double-buffered
  int st = gs % WS2_S;  // stage and phase kept incrementally
  uint32_t ph = (gs / WS2_S) & 1;
  const uint32_t wlane = 2 * WS2_XA + (wg * 4 + wq) * UNIT;
#pragma unroll 1
  for (int kb = 0; kb < KC; ++kb, ++gs) {
    mbar_wait(full + 8 * st, ph);
    const uint32_t sb = sbase + st * WS2_STAGE;
    const uint4 wa = lds128(sb + wlane + lane * 16);
    const uint4 wb = lds128(sb + wlane + 512 + lane * 16);
    // The 4 scale words this lane needs (lanes 4g..4g+3's words) in one 16 B load.
    const uint4 swv = lds128(sb + wlane + 1024 + g * 16);
    const uint32_t dlo = desc_lo(sb);
    const int stp = st == 0 ? WS2_S - 1 : st - 1;
    const uint32_t SW[4] = {swv.x, swv.y, swv.z, swv.w};
    const uint32_t W0[4] = {wa.x, wa.y, wa.z, wa.w};
    const uint32_t W1[4] = {wb.x, wb.y, wb.z, wb.w};
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      // A[h] was last read by half h of step kb-1, finished at the previous wait.
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int w = 2 * h + p;  // weight word / k32 index
        // Scale bytes are E5M3, nibble-swapped (E0 m2 m1 m0 E4 E3 E2 E1), so the bf16 of each scale
        // (times 2^106, undone in gs) is a byte pair: low = byte & 0xF0, high = 0x70 | (byte & 0x0F).
        // Two masks for all four bytes, then one byte permute per scale.
        const uint32_t sc = SW[w];
        const uint32_t sL = sc & 0xF0F0F0F0u, sH = (sc & 0x0F0F0F0Fu) | 0x70707070u;
        const uint32_t sgl = prmt(sL, sH, 0x4040), sgl8 = prmt(sL, sH, 0x6262);
        const uint32_t sgh = prmt(sL, sH, 0x5151), sgh8 = prmt(sL, sH, 0x7373);
        const uint32_t w0 = W0[w], w1 = W1[w];
        uint32_t* a = A[h][2 * p];
        a[0] = bmul(deq<0>(w0), sgl); a[1] = bmul(deq<0>(w1), sgl8);
        a[2] = bmul(deq<1>(w0), sgl); a[3] = bmul(deq<1>(w1), sgl8);
        uint32_t* b = A[h][2 * p + 1];
        b[0] = bmul(deq<2>(w0), sgh); b[1] = bmul(deq<2>(w1), sgh8);
        b[2] = bmul(deq<3>(w0), sgh); b[3] = bmul(deq<3>(w1), sgh8);
      }
      wg_fence();
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int s = 4 * h + q;
        wsmma<N>(acc, A[h][q], desc_pack(dlo + (((s >> 2) * WS2_XA + (s & 3) * 32) >> 4)));
      }
      wg_commit();
      wg_wait<1>();  // the other half's group is done
      if (h == 0 && kb > 0 && lane == 0) mbar_arrive(empty + 8 * stp);  // step kb-1 is read
#pragma unroll
      for (int q = 0; q < 4; ++q)
#pragma unroll
        for (int i = 0; i < 4; ++i) keep_r(A[h ^ 1][q][i]);
    }
    if (++st == WS2_S) { st = 0; ph ^= 1; }
  }
  wg_wait<0>();
#pragma unroll
  for (int q = 0; q < 4; ++q)
#pragma unroll
    for (int i = 0; i < 4; ++i) keep_r(A[1][q][i]);
#pragma unroll
  for (int i = 0; i < NA; ++i) keep_f(acc[i]);
  if (lane == 0) mbar_arrive(empty + 8 * (st == 0 ? WS2_S - 1 : st - 1));
  const float gsc = gscale[e];
  uint8_t* epi = smem + WS2_S * WS2_STAGE;
  cons_sync();  // the previous item's copy-out is done with the exchange buffer
  if (G1) {
    // The pack interleaved the rows: unit u = 4 wg + wq holds gate rows (channel 8u + g) in its
    // first 8 rows and the matching up rows in its last 8, so silu * up is formed in registers.
    uint8_t* hb = epi;  // [128 rows][128 B], image layout
    const int u = wg * 4 + wq;
#pragma unroll
    for (int j = 0; j < N / 8; ++j) {
#pragma unroll
      for (int v = 0; v < 2; ++v) {
        const int t = 8 * j + 2 * c + v;
        const float gt = marlin_out(acc[4 * j + v], gsc), up = marlin_out(acc[4 * j + 2 + v], gsc);
        *reinterpret_cast<__nv_bfloat16*>(hb + t * 128 + ((u ^ (t & 7)) << 4) + g * 2) =
            __float2bfloat16(silu_mul(gt, up));
      }
    }
    cons_sync();
    uint8_t* dst = out + ((size_t)k * 64 + grp) * WS_XA;
    for (int i = ctid; i < n * 8; i += 256)
      *reinterpret_cast<uint4*>(dst + i * 16) = *reinterpret_cast<const uint4*>(hb + i * 16);
  } else {
    __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(epi);  // [N][136]
#pragma unroll
    for (int j = 0; j < N / 8; ++j) {
#pragma unroll
      for (int v = 0; v < 4; ++v) {
        const int rr = 64 * wg + 16 * wq + g + (v >> 1) * 8, t = 8 * j + 2 * c + (v & 1);
        yb[t * 136 + rr] = __float2bfloat16(marlin_out(acc[4 * j + v], gsc));
      }
    }
    cons_sync();
    __nv_bfloat16* y = reinterpret_cast<__nv_bfloat16*>(out);
    for (int i = ctid; i < n * 16; i += 256) {
      const int t = i >> 4, pc = i & 15;
      const int p = __ldg(pair_list + beg + t);
      *reinterpret_cast<uint4*>(y + (size_t)p * 4096 + grp * 128 + pc * 8) =
          *reinterpret_cast<const uint4*>(yb + t * 136 + pc * 8);
    }
  }
}

// The same item on mma.sync m16n8k16 for small chunks. Each consumer warp owns its
// 16-row unit; B fragments come from the swizzled chunk image in smem with ldmatrix.x4 (two k16
// steps of one 8-route tile per load), so there is no wgmma fence/commit/wait chain and each warp
// releases its stage as soon as its loads are done. The A fragment and accumulator layouts are
// the per-warp slices of wgmma's, so the dequant and epilogue are ws2_item's.
__device__ __forceinline__ void ldsm4(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
template <bool G1, int N>
__device__ __forceinline__ void ws2m_item(uint8_t* smem, uint32_t sbase, uint32_t full, uint32_t empty, int& gs,
                                         int wg, int wq, int lane, int ctid, int k, int grp, int e, int beg, int n,
                                         const float* __restrict__ gscale, const int* __restrict__ pair_list,
                                         uint8_t* __restrict__ out) {
  constexpr int NA = N / 2, NJ = N / 8;
  const int g = lane >> 2, c = lane & 3;
  float acc[NA];
#pragma unroll
  for (int i = 0; i < NA; ++i) acc[i] = 0.f;
  // ldmatrix row of this lane: route 8j + (lane & 7); matrix lane >> 3 selects (k step, k half).
  const int lr = lane & 7, lm = lane >> 3;
  int st = gs % WS2_S;  // stage and phase kept incrementally
  uint32_t ph = (gs / WS2_S) & 1;
  const uint32_t wlane = 2 * WS2_XA + (wg * 4 + wq) * UNIT;
#pragma unroll 1
  for (int kb = 0; kb < KC; ++kb, ++gs) {
    mbar_wait(full + 8 * st, ph);
    const uint32_t sb = sbase + st * WS2_STAGE;
    const uint4 wa = lds128(sb + wlane + lane * 16);
    const uint4 wb = lds128(sb + wlane + 512 + lane * 16);
    // The 4 scale words this lane needs (lanes 4g..4g+3's words) in one 16 B load.
    const uint4 swv = lds128(sb + wlane + 1024 + g * 16);
    const uint32_t SW[4] = {swv.x, swv.y, swv.z, swv.w};
    const uint32_t W0[4] = {wa.x, wa.y, wa.z, wa.w};
    const uint32_t W1[4] = {wb.x, wb.y, wb.z, wb.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {  // k16 steps s = 2w, 2w + 1
      const uint32_t sc = SW[w];
      const uint32_t sL = sc & 0xF0F0F0F0u, sH = (sc & 0x0F0F0F0Fu) | 0x70707070u;
      const uint32_t sgl = prmt(sL, sH, 0x4040), sgl8 = prmt(sL, sH, 0x6262);
      const uint32_t sgh = prmt(sL, sH, 0x5151), sgh8 = prmt(sL, sH, 0x7373);
      const uint32_t w0 = W0[w], w1 = W1[w];
      uint32_t a[4], b[4];
      a[0] = bmul(deq<0>(w0), sgl); a[1] = bmul(deq<0>(w1), sgl8);
      a[2] = bmul(deq<1>(w0), sgl); a[3] = bmul(deq<1>(w1), sgl8);
      b[0] = bmul(deq<2>(w0), sgh); b[1] = bmul(deq<2>(w1), sgh8);
      b[2] = bmul(deq<3>(w0), sgh); b[3] = bmul(deq<3>(w1), sgh8);
      const int s = 2 * w;
      const int chunk = (s & 3) * 2 + lm;  // 16 B chunk (8 k) within the 128 B atom row
      const uint32_t ab = sb + (s >> 2) * WS2_XA;
#pragma unroll
      for (int j = 0; j < NJ; ++j) {
        const int r = 8 * j + lr;
        uint32_t B[4];
        ldsm4(B, ab + r * 128 + ((chunk ^ (r & 7)) << 4));
        mma_bf16(acc + 4 * j, a[0], a[1], a[2], a[3], B[0], B[1]);
        mma_bf16(acc + 4 * j, b[0], b[1], b[2], b[3], B[2], B[3]);
      }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(empty + 8 * st);
    if (++st == WS2_S) { st = 0; ph ^= 1; }
  }
  const float gsc = gscale[e];
  uint8_t* epi = smem + WS2_S * WS2_STAGE;
  cons_sync();
  if (G1) {
    uint8_t* hb = epi;
    const int u = wg * 4 + wq;
#pragma unroll
    for (int j = 0; j < N / 8; ++j) {
#pragma unroll
      for (int v = 0; v < 2; ++v) {
        const int t = 8 * j + 2 * c + v;
        const float gt = marlin_out(acc[4 * j + v], gsc), up = marlin_out(acc[4 * j + 2 + v], gsc);
        *reinterpret_cast<__nv_bfloat16*>(hb + t * 128 + ((u ^ (t & 7)) << 4) + g * 2) =
            __float2bfloat16(silu_mul(gt, up));
      }
    }
    cons_sync();
    uint8_t* dst = out + ((size_t)k * 64 + grp) * WS_XA;
    for (int i = ctid; i < n * 8; i += 256)
      *reinterpret_cast<uint4*>(dst + i * 16) = *reinterpret_cast<const uint4*>(hb + i * 16);
  } else {
    __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(epi);
#pragma unroll
    for (int j = 0; j < N / 8; ++j) {
#pragma unroll
      for (int v = 0; v < 4; ++v) {
        const int rr = 64 * wg + 16 * wq + g + (v >> 1) * 8, t = 8 * j + 2 * c + (v & 1);
        yb[t * 136 + rr] = __float2bfloat16(marlin_out(acc[4 * j + v], gsc));
      }
    }
    cons_sync();
    __nv_bfloat16* y = reinterpret_cast<__nv_bfloat16*>(out);
    for (int i = ctid; i < n * 16; i += 256) {
      const int t = i >> 4, pc = i & 15;
      const int p = __ldg(pair_list + beg + t);
      *reinterpret_cast<uint4*>(y + (size_t)p * 4096 + grp * 128 + pc * 8) =
          *reinterpret_cast<const uint4*>(yb + t * 136 + pc * 8);
    }
  }
}

template <bool G1>
__global__ void __launch_bounds__(384, 2)
moe_ws2_kernel(const uint8_t* __restrict__ wpk, const float* __restrict__ gscale, const uint8_t* __restrict__ ximg,
              const int* __restrict__ ec_tab, const int* __restrict__ pair_list, uint8_t* __restrict__ out) {
  constexpr int GROUPS = G1 ? 64 : 32;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
  const uint32_t full = sbase + WS2_S * WS2_STAGE + WS2_EPI, empty = full + 8 * WS2_S;
  const int warp = __shfl_sync(0xffffffffu, (int)threadIdx.x >> 5, 0), lane = threadIdx.x & 31;
  // the producer lane takes items from a global queue (moe_route zeroed it) and posts each
  // item id in s_item[stage of its first k step]; -1 there (a plain arrive, no bytes) ends the CTA.
  __shared__ volatile int s_item[WS2_S];
  int* queue = const_cast<int*>(ec_tab) + 1 + 3 * MAXEC + (G1 ? 0 : 1);
  if (threadIdx.x == 0) {
    for (int s = 0; s < WS2_S; ++s) {
      mbar_init(full + 8 * s, 1);
      mbar_init(empty + 8 * s, 8);  // every consumer warp releases a stage
    }
  }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  __syncthreads();
  const int total = __ldg(ec_tab) * GROUPS;
  if (warp < 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;" ::: "memory");
    if (warp == 0 && lane == 0) {
      int gs = 0;
      for (;;) {
        int it = atomicAdd(queue, 1);
        if (it >= total) {
          const int st = gs % WS2_S;
          if (gs >= WS2_S) mbar_wait(empty + 8 * st, ((gs / WS2_S) - 1) & 1);
          s_item[st] = -1;
          mbar_arrive(full + 8 * st);
          break;
        }
        const int k = it / GROUPS, grp = it % GROUPS;
        const int e = __ldg(ec_tab + 1 + 3 * k), n = __ldg(ec_tab + 3 + 3 * k);
        const uint32_t xb = (uint32_t)((n + 15) & ~15) * 128;
        const uint8_t* wsrc = wpk + (size_t)(e * GROUPS + grp) * KC * WS_WB;
        const uint8_t* xsrc = ximg + (size_t)k * 64 * WS_XA;
        for (int kb = 0; kb < KC; ++kb, ++gs) {
          const int st = gs % WS2_S;
          if (gs >= WS2_S) mbar_wait(empty + 8 * st, ((gs / WS2_S) - 1) & 1);
          const uint32_t sb = sbase + st * WS2_STAGE;
          if (kb == 0) s_item[st] = it;
          mbar_expect(full + 8 * st, WS_WB + 2 * xb);
          bulk_load(sb, xsrc + (size_t)(2 * kb) * WS_XA, xb, full + 8 * st);
          bulk_load(sb + WS2_XA, xsrc + (size_t)(2 * kb + 1) * WS_XA, xb, full + 8 * st);
          bulk_load(sb + 2 * WS2_XA, wsrc + (size_t)kb * WS_WB, WS_WB, full + 8 * st);
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 104;" ::: "memory");
  const int cw = warp - 4, wg = cw >> 2, wq = cw & 3, ctid = threadIdx.x - 128;
  int gs = 0;
  for (;;) {
    {
      const int st = gs % WS2_S;
      mbar_wait(full + 8 * st, (gs / WS2_S) & 1);
    }
    const int it = s_item[gs % WS2_S];
    if (it < 0) break;
    const int k = it / GROUPS, grp = it % GROUPS;
    const int e = __ldg(ec_tab + 1 + 3 * k), beg = __ldg(ec_tab + 2 + 3 * k), n = __ldg(ec_tab + 3 + 3 * k);
    // N = the chunk's routes rounded up to 8 (was 16): wgmma work tracks the routes.
    switch ((n + 7) >> 3) {
#define WS_CASE(T) case T: ws2_item<G1, 8 * T>(smem, sbase, full, empty, gs, wg, wq, lane, ctid, k, grp, e, beg, n, gscale, pair_list, out); break;
#define WM_CASE(T) case T: ws2m_item<G1, 8 * T>(smem, sbase, full, empty, gs, wg, wq, lane, ctid, k, grp, e, beg, n, gscale, pair_list, out); break;
      WM_CASE(1) WM_CASE(2) WM_CASE(3) WS_CASE(4)  // <= 24 routes run on mma.sync
      WS_CASE(5) WS_CASE(6) WS_CASE(7)
      default: ws2_item<G1, 64>(smem, sbase, full, empty, gs, wg, wq, lane, ctid, k, grp, e, beg, n, gscale, pair_list, out);
#undef WS_CASE
#undef WM_CASE
    }
  }
}


// Chunk image of G1's activations: img[k][atom][row][128 B] = x[pair / 8] for the chunk's routes, in
// wgmma's 128B-swizzled K-major layout. grid (max chunks, 8): each block writes 8 of the 64 atoms.
__global__ void __launch_bounds__(256)
ws_gather_kernel(const __nv_bfloat16* __restrict__ x, const int* __restrict__ ec_tab,
                 const int* __restrict__ pair_list, uint8_t* __restrict__ img) {
  const int k = blockIdx.x;
  if (k >= __ldg(ec_tab)) return;
  const int beg = __ldg(ec_tab + 2 + 3 * k), n = __ldg(ec_tab + 3 + 3 * k), a0 = blockIdx.y * 8;
  for (int i = threadIdx.x; i < n * 64; i += 256) {
    const int row = i >> 6, atom = a0 + ((i >> 3) & 7), piece = i & 7;
    const int p = __ldg(pair_list + beg + row);
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(x + (size_t)(p >> 3) * 4096 + atom * 64 + piece * 8));
    *reinterpret_cast<uint4*>(img + (((size_t)k * 64 + atom) * 128 + row) * 128 + ((piece ^ (row & 7)) << 4)) = v;
  }
}

void ws_gather(torch::Tensor x, torch::Tensor ec_tab, torch::Tensor pair_list, torch::Tensor img, int64_t max_ec) {
  ws_gather_kernel<<<dim3((unsigned)max_ec, 8), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), ec_tab.data_ptr<int>(), pair_list.data_ptr<int>(),
      img.data_ptr<uint8_t>());
}

void moe_ws2(torch::Tensor wpk, torch::Tensor gs, torch::Tensor ximg, torch::Tensor ec_tab, torch::Tensor pair_list,
             torch::Tensor out, int64_t stage) {
  static int nsm = 0;
  if (!nsm) {
    cudaFuncSetAttribute(moe_ws2_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, WS2_SMEM);
    cudaFuncSetAttribute(moe_ws2_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, WS2_SMEM);
    nsm = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  }
  auto kern = stage == 1 ? moe_ws2_kernel<true> : moe_ws2_kernel<false>;
  kern<<<2 * nsm, 384, WS2_SMEM, at::cuda::getCurrentCUDAStream()>>>(
      wpk.data_ptr<uint8_t>(), gs.data_ptr<float>(), ximg.data_ptr<uint8_t>(), ec_tab.data_ptr<int>(),
      pair_list.data_ptr<int>(), reinterpret_cast<uint8_t*>(out.data_ptr()));
}

// ---- moe_ws4f: G1 and G2 of the 4-consumer-warpgroup kernel in one persistent launch (prefill sizes) ----
// Same weights and chunk images as moe_ws2, chunks of <= 128 routes. An item is (chunk, 256 output rows);
// G2 items of chunk k wait for done[k] == 32 (its G1 items). One CTA per SM, all resident, items run in
// increasing order, so every G1 item a G2 item waits on is already running or done.
constexpr int W4_S = 3;
constexpr int W4_STAGE = 2 * WS_XA + 2 * WS_WB;   // 51200 = 50 KB, 1024-aligned
constexpr int W4_EPI = 128 * 264 * 2;              // G2: [128 tok][264] bf16 (256 rows + pad); G1 uses 32 KB
constexpr int W4_SMEM = W4_S * W4_STAGE + W4_EPI + 2 * W4_S * 8 + 1024;

__device__ __forceinline__ void cons4_sync() { asm volatile("bar.sync 1, 512;" ::: "memory"); }

template <bool G1, int N>
__device__ __forceinline__ void w4_item(uint8_t* smem, uint32_t sbase, uint32_t full, uint32_t empty, int& gs,
                                        int wg, int wq, int lane, int ctid, int k, int gi, int e, int beg, int n,
                                        const float* __restrict__ gscale, const int* __restrict__ pair_list,
                                        uint8_t* __restrict__ out) {
  constexpr int NA = N / 2;
  const int g = lane >> 2, c = lane & 3;
  float acc[NA];
#pragma unroll
  for (int i = 0; i < NA; ++i) acc[i] = 0.f;
  uint32_t A[2][4][4];
  const int woff = 2 * WS_XA + (wg >> 1) * WS_WB + ((wg & 1) * 4 + wq) * UNIT;
#pragma unroll 1
  for (int kb = 0; kb < KC; ++kb, ++gs) {
    const int st = gs % W4_S;
    mbar_wait(full + 8 * st, (gs / W4_S) & 1);
    const uint32_t sb = sbase + st * W4_STAGE;
    const uint8_t* wu = smem + st * W4_STAGE + woff;
    const uint4 wa = *reinterpret_cast<const uint4*>(wu + lane * 16);
    const uint4 wb = *reinterpret_cast<const uint4*>(wu + 512 + lane * 16);
    const uint4 swv = *reinterpret_cast<const uint4*>(wu + 1024 + g * 16);  // lanes 4g..4g+3's words
    const uint32_t SWv[4] = {swv.x, swv.y, swv.z, swv.w};
    const uint32_t W0[4] = {wa.x, wa.y, wa.z, wa.w};
    const uint32_t W1[4] = {wb.x, wb.y, wb.z, wb.w};
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int w = 2 * h + p;
        const uint32_t sc = SWv[w];
        const uint32_t sL = sc & 0xF0F0F0F0u, sH = (sc & 0x0F0F0F0Fu) | 0x70707070u;
        const uint32_t sgl = prmt(sL, sH, 0x4040), sgl8 = prmt(sL, sH, 0x6262);
        const uint32_t sgh = prmt(sL, sH, 0x5151), sgh8 = prmt(sL, sH, 0x7373);
        const uint32_t w0 = W0[w], w1 = W1[w];
        uint32_t* a = A[h][2 * p];
        a[0] = bmul(deq<0>(w0), sgl); a[1] = bmul(deq<0>(w1), sgl8);
        a[2] = bmul(deq<1>(w0), sgl); a[3] = bmul(deq<1>(w1), sgl8);
        uint32_t* b = A[h][2 * p + 1];
        b[0] = bmul(deq<2>(w0), sgh); b[1] = bmul(deq<2>(w1), sgh8);
        b[2] = bmul(deq<3>(w0), sgh); b[3] = bmul(deq<3>(w1), sgh8);
      }
      wg_fence();
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int s = 4 * h + q;
        wsmma<N>(acc, A[h][q], wg_desc(sb + (s >> 2) * WS_XA + (s & 3) * 32));
      }
      wg_commit();
      wg_wait<1>();
      if (h == 0 && kb > 0 && lane == 0) mbar_arrive(empty + 8 * ((gs + W4_S - 1) % W4_S));
#pragma unroll
      for (int q = 0; q < 4; ++q)
#pragma unroll
        for (int i = 0; i < 4; ++i) keep_r(A[h ^ 1][q][i]);
    }
  }
  wg_wait<0>();
#pragma unroll
  for (int q = 0; q < 4; ++q)
#pragma unroll
    for (int i = 0; i < 4; ++i) keep_r(A[1][q][i]);
#pragma unroll
  for (int i = 0; i < NA; ++i) keep_f(acc[i]);
  if (lane == 0) mbar_arrive(empty + 8 * ((gs + W4_S - 1) % W4_S));
  const float gsc = gscale[e];
  uint8_t* epi = smem + W4_S * W4_STAGE;
  cons4_sync();
  if (G1) {
    uint8_t* hb = epi + (wg >> 1) * (128 * 128);  // group 2 gi + (wg >> 1): [128 rows][128 B], image layout
    const int u = (wg & 1) * 4 + wq;
#pragma unroll
    for (int j = 0; j < N / 8; ++j) {
#pragma unroll
      for (int v = 0; v < 2; ++v) {
        const int t = 8 * j + 2 * c + v;
        const float gt = marlin_out(acc[4 * j + v], gsc), up = marlin_out(acc[4 * j + 2 + v], gsc);
        *reinterpret_cast<__nv_bfloat16*>(hb + t * 128 + ((u ^ (t & 7)) << 4) + g * 2) =
            __float2bfloat16(silu_mul(gt, up));
      }
    }
    cons4_sync();
    for (int i = ctid; i < n * 16; i += 512) {
      const int hh = i >= n * 8, ii = i - hh * n * 8;
      uint8_t* dst = out + ((size_t)k * 64 + 2 * gi + hh) * WS_XA;
      *reinterpret_cast<uint4*>(dst + ii * 16) = *reinterpret_cast<const uint4*>(epi + hh * (128 * 128) + ii * 16);
    }
  } else {
    __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(epi);  // [N][264]
#pragma unroll
    for (int j = 0; j < N / 8; ++j) {
#pragma unroll
      for (int v = 0; v < 4; ++v) {
        const int rr = 64 * wg + 16 * wq + g + (v >> 1) * 8, t = 8 * j + 2 * c + (v & 1);
        yb[t * 264 + rr] = __float2bfloat16(marlin_out(acc[4 * j + v], gsc));
      }
    }
    cons4_sync();
    __nv_bfloat16* y = reinterpret_cast<__nv_bfloat16*>(out);
    for (int i = ctid; i < n * 32; i += 512) {
      const int t = i >> 5, pc = i & 31;
      const int p = __ldg(pair_list + beg + t);
      *reinterpret_cast<uint4*>(y + (size_t)p * 4096 + gi * 256 + pc * 8) =
          *reinterpret_cast<const uint4*>(yb + t * 264 + pc * 8);
    }
  }
}

__device__ __forceinline__ void w4f_signal(int* done, int k) {
  __threadfence();
  asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(done + k) : "memory");
}
__device__ __forceinline__ void w4f_wait(const int* done, int k, int need) {
  int v;
  while (true) {
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(done + k) : "memory");
    if (v >= need) break;
    __nanosleep(64);
  }
  asm volatile("fence.proxy.async.global;" ::: "memory");
}

__global__ void __launch_bounds__(640, 1)
moe_ws4f_kernel(const uint8_t* __restrict__ w13, const float* __restrict__ gs13, const uint8_t* __restrict__ w2,
                const float* __restrict__ gs2, const uint8_t* __restrict__ ximg, uint8_t* __restrict__ himg,
                const int* __restrict__ ec_tab, const int* __restrict__ pair_list, uint8_t* __restrict__ y,
                int* __restrict__ done) {
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
  const uint32_t full = sbase + W4_S * W4_STAGE + W4_EPI, empty = full + 8 * W4_S;
  const int warp = __shfl_sync(0xffffffffu, (int)threadIdx.x >> 5, 0), lane = threadIdx.x & 31;
  if (threadIdx.x == 0) {
    for (int s = 0; s < W4_S; ++s) {
      mbar_init(full + 8 * s, 1);
      mbar_init(empty + 8 * s, 16);
    }
  }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  __syncthreads();
  const int ec = __ldg(ec_tab);
  const int total1 = ec * 32, total = ec * 48;
  if (warp < 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;" ::: "memory");
    if (warp == 0 && lane == 0) {
      int gs = 0;
      for (int it = blockIdx.x; it < total; it += gridDim.x) {
        const bool g1 = it < total1;
        const int j = g1 ? it : it - total1;
        const int kk = g1 ? j >> 5 : j >> 4, gi = g1 ? j & 31 : j & 15;
        const int k = kk;
        const int e = __ldg(ec_tab + 1 + 3 * k), n = __ldg(ec_tab + 3 + 3 * k);
        const uint32_t xb = (uint32_t)((n + 15) & ~15) * 128;
        const uint8_t* wsrc0 = g1 ? w13 + (size_t)(e * 64 + 2 * gi) * KC * WS_WB
                                  : w2 + (size_t)(e * 32 + 2 * gi) * KC * WS_WB;
        const uint8_t* wsrc1 = wsrc0 + (size_t)KC * WS_WB;
        const uint8_t* xsrc = (g1 ? (const uint8_t*)ximg : (const uint8_t*)himg) + (size_t)k * 64 * WS_XA;
        for (int kb = 0; kb < KC; ++kb, ++gs) {
          const int st = gs % W4_S;
          if (gs >= W4_S) mbar_wait(empty + 8 * st, ((gs / W4_S) - 1) & 1);
          const uint32_t sb = sbase + st * W4_STAGE;
          mbar_expect(full + 8 * st, 2 * WS_WB + 2 * xb);
          bulk_load(sb + 2 * WS_XA, wsrc0 + (size_t)kb * WS_WB, WS_WB, full + 8 * st);
          bulk_load(sb + 2 * WS_XA + WS_WB, wsrc1 + (size_t)kb * WS_WB, WS_WB, full + 8 * st);
          if (!g1 && kb == 0) w4f_wait(done, k, 32);
          bulk_load(sb, xsrc + (size_t)(2 * kb) * WS_XA, xb, full + 8 * st);
          bulk_load(sb + WS_XA, xsrc + (size_t)(2 * kb + 1) * WS_XA, xb, full + 8 * st);
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;" ::: "memory");
  const int cw = warp - 4, wg = cw >> 2, wq = cw & 3, ctid = threadIdx.x - 128;
  int gs = 0;
  for (int it = blockIdx.x; it < total; it += gridDim.x) {
    const bool g1 = it < total1;
    const int j = g1 ? it : it - total1;
    const int kk = g1 ? j >> 5 : j >> 4, gi = g1 ? j & 31 : j & 15;
    const int k = kk;
    const int e = __ldg(ec_tab + 1 + 3 * k), beg = __ldg(ec_tab + 2 + 3 * k), n = __ldg(ec_tab + 3 + 3 * k);
    if (g1) {
      switch ((n + 15) >> 4) {
#define W4F_CASE(T) case T: w4_item<true, 16 * T>(smem, sbase, full, empty, gs, wg, wq, lane, ctid, k, gi, e, beg, n, gs13, pair_list, himg); break;
        W4F_CASE(1) W4F_CASE(2) W4F_CASE(3) W4F_CASE(4) W4F_CASE(5) W4F_CASE(6) W4F_CASE(7)
        default: w4_item<true, 128>(smem, sbase, full, empty, gs, wg, wq, lane, ctid, k, gi, e, beg, n, gs13, pair_list, himg);
#undef W4F_CASE
      }
      // This item's image stores, then one release for the whole CTA.
      asm volatile("fence.proxy.async.global;" ::: "memory");
      cons4_sync();
      if (ctid == 0) w4f_signal(done, k);
    } else {
      switch ((n + 15) >> 4) {
#define W4F_CASE(T) case T: w4_item<false, 16 * T>(smem, sbase, full, empty, gs, wg, wq, lane, ctid, k, gi, e, beg, n, gs2, pair_list, y); break;
        W4F_CASE(1) W4F_CASE(2) W4F_CASE(3) W4F_CASE(4) W4F_CASE(5) W4F_CASE(6) W4F_CASE(7)
        default: w4_item<false, 128>(smem, sbase, full, empty, gs, wg, wq, lane, ctid, k, gi, e, beg, n, gs2, pair_list, y);
#undef W4F_CASE
      }
    }
  }
}

void moe_ws4f(torch::Tensor w13, torch::Tensor gs13, torch::Tensor w2, torch::Tensor gs2, torch::Tensor ximg,
              torch::Tensor himg, torch::Tensor ec_tab, torch::Tensor pair_list, torch::Tensor y, torch::Tensor done) {
  static int nsm = 0;
  if (!nsm) {
    cudaFuncSetAttribute(moe_ws4f_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, W4_SMEM);
    nsm = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  }
  moe_ws4f_kernel<<<nsm, 640, W4_SMEM, at::cuda::getCurrentCUDAStream()>>>(
      w13.data_ptr<uint8_t>(), gs13.data_ptr<float>(), w2.data_ptr<uint8_t>(), gs2.data_ptr<float>(),
      ximg.data_ptr<uint8_t>(), himg.data_ptr<uint8_t>(), ec_tab.data_ptr<int>(), pair_list.data_ptr<int>(),
      reinterpret_cast<uint8_t*>(y.data_ptr()), done.data_ptr<int>());
}
"""


def _wsmma_specs() -> str:
    """wgmma m64nNk16 RS (bf16, f32 accumulate) for the N moe_ws2 and moe_ws4f use."""
    out = []
    for n in sorted(set(range(32, 65, 8)) | set(range(16, 129, 16))):
        r = n // 2
        regs = ",".join(f"%{i}" for i in range(r))
        outs = ", ".join(f'"+f"(d[{i}])' for i in range(r))
        out.append(
            f"template <> __device__ __forceinline__ void wsmma<{n}>(float* d, const uint32_t* a, uint64_t desc) {{\n"
            f'  asm volatile("{{\\n .reg .pred p;\\n setp.ne.b32 p, %{r + 5}, 0;\\n"\n'
            f'      "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, {{%{r},%{r + 1},%{r + 2},%{r + 3}}}, %{r + 4}, p, 1, 1, 0;\\n}}"\n'
            f"      : {outs}\n"
            f'      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));\n}}\n'
        )
    return "".join(out)


_CPP_DECLS = """
void moe_route(torch::Tensor topk, torch::Tensor pair_list, torch::Tensor ec_tab, int64_t start, int64_t count, int64_t T);
void moe_finalize(torch::Tensor y, torch::Tensor topk, torch::Tensor tw, torch::Tensor normw, torch::Tensor out, int64_t start, int64_t count, double eps);
void ws_gather(torch::Tensor x, torch::Tensor ec_tab, torch::Tensor pair_list, torch::Tensor img, int64_t max_ec);
void moe_ws2(torch::Tensor wpk, torch::Tensor gs, torch::Tensor ximg, torch::Tensor ec_tab, torch::Tensor pair_list, torch::Tensor out, int64_t stage);
void moe_ws4f(torch::Tensor w13, torch::Tensor gs13, torch::Tensor w2, torch::Tensor gs2, torch::Tensor ximg, torch::Tensor himg, torch::Tensor ec_tab, torch::Tensor pair_list, torch::Tensor y, torch::Tensor done);
"""

_ext = None
_build_thread: Optional[threading.Thread] = None
_build_guard = threading.Lock()
_self_tested = False
_disabled = False
_scratch: dict = {}


def _build() -> None:
    """Compile the extension. A flock lets one rank at a time into load_inline: torch only guards the
    ninja step, and ranks rewriting the same source files beforehand can truncate them under a running
    nvcc. The first rank builds; the others then find the library and load it. The lock is released
    by the kernel if a rank dies, so it cannot go stale."""
    global _ext
    source = _CUDA_A + _wsmma_specs() + _CUDA_B
    name = "muse_w4a16_" + hashlib.sha1(source.encode()).hexdigest()[:12]
    try:
        from torch.utils.cpp_extension import load_inline

        with open(os.path.join(tempfile.gettempdir(), name + ".lock"), "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            _ext = load_inline(
                name=name,
                cpp_sources=_CPP_DECLS,
                cuda_sources=source,
                functions=["moe_route", "moe_finalize", "ws_gather", "moe_ws2", "moe_ws4f"],
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
                verbose=False,
            )
    except Exception as e:  # any failure leaves every layer on Marlin
        logger.warning("muse_w4a16: build failed, staying on Marlin: %r", e)


def start_build() -> None:
    """Start compiling behind weight loading (idempotent). Hopper only."""
    global _build_thread
    with _build_guard:
        if _build_thread is None and torch.cuda.get_device_capability() == (9, 0):
            _build_thread = threading.Thread(target=_build, name="muse_w4a16_build", daemon=True)
            _build_thread.start()


def _wait_ext():
    start_build()
    if _build_thread is not None:
        _build_thread.join()
    return _ext


# Bit positions, per slot, of a code's bits 0-2 (magnitude) and 3 (sign), low element then high
# element; see deq<SLOT> in the CUDA source.
_SLOT_BITS = (
    ((6, 7, 8, 15), (22, 23, 24, 31)),
    ((3, 4, 5, 12), (19, 20, 21, 28)),
    ((0, 1, 2, 14), (16, 17, 18, 30)),
    ((25, 26, 27, 13), (9, 10, 11, 29)),
)


def _k_perm(device) -> torch.Tensor:
    """k order within a 128-k unit: packed position 32c + 4s + j holds k 16s + 2c + (j & 1) + 8 (j >> 1),
    so lane c's deq slots for word s / 2 are exactly wgmma's A fragment for k16 step s."""
    pos = torch.arange(128)
    c, s, j = pos >> 5, (pos >> 2) & 7, pos & 3
    return (16 * s + 2 * c + (j & 1) + 8 * (j >> 1)).to(device)


def _scale_lut(device) -> torch.Tensor:
    """E4M3 byte -> nibble-swapped E5M3 byte, a lossless re-encoding covering E4M3's subnormals, whose
    bf16 the kernels build with two masks and a byte permute (value x 2^106). 0 maps to anything: _pack
    clears the codes of zero-scale blocks, which is the same value 0."""
    lut = [0] * 256
    for b in range(1, 127):
        e, m = b >> 3, b & 7
        if e == 0:  # m * 2^-9 = 1.xxx * 2^(top - 9)
            top = m.bit_length() - 1
            e, m = top - 2, (m << (3 - top)) & 7
        byte = ((e + SCALE_EXP_OFFSET) << 3) | m
        lut[b] = ((byte << 4) | (byte >> 4)) & 0xFF
    return torch.tensor(lut, dtype=torch.uint8, device=device)


def _pack(w: torch.Tensor, sf: torch.Tensor, rows: Optional[torch.Tensor]) -> torch.Tensor:
    """uint8 [E, R, K/2] + e4m3 [E, R, K/16] -> uint8 [E, R/128, K/128, 8, 1152]: each item's 128-k
    step is 8 contiguous units. Same NVFP4 codes and scales, reordered; one expert at a time, to bound
    the temporaries. In each lane's 32 elements, word i holds codes 8i..8i+7, code 8i + 2s + h in slot
    s, half h (_SLOT_BITS)."""
    e, r, kb = w.shape
    mt, kc = r // 16, kb // 64
    perm, lut = _k_perm(w.device), _scale_lut(w.device)
    out = torch.empty((e, mt // 8, kc, 8, 1152), dtype=torch.uint8, device=w.device)
    for i in range(e):
        p = (w[i] if rows is None else w[i][rows]).to(torch.int32)
        s = (sf[i] if rows is None else sf[i][rows]).view(torch.uint8)
        codes = torch.stack((p & 15, p >> 4), dim=-1).view(r, kb // 8, 16)
        codes = codes * (s != 0).to(torch.int32).unsqueeze(-1)
        codes = codes.view(r, kc, 128)[:, :, perm].reshape(r, kb // 4, 8)
        word = torch.zeros((r, kb // 4), dtype=torch.int64, device=w.device)
        for slot in range(4):
            for h in range(2):
                c = codes[..., 2 * slot + h].to(torch.int64)
                for bit, pos in enumerate(_SLOT_BITS[slot][h]):
                    word |= ((c >> bit) & 1) << pos
        word = torch.where(word >= 2**31, word - 2**32, word)
        wb = word.to(torch.int32).view(torch.uint8).view(r, kb)  # little-endian words back to bytes
        wu = wb.view(mt, 2, 8, kc, 4, 16).permute(0, 3, 1, 2, 4, 5).reshape(mt, kc, 1024)
        su = lut[s.long()].view(mt, 2, 8, kc, 4, 2).permute(0, 3, 2, 4, 1, 5).reshape(mt, kc, 128)
        out[i, ..., :1024] = wu.view(mt // 8, 8, kc, 1024).permute(0, 2, 1, 3)
        out[i, ..., 1024:] = su.view(mt // 8, 8, kc, 128).permute(0, 2, 1, 3)
    return out


def _gate_up_rows(device) -> torch.Tensor:
    """G1's row order: 16-row unit m holds gate rows of channels 8m .. 8m + 7, then their up rows, so
    each lane forms silu * up in registers."""
    p = torch.arange(2 * INTERMEDIATE, device=device)
    return (p // 16) * 8 + (p % 8) + (p % 16 >= 8).long() * INTERMEDIATE


def _scales_ok(sf: torch.Tensor) -> bool:
    b = sf.view(torch.uint8)
    return bool((b < 0x7F).all())  # no sign bit, no NaN


def _global_scale(scale: torch.Tensor) -> torch.Tensor:
    """Marlin's global scale: one per expert, rounded to bf16. Gate and up share the gate's, as in
    ModelOptNvFp4FusedMoEMethod; the post-expert norm cancels the gain that gives the up half."""
    gate = scale if scale.dim() == 1 else scale[:, 0]
    return (gate.to(torch.bfloat16).float() * SCALE_SHIFT).contiguous()


def _get_scratch(device) -> SimpleNamespace:
    """moe_ws2's fixed buffers (224 MB). One forward stream runs the experts, so layers can share them,
    and fixed addresses keep captured graphs small."""
    s = _scratch.get(device)
    if s is None:
        s = SimpleNamespace(
            ximg=torch.empty((WS2_MAX_EC, 64, 128, 128), dtype=torch.uint8, device=device),
            himg=torch.empty((WS2_MAX_EC, 64, 128, 128), dtype=torch.uint8, device=device),
            y=torch.empty((WS2_MAX_TOKENS * TOP_K, HIDDEN), dtype=torch.bfloat16, device=device),
            pairs=torch.empty((WS2_MAX_TOKENS * TOP_K,), dtype=torch.int32, device=device),
            ec_tab=torch.empty((3 + 3 * MAXEC,), dtype=torch.int32, device=device),
        )
        _scratch[device] = s
    return s


@triton.jit
def _chunk_table_kernel(sorted_ptr, expert_ptr, npad_ptr, ec_ptr, num_valid, BT: tl.constexpr, NBP: tl.constexpr):
    """Chunk table from moe_align_block_size(block BT): one entry (expert, first row, live routes) per
    block of a local expert, compacted past the blocks of non-local routes (expert -1); ec[0] = count."""
    b = tl.program_id(0)
    nblk = tl.load(npad_ptr) // BT
    j = tl.arange(0, NBP)
    ej = tl.load(expert_ptr + j, mask=j < nblk, other=-1)
    if b == 0:
        tl.store(ec_ptr, tl.sum((ej >= 0).to(tl.int32), axis=0))
    if b >= nblk:
        return
    e = tl.load(expert_ptr + b)
    if e < 0:
        return
    slot = tl.sum(((ej >= 0) & (j < b)).to(tl.int32), axis=0)
    ids = tl.load(sorted_ptr + b * BT + tl.arange(0, BT))
    n = tl.sum((ids < num_valid).to(tl.int32), axis=0)
    tl.store(ec_ptr + 1 + 3 * slot, e)
    tl.store(ec_ptr + 2 + 3 * slot, b * BT)
    tl.store(ec_ptr + 3 + 3 * slot, n)


def _expert_outputs(bank: SimpleNamespace, x: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """y [routes, H]: rows of this GPU's routes only, the rest are not written. ids: int32 global."""
    m = x.shape[0]
    routes = m * TOP_K
    if m <= WS2_MAX_TOKENS:
        s = _get_scratch(x.device)
        max_ec = min(triton.cdiv(routes, WS2_BN) + bank.count, bank.count * triton.cdiv(m, WS2_BN), WS2_MAX_EC)
        _ext.moe_route(ids, s.pairs, s.ec_tab, bank.start, bank.count, WS2_BN)
        _ext.ws_gather(x, s.ec_tab, s.pairs, s.ximg, max_ec)
        _ext.moe_ws2(bank.w13, bank.gs13, s.ximg, s.ec_tab, s.pairs, s.himg, 1)
        _ext.moe_ws2(bank.w2, bank.gs2, s.himg, s.ec_tab, s.pairs, s.y, 2)
        return s.y
    from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size

    local_ids = bank.expert_map[ids].contiguous()
    sorted_ids, block_experts, n_padded = moe_align_block_size(local_ids, WS4_BN, bank.global_experts)
    nb = sorted_ids.shape[0] // WS4_BN
    ec_tab = torch.empty((1 + 3 * nb,), device=x.device, dtype=torch.int32)
    _chunk_table_kernel[(nb,)](
        sorted_ids, block_experts, n_padded, ec_tab, routes, BT=WS4_BN, NBP=triton.next_power_of_2(nb), num_warps=4
    )
    # Chunks of this GPU's experts: sum over experts of ceil(n_e / 128), each n_e <= m.
    max_ec = min(nb, triton.cdiv(routes, WS4_BN) + bank.count, bank.count * triton.cdiv(m, WS4_BN))
    ximg = torch.empty((max_ec, 64, 128, 128), device=x.device, dtype=torch.uint8)
    himg = torch.empty_like(ximg)
    y = torch.empty((routes, HIDDEN), device=x.device, dtype=torch.bfloat16)
    done = torch.zeros((max_ec,), device=x.device, dtype=torch.int32)
    pairs = sorted_ids.to(torch.int32)
    _ext.ws_gather(x, ec_tab, pairs, ximg, max_ec)
    _ext.moe_ws4f(bank.w13, bank.gs13, bank.w2, bank.gs2, ximg, himg, ec_tab, pairs, y, done)
    return y


def _finalize(bank, y, ids, tw, norm_w, eps) -> torch.Tensor:
    out = torch.empty((ids.shape[0], HIDDEN), device=y.device, dtype=torch.bfloat16)
    _ext.moe_finalize(y, ids, tw, norm_w, out, bank.start, bank.count, eps)
    return out


def _self_test(layer, bank: SimpleNamespace, gate_scale: torch.Tensor) -> bool:
    """Compare against stock's own Marlin path on this layer's first 8 experts, before the raw weights
    go. Routes are spread over those 8 experts and 4 non-local ones."""
    from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import (
        fused_post_expert_norm_weighted_sum,
    )
    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts
    from sglang.srt.layers.quantization.marlin_utils_fp4 import (
        prepare_moe_nvfp4_layer_for_marlin,
    )

    n, dev, start = 8, layer.gate_up_proj.device, bank.start
    ref = SimpleNamespace(
        quant_config=SimpleNamespace(group_size=16),
        moe_runner_config=SimpleNamespace(is_gated=True),
        intermediate_size_per_partition=INTERMEDIATE,
        params_dtype=torch.bfloat16,
        w13_weight=layer.gate_up_proj.data[:n].contiguous(),
        w2_weight=layer.down_proj.data[:n].contiguous(),
        w13_weight_scale=layer.gate_up_proj_weight_scale.data[:n].contiguous(),
        w2_weight_scale=layer.down_proj_weight_scale.data[:n].contiguous(),
        w13_weight_scale_2=gate_scale[:n].contiguous(),
        w2_weight_scale_2=layer.down_proj_weight_scale_2.data[:n].contiguous(),
    )
    prepare_moe_nvfp4_layer_for_marlin(ref)
    ref.num_local_experts, ref.global_num_experts = n, bank.global_experts
    ref._expert_map = torch.full((bank.global_experts,), -1, dtype=torch.int32, device=dev)
    ref._expert_map[start : start + n] = torch.arange(n, dtype=torch.int32, device=dev)
    pool = torch.tensor(
        [start + i for i in range(n)] + [(start + bank.count + i) % bank.global_experts for i in range(4)],
        dtype=torch.int32,
        device=dev,
    )
    gen = torch.Generator(device=dev).manual_seed(1234)
    norm_w = torch.ones(HIDDEN, dtype=torch.bfloat16, device=dev)
    for m in SELF_TEST_TOKENS:
        # Weight loading runs under set_default_torch_dtype(bf16), so every dtype here is explicit.
        x = torch.randn((m, HIDDEN), device=dev, generator=gen, dtype=torch.float32).to(torch.bfloat16)
        ids = pool[torch.rand((m, pool.numel()), device=dev, generator=gen, dtype=torch.float32).argsort(dim=1)[:, :TOP_K]].contiguous()
        tw = torch.rand((m, TOP_K), device=dev, generator=gen, dtype=torch.float32).contiguous()
        y_ref, local = MuseSpark1xFp4Experts._marlin_expert_outputs(ref, x, tw, ids)
        out_ref = fused_post_expert_norm_weighted_sum(
            y_ref, tw, norm_weight=norm_w, eps=1e-8, weight_first=True, slot_expert_ids=local
        )
        y = _expert_outputs(bank, x, ids)[: m * TOP_K].view(m, TOP_K, HIDDEN)
        out = _finalize(bank, y, ids, tw, norm_w, 1e-8)
        mine = local >= 0
        a, b = y[mine].float(), y_ref[mine].float()
        y_err = float((a - b).norm() / b.norm())
        out_err = float((out.float() - out_ref.float()).norm() / out_ref.float().norm())
        logger.info(
            "muse_w4a16: self-test tokens=%d y rel err %.3e (%.3e of elements differ), out rel err %.3e (%.3e differ)",
            m, y_err, float((a != b).float().mean()), out_err, float((out != out_ref).float().mean()),
        )  # fmt: skip
        if not (y_err < SELF_TEST_MAX_ERR and out_err < SELF_TEST_MAX_ERR):  # also catches NaN
            return False
    return True


@torch.no_grad()
def try_bind(layer) -> bool:
    """Replace a layer's raw NVFP4 parameters with the kernels' layout, or leave them for Marlin."""
    global _self_tested, _disabled
    if _disabled or not _eligible(layer) or _wait_ext() is None:
        return False
    # The packed tensors (scales inside) cannot reuse the blocks of the freed raw ones, which Marlin's
    # same-sized outputs do, so hand the previous layer's raw blocks back or both copies stay reserved.
    torch.cuda.empty_cache()
    w13, w2 = layer.gate_up_proj.data, layer.down_proj.data
    sf13, sf2 = layer.gate_up_proj_weight_scale.data, layer.down_proj_weight_scale.data
    if not (_scales_ok(sf13) and _scales_ok(sf2)):
        logger.warning("muse_w4a16: scales not representable, layer stays on Marlin")
        return False
    scale13 = layer.gate_up_proj_weight_scale_2.data
    bank = SimpleNamespace(
        w13=_pack(w13, sf13, _gate_up_rows(w13.device)),
        w2=_pack(w2, sf2, None),
        gs13=_global_scale(scale13),
        gs2=_global_scale(layer.down_proj_weight_scale_2.data),
        expert_map=layer._expert_map,
        start=layer.local_expert_offset,
        count=layer.num_local_experts,
        global_experts=layer.global_num_experts,
    )
    _get_scratch(w13.device)
    if not _self_tested:
        try:
            passed = _self_test(layer, bank, scale13 if scale13.dim() == 1 else scale13[:, 0])
        except Exception as e:
            logger.warning("muse_w4a16: self-test error: %r", e, exc_info=True)
            passed = False
        if not passed:
            logger.warning("muse_w4a16: self-test failed, staying on Marlin")
            _disabled = True
            return False
        _self_tested = True
    layer.w4a16_bank = bank
    for name in (
        "gate_up_proj",
        "down_proj",
        "gate_up_proj_weight_scale",
        "down_proj_weight_scale",
        "gate_up_proj_weight_scale_2",
        "down_proj_weight_scale_2",
    ):
        del layer._parameters[name]
    return True


def _eligible(layer) -> bool:
    return (
        layer.use_marlin
        and layer.top_k == TOP_K
        and layer.hidden_size == HIDDEN
        and layer.intermediate_size_per_partition == INTERMEDIATE
        and layer.num_local_experts <= MAX_LOCAL_EXPERTS
        and layer._expert_map is not None
        and layer.params_dtype == torch.bfloat16
        and layer.moe_runner_config.is_gated
        and layer.quant_config.group_size == 16
    )


def forward_experts(layer, x: torch.Tensor, topk_scores: torch.Tensor, topk_ids: torch.Tensor) -> torch.Tensor:
    """Sum over this GPU's routes of weight * rmsnorm(expert(x) * norm_w): _forward_marlin's result."""
    m = x.shape[0]
    if m == 0:
        return x.new_zeros((0, HIDDEN))
    bank = layer.w4a16_bank
    x = x.contiguous()
    ids = topk_ids.to(torch.int32).contiguous()
    tw = topk_scores.to(torch.float32).contiguous()
    y = _expert_outputs(bank, x, ids)
    if not layer._post_expert_norm_weight_first:
        from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import (
            fused_post_expert_norm_weighted_sum,
        )

        return fused_post_expert_norm_weighted_sum(
            y[: m * TOP_K].view(m, TOP_K, HIDDEN),
            topk_scores,
            norm_weight=layer._post_expert_norm_weight,
            eps=layer._post_expert_norm_eps,
            weight_first=False,
            slot_expert_ids=bank.expert_map[ids],
        )
    return _finalize(bank, y, ids, tw, layer._post_expert_norm_weight, layer._post_expert_norm_eps)
