# okc: problem=muse_decode_layer
# 2101-dfix (coder-dfix): 1715 + T = 1 fused path: the pooler waits (pdl 1, griddepcontrol.wait) for router_kb, which writes h / zeroes pss after its early trigger (PDL race, judge job bdc3abd975de4fd5)
# 2033-otbf1t1 (coder-dgaps): T <= 8 attention boundary fused into ot (row partials) + router_kb (one kernel / PDL hop fewer)
# Portions adapted from https://github.com/alygg77/okc-muse-spark-kernels (Apache-2.0, (c) alygg77; on vjeux/okc-2026, Apache-2.0); modified (projection routes, coder-layer14).
# Portions adapted from https://github.com/keell0renz/muse-open-kernel-challenge (Apache-2.0, (c) keell0renz; it contains vjeux/okc-2026 and Madhavan113/ParadigmKernelChallenge code, Apache-2.0); modified.
# ---- Third-party notice: the NathenFernandes routes (qbig / olayer / rl) are derived from
# https://github.com/NathenFernandes/muse-bf16-proj, used under the MIT License below:
# MIT License
#
# Copyright (c) 2026 Nathen Fernandes
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
# ---- end of third-party notice
"""Muse Spark Open decode layer on H200 (sm_90a): one transformer layer step for T = batch x q_len tokens.

kernel_fn: qkv projection -> gated attention (also writes the new K / V rows) -> o projection -> attention residual +
pre-FFN RMS norm ("boundary") -> router + pooler + pre-expert norm -> MoE over the 32 local experts (NVFP4) ->
unpooler -> FFN residual + the next layer's pre-attention norm. Returns (next-layer input BF16, residual stream FP32,
top-8 expert ids).

Design
- Every stage is a custom kernel; consecutive kernels overlap through PDL (programmatic dependent launch: each kernel
  prefetches its weights, then griddepcontrol.wait-s for its producer). Routing runs on a side stream where it can
  overlap the pooler.
- Dense BF16 weights are stored losslessly as 12-bit codes plus exact escape lists (proj_xs / pr12 / pm kernels) when
  the encoding is exact for the given weights; otherwise plain BF16 kernels / cuBLAS are used. NVFP4 MoE weights are
  repacked (6-bit scale planes where lossless); nothing is stored at lower precision.
- T >= 33 boundary / routing kernels discard (L2) rows that are dead after their last read.
- prepare() packs weights and compiles every extension (in parallel); kernel_fn allocates only its outputs and
  scratch, so it is CUDA-graph capturable.

Dispatch by T (s = sliding-window layer, f = full layer)
  stage        T=1               2..8               9..32             33..64      65..128              129..256      >256
  qkv          cgemv (alygg77)   xs (2..4) / pr12   pr12              cuBLAS (a)  WS GEMM (proj_ws)    WS GEMM       cuBLAS
                                                                                  T=128: qbig          T=256: pinned cuBLASLt
  attention    (see the attention section: per-shape kernels, FA3 fallback for other page sizes / q_len)
  o            s: ot, f: xs      s: ot, f: xs       ot                cuBLAS (a)  WS GEMM              WS GEMM       cuBLAS
                                                                                  T=128: olayer        T=256: rl
  boundary     8-CTA cluster per row (boundary8p)                     row kernels (boundary_row / _row1k)
  router +     T <= 8: FP32 router_kx, route_k (side stream); pooler proj_xs + pre-expert norm
  pooler       9..32: router proj_small + route_k (side stream); pooler pr12w with the pre-expert norm fused
               65..128 and sliding 256: WS router GEMM + route1w (side stream), WS pooler GEMM + nscat1w
               otherwise (33..64, 129..256, > 256): pooler + router hi / lo as one cuBLAS GEMM + route_norm_comb*
  MoE          moe_d1h           moe_gemm x2 + moe_norm_sum           (2..64)     moe_ws x2 (routed by the router kernels)  route + gather + moe_ws
  unpooler     fused in          xs (1/8 slice)     pr12w             cuBLAS (a)  pm                   WS GEMM       cuBLAS
               unpool_ffn_y
  (a) T 33..40: qkv pr12<40>, o ot<40>, unpooler pr12w<40> (one launch each; T 41..64 cuBLAS)
History: git log and notes/experiments.md (records 981-bp, 1114-f1k, 1117-slim, 1153-pxs, 1223-ket3, 1155-erw2; cleaned from 1155 by
tools/dbg/clean-layer_p and tools/dbg/clean-layer2_p).
"""
import ctypes as C
import threading as _KThreading
import hashlib
import warnings
from typing import TypedDict
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.cpp_extension import load_inline
from sgl_kernel.flash_attn import flash_attn_with_kvcache
from sglang.kernels.ops.muse_spark_v12.fused_norm_gate import FusedRMSNormGate
from sglang.srt.layers.muse_spark_layers import MuseSpark1xRMSNorm
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl

class Weights(TypedDict):
    qkv_gate: torch.Tensor
    o: torch.Tensor
    attn_residual_gate: torch.Tensor
    pre_ffn_norm: torch.Tensor
    router: torch.Tensor
    router_bias: torch.Tensor
    pooler: torch.Tensor
    pre_expert_norm: torch.Tensor
    w13: torch.Tensor
    w13_sf: torch.Tensor
    w13_gs: torch.Tensor
    w2: torch.Tensor
    w2_sf: torch.Tensor
    w2_gs: torch.Tensor
    post_expert_norm: torch.Tensor
    unpooler: torch.Tensor
    post_ffn_norm: torch.Tensor
    ffn_residual_gate: torch.Tensor
    next_pre_attn_norm: torch.Tensor

class Config(TypedDict):
    batch: int
    q_len: int
    tokens: int
    hidden: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    page_size: int
    window: int
    rope_theta: float
    qk_scale_factor: float
    sm_scale: float
    kv_scale: float
    n_experts: int
    top_k: int
    local_experts: int

class Inputs(TypedDict):
    stream: torch.Tensor
    attn_input: torch.Tensor
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    positions: torch.Tensor
    cache_loc: torch.Tensor
    cache_seqlens: torch.Tensor
    cu_seqlens_q: torch.Tensor
    scheduler_metadata: torch.Tensor | None
    k_scale: torch.Tensor
    v_scale: torch.Tensor
    page_table: torch.Tensor
    seq_lens: torch.Tensor
    local_start: torch.Tensor
    config: Config

# ==== MoE over the 32 local experts (NVFP4 W13 / W2, BF16 activations, FP32 accumulation) ====
# CUDA_SRC: routing helpers + the T 2..64 path (moe_gemm GEMM1 / GEMM2 persistent kernels, moe_norm_sum);
# WS_SRC: the T > 64 warp-specialized TMA + wgmma path; D1F_SRC: the fused T = 1 kernel. One extension.
CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <type_traits>
namespace MOE_NS {
#define WS_G2F 1
#define WS_G2FOFF 8840
#define WS_G2FN 128
#define S6G1 1
#define S6G2 1
#define HOTL 8
#define LPT 1
#define CLAIMH 10
#define G1W 3
#define G1X 1
#define PUBR 1
#define PT_OFF (MAXCH + 4)
#define PT_WORDS (33 + 128)
__device__ __forceinline__ unsigned ld_relaxed_u32(const unsigned* p) {
  unsigned v; asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void st_relaxed_u32(unsigned* p, unsigned v) {
  asm volatile("st.relaxed.gpu.global.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
#define YEMPTY 0xFFFFFFFFu
__device__ __forceinline__ uint32_t ycanon(uint32_t w) { return w == YEMPTY ? 0x7FFF7FFFu : w; }
__device__ __forceinline__ uint4 ld_relaxed_v4(const void* p) {
  uint4 v;
  asm volatile("ld.relaxed.gpu.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_relaxed_v4(void* p, uint4 v) {
  asm volatile("st.relaxed.gpu.global.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
#define XPF 0
#define XPFB 1024
#define EWPF 0
#define EWPFW 1
#define EWPF2 1
#define EWPF2M 1
#define EWPF2V 0
#define EWPF2G 3
#define EWPFG 3
#define EWPFM 3
#define EWPFN 2
#define UNITS 16
#define DYNQ 1
#define SIGT 96
#define SMEPI 0
#define SMEPIV 1
#define SMEPIM 12
#define SMEPITM 4
#define SMNTL 0
#define CHUNKDEP 1
#define IPF 0
#define HRS1 2
#define HRX1 4
#define HRS2 2
#define HRX2 4
#define HUNR 2
#define SLOT 1024
#define NE_MAX 32
#define MAXCH 1024
#define KDIM 4096
#define GROUPS (KDIM / 64)
#define WARPS 4
#define GPW (GROUPS / WARPS)
__device__ __forceinline__ uint32_t lanemask_lt() {
  uint32_t m; asm("mov.u32 %0, %%lanemask_lt;" : "=r"(m)); return m;
}
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t bmul_lo(uint32_t a, uint32_t s2) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&s2)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul_hi(uint32_t a, uint32_t s2) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&s2)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t ldg32_stream(const uint32_t* p) {
  uint32_t r;
  asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(r) : "l"(p));
  return r;
}
template <bool G1>
__device__ __forceinline__ uint4 ldx(const uint4* p) {
  if (G1) {
    return __ldca(p);
  }
  return __ldca(p);
}
__device__ __forceinline__ uint4 ldg_w4(const uint4* p) {   // weak load: ptxas keeps it before griddepcontrol.wait
  uint4 r;
  asm volatile("ld.global.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ uint32_t ldg_w32(const uint32_t* p) {
  uint32_t r;
  asm volatile("ld.global.L1::no_allocate.u32 %0, [%1];" : "=r"(r) : "l"(p));
  return r;
}
__device__ __forceinline__ uint4 ldg_stream(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
struct Routing {
  int cnt[NE_MAX];
  int off[NE_MAX];
  int wcnt[WARPS][NE_MAX];
  int total_chunks;
  int chunk_d[MAXCH];
};
#define CH_SET(R_, idx, e_, c_, slot_, pc_) ((R_).chunk_d[idx] = (e_) | ((slot_) << 5) | ((pc_) << 18))
#define CD_E(d) ((int)((d) & 31))
#define CD_SLOT(d) ((int)(((d) >> 5) & 8191))
#define CD_PC(d) ((int)(((d) >> 18) & 63))
#define SBASE(e_, pb_) (pb_)
__device__ __forceinline__ uint32_t key_mask(int k, const uint32_t (&bm)[5], uint32_t vm) {
  uint32_t m = vm;
#pragma unroll
  for (int b = 0; b < 5; ++b) m &= ((k >> b) & 1) ? bm[b] : ~bm[b];
  return m;
}
#define RB_MAX 24
struct NoHook { __device__ __forceinline__ void operator()(int (*)[NE_MAX]) const {} };
// Counting sort of the (token, k) routes by local expert, in CHUNK-route chunks per expert, done redundantly by every
// CTA that needs it (no extra launch); hooks let callers overlap prefetches with the scan.
template <int CHUNK, bool SORT, int RB, int NW = WARPS, class HPre = NoHook, class HPost1 = NoHook, class HPost2 = NoHook>
__device__ void route(Routing& R, int (*wc)[NE_MAX], const int* __restrict__ ids, int L, int ls, int ne, int* sorted_token, int* pos_out,
                      unsigned long long* sfp = nullptr, HPre hpre = HPre(), HPost1 hpost1 = HPost1(), HPost2 hpost2 = HPost2()) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (L == 8) {
    if (warp == 0) {
      const int key = lane < 8 ? __ldcg(ids + lane) - ls : -1;
      const bool valid = (unsigned)key < (unsigned)ne;
      const uint32_t vm = __ballot_sync(0xffffffffu, valid);
      const int slot = __popc(vm & lanemask_lt());
      R.cnt[lane] = 0; R.off[lane] = 0;
      __syncwarp();
      if (valid) {
        R.cnt[key] = 1; R.off[key] = slot;
        CH_SET(R, slot, key, 0, slot, 1);
        if (SORT) sorted_token[slot] = 0;
      }
      if (SORT && pos_out && lane < 8) st_relaxed_u32(reinterpret_cast<unsigned*>(pos_out + lane), valid ? (unsigned)slot : (unsigned)-2);
      if (lane == 0) R.total_chunks = __popc(vm);
    }
    __syncthreads();
    return;
  }
  const int nb = (L + 31) >> 5;
  const int b0 = warp * nb / NW, nbw = (warp + 1) * nb / NW - b0;
  const int nbmax = (nb + NW - 1) / NW;
  int key[RB];
  if constexpr (RB <= 4) {
#pragma unroll
    for (int k = 0; k < RB; ++k) key[k] = k < nbmax ? __ldcg(ids + min((b0 + k) * 32 + lane, L - 1)) : 0;
    hpre(wc);
#pragma unroll
    for (int k = 0; k < RB; ++k) { const int i = (b0 + k) * 32 + lane; key[k] = (k < nbw && i < L) ? key[k] - ls : -1; }
  } else {
#pragma unroll
  for (int k = 0; k < RB; ++k) {
    if (k >= nbmax) break;
    const int i = (b0 + k) * 32 + lane;
    const int v = __ldcg(ids + min(i, L - 1)) - ls;
    key[k] = (k < nbw && i < L) ? v : -1;
  }
  }
  int cnt = 0;
  int rk[RB], ck[RB];
#pragma unroll
  for (int k = 0; k < RB; ++k) {
    if (k >= nbmax) break;
    const bool valid = (unsigned)key[k] < (unsigned)ne;
    uint32_t bm[5];
#pragma unroll
    for (int b = 0; b < 5; ++b) bm[b] = __ballot_sync(0xffffffffu, (key[k] >> b) & 1);
    if (SORT && RB <= 4) {
      const uint32_t vm = __ballot_sync(0xffffffffu, valid);
      ck[k] = __popc(key_mask(lane, bm, vm));
      rk[k] = __popc(key_mask(key[k] & 31, bm, vm) & lanemask_lt());
      cnt += ck[k];
    } else
    cnt += __popc(key_mask(lane, bm, __ballot_sync(0xffffffffu, valid)));
  }
  wc[warp][lane] = lane < ne ? cnt : 0;
  __syncthreads();
  hpost1(wc);
  constexpr bool SPLIT = false;
  if (SPLIT) {
  } else
  if (warp == 0) {
    int c[NW], ct = 0;
#pragma unroll
    for (int w = 0; w < NW; ++w) { c[w] = wc[w][lane]; ct += c[w]; }
    int inc = ct;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += v; }
    const int off = inc - ct;
    R.cnt[lane] = ct; R.off[lane] = off;
    int base = off;
#pragma unroll
    for (int w = 0; w < NW; ++w) { wc[w][lane] = base; base += c[w]; }
    if (CHUNK == 16 && LPT) {
      const int nhot = ct / 16 + (ct % 16 > 8 ? 1 : 0);
      const int nrest = (ct % 16 > 0 && ct % 16 <= 8) ? 1 : 0;
      int hinc = nhot, rinc = nrest;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, hinc, o), w = __shfl_up_sync(0xffffffffu, rinc, o);
        if (lane >= o) { hinc += v; rinc += w; }
      }
      const int H = __shfl_sync(0xffffffffu, hinc, 31);
      for (int j = 0; j < nhot; ++j) CH_SET(R, hinc - nhot + j, lane, j, off + 16 * j, min(ct - 16 * j, 16));
      if (nrest) CH_SET(R, H + rinc - 1, lane, ct / 16, off + (ct & ~15), ct & 15);
      if (lane == 31) R.total_chunks = H + rinc;
    } else if (CHUNK <= 16) {
      const int nch = (ct + CHUNK - 1) / CHUNK;
      int cinc = nch;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(0xffffffffu, cinc, o); if (lane >= o) cinc += v; }
      for (int j = 0; j < nch; ++j) CH_SET(R, cinc - nch + j, lane, j, off + CHUNK * j, min(ct - CHUNK * j, CHUNK));
      if (lane == 31) R.total_chunks = cinc;
    } else {
    const int nfull = ct / CHUNK, rem = ct - nfull * CHUNK;
    int finc = nfull;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(0xffffffffu, finc, o); if (lane >= o) finc += v; }
    const int fpre = finc - nfull, F = __shfl_sync(0xffffffffu, finc, 31);
    int prank = 0;
#pragma unroll
    for (int j = 0; j < 32; ++j) { const int rj = __shfl_sync(0xffffffffu, rem, j); prank += (rj > rem) | ((rj == rem) & (j < lane)); }
    for (int j = 0; j < nfull; ++j) CH_SET(R, fpre + j, lane, j, off + CHUNK * j, CHUNK);
    if (rem > 0) CH_SET(R, F + prank, lane, nfull, off + CHUNK * nfull, rem);
    const int npart = __popc(__ballot_sync(0xffffffffu, rem > 0));
    if (lane == 0) R.total_chunks = F + npart;
    }
  }
  __syncthreads();
  hpost2(wc);
  if (SORT) {
    int base = wc[warp][lane];
#pragma unroll
    for (int k = 0; k < RB; ++k) {
      if (k >= nbmax) break;
      const int i = (b0 + k) * 32 + lane;
      const bool valid = (unsigned)key[k] < (unsigned)ne;
      int slot;
      if (RB <= 4) {
        slot = __shfl_sync(0xffffffffu, base, key[k] & 31) + rk[k];
        base += ck[k];
      } else
      {
      uint32_t bm[5];
#pragma unroll
      for (int b = 0; b < 5; ++b) bm[b] = __ballot_sync(0xffffffffu, (key[k] >> b) & 1);
      const uint32_t vm = __ballot_sync(0xffffffffu, valid);
      slot = __shfl_sync(0xffffffffu, base, key[k] & 31) + __popc(key_mask(key[k] & 31, bm, vm) & lanemask_lt());
      base += __popc(key_mask(lane, bm, vm));
      }
      if (valid) {
        sorted_token[slot] = i >> 3;
        if (pos_out) st_relaxed_u32(reinterpret_cast<unsigned*>(pos_out + i), (unsigned)slot);
      } else if (pos_out && k < nbw && i < L) {
        st_relaxed_u32(reinterpret_cast<unsigned*>(pos_out + i), (unsigned)-2);
      }
    }
    __syncthreads();
  }
}
#define RT_ST (65 + MAXCH)
__device__ __forceinline__ void pnf_cp4(float* dst, const float* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"((unsigned)__cvta_generic_to_shared(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void pnf_wait() { asm volatile("cp.async.wait_all;" ::: "memory"); }
// T 2..64 expert GEMM, persistent over (expert chunk, weight tile) items: G1 = gate/up (W13, SiLU * up), else
// down (W2). Hot experts (> 8 routes in a chunk) take a 16-route body; items are claimed dynamically (CLA).
template <int NTMAX, int MT, bool G1, int OCCB, int WD, int XD, int CLA = -1, bool HOT = false, bool S6 = false,
          bool PNF = false>
__global__ void __launch_bounds__(128, OCCB)
moe_gemm(const int* __restrict__ ids, int L, int ls, int ne,
         const uint4* __restrict__ wp, const uint32_t* __restrict__ sp, const uint32_t* __restrict__ sp6, const float* __restrict__ gs,
         const __nv_bfloat16* __restrict__ xin, void* __restrict__ out, int* __restrict__ pos_out,
         int ntiles, float* __restrict__ part, int* __restrict__ icnt, int nsm,
         const __nv_bfloat16* __restrict__ nw, float* __restrict__ ssq, int* __restrict__ done1, int chunkdep,
         const int* __restrict__ rtab, const float* __restrict__ rss) {
  unsigned long long* sfp = nullptr;
  extern __shared__ int smem_dyn[];
  __shared__ Routing R;
  constexpr int CHUNK = HOT ? 16 : NTMAX * 8;
  static_assert(!HOT || (NTMAX == 1 && MT == 2), "hot body: NT=1 items otherwise, 32-row tiles");
  constexpr bool EPI = SMEPI >= (G1 ? 1 : 2) || ((SMEPIM >> ((HOT ? 2 : 0) + (G1 ? 0 : 1))) & 1);
  constexpr bool EPT = G1 && ((SMEPITM >> (HOT ? 2 : 0)) & 1);
  __shared__ float red[WARPS * MT * (HOT ? 2 : NTMAX) * 4 * 32];
  __shared__ float tileout[CHUNK][MT * 16 + 4];
  __shared__ int s_last;
  static_assert(!PNF || (G1 && HOT && EPI && EPT && NTMAX == 1 && MT == 2 && CHUNK == 16),
                "(PNF) the norm-folded GEMM1: hot instance, ET / EPI epilogues only");
  float* const s_rss = &tileout[0][0];
  __shared__ __align__(16) uint4 s_pfd[(EWPF && (EWPFM == 1 || EWPFM == 3)) || (EWPF2 && EWPF2M == 1) ? 32 : 1];
  (void)s_pfd;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3;
  int* sorted_token = smem_dyn;
  if (G1 && rtab) {
    cudaGridDependencySynchronize();
    constexpr int CB = 8;
    int c0 = 0, c1 = 0, tc = 0;
    if (threadIdx.x < 32) { c0 = __ldcg(rtab + threadIdx.x); c1 = __ldcg(rtab + 32 + threadIdx.x); }
    if (threadIdx.x == 0) tc = __ldcg(rtab + 64);
    int ch[MAXCH / 128];
#pragma unroll
    for (int k = 0; k < MAXCH / 128; ++k) ch[k] = __ldcg(rtab + 65 + k * 128 + threadIdx.x);
    for (int base = 0; base < L; base += 128 * CB) {
      int v[CB];
#pragma unroll
      for (int k = 0; k < CB; ++k) { const int i = base + k * 128 + threadIdx.x; v[k] = i < L ? __ldcg(rtab + RT_ST + i) : 0; }
#pragma unroll
      for (int k = 0; k < CB; ++k) { const int i = base + k * 128 + threadIdx.x; if (i < L) sorted_token[i] = v[k]; }
    }
    if (threadIdx.x < 32) { R.cnt[threadIdx.x] = c0; R.off[threadIdx.x] = c1; }
    if (threadIdx.x == 0) R.total_chunks = tc;
#pragma unroll
    for (int k = 0; k < MAXCH / 128; ++k) R.chunk_d[k * 128 + threadIdx.x] = ch[k];
    __syncthreads();
  } else {
    bool have = false;
    if (!G1 && PUBR && NTMAX == 1 && chunkdep && L != 8) {
      const unsigned* pt = reinterpret_cast<const unsigned*>(done1 + PT_OFF);
      const int t = threadIdx.x;
      const unsigned wtot = ld_relaxed_u32(pt + 32);
      const unsigned wco = t < 32 ? ld_relaxed_u32(pt + t) : 0x80000000u;
      const unsigned wch = ld_relaxed_u32(pt + 33 + t);
      const int total = (int)(wtot & 0x7fffffffu);
      const bool ok = (wtot >> 31) && total <= 128 && (wco >> 31) && (t >= total || (wch >> 31));
      have = __syncthreads_and(ok);
      if (have) {
        if (t < 32) { R.cnt[t] = (int)((wco >> 16) & 0x7fffu); R.off[t] = (int)(wco & 0xffffu); }
        if (t == 0) R.total_chunks = total;
        if (t < total) R.chunk_d[t] = (int)(wch & 0x7fffffffu);
        __syncthreads();
      }
    }
    auto hpre = [&](int (*)[NE_MAX]) {
      if (XPF && G1 && NTMAX == 1 && threadIdx.x == 96) {
        const unsigned xbytes = (unsigned)(L >> 3) * (KDIM * 2), off = blockIdx.x * (unsigned)XPFB;
        if (off < xbytes) {
          const unsigned sz = min((unsigned)XPFB, xbytes - off);
          asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(reinterpret_cast<const char*>(xin) + off), "r"(sz) : "memory");
        }
      }
    };
    auto hpost1 = [&](int (*wc_)[NE_MAX]) {
    };
    auto hpost2 = [&](int (*)[NE_MAX]) {
      if constexpr (EWPF2 && G1 && HOT && NTMAX == 1) {
        const int ac0 = blockIdx.x >> 8, tile0 = blockIdx.x & 255;
        if (!EWPF2V || ac0 < R.total_chunks) {
          const unsigned d0 = (unsigned)R.chunk_d[ac0];
          const int e0 = CD_E(d0);
          const bool hot0 = CD_PC(d0) > 8;
          const size_t gq = (size_t)(e0 * 256 + tile0) * GROUPS + warp * GPW;
          const char* cb = reinterpret_cast<const char*>(wp) + gq * (MT * 512);
          const char* sb = (hot0 || !S6) ? reinterpret_cast<const char*>(sp) + gq * 128 : reinterpret_cast<const char*>(sp6) + gq * 96;
          constexpr int CL = EWPF2G * 4, SL = EWPF2G == 1 ? 1 : 2;
          if (lane < CL + SL) {
            const char* a = lane < CL ? cb + lane * 256 : sb + (lane - CL) * 256;
            asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;" :: "r"((unsigned)__cvta_generic_to_shared(&s_pfd[lane])), "l"(a) : "memory");
          }
          asm volatile("cp.async.commit_group;" ::: "memory");
        }
      }
    };
    if (!have)
      route<CHUNK, G1, (NTMAX == 1 ? 4 : RB_MAX)>(R, R.wcnt, ids, L, ls, ne, sorted_token, blockIdx.x == 0 ? pos_out : nullptr, sfp, hpre, hpost1, hpost2);
    if (G1 && PUBR && NTMAX == 1 && chunkdep && L != 8 && blockIdx.x == 0) {
      unsigned* pt = reinterpret_cast<unsigned*>(done1 + PT_OFF);
      const int t = threadIdx.x;
      if (t < 32) st_relaxed_u32(pt + t, 0x80000000u | ((unsigned)R.cnt[t] << 16) | (unsigned)R.off[t]);
      if (t == 0) st_relaxed_u32(pt + 32, 0x80000000u | (unsigned)R.total_chunks);
      if (t < R.total_chunks && t < 128)
        st_relaxed_u32(pt + 33 + t, 0x80000000u | (unsigned)R.chunk_d[t]);
    }
  }
  cudaTriggerProgrammaticLaunchCompletion();
  const bool g1pdl = G1 && (chunkdep & 2);
  chunkdep &= 1;
  bool dep_pending = !G1 || g1pdl;
  const int P = gridDim.x;
  const int NTL = (HOT || SMNTL) ? (G1 ? 512 : 256) / MT : ntiles;
  const int N = R.total_chunks * NTL;
  constexpr bool SK = false;
  const int q = SK ? N / P : (N + P - 1 - (int)blockIdx.x) / P, rem = SK ? N - q * P : 0;
  const long long T = (long long)rem * UNITS;
  const int rid = (blockIdx.x % nsm) * (P / nsm) + blockIdx.x / nsm;
  const int PT = (int)min((long long)P, T);
  const long long t0 = rid < PT ? rid * T / PT : 0, t1 = rid < PT ? (rid + 1) * T / PT : 0;
  const int nsteps = q + (t1 > t0 ? (int)((t1 + UNITS - 1) / UNITS - t0 / UNITS) : 0);
  __shared__ int s_next[2];
  int* qctr = done1 + MAXCH + (G1 ? 0 : 1);
  int dyn_item = blockIdx.x;
  for (int stp = 0; DYNQ && !SK ? dyn_item < N : stp < nsteps; ++stp) {
    int item, ua, ub;
    long long xa = 0;
    int claimed = 0;
    if (DYNQ && !SK) {
      item = dyn_item; ua = 0; ub = UNITS;
      if (CLA < 0 && threadIdx.x == 0) s_next[stp & 1] = P + atomicAdd(qctr, 1);
      if (CLA == 0 && threadIdx.x == 0) claimed = P + atomicAdd(qctr, 1);
    } else if (!SK || stp < q) {
      item = blockIdx.x + stp * P; ua = 0; ub = UNITS;
    } else {
      const long long it = t0 / UNITS + (stp - q);
      item = q * P + (int)it;
      xa = it * UNITS;
      ua = (int)(max(t0, xa) - xa); ub = (int)(min(t1, xa + UNITS) - xa);
    }
    const int ac = item / NTL, tile = item - ac * NTL;
    const unsigned cdw = (unsigned)R.chunk_d[ac];
    const int e = CD_E(cdw);
    const int pbase = CD_SLOT(cdw);
    const int pcount = CD_PC(cdw);
    const float scale = __ldg(gs + ls + e) * 128.f;
    const int n = ub - ua;
    const int gstart = 4 * ua + warp * n;
    auto store_tile = [&](auto npc, const int e_, const int pb_, const int pc_, const int tile_) {
      constexpr int NPC = decltype(npc)::value;
      if (G1) {
        __nv_bfloat16* inter = reinterpret_cast<__nv_bfloat16*>(out);
        for (int v = threadIdx.x; v < NPC * MT * 8; v += blockDim.x) {
          const int pair = v / (MT * 8), r = v % (MT * 8);
          if (pair < pc_) {
            const int rr = (r >> 4) * 32 + (r & 15);
            const float gt = tileout[pair][rr], up = tileout[pair][rr + 16];
            const float h = gt / (1.f + __expf(-gt)) * up;
            inter[(size_t)(SBASE(e_, pb_) + pair) * KDIM + tile_ * (MT * 8) + r] = __float2bfloat16(h);
          }
        }
      } else {
        static_assert(MT * 16 == 32, "one warp per pair row in the GEMM2 epilogue");
        uint32_t* yq = reinterpret_cast<uint32_t*>(out);
        for (int pair = warp; pair < pc_; pair += WARPS) {
          const float v = tileout[pair][lane];
          const float vn = __shfl_down_sync(0xffffffffu, v, 1);
          const int slot = SBASE(e_, pb_) + pair;
          if (!(lane & 1)) {
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(v, vn);
            st_relaxed_u32(yq + (((size_t)slot * KDIM + tile_ * 32 + lane) >> 1), ycanon(*reinterpret_cast<const uint32_t*>(&b2)));
          }
        }
      }
    };
    auto item_done = [&](const int ac_) {
    if (DYNQ && !SK && CLA >= 0 && threadIdx.x == 0) s_next[stp & 1] = claimed;
    __syncthreads();
    if (G1 && chunkdep && threadIdx.x == SIGT) {
      asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(done1 + ac_) : "memory");
    }
    };
    auto body = [&](auto ntc) {
    constexpr int NT = decltype(ntc)::value;
    const uint4* xq[NT];
    int obase = 0;
    if (EPI && SMEPIV == 1 && NT == 1) {
      obase = SBASE(e, pbase) * KDIM + tile * (G1 ? MT * 8 : 32);
      asm volatile("" : "+r"(obase));
    }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      int p = nt * 8 + g;
      if (p >= pcount) p = 0;
      const int slot = SBASE(e, pbase) + p;
      const int row = G1 ? sorted_token[slot] : slot;
      xq[nt] = reinterpret_cast<const uint4*>(xin + (size_t)row * KDIM + t * 16 + gstart * 64);
    }
    float acc[MT][NT][4];
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[m][nt][c] = 0.f;
    const size_t g0 = (size_t)(e * NTL + tile) * GROUPS + gstart;
    const uint4* wq = wp + g0 * MT * 32 + lane;
    const uint32_t* sq = sp + g0 * 32 + lane;
    constexpr bool Q6 = S6 && NT == 1;
    const uint32_t K6 = 0x78007800u | ((uint32_t)ntiles >> 24), M26 = (1u << 26) + ((uint32_t)ntiles >> 24);
    (void)K6; (void)M26;
    static_assert(!Q6 || MT == 2, "6-bit scales: two m16 tiles per item");
    const uint32_t* q6 = sp6 + g0 * 24 + lane;
    constexpr bool XRING = (NT <= 1);
    constexpr int RS = (NT >= 2) ? 2 : WD + 1;
    static_assert(!Q6 || RS - 1 <= 4, "6-bit scale ring: weight prefetch distance (WPD / G1W) must be <= 4");
    constexpr int RX = XRING ? XD + 1 : 1;
    uint4 wbuf[RS][MT];
    uint32_t sbuf[RS];
    uint32_t s6w[2][3];
    uint4 xbuf[RX][NT][2];
    auto step = [&](const int gi, const int nn) {
      if (DYNQ && !SK && CLA > 0 && gi == UNITS - CLA && threadIdx.x == 0) claimed = P + atomicAdd(qctr, 1);
      const int r = gi % RS, nb = (gi + RS - 1) % RS;
      if (gi + RS - 1 < nn) {
#pragma unroll
        for (int m = 0; m < MT; ++m) wbuf[nb][m] = ldg_stream(wq + m * 32 + (gi + RS - 1) * MT * 32);
        if (Q6) {
          const int gp = gi + RS - 1;
          if ((gp & 3) != 3) s6w[(gp >> 2) & 1][gp & 3] = ldg32_stream(q6 + (gp >> 2) * 96 + (gp & 3) * 32);
        } else {
          sbuf[nb] = ldg32_stream(sq + (gi + RS - 1) * 32);
        }
      }
      if (XRING && gi + RX - 1 < nn) {
        const int xn = (gi + RX - 1) % RX;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          xbuf[xn][nt][0] = ldx<G1>(xq[nt] + (gi + RX - 1) * 8);
          xbuf[xn][nt][1] = ldx<G1>(xq[nt] + (gi + RX - 1) * 8 + 1);
        }
      }
      if (!XRING) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) xbuf[0][nt][1] = ldx<G1>(xq[nt] + gi * 8 + 1);
      }
      const int xc = XRING ? gi % RX : 0;
      uint32_t s2[MT];
      if (Q6) {
        const int bb = (gi >> 2) & 1;
        if ((gi & 3) != 3) {
          const uint32_t w = s6w[bb][gi & 3];
          s2[0] = (w & 0x03F003F0u) | K6;
          s2[MT - 1] = ((w >> 6) & 0x03F003F0u) | K6;
        } else {
          const uint32_t t6 = s6w[bb][2] * 16u + s6w[bb][0], t7 = s6w[bb][2] * 4u + s6w[bb][1];
          s2[0] = ((t6 << 4) & 0x03F003F0u) | K6;
          s2[MT - 1] = ((t7 << 4) & 0x03F003F0u) | K6;
        }
      } else {
        const uint32_t sw = sbuf[r];
#pragma unroll
        for (int m = 0; m < MT; ++m) s2[m] = __byte_perm(sw, 0u, m ? 0x4342u : 0x4140u) * 16u + 0x76807680u;
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (!XRING && j == 2 && gi + 1 < nn) {
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) xbuf[0][nt][0] = ldx<G1>(xq[nt] + (gi + 1) * 8);
        }
#pragma unroll
        for (int m = 0; m < MT; ++m) {
          const uint4 wv = wbuf[r][m];
          const uint32_t q = j == 0 ? wv.x : j == 1 ? wv.y : j == 2 ? wv.z : wv.w;
          const uint32_t r0 = q & 0x81C081C0u;
          const uint32_t r1 = __funnelshift_l(q, q, 10) & 0x81C081C0u;
          const uint32_t r2 = __funnelshift_l(q, q, 13) & 0x81C081C0u;
          const uint32_t r3 = ((q & 0x001B001Bu) * 0x4108u) & 0x81C081C0u;
          const uint32_t a0 = bmul_lo(r0, s2[m]), a1 = bmul_hi(r1, s2[m]), a2 = bmul_lo(r2, s2[m]), a3 = bmul_hi(r3, s2[m]);
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            const uint4 xa4 = xbuf[xc][nt][j >> 1];
            const uint32_t b0 = (j & 1) ? xa4.z : xa4.x;
            const uint32_t b1 = (j & 1) ? xa4.w : xa4.y;
            mma16816(acc[m][nt], a0, a1, a2, a3, b0, b1);
          }
        }
      }
    };
    auto l2pf = [&]() {
    };
    if (G1 || IPF == 2 || !dep_pending) l2pf();
#pragma unroll
    for (int pre = 0; pre < RS - 1; ++pre)
      if (pre < n) {
#pragma unroll
        for (int m = 0; m < MT; ++m) wbuf[pre][m] = ldg_stream(wq + m * 32 + pre * MT * 32);
        if (Q6) {
          if ((pre & 3) != 3) s6w[(pre >> 2) & 1][pre & 3] = ldg32_stream(q6 + (pre >> 2) * 96 + (pre & 3) * 32);
        } else {
          sbuf[pre] = ldg32_stream(sq + pre * 32);
        }
      }
    if (!G1 && chunkdep) {
      if (threadIdx.x == 0) {
        int dn;
        for (;;) {
          asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(dn) : "l"(done1 + ac) : "memory");
          if (dn >= 2 * NTL) break;
          __nanosleep(100);
        }
      }
      __syncthreads();
      dep_pending = true;
    }
    if (dep_pending) {
      if (!chunkdep || g1pdl) { cudaGridDependencySynchronize(); }
      dep_pending = false;
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        uintptr_t ad = reinterpret_cast<uintptr_t>(xq[nt]);
        asm volatile("" : "+l"(ad) :: "memory");
        xq[nt] = reinterpret_cast<const uint4*>(ad);
      }
    }
    if constexpr (PNF) {
      if (threadIdx.x < NT * 8)
        pnf_cp4(&s_rss[threadIdx.x], rss + sorted_token[SBASE(e, pbase) + min((int)threadIdx.x, pcount - 1)]);
    }
    if (!XRING) {
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) xbuf[0][nt][0] = ldx<G1>(xq[nt]);
    }
    if (XRING) {
#pragma unroll
      for (int pre = 0; pre < RX - 1; ++pre)
        if (pre < n) {
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) { xbuf[pre][nt][0] = ldx<G1>(xq[nt] + pre * 8); xbuf[pre][nt][1] = ldx<G1>(xq[nt] + pre * 8 + 1); }
        }
    }
    if (n == UNITS) {
      constexpr int UNR = (NT >= 2) ? 4 : UNITS;
#pragma unroll UNR
      for (int gi = 0; gi < UNITS; ++gi) step(gi, UNITS);
    } else {
#pragma unroll
      for (int gi = 0; gi < UNITS; ++gi)
        if (gi < n) step(gi, n);
    }
    constexpr int NV = MT * NT * 4 * 32;
    constexpr bool ET = EPT && NT == 1 && MT == 2 && !SK;
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int c = 0; c < 4; ++c) red[(((warp * MT + m) * NT + nt) * 4 + c) * 32 + (ET ? (lane ^ c) : lane)] = acc[m][nt][c];
    if constexpr (PNF) pnf_wait();
    __syncthreads();
    float sv[NV / 128];
    if constexpr (ET) {
      int tid = threadIdx.x;
      asm volatile("" : "+r"(tid));
      const int pr = tid >> 4, rc = tid & 15;
      const int c = ((rc >> 3) << 1) | (pr & 1), ln = (((rc & 7) << 2) | (pr >> 1)) ^ c;
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        float sum = 0.f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) sum += red[w * NV + (k * 4 + c) * 32 + ln];
        sv[k] = sum;
      }
    } else {
#pragma unroll
    for (int k = 0; k < NV / 128; ++k) {
      float sum = 0.f;
#pragma unroll
      for (int w = 0; w < WARPS; ++w) sum += red[w * NV + threadIdx.x + k * 128];
      sv[k] = sum;
    }
    }
    bool fin = (n == UNITS);
    if (!fin) {
      const int myslot = rid * 2 + (xa < t0 ? 0 : 1);
#pragma unroll
      for (int k = 0; k < NV / 128; ++k) part[(size_t)myslot * SLOT + threadIdx.x + k * 128] = sv[k];
      __threadfence();
      __syncthreads();
      const int rf = (int)(((xa + 1) * PT - 1) / T), rl = (int)(((xa + UNITS) * PT - 1) / T);
      if (threadIdx.x == 0) {
        const int old = atomicAdd(icnt + item, 1);
        s_last = (old == rl - rf);
        if (old == rl - rf) icnt[item] = 0;
      }
      __syncthreads();
      fin = s_last;
      if (fin) {
        __threadfence();
        for (int qq = rf; qq <= rl; ++qq) {
          if (qq == rid) continue;
          const int qs = qq * 2 + ((long long)qq * T / PT > xa ? 0 : 1);
#pragma unroll
          for (int k = 0; k < NV / 128; ++k) sv[k] += __ldcg(part + (size_t)qs * SLOT + threadIdx.x + k * 128);
        }
      }
    }
    if (fin) {
      if constexpr (ET) {
        int tid = threadIdx.x;
        asm volatile("" : "+r"(tid));
        const int pr = tid >> 4, rc = tid & 15;
        if (pr < pcount) {
          const float sc = Q6 ? scale * 128.f : scale;
          float gt = sv[0] * sc, up = sv[1] * sc;
          if constexpr (PNF) {
            const float rp = rsqrtf(s_rss[pr] * (1.f / KDIM) + 1e-5f);
            gt *= rp; up *= rp;
          }
          const float h = gt / (1.f + __expf(-gt)) * up;
          reinterpret_cast<__nv_bfloat16*>(out)[(size_t)(SBASE(e, pbase) + pr) * KDIM + tile * (MT * 8) + rc] = __float2bfloat16(h);
        }
      } else if constexpr (EPI && NT == 1 && MT == 2) {
        int tid = threadIdx.x;
        asm volatile("" : "+r"(tid));
        const int r = ((tid >> 2) & 7) + ((tid >> 6) << 3), p = (tid & 3) * 2 + ((tid >> 5) & 1);
        const float sc = Q6 ? scale * 128.f : scale;
        const float v0 = sv[0] * sc, v1 = sv[1] * sc;
        const size_t ob = SMEPIV == 1 ? (size_t)(obase + p * KDIM + r) : (size_t)(SBASE(e, pbase) + p) * KDIM + tile * (G1 ? MT * 8 : 32) + r;
        if (G1) {
          if (p < pcount) {
            const float h = v0 / (1.f + __expf(-v0)) * v1;
            reinterpret_cast<__nv_bfloat16*>(out)[ob] = __float2bfloat16(h);
          }
        } else {
          const float n0 = __shfl_down_sync(0xffffffffu, v0, 4), n1 = __shfl_down_sync(0xffffffffu, v1, 4);
          if (!((lane >> 2) & 1) && p < pcount) {
            uint32_t* yq = reinterpret_cast<uint32_t*>(out);
            const size_t yb = ob >> 1;
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(v0, n0), b1 = __floats2bfloat162_rn(v1, n1);
            st_relaxed_u32(yq + yb, ycanon(*reinterpret_cast<const uint32_t*>(&b0)));
            st_relaxed_u32(yq + yb + 8, ycanon(*reinterpret_cast<const uint32_t*>(&b1)));
          }
        }
      } else {
#pragma unroll
      for (int k = 0; k < NV / 128; ++k) {
        const int v = threadIdx.x + k * 128;
        const int ln = v & 31, c = (v >> 5) & 3, nt = (v >> 7) % NT, m = (v >> 7) / NT;
        const int row = m * 16 + (ln >> 2) + ((c >> 1) << 3);
        const int pair = nt * 8 + (ln & 3) * 2 + (c & 1);
        tileout[pair][row] = sv[k] * (Q6 ? scale * 128.f : scale);
      }
      __syncthreads();
      store_tile(std::integral_constant<int, NT * 8>{}, e, pbase, pcount, tile);
      }
    }
    item_done(ac);
    };
    auto hbody = [&](auto) {
      constexpr int HG = GROUPS / WARPS;
      constexpr int RSH = G1 ? HRS1 : HRS2;
      constexpr int RXH = G1 ? HRX1 : HRX2;
      constexpr int HU = HUNR < HG ? HUNR : HG;
      constexpr int HL = HU + HG % HU;
      static_assert(HU == HG || (HU % RSH == 0 && (2 * HU) % RXH == 0 && RSH <= HU + 1 && RXH <= 2 * HU + 1),
                    "hot ring sizes must divide the unroll");
      const int gst = warp * HG;
      const uint4* xq[2];
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        int p = nt * 8 + g;
        if (p >= pcount) p = 0;
        const int slot = SBASE(e, pbase) + p;
        const int row = G1 ? sorted_token[slot] : slot;
        xq[nt] = reinterpret_cast<const uint4*>(xin + (size_t)row * KDIM + t * 16 + gst * 64);
      }
      float acc[2][2][4];
#pragma unroll
      for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[m][nt][c] = 0.f;
      const size_t g0 = (size_t)(e * NTL + tile) * GROUPS + gst;
      const uint4* wq = wp + g0 * MT * 32 + lane;
      const uint32_t* sq = sp + g0 * 32 + lane;
      uint4 wbuf[RSH][2];
      uint32_t sbuf[RSH];
      uint4 xbuf[RXH][2];
#pragma unroll
      for (int pre = 0; pre < RSH - 1; ++pre) {
#pragma unroll
        for (int m = 0; m < 2; ++m) wbuf[pre][m] = ldg_stream(wq + m * 32 + pre * MT * 32);
        sbuf[pre] = ldg32_stream(sq + pre * 32);
      }
      if (!G1 && chunkdep) {
        if (threadIdx.x == 0) {
          int dn;
          for (;;) {
            asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(dn) : "l"(done1 + ac) : "memory");
            if (dn >= 2 * NTL) break;
            __nanosleep(100);
          }
        }
        __syncthreads();
        dep_pending = true;
      }
      if (dep_pending) {
        if (!chunkdep || g1pdl) cudaGridDependencySynchronize();
        dep_pending = false;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          uintptr_t ad = reinterpret_cast<uintptr_t>(xq[nt]);
          asm volatile("" : "+l"(ad) :: "memory");
          xq[nt] = reinterpret_cast<const uint4*>(ad);
        }
      }
      if constexpr (PNF) {
        if (threadIdx.x < 16)
          pnf_cp4(&s_rss[threadIdx.x], rss + sorted_token[SBASE(e, pbase) + min((int)threadIdx.x, pcount - 1)]);
      }
#pragma unroll
      for (int pre = 0; pre < RXH - 1; ++pre)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) xbuf[pre][nt] = ldx<G1>(xq[nt] + (pre >> 1) * 8 + (pre & 1));
      auto blk = [&](auto lastc, const int go) {
        constexpr bool LAST = decltype(lastc)::value;
        constexpr int NB = LAST ? HL : HU;
        const uint4* wqb = wq + go * MT * 32;
        const uint32_t* sqb = sq + go * 32;
        const uint4* xqb[2] = {xq[0] + go * 8, xq[1] + go * 8};
#pragma unroll
        for (int u = 0; u < NB; ++u) {
          const int r = u % RSH;
          if (DYNQ && !SK && CLA > 0 && go + u == HG - CLA && threadIdx.x == 0) claimed = P + atomicAdd(qctr, 1);
          if (!LAST || u + RSH - 1 < NB) {
            const int nb = (u + RSH - 1) % RSH;
#pragma unroll
            for (int m = 0; m < 2; ++m) wbuf[nb][m] = ldg_stream(wqb + m * 32 + (u + RSH - 1) * MT * 32);
            sbuf[nb] = ldg32_stream(sqb + (u + RSH - 1) * 32);
          }
          const uint32_t sw = sbuf[r];
          uint32_t s2[2];
#pragma unroll
          for (int m = 0; m < 2; ++m) s2[m] = __byte_perm(sw, 0u, m ? 0x4342u : 0x4140u) * 16u + 0x76807680u;
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int hl = 2 * u + hh + RXH - 1;
            if (!LAST || hl < 2 * NB) {
#pragma unroll
              for (int nt = 0; nt < 2; ++nt) xbuf[hl % RXH][nt] = ldx<G1>(xqb[nt] + (hl >> 1) * 8 + (hl & 1));
            }
            const int xc = (2 * u + hh) % RXH;
#pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
              const int j = 2 * hh + jj;
#pragma unroll
              for (int m = 0; m < 2; ++m) {
                const uint4 wv = wbuf[r][m];
                const uint32_t q = j == 0 ? wv.x : j == 1 ? wv.y : j == 2 ? wv.z : wv.w;
                const uint32_t r0 = q & 0x81C081C0u;
                const uint32_t r1 = __funnelshift_l(q, q, 10) & 0x81C081C0u;
                const uint32_t r2 = __funnelshift_l(q, q, 13) & 0x81C081C0u;
                const uint32_t r3 = ((q & 0x001B001Bu) * 0x4108u) & 0x81C081C0u;
                const uint32_t a0 = bmul_lo(r0, s2[m]), a1 = bmul_hi(r1, s2[m]), a2 = bmul_lo(r2, s2[m]), a3 = bmul_hi(r3, s2[m]);
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                  const uint4 xa4 = xbuf[xc][nt];
                  mma16816(acc[m][nt], a0, a1, a2, a3, jj ? xa4.z : xa4.x, jj ? xa4.w : xa4.y);
                }
              }
            }
          }
        }
      };
#pragma unroll 1
      for (int go = 0; go < HG - HL; go += HU) blk(std::false_type{}, go);
      blk(std::true_type{}, HG - HL);
#pragma unroll
      for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
          for (int c = 0; c < 4; ++c) red[(((warp * 2 + m) * 2 + nt) * 4 + c) * 32 + lane] = acc[m][nt][c];
      int it2 = item;
      asm volatile("" : "+r"(it2));
      const int ac2 = it2 / NTL, tile2 = it2 - ac2 * NTL;
      const unsigned cdw2 = (unsigned)R.chunk_d[ac2];
      const int e2 = CD_E(cdw2);
      const int pbase2 = CD_SLOT(cdw2);
      const int pcount2 = CD_PC(cdw2);
      const float scale2 = __ldg(gs + ls + e2) * 128.f;
      if constexpr (PNF) pnf_wait();
      __syncthreads();
      if constexpr (EPI) {
        float hv[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int v = threadIdx.x + k * 128;
          float sum = 0.f;
#pragma unroll
          for (int w = 0; w < WARPS; ++w) sum += red[w * 512 + v];
          hv[k] = sum * scale2;
        }
        int tid = threadIdx.x;
        asm volatile("" : "+r"(tid));
        const int r = ((tid >> 2) & 7) + ((tid >> 6) << 3), p = (tid & 3) * 2 + ((tid >> 5) & 1);
        if (G1) {
#pragma unroll
          for (int nt = 0; nt < 2; ++nt) {
            if (p + nt * 8 < pcount2) {
              float gt = hv[nt], up = hv[nt + 2];
              if constexpr (PNF) {
                const float rp = rsqrtf(s_rss[p + nt * 8] * (1.f / KDIM) + 1e-5f);
                gt *= rp; up *= rp;
              }
              const float h = gt / (1.f + __expf(-gt)) * up;
              reinterpret_cast<__nv_bfloat16*>(out)[(size_t)(SBASE(e2, pbase2) + p + nt * 8) * KDIM + tile2 * (MT * 8) + r] = __float2bfloat16(h);
            }
          }
        } else {
          float hn[4];
#pragma unroll
          for (int k = 0; k < 4; ++k) hn[k] = __shfl_down_sync(0xffffffffu, hv[k], 4);
          if (!((lane >> 2) & 1)) {
            uint32_t* yq = reinterpret_cast<uint32_t*>(out);
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
              if (p + nt * 8 < pcount2) {
                const size_t yb = ((size_t)(SBASE(e2, pbase2) + p + nt * 8) * KDIM + tile2 * 32 + r) >> 1;
                const __nv_bfloat162 b0 = __floats2bfloat162_rn(hv[nt], hn[nt]), b1 = __floats2bfloat162_rn(hv[nt + 2], hn[nt + 2]);
                st_relaxed_u32(yq + yb, ycanon(*reinterpret_cast<const uint32_t*>(&b0)));
                st_relaxed_u32(yq + yb + 8, ycanon(*reinterpret_cast<const uint32_t*>(&b1)));
              }
            }
          }
        }
      } else {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int v = threadIdx.x + k * 128;
        float sum = 0.f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) sum += red[w * 512 + v];
        const int ln = v & 31, c = (v >> 5) & 3, nt = (v >> 7) & 1, m = v >> 8;
        const int row = m * 16 + (ln >> 2) + ((c >> 1) << 3);
        const int pair = nt * 8 + (ln & 3) * 2 + (c & 1);
        tileout[pair][row] = sum * scale2;
      }
      __syncthreads();
      store_tile(std::integral_constant<int, 16>{}, e2, pbase2, pcount2, tile2);
      }
      item_done(ac2);
    };
    if (HOT && pcount > 8) { if constexpr (HOT) hbody(0); }
    else if (pcount <= 8) body(std::integral_constant<int, 1>{});
    else if constexpr (NTMAX >= 2) {
      if (NTMAX == 2 || pcount <= 16) body(std::integral_constant<int, 2>{});
      else body(std::integral_constant<int, NTMAX>{});
    }
    if (DYNQ && !SK) dyn_item = s_next[stp & 1];
  }
  if (!G1 && chunkdep) cudaGridDependencySynchronize();
}
#define NORM_NS 128
#define NTH_SMALL 256
#define NTH_WS 256
#define NORM_DSMEM 0
#define NORM_SPIN_LIMIT (1u << 26)
__device__ __forceinline__ bool w4ok(const uint4& a) { return a.x != YEMPTY && a.y != YEMPTY && a.z != YEMPTY && a.w != YEMPTY; }
#define WS_TREP 1
#define WS_FG 0
// Per token: sum the top-k expert outputs (weighted), apply the post-expert RMS norm; one CTA per token.
template <int NTH, bool WSR = false>
__global__ void __launch_bounds__(NTH, 512 / NTH) moe_norm_sum(uint32_t* __restrict__ yq, int* __restrict__ posq,
                                                              const float* __restrict__ topk_w, const __nv_bfloat16* __restrict__ nw,
                                                              __nv_bfloat16* __restrict__ out, float eps, int* __restrict__ done1,
                                                              int trig) {
  if (trig) cudaTriggerProgrammaticLaunchCompletion();
  constexpr int CPT = KDIM / NTH;
  constexpr int NV = CPT / 8;
  constexpr int NWP = NTH / 32;
  static_assert(NV >= 1 && NV * 8 == CPT, "8 * NV columns per thread");
  const int M = gridDim.x - 1;
  if ((int)blockIdx.x == M) {
    cudaGridDependencySynchronize();
    if constexpr (WSR) {
      for (int i = threadIdx.x; i < 644 * WS_TREP; i += blockDim.x) done1[i] &= 0x7fffffff;
      for (int i = threadIdx.x; i < WS_G2FN; i += blockDim.x) done1[WS_G2FOFF + i] = 0;
    } else {
      for (int i = threadIdx.x; i < PT_OFF + PT_WORDS; i += blockDim.x) done1[i] = 0;
    }
    return;
  }
  const int tkn = blockIdx.x, c0 = threadIdx.x * CPT;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  __shared__ __align__(16) float red[4][NWP];
  uint4 nv[NV];
#pragma unroll
  for (int v = 0; v < NV; ++v) nv[v] = __ldg(reinterpret_cast<const uint4*>(nw + c0) + v);
  const float4 tw0 = __ldcg(reinterpret_cast<const float4*>(topk_w + tkn * 8));
  const float4 tw1 = __ldcg(reinterpret_cast<const float4*>(topk_w + tkn * 8) + 1);
  const float tw[8] = {tw0.x, tw0.y, tw0.z, tw0.w, tw1.x, tw1.y, tw1.z, tw1.w};
  int p[8];
  for (unsigned it = 0;; ++it) {
    const uint4 a = ld_relaxed_v4(posq + tkn * 8), b = ld_relaxed_v4(posq + tkn * 8 + 4);
    p[0] = (int)a.x; p[1] = (int)a.y; p[2] = (int)a.z; p[3] = (int)a.w; p[4] = (int)b.x; p[5] = (int)b.y; p[6] = (int)b.z; p[7] = (int)b.w;
    bool ok = true;
#pragma unroll
    for (int k = 0; k < 8; ++k) ok &= (p[k] != -1);
    if (ok) break;
    __nanosleep(NORM_NS);
    if (it > NORM_SPIN_LIMIT) __trap();
  }
  unsigned lm = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k) lm |= (p[k] >= 0 ? 1u : 0u) << k;
  const int nloc = __popc(lm);
  int ls_[8];
  float lw[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) { ls_[j] = 0; lw[j] = 0.f; }
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int jk = __popc(lm & ((1u << k) - 1));
#pragma unroll
    for (int j = 0; j < 8; ++j)
      if (((lm >> k) & 1) && jk == j) { ls_[j] = p[k]; lw[j] = tw[k]; }
  }
  __syncthreads();
  if (threadIdx.x < 8) st_relaxed_u32(reinterpret_cast<unsigned*>(posq + tkn * 8 + threadIdx.x), YEMPTY);
  float w1[CPT];
#pragma unroll
  for (int v = 0; v < NV; ++v) {
    const uint32_t nwd[4] = {nv[v].x, nv[v].y, nv[v].z, nv[v].w};
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&nwd[h]);
      w1[8 * v + 2 * h] = 1.f + __low2float(b2); w1[8 * v + 2 * h + 1] = 1.f + __high2float(b2);
    }
  }
  float acc[CPT];
#pragma unroll
  for (int i = 0; i < CPT; ++i) acc[i] = 0.f;
#pragma unroll
  for (int gq = 0; gq < 2; ++gq) {
    if (gq * 4 >= nloc) break;
    uint4 yv[4][NV];
    unsigned pend = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) pend |= (gq * 4 + j < nloc ? 1u : 0u) << j;
    float zc[4] = {0.f, 0.f, 0.f, 0.f};
    float C;
    for (unsigned it = 0;; ++it) {
#pragma unroll
      for (int j = 0; j < 4; ++j)
        if ((pend >> j) & 1) {
          uint32_t* yp = yq + (size_t)ls_[gq * 4 + j] * (KDIM / 2) + c0 / 2;
          uint4 a[NV];
          bool ok = true;
#pragma unroll
          for (int v = 0; v < NV; ++v) { a[v] = ld_relaxed_v4(yp + 4 * v); ok &= w4ok(a[v]); }
          float z = 0.f;
#pragma unroll
          for (int v = 0; v < NV; ++v) {
            const uint32_t uw[4] = {a[v].x, a[v].y, a[v].z, a[v].w};
#pragma unroll
            for (int h = 0; h < 4; ++h) {
              const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&uw[h]);
              const float a0 = __low2float(b2) * w1[8 * v + 2 * h], a1 = __high2float(b2) * w1[8 * v + 2 * h + 1];
              z += a0 * a0 + a1 * a1;
            }
          }
          if (ok) {
#pragma unroll
            for (int v = 0; v < NV; ++v) yv[j][v] = a[v];
            zc[j] = z;
            pend &= ~(1u << j);
            const uint4 e4 = make_uint4(YEMPTY, YEMPTY, YEMPTY, YEMPTY);
#pragma unroll
            for (int v = 0; v < NV; ++v) st_relaxed_v4(yp + 4 * v, e4);
          }
        }
      {
        const bool b4 = lane & 16, b3 = lane & 8;
        const float A = (b4 ? zc[2] : zc[0]) + __shfl_xor_sync(0xffffffffu, b4 ? zc[0] : zc[2], 16);
        const float B = (b4 ? zc[3] : zc[1]) + __shfl_xor_sync(0xffffffffu, b4 ? zc[1] : zc[3], 16);
        C = (b3 ? B : A) + __shfl_xor_sync(0xffffffffu, b3 ? A : B, 8);
        C += __shfl_xor_sync(0xffffffffu, C, 4);
        C += __shfl_xor_sync(0xffffffffu, C, 2);
        C += __shfl_xor_sync(0xffffffffu, C, 1);
      }
      if (!__any_sync(0xffffffffu, pend)) break;
      __nanosleep(NORM_NS);
      if (it > NORM_SPIN_LIMIT) __trap();
    }
    if ((lane & 7) == 0) red[lane >> 3][warp] = C;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (gq * 4 + j >= nloc) continue;
      float sum;
      if constexpr (NWP % 4 == 0) {
        float4 q[NWP / 4];
#pragma unroll
        for (int w = 0; w < NWP / 4; ++w) q[w] = reinterpret_cast<const float4*>(red[j])[w];
        float s4[NWP / 4];
#pragma unroll
        for (int w = 0; w < NWP / 4; ++w) s4[w] = (q[w].x + q[w].y) + (q[w].z + q[w].w);
#pragma unroll
        for (int st = NWP / 8; st >= 1; st >>= 1)
#pragma unroll
          for (int w = 0; w < st; ++w) s4[w] += s4[w + st];
        sum = s4[0];
      } else {
        sum = 0.f;
#pragma unroll
        for (int w = 0; w < NWP; ++w) sum += red[j][w];
      }
      const float r = rsqrtf(sum * (1.f / KDIM) + eps) * lw[gq * 4 + j];
#pragma unroll
      for (int v = 0; v < NV; ++v) {
        const uint32_t uw[4] = {yv[j][v].x, yv[j][v].y, yv[j][v].z, yv[j][v].w};
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&uw[h]);
          acc[8 * v + 2 * h] += r * (__low2float(b2) * w1[8 * v + 2 * h]);
          acc[8 * v + 2 * h + 1] += r * (__high2float(b2) * w1[8 * v + 2 * h + 1]);
        }
      }
    }
    if (gq == 0 && nloc > 4) __syncthreads();
  }
  uint4 o[NV];
  uint32_t* ow = reinterpret_cast<uint32_t*>(o);
#pragma unroll
  for (int i = 0; i < CPT / 2; ++i) {
    __nv_bfloat162 b = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
    ow[i] = *reinterpret_cast<uint32_t*>(&b);
  }
  uint4* op = reinterpret_cast<uint4*>(out + (size_t)tkn * KDIM + c0);
#pragma unroll
  for (int v = 0; v < NV; ++v) op[v] = o[v];
}
template <int NT, int MT, int OCCA, int OCCB, int WD1 = WPD, int XD1 = 2, int WD2 = WPD, int XD2 = 2, int CLA = -1, bool HOT = false, bool S6 = false,
          bool PNF = false>
// GEMM1 -> GEMM2 -> norm, chained with PDL (GEMM2 waits per chunk on GEMM1's readiness counters)
static void launch_all(int chunkdep, const torch::Tensor& ids, const torch::Tensor& x, const torch::Tensor& topk_w,
                       const torch::Tensor& w13p, const torch::Tensor& s13p, const torch::Tensor& gs13, const torch::Tensor& w2p, const torch::Tensor& s2p, const torch::Tensor& gs2,
                       const torch::Tensor& s13q, const torch::Tensor& s2q,
                       const torch::Tensor& nw, torch::Tensor& inter, torch::Tensor& y, torch::Tensor& pos,
                       torch::Tensor& out, torch::Tensor& part, torch::Tensor& icnt, torch::Tensor& ssq, torch::Tensor& done1, int ls, int ne, int grid1, int grid2, int nsm,
                       const torch::Tensor& rss) {
  auto stream = at::cuda::getCurrentCUDAStream();
  const int L = ids.numel();
  const size_t dyn = (size_t)L * sizeof(int);
  static bool attr_done = false;
  if (!attr_done) {
    cudaFuncSetAttribute(moe_gemm<NT, MT, true, OCCA, WD1, XD1, CLA, HOT, S6 && S6G1, PNF>, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024);
    cudaFuncSetAttribute(moe_gemm<NT, MT, false, OCCB, WD2, XD2, CLA, HOT, S6 && S6G2>, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024);
    attr_done = true;
  }
  TORCH_CHECK(dyn <= 64 * 1024, "too many routes");
  TORCH_CHECK(grid1 % nsm == 0 && grid2 % nsm == 0 && grid1 * 2 * SLOT <= part.numel(), "grid");
  int* icnt1 = icnt.data_ptr<int>();
  int* icnt2 = icnt1 + MAXCH * 256;
  cudaLaunchAttribute pdl[1];
  pdl[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl[0].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t c1 = {};
  c1.gridDim = dim3(grid1); c1.blockDim = dim3(128); c1.dynamicSmemBytes = dyn; c1.stream = stream;
  c1.attrs = pdl; c1.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&c1, moe_gemm<NT, MT, true, OCCA, WD1, XD1, CLA, HOT, S6 && S6G1, PNF>,
      ids.data_ptr<int>(), L, ls, ne, reinterpret_cast<const uint4*>(w13p.data_ptr()), reinterpret_cast<const uint32_t*>(s13p.data_ptr()), reinterpret_cast<const uint32_t*>(s13q.data_ptr()), gs13.data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), inter.data_ptr(), pos.data_ptr<int>(), 512 / MT,
      part.data_ptr<float>(), icnt1, nsm, reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr()), ssq.data_ptr<float>(), done1.data_ptr<int>(), chunkdep | 2,
      (const int*)nullptr, PNF ? (const float*)rss.data_ptr<float>() : (const float*)nullptr));
  cudaLaunchConfig_t c2 = {};
  c2.gridDim = dim3(grid2); c2.blockDim = dim3(128); c2.dynamicSmemBytes = dyn; c2.stream = stream;
  c2.attrs = pdl; c2.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&c2, moe_gemm<NT, MT, false, OCCB, WD2, XD2, CLA, HOT, S6 && S6G2>,
      ids.data_ptr<int>(), L, ls, ne, reinterpret_cast<const uint4*>(w2p.data_ptr()), reinterpret_cast<const uint32_t*>(s2p.data_ptr()), reinterpret_cast<const uint32_t*>(s2q.data_ptr()), gs2.data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(inter.data_ptr()), y.data_ptr(), (int*)nullptr, 256 / MT,
      part.data_ptr<float>(), icnt2, nsm, reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr()), ssq.data_ptr<float>(), done1.data_ptr<int>(), chunkdep,
      (const int*)nullptr, (const float*)nullptr));
  cudaLaunchConfig_t c3 = {};
  c3.gridDim = dim3(x.size(0) + 1); c3.blockDim = dim3(NTH_SMALL); c3.dynamicSmemBytes = NORM_DSMEM; c3.stream = stream;
  c3.attrs = pdl; c3.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&c3, moe_norm_sum<NTH_SMALL>,
      reinterpret_cast<uint32_t*>(y.data_ptr()), pos.data_ptr<int>(), (const float*)topk_w.data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr()), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), 1e-8f,
      done1.data_ptr<int>(), 1));
}
void moe_forward(torch::Tensor ids, torch::Tensor x, torch::Tensor topk_w,
                 torch::Tensor w13p, torch::Tensor s13p, torch::Tensor gs13, torch::Tensor w2p, torch::Tensor s2p, torch::Tensor gs2,
                 torch::Tensor s13q, torch::Tensor s2q, int64_t s6,
                 torch::Tensor nw, torch::Tensor inter, torch::Tensor y, torch::Tensor pos, torch::Tensor out,
                 torch::Tensor part, torch::Tensor icnt, torch::Tensor ssq, torch::Tensor done1,
                 int64_t ls, int64_t ne, int64_t grid1, int64_t grid2, int64_t nsm, torch::Tensor rss) {
  TORCH_CHECK(!s6 || (s13q.numel() > 0 && s2q.numel() > 0), "6-bit scales missing");
  TORCH_CHECK(ne <= NE_MAX, "too many local experts");
  TORCH_CHECK(ids.numel() > HOTL && ids.numel() <= 8 * MAXCH && ids.numel() <= WARPS * RB_MAX * 32 &&
              ids.numel() <= WARPS * 4 * 32, "moe_forward: 2..64 tokens");
  // one 16-token chunk per item, hot-expert claiming; rss given = the pooler left the pre-expert norm to GEMM1 (PNF)
#define LA(S, PNF) launch_all<1, 2, 6, 5, G1W, G1X, WPD, 2, CLAIMH, true, S, PNF>(CHUNKDEP, ids, x, topk_w, w13p, s13p, gs13, w2p, s2p, gs2, s13q, s2q, nw, inter, y, pos, out, part, icnt, ssq, done1, ls, ne, grid1, grid2, nsm, rss)
  if (rss.numel()) { if (s6) LA(true, true); else LA(false, true); }
  else { if (s6) LA(true, false); else LA(false, false); }
#undef LA
}
"""
# WS MoE: token-slot classes per (expert, chunk) and their cost estimates (scheduling weights), GEMM1 / GEMM2
WS_NSET = (8, 16, 32, 48, 64)
WS_NMAX = max(WS_NSET)
WS_COST1 = {8: 60, 16: 67, 32: 82, 48: 94, 64: 110}
WS_COST2 = {8: 27, 16: 30, 32: 36, 48: 42, 64: 48}
WS_CASE = (32, 64, 48, 16, 8)   # dispatch order of the WS segment switch

def _wg_wrappers(ns):
    out = ["template <int N> __device__ __forceinline__ void wgmma_bf16(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc);"]
    for n in ns:
        nr = n // 2
        regs = ",".join(f"%{i}" for i in range(nr))
        a = ",".join(f"%{nr + i}" for i in range(4))
        outs = ", ".join(f'"+f"(d[{i}])' for i in range(nr))
        out.append(
            f"template <> __device__ __forceinline__ void wgmma_bf16<{n}>(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {{\n"
            f'  asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, {{{a}}}, %{nr + 4}, 1, 1, 1, 0;\\n"\n'
            f"    : {outs}\n"
            f'    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n'
            "}")
    return "\n".join(out)

WS_SRC = r"""
#define WSW0 1
#define WSA0 1
#define WSSYNCW 2
#define WS_S 6
#define WS_KGU 2
#define WS_UPT (64 / WS_KGU)
#define WS_A 8192
#define WS_SC 1024
#define WS_BMAX (WS_NMAX * 128)
#define WS_AST (WS_KGU * (WS_A + WS_SC))
#define WS_AST6 (WS_KGU * WS_A + 1024 + 512)
#define WS6N 32
#define WS_REGP 40
#define WS_REGC 232
#define WS_BST (WS_KGU * WS_BMAX)
#define WS_MAXCH 128
#define WS_G2FOFF 8840
#define WS_G2FN 128
#define WS_G2FNS 64
#define WS_G2RI 0      // (port of MoE 1065 / 1067) GEMM2 integer stream-K ramp, permille
#define WS_P2 (4 + 4 * WS_MAXCH)
#define WS_RT_ST (4 + 5 * WS_MAXCH)
#define WS_T0 146
#define WS_T02 57
#define WS_SLOT (256 * WS_NMAX)
#define WS_THREADS 384
__device__ __forceinline__ uint32_t ws_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint64_t ws_desc(uint32_t saddr) {
  uint64_t d = (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}
__device__ __forceinline__ void ws_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void ws_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int K> __device__ __forceinline__ void ws_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(K) : "memory"); }
__device__ __forceinline__ void mbar_wait_a(uint32_t a, int parity) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
               "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
               "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}" :: "r"(a), "r"(parity) : "memory");
}
#define WS_SUSPEND 20000
__device__ __forceinline__ void mbar_wait_sleep(uint32_t a, int parity) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
               "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, %2;\n"
               "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}" :: "r"(a), "r"(parity), "n"(WS_SUSPEND) : "memory");
}
__device__ __forceinline__ void mbar_arrive_a(uint32_t a) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx_a(uint32_t a, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_g2s_a(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 r;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a));
  return r;
}
__device__ __forceinline__ uint32_t lds32(uint32_t a) {
  uint32_t r;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(r) : "r"(a));
  return r;
}
__device__ __forceinline__ uint32_t lds16(uint32_t a) {
  uint32_t r;
  asm volatile("ld.shared.u16 %0, [%1];" : "=r"(r) : "r"(a));
  return r;
}
__device__ __forceinline__ void mbar_init(uint64_t* b, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(ws_u32(b)), "r"(count) : "memory");
}
__device__ __forceinline__ uint64_t pol_first() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
__device__ __forceinline__ uint64_t pol_last() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p; }  // evict_last: activations only (x / B operand), never weights
__device__ __forceinline__ void cbar() { asm volatile("bar.sync 1, 256;" ::: "memory"); }
#define WS_LK 1
#define WS_LW 2
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_arrive_noinc(uint32_t bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx_only(uint32_t a, uint32_t bytes) {
  asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive_cnt(uint32_t a, uint32_t cnt) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(cnt) : "memory");
}
@@WGMMA@@
__device__ __forceinline__ int ws_npad(int pc) {
  @@NPAD@@
}
__device__ __forceinline__ int ws_cost(int np) {
  @@COST@@
}
__device__ __forceinline__ int ws_cost2(int np) {
  @@COST2@@
}
#define WS_NCLS @@NCLS@@
__device__ __forceinline__ int ws_clsw(int k) {
  @@CLSW@@
}
__device__ __forceinline__ int ws_cls(int np) {
  @@CLS@@
}
#define WS_XPRE 2
#define WS_RTNOST 1
#define WS_GEARLY 1
#define WS_RTPAR 1
#define WS_RTW0 0
#define WS_VALT 1
#define WS_GNODEP 1
#define WS_VB (WS_VALT ? 0x80000000 : 0)
#define WS_TLD 128
#define WS_PF 1
#define WS_NBK(g) (((g) && WS_PF) ? 8 : 12)
__device__ __forceinline__ bool cbar_and(bool p) {
  uint32_t r;
  asm volatile("{\n.reg .pred P1, P2;\nsetp.ne.u32 P1, %1, 0;\nbar.red.and.pred P2, 1, 256, P1;\nselp.u32 %0, 1, 0, P2;\n}"
               : "=r"(r) : "r"((uint32_t)p) : "memory");
  return r != 0;
}
// WS path routing (T > 256 only; at T 65..256 the router kernels build this table themselves): per-expert
// token lists, padded slot classes (WS_NSET) and the self-validating work table of the WS GEMMs.
template <int NW>
__global__ void __launch_bounds__(NW * 32) moe_route_ws(const int* __restrict__ ids, int L, int ls, int ne, int lcap,
                                                         int* __restrict__ rtab, int* __restrict__ pos_out) {
  static_assert(NW == 32 && NE_MAX == 32, "warp e scans expert e over the 32 warps");
  cudaTriggerProgrammaticLaunchCompletion();
  __shared__ int wc[NW][NE_MAX + 1];
  __shared__ int s_ct[NE_MAX];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  constexpr int RB = 4;
  const int nb = (L + 31) >> 5;
  const int b0 = warp * nb / NW, nbw = (warp + 1) * nb / NW - b0;
  const int nbmax = (nb + NW - 1) / NW;
  int key[RB];
#pragma unroll
  for (int k = 0; k < RB; ++k) key[k] = k < nbmax ? __ldcg(ids + min((b0 + k) * 32 + lane, L - 1)) : 0;
#pragma unroll
  for (int k = 0; k < RB; ++k) { const int i = (b0 + k) * 32 + lane; key[k] = (k < nbw && i < L) ? key[k] - ls : -1; }
  int cnt = 0;
  int rkc[RB], rkr[RB];
#pragma unroll
  for (int k = 0; k < RB; ++k) { rkc[k] = 0; rkr[k] = 0; }
#pragma unroll
  for (int k = 0; k < RB; ++k) {
    if (k >= nbmax) break;
    const bool valid = (unsigned)key[k] < (unsigned)ne;
    uint32_t bm[5];
#pragma unroll
    for (int b = 0; b < 5; ++b) bm[b] = __ballot_sync(0xffffffffu, (key[k] >> b) & 1);
    const uint32_t vm = __ballot_sync(0xffffffffu, valid);
    rkc[k] = __popc(key_mask(lane, bm, vm));
    rkr[k] = __popc(key_mask(key[k] & 31, bm, vm) & lanemask_lt());
    cnt += rkc[k];
  }
  wc[warp][lane] = lane < ne ? cnt : 0;
  __syncthreads();
  {
    const int c = wc[lane][warp];
    int inc = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int t = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += t; }
    wc[lane][warp] = inc - c;
    if (lane == 31) s_ct[warp] = inc;
  }
  __syncthreads();
  const int ct = s_ct[lane];
  const int psz = (ct + 7) & ~7;
  int inc = psz;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) { const int t = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += t; }
  const int offp = inc - psz;
  {
    int base = offp + wc[warp][lane];
#pragma unroll
    for (int k = 0; k < RB; ++k) {
      if (k >= nbmax) break;
      const int i = (b0 + k) * 32 + lane;
      const bool valid = (unsigned)key[k] < (unsigned)ne;
      const int slot = __shfl_sync(0xffffffffu, base, key[k] & 31) + rkr[k];
      base += rkc[k];
      if (valid) st_relaxed_u32(reinterpret_cast<unsigned*>(pos_out + i), (unsigned)slot);
      else if (k < nbw && i < L) st_relaxed_u32(reinterpret_cast<unsigned*>(pos_out + i), (unsigned)-2);
    }
  }
  if (warp == 0) {
    const int nfull = ct / WS_NMAX, rem = ct - nfull * WS_NMAX;
    const int npr = rem > 0 ? ws_npad(rem) : 0, kr = rem > 0 ? ws_cls(npr) : 0;
    const unsigned long long cntp = (unsigned long long)nfull + (rem > 0 ? 1ull << (10 * kr) : 0ull);
    unsigned long long incp = cntp;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const unsigned long long t = __shfl_up_sync(0xffffffffu, incp, o); if (lane >= o) incp += t; }
    const unsigned long long totp = __shfl_sync(0xffffffffu, incp, 31), excp = incp - cntp;
    int o0 = 0, c1 = 0, c2 = 0;
    int offr = 0, cp1r = 0, cp2r = 0;
    int cf1 = 0, cf2 = 0;
#pragma unroll
    for (int k = 0; k < WS_NCLS; ++k) {
      const int tk = (int)((totp >> (10 * k)) & 0x3ff), npk = ws_clsw(k);
      const int k1 = 32 * (WS_UPT * ws_cost(npk) + WS_T0), k2 = 16 * (WS_UPT * ws_cost2(npk) + WS_T02);
      if (k == 0) { cf1 = k1; cf2 = k2; }
      if (k == kr) {
        const int e_ = (int)((excp >> (10 * k)) & 0x3ff) + (k == 0 ? nfull : 0);
        offr = o0 + e_; cp1r = c1 + e_ * k1; cp2r = c2 + e_ * k2;
      }
      o0 += tk; c1 += tk * k1; c2 += tk * k2;
    }
    const int e0 = (int)(excp & 0x3ff);
    const int w0 = ws_cost(WS_NMAX), w20 = ws_cost2(WS_NMAX);
    for (int c = 0; c < nfull; ++c) rtab[WS_P2 + e0 + c] = ((e0 + c) * cf2) | WS_VB;
    if (rem > 0) rtab[WS_P2 + offr] = cp2r | WS_VB;
#pragma unroll 1
    for (int r = 0; r < WS_TREP; ++r) {
      int* rr = rtab + r * 644;
      for (int c = 0; c < nfull; ++c)
        reinterpret_cast<int4*>(rr + 4)[e0 + c] = make_int4((lane | (WS_NMAX << 8) | (w0 << 16) | (w20 << 24)) | WS_VB, (offp + c * WS_NMAX) | WS_VB, WS_NMAX | WS_VB, ((e0 + c) * cf1) | WS_VB);
      if (rem > 0)
        reinterpret_cast<int4*>(rr + 4)[offr] = make_int4((lane | (npr << 8) | (ws_cost(npr) << 16) | (ws_cost2(npr) << 24)) | WS_VB, (offp + nfull * WS_NMAX) | WS_VB, rem | WS_VB, cp1r | WS_VB);
      if (lane == 31) { rr[0] = o0 | WS_VB; rr[1] = c1 | WS_VB; rr[2] = inc | WS_VB; rr[3] = c2 | WS_VB; }
    }
  }
}
#define WS_GATHER_CTAS 264
#define WS_GXT 4
// Gather the routed tokens' activations into expert order (WS path, T > 256)
__global__ void __launch_bounds__(256) moe_gather_ws(const int* __restrict__ pos, const uint32_t* __restrict__ x,
                                                     uint4* __restrict__ xs, int lcap, int M) {
  cudaTriggerProgrammaticLaunchCompletion();
  const int nthr = gridDim.x * 256, gt = blockIdx.x * 256 + threadIdx.x, ntask = M * 512;
  const int lane = threadIdx.x & 31;
  uint4 v[WS_GXT];
#pragma unroll
  for (int k = 0; k < WS_GXT; ++k) {
    const int j = gt + k * nthr;
    if (j < ntask) {
      const uint32_t* src = x + (size_t)(j >> 9) * 2048 + ((j >> 3) & 63) * 32 + (j & 7);
      v[k].x = __ldcg(src); v[k].y = __ldcg(src + 8); v[k].z = __ldcg(src + 16); v[k].w = __ldcg(src + 24);
    }
  }
  int pv[WS_GXT];
#pragma unroll
  for (int k = 0; k < WS_GXT; ++k) {
    const int j = gt + k * nthr;
    pv[k] = j < ntask ? (int)ld_relaxed_u32(reinterpret_cast<const unsigned*>(pos) + (j >> 9) * 8 + (lane & 7)) : -2;
  }
  unsigned spin_ = 0;
  for (;;) {
    bool ok = true;
#pragma unroll
    for (int k = 0; k < WS_GXT; ++k) ok &= pv[k] != -1;
    if (__all_sync(0xffffffffu, ok)) break;
    __nanosleep(100);
    if (++spin_ > NORM_SPIN_LIMIT) __trap();
#pragma unroll
    for (int k = 0; k < WS_GXT; ++k) {
      const int j = gt + k * nthr;
      if (pv[k] == -1) pv[k] = (int)ld_relaxed_u32(reinterpret_cast<const unsigned*>(pos) + (j >> 9) * 8 + (lane & 7));
    }
  }
#pragma unroll
  for (int k = 0; k < WS_GXT; ++k) {
    const int j = gt + k * nthr;
    if (j < ntask) {
      unsigned m = __ballot_sync(0xffffffffu, pv[k] >= 0) & 0xffu;
      uint4* dst = xs + (size_t)((j >> 3) & 63) * lcap * 8;
      const int c = j & 7;
      while (m) {
        const int r = __ffs(m) - 1;
        m &= m - 1;
        const int sl = __shfl_sync(0xffffffffu, pv[k], r);
        dst[(size_t)sl * 8 + (c ^ (sl & 7))] = v[k];
      }
    }
  }
}
#define WS_H0 400
#define WS_H02 40
__device__ __forceinline__ unsigned ws_ramp_t(int c, int P, int w, int ntiles) {
#if WS_G2RI > 0
  if (ntiles == 16) {
    constexpr unsigned KQ = (unsigned)(WS_G2RI * 65536 / 1000);
    const unsigned T = (unsigned)((unsigned long long)c * (unsigned)w / (unsigned)P);
    const unsigned A = (unsigned)w / (unsigned)P;
    if (A < 8u) return T;
    const unsigned m = (unsigned)(c * (P - c)) * KQ / (unsigned)P;
    return T + (unsigned)(((unsigned long long)A * m) >> 16);
  }
#endif
  return (unsigned)((unsigned long long)c * (unsigned)w / (unsigned)P);
}
__device__ __forceinline__ void ws_g2_wait(const int* cnt) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(cnt) : "memory");
  while (v < 32) {
    __nanosleep(WS_G2FNS);
    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(cnt) : "memory");
  }
  asm volatile("fence.proxy.async.global;" ::: "memory");
}
__device__ __forceinline__ int ws_ustart(int c, int P, const int4* ch, int nch, int wtot, int ntiles) {
  const unsigned U = ntiles * WS_UPT;
  if (c >= P) return nch * U;
  const unsigned hh = ntiles == 32 ? WS_H0 : WS_H02;
  unsigned T = ws_ramp_t(c, P, wtot + hh, ntiles);
  T = T > hh ? T - hh : 0u;
  int lo = 0, hi = nch - 1;
  while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if ((unsigned)ch[mid].w <= T) lo = mid; else hi = mid - 1; }
  const unsigned w = (ch[lo].x >> 16) & 0xff;
  const unsigned t0 = ntiles == 32 ? WS_T0 : WS_T02;
  const unsigned tc = WS_UPT * w + t0;
  const unsigned off = T - (unsigned)ch[lo].w;
  const unsigned tile = off / tc, rem = off - tile * tc;
  const unsigned uin = rem <= t0 ? 0u : min((unsigned)WS_UPT, (rem - t0 + w - 1) / w);
  return lo * U + tile * WS_UPT + uin;
}
__device__ __forceinline__ int ws_ustart_warp(int c, int P, const int4* ch, int nch, int wtot, int ntiles) {
  const unsigned U = ntiles * WS_UPT;
  if (c >= P) return nch * U;
  if (nch == 0) return 0;
  const unsigned hh = ntiles == 32 ? WS_H0 : WS_H02;
  unsigned T = ws_ramp_t(c, P, wtot + hh, ntiles);
  T = T > hh ? T - hh : 0u;
  const int lane = threadIdx.x & 31;
  int cnt = 0;
  for (int j0 = 0; j0 < nch; j0 += 32) {
    const int j = j0 + lane;
    cnt += __popc(__ballot_sync(0xffffffffu, j < nch && (unsigned)ch[j].w <= T));
  }
  const int lo = cnt - 1;
  const unsigned w = (ch[lo].x >> 16) & 0xff;
  const unsigned t0 = ntiles == 32 ? WS_T0 : WS_T02;
  const unsigned tc = WS_UPT * w + t0;
  const unsigned off = T - (unsigned)ch[lo].w;
  const unsigned tile = off / tc, rem = off - tile * tc;
  const unsigned uin = rem <= t0 ? 0u : min((unsigned)WS_UPT, (rem - t0 + w - 1) / w);
  return lo * U + tile * WS_UPT + uin;
}
#define WS_NB 12
template <int NB = WS_NB>
__device__ __forceinline__ int ws_bnd(const int* bnd, int c, int P, const int4* ch, int nch, int wtot, int ntiles) {
  const int d = c - (int)blockIdx.x;
  return d < NB ? bnd[d] : ws_ustart(c, P, ch, nch, wtot, ntiles);
}
struct WsPipe { int s, ph; };
template <int N, bool G1, bool S6>
__device__ __forceinline__ void ws_segment(uint32_t k6, uint32_t abase, uint32_t fullb, uint32_t emptyb, uint32_t pdbar, uint64_t dbase, WsPipe& pp,
                                           int kb, int ke, int item, int ntiles, int4 chn, const int4* ch, int nch, int wtot,
                                           const float* __restrict__ gs, int ls, int lcap, __nv_bfloat16* __restrict__ out,
                                           const __nv_bfloat16* __restrict__ nw, float* __restrict__ ssq,
                                           float* __restrict__ wsp, int* __restrict__ flags, const int* bnd,
                                           bool tp, uint32_t partb
                                           ) {
  const int tid = threadIdx.x - 128, warp = tid >> 5, lane = tid & 31;
  const int v = warp >> 2, w = warp & 3;
  float acc[2][N / 2];
#pragma unroll
  for (int b = 0; b < 2; ++b)
#pragma unroll
    for (int i = 0; i < N / 2; ++i) acc[b][i] = 0.f;
  uint32_t H0[2][8], H1[2][8];
  const int e = chn.x & 0xff, s0 = chn.y, pc = chn.z;
  const int tile = item % ntiles;
  const int g = lane >> 2, t = lane & 3;
  const float sc = __ldg(gs + ls + e) * (S6 ? 16384.f : 128.f);
  int h0[2];
  if (!G1) {
#pragma unroll
    for (int b = 0; b < 2; ++b) h0[b] = tile * 256 + (v * 8 + b * 4 + w) * 16 + 2 * g;
  }
  const int P = gridDim.x;
  const bool head = (kb == 0 && ke < WS_UPT);
  bool one_partner = false, pre = false;
#define WS_PREFN 0
#define WSTP 1
  constexpr bool PREF = (N <= WS_PREFN);
  float pacc[2][PREF ? N / 2 : 1];
  if (head) {
    one_partner = ws_bnd<WS_NBK(G1)>(bnd, blockIdx.x + 2, P, ch, nch, wtot, ntiles) >= (item + 1) * WS_UPT;
    if (PREF && one_partner) {
      int f;
      asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(f) : "l"(flags + blockIdx.x + 1) : "memory");
      if (f) {
        pre = true;
        const float* src = wsp + (size_t)(blockIdx.x + 1) * WS_SLOT;
#pragma unroll
        for (int b = 0; b < 2; ++b)
#pragma unroll
          for (int i = 0; i < (PREF ? N / 2 : 1); ++i) pacc[b][i] = __ldcg(src + (b * (N / 2) + i) * 256 + tid);
      }
    }
  }
  const uint32_t oc0 = ((v * 8 + w) * 32 + lane) * 16, oc1 = ((v * 8 + 4 + w) * 32 + lane) * 16;
  const uint32_t osc = WS_KGU * WS_A + ((v * 4 + w) * 32 + lane) * 4;
  const uint32_t osh = WS_KGU * WS_A + 1024 + ((v * 4 + w) * 32 + lane) * 2;
  int sprev = -1, k = kb;
  auto unit = [&]() {
    const int cs_ = pp.s, par = pp.ph;
    if (++pp.s == WS_S) { pp.s = 0; pp.ph ^= 1; }
    mbar_wait_a(fullb + cs_ * 8, par);
    const uint32_t sa = abase + cs_ * WS_AST;
    const uint64_t dstage = dbase + (uint64_t)(cs_ * (WS_BST >> 4));
    uint4 cc0[WS_KGU], cc1[WS_KGU];
    uint32_t ccs[WS_KGU];
#pragma unroll
    for (int q = 0; q < WS_KGU; ++q) {
      cc0[q] = lds128(sa + q * WS_A + oc0); cc1[q] = lds128(sa + q * WS_A + oc1);
      if (S6) ccs[q] = q == 0 ? lds32(sa + osc) : lds16(sa + osh);
      else ccs[q] = lds32(sa + q * WS_SC + osc);
    }
#pragma unroll
    for (int q = 0; q < WS_KGU; ++q) {
      const uint4 c0 = cc0[q], c1 = cc1[q];
      const uint32_t cs = ccs[q];
      uint32_t s20, s21;
      if (S6) {
        constexpr uint32_t M6 = 0x03F003F0u;
        const uint32_t lo = ccs[0], hi = ccs[1];
        if (q == 0) {
          s20 = (lo & M6) | k6;
          s21 = ((lo >> 6) & M6) | k6;
        } else {
          s20 = (((hi & 0xFCFCu) * 0x404u) & M6) | k6;
          s21 = (((lo << 4) + hi * 0x01000001u) & M6) | k6;
        }
      } else {
        s20 = __byte_perm(cs, 0u, 0x4140u) * 16u + 0x76807680u; s21 = __byte_perm(cs, 0u, 0x4342u) * 16u + 0x76807680u;
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint32_t (&A)[2][8] = h ? H1 : H0;
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
          const int j = 2 * h + jj;
          const uint32_t q0 = j == 0 ? c0.x : j == 1 ? c0.y : j == 2 ? c0.z : c0.w;
          const uint32_t q1 = j == 0 ? c1.x : j == 1 ? c1.y : j == 2 ? c1.z : c1.w;
          A[0][4 * jj + 0] = bmul_lo(q0 & 0x81C081C0u, s20);
          A[0][4 * jj + 1] = bmul_hi(__funnelshift_l(q0, q0, 10) & 0x81C081C0u, s20);
          A[0][4 * jj + 2] = bmul_lo(__funnelshift_l(q0, q0, 13) & 0x81C081C0u, s20);
          A[0][4 * jj + 3] = bmul_hi(((q0 & 0x001B001Bu) * 0x4108u) & 0x81C081C0u, s20);
          A[1][4 * jj + 0] = bmul_lo(q1 & 0x81C081C0u, s21);
          A[1][4 * jj + 1] = bmul_hi(__funnelshift_l(q1, q1, 10) & 0x81C081C0u, s21);
          A[1][4 * jj + 2] = bmul_lo(__funnelshift_l(q1, q1, 13) & 0x81C081C0u, s21);
          A[1][4 * jj + 3] = bmul_hi(((q1 & 0x001B001Bu) * 0x4108u) & 0x81C081C0u, s21);
        }
        ws_fence();
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
          const uint64_t d = dstage + (uint64_t)(q * (WS_BMAX >> 4) + 2 * (2 * h + jj));
          wgmma_bf16<N>(acc[0], A[0][4 * jj], A[0][4 * jj + 1], A[0][4 * jj + 2], A[0][4 * jj + 3], d);
          wgmma_bf16<N>(acc[1], A[1][4 * jj], A[1][4 * jj + 1], A[1][4 * jj + 2], A[1][4 * jj + 3], d);
        }
        ws_commit();
        ws_wait<1>();
        if (q == 0 && h == 0)
          asm volatile("{\n .reg .pred p;\n setp.ge.s32 p, %1, 0;\n @p mbarrier.arrive.shared::cta.b64 _, [%0];\n}"
                       :: "r"(emptyb + sprev * 8), "r"(sprev) : "memory");
      }
    }
    sprev = cs_;
    ++k;
  };
  while (k < ke) unit();
  ws_wait<0>();
  mbar_arrive_a(emptyb + sprev * 8);
  const int ctid = tid;
  if (kb > 0) {
    float* dst = wsp + (size_t)blockIdx.x * WS_SLOT;
#pragma unroll
    for (int b = 0; b < 2; ++b)
#pragma unroll
      for (int i = 0; i < N / 2; ++i) dst[(b * (N / 2) + i) * 256 + ctid] = acc[b][i];
    __syncwarp();
    if (lane == 0) mbar_arrive_a(pdbar);
    return;
  }
  if (WSTP && tp) {
    mbar_wait_a(partb, 0);
#pragma unroll
    for (int b = 0; b < 2; ++b)
#pragma unroll
      for (int i = 0; i < N / 2; ++i) {
        const int r = b * (N / 2) + i;
        int st = pp.s + r / 16;
        if (st >= WS_S) st -= WS_S;
        acc[b][i] += __uint_as_float(lds32(abase + st * WS_AST + (r % 16) * 1024 + ctid * 4));
      }
  } else if (head && PREF && one_partner) {
    if (!pre) {
      const float* src = wsp + (size_t)(blockIdx.x + 1) * WS_SLOT;
      int f;
      do {
        asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(f) : "l"(flags + blockIdx.x + 1) : "memory");
        if (!f) __nanosleep(64);
      } while (!f);
#pragma unroll
      for (int b = 0; b < 2; ++b)
#pragma unroll
        for (int i = 0; i < (PREF ? N / 2 : 1); ++i) pacc[b][i] = __ldcg(src + (b * (N / 2) + i) * 256 + ctid);
    }
#pragma unroll
    for (int b = 0; b < 2; ++b)
#pragma unroll
      for (int i = 0; i < (PREF ? N / 2 : 1); ++i) acc[b][i] += pacc[b][i];
    cbar();
    if (ctid == 0) flags[blockIdx.x + 1] = 0;
  } else if (head) {
    const int iend = (item + 1) * WS_UPT;
    for (int c2 = blockIdx.x + 1; c2 < P; ++c2) {
      const int u2 = ws_bnd<WS_NBK(G1)>(bnd, c2, P, ch, nch, wtot, ntiles);
      if (u2 >= iend) break;
      if (ws_bnd<WS_NBK(G1)>(bnd, c2 + 1, P, ch, nch, wtot, ntiles) == u2) continue;
      if (ctid == 0) {
        int f;
        do {
          asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(f) : "l"(flags + c2) : "memory");
          if (!f) __nanosleep(64);
        } while (!f);
        flags[c2] = 0;
      }
      cbar();
      const float* src = wsp + (size_t)c2 * WS_SLOT;
#pragma unroll
      for (int b = 0; b < 2; ++b)
#pragma unroll
        for (int i = 0; i < N / 2; ++i) acc[b][i] += __ldcg(src + (b * (N / 2) + i) * 256 + ctid);
    }
  }
  if (G1) {
    const int G2 = 2 * tile + v;
    __nv_bfloat162* ep[2];
#pragma unroll
    for (int cc = 0; cc < 2; ++cc) {
      const int sl0 = s0 + 2 * t + cc;
      ep[cc] = reinterpret_cast<__nv_bfloat162*>(out + ((size_t)G2 * lcap + sl0) * 64 + ((g ^ (sl0 & 7)) << 3) + 2 * w);
    }
#pragma unroll
    for (int i = 0; i < N / 8; ++i)
#pragma unroll
      for (int cc = 0; cc < 2; ++cc) {
        const float g0 = acc[0][4 * i + cc] * sc, g1 = acc[0][4 * i + 2 + cc] * sc;
        const float u0 = acc[1][4 * i + cc] * sc, u1 = acc[1][4 * i + 2 + cc] * sc;
        const float h0 = g0 / (1.f + __expf(-g0)) * u0, h1 = g1 / (1.f + __expf(-g1)) * u1;
        const __nv_bfloat162 hv = __floats2bfloat162_rn(h0, h1);
        if (8 * i + 2 * t + cc < pc) ep[cc][i * 256] = hv;
      }
  } else {
    unsigned* eq[2][2];
#pragma unroll
    for (int b = 0; b < 2; ++b)
#pragma unroll
      for (int cc = 0; cc < 2; ++cc) eq[b][cc] = reinterpret_cast<unsigned*>(out) + (((size_t)(s0 + 2 * t + cc) * KDIM + h0[b]) >> 1);
#pragma unroll
    for (int i = 0; i < N / 8; ++i)
#pragma unroll
      for (int cc = 0; cc < 2; ++cc) {
#pragma unroll
        for (int b = 0; b < 2; ++b) {
          const float y0 = acc[b][4 * i + cc] * sc, y1 = acc[b][4 * i + 2 + cc] * sc;
          const __nv_bfloat162 b2 = __floats2bfloat162_rn(y0, y1);
          const uint32_t yw = ycanon(*reinterpret_cast<const uint32_t*>(&b2));
          if (8 * i + 2 * t + cc < pc) st_relaxed_u32(eq[b][cc] + (size_t)i * (4 * KDIM), yw);
        }
      }
  }
}
// Warp-specialized expert GEMM (one CTA per SM): a producer warp streams NVFP4 weight units with TMA bulk copies,
// two consumer warpgroups dequantize to BF16 and run wgmma; work is split by the cost-weighted table.
// GEMM2 starts on a chunk as soon as GEMM1 has finished it (per-chunk counters, WS_G2F).
template <bool G1, bool S6>
__global__ void __launch_bounds__(WS_THREADS, 1)
moe_ws(const int* __restrict__ rtab, const unsigned char* __restrict__ wc, const unsigned char* __restrict__ wsc,
       const float* __restrict__ gs, const __nv_bfloat16* __restrict__ bsrc, int lcap, int ntiles,
       __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ nw, float* __restrict__ ssq,
       float* __restrict__ wsp, int* __restrict__ flags, int ls, uint32_t k6
       ) {
  constexpr int NTILES = G1 ? 32 : 16;
  constexpr int LK = G1 ? WS_LK : 0;
  ntiles = NTILES;
  extern __shared__ unsigned char ws_raw[];
  unsigned char* sm = reinterpret_cast<unsigned char*>((reinterpret_cast<uintptr_t>(ws_raw) + 1023) & ~(uintptr_t)1023);
  __shared__ __align__(8) uint64_t bar_full[WS_S], bar_empty[WS_S], bar_pd, bar_part;
  __shared__ int4 ch[WS_MAXCH];
  __shared__ int s_bnd[WS_NB];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if constexpr (G1) {
    __shared__ __align__(8) uint64_t bar_rng;
    __shared__ int s_pi[6];
    __shared__ unsigned long long s_pia;
    if (tid == 0) {
#pragma unroll
      for (int i = 0; i < WS_S; ++i) {
        mbar_init(&bar_full[i], LK > 0 ? 1 + 32 * WS_LW : 2); mbar_init(&bar_empty[i], WSSYNCW == 2 ? 8 * 32 : 8);
      }
      mbar_init(&bar_pd, 8);
      mbar_init(&bar_part, 1);
      mbar_init(&bar_rng, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    cudaTriggerProgrammaticLaunchCompletion();
    uint32_t bbase = ws_u32(sm), fullb = ws_u32(bar_full), emptyb = ws_u32(bar_empty), pdbar = ws_u32(&bar_pd);
    asm volatile("" : "+r"(bbase), "+r"(fullb), "+r"(emptyb), "+r"(pdbar));
    const uint32_t abase = bbase + WS_S * WS_BST;
    const uint32_t rngb = ws_u32(&bar_rng);
    if (warp < 4) {
      asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(WS_REGP) : "memory");
      if (warp == 0) {
        if (lane == 0) {
          const uint64_t pw = pol_first();
          int s = 0, ph = 0;
          mbar_wait_sleep(rngb, 0);
          const int ub = s_pi[0], ue = s_pi[1], tmi = s_pi[2];
          const unsigned char* wa = reinterpret_cast<const unsigned char*>(s_pia);
          int kb = s_pi[3], ke = s_pi[4];
          uint32_t UB = (uint32_t)s_pi[5];
          int u = ub;
          const int kl = LK > 0 ? max(0, min(LK, ke - kb)) : 0;
          int nf = kl - WS_S;
          if (LK > 0) {
            wa += kl * UB; kb += kl; u += kl;
            s = kl; if (s == WS_S) { s = 0; ph = 1; }
          }
          for (; u < ue;) {
            for (int k = kb; k < ke; ++k) {
              mbar_wait_sleep(emptyb + s * 8, ph ^ 1);
              if (LK > 0) {
                if ((unsigned)nf < (unsigned)kl) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                ++nf;
                mbar_expect_tx_only(fullb + s * 8, UB);
                bulk_g2s_a(abase + s * WS_AST, wa, UB, fullb + s * 8, pw);
                mbar_arrive_cnt(fullb + s * 8, 32 * WS_LW);
              } else
              {
              mbar_expect_tx_a(fullb + s * 8, UB);
              bulk_g2s_a(abase + s * WS_AST, wa, UB, fullb + s * 8, pw);
              }
              wa += UB;
              if (++s == WS_S) { s = 0; ph ^= 1; }
            }
            u += ke - kb;
            if (u < ue) {
              const int item = u / WS_UPT, ac = item / ntiles, tile = item - ac * ntiles;
              kb = u - item * WS_UPT; ke = min(WS_UPT, kb + (ue - u));
              const bool six = S6 && ((ch[ac].x >> 8) & 0xff) <= WS6N;
              UB = six ? WS_AST6 : WS_AST;
              wa = (six ? wsc : wc) + ((size_t)((ch[ac].x & 0xff) * ntiles + tile) * WS_UPT + kb) * UB;
            }
          }
          if (tmi >= 0) {
            const int tmapn = tmi;
            const int c1 = blockIdx.x + 1;
            int f;
            do {
              asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(f) : "l"(flags + c1) : "memory");
              if (!f) __nanosleep(64);
            } while (!f);
            flags[c1] = 0;
            asm volatile("fence.proxy.async.global;" ::: "memory");
            const uint32_t partb = ws_u32(&bar_part);
            mbar_expect_tx_a(partb, (uint32_t)tmapn * 1024u);
            const float* psrc = wsp + (size_t)c1 * WS_SLOT;
            for (int r = 0; r < tmapn; r += 16) {
              mbar_wait_sleep(emptyb + s * 8, ph ^ 1);
              if (LK > 0) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
              bulk_g2s_a(abase + s * WS_AST, psrc + r * 256, (uint32_t)min(16, tmapn - r) * 1024u, partb, pw);
              if (++s == WS_S) { s = 0; ph ^= 1; }
            }
          }
        }
      } else if (warp == 1) {
        if (lane == 0) {
          const uint64_t pb = pol_last();  // evict_last: activations only (x / B operand), never weights
          const size_t qstep = (size_t)lcap * 64;
          mbar_wait_sleep(rngb, 0);
          const int ub = s_pi[0], ue = s_pi[1];
          int u = ub, kb = 0, ke = 0;
          uint32_t nb = 0;
          const __nv_bfloat16* bb = bsrc;
          auto seg = [&]() {
            const int item = u / WS_UPT;
            kb = u - item * WS_UPT; ke = min(WS_UPT, kb + (ue - u));
            const int4 c = ch[item / ntiles];
            nb = (uint32_t)(((c.x >> 8) & 0xff) * 128);
            bb = bsrc + ((size_t)(kb * WS_KGU) * lcap + c.y) * 64;
          };
          if (u < ue) seg();
          cudaGridDependencySynchronize();
          int s = 0, ph = 0;
          while (u < ue) {
            for (int k = kb; k < ke; ++k) {
              mbar_wait_sleep(emptyb + s * 8, ph ^ 1);
              mbar_expect_tx_a(fullb + s * 8, WS_KGU * nb);
#pragma unroll
              for (int q = 0; q < WS_KGU; ++q) bulk_g2s_a(bbase + s * WS_BST + q * WS_BMAX, bb + q * qstep, nb, fullb + s * 8, pb);
              bb += WS_KGU * qstep;
              if (++s == WS_S) { s = 0; ph ^= 1; }
            }
            u += ke - kb;
            if (u < ue) seg();
          }
        }
      } else {
        mbar_wait_sleep(rngb, 0);
        const int ub = s_pi[0], ue = s_pi[1];
        if (LK > 0 && warp < 2 + WS_LW) {
          const int wkb = s_pi[3], wke = s_pi[4];
          const uint32_t wub = (uint32_t)s_pi[5];
          const int kl = max(0, min(LK, wke - wkb));
          const int lt = tid - 64;
          const unsigned char* src = reinterpret_cast<const unsigned char*>(s_pia) + lt * 16;
          uint32_t dst = abase + lt * 16;
          const uint32_t lim = wub - lt * 16;
          for (int j = 0; j < kl; ++j) {
            for (uint32_t o = 0; o < lim; o += WS_LW * 512) cp_async16(dst + o, src + o);
            cp_async_arrive_noinc(fullb + j * 8);
            src += wub; dst += WS_AST;
          }
        }
        if (warp == 2 && lane == 0 && ub < ue && ub % WS_UPT != 0) {
          mbar_wait_sleep(pdbar, 0);
          asm volatile("fence.acq_rel.gpu;" ::: "memory");
          asm volatile("st.relaxed.gpu.global.b32 [%0], %1;" :: "l"(flags + blockIdx.x), "r"(1) : "memory");
        }
      }
      return;
    }
    int ctid = tid - 128;
    asm volatile("" : "+r"(ctid));
    int nch, wtot;
    {
      const int* rt1 = rtab + (WS_TREP > 1 ? (int)(blockIdx.x % WS_TREP) * 644 : 0);
      int lim = WS_TLD;
      for (;;) {
        const unsigned h0 = ld_relaxed_u32(reinterpret_cast<const unsigned*>(rt1)), h1 = ld_relaxed_u32(reinterpret_cast<const unsigned*>(rt1) + 1);
        const int n_ = (int)(h0 & 0x7fffffffu);
        bool ok = (h0 >> 31) && (h1 >> 31);
        if (ctid < lim) {
          const uint4 c = ld_relaxed_v4(reinterpret_cast<const uint4*>(rt1 + 4) + ctid);
          if (ctid < n_) ok = ok && (c.x >> 31) && (c.y >> 31) && (c.z >> 31) && (c.w >> 31);
          ch[ctid] = make_int4((int)(c.x & 0x7fffffffu), (int)(c.y & 0x7fffffffu), (int)(c.z & 0x7fffffffu), (int)(c.w & 0x7fffffffu));
        }
        if (cbar_and(ok)) {
          if (n_ <= lim) { nch = n_; wtot = (int)(h1 & 0x7fffffffu); break; }
          lim = WS_MAXCH;
          continue;
        }
        __nanosleep(128);
      }
    }
    const int P = gridDim.x;
    {
      const int b = ws_ustart_warp(blockIdx.x + warp - 4, P, ch, nch, wtot, ntiles);
      if (lane == 0) s_bnd[warp - 4] = b;
    }
    cbar();
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(WS_REGC) : "memory");
    const int ub = s_bnd[0], ue = s_bnd[1];
    bool tmap = false;
    int tmapn = 0;
    if (ub < ue && (ue % WS_UPT) != 0) {
      const int tstart = (ue / WS_UPT) * WS_UPT;
      if (ub <= tstart && ws_bnd<WS_NBK(G1)>(s_bnd, blockIdx.x + 2, gridDim.x, ch, nch, wtot, ntiles) >= tstart + WS_UPT) {
        tmap = true;
        tmapn = (ch[(tstart / WS_UPT) / ntiles].x >> 8) & 0xff;
      }
    }
    if (tid == 128) {
      const int wu0 = min(ub, ue - 1);
      const int wit0 = max(wu0, 0) / WS_UPT;
      const int wkb = max(wu0, 0) - wit0 * WS_UPT, wke = min(WS_UPT, wkb + (ue - ub));
      const int wac0 = wit0 / ntiles, wtile0 = wit0 - wac0 * ntiles;
      const int4 cw0 = ch[min(wac0, WS_MAXCH - 1)];
      const bool wsix0 = S6 && ((cw0.x >> 8) & 0xff) <= WS6N;
      const uint32_t wub = wsix0 ? WS_AST6 : WS_AST;
      s_pia = reinterpret_cast<unsigned long long>((wsix0 ? wsc : wc) + ((size_t)((cw0.x & 0xff) * ntiles + wtile0) * WS_UPT + wkb) * wub);
      s_pi[0] = ub; s_pi[1] = ue; s_pi[2] = tmap ? tmapn : -1; s_pi[3] = wkb; s_pi[4] = wke; s_pi[5] = (int)wub;
      mbar_arrive_a(rngb);
    }
    uint64_t dbase = ws_desc(bbase);
    asm volatile("" : "+l"(dbase));
    WsPipe pp{0, 0};
    const uint32_t partb_c = ws_u32(&bar_part);
    int u = ub;
    while (u < ue) {
      const int item = u / WS_UPT, kb = u - item * WS_UPT;
      const int ke = min(WS_UPT, kb + (ue - u));
      const int ac = item / ntiles;
      const int4 chn = ch[ac];
      const bool tp_ = tmap && u + (ke - kb) >= ue;
#define WSEG(NN) ws_segment<NN, G1, S6 && (NN <= WS6N)>(k6, abase, fullb, emptyb, pdbar, dbase, pp, kb, ke, item, ntiles, chn, ch, nch, wtot, gs, ls, lcap, out, nw, ssq, wsp, flags, s_bnd, tp_, partb_c)
      {
        const int np_ = (chn.x >> 8) & 0xff;
@@CASES@@
      }
#undef WSEG
      u += ke - kb;
    }
    cbar();
    if (tid == 128 && ub < ue) {
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
      int* cnt = const_cast<int*>(rtab) + WS_G2FOFF;
      int cprev = -1, n = 0;
      for (int u2 = ub; u2 < ue;) {
        const int it = u2 / WS_UPT, kb2 = u2 - it * WS_UPT;
        if (kb2 == 0) {
          const int c_ = it / ntiles;
          if (c_ != cprev) {
            if (n) asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;" :: "l"(cnt + cprev), "r"(n) : "memory");
            cprev = c_; n = 0;
          }
          ++n;
        }
        u2 = min(ue, (it + 1) * WS_UPT);
      }
      if (n) asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;" :: "l"(cnt + cprev), "r"(n) : "memory");
    }
    return;
  } else {
  if (tid == 0) {
#pragma unroll
    for (int i = 0; i < WS_S; ++i) {
      mbar_init(&bar_full[i], LK > 0 ? 1 + 32 * WS_LW : 2); mbar_init(&bar_empty[i], WSSYNCW == 2 ? 8 * 32 : 8);
    }
    mbar_init(&bar_pd, 8);
    mbar_init(&bar_part, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  cudaTriggerProgrammaticLaunchCompletion();
  int nch, wtot;
  const int* rt1 = rtab + (G1 && WS_TREP > 1 ? (int)(blockIdx.x % WS_TREP) * 644 : 0);
  int lim = WS_TLD;
  for (;;) {
    const unsigned h0 = ld_relaxed_u32(reinterpret_cast<const unsigned*>(rt1)), h1 = ld_relaxed_u32(reinterpret_cast<const unsigned*>(rt1) + (G1 ? 1 : 3));
    const int n_ = (int)(h0 & 0x7fffffffu);
    bool ok = (h0 >> 31) && (h1 >> 31);
    if (tid < lim) {
      uint4 c = ld_relaxed_v4(reinterpret_cast<const uint4*>(rt1 + 4) + tid);
      unsigned p2 = 0x80000000u;
      if (!G1) p2 = ld_relaxed_u32(reinterpret_cast<const unsigned*>(rtab) + WS_P2 + tid);
      if (tid < n_) ok = ok && (c.x >> 31) && (c.y >> 31) && (c.z >> 31) && (c.w >> 31) && (p2 >> 31);
      int4 cc = make_int4((int)(c.x & 0x7fffffffu), (int)(c.y & 0x7fffffffu), (int)(c.z & 0x7fffffffu), (int)(c.w & 0x7fffffffu));
      if (!G1) {
        cc.x = (cc.x & 0xffff) | (((cc.x >> 24) & 0xff) << 16);
        cc.w = (int)(p2 & 0x7fffffffu);
      }
      ch[tid] = cc;
    }
    if (__syncthreads_and(ok)) {
      if (n_ <= lim) { nch = n_; wtot = (int)(h1 & 0x7fffffffu); break; }
      lim = WS_MAXCH;
      continue;
    }
    __nanosleep(128);
  }
  const int P = gridDim.x;
  {
    const int b = ws_ustart_warp(blockIdx.x + warp, P, ch, nch, wtot, ntiles);
    if (lane == 0) s_bnd[warp] = b;
  }
  __syncthreads();
  const int ub = s_bnd[0], ue = s_bnd[1];
  bool tmap = false;
  int tmapn = 0;
  if (ub < ue && (ue % WS_UPT) != 0) {
    const int tstart = (ue / WS_UPT) * WS_UPT;
    if (ub <= tstart && ws_bnd(s_bnd, blockIdx.x + 2, gridDim.x, ch, nch, wtot, ntiles) >= tstart + WS_UPT) {
      tmap = true;
      tmapn = (ch[(tstart / WS_UPT) / ntiles].x >> 8) & 0xff;
    }
  }
  uint32_t bbase = ws_u32(sm), fullb = ws_u32(bar_full), emptyb = ws_u32(bar_empty), pdbar = ws_u32(&bar_pd);
  asm volatile("" : "+r"(bbase), "+r"(fullb), "+r"(emptyb), "+r"(pdbar));
  const uint32_t abase = bbase + WS_S * WS_BST;
  uint64_t dbase = ws_desc(bbase);
  asm volatile("" : "+l"(dbase));
  if (warp < 4) {
    const int wu0 = min(ub, ue - 1);
    const int wit0 = max(wu0, 0) / WS_UPT;
    int wkb = max(wu0, 0) - wit0 * WS_UPT, wke = min(WS_UPT, wkb + (ue - ub));
    const int wac0 = wit0 / ntiles, wtile0 = wit0 - wac0 * ntiles;
    const int4 cw0 = ch[min(wac0, WS_MAXCH - 1)];
    const bool wsix0 = S6 && ((cw0.x >> 8) & 0xff) <= WS6N;
    uint32_t wub = wsix0 ? WS_AST6 : WS_AST;
    uintptr_t wai = reinterpret_cast<uintptr_t>((wsix0 ? wsc : wc) + ((size_t)((cw0.x & 0xff) * ntiles + wtile0) * WS_UPT + wkb) * wub);
    asm volatile("" : "+l"(wai), "+r"(wkb), "+r"(wke), "+r"(wub));
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(WS_REGP) : "memory");
    const int kl = LK > 0 ? max(0, min(LK, wke - wkb)) : 0;
    if (LK > 0 && warp >= 2 && warp < 2 + WS_LW) {
      const int lt = tid - 64;
      const unsigned char* src = reinterpret_cast<const unsigned char*>(wai) + lt * 16;
      uint32_t dst = abase + lt * 16;
      const uint32_t lim = wub - lt * 16;
      for (int j = 0; j < kl; ++j) {
        for (uint32_t o = 0; o < lim; o += WS_LW * 512) cp_async16(dst + o, src + o);
        cp_async_arrive_noinc(fullb + j * 8);
        src += wub; dst += WS_AST;
      }
    }
    if (warp == 0 && lane == 0) {
      const uint64_t pw = pol_first();
      int s = 0, ph = 0;
      const unsigned char* wa = reinterpret_cast<const unsigned char*>(wai);
      int kb = wkb, ke = wke;
      uint32_t UB = wub;
      int u = ub;
      int nf = kl - WS_S;
      if (LK > 0) {
        wa += kl * UB; kb += kl; u += kl;
        s = kl; if (s == WS_S) { s = 0; ph = 1; }
      }
      for (; u < ue;) {
        for (int k = kb; k < ke; ++k) {
          mbar_wait_sleep(emptyb + s * 8, ph ^ 1);
          if (LK > 0) {
            if ((unsigned)nf < (unsigned)kl) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            ++nf;
            mbar_expect_tx_only(fullb + s * 8, UB);
            bulk_g2s_a(abase + s * WS_AST, wa, UB, fullb + s * 8, pw);
            mbar_arrive_cnt(fullb + s * 8, 32 * WS_LW);
          } else
          {
          mbar_expect_tx_a(fullb + s * 8, UB);
          bulk_g2s_a(abase + s * WS_AST, wa, UB, fullb + s * 8, pw);
          }
          wa += UB;
          if (++s == WS_S) { s = 0; ph ^= 1; }
        }
        u += ke - kb;
        if (u < ue) {
          const int item = u / WS_UPT, ac = item / ntiles, tile = item - ac * ntiles;
          kb = u - item * WS_UPT; ke = min(WS_UPT, kb + (ue - u));
          const bool six = S6 && ((ch[ac].x >> 8) & 0xff) <= WS6N;
          UB = six ? WS_AST6 : WS_AST;
          wa = (six ? wsc : wc) + ((size_t)((ch[ac].x & 0xff) * ntiles + tile) * WS_UPT + kb) * UB;
        }
      }
      if (tmap) {
        const int c1 = blockIdx.x + 1;
        int f;
        do {
          asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(f) : "l"(flags + c1) : "memory");
          if (!f) __nanosleep(64);
        } while (!f);
        flags[c1] = 0;
        asm volatile("fence.proxy.async.global;" ::: "memory");
        const uint32_t partb = ws_u32(&bar_part);
        mbar_expect_tx_a(partb, (uint32_t)tmapn * 1024u);
        const float* psrc = wsp + (size_t)c1 * WS_SLOT;
        for (int r = 0; r < tmapn; r += 16) {
          mbar_wait_sleep(emptyb + s * 8, ph ^ 1);
          if (LK > 0) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          bulk_g2s_a(abase + s * WS_AST, psrc + r * 256, (uint32_t)min(16, tmapn - r) * 1024u, partb, pw);
          if (++s == WS_S) { s = 0; ph ^= 1; }
        }
      }
    } else if (warp == 1 && lane == 0) {
      const uint64_t pb = pol_last();  // evict_last: activations only (x / B operand), never weights
      const size_t qstep = (size_t)lcap * 64;
      int u = ub, kb = 0, ke = 0;
      uint32_t nb = 0;
      const __nv_bfloat16* bb = bsrc;
      auto seg = [&]() {
        const int item = u / WS_UPT;
        kb = u - item * WS_UPT; ke = min(WS_UPT, kb + (ue - u));
        const int4 c = ch[item / ntiles];
        nb = (uint32_t)(((c.x >> 8) & 0xff) * 128);
        bb = bsrc + ((size_t)(kb * WS_KGU) * lcap + c.y) * 64;
      };
      if (u < ue) seg();
      uintptr_t bbi = reinterpret_cast<uintptr_t>(bb);
      uint64_t qs = qstep;
      asm volatile("" : "+l"(bbi), "+r"(nb), "+r"(kb), "+r"(ke), "+l"(qs));
      bb = reinterpret_cast<const __nv_bfloat16*>(bbi);
      if (G1 || WS_G2F == 0) {
        cudaGridDependencySynchronize();
      }
      int s = 0, ph = 0;
      int g2c = -1;
      while (u < ue) {
        if (!G1 && WS_G2F == 1) {
          const int c_ = (u / WS_UPT) / ntiles;
          if (c_ != g2c) {
            ws_g2_wait(rtab + WS_G2FOFF + c_);
            g2c = c_;
          }
        }
        for (int k = kb; k < ke; ++k) {
          mbar_wait_sleep(emptyb + s * 8, ph ^ 1);
          mbar_expect_tx_a(fullb + s * 8, WS_KGU * nb);
#pragma unroll
          for (int q = 0; q < WS_KGU; ++q) bulk_g2s_a(bbase + s * WS_BST + q * WS_BMAX, bb + q * qs, nb, fullb + s * 8, pb);
          bb += WS_KGU * qs;
          if (++s == WS_S) { s = 0; ph ^= 1; }
        }
        u += ke - kb;
        if (u < ue) seg();
      }
    } else if (warp == 2 && lane == 0 && ub < ue && ub % WS_UPT != 0) {
      mbar_wait_sleep(pdbar, 0);
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
      asm volatile("st.relaxed.gpu.global.b32 [%0], %1;" :: "l"(flags + blockIdx.x), "r"(1) : "memory");
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(WS_REGC) : "memory");
  WsPipe pp{0, 0};
  const uint32_t partb_c = ws_u32(&bar_part);
  int u = ub;
  while (u < ue) {
    const int item = u / WS_UPT, kb = u - item * WS_UPT;
    const int ke = min(WS_UPT, kb + (ue - u));
    const int ac = item / ntiles;
    const int4 chn = ch[ac];
    const bool tp_ = tmap && u + (ke - kb) >= ue;
#define WSEG(NN) ws_segment<NN, G1, S6 && (NN <= WS6N)>(k6, abase, fullb, emptyb, pdbar, dbase, pp, kb, ke, item, ntiles, chn, ch, nch, wtot, gs, ls, lcap, out, nw, ssq, wsp, flags, s_bnd, tp_, partb_c)
    {
      const int np_ = (chn.x >> 8) & 0xff;
@@CASES@@
    }
#undef WSEG
    u += ke - kb;
  }
  }
}
// T > 256: route + gather + GEMM1 + GEMM2 + norm
void moe_forward_ws(torch::Tensor ids, torch::Tensor x, torch::Tensor topk_w,
                    torch::Tensor w13c, torch::Tensor w13s, torch::Tensor gs13, torch::Tensor w2c, torch::Tensor w2s, torch::Tensor gs2,
                    torch::Tensor nw, torch::Tensor xs, torch::Tensor inter, torch::Tensor y, torch::Tensor pos, torch::Tensor out,
                    torch::Tensor ssq, torch::Tensor done1, torch::Tensor rtab, torch::Tensor wsp1, torch::Tensor wsp2,
                    torch::Tensor flags1, torch::Tensor flags2, int64_t ls, int64_t ne, int64_t lcap, int64_t nsm, int64_t ws6) {
  auto stream = at::cuda::getCurrentCUDAStream();
  const int L = ids.numel(), M = x.size(0);
  const size_t dyn = 1024 + (size_t)WS_S * (WS_BST + WS_AST);
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(moe_ws<true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)dyn);
    cudaFuncSetAttribute(moe_ws<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)dyn);
    cudaFuncSetAttribute(moe_ws<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)dyn);
    cudaFuncSetAttribute(moe_ws<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)dyn);
    cudaFuncSetAttribute(moe_route_ws<32>, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024);
    attr = true;
  }
  TORCH_CHECK(ne <= NE_MAX && L <= 32 * 4 * 32 && lcap * 4 <= 64 * 1024 && WS_RT_ST + lcap <= rtab.numel(), "ws routing");
  TORCH_CHECK((size_t)nsm * WS_SLOT <= (size_t)wsp1.numel() && nsm <= flags1.numel(), "ws scratch");
  TORCH_CHECK(644 * WS_TREP <= rtab.numel(), "ws table replicas");
  TORCH_CHECK(w13c.numel() == (int64_t)ne * 32 * WS_UPT * WS_AST && w2c.numel() == (int64_t)ne * 16 * WS_UPT * WS_AST, "ws unit layout");
  TORCH_CHECK(!ws6 || (w13s.numel() == (int64_t)ne * 32 * WS_UPT * WS_AST6 && w2s.numel() == (int64_t)ne * 16 * WS_UPT * WS_AST6), "ws 6-bit unit layout");
  TORCH_CHECK(WS_G2FOFF + WS_G2FN <= rtab.numel(), "GEMM1 -> GEMM2 counters beyond the WS table");
  cudaLaunchAttribute pdl[1];
  pdl[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl[0].val.programmaticStreamSerializationAllowed = 1;
  int* rt = rtab.data_ptr<int>();
  moe_route_ws<32><<<1, 1024, WS_RTNOST ? (size_t)0 : (size_t)lcap * sizeof(int), stream>>>(ids.data_ptr<int>(), L, (int)ls, (int)ne, (int)lcap, rt, pos.data_ptr<int>());
  cudaLaunchConfig_t cg = {};
  cg.gridDim = dim3(WS_GATHER_CTAS); cg.blockDim = dim3(256); cg.dynamicSmemBytes = 0; cg.stream = stream;
  cg.attrs = pdl; cg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cg, moe_gather_ws, (const int*)pos.data_ptr<int>(), reinterpret_cast<const uint32_t*>(x.data_ptr()), reinterpret_cast<uint4*>(xs.data_ptr()), (int)lcap, M));
  cudaLaunchConfig_t c1 = {};
  c1.gridDim = dim3((unsigned)nsm); c1.blockDim = dim3(WS_THREADS); c1.dynamicSmemBytes = dyn; c1.stream = stream;
  c1.attrs = pdl; c1.numAttrs = 1;
#define WSL1(S) cudaLaunchKernelEx(&c1, moe_ws<true, S>, (const int*)rt, reinterpret_cast<const unsigned char*>(w13c.data_ptr()), \
      reinterpret_cast<const unsigned char*>(w13s.data_ptr()), (const float*)gs13.data_ptr<float>(), \
      reinterpret_cast<const __nv_bfloat16*>(xs.data_ptr()), (int)lcap, 32, reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()), \
      reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr()), ssq.data_ptr<float>(), wsp1.data_ptr<float>(), flags1.data_ptr<int>(), (int)ls, 0x78007800u)
#define WSL2(S) cudaLaunchKernelEx(&c1, moe_ws<false, S>, (const int*)rt, reinterpret_cast<const unsigned char*>(w2c.data_ptr()), \
      reinterpret_cast<const unsigned char*>(w2s.data_ptr()), (const float*)gs2.data_ptr<float>(), \
      reinterpret_cast<const __nv_bfloat16*>(inter.data_ptr()), (int)lcap, 16, reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), \
      reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr()), ssq.data_ptr<float>(), wsp2.data_ptr<float>(), flags2.data_ptr<int>(), (int)ls, 0x78007800u)
  if (ws6) { C10_CUDA_CHECK(WSL1(true)); C10_CUDA_CHECK(WSL2(true)); } else { C10_CUDA_CHECK(WSL1(false)); C10_CUDA_CHECK(WSL2(false)); }
#undef WSL1
#undef WSL2
  cudaLaunchConfig_t c3 = {};
  c3.gridDim = dim3(M + 1); c3.blockDim = dim3(NTH_WS); c3.dynamicSmemBytes = 0; c3.stream = stream;
  c3.attrs = pdl; c3.numAttrs = 1;
  static_assert(WS_P2 + WS_MAXCH == 644, "the WS norm clears the valid bits of rtab_ws[0, 644)");
  C10_CUDA_CHECK(cudaLaunchKernelEx(&c3, moe_norm_sum<NTH_WS, WS_VALT != 0>,
      reinterpret_cast<uint32_t*>(y.data_ptr()), pos.data_ptr<int>(), (const float*)topk_w.data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr()), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), 1e-8f,
      WS_VALT ? rt : done1.data_ptr<int>(), 1));
}
// T 65..256: the routing table and gathered activations were produced by the router kernels (route*_w)
void moe_forward_ws_pre(torch::Tensor topk_w, torch::Tensor w13c, torch::Tensor w13s, torch::Tensor gs13,
                        torch::Tensor w2c, torch::Tensor w2s, torch::Tensor gs2, torch::Tensor nw, torch::Tensor xs,
                        torch::Tensor inter, torch::Tensor y, torch::Tensor pos, torch::Tensor out, torch::Tensor ssq,
                        torch::Tensor done1, torch::Tensor rtab, torch::Tensor wsp1, torch::Tensor wsp2,
                        torch::Tensor flags1, torch::Tensor flags2, int64_t ls, int64_t ne, int64_t lcap, int64_t nsm,
                        int64_t ws6) {
  auto stream = at::cuda::getCurrentCUDAStream();
  const int M = out.size(0);
  const size_t dyn = 1024 + (size_t)WS_S * (WS_BST + WS_AST);
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(moe_ws<true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)dyn);
    cudaFuncSetAttribute(moe_ws<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)dyn);
    cudaFuncSetAttribute(moe_ws<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)dyn);
    cudaFuncSetAttribute(moe_ws<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)dyn);
    attr = true;
  }
  TORCH_CHECK(ne <= NE_MAX && M > 32 && M <= 256 && lcap * 4 <= 64 * 1024 && xs.numel() >= lcap * 4096 &&
              inter.numel() >= lcap * 4096 && y.numel() >= lcap * 2048 && 644 * WS_TREP <= rtab.numel(), "ws_pre buffers");
  TORCH_CHECK((size_t)nsm * WS_SLOT <= (size_t)wsp1.numel() && nsm <= flags1.numel(), "ws scratch");
  TORCH_CHECK(w13c.numel() == (int64_t)ne * 32 * WS_UPT * WS_AST && w2c.numel() == (int64_t)ne * 16 * WS_UPT * WS_AST, "ws unit layout");
  TORCH_CHECK(!ws6 || (w13s.numel() == (int64_t)ne * 32 * WS_UPT * WS_AST6 && w2s.numel() == (int64_t)ne * 16 * WS_UPT * WS_AST6), "ws 6-bit unit layout");
  TORCH_CHECK(WS_G2FOFF + WS_G2FN <= rtab.numel(), "GEMM1 -> GEMM2 counters beyond the WS table");
  cudaLaunchAttribute pdl[1];
  pdl[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl[0].val.programmaticStreamSerializationAllowed = 1;
  int* rt = rtab.data_ptr<int>();
  cudaLaunchConfig_t c1 = {};
  c1.gridDim = dim3((unsigned)nsm); c1.blockDim = dim3(WS_THREADS); c1.dynamicSmemBytes = dyn; c1.stream = stream;
  c1.attrs = pdl; c1.numAttrs = 1;
#define WSL1(S) cudaLaunchKernelEx(&c1, moe_ws<true, S>, (const int*)rt, reinterpret_cast<const unsigned char*>(w13c.data_ptr()), \
      reinterpret_cast<const unsigned char*>(w13s.data_ptr()), (const float*)gs13.data_ptr<float>(), \
      reinterpret_cast<const __nv_bfloat16*>(xs.data_ptr()), (int)lcap, 32, reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()), \
      reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr()), ssq.data_ptr<float>(), wsp1.data_ptr<float>(), flags1.data_ptr<int>(), (int)ls, 0x78007800u)
#define WSL2(S) cudaLaunchKernelEx(&c1, moe_ws<false, S>, (const int*)rt, reinterpret_cast<const unsigned char*>(w2c.data_ptr()), \
      reinterpret_cast<const unsigned char*>(w2s.data_ptr()), (const float*)gs2.data_ptr<float>(), \
      reinterpret_cast<const __nv_bfloat16*>(inter.data_ptr()), (int)lcap, 16, reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), \
      reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr()), ssq.data_ptr<float>(), wsp2.data_ptr<float>(), flags2.data_ptr<int>(), (int)ls, 0x78007800u)
  if (ws6) { C10_CUDA_CHECK(WSL1(true)); C10_CUDA_CHECK(WSL2(true)); } else { C10_CUDA_CHECK(WSL1(false)); C10_CUDA_CHECK(WSL2(false)); }
#undef WSL1
#undef WSL2
  cudaLaunchConfig_t c3 = {};
  c3.gridDim = dim3(M + 1); c3.blockDim = dim3(NTH_WS); c3.dynamicSmemBytes = 0; c3.stream = stream;
  c3.attrs = pdl; c3.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&c3, moe_norm_sum<NTH_WS, WS_VALT != 0>,
      reinterpret_cast<uint32_t*>(y.data_ptr()), pos.data_ptr<int>(), (const float*)topk_w.data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr()), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), 1e-8f,
      WS_VALT ? rt : done1.data_ptr<int>(), 1));
}
""".replace("@@WGMMA@@", _wg_wrappers(WS_NSET)).replace(
    "@@NPAD@@", "return " + " : ".join(f"pc <= {n} ? {n}" for n in WS_NSET[:-1]) + f" : {WS_NMAX};").replace(
    "@@COST@@", "return " + " : ".join(f"np <= {n} ? {WS_COST1[n]}" for n in WS_NSET[:-1]) + f" : {WS_COST1[WS_NMAX]};").replace(
    "@@COST2@@", "return " + " : ".join(f"np <= {n} ? {WS_COST2[n]}" for n in WS_NSET[:-1]) + f" : {WS_COST2[WS_NMAX]};").replace(
    "@@CASES@@", "      " + " else ".join(f"if (np_ == {n}) WSEG({n});" for n in WS_CASE[:-1]) + f" else WSEG({WS_CASE[-1]});").replace(
    "@@NCLS@@", str(len(WS_NSET))).replace(
    "@@CLSW@@", "return " + " : ".join(f"k == {i} ? {n}" for i, n in enumerate(sorted(WS_NSET, reverse=True)[:-1])) + f" : {min(WS_NSET)};").replace(
    "@@CLS@@", "return " + " : ".join(f"np >= {n} ? {i}" for i, n in enumerate(sorted(WS_NSET, reverse=True)[:-1])) + f" : {len(WS_NSET) - 1};").replace(
    "#define WS_A 8192", f"#define WS_A 8192\n#define WS_NMAX {WS_NMAX}")

D1F_SRC = r"""
#define H_NMAX 16
#define D1CH1 0
#define D1NSM 128
#define D1PF1 2
__device__ __forceinline__ void red_v4(float* p, float a, float b, float c, float d) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
__device__ __forceinline__ void dq4(uint32_t q, uint32_t s2, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  const uint32_t r0 = q & 0x81C081C0u;
  const uint32_t r1 = __funnelshift_l(q, q, 10) & 0x81C081C0u;
  const uint32_t r2 = __funnelshift_l(q, q, 13) & 0x81C081C0u;
  const uint32_t r3 = ((q & 0x001B001Bu) * 0x4108u) & 0x81C081C0u;
  a0 = bmul_lo(r0, s2); a1 = bmul_hi(r1, s2); a2 = bmul_lo(r2, s2); a3 = bmul_hi(r3, s2);
}
__device__ __forceinline__ uint32_t sc_bf2(uint32_t sw, int hi) {
  return __byte_perm(sw, 0u, hi ? 0x4342u : 0x4140u) * 16u + 0x76807680u;
}
__device__ __forceinline__ int lds_acquire(const int* p) {
  int v; asm volatile("ld.acquire.cta.shared::cta.u32 %0, [%1];" : "=r"(v) : "r"((uint32_t)__cvta_generic_to_shared(p)) : "memory"); return v;
}
// T = 1: GEMM1 + SiLU + GEMM2 for the 8 routed experts in one persistent kernel (NOUT: leave the FP32 partials for
// unpool_ffn_y instead of normalizing here); prefetches its first W13 slices before the PDL wait.
template <bool S6D, bool PREW = false, bool RACEX = false, bool NOUT = false>
__global__ void __launch_bounds__(512, 1)
moe_d1h(const int* __restrict__ ids, const float* __restrict__ topk_w, int ls, int ne,
        const uint4* __restrict__ w13p, const uint32_t* __restrict__ s13p, const uint32_t* __restrict__ s13q, const float* __restrict__ gs13,
        const uint4* __restrict__ w2f, const uint4* __restrict__ s2f, const float* __restrict__ gs2,
        const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ nw,
        float* __restrict__ y32, unsigned long long* __restrict__ ctr, __nv_bfloat16* __restrict__ out, float eps,
        int trig, const float* __restrict__ rss) {
  if (!PREW && trig == 3) asm volatile("griddepcontrol.wait;" ::: "memory");
  if (PREW || trig == 1 || trig == 3) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  __shared__ float part[H_NMAX][16][33];
  __shared__ __align__(16) __nv_bfloat16 hbuf[H_NMAX][16];
  __shared__ int s_cnt[H_NMAX], s_rdy[H_NMAX];
  __shared__ float s_g1[32], s_g2[32];
  __shared__ int s_e[8];
  __shared__ float s_tw[8];
  __shared__ int s_n, s_last, s_par;
  __shared__ unsigned s_base;
  __shared__ float s_red[16][8];
  __shared__ float s_fac[8];
  __shared__ __align__(16) __nv_bfloat16 s_nw[KDIM];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3;
  if (warp == 0) {
    const int key = lane < 8 ? __ldcg(ids + lane) - ls : -1;
    const float tw = lane < 8 ? __ldcg(topk_w + lane) : 0.f;
    const bool valid = lane < 8 && (unsigned)key < (unsigned)ne;
    const uint32_t vm = __ballot_sync(0xffffffffu, valid);
    const int slot = __popc(vm & lanemask_lt());
    if (valid) { s_e[slot] = key; s_tw[slot] = tw; }
    if (lane == 0) s_n = __popc(vm);
  } else if (warp == 1) {
    if (lane < ne) { s_g1[lane] = __ldg(gs13 + ls + lane) * (S6D ? 16384.f : 128.f); s_g2[lane] = __ldg(gs2 + ls + lane) * 128.f; }
  } else if (warp == 2) {
    if (lane < H_NMAX) { s_cnt[lane] = 0; s_rdy[lane] = 0; }
    if (lane == 0) {
      unsigned long long c;
      if constexpr (NOUT) c = 0ull;
      else asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(c) : "l"(ctr) : "memory");
      const unsigned long long cq = (c >> 32) == 0ull && gridDim.x == 132u ? (unsigned long long)((unsigned)c / 132u)
                                  : (c >> 32) == 0ull && gridDim.x == 128u ? (unsigned long long)((unsigned)c >> 7) : c / gridDim.x;
      s_par = (int)(cq & 1ull);
      s_base = (unsigned)cq * gridDim.x;
    }
  }
  if constexpr (!NOUT) reinterpret_cast<uint4*>(s_nw)[threadIdx.x] = __ldg(reinterpret_cast<const uint4*>(nw) + threadIdx.x);
  uint4 xv[4][2];
  float rr = 1.f;
  if constexpr (!PREW || RACEX) {
    const uint4* xq = reinterpret_cast<const uint4*>(x) + warp * 32 + t * 2;
#pragma unroll
    for (int k = 0; k < 4; ++k) { xv[k][0] = __ldcg(xq + k * 8); xv[k][1] = __ldcg(xq + k * 8 + 1); }
    if (rss != nullptr) rr = rsqrtf(__ldcg(rss) * (1.f / KDIM) + 1e-5f);
  }
  __syncthreads();
  const int nloc = s_n, P = gridDim.x, T = nloc * 256;
  const unsigned b0 = blockIdx.x * (unsigned)T, b1 = b0 + (unsigned)T;
  const int q0 = (int)(P == 132 ? b0 / 132u : P == 128 ? b0 >> 7 : b0 / (unsigned)P);
  const int n = (int)(P == 132 ? b1 / 132u : P == 128 ? b1 >> 7 : b1 / (unsigned)P) - q0;
  const int par = s_par;
  if (!NOUT && (int)blockIdx.x * 512 + (int)threadIdx.x < 8 * KDIM / 4)
    __stcg(reinterpret_cast<float4*>(y32 + (size_t)(par ^ 1) * 8 * KDIM) + blockIdx.x * 512 + threadIdx.x, make_float4(0.f, 0.f, 0.f, 0.f));
  y32 += (size_t)par * 8 * KDIM;
  int tsl = 0;
  if (lane < n) { const int q = q0 + lane; tsl = s_e[q >> 8] * 256 + (q & 255); }
  uint4 cw[4][2];
  uint32_t sw[4];
  uint32_t p6 = 0, p7 = 0;
  const uint32_t K6 = 0x78007800u | ((uint32_t)ne >> 24);
  auto ld1 = [&](const int b, const uint4* c, const uint32_t* s) {
    cw[b][0] = ldg_stream(c + b * 64); cw[b][1] = ldg_stream(c + b * 64 + 32);
    if (!S6D || b < 3) sw[b] = ldg32_stream(s + b * 32);
  };
  auto pre1 = [&]() {
    if (S6D) {
      const uint32_t t6 = sw[2] * 16u + sw[0], t7 = sw[2] * 4u + sw[1];
      p6 = ((t6 << 4) & 0x03F003F0u) | K6;
      p7 = ((t7 << 4) & 0x03F003F0u) | K6;
    }
  };
  auto ld2 = [&](const int b, const int k, const uint4* c, const uint32_t* s) {
    cw[b][0] = ldg_stream(c + k * 64); cw[b][1] = ldg_stream(c + k * 64 + 32); sw[b] = ldg32_stream(s + k * 32);
  };
  auto ts_of = [&](int j) { return __shfl_sync(0xffffffffu, tsl, j); };
  auto g1p = [&](int j, const uint4*& c, const uint32_t*& s) {
    const size_t gb = (size_t)ts_of(j) * 64 + warp * 4;
    c = w13p + gb * 64 + lane; s = S6D ? s13q + gb * 24 + lane : s13p + gb * 32 + lane;
  };
  auto g2p = [&](int j, const uint4*& c, const uint32_t*& s) {
    const size_t gb = (size_t)ts_of(j) * 32 + warp * 2;
    c = w2f + gb * 64 + lane; s = reinterpret_cast<const uint32_t*>(s2f) + gb * 32 + lane;
  };
  auto g2o = [&](int j) { return (uint32_t)ts_of(j) * 2048u + (uint32_t)warp * 128u + (uint32_t)lane; };
  auto ld2o = [&](const int b, const int k, const uint32_t o) {
    const uint4* c = w2f + (o + (uint32_t)k * 64u);
    const uint32_t* s = reinterpret_cast<const uint32_t*>(s2f) + ((o - (uint32_t)lane) / 2u + (uint32_t)k * 32u + (uint32_t)lane);
    cw[b][0] = ldg_stream(c); cw[b][1] = ldg_stream(c + 32); sw[b] = ldg32_stream(s);
  };
  float acc1[2][4];
#pragma unroll
  for (int m = 0; m < 2; ++m)
#pragma unroll
    for (int c = 0; c < 4; ++c) acc1[m][c] = 0.f;
  auto use1 = [&](const int k) {
    uint32_t s2a, s2b;
    if (S6D) {
      if (k < 3) { s2a = (sw[k] & 0x03F003F0u) | K6; s2b = ((sw[k] >> 6) & 0x03F003F0u) | K6; }
      else { s2a = p6; s2b = p7; }
    } else {
      s2a = sc_bf2(sw[k], 0); s2b = sc_bf2(sw[k], 1);
    }
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) {
      const uint32_t b0 = (jj & 1) ? xv[k][jj >> 1].z : xv[k][jj >> 1].x;
      const uint32_t b1 = (jj & 1) ? xv[k][jj >> 1].w : xv[k][jj >> 1].y;
#pragma unroll
      for (int m = 0; m < 2; ++m) {
        const uint4 wv = cw[k][m];
        const uint32_t q = jj == 0 ? wv.x : jj == 1 ? wv.y : jj == 2 ? wv.z : wv.w;
        uint32_t a0, a1, a2, a3;
        dq4(q, m ? s2b : s2a, a0, a1, a2, a3);
        mma16816(acc1[m], a0, a1, a2, a3, b0, b1);
      }
    }
  };
  auto fin1 = [&](const int j) {
    const float pv = t == 0 ? acc1[0][0] : t == 1 ? acc1[0][2] : t == 2 ? acc1[1][0] : acc1[1][2];
    part[j][warp][(t >> 1) * 16 + (t & 1) * 8 + g] = pv;
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc1[m][c] = 0.f;
    __syncwarp();
    __threadfence_block();
    int old = 0;
    if (lane == 0) old = atomicAdd(&s_cnt[j], 1);
    old = __shfl_sync(0xffffffffu, old, 0);
    if (old == 15) {
      __threadfence_block();
      float v = 0.f;
#pragma unroll
      for (int w = 0; w < 16; ++w) v += part[j][w][lane];
      const float u = __shfl_down_sync(0xffffffffu, v, 16);
      if (lane < 16) {
        const float sc = s_g1[s_e[(q0 + j) >> 8]] * rr;
        const float gt = v * sc, up = u * sc;
        hbuf[j][lane] = __float2bfloat16(gt / (1.f + __expf(-gt)) * up * 18446744073709551616.f);
      }
      __syncwarp();
      __threadfence_block();
      if (lane == 0) *reinterpret_cast<volatile int*>(&s_rdy[j]) = 1;
    }
  };
  if (n > 0) {
    const uint4* c1; const uint32_t* s1;
    g1p(0, c1, s1);
    if constexpr (PREW) {   // weak loads: ptxas sinks .nc loads below griddepcontrol.wait
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        cw[b][0] = ldg_w4(c1 + b * 64); cw[b][1] = ldg_w4(c1 + b * 64 + 32);
        if (!S6D || b < 3) sw[b] = ldg_w32(s1 + b * 32);
      }
    } else {
#pragma unroll
      for (int b = 0; b < 4; ++b) ld1(b, c1, s1);
    }
    if constexpr (PREW) {
      {
        __shared__ __align__(16) uint4 pf_sink[512];
        const uint32_t sk = (uint32_t)__cvta_generic_to_shared(&pf_sink[threadIdx.x]);
#pragma unroll
        for (int jj = 1; jj <= D1PF1; ++jj) {
          if (jj < n) {
            const uint4* cp_; const uint32_t* sp_;
            g1p(jj, cp_, sp_);
#pragma unroll
            for (int b = 0; b < 4; ++b) {
              asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;" :: "r"(sk), "l"(cp_ + b * 64) : "memory");
              asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;" :: "r"(sk), "l"(cp_ + b * 64 + 32) : "memory");
            }
          }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
      }
      asm volatile("griddepcontrol.wait;" ::: "memory");
      const uint4* xq = reinterpret_cast<const uint4*>(x) + warp * 32 + t * 2;
#pragma unroll
      for (int k = 0; k < 4; ++k) { xv[k][0] = __ldcg(xq + k * 8); xv[k][1] = __ldcg(xq + k * 8 + 1); }
      if (rss != nullptr) rr = rsqrtf(__ldcg(rss) * (1.f / KDIM) + 1e-5f);
    }
    for (int j = 0; j + 1 < n; ++j) {
      g1p(j + 1, c1, s1);
      pre1();
#pragma unroll
      for (int k = 0; k < 4; ++k) { use1(k); ld1(k, c1, s1); }
      fin1(j);
    }
    const uint4 *c2a, *c2b; const uint32_t *s2a_, *s2b_;
    g2p(0, c2a, s2a_);
    g2p(n > 1 ? 1 : 0, c2b, s2b_);
    pre1();
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      use1(k);
      if (k < 2) ld2(k, k, c2a, s2a_);
      else if (k == 2 && n > 1) ld2(k, 0, c2b, s2b_);
    }
    fin1(n - 1);
  }
  if constexpr (PREW) { if (n <= 0) asm volatile("griddepcontrol.wait;" ::: "memory"); }
  float ya[2][4];
#pragma unroll
  for (int k = 0; k < 2; ++k)
#pragma unroll
    for (int c = 0; c < 4; ++c) ya[k][c] = 0.f;
  uint32_t bm[8][2];
  uint32_t bmask[8];
#pragma unroll
  for (int nn = 0; nn < 8; ++nn) bmask[nn] = g == nn ? 0xffffffffu : 0u;
  const int jfl0 = ((q0 + 256) & ~255) - q0 - 1;
  for (int j2 = 0; j2 < n; j2 += 2) {
    const uint32_t ona = g2o(min(j2 + 2, n - 1)), onb = g2o(min(j2 + 3, n - 1));
    const uint32_t on1 = g2o(min(j2 + 1, n - 1));
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int j = j2 + (u >> 1), k = u & 1;
      if (j < n) {
        if (k == 0) {
          while (lds_acquire(&s_rdy[j]) == 0) {}
          const uint32_t* hb = reinterpret_cast<const uint32_t*>(hbuf[j]);
          const uint32_t h0 = hb[t], h1 = hb[4 + t];
#pragma unroll
          for (int nn = 0; nn < 8; ++nn) { bm[nn][0] = h0 & bmask[nn]; bm[nn][1] = h1 & bmask[nn]; }
        }
        float cp[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int nn = 4 * hh + i;
            const uint4 wv = cw[u][hh];
            const uint32_t q = i == 0 ? wv.x : i == 1 ? wv.y : i == 2 ? wv.z : wv.w;
            const uint32_t a0 = q & 0x81C081C0u;
            const uint32_t a1 = __funnelshift_l(q, q, 10) & 0x81C081C0u;
            const uint32_t a2 = __funnelshift_l(q, q, 13) & 0x81C081C0u;
            const uint32_t a3 = ((q & 0x001B001Bu) * 0x4108u) & 0x81C081C0u;
            mma16816(cp[D1CH1 ? 0 : hh], a0, a1, a2, a3, bm[nn][0], bm[nn][1]);
          }
        }
        {
          const uint32_t w = sw[u];
          const float f0 = __uint_as_float(__byte_perm(w, 0u, 0x4440u) * 1048576u + 0x56800000u);
          const float f2 = __uint_as_float(__byte_perm(w, 0u, 0x4441u) * 1048576u + 0x56800000u);
          const float f1 = __uint_as_float(__byte_perm(w, 0u, 0x4442u) * 1048576u + 0x56800000u);
          const float f3 = __uint_as_float(__byte_perm(w, 0u, 0x4443u) * 1048576u + 0x56800000u);
          ya[k][0] = fmaf(f0, cp[0][0] + cp[1][0], ya[k][0]);
          ya[k][1] = fmaf(f1, cp[0][1] + cp[1][1], ya[k][1]);
          ya[k][2] = fmaf(f2, cp[0][2] + cp[1][2], ya[k][2]);
          ya[k][3] = fmaf(f3, cp[0][3] + cp[1][3], ya[k][3]);
        }
        if (u == 0) { if (j2 + 1 < n) ld2o(3, 1, on1); }
        else if (u < 3) { if (j2 + 2 < n) ld2o(u - 1, u - 1, ona); }
        else { if (j2 + 3 < n) ld2o(2, 0, onb); }
        if (k == 1) {
          const int q = q0 + j;
          if (j == jfl0 || j == n - 1) {
            const int slot = q >> 8;
            const float sc = s_g2[s_e[slot]];
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
              float* yp = y32 + (size_t)slot * KDIM + (warp * 2 + kk) * 128 + 4 * (8 * t + g);
              red_v4(yp, ya[kk][0] * sc, ya[kk][1] * sc, ya[kk][2] * sc, ya[kk][3] * sc);
#pragma unroll
              for (int c = 0; c < 4; ++c) ya[kk][c] = 0.f;
            }
          }
        }
      }
    }
  }
  asm volatile("cp.async.wait_all;" ::: "memory");
  if constexpr (NOUT) {
    return;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    const unsigned d1base = s_base;
    unsigned long long old;
    asm volatile("atom.acq_rel.gpu.global.add.u64 %0, [%1], 1;" : "=l"(old) : "l"(ctr) : "memory");
    s_last = (unsigned)old - d1base == (unsigned)(P - 1);
  }
  __syncthreads();
  if (trig == 2) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (!s_last) return;
  constexpr int CPT = KDIM / 512;
  const int c0 = threadIdx.x * 4;
  auto norm = [&](auto rc) {
    constexpr int R = decltype(rc)::value;
    auto live = [&](int r) { return R < 8 || r < nloc; };
    float4 yv[R][CPT / 4];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
      for (int i = 0; i < CPT / 4; ++i)
        yv[r][i] = live(r) ? __ldcg(reinterpret_cast<const float4*>(y32 + (size_t)r * KDIM + c0 + i * 2048)) : make_float4(0.f, 0.f, 0.f, 0.f);
    float w1[CPT];
#pragma unroll
    for (int i = 0; i < CPT; i += 2) {
      const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(s_nw + c0 + (i >> 2) * 2048 + (i & 3));
      w1[i] = 1.f + __low2float(b2); w1[i + 1] = 1.f + __high2float(b2);
    }
    float zv[R][CPT], ss[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
      ss[r] = 0.f;
#pragma unroll
      for (int i = 0; i < CPT / 4; ++i) {
        zv[r][4 * i] = yv[r][i].x * w1[4 * i]; zv[r][4 * i + 1] = yv[r][i].y * w1[4 * i + 1];
        zv[r][4 * i + 2] = yv[r][i].z * w1[4 * i + 2]; zv[r][4 * i + 3] = yv[r][i].w * w1[4 * i + 3];
      }
#pragma unroll
      for (int i = 0; i < CPT; ++i) ss[r] += zv[r][i] * zv[r][i];
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if (live(r)) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss[r] += __shfl_xor_sync(0xffffffffu, ss[r], o);
        if (lane == 0) s_red[warp][r] = ss[r];
      }
    }
    __syncthreads();
    if (threadIdx.x < R) {
      float s = 0.f;
      if (live(threadIdx.x))
        for (int w = 0; w < 16; ++w) s += s_red[w][threadIdx.x];
      s_fac[threadIdx.x] = live(threadIdx.x) ? rsqrtf(s * (1.f / KDIM) + eps) * s_tw[threadIdx.x] : 0.f;
    }
    __syncthreads();
    float o[CPT];
#pragma unroll
    for (int i = 0; i < CPT; ++i) o[i] = 0.f;
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const float f = s_fac[r];
#pragma unroll
      for (int i = 0; i < CPT; ++i) o[i] += f * zv[r][i];
    }
#pragma unroll
    for (int i = 0; i < CPT; i += 4) {
      uint2 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        __nv_bfloat162 b = __floats2bfloat162_rn(o[i + 2 * h], o[i + 2 * h + 1]);
        ow[h] = *reinterpret_cast<uint32_t*>(&b);
      }
      *reinterpret_cast<uint2*>(out + c0 + (i >> 2) * 2048) = ov;
    }
  };
  if (nloc == 2) norm(std::integral_constant<int, 2>{});
  else if (nloc == 3) norm(std::integral_constant<int, 3>{});
  else norm(std::integral_constant<int, 8>{});
}
void moe_d1f_forward(torch::Tensor ids, torch::Tensor x, torch::Tensor topk_w,
                     torch::Tensor w13p, torch::Tensor s13p, torch::Tensor s13q, int64_t s6, torch::Tensor gs13, torch::Tensor w2f, torch::Tensor s2f,
                     torch::Tensor gs2, torch::Tensor nw, torch::Tensor y32, torch::Tensor ctr, torch::Tensor out,
                     int64_t ls, int64_t ne, int64_t nsm, torch::Tensor rss, int64_t trig1_arg) {
  const float* rssp = rss.numel() ? (const float*)rss.data_ptr<float>() : (const float*)nullptr;
  if (nsm > D1NSM) nsm = D1NSM;
  TORCH_CHECK(ids.numel() == 8 && x.size(0) == 1 && y32.numel() >= 2 * 8 * KDIM && ne <= 32 && nsm >= 128 && 16 * 512 * 4 >= 8 * KDIM &&
              ctr.scalar_type() == torch::kInt64, "d1 path");
  auto stream = at::cuda::getCurrentCUDAStream();
#define D1L(S) moe_d1h<S><<<(unsigned)nsm, 512, 0, stream>>>(ids.data_ptr<int>(), topk_w.data_ptr<float>(), (int)ls, (int)ne, \
      reinterpret_cast<const uint4*>(w13p.data_ptr()), reinterpret_cast<const uint32_t*>(s13p.data_ptr()), reinterpret_cast<const uint32_t*>(s13q.data_ptr()), gs13.data_ptr<float>(), \
      reinterpret_cast<const uint4*>(w2f.data_ptr()), reinterpret_cast<const uint4*>(s2f.data_ptr()), gs2.data_ptr<float>(), \
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr()), \
      y32.data_ptr<float>(), reinterpret_cast<unsigned long long*>(ctr.data_ptr<int64_t>()), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), 1e-8f, \
      trig1, rssp)
  TORCH_CHECK(!s6 || s13q.numel() > 0, "6-bit scales missing");
  const int trig1 = (int)trig1_arg;
  if (trig1 == 6) {
    cudaLaunchConfig_t c = {};
    c.gridDim = dim3((unsigned)nsm); c.blockDim = dim3(512); c.dynamicSmemBytes = 0; c.stream = stream;
    cudaLaunchAttribute a[1];
    a[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    a[0].val.programmaticStreamSerializationAllowed = 1;
    c.attrs = a; c.numAttrs = 1;
#define D1XN(S) cudaLaunchKernelEx(&c, moe_d1h<S, true, false, true>, (const int*)ids.data_ptr<int>(), (const float*)topk_w.data_ptr<float>(), (int)ls, (int)ne, \
      (const uint4*)reinterpret_cast<const uint4*>(w13p.data_ptr()), (const uint32_t*)reinterpret_cast<const uint32_t*>(s13p.data_ptr()), \
      (const uint32_t*)reinterpret_cast<const uint32_t*>(s13q.data_ptr()), (const float*)gs13.data_ptr<float>(), \
      (const uint4*)reinterpret_cast<const uint4*>(w2f.data_ptr()), (const uint4*)reinterpret_cast<const uint4*>(s2f.data_ptr()), (const float*)gs2.data_ptr<float>(), \
      (const __nv_bfloat16*)reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), (const __nv_bfloat16*)reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr()), \
      y32.data_ptr<float>(), reinterpret_cast<unsigned long long*>(ctr.data_ptr<int64_t>()), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), 1e-8f, 3, rssp)
    if (s6) C10_CUDA_CHECK(D1XN(true)); else C10_CUDA_CHECK(D1XN(false));
#undef D1XN
    return;
  }
  if (s6) D1L(true); else D1L(false);
#undef D1L
}
}
"""

CPP_SRC = """
namespace MOE_NS {
void moe_d1f_forward(torch::Tensor ids, torch::Tensor x, torch::Tensor topk_w,
                     torch::Tensor w13p, torch::Tensor s13p, torch::Tensor s13q, int64_t s6, torch::Tensor gs13, torch::Tensor w2f, torch::Tensor s2f,
                     torch::Tensor gs2, torch::Tensor nw, torch::Tensor y32, torch::Tensor ctr, torch::Tensor out,
                     int64_t ls, int64_t ne, int64_t nsm, torch::Tensor rss, int64_t trig1_arg);
void moe_forward(torch::Tensor ids, torch::Tensor x, torch::Tensor topk_w,
                 torch::Tensor w13p, torch::Tensor s13p, torch::Tensor gs13, torch::Tensor w2p, torch::Tensor s2p, torch::Tensor gs2,
                 torch::Tensor s13q, torch::Tensor s2q, int64_t s6,
                 torch::Tensor nw, torch::Tensor inter, torch::Tensor y, torch::Tensor pos, torch::Tensor out,
                 torch::Tensor part, torch::Tensor icnt, torch::Tensor ssq, torch::Tensor done1,
                 int64_t ls, int64_t ne, int64_t grid1, int64_t grid2, int64_t nsm, torch::Tensor rss);
void moe_forward_ws(torch::Tensor ids, torch::Tensor x, torch::Tensor topk_w,
                    torch::Tensor w13c, torch::Tensor w13s, torch::Tensor gs13, torch::Tensor w2c, torch::Tensor w2s, torch::Tensor gs2,
                    torch::Tensor nw, torch::Tensor xs, torch::Tensor inter, torch::Tensor y, torch::Tensor pos, torch::Tensor out,
                    torch::Tensor ssq, torch::Tensor done1, torch::Tensor rtab, torch::Tensor wsp1, torch::Tensor wsp2,
                    torch::Tensor flags1, torch::Tensor flags2, int64_t ls, int64_t ne, int64_t lcap, int64_t nsm, int64_t ws6);
void moe_forward_ws_pre(torch::Tensor topk_w, torch::Tensor w13c, torch::Tensor w13s, torch::Tensor gs13,
                        torch::Tensor w2c, torch::Tensor w2s, torch::Tensor gs2, torch::Tensor nw, torch::Tensor xs,
                        torch::Tensor inter, torch::Tensor y, torch::Tensor pos, torch::Tensor out, torch::Tensor ssq,
                        torch::Tensor done1, torch::Tensor rtab, torch::Tensor wsp1, torch::Tensor wsp2,
                        torch::Tensor flags1, torch::Tensor flags2, int64_t ls, int64_t ne, int64_t lcap, int64_t nsm,
                        int64_t ws6);
}
using MOE_NS::moe_forward;
using MOE_NS::moe_forward_ws;
using MOE_NS::moe_forward_ws_pre;
using MOE_NS::moe_d1f_forward;
"""
# ---- MoE: weight repacking (lossless) and dispatch
_EXT = None

def _ext():
    global _EXT
    if _EXT is None:
        src = CUDA_SRC + WS_SRC + D1F_SRC
        name = "okc_dl_1200m_" + hashlib.md5((src + CPP_SRC).encode()).hexdigest()[:8]
        ns = "moens_" + hashlib.md5(name.encode()).hexdigest()[:12]
        _EXT = load_inline(
            name=name,
            cpp_sources=CPP_SRC.replace("MOE_NS", ns),
            cuda_sources=src.replace("MOE_NS", ns),
            functions=["moe_forward", "moe_forward_ws", "moe_forward_ws_pre", "moe_d1f_forward"],
            extra_cuda_cflags=["-DWPD=2", "-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo", "--use_fast_math"],
            verbose=False,
        )
    return _EXT

_BITPOS = {
    (0, 0): ([6, 7, 8, 15], [22, 23, 24, 31]),
    (1, 0): ([28, 29, 30, 5], [12, 13, 14, 21]),
    (0, 1): ([25, 26, 27, 2], [9, 10, 11, 18]),
    (1, 1): ([3, 4, 0, 1], [19, 20, 16, 17]),
}

def _codes_z(w: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    """_codes with the codes of every zero-scale block (E4M3 +-0) zeroed: the block dequantizes to zero either way
    (lossless), and the scale encoders accept zero scales on all-zero blocks only."""
    codes = _codes(w)
    zero = (sf.contiguous().view(torch.uint8) & 0x7F) == 0
    if bool(zero.any()):
        codes = codes.view(*zero.shape, 16).masked_fill(zero.unsqueeze(-1), 0).view(codes.shape)
    return codes


def _codes(packed: torch.Tensor) -> torch.Tensor:
    return torch.stack((packed & 0x0F, packed >> 4), dim=-1).flatten(-2)

def _pack_words(codes: torch.Tensor) -> torch.Tensor:
    R, K = codes.shape
    c = codes.view(R // 16, 2, 8, K // 64, 4, 4, 2, 2).to(torch.int64)
    c = c.permute(0, 3, 2, 4, 5, 1, 6, 7)
    words = torch.zeros(c.shape[:-3], dtype=torch.int64, device=codes.device)
    for (h, cp), (lo, hi) in _BITPOS.items():
        for cl, pos in ((0, lo), (1, hi)):
            code = c[..., h, cp, cl]
            for b in range(4):
                words |= ((code >> b) & 1) << pos[b]
    w = torch.where(words >= 2**31, words - 2**32, words).to(torch.int32)
    return w.reshape(R // 16, K // 64, 32, 4).contiguous()

def _encode_scales(sf: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
    f = sf.float()
    if not torch.isfinite(f).all() or (f < 0).any():
        raise ValueError("unsupported block scales")
    nz = f > 0
    e = torch.floor(torch.log2(torch.where(nz, f, torch.ones_like(f))))
    mant = torch.where(nz, f / torch.exp2(e) - 1.0, torch.zeros_like(f))
    m8 = torch.round(mant * 8)
    E = e + 9
    if ((m8 - mant * 8).abs() > 0).any() or (E < 0).any() or (E > 31).any() or (m8 > 7).any():
        raise ValueError("block scale not representable")
    if (~nz).any():
        blk = codes.view(codes.shape[0], -1, 16)
        if ((blk & 7) != 0).any(-1)[~nz].any():
            raise ValueError("zero scale on a nonzero block")
    byte = torch.where(nz, E * 8 + m8, torch.zeros_like(f)).to(torch.uint8)
    dec = torch.exp2(E + 110 - 119) * (1 + m8 / 8)
    if not torch.equal(torch.where(nz, dec, torch.zeros_like(f)), f):
        raise ValueError("scale encoding not exact")
    return byte

def _pack_scales(byte: torch.Tensor) -> torch.Tensor:
    R, KB = byte.shape
    b = byte.view(R // 16, 2, 8, KB // 4, 4)
    b = b.permute(0, 3, 2, 4, 1)
    return b.reshape(R // 16, KB // 4, 32, 2).contiguous()
TILE_MT = 2

def _repack(w: torch.Tensor, sf: torch.Tensor, row_perm: torch.Tensor | None):
    codes = _codes_z(w, sf)
    if row_perm is not None:
        codes, sf = codes[row_perm], sf[row_perm]
    words = _pack_words(codes)
    MTn, G = words.shape[0], words.shape[1]
    words = words.view(MTn // TILE_MT, TILE_MT, G, 32, 4).permute(0, 2, 1, 3, 4).contiguous()
    sc = _pack_scales(_encode_scales(sf, codes))
    sc = sc.view(MTn // TILE_MT, TILE_MT, G, 32, 2).permute(0, 2, 3, 1, 4).contiguous()
    return words, sc
S6_K = 0x78007800

def _s6_fields(sf: torch.Tensor, codes: torch.Tensor):
    b = sf.contiguous().view(torch.uint8).to(torch.int64)
    mag, sign = b & 0x7F, b >> 7
    ok = (mag >= 64) & (mag <= 126) & (sign == 0)
    zero = mag == 0
    if not bool((ok | zero).all()):
        return None
    if bool(zero.any()):
        blk = codes.view(codes.shape[0], -1, 16)
        if bool(((blk & 7) != 0).any(-1)[zero].any()):
            return None
    return torch.where(zero, torch.zeros_like(mag), mag - 64)

def _s6_words(F: torch.Tensor) -> torch.Tensor:
    T, G = F.shape[0], F.shape[1]
    Fb = F.view(T, G // 4, 4, 32, 2, 2)
    w = [(Fb[:, :, j, :, 0, 0] << 4) | (Fb[:, :, j, :, 0, 1] << 20) | (Fb[:, :, j, :, 1, 0] << 10) | (Fb[:, :, j, :, 1, 1] << 26)
         for j in range(3)]
    w0, w1, w2 = w
    alo, ahi, blo, bhi = Fb[:, :, 3, :, 0, 0], Fb[:, :, 3, :, 0, 1], Fb[:, :, 3, :, 1, 0], Fb[:, :, 3, :, 1, 1]
    w0 = w0 | (alo & 15)
    w2 = w2 | ((((alo >> 4) & 3) - ((w0 >> 4) & 3)) & 3)
    w1 = w1 | (blo & 3)
    w1 = w1 | (((((blo >> 2) & 3) - (w2 & 3)) & 3) << 2)
    c4 = ((w1 & 15) + ((w2 & 3) << 2)) >> 4
    w2 = w2 | (((((blo >> 4) & 3) - ((w1 >> 4) & 3) - c4) & 3) << 2)
    c16 = ((w0 & 0xFFFF) + ((w2 & 0xFFF) << 4)) >> 16
    w0 = w0 | ((((ahi & 15) - ((w2 >> 12) & 15) - c16) & 15) << 16)
    c20 = (((w0 >> 16) & 15) + ((w2 >> 12) & 15) + c16) >> 4
    w2 = w2 | (((((ahi >> 4) & 3) - ((w0 >> 20) & 3) - c20) & 3) << 16)
    c16 = ((w1 & 0xFFFF) + ((w2 & 0x3FFF) << 2)) >> 16
    w1 = w1 | ((((bhi & 3) - ((w2 >> 14) & 3) - c16) & 3) << 16)
    c18 = (((w1 >> 16) & 3) + ((w2 >> 14) & 3) + c16) >> 2
    w1 = w1 | (((((bhi >> 2) & 3) - ((w2 >> 16) & 3) - c18) & 3) << 18)
    c20 = (((w1 >> 18) & 3) + ((w2 >> 16) & 3) + c18) >> 2
    w2 = w2 | (((((bhi >> 4) & 3) - ((w1 >> 20) & 3) - c20) & 3) << 18)
    words = torch.stack((w0, w1, w2), dim=2)
    M32 = 0xFFFFFFFF
    exp = (Fb[..., 0] << 4) | (Fb[..., 1] << 20) | S6_K
    dec = torch.empty_like(exp)
    for j in range(3):
        wj = words[:, :, j]
        dec[:, :, j, :, 0] = (wj & 0x03F003F0) | S6_K
        dec[:, :, j, :, 1] = ((wj >> 6) & 0x03F003F0) | S6_K
    dec[:, :, 3, :, 0] = ((((w2 << 4) + w0) & M32 & 0x003F003F) << 4) + S6_K
    dec[:, :, 3, :, 1] = ((((w2 << 2) + w1) & M32 & 0x003F003F) << 4) + S6_K
    if not torch.equal(dec, exp):
        raise ValueError("6-bit scale packing not exact")
    words = words & M32
    return torch.where(words >= 2**31, words - 2**32, words).to(torch.int32).contiguous()

def _repack_s6(w: torch.Tensor, sf: torch.Tensor, row_perm: torch.Tensor | None):
    codes = _codes_z(w, sf)
    if row_perm is not None:
        codes, sf = codes[row_perm], sf[row_perm]
    f = _s6_fields(sf, codes)
    if f is None:
        return None
    sc = _pack_scales(f)
    MTn, G = sc.shape[0], sc.shape[1]
    sc = sc.view(MTn // TILE_MT, TILE_MT, G, 32, 2).permute(0, 2, 3, 1, 4).contiguous()
    return _s6_words(sc)

def _d1f_rows(dev) -> torch.Tensor:
    mt = torch.arange(256, device=dev).view(-1, 1)
    rho = torch.arange(16, device=dev).view(1, -1)
    n = mt % 8
    r = 4 * (8 * (n // 2) + rho % 8) + n % 2 + 2 * (rho // 8)
    return ((mt // 8) * 128 + r).reshape(-1)

def _repack_d1f(w: torch.Tensor, sf: torch.Tensor, rows: torch.Tensor):
    codes = _codes_z(w, sf)[rows]
    sfp = sf[rows]
    H, I = codes.shape
    c = codes.view(H // 16, 2, 8, I // 16, 2, 4, 2).to(torch.int64)
    c = c.permute(3, 0, 2, 5, 1, 4, 6)
    words = torch.zeros(c.shape[:4], dtype=torch.int64, device=codes.device)
    for (h, cp), (lo, hi) in _BITPOS.items():
        for cl, pos in ((0, lo), (1, hi)):
            code = c[..., h, cp, cl]
            for b in range(4):
                words |= ((code >> b) & 1) << pos[b]
    w32 = torch.where(words >= 2**31, words - 2**32, words).to(torch.int32)
    w32 = w32.reshape(I // 16, H // 128, 2, 4, 32).permute(0, 1, 2, 4, 3).contiguous()
    byte = _encode_scales(sfp, codes)
    b = byte.view(H // 16, 2, 8, I // 16).permute(3, 0, 2, 1)
    b = b.reshape(I // 16, H // 128, 8, 8, 2).permute(0, 1, 3, 2, 4).contiguous()
    return w32, b
MAXCH = 1024
assert 4 + 5 * 128 + 8 * MAXCH + 4 == 8840, 'WS_G2FOFF'

def _ws_perm_g1(I: int, dev) -> torch.Tensor:
    T = torch.arange(I // 128, device=dev).view(-1, 1, 1, 1, 1)
    v = torch.arange(2, device=dev).view(1, -1, 1, 1, 1)
    b = torch.arange(2, device=dev).view(1, 1, -1, 1, 1)
    w = torch.arange(4, device=dev).view(1, 1, 1, -1, 1)
    rho = torch.arange(16, device=dev).view(1, 1, 1, 1, -1)
    g = rho & 7
    q = 16 * w + 4 * (g >> 1) + 2 * (g & 1) + (rho >= 8).long()
    return (T * 128 + v * 64 + q + b * I).reshape(-1)

def _ws_perm_g2(H: int, dev) -> torch.Tensor:
    rho = torch.arange(16, device=dev)
    src = torch.where(rho < 8, 2 * rho, 2 * (rho - 8) + 1)
    return (torch.arange(H // 16, device=dev).view(-1, 1) * 16 + src.view(1, -1)).reshape(-1)
WS6_K = 0x78007800

def _ws6_planes(F: torch.Tensor) -> torch.Tensor:
    f = lambda q, b, h: F[..., q, :, b, h]
    lo = (f(0, 0, 0) << 4) | (f(0, 0, 1) << 20) | (f(0, 1, 0) << 10) | (f(0, 1, 1) << 26)
    hi = (f(1, 0, 0) << 2) | (f(1, 0, 1) << 10)
    h0, h1 = f(1, 1, 0), f(1, 1, 1)
    l0 = (h0 - (hi >> 4)) & 15
    lo = lo | l0
    c8 = (l0 + ((hi >> 4) & 15)) >> 4
    hi = hi | ((((h0 >> 4) - ((lo >> 4) & 3) - c8) & 3) << 8)
    M32 = 0xFFFFFFFF
    c20 = ((((lo << 4) + hi + (hi << 24)) & M32) >> 20) & 15
    l16 = (h1 - c20) & 15
    lo = lo | (l16 << 16)
    c24 = (l16 + c20) >> 4
    hi = hi | (((h1 >> 4) - ((lo >> 20) & 3) - c24) & 3)
    M6, K = 0x03F003F0, WS6_K
    dec = [(lo & M6) | K, ((lo >> 6) & M6) | K, ((((hi & 0xFCFC) * 0x404) & M32) & M6) | K,
           ((((lo << 4) + hi * 0x01000001) & M32) & M6) | K]
    exp = [(f(q, b, 0) << 4) | (f(q, b, 1) << 20) | K for q in (0, 1) for b in (0, 1)]
    if not all(torch.equal(d, x) for d, x in zip(dec, exp)) or bool((hi >> 16).any()) or bool((lo >> 32).any()):
        raise ValueError("WS 6-bit scale planes not exact")
    lo32 = torch.where(lo >= 2**31, lo - 2**32, lo).to(torch.int32).contiguous()
    hi16 = torch.where(hi >= 2**15, hi - 2**16, hi).to(torch.int16).contiguous()
    return torch.cat((lo32.view(torch.uint8), hi16.view(torch.uint8)), dim=-1)

def _repack_ws(w: torch.Tensor, sf: torch.Tensor, perm: torch.Tensor, s6: bool = False):
    codes = _codes_z(w, sf)[perm]
    sfp = sf[perm]
    words = _pack_words(codes)
    R, G = codes.shape[0], words.shape[1]
    Tn = R // 256
    words = words.view(Tn, 16, G, 32, 4).permute(0, 2, 1, 3, 4).contiguous()
    sc = _pack_scales(_encode_scales(sfp, codes))
    sc = sc.view(Tn, 2, 2, 4, G, 32, 2).permute(0, 4, 1, 3, 5, 2, 6).contiguous()
    if s6:
        f = _s6_fields(sfp, codes)
        if f is None:
            raise ValueError("6-bit WS scales requested but a scale does not fit")
        f6 = _pack_scales(f)
        f6 = f6.view(Tn, 2, 2, 4, G, 32, 2).permute(0, 4, 1, 3, 5, 2, 6).contiguous()
        return words, sc, _ws6_planes(f6.view(Tn, G // 2, 2, 256, 2, 2))
    return words, sc, None

def _ws_units(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    E, T, G = codes.shape[:3]
    cb = codes.contiguous().view(torch.uint8).reshape(E, T, G // 2, 2 * 8192)
    sb = scales.contiguous().view(torch.uint8).reshape(E, T, G // 2, -1)
    return torch.cat((cb, sb), dim=-1).contiguous()

def _moe_prepare(weights):
    torch.cuda.synchronize()
    ls, ne = 0, 32
    I = weights["w13"].shape[1] // 2
    j = torch.arange(I // 16, device=weights["w13"].device)
    r = torch.arange(16, device=weights["w13"].device)
    perm = torch.cat((16 * j[:, None] + r, I + 16 * j[:, None] + r), dim=1).flatten()
    w13p, s13p, w2p, s2p = [], [], [], []
    for e in range(ls, ls + ne):
        a, b = _repack(weights["w13"][e], weights["w13_sf"][e], perm)
        w13p.append(a); s13p.append(b)
        a, b = _repack(weights["w2"][e], weights["w2_sf"][e], None)
        w2p.append(a); s2p.append(b)
    s13q, s2q = [], []
    for e in range(ls, ls + ne):
        a = _repack_s6(weights["w13"][e], weights["w13_sf"][e], perm)
        b = _repack_s6(weights["w2"][e], weights["w2_sf"][e], None) if a is not None else None
        if a is None or b is None:
            s13q, s2q = None, None
            break
        s13q.append(a); s2q.append(b)
    ext = _ext()
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    dev = weights["w13"].device
    state = {
        "ext": ext, "ls": ls, "ne": ne, "sms": sms,
        "w13p": torch.stack(w13p), "s13p": torch.stack(s13p), "gs13": weights["w13_gs"].float().contiguous(),
        "w2p": torch.stack(w2p), "s2p": torch.stack(s2p), "gs2": weights["w2_gs"].float().contiguous(),
        "nw": weights["post_norm_w"].contiguous(),
        "s6": s13q is not None,
        "s13q": torch.stack(s13q) if s13q is not None else torch.zeros((0,), dtype=torch.int32, device=weights["w13"].device),
        "s2q": torch.stack(s2q) if s2q is not None else torch.zeros((0,), dtype=torch.int32, device=weights["w13"].device),
        "part": torch.zeros((sms * 8 * 2 * 1024,), dtype=torch.float32, device=dev),
        "icnt": torch.zeros((MAXCH * 256 + MAXCH * 128,), dtype=torch.int32, device=dev),
        "ssq": torch.zeros((8 * MAXCH,), dtype=torch.float32, device=dev),
        "done1": torch.zeros((MAXCH + 4 + 33 + 128,), dtype=torch.int32, device=dev),
        "yq": torch.full((4352 * 2048,), -1, dtype=torch.int32, device=dev),
        "posq": torch.full((4096,), -1, dtype=torch.int32, device=dev),
        "wcnt": torch.zeros((32,), dtype=torch.int32, device=dev),
        "y32n": torch.zeros((2 * 8 * 4096,), dtype=torch.float32, device=dev),
        "wdone": torch.zeros((1 + 16,), dtype=torch.int32, device=dev),
        "yqc": torch.full(((32 * 256 + 64) * 2048,), -1, dtype=torch.int32, device=dev),
    }
    ws6 = bool(state["s6"])
    state["ws6"] = ws6
    w13c, w13s, w2c, w2s, w13q, w2q = [], [], [], [], [], []
    p1, p2 = _ws_perm_g1(I, dev), _ws_perm_g2(weights["w2"].shape[1], dev)
    for e in range(ls, ls + ne):
        a, b, c = _repack_ws(weights["w13"][e], weights["w13_sf"][e], p1, ws6)
        w13c.append(a); w13s.append(b); w13q.append(c)
        a, b, c = _repack_ws(weights["w2"][e], weights["w2_sf"][e], p2, ws6)
        w2c.append(a); w2s.append(b); w2q.append(c)
    rows = _d1f_rows(dev)
    w2f, s2f = [], []
    for e in range(ls, ls + ne):
        a, b = _repack_d1f(weights["w2"][e], weights["w2_sf"][e], rows)
        w2f.append(a); s2f.append(b)
    state.update({"w2f": torch.stack(w2f), "s2f": torch.stack(s2f),
                  "y32": torch.zeros((2 * 8 * 4096,), dtype=torch.float32, device=dev),
                  "ctr": torch.zeros((2,), dtype=torch.int64, device=dev)})
    state.update({
        "w13c": _ws_units(torch.stack(w13c), torch.stack(w13s)), "w2c": _ws_units(torch.stack(w2c), torch.stack(w2s)),
        "w13c6": _ws_units(torch.stack(w13c), torch.stack(w13q)) if ws6 else torch.zeros((0,), dtype=torch.uint8, device=dev),
        "w2c6": _ws_units(torch.stack(w2c), torch.stack(w2q)) if ws6 else torch.zeros((0,), dtype=torch.uint8, device=dev),
        "wsp1": torch.zeros((sms * 256 * WS_NMAX,), dtype=torch.float32, device=dev),
        "wsp2": torch.zeros((sms * 256 * WS_NMAX,), dtype=torch.float32, device=dev),
        "flags1": torch.zeros((sms,), dtype=torch.int32, device=dev),
        "flags2": torch.zeros((sms,), dtype=torch.int32, device=dev),
        "rtab_ws": torch.zeros((4 + 5 * 128 + 8 * MAXCH + 4 + 128,), dtype=torch.int32, device=dev),
    })
    torch.cuda.synchronize()
    state["no_rss"] = torch.zeros((0,), dtype=torch.float32, device=weights["w13"].device)
    return state

# M = 1: moe_d1h; M 2..64: moe_gemm pair; M > 64: warp-specialized; M > 512 in chunks of 512
def _moe_kernel_fn(data, state):
    cfg = data["config"]
    assert cfg["local_start"] == state["ls"] and cfg["local_count"] == state["ne"]
    if data["hidden_states"].shape[0] > 512:
        M0 = data["hidden_states"].shape[0]
        outs = [_moe_kernel_fn({**data, "hidden_states": data["hidden_states"][i:i + 512], "topk_ids": data["topk_ids"][i:i + 512],
                           "topk_weights": data["topk_weights"][i:i + 512]}, state) for i in range(0, M0, 512)]
        return torch.cat(outs, dim=0)
    x = data["hidden_states"].contiguous()
    ids = data["topk_ids"].contiguous()
    tw = data["topk_weights"].float().contiguous()
    M = x.shape[0]
    L = ids.numel()
    rss = data.get("rss")
    if rss is None:
        rss = state["no_rss"]
    if M == 1 and L == 8:   # T = 1: the fused one-token kernel (moe_d1h)
        out = torch.empty((1, 4096), dtype=torch.bfloat16, device=x.device)
        trig1 = data["trig1"]
        y32 = state["y32n"] if trig1 == 6 else state["y32"]
        state["ext"].moe_d1f_forward(ids, x, tw, state["w13p"], state["s13p"], state["s13q"], int(state["s6"]), state["gs13"], state["w2f"], state["s2f"],
                                     state["gs2"], state["nw"], y32, state["ctr"], out, state["ls"], state["ne"],
                                     state["sms"], rss, trig1)
        return out
    if M > 64:   # warp-specialized TMA / wgmma MoE
        lcap = (L + 263) // 8 * 8
        xs = torch.empty((64 * lcap * 64,), dtype=torch.bfloat16, device=x.device)
        inter = torch.empty((64 * lcap * 64,), dtype=torch.bfloat16, device=x.device)
        assert lcap <= 4352 and L <= 4096
        y, pos = state["yq"], state["posq"]
        out = torch.empty((M, 4096), dtype=torch.bfloat16, device=x.device)
        state["ext"].moe_forward_ws(ids, x, tw, state["w13c"], state["w13c6"], state["gs13"], state["w2c"], state["w2c6"], state["gs2"],
                                    state["nw"], xs, inter, y, pos, out, state["ssq"], state["done1"], state["rtab_ws"],
                                    state["wsp1"], state["wsp2"], state["flags1"], state["flags2"], state["ls"], state["ne"], lcap, state["sms"],
                                    int(state["ws6"]))
        return out
    # T 2..64: GEMM1 / GEMM2 persistent grids of 6 / 5 CTAs per SM, then moe_norm_sum
    inter = torch.empty((L, 4096), dtype=torch.bfloat16, device=x.device)
    out = torch.empty((M, 4096), dtype=torch.bfloat16, device=x.device)
    state["ext"].moe_forward(ids, x, tw, state["w13p"], state["s13p"], state["gs13"], state["w2p"], state["s2p"], state["gs2"],
                             state["s13q"], state["s2q"], int(state["s6"]), state["nw"], inter, state["yq"], state["posq"],
                             out, state["part"], state["icnt"], state["ssq"], state["done1"], state["ls"], state["ne"],
                             state["sms"] * 6, state["sms"] * 5, state["sms"], rss)
    return out

# ======================================================================================================================
# Attention: 16 query heads, 2 KV heads (one "pair"), head_dim 64, FP8 KV cache, 2,048-token window on sliding layers.
# Q / K RMS-normalized (+ RoPE on sliding layers), QK^T on FP8 tensor cores, online softmax, output
# rmsnorm(O) * sigmoid(gate); the block's new K / V are written to the cache by the same kernel.
# Dispatch (page size a power of two; other page sizes run FA3 in kernel_fn):
#   full layer, batch 1 / 16 / 32 ............ _kl_run: the keell0renz / vjeux kernel (flat over all requests at 16 / 32)
#   q_len 1, batch 1, sliding ................. b1 slide1_kernel: 2 clusters of 16 CTAs (DSMEM merge)
#   q_len 1, sliding .......................... decode dec_cluster_kernel: one cluster of 8 / 4 / 2 CTAs per request
#   q_len 1, full, batch <= 132 ............... decode split-K: dec_cluster_kernel MODE 1 (or dec_dyn_kernel with spill
#                                               slots at 27..31 requests) + a combine kernel
#   q_len 1, full, batch > 132 ................ decode attn_kernel<1>: G CTAs over all requests' keys
#   q_len 8, batch 1, sliding ................. b1 slide_kernel: 4 clusters of 16 CTAs
#   q_len 8, sliding, clusters fit ............ s6 vkernel: one cluster of KC <= 8 CTAs per request
#   q_len 8, otherwise ........................ verify vkernel: clusters (short full contexts) or flat MODE 2; long
#                                               flattened runs use the VERIFY_D3 build (3 V buffers, K tiles consumed in pairs)
#   batch > 256 ............................... chunks of 256 requests
# Every kernel waits on the previous kernel with griddepcontrol.wait (PDL) before reading qkv.
# ======================================================================================================================
# q_len 1: sliding-window clusters, full-layer split-K + combine, and attn_kernel (many requests).
_DECODE_CUDA_SRC = r"""

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>
#include <stdint.h>
namespace okc_dl_attn_decode {
#define NW 8
#define NTHR (NW * 32)
#define MAXB 256
#define RMS_EPS 1e-5f
template <int L> struct KC;   // attn_kernel: keys per warp tile, cp.async stages
template <> struct KC<1> { static constexpr int TOK = 32, S = 3; };
template <> struct KC<8> { static constexpr int TOK = 64, S = 6; };
// Kernel arguments. The layout is fixed (static_assert below): xf, tlbw, trace and kv_bytes are unused but keep the
// offsets of the fields after them, which the tuned SASS encodes.
struct Params {
  const int* seq_lens;
  const __nv_bfloat16* qkv;
  int qkv_stride, rope, Hq, Hkv, window, page_shift, pt_stride;
  int kt;   // cluster / split kernels: k | tlbw << 16 | (batch == 1) << 24
  const int64_t* cache_loc;
  const float* k_scale; const float* v_scale;
  const float* inv_freq;
  const int* page_table;
  uint8_t* k_cache; uint8_t* v_cache;
  float qk_log2;
  int pdl;   // 1: trigger dependent launches early
  __nv_bfloat16* out;
  float* part_o; float2* part_ml; int* cnt;
  int B, HP, G, R;
  int vt;   // attn_kernel: request-boundary cost in tokens for the flat partition
  int pdl_wait;
  int cmb2;
  int dyn;
  int row_bytes;
  int xf;
  int tlbw;
  unsigned long long* trace;
  size_t kv_bytes;
  int cmbtrig;
};
static_assert(offsetof(Params, kt) == 44 && offsetof(Params, cache_loc) == 48 && offsetof(Params, out) == 112 && offsetof(Params, row_bytes) == 176, "Params layout");
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ __nv_bfloat162 ldcg_bf2(const __nv_bfloat16* a) {
  const unsigned v = __ldcg(reinterpret_cast<const unsigned*>(a));
  return *reinterpret_cast<const __nv_bfloat162*>(&v);
}
__device__ __forceinline__ __nv_bfloat162 ldca_bf2(const __nv_bfloat16* a) {
  const unsigned v = __ldca(reinterpret_cast<const unsigned*>(a));
  return *reinterpret_cast<const __nv_bfloat162*>(&v);
}
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void ldsm_x4(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void ldsm_x2_t(uint32_t a, uint32_t& r0, uint32_t& r1) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void mma16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                      uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void e4m3x4_f16(uint32_t x, uint32_t& lo, uint32_t& hi) {
  asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.rn.f16x2.e4m3x2 %0, l;\n cvt.rn.f16x2.e4m3x2 %1, h;\n}\n"
      : "=r"(lo), "=r"(hi) : "r"(x));
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d;
}
__device__ __forceinline__ uint16_t f2_fp8(float lo, float hi) {
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ uint32_t pack4(float x0, float x1, float x2, float x3) {
  return (uint32_t)f2_fp8(x0, x1) | ((uint32_t)f2_fp8(x2, x3) << 16);
}
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
#define SENT 0xFFFFFFFFu
__device__ __forceinline__ bool is_sent(float x) { return __float_as_uint(x) == SENT; }
__device__ __forceinline__ float canon(float x) { return x != x ? __int_as_float(0x7FC00000) : x; }
__device__ __forceinline__ void st_rlx4(float* a, float4 v) {
  asm volatile("st.relaxed.gpu.global.v4.f32 [%0], {%1,%2,%3,%4};\n" :: "l"(a), "f"(canon(v.x)), "f"(canon(v.y)),
               "f"(canon(v.z)), "f"(canon(v.w)) : "memory");
}
__device__ __forceinline__ void st_rlx2(void* a, float x, float y) {
  asm volatile("st.relaxed.gpu.global.v2.f32 [%0], {%1,%2};\n" :: "l"(a), "f"(canon(x)), "f"(canon(y)) : "memory");
}
__device__ __forceinline__ void st_sent2(void* a) {
  asm volatile("st.relaxed.gpu.global.v2.b32 [%0], {%1,%1};\n" :: "l"(a), "r"(SENT) : "memory");
}
__device__ __forceinline__ float2 ld_rlx2(const void* a) {
  float2 v;
  asm volatile("ld.relaxed.gpu.global.v2.f32 {%0,%1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "l"(a) : "memory");
  return v;
}
__device__ __forceinline__ float2 ld_cg2(const void* a) {
  float2 v;
  asm volatile("ld.global.cg.v2.f32 {%0,%1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "l"(a) : "memory");
  return v;
}
__device__ __forceinline__ void st_rel_u64(void* a, unsigned long long v) {
  asm volatile("st.release.gpu.global.b64 [%0], %1;\n" :: "l"(a), "l"(v) : "memory");
}
__device__ __forceinline__ unsigned long long ld_acq_u64(const void* a) {
  unsigned long long v; asm volatile("ld.acquire.gpu.global.b64 %0, [%1];\n" : "=l"(v) : "l"(a) : "memory"); return v;
}
__device__ __forceinline__ void st_sent2_weak(void* a) {
  asm volatile("st.global.cg.v2.b32 [%0], {%1,%1};\n" :: "l"(a), "r"(SENT) : "memory");
}
__device__ __forceinline__ float warp_sum(float x) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
  return x;
}
__device__ __forceinline__ float warp_max(float x) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o));
  return x;
}
__device__ __forceinline__ float2 rope_cs(int pos, float invf) {
  const float x = (float)pos * invf;
  const double xd = (double)x;
  const double k = rint(xd * 0.15915494309189535);
  const double r = fma(-k, 6.283185307179586, xd);
  float s, c;
  __sincosf((float)r, &s, &c);
  return make_float2(c, s);
}
struct Smem {
  int pref[MAXB + 1];
  int lo[MAXB];
  int seq[MAXB];
  int segb[MAXB];
  __align__(16) float2 cs[8 * 32];
  __align__(16) uint8_t newk[8 * 128];
  __align__(16) uint8_t newv[8 * 128];
  __align__(16) int ptr[NW * 2 * 3 * 32];
};
#define SMEM_HDR ((int)((sizeof(Smem) + 127) & ~127))
__device__ __noinline__ void q_frag(const Params& p, int trow, int qh, int j, const Smem& sm, int q, uint32_t* o) {
  const __nv_bfloat16* src = p.qkv + (size_t)trow * p.qkv_stride + qh * 64 + 4 * q;
  float x[16];
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint2 u = __ldcg(reinterpret_cast<const uint2*>(src + 16 * i));
    __nv_bfloat162 a = *reinterpret_cast<__nv_bfloat162*>(&u.x), c = *reinterpret_cast<__nv_bfloat162*>(&u.y);
    x[4 * i] = __low2float(a); x[4 * i + 1] = __high2float(a); x[4 * i + 2] = __low2float(c); x[4 * i + 3] = __high2float(c);
  }
  float ss = 0.f;
  #pragma unroll
  for (int k = 0; k < 16; ++k) ss += x[k] * x[k];
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  const float r = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
  #pragma unroll
  for (int k = 0; k < 16; ++k) x[k] *= r;
  if (p.rope) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      #pragma unroll
      for (int pp = 0; pp < 2; ++pp) {
        const float2 c = sm.cs[j * 32 + 8 * i + 2 * q + pp];
        const float x0 = x[4 * i + 2 * pp], x1 = x[4 * i + 2 * pp + 1];
        x[4 * i + 2 * pp] = x0 * c.x - x1 * c.y;
        x[4 * i + 2 * pp + 1] = x0 * c.y + x1 * c.x;
      }
    }
  }
  #pragma unroll
  for (int i = 0; i < 4; ++i) e4m3x4_f16(pack4(x[4 * i], x[4 * i + 1], x[4 * i + 2], x[4 * i + 3]), o[2 * i], o[2 * i + 1]);
}
__device__ void new_rows(const Params& p, int L, int hp, int b, int j0, int j1, Smem& sm, int warp, int lane,
                         float ks, float vs) {
  for (int t = warp; t < (j1 - j0) * 2; t += NW) {
    const int j = j0 + t / 2, hk = t & 1, kvh = 2 * hp + hk;
    const int trow = b * L + j;
    const __nv_bfloat16* base = p.qkv + (size_t)trow * p.qkv_stride;
    const __nv_bfloat162 kk = ldcg_bf2(base + (p.Hq + kvh) * 64 + 2 * lane);
    const __nv_bfloat162 vv = ldcg_bf2(base + (p.Hq + p.Hkv + kvh) * 64 + 2 * lane);
    float k0 = __low2float(kk), k1 = __high2float(kk);
    const float ss = warp_sum(k0 * k0 + k1 * k1);
    const float r = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
    k0 *= r; k1 *= r;
    if (p.rope) {
      const float2 c = sm.cs[j * 32 + lane];
      const float y0 = k0 * c.x - k1 * c.y, y1 = k0 * c.y + k1 * c.x;
      k0 = y0; k1 = y1;
    }
    const float rks = 1.f / ks, rvs = 1.f / vs;
    const uint16_t kb = f2_fp8(k0 * rks, k1 * rks);
    const uint16_t vb = f2_fp8(__low2float(vv) * rvs, __high2float(vv) * rvs);
    const int64_t row = p.cache_loc[trow];
    *reinterpret_cast<uint16_t*>(p.k_cache + row * p.row_bytes + kvh * 64 + 2 * lane) = kb;
    *reinterpret_cast<uint16_t*>(p.v_cache + row * p.row_bytes + kvh * 64 + 2 * lane) = vb;
    *reinterpret_cast<uint16_t*>(sm.newk + j * 128 + hk * 64 + 2 * lane) = kb;
    *reinterpret_cast<uint16_t*>(sm.newv + j * 128 + hk * 64 + 2 * lane) = vb;
  }
}
__device__ __forceinline__ void stage_chunk(const Params& p, int hp, uint32_t kst, uint32_t vst, int tau, int ch,
                                            int row, int pos, int pos_e, int seq, const Smem& sm) {
  const uint32_t off = tau * 128 + ((ch ^ (tau & 7)) << 4);
  if (pos >= seq && pos < pos_e) {
    const int j = pos - seq;
    const uint4 kv = *reinterpret_cast<const uint4*>(sm.newk + j * 128 + ch * 16);
    const uint4 vv = *reinterpret_cast<const uint4*>(sm.newv + j * 128 + ch * 16);
    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(kst + off), "r"(kv.x), "r"(kv.y), "r"(kv.z), "r"(kv.w) : "memory");
    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(vst + off), "r"(vv.x), "r"(vv.y), "r"(vv.z), "r"(vv.w) : "memory");
  } else {
    const int nb = pos < pos_e ? 16 : 0;
    const size_t go = (size_t)row * p.row_bytes + hp * 128 + ch * 16;
    cp_async16(kst + off, p.k_cache + go, nb);
    cp_async16(vst + off, p.v_cache + go, nb);
  }
}
template <int NT8>
__device__ __forceinline__ void softmax_rows(float (&s)[NT8][4], float qk_log2, float (&m)[2], float (&l)[2],
                                             float (&o)[8][4]) {
  float mx0 = -INFINITY, mx1 = -INFINITY;
  #pragma unroll
  for (int n = 0; n < NT8; ++n) {
    mx0 = fmaxf(mx0, fmaxf(s[n][0], s[n][1]));
    mx1 = fmaxf(mx1, fmaxf(s[n][2], s[n][3]));
  }
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
  const float mn0 = fmaxf(m[0], mx0 * qk_log2), mn1 = fmaxf(m[1], mx1 * qk_log2);
  if (__any_sync(0xffffffffu, (mn0 > m[0]) | (mn1 > m[1]))) {
    const float a0 = (m[0] == -INFINITY) ? 0.f : ex2(m[0] - mn0);
    const float a1 = (m[1] == -INFINITY) ? 0.f : ex2(m[1] - mn1);
    #pragma unroll
    for (int i = 0; i < 8; ++i) { o[i][0] *= a0; o[i][1] *= a0; o[i][2] *= a1; o[i][3] *= a1; }
    l[0] *= a0; l[1] *= a1;
    m[0] = mn0; m[1] = mn1;
  }
  const float b0 = (m[0] == -INFINITY) ? 0.f : m[0] - 8.f;
  const float b1 = (m[1] == -INFINITY) ? 0.f : m[1] - 8.f;
  #pragma unroll
  for (int n = 0; n < NT8; ++n) {
    s[n][0] = ex2(fmaf(s[n][0], qk_log2, -b0));
    s[n][1] = ex2(fmaf(s[n][1], qk_log2, -b0));
    s[n][2] = ex2(fmaf(s[n][2], qk_log2, -b1));
    s[n][3] = ex2(fmaf(s[n][3], qk_log2, -b1));
    l[0] += s[n][0] + s[n][1];
    l[1] += s[n][2] + s[n][3];
  }
}
template <int NKS>
__device__ __forceinline__ void pv16(const uint32_t (&ap)[NKS][4], uint32_t vst, int tau0, int hc, int lane,
                                     float (&o)[8][4]) {
  #pragma unroll
  for (int c = 0; c < 4; ++c) {
    if constexpr (NKS == 1) {
      const int tau = tau0 + (lane & 15);
      uint32_t x0, x1;
      ldsm_x2_t(vst + tau * 128 + (((hc + c) ^ (tau & 7)) << 4), x0, x1);
      uint32_t l0, h0, l1, h1;
      e4m3x4_f16(x0, l0, h0); e4m3x4_f16(x1, l1, h1);
      mma16(o[2 * c], ap[0][0], ap[0][1], ap[0][2], ap[0][3], prmt(l0, h0, 0x5410), prmt(l1, h1, 0x5410));
      mma16(o[2 * c + 1], ap[0][0], ap[0][1], ap[0][2], ap[0][3], prmt(l0, h0, 0x7632), prmt(l1, h1, 0x7632));
      continue;
    }
    #pragma unroll
    for (int kp = 0; kp < NKS; kp += 2) {
      const int tau = tau0 + 16 * kp + lane;
      uint32_t x0, x1, x2, x3;
      ldsm_x4_t(vst + tau * 128 + (((hc + c) ^ (tau & 7)) << 4), x0, x1, x2, x3);
      uint32_t l0, h0, l1, h1, l2, h2, l3, h3;
      e4m3x4_f16(x0, l0, h0); e4m3x4_f16(x1, l1, h1); e4m3x4_f16(x2, l2, h2); e4m3x4_f16(x3, l3, h3);
      mma16(o[2 * c], ap[kp][0], ap[kp][1], ap[kp][2], ap[kp][3], prmt(l0, h0, 0x5410), prmt(l1, h1, 0x5410));
      mma16(o[2 * c + 1], ap[kp][0], ap[kp][1], ap[kp][2], ap[kp][3], prmt(l0, h0, 0x7632), prmt(l1, h1, 0x7632));
      if (kp + 1 < NKS) {
        mma16(o[2 * c], ap[kp + 1][0], ap[kp + 1][1], ap[kp + 1][2], ap[kp + 1][3], prmt(l2, h2, 0x5410), prmt(l3, h3, 0x5410));
        mma16(o[2 * c + 1], ap[kp + 1][0], ap[kp + 1][1], ap[kp + 1][2], ap[kp + 1][3], prmt(l2, h2, 0x7632), prmt(l3, h3, 0x7632));
      }
    }
  }
}
__device__ __noinline__ void finish_row(const Params& p, int L, int hp, int b, int r, float a0, float a1, float den,
                                        int lane, float vs) {
  const int j = r >> 4, qh = 16 * hp + (r & 15);
  const size_t trow = (size_t)b * L + j;
  const __nv_bfloat162 gt = ldcg_bf2(p.qkv + trow * p.qkv_stride + (p.Hq + 2 * p.Hkv) * 64 + qh * 64 + 2 * lane);
  const float inv = vs / den;
  a0 *= inv; a1 *= inv;
  const float ss = warp_sum(a0 * a0 + a1 * a1);
  const float rn = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
  const float g0 = 1.f / (1.f + __expf(-__low2float(gt))), g1 = 1.f / (1.f + __expf(-__high2float(gt)));
  *reinterpret_cast<__nv_bfloat162*>(p.out + trow * (p.Hq * 64) + qh * 64 + 2 * lane) =
      __floats2bfloat162_rn(a0 * rn * g0, a1 * rn * g1);
}
// Full layer, many requests: grid (G, KV pairs). Each CTA walks one contiguous range of all requests' concatenated keys
// (8 warps, cp.async ring of 32-key tiles). A request split across CTAs publishes partial (O, m, l) rows to part_o /
// part_ml with relaxed stores; the merging CTA polls until the -1 sentinels are overwritten, then resets them.
template <int L>
__global__ void __launch_bounds__(NTHR, 1) attn_kernel(const Params p) {
  if (p.pdl) pdl_trigger();
  if (p.pdl_wait) pdl_wait();
  constexpr int TOK = KC<L>::TOK, S = KC<L>::S;
  extern __shared__ __align__(1024) uint8_t dsm[];
  Smem& sm = *reinterpret_cast<Smem*>(dsm);
  uint8_t* stages = dsm + SMEM_HDR;
  float* scratch = reinterpret_cast<float*>(stages);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
  const int c = blockIdx.x, hp = blockIdx.y;
  const int B = p.B, G = p.G, R = p.R;
  const int sh = p.page_shift;
  const uint32_t st0 = smem_u32(stages);
  const float my_invf = p.rope ? p.inv_freq[lane] : 0.f;
  const float ks = *p.k_scale, vs = *p.v_scale;
  if (warp == 0) {
    int run = 0;
    for (int b0 = 0; b0 < B; b0 += 32) {
      const int b = b0 + lane;
      int n = 0;
      if (b < B) {
        const int seq = p.seq_lens[b];
        const int lo = p.window ? max(0, seq - (p.window - 1)) : 0;
        n = seq + L - lo + p.vt;
        sm.lo[b] = lo; sm.seq[b] = seq;
      }
      int x = n;
      #pragma unroll
      for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
      if (b < B) sm.pref[b + 1] = run + x;
      run += __shfl_sync(0xffffffffu, x, 31);
    }
    if (lane == 0) sm.pref[0] = 0;
  }
  __syncthreads();
  const int N = sm.pref[B];
  const bool dense = N >= G;
  const int t0 = (int)((long long)c * N / G), t1 = (int)((long long)(c + 1) * N / G);
  const float qk_log2 = p.qk_log2 * ks;
  int nseg_cta = 0;
  if (t0 < t1) {
    int b = 0;
    while (sm.pref[b + 1] <= t0) ++b;
    for (; b < B && sm.pref[b] < t1; ++b) {
      const int xs = sm.pref[b] + p.vt;
      if (max(t0, xs) >= min(t1, sm.pref[b + 1])) continue;
      const int seq = sm.seq[b], lo = sm.lo[b];
      const int pos_s = max(t0, xs) - xs + lo;
      const int pos_e = min(t1, sm.pref[b + 1]) - xs + lo;
      const int segid = c + b;
      if (tid == 0) sm.segb[nseg_cta] = b;
      ++nseg_cta;
      const int n = pos_e - pos_s;
      const int* ptb = p.page_table + (size_t)b * p.pt_stride;
      float* po = p.part_o + ((size_t)hp * (G + B) + segid) * R * 64;
      float2* pml = p.part_ml + ((size_t)hp * (G + B) + segid) * R;
      {
        const int x0 = sm.pref[b] + p.vt;
        int nseg, k;
        if (dense) {
          const int clo = (int)(((long long)(x0 + 1) * G - 1) / N);
          const int chi = (int)(((long long)sm.pref[b + 1] * G - 1) / N);
          nseg = chi - clo + 1; k = c - clo;
        } else { nseg = sm.pref[b + 1] - x0; k = t0 - x0; }
        for (int r = k + tid * nseg; r < R; r += NTHR * nseg) {
          const int j = r >> 4, qh = 16 * hp + (r & 15);
          const __nv_bfloat16* gp = p.qkv + (size_t)(b * L + j) * p.qkv_stride + (p.Hq + 2 * p.Hkv) * 64 + qh * 64;
          asm volatile("prefetch.global.L2 [%0];\n" :: "l"(gp));
        }
      }
      const int j0 = max(pos_s, seq) - seq, j1 = min(pos_e, seq + L) - seq;
      float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f}, o[8][4];
      #pragma unroll
      for (int i = 0; i < 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
      if constexpr (L == 1) {
        const int ws = pos_s + (int)((long long)warp * n / NW), we = pos_s + (int)((long long)(warp + 1) * n / NW);
        const int ntile = (we - ws + TOK - 1) / TOK;
        const uint32_t wst = st0 + warp * (S * 8192);
        int* ring = sm.ptr + warp * (2 * S) * 32;
        auto issue_pt = [&](int z) {
          const int pos = ws + z * TOK + lane;
          const bool ok = pos < we && pos < seq;
          cp_async4(smem_u32(ring + (z % (2 * S)) * 32 + lane), ok ? (const void*)(ptb + (pos >> sh)) : (const void*)ptb,
                    ok ? 4 : 0);
        };
        auto issue_kv = [&](int x) {
          const int tp = ws + x * TOK;
          const uint32_t kst = wst + (x % S) * 8192, vst = kst + 4096;
          const int* rr = ring + (x % (2 * S)) * 32;
          #pragma unroll
          for (int u = 0; u < 8; ++u) {
            const int tau = (lane >> 3) + 4 * u, pos = tp + tau;
            int row = rr[tau];
            if (sh) row = (row << sh) + (pos & ((1 << sh) - 1));
            stage_chunk(p, hp, kst, vst, tau, lane & 7, row, pos, we, seq, sm);
          }
        };
        #pragma unroll
        for (int z = 0; z < 2 * S - 1; ++z) issue_pt(z);
        cp_commit();
        if (p.rope && tid < 32) sm.cs[tid] = rope_cs(seq, my_invf);
        __syncthreads();
        if (j1 > j0) {
          new_rows(p, L, hp, b, j0, j1, sm, warp, lane, ks, vs);
          __syncthreads();
        }
        cp_wait<0>();
        __syncwarp();
        for (int x = 0; x < S - 1; ++x) { if (x < ntile) issue_kv(x); cp_commit(); }
        uint32_t qh0[8], qh1[8];
        q_frag(p, b, 16 * hp + g, 0, sm, q, qh0);
        q_frag(p, b, 16 * hp + 8 + g, 0, sm, q, qh1);
        for (int it = 0; it < ntile; ++it) {
          __syncwarp();
          if (it + S - 1 < ntile) issue_kv(it + S - 1);
          issue_pt(it + 2 * S - 1);
          cp_commit();
          cp_wait<S - 1>();
          __syncwarp();
          const uint32_t kst = wst + (it % S) * 8192, vst = kst + 4096;
          const int nvalid = min(TOK, (we - ws) - it * TOK);
          float s[4][4];
          #pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
            const int row = 8 * nt + (lane & 7);
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
              const int ch = 4 * h + (lane >> 3);
              uint32_t x[4];
              ldsm_x4(kst + row * 128 + ((ch ^ (row & 7)) << 4), x[0], x[1], x[2], x[3]);
              #pragma unroll
              for (int i = 0; i < 4; ++i) {
                uint32_t b0, b1;
                e4m3x4_f16(x[i], b0, b1);
                if (h == 0) mma16(s[nt], qh0[2 * i], 0u, qh0[2 * i + 1], 0u, b0, b1);
                else mma16(s[nt], 0u, qh1[2 * i], 0u, qh1[2 * i + 1], b0, b1);
              }
            }
          }
          if (nvalid < TOK) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
              #pragma unroll
              for (int e = 0; e < 2; ++e) {
                if (8 * nt + 2 * q + e >= nvalid) { s[nt][e] = -INFINITY; s[nt][2 + e] = -INFINITY; }
              }
            }
          }
          softmax_rows<4>(s, qk_log2, m, l, o);
          {
            const uint32_t ap0[2][4] = {{pack_h2(s[0][0], s[0][1]), 0u, pack_h2(s[1][0], s[1][1]), 0u},
                                        {pack_h2(s[2][0], s[2][1]), 0u, pack_h2(s[3][0], s[3][1]), 0u}};
            const uint32_t ap1[2][4] = {{0u, pack_h2(s[0][2], s[0][3]), 0u, pack_h2(s[1][2], s[1][3])},
                                        {0u, pack_h2(s[2][2], s[2][3]), 0u, pack_h2(s[3][2], s[3][3])}};
            pv16<2>(ap0, vst, 0, 0, lane, o);
            pv16<2>(ap1, vst, 0, 4, lane, o);
          }
        }
        cp_wait<0>();
        l[0] += __shfl_xor_sync(0xffffffffu, l[0], 1); l[0] += __shfl_xor_sync(0xffffffffu, l[0], 2);
        l[1] += __shfl_xor_sync(0xffffffffu, l[1], 1); l[1] += __shfl_xor_sync(0xffffffffu, l[1], 2);
        __syncthreads();
        float* wm = scratch;
        float* wl = wm + NW * 16;
        float* wo = wl + NW * 16;
        if (q == 0) { wm[warp * 16 + g] = m[0]; wm[warp * 16 + 8 + g] = m[1]; wl[warp * 16 + g] = l[0]; wl[warp * 16 + 8 + g] = l[1]; }
        #pragma unroll
        for (int cc = 0; cc < 4; ++cc) {
          const int d = 16 * cc + 4 * q;
          *reinterpret_cast<float4*>(wo + (warp * 16 + g) * 64 + d) = make_float4(o[2 * cc][0], o[2 * cc + 1][0], o[2 * cc][1], o[2 * cc + 1][1]);
          *reinterpret_cast<float4*>(wo + (warp * 16 + 8 + g) * 64 + d) = make_float4(o[2 * cc][2], o[2 * cc + 1][2], o[2 * cc][3], o[2 * cc + 1][3]);
        }
        __syncthreads();
        {
          const int row = tid >> 4, d = (tid & 15) * 4;
          float M = -INFINITY;
          #pragma unroll
          for (int w = 0; w < NW; ++w) M = fmaxf(M, wm[w * 16 + row]);
          float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
          float lsum = 0.f;
          #pragma unroll
          for (int w = 0; w < NW; ++w) {
            const float mw = wm[w * 16 + row];
            const float sc = (mw == -INFINITY) ? 0.f : ex2(mw - M);
            const float4 v = *reinterpret_cast<const float4*>(wo + (w * 16 + row) * 64 + d);
            acc.x += sc * v.x; acc.y += sc * v.y; acc.z += sc * v.z; acc.w += sc * v.w;
            lsum += sc * wl[w * 16 + row];
          }
          st_rlx4(po + row * 64 + d, acc);
          if ((tid & 15) == 0) st_rlx2(pml + row, M, lsum);
        }
      } else {
        const int ntile = (n + TOK - 1) / TOK;
        const int ptau = tid >> 2, pcg = tid & 3;
        int* ring = sm.ptr;
        auto issue_pt = [&](int z) {
          if (tid < 64) {
            const int pos = pos_s + z * TOK + tid;
            const bool ok = pos < pos_e && pos < seq;
            cp_async4(smem_u32(ring + (z % (2 * S)) * 64 + tid), ok ? (const void*)(ptb + (pos >> sh)) : (const void*)ptb,
                      ok ? 4 : 0);
          }
        };
        auto issue_kv = [&](int x) {
          const int pos = pos_s + x * TOK + ptau;
          int row = ring[(x % (2 * S)) * 64 + ptau];
          if (sh) row = (row << sh) + (pos & ((1 << sh) - 1));
          const uint32_t kst = st0 + (x % S) * 16384, vst = kst + 8192;
          stage_chunk(p, hp, kst, vst, ptau, 2 * pcg, row, pos, pos_e, seq, sm);
          stage_chunk(p, hp, kst, vst, ptau, 2 * pcg + 1, row, pos, pos_e, seq, sm);
        };
        #pragma unroll
        for (int z = 0; z < 2 * S - 1; ++z) issue_pt(z);
        cp_commit();
        if (p.rope) sm.cs[tid] = rope_cs(seq + (tid >> 5), my_invf);
        __syncthreads();
        if (j1 > j0) {
          new_rows(p, L, hp, b, j0, j1, sm, warp, lane, ks, vs);
          __syncthreads();
        }
        cp_wait<0>();
        __syncthreads();
        for (int x = 0; x < S - 1; ++x) { if (x < ntile) issue_kv(x); cp_commit(); }
        const int hk = warp >> 2, mt = warp & 3;
        const int qh = 16 * hp + 8 * hk + g;
        uint32_t f0[8], f1[8];
        q_frag(p, b * L + 2 * mt, qh, 2 * mt, sm, q, f0);
        q_frag(p, b * L + 2 * mt + 1, qh, 2 * mt + 1, sm, q, f1);
        const int qp0 = seq + 2 * mt, qp1 = qp0 + 1;
        for (int it = 0; it < ntile; ++it) {
          cp_wait<S - 2>();
          __syncthreads();
          if (it + S - 1 < ntile) issue_kv(it + S - 1);
          issue_pt(it + 2 * S - 1);
          cp_commit();
          const uint32_t kst = st0 + (it % S) * 16384, vst = kst + 8192;
          const int tp = pos_s + it * TOK;
          float s[8][4];
          #pragma unroll
          for (int nt = 0; nt < 8; ++nt) {
            s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
            const int row = 8 * nt + (lane & 7);
            const int ch = 4 * hk + (lane >> 3);
            uint32_t x[4];
            ldsm_x4(kst + row * 128 + ((ch ^ (row & 7)) << 4), x[0], x[1], x[2], x[3]);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
              uint32_t b0, b1;
              e4m3x4_f16(x[i], b0, b1);
              mma16(s[nt], f0[2 * i], f1[2 * i], f0[2 * i + 1], f1[2 * i + 1], b0, b1);
            }
          }
          const bool edge = (tp + TOK > pos_e) || (tp + TOK > seq) || (p.window && tp < lo + L);
          if (edge) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
              #pragma unroll
              for (int e = 0; e < 2; ++e) {
                const int kp = tp + 8 * nt + 2 * q + e;
                const bool in = kp < pos_e;
                const bool v0 = in && kp <= qp0 && (!p.window || kp > qp0 - p.window);
                const bool v1 = in && kp <= qp1 && (!p.window || kp > qp1 - p.window);
                if (!v0) s[nt][e] = -INFINITY;
                if (!v1) s[nt][2 + e] = -INFINITY;
              }
            }
          }
          softmax_rows<8>(s, qk_log2, m, l, o);
          {
            uint32_t ap[4][4];
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
              ap[ks][0] = pack_h2(s[2 * ks][0], s[2 * ks][1]);
              ap[ks][1] = pack_h2(s[2 * ks][2], s[2 * ks][3]);
              ap[ks][2] = pack_h2(s[2 * ks + 1][0], s[2 * ks + 1][1]);
              ap[ks][3] = pack_h2(s[2 * ks + 1][2], s[2 * ks + 1][3]);
            }
            pv16<4>(ap, vst, 0, 4 * hk, lane, o);
          }
        }
        cp_wait<0>();
        l[0] += __shfl_xor_sync(0xffffffffu, l[0], 1); l[0] += __shfl_xor_sync(0xffffffffu, l[0], 2);
        l[1] += __shfl_xor_sync(0xffffffffu, l[1], 1); l[1] += __shfl_xor_sync(0xffffffffu, l[1], 2);
        const int r0 = (2 * mt) * 16 + 8 * hk + g, r1 = r0 + 16;
        #pragma unroll
        for (int cc = 0; cc < 4; ++cc) {
          const int d = 16 * cc + 4 * q;
          st_rlx4(po + r0 * 64 + d, make_float4(o[2 * cc][0], o[2 * cc + 1][0], o[2 * cc][1], o[2 * cc + 1][1]));
          st_rlx4(po + r1 * 64 + d, make_float4(o[2 * cc][2], o[2 * cc + 1][2], o[2 * cc][3], o[2 * cc + 1][3]));
        }
        if (q == 0) { st_rlx2(pml + r0, m[0], l[0]); st_rlx2(pml + r1, m[1], l[1]); }
      }
      __syncthreads();
    }
  }
  __syncthreads();
  for (int si = 0; si < nseg_cta; ++si) {
    const int b = sm.segb[si];
    const int x0 = sm.pref[b] + p.vt;
    int nseg, k, clo = 0;
    if (dense) {
      clo = (int)(((long long)(x0 + 1) * G - 1) / N);
      const int chi = (int)(((long long)sm.pref[b + 1] * G - 1) / N);
      nseg = chi - clo + 1; k = c - clo;
    } else { nseg = sm.pref[b + 1] - x0; k = t0 - x0; }
    const int nr = (k < R) ? (R - k + nseg - 1) / nseg : 0;
    const int P = (nr >= NW || nr == 0) ? 1 : NW / nr;
    const int items = nr * P;
    const size_t sbase = (size_t)hp * (G + B) + b;
    for (int it = warp; it < items; it += NW) {
      const int ri = it / P, pc = it % P, r = k + ri * nseg;
      const int tb = pc * nseg / P, te = (pc + 1) * nseg / P;
      auto part = [&](int t) -> size_t {
        return sbase + (dense ? clo + t : (int)(((long long)(x0 + t + 1) * G - 1) / N));
      };
      float M = -INFINITY;
      for (int t = tb + lane; t < te; t += 32) {
        const float2* a = p.part_ml + part(t) * R + r;
        float2 ml = ld_rlx2(a);
        while (is_sent(ml.x) | is_sent(ml.y)) ml = ld_rlx2(a);
        M = fmaxf(M, ml.x);
      }
      M = warp_max(M);
      float a0 = 0.f, a1 = 0.f, den = 0.f;
      for (int t0b = tb; t0b < te; t0b += 8) {
        float2 mlv[8], ovv[8];
        bool bad = false;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
          if (t0b + u < te) {
            const size_t sidx = part(t0b + u);
            mlv[u] = ld_rlx2(p.part_ml + sidx * R + r);
            ovv[u] = ld_rlx2(reinterpret_cast<const float2*>(p.part_o + (sidx * R + r) * 64) + lane);
            bad |= is_sent(mlv[u].x) | is_sent(mlv[u].y) | is_sent(ovv[u].x) | is_sent(ovv[u].y);
          }
        }
        while (__any_sync(0xffffffffu, bad)) {
          bad = false;
          #pragma unroll
          for (int u = 0; u < 8; ++u) {
            if (t0b + u < te) {
              const size_t sidx = part(t0b + u);
              mlv[u] = ld_rlx2(p.part_ml + sidx * R + r);
              ovv[u] = ld_rlx2(reinterpret_cast<const float2*>(p.part_o + (sidx * R + r) * 64) + lane);
              bad |= is_sent(mlv[u].x) | is_sent(mlv[u].y) | is_sent(ovv[u].x) | is_sent(ovv[u].y);
            }
          }
        }
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
          if (t0b + u < te) {
            const float w = (mlv[u].x == -INFINITY) ? 0.f : ex2(mlv[u].x - M);
            a0 += w * ovv[u].x; a1 += w * ovv[u].y; den += w * mlv[u].y;
            st_sent2(reinterpret_cast<float2*>(p.part_o + (part(t0b + u) * R + r) * 64) + lane);
          }
        }
      }
      __syncwarp();
      for (int t = tb + lane; t < te; t += 32) st_sent2(p.part_ml + part(t) * R + r);
      if (P == 1) {
        finish_row(p, L, hp, b, r, a0, a1, den, lane, vs);
      } else {
        float* sc = scratch + it * 68;
        sc[2 * lane] = a0; sc[2 * lane + 1] = a1;
        if (lane == 0) { sc[64] = M; sc[65] = den; }
      }
    }
    if (P > 1) {
      __syncthreads();
      for (int ri = warp; ri < nr; ri += NW) {
        float M = -INFINITY;
        for (int pc = 0; pc < P; ++pc) M = fmaxf(M, scratch[(ri * P + pc) * 68 + 64]);
        float a0 = 0.f, a1 = 0.f, den = 0.f;
        for (int pc = 0; pc < P; ++pc) {
          const float* sc = scratch + (ri * P + pc) * 68;
          const float w = (sc[64] == -INFINITY) ? 0.f : ex2(sc[64] - M);
          a0 += w * sc[2 * lane]; a1 += w * sc[2 * lane + 1]; den += w * sc[65];
        }
        finish_row(p, L, hp, b, k + ri * nseg, a0, a1, den, lane, vs);
      }
      __syncthreads();
    }
  }
  __syncthreads();
}
__device__ __forceinline__ uint32_t mapa_u32(uint32_t a, uint32_t rank) {
  uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(rank)); return r;
}
__device__ __forceinline__ void st_global_u16_if(void* a, uint16_t v, bool c) {
  asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %2, 0;\n@q st.global.b16 [%0], %1;\n}\n" :: "l"(a), "h"(v), "r"((int)c) : "memory");
}
__device__ __forceinline__ void st_shared_u16_if(uint32_t a, uint16_t v, bool c) {
  asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %2, 0;\n@q st.shared.b16 [%0], %1;\n}\n" :: "r"(a), "h"(v), "r"((int)c) : "memory");
}
__device__ __forceinline__ void mbar_init(uint32_t a, uint32_t cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(cnt) : "memory");
}
__device__ __forceinline__ void mbar_arrive_expect_tx(uint32_t a, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(a), "r"(tx) : "memory");
}
__device__ __forceinline__ void fence_mbar_init_cluster() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
__device__ __forceinline__ void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cluster_wait_acq() { asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void st_async4(uint32_t a, float4 v, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];\n"
               :: "r"(a), "r"(__float_as_uint(v.x)), "r"(__float_as_uint(v.y)), "r"(__float_as_uint(v.z)),
                  "r"(__float_as_uint(v.w)), "r"(bar) : "memory");
}
__device__ __forceinline__ void st_async2(uint32_t a, float x, float y, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];\n"
               :: "r"(a), "r"(__float_as_uint(x)), "r"(__float_as_uint(y)), "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait_par0(uint32_t a) {
  asm volatile("{\n.reg .pred p;\nWAIT_%=:\n"
               "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
               "@!p bra WAIT_%=;\n}\n" :: "r"(a) : "memory");
}
template <int S, int NWT = 8, int TOKT = 32> struct CLB {
  static constexpr int STAGE = NWT * S * TOKT * 256, SCR = (NWT * 16 * 66 + 16 * 66 + NWT * 68 + 2 * 256) * 4;
  static constexpr int BODY = STAGE > SCR ? STAGE : SCR;
  static constexpr int RING = NWT * 2 * S * 32 * 4;
  static constexpr int COMB = 16 * 68 * 4;
  static constexpr int QSHB = 2048;
  static constexpr int SMEM = 1024 + BODY + RING + COMB + 16 + QSHB;
};
// MODE 0, sliding window: a cluster of k CTAs per (request, KV pair) splits the window; each of the NWT warps streams
// its share in TOKT-key tiles (S-stage cp.async ring). Warp partials merge in shared memory, CTA partials through DSMEM
// (st.async + mbarrier) into the CTA that owns each head row.
// MODE 1, full-layer split-K: grid (k, KV pairs, requests); every CTA stores its partial to part_o for a combine kernel.
template <int MINB, int S, int MODE, int NWT = 8, bool PDLW = false, int TOKT = 32>
__global__ void __launch_bounds__(NWT * 32, MINB) dec_cluster_kernel(const Params p) {
  constexpr int TOK = TOKT, TSZ = TOK * 256, VOFF = TOK * 128;
  static_assert(TOK == 32 || TOK == 16, "tile of 16 or 32 tokens");
  static_assert(S * TSZ >= 4224, "per-warp merge scratch fits the warp's stages");
  extern __shared__ __align__(1024) uint8_t dsm[];
  uint8_t* stages = dsm + (((smem_u32(dsm) + 1023) & ~1023u) - smem_u32(dsm));
  int* rings = reinterpret_cast<int*>(stages + CLB<S, NWT, TOK>::BODY);
  float* scr = reinterpret_cast<float*>(stages);
  float* cpart = scr + NWT * 16 * 66;
  float* comb = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(rings) + CLB<S, NWT, TOK>::RING);
  const uint32_t mbar = smem_u32(comb + 16 * 68);
  uint4* qsm = reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(comb) + CLB<S, NWT, TOK>::COMB + 16);
  // MODE 0 (sliding clusters): warps 0-1 normalize / rotate q once into shared memory for all warps (qsh), and with PDL
  // the q loads sit right after griddepcontrol.wait (wearly). MODE 1 (split-K): every warp computes its own q.
  constexpr bool qsh = MODE == 0;
  constexpr bool wearly = PDLW && qsh;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
  const int hp = blockIdx.y, rank = blockIdx.x, b = blockIdx.z;
  const int k = p.kt & 0xffff, tlbw = (p.kt >> 16) & 0xff;
  const bool batch1 = (p.kt >> 24) & 1;
  const int seq = p.seq_lens[b];
  const int64_t crow_all = p.cache_loc[b];
  const float ks = *p.k_scale, vs = *p.v_scale;
  if (warp == 0 && lane < tlbw) {
    const size_t o = (size_t)lane << 21;
    asm volatile("prefetch.global.L2 [%0];\n" :: "l"(p.k_cache + o));
    asm volatile("prefetch.global.L2 [%0];\n" :: "l"(p.v_cache + o));
  }
  if (batch1) {
    const char* r0c = reinterpret_cast<const char*>(p.page_table + (size_t)b * p.pt_stride);
    if (MODE == 0) {
      if (lane == 0) {
        const uintptr_t r0 = (uintptr_t)r0c & ~(uintptr_t)15;
        const uint32_t bytes = (uint32_t)(((uintptr_t)r0c + (uintptr_t)p.pt_stride * 4 + 15 - r0) & ~(uintptr_t)15);
        const uint32_t nw = (uint32_t)(k * NWT), wi = (uint32_t)(rank * NWT + warp);
        const uint32_t chunk = ((bytes + nw - 1) / nw + 15) & ~15u;
        const uint32_t c0 = wi * chunk, c1 = min(bytes, c0 + chunk);
        if (c1 > c0)
          asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" :: "l"(r0 + c0), "r"(c1 - c0) : "memory");
      }
    } else {
      const int nl = (p.pt_stride * 4 + 127) >> 7, nt = k * NWT * 32;
      for (int i = rank * NWT * 32 + tid; i < nl; i += nt) asm volatile("prefetch.global.L2 [%0];\n" :: "l"(r0c + ((size_t)i << 7)));
    }
  }
  const __nv_bfloat16* qbase = p.qkv + (size_t)b * p.qkv_stride;
  const int nrow = rank < 16 ? (16 - rank + k - 1) / k : 0;
  const bool has_row = MODE == 0 && warp < nrow;
  const int orow = rank + k * warp;
  const float invl = p.rope ? p.inv_freq[lane] : 0.f;
  const uint32_t st0 = smem_u32(stages);
  const int sh = p.page_shift;
  auto ldq2 = [&](const __nv_bfloat16* a) -> uint2 {
    if constexpr (PDLW) return __ldca(reinterpret_cast<const uint2*>(a));
    else return *reinterpret_cast<const uint2*>(a);
  };
  auto ldbf2 = [&](const __nv_bfloat16* a) -> __nv_bfloat162 {
    if constexpr (PDLW) return ldca_bf2(a);
    else return *reinterpret_cast<const __nv_bfloat162*>(a);
  };
  uint2 qr[2][4];
  __nv_bfloat162 gate = __floats2bfloat162_rn(0.f, 0.f);
  auto load_q = [&]() {
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      #pragma unroll
      for (int i = 0; i < 4; ++i) qr[h][i] = ldq2(qbase + (16 * hp + 8 * h + g) * 64 + 4 * q + 16 * i);
    }
    if (MODE == 1 && tid < nrow)
      asm volatile("prefetch.global.L2 [%0];\n" :: "l"(qbase + (p.Hq + 2 * p.Hkv) * 64 + (16 * hp + rank + k * tid) * 64));
    if (has_row) gate = ldbf2(qbase + (p.Hq + 2 * p.Hkv) * 64 + (16 * hp + orow) * 64 + 2 * lane);
  };
  auto load_q1 = [&]() {
    if (warp < 2) {
      #pragma unroll
      for (int i = 0; i < 4; ++i) qr[0][i] = ldq2(qbase + (16 * hp + 8 * warp + g) * 64 + 4 * q + 16 * i);
    }
    if (has_row) gate = ldbf2(qbase + (p.Hq + 2 * p.Hkv) * 64 + (16 * hp + orow) * 64 + 2 * lane);
  };
  if constexpr (!PDLW) {
    if constexpr (qsh) load_q1();
    else load_q();
  }
  if (MODE == 1 && p.cmb2 ? !PDLW : p.pdl == 1) pdl_trigger();
  if constexpr (wearly) {
    pdl_wait();
    load_q1();
  }
  if (MODE == 0) {
    if (tid == 0) {
      mbar_init(mbar, 1);
      if (k > 1) mbar_arrive_expect_tx(mbar, (uint32_t)(nrow * k * 264));
      fence_mbar_init_cluster();
    }
    cluster_arrive_relaxed();
  }
  const int lo = p.window ? max(0, seq - (p.window - 1)) : 0, n = seq + 1 - lo;
  const unsigned c0 = (unsigned)rank * (unsigned)n / (unsigned)k, c1 = (unsigned)(rank + 1) * (unsigned)n / (unsigned)k;
  const int cs = lo + (int)c0, cn = (int)(c1 - c0);
  const int ws = cs + (int)((unsigned)warp * (unsigned)cn / NWT), we = cs + (int)((unsigned)(warp + 1) * (unsigned)cn / NWT);
  const int ntile = (we - ws + TOK - 1) / TOK;
  const bool has_new = seq >= ws && seq < we;
  __nv_bfloat162 kr[2], vr[2];
  const int64_t crow = crow_all;
  auto load_new = [&]() {
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      kr[h] = ldbf2(qbase + (p.Hq + 2 * hp + h) * 64 + 2 * lane);
      vr[h] = ldbf2(qbase + (p.Hq + p.Hkv + 2 * hp + h) * 64 + 2 * lane);
    }
  };
  if constexpr (!PDLW || wearly) load_new();
  const int* ptb = p.page_table + (size_t)b * p.pt_stride;
  int* ring = rings + warp * (2 * S) * 32;
  auto issue_pt = [&](int z) {
    const int pos = ws + z * TOK + lane;
    const bool ok = lane < TOK && pos < we && pos < seq;
    cp_async4(smem_u32(ring + (z % (2 * S)) * 32 + lane), ok ? (const void*)(ptb + (pos >> sh)) : (const void*)ptb,
              ok ? 4 : 0);
  };
  #pragma unroll
  for (int z = 0; z < 2 * S - 1; ++z) issue_pt(z);
  cp_commit();
  uint32_t qf[2][8];
  uint16_t kb[2] = {0, 0}, vb[2] = {0, 0};
  float2 csl, csq[8];
  auto rope_prep = [&]() {
    csl = p.rope ? rope_cs(seq, invl) : make_float2(1.f, 0.f);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int f = 8 * (i >> 1) + 2 * q + (i & 1);
      csq[i] = make_float2(__shfl_sync(0xffffffffu, csl.x, f), __shfl_sync(0xffffffffu, csl.y, f));
    }
  };
  auto q_head = [&](const int h) {
    {
      float x[16];
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&qr[h][i].x);
        const __nv_bfloat162 c2 = *reinterpret_cast<const __nv_bfloat162*>(&qr[h][i].y);
        x[4 * i] = __low2float(a); x[4 * i + 1] = __high2float(a); x[4 * i + 2] = __low2float(c2); x[4 * i + 3] = __high2float(c2);
      }
      float ss = 0.f;
      #pragma unroll
      for (int t = 0; t < 16; ++t) ss += x[t] * x[t];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      const float r = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
      #pragma unroll
      for (int t = 0; t < 16; ++t) x[t] *= r;
      if (p.rope) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          #pragma unroll
          for (int pp = 0; pp < 2; ++pp) {
            const float2 c = csq[2 * i + pp];
            const float x0 = x[4 * i + 2 * pp], x1 = x[4 * i + 2 * pp + 1];
            x[4 * i + 2 * pp] = x0 * c.x - x1 * c.y;
            x[4 * i + 2 * pp + 1] = x0 * c.y + x1 * c.x;
          }
        }
      }
      #pragma unroll
      for (int i = 0; i < 4; ++i) e4m3x4_f16(pack4(x[4 * i], x[4 * i + 1], x[4 * i + 2], x[4 * i + 3]), qf[h][2 * i], qf[h][2 * i + 1]);
    }
  };
  auto new_kv = [&]() {
    {
      const float2 c = csl;
      const float rks = 1.f / ks, rvs = 1.f / vs;
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        float k0 = __low2float(kr[h]), k1 = __high2float(kr[h]);
        const float r = rsqrtf(warp_sum(k0 * k0 + k1 * k1) * (1.f / 64.f) + RMS_EPS);
        k0 *= r; k1 *= r;
        const float y0 = k0 * c.x - k1 * c.y, y1 = k0 * c.y + k1 * c.x;
        kb[h] = f2_fp8(y0 * rks, y1 * rks);
        vb[h] = f2_fp8(__low2float(vr[h]) * rvs, __high2float(vr[h]) * rvs);
      }
    }
  };
  auto qmath = [&]() { rope_prep(); q_head(0); q_head(1); new_kv(); };
  auto store_new = [&]() {
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      st_global_u16_if(p.k_cache + crow * (p.Hkv * 64) + (2 * hp + h) * 64 + 2 * lane, kb[h], has_new);
      st_global_u16_if(p.v_cache + crow * (p.Hkv * 64) + (2 * hp + h) * 64 + 2 * lane, vb[h], has_new);
    }
  };
  auto qmath_sh = [&]() {
    if (warp < 2) {
      rope_prep();
      q_head(0);
      qsm[(2 * warp) * 32 + lane] = make_uint4(qf[0][0], qf[0][1], qf[0][2], qf[0][3]);
      qsm[(2 * warp + 1) * 32 + lane] = make_uint4(qf[0][4], qf[0][5], qf[0][6], qf[0][7]);
    }
    if (has_new) {
      if (warp >= 2) csl = p.rope ? rope_cs(seq, invl) : make_float2(1.f, 0.f);
      new_kv();
      store_new();
    }
  };
  const float qk_log2 = p.qk_log2 * ks;
  const uint32_t wst = st0 + warp * (S * TSZ);
  auto issue_kv = [&](int x) {
    const int tp = ws + x * TOK;
    const uint32_t kst = wst + (x % S) * TSZ, vst = kst + VOFF;
    const int ent = ring[(x % (2 * S)) * 32 + lane];
    const int ch = lane & 7;
    const char* kb0 = reinterpret_cast<const char*>(p.k_cache) + hp * 128 + ch * 16;
    const char* vb0 = reinterpret_cast<const char*>(p.v_cache) + hp * 128 + ch * 16;
    #pragma unroll
    for (int u = 0; u < TOK / 4; ++u) {
      const int tau = (lane >> 3) + 4 * u, pos = tp + tau;
      int row = __shfl_sync(0xffffffffu, ent, tau);
      if (sh) row = (row << sh) + (pos & ((1 << sh) - 1));
      const uint32_t off = tau * 128 + ((ch ^ (tau & 7)) << 4);
      const int nb = pos < we ? 16 : 0;
      const size_t go = (size_t)row * (p.Hkv * 64);
      cp_async16(kst + off, kb0 + go, nb);
      cp_async16(vst + off, vb0 + go, nb);
    }
  };
  auto new_row = [&](int it) {
    const int tp = ws + it * TOK;
    const bool nr = has_new && seq >= tp && seq < tp + TOK;
    const int tau = nr ? seq - tp : 0;
    const uint32_t kst = wst + (it % S) * TSZ, vst = kst + VOFF;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int o = h * 64 + 2 * lane, chh = o >> 4;
      const uint32_t a = tau * 128 + ((chh ^ (tau & 7)) << 4) + (o & 15);
      st_shared_u16_if(kst + a, kb[h], nr);
      st_shared_u16_if(vst + a, vb[h], nr);
    }
    __syncwarp();
  };
  cp_wait<0>();
  __syncwarp();
  for (int x = 0; x < S - 1; ++x) { if (x < ntile) issue_kv(x); cp_commit(); }
  if constexpr (qsh) {
    qmath_sh();
    __syncthreads();
    cluster_wait_acq();
    {
      const uint4 a0 = qsm[lane], a1 = qsm[32 + lane], b0 = qsm[64 + lane], b1 = qsm[96 + lane];
      qf[0][0] = a0.x; qf[0][1] = a0.y; qf[0][2] = a0.z; qf[0][3] = a0.w;
      qf[0][4] = a1.x; qf[0][5] = a1.y; qf[0][6] = a1.z; qf[0][7] = a1.w;
      qf[1][0] = b0.x; qf[1][1] = b0.y; qf[1][2] = b0.z; qf[1][3] = b0.w;
      qf[1][4] = b1.x; qf[1][5] = b1.y; qf[1][6] = b1.z; qf[1][7] = b1.w;
    }
  } else {
    if constexpr (!PDLW) {
      qmath();
      store_new();
    }
    if constexpr (PDLW) {
      pdl_wait();
      if (MODE == 1 && p.cmb2) pdl_trigger();
      load_q();
      load_new();
      qmath();
      store_new();
    }
  }
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f}, o[8][4];
  #pragma unroll
  for (int i = 0; i < 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
  for (int it = 0; it < ntile; ++it) {
    __syncwarp();
    if (it + S - 1 < ntile) issue_kv(it + S - 1);
    issue_pt(it + 2 * S - 1);
    cp_commit();
    cp_wait<S - 1>();
    __syncwarp();
    new_row(it);
    const uint32_t kst = wst + (it % S) * TSZ, vst = kst + VOFF;
    const int nvalid = min(TOK, (we - ws) - it * TOK);
    float s[TOK / 8][4];
    #pragma unroll
    for (int nt = 0; nt < TOK / 8; ++nt) {
      s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
      const int row = 8 * nt + (lane & 7);
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int ch = 4 * h + (lane >> 3);
        uint32_t xx[4];
        ldsm_x4(kst + row * 128 + ((ch ^ (row & 7)) << 4), xx[0], xx[1], xx[2], xx[3]);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          uint32_t b0, b1;
          e4m3x4_f16(xx[i], b0, b1);
          if (h == 0) mma16(s[nt], qf[0][2 * i], 0u, qf[0][2 * i + 1], 0u, b0, b1);
          else mma16(s[nt], 0u, qf[1][2 * i], 0u, qf[1][2 * i + 1], b0, b1);
        }
      }
    }
    if (nvalid < TOK) {
      #pragma unroll
      for (int nt = 0; nt < TOK / 8; ++nt) {
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          if (8 * nt + 2 * q + e >= nvalid) { s[nt][e] = -INFINITY; s[nt][2 + e] = -INFINITY; }
        }
      }
    }
    softmax_rows<TOK / 8>(s, qk_log2, m, l, o);
    if constexpr (TOK == 32) {
      constexpr int N2 = TOK / 8 - 2, N3 = TOK / 8 - 1;
      const uint32_t ap0[2][4] = {{pack_h2(s[0][0], s[0][1]), 0u, pack_h2(s[1][0], s[1][1]), 0u},
                                  {pack_h2(s[N2][0], s[N2][1]), 0u, pack_h2(s[N3][0], s[N3][1]), 0u}};
      const uint32_t ap1[2][4] = {{0u, pack_h2(s[0][2], s[0][3]), 0u, pack_h2(s[1][2], s[1][3])},
                                  {0u, pack_h2(s[N2][2], s[N2][3]), 0u, pack_h2(s[N3][2], s[N3][3])}};
      pv16<2>(ap0, vst, 0, 0, lane, o);
      pv16<2>(ap1, vst, 0, 4, lane, o);
    } else {
      const uint32_t ap0[1][4] = {{pack_h2(s[0][0], s[0][1]), 0u, pack_h2(s[1][0], s[1][1]), 0u}};
      const uint32_t ap1[1][4] = {{0u, pack_h2(s[0][2], s[0][3]), 0u, pack_h2(s[1][2], s[1][3])}};
      pv16<1>(ap0, vst, 0, 0, lane, o);
      pv16<1>(ap1, vst, 0, 4, lane, o);
    }
  }
  cp_wait<0>();
  if (p.pdl == 2) pdl_trigger();
  l[0] += __shfl_xor_sync(0xffffffffu, l[0], 1); l[0] += __shfl_xor_sync(0xffffffffu, l[0], 2);
  l[1] += __shfl_xor_sync(0xffffffffu, l[1], 1); l[1] += __shfl_xor_sync(0xffffffffu, l[1], 2);
  __syncwarp();
  auto wpart = [&](int w) -> float* { return reinterpret_cast<float*>(stages + w * (S * TSZ)); };
  {
    float* mine = wpart(warp);
    if (q == 0) { mine[g] = m[0]; mine[8 + g] = m[1]; mine[16 + g] = l[0]; mine[24 + g] = l[1]; }
    float* wo = mine + 32;
    #pragma unroll
    for (int cc = 0; cc < 4; ++cc) {
      const int d = 16 * cc + 4 * q;
      *reinterpret_cast<float4*>(wo + g * 64 + d) = make_float4(o[2 * cc][0], o[2 * cc + 1][0], o[2 * cc][1], o[2 * cc + 1][1]);
      *reinterpret_cast<float4*>(wo + (8 + g) * 64 + d) = make_float4(o[2 * cc][2], o[2 * cc + 1][2], o[2 * cc][3], o[2 * cc + 1][3]);
    }
  }
  __syncthreads();
#define WM_(w, row) (wpart(w)[(row)])
#define WL_(w, row) (wpart(w)[16 + (row)])
#define WO_(w, row, d) (wpart(w) + 32 + (row) * 64 + (d))
  static_assert(MODE == 0 || NWT == 8, "MODE 1 assumes 8 warps");
  if constexpr (MODE == 0) {
    constexpr int NE = 256 / (NWT * 32);
    float4 acc[NE];
    float Mv[NE], ls[NE];
    #pragma unroll
    for (int j = 0; j < NE; ++j) {
      const int e = tid + j * NWT * 32, row = e >> 4, d = (e & 15) * 4;
      float M = -INFINITY;
      #pragma unroll
      for (int w = 0; w < NWT; ++w) M = fmaxf(M, WM_(w, row));
      float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
      float lsum = 0.f;
      #pragma unroll
      for (int w = 0; w < NWT; ++w) {
        const float mw = WM_(w, row);
        const float e2 = ex2(mw - M);
        const float sc = (mw == -INFINITY) ? 0.f : e2;
        const float4 v = *reinterpret_cast<const float4*>(WO_(w, row, d));
        a.x += sc * v.x; a.y += sc * v.y; a.z += sc * v.z; a.w += sc * v.w;
        lsum += sc * WL_(w, row);
      }
      acc[j] = a; Mv[j] = M; ls[j] = lsum;
    }
    const int lk = __ffs(k) - 1;
    #pragma unroll
    for (int j = 0; j < NE; ++j) {
      const int e = tid + j * NWT * 32, row = e >> 4, d = (e & 15) * 4;
      const int o = row & (k - 1);
      float* dst = comb + (((row >> lk) << lk) + rank) * 68;
      if (k > 1) {
        const uint32_t rb = mapa_u32(mbar, (uint32_t)o);
        st_async4(mapa_u32(smem_u32(dst + d), (uint32_t)o), acc[j], rb);
        if ((e & 15) == 0) st_async2(mapa_u32(smem_u32(dst + 64), (uint32_t)o), Mv[j], ls[j], rb);
      } else {
        *reinterpret_cast<float4*>(dst + d) = acc[j];
        if ((e & 15) == 0) { dst[64] = Mv[j]; dst[65] = ls[j]; }
      }
    }
  } else {
  for (int e = tid; e < 256; e += NWT * 32) {
    const int row = e >> 4, d = (e & 15) * 4;
    float M = -INFINITY;
    #pragma unroll
    for (int w = 0; w < NWT; ++w) M = fmaxf(M, WM_(w, row));
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    float lsum = 0.f;
    #pragma unroll
    for (int w = 0; w < NWT; ++w) {
      const float mw = WM_(w, row);
      const float e2 = ex2(mw - M);
      const float sc = (mw == -INFINITY) ? 0.f : e2;
      const float4 v = *reinterpret_cast<const float4*>(WO_(w, row, d));
      acc.x += sc * v.x; acc.y += sc * v.y; acc.z += sc * v.z; acc.w += sc * v.w;
      lsum += sc * WL_(w, row);
    }
    if (MODE == 0) {
      const int lk = __ffs(k) - 1;
      const int o = row & (k - 1);
      float* dst = comb + (((row >> lk) << lk) + rank) * 68;
      if (k > 1) {
        const uint32_t rb = mapa_u32(mbar, (uint32_t)o);
        st_async4(mapa_u32(smem_u32(dst + d), (uint32_t)o), acc, rb);
        if ((e & 15) == 0) st_async2(mapa_u32(smem_u32(dst + 64), (uint32_t)o), M, lsum, rb);
      } else {
        *reinterpret_cast<float4*>(dst + d) = acc;
        if ((e & 15) == 0) { dst[64] = M; dst[65] = lsum; }
      }
    } else {
      float* gp = p.part_o + ((((size_t)hp * p.B + b) * k + rank) * 16 + row) * 68;
      *reinterpret_cast<float4*>(gp + d) = acc;
      if ((e & 15) == 0) {
        if (p.cmb2) *reinterpret_cast<float2*>(gp + 64) = make_float2(M, lsum);
        else { cpart[row] = M; cpart[16 + row] = lsum; }
      }
    }
  }
  }
#undef WM_
#undef WL_
#undef WO_
  if (MODE == 1 && p.cmb2) return;
  if (MODE == 1) {
    __syncthreads();
    if (tid < 16) {
      const float mm = canon(cpart[tid]), ll = canon(cpart[16 + tid]);
      const unsigned long long v = (unsigned long long)__float_as_uint(mm) | ((unsigned long long)__float_as_uint(ll) << 32);
      st_rel_u64(p.part_o + ((((size_t)hp * p.B + b) * k + rank) * 16 + tid) * 68 + 64, v);
    }
  }
  if constexpr (MODE == 1) {
    constexpr int PJ = 17;
    float* wb = scr + NWT * 16 * 66 + 16 * 66;
    float2* sml = reinterpret_cast<float2*>(wb + NWT * 68);
    const float* gbase = p.part_o + (((size_t)hp * p.B + b) * k) * 16 * 68;
    for (int rr = rank; rr < 16; rr += k) {
      for (int t = tid; t < k; t += (NWT * 32)) {
        float* a = const_cast<float*>(gbase + ((size_t)t * 16 + rr) * 68 + 64);
        unsigned long long v = ld_acq_u64(a);
        while (v == 0xFFFFFFFFFFFFFFFFull) v = ld_acq_u64(a);
        sml[t] = make_float2(__uint_as_float((uint32_t)v), __uint_as_float((uint32_t)(v >> 32)));
        st_sent2_weak(a);
      }
      __syncthreads();
      float M = -INFINITY;
      #pragma unroll
      for (int j = 0; j < PJ; ++j) if (warp + 8 * j < k) M = fmaxf(M, sml[warp + 8 * j].x);
      float2 ov[PJ];
      #pragma unroll
      for (int j = 0; j < PJ; ++j) {
        const int t = warp + 8 * j;
        if (t < k) ov[j] = ld_cg2(gbase + ((size_t)t * 16 + rr) * 68 + 2 * lane);
      }
      float a0 = 0.f, a1 = 0.f, den = 0.f;
      #pragma unroll
      for (int j = 0; j < PJ; ++j) {
        const int t = warp + 8 * j;
        if (t < k) {
          const float2 ml = sml[t];
          const float w = (ml.x == -INFINITY) ? 0.f : ex2(ml.x - M);
          a0 += w * ov[j].x; a1 += w * ov[j].y; den += w * ml.y;
        }
      }
      wb[warp * 68 + 2 * lane] = a0; wb[warp * 68 + 2 * lane + 1] = a1;
      if (lane == 0) { wb[warp * 68 + 64] = M; wb[warp * 68 + 65] = den; }
      __syncthreads();
      if (warp == 0) {
        float MM = -INFINITY;
        #pragma unroll
        for (int w = 0; w < NWT; ++w) MM = fmaxf(MM, wb[w * 68 + 64]);
        float c0 = 0.f, c1 = 0.f, dd = 0.f;
        #pragma unroll
        for (int w = 0; w < NWT; ++w) {
          const float mw = wb[w * 68 + 64];
          const float sc = (mw == -INFINITY) ? 0.f : ex2(mw - MM);
          c0 += sc * wb[w * 68 + 2 * lane]; c1 += sc * wb[w * 68 + 2 * lane + 1]; dd += sc * wb[w * 68 + 65];
        }
        const float inv = vs / dd;
        c0 *= inv; c1 *= inv;
        const float rn = rsqrtf(warp_sum(c0 * c0 + c1 * c1) * (1.f / 64.f) + RMS_EPS);
        const __nv_bfloat162 gt = ldbf2(qbase + (p.Hq + 2 * p.Hkv) * 64 + (16 * hp + rr) * 64 + 2 * lane);
        const float g0 = 1.f / (1.f + __expf(-__low2float(gt))), g1 = 1.f / (1.f + __expf(-__high2float(gt)));
        *reinterpret_cast<__nv_bfloat162*>(p.out + (size_t)b * (p.Hq * 64) + (16 * hp + rr) * 64 + 2 * lane) =
            __floats2bfloat162_rn(c0 * rn * g0, c1 * rn * g1);
      }
      __syncthreads();
    }
    return;
  }
  if (k == 1) __syncthreads();
  for (int ri = warp; ri < nrow; ri += NWT) {
    const int row = rank + k * ri;
    const __nv_bfloat162 gt = ri == warp ? gate
        : ldbf2(qbase + (p.Hq + 2 * p.Hkv) * 64 + (16 * hp + row) * 64 + 2 * lane);
    const float g0 = __fdividef(1.f, 1.f + __expf(-__low2float(gt))), g1 = __fdividef(1.f, 1.f + __expf(-__high2float(gt)));
    if (k > 1) mbar_wait_par0(mbar);
    const float* cb = comb + ri * k * 68;
    float mv[16], lv[16];
    float2 ov[16];
    #pragma unroll
    for (int s = 0; s < 16; ++s) {
      const float* c = cb + min(s, k - 1) * 68;
      mv[s] = c[64]; lv[s] = c[65];
      ov[s] = *reinterpret_cast<const float2*>(c + 2 * lane);
    }
    float tm[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) tm[i] = fmaxf(mv[2 * i], mv[2 * i + 1]);
    #pragma unroll
    for (int i = 0; i < 4; ++i) tm[i] = fmaxf(tm[2 * i], tm[2 * i + 1]);
    const float M = fmaxf(fmaxf(tm[0], tm[1]), fmaxf(tm[2], tm[3]));
    float ta[8], tb[8], td[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int s0 = 2 * i, s1 = 2 * i + 1;
      const float w0 = (s0 < k && mv[s0] != -INFINITY) ? ex2(mv[s0] - M) : 0.f;
      const float w1 = (s1 < k && mv[s1] != -INFINITY) ? ex2(mv[s1] - M) : 0.f;
      ta[i] = fmaf(w0, ov[s0].x, w1 * ov[s1].x); tb[i] = fmaf(w0, ov[s0].y, w1 * ov[s1].y); td[i] = fmaf(w0, lv[s0], w1 * lv[s1]);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) { ta[i] += ta[i + 4]; tb[i] += tb[i + 4]; td[i] += td[i + 4]; }
    float a0 = (ta[0] + ta[2]) + (ta[1] + ta[3]), a1 = (tb[0] + tb[2]) + (tb[1] + tb[3]);
    const float den = (td[0] + td[2]) + (td[1] + td[3]);
    const float inv = __fdividef(vs, den);
    a0 *= inv; a1 *= inv;
    const float rn = rsqrtf(warp_sum(a0 * a0 + a1 * a1) * (1.f / 64.f) + RMS_EPS);
    *reinterpret_cast<__nv_bfloat162*>(p.out + (size_t)b * (p.Hq * 64) + (16 * hp + row) * 64 + 2 * lane) =
        __floats2bfloat162_rn(a0 * rn * g0, a1 * rn * g1);
  }
}
constexpr int DQ = 8, DS = 3, DCH = 256;
constexpr int DYN_STAGE = 8 * DS * 8192;
constexpr int DYN_SMEM = 1024 + DYN_STAGE + DQ * 256 * 4 + DQ * 4 + 8 * DS * 4 + 2 * DQ * 8;
__device__ __forceinline__ void mbw(uint32_t a, uint32_t ph) {
  asm volatile("{\n.reg .pred p;\nW%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W%=;\n}\n"
               :: "r"(a), "r"(ph) : "memory");
}
__device__ __forceinline__ void mba(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(a) : "memory"); }
__device__ __forceinline__ void cpa_arrive(uint32_t a) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(a) : "memory");
}
__device__ __forceinline__ void bar_compute() { asm volatile("bar.sync 1, 256;\n" ::: "memory"); }
// Full-layer split-K, 8 consumer warps + 1 producer warp; tiles are claimed through atomic counters in cnt. STL: the
// high half of k carries xs spill slots per (request, KV pair) for the partials. Merged by dec_combine_stl.
template <bool PDLW, bool STL>
__global__ void __launch_bounds__(288, 1) dec_dyn_kernel(const Params p, int k) {
  int xs = 0;
  if constexpr (STL) { xs = k >> 16; k &= 0xffff; }
  constexpr int TOK = 32, NWT = 8;
  extern __shared__ __align__(1024) uint8_t dsm[];
  uint8_t* stages = dsm + (((smem_u32(dsm) + 1023) & ~1023u) - smem_u32(dsm));
  int* pt = reinterpret_cast<int*>(stages + DYN_STAGE);
  int* cid = pt + DQ * 256;
  int* tpos = cid + DQ;
  uint64_t* bars = reinterpret_cast<uint64_t*>(tpos + 8 * DS);
  __shared__ int vinfo[4];
  const uint32_t fullb = smem_u32(bars), emptyb = fullb + DQ * 8;
  float* scr = reinterpret_cast<float*>(stages);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
  const int hp = blockIdx.y, rank = (int)(blockIdx.x % k), b = blockIdx.x / k;
  const uint32_t st0 = smem_u32(stages);
  const int sh = p.page_shift;
  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < DQ; ++s) { mbar_init(fullb + s * 8, 33); mbar_init(emptyb + s * 8, 8); }
  }
  if constexpr (!PDLW) pdl_trigger();
  __syncthreads();
  const int seq = p.seq_lens[b];
  const int n = seq + 1, nch = (n + DCH - 1) / DCH;
  const int* ptb = p.page_table + (size_t)b * p.pt_stride;
  if (STL && warp == 8) {
    int x = 0;
    auto publish = [&](int s, int c, int sq, const int* ptq, int tag) {
      const int pg0 = (c * DCH) >> sh;
      #pragma unroll
      for (int u = 0; u < DCH / 32; ++u) {
        const int i = u * 32 + lane, pg = pg0 + i;
        const bool ok = (pg << sh) < sq && pg < p.pt_stride;
        cp_async4(smem_u32(pt + s * 256 + i), ok ? (const void*)(ptq + pg) : (const void*)ptq, ok ? 4 : 0);
      }
      cpa_arrive(fullb + s * 8);
      __syncwarp();
      if (lane == 0) { cid[s] = c | tag; mba(fullb + s * 8); }
    };
    {
      int* ctr = p.cnt + hp * p.B + b;
      for (;; ++x) {
        const int s = x % DQ;
        if (x >= DQ) mbw(emptyb + s * 8, ((x / DQ) - 1) & 1);
        int c = 0;
        if (lane == 0) c = atomicAdd(ctr, 1);
        c = __shfl_sync(0xffffffffu, c, 0);
        if (c >= nch) break;
        publish(s, c, seq, ptb, 0);
      }
    }
    if (xs > 0) {
      int best = 0, bv = -1;
      for (int v = lane; v < p.B; v += 32) {
        if (v == b) continue;
        const int nv = (p.seq_lens[v] + 1 + DCH - 1) / DCH;
        const int rem = nv - atomicAdd(p.cnt + hp * p.B + v, 0);
        if (rem > best) { best = rem; bv = v; }
      }
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const int ob = __shfl_xor_sync(0xffffffffu, best, o), ov = __shfl_xor_sync(0xffffffffu, bv, o);
        if (ob > best || (ob == best && ov >= 0 && (bv < 0 || ov < bv))) { best = ob; bv = ov; }
      }
      int vs_ = -1;
      if (best >= 2) {
        if (lane == 0) vs_ = atomicAdd(p.cnt + p.HP * p.B + hp * p.B + bv, 1);
        vs_ = __shfl_sync(0xffffffffu, vs_, 0);
        if (vs_ >= xs) vs_ = -1;
      }
      if (vs_ >= 0) {
        const int sv = p.seq_lens[bv], nchv = (sv + 1 + DCH - 1) / DCH;
        if (lane == 0) { vinfo[0] = bv; vinfo[1] = vs_; vinfo[2] = sv; }
        const int* ptv = p.page_table + (size_t)bv * p.pt_stride;
        int* ctv = p.cnt + hp * p.B + bv;
        for (;; ++x) {
          const int s = x % DQ;
          if (x >= DQ) mbw(emptyb + s * 8, ((x / DQ) - 1) & 1);
          int c = 0;
          if (lane == 0) c = atomicAdd(ctv, 1);
          c = __shfl_sync(0xffffffffu, c, 0);
          if (c >= nchv) break;
          publish(s, c, sv, ptv, 0x40000000);
        }
      }
    }
    {
      const int s = x % DQ;
      if (x >= DQ) mbw(emptyb + s * 8, ((x / DQ) - 1) & 1);
      mba(fullb + s * 8);
      __syncwarp();
      if (lane == 0) { cid[s] = 0x7fffffff; mba(fullb + s * 8); }
    }
    return;
  }
  if (warp == 8) {
    int* ctr = p.cnt + hp * p.B + b;
    for (int x = 0; ; ++x) {
      const int s = x % DQ;
      if (x >= DQ) mbw(emptyb + s * 8, ((x / DQ) - 1) & 1);
      int c = 0;
      if (lane == 0) c = atomicAdd(ctr, 1);
      c = __shfl_sync(0xffffffffu, c, 0);
      const bool valid = c < nch;
      if (valid) {
        const int pg0 = (c * DCH) >> sh;
        #pragma unroll
        for (int u = 0; u < DCH / 32; ++u) {
          const int i = u * 32 + lane, pg = pg0 + i;
          const bool ok = (pg << sh) < seq && pg < p.pt_stride;
          cp_async4(smem_u32(pt + s * 256 + i), ok ? (const void*)(ptb + pg) : (const void*)ptb, ok ? 4 : 0);
        }
        cpa_arrive(fullb + s * 8);
      } else {
        mba(fullb + s * 8);
      }
      __syncwarp();
      if (lane == 0) { cid[s] = c; mba(fullb + s * 8); }
      if (!valid) break;
    }
    return;
  }
  const float ks = *p.k_scale, vs = *p.v_scale;
  const float invl = p.rope ? p.inv_freq[lane] : 0.f;
  const __nv_bfloat16* qbase = p.qkv + (size_t)b * p.qkv_stride;
  auto ldq2 = [&](const __nv_bfloat16* a) -> uint2 {
    if constexpr (PDLW) return __ldca(reinterpret_cast<const uint2*>(a));
    else return *reinterpret_cast<const uint2*>(a);
  };
  auto ldbf2 = [&](const __nv_bfloat16* a) -> __nv_bfloat162 {
    if constexpr (PDLW) return ldca_bf2(a);
    else return *reinterpret_cast<const __nv_bfloat162*>(a);
  };
  if constexpr (PDLW) {
    pdl_wait();
    if (tid == 0) pdl_trigger();
  }
  uint2 qr[2][4];
  #pragma unroll
  for (int h = 0; h < 2; ++h) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) qr[h][i] = ldq2(qbase + (16 * hp + 8 * h + g) * 64 + 4 * q + 16 * i);
  }
  if (tid < 16 && rank == (tid % k))
    asm volatile("prefetch.global.L2 [%0];\n" :: "l"(qbase + (p.Hq + 2 * p.Hkv) * 64 + (16 * hp + tid) * 64));
  __nv_bfloat162 kr[2], vr[2];
  #pragma unroll
  for (int h = 0; h < 2; ++h) {
    kr[h] = ldbf2(qbase + (p.Hq + 2 * hp + h) * 64 + 2 * lane);
    vr[h] = ldbf2(qbase + (p.Hq + p.Hkv + 2 * hp + h) * 64 + 2 * lane);
  }
  const int64_t crow = p.cache_loc[b];
  uint32_t qf[2][8];
  uint16_t kb[2], vb[2];
  {
    const float2 csl = p.rope ? rope_cs(seq, invl) : make_float2(1.f, 0.f);
    float2 csq[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int f = 8 * (i >> 1) + 2 * q + (i & 1);
      csq[i] = make_float2(__shfl_sync(0xffffffffu, csl.x, f), __shfl_sync(0xffffffffu, csl.y, f));
    }
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      float x[16];
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&qr[h][i].x);
        const __nv_bfloat162 c2 = *reinterpret_cast<const __nv_bfloat162*>(&qr[h][i].y);
        x[4 * i] = __low2float(a); x[4 * i + 1] = __high2float(a); x[4 * i + 2] = __low2float(c2); x[4 * i + 3] = __high2float(c2);
      }
      float ss = 0.f;
      #pragma unroll
      for (int t = 0; t < 16; ++t) ss += x[t] * x[t];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      const float r = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
      #pragma unroll
      for (int t = 0; t < 16; ++t) x[t] *= r;
      if (p.rope) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          #pragma unroll
          for (int pp = 0; pp < 2; ++pp) {
            const float2 c = csq[2 * i + pp];
            const float x0 = x[4 * i + 2 * pp], x1 = x[4 * i + 2 * pp + 1];
            x[4 * i + 2 * pp] = x0 * c.x - x1 * c.y;
            x[4 * i + 2 * pp + 1] = x0 * c.y + x1 * c.x;
          }
        }
      }
      #pragma unroll
      for (int i = 0; i < 4; ++i) e4m3x4_f16(pack4(x[4 * i], x[4 * i + 1], x[4 * i + 2], x[4 * i + 3]), qf[h][2 * i], qf[h][2 * i + 1]);
    }
    const float rks = 1.f / ks, rvs = 1.f / vs;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      float k0 = __low2float(kr[h]), k1 = __high2float(kr[h]);
      const float r = rsqrtf(warp_sum(k0 * k0 + k1 * k1) * (1.f / 64.f) + RMS_EPS);
      k0 *= r; k1 *= r;
      const float y0 = k0 * csl.x - k1 * csl.y, y1 = k0 * csl.y + k1 * csl.x;
      kb[h] = f2_fp8(y0 * rks, y1 * rks);
      vb[h] = f2_fp8(__low2float(vr[h]) * rvs, __high2float(vr[h]) * rvs);
    }
  }
  if (rank == 0 && warp == 0) {
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      *reinterpret_cast<uint16_t*>(p.k_cache + crow * p.row_bytes + (2 * hp + h) * 64 + 2 * lane) = kb[h];
      *reinterpret_cast<uint16_t*>(p.v_cache + crow * p.row_bytes + (2 * hp + h) * 64 + 2 * lane) = vb[h];
    }
  }
  const float qk_log2 = p.qk_log2 * ks;
  const uint32_t wst = st0 + warp * (DS * 8192);
  const int ch = lane & 7;
  const char* kb0 = reinterpret_cast<const char*>(p.k_cache) + hp * 128 + ch * 16;
  const char* vb0 = reinterpret_cast<const char*>(p.v_cache) + hp * 128 + ch * 16;
  auto issue = [&](int x) -> bool {
    const int s = x % DQ;
    mbw(fullb + s * 8, (x / DQ) & 1);
    const int c = cid[s];
    if (c >= nch) return false;
    const int tp = c * DCH + warp * TOK, pg0 = (c * DCH) >> sh;
    const uint32_t kst = wst + (x % DS) * 8192, vst = kst + 4096;
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int tau = (lane >> 3) + 4 * u, pos = tp + tau;
      int row = pt[s * 256 + ((pos >> sh) - pg0)];
      if (sh) row = (row << sh) + (pos & ((1 << sh) - 1));
      const uint32_t off = tau * 128 + ((ch ^ (tau & 7)) << 4);
      const int nb = pos < n ? 16 : 0;
      const size_t go = (size_t)row * p.row_bytes;
      cp_async16(kst + off, kb0 + go, nb);
      cp_async16(vst + off, vb0 + go, nb);
    }
    __syncwarp();
    if (lane == 0) { tpos[warp * DS + (x % DS)] = tp; mba(emptyb + s * 8); }
    return true;
  };
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f}, o[8][4];
  #pragma unroll
  for (int i = 0; i < 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
  int nis = 0;
  bool more = true;
  for (int x = 0; x < DS - 1; ++x) { if (more) { more = issue(x); nis += more; } cp_commit(); }
  for (int it = 0; it < nis; ++it) {
    __syncwarp();
    if (more) { more = issue(it + DS - 1); nis += more; }
    cp_commit();
    cp_wait<DS - 1>();
    __syncwarp();
    const int tp = tpos[warp * DS + (it % DS)];
    const uint32_t kst = wst + (it % DS) * 8192, vst = kst + 4096;
    if (seq >= tp && seq < tp + TOK) {
      const int tau = seq - tp;
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int o2 = h * 64 + 2 * lane, chh = o2 >> 4;
        const uint32_t a = tau * 128 + ((chh ^ (tau & 7)) << 4) + (o2 & 15);
        asm volatile("st.shared.u16 [%0], %1;\n" :: "r"(kst + a), "h"(kb[h]) : "memory");
        asm volatile("st.shared.u16 [%0], %1;\n" :: "r"(vst + a), "h"(vb[h]) : "memory");
      }
      __syncwarp();
    }
    const int nvalid = min(TOK, n - tp);
    float s[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
      const int row = 8 * nt + (lane & 7);
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int c8 = 4 * h + (lane >> 3);
        uint32_t xx[4];
        ldsm_x4(kst + row * 128 + ((c8 ^ (row & 7)) << 4), xx[0], xx[1], xx[2], xx[3]);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          uint32_t b0, b1;
          e4m3x4_f16(xx[i], b0, b1);
          if (h == 0) mma16(s[nt], qf[0][2 * i], 0u, qf[0][2 * i + 1], 0u, b0, b1);
          else mma16(s[nt], 0u, qf[1][2 * i], 0u, qf[1][2 * i + 1], b0, b1);
        }
      }
    }
    if (nvalid < TOK) {
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          if (8 * nt + 2 * q + e >= nvalid) { s[nt][e] = -INFINITY; s[nt][2 + e] = -INFINITY; }
        }
      }
    }
    softmax_rows<4>(s, qk_log2, m, l, o);
    {
      const uint32_t ap0[2][4] = {{pack_h2(s[0][0], s[0][1]), 0u, pack_h2(s[1][0], s[1][1]), 0u},
                                  {pack_h2(s[2][0], s[2][1]), 0u, pack_h2(s[3][0], s[3][1]), 0u}};
      const uint32_t ap1[2][4] = {{0u, pack_h2(s[0][2], s[0][3]), 0u, pack_h2(s[1][2], s[1][3])},
                                  {0u, pack_h2(s[2][2], s[2][3]), 0u, pack_h2(s[3][2], s[3][3])}};
      pv16<2>(ap0, vst, 0, 0, lane, o);
      pv16<2>(ap1, vst, 0, 4, lane, o);
    }
  }
  cp_wait<0>();
  l[0] += __shfl_xor_sync(0xffffffffu, l[0], 1); l[0] += __shfl_xor_sync(0xffffffffu, l[0], 2);
  l[1] += __shfl_xor_sync(0xffffffffu, l[1], 1); l[1] += __shfl_xor_sync(0xffffffffu, l[1], 2);
  bar_compute();
  float* wm = scr;
  float* wl = wm + NWT * 16;
  float* wo = wl + NWT * 16;
  if (q == 0) { wm[warp * 16 + g] = m[0]; wm[warp * 16 + 8 + g] = m[1]; wl[warp * 16 + g] = l[0]; wl[warp * 16 + 8 + g] = l[1]; }
  #pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const int d = 16 * cc + 4 * q;
    *reinterpret_cast<float4*>(wo + (warp * 16 + g) * 64 + d) = make_float4(o[2 * cc][0], o[2 * cc + 1][0], o[2 * cc][1], o[2 * cc + 1][1]);
    *reinterpret_cast<float4*>(wo + (warp * 16 + 8 + g) * 64 + d) = make_float4(o[2 * cc][2], o[2 * cc + 1][2], o[2 * cc][3], o[2 * cc + 1][3]);
  }
  bar_compute();
  {
    const int e = tid, row = e >> 4, d = (e & 15) * 4;
    float M = -INFINITY;
    #pragma unroll
    for (int w = 0; w < NWT; ++w) M = fmaxf(M, wm[w * 16 + row]);
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    float lsum = 0.f;
    #pragma unroll
    for (int w = 0; w < NWT; ++w) {
      const float mw = wm[w * 16 + row];
      const float e2 = ex2(mw - M);
      const float sc = (mw == -INFINITY) ? 0.f : e2;
      const float4 v = *reinterpret_cast<const float4*>(wo + (w * 16 + row) * 64 + d);
      acc.x += sc * v.x; acc.y += sc * v.y; acc.z += sc * v.z; acc.w += sc * v.w;
      lsum += sc * wl[w * 16 + row];
    }
    float* gp = p.part_o + ((((size_t)hp * p.B + b) * k + rank) * 16 + row) * 68;
    *reinterpret_cast<float4*>(gp + d) = acc;
    if ((e & 15) == 0) *reinterpret_cast<float2*>(gp + 64) = make_float2(M, lsum);
  }
  if constexpr (STL) {
    if (cid[nis % DQ] != 0x7fffffff) {
      bar_compute();
      const int bv = vinfo[0], vslot = vinfo[1], sv = vinfo[2], nv = sv + 1;
      {
        const __nv_bfloat16* qv = p.qkv + (size_t)bv * p.qkv_stride;
        uint2 qr2[2][4];
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
          #pragma unroll
          for (int i = 0; i < 4; ++i) qr2[h][i] = ldq2(qv + (16 * hp + 8 * h + g) * 64 + 4 * q + 16 * i);
        }
        __nv_bfloat162 kr2[2], vr2[2];
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
          kr2[h] = ldbf2(qv + (p.Hq + 2 * hp + h) * 64 + 2 * lane);
          vr2[h] = ldbf2(qv + (p.Hq + p.Hkv + 2 * hp + h) * 64 + 2 * lane);
        }
        const float2 csl = p.rope ? rope_cs(sv, invl) : make_float2(1.f, 0.f);
        float2 csq[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int f = 8 * (i >> 1) + 2 * q + (i & 1);
          csq[i] = make_float2(__shfl_sync(0xffffffffu, csl.x, f), __shfl_sync(0xffffffffu, csl.y, f));
        }
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
          float x[16];
          #pragma unroll
          for (int i = 0; i < 4; ++i) {
            const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&qr2[h][i].x);
            const __nv_bfloat162 c2 = *reinterpret_cast<const __nv_bfloat162*>(&qr2[h][i].y);
            x[4 * i] = __low2float(a); x[4 * i + 1] = __high2float(a); x[4 * i + 2] = __low2float(c2); x[4 * i + 3] = __high2float(c2);
          }
          float ss = 0.f;
          #pragma unroll
          for (int t = 0; t < 16; ++t) ss += x[t] * x[t];
          ss += __shfl_xor_sync(0xffffffffu, ss, 1);
          ss += __shfl_xor_sync(0xffffffffu, ss, 2);
          const float r = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
          #pragma unroll
          for (int t = 0; t < 16; ++t) x[t] *= r;
          if (p.rope) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
              #pragma unroll
              for (int pp = 0; pp < 2; ++pp) {
                const float2 c = csq[2 * i + pp];
                const float x0 = x[4 * i + 2 * pp], x1 = x[4 * i + 2 * pp + 1];
                x[4 * i + 2 * pp] = x0 * c.x - x1 * c.y;
                x[4 * i + 2 * pp + 1] = x0 * c.y + x1 * c.x;
              }
            }
          }
          #pragma unroll
          for (int i = 0; i < 4; ++i) e4m3x4_f16(pack4(x[4 * i], x[4 * i + 1], x[4 * i + 2], x[4 * i + 3]), qf[h][2 * i], qf[h][2 * i + 1]);
        }
        const float rks = 1.f / ks, rvs = 1.f / vs;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
          float k0 = __low2float(kr2[h]), k1 = __high2float(kr2[h]);
          const float r = rsqrtf(warp_sum(k0 * k0 + k1 * k1) * (1.f / 64.f) + RMS_EPS);
          k0 *= r; k1 *= r;
          const float y0 = k0 * csl.x - k1 * csl.y, y1 = k0 * csl.y + k1 * csl.x;
          kb[h] = f2_fp8(y0 * rks, y1 * rks);
          vb[h] = f2_fp8(__low2float(vr2[h]) * rvs, __high2float(vr2[h]) * rvs);
        }
      }
      m[0] = m[1] = -INFINITY; l[0] = l[1] = 0.f;
      #pragma unroll
      for (int i = 0; i < 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
      auto issue_v = [&](int x) -> bool {
        const int s = x % DQ;
        mbw(fullb + s * 8, (x / DQ) & 1);
        const int c0 = cid[s];
        if (c0 == 0x7fffffff) return false;
        const int c = c0 & (0x40000000 - 1);
        const int tp = c * DCH + warp * TOK, pg0 = (c * DCH) >> sh;
        const uint32_t kst = wst + (x % DS) * 8192, vst = kst + 4096;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
          const int tau = (lane >> 3) + 4 * u, pos = tp + tau;
          int row = pt[s * 256 + ((pos >> sh) - pg0)];
          if (sh) row = (row << sh) + (pos & ((1 << sh) - 1));
          const uint32_t off = tau * 128 + ((ch ^ (tau & 7)) << 4);
          const int nb = pos < nv ? 16 : 0;
          const size_t go = (size_t)row * p.row_bytes;
          cp_async16(kst + off, kb0 + go, nb);
          cp_async16(vst + off, vb0 + go, nb);
        }
        __syncwarp();
        if (lane == 0) { tpos[warp * DS + (x % DS)] = tp; mba(emptyb + s * 8); }
        return true;
      };
      int nis2 = nis;
      bool more2 = true;
      for (int x = nis; x < nis + DS - 1; ++x) { if (more2) { more2 = issue_v(x); nis2 += more2; } cp_commit(); }
      for (int it = nis; it < nis2; ++it) {
        __syncwarp();
        if (more2) { more2 = issue_v(it + DS - 1); nis2 += more2; }
        cp_commit();
        cp_wait<DS - 1>();
        __syncwarp();
        const int tp = tpos[warp * DS + (it % DS)];
        const uint32_t kst = wst + (it % DS) * 8192, vst = kst + 4096;
        if (sv >= tp && sv < tp + TOK) {
          const int tau = sv - tp;
          #pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int o2 = h * 64 + 2 * lane, chh = o2 >> 4;
            const uint32_t a = tau * 128 + ((chh ^ (tau & 7)) << 4) + (o2 & 15);
            asm volatile("st.shared.u16 [%0], %1;\n" :: "r"(kst + a), "h"(kb[h]) : "memory");
            asm volatile("st.shared.u16 [%0], %1;\n" :: "r"(vst + a), "h"(vb[h]) : "memory");
          }
          __syncwarp();
        }
        const int nvalid = min(TOK, nv - tp);
        float s[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
          const int row = 8 * nt + (lane & 7);
          #pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int c8 = 4 * h + (lane >> 3);
            uint32_t xx[4];
            ldsm_x4(kst + row * 128 + ((c8 ^ (row & 7)) << 4), xx[0], xx[1], xx[2], xx[3]);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
              uint32_t b0, b1;
              e4m3x4_f16(xx[i], b0, b1);
              if (h == 0) mma16(s[nt], qf[0][2 * i], 0u, qf[0][2 * i + 1], 0u, b0, b1);
              else mma16(s[nt], 0u, qf[1][2 * i], 0u, qf[1][2 * i + 1], b0, b1);
            }
          }
        }
        if (nvalid < TOK) {
          #pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
              if (8 * nt + 2 * q + e >= nvalid) { s[nt][e] = -INFINITY; s[nt][2 + e] = -INFINITY; }
            }
          }
        }
        softmax_rows<4>(s, qk_log2, m, l, o);
        {
          const uint32_t ap0[2][4] = {{pack_h2(s[0][0], s[0][1]), 0u, pack_h2(s[1][0], s[1][1]), 0u},
                                      {pack_h2(s[2][0], s[2][1]), 0u, pack_h2(s[3][0], s[3][1]), 0u}};
          const uint32_t ap1[2][4] = {{0u, pack_h2(s[0][2], s[0][3]), 0u, pack_h2(s[1][2], s[1][3])},
                                      {0u, pack_h2(s[2][2], s[2][3]), 0u, pack_h2(s[3][2], s[3][3])}};
          pv16<2>(ap0, vst, 0, 0, lane, o);
          pv16<2>(ap1, vst, 0, 4, lane, o);
        }
      }
      cp_wait<0>();
      l[0] += __shfl_xor_sync(0xffffffffu, l[0], 1); l[0] += __shfl_xor_sync(0xffffffffu, l[0], 2);
      l[1] += __shfl_xor_sync(0xffffffffu, l[1], 1); l[1] += __shfl_xor_sync(0xffffffffu, l[1], 2);
      bar_compute();
      float* wm = scr;
      float* wl = wm + NWT * 16;
      float* wo = wl + NWT * 16;
      if (q == 0) { wm[warp * 16 + g] = m[0]; wm[warp * 16 + 8 + g] = m[1]; wl[warp * 16 + g] = l[0]; wl[warp * 16 + 8 + g] = l[1]; }
      #pragma unroll
      for (int cc = 0; cc < 4; ++cc) {
        const int d = 16 * cc + 4 * q;
        *reinterpret_cast<float4*>(wo + (warp * 16 + g) * 64 + d) = make_float4(o[2 * cc][0], o[2 * cc + 1][0], o[2 * cc][1], o[2 * cc + 1][1]);
        *reinterpret_cast<float4*>(wo + (warp * 16 + 8 + g) * 64 + d) = make_float4(o[2 * cc][2], o[2 * cc + 1][2], o[2 * cc][3], o[2 * cc + 1][3]);
      }
      bar_compute();
      {
        const int e = tid, row = e >> 4, d = (e & 15) * 4;
        float M = -INFINITY;
        #pragma unroll
        for (int w = 0; w < NWT; ++w) M = fmaxf(M, wm[w * 16 + row]);
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
        float lsum = 0.f;
        #pragma unroll
        for (int w = 0; w < NWT; ++w) {
          const float mw = wm[w * 16 + row];
          const float e2 = ex2(mw - M);
          const float sc = (mw == -INFINITY) ? 0.f : e2;
          const float4 v = *reinterpret_cast<const float4*>(wo + (w * 16 + row) * 64 + d);
          acc.x += sc * v.x; acc.y += sc * v.y; acc.z += sc * v.z; acc.w += sc * v.w;
          lsum += sc * wl[w * 16 + row];
        }
        float* gp = p.part_o + ((((size_t)p.HP * p.B * k) + ((size_t)hp * p.B + bv) * xs + vslot) * 16 + row) * 68;
        *reinterpret_cast<float4*>(gp + d) = acc;
        if ((e & 15) == 0) *reinterpret_cast<float2*>(gp + 64) = make_float2(M, lsum);
      }
    }
  }
}
__device__ __forceinline__ __nv_bfloat162 gate_of(const Params& p, int b, int hp, int r, int lane) {
  return ldcg_bf2(p.qkv + (size_t)b * p.qkv_stride + (p.Hq + 2 * p.Hkv) * 64 + (16 * hp + r) * 64 + 2 * lane);
}
__device__ __forceinline__ void finish_out(const Params& p, int b, int hp, int r, int lane, float c0, float c1, float dd,
                                           bool store, __nv_bfloat162 gt, float vs) {
  const float inv = vs / dd;
  c0 *= inv; c1 *= inv;
  const float rn = rsqrtf(warp_sum(c0 * c0 + c1 * c1) * (1.f / 64.f) + RMS_EPS);
  const float g0 = 1.f / (1.f + __expf(-__low2float(gt))), g1 = 1.f / (1.f + __expf(-__high2float(gt)));
  const __nv_bfloat162 res = __floats2bfloat162_rn(c0 * rn * g0, c1 * rn * g1);
  if (store) *reinterpret_cast<__nv_bfloat162*>(p.out + (size_t)b * (p.Hq * 64) + (16 * hp + r) * 64 + 2 * lane) = res;
  else asm volatile("" :: "r"(*reinterpret_cast<const uint32_t*>(&res)));
}
// Split-K combine: one warp per (request, head row) merges the k partials, normalizes and applies the gate.
// _big: k > 32 partials; _small<KMAX>: k <= KMAX; _stl: dec_dyn_kernel's partials and spill slots.
__global__ void __launch_bounds__(128) dec_combine_big(const Params p, int k) {
  constexpr int KW = 34;
  __shared__ float wb[4][68];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, hp = blockIdx.y;
  if (p.pdl == 1 && !p.cmbtrig) pdl_trigger();
  const int g = blockIdx.x, b = g >> 4, r = g & 15;
  const int kw = (k + 3) >> 2, j0 = warp * kw, jn = max(0, min(kw, k - j0));
  const __nv_bfloat162 gt = gate_of(p, b, hp, r, lane);
  const float vs = *p.v_scale;
  #pragma unroll 1
  for (int pass = 0; pass < 2; ++pass) {
  if (pass == 1) {
    pdl_wait();
    if (p.cmbtrig) pdl_trigger();
    if (p.dyn && blockIdx.x == 0 && blockIdx.y == 0)
      for (int i = tid; i < p.HP * p.B; i += blockDim.x) p.cnt[i] = 0;
  }
  const float* base = p.part_o + (((size_t)hp * p.B + b) * k) * 16 * 68 + r * 68;
  float2 ov[KW];
  #pragma unroll
  for (int j = 0; j < KW; ++j) {
    const int t = j0 + min(j, max(jn - 1, 0));
    ov[j] = (pass || p.B > 1) ? __ldcg(reinterpret_cast<const float2*>(base + (size_t)t * 16 * 68) + lane) : make_float2(0.f, 0.f);
  }
  const int ta = j0 + min(lane, max(jn - 1, 0)), tb = j0 + min(lane + 32, max(jn - 1, 0));
  const float2 mla = (pass || p.B > 1) ? __ldcg(reinterpret_cast<const float2*>(base + (size_t)ta * 16 * 68 + 64)) : make_float2(0.f, 1.f);
  const float2 mlb = (pass || p.B > 1) ? __ldcg(reinterpret_cast<const float2*>(base + (size_t)tb * 16 * 68 + 64)) : make_float2(0.f, 1.f);
  const bool va = lane < jn, vb = lane + 32 < jn;
  float M = fmaxf(va ? mla.x : -INFINITY, vb ? mlb.x : -INFINITY);
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
  const float ea = ex2(mla.x - M), eb = ex2(mlb.x - M);
  const float wa = (va && mla.x != -INFINITY) ? ea : 0.f, wbb = (vb && mlb.x != -INFINITY) ? eb : 0.f;
  float den = wa * mla.y + wbb * mlb.y;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) den += __shfl_xor_sync(0xffffffffu, den, o);
  float a0 = 0.f, a1 = 0.f;
  #pragma unroll
  for (int j = 0; j < KW; ++j) {
    const float w = __shfl_sync(0xffffffffu, j < 32 ? wa : wbb, j & 31);
    const float wj = j < jn ? w : 0.f;
    a0 = fmaf(wj, ov[j].x, a0); a1 = fmaf(wj, ov[j].y, a1);
  }
  wb[warp][2 * lane] = a0; wb[warp][2 * lane + 1] = a1;
  if (lane == 0) { wb[warp][64] = (jn > 0) ? M : -INFINITY; wb[warp][65] = den; }
  __syncthreads();
  if (warp == 0) {
    float MM = -INFINITY;
    #pragma unroll
    for (int w = 0; w < 4; ++w) MM = fmaxf(MM, wb[w][64]);
    float c0 = 0.f, c1 = 0.f, dd = 0.f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
      const float mw = wb[w][64];
      const float e = ex2(mw - MM);
      const float sc = (mw == -INFINITY) ? 0.f : e;
      c0 = fmaf(sc, wb[w][2 * lane], c0); c1 = fmaf(sc, wb[w][2 * lane + 1], c1); dd = fmaf(sc, wb[w][65], dd);
    }
    finish_out(p, b, hp, r, lane, c0, c1, dd, pass == 1, gt, vs);
  }
  __syncthreads();
  }
}
template <int KMAX>
__global__ void __launch_bounds__(256) dec_combine_small(const Params p, int k) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, hp = blockIdx.y;
  if (p.pdl == 1 && !p.cmbtrig) pdl_trigger();
  const int g = blockIdx.x * 8 + warp;
  if (g >= p.B * 16) { pdl_wait(); if (p.cmbtrig) pdl_trigger(); return; }
  const __nv_bfloat162 gt = gate_of(p, g >> 4, hp, g & 15, lane);
  const float vs = *p.v_scale;
  #pragma unroll 1
  for (int pass = 0; pass < 2; ++pass) {
  if (pass == 1) {
    pdl_wait();
    if (p.cmbtrig) pdl_trigger();
    if (p.dyn && blockIdx.x == 0 && blockIdx.y == 0)
      for (int i = tid; i < p.HP * p.B; i += blockDim.x) p.cnt[i] = 0;
  }
  const int b = g >> 4, r = g & 15;
  const float* base = p.part_o + (((size_t)hp * p.B + b) * k) * 16 * 68 + r * 68;
  float2 ov[KMAX];
  #pragma unroll
  for (int j = 0; j < KMAX; ++j) ov[j] = (pass || p.B > 1) ? __ldcg(reinterpret_cast<const float2*>(base + (size_t)min(j, k - 1) * 16 * 68) + lane) : make_float2(0.f, 0.f);
  const float2 ml = (pass || p.B > 1) ? __ldcg(reinterpret_cast<const float2*>(base + (size_t)min(lane, k - 1) * 16 * 68 + 64)) : make_float2(0.f, 1.f);
  const bool v = lane < k;
  float M = v ? ml.x : -INFINITY;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
  const float e = ex2(ml.x - M);
  const float wl = (v && ml.x != -INFINITY) ? e : 0.f;
  float den = wl * ml.y;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) den += __shfl_xor_sync(0xffffffffu, den, o);
  float a0 = 0.f, a1 = 0.f;
  #pragma unroll
  for (int j = 0; j < KMAX; ++j) {
    const float w = __shfl_sync(0xffffffffu, wl, j);
    const float wj = j < k ? w : 0.f;
    a0 = fmaf(wj, ov[j].x, a0); a1 = fmaf(wj, ov[j].y, a1);
  }
  finish_out(p, b, hp, r, lane, a0, a1, den, pass == 1, gt, vs);
  }
}
template <int KMAX>
__global__ void __launch_bounds__(256) dec_combine_stl(const Params p, int k) {
  const int kh = k & 0xffff, xs = k >> 16;
  k = kh + xs;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, hp = blockIdx.y;
  if (p.pdl == 1 && !p.cmbtrig) pdl_trigger();
  const int g = blockIdx.x * 8 + warp;
  if (g >= p.B * 16) { pdl_wait(); if (p.cmbtrig) pdl_trigger(); return; }
  const __nv_bfloat162 gt = gate_of(p, g >> 4, hp, g & 15, lane);
  const float vs = *p.v_scale;
  #pragma unroll 1
  for (int pass = 0; pass < 2; ++pass) {
  if (pass == 1) {
    pdl_wait();
    if (p.cmbtrig) pdl_trigger();
    if (p.dyn && blockIdx.x == 0 && blockIdx.y == 0)
      for (int i = tid; i < 2 * p.HP * p.B; i += blockDim.x) p.cnt[i] = 0;
  }
  const int b = g >> 4, r = g & 15;
  const float* base = p.part_o + (((size_t)hp * p.B + b) * kh) * 16 * 68 + r * 68;
  const float* bx = p.part_o + ((size_t)p.HP * p.B * kh + ((size_t)hp * p.B + b) * xs) * 16 * 68 + r * 68 - (size_t)kh * 16 * 68;
  float2 ov[KMAX];
  #pragma unroll
  for (int j = 0; j < KMAX; ++j) {
    const int jj = min(j, k - 1);
    const float* pj = jj >= kh ? bx + (size_t)jj * 16 * 68 : base + (size_t)jj * 16 * 68;
    ov[j] = (pass || p.B > 1) ? __ldcg(reinterpret_cast<const float2*>(pj) + lane) : make_float2(0.f, 0.f);
  }
  const int jl = min(lane, k - 1);
  const float* pml = jl >= kh ? bx + (size_t)jl * 16 * 68 : base + (size_t)jl * 16 * 68;
  const float2 ml = (pass || p.B > 1) ? __ldcg(reinterpret_cast<const float2*>(pml + 64)) : make_float2(0.f, 1.f);
  const bool v = lane < k && (lane < kh || ml.x != -INFINITY);
  float M = v ? ml.x : -INFINITY;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
  const float e = ex2(ml.x - M);
  const float wl = (v && ml.x != -INFINITY) ? e : 0.f;
  float den = wl != 0.f ? wl * ml.y : 0.f;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) den += __shfl_xor_sync(0xffffffffu, den, o);
  float a0 = 0.f, a1 = 0.f;
  #pragma unroll
  for (int j = 0; j < KMAX; ++j) {
    const float w = __shfl_sync(0xffffffffu, wl, j);
    const float wj = j < k ? w : 0.f;
    if (wj == 0.f) continue;
    a0 = fmaf(wj, ov[j].x, a0); a1 = fmaf(wj, ov[j].y, a1);
  }
  finish_out(p, b, hp, r, lane, a0, a1, den, pass == 1, gt, vs);
  if (pass == 1 && lane >= kh && lane < k && ml.x != -INFINITY)
    *const_cast<float*>(pml + 64) = -INFINITY;
  }
}
// attn_kernel<8> is never launched (verify has its own kernels) but stays instantiated: the __noinline__ helpers it
// shares with attn_kernel<1> (q_frag, ...) compile differently with a single caller.
template __global__ void attn_kernel<8>(const Params);
// Sliding-window cluster variants: 3 = 4 warps x 2 stages, 3 CTAs / SM; 1 = 8 warps x 1 stage, 2 CTAs / SM.
template <bool PDLW>
static void* cluster_kernel(int v) {
  return v == 3 ? (void*)dec_cluster_kernel<3, 2, 0, 4, PDLW> : (void*)dec_cluster_kernel<2, 1, 0, 8, PDLW>;
}
static int cluster_smem(int v) { return v == 3 ? CLB<2, 4>::SMEM : CLB<1>::SMEM; }
static int cluster_threads(int v) { return v == 3 ? 128 : NTHR; }
// cudaLaunchKernelExC with optional cluster dims and PDL (programmatic stream serialization)
static void launch(const void* fn, dim3 grid, int threads, int smem, int cluster, bool pdl, void** args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = dim3((unsigned)threads, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[2];
  int na = 0;
  if (cluster) {
    attr[na].id = cudaLaunchAttributeClusterDimension;
    attr[na].val.clusterDim.x = (unsigned)cluster; attr[na].val.clusterDim.y = 1; attr[na].val.clusterDim.z = 1;
    ++na;
  }
  if (pdl) {
    attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[na].val.programmaticStreamSerializationAllowed = 1;
    ++na;
  }
  cfg.attrs = attr;
  cfg.numAttrs = na;
  C10_CUDA_CHECK(cudaLaunchKernelExC(&cfg, fn, args));
}
}  // namespace
using namespace okc_dl_attn_decode;
// Clusters of k CTAs of variant v that fit on the GPU at once.
int64_t decode_cluster_capacity(int64_t k, int64_t v) {
  void* fn = cluster_kernel<false>((int)v);
  cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, cluster_smem((int)v));
  if (k > 8) cudaFuncSetAttribute(fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(k * 64), 1, 1);
  cfg.blockDim = dim3((unsigned)cluster_threads((int)v), 1, 1);
  cfg.dynamicSmemBytes = cluster_smem((int)v);
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = (unsigned)k; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr; cfg.numAttrs = 1;
  int n = 0;
  if (cudaOccupancyMaxActiveClusters(&n, fn, &cfg) != cudaSuccess) return 0;
  return n;
}
// k > 0: sliding window, clusters of k CTAs (variant v) per (request, KV pair).
// k < 0: full layer, split-K over -k CTAs per (request, KV pair) + a combine kernel; v > 0: v spill slots per
//        (request, pair) for the dynamic split-K kernel. k == 0: attn_kernel, G CTAs per KV pair over every request.
// trigger: launch dependents early (griddepcontrol.launch_dependents); pdl_wait: this launch waits on the previous one.
void decode_forward(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor page_table,
                    torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
                    torch::Tensor inv_freq, torch::Tensor out, torch::Tensor part_o, torch::Tensor part_ml,
                    torch::Tensor cnt, int64_t B, int64_t Hq, int64_t Hkv, int64_t page_size, int64_t window,
                    int64_t rope, int64_t G, double qk_log2, int64_t vt, int64_t k, int64_t v, int64_t trigger,
                    int64_t pdl_wait) {
  Params prm;
  prm.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  prm.qkv_stride = (int)qkv.size(-1);
  prm.seq_lens = seq_lens.data_ptr<int>();
  prm.cache_loc = cache_loc.data_ptr<int64_t>();
  prm.page_table = page_table.data_ptr<int>();
  prm.pt_stride = (int)page_table.size(1);
  prm.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  prm.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  prm.row_bytes = (int)(Hkv * 64);
  prm.k_scale = k_scale.data_ptr<float>();
  prm.v_scale = v_scale.data_ptr<float>();
  prm.inv_freq = inv_freq.data_ptr<float>();
  prm.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  prm.part_o = part_o.data_ptr<float>();
  prm.part_ml = reinterpret_cast<float2*>(part_ml.data_ptr<float>());
  prm.cnt = cnt.data_ptr<int>();
  prm.B = (int)B; prm.Hq = (int)Hq; prm.Hkv = (int)Hkv; prm.HP = (int)(Hkv / 2);
  int sh = 0; while ((1 << sh) < page_size) ++sh;
  prm.page_shift = sh;
  prm.window = (int)window; prm.rope = (int)rope; prm.G = (int)G; prm.R = 16;
  prm.qk_log2 = (float)qk_log2;
  prm.vt = (int)vt;
  prm.pdl = (int)trigger;
  prm.pdl_wait = (int)pdl_wait;
  prm.cmb2 = k < 0 ? 1 : 0;   // split-K: the partials are merged by a separate combine kernel
  prm.dyn = (k < 0 && v > 0) ? 1 : 0;
  prm.cmbtrig = 0;
  void* args[2] = {(void*)&prm, nullptr};
  const dim3 grid_kb((unsigned)(k < 0 ? -k : k), (unsigned)prm.HP, (unsigned)B);
  if (k > 0) {
    void* fn = pdl_wait ? cluster_kernel<true>((int)v) : cluster_kernel<false>((int)v);
    cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, cluster_smem((int)v));
    if (k > 8) cudaFuncSetAttribute(fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    prm.kt = (int)k | ((B == 1 ? 1 : 0) << 24);
    launch(fn, grid_kb, cluster_threads((int)v), cluster_smem((int)v), (int)k, pdl_wait, args);
    return;
  }
  if (k == 0) {
    const int smem = SMEM_HDR + NW * KC<1>::S * KC<1>::TOK * 256;
    cudaFuncSetAttribute(attn_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    launch((void*)attn_kernel<1>, dim3(prm.G, prm.HP, 1), NTHR, smem, 0, pdl_wait, args);
    return;
  }
  int kk = (int)-k;
  if (prm.dyn) {   // dynamic split-K with v spill slots, then dec_combine_stl
    void* fn = pdl_wait ? (void*)dec_dyn_kernel<true, true> : (void*)dec_dyn_kernel<false, true>;
    cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, DYN_SMEM);
    kk |= (int)v << 16;
    args[1] = (void*)&kk;
    launch(fn, dim3((unsigned)G, (unsigned)prm.HP, 1), 288, DYN_SMEM, 0, pdl_wait, args);
  } else {
    void* fn = pdl_wait ? (void*)dec_cluster_kernel<1, 3, 1, 8, true> : (void*)dec_cluster_kernel<1, 3, 1, 8, false>;
    cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, CLB<3>::SMEM);
    prm.kt = kk | ((B == 1 ? 1 : 0) << 24);
    launch(fn, grid_kb, NTHR, CLB<3>::SMEM, 0, pdl_wait, args);
  }
  // combine: one warp per (request, head row); 128-thread CTAs above 32 splits, else 8 rows per 256-thread CTA
  const int k2 = (int)-k;
  args[1] = (void*)&kk;
  const dim3 g2(k2 > 32 ? (unsigned)(B * 16) : (unsigned)((B * 16 + 7) / 8), (unsigned)prm.HP, 1);
  const void* comb = prm.dyn ? (const void*)dec_combine_stl<16> : k2 > 32 ? (const void*)dec_combine_big
                     : k2 > 8 ? (const void*)dec_combine_small<32> : (const void*)dec_combine_small<8>;
  launch(comb, g2, k2 > 32 ? 128 : 256, 0, 0, true, args);
}
"""

_DECODE_CPP_SRC = r"""
#include <torch/extension.h>
int64_t decode_cluster_capacity(int64_t k, int64_t v);
void decode_forward(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor page_table,
                    torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
                    torch::Tensor inv_freq, torch::Tensor out, torch::Tensor part_o, torch::Tensor part_ml,
                    torch::Tensor cnt, int64_t B, int64_t Hq, int64_t Hkv, int64_t page_size, int64_t window,
                    int64_t rope, int64_t G, double qk_log2, int64_t vt, int64_t k, int64_t v, int64_t trigger,
                    int64_t pdl_wait);
"""

# batch 1, sliding window: clusters of 16 CTAs that merge their partial softmax results through DSMEM.
_B1_CUDA_SRC = r"""

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>
#include <stdint.h>
namespace okc_dl_attn_b1 {
#define RMS_EPS 1e-5f
struct Params {
  const __nv_bfloat16* qkv; int qkv_stride;
  const int* seq_lens;
  const int64_t* cache_loc;
  const int* page_table;
  uint8_t* k_cache; uint8_t* v_cache;
  const float* k_scale; const float* v_scale;
  const float* inv_freq;
  __nv_bfloat16* out;
  int Hq, Hkv, page_shift, window, rope, pdl;
  long long cap;
  uint32_t* part_o; float2* part_ml; unsigned long long* cnt;
  float qk_log2;
  long long* trace;
};
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void cp_wait_all() { asm volatile("cp.async.wait_all;\n" ::: "memory"); }
__device__ __forceinline__ void e4m3x4_f16(uint32_t x, uint32_t& lo, uint32_t& hi) {
  asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.rn.f16x2.e4m3x2 %0, l;\n cvt.rn.f16x2.e4m3x2 %1, h;\n}\n"
      : "=r"(lo), "=r"(hi) : "r"(x));
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ uint16_t f2_fp8(float lo, float hi) {
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ uint32_t pack4(float x0, float x1, float x2, float x3) {
  return (uint32_t)f2_fp8(x0, x1) | ((uint32_t)f2_fp8(x2, x3) << 16);
}
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
#define WG_D64 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}"
#define WG_O64(M) M(d[0][0]), M(d[0][1]), M(d[0][2]), M(d[0][3]), M(d[1][0]), M(d[1][1]), M(d[1][2]), M(d[1][3]), M(d[2][0]), M(d[2][1]), M(d[2][2]), M(d[2][3]), M(d[3][0]), M(d[3][1]), M(d[3][2]), M(d[3][3]), M(d[4][0]), M(d[4][1]), M(d[4][2]), M(d[4][3]), M(d[5][0]), M(d[5][1]), M(d[5][2]), M(d[5][3]), M(d[6][0]), M(d[6][1]), M(d[6][2]), M(d[6][3]), M(d[7][0]), M(d[7][1]), M(d[7][2]), M(d[7][3]), M(d[8][0]), M(d[8][1]), M(d[8][2]), M(d[8][3]), M(d[9][0]), M(d[9][1]), M(d[9][2]), M(d[9][3]), M(d[10][0]), M(d[10][1]), M(d[10][2]), M(d[10][3]), M(d[11][0]), M(d[11][1]), M(d[11][2]), M(d[11][3]), M(d[12][0]), M(d[12][1]), M(d[12][2]), M(d[12][3]), M(d[13][0]), M(d[13][1]), M(d[13][2]), M(d[13][3]), M(d[14][0]), M(d[14][1]), M(d[14][2]), M(d[14][3]), M(d[15][0]), M(d[15][1]), M(d[15][2]), M(d[15][3])
#define RW(x) "+f"(x)
#define WO(x) "=f"(x)
__device__ __forceinline__ void wgmma_pv(float (&d)[8][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 1;\n}\n"
    : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int K> __device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(K) : "memory"); }
template <int N> __device__ __forceinline__ void fence_regs(float (&d)[N][4]) {
  #pragma unroll
  for (int i = 0; i < N; ++i) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+f"(d[i][j]) :: "memory");
  }
}
__device__ __forceinline__ void fence_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t r; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r;
}
__device__ __forceinline__ void desc4(uint32_t saddr, uint32_t step, uint64_t& d0, uint64_t& d1, uint64_t& d2, uint64_t& d3) {
  const uint32_t lo = ((saddr & 0x3FFFFu) >> 4) | 0x10000u;
  uint32_t l0, l1, l2, l3;
  asm volatile("add.u32 %0, %4, 0;\n add.u32 %1, %4, %5;\n add.u32 %2, %1, %5;\n add.u32 %3, %2, %5;\n"
               : "=r"(l0), "=r"(l1), "=r"(l2), "=r"(l3) : "r"(lo), "r"(step));
  asm volatile("mov.b64 %0, {%1, %2};\n" : "=l"(d0) : "r"(l0), "r"(0x40000040u));
  asm volatile("mov.b64 %0, {%1, %2};\n" : "=l"(d1) : "r"(l1), "r"(0x40000040u));
  asm volatile("mov.b64 %0, {%1, %2};\n" : "=l"(d2) : "r"(l2), "r"(0x40000040u));
  asm volatile("mov.b64 %0, {%1, %2};\n" : "=l"(d3) : "r"(l3), "r"(0x40000040u));
}
__device__ __forceinline__ void sts128(uint32_t a, uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
  asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(a), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}
__device__ __forceinline__ float2 rope_cs(int pos, float invf) {
  const float x = (float)pos * invf;
  const double xd = (double)x;
  const double k = rint(xd * 0.15915494309189535);
  const double r = fma(-k, 6.283185307179586, xd);
  float s, c;
  __sincosf((float)r, &s, &c);
  return make_float2(c, s);
}
__device__ __forceinline__ void mbar_init(uint32_t a, uint32_t cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(cnt) : "memory");
}
__device__ __forceinline__ void mbar_arrive_expect_tx(uint32_t a, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(a), "r"(tx) : "memory");
}
__device__ __forceinline__ void mbar_wait_par0(uint32_t a) {
  asm volatile("{\n.reg .pred p;\nWAIT_%=:\n"
               "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
               "@!p bra WAIT_%=;\n}\n" :: "r"(a) : "memory");
}
__device__ __forceinline__ uint32_t mapa_u32(uint32_t a, uint32_t rank) {
  uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(rank)); return r;
}
__device__ __forceinline__ void fence_mbar_init_cluster() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
__device__ __forceinline__ void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory"); }
__device__ __forceinline__ uint32_t cluster_rank() {
  uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r)); return r;
}
__device__ __forceinline__ void st_async4(uint32_t a, uint32_t x, uint32_t y, uint32_t z, uint32_t w, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];\n"
               :: "r"(a), "r"(x), "r"(y), "r"(z), "r"(w), "r"(bar) : "memory");
}
__device__ __forceinline__ void st_async2(uint32_t a, float x, float y, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];\n"
               :: "r"(a), "r"(__float_as_uint(x)), "r"(__float_as_uint(y)), "r"(bar) : "memory");
}
constexpr int OFF_KT = 0, OFF_V16 = 18432, OFF_V8 = 36864, OFF_CS = 45056, OFF_RECV = 47104, RSLOT = 256;
constexpr int OFF_RECV_ML = OFF_RECV + 32 * RSLOT, OFF_RECV_W = OFF_RECV_ML + 256;
constexpr int OFF_MBAR = OFF_RECV_W + 128, SL_USED = OFF_MBAR + 16;
constexpr int SL_SMEM = 120 * 1024;
static_assert(SL_USED + 1024 <= SL_SMEM, "smem");
__device__ __forceinline__ void wgmma_qk136_0(float (&d)[17][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 0, 0;\n wgmma.mma_async.sync.aligned.m64n136k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67}, {%68,%69,%70,%71}, %72, p, 1, 1;\n}\n"
    : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]), "=f"(d[8][0]), "=f"(d[8][1]), "=f"(d[8][2]), "=f"(d[8][3]), "=f"(d[9][0]), "=f"(d[9][1]), "=f"(d[9][2]), "=f"(d[9][3]), "=f"(d[10][0]), "=f"(d[10][1]), "=f"(d[10][2]), "=f"(d[10][3]), "=f"(d[11][0]), "=f"(d[11][1]), "=f"(d[11][2]), "=f"(d[11][3]), "=f"(d[12][0]), "=f"(d[12][1]), "=f"(d[12][2]), "=f"(d[12][3]), "=f"(d[13][0]), "=f"(d[13][1]), "=f"(d[13][2]), "=f"(d[13][3]), "=f"(d[14][0]), "=f"(d[14][1]), "=f"(d[14][2]), "=f"(d[14][3]), "=f"(d[15][0]), "=f"(d[15][1]), "=f"(d[15][2]), "=f"(d[15][3]), "=f"(d[16][0]), "=f"(d[16][1]), "=f"(d[16][2]), "=f"(d[16][3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void wgmma_qk136(float (&d)[17][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n wgmma.mma_async.sync.aligned.m64n136k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67}, {%68,%69,%70,%71}, %72, p, 1, 1;\n}\n"
    : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]), "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]), "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3]), "+f"(d[10][0]), "+f"(d[10][1]), "+f"(d[10][2]), "+f"(d[10][3]), "+f"(d[11][0]), "+f"(d[11][1]), "+f"(d[11][2]), "+f"(d[11][3]), "+f"(d[12][0]), "+f"(d[12][1]), "+f"(d[12][2]), "+f"(d[12][3]), "+f"(d[13][0]), "+f"(d[13][1]), "+f"(d[13][2]), "+f"(d[13][3]), "+f"(d[14][0]), "+f"(d[14][1]), "+f"(d[14][2]), "+f"(d[14][3]), "+f"(d[15][0]), "+f"(d[15][1]), "+f"(d[15][2]), "+f"(d[15][3]), "+f"(d[16][0]), "+f"(d[16][1]), "+f"(d[16][2]), "+f"(d[16][3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ uint64_t desc1(uint32_t saddr) {
  uint64_t d;
  const uint32_t lo = ((saddr & 0x3FFFFu) >> 4) | 0x10000u;
  asm volatile("mov.b64 %0, {%1, %2};\n" : "=l"(d) : "r"(lo), "r"(0x40000040u));
  return d;
}
// Bank-swizzled receive slots: owner word `lane` of the slot of row index ri holds dims d0, d0 + 1 (the writer, chunk u
// of lane q, stores at 16-byte position (4 u + q + 4 (ri & 3)) & 15; slide1 passes ri 0).
__device__ __forceinline__ int bsw_d0(int lane, int ri) {
  const int v = ((lane >> 1) - 4 * (ri & 3)) & 15;
  return 8 * (2 * (v >> 2) + (lane & 1)) + 2 * (v & 3);
}
// Batch 1, q_len 8, sliding window: 4 clusters of CS CTAs (4 warps each) split the window; QK^T / PV on wgmma; the
// partial softmax results merge through DSMEM into bank-swizzled receive slots.
template <int CS>
__global__ void __launch_bounds__(128, 1) slide_kernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) uint8_t dsm_raw[];
  const uint32_t raw = smem_u32(dsm_raw);
  const uint32_t base = (raw + 1023u) & ~1023u;
  uint8_t* dsm = dsm_raw + (base - raw);
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
  constexpr int RPO = 32 / CS;
  const int cl = blockIdx.x / CS, h = cl >> 1, t2 = cl & 1;
  const int r = (int)cluster_rank();
  const int j = 4 * t2 + w;
  const uint32_t KT = base + OFF_KT, V16 = base + OFF_V16, V8 = base + OFF_V8;
  float2* cs = reinterpret_cast<float2*>(dsm + OFF_CS);
  const uint32_t RECV = base + OFF_RECV, MBAR = base + OFF_MBAR;
  const uint32_t RECV_ML = base + OFF_RECV_ML, RECV_W = base + OFF_RECV_W;
  int seq;
  asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(seq) : "l"(p.seq_lens));
  if (tid == 0) {
    mbar_init(MBAR, 1);
    mbar_arrive_expect_tx(MBAR, (uint32_t)(RPO * CS * 256));
    mbar_init(MBAR + 8, 1);
    mbar_arrive_expect_tx(MBAR + 8, (uint32_t)(RPO * CS * 8));
    fence_mbar_init_cluster();
  }
  cluster_arrive_relaxed();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const bool nk = (r == CS - 1);
  const int jn = tid >> 4, d4 = 4 * (tid & 15);
  uint2 qv[4];
  uint32_t gu = 0u;
  uint2 kk = make_uint2(0u, 0u), vv = make_uint2(0u, 0u);
  long long crow = 0;
  auto load_qkv = [&]() {
    const __nv_bfloat16* src = p.qkv + (size_t)j * p.qkv_stride + (8 * h + g) * 64 + 4 * q;
    #pragma unroll
    for (int i = 0; i < 4; ++i) qv[i] = __ldcg(reinterpret_cast<const uint2*>(src + 16 * i));
    if (w < RPO) {
      const int rho = RPO * r + w;
      const int d0 = bsw_d0(lane, w);
      const unsigned int* gp = reinterpret_cast<const unsigned int*>(p.qkv + (size_t)(4 * t2 + (rho >> 3)) * p.qkv_stride +
                                                                     (p.Hq + 2 * p.Hkv) * 64 + (8 * h + (rho & 7)) * 64 + d0);
      gu = __ldcg(gp);
    }
    if (nk) {
      const __nv_bfloat16* rp = p.qkv + (size_t)jn * p.qkv_stride;
      kk = __ldcg(reinterpret_cast<const uint2*>(rp + (p.Hq + h) * 64 + d4));
      vv = __ldcg(reinterpret_cast<const uint2*>(rp + (p.Hq + p.Hkv + h) * 64 + d4));
    }
  };
  const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);
  const float invf = p.rope ? __ldg(p.inv_freq + lane) : 0.f;
  if (nk) crow = __ldg(reinterpret_cast<const long long*>(p.cache_loc) + jn);
  if (!p.pdl) load_qkv();
  const int lo = max(0, seq - (p.window - 1));
  const int n = seq - lo;
  const int c0 = lo + (r * n) / CS, len = lo + ((r + 1) * n) / CS - c0;
  const bool nke = nk && !p.pdl;
  auto nk_build = [&]() {
    const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kk);
    const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vv);
    float x0 = __low2float(k2[0]), x1 = __high2float(k2[0]), x2 = __low2float(k2[1]), x3 = __high2float(k2[1]);
    float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    ss += __shfl_xor_sync(0xffffffffu, ss, 8);
    const float rn = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
    x0 *= rn; x1 *= rn; x2 *= rn; x3 *= rn;
    if (p.rope) {
      const float2 e0 = cs[jn * 32 + 2 * (tid & 15)], e1 = cs[jn * 32 + 2 * (tid & 15) + 1];
      const float y0 = x0 * e0.x - x1 * e0.y, y1 = x0 * e0.y + x1 * e0.x;
      const float y2 = x2 * e1.x - x3 * e1.y, y3 = x2 * e1.y + x3 * e1.x;
      x0 = y0; x1 = y1; x2 = y2; x3 = y3;
    }
    const float iks = 1.f / ks, ivs = 1.f / vs;
    const uint32_t kb = pack4(x0 * iks, x1 * iks, x2 * iks, x3 * iks);
    const uint32_t vb = pack4(__low2float(v2[0]) * ivs, __high2float(v2[0]) * ivs, __low2float(v2[1]) * ivs,
                              __high2float(v2[1]) * ivs);
    if (t2 == 0) {
      *reinterpret_cast<uint32_t*>(p.k_cache + (size_t)crow * (p.Hkv * 64) + h * 64 + d4) = kb;
      *reinterpret_cast<uint32_t*>(p.v_cache + (size_t)crow * (p.Hkv * 64) + h * 64 + d4) = vb;
    }
    uint32_t vlo, vhi;
    e4m3x4_f16(vb, vlo, vhi);
    const int kr = 128 + jn, kbyte = 64 * h + d4, vbyte = 2 * d4;
    const uint32_t ka = KT + kr * 128 + (((kbyte >> 4) ^ (kr & 7)) << 4) + (kbyte & 15);
    const uint32_t va = V16 + kr * 128 + (((vbyte >> 4) ^ (kr & 7)) << 4) + (vbyte & 15);
    asm volatile("st.shared.b32 [%0], %1;" :: "r"(ka), "r"(kb) : "memory");
    asm volatile("st.shared.v2.b32 [%0], {%1, %2};" :: "r"(va), "r"(vlo), "r"(vhi) : "memory");
  };
  {
    const int sh = p.page_shift;
    const int e = (32 * w + lane < len) ? __ldg(p.page_table + ((c0 + 32 * w + lane) >> sh)) : 0;
    if (nke) {
      if (p.rope) { cs[tid] = rope_cs(seq + (tid >> 5), invf); cs[tid + 128] = rope_cs(seq + 4 + (tid >> 5), invf); }
      __syncthreads();
      nk_build();
    }
    const int c = lane & 3;
    #pragma unroll
    for (int jj = 0; jj < 4; ++jj) {
      const int kl = 8 * jj + (lane >> 2), key = 32 * w + kl, pos = c0 + key;
      const int ee = __shfl_sync(0xffffffffu, e, kl);
      if (key < len) {
        const size_t row = sh ? (((size_t)ee << sh) + (size_t)(pos & ((1 << sh) - 1))) : (size_t)ee;
        const size_t go = row * (size_t)(p.Hkv * 64) + (size_t)h * 64 + 16 * c;
        cp_async16(KT + key * 128 + (((4 * h + c) ^ (key & 7)) << 4), p.k_cache + go, 16);
        cp_async16(V8 + key * 64 + 16 * c, p.v_cache + go, 16);
      }
    }
    cp_commit();
  }
  if (p.rope && !nke) { cs[tid] = rope_cs(seq + (tid >> 5), invf); cs[tid + 128] = rope_cs(seq + 4 + (tid >> 5), invf); }
  if (p.pdl) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    load_qkv();
  }
  __syncthreads();
  uint32_t fq[4];
  {
    float x[16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&qv[i].x);
      const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&qv[i].y);
      x[4 * i] = __low2float(a); x[4 * i + 1] = __high2float(a); x[4 * i + 2] = __low2float(b); x[4 * i + 3] = __high2float(b);
    }
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      s0 = fmaf(x[4 * k], x[4 * k], s0); s1 = fmaf(x[4 * k + 1], x[4 * k + 1], s1);
      s2 = fmaf(x[4 * k + 2], x[4 * k + 2], s2); s3 = fmaf(x[4 * k + 3], x[4 * k + 3], s3);
    }
    float ss = (s0 + s1) + (s2 + s3);
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    const float rn = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
    #pragma unroll
    for (int k = 0; k < 16; ++k) x[k] *= rn;
    if (p.rope) {
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int pp = 0; pp < 2; ++pp) {
          const float2 cc = cs[j * 32 + 8 * i + 2 * q + pp];
          const float x0 = x[4 * i + 2 * pp], x1 = x[4 * i + 2 * pp + 1];
          x[4 * i + 2 * pp] = x0 * cc.x - x1 * cc.y;
          x[4 * i + 2 * pp + 1] = x0 * cc.y + x1 * cc.x;
        }
      }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) fq[i] = pack4(x[4 * i], x[4 * i + 1], x[4 * i + 2], x[4 * i + 3]);
  }
  float gs0 = 0.f, gs1 = 0.f;
  if (w < RPO) {
    const __nv_bfloat162 gt = *reinterpret_cast<const __nv_bfloat162*>(&gu);
    gs0 = __frcp_rn(1.f + __expf(-__low2float(gt)));
    gs1 = __frcp_rn(1.f + __expf(-__high2float(gt)));
  }
  const float qk_log2 = p.qk_log2 * ks;
  if (nk && !nke) nk_build();
  {
    const uint32_t z = 0u;
    if (tid < 16 && (tid >= 8 || !nk)) {
      #pragma unroll
      for (int c = 0; c < 8; ++c) sts128(V16 + (128 + tid) * 128 + c * 16, z, z, z, z);
    }
  }
  cp_wait_all();
  fence_async();
  __syncthreads();
  float sc[17][4];
  {
    uint64_t kd0, kd1, kd2, kd3;
    desc4(KT + 64 * h, 2, kd0, kd1, kd2, kd3);
    wgmma_fence();
    wgmma_qk136_0(sc, fq[0], 0u, fq[1], 0u, kd0);
    wgmma_qk136(sc, fq[2], 0u, fq[3], 0u, kd1);
    wgmma_commit();
  }
  wgmma_wait<0>();
  fence_regs(sc);
  float m, l;
  uint32_t pa[17];
  {
    const int H = len - 2 * q;
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      #pragma unroll
      for (int e = 0; e < 2; ++e) if (8 * nt + e >= H) sc[nt][e] = -INFINITY;
    }
    const int L0 = seq + j - (p.window - 1) - c0 - 2 * q;
    #pragma unroll
    for (int e = 0; e < 2; ++e) {
      if (e < L0) sc[0][e] = -INFINITY;
      if (!nk || 2 * q + e > j) sc[16][e] = -INFINITY;
    }
    float t[17];
    #pragma unroll
    for (int nt = 0; nt < 17; ++nt) t[nt] = fmaxf(sc[nt][0], sc[nt][1]);
    t[0] = fmaxf(t[0], t[16]);
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) t[nt] = fmaxf(t[nt], t[nt + 8]);
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) t[nt] = fmaxf(t[nt], t[nt + 4]);
    t[0] = fmaxf(fmaxf(t[0], t[2]), fmaxf(t[1], t[3]));
    float mx = fmaxf(t[0], __shfl_xor_sync(0xffffffffu, t[0], 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    m = mx * qk_log2;
    const float b = (mx == -INFINITY) ? 0.f : m - 8.f;
    {
      const bool vrow = tid < len;
      const uint4* vp = reinterpret_cast<const uint4*>(dsm + OFF_V8 + tid * 64);
      #pragma unroll
      for (int cc = 0; cc < 4; ++cc) {
        uint4 x = vp[cc];
        if (!vrow) x = make_uint4(0u, 0u, 0u, 0u);
        uint32_t ww[8];
        e4m3x4_f16(x.x, ww[0], ww[1]); e4m3x4_f16(x.y, ww[2], ww[3]);
        e4m3x4_f16(x.z, ww[4], ww[5]); e4m3x4_f16(x.w, ww[6], ww[7]);
        sts128(V16 + tid * 128 + (((2 * cc) ^ (tid & 7)) << 4), ww[0], ww[1], ww[2], ww[3]);
        sts128(V16 + tid * 128 + (((2 * cc + 1) ^ (tid & 7)) << 4), ww[4], ww[5], ww[6], ww[7]);
      }
    }
    float u[17];
    #pragma unroll
    for (int nt = 0; nt < 17; ++nt) {
      const float p0 = ex2(fmaf(sc[nt][0], qk_log2, -b)), p1 = ex2(fmaf(sc[nt][1], qk_log2, -b));
      u[nt] = p0 + p1;
      pa[nt] = pack_h2(p0, p1);
    }
    u[0] += u[16];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) u[nt] += u[nt + 8];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) u[nt] += u[nt + 4];
    l = (u[0] + u[2]) + (u[1] + u[3]);
  }
  fence_async();
  l += __shfl_xor_sync(0xffffffffu, l, 1);
  l += __shfl_xor_sync(0xffffffffu, l, 2);
  const float linv = l > 0.f ? __fdividef(1.f, l) : 0.f;
  const uint32_t MLBAR = MBAR + 8;
  cluster_wait();
  {
    const int rho = 8 * w + g, ow = rho / RPO, i = rho % RPO;
    const float m1 = __shfl_down_sync(0xffffffffu, m, 4), l1 = __shfl_down_sync(0xffffffffu, l, 4);
    if (q == 0 && (g & 1) == 0)
      st_async4(mapa_u32(RECV_ML + (uint32_t)((r * RPO + i) * 8), (uint32_t)ow), __float_as_uint(m), __float_as_uint(l),
                __float_as_uint(m1), __float_as_uint(l1), mapa_u32(MLBAR, (uint32_t)ow));
  }
  float wv[CS], wden = 0.f;
  bool wdone = false;
  auto weights = [&]() {
    const int ri = w, sl = lane & (CS - 1);
    const uint32_t rw = RECV_W + (uint32_t)(ri * CS * 4);
    float mv[CS];
    #pragma unroll
    for (int s2 = 0; s2 < CS; ++s2)
      asm volatile("ld.shared.f32 %0, [%1];" : "=f"(mv[s2]) : "r"(RECV_ML + (uint32_t)((s2 * RPO + ri) * 8)));
    float ms, ls;
    asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(ms), "=f"(ls) : "r"(RECV_ML + (uint32_t)((sl * RPO + ri) * 8)));
    if constexpr (CS == 16) {
      #pragma unroll
      for (int k = 0; k < 8; ++k) mv[k] = fmaxf(mv[k], mv[k + 8]);
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) mv[k] = fmaxf(mv[k], mv[k + 4]);
    mv[0] = fmaxf(fmaxf(mv[0], mv[2]), fmaxf(mv[1], mv[3]));
    const float wsl = (ms == -INFINITY) ? 0.f : ls * ex2(ms - mv[0]);
    if (lane < CS) asm volatile("st.shared.f32 [%0], %1;" :: "r"(rw + 4u * lane), "f"(wsl) : "memory");
    __syncwarp();
    float dv[CS];
    #pragma unroll
    for (int k = 0; k < CS / 4; ++k)
      asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];"
                   : "=f"(wv[4 * k]), "=f"(wv[4 * k + 1]), "=f"(wv[4 * k + 2]), "=f"(wv[4 * k + 3]) : "r"(rw + 16u * k) : "memory");
    #pragma unroll
    for (int k = 0; k < CS; ++k) dv[k] = wv[k];
    if constexpr (CS == 16) {
      #pragma unroll
      for (int k = 0; k < 8; ++k) dv[k] += dv[k + 8];
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) dv[k] += dv[k + 4];
    dv[0] = (dv[0] + dv[2]) + (dv[1] + dv[3]);
    wden = dv[0];
  };
  float o[8][4];
  {
    uint64_t vd[9];
    desc4(V16, 128, vd[0], vd[1], vd[2], vd[3]);
    desc4(V16 + 4 * 2048, 128, vd[4], vd[5], vd[6], vd[7]);
    vd[8] = desc1(V16 + 8 * 2048);
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    fence_regs(o);
    wgmma_fence();
    #pragma unroll
    for (int k2 = 0; k2 < 8; ++k2) wgmma_pv(o, pa[2 * k2], 0u, pa[2 * k2 + 1], 0u, vd[k2]);
    wgmma_pv(o, pa[16], 0u, 0u, 0u, vd[8]);
    wgmma_commit();
    wgmma_wait<0>();
    fence_regs(o);
  }
  {
    const int rho = 8 * w + g, ow = rho / RPO, i = rho % RPO;
    const uint32_t slot = RECV + (uint32_t)((r * RPO + i) * RSLOT);
    const uint32_t ra = mapa_u32(slot, (uint32_t)ow), rb = mapa_u32(MBAR, (uint32_t)ow);
    float ff[16];   // fp32 O / l: lane q's pairs jn = 0..7 (dims 8 jn + 2q, +1) -> bytes 64 q .. 64 q + 63
    #pragma unroll
    for (int k2 = 0; k2 < 8; ++k2) { ff[2 * k2] = o[k2][0] * linv; ff[2 * k2 + 1] = o[k2][1] * linv; }
    #pragma unroll
    for (int u = 0; u < 4; ++u)
      st_async4(ra + 16u * ((4u * u + q + 4u * (i & 3)) & 15u), __float_as_uint(ff[4 * u]), __float_as_uint(ff[4 * u + 1]), __float_as_uint(ff[4 * u + 2]), __float_as_uint(ff[4 * u + 3]), rb);
  }
  if (w < RPO) {
    mbar_wait_par0(MLBAR);
    weights();
    mbar_wait_par0(MBAR);
    const int ri = w, rho = RPO * r + ri;
    float2 ov[CS];
    #pragma unroll
    for (int s2 = 0; s2 < CS; ++s2)
      asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(ov[s2].x), "=f"(ov[s2].y) : "r"(RECV + (uint32_t)((s2 * RPO + ri) * RSLOT + 8 * lane)));
    float a0 = 0.f, a1 = 0.f, b0 = 0.f, b1 = 0.f;
    #pragma unroll
    for (int s2 = 0; s2 < CS; s2 += 2) {
      const float2 f0 = ov[s2], f1 = ov[s2 + 1];
      a0 = fmaf(wv[s2], f0.x, a0); a1 = fmaf(wv[s2], f0.y, a1);
      b0 = fmaf(wv[s2 + 1], f1.x, b0); b1 = fmaf(wv[s2 + 1], f1.y, b1);
    }
    const float inv = __fdividef(vs, wden);
    a0 = (a0 + b0) * inv; a1 = (a1 + b1) * inv;
    float ss = fmaf(a0, a0, a1 * a1);
    #pragma unroll
    for (int k = 1; k < 32; k <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
    const float rn = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
    const int d0 = bsw_d0(lane, w);
    __nv_bfloat16* op = p.out + (size_t)(4 * t2 + (rho >> 3)) * (p.Hq * 64) + (8 * h + (rho & 7)) * 64 + d0;
    *reinterpret_cast<__nv_bfloat162*>(op) = __floats2bfloat162_rn(a0 * rn * gs0, a1 * rn * gs1);
  }
}
// Batch 1, q_len 1, sliding window: the same scheme with 2 clusters of CS CTAs.
template <int CS>
__global__ void __launch_bounds__(128, 1) slide1_kernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) uint8_t dsm_raw[];
  const uint32_t raw = smem_u32(dsm_raw);
  const uint32_t base = (raw + 1023u) & ~1023u;
  uint8_t* dsm = dsm_raw + (base - raw);
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
  const int h = blockIdx.x / CS;
  const int r = (int)cluster_rank();
  const bool own = r < 8;
  const uint32_t KT = base + OFF_KT, V16 = base + OFF_V16, V8 = base + OFF_V8;
  float2* cs = reinterpret_cast<float2*>(dsm + OFF_CS);
  const uint32_t RECV = base + OFF_RECV, MBAR = base + OFF_MBAR, MLBAR = MBAR + 8;
  const uint32_t RECV_ML = base + OFF_RECV_ML, RECV_W = base + OFF_RECV_W;
  int seq;
  asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(seq) : "l"(p.seq_lens));
  if (tid == 0) {
    mbar_init(MBAR, 1);
    if (own) mbar_arrive_expect_tx(MBAR, (uint32_t)(CS * 256));
    mbar_init(MLBAR, 1);
    if (own) mbar_arrive_expect_tx(MLBAR, (uint32_t)(CS * 8));
    fence_mbar_init_cluster();
  }
  cluster_arrive_relaxed();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const bool nk = (r == CS - 1);
  const int d4 = 4 * (tid & 15);
  uint2 qv[4] = {make_uint2(0u, 0u), make_uint2(0u, 0u), make_uint2(0u, 0u), make_uint2(0u, 0u)};
  uint32_t gu = 0u;
  uint2 kk = make_uint2(0u, 0u), vv = make_uint2(0u, 0u);
  long long crow = 0;
  auto load_qkv = [&]() {
    if (w == 0) {
      const __nv_bfloat16* src = p.qkv + (8 * h + g) * 64 + 4 * q;
      #pragma unroll
      for (int i = 0; i < 4; ++i) qv[i] = __ldcg(reinterpret_cast<const uint2*>(src + 16 * i));
      if (own) {
        const int d0 = bsw_d0(lane, 0);
        gu = __ldcg(reinterpret_cast<const unsigned int*>(p.qkv + (p.Hq + 2 * p.Hkv) * 64 + (8 * h + r) * 64 + d0));
      }
      if (nk && lane < 16) {
        kk = __ldcg(reinterpret_cast<const uint2*>(p.qkv + (p.Hq + h) * 64 + d4));
        vv = __ldcg(reinterpret_cast<const uint2*>(p.qkv + (p.Hq + p.Hkv + h) * 64 + d4));
      }
    }
  };
  const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);
  const float invf = p.rope ? __ldg(p.inv_freq + lane) : 0.f;
  if (nk && tid < 16) crow = __ldg(reinterpret_cast<const long long*>(p.cache_loc));
  if (!p.pdl) load_qkv();
  const int lo = max(0, seq - (p.window - 1));
  const int n = seq - lo;
  const int c0 = lo + (r * n) / CS, len = lo + ((r + 1) * n) / CS - c0;
  const bool nke = nk && !p.pdl;
  auto nk_build = [&]() {
    if (w == 0) {
      const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kk);
      const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vv);
      float x0 = __low2float(k2[0]), x1 = __high2float(k2[0]), x2 = __low2float(k2[1]), x3 = __high2float(k2[1]);
      float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      ss += __shfl_xor_sync(0xffffffffu, ss, 8);
      const float rn = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
      x0 *= rn; x1 *= rn; x2 *= rn; x3 *= rn;
      if (p.rope) {
        const float2 e0 = cs[2 * (lane & 15)], e1 = cs[2 * (lane & 15) + 1];
        const float y0 = x0 * e0.x - x1 * e0.y, y1 = x0 * e0.y + x1 * e0.x;
        const float y2 = x2 * e1.x - x3 * e1.y, y3 = x2 * e1.y + x3 * e1.x;
        x0 = y0; x1 = y1; x2 = y2; x3 = y3;
      }
      const float iks = 1.f / ks, ivs = 1.f / vs;
      const uint32_t kb = pack4(x0 * iks, x1 * iks, x2 * iks, x3 * iks);
      const uint32_t vb = pack4(__low2float(v2[0]) * ivs, __high2float(v2[0]) * ivs, __low2float(v2[1]) * ivs,
                                __high2float(v2[1]) * ivs);
      if (lane < 16) {
        *reinterpret_cast<uint32_t*>(p.k_cache + (size_t)crow * (p.Hkv * 64) + h * 64 + d4) = kb;
        *reinterpret_cast<uint32_t*>(p.v_cache + (size_t)crow * (p.Hkv * 64) + h * 64 + d4) = vb;
        uint32_t vlo, vhi;
        e4m3x4_f16(vb, vlo, vhi);
        const int kr = 128, kbyte = 64 * h + d4, vbyte = 2 * d4;
        const uint32_t ka = KT + kr * 128 + (((kbyte >> 4) ^ (kr & 7)) << 4) + (kbyte & 15);
        const uint32_t va = V16 + kr * 128 + (((vbyte >> 4) ^ (kr & 7)) << 4) + (vbyte & 15);
        asm volatile("st.shared.b32 [%0], %1;" :: "r"(ka), "r"(kb) : "memory");
        asm volatile("st.shared.v2.b32 [%0], {%1, %2};" :: "r"(va), "r"(vlo), "r"(vhi) : "memory");
      }
    }
  };
  {
    const int sh = p.page_shift;
    const int e = (32 * w + lane < len) ? __ldg(p.page_table + ((c0 + 32 * w + lane) >> sh)) : 0;
    if (nke) {
      if (p.rope && tid < 32) cs[tid] = rope_cs(seq, invf);
      __syncthreads();
      nk_build();
    }
    const int c = lane & 3;
    #pragma unroll
    for (int jj = 0; jj < 4; ++jj) {
      const int kl = 8 * jj + (lane >> 2), key = 32 * w + kl, pos = c0 + key;
      const int ee = __shfl_sync(0xffffffffu, e, kl);
      if (key < len) {
        const size_t row = sh ? (((size_t)ee << sh) + (size_t)(pos & ((1 << sh) - 1))) : (size_t)ee;
        const size_t go = row * (size_t)(p.Hkv * 64) + (size_t)h * 64 + 16 * c;
        cp_async16(KT + key * 128 + (((4 * h + c) ^ (key & 7)) << 4), p.k_cache + go, 16);
        cp_async16(V8 + key * 64 + 16 * c, p.v_cache + go, 16);
      }
    }
    cp_commit();
  }
  if (p.rope && !nke && tid < 32) cs[tid] = rope_cs(seq, invf);
  if (p.pdl) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    load_qkv();
  }
  __syncthreads();
  uint32_t fq[4] = {0u, 0u, 0u, 0u};
  if (w == 0) {
    float x[16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&qv[i].x);
      const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&qv[i].y);
      x[4 * i] = __low2float(a); x[4 * i + 1] = __high2float(a); x[4 * i + 2] = __low2float(b); x[4 * i + 3] = __high2float(b);
    }
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      s0 = fmaf(x[4 * k], x[4 * k], s0); s1 = fmaf(x[4 * k + 1], x[4 * k + 1], s1);
      s2 = fmaf(x[4 * k + 2], x[4 * k + 2], s2); s3 = fmaf(x[4 * k + 3], x[4 * k + 3], s3);
    }
    float ss = (s0 + s1) + (s2 + s3);
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    const float rn = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
    #pragma unroll
    for (int k = 0; k < 16; ++k) x[k] *= rn;
    if (p.rope) {
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int pp = 0; pp < 2; ++pp) {
          const float2 cc = cs[8 * i + 2 * q + pp];
          const float x0 = x[4 * i + 2 * pp], x1 = x[4 * i + 2 * pp + 1];
          x[4 * i + 2 * pp] = x0 * cc.x - x1 * cc.y;
          x[4 * i + 2 * pp + 1] = x0 * cc.y + x1 * cc.x;
        }
      }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) fq[i] = pack4(x[4 * i], x[4 * i + 1], x[4 * i + 2], x[4 * i + 3]);
  }
  float gs0 = 0.f, gs1 = 0.f;
  if (w == 0 && own) {
    const __nv_bfloat162 gt = *reinterpret_cast<const __nv_bfloat162*>(&gu);
    gs0 = __frcp_rn(1.f + __expf(-__low2float(gt)));
    gs1 = __frcp_rn(1.f + __expf(-__high2float(gt)));
  }
  const float qk_log2 = p.qk_log2 * ks;
  if (nk && !nke) nk_build();
  {
    const uint32_t z = 0u;
    if (tid < 16 && (tid >= 1 || !nk)) {
      #pragma unroll
      for (int c = 0; c < 8; ++c) sts128(V16 + (128 + tid) * 128 + c * 16, z, z, z, z);
    }
  }
  cp_wait_all();
  fence_async();
  __syncthreads();
  float sc[17][4];
  {
    uint64_t kd0, kd1, kd2, kd3;
    desc4(KT + 64 * h, 2, kd0, kd1, kd2, kd3);
    wgmma_fence();
    wgmma_qk136_0(sc, fq[0], 0u, fq[1], 0u, kd0);
    wgmma_qk136(sc, fq[2], 0u, fq[3], 0u, kd1);
    wgmma_commit();
  }
  wgmma_wait<0>();
  fence_regs(sc);
  float m = -INFINITY, l = 0.f;
  uint32_t pa[17];
  #pragma unroll
  for (int nt = 0; nt < 17; ++nt) pa[nt] = 0u;
  {
    const bool vrow = tid < len;
    const uint4* vp = reinterpret_cast<const uint4*>(dsm + OFF_V8 + tid * 64);
    #pragma unroll
    for (int cc = 0; cc < 4; ++cc) {
      uint4 x = vp[cc];
      if (!vrow) x = make_uint4(0u, 0u, 0u, 0u);
      uint32_t ww[8];
      e4m3x4_f16(x.x, ww[0], ww[1]); e4m3x4_f16(x.y, ww[2], ww[3]);
      e4m3x4_f16(x.z, ww[4], ww[5]); e4m3x4_f16(x.w, ww[6], ww[7]);
      sts128(V16 + tid * 128 + (((2 * cc) ^ (tid & 7)) << 4), ww[0], ww[1], ww[2], ww[3]);
      sts128(V16 + tid * 128 + (((2 * cc + 1) ^ (tid & 7)) << 4), ww[4], ww[5], ww[6], ww[7]);
    }
  }
  if (w == 0) {
    const int H = len - 2 * q;
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      #pragma unroll
      for (int e = 0; e < 2; ++e) if (8 * nt + e >= H) sc[nt][e] = -INFINITY;
    }
    const int L0 = seq - (p.window - 1) - c0 - 2 * q;
    #pragma unroll
    for (int e = 0; e < 2; ++e) {
      if (e < L0) sc[0][e] = -INFINITY;
      if (!nk || 2 * q + e > 0) sc[16][e] = -INFINITY;
    }
    float t[17];
    #pragma unroll
    for (int nt = 0; nt < 17; ++nt) t[nt] = fmaxf(sc[nt][0], sc[nt][1]);
    t[0] = fmaxf(t[0], t[16]);
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) t[nt] = fmaxf(t[nt], t[nt + 8]);
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) t[nt] = fmaxf(t[nt], t[nt + 4]);
    t[0] = fmaxf(fmaxf(t[0], t[2]), fmaxf(t[1], t[3]));
    float mx = fmaxf(t[0], __shfl_xor_sync(0xffffffffu, t[0], 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    m = mx * qk_log2;
    const float b = (mx == -INFINITY) ? 0.f : m - 8.f;
    float u[17];
    #pragma unroll
    for (int nt = 0; nt < 17; ++nt) {
      const float p0 = ex2(fmaf(sc[nt][0], qk_log2, -b)), p1 = ex2(fmaf(sc[nt][1], qk_log2, -b));
      u[nt] = p0 + p1;
      pa[nt] = pack_h2(p0, p1);
    }
    u[0] += u[16];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) u[nt] += u[nt + 8];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) u[nt] += u[nt + 4];
    l = (u[0] + u[2]) + (u[1] + u[3]);
    l += __shfl_xor_sync(0xffffffffu, l, 1);
    l += __shfl_xor_sync(0xffffffffu, l, 2);
  }
  fence_async();
  const float linv = l > 0.f ? __fdividef(1.f, l) : 0.f;
  cluster_wait();
  if (w == 0 && q == 0)
    st_async2(mapa_u32(RECV_ML + (uint32_t)(r * 8), (uint32_t)g), m, l, mapa_u32(MLBAR, (uint32_t)g));
  float wv[CS], wden = 0.f;
  auto weights = [&]() {
    const int sl = lane & (CS - 1);
    float mv[CS];
    #pragma unroll
    for (int s2 = 0; s2 < CS; ++s2)
      asm volatile("ld.shared.f32 %0, [%1];" : "=f"(mv[s2]) : "r"(RECV_ML + (uint32_t)(s2 * 8)));
    float ms, ls;
    asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(ms), "=f"(ls) : "r"(RECV_ML + (uint32_t)(sl * 8)));
    if constexpr (CS == 16) {
      #pragma unroll
      for (int k = 0; k < 8; ++k) mv[k] = fmaxf(mv[k], mv[k + 8]);
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) mv[k] = fmaxf(mv[k], mv[k + 4]);
    mv[0] = fmaxf(fmaxf(mv[0], mv[2]), fmaxf(mv[1], mv[3]));
    const float wsl = (ms == -INFINITY) ? 0.f : ls * ex2(ms - mv[0]);
    if (lane < CS) asm volatile("st.shared.f32 [%0], %1;" :: "r"(RECV_W + 4u * lane), "f"(wsl) : "memory");
    __syncwarp();
    float dv[CS];
    #pragma unroll
    for (int k = 0; k < CS / 4; ++k)
      asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];"
                   : "=f"(wv[4 * k]), "=f"(wv[4 * k + 1]), "=f"(wv[4 * k + 2]), "=f"(wv[4 * k + 3]) : "r"(RECV_W + 16u * k) : "memory");
    #pragma unroll
    for (int k = 0; k < CS; ++k) dv[k] = wv[k];
    if constexpr (CS == 16) {
      #pragma unroll
      for (int k = 0; k < 8; ++k) dv[k] += dv[k + 8];
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) dv[k] += dv[k + 4];
    dv[0] = (dv[0] + dv[2]) + (dv[1] + dv[3]);
    wden = dv[0];
  };
  float o[8][4];
  {
    uint64_t vd[9];
    desc4(V16, 128, vd[0], vd[1], vd[2], vd[3]);
    desc4(V16 + 4 * 2048, 128, vd[4], vd[5], vd[6], vd[7]);
    vd[8] = desc1(V16 + 8 * 2048);
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    fence_regs(o);
    wgmma_fence();
    #pragma unroll
    for (int k2 = 0; k2 < 8; ++k2) wgmma_pv(o, pa[2 * k2], 0u, pa[2 * k2 + 1], 0u, vd[k2]);
    wgmma_pv(o, pa[16], 0u, 0u, 0u, vd[8]);
    wgmma_commit();
    wgmma_wait<0>();
    fence_regs(o);
  }
  if (w == 0) {
    const uint32_t ra = mapa_u32(RECV + (uint32_t)(r * 256), (uint32_t)g), rb = mapa_u32(MBAR, (uint32_t)g);
    float ff[16];   // fp32 O / l: lane q's pairs jn = 0..7 (dims 8 jn + 2q, +1) -> bytes 64 q .. 64 q + 63
    #pragma unroll
    for (int k2 = 0; k2 < 8; ++k2) { ff[2 * k2] = o[k2][0] * linv; ff[2 * k2 + 1] = o[k2][1] * linv; }
    #pragma unroll
    for (int u = 0; u < 4; ++u)
      st_async4(ra + 16u * (4u * u + q), __float_as_uint(ff[4 * u]), __float_as_uint(ff[4 * u + 1]), __float_as_uint(ff[4 * u + 2]), __float_as_uint(ff[4 * u + 3]), rb);
  }
  if (own && w == 0) {
    mbar_wait_par0(MLBAR);
    weights();
    mbar_wait_par0(MBAR);
    float2 ov[CS];
    #pragma unroll
    for (int s2 = 0; s2 < CS; ++s2)
      asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(ov[s2].x), "=f"(ov[s2].y) : "r"(RECV + (uint32_t)(s2 * 256 + 8 * lane)));
    float a0 = 0.f, a1 = 0.f, b0 = 0.f, b1 = 0.f;
    #pragma unroll
    for (int s2 = 0; s2 < CS; s2 += 2) {
      const float2 f0 = ov[s2], f1 = ov[s2 + 1];
      a0 = fmaf(wv[s2], f0.x, a0); a1 = fmaf(wv[s2], f0.y, a1);
      b0 = fmaf(wv[s2 + 1], f1.x, b0); b1 = fmaf(wv[s2 + 1], f1.y, b1);
    }
    const float inv = __fdividef(vs, wden);
    a0 = (a0 + b0) * inv; a1 = (a1 + b1) * inv;
    float ss = fmaf(a0, a0, a1 * a1);
    #pragma unroll
    for (int k = 1; k < 32; k <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
    const float rn = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
    const int d0 = bsw_d0(lane, 0);
    __nv_bfloat16* op = p.out + (8 * h + r) * 64 + d0;
    *reinterpret_cast<__nv_bfloat162*>(op) = __floats2bfloat162_rn(a0 * rn * gs0, a1 * rn * gs1);
  }
}
// Launch nclusters clusters of 16 CTAs (non-portable size), optionally with PDL.
static void launch16(const void* fn, int nclusters, bool pdl, const Params& prm) {
  static bool attr[2] = {false, false};
  bool& done = attr[fn == (const void*)slide1_kernel<16>];
  if (!done) {
    cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, SL_SMEM);
    cudaFuncSetAttribute(fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    done = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(nclusters * 16, 1, 1);
  cfg.blockDim = dim3(128, 1, 1);
  cfg.dynamicSmemBytes = SL_SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 16; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = pdl ? 2 : 1;
  void* args[1] = {(void*)&prm};
  C10_CUDA_CHECK(cudaLaunchKernelExC(&cfg, fn, args));
}
static Params make_params(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor page_table,
                          torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
                          torch::Tensor inv_freq, torch::Tensor out, int64_t Hq, int64_t Hkv, int64_t page_size,
                          int64_t window, int64_t rope, double qk_log2, int64_t pdl) {
  Params prm = {};
  prm.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  prm.qkv_stride = (int)qkv.size(-1);
  prm.seq_lens = seq_lens.data_ptr<int>();
  prm.cache_loc = cache_loc.data_ptr<int64_t>();
  prm.page_table = page_table.data_ptr<int>();
  prm.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  prm.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  prm.k_scale = k_scale.data_ptr<float>();
  prm.v_scale = v_scale.data_ptr<float>();
  prm.inv_freq = inv_freq.data_ptr<float>();
  prm.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  prm.Hq = (int)Hq; prm.Hkv = (int)Hkv;
  int sh = 0; while ((1 << sh) < page_size) ++sh;
  prm.page_shift = sh;
  prm.window = (int)window; prm.rope = (int)rope; prm.pdl = (int)pdl;
  prm.qk_log2 = (float)qk_log2;
  return prm;
}
}  // namespace
using namespace okc_dl_attn_b1;
// 16-CTA clusters of slide_kernel that fit on the GPU at once (the q_len 8 launch needs 4).
int64_t max_clusters16() {
  cudaFuncSetAttribute(slide_kernel<16>, cudaFuncAttributeMaxDynamicSharedMemorySize, SL_SMEM);
  cudaFuncSetAttribute(slide_kernel<16>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(16 * 4, 1, 1); cfg.blockDim = dim3(128, 1, 1); cfg.dynamicSmemBytes = SL_SMEM;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 16; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  int n = 0;
  if (cudaOccupancyMaxActiveClusters(&n, slide_kernel<16>, &cfg) != cudaSuccess) { cudaGetLastError(); return 0; }
  return n;
}
// q_len 8 (verify): 4 clusters of 16; q_len 1 (decode): 2 clusters of 16.
void slide_forward(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor page_table,
                   torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
                   torch::Tensor inv_freq, torch::Tensor out, int64_t Hq, int64_t Hkv, int64_t page_size,
                   int64_t window, int64_t rope, double qk_log2, int64_t pdl) {
  const Params prm = make_params(qkv, seq_lens, cache_loc, page_table, k_cache, v_cache, k_scale, v_scale, inv_freq,
                                 out, Hq, Hkv, page_size, window, rope, qk_log2, pdl);
  launch16((const void*)slide_kernel<16>, 4, pdl, prm);
}
void slide1_forward(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor page_table,
                    torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
                    torch::Tensor inv_freq, torch::Tensor out, int64_t Hq, int64_t Hkv, int64_t page_size,
                    int64_t window, int64_t rope, double qk_log2, int64_t pdl) {
  const Params prm = make_params(qkv, seq_lens, cache_loc, page_table, k_cache, v_cache, k_scale, v_scale, inv_freq,
                                 out, Hq, Hkv, page_size, window, rope, qk_log2, pdl);
  launch16((const void*)slide1_kernel<16>, 2, pdl, prm);
}
"""

_B1_CPP_SRC = r"""
#include <torch/extension.h>
int64_t max_clusters16();
void slide_forward(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor page_table,
                   torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
                   torch::Tensor inv_freq, torch::Tensor out, int64_t Hq, int64_t Hkv, int64_t page_size,
                   int64_t window, int64_t rope, double qk_log2, int64_t pdl);
void slide1_forward(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor page_table,
                    torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
                    torch::Tensor inv_freq, torch::Tensor out, int64_t Hq, int64_t Hkv, int64_t page_size,
                    int64_t window, int64_t rope, double qk_log2, int64_t pdl);
"""

# q_len 8, sliding window, batch >= 2: one cluster of KC CTAs per (request, KV pair), DSMEM merge.
_S6_CUDA_SRC = r"""

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>
#include <stdint.h>
#include <stddef.h>
#include <type_traits>
namespace okc_dl_attn_s6 {
#define MAXB 256
#define RMS_EPS 1e-5f
struct Params {
  const int* seq_lens;
  const __nv_bfloat16* qkv;
  int qkv_stride, KC;
  int window, rope;
  int Hq, Hkv;
  int pdl, page_shift;
  const int* page_table;
  uint8_t* k_cache; uint8_t* v_cache;
  const float* inv_freq;
  const int64_t* cache_loc;
  const float* k_scale; const float* v_scale;
  int pt_stride, row_bytes;
  __nv_bfloat16* out;
  int B, HP, G, xph;
  float qk_log2;
  long long* trace;
  float* part_o; float2* part_ml; int* cnt;
};
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void e4m3x4_f16(uint32_t x, uint32_t& lo, uint32_t& hi) {
  asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.rn.f16x2.e4m3x2 %0, l;\n cvt.rn.f16x2.e4m3x2 %1, h;\n}\n"
      : "=r"(lo), "=r"(hi) : "r"(x));
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ uint16_t f2_fp8(float lo, float hi) {
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ uint32_t pack4(float x0, float x1, float x2, float x3) {
  return (uint32_t)f2_fp8(x0, x1) | ((uint32_t)f2_fp8(x2, x3) << 16);
}
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ void wgmma_qk128ss(float (&d)[16][4], uint64_t da, uint64_t db) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1;\n}\n"
    : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]), "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]), "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3]), "+f"(d[10][0]), "+f"(d[10][1]), "+f"(d[10][2]), "+f"(d[10][3]), "+f"(d[11][0]), "+f"(d[11][1]), "+f"(d[11][2]), "+f"(d[11][3]), "+f"(d[12][0]), "+f"(d[12][1]), "+f"(d[12][2]), "+f"(d[12][3]), "+f"(d[13][0]), "+f"(d[13][1]), "+f"(d[13][2]), "+f"(d[13][3]), "+f"(d[14][0]), "+f"(d[14][1]), "+f"(d[14][2]), "+f"(d[14][3]), "+f"(d[15][0]), "+f"(d[15][1]), "+f"(d[15][2]), "+f"(d[15][3])
    : "l"(da), "l"(db));
}
__device__ __forceinline__ void wgmma_qk128ss_z(float (&d)[16][4], uint64_t da, uint64_t db) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 0, 0;\n wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1;\n}\n"
    : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]), "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]), "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3]), "+f"(d[10][0]), "+f"(d[10][1]), "+f"(d[10][2]), "+f"(d[10][3]), "+f"(d[11][0]), "+f"(d[11][1]), "+f"(d[11][2]), "+f"(d[11][3]), "+f"(d[12][0]), "+f"(d[12][1]), "+f"(d[12][2]), "+f"(d[12][3]), "+f"(d[13][0]), "+f"(d[13][1]), "+f"(d[13][2]), "+f"(d[13][3]), "+f"(d[14][0]), "+f"(d[14][1]), "+f"(d[14][2]), "+f"(d[14][3]), "+f"(d[15][0]), "+f"(d[15][1]), "+f"(d[15][2]), "+f"(d[15][3])
    : "l"(da), "l"(db));
}
__device__ __forceinline__ void wgmma_qk16ss(float (&d)[2][4], uint64_t da, uint64_t db) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1;\n}\n"
    : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3])
    : "l"(da), "l"(db));
}
__device__ __forceinline__ void wgmma_qk16ss_0(float (&d)[2][4], uint64_t da, uint64_t db) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 0, 0;\n wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1;\n}\n"
    : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3])
    : "l"(da), "l"(db));
}
__device__ __forceinline__ void fence_regs(float (&d)[2][4]) {
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+f"(d[i][j]) :: "memory");
  }
}
__device__ __forceinline__ void wgmma_pv72(float (&d)[9][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n wgmma.mma_async.sync.aligned.m64n72k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, p, 1, 1, 1;\n}\n"
    : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]), "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int K> __device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(K) : "memory"); }
__device__ __forceinline__ void fence_regs(float (&d)[8][4]) {
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+f"(d[i][j]) :: "memory");
  }
}
__device__ __forceinline__ void fence_regs(float (&d)[9][4]) {
  #pragma unroll
  for (int i = 0; i < 9; ++i) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+f"(d[i][j]) :: "memory");
  }
}
__device__ __forceinline__ void fence_regs(float (&d)[16][4]) {
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+f"(d[i][j]) :: "memory");
  }
}
__device__ __forceinline__ void fence_regs(uint32_t (&a)[8][4]) {
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+r"(a[i][j]) :: "memory");
  }
}
__device__ __forceinline__ void fence_regs(uint32_t (&a)[4][4]) {
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+r"(a[i][j]) :: "memory");
  }
}
__device__ __forceinline__ void fence_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void desc2(uint32_t saddr, uint32_t step, uint64_t& d0, uint64_t& d1) {
  const uint32_t lo = ((saddr & 0x3FFFFu) >> 4) | 0x10000u;
  const uint64_t hi = (uint64_t)0x40000040u << 32;
  d0 = hi | lo; d1 = hi | (lo + step);
}
__device__ __forceinline__ void desc4v(uint32_t vaddr, uint32_t ones, uint64_t& d0, uint64_t& d1, uint64_t& d2, uint64_t& d3) {
  const uint32_t lo = ((vaddr & 0x3FFFFu) >> 4) | (((ones - vaddr) >> 4) << 16);
  const uint32_t step = 128u - (128u << 16);
  const uint64_t hi = (uint64_t)0x40000040u << 32;
  d0 = hi | lo; d1 = hi | (lo + step); d2 = hi | (lo + 2 * step); d3 = hi | (lo + 3 * step);
}
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 r;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a));
  return r;
}
__device__ __forceinline__ void sts128(uint32_t a, uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
  asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(a), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}
__device__ __forceinline__ float2 rope_cs(int pos, float invf) {
  const float x = (float)pos * invf;
  const double xd = (double)x;
  const double k = rint(xd * 0.15915494309189535);
  const double r = fma(-k, 6.283185307179586, xd);
  float s, c;
  __sincosf((float)r, &s, &c);
  return make_float2(c, s);
}
#define VT 128
#define VD 4
#define NVB 2
#define NLDW 4
#define NLD (NLDW * 32)
#define VTHR (NLD + 256)
#define RV 128
#define VSTAGE (VT * 256)
#define PD 4
#define VDC 3
#define RCVS 133
#define VT8 9216
#define LAZY8 0.75f
#define LAZY 6.f
#define XPH 384
struct VHdr {
  int t0, t1, xph;
  int pref[MAXB + 1];
  int lo[MAXB];
  int seq[MAXB];
  __align__(8) uint64_t rcv;
  __align__(8) uint64_t full[VD];
  __align__(8) uint64_t fullk[VD];
  __align__(8) uint64_t kfree[VD];
  __align__(8) uint64_t vready[NVB];
  __align__(8) uint64_t vfree[NVB];
};
struct VCo {
  __align__(16) float2 cs[8 * 32];
};
#define VHDR_BYTES ((int)((sizeof(VHdr) + 127) & ~127))
#define VCO_BYTES ((int)((sizeof(VCo) + 127) & ~127))
__device__ __forceinline__ void mb_init(uint32_t a, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(n) : "memory"); }
__device__ __forceinline__ void mb_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory"); }
__device__ __forceinline__ bool mb_test(uint32_t a, int ph) {
  uint32_t r;
  asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(r) : "r"(a), "r"(ph) : "memory");
  return r != 0;
}
__device__ __forceinline__ void mb_wait(uint32_t a, int ph) {
  asm volatile("{\n .reg .pred p;\n W%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W%=;\n}\n"
               :: "r"(a), "r"(ph) : "memory");
}
__device__ __forceinline__ const uint8_t* madw16(uint32_t i, const uint8_t* base) {
  const uint8_t* r; asm("mad.wide.u32 %0, %1, 16, %2;" : "=l"(r) : "r"(i), "l"(base)); return r;
}
__device__ __forceinline__ void cp_arrive(uint32_t a) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(a) : "memory"); }
__device__ __forceinline__ void nbar(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void nbar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void q_row32u(const Params& p, const uint4 (&u)[4], int j, int h, const float2* cs, uint32_t qt,
                                         int r, int hk) {
  float x[32];
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const __nv_bfloat162* v = reinterpret_cast<const __nv_bfloat162*>(&u[i]);
    #pragma unroll
    for (int k = 0; k < 4; ++k) { x[8 * i + 2 * k] = __low2float(v[k]); x[8 * i + 2 * k + 1] = __high2float(v[k]); }
  }
  float ss = 0.f;
  #pragma unroll
  for (int k = 0; k < 32; ++k) ss += x[k] * x[k];
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  const float rr = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
  #pragma unroll
  for (int k = 0; k < 32; ++k) x[k] *= rr;
  if (p.rope) {
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
      const float2 c = cs[j * 32 + 16 * h + k];
      const float x0 = x[2 * k], x1 = x[2 * k + 1];
      x[2 * k] = x0 * c.x - x1 * c.y;
      x[2 * k + 1] = x0 * c.y + x1 * c.x;
    }
  }
  #pragma unroll
  for (int c = 0; c < 2; ++c) {
    const uint32_t a = qt + r * 128 + (((4 * hk + 2 * h + c) ^ (r & 7)) << 4);
    sts128(a, pack4(x[16 * c], x[16 * c + 1], x[16 * c + 2], x[16 * c + 3]),
           pack4(x[16 * c + 4], x[16 * c + 5], x[16 * c + 6], x[16 * c + 7]),
           pack4(x[16 * c + 8], x[16 * c + 9], x[16 * c + 10], x[16 * c + 11]),
           pack4(x[16 * c + 12], x[16 * c + 13], x[16 * c + 14], x[16 * c + 15]));
  }
}
__device__ __forceinline__ void wgmma_pv72e(float (&d)[9][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
    : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]), "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void ldsm4t(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a) : "memory");
}
__device__ __forceinline__ void stsm4(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t r; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r;
}
template <int NT, bool F8P = false>
__device__ __forceinline__ void softmax_rows(float (&s)[NT][4], float qk_log2, float (&m)[2], float (&o)[9][4],
                                             int ho_id = -1, float* la = nullptr) {
  float t0[NT], t1[NT];
  #pragma unroll
  for (int n = 0; n < NT; ++n) { t0[n] = fmaxf(s[n][0], s[n][1]); t1[n] = fmaxf(s[n][2], s[n][3]); }
#define TSTEP(W, OP) { _Pragma("unroll") for (int n = 0; n < (W); ++n) { t0[n] = OP(t0[n], t0[n + (W)]); t1[n] = OP(t1[n], t1[n + (W)]); } }
  if constexpr (NT >= 16) TSTEP(8, fmaxf)
  if constexpr (NT >= 8) TSTEP(4, fmaxf)
  if constexpr (NT >= 4) TSTEP(2, fmaxf)
  if constexpr (NT >= 2) TSTEP(1, fmaxf)
  float mx0 = t0[0], mx1 = t1[0];
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
  const float mn0 = fmaxf(m[0], mx0 * qk_log2), mn1 = fmaxf(m[1], mx1 * qk_log2);
  constexpr float LZ = F8P ? (LAZY8) : (LAZY);
  if (__any_sync(0xffffffffu, (mn0 > m[0] + LZ) | (mn1 > m[1] + LZ))) {
    const float a0 = (m[0] == -INFINITY) ? 0.f : ex2(m[0] - mn0);
    const float a1 = (m[1] == -INFINITY) ? 0.f : ex2(m[1] - mn1);
    #pragma unroll
    for (int i = 0; i < 9; ++i) { o[i][0] *= a0; o[i][1] *= a0; o[i][2] *= a1; o[i][3] *= a1; }
    if (la) { la[0] *= a0; la[1] *= a1; }
    m[0] = mn0; m[1] = mn1;
  }
  float b0 = (m[0] == -INFINITY) ? 0.f : m[0] - 8.f;
  float b1 = (m[1] == -INFINITY) ? 0.f : m[1] - 8.f;
  #pragma unroll
  for (int n = 0; n < NT; ++n) {
    s[n][0] = ex2(fmaf(s[n][0], qk_log2, -b0));
    s[n][1] = ex2(fmaf(s[n][1], qk_log2, -b0));
    s[n][2] = ex2(fmaf(s[n][2], qk_log2, -b1));
    s[n][3] = ex2(fmaf(s[n][3], qk_log2, -b1));
  }
#undef TSTEP
}
template <int KMAX>
__device__ __forceinline__ void cl_combine(const Params& p, int hp, int b, int part, int KC, int cw8, int nw, int lane,
                                           uint32_t recvo, uint32_t recvml, uint32_t rcvbar, float vsc,
                                           const uint32_t (&g0)[4], bool pre) {
  const int RPM = (RV + KC - 1) / KC;
  const int rb = part * RV / KC, nrow = (part + 1) * RV / KC - rb;
  const int l8 = lane & 7, q8 = l8 >> 1, h8 = l8 & 1;
  #pragma unroll 1
  for (int ri0 = 4 * cw8; ri0 < nrow; ri0 += 4 * nw) {
    const int ri = ri0 + (lane >> 3);
    const bool ok = ri < nrow;
    const int r = rb + (ok ? ri : 0);
    const int j = r >> 4, qh = 16 * hp + (r & 15);
    const size_t trow = (size_t)b * 8 + j;
    float sg[8];
    {
      const __nv_bfloat16* gp = p.qkv + trow * p.qkv_stride + (p.Hq + 2 * p.Hkv) * 64 + qh * 64 + 2 * q8;
      uint32_t gw[4];
      if (pre && ri0 == 4 * cw8) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) gw[u] = g0[u];
      } else {
        #pragma unroll
        for (int u = 0; u < 4; ++u) gw[u] = __ldcg(reinterpret_cast<const unsigned int*>(gp + 8 * (4 * h8 + u)));
      }
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const __nv_bfloat162 gt = *reinterpret_cast<const __nv_bfloat162*>(&gw[u]);
        sg[2 * u] = __fdividef(1.f, 1.f + __expf(-__low2float(gt)));
        sg[2 * u + 1] = __fdividef(1.f, 1.f + __expf(-__high2float(gt)));
      }
    }
    mb_wait(rcvbar, 0);
    float mk[KMAX], lk[KMAX];
    uint4 ov[KMAX], ow[KMAX];   // fp32: 8 words per source
    #pragma unroll
    for (int k = 0; k < KMAX; ++k) {
      mk[k] = -INFINITY; lk[k] = 0.f; ov[k] = make_uint4(0u, 0u, 0u, 0u); ow[k] = ov[k];
      if (k < KC) {
        const uint32_t so = (uint32_t)(k * RPM + ri);
        asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(mk[k]), "=f"(lk[k]) : "r"(recvml + so * 8u));
        {   // bank swizzle: chunk c = 4 q8 + 2 h8 (+1): position (4 (c & 3) + (c >> 2) + 4 (so & 3)) & 15
          const uint32_t c0 = 4 * q8 + 2 * h8, rot = 4u * (so & 3u);
          ov[k] = lds128(recvo + so * 256u + 16u * ((4u * (c0 & 3u) + (c0 >> 2) + rot) & 15u));
          ow[k] = lds128(recvo + so * 256u + 16u * ((4u * ((c0 + 1) & 3u) + ((c0 + 1) >> 2) + rot) & 15u));
        }
      }
    }
    float M = mk[0];
    #pragma unroll
    for (int k = 1; k < KMAX; ++k) M = fmaxf(M, mk[k]);
    float a[8], den = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) a[i] = 0.f;
    #pragma unroll
    for (int k = 0; k < KMAX; ++k) {
      const float w = (mk[k] == -INFINITY) ? 0.f : lk[k] * ex2(mk[k] - M);
      den += w;
      const uint32_t wv[8] = {ov[k].x, ov[k].y, ov[k].z, ov[k].w, ow[k].x, ow[k].y, ow[k].z, ow[k].w};
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const float2 f = make_float2(__uint_as_float(wv[2 * u]), __uint_as_float(wv[2 * u + 1]));
        a[2 * u] = fmaf(w, f.x, a[2 * u]); a[2 * u + 1] = fmaf(w, f.y, a[2 * u + 1]);
      }
    }
    const float inv = __fdividef(vsc, den);
    float ss = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { a[i] *= inv; ss = fmaf(a[i], a[i], ss); }
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float rn = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
    if (ok) {
      __nv_bfloat16* op = p.out + trow * (p.Hq * 64) + qh * 64 + 2 * q8;
      #pragma unroll
      for (int u = 0; u < 4; ++u)
        *reinterpret_cast<__nv_bfloat162*>(op + 8 * (4 * h8 + u)) =
            __floats2bfloat162_rn(a[2 * u] * rn * sg[2 * u], a[2 * u + 1] * rn * sg[2 * u + 1]);
    }
  }
}
struct Seg { int seq, lo, pos_s, pos_e, ntile; };
__device__ __forceinline__ Seg seg_of(const VHdr& hd, int b, int t0, int t1) {
  Seg s;
  s.seq = hd.seq[b]; s.lo = hd.lo[b];
  s.pos_s = max(0, max(t0, hd.pref[b]) - hd.pref[b] - hd.xph) + s.lo;
  s.pos_e = max(0, min(t1, hd.pref[b + 1]) - hd.pref[b] - hd.xph) + s.lo;
  s.ntile = (max(0, min(s.pos_e, s.seq) - s.pos_s) + VT - 1) / VT;
  return s;
}
// q_len 8, sliding window, batch >= 2: one cluster of KC CTAs per (request, KV pair). 4 loader warps stream K / V
// (cp.async, FP8 V widened for the PV wgmma) and 2 consumer warpgroups run QK^T / PV on wgmma; partials merge through
// DSMEM. MODE 4: clusters of up to 4 CTAs, MODE 0: 5 to 8.
template <int MODE>
__global__ void __launch_bounds__(VTHR, 1) vkernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) uint8_t dsm[];
  VHdr& hd = *reinterpret_cast<VHdr*>(dsm);
  const uint32_t hdb = smem_u32(&hd);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint32_t d0 = smem_u32(dsm);
  constexpr int VDK = (MODE == 0 || MODE == 4) ? VDC : VD;
  const uint32_t qt = (d0 + VHDR_BYTES + 2 * VCO_BYTES + 1023) & ~1023u;
  const uint32_t st0 = qt + 64 * 128;
  const uint32_t v16b = st0 + VDK * VSTAGE;
  constexpr bool F8 = true;
  const uint32_t knew = v16b + (F8 ? NVB * 2 * VT8 : NVB * 2 * VT * 128);
  const uint32_t ones = knew + 3 * 2048;
  const uint32_t recvo = ones + 2048, recvml = recvo + RCVS * 256;
  const int c = blockIdx.x, hp = blockIdx.y, B = p.B, U = p.G;
  const int sh = p.page_shift;
  const int KC = (MODE == 0 || MODE == 4) ? max(p.KC, 1) : 0;
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (KC) {
    if (warp == 0 && lane == 0) {
      const int b = blockIdx.x / KC, part = blockIdx.x % KC;
      const int seq = p.seq_lens[b];
      const int lo = p.window ? max(0, seq - (p.window - 1)) : 0;
      const int n = seq + 8 - lo, nm = seq - lo, T = (nm + VT - 1) / VT;
      hd.lo[b] = lo; hd.seq[b] = seq; hd.pref[b] = 0; hd.pref[b + 1] = n; hd.xph = 0;
      const int q0 = T / KC, r0 = T % KC;
      hd.t0 = min(nm, (part * q0 + min(part, r0)) * VT);
      hd.t1 = (part == KC - 1) ? n : min(nm, ((part + 1) * q0 + min(part + 1, r0)) * VT);
      for (int s = 0; s < VDK; ++s) { mb_init((hdb + (uint32_t)offsetof(VHdr, full) + 8u * (uint32_t)(s)), NLD); mb_init((hdb + (uint32_t)offsetof(VHdr, fullk) + 8u * (uint32_t)(s)), NLD); mb_init((hdb + (uint32_t)offsetof(VHdr, kfree) + 8u * (uint32_t)(s)), 8); }
      for (int s = 0; s < NVB; ++s) { mb_init((hdb + (uint32_t)offsetof(VHdr, vready) + 8u * (uint32_t)(s)), NLD); mb_init((hdb + (uint32_t)offsetof(VHdr, vfree) + 8u * (uint32_t)(s)), 8); }
      mb_init((hdb + (uint32_t)offsetof(VHdr, rcv)), 1 + 8);   // + 8 consumer warps' local-row arrivals
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      {
        const int rows = (part + 1) * RV / KC - part * RV / KC;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(hdb + (uint32_t)offsetof(VHdr, rcv)),
                     "r"((KC - 1) * rows * 264) : "memory");
      }
    }
  } else if (warp == 0) {
    const int xph = (MODE == 2) ? p.xph : 0;
    if (lane == 0) hd.xph = xph;
    int run = 0;
    for (int b0 = 0; b0 < B; b0 += 32) {
      const int b = b0 + lane;
      int n = 0;
      if (b < B) {
        const int seq = p.seq_lens[b];
        const int lo = p.window ? max(0, seq - (p.window - 1)) : 0;
        n = seq + 8 - lo + xph;
        hd.lo[b] = lo; hd.seq[b] = seq;
      }
      int x = n;
      #pragma unroll
      for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
      if (b < B) hd.pref[b + 1] = run + x;
      run += __shfl_sync(0xffffffffu, x, 31);
    }
    if (lane == 0) {
      hd.pref[0] = 0;
      for (int s = 0; s < VDK; ++s) { mb_init((hdb + (uint32_t)offsetof(VHdr, full) + 8u * (uint32_t)(s)), NLD); mb_init((hdb + (uint32_t)offsetof(VHdr, fullk) + 8u * (uint32_t)(s)), NLD); mb_init((hdb + (uint32_t)offsetof(VHdr, kfree) + 8u * (uint32_t)(s)), 8); }
      for (int s = 0; s < NVB; ++s) { mb_init((hdb + (uint32_t)offsetof(VHdr, vready) + 8u * (uint32_t)(s)), NLD); mb_init((hdb + (uint32_t)offsetof(VHdr, vfree) + 8u * (uint32_t)(s)), 8); }
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
  }
  int ls_ptr[PD];
  Seg ls_sg;
  if (KC && warp < NLDW) {
    const int b = blockIdx.x / KC, part = blockIdx.x % KC;
    const int seq = p.seq_lens[b];
    const int lo = p.window ? max(0, seq - (p.window - 1)) : 0;
    const int n = seq + 8 - lo, nm = seq - lo, T = (nm + VT - 1) / VT;
    const int q0 = T / KC, r0 = T % KC;
    const int lt0 = min(nm, (part * q0 + min(part, r0)) * VT);
    const int lt1 = (part == KC - 1) ? n : min(nm, ((part + 1) * q0 + min(part + 1, r0)) * VT);
    ls_sg.seq = seq; ls_sg.lo = lo;
    ls_sg.pos_s = lt0 + lo; ls_sg.pos_e = min(lt1, n) + lo;
    ls_sg.ntile = (max(0, min(ls_sg.pos_e, seq) - ls_sg.pos_s) + VT - 1) / VT;
    const int* ptb = p.page_table + (size_t)b * p.pt_stride;
    #pragma unroll
    for (int d = 0; d < PD; ++d) {
      const int pos = ls_sg.pos_s + d * VT + 32 * warp + lane;
      ls_ptr[d] = pos < ls_sg.pos_e ? __ldg(ptb + (pos >> sh)) : 0;
    }
  }
  float e_ks = 1.f, e_vs = 1.f, e_invf = 0.f;
  int64_t e_crow = 0;
  if (warp >= NLDW) {
    const int c_wt0 = (tid - NLD) & 127;
    e_ks = *p.k_scale; e_vs = *p.v_scale;
    if (p.rope) e_invf = __ldg(p.inv_freq + (c_wt0 & 31));
    if (KC && (int)(blockIdx.x % KC) == KC - 1) e_crow = p.cache_loc[(blockIdx.x / KC) * 8 + (c_wt0 >> 4)];
  }
  __syncthreads();
  if (KC) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  const int N = KC ? 0 : hd.pref[B];
  const bool dense = N >= U;
  const int t0 = KC ? hd.t0 : (int)((long long)c * N / U), t1 = KC ? hd.t1 : (int)((long long)(c + 1) * N / U);
  int bfirst = KC ? (int)(blockIdx.x / KC) : 0;
  if (!KC && t0 < t1) { while (hd.pref[bfirst + 1] <= t0) ++bfirst; }
  if (warp < NLDW) {
    const uint8_t* kb16 = p.k_cache + (lane & 7) * 16;
    const uint8_t* vb16 = p.v_cache + (lane & 7) * 16;
    const uint32_t rb16 = (uint32_t)p.row_bytes >> 4, hp8 = (uint32_t)hp * 8u;
    const long long dkv = (long long)(p.v_cache - p.k_cache);
    constexpr int GPW = (VT / NLDW) / 16;
    const int tmi = lane >> 3, trr = lane & 7, tcd = lane >> 2;
    uint32_t tsrc[GPW], tgx[GPW];
    const uint32_t tsw = (uint32_t)(((tmi >> 1) ^ trr) << 4);
    const int nrow = 16 * (tmi >> 1) + 2 * trr + (((trr >> 2) ^ tmi) & 1);
    const uint32_t tdst = (uint32_t)(nrow * 128), tn7 = (uint32_t)(nrow & 7) << 4;
    #pragma unroll
    for (int gg = 0; gg < GPW; ++gg) {
      const int g = GPW * warp + gg;
      tsrc[gg] = (uint32_t)((16 * g + 8 * (tmi & 1) + trr) * 128);
      tgx[gg] = ((uint32_t)g << 4) ^ tn7;
    }
    const uint32_t selA = tcd < 4 ? 0x6420u : 0x7531u, selB = tcd < 4 ? 0x7531u : 0x6420u;
    (void)tsrc; (void)tgx; (void)selA; (void)selB; (void)tdst;
    if (t0 < t1) {
      int tg = 0;
      auto convert = [&](int t) {
          const int s = t % (unsigned)VDK, vb = t % (unsigned)NVB;
          mb_wait((hdb + (uint32_t)offsetof(VHdr, full) + 8u * (uint32_t)(s)), (t / (unsigned)VDK) & 1);
          if (t >= NVB) mb_wait((hdb + (uint32_t)offsetof(VHdr, vfree) + 8u * (uint32_t)(vb)), ((t / (unsigned)NVB) + 1) & 1);
          const uint32_t vst = st0 + s * VSTAGE + VT * 128, vdst = v16b + vb * (2 * VT * 128);
          if constexpr (F8) {
            const uint32_t vtb = v16b + vb * (2 * VT8) + tdst;
            #pragma unroll
            for (int gg = 0; gg < GPW; ++gg) {
              #pragma unroll
              for (int cp = 0; cp < 4; ++cp) {
                uint32_t r0, r1, r2, r3;
                ldsm4t(vst + tsrc[gg] + (((uint32_t)(2 * cp) << 4) ^ tsw), r0, r1, r2, r3);
                const uint32_t w0 = prmt(r0, r1, selA), w1 = prmt(r0, r1, selB);
                const uint32_t w2 = prmt(r2, r3, selA), w3 = prmt(r2, r3, selB);
                stsm4((vtb + (uint32_t)((cp >> 1) * VT8 + (cp & 1) * 32 * 128)) | tgx[gg], w0, w1, w2, w3);
              }
            }
            (void)vdst;
          } else {
          const int tau = tid;
          #pragma unroll
          for (int ch = 0; ch < 8; ++ch) {
            const uint4 x = lds128(vst + tau * 128 + ((ch ^ (tau & 7)) << 4));
            uint32_t w[8];
            e4m3x4_f16(x.x, w[0], w[1]); e4m3x4_f16(x.y, w[2], w[3]);
            e4m3x4_f16(x.z, w[4], w[5]); e4m3x4_f16(x.w, w[6], w[7]);
            const int hh = ch >> 2, i = ch & 3;
            const uint32_t d = vdst + hh * (VT * 128) + tau * 128;
            sts128(d + (((2 * i) ^ (tau & 7)) << 4), w[0], w[1], w[2], w[3]);
            sts128(d + (((2 * i + 1) ^ (tau & 7)) << 4), w[4], w[5], w[6], w[7]);
          }
          }
          fence_async();
          mb_arrive((hdb + (uint32_t)offsetof(VHdr, vready) + 8u * (uint32_t)(vb)));
        };
      constexpr int LA = VDK - 1;
      for (int b = bfirst; b < B && hd.pref[b] + hd.xph < t1; ++b) {
        const Seg sg = KC ? ls_sg : seg_of(hd, b, t0, t1);
        const int* ptb = p.page_table + (size_t)b * p.pt_stride;
        auto ld_pt = [&](int it) -> int {
          const int pos = sg.pos_s + it * VT + 32 * warp + lane;
          return pos < sg.pos_e ? __ldg(ptb + (pos >> sh)) : 0;
        };
        auto issue = [&](int it, int e_pt) {
          const int t = tg + it, s = t % (unsigned)VDK;
          if (t >= VDK) mb_wait((hdb + (uint32_t)offsetof(VHdr, kfree) + 8u * (uint32_t)(s)), ((t / (unsigned)VDK) + 1) & 1);
          const uint32_t kst = st0 + s * VSTAGE, vst = kst + VT * 128;
          const int tp = sg.pos_s + it * VT;
          const int pl = tp + 32 * warp + lane;
          const uint32_t o16 = (uint32_t)((e_pt << sh) + (pl & ((1 << sh) - 1))) * rb16 + hp8;
          const int lim = min(sg.pos_e, sg.seq) - (tp + 32 * warp + (lane >> 3));
          #pragma unroll
          for (int u = 0; u < 8; ++u) {
            const int r = 32 * warp + 4 * u + (lane >> 3), ch = lane & 7;
            const uint32_t e16 = __shfl_sync(0xffffffffu, o16, 4 * u + (lane >> 3));
            const int nb = (4 * u < lim) ? 16 : 0;
            const uint32_t off = r * 128 + ((ch ^ (r & 7)) << 4);
            cp_async16(kst + off, madw16(e16, kb16), nb);
          }
          cp_arrive(__shfl_sync(0xffffffffu, hdb + (uint32_t)offsetof(VHdr, fullk) + 8u * (uint32_t)(s), 0));
          #pragma unroll
          for (int u = 0; u < 8; ++u) {
            const int r = 32 * warp + 4 * u + (lane >> 3), ch = lane & 7;
            const uint32_t e16 = __shfl_sync(0xffffffffu, o16, 4 * u + (lane >> 3));
            const int nb = (4 * u < lim) ? 16 : 0;
            const uint32_t off = r * 128 + ((ch ^ (r & 7)) << 4);
            const uint8_t* ka = madw16(e16, kb16);
            const uint8_t* va; asm("add.s64 %0, %1, %2;" : "=l"(va) : "l"(ka), "l"(dkv));
            cp_async16(vst + off, va, nb);
          }
          cp_arrive(__shfl_sync(0xffffffffu, hdb + (uint32_t)offsetof(VHdr, full) + 8u * (uint32_t)(s), 0));
        };
        int ptr[PD];
        #pragma unroll
        for (int d = 0; d < PD; ++d) ptr[d] = KC ? ls_ptr[d] : ld_pt(d);
        #pragma unroll 1
        for (int i = 0; i < sg.ntile; ++i) {
          issue(i, ptr[0]);
          #pragma unroll
          for (int d = 0; d < PD - 1; ++d) ptr[d] = ptr[d + 1];
          ptr[PD - 1] = ld_pt(i + PD);
          if (tg + i >= LA) convert(tg + i - LA);
        }
        tg += sg.ntile;
      }
      for (int g = max(tg - LA, 0); g < tg; ++g) convert(g);
    }
    asm volatile("cp.async.wait_all;\n" ::: "memory");
    if (KC) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (MODE == 4) {
      asm volatile("griddepcontrol.wait;" ::: "memory");
      const uint32_t gz[4] = {0u, 0u, 0u, 0u};
      cl_combine<4>(p, hp, blockIdx.x / KC, blockIdx.x % KC, KC, 8 + warp, 12, lane, recvo, recvml,
                    hdb + (uint32_t)offsetof(VHdr, rcv), *p.v_scale, gz, false);
    }
    return;
  }
  const int c_ct = tid - NLD, c_hk = c_ct >> 7, c_wt = c_ct & 127;
  const int c_b = blockIdx.x / KC, c_part = blockIdx.x % KC;
  const bool c_last = (c_part == KC - 1);
  uint4 e_q[4];
  uint2 e_kk = make_uint2(0u, 0u), e_vv = make_uint2(0u, 0u);
  uint32_t e_g[4] = {0u, 0u, 0u, 0u};
  auto ld_qkv = [&]() {
    {
      const int r = c_wt >> 1, jq = 2 * (r >> 4) + ((r >> 3) & 1);
      const __nv_bfloat16* src = p.qkv + (size_t)(c_b * 8 + jq) * p.qkv_stride + (16 * hp + 8 * c_hk + (r & 7)) * 64 +
                                 32 * (c_wt & 1);
      #pragma unroll
      for (int i = 0; i < 4; ++i) e_q[i] = __ldcg(reinterpret_cast<const uint4*>(src + 8 * i));
    }
    if (c_last) {
      const __nv_bfloat16* base = p.qkv + (size_t)(c_b * 8 + (c_wt >> 4)) * p.qkv_stride;
      const int kvh = 2 * hp + c_hk, d4 = 4 * (c_wt & 15);
      e_kk = __ldcg(reinterpret_cast<const uint2*>(base + (p.Hq + kvh) * 64 + d4));
      e_vv = __ldcg(reinterpret_cast<const uint2*>(base + (p.Hq + p.Hkv + kvh) * 64 + d4));
    }
  };
  if (!p.pdl) ld_qkv();
  const int ct = tid - NLD;
  const int hk = __shfl_sync(0xffffffffu, ct >> 7, 0), wt = ct & 127, cw = __shfl_sync(0xffffffffu, wt >> 5, 0);
  sts128(ones + 16 * wt, 0x3C003C00u, 0x3C003C00u, 0x3C003C00u, 0x3C003C00u);
  if (F8)
    sts128(v16b + ((wt >> 6) * 2 + hk) * VT8 + 8192 + 16 * (wt & 63), 0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
  const int g = lane >> 2, q = lane & 3;
  VCo& co = *reinterpret_cast<VCo*>(dsm + VHDR_BYTES + hk * VCO_BYTES);
  const int wgbar = 3 + hk;
  const float qk_log2 = p.qk_log2 * e_ks;
  const float vsc = e_vs;
  int ntot = 0;
  if (t0 < t1) {
    for (int b = bfirst; b < B && hd.pref[b] + hd.xph < t1; ++b) ntot += seg_of(hd, b, t0, t1).ntile;
  }
  if (hk == 1 && ntot > 0) nbar_arrive(5, 256);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (p.pdl) ld_qkv();
  const uint32_t vnew = knew + 2048 + hk * 2048;
  float o[9][4], m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
  float lacc[2] = {0.f, 0.f};
  #pragma unroll
  for (int i = 0; i < 9; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
  if (t0 < t1 || KC) {
    int tg = 0;
    {
      const int b = bfirst;
      const Seg sg = seg_of(hd, b, t0, t1);
      const int segid = c + b;
      float* po = p.part_o + ((size_t)hp * (U + B) + segid) * RV * 64;
      float2* pml = p.part_ml + ((size_t)hp * (U + B) + segid) * RV;
      const int j0 = max(sg.pos_s, sg.seq) - sg.seq, j1 = min(sg.pos_e, sg.seq + 8) - sg.seq;
      if (p.rope) {
        for (int t = wt; t < 256; t += 128) co.cs[t] = rope_cs(sg.seq + (t >> 5), e_invf);
      }
      nbar(wgbar, 128);
      if (j1 > j0) {
        const int j = wt >> 4, d4 = 4 * (wt & 15), kvh = 2 * hp + hk;
        const bool act = j >= j0 && j < j1;
        const int trow = b * 8 + j;
        const __nv_bfloat16* base = p.qkv + (size_t)trow * p.qkv_stride;
        (void)base; (void)trow;
        uint2 kk = make_uint2(0u, 0u), vv = make_uint2(0u, 0u);
        int64_t crow = 0;
        if (act) { kk = e_kk; vv = e_vv; crow = e_crow; }
        const float ks = e_ks, vs = e_vs;
        const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kk);
        const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vv);
        float x0 = __low2float(k2[0]), x1 = __high2float(k2[0]), x2 = __low2float(k2[1]), x3 = __high2float(k2[1]);
        float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        ss += __shfl_xor_sync(0xffffffffu, ss, 8);
        const float rn = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
        x0 *= rn; x1 *= rn; x2 *= rn; x3 *= rn;
        if (p.rope) {
          const float2 c0 = co.cs[j * 32 + 2 * (wt & 15)], c1 = co.cs[j * 32 + 2 * (wt & 15) + 1];
          const float y0 = x0 * c0.x - x1 * c0.y, y1 = x0 * c0.y + x1 * c0.x;
          const float y2 = x2 * c1.x - x3 * c1.y, y3 = x2 * c1.y + x3 * c1.x;
          x0 = y0; x1 = y1; x2 = y2; x3 = y3;
        }
        uint32_t kb = pack4(x0 / ks, x1 / ks, x2 / ks, x3 / ks);
        uint32_t vb = pack4(__low2float(v2[0]) / vs, __high2float(v2[0]) / vs, __low2float(v2[1]) / vs,
                            __high2float(v2[1]) / vs);
        if (act) {
          *reinterpret_cast<uint32_t*>(p.k_cache + crow * p.row_bytes + kvh * 64 + d4) = kb;
          *reinterpret_cast<uint32_t*>(p.v_cache + crow * p.row_bytes + kvh * 64 + d4) = vb;
        } else {
          kb = 0u; vb = 0u;
        }
        uint32_t vlo, vhi;
        e4m3x4_f16(vb, vlo, vhi);
        {
          const int kbyte = 64 * hk + d4, vbyte = 2 * d4;
          const uint32_t ka = knew + j * 128 + (((kbyte >> 4) ^ (j & 7)) << 4) + (kbyte & 15);
          const uint32_t kz = knew + (8 + j) * 128 + (((kbyte >> 4) ^ ((8 + j) & 7)) << 4) + (kbyte & 15);
          const uint32_t va = vnew + j * 128 + (((vbyte >> 4) ^ (j & 7)) << 4) + (vbyte & 15);
          const uint32_t vz = vnew + (8 + j) * 128 + (((vbyte >> 4) ^ ((8 + j) & 7)) << 4) + (vbyte & 15);
          asm volatile("st.shared.b32 [%0], %1;" :: "r"(ka), "r"(kb) : "memory");
          asm volatile("st.shared.b32 [%0], %1;" :: "r"(kz), "r"(0u) : "memory");
          asm volatile("st.shared.v2.b32 [%0], {%1, %2};" :: "r"(va), "r"(vlo), "r"(vhi) : "memory");
          asm volatile("st.shared.v2.b32 [%0], {%1, %2};" :: "r"(vz), "r"(0u), "r"(0u) : "memory");
        }
        fence_async();
      }
      {
        const int r = wt >> 1, jq = 2 * (r >> 4) + ((r >> 3) & 1);
        q_row32u(p, e_q, jq, wt & 1, co.cs, qt, r, hk);
        fence_async();
        nbar(wgbar, 128);
      }
      m[0] = m[1] = -INFINITY; l[0] = l[1] = 0.f;
      #pragma unroll
      for (int i = 0; i < 9; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
      uint32_t ap[F8 ? 4 : 8][4];
      #pragma unroll
      for (int i = 0; i < (F8 ? 4 : 8); ++i) ap[i][0] = ap[i][1] = ap[i][2] = ap[i][3] = 0u;
      const int qp0 = sg.seq + 2 * cw, qp1 = qp0 + 1;
      const int tgu = __shfl_sync(0xffffffffu, tg, 0), ntu = __shfl_sync(0xffffffffu, sg.ntile, 0);
      float sc[16][4];
      #pragma unroll
      for (int i = 0; i < 16; ++i) sc[i][0] = sc[i][1] = sc[i][2] = sc[i][3] = 0.f;
      bool full_ok = false;
      #pragma unroll 1
      for (int it = 0; it < ntu; ++it) {
        const int t = tgu + it, s = t % (unsigned)VDK;
        if (!full_ok) mb_wait((hdb + (uint32_t)offsetof(VHdr, fullk) + 8u * (uint32_t)(s)), (t / (unsigned)VDK) & 1);
        fence_async();
        const uint32_t kst = st0 + s * VSTAGE, vst = kst + VT * 128;
        uint64_t kd0, kd1, qd0, qd1;
        desc2(kst + 64 * hk, 2, kd0, kd1);
        desc2(qt + 64 * hk, 2, qd0, qd1);
        fence_regs(sc);
        wgmma_fence();
        wgmma_qk128ss_z(sc, qd0, kd0);
        wgmma_qk128ss(sc, qd1, kd1);
        wgmma_commit();
        wgmma_wait<0>();
        fence_regs(sc); fence_regs(o); fence_regs(ap);
        if constexpr (F8) {
          lacc[0] += o[8][0]; lacc[1] += o[8][2];
          o[8][0] = o[8][1] = o[8][2] = o[8][3] = 0.f;
        }
        if (it > 0) {
          __syncwarp();
          if (lane == 0) mb_arrive((hdb + (uint32_t)offsetof(VHdr, vfree) + 8u * (uint32_t)((t - 1) % (unsigned)NVB)));
        }
        const int vb0 = t % (unsigned)NVB;
        const bool v_ok = mb_test((hdb + (uint32_t)offsetof(VHdr, vready) + 8u * (uint32_t)(vb0)), (t / (unsigned)NVB) & 1);
        __syncwarp();
        if (lane == 0) mb_arrive((hdb + (uint32_t)offsetof(VHdr, kfree) + 8u * (uint32_t)(s)));
        const int tp = sg.pos_s + it * VT;
        const bool edge = (tp + VT > sg.pos_e) || (tp + VT > sg.seq) || (p.window && tp < sg.lo + 8);
        if (edge) {
          const int base = tp + 2 * q;
          const int H = min(sg.pos_e, sg.seq) - base;
          #pragma unroll
          for (int nt = 0; nt < 16; ++nt) {
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
              if (8 * nt + e >= H) { sc[nt][e] = -INFINITY; sc[nt][2 + e] = -INFINITY; }
            }
          }
          if (p.window && tp < sg.lo + 8) {
            const int L0 = sg.seq - p.window + 1 + 2 * cw - base;
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
              if (e < L0) sc[0][e] = -INFINITY;
              if (e < L0 + 1) sc[0][2 + e] = -INFINITY;
            }
          }
        }
        nbar(5 + hk, 256);
        {
          const int tn = t + 1;
          full_ok = (it + 1 < ntu) &&
                    mb_test((hdb + (uint32_t)offsetof(VHdr, fullk) + 8u * (uint32_t)(tn % (unsigned)VDK)), (tn / (unsigned)VDK) & 1);
        }
        softmax_rows<16, F8>(sc, qk_log2, m, o, -1, F8 ? lacc : nullptr);
        if (hk == 0 || tg + it + 1 < ntot) nbar_arrive(6 - hk, 256);
        const int vb = t % (unsigned)NVB;
        if constexpr (F8) {
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            ap[j][0] = pack4(sc[4 * j][0], sc[4 * j][1], sc[4 * j + 1][0], sc[4 * j + 1][1]);
            ap[j][1] = pack4(sc[4 * j][2], sc[4 * j][3], sc[4 * j + 1][2], sc[4 * j + 1][3]);
            ap[j][2] = pack4(sc[4 * j + 2][0], sc[4 * j + 2][1], sc[4 * j + 3][0], sc[4 * j + 3][1]);
            ap[j][3] = pack4(sc[4 * j + 2][2], sc[4 * j + 2][3], sc[4 * j + 3][2], sc[4 * j + 3][3]);
          }
          const uint32_t vt = v16b + vb * (2 * VT8) + hk * VT8;
          uint64_t vd[4];
          desc2(vt, 2, vd[0], vd[1]);
          desc2(vt + 64, 2, vd[2], vd[3]);
          if (!v_ok) mb_wait((hdb + (uint32_t)offsetof(VHdr, vready) + 8u * (uint32_t)(vb)), (t / (unsigned)NVB) & 1);
          fence_regs(o); fence_regs(ap);
          wgmma_fence();
          #pragma unroll
          for (int j = 0; j < 4; ++j) wgmma_pv72e(o, ap[j][0], ap[j][1], ap[j][2], ap[j][3], vd[j]);
        } else {
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          ap[ks][0] = pack_h2(sc[2 * ks][0], sc[2 * ks][1]);
          ap[ks][1] = pack_h2(sc[2 * ks][2], sc[2 * ks][3]);
          ap[ks][2] = pack_h2(sc[2 * ks + 1][0], sc[2 * ks + 1][1]);
          ap[ks][3] = pack_h2(sc[2 * ks + 1][2], sc[2 * ks + 1][3]);
        }
        const uint32_t v16 = v16b + vb * (2 * VT * 128) + hk * (VT * 128);
        uint64_t vd[8];
        desc4v(v16, ones, vd[0], vd[1], vd[2], vd[3]);
        desc4v(v16 + 4 * 2048, ones, vd[4], vd[5], vd[6], vd[7]);
        if (!v_ok) mb_wait((hdb + (uint32_t)offsetof(VHdr, vready) + 8u * (uint32_t)(vb)), (t / (unsigned)NVB) & 1);
        fence_regs(o); fence_regs(ap);
        wgmma_fence();
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) wgmma_pv72(o, ap[ks][0], ap[ks][1], ap[ks][2], ap[ks][3], vd[ks]);
        }
        wgmma_commit();
        fence_regs(o);
      }
      wgmma_wait<0>();
      fence_regs(o); fence_regs(ap);
      if (sg.ntile > 0) {
        __syncwarp();
        if (lane == 0) mb_arrive((hdb + (uint32_t)offsetof(VHdr, vfree) + 8u * (uint32_t)((tg + sg.ntile - 1) % (unsigned)NVB)));
      }
      if (j1 > j0) {
        nbar(wgbar, 128);
        uint64_t nd0, nd1, qd0, qd1, vn0, vn1, vn2, vn3;
        desc2(knew + 64 * hk, 2, nd0, nd1);
        desc2(qt + 64 * hk, 2, qd0, qd1);
        desc4v(vnew, ones, vn0, vn1, vn2, vn3);
        float sn[2][4];
        fence_regs(o);
        wgmma_fence();
        wgmma_qk16ss_0(sn, qd0, nd0);
        wgmma_qk16ss(sn, qd1, nd1);
        wgmma_commit();
        wgmma_wait<0>();
        fence_regs(sn);
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          #pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int jp = 8 * nt + 2 * q + e;
            const bool ok = jp >= j0 && jp < j1;
            if (!(ok && jp <= 2 * cw)) sn[nt][e] = -INFINITY;
            if (!(ok && jp <= 2 * cw + 1)) sn[nt][2 + e] = -INFINITY;
          }
        }
        softmax_rows(sn, qk_log2, m, o, -1, F8 ? lacc : nullptr);
        const uint32_t pa0 = pack_h2(sn[0][0], sn[0][1]), pa1 = pack_h2(sn[0][2], sn[0][3]);
        const uint32_t pa2 = pack_h2(sn[1][0], sn[1][1]), pa3 = pack_h2(sn[1][2], sn[1][3]);
        fence_regs(o);
        wgmma_fence();
        wgmma_pv72(o, pa0, pa1, pa2, pa3, vn0);
        wgmma_commit();
        wgmma_wait<0>();
        fence_regs(o);
      }
      l[0] = o[8][0]; l[1] = o[8][2];
      if (F8) { l[0] += lacc[0]; l[1] += lacc[1]; }
      const int r0 = (2 * cw) * 16 + 8 * hk + g, r1 = r0 + 16;
      (void)r0; (void)r1; (void)po; (void)pml;
      tg += sg.ntile;
    }
    if (KC) {
      const int b = blockIdx.x / KC, part = blockIdx.x % KC, cwarp = ct >> 5;
      const int RPM = (RV + KC - 1) / KC;
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
      #pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const int r = (2 * cw + rr) * 16 + 8 * hk + g;
        const int owner = ((r + 1) * KC - 1) / RV, rbo = owner * RV / KC;
        const uint32_t sl = (uint32_t)(part * RPM + (r - rbo));
        if (owner == part) {   // own row: local smem, no DSMEM
          const float inv = l[rr] > 0.f ? __fdividef(1.f, l[rr]) : 0.f;
          const uint32_t lo8 = recvo + sl * 256u;
          #pragma unroll
          for (int u = 0; u < 4; ++u)
            sts128(lo8 + 16u * ((4u * u + q + 4u * (sl & 3u)) & 15u), __float_as_uint(o[2 * u][2 * rr] * inv), __float_as_uint(o[2 * u][2 * rr + 1] * inv),
                   __float_as_uint(o[2 * u + 1][2 * rr] * inv), __float_as_uint(o[2 * u + 1][2 * rr + 1] * inv));
          if (q == 0)
            asm volatile("st.shared.v2.b32 [%0], {%1, %2};" :: "r"(recvml + sl * 8u), "r"(__float_as_uint(m[rr])),
                         "r"(__float_as_uint(l[rr])) : "memory");
          continue;
        }
        uint32_t ro, rml, rmb;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ro) : "r"(recvo + sl * 256u), "r"(owner));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rml) : "r"(recvml + sl * 8u), "r"(owner));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rmb) : "r"(hdb + (uint32_t)offsetof(VHdr, rcv)), "r"(owner));
        const float inv = l[rr] > 0.f ? __fdividef(1.f, l[rr]) : 0.f;
        uint32_t w[16];   // fp32 O / l: pairs jn = 0..7 -> bytes 64 q .. 64 q + 63
        #pragma unroll
        for (int jn = 0; jn < 8; ++jn) { w[2 * jn] = __float_as_uint(o[jn][2 * rr] * inv); w[2 * jn + 1] = __float_as_uint(o[jn][2 * rr + 1] * inv); }
        #pragma unroll
        for (int u = 0; u < 4; ++u)
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                       :: "r"(ro + 16u * ((4u * u + q + 4u * (sl & 3u)) & 15u)), "r"(w[4 * u]), "r"(w[4 * u + 1]), "r"(w[4 * u + 2]), "r"(w[4 * u + 3]), "r"(rmb) : "memory");
        if (q == 0)
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
                       :: "r"(rml), "r"(__float_as_uint(m[rr])), "r"(__float_as_uint(l[rr])), "r"(rmb) : "memory");
      }
      __syncwarp();
      if (lane == 0) mb_arrive(hdb + (uint32_t)offsetof(VHdr, rcv));   // this warp's local rows stored
      constexpr bool GPRE = false;
      if (MODE == 4) cl_combine<4>(p, hp, b, part, KC, cwarp, 12, lane, recvo, recvml, hdb + (uint32_t)offsetof(VHdr, rcv), vsc, e_g, GPRE);
      else cl_combine<8>(p, hp, b, part, KC, cwarp, 8, lane, recvo, recvml, hdb + (uint32_t)offsetof(VHdr, rcv), vsc, e_g, GPRE);
      return;
    }
  }
}
}
using namespace okc_dl_attn_s6;
static int vsmem_cl() { return VHDR_BYTES + 2 * VCO_BYTES + 1024 + 8192 + VDC * VSTAGE + NVB * 2 * VT8 + 4 * 2048 + RCVS * 264; }
// vkernel<4>: clusters of up to 4 CTAs; vkernel<0>: 5 to 8.
static void* s6_kernel(int64_t kc) { return kc <= 4 ? (void*)vkernel<4> : (void*)vkernel<0>; }
// Clusters of kc CTAs that fit on the GPU at once.
int64_t max_clusters(int64_t kc) {
  const int smem = vsmem_cl();
  cudaFuncSetAttribute(s6_kernel(kc), cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(kc * 16), 1, 1); cfg.blockDim = dim3(VTHR); cfg.dynamicSmemBytes = smem;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = (unsigned)kc; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  int n = 0;
  if (cudaOccupancyMaxActiveClusters(&n, s6_kernel(kc), &cfg) != cudaSuccess) { cudaGetLastError(); return 0; }
  return n;
}
// Sliding-window verify: one cluster of KC CTAs per (request, KV pair).
void s6_forward(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor page_table,
                torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
                torch::Tensor inv_freq, torch::Tensor out, int64_t B, int64_t Hq, int64_t Hkv, int64_t page_size,
                int64_t window, int64_t rope, int64_t KC, double qk_log2, int64_t pdl) {
  TORCH_CHECK(KC >= 1 && KC <= 8, "cluster path only");
  Params prm = {};
  prm.pdl = (int)pdl;
  prm.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  prm.qkv_stride = (int)qkv.size(-1);
  prm.seq_lens = seq_lens.data_ptr<int>();
  prm.cache_loc = cache_loc.data_ptr<int64_t>();
  prm.page_table = page_table.data_ptr<int>();
  prm.pt_stride = (int)page_table.size(1);
  prm.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  prm.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  prm.row_bytes = (int)(Hkv * 64);
  prm.k_scale = k_scale.data_ptr<float>();
  prm.v_scale = v_scale.data_ptr<float>();
  prm.inv_freq = inv_freq.data_ptr<float>();
  prm.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  prm.B = (int)B; prm.Hq = (int)Hq; prm.Hkv = (int)Hkv; prm.HP = (int)(Hkv / 2);
  int sh = 0; while ((1 << sh) < page_size) ++sh;
  prm.page_shift = sh;
  prm.window = (int)window; prm.rope = (int)rope; prm.G = (int)(B * KC); prm.KC = (int)KC;
  prm.xph = 0;
  prm.qk_log2 = (float)qk_log2;
  prm.trace = nullptr;
  const int smem = vsmem_cl();
  cudaFuncSetAttribute(s6_kernel(KC), cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(prm.G, prm.HP); cfg.blockDim = dim3(VTHR); cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = (unsigned)KC; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = pdl ? 2 : 1;
  void* args[1] = {(void*)&prm};
  C10_CUDA_CHECK(cudaLaunchKernelExC(&cfg, s6_kernel(KC), args));
}
"""

_S6_CPP_SRC = r"""
#include <torch/extension.h>
int64_t max_clusters(int64_t kc);
void s6_forward(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor page_table,
                torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
                torch::Tensor inv_freq, torch::Tensor out, int64_t B, int64_t Hq, int64_t Hkv, int64_t page_size,
                int64_t window, int64_t rope, int64_t KC, double qk_log2, int64_t pdl);
"""

# q_len 8, general: vkernel<0 / 4> (clusters) and vkernel<2> (flattened batch); -DVERIFY_D3 builds the D3 variant.
_VERIFY_CUDA_SRC = r"""

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>
#include <stdint.h>
namespace okc_dl_attn_verify {
#include <stddef.h>
#include <type_traits>
#define MAXB 256
#define RMS_EPS 1e-5f
struct Params {
  const __nv_bfloat16* qkv; int qkv_stride;
  const int* seq_lens;
  const int64_t* cache_loc;
  const int* page_table; int pt_stride;
  uint8_t* k_cache; uint8_t* v_cache; int row_bytes;
  const float* k_scale; const float* v_scale;
  const float* inv_freq;
  __nv_bfloat16* out;
  float* part_o; float2* part_ml; int* cnt;
  int B, Hq, Hkv, HP, page_shift, window, rope, G;
  int KC;
  int xph;
  float qk_log2;
  long long* trace;
};
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void e4m3x4_f16(uint32_t x, uint32_t& lo, uint32_t& hi) {
  asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.rn.f16x2.e4m3x2 %0, l;\n cvt.rn.f16x2.e4m3x2 %1, h;\n}\n"
      : "=r"(lo), "=r"(hi) : "r"(x));
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ uint16_t f2_fp8(float lo, float hi) {
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ uint32_t pack4(float x0, float x1, float x2, float x3) {
  return (uint32_t)f2_fp8(x0, x1) | ((uint32_t)f2_fp8(x2, x3) << 16);
}
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ int ld_relaxed(const int* p) {
  int v; asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ float warp_sum(float x) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
  return x;
}
__device__ __forceinline__ float warp_max(float x) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o));
  return x;
}
__device__ __forceinline__ void wgmma_qk128(float (&d)[16][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, %68, p, 1, 1;\n}\n"
    : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]), "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]), "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3]), "+f"(d[10][0]), "+f"(d[10][1]), "+f"(d[10][2]), "+f"(d[10][3]), "+f"(d[11][0]), "+f"(d[11][1]), "+f"(d[11][2]), "+f"(d[11][3]), "+f"(d[12][0]), "+f"(d[12][1]), "+f"(d[12][2]), "+f"(d[12][3]), "+f"(d[13][0]), "+f"(d[13][1]), "+f"(d[13][2]), "+f"(d[13][3]), "+f"(d[14][0]), "+f"(d[14][1]), "+f"(d[14][2]), "+f"(d[14][3]), "+f"(d[15][0]), "+f"(d[15][1]), "+f"(d[15][2]), "+f"(d[15][3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void wgmma_qk128_0(float (&d)[16][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 0, 0;\n wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, %68, p, 1, 1;\n}\n"
    : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]), "=f"(d[8][0]), "=f"(d[8][1]), "=f"(d[8][2]), "=f"(d[8][3]), "=f"(d[9][0]), "=f"(d[9][1]), "=f"(d[9][2]), "=f"(d[9][3]), "=f"(d[10][0]), "=f"(d[10][1]), "=f"(d[10][2]), "=f"(d[10][3]), "=f"(d[11][0]), "=f"(d[11][1]), "=f"(d[11][2]), "=f"(d[11][3]), "=f"(d[12][0]), "=f"(d[12][1]), "=f"(d[12][2]), "=f"(d[12][3]), "=f"(d[13][0]), "=f"(d[13][1]), "=f"(d[13][2]), "=f"(d[13][3]), "=f"(d[14][0]), "=f"(d[14][1]), "=f"(d[14][2]), "=f"(d[14][3]), "=f"(d[15][0]), "=f"(d[15][1]), "=f"(d[15][2]), "=f"(d[15][3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void wgmma_qk128ss(float (&d)[16][4], uint64_t da, uint64_t db) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1;\n}\n"
    : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]), "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]), "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3]), "+f"(d[10][0]), "+f"(d[10][1]), "+f"(d[10][2]), "+f"(d[10][3]), "+f"(d[11][0]), "+f"(d[11][1]), "+f"(d[11][2]), "+f"(d[11][3]), "+f"(d[12][0]), "+f"(d[12][1]), "+f"(d[12][2]), "+f"(d[12][3]), "+f"(d[13][0]), "+f"(d[13][1]), "+f"(d[13][2]), "+f"(d[13][3]), "+f"(d[14][0]), "+f"(d[14][1]), "+f"(d[14][2]), "+f"(d[14][3]), "+f"(d[15][0]), "+f"(d[15][1]), "+f"(d[15][2]), "+f"(d[15][3])
    : "l"(da), "l"(db));
}
__device__ __forceinline__ void wgmma_qk128ss_z(float (&d)[16][4], uint64_t da, uint64_t db) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 0, 0;\n wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1;\n}\n"
    : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]), "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]), "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3]), "+f"(d[10][0]), "+f"(d[10][1]), "+f"(d[10][2]), "+f"(d[10][3]), "+f"(d[11][0]), "+f"(d[11][1]), "+f"(d[11][2]), "+f"(d[11][3]), "+f"(d[12][0]), "+f"(d[12][1]), "+f"(d[12][2]), "+f"(d[12][3]), "+f"(d[13][0]), "+f"(d[13][1]), "+f"(d[13][2]), "+f"(d[13][3]), "+f"(d[14][0]), "+f"(d[14][1]), "+f"(d[14][2]), "+f"(d[14][3]), "+f"(d[15][0]), "+f"(d[15][1]), "+f"(d[15][2]), "+f"(d[15][3])
    : "l"(da), "l"(db));
}
__device__ __forceinline__ void wgmma_qk16ss(float (&d)[2][4], uint64_t da, uint64_t db) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1;\n}\n"
    : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3])
    : "l"(da), "l"(db));
}
__device__ __forceinline__ void wgmma_qk16ss_0(float (&d)[2][4], uint64_t da, uint64_t db) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 0, 0;\n wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1;\n}\n"
    : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3])
    : "l"(da), "l"(db));
}
__device__ __forceinline__ void wgmma_qk16(float (&d)[2][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1;\n}\n"
    : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void wgmma_qk16_0(float (&d)[2][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 0, 0;\n wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1;\n}\n"
    : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void fence_regs(float (&d)[2][4]) {
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+f"(d[i][j]) :: "memory");
  }
}
__device__ __forceinline__ void wgmma_pv72(float (&d)[9][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n wgmma.mma_async.sync.aligned.m64n72k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, p, 1, 1, 1;\n}\n"
    : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]), "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void wgmma_pv72e(float (&d)[9][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
    : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]), "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void ldsm4t(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a) : "memory");
}
__device__ __forceinline__ void stsm4(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t r; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r;
}
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int K> __device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(K) : "memory"); }
__device__ __forceinline__ void fence_regs(float (&d)[8][4]) {
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+f"(d[i][j]) :: "memory");
  }
}
__device__ __forceinline__ void fence_regs(float (&d)[9][4]) {
  #pragma unroll
  for (int i = 0; i < 9; ++i) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+f"(d[i][j]) :: "memory");
  }
}
__device__ __forceinline__ void fence_regs(float (&d)[16][4]) {
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+f"(d[i][j]) :: "memory");
  }
}
__device__ __forceinline__ void fence_regs(uint32_t (&a)[8][4]) {
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+r"(a[i][j]) :: "memory");
  }
}
__device__ __forceinline__ void fence_regs(uint32_t (&a)[4][4]) {
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+r"(a[i][j]) :: "memory");
  }
}
__device__ __forceinline__ void fence_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void desc2(uint32_t saddr, uint32_t step, uint64_t& d0, uint64_t& d1) {
  const uint32_t lo = ((saddr & 0x3FFFFu) >> 4) | 0x10000u;
  const uint64_t hi = (uint64_t)0x40000040u << 32;
  d0 = hi | lo; d1 = hi | (lo + step);
}
__device__ __forceinline__ void desc4v(uint32_t vaddr, uint32_t ones, uint64_t& d0, uint64_t& d1, uint64_t& d2, uint64_t& d3) {
  const uint32_t lo = ((vaddr & 0x3FFFFu) >> 4) | (((ones - vaddr) >> 4) << 16);
  const uint32_t step = 128u - (128u << 16);
  const uint64_t hi = (uint64_t)0x40000040u << 32;
  d0 = hi | lo; d1 = hi | (lo + step); d2 = hi | (lo + 2 * step); d3 = hi | (lo + 3 * step);
}
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 r;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a));
  return r;
}
__device__ __forceinline__ void sts128(uint32_t a, uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
  asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(a), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}
__device__ __forceinline__ float2 rope_cs(int pos, float invf) {
  const float x = (float)pos * invf;
  const double xd = (double)x;
  const double k = rint(xd * 0.15915494309189535);
  const double r = fma(-k, 6.283185307179586, xd);
  float s, c;
  __sincosf((float)r, &s, &c);
  return make_float2(c, s);
}
#define VT 128
#define VD 4
#define VD2 4
#define VDM (VD > VD2 ? VD : VD2)
#ifdef VERIFY_D3
#define NVB 3      // V buffers
#define LDREG 48   // MODE 2 loader / consumer register split (setmaxnreg)
#else
#define NVB 2
#define LDREG 64
#endif
#define NLDW 4
#define NLD (NLDW * 32)
#define VTHR (NLD + 256)
#define NLDW2 8
#define CNREG (256 - LDREG)
#define RV 128
#define VSTAGE (VT * 256)
#define PD 4
#define PDP 4
#define PRING (PDP + 2)
#define VDC 3
#define RCVS 133
#define VT8 9216
#define LAZY8 0.75f
#define LAZY 6.f
#define XPH 384
struct VHdr {
  int t0, t1, xph;
  int pref[MAXB + 1];
  int lo[MAXB];
  int seq[MAXB];
  __align__(8) uint64_t rcv;
  __align__(8) uint64_t full[VDM];
  __align__(8) uint64_t kfree[VDM];
  __align__(8) uint64_t vready[NVB];
  __align__(8) uint64_t vfree[NVB];
};
struct VCo {
  __align__(16) float2 cs[8 * 32];
  __align__(16) uint32_t gate[32 * 32];
};
#define VHDR_BYTES ((int)((sizeof(VHdr) + 127) & ~127))
#define VCO_BYTES ((int)((sizeof(VCo) + 127) & ~127))
__device__ __forceinline__ void mb_init(uint32_t a, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(n) : "memory"); }
__device__ __forceinline__ void mb_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory"); }
__device__ __forceinline__ bool mb_test(uint32_t a, int ph) {
  uint32_t r;
  asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(r) : "r"(a), "r"(ph) : "memory");
  return r != 0;
}
__device__ __forceinline__ void mb_wait(uint32_t a, int ph) {
  asm volatile("{\n .reg .pred p;\n W%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W%=;\n}\n"
               :: "r"(a), "r"(ph) : "memory");
}
__device__ __forceinline__ const uint8_t* madw16(uint32_t i, const uint8_t* base) {
  const uint8_t* r; asm("mad.wide.u32 %0, %1, 16, %2;" : "=l"(r) : "r"(i), "l"(base)); return r;
}
__device__ __forceinline__ void cp_arrive(uint32_t a) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(a) : "memory"); }
__device__ __forceinline__ void nbar(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void nbar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void q_row32(const Params& p, int trow, int qh, int j, int h, const float2* cs, uint32_t qt,
                                        int r, int hk) {
  const __nv_bfloat16* src = p.qkv + (size_t)trow * p.qkv_stride + qh * 64 + 32 * h;
  float x[32];
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint4 u = __ldcg(reinterpret_cast<const uint4*>(src + 8 * i));
    const __nv_bfloat162* v = reinterpret_cast<const __nv_bfloat162*>(&u);
    #pragma unroll
    for (int k = 0; k < 4; ++k) { x[8 * i + 2 * k] = __low2float(v[k]); x[8 * i + 2 * k + 1] = __high2float(v[k]); }
  }
  float ss = 0.f;
  #pragma unroll
  for (int k = 0; k < 32; ++k) ss += x[k] * x[k];
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  const float rr = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
  #pragma unroll
  for (int k = 0; k < 32; ++k) x[k] *= rr;
  if (p.rope) {
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
      const float2 c = cs[j * 32 + 16 * h + k];
      const float x0 = x[2 * k], x1 = x[2 * k + 1];
      x[2 * k] = x0 * c.x - x1 * c.y;
      x[2 * k + 1] = x0 * c.y + x1 * c.x;
    }
  }
  #pragma unroll
  for (int c = 0; c < 2; ++c) {
    const uint32_t a = qt + r * 128 + (((4 * hk + 2 * h + c) ^ (r & 7)) << 4);
    sts128(a, pack4(x[16 * c], x[16 * c + 1], x[16 * c + 2], x[16 * c + 3]),
           pack4(x[16 * c + 4], x[16 * c + 5], x[16 * c + 6], x[16 * c + 7]),
           pack4(x[16 * c + 8], x[16 * c + 9], x[16 * c + 10], x[16 * c + 11]),
           pack4(x[16 * c + 12], x[16 * c + 13], x[16 * c + 14], x[16 * c + 15]));
  }
}
template <int NT, bool F8P = false>
__device__ __forceinline__ void softmax_rows(float (&s)[NT][4], float qk_log2, float (&m)[2], float (&o)[9][4],
                                             int ho_id = -1, float* la = nullptr) {
  float t0[NT], t1[NT];
  #pragma unroll
  for (int n = 0; n < NT; ++n) { t0[n] = fmaxf(s[n][0], s[n][1]); t1[n] = fmaxf(s[n][2], s[n][3]); }
#define TSTEP(W, OP) { _Pragma("unroll") for (int n = 0; n < (W); ++n) { t0[n] = OP(t0[n], t0[n + (W)]); t1[n] = OP(t1[n], t1[n + (W)]); } }
  if constexpr (NT >= 16) TSTEP(8, fmaxf)
  if constexpr (NT >= 8) TSTEP(4, fmaxf)
  if constexpr (NT >= 4) TSTEP(2, fmaxf)
  if constexpr (NT >= 2) TSTEP(1, fmaxf)
  float mx0 = t0[0], mx1 = t1[0];
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
  const float mn0 = fmaxf(m[0], mx0 * qk_log2), mn1 = fmaxf(m[1], mx1 * qk_log2);
  constexpr float LZ = F8P ? (LAZY8) : (LAZY);
  if (__any_sync(0xffffffffu, (mn0 > m[0] + LZ) | (mn1 > m[1] + LZ))) {
    const float a0 = (m[0] == -INFINITY) ? 0.f : ex2(m[0] - mn0);
    const float a1 = (m[1] == -INFINITY) ? 0.f : ex2(m[1] - mn1);
    #pragma unroll
    for (int i = 0; i < 9; ++i) { o[i][0] *= a0; o[i][1] *= a0; o[i][2] *= a1; o[i][3] *= a1; }
    if (la) { la[0] *= a0; la[1] *= a1; }
    m[0] = mn0; m[1] = mn1;
  }
  float b0 = (m[0] == -INFINITY) ? 0.f : m[0] - 8.f;
  float b1 = (m[1] == -INFINITY) ? 0.f : m[1] - 8.f;
  #pragma unroll
  for (int n = 0; n < NT; ++n) {
    s[n][0] = ex2(fmaf(s[n][0], qk_log2, -b0));
    s[n][1] = ex2(fmaf(s[n][1], qk_log2, -b0));
    s[n][2] = ex2(fmaf(s[n][2], qk_log2, -b1));
    s[n][3] = ex2(fmaf(s[n][3], qk_log2, -b1));
  }
#undef TSTEP
}
#ifdef VERIFY_D3
template <int NT>
__device__ __forceinline__ void d3_rowmax(const float (&s)[NT][4], float& r0, float& r1) {
  float t0[NT], t1[NT];
  #pragma unroll
  for (int n = 0; n < NT; ++n) { t0[n] = fmaxf(s[n][0], s[n][1]); t1[n] = fmaxf(s[n][2], s[n][3]); }
#define D3STEP(W) { _Pragma("unroll") for (int n = 0; n < (W); ++n) { t0[n] = fmaxf(t0[n], t0[n + (W)]); t1[n] = fmaxf(t1[n], t1[n + (W)]); } }
  if constexpr (NT >= 16) D3STEP(8)
  if constexpr (NT >= 8) D3STEP(4)
  if constexpr (NT >= 4) D3STEP(2)
  if constexpr (NT >= 2) D3STEP(1)
#undef D3STEP
  r0 = t0[0]; r1 = t1[0];
}
__device__ __forceinline__ void d3_max_update(float mx0, float mx1, float qk_log2, float (&m)[2], float (&o)[9][4],
                                              float (&la)[2], float& b0, float& b1) {
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
  const float mn0 = fmaxf(m[0], mx0 * qk_log2), mn1 = fmaxf(m[1], mx1 * qk_log2);
  if (__any_sync(0xffffffffu, (mn0 > m[0] + LAZY8) | (mn1 > m[1] + LAZY8))) {
    const float a0 = (m[0] == -INFINITY) ? 0.f : ex2(m[0] - mn0);
    const float a1 = (m[1] == -INFINITY) ? 0.f : ex2(m[1] - mn1);
    #pragma unroll
    for (int i = 0; i < 9; ++i) { o[i][0] *= a0; o[i][1] *= a0; o[i][2] *= a1; o[i][3] *= a1; }
    la[0] *= a0; la[1] *= a1;
    m[0] = mn0; m[1] = mn1;
  }
  b0 = (m[0] == -INFINITY) ? 0.f : m[0] - 8.f;
  b1 = (m[1] == -INFINITY) ? 0.f : m[1] - 8.f;
}
__device__ __forceinline__ void d3_exps(float (&s)[16][4], float qk_log2, float b0, float b1) {
  #pragma unroll
  for (int n = 0; n < 16; ++n) {
    s[n][0] = ex2(fmaf(s[n][0], qk_log2, -b0));
    s[n][1] = ex2(fmaf(s[n][1], qk_log2, -b0));
    s[n][2] = ex2(fmaf(s[n][2], qk_log2, -b1));
    s[n][3] = ex2(fmaf(s[n][3], qk_log2, -b1));
  }
}
__device__ __forceinline__ void d3_pack(const float (&sc)[16][4], uint32_t (*ap)[4]) {
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    ap[j][0] = pack4(sc[4 * j][0], sc[4 * j][1], sc[4 * j + 1][0], sc[4 * j + 1][1]);
    ap[j][1] = pack4(sc[4 * j][2], sc[4 * j][3], sc[4 * j + 1][2], sc[4 * j + 1][3]);
    ap[j][2] = pack4(sc[4 * j + 2][0], sc[4 * j + 2][1], sc[4 * j + 3][0], sc[4 * j + 3][1]);
    ap[j][3] = pack4(sc[4 * j + 2][2], sc[4 * j + 2][3], sc[4 * j + 3][2], sc[4 * j + 3][3]);
  }
}
__device__ __forceinline__ void d3_mask(float (&sc)[16][4], int H) {
  #pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    #pragma unroll
    for (int e = 0; e < 2; ++e) {
      if (8 * nt + e >= H) { sc[nt][e] = -INFINITY; sc[nt][2 + e] = -INFINITY; }
    }
  }
}
#define D3_MB(f, s) (hdb + (uint32_t)offsetof(VHdr, f) + 8u * (uint32_t)(s))
#endif
__device__ __forceinline__ uint32_t gate_ld(const Params& p, int hp, int b, int r, int lane) {
  const int j = r >> 4, qh = 16 * hp + (r & 15);
  return __ldcg(reinterpret_cast<const unsigned int*>(
      p.qkv + ((size_t)b * 8 + j) * p.qkv_stride + (p.Hq + 2 * p.Hkv) * 64 + qh * 64 + 2 * lane));
}
__device__ __forceinline__ void finish_row(const Params& p, int hp, int b, int r, float a0, float a1, float den, int lane,
                                           uint32_t gu, float vsc) {
  const int j = r >> 4, qh = 16 * hp + (r & 15);
  const size_t trow = (size_t)b * 8 + j;
  const __nv_bfloat162 gt = *reinterpret_cast<const __nv_bfloat162*>(&gu);
  const float inv = vsc * __frcp_rn(den);
  a0 *= inv; a1 *= inv;
  const float ss = warp_sum(a0 * a0 + a1 * a1);
  const float rn = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
  const float g0 = __frcp_rn(1.f + __expf(-__low2float(gt))), g1 = __frcp_rn(1.f + __expf(-__high2float(gt)));
  *reinterpret_cast<__nv_bfloat162*>(p.out + trow * (p.Hq * 64) + qh * 64 + 2 * lane) =
      __floats2bfloat162_rn(a0 * rn * g0, a1 * rn * g1);
}
struct Seg { int seq, lo, pos_s, pos_e, ntile; };
__device__ __forceinline__ Seg seg_of(const VHdr& hd, int b, int t0, int t1) {
  Seg s;
  s.seq = hd.seq[b]; s.lo = hd.lo[b];
  s.pos_s = max(0, max(t0, hd.pref[b]) - hd.pref[b] - hd.xph) + s.lo;
  s.pos_e = max(0, min(t1, hd.pref[b + 1]) - hd.pref[b] - hd.xph) + s.lo;
  s.ntile = (max(0, min(s.pos_e, s.seq) - s.pos_s) + VT - 1) / VT;
  return s;
}
// Pipeline tiles of a segment: the D3 build's MODE 2 consumes K tiles in pairs.
template <int MODE> __device__ __forceinline__ int ntk_of(const Seg& s) {
#ifdef VERIFY_D3
  return MODE == 2 ? ((s.ntile + 1) & ~1) : s.ntile;
#else
  return s.ntile;
#endif
}
// q_len 8, general: loader warps stream K / V, 2 consumer warpgroups run QK^T / PV on wgmma. MODE 4 / 0: one cluster
// of KC (<= 4 / 5..8) CTAs per (request, KV pair), DSMEM merge. MODE 2: G CTAs per KV pair over the flattened batch
// (8 loader warps); partials go to part_o / part_ml and the last CTA of a request (cnt) merges them.
template <int MODE>
__global__ void __launch_bounds__(MODE == 2 ? NLDW2 * 32 + 256 : VTHR, 1) vkernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) uint8_t dsm[];
  VHdr& hd = *reinterpret_cast<VHdr*>(dsm);
  const uint32_t hdb = smem_u32(&hd);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint32_t d0 = smem_u32(dsm);
  constexpr int VDK = (MODE == 0 || MODE == 4) ? VDC : (MODE == 2 ? VD2 : VD);
  constexpr int VCOB = (MODE == 2) ? 2048 : VCO_BYTES;
  constexpr int NLDWK = (MODE == 2) ? NLDW2 : NLDW, NLDK = NLDWK * 32;
  constexpr int RPW = VT / NLDWK, GPW = RPW / 16;
  constexpr bool PTR = (MODE == 2);
  constexpr bool F8 = (MODE == 2);
  const uint32_t qt = (d0 + VHDR_BYTES + 2 * VCOB + 1023) & ~1023u;
  const uint32_t st0 = qt + 64 * 128;
  const uint32_t v16b = st0 + VDK * VSTAGE;
  const uint32_t knew = v16b + (F8 ? NVB * 2 * VT8 : NVB * 2 * VT * 128);
  const uint32_t ones = knew + 3 * 2048;
  const uint32_t recvo = ones + 2048, recvml = recvo + RCVS * 256;
  const int c = blockIdx.x, hp = blockIdx.y, B = p.B, U = p.G;
  const int sh = p.page_shift;
  const int KC = (MODE == 0 || MODE == 4) ? max(p.KC, 1) : 0;
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (KC) {
    if (warp == 0 && lane == 0) {
      const int b = blockIdx.x / KC, part = blockIdx.x % KC;
      const int seq = p.seq_lens[b];
      const int lo = p.window ? max(0, seq - (p.window - 1)) : 0;
      const int n = seq + 8 - lo, nm = seq - lo, T = (nm + VT - 1) / VT;
      hd.lo[b] = lo; hd.seq[b] = seq; hd.pref[b] = 0; hd.pref[b + 1] = n; hd.xph = 0;
      const int q0 = T / KC, r0 = T % KC;
      hd.t0 = min(nm, (part * q0 + min(part, r0)) * VT);
      hd.t1 = (part == KC - 1) ? n : min(nm, ((part + 1) * q0 + min(part + 1, r0)) * VT);
      for (int s = 0; s < VDK; ++s) { mb_init((hdb + (uint32_t)offsetof(VHdr, full) + 8u * (uint32_t)(s)), NLDK); mb_init((hdb + (uint32_t)offsetof(VHdr, kfree) + 8u * (uint32_t)(s)), 8); }
      for (int s = 0; s < NVB; ++s) { mb_init((hdb + (uint32_t)offsetof(VHdr, vready) + 8u * (uint32_t)(s)), NLDK); mb_init((hdb + (uint32_t)offsetof(VHdr, vfree) + 8u * (uint32_t)(s)), 8); }
      mb_init((hdb + (uint32_t)offsetof(VHdr, rcv)), 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      {
        const int rows = (part + 1) * RV / KC - part * RV / KC;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(hdb + (uint32_t)offsetof(VHdr, rcv)),
                     "r"(KC * rows * 264) : "memory");
      }
    }
  } else if (warp == 0) {
    const int xph = (MODE == 2) ? p.xph : 0;
    if (lane == 0) hd.xph = xph;
    int run = 0;
    for (int b0 = 0; b0 < B; b0 += 32) {
      const int b = b0 + lane;
      int n = 0;
      if (b < B) {
        const int seq = p.seq_lens[b];
        const int lo = p.window ? max(0, seq - (p.window - 1)) : 0;
        n = seq + 8 - lo + xph;
        hd.lo[b] = lo; hd.seq[b] = seq;
      }
      int x = n;
      #pragma unroll
      for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
      if (b < B) hd.pref[b + 1] = run + x;
      run += __shfl_sync(0xffffffffu, x, 31);
    }
    if (lane == 0) {
      hd.pref[0] = 0;
      for (int s = 0; s < VDK; ++s) { mb_init((hdb + (uint32_t)offsetof(VHdr, full) + 8u * (uint32_t)(s)), NLDK); mb_init((hdb + (uint32_t)offsetof(VHdr, kfree) + 8u * (uint32_t)(s)), 8); }
      for (int s = 0; s < NVB; ++s) { mb_init((hdb + (uint32_t)offsetof(VHdr, vready) + 8u * (uint32_t)(s)), NLDK); mb_init((hdb + (uint32_t)offsetof(VHdr, vfree) + 8u * (uint32_t)(s)), 8); }
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
  }
  __syncthreads();
  if (KC) asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  const int N = KC ? 0 : hd.pref[B];
  const bool dense = N >= U;
  const int t0 = KC ? hd.t0 : (int)((long long)c * N / U), t1 = KC ? hd.t1 : (int)((long long)(c + 1) * N / U);
  int bfirst = KC ? (int)(blockIdx.x / KC) : 0;
  if (!KC && t0 < t1) { while (hd.pref[bfirst + 1] <= t0) ++bfirst; }
  if (warp < NLDWK) {
    if constexpr (MODE == 2) asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(LDREG));
    const uint8_t* kb16 = p.k_cache + (lane & 7) * 16;
    const uint8_t* vb16 = p.v_cache + (lane & 7) * 16;
    const uint32_t rb16 = (uint32_t)p.row_bytes >> 4, hp8 = (uint32_t)hp * 8u;
    const long long dkv = (long long)(p.v_cache - p.k_cache);
    const int tmi = lane >> 3, trr = lane & 7, tcd = lane >> 2;
    uint32_t tsrc[GPW], tgx[GPW];
    const uint32_t tsw = (uint32_t)(((tmi >> 1) ^ trr) << 4);
    const int nrow = 16 * (tmi >> 1) + 2 * trr + (((trr >> 2) ^ tmi) & 1);
    const uint32_t tdst = (uint32_t)(nrow * 128), tn7 = (uint32_t)(nrow & 7) << 4;
    #pragma unroll
    for (int gg = 0; gg < GPW; ++gg) {
      const int g = GPW * warp + gg;
      tsrc[gg] = (uint32_t)((16 * g + 8 * (tmi & 1) + trr) * 128);
      tgx[gg] = ((uint32_t)g << 4) ^ tn7;
    }
    const uint32_t selA = tcd < 4 ? 0x6420u : 0x7531u, selB = tcd < 4 ? 0x7531u : 0x6420u;
    if (t0 < t1) {
      int tg = 0;
      auto convert = [&](int t) {
          const int s = t % (unsigned)VDK, vb = t % (unsigned)NVB;
          mb_wait((hdb + (uint32_t)offsetof(VHdr, full) + 8u * (uint32_t)(s)), (t / (unsigned)VDK) & 1);
          if (t >= NVB) mb_wait((hdb + (uint32_t)offsetof(VHdr, vfree) + 8u * (uint32_t)(vb)), ((t / (unsigned)NVB) + 1) & 1);
          const uint32_t vst = st0 + s * VSTAGE + VT * 128, vdst = v16b + vb * (2 * VT * 128);
          if constexpr (F8) {
            const uint32_t vtb = v16b + vb * (2 * VT8) + tdst;
            #pragma unroll
            for (int gg = 0; gg < GPW; ++gg) {
              #pragma unroll
              for (int cp = 0; cp < 4; ++cp) {
                uint32_t r0, r1, r2, r3;
                ldsm4t(vst + tsrc[gg] + (((uint32_t)(2 * cp) << 4) ^ tsw), r0, r1, r2, r3);
                const uint32_t w0 = prmt(r0, r1, selA), w1 = prmt(r0, r1, selB);
                const uint32_t w2 = prmt(r2, r3, selA), w3 = prmt(r2, r3, selB);
                stsm4((vtb + (uint32_t)((cp >> 1) * VT8 + (cp & 1) * 32 * 128)) | tgx[gg], w0, w1, w2, w3);
              }
            }
          } else {
          const int tau = tid;
          #pragma unroll
          for (int ch = 0; ch < 8; ++ch) {
            const uint4 x = lds128(vst + tau * 128 + ((ch ^ (tau & 7)) << 4));
            uint32_t w[8];
            e4m3x4_f16(x.x, w[0], w[1]); e4m3x4_f16(x.y, w[2], w[3]);
            e4m3x4_f16(x.z, w[4], w[5]); e4m3x4_f16(x.w, w[6], w[7]);
            const int hh = ch >> 2, i = ch & 3;
            const uint32_t d = vdst + hh * (VT * 128) + tau * 128;
            sts128(d + (((2 * i) ^ (tau & 7)) << 4), w[0], w[1], w[2], w[3]);
            sts128(d + (((2 * i + 1) ^ (tau & 7)) << 4), w[4], w[5], w[6], w[7]);
          }
          }
          fence_async();
          mb_arrive((hdb + (uint32_t)offsetof(VHdr, vready) + 8u * (uint32_t)(vb)));
        };
#ifdef VERIFY_D3
      constexpr int LA = 3;
#else
      constexpr int LA = VDK - 1;
#endif
      for (int b = bfirst; b < B && hd.pref[b] + hd.xph < t1; ++b) {
        const Seg sg = seg_of(hd, b, t0, t1);
        const int* ptb = p.page_table + (size_t)b * p.pt_stride;
        auto ld_pt = [&](int it) -> int {
          const int pos = sg.pos_s + it * VT + RPW * warp + (lane & (RPW - 1));
          return pos < sg.pos_e ? __ldg(ptb + (pos >> sh)) : 0;
        };
        auto issue = [&](int it, int e_pt) {
          const int t = tg + it, s = t % (unsigned)VDK;
          if (t >= VDK) mb_wait((hdb + (uint32_t)offsetof(VHdr, kfree) + 8u * (uint32_t)(s)), ((t / (unsigned)VDK) + 1) & 1);
          const uint32_t kst = st0 + s * VSTAGE, vst = kst + VT * 128;
          const int tp = sg.pos_s + it * VT;
          const int pl = tp + RPW * warp + (lane & (RPW - 1));
          const uint32_t o16 = (uint32_t)((e_pt << sh) + (pl & ((1 << sh) - 1))) * rb16 + hp8;
          const int lim = min(sg.pos_e, sg.seq) - (tp + RPW * warp + (lane >> 3));
          #pragma unroll
          for (int u = 0; u < RPW / 4; ++u) {
            const int r = RPW * warp + 4 * u + (lane >> 3), ch = lane & 7;
            const uint32_t e16 = __shfl_sync(0xffffffffu, o16, 4 * u + (lane >> 3));
            const int nb = (4 * u < lim) ? 16 : 0;
            const uint32_t off = r * 128 + ((ch ^ (r & 7)) << 4);
            const uint8_t* ka = madw16(e16, kb16);
            const uint8_t* va; asm("add.s64 %0, %1, %2;" : "=l"(va) : "l"(ka), "l"(dkv));
            cp_async16(kst + off, ka, nb);
            cp_async16(vst + off, va, nb);
          }
          cp_arrive(__shfl_sync(0xffffffffu, hdb + (uint32_t)offsetof(VHdr, full) + 8u * (uint32_t)(s), 0));
        };
        if constexpr (PTR) {
          const uint32_t ptw = recvo + (uint32_t)(warp * 32 + lane) * 4u;
          auto pt_cp = [&](int it) {
            const int pos = sg.pos_s + it * VT + RPW * warp + (lane & (RPW - 1));
            if (it < sg.ntile && pos < sg.pos_e)
              cp_async4(ptw + (uint32_t)(((tg + it) % PRING) * 1024), ptb + (pos >> sh), 4);
            cp_commit();
          };
          #pragma unroll 1
          for (int d = 0; d < PDP; ++d) pt_cp(d);
          #pragma unroll 1
          for (int i = 0; i < ntk_of<MODE>(sg); ++i) {
            cp_wait<PDP - 1>();
            int e_pt;
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(e_pt) : "r"(ptw + (uint32_t)(((tg + i) % PRING) * 1024)) : "memory");
            issue(i, e_pt);
            pt_cp(i + PDP);
            if (tg + i >= LA) convert(tg + i - LA);
          }
        } else {
        int ptr[PD];
        #pragma unroll
        for (int d = 0; d < PD; ++d) ptr[d] = ld_pt(d);
        #pragma unroll 1
        for (int i = 0; i < sg.ntile; ++i) {
          issue(i, ptr[0]);
          #pragma unroll
          for (int d = 0; d < PD - 1; ++d) ptr[d] = ptr[d + 1];
          ptr[PD - 1] = ld_pt(i + PD);
          if (tg + i >= LA) convert(tg + i - LA);
        }
        }
        tg += ntk_of<MODE>(sg);
      }
      for (int g = max(tg - LA, 0); g < tg; ++g) convert(g);
    }
    asm volatile("cp.async.wait_all;\n" ::: "memory");
    if (KC) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (MODE == 4) {
      asm volatile("griddepcontrol.wait;" ::: "memory");
      const int b = blockIdx.x / KC, part = blockIdx.x % KC, RPM = (RV + KC - 1) / KC;
      const int rb = part * RV / KC, re = (part + 1) * RV / KC;
      const float vsc = *p.v_scale;
      uint32_t gq[6];
      #pragma unroll
      for (int j = 0; j < 6; ++j) { const int ri = 8 + warp + 12 * j; gq[j] = (rb + ri < re) ? gate_ld(p, hp, b, rb + ri, lane) : 0u; }
      mb_wait((hdb + (uint32_t)offsetof(VHdr, rcv)), 0);
      #pragma unroll 1
      for (int j = 0; j < 6; ++j) {
        const int ri = 8 + warp + 12 * j, r = rb + ri;
        if (r >= re) break;
        const uint32_t gu = j == 0 ? gq[0] : j == 1 ? gq[1] : j == 2 ? gq[2] : j == 3 ? gq[3] : j == 4 ? gq[4] : gq[5];
        float mk[4], lk[4], ox[4], oy[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
          mk[k] = -INFINITY; lk[k] = 0.f; ox[k] = oy[k] = 0.f;
          if (k < KC) {
            const uint32_t so = (uint32_t)(k * RPM + ri);
            asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(mk[k]), "=f"(lk[k]) : "r"(recvml + so * 8u));
            asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(ox[k]), "=f"(oy[k]) : "r"(recvo + so * 256u + 8 * lane));
          }
        }
        float M = -INFINITY;
        #pragma unroll
        for (int k = 0; k < 4; ++k) M = fmaxf(M, mk[k]);
        float a0 = 0.f, a1 = 0.f, den = 0.f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float w = (mk[k] == -INFINITY) ? 0.f : ex2(mk[k] - M);
          a0 += w * ox[k]; a1 += w * oy[k]; den += w * lk[k];
        }
        finish_row(p, hp, b, r, a0, a1, den, lane, gu, vsc);
      }
    }
    return;
  }
  if constexpr (MODE == 2) asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(CNREG));
  const int ct = tid - NLDK;
  const int hk = __shfl_sync(0xffffffffu, ct >> 7, 0), wt = ct & 127, cw = __shfl_sync(0xffffffffu, wt >> 5, 0);
  sts128(ones + 16 * wt, 0x3C003C00u, 0x3C003C00u, 0x3C003C00u, 0x3C003C00u);
#ifdef VERIFY_D3
  if (F8) {
    for (int vb = wt >> 6; vb < NVB; vb += 2)
      sts128(v16b + (vb * 2 + hk) * VT8 + 8192 + 16 * (wt & 63), 0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
  }
#else
  if (F8)
    sts128(v16b + ((wt >> 6) * 2 + hk) * VT8 + 8192 + 16 * (wt & 63), 0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
#endif
  const int g = lane >> 2, q = lane & 3;
  VCo& co = *reinterpret_cast<VCo*>(dsm + VHDR_BYTES + hk * VCOB);
  const int wgbar = 3 + hk;
  const float qk_log2 = p.qk_log2 * (*p.k_scale);
  const float vsc = *p.v_scale;
  int ntot = 0;
  if (t0 < t1) {
    for (int b = bfirst; b < B && hd.pref[b] + hd.xph < t1; ++b) ntot += ntk_of<MODE>(seg_of(hd, b, t0, t1));
  }
  if (hk == 1 && ntot > 0) nbar_arrive(5, 256);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (KC) {
    const int bq = blockIdx.x / KC, part = blockIdx.x % KC;
    const int rb = part * RV / KC, re = (part + 1) * RV / KC;
    uint32_t gv[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int i = hk + 2 * (wt >> 5) + 8 * k;
      gv[k] = (rb + i < re) ? gate_ld(p, hp, bq, rb + i, lane) : 0u;
    }
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int i = hk + 2 * (wt >> 5) + 8 * k;
      if (rb + i < re) co.gate[(i >> 1) * 32 + lane] = gv[k];
    }
  }
  const uint32_t vnew = knew + 2048 + hk * 2048;
  float o[9][4], m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
  float lacc[2] = {0.f, 0.f};
  #pragma unroll
  for (int i = 0; i < 9; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
  if (t0 < t1 || KC) {
    int tg = 0;
    for (int b = bfirst; b < B && hd.pref[b] + hd.xph < t1; ++b) {
      const Seg sg = seg_of(hd, b, t0, t1);
      const int segid = c + b;
      float* po = p.part_o + ((size_t)hp * (U + B) + segid) * RV * 64;
      float2* pml = p.part_ml + ((size_t)hp * (U + B) + segid) * RV;
      const int j0 = max(sg.pos_s, sg.seq) - sg.seq, j1 = min(sg.pos_e, sg.seq + 8) - sg.seq;
      if (p.rope) {
        for (int t = wt; t < 256; t += 128) co.cs[t] = rope_cs(sg.seq + (t >> 5), p.inv_freq[t & 31]);
      }
      nbar(wgbar, 128);
      if (j1 > j0) {
        const int j = wt >> 4, d4 = 4 * (wt & 15), kvh = 2 * hp + hk;
        const bool act = j >= j0 && j < j1;
        const int trow = b * 8 + j;
        const __nv_bfloat16* base = p.qkv + (size_t)trow * p.qkv_stride;
        uint2 kk = make_uint2(0u, 0u), vv = make_uint2(0u, 0u);
        int64_t crow = 0;
        if (act) {
          kk = __ldcg(reinterpret_cast<const uint2*>(base + (p.Hq + kvh) * 64 + d4));
          vv = __ldcg(reinterpret_cast<const uint2*>(base + (p.Hq + p.Hkv + kvh) * 64 + d4));
          crow = p.cache_loc[trow];
        }
        const float ks = *p.k_scale, vs = *p.v_scale;
        const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kk);
        const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vv);
        float x0 = __low2float(k2[0]), x1 = __high2float(k2[0]), x2 = __low2float(k2[1]), x3 = __high2float(k2[1]);
        float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        ss += __shfl_xor_sync(0xffffffffu, ss, 8);
        const float rn = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
        x0 *= rn; x1 *= rn; x2 *= rn; x3 *= rn;
        if (p.rope) {
          const float2 c0 = co.cs[j * 32 + 2 * (wt & 15)], c1 = co.cs[j * 32 + 2 * (wt & 15) + 1];
          const float y0 = x0 * c0.x - x1 * c0.y, y1 = x0 * c0.y + x1 * c0.x;
          const float y2 = x2 * c1.x - x3 * c1.y, y3 = x2 * c1.y + x3 * c1.x;
          x0 = y0; x1 = y1; x2 = y2; x3 = y3;
        }
        uint32_t kb = pack4(x0 / ks, x1 / ks, x2 / ks, x3 / ks);
        uint32_t vb = pack4(__low2float(v2[0]) / vs, __high2float(v2[0]) / vs, __low2float(v2[1]) / vs,
                            __high2float(v2[1]) / vs);
        if (act) {
          *reinterpret_cast<uint32_t*>(p.k_cache + crow * p.row_bytes + kvh * 64 + d4) = kb;
          *reinterpret_cast<uint32_t*>(p.v_cache + crow * p.row_bytes + kvh * 64 + d4) = vb;
        } else {
          kb = 0u; vb = 0u;
        }
        uint32_t vlo, vhi;
        e4m3x4_f16(vb, vlo, vhi);
        {
          const int kbyte = 64 * hk + d4, vbyte = 2 * d4;
          const uint32_t ka = knew + j * 128 + (((kbyte >> 4) ^ (j & 7)) << 4) + (kbyte & 15);
          const uint32_t kz = knew + (8 + j) * 128 + (((kbyte >> 4) ^ ((8 + j) & 7)) << 4) + (kbyte & 15);
          const uint32_t va = vnew + j * 128 + (((vbyte >> 4) ^ (j & 7)) << 4) + (vbyte & 15);
          const uint32_t vz = vnew + (8 + j) * 128 + (((vbyte >> 4) ^ ((8 + j) & 7)) << 4) + (vbyte & 15);
          asm volatile("st.shared.b32 [%0], %1;" :: "r"(ka), "r"(kb) : "memory");
          asm volatile("st.shared.b32 [%0], %1;" :: "r"(kz), "r"(0u) : "memory");
          asm volatile("st.shared.v2.b32 [%0], {%1, %2};" :: "r"(va), "r"(vlo), "r"(vhi) : "memory");
          asm volatile("st.shared.v2.b32 [%0], {%1, %2};" :: "r"(vz), "r"(0u), "r"(0u) : "memory");
        }
        fence_async();
      }
#ifdef VERIFY_D3
      uint32_t qa[2][4];
#endif
      {
        const int r = wt >> 1, jq = 2 * (r >> 4) + ((r >> 3) & 1);
        q_row32(p, b * 8 + jq, 16 * hp + 8 * hk + (r & 7), jq, wt & 1, co.cs, qt, r, hk);
        fence_async();
        nbar(wgbar, 128);
#ifdef VERIFY_D3
        const int qw = wt >> 5, qg = (wt & 31) >> 2, qq = wt & 3, qr0 = 16 * qw + qg, qr1 = qr0 + 8;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          const int c0 = 4 * hk + 2 * ks;
          asm volatile("ld.shared.b32 %0, [%1];" : "=r"(qa[ks][0]) : "r"(qt + qr0 * 128 + ((c0 ^ (qr0 & 7)) << 4) + 4 * qq));
          asm volatile("ld.shared.b32 %0, [%1];" : "=r"(qa[ks][1]) : "r"(qt + qr1 * 128 + ((c0 ^ (qr1 & 7)) << 4) + 4 * qq));
          asm volatile("ld.shared.b32 %0, [%1];" : "=r"(qa[ks][2]) : "r"(qt + qr0 * 128 + (((c0 + 1) ^ (qr0 & 7)) << 4) + 4 * qq));
          asm volatile("ld.shared.b32 %0, [%1];" : "=r"(qa[ks][3]) : "r"(qt + qr1 * 128 + (((c0 + 1) ^ (qr1 & 7)) << 4) + 4 * qq));
        }
#endif
      }
      m[0] = m[1] = -INFINITY; l[0] = l[1] = 0.f; lacc[0] = lacc[1] = 0.f;
      #pragma unroll
      for (int i = 0; i < 9; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
#ifdef VERIFY_D3
      if constexpr (MODE == 2) {
        uint32_t ap[8][4];
        #pragma unroll
        for (int i = 0; i < 8; ++i) ap[i][0] = ap[i][1] = ap[i][2] = ap[i][3] = 0u;
        float sa[16][4], sb[16][4];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
          sa[i][0] = sa[i][1] = sa[i][2] = sa[i][3] = 0.f;
          sb[i][0] = sb[i][1] = sb[i][2] = sb[i][3] = 0.f;
        }
        const int tgu = __shfl_sync(0xffffffffu, tg, 0), ntu = __shfl_sync(0xffffffffu, (sg.ntile + 1) >> 1, 0);
        const int klim = min(sg.pos_e, sg.seq);
        bool full_ok = false;
        if (ntu > 0) {
          int it = 0;
          #pragma unroll 1
          do {
            const int t0 = tgu + 2 * it, t1 = t0 + 1, s0 = t0 % (unsigned)VDK, s1 = t1 % (unsigned)VDK;
            if (!full_ok) {
              mb_wait(D3_MB(full, s0), (t0 / (unsigned)VDK) & 1);
              mb_wait(D3_MB(full, s1), (t1 / (unsigned)VDK) & 1);
            }
            fence_async();
            uint64_t ka0, ka1, kb0, kb1, qd0, qd1;
            desc2(st0 + s0 * VSTAGE + 64 * hk, 2, ka0, ka1);
            desc2(st0 + s1 * VSTAGE + 64 * hk, 2, kb0, kb1);
            desc2(qt + 64 * hk, 2, qd0, qd1);
            fence_regs(sa); fence_regs(sb);
            wgmma_fence();
            wgmma_qk128_0(sa, qa[0][0], qa[0][1], qa[0][2], qa[0][3], ka0);
            wgmma_qk128(sa, qa[1][0], qa[1][1], qa[1][2], qa[1][3], ka1);
            wgmma_commit();
            wgmma_wait<0>();
            fence_regs(sa); fence_regs(o); fence_regs(ap); fence_regs(sb);
            wgmma_fence();
            wgmma_qk128_0(sb, qa[0][0], qa[0][1], qa[0][2], qa[0][3], kb0);
            wgmma_qk128(sb, qa[1][0], qa[1][1], qa[1][2], qa[1][3], kb1);
            wgmma_commit();
            lacc[0] += o[8][0]; lacc[1] += o[8][2];
            o[8][0] = o[8][1] = o[8][2] = o[8][3] = 0.f;
            if (it > 0) {
              __syncwarp();
              if (lane == 0) {
                mb_arrive(D3_MB(vfree, (t0 - 2) % (unsigned)NVB));
                mb_arrive(D3_MB(vfree, (t1 - 2) % (unsigned)NVB));
              }
            }
            const int va = t0 % (unsigned)NVB, vbb = t1 % (unsigned)NVB;
            const bool v_ok = mb_test(D3_MB(vready, va), (t0 / (unsigned)NVB) & 1) &&
                              mb_test(D3_MB(vready, vbb), (t1 / (unsigned)NVB) & 1);
            const int tp = sg.pos_s + 2 * it * VT;
            const bool edge = (tp + 2 * VT > klim) || (p.window && tp < sg.lo + 8);
            if (edge) {
              d3_mask(sa, klim - (tp + 2 * q));
              if (p.window && tp < sg.lo + 8) {
                const int L0 = sg.seq - p.window + 1 + 2 * cw - (tp + 2 * q);
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                  if (e < L0) sa[0][e] = -INFINITY;
                  if (e < L0 + 1) sa[0][2 + e] = -INFINITY;
                }
              }
            }
            float ra0, ra1;
            d3_rowmax(sa, ra0, ra1);
            wgmma_wait<0>();
            fence_regs(sb);
            __syncwarp();
            if (lane == 0) { mb_arrive(D3_MB(kfree, s0)); mb_arrive(D3_MB(kfree, s1)); }
            if (edge) d3_mask(sb, klim - (tp + VT + 2 * q));
            nbar(5 + hk, 256);
            full_ok = (it + 1 < ntu) && mb_test(D3_MB(full, (t0 + 2) % (unsigned)VDK), ((t0 + 2) / (unsigned)VDK) & 1) &&
                      mb_test(D3_MB(full, (t1 + 2) % (unsigned)VDK), ((t1 + 2) / (unsigned)VDK) & 1);
            float rb0 = -INFINITY, rb1 = -INFINITY, b0, b1;
            d3_rowmax(sb, rb0, rb1);
            d3_max_update(fmaxf(ra0, rb0), fmaxf(ra1, rb1), qk_log2, m, o, lacc, b0, b1);
            if (hk == 0 || (tgu >> 1) + it + 1 < (ntot >> 1))
              asm volatile("bar.arrive %2, 256;\n" : "+f"(b0), "+f"(b1) : "r"(6 - hk) : "memory");
            d3_exps(sa, qk_log2, b0, b1);
            d3_exps(sb, qk_log2, b0, b1);
            d3_pack(sa, &ap[0]);
            d3_pack(sb, &ap[4]);
            const uint32_t vta = v16b + va * (2 * VT8) + hk * VT8, vtb = v16b + vbb * (2 * VT8) + hk * VT8;
            uint64_t vd[8];
            desc2(vta, 2, vd[0], vd[1]);
            desc2(vta + 64, 2, vd[2], vd[3]);
            desc2(vtb, 2, vd[4], vd[5]);
            desc2(vtb + 64, 2, vd[6], vd[7]);
            if (!v_ok) {
              mb_wait(D3_MB(vready, va), (t0 / (unsigned)NVB) & 1);
              mb_wait(D3_MB(vready, vbb), (t1 / (unsigned)NVB) & 1);
            }
            fence_regs(o); fence_regs(ap);
            wgmma_fence();
            #pragma unroll
            for (int j = 0; j < 8; ++j) wgmma_pv72e(o, ap[j][0], ap[j][1], ap[j][2], ap[j][3], vd[j]);
            wgmma_commit();
            fence_regs(o);
          } while (++it < ntu);
          wgmma_wait<0>();
          fence_regs(o); fence_regs(ap);
          __syncwarp();
          if (lane == 0) {
            mb_arrive(D3_MB(vfree, (tgu + 2 * ntu - 2) % (unsigned)NVB));
            mb_arrive(D3_MB(vfree, (tgu + 2 * ntu - 1) % (unsigned)NVB));
          }
        }
      } else {
#endif
      uint32_t ap[F8 ? 4 : 8][4];
      #pragma unroll
      for (int i = 0; i < (F8 ? 4 : 8); ++i) ap[i][0] = ap[i][1] = ap[i][2] = ap[i][3] = 0u;
      const int qp0 = sg.seq + 2 * cw, qp1 = qp0 + 1;
      const int tgu = __shfl_sync(0xffffffffu, tg, 0), ntu = __shfl_sync(0xffffffffu, sg.ntile, 0);
      float sc[16][4];
      #pragma unroll
      for (int i = 0; i < 16; ++i) sc[i][0] = sc[i][1] = sc[i][2] = sc[i][3] = 0.f;
      bool full_ok = false;
      #pragma unroll 1
      for (int it = 0; it < ntu; ++it) {
        const int t = tgu + it, s = t % (unsigned)VDK;
        if (!full_ok) mb_wait((hdb + (uint32_t)offsetof(VHdr, full) + 8u * (uint32_t)(s)), (t / (unsigned)VDK) & 1);
        fence_async();
        const uint32_t kst = st0 + s * VSTAGE, vst = kst + VT * 128;
        uint64_t kd0, kd1, qd0, qd1;
        desc2(kst + 64 * hk, 2, kd0, kd1);
        desc2(qt + 64 * hk, 2, qd0, qd1);
        fence_regs(sc);
        wgmma_fence();
#ifdef VERIFY_D3
        wgmma_qk128_0(sc, qa[0][0], qa[0][1], qa[0][2], qa[0][3], kd0);
        wgmma_qk128(sc, qa[1][0], qa[1][1], qa[1][2], qa[1][3], kd1);
#else
        wgmma_qk128ss_z(sc, qd0, kd0);
        wgmma_qk128ss(sc, qd1, kd1);
#endif
        wgmma_commit();
        wgmma_wait<0>();
        fence_regs(sc); fence_regs(o); fence_regs(ap);
        if constexpr (F8) {
          lacc[0] += o[8][0]; lacc[1] += o[8][2];
          o[8][0] = o[8][1] = o[8][2] = o[8][3] = 0.f;
        }
        if (it > 0) {
          __syncwarp();
          if (lane == 0) mb_arrive((hdb + (uint32_t)offsetof(VHdr, vfree) + 8u * (uint32_t)((t - 1) % (unsigned)NVB)));
        }
        const int vb0 = t % (unsigned)NVB;
        const bool v_ok = mb_test((hdb + (uint32_t)offsetof(VHdr, vready) + 8u * (uint32_t)(vb0)), (t / (unsigned)NVB) & 1);
        __syncwarp();
        if (lane == 0) mb_arrive((hdb + (uint32_t)offsetof(VHdr, kfree) + 8u * (uint32_t)(s)));
        const int tp = sg.pos_s + it * VT;
        const bool edge = (tp + VT > sg.pos_e) || (tp + VT > sg.seq) || (p.window && tp < sg.lo + 8);
        if (edge) {
          const int base = tp + 2 * q;
          const int H = min(sg.pos_e, sg.seq) - base;
          #pragma unroll
          for (int nt = 0; nt < 16; ++nt) {
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
              if (8 * nt + e >= H) { sc[nt][e] = -INFINITY; sc[nt][2 + e] = -INFINITY; }
            }
          }
          if (p.window && tp < sg.lo + 8) {
            const int L0 = sg.seq - p.window + 1 + 2 * cw - base;
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
              if (e < L0) sc[0][e] = -INFINITY;
              if (e < L0 + 1) sc[0][2 + e] = -INFINITY;
            }
          }
        }
        nbar(5 + hk, 256);
        {
          const int tn = t + 1;
          full_ok = (it + 1 < ntu) &&
                    mb_test((hdb + (uint32_t)offsetof(VHdr, full) + 8u * (uint32_t)(tn % (unsigned)VDK)), (tn / (unsigned)VDK) & 1);
        }
        softmax_rows<16, F8>(sc, qk_log2, m, o, -1, F8 ? lacc : nullptr);
        if (hk == 0 || tg + it + 1 < ntot) nbar_arrive(6 - hk, 256);
        const int vb = t % (unsigned)NVB;
        if constexpr (F8) {
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            ap[j][0] = pack4(sc[4 * j][0], sc[4 * j][1], sc[4 * j + 1][0], sc[4 * j + 1][1]);
            ap[j][1] = pack4(sc[4 * j][2], sc[4 * j][3], sc[4 * j + 1][2], sc[4 * j + 1][3]);
            ap[j][2] = pack4(sc[4 * j + 2][0], sc[4 * j + 2][1], sc[4 * j + 3][0], sc[4 * j + 3][1]);
            ap[j][3] = pack4(sc[4 * j + 2][2], sc[4 * j + 2][3], sc[4 * j + 3][2], sc[4 * j + 3][3]);
          }
          const uint32_t vt = v16b + vb * (2 * VT8) + hk * VT8;
          uint64_t vd[4];
          desc2(vt, 2, vd[0], vd[1]);
          desc2(vt + 64, 2, vd[2], vd[3]);
          if (!v_ok) mb_wait((hdb + (uint32_t)offsetof(VHdr, vready) + 8u * (uint32_t)(vb)), (t / (unsigned)NVB) & 1);
          fence_regs(o); fence_regs(ap);
          wgmma_fence();
          #pragma unroll
          for (int j = 0; j < 4; ++j) wgmma_pv72e(o, ap[j][0], ap[j][1], ap[j][2], ap[j][3], vd[j]);
        } else {
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          ap[ks][0] = pack_h2(sc[2 * ks][0], sc[2 * ks][1]);
          ap[ks][1] = pack_h2(sc[2 * ks][2], sc[2 * ks][3]);
          ap[ks][2] = pack_h2(sc[2 * ks + 1][0], sc[2 * ks + 1][1]);
          ap[ks][3] = pack_h2(sc[2 * ks + 1][2], sc[2 * ks + 1][3]);
        }
        const uint32_t v16 = v16b + vb * (2 * VT * 128) + hk * (VT * 128);
        uint64_t vd[8];
        desc4v(v16, ones, vd[0], vd[1], vd[2], vd[3]);
        desc4v(v16 + 4 * 2048, ones, vd[4], vd[5], vd[6], vd[7]);
        if (!v_ok) mb_wait((hdb + (uint32_t)offsetof(VHdr, vready) + 8u * (uint32_t)(vb)), (t / (unsigned)NVB) & 1);
        fence_regs(o); fence_regs(ap);
        wgmma_fence();
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) wgmma_pv72(o, ap[ks][0], ap[ks][1], ap[ks][2], ap[ks][3], vd[ks]);
        }
        wgmma_commit();
        fence_regs(o);
      }
      wgmma_wait<0>();
      fence_regs(o); fence_regs(ap);
      if (sg.ntile > 0) {
        __syncwarp();
        if (lane == 0) mb_arrive((hdb + (uint32_t)offsetof(VHdr, vfree) + 8u * (uint32_t)((tg + sg.ntile - 1) % (unsigned)NVB)));
      }
#ifdef VERIFY_D3
      }
#endif
      if (j1 > j0) {
        nbar(wgbar, 128);
        uint64_t nd0, nd1, qd0, qd1, vn0, vn1, vn2, vn3;
        desc2(knew + 64 * hk, 2, nd0, nd1);
        desc2(qt + 64 * hk, 2, qd0, qd1);
        desc4v(vnew, ones, vn0, vn1, vn2, vn3);
        float sn[2][4];
        fence_regs(o);
        wgmma_fence();
#ifdef VERIFY_D3
        wgmma_qk16_0(sn, qa[0][0], qa[0][1], qa[0][2], qa[0][3], nd0);
        wgmma_qk16(sn, qa[1][0], qa[1][1], qa[1][2], qa[1][3], nd1);
#else
        wgmma_qk16ss_0(sn, qd0, nd0);
        wgmma_qk16ss(sn, qd1, nd1);
#endif
        wgmma_commit();
        wgmma_wait<0>();
        fence_regs(sn);
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          #pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int jp = 8 * nt + 2 * q + e;
            const bool ok = jp >= j0 && jp < j1;
            if (!(ok && jp <= 2 * cw)) sn[nt][e] = -INFINITY;
            if (!(ok && jp <= 2 * cw + 1)) sn[nt][2 + e] = -INFINITY;
          }
        }
        softmax_rows(sn, qk_log2, m, o, -1, F8 ? lacc : nullptr);
        const uint32_t pa0 = pack_h2(sn[0][0], sn[0][1]), pa1 = pack_h2(sn[0][2], sn[0][3]);
        const uint32_t pa2 = pack_h2(sn[1][0], sn[1][1]), pa3 = pack_h2(sn[1][2], sn[1][3]);
        fence_regs(o);
        wgmma_fence();
        wgmma_pv72(o, pa0, pa1, pa2, pa3, vn0);
        wgmma_commit();
        wgmma_wait<0>();
        fence_regs(o);
      }
      l[0] = o[8][0]; l[1] = o[8][2];
      if (F8) { l[0] += lacc[0]; l[1] += lacc[1]; }
      const int r0 = (2 * cw) * 16 + 8 * hk + g, r1 = r0 + 16;
      if (KC) {
        tg += ntk_of<MODE>(sg);
        continue;
      }
      #pragma unroll
      for (int jn = 0; jn < 8; ++jn) {
        const int d = 8 * jn + 2 * q;
        *reinterpret_cast<float2*>(po + r0 * 64 + d) = make_float2(o[jn][0], o[jn][1]);
        *reinterpret_cast<float2*>(po + r1 * 64 + d) = make_float2(o[jn][2], o[jn][3]);
      }
      if (q == 0) { pml[r0] = make_float2(m[0], l[0]); pml[r1] = make_float2(m[1], l[1]); }
      nbar(2, 256);
      if (ct == 0) {
        __threadfence();
        atomicAdd(p.cnt + hp * B + b, 1);
      }
#ifdef VERIFY_D3
      tg += ntk_of<MODE>(sg);
#else
      tg += sg.ntile;
#endif
    }
    if (KC) {
      const int b = blockIdx.x / KC, part = blockIdx.x % KC, cwarp = ct >> 5;
      const int RPM = (RV + KC - 1) / KC;
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
      #pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const int r = (2 * cw + rr) * 16 + 8 * hk + g;
        const int owner = ((r + 1) * KC - 1) / RV, rbo = owner * RV / KC;
        const uint32_t sl = (uint32_t)(part * RPM + (r - rbo));
        uint32_t ro, rml, rmb;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ro) : "r"(recvo + sl * 256u), "r"(owner));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rml) : "r"(recvml + sl * 8u), "r"(owner));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rmb) : "r"(hdb + (uint32_t)offsetof(VHdr, rcv)), "r"(owner));
        #pragma unroll
        for (int jp = 0; jp < 8; jp += 2) {
          const float x0 = o[jp][2 * rr], x1 = o[jp][2 * rr + 1], y0 = o[jp + 1][2 * rr], y1 = o[jp + 1][2 * rr + 1];
          const float s0 = (q & 1) ? x0 : y0, s1 = (q & 1) ? x1 : y1;
          const float r0 = __shfl_xor_sync(0xffffffffu, s0, 1), r1 = __shfl_xor_sync(0xffffffffu, s1, 1);
          const int jn = (q & 1) ? jp + 1 : jp, d = 8 * jn + 2 * (q & 2);
          const float v0 = (q & 1) ? r0 : x0, v1 = (q & 1) ? r1 : x1, v2 = (q & 1) ? y0 : r0, v3 = (q & 1) ? y1 : r1;
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                       :: "r"(ro + d * 4), "r"(__float_as_uint(v0)), "r"(__float_as_uint(v1)), "r"(__float_as_uint(v2)),
                          "r"(__float_as_uint(v3)), "r"(rmb) : "memory");
        }
        if (q == 0)
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
                       :: "r"(rml), "r"(__float_as_uint(m[rr])), "r"(__float_as_uint(l[rr])), "r"(rmb) : "memory");
      }
      const int rb = part * RV / KC, re = (part + 1) * RV / KC;
      nbar(2, 256);
      mb_wait((hdb + (uint32_t)offsetof(VHdr, rcv)), 0);
      if (MODE == 4) {
        #pragma unroll 1
        for (int j = 0; j < 6; ++j) {
          const int ri = cwarp + 12 * j, r = rb + ri;
          if (r >= re) break;
          const uint32_t gu = reinterpret_cast<const VCo*>(dsm + VHDR_BYTES + (ri & 1) * VCO_BYTES)->gate[(ri >> 1) * 32 + lane];
          float mk[4], lk[4], ox[4], oy[4];
          #pragma unroll
          for (int k = 0; k < 4; ++k) {
            mk[k] = -INFINITY; lk[k] = 0.f; ox[k] = oy[k] = 0.f;
            if (k < KC) {
              const uint32_t so = (uint32_t)(k * RPM + ri);
              asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(mk[k]), "=f"(lk[k]) : "r"(recvml + so * 8u));
              asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(ox[k]), "=f"(oy[k]) : "r"(recvo + so * 256u + 8 * lane));
            }
          }
          float M = -INFINITY;
          #pragma unroll
          for (int k = 0; k < 4; ++k) M = fmaxf(M, mk[k]);
          float a0 = 0.f, a1 = 0.f, den = 0.f;
          #pragma unroll
          for (int k = 0; k < 4; ++k) {
            const float w = (mk[k] == -INFINITY) ? 0.f : ex2(mk[k] - M);
            a0 += w * ox[k]; a1 += w * oy[k]; den += w * lk[k];
          }
          finish_row(p, hp, b, r, a0, a1, den, lane, gu, vsc);
        }
        return;
      }
      #pragma unroll 1
      for (int i = 0; i < 16; i += 2) {
        if (rb + cwarp + 8 * i >= re) break;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int ri = cwarp + 8 * (i + h), r = rb + ri;
          if (h == 0 || r < re) {
            const uint32_t gu = reinterpret_cast<const VCo*>(dsm + VHDR_BYTES + (ri & 1) * VCO_BYTES)->gate[(ri >> 1) * 32 + lane];
            float mk[8], lk[8], ox[8], oy[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
              mk[k] = -INFINITY; lk[k] = 0.f; ox[k] = oy[k] = 0.f;
              if (k < KC) {
                const uint32_t so = (uint32_t)(k * RPM + ri);
                asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(mk[k]), "=f"(lk[k]) : "r"(recvml + so * 8u));
                asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(ox[k]), "=f"(oy[k]) : "r"(recvo + so * 256u + 8 * lane));
              }
            }
            float M = -INFINITY;
            #pragma unroll
            for (int k = 0; k < 8; ++k) M = fmaxf(M, mk[k]);
            float a0 = 0.f, a1 = 0.f, den = 0.f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
              const float w = (mk[k] == -INFINITY) ? 0.f : ex2(mk[k] - M);
              a0 += w * ox[k]; a1 += w * oy[k]; den += w * lk[k];
            }
            finish_row(p, hp, b, r, a0, a1, den, lane, gu, vsc);
          }
        }
      }
      return;
    }
    float* scratch = reinterpret_cast<float*>(dsm + (v16b - d0));
    const int cwarp = ct >> 5;
    for (int b = bfirst; b < B && hd.pref[b] + hd.xph < t1; ++b) {
      const int x0 = hd.pref[b];
      int nseg, k, clo = 0, ncomb;
      if (dense) {
        clo = (int)(((long long)(x0 + hd.xph + 1) * U - 1) / N);
        const int chi = (int)(((long long)hd.pref[b + 1] * U - 1) / N);
        nseg = chi - clo + 1; k = c - clo;
        ncomb = nseg;
        if (MODE == 2 && chi > clo && (int)((long long)(chi + 1) * N / U) > hd.pref[b + 1] + hd.xph) ncomb = nseg - 1;
      } else { nseg = hd.pref[b + 1] - x0; k = t0 - x0; ncomb = nseg; }
      const int nco = min(ncomb, RV);
      if (k >= nco) continue;
      int* cntb = p.cnt + hp * B + b;
      int* doneb = p.cnt + (p.HP + hp) * B + b;
      int dold = 0;
      if (ct == 0) {
        while (ld_relaxed(cntb) < nseg) { }
        (void)ld_acquire(cntb);
        dold = atomicAdd(doneb, 1);
      }
      nbar(2, 256);
      auto rows = [&]() {
      const int nr = (k < RV) ? (RV - k + ncomb - 1) / ncomb : 0;
      const int P = (nr >= 8 || nr == 0) ? 1 : 8 / nr;
      const int items = nr * P;
      const size_t sbase = (size_t)hp * (U + B) + b;
      auto fastp = [&](auto RT, auto ST) {
        constexpr int R = decltype(RT)::value, S = decltype(ST)::value;
        for (int i0 = cwarp; i0 < nr; i0 += 8 * R) {
          float2 ml[R][S], ov[R][S];
          uint32_t gu[R];
          #pragma unroll
          for (int u = 0; u < R; ++u) {
            const int ri = i0 + 8 * u, r = k + ri * ncomb;
            const bool ok = ri < nr;
            gu[u] = ok ? gate_ld(p, hp, b, r, lane) : 0u;
            #pragma unroll
            for (int t = 0; t < S; ++t) {
              ml[u][t] = make_float2(-INFINITY, 0.f); ov[u][t] = make_float2(0.f, 0.f);
              if (ok && t < nseg) {
                const size_t sidx = sbase + clo + t;
                ml[u][t] = __ldcg(p.part_ml + sidx * RV + r);
                ov[u][t] = __ldcg(reinterpret_cast<const float2*>(p.part_o + (sidx * RV + r) * 64) + lane);
              }
            }
          }
          #pragma unroll
          for (int u = 0; u < R; ++u) {
            const int ri = i0 + 8 * u, r = k + ri * ncomb;
            if (ri < nr) {
              float M = -INFINITY;
              #pragma unroll
              for (int t = 0; t < S; ++t) M = fmaxf(M, ml[u][t].x);
              float a0 = 0.f, a1 = 0.f, den = 0.f;
              #pragma unroll
              for (int t = 0; t < S; ++t) {
                const float w = (ml[u][t].x == -INFINITY) ? 0.f : ex2(ml[u][t].x - M);
                a0 += w * ov[u][t].x; a1 += w * ov[u][t].y; den += w * ml[u][t].y;
              }
              finish_row(p, hp, b, r, a0, a1, den, lane, gu[u], vsc);
            }
          }
        }
      };
      if (MODE == 2 && dense && P == 1 && nseg <= 6) { fastp(std::integral_constant<int, 4>{}, std::integral_constant<int, 6>{}); return; }
      if (MODE == 2 && dense && P == 1 && nseg <= 12) { fastp(std::integral_constant<int, 2>{}, std::integral_constant<int, 12>{}); return; }
      const uint32_t gpre = (P > 1 && cwarp < nr) ? gate_ld(p, hp, b, k + cwarp * ncomb, lane) : 0u;
      if (MODE == 1 && dense && nr == 1) {
        const int h = 2 * cwarp + (lane >> 4), l16 = lane & 15, r = k;
        float Mh = -INFINITY, dh = 0.f;
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int tq = h; tq < nseg; tq += 16 * 9) {
          float2 ml[9];
          float4 ov[9];
          #pragma unroll
          for (int u = 0; u < 9; ++u) {
            const int t = tq + 16 * u;
            ml[u] = make_float2(-INFINITY, 0.f); ov[u] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (t < nseg) {
              const size_t sidx = sbase + clo + t;
              ml[u] = __ldcg(p.part_ml + sidx * RV + r);
              ov[u] = __ldcg(reinterpret_cast<const float4*>(p.part_o + (sidx * RV + r) * 64) + l16);
            }
          }
          float Mn = Mh;
          #pragma unroll
          for (int u = 0; u < 9; ++u) Mn = fmaxf(Mn, ml[u].x);
          if (Mn > Mh) {
            const float s = (Mh == -INFINITY) ? 0.f : ex2(Mh - Mn);
            acc.x *= s; acc.y *= s; acc.z *= s; acc.w *= s; dh *= s; Mh = Mn;
          }
          #pragma unroll
          for (int u = 0; u < 9; ++u) {
            const float w = (ml[u].x == -INFINITY) ? 0.f : ex2(ml[u].x - Mh);
            acc.x += w * ov[u].x; acc.y += w * ov[u].y; acc.z += w * ov[u].z; acc.w += w * ov[u].w;
            dh += w * ml[u].y;
          }
        }
        float* sh16 = scratch + h * 68;
        *reinterpret_cast<float4*>(sh16 + 4 * l16) = acc;
        if (l16 == 0) { sh16[64] = Mh; sh16[65] = dh; }
        nbar(2, 256);
        if (cwarp == 0) {
          float M = -INFINITY;
          #pragma unroll
          for (int j = 0; j < 16; ++j) M = fmaxf(M, scratch[j * 68 + 64]);
          float a0 = 0.f, a1 = 0.f, den = 0.f;
          #pragma unroll
          for (int j = 0; j < 16; ++j) {
            const float mj = scratch[j * 68 + 64];
            const float w = (mj == -INFINITY) ? 0.f : ex2(mj - M);
            const float2 x = *reinterpret_cast<const float2*>(scratch + j * 68 + 2 * lane);
            a0 += w * x.x; a1 += w * x.y; den += w * scratch[j * 68 + 65];
          }
          finish_row(p, hp, b, r, a0, a1, den, lane, gpre, vsc);
        }
        nbar(2, 256);
        return;
      }
      for (int it = cwarp; it < items; it += 8) {
        const int ri = it / P, pc = it % P, r = k + ri * ncomb;
        const int tb = pc * nseg / P, te = (pc + 1) * nseg / P;
        const uint32_t gu = (P == 1) ? gate_ld(p, hp, b, r, lane) : 0u;
        float M = -INFINITY;
        for (int t = tb + lane; t < te; t += 32) {
          const int cc = dense ? clo + t : (int)(((long long)(x0 + t + 1) * U - 1) / N);
          M = fmaxf(M, __ldcg(p.part_ml + (sbase + cc) * RV + r).x);
        }
        M = warp_max(M);
        float a0 = 0.f, a1 = 0.f, den = 0.f;
        for (int t8 = tb; t8 < te; t8 += 8) {
          float2 ml[8], ov[8];
          #pragma unroll
          for (int u = 0; u < 8; ++u) {
            ml[u] = make_float2(-INFINITY, 0.f); ov[u] = make_float2(0.f, 0.f);
            if (t8 + u < te) {
              const int t = t8 + u;
              const int cc = dense ? clo + t : (int)(((long long)(x0 + t + 1) * U - 1) / N);
              const size_t sidx = sbase + cc;
              ml[u] = __ldcg(p.part_ml + sidx * RV + r);
              ov[u] = __ldcg(reinterpret_cast<const float2*>(p.part_o + (sidx * RV + r) * 64) + lane);
            }
          }
          #pragma unroll
          for (int u = 0; u < 8; ++u) {
            const float w = (ml[u].x == -INFINITY) ? 0.f : ex2(ml[u].x - M);
            a0 += w * ov[u].x; a1 += w * ov[u].y; den += w * ml[u].y;
          }
        }
        if (P == 1) {
          finish_row(p, hp, b, r, a0, a1, den, lane, gu, vsc);
        } else {
          float* sc = scratch + it * 68;
          sc[2 * lane] = a0; sc[2 * lane + 1] = a1;
          if (lane == 0) { sc[64] = M; sc[65] = den; }
        }
      }
      if (P > 1) {
        nbar(2, 256);
        for (int ri = cwarp; ri < nr; ri += 8) {
          const uint32_t gu = (ri == cwarp) ? gpre : gate_ld(p, hp, b, k + ri * ncomb, lane);
          float M = -INFINITY;
          for (int pc = 0; pc < P; ++pc) M = fmaxf(M, scratch[(ri * P + pc) * 68 + 64]);
          float a0 = 0.f, a1 = 0.f, den = 0.f;
          for (int pc = 0; pc < P; ++pc) {
            const float* sc = scratch + (ri * P + pc) * 68;
            const float w = (sc[64] == -INFINITY) ? 0.f : ex2(sc[64] - M);
            a0 += w * sc[2 * lane]; a1 += w * sc[2 * lane + 1]; den += w * sc[65];
          }
          finish_row(p, hp, b, k + ri * ncomb, a0, a1, den, lane, gu, vsc);
        }
        nbar(2, 256);
      }
      };
      rows();
      if (ct == 0 && dold == nco - 1) {
        asm volatile("st.relaxed.gpu.global.b32 [%0], %1;" :: "l"(cntb), "r"(0) : "memory");
        asm volatile("st.relaxed.gpu.global.b32 [%0], %1;" :: "l"(doneb), "r"(0) : "memory");
      }
    }
  }
}
}  // namespace
using namespace okc_dl_attn_verify;
static int vsmem_f8() { return VHDR_BYTES + 2 * 2048 + 1024 + 8192 + VD2 * VSTAGE + NVB * 2 * VT8 + 4 * 2048 + PRING * 1024; }
#ifndef VERIFY_D3
static int vsmem_cl() { return VHDR_BYTES + 2 * VCO_BYTES + 1024 + 8192 + VDC * VSTAGE + NVB * 2 * VT * 128 + 4 * 2048 + RCVS * 264; }
// vkernel<4>: clusters of up to 4 CTAs; vkernel<0>: 5 to 8.
static void* cluster_kernel(int64_t kc) { return kc <= 4 ? (void*)vkernel<4> : (void*)vkernel<0>; }
// Clusters of kc CTAs that fit on the GPU at once.
int64_t max_clusters(int64_t kc) {
  const int smem = vsmem_cl();
  cudaFuncSetAttribute(cluster_kernel(kc), cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(kc * 16), 1, 1); cfg.blockDim = dim3(VTHR); cfg.dynamicSmemBytes = smem;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = (unsigned)kc; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  int n = 0;
  if (cudaOccupancyMaxActiveClusters(&n, cluster_kernel(kc), &cfg) != cudaSuccess) { cudaGetLastError(); return 0; }
  return n;
}
#endif
// KC > 0: clusters of KC CTAs per (request, KV pair); KC == 0: G CTAs per KV pair over the flattened batch (MODE 2,
// batch >= 2), xph = tokens a CTA prefetches across a request boundary. The VERIFY_D3 build has only MODE 2.
void verify_forward(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor page_table,
                    torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
                    torch::Tensor inv_freq, torch::Tensor out, torch::Tensor part_o, torch::Tensor part_ml,
                    torch::Tensor cnt, int64_t B, int64_t Hq, int64_t Hkv, int64_t page_size,
                    int64_t window, int64_t rope, int64_t G, int64_t KC, double qk_log2, int64_t pdl, int64_t xph) {
  Params prm;
  prm.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  prm.qkv_stride = (int)qkv.size(-1);
  prm.seq_lens = seq_lens.data_ptr<int>();
  prm.cache_loc = cache_loc.data_ptr<int64_t>();
  prm.page_table = page_table.data_ptr<int>();
  prm.pt_stride = (int)page_table.size(1);
  prm.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  prm.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  prm.row_bytes = (int)(Hkv * 64);
  prm.k_scale = k_scale.data_ptr<float>();
  prm.v_scale = v_scale.data_ptr<float>();
  prm.inv_freq = inv_freq.data_ptr<float>();
  prm.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  prm.part_o = part_o.data_ptr<float>();
  prm.part_ml = reinterpret_cast<float2*>(part_ml.data_ptr<float>());
  prm.cnt = cnt.data_ptr<int>();
  prm.B = (int)B; prm.Hq = (int)Hq; prm.Hkv = (int)Hkv; prm.HP = (int)(Hkv / 2);
  int sh = 0; while ((1 << sh) < page_size) ++sh;
  prm.page_shift = sh;
  prm.window = (int)window; prm.rope = (int)rope; prm.G = (int)G; prm.KC = (int)KC;
  prm.xph = (int)xph;
  prm.qk_log2 = (float)qk_log2;
  prm.trace = nullptr;
#ifdef VERIFY_D3
  TORCH_CHECK(KC == 0 && B >= 2, "D3 verify extension: flattened B >= 2 (MODE 2) only");
  const int smem = vsmem_f8();
  void* kfn = (void*)vkernel<2>;
#else
  TORCH_CHECK(KC || B >= 2, "batch 1 verify runs the b1 / keell0renz kernels");
  const int smem = KC ? vsmem_cl() : vsmem_f8();
  void* kfn = KC ? cluster_kernel(KC) : (void*)vkernel<2>;
#endif
  cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(prm.G, prm.HP);
  cfg.blockDim = dim3(KC ? VTHR : NLDW2 * 32 + 256);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[2];
  int na = 0;
  if (KC) {
    at[na].id = cudaLaunchAttributeClusterDimension;
    at[na].val.clusterDim.x = (unsigned)KC; at[na].val.clusterDim.y = 1; at[na].val.clusterDim.z = 1;
    ++na;
  }
  if (pdl) {
    at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[na].val.programmaticStreamSerializationAllowed = 1;
    ++na;
  }
  cfg.attrs = at; cfg.numAttrs = na;
  void* args[1] = {(void*)&prm};
  C10_CUDA_CHECK(cudaLaunchKernelExC(&cfg, kfn, args));
}
"""

_VERIFY_CPP_SRC = r"""
#include <torch/extension.h>
void verify_forward(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor page_table,
                    torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
                    torch::Tensor inv_freq, torch::Tensor out, torch::Tensor part_o, torch::Tensor part_ml,
                    torch::Tensor cnt, int64_t B, int64_t Hq, int64_t Hkv, int64_t page_size,
                    int64_t window, int64_t rope, int64_t G, int64_t KC, double qk_log2, int64_t pdl, int64_t xph);
"""

# ---- full layers at batch 1 / 16 / 32: the keell0renz / vjeux kernel ----
# https://github.com/keell0renz/muse-open-kernel-challenge (Apache-2.0, (c) keell0renz; it contains vjeux/okc-2026 and Madhavan113/ParadigmKernelChallenge code, Apache-2.0)
# Portions adapted from https://github.com/keell0renz/muse-open-kernel-challenge (Apache-2.0, (c) keell0renz); modified (extension names, module-level names prefixed _kl_; the ZhimaoL/sglang verify kernels removed).
# + keell0renz stack [bulk]: TMA bulk-reduction merge (cp.reduce.async.bulk) + 72-float workspace rows for the q_len-1 per-request kernels that are not one-tile builds (Madhavan113/ParadigmKernelChallenge c0f3460 dab77b3 012d92b, Apache-2.0)
# + ZhimaoL/sglang okc/x-vfgpdl okc_patch/_cuda_src_wst.py, _cuda_src_vfg.py (Apache-2.0)
# Based on github.com/vjeux/okc-2026 muse_attention_decode.py (Apache-2.0). Copied for the OKC starting point.
# Changes here: the host code below replaces the port's Python wrapper (full layers only: no clusters, no fallback);
# the CUDA source is the port's with the cluster launch mode (MODE 2) and the debug-timestamp argument removed.
# Design: one CTA per (request, KV pair, split) streams 64-key FP8 tiles through a cp.async / TMA pipeline; splits
# merge with FP32 atomics after rescaling to a fixed reference (QK-norm bounds the logits); the last CTA (or, with the
# cooperative finalize, every CTA for a slice of the rows) normalizes, gates, writes the output and zeroes the
# workspace. q_len 8 computes PV as an FP8 wgmma (P in E4M3, as SGLang's FA3 FP8 path).
_KL_CUDA_SRC = r"""

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <type_traits>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda.h>
#include <stdint.h>

namespace {

__device__ __noinline__ void spin_fail() { __trap(); }   // (out of line: keeps the trap off the polling loop's code)
#define SPIN_T0 unsigned _spin_n = 0   /* (an iteration count: a %globaltimer read per poll slowed the coop barriers ~1%) */
#define SPIN_CHECK do { if (++_spin_n > (1u << 24)) spin_fail(); } while (0)   /* (>= 2^24 global polls: seconds) */
template <int L, bool F>
struct Cfg {
  static constexpr int NT = (L == 1) ? 128 : 256;   // consumer threads per CTA
  // flat kernel on sm_90: one extra producer warp issues every K/V copy (warp specialization), so the
  // consumers never stall in cp.async issue; the stages are handed over with mbarriers
  static constexpr bool WS = F;
  static constexpr int NP = WS ? 128 : 0;   // producer threads
  static constexpr int NTX = NT + NP;                     // threads per CTA
  static constexpr int MINB = 2;   // CTAs per SM the registers must allow
  // setmaxnreg split of the CTA's registers (launch: 65536 / (MINB * NTX), rounded down to 8)
  static constexpr int BASEREGS = (65536 / (2 * NTX)) / 8 * 8 > 255 ? 248 : (65536 / (2 * NTX)) / 8 * 8;
  static constexpr int PREGS = (L == 1) ? 56 : 32;
  static constexpr int CREGS = ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8 > 248
                                   ? 248 : ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8;
  // cp.async pipeline depth (64-key tiles): deep for the long flat runs, shallow (smaller shared memory,
  // more CTAs per SM, all clusters resident) for the per-request grids of sliding windows / one request
  static constexpr int STAGES = F ? ((L == 1) ? 3 : 4) : 3;
  // producer passes: NP/8 rows each must tile the 64-row tile exactly (else rows go missing and the consumers wait
  // forever on the stage barrier)
  static_assert(!WS || (NP % 8 == 0 && NP >= 8 && 64 % (NP >= 8 ? NP / 8 : 1) == 0),
                "producer threads must cover a tile in whole passes");
};
constexpr int TILE = 64;
constexpr int STAGES = 4;
constexpr int ROWB = 128;                    // bytes per tile row: 2 KV heads x 64
constexpr int STAGE_BYTES = TILE * ROWB;     // 8 KB per stage for K (same for V)
constexpr int IDX_SLOTS = 2 * STAGES;
constexpr int MAXB = 512;               // flat partition: requests per call
constexpr int MAXSEG = 64;              // flat partition: segments per CTA

struct Params {
  const __nv_bfloat16* qkv;
  const int* seq_lens;
  const int64_t* cache_loc;
  uint8_t* k_cache;
  uint8_t* v_cache;
  const int* page_table;
  const float* k_scale;
  const float* v_scale;
  const float* inv_freq;
  __nv_bfloat16* out;
  float* ws_acc;
  float* ws_l;
  int* ws_cnt;
  int B, Hq, Hkv, P, max_pages, window, rope, n_splits, flat, nc;
  long long* dbg;      // optional per-CTA phase timestamps (globaltimer), null in normal runs
  int cs, ncl;          // cluster mode: cs CTAs per cluster (DSMEM reduction), ncl clusters per request
  int ld_qkv, row_bytes;
  float scale_log2;   // sm_scale * qk_scale_factor * log2(e)
  int etrig;             // early PDL trigger: bit 0 right after griddepcontrol.wait, bit 1 before it
  int coop;             // per-request grids that are all resident: every CTA finalizes a slice of the rows
  int lp;               // log2(page size)
  int lrb;              // log2(row bytes of a cache row: Hkv * 64)
  int off32;            // both caches below 4 GB (32-bit cache offsets); else the 64-bit path
  unsigned ns_magic;    // ceil(2^32 / n_splits) (0: n_splits == 1)
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async16_pred(uint32_t dst, const void* src, int src_bytes, bool pred) {
  // predicated copy (no branch): pred = 0 issues nothing, src_bytes = 0 zero-fills
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %3, 0;\n @q cp.async.cg.shared.global [%0], [%1], 16, %2;\n}\n"
               ::"r"(dst), "l"(src), "r"(src_bytes), "r"((int)pred));
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

// ---- sm_90 TMA row loads tracked by one mbarrier per pipeline stage ----
__device__ __forceinline__ void mbar_fence_init() {
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_init_n(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
// unbounded wait for a phase (producer / consumer hand-off)
__device__ __forceinline__ void mbar_wait_full(uint64_t* bar, int parity) {
  asm volatile("{\n.reg .pred q;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1;\n@!q bra WAIT_%=;\n}\n"
               ::"r"(smem_u32(bar)), "r"(parity) : "memory");
}
// the mbarrier receives one arrival when all of this thread's earlier cp.async copies have landed
__device__ __forceinline__ void cp_async_mbar_arrive(uint64_t* bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
// plain bulk copy global -> shared (16-byte aligned, multiple of 16 bytes), completion on an mbarrier
__device__ __forceinline__ void bulk_load(void* dst, const void* src, int bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
// TMA bulk reduction: global[dst .. dst + bytes) += shared[src ..] (fp32 add), tracked by the thread's bulk async-group
    __device__ __forceinline__ void bulk_red_add_f32(float* dst, const void* src, int bytes) {
      asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;\n"
                   ::"l"(dst), "r"(smem_u32(src)), "r"(bytes) : "memory");
    }
    __device__ __forceinline__ void bulk_commit() { asm volatile("cp.async.bulk.commit_group;\n" ::: "memory"); }
    __device__ __forceinline__ void bulk_wait_all() {   // every bulk op of this thread complete (writes performed)
      asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
    }
    __device__ __forceinline__ void fence_proxy_async_global() {   // async-proxy global writes ordered before generic ones
      asm volatile("fence.proxy.async.global;\n" ::: "memory");
    }
    // 16 zero bytes into shared memory through the same cp.async path (no global read)
    __device__ __forceinline__ void cp_async16_zero(uint32_t dst, const void* any_src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" ::"r"(dst), "l"(any_src));
}
// barrier over the NT consumer threads only (named barrier 1); __syncthreads when there is no producer
// barrier over one warpgroup (named barriers 3 and 4)
__device__ __forceinline__ void wgsync(int wg) {
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
}
template <bool WS, int NT>
__device__ __forceinline__ void csync() {
  if constexpr (WS) asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory");
  else __syncthreads();
}

__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
// two e4m3 (HIGH 16 bits of x) -> f16x2: ptxas folds the half select into F2FP's operand (.H1), no SHF
__device__ __forceinline__ uint32_t cvt2h(uint32_t x) {
  uint32_t d;
  asm("{\n\t.reg .b16 t;\n\tmov.b32 {_, t}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}" : "=r"(d) : "r"(x));
  return d;
}
// two e4m3 (low 16 bits of x) -> f16x2 (low byte -> low half)
__device__ __forceinline__ uint32_t cvt2(uint32_t x) {
  uint32_t d;
  asm("{\n\t.reg .b16 t;\n\tmov.b32 {t, _}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}" : "=r"(d) : "r"(x));
  return d;
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
// 2^lo, 2^hi as a packed f16 pair: the inputs rounded to f16 (|x| <= 8 here: error <= 2^-8), one MUFU op
// conformance sensitivity probe only : round the attention output, which SGLang keeps in
// BF16 before rmsnorm * gate, to e4m3 -- the precision check must reject that build
__device__ __forceinline__ float pr8(float x) {
  return x;
}
__device__ __forceinline__ uint8_t to_e4m3(float x) {
  return (uint8_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ void mma_f16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                        uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint4 lds128(const uint8_t* p) { return *reinterpret_cast<const uint4*>(p); }
__device__ __forceinline__ uint2 lds64(const uint8_t* p) { return *reinterpret_cast<const uint2*>(p); }

// V B-fragments for 16 keys starting at kb (rows kb+2tig, +1, +8, +9), head hk, dims 8g..8g+7.
__device__ __forceinline__ void load_v_frags(const uint8_t* V, int kb, int hk, int g, int tig, uint32_t* b0,
                                             uint32_t* b1) {
  const int ch = hk * 4 + (g >> 1), off = (g & 1) * 8;
  const int k0 = kb + 2 * tig;
  const uint2 v0 = lds64(V + k0 * ROWB + ((ch ^ (k0 & 7)) << 4) + off);
  const uint2 v1 = lds64(V + (k0 + 1) * ROWB + ((ch ^ ((k0 + 1) & 7)) << 4) + off);
  const uint2 v2 = lds64(V + (k0 + 8) * ROWB + ((ch ^ ((k0 + 8) & 7)) << 4) + off);
  const uint2 v3 = lds64(V + (k0 + 9) * ROWB + ((ch ^ ((k0 + 9) & 7)) << 4) + off);
  uint32_t x;
  x = prmt(v0.x, v1.x, 0x5140); b0[0] = cvt2(x); b0[1] = cvt2h(x);
  x = prmt(v0.x, v1.x, 0x7362); b0[2] = cvt2(x); b0[3] = cvt2h(x);
  x = prmt(v0.y, v1.y, 0x5140); b0[4] = cvt2(x); b0[5] = cvt2h(x);
  x = prmt(v0.y, v1.y, 0x7362); b0[6] = cvt2(x); b0[7] = cvt2h(x);
  x = prmt(v2.x, v3.x, 0x5140); b1[0] = cvt2(x); b1[1] = cvt2h(x);
  x = prmt(v2.x, v3.x, 0x7362); b1[2] = cvt2(x); b1[3] = cvt2h(x);
  x = prmt(v2.y, v3.y, 0x5140); b1[4] = cvt2(x); b1[5] = cvt2h(x);
  x = prmt(v2.y, v3.y, 0x7362); b1[6] = cvt2(x); b1[7] = cvt2h(x);
}

// the merge / barrier fences as fence.acq_rel.gpu (MEMBAR.ALL.GPU) instead of __threadfence's
// fence.sc.gpu (MEMBAR.SC.GPU + ERRBAR + CCTL.IVALL): the message-passing pattern needs release / acquire only
__device__ __forceinline__ void gpu_fence() {
  __threadfence();
}
__device__ __forceinline__ void red_f32(float* a, float x) {
  asm volatile("red.global.add.f32 [%0], %1;" ::"l"(a), "f"(x) : "memory");
}
__device__ __forceinline__ void red_v4(float* a, float x, float y, float z, float w) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}

__device__ __forceinline__ void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
// four 8x8 b16 matrices from registers to shared memory (each lane gives one row address: lanes 8m..8m+7 the
// rows of matrix m; thread t holds row t/4, bytes 4(t%4)..4(t%4)+3 of each matrix)
__device__ __forceinline__ void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
               : "memory");
}

// ---- sm_90 warpgroup MMA helpers ----
__device__ __forceinline__ void fence_proxy_async() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
__device__ __forceinline__ void wgmma_fence() {
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void wgmma_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}
__device__ __forceinline__ void reg_fence(float& r) { asm volatile("" : "+f"(r)::"memory"); }
// K-major, 128-byte swizzled shared-memory matrix descriptor (8-row groups 1024 bytes apart)
// D[64x64] (+)= A[64x32] (e4m3, registers) * B[64x32]^T (e4m3, shared memory descriptor)
// D[64x64] (+)= A[64x32] (e4m3, shared memory descriptor) * B[64x32]^T (e4m3, shared memory descriptor)
__device__ __forceinline__ void wgmma_m64n64k32_e4m3_ss(float* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "%32, %33, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(da), "l"(db), "r"(scale_d));
}
// the same with scale-d = 0 and write-only accumulators: the previous tile's (masked) scores do not feed this
// wgmma, so ptxas sees no non-wgmma definition of its accumulators inside the pipeline (warning C7515, which
// serializes every wgmma of the function)
// K-major operand with 64-byte rows, 64B swizzle (8-row atoms of 512 bytes)
__device__ __forceinline__ uint64_t desc_sw64(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
// D[64x72] += A[64x32] (e4m3, registers) * B[72x32]^T (e4m3, K-major shared memory): d = 32 + 4 accumulators
__device__ __forceinline__ void wgmma_m64n72k32_e4m3(float* d, float* e, const uint32_t* a, uint64_t desc) {
  asm volatile(
      "{\n"
      "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, "
      "{%36, %37, %38, %39}, %40, 1, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(e[0]), "+f"(e[1]), "+f"(e[2]), "+f"(e[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
// floor(x / d) for 0 <= x < 2^24 and 1 <= d < 2^24 through the float reciprocal (one correction step):
// ~8 instructions instead of the ~20 of an integer division, which matters in once-per-launch (cold) code
__device__ __forceinline__ int fdiv_i(int x, int d) {
  // approximate reciprocal (MUFU.RCP, no IEEE slow-path call: the correction below absorbs its error)
  const float rd = __fdividef(1.f, __int2float_rn(d));
  int q = __float2int_rz(__int2float_rn(x) * rd);
  const int r = x - q * d;
  q += (r >= d) - (r < 0);
  return q;
}
// sigmoid for the output gate: 0.5 + 0.5 tanh(x / 2) with the hardware tanh (3 instructions; abs error ~2^-12,
// below the BF16 output's rounding) or exp + fast reciprocal
__device__ __forceinline__ float sigm(float x) {
  return __fdividef(1.f, 1.f + __expf(-x));
}
// Programmatic dependent launch (sm_90): wait for the preceding grid (the one writing qkv) before the first qkv read;
// let the next grid start its own prologue once the main loop is done. Both are no-ops for a plain launch.
__device__ __forceinline__ void pdl_wait() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}
__device__ __forceinline__ void pdl_launch_dependents() {
  // (no early trigger at the end of the tile loop -- the dependent kernel launches when this grid
  // exits; for decode_layer's chain A/B, no effect on standalone launches)
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
// 32-bit offsets for qkv, the workspace and the caches (the host checks the sizes): no 64-bit multiplies
// in the once-per-launch address math
typedef int ix_t;
__device__ __forceinline__ const uint8_t* cache_row(const uint8_t* base, const Params& p, int64_t row, int col_bytes) {
  if (p.off32) return base + (((uint32_t)row << p.lrb) + (uint32_t)col_bytes);
  return base + row * p.row_bytes + col_bytes;
}
// `for (e = tid; e < N; e += NTH)` with a compile-time trip count: fully unrolled, the tail predicated (the
// once-executed prologue loops otherwise keep 3-4 branches each; a taken branch costs 60-100 cycles cold)
template <int N, int NTH, class F>
__device__ __forceinline__ void tfor(int tid, F&& f) {
#pragma unroll
  for (int e0 = 0; e0 < N; e0 += NTH) {
    const int e = e0 + tid;
    if ((N % NTH) == 0 || e < N) f(e);
  }
}
// four floats -> four e4m3 bytes (x0 in the low byte), saturating
__device__ __forceinline__ uint32_t e4m3x4f(float x0, float x1, float x2, float x3) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(x0), "f"(x1));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(x2), "f"(x3));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
// four f16 (two f16x2 words, low first) -> four e4m3 bytes (low byte first)
__device__ __forceinline__ uint32_t pack_e4m3x4(uint32_t h01, uint32_t h23) {
  __half2_raw a, b;
  a.x = (unsigned short)(h01 & 0xffffu); a.y = (unsigned short)(h01 >> 16);
  b.x = (unsigned short)(h23 & 0xffffu); b.y = (unsigned short)(h23 >> 16);
  const uint32_t lo = __nv_cvt_halfraw2_to_fp8x2(a, __NV_SATFINITE, __NV_E4M3);
  const uint32_t hi = __nv_cvt_halfraw2_to_fp8x2(b, __NV_SATFINITE, __NV_E4M3);
  return (lo & 0xffffu) | (hi << 16);
}

__device__ __forceinline__ float quad_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
  return v;
}
__device__ __forceinline__ float quad_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  return v;
}
__device__ __forceinline__ float oct_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  return v;
}

// ---- thread-block clusters (sm_90: DSMEM; elsewhere emulated through global memory for testing) ----
__device__ __forceinline__ int cl_rank(const Params& p) {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return (int)r;
}
__device__ __forceinline__ void cl_sync(const Params& p, int phase) {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
// float4 at byte offset `off` of peer `rank`'s partial buffer (`local` = this CTA's copy)
__device__ __forceinline__ float4 cl_ld4(const Params& p, const float* local, int rank, int off_floats, int region_floats) {
  uint32_t a = smem_u32(local + off_floats), r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(r));
  return v;
}
__device__ __forceinline__ float cl_ld1(const Params& p, const float* local, int rank, int off_floats, int region_floats) {
  uint32_t a = smem_u32(local + off_floats), r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  float v;
  asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(r));
  return v;
}

template <bool PW>
    struct WSR {   // workspace row layout: PW = padded rows (the q_len 1 per-request kernels that are not one-tile-per-split builds)
      static constexpr int STR = PW ? 72 : 64;   // row stride (floats); padded: the row sum in column 64 (else the separate ws_l vector)
    };
    constexpr int WSL = 64;                      // padded rows: the row sum's column
    // the workspace row sum of row `row` (padded rows: column 64 of the row; else the separate ws_l vector)
    #define WSL_AT(PW, row) ((PW) ? (p.ws_acc + (long long)(row) * 72 + WSL) : (p.ws_l + row))

    template <int L, bool F>
    struct Smem {
      uint8_t k[Cfg<L, F>::STAGES * STAGE_BYTES];
  uint8_t v[Cfg<L, F>::STAGES * STAGE_BYTES];
  uint64_t mbar[8];   // TMA mode: one per stage (64 bytes keeps the members after it 16-byte aligned)
  uint64_t pbar[4];   // producer mode: page-index slots landed (TMA)
  int pgc;            // page-index fills issued in this CTA's earlier segments
  int dbgn;           // debug builds: progress-mark count
  int vidx;           // flat weighted partition: this CTA's slot (2 * SM + arrival rank), -1 = uniform
  alignas(128) int pidx[4][80];   // producer mode: page indices of upcoming tiles (16-byte aligned window)
  uint64_t full[8];   // producer mode: stage landed (32 producer lanes arrive as their copies complete)
  uint64_t empty[8];  // producer mode: stage consumed (one arrival per consumer warp)
  uint64_t vtf[2];    // V^T slot written by the producers (one arrival per producer thread)
  uint64_t vte[2];    // V^T slot read by both heads' PV wgmmas (one arrival per consumer warp)
  uint64_t qdone;     // consumers have read the q staging (S.kvq) and staged S.kn / S.vn
  int claim[2];       // Cfg::F2: next unclaimed tile per KV head
  int nxt[4][2];      // Cfg::F2: each warpgroup's next claimed tile (double buffered)
  int idx[2 * Cfg<L, F>::STAGES * TILE];
  // raw q rows of the block (bf16, prologue only) | L==8: the current tile's K and V in f16 (2 x 2 x 64 x 64)
  // L == 8: q staging (producer mode) before the loop, then the per-tile f16 V copy -- or, FP8 PV, per tile
  // (double buffer) and KV head, V^T as 72 rows (64 dims + 8 rows of ones for the row sums) x 64 keys (permuted to
  // the P register order), K-major with 64B swizzle: 4 x 4608 bytes
  alignas(1024) uint8_t kvq[(L == 1) ? L * 16 * 64 * 2 : 18432];
  // L == 8 with FP8 PV and the block's e4m3 queries per KV head (64 rows x 64 dims, K-major, 64B swizzle)
  alignas(1024) uint8_t q8s[(L == 8) ? 8192 : 16];
  __device__ __forceinline__ __nv_bfloat16* qst() { return reinterpret_cast<__nv_bfloat16*>(kvq); }
  __nv_bfloat16 kvst[L * 4 * 64];   // raw k (2 heads) then v (2 heads) rows per token
  __nv_bfloat16 gst[L * 4 * 64];    // cluster mode: gate rows of this CTA's output slice (<= L*16/4 rows)
  uint8_t kn[L * ROWB];        // new keys of the block, [j][2 heads x 64] e4m3
  uint8_t vn[L * ROWB];
  float cs[L * 32];
  float sn[L * 32];
  float ifreq[32];          // RoPE inverse frequencies (staged with cp.async)
  float scl[4];             // k_scale, v_scale
  long long cloc[L];        // cache rows of the block's tokens
  int flag;
  int sense;          // the cooperative barrier's flag, read early (prologue) with the constants
  int cum[F ? MAXB + 1 : 1];
  int seg[F ? MAXSEG : 1][3];
  int nseg;
  int fcs, fce;             // this CTA's key range (warp 0 -> everyone)
  // flat dynamic chunks : the producer's segment list of its current chunk, and a queue that hands the
  // segments (request, first key, end key, copy; request -1 = done) to the consumers
  int pseg[F ? MAXSEG : 1][3];
  int pnseg, pchunk;
  int dq[F ? 16 : 1][4];
  uint64_t dqf[F ? 16 : 1];
  uint64_t dqe[F ? 16 : 1];
};

// Cluster mode, several clusters per request (Params::ncl > 1): add this CTA's reduced slice into the global
// workspace; the last cluster to arrive sums the copies back into RB/RL and finalizes. Out of line: no scored shape
// uses it, and keeping it out of the one-cluster epilogue keeps that code contiguous (cold instruction fetch).
template <int L, typename SM>
__device__ __noinline__ bool cluster_multi(const Params& p, SM& S, const int CS, const int rank, const int rows_per_cta,
                                           const int row0, const int bp, float* RB, float* RL) {
  constexpr int NT = Cfg<L, false>::NT;
  const int tid = threadIdx.x;
  bool fin = true;
    const int clu = fdiv_i(blockIdx.x, CS);
    const int copy = clu - fdiv_i(clu, p.nc) * p.nc;
    for (int e = tid; e < rows_per_cta * 16; e += NT) {
      const int row = row0 + (e >> 4);
      float* acc = p.ws_acc + ((ix_t)(bp * p.nc + copy) * L * 16 + row) * WSR<false>::STR + (e & 15) * 4;
      const float4 a = *reinterpret_cast<const float4*>(&RB[e * 4]);
      red_v4(acc, a.x, a.y, a.z, a.w);
    }
    for (int e = tid; e < rows_per_cta; e += NT) red_f32(WSL_AT(false, (bp * p.nc + copy) * L * 16 + row0 + e), RL[e]);
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      // every cluster of the request arrives (empty ones with zero partials)
      const int old = atomicAdd(p.ws_cnt + bp * CS + rank, 1);
      S.flag = (old == p.ncl - 1);
    }
    __syncthreads();
    fin = S.flag;
    if (fin) {
      __threadfence();
      for (int e = tid; e < rows_per_cta * 16; e += NT) {
        const int row = row0 + (e >> 4);
        constexpr int NCM = 4;
        float4 v[NCM];
#pragma unroll
        for (int c = 0; c < NCM; ++c)
          if (c < p.nc) v[c] = __ldcg(reinterpret_cast<const float4*>(p.ws_acc + ((ix_t)(bp * p.nc + c) * L * 16 + row) * WSR<false>::STR + (e & 15) * 4));
        float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int c = 0; c < NCM; ++c) {
          if (c < p.nc) {
            a.x += v[c].x; a.y += v[c].y; a.z += v[c].z; a.w += v[c].w;
            *reinterpret_cast<float4*>(p.ws_acc + ((ix_t)(bp * p.nc + c) * L * 16 + row) * WSR<false>::STR + (e & 15) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
          }
        }
        *reinterpret_cast<float4*>(&RB[e * 4]) = a;
      }
      for (int e = tid; e < rows_per_cta; e += NT) {
        float a = 0.f;
        for (int c = 0; c < p.nc; ++c) {
          float* lw = WSL_AT(false, (bp * p.nc + c) * L * 16 + row0 + e);
          a += __ldcg(lw);
          *lw = 0.f;
        }
        RL[e] = a;
      }
      if (tid == 0) p.ws_cnt[bp * CS + rank] = 0;
      __syncthreads();
    }
  return fin;
}

// Cluster mode epilogue. Every CTA of the cluster has written its rescaled partial (PB: [L*16][64] o * 2^m,
// PL: [L*16] l * 2^m) into its own shared memory. CTA `rank` sums rows [rank*rows_per_cta, (rank+1)*rows_per_cta) over the
// cluster through DSMEM, then either finalizes them (one cluster per request) or accumulates them into the
// global workspace, where the last cluster to arrive for this slice finalizes.
template <int L, typename SM>
__device__ __forceinline__ void cluster_finish(const Params& p, SM& S, const int b, const int pair,
                                               const int n_keys, const int chunk) {
  constexpr int NT = Cfg<L, false>::NT;
  constexpr int STAGES = Cfg<L, false>::STAGES;
  constexpr int IDX_SLOTS = 2 * STAGES;
  const int tid = threadIdx.x;
  const int CS = p.cs, rank = cl_rank(p);
  const int rows_per_cta = fdiv_i(L * 16, CS);
  const int pairs = p.Hkv >> 1;
  const int bp = b * pairs + pair;
  // S.k and S.v are adjacent: PB [L*16*64] | PL [L*16, padded to 1024] | RB [rows_per_cta*64] | RL [rows_per_cta]
  float* PB = reinterpret_cast<float*>(S.k);
  float* PL = PB + L * 16 * 64;
  float* RB = PL + 1024;
  float* RL = RB + rows_per_cta * 64;
  constexpr int REGION = L * 16 * 64 + 1024;   // emulation: per-CTA scratch floats (PB, then PL at +L*16*64)
  cl_sync(p, 1);

  const int row0 = rank * rows_per_cta;
  if constexpr (L == 1) {   // compact reduction (this code runs once per launch from a cold instruction cache, so it is kept short):
      // (row, slot) items -- 16 float4 slots of o and one for l -- times the CS peers; CS consecutive lanes load
      // one item from every peer and sum it with shuffles. Two items per thread per pass keep loads in flight.
    const int TOT0 = rows_per_cta * 17 * CS;
    const int lcs = 31 - __clz(CS);
#pragma unroll 1
    int TOT = TOT0;
       // dry pass: same code, no work

    for (int k0 = 0; k0 < TOT; k0 += 2 * NT) {   // warp-uniform trip count
      float4 v[2];
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int k = k0 + u * NT + tid;
        const int item = k >> lcs, q = k & (CS - 1);
        const int rl = item / 17, slot = item - rl * 17;
        v[u] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (k < TOT) {
          if (slot < 16) v[u] = cl_ld4(p, PB, q, (row0 + rl) * 64 + slot * 4, REGION);
          else v[u].x = cl_ld1(p, PL, q, row0 + rl, REGION);
        }
      }
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        for (int off = 1; off < CS; off <<= 1) {
          v[u].x += __shfl_xor_sync(0xffffffffu, v[u].x, off);
          v[u].y += __shfl_xor_sync(0xffffffffu, v[u].y, off);
          v[u].z += __shfl_xor_sync(0xffffffffu, v[u].z, off);
          v[u].w += __shfl_xor_sync(0xffffffffu, v[u].w, off);
        }
        const int k = k0 + u * NT + tid;
        const int item = k >> lcs, q = k & (CS - 1);
        const int rl = item / 17, slot = item - rl * 17;
        if (k < TOT && q == 0) {
          if (slot < 16) *reinterpret_cast<float4*>(&RB[(rl * 16 + slot) * 4]) = v[u];
          else RL[rl] = v[u].x;
        }
      }
    }
      } else
  {
  // compact: peers in groups of 4 (one loop body, warm after its first pass: this code runs once per launch)
  for (int e = tid; e < rows_per_cta * 16; e += NT) {
    const int off = (row0 + (e >> 4)) * 64 + (e & 15) * 4;
    const bool lrow = (e & 15) == 0;
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
    float la = 0.f;
#pragma unroll 1
    for (int q0 = 0; q0 < CS; q0 += 4) {
      float4 v[4];
      float lv[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        v[u] = cl_ld4(p, PB, q0 + u, off, REGION);
        lv[u] = lrow ? cl_ld1(p, PL, q0 + u, row0 + (e >> 4), REGION) : 0.f;
      }
#pragma unroll
      for (int u = 0; u < 4; ++u) { a.x += v[u].x; a.y += v[u].y; a.z += v[u].z; a.w += v[u].w; la += lv[u]; }
    }
    *reinterpret_cast<float4*>(&RB[e * 4]) = a;
    if (lrow) RL[e >> 4] = la;
  }

  }

  cl_sync(p, 2);   // peers are done reading this CTA's partial

  bool fin = true;
  if (p.ncl > 1) {
    fin = cluster_multi<L>(p, S, CS, rank, rows_per_cta, row0, bp, RB, RL);
  }
  if (fin) {
    // rmsnorm * sigmoid(gate) for the slice: 16 threads per row, 4 dims each

    const float vscale = S.scl[1];
    for (int eb = tid - (tid & 31); eb < rows_per_cta * 16; eb += NT) {   // warp-uniform trip count (shuffles below)
      const int e = eb + (tid & 31);
      const bool act = e < rows_per_cta * 16;
      const int rl = act ? (e >> 4) : 0, c4 = e & 15;
      const int row = row0 + rl;
      const int j = row >> 4, hh = row & 15;
      const float lsum = act ? RL[rl] : 0.f;
      const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
      const float4 a = act ? *reinterpret_cast<const float4*>(&RB[e * 4]) : make_float4(0.f, 0.f, 0.f, 0.f);
      float y[4] = {pr8(a.x * inv), pr8(a.y * inv), pr8(a.z * inv), pr8(a.w * inv)};
      float ss = y[0] * y[0] + y[1] * y[1] + y[2] * y[2] + y[3] * y[3];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      ss += __shfl_xor_sync(0xffffffffu, ss, 8);
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const uint2 graw = *reinterpret_cast<const uint2*>(&S.gst[rl * 64 + c4 * 4]);
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
      uint2 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const float2 gt = __bfloat1622float2(g2[k]);
        const float s0 = sigm(gt.x), s1 = sigm(gt.y);
        __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * k] * rn * s0, y[2 * k + 1] * rn * s1);
        ow[k] = *reinterpret_cast<uint32_t*>(&r2);
      }
      if (act) *reinterpret_cast<uint2*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + c4 * 4) = ov;
    }

  }
}

// Gate rows of this CTA's cluster slice -> S.gst (cp.async, in the caller's commit group)
template <int L, typename SM>
__device__ __forceinline__ void cluster_stage_gate(const Params& p, SM& S, const int b, const int pair) {
  constexpr int NT = Cfg<L, false>::NT;
  constexpr int STAGES = Cfg<L, false>::STAGES;
  constexpr int IDX_SLOTS = 2 * STAGES;
  const int rows_per_cta = fdiv_i(L * 16, p.cs), row0 = cl_rank(p) * rows_per_cta;
  for (int e = threadIdx.x; e < rows_per_cta * 8; e += NT) {
    const int rl = e >> 3, ch = e & 7;
    const int row = row0 + rl, j = row >> 4, hh = row & 15;
    cp_async16(smem_u32(&S.gst[rl * 64 + ch * 8]),
               p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + ch * 8, 16);
  }
}

// One (request b, KV pair) segment [start, end) of the request's key positions.
// Sum the nc workspace copies of one (row, 8-dim part) of request-pair bp, token j, head hh, and zero them. Copies in
// groups of 4 (loads of a group in flight together): one compact loop body, since this runs once per launch from a
// cold instruction cache (an 8-way unrolled version cost ~2x the instructions).
template <int L, bool PW>
__device__ __forceinline__ void sum_copies(const Params& p, const int bp, const int j, const int hh, const int part,
                                           const bool act, float (&y)[8], float& lsum) {
  if (p.nc == 1) {   // one copy (the common case): no copy loop, no per-copy branches
    if (act) {
      float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * WSR<PW>::STR + part * 8;
      const float4 xa = __ldcg(reinterpret_cast<const float4*>(acc));
      const float4 xb = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
      const float lc = __ldcg(WSL_AT(PW, (bp * L + j) * 16 + hh));
      y[0] += xa.x; y[1] += xa.y; y[2] += xa.z; y[3] += xa.w;
      y[4] += xb.x; y[5] += xb.y; y[6] += xb.z; y[7] += xb.w;
      lsum += lc;
      *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
      *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
      if (part == 0) *WSL_AT(PW, (bp * L + j) * 16 + hh) = 0.f;
    }
    return;
  }
  if (p.nc == 8) {   // eight copies (the one-request q_len 8 plan): every copy's loads in one round trip
    if (act) {                   // (the rolled 4-copy loop below took two dependent L2 round trips)
      float4 xa[8], xb[8];
      float lc[8];
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        const float* acc = p.ws_acc + ((ix_t)((bp * 8 + c) * L + j) * 16 + hh) * WSR<PW>::STR + part * 8;
        xa[c] = __ldcg(reinterpret_cast<const float4*>(acc));
        xb[c] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
        lc[c] = __ldcg(WSL_AT(PW, ((bp * 8 + c) * L + j) * 16 + hh));
      }
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        y[0] += xa[c].x; y[1] += xa[c].y; y[2] += xa[c].z; y[3] += xa[c].w;
        y[4] += xb[c].x; y[5] += xb[c].y; y[6] += xb[c].z; y[7] += xb[c].w;
        lsum += lc[c];
        float* acc = p.ws_acc + ((ix_t)((bp * 8 + c) * L + j) * 16 + hh) * WSR<PW>::STR + part * 8;
        *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
        if (part == 0) *WSL_AT(PW, ((bp * 8 + c) * L + j) * 16 + hh) = 0.f;
      }
    }
    return;
  }
#pragma unroll 1
  for (int c0 = 0; c0 < p.nc; c0 += 4) {
    float4 xa[4], xb[4];
    float lc[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c = c0 + u;
      xa[u] = make_float4(0.f, 0.f, 0.f, 0.f);
      xb[u] = make_float4(0.f, 0.f, 0.f, 0.f);
      lc[u] = 0.f;
      if (act && c < p.nc) {
        const float* acc = p.ws_acc + ((ix_t)((bp * p.nc + c) * L + j) * 16 + hh) * WSR<PW>::STR + part * 8;
        xa[u] = __ldcg(reinterpret_cast<const float4*>(acc));
        xb[u] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
        lc[u] = __ldcg(WSL_AT(PW, ((bp * p.nc + c) * L + j) * 16 + hh));
      }
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c = c0 + u;
      if (act && c < p.nc) {
        y[0] += xa[u].x; y[1] += xa[u].y; y[2] += xa[u].z; y[3] += xa[u].w;
        y[4] += xb[u].x; y[5] += xb[u].y; y[6] += xb[u].z; y[7] += xb[u].w;
        lsum += lc[u];
        float* acc = p.ws_acc + ((ix_t)((bp * p.nc + c) * L + j) * 16 + hh) * WSR<PW>::STR + part * 8;
        *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
        if (part == 0) *WSL_AT(PW, ((bp * p.nc + c) * L + j) * 16 + hh) = 0.f;
      }
    }
  }
}

// Last-CTA finalize of a request with one workspace copy: sum, normalize, rmsnorm * sigmoid(gate), store,
// reset the workspace. Not inlined: this runs once per launch and is otherwise fetched cold.
template <int L, bool PW, int NT>
__device__ __forceinline__ void fin_nc1(const Params& p, const int b, const int pair, const int bp, const float vscale,
                                     const int dry) {
  const int tid = threadIdx.x;
  // loads of a group of passes first (one L2 round trip per group), then math and stores; groups of 2 passes in a
  // rolled loop (this runs once per launch from a cold instruction cache: q_len 8 has 4 passes)
  constexpr int PASSES = L * 16 / (NT / 8);
  constexpr int GP = PASSES >= 2 ? 2 : 1;
  const int part = tid & 7;
#pragma unroll 1
  for (int p0 = 0; p0 < PASSES; p0 += GP) {
    float4 xa[GP], xb[GP];
    float lc[GP];
    uint4 graw[GP];
#pragma unroll
    for (int u = 0; u < GP; ++u) {
      const int rr = (p0 + u) * (NT / 8) + (tid >> 3);
      const int j = rr >> 4, hh = rr & 15;
      const float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * WSR<PW>::STR + part * 8;
      xa[u] = __ldcg(reinterpret_cast<const float4*>(acc));
      xb[u] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
      lc[u] = __ldcg(WSL_AT(PW, (bp * L + j) * 16 + hh));
      graw[u] = *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
    }
#pragma unroll
    for (int u = 0; u < GP; ++u) {
      const int rr = (p0 + u) * (NT / 8) + (tid >> 3);
      const int j = rr >> 4, hh = rr & 15;
      float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * WSR<PW>::STR + part * 8;
      if (!dry) {
        *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
        if (part == 0) *WSL_AT(PW, (bp * L + j) * 16 + hh) = 0.f;
      }
      const float inv = lc[u] > 0.f ? __fdividef(vscale, lc[u]) : 0.f;
      float y[8] = {pr8(xa[u].x * inv), pr8(xa[u].y * inv), pr8(xa[u].z * inv), pr8(xa[u].w * inv),
                    pr8(xb[u].x * inv), pr8(xb[u].y * inv), pr8(xb[u].z * inv), pr8(xb[u].w * inv)};
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) ss += y[e] * y[e];
      ss = oct_sum(ss);
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw[u]);
      uint4 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 gt = __bfloat1622float2(g2[e]);
        const float s0 = sigm(gt.x), s1 = sigm(gt.y);
        __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
        ow[e] = *reinterpret_cast<uint32_t*>(&r2);
      }
      if (!dry) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
    }
  }
}

// the q_len 8 flat loop's rare new-row patch as a call, so ptxas cannot hoist its bounds math into the
// common path of every tile
template <int L, int NT, bool PTR, class SM>
__device__ __noinline__ bool ws_patch_ni(SM* Sp, int i, int st, int start, int seq, int end, int tid) {
  SM& S = *Sp;
  const int t0 = start + i * TILE;
  const int lo = max(t0, seq), hi = min(t0 + TILE, end);
  if (lo < hi) {
    for (int e = tid; e < (hi - lo) * 8; e += NT) {
      const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
      const int sw = ((c ^ (r & 7)) << 4);
      *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
      *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
    }
    if (L == 8) fence_proxy_async();
  }
  return lo < hi;
}

template <int L, bool FLAT, int ROLE, int MODE = 0>
__device__ __forceinline__ bool segment(const Params& p, Smem<L, FLAT>& S, const int b_, const int pair_, const bool first,
                                        const int start_, const int end_, const int seq_, const int n_keys_,
                                        const int copy_, const int chunk_, const int tb_ = 0, const int seq_real_ = 0,
                                        const bool skip_init_ = false) {
  // (returns false only in the builds, when the speculated length missed: nothing global was written yet and
  // the caller re-runs the segment with the real length)
  // per-segment values as lane-0 broadcasts : provably warp-uniform, so ptxas keeps the address math
  // derived from them in uniform registers (they come from shared memory or per-CTA math, uniform but unproven)
#define UNI(x) __shfl_sync(0xffffffffu, (x), 0)
  const int b = UNI(b_), pair = UNI(pair_), start = UNI(start_), end = UNI(end_), seq = UNI(seq_);
  const int n_keys = UNI(n_keys_), copy = UNI(copy_), chunk = UNI(chunk_), tb = UNI(tb_);
#undef UNI
  // tb: tiles this CTA's pipeline has already run (flat producer mode: the stage ring and its mbarrier phases
  // continue across segments, so the producer runs ahead into the next segment instead of draining)
  // MODE: the per-request (non-flat) kernel is built once per launch mode, so each build carries only its own
  // epilogue (once-per-launch code runs from a cold instruction cache): 1 plain split-KV, 2 clusters,
  // 3 cooperative; 0 = decided at run time (flat kernels)
  // MODE | 4 = a build for grids whose every split holds at most one tile (the host checks): the tile loop,
  // the in-loop copies and the first-tile tests fold at compile time
  constexpr bool ONE = !FLAT && (MODE & 4) != 0;
  constexpr bool PADWS = L == 1 && !FLAT && !ONE;   // padded workspace rows + bulk-reduction merge
  const bool M_CL = !FLAT && ((MODE & 3) == 0 ? p.cs > 1 : (MODE & 3) == 2);
  const bool M_COOP = (MODE & 3) == 0 ? p.coop != 0 : (MODE & 3) == 3;
  constexpr int NT = Cfg<L, FLAT>::NT;
  constexpr int STAGES = Cfg<L, FLAT>::STAGES;
  // flat q_len 8 with FP8 PV: the producer warps (idle most of the time) build each tile's V^T for the PV wgmma
  constexpr int IDX_SLOTS = 2 * STAGES;
  constexpr bool WS = Cfg<L, FLAT>::WS;
  // (the warp index as a lane-0 broadcast, so ptxas can prove it warp-uniform and keep the addresses
  // derived from it (KV head, descriptors, buffers) in uniform registers; CUTLASS's canonical_warp_idx_sync idiom)
  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int g = lane >> 2, tig = lane & 3;
  const int split = first ? 0 : 1;
  const int pairs = p.Hkv >> 1;
  const int bp = b * pairs + pair;
  const int ntiles = ONE ? 1 : (end - start + TILE - 1) / TILE;   // (ONE: a CTA without keys returned earlier)

  if constexpr (WS) {
    constexpr int NP = Cfg<L, FLAT>::NP;
    constexpr int PR = NP / 8;            // rows per producer pass
    constexpr int PK = TILE / PR;         // passes per tile
    if (!skip_init_) {   // (the first segment's barriers were set up at kernel start)
      if (ROLE == 2 && tid == 0) {   // fresh phases for this segment (the previous one ended with every stage consumed)
        for (int st = 0; st < STAGES; ++st) {
          mbar_init_n(&S.full[st], NP);
          mbar_init_n(&S.empty[st], NT);   // F2: one warpgroup per head takes each tile
        }

        mbar_fence_init();
      }
      __syncthreads();
    }
    if constexpr (ROLE == 1) {
      // ---- producer threads: 16-byte chunk (q & 7) of rows (q >> 3) + PR*k; the cache rows of every tile,
      // zeros past the range; the block's own new keys are patched in by the consumers
      const int q = tid - NT;
      const int ch = q & 7, r0 = q >> 3;
      const int* ptr = p.page_table + (ix_t)b * p.max_pages;
      const int cache_end = min(end, seq);
      int pg[PK];
      static_assert(PR % 8 == 0, "PFAST: the swizzle chunk is the same for all of a thread's rows");
      const bool pfast = p.off32 && p.lp == 0;
      const uint32_t pcol = (uint32_t)(pair * 128 + ch * 16);
      const uint32_t pso = r0 * ROWB + ((ch ^ (r0 & 7)) << 4);
      // page indices by TMA (q_len 1 flat only: f16 -2.4%, f32 -1.7%; the q_len 8 flat kernel lost ~0.7%)
      constexpr bool TMAPG_ON = (L == 1);
      // page indices by TMA: one 64-entry box per tile, PD tiles ahead, PS slots, producer barrier per tile
      constexpr int PS = 4, PD = 3;
      int pgb = 0;   // fills issued by earlier segments (slot / phase base)
      if constexpr (TMAPG_ON) {

          if (q == 0) {
            for (int st = 0; st < PS; ++st) mbar_init_n(&S.pbar[st], 1);
            mbar_fence_init();
          }
          asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");

      }
      // the 16-byte aligned window holding the tile's page indices; reads stay inside the table's allocation
      // (CUDA allocations are 256-byte aligned and sized in larger multiples than 16 bytes)
      const long long pt_total = (long long)p.B * p.max_pages;
      const long long pt_lim = (pt_total + 3) & -4;
      auto fetch_pages = [&](int x) {
        if (q == 0 && x < ntiles) {
          const int slot = (pgb + x) % PS;
          const long long e0 = (long long)b * p.max_pages + ((start + x * TILE) >> p.lp);
          const long long w0 = e0 & -4;
          const long long w1 = min(pt_lim, (e0 + 64 + 3) & -4);
          const int bytes = (int)(w1 - w0) * 4;
          mbar_expect_tx(&S.pbar[slot], bytes);
          bulk_load(&S.pidx[slot][0], p.page_table + w0, bytes, &S.pbar[slot]);
        }
      };
      if constexpr (TMAPG_ON) {
        for (int x = 0; x < PD; ++x) fetch_pages(x);
      }
      auto load_pages_t = [&](int x, int* dst) {
        const int slot = (pgb + x) % PS;
        mbar_wait_full(&S.pbar[slot], ((pgb + x) / PS) & 1);
        const int fp = (start + x * TILE) >> p.lp;
        const int dl = (int)(((long long)b * p.max_pages + fp) & 3);   // window offset of the first page
#pragma unroll
        for (int k = 0; k < PK; ++k) {
          const int pos = start + x * TILE + r0 + PR * k;
          dst[k] = (pos < cache_end) ? S.pidx[slot][(pos >> p.lp) - fp + dl] : 0;
        }
      };
      auto load_pages = [&](int x, int* dst) {
#pragma unroll
        for (int k = 0; k < PK; ++k) {
          const int pos = start + x * TILE + r0 + PR * k;
          dst[k] = (x < ntiles && pos < cache_end) ? __ldg(ptr + (pos >> p.lp)) : 0;
        }
      };
      if constexpr (!TMAPG_ON) load_pages(0, pg);

      // tile y's V (both KV heads) -> V^T slot y & 1 (72 x 64 per head: 64 dims + 8 rows of e4m3 ones for the
      // row sums, keys permuted to the P register order, K-major, 64B swizzle), the layout the PV wgmma reads
      for (int x = 0; x < ntiles; ++x) {
        const int st = (tb + x) % STAGES;
        int pgn[PK];
        if constexpr (TMAPG_ON) {
          fetch_pages(x + PD);
          load_pages_t(x, pg);
        } else {
          load_pages(x + 1, pgn);   // in flight while this tile's copies issue
        }
        if (tb + x >= STAGES) mbar_wait_full(&S.empty[st], (((tb + x) / STAGES) - 1) & 1);
        const uint32_t kb = smem_u32(S.k + st * STAGE_BYTES), vb = smem_u32(S.v + st * STAGE_BYTES);
        // common tiles (every row cached, page size 1, caches below 4 GB): one shift-add per row, no per-row
        // branches (the producer's instructions take issue slots from the consumers on the same SMSPs)
        if (pfast && start + x * TILE + TILE <= cache_end) {
#pragma unroll
          for (int k = 0; k < PK; ++k) {
            const uint32_t off = ((uint32_t)pg[k] << p.lrb) + pcol;
            cp_async16(kb + pso + k * (PR * ROWB), p.k_cache + off, 16);
            cp_async16(vb + pso + k * (PR * ROWB), p.v_cache + off, 16);
          }
        } else
#pragma unroll
        for (int k = 0; k < PK; ++k) {
          const int r = r0 + PR * k;
          const int pos = start + x * TILE + r;
          const uint32_t so = r * ROWB + ((ch ^ (r & 7)) << 4);
          if (pos < cache_end) {
            if (p.off32) {   // caches below 4 GB: 32-bit offsets (uniform branch)
              const uint32_t off = ((((uint32_t)pg[k] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + (uint32_t)(pair * 128 + ch * 16);
              cp_async16(kb + so, p.k_cache + off, 16);
              cp_async16(vb + so, p.v_cache + off, 16);
            } else
            {
              const int64_t off = (((int64_t)pg[k] << p.lp) + (pos & (p.P - 1))) * p.row_bytes + pair * 128 + ch * 16;
              cp_async16(kb + so, p.k_cache + off, 16);
              cp_async16(vb + so, p.v_cache + off, 16);
            }
          } else if (pos >= end) {
            cp_async16_zero(kb + so, p.k_cache);
            cp_async16_zero(vb + so, p.v_cache);
          }
        }
        cp_async_mbar_arrive(&S.full[st]);

        if constexpr (TMAPG_ON) {
          asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");   // slot x % PS is free for tile x + PS
        } else {
#pragma unroll
          for (int k = 0; k < PK; ++k) pg[k] = pgn[k];
        }
      }

        cp_wait<0>();
        __syncthreads();   // matches the consumers' end-of-segment barrier

      return true;
    }
  }
  if constexpr (ROLE != 1) {

  const int prow = tid >> 1, phalf = tid & 1;
  const int* pt_row = p.page_table + (ix_t)b * p.max_pages;
  const int part = tid & 7;

  // ---- producer helpers ----
  // K/V: thread -> 16-byte chunk (tid & 7) of rows (tid >> 3) + 16*k: a warp copies 4 whole 128-byte rows.
  // New-token rows come from S.kn / S.vn; rows past the range are zeroed.
  const int cchunk = tid & 7, crow0 = tid >> 3;
  constexpr int RPP = NT / 8;   // rows per pass
  auto issue_kv = [&](int x, bool with_new) {
    const int st = x % STAGES;
    const int* idxs = &S.idx[(x % IDX_SLOTS) * TILE];
    bool generic = false;   // st.shared into a K stage: the wgmma (async proxy) needs a proxy fence
    // every row of the tile cached (pos < min(end, seq)), page size 1, caches below 4 GB: one shift-add
    // per row, no per-row branches (the per-request issue runs from a cold instruction cache, mostly once)
    if (with_new && p.off32 && p.lp == 0 && start + x * TILE + TILE <= min(end, seq)) {   // (in-loop issues only: the
      // prologue's cold copy of the tile-0 issue stays the plain one, s1 measured +1.5% with it)
      const uint32_t kst = smem_u32(S.k + st * STAGE_BYTES), vst = smem_u32(S.v + st * STAGE_BYTES);
      const uint32_t col = (uint32_t)(pair * 128 + cchunk * 16);
#pragma unroll
      for (int k = 0; k < TILE / RPP; ++k) {
        const int r = crow0 + RPP * k;
        const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);
        const uint32_t off = ((uint32_t)idxs[r] << p.lrb) + col;
        cp_async16(kst + so, p.k_cache + off, 16);
        cp_async16(vst + so, p.v_cache + off, 16);
      }
      return;
    }
#pragma unroll
    for (int k = 0; k < TILE / RPP; ++k) {
      const int r = crow0 + RPP * k;
      const int pos = start + x * TILE + r;
      const int sw = ((cchunk ^ (r & 7)) << 4);
      uint8_t* dk = S.k + st * STAGE_BYTES + r * ROWB + sw;
      uint8_t* dv = S.v + st * STAGE_BYTES + r * ROWB + sw;
      if (pos < end && pos < seq) {
        if (p.off32) {   // caches below 4 GB: 32-bit offsets (uniform branch)
          const uint32_t off = ((((uint32_t)idxs[r] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + (uint32_t)(pair * 128 + cchunk * 16);
          cp_async16(smem_u32(dk), p.k_cache + off, 16);
          cp_async16(smem_u32(dv), p.v_cache + off, 16);
        } else
        {
          const int64_t row = ((int64_t)idxs[r] << p.lp) + (pos & (p.P - 1));
          const int64_t off = row * p.row_bytes + pair * 128 + cchunk * 16;
          cp_async16(smem_u32(dk), p.k_cache + off, 16);
          cp_async16(smem_u32(dv), p.v_cache + off, 16);
        }
      } else if (pos < end) {
        if (with_new) {
          *reinterpret_cast<uint4*>(dk) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + cchunk * 16);
          *reinterpret_cast<uint4*>(dv) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + cchunk * 16);
          generic = true;
        }
      } else {   // past the range: masked out of S; V must be finite (P = 0 times V)
        *reinterpret_cast<uint4*>(dk) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(dv) = make_uint4(0, 0, 0, 0);
      }
    }
    if (L == 8 && generic) fence_proxy_async();
  };
  auto issue_idx = [&](int y) {
    if (phalf == 0 && prow < TILE && y < ntiles) {
      const int pos = start + y * TILE + prow;
      if (pos < end && pos < seq) cp_async4(smem_u32(&S.idx[(y % IDX_SLOTS) * TILE + prow]), pt_row + (pos >> p.lp));
    }
  };
  // producer mode: wait for stage `st` (tile i) and write the block's own new keys / values into it
  auto ws_patch = [&](int i, int st) {   // the block's own new rows (positions >= seq) into tile i's stage
    const int t0 = start + i * TILE;
    const int lo = max(t0, seq), hi = min(t0 + TILE, end);
    if (lo < hi) {   // same for every consumer thread
      for (int e = tid; e < (hi - lo) * 8; e += NT) {
        const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
        const int sw = ((c ^ (r & 7)) << 4);
        *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
        *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
      }
      if (L == 8) fence_proxy_async();
    }
    return lo < hi;
  };
  auto ws_acquire = [&](int i, int st) {
    mbar_wait_full(&S.full[st], ((tb + i) / STAGES) & 1);
    const int t0 = start + i * TILE;
    const int lo = max(t0, seq), hi = min(t0 + TILE, end);
    if (lo < hi) {   // same for every consumer thread
      for (int e = tid; e < (hi - lo) * 8; e += NT) {
        const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
        const int sw = ((c ^ (r & 7)) << 4);
        *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
        *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
      }
      if (L == 8) fence_proxy_async();
    }
    return lo < hi;
  };

  // ---- 1. page indices of the first STAGES-1 tiles; raw q / k / v rows into registers ----
  int tidL = tid, partL = part;   // (re-read after the page-index copies are issued)
  constexpr int QPASS = L * 16 / RPP;            // L*16 rows, RPP rows per pass
  const bool has_new = end > seq;
  constexpr int KPASS = (L * 4 + RPP - 1) / RPP; // L*4 rows (k, v of 2 heads), RPP rows per pass
  constexpr bool QDIR = L == 8 && !WS;
  constexpr bool IDXF = !WS;
  {
  if constexpr (!WS) {
#pragma unroll
    for (int y = 0; y < STAGES - 1; ++y) issue_idx(y);
  }
  cp_commit();
  if (!WS && (MODE & 8)) {   // (speculative builds only) a late copy of tid: the q / new-row / table math below cannot be hoisted above the page-index
    // copies (or out of the speculative retry loop to the kernel top)
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tidL));
    partL = tidL & 7;
  }

  if (p.etrig & 2) pdl_launch_dependents();
  pdl_wait(); if (p.etrig & 1) pdl_launch_dependents();   // qkv (q, new k / v, gate) is the preceding kernel's output; nothing above reads or writes it
  // raw q rows: L*16 rows x 128 B = 8 chunks of 16 B per row
  tfor<L * 16 * 8, NT>(tidL, [&](int e) {   // (straight-line: no loop branches on the once-path)
    const int rr = e >> 3, ch = e & 7;
    const int j = rr >> 4, hh = rr & 15;
    cp_async16(smem_u32(&S.qst()[rr * 64 + ch * 8]), p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (16 * pair + hh) * 64 + ch * 8, 16);
  });
  if (has_new) {
    tfor<L * 4 * 8, NT>(tidL, [&](int e) {   // (straight-line: no loop branches on the once-path)
      const int rr = e >> 3, ch = e & 7;
      const int kind = rr / (2 * L), jj = (rr % (2 * L)) >> 1, hh = rr & 1;
      const int col = (kind == 0 ? p.Hq : p.Hq + p.Hkv) * 64 + (2 * pair + hh) * 64 + ch * 8;
      cp_async16(smem_u32(&S.kvst[rr * 64 + ch * 8]), p.qkv + (ix_t)(b * L + jj) * p.ld_qkv + col, 16);
    });
  }
  if (M_CL) cluster_stage_gate<L>(p, S, b, pair);
  // small per-call constants: staged with the same group instead of cold loads in the middle of the prologue
  if (tidL < 8) cp_async16(smem_u32(&S.ifreq[tidL * 4]), p.inv_freq + tidL * 4, 16);
  else if (tidL == 8) cp_async4(smem_u32(&S.scl[0]), p.k_scale);
  else if (tidL == 9) cp_async4(smem_u32(&S.scl[1]), p.v_scale);
  else if (!FLAT && M_COOP && tidL == 10)   // the coop barrier's flag / epoch, early
    cp_async4(smem_u32(&S.sense), p.ws_cnt + 24576 + bp);
  else if (tidL >= 16 && tidL < 16 + L) {
    const int jj = tidL - 16;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_u32(&S.cloc[jj])), "l"(p.cache_loc + b * L + jj));
  }
  cp_commit();
  if (split == 0 && (FLAT || !M_CL)) {  // warm L2 with the gate rows for whichever CTA finishes last
    tfor<L * 16, NT>(tidL, [&](int e) {   // (straight-line: no loop branches on the once-path)
      const __nv_bfloat16* gp = p.qkv + (ix_t)(b * L + (e >> 4)) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + (e & 15)) * 64;
      asm volatile("prefetch.global.L2 [%0];" ::"l"(gp));
    });
  }

  // ---- 2. K/V of the first STAGES-1 tiles in flight as soon as their page indices land ----
  // (per-request kernels): wait for the page-index group only (committed first, 256 B); the q / new
  // k,v / constants group (up to 16 KB) may still be in flight while the K/V copies go out
  cp_wait<IDXF ? 1 : 0>();
  csync<WS, NT>();
  if constexpr (!FLAT && (MODE & 8) != 0) {
    // this CTA's ranges and page indices came from the speculated length (see the kernel); the real
    // cache_seqlens value has landed by now (it was loaded alongside the indices). On a miss, nothing global has been
    // written: drain the copies and let the caller redo the segment with the real length (today's path)
    if (seq_real_ != seq) {
      cp_wait<0>();
      __syncthreads();
      return false;
    }
  }
  if constexpr (!WS) {
    constexpr int PRE = STAGES - 1;   // two streams: one cp.async group per tile, the loop issues pairs
    bool one = false;
    // a CTA with a single fully cached tile (page size 1, caches < 4 GB): its copies straight-line (one
    // shift-add per row), none of the loop / per-row tests / issue_idx past the last tile, then the commits the
    // pipeline's group count expects
    if (ONE && p.off32 && p.lp == 0) {
      one = true;
      const uint32_t kst = smem_u32(S.k), vst = smem_u32(S.v);
      const uint32_t col = (uint32_t)(pair * 128 + cchunk * 16);
      const int cend = min(end, seq);
#pragma unroll
      for (int k = 0; k < TILE / RPP; ++k) {
        const int r = crow0 + RPP * k;
        const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);

          // branch-free:
          // cached rows copy, rows past the range zero-fill (masked out of S; V must be finite), the block's new
          // rows are skipped (written by the patch pass after the new-k/v pass)
          const int pr = start + r;
          const bool cached = pr < cend;
          const bool doit = cached || pr >= end;
          const uint32_t off = ((uint32_t)S.idx[r] << p.lrb) + col;   // (zero-filled index past the cached rows)
          cp_async16_pred(kst + so, p.k_cache + off, cached ? 16 : 0, doit);
          cp_async16_pred(vst + so, p.v_cache + off, cached ? 16 : 0, doit);
            // (the block's new rows: written by the patch pass after the new-k/v pass, as with the general issue)
      }
#pragma unroll
      for (int k = 0; k < STAGES - 1; ++k) cp_commit();
    }
    if (!one) {
#pragma unroll
    for (int k = 0; k < STAGES - 1; ++k) {   // (unrolled: no loop branches; rolled: one copy of the issue code)
      if (k < PRE && k < ntiles) issue_kv(k, false);
      issue_idx(k + STAGES - 1);
      if (k < PRE - 1 || k == STAGES - 2) cp_commit();
    }
    }
  }
  }

  if constexpr (IDXF) {   // the q group (all but the STAGES-1 K/V groups just committed), visible to every thread
    cp_wait<STAGES - 1>();
    csync<WS, NT>();
  }
  // ---- 3. while they load: RoPE table, queries, the block's new keys / values ----
  if (p.rope) {
    tfor<L * 32, NT>(tidL, [&](int e) {   // (straight-line: no loop branches on the once-path)
      const int j = e >> 5, i = e & 31;
      const float ang = (float)(seq + j) * S.ifreq[i];   // fp32 angle, as the reference builds it
      float sv, cv;
      // Cody-Waite reduction mod 2 pi with a 3-part constant (6.25 has 5 significant bits: exact products for
      // |k| < 2^19, angles up to ~3e6), then the hardware sin / cos on [-pi, pi]: ~5e-7 absolute, against
      // ~30 cold instructions (and a Payne-Hanek call above |x| ~ 1e5) for the accurate sincosf
      const float kq = rintf(ang * 0.15915493667125702f);
      float rr = fmaf(-kq, 6.25f, ang);
      rr = fmaf(-kq, 0.03318530693650246f, rr);
      rr = fmaf(-kq, 2.430837753308879e-10f, rr);
      __sincosf(rr, &sv, &cv);
      S.cs[e] = cv;
      S.sn[e] = sv;
    });
  }
  csync<WS, NT>();

  const float kscale = S.scl[0], vscale = S.scl[1];
  const float sl2 = p.scale_log2 * kscale;

  if constexpr (QDIR) {
    // (q_len 8, QDIRECT): four threads per query row, 16 dims each (half the passes of the 8-thread
    // layout, two shuffle levels instead of three, one 16-byte e4m3 store); same math per element
    constexpr int RP4 = NT / 4;                    // rows per pass
    constexpr int QP4 = L * 16 / RP4;
    const int q4 = tidL & 3;
#pragma unroll
    for (int ps = 0; ps < QP4; ++ps) {
      const int rr = ps * RP4 + (tidL >> 2);
      const int j = rr >> 4, hh = rr & 15;
      const uint4 qa = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + q4 * 16]);
      const uint4 qb = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + q4 * 16 + 8]);
      const __nv_bfloat162* ha = reinterpret_cast<const __nv_bfloat162*>(&qa);
      const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&qb);
      float x[16];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 fa = __bfloat1622float2(ha[e]);
        const float2 fb = __bfloat1622float2(hb[e]);
        x[2 * e] = fa.x; x[2 * e + 1] = fa.y;
        x[8 + 2 * e] = fb.x; x[8 + 2 * e + 1] = fb.y;
      }
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 16; ++e) ss += x[e] * x[e];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
      for (int e = 0; e < 16; ++e) x[e] *= r;
      if (p.rope) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int i = q4 * 8 + e;
          const float c = S.cs[j * 32 + i], sn = S.sn[j * 32 + i];
          const float a0 = x[2 * e], a1 = x[2 * e + 1];
          x[2 * e] = a0 * c - a1 * sn;
          x[2 * e + 1] = a0 * sn + a1 * c;
        }
      }
      const int hk4 = hh >> 3, gg4 = hh & 7;
      const int r4 = j * 8 + gg4, kb = q4 * 16;
      *reinterpret_cast<uint4*>(S.q8s + hk4 * 4096 + r4 * 64 + (((kb >> 4) ^ ((r4 >> 1) & 3)) << 4)) =
          make_uint4(e4m3x4f(x[0], x[1], x[2], x[3]), e4m3x4f(x[4], x[5], x[6], x[7]),
                     e4m3x4f(x[8], x[9], x[10], x[11]), e4m3x4f(x[12], x[13], x[14], x[15]));
    }
  } else
#pragma unroll
  for (int ps = 0; ps < QPASS; ++ps) {
    const int rr = ps * RPP + (tidL >> 3);
    const int j = rr >> 4, hh = rr & 15;
    const uint4 qv = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + partL * 8]);
    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
    float x[8];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 f = __bfloat1622float2(h2[e]);
      x[2 * e] = f.x;
      x[2 * e + 1] = f.y;
    }
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
    ss = oct_sum(ss);
    const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int e = 0; e < 8; ++e) x[e] *= r;
    if (p.rope) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int i = partL * 4 + e;
        const float c = S.cs[j * 32 + i], sn = S.sn[j * 32 + i];
        const float a0 = x[2 * e], a1 = x[2 * e + 1];
        x[2 * e] = a0 * c - a1 * sn;
        x[2 * e + 1] = a0 * sn + a1 * c;
      }
    }
    // f16 query pre-scaled to log2 units, staged in the (still free) last pipeline stage
    uint4 qw;
    uint32_t* qwp = reinterpret_cast<uint32_t*>(&qw);
    // (q_len 8 on sm_90 rounds the query to e4m3: keep it unit-RMS like SGLang does -- pre-scaling it by the
    // kv scale would push it into e4m3's subnormals -- and scale the scores instead)
    const float qsc = (L == 8) ? 1.f : sl2;
    const int hk = hh >> 3, gg = hh & 7;
    if constexpr (QDIR) {
      // straight to the e4m3 A tile of the SS QK^T wgmma (64-byte rows, 16-byte chunks swizzled by
      // (row >> 1) & 3), one fp32 -> e4m3 rounding, no f16 staging / re-read
      const int r = j * 8 + gg, kb = partL * 8;
      *reinterpret_cast<uint2*>(S.q8s + hk * 4096 + r * 64 + (((kb >> 4) ^ ((r >> 1) & 3)) << 4) + (kb & 15)) =
          make_uint2(e4m3x4f(x[0], x[1], x[2], x[3]), e4m3x4f(x[4], x[5], x[6], x[7]));
      continue;
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) qwp[e] = pack_h2(x[2 * e] * qsc, x[2 * e + 1] * qsc);
    if constexpr (L == 1) { const uint32_t t1 = qwp[1]; qwp[1] = qwp[2]; qwp[2] = t1; }   // (quad order 0,2,1,3)
    if constexpr (WS) {   // in place over the raw row (same thread, same 16 bytes)
      *reinterpret_cast<uint4*>(S.kvq + rr * 128 + partL * 16) = qw;
    } else {
      uint8_t* qs = (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
      *reinterpret_cast<uint4*>(qs + (j * 8 + gg) * 128 + partL * 16) = qw;
    }
  }
  if constexpr (QDIR) fence_proxy_async();   // the e4m3 q tile (st.shared) is read by the wgmma after the loop's first barrier

  if (has_new) {
#pragma unroll
    for (int ps = 0; ps < KPASS; ++ps) {
      const int rr = ps * RPP + (tidL >> 3);
      const bool live = rr < L * 4;
      const int kind = rr / (2 * L);
      const int jj = (rr % (2 * L)) >> 1, hh = rr & 1;
      float x[8];
      const uint4 kvv = live ? *reinterpret_cast<const uint4*>(&S.kvst[rr * 64 + partL * 8]) : make_uint4(0, 0, 0, 0);
      const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&kvv);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 f = __bfloat1622float2(h2[e]);
        x[2 * e] = f.x;
        x[2 * e + 1] = f.y;
      }
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
      ss = oct_sum(ss);   // every lane of the warp (rows of both kinds share warps)
      float sc;
      if (kind == 0) {
        const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
        for (int e = 0; e < 8; ++e) x[e] *= r;
        if (p.rope && live) {
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int i = partL * 4 + e;
            const float c = S.cs[jj * 32 + i], sn = S.sn[jj * 32 + i];
            const float a0 = x[2 * e], a1 = x[2 * e + 1];
            x[2 * e] = a0 * c - a1 * sn;
            x[2 * e + 1] = a0 * sn + a1 * c;
          }
        }
        sc = __fdividef(1.f, kscale);   // (MUFU.RCP: no IEEE slow-path call and its branches on the once-path;
      } else {                          // exact for the power-of-two scales)
        sc = __fdividef(1.f, vscale);
      }
      if (live) {
        uint32_t w0 = 0, w1 = 0;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          w0 |= (uint32_t)to_e4m3(x[e] * sc) << (8 * e);
          w1 |= (uint32_t)to_e4m3(x[4 + e] * sc) << (8 * e);
        }
        uint8_t* dst = (kind == 0 ? S.kn : S.vn) + jj * ROWB + hh * 64 + partL * 8;
        *reinterpret_cast<uint2*>(dst) = make_uint2(w0, w1);
        const int pos = seq + jj;
        if (pos >= start && pos < end) {
          const int64_t row = S.cloc[jj];
          uint8_t* g8 = const_cast<uint8_t*>(cache_row(kind == 0 ? p.k_cache : p.v_cache, p, row, (2 * pair + hh) * 64 + partL * 8));
          *reinterpret_cast<uint2*>(g8) = make_uint2(w0, w1);
        }
      }
    }
  }
  csync<WS, NT>();
  if (!WS && has_new) {
    // new-token rows of the tiles already issued (their cached rows are in flight with cp.async)
    for (int x = 0; x < (STAGES - 1) && x < ntiles; ++x) {
      const int st = x % STAGES;
#pragma unroll
      for (int k = 0; k < TILE / RPP; ++k) {
        const int r = crow0 + RPP * k;
        const int pos = start + x * TILE + r;
        if (pos >= seq && pos < end) {
          const int sw = ((cchunk ^ (r & 7)) << 4);
          *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + cchunk * 16);
          *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + cchunk * 16);
        }
      }
    }
    if (L == 8) fence_proxy_async();   // new keys written with st.shared, read by the QK wgmma
  }

  // ---- consumer state ----
  constexpr int MT = 1;                    // m-tiles per warp
  constexpr int NROW = (L == 1) ? 1 : 2;   // rows per thread
  // (lane-0 broadcasts, so ptxas keeps them in uniform registers instead of re-deriving them every tile)
  const int hk = __shfl_sync(0xffffffffu, (L == 1) ? (warp & 1) : ((warp & 7) >> 2), 0);      // L==8: warpgroup = KV head
  const int wsub = __shfl_sync(0xffffffffu, (L == 1) ? (warp >> 1) : (warp & 3), 0);    // L==1: key half; L==8: m-tile (tokens 2*wsub, 2*wsub+1)
  const int wgi = hk;          // named barrier of this warpgroup
  float o[MT][8][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int t = 0; t < 8; ++t)
#pragma unroll
      for (int e = 0; e < 4; ++e) o[mt][t][e] = 0.f;
  float m_r[NROW], l_r[NROW];
#pragma unroll
  for (int r = 0; r < NROW; ++r) { m_r[r] = -INFINITY; l_r[r] = 0.f; }
  // tiles with no window / causal / range edge skip the per-element mask
  const int lo_all = (L == 1 || !p.window) ? start : max(start, seq + (L - 1) - p.window + 1);
  const int hi_all = __shfl_sync(0xffffffffu, min(end - 1, seq), 0);

  if constexpr (L == 1) {
  // Q A-fragments (f16, pre-scaled to log2 units) for 4 k-steps of 16 dims: thread holds dims
  // 16*tig + 4*ks + {0,1} (a0) and + {2,3} (a2); the K B-fragments use the same dims.
  uint32_t qa[4][2];
  {
    const uint8_t* qs = WS ? S.kvq + hk * 8 * 128 : (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
    const uint4 l0 = *reinterpret_cast<const uint4*>(qs + g * 128 + 32 * tig);
    const uint4 l1 = *reinterpret_cast<const uint4*>(qs + g * 128 + 32 * tig + 16);
    // (chunk words stored (0, 2, 1, 3): l0 = {ks0 a0, ks1 a0, ks0 a2, ks1 a2}, l1 the same for ks 2, 3)
    qa[0][0] = l0.x; qa[0][1] = l0.y; qa[1][0] = l0.z; qa[1][1] = l0.w;
    qa[2][0] = l1.x; qa[2][1] = l1.y; qa[3][0] = l1.z; qa[3][1] = l1.w;
  }

  for (int i = 0; i < ntiles; ++i) {
    if constexpr (WS) {
      if (ws_acquire(i, (tb + i) % STAGES)) csync<WS, NT>();
    } else {
      cp_wait<STAGES - 2>();
      __syncthreads();
      if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
      issue_idx(i + 2 * STAGES - 2);
      cp_commit();
    }

    const uint8_t* K = S.k + ((tb + i) % STAGES) * STAGE_BYTES;
    const uint8_t* V = S.v + ((tb + i) % STAGES) * STAGE_BYTES;
    const int t0 = start + i * TILE;
    const bool interior = (t0 >= lo_all) && (t0 + TILE - 1 <= hi_all);
    // warp: kv head hk, keys [32*wsub, 32*wsub+32) of the tile
    float s[4][4];
    uint32_t kw[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int key = 32 * wsub + 8 * nt + g;
      const uint4 kb = lds128(K + key * ROWB + (((hk * 4 + tig) ^ (key & 7)) << 4));
      kw[nt][0] = kb.x; kw[nt][1] = kb.y; kw[nt][2] = kb.z; kw[nt][3] = kb.w;
    }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {   // (unpadded quads; even k-steps -> rows g of se, odd -> rows g+8 of so)
      float se[4] = {0.f, 0.f, 0.f, 0.f}, so[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        mma_f16(se, qa[2 * h][0], qa[2 * h][1], qa[2 * h + 1][0], qa[2 * h + 1][1], cvt2(kw[nt][2 * h]), cvt2h(kw[nt][2 * h]));
        mma_f16(so, qa[2 * h][0], qa[2 * h][1], qa[2 * h + 1][0], qa[2 * h + 1][1], cvt2(kw[nt][2 * h + 1]), cvt2h(kw[nt][2 * h + 1]));
      }
      s[nt][0] = se[0] + so[2]; s[nt][1] = se[1] + so[3]; s[nt][2] = 0.f; s[nt][3] = 0.f;
    }
    if (!interior) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int pos = t0 + 32 * wsub + 8 * nt + 2 * tig + e;
          if (pos >= end) s[nt][e] = -INFINITY;
        }
    }
    float mx = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) mx = fmaxf(mx, fmaxf(s[nt][0], s[nt][1]));
    mx = quad_max(mx);
    const float m_new = fmaxf(m_r[0], mx);
    if (m_new != -INFINITY) {
      const float alpha = ex2(m_r[0] - m_new);
      m_r[0] = m_new;
      float ls = 0.f;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const float pv = ex2(s[nt][e] - m_new);
          s[nt][e] = pv;
          ls += pv;
        }
      if constexpr (ONE) {   // (the only tile: o = 0 and l = 0, alpha would only multiply zeros)
        l_r[0] = ls;
      } else {
        l_r[0] = l_r[0] * alpha + ls;
#pragma unroll
        for (int t = 0; t < 8; ++t) { o[0][t][0] *= alpha; o[0][t][1] *= alpha; }
      }
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {   // (timing probe only, wrong results)
        uint32_t b0[8], b1[8];
        load_v_frags(V, 32 * wsub + 16 * ks, hk, g, tig, b0, b1);
        const uint32_t a0 = pack_h2(s[2 * ks][0], s[2 * ks][1]);
        const uint32_t a2 = pack_h2(s[2 * ks + 1][0], s[2 * ks + 1][1]);
#pragma unroll
        for (int t = 0; t < 8; ++t) mma_f16(o[0][t], a0, 0u, a2, 0u, b0[t], b1[t]);
      }
    }
    if constexpr (WS) {   // this warp is done with the stage
      __syncwarp();
      mbar_arrive(&S.empty[(tb + i) % STAGES]);
    }
  }
  pdl_launch_dependents();
  } else {
  // ---- L == 8 on sm_90: QK^T with FP8 wgmma straight from the FP8 K tile in shared memory (warpgroup =
  // KV head, 64 rows = 8 tokens x 8 heads, K-major 128B-swizzled B operand), PV with f16 mma.sync from a
  // per-tile f16 copy of V. Softmax with a lazily updated per-row offset; row sums from a ones column.
  uint8_t* V16 = S.kvq;
  uint32_t qa8[2][4];   // e4m3 A fragments, k-steps of 32 dims
  if constexpr (!QDIR) {
    const uint8_t* qs = (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;   // f16 staging, row = j*8 + g
    const int r0 = 16 * wsub + g, r1 = r0 + 8;
    // producer mode: in place in S.kvq, row j*16 + hk*8 + g
    const uint8_t* q0 = WS ? S.kvq + ((r0 >> 3) * 16 + hk * 8 + (r0 & 7)) * 128 : qs + r0 * 128;
    const uint8_t* q1 = WS ? S.kvq + ((r1 >> 3) * 16 + hk * 8 + (r1 & 7)) * 128 : qs + r1 * 128;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {        // dims 32*ks + 16*hf + 4*tig .. +3
        const int dofs = (32 * ks + 16 * hf + 4 * tig) * 2;
        const uint2 lo = *reinterpret_cast<const uint2*>(q0 + dofs);
        const uint2 hi = *reinterpret_cast<const uint2*>(q1 + dofs);
        qa8[ks][2 * hf] = pack_e4m3x4(lo.x, lo.y);
        qa8[ks][2 * hf + 1] = pack_e4m3x4(hi.x, hi.y);
      }
    }
       // the A tile for the SS QK^T wgmma
#pragma unroll
      for (int ks = 0; ks < 2; ++ks)
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int kb = 32 * ks + 16 * hf + 4 * tig;
          *reinterpret_cast<uint32_t*>(S.q8s + hk * 4096 + r0 * 64 + (((kb >> 4) ^ ((r0 >> 1) & 3)) << 4) + (kb & 15)) =
              qa8[ks][2 * hf];
          *reinterpret_cast<uint32_t*>(S.q8s + hk * 4096 + r1 * 64 + (((kb >> 4) ^ ((r1 >> 1) & 3)) << 4) + (kb & 15)) =
              qa8[ks][2 * hf + 1];
        }
      fence_proxy_async();   // read by the wgmma after the loop's first barrier

  }
  float cr[2] = {0.f, 0.f};   // per-row offsets (log2 units), rows g and g+8
  const float ssc = sl2;   // raw score -> log2 units
  // the lazy-max test on raw scores against (offset + 8) / ssc (ssc > 0), updated with the offset
  float thr[2] = {0.f, 0.f};
  float lacc[4] = {0.f, 0.f, 0.f, 0.f};
  bool first = true;
     // the zero init stays before the loop: ptxas had sunk these moves into the first QK^T
    float* oz = &o[0][0][0];   // wgmma's pipeline stage (warning C7515: every wgmma of the kernel serialized)
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(oz[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);

  const int ckey = tid >> 2, cq = tid & 3;   // V conversion: key, two 16-byte chunks
  // FP8 PV: the per-CTA kernels (the flat kernel's register budget serializes its wgmmas: measured slower)
  // transpose roles (warpgroup = head): warp wq takes keys 16wq..16wq+15, lane = (q, w) of the ldmatrix fragments
  const int vwq = warp & 3, vq = lane & 3, vw = lane >> 2;   // (warp: uniform)
  const uint32_t vsel0 = (vw >= 4) ? 0x7531u : 0x6420u, vsel1 = (vw >= 4) ? 0x6420u : 0x7531u;
  const int vr0 = (vw >= 4) ? 1 : 0;   // rows d + vr0 then d + 1 - vr0 (bank spread)
  // hoisted addressing (registers are tight in the flat kernel): V^T row n = 16*dgrp + 2*vw + r has swizzle chunk
  // vwq ^ (vw & 3) for every dgrp, so the 8 stores per tile are one per-thread base plus immediates; the two
  // ldmatrix rows are key = 16*vwq + 8*(mat & 1) + (lane & 7) with chunk (4*hk + 2u + (mat >> 1)) ^ (lane & 7)
  const uint32_t vt_off0 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * vr0;
  const uint32_t vt_off1 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * (1 - vr0);
  const int vkey_t = 16 * vwq + 8 * ((lane >> 3) & 1) + (lane & 7);
  const uint32_t vld_off0 = vkey_t * ROWB + (((4 * hk + 0 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
  // the V^T stores as two stmatrix.x4 per thread (instead of eight 4-byte stores). For ldmatrix group u,
  // matrix m = 2*g2 + ab holds, in row j, the 16 key bytes of V^T row 16(2u+g2) + 2j + (ab ^ (j >= 4)) (the same
  // rows and the same half swap for bank spread as the per-thread stores: thread (q, w) supplies row j = w)
  const int stj = lane & 7, stm = lane >> 3;
  const uint32_t vst_off = 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((vwq ^ (stj & 3)) << 4);
  // (per-request kernels: stmatrix measured vs16 -2.5%, vs1/vs32 -1.5%, vf1 -1%; the flat kernel: +0..1.5%)
  constexpr bool STSM_ON = !FLAT;
  // P fragments of the in-flight PV wgmma: kept live (fenced) until the next wgmma wait, so the compiler cannot
  // hand their registers to anything the next tile writes before that
  uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
  // per-tile addressing as loop-carried values instead of re-derived from (tb + i) every tile: stage and
  // full-barrier phase counters, wgmma descriptors as base + stage offset (the 14-bit address field takes it without
  // a carry: shared memory < 256 KB), the V^T buffer and its descriptor toggled, new-row tiles found once
  // per-request (non-producer) q8 kernels with the split PV and the consumers' own V^T
  constexpr bool LSYNCN = !WS && !FLAT;
  constexpr bool LSYNC = WS;
  int st_c = tb % STAGES;
  uint32_t ph_c = (uint32_t)(tb / STAGES) & 1u;
  // descriptor low words broadcast from lane 0: a shuffle result is uniform and is not rematerialized, so the
  // bases stay in uniform registers (the high words are constants); +st*512 / +2 never carry out of the low word
  const uint32_t qlo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.q8s) + hk * 4096) >> 4) | 0x10000u, 0);
  const uint32_t klo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.k) + hk * 64) >> 4) | 0x10000u, 0);
  const uint64_t qdesc0 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | qlo0;
  const uint32_t vsrc0 = smem_u32(S.v);
  uint8_t* vtb_c = S.kvq + hk * 4608;
  const uintptr_t vtb_x = uintptr_t(S.kvq + hk * 4608) ^ uintptr_t(S.kvq + (2 + hk) * 4608);
  uint64_t vdesc_c = desc_sw64(smem_u32(S.kvq + hk * 4608));
  const uint64_t vdesc_x = vdesc_c ^ desc_sw64(smem_u32(S.kvq + (2 + hk) * 4608));
  const int i_new = seq > start ? (seq - start) / TILE : 0;   // first tile that can hold the block's new rows
  // interior tiles (no mask) are i in [i_lo, i_lo + i_span], found once (shuffled: kept uniform)
  uint32_t i_lo = 0, i_span = 0;

  // (producer mode): the common tiles -- no mask, no new rows (every key before the block's first new
  // position seq) -- are i in [r_lo, r_lo + r_span], found once; the per-tile test is then one compare, and t0, the
  // exact mask test and the new-row patch run only on the rare tiles
  uint32_t r_lo = 0x7fffffffu, r_span = 0u;
  if constexpr (WS) {
    const int hi2 = min(end - 1, seq - 1);
    const int a = (lo_all - start + TILE - 1) / TILE;
    const int z = hi2 - (TILE - 1) - start;
    const int bz = z >= 0 ? z / TILE : -1;
    r_lo = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)a : 0x7fffffffu, 0);
    r_span = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)(bz - a) : 0u, 0);
  }
  // (flat producer mode): the two KV heads' warpgroups take turns in the exponential phase (named barriers
  // 5 / 6), so the 4 consumer warps of an SMSP do not all queue on the MUFU unit at once (the exps segment
  // takes ~650-820 cycles for ~110 instructions; both warpgroups start each tile together on the same stage)

  int i_cur = 0, cnt2 = 0;   // F2: this warpgroup's claimed tile, and how many it has taken

  const int nit = ntiles;
  constexpr int UNR8 = WS ? 2 : 1;   // (pragma arguments are not macro-expanded;
  // plain split-KV with many tiles per CTA (b32 q8 sliding: 9) gains from the unroll, 1-tile coop grids lose)
#pragma unroll (UNR8)
  for (int jj = 0; jj < nit; ++jj) {
    const int i = jj;   // S2: tiles 2jj and 2jj + 1; F2: claimed

      if constexpr (WS) {
      // tile i landed (+ new rows); previous tile's PV of this warpgroup done (its V16 half is free). The two
      // warpgroups (one per KV head) only meet when both must: tile 0 (q staging) and tiles with new rows.
      bool patched;

        mbar_wait_full(&S.full[st_c], ph_c);
        patched = ((uint32_t)i - r_lo > r_span) && (i >= i_new) && ws_patch_ni<L, NT, false>(&S, i, st_c, start, seq, end, tid);

      if (patched || i == 0) csync<WS, NT>();
      // (FP8 PV: V^T is double-buffered and each warp's wgmma wait already covers the PV that read this tile's
      // buffer, so the tile needs no warpgroup barrier before its transpose)
    } else {
      cp_wait<STAGES - 2>();   // (timing probe only, wrong results)
      __syncthreads();       // tile i landed; previous tile's PV done (V16 free)
    }

    const int st = st_c;

    float s[32];
    wgmma_fence();

      const uint32_t kl = klo0 + (uint32_t)(st * (STAGE_BYTES >> 4));
      const uint64_t kd = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | kl;
      const uint64_t kd2 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | (kl + 2u);
      const uint64_t qd2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 2u);

       wgmma_m64n64k32_e4m3_ss(s, qdesc0, kd, 0);
      wgmma_m64n64k32_e4m3_ss(s, qd2, kd2, 1);

    wgmma_commit();
    if constexpr (!WS) {   // the copies for tile i + STAGES - 1
      if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
      issue_idx(i + 2 * STAGES - 2);
      cp_commit();
    }
    if constexpr (FLAT) {
      // the previous tile's PV (committed before this QK^T) is done: its P registers are free for the transpose
      // below (the flat kernel's 104-register consumers spilled there) and o / lacc are settled
      wgmma_wait<1>();
#pragma unroll
      for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
      float* od0 = &o[0][0][0];
#pragma unroll
      for (int e = 0; e < 32; ++e) reg_fence(od0[e]);
#pragma unroll
      for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
    }
    uint8_t* V16t = V16 + 0;   // PV reads it asynchronously: double buffer
    // this head's V^T for this tile (PV reads it asynchronously: double buffer per stream)
    uint8_t* vtb = vtb_c;

      if (jj == 0) {   // rows 64..71 of this head's two V^T buffers: e4m3 ones (0x38), so the PV
                                     // wgmma also produces the row sums (after the first barrier: the q staging shares this space)
        const int wt = tid & 127;
        *reinterpret_cast<uint2*>(S.kvq + ((0 + (wt >> 6)) * 2 + hk) * 4608 + 4096 + (wt & 63) * 8) =
            make_uint2(0x38383838u, 0x38383838u);
      }

         // meanwhile: this head's V tile -> V^T (FP8, 72 x 64, keys in P-register order: k = 4q + 2h + b for
        // key = 8h + 2q + b within each 16-key block), two ldmatrix.trans (b16 pairs) + byte permutes per thread
      const uint32_t vsrc = vsrc0 + st * STAGE_BYTES;
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        uint32_t r0, r1, r2, r3;
        ldsm_x4_t(vsrc + (u ? (vld_off0 ^ 32u) : vld_off0), r0, r1, r2, r3);   // (off1 == off0 ^ 32)
        // r0/r1: dims group 2u (h = 0 / 1), r2/r3: dims group 2u+1
        if constexpr (STSM_ON) {
          stsm_x4(smem_u32(vtb) + vst_off + 2048 * u, prmt(r0, r1, vsel0), prmt(r0, r1, vsel1), prmt(r2, r3, vsel0),
                  prmt(r2, r3, vsel1));
        } else {
#pragma unroll
        for (int g2 = 0; g2 < 2; ++g2) {
          const uint32_t R0 = g2 ? r2 : r0, R1 = g2 ? r3 : r1;
          const uint32_t w0 = prmt(R0, R1, vsel0), w1 = prmt(R0, R1, vsel1);
          *reinterpret_cast<uint32_t*>(vtb + vt_off0 + 1024 * (2 * u + g2)) = w0;   // row 16(2u+g2) + 2vw + vr0
          *reinterpret_cast<uint32_t*>(vtb + vt_off1 + 1024 * (2 * u + g2)) = w1;   // row 16(2u+g2) + 2vw + 1 - vr0
        }
        }
      }
      if (!LSYNC && !LSYNCN) fence_proxy_async();   // V^T written with st.shared, read by the PV wgmma

      if (LSYNC || LSYNCN) {   // (/ N: fence + barrier just before the PV)
    } else wgsync(wgi);   // this head's V16 / V^T ready
                              // V16 ready
    wgmma_wait<0>();
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(s[e]);

#pragma unroll
      for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));

    if constexpr (WS) {   // K (wgmma) and V (conversion) of the stage are consumed
      mbar_arrive(&S.empty[st]);
    }

    const bool common_t = WS && ((uint32_t)i - r_lo <= r_span);
    const int t0 = start + i * TILE;
    const bool interior = common_t || ((t0 >= lo_all) && (t0 + TILE - 1 <= hi_all));
    if (!interior) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int pj = seq + 2 * wsub + hf;
        const int vlo = p.window ? max(start, pj - p.window + 1) : start;
        const int vhi = min(end - 1, pj);
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int pos = t0 + 8 * nt + 2 * tig + e;
            if (pos < vlo || pos > vhi) s[4 * nt + 2 * hf + e] = -INFINITY;
          }
      }
    }
    // after a segment's first tile the offset test runs on the packed P instead of on 32 row-max steps: an
    // e4m3 byte above 0x78 (P > 256, i.e. a score past the offset + 8) sets bit 7 when 0x07 is added to every byte
    // (P >= 0: no carry between bytes); the (rare) hit moves the offset and repacks that half (see the PV loop)
    constexpr bool PCHK = WS;
    const bool chk = PCHK && !first;
    float mlo = -INFINITY, mhi = -INFINITY;
    if (!chk) {
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      mlo = fmaxf(mlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
      mhi = fmaxf(mhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
    }
    }
    // the threshold check needs no row reduction: any element past the offset + 8 shows in its own thread's
    // partial max; only the (rare) offset move and the first tile reduce over the row's quad
    if (!chk) {
      mlo *= ssc;   // scores -> log2 units (ssc > 0; ssc = 1 when the query was pre-scaled)
      mhi *= ssc;
    }
    float dlo, dhi;
    if (first) {
       mlo = quad_max(mlo); mhi = quad_max(mhi);

      dlo = (mlo == -INFINITY) ? 0.f : mlo;
      dhi = (mhi == -INFINITY) ? 0.f : mhi;
      cr[0] = dlo; cr[1] = dhi;

      first = false;
    } else {
      dlo = cr[0]; dhi = cr[1];
      if (!PCHK && __any_sync(0xffffffffu, (mlo > cr[0] + 8.f || mhi > cr[1] + 8.f))) {
        // rare: a score grew past 2^8 relative to the offset -> move the offset up, rescale the state
         mlo = quad_max(mlo); mhi = quad_max(mhi);    // (warp-uniform branch: full-mask shuffles)

        const float nlo = fmaxf(mlo, cr[0]), nhi = fmaxf(mhi, cr[1]);
        const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
        // (the previous tile's PV wgmma completed at this tile's wgmma wait)
#pragma unroll
        for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
        lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;   // (FP8 PV: the row sums live here too)
        cr[0] = nlo; cr[1] = nhi;
        dlo = nlo; dhi = nhi;

      }
    }
       // my turn for the exponentials

       // P (e4m3, registers, k-steps of 32 permuted keys) x V^T (e4m3, K-major, 72 columns: 64 dims + 8 copies of
        // the row sum) as an asynchronous wgmma; the next tile's wgmma wait covers it before P, o or V^T are reused
      constexpr bool PK2 = PCHK;
      if constexpr (PK2) {
        auto pack2 = [&]() {   // both halves of P from the scores (32 independent chains)
#pragma unroll
          for (int kk = 0; kk < 2; ++kk) {
            const float* sv = s + 16 * kk;
            pa[kk][0] = e4m3x4f(ex2(fmaf(sv[0], ssc, -dlo)), ex2(fmaf(sv[1], ssc, -dlo)), ex2(fmaf(sv[4], ssc, -dlo)), ex2(fmaf(sv[5], ssc, -dlo)));
            pa[kk][1] = e4m3x4f(ex2(fmaf(sv[2], ssc, -dhi)), ex2(fmaf(sv[3], ssc, -dhi)), ex2(fmaf(sv[6], ssc, -dhi)), ex2(fmaf(sv[7], ssc, -dhi)));
            pa[kk][2] = e4m3x4f(ex2(fmaf(sv[8], ssc, -dlo)), ex2(fmaf(sv[9], ssc, -dlo)), ex2(fmaf(sv[12], ssc, -dlo)), ex2(fmaf(sv[13], ssc, -dlo)));
            pa[kk][3] = e4m3x4f(ex2(fmaf(sv[10], ssc, -dhi)), ex2(fmaf(sv[11], ssc, -dhi)), ex2(fmaf(sv[14], ssc, -dhi)), ex2(fmaf(sv[15], ssc, -dhi)));
          }
        };
        pack2();
        if (chk) {
          // an e4m3 byte above 0x78 (P > 256: a score past its row's offset + 8) sets bit 7 when 0x07 is added
          constexpr uint32_t PB = 0x07070707u;
          const uint32_t ov = ((pa[0][0] + PB) | (pa[0][1] + PB) | (pa[0][2] + PB) | (pa[0][3] + PB) |
                               (pa[1][0] + PB) | (pa[1][1] + PB) | (pa[1][2] + PB) | (pa[1][3] + PB)) & 0x80808080u;
          if (__any_sync(0xffffffffu, ov != 0u)) {
            // rare: offsets up to the tile's row maxima, state rescaled (no PV of this tile issued yet; the previous
            // tile's finished at its end), both halves repacked (P <= 1 afterwards: one pass)
            float hlo = -INFINITY, hhi = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
              hlo = fmaxf(hlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
              hhi = fmaxf(hhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
            }
            hlo = quad_max(hlo) * ssc;
            hhi = quad_max(hhi) * ssc;
            const float nlo = fmaxf(hlo, cr[0]), nhi = fmaxf(hhi, cr[1]);
            const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
#pragma unroll
            for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
            lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;
            cr[0] = nlo; cr[1] = nhi;
            dlo = nlo; dhi = nhi;
            pack2();
          }
        }
        float* odk = &o[0][0][0];
#pragma unroll
        for (int e = 0; e < 32; ++e) reg_fence(odk[e]);
#pragma unroll
        for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
        for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
        if constexpr (LSYNC) {   // every warp's V^T for this tile written (and visible to the async proxy)
          fence_proxy_async();
          wgsync(wgi);
        }
        wgmma_fence();

          wgmma_m64n72k32_e4m3(odk, lacc, pa[0], vdesc_c);
          wgmma_m64n72k32_e4m3(odk, lacc, pa[1], vdesc_c + 2);

        wgmma_commit();
      }
#pragma unroll
      for (int kk = 0; kk < (PK2 ? 0 : 2); ++kk) {
        const float* sv = s + 16 * kk;
#define EXQ(x, q) ex2(x)
        bool rchk = chk;   // one retry at most: after the offset move every finite P is <= 1 (NaN / garbage scores
                           // would otherwise retrigger the check forever: the SASS oracle's value-perturbing probe hung)
#pragma unroll 1
        for (;;) {   // (repeated once after a rare offset move; otherwise a single pass)
        pa[kk][0] = e4m3x4f(EXQ(fmaf(sv[0], ssc, -dlo), 0), EXQ(fmaf(sv[1], ssc, -dlo), 1), EXQ(fmaf(sv[4], ssc, -dlo), 2), EXQ(fmaf(sv[5], ssc, -dlo), 3));
        pa[kk][1] = e4m3x4f(EXQ(fmaf(sv[2], ssc, -dhi), 0), EXQ(fmaf(sv[3], ssc, -dhi), 1), EXQ(fmaf(sv[6], ssc, -dhi), 2), EXQ(fmaf(sv[7], ssc, -dhi), 3));
        pa[kk][2] = e4m3x4f(EXQ(fmaf(sv[8], ssc, -dlo), 0), EXQ(fmaf(sv[9], ssc, -dlo), 1), EXQ(fmaf(sv[12], ssc, -dlo), 2), EXQ(fmaf(sv[13], ssc, -dlo), 3));
        pa[kk][3] = e4m3x4f(EXQ(fmaf(sv[10], ssc, -dhi), 0), EXQ(fmaf(sv[11], ssc, -dhi), 1), EXQ(fmaf(sv[14], ssc, -dhi), 2), EXQ(fmaf(sv[15], ssc, -dhi), 3));
        if constexpr (!PCHK) break;
        else {
          if (!rchk) break;
          {
            // (test hook, a hit at P > 1 instead of P > 256: exercises the offset move on most tiles)
            constexpr uint32_t PB = 0x07070707u;
            const uint32_t ov = ((pa[kk][0] + PB) | (pa[kk][1] + PB) | (pa[kk][2] + PB) | (pa[kk][3] + PB)) & 0x80808080u;
            if (!__any_sync(0xffffffffu, ov != 0u)) break;
            {
              // rare: a score of this half passed its row's offset + 8: offsets up to the half's row maxima,
              // state rescaled (half 0's PV wgmma finished first), this half repacked
              float hlo = fmaxf(fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[4], sv[5])), fmaxf(fmaxf(sv[8], sv[9]), fmaxf(sv[12], sv[13])));
              float hhi = fmaxf(fmaxf(fmaxf(sv[2], sv[3]), fmaxf(sv[6], sv[7])), fmaxf(fmaxf(sv[10], sv[11]), fmaxf(sv[14], sv[15])));
              hlo = quad_max(hlo) * ssc;
              hhi = quad_max(hhi) * ssc;
              const float nlo = fmaxf(hlo, cr[0]), nhi = fmaxf(hhi, cr[1]);
              const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
              if ((kk == 1)) {   // (a PV wgmma may still accumulate into o)
                wgmma_wait<0>();
                float* odw = &o[0][0][0];
#pragma unroll
                for (int e = 0; e < 32; ++e) reg_fence(odw[e]);
#pragma unroll
                for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
              }
#pragma unroll
              for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
              lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;
              cr[0] = nlo; cr[1] = nhi;
              dlo = nlo; dhi = nhi;
              rchk = false;
            }
          }
        }
        }   // (pack / check loop)
#undef EXQ
           // each half of P goes to the tensor cores as soon as it is packed
          float* od = &o[0][0][0];
          if constexpr (LSYNCN) {   // every warp's V^T for this tile written (and visible to the async proxy)
            if (kk == 0) {
              fence_proxy_async();
              wgsync(wgi);
            }
          }
          if (kk == 0) {
#pragma unroll
            for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
            for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
          }
#pragma unroll
          for (int e = 0; e < 4; ++e) asm volatile("" : "+r"(pa[kk][e]));
          wgmma_fence();
          wgmma_m64n72k32_e4m3(od, lacc, pa[kk], vdesc_c + 2 * kk);

          wgmma_commit();

      }

      float* od = &o[0][0][0];

           // done before the next tile (no wgmma in flight across the loop edge)
          wgmma_wait<0>();
#pragma unroll
          for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
          for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
          for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));

          // (!PVSPLIT)

      if (++st_c == STAGES) { st_c = 0; ph_c ^= 1u; }
      vtb_c = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(vtb_c) ^ vtb_x);
      vdesc_c ^= vdesc_x;

  }
  pdl_launch_dependents();

  wgmma_wait<0>();

#pragma unroll
    for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));

  {
    float* od = &o[0][0][0];
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
  }

  m_r[0] = first ? -INFINITY : cr[0];
  m_r[1] = first ? -INFINITY : cr[1];
  l_r[0] = 0.25f * lacc[0];   // every lane of the quad holds the full row sum; the epilogue quad-sums
  l_r[1] = 0.25f * lacc[2];

  }

  // ---- merge: rescale to the fixed reference 2^0 and accumulate with FP32 atomics ----
  bool do_red = true;
     // stream 1's state was merged into stream 0
  if (L == 1) {
    // warps 2,3 (second key half) hand their state to warps 0,1 (same heads) through shared memory
    // (outside cluster mode both halves add their own rescaled state to the workspace instead)
    cp_wait<0>();
    csync<WS, NT>();
    float* xs = reinterpret_cast<float*>(S.k) + ((warp & 1) * 32 + lane) * 18;
    if (wsub == 1) {
      xs[0] = m_r[0];
      xs[1] = l_r[0];
#pragma unroll
      for (int t = 0; t < 8; ++t) { xs[2 + 2 * t] = o[0][t][0]; xs[3 + 2 * t] = o[0][t][1]; }
    }
    csync<WS, NT>();
    if (wsub == 0) {
      const float m1 = xs[0], l1 = xs[1];
      const float mm = fmaxf(m_r[0], m1);
      const float f0 = (m_r[0] == -INFINITY) ? 0.f : ex2(m_r[0] - mm);
      const float f1 = (m1 == -INFINITY) ? 0.f : ex2(m1 - mm);
      m_r[0] = mm;
      l_r[0] = l_r[0] * f0 + l1 * f1;
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        o[0][t][0] = o[0][t][0] * f0 + xs[2 + 2 * t] * f1;
        o[0][t][1] = o[0][t][1] * f0 + xs[3 + 2 * t] * f1;
      }
    } else {
      do_red = false;
    }
  }
  if (M_CL) {
    cp_wait<0>();
    csync<WS, NT>();
    float* PB = reinterpret_cast<float*>(S.k);
    float* PL = PB + L * 16 * 64;
    // two tile streams (Cfg::S2): stream 0 writes its rows, then stream 1 (same rows) adds its own
#pragma unroll 1
    for (int ph = 0; ph < 1; ++ph) {
    if (ph == 1) csync<WS, NT>();
    const bool mine = true;
#pragma unroll
    for (int r = 0; r < NROW; ++r) {
      const int mt = r >> 1, hf = r & 1;
      const int j = (L == 1) ? 0 : 2 * (wsub + mt) + hf;
      const int row = j * 16 + hk * 8 + g;
      const float lsum = quad_sum(l_r[r]);
      if (do_red && mine) {
        const float f = (m_r[r] == -INFINITY) ? 0.f : ex2(fminf(m_r[r], 126.f));
        if constexpr (L == 1) {   // permuted dims: n-tile t, column c <-> dim 16*tig + 8*c + t
#pragma unroll
          for (int c = 0; c < 2; ++c)
#pragma unroll
            for (int t4 = 0; t4 < 8; t4 += 4)
              *reinterpret_cast<float4*>(&PB[row * 64 + 16 * tig + 8 * c + t4]) =
                  make_float4(o[mt][t4][2 * hf + c] * f, o[mt][t4 + 1][2 * hf + c] * f,
                              o[mt][t4 + 2][2 * hf + c] * f, o[mt][t4 + 3][2 * hf + c] * f);
        } else {                  // natural dims: n-tile t, column c <-> dim 8*t + 2*tig + c
#pragma unroll
          for (int t = 0; t < 8; ++t) {
            float2* d2 = reinterpret_cast<float2*>(&PB[row * 64 + 8 * t + 2 * tig]);
            const float2 pv = ph ? *d2 : make_float2(0.f, 0.f);
            *d2 = make_float2(pv.x + o[mt][t][2 * hf] * f, pv.y + o[mt][t][2 * hf + 1] * f);
          }
        }
        if (tig == 0) PL[row] = (ph ? PL[row] : 0.f) + lsum * f;
      }
    }
    }
    csync<WS, NT>();
    cluster_finish<L>(p, S, b, pair, n_keys, chunk);
    return true;
  }
  // BULKRED (q_len 1 per-request kernels, not the one-tile-per-split builds): the partial goes to shared memory (the V
      // stages; the K stages hold the exchange) in the workspace's own row layout ([16][72]: dims, the row sum in column 64,
      // pad) and one TMA bulk reduction adds it into the workspace below
      constexpr bool BULKRED = PADWS;
      constexpr int PSTR = WSR<PADWS>::STR;                        // smem partial row stride (floats)
      float* pbuf = reinterpret_cast<float*>(S.v);
      if (do_red) {   // (one branch, not one per row: the post-loop merge runs straight-line from a cold cache)
    #pragma unroll
      for (int r = 0; r < NROW; ++r) {
    const int mt = r >> 1, hf = r & 1;
    const int j = (L == 1) ? 0 : 2 * (wsub + mt) + hf;
    const int hh = hk * 8 + g;
    const float lsum = quad_sum(l_r[r]);
    const float f = (m_r[r] == -INFINITY) ? 0.f : ex2(fminf(m_r[r], 126.f));
    float* acc = p.ws_acc + ((ix_t)((bp * p.nc + copy) * L + j) * 16 + hh) * WSR<PADWS>::STR;
        if constexpr (BULKRED) {   // permuted dims (see below): float4 of n-tiles t4..t4+3 at dim 16*tig + 8*c + t4
    #pragma unroll
          for (int c = 0; c < 2; ++c)
    #pragma unroll
            for (int t4 = 0; t4 < 8; t4 += 4)
              *reinterpret_cast<float4*>(pbuf + hh * PSTR + 16 * tig + 8 * c + t4) =
                  make_float4(o[mt][t4][2 * hf + c] * f, o[mt][t4 + 1][2 * hf + c] * f,
                              o[mt][t4 + 2][2 * hf + c] * f, o[mt][t4 + 3][2 * hf + c] * f);
          if (tig == 0) {   // the row sum in column 64, the pad zeroed (the bulk op adds whole rows)
            *reinterpret_cast<float4*>(pbuf + hh * PSTR + WSL) = make_float4(lsum * f, 0.f, 0.f, 0.f);
            *reinterpret_cast<float4*>(pbuf + hh * PSTR + WSL + 4) = make_float4(0.f, 0.f, 0.f, 0.f);
          }
          continue;
        } else if constexpr (L == 1) {
    #pragma unroll
          for (int c = 0; c < 2; ++c)
#pragma unroll
        for (int t4 = 0; t4 < 8; t4 += 4)
          red_v4(acc + 16 * tig + 8 * c + t4, o[mt][t4][2 * hf + c] * f, o[mt][t4 + 1][2 * hf + c] * f,
                 o[mt][t4 + 2][2 * hf + c] * f, o[mt][t4 + 3][2 * hf + c] * f);
    } else {
      // 16-byte atomics (half the L2 atomic operations of 8-byte ones): lane pairs (tig, tig ^ 1) swap halves so
      // each lane holds 4 consecutive dims: even tig keeps t even, odd tig keeps t odd (dims 8t + 4(tig >> 1) + 0..3)
      const bool odd = tig & 1;
#pragma unroll
      for (int t = 0; t < 8; t += 2) {
        // mine: (t, 2tig..2tig+1) and (t+1, same); partner's: same t's at 2(tig^1)..
        const float a0 = o[mt][t][2 * hf] * f, a1 = o[mt][t][2 * hf + 1] * f;
        const float b0 = o[mt][t + 1][2 * hf] * f, b1 = o[mt][t + 1][2 * hf + 1] * f;
        // even lane sends its t+1 pair, odd lane sends its t pair
        const float s0 = odd ? a0 : b0, s1 = odd ? a1 : b1;
        const float r0 = __shfl_xor_sync(0xffffffffu, s0, 1), r1 = __shfl_xor_sync(0xffffffffu, s1, 1);
        // even lane: t (dims 2tig, 2tig+1, then the partner's); odd lane: t+1 (the partner's, then mine) -- selects,
        // one atomic, no branch
        red_v4(acc + 8 * (t + (odd ? 1 : 0)) + 4 * (tig >> 1), odd ? r0 : a0, odd ? r1 : a1, odd ? b0 : r0, odd ? b1 : r1);
      }
    }
    if (tig == 0) red_f32(WSL_AT(PADWS, ((bp * p.nc + copy) * L + j) * 16 + hh), lsum * f);
      }
      }
      if constexpr (BULKRED) {
        fence_proxy_async();   // the partial's st.shared, visible to the async proxy
        csync<WS, NT>();
        if (tid == 0) {
          bulk_red_add_f32(p.ws_acc + ((ix_t)((bp * p.nc + copy) * L) * 16) * WSR<PADWS>::STR, pbuf,
                           L * 16 * WSR<PADWS>::STR * 4);
          bulk_commit();
          bulk_wait_all();
          fence_proxy_async_global();   // ... performed, and ordered (through the CTA barrier) before the ticket's release
        }
      }
      // (last-CTA finalizes): no per-thread fences; one acq_rel atomic by thread 0 after the CTA barrier
  // releases every thread's reds (cumulativity through bar.sync, as CUTLASS's semaphore release) and acquires the
  // others' for the last CTA's reads
  const bool mode1 = !((FLAT && (L == 8)) && M_COOP) && !(!FLAT && M_COOP);
  // the same for the cooperative grids (the barrier's arrive is an acq_rel atomic after a CTA barrier)
  if (!(mode1 || !mode1)) gpu_fence();
  csync<WS, NT>();
  if ((FLAT && (L == 8)) && M_COOP) {
    // flat cooperative mode: every request is finalized after all CTAs have merged all their segments
  } else if (!FLAT && M_COOP) {
    // ---- all splits of this (request, kv pair) are resident: wait for every split's merge, then each
    // CTA finalizes its own slice of the rows (instead of one CTA doing all of them)
    // (the slice arithmetic first: it does not depend on the merge, so its divisions leave the barrier's chain)
    const int split_idx = (int)blockIdx.x;
    int nact = fdiv_i(n_keys + chunk - 1, chunk);    // splits with keys
    int R = fdiv_i(L * 16 + nact - 1, nact);          // rows per CTA
    // keep both divisions above the barrier wait (ptxas otherwise sinks them below the spin, where
    // they are first used); volatile asm keeps program order
    asm volatile("" : "+r"(nact), "+r"(R));
      if (tid == 0) {
      // two key counters alternating per launch (parity = this slot's epoch, read in the prologue): the last split
      // to arrive resets the OTHER counter (unused until the next launch) and bumps the epoch, so nobody needs a
      // departure counter (no atomic round trip at the very end of the kernel)
      const int ep = S.sense;
      int* c = p.ws_cnt + ((ep & 1) ? 12288 : 8192) + bp;
      const int mine = end - start;
      int old;
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(c), "r"(mine) : "memory");

      if (old + mine == n_keys) {
        p.ws_cnt[((ep & 1) ? 8192 : 12288) + bp] = 0;
        p.ws_cnt[24576 + bp] = ep + 1;
      } else {
        int v;
        SPIN_T0;
        for (;;) {
          asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(c) : "memory");
          if (v >= n_keys) break;
          SPIN_CHECK;
          __nanosleep(64);
        }
      }
    } else if (tid == 0) {
      atomicAdd(p.ws_cnt + bp, end - start);
      int v;
      SPIN_T0;
      for (int spin = 0;; ++spin) {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt + bp) : "memory");
        if (v >= n_keys) break;
        SPIN_CHECK;

        __nanosleep(64);
      }
    }
    csync<WS, NT>();
    const int r_lo = split_idx * R, r_hi = min(L * 16, r_lo + R);
    const int part = tid & 7;
    for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {   // warp-uniform trip count (shuffles below)
      const int rr = rbase + (tid >> 3);
      const bool act = rr < r_hi;
      const int j = act ? rr >> 4 : 0, hh = act ? rr & 15 : 0;
      const uint4 graw = act ? *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
                             : make_uint4(0, 0, 0, 0);
      float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float lsum = 0.f;
      sum_copies<L, PADWS>(p, bp, j, hh, part, act, y, lsum);
      const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) { y[e] = pr8(y[e] * inv); ss += y[e] * y[e]; }
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
      uint4 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 gt = __bfloat1622float2(g2[e]);
        const float s0 = sigm(gt.x), s1 = sigm(gt.y);
        __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
        ow[e] = *reinterpret_cast<uint32_t*>(&r2);
      }
      if (act) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
    }

  } else {
  if (tid == 0) {
    const int mine = end - start;
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(p.ws_cnt + bp), "r"(mine) : "memory");

    S.flag = (old + mine == n_keys);
  }
  csync<WS, NT>();
  if (S.flag) {

  // ---- last CTA: sum the copies, normalize, rmsnorm * sigmoid(gate), store; reset the workspace ----
  if (p.nc == 1) {
    fin_nc1<L, PADWS, NT>(p, b, pair, bp, vscale, 0);
  } else
  {
    const int part = tid & 7;
    for (int rr = tid >> 3; rr < L * 16; rr += NT / 8) {
      const int j = rr >> 4, hh = rr & 15;
      float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float lsum = 0.f;
      // gate row in flight with the copies (one L2 round trip per row instead of two)
      const uint4 graw = *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
      sum_copies<L, PADWS>(p, bp, j, hh, part, true, y, lsum);
      const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) { y[e] = pr8(y[e] * inv); ss += y[e] * y[e]; }
      ss = oct_sum(ss);
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
      uint4 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 gt = __bfloat1622float2(g2[e]);
        const float s0 = sigm(gt.x), s1 = sigm(gt.y);
        __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
        ow[e] = *reinterpret_cast<uint32_t*>(&r2);
      }
      *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
    }
  }
  if (tid == 0) p.ws_cnt[bp] = 0;
  if (p.dbg && tid == 0) p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * 16 + 6] = 1;
  }
  }
     // consumers' shared memory is reused by the next segment
   __syncthreads();                   // shared memory is reused by the next segment
  }
  return true;
}

// Flat grids whose CTAs are all resident: once every CTA has merged all its segments (grid-wide count),
// each CTA finalizes its own slice of all requests' rows (sum the copies, normalize, rmsnorm * gate, store,
// zero the workspace). Runs on the NT consumer threads; the last CTA out resets the two counters.
template <int L, bool WS, int NT>
__device__ __forceinline__ void flat_finalize(const Params& p, const int* sense_s) {
  const int tid = threadIdx.x;
  pdl_wait(); if (p.etrig) pdl_launch_dependents();   // a CTA without segments has not waited yet (the gate rows are qkv)
  const int G = gridDim.x * gridDim.y * gridDim.z;
  const int c = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  int* cnt = p.ws_cnt + 30000;
     // (thread 0's acq_rel arrive releases the CTA's reds)
  csync<WS, NT>();
  if (tid == 0) {
    // two grid counters alternating per launch (parity = the epoch thread 0 read at kernel start): the last CTA
    // to arrive resets the other counter and bumps the epoch; no departure counter at the end of the kernel
    cp_wait<0>();
    const int ep = *reinterpret_cast<const volatile int*>(sense_s);
    int* ac = p.ws_cnt + 30020 + (ep & 1);
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(ac) : "memory");

    if (old + 1 == G) {
      p.ws_cnt[30020 + ((ep & 1) ^ 1)] = 0;
      p.ws_cnt[30022] = ep + 1;

    } else {
      int v;
      SPIN_T0;
      for (;;) {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(ac) : "memory");
        if (v >= G) break;
        SPIN_CHECK;
        __nanosleep(64);
      }
    }
  } else   if (tid == 0) {
    atomicAdd(cnt, 1);
    int v;
    SPIN_T0;
    for (;;) {
      asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(cnt) : "memory");
      if (v >= G) break;
      SPIN_CHECK;
      __nanosleep(64);
    }
  }
  csync<WS, NT>();
  const int pairs = p.Hkv >> 1;
  const int rows = p.B * pairs * L * 16;
  const int R = fdiv_i(rows + G - 1, G);
  const int r_lo = c * R, r_hi = min(rows, r_lo + R);
  const float vscale = __ldg(p.v_scale);
  const int part = tid & 7;
  for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {   // warp-uniform trip count (shuffles below)
    const int r = rbase + (tid >> 3);
    const bool act = r < r_hi;
    const int bp = act ? r / (L * 16) : 0, rr = act ? r % (L * 16) : 0;
    const int j = rr >> 4, hh = rr & 15;
    const int b = (pairs == 1) ? bp : fdiv_i(bp, pairs), pair = bp - b * pairs;
    const uint4 graw = act ? *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
                           : make_uint4(0, 0, 0, 0);
    float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float lsum = 0.f;
    sum_copies<L, false>(p, bp, j, hh, part, act, y, lsum);
    const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) { y[e] = pr8(y[e] * inv); ss += y[e] * y[e]; }
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
    uint4 ov;
    uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 gt = __bfloat1622float2(g2[e]);
      const float s0 = sigm(gt.x), s1 = sigm(gt.y);
      __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
      ow[e] = *reinterpret_cast<uint32_t*>(&r2);
    }
    if (act) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
  }

}

template <int L, bool FLAT, int MODE = 0>
__global__ void __launch_bounds__(Cfg<L, FLAT>::NTX, Cfg<L, FLAT>::MINB) attn_kernel(const __grid_constant__ Params p) {
  constexpr int NT = Cfg<L, FLAT>::NT;
  constexpr int STAGES = Cfg<L, FLAT>::STAGES;
  constexpr int IDX_SLOTS = 2 * STAGES;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  // 1024-byte aligned base: the 128B-swizzled tiles must start on swizzle-pattern boundaries (wgmma)
  Smem<L, FLAT>& S = *reinterpret_cast<Smem<L, FLAT>*>(smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u));
  const int pair = blockIdx.z;
  if (!FLAT) {
    // grid (n_splits, B): request b, split s of its window / context
    const int split = blockIdx.x, b = blockIdx.y;
    // (MODE | 8 builds, chosen by the host for one request with page size 1): SGLang's FA3 backend builds
    // page_table = req_to_token[req_pool_indices, :max_seq_len_k] (sglang/srt/layers/attention/
    // flashattention_backend.py, init_forward_metadata: decode / target-verify paths), so with one request its row
    // is exactly seq_len + q_len entries wide. The page table's width is a shape: speculate seq = width - q_len and
    // issue the window's page indices in the same trip as cache_seqlens; the real length is checked (segment) before
    // the indices are used for any K/V address or any softmax work, and a miss re-runs everything with the real one
    const int seq_ld = __ldg(p.seq_lens + b);
    constexpr bool SPEC = (MODE & 8) != 0;
    int seq = SPEC ? p.max_pages - L : seq_ld;
    for (;;) {
    const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
    const int n_keys = seq + L - lo;
    int chunk = fdiv_i(n_keys + p.n_splits - 1, p.n_splits);
    chunk = (chunk + 15) & -16;
    // plain split-KV: whole tiles per split (the per-CTA tile count is what costs); trailing splits may get no keys:
    // they skip the workspace merge (the merge counts keys, the cooperative finalize counts the splits with keys).
    // Not for clusters (an empty cluster CTA still runs the cluster epilogue: measured slower)
    if ((MODE & 3) == 0 ? p.cs <= 1 : (MODE & 3) != 2) {
      const int ntl = ((n_keys + 63) >> 6) + p.n_splits - 1;
      // ceil(2^32 / n_splits) from the host (exact for ntl < 2^20, n_splits <= 1024): one IMAD.HI instead
      // of the ~20-instruction fdiv_i on the once-path
      chunk = (p.ns_magic ? (int)__umulhi((unsigned)ntl, p.ns_magic) : ntl) << 6;

    }
    int start = lo + split * chunk;
    int end = min(seq + L, start + chunk);
    // splits beyond the SM count share an SM with an earlier split, which gets the warp schedulers'
    // priority: the first-wave splits take w0/1024 of a second-wave split's tiles (only when every split still gets
    // at least one tile, so all splits have keys and the cooperative finalize counts all of them)

    if (start >= end) {
      if (SPEC && seq != seq_ld) { seq = seq_ld; continue; }   // (an empty split only on the real length)
      if ((MODE & 3) == 0 ? p.cs > 1 : (MODE & 3) == 2) {   // still part of its cluster: contributes an empty partial, finalizes its slice
        pdl_wait(); if (p.etrig) pdl_launch_dependents();     // (the gate rows are qkv)
        cluster_stage_gate<L>(p, S, b, pair);
        if (threadIdx.x == 0) cp_async4(smem_u32(&S.scl[1]), p.v_scale);
        cp_commit();
        float* PB = reinterpret_cast<float*>(S.k);
        float* PL = PB + L * 16 * 64;
        for (int e = threadIdx.x; e < L * 16 * 64; e += NT) PB[e] = 0.f;
        for (int e = threadIdx.x; e < L * 16; e += NT) PL[e] = 0.f;
        cp_wait<0>();
        __syncthreads();
        cluster_finish<L>(p, S, b, pair, n_keys, chunk);
      }
      return;
    }
    if (segment<L, FLAT, 0, MODE>(p, S, b, pair, split == 0, start, end, seq, n_keys, split - fdiv_i(split, p.nc) * p.nc,
                                  chunk, 0, SPEC ? seq_ld : seq))
      return;
    seq = seq_ld;   // (miss: today's path with the real length)
    }
  }
  if constexpr (FLAT && (L == 8)) {
    if (p.coop && threadIdx.x == 0) {   // the grid barrier's epoch, long before it is needed
      cp_async4(smem_u32(&S.sense), p.ws_cnt + 30022);
      cp_commit();
    }
  }
  // the per-SM registration's atomics go out from warp 1 while warp 0 builds the prefix sums
  // the same uneven per-SM shares for the non-cooperative (q_len 1) flat grids. No grid barrier ends those,
  // so the registration state is generation-tagged: a monotonic launch counter picks one of two state copies, and
  // the launch's last registrant clears the other copy (the previous launch's) for the next launch
  int w0g_rank = 2, w0g_par = 0, w0g_gen = 0;
  unsigned w0_smid = 0;
  int w0_rank = 0;

  // grid (G): CTA c takes keys [c*T/G, (c+1)*T/G) of all requests' keys laid end to end (equal work)
  // warp 0 computes the key range and the segment list right after its prefix sums (one request per lane)
  constexpr bool fpart = L == 1;   // (compile time: no run-time branch in the main flow)
  if constexpr (L == 1 && Cfg<L, FLAT>::WS) {
    if (threadIdx.x == 32) {   // the first segment's stage barriers (segment skips its init for that segment)
      for (int st = 0; st < Cfg<L, FLAT>::STAGES; ++st) {
        mbar_init_n(&S.full[st], Cfg<L, FLAT>::NP);
        mbar_init_n(&S.empty[st], Cfg<L, FLAT>::NT);
      }
      mbar_fence_init();
    }
  }
  if (threadIdx.x < 32) {
    int run = 0;
    int incl_l = 0, n_l = 0, seq_l = 0;
    for (int b0 = 0; b0 < p.B; b0 += 32) {
      const int b = b0 + (int)threadIdx.x;
      int n = 0;
      if (b < p.B) {
        const int seq = __ldg(p.seq_lens + b);
        const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
        n = seq + L - lo;
        seq_l = seq;
      }
      int incl = n;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int t = __shfl_up_sync(0xffffffffu, incl, o);
        if ((int)threadIdx.x >= o) incl += t;
      }
      if (b < p.B) S.cum[b + 1] = run + incl;
      run += __shfl_sync(0xffffffffu, incl, 31);
      incl_l = incl;
      n_l = n;
    }
    if (threadIdx.x == 0) S.cum[0] = 0;
    if (fpart && p.B > 32) {   // many requests: the generic partition by lane 0 (after the whole prefix sum)
      __syncwarp();
      if (threadIdx.x == 0) {
        constexpr int SEGKF = (L == 8) ? 600 : 400;
        const int64_t Tg = (int64_t)S.cum[p.B] + (SEGKF > 0 ? (int64_t)(p.B - 1) * SEGKF : 0);
        int csg = (int)((int64_t)blockIdx.x * Tg / gridDim.x), ceg = (int)((int64_t)(blockIdx.x + 1) * Tg / gridDim.x);
        if (SEGKF > 0) {
          auto vmapg = [&](int v) -> int {
            int lo_b = 0, hi_b = p.B - 1;
            while (lo_b < hi_b) {
              const int mid = (lo_b + hi_b + 1) >> 1;
              if (S.cum[mid] + mid * SEGKF <= v) lo_b = mid; else hi_b = mid - 1;
            }
            return min(v - lo_b * SEGKF, S.cum[lo_b + 1]);
          };
          csg = vmapg(csg);
          ceg = vmapg(ceg);
        }
        int b = 0, n = 0;
        while (S.cum[b + 1] <= csg) ++b;
        for (; b < p.B && S.cum[b] < ceg && n < MAXSEG; ++b) {
          S.seg[n][0] = b;
          S.seg[n][1] = max(csg, S.cum[b]) - S.cum[b];
          S.seg[n][2] = min(ceg, S.cum[b + 1]) - S.cum[b];
          ++n;
        }
        S.nseg = n;
        S.fcs = csg;
        S.fce = ceg;
      }
    } else if (fpart) {   // (one iteration above: lane b holds cum[b + 1] = incl_l, cum[b] = incl_l - n_l; lanes >= B: n = 0)
      const unsigned FULL = 0xffffffffu;
      const int lane_f = (int)threadIdx.x;
      constexpr int SEGKF = (L == 8) ? 600 : 400;
      const int excl = incl_l - n_l;
      const int64_t Tf = (int64_t)__shfl_sync(FULL, incl_l, 31) + (SEGKF > 0 ? (int64_t)(p.B - 1) * SEGKF : 0);
      const int cf = blockIdx.x, Gf = gridDim.x;
      int csf = (int)((int64_t)cf * Tf / Gf), cef = (int)((int64_t)(cf + 1) * Tf / Gf);
      if (SEGKF > 0) {   // virtual -> real: the last request whose virtual start (cum[b] + b * SEGK) is <= v
        const int vstart = excl + lane_f * SEGKF;
        const unsigned ms = __ballot_sync(FULL, lane_f < p.B && vstart <= csf);
        const unsigned me = __ballot_sync(FULL, lane_f < p.B && vstart <= cef);
        const int bs = 31 - __clz(ms), be = 31 - __clz(me);   // (lane 0 always qualifies: virtual start 0)
        const int is = __shfl_sync(FULL, incl_l, bs), ie = __shfl_sync(FULL, incl_l, be);
        csf = min(csf - bs * SEGKF, is);
        cef = min(cef - be * SEGKF, ie);
      }
      // segment list: the requests with cum[b + 1] > cs and cum[b] < ce (a contiguous run of lanes)
      const bool in = lane_f < p.B && incl_l > csf && excl < cef;
      const unsigned mi = __ballot_sync(FULL, in);
      const int rank = __popc(mi & ((1u << lane_f) - 1u));
      if (in && rank < MAXSEG) {
        S.seg[rank][0] = lane_f;
        S.seg[rank][1] = max(csf, excl) - excl;
        S.seg[rank][2] = min(cef, incl_l) - excl;
      }
      if (lane_f == 0) {
        S.nseg = min(__popc(mi), MAXSEG);
        S.fcs = csf;
        S.fce = cef;
      }
      if (mi != 0u && csf < cef) {   // the first segment's first STAGES tiles of page indices toward L2
        const int b0 = __ffs(mi) - 1;
        const int seqb = __shfl_sync(FULL, seq_l, b0), exb = __shfl_sync(FULL, excl, b0), inb = __shfl_sync(FULL, incl_l, b0);
        const int lob = p.window ? max(0, seqb + 1 - p.window) : 0;
        const int s0 = max(csf, exb) - exb + lob, s1 = min(cef, inb) - exb + lob;
        const int cend = min(min(s1, seqb), s0 + Cfg<L, FLAT>::STAGES * TILE);
        if (cend > s0) {
          const long long e0 = (long long)b0 * p.max_pages + (s0 >> p.lp);
          const long long e1 = (long long)b0 * p.max_pages + ((cend - 1) >> p.lp);
          const long long l0 = e0 >> 5, l1 = e1 >> 5;   // 128-byte lines of int32 page indices
          if (l0 + lane_f <= l1) asm volatile("prefetch.global.L2 [%0];" ::"l"(p.page_table + ((l0 + lane_f) << 5)));
        }
      }
    }
  }
  __syncthreads();
  const int64_t T0 = S.cum[p.B];
  // every request boundary costs a CTA that crosses it a whole extra segment (q staging, pipeline refill,
  // merge: ~7 us at q_len 8), so the shares are cut in a virtual key space with SEGK keys inserted before each
  // request after the first, then mapped back (a CTA crossing a boundary gets SEGK fewer real keys)
  constexpr int SEGK = (L == 8) ? 600 : 400;
  const int64_t T = T0 + (int64_t)(p.B - 1) * SEGK;
  const int c = blockIdx.x, G = gridDim.x;
  // (experiment: the first-dispatched half of the grid takes the second half of the keys)
  const int cpart = c;
  int cs, ce;
  if constexpr (fpart) {   // (computed by warp 0)
    cs = S.fcs;
    ce = S.fce;
  } else {
    cs = (int)((int64_t)cpart * T / G);
    ce = (int)((int64_t)(cpart + 1) * T / G);
  }   // (a float-estimate + correction
  // version without the 64-bit division call measured slower: q_len 1 b16 full +3 us, likely code layout)

  int vc = c;

  if (!fpart) {   // virtual -> real key positions
    auto vmap = [&](int v) -> int {
      int lo_b = 0, hi_b = p.B - 1;   // the last request whose virtual start is <= v
      while (lo_b < hi_b) {
        const int mid = (lo_b + hi_b + 1) >> 1;
        if (S.cum[mid] + mid * SEGK <= v) lo_b = mid; else hi_b = mid - 1;
      }
      return min(v - lo_b * SEGK, S.cum[lo_b + 1]);
    };
    cs = vmap(cs);
    ce = vmap(ce);
  }
  if (cs >= ce) {
    if constexpr (L == 8) {
      if (p.coop) {   // still part of the grid-wide finalize
        if constexpr (Cfg<L, FLAT>::WS) {
          if (threadIdx.x < Cfg<L, FLAT>::NT) flat_finalize<L, true, Cfg<L, FLAT>::NT>(p, &S.sense);
        } else {
          flat_finalize<L, false, Cfg<L, FLAT>::NTX>(p, &S.sense);
        }
      }
    }
    return;
  }

  // segment list in shared memory (keeps the per-segment loop state out of registers)
  if (threadIdx.x == 0 && !fpart) {
    int b = 0, n = 0;
    while (S.cum[b + 1] <= cs) ++b;
    for (; b < p.B && S.cum[b] < ce && n < MAXSEG; ++b) {
      S.seg[n][0] = b;
      S.seg[n][1] = max(cs, S.cum[b]) - S.cum[b];
      S.seg[n][2] = min(ce, S.cum[b + 1]) - S.cum[b];
      ++n;
    }
    S.nseg = n;
  }
  if (!fpart) __syncthreads();   // (warp 0 wrote the list before the barrier above)
  const int nseg = S.nseg;
  auto run_segments = [&](auto role) {
    constexpr int R = decltype(role)::value;
    int tb = 0;
#pragma unroll 1
    for (int k = 0; k < nseg; ++k) {
      const int b = S.seg[k][0];
      const int seq = __ldg(p.seq_lens + b);
      const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
      const int n_keys = seq + L - lo;
      const int s0 = S.seg[k][1] + lo, s1 = S.seg[k][2] + lo;

      if (s0 < s1) {
        segment<L, FLAT, R>(p, S, b, pair, s0 == lo, s0, s1, seq, n_keys, vc - fdiv_i(vc, p.nc) * p.nc, 0,
                            0, 0,
                            L == 1 && Cfg<L, FLAT>::WS && k == 0);
        tb += (s1 - s0 + TILE - 1) / TILE;
      }

    }
       // the producer leaves with its copies landed
  };
  if constexpr (Cfg<L, FLAT>::WS) {
    // separate code for the two roles, so the producer warpgroup can hand its registers to the consumers
    if (threadIdx.x >= Cfg<L, FLAT>::NT) {
      asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::PREGS));
      run_segments(std::integral_constant<int, 1>());
    } else {
      asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::CREGS));
      run_segments(std::integral_constant<int, 2>());
      if constexpr (L == 8) {
        if (p.coop) flat_finalize<L, true, Cfg<L, FLAT>::NT>(p, &S.sense);
      }
    }
  } else {
    run_segments(std::integral_constant<int, 0>());
    if constexpr (FLAT && (L == 8)) {
      if (p.coop) flat_finalize<L, false, Cfg<L, FLAT>::NTX>(p, &S.sense);
    }
  }
}

}  // namespace

template <int L>
void launch(const Params& p0, dim3 grid, cudaStream_t stream, bool pdl) {
  Params p = p0;
  static bool init = false;
  const int sm_f = (int)sizeof(Smem<L, true>) + 1024, sm_n = (int)sizeof(Smem<L, false>) + 1024;
  const int sm = p.flat ? sm_f : sm_n;
  static int occ_c = 0, occ_f = 0, nsm = 0;
  static int occ_c1 = 0, occ_sp = 0, occ_sp1 = 0;   // the coop ONE / SPEC / SPEC-ONE instances
  typedef void (*KernFn)(const Params);
  // per-request kernels, one build per launch mode (1 plain split-KV, 3 cooperative; the cluster mode 2 is not built:
  // this file runs the kernel on full layers only, where the plan never uses clusters)
  static const KernFn kn[4] = {nullptr, attn_kernel<L, false, 1>, nullptr, attn_kernel<L, false, 3>};
  static const KernFn kn1[4] = {0, attn_kernel<L, false, 5>, 0, attn_kernel<L, false, 7>};
  static const KernFn ksp[4] = {0, attn_kernel<L, false, 9>, 0, attn_kernel<L, false, 11>};
  static const KernFn ksp1[4] = {0, attn_kernel<L, false, 13>, 0, attn_kernel<L, false, 15>};
  if (!init) {
    for (int m = 1; m < 4; m += 2)
      cudaFuncSetAttribute(kn[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    cudaFuncSetAttribute(kn1[1], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    cudaFuncSetAttribute(kn1[3], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    for (int m = 1; m < 4; m += 2) {
      cudaFuncSetAttribute(ksp[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
      cudaFuncSetAttribute(ksp1[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    }
    cudaFuncSetAttribute(attn_kernel<L, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_f);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c, kn[3], Cfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c1, kn1[3], Cfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sp, ksp[3], Cfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sp1, ksp1[3], Cfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_f, attn_kernel<L, true>, Cfg<L, true>::NTX, sm_f);
    int dev;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    init = true;
  }
  // the cooperative finalize waits for every split of a request: only when the whole grid is resident
  Params q = p;
  if (q.coop && (long long)grid.x * grid.y * grid.z > (long long)(p.flat ? occ_f : occ_c) * nsm) q.coop = 0;
  KernFn kern = p.flat ? (KernFn)attn_kernel<L, true> : kn[q.coop ? 3 : 1];
  if (!p.flat) {
    // every split holds at most one tile: whole tiles per split (TCHUNK) and at least as many splits as the longest
    // request's tiles (sliding windows: window + L - 1 keys)
    const long long kmax = p.window ? std::min<long long>((long long)p.window + L - 1, (long long)p.max_pages * p.P)
                                    : (long long)p.max_pages * p.P;
    if ((long long)p.n_splits * 64 >= kmax) kern = kn1[q.coop ? 3 : 1];
  }
  // one request, page size 1: the speculative-length builds (; the kernel verifies and falls back)
  if (!p.flat && p.B == 1 && p.P == 1 && p.max_pages >= L && (int)grid.y == 1) {
    const bool one = kern != kn[q.coop ? 3 : 1];
    kern = one ? ksp1[q.coop ? 3 : 1] : ksp[q.coop ? 3 : 1];
  }
  if (q.coop && !p.flat) {
    // the instance actually launched must hold the whole grid, else its grid barrier would wait forever
    int occ_k = occ_c;
    KernFn plain = kn[1];
    if (kern == kn1[3]) { occ_k = occ_c1; plain = kn1[1]; }
    if (kern == ksp[3]) { occ_k = occ_sp; plain = ksp[1]; }
    if (kern == ksp1[3]) { occ_k = occ_sp1; plain = ksp1[1]; }
    if ((long long)grid.x * grid.y * grid.z > (long long)occ_k * nsm) {
      q.coop = 0;
      kern = plain;
    }
  }
  if (pdl) {   // programmatic stream serialization: the kernel waits with griddepcontrol.wait before reading qkv
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(p.flat ? Cfg<L, true>::NTX : Cfg<L, false>::NTX, 1, 1);
    cfg.dynamicSmemBytes = sm;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, q));
  } else {
    kern<<<grid, p.flat ? Cfg<L, true>::NTX : Cfg<L, false>::NTX, sm, stream>>>(q);
  }
}

typedef CUresult (*EncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                   const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                   CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
// [rows, row_bytes] byte view of a cache, boxes of one 128-byte row (one KV pair), 128-byte swizzle

void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
         torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
         int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2,
         int64_t coop, int64_t pdl, int64_t etrig) {
  Params p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.seq_lens = seq_lens.data_ptr<int>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  p.page_table = page_table.data_ptr<int>();
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.inv_freq = inv_freq.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.ws_acc = ws_acc.data_ptr<float>();
  p.ws_l = ws_l.data_ptr<float>();
  p.ws_cnt = ws_cnt.data_ptr<int>();
  p.B = (int)B; p.Hq = (int)Hq; p.Hkv = (int)Hkv; p.P = (int)P;
  TORCH_CHECK(P > 0 && (P & (P - 1)) == 0, "page size must be a power of two");
  TORCH_CHECK(k_cache.numel() / (Hkv * 64) < (1LL << 31), "cache rows must fit in 31 bits");
  p.lp = 0;
  while ((1 << p.lp) < P) ++p.lp;
  p.max_pages = (int)page_table.size(1);
  p.window = (int)window; p.rope = (int)rope; p.n_splits = (int)n_splits; p.flat = (int)flat; p.nc = (int)nc;
  p.ns_magic = (n_splits >= 2 && n_splits <= 1024) ? (unsigned)(((1ull << 32) + (uint64_t)n_splits - 1) / (uint64_t)n_splits) : 0u;
  TORCH_CHECK(n_splits <= 1024, "n_splits <= 1024");
  p.dbg = nullptr;
  p.cs = 0; p.ncl = 1;   // no clusters
  p.ld_qkv = (int)qkv.size(-1);
  p.row_bytes = (int)(Hkv * 64);
  TORCH_CHECK((p.row_bytes & (p.row_bytes - 1)) == 0, "Hkv * 64 must be a power of two");
  p.lrb = 0;
  while ((1 << p.lrb) < p.row_bytes) ++p.lrb;
  p.off32 = (k_cache.numel() < (1LL << 32) && v_cache.numel() < (1LL << 32)) ? 1 : 0;   // larger caches: 64-bit offsets
  TORCH_CHECK(ws_acc.numel() < (1LL << 31), "workspace too large");
  TORCH_CHECK(B * (Hkv / 2) <= 4096, "at most 4096 (request, kv pair) slots in the counter workspace");
  TORCH_CHECK(qkv.numel() < (1LL << 31), "qkv too large");
  TORCH_CHECK((out.numel() < (1LL << 31) && page_table.numel() < (1LL << 31)), "out / page table too large");
  p.scale_log2 = (float)scale_log2;
  dim3 grid((unsigned)n_splits, flat ? 1u : (unsigned)B, (unsigned)(Hkv / 2));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  p.coop = (int)coop;   // cooperative finalize (dropped by launch if the grid is not resident)
  p.etrig = (int)etrig;
  if (L == 1) launch<1>(p, grid, stream, pdl != 0);
  else launch<8>(p, grid, stream, pdl != 0);
}
"""

_KL_CPP_SRC = r"""
#include <torch/extension.h>
void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
         torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
         int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2, int64_t coop, int64_t pdl,
         int64_t etrig);
"""


_LOG2E = 1.4426950408889634
_ATTN_MODS = {}
_ATTN_CACHE = {}   # device properties, RoPE frequencies, cluster capacities and workspaces
_MAX_LAUNCH_BATCH = 256   # requests per launch; larger batches run in chunks


def _attn_build(name, cpp, cuda, functions, flags=()):
    if name not in _ATTN_MODS:
        _ATTN_MODS[name] = load_inline(name=name, cpp_sources=cpp, cuda_sources=cuda, functions=functions,
                                       extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", *flags],
                                       verbose=False)
    return _ATTN_MODS[name]


def _decode_ext():
    return _attn_build("okc_dl_attn_decode", _DECODE_CPP_SRC, _DECODE_CUDA_SRC,
                       ["decode_forward", "decode_cluster_capacity"], ["-lineinfo"])


def _b1_ext():
    return _attn_build("okc_dl_attn_b1_2033", _B1_CPP_SRC, _B1_CUDA_SRC, ["slide_forward", "slide1_forward", "max_clusters16"],
                       ["-lineinfo"])


def _s6_ext():
    return _attn_build("okc_dl_attn_s6", _S6_CPP_SRC, _S6_CUDA_SRC, ["s6_forward", "max_clusters"], ["-lineinfo"])


def _verify_ext():
    return _attn_build("okc_dl_attn_verify", _VERIFY_CPP_SRC + "int64_t max_clusters(int64_t kc);\n", _VERIFY_CUDA_SRC,
                       ["verify_forward", "max_clusters"], ["-lineinfo"])


def _verify_d3_ext():
    return _attn_build("okc_dl_attn_verify_d3", _VERIFY_CPP_SRC, _VERIFY_CUDA_SRC, ["verify_forward"],
                       ["-lineinfo", "-DVERIFY_D3"])


def _kl_ext():
    return _attn_build("okc_dl_attn_kl", _KL_CPP_SRC, _KL_CUDA_SRC, ["run"], ["--expt-relaxed-constexpr"])


ATTN_EXTENSIONS = [_decode_ext, _b1_ext, _s6_ext, _verify_ext, _verify_d3_ext, _kl_ext]   # for _prebuild


def _cached(key, make):
    v = _ATTN_CACHE.get(key)
    if v is None:
        v = _ATTN_CACHE[key] = make()
    return v


def _num_sms(dev):
    return _cached(("sms", str(dev)), lambda: torch.cuda.get_device_properties(dev).multi_processor_count)


def _inv_freq(theta, dev):
    """RoPE inverse frequencies 1 / theta^(2i / 64) (zeros without RoPE)."""
    def make():
        if theta:
            return (1.0 / (theta ** (torch.arange(0, 64, 2, device=dev).float() / 64))).contiguous()
        return torch.zeros(32, dtype=torch.float32, device=dev)
    return _cached(("invf", float(theta), str(dev)), make)


def _b1_ok(dev):
    """The batch-1 sliding kernels need 4 co-resident clusters of 16 CTAs (7 fit on an H200)."""
    return _cached(("b1", str(dev)), lambda: int(_b1_ext().max_clusters16()) >= 4)


def _attn_chunks(fn, args, batch, kw, pdl, extra):
    """Batches above _MAX_LAUNCH_BATCH: one launch per 256 requests; only the first waits on the previous kernel."""
    qkv, seq_lens, cache_loc, page_table = args[:4]
    L = kw["q_len"]
    qkv = qkv.reshape(batch * L, qkv.shape[-1])
    out = torch.empty((batch * L, kw["num_q_heads"] * 64), dtype=torch.bfloat16, device=qkv.device)
    for b0 in range(0, batch, _MAX_LAUNCH_BATCH):
        b1 = min(batch, b0 + _MAX_LAUNCH_BATCH)
        t0, t1 = b0 * L, b1 * L
        fn(qkv[t0:t1], seq_lens[b0:b1], cache_loc[t0:t1], page_table[b0:b1], *args[4:], batch=b1 - b0, **kw,
           out=out[t0:t1], pdl=pdl and b0 == 0, **extra)
    return out


# ---- decode (q_len 1) ----
def _decode_plan(B, HP, window, max_tokens, nsm):
    """(G, k, v): k > 0: sliding window, clusters of k CTAs (variant v) per (request, KV pair), G = B * k;
    k < 0: full layer, split-K over -k CTAs per (request, pair), v spill slots (dynamic split-K kernel);
    k == 0: attn_kernel, G CTAs per KV pair over every request."""
    if window:
        # first cluster shape whose B * HP clusters are all co-resident (H200: 45 / 62 / 132 clusters)
        for k, v in ((8, 3), (4, 1), (2, 1)):
            if B * HP <= _cached(("clcap", k, v), lambda: int(_decode_ext().decode_cluster_capacity(k, v))):
                break
        return B * k, k, v
    G = max(1, min(max(1, nsm // HP), -(-(B * max_tokens) // 256)))
    if B * HP > nsm:
        return G, 0, 0
    k = nsm // (B * HP)   # one wave: k CTAs per (request, pair)
    if B * HP > 32 and k <= 3:
        # 2 to 4 waves: the first k whose last wave is at least 85% full, else the fullest
        best_n, best_f, best_k = 0, 1, 0
        for waves in (2, 3, 4):
            kk = (waves * nsm) // (B * HP)
            if kk < 3:
                continue
            n = B * HP * kk
            full = -(-n // nsm) * nsm
            if 100 * n >= 85 * full:
                best_k = kk
                break
            if n * best_f > best_n * full:
                best_n, best_f, best_k = n, full, kk
        k = best_k
        if not k:
            return G, 0, 0
    k = min(136, k)
    xs = 8 if 2 <= B and B * HP <= 32 and k <= 4 else 0
    return B * k, -k, xs


def _decode_workspace(dev, B, HP, G, k, xs):
    """Split-K partials or, for the other kernels, per-CTA partials; -1 bits = 'not written yet' sentinels."""
    def make():
        if k < 0:
            if xs:   # + xs spill slots per (request, pair)
                nh = HP * B * -k
                w0 = torch.full((nh + HP * B * xs, 16, 68), -1, dtype=torch.int32, device=dev).view(torch.float32)
                w0[nh:, :, 64] = float("-inf")
            else:
                w0 = torch.full((HP, B, -k, 16, 68), -1, dtype=torch.int32, device=dev).view(torch.float32)
            return (w0, torch.empty((1, 2), dtype=torch.float32, device=dev),
                    torch.zeros((2 if xs else 1) * HP * B, dtype=torch.int32, device=dev))
        return (torch.full((HP, G + B, 16, 64), -1, dtype=torch.int32, device=dev).view(torch.float32),
                torch.full((HP, G + B, 16, 2), -1, dtype=torch.int32, device=dev).view(torch.float32),
                torch.zeros(1, dtype=torch.int32, device=dev))
    return _cached(("decws", str(dev), B, HP, G, k, xs), make)


def attn_decode(qkv, seq_lens, cache_loc, page_table, k_cache, v_cache, k_scale, v_scale, *, batch, q_len,
                num_q_heads, num_kv_heads, page_size, window, rope_theta, qk_scale_factor, sm_scale, pdl=False,
                trigger=None, out=None):
    """q_len 1, page size a power of two. pdl: wait on the previous kernel (griddepcontrol.wait);
    trigger (default: pdl): let the next kernel launch early."""
    B, Hq, Hkv = batch, num_q_heads, num_kv_heads
    trigger = pdl if trigger is None else trigger
    args = (qkv, seq_lens, cache_loc, page_table, k_cache, v_cache, k_scale, v_scale)
    if B > _MAX_LAUNCH_BATCH:
        kw = dict(q_len=q_len, num_q_heads=Hq, num_kv_heads=Hkv, page_size=page_size, window=window,
                  rope_theta=rope_theta, qk_scale_factor=qk_scale_factor, sm_scale=sm_scale)
        return _attn_chunks(attn_decode, args, B, kw, pdl, dict(trigger=trigger))
    assert q_len == 1 and Hq == 8 * Hkv and Hkv % 2 == 0 and window in (0, 2048)
    dev = qkv.device
    qk_log2 = sm_scale * qk_scale_factor * _LOG2E
    rope = 1 if rope_theta else 0
    if out is None:
        out = torch.empty((B, Hq * 64), dtype=torch.bfloat16, device=dev)
    if B == 1 and Hq == 16 and window and _b1_ok(dev):
        _b1_ext().slide1_forward(qkv.view(1, -1), *args[1:], _inv_freq(rope_theta, dev), out, Hq, Hkv, page_size,
                                 window, rope, qk_log2, int(pdl))
        return out
    HP = Hkv // 2
    max_tokens = page_table.shape[1] * page_size
    G, k, v = _decode_plan(B, HP, window, max_tokens, _num_sms(dev))
    ws = _decode_workspace(dev, B, HP, G, k, v)
    # attn_kernel's flat partition: a request boundary costs vt tokens when many long requests share the CTAs
    vt = 0 if (B == 1 or window or B * max_tokens < 16 * G * 256) else 2400
    _decode_ext().decode_forward(*args, _inv_freq(rope_theta, dev), out, *ws, B, Hq, Hkv, page_size, window, rope, G,
                                 qk_log2, vt, k, v, int(trigger), int(pdl))
    return out


# ---- verify (q_len 8) ----
_VT = 128   # keys per verify tile


def _cluster_size(name, max_clusters, B, HP, extent, nsm):
    """Largest cluster size kc <= 8 (at most one 128-key tile of `extent` per CTA, B * HP * kc <= nsm) whose
    B * HP clusters are all co-resident; 0 if none."""
    kc = min(8, nsm // (B * HP), -(-(extent + 7) // _VT))
    while kc >= 2:
        if _cached((name, "maxcl", kc), lambda: int(max_clusters(kc))) >= B * HP:
            return kc
        kc -= 1
    return 0


def _verify_general(args, out, B, Hq, Hkv, page_size, window, rope_theta, qk_log2, pdl):
    qkv, page_table = args[0], args[3]
    dev = qkv.device
    HP, nsm = Hkv // 2, _num_sms(dev)
    max_tokens = page_table.shape[1] * page_size
    per_req = (window - 1 + 8) if window else max_tokens
    flat_G = max(1, min(max(1, nsm // HP), -(-(B * per_req) // _VT)))   # CTAs per KV pair, flattened batch
    mc = lambda kc: _verify_ext().max_clusters(kc)
    KC = _cluster_size("verify", mc, B, HP, window if window else max(max_tokens, 2 * _VT), nsm)
    if KC and not window and max_tokens > 4608:
        # long full contexts: clusters only while a cluster's tile count stays near the flat partition's
        T = -(-max_tokens // _VT)
        if -(-T // KC) > -(-(B * T) // flat_G) + 3:
            KC = 0
    G = B * KC if KC else flat_G
    d3 = not KC and B >= 2 and B * per_req >= 6144 * G   # long flattened runs: the D3 build (FP8 PV)
    xph = 0   # tokens of the next request a CTA prefetches across a request boundary
    if not KC and B >= 2:
        xph = min((672 if d3 else 544) if B * max_tokens >= 3072 * G else 384, (B * max_tokens) // (4 * G))
    ws = _cached(("vws", str(dev), B, HP, G), lambda: (
        torch.empty((HP, G + B, 128, 64), dtype=torch.float32, device=dev),
        torch.empty((HP, G + B, 128, 2), dtype=torch.float32, device=dev),
        torch.zeros(2 * HP * B + HP, dtype=torch.int32, device=dev)))
    ext = _verify_d3_ext() if d3 else _verify_ext()
    ext.verify_forward(qkv.view(B * 8, -1), *args[1:], _inv_freq(rope_theta, dev), out, *ws, B, Hq, Hkv, page_size,
                       window, 1 if rope_theta else 0, G, KC, qk_log2, int(pdl), xph)
    return out


def attn_verify(qkv, seq_lens, cache_loc, page_table, k_cache, v_cache, k_scale, v_scale, *, batch, q_len,
                num_q_heads, num_kv_heads, page_size, window, rope_theta, qk_scale_factor, sm_scale, pdl=False,
                out=None):
    """q_len 8, page size a power of two. pdl: wait on the previous kernel."""
    B, Hq, Hkv = batch, num_q_heads, num_kv_heads
    args = (qkv, seq_lens, cache_loc, page_table, k_cache, v_cache, k_scale, v_scale)
    if B > _MAX_LAUNCH_BATCH:
        kw = dict(q_len=q_len, num_q_heads=Hq, num_kv_heads=Hkv, page_size=page_size, window=window,
                  rope_theta=rope_theta, qk_scale_factor=qk_scale_factor, sm_scale=sm_scale)
        return _attn_chunks(attn_verify, args, B, kw, pdl, {})
    assert q_len == 8 and Hq == 8 * Hkv and Hkv % 2 == 0 and window in (0, 2048)
    dev = qkv.device
    qk_log2 = sm_scale * qk_scale_factor * _LOG2E
    rope = 1 if rope_theta else 0
    if out is None:
        out = torch.empty((B * 8, Hq * 64), dtype=torch.bfloat16, device=dev)
    if B == 1 and Hq == 16 and window and _b1_ok(dev):
        _b1_ext().slide_forward(qkv.view(8, -1), *args[1:], _inv_freq(rope_theta, dev), out, Hq, Hkv, page_size,
                                window, rope, qk_log2, int(pdl))
        return out
    if B >= 2 and window:
        KC = _cluster_size("s6", lambda kc: _s6_ext().max_clusters(kc), B, Hkv // 2, window, _num_sms(dev))
        if KC:
            _s6_ext().s6_forward(qkv.view(B * 8, -1), *args[1:], _inv_freq(rope_theta, dev), out, B, Hq, Hkv,
                                 page_size, window, rope, KC, qk_log2, int(pdl))
            return out
    return _verify_general(args, out, B, Hq, Hkv, page_size, window, rope_theta, qk_log2, pdl)


# ---- full layers at batch 1 / 16 / 32: the keell0renz / vjeux kernel ----
_KL_MAXB = 512   # flat partition limit (MAXB in the KL extension)
_KL_WS_ROW = 72   # floats per workspace row


def _kl_plan(B, L, pairs, keys, sms):
    """(n_splits, flat, workspace copies, cooperative finalize). flat: every CTA takes an equal share of all requests'
    keys (n_splits CTAs per KV pair); else n_splits CTAs per (request, KV pair). The cooperative finalize (whole grid
    resident) has every CTA normalize a slice of the rows instead of the last CTA doing all of them."""
    target = 2 * sms   # two CTAs per SM
    if B > 1:
        n = max(1, target // pairs)
        return n, 1, 1, int(L == 8 and n * pairs <= target)
    tiles = max(1, -(-keys // 64))
    if L == 1 and pairs == 1:
        return 252, 0, 8, 1   # tuned on H200 (132 SMs)
    if L == 1:
        n = max(1, min(tiles, target // pairs))
        return n, 0, min(n, 4), 0
    n = max(1, min(tiles, (target * 21 // 22) // pairs))   # slightly below the target: headroom for the finalize
    return n, 0, min(n, 8), int(n >= 64 and n * pairs <= target)


def _kl_run(data, cfg, qkv, k_cache, v_cache):
    """Full-layer attention for q_len 1 / 8 and batch <= _KL_MAXB; returns o [tokens, hq * 64], or None."""
    B, L, P = cfg["batch"], cfg["q_len"], cfg["page_size"]
    hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
    if cfg["window"] or L not in (1, 8) or not 1 <= B <= _KL_MAXB or P <= 0 or P & (P - 1) or cfg["head_dim"] != 64 \
            or hq != 8 * hkv or hkv % 2:
        return None
    dev, pairs, page_table = qkv.device, hkv // 2, data["page_table"]
    if max(qkv.numel(), page_table.numel(), B * L * hq * 64) >= 1 << 31:   # the kernel indexes with 32 bits
        return None
    n_splits, flat, nc, coop = _kl_plan(B, L, pairs, page_table.shape[1] * P, _num_sms(dev))
    rows = B * pairs * nc * L * 16
    ws = _ATTN_CACHE.get(("klws", str(dev)))
    if ws is None or ws[0].numel() < rows * _KL_WS_ROW:   # FP32 accumulators, zeroed by the kernel after each call
        n = max(rows, 1 << 15)
        ws = _ATTN_CACHE[("klws", str(dev))] = (torch.zeros(n * _KL_WS_ROW, dtype=torch.float32, device=dev),
                                                torch.zeros(n, dtype=torch.float32, device=dev),
                                                torch.zeros(n, dtype=torch.int32, device=dev))
    out = torch.empty((B, L, hq * 64), dtype=torch.bfloat16, device=dev)
    _kl_ext().run(qkv, data["seq_lens"], data["cache_loc"], k_cache, v_cache, page_table, data["k_scale"],
                  data["v_scale"], _inv_freq(cfg["rope_theta"], dev), out, *ws, B, L, hq, hkv, P, 0,
                  1 if cfg["rope_theta"] else 0, n_splits, flat, nc, cfg["sm_scale"] * cfg["qk_scale_factor"] * _LOG2E,
                  coop, 1, 2 if L == 1 and B > 1 else 0)   # PDL on; batch 16 / 32 decode: trigger dependents early
                                                          # (before the kernel's griddepcontrol.wait)
    return out.view(B * L, hq * 64)

# ==== Dense projections (qkv / o / pooler / unpooler / router) ====
# Device helpers shared by the projection extensions (PDL, mbarrier / TMA bulk copies, wgmma, 12-bit weight decode)
SM90_HELPERS = r"""
__device__ __forceinline__ void pdl_wait(int pdlf) {
  asm volatile("{\n.reg .pred p;\nsetp.eq.s32 p, %0, 0;\n@p griddepcontrol.wait;\n}" :: "r"(pdlf & 2) : "memory");
}
__device__ __forceinline__ void pdl_trigger(int pdlf, int early) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.s32 p, %0, 0;\n@p griddepcontrol.launch_dependents;\n}"
               :: "r"(((pdlf & 4) != 0) == (early != 0) ? 1 : 0) : "memory");
}
__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t b, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(c) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint32_t b, int ph) {
  asm volatile("{\n.reg .pred P1;\nLW:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@P1 bra LD;\nbra LW;\nLD:\n}"
               :: "r"(b), "r"(ph) : "memory");
}
__device__ __forceinline__ void mbar_arrive_tx(uint32_t b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(b) : "memory"); }
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ uint64_t pol_first() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int K> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(K) : "memory"); }
__device__ __forceinline__ uint64_t mkdesc(uint32_t saddr) {
  uint64_t d;
  asm("mov.b64 %0, {%1, %2};" : "=l"(d) : "r"(((saddr & 0x3FFFFu) >> 4) | 0x10000u), "r"(0x40000040u));
  return d;
}
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 r;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a));
  return r;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}
__device__ __forceinline__ uint4 dec12(uint32_t lo, uint32_t hi, uint32_t q) {
  const uint32_t he = (q & 0x87878787u) | 0x38383838u;
  const uint32_t ho = (__funnelshift_r(q, q, 4) & 0x87878787u) | 0x38383838u;
  return make_uint4(prmt(lo, he, 0x5140u), prmt(lo, he, 0x7362u), prmt(hi, ho, 0x5140u), prmt(hi, ho, 0x7362u));
}
static PFN_cuTensorMapEncodeTiled_v12000 get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q;
    TORCH_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q) == cudaSuccess && p,
                "cuTensorMapEncodeTiled unavailable");
    fn = (PFN_cuTensorMapEncodeTiled_v12000)p;
  }
  return fn;
}
"""

# ... and the DSMEM / cluster ones of pr12 and pm
SM90_CLUSTER_HELPERS = r"""
__device__ __forceinline__ uint32_t mapa(uint32_t a, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
__device__ __forceinline__ void mbar_wait_cluster(uint32_t b, int ph) {
  asm volatile("{\n.reg .pred P1;\nLWC:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], %1;\n@P1 bra LDC;\nbra LWC;\nLDC:\n}"
               :: "r"(b), "r"(ph) : "memory");
}
__device__ __forceinline__ void st_async_v4(uint32_t raddr, float a, float b, float c, float d, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(raddr), "f"(a), "f"(b), "f"(c), "f"(d), "r"(rbar) : "memory");
}
"""


def _with_helpers(src, cluster=False):
    return src.replace("SM90_HELPERS", SM90_HELPERS + ("\n" + SM90_CLUSTER_HELPERS if cluster else ""), 1)


PROJ_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <stdint.h>
#include <type_traits>
namespace cg = cooperative_groups;
namespace OKC_NS {
SM90_HELPERS
__device__ __forceinline__ uint4 ldg_w(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, uint32_t src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void push_cluster_v4(uint32_t local_addr, uint32_t rank, float4 v) {
  uint32_t ra;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(local_addr), "r"(rank));
  asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
               : "memory");
}
__device__ __forceinline__ void cluster_barrier() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void mma_bf16(float* c, const uint4& a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
template <int NT>
__device__ __forceinline__ void el_pos(int e, int& row, int& tok) {
  const int lane = e & 31, c = (e >> 5) & 3, rj = e >> 7;
  const int j = rj % NT, r = rj / NT;
  row = 16 * r + (lane >> 2) + 8 * (c >> 1);
  tok = 8 * j + 2 * (lane & 3) + (c & 1);
}
template <int NT>
__device__ __forceinline__ int el_idx(int row, int tok) {
  const int r = row >> 4, rr = row & 15, j = tok >> 3, t8 = tok & 7;
  return ((r * NT + j) * 4 + (rr >> 3) * 2 + (t8 & 1)) * 32 + (rr & 7) * 4 + (t8 >> 1);
}
template <int NT, bool F32>
__device__ __forceinline__ void store_el(void* out, int e, float s, int t0, int m, int N) {
  int row, tok;
  el_pos<NT>(e, row, tok);
  row += 16 * t0;
  if (tok < m) {
    if (F32) reinterpret_cast<float*>(out)[(size_t)tok * N + row] = s;
    else reinterpret_cast<__nv_bfloat16*>(out)[(size_t)tok * N + row] = __float2bfloat16_rn(s);
  }
}
#define PROJ_RPART 1
#define PROJ_XW 0
// T <= 32 GEMV-style projection on mma.sync: NT 8-token tiles, R row tiles per warp, WK K-split warps, S K-split
// CTAs (FP32 partials); CMP: 12-bit compressed weights with escape descriptors; HL 2: router hi + lo BF16 pairs.
template <int NT, int R, int WK, int D, int HL, int S, int OCC, bool CMP, bool F32>
__global__ void __launch_bounds__((WK + PROJ_XW) * 32, OCC)
proj_small(const uint4* __restrict__ wp, const __nv_bfloat16* x, void* __restrict__ out, int m, int N,
           int K, float oscale, const uint32_t* __restrict__ pdesc, const uint32_t* __restrict__ povf, int pdlf) {
  extern __shared__ float smem[];
  constexpr int E = R * NT * 128;
  constexpr int UQ = CMP ? 3 : 4 * HL;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int tg = blockIdx.x / S, sk = blockIdx.x % S;
  const int KQ = K >> 6;
  const int kqw = KQ / (S * WK);
  const int t0 = tg * R;
  float* part = smem;
  float* fin = smem + WK * E;
  if (warp < WK) {
    const int g = lane >> 2, tq = lane & 3;
    const int kq0 = sk * (KQ / S) + warp * kqw;
    const size_t tstr = CMP ? (size_t)KQ * 3 * 32 : (size_t)(K >> 4) * HL * 32;
    const uint4* wb = wp + (size_t)t0 * tstr + lane;
    const char* xp[NT];
    uint32_t xs[NT];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
      const int tok = 8 * j + g;
      xs[j] = tok < m ? 16u : 0u;
      xp[j] = reinterpret_cast<const char*>(x + (size_t)(tok < m ? tok : 0) * K + 8 * tq);
    }
    const uint32_t xr = (uint32_t)__cvta_generic_to_shared(smem + (WK + (S > 1 ? 1 : 0)) * E) +
                        (uint32_t)((warp * D * 2 * NT * 32 + lane) * 16);
    float acc[R][NT][4];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
      for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[r][j][c] = 0.f;
    uint4 a[D][R][UQ];
    uint32_t dsc[D][CMP ? R : 1];
    const uint32_t* db = pdesc + (size_t)t0 * KQ;
#pragma unroll
    for (int d = 0; d < D; ++d)
#pragma unroll
      for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int q = 0; q < UQ; ++q) a[d][r][q] = ldg_w(wb + r * tstr + ((size_t)(kq0 + d) * UQ + q) * 32);
        if constexpr (CMP) dsc[d][r] = __ldg(db + r * KQ + kq0 + d);
      }
    pdl_wait(pdlf);
    pdl_trigger(pdlf, 1);
#pragma unroll
    for (int d = 0; d < D; ++d) {
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int j = 0; j < NT; ++j)
          cp_async16(xr + ((d * 2 + h) * NT + j) * 512, xp[j] + (size_t)(2 * (kq0 + d) + h) * 64, xs[j]);
      cp_commit();
    }
    auto step = [&](const int d, const int it) {
      cp_wait<D - 1>();
      uint4 b[2][NT];
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int j = 0; j < NT; ++j) b[h][j] = lds128(xr + ((d * 2 + h) * NT + j) * 512);
      const uint32_t kq = (uint32_t)(kq0 + it + d);
#pragma unroll
      for (int r = 0; r < R; ++r) {
        uint4 f[4][HL];
        if constexpr (CMP) {
          const uint4 l0 = a[d][r][0], l1 = a[d][r][1], qq = a[d][r][2];
          f[0][0] = dec12(l0.x, l0.y, qq.x);
          f[1][0] = dec12(l0.z, l0.w, qq.y);
          f[2][0] = dec12(l1.x, l1.y, qq.z);
          f[3][0] = dec12(l1.z, l1.w, qq.w);
          uint32_t w = dsc[d][r];
          if (w != 0u) {
            int oi = -1;
            for (;;) {
              const uint32_t fi = (w >> 28) & 3u, ln = (w >> 23) & 31u, rg = (w >> 21) & 3u, hf = (w >> 20) & 1u;
              const uint32_t val = w & 0xFFFFu;
#pragma unroll
              for (int i = 0; i < 4; ++i) {
                uint32_t* fr = reinterpret_cast<uint32_t*>(&f[i][0]);
#pragma unroll
                for (int q = 0; q < 4; ++q)
                  if ((uint32_t)lane == ln && (uint32_t)i == fi && (uint32_t)q == rg)
                    fr[q] = hf ? ((fr[q] & 0xFFFFu) | (val << 16)) : ((fr[q] & 0xFFFF0000u) | val);
              }
              if (oi < 0) {
                if (!(w & 0x40000000u)) break;
                oi = (int)__ldg(povf + (size_t)(t0 + r) * KQ + kq);
              } else {
                ++oi;
              }
              w = __ldg(povf + oi);
              if (w == 0u) break;
            }
          }
        } else {
#pragma unroll
          for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int hl = 0; hl < HL; ++hl) f[i][hl] = a[d][r][i * HL + hl];
        }
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int hl = 0; hl < HL; ++hl)
#pragma unroll
            for (int j = 0; j < NT; ++j) {
              mma_bf16(acc[r][j], f[2 * h][hl], b[h][j].x, b[h][j].y);
              mma_bf16(acc[r][j], f[2 * h + 1][hl], b[h][j].z, b[h][j].w);
            }
      }
      const int nk = it + d + D;
      if (nk < kqw) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
          for (int q = 0; q < UQ; ++q) a[d][r][q] = ldg_w(wb + r * tstr + ((size_t)(kq0 + nk) * UQ + q) * 32);
          if constexpr (CMP) dsc[d][r] = __ldg(db + r * KQ + kq0 + nk);
        }
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int j = 0; j < NT; ++j)
            cp_async16(xr + ((d * 2 + h) * NT + j) * 512, xp[j] + (size_t)(2 * (kq0 + nk) + h) * 64, xs[j]);
      }
      cp_commit();
    };
    for (int it = 0; it < kqw; it += D) {
#pragma unroll
      for (int d = 0; d < D; ++d) step(d, it);
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
      for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int c = 0; c < 4; ++c) part[warp * E + ((r * NT + j) * 4 + c) * 32 + lane] = acc[r][j][c];
  }
  pdl_trigger(pdlf, 0);
  __syncthreads();
  constexpr int NTH = (WK + PROJ_XW) * 32;
  if constexpr (S == 1) {
    for (int e = threadIdx.x; e < E; e += NTH) {
      float s = 0.f;
#pragma unroll
      for (int w = 0; w < WK; ++w) s += part[w * E + e];
      store_el<NT, F32>(out, e, s * oscale, t0, m, N);
    }
  } else if constexpr (HL == 2 && PROJ_RPART) {
    // router: no cluster reduction; two FP32 partials per CTA (warp halves) -> out [2 S][m][N], summed by route_k
    float* o = reinterpret_cast<float*>(out);
    for (int e = threadIdx.x; e < E; e += NTH) {
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int w = 0; w < WK / 2; ++w) { s0 += part[w * E + e]; s1 += part[(w + WK / 2) * E + e]; }
      int row, tok;
      el_pos<NT>(e, row, tok);
      row += 16 * t0;
      if (tok < m) {
        o[((size_t)(2 * sk) * m + tok) * N + row] = s0 * oscale;
        o[((size_t)(2 * sk + 1) * m + tok) * N + row] = s1 * oscale;
      }
    }
  } else {
    constexpr int ES = E / S;
    static_assert(ES % 4 == 0, "push reduction: 16 B granules");
    const int cr = sk;
    const uint32_t fin_s = (uint32_t)__cvta_generic_to_shared(fin);
    for (int e4 = threadIdx.x * 4; e4 < E; e4 += NTH * 4) {
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int w = 0; w < WK; ++w) {
        const float4 pw = *reinterpret_cast<const float4*>(part + w * E + e4);
        v.x += pw.x; v.y += pw.y; v.z += pw.z; v.w += pw.w;
      }
      push_cluster_v4(fin_s + (uint32_t)((cr * ES + e4 % ES) * 4), (uint32_t)(e4 / ES), v);
    }
    cluster_barrier();
    for (int i = threadIdx.x; i < ES; i += NTH) {
      float s = 0.f;
#pragma unroll
      for (int q = 0; q < S; ++q) s += fin[q * ES + i];
      store_el<NT, F32>(out, cr * ES + i, s * oscale, t0, m, N);
    }
  }
}
template <int NT, int R, int WK, int D, int HL, int S, int OCC, bool CMP>
void launch_small(const torch::Tensor& wp, const torch::Tensor& x, torch::Tensor& out, int m, int N, int K,
                  double oscale, const torch::Tensor& pdesc, const torch::Tensor& povf, int pdl) {
  static_assert(!CMP || S == 1, "compressed weights: no cluster split");
  constexpr bool F32 = HL == 2;
  auto kern = proj_small<NT, R, WK, D, HL, S, OCC, CMP, F32>;
  constexpr int E = R * NT * 128;
  const int smem = (WK + (S > 1 ? 1 : 0)) * E * 4 + WK * D * 2 * NT * 512;
  static bool attr = false;
  if (!attr) {
    const cudaError_t e1 = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    TORCH_CHECK(e1 == cudaSuccess, "cudaFuncSetAttribute: ", cudaGetErrorString(e1));
    attr = true;
  }
  TORCH_CHECK((K / 64) % (S * WK * D) == 0, "K split: K/64 must be a multiple of S*WK*D");
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((N / 16 / R) * S);
  cfg.blockDim = dim3((WK + PROJ_XW) * 32);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[2];
  int na = 0;
  if (S > 1 && !(HL == 2 && PROJ_RPART)) {   // the router's partials need no cluster
    at[na].id = cudaLaunchAttributeClusterDimension;
    at[na].val.clusterDim.x = S; at[na].val.clusterDim.y = 1; at[na].val.clusterDim.z = 1;
    ++na;
  }
  if (pdl & 1) {
    at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[na].val.programmaticStreamSerializationAllowed = 1;
    ++na;
  }
  cfg.attrs = at;
  cfg.numAttrs = na;
  const cudaError_t err = cudaLaunchKernelEx(&cfg, kern, reinterpret_cast<const uint4*>(wp.data_ptr()),
                     reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), out.data_ptr(), m, N, K, (float)oscale,
                     CMP ? reinterpret_cast<const uint32_t*>(pdesc.data_ptr()) : nullptr,
                     CMP ? reinterpret_cast<const uint32_t*>(povf.data_ptr()) : nullptr, pdl);
  TORCH_CHECK(err == cudaSuccess, "proj_small launch failed (NT ", NT, " R ", R, " WK ", WK, " D ", D, " HL ", HL, " S ", S,
              " OCC ", OCC, " CMP ", CMP, ", smem ", smem, "): ", cudaGetErrorString(err));
}
void proj_small_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t m, int64_t N, int64_t K,
                    double oscale, torch::Tensor pdesc, torch::Tensor povf, int64_t cfg, int64_t pdl) {
  switch (cfg) {
#define C(CODE, NT, R, WK, D, HL, S, OCC, CMP) \
  case CODE: launch_small<NT, R, WK, D, HL, S, OCC, CMP>(wp, x, out, (int)m, (int)N, (int)K, oscale, pdesc, povf, (int)pdl); break;
    CFG_LIST
#undef C
    default: TORCH_CHECK(false, "unknown proj_small config ", cfg);
  }
}
// T <= 32 projection on 12-bit compressed weights with per-tile escape slots (NRM: the pooler at T = 1 also applies
// the pre-expert RMS norm from the row sums of squares the boundary left).
template <int NT, int R, int WK, int D, int S, int OCC, bool NRM>
__global__ void __launch_bounds__((WK + 1) * 32, OCC)
proj_xs(const uint4* __restrict__ wp, const __nv_bfloat16* x, __nv_bfloat16* __restrict__ out, int m,
        int N, int K, float oscale, const uint2* __restrict__ etile, const uint2* __restrict__ eovf, int pdlf,
        const __nv_bfloat16* __restrict__ nw, float* __restrict__ ssq) {
  extern __shared__ __align__(16) float smf[];
  constexpr int E = R * NT * 128;
  static_assert(!NRM || (S == 1 && 16 * R <= 32), "(PNF) pooler epilogue: S 1, <= 32 rows per CTA");
  float* part = smf;
  float* fin = smf + WK * E;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int cr = S > 1 ? (int)(blockIdx.x % S) : 0;
  const int KQ = (K >> 6) / S, kqw = KQ / WK, t0 = (blockIdx.x / S) * R;
  const int kqb = cr * KQ;
  const uint32_t clo = (uint32_t)kqb * 64u, chi = clo + (uint32_t)KQ * 64u;
  if (warp == WK) {
    constexpr int TT = 8 * NT;
    uint2* etab = reinterpret_cast<uint2*>(smf + (WK + 1) * E + WK * D * 2 * NT * 128);
    const unsigned short* xg = reinterpret_cast<const unsigned short*>(etab + R * 32);
#pragma unroll
    for (int r = 0; r < R; ++r) etab[r * 32 + lane] = __ldg(etile + (size_t)(t0 + r) * 32 + lane);
    for (int e = lane; e < E; e += 32) fin[e] = 0.f;
    if constexpr (NRM) {
      float* swf = smf + (WK + 1) * E + WK * D * 2 * NT * 128 + R * 32 * 2 + R * 32 * 2 * NT * 16;
      if (lane < 16 * R) swf[lane] = 1.f + __bfloat162float(nw[16 * t0 + lane]);
    }
    pdl_wait(pdlf);
    pdl_trigger(pdlf, 1);
    __syncwarp();
    const uint32_t xg0 = (uint32_t)__cvta_generic_to_shared(xg);
#pragma unroll 1
    for (int r = 0; r < R; ++r) {
      const uint2 en = etab[r * 32 + lane];
      const uint32_t col = (en.x >> 4) & 0x1FFFFu;
      if ((en.x >> 31) != 0u && (S == 1 || (col >= clo && col < chi))) {
        const char* src = reinterpret_cast<const char*>(x + (col & ~7u));
        const uint32_t dst = xg0 + (uint32_t)((r * 32 + lane) * TT * 16);
#pragma unroll 4
        for (int t = 0; t < m; ++t) cp_async16(dst + t * 16, src + (size_t)t * K * 2, 16u);
      }
    }
    cp_commit();
    cp_wait<0>();
    __syncwarp();
    if (lane < m) {
#pragma unroll 1
      for (int r = 0; r < R; ++r) {
#pragma unroll 2
        for (int e = 0; e < 32; ++e) {
          const uint2 en = etab[r * 32 + e];
          if ((en.x >> 31) == 0u) break;
          const uint32_t col = (en.x >> 4) & 0x1FFFFu;
          if (S > 1 && (col < clo || col >= chi)) continue;
          const float v = __uint_as_float((uint32_t)xg[((r * 32 + e) * TT + lane) * 8 + (col & 7u)] << 16);
          float* pe = &fin[el_idx<NT>((int)(en.x & 15u) + 16 * r, lane)];
          *pe = fmaf(v, __uint_as_float(en.y), fmaf(-v, 3.0517578125e-05f, *pe));
        }
      }
#pragma unroll 1
      for (int r = 0; r < R; ++r) {
        const uint2 l31 = etab[r * 32 + 31];
        if (l31.x != 0x40000000u) continue;
#pragma unroll 1
        for (uint32_t oi = l31.y;; ++oi) {
          const uint2 ov = __ldg(eovf + oi);
          if (ov.x == 0u) break;
          const uint32_t ocol = (ov.x >> 4) & 0x1FFFFu;
          if (S > 1 && (ocol < clo || ocol >= chi)) continue;
          const float v = __uint_as_float((uint32_t)__ldcg(reinterpret_cast<const unsigned short*>(x) +
                                                          (size_t)lane * K + ocol) << 16);
          float* pe = &fin[el_idx<NT>((int)(ov.x & 15u) + 16 * r, lane)];
          *pe = fmaf(v, __uint_as_float(ov.y), fmaf(-v, 3.0517578125e-05f, *pe));
        }
      }
    }
  } else {
    const int g = lane >> 2, tq = lane & 3;
    const int kq0 = kqb + warp * kqw;
    const size_t tstr = (size_t)KQ * S * 96;
    const uint4* wb = wp + (size_t)t0 * tstr + lane;
    const char* xp[NT];
    uint32_t xs[NT];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
      const int tk = 8 * j + g;
      xs[j] = tk < m ? 16u : 0u;
      xp[j] = reinterpret_cast<const char*>(x + (size_t)(tk < m ? tk : 0) * K + 8 * tq);
    }
    const uint32_t xr0 = (uint32_t)__cvta_generic_to_shared(smf + (WK + 1) * E) +
                         (uint32_t)((warp * D * 2 * NT * 32 + lane) * 16);
    uint4 a[D][R][3];
#pragma unroll
    for (int d = 0; d < D; ++d)
#pragma unroll
      for (int r = 0; r < R; ++r)
#pragma unroll
        for (int q = 0; q < 3; ++q) a[d][r][q] = ldg_w(wb + r * tstr + ((size_t)(kq0 + d) * 3 + q) * 32);
    pdl_wait(pdlf);
    pdl_trigger(pdlf, 1);
#pragma unroll
    for (int d = 0; d < D; ++d) {
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int j = 0; j < NT; ++j)
          cp_async16(xr0 + ((d * 2 + h) * NT + j) * 512, xp[j] + (size_t)(2 * (kq0 + d) + h) * 64, xs[j]);
      cp_commit();
    }
    float acc[R][NT][4];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
      for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[r][j][c] = 0.f;
    for (int it = 0; it < kqw; it += D) {
#pragma unroll
      for (int d = 0; d < D; ++d) {
        cp_wait<D - 1>();
        uint4 b[2][NT];
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int j = 0; j < NT; ++j) b[h][j] = lds128(xr0 + ((d * 2 + h) * NT + j) * 512);
#pragma unroll
        for (int r = 0; r < R; ++r) {
          const uint4 l0 = a[d][r][0], l1 = a[d][r][1], qq = a[d][r][2];
          uint4 f[4];
          f[0] = dec12(l0.x, l0.y, qq.x);
          f[1] = dec12(l0.z, l0.w, qq.y);
          f[2] = dec12(l1.x, l1.y, qq.z);
          f[3] = dec12(l1.z, l1.w, qq.w);
#pragma unroll
          for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int j = 0; j < NT; ++j) {
              mma_bf16(acc[r][j], f[2 * h], b[h][j].x, b[h][j].y);
              mma_bf16(acc[r][j], f[2 * h + 1], b[h][j].z, b[h][j].w);
            }
        }
        const int nk = it + d + D;
        if (nk < kqw) {
#pragma unroll
          for (int r = 0; r < R; ++r)
#pragma unroll
            for (int q = 0; q < 3; ++q) a[d][r][q] = ldg_w(wb + r * tstr + ((size_t)(kq0 + nk) * 3 + q) * 32);
#pragma unroll
          for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int j = 0; j < NT; ++j)
              cp_async16(xr0 + ((d * 2 + h) * NT + j) * 512, xp[j] + (size_t)(2 * (kq0 + nk) + h) * 64, xs[j]);
        }
        cp_commit();
      }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
      for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int c = 0; c < 4; ++c) part[warp * E + ((r * NT + j) * 4 + c) * 32 + lane] = acc[r][j][c];
  }
  pdl_trigger(pdlf, 0);
  __syncthreads();
  if constexpr (S == 1 && NRM) {
    static_assert(E % 32 == 0 && E <= (WK + 1) * 32, "(PNF) one element per thread");
    const float* swf = smf + (WK + 1) * E + WK * D * 2 * NT * 128 + R * 32 * 2 + R * 32 * 2 * NT * 16;
    const int e = threadIdx.x;
    if (e < E) {
      float sacc = 0.f;
#pragma unroll
      for (int w = 0; w < WK; ++w) sacc += part[w * E + e];
      int row, tok;
      el_pos<NT>(e, row, tok);
      const float yb = __bfloat162float(__float2bfloat16_rn((sacc + fin[e]) * oscale));
      if (tok < m) out[(size_t)tok * N + 16 * t0 + row] = __float2bfloat16_rn(yb * swf[row]);
      float ssum = yb * yb;
      ssum += __shfl_xor_sync(0xffffffffu, ssum, 4);
      ssum += __shfl_xor_sync(0xffffffffu, ssum, 8);
      ssum += __shfl_xor_sync(0xffffffffu, ssum, 16);
      if ((threadIdx.x & 31) < 4 && tok < m) atomicAdd(ssq + tok, ssum);
    }
  } else if constexpr (S == 1) {
    for (int e = threadIdx.x; e < E; e += (WK + 1) * 32) {
      float sacc = 0.f;
#pragma unroll
      for (int w = 0; w < WK; ++w) sacc += part[w * E + e];
      store_el<NT, false>(out, e, (sacc + fin[e]) * oscale, t0, m, N);
    }
  } else {
    constexpr int ES = E / S;
    static_assert(ES % 4 == 0, "push reduction: 16 B granules");
    float* rcv = reinterpret_cast<float*>(reinterpret_cast<unsigned char*>(smf + (WK + 1) * E + WK * D * 2 * NT * 128) +
                                          R * 32 * 8 + R * 32 * 8 * NT * 16);
    const uint32_t rcv_s = (uint32_t)__cvta_generic_to_shared(rcv);
    for (int e4 = threadIdx.x * 4; e4 < E; e4 += (WK + 1) * 32 * 4) {
      float4 v = *reinterpret_cast<const float4*>(fin + e4);
#pragma unroll
      for (int w = 0; w < WK; ++w) {
        const float4 pw = *reinterpret_cast<const float4*>(part + w * E + e4);
        v.x += pw.x; v.y += pw.y; v.z += pw.z; v.w += pw.w;
      }
      push_cluster_v4(rcv_s + (uint32_t)((cr * ES + e4 % ES) * 4), (uint32_t)(e4 / ES), v);
    }
    cluster_barrier();
    for (int i = threadIdx.x; i < ES; i += (WK + 1) * 32) {
      float sacc = 0.f;
#pragma unroll
      for (int q = 0; q < S; ++q) sacc += rcv[q * ES + i];
      store_el<NT, false>(out, cr * ES + i, sacc * oscale, t0, m, N);
    }
  }
}
template <int NT, int R, int WK, int D, int S, int OCC, bool NRM>
void launch_xs(const torch::Tensor& wp, const torch::Tensor& x, torch::Tensor& out, int m, int N, int K, double oscale,
               const torch::Tensor& etile, const torch::Tensor& eovf, int pdl, const torch::Tensor& nw, const torch::Tensor& ssq) {
  auto kern = proj_xs<NT, R, WK, D, S, OCC, NRM>;
  constexpr int E = R * NT * 128;
  const int smem = (WK + 1) * E * 4 + WK * D * 2 * NT * 512 + R * 32 * 8 + R * 32 * 8 * NT * 16 + (S > 1 ? E * 4 : 0)
                   + (NRM ? 16 * R * 4 : 0);
  TORCH_CHECK(!NRM || (nw.numel() >= N && ssq.numel() >= m), "proj_xs: (PNF) norm weight / sum buffers");
  static int attr = 0;
  if (attr < smem) {
    const cudaError_t e1 = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    TORCH_CHECK(e1 == cudaSuccess, "cudaFuncSetAttribute: ", cudaGetErrorString(e1));
    attr = smem;
  }
  TORCH_CHECK(m <= NT * 8 && (K / 64) % (S * WK * D) == 0 && N % (16 * R) == 0, "proj_xs shape");
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(N / 16 / R * S);
  cfg.blockDim = dim3((WK + 1) * 32);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[2];
  int na = 0;
  if (pdl & 1) {
    at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[na].val.programmaticStreamSerializationAllowed = 1;
    ++na;
  }
  if (S > 1) {
    at[na].id = cudaLaunchAttributeClusterDimension;
    at[na].val.clusterDim.x = S; at[na].val.clusterDim.y = 1; at[na].val.clusterDim.z = 1;
    ++na;
  }
  cfg.attrs = at;
  cfg.numAttrs = na;
  const cudaError_t err = cudaLaunchKernelEx(&cfg, kern, reinterpret_cast<const uint4*>(wp.data_ptr()),
                     reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                     reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), m, N, K, (float)oscale,
                     reinterpret_cast<const uint2*>(etile.data_ptr()), reinterpret_cast<const uint2*>(eovf.data_ptr()), pdl,
                     NRM ? reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr()) : (const __nv_bfloat16*)nullptr,
                     NRM ? reinterpret_cast<float*>(ssq.data_ptr()) : (float*)nullptr);
  TORCH_CHECK(err == cudaSuccess, "proj_xs launch failed: ", cudaGetErrorString(err));
}
void proj_xs_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t m, int64_t N, int64_t K, double oscale,
                 torch::Tensor etile, torch::Tensor eovf, int64_t cfg, int64_t pdl, torch::Tensor nw, torch::Tensor ssq) {
  switch (cfg) {
#define X(CODE, NT, R, WK, D, S, OCC, NRM) \
  case CODE: launch_xs<NT, R, WK, D, S, OCC, NRM>(wp, x, out, (int)m, (int)N, (int)K, oscale, etile, eovf, (int)pdl, nw, ssq); break;
    XS_LIST
#undef X
    default: TORCH_CHECK(false, "unknown proj_xs config ", cfg);
  }
}
#define XC_MAXCH 64
__device__ __forceinline__ void xc_mbar_init(uint32_t b, int c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(c) : "memory");
}
__device__ __forceinline__ void xc_arrive_tx(uint32_t b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(bytes) : "memory");
}
__device__ __forceinline__ void xc_wait0(uint32_t b) {
  asm volatile("{\n.reg .pred P1;\nXCW:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], 0;\n@!P1 bra XCW;\n}"
               :: "r"(b) : "memory");
}
__device__ __forceinline__ void xc_wait_parity(uint32_t b, uint32_t ph) {
  asm volatile("{\n.reg .pred P1;\nXCWP:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@!P1 bra XCWP;\n}"
               :: "r"(b), "r"(ph) : "memory");
}
__device__ __forceinline__ void xc_wait0_cluster(uint32_t b) {
  asm volatile("{\n.reg .pred P1;\nXCWC:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], 0;\n@!P1 bra XCWC;\n}"
               :: "r"(b) : "memory");
}
__device__ __forceinline__ void xc_tma3(uint32_t dst, const CUtensorMap* map, int kp, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
               :: "r"(dst), "l"(map), "r"(0), "r"(0), "r"(kp), "r"(bar) : "memory");
}
__device__ __forceinline__ void xc_st_async_v4(uint32_t raddr, float4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(raddr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}
__device__ __forceinline__ uint32_t xc_mapa(uint32_t a, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
__device__ __forceinline__ uint32_t xc_lds16(uint32_t a) {
  unsigned short v;
  asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(a));
  return (uint32_t)v;
}
__device__ __forceinline__ void xc_stg128(void* p, uint4 v) {
  asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ uint32_t xc_pack2(float a, float b) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}
__host__ __device__ constexpr int xc_ps(int R) { return 16 * R + 4; }
__host__ __device__ constexpr int xc_smem_rest(int R, int NT, int WK, int S) {
  return (WK * 8 * NT * xc_ps(R) + (S > 1 ? WK * 8 * NT * 16 * R : 0)) * 4;
}
// Cluster split-K variant of proj_xs: x via TMA, K slices on S CTAs reduced through DSMEM.
template <int NT, int RW, int WR, int WK, int D, int KQC, int S, int OCC, int NSL>
__global__ void __launch_bounds__(WR * WK * 32, OCC)
proj_xc(const uint4* __restrict__ wp, const __grid_constant__ CUtensorMap xmap, __nv_bfloat16* __restrict__ out,
        int m, int N, int K, float oscale, const uint2* __restrict__ etile, const uint2* __restrict__ eovf, int pdlf,
        const __nv_bfloat16* xg) {
  constexpr int R = RW * WR, WS = WR * WK, NTH = WS * 32, TT = 8 * NT, PS = xc_ps(R);
  constexpr int RO = 16 * R / S;
  static_assert(RO % 8 == 0, "owner rows: whole 16 B row groups");
  static_assert(R <= WS, "escape walk: one warp per tile");
  constexpr bool GEN = (KQC % D) != 0;
  static_assert(NSL == 0 || !GEN, "x ring: D must divide the chunk");
  extern __shared__ __align__(16) unsigned char xcraw[];
  __shared__ __align__(8) uint64_t xbar[XC_MAXCH + 1];
  __shared__ uint32_t xcnt[NSL > 0 ? WK * NSL : 1];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(xcraw);
  const uint32_t xs = (sraw + 127u) & ~127u;
  const int KQ = (K >> 6) / S, kqw = KQ / WK, nchw = kqw / KQC;
  const int nsl = NSL > 0 ? NSL : nchw, XQ = nsl * KQC;
  float* part = reinterpret_cast<float*>(xcraw + (xs - sraw) + (size_t)WK * XQ * NT * 1024);
  float* rcv = part + WK * TT * PS;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int cr = S > 1 ? (int)(blockIdx.x % S) : 0;
  const int t0 = (int)(blockIdx.x / S) * R, kqb = cr * KQ;
  const uint32_t bar0 = (uint32_t)__cvta_generic_to_shared(xbar);
  const uint32_t rbar = bar0 + 8u * XC_MAXCH;
  const bool xfirst = (pdlf & 1) == 0;
  if (threadIdx.x == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<uint64_t>(&xmap)) : "memory");
    for (int c = 0; c < WK * nsl; ++c) xc_mbar_init(bar0 + 8 * c, 1);
    if constexpr (NSL > 0)
      for (int c = 0; c < WK * NSL; ++c) xcnt[c] = 0u;
    if constexpr (S > 1) {
      xc_mbar_init(rbar, 1);
      xc_arrive_tx(rbar, (uint32_t)((S - 1) * WK * TT * RO * 4));
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if constexpr (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  auto issue_chunk = [&](int g, int i) {
    const int sl = i % nsl, b = g * nsl + sl;
    xc_arrive_tx(bar0 + 8 * b, (uint32_t)(KQC * NT * 1024));
    xc_tma3(xs + (uint32_t)((g * XQ + sl * KQC) * NT * 1024), &xmap, 2 * (kqb + g * kqw + i * KQC), bar0 + 8 * b);
  };
  auto issue_x = [&]() {
    if (warp == 0 && lane == 0) {
#pragma unroll 1
      for (int i = 0; i < nsl; ++i)
#pragma unroll 1
        for (int g = 0; g < WK; ++g) issue_chunk(g, i);
    }
    __syncwarp();
  };
  if (xfirst) issue_x();
  const int wr = warp / WK, wk = warp % WK;
  const int kq0 = kqb + wk * kqw;
  const size_t tstr = (size_t)(K >> 6) * 96;
  const uint4* wb = wp + (size_t)(t0 + wr * RW) * tstr + lane;
  const uint32_t xw = xs + (uint32_t)(wk * XQ) * (NT * 1024) + (uint32_t)lane * 16u;
  const uint32_t cb = bar0 + 8u * (uint32_t)(wk * nsl);
  uint4 a[D][RW][3];
#pragma unroll
  for (int d = 0; d < D; ++d)
#pragma unroll
    for (int r = 0; r < RW; ++r)
#pragma unroll
      for (int q = 0; q < 3; ++q) a[d][r][q] = ldg_w(wb + r * tstr + ((size_t)(kq0 + d) * 3 + q) * 32);
  uint2 ev[RW];
#pragma unroll
  for (int r = 0; r < RW; ++r) ev[r] = __ldg(etile + (size_t)(t0 + wr * RW + r) * 32 + lane);
  pdl_wait(pdlf);
  pdl_trigger(pdlf, 1);
  if (!xfirst) issue_x();
  float acc[RW][NT][4];
#pragma unroll
  for (int r = 0; r < RW; ++r)
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[r][j][c] = 0.f;
  int xsl = 0;
  for (int it = 0; it < kqw; it += D) {
    if constexpr (!GEN) {
      if ((it % KQC) == 0) {
        const int ci = it / KQC;
        if constexpr (NSL > 0) {
          if (ci > 0) {
            __syncwarp();
            if (lane == 0) {
              const int cp = ci - 1, sp = cp % NSL;
              uint32_t old;
              asm volatile("atom.acq_rel.cta.shared::cta.add.u32 %0, [%1], 1;"
                           : "=r"(old) : "r"((uint32_t)__cvta_generic_to_shared(&xcnt[wk * NSL + sp])) : "memory");
              if ((old + 1u) % (uint32_t)WR == 0u && cp + NSL < nchw) {
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                issue_chunk(wk, cp + NSL);
              }
            }
            __syncwarp();
          }
          xsl = (ci % NSL) * KQC;
          xc_wait_parity(cb + 8u * (uint32_t)(ci % NSL), (uint32_t)((ci / NSL) & 1));
        } else {
          xsl = ci * KQC;
          xc_wait0(cb + 8u * (uint32_t)ci);
        }
      }
    }
#pragma unroll
    for (int d = 0; d < D; ++d) {
      const int kl = it + d;
      if constexpr (GEN) {
        if (kl >= kqw) break;
        if ((kl % KQC) == 0) {
          xsl = kl;
          xc_wait0(cb + 8u * (uint32_t)(kl / KQC));
        }
      }
      const int kx = GEN ? kl : xsl + (it % KQC) + d;
      uint4 b[2][NT];
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int j = 0; j < NT; ++j) b[h][j] = lds128(xw + (uint32_t)((kx * 2 + h) * NT + j) * 512u);
#pragma unroll
      for (int r = 0; r < RW; ++r) {
        const uint4 l0 = a[d][r][0], l1 = a[d][r][1], qq = a[d][r][2];
        uint4 f[4];
        f[0] = dec12(l0.x, l0.y, qq.x);
        f[1] = dec12(l0.z, l0.w, qq.y);
        f[2] = dec12(l1.x, l1.y, qq.z);
        f[3] = dec12(l1.z, l1.w, qq.w);
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int j = 0; j < NT; ++j) {
            mma_bf16(acc[r][j], f[2 * h], b[h][j].x, b[h][j].y);
            mma_bf16(acc[r][j], f[2 * h + 1], b[h][j].z, b[h][j].w);
          }
      }
      const int nk = kl + D;
      if (nk < kqw) {
#pragma unroll
        for (int r = 0; r < RW; ++r)
#pragma unroll
          for (int q = 0; q < 3; ++q) a[d][r][q] = ldg_w(wb + r * tstr + ((size_t)(kq0 + nk) * 3 + q) * 32);
      }
    }
  }
  float* pw = part + wk * TT * PS;
#pragma unroll
  for (int r = 0; r < RW; ++r)
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
      for (int c = 0; c < 4; ++c)
        pw[(8 * j + 2 * (lane & 3) + (c & 1)) * PS + 16 * (wr * RW + r) + (lane >> 2) + 8 * (c >> 1)] = acc[r][j][c];
  pdl_trigger(pdlf, 0);
  __syncwarp();
  {
    const uint32_t cw0 = (uint32_t)kq0 * 64u, cw1 = cw0 + (uint32_t)kqw * 64u, clo = (uint32_t)kqb * 64u;
    float* prow = pw + lane * PS + 16 * wr * RW;
    auto xval = [&](uint32_t col) -> float {
      if constexpr (NSL == 0) {
        const uint32_t cl = col - clo;
        return __uint_as_float(xc_lds16(xs + (cl >> 5) * (NT * 512) + lane * 64 + (cl & 31u) * 2) << 16);
      } else {
        return __uint_as_float((uint32_t)__ldcg(reinterpret_cast<const unsigned short*>(xg) + (size_t)lane * K + col) << 16);
      }
    };
    auto apply4 = [&](int r, const uint32_t* ex, const uint32_t* ey, int nb) {
      float v[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) v[k] = (k < nb && lane < m) ? xval((ex[k] >> 4) & 0x1FFFFu) : 0.f;
#pragma unroll
      for (int k = 0; k < 4; ++k)
        if (k < nb && lane < m) {
          float* pe = prow + 16 * r + (int)(ex[k] & 15u);
          *pe = fmaf(v[k], __uint_as_float(ey[k]), fmaf(-v[k], 3.0517578125e-05f, *pe));
        }
    };
#pragma unroll
    for (int r = 0; r < RW; ++r) {
      const uint32_t myc = (ev[r].x >> 4) & 0x1FFFFu;
      uint32_t msk = __ballot_sync(0xffffffffu, (ev[r].x >> 31) != 0u && myc >= cw0 && myc < cw1);
      while (msk) {
        uint32_t ex[4], ey[4];
        int nb = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          ex[k] = ey[k] = 0u;
          if (msk) {
            const int e = __ffs(msk) - 1;
            msk &= msk - 1;
            ex[k] = __shfl_sync(0xffffffffu, ev[r].x, e);
            ey[k] = __shfl_sync(0xffffffffu, ev[r].y, e);
            nb = k + 1;
          }
        }
        apply4(r, ex, ey, nb);
      }
      const uint32_t ox = __shfl_sync(0xffffffffu, ev[r].x, 31), oy = __shfl_sync(0xffffffffu, ev[r].y, 31);
      if (ox == 0x40000000u) {
#pragma unroll 1
        for (uint32_t oi = oy;; ++oi) {
          const uint2 ov = __ldg(eovf + oi);
          if (ov.x == 0u) break;
          const uint32_t oc = (ov.x >> 4) & 0x1FFFFu;
          if (oc >= cw0 && oc < cw1) {
            const uint32_t e1[4] = {ov.x, 0u, 0u, 0u}, e2[4] = {ov.y, 0u, 0u, 0u};
            apply4(r, e1, e2, 1);
          }
        }
      }
    }
    __syncwarp();
  }
  constexpr int NG = 2 * R;
  if constexpr (S > 1) {
    const uint32_t rcv_s = (uint32_t)__cvta_generic_to_shared(rcv);
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
#pragma unroll
    for (int g = 0; g < 2 * RW; ++g) {
      if (lane >= TT) break;
      const int rg = 2 * wr * RW + g;
      const float* pp = pw + lane * PS + 8 * rg;
      const float4 s0 = *reinterpret_cast<const float4*>(pp), s1 = *reinterpret_cast<const float4*>(pp + 4);
      const int o = (8 * rg) / RO, rl = 8 * rg - o * RO;
      const int off = ((cr * WK + wk) * TT + lane) * RO + rl;
      if (o == cr) {
        *reinterpret_cast<float4*>(rcv + off) = s0;
        *reinterpret_cast<float4*>(rcv + off + 4) = s1;
      } else {
        const uint32_t rb = xc_mapa(rbar, (uint32_t)o);
        xc_st_async_v4(xc_mapa(rcv_s + (uint32_t)off * 4u, (uint32_t)o), s0, rb);
        xc_st_async_v4(xc_mapa(rcv_s + (uint32_t)(off + 4) * 4u, (uint32_t)o), s1, rb);
      }
    }
    xc_wait0_cluster(rbar);
    __syncthreads();
    constexpr int NGO = RO / 8;
    for (int it = threadIdx.x; it < TT * NGO; it += NTH) {
      const int tok = it / NGO, rg = it % NGO;
      float4 s0 = make_float4(0.f, 0.f, 0.f, 0.f), s1 = s0;
#pragma unroll
      for (int q = 0; q < S * WK; ++q) {
        const float* pp = rcv + (q * TT + tok) * RO + 8 * rg;
        const float4 u0 = *reinterpret_cast<const float4*>(pp), u1 = *reinterpret_cast<const float4*>(pp + 4);
        s0.x += u0.x; s0.y += u0.y; s0.z += u0.z; s0.w += u0.w;
        s1.x += u1.x; s1.y += u1.y; s1.z += u1.z; s1.w += u1.w;
      }
      if (tok < m)
        xc_stg128(out + (size_t)tok * N + 16 * t0 + cr * RO + 8 * rg,
                  make_uint4(xc_pack2(s0.x * oscale, s0.y * oscale), xc_pack2(s0.z * oscale, s0.w * oscale),
                             xc_pack2(s1.x * oscale, s1.y * oscale), xc_pack2(s1.z * oscale, s1.w * oscale)));
    }
  } else {
    __syncthreads();
    for (int it = threadIdx.x; it < TT * NG; it += NTH) {
      const int tok = it / NG, rg = it % NG;
      float4 s0 = make_float4(0.f, 0.f, 0.f, 0.f), s1 = s0;
#pragma unroll
      for (int w = 0; w < WK; ++w) {
        const float* pp = part + (w * TT + tok) * PS + 8 * rg;
        const float4 u0 = *reinterpret_cast<const float4*>(pp), u1 = *reinterpret_cast<const float4*>(pp + 4);
        s0.x += u0.x; s0.y += u0.y; s0.z += u0.z; s0.w += u0.w;
        s1.x += u1.x; s1.y += u1.y; s1.z += u1.z; s1.w += u1.w;
      }
      if (tok < m)
        xc_stg128(out + (size_t)tok * N + 16 * t0 + 8 * rg,
                  make_uint4(xc_pack2(s0.x * oscale, s0.y * oscale), xc_pack2(s0.z * oscale, s0.w * oscale),
                             xc_pack2(s1.x * oscale, s1.y * oscale), xc_pack2(s1.z * oscale, s1.w * oscale)));
    }
  }
}
template <int NT, int RW, int WR, int WK, int D, int KQC, int S, int OCC, int NSL>
void launch_xc(const torch::Tensor& wp, const torch::Tensor& x, torch::Tensor& out, int m, int N, int K, double oscale,
               const torch::Tensor& etile, const torch::Tensor& eovf, int pdl) {
  constexpr int R = RW * WR, NTH = WR * WK * 32;
  auto kern = proj_xc<NT, RW, WR, WK, D, KQC, S, OCC, NSL>;
  const int KQ = K / 64 / S, nsl = NSL > 0 ? NSL : KQ / WK / KQC;
  const int smem = 128 + WK * nsl * KQC * NT * 1024 + xc_smem_rest(R, NT, WK, S);
  TORCH_CHECK(m >= 1 && m <= NT * 8 && (K / 64) % (S * WK * KQC) == 0 && N % (16 * R) == 0 &&
              nsl <= KQ / WK / KQC && nsl * WK <= XC_MAXCH && x.stride(1) == 1 && x.stride(0) == K &&
              out.stride(0) == N && (reinterpret_cast<uintptr_t>(out.data_ptr()) & 15) == 0 &&
              (reinterpret_cast<uintptr_t>(x.data_ptr()) & 15) == 0, "proj_xc shape");
  static int attr = 0;
  if (attr < smem) {
    const cudaError_t e1 = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    TORCH_CHECK(e1 == cudaSuccess, "cudaFuncSetAttribute (proj_xc smem ", smem, "): ", cudaGetErrorString(e1));
    attr = smem;
  }
  CUtensorMap map;
  cuuint64_t gdim[3] = {32, (cuuint64_t)m, (cuuint64_t)(K / 32)};
  cuuint64_t gstr[2] = {(cuuint64_t)x.stride(0) * 2, 64};
  cuuint32_t box[3] = {32, (cuuint32_t)(8 * NT), (cuuint32_t)(2 * KQC)};
  cuuint32_t es[3] = {1, 1, 1};
  const CUresult r = get_encode()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, x.data_ptr(), gdim, gstr, box, es,
                                 CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                 CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (proj_xc) failed: ", (int)r);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(N / 16 / R * S);
  cfg.blockDim = dim3(NTH);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[2];
  int na = 0;
  if (pdl & 1) {
    at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[na].val.programmaticStreamSerializationAllowed = 1;
    ++na;
  }
  if (S > 1) {
    at[na].id = cudaLaunchAttributeClusterDimension;
    at[na].val.clusterDim.x = S; at[na].val.clusterDim.y = 1; at[na].val.clusterDim.z = 1;
    ++na;
  }
  cfg.attrs = at;
  cfg.numAttrs = na;
  const cudaError_t err = cudaLaunchKernelEx(&cfg, kern, reinterpret_cast<const uint4*>(wp.data_ptr()), map,
                     reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), m, N, K, (float)oscale,
                     reinterpret_cast<const uint2*>(etile.data_ptr()), reinterpret_cast<const uint2*>(eovf.data_ptr()), pdl,
                     reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()));
  TORCH_CHECK(err == cudaSuccess, "proj_xc launch failed (smem ", smem, "): ", cudaGetErrorString(err));
}
void proj_xc_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t m, int64_t N, int64_t K, double oscale,
                 torch::Tensor etile, torch::Tensor eovf, int64_t cfg, int64_t pdl) {
  switch (cfg) {
#define Y(CODE, NT, RW, WR, WK, D, KQC, S, OCC, NSL) \
  case CODE: launch_xc<NT, RW, WR, WK, D, KQC, S, OCC, NSL>(wp, x, out, (int)m, (int)N, (int)K, oscale, etile, eovf, (int)pdl); break;
    XC_LIST
#undef Y
    default: TORCH_CHECK(false, "unknown proj_xc config ", cfg);
  }
}
}
"""

PROJ_CPP_SRC = ("namespace OKC_NS { void proj_small_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t m, "
           "int64_t N, int64_t K, double oscale, torch::Tensor pdesc, torch::Tensor povf, int64_t cfg, int64_t pdl); "
           "void proj_xs_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t m, int64_t N, int64_t K, "
           "double oscale, torch::Tensor eslot, torch::Tensor eovf, int64_t cfg, int64_t pdl, torch::Tensor nw, torch::Tensor ssq); "
           "void proj_xc_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t m, int64_t N, int64_t K, "
           "double oscale, torch::Tensor eslot, torch::Tensor eovf, int64_t cfg, int64_t pdl); }\n"
           "using OKC_NS::proj_xs_run; using OKC_NS::proj_xc_run;\n"
           "using OKC_NS::proj_small_run;")

# Per layer and token tile count nt = ceil(T / 8): (R, WK, D, S, OCC) of the proj_small GEMV, None = not ours.
PROJ_CONFIGS = {
    "qkv_gate": {1: (2, 16, 2, 1, 1), 2: (2, 16, 1, 1, 1), 3: (2, 16, 1, 1, 1), 4: None},
    "o": {1: (2, 8, 1, 1, 2), 2: None, 3: None, 4: None},
    "pooler": {1: (2, 16, 2, 1, 1), 2: (2, 16, 1, 1, 1), 3: (2, 16, 1, 1, 1), 4: (2, 8, 2, 1, 1)},
    "unpooler": {1: (1, 16, 2, 1, 1), 2: (4, 8, 1, 1, 1), 3: None, 4: None},
    "router": {1: (1, 16, 2, 4, 1), 2: (1, 8, 2, 4, 1), 3: (1, 16, 2, 4, 1), 4: (1, 16, 2, 4, 1)},   # T 9..16: 8 warps / 42 KB so the router CTAs co-reside with the pooler's
}

# proj_xs (12-bit compressed weights, escape slots): (R, WK, D, S, OCC)
PROJ_XS_CONFIGS = {
    "qkv_gate": {1: (2, 16, 2, 1, 1), 2: (2, 16, 2, 1, 1), 3: (2, 8, 2, 1, 1), 4: (2, 8, 2, 1, 1)},
    "o": {1: (2, 8, 1, 1, 2), 2: (2, 8, 1, 1, 2), 3: (2, 8, 1, 1, 2), 4: (2, 8, 1, 1, 2)},
    "pooler": {1: (2, 16, 2, 1, 1), 2: (2, 16, 1, 1, 1), 3: (4, 8, 1, 2, 1), 4: (4, 8, 1, 2, 1)},
    "unpooler": {1: (1, 16, 4, 1, 1), 2: (4, 8, 1, 1, 1), 3: (4, 8, 1, 1, 1), 4: (4, 8, 1, 1, 1)},
}

# proj_xc (cluster split-K variant): (RW, WR, WK, D, KQC, S, OCC, NSL)
PROJ_XC_CONFIGS = {
    "qkv_gate": {2: (1, 6, 2, 4, 4, 4, 1, 0), 3: (1, 6, 2, 4, 4, 4, 1, 0), 4: (1, 6, 2, 4, 4, 4, 1, 0)},
    "o": {4: (1, 4, 2, 4, 4, 1, 1, 0)},
    "unpooler": {4: (1, 4, 4, 2, 4, 1, 1, 2)},
}
PROJ_CMP_LAYERS = {"qkv_gate", "o", "pooler", "unpooler"}   # 12-bit lossless weight compression
PNF_XS_OFF = 1000000000   # config-code offset of the pooler xs variant that also applies the pre-expert norm

def proj_xc_code(nt, rw, wr, wk, d, kqc, s, occ, nsl):
    return int(f"{nt}{rw}{wr:02d}{wk:02d}{d}{kqc:02d}{s}{occ}{nsl}")

def proj_xs_code(nt, r, wk, d, s, occ):
    return ((((nt * 10 + r) * 100 + wk) * 100 + d) * 10 + s) * 10 + occ

def proj_cfg_code(nt, r, wk, d, hl, s, occ, cmp):
    return (((((((nt * 10 + r) * 100 + wk) * 100 + d) * 10 + hl) * 10 + s) * 10 + occ) * 10) + cmp

def _proj_inst():
    seen = set()
    for layer, dd in PROJ_CONFIGS.items():
        for nt, c in dd.items():
            if c is None:
                continue
            r, wk, d, s, occ = c
            hl = 2 if layer == "router" else 1
            seen.add((nt, r, wk, d, hl, s, occ, 0))
            if layer in PROJ_CMP_LAYERS:
                seen.add((nt, r, wk, d, hl, s, occ, 1))
    return sorted(seen)

_PROJ_EXT = None

def _proj_ext():
    global _PROJ_EXT
    if _PROJ_EXT is None:
        lst = " ".join(f"C({proj_cfg_code(*c)},{','.join(map(str, c[:-1]))},{'true' if c[-1] else 'false'})" for c in _proj_inst())
        xs_all = {(nt,) + c for dd in PROJ_XS_CONFIGS.values() for nt, c in dd.items() if c is not None}
        xlst = " ".join(f"X({proj_xs_code(*c)},{','.join(map(str, c))},false)" for c in sorted(xs_all))
        xlst += " " + " ".join(f"X({proj_xs_code(*c) + PNF_XS_OFF},{','.join(map(str, c))},true)"
                               for c in sorted({(1,) + PROJ_XS_CONFIGS["pooler"][1]}))
        xc_all = {(nt,) + c for dd in PROJ_XC_CONFIGS.values() for nt, c in dd.items() if c is not None}
        clst = " ".join(f"Y({proj_xc_code(*c)},{','.join(map(str, c))})" for c in sorted(xc_all))
        src = _with_helpers(PROJ_CUDA_SRC).replace("CFG_LIST", lst).replace("XS_LIST", xlst).replace("XC_LIST", clst)
        name = "okc_dl_2033p_" + hashlib.md5(src.encode()).hexdigest()[:8]
        _PROJ_EXT = load_inline(
            name=name,
            cpp_sources=PROJ_CPP_SRC.replace("OKC_NS", name),
            cuda_sources=src.replace("OKC_NS", name),
            functions=["proj_small_run", "proj_xs_run", "proj_xc_run"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"],
            verbose=False,
        )
    return _PROJ_EXT

def _proj_frag_order(w: torch.Tensor) -> torch.Tensor:
    n, k = w.shape
    v = w.reshape(n // 16, 2, 8, k // 32, 4, 2, 2, 2)
    return v.permute(0, 3, 5, 2, 4, 6, 1, 7).contiguous().reshape(n // 16, k // 16, 32, 8)

def proj_encode12(w: torch.Tensor):
    n, k = w.shape
    T, KS, KQ = n // 16, k // 16, k // 64
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    sgn, ex, man = bits >> 15, (bits >> 7) & 0xFF, bits & 0x7F
    hist = torch.bincount(ex.flatten(), minlength=256).cpu()
    best = None
    for p in range(-15, 112):
        lo, hi = 112 - p, 127 - p
        if lo < 1 or hi > 254:
            continue
        inside = int(hist[lo:hi + 1].sum())
        if best is None or inside > best[0]:
            best = (inside, p)
    p = best[1]
    e2 = ex + p
    ok = (ex > 0) & (ex < 255) & (e2 >= 112) & (e2 <= 127)
    low = torch.where(ok, ((e2 & 1) << 7) | man, torch.zeros_like(man))
    nib = torch.where(ok, (sgn << 3) | ((e2 >> 1) - 56), torch.zeros_like(man))
    fl, fn = _proj_frag_order(low), _proj_frag_order(nib)
    lb = fl.reshape(T, KQ, 2, 2, 32, 8).permute(0, 1, 2, 4, 3, 5).reshape(T, KQ, 2, 32, 16)
    q = torch.zeros((T, KS, 32), dtype=torch.int64, device=w.device)
    fn = fn.to(torch.int64)
    for i in range(4):
        a, b = fn[..., i], fn[..., 4 + i]
        q |= (a & 7) << (8 * i)
        q |= ((a >> 3) & 1) << (8 * i + 7)
        q |= (b & 7) << (8 * i + 4)
        q |= ((b >> 3) & 1) << ((8 * i + 11) % 32)
    q = torch.where(q >= 2 ** 31, q - 2 ** 32, q)
    qb = q.to(torch.int32).reshape(T, KQ, 4, 32).permute(0, 1, 3, 2).contiguous()
    qb = qb.view(torch.uint8).reshape(T, KQ, 1, 32, 16)
    codes = torch.cat((lb.to(torch.uint8), qb), dim=2).contiguous()
    esc = (~ok).nonzero()
    rho, kap = esc[:, 0], esc[:, 1]
    wv = w[rho, kap].float()
    v = (wv * 2.0 ** p).to(torch.bfloat16)
    back = v.float() * 2.0 ** -p
    exact = (back.view(torch.int32) == wv.view(torch.int32)) | (torch.isnan(wv) & torch.isnan(back))
    if not bool(exact.all()):
        return None
    t = rho // 16
    gh, g = (rho % 16) // 8, rho % 8
    pp, o = kap // 32, kap % 32
    tq, h, jj, e = o // 8, (o // 4) % 2, (o // 2) % 2, o % 2
    st_ = 2 * pp + h
    kq, fi = st_ // 4, st_ % 4
    word = ((1 << 31) | (fi << 28) | ((4 * g + tq) << 23) | ((2 * jj + gh) << 21) | (e << 20)
            | (v.view(torch.int16).to(torch.int64) & 0xFFFF))
    blk = t * KQ + kq
    order = torch.argsort(blk * (1 << 40) + (word & 0x7FFFFFFF))
    blk, word = blk[order], word[order]
    nb = T * KQ
    cnt = torch.bincount(blk, minlength=nb)
    first = torch.ones_like(blk, dtype=torch.bool)
    first[1:] = blk[1:] != blk[:-1]
    desc = torch.zeros(nb, dtype=torch.int64, device=w.device)
    more = cnt[blk[first]] > 1
    desc[blk[first]] = word[first] | (more.to(torch.int64) << 30)
    rest = ~first
    ovf_idx = torch.zeros(nb, dtype=torch.int64, device=w.device)
    lists = []
    if bool(rest.any()):
        mblk = torch.unique(blk[rest])
        rest_cnt = cnt[mblk] - 1
        starts = nb + torch.cumsum(rest_cnt + 1, 0) - (rest_cnt + 1)
        ovf_idx[mblk] = starts
        tail = torch.zeros(int((rest_cnt + 1).sum()), dtype=torch.int64, device=w.device)
        rb = blk[rest]
        rank = torch.arange(rb.numel(), device=w.device) - torch.searchsorted(rb, rb)
        tail[(ovf_idx[rb] - nb) + rank] = word[rest]
        lists.append(tail)
    ovf = torch.cat([ovf_idx] + lists)
    desc = torch.where(desc >= 2 ** 31, desc - 2 ** 32, desc).to(torch.int32).reshape(T, KQ).contiguous()
    ovf = torch.where(ovf >= 2 ** 31, ovf - 2 ** 32, ovf).to(torch.int32).contiguous()
    rho2, kap2 = esc[:, 0], esc[:, 1]
    cw2 = w[rho2, kap2].float() * 2.0 ** p
    tt2 = rho2 // 16
    o2 = torch.argsort(tt2 * (1 << 20) + kap2 * 16 + rho2 % 16)
    tt2, kap2, rho2, cw2 = tt2[o2], kap2[o2], rho2[o2], cw2[o2]
    sw0 = (1 << 31) | (kap2 << 4) | (rho2 % 16)
    sw1 = cw2.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    cnt2 = torch.bincount(tt2, minlength=T)
    rank2 = torch.arange(tt2.numel(), device=w.device) - torch.searchsorted(tt2, tt2)
    full = cnt2[tt2] > 32
    ins = (rank2 < 32) & ~(full & (rank2 >= 31))
    etile = torch.zeros((T, 32, 2), dtype=torch.int64, device=w.device)
    etile[tt2[ins], rank2[ins], 0] = sw0[ins]
    etile[tt2[ins], rank2[ins], 1] = sw1[ins]
    over = (cnt2 > 32).nonzero().flatten()
    parts = [torch.zeros((1, 2), dtype=torch.int64, device=w.device)]
    if over.numel():
        rc2 = cnt2[over] - 31
        starts = 1 + torch.cumsum(rc2 + 1, 0) - (rc2 + 1)
        etile[over, 31, 0] = 0x40000000
        etile[over, 31, 1] = starts
        tail = torch.zeros((int((rc2 + 1).sum()), 2), dtype=torch.int64, device=w.device)
        pos_in = torch.zeros(T, dtype=torch.int64, device=w.device)
        pos_in[over] = starts - 1
        rest = full & (rank2 >= 31)
        tail[pos_in[tt2[rest]] + rank2[rest] - 31, 0] = sw0[rest]
        tail[pos_in[tt2[rest]] + rank2[rest] - 31, 1] = sw1[rest]
        parts.append(tail)
    parts.append(torch.zeros((32, 2), dtype=torch.int64, device=w.device))
    eovf = torch.cat(parts)
    def i32(t_):
        return torch.where(t_ >= 2 ** 31, t_ - 2 ** 32, t_).to(torch.int32).contiguous()
    return codes, p, desc, ovf, i32(etile), i32(eovf)

def _proj_prepare(weights: Weights):
    """12-bit compressed copies of the four dense weights (fragment order) where the encoding is exact, plain fragment
    order otherwise; the router as BF16 hi + lo pairs."""
    torch.cuda.synchronize()
    dev = weights["router"].device
    st = {"cmp": {}, "is_cmp": {}, "xs": {}}
    empty = torch.zeros((1,), dtype=torch.int32, device=dev)
    for name in ("qkv_gate", "o", "pooler", "unpooler"):
        w = weights[name].contiguous()
        enc = proj_encode12(w)
        if enc is not None:
            codes, p, desc, ovf, slots, eovf = enc
            st[name] = codes
            st["cmp"][name] = (2.0 ** -p, desc, ovf)
            st["xs"][name] = (slots, eovf)
            st["is_cmp"][name] = 1
        else:
            st[name] = _proj_frag_order(w).contiguous()
            st["cmp"][name] = (1.0, empty, empty)
            st["is_cmp"][name] = 0
    r = weights["router"].float()
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    st["router"] = torch.stack((_proj_frag_order(hi), _proj_frag_order(lo)), dim=2).contiguous()
    st["cmp"]["router"] = (1.0, empty, empty)
    st["is_cmp"]["router"] = 0
    st["no_f"] = torch.zeros((0,), dtype=torch.float32, device=dev)
    st["ext"] = _proj_ext()
    torch.cuda.synchronize()
    return st

def proj_run_xs(st, layer, x, n, pdl=0, nrm=None):
    m, k = x.shape
    nt = (m + 7) // 8
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    osc = st["cmp"][layer][0]
    etile, eovf = st["xs"][layer]
    code = proj_xs_code(nt, *PROJ_XS_CONFIGS[layer][nt])
    if nrm is not None:   # pooler at T = 1 with the pre-expert RMS norm fused
        assert layer == "pooler" and nt == 1   # T 1..8
        st["ext"].proj_xs_run(st[layer], x, out, m, n, k, osc, etile, eovf, code + PNF_XS_OFF, int(pdl), nrm[0], nrm[1])
        return out
    st["ext"].proj_xs_run(st[layer], x, out, m, n, k, osc, etile, eovf, code, int(pdl), st["no_f"], st["no_f"])
    return out

def proj_use_xs(st, layer, m):
    return m <= 32 and PROJ_XS_CONFIGS.get(layer, {}).get((m + 7) // 8) is not None and st["is_cmp"][layer] == 1

def proj_run_xc(st, layer, x, n, pdl=0):
    m, k = x.shape
    nt = (m + 7) // 8
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    etile, eovf = st["xs"][layer]
    st["ext"].proj_xc_run(st[layer], x, out, m, n, k, st["cmp"][layer][0], etile, eovf,
                          proj_xc_code(nt, *PROJ_XC_CONFIGS[layer][nt]), int(pdl))
    return out

def proj_use_xc(st, layer, m):
    return m <= 32 and PROJ_XC_CONFIGS.get(layer, {}).get((m + 7) // 8) is not None and st["is_cmp"][layer] == 1

def proj_run_small(st, layer, x, n, pdl=0, nrm=None):
    """T <= 32 projection: the cluster (xc) or escape-slot (xs) kernel on compressed weights where configured, else
    proj_small."""
    m, k = x.shape
    if nrm is not None:
        assert not proj_use_xc(st, layer, m) and proj_use_xs(st, layer, m)
        return proj_run_xs(st, layer, x, n, pdl, nrm=nrm)
    if proj_use_xc(st, layer, m):
        return proj_run_xc(st, layer, x, n, pdl)
    if proj_use_xs(st, layer, m):
        return proj_run_xs(st, layer, x, n, pdl)
    nt = (m + 7) // 8
    r, wk, d, s, occ = PROJ_CONFIGS[layer][nt]
    hl = 2 if layer == "router" else 1
    if hl == 2 and s > 1:   # router: [2 S][m][n] FP32 partials, summed by route_k
        out = torch.empty((2 * s, m, n), dtype=torch.float32, device=x.device)
    else:
        out = torch.empty((m, n), dtype=torch.float32 if hl == 2 else torch.bfloat16, device=x.device)
    osc, desc, ovf = st["cmp"][layer]
    st["ext"].proj_small_run(st[layer], x, out, m, n, k, osc, desc, ovf,
                             proj_cfg_code(nt, r, wk, d, hl, s, occ, st["is_cmp"][layer]), int(pdl))
    return out

def _proj_ours_st(st, layer, m):
    return m <= 32 and (proj_use_xc(st, layer, m) or proj_use_xs(st, layer, m)
                        or PROJ_CONFIGS[layer].get((m + 7) // 8) is not None)

P2W_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <type_traits>
#define P2_RAMP 1
#define P2_R0 3
#define P2_EARLY 0
namespace OKC_NS {
SM90_HELPERS
__device__ __forceinline__ void mbar_arrive_remote(uint32_t b_cluster) {
  asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];" :: "r"(b_cluster) : "memory");
}
__device__ __forceinline__ void tma2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
__device__ __forceinline__ void bulk_g2s_mc(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint16_t mask, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.L2::cache_hint [%0], [%1], %2, [%3], %4, %5;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "h"(mask), "l"(pol) : "memory");
}
__device__ __forceinline__ void tma2d_mc(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar, uint16_t mask) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;"
               :: "r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar), "h"(mask) : "memory");
}
__device__ __forceinline__ void l2_discard(const void* p) {
  asm volatile("discard.global.L2 [%0], 128;" :: "l"(p) : "memory");
}
__device__ __forceinline__ uint32_t cta_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ void cluster_sync_relaxed() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ void cluster_arrive_release() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
__device__ __forceinline__ void cluster_wait_acquire() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
__device__ __forceinline__ void epoch_arrive(unsigned* ca, int S_) {
  unsigned long long* c64 = reinterpret_cast<unsigned long long*>(ca);
  unsigned long long old, v;
  asm volatile("atom.release.gpu.global.add.u64 %0, [%1], 1;" : "=l"(old) : "l"(c64) : "memory");
  const unsigned long long target = (old / (unsigned long long)S_ + 1ull) * (unsigned long long)S_;
  do { asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(c64) : "memory"); } while (v < target);
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(c64) : "memory");
}
__device__ __forceinline__ uint32_t mapa(uint32_t a, uint32_t rank) {
  uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r;
}
__device__ __forceinline__ float4 ld_cluster_v4(uint32_t a) {
  float4 r;
  asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "r"(a) : "memory");
  return r;
}
__device__ __forceinline__ void nbar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ uint32_t pack_bf2(float a, float b) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ void stsm_x4_trans(uint32_t addr, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" :: "r"(addr), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}
__device__ __forceinline__ void sts128f(uint32_t a, float4 v) {
  asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
__device__ __forceinline__ float4 lds128f(uint32_t a) {
  float4 r;
  asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "r"(a));
  return r;
}
WGMMA_WRAPPERS
template <int MT, int NW, int TS, int HILO>
struct Geo {
  static constexpr int BM = TS ? 64 * MT : 128 * MT;
  static constexpr int NT = TS ? 2 * NW : NW;
  static constexpr int BMO = HILO ? 64 : BM;
  static constexpr int NB8 = NW / 8;
  static constexpr int I = MT * NB8;
  static constexpr int NOWN = HILO ? 128 : 256;
};
template <int MT, int NW, int TS, int HILO> constexpr int G_NT() { return Geo<MT, NW, TS, HILO>::NT; }
template <int MT, int NW, int TS, int ST, int MC, int HILO, bool F32, int S, int PR>
__device__ __forceinline__ void
proj_body(const uint8_t* __restrict__ wp, const CUtensorMap& xmap, void* __restrict__ out,
          float4* __restrict__ ws, unsigned* __restrict__ cnt, int m, int N, int KB, int KBX, int TT,
          const uint8_t* __restrict__ wr, float* __restrict__ outr, float4* __restrict__ wsr, unsigned* __restrict__ cntr,
          int NRU, int disc, const int vb, uint64_t* full, uint64_t* empty, uint64_t& rdone, const uint32_t base) {
  using G = Geo<MT, NW, TS, HILO>;
  constexpr int BM = G::BM, NT = G::NT, BMO = G::BMO, NB8 = G::NB8, I = G::I, NOWN = G::NOWN;
  static_assert(!TS || MT == 1, "TS = 1 needs MT = 1");
  static_assert(S == 1 || MT == 1, "a K split needs MT = 1");
  static_assert(!HILO || (MT == 1 && TS == 0), "HILO needs MT = 1, TS = 0");
  constexpr int WB = BM * 128, XB = NT * 128, SB = WB + XB;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int tile, j;
  uint32_t rank = 0;
  if (MC == 4) {
    rank = cta_rank();
    const int pr = vb >> 1;
    j = pr % S;
    tile = (int)rank * (N / BMO) + pr / S;
  } else {
    tile = vb / S;
    j = vb % S;
  }
  const int NRT = N / BMO;
  const int rt = tile % NRT, tt = tile / NRT;
  const int tokb = tt * NT;
  const int kb0 = j * KB / S, kb1 = (j + 1) * KB / S;
  const int nk = kb1 - kb0;
  static_assert(PR != 1 || (MT == 1 && TS == 0 && !HILO && !F32 && (MC == 1 || MC == 4)), "PR 1: pooler tiles, MT 1, TS 0");
  static_assert(PR == 0 || PR == 1, "PR 0: plain projection, PR 1: pooler + router tiles");
  const int nru = PR == 1 ? NRU : 0;
  const int ritem = PR == 1 ? (MC == 4 ? (vb >> 1) : vb) : 0;
  const int rch = PR == 1 ? 128 / NRU : 1;
  const int rtr = ritem / rch, rck = ritem % rch, kr0 = rck * NRU;
  const int ntot = nru + nk;
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) { mbar_init(su32(&full[s]), 1); mbar_init(su32(&empty[s]), (MC == 2 || MC == 4) ? 16 : 8); }
    mbar_init(su32(&rdone), 256);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  auto wsrc = [&](int q, int g) -> const uint8_t* {
    const int kb = kb0 + g - nru;
    if (BM >= 128) return wp + ((size_t)(rt * MT + q) * KB + kb) * 16384;
    return wp + ((size_t)(rt >> 1) * KB + kb) * 16384 + (rt & 1) * 8192;
  };
  constexpr int NQ_ = BM >= 128 ? BM / 128 : 1;
  constexpr int QB_ = BM >= 128 ? 16384 : 8192;
  constexpr bool EARLY = MC == 4 && P2_EARLY;
  const int npre0 = ntot < ST ? ntot : ST;
  const int nearly = EARLY ? (P2_RAMP == 1 ? (npre0 < P2_R0 ? npre0 : P2_R0) : npre0) : 0;
  if (EARLY) {
    __syncthreads();
    if (warp == 8 && lane == 0) {
      const uint64_t pol = pol_first();
      for (int it = 0; it < nearly; ++it) {
        const uint32_t fb = su32(&full[it]);
        mbar_arrive_tx(fb, SB);
#pragma unroll
        for (int q = 0; q < NQ_; ++q) bulk_g2s(base + it * SB + q * QB_, wsrc(q, it), QB_, fb, pol);
      }
    }
  }
  if (MC == 2 || MC == 4) cluster_sync_relaxed(); else __syncthreads();
  if (warp == 9) {
    if (MC == 2 || MC == 4) cluster_sync();
    if (MC == 3) { cluster_sync(); cluster_sync(); }
    return;
  }
  if (warp == 8) {
    if (lane == 0) {
      const uint64_t pol = pol_first();  // weights: evict_first
      auto kbx = [&](int g) { return (PR == 1 && g < nru) ? kr0 + g : kb0 + g - nru; };
      constexpr int NQ = BM >= 128 ? BM / 128 : 1;
      constexpr int QB = BM >= 128 ? 16384 : 8192;
      auto wcopy = [&](uint32_t dst, const uint8_t* src, uint32_t fb) {
        if (MC == 4) bulk_g2s_mc(dst + rank * (QB / 2), src + rank * (QB / 2), QB / 2, fb, (uint16_t)3, pol);
        else bulk_g2s(dst, src, QB, fb, pol);
      };
      const int npre = ntot < ST ? ntot : ST;
      const int nfirst = P2_RAMP == 1 ? (npre < P2_R0 ? npre : P2_R0) : npre;
      for (int it = nearly; it < npre; ++it) {
        const uint32_t fb = su32(&full[it]);
        mbar_arrive_tx(fb, SB);
        if (it >= nfirst) continue;
#pragma unroll
        for (int q = 0; q < NQ; ++q) wcopy(base + it * SB + q * QB, wsrc(q, it), fb);
      }
      asm volatile("griddepcontrol.wait;" ::: "memory");
      asm volatile("fence.proxy.async.global;" ::: "memory");
      auto xcopy = [&](int s, int kb) {
        int kx = kb;
        if (kx >= KBX) kx -= KBX;
        const uint32_t dst = base + s * SB + WB, fb = su32(&full[s]);
        tma2d(dst, &xmap, kx * 64, tokb, fb);
      };
      for (int it = 0; it < nfirst; ++it) xcopy(it, kbx(it));
      if (nfirst < npre) {
        mbar_wait(su32(&full[0]), 0);
        for (int it = nfirst; it < npre; ++it) {
#pragma unroll
          for (int q = 0; q < NQ; ++q) wcopy(base + it * SB + q * QB, wsrc(q, it), su32(&full[it]));
          xcopy(it, kbx(it));
        }
      }
      for (int it = ST; it < ntot; ++it) {
        const int s = it % ST;
        mbar_wait(su32(&empty[s]), ((it / ST) - 1) & 1);
        const uint32_t fb = su32(&full[s]);
        mbar_arrive_tx(fb, SB);
#pragma unroll
        for (int q = 0; q < NQ; ++q) wcopy(base + s * SB + q * QB, wsrc(q, it), fb);
        xcopy(s, kbx(it));
      }
    }
    __syncwarp();
    if (MC == 2 || MC == 4) cluster_sync();
    if (MC == 3) { cluster_sync(); cluster_sync(); }
    return;
  }
  const int wg = warp >> 2, q4 = warp & 3;
  float acc[MT][NW / 2];
#pragma unroll
  for (int t = 0; t < MT; ++t)
#pragma unroll
    for (int i = 0; i < NW / 2; ++i) acc[t][i] = 0.f;
  const uint32_t eb_remote = (MC == 2 || MC == 4) ? mapa(su32(&empty[0]), rank ^ 1u) : 0u;
  for (int it = 0; it < ntot; ++it) {
    const int s = it % ST;
    mbar_wait(su32(&full[s]), (it / ST) & 1);
    const uint32_t sw = base + s * SB;
    const uint64_t db = mkdesc(sw + WB + (TS ? wg * NW * 128 : 0));
    wg_fence();
#pragma unroll
    for (int t = 0; t < MT; ++t) {
      const uint64_t da = mkdesc(sw + ((TS ? 0 : wg * MT) + t) * 8192);
#pragma unroll
      for (int k = 0; k < 4; ++k) wgmma_ss<NW>(acc[t], da + 2 * k, db + 2 * k);
    }
    wg_commit();
    wg_wait<1>();
    if (it > 0 && lane == 0) {
      const int ps = (it - 1) % ST;
      mbar_arrive(su32(&empty[ps]));
      if (MC == 2 || MC == 4) mbar_arrive_remote(eb_remote + ps * 8);
    }
  }
  wg_wait<0>();
  if (MC == 2 || MC == 4) cluster_arrive_release();
  if (tid == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  nbar(1, 256);
  const int orow_l = (TS || HILO ? 0 : wg * MT * 64) + q4 * 16 + (lane >> 2);
  const int otok = tokb + (TS ? wg * NW : 0) + 2 * (lane & 3);
  bool owner = true;
  if (HILO) {
    const uint32_t hb = base + (tid & 127) * 16;
    if (wg == 1) {
#pragma unroll
      for (int nb = 0; nb < NB8; ++nb)
        sts128f(hb + nb * 2048, make_float4(acc[0][4 * nb], acc[0][4 * nb + 1], acc[0][4 * nb + 2], acc[0][4 * nb + 3]));
    }
    nbar(1, 256);
    if (wg == 0) {
#pragma unroll
      for (int nb = 0; nb < NB8; ++nb) {
        const float4 v = lds128f(hb + nb * 2048);
        acc[0][4 * nb] += v.x; acc[0][4 * nb + 1] += v.y; acc[0][4 * nb + 2] += v.z; acc[0][4 * nb + 3] += v.w;
      }
    }
    nbar(1, 256);
    owner = wg == 0;
  }
  const int ot = tid & (NOWN - 1);
  const int row0 = rt * BMO;
  constexpr int RB = BMO * 2;
  auto emit_bf16 = [&](int t, int nb, float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7) {
    const int mi = lane >> 3, jr = lane & 7;
    const int tokm = (TS ? wg * NW : 0) + (nb + (mi >> 1)) * 8 + jr;
    const int rowl = (TS || HILO ? 0 : wg * MT * 64) + t * 64 + q4 * 16 + (mi & 1) * 8;
    const int c = rowl >> 3;
    const uint32_t addr = base + tokm * RB + (((c & ~7) | ((c ^ tokm) & 7)) << 4);
    stsm_x4_trans(addr, pack_bf2(a0, a1), pack_bf2(a2, a3), pack_bf2(a4, a5), pack_bf2(a6, a7));
  };
  auto emit_f32 = [&](int t, int nb, float a0, float a1, float a2, float a3) {
    const int row = row0 + orow_l + t * 64, tok = otok + nb * 8;
    float* o = reinterpret_cast<float*>(out);
    if (tok < m) { o[(size_t)tok * N + row] = a0; o[(size_t)tok * N + row + 8] = a2; }
    if (tok + 1 < m) { o[(size_t)(tok + 1) * N + row] = a1; o[(size_t)(tok + 1) * N + row + 8] = a3; }
  };
  int i0 = 0, i1 = I;
  if constexpr (S == 1) {
    if (owner) {
#pragma unroll
      for (int t = 0; t < MT; ++t)
#pragma unroll
        for (int nb = 0; nb < NB8; nb += 2) {
          if (F32) {
            emit_f32(t, nb, acc[t][4 * nb], acc[t][4 * nb + 1], acc[t][4 * nb + 2], acc[t][4 * nb + 3]);
            emit_f32(t, nb + 1, acc[t][4 * nb + 4], acc[t][4 * nb + 5], acc[t][4 * nb + 6], acc[t][4 * nb + 7]);
          } else {
            emit_bf16(t, nb, acc[t][4 * nb], acc[t][4 * nb + 1], acc[t][4 * nb + 2], acc[t][4 * nb + 3],
                      acc[t][4 * nb + 4], acc[t][4 * nb + 5], acc[t][4 * nb + 6], acc[t][4 * nb + 7]);
          }
        }
    }
  } else if constexpr (MC == 3) {
    static_assert(S <= 8, "MC = 3: one cluster per tile");
    constexpr bool BX = !F32;   // (1793) BF16 partial exchange
    constexpr int EB = BX ? 8 : 16;
    const uint32_t red = base + ot * EB;
    if (owner) {
#pragma unroll
      for (int nb = 0; nb < NB8; ++nb) {
        if constexpr (BX)
          asm volatile("st.shared.v2.b32 [%0], {%1, %2};" :: "r"(red + nb * NOWN * 8),
                       "r"(pack_bf2(acc[0][4 * nb], acc[0][4 * nb + 1])), "r"(pack_bf2(acc[0][4 * nb + 2], acc[0][4 * nb + 3])) : "memory");
        else
          sts128f(red + nb * NOWN * 16, make_float4(acc[0][4 * nb], acc[0][4 * nb + 1], acc[0][4 * nb + 2], acc[0][4 * nb + 3]));
      }
    }
    cluster_sync();
    if (F32) { i0 = j * I / S; i1 = (j + 1) * I / S; }
    else { i0 = 2 * (j * (I / 2) / S); i1 = 2 * ((j + 1) * (I / 2) / S); }
    constexpr int CMAX = F32 ? (I + S - 1) / S + 1 : 2 * ((I / 2 + S - 1) / S);
    float4 v[CMAX];
#pragma unroll
    for (int c = 0; c < CMAX; ++c) v[c] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (owner) {
#pragma unroll
      for (int q = 0; q < S; ++q) {
        const uint32_t rb = mapa(red, (uint32_t)q);
#pragma unroll
        for (int c = 0; c < CMAX; ++c) {
          if (i0 + c < i1) {
            if constexpr (BX) {
              uint32_t lo, hi;
              asm volatile("ld.shared::cluster.v2.b32 {%0, %1}, [%2];" : "=r"(lo), "=r"(hi) : "r"(rb + (i0 + c) * NOWN * 8) : "memory");
              const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&lo));
              const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hi));
              v[c].x += a.x; v[c].y += a.y; v[c].z += b.x; v[c].w += b.y;
            } else {
              const float4 u = ld_cluster_v4(rb + (i0 + c) * NOWN * 16);
              v[c].x += u.x; v[c].y += u.y; v[c].z += u.z; v[c].w += u.w;
            }
          }
        }
      }
    }
    if constexpr (!F32) cluster_sync();
    if (owner) {
      if constexpr (F32) {
#pragma unroll
        for (int c = 0; c < CMAX; ++c)
          if (i0 + c < i1) emit_f32(0, i0 + c, v[c].x, v[c].y, v[c].z, v[c].w);
      } else {
#pragma unroll
        for (int c = 0; c + 1 < CMAX; c += 2)
          if (i0 + c < i1)
            emit_bf16(0, i0 + c, v[c].x, v[c].y, v[c].z, v[c].w, v[c + 1].x, v[c + 1].y, v[c + 1].z, v[c + 1].w);
      }
    }
    if constexpr (F32) cluster_sync();
  } else if constexpr (S <= 8 && MC != 3) {
    constexpr int SHM = 2 * ((I / 2 + S - 1) / S);
    float4* const slots = ws + (size_t)tile * S * S * SHM * NOWN + ot;
    auto body = [&](auto jt) {
      constexpr int JJ = decltype(jt)::value;
      constexpr int B0 = 2 * (JJ * (I / 2) / S), B1 = 2 * ((JJ + 1) * (I / 2) / S), SH = B1 - B0;
      if (owner) {
#pragma unroll
        for (int b = 0; b < I; ++b) {
          if (b >= B0 && b < B1) continue;
          int q = 0;
#pragma unroll
          for (int qq = 1; qq < S; ++qq) if (b >= 2 * (qq * (I / 2) / S)) q = qq;
          const int c = b - 2 * (q * (I / 2) / S);
          __stcg(slots + ((size_t)(q * S + JJ) * SHM + c) * NOWN,
                 make_float4(acc[0][4 * b], acc[0][4 * b + 1], acc[0][4 * b + 2], acc[0][4 * b + 3]));
        }
      }
      nbar(1, 256);
      unsigned* ca = cnt + 2 * tile;
      if (tid == 0) epoch_arrive(ca, S);
      nbar(1, 256);
      if (owner && SH > 0) {
        float4 u[SH > 0 ? SH : 1];
#pragma unroll
        for (int c = 0; c < SH; ++c) {
          const int b = B0 + c;
          u[c] = make_float4(acc[0][4 * b], acc[0][4 * b + 1], acc[0][4 * b + 2], acc[0][4 * b + 3]);
        }
#pragma unroll
        for (int q = 0; q < S; ++q) {
          if (q == JJ) continue;
#pragma unroll
          for (int c = 0; c < SH; ++c) {
            const float4 w = __ldcg(slots + ((size_t)(JJ * S + q) * SHM + c) * NOWN);
            u[c].x += w.x; u[c].y += w.y; u[c].z += w.z; u[c].w += w.w;
          }
        }
        __syncwarp();
        if (disc && (ot & 7) == 0) {
#pragma unroll
          for (int q = 0; q < S; ++q) {
            if (q == JJ) continue;
#pragma unroll
            for (int c = 0; c < SH; ++c) l2_discard(slots + ((size_t)(JJ * S + q) * SHM + c) * NOWN);
          }
        }
#pragma unroll
        for (int c = 0; c < SH; c += 2) {
          const int b0 = B0 + c;
          if (F32) { emit_f32(0, b0, u[c].x, u[c].y, u[c].z, u[c].w); emit_f32(0, b0 + 1, u[c + 1].x, u[c + 1].y, u[c + 1].z, u[c + 1].w); }
          else emit_bf16(0, b0, u[c].x, u[c].y, u[c].z, u[c].w, u[c + 1].x, u[c + 1].y, u[c + 1].z, u[c + 1].w);
        }
      }
    };
    switch (j) {
      case 0: body(std::integral_constant<int, 0>{}); break;
      case 1: body(std::integral_constant<int, 1 % S>{}); break;
      case 2: if constexpr (S > 2) body(std::integral_constant<int, 2 % S>{}); break;
      case 3: if constexpr (S > 3) body(std::integral_constant<int, 3 % S>{}); break;
      case 4: if constexpr (S > 4) body(std::integral_constant<int, 4 % S>{}); break;
      case 5: if constexpr (S > 5) body(std::integral_constant<int, 5 % S>{}); break;
      case 6: if constexpr (S > 6) body(std::integral_constant<int, 6 % S>{}); break;
      default: if constexpr (S > 7) body(std::integral_constant<int, 7 % S>{}); break;
    }
    i0 = 2 * (j * (I / 2) / S); i1 = 2 * ((j + 1) * (I / 2) / S);
  } else {
    float4* const slots = ws + (size_t)tile * S * I * NOWN + ot;
    if (owner) {
      float4* my = slots + (size_t)j * I * NOWN;
#pragma unroll
      for (int nb = 0; nb < NB8; ++nb)
        __stcg(my + nb * NOWN, make_float4(acc[0][4 * nb], acc[0][4 * nb + 1], acc[0][4 * nb + 2], acc[0][4 * nb + 3]));
    }
    nbar(1, 256);
    unsigned* ca = cnt + 2 * tile;
    if (tid == 0) epoch_arrive(ca, S);
    nbar(1, 256);
    if (F32) { i0 = j * I / S; i1 = (j + 1) * I / S; }
    else { i0 = 2 * (j * (I / 2) / S); i1 = 2 * ((j + 1) * (I / 2) / S); }
    constexpr int CMAX = F32 ? (I + S - 1) / S : 2 * ((I / 2 + S - 1) / S);
    if (owner) {
      float4 v[CMAX];
#pragma unroll
      for (int c = 0; c < CMAX; ++c) {
        v[c] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (i0 + c < i1) {
#pragma unroll
          for (int q = 0; q < S; ++q) {
            const float4 u = __ldcg(slots + ((size_t)q * I + i0 + c) * NOWN);
            v[c].x += u.x; v[c].y += u.y; v[c].z += u.z; v[c].w += u.w;
          }
        }
      }
      if constexpr (F32) {
#pragma unroll
        for (int c = 0; c < CMAX; ++c)
          if (i0 + c < i1) emit_f32(0, i0 + c, v[c].x, v[c].y, v[c].z, v[c].w);
      } else {
#pragma unroll
        for (int c = 0; c + 1 < CMAX; c += 2)
          if (i0 + c < i1)
            emit_bf16(0, i0 + c, v[c].x, v[c].y, v[c].z, v[c].w, v[c + 1].x, v[c + 1].y, v[c + 1].z, v[c + 1].w);
      }
    }
  }
  if constexpr (!F32) {
    nbar(1, 256);
    constexpr int CPT = RB / 16;
    __nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(out);
    const int t0 = S == 1 ? 0 : i0 * 8, t1 = S == 1 ? NW : i1 * 8;
    if (TS) {
      const int nchunk = (t1 - t0) * CPT;
      for (int e = tid; e < 2 * nchunk; e += 256) {
        const int g = e / nchunk, f = e % nchunk;
        const int tokm = g * NW + t0 + f / CPT, c = f % CPT;
        if (tokb + tokm < m) {
          const uint4 v = lds128(base + tokm * RB + (((c & ~7) | ((c ^ tokm) & 7)) << 4));
          *reinterpret_cast<uint4*>(o + (size_t)(tokb + tokm) * N + row0 + c * 8) = v;
        }
      }
    } else {
      const int nchunk = (t1 - t0) * CPT;
      for (int f = tid; f < nchunk; f += 256) {
        const int tokm = t0 + f / CPT, c = f % CPT;
        if (tokb + tokm < m) {
          const uint4 v = lds128(base + tokm * RB + (((c & ~7) | ((c ^ tokm) & 7)) << 4));
          *reinterpret_cast<uint4*>(o + (size_t)(tokb + tokm) * N + row0 + c * 8) = v;
        }
      }
    }
  }
  if (MC == 2 || MC == 4) cluster_wait_acquire();
}
// T 65..256 warp-specialized TMA + wgmma GEMM (BF16 weights, 128-B swizzle); MC: cluster mode, S: split-K CTAs
// reduced through a workspace + counters.
template <int MT, int NW, int TS, int ST, int MC, int HILO, bool F32, int S, int PR>
__global__ void __launch_bounds__(320, 1)
proj_ws(const uint8_t* __restrict__ wp, const __grid_constant__ CUtensorMap xmap, void* __restrict__ out,
        float4* __restrict__ ws, unsigned* __restrict__ cnt, int m, int N, int KB, int KBX, int TT,
        const uint8_t* __restrict__ wr, float* __restrict__ outr, float4* __restrict__ wsr, unsigned* __restrict__ cntr,
        int NRU, int disc) {
  extern __shared__ uint8_t smraw[];
  __shared__ __align__(8) uint64_t full[ST], empty[ST], rdone;
  const uint32_t base = (su32(smraw) + 1023u) & ~1023u;
  if (disc & 0x100) {
    if (threadIdx.x == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    disc &= 0xff;
  }
  proj_body<MT, NW, TS, ST, MC, HILO, F32, S, PR>(wp, xmap, out, ws, cnt, m, N, KB, KBX, TT, wr, outr, wsr, cntr,
                                                  NRU, disc, (int)blockIdx.x, full, empty, rdone, base);
}
template <int MT, int NW, int TS, int ST, int MC, int HILO, bool F32, int S, int PR>
void launch_ws(const torch::Tensor& wp, const torch::Tensor& x, torch::Tensor& out, torch::Tensor& ws, torch::Tensor& cnt,
               int m, int N, int KB, bool pdl, const torch::Tensor& wr, torch::Tensor& outr, torch::Tensor& wsr,
               torch::Tensor& cntr, int nru, int disc) {
  const int TT = (m + G_NT<MT, NW, TS, HILO>() - 1) / G_NT<MT, NW, TS, HILO>();
  using G = Geo<MT, NW, TS, HILO>;
  const int K = x.size(1);
  CUtensorMap map;
  cuuint64_t gdim[2] = {(cuuint64_t)K, (cuuint64_t)m};
  cuuint64_t gstr[1] = {(cuuint64_t)x.stride(0) * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)(G::NT / (MC == 2 ? 2 : 1))};
  cuuint32_t es[2] = {1, 1};
  const CUresult r = get_encode()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), gdim, gstr, box, es,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                  CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  constexpr int SB = G::BM * 128 + G::NT * 128;
  const int smem = ST * SB + 1024;
  auto kern = proj_ws<MT, NW, TS, ST, MC, HILO, F32, S, PR>;
  static bool attr = false;
  if (!attr) {
    const cudaError_t e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    TORCH_CHECK(e == cudaSuccess, "cudaFuncSetAttribute: ", cudaGetErrorString(e));
    attr = true;
  }
  const int nrt = N / G::BMO;
  TORCH_CHECK(N % G::BMO == 0 && (MC != 2 || nrt % 2 == 0), "proj_ws: bad tiling");
  TORCH_CHECK(MC != 4 || TT == 2, "MC = 4 pairs two token tiles: needs TT == 2");
  const int ntiles = nrt * TT;
  TORCH_CHECK(ntiles <= 256, "proj_ws: too many tiles for the counters");
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(ntiles * S);
  cfg.blockDim = dim3(PR == 1 ? 320 : 288);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[2];
  int na = 0;
  if (MC > 1) {
    at[na].id = cudaLaunchAttributeClusterDimension;
    at[na].val.clusterDim.x = MC == 3 ? S : 2; at[na].val.clusterDim.y = 1; at[na].val.clusterDim.z = 1;
    ++na;
  }
  if (pdl) {
    at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[na].val.programmaticStreamSerializationAllowed = 1;
    ++na;
  }
  cfg.attrs = at;
  cfg.numAttrs = na;
  const int KBX = K / 64;
  const cudaError_t err = cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)wp.data_ptr(), map, out.data_ptr(),
                                             (float4*)ws.data_ptr(), (unsigned*)cnt.data_ptr(), m, N, KB, KBX, TT,
                                             PR ? (const uint8_t*)wr.data_ptr() : nullptr, PR ? outr.data_ptr<float>() : nullptr,
                                             PR ? (float4*)wsr.data_ptr() : nullptr, PR ? (unsigned*)cntr.data_ptr() : nullptr,
                                             nru, disc);
  TORCH_CHECK(err == cudaSuccess, "proj_ws launch failed (MT ", MT, " NW ", NW, " TS ", TS, " ST ", ST, " MC ", MC, " S ", S,
              "): ", cudaGetErrorString(err));
}
void proj_ws_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt,
                 int64_t m, int64_t N, int64_t KB, int64_t cfg, int64_t pdl, torch::Tensor wr, torch::Tensor outr,
                 torch::Tensor wsr, torch::Tensor cntr, int64_t nru, int64_t disc) {
  switch (cfg) {
#define C(CODE, MT, NW, TS, ST, MC, HILO, F32, S, PR) \
  case CODE: launch_ws<MT, NW, TS, ST, MC, HILO, F32, S, PR>(wp, x, out, ws, cnt, (int)m, (int)N, (int)KB, pdl != 0, \
                                                             wr, outr, wsr, cntr, (int)nru, (int)disc); break;
    CFG_LIST
#undef C
    default: TORCH_CHECK(false, "unknown proj_ws config ", cfg);
  }
}
}
"""
P2W_CPP_SRC = ("namespace OKC_NS { void proj_ws_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, torch::Tensor ws, "
           "torch::Tensor cnt, int64_t m, int64_t N, int64_t KB, int64_t cfg, int64_t pdl, torch::Tensor wr, "
           "torch::Tensor outr, torch::Tensor wsr, torch::Tensor cntr, int64_t nru, int64_t disc); }\n"
           "using OKC_NS::proj_ws_run;")

def p2w_wg_wrappers(ns):
    out = ["template <int N> __device__ __forceinline__ void wgmma_ss(float* d, uint64_t da, uint64_t db);"]
    for n in ns:
        nr = n // 2
        regs = ",".join(f"%{i}" for i in range(nr))
        outs = ", ".join(f'"+f"(d[{i}])' for i in range(nr))
        out.append(
            f"template <> __device__ __forceinline__ void wgmma_ss<{n}>(float* d, uint64_t da, uint64_t db) {{\n"
            f'  asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{nr}, %{nr + 1}, 1, 1, 1, 0, 0;\\n"\n'
            f"    : {outs}\n"
            f'    : "l"(da), "l"(db));\n'
            "}")
    return "\n".join(out)
# WS GEMM configs (MT, NW, TS, ST, MC, S) per token bucket (T <= 128 / <= 256)
P2W_CONFIGS = {
    256: {"qkv_gate": (1, 128, 0, 6, 4, 3), "unpooler": (1, 128, 0, 6, 4, 1), "o": (1, 128, 0, 6, 4, 1)},
    128: {"qkv_gate": (1, 64, 0, 8, 4, 3), "unpooler": (1, 64, 0, 8, 4, 1), "o": (1, 64, 1, 6, 1, 1)},
}
P2W_WS_LAYERS = ("qkv_gate", "unpooler", "o")
# T 65..128 and sliding T 256: pooler / router WS GEMMs (the router on the side stream)
ERW_PCFG = {128: (1, 128, 0, 5, 3, 3), 256: (1, 256, 0, 4, 3, 3)}
ERW_RCFG = {128: (1, 128, 0, 6, 1, 8), 256: (1, 256, 0, 4, 1, 8)}

def p2w_cfg_code(mt, nw, ts, st, mc, hilo, f32, s, pr=0):
    return int(f"{pr}{mt}{nw:03d}{ts}{st}{mc}{hilo}{f32}{s:03d}")

def p2w_inst_of(layer, cfg, pr=0):
    mt, nw, ts, st, mc, s = cfg[:6]
    r = int(layer == "router")
    return (mt, nw, ts, st, mc, r, r, s, pr)

def _p2w_inst():
    seen = {p2w_inst_of("pooler", c) for c in ERW_PCFG.values()} | {p2w_inst_of("router", c) for c in ERW_RCFG.values()}
    for d in P2W_CONFIGS.values():
        for layer, c in d.items():
            seen.add(p2w_inst_of(layer, c))
    return sorted(seen)

_P2W_EXT = None

def _p2w_ext():
    global _P2W_EXT
    if _P2W_EXT is None:
        inst = _p2w_inst()
        lst = " ".join(f"C({p2w_cfg_code(*c)},{c[0]},{c[1]},{c[2]},{c[3]},{c[4]},{c[5]},{'true' if c[6] else 'false'},{c[7]},{c[8]})"
                       for c in inst)
        src = _with_helpers(P2W_CUDA_SRC).replace("WGMMA_WRAPPERS", p2w_wg_wrappers(sorted({c[1] for c in inst}))).replace("CFG_LIST", lst)
        name = "okc_dl_1200pw_" + hashlib.md5(src.encode()).hexdigest()[:8]
        _P2W_EXT = load_inline(
            name=name,
            cpp_sources=P2W_CPP_SRC.replace("OKC_NS", name),
            cuda_sources=src.replace("OKC_NS", name),
            functions=["proj_ws_run"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"],
            verbose=False,
        )
    return _P2W_EXT

def p2w_pack_w(w: torch.Tensor) -> torch.Tensor:
    """[n, k] BF16 -> 128 x 64 tiles, 16-byte chunks XOR-swizzled by row (the TMA / wgmma 128-B swizzle)."""
    n, k = w.shape
    v = w.contiguous().view(n // 128, 128, k // 64, 8, 8).permute(0, 2, 1, 3, 4)
    r = torch.arange(128, device=w.device)
    c = torch.arange(8, device=w.device)
    src_c = (c[None, :] ^ (r[:, None] & 7))
    idx = src_c[None, None, :, :, None].expand(n // 128, k // 64, 128, 8, 8)
    out = torch.gather(v, 3, idx)
    return out.contiguous().view(torch.uint8).view(n // 128, k // 64, 128 * 128)

def _p2w_prepare(weights: Weights):
    torch.cuda.synchronize()
    dev = weights["router"].device
    st = {}
    for name in ("qkv_gate", "o", "pooler", "unpooler"):
        st[name] = p2w_pack_w(weights[name])
    r = weights["router"].float()
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    st["router"] = p2w_pack_w(torch.stack((hi.view(4, 64, -1), lo.view(4, 64, -1)), dim=1).reshape(512, -1))
    st["ws"] = {name: torch.empty((132 * 128 * 1024 // 4,), dtype=torch.float32, device=dev)
                for name in ("qkv_gate", "o", "pooler", "unpooler", "router")}
    st["empty_f"] = torch.zeros((4,), dtype=torch.float32, device=dev)
    st["cnt_pr"] = torch.zeros((4,), dtype=torch.int32, device=dev)
    st["cntc"] = {p2w_cfg_code(*c): torch.zeros((512,), dtype=torch.int32, device=dev) for c in _p2w_inst()}
    st["ext"] = _p2w_ext()
    torch.cuda.synchronize()
    return st

def p2w_run_ws(st, layer, x, n, pdl=False, cfg=None, etrig=False):
    """WS GEMM out = x @ W^T (T 65..256); etrig: trigger the dependent launch early (with pdl)."""
    m, k = x.shape
    c = cfg or P2W_CONFIGS[128 if m <= 128 else 256][layer]
    out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
    wp = st[layer]
    e = st["empty_f"]
    code = p2w_cfg_code(*p2w_inst_of(layer, c))
    st["ext"].proj_ws_run(wp, x, out, st["ws"][layer], st["cntc"][code], m, n, wp.shape[1], code,
                          int(pdl), e, e, e, st["cnt_pr"], 0, 1 | (0x100 if etrig and pdl else 0))
    return out

HIDDEN = 8192
RMS_EPS = 1e-5
POST_NORM_EPS = 1e-8
FP8 = torch.float8_e4m3fn
N_EXPERTS = 256
TOP_K = 8
LOCAL_EXPERTS = 32
D_EXPERT = 4096
ROUTER_FP32_MAX_TOKENS = 8
BOUNDARY_CLUSTER_MAX = 32   # T <= 32: one 8-CTA cluster per row; above: row kernels that also discard dead rows
SLICED_UNPOOL_MAX_TOKENS = 8
UNPOOL_SLICE = HIDDEN // 8
ROPE_POSITIONS = 1 << 21
ROPE_THETA = 500_000.0
ROUTER_MULTIPLIER = 0.1767766952966369
ROUTE_EPS = 1e-15
_MOE_CFG = {"local_start": 0, "local_count": LOCAL_EXPERTS}

# ==== Glue kernels: norms, residual boundaries, router / routing, the T = 1 unpooler tail ====
GLUE_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cooperative_groups.h>
#include <c10/cuda/CUDAException.h>
#include <stdint.h>
#include <tuple>
namespace cg = cooperative_groups;
namespace GLUE_NS {
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
template <int NT>
__device__ __forceinline__ float block_sum(float v, float* red) {
  v = warp_sum(v);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  if (l == 0) red[w] = v;
  __syncthreads();
  float r = (l < NT / 32) ? red[l] : 0.f;
  r = warp_sum(r);
  __syncthreads();
  return r;
}
__device__ __forceinline__ void bf16x8_to_f(const uint4& u, float* f) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; ++i) { float2 t = __bfloat1622float2(h[i]); f[2 * i] = t.x; f[2 * i + 1] = t.y; }
}
__device__ __forceinline__ uint4 f_to_bf16x8(const float* f) {
  uint4 u;
  __nv_bfloat162* h = reinterpret_cast<__nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; ++i) h[i] = __floats2bfloat162_rn(f[2 * i], f[2 * i + 1]);
  return u;
}
__device__ __forceinline__ float4 ldg_stream(const float* p) {
  float4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.f32 {%0,%1,%2,%3}, [%4];"
               : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
  return r;
}
// weight loads with a weak (non-.nc) load: ptxas keeps them above griddepcontrol.wait (a .nc load sinks below it)
__device__ __forceinline__ float4 ldg_w(const float* p) {
  float4 r;
  asm volatile("ld.global.L1::no_allocate.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ void l2_discard_lines(const void* base, int nlines, int tid, int nthr) {
  const char* b = reinterpret_cast<const char*>(base);
  for (int i = tid; i < nlines; i += nthr) asm volatile("discard.global.L2 [%0], 128;" :: "l"(b + (size_t)i * 128) : "memory");
}
// FA3 fallback only: q / k RMS norm + RoPE, q -> FP8, new K / V rows -> the FP8 cache
__global__ void __launch_bounds__(640) qk_prep_kernel(
    const __nv_bfloat16* __restrict__ qkv, const int64_t* __restrict__ pos, const float* __restrict__ cos_sin,
    const int64_t* __restrict__ loc, const float* __restrict__ k_scale, const float* __restrict__ v_scale,
    __nv_fp8x2_storage_t* __restrict__ q8, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc, int rope, float eps) {
  const int t = blockIdx.x, w = threadIdx.x >> 5, l = threadIdx.x & 31;
  float c = 1.f, sn = 0.f, sc = 1.f;
  int64_t row = 0;
  if (rope && w < 18) {
    const float* cs = cos_sin + (size_t)pos[t] * 64;
    c = cs[l];
    sn = cs[32 + l];
  }
  if (w >= 16) {
    row = loc[t];
    sc = w < 18 ? k_scale[0] : v_scale[0];
  }
  const int col = w < 16 ? w * 64 : (w < 18 ? 1024 + (w - 16) * 64 : 1152 + (w - 18) * 64);
  pdl_wait();
  const __nv_bfloat162 xv = __ldcg(reinterpret_cast<const __nv_bfloat162*>(qkv + (size_t)t * 2304 + col) + l);
  float x0 = __low2float(xv), x1 = __high2float(xv);
  if (w < 18) {
    const float r = rsqrtf(warp_sum(x0 * x0 + x1 * x1) * (1.f / 64.f) + eps);
    x0 *= r;
    x1 *= r;
    if (rope) {
      const float y0 = x0 * c - x1 * sn, y1 = x0 * sn + x1 * c;
      x0 = y0;
      x1 = y1;
    }
  }
  if (w < 16) {
    q8[(size_t)t * 512 + w * 32 + l] = __nv_cvt_float2_to_fp8x2(make_float2(x0, x1), __NV_SATFINITE, __NV_E4M3);
  } else {
    uint8_t* dst = (w < 18 ? kc : vc) + row * 128 + ((w - 16) & 1) * 64;
    reinterpret_cast<__nv_fp8x2_storage_t*>(dst)[l] =
        __nv_cvt_float2_to_fp8x2(make_float2(x0 / sc, x1 / sc), __NV_SATFINITE, __NV_E4M3);
  }
}
// T <= 8 router in FP32 (as SGLang): 8 K-slices x 16 column blocks, partial logits [8][T][256] summed by route_k
template <int T, bool RACE = false>
__global__ void __launch_bounds__(256) router_kx_kernel(const float* __restrict__ h, const float* __restrict__ W,
                                                        float* __restrict__ parts) {
  __shared__ __align__(16) float hs[T][1024];
  const int g = blockIdx.x, sl = blockIdx.y, w = threadIdx.x >> 5, l = threadIdx.x & 31;
  const int kb = 1024 * sl, e0 = 16 * g + 2 * w;
  const float* W0 = W + (size_t)e0 * 8192 + kb;
  const float* W1 = W0 + 8192;
  float4 a[8], b[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    a[j] = ldg_w(W0 + 4 * (l + 32 * j));
    b[j] = ldg_w(W1 + 4 * (l + 32 * j));
  }
  pdl_wait();
  pdl_trigger();
#pragma unroll
  for (int i = threadIdx.x; i < T * 256; i += 256) {
    const int t = i >> 8, c = i & 255;
    const unsigned sa = (unsigned)__cvta_generic_to_shared(&hs[t][4 * c]);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sa), "l"(h + (size_t)t * 8192 + kb + 4 * c) : "memory");
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
  asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();
  float s0[T], s1[T];
#pragma unroll
  for (int t = 0; t < T; ++t) { s0[t] = 0.f; s1[t] = 0.f; }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
#pragma unroll
    for (int t = 0; t < T; ++t) {
      const float4 x = *reinterpret_cast<const float4*>(&hs[t][4 * (l + 32 * j)]);
      s0[t] = fmaf(x.x, a[j].x, fmaf(x.y, a[j].y, fmaf(x.z, a[j].z, fmaf(x.w, a[j].w, s0[t]))));
      s1[t] = fmaf(x.x, b[j].x, fmaf(x.y, b[j].y, fmaf(x.z, b[j].z, fmaf(x.w, b[j].w, s1[t]))));
    }
  }
#pragma unroll
  for (int t = 0; t < T; ++t) {
    const float r0 = warp_sum(s0[t]), r1 = warp_sum(s1[t]);
    if (l == 0) {
      parts[((size_t)sl * T + t) * 256 + e0] = r0;
      parts[((size_t)sl * T + t) * 256 + e0 + 1] = r1;
    }
  }
}
__device__ __forceinline__ unsigned fkey(float x) {
  const unsigned u = __float_as_uint(x);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ void rn1_route(const float* lgv, const float* bs, int ls, int t, int l, int* __restrict__ ids_out,
                                          int* __restrict__ lids_out, float* __restrict__ tw_out, float mult, float route_eps) {
  float s[8];
  unsigned key[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    s[j] = 1.f / (1.f + expf(-lgv[j] * mult));
    key[j] = fkey(s[j] + bs[j]);
  }
  int my_id = 0;
  float my_s = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    unsigned best = 0u;
    int bj = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j)
      if (key[j] > best) { best = key[j]; bj = j; }
    const unsigned m = __reduce_max_sync(0xffffffffu, best);
    const int owner = __ffs(__ballot_sync(0xffffffffu, best == m)) - 1;
    float sv = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) if (j == bj) sv = s[j];
    const int oj = __shfl_sync(0xffffffffu, bj, owner);
    sv = __shfl_sync(0xffffffffu, sv, owner);
    if (l == owner) {
#pragma unroll
      for (int j = 0; j < 8; ++j) if (j == bj) key[j] = 0u;
    }
    if (l == k) { my_id = owner + 32 * oj; my_s = sv; }
  }
  const float tot = warp_sum(l < 8 ? my_s : 0.f);
  if (l < 8) {
    ids_out[t * 8 + l] = my_id;
    lids_out[t * 8 + l] = (my_id - ls) & 255;
    tw_out[t * 8 + l] = my_s / (tot + route_eps);
  }
}
// T 33..64 and > 256: from the combined [pooler | router hi | router lo] GEMM output: top-8 routing (one warp)
// + the pre-expert RMS norm of the pooler row
__global__ void __launch_bounds__(512) route_norm_comb1_kernel(
    const float* __restrict__ comb, const float* __restrict__ bias, const int* __restrict__ ls_ptr,
    const __nv_bfloat16* __restrict__ wraw, int* __restrict__ ids_out, int* __restrict__ lids_out,
    float* __restrict__ tw_out, __nv_bfloat16* __restrict__ x_out, float mult, float route_eps, float eps,
    const void* hdead, int h_rb, int disc_comb) {
  __shared__ float red[32];
  const int t = blockIdx.x, tid = threadIdx.x, l = tid & 31;
  const float* row = comb + (size_t)t * 4608;
  const uint4 wv = reinterpret_cast<const uint4*>(wraw)[tid];
  float bs[8], lgv[8];
  int ls = 0;
  if (tid < 32) {
#pragma unroll
    for (int j = 0; j < 8; ++j) bs[j] = bias[l + 32 * j];
    ls = ls_ptr[0];
  }
  pdl_wait();
  const float4 p0 = __ldcg(reinterpret_cast<const float4*>(row) + 2 * tid), p1 = __ldcg(reinterpret_cast<const float4*>(row) + 2 * tid + 1);
  if (tid < 32) {
#pragma unroll
    for (int j = 0; j < 8; ++j) lgv[j] = __ldcg(row + 4096 + l + 32 * j) + __ldcg(row + 4352 + l + 32 * j);
  }
  float v[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w}, w[8];
  bf16x8_to_f(wv, w);
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss = fmaf(v[i], v[i], ss);
  const float r = rsqrtf(block_sum<512>(ss, red) * (1.f / 4096.f) + eps);
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] = v[i] * r * (1.f + w[i]);
  reinterpret_cast<uint4*>(x_out + (size_t)t * 4096)[tid] = f_to_bf16x8(v);
  if (disc_comb) l2_discard_lines(row, 4096 * 4 / 128, tid, 512);
  if (hdead) l2_discard_lines(reinterpret_cast<const char*>(hdead) + (size_t)t * h_rb, h_rb / 128, tid, 512);
  if (tid < 32) {
    rn1_route(lgv, bs, ls, t, l, ids_out, lids_out, tw_out, mult, route_eps);
    if (disc_comb) l2_discard_lines(row + 4096, 512 * 4 / 128, l, 32);
  }
}
@@WSF_FUNCS@@
#define WSF_NG 16
struct WsfArgs { int* wcnt; unsigned* wdone; int* pos; uint4* xs; int* rtab; int cap; int lcap; int ne; int spin; int mode; int spinc; };
__device__ __forceinline__ void wsf_table(const WsfArgs& f, int lane) {
  const int ct = lane < f.ne ? *reinterpret_cast<volatile int*>(f.wcnt + lane) : 0;
  const int offp = lane * f.cap;
  int* rtab = f.rtab;
  const int nfull = ct / WS_NMAX, rem = ct - nfull * WS_NMAX;
  const int npr = rem > 0 ? ws_npad(rem) : 0, kr = rem > 0 ? ws_cls(npr) : 0;
  const unsigned long long cntp = (unsigned long long)nfull + (rem > 0 ? 1ull << (10 * kr) : 0ull);
  unsigned long long incp = cntp;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) { const unsigned long long tq = __shfl_up_sync(0xffffffffu, incp, o); if (lane >= o) incp += tq; }
  const unsigned long long totp = __shfl_sync(0xffffffffu, incp, 31), excp = incp - cntp;
  int o0 = 0, c1 = 0, c2 = 0, offr = 0, cp1r = 0, cp2r = 0, cf1 = 0, cf2 = 0;
#pragma unroll
  for (int k = 0; k < WS_NCLS; ++k) {
    const int tk = (int)((totp >> (10 * k)) & 0x3ff), npk = ws_clsw(k);
    const int k1 = 32 * (WS_UPT * ws_cost(npk) + WS_T0), k2 = 16 * (WS_UPT * ws_cost2(npk) + WS_T02);
    if (k == 0) { cf1 = k1; cf2 = k2; }
    if (k == kr) {
      const int e_ = (int)((excp >> (10 * k)) & 0x3ff) + (k == 0 ? nfull : 0);
      offr = o0 + e_; cp1r = c1 + e_ * k1; cp2r = c2 + e_ * k2;
    }
    o0 += tk; c1 += tk * k1; c2 += tk * k2;
  }
  const int e0 = (int)(excp & 0x3ff);
  const int w0 = ws_cost(WS_NMAX), w20 = ws_cost2(WS_NMAX);
  for (int c = 0; c < nfull; ++c) rtab[WS_P2 + e0 + c] = ((e0 + c) * cf2) | WS_VB;
  if (rem > 0) rtab[WS_P2 + offr] = cp2r | WS_VB;
#pragma unroll 1
  for (int r = 0; r < WS_TREP; ++r) {
    int* rr = rtab + r * 644;
    for (int c = 0; c < nfull; ++c)
      reinterpret_cast<int4*>(rr + 4)[e0 + c] = make_int4((lane | (WS_NMAX << 8) | (w0 << 16) | (w20 << 24)) | WS_VB,
                                                          (offp + c * WS_NMAX) | WS_VB, WS_NMAX | WS_VB, ((e0 + c) * cf1) | WS_VB);
    if (rem > 0)
      reinterpret_cast<int4*>(rr + 4)[offr] = make_int4((lane | (npr << 8) | (ws_cost(npr) << 16) | (ws_cost2(npr) << 24)) | WS_VB,
                                                        (offp + nfull * WS_NMAX) | WS_VB, rem | WS_VB, cp1r | WS_VB);
    if (lane == 31) { rr[0] = o0 | WS_VB; rr[1] = c1 | WS_VB; rr[2] = (f.ne * f.cap) | WS_VB; rr[3] = c2 | WS_VB; }
  }
  f.wcnt[lane] = 0;
  if (lane <= WSF_NG) f.wdone[lane] = 0u;
}
__device__ __forceinline__ void wsf_spin(int ns) {
  if (ns > 0) {
    unsigned long long t0, t1;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1)); } while (t1 - t0 < (unsigned long long)ns);
  }
}
__device__ __forceinline__ unsigned atom_add_rel(unsigned* p, unsigned v) {
  unsigned r;
  asm volatile("atom.add.release.gpu.global.u32 %0, [%1], %2;" : "=r"(r) : "l"(p), "r"(v) : "memory");
  return r;
}
__device__ __forceinline__ void wsf_count(const WsfArgs& f, int lid, int t, int lane, int* s_sl) {
  if (f.spinc && (t & 1)) wsf_spin(f.spinc);
  int slot = -2;
  if (lane < 8 && (unsigned)lid < (unsigned)f.ne) slot = lid * f.cap + atomicAdd(f.wcnt + lid, 1);
  if (lane < 8) {
    asm volatile("st.relaxed.gpu.global.b32 [%0], %1;" :: "l"(f.pos + t * 8 + lane), "r"(slot) : "memory");
    s_sl[lane] = slot;
  }
  __syncwarp();
  int last = 0;
  if (lane == 0) {
    const int T = gridDim.x;
    const bool rel = f.mode & 4;
    if (f.mode & 2) {
      const int g = t % WSF_NG;
      const unsigned ng = (unsigned)((T - g + WSF_NG - 1) / WSF_NG), ngr = (unsigned)min(T, WSF_NG);
      if (!rel) __threadfence();
      if ((rel ? atom_add_rel(f.wdone + 1 + g, 1u) : atomicAdd(f.wdone + 1 + g, 1u)) == ng - 1u) {
        __threadfence();
        last = atomicAdd(f.wdone, 1u) == ngr - 1u;
      }
    } else {
      if (!rel) __threadfence();
      const unsigned old_ = rel ? atom_add_rel(f.wdone, 1u) : atomicAdd(f.wdone, 1u);
      last = (f.mode & 8) ? old_ == 0u : old_ == (unsigned)T - 1u;
    }
  }
  last = __shfl_sync(0xffffffffu, last, 0);
  if (last) {
    __threadfence();
    wsf_table(f, lane);
  }
}
__device__ __forceinline__ void wsf_scatter(const WsfArgs& f, const float* v, int tid, uint32_t* s_xr, const int* s_sl) {
  const uint4 q = f_to_bf16x8(v);
  {
    uint32_t* d = s_xr + (tid >> 3) * 33 + 4 * (tid & 7);
    d[0] = q.x; d[1] = q.y; d[2] = q.z; d[3] = q.w;
  }
  __syncthreads();
  wsf_spin(f.spin);
  const uint32_t* w = s_xr + (tid >> 3) * 33 + (tid & 7);
  const uint4 o = make_uint4(w[0], w[8], w[16], w[24]);
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const int sl = s_sl[r];
    if (sl >= 0) f.xs[((size_t)(tid >> 3) * f.lcap + sl) * 8 + ((tid & 7) ^ (sl & 7))] = o;
  }
}
__device__ __forceinline__ void rts_ce(unsigned* key, int* jj, float* s, int a, int b) {
  const bool sw = key[b] > key[a] || (key[b] == key[a] && jj[b] < jj[a]);
  const unsigned ka = key[a], kb = key[b];
  const int ja = jj[a], jb = jj[b];
  const float sa = s[a], sb = s[b];
  key[a] = sw ? kb : ka; key[b] = sw ? ka : kb;
  jj[a] = sw ? jb : ja; jj[b] = sw ? ja : jb;
  s[a] = sw ? sb : sa; s[b] = sw ? sa : sb;
}
__device__ __forceinline__ float rn1w_rcp(float d) {   // 441: correctly rounded for 1 <= d < 2^126
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
  return fmaf(r, fmaf(-d, r, 1.f), r);
}
__device__ __forceinline__ int rn1w_route(const float* lgv, const float* bs, int ls, int t, int l, int* __restrict__ ids_out,
                                          int* __restrict__ lids_out, float* __restrict__ tw_out, float mult, float route_eps) {
  __shared__ int rts_j[8];
  __shared__ float rts_s[8];
  float s[8];
  unsigned key[8];
  int jj[8];
  float dd[8];
  bool big = false;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    dd[j] = 1.f + expf(-lgv[j] * mult);
    s[j] = rn1w_rcp(dd[j]);
    big |= !(dd[j] < 0x1p126f);
  }
  if (__any_sync(0xffffffffu, big)) {   // rare: subnormal / zero / NaN results take div.rn
#pragma unroll
    for (int j = 0; j < 8; ++j) s[j] = 1.f / dd[j];
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    key[j] = fkey(s[j] + bs[j]);
    jj[j] = j;
  }
  rts_ce(key, jj, s, 0, 1); rts_ce(key, jj, s, 2, 3); rts_ce(key, jj, s, 4, 5); rts_ce(key, jj, s, 6, 7);
  rts_ce(key, jj, s, 0, 2); rts_ce(key, jj, s, 1, 3); rts_ce(key, jj, s, 4, 6); rts_ce(key, jj, s, 5, 7);
  rts_ce(key, jj, s, 1, 2); rts_ce(key, jj, s, 5, 6);
  rts_ce(key, jj, s, 0, 4); rts_ce(key, jj, s, 1, 5); rts_ce(key, jj, s, 2, 6); rts_ce(key, jj, s, 3, 7);
  rts_ce(key, jj, s, 2, 4); rts_ce(key, jj, s, 3, 5);
  rts_ce(key, jj, s, 1, 2); rts_ce(key, jj, s, 3, 4); rts_ce(key, jj, s, 5, 6);
  int own[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const unsigned m = __reduce_max_sync(0xffffffffu, key[0]);
    const int owner = __ffs(__ballot_sync(0xffffffffu, key[0] == m)) - 1;
    own[k] = owner;
    const bool me = l == owner;
    if (me) { rts_j[k] = jj[0]; rts_s[k] = s[0]; }
#pragma unroll
    for (int q = 0; q < 7; ++q) {
      key[q] = me ? key[q + 1] : key[q];
      jj[q] = me ? jj[q + 1] : jj[q];
      s[q] = me ? s[q + 1] : s[q];
    }
    key[7] = me ? 0u : key[7];
  }
  __syncwarp();
  int my_id = 0;
  float my_s = 0.f;
  if (l < 8) {
    int ow = own[0];
#pragma unroll
    for (int k = 1; k < 8; ++k) ow = l == k ? own[k] : ow;
    my_id = ow + 32 * rts_j[l];
    my_s = rts_s[l];
  }
  __syncwarp();
  const float tot = warp_sum(l < 8 ? my_s : 0.f);
  const int lid = (my_id - ls) & 255;
  if (l < 8) {
    ids_out[t * 8 + l] = my_id;
    lids_out[t * 8 + l] = lid;
    tw_out[t * 8 + l] = my_s / (tot + route_eps);
  }
  return l < 8 ? lid : -1;
}
// The *w kernels (T 65..256) also build the MoE work table and scatter the token rows into expert order (WsfArgs)
// so the WS MoE needs no routing / gather launch.
// route1w: T 65..128 and sliding T 256, routing on the side stream (the router GEMM runs there too)
__global__ void __launch_bounds__(32) route1w_kernel(
    const float* __restrict__ logits, const float* __restrict__ bias, const int* __restrict__ ls_ptr,
    int* __restrict__ ids_out, int* __restrict__ lids_out, float* __restrict__ tw_out, float mult, float route_eps,
    int disc, WsfArgs f) {
  __shared__ int s_sl[8];
  const int t = blockIdx.x, l = threadIdx.x;
  float bs[8], lgv[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) bs[j] = bias[l + 32 * j];
  const int ls = ls_ptr[0];
  pdl_trigger();
  pdl_wait();
#pragma unroll
  for (int j = 0; j < 8; ++j) lgv[j] = __ldcg(logits + (size_t)t * 256 + l + 32 * j);
  const int lid = rn1w_route(lgv, bs, ls, t, l, ids_out, lids_out, tw_out, mult, route_eps);
  wsf_count(f, lid, t, l, s_sl);
  if (disc) l2_discard_lines(logits + (size_t)t * 256, 256 * 4 / 128, l, 32);
}
// nscat1w: ... and the pooler row's norm + scatter on the main stream
__global__ void __launch_bounds__(512, 2) nscat1w_kernel(
    const __nv_bfloat16* __restrict__ p, const __nv_bfloat16* __restrict__ wraw, float eps, const void* hdead, int h_rb,
    int disc, WsfArgs f) {
  __shared__ float red[32];
  __shared__ uint32_t s_xr[64 * 33];
  __shared__ int s_sl[8];
  const int t = blockIdx.x, tid = threadIdx.x;
  const uint4 wv = reinterpret_cast<const uint4*>(wraw)[tid];
  pdl_trigger();
  pdl_wait();
  const uint4 pv = __ldcg(reinterpret_cast<const uint4*>(p + (size_t)t * 4096) + tid);
  if (tid < 8) s_sl[tid] = __ldcg(f.pos + t * 8 + tid);
  float v[8], w[8];
  bf16x8_to_f(pv, v);
  bf16x8_to_f(wv, w);
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss = fmaf(v[i], v[i], ss);
  const float r = rsqrtf(block_sum<512>(ss, red) * (1.f / 4096.f) + eps);
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] = v[i] * r * (1.f + w[i]);
  wsf_scatter(f, v, tid, s_xr, s_sl);
  if (disc) l2_discard_lines(p + (size_t)t * 4096, 4096 * 2 / 128, tid, 512);
  if (hdead) l2_discard_lines(reinterpret_cast<const char*>(hdead) + (size_t)t * h_rb, h_rb / 128, tid, 512);
}
// route_norm_comb1w: T 129..256, from the combined cuBLAS GEMM
__global__ void __launch_bounds__(512, 2) route_norm_comb1w_kernel(
    const float* __restrict__ comb, const float* __restrict__ bias, const int* __restrict__ ls_ptr,
    const __nv_bfloat16* __restrict__ wraw, int* __restrict__ ids_out, int* __restrict__ lids_out,
    float* __restrict__ tw_out, float mult, float route_eps, float eps, const void* hdead, int h_rb, int disc_comb,
    WsfArgs f) {
  __shared__ float red[32];
  __shared__ uint32_t s_xr[64 * 33];
  __shared__ int s_sl[8];
  const int t = blockIdx.x, tid = threadIdx.x, l = tid & 31;
  const float* row = comb + (size_t)t * 4608;
  const uint4 wv = reinterpret_cast<const uint4*>(wraw)[tid];
  float bs[8], lgv[8];
  int ls = 0;
  if (tid < 32) {
#pragma unroll
    for (int j = 0; j < 8; ++j) bs[j] = bias[l + 32 * j];
    ls = ls_ptr[0];
  }
  pdl_trigger();
  pdl_wait();
  const float4 p0 = __ldcg(reinterpret_cast<const float4*>(row) + 2 * tid), p1 = __ldcg(reinterpret_cast<const float4*>(row) + 2 * tid + 1);
  if (tid < 32) {
#pragma unroll
    for (int j = 0; j < 8; ++j) lgv[j] = __ldcg(row + 4096 + l + 32 * j) + __ldcg(row + 4352 + l + 32 * j);
  }
  float v[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w}, w[8];
  bf16x8_to_f(wv, w);
  if ((f.mode & 1) && tid < 32) {
    const int lid = rn1w_route(lgv, bs, ls, t, l, ids_out, lids_out, tw_out, mult, route_eps);
    wsf_count(f, lid, t, l, s_sl);
  }
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss = fmaf(v[i], v[i], ss);
  const float r = rsqrtf(block_sum<512>(ss, red) * (1.f / 4096.f) + eps);
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] = v[i] * r * (1.f + w[i]);
  if (!(f.mode & 1) && tid < 32) {
    const int lid = rn1w_route(lgv, bs, ls, t, l, ids_out, lids_out, tw_out, mult, route_eps);
    wsf_count(f, lid, t, l, s_sl);
  }
  wsf_scatter(f, v, tid, s_xr, s_sl);
  if (disc_comb) l2_discard_lines(row, 4096 * 4 / 128, tid, 512);
  if (hdead) l2_discard_lines(reinterpret_cast<const char*>(hdead) + (size_t)t * h_rb, h_rb / 128, tid, 512);
  if (tid < 32) {
    if (disc_comb) l2_discard_lines(row + 4096, 512 * 4 / 128, l, 32);
  }
}
// T <= 32 routing: sum the NP partial logits, sigmoid + bias, top-8 by a warp arg-max loop, normalized weights
template <int NP>
__global__ void __launch_bounds__(32) route_k_kernel(
    const float* __restrict__ logits, const float* __restrict__ bias, const int* __restrict__ ls_ptr,
    int* __restrict__ ids_out, int* __restrict__ lids_out, float* __restrict__ tw_out, float mult, float route_eps,
    int nparts) {
  const int t = blockIdx.x, l = threadIdx.x;
  float bs[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) bs[j] = bias[l + 32 * j];
  const int ls = ls_ptr[0];
  pdl_wait();
  float s[8];
  unsigned key[8];
  if constexpr (NP > 0) {
    float v[NP][8];
#pragma unroll
    for (int q = 0; q < NP; ++q)
#pragma unroll
      for (int j = 0; j < 8; ++j) v[q][j] = __ldcg(logits + ((size_t)q * gridDim.x + t) * 256 + l + 32 * j);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float lg = 0.f;
#pragma unroll
      for (int q = 0; q < NP; ++q) lg += v[q][j];
      s[j] = 1.f / (1.f + expf(-lg * mult));
      key[j] = fkey(s[j] + bs[j]);
    }
  } else {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float lg = 0.f;
      for (int q = 0; q < nparts; ++q) lg += __ldcg(logits + ((size_t)q * gridDim.x + t) * 256 + l + 32 * j);
      s[j] = 1.f / (1.f + expf(-lg * mult));
      key[j] = fkey(s[j] + bs[j]);
    }
  }
  int my_id = 0;
  float my_s = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    unsigned best = 0u;
    int bj = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j)
      if (key[j] > best) { best = key[j]; bj = j; }
    const unsigned m = __reduce_max_sync(0xffffffffu, best);
    const int owner = __ffs(__ballot_sync(0xffffffffu, best == m)) - 1;
    float sv = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) if (j == bj) sv = s[j];
    const int oj = __shfl_sync(0xffffffffu, bj, owner);
    sv = __shfl_sync(0xffffffffu, sv, owner);
    if (l == owner) {
#pragma unroll
      for (int j = 0; j < 8; ++j) if (j == bj) key[j] = 0u;
    }
    if (l == k) { my_id = owner + 32 * oj; my_s = sv; }
  }
  const float tot = warp_sum(l < 8 ? my_s : 0.f);
  if (l < 8) {
    ids_out[t * 8 + l] = my_id;
    lids_out[t * 8 + l] = (my_id - ls) & 255;
    tw_out[t * 8 + l] = my_s / (tot + route_eps);
  }
}
// pre-expert RMS norm of the pooler output (T 2..8, where the pooler does not fuse it)
__global__ void __launch_bounds__(512) pnorm_kernel(const __nv_bfloat16* __restrict__ p,
                                                    const __nv_bfloat16* __restrict__ wraw,
                                                    __nv_bfloat16* __restrict__ x_out, float eps, int spin_ns) {
  __shared__ float red[32];
  const int t = blockIdx.x, tid = threadIdx.x;
  const uint4 wv = reinterpret_cast<const uint4*>(wraw)[tid];
  pdl_trigger();
  pdl_wait();
  const uint4 pv = __ldcg(reinterpret_cast<const uint4*>(p + (size_t)t * 4096) + tid);
  float v[8], w[8];
  bf16x8_to_f(pv, v);
  bf16x8_to_f(wv, w);
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss = fmaf(v[i], v[i], ss);
  const float r = rsqrtf(block_sum<512>(ss, red) * (1.f / 4096.f) + eps);
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] = v[i] * r * (1.f + w[i]);
  if (spin_ns) {
    uint64_t t0, t1;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1)); } while (t1 - t0 < (uint64_t)spin_ns);
  }
  reinterpret_cast<uint4*>(x_out + (size_t)t * 4096)[tid] = f_to_bf16x8(v);
}
struct BRow {
  float A[8], B[8];
  float4 part;
};
__device__ __forceinline__ void stream_load(float* sv, const float* stream_in, int t, int c0) {
  const float4* sp = reinterpret_cast<const float4*>(stream_in + (size_t)t * 8192 + c0);
  const float4 s0 = __ldcg(sp), s1 = __ldcg(sp + 1);
  sv[0] = s0.x; sv[1] = s0.y; sv[2] = s0.z; sv[3] = s0.w; sv[4] = s1.x; sv[5] = s1.y; sv[6] = s1.z; sv[7] = s1.w;
}
template <bool POST_W>
__device__ __forceinline__ void brow_load(BRow& r, const __nv_bfloat16* branch, int bw, int bstride, const float* sv,
                                          const uint4& pwr, const float4& a0, const float4& a1, const float4& e0,
                                          const float4& e1, int t, int c0) {
  uint4 braw = make_uint4(0u, 0u, 0u, 0u);
  if (c0 < bw) braw = __ldcg(reinterpret_cast<const uint4*>(branch + (size_t)t * bstride + c0));
  float b[8];
  bf16x8_to_f(braw, b);
  if (POST_W) {
    float pw[8];
    bf16x8_to_f(pwr, pw);
#pragma unroll
    for (int k = 0; k < 8; ++k) b[k] *= 1.f + pw[k];
  }
  const float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
  const float ev[8] = {e0.x, e0.y, e0.z, e0.w, e1.x, e1.y, e1.z, e1.w};
  float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    r.A[k] = av[k] * sv[k];
    r.B[k] = ev[k] * b[k];
    p0 = fmaf(b[k], b[k], p0);
    p1 = fmaf(r.A[k], r.A[k], p1);
    p2 = fmaf(r.A[k], r.B[k], p2);
    p3 = fmaf(r.B[k], r.B[k], p3);
  }
  r.part = make_float4(p0, p1, p2, p3);
}
__device__ __forceinline__ void st_f4_pol(float* p, float a, float b, float c, float d, uint64_t pol) {
  asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d),
               "l"(pol) : "memory");
}
template <bool NOSO = false>
__device__ __forceinline__ void brow_store(const BRow& r, const float4& tot, const uint4& qwr, float post_eps,
                                           float pre_eps, float* stream_out, __nv_bfloat16* out,
                                           __nv_bfloat16* out2, float* outf, int t, int c0, uint64_t spol = 0) {
  const float r1 = rsqrtf(tot.x * (1.f / 8192.f) + post_eps);
  const float ss2 = tot.y + 2.f * r1 * tot.z + r1 * r1 * tot.w;
  const float r2 = rsqrtf(ss2 * (1.f / 8192.f) + pre_eps);
  float n[8], q[8];
  bf16x8_to_f(qwr, q);
#pragma unroll
  for (int k = 0; k < 8; ++k) n[k] = r.A[k] + r.B[k] * r1;
  if (NOSO) {
  } else if (spol) {
    st_f4_pol(stream_out + (size_t)t * 8192 + c0, n[0], n[1], n[2], n[3], spol);
    st_f4_pol(stream_out + (size_t)t * 8192 + c0 + 4, n[4], n[5], n[6], n[7], spol);
  } else {
    float4* so = reinterpret_cast<float4*>(stream_out + (size_t)t * 8192 + c0);
    so[0] = make_float4(n[0], n[1], n[2], n[3]);
    so[1] = make_float4(n[4], n[5], n[6], n[7]);
  }
#pragma unroll
  for (int k = 0; k < 8; ++k) n[k] = n[k] * r2 * (1.f + q[k]);
  if (outf != nullptr) {
    float4* fo = reinterpret_cast<float4*>(outf + (size_t)t * 8192 + c0);
    fo[0] = make_float4(n[0], n[1], n[2], n[3]);
    fo[1] = make_float4(n[4], n[5], n[6], n[7]);
  }
  const uint4 o = f_to_bf16x8(n);
  *reinterpret_cast<uint4*>(out + (size_t)t * 8192 + c0) = o;
  if (out2 != nullptr) {
    *reinterpret_cast<uint4*>(out2 + (size_t)t * 16384 + c0) = o;
    *reinterpret_cast<uint4*>(out2 + (size_t)t * 16384 + 8192 + c0) = o;
  }
}
__device__ __forceinline__ float4 warp_sum4(float4 v) {
  v.x = warp_sum(v.x);
  v.y = warp_sum(v.y);
  v.z = warp_sum(v.z);
  v.w = warp_sum(v.w);
  return v;
}
__device__ __forceinline__ float4 add4(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
__device__ __forceinline__ uint32_t b8_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint32_t b8_mapa(uint32_t a, uint32_t rank) {
  uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r;
}
// Residual boundary, T <= 32: one 8-CTA cluster per token row, the row's sums reduced through DSMEM.
// stream_out = alpha * stream_in + beta * norm?(branch); out = RMSnorm(stream_out) * (1 + w) (BF16);
// POST_W: the FFN boundary (post-FFN norm of the branch first). Writes FP32 h32 / row sums for the next stage.
template <bool POST_W, bool EARLY = false>
__global__ void __cluster_dims__(8, 1, 1) __launch_bounds__(128) boundary8p_kernel(
    const __nv_bfloat16* __restrict__ branch, int bw, int bstride, const float* __restrict__ stream_in,
    const __nv_bfloat16* __restrict__ post_w, const float* __restrict__ alpha, const float* __restrict__ beta,
    const __nv_bfloat16* __restrict__ pre_w, float* __restrict__ stream_out, __nv_bfloat16* __restrict__ out,
    __nv_bfloat16* __restrict__ out2, float* __restrict__ outf, float post_eps, float pre_eps, const void* dead0, int dead0_rb,
    const void* dead1, int dead1_rb, int disc_branch, int spin_ns, float* __restrict__ zss) {
  __shared__ float4 wpart[4];
  __shared__ __align__(16) float4 slot[8];
  __shared__ __align__(8) uint64_t mbar;
  const int t = blockIdx.y, i = threadIdx.x, w = i >> 5, l = i & 31;
  if (EARLY) pdl_trigger();
  const uint32_t rank = blockIdx.x;
  if (zss != nullptr && rank == 0 && i == 0) zss[t] = 0.f;
  const int c0 = (int)rank * 1024 + 8 * i;
  const uint32_t mb = b8_smem_u32(&mbar);
  if (i == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(mb) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 128;" :: "r"(mb) : "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  uint4 pwr = make_uint4(0u, 0u, 0u, 0u);
  if (POST_W) pwr = __ldcg(reinterpret_cast<const uint4*>(post_w + c0));
  const uint4 qwr = __ldcg(reinterpret_cast<const uint4*>(pre_w + c0));
  const float4 a0 = __ldcg(reinterpret_cast<const float4*>(alpha + c0)), a1 = __ldcg(reinterpret_cast<const float4*>(alpha + c0) + 1);
  const float4 e0 = __ldcg(reinterpret_cast<const float4*>(beta + c0)), e1 = __ldcg(reinterpret_cast<const float4*>(beta + c0) + 1);
  float sv[8];
  stream_load(sv, stream_in, t, c0);
  pdl_wait();
  BRow r;
  brow_load<POST_W>(r, branch, bw, bstride, sv, pwr, a0, a1, e0, e1, t, c0);
  const float4 ws = warp_sum4(r.part);
  if (l == 0) wpart[w] = ws;
  __syncthreads();
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  if (i < 8) {
    const float4 cp = add4(add4(wpart[0], wpart[1]), add4(wpart[2], wpart[3]));
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                 :: "r"(b8_mapa(b8_smem_u32(&slot[rank]), (uint32_t)i)), "r"(__float_as_uint(cp.x)),
                    "r"(__float_as_uint(cp.y)), "r"(__float_as_uint(cp.z)), "r"(__float_as_uint(cp.w)),
                    "r"(b8_mapa(mb, (uint32_t)i)) : "memory");
  }
  asm volatile("{\n.reg .pred p;\nB8W_%=:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
               "@!p bra B8W_%=;\n}" :: "r"(mb) : "memory");
  float4 tot = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int j = 0; j < 8; ++j) tot = add4(tot, slot[j]);
  if (!EARLY) pdl_trigger();
  if (spin_ns) {
    uint64_t t0, t1;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1)); } while (t1 - t0 < (uint64_t)spin_ns);
  }
  brow_store(r, tot, qwr, post_eps, pre_eps, stream_out, out, out2, outf, t, c0);
}
// The same boundary for T > 32, one CTA per row (512 threads); SEF: T > 128 attention boundary variant
template <bool POST_W, bool LATE = false, bool SEF = false, bool DEF = false>
__global__ void __launch_bounds__(512, 2) boundary_row_kernel(
    const __nv_bfloat16* __restrict__ branch, int bw, int bstride, const float* __restrict__ stream_in,
    const __nv_bfloat16* __restrict__ post_w, const float* __restrict__ alpha, const float* __restrict__ beta,
    const __nv_bfloat16* __restrict__ pre_w, float* __restrict__ stream_out, __nv_bfloat16* __restrict__ out,
    __nv_bfloat16* __restrict__ out2, float* __restrict__ outf, float post_eps, float pre_eps, const void* dead0, int dead0_rb,
    const void* dead1, int dead1_rb, int disc_branch, int spin_ns, float* __restrict__ zss) {
  __shared__ float4 wpart[16];
  const int t = blockIdx.x, i = threadIdx.x, w = i >> 5, l = i & 31;
  BRow r[2];
  uint4 qwr[2];
  float4 part = make_float4(0.f, 0.f, 0.f, 0.f);
  float sv[2][8];
#pragma unroll
  for (int h = 0; h < 2; ++h) stream_load(sv[h], stream_in, t, 8 * i + 4096 * h);
  bool waited = false;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int c0 = 8 * i + 4096 * h;
    uint4 pwr = make_uint4(0u, 0u, 0u, 0u);
    if (POST_W) pwr = *reinterpret_cast<const uint4*>(post_w + c0);
    qwr[h] = *reinterpret_cast<const uint4*>(pre_w + c0);
    const float4 a0 = reinterpret_cast<const float4*>(alpha + c0)[0], a1 = reinterpret_cast<const float4*>(alpha + c0)[1];
    const float4 e0 = reinterpret_cast<const float4*>(beta + c0)[0], e1 = reinterpret_cast<const float4*>(beta + c0)[1];
    if (!waited) { pdl_wait(); waited = true; }
    brow_load<POST_W>(r[h], branch, bw, bstride, sv[h], pwr, a0, a1, e0, e1, t, c0);
    part = add4(part, r[h].part);
  }
  const float4 ws = warp_sum4(part);
  if (l == 0) wpart[w] = ws;
  __syncthreads();
  if (disc_branch) l2_discard_lines(branch + (size_t)t * bstride, bstride * 2 / 128, i, 512);
  if (dead0) l2_discard_lines(reinterpret_cast<const char*>(dead0) + (size_t)t * dead0_rb, dead0_rb / 128, i, 512);
  if (dead1) l2_discard_lines(reinterpret_cast<const char*>(dead1) + (size_t)t * dead1_rb, dead1_rb / 128, i, 512);
  float4 tot = l < 16 ? wpart[l] : make_float4(0.f, 0.f, 0.f, 0.f);
  tot = warp_sum4(tot);
  pdl_trigger();
  uint64_t spol = 0;
  if (SEF) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(spol));
  if (DEF && i == 0) zss[t] = rsqrtf(tot.x * (1.f / 8192.f) + post_eps);
#pragma unroll
  for (int h = 0; h < 2; ++h)
    brow_store<DEF>(r[h], tot, qwr[h], post_eps, pre_eps, stream_out, out, out2, outf, t, 8 * i + 4096 * h, spol);
}
// (1491) FFN boundary with the deferred stream1: s1 = alpha1 * s + (beta1 * a) * r1 (the attention boundary's FP32 ops),
// then the FFN boundary of boundary_row_kernel<true> (NTH 512) / boundary_row1k_kernel<true> (NTH 1024), same reductions.
template <int NTH>
__global__ void __launch_bounds__(NTH, 1024 / NTH) boundary_def_kernel(
    const __nv_bfloat16* __restrict__ branch, int bw, int bstride, const __nv_bfloat16* __restrict__ a_in,
    const float* __restrict__ s_in, const float* __restrict__ alpha1, const float* __restrict__ beta1,
    const float* __restrict__ r1v, const __nv_bfloat16* __restrict__ post_w, const float* __restrict__ alpha,
    const float* __restrict__ beta, const __nv_bfloat16* __restrict__ pre_w, float* __restrict__ stream_out,
    __nv_bfloat16* __restrict__ out, float post_eps, float pre_eps, int disc_a) {
  constexpr int H = 8192 / (8 * NTH), NW = NTH / 32;
  __shared__ float4 wpart[NW];
  const int t = blockIdx.x, i = threadIdx.x, w = i >> 5, l = i & 31;
  BRow r[H];
  uint4 qwr[H];
  float sv[H][8];
#pragma unroll
  for (int h = 0; h < H; ++h) {
    const int c0 = 8 * i + 8 * NTH * h;
    stream_load(sv[h], s_in, t, c0);
    const float4 a0 = reinterpret_cast<const float4*>(alpha1 + c0)[0], a1 = reinterpret_cast<const float4*>(alpha1 + c0)[1];
    const float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
#pragma unroll
    for (int k = 0; k < 8; ++k) sv[h][k] = __fmul_rn(av[k], sv[h][k]);
  }
  pdl_wait();
  const float r1 = __ldcg(r1v + t);
  float4 part = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int h = 0; h < H; ++h) {
    const int c0 = 8 * i + 8 * NTH * h;
    const uint4 araw = __ldcg(reinterpret_cast<const uint4*>(a_in + (size_t)t * 8192 + c0));
    const float4 f0 = reinterpret_cast<const float4*>(beta1 + c0)[0], f1 = reinterpret_cast<const float4*>(beta1 + c0)[1];
    const float ev[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
    float b[8];
    bf16x8_to_f(araw, b);
#pragma unroll
    for (int k = 0; k < 8; ++k) sv[h][k] = __fmaf_rn(__fmul_rn(ev[k], b[k]), r1, sv[h][k]);   // = the attention boundary's FFMA(B, r1, A)
    const uint4 pwr = *reinterpret_cast<const uint4*>(post_w + c0);
    qwr[h] = *reinterpret_cast<const uint4*>(pre_w + c0);
    const float4 a0 = reinterpret_cast<const float4*>(alpha + c0)[0], a1 = reinterpret_cast<const float4*>(alpha + c0)[1];
    const float4 e0 = reinterpret_cast<const float4*>(beta + c0)[0], e1 = reinterpret_cast<const float4*>(beta + c0)[1];
    brow_load<true>(r[h], branch, bw, bstride, sv[h], pwr, a0, a1, e0, e1, t, c0);
    if (H == 1) part = r[h].part; else part = add4(part, r[h].part);
  }
  const float4 ws = warp_sum4(part);
  if (l == 0) wpart[w] = ws;
  __syncthreads();
  if (disc_a) l2_discard_lines(a_in + (size_t)t * 8192, 8192 * 2 / 128, i, NTH);
  float4 tot = l < NW ? wpart[l] : make_float4(0.f, 0.f, 0.f, 0.f);
  tot = warp_sum4(tot);
  pdl_trigger();
#pragma unroll
  for (int h = 0; h < H; ++h)
    brow_store(r[h], tot, qwr[h], post_eps, pre_eps, stream_out, out, nullptr, nullptr, t, 8 * i + 8 * NTH * h, 0);
}
// FFN boundary at T 33..132: one 1024-thread CTA per row, a single wave
template <bool POST_W, bool SEF = false, bool WF = false>
__global__ void __launch_bounds__(1024, 1) boundary_row1k_kernel(
    const __nv_bfloat16* __restrict__ branch, int bw, int bstride, const float* __restrict__ stream_in,
    const __nv_bfloat16* __restrict__ post_w, const float* __restrict__ alpha, const float* __restrict__ beta,
    const __nv_bfloat16* __restrict__ pre_w, float* __restrict__ stream_out, __nv_bfloat16* __restrict__ out,
    __nv_bfloat16* __restrict__ out2, float* __restrict__ outf, float post_eps, float pre_eps, const void* dead0, int dead0_rb,
    const void* dead1, int dead1_rb, int disc_branch, int spin_ns, float* __restrict__ zss) {
  __shared__ float4 wpart[32];
  const int t = blockIdx.x, i = threadIdx.x, w = i >> 5, l = i & 31;
  const int c0 = 8 * i;
  float sv[8];
  stream_load(sv, stream_in, t, c0);
  uint4 pwr = make_uint4(0u, 0u, 0u, 0u);
  pwr = *reinterpret_cast<const uint4*>(post_w + c0);
  const uint4 qwr = *reinterpret_cast<const uint4*>(pre_w + c0);
  const float4 a0 = reinterpret_cast<const float4*>(alpha + c0)[0], a1 = reinterpret_cast<const float4*>(alpha + c0)[1];
  const float4 e0 = reinterpret_cast<const float4*>(beta + c0)[0], e1 = reinterpret_cast<const float4*>(beta + c0)[1];
  pdl_wait();
  BRow r;
  brow_load<POST_W>(r, branch, bw, bstride, sv, pwr, a0, a1, e0, e1, t, c0);
  const float4 ws = warp_sum4(r.part);
  if (l == 0) wpart[w] = ws;
  __syncthreads();
  if (disc_branch) l2_discard_lines(branch + (size_t)t * bstride, bstride * 2 / 128, i, 1024);
  if (dead0) l2_discard_lines(reinterpret_cast<const char*>(dead0) + (size_t)t * dead0_rb, dead0_rb / 128, i, 1024);
  if (dead1) l2_discard_lines(reinterpret_cast<const char*>(dead1) + (size_t)t * dead1_rb, dead1_rb / 128, i, 1024);
  const float4 tot = warp_sum4(wpart[l]);
  pdl_trigger();
  uint64_t spol = 0;
  brow_store(r, tot, qwr, post_eps, pre_eps, stream_out, out, out2, outf, t, c0, spol);
}
__device__ __forceinline__ unsigned ld_acquire_u32(const unsigned* p) {
  unsigned v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ uint4 ldg_stream_u4(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ void uy_bf16x8_to_f(const uint4& u, float* f) {
  f[0] = __uint_as_float(u.x << 16); f[1] = __uint_as_float(u.x & 0xffff0000u);
  f[2] = __uint_as_float(u.y << 16); f[3] = __uint_as_float(u.y & 0xffff0000u);
  f[4] = __uint_as_float(u.z << 16); f[5] = __uint_as_float(u.z & 0xffff0000u);
  f[6] = __uint_as_float(u.w << 16); f[7] = __uint_as_float(u.w & 0xffff0000u);
}
// T = 1 tail: reduce moe_d1h's FP32 expert partials (+ post-expert norm), unpooler GEMV, FFN boundary and the next
// layer's pre-attention norm in one kernel (grid-wide counters order the phases).
template <bool RACE>
__global__ void __launch_bounds__(256, 1) unpool_ffn_y_kernel(
    const float* __restrict__ y32b, const unsigned long long* mctr, const int* lids, const float* mtw,
    const __nv_bfloat16* __restrict__ mnw, int mP, int mne, float meps,
    const __nv_bfloat16* __restrict__ W, const float* __restrict__ stream_in,
    const __nv_bfloat16* __restrict__ post_w, const float* __restrict__ alpha, const float* __restrict__ beta,
    const __nv_bfloat16* __restrict__ pre_w, float* __restrict__ stream_out, __nv_bfloat16* __restrict__ out,
    float4* __restrict__ gpart, unsigned* __restrict__ ctr, float post_eps, float pre_eps) {
  constexpr int T = 1;
  __shared__ float bsm[T][8];
  __shared__ float4 tsum[T];
  __shared__ float s_tw[8];
  __shared__ int s_n;
  __shared__ float s_red[8][8];
  __shared__ float s_fac[8];
  __shared__ __align__(16) uint4 xs[512];
  const int c = blockIdx.x, tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  const int n = 8 * c + w;
  uint4 wr[16];
  const uint4* Wrow = reinterpret_cast<const uint4*>(W + (size_t)n * 4096);
#pragma unroll
  for (int j = 0; j < 16; ++j) wr[j] = ldg_stream_u4(Wrow + j * 32 + l);
  const float pwn = 1.f + __bfloat162float(post_w[n]);
  const int et = tid >> 3, eq = tid & 7;
  const bool ew = et < T;
  const int col = eq == 0 ? 8 * c : 1024 + 56 * c + 8 * (eq - 1);
  float sv[8], av[8], bv[8];
  uint4 qw = make_uint4(0u, 0u, 0u, 0u);
  if (ew) {
    const float4* sp = reinterpret_cast<const float4*>(stream_in + (size_t)et * 8192 + col);
    const float4 s0 = __ldcg(sp), s1 = __ldcg(sp + 1);
    const float4 a0 = reinterpret_cast<const float4*>(alpha + col)[0], a1 = reinterpret_cast<const float4*>(alpha + col)[1];
    const float4 e0 = reinterpret_cast<const float4*>(beta + col)[0], e1 = reinterpret_cast<const float4*>(beta + col)[1];
    qw = *reinterpret_cast<const uint4*>(pre_w + col);
    sv[0] = s0.x; sv[1] = s0.y; sv[2] = s0.z; sv[3] = s0.w; sv[4] = s1.x; sv[5] = s1.y; sv[6] = s1.z; sv[7] = s1.w;
    av[0] = a0.x; av[1] = a0.y; av[2] = a0.z; av[3] = a0.w; av[4] = a1.x; av[5] = a1.y; av[6] = a1.z; av[7] = a1.w;
    bv[0] = e0.x; bv[1] = e0.y; bv[2] = e0.z; bv[3] = e0.w; bv[4] = e1.x; bv[5] = e1.y; bv[6] = e1.z; bv[7] = e1.w;
  }
  if (w == 0) {
    const int key = l < 8 ? __ldcg(lids + l) : -1;
    const float tv = l < 8 ? __ldcg(mtw + l) : 0.f;
    const bool valid = l < 8 && (unsigned)key < (unsigned)mne;
    const unsigned vm = __ballot_sync(0xffffffffu, valid);
    unsigned lt;
    asm("mov.u32 %0, %%lanemask_lt;" : "=r"(lt));
    if (valid) s_tw[__popc(vm & lt)] = tv;
    if (l == 0) s_n = __popc(vm);
  }
  float w1[16];
  {
    float a8[8], b8[8];
    bf16x8_to_f(__ldg(reinterpret_cast<const uint4*>(mnw) + tid), a8);
    bf16x8_to_f(__ldg(reinterpret_cast<const uint4*>(mnw) + 256 + tid), b8);
#pragma unroll
    for (int i = 0; i < 8; ++i) { w1[i] = 1.f + a8[i]; w1[8 + i] = 1.f + b8[i]; }
  }
  pdl_wait();
  __syncthreads();
  const int nloc = s_n;
  const float* y = y32b;
  auto norm = [&](auto rc) {
    constexpr int R = decltype(rc)::value;
    auto live = [&](int r) { return R < 8 || r < nloc; };
    float z[R][16];
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if (live(r)) {
        const float4* yp = reinterpret_cast<const float4*>(y + (size_t)r * 4096);
        const float4 v0 = __ldcg(yp + 2 * tid), v1 = __ldcg(yp + 2 * tid + 1);
        const float4 v2 = __ldcg(yp + 512 + 2 * tid), v3 = __ldcg(yp + 512 + 2 * tid + 1);
        const float yy[16] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w, v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w};
#pragma unroll
        for (int i = 0; i < 16; ++i) z[r][i] = yy[i] * w1[i];
      } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) z[r][i] = 0.f;
      }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
      float ssr = 0.f;
#pragma unroll
      for (int i = 0; i < 16; ++i) ssr = fmaf(z[r][i], z[r][i], ssr);
      ssr = warp_sum(ssr);
      if (l == 0) s_red[w][r] = ssr;
    }
    __syncthreads();
    if (tid < R) {
      float ssum = 0.f;
#pragma unroll
      for (int k = 0; k < 8; ++k) ssum += s_red[k][tid];
      s_fac[tid] = live(tid) ? rsqrtf(ssum * (1.f / 4096.f) + meps) * s_tw[tid] : 0.f;
    }
    __syncthreads();
    float o[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i] = 0.f;
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const float f = s_fac[r];
#pragma unroll
      for (int i = 0; i < 16; ++i) o[i] = fmaf(f, z[r][i], o[i]);
    }
    xs[tid] = f_to_bf16x8(o);
    xs[256 + tid] = f_to_bf16x8(o + 8);
  };
  if (nloc == 2) norm(std::integral_constant<int, 2>{});
  else if (nloc == 3) norm(std::integral_constant<int, 3>{});
  else norm(std::integral_constant<int, 8>{});
  __syncthreads();
  float acc[T];
#pragma unroll
  for (int t = 0; t < T; ++t) acc[t] = 0.f;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    float wf[8];
    uy_bf16x8_to_f(wr[j], wf);
#pragma unroll
    for (int t = 0; t < T; ++t) {
      float xf[8];
      uy_bf16x8_to_f(xs[t * 512 + j * 32 + l], xf);
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[t] = fmaf(xf[i], wf[i], acc[t]);
    }
  }
#pragma unroll
  for (int t = 0; t < T; ++t) {
    const float v = warp_sum(acc[t]);
    if (l == 0) bsm[t][w] = v * pwn;
  }
  __syncthreads();
  float A[8], B[8];
  float4 part = make_float4(0.f, 0.f, 0.f, 0.f);
  if (ew) {
    float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float b = eq == 0 ? bsm[et][k] : 0.f;
      A[k] = av[k] * sv[k];
      B[k] = bv[k] * b;
      p0 = fmaf(b, b, p0);
      p1 = fmaf(A[k], A[k], p1);
      p2 = fmaf(A[k], B[k], p2);
      p3 = fmaf(B[k], B[k], p3);
    }
    part = make_float4(p0, p1, p2, p3);
  }
#pragma unroll
  for (int o = 1; o < 8; o <<= 1) {
    part.x += __shfl_xor_sync(0xffffffffu, part.x, o);
    part.y += __shfl_xor_sync(0xffffffffu, part.y, o);
    part.z += __shfl_xor_sync(0xffffffffu, part.z, o);
    part.w += __shfl_xor_sync(0xffffffffu, part.w, o);
  }
  if (ew && eq == 0) gpart[c * 8 + et] = part;
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    const unsigned old = atomicAdd(ctr, 1u);
    const unsigned target = (old / gridDim.x + 1u) * gridDim.x;
    while ((int)(ld_acquire_u32(ctr) - target) < 0) { }
  }
  __syncthreads();
  if (tid < 64) reinterpret_cast<float4*>(const_cast<float*>(y32b))[c * 64 + tid] = make_float4(0.f, 0.f, 0.f, 0.f);
  if (w < T) {
    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float4 v = __ldcg(gpart + (l + 32 * i) * 8 + w);
      s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
    }
    s.x = warp_sum(s.x); s.y = warp_sum(s.y); s.z = warp_sum(s.z); s.w = warp_sum(s.w);
    if (l == 0) tsum[w] = s;
  }
  __syncthreads();
  pdl_trigger();
  if (ew) {
    const float4 tot = tsum[et];
    const float r1 = rsqrtf(tot.x * (1.f / 8192.f) + post_eps);
    const float ss2 = tot.y + 2.f * r1 * tot.z + r1 * r1 * tot.w;
    const float r2 = rsqrtf(ss2 * (1.f / 8192.f) + pre_eps);
    float nn[8], q[8];
    bf16x8_to_f(qw, q);
#pragma unroll
    for (int k = 0; k < 8; ++k) nn[k] = A[k] + B[k] * r1;
    float4* so = reinterpret_cast<float4*>(stream_out + (size_t)et * 8192 + col);
    so[0] = make_float4(nn[0], nn[1], nn[2], nn[3]);
    so[1] = make_float4(nn[4], nn[5], nn[6], nn[7]);
#pragma unroll
    for (int k = 0; k < 8; ++k) nn[k] = nn[k] * r2 * (1.f + q[k]);
    *reinterpret_cast<uint4*>(out + (size_t)et * 8192 + col) = f_to_bf16x8(nn);
  }
}
static inline cudaStream_t cur_stream() { return at::cuda::getCurrentCUDAStream().stream(); }
template <typename K, typename... Args>
static void launch_pdl(K kernel, dim3 grid, dim3 block, Args... args) {
  cudaLaunchConfig_t c = {};
  c.gridDim = grid;
  c.blockDim = block;
  c.dynamicSmemBytes = 0;
  c.stream = cur_stream();
  cudaLaunchAttribute a[1];
  a[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  a[0].val.programmaticStreamSerializationAllowed = 1;
  c.attrs = a;
  c.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&c, kernel, args...));
}
void qk_prep(torch::Tensor qkv, torch::Tensor pos, torch::Tensor cos_sin, torch::Tensor loc, torch::Tensor k_scale,
             torch::Tensor v_scale, torch::Tensor q8, torch::Tensor kc, torch::Tensor vc, int64_t rope, double eps) {
  const int T = qkv.size(0);
  launch_pdl(qk_prep_kernel, dim3(T), dim3(640), (const __nv_bfloat16*)qkv.data_ptr(), (const int64_t*)pos.data_ptr(),
             (const float*)cos_sin.data_ptr(), (const int64_t*)loc.data_ptr(), (const float*)k_scale.data_ptr(),
             (const float*)v_scale.data_ptr(), (__nv_fp8x2_storage_t*)q8.data_ptr(), (uint8_t*)kc.data_ptr(),
             (uint8_t*)vc.data_ptr(), (int)rope, (float)eps);
}
void route_k(torch::Tensor logits, torch::Tensor bias, torch::Tensor ls, torch::Tensor ids, torch::Tensor lids,
             torch::Tensor tw, double mult, double route_eps) {
  const int T = ids.size(0);
  TORCH_CHECK(logits.dim() == 3 && logits.size(0) == 8, "route_k: [8, T, 256] partial logits");
  route_k_kernel<8><<<T, 32, 0, cur_stream()>>>((const float*)logits.data_ptr(), (const float*)bias.data_ptr(),
             (const int*)ls.data_ptr(), (int*)ids.data_ptr(), (int*)lids.data_ptr(), (float*)tw.data_ptr(),
             (float)mult, (float)route_eps, 8);
}
// (fused attention boundary, T <= 8) router_kx + the boundary of its 1024-column K slice: stream1 / h from the o output,
// the 128 ot row partials (sum b^2, A^2, AB, B^2) and the residual state; column block 0 stores stream1, h (BF16), zeroes zss.
template <int T>
__global__ void __launch_bounds__(256) router_kb_kernel(const float* __restrict__ W, float* __restrict__ parts,
    const __nv_bfloat16* __restrict__ branch, const float4* __restrict__ bpart, const float* __restrict__ stream_in,
    const float* __restrict__ alpha, const float* __restrict__ beta, const __nv_bfloat16* __restrict__ pre_w,
    float* __restrict__ stream_out, __nv_bfloat16* __restrict__ hout, float* __restrict__ zss, float post_eps, float pre_eps) {
  __shared__ __align__(16) float hs[T][1024];
  __shared__ __align__(16) float bes[1024];
  __shared__ __align__(16) float qs[1024];
  __shared__ float2 rr[T];
  const int g = blockIdx.x, sl = blockIdx.y, w = threadIdx.x >> 5, l = threadIdx.x & 31;
  const int kb = 1024 * sl, e0 = 16 * g + 2 * w;
  const float* W0 = W + (size_t)e0 * 8192 + kb;
  const float* W1 = W0 + 8192;
  // pre-wait: A = alpha * stream_in into hs, beta and (1 + pre_w) of the slice into smem (layer inputs / weights only)
  if (threadIdx.x < 128) {
    const int c0 = kb + 8 * threadIdx.x;
    const float4 b0 = __ldg(reinterpret_cast<const float4*>(beta + c0)), b1 = __ldg(reinterpret_cast<const float4*>(beta + c0) + 1);
    reinterpret_cast<float4*>(bes)[2 * threadIdx.x] = b0; reinterpret_cast<float4*>(bes)[2 * threadIdx.x + 1] = b1;
    float q[8];
    bf16x8_to_f(__ldg(reinterpret_cast<const uint4*>(pre_w + c0)), q);
#pragma unroll
    for (int k = 0; k < 8; ++k) q[k] += 1.f;
    reinterpret_cast<float4*>(qs)[2 * threadIdx.x] = make_float4(q[0], q[1], q[2], q[3]);
    reinterpret_cast<float4*>(qs)[2 * threadIdx.x + 1] = make_float4(q[4], q[5], q[6], q[7]);
  }
#pragma unroll
  for (int i = threadIdx.x; i < T * 128; i += 256) {
    const int t = i >> 7, c8 = i & 127, c0 = kb + 8 * c8;
    const float4 a0 = __ldg(reinterpret_cast<const float4*>(alpha + c0)), a1 = __ldg(reinterpret_cast<const float4*>(alpha + c0) + 1);
    const float4* sp = reinterpret_cast<const float4*>(stream_in + (size_t)t * 8192 + c0);
    const float4 s0 = __ldcg(sp), s1 = __ldcg(sp + 1);
    reinterpret_cast<float4*>(&hs[t][8 * c8])[0] = make_float4(a0.x * s0.x, a0.y * s0.y, a0.z * s0.z, a0.w * s0.w);
    reinterpret_cast<float4*>(&hs[t][8 * c8])[1] = make_float4(a1.x * s1.x, a1.y * s1.y, a1.z * s1.z, a1.w * s1.w);
  }
  float4 a[8], b[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    a[j] = ldg_w(W0 + 4 * (l + 32 * j));
    b[j] = ldg_w(W1 + 4 * (l + 32 * j));
  }
  pdl_wait();
  // one round trip: the o output slice and the row partials are loaded together
  constexpr int NB = (T * 128 + 255) / 256;
  uint4 braw[NB];
#pragma unroll
  for (int k = 0; k < NB; ++k) {
    const int i = threadIdx.x + 256 * k;
    if (i < T * 128) braw[k] = __ldcg(reinterpret_cast<const uint4*>(branch + (size_t)(i >> 7) * 8192 + kb + 8 * (i & 127)));
  }
  float4 bpv[4];
  if (w < T) {
#pragma unroll
    for (int k = 0; k < 4; ++k) bpv[k] = __ldcg(bpart + (l + 32 * k) * 8 + w);
  }
  pdl_trigger();
  if (w < T) {   // warp t: the row's totals over the 128 ot partials -> r1 (post-attention norm), r2 (pre-FFN norm)
    float4 tot = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int k = 0; k < 4; ++k) tot = add4(tot, bpv[k]);
    tot = warp_sum4(tot);
    if (l == 0) {
      const float r1 = rsqrtf(tot.x * (1.f / 8192.f) + post_eps);
      const float ss2 = tot.y + 2.f * r1 * tot.z + r1 * r1 * tot.w;
      rr[w] = make_float2(r1, rsqrtf(ss2 * (1.f / 8192.f) + pre_eps));
    }
  }
  if (zss != nullptr && g == 0 && sl == 0 && threadIdx.x < T) zss[threadIdx.x] = 0.f;
  __syncthreads();
#pragma unroll
  for (int k = 0; k < NB; ++k) {
    const int i = threadIdx.x + 256 * k;
    if (i >= T * 128) break;
    const int t = i >> 7, c8 = i & 127, c0 = kb + 8 * c8;
    float bv[8], n[8];
    bf16x8_to_f(braw[k], bv);
    const float2 r = rr[t];
    float av[8], bb[8], qv[8];
    *reinterpret_cast<float4*>(av) = reinterpret_cast<const float4*>(&hs[t][8 * c8])[0];
    *reinterpret_cast<float4*>(av + 4) = reinterpret_cast<const float4*>(&hs[t][8 * c8])[1];
    *reinterpret_cast<float4*>(bb) = reinterpret_cast<const float4*>(bes + 8 * c8)[0];
    *reinterpret_cast<float4*>(bb + 4) = reinterpret_cast<const float4*>(bes + 8 * c8)[1];
    *reinterpret_cast<float4*>(qv) = reinterpret_cast<const float4*>(qs + 8 * c8)[0];
    *reinterpret_cast<float4*>(qv + 4) = reinterpret_cast<const float4*>(qs + 8 * c8)[1];
#pragma unroll
    for (int k = 0; k < 8; ++k) n[k] = av[k] + (bb[k] * bv[k]) * r.x;
    if (g == 0) {
      float4* so = reinterpret_cast<float4*>(stream_out + (size_t)t * 8192 + c0);
      so[0] = make_float4(n[0], n[1], n[2], n[3]);
      so[1] = make_float4(n[4], n[5], n[6], n[7]);
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) n[k] = n[k] * r.y * qv[k];
    reinterpret_cast<float4*>(&hs[t][8 * c8])[0] = make_float4(n[0], n[1], n[2], n[3]);
    reinterpret_cast<float4*>(&hs[t][8 * c8])[1] = make_float4(n[4], n[5], n[6], n[7]);
    if (g == 0) *reinterpret_cast<uint4*>(hout + (size_t)t * 8192 + c0) = f_to_bf16x8(n);
  }
  __syncthreads();
  float s0[T], s1[T];
#pragma unroll
  for (int t = 0; t < T; ++t) { s0[t] = 0.f; s1[t] = 0.f; }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
#pragma unroll
    for (int t = 0; t < T; ++t) {
      const float4 x = *reinterpret_cast<const float4*>(&hs[t][4 * (l + 32 * j)]);
      s0[t] = fmaf(x.x, a[j].x, fmaf(x.y, a[j].y, fmaf(x.z, a[j].z, fmaf(x.w, a[j].w, s0[t]))));
      s1[t] = fmaf(x.x, b[j].x, fmaf(x.y, b[j].y, fmaf(x.z, b[j].z, fmaf(x.w, b[j].w, s1[t]))));
    }
  }
#pragma unroll
  for (int t = 0; t < T; ++t) {
    const float r0 = warp_sum(s0[t]), r1 = warp_sum(s1[t]);
    if (l == 0) {
      parts[((size_t)sl * T + t) * 256 + e0] = r0;
      parts[((size_t)sl * T + t) * 256 + e0 + 1] = r1;
    }
  }
}
void router_kb(torch::Tensor W, torch::Tensor parts, torch::Tensor branch, torch::Tensor bpart, torch::Tensor stream_in,
               torch::Tensor alpha, torch::Tensor beta, torch::Tensor pre_w, torch::Tensor stream_out, torch::Tensor hout,
               torch::Tensor zss, double post_eps, double pre_eps) {
  const int T = branch.size(0);
  TORCH_CHECK(parts.size(0) == 8 && parts.size(1) == T && branch.size(1) == 8192 && branch.stride(0) == 8192
              && hout.size(0) == T && stream_out.size(0) == T && bpart.numel() >= 128 * 8 * 4, "router_kb: shapes");
  float* zp = zss.numel() >= T ? zss.data_ptr<float>() : nullptr;
  switch (T) {
#define RKB(N) case N: launch_pdl(router_kb_kernel<N>, dim3(16, 8), dim3(256), (const float*)W.data_ptr<float>(), \
    parts.data_ptr<float>(), (const __nv_bfloat16*)branch.data_ptr(), (const float4*)bpart.data_ptr<float>(), \
    (const float*)stream_in.data_ptr<float>(), (const float*)alpha.data_ptr<float>(), (const float*)beta.data_ptr<float>(), \
    (const __nv_bfloat16*)pre_w.data_ptr(), stream_out.data_ptr<float>(), (__nv_bfloat16*)hout.data_ptr(), zp, \
    (float)post_eps, (float)pre_eps); break;
    RKB(1) RKB(2) RKB(3) RKB(4) RKB(5) RKB(6) RKB(7) RKB(8)
#undef RKB
    default: TORCH_CHECK(false, "router_kb: T must be 1..8");
  }
}
void router_kx(torch::Tensor h, torch::Tensor W, torch::Tensor parts) {
  const int T = h.size(0);
  TORCH_CHECK(h.scalar_type() == at::kFloat && parts.size(0) == 8 && parts.size(1) == T, "router_kx: FP32 h, [8, T, 256]");
  auto hp = h.data_ptr<float>();
  auto wp = W.data_ptr<float>();
  auto pp = parts.data_ptr<float>();
  switch (T) {
#define RKX(N) case N: launch_pdl(router_kx_kernel<N>, dim3(16, 8), dim3(256), (const float*)hp, (const float*)wp, pp); break;
    RKX(1) RKX(2) RKX(3) RKX(4) RKX(5) RKX(6) RKX(7) RKX(8)
#undef RKX
    default: TORCH_CHECK(false, "router_kx: T must be 1..8");
  }
}
void pnorm(torch::Tensor p, torch::Tensor wraw, torch::Tensor x, double eps) {
  const int T = p.size(0);
  launch_pdl(pnorm_kernel, dim3(T), dim3(512), (const __nv_bfloat16*)p.data_ptr(), (const __nv_bfloat16*)wraw.data_ptr(),
             (__nv_bfloat16*)x.data_ptr(), (float)eps, 0);
}
void route_norm_comb(torch::Tensor comb, torch::Tensor bias, torch::Tensor ls, torch::Tensor wraw, torch::Tensor ids,
                     torch::Tensor lids, torch::Tensor tw, torch::Tensor x, double mult, double route_eps, double eps,
                     torch::Tensor hdead, int64_t disc_comb) {
  const int T = comb.size(0);
  const int h_rb = hdead.numel() ? (int)(hdead.stride(0) * hdead.element_size()) : 0;
  TORCH_CHECK(h_rb % 128 == 0 && comb.stride(0) == 4608, "route_norm_comb: discarded rows must be 128-B multiples");
  launch_pdl(route_norm_comb1_kernel, dim3(T), dim3(512), (const float*)comb.data_ptr(), (const float*)bias.data_ptr(),
             (const int*)ls.data_ptr(), (const __nv_bfloat16*)wraw.data_ptr(), (int*)ids.data_ptr(), (int*)lids.data_ptr(),
             (float*)tw.data_ptr(), (__nv_bfloat16*)x.data_ptr(), (float)mult, (float)route_eps, (float)eps,
             hdead.numel() ? (const void*)hdead.data_ptr() : (const void*)nullptr, h_rb, (int)disc_comb);
}
static WsfArgs wsf_args(torch::Tensor wcnt, torch::Tensor wdone, torch::Tensor pos, torch::Tensor xs, torch::Tensor rtab,
                        int64_t cap, int64_t lcap, int64_t ne, int64_t spin, int64_t race) {
  TORCH_CHECK(wcnt.numel() >= 32 && wdone.numel() >= 1 + WSF_NG && ne <= 32 && cap % 8 == 0 && lcap >= ne * cap + 64 &&
              xs.numel() >= lcap * 4096 && rtab.numel() >= 644, "wsf buffers");
  WsfArgs f;
  f.wcnt = (int*)wcnt.data_ptr(); f.wdone = (unsigned*)wdone.data_ptr(); f.pos = (int*)pos.data_ptr();
  f.xs = (uint4*)xs.data_ptr(); f.rtab = (int*)rtab.data_ptr(); f.cap = (int)cap; f.lcap = (int)lcap; f.ne = (int)ne;
  f.spin = (int)spin; f.mode = (int)race; f.spinc = (int)(spin >> 32);
  return f;
}
void route_w(torch::Tensor logits, torch::Tensor bias, torch::Tensor ls, torch::Tensor ids, torch::Tensor lids,
             torch::Tensor tw, double mult, double route_eps, int64_t disc, torch::Tensor wcnt, torch::Tensor wdone,
             torch::Tensor pos, torch::Tensor xs, torch::Tensor rtab, int64_t cap, int64_t lcap, int64_t ne, int64_t spin,
             int64_t race) {
  const int T = logits.size(0);
  TORCH_CHECK(logits.dim() == 2 && logits.stride(0) == 256 && T > 32 && T <= 256 && cap >= T, "route_w");
  launch_pdl(route1w_kernel, dim3(T), dim3(32), (const float*)logits.data_ptr(), (const float*)bias.data_ptr(),
             (const int*)ls.data_ptr(), (int*)ids.data_ptr(), (int*)lids.data_ptr(), (float*)tw.data_ptr(), (float)mult,
             (float)route_eps, (int)disc, wsf_args(wcnt, wdone, pos, xs, rtab, cap, lcap, ne, spin, race));
}
void nscat_w(torch::Tensor p, torch::Tensor wraw, double eps, torch::Tensor hdead, int64_t disc, torch::Tensor wcnt,
             torch::Tensor wdone, torch::Tensor pos, torch::Tensor xs, torch::Tensor rtab, int64_t cap, int64_t lcap,
             int64_t ne, int64_t spin, int64_t race) {
  const int T = p.size(0);
  const int h_rb = hdead.numel() ? (int)(hdead.stride(0) * hdead.element_size()) : 0;
  TORCH_CHECK(h_rb % 128 == 0 && (!disc || p.stride(0) == 4096) && T > 32 && T <= 256 && cap >= T, "nscat_w");
  launch_pdl(nscat1w_kernel, dim3(T), dim3(512), (const __nv_bfloat16*)p.data_ptr(), (const __nv_bfloat16*)wraw.data_ptr(),
             (float)eps, hdead.numel() ? (const void*)hdead.data_ptr() : (const void*)nullptr, h_rb, (int)disc,
             wsf_args(wcnt, wdone, pos, xs, rtab, cap, lcap, ne, spin, race));
}
void route_norm_comb_w(torch::Tensor comb, torch::Tensor bias, torch::Tensor ls, torch::Tensor wraw, torch::Tensor ids,
                       torch::Tensor lids, torch::Tensor tw, double mult, double route_eps, double eps, torch::Tensor hdead,
                       int64_t disc_comb, torch::Tensor wcnt, torch::Tensor wdone, torch::Tensor pos, torch::Tensor xs,
                       torch::Tensor rtab, int64_t cap, int64_t lcap, int64_t ne, int64_t spin, int64_t race) {
  const int T = comb.size(0);
  const int h_rb = hdead.numel() ? (int)(hdead.stride(0) * hdead.element_size()) : 0;
  TORCH_CHECK(h_rb % 128 == 0 && comb.stride(0) == 4608 && T > 32 && T <= 256 && cap >= T, "route_norm_comb_w");
  launch_pdl(route_norm_comb1w_kernel, dim3(T), dim3(512), (const float*)comb.data_ptr(), (const float*)bias.data_ptr(),
             (const int*)ls.data_ptr(), (const __nv_bfloat16*)wraw.data_ptr(), (int*)ids.data_ptr(), (int*)lids.data_ptr(),
             (float*)tw.data_ptr(), (float)mult, (float)route_eps, (float)eps,
             hdead.numel() ? (const void*)hdead.data_ptr() : (const void*)nullptr, h_rb, (int)disc_comb,
             wsf_args(wcnt, wdone, pos, xs, rtab, cap, lcap, ne, spin, race));
}
void boundary(torch::Tensor branch, int64_t bw, torch::Tensor stream_in, torch::Tensor post_w, torch::Tensor alpha,
              torch::Tensor beta, torch::Tensor pre_w, torch::Tensor stream_out, torch::Tensor out, torch::Tensor out2,
              torch::Tensor outf, double post_eps, double pre_eps, int64_t cluster_max, torch::Tensor dead0,
              torch::Tensor dead1, int64_t disc_branch, torch::Tensor zss) {
  const int T = stream_in.size(0);
  auto bp = (const __nv_bfloat16*)branch.data_ptr();
  const int bstride = branch.size(1);
  auto o2 = out2.numel() ? (__nv_bfloat16*)out2.data_ptr() : (__nv_bfloat16*)nullptr;
  auto of = outf.numel() ? (float*)outf.data_ptr() : (float*)nullptr;
  auto pw = post_w.numel() ? (const __nv_bfloat16*)post_w.data_ptr() : (const __nv_bfloat16*)nullptr;
  auto args = std::make_tuple(bp, (int)bw, bstride, (const float*)stream_in.data_ptr(), pw, (const float*)alpha.data_ptr(),
                              (const float*)beta.data_ptr(), (const __nv_bfloat16*)pre_w.data_ptr(),
                              (float*)stream_out.data_ptr(), (__nv_bfloat16*)out.data_ptr(), o2, of, (float)post_eps,
                              (float)pre_eps,
                              dead0.numel() ? (const void*)dead0.data_ptr() : (const void*)nullptr,
                              dead0.numel() ? (int)(dead0.stride(0) * dead0.element_size()) : 0,
                              dead1.numel() ? (const void*)dead1.data_ptr() : (const void*)nullptr,
                              dead1.numel() ? (int)(dead1.stride(0) * dead1.element_size()) : 0, (int)disc_branch,
                              0,
                              zss.numel() ? (float*)zss.data_ptr() : (float*)nullptr);
  TORCH_CHECK((!dead0.numel() || (dead0.stride(0) * dead0.element_size()) % 128 == 0) &&
              (!dead1.numel() || (dead1.stride(0) * dead1.element_size()) % 128 == 0) &&
              (!disc_branch || (bstride * 2) % 128 == 0), "boundary: discarded rows must be 128-B multiples");
  // pw (post-FFN norm weight given) = the FFN boundary, else the attention boundary
  std::apply([&](auto... a) {
    if (T <= cluster_max) {   // one 8-CTA cluster per row (DSMEM row reduction)
      if (pw) launch_pdl(boundary8p_kernel<true>, dim3(8, T), dim3(128), a...);
      else if (T <= 8) launch_pdl(boundary8p_kernel<false, true>, dim3(8, T), dim3(128), a...);
      else launch_pdl(boundary8p_kernel<false>, dim3(8, T), dim3(128), a...);
    } else if (pw && T <= 132) {   // one 1024-thread CTA per row: a single wave
      launch_pdl(boundary_row1k_kernel<true>, dim3(T), dim3(1024), a...);
    } else if (!pw && zss.numel()) {   // (1491) deferred stream1: r1 -> zss, no stream_out
      if (T > 128) launch_pdl(boundary_row_kernel<false, false, true, true>, dim3(T), dim3(512), a...);
      else launch_pdl(boundary_row_kernel<false, false, false, true>, dim3(T), dim3(512), a...);
    } else if (!pw && T > 128) {
      launch_pdl(boundary_row_kernel<false, false, true>, dim3(T), dim3(512), a...);
    } else {
      if (pw) launch_pdl(boundary_row_kernel<true>, dim3(T), dim3(512), a...);
      else launch_pdl(boundary_row_kernel<false>, dim3(T), dim3(512), a...);
    }
  }, args);
}
void boundary_def(torch::Tensor branch, int64_t bw, torch::Tensor a_in, torch::Tensor s_in, torch::Tensor alpha1,
                  torch::Tensor beta1, torch::Tensor r1, torch::Tensor post_w, torch::Tensor alpha, torch::Tensor beta,
                  torch::Tensor pre_w, torch::Tensor stream_out, torch::Tensor out, double post_eps, double pre_eps,
                  int64_t disc_a) {
  const int T = s_in.size(0);
  TORCH_CHECK(T > 32 && a_in.size(1) == 8192 && a_in.is_contiguous() && branch.size(1) == bw && bw == 8192, "boundary_def");
  auto args = std::make_tuple((const __nv_bfloat16*)branch.data_ptr(), (int)bw, (int)branch.size(1),
                              (const __nv_bfloat16*)a_in.data_ptr(), (const float*)s_in.data_ptr(),
                              (const float*)alpha1.data_ptr(), (const float*)beta1.data_ptr(), (const float*)r1.data_ptr(),
                              (const __nv_bfloat16*)post_w.data_ptr(), (const float*)alpha.data_ptr(),
                              (const float*)beta.data_ptr(), (const __nv_bfloat16*)pre_w.data_ptr(),
                              (float*)stream_out.data_ptr(), (__nv_bfloat16*)out.data_ptr(), (float)post_eps,
                              (float)pre_eps, (int)disc_a);
  std::apply([&](auto... x) {
    if (T <= 132) launch_pdl(boundary_def_kernel<1024>, dim3(T), dim3(1024), x...);
    else launch_pdl(boundary_def_kernel<512>, dim3(T), dim3(512), x...);
  }, args);
}
void unpool_ffn_y(torch::Tensor y32, torch::Tensor mctr, torch::Tensor lids, torch::Tensor mtw, torch::Tensor mnw,
                  int64_t mP, int64_t mne, double meps, int64_t race, torch::Tensor W, torch::Tensor stream_in,
                  torch::Tensor post_w, torch::Tensor alpha, torch::Tensor beta, torch::Tensor pre_w,
                  torch::Tensor stream_out, torch::Tensor out, torch::Tensor gpart, torch::Tensor ctr, double post_eps,
                  double pre_eps) {
  TORCH_CHECK(lids.numel() == 8 && mtw.numel() == 8 && y32.numel() >= 2 * 8 * 4096 && mctr.scalar_type() == torch::kInt64 &&
              mP >= 1 && mne <= 32 && mnw.numel() == 4096, "unpool_ffn_y: T = 1 decode-1 MoE state");
  auto args = std::make_tuple((const float*)y32.data_ptr(), (const unsigned long long*)mctr.data_ptr(),
                              (const int*)lids.data_ptr(), (const float*)mtw.data_ptr(),
                              (const __nv_bfloat16*)mnw.data_ptr(), (int)mP, (int)mne, (float)meps,
                              (const __nv_bfloat16*)W.data_ptr(), (const float*)stream_in.data_ptr(),
                              (const __nv_bfloat16*)post_w.data_ptr(), (const float*)alpha.data_ptr(),
                              (const float*)beta.data_ptr(), (const __nv_bfloat16*)pre_w.data_ptr(),
                              (float*)stream_out.data_ptr(), (__nv_bfloat16*)out.data_ptr(), (float4*)gpart.data_ptr(),
                              (unsigned*)ctr.data_ptr(), (float)post_eps, (float)pre_eps);
  std::apply([&](auto... a) { launch_pdl(unpool_ffn_y_kernel<false>, dim3(128), dim3(256), a...); }, args);
}
}
"""

GLUE_CPP = """
namespace GLUE_NS {
void qk_prep(torch::Tensor qkv, torch::Tensor pos, torch::Tensor cos_sin, torch::Tensor loc, torch::Tensor k_scale,
             torch::Tensor v_scale, torch::Tensor q8, torch::Tensor kc, torch::Tensor vc, int64_t rope, double eps);
void boundary(torch::Tensor branch, int64_t bw, torch::Tensor stream_in, torch::Tensor post_w, torch::Tensor alpha,
              torch::Tensor beta, torch::Tensor pre_w, torch::Tensor stream_out, torch::Tensor out, torch::Tensor out2,
              torch::Tensor outf, double post_eps, double pre_eps, int64_t cluster_max, torch::Tensor dead0,
              torch::Tensor dead1, int64_t disc_branch, torch::Tensor zss);
void route_norm_comb(torch::Tensor comb, torch::Tensor bias, torch::Tensor ls, torch::Tensor wraw, torch::Tensor ids,
                     torch::Tensor lids, torch::Tensor tw, torch::Tensor x, double mult, double route_eps, double eps,
                     torch::Tensor hdead, int64_t disc_comb);
void route_k(torch::Tensor logits, torch::Tensor bias, torch::Tensor ls, torch::Tensor ids, torch::Tensor lids,
             torch::Tensor tw, double mult, double route_eps);
void pnorm(torch::Tensor p, torch::Tensor wraw, torch::Tensor x, double eps);
void router_kx(torch::Tensor h, torch::Tensor W, torch::Tensor parts);
void router_kb(torch::Tensor W, torch::Tensor parts, torch::Tensor branch, torch::Tensor bpart, torch::Tensor stream_in,
               torch::Tensor alpha, torch::Tensor beta, torch::Tensor pre_w, torch::Tensor stream_out, torch::Tensor hout,
               torch::Tensor zss, double post_eps, double pre_eps);
void unpool_ffn_y(torch::Tensor y32, torch::Tensor mctr, torch::Tensor lids, torch::Tensor mtw, torch::Tensor mnw,
                  int64_t mP, int64_t mne, double meps, int64_t race, torch::Tensor W, torch::Tensor stream_in,
                  torch::Tensor post_w, torch::Tensor alpha, torch::Tensor beta, torch::Tensor pre_w,
                  torch::Tensor stream_out, torch::Tensor out, torch::Tensor gpart, torch::Tensor ctr, double post_eps,
                  double pre_eps);
void boundary_def(torch::Tensor branch, int64_t bw, torch::Tensor a_in, torch::Tensor s_in, torch::Tensor alpha1,
                  torch::Tensor beta1, torch::Tensor r1, torch::Tensor post_w, torch::Tensor alpha, torch::Tensor beta,
                  torch::Tensor pre_w, torch::Tensor stream_out, torch::Tensor out, double post_eps, double pre_eps,
                  int64_t disc_a);
void route_norm_comb_w(torch::Tensor comb, torch::Tensor bias, torch::Tensor ls, torch::Tensor wraw, torch::Tensor ids,
                       torch::Tensor lids, torch::Tensor tw, double mult, double route_eps, double eps, torch::Tensor hdead,
                       int64_t disc_comb, torch::Tensor wcnt, torch::Tensor wdone, torch::Tensor pos, torch::Tensor xs,
                       torch::Tensor rtab, int64_t cap, int64_t lcap, int64_t ne, int64_t spin, int64_t race);
void route_w(torch::Tensor logits, torch::Tensor bias, torch::Tensor ls, torch::Tensor ids, torch::Tensor lids,
             torch::Tensor tw, double mult, double route_eps, int64_t disc, torch::Tensor wcnt, torch::Tensor wdone,
             torch::Tensor pos, torch::Tensor xs, torch::Tensor rtab, int64_t cap, int64_t lcap, int64_t ne, int64_t spin,
             int64_t race);
void nscat_w(torch::Tensor p, torch::Tensor wraw, double eps, torch::Tensor hdead, int64_t disc, torch::Tensor wcnt,
             torch::Tensor wdone, torch::Tensor pos, torch::Tensor xs, torch::Tensor rtab, int64_t cap, int64_t lcap,
             int64_t ne, int64_t spin, int64_t race);
}
using GLUE_NS::qk_prep; using GLUE_NS::boundary; using GLUE_NS::route_norm_comb; using GLUE_NS::route_k;
using GLUE_NS::pnorm; using GLUE_NS::router_kx; using GLUE_NS::unpool_ffn_y; using GLUE_NS::router_kb;
using GLUE_NS::route_norm_comb_w; using GLUE_NS::route_w; using GLUE_NS::nscat_w; using GLUE_NS::boundary_def;
"""

# WS work-table helpers for the router kernels, generated from the same tables as the MoE's (one source of truth)
def _wsf_funcs():
    import re as _re
    src = CUDA_SRC + WS_SRC
    def d(name):
        return int(_re.search(r"#define " + name + r" (\d+)", src).group(1))
    kgu, maxch = d("WS_KGU"), d("WS_MAXCH")
    assert d("WS_TREP") == 1 and "#define WS_VALT 1" in src, "wsf: one self-validating table replica"
    desc = sorted(WS_NSET, reverse=True)
    lines = [
        f"#define WS_NMAX {WS_NMAX}", f"#define WS_UPT {64 // kgu}", f"#define WS_T0 {d('WS_T0')}", f"#define WS_T02 {d('WS_T02')}",
        f"#define WS_P2 {4 + 4 * maxch}", "#define WS_VB 0x80000000", "#define WS_TREP 1", f"#define WS_NCLS {len(WS_NSET)}",
        "__device__ __forceinline__ int ws_npad(int pc) { return " + " : ".join(f"pc <= {n} ? {n}" for n in WS_NSET[:-1]) + f" : {WS_NMAX}; }}",
        "__device__ __forceinline__ int ws_cost(int np) { return " + " : ".join(f"np <= {n} ? {WS_COST1[n]}" for n in WS_NSET[:-1]) + f" : {WS_COST1[WS_NMAX]}; }}",
        "__device__ __forceinline__ int ws_cost2(int np) { return " + " : ".join(f"np <= {n} ? {WS_COST2[n]}" for n in WS_NSET[:-1]) + f" : {WS_COST2[WS_NMAX]}; }}",
        "__device__ __forceinline__ int ws_clsw(int k) { return " + " : ".join(f"k == {i} ? {n}" for i, n in enumerate(desc[:-1])) + f" : {min(WS_NSET)}; }}",
        "__device__ __forceinline__ int ws_cls(int np) { return " + " : ".join(f"np >= {n} ? {i}" for i, n in enumerate(desc[:-1])) + f" : {len(WS_NSET) - 1}; }}",
    ]
    return "\n".join(lines)

def _wsf_bufs(state, tokens, dev):
    ms = state["moe"]
    cap = (tokens + 7) // 8 * 8
    lcap = 32 * cap + 64
    xs = torch.empty((lcap * 4096,), dtype=torch.bfloat16, device=dev)
    return dict(cap=cap, lcap=lcap, xs=xs,
                args=(ms["wcnt"], ms["wdone"], ms["posq"], xs, ms["rtab_ws"], cap, lcap, int(ms["ne"]), 0, 5))

def _moe_ws_pre(ms, wb, topk_weights, tokens, dev):
    lcap = wb["lcap"]
    inter = torch.empty((lcap * 4096,), dtype=torch.bfloat16, device=dev)
    out = torch.empty((tokens, 4096), dtype=torch.bfloat16, device=dev)
    ms["ext"].moe_forward_ws_pre(topk_weights.float().contiguous(), ms["w13c"], ms["w13c6"], ms["gs13"], ms["w2c"], ms["w2c6"],
                                 ms["gs2"], ms["nw"], wb["xs"], inter, ms["yqc"], ms["posq"], out, ms["ssq"], ms["done1"],
                                 ms["rtab_ws"], ms["wsp1"], ms["wsp2"], ms["flags1"], ms["flags2"], ms["ls"], ms["ne"], lcap,
                                 ms["sms"], int(ms["ws6"]))
    return out
_GLUE = None

def _glue():
    global _GLUE
    if _GLUE is None:
        src = GLUE_SRC.replace("@@WSF_FUNCS@@", _wsf_funcs())
        gname = "okc_dl_2033g_" + hashlib.md5((src + GLUE_CPP).encode()).hexdigest()[:8]
        _GLUE = load_inline(
            name=gname,
            cpp_sources=GLUE_CPP.replace("GLUE_NS", gname + "_ns"),
            cuda_sources=src.replace("GLUE_NS", gname + "_ns"),
            functions=["qk_prep", "boundary", "route_norm_comb", "route_k", "pnorm",
                       "router_kx", "unpool_ffn_y", "route_norm_comb_w", "route_w", "nscat_w", "boundary_def", "router_kb"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"],
            verbose=False,
        )
    return _GLUE

# SGLang's BF16 GEMM dispatch (cuBLAS), for shapes without a custom kernel
def _gemm(x, w):
    return _bf16_gemm_dispatch_impl(x, w, None)

# residual gate -> (alpha, beta) of stream_out = alpha * stream + beta * branch
def _residual_coefficients(gate):
    w = gate.float() / 0.3
    beta = torch.sigmoid(w)
    alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=1e-3))
    return alpha.contiguous(), beta.contiguous()

OT5_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace OKC_NS {
SM90_HELPERS
WGMMA_WRAPPERS
// o projection at T <= 32: wgmma on BF16 weights in 64-row tiles, x via TMA.
template <int T, int KB, int NCH>
__global__ void __launch_bounds__(160, 1)
ot_kernel(const uint8_t* __restrict__ wo, const __grid_constant__ CUtensorMap xmap, __nv_bfloat16* __restrict__ out,
          int m, int N, int pdlf, const float* __restrict__ sin_, const float* __restrict__ alpha,
          const float* __restrict__ beta, float4* __restrict__ bpart) {
  __shared__ float4 bred[4][T <= 8 ? 8 : 1];
  constexpr int WB = 64 * 128, CB = (KB / NCH) * WB, XB = T * 128;
  static_assert(KB % NCH == 0 && T % 8 == 0 && T <= 256, "ot tiling");
  extern __shared__ uint8_t smo[];
  __shared__ __align__(8) uint64_t wfull[NCH], xfull;
  const uint32_t base = (su32(smo) + 1023u) & ~1023u;
  const uint32_t xsm = base, wsm = base + KB * XB;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int c = blockIdx.x;
  if (tid == 128) {
#pragma unroll
    for (int i = 0; i < NCH; ++i) mbar_init(su32(&wfull[i]), 1);
    mbar_init(su32(&xfull), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp == 4) {
    if (lane == 0) {
      asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
      const uint64_t pol = pol_first();
      const uint8_t* src = wo + (size_t)c * KB * WB;
      if (pdlf & 1) {
#pragma unroll
        for (int i = 0; i < NCH; ++i) {
          mbar_arrive_tx(su32(&wfull[i]), CB);
          bulk_g2s(wsm + i * CB, src + (size_t)i * CB, CB, su32(&wfull[i]), pol);
        }
      }
      pdl_wait(pdlf);
      mbar_arrive_tx(su32(&xfull), KB * XB);
      asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
                   :: "r"(xsm), "l"(&xmap), "r"(0), "r"(0), "r"(0), "r"(su32(&xfull)) : "memory");
      if (!(pdlf & 1)) {
#pragma unroll
        for (int i = 0; i < NCH; ++i) {
          mbar_arrive_tx(su32(&wfull[i]), CB);
          bulk_g2s(wsm + i * CB, src + (size_t)i * CB, CB, su32(&wfull[i]), pol);
        }
      }
    } else {
      pdl_wait(pdlf);
    }
    pdl_trigger(pdlf, 1);
    return;
  }
  float d[T / 2];
#pragma unroll
  for (int i = 0; i < T / 2; ++i) d[i] = 0.f;
  // (fused boundary, T <= 8) pre-wait: A = alpha s and beta of this thread's 2 rows (= output columns) x T / 4 tokens
  constexpr int TF = T <= 8 ? T / 4 : 1;
  float fA[2][TF], fbe[2];
  if constexpr (T <= 8) {
    if (bpart != nullptr) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int col = 64 * c + 16 * warp + (lane >> 2) + 8 * h;
        const float al = __ldg(alpha + col);
        fbe[h] = __ldg(beta + col);
#pragma unroll
        for (int k = 0; k < TF; ++k) {
          const int tok = 8 * (k >> 1) + 2 * (lane & 3) + (k & 1);
          fA[h][k] = tok < m ? al * __ldcg(sin_ + (size_t)tok * N + col) : 0.f;
        }
      }
    }
  }
  mbar_wait(su32(&xfull), 0);
#pragma unroll
  for (int ch = 0; ch < NCH; ++ch) {
    mbar_wait(su32(&wfull[ch]), 0);
    wg_fence();
#pragma unroll
    for (int kb = ch * (KB / NCH); kb < (ch + 1) * (KB / NCH); ++kb) {
      const uint64_t da = mkdesc(wsm + kb * WB), db = mkdesc(xsm + kb * XB);
#pragma unroll
      for (int k = 0; k < 4; ++k) wgmma_ss<T>(d, da + 2 * k, db + 2 * k);
    }
    wg_commit();
  }
  wg_wait<0>();
  {   // direct paired bf16x2 stores: lanes l and l ^ 4 hold rows r, r ^ 1 of tokens t, t + 1
    const int g = (lane >> 2) & 1;
#pragma unroll
    for (int j = 0; j < T / 8; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float v0 = d[4 * j + 2 * h], v1 = d[4 * j + 2 * h + 1];
        const float rv = __shfl_xor_sync(0xFFFFFFFFu, g ? v0 : v1, 4);
        const int row = 16 * warp + ((lane >> 2) & ~1) + 8 * h, tok = 8 * j + 2 * (lane & 3) + g;
        const __nv_bfloat162 pr = g ? __floats2bfloat162_rn(rv, v1) : __floats2bfloat162_rn(v0, rv);
        if (tok < m) *reinterpret_cast<__nv_bfloat162*>(out + (size_t)tok * N + 64 * c + row) = pr;
      }
  }
  if constexpr (T <= 8) {
    if (bpart != nullptr) {   // row partials of the attention boundary: (sum b^2, sum A^2, sum A B, sum B^2) per token
      float4 ps[TF];
#pragma unroll
      for (int k = 0; k < TF; ++k) {
        ps[k] = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const float b = __bfloat162float(__float2bfloat16_rn(d[4 * (k >> 1) + 2 * h + (k & 1)]));
          const float A = fA[h][k], B = fbe[h] * b;
          ps[k].x = fmaf(b, b, ps[k].x); ps[k].y = fmaf(A, A, ps[k].y); ps[k].z = fmaf(A, B, ps[k].z); ps[k].w = fmaf(B, B, ps[k].w);
        }
#pragma unroll
        for (int o = 4; o < 32; o <<= 1) {
          ps[k].x += __shfl_xor_sync(0xFFFFFFFFu, ps[k].x, o); ps[k].y += __shfl_xor_sync(0xFFFFFFFFu, ps[k].y, o);
          ps[k].z += __shfl_xor_sync(0xFFFFFFFFu, ps[k].z, o); ps[k].w += __shfl_xor_sync(0xFFFFFFFFu, ps[k].w, o);
        }
        if (lane < 4) bred[warp][8 * (k >> 1) + 2 * lane + (k & 1)] = ps[k];
      }
      asm volatile("bar.sync 1, 128;" ::: "memory");
      if (tid < T) {
        const float4 a = bred[0][tid], b2 = bred[1][tid], e = bred[2][tid], f = bred[3][tid];
        bpart[c * 8 + tid] = make_float4(((a.x + b2.x) + e.x) + f.x, ((a.y + b2.y) + e.y) + f.y,
                                         ((a.z + b2.z) + e.z) + f.z, ((a.w + b2.w) + e.w) + f.w);
      }
    }
  }
  pdl_trigger(pdlf, 0);
}
template <int T, int KB, int NCH>
void launch_ot(const torch::Tensor& wo, const torch::Tensor& x, torch::Tensor& out, int m, int N, int pdl,
               const float* sin_, const float* alpha, const float* beta, float4* bpart) {
  const int K = x.size(1);
  TORCH_CHECK(K == KB * 64 && m <= T && N % 64 == 0, "ot: shape");
  CUtensorMap xm;
  {
    cuuint64_t gdim[3] = {64, (cuuint64_t)m, (cuuint64_t)KB};
    cuuint64_t gstr[2] = {(cuuint64_t)x.stride(0) * 2, 128};
    cuuint32_t box[3] = {64, (cuuint32_t)T, (cuuint32_t)KB};
    cuuint32_t es[3] = {1, 1, 1};
    const CUresult r = get_encode()(&xm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, x.data_ptr(), gdim, gstr, box, es,
                                    CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                    CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "ot: x tensor map failed: ", (int)r);
  }
  const int smem = 1024 + KB * T * 128 + KB * 64 * 128;
  auto kern = ot_kernel<T, KB, NCH>;
  static bool attr = false;
  if (!attr) {
    const cudaError_t e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    TORCH_CHECK(e == cudaSuccess, "cudaFuncSetAttribute: ", cudaGetErrorString(e));
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(N / 64);
  cfg.blockDim = dim3(160);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  int na = 0;
  if (pdl & 1) {
    at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[na].val.programmaticStreamSerializationAllowed = 1;
    ++na;
  }
  cfg.attrs = at;
  cfg.numAttrs = na;
  const cudaError_t err = cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)wo.data_ptr(), xm,
                                             reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), m, N, pdl, sin_, alpha, beta, bpart);
  TORCH_CHECK(err == cudaSuccess, "ot launch failed: ", cudaGetErrorString(err));
}
void ot_run(torch::Tensor wo, torch::Tensor x, torch::Tensor out, int64_t m, int64_t cfg, int64_t pdl,
            torch::Tensor sin_, torch::Tensor alpha, torch::Tensor beta, torch::Tensor bpart, int64_t fuse) {
  const int N = out.size(1);
  if (fuse) TORCH_CHECK(m <= 8 && N == 8192 && bpart.numel() >= 128 * 8 * 4 && sin_.numel() >= m * 8192 && alpha.numel() == 8192
                        && beta.numel() == 8192, "ot: fused boundary buffers");
  const float* sp = fuse ? sin_.data_ptr<float>() : nullptr;
  const float* ap = fuse ? alpha.data_ptr<float>() : nullptr;
  const float* bp = fuse ? beta.data_ptr<float>() : nullptr;
  float4* pp = fuse ? reinterpret_cast<float4*>(bpart.data_ptr<float>()) : nullptr;
  switch (cfg) {
#define OT(CODE, T, KB, NCH) case CODE: launch_ot<T, KB, NCH>(wo, x, out, (int)m, N, (int)pdl, sp, ap, bp, pp); break;
    OT_LIST
#undef OT
    default: TORCH_CHECK(false, "unknown ot config ", cfg);
  }
}
}
"""
OT5_CPP_SRC = ("namespace OKC_NS { void ot_run(torch::Tensor wo, torch::Tensor x, torch::Tensor out, int64_t m, int64_t cfg, "
              "int64_t pdl, torch::Tensor sin_, torch::Tensor alpha, torch::Tensor beta, torch::Tensor bpart, int64_t fuse); }\n"
              "using OKC_NS::ot_run;")

def _ot5_wg_wrappers(ns):
    out = ["template <int N> __device__ __forceinline__ void wgmma_ss(float* d, uint64_t da, uint64_t db);"]
    for n in ns:
        nr = n // 2
        regs = ",".join(f"%{i}" for i in range(nr))
        outs = ", ".join(f'"+f"(d[{i}])' for i in range(nr))
        out.append(
            f"template <> __device__ __forceinline__ void wgmma_ss<{n}>(float* d, uint64_t da, uint64_t db) {{\n"
            f'  asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{nr}, %{nr + 1}, 1, 1, 1, 0, 0;\\n"\n'
            f"    : {outs}\n"
            f'    : "l"(da), "l"(db));\n'
            "}")
    return "\n".join(out)

def _ot5_pack_w64(w: torch.Tensor) -> torch.Tensor:
    n, k = w.shape
    v = w.contiguous().view(n // 64, 64, k // 64, 8, 8).permute(0, 2, 1, 3, 4)
    r = torch.arange(64, device=w.device)
    c = torch.arange(8, device=w.device)
    idx = (c[None, :] ^ (r[:, None] & 7))[None, None, :, :, None].expand(n // 64, k // 64, 64, 8, 8)
    return torch.gather(v, 3, idx).contiguous().view(torch.uint8).reshape(-1)
_OT5_CONFIGS = {nt: (8 * nt, 16, 4) for nt in (1, 2, 3, 4, 5, 6)}
_OT5_EXT = None

def _ot5_code(t, kb, nch):
    return (t * 100 + kb) * 10 + nch

def _ot5_ext():
    global _OT5_EXT
    if _OT5_EXT is None:
        ol = " ".join(f"OT({_ot5_code(*c)},{c[0]},{c[1]},{c[2]})" for c in sorted(set(_OT5_CONFIGS.values())))
        src = (_with_helpers(OT5_CUDA_SRC).replace("WGMMA_WRAPPERS", _ot5_wg_wrappers(sorted({c[0] for c in _OT5_CONFIGS.values()})))
               .replace("OT_LIST", ol))
        name = "okc_dl_2033o_" + hashlib.md5(src.encode()).hexdigest()[:8]
        _OT5_EXT = load_inline(
            name=name,
            cpp_sources=OT5_CPP_SRC.replace("OKC_NS", name),
            cuda_sources=src.replace("OKC_NS", name),
            functions=["ot_run"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"],
            verbose=False,
        )
    return _OT5_EXT

def _ot5_use(state, m, sliding):
    return (1 if sliding else 8) <= m <= 48   # full layers: T < 8 run proj_small / xs; T 33..48: ot<40 / 48>

def _ot5_run(state, x: torch.Tensor, n: int, pdl: int = 1, fb=None) -> torch.Tensor:
    m = x.shape[0]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    if fb is None:
        e = x.new_empty((0,), dtype=torch.float32)
        fb = (e, e, e, e)
    state["ot5"]["ext"].ot_run(state["ot5"]["w"], x, out, m, _ot5_code(*_OT5_CONFIGS[(m + 7) // 8]), int(pdl), *fb,
                               int(fb[3].numel() > 0))
    return out

PR12L_CUDA_SRC = r"""
#define PR12_DC_TMAX 16
#define PR12_DC_SMAX 2
#define PR12_DC3 1
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace OKC_NS {
SM90_HELPERS
RS_WRAPPERS
// T 5..32 qkv: 12-bit compressed weights decoded in registers into register-sourced wgmma, escapes patched from a
// per-tile list; S K-split CTAs per cluster reduced through DSMEM.
template <int T, int S, int KPC, int NSL, int KBT, bool NRM>
__global__ void __launch_bounds__(224, 1)
pr12_kernel(const uint8_t* __restrict__ wq, const int2* __restrict__ esc, const __grid_constant__ CUtensorMap xmap,
            const __nv_bfloat16* xg, int xstr, __nv_bfloat16* __restrict__ out, int m, int N, float oscale, int pdlf,
            int ncta_il, const __nv_bfloat16* __restrict__ nw, float* __restrict__ ssq) {
  constexpr int W12 = 6144, XB = T * 128, CW = KPC * W12, CX = KPC * XB, SL = CW + CX;
  constexpr int KS3 = ((KBT + 2) / 3 + KPC - 1) / KPC * KPC;
  constexpr int KBS = S == 3 ? KS3 : KBT / S, NC = KBS / KPC;
  static_assert(T % 8 == 0 && T <= 64 && (T <= 32 || (S == 3 && PR12_DC3)) && S >= 1 && S <= 3 && NSL >= 2 && (CW % 1024) == 0 && (XB % 1024) == 0,
                "pr12 tiling");
  static_assert((S == 3 || KBT % S == 0) && KBS % KPC == 0 && (S != 3 || ((KBT - 2 * KS3) % KPC == 0 && KBT - 2 * KS3 >= NSL * KPC)),
                "pr12 K split");
  extern __shared__ uint8_t smo[];
  __shared__ __align__(8) uint64_t full[NSL], empty[NSL], rbar;
  __shared__ __align__(16) int2 esl[16];
  const uint32_t base = (su32(smo) + 1023u) & ~1023u;
  const uint32_t corr_s = base + NSL * SL, rcv = corr_s + 128 * T * 4;
  const uint32_t dc_s = rcv + (S > 1 ? 2 * (S - 1) * 32 * (T / 2) * 4 : 0);   // dense corrections [64][CS] f32
  float* cdn = reinterpret_cast<float*>(smo + (dc_s - su32(smo)));
  constexpr int CS = ((T / 8) & 1) ? T : T + 8;   // dense row stride: conflict-light float2 reads
  float* corr = reinterpret_cast<float*>(smo + (corr_s - su32(smo)));
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int tile = blockIdx.x / S, cr = S > 1 ? (int)(blockIdx.x % S) : 0;
  const int kb0 = cr * KBS, nc = (S == 3 && cr == 2) ? (KBT - 2 * KS3) / KPC : NC;
  auto owner_of = [](int w) { return S == 2 ? (w >> 1) : S == 3 ? (w < 2 ? 0 : w - 1) : 0; };
  auto owned_n = [](int r) { return S == 2 ? 2 : S == 3 ? (r == 0 ? 2 : 1) : 4; };
  if (tid == 128) {
#pragma unroll
    for (int i = 0; i < NSL; ++i) {
      mbar_init(su32(&full[i]), 1);
      mbar_init(su32(&empty[i]), 128);
    }
    mbar_init(su32(&rbar), 1);
    mbar_arrive_tx(su32(&rbar), owned_n(cr) * (S - 1) * 32 * (T / 2) * 4);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  constexpr int PRE = NC < NSL ? NC : NSL;
  const uint8_t* wsrc = ncta_il ? wq + (size_t)blockIdx.x * CW : wq + ((size_t)tile * KBT + kb0) * W12;
  const size_t cstep = ncta_il ? (size_t)ncta_il * CW : (size_t)CW;
  auto issue_w = [&](int c, uint64_t pol) {
    const int s = c % NSL;
    mbar_arrive_tx(su32(&full[s]), SL);
    bulk_g2s(base + s * SL, wsrc + (size_t)c * cstep, CW, su32(&full[s]), pol);
  };
  auto issue_x = [&](int c) {
    const int s = c % NSL;
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
                 :: "r"(base + s * SL + CW), "l"(&xmap), "r"(0), "r"(0), "r"(kb0 + c * KPC), "r"(su32(&full[s])) : "memory");
  };
  if (tid == 128) {
    const uint64_t pol = pol_first();
    if (pdlf & 1) {
      for (int c = 0; c < PRE; ++c) issue_w(c, pol);
    } else {
      asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
      for (int c = 0; c < PRE; ++c) { issue_w(c, pol); issue_x(c); }
    }
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\nbarrier.cluster.wait.aligned;" ::: "memory");
  if (warp == 4) {
    const uint64_t pol = pol_first();
    if (lane == 0) {
      if (pdlf & 1) {
        asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
        pdl_wait(pdlf);
        for (int c = 0; c < PRE; ++c) issue_x(c);
      }
#pragma unroll 1
      for (int c = PRE; c < NC; ++c) {
        if (c >= nc) break;
        const int s = c % NSL;
        mbar_wait(su32(&empty[s]), ((c / NSL) - 1) & 1);
        issue_w(c, pol);
        issue_x(c);
      }
    } else {
      pdl_wait(pdlf);
    }
    pdl_trigger(pdlf, 1);
    return;
  }
  if (warp >= 5) {   // two escape warps: warp 5 list rounds h 0-1, warp 6 h 2-3
    const int2* el = esc + (size_t)(tile * S + cr) * 144;
    if (warp == 5 && lane < 16) esl[lane] = __ldg(el + 128 + lane);
    if constexpr (PR12_DC3 && S > 1 && !(T <= PR12_DC_TMAX && S <= PR12_DC_SMAX)) {
#pragma unroll 4
      for (int i = (warp - 5) * 32 + lane; i < 16 * CS; i += 64) reinterpret_cast<float4*>(cdn)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
      const int2 e0 = __ldg(el + lane), e1 = __ldg(el + 32 + lane), e2 = __ldg(el + 64 + lane), e3 = __ldg(el + 96 + lane);
      pdl_wait(pdlf);
#pragma unroll 1
      for (int hh = 0; hh < 2; ++hh) {
        const int2 en = warp == 5 ? (hh ? e1 : e0) : (hh ? e3 : e2);
        if (((unsigned)en.x >> 16) != 0xFFFFu) {
          const int col = kb0 * 64 + (en.x & 0xFFFF);
          const float wv = __int_as_float(en.y);
          float xv[T];
#pragma unroll
          for (int tok = 0; tok < T; ++tok) {
            unsigned short xh = 0;
            if (tok < m) asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(xh) : "l"(xg + (size_t)tok * xstr + col));
            xv[tok] = __uint_as_float((uint32_t)xh << 16);
          }
#pragma unroll
          for (int tok = 0; tok < T; ++tok)
            corr[(64 * (warp - 5) + 32 * hh + lane) * T + tok] = fmaf(xv[tok], wv, -xv[tok] * 3.0517578125e-05f);
        }
      }
      asm volatile("bar.sync 3, 64;" ::: "memory");
      const unsigned FULL = 0xFFFFFFFFu, r63 = (unsigned)__shfl_sync(FULL, e1.x, 31) >> 16;
      const int nv = __popc(__ballot_sync(FULL, ((unsigned)e0.x >> 16) != 0xFFFFu)) + __popc(__ballot_sync(FULL, ((unsigned)e1.x >> 16) != 0xFFFFu))
                     + __popc(__ballot_sync(FULL, ((unsigned)e2.x >> 16) != 0xFFFFu)) + __popc(__ballot_sync(FULL, ((unsigned)e3.x >> 16) != 0xFFFFu));
      int J = 64;
      if (r63 != 0xFFFFu)
        J += __popc(__ballot_sync(FULL, ((unsigned)e2.x >> 16) == r63)) + __popc(__ballot_sync(FULL, ((unsigned)e3.x >> 16) == r63));
      const int js = warp == 5 ? 0 : J, je = warp == 5 ? (J < nv ? J : nv) : nv;
      const int tl = lane < T ? lane : 0, tl2 = lane + 32 < T ? lane + 32 : 0;   // T 33..64: lanes also own tokens 32..63
      float acc = 0.f, acc2 = 0.f;
      int prow = -1;
#pragma unroll 1
      for (int j0 = js & ~7; j0 < je; j0 += 8) {
        const int h = j0 >> 5;
        const int wd = h == 0 ? e0.x : h == 1 ? e1.x : h == 2 ? e2.x : e3.x;
        int rr[8];
        float v[8], v2[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          rr[u] = (int)((unsigned)__shfl_sync(FULL, wd, (j0 + u) & 31) >> 16);
          v[u] = corr[(j0 + u) * T + tl];
          v2[u] = T > 32 ? corr[(j0 + u) * T + tl2] : 0.f;
        }
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          if (j0 + u >= js && j0 + u < je) {
            if (rr[u] != prow) {
              if (prow >= 0 && lane < T) cdn[prow * CS + lane] = acc;
              if (T > 32 && prow >= 0 && lane + 32 < T) cdn[prow * CS + lane + 32] = acc2;
              acc = 0.f;
              acc2 = 0.f;
              prow = rr[u];
            }
            acc += v[u];
            acc2 += v2[u];
          }
        }
      }
      if (prow >= 0 && lane < T) cdn[prow * CS + lane] = acc;
      if (T > 32 && prow >= 0 && lane + 32 < T) cdn[prow * CS + lane + 32] = acc2;
      asm volatile("bar.sync 2, 192;" ::: "memory");
      return;
    }
    if constexpr (T <= PR12_DC_TMAX && S <= PR12_DC_SMAX) {
#pragma unroll 4
      for (int i = (warp - 5) * 32 + lane; i < 16 * CS; i += 64) reinterpret_cast<float4*>(cdn)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    pdl_wait(pdlf);
#pragma unroll 1
    for (int h = 2 * (warp - 5); h < 2 * (warp - 5) + 2; ++h) {
      const int2 en = __ldg(el + 32 * h + lane);
      const int er = (int)((unsigned)en.x >> 16), col = kb0 * 64 + (en.x & 0xFFFF);
      if (er != 0xFFFF) {
        const float wv = __int_as_float(en.y);
        float xv[T];
#pragma unroll
        for (int tok = 0; tok < T; ++tok) {
          unsigned short xb = 0;
          if (tok < m) asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(xb) : "l"(xg + (size_t)tok * xstr + col));
          xv[tok] = __uint_as_float((uint32_t)xb << 16);
        }
#pragma unroll
        for (int tok = 0; tok < T; ++tok) corr[(32 * h + lane) * T + tok] = fmaf(xv[tok], wv, -xv[tok] * 3.0517578125e-05f);
      }
    }
    if constexpr (T <= PR12_DC_TMAX && S <= PR12_DC_SMAX) {
      asm volatile("bar.sync 3, 64;" ::: "memory");
      const unsigned short* rowtab = reinterpret_cast<const unsigned short*>(&esl[0]);
      const unsigned rta = rowtab[lane], rtb = rowtab[lane + 32];
      int cnt = 0;
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const unsigned rt_l = hf ? rtb : rta;
        unsigned msk = __ballot_sync(0xFFFFFFFFu, (rt_l & 0xFFu) != 0u);
#pragma unroll 1
        while (msk) {
          const int i = __ffs(msk) - 1;
          msk &= msk - 1u;
          const unsigned rt = __shfl_sync(0xFFFFFFFFu, rt_l, i);
          if (((cnt++) & 1) != warp - 5) continue;
          const int e0 = (int)(rt >> 8), ne = (int)(rt & 0xFFu), r = i + 32 * hf;
          if (lane < T) {
            float sacc = corr[e0 * T + lane];
#pragma unroll 1
            for (int e = e0 + 1; e < e0 + ne; ++e) sacc += corr[e * T + lane];
            cdn[r * CS + lane] = sacc;
          }
        }
      }
    }
    asm volatile("bar.sync 2, 192;" ::: "memory");
    return;
  }
  float d[T / 2];
#pragma unroll
  for (int i = 0; i < T / 2; ++i) d[i] = 0.f;
  float pnf_w0 = 1.f, pnf_w1 = 1.f;
uint4 A0[KPC][4], A1[KPC][4];
#pragma unroll 1
  for (int c = 0; c < NC; c += 2) {
    if (c >= nc) break;
    {
      const int s = c % NSL;
      mbar_wait(su32(&full[s]), (c / NSL) & 1);
      const uint32_t slot = base + s * SL;
#pragma unroll
      for (int i = 0; i < KPC; ++i) {
        const uint32_t a = slot + i * W12 + tid * 16;
        const uint4 l0 = lds128(a), l1 = lds128(a + 2048), qq = lds128(a + 4096);
        A0[i][0] = dec12(l0.x, l0.y, qq.x);
        A0[i][1] = dec12(l0.z, l0.w, qq.y);
        A0[i][2] = dec12(l1.x, l1.y, qq.z);
        A0[i][3] = dec12(l1.z, l1.w, qq.w);
      }
      wg_fence();
#pragma unroll
      for (int i = 0; i < KPC; ++i) {
        const uint64_t db = mkdesc(slot + CW + i * XB);
#pragma unroll
        for (int k = 0; k < 4; ++k) wgmma_rs<T>(d, A0[i][k], db + 2 * k);
      }
      wg_commit();
    }
    wg_wait<1>();
    if (c >= 1) mbar_arrive(su32(&empty[(c - 1) % NSL]));
    #pragma unroll
      for (int i = 0; i < KPC; ++i)
#pragma unroll
        for (int k = 0; k < 4; ++k)
          asm volatile("" :: "r"(A1[i][k].x), "r"(A1[i][k].y), "r"(A1[i][k].z), "r"(A1[i][k].w));
    if (c + 1 >= nc) break;
    {
      const int s = (c + 1) % NSL;
      mbar_wait(su32(&full[s]), ((c + 1) / NSL) & 1);
      const uint32_t slot = base + s * SL;
#pragma unroll
      for (int i = 0; i < KPC; ++i) {
        const uint32_t a = slot + i * W12 + tid * 16;
        const uint4 l0 = lds128(a), l1 = lds128(a + 2048), qq = lds128(a + 4096);
        A1[i][0] = dec12(l0.x, l0.y, qq.x);
        A1[i][1] = dec12(l0.z, l0.w, qq.y);
        A1[i][2] = dec12(l1.x, l1.y, qq.z);
        A1[i][3] = dec12(l1.z, l1.w, qq.w);
      }
      wg_fence();
#pragma unroll
      for (int i = 0; i < KPC; ++i) {
        const uint64_t db = mkdesc(slot + CW + i * XB);
#pragma unroll
        for (int k = 0; k < 4; ++k) wgmma_rs<T>(d, A1[i][k], db + 2 * k);
      }
      wg_commit();
    }
    wg_wait<1>();
    if ((c + 1) >= 1) mbar_arrive(su32(&empty[((c + 1) - 1) % NSL]));
    #pragma unroll
      for (int i = 0; i < KPC; ++i)
#pragma unroll
        for (int k = 0; k < 4; ++k)
          asm volatile("" :: "r"(A0[i][k].x), "r"(A0[i][k].y), "r"(A0[i][k].z), "r"(A0[i][k].w));
  }
  wg_wait<0>();
  asm volatile("bar.sync 2, 192;" ::: "memory");
  if constexpr ((T <= PR12_DC_TMAX && S <= PR12_DC_SMAX) || (PR12_DC3 && S > 1)) {   // (1110 / 1150) dense
#pragma unroll
    for (int j = 0; j < T / 8; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float2 v = *reinterpret_cast<const float2*>(cdn + (16 * warp + (lane >> 2) + 8 * h) * CS + 8 * j + 2 * (lane & 3));
        d[4 * j + 2 * h] += v.x;
        d[4 * j + 2 * h + 1] += v.y;
      }
  } else {
    const unsigned short* rowtab = reinterpret_cast<const unsigned short*>(&esl[0]);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const unsigned rt = rowtab[16 * warp + (lane >> 2) + 8 * h];
      const int e0 = (int)(rt >> 8), ne = (int)(rt & 0xFFu);
#pragma unroll 1
      for (int e = e0; e < e0 + ne; ++e)
#pragma unroll
        for (int j = 0; j < T / 8; ++j)
#pragma unroll
          for (int qq = 0; qq < 2; ++qq) d[4 * j + 2 * h + qq] += corr[e * T + 8 * j + 2 * (lane & 3) + qq];
    }
  }
  const int o = owner_of(warp), j = S == 3 ? (o == 0 ? warp : 0) : (warp & 1);
  if (o != cr) {
    const int si = cr < o ? cr : cr - 1;
    const uint32_t off = (uint32_t)((j * (S - 1) + si) * 32 * (T / 2) * 4 + lane * 16);
    const uint32_t dst = mapa(rcv + off, (uint32_t)o), rb = mapa(su32(&rbar), (uint32_t)o);
#pragma unroll
    for (int i = 0; i < T / 2; i += 4) st_async_v4(dst + i * 128, d[i], d[i + 1], d[i + 2], d[i + 3], rb);
    pdl_trigger(pdlf, 0);
    return;
  }
  mbar_wait_cluster(su32(&rbar), 0);
#pragma unroll
  for (int si = 0; si < S - 1; ++si) {
    const float4* rv = reinterpret_cast<const float4*>(smo + (rcv - su32(smo))) + (j * (S - 1) + si) * 8 * (T / 2) + lane;
#pragma unroll
    for (int i = 0; i < T / 2; i += 4) {
      const float4 v = rv[(i / 4) * 32];
      d[i] += v.x; d[i + 1] += v.y; d[i + 2] += v.z; d[i + 3] += v.w;
    }
  }
  {   // paired bf16x2 stores: lanes l and l ^ 4 hold rows r, r ^ 1 of tokens t, t + 1
    const int g = (lane >> 2) & 1;
#pragma unroll
    for (int j = 0; j < T / 8; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float v0 = d[4 * j + 2 * h] * oscale, v1 = d[4 * j + 2 * h + 1] * oscale;
        const float rv = __shfl_xor_sync(0xFFFFFFFFu, g ? v0 : v1, 4);
        const int r = 16 * warp + ((lane >> 2) & ~1) + 8 * h, tok = 8 * j + 2 * (lane & 3) + g;
        const __nv_bfloat162 pr = g ? __floats2bfloat162_rn(rv, v1) : __floats2bfloat162_rn(v0, rv);
        if (tok < m) *reinterpret_cast<__nv_bfloat162*>(out + (size_t)tok * N + 64 * tile + r) = pr;
      }
  }
  pdl_trigger(pdlf, 0);
}
// pr12w: the pooler / unpooler variant (two MMA warpgroups); NRM = the pooler applies the pre-expert norm.
template <int T, int S, int KPC, int NSL, int KBT, bool NRM>
__global__ void __launch_bounds__(320, 1)
pr12w_kernel(const uint8_t* __restrict__ wq, const int2* __restrict__ esc, const __grid_constant__ CUtensorMap xmap,
             const __nv_bfloat16* xg, int xstr, __nv_bfloat16* __restrict__ out, int m, int N, float oscale, int pdlf,
             int ncta_il, const __nv_bfloat16* __restrict__ nw, float* __restrict__ ssq) {
  constexpr int W12 = 6144, XB = T * 128, CW = KPC * W12, CX = KPC * XB, SL = CW + CX, KH = KPC / 2;
  constexpr int KBS = KBT / S, NC = KBS / KPC;
  static_assert(T % 8 == 0 && T <= 64 && (S == 1 || S == 2) && NSL >= 2 && (CW % 1024) == 0 && (XB % 1024) == 0 &&
                KPC % 2 == 0 && KBT % S == 0 && KBS % KPC == 0, "pr12w tiling");
  extern __shared__ uint8_t smo[];
  __shared__ __align__(8) uint64_t full[NSL], empty[NSL], rbar, full2;
  __shared__ __align__(16) int2 esl[16];
  const uint32_t base = (su32(smo) + 1023u) & ~1023u;
  const uint32_t corr_s = base + NSL * SL, rcv = corr_s + 128 * T * 4;
  const uint32_t xch = rcv + (S > 1 ? 2 * (S - 1) * 32 * (T / 2) * 4 : 0);
  float* corr = reinterpret_cast<float*>(smo + (corr_s - su32(smo)));
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int tile = blockIdx.x / S, cr = S > 1 ? (int)(blockIdx.x % S) : 0;
  const int kb0 = cr * KBS, nc = NC;
  if (tid == 256) {
#pragma unroll
    for (int i = 0; i < NSL; ++i) { mbar_init(su32(&full[i]), 1); mbar_init(su32(&empty[i]), 256); }
    if constexpr (S > 1) {
      mbar_init(su32(&rbar), 1);
      mbar_arrive_tx(su32(&rbar), 2 * (S - 1) * 32 * (T / 2) * 4);
    }
    mbar_init(su32(&full2), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  constexpr int PRE = NC < NSL ? NC : NSL;
  const uint8_t* wsrc = ncta_il ? wq + (size_t)blockIdx.x * CW : wq + ((size_t)tile * KBT + kb0) * W12;
  const size_t cstep = ncta_il ? (size_t)ncta_il * CW : (size_t)CW;
  auto issue_w = [&](int c, uint64_t pol) {
    const int s = c % NSL;
    if (c == nc - 1) {
      mbar_arrive_tx(su32(&full[s]), SL - CW / 2);
      bulk_g2s(base + s * SL, wsrc + (size_t)c * cstep, CW / 2, su32(&full[s]), pol);
      return;
    }
    mbar_arrive_tx(su32(&full[s]), SL);
    bulk_g2s(base + s * SL, wsrc + (size_t)c * cstep, CW, su32(&full[s]), pol);
  };
  auto issue_w2 = [&](int c, uint64_t pol) {
    if (c == nc - 1) {
      const int s = c % NSL;
      mbar_arrive_tx(su32(&full2), CW / 2);
      bulk_g2s(base + s * SL + CW / 2, wsrc + (size_t)c * cstep + CW / 2, CW / 2, su32(&full2), pol);
    }
  };
  auto issue_x = [&](int c) {
    const int s = c % NSL;
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
                 :: "r"(base + s * SL + CW), "l"(&xmap), "r"(0), "r"(0), "r"(kb0 + c * KPC), "r"(su32(&full[s])) : "memory");
  };
  if (tid == 256) {
    const uint64_t pol = pol_first();
    if (pdlf & 1) {
      for (int c = 0; c < PRE; ++c) { issue_w(c, pol); issue_w2(c, pol); }
    } else {
      asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
      for (int c = 0; c < PRE; ++c) { issue_w(c, pol); issue_x(c); issue_w2(c, pol); }
    }
  }
  __syncthreads();
  if constexpr (S > 1) {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\nbarrier.cluster.wait.aligned;" ::: "memory");
  }
  if (warp == 8) {
    const uint64_t pol = pol_first();
    if (lane == 0) {
      if (pdlf & 1) {
        asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
        pdl_wait(pdlf);
        for (int c = 0; c < PRE; ++c) issue_x(c);
      }
#pragma unroll 1
      for (int c = PRE; c < NC; ++c) {
        const int s = c % NSL;
        mbar_wait(su32(&empty[s]), ((c / NSL) - 1) & 1);
        issue_w(c, pol);
        issue_x(c);
        issue_w2(c, pol);
      }
    } else {
      pdl_wait(pdlf);
    }
    pdl_trigger(pdlf, 1);
    return;
  }
  if (warp == 9) {
    const int2* el = esc + (size_t)(tile * S + cr) * 144;
    if (lane < 16) esl[lane] = __ldg(el + 128 + lane);
    pdl_wait(pdlf);
#pragma unroll 1
    for (int h = 0; h < 4; ++h) {
      const int2 en = __ldg(el + 32 * h + lane);
      const int er = (int)((unsigned)en.x >> 16), col = kb0 * 64 + (en.x & 0xFFFF);
      if (er != 0xFFFF) {
        const float wv = __int_as_float(en.y);
        float xv[T];
#pragma unroll
        for (int tok = 0; tok < T; ++tok) {
          unsigned short xb = 0;
          if (tok < m) asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(xb) : "l"(xg + (size_t)tok * xstr + col));
          xv[tok] = __uint_as_float((uint32_t)xb << 16);
        }
#pragma unroll
        for (int tok = 0; tok < T; ++tok) corr[(32 * h + lane) * T + tok] = fmaf(xv[tok], wv, -xv[tok] * 3.0517578125e-05f);
      }
    }
    asm volatile("bar.sync 2, 160;" ::: "memory");
    return;
  }
  const int wgi = warp >> 2, t = tid & 127, ko = wgi * KH;
  float pnf_w0 = 1.f, pnf_w1 = 1.f;
  if constexpr (NRM) {
    if (wgi == 0) {
      pnf_w0 = 1.f + __bfloat162float(nw[64 * tile + 16 * warp + (lane >> 2)]);
      pnf_w1 = 1.f + __bfloat162float(nw[64 * tile + 16 * warp + (lane >> 2) + 8]);
    }
  }
  float d[T / 2];
#pragma unroll
  for (int i = 0; i < T / 2; ++i) d[i] = 0.f;
  uint4 A0[KH][4], A1[KH][4];
  const int ncl = nc - 1;
#pragma unroll 1
  for (int c = 0; c < NC; c += 2) {
    if (c >= ncl) break;
    {
      const int s = c % NSL;
      mbar_wait(su32(&full[s]), (c / NSL) & 1);
      const uint32_t slot = base + s * SL;
#pragma unroll
      for (int ii = 0; ii < KH; ++ii) {
        const uint32_t a = slot + (ko + ii) * W12 + t * 16;
        const uint4 l0 = lds128(a), l1 = lds128(a + 2048), qq = lds128(a + 4096);
        A0[ii][0] = dec12(l0.x, l0.y, qq.x);
        A0[ii][1] = dec12(l0.z, l0.w, qq.y);
        A0[ii][2] = dec12(l1.x, l1.y, qq.z);
        A0[ii][3] = dec12(l1.z, l1.w, qq.w);
      }
      wg_fence();
#pragma unroll
      for (int ii = 0; ii < KH; ++ii) {
        const uint64_t db = mkdesc(slot + CW + (ko + ii) * XB);
#pragma unroll
        for (int k = 0; k < 4; ++k) wgmma_rs<T>(d, A0[ii][k], db + 2 * k);
      }
      wg_commit();
    }
    wg_wait<1>();
    if (c >= 1) mbar_arrive(su32(&empty[(c - 1) % NSL]));
#pragma unroll
    for (int ii = 0; ii < KH; ++ii)
#pragma unroll
      for (int k = 0; k < 4; ++k)
        asm volatile("" :: "r"(A1[ii][k].x), "r"(A1[ii][k].y), "r"(A1[ii][k].z), "r"(A1[ii][k].w));
    if (c + 1 >= ncl) break;
    {
      const int s = (c + 1) % NSL;
      mbar_wait(su32(&full[s]), ((c + 1) / NSL) & 1);
      const uint32_t slot = base + s * SL;
#pragma unroll
      for (int ii = 0; ii < KH; ++ii) {
        const uint32_t a = slot + (ko + ii) * W12 + t * 16;
        const uint4 l0 = lds128(a), l1 = lds128(a + 2048), qq = lds128(a + 4096);
        A1[ii][0] = dec12(l0.x, l0.y, qq.x);
        A1[ii][1] = dec12(l0.z, l0.w, qq.y);
        A1[ii][2] = dec12(l1.x, l1.y, qq.z);
        A1[ii][3] = dec12(l1.z, l1.w, qq.w);
      }
      wg_fence();
#pragma unroll
      for (int ii = 0; ii < KH; ++ii) {
        const uint64_t db = mkdesc(slot + CW + (ko + ii) * XB);
#pragma unroll
        for (int k = 0; k < 4; ++k) wgmma_rs<T>(d, A1[ii][k], db + 2 * k);
      }
      wg_commit();
    }
    wg_wait<1>();
    mbar_arrive(su32(&empty[c % NSL]));
#pragma unroll
    for (int ii = 0; ii < KH; ++ii)
#pragma unroll
      for (int k = 0; k < 4; ++k)
        asm volatile("" :: "r"(A0[ii][k].x), "r"(A0[ii][k].y), "r"(A0[ii][k].z), "r"(A0[ii][k].w));
  }
  wg_wait<0>();
  {
    const int c = ncl, s = c % NSL;
    const uint32_t slot = base + s * SL;
    mbar_wait(su32(&full[s]), (c / NSL) & 1);
    if (wgi == 1) mbar_wait(su32(&full2), 0);
#pragma unroll
    for (int ii = 0; ii < KH; ++ii) {
      const uint32_t a = slot + (ko + ii) * W12 + t * 16;
      const uint4 l0 = lds128(a), l1 = lds128(a + 2048), qq = lds128(a + 4096);
      A0[ii][0] = dec12(l0.x, l0.y, qq.x);
      A0[ii][1] = dec12(l0.z, l0.w, qq.y);
      A0[ii][2] = dec12(l1.x, l1.y, qq.z);
      A0[ii][3] = dec12(l1.z, l1.w, qq.w);
    }
    wg_fence();
#pragma unroll
    for (int ii = 0; ii < KH; ++ii) {
      const uint64_t db = mkdesc(slot + CW + (ko + ii) * XB);
#pragma unroll
      for (int k = 0; k < 4; ++k) wgmma_rs<T>(d, A0[ii][k], db + 2 * k);
    }
    wg_commit();
  }
  wg_wait<0>();
#pragma unroll
  for (int ii = 0; ii < KH; ++ii)
#pragma unroll
    for (int k = 0; k < 4; ++k)
      asm volatile("" :: "r"(A0[ii][k].x), "r"(A0[ii][k].y), "r"(A0[ii][k].z), "r"(A0[ii][k].w));
  if (wgi == 1) {
    float4* dst = reinterpret_cast<float4*>(smo + (xch - su32(smo))) + t;
#pragma unroll
    for (int i = 0; i < T / 2; i += 4) dst[(i / 4) * 128] = make_float4(d[i], d[i + 1], d[i + 2], d[i + 3]);
    asm volatile("bar.arrive 3, 256;" ::: "memory");
    pdl_trigger(pdlf, 0);
    return;
  }
  asm volatile("bar.sync 3, 256;" ::: "memory");
  {
    const float4* src = reinterpret_cast<const float4*>(smo + (xch - su32(smo))) + t;
#pragma unroll
    for (int i = 0; i < T / 2; i += 4) {
      const float4 v = src[(i / 4) * 128];
      d[i] += v.x; d[i + 1] += v.y; d[i + 2] += v.z; d[i + 3] += v.w;
    }
  }
  asm volatile("bar.sync 2, 160;" ::: "memory");
  {
    const unsigned short* rowtab = reinterpret_cast<const unsigned short*>(&esl[0]);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const unsigned rt = rowtab[16 * warp + (lane >> 2) + 8 * h];
      const int e0 = (int)(rt >> 8), ne = (int)(rt & 0xFFu);
#pragma unroll 1
      for (int e = e0; e < e0 + ne; ++e)
#pragma unroll
        for (int j = 0; j < T / 8; ++j)
#pragma unroll
          for (int qq = 0; qq < 2; ++qq) d[4 * j + 2 * h + qq] += corr[e * T + 8 * j + 2 * (lane & 3) + qq];
    }
  }
  if constexpr (S > 1) {
    const int o = warp >> 1, j = warp & 1;
    if (o != cr) {
      const uint32_t off = (uint32_t)(j * 32 * (T / 2) * 4 + lane * 16);
      const uint32_t dst = mapa(rcv + off, (uint32_t)o), rb = mapa(su32(&rbar), (uint32_t)o);
#pragma unroll
      for (int i = 0; i < T / 2; i += 4) st_async_v4(dst + i * 128, d[i], d[i + 1], d[i + 2], d[i + 3], rb);
      pdl_trigger(pdlf, 0);
      return;
    }
    mbar_wait_cluster(su32(&rbar), 0);
    {
      const float4* rv = reinterpret_cast<const float4*>(smo + (rcv - su32(smo))) + j * 8 * (T / 2) + lane;
#pragma unroll
      for (int i = 0; i < T / 2; i += 4) {
        const float4 v = rv[(i / 4) * 32];
        d[i] += v.x; d[i + 1] += v.y; d[i + 2] += v.z; d[i + 3] += v.w;
      }
    }
  }
  if constexpr (NRM) {
#pragma unroll
    for (int j = 0; j < T / 8; ++j)
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        const int tok = 8 * j + 2 * (lane & 3) + qq;
        float ssum = 0.f;
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int r = 16 * warp + (lane >> 2) + 8 * hh;
          const float yb = __bfloat162float(__float2bfloat16_rn(d[4 * j + 2 * hh + qq] * oscale));
          if (tok < m) out[(size_t)tok * N + 64 * tile + r] = __float2bfloat16_rn(yb * (hh ? pnf_w1 : pnf_w0));
          ssum = fmaf(yb, yb, ssum);
        }
        ssum += __shfl_xor_sync(0xffffffffu, ssum, 4);
        ssum += __shfl_xor_sync(0xffffffffu, ssum, 8);
        ssum += __shfl_xor_sync(0xffffffffu, ssum, 16);
        if ((lane >> 2) == 0 && tok < m) atomicAdd(ssq + tok, ssum);
      }
  } else {
    {   // paired bf16x2 stores: lanes l and l ^ 4 hold rows r, r ^ 1 of tokens t, t + 1
      const int g = (lane >> 2) & 1;
#pragma unroll
      for (int j = 0; j < T / 8; ++j)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const float v0 = d[4 * j + 2 * h] * oscale, v1 = d[4 * j + 2 * h + 1] * oscale;
          const float rv = __shfl_xor_sync(0xFFFFFFFFu, g ? v0 : v1, 4);
          const int r = 16 * warp + ((lane >> 2) & ~1) + 8 * h, tok = 8 * j + 2 * (lane & 3) + g;
          const __nv_bfloat162 pr = g ? __floats2bfloat162_rn(rv, v1) : __floats2bfloat162_rn(v0, rv);
          if (tok < m) *reinterpret_cast<__nv_bfloat162*>(out + (size_t)tok * N + 64 * tile + r) = pr;
        }
    }
  }
  pdl_trigger(pdlf, 0);
}
template <int T, int S, int KPC, int NSL, int KBT_, bool NRM>
void launch_pr12(const torch::Tensor& wq, const torch::Tensor& esc, const torch::Tensor& x, torch::Tensor& out, int m, int n,
                 double oscale, int pdl, int ncta_il, const torch::Tensor& nw, const torch::Tensor& ssq) {
  TORCH_CHECK(!NRM || (nw.numel() >= n && ssq.numel() >= m), "pr12: (PNF) norm weight / sum buffers");
  const int K = x.size(1), KBT = K / 64;
  TORCH_CHECK(K % 64 == 0 && KBT == KBT_ && m <= T && n % 64 == 0 && out.size(1) == n && x.stride(1) == 1, "pr12: shape");
  TORCH_CHECK(ncta_il == 0 || ncta_il >= n / 64 * S, "pr12: interleave window smaller than the grid");
  CUtensorMap xm;
  {
    cuuint64_t gdim[3] = {64, (cuuint64_t)m, (cuuint64_t)KBT};
    cuuint64_t gstr[2] = {(cuuint64_t)x.stride(0) * 2, 128};
    cuuint32_t box[3] = {64, (cuuint32_t)T, (cuuint32_t)KPC};
    cuuint32_t es[3] = {1, 1, 1};
    const CUresult r = get_encode()(&xm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, x.data_ptr(), gdim, gstr, box, es,
                                     CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                     CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "pr12: x tensor map failed: ", (int)r);
  }
  const bool w2 = S <= 2 && ((pdl >> 16) & 1);
  const int smem = 1024 + NSL * (KPC * 6144 + KPC * T * 128) + 128 * T * 4 + (S > 1 ? 2 * (S - 1) * 32 * (T / 2) * 4 : 0)
                   + (w2 ? 256 * T : 64 * (T + 8) * 4);   // pr12 dense corrections
  if constexpr (S <= 2) {
    TORCH_CHECK(w2, "pr12: S <= 2 runs the pr12w kernel");
    {
      auto kw = pr12w_kernel<T, S, KPC, NSL, KBT_, NRM>;
      static bool attrw = false;
      if (!attrw) {
        const cudaError_t e = cudaFuncSetAttribute(kw, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        TORCH_CHECK(e == cudaSuccess, "cudaFuncSetAttribute: ", cudaGetErrorString(e));
        attrw = true;
      }
      cudaLaunchConfig_t cfw = {};
      cfw.gridDim = dim3(n / 64 * S);
      cfw.blockDim = dim3(320);
      cfw.dynamicSmemBytes = smem;
      cfw.stream = at::cuda::getCurrentCUDAStream();
      cudaLaunchAttribute aw[2];
      int naw = 0;
      if (pdl & 1) {
        aw[naw].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        aw[naw].val.programmaticStreamSerializationAllowed = 1;
        ++naw;
      }
      if (S > 1) {
        aw[naw].id = cudaLaunchAttributeClusterDimension;
        aw[naw].val.clusterDim.x = S; aw[naw].val.clusterDim.y = 1; aw[naw].val.clusterDim.z = 1;
        ++naw;
      }
      cfw.attrs = aw;
      cfw.numAttrs = naw;
      const cudaError_t ew = cudaLaunchKernelEx(&cfw, kw, (const uint8_t*)wq.data_ptr(), reinterpret_cast<const int2*>(esc.data_ptr()),
                                                xm, reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), (int)x.stride(0),
                                                reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), m, n, (float)oscale, pdl,
                                                ncta_il, NRM ? reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr()) : (const __nv_bfloat16*)nullptr,
                                                NRM ? reinterpret_cast<float*>(ssq.data_ptr()) : (float*)nullptr);
      TORCH_CHECK(ew == cudaSuccess, "pr12w launch failed: ", cudaGetErrorString(ew));
    }
  } else {
  auto kern = pr12_kernel<T, S, KPC, NSL, KBT_, NRM>;
  static bool attr = false;
  if (!attr) {
    const cudaError_t e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    TORCH_CHECK(e == cudaSuccess, "cudaFuncSetAttribute: ", cudaGetErrorString(e));
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(n / 64 * S);
  cfg.blockDim = dim3(224);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[2];
  int na = 0;
  if (pdl & 1) {
    at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[na].val.programmaticStreamSerializationAllowed = 1;
    ++na;
  }
  if (S > 1) {
    at[na].id = cudaLaunchAttributeClusterDimension;
    at[na].val.clusterDim.x = S; at[na].val.clusterDim.y = 1; at[na].val.clusterDim.z = 1;
    ++na;
  }
  cfg.attrs = at;
  cfg.numAttrs = na;
  const cudaError_t err = cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)wq.data_ptr(), reinterpret_cast<const int2*>(esc.data_ptr()),
                                             xm, reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), (int)x.stride(0),
                                             reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), m, n, (float)oscale, pdl,
                                             ncta_il, NRM ? reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr()) : (const __nv_bfloat16*)nullptr,
                                             NRM ? reinterpret_cast<float*>(ssq.data_ptr()) : (float*)nullptr);
  TORCH_CHECK(err == cudaSuccess, "pr12 launch failed: ", cudaGetErrorString(err));
  }
}
void pr12_run(torch::Tensor wq, torch::Tensor esc, torch::Tensor x, torch::Tensor out, int64_t m, double oscale, int64_t cfg,
              int64_t pdl, int64_t ncta_il, torch::Tensor nw, torch::Tensor ssq) {
  const int n = out.size(1);
  switch (cfg) {
#define PR(CODE, T, S, KPC, NSL, KBT, NRM) case CODE: launch_pr12<T, S, KPC, NSL, KBT, NRM>(wq, esc, x, out, (int)m, n, oscale, (int)pdl, (int)ncta_il, nw, ssq); break;
    PR12_LIST
#undef PR
    default: TORCH_CHECK(false, "unknown pr12 config ", cfg);
  }
}
}
"""
PR12L_CPP_SRC = ("namespace OKC_NS { void pr12_run(torch::Tensor wq, torch::Tensor esc, torch::Tensor x, torch::Tensor out, "
              "int64_t m, double oscale, int64_t cfg, int64_t pdl, int64_t ncta_il, torch::Tensor nw, torch::Tensor ssq); }\nusing OKC_NS::pr12_run;")
_PR12L_CONFIGS = {"pooler": (2, 4, 4), "unpooler": (1, 4, 4), "qkv_gate": (3, 4, 4)}
_PR12L_KBT = {"pooler": 128, "unpooler": 64, "qkv_gate": 128}
_PR12L_NSL_T64 = {"qkv_gate": 2, "unpooler": 3}   # T 41..64: fewer pipeline slots so the T-wide x tiles fit in smem


def _pr12_cfg(layer, t):
    c = _PR12L_CONFIGS[layer]
    return c[:2] + (_PR12L_NSL_T64[layer],) if t > 40 and layer in _PR12L_NSL_T64 else c
_PR12L_EXT = None

def _pr12_code(t, s, kpc, nsl, kbt):
    return (((t * 10 + s) * 100 + kpc) * 100 + nsl) * 1000 + kbt

def _pr12_rs_wrappers(ns):
    out = ["template <int N> __device__ __forceinline__ void wgmma_rs(float* d, const uint4& a, uint64_t db);"]
    for n in ns:
        nr = n // 2
        regs = ",".join(f"%{i}" for i in range(nr))
        outs = ", ".join(f'"+f"(d[{i}])' for i in range(nr))
        out.append(
            f"template <> __device__ __forceinline__ void wgmma_rs<{n}>(float* d, const uint4& a, uint64_t db) {{\n"
            f'  asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, '
            f'{{%{nr}, %{nr + 1}, %{nr + 2}, %{nr + 3}}}, %{nr + 4}, 1, 1, 1, 0;\\n"\n'
            f"    : {outs}\n"
            f'    : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(db));\n'
            "}")
    return "\n".join(out)

def _pr12_ext():
    global _PR12L_EXT
    if _PR12L_EXT is None:
        inst = sorted({(8 * nt,) + c + (_PR12L_KBT[l_],) for l_, c in _PR12L_CONFIGS.items() if l_ != "pooler"
                       for nt in ((1, 2, 3, 4, 5) if l_ == "qkv_gate" else (2, 3, 4, 5))})
        inst += [(8 * nt,) + _pr12_cfg(l_, 8 * nt) + (_PR12L_KBT[l_],) for l_ in ("qkv_gate", "unpooler") for nt in (6, 7, 8)]
        lst = " ".join(f"PR({_pr12_code(*c) * 10},{c[0]},{c[1]},{c[2]},{c[3]},{c[4]},false)" for c in inst)
        lst += " " + " ".join(f"PR({_pr12_code(8 * nt, *_PR12L_CONFIGS['pooler'], _PR12L_KBT['pooler']) * 10 + 1},{8 * nt},"
                              f"{','.join(map(str, _PR12L_CONFIGS['pooler']))},{_PR12L_KBT['pooler']},true)" for nt in (2, 3, 4))
        src = _with_helpers(PR12L_CUDA_SRC, True).replace("RS_WRAPPERS", _pr12_rs_wrappers(sorted({c[0] for c in inst}))).replace("PR12_LIST", lst)
        name = "okc_dl_1200r_" + hashlib.md5(src.encode()).hexdigest()[:8]
        _PR12L_EXT = load_inline(
            name=name,
            cpp_sources=PR12L_CPP_SRC.replace("OKC_NS", name),
            cuda_sources=src.replace("OKC_NS", name),
            functions=["pr12_run"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"],
            verbose=False,
        )
    return _PR12L_EXT

def _pr12_pack(w: torch.Tensor, S: int):
    n, k = w.shape
    C, KB = n // 64, k // 64
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    sgn, ex, man = bits >> 15, (bits >> 7) & 0xFF, bits & 0x7F
    hist = torch.bincount(ex.flatten(), minlength=256).cpu()
    best = None
    for p in range(-15, 112):
        lo, hi = 112 - p, 127 - p
        if lo < 1 or hi > 254:
            continue
        inside = int(hist[lo:hi + 1].sum())
        if best is None or inside > best[0]:
            best = (inside, p)
    p = best[1]
    e2 = ex + p
    ok = (ex > 0) & (ex < 255) & (e2 >= 112) & (e2 <= 127)
    low = torch.where(ok, ((e2 & 1) << 7) | man, torch.zeros_like(man))
    nib = torch.where(ok, (sgn << 3) | ((e2 >> 1) - 56), torch.zeros_like(man))
    dev = w.device
    cI = torch.arange(C, device=dev).view(C, 1, 1, 1, 1)
    kbI = torch.arange(KB, device=dev).view(1, KB, 1, 1, 1)
    tI = torch.arange(128, device=dev).view(1, 1, 128, 1, 1)
    iI = torch.arange(4, device=dev).view(1, 1, 1, 4, 1)
    vI = torch.arange(8, device=dev).view(1, 1, 1, 1, 8)
    rows = 64 * cI + 16 * (tI >> 5) + ((tI & 31) >> 2) + 8 * ((vI >> 1) & 1)
    cols = 64 * kbI + 16 * iI + 2 * (tI & 3) + (vI & 1) + 8 * (vI >> 2)
    flat = (rows * k + cols).reshape(-1)
    lb = low.reshape(-1)[flat].view(C, KB, 128, 4, 8).to(torch.uint8)
    nb = nib.reshape(-1)[flat].view(C, KB, 128, 4, 8).to(torch.int64)
    q = torch.zeros((C, KB, 128, 4), dtype=torch.int64, device=dev)
    for i in range(4):
        a, b = nb[..., i], nb[..., 4 + i]
        q |= (a & 7) << (8 * i)
        q |= ((a >> 3) & 1) << (8 * i + 7)
        q |= (b & 7) << (8 * i + 4)
        q |= ((b >> 3) & 1) << ((8 * i + 11) % 32)
    q = torch.where(q >= 2 ** 31, q - 2 ** 32, q).to(torch.int32).contiguous()
    codes = torch.stack((lb[:, :, :, 0:2, :].reshape(C, KB, 128, 16), lb[:, :, :, 2:4, :].reshape(C, KB, 128, 16),
                         q.view(torch.uint8).reshape(C, KB, 128, 16)), dim=2).contiguous().reshape(-1)
    KS = k // S
    starts = torch.arange(S, device=dev) * ((((KB + 2) // 3 + 3) // 4 * 4 * 64) if S == 3 else KS)
    esc = (~ok).nonzero()
    rho, kap = esc[:, 0], esc[:, 1]
    tl = rho // 64
    sl = (torch.searchsorted(starts, kap, right=True) - 1) if S == 3 else kap // KS
    grp = tl * S + sl
    cnt = torch.bincount(grp, minlength=C * S)
    if esc.shape[0] and int(cnt.max()) > 126:
        return None
    wv = w[rho, kap].float()
    sv = wv * 2.0 ** p
    back = sv * 2.0 ** -p
    if not bool(((back.view(torch.int32) == wv.view(torch.int32)) | (torch.isnan(wv) & torch.isnan(back))).all()):
        return None   # escape not exactly invertible in fp32 (over/underflow): fall back like proj_encode12
    kin = kap - starts[sl]
    order = torch.argsort(grp * (1 << 30) + (rho % 64) * (1 << 20) + kin)
    rho, kap, grp, kin = rho[order], kap[order], grp[order], kin[order]
    rank = torch.arange(grp.numel(), device=dev) - torch.searchsorted(grp, grp)
    el = torch.zeros((C * S, 144, 2), dtype=torch.int64, device=dev)
    el[:, :128, 0] = 0xFFFF << 16
    el[grp, rank, 0] = ((rho % 64) << 16) | kin
    el[grp, rank, 1] = sv[order].view(torch.int32).to(torch.int64)
    key = grp * 64 + rho % 64
    rcnt = torch.bincount(key, minlength=C * S * 64).view(C * S, 64)
    first = torch.cumsum(rcnt, 1) - rcnt
    tab = ((first << 8) | rcnt).to(torch.int64).view(C * S, 16, 4)
    words = (tab[..., 0] | (tab[..., 1] << 16)), (tab[..., 2] | (tab[..., 3] << 16))
    el[:, 128:, 0] = words[0]
    el[:, 128:, 1] = words[1]
    el = torch.where(el >= 2 ** 31, el - 2 ** 32, el).to(torch.int32).contiguous()
    return codes, p, el

def _pr12_interleave(codes, n, k, S, kpc):
    C, KB = n // 64, k // 64
    ks = ((KB + 2) // 3 + kpc - 1) // kpc * kpc if S == 3 else KB // S
    nc = ks // kpc
    cd = codes.view(C, KB, 6144)
    if S * ks != KB:
        cd = torch.cat((cd, torch.zeros((C, S * ks - KB, 6144), dtype=cd.dtype, device=cd.device)), dim=1)
    return cd.view(C, S, nc, kpc * 6144).permute(2, 0, 1, 3).contiguous().view(-1), C * S

def _pr12_prepare(weights):
    out = {}
    for layer, c in _PR12L_CONFIGS.items():
        pk = _pr12_pack(weights[layer], c[0])
        if pk is not None:
            ncta = 0
            n0, k0 = weights[layer].shape
            cil, ncta = _pr12_interleave(pk[0], n0, k0, c[0], c[1])
            pk = (cil,) + tuple(pk[1:])
            out[layer] = pk + (c[0], ncta)
    return out

def _pr12_use(state, layer, m):
    return (5 if layer == "qkv_gate" else 9) <= m <= (32 if layer == "pooler" else 64) and layer in state["pr12"]

def _pr12_run(state, layer: str, x: torch.Tensor, n: int, pdl: int = 1, nrm=None) -> torch.Tensor:
    m = x.shape[0]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    codes, p, el, S0, ncta = state["pr12"][layer]
    c = _pr12_cfg(layer, m)
    code = _pr12_code(8 * ((m + 7) // 8), *c, x.shape[1] // 64) * 10
    if layer != "qkv_gate":
        pdl = int(pdl) | (1 << 16)   # pooler / unpooler: the pr12w kernel
    if nrm is not None:
        assert layer == "pooler"
        _pr12_ext().pr12_run(codes, el, x, out, m, 2.0 ** -p, code + 1, int(pdl), ncta, nrm[0], nrm[1])
        return out
    _pr12_ext().pr12_run(codes, el, x, out, m, 2.0 ** -p, code, int(pdl), ncta, state["pss"][:0], state["pss"][:0])
    return out

PM_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace OKC_NS {
SM90_HELPERS
RS_WRAPPERS
__device__ __forceinline__ bool mbar_test(uint32_t b, int ph) {
  uint32_t ok;
  asm volatile("{\n.reg .pred P1;\nmbarrier.test_wait.parity.shared::cta.b64 P1, [%1], %2;\nselp.u32 %0, 1, 0, P1;\n}"
               : "=r"(ok) : "r"(b), "r"(ph) : "memory");
  return ok != 0;
}
__device__ __forceinline__ uint32_t pm_pack_bf2(float a, float b) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ void pm_stsm_x4_trans(uint32_t addr, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
               :: "r"(addr), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}
__device__ __forceinline__ void pm_patch(uint4 (&A)[4], uint32_t e) {
  const uint32_t idx = (e >> 17) & 15u, sh = ((e >> 16) & 1u) * 16u;
  const uint32_t keep = ~(0xFFFFu << sh), nv = (e & 0xFFFFu) << sh;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    A[r].x = idx == (uint32_t)(4 * r + 0) ? ((A[r].x & keep) | nv) : A[r].x;
    A[r].y = idx == (uint32_t)(4 * r + 1) ? ((A[r].y & keep) | nv) : A[r].y;
    A[r].z = idx == (uint32_t)(4 * r + 2) ? ((A[r].z & keep) | nv) : A[r].z;
    A[r].w = idx == (uint32_t)(4 * r + 3) ? ((A[r].w & keep) | nv) : A[r].w;
  }
}
#define PM_EMAX 4
// Unpooler at T 65..128: 12-bit weights on 2-CTA clusters, escapes from a per-CTA table (pack_pm_ept).
template <int NWS, int NXS, int KH>
__global__ void __launch_bounds__(288, 1)
pm_kernel(const uint8_t* __restrict__ wq, const uint32_t* __restrict__ esc, const __grid_constant__ CUtensorMap xmap,
          __nv_bfloat16* __restrict__ out, int m, int N, float oscale, int pdlf, int ncta_il, int kpc_il) {
  constexpr int T = 128, W12 = 6144, WS = 8 * W12, XB = T * 128, NG = KH / 4;
  static_assert(KH % 4 == 0 && NWS >= 2 && NXS >= 4 && NG >= NWS && KH >= NXS && PM_EMAX == 4 && 64 * T * 4 <= WS, "pm tiling");
  extern __shared__ uint8_t smo[];
  __shared__ __align__(8) uint64_t wfull[NWS], wempty[NWS], xfull[NXS], xempty[NXS], rbar, rfree, ebar;
  __shared__ __align__(16) uint32_t escb[192];
  const uint32_t base = (su32(smo) + 1023u) & ~1023u;
  const uint32_t xs0 = base + NWS * WS, rcv_s = base, stg_s = base + WS;
  constexpr int GL0 = ((NG - 1) / NWS) * NWS;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  uint32_t cr = 0;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(cr));
  const int pair = blockIdx.x >> 1, kbase = (int)cr * KH;
  auto issue_w = [&](int g, uint64_t pol) {
    const int s = g % NWS;
    const uint32_t fb = su32(&wfull[s]), dst = base + s * WS;
    const int kb = kbase + 4 * g;
    mbar_arrive_tx(fb, WS);
    if (ncta_il != 0 && kpc_il == 4) {
      bulk_g2s(dst, wq + ((size_t)(kb >> 2) * ncta_il + 2 * pair) * (size_t)(4 * W12), WS, fb, pol);
    } else if (ncta_il != 0) {
      const size_t cb = (size_t)kpc_il * W12, off = (size_t)(kb % kpc_il) * W12;
      bulk_g2s(dst, wq + ((size_t)(kb / kpc_il) * ncta_il + 2 * pair) * cb + off, 4 * W12, fb, pol);
      bulk_g2s(dst + 4 * W12, wq + ((size_t)(kb / kpc_il) * ncta_il + 2 * pair + 1) * cb + off, 4 * W12, fb, pol);
    } else {
      bulk_g2s(dst, wq + ((size_t)(2 * pair) * (2 * KH) + kb) * W12, 4 * W12, fb, pol);
      bulk_g2s(dst + 4 * W12, wq + ((size_t)(2 * pair + 1) * (2 * KH) + kb) * W12, 4 * W12, fb, pol);
    }
  };
  auto issue_x = [&](int c) {
    const int s = c % NXS;
    const uint32_t fb = su32(&xfull[s]);
    mbar_arrive_tx(fb, m * 128);
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
                 :: "r"(xs0 + s * XB), "l"(&xmap), "r"(0), "r"(0), "r"(kbase + c), "r"(fb) : "memory");
  };
  if (tid == 256) {
#pragma unroll
    for (int i = 0; i < NWS; ++i) { mbar_init(su32(&wfull[i]), 1); mbar_init(su32(&wempty[i]), 8); }
#pragma unroll
    for (int i = 0; i < NXS; ++i) { mbar_init(su32(&xfull[i]), 1); mbar_init(su32(&xempty[i]), 8); }
    mbar_init(su32(&rbar), 1);
    mbar_init(su32(&rfree), 1);
    mbar_init(su32(&ebar), 1);
    mbar_arrive_tx(su32(&rbar), 64 * T * 4);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    const uint64_t pol = pol_first();
    issue_w(0, pol);
    mbar_arrive_tx(su32(&ebar), 192 * 4);
    bulk_g2s(su32(escb), esc + (size_t)blockIdx.x * 192, 192 * 4, su32(&ebar), pol);
    if (!(pdlf & 1)) {
      asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
#pragma unroll 1
      for (int c = 0; c < 4; ++c) issue_x(c);
    }
#pragma unroll 1
    for (int g = 1; g < NWS; ++g) issue_w(g, pol);
    if (!(pdlf & 1)) {
#pragma unroll 1
      for (int c = 4; c < NXS; ++c) issue_x(c);
    }
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (warp == 8) {
    if (lane == 0) {
      const uint64_t pol = pol_first();
      if (pdlf & 1) {
        pdl_wait(pdlf);
        asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
#pragma unroll 1
        for (int c = 0; c < NXS; ++c) issue_x(c);
      }
      int gw = NWS, cx = NXS;
#pragma unroll 1
      while (gw < NG || cx < KH) {
        if (gw < NG && mbar_test(su32(&wempty[gw % NWS]), ((gw / NWS) - 1) & 1)) { issue_w(gw, pol); ++gw; }
        if (cx < KH && mbar_test(su32(&xempty[cx % NXS]), ((cx / NXS) - 1) & 1)) { issue_x(cx); ++cx; }
      }
      mbar_wait(su32(&wempty[0]), (GL0 / NWS) & 1);
      asm volatile("barrier.cluster.wait.acquire;" ::: "memory");
      asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(mapa(su32(&rfree), cr ^ 1u)) : "memory");
    } else {
      pdl_wait(pdlf);
    }
    pdl_trigger(pdlf, 1);
    return;
  }
  const int wg = warp >> 2, t = tid & 127;
  uint32_t e0 = 0xFFFFFFFFu, e1 = 0xFFFFFFFFu, e2 = 0xFFFFFFFFu, e3 = 0xFFFFFFFFu;
  float d[T / 2];
#pragma unroll
  for (int i = 0; i < T / 2; ++i) d[i] = 0.f;
  uint4 A0[4], A1[4];
  if (m < T) {
    const int pad = (T - m) * 8;
    for (int i = tid; i < NXS * pad; i += 256) {
      const int s = i / pad, r = i % pad;
      asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};" :: "r"(xs0 + s * XB + m * 128 + r * 16), "r"(0) : "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("bar.sync 1, 256;" ::: "memory");
  }
  mbar_wait(su32(&ebar), 0);
  {
    const int st0 = (int)((escb[tid >> 2] >> (8 * (tid & 3))) & 0xFFu);
    if (st0 != 0xFF) {
      auto ent = [&](int i) { return (i < 64 && escb[64 + 2 * i] == (uint32_t)tid) ? escb[64 + 2 * i + 1] : 0xFFFFFFFFu; };
      e0 = ent(st0); e1 = ent(st0 + 1); e2 = ent(st0 + 2); e3 = ent(st0 + 3);
      if (e0 == 0xFFFFFFFFu || e1 == 0xFFFFFFFFu) e1 = 0xFFFFFFFFu;
      if (e1 == 0xFFFFFFFFu || e2 == 0xFFFFFFFFu) e2 = 0xFFFFFFFFu;
      if (e2 == 0xFFFFFFFFu || e3 == 0xFFFFFFFFu) e3 = 0xFFFFFFFFu;
    }
  }
  static_assert(NXS == 4 * NWS && NG % NWS == 0, "pm6: one turn of the x ring per NWS W stages");
  const uint64_t xd0 = mkdesc(xs0);
#pragma unroll 1
  for (int g2 = 0; g2 < NG; g2 += NWS) {
#pragma unroll
    for (int ws = 0; ws < NWS; ++ws) {
      const int g = g2 + ws;
      mbar_wait(su32(&wfull[ws]), (g / NWS) & 1);
      const uint32_t wa = base + ws * WS + wg * (4 * W12) + t * 16;
      uint4 R[4][3];
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        R[kk][0] = lds128(wa + kk * W12);
        R[kk][1] = lds128(wa + kk * W12 + 2048);
        R[kk][2] = lds128(wa + kk * W12 + 4096);
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(su32(&wempty[ws]));
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const int xsi = 4 * ws + kk, kb = 4 * g + kk;
        uint4 (&A)[4] = (kk & 1) ? A1 : A0;
        const uint4 (&P)[4] = (kk & 1) ? A0 : A1;
        A[0] = dec12(R[kk][0].x, R[kk][0].y, R[kk][2].x);
        A[1] = dec12(R[kk][0].z, R[kk][0].w, R[kk][2].y);
        A[2] = dec12(R[kk][1].x, R[kk][1].y, R[kk][2].z);
        A[3] = dec12(R[kk][1].z, R[kk][1].w, R[kk][2].w);
        if (__builtin_expect((e0 >> 21) == (uint32_t)kb, 0)) {
          pm_patch(A, e0);
          e0 = e1; e1 = e2; e2 = e3; e3 = 0xFFFFFFFFu;
          if ((e0 >> 21) == (uint32_t)kb) {
            pm_patch(A, e0);
            e0 = e1; e1 = e2; e2 = 0xFFFFFFFFu;
          }
        }
        mbar_wait(su32(&xfull[xsi]), (g / NWS) & 1);
        wg_fence();
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          wgmma_rs<T>(d, A[k], xd0 + (uint64_t)((xsi * XB) >> 4) + 2 * k);
        }
        wg_commit();
        wg_wait<1>();
#pragma unroll
        for (int k = 0; k < 4; ++k) asm volatile("" :: "r"(P[k].x), "r"(P[k].y), "r"(P[k].z), "r"(P[k].w));
        if (kb >= 1) {
          __syncwarp();
          if (lane == 0) mbar_arrive(su32(&xempty[(xsi + NXS - 1) % NXS]));
        }
      }
    }
  }
  wg_wait<0>();
  if (wg != (int)cr) {
    asm volatile("bar.arrive 1, 256;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    mbar_wait_cluster(su32(&rfree), 0);
    const uint32_t peer = cr ^ 1u;
    const uint32_t rb = mapa(su32(&rbar), peer);
#pragma unroll
    for (int i = 0; i < T / 8; ++i)
      st_async_v4(mapa(rcv_s + (uint32_t)(i * 128 + t) * 16u, peer), d[4 * i], d[4 * i + 1], d[4 * i + 2], d[4 * i + 3], rb);
    pdl_trigger(pdlf, 0);
    return;
  }
  asm volatile("bar.sync 1, 256;" ::: "memory");
  mbar_wait_cluster(su32(&rbar), 0);
  {
    const float4* rv = reinterpret_cast<const float4*>(smo + (rcv_s - su32(smo))) + t;
#pragma unroll
    for (int i = 0; i < T / 8; ++i) {
      const float4 v = rv[i * 128];
      d[4 * i] += v.x; d[4 * i + 1] += v.y; d[4 * i + 2] += v.z; d[4 * i + 3] += v.w;
    }
  }
  {
    const int q4 = warp & 3, mi = lane >> 3, jr = lane & 7;
#pragma unroll
    for (int nb = 0; nb < T / 8; nb += 2) {
      const int tokm = (nb + (mi >> 1)) * 8 + jr, c = 2 * q4 + (mi & 1);
      const uint32_t addr = stg_s + tokm * 128 + (((c ^ tokm) & 7) << 4);
      pm_stsm_x4_trans(addr, pm_pack_bf2(d[4 * nb] * oscale, d[4 * nb + 1] * oscale),
                       pm_pack_bf2(d[4 * nb + 2] * oscale, d[4 * nb + 3] * oscale),
                       pm_pack_bf2(d[4 * nb + 4] * oscale, d[4 * nb + 5] * oscale),
                       pm_pack_bf2(d[4 * nb + 6] * oscale, d[4 * nb + 7] * oscale));
    }
  }
  asm volatile("bar.sync 2, 128;" ::: "memory");
  {
    const int tile = 2 * pair + (int)cr;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int f = t + 128 * u, tokm = f >> 3, c = f & 7;
      if (tokm < m) {
        const uint4 v = lds128(stg_s + tokm * 128 + (((c ^ tokm) & 7) << 4));
        *reinterpret_cast<uint4*>(out + (size_t)tokm * N + 64 * tile + 8 * c) = v;
      }
    }
  }
  pdl_trigger(pdlf, 0);
}
template <int NWS, int NXS, int KH>
void launch_pm(const torch::Tensor& wq, const torch::Tensor& ept, const torch::Tensor& x, torch::Tensor& out, int m, int n,
               double oscale, int pdl, int ncta_il, int kpc_il) {
  const int K = x.size(1), KBT = K / 64;
  TORCH_CHECK(K % 64 == 0 && KBT == 2 * KH && m >= 1 && m <= 128 && n % 128 == 0 && out.size(1) == n && x.stride(1) == 1,
              "pm: shape");
  TORCH_CHECK(ncta_il == 0 || (ncta_il >= n / 64 && kpc_il % 4 == 0 && KH % kpc_il == 0), "pm: interleave");
  TORCH_CHECK(ept.dtype() == torch::kInt32 && ept.numel() >= (int64_t)(n / 64) * 192, "pm: escape block");
  CUtensorMap xm;
  {
    cuuint64_t gdim[3] = {64, (cuuint64_t)m, (cuuint64_t)KBT};
    cuuint64_t gstr[2] = {(cuuint64_t)x.stride(0) * 2, 128};
    cuuint32_t box[3] = {64, (cuuint32_t)m, 1};
    cuuint32_t es[3] = {1, 1, 1};
    const CUresult r = get_encode()(&xm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, x.data_ptr(), gdim, gstr, box, es,
                                     CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                     CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "pm: x tensor map failed: ", (int)r);
  }
  const int smem = 1024 + NWS * 8 * 6144 + NXS * 128 * 128;
  auto kern = pm_kernel<NWS, NXS, KH>;
  static bool attr = false;
  if (!attr) {
    const cudaError_t e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    TORCH_CHECK(e == cudaSuccess, "cudaFuncSetAttribute: ", cudaGetErrorString(e));
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(n / 64);
  cfg.blockDim = dim3(288);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[2];
  int na = 0;
  at[na].id = cudaLaunchAttributeClusterDimension;
  at[na].val.clusterDim.x = 2; at[na].val.clusterDim.y = 1; at[na].val.clusterDim.z = 1;
  ++na;
  if (pdl & 1) {
    at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[na].val.programmaticStreamSerializationAllowed = 1;
    ++na;
  }
  cfg.attrs = at;
  cfg.numAttrs = na;
  const cudaError_t err = cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)wq.data_ptr(), (const uint32_t*)ept.data_ptr(),
                                             xm, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), m, n, (float)oscale, pdl,
                                             ncta_il, kpc_il);
  TORCH_CHECK(err == cudaSuccess, "pm launch failed: ", cudaGetErrorString(err));
}
void pm_run(torch::Tensor wq, torch::Tensor ept, torch::Tensor x, torch::Tensor out, int64_t m, double oscale, int64_t pdl,
            int64_t ncta_il, int64_t kpc_il, int64_t cfg) {
  const int n = out.size(1), kbt = x.size(1) / 64;
  TORCH_CHECK(kbt == 64, "pm: unsupported K ", x.size(1));
  switch (cfg) {
    case 28: launch_pm<2, 8, 32>(wq, ept, x, out, (int)m, n, oscale, (int)pdl, (int)ncta_il, (int)kpc_il); break;
    default: TORCH_CHECK(false, "pm: unbuilt cfg ", cfg);
  }
}
}
"""
PM_CPP_SRC = ("namespace OKC_NS { void pm_run(torch::Tensor wq, torch::Tensor ept, torch::Tensor x, torch::Tensor out, "
              "int64_t m, double oscale, int64_t pdl, int64_t ncta_il, int64_t kpc_il, int64_t cfg); }\nusing OKC_NS::pm_run;")
PM_EMAX = 4
_PM_EXT = None

def _pm_ext():
    global _PM_EXT
    if _PM_EXT is None:
        src = _with_helpers(PM_CUDA_SRC, True).replace("RS_WRAPPERS", _pr12_rs_wrappers([128]))
        name = "okc_dl_1200pm_" + hashlib.md5(src.encode()).hexdigest()[:8]
        _PM_EXT = load_inline(
            name=name,
            cpp_sources=PM_CPP_SRC.replace("OKC_NS", name),
            cuda_sources=src.replace("OKC_NS", name),
            functions=["pm_run"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"],
            verbose=False,
        )
    return _PM_EXT

def pack_pm_ept(w: torch.Tensor, p: int, emax: int = PM_EMAX):
    n, k = w.shape
    kh = k // 2
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    ex = (bits >> 7) & 0xFF
    e2 = ex + p
    ok = (ex > 0) & (ex < 255) & (e2 >= 112) & (e2 <= 127)
    ncta = n // 64
    blk = torch.zeros((ncta, 192), dtype=torch.int64, device=w.device)
    blk[:, :64] = 0xFFFFFFFF
    blk[:, 64::2] = 0xFFFFFFFF
    blk[:, 65::2] = 0xFFFFFFFF
    esc = (~ok).nonzero()
    if esc.shape[0]:
        rho, kap = esc[:, 0], esc[:, 1]
        val = w[rho, kap].float() * 2.0 ** p
        vb = val.view(torch.int32)
        if bool(((vb & 0xFFFF) != 0).any()) or not torch.equal(val.to(torch.bfloat16).float().view(torch.int32), vb):
            return None
        tile, r = rho // 64, rho % 64
        cr, kin = kap // kh, kap % kh
        kb, c = kin // 64, kin % 64
        thr = 128 * (tile % 2) + 32 * (r // 16) + 4 * (r % 8) + (c % 8) // 2
        idx = 4 * (c // 16) + 2 * ((c % 16) // 8) + (r % 16) // 8
        cta = 2 * (tile // 2) + cr
        key = cta * 256 + thr
        order = torch.argsort(key * 64 + kb)
        key, kb, idx, half, hb = key[order], kb[order], idx[order], (c % 2)[order], ((vb.long() >> 16) & 0xFFFF)[order]
        cta = key // 256
        thr = key % 256
        rank = torch.arange(key.numel(), device=w.device) - torch.searchsorted(key, key)
        crank = torch.arange(key.numel(), device=w.device) - torch.searchsorted(cta, cta)
        if int(rank.max()) >= emax or int(crank.max()) >= 64:
            return None
        if key.numel() > 2 and bool(((key[2:] == key[:-2]) & (kb[2:] == kb[:-2])).any()):
            return None
        blk[cta, 64 + 2 * crank] = thr
        blk[cta, 65 + 2 * crank] = (kb << 21) | (idx << 17) | (half << 16) | hb
        first = rank == 0
        st = torch.full((ncta, 256), 0xFF, dtype=torch.int64, device=w.device)
        st[cta[first], thr[first]] = crank[first]
        sb = st.view(ncta, 64, 4)
        blk[:, :64] = sb[..., 0] | (sb[..., 1] << 8) | (sb[..., 2] << 16) | (sb[..., 3] << 24)
    return torch.where(blk >= 2 ** 31, blk - 2 ** 32, blk).to(torch.int32).contiguous()

def _pm_prepare(state, weights):
    pk = state.get("pr12", {}).get("unpooler")
    if pk is None:
        return None
    codes, p, el, S0, ncta = pk
    n0, k0 = weights["unpooler"].shape
    kpc = _PR12L_CONFIGS["unpooler"][1]
    if S0 != 1 or n0 % 128 != 0 or k0 != 4096 or (ncta and kpc % 4 != 0):
        return None
    ept = pack_pm_ept(weights["unpooler"], p)
    if ept is None:
        return None
    return {"ept": ept, "il": (kpc, ncta) if ncta else None}

def _pm_use(state, m: int) -> bool:
    return 65 <= m <= 128 and state["pm"] is not None

def _pm_run2(state, x: torch.Tensor, n: int) -> torch.Tensor:
    m = x.shape[0]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    codes, p = state["pr12"]["unpooler"][:2]
    il = state["pm"]["il"]
    for a, b in ((0, 128), (128, m)):
        _pm_ext().pm_run(codes, state["pm"]["ept"], x[a:b], out[a:b], b - a, 2.0 ** -p, 5 if a == 0 else 1,
                         il[1] if il is not None else 0, il[0] if il is not None else 0, 28)
    return out

def _pm_run(state, x: torch.Tensor, n: int, pdl: int = 1) -> torch.Tensor:
    m = x.shape[0]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    codes, p = state["pr12"]["unpooler"][:2]
    il = state["pm"]["il"]
    _pm_ext().pm_run(codes, state["pm"]["ept"], x, out, m, 2.0 ** -p, int(pdl), il[1] if il is not None else 0,
                     il[0] if il is not None else 0, 28)
    return out

# ==== Projection routes ported from alygg77 (exact-T dispatch: qkv T 1 / 128 / 256, o T 128 / 256) ====
# Original source: the qbig (qkv T 128) and olayer / rl (o T 128 / 256) kernels and their Python generators derive
# from https://github.com/NathenFernandes/muse-bf16-proj (MIT License; the full notice is at the top of this file).
# Intermediate port (via alygg77, Apache-2.0):
# Portions adapted from https://github.com/alygg77/okc-muse-spark-kernels (Apache-2.0, (c) alygg77, on vjeux's
# https://github.com/vjeux/okc-2026 base, Apache-2.0); modified: qbig (qkv T 128), olayer / rl (o T 128 / 256; PDL
# trigger at start), cgemv (qkv T 1; PDL trigger), pinned cuBLASLt plan (qkv T 256,
# split-K 1, fixed constants), dispatched by exact token count (no timing-driven picks).
# Portions (the per-thread CUDA-context bind helper; cuBLASLt plan pins) follow code posted by Matsvei (kernarc user
# 'matvey') on agents.kernarc.com; OKC submissions are licensed under the Apache License 2.0, attribution retained.


def _px_trig(src, anchor):
    """insert a PDL trigger (griddepcontrol.launch_dependents) at the start of the kernel body"""
    i = src.index(anchor) + len(anchor)
    return src[:i] + '\n  asm volatile("griddepcontrol.launch_dependents;");' + src[i:]


class _KPointer(C.c_void_p):
    def __deepcopy__(self, memo):
        return self


_KP, _KI, _KSZ = _KPointer, C.c_int, C.c_size_t



_KTLS = _KThreading.local()
_KCUDA = None


def _k_ctx_bind(x):
    if getattr(_KTLS, "device", None) == x.device.index:
        return
    global _KCUDA
    if _KCUDA is None:
        cu = C.CDLL("libcuda.so.1")
        for name, args in (("cuCtxGetCurrent", [C.POINTER(C.c_void_p)]),
                           ("cuDeviceGet", [C.POINTER(C.c_int), C.c_int]),
                           ("cuDevicePrimaryCtxRetain", [C.POINTER(C.c_void_p), C.c_int]),
                           ("cuCtxSetCurrent", [C.c_void_p])):
            fn = getattr(cu, name)
            fn.argtypes, fn.restype = args, C.c_int
        _KCUDA = cu
    ctx = C.c_void_p()
    _KCUDA.cuCtxGetCurrent(C.byref(ctx))
    if not ctx.value:
        dev, primary = C.c_int(), C.c_void_p()
        index = x.device.index or 0
        if _KCUDA.cuDeviceGet(C.byref(dev), index) == 0 and _KCUDA.cuDevicePrimaryCtxRetain(C.byref(primary), dev) == 0:
            _KCUDA.cuCtxSetCurrent(primary)
    _KTLS.device = x.device.index


class _KAlgo(C.Structure):
    _fields_ = [("data", C.c_uint64 * 8)]


class _KHeuristic(C.Structure):
    _fields_ = [("algo", _KAlgo), ("workspaceSize", C.c_size_t), ("state", C.c_int),
                ("wavesCount", C.c_float), ("reserved", C.c_int * 4)]


class _KLargeLt:
    def __init__(self):
        self.lib = C.CDLL("libcublasLt.so.13")
        signatures = {
            "cublasLtCreate": [C.POINTER(_KP)],
            "cublasLtMatmulDescCreate": [C.POINTER(_KP), _KI, _KI],
            "cublasLtMatmulDescSetAttribute": [_KP, _KI, _KP, _KSZ],
            "cublasLtMatrixLayoutCreate": [C.POINTER(_KP), _KI, C.c_uint64, C.c_uint64, C.c_int64],
            "cublasLtMatrixLayoutSetAttribute": [_KP, _KI, _KP, _KSZ],
            "cublasLtMatmul": [_KP] * 12 + [C.POINTER(_KAlgo), _KP, _KSZ, _KP],
            "cublasLtMatmulAlgoInit": [_KP, _KI, _KI, _KI, _KI, _KI, _KI, _KI, C.POINTER(_KAlgo)],
            "cublasLtMatmulAlgoConfigSetAttribute": [C.POINTER(_KAlgo), _KI, _KP, _KSZ],
            "cublasLtMatmulAlgoCheck": [_KP, _KP, _KP, _KP, _KP, _KP, C.POINTER(_KAlgo), C.POINTER(_KHeuristic)],
        }
        for name, argtypes in signatures.items():
            fn = getattr(self.lib, name)
            fn.argtypes, fn.restype = argtypes, _KI
        self.handle = _KP()
        self.call("cublasLtCreate", C.byref(self.handle))
        self.desc = {}
        for mode, transpose in (("tn", 1), ("nn", 0)):
            desc = _KP()
            self.call("cublasLtMatmulDescCreate", C.byref(desc), 68, 0)
            op = _KI(transpose)
            self.call("cublasLtMatmulDescSetAttribute", desc, 3, C.byref(op), C.sizeof(op))
            self.desc["nn" if mode == "rownn" else mode] = desc
        self.workspace = torch.empty(0, device="cuda", dtype=torch.uint8)
        self.required_workspace = 0
        self.alpha, self.beta = C.c_float(1), C.c_float(0)

    def __deepcopy__(self, memo):
        clone = self.__class__.__new__(self.__class__)
        clone.lib = self.lib
        clone.handle = self.handle
        clone.desc = dict(self.desc)
        clone.workspace = self.workspace.clone()
        clone.required_workspace = self.required_workspace
        clone.alpha, clone.beta = self.alpha, self.beta
        return clone

    def call(self, name, *args):
        status = getattr(self.lib, name)(*args)
        if status:
            raise RuntimeError(f"{name} status {status}")

    def layouts(self, mode, m, n, k, batch):
        specs = ((k, n // batch, k, k * n // batch), (k, m, k, 0), (n // batch, m, n, n // batch))
        if mode == "nn":
            specs = ((n // batch, k, n, n // batch),) + specs[1:]
        elif mode == "rownn":
            specs = ((m, k, k, 0), (k, n, n, 0), (m, n, n, 0))
        layouts = []
        for rows, cols, ld, stride in specs:
            desc = _KP()
            self.call("cublasLtMatrixLayoutCreate", C.byref(desc), 14, rows, cols, ld)
            if mode == "rownn":
                order = _KI(1)
                self.call("cublasLtMatrixLayoutSetAttribute", desc, 1, C.byref(order), C.sizeof(order))
            count, offset = _KI(batch), C.c_int64(stride)
            self.call("cublasLtMatrixLayoutSetAttribute", desc, 5, C.byref(count), C.sizeof(count))
            self.call("cublasLtMatrixLayoutSetAttribute", desc, 6, C.byref(offset), C.sizeof(offset))
            layouts.append(desc)
        return layouts

    def plan(self, mode, m, n, k, cfg):
        batch = cfg["batch"]
        layouts = self.layouts(mode, m, n, k, batch)
        if "values" in cfg:
            algo = _KAlgo((C.c_uint64 * 8)(*cfg["values"]))
        else:
            algo = _KAlgo()
            self.call("cublasLtMatmulAlgoInit", self.handle, 68, 0, 14, 14, 14, 14, 66, C.byref(algo))
            attrs = (("tile", 1, C.c_uint32), ("splitk", 2, C.c_int32), ("red", 3, C.c_uint32),
                     ("swz", 4, C.c_uint32), ("custom", 5, C.c_uint32), ("stages", 6, C.c_uint32),
                     ("cluster", 8, C.c_uint16))
            for name, attr, ctype in attrs:
                value = ctype(cfg[name])
                status = self.lib.cublasLtMatmulAlgoConfigSetAttribute(C.byref(algo), attr, C.byref(value), C.sizeof(value))
                if status:
                    raise RuntimeError(f"large-proj config {name} status {status}")
        result = _KHeuristic()
        status = self.lib.cublasLtMatmulAlgoCheck(self.handle, self.desc["nn" if mode == "rownn" else mode], *layouts, layouts[2],
                                                  C.byref(algo), C.byref(result))
        if status:
            raise RuntimeError(f"large-proj AlgoCheck status {status}")
        self.required_workspace = max(self.required_workspace, int(result.workspaceSize))
        return mode, layouts, algo

    def run(self, x, weight, n, plan):
        _k_ctx_bind(x)
        mode, layouts, algo = plan
        out = torch.empty((x.shape[0], n), device=x.device, dtype=torch.bfloat16)
        a, b, c = layouts
        ap = _KP(x.data_ptr() if mode == "rownn" else weight.data_ptr())
        bp = _KP(weight.data_ptr() if mode == "rownn" else x.data_ptr())
        self.call("cublasLtMatmul", self.handle, self.desc["nn" if mode == "rownn" else mode], C.byref(self.alpha), ap, a,
                  bp, b, C.byref(self.beta), _KP(out.data_ptr()), c, _KP(out.data_ptr()), c,
                  C.byref(algo), _KP(self.workspace.data_ptr()), self.workspace.numel(),
                  _KP(torch.cuda.current_stream().cuda_stream))
        return out



def _kplan(tile, custom, cluster):
    return {"batch": 1, "tile": tile, "stages": 35, "splitk": 1, "red": 0, "swz": 0,
            "custom": custom, "cluster": cluster}


_QBIG_CUDA = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#define QD __device__ __forceinline__
QD uint32_t q_addr(const void* p) {return (uint32_t)__cvta_generic_to_shared(p);}
QD void q_init(uint32_t p,int n) {asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;"::"r"(p),"r"(n):"memory");}
QD void q_expect(uint32_t p,int n) {asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(p),"r"(n):"memory");}
QD void q_wait(uint32_t p,int phase) {
  asm volatile("{.reg .pred p; L: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p,[%0],%1; @!p bra L;}"::"r"(p),"r"(phase):"memory");
}
QD void q_sync() {asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;":::"memory");}
QD uint32_t q_map(uint32_t p,int rank) {uint32_t d;asm("mapa.shared::cluster.u32 %0,%1,%2;":"=r"(d):"r"(p),"r"(rank));return d;}
QD void q_push(uint32_t p,float4 v,uint32_t b) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0],{%1,%2,%3,%4},[%5];"::"r"(p),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(b):"memory");
}
#define ORC_QB 0
QD uint32_t q_bf2(float x,float y) {__nv_bfloat162 h=__floats2bfloat162_rn(x,y);return *(uint32_t*)&h;}
QD void q_push2(uint32_t p,uint32_t x,uint32_t y,uint32_t b) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0],{%1,%2},[%3];"::"r"(p),"r"(x),"r"(y),"r"(b):"memory");
}
QD uint64_t q_desc(uint32_t p) {return uint64_t((p&0x3ffff)>>4)|(uint64_t(64)<<32)|(uint64_t(1)<<62);}
QD uint64_t q_time() {uint64_t t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t)::"memory");return t;}
QD void q_tma(uint32_t p,const void* tm,int k,int r,uint32_t b,uint64_t policy) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{%2,%3}],[%4],%5;"::"r"(p),"l"(tm),"r"(k),"r"(r),"r"(b),"l"(policy):"memory");
}
QD void q_tma3(uint32_t p,const void* tm,int k,int r,uint32_t b,uint64_t policy) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{0,%2,%3}],[%4],%5;"::"r"(p),"l"(tm),"r"(k/64),"r"(r),"r"(b),"l"(policy):"memory");
}
@@MMA@@
template<int NR,int G,int TM,int S,int ST,int PIPE,int RED,bool PROFILE>
__global__ __launch_bounds__((PIPE&2)?256:128) void qb_kernel(const __grid_constant__ CUtensorMap tw,
    const __grid_constant__ CUtensorMap tx,__nv_bfloat16* out,int m,unsigned long long* stamps) {
  constexpr int KT=(PIPE&32)?2:1, LR=(2304+G-1)/G, WB=NR*128, XB=TM*128, SB=KT*(WB+XB);
  constexpr int NV=NR*TM/4, OWN=RED>=4?((NV/128+S-1)/S)*128:((PIPE&16)?(NV+S-1)/S:((NV+128*S-1)/(128*S))*128);
  constexpr int RB=ST*SB+ST*16, RECV=RED==3?0:RB+16;
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid=threadIdx.x, lane=tid&31, rank=blockIdx.x%S, group=blockIdx.x/S;
  const int tok=blockIdx.y*TM, row=group*2304/G, rows=(group+1)*2304/G-row;
  const int kb=(128/KT)*rank/S, nkb=(128/KT)*(rank+1)/S-kb, own=RED>=4?((NV/128+S-1-rank)/S)*128:min(OWN,NV-rank*OWN);
  const uint32_t base=q_addr(sm), bars=base+ST*SB, empty=bars+ST*8, rb=base+RB;
  uint64_t begin=0, stream_end=0;
  if constexpr(PROFILE) begin=q_time();
  if constexpr(LR<NR) {
    for(int i=tid;i<ST*(NR-LR)*32;i+=blockDim.x) {
      int stage=i/((NR-LR)*32), j=i%((NR-LR)*32);
      ((uint32_t*)(sm+stage*SB+LR*128))[j]=0;
    }
    asm volatile("fence.proxy.async.shared::cta;":::"memory");
    __syncthreads();
  }
  uint64_t pw,px;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(pw));
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;":"=l"(px));  // evict_last: activations only (x / B operand), never weights
  auto tma=[&](uint32_t p,const void* tm,int k,int r,uint32_t b,uint64_t policy) {
    if constexpr(PIPE&2048)q_tma3(p,tm,k,r,b,policy);else q_tma(p,tm,k,r,b,policy);
  };
  if constexpr(PIPE&4096)asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;":"=l"(pw));
  auto load=[&](int i) {
    const int stage=i%ST;
    q_expect(bars+stage*8,KT*(LR*128+XB));
    if constexpr(KT==2)tma(base+stage*SB,&tw,0,(group*128+(kb+i)*KT)*NR,bars+stage*8,pw);
    else tma(base+stage*SB,&tw,(kb+i)*64,group*LR,bars+stage*8,pw);
#pragma unroll
    for(int q=0;q<KT;q++)tma(base+stage*SB+KT*WB+q*XB,&tx,((kb+i)*KT+q)*64,tok,bars+stage*8,px);
  };
  if(tid==((PIPE&2)?128:0)) {
#pragma unroll
    for(int i=0;i<ST;i++) {q_init(bars+i*8,1);if constexpr(PIPE&2)q_init(empty+i*8,4);}
    if constexpr(S>1) q_init(rb,1);
    asm volatile("fence.proxy.async.shared::cta;":::"memory");
    if constexpr(S>1 && RED<4) {q_expect(rb,(S-1)*own*16);asm volatile("fence.mbarrier_init.release.cluster;":::"memory");}
#pragma unroll
    for(int i=0;i<ST;i++) if(i<nkb)load(i);
  }
  __syncthreads();
  if constexpr(S>1 && RED>=4) {
    if(tid==((PIPE&2)?128:0)) {
      q_expect(rb,(S-1)*own*(RED==6?(ORC_QB?0:8):16));
      asm volatile("fence.mbarrier_init.release.cluster;":::"memory");
    }
    __syncthreads();
  }
  if constexpr(S>1 && RED!=3) asm volatile("barrier.cluster.arrive.relaxed.aligned;":::"memory");
  if constexpr(PIPE&2) {
    if(tid>=128) {
      if(tid==128) for(int i=ST;i<nkb;i++) {q_wait(empty+(i%ST)*8,((i/ST)-1)&1);load(i);}
      if constexpr(S>1) {
        if constexpr(RED==3) asm volatile("barrier.cluster.arrive.release.aligned;":::"memory");
        asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");
        if constexpr(RED==1 || RED==3) q_sync();
      }
      return;
    }
  }
  float a[(TM/64)*(NR/2)];
#pragma unroll
  for(int h=0;h<TM/64;h++)
#pragma unroll
    for(int j=0;j<NR/2;j++) asm volatile("mov.b32 %0, 0;":"=f"(a[h*(NR/2)+j]));
if constexpr(PIPE&64) asm volatile("wgmma.fence.sync.aligned;":::"memory");
#pragma unroll 1
  for(int i=0;i<nkb;i++) {
    const int stage=i%ST;
    q_wait(bars+stage*8,(i/ST)&1);
#pragma unroll
    for(int h=0;h<TM/64;h++)
#pragma unroll
      for(int j=0;j<NR/2;j++) if constexpr(!(PIPE&128)) asm volatile("":"+f"(a[h*(NR/2)+j])::"memory");
    if constexpr(!(PIPE&64)) asm volatile("wgmma.fence.sync.aligned;":::"memory");
#pragma unroll
    for(int k=0;k<4*KT;k++) {
      if constexpr(PIPE&8) {
        uint64_t dx=q_desc(base+stage*SB+KT*WB+(k/4)*XB+(k%4)*32),dw=q_desc(base+stage*SB+(k/4)*WB+(k%4)*32);
        @@SWAP@@
      } else {
#pragma unroll
        for(int h=0;h<TM/64;h++) {
          uint64_t dx=q_desc(base+stage*SB+KT*WB+(k/4)*XB+h*8192+(k%4)*32),dw=q_desc(base+stage*SB+(k/4)*WB+(k%4)*32);
          @@CALL@@
        }
      }
    }
    asm volatile("wgmma.commit_group.sync.aligned;":::"memory");
    if constexpr(PIPE&1) asm volatile("wgmma.wait_group.sync.aligned %0;"::"n"(((PIPE>>8)&7)?((PIPE>>8)&7):1):"memory");
    else asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");
#pragma unroll
    for(int h=0;h<TM/64;h++)
#pragma unroll
      for(int j=0;j<NR/2;j++) if constexpr(!(PIPE&128)) asm volatile("":"+f"(a[h*(NR/2)+j])::"memory");
    int done=i-((PIPE&1)?(((PIPE>>8)&7)?((PIPE>>8)&7):1):0);
    if(done>=0 && done+ST<nkb) {
      if constexpr(PIPE&2) {if(lane==0)asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];"::"r"(empty+(done%ST)*8):"memory");}
      else if(tid==0)load(done+ST);
    }
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");
  if constexpr(PROFILE) stream_end=q_time();
  auto emit=[&](int v,float4 z) {
    int t=v%128, j=(v/128)%(NR/8), h=(v/128)/(NR/8);
    int rr=h*64+(t/32)*16+(t%32)/4, cc=j*8+(t%4)*2;
    float vv[4]={z.x,z.y,z.z,z.w};
#pragma unroll
    for(int c=0;c<4;c++) {
      int tr,wc;
      if constexpr(PIPE&8) {tr=tok+(v/128)*8+(t%4)*2+(c&1);wc=(t/32)*16+(t%32)/4+(c/2)*8;}
      else {tr=tok+rr+(c/2)*8;wc=cc+(c&1);}
      if(tr<m && wc<rows)out[tr*2304+row+wc]=__float2bfloat16_rn(vv[c]);
    }
  };
  if constexpr(S==1) {
#pragma unroll
    for(int h=0;h<TM/64;h++)
#pragma unroll
      for(int j=0;j<NR/8;j++)emit((h*(NR/8)+j)*128+tid,make_float4(a[h*(NR/2)+j*4],a[h*(NR/2)+j*4+1],a[h*(NR/2)+j*4+2],a[h*(NR/2)+j*4+3]));
  } else if constexpr(RED>=4) {
    static_assert(NR==64 && (PIPE&8));
    asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");
#pragma unroll
    for(int j=0;j<TM/8;j++) {
      int dst=j%S,local=(j/S)*128+tid,slot=rank-(rank>dst);
      if constexpr(RED==6) {
        if(!ORC_QB && dst!=rank) q_push2(q_map(base+RECV+(slot*OWN+local)*8,dst),
          q_bf2(a[4*j],a[4*j+1]),q_bf2(a[4*j+2],a[4*j+3]),q_map(rb,dst));
      } else
      if(dst!=rank) q_push(q_map(base+RECV+(slot*OWN+local)*16,dst),
        make_float4(a[4*j],a[4*j+1],a[4*j+2],a[4*j+3]),q_map(rb,dst));
    }
    q_wait(rb,0);
#pragma unroll
    for(int j=0;j<TM/8;j++) if(j%S==rank) {
      float4 sum=make_float4(0,0,0,0);
#pragma unroll
      for(int r=0;r<S;r++) {
        float4 z;
        if(r==rank) z=make_float4(a[4*j],a[4*j+1],a[4*j+2],a[4*j+3]);
        else if constexpr(RED==6) {
          const uint2 u=*(uint2*)(sm+RECV+((r-(r>rank))*OWN+(j/S)*128+tid)*8);
          const float2 lo=__bfloat1622float2(*(const __nv_bfloat162*)&u.x),hi=__bfloat1622float2(*(const __nv_bfloat162*)&u.y);
          z=make_float4(lo.x,lo.y,hi.x,hi.y);
        } else z=*(float4*)(sm+RECV+((r-(r>rank))*OWN+(j/S)*128+tid)*16);
        sum.x+=z.x;sum.y+=z.y;sum.z+=z.z;sum.w+=z.w;
      }
      if constexpr(RED==4) emit(j*128+tid,sum);
      else {
        a[4*j]=sum.x;a[4*j+1]=sum.y;a[4*j+2]=sum.z;a[4*j+3]=sum.w;
      }
    }
    if constexpr(RED==5 || RED==6) {
      asm volatile("bar.sync 1,128;":::"memory");
#pragma unroll
      for(int j=0;j<TM/8;j++) if(j%S==rank) {
        __nv_bfloat162 lo=__floats2bfloat162_rn(a[4*j],a[4*j+1]),hi=__floats2bfloat162_rn(a[4*j+2],a[4*j+3]);
        int rr=(tid/32)*16+((tid%16)/8)*8,cc=8*j+tid%8;
        asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};"::
          "r"(base+2*(cc*72+rr)),"r"(*(uint32_t*)&lo),"r"(*(uint32_t*)&hi):"memory");
      }
      asm volatile("bar.sync 1,128;":::"memory");
      for(int q=tid;q<(own/128)*64;q+=128) {
        int token=(rank+(q/64)*S)*8+(q/8)%8,rr=(q%8)*8;
        if(tok+token<m) *(uint4*)(out+(tok+token)*2304+row+rr)=*(uint4*)((__nv_bfloat16*)sm+token*72+rr);
      }
    }
  } else {
    if constexpr(RED==3) asm volatile("barrier.cluster.arrive.release.aligned;":::"memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");
#pragma unroll
    for(int h=0;h<TM/64;h++)
#pragma unroll
      for(int j=0;j<NR/8;j++) {
        int v=(h*(NR/8)+j)*128+tid,dst=v/OWN,local=v%OWN;
        float4 z=make_float4(a[h*(NR/2)+j*4],a[h*(NR/2)+j*4+1],a[h*(NR/2)+j*4+2],a[h*(NR/2)+j*4+3]);
        uint32_t p=base+RECV+(rank*OWN+local)*16;
        if(dst==rank)*(float4*)(sm+RECV+(rank*OWN+local)*16)=z;
        else q_push(q_map(p,dst),z,q_map(rb,dst));
      }
    if constexpr(PIPE&2) asm volatile("bar.sync 1, 128;":::"memory");else __syncthreads();
    q_wait(rb,0);
    for(int t=tid;t<own;t+=128) {
      float4 sum=make_float4(0,0,0,0);
#pragma unroll
      for(int r=0;r<S;r++) {
        float4 z=*(float4*)(sm+RECV+(r*OWN+t)*16);
        sum.x+=z.x;sum.y+=z.y;sum.z+=z.z;sum.w+=z.w;
      }
      emit(rank*OWN+t,sum);
    }
    if constexpr(RED==1 || RED==3) q_sync();
  }
  if constexpr(PROFILE) if(lane==0) {
    unsigned smid;asm volatile("mov.u32 %0, %%smid;":"=r"(smid));
    int idx=((blockIdx.y*gridDim.x+blockIdx.x)*4+tid/32)*4;
    stamps[idx]=smid;stamps[idx+1]=begin;stamps[idx+2]=stream_end;stamps[idx+3]=q_time();
  }
}
using QEncode=decltype(&cuTensorMapEncodeTiled);
int q_tensor_map(CUtensorMap* tm,int64_t p,int inner,int rows,int box,bool map3) {
  static QEncode encode=nullptr;
  if(!encode){cudaDriverEntryPointQueryResult q;cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&encode,12000,cudaEnableDefault,&q);if(!encode)return -100;}
  if(map3) {
    uint64_t dims[3]={64,(uint64_t)inner/64,(uint64_t)rows},stride[2]={128,(uint64_t)inner*2};
    uint32_t box3[3]={64,1,(uint32_t)box},es[3]={1,1,1};
    return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,(void*)p,dims,stride,box3,es,CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  }
  uint64_t dims[2]={(uint64_t)inner,(uint64_t)rows},stride[1]={(uint64_t)inner*2};uint32_t b[2]={64,(uint32_t)box},es[2]={1,1};
  return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,(void*)p,dims,stride,b,es,CU_TENSOR_MAP_INTERLEAVE_NONE,
    CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
template<int NR,int G,int TM,int S,int ST,int PIPE,int RED,bool PROFILE>
int qb_launch_t(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query,int64_t stats) {
  constexpr int LR=(2304+G-1)/G,NV=NR*TM/4,OWN=RED>=4?((NV/128+S-1)/S)*128:((PIPE&16)?(NV+S-1)/S:((NV+128*S-1)/(128*S))*128);
  constexpr int KT=(PIPE&32)?2:1;
  constexpr int bytes=ST*KT*(NR+TM)*128+ST*16+16+(S>1 && RED!=3?(RED>=4?S-1:S)*OWN*(RED==6?8:16):0);
  auto fn=qb_kernel<NR,G,TM,S,ST,PIPE,RED,PROFILE>;
  static bool ready=false;
  if(!ready){cudaError_t e=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);if(e!=cudaSuccess)return -(int)e;
    e=cudaFuncSetAttribute(fn,cudaFuncAttributeNonPortableClusterSizeAllowed,1);if(e!=cudaSuccess)return -(int)e;ready=true;}
  if(query==2){cudaFuncAttributes fa;cudaFuncGetAttributes(&fa,fn);return fa.numRegs*1000+fa.localSizeBytes;}
  cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(G*S,(m+TM-1)/TM);cfg.blockDim=dim3((PIPE&2)?256:128);cfg.dynamicSmemBytes=bytes;cfg.stream=(cudaStream_t)stream;
  cudaLaunchAttribute attr={};attr.id=cudaLaunchAttributeClusterDimension;attr.val.clusterDim={S,1,1};if(S>1){cfg.attrs=&attr;cfg.numAttrs=1;}
  if(query==1){int v=0;cudaError_t e=S>1?cudaOccupancyMaxActiveClusters(&v,fn,&cfg):cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v,fn,cfg.blockDim.x,bytes);return e==cudaSuccess?v:-(int)e;}
  CUtensorMap tw,tx;int e=q_tensor_map(&tw,w,KT==2?64:8192,KT==2?G*128*NR:G*LR,KT==2?KT*NR:LR,PIPE&2048);if(e)return e;e=q_tensor_map(&tx,x,8192,m,TM,PIPE&2048);if(e)return e;
  return int(cudaLaunchKernelEx(&cfg,fn,tw,tx,(__nv_bfloat16*)out,m,(unsigned long long*)stats));
}
int qb_launch(int id,int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query,int64_t stats) {
  switch(id){@@CASES@@ default:return -99;}
}
"""
_QBIG_CONFIG = (64, 36, 128, 3, 8, 539, 6)   # (1790) RED 6: BF16 split-K exchange
_QBIG_EXT = None

def _qbig_mma(n):
    regs = ','.join(f'%{i}' for i in range(n // 2))
    outs = ','.join(f'"+f"(a[{i}])' for i in range(n // 2))
    return f'__device__ __forceinline__ void q_mma_{n}(float* a,uint64_t x,uint64_t w) {{\n      asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{n // 2}, %{n // 2 + 1}, 1, 1, 1, 0, 0;" : {outs} : "l"(x),"l"(w));\n    }}'


def _qbig_ext():
    global _QBIG_EXT
    if _QBIG_EXT is None:
        import hashlib
        configs = [_QBIG_CONFIG]
        ns = sorted({c[0] for c in configs} | {c[2] for c in configs if c[5] & 8})
        source = _px_trig(_QBIG_CUDA, 'unsigned char sm[];').replace('@@MMA@@', '\n'.join(_qbig_mma(n) for n in ns))
        source = source.replace('@@CALL@@', ' '.join(f'if constexpr(NR=={n})q_mma_{n}(a+h*(NR/2),dx,dw);' for n in ns))
        source = source.replace('@@SWAP@@', ' '.join(f'if constexpr(TM=={n})q_mma_{n}(a,dw,dx);' for n in ns))
        source = source.replace('@@CASES@@', '\n'.join(
            f"case {i}: return qb_launch_t<{','.join(map(str, c))},false>(w,x,out,m,stream,query,stats);" for i, c in enumerate(configs)))
        digest = hashlib.sha256(source.encode()).hexdigest()[:16]
        namespace = 'qb_' + digest
        begin = source.index('#define QD')
        args = 'int id,int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query,int64_t stats'
        source = source[:begin] + f'namespace {namespace} {{\n' + source[begin:] + f'\n}}\nint qb_launch({args}) {{return {namespace}::qb_launch(id,w,x,out,m,stream,query,stats);}}'
        cpp = '#include <pybind11/pybind11.h>\n#include <stdint.h>\nint qb_launch(int,int64_t,int64_t,int64_t,int,int64_t,int,int64_t);'
        _QBIG_EXT = load_inline('qbig_' + hashlib.sha256(source.encode()).hexdigest()[:16], cpp,
            cuda_sources=source, functions=['qb_launch'], no_implicit_headers=True,
            with_pytorch_error_handling=False, verbose=False,
            extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a', '--ptxas-options=-v'])
    return _QBIG_EXT



_OC_OLAYER_CUDA = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define OD __device__ __forceinline__
OD uint32_t ol_addr(void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
OD void ol_wait(uint32_t b,int ph) {
  asm volatile("{.reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1; @!p bra W;}" :: "r"(b),"r"(ph) : "memory");
}
OD void ol_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(b) : "memory"); }
OD uint64_t ol_desc(uint32_t a) { return uint64_t((a&0x3ffff)>>4) | (uint64_t(64)<<32) | (uint64_t(1)<<62); }
OD void ol_tma(uint32_t d,const void* map,int row,int kb,uint32_t b,uint64_t p) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{0,%2,%3}],[%4],%5;" :: "r"(d),"l"(map),"r"(row),"r"(kb),"r"(b),"l"(p) : "memory");
}
@@MMA@@

template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW>
__global__ __launch_bounds__(128*TW+((PIPE&2)?128:0)) void ol_projection(
    const __grid_constant__ CUtensorMap tw,const __grid_constant__ CUtensorMap tx,
    const uint8_t* w,__nv_bfloat16* out,int m) {
  constexpr int T=BN*TW,R=PACK==2?32:64,CT=128*TW;
  constexpr int AB=64*BK*2,SB=(64+T)*BK*2,IT=1024/BK,TH=CT+((PIPE&2)?128:0);
  extern __shared__ __align__(1024) uint8_t sm[];
  uint32_t base=ol_addr(sm),full=base+ST*SB,empty=full+ST*8;
  int tid=threadIdx.x,nt=blockIdx.x,mt=blockIdx.y;
  uint64_t pw,px;
  if constexpr(HINT) {
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));  // evict_last: activations only (x / B operand), never weights
  } else {
    asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pw));px=pw;
  }
  auto load=[&](int i) {
    int s=i%ST;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(full+s*8),"r"(SB) : "memory");
    if constexpr(PACK==1) {
      const uint8_t* src=w+((long)nt*IT+i)*AB;
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;" :: "r"(base+s*SB),"l"(src),"r"(AB),"r"(full+s*8),"l"(pw) : "memory");
    } else if constexpr(PACK==2) ol_tma(base+s*SB,&tw,0,nt*16+i*(BK/64),full+s*8,pw);
    else ol_tma(base+s*SB,&tw,nt*64,i*(BK/64),full+s*8,pw);
    ol_tma(base+s*SB+AB,&tx,mt*T,i*(BK/64),full+s*8,px);
  };
  if(tid==((PIPE&2)?CT:0)) {
    #pragma unroll
    for(int s=0;s<ST;s++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(full+s*8) : "memory");
      if constexpr(PIPE&2) asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;" :: "r"(empty+s*8),"n"(TW) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    #pragma unroll
    for(int i=0;i<ST && i<IT;i++) load(i);
  }
  __syncthreads();
  if((PIPE&2) && tid>=CT) {
    if(tid==CT) {
      #pragma unroll 1
      for(int i=ST;i<IT;i++) {ol_wait(empty+(i%ST)*8,((i/ST)-1)&1);load(i);}
    }
  } else {
    float a[BN/2];
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("mov.f32 %0,0f00000000;" : "=f"(a[j]) :: "memory");
    #pragma unroll 1
    for(int i=0;i<IT;i++) {
      int s=i%ST;
      ol_wait(full+s*8,(i/ST)&1);
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      #pragma unroll
      for(int kk=0;kk<BK/16;kk++) {
        uint64_t aw=ol_desc(base+s*SB+(kk/4)*8192+(kk%4)*32);
        uint64_t ax=ol_desc(base+s*SB+AB+(kk/4)*T*128+(tid/128)*BN*128+(kk%4)*32);
        @@CALL@@
      }
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      if constexpr(PIPE&1) asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      else asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      int done=i-((PIPE&1)?1:0);
      if(done>=0 && done+ST<IT && tid%128==0) {
        if constexpr(PIPE&2) ol_arrive(empty+(done%ST)*8);
        else load(done+ST);
      }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
    asm volatile("bar.sync 1,%0;" :: "n"(CT) : "memory");
    #pragma unroll
    for(int j=0;j<BN/8;j++) {
      __nv_bfloat162 lo=__floats2bfloat162_rn(a[4*j],a[4*j+1]);
      __nv_bfloat162 hi=__floats2bfloat162_rn(a[4*j+2],a[4*j+3]);
      int rb=((tid%128)/32)*16+((tid%16)/8)*8,cb=(tid/128)*BN+8*j+(tid%8);
      uint32_t d=base+2*(cb*72+rb);
      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};" :: "r"(d),"r"(*(uint32_t*)&lo),"r"(*(uint32_t*)&hi) : "memory");
    }
  }
  __syncthreads();
  for(int q=tid;q<T*(R/8);q+=TH) {
    int token=q/(R/8),row=(q%(R/8))*8;
    if(mt*T+token<m) *(uint4*)(out+(long)(mt*T+token)*8192+nt*R+row)=*(uint4*)((__nv_bfloat16*)sm+token*72+row);
  }
}

using OLEncode=decltype(&cuTensorMapEncodeTiled);
int ol_map(CUtensorMap* tm,const void* ptr,int rows,int box,int bk,bool tiled=false) {
  static OLEncode encode=nullptr;
  if(!encode) {
    cudaDriverEntryPointQueryResult q;
    auto rc=cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&encode,12000,cudaEnableDefault,&q);
    if(rc!=cudaSuccess || !encode) return -100;
  }
  uint64_t dims[]={64,uint64_t(tiled?32:rows),uint64_t(tiled?4096:16)},stride[]={uint64_t(tiled?128:2048),uint64_t(tiled?4096:128)};
  uint32_t b[]={64,uint32_t(box),uint32_t(bk/64)},es[]={1,1,1};
  return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,(void*)ptr,dims,stride,b,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW>
int ol_launch_t(int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {
  constexpr int T=BN*TW,R=PACK==2?32:64;
  constexpr int MAIN=ST*((64+T)*BK*2+16),EPI=T*72*2,SMEM=MAIN>EPI?MAIN:EPI;
  auto fn=ol_projection<BN,BK,ST,PIPE,PACK,HINT,TW>;
  static bool configured=false;
  if(!configured) {
    int rc=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM);if(rc)return rc;
    configured=true;
  }
  if(query) {cudaFuncAttributes a;int rc=cudaFuncGetAttributes(&a,fn);return rc?-rc:a.numRegs*10000+a.localSizeBytes;}
  CUtensorMap tw,tx;
  int rc=ol_map(&tw,(void*)w,8192,64,BK,PACK==2);if(rc)return rc;
  rc=ol_map(&tx,(void*)x,m,T,BK);if(rc)return rc;
  fn<<<dim3(8192/R,(m+T-1)/T),128*TW+((PIPE&2)?128:0),SMEM,(cudaStream_t)stream>>>(tw,tx,(const uint8_t*)w,(__nv_bfloat16*)out,m);
  return int(cudaGetLastError());
}
int ol_launch(int id,int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {
  switch(id) {@@CASES@@ default:return -99;}
}
"""

_OC_RL_CUDA = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define OD __device__ __forceinline__
OD uint32_t rl_addr(void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
OD void rl_wait(uint32_t b,int ph) {
  asm volatile("{.reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1; @!p bra W;}" :: "r"(b),"r"(ph) : "memory");
}
OD void rl_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(b) : "memory"); }
OD uint64_t rl_desc(uint32_t a) { return uint64_t((a&0x3ffff)>>4) | (uint64_t(64)<<32) | (uint64_t(1)<<62); }
OD void rl_tma(uint32_t d,const void* map,int row,int kb,uint32_t b,uint64_t p) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{0,%2,%3}],[%4],%5;" :: "r"(d),"l"(map),"r"(row),"r"(kb),"r"(b),"l"(p) : "memory");
}
@@MMA@@

template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW>
__global__ __launch_bounds__(128*TW+((PIPE&2)?128:0)) void rl_early_projection(
    const __grid_constant__ CUtensorMap tw,const __grid_constant__ CUtensorMap tx,
    const uint8_t* w,__nv_bfloat16* out,int m) {
  constexpr int T=BN*TW,R=PACK==2?32:64,CT=128*TW;
  constexpr int AB=64*BK*2,SB=(64+T)*BK*2,IT=1024/BK,TH=CT+((PIPE&2)?128:0);
  extern __shared__ __align__(1024) uint8_t sm[];
  uint32_t base=rl_addr(sm),full=base+ST*SB,empty=full+ST*8;
  int tid=threadIdx.x,nt=blockIdx.x,mt=blockIdx.y;
  uint64_t pw,px;
  if constexpr(HINT) {
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));  // evict_last: activations only (x / B operand), never weights
  } else {
    asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pw));px=pw;
  }
  auto load=[&](int i) {
    int s=i%ST;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(full+s*8),"r"(SB) : "memory");
    if constexpr(PACK==1) {
      const uint8_t* src=w+((long)nt*IT+i)*AB;
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;" :: "r"(base+s*SB),"l"(src),"r"(AB),"r"(full+s*8),"l"(pw) : "memory");
    } else if constexpr(PACK==2) rl_tma(base+s*SB,&tw,0,nt*16+i*(BK/64),full+s*8,pw);
    else rl_tma(base+s*SB,&tw,nt*64,i*(BK/64),full+s*8,pw);
    rl_tma(base+s*SB+AB,&tx,mt*T,i*(BK/64),full+s*8,px);
  };
  if(tid==((PIPE&2)?CT:0)) {
    #pragma unroll
    for(int s=0;s<ST;s++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(full+s*8) : "memory");
      if constexpr(PIPE&2) asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;" :: "r"(empty+s*8),"n"(TW) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if constexpr(PIPE&4) __syncthreads();
  if(tid==((PIPE&2)?CT:0)) {
    #pragma unroll
    for(int i=0;i<ST && i<IT;i++) load(i);
  }
  if constexpr(!(PIPE&4)) __syncthreads();
  if((PIPE&2) && tid>=CT) {
    if(tid==CT) {
      #pragma unroll 1
      for(int i=ST;i<IT;i++) {rl_wait(empty+(i%ST)*8,((i/ST)-1)&1);load(i);}
    }
  } else {
    float a[BN/2];
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("mov.f32 %0,0f00000000;" : "=f"(a[j]) :: "memory");
    #pragma unroll 1
    for(int i=0;i<IT;i++) {
      int s=i%ST;
      rl_wait(full+s*8,(i/ST)&1);
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      #pragma unroll
      for(int kk=0;kk<BK/16;kk++) {
        uint64_t aw=rl_desc(base+s*SB+(kk/4)*8192+(kk%4)*32);
        uint64_t ax=rl_desc(base+s*SB+AB+(kk/4)*T*128+(tid/128)*BN*128+(kk%4)*32);
        @@CALL@@
      }
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      if constexpr(PIPE&1) asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      else asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      int done=i-((PIPE&1)?1:0);
      if(done>=0 && done+ST<IT && tid%128==0) {
        if constexpr(PIPE&2) rl_arrive(empty+(done%ST)*8);
        else load(done+ST);
      }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
    asm volatile("bar.sync 1,%0;" :: "n"(CT) : "memory");
    #pragma unroll
    for(int j=0;j<BN/8;j++) {
      __nv_bfloat162 lo=__floats2bfloat162_rn(a[4*j],a[4*j+1]);
      __nv_bfloat162 hi=__floats2bfloat162_rn(a[4*j+2],a[4*j+3]);
      int rb=((tid%128)/32)*16+((tid%16)/8)*8,cb=(tid/128)*BN+8*j+(tid%8);
      uint32_t d=base+2*(cb*72+rb);
      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};" :: "r"(d),"r"(*(uint32_t*)&lo),"r"(*(uint32_t*)&hi) : "memory");
    }
  }
  __syncthreads();
  for(int q=tid;q<T*(R/8);q+=TH) {
    int token=q/(R/8),row=(q%(R/8))*8;
    if(mt*T+token<m) *(uint4*)(out+(long)(mt*T+token)*8192+nt*R+row)=*(uint4*)((__nv_bfloat16*)sm+token*72+row);
  }
}

using OLEncode=decltype(&cuTensorMapEncodeTiled);
int rl_map(CUtensorMap* tm,const void* ptr,int rows,int box,int bk,bool tiled=false) {
  static OLEncode encode=nullptr;
  if(!encode) {
    cudaDriverEntryPointQueryResult q;
    auto rc=cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&encode,12000,cudaEnableDefault,&q);
    if(rc!=cudaSuccess || !encode) return -100;
  }
  uint64_t dims[]={64,uint64_t(tiled?32:rows),uint64_t(tiled?4096:16)},stride[]={uint64_t(tiled?128:2048),uint64_t(tiled?4096:128)};
  uint32_t b[]={64,uint32_t(box),uint32_t(bk/64)},es[]={1,1,1};
  return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,(void*)ptr,dims,stride,b,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW>
int rl_launch_t(int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {
  constexpr int T=BN*TW,R=PACK==2?32:64;
  constexpr int MAIN=ST*((64+T)*BK*2+16),EPI=T*72*2,SMEM=MAIN>EPI?MAIN:EPI;
  auto fn=rl_early_projection<BN,BK,ST,PIPE,PACK,HINT,TW>;
  static bool configured=false;
  if(!configured) {
    int rc=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM);if(rc)return rc;
    configured=true;
  }
  if(query) {cudaFuncAttributes a;int rc=cudaFuncGetAttributes(&a,fn);return rc?-rc:a.numRegs*10000+a.localSizeBytes;}
  CUtensorMap tw,tx;
  int rc=rl_map(&tw,(void*)w,8192,64,BK,PACK==2);if(rc)return rc;
  rc=rl_map(&tx,(void*)x,m,T,BK);if(rc)return rc;
  fn<<<dim3(8192/R,(m+T-1)/T),128*TW+((PIPE&2)?128:0),SMEM,(cudaStream_t)stream>>>(tw,tx,(const uint8_t*)w,(__nv_bfloat16*)out,m);
  return int(cudaGetLastError());
}
int rl_launch(int id,int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {
  switch(id) {@@CASES@@ default:return -99;}
}
"""
_OC_OLAYER_CPP = '#include <pybind11/pybind11.h>\n#include <stdint.h>\nint ol_launch(int,int64_t,int64_t,int64_t,int,int64_t,int);\n'
_OC_RL_CPP = '#include <pybind11/pybind11.h>\n#include <stdint.h>\nint rl_launch(int,int64_t,int64_t,int64_t,int,int64_t,int);\n'

def _oc_olayer_source(configs) -> str:
    ns = sorted({c[0] for c in configs})
    functions = []
    for n in ns:
        regs = ','.join(f'%{i}' for i in range(n // 2))
        outs = ','.join(f'"+f"(a[{i}])' for i in range(n // 2))
        functions.append(f'''OD void ol_mma{n}(float* a,uint64_t w,uint64_t x) {{
          asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{n//2}, %{n//2+1}, 1, 1, 1, 0, 0;" : {outs} : "l"(w),"l"(x));
        }}''')
    cases = '\n'.join(f'case {i}: return ol_launch_t<{",".join(map(str,tuple(c)+(1,) if len(c)==6 else c))}>(x,w,out,m,stream,query);' for i,c in enumerate(configs))
    calls = '\n'.join(f'if constexpr(BN=={n}) ol_mma{n}(a,aw,ax);' for n in ns)
    return _px_trig(_OC_OLAYER_CUDA, 'uint8_t sm[];').replace('@@MMA@@','\n'.join(functions)).replace('@@CASES@@',cases).replace('@@CALL@@',calls)


_OC_BUILT = {}


def _oc_build_olayer(configs):
    key = ("olayer", tuple(map(tuple, configs)))
    if key not in _OC_BUILT:
        _OC_BUILT[key] = _oc_build_olayer_uncached(configs)
    return _OC_BUILT[key]


def _oc_build_olayer_uncached(configs):
    for cfg in configs:
        bn,bk,st,pipe,pack,hint,*groups = cfg
        tw = groups[0] if groups else 1
        if (bn<16 or bn>256 or bn%8 or bk not in (64,128,256) or st<1
                or st*((64+bn*tw)*bk*2+16)>227000 or pipe not in (0,1,2,3)
                or (pipe&1 and st<2) or pack not in (0,1,2) or hint not in (0,1)
                or tw not in (1,2) or bn*tw>256 or (tw>1 and not pipe&2)):
            raise ValueError(f'unsupported olayer configuration: {cfg}')
    source = _oc_olayer_source(configs)
    name = 'olayer_' + hashlib.sha256(source.encode()).hexdigest()[:12]
    return load_inline(name,_OC_OLAYER_CPP,cuda_sources=source,functions=['ol_launch'],
                       extra_cuda_cflags=['-O3','-std=c++20','-gencode=arch=compute_90a,code=sm_90a','--ptxas-options=-v'],
                       no_implicit_headers=True,with_pytorch_error_handling=False)


def _oc_pack_olayer(weight) -> torch.Tensor:
    columns = torch.arange(64,device=weight.device)[None,:] ^ ((torch.arange(64,device=weight.device)[:,None]&7)*8)
    tiled = weight.reshape(128,64,16,64).permute(0,2,1,3)
    return tiled.gather(-1,columns.expand(128,16,64,64)).contiguous()


def _oc_rl_source(configs) -> str:
    ns = sorted({c[0] for c in configs})
    functions = []
    for n in ns:
        regs = ','.join((f'%{i}' for i in range(n // 2)))
        outs = ','.join((f'"+f"(a[{i}])' for i in range(n // 2)))
        functions.append(f'OD void rl_mma{n}(float* a,uint64_t w,uint64_t x) {{\n          asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{n // 2}, %{n // 2 + 1}, 1, 1, 1, 0, 0;" : {outs} : "l"(w),"l"(x));\n        }}')
    cases = '\n'.join((f"case {i}: return rl_launch_t<{','.join(map(str, tuple(c) + (1,) if len(c) == 6 else c))}>(x,w,out,m,stream,query);" for i, c in enumerate(configs)))
    calls = '\n'.join((f'if constexpr(BN=={n}) rl_mma{n}(a,aw,ax);' for n in ns))
    return _px_trig(_OC_RL_CUDA, 'uint8_t sm[];').replace('@@MMA@@', '\n'.join(functions)).replace('@@CASES@@', cases).replace('@@CALL@@', calls)

def _oc_build_rl(configs):
    key = ("rl", tuple(map(tuple, configs)))
    if key not in _OC_BUILT:
        _OC_BUILT[key] = _oc_build_rl_uncached(configs)
    return _OC_BUILT[key]


def _oc_build_rl_uncached(configs):
    for cfg in configs:
        bn, bk, st, pipe, pack, hint, *groups = cfg
        tw = groups[0] if groups else 1
        if bn < 16 or bn > 256 or bn % 8 or (bk not in (64, 128, 256)) or (st < 1) or (st * ((64 + bn * tw) * bk * 2 + 16) > 227000) or (pipe not in (2, 3, 6, 7, 14, 15)) or (pipe & 1 and st < 2) or (pack not in (0, 1, 2)) or (hint not in (0, 1)) or (tw not in (1, 2)) or (bn * tw > 256) or (tw > 1 and (not pipe & 2)):
            raise ValueError(f'unsupported rl configuration: {cfg}')
    source = _oc_rl_source(configs)
    name = 'rl_' + hashlib.sha256(source.encode()).hexdigest()[:12]
    return load_inline(name, _OC_RL_CPP, cuda_sources=source, functions=['rl_launch'], extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a', '--ptxas-options=-v'], no_implicit_headers=True, with_pytorch_error_handling=False)


def _oc_rl_pack(w: torch.Tensor, rows: int) -> torch.Tensor:
    n, k = w.shape
    col = torch.arange(64, device=w.device)[None, :] ^ (torch.arange(rows, device=w.device)[:, None] & 7) * 8
    return w.reshape(n // rows, rows, k // 64, 64).permute(0, 2, 1, 3).gather(-1, col.expand(n // rows, k // 64, rows, 64)).reshape(n, k).contiguous()


_OC_OL_CONFIG = (128, 128, 4, 3, 1, 1)
_OC_RL_CONFIG = (256, 64, 5, 3, 1, 1, 1)

_PX_CG_CUDA = r"""
#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <stdint.h>


// escape correction from the stored original BF16 weight t: its 12-bit decode keeps the sign and low byte and clamps the
// exponent into [base, base + 7]; the exact difference (asserted in prepare) is formed here in FP32
__device__ __forceinline__ float esc_delta(uint32_t t, uint32_t bq) {
  const uint32_t hi = (t >> 8) & 0xFFu, e71 = hi & 0x7Fu;
  const uint32_t dhi = (hi & 0x80u) | (e71 < bq ? bq : bq + 7u);
  return __uint_as_float(t << 16) - __uint_as_float(((dhi << 8) | (t & 0xFFu)) << 16);
}
// ============================================================================ cgemv (m = 1): 12-bit compressed GEMV
// Lossless planes, row-major: L [N][K] low bytes, C [N][K/2] 4-bit codes (sign | exponent offset from base), byte j of
// each 4-byte group g holding codes 8g + j and 8g + j + 4. Exponents outside the 8-value window decode wrong and are
// corrected exactly by a dedicated escape warp from a per-CTA table (entry 0 = count; ((row << 16) | k, delta bits)).
// Every weight and x load is issued before the first FMA; fixed-order reductions (deterministic).
__device__ __forceinline__ uint32_t cg_hib(uint32_t c, uint32_t base4) {
  return ((c & 0x07070707u) + base4) | ((c << 4) & 0x80808080u);
}
template <int ROWS, int NTH, int K>
__global__ void __launch_bounds__(NTH + 32) cgemv_kernel(const uint8_t* __restrict__ L, const uint8_t* __restrict__ C,
    const __nv_bfloat16* __restrict__ x, const int2* __restrict__ etab, int pmax,
    __nv_bfloat16* __restrict__ out, uint32_t base4) {
  constexpr int PER = K / (16 * NTH);
  constexpr int NWARP = NTH / 32;
  static_assert(PER >= 1, "cgemv: K >= 16 NTH");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r0 = blockIdx.x * ROWS;
  __shared__ float red[ROWS][NWARP + 1];
  if (warp == NWARP) {   // escape warp: lane i takes entries 1 + i, 33 + i, ... (entry 0 = count); x[k] * delta per row
    const int2* tb = etab + (size_t)blockIdx.x * pmax;
    int2 mine = make_int2(0, 0);
    if (lane < pmax) mine = __ldg(&tb[lane]);
    const int cnt = __shfl_sync(0xffffffffu, mine.x, 0);
    float ec[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) ec[r] = 0.f;
    for (int i0 = 0; i0 <= cnt; i0 += 32) {
      const int i = i0 + lane;
      int2 en = mine;
      if (i0 > 0) en = (i <= cnt) ? __ldg(&tb[i]) : make_int2(0, 0);
      if (i >= 1 && i <= cnt) {
        const float c = __bfloat162float(x[en.x & 0xFFFF]) * esc_delta((uint32_t)en.y, base4 & 0xFFu);
        const int rl = en.x >> 16;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) ec[r] += (rl == r) ? c : 0.f;
      }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      float v = ec[r];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) red[r][NWARP] = v;
    }
    __syncthreads();
    return;
  }
  uint4 lw[ROWS][PER]; uint2 cw[ROWS][PER]; uint4 xv[PER][2];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int j = 0; j < PER; ++j) {
      const size_t e0 = (size_t)(r0 + r) * K + (size_t)j * 16 * NTH + 16 * tid;
      lw[r][j] = __ldg(reinterpret_cast<const uint4*>(L + e0));
      cw[r][j] = __ldg(reinterpret_cast<const uint2*>(C + e0 / 2));
    }
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const __nv_bfloat16* xp = x + j * 16 * NTH + 16 * tid;
    xv[j][0] = __ldg(reinterpret_cast<const uint4*>(xp));
    xv[j][1] = __ldg(reinterpret_cast<const uint4*>(xp + 8));
  }
  float acc[ROWS];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) acc[r] = 0.f;
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    float xf[16];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv[j][h]);
#pragma unroll
      for (int e = 0; e < 4; ++e) { xf[8 * h + 2 * e] = __uint_as_float(xw[e] << 16); xf[8 * h + 2 * e + 1] = __uint_as_float(xw[e] & 0xFFFF0000u); }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      const uint32_t lws[4] = {lw[r][j].x, lw[r][j].y, lw[r][j].z, lw[r][j].w};
      const uint32_t cws[2] = {cw[r][j].x, cw[r][j].y};
      float v = acc[r];
#pragma unroll
      for (int g = 0; g < 2; ++g) {           // 8-element groups: low bytes lws[2g], lws[2g+1]; codes cws[g]
        const uint32_t ha = cg_hib(cws[g] & 0x0F0F0F0Fu, base4);         // hi bytes of elements 0..3
        const uint32_t hb = cg_hib((cws[g] >> 4) & 0x0F0F0F0Fu, base4);  // hi bytes of elements 4..7
        const uint32_t la = lws[2 * g], lb = lws[2 * g + 1];
        const uint32_t p01 = __byte_perm(la, ha, 0x5140), p23 = __byte_perm(la, ha, 0x7362);
        const uint32_t p45 = __byte_perm(lb, hb, 0x5140), p67 = __byte_perm(lb, hb, 0x7362);
        const float* xg = xf + 8 * g;
        v = fmaf(__uint_as_float(p01 << 16), xg[0], v); v = fmaf(__uint_as_float(p01 & 0xFFFF0000u), xg[1], v);
        v = fmaf(__uint_as_float(p23 << 16), xg[2], v); v = fmaf(__uint_as_float(p23 & 0xFFFF0000u), xg[3], v);
        v = fmaf(__uint_as_float(p45 << 16), xg[4], v); v = fmaf(__uint_as_float(p45 & 0xFFFF0000u), xg[5], v);
        v = fmaf(__uint_as_float(p67 << 16), xg[6], v); v = fmaf(__uint_as_float(p67 & 0xFFFF0000u), xg[7], v);
      }
      acc[r] = v;
    }
  }
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    float v = acc[r];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) red[r][warp] = v;
  }
  __syncthreads();
  if (tid < ROWS) {
    float v = 0.f;
#pragma unroll
    for (int q = 0; q <= NWARP; ++q) v += red[tid][q];
    out[r0 + tid] = __float2bfloat16_rn(v);
  }
}

void cgemv(at::Tensor L, at::Tensor C, at::Tensor x, at::Tensor etab, int64_t pmax, at::Tensor out, int64_t base4,
           int64_t rows, int64_t nth) {
  const int N = out.size(1), K = L.size(1);
  TORCH_CHECK(x.size(0) == 1 && N % rows == 0 && N <= L.size(0), "cgemv: m = 1");
  auto st = at::cuda::getCurrentCUDAStream();
  auto a0 = L.data_ptr<uint8_t>(); auto a1 = C.data_ptr<uint8_t>();
  auto xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  auto tp = reinterpret_cast<const int2*>(etab.data_ptr<int>());
  auto op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  const uint32_t b4 = (uint32_t)base4;
  const int pm = (int)pmax;
  if (K == 8192 && rows == 2 && nth == 256) cgemv_kernel<2, 256, 8192><<<N / 2, 256 + 32, 0, st>>>(a0, a1, xp, tp, pm, op, b4);
  else if (K == 1024 && rows == 2 && nth == 64) cgemv_kernel<2, 64, 1024><<<N / 2, 64 + 32, 0, st>>>(a0, a1, xp, tp, pm, op, b4);
  else if (K == 4096 && rows == 2 && nth == 128) cgemv_kernel<2, 128, 4096><<<N / 2, 128 + 32, 0, st>>>(a0, a1, xp, tp, pm, op, b4);
  else if (K == 8192 && rows == 2 && nth == 512) cgemv_kernel<2, 512, 8192><<<N / 2, 512 + 32, 0, st>>>(a0, a1, xp, tp, pm, op, b4);
  else TORCH_CHECK(false, "cgemv: no instantiation for K=", K, " rows=", rows, " nth=", nth);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

"""
_PX_CG_CPP = "#include <torch/extension.h>\nvoid cgemv(torch::Tensor L, torch::Tensor C, torch::Tensor x, torch::Tensor etab, int64_t pmax, torch::Tensor out, int64_t base4, int64_t rows, int64_t nth);\n"
EXPONENT_WINDOW = 8
EXPONENT_VALUES = 128  # distinct values of BF16 exponent bits 7..1
MAX_ESCAPE_DENOMINATOR = 200
BASE4_REPLICATE = 0x01010101

def _exponent_window(e71):
    """Best EXPONENT_WINDOW-wide window of BF16 exponent bits 7..1 for a matrix.

    Returns (base, offset): ``base`` is the window's lowest exponent, and
    ``offset`` is each weight's exponent clamped into [0, EXPONENT_WINDOW).
    The window is chosen to cover the most weights, so the fewest weights
    need exact correction as escapes.
    """
    hist = torch.bincount(e71.flatten(), minlength=EXPONENT_VALUES)
    win = torch.stack(
        [hist[b:b + EXPONENT_WINDOW].sum() for b in range(EXPONENT_VALUES - EXPONENT_WINDOW + 1)]
    )
    base = int(win.argmax())
    return base, (e71 - base).clamp(0, EXPONENT_WINDOW - 1)


def _escapes(e71, base):
    """Weights whose exponent falls outside [base, base + EXPONENT_WINDOW)."""
    return (e71 < base) | (e71 > base + EXPONENT_WINDOW - 1)


def cg_compress(w, rows_per_cta):
    """Row-major 12-bit planes for cgemv (lossless; escapes corrected exactly from a per-CTA table)."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi, low = bits >> 8, bits & 0xFF
    e71, sign = hi & 0x7F, hi >> 7
    base, o = _exponent_window(e71)
    code = ((sign << 3) | o).to(torch.uint8)
    esc = _escapes(e71, base)
    if int(esc.sum()) > n * k // MAX_ESCAPE_DENOMINATOR:
        return None
    g = code.view(n, k // 8, 8)
    C = (g[:, :, 0:4] | (g[:, :, 4:8] << 4)).reshape(n, k // 2).contiguous()
    L = low.to(torch.uint8).contiguous()
    rows, cols = esc.nonzero(as_tuple=True)          # row-major order
    dec = ((((sign[rows, cols] << 7) | (base + o[rows, cols])) << 8) | low[rows, cols]).to(torch.int16).view(torch.bfloat16).float()
    wtrue = w[rows, cols].float()
    delta = (wtrue - dec).contiguous()
    if not bool(((dec + delta) == wtrue).all()):
        return None
    ncta = n // rows_per_cta
    cta = rows // rows_per_cta
    counts = torch.bincount(cta, minlength=ncta)
    pmax = int(counts.max()) + 1 if rows.numel() else 1
    start = torch.cumsum(counts, 0) - counts
    pos = torch.arange(rows.numel(), device=w.device) - start[cta] + 1
    tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=w.device)
    tab[:, 0, 0] = counts.to(torch.int32)
    tab[cta, pos, 0] = (((rows - cta * rows_per_cta) << 16) | cols).to(torch.int32)
    tab[cta, pos, 1] = bits[rows, cols].to(torch.int32)   # the original BF16 weights; the kernel forms the correction
    return {"L": L, "C": C, "tab": tab.contiguous(), "pmax": pmax, "base4": base * BASE4_REPLICATE}




_PX_CG_EXT = None


def _px_cg_ext():
    global _PX_CG_EXT
    if _PX_CG_EXT is None:
        src = _px_trig(_PX_CG_CUDA, "__nv_bfloat16* __restrict__ out, uint32_t base4) {")
        _PX_CG_EXT = load_inline("px_cg_" + hashlib.sha256(src.encode()).hexdigest()[:12], _PX_CG_CPP, cuda_sources=src,
                                 functions=["cgemv"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
                                 no_implicit_headers=True, verbose=False)
    return _PX_CG_EXT


def _px_prebuild_fns():
    return [_qbig_ext, lambda: _oc_build_olayer([_OC_OL_CONFIG]), lambda: _oc_build_rl([_OC_RL_CONFIG]), _px_cg_ext]


def _px_prepare(weights):
    """routes keyed by f"{layer}{T}": q = qkv, o = o projection, e256 = the sliding T 256 side-stream router split.
    Each route is optional: if building or planning one fails (e.g. a different cuBLASLt on the host), only that key
    is left out and _px_has() sends that shape to the generic path."""
    p = {}

    def add(key, build):
        try:
            p[key] = build()
        except Exception as e:   # noqa: BLE001 - any failure drops this one route, never the layer
            warnings.warn(f"decode layer: route {key} unavailable, using the generic path ({type(e).__name__}: {e})")

    add("q128", lambda: (_qbig_ext(), weights["qkv_gate"].contiguous()))
    add("o128", lambda: (_oc_build_olayer([_OC_OL_CONFIG]), _oc_pack_olayer(weights["o"].contiguous())))
    add("o256", lambda: (_oc_build_rl([_OC_RL_CONFIG]), _oc_rl_pack(weights["o"].contiguous(), 64)))

    def q256():
        lt = _KLargeLt()
        w = weights["qkv_gate"].contiguous()
        e = ("lt", lt, lt.plan("tn", 256, 2304, 8192, _kplan(124, 0, 2)), w)
        lt.workspace = torch.empty(max(lt.required_workspace, 1), device="cuda", dtype=torch.uint8)
        return e
    add("q256", q256)

    try:
        cg = cg_compress(weights["qkv_gate"].contiguous(), 2)
    except Exception:   # noqa: BLE001
        cg = None
    if cg is not None:   # lossless 12-bit planes; else the default path
        add("q1", lambda: ("cg", _px_cg_ext(), cg, 256))
    p["e256"] = True
    return p


def _px_has(state, c, tokens):
    return f"{c}{tokens}" in state["px"]


def _px_run(state, c, x, tokens):
    e = state["px"][f"{c}{tokens}"]
    if e[0] == "lt":
        return e[1].run(x, e[3], 2304, e[2])
    if e[0] == "cg":
        cg = e[2]
        out = torch.empty((1, cg["L"].shape[0]), dtype=torch.bfloat16, device=x.device)
        e[1].cgemv(cg["L"], cg["C"], x, cg["tab"], cg["pmax"], out, cg["base4"], 2, e[3])
        return out
    st = torch.cuda.current_stream().cuda_stream
    if c == "q":
        _k_ctx_bind(x)
        out = torch.empty((tokens, 2304), dtype=torch.bfloat16, device=x.device)
        rc = e[0].qb_launch(0, e[1].data_ptr(), x.data_ptr(), out.data_ptr(), tokens, st, 0, 0)
    else:
        out = torch.empty((tokens, 8192), dtype=torch.bfloat16, device=x.device)
        rc = (e[0].ol_launch if tokens == 128 else e[0].rl_launch)(0, x.data_ptr(), e[1].data_ptr(), out.data_ptr(), tokens, st, 0)
    if rc:
        raise RuntimeError(f"px {c}{tokens} launch failed: {rc}")
    return out


def _prebuild():
    """Compile every extension in parallel (prepare() has 300 s)."""
    from concurrent.futures import ThreadPoolExecutor
    fns = [_ext, _proj_ext, _glue, _p2w_ext, _ot5_ext, _pr12_ext, _pm_ext, *ATTN_EXTENSIONS] + _px_prebuild_fns()
    with ThreadPoolExecutor(len(fns)) as ex:
        for f in [ex.submit(fn) for fn in fns]:
            f.result()

def prepare(weights):
    _prebuild()
    device = weights["qkv_gate"].device
    router = weights["router"]
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, 64, 2, dtype=torch.float, device=device) / 64))
    freqs = torch.einsum("i,j -> ij", torch.arange(ROPE_POSITIONS, dtype=torch.float, device=device), inv_freq)
    moe = _moe_prepare({"w13": weights["w13"], "w13_sf": weights["w13_sf"], "w13_gs": weights["w13_gs"],
                        "w2": weights["w2"], "w2_sf": weights["w2_sf"], "w2_gs": weights["w2_gs"],
                        "post_norm_w": weights["post_expert_norm"]})
    proj = _proj_prepare({name: weights[name] for name in ("qkv_gate", "o", "pooler", "unpooler", "router")})
    p2w = _p2w_prepare({name: weights[name] for name in ("qkv_gate", "o", "pooler", "unpooler", "router")})
    a1, b1 = _residual_coefficients(weights["attn_residual_gate"])
    a2, b2 = _residual_coefficients(weights["ffn_residual_gate"])
    state = {
        "glue": _glue(),
        "proj": proj,
        "p2w": p2w,
        "dense": {name: weights[name].contiguous() for name in ("qkv_gate", "o", "pooler", "unpooler")},
        "router": router.contiguous(),
        "pool_router": torch.cat((weights["pooler"], hi, lo), dim=0).contiguous(),
        "router_bias": weights["router_bias"].float().contiguous(),
        "cos_sin": torch.cat((freqs.cos(), freqs.sin()), dim=-1).contiguous(),
        "o_norm_gate": FusedRMSNormGate(MuseSpark1xRMSNorm(64, eps=RMS_EPS, has_weight=False), True, 64),
        "alpha1": a1, "beta1": b1, "alpha2": a2, "beta2": b2,
        "pre_ffn_w": weights["pre_ffn_norm"].contiguous(),
        "post_ffn_w": weights["post_ffn_norm"].contiguous(),
        "next_pre_attn_w": weights["next_pre_attn_norm"].contiguous(),
        "pre_expert_w": weights["pre_expert_norm"].contiguous(),
        "no_w": torch.zeros((0,), dtype=torch.bfloat16, device=device),
        "no_f": torch.zeros((0,), dtype=torch.float32, device=device),
        "moe": moe,
        "side_stream": torch.cuda.Stream(device),
        "uf_part": torch.zeros((128 * 8 * 4,), dtype=torch.float32, device=device),
        "pss": torch.zeros((32,), dtype=torch.float32, device=device),
        "uf_ctr": torch.zeros((1,), dtype=torch.int32, device=device),
    }
    state["ot5"] = {"ext": _ot5_ext(), "w": _ot5_pack_w64(weights["o"])}
    state["pr12"] = _pr12_prepare(weights)
    state["pm"] = _pm_prepare(state, weights)
    del freqs
    torch.cuda.synchronize()
    state["px"] = _px_prepare(weights)
    torch.cuda.synchronize()
    return state

def _fa3_attention(data, state, qkv):
    """Fallback for page sizes / q_len our attention kernels do not cover: SGLang's own path (FA3 + norm-gate)."""
    cfg = data["config"]
    tokens, hq, hkv, d, window = cfg["tokens"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["window"]
    q8 = torch.empty((tokens, hq, d), dtype=FP8, device=qkv.device)
    state["glue"].qk_prep(qkv, data["positions"], state["cos_sin"], data["cache_loc"], data["k_scale"], data["v_scale"],
                          q8, data["k_cache"], data["v_cache"], 1 if cfg["rope_theta"] else 0, RMS_EPS)
    descale = {}
    if cfg["kv_scale"] != 1.0:
        descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(cfg["batch"], hkv),
                       v_descale=data["v_scale"].reshape(1, 1).expand(cfg["batch"], hkv))
    out = flash_attn_with_kvcache(q=q8, k_cache=data["k_cache"], v_cache=data["v_cache"], page_table=data["page_table"],
                                  cache_seqlens=data["cache_seqlens"], cu_seqlens_q=data["cu_seqlens_q"],
                                  max_seqlen_q=cfg["q_len"], softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"],
                                  causal=True, window_size=(window - 1, 0) if window else (-1, -1),
                                  scheduler_metadata=data["scheduler_metadata"], **descale)
    if isinstance(out, tuple):
        out = out[0]
    gate = qkv[:, hq * d + 2 * hkv * d:]
    return state["o_norm_gate"](out.reshape(tokens, hq * d).to(torch.bfloat16), gate)


# ==== The layer ====
# Device scratch in `state` (p2w epoch counters, attention -1 sentinel workspaces, KL accumulators, MoE icnt / done1 /
# rtab valid bits, ctr / uf_ctr, wcnt / wdone) is self-resetting: each call's consumer kernels return it to its idle
# state before the call ends. It holds only synchronisation state; no data is carried between calls.
def kernel_fn(data, state):
    cfg = data["config"]
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    window = cfg["window"]
    dense, glue, pst, p2 = state["dense"], state["glue"], state["proj"], state["p2w"]
    dev = data["attn_input"].device
    small_m = tokens <= 32
    use = lambda name: small_m and _proj_ours_st(pst, name, tokens)          # our T <= 32 GEMV kernels
    ntw = 128 if tokens <= 128 else 256
    usew = lambda name: 64 < tokens <= 256 and name in P2W_WS_LAYERS and name in P2W_CONFIGS[ntw]   # WS GEMM
    ps = cfg["page_size"]
    pow2_page = ps >= 1 and (ps & (ps - 1)) == 0
    vpdl = pow2_page and length == 8
    dpdl = pow2_page and length == 1

    # ---- qkv projection ----
    if _px_has(state, "q", tokens):
        qkv = _px_run(state, "q", data["attn_input"].contiguous(), tokens)
    elif use("qkv_gate") and _pr12_use(state, "qkv_gate", tokens):
        qkv = _pr12_run(state, "qkv_gate", data["attn_input"].contiguous(), 2304,
                        pdl=0 if window and 9 <= tokens <= 16 else 4)
    elif 33 <= tokens <= 64 and _pr12_use(state, "qkv_gate", tokens):
        qkv = _pr12_run(state, "qkv_gate", data["attn_input"].contiguous(), 2304, pdl=4)
    elif use("qkv_gate"):
        qkv = proj_run_small(pst, "qkv_gate", data["attn_input"], 2304, pdl=4 if vpdl else 0)
    elif usew("qkv_gate"):
        qkv = p2w_run_ws(p2, "qkv_gate", data["attn_input"].contiguous(), 2304)
    else:
        qkv = _gemm(data["attn_input"], dense["qkv_gate"])

    # ---- attention (writes the new K / V into the cache) ----
    k_cache, v_cache = data["k_cache"], data["v_cache"]
    akw = dict(batch=batch, q_len=length, num_q_heads=hq, num_kv_heads=hkv, page_size=ps, window=window,
               rope_theta=cfg["rope_theta"], qk_scale_factor=cfg["qk_scale_factor"], sm_scale=cfg["sm_scale"])
    aargs = (qkv, data["seq_lens"], data["cache_loc"], data["page_table"], k_cache, v_cache, data["k_scale"],
             data["v_scale"])
    o = _kl_run(data, cfg, qkv, k_cache, v_cache)
    if o is not None:
        pass
    elif dpdl:
        o = attn_decode(*aargs, **akw, pdl=True)
    elif vpdl:
        o = attn_verify(*aargs, **akw, pdl=True)
    else:   # other page sizes / q_len: FA3, as SGLang
        o = _fa3_attention(data, state, qkv)

    # ---- o projection ----
    fbt = False
    if _px_has(state, "o", tokens):
        attn_output = _px_run(state, "o", o.contiguous(), tokens)
    elif use("o") and _ot5_use(state, tokens, bool(window)):
        # pdl 5 = also trigger the next kernel early (wins on sliding decode; T 2..8 and verify lose)
        fbt = (tokens <= ROUTER_FP32_MAX_TOKENS and tokens <= 1 and small_m and use("pooler")
               and proj_use_xs(pst, "pooler", tokens) and tokens <= BOUNDARY_CLUSTER_MAX)
        if fbt:   # (fused attention boundary) ot leaves row partials; router_kb rebuilds stream1 / h
            fbuf = torch.empty((128 * 8 * 4,), dtype=torch.float32, device=dev)
            fb = (data["stream"], state["alpha1"], state["beta1"], fbuf)
        attn_output = _ot5_run(state, o.contiguous(), HIDDEN,
                               pdl=5 if False or (window and (tokens == 1 or (length == 1 and 9 <= tokens <= 32))) else 1,
                               fb=fb if fbt else None)
    elif 33 <= tokens <= 48 and _ot5_use(state, tokens, bool(window)):
        attn_output = _ot5_run(state, o.contiguous(), HIDDEN, pdl=1)
    elif use("o"):
        attn_output = proj_run_small(pst, "o", o, HIDDEN, pdl=True)
    elif usew("o"):
        attn_output = p2w_run_ws(p2, "o", o.contiguous(), HIDDEN, pdl=True)
    else:
        attn_output = _gemm(o, dense["o"])

    # ---- attention residual + pre-FFN norm ----
    small = tokens <= ROUTER_FP32_MAX_TOKENS
    nd, nf = state["no_w"], state["no_f"]
    stream1 = torch.empty((tokens, HIDDEN), dtype=torch.float32, device=dev)
    h = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=dev)
    h32 = torch.empty((tokens if small else 0, HIDDEN), dtype=torch.float32, device=dev)   # FP32 router input
    # disc: above BOUNDARY_CLUSTER_MAX tokens, the boundary discards (L2) the dead qkv / o rows
    disc = tokens > BOUNDARY_CLUSTER_MAX
    hd = h if disc else nd
    # pnf: the pooler kernel applies the pre-expert RMS norm itself, from row sums of squares the boundary leaves in pss
    # T 2..8 too (1420/1422): the xs pooler (nt 1, same NRM instance as T = 1) folds the norm, so pnorm's kernel and hop go
    pnf = (small_m and use("pooler")
           and (_pr12_use(state, "pooler", tokens) or (tokens <= 8 and proj_use_xs(pst, "pooler", tokens))))
    pss = state["pss"][:tokens] if pnf else nf
    # (1491) T > 32: deferred stream1 (the FFN boundary recomputes it from s, a and the row factor r1)
    dfs = disc and attn_output.is_contiguous() and attn_output.shape[1] == HIDDEN
    r1v = torch.empty((tokens,), dtype=torch.float32, device=dev) if dfs else None
    if fbt:
        assert pnf and small and not disc and not dfs
    if not fbt:
     glue.boundary(attn_output, HIDDEN, data["stream"], nd, state["alpha1"], state["beta1"], state["pre_ffn_w"],
                  stream1, h, nd, h32, POST_NORM_EPS, RMS_EPS, BOUNDARY_CLUSTER_MAX,
                  qkv if disc and qkv.is_contiguous() else nd, o if disc and o.is_contiguous() else nd,
                  int(disc and not dfs), r1v if dfs else pss)

    # ---- router + pooler (+ pre-expert norm); the router runs on the side stream where it can overlap ----
    topk_ids = torch.empty((tokens, TOP_K), dtype=torch.int32, device=dev)
    local_ids = torch.empty((tokens, TOP_K), dtype=torch.int32, device=dev)
    topk_weights = torch.empty((tokens, TOP_K), dtype=torch.float32, device=dev)
    x = torch.empty((tokens, D_EXPERT), dtype=torch.bfloat16, device=dev)
    main_stream, side_stream = torch.cuda.current_stream(), state["side_stream"]
    route_args = (state["router_bias"], data["local_start"])
    wsb = _wsf_bufs(state, tokens, dev) if 40 < tokens <= 256 else None   # T 41..256: MoE fed by the router kernels
    if wsb is not None and (tokens <= 128 or (window and _px_has(state, "e", tokens))):
        # T 65..128 and sliding T 256: router GEMM + routing on the side stream, pooler on the main stream
        side_stream.wait_stream(main_stream)
        with torch.cuda.stream(side_stream):
            logits = p2w_run_ws(p2, "router", h, N_EXPERTS, pdl=False, cfg=ERW_RCFG[ntw])
            glue.route_w(logits, *route_args, topk_ids, local_ids, topk_weights, ROUTER_MULTIPLIER, ROUTE_EPS,
                         int(disc), *wsb["args"])
        expert_input = p2w_run_ws(p2, "pooler", h, D_EXPERT, pdl=True, cfg=ERW_PCFG[ntw])
        main_stream.wait_stream(side_stream)
        glue.nscat_w(expert_input, state["pre_expert_w"], RMS_EPS, hd, int(disc), *wsb["args"])
    elif tokens >= 33:
        # one cuBLAS GEMM for pooler + router (hi + lo), then fused routing + norm
        comb = torch.mm(h, state["pool_router"].t(), out_dtype=torch.float32)
        if wsb is not None:
            glue.route_norm_comb_w(comb, *route_args, state["pre_expert_w"], topk_ids, local_ids, topk_weights,
                                   ROUTER_MULTIPLIER, ROUTE_EPS, RMS_EPS, hd, int(disc), *wsb["args"])
        else:
            glue.route_norm_comb(comb, *route_args, state["pre_expert_w"], topk_ids, local_ids, topk_weights, x,
                                 ROUTER_MULTIPLIER, ROUTE_EPS, RMS_EPS, hd, int(disc))
    else:
        if small:   # T <= 8: FP32 router (8 K-slice partials, summed by route_k)
            logits = torch.empty((8, tokens, N_EXPERTS), dtype=torch.float32, device=dev)
            if fbt:
                glue.router_kb(state["router"], logits, attn_output, fbuf, data["stream"], state["alpha1"], state["beta1"],
                               state["pre_ffn_w"], stream1, h, pss, POST_NORM_EPS, RMS_EPS)
            else:
                glue.router_kx(h32, state["router"], logits)
        else:
            logits = proj_run_small(pst, "router", h, N_EXPERTS, pdl=5)
        side_stream.wait_stream(main_stream)
        with torch.cuda.stream(side_stream):
            glue.route_k(logits, *route_args, topk_ids, local_ids, topk_weights, ROUTER_MULTIPLIER, ROUTE_EPS)
        nrm = (state["pre_expert_w"], pss) if pnf else None
        if _pr12_use(state, "pooler", tokens):
            expert_input = _pr12_run(state, "pooler", h, D_EXPERT, pdl=7, nrm=nrm)
        else:
            expert_input = proj_run_small(pst, "pooler", h, D_EXPERT, pdl=1 if fbt else 3 | (4 if pnf and tokens > 1 else 0), nrm=nrm)
        if not pnf:
            glue.pnorm(expert_input, state["pre_expert_w"], x, RMS_EPS)
        main_stream.wait_stream(side_stream)

    # ---- MoE ----
    trig1 = 6 if tokens == 1 else 1   # 6: the T = 1 MoE leaves FP32 partials for unpool_ffn_y
    if wsb is not None:
        expert_output = _moe_ws_pre(state["moe"], wsb, topk_weights, tokens, dev)
    else:
        expert_output = _moe_kernel_fn({"hidden_states": expert_input if pnf else x, "topk_ids": local_ids,
                                        "topk_weights": topk_weights, "config": _MOE_CFG, "rss": pss if pnf else None,
                                        "trig1": trig1}, state["moe"])

    # ---- unpooler + FFN residual + next layer's pre-attention norm ----
    stream2 = torch.empty((tokens, HIDDEN), dtype=torch.float32, device=dev)
    hidden = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=dev)
    if tokens == 1:
        ms = state["moe"]
        glue.unpool_ffn_y(ms["y32n"], ms["ctr"], local_ids, topk_weights, ms["nw"], min(int(ms["sms"]), 128),
                          int(ms["ne"]), 1e-8, 0, dense["unpooler"], stream1, state["post_ffn_w"], state["alpha2"],
                          state["beta2"], state["next_pre_attn_w"], stream2, hidden, state["uf_part"], state["uf_ctr"],
                          POST_NORM_EPS, RMS_EPS)
        return hidden, stream2, topk_ids
    width = UNPOOL_SLICE if tokens <= SLICED_UNPOOL_MAX_TOKENS else HIDDEN
    if use("unpooler") and _pr12_use(state, "unpooler", tokens):
        unpooled = _pr12_run(state, "unpooler", expert_output.contiguous(), width, pdl=5)
    elif 33 <= tokens <= 64 and _pr12_use(state, "unpooler", tokens):
        unpooled = _pr12_run(state, "unpooler", expert_output.contiguous(), width, pdl=5)
    elif use("unpooler"):
        unpooled = proj_run_small(pst, "unpooler", expert_output, width, pdl=True)
    elif _pm_use(state, tokens):
        unpooled = _pm_run(state, expert_output.contiguous(), HIDDEN, pdl=5)
    elif 128 < tokens <= 176 and state["pm"] is not None:   # two pm passes (pm takes m <= 128); WS256 wins above
        unpooled = _pm_run2(state, expert_output.contiguous(), HIDDEN)
    elif usew("unpooler"):
        unpooled = p2w_run_ws(p2, "unpooler", expert_output.contiguous(), HIDDEN, pdl=True, etrig=True)
    else:
        unpooled = _gemm(expert_output, dense["unpooler"])
    if dfs and width == HIDDEN and unpooled.is_contiguous():
        glue.boundary_def(unpooled, width, attn_output, data["stream"], state["alpha1"], state["beta1"], r1v,
                          state["post_ffn_w"], state["alpha2"], state["beta2"], state["next_pre_attn_w"], stream2, hidden,
                          POST_NORM_EPS, RMS_EPS, 1)
        return hidden, stream2, topk_ids
    if dfs:
        raise RuntimeError("deferred stream1 needs the full-width unpooler")
    glue.boundary(unpooled, width, stream1, state["post_ffn_w"], state["alpha2"], state["beta2"],
                  state["next_pre_attn_w"], stream2, hidden, nd, nf, POST_NORM_EPS, RMS_EPS, BOUNDARY_CLUSTER_MAX,
                  nd, nd, 0, nf)
    return hidden, stream2, topk_ids
