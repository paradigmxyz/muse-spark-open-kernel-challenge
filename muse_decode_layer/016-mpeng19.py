# okc: problem=muse_decode_layer
"""SGLang's decoder layer for Muse Spark Open, as one H200 runs it under TP8/EP8, at SGLang commit
a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f (MuseSpark1xDecoderLayer.forward), with the same modules
except where noted:

  qkv_gate projection              bf16_gemm_dispatch (cuBLAS on H200)
  FusedQKNorm (Triton)             per-head RMSNorm of q and k, with interleaved RoPE on sliding layers
  cache store, q to FP8            store_cache JIT kernel at the step's rows
  flash_attn_with_kvcache (FA3)    paged, causal, window (2047, 0) on sliding layers
  FusedRMSNormGate (JIT)           per-head output norm x sigmoid(gate)
  o projection                     bf16_gemm_dispatch; then the all-reduce (identity here)
  FusedPostNormResidualPreNorm     post-attention norm + residual gate + pre-FFN norm (JIT)
  pooler + router                  one GEMM, FP32 out: pooler rows and the router's BF16 hi/lo split
  pre-expert norm + logits         one Triton kernel
  FusedMuseSparkRouting (JIT)      sigmoid, biased top-8, renormalize
  experts                          up to MOE_MMA_MAX_TOKENS: our NVFP4 W4A16 grouped mma.sync GEMMs
                                   (route lists on device, SwiGLU fused, fp32 y, norm + weighted sum);
                                   above: moe_align_block_size + Marlin as SGLang
  unpooler                         up to 8 tokens, this GPU's 1/8 slice, else the whole weight
  FusedPostNormResidualPreNorm     post-FFN norm + residual gate + next layer's pre-attention norm"""

from typing import TypedDict

import threading
import types
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from sgl_kernel.flash_attn import flash_attn_with_kvcache
from sgl_kernel.scalar_type import scalar_types
from torch import nn
from torch.utils.cpp_extension import load_inline

from sglang.kernels.ops.activation.activation import silu_and_mul
from sglang.kernels.ops.kvcache.kvcache import store_cache
from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
from sglang.kernels.ops.muse_spark_v12.fused_muse_spark_routing import FusedMuseSparkRouting
from sglang.kernels.ops.muse_spark_v12.fused_norm_gate import FusedRMSNormGate
from sglang.kernels.ops.muse_spark_v12.fused_norm_residual import FusedPostNormResidualPreNorm
from sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton import (
    fused_post_expert_norm_weighted_sum,
)
from sglang.kernels.ops.muse_spark_v12.fused_qk_norm import FusedQKNorm
from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
from sglang.srt.layers.muse_spark_layers import (
    MuseSpark1xNormPreservingResidualConnection,
    MuseSpark1xRMSNorm,
    MuseSpark1xRMSNormWithInputScale,
)
from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl

# One lock per extension: prepare() compiles the extensions on a thread pool while it packs the weights, and a
# packer that needs one waits here for its build instead of starting a second one.
_BUILD_LOCKS = {}


def _build_lock(key):
    return _BUILD_LOCKS.setdefault(key, threading.Lock())


class Weights(TypedDict):
    qkv_gate: torch.Tensor            # bfloat16 [2304, 8192]: q 16x64, k 2x64, v 2x64, output gate 16x64
    o: torch.Tensor                   # bfloat16 [8192, 1024]
    attn_residual_gate: torch.Tensor  # bfloat16 [8192], the post-attention residual gate's weight
    pre_ffn_norm: torch.Tensor        # bfloat16 [8192] (applied as 1 + w)
    router: torch.Tensor              # float32 [256, 8192]
    router_bias: torch.Tensor         # float32 [256], added to the scores only to choose experts
    pooler: torch.Tensor              # bfloat16 [4096, 8192]
    pre_expert_norm: torch.Tensor     # bfloat16 [4096] (applied as 1 + w)
    w13: torch.Tensor                 # uint8 [32, 8192, 2048]: this GPU's experts, gate then up rows, packed E2M1
    w13_sf: torch.Tensor              # float8_e4m3fn [32, 8192, 256]
    w13_gs: torch.Tensor              # float32 [32]
    w2: torch.Tensor                  # uint8 [32, 4096, 2048]
    w2_sf: torch.Tensor               # float8_e4m3fn [32, 4096, 256]
    w2_gs: torch.Tensor               # float32 [32]
    post_expert_norm: torch.Tensor    # bfloat16 [4096] (applied as 1 + w, before normalizing)
    unpooler: torch.Tensor            # bfloat16 [8192, 4096]; up to 8 tokens only rows 0-1023 (this GPU's slice)
    post_ffn_norm: torch.Tensor       # bfloat16 [8192] (applied as 1 + w, before normalizing)
    ffn_residual_gate: torch.Tensor   # bfloat16 [8192]
    next_pre_attn_norm: torch.Tensor  # bfloat16 [8192], the next layer's input norm (applied as 1 + w)


class Config(TypedDict):
    batch: int            # B sequences
    q_len: int            # L: 1 for decode, 8 for a verify block (causal inside it); 200-16384 on muse_prefill_layer
    tokens: int           # T = B * L, request-major
    hidden: int           # 8192
    num_q_heads: int      # 16 per GPU under TP8
    num_kv_heads: int     # 2
    head_dim: int         # 64
    page_size: int        # 1 in the scored cases (as SGLang serves Muse on H200), 64 in some tests
    window: int           # 2048 on sliding-window layers (a token and the 2,047 before it); 0 = all
    rope_theta: float     # 500000 on sliding-window layers (interleaved RoPE); 0 = no RoPE
    qk_scale_factor: float
    sm_scale: float       # 1/8
    kv_scale: float       # the cache scales' value: 1 in the scored cases (SGLang leaves them unset)
    n_experts: int        # 256
    top_k: int            # 8
    local_experts: int    # 32: this GPU computes experts local_start .. local_start + 31


class Inputs(TypedDict):
    stream: torch.Tensor      # float32 [T, 8192], the residual stream
    attn_input: torch.Tensor  # bfloat16 [T, 8192], the normalized stream (the previous layer's boundary wrote it)
    k_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, 2, 64], written in place
    v_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, 2, 64], written in place
    positions: torch.Tensor   # int64 [T], each new token's position
    cache_loc: torch.Tensor   # int64 [T], each new token's flat cache row
    cache_seqlens: torch.Tensor  # int32 [B], seq_lens + L
    cu_seqlens_q: torch.Tensor   # int32 [B+1], 0, L, 2L, ...
    scheduler_metadata: torch.Tensor | None  # int32, FA3's tile schedule on full-attention decode steps
    k_scale: torch.Tensor     # float32 [], key = e4m3 * k_scale
    v_scale: torch.Tensor     # float32 []
    page_table: torch.Tensor  # int32 [B, max_pages], physical page of each logical page (-1 unused)
    seq_lens: torch.Tensor    # int32 [B], cached tokens per request; the block starts at this position
    local_start: torch.Tensor # int32 [1], this GPU's first expert (a multiple of 32; its weights are w13[0], ...)
    config: Config


HIDDEN = 8192
RMS_EPS = 1e-5
POST_NORM_EPS = 1e-8
FP8 = torch.float8_e4m3fn
N_EXPERTS = 256
TOP_K = 8
LOCAL_EXPERTS = 32
D_EXPERT = 4096
# MuseSpark1xRouter switches to the split BF16 GEMMs above this many tokens.
ROUTER_FP32_MAX_TOKENS = 8
# Up to this many tokens the unpooler runs on this GPU's slice and is all-gathered.
SLICED_UNPOOL_MAX_TOKENS = 8
UNPOOL_SLICE = HIDDEN // 8
ATOMIC = False
# (max mean routes per local expert, Marlin block_size_m)
BSM_TABLE = ((4, 8), (80, 16), (160, 32), (1 << 30, 48))
ROPE_POSITIONS = 1 << 21
ROPE_THETA = 500_000.0
# Up to this many tokens the experts run on our grouped mma.sync kernels instead of Marlin.
MOE_MMA_MAX_TOKENS = 256
ROUTER_MULTIPLIER = 0.1767766952966369
# Up to this many tokens they run on the GEMV kernels (natural K order, all SMs streaming).
GEMV_MAX_TOKENS = 256
WG_MIN_TOKENS = 64# from here to GEMV_MAX_TOKENS the experts run on the wgmma kernels
# From this many tokens the wgmma experts' w13 and w2 run in one launch (moe_wgf_kernel). Below, with few
# heavy experts (6-7 at 64-80 tokens), the two-kernel path measured 11-16 us faster.
WG_FUSED_MIN_TOKENS = 128


CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define KD 4096

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t bmul(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(0u), "r"(sel));
  return d;
}
// p = [b0, 0, b1, 0]: two E4M3 block scales (non-negative) -> bf16x2 of (value * 2^118), exactly.
// (b & 0x7F) << 4 is a bf16 of value * 2^-120 (subnormal E4M3 included), then * 2^127 * 2^111.
__device__ __forceinline__ uint32_t scale_pair(uint32_t p) {
  uint32_t s = (p & 0x007F007Fu) << 4;
  s = bmul(s, 0x7F007F00u);
  return bmul(s, 0x77007700u);
}
// 8 E2M1 codes -> A fragment (bf16 = e2m1 * 2^-126, then * scale), result = e2m1 * scale * 2^-8.
__device__ __forceinline__ void dequant(uint32_t q, uint32_t sg, uint32_t sh, uint32_t* a) {
  const uint32_t M = 0x01C001C0u, S = 0x80008000u;
  a[0] = bmul(((q << 6) & M) | ((q << 12) & S), sg);
  a[1] = bmul(((q << 2) & M) | ((q << 8) & S), sh);
  a[2] = bmul(((q >> 2) & M) | ((q << 4) & S), sg);
  a[3] = bmul(((q >> 6) & M) | (q & S), sh);
}
__device__ __forceinline__ int kpos(int k) { return (k & ~31) | ((k & 15) << 1) | ((k >> 4) & 1); }

// One block: per-expert route lists (perm: compact position -> route t*8+slot) and items of <= tt tokens.
__global__ void route_kernel(const int* __restrict__ ids, int R, const int* __restrict__ lstart_ptr, int tt,
                             int max_items, int4* __restrict__ items, int* __restrict__ perm) {
  __shared__ int cnt[32], start[32], fill[32];
  const int tid = threadIdx.x;
  // Launched programmatically: wait for the routing kernel's ids, then let gemm1 launch early.
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" ::);
  const int lstart = *lstart_ptr;
  if (tid < 32) { cnt[tid] = 0; fill[tid] = 0; }
  __syncthreads();
  for (int r = tid; r < R; r += blockDim.x) {
    const unsigned e = (unsigned)(ids[r] - lstart);
    if (e < 32u) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  if (tid == 0) {
    int s = 0, it = 0;
    for (int e = 0; e < 32; ++e) {
      start[e] = s;
      const int c = cnt[e];
      for (int p = 0; p < c; p += tt) items[it++] = make_int4(e, s + p, min(tt, c - p), 0);
      s += c;
    }
    for (; it < max_items; ++it) items[it] = make_int4(0, 0, 0, 0);
  }
  __syncthreads();
  for (int r = tid; r < R; r += blockDim.x) {
    const unsigned e = (unsigned)(ids[r] - lstart);
    if (e < 32u) perm[start[e] + atomicAdd(&fill[e], 1)] = r;
  }
}

// MODE 1: out = bf16 inter[pos][kpos(f)] = silu(gate) * up.  MODE 2: out = fp32 y[route][f].
// CTA: 4 warps x 2 row tiles of 16 = 128 weight rows, all K, up to TT tokens of one expert.
template <int MODE, int TT, int STAGES>
__global__ void __launch_bounds__(128) moe_gemm_kernel(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ gsc,
    const int4* __restrict__ items, const int* __restrict__ perm, const __nv_bfloat16* __restrict__ X,
    void* __restrict__ out, int tiles_per_expert) {
  constexpr int BK = 128, NKS = KD / BK, KG = KD / 64;
  constexpr int W_ST = 8192, S_ST = 1024, X_ST = TT * 256, ST = W_ST + S_ST + X_ST;
  extern __shared__ __align__(128) uint8_t smem[];
  __shared__ const __nv_bfloat16* xrow[TT];

  const int4 it = items[blockIdx.y];
  const int ntok = it.z;
  if (ntok == 0) return;
  const int e = it.x, p0 = it.y, rb = blockIdx.x;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid < TT) {
    int row = 0;
    if (tid < ntok) row = (MODE == 1) ? (perm[p0 + tid] >> 3) : (p0 + tid);
    xrow[tid] = X + (size_t)row * KD;
  }
  __syncthreads();
  const uint8_t* Wb = W + ((size_t)e * tiles_per_expert + rb * 8) * KG * 512;
  const uint8_t* Sb = S + ((size_t)e * tiles_per_expert + rb * 8) * KG * 64;
  const uint32_t sbase = smem_u32(smem);

  auto load_stage = [&](int ks, int slot) {
    const uint32_t st = sbase + slot * ST;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = tid + i * 128, ch = idx >> 5, o = idx & 31;
      cp_async16(st + ch * 512 + o * 16, Wb + ((size_t)(ch >> 1) * KG + ks * 2 + (ch & 1)) * 512 + o * 16);
    }
    if (tid < 64) {
      const int ch = tid >> 2, o = tid & 3;
      cp_async16(st + W_ST + ch * 64 + o * 16, Sb + ((size_t)(ch >> 1) * KG + ks * 2 + (ch & 1)) * 64 + o * 16);
    }
#pragma unroll
    for (int i = 0; i < (TT * 16 + 127) / 128; ++i) {
      const int idx = tid + i * 128;
      if (idx < TT * 16) {
        const int row = idx >> 4, c = idx & 15;
        if (row < ntok) cp_async16(st + W_ST + S_ST + row * 256 + ((c ^ (row & 7)) << 4), xrow[row] + ks * BK + c * 8);
      }
    }
  };

  float acc[2][TT / 8][4];
#pragma unroll
  for (int a = 0; a < 2; ++a)
#pragma unroll
    for (int b = 0; b < TT / 8; ++b)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.f;
  const int ntiles = (ntok + 7) >> 3;

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) { load_stage(s, s); cp_async_commit(); }

  for (int ks = 0; ks < NKS; ++ks) {
    cp_async_wait<STAGES - 2>();
    __syncthreads();
    {
      const int nk = ks + STAGES - 1;
      if (nk < NKS) load_stage(nk, nk % STAGES);
      cp_async_commit();
    }
    const int slot = ks % STAGES;
    const uint8_t* st = smem + slot * ST;
    const uint32_t xs = sbase + slot * ST + W_ST + S_ST;
#pragma unroll
    for (int kgl = 0; kgl < 2; ++kgl) {
      uint32_t a[2][4][4];
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const int ch = (warp * 2 + mt) * 2 + kgl;
        const uint4 q = *reinterpret_cast<const uint4*>(st + ch * 512 + lane * 16);
        const uint2 sc = *reinterpret_cast<const uint2*>(st + W_ST + ch * 64 + (lane >> 2) * 8);
        const uint32_t g01 = scale_pair(prmt(sc.x, 0x4140)), g23 = scale_pair(prmt(sc.x, 0x4342));
        const uint32_t h01 = scale_pair(prmt(sc.y, 0x4140)), h23 = scale_pair(prmt(sc.y, 0x4342));
        dequant(q.x, g01, h01, a[mt][0]);
        dequant(q.y, g01, h01, a[mt][1]);
        dequant(q.z, g23, h23, a[mt][2]);
        dequant(q.w, g23, h23, a[mt][3]);
      }
#pragma unroll
      for (int nt = 0; nt < TT / 8; ++nt) {
        if (nt < ntiles) {
#pragma unroll
          for (int jj = 0; jj < 2; ++jj) {
            const int row = nt * 8 + (lane & 7);
            const int c = kgl * 8 + jj * 4 + (lane >> 3);
            uint32_t b0, b1, b2, b3;
            ldsm_x4(b0, b1, b2, b3, xs + row * 256 + ((c ^ (row & 7)) << 4));
            mma16816(acc[0][nt], a[0][2 * jj], b0, b1);
            mma16816(acc[1][nt], a[1][2 * jj], b0, b1);
            mma16816(acc[0][nt], a[0][2 * jj + 1], b2, b3);
            mma16816(acc[1][nt], a[1][2 * jj + 1], b2, b3);
          }
        }
      }
    }
  }
  cp_async_wait<0>();

  const float gs = gsc[e];
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const int T = rb * 8 + warp * 2 + mt;
#pragma unroll
    for (int nt = 0; nt < TT / 8; ++nt) {
      if (nt < ntiles) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int n = nt * 8 + 2 * t + h;
          if (n < ntok) {
            if (MODE == 1) {
              const float gt = acc[mt][nt][h] * gs, up = acc[mt][nt][2 + h] * gs;
              const float v = __fdividef(gt, 1.f + __expf(-gt)) * up;
              reinterpret_cast<__nv_bfloat16*>(out)[(size_t)(p0 + n) * KD + kpos(8 * T + g)] = __float2bfloat16(v);
            } else {
              float* y = reinterpret_cast<float*>(out) + (size_t)perm[p0 + n] * KD + 16 * T + g;
              y[0] = acc[mt][nt][h] * gs;
              y[8] = acc[mt][nt][2 + h] * gs;
            }
          }
        }
      }
    }
  }
}

template <int MODE, int TT>
static void launch_gemm(torch::Tensor W, torch::Tensor S, torch::Tensor gs, torch::Tensor items, torch::Tensor perm,
                        torch::Tensor X, torch::Tensor out, int tiles) {
  constexpr int STAGES = 4;
  constexpr int SMEM = STAGES * (8192 + 1024 + TT * 256);
  auto kern = moe_gemm_kernel<MODE, TT, STAGES>;
  static bool init = false;
  if (!init) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM); init = true; }
  dim3 grid(tiles / 8, items.size(0));
  kern<<<grid, 128, SMEM, at::cuda::getCurrentCUDAStream()>>>(
      W.data_ptr<uint8_t>(), S.data_ptr<uint8_t>(), gs.data_ptr<float>(),
      reinterpret_cast<const int4*>(items.data_ptr<int>()), perm.data_ptr<int>(),
      reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()), out.data_ptr(), tiles);
}

__device__ __forceinline__ uint4 ld_stream(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

// GEMV layout: each 16-bit half kl of word j holds one code of each pair (kh*2 + rh), its bits
// (sign, e1, e0, m) placed so that pair 0 sits at (15, 8, 7, 6) already, pairs 1 and 2 three and six
// bits lower, and pair 3 at (14, 11, 10, 13). Result = e2m1 * scale * 2^-8, as dequant().
__device__ __forceinline__ void dequant_gemv(uint32_t q, uint32_t sg, uint32_t sh, uint32_t* a) {
  const uint32_t T = 0x81C081C0u;
  a[0] = bmul(q & T, sg);
  a[1] = bmul((q << 3) & T, sh);
  a[2] = bmul((q << 6) & T, sg);
  a[3] = bmul(((q << 1) & 0x80008000u) | ((q >> 3) & 0x01800180u) | ((q >> 7) & 0x00400040u), sh);
}

// GEMV kernels: lane (g, t) of a tile's 64-wide chunk holds rows g and g+8 at
// k = 16t + 4j + 2kh + kl (word j), so its 16 codes per row are one scale
// block and the activations stay in natural K order. CTA = 8 warps on 32 weight rows (two m16 tiles)
// of one expert; warp w takes K [512w, 512w + 512), with all its weight and scale bytes loaded up
// front. Partial sums reduce through shared memory.
// MODE 1: inter[pos][i] = silu(gate) * up (bf16; tiles interleave 8 gate and 8 up rows).
// MODE 2: y[route][n] fp32.
// 4 CTAs per SM at 8 tokens (64 registers), 3 at 16, 2 at 32.
template <int MODE, int TT>
__global__ void __launch_bounds__(256, TT == 8 ? 4 : TT == 16 ? 3 : 2) moe_gemv_kernel(
    const uint4* __restrict__ W, const uint4* __restrict__ S, const float* __restrict__ gsc,
    const int4* __restrict__ items, const int* __restrict__ perm, const __nv_bfloat16* __restrict__ X,
    void* __restrict__ out, int tiles) {
  constexpr int NT = TT / 8;
  __shared__ float red[8][2][NT][4][32];
  // Programmatic dependent launch: the items are ready before the previous kernel (gemm1) runs,
  // so MODE 2 streams its weights while gemm1 drains, and waits only before reading its output.
  if (MODE == 1) asm volatile("griddepcontrol.wait;\n" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" ::);
  const int4 it = items[blockIdx.y];
  const int ntok = it.z;
  if (ntok == 0) return;
  const int e = it.x, p0 = it.y, u = blockIdx.x;
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const size_t tile0 = (size_t)e * tiles + 2 * u;

  uint4 wq[2][8];
  const uint4* wp = W + (tile0 * 64 + 8 * w) * 32 + lane;
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int c = 0; c < 8; ++c) wq[mt][c] = ld_stream(wp + (size_t)mt * 64 * 32 + c * 32);
  uint4 sq[2];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) sq[mt] = ld_stream(S + ((tile0 + mt) * 8 + w) * 32 + lane);

  if (MODE == 2) asm volatile("griddepcontrol.wait;\n" ::: "memory");
  const int ntiles = (ntok + 7) >> 3;
  const __nv_bfloat16* xr[NT];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    const int n = min(nt * 8 + g, ntok - 1);
    const int row = (MODE == 1) ? (perm[p0 + n] >> 3) : (p0 + n);
    xr[nt] = X + (size_t)row * KD + 512 * w + 16 * t;
  }

  float acc[2][NT][4];
#pragma unroll
  for (int a = 0; a < 2; ++a)
#pragma unroll
    for (int b = 0; b < NT; ++b)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.f;

#pragma unroll
  for (int c = 0; c < 8; ++c) {
    uint32_t a[2][4][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const uint32_t sw = (c >> 1) == 0 ? sq[mt].x : (c >> 1) == 1 ? sq[mt].y : (c >> 1) == 2 ? sq[mt].z : sq[mt].w;
      const uint32_t sg = scale_pair(prmt(sw, (c & 1) ? 0x4242 : 0x4040));
      const uint32_t sh = scale_pair(prmt(sw, (c & 1) ? 0x4343 : 0x4141));
      dequant_gemv(wq[mt][c].x, sg, sh, a[mt][0]);
      dequant_gemv(wq[mt][c].y, sg, sh, a[mt][1]);
      dequant_gemv(wq[mt][c].z, sg, sh, a[mt][2]);
      dequant_gemv(wq[mt][c].w, sg, sh, a[mt][3]);
    }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      if (nt < ntiles) {
        const uint4 b01 = __ldg(reinterpret_cast<const uint4*>(xr[nt] + c * 64));
        const uint4 b23 = __ldg(reinterpret_cast<const uint4*>(xr[nt] + c * 64 + 8));
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          mma16816(acc[mt][nt], a[mt][0], b01.x, b01.y);
          mma16816(acc[mt][nt], a[mt][1], b01.z, b01.w);
          mma16816(acc[mt][nt], a[mt][2], b23.x, b23.y);
          mma16816(acc[mt][nt], a[mt][3], b23.z, b23.w);
        }
      }
    }
  }
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
      if (nt < ntiles)
#pragma unroll
        for (int i = 0; i < 4; ++i) red[w][mt][nt][i][lane] = acc[mt][nt][i];
  __syncthreads();

  const float gs = gsc[e];
  // One (mt, nt, h, lane) per step: the gate/up (MODE 1) or two rows (MODE 2) of one token.
  for (int idx = tid; idx < 2 * ntiles * 2 * 32; idx += 256) {
    const int ln = idx & 31, h = (idx >> 5) & 1, nt = (idx >> 6) % ntiles, mt = (idx >> 6) / ntiles;
    const int n = nt * 8 + 2 * (ln & 3) + h;
    if (n >= ntok) continue;
    float v0 = 0.f, v1 = 0.f;
#pragma unroll
    for (int ww = 0; ww < 8; ++ww) { v0 += red[ww][mt][nt][h][ln]; v1 += red[ww][mt][nt][2 + h][ln]; }
    v0 *= gs; v1 *= gs;
    const int gg = ln >> 2;
    if (MODE == 1) {
      const float v = v0 / (1.f + __expf(-v0)) * v1;
      reinterpret_cast<__nv_bfloat16*>(out)[(size_t)(p0 + n) * KD + (2 * u + mt) * 8 + gg] = __float2bfloat16(v);
    } else {
      float* y = reinterpret_cast<float*>(out) + (size_t)perm[p0 + n] * KD + (2 * u + mt) * 16 + gg;
      y[0] = v0;
      y[8] = v1;
    }
  }
}

template <int MODE, int TT>
static void launch_gemv(torch::Tensor W, torch::Tensor S, torch::Tensor gs, torch::Tensor items, torch::Tensor perm,
                        torch::Tensor X, torch::Tensor out, int tiles) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(tiles / 2, items.size(0));
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, moe_gemv_kernel<MODE, TT>,
      reinterpret_cast<const uint4*>(W.data_ptr<uint8_t>()), reinterpret_cast<const uint4*>(S.data_ptr<uint8_t>()),
      (const float*)gs.data_ptr<float>(), reinterpret_cast<const int4*>(items.data_ptr<int>()),
      (const int*)perm.data_ptr<int>(), reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()), out.data_ptr(), tiles);
}

void gemv(int64_t mode, int64_t tt, torch::Tensor W, torch::Tensor S, torch::Tensor gs, torch::Tensor items,
          torch::Tensor perm, torch::Tensor X, torch::Tensor out, int64_t tiles) {
#define GEMV_CASE(MD, T) if (mode == MD && tt == T) return launch_gemv<MD, T>(W, S, gs, items, perm, X, out, (int)tiles);
  GEMV_CASE(1, 8) GEMV_CASE(1, 16) GEMV_CASE(1, 32) GEMV_CASE(2, 8) GEMV_CASE(2, 16) GEMV_CASE(2, 32)
  TORCH_CHECK(false, "bad gemv config");
}

void route(torch::Tensor ids, torch::Tensor lstart, torch::Tensor items, torch::Tensor perm, int64_t tt) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(1);
  cfg.blockDim = dim3(ids.numel() >= 1024 ? 1024 : 256);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, route_kernel, (const int*)ids.data_ptr<int>(), (int)ids.numel(),
      (const int*)lstart.data_ptr<int>(), (int)tt, (int)items.size(0),
      reinterpret_cast<int4*>(items.data_ptr<int>()), perm.data_ptr<int>());
}

void gemm(int64_t mode, int64_t tt, torch::Tensor W, torch::Tensor S, torch::Tensor gs, torch::Tensor items,
          torch::Tensor perm, torch::Tensor X, torch::Tensor out, int64_t tiles) {
#define GEMM_CASE(MD, T) if (mode == MD && tt == T) return launch_gemm<MD, T>(W, S, gs, items, perm, X, out, (int)tiles);
  GEMM_CASE(1, 8) GEMM_CASE(1, 16) GEMM_CASE(1, 32) GEMM_CASE(1, 64)
  GEMM_CASE(2, 8) GEMM_CASE(2, 16) GEMM_CASE(2, 32) GEMM_CASE(2, 64)
  TORCH_CHECK(false, "bad gemm config");
}
"""

CPP_SRC = r"""
void route(torch::Tensor ids, torch::Tensor lstart, torch::Tensor items, torch::Tensor perm, int64_t tt);
void gemm(int64_t mode, int64_t tt, torch::Tensor W, torch::Tensor S, torch::Tensor gs, torch::Tensor items,
          torch::Tensor perm, torch::Tensor X, torch::Tensor out, int64_t tiles);
void gemv(int64_t mode, int64_t tt, torch::Tensor W, torch::Tensor S, torch::Tensor gs, torch::Tensor items,
          torch::Tensor perm, torch::Tensor X, torch::Tensor out, int64_t tiles);
void wg(int64_t mode, torch::Tensor W, torch::Tensor S, torch::Tensor gs, torch::Tensor items,
        torch::Tensor perm, torch::Tensor X, torch::Tensor out, int64_t tiles);
void wgf(torch::Tensor W13, torch::Tensor gs13, torch::Tensor W2, torch::Tensor gs2, torch::Tensor items,
         torch::Tensor perm, torch::Tensor X, torch::Tensor inter, torch::Tensor y, torch::Tensor ctr,
         int64_t tiles13, int64_t tiles2);
void route_wg(torch::Tensor ids, torch::Tensor lstart, torch::Tensor items, torch::Tensor perm, torch::Tensor ctr,
              int64_t tt);
"""


def _wgmma_rs_defs():
    """wgmma m64nNk16 (BF16 in, FP32 accumulate) with A from registers and B (K-major, 128 B swizzle) from shared
    memory, for N = 8, 16, ..., 64."""
    src = ["template <int N> __device__ __forceinline__ void wgmma_rs(float* d, const uint32_t* a, uint64_t desc);\n"]
    for n in range(8, 72, 8):
        nr = n // 2
        regs = ",".join(f"%{i}" for i in range(nr))
        dcon = ", ".join(f'"+f"(d[{i}])' for i in range(nr))
        src.append(
            f"template <> __device__ __forceinline__ void wgmma_rs<{n}>(float* d, const uint32_t* a, uint64_t desc) {{\n"
            f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nr + 5}, 0;\\n"\n'
            f'    "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, {{%{nr},%{nr + 1},%{nr + 2},%{nr + 3}}},'
            f' %{nr + 4}, p, 1, 1, 0;\\n}}\\n"\n'
            f'    : {dcon}\n'
            f'    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));\n'
            f"}}\n")
    return "".join(src)


WG_SRC = r"""
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int K> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(K) : "memory"); }
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
template <int R> __device__ __forceinline__ void reg_fence(float* d) {
#pragma unroll
  for (int i = 0; i < R; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}
// K-major B tile, 128-byte swizzle: rows of 64 bf16 (128 B), 8-row groups 1024 B apart.
__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}

// p = [b0, 0, b1, 0]: two E5M3 scale bytes -> bf16x2 of (e4m3 value * 2^17).
__device__ __forceinline__ uint32_t scale_e5m3(uint32_t p) { return bmul(p << 4, 0x7F007F00u); }
// 8 E2M1 codes (prepare's _pack_codes_wg) -> A fragment, e2m1 * scale * 2^-109 (2^109 is in the global scales).
__device__ __forceinline__ void dequant_wg(uint32_t q, uint32_t sg, uint32_t sh, uint32_t* a) {
  const uint32_t K = 0x81C081C0u;
  a[0] = bmul(q & K, sg);
  a[1] = bmul((q << 3) & K, sh);
  a[2] = bmul((q << 6) & K, sg);
  a[3] = bmul(((q >> 4) & 0x00C000C0u) | ((q >> 5) & 0x01000100u) | ((q << 1) & 0x80008000u), sh);
}

constexpr int WG_SMEM = 54 * 1024;  // per CTA, four CTAs per SM

// One CTA: 256 weight rows (16 m16 tiles: warpgroup wg takes tiles 8wg..8wg+7 as two m64 tiles) of one
// expert, all K, the item's tokens (<= 64) as the wgmma N side. Weights are in m16n8k16 A-fragment order
// with K natural (one E4M3 block per 16-wide k step), dequantized to registers; activations go to shared
// memory with cp.async in the 128-byte swizzle. MODE 1: inter[pos][i] = silu(gate) * up (bf16, natural K;
// tiles interleave 8 gate and 8 up rows). MODE 2: y[route][n] fp32.
template <int MODE, int N>
__device__ __forceinline__ void moe_wg_body(const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, float gs,
                                            int e, int p0, int ntok, int rb, const int* __restrict__ perm,
                                            void* __restrict__ out, int tiles, uint32_t sbase,
                                            const __nv_bfloat16** xrow, const int* wait_ctr = nullptr,
                                            int wait_n = 0, const __nv_bfloat16* xfill = nullptr) {
  constexpr int KG = KD / 64, NKS = KD / 64;
  // Stage: activations (N rows x 128 B, swizzled) at 0, weight codes (8 KB) at OW, scales (1 KB) at OS.
  // Stages stay 1024-aligned for the swizzled activations.
  constexpr int OW = N * 128, OS = OW + 4096, ST = (OS + 512 + 1023) & ~1023, STAGES = WG_SMEM / ST, D = STAGES - 2;
  const int tid = threadIdx.x, wg = 0, w = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, t = lane & 3;
  // The CTA's weight stream (prepare's _wg_bank): per 64-wide K step, 9216 contiguous bytes of codes then scales.
  constexpr int WS = 4608;
  const uint8_t* Wb = W + ((size_t)e * (tiles / 8) + rb) * KG * WS;

  // Each thread's copies, fixed for the whole K loop: two or three 16 B pieces of the weight stream and up to
  // two of the activations.
  constexpr int XI = (N * 8 + 127) / 128;
  const uint8_t* wsrc = Wb + tid * 16;
  const uint32_t wdst = OW + tid * 16;
  const uint8_t* xsrc[XI];
  uint32_t xdst[XI];
  bool xok[XI];
  auto x_addrs = [&]() {
#pragma unroll
    for (int i = 0; i < XI; ++i) {
      const int idx = tid + i * 128, row = min(idx >> 3, 63), c = idx & 7;
      xok[i] = idx < N * 8 && row < ntok;
      xsrc[i] = reinterpret_cast<const uint8_t*>(xrow[row]) + c * 16;
      xdst[i] = row * 128 + ((c ^ (row & 7)) << 4);
    }
  };
  if (!xfill) x_addrs();
  auto load_ws = [&](int ks, uint32_t st) {
    cp_async16(st + wdst, wsrc + ks * WS);
    cp_async16(st + wdst + 2048, wsrc + ks * WS + 2048);
    if (tid < 32) cp_async16(st + wdst + 4096, wsrc + ks * WS + 4096);
  };
  auto load_x = [&](int ks, uint32_t st) {
#pragma unroll
    for (int i = 0; i < XI; ++i)
      if (xok[i]) cp_async16(st + xdst[i], xsrc[i] + ks * 128);
  };

  float acc[2][N / 2];
#pragma unroll
  for (int a = 0; a < 2; ++a)
#pragma unroll
    for (int b = 0; b < N / 2; ++b) acc[a][b] = 0.f;

#pragma unroll
  for (int s = 0; s < D; ++s) load_ws(s, sbase + s * ST);
  if (xfill) {
    // The activation rows, after the first weight loads are in flight (fused launch).
    if (tid < 64) {
      int row = 0;
      if (tid < ntok) row = (MODE == 1) ? (perm[p0 + tid] >> 3) : (p0 + tid);
      xrow[tid] = xfill + (size_t)row * KD;
    }
  }
  if (MODE == 2) {
    if (wait_ctr) {
      // Fused launch: wait for the item's w13 blocks (all with earlier tickets, so resident or done).
      if (tid == 0)
        while (ld_acquire(wait_ctr) < wait_n) __nanosleep(128);
    } else {
      asm volatile("griddepcontrol.wait;\n" ::: "memory");
    }
  }
  if (xfill) {
    __syncthreads();
    x_addrs();
  } else if (MODE == 2 && wait_ctr) {
    __syncthreads();
  }
#pragma unroll
  for (int s = 0; s < D; ++s) { load_x(s, sbase + s * ST); cp_async_commit(); }

  constexpr int JB = 1;  // 2 and 4 measured the same
  uint32_t abuf[JB == 4 ? 1 : 2][JB][2][4];
  uint32_t st = sbase, ld = sbase + D * ST;
  const uint32_t send = sbase + STAGES * ST;
  for (int ks = 0; ks < NKS; ++ks) {
    cp_async_wait<D - 1>();
    fence_async_smem();
    __syncthreads();
    if (ks + D < NKS) { load_ws(ks + D, ld); load_x(ks + D, ld); }
    cp_async_commit();
    ld += ST;
    if (ld == send) ld = sbase;
    uint4 q[2];
    uint2 sc[2];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const int i = wg * 8 + mt * 4 + w;
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(q[mt].x), "=r"(q[mt].y), "=r"(q[mt].z), "=r"(q[mt].w)
                   : "r"(st + OW + i * 512 + lane * 16));
      asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n" : "=r"(sc[mt].x), "=r"(sc[mt].y) : "r"(st + OS + i * 64 + g * 8));
    }
    const uint64_t desc0 = desc_sw128(st);
    // Scale pairs (block 2c, block 2c + 1) of rows g and g + 8: k steps 2c and 2c + 1 share them.
    uint32_t g01[2], g23[2], h01[2], h23[2];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      g01[mt] = scale_e5m3(prmt(sc[mt].x, 0x4140)); g23[mt] = scale_e5m3(prmt(sc[mt].x, 0x4342));
      h01[mt] = scale_e5m3(prmt(sc[mt].y, 0x4140)); h23[mt] = scale_e5m3(prmt(sc[mt].y, 0x4342));
    }
    // k steps j in groups of JB: dequantize the group's A fragments, then one wgmma batch (one warpgroup
    // sync) per group. JB < 4 double-buffers the fragments across groups; JB = 4 waits before reuse.
#pragma unroll
    for (int jg = 0; jg < 4 / JB; ++jg) {
      uint32_t (*A)[2][4] = abuf[JB == 4 ? 0 : (jg & 1)];
      if (JB == 4) wg_wait<0>();
#pragma unroll
      for (int jj = 0; jj < JB; ++jj) {
        const int j = jg * JB + jj;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          const uint32_t sg = j < 2 ? g01[mt] : g23[mt], sh = j < 2 ? h01[mt] : h23[mt];
          const uint32_t word = j == 0 ? q[mt].x : j == 1 ? q[mt].y : j == 2 ? q[mt].z : q[mt].w;
          dequant_wg(word, sg, sh, A[jj][mt]);
        }
      }
      wg_fence();
#pragma unroll
      for (int jj = 0; jj < JB; ++jj) {
        const uint64_t desc = desc0 + 2 * (jg * JB + jj);  // + 32 bytes per k step
        wgmma_rs<N>(acc[0], A[jj][0], desc);
        wgmma_rs<N>(acc[1], A[jj][1], desc);
      }
      wg_commit();
      if (JB < 4) wg_wait<1>();
    }
    st += ST;
    if (st == send) st = sbase;
  }
  wg_wait<0>();
  reg_fence<N / 2>(acc[0]);
  reg_fence<N / 2>(acc[1]);
  if (MODE == 1) asm volatile("griddepcontrol.launch_dependents;\n" ::);

#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const int T = rb * 8 + wg * 8 + mt * 4 + w;
#pragma unroll
    for (int nb = 0; nb < N / 8; ++nb) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int n = nb * 8 + 2 * t + h;
        if (n < ntok) {
          const float v0 = acc[mt][nb * 4 + h] * gs, v1 = acc[mt][nb * 4 + 2 + h] * gs;
          if (MODE == 1) {
            const float v = v0 / (1.f + __expf(-v0)) * v1;
            reinterpret_cast<__nv_bfloat16*>(out)[(size_t)(p0 + n) * KD + kpos(8 * T + g)] = __float2bfloat16(v);
          } else {
            float* y = reinterpret_cast<float*>(out) + (size_t)perm[p0 + n] * KD + 16 * T + g;
            y[0] = v0;
            y[8] = v1;
          }
        }
      }
    }
  }
}

template <int MODE>
__global__ void __launch_bounds__(128, 4) moe_wg_kernel(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ gsc,
    const int4* __restrict__ items, const int* __restrict__ perm, const __nv_bfloat16* __restrict__ X,
    void* __restrict__ out, int tiles) {
  extern __shared__ uint8_t wg_smem_raw[];
  __shared__ const __nv_bfloat16* xrow[64];
  if (MODE == 1) asm volatile("griddepcontrol.wait;\n" ::: "memory");
  if (MODE == 2) asm volatile("griddepcontrol.launch_dependents;\n" ::);
  // One CTA per unit: (item blockIdx.y, 256-row block blockIdx.x).
  const int4 it = items[blockIdx.y];
  const int ntok = it.z;
  if (ntok == 0) return;
  const int e = it.x, p0 = it.y, rb = blockIdx.x, tid = threadIdx.x;
  if (tid < 64) {
    int row = 0;
    if (tid < ntok) row = (MODE == 1) ? (perm[p0 + tid] >> 3) : (p0 + tid);
    xrow[tid] = X + (size_t)row * KD;
  }
  __syncthreads();
  const uint32_t sbase = (smem_u32(wg_smem_raw) + 1023u) & ~1023u;
  const float gs = gsc[e];
  // The wgmma N side: the item's tokens rounded up to a multiple of 8.
#define WG_BODY(NN) moe_wg_body<MODE, NN>(W, S, gs, e, p0, ntok, rb, perm, out, tiles, sbase, xrow)
  switch ((ntok + 7) >> 3) {
    case 1: WG_BODY(8); break;
    case 2: WG_BODY(16); break;
    case 3: WG_BODY(24); break;
    case 4: WG_BODY(32); break;
    case 5: WG_BODY(40); break;
    case 6: WG_BODY(48); break;
    case 7: WG_BODY(56); break;
    default: WG_BODY(64); break;
  }
#undef WG_BODY
}

template <int MODE>
static void launch_wg(torch::Tensor W, torch::Tensor S, torch::Tensor gs, torch::Tensor items, torch::Tensor perm,
                      torch::Tensor X, torch::Tensor out, int tiles) {
  constexpr int SMEM = WG_SMEM + 1024;
  auto kern = moe_wg_kernel<MODE>;
  static bool init = false;
  if (!init) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM); init = true; }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(tiles / 8, items.size(0));
  cfg.blockDim = dim3(128);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)W.data_ptr<uint8_t>(), (const uint8_t*)S.data_ptr<uint8_t>(),
      (const float*)gs.data_ptr<float>(), reinterpret_cast<const int4*>(items.data_ptr<int>()),
      (const int*)perm.data_ptr<int>(), reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()), out.data_ptr(), tiles);
}

void wg(int64_t mode, torch::Tensor W, torch::Tensor S, torch::Tensor gs, torch::Tensor items,
        torch::Tensor perm, torch::Tensor X, torch::Tensor out, int64_t tiles) {
  if (mode == 1) return launch_wg<1>(W, S, gs, items, perm, X, out, (int)tiles);
  return launch_wg<2>(W, S, gs, items, perm, X, out, (int)tiles);
}

// w13 and w2 in one launch. Blocks take tickets in order: first every (item, 128-row block) of w13, then of w2,
// over the non-empty items only (ctr[1], from route_wg), so the blocks of empty items take the last tickets and
// exit at once. A w2 block prefetches its weights, then waits until its item's w13 blocks are all done
// (ctr[2 + item]), so w2 fills the slots w13's last wave leaves free. Items come heaviest first (route_wg). ctr
// is zeroed by route_wg.
__global__ void __launch_bounds__(128, 4) moe_wgf_kernel(
    const uint8_t* __restrict__ W13, const float* __restrict__ gs13, const uint8_t* __restrict__ W2,
    const float* __restrict__ gs2, const int4* __restrict__ items, const int* __restrict__ perm,
    const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ inter, float* __restrict__ y,
    int* __restrict__ ctr, int n_items, int tiles13, int tiles2) {
  extern __shared__ uint8_t wg_smem_raw[];
  __shared__ const __nv_bfloat16* xrow[64];
  __shared__ int s_ticket;
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  const int tid = threadIdx.x;
  if (tid == 0) s_ticket = atomicAdd(ctr, 1);
  const int nreal = ctr[1];
  __syncthreads();
  const int b13 = tiles13 / 8, b2 = tiles2 / 8, ticket = s_ticket;
  if (ticket >= nreal * (b13 + b2)) return;
  const bool up = ticket < nreal * b13;
  const int u = up ? ticket : ticket - nreal * b13;
  const int item = up ? u / b13 : u / b2, rb = up ? u % b13 : u % b2;
  const int4 it = items[item];
  const int ntok = it.z;
  const int e = it.x, p0 = it.y;
  const uint32_t sbase = (smem_u32(wg_smem_raw) + 1023u) & ~1023u;
  if (up) {
    const float gs = gs13[e];
#define WG_BODY(NN) moe_wg_body<1, NN>(W13, nullptr, gs, e, p0, ntok, rb, perm, inter, tiles13, sbase, xrow, \
                                       nullptr, 0, X)
    switch ((ntok + 7) >> 3) {
      case 1: WG_BODY(8); break;
      case 2: WG_BODY(16); break;
      case 3: WG_BODY(24); break;
      case 4: WG_BODY(32); break;
      case 5: WG_BODY(40); break;
      case 6: WG_BODY(48); break;
      case 7: WG_BODY(56); break;
      default: WG_BODY(64); break;
    }
#undef WG_BODY
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      atomicAdd(ctr + 2 + item, 1);
    }
  } else {
    const float gs = gs2[e];
    const int* wc = ctr + 2 + item;
#define WG_BODY(NN) moe_wg_body<2, NN>(W2, nullptr, gs, e, p0, ntok, rb, perm, y, tiles2, sbase, xrow, wc, b13, \
                                       inter)
    switch ((ntok + 7) >> 3) {
      case 1: WG_BODY(8); break;
      case 2: WG_BODY(16); break;
      case 3: WG_BODY(24); break;
      case 4: WG_BODY(32); break;
      case 5: WG_BODY(40); break;
      case 6: WG_BODY(48); break;
      case 7: WG_BODY(56); break;
      default: WG_BODY(64); break;
    }
#undef WG_BODY
  }
}

void wgf(torch::Tensor W13, torch::Tensor gs13, torch::Tensor W2, torch::Tensor gs2, torch::Tensor items,
         torch::Tensor perm, torch::Tensor X, torch::Tensor inter, torch::Tensor y, torch::Tensor ctr,
         int64_t tiles13, int64_t tiles2) {
  constexpr int SMEM = WG_SMEM + 1024;
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(moe_wgf_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    init = true;
  }
  const int n_items = items.size(0);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(n_items * (tiles13 / 8 + tiles2 / 8));
  cfg.blockDim = dim3(128);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, moe_wgf_kernel, (const uint8_t*)W13.data_ptr<uint8_t>(), (const float*)gs13.data_ptr<float>(),
      (const uint8_t*)W2.data_ptr<uint8_t>(), (const float*)gs2.data_ptr<float>(),
      reinterpret_cast<const int4*>(items.data_ptr<int>()), (const int*)perm.data_ptr<int>(),
      reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()), reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()),
      y.data_ptr<float>(), ctr.data_ptr<int>(), n_items, (int)tiles13, (int)tiles2);
}

// route_kernel for the fused wgmma experts: the same route lists, items sorted by tokens (heaviest first), and
// the fused launch's counters zeroed.
__global__ void route_wg_kernel(const int* __restrict__ ids, int R, const int* __restrict__ lstart_ptr, int tt,
                                int max_items, int4* __restrict__ items, int* __restrict__ perm,
                                int* __restrict__ ctr) {
  __shared__ int cnt[32], start[32], fill[32], nit;
  __shared__ int4 sit[256];
  const int tid = threadIdx.x;
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" ::);
  for (int i = tid; i < max_items + 2; i += blockDim.x)
    if (i != 1) ctr[i] = 0;
  const int lstart = *lstart_ptr;
  if (tid < 32) { cnt[tid] = 0; fill[tid] = 0; }
  __syncthreads();
  for (int r = tid; r < R; r += blockDim.x) {
    const unsigned e = (unsigned)(ids[r] - lstart);
    if (e < 32u) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  if (tid == 0) {
    int s = 0, it = 0;
    for (int e = 0; e < 32; ++e) {
      start[e] = s;
      const int c = cnt[e];
      for (int p = 0; p < c; p += tt) sit[it++] = make_int4(e, s + p, min(tt, c - p), 0);
      s += c;
    }
    nit = it;
    ctr[1] = it;
  }
  __syncthreads();
  const int n = nit;
  for (int i = tid; i < max_items; i += blockDim.x) {
    if (i < n) {
      const int4 me = sit[i];
      int rank = 0;
      for (int j = 0; j < n; ++j) {
        const int z = sit[j].z;
        rank += (z > me.z) || (z == me.z && j < i);
      }
      items[rank] = me;
    } else {
      items[i] = make_int4(0, 0, 0, 0);
    }
  }
  for (int r = tid; r < R; r += blockDim.x) {
    const unsigned e = (unsigned)(ids[r] - lstart);
    if (e < 32u) perm[start[e] + atomicAdd(&fill[e], 1)] = r;
  }
}

void route_wg(torch::Tensor ids, torch::Tensor lstart, torch::Tensor items, torch::Tensor perm, torch::Tensor ctr,
              int64_t tt) {
  TORCH_CHECK(items.size(0) <= 256 && ctr.numel() >= items.size(0) + 2, "route_wg: too many items");
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(1);
  cfg.blockDim = dim3(ids.numel() >= 1024 ? 1024 : 256);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, route_wg_kernel, (const int*)ids.data_ptr<int>(), (int)ids.numel(),
      (const int*)lstart.data_ptr<int>(), (int)tt, (int)items.size(0),
      reinterpret_cast<int4*>(items.data_ptr<int>()), perm.data_ptr<int>(), ctr.data_ptr<int>());
}
"""

CUDA_SRC = CUDA_SRC + _wgmma_rs_defs() + WG_SRC

DENSE_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cooperative_groups.h>
#include <stdint.h>
namespace cg = cooperative_groups;

__device__ __forceinline__ uint4 ldw(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ void mma_bf16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
// griddepcontrol.wait after loads that must go out before it: unconditional, ptxas hoists the wait above them (it
// becomes the kernel's first instructions). Waiting on min(pos, dep | 1) (pos > 0, so always true) makes the wait
// depend on the loaded values dep, which keeps those loads above it.
__device__ __forceinline__ void pdl_wait_after(int pos, uint32_t dep) {
  int go;
  asm volatile("min.u32 %0, %1, %2;\n" : "=r"(go) : "r"(pos), "r"(dep | 1u));
  if (go) pdl_wait();
}
__device__ __forceinline__ uint32_t fbits(float4 v) { return __float_as_uint(v.x); }
__device__ __forceinline__ void pdl_launch() { asm volatile("griddepcontrol.launch_dependents;\n" ::); }
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// Split-K BF16 GEMV on mma.sync m16n8k16: out[t][n] += sum_k W[n][k] X[t][k] over this CTA's K slice.
// W packed by _pack_dense: [N/16][K/32][2][32 lanes][16 B], the A fragments of two m16k16 MMAs whose
// logical k maps to physical k = 8t + 4s + 2h + e inside each 32-wide group, so lane (g, t)'s B
// operand for both MMAs is X[g][8t .. 8t+7] (one 16-byte load, natural K order).
// CTA: WARPS warps on the same K slice (X shared through L1), each MT m-tiles; tokens up to 8 * NT.
// Weight loads are issued before the programmatic-launch wait, so they overlap the previous kernel.
template <int MT, int NT, int WARPS, int KS>
__global__ void __launch_bounds__(WARPS * 32) dense_gemv_kernel(
    const uint4* __restrict__ W, const __nv_bfloat16* __restrict__ X, float* __restrict__ out,
    int N, int K, int T) {
  pdl_launch();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int mt0 = (blockIdx.x * WARPS + warp) * MT;
  const int G = K >> 5;
  const int gs0 = blockIdx.y * KS * 4;
  const uint4* wp = W + ((size_t)mt0 * G + gs0) * 64 + lane;
  uint4 a[2][MT][8];
  auto load_a = [&](int s, int buf) {
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
      for (int i = 0; i < 8; ++i)
        a[buf][m][i] = ldw(wp + ((size_t)m * G + s * 4) * 64 + i * 32);
  };
  load_a(0, 0);
  pdl_wait();
  const __nv_bfloat16* xr[NT];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) xr[nt] = X + (size_t)min(nt * 8 + g, T - 1) * K + gs0 * 32 + 8 * t;
  const int ntiles = (T + 7) >> 3;
  float acc[MT][NT][4];
#pragma unroll
  for (int m = 0; m < MT; ++m)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[m][nt][i] = 0.f;
#pragma unroll
  for (int s = 0; s < KS; ++s) {
    if (s + 1 < KS) load_a(s + 1, (s + 1) & 1);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        if (nt < ntiles) {
          const uint4 b = __ldg(reinterpret_cast<const uint4*>(xr[nt] + (s * 4 + q) * 32));
#pragma unroll
          for (int m = 0; m < MT; ++m) {
            mma_bf16(acc[m][nt], reinterpret_cast<const uint32_t*>(&a[s & 1][m][2 * q]), b.x, b.y);
            mma_bf16(acc[m][nt], reinterpret_cast<const uint32_t*>(&a[s & 1][m][2 * q + 1]), b.z, b.w);
          }
        }
      }
    }
  }
  if (T <= 8) {
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      const int r = (mt0 + m) * 16 + g;
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const int n = nt * 8 + 2 * t;
        if (n < T) { atomicAdd(out + (size_t)n * N + r, acc[m][nt][0]); atomicAdd(out + (size_t)n * N + r + 8, acc[m][nt][2]); }
        if (n + 1 < T) { atomicAdd(out + (size_t)(n + 1) * N + r, acc[m][nt][1]); atomicAdd(out + (size_t)(n + 1) * N + r + 8, acc[m][nt][3]); }
      }
    }
    return;
  }
  // 4x4 transpose across the lanes g = 4q..4q+3 (same t): lane i = g & 3 then holds kind i
  // (c0: rows g, n 2t; c1: rows g, n 2t+1; c2: rows g+8, n 2t; c3: rows g+8, n 2t+1) of rows
  // 4q..4q+3, so one red.v4 per (m, nt).
  const int i = g & 3, q4 = g & ~3;
#pragma unroll
  for (int m = 0; m < MT; ++m) {
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      if (nt < ntiles) {
        const float* v = acc[m][nt];
        float w[4];
        w[i] = v[i];
#pragma unroll
        for (int rr = 1; rr < 4; ++rr) {
          const int k = i ^ rr;
          const float send = k == 0 ? v[0] : k == 1 ? v[1] : k == 2 ? v[2] : v[3];
          const float recv = __shfl_xor_sync(0xffffffffu, send, rr << 2);
          if (k == 0) w[0] = recv; else if (k == 1) w[1] = recv; else if (k == 2) w[2] = recv; else w[3] = recv;
        }
        const int n = nt * 8 + 2 * t + (i & 1);
        const int r = (mt0 + m) * 16 + q4 + ((i >> 1) << 3);
        if (n < T) {
          float* p = out + (size_t)n * N + r;
          asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n"
                       :: "l"(p), "f"(w[0]), "f"(w[1]), "f"(w[2]), "f"(w[3]) : "memory");
        }
      }
    }
  }
}

// The T <= 8 unpooler slice with the post-expert norm + weighted sum of the mk kernel folded into its prologue:
// X[m][f] = BF16((sum over m's local routes r of y[r][f] rsqrt(gss[r] / 4096 + eps) tw[r]) (1 + w)[f]), built
// for just the CTA's 128-feature K slice (KS 1), right after the wait for mk's grid. So mk needs no final grid
// barrier and no norm phase. Also resets mk's per-expert counters (every poll of them is in mk's grid).
__device__ __forceinline__ uint32_t pack_bf16_dn(float lo, float hi) {
  return (uint32_t)__bfloat16_as_ushort(__float2bfloat16(lo)) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16(hi)) << 16);
}
template <int MT, int WARPS, int KS>
__global__ void __launch_bounds__(WARPS * 32) dense_gemv_norm_kernel(
    const uint4* __restrict__ W, const float* __restrict__ y, const float* __restrict__ gss,
    const float* __restrict__ tw, const int* __restrict__ ids, const float* __restrict__ nw,
    const int* __restrict__ lstart_ptr, int* __restrict__ ecnt, float* __restrict__ out, int N, int K, int T, float eps) {
  pdl_launch();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int mt0 = (blockIdx.x * WARPS + warp) * MT;
  const int G = K >> 5;
  const int gs0 = blockIdx.y * KS * 4;
  const uint4* wp = W + ((size_t)mt0 * G + gs0) * 64 + lane;
  uint4 a[KS][MT][8];
#pragma unroll
  for (int s = 0; s < KS; ++s)
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
      for (int i = 0; i < 8; ++i) a[s][m][i] = ldw(wp + ((size_t)m * G + s * 4) * 64 + i * 32);
  {
    // The weights of the CTA 128 later in launch order (WARPS * MT * KS * 8 KB, one 128 B line per prefetch).
    const int lin = blockIdx.y * gridDim.x + blockIdx.x + 128;
    if (lin < gridDim.x * gridDim.y) {
      const int bxp = lin % gridDim.x, byp = lin / gridDim.x;
      const uint8_t* base = reinterpret_cast<const uint8_t*>(W + ((size_t)(bxp * WARPS * MT) * G + byp * KS * 4) * 64);
      // Per m-tile, the CTA's K slice is KS * 4 groups of 1 KB (64 x 16 B), contiguous: KS * 4 KB.
      for (int l = threadIdx.x; l < WARPS * MT * KS * 32; l += WARPS * 32) {
        const int mtile = l / (KS * 32), off = (l % (KS * 32)) * 128;
        asm volatile("prefetch.global.L2 [%0];\n" :: "l"(base + (size_t)mtile * G * 1024 + off));
      }
    }
  }
  // The norm: thread i builds features [8 c, 8 c + 8) of the slice for token i / (16 KS) (c = i % (16 KS)) into
  // sx, the same arithmetic, in the same order, as the mk kernel's norm phase.
  constexpr int NB = 128 * KS;  // threads that build
  __shared__ __align__(16) uint4 sx[8][16 * KS];
  const int tok = threadIdx.x / (16 * KS), c = threadIdx.x % (16 * KS), fb = gs0 * 32 + 8 * c;
  float4 wn0 = make_float4(0.f, 0.f, 0.f, 0.f), wn1 = wn0;
  if (threadIdx.x < NB) {
    wn0 = *reinterpret_cast<const float4*>(nw + fb);
    wn1 = *reinterpret_cast<const float4*>(nw + fb + 4);
  }
  const int lstart = *lstart_ptr;
  pdl_wait();
  if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x < 32) ecnt[threadIdx.x] = 0;
  if (threadIdx.x < NB) {
    uint4 o = make_uint4(0, 0, 0, 0);
    if (tok < T) {
      const int4 i0 = __ldcg(reinterpret_cast<const int4*>(ids + tok * 8)), i1 = __ldcg(reinterpret_cast<const int4*>(ids + tok * 8) + 1);
      const float4 g0 = __ldcg(reinterpret_cast<const float4*>(gss + tok * 8)), g1 = __ldcg(reinterpret_cast<const float4*>(gss + tok * 8) + 1);
      const float4 t0 = __ldcg(reinterpret_cast<const float4*>(tw + tok * 8)), t1 = __ldcg(reinterpret_cast<const float4*>(tw + tok * 8) + 1);
      const int idv[8] = {i0.x, i0.y, i0.z, i0.w, i1.x, i1.y, i1.z, i1.w};
      const float gv[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
      const float tv[8] = {t0.x, t0.y, t0.z, t0.w, t1.x, t1.y, t1.z, t1.w};
      float4 v[8][2];
      float sc[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        v[k][0] = v[k][1] = make_float4(0.f, 0.f, 0.f, 0.f);
        sc[k] = 0.f;
        if ((unsigned)(idv[k] - lstart) < 32u) {
          const float4* yr = reinterpret_cast<const float4*>(y + (size_t)(tok * 8 + k) * K + fb);
          v[k][0] = __ldcg(yr);
          v[k][1] = __ldcg(yr + 1);
          sc[k] = rsqrtf(gv[k] / 4096 + eps) * tv[k];
        }
      }
      float4 a0 = make_float4(0.f, 0.f, 0.f, 0.f), a1 = a0;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        a0.x += v[k][0].x * sc[k]; a0.y += v[k][0].y * sc[k]; a0.z += v[k][0].z * sc[k]; a0.w += v[k][0].w * sc[k];
        a1.x += v[k][1].x * sc[k]; a1.y += v[k][1].y * sc[k]; a1.z += v[k][1].z * sc[k]; a1.w += v[k][1].w * sc[k];
      }
      o = make_uint4(pack_bf16_dn(a0.x * wn0.x, a0.y * wn0.y), pack_bf16_dn(a0.z * wn0.z, a0.w * wn0.w),
                     pack_bf16_dn(a1.x * wn1.x, a1.y * wn1.y), pack_bf16_dn(a1.z * wn1.z, a1.w * wn1.w));
    }
    sx[tok][c] = o;
  }
  __syncthreads();
  float acc[MT][4];
#pragma unroll
  for (int m = 0; m < MT; ++m)
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[m][i] = 0.f;
#pragma unroll
  for (int s = 0; s < KS; ++s)
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      // Lane (g, t)'s B operand of stage s, k-group q: features 128 s + 32 q + 8 t .. + 7 of token g.
      const uint4 bx = sx[g][16 * s + 4 * q + t];
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        mma_bf16(acc[m], reinterpret_cast<const uint32_t*>(&a[s][m][2 * q]), bx.x, bx.y);
        mma_bf16(acc[m], reinterpret_cast<const uint32_t*>(&a[s][m][2 * q + 1]), bx.z, bx.w);
      }
    }
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    const int r = (mt0 + m) * 16 + g, n = 2 * t;
    if (n < T) { atomicAdd(out + (size_t)n * N + r, acc[m][0]); atomicAdd(out + (size_t)n * N + r + 8, acc[m][2]); }
    if (n + 1 < T) { atomicAdd(out + (size_t)(n + 1) * N + r, acc[m][1]); atomicAdd(out + (size_t)(n + 1) * N + r + 8, acc[m][3]); }
  }
}

// Shared-memory carveout (percent) requested for the following launches, or -1 for the driver's choice. A glue
// kernel run at a small carveout keeps its SMs at that split until its CTAs drain, so the next PDL kernel's
// big-smem CTAs (the fk pooler, the expert GEMMs) cannot land beside it; set per step from kernel_fn.
static int g_carve = -1;
void set_carve(int64_t c) { g_carve = (int)c; }

template <typename Kern, typename... Args>
static void launch_pdl(Kern kern, dim3 grid, dim3 block, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = 0;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  attr[1].id = cudaLaunchAttributePreferredSharedMemoryCarveout;
  attr[1].val.sharedMemCarveout = (unsigned)g_carve;
  cfg.attrs = attr;
  cfg.numAttrs = g_carve >= 0 ? 2 : 1;
  cudaLaunchKernelEx(&cfg, kern, args...);
}

template <int MT, int NT, int WARPS, int KS>
static void run_gemv(torch::Tensor W, torch::Tensor X, torch::Tensor out, int64_t N, int64_t K, int64_t T) {
  dim3 grid(N / (16 * MT * WARPS), K / (128 * KS));
  launch_pdl(dense_gemv_kernel<MT, NT, WARPS, KS>, grid, dim3(WARPS * 32),
             reinterpret_cast<const uint4*>(W.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()),
             out.data_ptr<float>(), (int)N, (int)K, (int)T);
}

void dgemv(torch::Tensor W, torch::Tensor X, torch::Tensor out, int64_t N, int64_t K, int64_t T,
           int64_t mt, int64_t warps, int64_t ks) {
  TORCH_CHECK(T >= 1 && T <= 32 && X.stride(0) == K && out.stride(0) == N);
  const int nt = T <= 8 ? 1 : T <= 16 ? 2 : 4;
#define DG(MT_, NT_, WP_, KS_) if (mt == MT_ && nt == NT_ && warps == WP_ && ks == KS_) return run_gemv<MT_, NT_, WP_, KS_>(W, X, out, N, K, T);
#define DGN(MT_, WP_, KS_) DG(MT_, 1, WP_, KS_) DG(MT_, 2, WP_, KS_) DG(MT_, 4, WP_, KS_)
  DGN(1, 4, 1) DGN(1, 4, 2) DGN(1, 4, 4) DGN(1, 4, 8) DGN(2, 4, 1) DGN(2, 4, 2) DGN(2, 4, 4) DGN(2, 4, 8)
  DGN(1, 2, 4) DGN(2, 2, 2) DGN(1, 8, 1) DGN(1, 8, 2) DGN(1, 8, 4) DGN(2, 2, 4) DGN(1, 2, 8)
  TORCH_CHECK(false, "bad dense gemv config");
}

void dgemv_norm(torch::Tensor W, torch::Tensor y, torch::Tensor gss, torch::Tensor tw, torch::Tensor ids,
                torch::Tensor nw, torch::Tensor lstart, torch::Tensor ecnt, torch::Tensor out, int64_t N, int64_t K,
                int64_t T, int64_t mt, int64_t warps, int64_t ks, double eps) {
  TORCH_CHECK(T >= 1 && T <= 8 && K == 4096 && out.stride(0) == N && ids.size(1) == 8);
#define DGN2(MT_, WP_, KS_) \
  if (mt == MT_ && warps == WP_ && ks == KS_) { \
    launch_pdl(dense_gemv_norm_kernel<MT_, WP_, KS_>, dim3(N / (16 * MT_ * WP_), K / (128 * KS_)), dim3(WP_ * 32), \
               reinterpret_cast<const uint4*>(W.data_ptr()), (const float*)y.data_ptr<float>(), \
               (const float*)gss.data_ptr<float>(), (const float*)tw.data_ptr<float>(), \
               (const int*)ids.data_ptr<int>(), (const float*)nw.data_ptr<float>(), \
               (const int*)lstart.data_ptr<int>(), ecnt.data_ptr<int>(), out.data_ptr<float>(), (int)N, (int)K, \
               (int)T, (float)eps); \
    return; \
  }
  DGN2(2, 4, 1) DGN2(1, 4, 1) DGN2(1, 8, 1) DGN2(1, 8, 2)
#undef DGN2
  TORCH_CHECK(false, "bad dense gemv norm config");
}

__global__ void zero_kernel(float4* __restrict__ p, int n4) {
  pdl_launch();
  pdl_wait();
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) p[i] = make_float4(0.f, 0.f, 0.f, 0.f);
}

// Up to 8 tokens: one CTA of 512 per token sums over its local slots topk_weight * RMSNorm(y * gain)
// (eps 1e-8), to BF16; as _norm_sum_kernel, but in the PDL chain so the unpooler GEMV streams its
// weights meanwhile.
__global__ void __launch_bounds__(512) norm_sum8_kernel(
    const float* __restrict__ y, const float* __restrict__ gain, const float* __restrict__ tw,
    const int* __restrict__ ids, const int* __restrict__ lo_ptr, __nv_bfloat16* __restrict__ out, float eps) {
  constexpr int H = 4096;
  __shared__ float red[16][8];
  pdl_launch();
  const int tok = blockIdx.x, tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
  const float4 g0 = reinterpret_cast<const float4*>(gain)[2 * tid];
  const float4 g1 = reinterpret_cast<const float4*>(gain)[2 * tid + 1];
  const float gv[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
  pdl_wait();
  const int lo = *lo_ptr;
  float v[8][8], ss[8];
  bool local[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    local[k] = (unsigned)(ids[tok * 8 + k] - lo) < 32u;
    ss[k] = 0.f;
    if (local[k]) {
      const float4* yr = reinterpret_cast<const float4*>(y + (size_t)(tok * 8 + k) * H) + 2 * tid;
      const float4 a = yr[0], b = yr[1];
      const float yv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
      for (int c = 0; c < 8; ++c) { v[k][c] = yv[c] * gv[c]; ss[k] += v[k][c] * v[k][c]; }
    } else {
#pragma unroll
      for (int c = 0; c < 8; ++c) v[k][c] = 0.f;
    }
  }
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const float s = warp_sum(ss[k]);
    if (lane == 0) red[w][k] = s;
  }
  __syncthreads();
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (local[k]) {
      float tot = 0.f;
#pragma unroll
      for (int i = 0; i < 16; ++i) tot += red[i][k];
      const float sc = rsqrtf(tot * (1.f / H) + eps) * tw[tok * 8 + k];
#pragma unroll
      for (int c = 0; c < 8; ++c) acc[c] += v[k][c] * sc;
    }
  }
  uint4 o;
  __nv_bfloat162 p0 = __floats2bfloat162_rn(acc[0], acc[1]), p1 = __floats2bfloat162_rn(acc[2], acc[3]);
  __nv_bfloat162 p2 = __floats2bfloat162_rn(acc[4], acc[5]), p3 = __floats2bfloat162_rn(acc[6], acc[7]);
  o.x = *reinterpret_cast<uint32_t*>(&p0); o.y = *reinterpret_cast<uint32_t*>(&p1);
  o.z = *reinterpret_cast<uint32_t*>(&p2); o.w = *reinterpret_cast<uint32_t*>(&p3);
  *reinterpret_cast<uint4*>(out + (size_t)tok * H + 8 * tid) = o;
}

void norm_sum8(torch::Tensor y, torch::Tensor gain, torch::Tensor tw, torch::Tensor ids, torch::Tensor lo,
               torch::Tensor out, double eps) {
  TORCH_CHECK(out.size(0) <= 8 && out.size(1) == 4096);
  launch_pdl(norm_sum8_kernel, dim3(out.size(0)), dim3(512), (const float*)y.data_ptr<float>(),
             (const float*)gain.data_ptr<float>(), (const float*)tw.data_ptr<float>(), (const int*)ids.data_ptr<int>(),
             (const int*)lo.data_ptr<int>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (float)eps);
}

void zero(torch::Tensor buf) {
  const int n4 = buf.numel() / 4;
  launch_pdl(zero_kernel, dim3(min(132 * 4, (n4 + 255) / 256)), dim3(256),
             reinterpret_cast<float4*>(buf.data_ptr<float>()), n4);
}

// One CTA per token, one warp per head (q 0-15, k 16-17, v 18-19); lane holds the pair (2l, 2l+1).
// QK-norm (eps 1e-5), interleaved RoPE, q -> FP8, k / k_scale and v / v_scale -> FP8 cache rows.
__global__ void __launch_bounds__(640) qk_post_kernel(
    const float* __restrict__ qkv, int ld, const int64_t* __restrict__ positions, const int64_t* __restrict__ cache_loc,
    const float* __restrict__ cos_sin, int rope, const float* __restrict__ k_scale, const float* __restrict__ v_scale,
    __nv_fp8x2_e4m3* __restrict__ q_out, __nv_fp8x2_e4m3* __restrict__ k_cache, __nv_fp8x2_e4m3* __restrict__ v_cache) {
  pdl_launch();
  const int t = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
  float c = 1.f, s = 0.f;
  int64_t pos = 0;
  pdl_wait();
  float2 x = *reinterpret_cast<const float2*>(qkv + (size_t)t * ld + w * 64 + 2 * lane);
  if (w < 18) {
    const float r = rsqrtf(warp_sum(x.x * x.x + x.y * x.y) * (1.f / 64.f) + 1e-5f);
    x.x *= r; x.y *= r;
    if (rope) {
      pos = positions[t];
      c = cos_sin[pos * 64 + lane];
      s = cos_sin[pos * 64 + 32 + lane];
      x = make_float2(x.x * c - x.y * s, x.x * s + x.y * c);
    }
  }
  if (w < 16) {
    q_out[(size_t)t * 512 + w * 32 + lane] = __nv_fp8x2_e4m3(x);
  } else {
    const int64_t loc = cache_loc[t];
    const float sc = (w < 18) ? *k_scale : *v_scale;
    x.x = x.x / sc; x.y = x.y / sc;
    __nv_fp8x2_e4m3* dst = (w < 18) ? k_cache : v_cache;
    dst[loc * 64 + (w & 1) * 32 + lane] = __nv_fp8x2_e4m3(x);
  }
}

void qk_post(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor cos_sin, int64_t rope,
             torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor q_out, torch::Tensor k_cache, torch::Tensor v_cache) {
  const int T = q_out.size(0);
  launch_pdl(qk_post_kernel, dim3(T), dim3(640), (const float*)qkv.data_ptr<float>(), (int)qkv.stride(0),
             (const int64_t*)positions.data_ptr<int64_t>(), (const int64_t*)cache_loc.data_ptr<int64_t>(),
             (const float*)cos_sin.data_ptr<float>(), (int)rope, (const float*)k_scale.data_ptr<float>(),
             (const float*)v_scale.data_ptr<float>(), reinterpret_cast<__nv_fp8x2_e4m3*>(q_out.data_ptr()),
             reinterpret_cast<__nv_fp8x2_e4m3*>(k_cache.data_ptr()), reinterpret_cast<__nv_fp8x2_e4m3*>(v_cache.data_ptr()));
}

// One CTA per token, one warp per head: out = rmsnorm(attn) * sigmoid(gate), BF16.
__global__ void __launch_bounds__(512) norm_gate_kernel(
    const __nv_bfloat162* __restrict__ attn, const float* __restrict__ gate, int ld, __nv_bfloat162* __restrict__ out) {
  pdl_launch();
  const int t = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
  pdl_wait();
  const float2 x = __bfloat1622float2(attn[(size_t)t * 512 + w * 32 + lane]);
  const float2 g = *reinterpret_cast<const float2*>(gate + (size_t)t * ld + w * 64 + 2 * lane);
  const float r = rsqrtf(warp_sum(x.x * x.x + x.y * x.y) * (1.f / 64.f) + 1e-5f);
  out[(size_t)t * 512 + w * 32 + lane] =
      __floats2bfloat162_rn(x.x * r / (1.f + __expf(-g.x)), x.y * r / (1.f + __expf(-g.y)));
}

void norm_gate(torch::Tensor attn, torch::Tensor gate, torch::Tensor out) {
  const int T = out.size(0);
  launch_pdl(norm_gate_kernel, dim3(T), dim3(512), reinterpret_cast<const __nv_bfloat162*>(attn.data_ptr()),
             (const float*)gate.data_ptr<float>(), (int)gate.stride(0), reinterpret_cast<__nv_bfloat162*>(out.data_ptr()));
}

__device__ __forceinline__ float block_sum(float v, float* red) {
  v = warp_sum(v);
  const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
  __syncthreads();
  if (lane == 0) red[w] = v;
  __syncthreads();
  v = lane < (blockDim.x >> 5) ? red[lane] : 0.f;
  return warp_sum(v);
}

// One CTA (1024 threads) per row of 8192: f = branch * bgain (branch zero past nb columns),
// s' = alpha * s + beta * f * rsqrt(mean(f^2) + 1e-8), h = s' * rsqrt(mean(s'^2) + 1e-5) * ngain.
__device__ __forceinline__ float4 ld_branch4(const float* p) { return *reinterpret_cast<const float4*>(p); }
__device__ __forceinline__ float4 ld_branch4(const __nv_bfloat16* p) {
  const uint2 u = *reinterpret_cast<const uint2*>(p);
  const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
  const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
  return make_float4(a.x, a.y, b.x, b.y);
}
// Z: each row's CTA also zeroes zn float4 of zb (bwq's red targets; bwq writes only after its griddepcontrol.wait).
template <typename BT, bool KEEP, bool Z = false>
__global__ void __launch_bounds__(1024) boundary_kernel(
    const float* __restrict__ stream, const BT* __restrict__ branch, int nb, int ldb, const float* __restrict__ bgain,
    const float* __restrict__ alpha, const float* __restrict__ beta, const float* __restrict__ ngain,
    float* __restrict__ s_out, __nv_bfloat16* __restrict__ h_out, float4* __restrict__ zb, int zn) {
  __shared__ float red[32];
  pdl_launch();
  const int t = blockIdx.x, i = threadIdx.x;
  if (Z)
    for (int k = i; k < zn; k += 1024) zb[(size_t)t * zn + k] = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 al[2], be[2], gb[2], gn[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int c = 4 * i + 4096 * j;
    al[j] = *reinterpret_cast<const float4*>(alpha + c);
    be[j] = *reinterpret_cast<const float4*>(beta + c);
    gn[j] = *reinterpret_cast<const float4*>(ngain + c);
    gb[j] = bgain ? *reinterpret_cast<const float4*>(bgain + c) : make_float4(1.f, 1.f, 1.f, 1.f);
  }
  // The residual stream comes from a kernel that finished before the previous one started (or from the call's
  // input), so its loads go out before the programmatic-launch wait.
  // (pdl_wait_after: a plain wait is hoisted above them by ptxas)
  float4 f[2], s[2];
  uint32_t dep = 0;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    s[j] = *reinterpret_cast<const float4*>(stream + (size_t)t * 8192 + 4 * i + 4096 * j);
    dep ^= fbits(s[j]);
  }
  pdl_wait_after(nb, dep);
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int c = 4 * i + 4096 * j;
    f[j] = c < nb ? ld_branch4(branch + (size_t)t * ldb + c) : make_float4(0.f, 0.f, 0.f, 0.f);
    f[j].x *= gb[j].x; f[j].y *= gb[j].y; f[j].z *= gb[j].z; f[j].w *= gb[j].w;
    ss += f[j].x * f[j].x + f[j].y * f[j].y + f[j].z * f[j].z + f[j].w * f[j].w;
  }
  const float r1 = rsqrtf(block_sum(ss, red) * (1.f / 8192.f) + 1e-8f);
  float s2 = 0.f;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    s[j].x = al[j].x * s[j].x + be[j].x * (f[j].x * r1);
    s[j].y = al[j].y * s[j].y + be[j].y * (f[j].y * r1);
    s[j].z = al[j].z * s[j].z + be[j].z * (f[j].z * r1);
    s[j].w = al[j].w * s[j].w + be[j].w * (f[j].w * r1);
    s2 += s[j].x * s[j].x + s[j].y * s[j].y + s[j].z * s[j].z + s[j].w * s[j].w;
  }
  const float r2 = rsqrtf(block_sum(s2, red) * (1.f / 8192.f) + 1e-5f);
  // KEEP: as boundary_j_kernel, s_out stored evict_last for the post-FFN boundary's read.
  uint64_t pol = 0;
  if (KEEP) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int c = 4 * i + 4096 * j;
    if (KEEP)
      asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;\n"
                   :: "l"(s_out + (size_t)t * 8192 + c), "f"(s[j].x), "f"(s[j].y), "f"(s[j].z), "f"(s[j].w), "l"(pol)
                   : "memory");
    else
      *reinterpret_cast<float4*>(s_out + (size_t)t * 8192 + c) = s[j];
    __nv_bfloat162 h01 = __floats2bfloat162_rn(s[j].x * r2 * gn[j].x, s[j].y * r2 * gn[j].y);
    __nv_bfloat162 h23 = __floats2bfloat162_rn(s[j].z * r2 * gn[j].z, s[j].w * r2 * gn[j].w);
    uint2 hv;
    hv.x = *reinterpret_cast<uint32_t*>(&h01);
    hv.y = *reinterpret_cast<uint32_t*>(&h23);
    *reinterpret_cast<uint2*>(h_out + (size_t)t * 8192 + c) = hv;
  }
}

// Up to 8 tokens, one CTA of 1024 threads after the pooler+router GEMV: the pre-expert RMSNorm of
// each token's pooler columns (x gain, to BF16), its router scores (sigmoid(mult * (hi + lo)) + bias),
// biased top-8 and renormalized weights, then the per-local-expert route lists for the expert GEMVs.
__global__ void __launch_bounds__(1024) moe_prep_kernel(
    const float* __restrict__ pr, const float* __restrict__ gain, const float* __restrict__ bias,
    const int* __restrict__ lstart_ptr, int T, int tt, int max_items, float mult, int permute,
    __nv_bfloat16* __restrict__ x, int* __restrict__ ids, float* __restrict__ tw, int4* __restrict__ items,
    int* __restrict__ perm) {
  constexpr int D = 4096, E = 256, LD = D + 2 * E;
  __shared__ float red[8][4];
  __shared__ int sid[64];
  __shared__ int cnt[32], start[32], fill[32];
  __shared__ float4 sgain[D / 4];
  __shared__ float sbias[E];
  pdl_launch();
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
  const int tok = w >> 2, j = tid & 127;
  sgain[tid] = reinterpret_cast<const float4*>(gain)[tid];
  if (tid < E) sbias[tid] = bias[tid];
  if (tid < 32) { cnt[tid] = 0; fill[tid] = 0; }
  // This CTA's 8 tokens.
  const int base = blockIdx.x * 8, TL = min(8, T - base);
  pr += (size_t)base * LD;
  x += (size_t)base * D;
  ids += base * 8;
  tw += base * 8;
  __syncthreads();
  pdl_wait();
  const int lstart = *lstart_ptr;
  // Routing first, on warps 31 - t, so at small T it runs beside the norm; lane holds experts lane + 32 i.
  const int rt = 31 - w;
  if (rt < TL) {
    float sc[8], bv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int e = lane + 32 * i;
      const float l = pr[(size_t)rt * LD + D + e] + pr[(size_t)rt * LD + D + E + e];
      sc[i] = 1.f / (1.f + expf(-l * mult));
      bv[i] = sc[i] + sbias[e];
    }
    float picked = 0.f, total = 0.f;
    int mine = -1;
    for (int k = 0; k < 8; ++k) {
      float best = -INFINITY;
      int bi = 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) if (bv[i] > best) { best = bv[i]; bi = i; }
      int be = lane + 32 * bi;
      float bb = best;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float ob = __shfl_xor_sync(0xffffffffu, bb, o);
        const int oe = __shfl_xor_sync(0xffffffffu, be, o);
        if (ob > bb || (ob == bb && oe < be)) { bb = ob; be = oe; }
      }
      const int owner = be & 31, slot = be >> 5;
      float s = 0.f;
      if (lane == owner) {
#pragma unroll
        for (int i = 0; i < 8; ++i) if (i == slot) { s = sc[i]; bv[i] = -INFINITY; }
      }
      s = __shfl_sync(0xffffffffu, s, owner);
      total += s;
      if (lane == k) { picked = s; mine = be; }
    }
    if (lane < 8) {
      ids[rt * 8 + lane] = mine;
      tw[rt * 8 + lane] = picked / (total + 1e-15f);
      sid[rt * 8 + lane] = mine;
    }
  }
  // Pre-expert norm: 4 warps per token.
  float4 p[8];
  float ss = 0.f;
  if (tok < TL) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      p[i] = *reinterpret_cast<const float4*>(pr + (size_t)tok * LD + 4 * j + 512 * i);
      ss += p[i].x * p[i].x + p[i].y * p[i].y + p[i].z * p[i].z + p[i].w * p[i].w;
    }
  }
  ss = warp_sum(ss);
  if (lane == 0) red[tok][w & 3] = ss;
  __syncthreads();
  if (tok < TL) {
    const float inv = rsqrtf((red[tok][0] + red[tok][1] + red[tok][2] + red[tok][3]) * (1.f / D) + 1e-5f);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float4 gi = sgain[j + 128 * i];
      __nv_bfloat162 a = __floats2bfloat162_rn(p[i].x * inv * gi.x, p[i].y * inv * gi.y);
      __nv_bfloat162 b = __floats2bfloat162_rn(p[i].z * inv * gi.z, p[i].w * inv * gi.w);
      if (permute) {
        // K-permuted for the wgmma experts (kpos_wg): these 4 consecutive k land as pairs at pk and pk + 8.
        const int k = 4 * j + 512 * i, pk = (k & ~63) | (((k >> 2) & 3) << 4) | (((k >> 4) & 3) << 1);
        __nv_bfloat16* xr = x + (size_t)tok * D + pk;
        *reinterpret_cast<__nv_bfloat162*>(xr) = a;
        *reinterpret_cast<__nv_bfloat162*>(xr + 8) = b;
      } else {
        uint2 v;
        v.x = *reinterpret_cast<uint32_t*>(&a);
        v.y = *reinterpret_cast<uint32_t*>(&b);
        *reinterpret_cast<uint2*>(x + (size_t)tok * D + 4 * j + 512 * i) = v;
      }
    }
  }
  if (gridDim.x > 1) return;  // route lists from route_kernel
  __syncthreads();
  const int R = T * 8;
  if (tid < R) {
    const unsigned e = (unsigned)(sid[tid] - lstart);
    if (e < 32u) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  if (tid == 0) {
    int s = 0, it = 0;
    for (int e = 0; e < 32; ++e) {
      start[e] = s;
      const int c = cnt[e];
      for (int q = 0; q < c; q += tt) items[it++] = make_int4(e, s + q, min(tt, c - q), 0);
      s += c;
    }
    for (; it < max_items; ++it) items[it] = make_int4(0, 0, 0, 0);
  }
  __syncthreads();
  if (tid < R) {
    const unsigned e = (unsigned)(sid[tid] - lstart);
    if (e < 32u) perm[start[e] + atomicAdd(&fill[e], 1)] = tid;
  }
}

void moe_prep(torch::Tensor pr, torch::Tensor gain, torch::Tensor bias, torch::Tensor lstart, int64_t tt,
              double mult, int64_t permute, torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor items,
              torch::Tensor perm) {
  const int T = x.size(0);
  launch_pdl(moe_prep_kernel, dim3((T + 7) / 8), dim3(1024), (const float*)pr.data_ptr<float>(),
             (const float*)gain.data_ptr<float>(), (const float*)bias.data_ptr<float>(),
             (const int*)lstart.data_ptr<int>(), T, (int)tt, (int)items.size(0), (float)mult, (int)permute,
             reinterpret_cast<__nv_bfloat16*>(x.data_ptr()), ids.data_ptr<int>(), tw.data_ptr<float>(),
             reinterpret_cast<int4*>(items.data_ptr<int>()), perm.data_ptr<int>());
}

// moe_prep8: up to 8 tokens, one CTA of 1024 threads after the pooler+router GEMV: the pre-expert RMSNorm of
// each token's pooler columns (x gain, to BF16), its router scores (sigmoid(mult * (hi + lo)) + bias),
// biased top-8 and renormalized weights, then the per-local-expert route lists for the expert GEMVs.
__global__ void __launch_bounds__(1024) moe_prep8_kernel(
    const float* __restrict__ pr, const float* __restrict__ gain, const float* __restrict__ bias,
    const int* __restrict__ lstart_ptr, int T, int tt, int max_items, float mult, int permute,
    __nv_bfloat16* __restrict__ x, int* __restrict__ ids, float* __restrict__ tw, int4* __restrict__ items,
    int* __restrict__ perm) {
  constexpr int D = 4096, E = 256, LD = D + 2 * E;
  __shared__ float red[8][4];
  __shared__ int sid[64];
  __shared__ float swt[64];
  __shared__ int cnt[32], start[32], fill[32];
  __shared__ float4 sgain[D / 4];
  __shared__ float sbias[E];
  pdl_launch();
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
  const int tok = w >> 2, j = tid & 127;
  sgain[tid] = reinterpret_cast<const float4*>(gain)[tid];
  if (tid < E) sbias[tid] = bias[tid];
  if (tid < 32) { cnt[tid] = 0; fill[tid] = 0; }
  // This CTA's 8 tokens.
  const int base = blockIdx.x * 8, TL = min(8, T - base);
  pr += (size_t)base * LD;
  x += (size_t)base * D;
  ids += base * 8;
  tw += base * 8;
  __syncthreads();
  pdl_wait();
  const int lstart = *lstart_ptr;
  // Routing first, on warps 31 - t, so at small T it runs beside the norm; lane holds experts lane + 32 i.
  const int rt = 31 - w;
  if (rt < TL) {
    float sc[8];
    unsigned key[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int e = lane + 32 * i;
      const float l = pr[(size_t)rt * LD + D + e] + pr[(size_t)rt * LD + D + E + e];
      sc[i] = 1.f / (1.f + expf(-l * mult));
      // Order-preserving key of the biased score; the low byte (255 - e) breaks ties to the lower expert.
      const unsigned u = __float_as_uint(sc[i] + sbias[e]);
      key[i] = (((u & 0x80000000u) ? ~u : (u | 0x80000000u)) & 0xFFFFFF00u) | (255u - e);
    }
    float mysum = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      unsigned m = key[0];
#pragma unroll
      for (int i = 1; i < 8; ++i) m = max(m, key[i]);
      const unsigned wm = __reduce_max_sync(0xffffffffu, m);
      const int be = 255 - (int)(wm & 0xFFu);
      if (lane == (be & 31)) {
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) if (i == (be >> 5)) { s = sc[i]; key[i] = 0u; }
        mysum += s;
        swt[rt * 8 + k] = s;
      }
      if (lane == k) sid[rt * 8 + k] = be;
    }
    const float total = warp_sum(mysum);
    __syncwarp();
    if (lane < 8) {
      ids[rt * 8 + lane] = sid[rt * 8 + lane];
      tw[rt * 8 + lane] = swt[rt * 8 + lane] / (total + 1e-15f);
    }
  }
  // Pre-expert norm: 4 warps per token.
  float4 p[8];
  float ss = 0.f;
  if (tok < TL) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      p[i] = *reinterpret_cast<const float4*>(pr + (size_t)tok * LD + 4 * j + 512 * i);
      ss += p[i].x * p[i].x + p[i].y * p[i].y + p[i].z * p[i].z + p[i].w * p[i].w;
    }
  }
  ss = warp_sum(ss);
  if (lane == 0) red[tok][w & 3] = ss;
  __syncthreads();
  if (tok < TL) {
    const float inv = rsqrtf((red[tok][0] + red[tok][1] + red[tok][2] + red[tok][3]) * (1.f / D) + 1e-5f);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float4 gi = sgain[j + 128 * i];
      __nv_bfloat162 a = __floats2bfloat162_rn(p[i].x * inv * gi.x, p[i].y * inv * gi.y);
      __nv_bfloat162 b = __floats2bfloat162_rn(p[i].z * inv * gi.z, p[i].w * inv * gi.w);
      if (permute) {
        // K-permuted for the wgmma experts (kpos_wg): these 4 consecutive k land as pairs at pk and pk + 8.
        const int k = 4 * j + 512 * i, pk = (k & ~63) | (((k >> 2) & 3) << 4) | (((k >> 4) & 3) << 1);
        __nv_bfloat16* xr = x + (size_t)tok * D + pk;
        *reinterpret_cast<__nv_bfloat162*>(xr) = a;
        *reinterpret_cast<__nv_bfloat162*>(xr + 8) = b;
      } else {
        uint2 v;
        v.x = *reinterpret_cast<uint32_t*>(&a);
        v.y = *reinterpret_cast<uint32_t*>(&b);
        *reinterpret_cast<uint2*>(x + (size_t)tok * D + 4 * j + 512 * i) = v;
      }
    }
  }
  __syncthreads();
  const int R = T * 8;
  if (tid < R) {
    const unsigned e = (unsigned)(sid[tid] - lstart);
    if (e < 32u) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  if (w == 0) {
    // Lane e: expert e's routes start at the exclusive scan of the counts, its items at that of
    // ceil(count / tt); unused items are zeroed.
    const int c = cnt[lane], ni = (c + tt - 1) / tt;
    int s = c, n = ni;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int s2 = __shfl_up_sync(0xffffffffu, s, o), n2 = __shfl_up_sync(0xffffffffu, n, o);
      if (lane >= o) { s += s2; n += n2; }
    }
    const int s0 = s - c, it0 = n - ni, nitems = __shfl_sync(0xffffffffu, n, 31);
    start[lane] = s0;
    for (int q = 0; q < ni; ++q) items[it0 + q] = make_int4(lane, s0 + q * tt, min(tt, c - q * tt), 0);
    for (int it = nitems + lane; it < max_items; it += 32) items[it] = make_int4(0, 0, 0, 0);
  }
  __syncthreads();
  if (tid < R) {
    const unsigned e = (unsigned)(sid[tid] - lstart);
    if (e < 32u) perm[start[e] + atomicAdd(&fill[e], 1)] = tid;
  }
}

void moe_prep8(torch::Tensor pr, torch::Tensor gain, torch::Tensor bias, torch::Tensor lstart, int64_t tt,
              double mult, int64_t permute, torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor items,
              torch::Tensor perm) {
  const int T = x.size(0);
  launch_pdl(moe_prep8_kernel, dim3(1), dim3(1024), (const float*)pr.data_ptr<float>(),
             (const float*)gain.data_ptr<float>(), (const float*)bias.data_ptr<float>(),
             (const int*)lstart.data_ptr<int>(), T, (int)tt, (int)items.size(0), (float)mult, (int)permute,
             reinterpret_cast<__nv_bfloat16*>(x.data_ptr()), ids.data_ptr<int>(), tw.data_ptr<float>(),
             reinterpret_cast<int4*>(items.data_ptr<int>()), perm.data_ptr<int>());
}

// moe_prep1: many tokens, one token per CTA of 128 threads so the grid spans every SM: the pre-expert
// RMSNorm of its pooler columns (x gain, to BF16) and, on warp 0, its biased top-8 (moe_prep8's keys) and
// renormalized weights. The route lists come from route_kernel.
// RW: a fifth warp (4) routes, so warps 0-3 (the norm) never wait for it; they sync on named barrier 1.
// NP > 0 (bwq): pr is NP BF16 split partials (split stride sp), rl NR FP32 split partials (split stride sr), summed here.
template <int NP, int NR>
__global__ void __launch_bounds__(160) moe_prep1_kernel(
    const float* __restrict__ pr, int ldp, const float* __restrict__ rl, int ldr, int mode,
    const float* __restrict__ gain, const float* __restrict__ bias, float mult,
    int permute, __nv_bfloat16* __restrict__ x, int* __restrict__ ids, float* __restrict__ tw, int sp, int sr) {
  // pr: the pooler output (row stride ldp); rl: the router's hi | lo logits (row stride ldr).
  // mode bit 0: routing (ids, tw); bit 1: the pre-expert norm (x).
  constexpr int D = 4096, E = 256;
  __shared__ float red[4];
  pdl_launch();
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, t = blockIdx.x;
  float4 gi[8];
  if (w < 4) {
#pragma unroll
    for (int i = 0; i < 8; ++i) gi[i] = reinterpret_cast<const float4*>(gain)[tid + 128 * i];
  }
  float bs[8];
  if (w == 4) {
#pragma unroll
    for (int i = 0; i < 8; ++i) bs[i] = bias[lane + 32 * i];
  }
  pdl_wait();
  pr = NP ? reinterpret_cast<const float*>(reinterpret_cast<const __nv_bfloat16*>(pr) + (size_t)t * ldp) : pr + (size_t)t * ldp;
  rl += (size_t)t * ldr;
  float lg[8];
  if (w == 4 && (mode & 1)) {
    if (NR) {
      float v[NR > 0 ? NR : 1][16];
#pragma unroll
      for (int s = 0; s < NR; ++s)
#pragma unroll
        for (int i = 0; i < 16; ++i) v[s][i] = rl[(size_t)s * sr + (i >> 3) * E + lane + 32 * (i & 7)];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        lg[i] = v[0][i];
        lg[i] += v[0][8 + i];
#pragma unroll
        for (int s = 1; s < NR; ++s) {
          lg[i] += v[s][i];
          lg[i] += v[s][8 + i];
        }
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) lg[i] = rl[lane + 32 * i];
#pragma unroll
      for (int i = 0; i < 8; ++i) lg[i] += rl[E + lane + 32 * i];
    }
  }
  float4 p[8];
  float ss = 0.f;
  if ((mode & 2) && w < 4) {
    if (NP) {
      const __nv_bfloat16* pb = reinterpret_cast<const __nv_bfloat16*>(pr) + 4 * tid;
      uint2 u[NP > 0 ? NP : 1][8];
#pragma unroll
      for (int s = 0; s < NP; ++s)
#pragma unroll
        for (int i = 0; i < 8; ++i) u[s][i] = *reinterpret_cast<const uint2*>(pb + (size_t)s * sp + 512 * i);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        p[i] = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int s = 0; s < NP; ++s) {
          const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u[s][i].x));
          const float2 c = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u[s][i].y));
          p[i].x += a.x;
          p[i].y += a.y;
          p[i].z += c.x;
          p[i].w += c.y;
        }
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) p[i] = *reinterpret_cast<const float4*>(pr + 4 * tid + 512 * i);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += p[i].x * p[i].x + p[i].y * p[i].y + p[i].z * p[i].z + p[i].w * p[i].w;
    ss = warp_sum(ss);
    if (lane == 0) red[w] = ss;
  }
  if (w == 4 && (mode & 1)) {
    float sc[8];
    unsigned key[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int e = lane + 32 * i;
      const float l = lg[i];
      // Fast intrinsics and a rolled selection loop below: this code first runs after the programmatic-launch
      // wait from a cold instruction cache, on the critical path.
      sc[i] = __fdividef(1.f, 1.f + __expf(-l * mult));
      // Order-preserving key of the biased score; the low byte (255 - e) breaks ties to the lower expert.
      const unsigned u = __float_as_uint(sc[i] + bs[i]);
      key[i] = (((u & 0x80000000u) ? ~u : (u | 0x80000000u)) & 0xFFFFFF00u) | (255u - e);
    }
    // SELQ: a round's dependent chain is only max -> warp max -> clear (keys are unique); lane k keeps round k's key
    // and the scores are gathered once after the 8 rounds.
    unsigned mykey = 0u;
#pragma unroll 1
    for (int k = 0; k < 8; ++k) {
      const unsigned m = max(max(max(key[0], key[1]), max(key[2], key[3])), max(max(key[4], key[5]), max(key[6], key[7])));
      const unsigned wm = __reduce_max_sync(0xffffffffu, m);
#pragma unroll
      for (int i = 0; i < 8; ++i) key[i] = key[i] == wm ? 0u : key[i];
      if (lane == k) mykey = wm;
    }
    const int mid = 255 - (int)(mykey & 0xFFu);
    float mine = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float v = __shfl_sync(0xffffffffu, sc[i], mid & 31);
      if ((mid >> 5) == i) mine = v;
    }
    // the 8 selected scores summed in selection order, as before
    float total = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) total += __shfl_sync(0xffffffffu, mine, k);
    if (lane < 8) {
      ids[t * 8 + lane] = mid;
      tw[t * 8 + lane] = mine / (total + 1e-15f);
    }
  }
  if (!(mode & 2) || w == 4) return;
  asm volatile("bar.sync 1, 128;\n" ::: "memory");
  const float inv = rsqrtf((red[0] + red[1] + red[2] + red[3]) * (1.f / D) + 1e-5f);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    __nv_bfloat162 a = __floats2bfloat162_rn(p[i].x * inv * gi[i].x, p[i].y * inv * gi[i].y);
    __nv_bfloat162 b = __floats2bfloat162_rn(p[i].z * inv * gi[i].z, p[i].w * inv * gi[i].w);
    if (permute) {
      const int k = 4 * tid + 512 * i, pk = (k & ~63) | (((k >> 2) & 3) << 4) | (((k >> 4) & 3) << 1);
      __nv_bfloat16* xr = x + (size_t)t * D + pk;
      *reinterpret_cast<__nv_bfloat162*>(xr) = a;
      *reinterpret_cast<__nv_bfloat162*>(xr + 8) = b;
    } else {
      uint2 v;
      v.x = *reinterpret_cast<uint32_t*>(&a);
      v.y = *reinterpret_cast<uint32_t*>(&b);
      *reinterpret_cast<uint2*>(x + (size_t)t * D + 4 * tid + 512 * i) = v;
    }
  }
}

void moe_prep1(torch::Tensor pr, torch::Tensor gain, torch::Tensor bias, double mult, int64_t permute, torch::Tensor x,
               torch::Tensor ids, torch::Tensor tw) {
  const int T = x.size(0);
  const float* p = (const float*)pr.data_ptr<float>();
  const int ld = (int)pr.stride(0);
  launch_pdl(moe_prep1_kernel<0, 0>, dim3(T), dim3(160), p, ld, p + 4096, ld, 3,
             (const float*)gain.data_ptr<float>(), (const float*)bias.data_ptr<float>(), (float)mult, (int)permute,
             reinterpret_cast<__nv_bfloat16*>(x.data_ptr()), ids.data_ptr<int>(), tw.data_ptr<float>(), 0, 0);
}

// The same kernel over bwq's split partials: pp [7][T][4096] BF16, rp [9][T][512] FP32.
void moe_prep1q(torch::Tensor pp, torch::Tensor rp, torch::Tensor gain, torch::Tensor bias, double mult, int64_t permute,
                torch::Tensor x, torch::Tensor ids, torch::Tensor tw) {
  const int T = x.size(0);
  TORCH_CHECK(pp.numel() == (int64_t)T * 4096 && rp.numel() == (int64_t)T * 512, "moe_prep1q: unsupported splits");
  launch_pdl(moe_prep1_kernel<1, 1>, dim3(T), dim3(160), (const float*)pp.data_ptr(), 4096, (const float*)rp.data_ptr<float>(),
             512, 3, (const float*)gain.data_ptr<float>(), (const float*)bias.data_ptr<float>(), (float)mult, (int)permute,
             reinterpret_cast<__nv_bfloat16*>(x.data_ptr()), ids.data_ptr<int>(), tw.data_ptr<float>(), T * 4096, T * 512);
}

// The same kernel over separate pooler and router outputs; mode 1 routing only, 2 the norm only.
void moe_prep1s(torch::Tensor pool, torch::Tensor rl, int64_t mode, torch::Tensor gain, torch::Tensor bias,
                double mult, int64_t permute, torch::Tensor x, torch::Tensor ids, torch::Tensor tw) {
  const int T = ids.size(0);
  launch_pdl(moe_prep1_kernel<0, 0>, dim3(T), dim3(160), (const float*)pool.data_ptr<float>(), (int)pool.stride(0),
             (const float*)rl.data_ptr<float>(), (int)rl.stride(0), (int)mode,
             (const float*)gain.data_ptr<float>(), (const float*)bias.data_ptr<float>(), (float)mult, (int)permute,
             reinterpret_cast<__nv_bfloat16*>(x.data_ptr()), ids.data_ptr<int>(), tw.data_ptr<float>(), 0, 0);
}

// The same boundary as a cluster of 8 CTAs (128 threads, 1024 columns each) per row. With u = alpha s
// and w = beta f, s' = u + r1 w, so both norms come from one DSMEM exchange of four sums:
// sum f^2, sum u^2, sum u w and sum w^2.
__global__ void __cluster_dims__(8, 1, 1) __launch_bounds__(128) boundary_cluster_kernel(
    const float* __restrict__ stream, const float* __restrict__ branch, int nb, int ldb, const float* __restrict__ bgain,
    const float* __restrict__ alpha, const float* __restrict__ beta, const float* __restrict__ ngain,
    float* __restrict__ s_out, __nv_bfloat16* __restrict__ h_out) {
  __shared__ float4 tab[32];  // [rank][warp]: every warp's four sums, pushed by each rank into every rank
  pdl_launch();
  // every CTA of the cluster has started before any writes another's shared memory (waited just before the push)
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
  cg::cluster_group cluster = cg::this_cluster();
  const int rank = cluster.block_rank();
  const int t = blockIdx.x >> 3, i = threadIdx.x, w_ = i >> 5, lane = i & 31;
  float4 al[2], be[2], gb[2], gn[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int c = rank * 1024 + 4 * i + 512 * j;
    al[j] = *reinterpret_cast<const float4*>(alpha + c);
    be[j] = *reinterpret_cast<const float4*>(beta + c);
    gn[j] = *reinterpret_cast<const float4*>(ngain + c);
    gb[j] = bgain ? *reinterpret_cast<const float4*>(bgain + c) : make_float4(1.f, 1.f, 1.f, 1.f);
  }
  // The weights' loads go out before the programmatic-launch wait, and so do the residual stream's when it is the
  // call's input (no bgain: the post-attention boundary); otherwise it is an earlier kernel's output, read after.
  float4 sl[2];
  const bool pre_s = bgain == nullptr;
  uint32_t dep = 0;
#pragma unroll
  for (int j = 0; j < 2; ++j) dep ^= fbits(al[j]) ^ fbits(be[j]) ^ fbits(gn[j]) ^ fbits(gb[j]);
  if (pre_s) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      sl[j] = *reinterpret_cast<const float4*>(stream + (size_t)t * 8192 + rank * 1024 + 4 * i + 512 * j);
      dep ^= fbits(sl[j]);
    }
  }
  pdl_wait_after(nb, dep);
  if (!pre_s) {
#pragma unroll
    for (int j = 0; j < 2; ++j) sl[j] = *reinterpret_cast<const float4*>(stream + (size_t)t * 8192 + rank * 1024 + 4 * i + 512 * j);
  }
  float u[2][4], w[2][4];
  float sff = 0.f, suu = 0.f, suw = 0.f, sww = 0.f;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int c = rank * 1024 + 4 * i + 512 * j;
    const float4 s = sl[j];
    const float4 f = c < nb ? *reinterpret_cast<const float4*>(branch + (size_t)t * ldb + c) : make_float4(0.f, 0.f, 0.f, 0.f);
    const float fv[4] = {f.x * gb[j].x, f.y * gb[j].y, f.z * gb[j].z, f.w * gb[j].w};
    const float sv[4] = {s.x, s.y, s.z, s.w};
    const float av[4] = {al[j].x, al[j].y, al[j].z, al[j].w};
    const float bv[4] = {be[j].x, be[j].y, be[j].z, be[j].w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      u[j][k] = av[k] * sv[k];
      w[j][k] = bv[k] * fv[k];
      sff += fv[k] * fv[k];
      suu += u[j][k] * u[j][k];
      suw += u[j][k] * w[j][k];
      sww += w[j][k] * w[j][k];
    }
  }
  sff = warp_sum(sff); suu = warp_sum(suu); suw = warp_sum(suw); sww = warp_sum(sww);
  // One exchange: lanes 0-7 of each warp push its sums into rank lane's table, then one cluster barrier; no CTA
  // reads another's shared memory, so none has to wait for the others' reads before it exits.
  asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
  if (lane < 8) *cluster.map_shared_rank(&tab[rank * 4 + w_], lane) = make_float4(sff, suu, suw, sww);
  asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
  asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  float4 S = tab[0];
#pragma unroll
  for (int k = 1; k < 32; ++k) {
    const float4 p = tab[k];
    S.x += p.x; S.y += p.y; S.z += p.z; S.w += p.w;
  }
  const float r1 = rsqrtf(S.x * (1.f / 8192.f) + 1e-8f);
  const float ss = S.y + 2.f * r1 * S.z + r1 * r1 * S.w;
  const float r2 = rsqrtf(fmaxf(ss, 0.f) * (1.f / 8192.f) + 1e-5f);
  // The post-attention boundary's stream is read again by the post-FFN boundary after the expert weights pass
  // through L2, so it is stored evict_last (as boundary_j_kernel's KEEP).
  uint64_t pol = 0;
  if (pre_s) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int c = rank * 1024 + 4 * i + 512 * j;
    float4 s;
    s.x = u[j][0] + w[j][0] * r1; s.y = u[j][1] + w[j][1] * r1;
    s.z = u[j][2] + w[j][2] * r1; s.w = u[j][3] + w[j][3] * r1;
    if (pre_s)
      asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;\n"
                   :: "l"(s_out + (size_t)t * 8192 + c), "f"(s.x), "f"(s.y), "f"(s.z), "f"(s.w), "l"(pol)
                   : "memory");
    else
      *reinterpret_cast<float4*>(s_out + (size_t)t * 8192 + c) = s;
    __nv_bfloat162 h01 = __floats2bfloat162_rn(s.x * r2 * gn[j].x, s.y * r2 * gn[j].y);
    __nv_bfloat162 h23 = __floats2bfloat162_rn(s.z * r2 * gn[j].z, s.w * r2 * gn[j].w);
    uint2 hv;
    hv.x = *reinterpret_cast<uint32_t*>(&h01);
    hv.y = *reinterpret_cast<uint32_t*>(&h23);
    *reinterpret_cast<uint2*>(h_out + (size_t)t * 8192 + c) = hv;
  }
}

void boundary(torch::Tensor stream, torch::Tensor branch, int64_t nb, torch::Tensor bgain, int64_t use_bgain,
              torch::Tensor alpha, torch::Tensor beta, torch::Tensor ngain, torch::Tensor s_out, torch::Tensor h_out) {
  const int T = s_out.size(0);
  launch_pdl(boundary_cluster_kernel, dim3(T * 8), dim3(128), (const float*)stream.data_ptr<float>(),
             (const float*)branch.data_ptr<float>(), (int)nb, (int)branch.stride(0),
             use_bgain ? (const float*)bgain.data_ptr<float>() : (const float*)nullptr,
             (const float*)alpha.data_ptr<float>(), (const float*)beta.data_ptr<float>(),
             (const float*)ngain.data_ptr<float>(), s_out.data_ptr<float>(),
             reinterpret_cast<__nv_bfloat16*>(h_out.data_ptr()));
}

// As boundary_kernel with 2048 / J threads per row (J float4 of the row per thread), so several rows' CTAs fit on
// an SM (and beside the GEMM before it); the per-column vectors are read at use (L1/L2-resident, shared by all rows).
template <typename BT, int J, bool KEEP>
__global__ void __launch_bounds__(2048 / J) boundary_j_kernel(
    const float* __restrict__ stream, const BT* __restrict__ branch, int nb, int ldb, const float* __restrict__ bgain,
    const float* __restrict__ alpha, const float* __restrict__ beta, const float* __restrict__ ngain,
    float* __restrict__ s_out, __nv_bfloat16* __restrict__ h_out) {
  constexpr int NT = 2048 / J;
  __shared__ float red[32];
  pdl_launch();
  const int t = blockIdx.x, i = threadIdx.x;
  // The stream's loads go out before the programmatic-launch wait (as boundary_kernel).
  float4 f[J], s[J];
  uint32_t dep = 0;
#pragma unroll
  for (int j = 0; j < J; ++j) {
    s[j] = *reinterpret_cast<const float4*>(stream + (size_t)t * 8192 + 4 * i + 4 * NT * j);
    dep ^= fbits(s[j]);
  }
  pdl_wait_after(nb, dep);
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < J; ++j) {
    const int c = 4 * i + 4 * NT * j;
    f[j] = c < nb ? ld_branch4(branch + (size_t)t * ldb + c) : make_float4(0.f, 0.f, 0.f, 0.f);
    if (bgain) {
      const float4 gb = __ldg(reinterpret_cast<const float4*>(bgain + c));
      f[j].x *= gb.x; f[j].y *= gb.y; f[j].z *= gb.z; f[j].w *= gb.w;
    }
    ss += f[j].x * f[j].x + f[j].y * f[j].y + f[j].z * f[j].z + f[j].w * f[j].w;
  }
  const float r1 = rsqrtf(block_sum(ss, red) * (1.f / 8192.f) + 1e-8f);
  float s2 = 0.f;
#pragma unroll
  for (int j = 0; j < J; ++j) {
    const int c = 4 * i + 4 * NT * j;
    const float4 al = __ldg(reinterpret_cast<const float4*>(alpha + c));
    const float4 be = __ldg(reinterpret_cast<const float4*>(beta + c));
    s[j].x = al.x * s[j].x + be.x * (f[j].x * r1);
    s[j].y = al.y * s[j].y + be.y * (f[j].y * r1);
    s[j].z = al.z * s[j].z + be.z * (f[j].z * r1);
    s[j].w = al.w * s[j].w + be.w * (f[j].w * r1);
    s2 += s[j].x * s[j].x + s[j].y * s[j].y + s[j].z * s[j].z + s[j].w * s[j].w;
  }
  const float r2 = rsqrtf(block_sum(s2, red) * (1.f / 8192.f) + 1e-5f);
  // KEEP: the post-attention stream is read again by the post-FFN boundary after the expert weights pass through
  // L2, so it is stored evict_last.
  uint64_t pol = 0;
  if (KEEP) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
#pragma unroll
  for (int j = 0; j < J; ++j) {
    const int c = 4 * i + 4 * NT * j;
    const float4 gn = __ldg(reinterpret_cast<const float4*>(ngain + c));
    if (KEEP)
      asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;\n"
                   :: "l"(s_out + (size_t)t * 8192 + c), "f"(s[j].x), "f"(s[j].y), "f"(s[j].z), "f"(s[j].w), "l"(pol)
                   : "memory");
    else
      *reinterpret_cast<float4*>(s_out + (size_t)t * 8192 + c) = s[j];
    __nv_bfloat162 h01 = __floats2bfloat162_rn(s[j].x * r2 * gn.x, s[j].y * r2 * gn.y);
    __nv_bfloat162 h23 = __floats2bfloat162_rn(s[j].z * r2 * gn.z, s[j].w * r2 * gn.w);
    uint2 hv;
    hv.x = *reinterpret_cast<uint32_t*>(&h01);
    hv.y = *reinterpret_cast<uint32_t*>(&h23);
    *reinterpret_cast<uint2*>(h_out + (size_t)t * 8192 + c) = hv;
  }
}

template <int J, bool KEEP>
static void boundary_j(torch::Tensor& stream, torch::Tensor& branch, int64_t nb, torch::Tensor& bgain, int64_t use_bgain,
                       torch::Tensor& alpha, torch::Tensor& beta, torch::Tensor& ngain, torch::Tensor& s_out,
                       torch::Tensor& h_out) {
  const int T = s_out.size(0);
  if (branch.scalar_type() == torch::kBFloat16)
    launch_pdl(boundary_j_kernel<__nv_bfloat16, J, KEEP>, dim3(T), dim3(2048 / J), (const float*)stream.data_ptr<float>(),
               reinterpret_cast<const __nv_bfloat16*>(branch.data_ptr()), (int)nb, (int)branch.stride(0),
               use_bgain ? (const float*)bgain.data_ptr<float>() : (const float*)nullptr,
               (const float*)alpha.data_ptr<float>(), (const float*)beta.data_ptr<float>(),
               (const float*)ngain.data_ptr<float>(), s_out.data_ptr<float>(),
               reinterpret_cast<__nv_bfloat16*>(h_out.data_ptr()));
  else
    launch_pdl(boundary_j_kernel<float, J, KEEP>, dim3(T), dim3(2048 / J), (const float*)stream.data_ptr<float>(),
               (const float*)branch.data_ptr<float>(), (int)nb, (int)branch.stride(0),
               use_bgain ? (const float*)bgain.data_ptr<float>() : (const float*)nullptr,
               (const float*)alpha.data_ptr<float>(), (const float*)beta.data_ptr<float>(),
               (const float*)ngain.data_ptr<float>(), s_out.data_ptr<float>(),
               reinterpret_cast<__nv_bfloat16*>(h_out.data_ptr()));
}

void boundary_single(torch::Tensor stream, torch::Tensor branch, int64_t nb, torch::Tensor bgain, int64_t use_bgain,
              torch::Tensor alpha, torch::Tensor beta, torch::Tensor ngain, torch::Tensor s_out, torch::Tensor h_out,
              int64_t J) {
  // J + 16: store s_out evict_last
  if (J == 4) return boundary_j<4, false>(stream, branch, nb, bgain, use_bgain, alpha, beta, ngain, s_out, h_out);
  if (J == 8) return boundary_j<8, false>(stream, branch, nb, bgain, use_bgain, alpha, beta, ngain, s_out, h_out);
  if (J == 20) return boundary_j<4, true>(stream, branch, nb, bgain, use_bgain, alpha, beta, ngain, s_out, h_out);
  if (J == 24) return boundary_j<8, true>(stream, branch, nb, bgain, use_bgain, alpha, beta, ngain, s_out, h_out);
  const int T = s_out.size(0);
  if (J == 18) {
    if (branch.scalar_type() == torch::kBFloat16)
      launch_pdl(boundary_kernel<__nv_bfloat16, true>, dim3(T), dim3(1024), (const float*)stream.data_ptr<float>(),
                 reinterpret_cast<const __nv_bfloat16*>(branch.data_ptr()), (int)nb, (int)branch.stride(0),
                 use_bgain ? (const float*)bgain.data_ptr<float>() : (const float*)nullptr,
                 (const float*)alpha.data_ptr<float>(), (const float*)beta.data_ptr<float>(),
                 (const float*)ngain.data_ptr<float>(), s_out.data_ptr<float>(),
                 reinterpret_cast<__nv_bfloat16*>(h_out.data_ptr()), (float4*)nullptr, 0);
    else
      launch_pdl(boundary_kernel<float, true>, dim3(T), dim3(1024), (const float*)stream.data_ptr<float>(),
                 (const float*)branch.data_ptr<float>(), (int)nb, (int)branch.stride(0),
                 use_bgain ? (const float*)bgain.data_ptr<float>() : (const float*)nullptr,
                 (const float*)alpha.data_ptr<float>(), (const float*)beta.data_ptr<float>(),
                 (const float*)ngain.data_ptr<float>(), s_out.data_ptr<float>(),
                 reinterpret_cast<__nv_bfloat16*>(h_out.data_ptr()), (float4*)nullptr, 0);
    return;
  }
  if (branch.scalar_type() == torch::kBFloat16)
    launch_pdl(boundary_kernel<__nv_bfloat16, false>, dim3(T), dim3(1024), (const float*)stream.data_ptr<float>(),
               reinterpret_cast<const __nv_bfloat16*>(branch.data_ptr()), (int)nb, (int)branch.stride(0),
               use_bgain ? (const float*)bgain.data_ptr<float>() : (const float*)nullptr,
               (const float*)alpha.data_ptr<float>(), (const float*)beta.data_ptr<float>(),
               (const float*)ngain.data_ptr<float>(), s_out.data_ptr<float>(),
               reinterpret_cast<__nv_bfloat16*>(h_out.data_ptr()), (float4*)nullptr, 0);
  else
    launch_pdl(boundary_kernel<float, false>, dim3(T), dim3(1024), (const float*)stream.data_ptr<float>(),
               (const float*)branch.data_ptr<float>(), (int)nb, (int)branch.stride(0),
               use_bgain ? (const float*)bgain.data_ptr<float>() : (const float*)nullptr,
               (const float*)alpha.data_ptr<float>(), (const float*)beta.data_ptr<float>(),
               (const float*)ngain.data_ptr<float>(), s_out.data_ptr<float>(),
               reinterpret_cast<__nv_bfloat16*>(h_out.data_ptr()), (float4*)nullptr, 0);
}

// boundary_single J 18 (one 1024-thread CTA per row, s_out evict_last) that also zeroes z (T rows of float4).
void boundary_single_z(torch::Tensor stream, torch::Tensor branch, int64_t nb, torch::Tensor bgain, int64_t use_bgain,
              torch::Tensor alpha, torch::Tensor beta, torch::Tensor ngain, torch::Tensor s_out, torch::Tensor h_out,
              torch::Tensor z) {
  const int T = s_out.size(0);
  TORCH_CHECK(branch.scalar_type() == torch::kBFloat16 && z.numel() % (4 * T) == 0, "boundary_single_z: unsupported");
  launch_pdl(boundary_kernel<__nv_bfloat16, true, true>, dim3(T), dim3(1024), (const float*)stream.data_ptr<float>(),
             reinterpret_cast<const __nv_bfloat16*>(branch.data_ptr()), (int)nb, (int)branch.stride(0),
             use_bgain ? (const float*)bgain.data_ptr<float>() : (const float*)nullptr,
             (const float*)alpha.data_ptr<float>(), (const float*)beta.data_ptr<float>(),
             (const float*)ngain.data_ptr<float>(), s_out.data_ptr<float>(),
             reinterpret_cast<__nv_bfloat16*>(h_out.data_ptr()), reinterpret_cast<float4*>(z.data_ptr()),
             (int)(z.numel() / (4 * T)));
}
"""

DENSE_CPP = r"""
void set_carve(int64_t c);
void dgemv(torch::Tensor W, torch::Tensor X, torch::Tensor out, int64_t N, int64_t K, int64_t T,
           int64_t mt, int64_t warps, int64_t ks);
void dgemv_norm(torch::Tensor W, torch::Tensor y, torch::Tensor gss, torch::Tensor tw, torch::Tensor ids,
                torch::Tensor nw, torch::Tensor lstart, torch::Tensor ecnt, torch::Tensor out, int64_t N, int64_t K,
                int64_t T, int64_t mt, int64_t warps, int64_t ks, double eps);
void zero(torch::Tensor buf);
void norm_sum8(torch::Tensor y, torch::Tensor gain, torch::Tensor tw, torch::Tensor ids, torch::Tensor lo,
               torch::Tensor out, double eps);
void qk_post(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor cos_sin, int64_t rope,
             torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor q_out, torch::Tensor k_cache, torch::Tensor v_cache);
void norm_gate(torch::Tensor attn, torch::Tensor gate, torch::Tensor out);
void moe_prep(torch::Tensor pr, torch::Tensor gain, torch::Tensor bias, torch::Tensor lstart, int64_t tt,
              double mult, int64_t permute, torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor items,
              torch::Tensor perm);
void moe_prep8(torch::Tensor pr, torch::Tensor gain, torch::Tensor bias, torch::Tensor lstart, int64_t tt,
               double mult, int64_t permute, torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor items,
               torch::Tensor perm);
void moe_prep1(torch::Tensor pr, torch::Tensor gain, torch::Tensor bias, double mult, int64_t permute, torch::Tensor x,
               torch::Tensor ids, torch::Tensor tw);
void moe_prep1s(torch::Tensor pool, torch::Tensor rl, int64_t mode, torch::Tensor gain, torch::Tensor bias,
                double mult, int64_t permute, torch::Tensor x, torch::Tensor ids, torch::Tensor tw);
void moe_prep1q(torch::Tensor pp, torch::Tensor rp, torch::Tensor gain, torch::Tensor bias, double mult, int64_t permute,
                torch::Tensor x, torch::Tensor ids, torch::Tensor tw);
void boundary(torch::Tensor stream, torch::Tensor branch, int64_t nb, torch::Tensor bgain, int64_t use_bgain,
              torch::Tensor alpha, torch::Tensor beta, torch::Tensor ngain, torch::Tensor s_out, torch::Tensor h_out);
void boundary_single(torch::Tensor stream, torch::Tensor branch, int64_t nb, torch::Tensor bgain, int64_t use_bgain,
              torch::Tensor alpha, torch::Tensor beta, torch::Tensor ngain, torch::Tensor s_out, torch::Tensor h_out,
              int64_t J);
void boundary_single_z(torch::Tensor stream, torch::Tensor branch, int64_t nb, torch::Tensor bgain, int64_t use_bgain,
              torch::Tensor alpha, torch::Tensor beta, torch::Tensor ngain, torch::Tensor s_out, torch::Tensor h_out,
              torch::Tensor z);
"""

ATTN_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#define DEVI __device__ __forceinline__
#define MAXSEG 128
// RoPE at theta 500000: the inverse frequencies 1 / powf(theta, 2i / 64) as bit patterns (the same bits torch's
// reference computes), picked by a select tree on the pair index instead of a powf; any other theta takes powf
DEVI float rope_inv(float theta, int lane) {
  if (theta != 500000.f) return 1.0f / powf(theta, (float)(2 * lane) / 64.0f);
  const bool b0 = lane & 1, b1 = lane & 2, b2 = lane & 4, b3 = lane & 8, b4 = lane & 16;
  const float s0_0 = b0 ? __int_as_float(0x3f29e1c6) : __int_as_float(0x3f800000);
  const float s0_1 = b0 ? __int_as_float(0x3e959ee2) : __int_as_float(0x3ee177bc);
  const float s0_2 = b0 ? __int_as_float(0x3e03c6a0) : __int_as_float(0x3e4693ae);
  const float s0_3 = b0 ? __int_as_float(0x3d681e67) : __int_as_float(0x3daee4ad);
  const float s0_4 = b0 ? __int_as_float(0x3ccc6f49) : __int_as_float(0x3d1a08c8);
  const float s0_5 = b0 ? __int_as_float(0x3c340d6d) : __int_as_float(0x3c87a9c3);
  const float s0_6 = b0 ? __int_as_float(0x3b9e9402) : __int_as_float(0x3beef74f);
  const float s0_7 = b0 ? __int_as_float(0x3b0baa41) : __int_as_float(0x3b527720);
  const float s0_8 = b0 ? __int_as_float(0x3a7603ea) : __int_as_float(0x3ab95d21);
  const float s0_9 = b0 ? __int_as_float(0x39d8ac81) : __int_as_float(0x3a23418d);
  const float s0_10 = b0 ? __int_as_float(0x393ed4f4) : __int_as_float(0x398fc8f8);
  const float s0_11 = b0 ? __int_as_float(0x38a8126b) : __int_as_float(0x38fd45c3);
  const float s0_12 = b0 ? __int_as_float(0x381406cb) : __int_as_float(0x385f10c4);
  const float s0_13 = b0 ? __int_as_float(0x37825f34) : __int_as_float(0x37c47610);
  const float s0_14 = b0 ? __int_as_float(0x36e5a54d) : __int_as_float(0x372d07a8);
  const float s0_15 = b0 ? __int_as_float(0x364a41b0) : __int_as_float(0x369864a7);
  const float s1_0 = b1 ? s0_1 : s0_0;
  const float s1_1 = b1 ? s0_3 : s0_2;
  const float s1_2 = b1 ? s0_5 : s0_4;
  const float s1_3 = b1 ? s0_7 : s0_6;
  const float s1_4 = b1 ? s0_9 : s0_8;
  const float s1_5 = b1 ? s0_11 : s0_10;
  const float s1_6 = b1 ? s0_13 : s0_12;
  const float s1_7 = b1 ? s0_15 : s0_14;
  const float s2_0 = b2 ? s1_1 : s1_0;
  const float s2_1 = b2 ? s1_3 : s1_2;
  const float s2_2 = b2 ? s1_5 : s1_4;
  const float s2_3 = b2 ? s1_7 : s1_6;
  const float s3_0 = b3 ? s2_1 : s2_0;
  const float s3_1 = b3 ? s2_3 : s2_2;
  const float s4_0 = b4 ? s3_1 : s3_0;
  return s4_0;
}
// sin and cos of a RoPE angle (|a| < 2^17): a two-term Cody-Waite reduction by 2 pi, then MUFU sin/cos on
// [-pi, pi]; within 6e-7 of sincosf for every position below 140000 and every pair (job 28530)
DEVI void rope_sc(float a, float* s, float* c) {
  const float k = rintf(a * 0.159154943091895f);
  float r = fmaf(-k, 6.28318548202514648f, a);
  r = fmaf(-k, -1.7484555314695172e-07f, r);
  asm("sin.approx.f32 %0, %1;" : "=f"(*s) : "f"(r));
  asm("cos.approx.f32 %0, %1;" : "=f"(*c) : "f"(r));
}
#ifndef PMERGE
#define PMERGE 1
#endif
#ifndef WSF8
#define WSF8 1  // attn_ws PV in FP8 as FA3 does (P rounded to E4M3, V transposed in shared memory to K-major E4M3),
                // for the grids with many tiles per CTA (LAG != WSLAG_FEW)
#endif
#ifndef LZT_WS8
#define LZT_WS8 448.f  // FP8 P: a tile's row sum, so every P stays below E4M3's 448
#endif
static_assert(LZT_WS8 <= 448.f, "FP8 P must stay within E4M3's 448");
#ifndef LZH_WS8
#define LZH_WS8 0.f    // FP8 P: the row max at 1, as FA3 (at -3, P <= 8, the extra rescales lose 1%)
#endif
#ifndef LZT_WS
#define LZT_WS 16384.f
#endif
#ifndef LZT_SL
#define LZT_SL 16384.f
#endif
#ifndef LZH_WS
#define LZH_WS 6.f
#endif
#ifndef LZH_SL
#define LZH_SL 3.f
#endif
#ifndef WSSKIP
#define WSSKIP 1
#endif
#ifndef SAM3
#define SAM3 1
#endif
#ifndef SAM2
#define SAM2 1
#endif
#ifndef SL1WS2
#define SL1WS2 1  // 1: WS2 for one request's verify block, 2: up to 8 requests
#endif
#ifndef WSG
#define WSG 1  // sl1 WS2: shuffled page table + 4 lanes per row
#endif
#ifndef W2J
#define W2J 1  // WS2: one warpgroup takes both tiles jointly (replaces TWG)
#endif
#ifndef SL1TWG
#define SL1TWG 1  // WS2: the two tiles of a rank on the two warpgroups
#endif
#ifndef SL1DW16
#define SL1DW16 1  // small verify grids: 16-CTA sl1 clusters, 2-tile ring (2 tiles of the 2048-key window each), with DW
#endif
#ifndef DW_MAX_CLUSTERS
#define DW_MAX_CLUSTERS 16
#endif
#ifndef DWRITER
#define DWRITER 1
#endif
#ifndef SAM
#define SAM 1
#endif
#ifndef QDIST
#define QDIST 1
#endif
#ifndef CMRG
#define CMRG 1
#endif
#ifndef WSPEN
#define WSPEN 640
#endif
#ifndef FUSEDEC
#define FUSEDEC 1  // full-layer decode: no prologue kernel
#endif
#ifndef B1SCHED
#define B1SCHED 1  // attn_dec / attn_ws: one-request schedule by one thread
#endif
#ifndef STB1
#define STB1 1  // decode-1 full: static split of the page table (page-table loads before the cache length) (attention-decode 65ab0b1c8333)
#endif
#ifndef LASTQ
#define LASTQ 2  // STB1: the last CTA (it also makes the new token's K/V) takes LASTQ quarters of a share
#endif
#ifndef TAL
#define TAL 1  // STB1: tile-aligned split (whole 64-key tiles per CTA) (attention-decode 9eed2f5ca31c)
#endif
#ifndef D1NC3
#define D1NC3 1  // decode-1 full past eight tiles per SM: three CTAs per SM
#endif
#ifndef D1POL
#define D1POL 1  // decode-1 full CTA count: 0 whole CTAs per SM, 1 four tiles on two per SM and three past them, 2 four tiles each
#endif
#ifndef TALW
#define TALW 1  // attn_ws one-request schedule: whole 64-key tiles per CTA
#endif
#ifndef CMBCL
#define CMBCL 4  // decode-1 full rows (ALLC): a cluster of CMBCL combine CTAs per row
#endif
#ifndef CMBW
#define CMBW 8  // (the decode-1 full cluster combine: CMBW warps per CTA)
#endif
#ifndef B1C
#define B1C 1  // combine at B = 1: no request scan
#endif
#ifndef CMB4
#define CMB4 1  // combine: fixed-stride all-in-flight partial loads
#endif
#ifndef CMB4ALL
#define CMB4ALL 1  // batch-1 rows that are not ALLC (verify 1 full) take the all-in-flight combine too
#endif
#ifndef CMB3
#define CMB3 1  // decode-1 full rows (ALLC): all of a warp's partial loads in flight at once
#endif
#ifndef CMB3K
#define CMB3K 24
#endif
#ifndef SELFL
#define SELFL 1  // sl1 push merge: a rank's partials of its own rows by st.shared, not st.async to itself (attention-decode 65ab0b1c8333)
#endif
#ifndef MF32V
#define MF32V 1  // sl1 FP32 merge partials pushed as 4 st.async.v4 per row: a thread's 16 values in one 64-B run (cols 8 j + 2 t4 at floats 16 t4 + 2 j)
#endif
#ifndef SL1_TRIG
#define SL1_TRIG 1
#endif
#ifndef SL1_PDL
#define SL1_PDL 1
#endif
#if SL1_PDL
#define SL1_WAIT_EARLY pdl_wait();
#else
#define SL1_WAIT_EARLY
#endif
#ifndef DTS
#define DTS 2
#endif
#ifndef SLCL
#define SLCL 64
#endif
#ifndef SLCL16
#define SLCL16 16
#endif
#ifndef DSTAGES_NC
#define DSTAGES_NC 2
#endif
#ifndef DSTAGES
#define DSTAGES 3
#endif
#ifndef WSTAGES
#define WSTAGES 4
#endif
#ifndef GSTAGES
#define GSTAGES 4
#endif
#ifndef VSTAGES
#define VSTAGES 6
#endif

#ifdef INSTR
__device__ unsigned long long g_dbg[132 * 20 * 8];
#define TSTAMP(v) unsigned v = (unsigned)clock();
#define ACC(i, a, b) acc[i] += (b) - (a);
#else
#define TSTAMP(v)
#define ACC(i, a, b)
#endif
DEVI void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEVI void pdl_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

DEVI void cp_async16(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
DEVI void cp_async4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(dst), "l"(src) : "memory");
}
DEVI void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> DEVI void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }

DEVI void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
DEVI void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
DEVI void mma_fp8(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEVI void mma_f16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEVI uint32_t e4m3x2_to_f16x2(uint32_t v) {
  uint32_t r;
  uint16_t h = (uint16_t)v;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r) : "h"(h));
  return r;
}
DEVI uint32_t prmt(uint32_t a, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %1, %2;\n" : "=r"(r) : "r"(a), "r"(sel));
  return r;
}
DEVI uint32_t pack_f16(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
DEVI float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
// swizzled FP32 slot layout (bank-conflict-free pushes): logical 16-B chunk 4 (j >> 1) + t4 of column 8 j + 2 t4 (+1)
// holds j even/odd at +0/+2; the chunk index is XORed with 4 on odd slots (attention-decode 5fe34b2d3ce0)
DEVI int f32p(int slot, int col) {
  const int j = col >> 3, t4 = (col >> 1) & 3;
  return slot * 64 + 4 * ((4 * (j >> 1) + t4) ^ (4 * (slot & 1))) + 2 * (j & 1) + (col & 1);
}
DEVI float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// Tokens request b attends over: [start, cs) where cs = cache_seqlens[b].
DEVI void req_range(const int* cache_seqlens, int b, int L, int window, int& start, int& cs) {
  cs = cache_seqlens[b];
  int p0 = cs - L;
  start = window > 0 ? max(0, p0 - window + 1) : 0;
}

// ---------------------------------------------------------------------------------------------
// 1. prologue
template <bool ZB>
__global__ void __launch_bounds__(256) prologue_kernel(
    const float* __restrict__ qkv, const int64_t* __restrict__ positions,
    const int64_t* __restrict__ cache_loc, uint8_t* __restrict__ k_cache, uint8_t* __restrict__ v_cache,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale, uint8_t* __restrict__ q8,
    int Hq, int Hkv, float theta, int W, float4* __restrict__ zbuf, int nz4) {
  pdl_launch();
  // REDM: the attention's additive accumulator starts at zero (a fresh buffer: nothing before reads or writes it)
  if constexpr (ZB)
    for (int i = (blockIdx.y * gridDim.x + blockIdx.x) * 256 + threadIdx.x; i < nz4; i += gridDim.x * gridDim.y * 256)
      zbuf[i] = make_float4(0.f, 0.f, 0.f, 0.f);
  const int t = blockIdx.y;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int h = blockIdx.x * 8 + warp;
  if (h >= Hq + Hkv) return;
  // The FP32 qkv accumulator (row stride W) comes from the GEMV just before.
  pdl_wait();
  const float* row = qkv + (int64_t)t * W;
  const int off = h * 64;  // q heads then k heads, contiguous
  const float2 x2 = *reinterpret_cast<const float2*>(row + off + 2 * lane);
  float x0 = x2.x, x1 = x2.y;
  float ss = warp_sum(x0 * x0 + x1 * x1);
  float r = rsqrtf(ss / 64.f + 1e-5f);
  x0 *= r;
  x1 *= r;
  if (theta > 0.f) {
    float pos = (float)positions[t];
    float inv = rope_inv(theta, lane);
    float ang = pos * inv;
    float sn, cs;
    rope_sc(ang, &sn, &cs);
    float y0 = x0 * cs - x1 * sn, y1 = x0 * sn + x1 * cs;
    x0 = y0;
    x1 = y1;
  }
  if (h < Hq) {
    __nv_fp8x2_storage_t p = __nv_cvt_float2_to_fp8x2(make_float2(x0, x1), __NV_SATFINITE, __NV_E4M3);
    *reinterpret_cast<__nv_fp8x2_storage_t*>(q8 + ((int64_t)t * Hq + h) * 64 + 2 * lane) = p;
  } else {
    const int kh = h - Hq;
    const int64_t loc = cache_loc[t];
    const float ks = k_scale[0], vs = v_scale[0];
    __nv_fp8x2_storage_t pk = __nv_cvt_float2_to_fp8x2(make_float2(x0 / ks, x1 / ks), __NV_SATFINITE, __NV_E4M3);
    *reinterpret_cast<__nv_fp8x2_storage_t*>(k_cache + (loc * Hkv + kh) * 64 + 2 * lane) = pk;
    const float2 v2 = *reinterpret_cast<const float2*>(row + (Hq + Hkv + kh) * 64 + 2 * lane);
    float v0 = v2.x / vs, v1 = v2.y / vs;
    __nv_fp8x2_storage_t pv = __nv_cvt_float2_to_fp8x2(make_float2(v0, v1), __NV_SATFINITE, __NV_E4M3);
    *reinterpret_cast<__nv_fp8x2_storage_t*>(v_cache + (loc * Hkv + kh) * 64 + 2 * lane) = pv;
  }
}

// ---------------------------------------------------------------------------------------------
// 2. split-KV attention.
// Grid (NC, Hkv/2). A CTA owns a contiguous range of the concatenated attended tokens and a
// KV-head pair. Warps: hh (2 heads) x mg (MTH/MT row groups) x ts (TS token halves).
template <int MT, int MTH, int TS, int STAGES>
__global__ void __launch_bounds__(2 * (MTH / MT) * TS * 32, 1) attn_kernel(
    const uint8_t* __restrict__ q8, const uint8_t* __restrict__ k_cache, const uint8_t* __restrict__ v_cache,
    const int* __restrict__ page_table, const int* __restrict__ cache_seqlens, const float* __restrict__ k_scale,
    float* __restrict__ part_o, float2* __restrict__ part_ml,
    int B, int L, int Hq, int Hkv, int ps, int maxp, int window, int NC, float scale_log2_base) {
  constexpr int NMG = MTH / MT;
  constexpr int NW = 2 * NMG * TS;
  constexpr int TOKW = 64 / TS;  // tokens of each tile one warp handles
  constexpr int NTW = TOKW / 8;
  constexpr int NT = NW * 32;
  constexpr int RP = MTH * 16;
  constexpr int RSTEP = NT / 8;
  constexpr int NR = 64 / RSTEP;
  constexpr int NACC = MT * 32 + MT * 4;
  constexpr int STAGE_BYTES = 16384;

  extern __shared__ __align__(128) uint8_t smem[];
  float* mbuf = reinterpret_cast<float*>(smem + STAGES * STAGE_BYTES);  // [NW/TS pairs][NACC][32]
  __shared__ int s_b[MAXSEG], s_t0[MAXSEG], s_t1[MAXSEG], s_tbeg[MAXSEG], s_tend[MAXSEG], s_st[MAXSEG], s_p0[MAXSEG];
  __shared__ int s_nseg, s_ntiles;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int c = blockIdx.x, hp = blockIdx.y;
  const int R = 8 * L;

  // ---- schedule (reads only inputs, so it runs before the dependency wait)
  if (warp == 0) {
    long long T = 0;
    for (int base = 0; base < B; base += 32) {
      int b = base + lane, len = 0;
      if (b < B) { int st, cs; req_range(cache_seqlens, b, L, window, st, cs); len = cs - st; }
#pragma unroll
      for (int o = 16; o; o >>= 1) len += __shfl_xor_sync(0xffffffffu, len, o);
      T += len;
    }
    const long long g0 = (long long)c * T / NC, g1 = (long long)(c + 1) * T / NC;
    long long carry = 0;
    int nseg = 0, tiles = 0;
    for (int base = 0; base < B; base += 32) {
      int b = base + lane, len = 0, st = 0, cs = 0;
      if (b < B) { req_range(cache_seqlens, b, L, window, st, cs); len = cs - st; }
      int incl = len;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) { int v = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += v; }
      long long E = carry + incl, S = E - len;
      bool ov = (b < B) && (g0 < E) && (g1 > S);
      int t0 = 0, t1 = 0, nt = 0;
      if (ov) {
        t0 = (int)(max(g0, S) - S);
        t1 = (int)(min(g1, E) - S);
        nt = t1 > t0 ? (t1 - t0 + 63) / 64 : 0;
      }
      unsigned m = __ballot_sync(0xffffffffu, ov);
      int idx = nseg + __popc(m & ((1u << lane) - 1));
      int tincl = nt;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) { int v = __shfl_up_sync(0xffffffffu, tincl, o); if (lane >= o) tincl += v; }
      if (ov && idx < MAXSEG) {
        s_b[idx] = b; s_t0[idx] = t0; s_t1[idx] = t1; s_st[idx] = st; s_p0[idx] = cs - L;
        s_tbeg[idx] = tiles + tincl - nt; s_tend[idx] = tiles + tincl;
      }
      nseg += __popc(m);
      tiles += __shfl_sync(0xffffffffu, tincl, 31);
      carry += __shfl_sync(0xffffffffu, incl, 31);
    }
    if (lane == 0) { s_nseg = min(nseg, MAXSEG); s_ntiles = tiles; }
  }
  __syncthreads();
  const int nseg = s_nseg, ntiles = s_ntiles;
  const int rowstride = Hkv * 64;
  const float scale_log2 = scale_log2_base * k_scale[0];

  pdl_wait();

  // ---- producer: page-table entries stream through an smem ring PTS tiles deep, STAGES tiles
  // ahead of the K/V gathers, so a gather never waits on its row index.
  constexpr int PTS = 2 * STAGES;
  int* s_pt = reinterpret_cast<int*>(smem + STAGES * STAGE_BYTES + (TS > 1 ? NW / TS : 0) * NACC * 32 * 4);
  const int chunk = tid & 7, rbase = tid >> 3;
  int pt_seg = 0, kv_seg = 0;
  auto issue_pt = [&](int kt) {
    if (kt >= ntiles) return;
    while (kt >= s_tend[pt_seg]) pt_seg++;
    if (tid < 64) {
      const int b = s_b[pt_seg], st = s_st[pt_seg];
      const int lbase = s_t0[pt_seg] + (kt - s_tbeg[pt_seg]) * 64;
      const int cnt = min(64, s_t1[pt_seg] - lbase);
      if (tid < cnt) {
        int kp = st + lbase + tid;
        cp_async4(smem_u32(s_pt + (kt % PTS) * 64 + tid), page_table + (int64_t)b * maxp + (ps == 1 ? kp : kp / ps));
      }
    }
  };
  auto issue_kv = [&](int kt) {
    if (kt >= ntiles) return;
    while (kt >= s_tend[kv_seg]) kv_seg++;
    const int st = s_st[kv_seg];
    const int lbase = s_t0[kv_seg] + (kt - s_tbeg[kv_seg]) * 64;
    const int cnt = min(64, s_t1[kv_seg] - lbase);
    const uint32_t kb = smem_u32(smem + (kt % STAGES) * STAGE_BYTES);
    const int* pt = s_pt + (kt % PTS) * 64;
#pragma unroll
    for (int i = 0; i < NR; i++) {
      int r = rbase + i * RSTEP;
      uint32_t dst = kb + r * 128 + ((chunk ^ (r & 7)) << 4);
      bool ok = r < cnt;
      int64_t off = 0;
      if (ok) {
        int kp = st + lbase + r;
        int row = ps == 1 ? pt[r] : pt[r] * ps + kp % ps;
        off = (int64_t)row * rowstride + hp * 128 + chunk * 16;
      }
      cp_async16(dst, k_cache + off, ok ? 16 : 0);
      cp_async16(dst + 8192, v_cache + off, ok ? 16 : 0);
    }
  };

  // ---- consumer state
  const int g = lane >> 2, t4 = lane & 3;
  const int ts = warp % TS, mg = (warp / TS) % NMG, hh = warp / (TS * NMG);
  const int kvh = hp * 2 + hh;
  uint32_t qa[MT][4][4];
  float o[MT][4][2][4];
  float m_r[MT][2], l_r[MT][2];
  int cseg = 0;

  auto reset = [&](int seg) {
#pragma unroll
    for (int mt = 0; mt < MT; mt++) {
#pragma unroll
      for (int cc = 0; cc < 4; cc++)
#pragma unroll
        for (int p = 0; p < 2; p++)
#pragma unroll
          for (int e = 0; e < 4; e++) o[mt][cc][p][e] = 0.f;
      m_r[mt][0] = m_r[mt][1] = -INFINITY;
      l_r[mt][0] = l_r[mt][1] = 0.f;
    }
    if (seg < nseg) {
      const int b = s_b[seg];
#pragma unroll
      for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int hr = 0; hr < 2; hr++) {
          int r = (mg * MT + mt) * 16 + g + hr * 8;
          int j = r >> 3, gi = r & 7;
          const uint8_t* qp = q8 + (((int64_t)(b * L + j) * Hq) + kvh * 8 + gi) * 64 + 4 * t4;
#pragma unroll
          for (int ks = 0; ks < 2; ks++) {
            uint32_t lo = 0, hi = 0;
            if (r < R) {
              lo = *reinterpret_cast<const uint32_t*>(qp + ks * 32);
              hi = *reinterpret_cast<const uint32_t*>(qp + ks * 32 + 16);
            }
            // f16 A fragments; within each 16-d chunk, mma k (2t, 2t+1) is d (4t, 4t+1) and
            // k (2t+8, 2t+9) is d (4t+2, 4t+3), matching the K fragments ldmatrix gives.
            qa[mt][2 * ks][hr] = e4m3x2_to_f16x2(lo);
            qa[mt][2 * ks][2 + hr] = e4m3x2_to_f16x2(lo >> 16);
            qa[mt][2 * ks + 1][hr] = e4m3x2_to_f16x2(hi);
            qa[mt][2 * ks + 1][2 + hr] = e4m3x2_to_f16x2(hi >> 16);
          }
        }
    }
  };

  auto finalize = [&](int seg) {
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
#pragma unroll
      for (int hr = 0; hr < 2; hr++) {
        float l = l_r[mt][hr];
        l += __shfl_xor_sync(0xffffffffu, l, 1);
        l += __shfl_xor_sync(0xffffffffu, l, 2);
        l_r[mt][hr] = l;
      }
    float* mb = mbuf + (warp / TS) * NACC * 32 + lane;
    if (TS == 2 && ts == 1) {
      int k = 0;
#pragma unroll
      for (int mt = 0; mt < MT; mt++) {
#pragma unroll
        for (int cc = 0; cc < 4; cc++)
#pragma unroll
          for (int p = 0; p < 2; p++)
#pragma unroll
            for (int e = 0; e < 4; e++) mb[(k++) * 32] = o[mt][cc][p][e];
        mb[(k++) * 32] = m_r[mt][0]; mb[(k++) * 32] = m_r[mt][1];
        mb[(k++) * 32] = l_r[mt][0]; mb[(k++) * 32] = l_r[mt][1];
      }
    }
    if (TS == 2) __syncthreads();
    if (ts == 0) {
      if (TS == 2) {
        int k = 0;
#pragma unroll
        for (int mt = 0; mt < MT; mt++) {
          float o1[4][2][4];
#pragma unroll
          for (int cc = 0; cc < 4; cc++)
#pragma unroll
            for (int p = 0; p < 2; p++)
#pragma unroll
              for (int e = 0; e < 4; e++) o1[cc][p][e] = mb[(k++) * 32];
          float m1[2], l1[2];
          m1[0] = mb[(k++) * 32]; m1[1] = mb[(k++) * 32];
          l1[0] = mb[(k++) * 32]; l1[1] = mb[(k++) * 32];
#pragma unroll
          for (int hr = 0; hr < 2; hr++) {
            float ms = fmaxf(m_r[mt][hr], m1[hr]);
            float bs = ms == -INFINITY ? 0.f : ms;
            float f0 = exp2f(m_r[mt][hr] - bs), f1 = exp2f(m1[hr] - bs);
            m_r[mt][hr] = ms;
            l_r[mt][hr] = l_r[mt][hr] * f0 + l1[hr] * f1;
#pragma unroll
            for (int cc = 0; cc < 4; cc++)
#pragma unroll
              for (int p = 0; p < 2; p++)
#pragma unroll
                for (int e = 0; e < 2; e++)
                  o[mt][cc][p][hr * 2 + e] = o[mt][cc][p][hr * 2 + e] * f0 + o1[cc][p][hr * 2 + e] * f1;
          }
        }
      }
      const int b = seg < nseg ? s_b[seg] : 0;
      const int64_t slotbase = ((int64_t)hp * (NC + B) + c + b) * (2 * RP) + hh * RP;
#pragma unroll
      for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int hr = 0; hr < 2; hr++) {
          int r = (mg * MT + mt) * 16 + g + hr * 8;
          if (r < R) {
            float* dst = part_o + (slotbase + r) * 64 + 4 * t4;
#pragma unroll
            for (int cc = 0; cc < 4; cc++) {
              float4 v = make_float4(o[mt][cc][0][hr * 2], o[mt][cc][1][hr * 2], o[mt][cc][0][hr * 2 + 1],
                                     o[mt][cc][1][hr * 2 + 1]);
              *reinterpret_cast<float4*>(dst + cc * 16) = v;
            }
            if (t4 == 0) part_ml[slotbase + r] = make_float2(m_r[mt][hr], l_r[mt][hr]);
          }
        }
    }
    if (TS == 2) __syncthreads();
  };

  // ---- pipeline
  for (int s = 0; s < 2 * STAGES - 1; s++) issue_pt(s);
  cp_commit();
  reset(0);
  cp_wait<0>();
  __syncthreads();
#pragma unroll
  for (int s = 0; s < STAGES - 1; s++) {
    issue_kv(s);
    cp_commit();
  }

  for (int kt = 0; kt < ntiles; kt++) {
    issue_kv(kt + STAGES - 1);
    issue_pt(kt + 2 * STAGES - 1);
    cp_commit();
    cp_wait<STAGES - 1>();
    __syncthreads();

    while (kt >= s_tend[cseg]) {
      finalize(cseg);
      cseg++;
      reset(cseg);
    }
    const int st = s_st[cseg], p0 = s_p0[cseg];
    const int lbase = s_t0[cseg] + (kt - s_tbeg[cseg]) * 64;
    const int cnt = min(64, s_t1[cseg] - lbase);
    const int kfirst = st + lbase;
    const bool need_mask = cnt < 64 || (kfirst + cnt - 1 > p0) || (window > 0 && kfirst < p0 + L - window);

    const uint32_t kb = smem_u32(smem + (kt % STAGES) * STAGE_BYTES);
    const uint32_t vb = kb + 8192;
    float s[MT][NTW][4];
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
#pragma unroll
      for (int nt = 0; nt < NTW; nt++)
#pragma unroll
        for (int e = 0; e < 4; e++) s[mt][nt][e] = 0.f;
#pragma unroll
    for (int nt = 0; nt < NTW; nt++) {
      int row = ts * TOKW + nt * 8 + (lane & 7);
      int ch = hh * 4 + (lane >> 3);
      uint32_t k0, k1, k2, k3;
      ldsm_x4(kb + row * 128 + ((ch ^ (row & 7)) << 4), k0, k1, k2, k3);
      const uint32_t kh[8] = {e4m3x2_to_f16x2(k0), e4m3x2_to_f16x2(k0 >> 16), e4m3x2_to_f16x2(k1),
                              e4m3x2_to_f16x2(k1 >> 16), e4m3x2_to_f16x2(k2), e4m3x2_to_f16x2(k2 >> 16),
                              e4m3x2_to_f16x2(k3), e4m3x2_to_f16x2(k3 >> 16)};
#pragma unroll
      for (int mt = 0; mt < MT; mt++) {
        mma_f16(s[mt][nt], qa[mt][0], kh[0], kh[1]);
        mma_f16(s[mt][nt], qa[mt][1], kh[2], kh[3]);
        mma_f16(s[mt][nt], qa[mt][2], kh[4], kh[5]);
        mma_f16(s[mt][nt], qa[mt][3], kh[6], kh[7]);
      }
    }
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
#pragma unroll
      for (int nt = 0; nt < NTW; nt++)
#pragma unroll
        for (int e = 0; e < 4; e++) s[mt][nt][e] *= scale_log2;
    if (need_mask) {
#pragma unroll
      for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int hr = 0; hr < 2; hr++) {
          int r = (mg * MT + mt) * 16 + g + hr * 8;
          int j = min(r >> 3, L - 1);
          int pj = p0 + j;
#pragma unroll
          for (int nt = 0; nt < NTW; nt++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
              int col = ts * TOKW + nt * 8 + 2 * t4 + e;
              int kp = kfirst + col;
              bool ok = col < cnt && kp <= pj && (window <= 0 || kp > pj - window);
              if (!ok) s[mt][nt][hr * 2 + e] = -INFINITY;
            }
        }
    }
    // online softmax
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
#pragma unroll
      for (int hr = 0; hr < 2; hr++) {
        float mx = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < NTW; nt++) mx = fmaxf(mx, fmaxf(s[mt][nt][hr * 2], s[mt][nt][hr * 2 + 1]));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        float mnew = fmaxf(m_r[mt][hr], mx);
        float base = mnew == -INFINITY ? 0.f : mnew;
        float corr = ex2(m_r[mt][hr] - base);
        m_r[mt][hr] = mnew;
        float sum = 0.f;
#pragma unroll
        for (int nt = 0; nt < NTW; nt++)
#pragma unroll
          for (int e = 0; e < 2; e++) {
            float p = ex2(s[mt][nt][hr * 2 + e] - base);
            s[mt][nt][hr * 2 + e] = p;
            sum += p;
          }
        l_r[mt][hr] = l_r[mt][hr] * corr + sum;
#pragma unroll
        for (int cc = 0; cc < 4; cc++)
#pragma unroll
          for (int p = 0; p < 2; p++)
#pragma unroll
            for (int e = 0; e < 2; e++) o[mt][cc][p][hr * 2 + e] *= corr;
      }
    // PV
#pragma unroll
    for (int kk = 0; kk < NTW / 2; kk++) {
      uint32_t pa[MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; mt++) {
        pa[mt][0] = pack_f16(s[mt][2 * kk][0], s[mt][2 * kk][1]);
        pa[mt][1] = pack_f16(s[mt][2 * kk][2], s[mt][2 * kk][3]);
        pa[mt][2] = pack_f16(s[mt][2 * kk + 1][0], s[mt][2 * kk + 1][1]);
        pa[mt][3] = pack_f16(s[mt][2 * kk + 1][2], s[mt][2 * kk + 1][3]);
      }
#pragma unroll
      for (int cp = 0; cp < 2; cp++) {
        int row = ts * TOKW + kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
        int ch = hh * 4 + 2 * cp + (lane >> 4);
        uint32_t r0, r1, r2, r3;
        ldsm_x4_t(vb + row * 128 + ((ch ^ (row & 7)) << 4), r0, r1, r2, r3);
#pragma unroll
        for (int cc = 0; cc < 2; cc++) {
          uint32_t x = prmt(cc ? r2 : r0, 0x3120), y = prmt(cc ? r3 : r1, 0x3120);
          uint32_t b0e = e4m3x2_to_f16x2(x), b0o = e4m3x2_to_f16x2(x >> 16);
          uint32_t b1e = e4m3x2_to_f16x2(y), b1o = e4m3x2_to_f16x2(y >> 16);
#pragma unroll
          for (int mt = 0; mt < MT; mt++) {
            mma_f16(o[mt][2 * cp + cc][0], pa[mt], b0e, b1e);
            mma_f16(o[mt][2 * cp + cc][1], pa[mt], b0o, b1o);
          }
        }
      }
    }
    __syncthreads();
  }
  pdl_launch();
  while (cseg < nseg) {
    finalize(cseg);
    cseg++;
    reset(cseg);
  }
}

// ---------------------------------------------------------------------------------------------
// 2a. decode steps (q_len 1): attn_kernel's schedule and gather ring with the mma operands swapped.
// S^T = K Q^T puts 16 keys on the mma's M side and a KV head's 8 query heads on N, so no row of the
// m16n8k16 tile is padding; P^T goes back to a B fragment with movmatrix, and O^T = V^T P^T. Warps:
// hh (2 heads) x ts (TS key slices of each 64-key tile).
DEVI uint32_t movm_t(uint32_t x) {
  uint32_t r;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(r) : "r"(x));
  return r;
}

DEVI uint32_t dmapa(uint32_t a, int rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
DEVI float2 dld_cluster_f2(uint32_t a) {
  float2 v;
  asm volatile("ld.shared::cluster.v2.f32 {%0, %1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "r"(a) : "memory");
  return v;
}
DEVI void dcluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}

// CLU > 0: one cluster of CLU CTAs per request (sliding layers): rank r takes a contiguous share of the
// request's 64-key tiles, the CTAs' partials merge through distributed shared memory, and the cluster
// writes the RMSNorm x sigmoid(gate) output itself (no combine kernel).
// FUSE (full-layer decode step, no RoPE): no prologue kernel. reset() preps the FP8 queries from qkv, and for
// a segment that ends at its request's new token it makes that token's FP8 K/V rows, writes them to the cache
// and patches them into the segment's last gathered tile (its copy of that row may be stale).
template <int TS, int STAGES, int CLU, bool FUSE = false, bool ADD = false>
__global__ void __launch_bounds__(2 * TS * 32) attn_dec_kernel(
    const uint8_t* __restrict__ q8, const uint8_t* __restrict__ k_cache, const uint8_t* __restrict__ v_cache,
    const int* __restrict__ page_table, const int* __restrict__ cache_seqlens, const float* __restrict__ k_scale,
    float* __restrict__ part_o, float2* __restrict__ part_ml,
    int B, int L, int Hq, int Hkv, int ps, int maxp, int window, int NC, float scale_log2_base,
    const float* __restrict__ qkv, const float* __restrict__ v_scale, __nv_bfloat16* __restrict__ out, int W,
    const int64_t* __restrict__ cache_loc) {
  constexpr int NW = 2 * TS;
  constexpr int NT = NW * 32;
  constexpr int MPW = 4 / TS;  // 16-key m-tiles per warp per 64-key tile
  constexpr int RP = 16;
  constexpr int RSTEP = NT / 8;
  constexpr int NR = 64 / RSTEP;
  constexpr int NACC = 20;
  constexpr int STAGE_BYTES = 16384;

  extern __shared__ __align__(128) uint8_t smem[];
  float* mbuf = reinterpret_cast<float*>(smem + STAGES * STAGE_BYTES);  // [2][TS-1][NACC][32]
  __shared__ int s_b[MAXSEG], s_t0[MAXSEG], s_t1[MAXSEG], s_tbeg[MAXSEG], s_tend[MAXSEG], s_st[MAXSEG], s_p0[MAXSEG];
  __shared__ int s_nseg, s_ntiles, s_dep;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int c = blockIdx.x, hp = blockIdx.y;

  // ---- schedule (as attn_kernel)
  if (CLU > 0) {
    if (tid == 0) {
      constexpr int CLN = CLU > 0 ? CLU : 1;
      const int b = c / CLN, rank = c % CLN;
      int st, cs;
      req_range(cache_seqlens, b, L, window, st, cs);
      const int len = cs - st, nt = (len + 63) / 64;
      const int i0 = rank * nt / CLN, i1 = (rank + 1) * nt / CLN;
      s_b[0] = b; s_st[0] = st; s_p0[0] = cs - L;
      s_t0[0] = min(64 * i0, len); s_t1[0] = min(64 * i1, len);
      s_tbeg[0] = 0; s_tend[0] = i1 - i0;
      s_nseg = 1; s_ntiles = i1 - i0;
      s_dep = s_t1[0] > cs - L - st ? max(0, cs - L - st - s_t0[0]) / 64 : INT_MAX;
    }
  } else if (FUSE && B == 1 && STB1) {
    // one request, full layer: the page table's capacity split evenly over the NC CTAs, so the first
    // tiles' page-table loads go out with the cache-length load instead of after it; the length then
    // trims the range
    int csv = 0;
    if (tid == 0) csv = cache_seqlens[0];
    const int cap = maxp * ps;
    const long long wtot = 4LL * (NC - 1) + LASTQ;
#if TAL
    // tile-aligned: the last CTA takes about LASTQ quarters of a share in whole tiles, the others split the
    // remaining tiles evenly, the extra ones to the CTAs dispatched first
    int t0, t1s;
    {
      const int T = (cap + 63) / 64;
      const int Tl = NC == 1 ? T : min(T, max(1, (int)((2LL * T * LASTQ + wtot) / (2 * wtot))));
      const int R = T - Tl, n = NC - 1;
      if (c == NC - 1) { t0 = 64 * R; t1s = cap; }
      else {
        const int base = R / n, ex = R - base * n, a = c * base + min(c, ex);
        t0 = 64 * a; t1s = 64 * (a + base + (c < ex));
      }
    }
#else
    const int t0 = (int)(4LL * c * cap / wtot), t1s = c == NC - 1 ? cap : (int)(4LL * (c + 1) * cap / wtot);
#endif
    if (tid < 64) {
      int* s_pt0 = reinterpret_cast<int*>(smem + STAGES * STAGE_BYTES + 2 * (TS - 1) * NACC * 32 * 4);
#pragma unroll
      for (int kt = 0; kt < 2 * STAGES - 1; kt++) {
        const int kp = t0 + kt * 64 + tid;
        if (kp < t1s) cp_async4(smem_u32(s_pt0 + (kt % (2 * STAGES)) * 64 + tid), page_table + (ps == 1 ? kp : kp / ps));
      }
    }
    cp_commit();
    if (tid == 0) {
      const int t1 = max(t0, min(t1s, csv));
      const int nt = (t1 - t0 + 63) / 64;
      s_b[0] = 0; s_t0[0] = t0; s_t1[0] = t1; s_st[0] = 0; s_p0[0] = csv - L;
      s_tbeg[0] = 0; s_tend[0] = nt;
      s_nseg = 1;
      s_ntiles = nt;
      s_dep = INT_MAX;
    }
  } else if (B == 1 && B1SCHED) {
    // one request: its range split evenly over the NC CTAs, without the warp scans of the general case
    if (tid == 0) {
      int st, cs;
      req_range(cache_seqlens, 0, L, window, st, cs);
      const int len = cs - st;
      const int t0 = (int)((long long)c * len / NC), t1 = (int)((long long)(c + 1) * len / NC);
      const bool ov = t0 < len && t1 > 0;  // (as the general case: an empty range still writes its partial)
      const int nt = ov ? (t1 - t0 + 63) / 64 : 0;
      s_b[0] = 0; s_t0[0] = t0; s_t1[0] = t1; s_st[0] = st; s_p0[0] = cs - L;
      s_tbeg[0] = 0; s_tend[0] = nt;
      s_nseg = ov ? 1 : 0;
      s_ntiles = nt;
      s_dep = ov && nt > 0 && t1 > cs - L - st ? max(0, cs - L - st - t0) / 64 : INT_MAX;
    }
  } else if (warp == 0) {
    long long T = 0;
    for (int base = 0; base < B; base += 32) {
      int b = base + lane, len = 0;
      if (b < B) { int st, cs; req_range(cache_seqlens, b, L, window, st, cs); len = cs - st; }
#pragma unroll
      for (int o = 16; o; o >>= 1) len += __shfl_xor_sync(0xffffffffu, len, o);
      T += len;
    }
    const long long g0 = (long long)c * T / NC, g1 = (long long)(c + 1) * T / NC;
    long long carry = 0;
    int nseg = 0, tiles = 0, dmin = INT_MAX;
    for (int base = 0; base < B; base += 32) {
      int b = base + lane, len = 0, st = 0, cs = 0;
      if (b < B) { req_range(cache_seqlens, b, L, window, st, cs); len = cs - st; }
      int incl = len;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) { int v = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += v; }
      long long E = carry + incl, S = E - len;
      bool ov = (b < B) && (g0 < E) && (g1 > S);
      int t0 = 0, t1 = 0, nt = 0;
      if (ov) {
        t0 = (int)(max(g0, S) - S);
        t1 = (int)(min(g1, E) - S);
        nt = t1 > t0 ? (t1 - t0 + 63) / 64 : 0;
      }
      unsigned m = __ballot_sync(0xffffffffu, ov);
      int idx = nseg + __popc(m & ((1u << lane) - 1));
      int tincl = nt;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) { int v = __shfl_up_sync(0xffffffffu, tincl, o); if (lane >= o) tincl += v; }
      if (ov && idx < MAXSEG) {
        s_b[idx] = b; s_t0[idx] = t0; s_t1[idx] = t1; s_st[idx] = st; s_p0[idx] = cs - L;
        s_tbeg[idx] = tiles + tincl - nt; s_tend[idx] = tiles + tincl;
      }
      int dep = INT_MAX;
      if (ov && nt > 0 && t1 > cs - L - st) dep = tiles + tincl - nt + max(0, cs - L - st - t0) / 64;
#pragma unroll
      for (int o = 16; o; o >>= 1) dep = min(dep, __shfl_xor_sync(0xffffffffu, dep, o));
      dmin = min(dmin, dep);
      nseg += __popc(m);
      tiles += __shfl_sync(0xffffffffu, tincl, 31);
      carry += __shfl_sync(0xffffffffu, incl, 31);
    }
    if (lane == 0) { s_nseg = min(nseg, MAXSEG); s_ntiles = tiles; s_dep = dmin; }
  }
  __syncthreads();
  const int nseg = s_nseg, ntiles = s_ntiles;
  const int rowstride = Hkv * 64;
  const float scale_log2 = scale_log2_base * k_scale[0];
#ifndef DECPDL
#define DECPDL 0
#endif
  // K/V tiles before the first one holding a new key (written by the prologue) are gathered before
  // waiting for it
#ifndef FUSEPF
#define FUSEPF 1
#endif
  // FUSE: no earlier kernel writes the cache (this one writes the new rows and patches them in), so the
  // first STAGES - 1 tiles are gathered before waiting for the projection that makes the queries
  const int dep_tile = FUSE && FUSEPF ? STAGES - 1 : DECPDL ? min(s_dep, STAGES - 1) : 0;
#ifndef DECEARLY
#define DECEARLY 1
#endif
  if (DECEARLY && CLU == 0) pdl_launch();  // the combine's CTAs can then take free SM slots and wait there

  constexpr int PTS = 2 * STAGES;
  int* s_pt = reinterpret_cast<int*>(smem + STAGES * STAGE_BYTES + 2 * (TS - 1) * NACC * 32 * 4);
  const int chunk = tid & 7, rbase = tid >> 3;
  int pt_seg = 0, kv_seg = 0;
  auto issue_pt = [&](int kt) {
    if (kt >= ntiles) return;
    while (kt >= s_tend[pt_seg]) pt_seg++;
    if (tid < 64) {
      const int b = s_b[pt_seg], st = s_st[pt_seg];
      const int lbase = s_t0[pt_seg] + (kt - s_tbeg[pt_seg]) * 64;
      const int cnt = min(64, s_t1[pt_seg] - lbase);
      if (tid < cnt) {
        int kp = st + lbase + tid;
        cp_async4(smem_u32(s_pt + (kt % PTS) * 64 + tid), page_table + (int64_t)b * maxp + (ps == 1 ? kp : kp / ps));
      }
    }
  };
  auto issue_kv = [&](int kt) {
    if (kt >= ntiles) return;
    while (kt >= s_tend[kv_seg]) kv_seg++;
    const int st = s_st[kv_seg];
    const int lbase = s_t0[kv_seg] + (kt - s_tbeg[kv_seg]) * 64;
    const int cnt = min(64, s_t1[kv_seg] - lbase);
    const uint32_t kb = smem_u32(smem + (kt % STAGES) * STAGE_BYTES);
    const int* pt = s_pt + (kt % PTS) * 64;
#pragma unroll
    for (int i = 0; i < NR; i++) {
      int r = rbase + i * RSTEP;
      uint32_t dst = kb + r * 128 + ((chunk ^ (r & 7)) << 4);
      bool ok = r < cnt;
      int64_t off = 0;
      if (ok) {
        int kp = st + lbase + r;
        int row = ps == 1 ? pt[r] : pt[r] * ps + kp % ps;
        off = (int64_t)row * rowstride + hp * 128 + chunk * 16;
      }
      cp_async16(dst, k_cache + off, ok ? 16 : 0);
      cp_async16(dst + 8192, v_cache + off, ok ? 16 : 0);
    }
  };

  // ---- consumer state: lane (g, t4) holds query head g's B fragments, and S^T / O^T entries for
  // keys (or dims) g, g+8 and heads 2*t4, 2*t4+1.
  const int g = lane >> 2, t4 = lane & 3;
  const int ts = warp % TS, hh = warp / TS;
  const int kvh = hp * 2 + hh;
  uint32_t qb[4][2];
  float o[4][4];
  float m_r[2], l_r[2];
  int cseg = 0;
  uint32_t nk2 = 0, nv2 = 0;  // FUSE: the current segment's new K/V row bytes (warps 0-1, head 2 hp + warp)

  auto reset = [&](int seg) {
#pragma unroll
    for (int cc = 0; cc < 4; cc++)
#pragma unroll
      for (int e = 0; e < 4; e++) o[cc][e] = 0.f;
    m_r[0] = m_r[1] = -INFINITY;
    l_r[0] = l_r[1] = 0.f;
    if (FUSE && seg < nseg) {
      // the prologue's numerics: rmsnorm in fp32, then e4m3 (SATFINITE); this lane's dims 4 t4 + 16 j (+3)
      const int b = s_b[seg];
      const float* qr = qkv + (int64_t)b * W + (kvh * 8 + g) * 64 + 4 * t4;
      float y[16], ss = 0.f;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const float4 u = *reinterpret_cast<const float4*>(qr + 16 * j);
        y[4 * j] = u.x;
        y[4 * j + 1] = u.y;
        y[4 * j + 2] = u.z;
        y[4 * j + 3] = u.w;
#pragma unroll
        for (int e = 0; e < 4; e++) ss += y[4 * j + e] * y[4 * j + e];
      }
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      const float r = rsqrtf(ss / 64.f + 1e-5f);
      uint32_t w4[4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const uint32_t p01 = __nv_cvt_float2_to_fp8x2(make_float2(y[4 * j] * r, y[4 * j + 1] * r), __NV_SATFINITE, __NV_E4M3);
        const uint32_t p23 = __nv_cvt_float2_to_fp8x2(make_float2(y[4 * j + 2] * r, y[4 * j + 3] * r), __NV_SATFINITE, __NV_E4M3);
        w4[j] = p01 | (p23 << 16);
      }
#pragma unroll
      for (int ks = 0; ks < 2; ks++) {
        const uint32_t lo = w4[2 * ks], hi = w4[2 * ks + 1];
        qb[2 * ks][0] = e4m3x2_to_f16x2(lo);
        qb[2 * ks][1] = e4m3x2_to_f16x2(lo >> 16);
        qb[2 * ks + 1][0] = e4m3x2_to_f16x2(hi);
        qb[2 * ks + 1][1] = e4m3x2_to_f16x2(hi >> 16);
      }
      // the segment ends at the request's end: its last key is the new token
      if (warp < 2 && s_t1[seg] == s_p0[seg] + L - s_st[seg]) {
        const int kvw = hp * 2 + warp;
        const float* row = qkv + (int64_t)b * W;
        const float2 x2 = *reinterpret_cast<const float2*>(row + (Hq + kvw) * 64 + 2 * lane);
        const float2 v2 = *reinterpret_cast<const float2*>(row + (Hq + Hkv + kvw) * 64 + 2 * lane);
        const int64_t loc = cache_loc[b];
        const float ks = k_scale[0], vs = v_scale[0];
        float x0 = x2.x, x1 = x2.y;
        const float r = rsqrtf(warp_sum(x0 * x0 + x1 * x1) / 64.f + 1e-5f);
        x0 *= r;
        x1 *= r;
        const __nv_fp8x2_storage_t pk = __nv_cvt_float2_to_fp8x2(make_float2(x0 / ks, x1 / ks), __NV_SATFINITE, __NV_E4M3);
        const __nv_fp8x2_storage_t pv = __nv_cvt_float2_to_fp8x2(make_float2(v2.x / vs, v2.y / vs), __NV_SATFINITE, __NV_E4M3);
        *reinterpret_cast<__nv_fp8x2_storage_t*>(const_cast<uint8_t*>(k_cache) + (loc * Hkv + kvw) * 64 + 2 * lane) = pk;
        *reinterpret_cast<__nv_fp8x2_storage_t*>(const_cast<uint8_t*>(v_cache) + (loc * Hkv + kvw) * 64 + 2 * lane) = pv;
        nk2 = pk;
        nv2 = pv;
      }
    } else if (seg < nseg) {
      const int b = s_b[seg];
      const uint8_t* qp = q8 + ((int64_t)b * Hq + kvh * 8 + g) * 64 + 4 * t4;
#pragma unroll
      for (int ks = 0; ks < 2; ks++) {
        uint32_t lo = *reinterpret_cast<const uint32_t*>(qp + ks * 32);
        uint32_t hi = *reinterpret_cast<const uint32_t*>(qp + ks * 32 + 16);
        // within each 16-d chunk, mma k (2t, 2t+1) is d (4t, 4t+1) and k (2t+8, 2t+9) is d (4t+2, 4t+3)
        qb[2 * ks][0] = e4m3x2_to_f16x2(lo);
        qb[2 * ks][1] = e4m3x2_to_f16x2(lo >> 16);
        qb[2 * ks + 1][0] = e4m3x2_to_f16x2(hi);
        qb[2 * ks + 1][1] = e4m3x2_to_f16x2(hi >> 16);
      }
    }
  };

  auto finalize = [&](int seg) {
#pragma unroll
    for (int hc = 0; hc < 2; hc++) {
      float l = l_r[hc];
      l += __shfl_xor_sync(0xffffffffu, l, 4);
      l += __shfl_xor_sync(0xffffffffu, l, 8);
      l += __shfl_xor_sync(0xffffffffu, l, 16);
      l_r[hc] = l;
    }
    if (TS > 1) {
      if (ts > 0) {
        float* mb = mbuf + ((hh * (TS - 1)) + ts - 1) * NACC * 32 + lane;
        int k = 0;
#pragma unroll
        for (int cc = 0; cc < 4; cc++)
#pragma unroll
          for (int e = 0; e < 4; e++) mb[(k++) * 32] = o[cc][e];
        mb[(k++) * 32] = m_r[0]; mb[(k++) * 32] = m_r[1];
        mb[(k++) * 32] = l_r[0]; mb[(k++) * 32] = l_r[1];
      }
      __syncthreads();
      if (ts == 0) {
#pragma unroll
        for (int w = 0; w < TS - 1; w++) {
          const float* mb = mbuf + ((hh * (TS - 1)) + w) * NACC * 32 + lane;
#pragma unroll
          for (int hc = 0; hc < 2; hc++) {
            float m1 = mb[(16 + hc) * 32], l1 = mb[(18 + hc) * 32];
            float ms = fmaxf(m_r[hc], m1);
            float bs = ms == -INFINITY ? 0.f : ms;
            float f0 = exp2f(m_r[hc] - bs), f1 = exp2f(m1 - bs);
            m_r[hc] = ms;
            l_r[hc] = l_r[hc] * f0 + l1 * f1;
#pragma unroll
            for (int cc = 0; cc < 4; cc++) {
              o[cc][hc] = o[cc][hc] * f0 + mb[(cc * 4 + hc) * 32] * f1;
              o[cc][2 + hc] = o[cc][2 + hc] * f0 + mb[(cc * 4 + 2 + hc) * 32] * f1;
            }
          }
        }
      }
    }
    if (CLU > 0) {
      // partial -> own smem (stage 0 is free once the tile loop is done): [16 rows][64] o, then [16] (m, l)
      float* so = reinterpret_cast<float*>(smem);
      float2* sml = reinterpret_cast<float2*>(smem + 16 * 64 * 4);
      if (ts == 0) {
#pragma unroll
        for (int hc = 0; hc < 2; hc++) {
          const int r = hh * 8 + 2 * t4 + hc;
#pragma unroll
          for (int cc = 0; cc < 4; cc++)
            *reinterpret_cast<float2*>(so + r * 64 + cc * 16 + 2 * g) = make_float2(o[cc][hc], o[cc][2 + hc]);
          if (g == 0) sml[r] = make_float2(m_r[hc], l_r[hc]);
        }
      }
      dcluster_sync();
      constexpr int CLN = CLU > 0 ? CLU : 1;
      constexpr int RPR = 16 / CLN;  // rows each rank merges, one warp per row
      const int rank = c % CLN;
      if (warp < RPR) {
        const int r = rank * RPR + warp;
        const int b = s_b[0];
        const int qh = hp * 16 + r;
        const float2 g2 = *reinterpret_cast<const float2*>(qkv + (int64_t)b * W + (Hq + 2 * Hkv) * 64 + qh * 64 + 2 * lane);
        const uint32_t aml = smem_u32(sml + r), ao = smem_u32(so + r * 64 + 2 * lane);
        float2 ml[CLN], ov[CLN];
#pragma unroll
        for (int k = 0; k < CLN; k++) {
          ml[k] = dld_cluster_f2(dmapa(aml, k));
          ov[k] = dld_cluster_f2(dmapa(ao, k));
        }
        float M = -INFINITY;
#pragma unroll
        for (int k = 0; k < CLN; k++) M = fmaxf(M, ml[k].x);
        const float base = M == -INFINITY ? 0.f : M;
        float l = 0.f, a0 = 0.f, a1 = 0.f;
#pragma unroll
        for (int k = 0; k < CLN; k++) {
          const float w = exp2f(ml[k].x - base);
          l += ml[k].y * w;
          a0 += ov[k].x * w;
          a1 += ov[k].y * w;
        }
        const float inv = __fdividef(v_scale[0], l);
        a0 *= inv;
        a1 *= inv;
        const float rr = rsqrtf(warp_sum(a0 * a0 + a1 * a1) / 64.f + 1e-5f);
        const float g0 = g2.x, g1 = g2.y;
        *reinterpret_cast<__nv_bfloat162*>(out + (int64_t)b * Hq * 64 + qh * 64 + 2 * lane) =
            __floats2bfloat162_rn(__fdividef(a0 * rr, 1.f + __expf(-g0)), __fdividef(a1 * rr, 1.f + __expf(-g1)));
      }
      dcluster_sync();
      return;
    }
    if constexpr (ADD && TS > 1) {
      // REDM: the split's partial through shared memory (mbuf, free after the warp merge: [16 rows][64] o, then
      // [16] (m, l)), then every thread adds 2^m-scaled float4s into the request's rows [hp][b][hh][8] (the
      // accumulator comes in as part_o)
      float* so = mbuf;
      float2* sml = reinterpret_cast<float2*>(mbuf + 16 * 64);
      __syncthreads();  // (ts 0's merge reads of mbuf are done)
      if (ts == 0) {
#pragma unroll
        for (int hc = 0; hc < 2; hc++) {
          const int r = hh * 8 + 2 * t4 + hc;
#pragma unroll
          for (int cc = 0; cc < 4; cc++)
            *reinterpret_cast<float2*>(so + r * 64 + cc * 16 + 2 * g) = make_float2(o[cc][hc], o[cc][2 + hc]);
          if (g == 0) sml[r] = make_float2(m_r[hc], l_r[hc]);
        }
      }
      __syncthreads();
      if (seg < nseg) {
        float* dst = part_o + ((int64_t)hp * B + s_b[seg]) * 16 * 64;
#pragma unroll
        for (int i = tid; i < 256; i += NT) {
          const float f = ex2(sml[i >> 4].x);
          const float4 v = reinterpret_cast<const float4*>(so)[i];
          asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" :: "l"(dst + 4 * i), "f"(v.x * f), "f"(v.y * f),
                       "f"(v.z * f), "f"(v.w * f) : "memory");
        }
        if (tid < 16) {
          const float2 ml = sml[tid];
          asm volatile("red.global.add.f32 [%0], %1;\n" :: "l"(part_o + (int64_t)gridDim.y * B * 16 * 64 +
                       ((int64_t)hp * B + s_b[seg]) * 16 + tid), "f"(ml.y * ex2(ml.x)) : "memory");
        }
      }
      __syncthreads();
      return;
    }
    if (ts == 0) {
      const int b = seg < nseg ? s_b[seg] : 0;
      const int64_t slotbase = ((int64_t)hp * (NC + B) + c + b) * (2 * RP) + hh * RP;
#pragma unroll
      for (int hc = 0; hc < 2; hc++) {
        const int r = 2 * t4 + hc;
        float* dst = part_o + (slotbase + r) * 64 + 2 * g;
#pragma unroll
        for (int cc = 0; cc < 4; cc++) *reinterpret_cast<float2*>(dst + cc * 16) = make_float2(o[cc][hc], o[cc][2 + hc]);
        if (g == 0) part_ml[slotbase + r] = make_float2(m_r[hc], l_r[hc]);
      }
    }
    if (TS > 1) __syncthreads();
  };

  // ---- pipeline
  if (!(FUSE && B == 1 && STB1))  // (STB1: issued with the schedule)
    for (int s = 0; s < 2 * STAGES - 1; s++) issue_pt(s);
  cp_commit();
  if (dep_tile == 0) {
    pdl_wait();
    reset(0);
  }
  cp_wait<0>();
  __syncthreads();
  for (int s = 0; s < STAGES - 1; s++) {
    if (s == dep_tile && s > 0) {
      pdl_wait();
      reset(0);
    }
    issue_kv(s);
    cp_commit();
  }
  if (dep_tile >= STAGES - 1) {
    pdl_wait();
    reset(0);
  }
  for (int kt = 0; kt < ntiles; kt++) {
    issue_kv(kt + STAGES - 1);
    issue_pt(kt + 2 * STAGES - 1);
    cp_commit();
    cp_wait<STAGES - 1>();
    __syncthreads();

    while (kt >= s_tend[cseg]) {
      finalize(cseg);
      cseg++;
      reset(cseg);
    }
    const int st = s_st[cseg], p0 = s_p0[cseg];
    const int lbase = s_t0[cseg] + (kt - s_tbeg[cseg]) * 64;
    const int cnt = min(64, s_t1[cseg] - lbase);
    const int kfirst = st + lbase;
    const bool need_mask = cnt < 64 || (kfirst + cnt - 1 > p0) || (window > 0 && kfirst < p0 + 1 - window);

    const uint32_t kb = smem_u32(smem + (kt % STAGES) * STAGE_BYTES);
    const uint32_t vb = kb + 8192;
    if constexpr (FUSE) {
      // the segment's last tile, and the segment ends at its request's end: patch the new row over the
      // gathered copy (the cache row may have been read before this CTA wrote it)
      if (kt == s_tend[cseg] - 1 && s_t1[cseg] == p0 + L - st) {
        if (warp < 2) {
          // key row cnt - 1 of the last tile; head 2 hp + warp at bytes 64 warp .. of the 128-B row
          const int r = cnt - 1, byte = 64 * warp + 2 * lane, ch = byte >> 4;
          const uint32_t a = kb + r * 128 + ((ch ^ (r & 7)) << 4) + (byte & 15);
          asm volatile("st.shared.u16 [%0], %1;\n" :: "r"(a), "h"((unsigned short)nk2) : "memory");
          asm volatile("st.shared.u16 [%0], %1;\n" :: "r"(a + 8192), "h"((unsigned short)nv2) : "memory");
        }
        __syncthreads();
      }
    }
    float s[MPW][4];
#pragma unroll
    for (int mi = 0; mi < MPW; mi++) {
      const int k0 = (ts * MPW + mi) * 16;
#pragma unroll
      for (int e = 0; e < 4; e++) s[mi][e] = 0.f;
      uint32_t ka[4], kc8[4];
      const int ch = hh * 4 + (lane >> 3);
      int row = k0 + (lane & 7);
      ldsm_x4(kb + row * 128 + ((ch ^ (row & 7)) << 4), ka[0], ka[1], ka[2], ka[3]);
      row += 8;
      ldsm_x4(kb + row * 128 + ((ch ^ (row & 7)) << 4), kc8[0], kc8[1], kc8[2], kc8[3]);
#pragma unroll
      for (int cc = 0; cc < 4; cc++) {
        const uint32_t a[4] = {e4m3x2_to_f16x2(ka[cc]), e4m3x2_to_f16x2(kc8[cc]), e4m3x2_to_f16x2(ka[cc] >> 16),
                               e4m3x2_to_f16x2(kc8[cc] >> 16)};
        mma_f16(s[mi], a, qb[cc][0], qb[cc][1]);
      }
#pragma unroll
      for (int e = 0; e < 4; e++) s[mi][e] *= scale_log2;
      if (need_mask) {
#pragma unroll
        for (int e = 0; e < 4; e++) {
          const int col = k0 + g + (e >> 1) * 8;
          const int kp = kfirst + col;
          const bool ok = col < cnt && kp <= p0 && (window <= 0 || kp > p0 - window);
          if (!ok) s[mi][e] = -INFINITY;
        }
      }
    }
    // online softmax over this warp's keys, per query head 2*t4 + hc
#pragma unroll
    for (int hc = 0; hc < 2; hc++) {
      float mx = -INFINITY;
#pragma unroll
      for (int mi = 0; mi < MPW; mi++) mx = fmaxf(mx, fmaxf(s[mi][hc], s[mi][2 + hc]));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
      const float mnew = fmaxf(m_r[hc], mx);
      const float base = mnew == -INFINITY ? 0.f : mnew;
      const float corr = ex2(m_r[hc] - base);
      m_r[hc] = mnew;
      float sum = 0.f;
#pragma unroll
      for (int mi = 0; mi < MPW; mi++) {
        s[mi][hc] = ex2(s[mi][hc] - base);
        s[mi][2 + hc] = ex2(s[mi][2 + hc] - base);
        sum += s[mi][hc] + s[mi][2 + hc];
      }
      l_r[hc] = l_r[hc] * corr + sum;
#pragma unroll
      for (int cc = 0; cc < 4; cc++) {
        o[cc][hc] *= corr;
        o[cc][2 + hc] *= corr;
      }
    }
    // O^T += V^T P^T
#pragma unroll
    for (int mi = 0; mi < MPW; mi++) {
      const int k0 = (ts * MPW + mi) * 16;
      const uint32_t pb0 = movm_t(pack_f16(s[mi][0], s[mi][1]));
      const uint32_t pb1 = movm_t(pack_f16(s[mi][2], s[mi][3]));
#pragma unroll
      for (int cp = 0; cp < 2; cp++) {
        const int row = k0 + (lane & 7) + ((lane >> 3) & 1) * 8;
        const int ch = hh * 4 + 2 * cp + (lane >> 4);
        uint32_t r0, r1, r2, r3;
        ldsm_x4_t(vb + row * 128 + ((ch ^ (row & 7)) << 4), r0, r1, r2, r3);
#pragma unroll
        for (int cc = 0; cc < 2; cc++) {
          const uint32_t x = prmt(cc ? r2 : r0, 0x3120), y = prmt(cc ? r3 : r1, 0x3120);
          const uint32_t a[4] = {e4m3x2_to_f16x2(x), e4m3x2_to_f16x2(x >> 16), e4m3x2_to_f16x2(y),
                                 e4m3x2_to_f16x2(y >> 16)};
          mma_f16(o[2 * cp + cc], a, pb0, pb1);
        }
      }
    }
    __syncthreads();
  }
  pdl_launch();
  while (cseg < nseg) {
    finalize(cseg);
    cseg++;
    reset(cseg);
  }
}

// ---------------------------------------------------------------------------------------------
// 3'. REDM: the accumulated rows [hp][b][hh][8 L] (each split's 2^m-scaled partial added in f32) -> RMSNorm x
// sigmoid(gate); one warp per output row, launched with PDL behind the attention kernel
__global__ void __launch_bounds__(256) redm_fin_kernel(const float* __restrict__ wacc, const float* __restrict__ qkv,
                                                       const float* __restrict__ v_scale, __nv_bfloat16* __restrict__ out,
                                                       int B, int L, int Hq, int Hkv, int W) {
  pdl_launch();  // the o-projection streams its weights meanwhile, and waits before reading out
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int row = blockIdx.x * 8 + warp;
  const int R = 8 * L;
  const bool live = row < B * L * Hq;
  const int t = live ? row / Hq : 0, qh = row % Hq, b = t / L, j = t % L;
  // (the gate is an input of the attention's producer, finished before it: loaded before the dependency wait)
  float2 g2 = make_float2(0.f, 0.f);
  if (live) g2 = *reinterpret_cast<const float2*>(qkv + (int64_t)t * W + (Hq + 2 * Hkv) * 64 + qh * 64 + 2 * lane);
  const float vsc = v_scale[0];
  pdl_wait();
  if (!live) return;
  const int hp = qh >> 4, hh = (qh >> 3) & 1, gi = qh & 7;
  const int64_t rr = (((int64_t)hp * B + b) * 2 + hh) * R + j * 8 + gi;
  const int64_t nacc = (int64_t)(Hkv / 2) * B * 2 * R * 64;
  const float2 a = __ldcg(reinterpret_cast<const float2*>(wacc + rr * 64) + lane);
  const float inv = __fdividef(vsc, __ldcg(wacc + nacc + rr));
  const float a0 = a.x * inv, a1 = a.y * inv;
  const float rn = rsqrtf(warp_sum(a0 * a0 + a1 * a1) / 64.f + 1e-5f);
  *reinterpret_cast<__nv_bfloat162*>(out + ((int64_t)t * Hq + qh) * 64 + 2 * lane) =
      __floats2bfloat162_rn(__fdividef(a0 * rn, 1.f + __expf(-g2.x)), __fdividef(a1 * rn, 1.f + __expf(-g2.y)));
}

// ---------------------------------------------------------------------------------------------
// 3. combine + RMSNorm x sigmoid(gate). max(8, WPR) warps per CTA; WPR warps per output row.
template <int WPR, bool ALLC = false, bool ONE = false, int CL = 1>
__global__ void __launch_bounds__((WPR > 8 ? WPR : 8) * 32) combine_kernel(
    const float* __restrict__ part_o, const float2* __restrict__ part_ml, const float* __restrict__ qkv,
    const int* __restrict__ cache_seqlens, const float* __restrict__ v_scale, __nv_bfloat16* __restrict__ out,
    int B, int L, int Hq, int Hkv, int window, int NC, int RP, int W) {
  constexpr int NWARP = WPR > 8 ? WPR : 8;
  constexpr int RPC = NWARP / WPR;
  __shared__ float sm[NWARP][68];
  // CL > 1 (WPR >= 8, one row per CTA): a cluster of CL CTAs per row, rank r taking the row's partials
  // sub + WPR * r, stride WPR * CL; ranks 1.. push their merged (m, l, o) into rank 0's xs
  __shared__ float xs[CL][68];
  static_assert(CL == 1 || WPR >= 8, "cluster combine: one row per CTA");
  if constexpr (CL > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
  pdl_launch();  // the o-projection GEMV streams its weights meanwhile, and waits before reading out
  const int crank = CL > 1 ? (int)(blockIdx.x % CL) : 0;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int rowid = (CL > 1 ? (int)(blockIdx.x / CL) : (int)blockIdx.x) * RPC + warp / WPR, sub = warp % WPR;
  const int sube = sub + WPR * crank;
  constexpr int WPRE = WPR * CL;
  const bool live = rowid < B * L * Hq;
  const int t = live ? rowid / Hq : 0, qh = rowid % Hq;
  const int b = t / L, j = t % L;
  long long T = 0, Sb = 0;
  // (the request totals are only needed with more than one request)
  if (!(ALLC || (B1C && B == 1)))
  for (int base = 0; base < B; base += 32) {
    int bb = base + lane, len = 0;
    if (bb < B) { int st, cs; req_range(cache_seqlens, bb, L, window, st, cs); len = cs - st; }
    int before = bb < b ? len : 0;
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      len += __shfl_xor_sync(0xffffffffu, len, o);
      before += __shfl_xor_sync(0xffffffffu, before, o);
    }
    T += len;
    Sb += before;
  }
  // (attn_ws's WSPEN split: the same virtual tokens before every request but the first)
  if (RP == 128 && B > 1) { T += (long long)WSPEN * (B - 1); Sb += (long long)WSPEN * b; }
  int st, cs;
  req_range(cache_seqlens, b, L, window, st, cs);
  const long long Eb = Sb + (cs - st);
  // one request: the same bounds without the 64-bit divisions (Sb = 0 and Eb = T, so c_hi is NC - 1)
  const int T1 = max(cs - st, 1);
  const int c_lo = ALLC ? 0 : B1C && B == 1 ? (T1 >= NC ? 0 : (NC + T1 - 1) / T1 - 1)
                                            : (int)(((Sb + 1) * NC + T - 1) / T) - 1;
  const int c_hi = ALLC ? NC - 1 : B1C && B == 1 ? NC - 1 : (int)((Eb * NC + T - 1) / T) - 1;
  const int hp = qh >> 4, hh = (qh >> 3) & 1, gi = qh & 7;
  const int prow = hh * RP + j * 8 + gi;
  // RP 128: each slot holds two partials per head (attn_ws_kernel's tile parities), 64 rows apart
  const int npar = RP == 128 && !PMERGE ? 2 : 1;

  pdl_wait();
  float m = -INFINITY, l = 0.f, a0 = 0.f, a1 = 0.f;
  const int cnt = c_lo + sube <= c_hi ? ((c_hi - c_lo - sube) / WPRE + 1) * npar : 0;
  auto pidx = [&](int k) {
    const int cc = c_lo + sube + WPRE * (k / npar), pp = k % npar;
    return ((int64_t)hp * (NC + B) + cc + b) * (2 * RP) + prow + 64 * pp;
  };
  // all of a warp's partial loads in flight at once (MK of them, predicated on cnt), then one merge pass
  auto cmb3 = [&]<int MK>() {
    float2 mlv;
    float2 ov[MK];
    if (CMB4 && npar == 1) {
      // partial k of this warp is a fixed stride from partial 0: one address add per load instead of the
      // 64-bit index math per load
      const int64_t r0 = pidx(0);
      const int rs = WPRE * (2 * RP);
      mlv = lane < cnt ? part_ml[r0 + lane * rs] : make_float2(-INFINITY, 0.f);
      const float2* p = reinterpret_cast<const float2*>(part_o + r0 * 64) + lane;
#pragma unroll
      for (int k = 0; k < MK; k++) ov[k] = k < cnt ? p[k * rs * 32] : make_float2(0.f, 0.f);
    } else {
      mlv = lane < cnt ? part_ml[pidx(lane)] : make_float2(-INFINITY, 0.f);
#pragma unroll
      for (int k = 0; k < MK; k++)
        ov[k] = k < cnt ? *reinterpret_cast<const float2*>(part_o + pidx(k) * 64 + 2 * lane) : make_float2(0.f, 0.f);
    }
    float M = mlv.x;
#pragma unroll
    for (int o = 16; o; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
    const float bs = M == -INFINITY ? 0.f : M;
    const float wl = exp2f(mlv.x - bs);
    l = warp_sum(mlv.y * wl);
    m = M;
#pragma unroll
    for (int k = 0; k < MK; k++) {
      const float wk = __shfl_sync(0xffffffffu, wl, k);
      a0 += wk * ov[k].x;
      a1 += wk * ov[k].y;
    }
  };
  // (CMB4: the unrolled count is the smallest of 9, 17 and 32 that holds this warp's partials)
  // (ONE: the batch-1 verify rows, launched as their own instantiation so the others keep their registers)
  bool done = false;
  if constexpr (ALLC || ONE) {
    if (CMB3 && live && cnt <= (CMB4 && npar == 1 ? 32 : CMB3K)) {
      if (CMB4 && npar == 1) {
        if (cnt <= 9) cmb3.template operator()<9>();
        else if (cnt <= 17) cmb3.template operator()<17>();
        else if constexpr (CL == 1) cmb3.template operator()<32>();
      } else {
        cmb3.template operator()<CMB3K>();
      }
      done = !(CL > 1 && CMB4 && npar == 1 && cnt > 17);
    }
  }
  if (done) {
  } else if (live) {
    // (unroll 8 measured better for the B = 1 rows, WPR >= 8, and worse at WPR 4)
    constexpr int UNR = WPR >= 8 ? 8 : 4;
#pragma unroll UNR
    for (int cc = c_lo + sube; cc <= c_hi; cc += WPRE) {
      for (int pp = 0; pp < npar; pp++) {
        const int64_t idx = ((int64_t)hp * (NC + B) + cc + b) * (2 * RP) + prow + 64 * pp;
        float2 ml = part_ml[idx];
        float2 ov = *reinterpret_cast<const float2*>(part_o + idx * 64 + 2 * lane);
        float mn = fmaxf(m, ml.x);
        float bs = mn == -INFINITY ? 0.f : mn;
        float f0 = exp2f(m - bs), f1 = exp2f(ml.x - bs);
        l = l * f0 + ml.y * f1;
        a0 = a0 * f0 + ov.x * f1;
        a1 = a1 * f0 + ov.y * f1;
        m = mn;
      }
    }
  }
  if (WPR > 1) {
    sm[warp][2 * lane] = a0;
    sm[warp][2 * lane + 1] = a1;
    if (lane == 0) { sm[warp][64] = m; sm[warp][65] = l; }
    __syncthreads();
    if (CL == 1 && sub != 0) return;
    if (sub == 0) {
    float ms = -INFINITY;
#pragma unroll
    for (int w = 0; w < WPR; w++) ms = fmaxf(ms, sm[warp + w][64]);
    float bs = ms == -INFINITY ? 0.f : ms;
    a0 = a1 = l = 0.f;
#pragma unroll
    for (int w = 0; w < WPR; w++) {
      float f = exp2f(sm[warp + w][64] - bs);
      l += sm[warp + w][65] * f;
      a0 += sm[warp + w][2 * lane] * f;
      a1 += sm[warp + w][2 * lane + 1] * f;
    }
    m = ms;
    }
  }
  if constexpr (CL > 1) {
    asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");  // every rank has started
    if (sub == 0 && crank != 0) {
      const uint32_t xa = dmapa(smem_u32(&xs[crank][0]), 0);
      asm volatile("st.shared::cluster.v2.f32 [%0], {%1, %2};\n" :: "r"(xa + 8 * lane), "f"(a0), "f"(a1) : "memory");
      if (lane == 0) asm volatile("st.shared::cluster.v2.f32 [%0], {%1, %2};\n" :: "r"(xa + 256), "f"(m), "f"(l) : "memory");
    }
    asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
    if (crank != 0 || sub != 0) return;
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    float ms = m;
#pragma unroll
    for (int r = 1; r < CL; r++) ms = fmaxf(ms, xs[r][64]);
    const float bs = ms == -INFINITY ? 0.f : ms;
    const float f0 = exp2f(m - bs);
    l *= f0;
    a0 *= f0;
    a1 *= f0;
#pragma unroll
    for (int r = 1; r < CL; r++) {
      const float f = exp2f(xs[r][64] - bs);
      l += xs[r][65] * f;
      a0 += xs[r][2 * lane] * f;
      a1 += xs[r][2 * lane + 1] * f;
    }
  }
  if (!live) return;
  const float inv = __fdividef(v_scale[0], l);
  a0 *= inv;
  a1 *= inv;
  float ss = warp_sum(a0 * a0 + a1 * a1);
  float rr = rsqrtf(ss / 64.f + 1e-5f);
  const float2 g2 = *reinterpret_cast<const float2*>(qkv + (int64_t)t * W + (Hq + 2 * Hkv) * 64 + qh * 64 + 2 * lane);
  float g0 = g2.x, g1 = g2.y;
  float y0 = __fdividef(a0 * rr, 1.f + __expf(-g0)), y1 = __fdividef(a1 * rr, 1.f + __expf(-g1));
  *reinterpret_cast<__nv_bfloat162*>(out + (int64_t)t * Hq * 64 + qh * 64 + 2 * lane) = __floats2bfloat162_rn(y0, y1);
}

// ---------------------------------------------------------------------------------------------
// 2b. verify-block attention (q_len 5..8): one warpgroup per KV head of a pair, the head's 8 query
// heads x the block's tokens filling the 64 rows of a wgmma tile. QK^T is FP8 wgmma (E4M3 query
// against the E4M3 cache rows straight from the 128B-swizzled stage), PV is f16 wgmma with P
// from registers and V converted exactly to f16 in a swizzled MN-major tile. Same schedule,
// gather ring and partial layout as attn_kernel.
DEVI uint64_t gdesc(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | ((uint64_t)1 << 62);
}
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
DEVI void fence_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
DEVI void bar_named(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
DEVI void reg_fence(float* d) {
#pragma unroll
  for (int i = 0; i < 32; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
DEVI void wgmma_qk(float* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {@R32@}, %32, %33, p, 1, 1;\n}\n"
               : @F32@
               : "l"(da), "l"(db), "r"(scale_d));
}
DEVI void wgmma_qk8(float* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0, %1, %2, %3}, %4, %5, p, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "l"(da), "l"(db), "r"(scale_d));
}
DEVI void wgmma_pv(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.eq.u32 p, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {@R32@}, {%32, %33, %34, %35}, %36, p, 1, 1, 1;\n}\n"
               : @F32@
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
DEVI void wgmma_pv8(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.eq.u32 p, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {@R32@}, {%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
               : @F32@
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
// WSSCH: QK into f16 accumulators (16 regs of f16x2; reg k holds the f32 layout's elements 2k, 2k+1)
DEVI void wgmma_qk16(uint32_t* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {@R16@}, %16, %17, p, 1, 1;\n}\n"
               : @H16@
               : "l"(da), "l"(db), "r"(scale_d));
}
// WSSCH: PV over 72 columns, V^T rows 64..71 an E4M3 ones block, so O[32 + 2 hr] is the row sum of the E4M3 P
DEVI void wgmma_pv8x(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.eq.u32 p, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {@R36@}, {%36, %37, %38, %39}, %40, p, 1, 1;\n}\n"
               : @F36@
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
DEVI void reg_fence4(float* d) {
#pragma unroll
  for (int i = 0; i < 4; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
DEVI void reg_fence16u(uint32_t* d) {
#pragma unroll
  for (int i = 0; i < 16; i++) asm volatile("" : "+r"(d[i]) :: "memory");
}
DEVI uint32_t hfma2_sat_u(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t r;
  asm("fma.rn.sat.f16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(c));
  return r;
}
DEVI uint32_t hfma2_u(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t r;
  asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(c));
  return r;
}
DEVI uint32_t hmax2_u(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("max.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
// two floats -> two E4M3 bytes (lo -> low byte)
DEVI uint32_t e4m3x2_of_f32(float lo, float hi) {
  unsigned short r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
DEVI uint64_t gdesc64w(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)32 << 32) | ((uint64_t)2 << 62);
}
DEVI uint32_t pack_f16_rn(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
#ifndef MBAR
#define MBAR 1
#endif
#ifndef PLATE
#define PLATE 1
#endif
DEVI void mbar_init(uint64_t* b, int n) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(smem_u32(b)), "r"(n) : "memory");
}
DEVI void mbar_arrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared.b64 _, [%0];\n" :: "r"(smem_u32(b)) : "memory");
}
DEVI void mbar_cp_arrive(uint64_t* b) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];\n" :: "r"(smem_u32(b)) : "memory");
}
DEVI void mbar_wait(uint64_t* b, uint32_t ph) {
  asm volatile("{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}\n"
               :: "r"(smem_u32(b)), "r"(ph) : "memory");
}
DEVI void mbar_wait_a(uint32_t a, uint32_t ph) {
  asm volatile("{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}\n"
               :: "r"(a), "r"(ph) : "memory");
}
// attn_ws gather (attention-decode 35e168da318a): PTV4 one ld.shared.v4 of a thread's four page-table entries,
// OFF32 32-bit row offsets (pools under 4 GB), PBAR barrier addresses in registers, RINGC ring counters, LAGX
#ifndef PTV4
#define PTV4 1
#endif
#ifndef OFF32
#define OFF32 1
#endif
#ifndef PBAR
#define PBAR 1
#endif
#ifndef RINGC
#define RINGC 1
#endif
#ifndef LAGX
#define LAGX 1
#endif
#ifndef VTAB
#define VTAB 1
#endif
// four E4M3 bytes -> two f16x2 (bytes 0,1 in a; bytes 2,3 in b)
DEVI void e4m3x4_to_f16x4(uint32_t v, uint32_t& a, uint32_t& b) {
  asm("{\n.reg .b16 lo, hi;\nmov.b32 {lo, hi}, %2;\ncvt.rn.f16x2.e4m3x2 %0, lo;\ncvt.rn.f16x2.e4m3x2 %1, hi;\n}\n"
      : "=r"(a), "=r"(b) : "r"(v));
}

template <int STAGES, bool PS1>
__global__ void __launch_bounds__(256, 2) attn_wg_kernel(
    const uint8_t* __restrict__ q8, const uint8_t* __restrict__ k_cache, const uint8_t* __restrict__ v_cache,
    const int* __restrict__ page_table, const int* __restrict__ cache_seqlens, const float* __restrict__ k_scale,
    float* __restrict__ part_o, float2* __restrict__ part_ml,
    int B, int L, int Hq, int Hkv, int ps, int maxp, int window, int NC, float scale_log2_base) {
  constexpr int RP = 64;
  constexpr int STAGE_BYTES = 16384;
  constexpr int NT = 256, RSTEP = NT / 8, NR = 64 / RSTEP;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);  // stays a shared-memory pointer (LDS/STS)
  const uint32_t qs = smem_u32(smem + STAGES * STAGE_BYTES);    // [64 rows][128 B]: both heads' FP8 queries
  const uint32_t v16base = qs + 8192;                           // [2 bufs][2 heads][64 keys][128 B] f16 V
  int* s_pt = reinterpret_cast<int*>(smem + STAGES * STAGE_BYTES + 8192 + 32768);
  __shared__ int s_b[MAXSEG], s_t0[MAXSEG], s_t1[MAXSEG], s_tbeg[MAXSEG], s_tend[MAXSEG], s_st[MAXSEG], s_p0[MAXSEG];
  __shared__ int s_nseg, s_ntiles;
  __shared__ __align__(8) uint64_t full_bar[STAGES], empty_bar[STAGES];

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int c = blockIdx.x, hp = blockIdx.y;
  const int R = 8 * L;

  if (warp == 0) {
    long long T = 0;
    for (int base = 0; base < B; base += 32) {
      int b = base + lane, len = 0;
      if (b < B) { int st, cs; req_range(cache_seqlens, b, L, window, st, cs); len = cs - st; }
#pragma unroll
      for (int o = 16; o; o >>= 1) len += __shfl_xor_sync(0xffffffffu, len, o);
      T += len;
    }
    const long long g0 = (long long)c * T / NC, g1 = (long long)(c + 1) * T / NC;
    long long carry = 0;
    int nseg = 0, tiles = 0;
    for (int base = 0; base < B; base += 32) {
      int b = base + lane, len = 0, st = 0, cs = 0;
      if (b < B) { req_range(cache_seqlens, b, L, window, st, cs); len = cs - st; }
      int incl = len;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) { int v = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += v; }
      long long E = carry + incl, S = E - len;
      bool ov = (b < B) && (g0 < E) && (g1 > S);
      int t0 = 0, t1 = 0, nt = 0;
      if (ov) {
        t0 = (int)(max(g0, S) - S);
        t1 = (int)(min(g1, E) - S);
        nt = t1 > t0 ? (t1 - t0 + 63) / 64 : 0;
      }
      unsigned m = __ballot_sync(0xffffffffu, ov);
      int idx = nseg + __popc(m & ((1u << lane) - 1));
      int tincl = nt;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) { int v = __shfl_up_sync(0xffffffffu, tincl, o); if (lane >= o) tincl += v; }
      if (ov && idx < MAXSEG) {
        s_b[idx] = b; s_t0[idx] = t0; s_t1[idx] = t1; s_st[idx] = st; s_p0[idx] = cs - L;
        s_tbeg[idx] = tiles + tincl - nt; s_tend[idx] = tiles + tincl;
      }
      nseg += __popc(m);
      tiles += __shfl_sync(0xffffffffu, tincl, 31);
      carry += __shfl_sync(0xffffffffu, incl, 31);
    }
    if (lane == 0) { s_nseg = min(nseg, MAXSEG); s_ntiles = tiles; }
  }
  if (MBAR && tid == 0) {
    for (int s = 0; s < STAGES; s++) {
      mbar_init(&full_bar[s], 256);
      mbar_init(&empty_bar[s], 256);
    }
  }
  // Page-table ring starts as row 0, so rows past a segment's end (gathered unpredicated on page
  // size 1, then masked) always read valid cache rows.
  if (PS1)
    for (int i = tid; i < 2 * STAGES * 64; i += 256) s_pt[i] = 0;
  __syncthreads();
  const int nseg = s_nseg, ntiles = s_ntiles;
  const int rowstride = Hkv * 64;
  const float sl2 = scale_log2_base * k_scale[0];

  pdl_wait();

  constexpr int PTS = 2 * STAGES;
  const int chunk = tid & 7, rbase = tid >> 3;
  // Producer cursors: tiles are issued in order, so each keeps the next tile's first key and its
  // segment's end instead of looking the segment up per tile.
  int pt_seg = 0, pt_kp = 0, pt_end = 0;
  const int* pt_row = page_table;
  int kv_seg = 0, kv_kp = 0, kv_end = 0;
  if (nseg > 0) {
    pt_kp = kv_kp = s_st[0] + s_t0[0];
    pt_end = kv_end = s_st[0] + s_t1[0];
    pt_row = page_table + (int64_t)s_b[0] * maxp;
  }
  const uint8_t* kc_col = k_cache + hp * 128 + chunk * 16;
  const uint8_t* vc_col = v_cache + hp * 128 + chunk * 16;
  auto issue_pt = [&](int kt) {
    if (kt >= ntiles) return;
    if (tid < min(64, pt_end - pt_kp)) {
      const int kp = pt_kp + tid;
      cp_async4(smem_u32(s_pt + (kt % PTS) * 64 + tid), pt_row + (PS1 ? kp : kp / ps));
    }
    pt_kp += 64;
    if (pt_kp >= pt_end && pt_seg + 1 < nseg) {
      pt_seg++;
      pt_kp = s_st[pt_seg] + s_t0[pt_seg];
      pt_end = s_st[pt_seg] + s_t1[pt_seg];
      pt_row = page_table + (int64_t)s_b[pt_seg] * maxp;
    }
  };
  const uint32_t dsto = smem_u32(smem) + rbase * 128 + ((chunk ^ (rbase & 7)) << 4);
  const uint32_t ptso = smem_u32(s_pt) + rbase * 4;
  auto issue_kv = [&](int kt) {
    if (kt >= ntiles) return;
    if (PS1) {
      // Unpredicated: stale ring entries are valid rows, masked later.
      const uint32_t kb = dsto + (kt % STAGES) * STAGE_BYTES;
      const uint32_t pts = ptso + (kt % PTS) * 256;
      uint32_t pe0, pe1;
      asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(pe0) : "r"(pts) : "memory");
      asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(pe1) : "r"(pts + 128) : "memory");
      const size_t o0 = (size_t)pe0 * (uint32_t)rowstride, o1 = (size_t)pe1 * (uint32_t)rowstride;
      {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(kb), "l"(kc_col + o0) : "memory");
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(kb + 8192), "l"(vc_col + o0) : "memory");
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(kb + 4096), "l"(kc_col + o1) : "memory");
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(kb + 12288), "l"(vc_col + o1) : "memory");
      }
      return;
    }
    const int cnt = min(64, kv_end - kv_kp);
    const uint32_t kb = smem_u32(smem + (kt % STAGES) * STAGE_BYTES);
    const uint32_t pts = smem_u32(s_pt + (kt % PTS) * 64);
#pragma unroll
    for (int i = 0; i < NR; i++) {
      const int r = rbase + i * RSTEP;
      const uint32_t dst = kb + r * 128 + ((chunk ^ (r & 7)) << 4);
      const bool ok = r < cnt;
      int pe;
      asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(pe) : "r"(pts + 4 * r) : "memory");
      const int row = PS1 ? pe : pe * ps + (kv_kp + r) % ps;
      const int64_t off = ok ? (int64_t)row * rowstride : 0;
      {
      cp_async16(dst, kc_col + off, ok ? 16 : 0);
      cp_async16(dst + 8192, vc_col + off, ok ? 16 : 0);
      }
    }
    kv_kp += 64;
    if (kv_kp >= kv_end && kv_seg + 1 < nseg) {
      kv_seg++;
      kv_kp = s_st[kv_seg] + s_t0[kv_seg];
      kv_end = s_st[kv_seg] + s_t1[kv_seg];
    }
  };

  // ---- consumer state: warpgroup hh owns KV head hp*2+hh; warp w of it rows 16w.., lane rows g, g+8
  const int hh = tid >> 7, wtid = tid & 127, w = wtid >> 5;
  const int g = lane >> 2, t4 = lane & 3;
  const int kvh = hp * 2 + hh;
  const int r0 = 16 * w + g;
  float S[32], O[32];
  float m_r[2], l_r[2];
  int cseg = 0;

  auto reset = [&](int seg) {
#pragma unroll
    for (int i = 0; i < 32; i++) O[i] = 0.f;
    m_r[0] = m_r[1] = -INFINITY;
    l_r[0] = l_r[1] = 0.f;
    if (seg < nseg) {
      const int b = s_b[seg];
#pragma unroll
      for (int i = 0; i < 2; i++) {
        const int q = wtid + 128 * i, row = q & 63, cc = q >> 6;
        const int j = row >> 3, gi = row & 7;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (row < R) v = *reinterpret_cast<const uint4*>(q8 + (((int64_t)(b * L + j) * Hq) + kvh * 8 + gi) * 64 + 16 * cc);
        uint32_t dst = qs + row * 128 + (((4 * hh + cc) ^ (row & 7)) << 4);
        asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
      }
      fence_async();
      bar_named(1 + hh, 128);
    }
  };

  auto finalize = [&](int seg) {
#pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      float l = l_r[hr];
      l += __shfl_xor_sync(0xffffffffu, l, 1);
      l += __shfl_xor_sync(0xffffffffu, l, 2);
      l_r[hr] = l;
    }
    const int b = seg < nseg ? s_b[seg] : 0;
    const int64_t slotbase = ((int64_t)hp * (NC + B) + c + b) * (2 * RP) + hh * RP;
#pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      const int r = r0 + 8 * hr;
      if (r < R) {
        float* dst = part_o + (slotbase + r) * 64 + 2 * t4;
#pragma unroll
        for (int j = 0; j < 8; j++)
          *reinterpret_cast<float2*>(dst + 8 * j) = make_float2(O[4 * j + 2 * hr], O[4 * j + 2 * hr + 1]);
        if (t4 == 0) part_ml[slotbase + r] = make_float2(m_r[hr], l_r[hr]);
      }
    }
  };

  // ---- pipeline
  for (int s = 0; s < 2 * STAGES - 1; s++) issue_pt(s);
  cp_commit();
  reset(0);
  cp_wait<0>();
  __syncthreads();
#pragma unroll
  for (int s = 0; s < STAGES - 1; s++) {
    issue_kv(s);
    if (MBAR) {
      if (s < ntiles) mbar_cp_arrive(&full_bar[s]);
    } else {
      cp_commit();
    }
  }

  // Segment state in registers: key of tile kt is seg_k0 + 64 kt; tiles past seg_lim or before
  // seg_wlo need the mask.
  int seg_tend = 0, seg_k0 = 0, seg_kend = 0, seg_p0 = 0, seg_lim = 0, seg_wlo = 0;
  auto load_seg = [&](int s) {
    if (s < nseg) {
      seg_tend = s_tend[s];
      seg_p0 = s_p0[s];
      const int st = s_st[s];
      seg_k0 = st + s_t0[s] - 64 * s_tbeg[s];
      seg_kend = st + s_t1[s];
      seg_lim = min(seg_kend - 1, seg_p0);
      seg_wlo = window > 0 ? seg_p0 + L - window : INT_MIN;
    } else {
      seg_tend = INT_MAX;
    }
  };
  load_seg(0);
  const uint64_t dq0 = gdesc(qs + 64 * hh), dq1 = gdesc(qs + 64 * hh + 32);
  const uint64_t dk0 = gdesc(smem_u32(smem) + 64 * hh);
  const uint64_t dv0 = gdesc(v16base + hh * 8192);

  for (int kt = 0; kt < ntiles; kt++) {
    if (MBAR) {
      // Stage (kt-1)%STAGES is free once both warpgroups released tile kt-1.
      if (!PLATE && kt + STAGES - 1 < ntiles) {
        if (kt >= 1) mbar_wait(&empty_bar[(kt - 1) % STAGES], ((kt - 1) / STAGES) & 1);
        issue_kv(kt + STAGES - 1);
        issue_pt(kt + 2 * STAGES - 1);
        mbar_cp_arrive(&full_bar[(kt + STAGES - 1) % STAGES]);
      }
      mbar_wait(&full_bar[kt % STAGES], (kt / STAGES) & 1);
      fence_async();
    } else {
    cp_wait<STAGES - 2>();
    fence_async();
    __syncthreads();
    issue_kv(kt + STAGES - 1);
    issue_pt(kt + 2 * STAGES - 1);
    cp_commit();
    }

    if (kt >= seg_tend) {
      wg_wait<0>();
      reg_fence(O);
      while (kt >= seg_tend) {
        finalize(cseg);
        cseg++;
        reset(cseg);
        load_seg(cseg);
      }
    }
    const int p0 = seg_p0;
    const int kfirst = seg_k0 + 64 * kt;
    const bool need_mask = kfirst + 63 > seg_lim || kfirst < seg_wlo;

    const uint32_t kb = smem_u32(smem + (kt % STAGES) * STAGE_BYTES);
    const uint32_t vb = kb + 8192;
    const uint32_t v16 = v16base + ((kt & 1) * 2 + hh) * 8192;
    const uint64_t dk = dk0 + (uint32_t)((kt % STAGES) * (STAGE_BYTES >> 4));
    const uint64_t dv = dv0 + (uint32_t)((kt & 1) * 1024);

    // QK^T (FP8 wgmma), async
    reg_fence(S);
    wg_fence();
    wgmma_qk(S, dq0, dk, 0);
    wgmma_qk(S, dq1, dk + 2, 1);
    wg_commit();
    if (MBAR && PLATE && kt + STAGES - 1 < ntiles) {
      if (kt >= 1) mbar_wait(&empty_bar[(kt - 1) % STAGES], ((kt - 1) / STAGES) & 1);
      issue_kv(kt + STAGES - 1);
      issue_pt(kt + 2 * STAGES - 1);
      mbar_cp_arrive(&full_bar[(kt + STAGES - 1) % STAGES]);
    }

    // V (FP8) -> f16 MN-major swizzled tile, overlapping the QK
#pragma unroll
    for (int i = 0; i < 2; i++) {
      const int row = wtid & 63, cc = (wtid >> 6) + 2 * i;
      uint32_t x0, x1, x2, x3;
      asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                   : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3) : "r"(vb + row * 128 + (((4 * hh + cc) ^ (row & 7)) << 4)));
      uint32_t y[8];
      e4m3x4_to_f16x4(x0, y[0], y[1]);
      e4m3x4_to_f16x4(x1, y[2], y[3]);
      e4m3x4_to_f16x4(x2, y[4], y[5]);
      e4m3x4_to_f16x4(x3, y[6], y[7]);
      const uint32_t d0 = v16 + row * 128 + (((2 * cc) ^ (row & 7)) << 4);
      const uint32_t d1 = v16 + row * 128 + (((2 * cc + 1) ^ (row & 7)) << 4);
      asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(d0), "r"(y[0]), "r"(y[1]), "r"(y[2]), "r"(y[3]) : "memory");
      asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(d1), "r"(y[4]), "r"(y[5]), "r"(y[6]), "r"(y[7]) : "memory");
    }

    wg_wait<0>();
    reg_fence(S);
    reg_fence(O);
    if (MBAR) mbar_arrive(&empty_bar[kt % STAGES]);  // this thread is done with the stage

    if (need_mask) {
#pragma unroll
      for (int hr = 0; hr < 2; hr++) {
        const int r = r0 + 8 * hr;
        const int pj = p0 + min(r >> 3, L - 1);
#pragma unroll
        for (int j = 0; j < 8; j++)
#pragma unroll
          for (int e = 0; e < 2; e++) {
            const int col = 8 * j + 2 * t4 + e;
            const int kp = kfirst + col;
            const bool ok = kp < seg_kend && kp <= pj && (window <= 0 || kp > pj - window);
            if (!ok) S[4 * j + 2 * hr + e] = -INFINITY;
          }
      }
    }
    // Online softmax against a lazily updated max m. Fast path: P = 2^(s*scale - m) with the
    // current m, accepted when every row's partial sum is <= 256 (so every P is exact in f16).
    // Otherwise (and while m is still -inf) the exact path takes the true row max, rescales O
    // and l, and recomputes P.
    uint32_t pa[4][4];
    float rs[2];
    auto exp_tile = [&]() {
#pragma unroll
      for (int hr = 0; hr < 2; hr++) {
        const float base = m_r[hr] == -INFINITY ? 0.f : m_r[hr];
        float f[8];
#pragma unroll
        for (int j = 0; j < 8; j++) {
          const float e0 = ex2(fmaf(S[4 * j + 2 * hr], sl2, -base)), e1 = ex2(fmaf(S[4 * j + 2 * hr + 1], sl2, -base));
          pa[j >> 1][(j & 1) * 2 + hr] = pack_f16_rn(e0, e1);
          f[j] = e0 + e1;
        }
        // the row sum in FP32, from the FP32 exponentials
        rs[hr] = ((f[0] + f[1]) + (f[2] + f[3])) + ((f[4] + f[5]) + (f[6] + f[7]));
      }
    };
    exp_tile();
    const bool bad = (!(rs[0] <= 256.f) || !(rs[1] <= 256.f) || m_r[0] == -INFINITY || m_r[1] == -INFINITY);
    if (__any_sync(0xffffffffu, bad)) {
#pragma unroll
      for (int hr = 0; hr < 2; hr++) {
        float a[8];
#pragma unroll
        for (int j = 0; j < 8; j++) a[j] = fmaxf(S[4 * j + 2 * hr], S[4 * j + 2 * hr + 1]);
        a[0] = fmaxf(a[0], a[1]); a[2] = fmaxf(a[2], a[3]); a[4] = fmaxf(a[4], a[5]); a[6] = fmaxf(a[6], a[7]);
        a[0] = fmaxf(a[0], a[2]); a[4] = fmaxf(a[4], a[6]);
        float mx = fmaxf(a[0], a[4]);
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float mnew = fmaxf(m_r[hr], mx * sl2);
        const float corr = ex2(m_r[hr] - (mnew == -INFINITY ? 0.f : mnew));
        m_r[hr] = mnew;
        l_r[hr] *= corr;
#pragma unroll
        for (int j = 0; j < 8; j++) {
          O[4 * j + 2 * hr] *= corr;
          O[4 * j + 2 * hr + 1] *= corr;
        }
      }
      exp_tile();
    }
    l_r[0] += rs[0];
    l_r[1] += rs[1];

    fence_async();
    bar_named(1 + hh, 128);
    reg_fence(O);
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; kk++) wgmma_pv(O, pa[kk], dv + kk * 128);
    wg_commit();
  }
  wg_wait<0>();
  reg_fence(O);
  pdl_launch();
  while (cseg < nseg) {
    finalize(cseg);
    cseg++;
    reset(cseg);
  }
}

template <int STAGES>
static size_t attn_wg_smem() { return 1024 + STAGES * 16384 + 8192 + 32768 + 2 * STAGES * 64 * 4; }

template <int STAGES>
static int attn_wg_wave() {
  static int wave = 0;
  if (!wave) {
    size_t smem = attn_wg_smem<STAGES>();
    auto kern = attn_wg_kernel<STAGES, true>;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    cudaFuncSetAttribute(attn_wg_kernel<STAGES, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    int occ = 0, dev = 0, sms = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kern, 256, smem);
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    wave = max(1, occ) * sms;
  }
  return wave;
}

// ---------------------------------------------------------------------------------------------
// 2b'. warp-specialized verify-block attention for full layers on page size 1: attn_wg_kernel's
// schedule, softmax and masking, one CTA of 640 threads per SM. Warpgroup 0 (32 registers) only
// streams the page table and the K/V rows into an 8-stage ring, up to LAG tiles in flight.
// Warpgroups 1-4 (112 registers) run QK, the V convert (under the QK), softmax and PV: warpgroup
// 1 + hh + 2 par owns KV head hp*2+hh on the CTA's tiles of parity par, with its own query tile and
// two f16 V buffers, and writes its own partial (rows par*64.. of the head's RP = 128), which the
// combine merges. Barriers: full (producer cp.async), empty (consumers done with the stage).
#ifndef WSK
#define WSK 1
#endif
#ifndef WSLAG
#define WSLAG 5
#endif
#ifndef WSTB
#define WSTB 1  // attn_ws one-request full layer: page-table loads before the cache length (see the kernel)
#endif
#ifndef WSLAG_FEW
#define WSLAG_FEW 2
#endif
#ifndef WSSCH
#define WSSCH 1
#endif
#ifndef WSSCHD
#define WSSCHD 1  // WSSCH on the D1 (batched full decode) instances too: warp 0's 8 real rows only
#endif
#ifndef ABLD1
#define ABLD1 0  // (stub, wrong output) D1: 1 drops the V transpose and the PV, 2 the transpose only
#endif
#ifndef SCHH
#define SCHH 3  // SCH: the lazy reference sits SCHH binades under the row max (codes <= 56 + 8 SCHH + 1 after a redo)
#endif
#ifndef WSST
#define WSST 8
#endif
#ifndef WSPC
#define WSPC 0
#endif
#ifndef PREG
#define PREG 32
#endif
#ifndef CREG
#define CREG 112
#endif
// D1 (WSDEC, attention-decode fbb7512f62ee: batched full-layer decode steps, L = 1): rows 8-63 of each consumer
// warpgroup are padding, so warps 1-3 skip the mask / exp / max (P = 0) and warp 0 its rows 8-15
// DKT (WSDK, attention-decode 8b27601afd72, with D1): no prologue; the consumers make their FP8 queries from the
// FP32 qkv (RMSNorm, theta 0) and write the step's new K/V rows, and the producer syncs with them (barrier 11)
// before its first tile holding one
// SC (WSSC1, one request): the FP8 PV and WSSCH's Schraudolph softmax on the split-partials path too, at any lag
template <int STAGES, int LAG, bool ADD = false, bool D1 = false, bool DKT = false, bool SC = false>
__global__ void __launch_bounds__(640, 1) attn_ws_kernel(
    const uint8_t* __restrict__ q8, const uint8_t* __restrict__ k_cache, const uint8_t* __restrict__ v_cache,
    const int* __restrict__ page_table, const int* __restrict__ cache_seqlens, const float* __restrict__ k_scale,
    float* __restrict__ part_o, float2* __restrict__ part_ml,
    int B, int L, int Hq, int Hkv, int maxp, int window, int NC, float scale_log2_base, int o32,
    const float* __restrict__ qkv, int W, const int64_t* __restrict__ cache_loc, uint8_t* __restrict__ kcw,
    uint8_t* __restrict__ vcw, const float* __restrict__ v_scale) {
  constexpr int RP = 128;
  constexpr bool DK = D1 && DKT;
  constexpr int STAGE_BYTES = 16384;
  constexpr int PTS = 16, PLA = LAG + 1;
  constexpr int F8 = LAG != WSLAG_FEW || SC ? WSF8 : 0;  // few tiles per CTA: the f16 PV's shorter chain wins (v1 full x0.99)
  constexpr float LZT = F8 ? LZT_WS8 : LZT_WS, LZH = F8 ? LZH_WS8 : LZH_WS;
  // WSSCH (batched verify blocks, the REDM instance): QK in f16 accumulators, P's E4M3 codes from two HFMA2
  // (Schraudolph 2^x: code = 8 (x - m) + 56) packed by PRMT, the row sums from PV against a ones block
  constexpr bool SCH = WSSCH && F8 && (ADD || SC) && (D1 ? (bool)WSSCHD : !DKT);
  static_assert(LAG < STAGES && PLA < PTS, "ring sizes");
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);  // stays a shared-memory pointer (LDS/STS)
  const uint32_t sbase = smem_u32(smem);
  const uint32_t v16base = sbase + STAGES * STAGE_BYTES;  // [4 consumers][2 bufs][64 keys][128 B] f16 V
  const uint32_t qsbase = v16base + 65536;                // [2 parities][64 rows][128 B]: both heads' FP8 queries
  int* s_pt = reinterpret_cast<int*>(smem + STAGES * STAGE_BYTES + 65536 + 16384);
  __shared__ int s_b[MAXSEG], s_t0[MAXSEG], s_t1[MAXSEG], s_tbeg[MAXSEG], s_tend[MAXSEG], s_st[MAXSEG], s_p0[MAXSEG];
  __shared__ int s_nseg, s_ntiles, s_dep;
  __shared__ __align__(8) uint64_t full_bar[STAGES], empty_bar[STAGES];
  constexpr int NV = 4;  // WSPC: f16 V slots [2 heads][64 keys][128 B], converted by the producer
  __shared__ __align__(8) uint64_t v16r_bar[NV], v16e_bar[NV];

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int c = blockIdx.x, hp = blockIdx.y;
  const int R = 8 * L;

  // WSTB (one request, full layer): the tile-aligned split runs over the page table's capacity, so threads
  // 0-63 (the producer's page-table threads) issue the first PLA tiles' page-table loads beside the
  // cache-length load; the length then trims the range (every CTA writes its partial, empty or not)
  const bool wstb = WSTB && B == 1 && B1SCHED && window == 0;
  int st_t0 = 0, st_t1 = 0;
  if (wstb) {
    const int cap = maxp;  // (page size 1)
    const int T = (cap + 63) / 64, base = T / NC, ex = T - base * NC, a = c * base + min(c, ex);
    st_t0 = min(cap, 64 * a);
    st_t1 = min(cap, 64 * (a + base + (c < ex)));
    if (tid < 64) {
#pragma unroll
      for (int t = 0; t < PLA; t++) {
        const int kp = st_t0 + 64 * t + tid;
        if (kp < st_t1) cp_async4(smem_u32(s_pt + (t % PTS) * 64 + (PTV4 ? ((tid & 15) * 4 + (tid >> 4)) : tid)), page_table + kp);
      }
      cp_commit();
    }
    if (tid == 32) {
      int st, cs;
      req_range(cache_seqlens, 0, L, window, st, cs);
      const int len = cs - st;
      const int t0 = min(len, st_t0), t1 = min(len, st_t1);
      const int nt = t1 > t0 ? (t1 - t0 + 63) / 64 : 0;
      s_b[0] = 0; s_t0[0] = t0; s_t1[0] = t1; s_st[0] = st; s_p0[0] = cs - L;
      s_tbeg[0] = 0; s_tend[0] = nt;
      s_nseg = 1;
      s_ntiles = nt;
      s_dep = nt > 0 && t1 > cs - L - st ? max(0, cs - L - st - t0) / 64 : INT_MAX;
    }
  } else if (B == 1 && B1SCHED) {
    // one request: its range split evenly over the NC CTAs, without the warp scans of the general case
    // (warp 1, so thread 0's barrier inits run beside it)
    if (tid == 32) {
      int st, cs;
      req_range(cache_seqlens, 0, L, window, st, cs);
      const int len = cs - st;
#if TALW
      // whole 64-key tiles per CTA, the extra ones to the CTAs dispatched first
      const int T = (len + 63) / 64, base = T / NC, ex = T - base * NC, a = c * base + min(c, ex);
      const int t0 = min(len, 64 * a), t1 = min(len, 64 * (a + base + (c < ex)));
#else
      const int t0 = (int)((long long)c * len / NC), t1 = (int)((long long)(c + 1) * len / NC);
#endif
      const bool ov = t0 < len && t1 > 0;  // (as the general case: an empty range still writes its partial)
      const int nt = ov && t1 > t0 ? (t1 - t0 + 63) / 64 : 0;
      s_b[0] = 0; s_t0[0] = t0; s_t1[0] = t1; s_st[0] = st; s_p0[0] = cs - L;
      s_tbeg[0] = 0; s_tend[0] = nt;
      s_nseg = ov ? 1 : 0;
      s_ntiles = nt;
      s_dep = ov && nt > 0 && t1 > cs - L - st ? max(0, cs - L - st - t0) / 64 : INT_MAX;
    }
  } else if (warp == 0) {
    // WSPEN: every request start but the first counts WSPEN virtual tokens (a CTA that switches requests
    // pays the segment switch, so it gets fewer keys)
    const int pen = B > 1 ? WSPEN : 0;
    long long T = (long long)pen * (B - 1);
    for (int base = 0; base < B; base += 32) {
      int b = base + lane, len = 0;
      if (b < B) { int st, cs; req_range(cache_seqlens, b, L, window, st, cs); len = cs - st; }
#pragma unroll
      for (int o = 16; o; o >>= 1) len += __shfl_xor_sync(0xffffffffu, len, o);
      T += len;
    }
    const long long g0 = (long long)c * T / NC, g1 = (long long)(c + 1) * T / NC;
    long long carry = 0;
    int nseg = 0, tiles = 0, dmin = INT_MAX;
    for (int base = 0; base < B; base += 32) {
      int b = base + lane, len = 0, st = 0, cs = 0;
      if (b < B) { req_range(cache_seqlens, b, L, window, st, cs); len = cs - st; }
      int incl = len + (b > 0 && b < B ? pen : 0);
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) { int v = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += v; }
      long long E = carry + incl, S = E - len;
      bool ov = (b < B) && (g0 < E) && (g1 > S);
      int t0 = 0, t1 = 0, nt = 0;
      if (ov) {
        t0 = (int)(max(g0, S) - S);
        t1 = (int)(min(g1, E) - S);
        nt = t1 > t0 ? (t1 - t0 + 63) / 64 : 0;
      }
      unsigned m = __ballot_sync(0xffffffffu, ov);
      int idx = nseg + __popc(m & ((1u << lane) - 1));
      int tincl = nt;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) { int v = __shfl_up_sync(0xffffffffu, tincl, o); if (lane >= o) tincl += v; }
      if (ov && idx < MAXSEG) {
        s_b[idx] = b; s_t0[idx] = t0; s_t1[idx] = t1; s_st[idx] = st; s_p0[idx] = cs - L;
        s_tbeg[idx] = tiles + tincl - nt; s_tend[idx] = tiles + tincl;
      }
      // first tile holding one of the step's new keys (written by the prologue)
      int dep = INT_MAX;
      if (ov && nt > 0 && t1 > cs - L - st) dep = tiles + tincl - nt + max(0, cs - L - st - t0) / 64;
#pragma unroll
      for (int o = 16; o; o >>= 1) dep = min(dep, __shfl_xor_sync(0xffffffffu, dep, o));
      dmin = min(dmin, dep);
      nseg += __popc(m);
      tiles += __shfl_sync(0xffffffffu, tincl, 31);
      carry += __shfl_sync(0xffffffffu, incl, 31);
    }
    if (lane == 0) { s_nseg = min(nseg, MAXSEG); s_ntiles = tiles; s_dep = dmin; }
  }
  if (tid == 0) {
    for (int s = 0; s < STAGES; s++) {
      mbar_init(&full_bar[s], WSPC ? 64 : 128);
      mbar_init(&empty_bar[s], WSPC ? 320 : 256);
    }
    for (int s = 0; s < NV; s++) {
      mbar_init(&v16r_bar[s], 64);
      mbar_init(&v16e_bar[s], 256);
    }
  }
  // Page-table ring starts as row 0, so rows past a segment's end (gathered unpredicated, then
  // masked) always read valid cache rows.
  for (int i = tid; i < PTS * 64; i += 640)
    if (!wstb || i >= PLA * 64) s_pt[i] = 0;  // (WSTB: the first PLA tiles' rows are in flight)
  __syncthreads();
  const int nseg = s_nseg, ntiles = s_ntiles;
  const int rowstride = Hkv * 64;

#ifndef HOISTK
#define HOISTK 0
#endif
  const float ksc_in = HOISTK ? k_scale[0] : 0.f;
#ifndef WSPDL
#define WSPDL 0
#endif
  // The producer gathers the tiles before the first one holding a new key while the prologue still
  // runs; the consumers need its queries from the start.
  // (DK: the consumers read qkv from the start; the producer never waits, only syncs with their K/V write)
  const int dep_tile = (WSPDL || DK) ? s_dep : 0;
  if (DK ? warp >= 4 : (warp >= 4 || dep_tile <= 0)) pdl_wait();
#ifndef WSEARLY
#define WSEARLY 0
#endif
  if (WSEARLY) pdl_launch();

  if (warp < 4) {
    // ---------------- producer warpgroup
    // ptxas does not limit this code to the count below, so it must stay above what the producer uses
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(PREG) : "memory");
#if WSPC
    if (warp >= 2) {
      // V converter (warps 2-3): tile t's V (both heads, FP8) -> f16 MN-major swizzled slot t % NV once
      // its rows landed; thread = key row
      const int ct = tid - 64, csw = ct & 7;
      for (int t = 0; t < ntiles; t++) {
        const int slot = t % NV;
        mbar_wait(&full_bar[t % STAGES], (t / STAGES) & 1);
        if (t >= NV) mbar_wait(&v16e_bar[slot], ((t / NV) - 1) & 1);
        const uint32_t src = sbase + (t % STAGES) * STAGE_BYTES + 8192 + ct * 128;
        const uint32_t dst = v16base + slot * 16384 + ct * 128;
#pragma unroll
        for (int q = 0; q < 8; q++) {
          const int ch = q >> 2, cc = q & 3;
          uint32_t x0, x1, x2, x3;
          asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                       : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3) : "r"(src + ((q ^ csw) << 4)));
          uint32_t y[8];
          e4m3x4_to_f16x4(x0, y[0], y[1]);
          e4m3x4_to_f16x4(x1, y[2], y[3]);
          e4m3x4_to_f16x4(x2, y[4], y[5]);
          e4m3x4_to_f16x4(x3, y[6], y[7]);
          const uint32_t d = dst + ch * 8192;
          asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(d + (((2 * cc) ^ csw) << 4)), "r"(y[0]), "r"(y[1]), "r"(y[2]), "r"(y[3]) : "memory");
          asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(d + (((2 * cc + 1) ^ csw) << 4)), "r"(y[4]), "r"(y[5]), "r"(y[6]), "r"(y[7]) : "memory");
        }
        mbar_arrive(&empty_bar[t % STAGES]);  // done reading the stage's V
        fence_async();
        mbar_arrive(&v16r_bar[slot]);
      }
      pdl_launch();
      return;
    }
#endif
    constexpr int NPW = WSPC ? 64 : 128, RS = NPW / 8, NK = 64 / RS;  // gather threads, row stride, rows each
    static_assert(!PTV4 || (NPW == 128 && NK == 4), "PTV4 needs 128 gather threads");
    const int chunk = tid & 7, rb = tid >> 3;  // rows rb + RS k, k < NK
#ifdef INSTR
    unsigned long long acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#endif
    int pt_seg = 0, pt_kp = 0, pt_end = 0;
    const int* pt_row = page_table;
    if (nseg > 0) {
      pt_kp = s_st[0] + s_t0[0];
      pt_end = s_st[0] + s_t1[0];
      pt_row = page_table + (int64_t)s_b[0] * maxp;
    }
    const uint32_t ptbase = smem_u32(s_pt);
    auto issue_pt = [&](int t) {
      if (t >= ntiles) return;
      if (tid < min(64, pt_end - pt_kp))
        cp_async4(ptbase + (((unsigned)t % PTS) * 64 + (PTV4 ? ((tid & 15) * 4 + (tid >> 4)) : tid)) * 4, pt_row + pt_kp + tid);
      pt_kp += 64;
      if (pt_kp >= pt_end && pt_seg + 1 < nseg) {
        pt_seg++;
        pt_kp = s_st[pt_seg] + s_t0[pt_seg];
        pt_end = s_st[pt_seg] + s_t1[pt_seg];
        pt_row = page_table + (int64_t)s_b[pt_seg] * maxp;
      }
    };
    const uint8_t* kc_col = k_cache + hp * 128 + chunk * 16;
    const int64_t vdiff = v_cache - k_cache;
    const uint32_t coff = hp * 128 + chunk * 16;  // (OFF32: this thread's column in a row)
    // smem offset of row rb + 16k (all four rows share the swizzle rb & 7)
    const uint32_t dofs = rb * 128 + ((chunk ^ (rb & 7)) << 4);
    if (wstb) {
      for (int t = 0; t < PLA; t++)
        if (t < ntiles) pt_kp += 64;
    } else {
      for (int t = 0; t < PLA; t++) issue_pt(t);
    }
    cp_commit();
    cp_wait<0>();
    if (wstb && tid < 64) {
      // rows past the trimmed end read cache row 0, as in the zeroed ring
#pragma unroll
      for (int t = 0; t < PLA; t++)
        if (st_t0 + 64 * t + tid >= pt_end) s_pt[(t % PTS) * 64 + (PTV4 ? ((tid & 15) * 4 + (tid >> 4)) : tid)] = 0;
    }
    bar_named(5, NPW);
    // (attention-decode 35e168da318a) PBAR: the ring barriers' shared addresses held in registers (opaque to
    // ptxas), not rebuilt per tile from SR_CgaCtaId
    uint32_t pfb = smem_u32(&full_bar[0]), peb = smem_u32(&empty_bar[0]);
    if (PBAR) asm volatile("" : "+r"(pfb), "+r"(peb));
    // LAGX (one request): the CTAs with one tile more than the rest (the first T % NC) keep one more tile in
    // flight (lag up to PLA keeps the page-table entries visible: they went out with tile j - PLA's rows)
    int lagc = LAG;
    if (LAGX && wstb) {
      const int Tt = (maxp + 63) / 64;
      if (c < Tt - (Tt / NC) * NC) lagc = LAG + 1;
    }
    int js = 0, jp = 0, ls = 0, lp = 0;  // RINGC: j % STAGES, (j / STAGES) & 1, and the same for j - lagc
    // OFF32: the loop in two copies, 32-bit row offsets when both pools are at most 4 GB (o32), else 64-bit
    auto ploop = [&](auto o32c) {
    constexpr bool O32 = decltype(o32c)::value;
    for (int j = 0; j < ntiles; j++) {
      // The page-table entries of tile j were issued with tile j - PLA's rows, so waiting for tile
      // j - lagc (all producer threads' copies) makes them visible.
      if (j >= lagc) {
        if (PBAR) mbar_wait_a(pfb + 8 * (RINGC ? ls : (j - lagc) % STAGES), RINGC ? lp : ((j - lagc) / STAGES) & 1);
        else mbar_wait(&full_bar[(j - lagc) % STAGES], ((j - lagc) / STAGES) & 1);
      }
      {
        if (j >= STAGES) {
          if (PBAR) mbar_wait_a(peb + 8 * (RINGC ? js : j % STAGES), RINGC ? jp ^ 1 : ((j / STAGES) - 1) & 1);
          else mbar_wait(&empty_bar[j % STAGES], ((j / STAGES) - 1) & 1);
        }
        if (DK) {
          if (j == dep_tile) bar_named(11, 640);  // the consumers wrote this CTA's new K/V rows
        } else if (j == dep_tile && j > 0) pdl_wait();
        issue_pt(j + PLA);
        const uint32_t kb = sbase + (RINGC ? js : j % STAGES) * STAGE_BYTES + dofs;
        const uint32_t pts = ptbase + ((unsigned)j % PTS) * 256 + (PTV4 ? rb * 16 : rb * 4);
        uint32_t pev[4] = {0u, 0u, 0u, 0u};
        if (PTV4) asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n" : "=r"(pev[0]), "=r"(pev[1]), "=r"(pev[2]), "=r"(pev[3]) : "r"(pts) : "memory");
#pragma unroll
        for (int k = 0; k < NK; k++) {
          uint32_t pe;
          if (PTV4) pe = pev[k];
          else asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(pe) : "r"(pts + 4 * RS * k) : "memory");
          if constexpr (O32) {
            const uint32_t off = pe * (uint32_t)rowstride + coff;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(kb + 128 * RS * k), "l"(k_cache + off) : "memory");
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(kb + 128 * RS * k + 8192), "l"(v_cache + off) : "memory");
          } else {
          const uint8_t* src = kc_col + (size_t)pe * (uint32_t)rowstride;
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(kb + 128 * RS * k), "l"(src) : "memory");
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(kb + 128 * RS * k + 8192), "l"(src + vdiff) : "memory");
          }
        }
        if (PBAR) asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];\n" :: "r"(pfb + 8 * (RINGC ? js : j % STAGES)) : "memory");
        else mbar_cp_arrive(&full_bar[j % STAGES]);
        if (++js == STAGES) { js = 0; jp ^= 1; }
        if (j >= lagc && ++ls == STAGES) { ls = 0; lp ^= 1; }
      }
    }
    };
    if (OFF32 && o32) ploop(std::integral_constant<bool, true>{});
    else ploop(std::integral_constant<bool, false>{});
#ifdef INSTR
    if (lane == 0) for (int i = 0; i < 8; i++) g_dbg[((size_t)(blockIdx.x) * 20 + warp) * 8 + i] = acc[i];
#endif
    pdl_launch();
    return;
  }

  // ---------------- consumers: warpgroup 1 + ci, ci = hh + 2 par, owns KV head hp*2+hh on tiles of parity par;
  // warp w of it rows 16w.., lane rows g, g+8
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(CREG) : "memory");
  const float sl2 = scale_log2_base * (HOISTK ? ksc_in : k_scale[0]);
#ifndef WSU
#define WSU 1
#endif
  // WSU (attention-decode fbb7512f62ee): the warpgroup / warp index and the tile count broadcast from lane 0, so
  // ptxas sees them (and the descriptors, barrier addresses and segment bounds derived from them) warp-uniform
  const int wgu = WSU ? __shfl_sync(0xffffffffu, tid >> 7, 0) : tid >> 7;
  const int ci = wgu - 1, hh = ci & 1, par = ci >> 1, wtid = tid & 127, w = (WSU ? __shfl_sync(0xffffffffu, tid >> 5, 0) : tid >> 5) & 3;
  const int ntiles_c = WSU ? __shfl_sync(0xffffffffu, ntiles, 0) : ntiles;
  const uint32_t qs = qsbase + par * 8192;
  const int g = lane >> 2, t4 = lane & 3;
  const int kvh = hp * 2 + hh;
  const int r0 = 16 * w + g;
  float S[32], O[SCH ? 36 : 32];
  uint32_t Sh[16];
  uint32_t c0r[2] = {0u, 0u};  // SCH: per row half f16x2 of (56 - 8 m) / 128 (0 while m = -inf)
  float m_r[2], l_r[2];
  int cseg = 0;

  auto reset = [&](int seg) {
#pragma unroll
    for (int i = 0; i < (SCH ? 36 : 32); i++) O[i] = 0.f;
    m_r[0] = m_r[1] = -INFINITY;
    l_r[0] = l_r[1] = 0.f;
    if constexpr (SCH) {
      c0r[0] = c0r[1] = 0u;
      // the ones block: V^T rows 64..71 of both V^T buffers (PMERGE's hand-over overwrites them, so every reset)
      const uint32_t vo = v16base + ci * 16384 + 4096 + 4 * wtid;
      asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(vo), "r"(0x38383838u) : "memory");
      asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(vo + 8192), "r"(0x38383838u) : "memory");
    }
    if (DK && seg < nseg) {
      // one query token: rows 0-7 are the KV head's 8 q heads (warp 0: lane = (row, quarter)), rows 8-63 zero
      const int b = s_b[seg];
#pragma unroll
      for (int i = 0; i < 2; i++) {
        const int q = wtid + 128 * i, row = q & 63, cc = q >> 6;
        if (row >= 8)
          asm volatile("st.shared.v4.b32 [%0], {%1, %1, %1, %1};\n" :: "r"(qs + row * 128 + (((4 * hh + cc) ^ (row & 7)) << 4)), "r"(0u) : "memory");
      }
      if (w == 0) {
        const int row = lane >> 2, qq = lane & 3;
        const float4* src = reinterpret_cast<const float4*>(qkv + (int64_t)b * W + (kvh * 8 + row) * 64 + 16 * qq);
        const float4 x0 = src[0], x1 = src[1], x2 = src[2], x3 = src[3];
        const float xv[16] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w, x2.x, x2.y, x2.z, x2.w, x3.x, x3.y, x3.z, x3.w};
        float ss = 0.f;
#pragma unroll
        for (int e = 0; e < 16; e++) ss += xv[e] * xv[e];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        const float r = rsqrtf(ss / 64.f + 1e-5f);
        uint32_t o[4];
#pragma unroll
        for (int e = 0; e < 4; e++) {
          const __nv_fp8x2_storage_t p0 = __nv_cvt_float2_to_fp8x2(make_float2(xv[4 * e] * r, xv[4 * e + 1] * r), __NV_SATFINITE, __NV_E4M3);
          const __nv_fp8x2_storage_t p1 = __nv_cvt_float2_to_fp8x2(make_float2(xv[4 * e + 2] * r, xv[4 * e + 3] * r), __NV_SATFINITE, __NV_E4M3);
          o[e] = (uint32_t)p0 | ((uint32_t)p1 << 16);
        }
        const uint32_t dst = qs + row * 128 + (((4 * hh + qq) ^ (row & 7)) << 4);
        asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(dst), "r"(o[0]), "r"(o[1]), "r"(o[2]), "r"(o[3]) : "memory");
      }
      fence_async();
      bar_named(1 + ci, 128);
    } else if (seg < nseg) {
      const int b = s_b[seg];
#pragma unroll
      for (int i = 0; i < 2; i++) {
        const int q = wtid + 128 * i, row = q & 63, cc = q >> 6;
        const int j = row >> 3, gi = row & 7;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (row < R) v = *reinterpret_cast<const uint4*>(q8 + (((int64_t)(b * L + j) * Hq) + kvh * 8 + gi) * 64 + 16 * cc);
        uint32_t dst = qs + row * 128 + (((4 * hh + cc) ^ (row & 7)) << 4);
        asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
      }
      fence_async();
      bar_named(1 + ci, 128);
    }
  };

  auto finalize = [&](int seg) {
#pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      if constexpr (SCH) {
        l_r[hr] = O[32 + 2 * hr];  // (every column of the ones block holds the row's sum)
        continue;
      }
      float l = l_r[hr];
      l += __shfl_xor_sync(0xffffffffu, l, 1);
      l += __shfl_xor_sync(0xffffffffu, l, 2);
      l_r[hr] = l;
    }
    if (PMERGE) {
      // the two parities' partials of this head merge here: parity 1 hands its O (in its own, idle, f16 V
      // buffers) and (m, l) over shared memory, parity 0 merges and writes the one partial
      float* xo = reinterpret_cast<float*>(smem + STAGES * STAGE_BYTES + (hh + 2) * 16384);
      float* xml = reinterpret_cast<float*>(s_pt + PTS * 64) + hh * 512;
      if (par == 1 && !(D1 && w != 0)) {
#pragma unroll
        for (int i = 0; i < 32; i++) xo[i * 128 + wtid] = O[i];
#pragma unroll
        for (int hr = 0; hr < 2; hr++) {
          xml[hr * 128 + wtid] = m_r[hr];
          xml[(2 + hr) * 128 + wtid] = l_r[hr];
        }
      }
      bar_named(6 + hh, 256);
      if (par == 0 && !(D1 && w != 0)) {
#pragma unroll
        for (int hr = 0; hr < 2; hr++) {
          const float m1 = xml[hr * 128 + wtid], l1 = xml[(2 + hr) * 128 + wtid];
          const float mn = fmaxf(m_r[hr], m1);
          const float bs = mn == -INFINITY ? 0.f : mn;
          const float f0 = ex2(m_r[hr] - bs), f1 = ex2(m1 - bs);
          m_r[hr] = mn;
          l_r[hr] = l_r[hr] * f0 + l1 * f1;
#pragma unroll
          for (int j = 0; j < 8; j++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
              const int k = 4 * j + 2 * hr + e;
              O[k] = O[k] * f0 + xo[k * 128 + wtid] * f1;
            }
        }
      }
      bar_named(8 + hh, 256);
      if (par == 1) return;
    }
    if constexpr (ADD) {
      // REDM: the split's partial (both parities merged), scaled by 2^m, added into the request's rows
      // [hp][b][hh][R]; the logits are < 72 in log2 units, so 2^m keeps every partial in f32 range
      if (seg >= nseg) return;
      const int64_t gq = (((int64_t)hp * B + s_b[seg]) * 2 + hh) * R;
      const int64_t nacc = (int64_t)gridDim.y * B * 2 * R * 64;
#pragma unroll
      for (int hr = 0; hr < 2; hr++) {
        const int r = r0 + 8 * hr;
        if (r < R) {
          const float f = ex2(m_r[hr]);
          float* dst = part_o + (gq + r) * 64 + 2 * t4;  // (ADD: part_o is the accumulator)
#pragma unroll
          for (int j = 0; j < 8; j++)
            asm volatile("red.global.add.v2.f32 [%0], {%1, %2};\n" :: "l"(dst + 8 * j), "f"(O[4 * j + 2 * hr] * f),
                         "f"(O[4 * j + 2 * hr + 1] * f) : "memory");
          if (t4 == 0) asm volatile("red.global.add.f32 [%0], %1;\n" :: "l"(part_o + nacc + gq + r), "f"(l_r[hr] * f) : "memory");
        }
      }
      return;
    }
    const int b = seg < nseg ? s_b[seg] : 0;
    const int64_t slotbase = ((int64_t)hp * (NC + B) + c + b) * (2 * RP) + hh * RP + par * 64;
#pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      const int r = r0 + 8 * hr;
      if (r < R) {
        float* dst = part_o + (slotbase + r) * 64 + 2 * t4;
#pragma unroll
        for (int j = 0; j < 8; j++)
          *reinterpret_cast<float2*>(dst + 8 * j) = make_float2(O[4 * j + 2 * hr], O[4 * j + 2 * hr + 1]);
        if (t4 == 0) part_ml[slotbase + r] = make_float2(m_r[hr], l_r[hr]);
      }
    }
  };

  reset(0);
  if constexpr (DK) {
    // the new key rows of the segments ending at their request's last key, head kvh: parity 0 writes K, 1 V;
    // thread = (n-th such segment mod 8, 4 dims)
    if (s_dep != INT_MAX) {
      const int k = wtid >> 4, d = (wtid & 15) * 4;
      const unsigned hm = 0xffffu << (lane & 16);
      const float dv = par == 0 ? k_scale[0] : v_scale[0];
      for (int i = 0, n = 0; i < nseg; i++) {
        if (s_st[i] + s_t1[i] != s_p0[i] + 1 || (n++ & 7) != k) continue;
        const int b = s_b[i];
        const float4 x = *reinterpret_cast<const float4*>(qkv + (int64_t)b * W + (Hq + par * Hkv + kvh) * 64 + d);
        const int64_t loc = cache_loc[b];
        float ss = x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) ss += __shfl_xor_sync(hm, ss, o);
        const float sc = par == 0 ? rsqrtf(ss / 64.f + 1e-5f) : 1.f;
        const __nv_fp8x2_storage_t q0 = __nv_cvt_float2_to_fp8x2(make_float2((x.x * sc) / dv, (x.y * sc) / dv), __NV_SATFINITE, __NV_E4M3);
        const __nv_fp8x2_storage_t q1 = __nv_cvt_float2_to_fp8x2(make_float2((x.z * sc) / dv, (x.w * sc) / dv), __NV_SATFINITE, __NV_E4M3);
        *reinterpret_cast<uint32_t*>((par == 0 ? kcw : vcw) + (loc * Hkv + kvh) * 64 + d) = (uint32_t)q0 | ((uint32_t)q1 << 16);
      }
      __threadfence_block();
      asm volatile("bar.arrive 11, 640;\n" ::: "memory");
    }
  }
  int seg_tend = 0, seg_k0 = 0, seg_kend = 0, seg_p0 = 0, seg_lim = 0, seg_wlo = 0;
  auto load_seg = [&](int s) {
    if (s < nseg) {
      auto U = [](int x) { return WSU ? __shfl_sync(0xffffffffu, x, 0) : x; };
      seg_tend = U(s_tend[s]);
      seg_p0 = U(s_p0[s]);
      const int st = U(s_st[s]);
      seg_k0 = st + U(s_t0[s]) - 64 * U(s_tbeg[s]);
      seg_kend = st + U(s_t1[s]);
      seg_lim = min(seg_kend - 1, seg_p0);
      seg_wlo = window > 0 ? seg_p0 + L - window : INT_MIN;
    } else {
      seg_tend = INT_MAX;
    }
  };
  load_seg(0);
  const uint64_t dq0 = gdesc(qs + 64 * hh), dq1 = gdesc(qs + 64 * hh + 32);
  const uint64_t dk0 = gdesc(sbase + 64 * hh);
  // this warpgroup's two f16 V buffers [64 keys][128 B], and this thread's convert offsets
  const uint32_t v16w = v16base + ci * 16384;
  const uint64_t dv0 = F8 ? gdesc64w(v16w) : gdesc(v16w);
  // F8: warp tw4 of the WG transposes keys 16 tw4 .. + 15 of its head's V: this lane's ldmatrix.trans row address
  // (key, 16 B chunk), then its stmatrix row address in V^T [64 dims][64 B, 64 B swizzle] (k 16 tw4 ..)
  const int tw4 = wtid >> 5, tl = wtid & 31, tkey = 16 * tw4 + (tl & 7) + 8 * ((tl >> 3) & 1);
  const uint32_t tsrc0 = tkey * 128 + (((4 * hh + (tl >> 4)) ^ (tkey & 7)) << 4);
  const uint32_t tsrc1 = tkey * 128 + (((4 * hh + 2 + (tl >> 4)) ^ (tkey & 7)) << 4);
  // stmatrix rows. Matrix mi = tl >> 3 (chunk 2 i + (mi >> 1)), row j = tl & 7 holds dim 2 j + ((mi ^ (j >> 2)) & 1)
  // (dims 0..7 mod 8 over a matrix's rows: conflict-free); lane dp gives matrix 0 its even dim for dp < 4, else odd
  const int tmi = tl >> 3, tj = tl & 7, tdim = 16 * (tmi >> 1) + 2 * tj + ((tmi ^ (tj >> 2)) & 1);
  const uint32_t tstm = tdim * 64 + ((tw4 ^ ((tdim >> 1) & 3)) << 4);
  const uint32_t tsel0 = (tl >> 2) < 4 ? 0x6420u : 0x7531u, tsel1 = tsel0 ^ 0x1111u;
  // VTAB (F8, attention-decode 35e168da318a): this thread's V^T offsets and selector and the K / V^T / Q descriptors'
  // low words in shared tables (bytes 5120.. of parity 0's V^T buffers, past the 72 rows; PMERGE's hand-over only
  // touches parity 1's), re-read each tile: ptxas otherwise rematerializes them from tid every tile
  const uint32_t vtab = v16base + (ci & 1) * 16384 + (ci >> 1) * 8192 + 5120 + 16 * wtid;
  const uint32_t wtab = v16base + (ci & 1) * 16384 + (ci >> 1) * 8192 + 7168;
#ifndef VTREG
#define VTREG 1
#endif
  // VTREG: with WSU, this thread's V^T offsets and selector held in two registers across the loop (opaque mov, so
  // ptxas neither rematerializes them from tid nor needs the per-tile table load); the descriptors are plain values
  uint32_t vr0 = 0, vr1 = 0;
  if constexpr (F8 && VTAB && WSU && VTREG) {
    asm volatile("mov.b32 %0, %1;\n" : "=r"(vr0) : "r"((tsrc0 << 16) | tsel0));
    asm volatile("mov.b32 %0, %1;\n" : "=r"(vr1) : "r"((tsrc1 << 16) | tstm));
  }
  if (F8 && VTAB && !(WSU && VTREG)) {
    asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n"
                 :: "r"(vtab), "r"((tsrc0 << 16) | tsel0), "r"((tsrc1 << 16) | tstm), "r"((uint32_t)dk0), "r"((uint32_t)dv0) : "memory");
    asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n"
                 :: "r"(wtab), "r"((uint32_t)dq0), "r"((uint32_t)dq1), "r"(smem_u32(&full_bar[0])), "r"(smem_u32(&empty_bar[0])) : "memory");
  }
  int cs_ = par, cp_ = 0;  // RINGC: kt % STAGES, (kt / STAGES) & 1
  const int crow = wtid & 63, cc0 = wtid >> 6, cc1 = cc0 + 2, csw = crow & 7;
  const uint32_t cvt_src = crow * 128 + (((4 * hh + cc0) ^ csw) << 4);
  const uint32_t cvt_s1 = (uint32_t)(crow * 128 + (((4 * hh + cc1) ^ csw) << 4)) - cvt_src;
  const uint32_t cvt_d00 = crow * 128 + (((2 * cc0) ^ csw) << 4), cvt_d01 = crow * 128 + (((2 * cc0 + 1) ^ csw) << 4);
  const uint32_t cvt_d10 = crow * 128 + (((2 * cc1) ^ csw) << 4), cvt_d11 = crow * 128 + (((2 * cc1 + 1) ^ csw) << 4);

#ifdef INSTR
  unsigned long long acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  TSTAMP(tstart)
#endif
  for (int kt = par; kt < ntiles_c; kt += 2) {
    if (kt >= seg_tend) {
      wg_wait<0>();
      reg_fence(O);
      if constexpr (SCH) reg_fence4(O + 32);
      while (kt >= seg_tend) {
        finalize(cseg);
        cseg++;
        reset(cseg);
        load_seg(cseg);
      }
    }
    const int p0 = seg_p0;
    const int kfirst = seg_k0 + 64 * kt;
    const bool need_mask = kfirst + 63 > seg_lim || kfirst < seg_wlo;
    constexpr bool VT = F8 && VTAB;
    uint32_t vt0 = 0, vt1 = 0, vt2 = 0, vt3 = 0, wq0 = 0, wq1 = 0, wfb = 0, web = 0;
    if constexpr (VT && WSU && VTREG) {
      vt0 = vr0; vt1 = vr1; vt2 = (uint32_t)dk0; vt3 = (uint32_t)dv0;
      wq0 = (uint32_t)dq0; wq1 = (uint32_t)dq1; wfb = smem_u32(&full_bar[0]); web = smem_u32(&empty_bar[0]);
    } else if constexpr (VT) {
      asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n" : "=r"(vt0), "=r"(vt1), "=r"(vt2), "=r"(vt3) : "r"(vtab) : "memory");
      asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n" : "=r"(wq0), "=r"(wq1), "=r"(wfb), "=r"(web) : "r"(wtab) : "memory");
    }
    const int ks_ = RINGC ? cs_ : kt % STAGES;
    const uint64_t dk = VT ? (0x4000004000000000ull | (vt2 + (uint32_t)(ks_ * (STAGE_BYTES >> 4))))
                           : dk0 + (uint32_t)((kt % STAGES) * (STAGE_BYTES >> 4));
    const uint64_t dv = WSPC ? gdesc(v16base) + (uint32_t)(((kt % NV) * 16384 + hh * 8192) >> 4)
                      : VT ? (0x8000002000000000ull | (vt3 + (uint32_t)(((kt >> 1) & 1) * 512)))
                           : dv0 + (uint32_t)(((kt >> 1) & 1) * 512);

    TSTAMP(c0)
    if constexpr (VT) mbar_wait_a(wfb + 8 * ks_, RINGC ? cp_ : (kt / STAGES) & 1);
    else mbar_wait(&full_bar[kt % STAGES], (kt / STAGES) & 1);
    TSTAMP(c1)
    ACC(0, c0, c1)
    fence_async();
    // QK^T (FP8 wgmma)
    if constexpr (SCH) reg_fence16u(Sh);
    else reg_fence(S);
    wg_fence();
    if constexpr (SCH) {
      wgmma_qk16(Sh, 0x4000004000000000ull | wq0, dk, 0);
      wgmma_qk16(Sh, 0x4000004000000000ull | wq1, dk + 2, 1);
    } else if constexpr (VT) {
      wgmma_qk(S, 0x4000004000000000ull | wq0, dk, 0);
      wgmma_qk(S, 0x4000004000000000ull | wq1, dk + 2, 1);
    } else {
      wgmma_qk(S, dq0, dk, 0);
      wgmma_qk(S, dq1, dk + 2, 1);
    }
    wg_commit();
    // this head's V (FP8) -> f16 MN-major swizzled tile, overlapping the QK; F8: -> V^T, E4M3 [64 dims][64 keys in
    // MMA order] (key 16 q + 8 (i >> 1) + 2 t + (i & 1) of a k32 slab at k 16 q + 4 t + i, P's accumulator order)
    if (F8 && !(D1 && ABLD1)) {
      const uint32_t vst = sbase + ks_ * STAGE_BYTES + 8192;
      const uint32_t xs0 = VT ? vt0 >> 16 : tsrc0, xs1 = VT ? vt1 >> 16 : tsrc1, xstm = VT ? vt1 & 0xffffu : tstm;
      const uint32_t xsel0 = VT ? vt0 & 0xffffu : tsel0, xsel1 = xsel0 ^ 0x1111u;
#pragma unroll
      for (int i = 0; i < 2; i++) {
        uint32_t r0, r1, r2, r3;
        ldsm_x4_t(vst + (i ? xs1 : xs0), r0, r1, r2, r3);
        const uint32_t d = v16w + ((kt >> 1) & 1) * 8192 + xstm + i * 2048;
        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                     :: "r"(d), "r"(__byte_perm(r0, r1, xsel0)), "r"(__byte_perm(r0, r1, xsel1)),
                        "r"(__byte_perm(r2, r3, xsel0)), "r"(__byte_perm(r2, r3, xsel1)) : "memory");
      }
    } else if (!WSPC) {
      const uint32_t vsrc = sbase + (kt % STAGES) * STAGE_BYTES + 8192 + cvt_src;
      const uint32_t vdst = v16w + ((kt >> 1) & 1) * 8192;
#pragma unroll
      for (int i = 0; i < 2; i++) {
        uint32_t x0, x1, x2, x3;
        asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3) : "r"(vsrc + (i ? cvt_s1 : 0)));
        uint32_t y[8];
        e4m3x4_to_f16x4(x0, y[0], y[1]);
        e4m3x4_to_f16x4(x1, y[2], y[3]);
        e4m3x4_to_f16x4(x2, y[4], y[5]);
        e4m3x4_to_f16x4(x3, y[6], y[7]);
        const uint32_t d0 = vdst + (i ? cvt_d10 : cvt_d00), d1 = vdst + (i ? cvt_d11 : cvt_d01);
        asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(d0), "r"(y[0]), "r"(y[1]), "r"(y[2]), "r"(y[3]) : "memory");
        asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(d1), "r"(y[4]), "r"(y[5]), "r"(y[6]), "r"(y[7]) : "memory");
      }
    }
    TSTAMP(c2)
    ACC(1, c1, c2)
    wg_wait<0>();
    if constexpr (SCH) {
      reg_fence16u(Sh);
      reg_fence4(O + 32);
    } else {
      reg_fence(S);
    }
    reg_fence(O);
    TSTAMP(c3)
    ACC(2, c2, c3)
    if constexpr (VT) asm volatile("mbarrier.arrive.shared.b64 _, [%0];\n" :: "r"(web + 8 * ks_) : "memory");
    else mbar_arrive(&empty_bar[kt % STAGES]);  // done with the stage's K and V
    if (WSPC && kt >= 2) mbar_arrive(&v16e_bar[(kt - 2) % NV]);  // PV of this pair's previous tile is done

    const bool padw = D1 && w != 0;
    if (need_mask && !padw) {
#pragma unroll
      for (int hr = 0; hr < (D1 ? 1 : 2); hr++) {
        const int r = r0 + 8 * hr;
        const int pj = p0 + min(r >> 3, L - 1);
#pragma unroll
        for (int j = 0; j < 8; j++)
#pragma unroll
          for (int e = 0; e < 2; e++) {
            const int col = 8 * j + 2 * t4 + e;
            const int kp = kfirst + col;
            const bool ok = kp < seg_kend && kp <= pj && (window <= 0 || kp > pj - window);
            if constexpr (SCH) {
              if (!ok) Sh[2 * j + hr] = (Sh[2 * j + hr] & (e ? 0x0000ffffu : 0xffff0000u)) | (e ? 0xfc000000u : 0x0000fc00u);
            } else {
              if (!ok) S[4 * j + 2 * hr + e] = -INFINITY;
            }
          }
      }
    }
    // Lazy-max online softmax, as in attn_wg_kernel.
    uint32_t pa[4][4];
    float rs[2];
    auto exp_tile = [&]() {
#pragma unroll
      for (int hr = 0; hr < 2; hr++) {
        if (D1 && hr == 1) {
#pragma unroll
          for (int i = 0; i < 4; i++) pa[i][1] = pa[i][3] = 0u;
          rs[1] = 0.f;
          continue;
        }
        const float base = m_r[hr] == -INFINITY ? 0.f : m_r[hr];
        uint32_t p[8], q8[8];
        float f[8];
#pragma unroll
        for (int j = 0; j < 8; j++) {
          const float e0 = ex2(fmaf(S[4 * j + 2 * hr], sl2, -base)), e1 = ex2(fmaf(S[4 * j + 2 * hr + 1], sl2, -base));
          if (F8) {
            q8[j] = e4m3x2_of_f32(e0, e1);
            f[j] = e0 + e1;
          } else {
            p[j] = pack_f16_rn(e0, e1);
            f[j] = e0 + e1;
          }
          if (!F8) pa[j >> 1][(j & 1) * 2 + hr] = p[j];
        }
        if (F8) {
          // slab s2: keys (2t, 2t+1, 8+2t, 9+2t) + 32 s2 at k 4t..4t+3, those + 16 at k 16 + 4t..
#pragma unroll
          for (int s2 = 0; s2 < 2; s2++) {
            pa[s2][hr] = q8[4 * s2] | (q8[4 * s2 + 1] << 16);
            pa[s2][2 + hr] = q8[4 * s2 + 2] | (q8[4 * s2 + 3] << 16);
          }
          // the row sum in FP32 (the PV needs no f16 packs)
          rs[hr] = ((f[0] + f[1]) + (f[2] + f[3])) + ((f[4] + f[5]) + (f[6] + f[7]));
          continue;
        }
        // the row sum in FP32, from the FP32 exponentials
        rs[hr] = ((f[0] + f[1]) + (f[2] + f[3])) + ((f[4] + f[5]) + (f[6] + f[7]));
      }
    };
    bool bad = true;
    if constexpr (SCH) {
      // P's E4M3 codes: y = sat(S sl2 / 16 + c0) in [0, 1], then 1024 + 128 y in f16 holds round(128 y) in its low
      // byte; PRMT packs four (slab s2: as the F8 path). A code of 127 (NaN) or 128 sends the tile to the redo.
      const uint32_t c1 = (uint32_t)__half_as_ushort(__float2half_rn(sl2 * 0.0625f)) * 0x10001u;
      auto sch_tile = [&]() -> uint32_t {
        uint32_t ov = 0u;
        if (D1) {
#pragma unroll
          for (int i = 0; i < 2; i++) pa[i][1] = pa[i][3] = 0u;
        }
#pragma unroll
        for (int hr = 0; hr < (D1 ? 1 : 2); hr++) {
          uint32_t z[8];
#pragma unroll
          for (int j = 0; j < 8; j++) z[j] = hfma2_u(hfma2_sat_u(Sh[2 * j + hr], c1, c0r[hr]), 0x58005800u, 0x64006400u);
#pragma unroll
          for (int s2 = 0; s2 < 2; s2++) {
            pa[s2][hr] = __byte_perm(z[4 * s2], z[4 * s2 + 1], 0x6420);
            pa[s2][2 + hr] = __byte_perm(z[4 * s2 + 2], z[4 * s2 + 3], 0x6420);
            ov |= (pa[s2][hr] + 0x01010101u) & 0x80808080u;
            ov |= (pa[s2][2 + hr] + 0x01010101u) & 0x80808080u;
          }
        }
        return ov;
      };
      if (padw) {
#pragma unroll
        for (int i = 0; i < 2; i++) pa[i][0] = pa[i][1] = pa[i][2] = pa[i][3] = 0u;
        bad = false;
      } else if (!WSSKIP || m_r[0] != -INFINITY) bad = sch_tile() != 0u || m_r[0] == -INFINITY || (!D1 && m_r[1] == -INFINITY);
      if (__any_sync(0xffffffffu, bad)) {
#pragma unroll
        for (int hr = 0; hr < (D1 ? 1 : 2); hr++) {
          uint32_t a[4];
#pragma unroll
          for (int j = 0; j < 4; j++) a[j] = hmax2_u(Sh[4 * j + hr], Sh[4 * j + 2 + hr]);
          a[0] = hmax2_u(hmax2_u(a[0], a[1]), hmax2_u(a[2], a[3]));
          const __half2 h2 = *reinterpret_cast<const __half2*>(&a[0]);
          float mx = fmaxf(__low2float(h2), __high2float(h2));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
          const float mnew = fmaxf(m_r[hr], mx * sl2 - (float)SCHH);
          float meff = -INFINITY;
          uint32_t c0 = 0u;
          if (mnew != -INFINITY) {
            const __half ch = __float2half_rn((56.f - 8.f * mnew) * 0.0078125f);
            meff = (56.f - 128.f * __half2float(ch)) * 0.125f;  // the m this c0 encodes (c0 -> m -> c0 is exact)
            c0 = (uint32_t)__half_as_ushort(ch) * 0x10001u;
          }
          const float corr = ex2(m_r[hr] - (meff == -INFINITY ? 0.f : meff));
          m_r[hr] = meff;
          c0r[hr] = c0;
#pragma unroll
          for (int j = 0; j < 9; j++) {
            O[4 * j + 2 * hr] *= corr;
            O[4 * j + 2 * hr + 1] *= corr;
          }
        }
        sch_tile();
      }
    } else {
      if (padw) {
  #pragma unroll
        for (int i = 0; i < 4; i++) pa[i][0] = pa[i][1] = pa[i][2] = pa[i][3] = 0u;
        rs[0] = rs[1] = 0.f;
        bad = false;
      } else if (!WSSKIP || m_r[0] != -INFINITY) {
        exp_tile();
        bad = !(rs[0] <= LZT) || (!D1 && !(rs[1] <= LZT)) || m_r[0] == -INFINITY || (!D1 && m_r[1] == -INFINITY);
      }
  #ifdef INSTR
      if (__any_sync(0xffffffffu, bad)) acc[6]++;
  #endif
      if (__any_sync(0xffffffffu, bad)) {
  #pragma unroll
        for (int hr = 0; hr < (D1 ? 1 : 2); hr++) {
          float a[8];
  #pragma unroll
          for (int j = 0; j < 8; j++) a[j] = fmaxf(S[4 * j + 2 * hr], S[4 * j + 2 * hr + 1]);
          a[0] = fmaxf(a[0], a[1]); a[2] = fmaxf(a[2], a[3]); a[4] = fmaxf(a[4], a[5]); a[6] = fmaxf(a[6], a[7]);
          a[0] = fmaxf(a[0], a[2]); a[4] = fmaxf(a[4], a[6]);
          float mx = fmaxf(a[0], a[4]);
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
          const float mnew = fmaxf(m_r[hr], mx * sl2 + LZH);
          const float corr = ex2(m_r[hr] - (mnew == -INFINITY ? 0.f : mnew));
          m_r[hr] = mnew;
          l_r[hr] *= corr;
  #pragma unroll
          for (int j = 0; j < 8; j++) {
            O[4 * j + 2 * hr] *= corr;
            O[4 * j + 2 * hr + 1] *= corr;
          }
        }
        exp_tile();
      }
      l_r[0] += rs[0];
      l_r[1] += rs[1];
    }
    TSTAMP(c4)
    ACC(3, c3, c4)
    if (WSPC) {
      mbar_wait(&v16r_bar[kt % NV], (kt / NV) & 1);
    } else {
      fence_async();
      bar_named(1 + ci, 128);
    }
    TSTAMP(c5)
    ACC(4, c4, c5)
    reg_fence(O);
    if constexpr (SCH) reg_fence4(O + 32);
    wg_fence();
    if constexpr (D1 && ABLD1 == 1) {
    } else if constexpr (SCH) {
      wgmma_pv8x(O, pa[0], dv);
      wgmma_pv8x(O, pa[1], dv + 2);
    } else if (F8) {
      wgmma_pv8(O, pa[0], dv);
      wgmma_pv8(O, pa[1], dv + 2);
    } else {
#pragma unroll
      for (int kk = 0; kk < 4; kk++) wgmma_pv(O, pa[kk], dv + kk * 128);
    }
    wg_commit();
#ifdef INSTR
    TSTAMP(c6)
    ACC(5, c5, c6)
    acc[7]++;
#endif
    cs_ += 2;
    if (cs_ >= STAGES) { cs_ -= STAGES; cp_ ^= 1; }
  }
  wg_wait<0>();
  reg_fence(O);
  if constexpr (SCH) reg_fence4(O + 32);
#ifdef INSTR
  { TSTAMP(tend) acc[6] |= (unsigned long long)(tend - tstart) << 20; }
  if (lane == 0) for (int i = 0; i < 8; i++) g_dbg[((size_t)(blockIdx.x) * 20 + warp) * 8 + i] = acc[i];
#endif
  pdl_launch();
  while (cseg < nseg) {
    finalize(cseg);
    cseg++;
    reset(cseg);
  }
}

template <int STAGES>
static size_t attn_ws_smem() { return 1024 + STAGES * 16384 + 65536 + 16384 + 16 * 64 * 4 + 4096; }

template <int STAGES, int LAG>
static int attn_ws_wave() {
  static int wave = 0;
  if (!wave) {
    size_t smem = attn_ws_smem<STAGES>();
    auto kern = attn_ws_kernel<STAGES, LAG>;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    cudaFuncSetAttribute(attn_ws_kernel<STAGES, WSLAG_FEW>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    cudaFuncSetAttribute(attn_ws_kernel<STAGES, LAG, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    cudaFuncSetAttribute(attn_ws_kernel<STAGES, WSLAG_FEW, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    cudaFuncSetAttribute(attn_ws_kernel<STAGES, LAG, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    cudaFuncSetAttribute(attn_ws_kernel<STAGES, WSLAG_FEW, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    cudaFuncSetAttribute(attn_ws_kernel<STAGES, LAG, true, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    cudaFuncSetAttribute(attn_ws_kernel<STAGES, WSLAG_FEW, true, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    cudaFuncSetAttribute(attn_ws_kernel<STAGES, LAG, false, false, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    cudaFuncSetAttribute(attn_ws_kernel<STAGES, WSLAG_FEW, false, false, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    int occ = 0, dev = 0, sms = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kern, 640, smem);
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    wave = max(1, occ) * sms;
  }
  return wave;
}

// ---------------------------------------------------------------------------------------------
// 2c. sliding-window verify blocks: cluster helpers
DEVI void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
DEVI int cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r));
  return (int)r;
}
// RMSNorm (and interleaved RoPE with the token's cos/sin) of one 64-wide head, lane holding 2 values.
DEVI float2 norm_rope(uint32_t xb, float theta, float2 csn) {
  __nv_bfloat162 x2 = *reinterpret_cast<__nv_bfloat162*>(&xb);
  float x0 = __bfloat162float(x2.x), x1 = __bfloat162float(x2.y);
  const float r = rsqrtf(warp_sum(x0 * x0 + x1 * x1) / 64.f + 1e-5f);
  x0 *= r;
  x1 *= r;
  if (theta > 0.f) {
    const float y0 = x0 * csn.x - x1 * csn.y, y1 = x0 * csn.y + x1 * csn.x;
    x0 = y0;
    x1 = y1;
  }
  return make_float2(x0, x1);
}

// ---------------------------------------------------------------------------------------------
// 2d. sliding-window blocks of 2-8 tokens, the whole step in one kernel: a cluster of CL 128-thread CTAs
// per (request, KV head), one warpgroup and ~48 KB of shared memory per CTA, so up to four fit on an SM.
// Each CTA normalizes and ropes the block's queries itself and runs attn_wg_kernel's core over its share
// of the window's 64-key tiles (counted back from the newest key); the CTA holding the newest tile also
// writes the new K/V rows into the cache and patches them into that tile in shared memory, so its gather
// never waits for the cache write. The partials merge through distributed shared memory, each rank
// finishing its share of the 64 rows with RMSNorm x sigmoid(gate). K and Q tiles are 64-byte rows with
// the 64-byte swizzle.
DEVI uint64_t gdesc64(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)32 << 32) | ((uint64_t)2 << 62);
}
DEVI uint32_t swz64(int row, int c) { return row * 64 + ((c ^ ((row >> 1) & 3)) << 4); }
// non-volatile forms for the merge, which follows a cluster barrier: all of a thread's remote loads can
// then be in flight together
DEVI uint32_t mapa_nv(uint32_t a, int rank) {
  uint32_t r;
  asm("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
DEVI uint32_t cluster_sync_tok() {  // cluster barrier; returns 0, which addresses add to stay after it
  uint32_t t;
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\nmov.u32 %0, 0;\n"
               : "=r"(t) :: "memory");
  return t;
}
DEVI float2 ld_cluster_nv(uint32_t a) {
  float2 v;
  asm("ld.shared::cluster.v2.f32 {%0, %1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "r"(a));
  return v;
}

// 8 FP32 values -> 8 BF16 at a shared address (the qkv accumulator rounded as SGLang's BF16 qkv)
DEVI void st_bf16x8(uint32_t dst, const float* src) {
  const float4 a = __ldg(reinterpret_cast<const float4*>(src));
  const float4 b = __ldg(reinterpret_cast<const float4*>(src + 4));
  __nv_bfloat162 h0 = __floats2bfloat162_rn(a.x, a.y), h1 = __floats2bfloat162_rn(a.z, a.w);
  __nv_bfloat162 h2 = __floats2bfloat162_rn(b.x, b.y), h3 = __floats2bfloat162_rn(b.z, b.w);
  asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(dst), "r"(*reinterpret_cast<uint32_t*>(&h0)),
               "r"(*reinterpret_cast<uint32_t*>(&h1)), "r"(*reinterpret_cast<uint32_t*>(&h2)),
               "r"(*reinterpret_cast<uint32_t*>(&h3)) : "memory");
}

// VB: f16 V buffers (1 waits for the previous PV before converting, and saves 6 KB of shared memory)
// WS2 (attention-decode 20bcf4c25aa3): a 256-thread CTA; warps 0-3 gather one key per thread (all of the rank's
// tiles at once, which needs n <= min(2, STAGES)) and then run the tile loop and merge, while warps 4-7 load the
// block's raw query rows (and, on rank 0, the new rows); then all 8 warps prep every query row locally, so there
// is no cluster query exchange, and warps 4-7 exit.
template <int CL, int STAGES, bool PUSH, int VB = 2, bool WS2 = false>
__global__ void __launch_bounds__(WS2 ? 256 : 128, WS2 ? 2 : 4) attn_sl1_kernel(
    const float* __restrict__ qkv, const int64_t* __restrict__ positions,
    const int64_t* __restrict__ cache_loc, uint8_t* __restrict__ k_cache, uint8_t* __restrict__ v_cache,
    const int* __restrict__ page_table, const int* __restrict__ cache_seqlens, const float* __restrict__ k_scale,
    const float* __restrict__ v_scale, __nv_bfloat16* __restrict__ out, int L, int Hq, int Hkv, int ps, int maxp,
    int window, float theta, float scale_log2_base, int W) {
  constexpr int STAGE_BYTES = 8192;  // K [64 keys][64 B] then V [64 keys][64 B]
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);  // stays a shared-memory pointer (LDS/STS)
  const uint32_t sbase = smem_u32(smem);
  const uint32_t qs = sbase + STAGES * STAGE_BYTES;  // [64 rows][64 B] FP8 queries
  const uint32_t v16base = qs + 4096;                // [2 bufs][64 keys][128 B] f16 V; first the raw q/k/v rows
  constexpr int VREG = VB == 2 ? 16384 : 10240;  // (at least the raw q rows and the writer's rows)
  float2* s_csn = reinterpret_cast<float2*>(smem + STAGES * STAGE_BYTES + 4096 + VREG);  // [8 tokens][32]
  // the block's new rows as an 8-key K tile (FP8, 64 B swizzle) and a 16-key f16 V tile (128 B swizzle)
  const uint32_t mk = smem_u32(s_csn) + 2048, mv = mk + 1024;
  __shared__ __align__(8) uint64_t full_bar[STAGES], empty_bar[STAGES];
#if SAM
  __shared__ __align__(8) uint64_t merge_bar;  // the partials of this rank's rows, as st.async bytes
#endif
#if SAM3
  __shared__ __align__(8) uint64_t q_bar;  // every rank's FP8 query rows, as st.async bytes
#endif
  // DW: the block's new K/V rows are prepared by ranks 1 .. CL - 1 (token j by rank 1 + j % (CL - 1)), which
  // write them to the cache and push them into rank 0's mk / mv (attention-decode afd09509a873, any CL)
  constexpr bool DW = DWRITER && !WS2 && CL >= 2 && SAM && SAM3 && QDIST && PUSH;
  // SLOC: own rows' partials written locally (the owner then expects CL - 1 ranks' bytes, plus a named barrier)
  constexpr bool SLOC = SELFL && MF32V && SAM;
  constexpr bool TWG = WS2 && SL1TWG && !W2J;  // (WS2's gather covers n <= 2 tiles)
  __shared__ __align__(8) uint64_t w_bar;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rank = cluster_rank();
#if QDIST
#if SAM
  if (threadIdx.x == 0) {
    mbar_init(&merge_bar, 1);
#if SAM3
    mbar_init(&q_bar, 1);
    if (DW) mbar_init(&w_bar, 1);
#endif
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
#endif
  // every CTA of the cluster must have started before others write its shared memory
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
#endif
  const int b = blockIdx.x / CL, kh = blockIdx.y;
  const int R = 8 * L;
  // The request's length comes first: the page-table reads and the K/V gathers hang on it, and the
  // query prep (positions, RoPE angles, raw rows) runs while they are in flight.
  const int cs = cache_seqlens[b];
  // scalars, positions, cache rows and this rank's output gates are fetched up front
  const float ksc = k_scale[0], vsc = v_scale[0];
  const float pos0 = theta > 0.f && warp < L ? (float)positions[b * L + warp] : 0.f;
  const float pos1 = theta > 0.f && warp + 4 < L ? (float)positions[b * L + warp + 4] : 0.f;
  const int64_t loc_l = lane < L ? cache_loc[b * L + lane] : 0;
  constexpr int RPC = (64 + CL - 1) / CL, RPW = (RPC + 3) / 4;
  // the o-projection streams its weights while this attends; with few clusters (latency-bound) only once this
  // CTA's own first loads have landed (its weight flood would queue ahead of them)
  const bool late_trig = (int)(gridDim.x / CL) * (int)gridDim.y <= 8;
  if (SL1_TRIG && !late_trig) pdl_launch();
  // DW pays only on small grids (rank 0's extra work is what ends the cluster); with many clusters it costs more
  const bool dwr = DW && (int)(gridDim.x / CL) * (int)gridDim.y <= DW_MAX_CLUSTERS;
  float2 gate[RPW];  // qkv: the FP32 accumulator (row stride W); read once the K/V gathers are in flight
#if QDIST
  // Each rank preps only its own merge rows' queries (RPC of them, 8 threads per row) and writes the FP8
  // rows into every rank's query tile.
  const int qr0 = rank * RPC;
  const int nq = max(0, min(RPC, R - qr0));
#else
  // raw q rows of this KV head's 8 query heads (L tokens x 8 heads x 128 B)
#endif
  if (tid == 0) {
    for (int s = 0; s < STAGES; s++) {
      mbar_init(&full_bar[s], WS2 ? 64 : 128);
      mbar_init(&empty_bar[s], 128);
    }
  }
  const int p0 = cs - L;
  const int st = max(0, p0 - window + 1);
  // The tiles hold the cached keys [st, p0), counted back from p0; the block's own L keys are rank 0's
  // extra 8-key step, straight from shared memory (so a 2048-key window of an 8-token block is 32 tiles).
  const int ntile = (p0 - st + 63) >> 6;
  const int i0 = rank * ntile / CL, i1 = (rank + 1) * ntile / CL;
  const int n = i1 - i0;
  const int kbase = p0 - 64 * i1;  // local tile k holds keys kbase + 64 k ..
  const bool writer = rank == 0;   // writes the new rows to the cache and attends to them
  const bool wload = dwr ? false : writer;  // loads and writes the new rows itself

  const int chunk = tid & 3, rbase = tid >> 2;
  const int rowstride = Hkv * 64;
  const uint8_t* kc_col = k_cache + kh * 64 + chunk * 16;
  const uint8_t* vc_col = v_cache + kh * 64 + chunk * 16;
  const int* ptr = page_table + (int64_t)b * maxp;
  const uint32_t dsto0 = sbase + swz64(rbase, chunk), dsto1 = sbase + swz64(rbase + 32, chunk);
  // Keys before the window are clamped to its first (valid) row and masked later.
  auto pt_load = [&](int k, int& e0, int& e1) {
    const int kp0 = max(kbase + 64 * k + rbase, st), kp1 = max(kbase + 64 * k + rbase + 32, st);
    if (ps == 1) {
      e0 = __ldg(ptr + kp0);
      e1 = __ldg(ptr + kp1);
    } else {
      e0 = __ldg(ptr + kp0 / ps) * ps + kp0 % ps;
      e1 = __ldg(ptr + kp1 / ps) * ps + kp1 % ps;
    }
  };
  auto issue_kv = [&](int k, int e0, int e1) {
    const uint32_t so = (k % STAGES) * STAGE_BYTES;
    const size_t o0 = (size_t)e0 * (uint32_t)rowstride, o1 = (size_t)e1 * (uint32_t)rowstride;
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(dsto0 + so), "l"(kc_col + o0) : "memory");
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(dsto0 + so + 4096), "l"(vc_col + o0) : "memory");
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(dsto1 + so), "l"(kc_col + o1) : "memory");
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(dsto1 + so + 4096), "l"(vc_col + o1) : "memory");
    mbar_cp_arrive(&full_bar[k % STAGES]);
  };
  int pe0 = 0, pe1 = 0;  // page-table entries of the next refill, tile STAGES on
  if constexpr (WS2) {
    if (tid < 128) {
#if WSG
      // WSG (attention-decode 98774839): warps 2k, 2k + 1 take tile k's rows 32 (w & 1) ..: lane r loads the
      // page-table entry of row r and shuffles it; four lanes per 64-B row (8 rows per warp instruction), K
      // then V; one arrival per thread on the tile's full barrier (64 arrivals)
      const int k = warp >> 1, rb = 32 * (warp & 1);
      int eo = 0;
      if (k < n) {
        const int kp = max(kbase + 64 * k + rb + lane, st);
        eo = ps == 1 ? __ldg(ptr + kp) : __ldg(ptr + kp / ps) * ps + kp % ps;
      }
      const int c = lane & 3;
      int ej[4];
#pragma unroll
      for (int j = 0; j < 4; j++) ej[j] = __shfl_sync(0xffffffffu, eo, (lane >> 2) + 8 * j);
      bar_named(6, 128);  // the barriers are initialized
      if (k < n) {
        const uint32_t so = sbase + (k % STAGES) * STAGE_BYTES;
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const int r = rb + (lane >> 2) + 8 * j;
          const size_t o = (size_t)ej[j] * (uint32_t)rowstride + kh * 64 + 16 * c;
          asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(so + swz64(r, c)), "l"(k_cache + o) : "memory");
          asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(so + 4096 + swz64(r, c)), "l"(v_cache + o) : "memory");
        }
        mbar_cp_arrive(&full_bar[k % STAGES]);
      }
#else
      // key tid of the rank's 128: tile tid / 64, row tid % 64; one page-table load, then its whole 64-B K
      // and V rows (4 + 4 cp.async), arriving on the tile's full barrier (64 arrivals)
      const int k = tid >> 6, row = tid & 63;
      int e = 0;
      if (k < n) {
        const int kp = max(kbase + 64 * k + row, st);
        e = ps == 1 ? __ldg(ptr + kp) : __ldg(ptr + kp / ps) * ps + kp % ps;
      }
      bar_named(6, 128);  // the barriers are initialized
      if (k < n) {
        const uint32_t so = sbase + (k % STAGES) * STAGE_BYTES;
        const size_t o = (size_t)e * (uint32_t)rowstride + kh * 64;
#pragma unroll
        for (int c = 0; c < 4; c++) {
          asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(so + swz64(row, c)), "l"(k_cache + o + 16 * c) : "memory");
          asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(so + 4096 + swz64(row, c)), "l"(v_cache + o + 16 * c) : "memory");
        }
        mbar_cp_arrive(&full_bar[k % STAGES]);
      }
#endif
      if (theta > 0.f) {
        // tokens warp, warp + 4: the RoPE angles while the gathers fly
        const float inv = rope_inv(theta, lane);
        float sn, cn;
        if (warp < L) {
          rope_sc(pos0 * inv, &sn, &cn);
          s_csn[warp * 32 + lane] = make_float2(cn, sn);
        }
        if (warp + 4 < L) {
          rope_sc(pos1 * inv, &sn, &cn);
          s_csn[(warp + 4) * 32 + lane] = make_float2(cn, sn);
        }
      }
      if (R < 64)
        for (int i = tid; i < 256; i += 128)
          if ((i >> 2) >= R) asm volatile("st.shared.v4.b32 [%0], {%1, %1, %1, %1};\n" :: "r"(qs + 16 * i), "r"(0) : "memory");
      if (writer)  // keys and values past the block's L stay zero
        for (int i = tid; i < 3072 / 16; i += 128)
          asm volatile("st.shared.v4.b32 [%0], {%1, %1, %1, %1};\n" :: "r"(mk + 16 * i), "r"(0) : "memory");
      pdl_wait();
#pragma unroll
      for (int i = 0; i < RPW; i++) {
        const int rr = warp + 4 * i, r = rank * RPC + rr;
        gate[i] = make_float2(0.f, 0.f);
        if (rr < RPC && r < R)
          gate[i] = __ldg(reinterpret_cast<const float2*>(qkv + (int64_t)(b * L + (r >> 3)) * W + (Hq + 2 * Hkv) * 64 +
                                                          (kh * 8 + (r & 7)) * 64 + 2 * lane));
      }
    } else {
      // The qkv accumulator comes from the GEMV just before (PDL)
      const int pt_ = tid - 128;
      pdl_wait();
      for (int i = pt_; i < L * 64; i += 128)
        st_bf16x8(v16base + 16 * i, qkv + (int64_t)(b * L + (i >> 6)) * W + kh * 512 + (i & 63) * 8);
      if (writer)
        for (int i = pt_; i < L * 16; i += 128) {
          const int64_t t = b * L + (i >> 4);
          const int c = i & 15;
          st_bf16x8(v16base + 8192 + 16 * i, qkv + t * W + (c < 8 ? (Hq + kh) * 64 + c * 8 : (Hq + Hkv + kh) * 64 + (c - 8) * 8));
        }
    }
    bar_named(7, 256);  // the raw rows and the angles are in; every warp preps
    if (SL1_TRIG && late_trig) pdl_launch();
    {
      // two rows per thread (row = tid / 8 + 32 pass), loads issued together
      const int sub = tid & 7;
      uint32_t x[2][4];
#pragma unroll
      for (int ps4 = 0; ps4 < 2; ps4++) {
        const int row = (tid >> 3) + 32 * ps4;
        if (row < R)
          asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                       : "=r"(x[ps4][0]), "=r"(x[ps4][1]), "=r"(x[ps4][2]), "=r"(x[ps4][3]) : "r"(v16base + row * 128 + 16 * sub));
      }
      float y[2][8], rn[2];
#pragma unroll
      for (int ps4 = 0; ps4 < 2; ps4++) {
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 4; i++) {
          __nv_bfloat162 x2 = *reinterpret_cast<__nv_bfloat162*>(&x[ps4][i]);
          y[ps4][2 * i] = __bfloat162float(x2.x);
          y[ps4][2 * i + 1] = __bfloat162float(x2.y);
          ss += y[ps4][2 * i] * y[ps4][2 * i] + y[ps4][2 * i + 1] * y[ps4][2 * i + 1];
        }
        rn[ps4] = ss;
      }
#pragma unroll
      for (int o = 1; o < 8; o <<= 1)
#pragma unroll
        for (int ps4 = 0; ps4 < 2; ps4++) rn[ps4] += __shfl_xor_sync(0xffffffffu, rn[ps4], o);
#pragma unroll
      for (int ps4 = 0; ps4 < 2; ps4++) {
        const int row = (tid >> 3) + 32 * ps4;
        if (row >= R) continue;
        const int j = row >> 3;
        const float r = rsqrtf(rn[ps4] / 64.f + 1e-5f);
        uint32_t pk[2];
#pragma unroll
        for (int i = 0; i < 4; i++) {
          float a = y[ps4][2 * i] * r, c = y[ps4][2 * i + 1] * r;
          if (theta > 0.f) {
            const float2 csn = s_csn[j * 32 + 4 * sub + i];
            const float a2 = a * csn.x - c * csn.y;
            c = a * csn.y + c * csn.x;
            a = a2;
          }
          const uint32_t p = __nv_cvt_float2_to_fp8x2(make_float2(a, c), __NV_SATFINITE, __NV_E4M3);
          if (i & 1) pk[i >> 1] |= p << 16; else pk[i >> 1] = p;
        }
        asm volatile("st.shared.v2.b32 [%0], {%1, %2};\n" :: "r"(qs + swz64(row, sub >> 1) + 8 * (sub & 1)), "r"(pk[0]), "r"(pk[1]) : "memory");
      }
      if (writer && warp < L) {
        // the block's new keys and values (token = warp): into the cache, and into the patch buffer
        // that overwrites their (stale) gathered rows in the newest tile
        const int j = warp;
        const uint32_t kb2 = *reinterpret_cast<const uint32_t*>(smem + (v16base - sbase) + 8192 + j * 256 + 4 * lane);
        const uint32_t vb2 = *reinterpret_cast<const uint32_t*>(smem + (v16base - sbase) + 8192 + j * 256 + 128 + 4 * lane);
        __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(&kb2);
        const float2 kx = make_float2(__bfloat162float(x2.x), __bfloat162float(x2.y));
        const float rk = rsqrtf(warp_sum(kx.x * kx.x + kx.y * kx.y) / 64.f + 1e-5f);
        const int64_t loc = __shfl_sync(0xffffffffu, loc_l, j);
        float2 y = make_float2(kx.x * rk, kx.y * rk);
        if (theta > 0.f) {
          const float2 csn = s_csn[j * 32 + lane];
          y = make_float2(y.x * csn.x - y.y * csn.y, y.x * csn.y + y.y * csn.x);
        }
        const int64_t off = (loc * Hkv + kh) * 64 + 2 * lane;
        const __nv_fp8x2_storage_t pk = __nv_cvt_float2_to_fp8x2(make_float2(y.x / ksc, y.y / ksc), __NV_SATFINITE, __NV_E4M3);
        __nv_bfloat162 v2 = *reinterpret_cast<const __nv_bfloat162*>(&vb2);
        const __nv_fp8x2_storage_t pv = __nv_cvt_float2_to_fp8x2(
            make_float2(__bfloat162float(v2.x) / vsc, __bfloat162float(v2.y) / vsc), __NV_SATFINITE, __NV_E4M3);
        *reinterpret_cast<__nv_fp8x2_storage_t*>(k_cache + off) = pk;
        *reinterpret_cast<__nv_fp8x2_storage_t*>(v_cache + off) = pv;
        asm volatile("st.shared.u16 [%0], %1;\n" :: "r"(mk + swz64(j, lane >> 3) + ((2 * lane) & 15)), "h"((unsigned short)pk) : "memory");
        uint32_t vh;
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(vh) : "h"((unsigned short)pv));
        asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(mv + j * 128 + (((lane >> 2) ^ (j & 7)) << 4) + ((4 * lane) & 15)), "r"(vh) : "memory");
      }
    }
#if QDIST
    asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");  // the start arrive; the merge pushes need it
#endif
    fence_async();
    __syncthreads();
    if (!TWG && tid >= 128) return;  // the prep warps are done (TWG: they take tile 1)
  } else {
  {
    int e[STAGES][2];
#pragma unroll
    for (int s = 0; s < STAGES; s++)
      if (s < n) pt_load(s, e[s][0], e[s][1]);
    if (STAGES < n) pt_load(STAGES, pe0, pe1);
    cp_commit();
    __syncthreads();  // the barriers are initialized
#pragma unroll
    for (int s = 0; s < STAGES; s++)
      if (s < n) issue_kv(s, e[s][0], e[s][1]);
  }
  if (theta > 0.f) {
    const float inv = rope_inv(theta, lane);
    float sn, cn;
#if QDIST
    const int jlo = qr0 >> 3, jhi = nq > 0 ? (qr0 + nq - 1) >> 3 : -1;
    if (warp < L && (wload || (warp >= jlo && warp <= jhi))) {
#else
    if (warp < L) {
#endif
      rope_sc(pos0 * inv, &sn, &cn);
      s_csn[warp * 32 + lane] = make_float2(cn, sn);
    }
#if QDIST
    if (warp + 4 < L && (wload || (warp + 4 >= jlo && warp + 4 <= jhi))) {
#else
    if (warp + 4 < L) {
#endif
      rope_sc(pos1 * inv, &sn, &cn);
      s_csn[(warp + 4) * 32 + lane] = make_float2(cn, sn);
    }
  }
  if (R < 64)
    for (int i = tid; i < 256; i += 128)
      if ((i >> 2) >= R) asm volatile("st.shared.v4.b32 [%0], {%1, %1, %1, %1};\n" :: "r"(qs + 16 * i), "r"(0) : "memory");
  if (writer)  // keys and values past the block's L stay zero
    for (int i = tid; i < 3072 / 16; i += 128) {
      if (dwr && (i < 4 * L || (i >= 64 && i < 64 + 8 * L))) continue;  // pushed by the DW ranks
      asm volatile("st.shared.v4.b32 [%0], {%1, %1, %1, %1};\n" :: "r"(mk + 16 * i), "r"(0) : "memory");
    }

  // The qkv accumulator comes from the GEMV just before (PDL): everything above is independent of it.
  pdl_wait();
#pragma unroll
  for (int i = 0; i < RPW; i++) {
    const int rr = warp + 4 * i, r = rank * RPC + rr;
    gate[i] = make_float2(0.f, 0.f);
    if (rr < RPC && r < R)
      gate[i] = __ldg(reinterpret_cast<const float2*>(qkv + (int64_t)(b * L + (r >> 3)) * W + (Hq + 2 * Hkv) * 64 +
                                                      (kh * 8 + (r & 7)) * 64 + 2 * lane));
  }
#if QDIST
  // this rank's own merge rows' raw q rows
  for (int i = tid; i < nq * 8; i += 128) {
    const int row = qr0 + (i >> 3);
    st_bf16x8(v16base + 16 * i, qkv + (int64_t)(b * L + (row >> 3)) * W + kh * 512 + (row & 7) * 64 + (i & 7) * 8);
  }
#else
  // raw q rows of this KV head's 8 query heads (L tokens x 8 heads x 128 B)
  for (int i = tid; i < L * 64; i += 128)
    st_bf16x8(v16base + 16 * i, qkv + (int64_t)(b * L + (i >> 6)) * W + kh * 512 + (i & 63) * 8);
#endif
  if (wload)
    for (int i = tid; i < L * 16; i += 128) {
      const int64_t t = b * L + (i >> 4);
      const int c = i & 15;
      st_bf16x8(v16base + 8192 + 16 * i, qkv + t * W + (c < 8 ? (Hq + kh) * 64 + c * 8 : (Hq + Hkv + kh) * 64 + (c - 8) * 8));
    }
  // queries (and the writer's new keys and values) -> FP8; 8 threads per 64-wide head row
  cp_wait<0>();
  __syncthreads();
  if (SL1_TRIG && late_trig) pdl_launch();
#if QDIST
  {
    const int sub = tid & 7, lr = tid >> 3;  // RPC <= 16 rows: one pass
    const int row = qr0 + lr;
    uint32_t x[4] = {0u, 0u, 0u, 0u};
    if (lr < nq)
      asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                   : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3]) : "r"(v16base + lr * 128 + 16 * sub));
    float y[8], ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      __nv_bfloat162 x2 = *reinterpret_cast<__nv_bfloat162*>(&x[i]);
      y[2 * i] = __bfloat162float(x2.x);
      y[2 * i + 1] = __bfloat162float(x2.y);
      ss += y[2 * i] * y[2 * i] + y[2 * i + 1] * y[2 * i + 1];
    }
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    uint32_t pk[2] = {0u, 0u};
    if (lr < nq) {
      const int j = row >> 3;
      const float r = rsqrtf(ss / 64.f + 1e-5f);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        float a = y[2 * i] * r, c = y[2 * i + 1] * r;
        if (theta > 0.f) {
          const float2 csn = s_csn[j * 32 + 4 * sub + i];
          const float a2 = a * csn.x - c * csn.y;
          c = a * csn.y + c * csn.x;
          a = a2;
        }
        const uint32_t p = __nv_cvt_float2_to_fp8x2(make_float2(a, c), __NV_SATFINITE, __NV_E4M3);
        if (i & 1) pk[i >> 1] |= p << 16; else pk[i >> 1] = p;
      }
    }
    asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
#if SAM3
    // st.async completes on each rank's q_bar, so no release barrier (a GPU-scope MEMBAR) is needed
    if (lr < nq) {
      const uint32_t a = qs + swz64(row, sub >> 1) + 8 * (sub & 1), qb = smem_u32(&q_bar);
#pragma unroll 1
      for (int c = 0; c < CL; c++)
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];\n"
                     :: "r"(mapa_nv(a, c)), "r"(pk[0]), "r"(pk[1]), "r"(mapa_nv(qb, c)) : "memory");
    }
    if (tid == 0)
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(smem_u32(&q_bar)), "r"(R * 64) : "memory");
    if (dwr) {
      if (writer && tid == 0)
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(smem_u32(&w_bar)), "r"(L * 192) : "memory");
      if (!writer) {
        // this rank's tokens j = rank - 1 + (CL - 1) k, one per warp
#pragma unroll 1
        for (int kk = warp;; kk += 4) {
          const int j = rank - 1 + (CL - 1) * kk;
          if (j >= L) break;
          const float* rowp = qkv + (int64_t)(b * L + j) * W;
          const float2 kf = __ldg(reinterpret_cast<const float2*>(rowp + (Hq + kh) * 64 + 2 * lane));
          const float2 vf = __ldg(reinterpret_cast<const float2*>(rowp + (Hq + Hkv + kh) * 64 + 2 * lane));
          // rounded as SGLang's BF16 qkv
          const __nv_bfloat162 kb = __floats2bfloat162_rn(kf.x, kf.y), vb = __floats2bfloat162_rn(vf.x, vf.y);
          const float2 kx = make_float2(__bfloat162float(kb.x), __bfloat162float(kb.y));
          const float rk = rsqrtf(warp_sum(kx.x * kx.x + kx.y * kx.y) / 64.f + 1e-5f);
          float2 y = make_float2(kx.x * rk, kx.y * rk);
          if (theta > 0.f) {
            const float inv = rope_inv(theta, lane);
            float sn, cn;
            rope_sc((float)positions[b * L + j] * inv, &sn, &cn);
            y = make_float2(y.x * cn - y.y * sn, y.x * sn + y.y * cn);
          }
          const int64_t loc = __shfl_sync(0xffffffffu, loc_l, j);
          const int64_t off = (loc * Hkv + kh) * 64 + 2 * lane;
          const __nv_fp8x2_storage_t pk = __nv_cvt_float2_to_fp8x2(make_float2(y.x / ksc, y.y / ksc), __NV_SATFINITE, __NV_E4M3);
          const __nv_fp8x2_storage_t pv = __nv_cvt_float2_to_fp8x2(
              make_float2(__bfloat162float(vb.x) / vsc, __bfloat162float(vb.y) / vsc), __NV_SATFINITE, __NV_E4M3);
          *reinterpret_cast<__nv_fp8x2_storage_t*>(k_cache + off) = pk;
          *reinterpret_cast<__nv_fp8x2_storage_t*>(v_cache + off) = pv;
          const uint32_t wb = mapa_nv(smem_u32(&w_bar), 0);
          const uint32_t pk2 = (uint32_t)pk | ((uint32_t)__shfl_down_sync(0xffffffffu, (uint32_t)pk, 1) << 16);
          if (!(lane & 1))
            asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];\n"
                         :: "r"(mapa_nv(mk + swz64(j, lane >> 3) + ((2 * lane) & 15), 0)), "r"(pk2), "r"(wb) : "memory");
          uint32_t vh;
          asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(vh) : "h"((unsigned short)pv));
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];\n"
                       :: "r"(mapa_nv(mv + j * 128 + (((lane >> 2) ^ (j & 7)) << 4) + ((4 * lane) & 15), 0)), "r"(vh), "r"(wb) : "memory");
        }
      }
    }
#else
    if (lr < nq) {
      const uint32_t a = qs + swz64(row, sub >> 1) + 8 * (sub & 1);
#pragma unroll 1
      for (int c = 0; c < CL; c++)
        asm volatile("st.shared::cluster.v2.b32 [%0], {%1, %2};\n" :: "r"(mapa_nv(a, c)), "r"(pk[0]), "r"(pk[1]) : "memory");
    }
    asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
#endif
  }
#else
  {
    // up to four rows per thread (row = tid / 8 + 16 pass, warp-uniform against R), loads issued together
    const int sub = tid & 7;
    uint32_t x[4][4];
#pragma unroll
    for (int ps4 = 0; ps4 < 4; ps4++) {
      const int row = (tid >> 3) + 16 * ps4;
      if (row < R)
        asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(x[ps4][0]), "=r"(x[ps4][1]), "=r"(x[ps4][2]), "=r"(x[ps4][3]) : "r"(v16base + row * 128 + 16 * sub));
    }
    float y[4][8], rn[4];
#pragma unroll
    for (int ps4 = 0; ps4 < 4; ps4++) {
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        __nv_bfloat162 x2 = *reinterpret_cast<__nv_bfloat162*>(&x[ps4][i]);
        y[ps4][2 * i] = __bfloat162float(x2.x);
        y[ps4][2 * i + 1] = __bfloat162float(x2.y);
        ss += y[ps4][2 * i] * y[ps4][2 * i] + y[ps4][2 * i + 1] * y[ps4][2 * i + 1];
      }
      rn[ps4] = ss;
    }
#pragma unroll
    for (int o = 1; o < 8; o <<= 1)
#pragma unroll
      for (int ps4 = 0; ps4 < 4; ps4++) rn[ps4] += __shfl_xor_sync(0xffffffffu, rn[ps4], o);
#pragma unroll
    for (int ps4 = 0; ps4 < 4; ps4++) {
      const int row = (tid >> 3) + 16 * ps4;
      if (row >= R) continue;
      const int j = row >> 3;
      const float r = rsqrtf(rn[ps4] / 64.f + 1e-5f);
      uint32_t pk[2];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        float a = y[ps4][2 * i] * r, c = y[ps4][2 * i + 1] * r;
        if (theta > 0.f) {
          const float2 csn = s_csn[j * 32 + 4 * sub + i];
          const float a2 = a * csn.x - c * csn.y;
          c = a * csn.y + c * csn.x;
          a = a2;
        }
        const uint32_t p = __nv_cvt_float2_to_fp8x2(make_float2(a, c), __NV_SATFINITE, __NV_E4M3);
        if (i & 1) pk[i >> 1] |= p << 16; else pk[i >> 1] = p;
      }
      asm volatile("st.shared.v2.b32 [%0], {%1, %2};\n" :: "r"(qs + swz64(row, sub >> 1) + 8 * (sub & 1)), "r"(pk[0]), "r"(pk[1]) : "memory");
    }
  }
#endif
  if (wload) {
    // the block's new keys and values: into the cache, and into the patch buffer that overwrites their
    // (stale) gathered rows in the newest tile
    // tokens warp and warp + 4, their loads and reductions interleaved
    uint32_t kb2x[2], vb2x[2];
    float2 kx[2];
    float ssx[2];
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
      const int j = min(warp + 4 * jj, L - 1);
      asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(kb2x[jj]) : "r"(v16base + 8192 + j * 256 + 4 * lane));
      asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(vb2x[jj]) : "r"(v16base + 8192 + j * 256 + 128 + 4 * lane));
      __nv_bfloat162 x2 = *reinterpret_cast<__nv_bfloat162*>(&kb2x[jj]);
      kx[jj] = make_float2(__bfloat162float(x2.x), __bfloat162float(x2.y));
      ssx[jj] = kx[jj].x * kx[jj].x + kx[jj].y * kx[jj].y;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1)
#pragma unroll
      for (int jj = 0; jj < 2; jj++) ssx[jj] += __shfl_xor_sync(0xffffffffu, ssx[jj], o);
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
      const int j = warp + 4 * jj;
      if (j >= L) continue;
      const int64_t loc = __shfl_sync(0xffffffffu, loc_l, j);
      uint32_t vb2 = vb2x[jj];
      const float rk = rsqrtf(ssx[jj] / 64.f + 1e-5f);
      float2 y = make_float2(kx[jj].x * rk, kx[jj].y * rk);
      if (theta > 0.f) {
        const float2 csn = s_csn[j * 32 + lane];
        y = make_float2(y.x * csn.x - y.y * csn.y, y.x * csn.y + y.y * csn.x);
      }
      const int64_t off = (loc * Hkv + kh) * 64 + 2 * lane;
      const __nv_fp8x2_storage_t pk = __nv_cvt_float2_to_fp8x2(make_float2(y.x / ksc, y.y / ksc), __NV_SATFINITE, __NV_E4M3);
      __nv_bfloat162 v2 = *reinterpret_cast<__nv_bfloat162*>(&vb2);
      const __nv_fp8x2_storage_t pv = __nv_cvt_float2_to_fp8x2(
          make_float2(__bfloat162float(v2.x) / vsc, __bfloat162float(v2.y) / vsc), __NV_SATFINITE, __NV_E4M3);
      *reinterpret_cast<__nv_fp8x2_storage_t*>(k_cache + off) = pk;
      *reinterpret_cast<__nv_fp8x2_storage_t*>(v_cache + off) = pv;
      // key j of the 8-key K tile (dims 2 lane, 2 lane + 1), and its value as f16 in the 16-key V tile
      asm volatile("st.shared.u16 [%0], %1;\n" :: "r"(mk + swz64(j, lane >> 3) + ((2 * lane) & 15)), "h"((unsigned short)pk) : "memory");
      uint32_t vh;
      asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(vh) : "h"((unsigned short)pv));
      asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(mv + j * 128 + (((lane >> 2) ^ (j & 7)) << 4) + ((4 * lane) & 15)), "r"(vh) : "memory");
    }
  }
  fence_async();
  __syncthreads();
#if QDIST
#if SAM3
  mbar_wait(&q_bar, 0);  // every rank's query rows are in
#else
  asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");  // every rank's query rows are in
#endif
  fence_async();
#endif
  }

  // ---- attention over this CTA's tiles
  // TWG (WS2 with n <= 2 tiles): warpgroup wg takes tile wg, so the CTA's two tiles run side by side; the two
  // partials are merged in shared memory before the cluster merge
  const int wg = TWG ? warp >> 2 : 0;
  const int w = warp & 3;
  const int g = lane >> 2, t4 = lane & 3;
  const int r0 = 16 * w + g;
  const int wlo = max(st, p0 + L - window);
  float S[32], O[32];
  float m_r[2] = {-INFINITY, -INFINITY}, l_r[2] = {0.f, 0.f};
#pragma unroll
  for (int i = 0; i < 32; i++) O[i] = 0.f;
  reg_fence(O);
  const float sl2 = scale_log2_base * ksc;
  const uint64_t dq0 = gdesc64(qs), dq1 = gdesc64(qs + 32);
  const uint64_t dk0 = gdesc64(sbase);
  const uint64_t dv0 = gdesc(v16base);

  if (writer && wg == 0) {
    // the block's own keys p0 .. p0 + L - 1 (key c visible to token j when c <= j), while the first
    // tiles' gathers are in flight; this sets the running max, and its PV is waited for with tile 0's QK
    if (dwr) {
      mbar_wait(&w_bar, 0);
      fence_async();
    }
    float s4[4] = {0.f, 0.f, 0.f, 0.f};
    const uint64_t dmk = gdesc64(mk);
    wg_fence();
    wgmma_qk8(s4, dq0, dmk, 0);
    wgmma_qk8(s4, dq1, dmk + 2, 1);
    wg_commit();
    wg_wait<0>();
#pragma unroll
    for (int i = 0; i < 4; i++) asm volatile("" : "+f"(s4[i]) :: "memory");
    uint32_t pm[4];
#pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      const int jt = min((r0 + 8 * hr) >> 3, L - 1);
#pragma unroll
      for (int e = 0; e < 2; e++)
        if (2 * t4 + e > jt) s4[2 * hr + e] = -INFINITY;
      float mx = fmaxf(s4[2 * hr], s4[2 * hr + 1]);
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      m_r[hr] = mx * sl2;  // key 0 is visible to every token, so this is finite
      const float e0 = ex2(fmaf(s4[2 * hr], sl2, -m_r[hr])), e1 = ex2(fmaf(s4[2 * hr + 1], sl2, -m_r[hr]));
      pm[hr] = pack_f16_rn(e0, e1);
      l_r[hr] = e0 + e1;
    }
    pm[2] = pm[3] = 0u;
    reg_fence(O);
    wg_fence();
    wgmma_pv(O, pm, gdesc(mv));
    wg_commit();
  }

  if (W2J && WS2 && !TWG && VB == 2 && STAGES >= 2 && n == 2) {
    // W2J (attention-decode 98774839): both tiles in one warpgroup, QK^T of both issued together, one softmax pass
    mbar_wait(&full_bar[0], 0);
    mbar_wait(&full_bar[1], 0);
    fence_async();
    float S1[32];
    reg_fence(S);
    reg_fence(S1);
    wg_fence();
    wgmma_qk(S, dq0, dk0, 0);
    wgmma_qk(S, dq1, dk0 + 2, 1);
    wgmma_qk(S1, dq0, dk0 + (uint32_t)(STAGE_BYTES >> 4), 0);
    wgmma_qk(S1, dq1, dk0 + (uint32_t)(STAGE_BYTES >> 4) + 2, 1);
    wg_commit();
#pragma unroll
    for (int kk = 0; kk < 2; kk++)
#pragma unroll
      for (int i = 0; i < 2; i++) {
        const int row = tid & 63, cc = (tid >> 6) + 2 * i;
        const uint32_t vb = sbase + kk * STAGE_BYTES + 4096, v16 = v16base + kk * 8192;
        uint32_t x0, x1, x2, x3;
        asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3) : "r"(vb + swz64(row, cc)));
        uint32_t y[8];
        e4m3x4_to_f16x4(x0, y[0], y[1]);
        e4m3x4_to_f16x4(x1, y[2], y[3]);
        e4m3x4_to_f16x4(x2, y[4], y[5]);
        e4m3x4_to_f16x4(x3, y[6], y[7]);
        const uint32_t d0 = v16 + row * 128 + (((2 * cc) ^ (row & 7)) << 4);
        const uint32_t d1 = v16 + row * 128 + (((2 * cc + 1) ^ (row & 7)) << 4);
        asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(d0), "r"(y[0]), "r"(y[1]), "r"(y[2]), "r"(y[3]) : "memory");
        asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(d1), "r"(y[4]), "r"(y[5]), "r"(y[6]), "r"(y[7]) : "memory");
      }
    wg_wait<0>();
    reg_fence(S);
    reg_fence(S1);
    reg_fence(O);
    mbar_arrive(&empty_bar[0]);
    mbar_arrive(&empty_bar[1]);
    auto mask_t = [&](float* Sx, int kfirst) {
      if (kfirst + 63 > p0 || kfirst < wlo) {
#pragma unroll
        for (int hr = 0; hr < 2; hr++) {
          const int pj = p0 + min((r0 + 8 * hr) >> 3, L - 1);
#pragma unroll
          for (int j = 0; j < 8; j++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
              const int kp = kfirst + 8 * j + 2 * t4 + e;
              if (!(kp >= st && kp <= pj && kp > pj - window)) Sx[4 * j + 2 * hr + e] = -INFINITY;
            }
        }
      }
    };
    mask_t(S, kbase);
    mask_t(S1, kbase + 64);
#pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      float a[8];
#pragma unroll
      for (int j = 0; j < 8; j++)
        a[j] = fmaxf(fmaxf(S[4 * j + 2 * hr], S[4 * j + 2 * hr + 1]), fmaxf(S1[4 * j + 2 * hr], S1[4 * j + 2 * hr + 1]));
      a[0] = fmaxf(a[0], a[1]); a[2] = fmaxf(a[2], a[3]); a[4] = fmaxf(a[4], a[5]); a[6] = fmaxf(a[6], a[7]);
      a[0] = fmaxf(a[0], a[2]); a[4] = fmaxf(a[4], a[6]);
      float mx = fmaxf(a[0], a[4]);
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      const float mnew = fmaxf(m_r[hr], mx * sl2 + LZH_SL);
      const float corr = ex2(m_r[hr] - (mnew == -INFINITY ? 0.f : mnew));
      m_r[hr] = mnew;
      l_r[hr] *= corr;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        O[4 * j + 2 * hr] *= corr;
        O[4 * j + 2 * hr + 1] *= corr;
      }
    }
    uint32_t pa0[4][4], pa1[4][4];
    auto exp_t = [&](const float* Sx, uint32_t (*pax)[4]) {
#pragma unroll
      for (int hr = 0; hr < 2; hr++) {
        const float base = m_r[hr] == -INFINITY ? 0.f : m_r[hr];
        float f[8];
#pragma unroll
        for (int j = 0; j < 8; j++) {
          const float e0 = ex2(fmaf(Sx[4 * j + 2 * hr], sl2, -base)), e1 = ex2(fmaf(Sx[4 * j + 2 * hr + 1], sl2, -base));
          pax[j >> 1][(j & 1) * 2 + hr] = pack_f16_rn(e0, e1);
          f[j] = e0 + e1;
        }
        // the row sum in FP32, from the FP32 exponentials
        l_r[hr] += ((f[0] + f[1]) + (f[2] + f[3])) + ((f[4] + f[5]) + (f[6] + f[7]));
      }
    };
    exp_t(S, pa0);
    fence_async();
    bar_named(1, 128);
    reg_fence(O);
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; kk++) wgmma_pv(O, pa0[kk], dv0 + kk * 128);
    wg_commit();
    exp_t(S1, pa1);  // under tile 0's PV
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; kk++) wgmma_pv(O, pa1[kk], dv0 + 512 + kk * 128);
    wg_commit();
  } else
  for (int k = wg; k < n; k += TWG ? 2 : 1) {
    mbar_wait(&full_bar[k % STAGES], (k / STAGES) & 1);
    const int kfirst = kbase + 64 * k;
    const bool need_mask = kfirst + 63 > p0 || kfirst < wlo;
    const uint32_t kb = sbase + (k % STAGES) * STAGE_BYTES;
    const uint32_t vb = kb + 4096;
    const uint32_t v16 = v16base + (k & (VB - 1)) * 8192;
    const uint64_t dk = dk0 + (uint32_t)((k % STAGES) * (STAGE_BYTES >> 4));
    const uint64_t dv = dv0 + (uint32_t)((k & (VB - 1)) * 512);
    fence_async();

    reg_fence(S);
    wg_fence();
    wgmma_qk(S, dq0, dk, 0);
    wgmma_qk(S, dq1, dk + 2, 1);
    wg_commit();
    if (!TWG && k >= 1 && k + STAGES - 1 < n) {
      mbar_wait(&empty_bar[(k - 1) % STAGES], ((k - 1) / STAGES) & 1);
      issue_kv(k + STAGES - 1, pe0, pe1);
      if (k + STAGES < n) pt_load(k + STAGES, pe0, pe1);
    }
    if constexpr (VB == 1) {
      // one V buffer: every warp's part of the previous PV (each reads the whole tile) must be done
      if (k > 0) {
        wg_wait<1>();
        bar_named(2, 128);
      }
    }
#pragma unroll
    for (int i = 0; i < 2; i++) {
      const int row = tid & 63, cc = ((tid & 127) >> 6) + 2 * i;
      uint32_t x0, x1, x2, x3;
      asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                   : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3) : "r"(vb + swz64(row, cc)));
      uint32_t y[8];
      e4m3x4_to_f16x4(x0, y[0], y[1]);
      e4m3x4_to_f16x4(x1, y[2], y[3]);
      e4m3x4_to_f16x4(x2, y[4], y[5]);
      e4m3x4_to_f16x4(x3, y[6], y[7]);
      const uint32_t d0 = v16 + row * 128 + (((2 * cc) ^ (row & 7)) << 4);
      const uint32_t d1 = v16 + row * 128 + (((2 * cc + 1) ^ (row & 7)) << 4);
      asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(d0), "r"(y[0]), "r"(y[1]), "r"(y[2]), "r"(y[3]) : "memory");
      asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(d1), "r"(y[4]), "r"(y[5]), "r"(y[6]), "r"(y[7]) : "memory");
    }
    wg_wait<0>();
    reg_fence(S);
    reg_fence(O);
    mbar_arrive(&empty_bar[k % STAGES]);

    if (need_mask) {
#pragma unroll
      for (int hr = 0; hr < 2; hr++) {
        const int pj = p0 + min((r0 + 8 * hr) >> 3, L - 1);
#pragma unroll
        for (int j = 0; j < 8; j++)
#pragma unroll
          for (int e = 0; e < 2; e++) {
            const int kp = kfirst + 8 * j + 2 * t4 + e;
            if (!(kp >= st && kp <= pj && kp > pj - window)) S[4 * j + 2 * hr + e] = -INFINITY;
          }
      }
    }
    uint32_t pa[4][4];
    float rs[2];
    auto exp_tile = [&]() {
#pragma unroll
      for (int hr = 0; hr < 2; hr++) {
        const float base = m_r[hr] == -INFINITY ? 0.f : m_r[hr];
        float f[8];
#pragma unroll
        for (int j = 0; j < 8; j++) {
          const float e0 = ex2(fmaf(S[4 * j + 2 * hr], sl2, -base)), e1 = ex2(fmaf(S[4 * j + 2 * hr + 1], sl2, -base));
          pa[j >> 1][(j & 1) * 2 + hr] = pack_f16_rn(e0, e1);
          f[j] = e0 + e1;
        }
        // the row sum in FP32, from the FP32 exponentials
        rs[hr] = ((f[0] + f[1]) + (f[2] + f[3])) + ((f[4] + f[5]) + (f[6] + f[7]));
      }
    };
    bool bad = true;  // the first tile has no running max yet: go straight to setting it
    if (k > 0) {
      exp_tile();
      bad = !(rs[0] <= LZT_SL) || !(rs[1] <= LZT_SL) || m_r[0] == -INFINITY || m_r[1] == -INFINITY;
    }
    if (__any_sync(0xffffffffu, bad)) {
#pragma unroll
      for (int hr = 0; hr < 2; hr++) {
        float a[8];
#pragma unroll
        for (int j = 0; j < 8; j++) a[j] = fmaxf(S[4 * j + 2 * hr], S[4 * j + 2 * hr + 1]);
        a[0] = fmaxf(a[0], a[1]); a[2] = fmaxf(a[2], a[3]); a[4] = fmaxf(a[4], a[5]); a[6] = fmaxf(a[6], a[7]);
        a[0] = fmaxf(a[0], a[2]); a[4] = fmaxf(a[4], a[6]);
        float mx = fmaxf(a[0], a[4]);
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float mnew = fmaxf(m_r[hr], mx * sl2 + LZH_SL);
        const float corr = ex2(m_r[hr] - (mnew == -INFINITY ? 0.f : mnew));
        m_r[hr] = mnew;
        l_r[hr] *= corr;
#pragma unroll
        for (int j = 0; j < 8; j++) {
          O[4 * j + 2 * hr] *= corr;
          O[4 * j + 2 * hr + 1] *= corr;
        }
      }
      exp_tile();
    }
    l_r[0] += rs[0];
    l_r[1] += rs[1];

    fence_async();
    bar_named(wg ? 3 : 1, 128);
    reg_fence(O);
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; kk++) wgmma_pv(O, pa[kk], dv + kk * 128);
    wg_commit();
  }
  wg_wait<0>();
  reg_fence(O);
  if constexpr (TWG) {
    // warpgroup 1's partial into warpgroup 0's registers (thread t + 128 holds the same rows and columns as t)
    bar_named(4, 256);  // both tile loops are done: the K/V stages and the f16 V buffers are free
    float* xO = reinterpret_cast<float*>(smem);                     // [32][128 threads]
    float* xM = reinterpret_cast<float*>(smem + (v16base - sbase));  // [4][128 threads]
    const int lt = tid & 127;
    if (wg == 1) {
#pragma unroll
      for (int i = 0; i < 32; i++) xO[i * 128 + lt] = O[i];
      xM[lt] = m_r[0];
      xM[128 + lt] = m_r[1];
      xM[256 + lt] = l_r[0];
      xM[384 + lt] = l_r[1];
    }
    bar_named(4, 256);
    if (wg == 1) return;
#pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      const float m1 = xM[hr * 128 + lt], l1 = xM[(2 + hr) * 128 + lt];
      const float M = fmaxf(m_r[hr], m1), bs = M == -INFINITY ? 0.f : M;
      const float c0 = ex2(m_r[hr] - bs), c1 = ex2(m1 - bs);
      m_r[hr] = M;
      l_r[hr] = l_r[hr] * c0 + l1 * c1;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        O[4 * j + 2 * hr] = O[4 * j + 2 * hr] * c0 + xO[(4 * j + 2 * hr) * 128 + lt] * c1;
        O[4 * j + 2 * hr + 1] = O[4 * j + 2 * hr + 1] * c0 + xO[(4 * j + 2 * hr + 1) * 128 + lt] * c1;
      }
    }
  }

  // ---- partials to smem, merged across the cluster
#pragma unroll
  for (int hr = 0; hr < 2; hr++) {
    l_r[hr] += __shfl_xor_sync(0xffffffffu, l_r[hr], 1);
    l_r[hr] += __shfl_xor_sync(0xffffffffu, l_r[hr], 2);
  }
  float2 mla[RPW][CL], ova[RPW][CL];
  if constexpr (PUSH) {
    // push: each row's partial goes straight into its owner rank's buffer, slot [this rank][row % RPC],
    // so one cluster barrier completes the exchange and the owner merges from its own shared memory
    float* pO = reinterpret_cast<float*>(smem + STAGES * STAGE_BYTES + 4096 + VREG + 2048 + 3072);  // [CL][RPC][64]
    float2* pML = reinterpret_cast<float2*>(pO + CL * RPC * 64);                                     // [CL][RPC]
#pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      const int rg = r0 + 8 * hr;
      if (rg < R) {
        const int owner = rg / RPC, slot = rank * RPC + (rg - owner * RPC);
        const uint32_t dO = mapa_nv(smem_u32(pO + slot * 64 + 2 * t4), owner);
#if SAM
        const uint32_t mb = mapa_nv(smem_u32(&merge_bar), owner);
#if MF32V
        // the row's 16 FP32 values of this thread, unnormalized, in one 64-B run of the owner's slot
        if (SLOC && owner == rank) {
          const uint32_t sF = smem_u32(pO) + slot * 256;
#pragma unroll
          for (int q = 0; q < 4; q++)
            asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};\n"
                         :: "r"(sF + 16 * ((4 * q + t4) ^ (4 * (slot & 1)))), "f"(O[8 * q + 2 * hr]), "f"(O[8 * q + 2 * hr + 1]),
                            "f"(O[8 * q + 4 + 2 * hr]), "f"(O[8 * q + 4 + 2 * hr + 1]) : "memory");
          if (t4 == 0)
            asm volatile("st.shared.v2.f32 [%0], {%1, %2};\n"
                         :: "r"(smem_u32(pML + slot)), "f"(m_r[hr]), "f"(l_r[hr]) : "memory");
        } else {
        const uint32_t dF = mapa_nv(smem_u32(pO) + slot * 256, owner);
#pragma unroll
        for (int q = 0; q < 4; q++)
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
                       :: "r"(dF + 16 * ((4 * q + t4) ^ (4 * (slot & 1)))), "f"(O[8 * q + 2 * hr]), "f"(O[8 * q + 2 * hr + 1]),
                          "f"(O[8 * q + 4 + 2 * hr]), "f"(O[8 * q + 4 + 2 * hr + 1]), "r"(mb) : "memory");
        if (t4 == 0)
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
                       :: "r"(mapa_nv(smem_u32(pML + slot), owner)), "f"(m_r[hr]), "f"(l_r[hr]), "r"(mb) : "memory");
        }
#else
#pragma unroll
        for (int j = 0; j < 8; j++)
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
                       :: "r"(dO + 32 * j), "f"(O[4 * j + 2 * hr]), "f"(O[4 * j + 2 * hr + 1]), "r"(mb) : "memory");
        if (t4 == 0)
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
                       :: "r"(mapa_nv(smem_u32(pML + slot), owner)), "f"(m_r[hr]), "f"(l_r[hr]), "r"(mb) : "memory");
#endif
#else
#pragma unroll
        for (int j = 0; j < 8; j++)
          asm volatile("st.shared::cluster.v2.f32 [%0], {%1, %2};\n"
                       :: "r"(dO + 32 * j), "f"(O[4 * j + 2 * hr]), "f"(O[4 * j + 2 * hr + 1]) : "memory");
        if (t4 == 0)
          asm volatile("st.shared::cluster.v2.f32 [%0], {%1, %2};\n"
                       :: "r"(mapa_nv(smem_u32(pML + slot), owner)), "f"(m_r[hr]), "f"(l_r[hr]) : "memory");
#endif
      }
    }
#if SAM
    {
      // wait for every rank's partials of this rank's rows (none to wait for if it owns no rows)
      const int nown = max(0, min(RPC, R - rank * RPC));
      if (nown > 0) {
        if (tid == 0)
          asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                       :: "r"(smem_u32(&merge_bar)), "r"((SLOC ? CL - 1 : CL) * nown * 264) : "memory");
        mbar_wait(&merge_bar, 0);
        if constexpr (SLOC) bar_named(5, 128);  // this rank's own partials (st.shared) are in
      }
    }
#else
    cluster_sync();
#endif
#if CMRG
    // compact merge: one row at a time (short code: it runs cold, once, on the kernel's critical path)
#pragma unroll 1
    for (int i = 0; i < RPW; i++) {
      const int rr = warp + 4 * i, r = rank * RPC + rr;
      if (rr >= RPC || r >= R) break;
      float2 ml[CL], ov[CL];
#pragma unroll
      for (int c = 0; c < CL; c++) {
        ml[c] = pML[c * RPC + rr];
#if MF32V
        ov[c] = *reinterpret_cast<const float2*>(pO + f32p(c * RPC + rr, 2 * lane));
#else
        ov[c] = *reinterpret_cast<const float2*>(pO + (c * RPC + rr) * 64 + 2 * lane);
#endif
      }
      float ms = -INFINITY;
#pragma unroll
      for (int c = 0; c < CL; c++) ms = fmaxf(ms, ml[c].x);
      const float bs = ms == -INFINITY ? 0.f : ms;
      float l = 0.f, a0 = 0.f, a1 = 0.f;
#pragma unroll
      for (int c = 0; c < CL; c++) {
        const float f = ex2(ml[c].x - bs);
        l = fmaf(ml[c].y, f, l);
        a0 = fmaf(ov[c].x, f, a0);
        a1 = fmaf(ov[c].y, f, a1);
      }
      const float inv = __fdividef(vsc, l);
      a0 *= inv;
      a1 *= inv;
      const float rr2 = rsqrtf(warp_sum(a0 * a0 + a1 * a1) * (1.f / 64.f) + 1e-5f);
      const int64_t t = b * L + (r >> 3);
      const int qh = kh * 8 + (r & 7);
      float2 g2 = gate[0];
#pragma unroll
      for (int q = 1; q < RPW; q++)
        if (i == q) g2 = gate[q];
      const float y0 = __fdividef(a0 * rr2, 1.f + __expf(-g2.x));
      const float y1 = __fdividef(a1 * rr2, 1.f + __expf(-g2.y));
      *reinterpret_cast<__nv_bfloat162*>(out + (t * Hq + qh) * 64 + 2 * lane) = __floats2bfloat162_rn(y0, y1);
    }
    return;
#else
#pragma unroll
    for (int i = 0; i < RPW; i++) {
      const int rr = min(warp + 4 * i, RPC - 1);
#pragma unroll
      for (int c = 0; c < CL; c++) {
        mla[i][c] = pML[c * RPC + rr];
        ova[i][c] = *reinterpret_cast<const float2*>(pO + (MF32V ? f32p(c * RPC + rr, 2 * lane) : (c * RPC + rr) * 64 + 2 * lane));
      }
    }
#endif
  } else {
    __syncthreads();
    float* sO = reinterpret_cast<float*>(smem);             // [64 rows][64]
    float2* sML = reinterpret_cast<float2*>(smem + 16384);  // [64 rows]
#pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      const int rg = r0 + 8 * hr;
#pragma unroll
      for (int j = 0; j < 8; j++)
        *reinterpret_cast<float2*>(sO + rg * 64 + 8 * j + 2 * t4) = make_float2(O[4 * j + 2 * hr], O[4 * j + 2 * hr + 1]);
      if (t4 == 0) sML[rg] = make_float2(m_r[hr], l_r[hr]);
    }
    const uint32_t tok = cluster_sync_tok();
#pragma unroll
    for (int i = 0; i < RPW; i++) {
      const int r = min(rank * RPC + warp + 4 * i, 63);
      const uint32_t aml = smem_u32(sML + r) + tok, ao = smem_u32(sO + r * 64 + 2 * lane) + tok;
#pragma unroll
      for (int c = 0; c < CL; c++) {
        mla[i][c] = ld_cluster_nv(mapa_nv(aml, c));
        ova[i][c] = ld_cluster_nv(mapa_nv(ao, c));
      }
    }
  }
#pragma unroll
  for (int i = 0; i < RPW; i++) {
    const int rr = warp + 4 * i;
    const int r = rank * RPC + rr;
    if (rr >= RPC || r >= R) continue;
    const float2* ml = mla[i];
    const float2* ov = ova[i];
    float ms = -INFINITY;
#pragma unroll
    for (int c = 0; c < CL; c++) ms = fmaxf(ms, ml[c].x);
    const float bs = ms == -INFINITY ? 0.f : ms;
    float l = 0.f, a0 = 0.f, a1 = 0.f;
#pragma unroll
    for (int c = 0; c < CL; c++) {
      const float f = ex2(ml[c].x - bs);
      l += ml[c].y * f;
      a0 += ov[c].x * f;
      a1 += ov[c].y * f;
    }
    const float inv = __fdividef(vsc, l);
    a0 *= inv;
    a1 *= inv;
    const float rr2 = rsqrtf(warp_sum(a0 * a0 + a1 * a1) / 64.f + 1e-5f);
    const int64_t t = b * L + (r >> 3);
    const int qh = kh * 8 + (r & 7);
    const float2 g2 = gate[i];
    const float y0 = __fdividef(a0 * rr2, 1.f + __expf(-g2.x));
    const float y1 = __fdividef(a1 * rr2, 1.f + __expf(-g2.y));
    *reinterpret_cast<__nv_bfloat162*>(out + (t * Hq + qh) * 64 + 2 * lane) = __floats2bfloat162_rn(y0, y1);
  }
  if constexpr (!PUSH) cluster_sync();  // the other ranks may still be reading this one's partials
}

// stages, FP8 queries, f16 V (double-buffered), cos/sin, new-row patch
// (+ when pushing, the merge buffer: [CL ranks][RPC rows][64] partials and their m, l)
template <int CL, int STAGES, bool PUSH, int VB = 2>
static constexpr size_t sl1_smem() {
  return 1024 + STAGES * 8192 + 4096 + (VB == 2 ? 16384 : 10240) + 2048 + 3072 +
         (PUSH ? CL * ((64 + CL - 1) / CL) * (256 + 8) : 0);
}

template <int CL, int STAGES, bool PUSH, int VB = 2, bool WS2 = false>
static int sl1_clusters() {
  static int ncl = -1;
  if (ncl < 0) {
    auto kern = attn_sl1_kernel<CL, STAGES, PUSH, VB, WS2>;
    const size_t smem = sl1_smem<CL, STAGES, PUSH, VB>();
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    if (CL > 8) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaLaunchConfig_t c = {};
    c.gridDim = dim3(CL * 64);
    c.blockDim = dim3(WS2 ? 256 : 128);
    c.dynamicSmemBytes = smem;
    cudaLaunchAttribute a[1];
    a[0].id = cudaLaunchAttributeClusterDimension;
    a[0].val.clusterDim.x = CL;
    a[0].val.clusterDim.y = 1;
    a[0].val.clusterDim.z = 1;
    c.attrs = a;
    c.numAttrs = 1;
    ncl = 0;
    cudaOccupancyMaxActiveClusters(&ncl, kern, &c);
  }
  return ncl;
}

template <int CL, int STAGES, bool PUSH, int VB = 2, bool WS2 = false>
static void run_sl1(int B, int Hkv, cudaStream_t stream, const float* qkv, const int64_t* pos,
                    const int64_t* loc, uint8_t* kc, uint8_t* vc, const int* pt, const int* csl, const float* ks,
                    const float* vs, __nv_bfloat16* out, int L, int Hq, int ps, int maxp, int window,
                    float theta, float sl2, int W) {
  auto kern = attn_sl1_kernel<CL, STAGES, PUSH, VB, WS2>;
  const size_t smem = sl1_smem<CL, STAGES, PUSH, VB>();
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    if (CL > 8) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    init = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(B * CL, Hkv);
  cfg.blockDim = dim3(WS2 ? 256 : 128);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = CL;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = SL1_PDL ? 2 : 1;
  cudaLaunchKernelEx(&cfg, kern, qkv, pos, loc, kc, vc, pt, csl, ks, vs, out, L, Hq, Hkv, ps, maxp, window, theta, sl2, W);
}

// ---------------------------------------------------------------------------------------------
// 2e. sliding-window decode steps (q_len 1): attn_sl1_kernel's design with both KV heads of a pair in each
// CTA, so every gather instruction covers whole 128-byte K/V rows (one-head CTAs fetch 64-byte halves,
// which measured ~1.4x slower as a pure gather). The 16 query rows (8 per KV head) sit in rows 0-15 of
// the 64-row wgmma tile: QK^T runs once per head (rows 0-7 keep head 0's scores, rows 8-15 head 1's)
// and PV twice, with the other head's half of P zeroed, so each row only ever sees its own head.
template <int CL, int STAGES, bool PS1 = false>
__global__ void __launch_bounds__(128, 1) attn_sd2_kernel(
    const float* __restrict__ qkv, const int64_t* __restrict__ positions,
    const int64_t* __restrict__ cache_loc, uint8_t* __restrict__ k_cache, uint8_t* __restrict__ v_cache,
    const int* __restrict__ page_table, const int* __restrict__ cache_seqlens, const float* __restrict__ k_scale,
    const float* __restrict__ v_scale, __nv_bfloat16* __restrict__ out, int Hq, int Hkv, int ps, int maxp,
    int window, float theta, float scale_log2_base, int W) {
  if constexpr (PS1) ps = 1;  // page size 1 at compile time, so the index math folds away
  constexpr int STAGE_BYTES = 16384;  // K [2 heads][64 keys][64 B], then V the same
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);  // stays a shared-memory pointer (LDS/STS)
  const uint32_t sbase = smem_u32(smem);
  const uint32_t qs = sbase + STAGES * STAGE_BYTES;  // [64 rows][64 B] FP8 queries (rows 16-63 zero)
  const uint32_t v16base = qs + 4096;                // [2 heads][64 keys][128 B] f16 V; first the raw rows
  float2* s_csn = reinterpret_cast<float2*>(smem + STAGES * STAGE_BYTES + 4096 + 16384);  // [32]
  // the new rows as one 8-key K tile per head (FP8, 64 B swizzle) and one 16-key f16 V tile per head
  const uint32_t mk = smem_u32(s_csn) + 1024, mv = mk + 1024;
  __shared__ __align__(8) uint64_t full_bar[STAGES], empty_bar[STAGES];
#if SAM2
  __shared__ __align__(8) uint64_t merge_bar;  // the partials of this rank's rows, as st.async bytes
#endif

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rank = cluster_rank();
#if SAM2
  if (threadIdx.x == 0) {
    mbar_init(&merge_bar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");  // waited for before the push
#endif
  const int b = blockIdx.x / CL, hp = blockIdx.y;
  constexpr int R = 16;
  const int cs = cache_seqlens[b];
  const float ksc = k_scale[0], vsc = v_scale[0];
  const float pos0 = theta > 0.f && warp == 0 ? (float)positions[b] : 0.f;
  const int64_t loc = cache_loc[b];
  constexpr int RPC = (R + CL - 1) / CL, RPW = (RPC + 3) / 4;
  // the o-projection streams its weights while this attends; with few clusters (latency-bound) only once this
  // CTA's own first loads have landed (its weight flood would queue ahead of them)
  const bool late_trig = (int)(gridDim.x / CL) * (int)gridDim.y <= 8;
  if (SL1_TRIG && !late_trig) pdl_launch();
  float2 gate[RPW];  // qkv: the FP32 accumulator (row stride W); read after the dependency wait
  if (tid == 0) {
    for (int s = 0; s < STAGES; s++) {
      mbar_init(&full_bar[s], 128);
      mbar_init(&empty_bar[s], 128);
    }
  }
  const int p0 = cs - 1;
  const int st = max(0, p0 - window + 1);
  const int ntile = (p0 - st + 63) >> 6;
  const int i0 = rank * ntile / CL, i1 = (rank + 1) * ntile / CL;
  const int n = i1 - i0;
  const int kbase = p0 - 64 * i1;
  const bool writer = rank == 0;

  // gather: 8 threads per 128-byte row (chunks 0-3 head 0, 4-7 head 1), rows rb + 16 i
  const int chunk = tid & 7, rb = tid >> 3;
  const int rowstride = Hkv * 64;
  const uint8_t* kc_col = k_cache + hp * 128 + chunk * 16;
  const uint8_t* vc_col = v_cache + hp * 128 + chunk * 16;
  const int* ptr = page_table + (int64_t)b * maxp;
  const uint32_t dsto = sbase + (chunk >> 2) * 4096 + swz64(rb, chunk & 3);  // + 1024 i
  auto pt_load = [&](int k, int* e) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int kp = max(kbase + 64 * k + rb + 16 * i, st);
      e[i] = ps == 1 ? __ldg(ptr + kp) : __ldg(ptr + kp / ps) * ps + kp % ps;
    }
  };
  auto issue_kv = [&](int k, const int* e) {
    const uint32_t so = (k % STAGES) * STAGE_BYTES;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const size_t o = (size_t)e[i] * (uint32_t)rowstride;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dsto + so + 1024 * i), "l"(kc_col + o) : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dsto + so + 1024 * i + 8192), "l"(vc_col + o) : "memory");
    }
    mbar_cp_arrive(&full_bar[k % STAGES]);
  };
  int pe[4] = {0, 0, 0, 0};  // page-table entries of the next refill, tile STAGES on
  {
    int e[STAGES][4];
#pragma unroll
    for (int s = 0; s < STAGES; s++)
      if (s < n) pt_load(s, e[s]);
    if (STAGES < n) pt_load(STAGES, pe);
    cp_commit();
    __syncthreads();  // the barriers are initialized
#pragma unroll
    for (int s = 0; s < STAGES; s++)
      if (s < n) issue_kv(s, e[s]);
  }
  if (theta > 0.f && warp == 0) {
    const float inv = rope_inv(theta, lane);
    float sn, cn;
    rope_sc(pos0 * inv, &sn, &cn);
    s_csn[lane] = make_float2(cn, sn);
  }
  for (int i = tid; i < 256; i += 128)
    if ((i >> 2) >= R) asm volatile("st.shared.v4.b32 [%0], {%1, %1, %1, %1};\n" :: "r"(qs + 16 * i), "r"(0) : "memory");
  if (writer)  // keys and values past the new one stay zero
    for (int i = tid; i < 5120 / 16; i += 128)
      asm volatile("st.shared.v4.b32 [%0], {%1, %1, %1, %1};\n" :: "r"(mk + 16 * i), "r"(0) : "memory");

  // The qkv accumulator comes from the GEMV just before (PDL): everything above is independent of it.
  pdl_wait();
  if (SL1_TRIG && late_trig) pdl_launch();
#pragma unroll
  for (int i = 0; i < RPW; i++) {
    const int rr = warp + 4 * i, r = rank * RPC + rr;
    gate[i] = make_float2(0.f, 0.f);
    if (rr < RPC && r < R)
      gate[i] = __ldg(reinterpret_cast<const float2*>(qkv + (int64_t)b * W + (Hq + 2 * Hkv) * 64 +
                                                      (hp * 16 + r) * 64 + 2 * lane));
  }
  // raw q rows of the pair's 16 query heads (16 x 128 B as BF16)
  st_bf16x8(v16base + 16 * tid, qkv + (int64_t)b * W + hp * 1024 + tid * 8);
  if (writer && tid < 32) {
    const int h = tid >> 4, c = tid & 15;
    st_bf16x8(v16base + 8192 + 16 * tid,
              qkv + (int64_t)b * W + (c < 8 ? (Hq + 2 * hp + h) * 64 + c * 8 : (Hq + Hkv + 2 * hp + h) * 64 + (c - 8) * 8));
  }
  cp_wait<0>();
  __syncthreads();
  {
    // queries -> FP8: row tid / 8, 8 dims per thread
    const int sub = tid & 7, row = tid >> 3;
    uint32_t x[4];
    asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3]) : "r"(v16base + row * 128 + 16 * sub));
    float y[8], ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      __nv_bfloat162 x2 = *reinterpret_cast<__nv_bfloat162*>(&x[i]);
      y[2 * i] = __bfloat162float(x2.x);
      y[2 * i + 1] = __bfloat162float(x2.y);
      ss += y[2 * i] * y[2 * i] + y[2 * i + 1] * y[2 * i + 1];
    }
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float r = rsqrtf(ss / 64.f + 1e-5f);
    uint32_t pk[2];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      float a = y[2 * i] * r, c = y[2 * i + 1] * r;
      if (theta > 0.f) {
        const float2 csn = s_csn[4 * sub + i];
        const float a2 = a * csn.x - c * csn.y;
        c = a * csn.y + c * csn.x;
        a = a2;
      }
      const uint32_t p = __nv_cvt_float2_to_fp8x2(make_float2(a, c), __NV_SATFINITE, __NV_E4M3);
      if (i & 1) pk[i >> 1] |= p << 16; else pk[i >> 1] = p;
    }
    asm volatile("st.shared.v2.b32 [%0], {%1, %2};\n" :: "r"(qs + swz64(row, sub >> 1) + 8 * (sub & 1)), "r"(pk[0]), "r"(pk[1]) : "memory");
  }
  if (writer && warp < 2) {
    // the new key and value of KV head 2 hp + warp: into the cache and into the head's patch tiles
    const int h = warp;
    uint32_t kb2, vb2;
    asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(kb2) : "r"(v16base + 8192 + h * 256 + 4 * lane));
    asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(vb2) : "r"(v16base + 8192 + h * 256 + 128 + 4 * lane));
    __nv_bfloat162 x2 = *reinterpret_cast<__nv_bfloat162*>(&kb2);
    float2 kx = make_float2(__bfloat162float(x2.x), __bfloat162float(x2.y));
    const float rk = rsqrtf(warp_sum(kx.x * kx.x + kx.y * kx.y) / 64.f + 1e-5f);
    float2 y = make_float2(kx.x * rk, kx.y * rk);
    if (theta > 0.f) {
      const float2 csn = s_csn[lane];
      y = make_float2(y.x * csn.x - y.y * csn.y, y.x * csn.y + y.y * csn.x);
    }
    const int64_t off = (loc * Hkv + 2 * hp + h) * 64 + 2 * lane;
    const __nv_fp8x2_storage_t pk = __nv_cvt_float2_to_fp8x2(make_float2(y.x / ksc, y.y / ksc), __NV_SATFINITE, __NV_E4M3);
    __nv_bfloat162 v2 = *reinterpret_cast<__nv_bfloat162*>(&vb2);
    const __nv_fp8x2_storage_t pv = __nv_cvt_float2_to_fp8x2(
        make_float2(__bfloat162float(v2.x) / vsc, __bfloat162float(v2.y) / vsc), __NV_SATFINITE, __NV_E4M3);
    *reinterpret_cast<__nv_fp8x2_storage_t*>(k_cache + off) = pk;
    *reinterpret_cast<__nv_fp8x2_storage_t*>(v_cache + off) = pv;
    asm volatile("st.shared.u16 [%0], %1;\n" :: "r"(mk + 512 * h + swz64(0, lane >> 3) + ((2 * lane) & 15)), "h"((unsigned short)pk) : "memory");
    uint32_t vh;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(vh) : "h"((unsigned short)pv));
    asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(mv + 2048 * h + ((lane >> 2) << 4) + ((4 * lane) & 15)), "r"(vh) : "memory");
  }
  fence_async();
  __syncthreads();

  // ---- attention over this CTA's tiles
  const int w = warp;
  const int g = lane >> 2, t4 = lane & 3;
  const int wlo = max(st, p0 + 1 - window);
  float S[32], Sb[32], O[32];
  float m_r[2] = {-INFINITY, -INFINITY}, l_r[2] = {0.f, 0.f};
#pragma unroll
  for (int i = 0; i < 32; i++) O[i] = 0.f;
  reg_fence(O);
  const float sl2 = scale_log2_base * ksc;
  const uint64_t dq0 = gdesc64(qs), dq1 = gdesc64(qs + 32);
  const uint64_t dk0 = gdesc64(sbase);
  const uint64_t dv0 = gdesc(v16base);

  if (writer) {
    // the new key p0 (visible to the token), while the first tiles' gathers are in flight
    float s4[4] = {0.f, 0.f, 0.f, 0.f}, s4b[4] = {0.f, 0.f, 0.f, 0.f};
    const uint64_t dmk = gdesc64(mk), dmkb = gdesc64(mk + 512);
    wg_fence();
    wgmma_qk8(s4, dq0, dmk, 0);
    wgmma_qk8(s4, dq1, dmk + 2, 1);
    wgmma_qk8(s4b, dq0, dmkb, 0);
    wgmma_qk8(s4b, dq1, dmkb + 2, 1);
    wg_commit();
    wg_wait<0>();
    s4[2] = s4b[2];
    s4[3] = s4b[3];
#pragma unroll
    for (int i = 0; i < 4; i++) asm volatile("" : "+f"(s4[i]) :: "memory");
    uint32_t pm[2];
#pragma unroll
    for (int hr = 0; hr < 2; hr++) {
#pragma unroll
      for (int e = 0; e < 2; e++)
        if (2 * t4 + e > 0) s4[2 * hr + e] = -INFINITY;
      float mx = fmaxf(s4[2 * hr], s4[2 * hr + 1]);
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      m_r[hr] = mx * sl2;
      const float e0 = ex2(fmaf(s4[2 * hr], sl2, -m_r[hr])), e1 = ex2(fmaf(s4[2 * hr + 1], sl2, -m_r[hr]));
      pm[hr] = pack_f16_rn(e0, e1);
      l_r[hr] = e0 + e1;
    }
    const uint32_t pa0[4] = {pm[0], 0u, 0u, 0u}, pa1[4] = {0u, pm[1], 0u, 0u};
    reg_fence(O);
    wg_fence();
    wgmma_pv(O, pa0, gdesc(mv));
    wgmma_pv(O, pa1, gdesc(mv + 2048));
    wg_commit();
  }

  for (int k = 0; k < n; k++) {
    mbar_wait(&full_bar[k % STAGES], (k / STAGES) & 1);
    const int kfirst = kbase + 64 * k;
    const bool need_mask = kfirst + 63 > p0 || kfirst < wlo;
    const uint32_t kb = sbase + (k % STAGES) * STAGE_BYTES;
    const uint32_t vb = kb + 8192;
    const uint64_t dk = dk0 + (uint32_t)((k % STAGES) * (STAGE_BYTES >> 4));
    fence_async();

    reg_fence(S);
    reg_fence(Sb);
    wg_fence();
    wgmma_qk(S, dq0, dk, 0);
    wgmma_qk(S, dq1, dk + 2, 1);
    wgmma_qk(Sb, dq0, dk + 256, 0);
    wgmma_qk(Sb, dq1, dk + 258, 1);
    wg_commit();
    if (k >= 1 && k + STAGES - 1 < n) {
      mbar_wait(&empty_bar[(k - 1) % STAGES], ((k - 1) / STAGES) & 1);
      issue_kv(k + STAGES - 1, pe);
      if (k + STAGES < n) pt_load(k + STAGES, pe);
    }
    // one V buffer: every warp's part of the previous PV must be done
    if (k > 0) {
      wg_wait<1>();
      bar_named(2, 128);
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int row = tid & 63, h = i >> 1, cc = (tid >> 6) + 2 * (i & 1);
      uint32_t x0, x1, x2, x3;
      asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                   : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3) : "r"(vb + 4096 * h + swz64(row, cc)));
      uint32_t y[8];
      e4m3x4_to_f16x4(x0, y[0], y[1]);
      e4m3x4_to_f16x4(x1, y[2], y[3]);
      e4m3x4_to_f16x4(x2, y[4], y[5]);
      e4m3x4_to_f16x4(x3, y[6], y[7]);
      const uint32_t d0 = v16base + 8192 * h + row * 128 + (((2 * cc) ^ (row & 7)) << 4);
      const uint32_t d1 = v16base + 8192 * h + row * 128 + (((2 * cc + 1) ^ (row & 7)) << 4);
      asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(d0), "r"(y[0]), "r"(y[1]), "r"(y[2]), "r"(y[3]) : "memory");
      asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(d1), "r"(y[4]), "r"(y[5]), "r"(y[6]), "r"(y[7]) : "memory");
    }
    wg_wait<0>();
    reg_fence(S);
    reg_fence(Sb);
    reg_fence(O);
    mbar_arrive(&empty_bar[k % STAGES]);
    // rows g (hr 0) belong to KV head 0, rows g + 8 (hr 1) to head 1
#pragma unroll
    for (int j = 0; j < 8; j++) {
      S[4 * j + 2] = Sb[4 * j + 2];
      S[4 * j + 3] = Sb[4 * j + 3];
    }

    if (need_mask) {
#pragma unroll
      for (int j = 0; j < 8; j++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const int kp = kfirst + 8 * j + 2 * t4 + e;
          if (!(kp >= st && kp <= p0 && kp > p0 - window)) {
            S[4 * j + e] = -INFINITY;
            S[4 * j + 2 + e] = -INFINITY;
          }
        }
    }
    uint32_t pa[4][4];
    float rs[2];
    auto exp_tile = [&]() {
#pragma unroll
      for (int hr = 0; hr < 2; hr++) {
        const float base = m_r[hr] == -INFINITY ? 0.f : m_r[hr];
        float f[8];
#pragma unroll
        for (int j = 0; j < 8; j++) {
          const float e0 = ex2(fmaf(S[4 * j + 2 * hr], sl2, -base)), e1 = ex2(fmaf(S[4 * j + 2 * hr + 1], sl2, -base));
          pa[j >> 1][(j & 1) * 2 + hr] = pack_f16_rn(e0, e1);
          f[j] = e0 + e1;
        }
        // the row sum in FP32, from the FP32 exponentials
        rs[hr] = ((f[0] + f[1]) + (f[2] + f[3])) + ((f[4] + f[5]) + (f[6] + f[7]));
      }
    };
    bool bad = true;
    if (k > 0) {
      exp_tile();
      bad = !(rs[0] <= LZT_SL) || !(rs[1] <= LZT_SL) || m_r[0] == -INFINITY || m_r[1] == -INFINITY;
    }
    if (__any_sync(0xffffffffu, bad)) {
#pragma unroll
      for (int hr = 0; hr < 2; hr++) {
        float a[8];
#pragma unroll
        for (int j = 0; j < 8; j++) a[j] = fmaxf(S[4 * j + 2 * hr], S[4 * j + 2 * hr + 1]);
        a[0] = fmaxf(a[0], a[1]); a[2] = fmaxf(a[2], a[3]); a[4] = fmaxf(a[4], a[5]); a[6] = fmaxf(a[6], a[7]);
        a[0] = fmaxf(a[0], a[2]); a[4] = fmaxf(a[4], a[6]);
        float mx = fmaxf(a[0], a[4]);
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float mnew = fmaxf(m_r[hr], mx * sl2 + LZH_SL);
        const float corr = ex2(m_r[hr] - (mnew == -INFINITY ? 0.f : mnew));
        m_r[hr] = mnew;
        l_r[hr] *= corr;
#pragma unroll
        for (int j = 0; j < 8; j++) {
          O[4 * j + 2 * hr] *= corr;
          O[4 * j + 2 * hr + 1] *= corr;
        }
      }
      exp_tile();
    }
    l_r[0] += rs[0];
    l_r[1] += rs[1];

    fence_async();
    bar_named(1, 128);
    reg_fence(O);
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; kk++) {
      const uint32_t a0[4] = {pa[kk][0], 0u, pa[kk][2], 0u}, a1[4] = {0u, pa[kk][1], 0u, pa[kk][3]};
      wgmma_pv(O, a0, dv0 + kk * 128);
      wgmma_pv(O, a1, dv0 + 512 + kk * 128);
    }
    wg_commit();
  }
  wg_wait<0>();
  reg_fence(O);

  // ---- partials pushed to their owner ranks, merged after one cluster barrier
#pragma unroll
  for (int hr = 0; hr < 2; hr++) {
    l_r[hr] += __shfl_xor_sync(0xffffffffu, l_r[hr], 1);
    l_r[hr] += __shfl_xor_sync(0xffffffffu, l_r[hr], 2);
  }
  float2 mla[RPW][CL], ova[RPW][CL];
  float* pO = reinterpret_cast<float*>(smem + STAGES * STAGE_BYTES + 4096 + 16384 + 1024 + 5120);  // [CL][RPC][64]
  float2* pML = reinterpret_cast<float2*>(pO + CL * RPC * 64);                                     // [CL][RPC]
#if SAM2
  asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");  // every rank has started (long ago)
  if (w == 0) {
#pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      const int rg = g + 8 * hr;
      const int owner = rg / RPC, slot = rank * RPC + (rg - owner * RPC);
      const uint32_t dO = mapa_nv(smem_u32(pO + slot * 64 + 2 * t4), owner);
      const uint32_t mb = mapa_nv(smem_u32(&merge_bar), owner);
#pragma unroll
      for (int j = 0; j < 8; j++)
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
                     :: "r"(dO + 32 * j), "f"(O[4 * j + 2 * hr]), "f"(O[4 * j + 2 * hr + 1]), "r"(mb) : "memory");
      if (t4 == 0)
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
                     :: "r"(mapa_nv(smem_u32(pML + slot), owner)), "f"(m_r[hr]), "f"(l_r[hr]), "r"(mb) : "memory");
    }
  }
  {
    const int nown = max(0, min(RPC, R - rank * RPC));
    if (nown == 0) return;
    if (tid == 0)
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                   :: "r"(smem_u32(&merge_bar)), "r"(CL * nown * 264) : "memory");
    mbar_wait(&merge_bar, 0);
  }
#else
  if (w == 0) {
#pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      const int rg = g + 8 * hr;
      const int owner = rg / RPC, slot = rank * RPC + (rg - owner * RPC);
      const uint32_t dO = mapa_nv(smem_u32(pO + slot * 64 + 2 * t4), owner);
#pragma unroll
      for (int j = 0; j < 8; j++)
        asm volatile("st.shared::cluster.v2.f32 [%0], {%1, %2};\n"
                     :: "r"(dO + 32 * j), "f"(O[4 * j + 2 * hr]), "f"(O[4 * j + 2 * hr + 1]) : "memory");
      if (t4 == 0)
        asm volatile("st.shared::cluster.v2.f32 [%0], {%1, %2};\n"
                     :: "r"(mapa_nv(smem_u32(pML + slot), owner)), "f"(m_r[hr]), "f"(l_r[hr]) : "memory");
    }
  }
  cluster_sync();
#endif
#pragma unroll
  for (int i = 0; i < RPW; i++) {
    const int rr = min(warp + 4 * i, RPC - 1);
#pragma unroll
    for (int c = 0; c < CL; c++) {
      mla[i][c] = pML[c * RPC + rr];
      ova[i][c] = *reinterpret_cast<const float2*>(pO + (c * RPC + rr) * 64 + 2 * lane);
    }
  }
#pragma unroll
  for (int i = 0; i < RPW; i++) {
    const int rr = warp + 4 * i;
    const int r = rank * RPC + rr;
    if (rr >= RPC || r >= R) continue;
    const float2* ml = mla[i];
    const float2* ov = ova[i];
    float ms = -INFINITY;
#pragma unroll
    for (int c = 0; c < CL; c++) ms = fmaxf(ms, ml[c].x);
    const float bs = ms == -INFINITY ? 0.f : ms;
    float l = 0.f, a0 = 0.f, a1 = 0.f;
#pragma unroll
    for (int c = 0; c < CL; c++) {
      const float f = ex2(ml[c].x - bs);
      l += ml[c].y * f;
      a0 += ov[c].x * f;
      a1 += ov[c].y * f;
    }
    const float inv = __fdividef(vsc, l);
    a0 *= inv;
    a1 *= inv;
    const float rr2 = rsqrtf(warp_sum(a0 * a0 + a1 * a1) / 64.f + 1e-5f);
    const int qh = hp * 16 + r;
    const float2 g2 = gate[i];
    const float y0 = __fdividef(a0 * rr2, 1.f + __expf(-g2.x));
    const float y1 = __fdividef(a1 * rr2, 1.f + __expf(-g2.y));
    *reinterpret_cast<__nv_bfloat162*>(out + ((int64_t)b * Hq + qh) * 64 + 2 * lane) = __floats2bfloat162_rn(y0, y1);
  }
}

template <int CL, int STAGES>
static constexpr size_t sd2_smem() {
  return 1024 + STAGES * 16384 + 4096 + 16384 + 1024 + 5120 + CL * ((16 + CL - 1) / CL) * (256 + 8);
}

template <int CL, int STAGES>
static int sd2_clusters() {
  static int ncl = -1;
  if (ncl < 0) {
    auto kern = attn_sd2_kernel<CL, STAGES>;
    const size_t smem = sd2_smem<CL, STAGES>();
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    if (CL > 8) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaLaunchConfig_t c = {};
    c.gridDim = dim3(CL * 64);
    c.blockDim = dim3(128);
    c.dynamicSmemBytes = smem;
    cudaLaunchAttribute a[1];
    a[0].id = cudaLaunchAttributeClusterDimension;
    a[0].val.clusterDim.x = CL;
    a[0].val.clusterDim.y = 1;
    a[0].val.clusterDim.z = 1;
    c.attrs = a;
    c.numAttrs = 1;
    ncl = 0;
    cudaOccupancyMaxActiveClusters(&ncl, kern, &c);
  }
  return ncl;
}

template <int CL, int STAGES>
static void run_sd2(int B, int Hkv, cudaStream_t stream, const float* qkv, const int64_t* pos,
                    const int64_t* loc, uint8_t* kc, uint8_t* vc, const int* pt, const int* csl, const float* ks,
                    const float* vs, __nv_bfloat16* out, int L, int Hq, int ps, int maxp, int window,
                    float theta, float sl2, int W) {
  auto k1 = attn_sd2_kernel<CL, STAGES, true>;
  auto kn = attn_sd2_kernel<CL, STAGES>;
  auto kern = ps == 1 ? k1 : kn;
  const size_t smem = sd2_smem<CL, STAGES>();
  static bool init = false;
  if (!init) {
    for (auto k : {k1, kn}) {
      cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      if (CL > 8) cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    }
    init = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(B * CL, Hkv / 2);
  cfg.blockDim = dim3(128);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = CL;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = SL1_PDL ? 2 : 1;
  cudaLaunchKernelEx(&cfg, kern, qkv, pos, loc, kc, vc, pt, csl, ks, vs, out, Hq, Hkv, ps, maxp, window, theta, sl2, W);
}

// ---------------------------------------------------------------------------------------------
// D1B (attention-decode 98774839's attn_d1_kernel<8, 256>): sliding decode of 5-~20 requests; one cluster of
// 8 one-KV-head CTAs per (request, KV head), 256 keys per CTA gathered at once (every warp its own 32 rows,
// four lanes per 64-B row, K group then V group), f16 queries, mma.sync QK^T / PV per warp, the 8 warps'
// partials merged lane-major in shared memory, then pushed per query head to that head's owner rank (rank h)
// with st.async; the owner merges the 8 rows, applies RMSNorm x sigmoid(gate) and writes the output.
// Layer port: qkv is the FP32 accumulator (row stride W), rounded to BF16 as SGLang's BF16 qkv; the gathers
// run before the PDL wait.
#ifndef D1B
#define D1B 1
#endif
#ifndef D1BMB
#define D1BMB 3  // D1B CTAs per SM the registers allow
#endif
DEVI float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
template <bool PS1 = false>
__global__ void __launch_bounds__(256, D1BMB) attn_d1b_kernel(
    const float* __restrict__ qkv, const int64_t* __restrict__ positions,
    const int64_t* __restrict__ cache_loc, uint8_t* __restrict__ k_cache, uint8_t* __restrict__ v_cache,
    const int* __restrict__ page_table, const int* __restrict__ cache_seqlens, const float* __restrict__ k_scale,
    const float* __restrict__ v_scale, __nv_bfloat16* __restrict__ out, int Hq, int Hkv, int ps, int maxp,
    int window, float theta, float scale_log2_base, int W) {
  if constexpr (PS1) ps = 1;  // page size 1 at compile time (measured faster on D1B in attention-decode)
  constexpr int CL = 8, KPC = 256, NW = 8;
  __shared__ __align__(16) uint8_t sK[KPC * 64];
  __shared__ __align__(16) uint8_t sV[KPC * 64];
  __shared__ __align__(16) uint16_t sQ[8 * 64];   // f16 queries [head][dim]
  __shared__ __align__(16) float rO[CL * 64];      // owner: every rank's normalized row
  __shared__ __align__(8) float2 rML[CL];          // owner: every rank's (max, sum)
  __shared__ float2 s_csn[32];
  __shared__ __align__(16) float sM[64];
  __shared__ __align__(16) float sL[64];  // [head][warp]
  __shared__ __align__(8) uint64_t mbar;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rank = cluster_rank();
  const int b = blockIdx.x / CL, kh = blockIdx.y;
  const float* xrow = qkv + (int64_t)b * W;
  const int cs = cache_seqlens[b];
  if (warp == 1 && lane < 2) {
    // touch both ends of the request's page-table row, so its address translation is in flight with cs
    uint32_t d;
    asm volatile("ld.global.nc.b32 %0, [%1];\n" : "=r"(d) : "l"(page_table + (int64_t)b * maxp + (lane ? maxp - 1 : 0)));
  }
  const float ksc = k_scale[0], vsc = v_scale[0];
  if (tid == 0) {
    mbar_init(&mbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
  if (SL1_TRIG) pdl_launch();
  const int p0 = cs - 1;
  const int nk = p0 - max(0, p0 - window + 1) + 1;  // keys p0, p0 - 1, .. (key index i is p0 - i)
  if (tid == 0)
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(smem_u32(&mbar)), "r"(CL * 264) : "memory");

  const int g = lane >> 2, t4 = lane & 3;
  const float sl2 = scale_log2_base * ksc;
  const int base = rank * KPC;  // the host keeps the window within CL chunks
  const bool qwarp = warp == 4 || warp == 5;
  const int qt = tid - 128;
  if (qwarp && theta > 0.f && qt < 32) {
    const float pos = (float)positions[b];
    const float inv = rope_inv(theta, lane);
    float sn, cn;
    rope_sc(pos * inv, &sn, &cn);
    s_csn[lane] = make_float2(cn, sn);
  }
  {
    // gather, coalesced: warp w's 32 rows (keys base + 32 w + r), four lanes per 64-B row (lane: row
    // (lane >> 2) + 8 j, chunk lane & 3), page-table entry r loaded by lane r and shuffled
    const int ib = base + 32 * warp;
    int eo = 0;
    {
      const int io = ib + lane;
      if (io < nk && io > 0) {
        const int kp = p0 - io;
        eo = ps == 1 ? __ldg(page_table + (int64_t)b * maxp + kp)
                     : __ldg(page_table + (int64_t)b * maxp + kp / ps) * ps + kp % ps;
      }
    }
    const int c = lane & 3;
    int ej[4];
#pragma unroll
    for (int j = 0; j < 4; j++) ej[j] = __shfl_sync(0xffffffffu, eo, (lane >> 2) + 8 * j);
#pragma unroll
    for (int kv = 0; kv < 2; kv++) {
      const uint8_t* src = kv ? v_cache : k_cache;
      const uint32_t dst = smem_u32(kv ? sV : sK);
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int r = 32 * warp + (lane >> 2) + 8 * j, i = base + r;
        const uint32_t d = dst + r * 64 + 16 * c;
        if (i < nk) {
          if (i > 0)
            asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(d),
                         "l"(src + ((int64_t)ej[j] * Hkv + kh) * 64 + 16 * c) : "memory");
        } else {
          asm volatile("st.shared.v4.b32 [%0], {%1, %1, %1, %1};\n" :: "r"(d), "r"(0) : "memory");
        }
      }
      cp_commit();  // K, then V
    }
  }
  // The qkv accumulator comes from the GEMV just before (PDL): everything above is independent of it.
  pdl_wait();
  float sg0 = 0.f, sg1 = 0.f;
  if (warp == 0) {  // sigmoid(gate) of this rank's head (rank h owns query head kh * 8 + h)
    const float2 g2 = __ldg(reinterpret_cast<const float2*>(xrow + (Hq + 2 * Hkv) * 64 + (kh * 8 + rank) * 64 + 2 * lane));
    sg0 = __fdividef(1.f, 1.f + __expf(-g2.x));
    sg1 = __fdividef(1.f, 1.f + __expf(-g2.y));
  }
  if (qwarp) {
    const int sub = qt & 7;
    const float4 xa = __ldg(reinterpret_cast<const float4*>(xrow + kh * 512 + 8 * qt));
    const float4 xb = __ldg(reinterpret_cast<const float4*>(xrow + kh * 512 + 8 * qt + 4));
    float y[8] = {bf16r(xa.x), bf16r(xa.y), bf16r(xa.z), bf16r(xa.w), bf16r(xb.x), bf16r(xb.y), bf16r(xb.z), bf16r(xb.w)};
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 8; j++) ss += y[j] * y[j];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float r = rsqrtf(ss / 64.f + 1e-5f);
    bar_named(1, 64);  // the RoPE angles
    uint32_t pk[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      float a = y[2 * j] * r, c = y[2 * j + 1] * r;
      if (theta > 0.f) {
        const float2 csn = s_csn[4 * sub + j];
        const float a2 = a * csn.x - c * csn.y;
        c = a * csn.y + c * csn.x;
        a = a2;
      }
      pk[j] = pack_f16(a, c);
    }
    *reinterpret_cast<uint4*>(sQ + 8 * qt) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
    if (rank == 0) {
      // warp 4: the new key (RMSNorm, RoPE), warp 5: the new value; into the cache and into slot 0
      const int64_t off = (cache_loc[b] * Hkv + kh) * 64 + 2 * lane;
      const float2 x2 = __ldg(reinterpret_cast<const float2*>(xrow + (warp == 4 ? Hq + kh : Hq + Hkv + kh) * 64 + 2 * lane));
      float2 yv = make_float2(bf16r(x2.x), bf16r(x2.y));
      __nv_fp8x2_storage_t p8;
      if (warp == 4) {
        const float rk = rsqrtf(warp_sum(yv.x * yv.x + yv.y * yv.y) / 64.f + 1e-5f);
        yv.x *= rk;
        yv.y *= rk;
        if (theta > 0.f) {
          const float2 csn = s_csn[lane];
          yv = make_float2(yv.x * csn.x - yv.y * csn.y, yv.x * csn.y + yv.y * csn.x);
        }
        const float iks = __fdividef(1.f, ksc);
        p8 = __nv_cvt_float2_to_fp8x2(make_float2(yv.x * iks, yv.y * iks), __NV_SATFINITE, __NV_E4M3);
        *reinterpret_cast<__nv_fp8x2_storage_t*>(k_cache + off) = p8;
        *reinterpret_cast<__nv_fp8x2_storage_t*>(sK + 2 * lane) = p8;
      } else {
        const float ivs = __fdividef(1.f, vsc);
        p8 = __nv_cvt_float2_to_fp8x2(make_float2(yv.x * ivs, yv.y * ivs), __NV_SATFINITE, __NV_E4M3);
        *reinterpret_cast<__nv_fp8x2_storage_t*>(v_cache + off) = p8;
        *reinterpret_cast<__nv_fp8x2_storage_t*>(sV + 2 * lane) = p8;
      }
    }
  }
  cp_wait<1>();  // this thread's K rows
  __syncthreads();
  {
    // ---- this warp's 32 keys: 32 w + 8 nt + 2 t4 + e
    uint32_t qa[8];
    {
      const uint4 q0 = *reinterpret_cast<const uint4*>(sQ + g * 64 + 16 * t4);
      const uint4 q1 = *reinterpret_cast<const uint4*>(sQ + g * 64 + 16 * t4 + 8);
      qa[0] = q0.x; qa[1] = q0.y; qa[2] = q0.z; qa[3] = q0.w;
      qa[4] = q1.x; qa[5] = q1.y; qa[6] = q1.z; qa[7] = q1.w;
    }
    float S[4][2];
#pragma unroll
    for (int nt = 0; nt < 4; nt++) {
      const uint4 kr = *reinterpret_cast<const uint4*>(sK + (32 * warp + 8 * nt + g) * 64 + 16 * t4);
      const uint32_t kw[4] = {kr.x, kr.y, kr.z, kr.w};
      float acc[4][4];
#pragma unroll
      for (int ks = 0; ks < 4; ks++) {
        uint32_t b0, b1;
        e4m3x4_to_f16x4(kw[ks], b0, b1);
        const uint32_t a[4] = {qa[2 * ks], 0u, qa[2 * ks + 1], 0u};
        acc[ks][0] = acc[ks][1] = acc[ks][2] = acc[ks][3] = 0.f;
        mma_f16(acc[ks], a, b0, b1);
      }
      S[nt][0] = (acc[0][0] + acc[1][0]) + (acc[2][0] + acc[3][0]);
      S[nt][1] = (acc[0][1] + acc[1][1]) + (acc[2][1] + acc[3][1]);
    }
    float mx = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 4; nt++)
#pragma unroll
      for (int e = 0; e < 2; e++) {
        const int i = base + 32 * warp + 8 * nt + 2 * t4 + e;
        S[nt][e] = i < nk ? S[nt][e] * sl2 : -INFINITY;
        mx = fmaxf(mx, S[nt][e]);
      }
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    const float m_run = mx;
    const float bs = mx == -INFINITY ? 0.f : mx;
    uint32_t pb[4];
    float f[4];
#pragma unroll
    for (int nt = 0; nt < 4; nt++) {
      const float e0 = ex2(S[nt][0] - bs), e1 = ex2(S[nt][1] - bs);
      pb[nt] = pack_f16_rn(e0, e1);
      f[nt] = e0 + e1;
    }
    float l_run = (f[0] + f[1]) + (f[2] + f[3]);  // FP32, from the FP32 exponentials
    float O[4][4];  // O^T of heads 2 t4, 2 t4 + 1 (rows g, g + 8 = dims 8 g + 2 mt, + 1)
#pragma unroll
    for (int i = 0; i < 4; i++) O[i][0] = O[i][1] = O[i][2] = O[i][3] = 0.f;
    cp_wait<0>();  // this warp's V rows (rows 32 warp .. + 31, gathered by its own threads)
    __syncwarp();
#pragma unroll
    for (int c = 0; c < 2; c++) {
      const uint8_t* vr = sV + (32 * warp + 16 * c + 2 * t4) * 64 + 8 * g;
      const uint2 va = *reinterpret_cast<const uint2*>(vr), vb = *reinterpret_cast<const uint2*>(vr + 64);
      const uint2 vc = *reinterpret_cast<const uint2*>(vr + 512), vd = *reinterpret_cast<const uint2*>(vr + 576);
#pragma unroll
      for (int mt = 0; mt < 4; mt++) {
        const uint32_t xa = mt < 2 ? va.x : va.y, xb = mt < 2 ? vb.x : vb.y;
        const uint32_t xc = mt < 2 ? vc.x : vc.y, xd = mt < 2 ? vd.x : vd.y;
        const uint32_t sel = (mt & 1) ? 0x7362u : 0x5140u;
        uint32_t lo, hi, a[4];
        asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(lo) : "r"(xa), "r"(xb), "r"(sel));
        asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(hi) : "r"(xc), "r"(xd), "r"(sel));
        e4m3x4_to_f16x4(lo, a[0], a[1]);
        e4m3x4_to_f16x4(hi, a[2], a[3]);
        mma_f16(O[mt], a, pb[2 * c], pb[2 * c + 1]);
      }
    }

    // ---- the 8 warps' partials, merged lane-major: warp w's partial goes over its own sK rows 32 w ..,
    // which only it reads
    l_run += __shfl_xor_sync(0xffffffffu, l_run, 1);
    l_run += __shfl_xor_sync(0xffffffffu, l_run, 2);
    float4* so4 = reinterpret_cast<float4*>(sK);
    if (t4 == 0) {
      sM[g * NW + warp] = m_run;  // [head][warp]
      sL[g * NW + warp] = l_run;
    }
    // (slot lane ^ m-tile: conflict-free for this store and for the head-major read below)
#pragma unroll
    for (int mt = 0; mt < 4; mt++) so4[(warp * 4 + mt) * 32 + (lane ^ mt)] = make_float4(O[mt][0], O[mt][1], O[mt][2], O[mt][3]);
    bar_named(2, 32 * NW);
    if (warp >= 4) return;
    // warp W merges heads 2W, 2W + 1; lane l takes dims 2 l, 2 l + 1 (m-tile l & 3, row group l >> 2), so each
    // warp's pushes to an owner are one contiguous 256-B row
    const int hW = 2 * warp, mtl = lane & 3, gl = lane >> 2;
    float4 v[NW];
#pragma unroll
    for (int w = 0; w < NW; w++) v[w] = so4[(w * 4 + mtl) * 32 + ((gl * 4 + warp) ^ mtl)];
    float rM[2], rl[2], r0[2], r1[2];
#pragma unroll
    for (int e = 0; e < 2; e++) {
      const int h = hW + e;
      float mw[NW], lw[NW];
#pragma unroll
      for (int q = 0; q < NW / 4; q++) {
        const float4 m4 = *reinterpret_cast<const float4*>(sM + h * NW + 4 * q);
        const float4 l4 = *reinterpret_cast<const float4*>(sL + h * NW + 4 * q);
        mw[4 * q] = m4.x; mw[4 * q + 1] = m4.y; mw[4 * q + 2] = m4.z; mw[4 * q + 3] = m4.w;
        lw[4 * q] = l4.x; lw[4 * q + 1] = l4.y; lw[4 * q + 2] = l4.z; lw[4 * q + 3] = l4.w;
      }
      float M = mw[0];
#pragma unroll
      for (int w = 1; w < NW; w++) M = fmaxf(M, mw[w]);
      const float bm = M == -INFINITY ? 0.f : M;
      float l = 0.f, lo = 0.f, hi = 0.f;
#pragma unroll
      for (int w = 0; w < NW; w++) {
        const float f = ex2(mw[w] - bm);
        l = fmaf(lw[w], f, l);
        lo = fmaf(e ? v[w].y : v[w].x, f, lo);
        hi = fmaf(e ? v[w].w : v[w].z, f, hi);
      }
      const float il = l > 0.f ? __fdividef(1.f, l) : 0.f;
      rM[e] = M; rl[e] = l; r0[e] = lo * il; r1[e] = hi * il;
    }
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");  // every rank has started
#pragma unroll
    for (int e = 0; e < 2; e++) {
      const int h = hW + e;
      const uint32_t mb = mapa_nv(smem_u32(&mbar), h);
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
                   :: "r"(mapa_nv(smem_u32(rO + rank * 64 + 2 * lane), h)), "f"(r0[e]), "f"(r1[e]), "r"(mb) : "memory");
      if (lane == 0)
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
                     :: "r"(mapa_nv(smem_u32(rML + rank), h)), "f"(rM[e]), "f"(rl[e]), "r"(mb) : "memory");
    }
  }
  if (warp != 0) return;
  mbar_wait(&mbar, 0);
  // the owner's merge as trees (4 independent chains), not one dependent chain of CL steps
  float2 ml[CL], vv[CL];
#pragma unroll
  for (int c = 0; c < CL; c++) {
    ml[c] = rML[c];
    vv[c] = *reinterpret_cast<const float2*>(rO + c * 64 + 2 * lane);
  }
  float mq[4] = {ml[0].x, ml[1].x, ml[2].x, ml[3].x};
#pragma unroll
  for (int c = 4; c < CL; c++) mq[c & 3] = fmaxf(mq[c & 3], ml[c].x);
  const float M = fmaxf(fmaxf(mq[0], mq[1]), fmaxf(mq[2], mq[3]));
  float lq[4] = {0.f, 0.f, 0.f, 0.f}, xq[4] = {0.f, 0.f, 0.f, 0.f}, yq[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int c = 0; c < CL; c++) {
    const float f = ml[c].y * ex2(ml[c].x - M);
    lq[c & 3] += f;
    xq[c & 3] = fmaf(vv[c].x, f, xq[c & 3]);
    yq[c & 3] = fmaf(vv[c].y, f, yq[c & 3]);
  }
  const float l = (lq[0] + lq[1]) + (lq[2] + lq[3]);
  float a0 = (xq[0] + xq[1]) + (xq[2] + xq[3]), a1 = (yq[0] + yq[1]) + (yq[2] + yq[3]);
  const float inv = __fdividef(vsc, l);
  a0 *= inv;
  a1 *= inv;
  const float rr = rsqrtf(warp_sum(a0 * a0 + a1 * a1) * (1.f / 64.f) + 1e-5f);
  *reinterpret_cast<__nv_bfloat162*>(out + ((int64_t)b * Hq + kh * 8 + rank) * 64 + 2 * lane) =
      __floats2bfloat162_rn(a0 * rr * sg0, a1 * rr * sg1);
}

static int d1b_clusters() {
  // one-head clusters of 8 attn_d1b CTAs that can be resident at once
  static int ncl = -1;
  if (ncl < 0) {
    cudaLaunchConfig_t c = {};
    c.gridDim = dim3(8 * 64);
    c.blockDim = dim3(256);
    c.dynamicSmemBytes = 0;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 8;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    c.attrs = at;
    c.numAttrs = 1;
    ncl = 0;
    cudaOccupancyMaxActiveClusters(&ncl, attn_d1b_kernel<>, &c);
  }
  return ncl;
}

static void run_d1b(int B, int Hkv, cudaStream_t stream, const float* qkv, const int64_t* pos,
                    const int64_t* loc, uint8_t* kc, uint8_t* vc, const int* pt, const int* csl, const float* ks,
                    const float* vs, __nv_bfloat16* out, int L, int Hq, int ps, int maxp, int window,
                    float theta, float sl2, int W) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(B * 8, Hkv);
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = 8;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = SL1_PDL ? 2 : 1;
  cudaLaunchKernelEx(&cfg, ps == 1 ? attn_d1b_kernel<true> : attn_d1b_kernel<false>, qkv, pos, loc, kc, vc, pt, csl, ks, vs, out, Hq, Hkv, ps, maxp, window, theta, sl2, W);
}

// ---------------------------------------------------------------------------------------------
// D1S (attention-decode 2fcf16d868fa's attn_d1_kernel<16, 128, FX>): sliding decode of few requests (B * Hkv <= 8).
// One cluster of CL one-KV-head CTAs per (request, KV head), 128 keys per CTA. Warps 0-3 load their 32 keys' K and
// V straight into the mma fragment registers (coalesced, four lanes per 64-B row; the window's page-table entries
// speculatively loaded beside cs), warps 4-5 build the f16 queries in registers (RMSNorm, RoPE), and on rank 0 warps
// 6-7 write the new k / v rows. QK^T and PV by mma.sync per warp; every partial is kept at the fixed reference 2^0
// (|logit| <= 72.25 scale_log2 <= 90 on the host's guard), so the merges are plain FP32 sums: the 4 warps' partials
// lane-major in shared memory, then each CTA pushes its FP32 rows and sums per query head to that head's owner rank
// with st.async; the owner sums CL rows, applies RMSNorm x sigmoid(gate) and writes the output.
// Layer port: qkv is the FP32 accumulator (row stride W), rounded to BF16 as SGLang's BF16 qkv, read after the PDL
// wait; the K / V loads run before it; the o-projection is released right after the wait (latency-bound launch).
#ifndef D1S
#define D1S 1
#endif
template <int CL, bool PS1 = false>
__global__ void __launch_bounds__(256, 1) attn_d1s_kernel(
    const float* __restrict__ qkv, const int64_t* __restrict__ positions,
    const int64_t* __restrict__ cache_loc, uint8_t* __restrict__ k_cache, uint8_t* __restrict__ v_cache,
    const int* __restrict__ page_table, const int* __restrict__ cache_seqlens, const float* __restrict__ k_scale,
    const float* __restrict__ v_scale, __nv_bfloat16* __restrict__ out, int Hq, int Hkv, int ps, int maxp,
    int window, float theta, float scale_log2_base, int W) {
  static_assert(CL >= 8 && CL % 4 == 0, "one owner rank per query head");
  pdl_launch();  // D1SEARLY 1: the o-projection launches now and streams its weights beside the GEMV
  if constexpr (PS1) ps = 1;
  constexpr int KPC = 128, NW = 4;  // keys per CTA, compute warps
  __shared__ __align__(16) uint8_t sK[64];             // the new key (rank 0, key 0)
  __shared__ __align__(16) uint8_t sV[64];             // the new value
  __shared__ __align__(16) float sO[NW * 4 * 32 * 4];  // [warp][m-tile][lane] float4
  __shared__ __align__(16) uint16_t sQ[8 * 64];        // f16 queries [head][dim]
  __shared__ __align__(16) float rO[CL * 64];          // owner: every rank's row at the reference 2^0
  __shared__ __align__(16) float rL[CL];               // owner: every rank's sum
  __shared__ __align__(16) float sF[8 * NW];           // [head][warp] factor 2^m of each warp's partial
  __shared__ __align__(16) float sLL[8 * NW * 4];      // [head][warp][t4] sums at the reference 2^0
  __shared__ __align__(8) uint64_t mbar;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rank = cluster_rank();
  const int b = blockIdx.x / CL, kh = blockIdx.y;
  const float* xrow = qkv + (int64_t)b * W;
  // the request's length first: the page-table reads and the loads hang on it
  const int cs = cache_seqlens[b];
  // the window's page-table entries loaded beside cs, speculating that the request fills its page-table row
  // (cs == maxp * ps; SGLang sizes the row to the batch's longest request); reloaded on a miss
  int eo_s = 0;
  const int p0s = maxp * ps - 1;
  if (warp < 4) {
    const int kp = p0s - (rank * KPC + 32 * warp + lane);
    if (kp >= 0) {
      const int* pa = page_table + (int64_t)b * maxp + (ps == 1 ? kp : kp / ps);
      asm volatile("ld.global.nc.b32 %0, [%1];\n" : "=r"(eo_s) : "l"(pa));
      if (ps != 1) eo_s = eo_s * ps + kp % ps;
    }
  }
  const bool owner = rank < 8;
  if (warp == 1 && lane < 2) {
    // touch both ends of the request's page-table row, so its address translation is in flight with cs
    uint32_t d;
    asm volatile("ld.global.nc.b32 %0, [%1];\n" : "=r"(d) : "l"(page_table + (int64_t)b * maxp + (lane ? maxp - 1 : 0)));
  }
  const float ksc = k_scale[0], vsc = v_scale[0];
  if (tid == 0) {
    mbar_init(&mbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
  const int p0 = cs - 1;
  const int nk = p0 - max(0, p0 - window + 1) + 1;  // keys p0, p0 - 1, .. (key index i is p0 - i)
  if (tid == 0 && owner)
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(smem_u32(&mbar)), "r"(CL * 260) : "memory");

  const int g = lane >> 2, t4 = lane & 3;
  const float sl2 = scale_log2_base * ksc;
  const int base = rank * KPC;  // the host keeps the window within CL chunks
  uint4 kq[4];  // K rows 32 w + g + 8 nt, bytes 16 t4 (the QK B fragment)
  uint2 vq[8];  // V rows 32 w + 16 c + 2 t4 + {0, 1, 8, 9}, bytes 8 g (the PV A fragment)
  float sg0 = 0.f, sg1 = 0.f;
  if (warp < 4) {
    // warp w's 32 rows, page-table entry r loaded by lane r and shuffled; the rows land in registers in the
    // fragments' layout (row 0 on rank 0 is the new token, from smem)
    int eo = 0;
    {
      const int io = base + 32 * warp + lane;
      if (io < nk && io > 0) {
        const int kp = p0 - io;
        if (p0 == p0s) eo = eo_s;
        else eo = ps == 1 ? __ldg(page_table + (int64_t)b * maxp + kp)
                          : __ldg(page_table + (int64_t)b * maxp + kp / ps) * ps + kp % ps;
      }
    }
    const int c = lane & 3;
    int ej[4], ev[8];
#pragma unroll
    for (int j = 0; j < 4; j++) ej[j] = __shfl_sync(0xffffffffu, eo, g + 8 * j);
#pragma unroll
    for (int q = 0; q < 8; q++) ev[q] = __shfl_sync(0xffffffffu, eo, 16 * (q >> 2) + 2 * t4 + (q & 1) + 8 * ((q >> 1) & 1));
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int i = base + 32 * warp + g + 8 * j;
      kq[j] = make_uint4(0u, 0u, 0u, 0u);
      if (i < nk && i > 0)
        asm volatile("ld.global.nc.L2::128B.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(kq[j].x), "=r"(kq[j].y), "=r"(kq[j].z), "=r"(kq[j].w)
                     : "l"(k_cache + ((int64_t)ej[j] * Hkv + kh) * 64 + 16 * c));
    }
#pragma unroll
    for (int q = 0; q < 8; q++) {
      const int i = base + 32 * warp + 16 * (q >> 2) + 2 * t4 + (q & 1) + 8 * ((q >> 1) & 1);
      vq[q] = make_uint2(0u, 0u);
      if (i < nk && i > 0)
        asm volatile("ld.global.nc.L2::128B.v2.u32 {%0, %1}, [%2];\n"
                     : "=r"(vq[q].x), "=r"(vq[q].y)
                     : "l"(v_cache + ((int64_t)ev[q] * Hkv + kh) * 64 + 8 * g));
    }
    // The qkv accumulator comes from the GEMV just before (PDL): everything above is independent of it.
    pdl_wait();
    if (owner && warp == 0) {  // sigmoid(gate) of this rank's head (rank h owns query head kh * 8 + h)
      const float2 g2 = __ldg(reinterpret_cast<const float2*>(xrow + (Hq + 2 * Hkv) * 64 + (kh * 8 + rank) * 64 + 2 * lane));
      sg0 = __fdividef(1.f, 1.f + __expf(-g2.x));
      sg1 = __fdividef(1.f, 1.f + __expf(-g2.y));
    }
  } else if (warp < 6) {
    // thread qt's 8 query dims straight into registers, its own 4 RoPE angles (lane l takes frequency l, thread
    // sub reads its 4 (4 sub + j) by shuffle)
    const int qt = tid - 128, sub = qt & 7;
    float cs4[4], sn4[4];
    if (theta > 0.f) {
      const float inv = rope_inv(theta, lane);
      float sl, cl;
      rope_sc((float)positions[b] * inv, &sl, &cl);
#pragma unroll
      for (int j = 0; j < 4; j++) {
        sn4[j] = __shfl_sync(0xffffffffu, sl, 4 * sub + j);
        cs4[j] = __shfl_sync(0xffffffffu, cl, 4 * sub + j);
      }
    }
    pdl_wait();
    const float4 xa = __ldg(reinterpret_cast<const float4*>(xrow + kh * 512 + 8 * qt));
    const float4 xb = __ldg(reinterpret_cast<const float4*>(xrow + kh * 512 + 8 * qt + 4));
    float y[8] = {bf16r(xa.x), bf16r(xa.y), bf16r(xa.z), bf16r(xa.w), bf16r(xb.x), bf16r(xb.y), bf16r(xb.z), bf16r(xb.w)};
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 8; j++) ss += y[j] * y[j];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float r = rsqrtf(ss / 64.f + 1e-5f);
    uint32_t pk[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      float a = y[2 * j] * r, c = y[2 * j + 1] * r;
      if (theta > 0.f) {
        const float a2 = a * cs4[j] - c * sn4[j];
        c = a * sn4[j] + c * cs4[j];
        a = a2;
      }
      pk[j] = pack_f16(a, c);
    }
    *reinterpret_cast<uint4*>(sQ + 8 * qt) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
  } else if (rank == 0) {
    // warp 6 the new key (RMSNorm, RoPE), warp 7 the new value, in parallel with the query prep
    const int64_t off = (cache_loc[b] * Hkv + kh) * 64 + 2 * lane;
    float sn = 0.f, cn = 1.f;
    if (warp == 6 && theta > 0.f) {
      const float inv = rope_inv(theta, lane);
      rope_sc((float)positions[b] * inv, &sn, &cn);
    }
    pdl_wait();
    const float2 x2 = __ldg(reinterpret_cast<const float2*>(xrow + (warp == 6 ? Hq + kh : Hq + Hkv + kh) * 64 + 2 * lane));
    float2 y = make_float2(bf16r(x2.x), bf16r(x2.y));
    __nv_fp8x2_storage_t pk;
    if (warp == 6) {
      const float rk = rsqrtf(warp_sum(y.x * y.x + y.y * y.y) / 64.f + 1e-5f);
      y.x *= rk;
      y.y *= rk;
      if (theta > 0.f) y = make_float2(y.x * cn - y.y * sn, y.x * sn + y.y * cn);
      const float iks = __fdividef(1.f, ksc);
      pk = __nv_cvt_float2_to_fp8x2(make_float2(y.x * iks, y.y * iks), __NV_SATFINITE, __NV_E4M3);
      *reinterpret_cast<__nv_fp8x2_storage_t*>(k_cache + off) = pk;
      *reinterpret_cast<__nv_fp8x2_storage_t*>(sK + 2 * lane) = pk;
    } else {
      const float ivs = __fdividef(1.f, vsc);
      pk = __nv_cvt_float2_to_fp8x2(make_float2(y.x * ivs, y.y * ivs), __NV_SATFINITE, __NV_E4M3);
      *reinterpret_cast<__nv_fp8x2_storage_t*>(v_cache + off) = pk;
      *reinterpret_cast<__nv_fp8x2_storage_t*>(sV + 2 * lane) = pk;
    }
  }
  __syncthreads();
  // warps 0-3 take 32 keys each (warps 4-7 are done); the four partials merge through a lane-major
  // [warp][m-tile][lane] float4 layout, and each thread pushes its merged dim pair of two heads to their owner ranks
  if (warp >= NW) return;
  // ---- this warp's 32 keys: 32 w + 8 nt + 2 t4 + e
  uint32_t qa[8];
  {
    const uint4 q0 = *reinterpret_cast<const uint4*>(sQ + g * 64 + 16 * t4);
    const uint4 q1 = *reinterpret_cast<const uint4*>(sQ + g * 64 + 16 * t4 + 8);
    qa[0] = q0.x; qa[1] = q0.y; qa[2] = q0.z; qa[3] = q0.w;
    qa[4] = q1.x; qa[5] = q1.y; qa[6] = q1.z; qa[7] = q1.w;
  }
  float S[4][2];
  if (base + 32 * warp + g == 0) kq[0] = *reinterpret_cast<const uint4*>(sK + 16 * t4);      // the new key
  if (base + 32 * warp + 2 * t4 == 0) vq[0] = *reinterpret_cast<const uint2*>(sV + 8 * g);  // the new value
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    const uint32_t kw[4] = {kq[nt].x, kq[nt].y, kq[nt].z, kq[nt].w};
    float acc[4][4];
#pragma unroll
    for (int ks = 0; ks < 4; ks++) {
      uint32_t b0, b1;
      e4m3x4_to_f16x4(kw[ks], b0, b1);
      const uint32_t a[4] = {qa[2 * ks], 0u, qa[2 * ks + 1], 0u};
      acc[ks][0] = acc[ks][1] = acc[ks][2] = acc[ks][3] = 0.f;
      mma_f16(acc[ks], a, b0, b1);
    }
    S[nt][0] = (acc[0][0] + acc[1][0]) + (acc[2][0] + acc[3][0]);
    S[nt][1] = (acc[0][1] + acc[1][1]) + (acc[2][1] + acc[3][1]);
  }
  float mx = -INFINITY;
#pragma unroll
  for (int nt = 0; nt < 4; nt++)
#pragma unroll
    for (int e = 0; e < 2; e++) {
      const int i = base + 32 * warp + 8 * nt + 2 * t4 + e;
      S[nt][e] = i < nk ? S[nt][e] * sl2 : -INFINITY;
      mx = fmaxf(mx, S[nt][e]);
    }
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
  const float m_run = mx;
  const float bs = mx == -INFINITY ? 0.f : mx;
  uint32_t pb[4];
  float fb[4];
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    const float e0 = ex2(S[nt][0] - bs), e1 = ex2(S[nt][1] - bs);
    pb[nt] = pack_f16_rn(e0, e1);
    fb[nt] = e0 + e1;
  }
  const float l_run = (fb[0] + fb[1]) + (fb[2] + fb[3]);
  float O[4][4];  // O^T of heads 2 t4, 2 t4 + 1 (rows g, g + 8 = dims 8 g + 2 mt, + 1)
#pragma unroll
  for (int i = 0; i < 4; i++) O[i][0] = O[i][1] = O[i][2] = O[i][3] = 0.f;
#pragma unroll
  for (int c = 0; c < 2; c++) {
    const uint2 va = vq[4 * c], vb = vq[4 * c + 1], vc = vq[4 * c + 2], vd = vq[4 * c + 3];
#pragma unroll
    for (int mt = 0; mt < 4; mt++) {
      const uint32_t xa = mt < 2 ? va.x : va.y, xb = mt < 2 ? vb.x : vb.y;
      const uint32_t xc = mt < 2 ? vc.x : vc.y, xd = mt < 2 ? vd.x : vd.y;
      const uint32_t sel = (mt & 1) ? 0x7362u : 0x5140u;
      uint32_t lo, hi, a[4];
      asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(lo) : "r"(xa), "r"(xb), "r"(sel));
      asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(hi) : "r"(xc), "r"(xd), "r"(sel));
      e4m3x4_to_f16x4(lo, a[0], a[1]);
      e4m3x4_to_f16x4(hi, a[2], a[3]);
      mma_f16(O[mt], a, pb[2 * c], pb[2 * c + 1]);
    }
  }
  // ---- the 4 warps' partials, merged lane-major: each lane's sum at the reference 2^0 and each warp's factor go
  // to smem as they are; the merge sums the 16 lane sums of a head and scales each warp's O by its factor
  {
    const float fg = m_run == -INFINITY ? 0.f : ex2(m_run);
    sLL[(g * NW + warp) * 4 + t4] = l_run * fg;
    if (t4 == 0) sF[g * NW + warp] = fg;
  }
  float4* so4 = reinterpret_cast<float4*>(sO);
  // (slot lane ^ m-tile: conflict-free for this store and for the head-major read below)
#pragma unroll
  for (int mt = 0; mt < 4; mt++) so4[(warp * 4 + mt) * 32 + (lane ^ mt)] = make_float4(O[mt][0], O[mt][1], O[mt][2], O[mt][3]);
  bar_named(2, 32 * NW);
  // warp W merges heads 2W, 2W + 1; lane l takes dims 2 l, 2 l + 1 (m-tile l & 3, row group l >> 2), so each
  // warp's pushes to an owner are one contiguous 256-B row
  const int hW = 2 * warp, mtl = lane & 3, gl = lane >> 2;
  float4 v[NW];
#pragma unroll
  for (int w = 0; w < NW; w++) v[w] = so4[(w * 4 + mtl) * 32 + ((gl * 4 + warp) ^ mtl)];
  float rl[2], r0[2], r1[2];
#pragma unroll
  for (int e = 0; e < 2; e++) {
    const int h = hW + e;
    const float4 f4 = *reinterpret_cast<const float4*>(sF + h * 4);
    const float4 la = *reinterpret_cast<const float4*>(sLL + h * 16), lb = *reinterpret_cast<const float4*>(sLL + h * 16 + 4);
    const float4 lc = *reinterpret_cast<const float4*>(sLL + h * 16 + 8), ld = *reinterpret_cast<const float4*>(sLL + h * 16 + 12);
    rl[e] = (((la.x + la.y) + (la.z + la.w)) + ((lb.x + lb.y) + (lb.z + lb.w))) +
            (((lc.x + lc.y) + (lc.z + lc.w)) + ((ld.x + ld.y) + (ld.z + ld.w)));
    const float fw[4] = {f4.x, f4.y, f4.z, f4.w};
    r0[e] = e ? fmaf(v[0].y, fw[0], fmaf(v[1].y, fw[1], fmaf(v[2].y, fw[2], v[3].y * fw[3])))
              : fmaf(v[0].x, fw[0], fmaf(v[1].x, fw[1], fmaf(v[2].x, fw[2], v[3].x * fw[3])));
    r1[e] = e ? fmaf(v[0].w, fw[0], fmaf(v[1].w, fw[1], fmaf(v[2].w, fw[2], v[3].w * fw[3])))
              : fmaf(v[0].z, fw[0], fmaf(v[1].z, fw[1], fmaf(v[2].z, fw[2], v[3].z * fw[3])));
  }
  asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");  // every rank has started
#pragma unroll
  for (int e = 0; e < 2; e++) {
    const int h = hW + e;
    const uint32_t mb = mapa_nv(smem_u32(&mbar), h);
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
                 :: "r"(mapa_nv(smem_u32(rO + rank * 64 + 2 * lane), h)), "f"(r0[e]), "f"(r1[e]), "r"(mb) : "memory");
    if (lane == 0)
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];\n"
                   :: "r"(mapa_nv(smem_u32(rL + rank), h)), "r"(__float_as_uint(rl[e])), "r"(mb) : "memory");
  }
  if (!owner || warp != 0) return;
  mbar_wait(&mbar, 0);
  // the owner's merge as trees (4 independent chains): the ranks' rows at the reference 2^0 are plain sums
  float lq[4] = {0.f, 0.f, 0.f, 0.f}, xq[4] = {0.f, 0.f, 0.f, 0.f}, yq[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int c = 0; c < CL / 4; c++) {
    const float4 l4 = *reinterpret_cast<const float4*>(rL + 4 * c);
    lq[0] += l4.x; lq[1] += l4.y; lq[2] += l4.z; lq[3] += l4.w;
  }
#pragma unroll
  for (int c = 0; c < CL; c++) {
    const float2 vv = *reinterpret_cast<const float2*>(rO + c * 64 + 2 * lane);
    xq[c & 3] += vv.x;
    yq[c & 3] += vv.y;
  }
  const float l = (lq[0] + lq[1]) + (lq[2] + lq[3]);
  float a0 = (xq[0] + xq[1]) + (xq[2] + xq[3]), a1 = (yq[0] + yq[1]) + (yq[2] + yq[3]);
  const float inv = __fdividef(vsc, l);
  a0 *= inv;
  a1 *= inv;
  const float rr = rsqrtf(warp_sum(a0 * a0 + a1 * a1) * (1.f / 64.f) + 1e-5f);
  *reinterpret_cast<__nv_bfloat162*>(out + ((int64_t)b * Hq + kh * 8 + rank) * 64 + 2 * lane) =
      __floats2bfloat162_rn(a0 * rr * sg0, a1 * rr * sg1);
}

template <int CL>
static void run_d1s(int B, int Hkv, cudaStream_t stream, const float* qkv, const int64_t* pos,
                    const int64_t* loc, uint8_t* kc, uint8_t* vc, const int* pt, const int* csl, const float* ks,
                    const float* vs, __nv_bfloat16* out, int L, int Hq, int ps, int maxp, int window,
                    float theta, float sl2, int W) {
  auto k1 = attn_d1s_kernel<CL, true>;
  auto kn = attn_d1s_kernel<CL, false>;
  static bool init = false;
  if (!init) {
    if (CL > 8) {
      cudaFuncSetAttribute(k1, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
      cudaFuncSetAttribute(kn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    }
    init = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(B * CL, Hkv);
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = CL;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = SL1_PDL ? 2 : 1;
  cudaLaunchKernelEx(&cfg, ps == 1 ? k1 : kn, qkv, pos, loc, kc, vc, pt, csl, ks, vs, out, Hq, Hkv, ps, maxp, window, theta, sl2, W);
}

// ---------------------------------------------------------------------------------------------
template <typename K, typename... Args>
static void launch(K kernel, dim3 grid, dim3 block, size_t smem, cudaStream_t stream, bool pdl, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  cudaLaunchKernelEx(&cfg, kernel, args...);
}

// a cluster of CL CTAs along x, dependent launch (the combine's cluster split)
template <int CL, typename K, typename... Args>
static void launch_cl(K kernel, dim3 grid, dim3 block, cudaStream_t stream, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = CL;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 2;
  cudaLaunchKernelEx(&cfg, kernel, args...);
}

template <int MT, int MTH, int TS, int STAGES>
static void run_attn(int NC, int HP, cudaStream_t stream, const uint8_t* q8, const uint8_t* kc, const uint8_t* vc,
                     const int* pt, const int* csl, const float* ks, float* po, float2* pml, int B, int L, int Hq,
                     int Hkv, int ps, int maxp, int window, float sl2) {
  constexpr int NW = 2 * (MTH / MT) * TS;
  constexpr int NACC = MT * 32 + MT * 4;
  size_t smem = STAGES * 16384 + (TS > 1 ? NW / TS : 0) * NACC * 32 * 4 + 2 * STAGES * 64 * 4;
  auto kern = attn_kernel<MT, MTH, TS, STAGES>;
  launch(kern, dim3(NC, HP), dim3(NW * 32), smem, stream, true, q8, kc, vc, pt, csl, ks, po, pml, B, L, Hq, Hkv, ps,
         maxp, window, NC, sl2);
}

// CTAs of this attention kernel that fit on the GPU at once (one full wave).
template <int MT, int MTH, int TS, int STAGES>
static int attn_wave() {
  static int wave = 0;
  if (!wave) {
    constexpr int NW = 2 * (MTH / MT) * TS;
    constexpr int NACC = MT * 32 + MT * 4;
    size_t smem = STAGES * 16384 + (TS > 1 ? NW / TS : 0) * NACC * 32 * 4 + 2 * STAGES * 64 * 4;
    auto kern = attn_kernel<MT, MTH, TS, STAGES>;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    int occ = 0, dev = 0, sms = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kern, NW * 32, smem);
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    wave = max(1, occ) * sms;
  }
  return wave;
}

template <int TS, int STAGES>
static size_t dec_smem() { return STAGES * 16384 + 2 * (TS - 1) * 20 * 32 * 4 + 2 * STAGES * 64 * 4; }

template <int TS, int STAGES>
static int dec_wave() {
  static int wave = 0;
  if (!wave) {
    auto kern = attn_dec_kernel<TS, STAGES, 0>;
    const size_t smem = dec_smem<TS, STAGES>();
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    int occ = 0, dev = 0, sms = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kern, 2 * TS * 32, smem);
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    wave = max(1, occ) * sms;
  }
  return wave;
}

// sliding decode: one cluster of CLU CTAs per request and KV-head pair, launched with PDL after the prologue
template <int TS, int STAGES, int CLU>
static void run_dec_cl(int B, int HP, cudaStream_t stream, const uint8_t* q8, const uint8_t* kc, const uint8_t* vc,
                       const int* pt, const int* csl, const float* ks, int L, int Hq, int Hkv, int ps, int maxp,
                       int window, float sl2, const float* qkv, const float* vs, __nv_bfloat16* out, int W) {
  auto kern = attn_dec_kernel<TS, STAGES, CLU>;
  const size_t smem = dec_smem<TS, STAGES>();
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    if (CLU > 8) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    init = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(B * CLU, HP);
  cfg.blockDim = dim3(2 * TS * 32);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = CLU;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 2;
  cudaLaunchKernelEx(&cfg, kern, q8, kc, vc, pt, csl, ks, (float*)nullptr, (float2*)nullptr, B, L, Hq, Hkv, ps, maxp,
                     window, B * CLU, sl2, qkv, vs, out, W, (const int64_t*)nullptr);
}

template <int TS, int STAGES>
static void dec_fuse_init() {
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(attn_dec_kernel<TS, STAGES, 0, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         (int)dec_smem<TS, STAGES>());
    cudaFuncSetAttribute(attn_dec_kernel<TS, STAGES, 0, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         (int)dec_smem<TS, STAGES>());
    cudaFuncSetAttribute(attn_dec_kernel<TS, STAGES, 0, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         (int)dec_smem<TS, STAGES>());
    init = true;
  }
}

static int num_sms() {
  static int sms = 0;
  if (!sms) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  }
  return sms;
}

torch::Tensor forward(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor cache_seqlens,
                      torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
                      torch::Tensor page_table, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t ps,
                      int64_t window, double theta, double scale_log2, int64_t NC, int64_t big, torch::Tensor zacc) {
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  TORCH_CHECK(qkv.scalar_type() == torch::kFloat32 && qkv.stride(1) == 1);
  const int W = (int)qkv.stride(0);
  auto opts_u8 = torch::TensorOptions().dtype(torch::kUInt8).device(qkv.device());
  auto opts_f = torch::TensorOptions().dtype(torch::kFloat32).device(qkv.device());
  const int T = B * L;
  // Decode steps (L = 1) take the one-kernel path only while it can use the push merge (measured faster
  // than prologue + attn_dec up to 40 clusters, slower at 64 with the pull merge).
// (probed: 12 CTAs per cluster up to 16 clusters, then 7; 2-stage rings, deeper ones flood DRAM and
// delay some CTAs' page-table loads)
#ifndef SD2CL_S
#define SD2CL_S 12
#define SD2ST_S 2
#endif
#ifndef SD2CL_L
#define SD2CL_L 7
#define SD2ST_L 2
#endif
#ifndef SD2
#define SD2 1
#endif
  // Sliding decode steps: one cluster of two-KV-head CTAs per (request, head pair). Up to SD2TINY clusters
  // they are 16 CTAs each (in the layer x1.005-1.03 over sl1's one-head clusters at 1-8 requests), then
  // SD2CL_S up to 16 clusters and SD2CL_L past that.
#ifndef SD2TINY
#define SD2TINY 8
#endif
  // sliding decode of few requests (D1S): one cluster of 16 one-head CTAs x 128 keys per (request, KV head)
  if (D1S && big == 2 && L == 1 && window > 0 && window <= 128 * 16 && B * Hkv <= 8 && Hq == 8 * Hkv &&
      72.25 * scale_log2 <= 90.0) {
    auto out = torch::empty({B, L, Hq * 64}, qkv.options().dtype(torch::kBFloat16));
    run_d1s<16>((int)B, (int)Hkv, stream, (const float*)qkv.data_ptr(), positions.data_ptr<int64_t>(),
                cache_loc.data_ptr<int64_t>(), (uint8_t*)k_cache.data_ptr(), (uint8_t*)v_cache.data_ptr(),
                (const int*)page_table.data_ptr<int>(), (const int*)cache_seqlens.data_ptr<int>(), k_scale.data_ptr<float>(),
                v_scale.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr(), (int)L, (int)Hq, (int)ps,
                (int)page_table.size(1), (int)window, (float)theta, (float)scale_log2, W);
    return out;
  }
  // sliding decode of more requests (D1B): one cluster of 8 one-head CTAs x 256 keys per (request, KV head),
  // while every cluster is resident at once
  if (D1B && big == 2 && L == 1 && window > 0 && window <= 256 * 8 && B * Hkv > 8 && Hq == 8 * Hkv &&
      B * Hkv <= d1b_clusters()) {
    auto out = torch::empty({B, L, Hq * 64}, qkv.options().dtype(torch::kBFloat16));
    run_d1b((int)B, (int)Hkv, stream, (const float*)qkv.data_ptr(), positions.data_ptr<int64_t>(),
            cache_loc.data_ptr<int64_t>(), (uint8_t*)k_cache.data_ptr(), (uint8_t*)v_cache.data_ptr(),
            (const int*)page_table.data_ptr<int>(), (const int*)cache_seqlens.data_ptr<int>(), k_scale.data_ptr<float>(),
            v_scale.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr(), (int)L, (int)Hq, (int)ps,
            (int)page_table.size(1), (int)window, (float)theta, (float)scale_log2, W);
    return out;
  }
  if (SD2 && big == 2 && L == 1 && (B * Hkv > 16 || B * (Hkv / 2) <= SD2TINY)) {
    const int nclu = B * (Hkv / 2);
#define SD2ARGS                                                                                                   \
  (int)B, (int)Hkv, stream, (const float*)qkv.data_ptr(), positions.data_ptr<int64_t>(),                         \
      cache_loc.data_ptr<int64_t>(), (uint8_t*)k_cache.data_ptr(), (uint8_t*)v_cache.data_ptr(),                    \
      (const int*)page_table.data_ptr<int>(), (const int*)cache_seqlens.data_ptr<int>(), k_scale.data_ptr<float>(), \
      v_scale.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr(), (int)L, (int)Hq, (int)ps,                          \
      (int)page_table.size(1), (int)window, (float)theta, (float)scale_log2, W
    if (nclu <= SD2TINY && nclu <= sd2_clusters<16, SD2ST_S>()) {
      auto out = torch::empty({B, L, Hq * 64}, qkv.options().dtype(torch::kBFloat16));
      run_sd2<16, SD2ST_S>(SD2ARGS);
      return out;
    }
    if (nclu <= 16 && nclu <= sd2_clusters<SD2CL_S, SD2ST_S>()) {
      auto out = torch::empty({B, L, Hq * 64}, qkv.options().dtype(torch::kBFloat16));
      run_sd2<SD2CL_S, SD2ST_S>(SD2ARGS);
      return out;
    }
    if (nclu > 16 && nclu <= sd2_clusters<SD2CL_L, SD2ST_L>()) {
      auto out = torch::empty({B, L, Hq * 64}, qkv.options().dtype(torch::kBFloat16));
      run_sd2<SD2CL_L, SD2ST_L>(SD2ARGS);
      return out;
    }
  }
  if (big == 2 && (L > 1 || (B * Hkv <= 16 && B * Hkv <= sl1_clusters<16, 3, true>()) ||
                   B * Hkv <= sl1_clusters<7, 2, true>())) {
    // sliding-window verify block: one cluster of one-KV-head CTAs per (request, KV head), as large as
    // keeps every cluster resident at once
    auto out = torch::empty({B, L, Hq * 64}, qkv.options().dtype(torch::kBFloat16));
#define SL1ARGS                                                                                                   \
  (int)B, (int)Hkv, stream, (const float*)qkv.data_ptr(), positions.data_ptr<int64_t>(),                         \
      cache_loc.data_ptr<int64_t>(), (uint8_t*)k_cache.data_ptr(), (uint8_t*)v_cache.data_ptr(),                    \
      (const int*)page_table.data_ptr<int>(), (const int*)cache_seqlens.data_ptr<int>(), k_scale.data_ptr<float>(), \
      v_scale.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr(), (int)L, (int)Hq, (int)ps,                          \
      (int)page_table.size(1), (int)window, (float)theta, (float)scale_log2, W
    // 16 CTAs per cluster while there are few clusters; past that, 7 (measured better than 8 or 12 at
    // 32-64 clusters: every CTA repeats the query prep, so more CTAs per SM cost more than shorter walks save)
    const int nclu = B * Hkv;
    // (a 2-tile ring measured faster than 3 with 7 CTAs per cluster, slower with 16 or 4)
    // The push merge needs ~17-19 KB more shared memory per CTA, so it is used while the clusters still fit.
    // (a single request's verify block takes the 7-CTA clusters: x1.017 at q_len 8, x0.996 at q_len 5, while
    // from 2 requests on 16-CTA clusters stay faster, x0.987-0.998 for 7 at 2-8 requests)
    // verify blocks of few requests: WS2 while each rank has at most the two tiles it gathers at once
    if (SL1WS2 && L > 1 && L <= 8 && (SL1WS2 > 1 || B == 1) && (window + 62) / 64 <= 2 * 16 && nclu <= 16 &&
        nclu <= sl1_clusters<16, 2, true, 2, true>())
      run_sl1<16, 2, true, 2, true>(SL1ARGS);
    else if ((L == 1 || B > 1) && nclu <= 16 && nclu <= sl1_clusters<16, 3, true>()) run_sl1<16, 3, true>(SL1ARGS);
    // a single request's verify block: 16-CTA clusters (2 tiles each), the new rows prepared off rank 0 (DW), which
    // was the critical rank (v1 sliding x1.02 over <7, 2, true> without DW)
    else if (SL1DW16 && nclu <= DW_MAX_CLUSTERS && nclu <= sl1_clusters<16, 2, true>()) run_sl1<16, 2, true>(SL1ARGS);
    // verify blocks of 32-64 clusters: 8-CTA clusters, 32 tiles split 4 per rank (7 left ranks with 5)
    else if (L > 1 && nclu > 32 && nclu <= sl1_clusters<8, 2, true, 1>()) run_sl1<8, 2, true, 1>(SL1ARGS);
    else if (L > 1 && nclu > 16 && nclu <= sl1_clusters<8, 2, true, 2>()) run_sl1<8, 2, true, 2>(SL1ARGS);
    else if (nclu <= sl1_clusters<7, 2, true>()) run_sl1<7, 2, true>(SL1ARGS);
    else if (nclu <= sl1_clusters<7, 2, true, 1>()) run_sl1<7, 2, true, 1>(SL1ARGS);
    else if (nclu <= sl1_clusters<7, 2, false>()) run_sl1<7, 2, false>(SL1ARGS);
    else if (nclu <= sl1_clusters<6, 2, false>()) run_sl1<6, 2, false>(SL1ARGS);
    else run_sl1<4, 3, false>(SL1ARGS);
    return out;
  }
  const int MTH = (8 * L + 15) / 16;
  // Verify blocks (64 rows per KV head) with much work per CTA take the wgmma kernel.
#ifndef WGALL
#define WGALL 0
#endif
  const bool wgk = L >= 5 && (L < 8 || big || WGALL);
  // Full-layer verify blocks on page size 1 take the warp-specialized kernel (it loses on sliding windows).
#ifndef REDM
#define REDM 1
#endif
#ifndef WSDEC
#define WSDEC 1
#endif
  // WSDEC (attention-decode fbb7512f62ee): batched full-layer decode steps (page 1) take the warp-specialized
  // kernel too, with REDM's additive merge (its D1 instance skips the softmax of the padding rows); they need the
  // prologue (queries, new rows, accumulator zeroing) instead of the fused attn_dec
  const bool wsdec = WSDEC && WSK && L == 1 && ps == 1 && window == 0 && B > 1 && B <= 64 && Hq == 8 * Hkv &&
                     REDM && 72.25 * scale_log2 <= 90.0;
  const bool wsk = (WSK && wgk && ps == 1 && window == 0) || wsdec;
  const int RP = wsk ? 128 : wgk ? 64 : MTH * 16;
  const int HP = Hkv / 2;
  // Verify blocks with much work per CTA use whole-tile warps (TS=1: more independent mma per warp, 2 CTAs/SM);
  // small ones keep tiles split over two warps (TS=2) for lower latency per tile.
  const bool wide = MTH == 4 && big;
  const bool dec = L == 1;
  // decode: the shallower ring (more CTAs per SM) only where the deeper one's wave would cap the grid
  const bool dec2 = dec && NC > dec_wave<DTS, DSTAGES>() / HP;
  const int wave = wsk ? attn_ws_wave<WSST, WSLAG>() : wgk ? attn_wg_wave<GSTAGES>() : dec2 ? dec_wave<DTS, DSTAGES_NC>() : dec ? dec_wave<DTS, DSTAGES>() : MTH == 1 ? attn_wave<1, 1, 2, DSTAGES>() : MTH == 2 ? attn_wave<2, 2, 2, VSTAGES>()
                   : wide ? attn_wave<2, 4, 1, WSTAGES>() : attn_wave<2, 4, 2, VSTAGES>();
#ifndef D1RND
#define D1RND 1
#endif
  // decode-1 full (FUSE): the CTA count rounded to the nearest whole number of CTAs per SM, so every SM gathers
  // the same share (313 -> 264: x1.01; the SMs with a third CTA set the time)
  // (only at two or more per SM: one per SM halves the gather in flight)
  if (D1RND && FUSEDEC && L == 1 && window == 0 && B == 1 && theta == 0.0) {
    const int64_t n = num_sms(), T = ((int64_t)page_table.size(1) * ps + 63) / 64;
    // past eight tiles per SM: three CTAs per SM. kq still holds about a third of the SMs when it triggers the
    // launch, so the first 2n+ CTAs pile onto the free SMs; the third n start on the late SMs and shorten every
    // CTA's range (x1.013 on decode 1 full, job 22662)
    if (D1NC3 && T > 8 * n + 2) NC = 3 * n;
    else if (D1POL == 1 && T > 8 * n + 2 && T <= 11 * n + 2) NC = 2 * n + 1 + (T - 2 - 8 * n + 2) / 3;
    else if (D1POL == 2) NC = (T - 2 + 3) / 4 + 1;
    else {
      const int64_t r = (NC + n / 2) / n * n;
      if (r >= 2 * n) NC = r;
    }
  }
  NC = std::max<int64_t>(1, std::min<int64_t>(NC, wave / HP));
  int WPR;
  {
    const double per_row = (double)NC / B + 2;
    WPR = per_row <= 4 ? 1 : per_row <= 8 ? 2 : per_row <= 16 ? 4 : per_row <= 32 ? 8 : per_row <= 64 ? 16 : 32;
    // fewer warps per row when that keeps the combine in one wave (2048 threads per SM)
    while (WPR > 1 && (int64_t)T * Hq * WPR > 8 * 8 * num_sms()) WPR >>= 1;
    // (32 warps per row would cap the combine at 64 registers, which spills)
    WPR = std::min(WPR, 16);
    if (CMBCL > 1 && FUSEDEC && STB1 && L == 1 && window == 0 && B == 1 && theta == 0.0) WPR = CMBW;
  }
  auto q8 = torch::empty({T * Hq * 64}, opts_u8);
  auto part_o = torch::empty({(int64_t)HP * (NC + B) * 2 * RP * 64}, opts_f);
  auto part_ml = torch::empty({(int64_t)HP * (NC + B) * 2 * RP * 2}, opts_f);
  auto out = torch::empty({B, L, Hq * 64}, qkv.options().dtype(torch::kBFloat16));
  const int maxp = page_table.size(1);

  // full-layer decode without RoPE: attn_dec makes the queries and the new rows itself
  const bool fuse0 = FUSEDEC && dec && window == 0 && theta == 0.0 && !wsdec;
#ifndef REDM
#define REDM 1
#endif
  // REDM (attention-decode 09b2b522ccc2): additive split merge + one-load finalize for the batched full layers
  // (verify blocks in attn_ws, decode steps in attn_dec): accumulator [Hkv/2][B][2][8 L] rows of 64 f32, then
  // the rows' sums l (only while the logit bound keeps 2^m in f32 range: |q|, |k| <= 8.5 after RMSNorm and FP8
  // rounding). The prologue zeroes it; the fused decode (no prologue) takes zacc, zeroed by the qkv GEMV.
  const int64_t ztot = ((int64_t)HP * B * 2 * (8 * L) * 65 + 3) / 4 * 4;
  const bool redok = REDM && 72.25 * scale_log2 <= 90.0 && B > 1 && B <= 64 && Hq == 8 * Hkv;
  const bool redd = redok && dec && !wgk && window == 0 && (!fuse0 || zacc.numel() >= ztot);
  const bool redm = (redok && wsk) || redd;
  // (a fused decode without a zeroed accumulator keeps the split-partials path)
  const bool fuse = fuse0;
#ifndef WSDK
#define WSDK 1
#endif
  // WSDK: batched full-layer decode without RoPE skips the prologue (attn_ws's D1 instance makes the queries and the
  // new K/V rows), with zacc, zeroed by the qkv GEMV, as the accumulator
  const bool dk = WSDK && wsdec && redm && theta == 0.0 && zacc.numel() >= ztot;
  torch::Tensor wacc;
  int nz4 = 0;
  if (redm) {
    if (fuse || dk) wacc = zacc;
    else {
      wacc = torch::empty({ztot}, opts_f);
      nz4 = (int)(ztot / 4);
    }
  }
  float* wap = redm ? wacc.data_ptr<float>() : (float*)nullptr;
  if (!fuse && !dk)
  launch(nz4 ? prologue_kernel<true> : prologue_kernel<false>, dim3((Hq + Hkv + 7) / 8, T), dim3(256), 0, stream, true,
         (const float*)qkv.data_ptr(), positions.data_ptr<int64_t>(), cache_loc.data_ptr<int64_t>(),
         (uint8_t*)k_cache.data_ptr(), (uint8_t*)v_cache.data_ptr(), k_scale.data_ptr<float>(),
         v_scale.data_ptr<float>(), q8.data_ptr<uint8_t>(), (int)Hq, (int)Hkv, (float)theta, W, (float4*)wap, nz4);

  const uint8_t* q8p = q8.data_ptr<uint8_t>();
  const uint8_t* kc = (const uint8_t*)k_cache.data_ptr();
  const uint8_t* vc = (const uint8_t*)v_cache.data_ptr();
  float* po = part_o.data_ptr<float>();
  float2* pml = (float2*)part_ml.data_ptr<float>();
#ifndef WSSC1
#define WSSC1 1
#endif
  // WSSC1: the one-request verify block (split partials) takes the SC instance, under REDM's logit bound (f16 QK)
  const bool sc1 = WSSC1 && wsk && B == 1 && !redm && !wsdec && !dk && 72.25 * scale_log2 <= 90.0;
  if (wsk)
    // few tiles per CTA (small batches): a shorter gather lead gets the first tiles in sooner
    launch((int64_t)B * maxp * ps < 2048LL * NC ? (dk ? attn_ws_kernel<WSST, WSLAG_FEW, true, true, true> : wsdec ? attn_ws_kernel<WSST, WSLAG_FEW, true, true> : redm ? attn_ws_kernel<WSST, WSLAG_FEW, true> : sc1 ? attn_ws_kernel<WSST, WSLAG_FEW, false, false, false, true> : attn_ws_kernel<WSST, WSLAG_FEW>)
                                                : (dk ? attn_ws_kernel<WSST, WSLAG, true, true, true> : wsdec ? attn_ws_kernel<WSST, WSLAG, true, true> : redm ? attn_ws_kernel<WSST, WSLAG, true> : sc1 ? attn_ws_kernel<WSST, WSLAG, false, false, false, true> : attn_ws_kernel<WSST, WSLAG>),
           dim3(NC, HP), dim3(640), attn_ws_smem<WSST>(), stream, true, q8p, kc, vc,
           (const int*)page_table.data_ptr<int>(), (const int*)cache_seqlens.data_ptr<int>(),
           (const float*)k_scale.data_ptr<float>(), redm ? wap : po, pml, (int)B, (int)L, (int)Hq, (int)Hkv, maxp, (int)window,
           (int)NC, (float)scale_log2, (int)(k_cache.numel() <= (1LL << 32) && v_cache.numel() <= (1LL << 32)),
           (const float*)qkv.data_ptr(), W, (const int64_t*)cache_loc.data_ptr<int64_t>(), (uint8_t*)k_cache.data_ptr(),
           (uint8_t*)v_cache.data_ptr(), (const float*)v_scale.data_ptr<float>());
  else if (wgk)
    launch(ps == 1 ? attn_wg_kernel<GSTAGES, true> : attn_wg_kernel<GSTAGES, false>, dim3(NC, HP), dim3(256),
           attn_wg_smem<GSTAGES>(), stream, true, q8p, kc, vc,
           (const int*)page_table.data_ptr<int>(), (const int*)cache_seqlens.data_ptr<int>(),
           (const float*)k_scale.data_ptr<float>(), po, pml, (int)B, (int)L, (int)Hq, (int)Hkv, (int)ps, maxp,
           (int)window, (int)NC, (float)scale_log2);
  else if (dec && window > 0 && B * HP <= SLCL) {
    // sliding decode, up to SLCL requests x head pairs: the cluster path, which writes the output itself.
    // 16-CTA clusters (two tiles of the window each) while there are few requests, else 8.
    if (B * HP <= SLCL16)
      run_dec_cl<DTS, DSTAGES, 16>((int)B, HP, stream, q8p, kc, vc, (const int*)page_table.data_ptr<int>(),
                                   (const int*)cache_seqlens.data_ptr<int>(), k_scale.data_ptr<float>(), (int)L, (int)Hq,
                                   (int)Hkv, (int)ps, maxp, (int)window, (float)scale_log2,
                                   (const float*)qkv.data_ptr(), v_scale.data_ptr<float>(),
                                   (__nv_bfloat16*)out.data_ptr(), W);
    else
      run_dec_cl<DTS, DSTAGES, 8>((int)B, HP, stream, q8p, kc, vc, (const int*)page_table.data_ptr<int>(),
                                (const int*)cache_seqlens.data_ptr<int>(), k_scale.data_ptr<float>(), (int)L, (int)Hq,
                                (int)Hkv, (int)ps, maxp, (int)window, (float)scale_log2,
                                (const float*)qkv.data_ptr(), v_scale.data_ptr<float>(),
                                (__nv_bfloat16*)out.data_ptr(), W);
    return out;
  }
  else if (dec && fuse) {
#ifndef FUSEPDL
#define FUSEPDL 1
#endif
    const float* qf = (const float*)qkv.data_ptr();
    const int64_t* cl = cache_loc.data_ptr<int64_t>();
    if (dec2) {
      dec_fuse_init<DTS, DSTAGES_NC>();
      launch(redm ? attn_dec_kernel<DTS, DSTAGES_NC, 0, true, true> : attn_dec_kernel<DTS, DSTAGES_NC, 0, true>, dim3(NC, HP),
             dim3(2 * DTS * 32), dec_smem<DTS, DSTAGES_NC>(),
             stream, FUSEPDL, q8p, kc, vc, (const int*)page_table.data_ptr<int>(), (const int*)cache_seqlens.data_ptr<int>(),
             (const float*)k_scale.data_ptr<float>(), redm ? wap : po, pml, (int)B, (int)L, (int)Hq, (int)Hkv, (int)ps, maxp,
             (int)window, (int)NC, (float)scale_log2, qf, v_scale.data_ptr<float>(), (__nv_bfloat16*)nullptr, W, cl);
    } else {
      dec_fuse_init<DTS, DSTAGES>();
      launch(redm ? attn_dec_kernel<DTS, DSTAGES, 0, true, true> : attn_dec_kernel<DTS, DSTAGES, 0, true>, dim3(NC, HP),
             dim3(2 * DTS * 32), dec_smem<DTS, DSTAGES>(),
             stream, FUSEPDL, q8p, kc, vc, (const int*)page_table.data_ptr<int>(), (const int*)cache_seqlens.data_ptr<int>(),
             (const float*)k_scale.data_ptr<float>(), redm ? wap : po, pml, (int)B, (int)L, (int)Hq, (int)Hkv, (int)ps, maxp,
             (int)window, (int)NC, (float)scale_log2, qf, v_scale.data_ptr<float>(), (__nv_bfloat16*)nullptr, W, cl);
    }
  }
  else if (dec2)
    {
    if (redm) dec_fuse_init<DTS, DSTAGES_NC>();
    launch(redm ? attn_dec_kernel<DTS, DSTAGES_NC, 0, false, true> : attn_dec_kernel<DTS, DSTAGES_NC, 0>, dim3(NC, HP),
           dim3(2 * DTS * 32), dec_smem<DTS, DSTAGES_NC>(), stream, true, q8p,
           kc, vc, (const int*)page_table.data_ptr<int>(), (const int*)cache_seqlens.data_ptr<int>(),
           (const float*)k_scale.data_ptr<float>(), redm ? wap : po, pml, (int)B, (int)L, (int)Hq, (int)Hkv, (int)ps, maxp,
           (int)window, (int)NC, (float)scale_log2, (const float*)nullptr, (const float*)nullptr,
           (__nv_bfloat16*)nullptr, W, (const int64_t*)nullptr);
    }
  else if (dec)
    {
    if (redm) dec_fuse_init<DTS, DSTAGES>();
    launch(redm ? attn_dec_kernel<DTS, DSTAGES, 0, false, true> : attn_dec_kernel<DTS, DSTAGES, 0>, dim3(NC, HP),
           dim3(2 * DTS * 32), dec_smem<DTS, DSTAGES>(), stream, true, q8p,
           kc, vc, (const int*)page_table.data_ptr<int>(), (const int*)cache_seqlens.data_ptr<int>(),
           (const float*)k_scale.data_ptr<float>(), redm ? wap : po, pml, (int)B, (int)L, (int)Hq, (int)Hkv, (int)ps, maxp,
           (int)window, (int)NC, (float)scale_log2, (const float*)nullptr, (const float*)nullptr,
           (__nv_bfloat16*)nullptr, W, (const int64_t*)nullptr);
    }
  else if (MTH == 1)
    run_attn<1, 1, 2, DSTAGES>(NC, HP, stream, q8p, kc, vc, page_table.data_ptr<int>(), cache_seqlens.data_ptr<int>(),
                         k_scale.data_ptr<float>(), po, pml, B, L, Hq, Hkv, ps, maxp, window, scale_log2);
  else if (MTH == 2)
    run_attn<2, 2, 2, VSTAGES>(NC, HP, stream, q8p, kc, vc, page_table.data_ptr<int>(), cache_seqlens.data_ptr<int>(),
                         k_scale.data_ptr<float>(), po, pml, B, L, Hq, Hkv, ps, maxp, window, scale_log2);
  else if (wide)
    run_attn<2, 4, 1, WSTAGES>(NC, HP, stream, q8p, kc, vc, page_table.data_ptr<int>(), cache_seqlens.data_ptr<int>(),
                         k_scale.data_ptr<float>(), po, pml, B, L, Hq, Hkv, ps, maxp, window, scale_log2);
  else
    run_attn<2, 4, 2, VSTAGES>(NC, HP, stream, q8p, kc, vc, page_table.data_ptr<int>(), cache_seqlens.data_ptr<int>(),
                         k_scale.data_ptr<float>(), po, pml, B, L, Hq, Hkv, ps, maxp, window, scale_log2);

  const int rows = T * Hq;
  const float* qp = (const float*)qkv.data_ptr();
  __nv_bfloat16* op = (__nv_bfloat16*)out.data_ptr();
#define COMB(WP)                                                                                                  \
  if (CMBCL > 1 && WP >= 8 && fuse && B == 1 && STB1)                                                             \
    launch_cl<(WP >= 8 ? CMBCL : 1)>(combine_kernel<WP, true, false, (WP >= 8 ? CMBCL : 1)>, dim3(rows * CMBCL), dim3((WP > 8 ? WP : 8) * 32), stream, \
         (const float*)po, (const float2*)pml, qp, (const int*)cache_seqlens.data_ptr<int>(),                     \
         (const float*)v_scale.data_ptr<float>(), op, (int)B, (int)L, (int)Hq, (int)Hkv, (int)window, (int)NC, RP, W); \
  else                                                                                                            \
  launch((fuse && B == 1 && STB1) || (WSTB && wsk && B == 1 && B1SCHED) ? combine_kernel<WP, true> : CMB4ALL && B == 1 && WP >= 8 ? combine_kernel<WP, false, true> : combine_kernel<WP>, dim3(WP >= 8 ? rows : (rows + 8 / WP - 1) / (8 / WP)), dim3((WP > 8 ? WP : 8) * 32), 0, \
         stream, true, (const float*)po, (const float2*)pml, qp, (const int*)cache_seqlens.data_ptr<int>(),       \
         (const float*)v_scale.data_ptr<float>(), op, (int)B, (int)L, (int)Hq, (int)Hkv, (int)window, (int)NC, RP, W)
  if (redm) {
    launch(redm_fin_kernel, dim3((T * Hq + 7) / 8), dim3(256), 0, stream, true, (const float*)wap,
           (const float*)qkv.data_ptr(), (const float*)v_scale.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr(),
           (int)B, (int)L, (int)Hq, (int)Hkv, W);
    return out;
  }
  if (WPR == 1) COMB(1);
  else if (WPR == 2) COMB(2);
  else if (WPR == 4) COMB(4);
  else if (WPR == 8) COMB(8);
  else if (WPR == 16) COMB(16);
  else COMB(32);
  return out;
}
"""

_R32 = ", ".join(f"%{i}" for i in range(32))
_F32 = ", ".join(f'"+f"(d[{i}])' for i in range(32))
_R16 = ", ".join(f"%{i}" for i in range(16))
_H16 = ", ".join(f'"+r"(d[{i}])' for i in range(16))
_R36 = ", ".join(f"%{i}" for i in range(36))
_F36 = ", ".join(f'"+f"(d[{i}])' for i in range(36))
ATTN_SRC = (ATTN_SRC.replace("@R32@", _R32).replace("@F32@", _F32).replace("@R16@", _R16).replace("@H16@", _H16)
            .replace("@R36@", _R36).replace("@F36@", _F36))
# Shared-memory carveout of the attention module's launches (percent; -1: the driver's choice), set per step from
# kernel_fn (ATTN_CARVE): a single request's verify block runs its few attention CTAs faster with the smallest split
# that fits them (more L1), where the batched loads and verify blocks of 2+ requests need several CTAs per SM.
ATTN_SRC = r"""
#include <cuda_runtime.h>
#include <utility>
static int g_carve = -1;
void set_carve(int64_t c) { g_carve = (int)c; }
template <typename K, typename... Args>
static inline cudaError_t carve_launch_ex(const cudaLaunchConfig_t* cfg, K kern, Args&&... args) {
  if (g_carve < 0) return cudaLaunchKernelEx(cfg, kern, std::forward<Args>(args)...);
  cudaLaunchConfig_t c = *cfg;
  cudaLaunchAttribute at[8];
  int n = 0;
  for (; n < (int)cfg->numAttrs && n < 7; ++n) at[n] = cfg->attrs[n];
  at[n].id = cudaLaunchAttributePreferredSharedMemoryCarveout;
  at[n].val.sharedMemCarveout = (unsigned)g_carve;
  c.attrs = at;
  c.numAttrs = n + 1;
  return cudaLaunchKernelEx(&c, kern, std::forward<Args>(args)...);
}
""" + ATTN_SRC.replace("cudaLaunchKernelEx(", "carve_launch_ex(")

ATTN_CPP = r"""
void set_carve(int64_t c);
torch::Tensor forward(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor cache_seqlens,
                      torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
                      torch::Tensor page_table, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t ps,
                      int64_t window, double theta, double scale_log2, int64_t NC, int64_t big, torch::Tensor zacc);
"""

# moe_best's persistent expert kernel for up to MK_MAX_TOKENS tokens (routing, w13 + SwiGLU, w2, post-expert
# norm + weighted sum in one cooperative launch). Changed from moe_best: the local expert range is read from the
# device (local_start), and the kernel launches with programmatic stream serialization off.
MK_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define KD 4096

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t bmul(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(0u), "r"(sel));
  return d;
}
__device__ __forceinline__ uint32_t rotl(uint32_t q, int n) { return __funnelshift_l(q, q, n); }
// Integer multiplies by constants ptxas cannot prove (MulK) run on the FMA pipe as IMADs, off the ALU pipe.
// (moe part 2ba87cb9f81f) register 3 is ((q & 0x001B001B) * (4 + 128 + 4096)) & K: three shifted copies of the 8
// masked bits (by 2, 7 and 12) that never overlap, so the multiply carries nothing. 7 ALU + 1 IMAD per 8 codes.
struct MulK {
  uint32_t m16, m3;
  __device__ __forceinline__ explicit MulK(int x) : m16(16u + ((uint32_t)x >> 31)), m3(0x1084u + ((uint32_t)x >> 31)) {}
};
// Two E5M3 scale bytes -> bf16x2 of (e4m3 value * 2^17); 8 E2M1 codes -> A fragment, e2m1 * scale * 2^-109.
__device__ __forceinline__ uint32_t scale_pair(uint32_t p, const MulK& mk) { return p * mk.m16 + 0x3F803F80u; }
__device__ __forceinline__ void dequant(uint32_t q, uint32_t sg, uint32_t sh, uint32_t* a, const MulK& mk) {
  const uint32_t K = 0x81C081C0u;
  a[0] = bmul(q & K, sg);
  a[1] = bmul(rotl(q, 10) & K, sh);
  a[2] = bmul(rotl(q, 13) & K, sg);
  a[3] = bmul(((q & 0x001B001Bu) * mk.m3) & K, sh);
}
__device__ __forceinline__ int kpos(int k) { return (k & ~31) | ((k & 15) << 1) | ((k >> 4) & 1); }
// Feature f (natural order) -> offset in the B-fragment layout of inter.
__device__ __forceinline__ int opos(int f) {
  const int pos = kpos(f), q = pos & 15;
  return (pos & ~63) | (((q & 7) >> 1) << 4) | (((pos >> 4) & 3) << 2) | (q & 1) | ((q >> 3) << 1);
}

// Weights in a tile-contiguous copy: one 16-row tile (all 4096 K) is 32 KB of codes then 4 KB of scales.
// One CTA per SM (cooperative launch): a producer warp routes and streams the CTA's w13 then w2 tiles through a
// ring of whole-tile stages; MK_NCW compute warps split each tile's K; a reducer warp sums their partials and
// writes the outputs. Grid barriers between w13 and w2, and between w2 and the norm.
#define MK_TILE 36864
#define MK_NCW 8
#define MK_KCW (64 / MK_NCW)
#define MK_NACC 2
#define MK_RS 2
#define MK_NWT 64
#define MK_XROW 8208
#define MK_THREADS (32 * MK_NCW + 64)
__device__ __forceinline__ void mbar_init(uint32_t a, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t a, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(a), "r"(tx) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t a) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(a) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t par) {
  uint32_t ok;
  do {
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(a), "r"(par) : "memory");
  } while (!ok);
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t mbar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(mbar), "l"(pol) : "memory");
}
__device__ __forceinline__ unsigned long long ld_acquire64(const unsigned long long* p) {
  unsigned long long v;
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];\n" : "=l"(v) : "l"(p) : "memory");
  return v;
}
// Grid barrier on a 64-bit counter that only grows: every barrier adds exactly n.
__device__ __forceinline__ void grid_sync(unsigned long long* bar, unsigned n) {
  __threadfence();
  const unsigned long long v = atomicAdd(bar, 1ull);
  const unsigned long long target = (v / n + 1) * n;
  while (ld_acquire64(bar) < target) {
  }
  __threadfence();
}
__device__ __forceinline__ void cons_sync() { asm volatile("bar.sync 1, %0;\n" :: "n"(32 * MK_NCW + 32) : "memory"); }
__device__ __forceinline__ uint32_t pack2(uint16_t lo, uint16_t hi) { return (uint32_t)lo | ((uint32_t)hi << 16); }
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  return pack2(__bfloat16_as_ushort(__float2bfloat16(lo)), __bfloat16_as_ushort(__float2bfloat16(hi)));
}

template <int STAGES>
__global__ void __launch_bounds__(MK_THREADS, 1) mk_kernel(
    const uint8_t* __restrict__ W13, const uint8_t* __restrict__ W2, const float* __restrict__ gs13,
    const float* __restrict__ gs2, const int* __restrict__ ids, const float* __restrict__ tw,
    const float* __restrict__ nw, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ inter,
    float* __restrict__ y, float* __restrict__ gss, __nv_bfloat16* __restrict__ out,
    unsigned long long* __restrict__ gbar, int M, const int* __restrict__ lstart_ptr, float eps) {
  extern __shared__ __align__(128) uint8_t smem[];  // [STAGES][MK_TILE] weight ring, [M][MK_XROW] x
  __shared__ __align__(8) uint64_t full[STAGES], empty[STAGES], rfull[MK_RS], rfree[MK_RS], xbar;
  __shared__ int s_cnt[32], s_start[32], s_perm[64], s_texp[32], s_ids[64], s_E;
  __shared__ __align__(16) float4 red[MK_RS][MK_NCW][32];
  __shared__ float s_nw[MK_NWT][16];  // 1 + w of the features of the CTA's gemm2 tiles
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int R = M * 8, G = gridDim.x, b = blockIdx.x;
  const int lstart = *lstart_ptr;
  const uint32_t sbase = smem_u32(smem);
  constexpr int PRODUCER = MK_NCW + 1, REDUCER = MK_NCW;

  if (warp == PRODUCER) {
    // Routing. Route r = lane (and lane + 32): expert e, its position = start[e] + rank of r among e's routes.
    int e0 = 32, e1 = 32;
    if (lane < R) { s_ids[lane] = ids[lane]; const unsigned e = (unsigned)(s_ids[lane] - lstart); if (e < 32u) e0 = e; }
    if (lane + 32 < R) {
      s_ids[lane + 32] = ids[lane + 32];
      const unsigned e = (unsigned)(s_ids[lane + 32] - lstart);
      if (e < 32u) e1 = e;
    }
    const unsigned m0 = __match_any_sync(0xffffffffu, e0), m1 = __match_any_sync(0xffffffffu, e1);
    const unsigned lt = (1u << lane) - 1u;
    s_cnt[lane] = 0;
    __syncwarp();
    if (e0 < 32 && (m0 & lt) == 0) s_cnt[e0] = __popc(m0);
    __syncwarp();
    const int rank0 = __popc(m0 & lt);
    const int rank1 = (e1 < 32) ? s_cnt[e1] + __popc(m1 & lt) : 0;
    __syncwarp();
    if (e1 < 32 && (m1 & lt) == 0) s_cnt[e1] += __popc(m1);
    __syncwarp();
    const int c = s_cnt[lane];
    int sc = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, sc, o);
      if (lane >= o) sc += v;
    }
    sc -= c;
    s_start[lane] = sc;
    const unsigned tm = __ballot_sync(0xffffffffu, c > 0);
    if (c > 0) s_texp[__popc(tm & lt)] = lane;
    if (lane == 0) s_E = __popc(tm);
    __syncwarp();
    if (e0 < 32) s_perm[s_start[e0] + rank0] = lane;
    if (e1 < 32) s_perm[s_start[e1] + rank1] = lane + 32;
    if (lane == 0) {
      for (int s = 0; s < STAGES; ++s) { mbar_init(smem_u32(&full[s]), 1); mbar_init(smem_u32(&empty[s]), MK_NCW); }
      for (int s = 0; s < MK_RS; ++s) { mbar_init(smem_u32(&rfull[s]), MK_NCW); mbar_init(smem_u32(&rfree[s]), 1); }
      mbar_init(smem_u32(&xbar), 1);
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
  }
  __syncthreads();
  const int E = s_E;
  const int n1 = 512 * E, n2 = 256 * E;
  const int a1 = (int)((long long)n1 * b / G), z1 = (int)((long long)n1 * (b + 1) / G);
  const int a2 = (int)((long long)n2 * b / G), z2 = (int)((long long)n2 * (b + 1) / G);
  const uint32_t xbase = sbase + STAGES * MK_TILE;

  if (warp == PRODUCER) {
    if (lane == 0) {
      uint64_t pol_w, pol_x;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol_w));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol_x));
      // x first, only the rows of tokens routed to this CTA's gemm1 experts.
      unsigned tmask = 0;
      if (z1 > a1)
        for (int ei = a1 >> 9; ei <= (z1 - 1) >> 9; ++ei) {
          const int e = s_texp[ei];
          for (int p = s_start[e]; p < s_start[e] + s_cnt[e]; ++p) tmask |= 1u << (s_perm[p] >> 3);
        }
      mbar_expect_tx(smem_u32(&xbar), __popc(tmask) * KD * 2);
      for (int m = 0; m < M; ++m)
        if ((tmask >> m) & 1) bulk_g2s(xbase + m * MK_XROW, x + (size_t)m * KD, KD * 2, smem_u32(&xbar), pol_x);
      const int tot = (z1 - a1) + (z2 - a2);
      for (int i = 0; i < tot; ++i) {
        const int slot = i % STAGES, k = i / STAGES;
        if (k > 0) mbar_wait(smem_u32(&empty[slot]), (k - 1) & 1);
        const uint8_t* src;
        if (i < z1 - a1) {
          const int u = a1 + i;
          src = W13 + ((size_t)s_texp[u >> 9] * 512 + (u & 511)) * MK_TILE;
        } else {
          const int u = a2 + i - (z1 - a1);
          src = W2 + ((size_t)s_texp[u >> 8] * 256 + (u & 255)) * MK_TILE;
        }
        mbar_expect_tx(smem_u32(&full[slot]), MK_TILE);
        bulk_g2s(sbase + slot * MK_TILE, src, MK_TILE, smem_u32(&full[slot]), pol_w);
      }
    }
    return;
  }

  const int g = lane >> 2, t = lane & 3;
  if (b == 0 && tid < R) gss[tid] = 0.f;  // ordered before gemm2's adds by the first grid barrier
  if ((b >> 4) < M && tid == 0) asm volatile("prefetch.global.L2 [%0];\n" :: "l"(tw + (b >> 4) * 8));

  if (warp == REDUCER) {
    for (int j = lane; j < (z2 - a2) * 16; j += 32) s_nw[j >> 4][j & 15] = nw[16 * ((a2 + (j >> 4)) & 255) + (j & 15)];
    __syncwarp();
    int i = 0;
#pragma unroll 1
    for (int phase = 0; phase < 2; ++phase) {
      const int ua = phase ? a2 : a1, uz = phase ? z2 : z1, sh = phase ? 8 : 9;
#pragma unroll 1
      for (int u = ua; u < uz; ++u, ++i) {
        const int ei = u >> sh, T = u & ((1 << sh) - 1);
        const int e = s_texp[ei], p0 = s_start[e], ntok = s_cnt[e];
        const float gs = phase ? gs2[e] : gs13[e];
        const int rs = i % MK_RS;
        mbar_wait(smem_u32(&rfull[rs]), (i / MK_RS) & 1);
        float v[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int w = 0; w < MK_NCW; ++w) {
          const float4 r = red[rs][w][lane];
          v[0] += r.x; v[1] += r.y; v[2] += r.z; v[3] += r.w;
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(smem_u32(&rfree[rs]));
        if (phase == 0) {
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int n = 2 * t + hh;
            if (n < ntok) {
              const float gt = v[hh] * gs, up = v[2 + hh] * gs;
              inter[(size_t)(p0 + n) * KD + opos(8 * T + g)] = __float2bfloat16(__fdividef(gt, 1.f + __expf(-gt)) * up);
            }
          }
        } else {
          const float w0 = s_nw[u - a2][g], w1 = s_nw[u - a2][g + 8];
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int n = 2 * t + hh;
            const float y0 = v[hh] * gs, y1 = v[2 + hh] * gs;
            float z = (y0 * w0) * (y0 * w0) + (y1 * w1) * (y1 * w1);
            z += __shfl_xor_sync(0xffffffffu, z, 4);
            z += __shfl_xor_sync(0xffffffffu, z, 8);
            z += __shfl_xor_sync(0xffffffffu, z, 16);
            if (n < ntok) {
              const int r = s_perm[p0 + n];
              float* yr = y + (size_t)r * KD + 16 * T + g;
              yr[0] = y0;
              yr[8] = y1;
              if (g == 0) atomicAdd(gss + r, z);
            }
          }
        }
      }
      cons_sync();
      cons_sync();
    }
  } else {
    const MulK mk(M);
    int i = 0;
    bool xready = false;
    uint4 bq[MK_KCW][2];
#pragma unroll 1
    for (int phase = 0; phase < 2; ++phase) {
      const int ua = phase ? a2 : a1, uz = phase ? z2 : z1, sh = phase ? 8 : 9;
      int cur = -1;
#pragma unroll 1
      for (int u = ua; u < uz; ++u, ++i) {
        const int ei = u >> sh;
        if (ei != cur) {
          cur = ei;
          const int e = s_texp[ei], p0 = s_start[e], ntok = s_cnt[e];
          if (phase == 0 && !xready) { mbar_wait(smem_u32(&xbar), 0); xready = true; }
          if (g < ntok) {
            if (phase == 0) {
              const uint16_t* xr = reinterpret_cast<const uint16_t*>(smem + STAGES * MK_TILE + (s_perm[p0 + g] >> 3) * MK_XROW);
#pragma unroll
              for (int kc = 0; kc < MK_KCW; ++kc) {
                const int c64 = (warp * MK_KCW + kc) * 64;
                uint32_t w[8];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                  const int bb = c64 + 32 * (j >> 1) + (j & 1) * 8 + t;
                  w[2 * j] = pack2(xr[bb], xr[bb + 16]);
                  w[2 * j + 1] = pack2(xr[bb + 4], xr[bb + 20]);
                }
                bq[kc][0] = make_uint4(w[0], w[1], w[2], w[3]);
                bq[kc][1] = make_uint4(w[4], w[5], w[6], w[7]);
              }
            } else {
              const uint4* ir = reinterpret_cast<const uint4*>(inter + (size_t)(p0 + g) * KD + warp * (MK_KCW * 64) + t * 16);
#pragma unroll
              for (int kc = 0; kc < MK_KCW; ++kc) {
                bq[kc][0] = __ldcg(ir + kc * 8);
                bq[kc][1] = __ldcg(ir + kc * 8 + 1);
              }
            }
          } else {
#pragma unroll
            for (int kc = 0; kc < MK_KCW; ++kc) bq[kc][0] = bq[kc][1] = make_uint4(0, 0, 0, 0);
          }
        }
        const int slot = i % STAGES;
        mbar_wait(smem_u32(&full[slot]), (i / STAGES) & 1);
        float acc[MK_NACC][4];
#pragma unroll
        for (int j = 0; j < MK_NACC; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
        {
          const uint8_t* st = smem + slot * MK_TILE;
#pragma unroll
          for (int kc = 0; kc < MK_KCW; ++kc) {
            const int kk = warp * MK_KCW + kc;
            const uint4 q = *reinterpret_cast<const uint4*>(st + kk * 512 + lane * 16);
            const uint2 sc = *reinterpret_cast<const uint2*>(st + 32768 + kk * 64 + g * 8);
            const uint32_t g01 = scale_pair(prmt(sc.x, 0x4140), mk), g23 = scale_pair(prmt(sc.x, 0x4342), mk);
            const uint32_t h01 = scale_pair(prmt(sc.y, 0x4140), mk), h23 = scale_pair(prmt(sc.y, 0x4342), mk);
            uint32_t a[4];
            dequant(q.x, g01, h01, a, mk);
            mma16816(acc[0], a, bq[kc][0].x, bq[kc][0].y);
            dequant(q.y, g01, h01, a, mk);
            mma16816(acc[1 % MK_NACC], a, bq[kc][0].z, bq[kc][0].w);
            dequant(q.z, g23, h23, a, mk);
            mma16816(acc[2 % MK_NACC], a, bq[kc][1].x, bq[kc][1].y);
            dequant(q.w, g23, h23, a, mk);
            mma16816(acc[3 % MK_NACC], a, bq[kc][1].z, bq[kc][1].w);
          }
        }
#pragma unroll
        for (int j = 1; j < MK_NACC; ++j)
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[0][c] += acc[j][c];
        __syncwarp();
        if (lane == 0) mbar_arrive(smem_u32(&empty[slot]));
        {
          const int rs = i % MK_RS;
          if (i >= MK_RS) mbar_wait(smem_u32(&rfree[rs]), ((i / MK_RS) - 1) & 1);
          red[rs][warp][lane] = make_float4(acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
          __syncwarp();
          if (lane == 0) mbar_arrive(smem_u32(&rfull[rs]));
        }
      }
      cons_sync();  // the reducer has finished this phase's tiles
      if (tid == 0) grid_sync(gbar, G);
      cons_sync();
    }
  }

  // Norm + weighted sum: CTA 16 m + p does features [256 p, 256 p + 256) of token m, 4 per thread.
  const int m = b >> 4, f4 = (b & 15) * 64 + tid;
  if (m >= M || tid >= 64) return;
  float4 a[8];
  float sc[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int r = m * 8 + k;
    a[k] = make_float4(0.f, 0.f, 0.f, 0.f);
    sc[k] = 0.f;
    if ((unsigned)(s_ids[r] - lstart) < 32u) {
      a[k] = __ldcg(reinterpret_cast<const float4*>(y + (size_t)r * KD) + f4);
      sc[k] = rsqrtf(__ldcg(gss + r) / KD + eps) * tw[r];
    }
  }
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    acc.x += a[k].x * sc[k]; acc.y += a[k].y * sc[k]; acc.z += a[k].z * sc[k]; acc.w += a[k].w * sc[k];
  }
  const float4 w = reinterpret_cast<const float4*>(nw)[f4];
  reinterpret_cast<uint2*>(out + (size_t)m * KD)[f4] =
      make_uint2(pack_bf16(acc.x * w.x, acc.y * w.y), pack_bf16(acc.z * w.z, acc.w * w.w));
}

void mk_run(int64_t stages, torch::Tensor W13, torch::Tensor W2, torch::Tensor gs13, torch::Tensor gs2,
            torch::Tensor ids, torch::Tensor tw, torch::Tensor nw, torch::Tensor x, torch::Tensor inter,
            torch::Tensor y, torch::Tensor gss, torch::Tensor out, torch::Tensor gbar, torch::Tensor lstart,
            double eps, int64_t sms) {
  constexpr int STAGES = 3, XR = 8;
  TORCH_CHECK(stages == STAGES, "bad mk config");
  const int M = x.size(0);
  TORCH_CHECK(M <= XR && sms >= 16 * M && (256 * 32 + sms - 1) / sms <= MK_NWT, "mk kernel: unsupported shape");
  constexpr int SMEM_MAX = STAGES * MK_TILE + XR * MK_XROW;
  const int smem = STAGES * MK_TILE + M * MK_XROW;
  auto kern = mk_kernel<STAGES>;
  static bool init = false;
  if (!init) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_MAX); init = true; }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(sms);
  cfg.blockDim = dim3(MK_THREADS);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeCooperative;
  attr[0].val.cooperative = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)W13.data_ptr<uint8_t>(), (const uint8_t*)W2.data_ptr<uint8_t>(),
                     (const float*)gs13.data_ptr<float>(), (const float*)gs2.data_ptr<float>(),
                     (const int*)ids.data_ptr<int>(), (const float*)tw.data_ptr<float>(),
                     (const float*)nw.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                     reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()), y.data_ptr<float>(), gss.data_ptr<float>(),
                     reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                     reinterpret_cast<unsigned long long*>(gbar.data_ptr<int64_t>()), M,
                     (const int*)lstart.data_ptr<int>(), (float)eps);
}

// ---------------- moe_best's tiled experts for many tokens: routing, two RS-wgmma GEMMs, norm + sum ----------------
__device__ __forceinline__ void griddep_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
template <typename... KArgs, typename... Args>
static void launch_pdl(void (*kern)(KArgs...), dim3 grid, dim3 block, size_t smem, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, kern, static_cast<KArgs>(args)...);
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }
__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

// One block: per-expert route lists (tokens in expert order) and items of <= tt tokens, busiest expert first.
// The activations come K-permuted from the pre-expert norm already.
__global__ void mb_route_kernel(const int* __restrict__ ids, int R, const int* __restrict__ lstart_ptr, int tt,
                                int max_items, int4* __restrict__ items, int* __restrict__ perm) {
  griddep_wait();
  griddep_launch();  // gemm1 waits for our completion itself
  const int lstart = *lstart_ptr;
  __shared__ int cnt[32], start[32], fill[32];
  const int tid = threadIdx.x;
  if (tid < 32) { cnt[tid] = 0; fill[tid] = 0; }
  __syncthreads();
  for (int r = tid; r < R; r += blockDim.x) {
    const unsigned e = (unsigned)(ids[r] - lstart);
    if (e < 32u) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  __shared__ int total;
  if (tid < 32) {
    const int e = tid, c = cnt[e], ni = (c + tt - 1) / tt;
    int s = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, s, o);
      if (e >= o) s += v;
    }
    s -= c;
    start[e] = s;
    int off = 0, tot = 0;
    for (int j = 0; j < 32; ++j) {
      const int cj = __shfl_sync(0xffffffffu, c, j), nj = __shfl_sync(0xffffffffu, ni, j);
      if (cj > c || (cj == c && j < e)) off += nj;
      tot += nj;
    }
    for (int p = 0; p < c; p += tt) items[off++] = make_int4(e, s + p, min(tt, c - p), 0);
    if (e == 0) total = tot;
  }
  __syncthreads();
  for (int it = total + tid; it < max_items; it += blockDim.x) items[it] = make_int4(0, 0, 0, 0);
  for (int r = tid; r < R; r += blockDim.x) {
    const unsigned e = (unsigned)(ids[r] - lstart);
    if (e < 32u) perm[start[e] + atomicAdd(&fill[e], 1)] = r;
  }
}

__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}
template <int N> __device__ __forceinline__ void wgmma_rs(float* d, const uint32_t* a, uint64_t desc);
@@WGMMA_DEFS@@

#define NMMA 8
// One CTA: 128 weight rows (2 wgmma M=64 groups: warp w holds tiles 2w + mt) x N tokens of one item.
template <int MODE, int TT, int STAGES, int N>
__device__ __forceinline__ void wg_main(const uint8_t* __restrict__ Wb, const uint8_t* __restrict__ Sb,
                                        uint8_t* smem, uint32_t sbase, const __nv_bfloat16* const* xrow,
                                        int ntok, float gs, int p0, int rb, const int* __restrict__ perm,
                                        void* __restrict__ out, const MulK mk) {
  constexpr int BK = 128, NKS = KD / BK, KG = KD / 64;
  constexpr int W_ST = 8192, S_ST = 1024, X_ST = TT * 256, ST = W_ST + S_ST + X_ST;
  constexpr int NXL = (N * 16 + 127) / 128;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint8_t* wsrc = Wb + warp * 512 + lane * 16;
  const uint32_t wdst = warp * 1024 + lane * 16;
  const uint8_t* ssrc = Sb;
  uint32_t sdst = 0;
  if (tid < 64) {
    const int q = tid >> 5, kg = (tid >> 4) & 1, tl = (tid >> 2) & 3, o = tid & 3;
    ssrc = Sb + ((size_t)(q * KG + kg) * 4 + tl) * 64 + o * 16;
    sdst = W_ST + ((q * 4 + tl) * 2 + kg) * 64 + o * 16;
  }
  const uint8_t* xsrc[NXL];
  uint32_t xdst[NXL];
#pragma unroll
  for (int i = 0; i < NXL; ++i) {
    const int idx = tid + i * 128, row = idx >> 4, c = idx & 15;
    xsrc[i] = (idx < N * 16 && row < ntok) ? reinterpret_cast<const uint8_t*>(xrow[row] + c * 8) : nullptr;
    xdst[i] = W_ST + S_ST + (c >> 3) * (TT * 128) + row * 128 + (((c & 7) ^ (row & 7)) << 4);
  }
  auto load_ws = [&](int ks, uint32_t st) {
    const uint8_t* w = wsrc + ks * 4096;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      cp_async16(st + wdst + (i >> 1) * 4096 + (i & 1) * 512, w + (i >> 1) * (KG * 2048) + (i & 1) * 2048);
    if (tid < 64) cp_async16(st + sdst, ssrc + ks * 512);
  };
  auto load_x = [&](int ks, uint32_t st) {
#pragma unroll
    for (int i = 0; i < NXL; ++i)
      if (xsrc[i] != nullptr) cp_async16(st + xdst[i], xsrc[i] + ks * (BK * 2));
  };
  const uint32_t dhi = (uint32_t)(1024 >> 4) | (1u << 30);

  float acc[2][N / 2];
#pragma unroll
  for (int a = 0; a < 2; ++a)
#pragma unroll
    for (int b = 0; b < N / 2; ++b) acc[a][b] = 0.f;

  constexpr int DIST = STAGES - 1;
  // Weights do not depend on the previous kernel: issue the prologue's weight loads before waiting on it (PDL).
#pragma unroll
  for (int s = 0; s < DIST; ++s) load_ws(s, sbase + s * ST);
  griddep_wait();
  if (MODE == 2) griddep_launch();
#pragma unroll
  for (int s = 0; s < DIST; ++s) { load_x(s, sbase + s * ST); cp_async_commit(); }

  const uint32_t send = sbase + STAGES * ST;
  uint32_t sld = sbase + DIST * ST, scp = sbase;
  for (int ks = 0; ks < NKS; ++ks) {
    cp_async_wait<DIST - 1>();
    __syncthreads();
    {
      const int nk = ks + DIST;
      if (nk < NKS) { load_ws(nk, sld); load_x(nk, sld); }
      cp_async_commit();
      sld += ST;
      if (sld == send) sld = sbase;
    }
    const uint8_t* st = smem + (scp - sbase);
    const uint32_t xs = scp + W_ST + S_ST;
    const uint32_t dlo = (1u << 16) + (xs >> 4);
    scp += ST;
    if (scp == send) scp = sbase;
    uint32_t a[2][2][4][4];
#pragma unroll
    for (int kgl = 0; kgl < 2; ++kgl) {
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const int ch = (warp * 2 + mt) * 2 + kgl;
        const uint4 q = *reinterpret_cast<const uint4*>(st + ch * 512 + lane * 16);
        const uint2 sc = *reinterpret_cast<const uint2*>(st + W_ST + ch * 64 + (lane >> 2) * 8);
        const uint32_t g01 = scale_pair(prmt(sc.x, 0x4140), mk), g23 = scale_pair(prmt(sc.x, 0x4342), mk);
        const uint32_t h01 = scale_pair(prmt(sc.y, 0x4140), mk), h23 = scale_pair(prmt(sc.y, 0x4342), mk);
        dequant(q.x, g01, h01, a[kgl][mt][0], mk);
        dequant(q.y, g01, h01, a[kgl][mt][1], mk);
        dequant(q.z, g23, h23, a[kgl][mt][2], mk);
        dequant(q.w, g23, h23, a[kgl][mt][3], mk);
      }
      if constexpr (N <= NMMA) {
        // Small N: mma.sync overlaps with the dequant ALU work, RS wgmma does not.
#pragma unroll
        for (int nt = 0; nt < N / 8; ++nt)
#pragma unroll
          for (int jj = 0; jj < 2; ++jj) {
            const int row = nt * 8 + (lane & 7);
            uint32_t b0, b1, b2, b3;
            ldsm_x4(b0, b1, b2, b3, xs + kgl * (TT * 128) + row * 128 + (((jj * 4 + (lane >> 3)) ^ (row & 7)) << 4));
            mma16816(&acc[0][nt * 4], a[kgl][0][2 * jj], b0, b1);
            mma16816(&acc[1][nt * 4], a[kgl][1][2 * jj], b0, b1);
            mma16816(&acc[0][nt * 4], a[kgl][0][2 * jj + 1], b2, b3);
            mma16816(&acc[1][nt * 4], a[kgl][1][2 * jj + 1], b2, b3);
          }
      } else {
        wg_fence();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const uint64_t desc = ((uint64_t)dhi << 32) | (uint64_t)(dlo + kgl * (TT * 8) + i * 2);
          wgmma_rs<N>(acc[0], a[kgl][0][i], desc);
          wgmma_rs<N>(acc[1], a[kgl][1][i], desc);
        }
        wg_commit();
        if (kgl == 1) wg_wait<0>();
      }
    }
  }
  wg_wait<0>();
  cp_async_wait<0>();
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int b = 0; b < N / 2; ++b) asm volatile("" : "+f"(acc[mt][b]) :: "memory");

  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const int T = rb * 8 + warp * 2 + mt;
#pragma unroll
    for (int nt = 0; nt < N / 8; ++nt) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int n = nt * 8 + 2 * t + h;
        if (n < ntok) {
          if (MODE == 1) {
            const float gt = acc[mt][nt * 4 + h] * gs, up = acc[mt][nt * 4 + 2 + h] * gs;
            const float v = __fdividef(gt, 1.f + __expf(-gt)) * up;
            reinterpret_cast<__nv_bfloat16*>(out)[(size_t)(p0 + n) * KD + kpos(8 * T + g)] = __float2bfloat16(v);
          } else {
            float* y = reinterpret_cast<float*>(out) + (size_t)perm[p0 + n] * KD + 16 * T + g;
            y[0] = acc[mt][nt * 4 + h] * gs;
            y[8] = acc[mt][nt * 4 + 2 + h] * gs;
          }
        }
      }
    }
  }
}

template <int MODE, int TT, int STAGES>
__global__ void __launch_bounds__(128, 1) wg_gemm_kernel(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ gsc,
    const int4* __restrict__ items, const int* __restrict__ perm, const __nv_bfloat16* __restrict__ X,
    void* __restrict__ out, int tiles_per_expert) {
  constexpr int KG = KD / 64;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  __shared__ const __nv_bfloat16* xrow[TT];
  // gemm1 needs the routing before anything else, and lets gemm2 launch only once the routing is complete,
  // so gemm2 may read items/perm (and stream its weights) before it waits for gemm1's inter.
  if (MODE == 1) {
    griddep_wait();
    griddep_launch();
  }
  const int4 it = items[blockIdx.y];
  const int ntok = it.z;
  if (ntok == 0) return;
  const int e = it.x, p0 = it.y, rb = blockIdx.x;
  const int tid = threadIdx.x;
  if (tid < TT) {
    int row = 0;
    if (tid < ntok) row = (MODE == 1) ? (perm[p0 + tid] >> 3) : (p0 + tid);
    xrow[tid] = X + (size_t)row * KD;
  }
  __syncthreads();
  const uint8_t* Wb = W + ((size_t)e * tiles_per_expert + rb * 8) * KG * 512;
  const uint8_t* Sb = S + ((size_t)e * tiles_per_expert + rb * 8) * KG * 64;
  const uint32_t sraw = smem_u32(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  uint8_t* smem = smem_raw + (sbase - sraw);
  const float gs = gsc[e];
  const int nt = (ntok + 7) >> 3;
#define WG_CASE(K) \
  if (nt == K) { if constexpr (8 * K <= TT) wg_main<MODE, TT, STAGES, 8 * K>(Wb, Sb, smem, sbase, xrow, ntok, gs, p0, rb, perm, out, MulK(tiles_per_expert)); return; }
  WG_CASE(1) WG_CASE(2) WG_CASE(3) WG_CASE(4) WG_CASE(5) WG_CASE(6) WG_CASE(7) WG_CASE(8)
#undef WG_CASE
}

template <int MODE, int TT, int STAGES>
static void launch_wg(torch::Tensor W, torch::Tensor S, torch::Tensor gs, torch::Tensor items, torch::Tensor perm,
                      torch::Tensor X, torch::Tensor out, int tiles) {
  constexpr int SMEM = STAGES * (8192 + 1024 + TT * 256) + 1024;
  auto kern = wg_gemm_kernel<MODE, TT, STAGES>;
  static bool init = false;
  if (!init) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM); init = true; }
  launch_pdl(kern, dim3(tiles / 8, items.size(0)), dim3(128), SMEM, W.data_ptr<uint8_t>(), S.data_ptr<uint8_t>(),
             gs.data_ptr<float>(), reinterpret_cast<const int4*>(items.data_ptr<int>()), perm.data_ptr<int>(),
             reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()), out.data_ptr(), tiles);
}

void gemm_wg(int64_t mode, int64_t tt, int64_t stages, torch::Tensor W, torch::Tensor S, torch::Tensor gs,
             torch::Tensor items, torch::Tensor perm, torch::Tensor X, torch::Tensor out, int64_t tiles) {
#define WGL(MD, T, SG) \
  if (mode == MD && tt == T && stages == SG) return launch_wg<MD, T, SG>(W, S, gs, items, perm, X, out, (int)tiles);
  WGL(1, 48, 3) WGL(2, 48, 3)
#undef WGL
  TORCH_CHECK(false, "bad wg config");
}

void mb_route(torch::Tensor ids, torch::Tensor lstart, torch::Tensor items, torch::Tensor perm, int64_t tt) {
  launch_pdl(mb_route_kernel, dim3(1), dim3(1024), 0, (const int*)ids.data_ptr<int>(), (int)ids.numel(),
             (const int*)lstart.data_ptr<int>(), (int)tt, (int)items.size(0),
             reinterpret_cast<int4*>(items.data_ptr<int>()), perm.data_ptr<int>());
}

// out[tok] = sum over local routes k of tw[k] * rmsnorm(y[k] * nw). One CTA per token, 8 features per thread.
__global__ void __launch_bounds__(512) mb_norm_sum_kernel(const float* __restrict__ y, const float* __restrict__ nw,
                                                          const float* __restrict__ tw, const int* __restrict__ ids,
                                                          __nv_bfloat16* __restrict__ out, float eps,
                                                          const int* __restrict__ lo_ptr) {
  const int tok = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  __shared__ float red[8][16];
  const float4 w0 = reinterpret_cast<const float4*>(nw)[tid * 2];
  const float4 w1 = reinterpret_cast<const float4*>(nw)[tid * 2 + 1];
  const int lo = *lo_ptr;
  bool loc[8];
  float sc[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    loc[k] = (unsigned)(ids[tok * 8 + k] - lo) < 32u;
    sc[k] = tw[tok * 8 + k];
  }
  griddep_wait();
  float v[8][8], ss[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    ss[k] = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) v[k][i] = 0.f;
    if (loc[k]) {
      const float4* yr = reinterpret_cast<const float4*>(y + (size_t)(tok * 8 + k) * KD) + tid * 2;
      const float4 a = __ldcg(yr), b = __ldcg(yr + 1);
      v[k][0] = a.x * w0.x; v[k][1] = a.y * w0.y; v[k][2] = a.z * w0.z; v[k][3] = a.w * w0.w;
      v[k][4] = b.x * w1.x; v[k][5] = b.y * w1.y; v[k][6] = b.z * w1.z; v[k][7] = b.w * w1.w;
#pragma unroll
      for (int i = 0; i < 8; ++i) ss[k] += v[k][i] * v[k][i];
    }
  }
#pragma unroll
  for (int k = 0; k < 8; ++k) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss[k] += __shfl_xor_sync(0xffffffffu, ss[k], o);
    if (lane == 0) red[k][warp] = ss[k];
  }
  __syncthreads();
  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (loc[k]) {
      float tot = 0.f;
#pragma unroll
      for (int w = 0; w < 16; ++w) tot += red[k][w];
      const float r = rsqrtf(tot / KD + eps) * sc[k];
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] += v[k][i] * r;
    }
  }
  uint4 o;
  o.x = pack_bf16(acc[0], acc[1]);
  o.y = pack_bf16(acc[2], acc[3]);
  o.z = pack_bf16(acc[4], acc[5]);
  o.w = pack_bf16(acc[6], acc[7]);
  reinterpret_cast<uint4*>(out + (size_t)tok * KD)[tid] = o;
}

void mb_norm_sum(torch::Tensor y, torch::Tensor nw, torch::Tensor tw, torch::Tensor ids, torch::Tensor out,
                 double eps, torch::Tensor lo) {
  launch_pdl(mb_norm_sum_kernel, dim3(out.size(0)), dim3(512), 0, y.data_ptr<float>(), nw.data_ptr<float>(),
             tw.data_ptr<float>(), ids.data_ptr<int>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
             (float)eps, (const int*)lo.data_ptr<int>());
}

// ---------------- moe_best's stream-K warp GEMMs for few tokens (one n-tile of <= 8 tokens per item) ----------------
__device__ __forceinline__ uint4 ldg_stream(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint2 ldg_stream2(const void* p) {
  uint2 v;
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}
__device__ __forceinline__ void red_add(float* p, float a) {
  asm volatile("red.global.add.f32 [%0], %1;\n" :: "l"(p), "f"(a) : "memory");
}
__device__ __forceinline__ void red_add2(float* p, float a, float b) {
  asm volatile("red.global.add.v2.f32 [%0], {%1, %2};\n" :: "l"(p), "f"(a), "f"(b) : "memory");
}
__device__ __forceinline__ int osrc(int o) {  // inverse of opos: layout offset -> natural feature
  const int t = (o >> 4) & 3, j = (o >> 2) & 3, e = o & 3;
  const int pos = (o & ~63) | (j << 4) | (2 * t + (e & 1) + 8 * (e >> 1));
  const int w = pos & 31;
  return pos - w + (w >> 1) + 16 * (w & 1);
}

// Block 0: routing. Blocks 1..R: route r zeroes its h / y rows (if local) and a slice of cnt; for r = 8m also
// token m's B-layout copy of x.
__global__ void route_sk_kernel(const int* __restrict__ ids, int M, const int* __restrict__ lstart_ptr, int tt,
                                int4* __restrict__ items, int* __restrict__ nitems, int* __restrict__ perm,
                                const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ xf,
                                float* __restrict__ h, float* __restrict__ y, int* __restrict__ cnt, int ncnt) {
  griddep_wait();
  griddep_launch();  // gemm1 waits for our completion itself
  const int lstart = *lstart_ptr;
  const int tid = threadIdx.x;
  const int R = M * 8;
  if (blockIdx.x > 0) {
    const int r = blockIdx.x - 1, m = r >> 3;
    if ((r & 7) == 0) {
      __shared__ __align__(16) __nv_bfloat16 xsm[KD];
      const uint4* src = reinterpret_cast<const uint4*>(x + (size_t)m * KD);
      __nv_bfloat16* dst = xf + (size_t)m * KD;
      for (int i = tid; i < KD / 8; i += blockDim.x) reinterpret_cast<uint4*>(xsm)[i] = src[i];
      __syncthreads();
      for (int o = tid; o < KD; o += blockDim.x) dst[o] = xsm[osrc(o)];
    }
    const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
    if ((unsigned)(ids[r] - lstart) < 32u) {
      float4* hr = reinterpret_cast<float4*>(h + (size_t)r * 2 * KD);
      float4* yr = reinterpret_cast<float4*>(y + (size_t)r * KD);
      for (int i = tid; i < 2 * KD / 4; i += blockDim.x) hr[i] = z;
      for (int i = tid; i < KD / 4; i += blockDim.x) yr[i] = z;
    }
    const int per = (ncnt + R - 1) / R;
    const int hi = min(ncnt, (r + 1) * per);
    for (int i = r * per + tid; i < hi; i += blockDim.x) cnt[i] = 0;
    return;
  }
  __shared__ int scnt[32], start[32], fill[32];
  if (tid < 32) { scnt[tid] = 0; fill[tid] = 0; }
  __syncthreads();
  for (int r = tid; r < R; r += blockDim.x) {
    const unsigned e = (unsigned)(ids[r] - lstart);
    if (e < 32u) atomicAdd(&scnt[e], 1);
  }
  __syncthreads();
  if (tid == 0) {
    int s = 0, it = 0;
    for (int e = 0; e < 32; ++e) {
      start[e] = s;
      const int c = scnt[e];
      for (int p = 0; p < c; p += tt) items[it++] = make_int4(e, s + p, min(tt, c - p), 0);
      s += c;
    }
    *nitems = it;
  }
  __syncthreads();
  for (int r = tid; r < R; r += blockDim.x) {
    const unsigned e = (unsigned)(ids[r] - lstart);
    if (e < 32u) perm[start[e] + atomicAdd(&fill[e], 1)] = r;
  }
}

// Work = nitems x (tiles / RT) units x 64 K-chunks of 64, split evenly over all warps (stream-K).
// Each chunk: RT x (16 rows x 64 K) of weights, loaded straight into mma A fragments, DEPTH chunks in flight.
// MODE 1: partial sums go to h[route][2f + {gate, up}] (fp32, red.add) and the warp that completes a unit
// applies SwiGLU into bf16 inter (B layout). MODE 2: partial sums * gs go to y[route][f] with red.add.
template <int MODE, int RT, int DEPTH, int NT>
__global__ void __launch_bounds__(128) sk_gemm_kernel(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ gsc,
    const int4* __restrict__ items, const int* __restrict__ nitems_p, const int* __restrict__ perm,
    const __nv_bfloat16* __restrict__ X, float* __restrict__ accb, __nv_bfloat16* __restrict__ inter,
    int* __restrict__ cnt, int tiles, int log2u) {
  if (MODE == 1) {
    griddep_wait();
    griddep_launch();
  }
  const int lane = threadIdx.x & 31;
  const int gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int nw = (gridDim.x * blockDim.x) >> 5;
  const int g = lane >> 2, t = lane & 3;
  const long long T = (long long)(*nitems_p) << (log2u + 6);
  const int c0 = (int)(T * gw / nw), c1 = (int)(T * (gw + 1) / nw);
  if (c0 >= c1) return;
  const int umask = (1 << log2u) - 1;
  const MulK mk(tiles);

  const uint8_t* wp = nullptr;
  const uint8_t* sp = nullptr;
  const __nv_bfloat16* bp[NT];
  uint4 qa[DEPTH][RT];
  uint2 qs[DEPTH][RT];
  uint4 qb[DEPTH][NT][2];

  auto set_load = [&](int u) {
    const int4 it = items[u >> log2u];
    const size_t tb = (size_t)it.x * tiles + (size_t)(u & umask) * RT;
    wp = W + tb * 64 * 512 + lane * 16;
    sp = S + tb * 64 * 64 + g * 8;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int n = nt * 8 + g;
      bp[nt] = nullptr;
      if (n < it.z) {
        const int row = (MODE == 1) ? (perm[it.y + n] >> 3) : (it.y + n);
        bp[nt] = X + (size_t)row * KD + t * 16;
      }
    }
  };
#define SK_LOADW(C, D)                                                                 \
  {                                                                                    \
    const int c_ = (C);                                                                \
    const int kc = c_ & 63;                                                            \
    if (kc == 0 || c_ == c0) set_load(c_ >> 6);                                        \
    _Pragma("unroll") for (int r = 0; r < RT; ++r) {                                   \
      qa[D][r] = ldg_stream(wp + (size_t)(kc * RT + r) * 512);                         \
      qs[D][r] = ldg_stream2(sp + (size_t)(kc * RT + r) * 64);                         \
    }                                                                                  \
  }
#define SK_LOADB(C, D)                                                                 \
  {                                                                                    \
    const int kc = (C) & 63;                                                           \
    _Pragma("unroll") for (int nt = 0; nt < NT; ++nt) {                                \
      if (bp[nt] != nullptr) {                                                         \
        const uint4* b_ = reinterpret_cast<const uint4*>(bp[nt] + kc * 64);            \
        qb[D][nt][0] = (MODE == 1) ? __ldg(b_) : __ldcg(b_);                           \
        qb[D][nt][1] = (MODE == 1) ? __ldg(b_ + 1) : __ldcg(b_ + 1);                   \
      } else {                                                                         \
        qb[D][nt][0] = make_uint4(0, 0, 0, 0);                                         \
        qb[D][nt][1] = make_uint4(0, 0, 0, 0);                                         \
      }                                                                                \
    }                                                                                  \
  }
#define SK_LOAD(C, D) { SK_LOADW(C, D) SK_LOADB(C, D) }

  float acc[RT][NT][4];
#pragma unroll
  for (int r = 0; r < RT; ++r)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[r][nt][i] = 0.f;

#pragma unroll
  for (int d = 0; d < DEPTH; ++d)
    if (c0 + d < c1) SK_LOADW(c0 + d, d)
  if (MODE == 2) {
    griddep_wait();
    griddep_launch();
  }
#pragma unroll
  for (int d = 0; d < DEPTH; ++d)
    if (c0 + d < c1) SK_LOADB(c0 + d, d)

  int ustart = c0;
  for (int base = c0; base < c1; base += DEPTH) {
#pragma unroll
    for (int d = 0; d < DEPTH; ++d) {
      const int c = base + d;
      if (c < c1) {
#pragma unroll
        for (int r = 0; r < RT; ++r) {
          const uint4 q = qa[d][r];
          const uint2 sc = qs[d][r];
          const uint32_t g01 = scale_pair(prmt(sc.x, 0x4140), mk), g23 = scale_pair(prmt(sc.x, 0x4342), mk);
          const uint32_t h01 = scale_pair(prmt(sc.y, 0x4140), mk), h23 = scale_pair(prmt(sc.y, 0x4342), mk);
          uint32_t a[4];
          dequant(q.x, g01, h01, a, mk);
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) mma16816(acc[r][nt], a, qb[d][nt][0].x, qb[d][nt][0].y);
          dequant(q.y, g01, h01, a, mk);
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) mma16816(acc[r][nt], a, qb[d][nt][0].z, qb[d][nt][0].w);
          dequant(q.z, g23, h23, a, mk);
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) mma16816(acc[r][nt], a, qb[d][nt][1].x, qb[d][nt][1].y);
          dequant(q.w, g23, h23, a, mk);
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) mma16816(acc[r][nt], a, qb[d][nt][1].z, qb[d][nt][1].w);
        }
        if ((c & 63) == 63 || c == c1 - 1) {
          const int u = c >> 6, nch = c - ustart + 1;
          const int4 it = items[u >> log2u];
          const int tile0 = (u & umask) * RT;
          const float gs = gsc[it.x];
          int rr[NT][2];
#pragma unroll
          for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
              const int n = nt * 8 + 2 * t + hh;
              rr[nt][hh] = (n < it.z) ? perm[it.y + n] : -1;
            }
          if (MODE == 2) {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
#pragma unroll
              for (int r = 0; r < RT; ++r) {
                const int f = 16 * (tile0 + r) + g;
#pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                  if (rr[nt][hh] >= 0) {
                    red_add(accb + (size_t)rr[nt][hh] * KD + f, acc[r][nt][hh] * gs);
                    red_add(accb + (size_t)rr[nt][hh] * KD + f + 8, acc[r][nt][2 + hh] * gs);
                  }
                }
              }
          } else if (nch == 64) {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
#pragma unroll
              for (int r = 0; r < RT; ++r) {
                const int o = opos(8 * (tile0 + r) + g);
#pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                  if (rr[nt][hh] >= 0) {
                    const float gt = acc[r][nt][hh] * gs, up = acc[r][nt][2 + hh] * gs;
                    inter[(size_t)(it.y + nt * 8 + 2 * t + hh) * KD + o] = __float2bfloat16(__fdividef(gt, 1.f + __expf(-gt)) * up);
                  }
                }
              }
          } else {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
#pragma unroll
              for (int r = 0; r < RT; ++r) {
                const int f = 8 * (tile0 + r) + g;
#pragma unroll
                for (int hh = 0; hh < 2; ++hh)
                  if (rr[nt][hh] >= 0)
                    red_add2(accb + (size_t)rr[nt][hh] * 2 * KD + 2 * f, acc[r][nt][hh], acc[r][nt][2 + hh]);
              }
            __threadfence();
            __syncwarp();
            int last = 0;
            if (lane == 0) last = (atomicAdd(cnt + u, nch) + nch == 64);
            last = __shfl_sync(0xffffffffu, last, 0);
            if (last) {
              __threadfence();
#pragma unroll
              for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                for (int r = 0; r < RT; ++r) {
                  const int f = 8 * (tile0 + r) + g;
                  const int o = opos(f);
#pragma unroll
                  for (int hh = 0; hh < 2; ++hh) {
                    if (rr[nt][hh] >= 0) {
                      const float2 v = __ldcg(reinterpret_cast<const float2*>(accb + (size_t)rr[nt][hh] * 2 * KD + 2 * f));
                      const float gt = v.x * gs, up = v.y * gs;
                      inter[(size_t)(it.y + nt * 8 + 2 * t + hh) * KD + o] =
                          __float2bfloat16(__fdividef(gt, 1.f + __expf(-gt)) * up);
                    }
                  }
                }
            }
          }
#pragma unroll
          for (int r = 0; r < RT; ++r)
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
#pragma unroll
              for (int i = 0; i < 4; ++i) acc[r][nt][i] = 0.f;
          ustart = c + 1;
        }
        if (c + DEPTH < c1) SK_LOAD(c + DEPTH, d)
      }
    }
  }
#undef SK_LOAD
#undef SK_LOADW
#undef SK_LOADB
}

template <int MODE, int RT, int DEPTH, int NT>
static void launch_sk(torch::Tensor W, torch::Tensor S, torch::Tensor gs, torch::Tensor items, torch::Tensor nitems,
                      torch::Tensor perm, torch::Tensor X, torch::Tensor accb, torch::Tensor inter, torch::Tensor cnt,
                      int tiles, int sms) {
  int log2u = 0;
  while ((RT << log2u) < tiles) ++log2u;
  // One wave: stream-K splits the work evenly, so a partial second wave would double the time.
  static int occ = 0;
  if (occ == 0) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, sk_gemm_kernel<MODE, RT, DEPTH, NT>, 128, 0);
  const int blocks = sms * occ;
  launch_pdl(sk_gemm_kernel<MODE, RT, DEPTH, NT>, dim3(blocks), dim3(128), 0,
             W.data_ptr<uint8_t>(), S.data_ptr<uint8_t>(), gs.data_ptr<float>(),
             reinterpret_cast<const int4*>(items.data_ptr<int>()), nitems.data_ptr<int>(), perm.data_ptr<int>(),
             reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()), accb.data_ptr<float>(),
             reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()), cnt.data_ptr<int>(), tiles, log2u);
}

void route_sk(torch::Tensor ids, torch::Tensor x, torch::Tensor items, torch::Tensor nitems, torch::Tensor perm,
              torch::Tensor xf, torch::Tensor h, torch::Tensor y, torch::Tensor cnt, int64_t tt, torch::Tensor lstart) {
  const int M = x.size(0);
  launch_pdl(route_sk_kernel, dim3(1 + 8 * M), dim3(512), 0,
             (const int*)ids.data_ptr<int>(), M, (const int*)lstart.data_ptr<int>(), (int)tt,
             reinterpret_cast<int4*>(items.data_ptr<int>()), nitems.data_ptr<int>(), perm.data_ptr<int>(),
             reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<__nv_bfloat16*>(xf.data_ptr()),
             h.data_ptr<float>(), y.data_ptr<float>(), cnt.data_ptr<int>(), (int)cnt.numel());
}

// RT = 4 row tiles (64 rows) per warp and DEPTH = 1; NT n-tiles of 8 tokens per item share each A fragment.
void gemm_sk(int64_t mode, int64_t nt, torch::Tensor W, torch::Tensor S, torch::Tensor gs, torch::Tensor items,
             torch::Tensor nitems, torch::Tensor perm, torch::Tensor X, torch::Tensor accb, torch::Tensor inter,
             torch::Tensor cnt, int64_t tiles, int64_t sms) {
#define SK_CASE(MD, N) \
  if (mode == MD && nt == N) return launch_sk<MD, 4, 1, N>(W, S, gs, items, nitems, perm, X, accb, inter, cnt, (int)tiles, (int)sms);
  SK_CASE(1, 1) SK_CASE(2, 1) SK_CASE(1, 2) SK_CASE(2, 2)
#undef SK_CASE
  TORCH_CHECK(false, "bad sk config");
}
"""


def _wgmma_defs_mb(top=64):
    out = []
    for n in range(8, max(72, top + 8), 8):
        nd = n // 2
        d = ",".join(f"%{i}" for i in range(nd))
        a = ",".join(f"%{nd + i}" for i in range(4))
        dcon = ", ".join(f'"+f"(d[{i}])' for i in range(nd))
        out.append(
            f"template <> __device__ __forceinline__ void wgmma_rs<{n}>(float* d, const uint32_t* a, uint64_t desc) {{\n"
            f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, 1, 0;\\n"\n'
            f'    "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{d}}}, {{{a}}}, %{nd + 4}, p, 1, 1, 0;\\n}}\\n"\n'
            f'    : {dcon}\n'
            f'    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));\n}}')
    return "\n".join(out)


MK_SRC = MK_SRC.replace("@@WGMMA_DEFS@@", _wgmma_defs_mb())

MK_CPP = r"""
void mk_run(int64_t stages, torch::Tensor W13, torch::Tensor W2, torch::Tensor gs13, torch::Tensor gs2,
            torch::Tensor ids, torch::Tensor tw, torch::Tensor nw, torch::Tensor x, torch::Tensor inter,
            torch::Tensor y, torch::Tensor gss, torch::Tensor out, torch::Tensor gbar, torch::Tensor lstart,
            double eps, int64_t sms);
void gemm_wg(int64_t mode, int64_t tt, int64_t stages, torch::Tensor W, torch::Tensor S, torch::Tensor gs,
             torch::Tensor items, torch::Tensor perm, torch::Tensor X, torch::Tensor out, int64_t tiles);
void mb_route(torch::Tensor ids, torch::Tensor lstart, torch::Tensor items, torch::Tensor perm, int64_t tt);
void mb_norm_sum(torch::Tensor y, torch::Tensor nw, torch::Tensor tw, torch::Tensor ids, torch::Tensor out,
                 double eps, torch::Tensor lo);
void route_sk(torch::Tensor ids, torch::Tensor x, torch::Tensor items, torch::Tensor nitems, torch::Tensor perm,
              torch::Tensor xf, torch::Tensor h, torch::Tensor y, torch::Tensor cnt, int64_t tt, torch::Tensor lstart);
void gemm_sk(int64_t mode, int64_t nt, torch::Tensor W, torch::Tensor S, torch::Tensor gs, torch::Tensor items,
             torch::Tensor nitems, torch::Tensor perm, torch::Tensor X, torch::Tensor accb, torch::Tensor inter,
             torch::Tensor cnt, int64_t tiles, int64_t sms);
"""

_MK = None


def _mk():
    global _MK
    if _MK is None:
        with _build_lock("mk"):
            if _MK is None:
                _MK = load_inline(name="muse_layer_mk_v3_l12", cpp_sources=MK_CPP, cuda_sources=MK_SRC,
                                  functions=["mk_run", "gemm_wg", "mb_route", "mb_norm_sum", "route_sk", "gemm_sk"],
                                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    return _MK


def _korig_mk(k, device):
    kk = torch.arange(k, device=device)
    w = kk % 32
    return (kk - w) + w // 2 + 16 * (w % 2)


# Where target bit tgt of A register i is stored in the packed word (see the mk / mb2 dequant, moe part
# 2ba87cb9f81f): registers 0-2 rotate the word left by 0, 10 and 13; register 3 is ((q & 0x001B001B) * 0x1084) & K,
# a carry-free sum of the masked bits shifted by 2, 7 and 12, of which exactly one copy of each bit lands in K.
_SRC3 = {6: 4, 7: 0, 8: 1, 15: 3, 22: 20, 23: 16, 24: 17, 31: 19}


def _code_src(i, tgt):
    return _SRC3[tgt] if i == 3 else (tgt - (0, 10, 13)[i]) % 32


def _pack_codes_mk(w, korig):
    """moe_best's _pack_codes: uint8 [R, K/2] packed E2M1 -> [R/16, K/64, 32 lanes, 16 bytes], a bit permutation."""
    rows, k = w.shape[0], w.shape[1] * 2
    codes = torch.stack((w & 15, w >> 4), dim=-1).view(rows, k)[:, korig]
    a = codes.view(rows // 16, 2, 8, k // 64, 4, 2, 4, 2)  # tile, rh, g, kg, j, kh, t, kl
    p = a.permute(0, 3, 2, 6, 4, 7, 5, 1).reshape(rows // 16, k // 64, 32, 4, 8)
    p = p.to(torch.int64)
    out = torch.zeros(p.shape[:-1], dtype=torch.int64, device=p.device)
    for n in range(8):
        i, h = n % 4, n // 4
        for b in range(4):
            tgt = (6, 7, 8, 15)[b] + 16 * h
            out |= ((p[..., n] >> b) & 1) << _code_src(i, tgt)
    by = torch.stack([(out >> (8 * j)) & 255 for j in range(4)], dim=-1).to(torch.uint8)
    by = by.reshape(rows // 64, 4, k // 64, 512).permute(0, 2, 1, 3)
    return by.reshape(rows // 16, k // 64, 32, 16).contiguous()


def _pack_scales_mk(sf):
    """moe_best's _pack_scales: E4M3 [R, K/16] -> E5M3 uint8 [R/16, K/64, 64] (bit-exact re-encoding)."""
    rows, nb = sf.shape
    b = sf.view(torch.uint8)
    b = torch.where(b == 0x80, torch.zeros_like(b), b)  # -0 -> +0
    if bool(((b & 0x80) != 0).any()) or bool(((b & 0x7F) == 0x7F).any()):
        raise ValueError("negative or NaN NVFP4 block scales are not supported")
    v = b.view(torch.float8_e4m3fn).float() * (2.0 ** -110)
    s16 = v.to(torch.bfloat16).view(torch.int16).int()
    assert bool(((s16 & 15) == 0).all()) and bool((s16 < 4096).all())
    e5 = (s16 >> 4).to(torch.uint8)
    a = e5.view(rows // 16, 2, 8, nb // 4, 4)
    a = a.permute(0, 3, 2, 1, 4).reshape(rows // 64, 4, nb // 4, 64).permute(0, 2, 1, 3)
    return a.reshape(rows // 16, nb // 4, 64).contiguous()


def _zero_dead_blocks_mk(w, sf):
    """Codes of a block whose scale is +-0 dequantize to 0 whatever they are: make them +0."""
    dead = (sf.view(torch.uint8) & 0x7F) == 0
    return torch.where(dead.repeat_interleave(8, dim=1), torch.zeros_like(w), w)


def _mk_bank(weights):
    """The tile-contiguous expert copy of moe_best's persistent kernel: [expert][tile][32 KB codes | 4 KB scales]."""
    device = weights["w13"].device
    i_dim = weights["w13"].shape[1] // 2
    korig = _korig_mk(D_EXPERT, device)
    a = torch.arange(i_dim, device=device).view(i_dim // 8, 8)
    rows13 = torch.cat((a, a + i_dim), dim=1).flatten()

    def tile_major(w, s):
        kcs = w.shape[1]
        tiles = w.shape[0]
        wc = w.view(tiles // 4, kcs, 4, 512).permute(0, 2, 1, 3).reshape(tiles, kcs * 512)
        sc = s.view(tiles // 4, kcs, 4, 64).permute(0, 2, 1, 3).reshape(tiles, kcs * 64)
        return torch.cat((wc, sc), dim=1)

    w13t, w2t, w13p, s13p, w2p, s2p = [], [], [], [], [], []
    for e in range(LOCAL_EXPERTS):
        w13p.append(_pack_codes_mk(_zero_dead_blocks_mk(weights["w13"][e], weights["w13_sf"][e])[rows13], korig))
        s13p.append(_pack_scales_mk(weights["w13_sf"][e][rows13]))
        w2p.append(_pack_codes_mk(_zero_dead_blocks_mk(weights["w2"][e], weights["w2_sf"][e]), korig))
        s2p.append(_pack_scales_mk(weights["w2_sf"][e]))
    return {
        # "w13t" / "w2t" (the persistent kernel's tile-major copy) are set by prepare from _mb2_bank.
        # moe_best's tiled-kernel layout: [expert][group of 4 tiles][k chunk][tile][512 B] codes, scales alike.
        "w13": torch.stack(w13p).contiguous(), "s13": torch.stack(s13p).contiguous(),
        "w2": torch.stack(w2p).contiguous(), "s2": torch.stack(s2p).contiguous(),
        "tiles13": 2 * i_dim // 16, "tiles2": D_EXPERT // 16,
        "gs13": (weights["w13_gs"].float() * 2.0 ** 109).contiguous(),
        "gs2": (weights["w2_gs"].float() * 2.0 ** 109).contiguous(),
        "gbar": torch.zeros((1,), dtype=torch.int64, device=device),
        "ecnt": torch.zeros((32,), dtype=torch.int32, device=device),  # mk kernel's per-expert gemm1 counters
        "sms": torch.cuda.get_device_properties(device).multi_processor_count,
    }


def _experts_mk(xp, tw, ids, local_start, state):
    """Up to MK_MAX_TOKENS tokens: the routed experts and the post-expert norm + weighted sum in one launch."""
    bank = state["mk"]
    m, dev = xp.shape[0], xp.device
    r = m * TOP_K
    inter = torch.empty((r, D_EXPERT), dtype=torch.bfloat16, device=dev)
    y = torch.empty((r, D_EXPERT), dtype=torch.float32, device=dev)
    gss = torch.empty((r,), dtype=torch.float32, device=dev)
    out = torch.empty((m, D_EXPERT), dtype=torch.bfloat16, device=dev)
    # mb2's copy of the same kernel (math on, 3 stages): the tile-major copy is the same in both layouts
    _mb2().mk_run(1, 3, bank["w13t"], bank["w2t"], bank["gs13"], bank["gs2"], ids, tw, state["post_expert_gain"],
                  xp, inter, y, gss, out, bank["gbar"], bank["ecnt"], MK_EC, local_start, POST_NORM_EPS, bank["sms"], y, y, y, 0.0, 0, 1, y, 0)
    return out


def _experts_mk_prep(pr, local_start, state, fuse=False, pfu_bytes=0):
    """Up to MK_MAX_TOKENS tokens: routing, the pre-expert norm, the routed experts and the post-expert norm +
    weighted sum in one launch, straight from the pooler + router GEMV's FP32 rows. Returns (out, topk_ids).
    fuse: the norm + weighted sum is left to the unpooler GEMV (dgemv_norm); returns ((y, gss, tw), topk_ids)."""
    bank = state["mk"]
    m, dev = pr.shape[0], pr.device
    r = m * TOP_K
    ids = torch.empty((m, TOP_K), dtype=torch.int32, device=dev)
    inter = torch.empty((r, D_EXPERT), dtype=torch.bfloat16, device=dev)
    y = torch.empty((r, D_EXPERT), dtype=torch.float32, device=dev)
    gss = torch.empty((r,), dtype=torch.float32, device=dev)
    out = torch.empty((m, D_EXPERT), dtype=torch.bfloat16, device=dev)
    tw = torch.empty((m, TOP_K), dtype=torch.float32, device=dev) if fuse else gss
    _mb2().mk_run(1, 3, bank["w13t"], bank["w2t"], bank["gs13"], bank["gs2"], ids, tw, state["post_expert_gain"],
                  out, inter, y, gss, out, bank["gbar"], bank["ecnt"], MK_EC, local_start, POST_NORM_EPS, bank["sms"], pr,
                  state["pre_expert_gain"], state["router_bias"], ROUTER_MULTIPLIER, MK_PREP_MODE, 0 if fuse else 1,
                  state["packed"]["u"] if pfu_bytes else pr, pfu_bytes)
    return ((y, gss, tw) if fuse else out), ids


MK_MAX_TOKENS = 8
# gemm2 waits per expert on a counter of its gemm1 tiles instead of a grid barrier (moe part 1e8ff9f937fa).
MK_EC = 1
# Up to MK_MAX_TOKENS tokens the routing and the pre-expert norm run in the mk kernel's prologue (no moe_prep8).
MK_PREP = True
# PREP 2 + fused norm, up to MK_PREFETCH_U_MAX tokens: mk L2-prefetches the unpooler's weight slice after its wait, while the routing runs.
# At verify 1 (8 tokens) the prefetch measured no gain (x0.996-1.000), at decode 1 +0.3%.
MK_PREFETCH_U_MAX = 1
MK_PREP_MODE = 2  # 1: cooperative launch; 2: programmatic launch behind the pr GEMV, bias loads before the wait
# Up to MK_MAX_TOKENS tokens the post-expert norm + weighted sum runs in the unpooler GEMV's prologue (dgemv_norm), so
# the mk kernel ends without its final grid barrier.
MK_FUSE_NORM = True
# Its (m-tiles per warp, warps, 128-wide K stages). mk triggers it at its gemm1 -> gemm2 boundary: one CTA per SM
# fits beside mk and loads its weights during gemm2, and also prefetches to L2 those of a CTA 128 later, which
# can start only once mk's CTAs exit.
MK_FUSE_U_CFG = (1, 8, 2)
MK_FUSE_U1_CFG = (1, 4, 1)  # T = 1 only: 4 warps, 1 stage


def _wgmma_ss(n):
    """wgmma m64n{n}k16 (bf16 in, FP32 accumulate) with both operands from shared memory descriptors."""
    nreg = n // 2
    regs = ",".join(f"%{i}" for i in range(nreg))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nreg))
    return f"""
__device__ __forceinline__ void wgmma_n{n}(float* d, uint64_t da, uint64_t db) {{
    asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nreg + 2}, 0;\\n"
                 "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{nreg}, %{nreg + 1}, p, 1, 1, 0, 0;\\n}}\\n"
                 : {outs}
                 : "l"(da), "l"(db), "r"(1));
}}
"""


# proj_best's TMA + wgmma swap-AB dense kernel (W rows on the wgmma M side, 64 per block; the token rows of x on
# N; K-major tiles of 64 k with a 128B swizzle in an mbarrier ring fed by a TMA producer warpgroup; split-K S as a
# cluster that exchanges partials through distributed shared memory). Changed from proj_best: FP32 output.
PWG_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>

__device__ __forceinline__ void mb_wait(uint32_t bar, uint32_t ph) {
    asm volatile("{\n.reg .pred p;\nWAIT_%=:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
                 "@!p bra WAIT_%=;\n}" :: "r"(bar), "r"(ph) : "memory");
}

__device__ __forceinline__ uint64_t sdesc(uint32_t addr) {
    // K-major, 128B swizzle: SBO = 1024 B (8 rows x 128 B), LBO unused (1).
    return (uint64_t)((addr & 0x3FFFF) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
""" + _wgmma_ss(16) + _wgmma_ss(32) + _wgmma_ss(128) + r"""
template <int MB>
__device__ __forceinline__ void wgmma_t(float* d, uint64_t da, uint64_t db) {
    if (MB == 16) wgmma_n16(d, da, db);
    else if (MB == 32) wgmma_n32(d, da, db);
    else wgmma_n128(d, da, db);
}

__device__ __forceinline__ void cluster_sync_all() {
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}

// Block (group, s): W rows [group*64, +64) against all m token rows of x, over k tiles [s*KT/S, (s+1)*KT/S) of
// 64. Warpgroup 0 is the TMA producer (one thread), warpgroup 1 the consumer. The S split blocks form a cluster;
// each owns 1/S of the token columns of the tile and receives the other blocks' partials for them through
// distributed shared memory, then stores its FP32 outputs.
// PK: the weights come pre-packed (wp, [N / 64][KT][64 x 64] in the 128B-swizzled smem layout), each stage's
// tile one contiguous 8 KB bulk copy instead of 64 rows of 128 B.
template <int MB, int S, int ST, bool PK = false>
__global__ void __launch_bounds__(256, 1) pwg_kernel(const __grid_constant__ CUtensorMap tw,
                                                     const __grid_constant__ CUtensorMap tx,
                                                     float* __restrict__ out, int m, int N, int KT, int trig,
                                                     const __nv_bfloat16* __restrict__ wp) {
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    constexpr int WB = 64 * 128;
    constexpr int XB = MB * 128;
    constexpr int SB = WB + XB;
    const uint32_t raw = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
    const uint32_t base = (raw + 1023) & ~1023u;
    const uint32_t bars = base + ST * SB;  // full[ST], empty[ST]
    const int group = blockIdx.x / S, s = blockIdx.x - group * S;
    const int kt0 = s * KT / S, nk = (s + 1) * KT / S - kt0;
    const int n0 = group * 64;
    if (threadIdx.x == 0) {
        for (int i = 0; i < ST; ++i) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bars + 8 * i) : "memory");
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bars + 8 * (ST + i)), "r"(4) : "memory");
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    if (threadIdx.x < 128) {
        if (threadIdx.x == 0) {
            uint64_t pol;
            asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
            // PDL: the first ST stages' weight tiles go out before waiting for the kernel that writes x.
            const int npre = nk < ST ? nk : ST;
            for (int i = 0; i < npre; ++i) {
                const uint32_t fb = bars + 8 * i;
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                             :: "r"(fb), "r"(WB + m * 128) : "memory");
                if (PK)
                    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                                 " [%0], [%1], 8192, [%2], %3;"
                                 :: "r"(base + i * SB), "l"(wp + ((size_t)group * KT + kt0 + i) * 4096), "r"(fb), "l"(pol)
                                 : "memory");
                else
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                             " [%0], [%1, {%2, %3}], [%4], %5;"
                             :: "r"(base + i * SB), "l"(&tw), "r"((kt0 + i) * 64), "r"(n0), "r"(fb), "l"(pol) : "memory");
            }
            asm volatile("griddepcontrol.wait;" ::: "memory");
            for (int i = 0; i < npre; ++i)
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
                             " [%0], [%1, {%2, %3}], [%4];"
                             :: "r"(base + i * SB + WB), "l"(&tx), "r"((kt0 + i) * 64), "r"(0), "r"(bars + 8 * i) : "memory");
            for (int i = npre; i < nk; ++i) {
                const int st = i % ST;
                mb_wait(bars + 8 * (ST + st), ((i / ST) & 1) ^ 1);
                const uint32_t fb = bars + 8 * st;
                // x's box is exactly m rows; smem rows >= m only feed output columns that are dropped.
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                             :: "r"(fb), "r"(WB + m * 128) : "memory");
                const int kc = (kt0 + i) * 64;
                if (PK)
                    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                                 " [%0], [%1], 8192, [%2], %3;"
                                 :: "r"(base + st * SB), "l"(wp + ((size_t)group * KT + kt0 + i) * 4096), "r"(fb), "l"(pol)
                                 : "memory");
                else
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                             " [%0], [%1, {%2, %3}], [%4], %5;"
                             :: "r"(base + st * SB), "l"(&tw), "r"(kc), "r"(n0), "r"(fb), "l"(pol) : "memory");
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
                             " [%0], [%1, {%2, %3}], [%4];"
                             :: "r"(base + st * SB + WB), "l"(&tx), "r"(kc), "r"(0), "r"(fb) : "memory");
            }
            // trig: let the next kernel launch once every block has issued its loads
            if (trig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        }
        __syncwarp();
        // The producer only joins the cluster barriers of the split-K exchange below.
        if (S > 1) { cluster_sync_all(); cluster_sync_all(); }
        return;
    }
    float acc[MB / 2];
#pragma unroll
    for (int i = 0; i < MB / 2; ++i) acc[i] = 0.f;
    const int tid = threadIdx.x - 128;
    {
        const int lane = threadIdx.x & 31;
        for (int i = 0; i < nk; ++i) {
            const int st = i % ST;
            mb_wait(bars + 8 * st, (i / ST) & 1);
            asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
            const uint32_t a = base + st * SB, b = a + WB;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) wgmma_t<MB>(acc, sdesc(a + kk * 32), sdesc(b + kk * 32));
            asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
            if (i > 0 && lane == 0) {
                const uint32_t eb = bars + 8 * (ST + (i - 1) % ST);
                asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(eb) : "memory");
            }
        }
        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    }
    // acc[4j + e]: W row 16*w + g (+8 for e >= 2), token 8j + 2q (+1 for odd e).
    constexpr int J = MB / 8;
    const int w = tid >> 5, g = (tid & 31) >> 2, q = tid & 3;
    if (S > 1) {
        constexpr int JM = (J + S - 1) / S;
        cluster_sync_all();  // every block of the cluster is done with its pipeline
#pragma unroll
        for (int j = 0; j < J; ++j) {
            int o = 0;
#pragma unroll
            for (int r = 1; r < S; ++r) if (j >= r * J / S) o = r;
            if (o != s) {
                const uint32_t loc = base + (uint32_t)(((s * JM + (j - o * J / S)) * 128 + tid) * 16);
                uint32_t ra;
                asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(loc), "r"(o));
                asm volatile("st.shared::cluster.v4.f32 [%0], {%1,%2,%3,%4};"
                             :: "r"(ra), "f"(acc[4 * j]), "f"(acc[4 * j + 1]), "f"(acc[4 * j + 2]), "f"(acc[4 * j + 3])
                             : "memory");
            }
        }
        cluster_sync_all();
        const float4* recv = reinterpret_cast<const float4*>(smem_raw + (base - raw));
#pragma unroll
        for (int j = 0; j < J; ++j) {
            int o = 0;
#pragma unroll
            for (int r = 1; r < S; ++r) if (j >= r * J / S) o = r;
            if (o == s) {
#pragma unroll
                for (int src = 0; src < S; ++src) {
                    if (src != s) {
                        const float4 t = recv[(src * JM + (j - o * J / S)) * 128 + tid];
                        acc[4 * j] += t.x; acc[4 * j + 1] += t.y; acc[4 * j + 2] += t.z; acc[4 * j + 3] += t.w;
                    }
                }
            }
        }
    }
    const int r0 = n0 + 16 * w + g;
#pragma unroll
    for (int j = 0; j < J; ++j) {
        int o = 0;
#pragma unroll
        for (int r = 1; r < S; ++r) if (j >= r * J / S) o = r;
        if (o != s) continue;
        const int tok = 8 * j + 2 * q;
        if (tok < m) {
            out[(size_t)tok * N + r0] = acc[4 * j];
            out[(size_t)tok * N + r0 + 8] = acc[4 * j + 2];
        }
        if (tok + 1 < m) {
            out[(size_t)(tok + 1) * N + r0] = acc[4 * j + 1];
            out[(size_t)(tok + 1) * N + r0 + 8] = acc[4 * j + 3];
        }
    }
}

// BF16 O projection: preload eight exact W tiles before PDL wait; ring the other eight while computing.
// Separate W and X issuer warps allow W streaming to overlap the first-half WGMMA.
__global__ void __launch_bounds__(256,1) ohybrid_kernel(
    const __grid_constant__ CUtensorMap tx, const __nv_bfloat16* __restrict__ wp,
    float* __restrict__ out, int m, int N, int trig) {
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    constexpr int MB=32, S=1, WB=8192, WS=8, XB=MB*128, XS=2;
    const uint32_t raw=(uint32_t)__cvta_generic_to_shared(smem_raw);
    const uint32_t base=(raw+1023)&~1023u;
    const uint32_t xbase=base+WS*WB;
    const uint32_t wf=xbase+XS*XB, we=wf+WS*8, xf=we+WS*8, xe=xf+XS*8;
    const int group=blockIdx.x, s=0, n0=group*64;
    if(threadIdx.x==0){
        for(int j=0;j<WS;++j){
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"::"r"(wf+8*j):"memory");
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"::"r"(we+8*j):"memory");
        }
        for(int j=0;j<XS;++j){
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"::"r"(xf+8*j):"memory");
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"::"r"(xe+8*j):"memory");
        }
        asm volatile("fence.mbarrier_init.release.cluster;":::"memory");
        asm volatile("fence.proxy.async.shared::cta;":::"memory");
    }
    __syncthreads();
    if(threadIdx.x<128){
        if(threadIdx.x==0){
            uint64_t pol;
            asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(pol));
            for(int j=0;j<WS;++j){
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 8192;"::"r"(wf+8*j):"memory");
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                             " [%0], [%1], 8192, [%2], %3;"
                             ::"r"(base+j*WB),"l"(wp+((size_t)group*16+j)*4096),"r"(wf+8*j),"l"(pol):"memory");
            }
            asm volatile("griddepcontrol.wait;":::"memory");
            for(int j=0;j<WS;++j){
                mb_wait(we+8*j,0);
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 8192;"::"r"(wf+8*j):"memory");
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                             " [%0], [%1], 8192, [%2], %3;"
                             ::"r"(base+j*WB),"l"(wp+((size_t)group*16+WS+j)*4096),"r"(wf+8*j),"l"(pol):"memory");
            }
        }
        if(threadIdx.x==32){
            asm volatile("griddepcontrol.wait;":::"memory");
            for(int i=0;i<16;++i){
                const int st=i%XS;
                if(i>=XS) mb_wait(xe+8*st,((i/XS)-1)&1);
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                             ::"r"(xf+8*st),"r"(m*128):"memory");
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
                             " [%0], [%1, {%2, %3}], [%4];"
                             ::"r"(xbase+st*XB),"l"(&tx),"r"(i*64),"r"(0),"r"(xf+8*st):"memory");
            }
            if(trig) asm volatile("griddepcontrol.launch_dependents;":::"memory");
        }
        __syncwarp();
        return;
    }
    float acc[MB/2];
#pragma unroll
    for(int i=0;i<MB/2;++i) acc[i]=0.f;
    const int tid=threadIdx.x-128;
    for(int i=0;i<16;++i){
        const int ws=i%WS, xs=i%XS;
        mb_wait(wf+8*ws,i/WS);
        mb_wait(xf+8*xs,(i/XS)&1);
        asm volatile("wgmma.fence.sync.aligned;":::"memory");
#pragma unroll
        for(int kk=0;kk<4;++kk) wgmma_t<MB>(acc,sdesc(base+ws*WB+kk*32),sdesc(xbase+xs*XB+kk*32));
        asm volatile("wgmma.commit_group.sync.aligned;":::"memory");
        asm volatile("wgmma.wait_group.sync.aligned 1;":::"memory");
        if(i>0 && threadIdx.x==128){
            const int prev=i-1;
            asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"::"r"(xe+8*(prev%XS)):"memory");
            if(prev<WS) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"::"r"(we+8*(prev%WS)):"memory");
        }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");
    if(threadIdx.x==128)
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"::"r"(xe+8*((16-1)%XS)):"memory");
    // acc[4j + e]: W row 16*w + g (+8 for e >= 2), token 8j + 2q (+1 for odd e).
    constexpr int J = MB / 8;
    const int w = tid >> 5, g = (tid & 31) >> 2, q = tid & 3;
    if (S > 1) {
        constexpr int JM = (J + S - 1) / S;
        cluster_sync_all();  // every block of the cluster is done with its pipeline
#pragma unroll
        for (int j = 0; j < J; ++j) {
            int o = 0;
#pragma unroll
            for (int r = 1; r < S; ++r) if (j >= r * J / S) o = r;
            if (o != s) {
                const uint32_t loc = base + (uint32_t)(((s * JM + (j - o * J / S)) * 128 + tid) * 16);
                uint32_t ra;
                asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(loc), "r"(o));
                asm volatile("st.shared::cluster.v4.f32 [%0], {%1,%2,%3,%4};"
                             :: "r"(ra), "f"(acc[4 * j]), "f"(acc[4 * j + 1]), "f"(acc[4 * j + 2]), "f"(acc[4 * j + 3])
                             : "memory");
            }
        }
        cluster_sync_all();
        const float4* recv = reinterpret_cast<const float4*>(smem_raw + (base - raw));
#pragma unroll
        for (int j = 0; j < J; ++j) {
            int o = 0;
#pragma unroll
            for (int r = 1; r < S; ++r) if (j >= r * J / S) o = r;
            if (o == s) {
#pragma unroll
                for (int src = 0; src < S; ++src) {
                    if (src != s) {
                        const float4 t = recv[(src * JM + (j - o * J / S)) * 128 + tid];
                        acc[4 * j] += t.x; acc[4 * j + 1] += t.y; acc[4 * j + 2] += t.z; acc[4 * j + 3] += t.w;
                    }
                }
            }
        }
    }
    const int r0 = n0 + 16 * w + g;
#pragma unroll
    for (int j = 0; j < J; ++j) {
        int o = 0;
#pragma unroll
        for (int r = 1; r < S; ++r) if (j >= r * J / S) o = r;
        if (o != s) continue;
        const int tok = 8 * j + 2 * q;
        if (tok < m) {
            out[(size_t)tok * N + r0] = acc[4 * j];
            out[(size_t)tok * N + r0 + 8] = acc[4 * j + 2];
        }
        if (tok + 1 < m) {
            out[(size_t)(tok + 1) * N + r0] = acc[4 * j + 1];
            out[(size_t)(tok + 1) * N + r0 + 8] = acc[4 * j + 3];
        }
    }
}

static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;

static CUtensorMap make_map(const void* p, uint64_t inner, uint64_t outer, uint32_t box_in, uint32_t box_out) {
    if (!g_encode) {
        cudaDriverEntryPointQueryResult q;
        void* fn = nullptr;
        cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q);
        TORCH_CHECK(fn != nullptr, "no cuTensorMapEncodeTiled");
        g_encode = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(fn);
    }
    CUtensorMap mp;
    cuuint64_t dims[2] = {inner, outer};
    cuuint64_t strides[1] = {inner * 2};
    cuuint32_t box[2] = {box_in, box_out};
    cuuint32_t es[2] = {1, 1};
    CUresult r = g_encode(&mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(p), dims, strides, box, es,
                          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                          CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
    return mp;
}


template<int XS>
static void ohybrid_t(const torch::Tensor& Wp,const torch::Tensor& x,torch::Tensor& out,int trig){
    const int m=x.size(0), N=out.size(1), K=x.size(1);
    TORCH_CHECK(m<=32 && K==1024 && N==8192 && Wp.numel()==(size_t)N*K &&
                x.is_contiguous() && out.scalar_type()==torch::kFloat32,"ohybrid shape");
    const CUtensorMap tx=make_map(x.data_ptr(),K,m,64,m);
    auto kern=ohybrid_kernel;
    constexpr size_t smem=8*8192+2*32*128+160+1024;
    static bool attr_set=false;
    if(!attr_set){cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)smem);attr_set=true;}
    cudaLaunchConfig_t lc={};lc.gridDim=dim3(N/64);lc.blockDim=dim3(256);
    lc.dynamicSmemBytes=smem;lc.stream=at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute at;
    at.id=cudaLaunchAttributeProgrammaticStreamSerialization;
    at.val.programmaticStreamSerializationAllowed=1;
    lc.attrs=&at;lc.numAttrs=1;
    cudaError_t err=cudaLaunchKernelEx(&lc,kern,tx,
        reinterpret_cast<const __nv_bfloat16*>(Wp.data_ptr()),out.data_ptr<float>(),m,N,trig);
    TORCH_CHECK(err==cudaSuccess,"ohybrid launch: ",cudaGetErrorString(err));
}
void ohybrid(torch::Tensor Wp,torch::Tensor x,torch::Tensor out,int64_t trig){
    ohybrid_t<2>(Wp,x,out,(int)trig);
}

template <int MB, int S, int BPS, bool PK = false>
static void pwg_t(const torch::Tensor& W, const torch::Tensor& x, torch::Tensor& out, int trig,
                  const __nv_bfloat16* wp = nullptr) {
    constexpr int ST = (227 * 1024 / BPS - 2048) / ((64 + MB) * 128);
    const int m = x.size(0), N = out.size(1), K = x.size(1);
    const CUtensorMap tw = make_map(W.data_ptr(), K, N, 64, 64);
    const CUtensorMap tx = make_map(x.data_ptr(), K, m, 64, m);
    auto kern = pwg_kernel<MB, S, ST, PK>;
    const size_t smem = (size_t)ST * (64 + MB) * 128 + 16 * ST + 1024;
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        attr_set = true;
    }
    cudaLaunchConfig_t lc = {};
    lc.gridDim = dim3((N / 64) * S);
    lc.blockDim = dim3(256);
    lc.dynamicSmemBytes = smem;
    lc.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute at[2];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = S;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[1].val.programmaticStreamSerializationAllowed = 1;
    lc.attrs = at;
    lc.numAttrs = 2;
    cudaError_t err = cudaLaunchKernelEx(&lc, kern, tw, tx, out.data_ptr<float>(), m, N, K / 64, trig, wp);
    TORCH_CHECK(err == cudaSuccess, "pwg launch: ", cudaGetErrorString(err));
}

// S: split-K cluster size; mb: token tile (>= m); bps: blocks per SM the shared-memory ring is sized for.
void pwg(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t S, int64_t mb, int64_t bps, int64_t trig) {
    const int m = x.size(0);
    TORCH_CHECK(m <= mb && out.size(1) % 64 == 0 && x.size(1) % 64 == 0 && W.is_contiguous() && x.is_contiguous() &&
                out.scalar_type() == torch::kFloat32, "pwg: unsupported shape");
#define PWGB(MB_, S_, B_) if (mb == MB_ && S == S_ && bps == B_) return pwg_t<MB_, S_, B_>(W, x, out, (int)trig);
    PWGB(16, 3, 2) PWGB(32, 1, 2) PWGB(32, 2, 2) PWGB(32, 3, 2) PWGB(16, 1, 2) PWGB(16, 2, 2) PWGB(32, 8, 2)
#undef PWGB
    TORCH_CHECK(false, "pwg: unsupported config");
}

// As pwg with pre-packed weights Wp ([N / 64][K / 64][64 x 64], swizzled) loaded by 8 KB bulk copies.
void pwgp(torch::Tensor W, torch::Tensor Wp, torch::Tensor x, torch::Tensor out, int64_t S, int64_t mb, int64_t bps,
          int64_t trig) {
    const int m = x.size(0);
    TORCH_CHECK(m <= mb && out.size(1) % 64 == 0 && x.size(1) % 64 == 0 && W.is_contiguous() && x.is_contiguous() &&
                Wp.numel() == W.numel() && out.scalar_type() == torch::kFloat32, "pwgp: unsupported shape");
    const __nv_bfloat16* wp = reinterpret_cast<const __nv_bfloat16*>(Wp.data_ptr());
#define PWGB(MB_, S_, B_) if (mb == MB_ && S == S_ && bps == B_) return pwg_t<MB_, S_, B_, true>(W, x, out, (int)trig, wp);
    PWGB(128, 3, 1)
#undef PWGB
    TORCH_CHECK(false, "pwgp: unsupported config");
}
"""

PWG_CPP = ("void ohybrid(torch::Tensor Wp, torch::Tensor x, torch::Tensor out, int64_t trig);\n"
           "void pwg(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t S, int64_t mb, int64_t bps, "
           "int64_t trig);\n"
           "void pwgp(torch::Tensor W, torch::Tensor Wp, torch::Tensor x, torch::Tensor out, int64_t S, int64_t mb, "
           "int64_t bps, int64_t trig);\n")

# Big-token swap-AB dense kernel for 64 < m <= 256: NC consumer warpgroups (64 W rows each, BM = 64 NC rows a
# block) against all m token rows (wgmma n128 / n256), TMA ring fed by one producer thread, split-K S as a
# cluster that exchanges partials through distributed shared memory, FP32 out with a row stride. PDL: the
# first stages' weight tiles are requested before griddepcontrol.wait.
BWG_SRC = r"""

__device__ __forceinline__ void bw_wait(uint32_t bar, uint32_t ph) {
    asm volatile("{\n.reg .pred p;\nWAIT_%=:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
                 "@!p bra WAIT_%=;\n}" :: "r"(bar), "r"(ph) : "memory");
}

__device__ __forceinline__ uint64_t bw_desc(uint32_t addr) {
    return (uint64_t)((addr & 0x3FFFF) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
""" + _wgmma_ss(64) + _wgmma_ss(256) + r"""
template <int MB>
__device__ __forceinline__ void bw_mma(float* d, uint64_t da, uint64_t db) {
    if (MB == 64) wgmma_n64(d, da, db);
    else if (MB == 128) wgmma_n128(d, da, db);
    else wgmma_n256(d, da, db);
}

__device__ __forceinline__ void bw_csync() {
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}

// One stage's weight tile: BM x 64 pre-packed in the 128B-swizzled smem layout, one contiguous bulk copy.
template <int WB>
__device__ __forceinline__ void bw_wload(uint32_t dst, const __nv_bfloat16* src, uint32_t fb, uint64_t pol) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                 " [%0], [%1], %2, [%3], %4;"
                 :: "r"(dst), "l"(src), "n"(WB), "r"(fb), "l"(pol) : "memory");
}

template <int CL>
__device__ __forceinline__ void bw_xload(const CUtensorMap* tx, uint32_t dst, int kc, uint32_t fb, int cl, int xh, int s) {

    if (CL > 1) {
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
                     " [%0], [%1, {%2, %3}], [%4], %5;"
                     :: "r"(dst + cl * xh * 128), "l"(tx), "r"(kc), "r"(cl * xh), "r"(fb),
                        "h"((unsigned short)(((1 << CL) - 1) << (s * CL))) : "memory");
    } else {
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
                     " [%0], [%1, {%2, %3}], [%4];"
                     :: "r"(dst), "l"(tx), "r"(kc), "r"(0), "r"(fb) : "memory");
    }
}

template <int MB, int NC, int S, int CL, int ST>
__global__ void __launch_bounds__(128 * (NC + 1), 1) bwg_kernel(const __grid_constant__ CUtensorMap tw,
                                                              const __grid_constant__ CUtensorMap tx,
                                                              void* __restrict__ out_, int ldo, int m, int KT, int trig, int xh,
                                                              const __nv_bfloat16* __restrict__ wp, int obf) {
    float* __restrict__ out = reinterpret_cast<float*>(out_);
    __nv_bfloat16* __restrict__ outb = reinterpret_cast<__nv_bfloat16*>(out_);
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    constexpr int WB = NC * 64 * 128;
    constexpr int XB = MB * 128;
    constexpr int SB = WB + XB;
    const uint32_t raw = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
    const uint32_t base = (raw + 1023) & ~1023u;
    const uint32_t bars = base + ST * SB;  // full[ST], empty[ST]
    // Cluster of S * CL blocks: rank = s * CL + cl. The CL blocks of one split share each x tile (each loads xh
    // rows and multicasts them); the S splits of one row group exchange partials.
    constexpr int CS = S * CL;
    const int rank = blockIdx.x % CS, cl = rank % CL, s = rank / CL;
    const int group = (blockIdx.x / CS) * CL + cl;
    const int xbytes = CL > 1 ? CL * xh * 128 : m * 128;
    const int kt0 = s * KT / S, nk = (s + 1) * KT / S - kt0;
    const int n0 = group * 64 * NC;
    if (threadIdx.x == 0) {
        for (int i = 0; i < ST; ++i) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bars + 8 * i) : "memory");
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bars + 8 * (ST + i)), "r"(4 * NC * CL) : "memory");
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    if (CL > 1) bw_csync();
    else __syncthreads();
    if (threadIdx.x < 128) {
        if (threadIdx.x == 0) {
            uint64_t pol;
            asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
            const int npre = nk < ST ? nk : ST;
            for (int i = 0; i < npre; ++i) {
                const uint32_t fb = bars + 8 * i;
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                             :: "r"(fb), "r"(WB + xbytes) : "memory");
                bw_wload<WB>(base + i * SB, wp + ((size_t)group * KT + kt0 + i) * (WB / 2), fb, pol);
            }
            asm volatile("griddepcontrol.wait;" ::: "memory");
            for (int i = 0; i < npre; ++i) bw_xload<CL>(&tx, base + i * SB + WB, (kt0 + i) * 64, bars + 8 * i, cl, xh, s);
            for (int i = npre; i < nk; ++i) {
                const int st = i % ST;
                bw_wait(bars + 8 * (ST + st), ((i / ST) & 1) ^ 1);
                const uint32_t fb = bars + 8 * st;
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                             :: "r"(fb), "r"(WB + xbytes) : "memory");
                const int kc = (kt0 + i) * 64;
                bw_wload<WB>(base + st * SB, wp + ((size_t)group * KT + kt0 + i) * (WB / 2), fb, pol);
                bw_xload<CL>(&tx, base + st * SB + WB, kc, fb, cl, xh, s);
            }
            if (trig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        }
        __syncwarp();
        if (S > 1) { bw_csync(); bw_csync(); }
        if (CL > 1) bw_csync();
        return;
    }
    const int c = (threadIdx.x >> 7) - 1;  // consumer warpgroup: W rows [n0 + 64 c, +64)
    float acc[MB / 2];
#pragma unroll
    for (int i = 0; i < MB / 2; ++i) acc[i] = 0.f;
    const int tid = threadIdx.x & 127;
    {
        const int lane = threadIdx.x & 31;
        for (int i = 0; i < nk; ++i) {
            const int st = i % ST;
            bw_wait(bars + 8 * st, (i / ST) & 1);
            asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
            const uint32_t a = base + st * SB + c * 8192, b = base + st * SB + WB;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) bw_mma<MB>(acc, bw_desc(a + kk * 32), bw_desc(b + kk * 32));
            asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
            // Release the previous stage: lane p arrives on the empty barrier of the split's p-th block (each
            // of the CL blocks multicasts into this stage).
            if (i > 0 && lane < CL) {
                const uint32_t eb = bars + 8 * (ST + (i - 1) % ST);
                if (CL == 1) {
                    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(eb) : "memory");
                } else {
                    uint32_t rb;
                    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(eb), "r"(s * CL + lane));
                    asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(rb) : "memory");
                }
            }
        }
        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    }
    // acc[4j + e]: W row 16*w + g (+8 for e >= 2), token 8j + 2q (+1 for odd e).
    constexpr int J = MB / 8;
    const int w = tid >> 5, g = (tid & 31) >> 2, q = tid & 3;
    if (S > 1) {
        constexpr int JM = (J + S - 1) / S;
        const uint32_t xb = base + (uint32_t)(c * S * JM * 2048);
        bw_csync();
#pragma unroll
        for (int j = 0; j < J; ++j) {
            int o = 0;
#pragma unroll
            for (int r = 1; r < S; ++r) if (j >= r * J / S) o = r;
            if (o != s) {
                const uint32_t loc = xb + (uint32_t)(((s * JM + (j - o * J / S)) * 128 + tid) * 16);
                uint32_t ra;
                asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(loc), "r"(o * CL + cl));
                asm volatile("st.shared::cluster.v4.f32 [%0], {%1,%2,%3,%4};"
                             :: "r"(ra), "f"(acc[4 * j]), "f"(acc[4 * j + 1]), "f"(acc[4 * j + 2]), "f"(acc[4 * j + 3])
                             : "memory");
            }
        }
        bw_csync();
        const float4* recv = reinterpret_cast<const float4*>(smem_raw + (xb - raw));
#pragma unroll
        for (int j = 0; j < J; ++j) {
            int o = 0;
#pragma unroll
            for (int r = 1; r < S; ++r) if (j >= r * J / S) o = r;
            if (o == s) {
#pragma unroll
                for (int src = 0; src < S; ++src) {
                    if (src != s) {
                        const float4 t = recv[(src * JM + (j - o * J / S)) * 128 + tid];
                        acc[4 * j] += t.x; acc[4 * j + 1] += t.y; acc[4 * j + 2] += t.z; acc[4 * j + 3] += t.w;
                    }
                }
            }
        }
    }
    if (NC == 1 && S == 1 && CL == 1 && obf == 2) {
        // BF16 tile [token][64 W rows] by stmatrix.trans into the drained ring (128B swizzle), then one TMA
        // tensor store through tw (the output map; rows past m are clipped)
        const int lane = tid & 31;
        asm volatile("bar.sync 1, 128;" ::: "memory");  // every wgmma of the warpgroup is done reading the ring
#pragma unroll
        for (int jp = 0; jp < J; jp += 2) {
            const int t = 8 * (jp + (lane >> 4)) + (lane & 7);
            const int ch = 2 * w + ((lane >> 3) & 1);
            const uint32_t addr = base + t * 128 + ((ch ^ (t & 7)) << 4);
            uint32_t r[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                __nv_bfloat162 h = __floats2bfloat162_rn(acc[4 * jp + 2 * u], acc[4 * jp + 2 * u + 1]);
                r[u] = *reinterpret_cast<uint32_t*>(&h);
            }
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                         :: "r"(addr), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        asm volatile("bar.sync 1, 128;" ::: "memory");
        if (tid == 0) {
            asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                         :: "l"(&tw), "r"(n0), "r"(0), "r"(base) : "memory");
            asm volatile("cp.async.bulk.commit_group;" ::: "memory");
            asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
        }
        return;
    }
    const int r0 = n0 + 64 * c + 16 * w + g;
#pragma unroll
    for (int j = 0; j < J; ++j) {
        int o = 0;
#pragma unroll
        for (int r = 1; r < S; ++r) if (j >= r * J / S) o = r;
        if (o != s) continue;
        const int tok = 8 * j + 2 * q;
        if (obf) {  // BF16 out (the o / unpooler branches at T >= 128, as SGLang keeps them)
            if (tok < m) {
                outb[(size_t)tok * ldo + r0] = __float2bfloat16_rn(acc[4 * j]);
                outb[(size_t)tok * ldo + r0 + 8] = __float2bfloat16_rn(acc[4 * j + 2]);
            }
            if (tok + 1 < m) {
                outb[(size_t)(tok + 1) * ldo + r0] = __float2bfloat16_rn(acc[4 * j + 1]);
                outb[(size_t)(tok + 1) * ldo + r0 + 8] = __float2bfloat16_rn(acc[4 * j + 3]);
            }
            continue;
        }
        if (tok < m) {
            out[(size_t)tok * ldo + r0] = acc[4 * j];
            out[(size_t)tok * ldo + r0 + 8] = acc[4 * j + 2];
        }
        if (tok + 1 < m) {
            out[(size_t)(tok + 1) * ldo + r0] = acc[4 * j + 1];
            out[(size_t)(tok + 1) * ldo + r0 + 8] = acc[4 * j + 3];
        }
    }
    if (CL > 1) bw_csync();  // peers may still arrive on this block's empty barriers
}

#define BWG_TS 1  // BF16 bwg out (o / unpooler at T 65..256) through a TMA tensor store

static PFN_cuTensorMapEncodeTiled_v12000 bw_encode = nullptr;

static CUtensorMap bw_map(const void* p, uint64_t inner, uint64_t outer, uint32_t box_in, uint32_t box_out) {
    if (!bw_encode) {
        cudaDriverEntryPointQueryResult q;
        void* fn = nullptr;
        cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q);
        TORCH_CHECK(fn != nullptr, "no cuTensorMapEncodeTiled");
        bw_encode = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(fn);
    }
    CUtensorMap mp;
    cuuint64_t dims[2] = {inner, outer};
    cuuint64_t strides[1] = {inner * 2};
    cuuint32_t box[2] = {box_in, box_out};
    cuuint32_t es[2] = {1, 1};
    CUresult r = bw_encode(&mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(p), dims, strides, box, es,
                           CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                           CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
    return mp;
}

template <int MB, int NC, int S, int CL>
static void bwg_t(const torch::Tensor& W, const torch::Tensor& x, torch::Tensor& out, int trig) {
    // W: pre-packed [N / BM][K / 64][BM x 64] (see the packer), N = W.numel() / K.
    constexpr int SB = (NC * 64 + MB) * 128;
    constexpr int ST = (227 * 1024 - 2048) / SB;
    const int m = x.size(0), K = x.size(1), N = (int)(W.numel() / K);
    // obf 2: BF16 out by one TMA tensor store per block, through tw
    const int obf = out.scalar_type() != torch::kBFloat16 ? 0
                    : (BWG_TS && NC == 1 && S == 1 && CL == 1 && out.stride(0) == N && out.size(1) == N) ? 2 : 1;
    const CUtensorMap tw = obf == 2 ? bw_map(out.data_ptr(), N, m, 64, MB) : bw_map(x.data_ptr(), K, m, 64, 8);
    const int xh = CL > 1 ? ((m + CL - 1) / CL + 7) / 8 * 8 : m;
    const CUtensorMap tx = bw_map(x.data_ptr(), K, m, 64, xh);
    auto kern = bwg_kernel<MB, NC, S, CL, ST>;
    const size_t smem = (size_t)ST * SB + 16 * ST + 1024;
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        if (S * CL > 8) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        attr_set = true;
    }
    cudaLaunchConfig_t lc = {};
    lc.gridDim = dim3((N / (64 * NC)) * S);
    lc.blockDim = dim3(128 * (NC + 1));
    lc.dynamicSmemBytes = smem;
    lc.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute at[2];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = S * CL;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[1].val.programmaticStreamSerializationAllowed = 1;
    lc.attrs = at;
    lc.numAttrs = 2;
    cudaError_t err = cudaLaunchKernelEx(&lc, kern, tw, tx, out.data_ptr(), (int)out.stride(0), m, K / 64, trig, xh,
                                         reinterpret_cast<const __nv_bfloat16*>(W.data_ptr()), obf);
    TORCH_CHECK(err == cudaSuccess, "bwg launch: ", cudaGetErrorString(err));
}

// out[:m, :N] (FP32, row stride out.stride(0)) = x @ W.T; mb: token tile (64 < m <= mb), nc: consumer warpgroups
// (64 W rows each), S: split-K cluster size.
void bwg(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t S, int64_t mb, int64_t nc, int64_t cl, int64_t trig) {
    const int m = x.size(0);
    TORCH_CHECK(m <= mb && (W.numel() / x.size(1)) % (64 * nc * cl) == 0 && x.size(1) % 64 == 0 && W.is_contiguous() && x.is_contiguous()
                && out.stride(1) == 1 && (out.scalar_type() == torch::kFloat32 || out.scalar_type() == torch::kBFloat16),
                "bwg: unsupported shape");
#define BWGB(MB_, NC_, S_, CL_) if (mb == MB_ && nc == NC_ && S == S_ && cl == CL_) return bwg_t<MB_, NC_, S_, CL_>(W, x, out, (int)trig);
    BWG_CONFIGS
#undef BWGB
    TORCH_CHECK(false, "bwg: unsupported config");
}
"""


# Dense projections at 64 < T <= 256 on bwg: (split-K S, token tile, consumer warpgroups, x multicast cluster CL,
# early PDL trigger) per projection, by token range; missing entries run on cuBLAS.
BWG_CFG = {(65, 128): {"o": (1, 128, 1, 1, 1), "u": (1, 128, 1, 1, 1)}, (129, 256): {"o": (1, 256, 1, 1, 1)}}
BWG_INSTANCES = sorted({(c[1], c[2], c[0], c[3]) for t in BWG_CFG.values() for c in t.values()})
PWG_SRC = PWG_SRC + BWG_SRC.replace("BWG_CONFIGS", " ".join(f"BWGB({a},{b},{c},{d})" for a, b, c, d in BWG_INSTANCES))
PWG_CPP = PWG_CPP + ("void bwg(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t S, int64_t mb, int64_t nc, "
                     "int64_t cl, int64_t trig);\n")


def _bwg_tiles(w, bm):
    """[N, K] -> [N / bm][K / 64][bm rows][8 chunks][8]: each bm x 64 tile in the 128B-swizzled shared memory
    layout of a TMA load (16 B chunk c of row r at chunk c ^ (r & 7)), one contiguous bulk copy per stage."""
    n, k = w.shape
    v = w.reshape(n // bm, bm, k // 64, 8, 8).permute(0, 2, 1, 3, 4)
    r = torch.arange(bm, device=w.device)[:, None]
    idx = torch.arange(8, device=w.device)[None, :] ^ (r & 7)
    return v[:, :, r, idx].contiguous()


def _bwg_pack(src):
    need = {(name, c[2]) for t in BWG_CFG.values() for name, c in t.items()}
    return {(name, nc): _bwg_tiles(src[name], 64 * nc) for name, nc in sorted(need)}


def _bwg_cfg(tokens):
    for (lo, hi), c in BWG_CFG.items():
        if lo <= tokens <= hi:
            return c
    return {}


def _wgmma_rs_bc(n):
    """wgmma m64n{n}k16 with A (4 regs per thread) from registers and B from a shared memory descriptor."""
    nreg = n // 2
    regs = ",".join(f"%{i}" for i in range(nreg))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nreg))
    a = ",".join(f"%{nreg + i}" for i in range(4))
    return f"""
__device__ __forceinline__ void bc_rs_n{n}(float* d, const uint4& a, uint64_t db) {{
    asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nreg + 5}, 0;\\n"
                 "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, {{{a}}}, %{nreg + 4}, p, 1, 1, 0;\\n}}\\n"
                 : {outs}
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(db), "r"(1));
}}
"""


# bwc: the bf16-proj part's wgc_kernel (TMA pipeline over the lossless 12-bit weights of _bwc_pack, decoded
# straight into the A registers of wgmma, NCW consumer warpgroups on alternate stages, out-of-window weights
# fixed exactly in the epilogue) made a PDL secondary: the first stages' weight tiles are requested before
# griddepcontrol.wait, x after it. FP32 out with a row stride, token tile up to 128, optional early trigger.
BWC_SRC = r"""
__device__ __forceinline__ uint32_t bc_dec2(uint32_t w, uint32_t sel, uint32_t nsh) {
    uint32_t h;
    asm("prmt.b32 %0, %1, 0, %2;" : "=r"(h) : "r"(w), "r"(sel));
    return (h & 0x807F807Fu) | (nsh & 0x07800780u) | 0x38003800u;
}

__device__ __forceinline__ uint4 bc_decode(uint32_t wa, uint32_t wb, uint32_t nb) {
    uint4 r;
    r.x = bc_dec2(wa, 0x9180, nb);
    r.y = bc_dec2(wa, 0xB3A2, nb >> 4);
    r.z = bc_dec2(wb, 0x9180, nb << 4);
    r.w = bc_dec2(wb, 0xB3A2, __funnelshift_l(nb, nb, 8));
    return r;
}

// The same 8 weights in pack_y's planes (_qp_requant): 1 shf + 2 lop3 + 4 prmt.
__device__ __forceinline__ uint32_t cq_prmt(uint32_t a, uint32_t b, uint32_t s) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
    return r;
}
__device__ __forceinline__ uint4 cq_decode(uint32_t wa, uint32_t wb, uint32_t nb) {
    const uint32_t ha = (nb & 0x87878787u) | 0x38383838u;
    const uint32_t hb = (__funnelshift_r(nb, nb, 4) & 0x87878787u) | 0x38383838u;
    uint4 r;
    r.x = cq_prmt(wa, ha, 0x5140);
    r.y = cq_prmt(wa, ha, 0x7362);
    r.z = cq_prmt(wb, hb, 0x5140);
    r.w = cq_prmt(wb, hb, 0x7362);
    return r;
}
""" + _wgmma_rs_bc(16) + _wgmma_rs_bc(32) + _wgmma_rs_bc(64) + _wgmma_rs_bc(128) + r"""
template <int MB>
__device__ __forceinline__ void bc_rs(float* d, const uint4& a, uint64_t db) {
    if (MB == 16) bc_rs_n16(d, a, db);
    else if (MB == 32) bc_rs_n32(d, a, db);
    else if (MB == 64) bc_rs_n64(d, a, db);
    else bc_rs_n128(d, a, db);
}

template <int MB, int S, int ST, int NCW>
__global__ void __launch_bounds__(128 * (NCW + 1), 1) bwc_kernel(const __grid_constant__ CUtensorMap tx,
                                                     const uint4* __restrict__ wc, const int2* __restrict__ Ent,
                                                     const float* __restrict__ Scale,
                                                     const __nv_bfloat16* __restrict__ x,
                                                     float* __restrict__ out, int ldo, int m, int K, int KT, int trig, int pre) {
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    constexpr int WB = 6144, WS = 6144;  // compressed 64 x 64 tile, its slot (x tiles stay 1024 B aligned)
    constexpr int XB = MB * 128;
    constexpr int SB = WS + XB;
    const uint32_t raw = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
    const uint32_t base = (raw + 1023) & ~1023u;
    const uint32_t bars = base + ST * SB;  // full[ST], empty[ST]
    float* xe = reinterpret_cast<float*>(smem_raw + (bars + 16 * ST - raw));  // [64][MB] delta * x
    const int group = blockIdx.x / S, s = blockIdx.x - group * S;
    const int kt0 = s * KT / S, nk = (s + 1) * KT / S - kt0;
    const int n0 = group * 64;
    if (threadIdx.x == 0) {
        for (int i = 0; i < ST; ++i) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bars + 8 * i) : "memory");
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bars + 8 * (ST + i)), "r"(4) : "memory");
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    const bool has_ent = Ent[(size_t)blockIdx.x * 64].x >= 0;  // entries fill slots from 0
    if (threadIdx.x < 128) {
        if (threadIdx.x == 0) {
            uint64_t pol;
            asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
            const int npre = min(min(nk, ST), pre);
            for (int i = 0; i < npre; ++i) {
                const uint32_t fb = bars + 8 * i;
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                             :: "r"(fb), "r"(WB + m * 128) : "memory");
                const uint4* src = wc + ((size_t)group * KT + kt0 + i) * (WB / 16);
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                             " [%0], [%1], %2, [%3], %4;"
                             :: "r"(base + i * SB), "l"(src), "n"(WB), "r"(fb), "l"(pol) : "memory");
            }
            asm volatile("griddepcontrol.wait;" ::: "memory");
            for (int i = 0; i < npre; ++i)
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
                             " [%0], [%1, {%2, %3}], [%4];"
                             :: "r"(base + i * SB + WS), "l"(&tx), "r"((kt0 + i) * 64), "r"(0), "r"(bars + 8 * i) : "memory");
            for (int i = npre; i < nk; ++i) {
                const int st = i % ST;
                bw_wait(bars + 8 * (ST + st), ((i / ST) & 1) ^ 1);
                const uint32_t fb = bars + 8 * st;
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                             :: "r"(fb), "r"(WB + m * 128) : "memory");
                const uint4* src = wc + ((size_t)group * KT + kt0 + i) * (WB / 16);
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                             " [%0], [%1], %2, [%3], %4;"
                             :: "r"(base + st * SB), "l"(src), "n"(WB), "r"(fb), "l"(pol) : "memory");
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
                             " [%0], [%1, {%2, %3}], [%4];"
                             :: "r"(base + st * SB + WS), "l"(&tx), "r"((kt0 + i) * 64), "r"(0), "r"(fb) : "memory");
            }
            if (trig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        }
        if (threadIdx.x >= 64) {  // warps 2-3: delta * x of the corrections, for the consumers' epilogue
            asm volatile("griddepcontrol.wait;" ::: "memory");
            if (has_ent) {
                const int p = threadIdx.x - 64;
                const int2 e = Ent[(size_t)blockIdx.x * 64 + p];
                reinterpret_cast<int*>(xe + 64 * MB)[p] = e.x >= 0 ? ((e.x >> 16) & 63) | (((e.x >> 22) & 127) << 8) : -1;
                if (e.x >= 0) {
                    const int col = e.x & 0xFFFF;
                    const float dl = __int_as_float(e.y);
                    for (int t = 0; t < m; ++t) xe[p * MB + t] = dl * __bfloat162float(x[(size_t)t * K + col]);
                }
            }
            asm volatile("bar.arrive 2, %0;" :: "n"(64 + 128 * NCW) : "memory");
        }
        __syncwarp();
        if (S > 1) { bw_csync(); bw_csync(); }
        return;
    }
    float acc[MB / 2];
#pragma unroll
    for (int i = 0; i < MB / 2; ++i) acc[i] = 0.f;
    const int cw = (threadIdx.x - 128) >> 7, tid = (threadIdx.x - 128) & 127;
    const int w = tid >> 5, lane = tid & 31;
    const float sc = Scale[n0 / 16 + w];
    {
        const unsigned char* wsm = smem_raw + (base - raw) + (size_t)(w * 3 * 32 + lane) * 16;
        for (int i = cw; i < nk; i += NCW) {
            const int st = i % ST;
            bw_wait(bars + 8 * st, (i / ST) & 1);
            const uint4* wl = reinterpret_cast<const uint4*>(wsm + st * SB);
            const uint4 s0 = wl[0], s1 = wl[32], nb = wl[64];
            uint4 f[4];
            f[0] = cq_decode(s0.x, s0.y, nb.x);
            f[1] = cq_decode(s0.z, s0.w, nb.y);
            f[2] = cq_decode(s1.x, s1.y, nb.z);
            f[3] = cq_decode(s1.z, s1.w, nb.w);
            asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
            const uint32_t b = base + st * SB + WS;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) bc_rs<MB>(acc, f[kk], bw_desc(b + kk * 32));
            asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
            if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bars + 8 * (ST + st)) : "memory");
        }
    }
    asm volatile("griddepcontrol.wait;" ::: "memory");  // before any global write
    constexpr int PS = 68, PT = MB * PS;
    const int g = lane >> 2, q = lane & 3;
    float* P = reinterpret_cast<float*>(smem_raw + (base - raw));
    constexpr int NCT = 128 * NCW;
    const int ct = threadIdx.x - 128;
    asm volatile("bar.sync 1, %0;" :: "n"(NCT) : "memory");  // every consumer is done with the ring
    {
        float* Pc = P + cw * PT;
#pragma unroll
        for (int j = 0; j < MB / 8; ++j) {
            const int t = 8 * j + 2 * q, r = 16 * w + g;
            Pc[t * PS + r] = acc[4 * j] * sc;
            Pc[(t + 1) * PS + r] = acc[4 * j + 1] * sc;
            Pc[t * PS + r + 8] = acc[4 * j + 2] * sc;
            Pc[(t + 1) * PS + r + 8] = acc[4 * j + 3] * sc;
        }
    }
    asm volatile("bar.sync 2, %0;" :: "n"(64 + NCT) : "memory");  // xe is ready (and every P_c written)
    if (has_ent) {
        const int* er = reinterpret_cast<const int*>(xe + 64 * MB);  // row | run length << 8, -1: none
        for (int idx = ct; idx < 64 * m; idx += NCT) {
            const int e = idx / m, t = idx - e * m;
            const int ev = er[e];
            if (ev < 256) continue;  // empty slot, or not the first entry of its row's run
            float v = 0.f;
            for (int k = 0; k < (ev >> 8); ++k) v += xe[(e + k) * MB + t];
            P[t * PS + (ev & 255)] += v;
        }
        asm volatile("bar.sync 1, %0;" :: "n"(NCT) : "memory");
    }
    const int tps = (m + S - 1) / S, t0 = s * tps, t1 = min(m, t0 + tps);
    if (S > 1) {
        for (int idx = ct; idx < m * 32; idx += NCT) {
            const int t = idx >> 5, c = (idx & 31) * 2;
            float2 v = *reinterpret_cast<const float2*>(P + t * PS + c);
#pragma unroll
            for (int cc = 1; cc < NCW; ++cc) {
                const float2 u = *reinterpret_cast<const float2*>(P + cc * PT + t * PS + c);
                v.x += u.x;
                v.y += u.y;
            }
            *reinterpret_cast<float2*>(P + t * PS + c) = v;
        }
        bw_csync();
    }
    for (int idx = ct; idx < (t1 - t0) * 32; idx += NCT) {
        const int t = t0 + (idx >> 5), c = (idx & 31) * 2;
        float2 v = make_float2(0.f, 0.f);
        if (S == 1) {
#pragma unroll
            for (int cc = 0; cc < NCW; ++cc) {
                const float2 u = *reinterpret_cast<const float2*>(P + cc * PT + t * PS + c);
                v.x += u.x;
                v.y += u.y;
            }
        } else {
#pragma unroll
            for (int src = 0; src < S; ++src) {
                uint32_t ra;
                float2 u;
                asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(base + (uint32_t)((t * PS + c) * 4)), "r"(src));
                asm volatile("ld.shared::cluster.v2.f32 {%0,%1}, [%2];" : "=f"(u.x), "=f"(u.y) : "r"(ra) : "memory");
                v.x += u.x;
                v.y += u.y;
            }
        }
        *reinterpret_cast<float2*>(out + (size_t)t * ldo + n0 + c) = v;
    }
    if (S > 1) bw_csync();  // the other blocks are done reading this block's tile
}

template <int MB, int S, int NCW>
static void bwc_t(const torch::Tensor& Wc, const torch::Tensor& Ent, const torch::Tensor& Scale,
                  const torch::Tensor& x, torch::Tensor& out, int trig, int pre) {
    constexpr int XE = 64 * MB * 4 + 256;
    // a multiple of NCW, so each slot has one owner
    constexpr int ST = (227 * 1024 - 2048 - XE) / (6144 + MB * 128) / NCW * NCW;
    static_assert(ST * (6144 + MB * 128) >= NCW * MB * 68 * 4, "bwc: epilogue tiles exceed the ring");
    const int m = x.size(0), N = out.size(1), K = x.size(1);
    const CUtensorMap tx = bw_map(x.data_ptr(), K, m, 64, m);
    auto kern = bwc_kernel<MB, S, ST, NCW>;
    const size_t smem = (size_t)ST * (6144 + MB * 128) + 16 * ST + XE + 1024;
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        attr_set = true;
    }
    cudaLaunchConfig_t lc = {};
    lc.gridDim = dim3((N / 64) * S);
    lc.blockDim = dim3(128 * (NCW + 1));
    lc.dynamicSmemBytes = smem;
    lc.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute at[2];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = S;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[1].val.programmaticStreamSerializationAllowed = 1;
    lc.attrs = at;
    lc.numAttrs = 2;
    cudaError_t err = cudaLaunchKernelEx(&lc, kern, tx, reinterpret_cast<const uint4*>(Wc.data_ptr()),
                                         reinterpret_cast<const int2*>(Ent.data_ptr()), Scale.data_ptr<float>(),
                                         reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                                         out.data_ptr<float>(), (int)out.stride(0), m, K, K / 64, trig, pre);
    TORCH_CHECK(err == cudaSuccess, "bwc launch: ", cudaGetErrorString(err));
}

// out[:m, :N] (FP32, row stride out.stride(0)) = x @ W.T over _bwc_pack's compressed W: token tile mb (m <= mb),
// split-K cluster S, ncw consumer warpgroups, early PDL trigger.
void bwc(torch::Tensor Wc, torch::Tensor Ent, torch::Tensor Scale, torch::Tensor x, torch::Tensor out, int64_t S,
         int64_t mb, int64_t ncw, int64_t trig, int64_t pre) {
    const int m = x.size(0);
    TORCH_CHECK(m <= mb && out.size(1) % 64 == 0 && x.size(1) % 64 == 0 && x.size(1) >= 64 * S && x.is_contiguous()
                && out.stride(1) == 1 && out.scalar_type() == torch::kFloat32, "bwc: unsupported shape");
#define BWC(MB_, S_, C_) if (mb == MB_ && S == S_ && ncw == C_) return bwc_t<MB_, S_, C_>(Wc, Ent, Scale, x, out, (int)trig, (int)pre);
    BWC_CONFIGS
#undef BWC
    TORCH_CHECK(false, "bwc: unsupported config");
}
"""

# Dense projections on bwc over 12-bit weights: (split-K S, token tile, consumer warpgroups, early trigger, weight
# stages requested before griddepcontrol.wait) per projection ("p": the pooler on the forked router path), by token
# range; checked before BWG_CFG / PWG_CFG.
BWC_CFG = {(9, 16): {"u": (1, 16, 4, 1, 8), "p": (2, 16, 4, 1, 2)}, (17, 32): {"u": (1, 32, 4, 1, 8), "p": (2, 32, 4, 1, 2)}}
# mb2's norm_sum triggers the unpooler's launch at entry for these token counts (board 880, sa34b269ccc's change 1)
NS_TRIG_MIN, NS_TRIG_MAX = 9, 128
BWC_INSTANCES = sorted({(c[1], c[0], c[2]) for t in BWC_CFG.values() for c in t.values()})
PWG_SRC = PWG_SRC + BWC_SRC.replace("BWC_CONFIGS", " ".join(f"BWC({a},{b},{c})" for a, b, c in BWC_INSTANCES))
PWG_CPP = PWG_CPP + ("void bwc(torch::Tensor Wc, torch::Tensor Ent, torch::Tensor Scale, torch::Tensor x, torch::Tensor out, "
                     "int64_t S, int64_t mb, int64_t ncw, int64_t trig, int64_t pre);\n")


# bwq: the T 65..128 pooler (12-bit, _bwc_pack at split SP) and router hi | lo (BF16 in wgmma A-fragment order,
# _bwq_rpack) in one launch: 16 pooler 256-row tiles x SP K splits + 2 router 256-row tiles x SR K splits, one
# producer warpgroup (TMA ring of ST stages) and two consumer warpgroups (two 64-row groups each, RS wgmma n128).
# Each block writes its split's partial: the pooler's rounded to BF16 (pp [SP][m][4096]), the router's FP32
# (rp [SR][m][512]); moe_prep1q sums the splits, so there is no ticket and no reduce pass.
BWQ_SRC = r"""
template <int SP, int SR, int ST>
__global__ void __launch_bounds__(384, 1) bwq_kernel(const __grid_constant__ CUtensorMap tx,
                                                     const uint4* __restrict__ wc, const int2* __restrict__ Ent,
                                                     const float* __restrict__ Scale, const uint4* __restrict__ wr,
                                                     const __nv_bfloat16* __restrict__ x,
                                                     __nv_bfloat16* __restrict__ pp, float* __restrict__ rp,
                                                     int m, int K, int KT, int pre) {
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    constexpr int WR = 32768, XB = 128 * 128, SB = WR + XB, PS = 260;
    const uint32_t raw = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
    const uint32_t base = (raw + 1023) & ~1023u;
    const uint32_t bars = base + ST * SB;  // full[ST], empty[ST]
    // the pooler blocks' corrections, compacted by warps 2-3: ctab[nc] (col | row << 16, delta), nc; of the first NE
    // entries, rowslot[row] is the first entry on that row (or past NE) and xe[t][that entry] the row's summed
    // delta * x, which the store adds
    constexpr int NE = 56, XS = NE + 1;
    int2* ctab = reinterpret_cast<int2*>(smem_raw + (bars + 16 * ST - raw));
    int* ccnt = reinterpret_cast<int*>(ctab + 256);  // [2 warps][4 groups], then nc
    int* rowslot = ccnt + 16;
    float* xe = reinterpret_cast<float*>(rowslot + 256);
    const int b = blockIdx.x;
    const bool router = b >= 16 * SP;
    const int S = router ? SR : SP;
    const int tile = router ? (b - 16 * SP) / SR : b / SP;
    const int s = router ? (b - 16 * SP) - tile * SR : b - tile * SP;
    const int kt0 = s * KT / S, nk = (s + 1) * KT / S - kt0;
    if (threadIdx.x == 0) {
        for (int i = 0; i < ST; ++i) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bars + 8 * i) : "memory");
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bars + 8 * (ST + i)), "r"(router ? 8 : 10) : "memory");
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    if (threadIdx.x < 128) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
        if (threadIdx.x == 0) {
            uint64_t pol;
            asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
            const uint32_t txb = (router ? 4 * 8192 : 4 * 6144) + m * 128;
            auto wload = [&](int i, int st) {
                const uint32_t dst = base + st * SB, fb = bars + 8 * st;
                if (router) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint4* src = wr + ((size_t)(tile * 4 + j) * KT + kt0 + i) * 512;
                        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                                     " [%0], [%1], 8192, [%2], %3;"
                                     :: "r"(dst + j * 8192), "l"(src), "r"(fb), "l"(pol) : "memory");
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint4* src = wc + ((size_t)(tile * 4 + j) * KT + kt0 + i) * 384;
                        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                                     " [%0], [%1], 6144, [%2], %3;"
                                     :: "r"(dst + j * 6144), "l"(src), "r"(fb), "l"(pol) : "memory");
                    }
                }
            };
            auto xload = [&](int i, int st) {
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
                             " [%0], [%1, {%2, %3}], [%4];"
                             :: "r"(base + st * SB + WR), "l"(&tx), "r"((kt0 + i) * 64), "r"(0), "r"(bars + 8 * st)
                             : "memory");
            };
            const int npre = min(min(nk, ST), pre);
            for (int i = 0; i < npre; ++i) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bars + 8 * i), "r"(txb) : "memory");
                wload(i, i);
            }
            asm volatile("griddepcontrol.wait;" ::: "memory");
            for (int i = 0; i < npre; ++i) xload(i, i);
            for (int i = npre; i < nk; ++i) {
                const int st = i % ST;
                bw_wait(bars + 8 * (ST + st), ((i / ST) & 1) ^ 1);
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bars + 8 * st), "r"(txb) : "memory");
                wload(i, st);
                xload(i, st);
            }
            asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        } else if (threadIdx.x >= 64 && !router) {  // warps 2-3: the pooler blocks' corrections, for the epilogue
            const int p = threadIdx.x - 64, w2 = p >> 5, ln = p & 31;
#pragma unroll
            for (int j = 0; j < 4; ++j) rowslot[j * 64 + p] = 0x7fffffff;
            int2 e[4];
            unsigned bal[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                e[j] = Ent[((size_t)(tile * 4 + j) * SP + s) * 64 + p];
                bal[j] = __ballot_sync(0xffffffffu, e[j].x >= 0);
                if (ln == 0) ccnt[w2 * 4 + j] = __popc(bal[j]);
            }
            asm volatile("bar.sync 3, 64;" ::: "memory");
            int off = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (e[j].x >= 0) {
                    const int idx = off + (w2 ? ccnt[j] : 0) + __popc(bal[j] & ((1u << ln) - 1));
                    const int r = j * 64 + ((e[j].x >> 16) & 63);
                    ctab[idx] = make_int2((e[j].x & 0xFFFF) | (r << 16), e[j].y);
                    if (idx < NE) atomicMin(rowslot + r, idx);
                }
                off += ccnt[j] + ccnt[4 + j];
            }
            if (p == 0) ccnt[8] = off;
            asm volatile("bar.sync 3, 64;" ::: "memory");
            const int ne = min(off, NE);
            // this thread's tokens p and p + 64: each row's delta * x sum, in its first entry's slot, from the x tiles
            // in the ring (128B-swizzled [token][64]); warps 2-3 release each stage with the consumers
            for (int i = 0; i < ne; ++i)
                if (rowslot[ctab[i].x >> 16] == i) xe[p * XS + i] = xe[(p + 64) * XS + i] = 0.f;
            for (int i = 0; i < nk; ++i) {
                const int st = i % ST, k0 = (kt0 + i) * 64;
                bw_wait(bars + 8 * st, (i / ST) & 1);
                const unsigned char* xs = smem_raw + (base - raw) + st * SB + WR;
                for (int q0 = 0; q0 < ne; q0 += 32) {  // lanes test entries, then the warp takes each hit
                    const int q = q0 + ln;
                    const int2 cq = ctab[min(q, ne - 1)];
                    const int kq = (cq.x & 0xFFFF) - k0;
                    unsigned hit = __ballot_sync(0xffffffffu, q < ne && (unsigned)kq < 64u);
                    while (hit) {
                        const int bq = __ffs(hit) - 1;
                        hit &= hit - 1;
                        const int kk = __shfl_sync(0xffffffffu, kq, bq);
                        const float dl = __int_as_float(__shfl_sync(0xffffffffu, cq.y, bq));
                        const int sl = rowslot[__shfl_sync(0xffffffffu, cq.x, bq) >> 16];
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const int t = p + 64 * h;
                            if (t < m) {
                                const __nv_bfloat16 v = *reinterpret_cast<const __nv_bfloat16*>(
                                    xs + t * 128 + ((((kk >> 3) ^ t) & 7) << 4) + (kk & 7) * 2);
                                xe[t * XS + sl] += dl * __bfloat162float(v);
                            }
                        }
                    }
                }
                __syncwarp();
                if (ln == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bars + 8 * (ST + st)) : "memory");
            }
            asm volatile("bar.arrive 2, 320;" ::: "memory");
        }
        return;
    }
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
    const int ct = threadIdx.x - 128, cw = ct >> 7, tid = ct & 127;
    const int w = tid >> 5, lane = tid & 31;
    float acc[2][64];
#pragma unroll
    for (int lg = 0; lg < 2; ++lg)
#pragma unroll
        for (int i = 0; i < 64; ++i) acc[lg][i] = 0.f;
    // k-tile i's wgmmas run while tile i + 1 is decoded (A fragments double-buffered by the 2x unroll); stage i
    // is released once wait_group 1 shows them done
#pragma unroll 2
    for (int i = 0; i < nk; ++i) {
        const int st = i % ST;
        bw_wait(bars + 8 * st, (i / ST) & 1);
        const unsigned char* sl = smem_raw + (base - raw) + st * SB;
        const uint32_t xb = base + st * SB + WR;
        uint4 fa[2][4];
#pragma unroll
        for (int lg = 0; lg < 2; ++lg) {
            const int j = cw * 2 + lg;
            uint4* f = fa[lg];
            if (router) {
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) f[kk] = *reinterpret_cast<const uint4*>(sl + j * 8192 + kk * 2048 + tid * 16);
            } else {
                const uint4* wl = reinterpret_cast<const uint4*>(sl + j * 6144 + (w * 96 + lane) * 16);
                const uint4 s0 = wl[0], s1 = wl[32], nb = wl[64];
                f[0] = cq_decode(s0.x, s0.y, nb.x);
                f[1] = cq_decode(s0.z, s0.w, nb.y);
                f[2] = cq_decode(s1.x, s1.y, nb.z);
                f[3] = cq_decode(s1.z, s1.w, nb.w);
            }
        }
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
        for (int lg = 0; lg < 2; ++lg)
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) bc_rs<128>(acc[lg], fa[lg][kk], bw_desc(xb + kk * 32));
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
        asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
        if (i > 0 && lane == 0)
            asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bars + 8 * (ST + (i - 1) % ST)) : "memory");
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    asm volatile("bar.sync 1, 256;" ::: "memory");  // every consumer is done with the ring
    // the pooler's warps 2-3 too: their corrections' products are in xe
    if (!router) asm volatile("bar.sync 2, 320;" ::: "memory");
    asm volatile("griddepcontrol.wait;" ::: "memory");  // before any global write
    float* P = reinterpret_cast<float*>(smem_raw + (base - raw));  // [128 tokens][PS]
    const int g = lane >> 2, q = lane & 3;
    if (!router) {
        // pooler: scale, add this thread's rows' FP32 corrections in registers (xe sums for entries < NE, x from
        // global for any past NE), then stage BF16 [128 tokens][PB] for the store
        constexpr int PB = 264;
        const int nc = ccnt[8], ne = min(nc, NE);
        __nv_bfloat16* P16 = reinterpret_cast<__nv_bfloat16*>(P);
#pragma unroll
        for (int lg = 0; lg < 2; ++lg) {
            const int j = cw * 2 + lg;
            const float sc = Scale[(tile * 4 + j) * 4 + w];
            const int r = j * 64 + 16 * w + g;
#pragma unroll
            for (int i = 0; i < 64; ++i) acc[lg][i] *= sc;
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                const int sl = rowslot[r + 8 * hh];
                if (sl < NE) {
#pragma unroll
                    for (int jj = 0; jj < 16; ++jj) {
                        const int t = 8 * jj + 2 * q;
                        acc[lg][4 * jj + 2 * hh] += xe[t * XS + sl];
                        acc[lg][4 * jj + 2 * hh + 1] += xe[(t + 1) * XS + sl];
                    }
                }
            }
            for (int e = ne; e < nc; ++e) {  // entries past NE (rare)
                const int2 c = ctab[e];
                const int rr = c.x >> 16, col = c.x & 0xFFFF;
                const float dl = __int_as_float(c.y);
#pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    if (rr == r + 8 * hh) {
#pragma unroll
                        for (int jj = 0; jj < 16; ++jj) {
                            const int t = 8 * jj + 2 * q;
                            if (t < m) acc[lg][4 * jj + 2 * hh] += dl * __bfloat162float(x[(size_t)t * K + col]);
                            if (t + 1 < m) acc[lg][4 * jj + 2 * hh + 1] += dl * __bfloat162float(x[(size_t)(t + 1) * K + col]);
                        }
                    }
                }
            }
#pragma unroll
            for (int jj = 0; jj < 16; ++jj) {
                const int t = 8 * jj + 2 * q;
                P16[t * PB + r] = __float2bfloat16_rn(acc[lg][4 * jj]);
                P16[(t + 1) * PB + r] = __float2bfloat16_rn(acc[lg][4 * jj + 1]);
                P16[t * PB + r + 8] = __float2bfloat16_rn(acc[lg][4 * jj + 2]);
                P16[(t + 1) * PB + r + 8] = __float2bfloat16_rn(acc[lg][4 * jj + 3]);
            }
        }
        asm volatile("bar.sync 1, 256;" ::: "memory");
        __nv_bfloat16* dst = pp + tile * 256;
        const int toff = (s * m) / SP;  // stagger the token order across a tile's K splits
        for (int idx = ct; idx < m * 32; idx += 256) {
            int t = (idx >> 5) + toff;
            if (t >= m) t -= m;
            const int c = (idx & 31) * 8;
            // BF16 partials (2026-11-03 ruling), summed by packed bf16x2 reds into the zeroed output
            const uint4 v = *reinterpret_cast<const uint4*>(P16 + t * PB + c);
            asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};"
                         :: "l"(dst + (size_t)t * 4096 + c), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
        }
    } else {
#pragma unroll
        for (int lg = 0; lg < 2; ++lg) {
            const int j = cw * 2 + lg;
            const int r = j * 64 + 16 * w + g;
#pragma unroll
            for (int jj = 0; jj < 16; ++jj) {
                const int t = 8 * jj + 2 * q;
                P[t * PS + r] = acc[lg][4 * jj];
                P[(t + 1) * PS + r] = acc[lg][4 * jj + 1];
                P[t * PS + r + 8] = acc[lg][4 * jj + 2];
                P[(t + 1) * PS + r + 8] = acc[lg][4 * jj + 3];
            }
        }
        asm volatile("bar.sync 1, 256;" ::: "memory");
        float* dst = rp + tile * 256;
        const int toff = (s * m) / SR;
        for (int idx = ct; idx < m * 64; idx += 256) {
            int t = (idx >> 6) + toff;
            if (t >= m) t -= m;
            const int c = (idx & 63) * 4;
            const float4 v = *reinterpret_cast<const float4*>(P + t * PS + c);
            asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                         :: "l"(dst + (size_t)t * 512 + c), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
        }
    }
}

template <int SP, int SR>
static void bwq_t(const torch::Tensor& Wc, const torch::Tensor& Ent, const torch::Tensor& Scale, const torch::Tensor& Wr,
                  const torch::Tensor& x, torch::Tensor& pp, torch::Tensor& rp, int pre) {
    constexpr int ST = 4;
    const int m = x.size(0), K = x.size(1);
    const CUtensorMap tx = bw_map(x.data_ptr(), K, m, 64, m);
    auto kern = bwq_kernel<SP, SR, ST>;
    const size_t smem = (size_t)ST * (32768 + 128 * 128) + 16 * ST + 256 * 8 + 64 + 1024 + 128 * 57 * 4 + 1024;
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        attr_set = true;
    }
    cudaLaunchConfig_t lc = {};
    lc.gridDim = dim3(16 * SP + 2 * SR);
    lc.blockDim = dim3(384);
    lc.dynamicSmemBytes = smem;
    lc.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    lc.attrs = at;
    lc.numAttrs = 1;
    cudaError_t err = cudaLaunchKernelEx(&lc, kern, tx, reinterpret_cast<const uint4*>(Wc.data_ptr()),
                                         reinterpret_cast<const int2*>(Ent.data_ptr()), Scale.data_ptr<float>(),
                                         reinterpret_cast<const uint4*>(Wr.data_ptr()),
                                         reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                                         reinterpret_cast<__nv_bfloat16*>(pp.data_ptr()), rp.data_ptr<float>(),
                                         m, K, K / 64, pre);
    TORCH_CHECK(err == cudaSuccess, "bwq launch: ", cudaGetErrorString(err));
}

// pp[SP][m][4096] (BF16 partials) and rp[SR][m][512] (FP32 partials) of x @ [pooler; router hi; router lo].T.
void bwq(torch::Tensor Wc, torch::Tensor Ent, torch::Tensor Scale, torch::Tensor Wr, torch::Tensor x, torch::Tensor pp,
         torch::Tensor rp, int64_t sp, int64_t sr, int64_t pre) {
    const int m = x.size(0);
    TORCH_CHECK(m <= 128 && x.size(1) % 64 == 0 && x.is_contiguous() && Wc.numel() == (int64_t)4096 * x.size(1) * 3 / 2
                && Wr.numel() == (int64_t)512 * x.size(1) && Ent.numel() == (int64_t)64 * sp * 64 * 2
                && pp.numel() == m * 4096 && rp.numel() == m * 512, "bwq: unsupported shape");
    if (sp == 7 && sr == 9) return bwq_t<7, 9>(Wc, Ent, Scale, Wr, x, pp, rp, (int)pre);
    TORCH_CHECK(false, "bwq: unsupported config");
}
"""
PWG_SRC = PWG_SRC + BWQ_SRC
PWG_CPP = PWG_CPP + ("void bwq(torch::Tensor Wc, torch::Tensor Ent, torch::Tensor Scale, torch::Tensor Wr, torch::Tensor x, "
                     "torch::Tensor pp, torch::Tensor rp, int64_t sp, int64_t sr, int64_t pre);\n")
# Token range of bwq, its (pooler splits, router splits, weight stages requested before griddepcontrol.wait).
BWQ_MIN_TOKENS, BWQ_MAX_TOKENS = 65, 128
BWQ_CFG = (7, 9, 0)


def _bwq_rpack(w):
    """[512, K] bf16 -> bwq's router tiles [8 groups][K/64][4 k16][128 threads][8], each thread's wgmma A fragment."""
    n, k = w.shape
    v = w.reshape(n // 64, 4, 2, 8, k // 64, 4, 2, 4, 2)  # grp, warp, h, g, kt, kk, hk, q, e
    return v.permute(0, 4, 5, 1, 3, 7, 6, 2, 8).contiguous()


# fk_kernel (the bf16-proj part's FK2, 852b72c087e9) for the dense projections at FK_CFG's token ranges: pack_y's
# 12-bit lossless weights (_fk_pack), one block of TPW 16-row tiles over all of K per SM. Producer warp NW lands
# each stage's W by one cp.async.bulk and the tokens' x chunks by one 3D TMA copy into the same ring slot (every
# block streams the stages in the same k order, so each x chunk is read by all blocks at once); consumer warp w
# decodes its 4 k16 steps per stage into mma.m16n8k16 A fragments (tokens as N); warp NW + 1 sums the few
# out-of-window weights' FP32 corrections. Layer changes: FP32 out with a row stride, programmatic launch with the
# first stages' W copies issued before griddepcontrol.wait (x after it), optional early trigger.
FK_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>
#include <algorithm>

__device__ __forceinline__ uint32_t fk_prmt(uint32_t a, uint32_t b, uint32_t s) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
    return r;
}
__device__ __forceinline__ uint4 fk_decode(uint32_t wa, uint32_t wb, uint32_t nb) {
    const uint32_t ha = (nb & 0x87878787u) | 0x38383838u;
    const uint32_t hb = (__funnelshift_r(nb, nb, 4) & 0x87878787u) | 0x38383838u;
    uint4 r;
    r.x = fk_prmt(wa, ha, 0x5140);
    r.y = fk_prmt(wa, ha, 0x7362);
    r.z = fk_prmt(wb, hb, 0x5140);
    r.w = fk_prmt(wb, hb, 0x7362);
    return r;
}
__device__ __forceinline__ uint4 fk_lds(uint32_t a) {
    uint4 r;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a));
    return r;
}
__device__ __forceinline__ void fk_wait(uint32_t bar, uint32_t par) {
    asm volatile("{\n.reg .pred p;\nWAIT_%=:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
                 "@!p bra WAIT_%=;\n}" :: "r"(bar), "r"(par) : "memory");
}
__device__ __forceinline__ void fk_mma(float* c, const uint4& a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float fk_wsum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// FN (the forked router path's pooler): the pre-expert RMSNorm's gain in the epilogue, its scale left to gemm1:
// each block writes its FP32 sums of squares per token to part[tok][block] and xn = bf16(v * gain) in moe_prep1's
// permuted K layout instead of the FP32 out; gemm1 (gemm_wgn) sums the partials and multiplies its FP32
// accumulators by rsqrt(mean + eps).
// RT (T = 1, full layers): the router rides in the pooler's kernel: block g lands router rows 2g and 2g + 1 as BF16 hi | lo
// (4 A rows of an m16 fragment, rows 4..15 zero; fragment-ordered by _fkr_pack, RB bytes per stage) in one copy
// before griddepcontrol.wait, beside the ring, and writes their FP32 logits, hi and lo products summed in FP32, to
// rout[tok][2g + r].
// RZ (FN, T 25..32): the router as split-K inside the pooler's launch. Block g takes router K stage sr = g >> 3
// (512 k) for router rows (g & 7) * 32 .. + 32 and runs that pooler stage first (fk_zs), so its first x slot holds
// exactly that stage's x. Its 64 KB of BF16 hi | lo A fragments (_fkz_pack) land beside the ring (slot 2's x half
// plus 32 KB) before griddepcontrol.wait; the 8 consumer warps (16 rows x 128 k each) run them against slot 0's x
// ahead of the pooler and red.add the FP32 partials into rlz [m][256], which the corrections warps zero after their
// wait. zf: [g] per-block call counters, [128] zeroed count, [129] router-done count (zroute spins on it).
// RZ's stage order: the router's stage sr first, then 0 .. nst - 1 without it, so after slot 0 every block streams
// stage s - 1 or s at step s (in step, as unrotated fkn, instead of 16 rotations apart)
template <bool RZ>
__device__ __forceinline__ int fk_zs(int s, int sr) { return !RZ ? s : s == 0 ? sr : s <= sr ? s - 1 : s; }
template <int MT, int TPW, int NW, int ST, bool FN = false, bool RT = false, bool X1 = false, bool RZ = false>
__global__ void __launch_bounds__((NW + 2) * 32, 1) fk_kernel(const __grid_constant__ CUtensorMap tx,
    const uint4* __restrict__ Wc, const int2* __restrict__ Ent, const float* __restrict__ Scale,
    const __nv_bfloat16* __restrict__ x, float* __restrict__ out, int ldo, int m, int K, int trig, int pre,
    float4* __restrict__ zb, int zn4, const float* __restrict__ gain, __nv_bfloat16* __restrict__ xn,
    float* __restrict__ part, const unsigned char* __restrict__ Rw = nullptr, float* __restrict__ rout = nullptr,
    int* __restrict__ xflag = nullptr, const unsigned char* __restrict__ Rz = nullptr, float* __restrict__ rlz = nullptr,
    int* __restrict__ zf = nullptr) {
    constexpr int CAP = 128;
    constexpr int KS = NW * 4;
    constexpr int SB = NW * TPW * 1536;
    // one warp's [M8 tokens][64 k] SW128 box; X1 (m = 1): one 128 B row per warp, landing at row (warp & 7) of the SW128 atom
    constexpr int XBOX = X1 ? 128 : MT * 1024;
    constexpr int ROWS = TPW * 16, M8 = MT * 8, RP = ROWS + 4;
    constexpr int RB = RT ? NW * 512 : 0;
    constexpr int STB = SB + NW * XBOX;
    static_assert(!RZ || (FN && MT == 4 && NW == 8 && TPW == 2 && ST == 3 && !RT && !X1), "fk RZ: one instance");
    constexpr int RZA = 2 * STB + SB, RZE = RZA + 65536;  // RZ: router A region (slot 2's x half + 32 KB)
    __shared__ float rrs[RT ? NW * M8 * 4 : 1];
    __shared__ __align__(8) unsigned long long rbar;
    __shared__ __align__(8) unsigned long long zbar;
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    unsigned char* smem = smem_raw + ((1024 - (static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw)) & 1023)) & 1023);
    __shared__ __align__(8) unsigned long long bars[2 * ST];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = blockIdx.x;
    const int nst = (K / 16) / KS;
    const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    const uint32_t bb = static_cast<uint32_t>(__cvta_generic_to_shared(bars));
    const uint32_t rbase = sbase + ST * STB;  // RT: [nst][RB] router fragments
    float* cr = reinterpret_cast<float*>(smem + (RZ ? RZE : ST * STB + nst * RB));  // [M8][RP] the corrections' partial
    const int sr = RZ ? (g >> 3) : 0;  // RZ: stage rotation
    if (RZ && threadIdx.x == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    if (threadIdx.x == 0) {
        for (int i = 0; i < ST; ++i) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bb + 8 * i) : "memory");
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bb + 8 * (ST + i)), "r"(NW) : "memory");
        }
        if (RT || RZ) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&rbar))) : "memory");
        if (RZ) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&zbar))) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (warp == NW) {  // producer; W interleaved [s][g], so stage s of all blocks is one contiguous range
        if (lane == 0) {
            const unsigned char* wsrc = reinterpret_cast<const unsigned char*>(Wc) + (size_t)g * SB;
            const size_t gs = (size_t)gridDim.x * SB;
            uint64_t pol;
            asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
            const int npre = min(min(nst, ST), pre);
            if constexpr (RT) {
                const uint32_t rb = static_cast<uint32_t>(__cvta_generic_to_shared(&rbar));
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(rb), "r"(nst * RB) : "memory");
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                             :: "r"(rbase), "l"(Rw + (size_t)g * nst * RB), "r"(nst * RB), "r"(rb), "l"(pol) : "memory");
            }
            if constexpr (RZ) {
                const uint32_t rb = static_cast<uint32_t>(__cvta_generic_to_shared(&rbar));
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(rb), "r"(65536) : "memory");
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                             :: "r"(sbase + RZA), "l"(Rz + (size_t)g * 65536), "r"(65536), "r"(rb), "l"(pol) : "memory");
            }
            for (int s = 0; s < npre; ++s) {
                const uint32_t full = bb + 8 * s;
                const int sx = fk_zs<RZ>(s, sr);
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(full), "r"(STB) : "memory");
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                             :: "r"(sbase + s * STB), "l"(wsrc + (size_t)sx * gs), "r"(SB), "r"(full), "l"(pol) : "memory");
            }
            if (xflag) {  // x is ready once the router's block 0 has passed its own griddepcontrol.wait
                int f;
                do {
                    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(f) : "l"(xflag) : "memory");
                } while (f == 0);
                asm volatile("fence.proxy.async.global;" ::: "memory");
                if (atomicAdd(xflag + 1, 1) == (int)gridDim.x - 1) {  // the last block re-arms the flag
                    xflag[1] = 0;
                    asm volatile("st.relaxed.gpu.global.b32 [%0], %1;" :: "l"(xflag), "r"(0) : "memory");
                }
            } else {
                asm volatile("griddepcontrol.wait;" ::: "memory");
            }
            for (int s = 0; s < npre; ++s)
                asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes"
                             " [%0], [%1, {%2, %3, %4}], [%5];"
                             :: "r"(sbase + s * STB + SB), "l"(&tx), "r"(0), "r"(0), "r"(fk_zs<RZ>(s, sr) * NW), "r"(bb + 8 * s) : "memory");
            for (int s = npre; s < nst; ++s) {
                const int b = s % ST;
                const int sx = fk_zs<RZ>(s, sr);
                if (s >= ST) fk_wait(bb + 8 * (ST + b), ((s / ST) - 1) & 1);
                const uint32_t full = bb + 8 * b;
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(full), "r"(STB) : "memory");
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                             :: "r"(sbase + b * STB), "l"(wsrc + (size_t)sx * gs), "r"(SB), "r"(full), "l"(pol) : "memory");
                // RZ: slot 2's x half holds the router's A until every consumer warp has read it
                if (RZ && s == 2) fk_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&zbar)), 0);
                asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes"
                             " [%0], [%1, {%2, %3, %4}], [%5];"
                             :: "r"(sbase + b * STB + SB), "l"(&tx), "r"(0), "r"(0), "r"(sx * NW), "r"(full) : "memory");
            }
            if (trig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        }
        __syncwarp();
        asm volatile("bar.sync 2, %0;" :: "r"((NW + 2) * 32) : "memory");
        return;
    }
    if (warp == NW + 1) {  // corrections: cr[tok][row] += delta * x[tok][col], lane = token
        for (int i = lane; i < M8 * RP; i += 32) cr[i] = 0.f;
        int2 en[CAP / 32];
#pragma unroll
        for (int i = 0; i < CAP / 32; ++i) en[i] = Ent[(size_t)g * CAP + lane + 32 * i];
        int2* ents = reinterpret_cast<int2*>(cr + M8 * RP);
#pragma unroll
        for (int i = 0; i < CAP / 32; ++i) ents[lane + 32 * i] = en[i];
        __syncwarp();
        asm volatile("griddepcontrol.wait;" ::: "memory");
        for (int i = g * 32 + lane; i < zn4; i += gridDim.x * 32) zb[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        if constexpr (RZ) {
            for (int i = g * 32 + lane; i < m * 64; i += gridDim.x * 32)
                reinterpret_cast<float4*>(rlz)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
            __threadfence();
            __syncwarp();
            if (lane == 0) atomicAdd(zf + 128, 1);
        }
        const __nv_bfloat16* xr = x + (size_t)(lane < m ? lane : m - 1) * K;
        for (int e0 = 0; e0 < CAP; e0 += 8) {
            if (ents[e0].x < 0) break;
            float v[8];
            int2 ee[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                ee[j] = ents[e0 + j];
                v[j] = __bfloat162float(xr[ee[j].x >= 0 ? (ee[j].x & 0xFFFF) : 0]);
            }
            if (lane < m)
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    if (ee[j].x >= 0) cr[lane * RP + (ee[j].x >> 16)] += __int_as_float(ee[j].y) * v[j];
        }
        __syncwarp();
        asm volatile("bar.sync 2, %0;" :: "r"((NW + 2) * 32) : "memory");
        return;
    }
    const int n = lane >> 2, q = lane & 3;
    float acc[TPW][MT][4];
    float accr[MT][4];
#pragma unroll
    for (int j = 0; j < MT; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) accr[j][i] = 0.f;
#pragma unroll
    for (int t = 0; t < TPW; ++t)
#pragma unroll
        for (int j = 0; j < MT; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[t][j][i] = 0.f;
    const uint32_t woff = warp * (TPW * 1536) + lane * 16;
    const int lr = lane & 7, lc = lane >> 3;
    const uint32_t xoff = SB + warp * XBOX + (X1 ? 0 : lr * 128);
    const int xsw = X1 ? (warp & 7) : lr;
    if (RT) fk_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&rbar)), 0);
    int zc = 0;
    if (RZ && threadIdx.x == 0) zc = atomicAdd(zf + g, 1) + 1;
    for (int s = 0; s < nst; ++s) {
        const int b = s % ST;
        fk_wait(bb + 8 * b, (s / ST) & 1);
        const uint32_t st = sbase + b * STB;
        uint4 a[TPW][3];
#pragma unroll
        for (int t = 0; t < TPW; ++t)
#pragma unroll
            for (int sl = 0; sl < 3; ++sl) a[t][sl] = fk_lds(st + woff + t * 1536 + sl * 512);
        uint4 xv[MT][2];
#pragma unroll
        for (int j = 0; j < MT; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t ad = st + xoff + j * 1024 + (((4 * h + lc) ^ xsw) << 4);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(xv[j][h].x), "=r"(xv[j][h].y), "=r"(xv[j][h].z), "=r"(xv[j][h].w) : "r"(ad));
            }
        uint4 rw0 = make_uint4(0u, 0u, 0u, 0u), rw1 = rw0;  // router A rows lane >> 2 (lanes 0..15), [k16 step][k half]
        if (RT && lane < 16) {
            rw0 = fk_lds(rbase + s * RB + warp * 512 + lane * 32);
            rw1 = fk_lds(rbase + s * RB + warp * 512 + lane * 32 + 16);
        }
        // X1: order this warp's generic-proxy reads of the slot before the producer's next TMA (async proxy) write into
        // it; without the fence, graph replays saw 4..46 CTAs a replay compute on a partly overwritten stage
        if constexpr (X1) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bb + 8 * (ST + b)) : "memory");
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int t = 0; t < TPW; ++t) {
                const uint4& s01 = a[t][i >> 1];
                const uint32_t nb = i == 0 ? a[t][2].x : i == 1 ? a[t][2].y : i == 2 ? a[t][2].z : a[t][2].w;
                const uint4 f = fk_decode((i & 1) ? s01.z : s01.x, (i & 1) ? s01.w : s01.y, nb);
#pragma unroll
                for (int j = 0; j < MT; ++j) {
                    const uint4& v = xv[j][i >> 1];
                    fk_mma(acc[t][j], f, (i & 1) ? v.z : v.x, (i & 1) ? v.w : v.y);
                }
            }
            if constexpr (RT) {
                const uint4& rs = (i >> 1) ? rw1 : rw0;
                const uint4 ra = make_uint4((i & 1) ? rs.z : rs.x, 0u, (i & 1) ? rs.w : rs.y, 0u);
#pragma unroll
                for (int j = 0; j < MT; ++j) {
                    const uint4& v = xv[j][i >> 1];
                    fk_mma(accr[j], ra, (i & 1) ? v.z : v.x, (i & 1) ? v.w : v.y);
                }
            }
        }
        if constexpr (RZ) {
            if (s == 0) {
                // the router's stage: warp w holds x box w (k w * 64 .. + 64) of slot 0 in xv; router rows rt * 16 ..
                fk_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&rbar)), 0);
                const int rg = g & 7;
                float az[2][MT][4];
#pragma unroll
                for (int r = 0; r < 2; ++r)
#pragma unroll
                    for (int j = 0; j < MT; ++j)
#pragma unroll
                        for (int c = 0; c < 4; ++c) az[r][j][c] = 0.f;
#pragma unroll
                for (int r = 0; r < 2; ++r)
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint32_t ra = sbase + RZA + (((warp * 2 + r) * 4 + i) * 2) * 512 + lane * 16;
                        const uint4 ah = fk_lds(ra), al = fk_lds(ra + 512);
#pragma unroll
                        for (int j = 0; j < MT; ++j) {
                            const uint4& v = xv[j][i >> 1];
                            const uint32_t b0 = (i & 1) ? v.z : v.x, b1 = (i & 1) ? v.w : v.y;
                            fk_mma(az[r][j], ah, b0, b1);
                            fk_mma(az[r][j], al, b0, b1);
                        }
                    }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                asm volatile("bar.sync 3, %0;" :: "r"(NW * 32) : "memory");
                if (threadIdx.x == 0)
                    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&zbar))) : "memory");
                float* zr = reinterpret_cast<float*>(smem + RZA + 32768);  // [warp][tok 32][row 32]
#pragma unroll
                for (int r = 0; r < 2; ++r)
#pragma unroll
                    for (int j = 0; j < MT; ++j) {
                        const int tok = j * 8 + 2 * q, row = r * 16 + n;
                        zr[(warp * 32 + tok) * 32 + row] = az[r][j][0];
                        zr[(warp * 32 + tok + 1) * 32 + row] = az[r][j][1];
                        zr[(warp * 32 + tok) * 32 + row + 8] = az[r][j][2];
                        zr[(warp * 32 + tok + 1) * 32 + row + 8] = az[r][j][3];
                    }
            }
            if (s == 1) {
                // the router's combine, one stage later so slot 1's loads and mma are not held behind it
                const int rg = g & 7;
                const float* zr = reinterpret_cast<const float*>(smem + RZA + 32768);
                if (threadIdx.x == 0) {
                    int f;
                    do {
                        asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(f) : "l"(zf + 128) : "memory");
                    } while (f < zc * (int)gridDim.x);
                }
                asm volatile("bar.sync 3, %0;" :: "r"(NW * 32) : "memory");
                {
                    const int e = threadIdx.x, tok = e >> 3, r4 = (e & 7) * 4;
                    if (tok < m) {
                        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
                        for (int w = 0; w < NW; ++w) {
                            const float4 u = *reinterpret_cast<const float4*>(zr + (w * 32 + tok) * 32 + r4);
                            v.x += u.x;
                            v.y += u.y;
                            v.z += u.z;
                            v.w += u.w;
                        }
                        asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                                     :: "l"(rlz + tok * 256 + rg * 32 + r4), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
                    }
                }
                asm volatile("bar.sync 3, %0;" :: "r"(NW * 32) : "memory");
                if (threadIdx.x == 0) {
                    __threadfence();
                    atomicAdd(zf + 129, 1);
                }
            }
        }
    }
    float* red = reinterpret_cast<float*>(smem);  // [NW][M8][RP] in the drained ring
    asm volatile("bar.sync 1, %0;" :: "r"(NW * 32) : "memory");
#pragma unroll
    for (int t = 0; t < TPW; ++t) {
        const float sc = Scale[g * TPW + t];
        float* rw = red + warp * M8 * RP + t * 16;
#pragma unroll
        for (int j = 0; j < MT; ++j) {
            const int tok = j * 8 + 2 * q;
            rw[tok * RP + n] = acc[t][j][0] * sc;
            rw[(tok + 1) * RP + n] = acc[t][j][1] * sc;
            rw[tok * RP + n + 8] = acc[t][j][2] * sc;
            rw[(tok + 1) * RP + n + 8] = acc[t][j][3] * sc;
        }
    }
    if constexpr (RT) {
        if (lane < 16)
#pragma unroll
            for (int j = 0; j < MT; ++j) {
                const int tok = j * 8 + 2 * q;
                rrs[(warp * M8 + tok) * 4 + n] = accr[j][0];
                rrs[(warp * M8 + tok + 1) * 4 + n] = accr[j][1];
            }
    }
    asm volatile("griddepcontrol.wait;" ::: "memory");  // before any global write
    asm volatile("bar.sync 2, %0;" :: "r"((NW + 2) * 32) : "memory");
    if constexpr (RT) {
        if (threadIdx.x < 2 * m) {
            const int tok = threadIdx.x >> 1, r = threadIdx.x & 1;
            float vh = 0.f, vl = 0.f;
#pragma unroll
            for (int w = 0; w < NW; ++w) {
                vh += rrs[(w * M8 + tok) * 4 + 2 * r];
                vl += rrs[(w * M8 + tok) * 4 + 2 * r + 1];
            }
            rout[(size_t)tok * ldo + 2 * g + r] = vh + vl;
        }
    }
    if constexpr (FN) {
        static_assert(ROWS == 32, "fk FN: a warp holds one token's 32 columns");
        const int col = g * ROWS + lane;
        const float gn = gain[col];
        const int k4 = col & ~3, o = col & 3;
        const int dst = ((k4 & ~63) | (((k4 >> 2) & 3) << 4) | (((k4 >> 4) & 3) << 1)) + (o & 1) + 8 * (o >> 1);
        const int N = gridDim.x * ROWS;
        for (int tok = warp; tok < m; tok += NW) {
            float v = cr[tok * RP + lane];
#pragma unroll
            for (int w = 0; w < NW; ++w) v += red[(w * M8 + tok) * RP + lane];
            const float sq = fk_wsum(v * v);
            if (lane == 0) part[tok * gridDim.x + g] = sq;
            xn[(size_t)tok * N + dst] = __float2bfloat16_rn(v * gn);
        }
        if constexpr (RZ) {  // gemm1 waits on this count instead of fkz's completion (zroute does not wait on it)
            __threadfence();
            asm volatile("bar.sync 1, %0;" :: "r"(NW * 32) : "memory");
            if (threadIdx.x == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(zf + 132) : "memory");
        }
        return;
    }
    for (int e = threadIdx.x; e < m * ROWS; e += NW * 32) {
        const int tok = e / ROWS, rl = e - tok * ROWS;
        float v = cr[tok * RP + rl];
#pragma unroll
        for (int w = 0; w < NW; ++w) v += red[(w * M8 + tok) * RP + rl];
        out[(size_t)tok * ldo + g * ROWS + rl] = v;
    }
}

// fr_kernel (the bf16-proj part's FR, dc5b02b4879c) for qkv: x as the mma A side (tokens as M, 16 per tile), weight
// rows as N in NG groups of 8 per block over all of K, no split-K: qkv_gate's 2304 rows run 96 blocks of 24 rows
// instead of fk's 72 of 32. pack_fr's 12-bit format: unit [3][32 lanes][16 B] per (8-row group, 8 k16 steps).
// Layer changes as in fk: FP32 out with a row stride, programmatic launch with the first stages' W copies issued
// before griddepcontrol.wait (x after it), evict_first W, optional early trigger, zbuf zeroed by the corrections warp.
template <int MT, int NG, int NW, int ST>
__device__ __forceinline__ void fr_consume(const uint32_t sbase, const uint32_t bb, const int nst, const int warp,
                                           const int lane, float* red) {
    constexpr int SB = NW * NG * 1536;
    // MT 0: m <= 8, an 8-token box, A rows 8-15 zero (ldmatrix.x2)
    constexpr int TM = MT ? MT : 1, M16 = MT ? MT * 16 : 8, CB = M16 * 128, XB = 2 * NW * CB;
    constexpr int RP = NG * 8 + 4;
    constexpr int STB = SB + XB;
    const int gr = lane >> 2, q = lane & 3;
    float acc[TM][NG][4];
#pragma unroll
    for (int t = 0; t < TM; ++t)
#pragma unroll
        for (int j = 0; j < NG; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[t][j][i] = 0.f;
    const uint32_t woff = warp * (NG * 1536) + lane * 16;
    const int lr = lane & 7, li = lane >> 3;
    const uint32_t xoff = SB + 2 * warp * CB + ((MT ? (li & 1) * 8 : 0) + lr) * 128;
    const int xch = MT ? li >> 1 : li & 1;
    for (int s = 0; s < nst; ++s) {
        const int b = s % ST;
        fk_wait(bb + 8 * b, (s / ST) & 1);
        const uint32_t st = sbase + b * STB;
        uint4 a[NG][3];
#pragma unroll
        for (int t = 0; t < NG; ++t)
#pragma unroll
            for (int sl = 0; sl < 3; ++sl) a[t][sl] = fk_lds(st + woff + t * 1536 + sl * 512);
        uint4 xv[8][TM];
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int t = 0; t < TM; ++t) {
                const uint32_t ad = st + xoff + (j >> 2) * CB + t * 2048 + (((2 * (j & 3) + xch) ^ lr) << 4);
                if constexpr (MT > 0) {
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                                 : "=r"(xv[j][t].x), "=r"(xv[j][t].y), "=r"(xv[j][t].z), "=r"(xv[j][t].w) : "r"(ad));
                } else {
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                                 : "=r"(xv[j][t].x), "=r"(xv[j][t].z) : "r"(ad));
                    xv[j][t].y = 0u;
                    xv[j][t].w = 0u;
                }
            }
        __syncwarp();
        if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bb + 8 * (ST + b)) : "memory");
#pragma unroll
        for (int v = 0; v < 4; ++v) {
#pragma unroll
            for (int n = 0; n < NG; ++n) {
                const uint4& s01 = a[n][v >> 1];
                const uint32_t nb = v == 0 ? a[n][2].x : v == 1 ? a[n][2].y : v == 2 ? a[n][2].z : a[n][2].w;
                const uint4 f = fk_decode((v & 1) ? s01.z : s01.x, (v & 1) ? s01.w : s01.y, nb);
#pragma unroll
                for (int t = 0; t < TM; ++t) {
                    fk_mma(acc[t][n], xv[2 * v][t], f.x, f.z);
                    fk_mma(acc[t][n], xv[2 * v + 1][t], f.y, f.w);
                }
            }
        }
    }
    asm volatile("bar.sync 1, %0;" :: "r"(NW * 32) : "memory");
#pragma unroll
    for (int t = 0; t < TM; ++t)
#pragma unroll
        for (int n = 0; n < NG; ++n) {
            float* rw = red + (warp * M16 + t * 16 + gr) * RP + n * 8 + 2 * q;
            rw[0] = acc[t][n][0];
            rw[1] = acc[t][n][1];
            if constexpr (MT > 0) {
                rw[8 * RP] = acc[t][n][2];
                rw[8 * RP + 1] = acc[t][n][3];
            }
        }
}

template <int MT, int NG, int NW, int ST, bool XP, bool CV = false>
__global__ void __launch_bounds__((NW + 2) * 32, 1) fr_kernel(const __grid_constant__ CUtensorMap tx,
    const uint4* __restrict__ Wp, const int2* __restrict__ Ent, const float* __restrict__ Scale,
    const __nv_bfloat16* __restrict__ x, float* __restrict__ out, int ldo, int m, int N, int K, int trig, int pre,
    float4* __restrict__ zb, int zn4) {
    constexpr int CAP = 128;
    constexpr int KS = NW * 8;
    constexpr int SB = NW * NG * 1536;
    constexpr int M16 = MT ? MT * 16 : 8, CB = M16 * 128;
    constexpr int ROWS = NG * 8, RP = ROWS + 4;
    constexpr int STB = SB + 2 * NW * CB;
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    unsigned char* smem = smem_raw + ((1024 - (static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw)) & 1023)) & 1023);
    __shared__ __align__(8) unsigned long long bars[2 * ST];
    __shared__ float scl[ROWS];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = blockIdx.x;
    const int gs = g * NG;  // first 8-row group
    const int nst = (K / 16) / KS;
    const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    const uint32_t bb = static_cast<uint32_t>(__cvta_generic_to_shared(bars));
    float* cr = reinterpret_cast<float*>(smem + ST * STB);  // [M16][RP] the corrections' partial
    if (threadIdx.x == 0) {
        for (int i = 0; i < ST; ++i) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bb + 8 * i) : "memory");
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bb + 8 * (ST + i)), "r"(NW) : "memory");
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (warp == NW) {  // producer; W interleaved [s][g]
        if (lane == 0) {
            const unsigned char* wsrc = reinterpret_cast<const unsigned char*>(Wp) + (size_t)gs * NW * 1536;
            const size_t sstride = (size_t)(N / 8) * NW * 1536;
            // XP (MT > 0, m < M16): boxes of exactly m rows (no zero fill); rows m..M16-1 keep stale bytes that
            // only reach accumulator rows never stored
            const int mb = XP ? m : M16;
            const uint32_t txb = SB + 2 * NW * mb * 128;
            uint64_t pol;
            asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
            auto xcopy = [&](int s, int b) {
                const uint32_t full = bb + 8 * b;
                if constexpr (!XP) {
                    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes"
                                 " [%0], [%1, {%2, %3, %4}], [%5];"
                                 :: "r"(sbase + b * STB + SB), "l"(&tx), "r"(0), "r"(0), "r"(s * 2 * NW), "r"(full) : "memory");
                } else {
                    for (int c = 0; c < 2 * NW; ++c)
                        asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes"
                                     " [%0], [%1, {%2, %3, %4}], [%5];"
                                     :: "r"(sbase + b * STB + SB + c * CB), "l"(&tx), "r"(0), "r"(0), "r"(s * 2 * NW + c),
                                        "r"(full) : "memory");
                }
            };
            if (trig == 2) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // at entry
            const int npre = min(min(nst, ST), pre);
            for (int s = 0; s < npre; ++s) {
                const uint32_t full = bb + 8 * s;
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(full), "r"(txb) : "memory");
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                             :: "r"(sbase + s * STB), "l"(wsrc + (size_t)s * sstride), "r"(SB), "r"(full), "l"(pol) : "memory");
            }
            asm volatile("griddepcontrol.wait;" ::: "memory");
            for (int s = 0; s < npre; ++s) xcopy(s, s);
            for (int s = npre; s < nst; ++s) {
                const int b = s % ST;
                if (s >= ST) fk_wait(bb + 8 * (ST + b), ((s / ST) - 1) & 1);
                const uint32_t full = bb + 8 * b;
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(full), "r"(txb) : "memory");
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                             :: "r"(sbase + b * STB), "l"(wsrc + (size_t)s * sstride), "r"(SB), "r"(full), "l"(pol) : "memory");
                xcopy(s, b);
            }
            if (trig == 1) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        }
        __syncwarp();
        asm volatile("bar.sync 2, %0;" :: "r"((NW + 2) * 32) : "memory");
        return;
    }
    if (warp == NW + 1) {  // corrections: cr[tok][row] += delta * x[tok][col], lane = token
        if (lane < ROWS) scl[lane] = Scale[(size_t)gs * 8 + lane];
        for (int i = lane; i < M16 * RP; i += 32) cr[i] = 0.f;
        int2 en[CAP / 32];
#pragma unroll
        for (int i = 0; i < CAP / 32; ++i) en[i] = Ent[(size_t)g * CAP + lane + 32 * i];
        int2* ents = reinterpret_cast<int2*>(cr + M16 * RP);
#pragma unroll
        for (int i = 0; i < CAP / 32; ++i) ents[lane + 32 * i] = en[i];
        __syncwarp();
        asm volatile("griddepcontrol.wait;" ::: "memory");
        for (int i = g * 32 + lane; i < zn4; i += gridDim.x * 32) zb[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        const __nv_bfloat16* xr = x + (size_t)(lane < m ? lane : m - 1) * K;
        for (int e0 = 0; e0 < CAP; e0 += 8) {
            if (ents[e0].x < 0) break;
            float v[8];
            int2 ee[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                ee[j] = ents[e0 + j];
                v[j] = __bfloat162float(xr[ee[j].x >= 0 ? (ee[j].x & 0xFFFF) : 0]);
            }
            if (lane < m)
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    if (ee[j].x >= 0) cr[lane * RP + (ee[j].x >> 16)] += __int_as_float(ee[j].y) * v[j];
        }
        __syncwarp();
        asm volatile("bar.sync 2, %0;" :: "r"((NW + 2) * 32) : "memory");
        return;
    }
    float* red = reinterpret_cast<float*>(smem);  // [NW][M16][RP] in the drained ring
    fr_consume<MT, NG, NW, ST>(sbase, bb, nst, warp, lane, red);
    asm volatile("griddepcontrol.wait;" ::: "memory");  // before any global write
    asm volatile("bar.sync 2, %0;" :: "r"((NW + 2) * 32) : "memory");
    for (int e = threadIdx.x; e < m * ROWS; e += NW * 32) {
        const int tok = e / ROWS, rl = e - tok * ROWS;
        float v = 0.f;
#pragma unroll
        for (int w = 0; w < NW; ++w) v += red[(w * M16 + tok) * RP + rl];
        out[(size_t)tok * ldo + gs * 8 + rl] = v * scl[rl] + cr[tok * RP + rl];
    }
}

static PFN_cuTensorMapEncodeTiled_v12000 fk_encode = nullptr;

// x [rows][K] BF16 as a 3D map (64 k, rows, K / 64 chunks; row stride K * 2 B, chunk stride 128 B), so one copy lands
// box_c consecutive 64-wide k chunks as [box_c][box_rows][64] SW128 tiles (rows past `rows` zero-filled).
static CUtensorMap fk_map3(const void* p, uint64_t K, uint64_t rows, uint32_t box_rows, uint32_t box_c) {
    if (!fk_encode) {
        cudaDriverEntryPointQueryResult q;
        void* fn = nullptr;
        cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q);
        TORCH_CHECK(fn != nullptr, "no cuTensorMapEncodeTiled");
        fk_encode = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(fn);
    }
    CUtensorMap mp;
    cuuint64_t dims[3] = {64, rows, K / 64};
    cuuint64_t strides[2] = {K * 2, 128};
    cuuint32_t box[3] = {64, box_rows, box_c};
    cuuint32_t es[3] = {1, 1, 1};
    CUresult r = fk_encode(&mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(p), dims, strides, box, es,
                           CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                           CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (3D) failed: ", (int)r);
    return mp;
}

template <int MT, int TPW, int NW, int ST, bool FN = false, bool RT = false, bool X1 = false, bool RZ = false>
static void fk_t(const torch::Tensor& Wc, const torch::Tensor& Ent, const torch::Tensor& Scale, const torch::Tensor& x,
                 torch::Tensor& out, int m, int N, int K, int trig, int pre, const torch::Tensor& zbuf,
                 const float* gain = nullptr, __nv_bfloat16* xn = nullptr, float* part = nullptr,
                 const unsigned char* rw = nullptr, float* rout = nullptr, int* xflag = nullptr,
                 const unsigned char* rz = nullptr, float* rlz = nullptr, int* zf = nullptr) {
    constexpr int ROWS = TPW * 16, M8 = MT * 8;
    const size_t stb = (size_t)NW * TPW * 1536 + (size_t)NW * (X1 ? 128 : MT * 1024);
    const size_t red = (size_t)NW * M8 * (ROWS + 4) * 4;
    const size_t rreg = RT ? (size_t)(K / 16 / (NW * 4)) * NW * 512 : 0;
    const size_t ring = RZ ? 2 * stb + (size_t)NW * TPW * 1536 + 65536 : (size_t)ST * stb;
    const size_t smem = std::max(ring, red) + rreg + (size_t)M8 * (ROWS + 4) * 4 + 128 * 8 + 1024;
    const CUtensorMap tx = fk_map3(x.data_ptr(), K, m, X1 ? 1 : M8, NW);
    auto kern = fk_kernel<MT, TPW, NW, ST, FN, RT, X1, RZ>;
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        attr_set = true;
    }
    cudaLaunchConfig_t lc = {};
    lc.gridDim = dim3(N / ROWS);
    lc.blockDim = dim3((NW + 2) * 32);
    lc.dynamicSmemBytes = smem;
    lc.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    lc.attrs = at;
    lc.numAttrs = 1;
    cudaError_t err = cudaLaunchKernelEx(&lc, kern, tx, reinterpret_cast<const uint4*>(Wc.data_ptr()),
                                         reinterpret_cast<const int2*>(Ent.data_ptr()), Scale.data_ptr<float>(),
                                         reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), out.data_ptr<float>(),
                                         (int)out.stride(0), m, K, trig, pre,
                                         reinterpret_cast<float4*>(zbuf.data_ptr()), (int)(zbuf.numel() / 4),
                                         gain, xn, part, rw, rout, xflag, rz, rlz, zf);
    TORCH_CHECK(err == cudaSuccess, "fk launch: ", cudaGetErrorString(err));
}

// out[:m, :N] (FP32, row stride out.stride(0)) = x @ W.T over _fk_pack's W; tpw / nw / st as packed, early PDL
// trigger, stages whose W copies go out before griddepcontrol.wait.
static void fk_any(torch::Tensor Wc, torch::Tensor Ent, torch::Tensor Scale, torch::Tensor x, torch::Tensor out,
                   int64_t TPW, int64_t NW, int64_t ST, int64_t trig, int64_t pre, torch::Tensor zbuf, int* xf) {
    const int m = x.size(0), N = out.size(1), K = x.size(1);
    const int mt = (m + 7) / 8;
    TORCH_CHECK(m >= 1 && m <= 32 && (K / 16) % (NW * 4) == 0 && N % (TPW * 16) == 0 && x.is_contiguous()
                && out.stride(1) == 1 && out.scalar_type() == torch::kFloat32 && zbuf.numel() % 4 == 0, "fk: unsupported shape");
#define FKD(TPW_, NW_, ST_) \
    if (TPW == TPW_ && NW == NW_ && ST == ST_) { \
        if (mt == 1) return fk_t<1, TPW_, NW_, ST_>(Wc, Ent, Scale, x, out, m, N, K, (int)trig, (int)pre, zbuf, nullptr, nullptr, nullptr, nullptr, nullptr, xf); \
        if (mt == 2) return fk_t<2, TPW_, NW_, ST_>(Wc, Ent, Scale, x, out, m, N, K, (int)trig, (int)pre, zbuf, nullptr, nullptr, nullptr, nullptr, nullptr, xf); \
        if (mt == 3) return fk_t<3, TPW_, NW_, ST_>(Wc, Ent, Scale, x, out, m, N, K, (int)trig, (int)pre, zbuf, nullptr, nullptr, nullptr, nullptr, nullptr, xf); \
        return fk_t<4, TPW_, NW_, ST_>(Wc, Ent, Scale, x, out, m, N, K, (int)trig, (int)pre, zbuf, nullptr, nullptr, nullptr, nullptr, nullptr, xf); \
    }
    FK_CONFIGS
#undef FKD
    TORCH_CHECK(false, "fk: unsupported config");
}

void fk(torch::Tensor Wc, torch::Tensor Ent, torch::Tensor Scale, torch::Tensor x, torch::Tensor out, int64_t TPW,
        int64_t NW, int64_t ST, int64_t trig, int64_t pre, torch::Tensor zbuf) {
    fk_any(Wc, Ent, Scale, x, out, TPW, NW, ST, trig, pre, zbuf, nullptr);
}

// fk at m = 1 (T = 1 sliding pooler) with a one-row x box per warp (X1): 1 KB of x per stage instead of 8 KB of
// mostly zero fill, so the ring holds more W stages in the same shared memory
void fk1(torch::Tensor Wc, torch::Tensor Ent, torch::Tensor Scale, torch::Tensor x, torch::Tensor out, int64_t TPW,
         int64_t NW, int64_t ST, int64_t trig, int64_t pre, torch::Tensor zbuf) {
    const int m = x.size(0), N = out.size(1), K = x.size(1);
    TORCH_CHECK(m == 1 && TPW == 2 && NW == 8 && (K / 16) % (NW * 4) == 0 && N % 32 == 0 && x.is_contiguous()
                && out.stride(1) == 1 && out.scalar_type() == torch::kFloat32 && zbuf.numel() % 4 == 0, "fk1: unsupported shape");
    if (ST == 8) return fk_t<1, 2, 8, 8, false, false, true>(Wc, Ent, Scale, x, out, m, N, K, (int)trig, (int)pre, zbuf);
    TORCH_CHECK(false, "fk1: unsupported config");
}

// fk whose x wait is the router's published flag (lz with pub) instead of griddepcontrol.wait: xflag[0] set once the
// router's block 0 has passed its wait, xflag[1] the arrival count the last block uses to re-arm it
void fkx(torch::Tensor Wc, torch::Tensor Ent, torch::Tensor Scale, torch::Tensor x, torch::Tensor out, int64_t TPW,
         int64_t NW, int64_t ST, int64_t trig, int64_t pre, torch::Tensor zbuf, torch::Tensor xflag) {
    fk_any(Wc, Ent, Scale, x, out, TPW, NW, ST, trig, pre, zbuf, xflag.data_ptr<int>());
}

// fk with the router riding in the ring (RT, up to 8 tokens): Rw = _fkr_pack's router hi | lo rows, rout [m, 2 * grid]
// FP32 (the same row stride as out) = the router's logits, hi and lo products summed in FP32.
void fkr(torch::Tensor Wc, torch::Tensor Ent, torch::Tensor Scale, torch::Tensor x, torch::Tensor out, torch::Tensor Rw,
         torch::Tensor rout, int64_t TPW, int64_t NW, int64_t ST, int64_t trig, int64_t pre) {
    const int m = x.size(0), N = out.size(1), K = x.size(1);
    TORCH_CHECK(m >= 1 && m <= 8 && TPW == 2 && NW == 8 && ST == 4 && (K / 16) % (NW * 4) == 0 && N % 32 == 0
                && x.is_contiguous() && out.stride(1) == 1 && out.scalar_type() == torch::kFloat32
                && rout.stride(0) == out.stride(0) && rout.stride(1) == 1 && rout.size(1) == 2 * (N / 32)
                && rout.scalar_type() == torch::kFloat32 && Rw.is_contiguous() && Rw.numel() == (int64_t)(N / 32) * 2 * 2 * 2 * K,
                "fkr: unsupported shape");
    return fk_t<1, 2, 8, 4, false, true>(Wc, Ent, Scale, x, out, m, N, K, (int)trig, (int)pre, out.narrow(0, 0, 0),
                                         nullptr, nullptr, nullptr, reinterpret_cast<const unsigned char*>(Rw.data_ptr()),
                                         rout.data_ptr<float>());
}

// fk with the pre-expert norm's gain fused (FN): xn [m, N] bf16 (permuted K layout) = (x @ W.T) * gain and
// part [m][N / 32] FP32 sums of squares, nothing in out (an empty FP32 view; it also serves as the empty zbuf).
void fkn(torch::Tensor Wc, torch::Tensor Ent, torch::Tensor Scale, torch::Tensor x, torch::Tensor out, int64_t TPW,
         int64_t NW, int64_t ST, int64_t trig, int64_t pre, torch::Tensor gain, torch::Tensor xn, torch::Tensor part,
         torch::Tensor xflag) {
    int* xf = xflag.numel() ? xflag.data_ptr<int>() : nullptr;
    const int m = x.size(0), N = xn.size(1), K = x.size(1);
    const int mt = (m + 7) / 8;
    TORCH_CHECK(m >= 9 && m <= 32 && (K / 16) % (NW * 4) == 0 && TPW == 2 && N % 32 == 0 && x.is_contiguous()
                && xn.is_contiguous() && xn.size(0) == m && part.numel() == m * (N / 32) && gain.numel() == N
                && out.numel() == 0 && out.scalar_type() == torch::kFloat32, "fkn: unsupported shape");
    const float* gp = gain.data_ptr<float>();
    __nv_bfloat16* xp = reinterpret_cast<__nv_bfloat16*>(xn.data_ptr());
    float* pp = part.data_ptr<float>();
#define FKND(TPW_, NW_, ST_) \
    if (TPW == TPW_ && NW == NW_ && ST == ST_) { \
        if (mt == 2) return fk_t<2, TPW_, NW_, ST_, true>(Wc, Ent, Scale, x, out, m, N, K, (int)trig, (int)pre, out, gp, xp, pp, nullptr, nullptr, xf); \
        if (mt == 3) return fk_t<3, TPW_, NW_, ST_, true>(Wc, Ent, Scale, x, out, m, N, K, (int)trig, (int)pre, out, gp, xp, pp, nullptr, nullptr, xf); \
        return fk_t<4, TPW_, NW_, ST_, true>(Wc, Ent, Scale, x, out, m, N, K, (int)trig, (int)pre, out, gp, xp, pp, nullptr, nullptr, xf); \
    }
    FKN_CONFIGS
#undef FKND
    TORCH_CHECK(false, "fkn: unsupported config");
}

// fkn with the router folded in (RZ, 25 <= m <= 32): Rz is _fkz_pack's [128 blocks][64 KB] BF16 hi | lo fragments,
// rl [m][256] FP32 logits (hi and lo products summed), zf the call counters (prepare's zeros).
void fkz(torch::Tensor Wc, torch::Tensor Ent, torch::Tensor Scale, torch::Tensor x, torch::Tensor out, int64_t TPW,
         int64_t NW, int64_t ST, int64_t trig, int64_t pre, torch::Tensor gain, torch::Tensor xn, torch::Tensor part,
         torch::Tensor Rz, torch::Tensor rl, torch::Tensor zf) {
    const int m = x.size(0), N = xn.size(1), K = x.size(1);
    TORCH_CHECK(m >= 25 && m <= 32 && K == 8192 && TPW == 2 && NW == 8 && ST == 3 && pre == 2 && N == 4096
                && x.is_contiguous() && xn.is_contiguous() && xn.size(0) == m && part.numel() == m * (N / 32)
                && gain.numel() == N && out.numel() == 0 && out.scalar_type() == torch::kFloat32
                && Rz.numel() == (int64_t)128 * 65536 && rl.is_contiguous() && rl.size(0) == m && rl.size(1) == 256
                && rl.scalar_type() == torch::kFloat32 && zf.numel() >= 130, "fkz: unsupported shape");
    return fk_t<4, 2, 8, 3, true, false, false, true>(Wc, Ent, Scale, x, out, m, N, K, (int)trig, (int)pre, out,
        gain.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(xn.data_ptr()), part.data_ptr<float>(), nullptr, nullptr,
        nullptr, reinterpret_cast<const unsigned char*>(Rz.data_ptr()), rl.data_ptr<float>(), zf.data_ptr<int>());
}

template <int MT, int NG, int NW, int ST, bool CV = false>
static void fr_t(const torch::Tensor& Wp, const torch::Tensor& Ent, const torch::Tensor& Scale, const torch::Tensor& x,
                 torch::Tensor& out, int m, int N, int K, int trig, int pre, const torch::Tensor& zbuf) {
    constexpr int ROWS = NG * 8, M16 = MT ? MT * 16 : 8;
    const size_t stb = (size_t)NW * NG * 1536 + (size_t)2 * NW * M16 * 128;
    const size_t red = (size_t)NW * M16 * (ROWS + 4) * 4;
    const size_t smem = std::max((size_t)ST * stb, red) + (size_t)M16 * (ROWS + 4) * 4 + 128 * 8 + 1024;
    const bool xp = MT > 0 && m < M16;
    const CUtensorMap tx = xp ? fk_map3(x.data_ptr(), K, m, m, 1) : fk_map3(x.data_ptr(), K, m, M16, 2 * NW);
    auto kern = xp ? fr_kernel<MT, NG, NW, ST, true, CV> : fr_kernel<MT, NG, NW, ST, false, CV>;
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(fr_kernel<MT, NG, NW, ST, true, CV>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        cudaFuncSetAttribute(fr_kernel<MT, NG, NW, ST, false, CV>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        if (CV) {  // the whole carveout as shared memory, so the sliding attention's CTAs fit beside a block
            cudaFuncSetAttribute(fr_kernel<MT, NG, NW, ST, true, CV>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(fr_kernel<MT, NG, NW, ST, false, CV>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        }
        attr_set = true;
    }
    cudaLaunchConfig_t lc = {};
    lc.gridDim = dim3(N / ROWS);
    lc.blockDim = dim3((NW + 2) * 32);
    lc.dynamicSmemBytes = smem;
    lc.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    lc.attrs = at;
    lc.numAttrs = 1;
    cudaError_t err = cudaLaunchKernelEx(&lc, kern, tx, reinterpret_cast<const uint4*>(Wp.data_ptr()),
                                         reinterpret_cast<const int2*>(Ent.data_ptr()), Scale.data_ptr<float>(),
                                         reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), out.data_ptr<float>(),
                                         (int)out.stride(0), m, N, K, trig, pre,
                                         reinterpret_cast<float4*>(zbuf.data_ptr()), (int)(zbuf.numel() / 4));
    TORCH_CHECK(err == cudaSuccess, "fr launch: ", cudaGetErrorString(err));
}

// out[:m, :N] (FP32, row stride out.stride(0)) = x @ W.T over _fr_pack's W
void fr(torch::Tensor Wp, torch::Tensor Ent, torch::Tensor Scale, torch::Tensor x, torch::Tensor out, int64_t NG,
        int64_t NW, int64_t ST, int64_t trig, int64_t pre, torch::Tensor zbuf) {
    const int m = x.size(0), N = out.size(1), K = x.size(1);
    TORCH_CHECK(m >= 1 && m <= 32 && (K / 16) % (NW * 8) == 0 && N % (NG * 8) == 0 && x.is_contiguous()
                && out.stride(1) == 1 && out.scalar_type() == torch::kFloat32 && zbuf.numel() % 4 == 0, "fr: unsupported shape");
// trig 2 (entry trigger, sliding layers): instances with the full shared-memory carveout, so sd2 lands beside
#define FRD(NG_, NW_, ST_) \
    if (NG == NG_ && NW == NW_ && ST == ST_ && trig == 2 && m > 8 && m <= 16) \
        return fr_t<1, NG_, NW_, ST_, true>(Wp, Ent, Scale, x, out, m, N, K, (int)trig, (int)pre, zbuf); \
    if (NG == NG_ && NW == NW_ && ST == ST_) { \
        if (m <= 8) return fr_t<0, NG_, NW_, ST_>(Wp, Ent, Scale, x, out, m, N, K, (int)trig, (int)pre, zbuf); \
        if (m <= 16) return fr_t<1, NG_, NW_, ST_>(Wp, Ent, Scale, x, out, m, N, K, (int)trig, (int)pre, zbuf); \
        return fr_t<2, NG_, NW_, ST_>(Wp, Ent, Scale, x, out, m, N, K, (int)trig, (int)pre, zbuf); \
    }
    FR_CONFIGS
#undef FRD
    TORCH_CHECK(false, "fr: unsupported config");
}
"""
FK_CPP = ("void fk(torch::Tensor Wc, torch::Tensor Ent, torch::Tensor Scale, torch::Tensor x, torch::Tensor out, "
          "int64_t TPW, int64_t NW, int64_t ST, int64_t trig, int64_t pre, torch::Tensor zbuf);\n"
          "void fk1(torch::Tensor Wc, torch::Tensor Ent, torch::Tensor Scale, torch::Tensor x, torch::Tensor out, "
          "int64_t TPW, int64_t NW, int64_t ST, int64_t trig, int64_t pre, torch::Tensor zbuf);\n"
          "void fkn(torch::Tensor Wc, torch::Tensor Ent, torch::Tensor Scale, torch::Tensor x, torch::Tensor out, "
          "int64_t TPW, int64_t NW, int64_t ST, int64_t trig, int64_t pre, torch::Tensor gain, torch::Tensor xn, "
          "torch::Tensor part, torch::Tensor xflag);\n"
          "void fkz(torch::Tensor Wc, torch::Tensor Ent, torch::Tensor Scale, torch::Tensor x, torch::Tensor out, "
          "int64_t TPW, int64_t NW, int64_t ST, int64_t trig, int64_t pre, torch::Tensor gain, torch::Tensor xn, "
          "torch::Tensor part, torch::Tensor Rz, torch::Tensor rl, torch::Tensor zf);\n"
          "void fkr(torch::Tensor Wc, torch::Tensor Ent, torch::Tensor Scale, torch::Tensor x, torch::Tensor out, "
          "torch::Tensor Rw, torch::Tensor rout, int64_t TPW, int64_t NW, int64_t ST, int64_t trig, int64_t pre);\n"
          "void fkx(torch::Tensor Wc, torch::Tensor Ent, torch::Tensor Scale, torch::Tensor x, torch::Tensor out, "
          "int64_t TPW, int64_t NW, int64_t ST, int64_t trig, int64_t pre, torch::Tensor zbuf, torch::Tensor xflag);\n"
          + "void fr(torch::Tensor Wp, torch::Tensor Ent, torch::Tensor Scale, torch::Tensor x, torch::Tensor out, "
            "int64_t NG, int64_t NW, int64_t ST, int64_t trig, int64_t pre, torch::Tensor zbuf);\n")

# Projections on fk_kernel by token range: (TPW row tiles per block, NW consumer warps, ST stages, early trigger,
# stages requested before griddepcontrol.wait) per projection ("p": the pooler on the forked router path); checked
# first. A projection whose weights don't fit pack_y's format keeps its other kernels.
FK_CFG = {(1, 1): {"p": (2, 8, 4, 1, 4)}, (2, 8): {"qkv": (2, 8, 3, 1, 3), "p": (2, 8, 4, 1, 4)}, (9, 16): {"qkv": (2, 8, 3, 1, 3), "p": (2, 8, 3, 1, 2), "u": (4, 4, 6, 1, 6), "o": (4, 4, 4, 1, 4)}, (17, 32): {"qkv": (2, 8, 3, 1, 3), "p": (2, 8, 3, 1, 2), "u": (4, 4, 5, 1, 5)}}
# Projections that stay on their other kernels on sliding-window layers: there the attention's KV gathers go out
# before its PDL wait only while it is co-resident with qkv, and fk_kernel's one big block per SM blocks that.
FK_FULL_ONLY = ("qkv",)
FK_SLIDING = {}  # per-projection config overrides on sliding-window layers
FK_SLIDING_QKV_MAX_TOKENS = 8  # up to here sliding layers keep every FK_CFG projection (no sd2 behind qkv)
FK_INSTANCES = sorted({c[:3] for t in FK_CFG.values() for c in t.values()} | {c[:3] for c in FK_SLIDING.values()})
# qkv on fr_kernel where FK_CFG puts it on fk_kernel, up to FR_MAX_TOKENS: (NG 8-row groups per block, NW
# consumer warps, ST stages, early trigger, stages requested before griddepcontrol.wait)
FR_QKV_CFG = (3, 4, 4, 1, 1)  # qkv is the graph's first kernel: nothing to overlap, x right behind W
FR_MAX_TOKENS = 32
# sliding layers past FK_SLIDING_QKV_MAX_TOKENS: qkv on fr_kernel with the trigger at entry, so the sliding attention
# (sd2, 66 KB, 128 threads) launches at once and lands beside fr's blocks (fr asks for the whole carveout as shared
# memory; with the default carveout sd2 waited for fr to drain, d16 sliding x0.95): (max tokens, cfg)
FR_SLIDING_CFG = [(16, (3, 4, 4, 2, 1))]  # (T 17-32: fr needs ST 3 and ~160 KB, sd2<7> does not fit beside it; pwg)
FK_SRC = FK_SRC.replace("FK_CONFIGS", " ".join(f"FKD({a},{b},{c})" for a, b, c in FK_INSTANCES))
FK_SRC = FK_SRC.replace("FR_CONFIGS", "FRD(3,4,4)")
# the fused-norm pooler's instances (FK_CFG's "p" past 8 tokens)
FKN_INSTANCES = sorted({c["p"][:3] for (lo, hi), c in FK_CFG.items() if hi > 8 and "p" in c and c["p"][0] == 2})
FK_SRC = FK_SRC.replace("FKN_CONFIGS", " ".join(f"FKND({a},{b},{c})" for a, b, c in FKN_INSTANCES))
FKN_EARLY_TT = (24,)  # item tokens whose EARLY gemm1 still takes the fold
FK1_D1S_P = (2, 8, 8, 1, 8)  # T = 1 sliding pooler on fk1 (X1 one-row x box): TPW, NW, ST, trig, pre
FK1_D1F_P = (2, 8, 8, 1, 6)  # T = 1 full layers: 6 stages before the PDL wait
FKZ, FKZ_MIN = True, 25  # T FKZ_MIN..32 folded path: the router inside the pooler's launch (fkz) and zroute
FK_NORM = True  # T 9-32 forked path: the pre-expert norm's gain in the pooler's epilogue (fkn), its scale in gemm1
_FK = None


def _fk():
    global _FK
    if _FK is None:
        with _build_lock("fk"):
            if _FK is None:
                _FK = load_inline(name="muse_layer_fk_v3rx1z7", cpp_sources=FK_CPP, cuda_sources=FK_SRC, functions=["fk", "fk1", "fr", "fkn", "fkr", "fkx", "fkz"],
                                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
                                  extra_ldflags=["-lcuda"], verbose=False)
    return _FK


def _fkz_pack(hi, lo):
    """The router's BF16 hi | lo [256, 8192] for fk_kernel<RZ>: block g = sr * 8 + rg takes rows rg * 32 .. + 32 and
    k sr * 512 .. + 512; [g][warp = kq * 2 + bx][rt][k16 step i][hi, lo][lane = 4 n + q][m16n8k16 A regs][2], row
    rg * 32 + rt * 16 + rh * 8 + n, k sr * 512 + kq * 128 + bx * 64 + i * 16 + kh * 8 + 2 q + e (register kh * 2 + rh)."""
    w2 = torch.stack((hi, lo)).reshape(2, 8, 2, 2, 8, 16, 4, 2, 4, 2, 4, 2)
    return w2.permute(5, 1, 6, 7, 2, 8, 0, 4, 10, 9, 3, 11).contiguous().view(torch.uint8).reshape(-1)


def _fk_pack(w, tpw, nw, cap=128):
    """[N, K] bf16 -> fk_kernel's (Wc uint8 [S][G][NW][tpw][3][32][16], Ent int32 [G][cap][2], Scale f32 [T]) or
    None: _qp_pack_x's 12-bit codes in natural k order (k16 stages of NW * 4 steps), re-laid out by _qp_requant
    (checked bit for bit), each block's correction entries gathered into one list, W interleaved stage-major."""
    pk = _qp_pack_x(w, tpw, nw * 4, nw, perm=False)
    if pk is None:
        return None
    Wc, Ent, Scale = pk
    Wy = _qp_requant(Wc)
    if Wy is None:
        return None
    n, k = w.shape
    G, S = n // 16 // tpw, (k // 16) // (nw * 4)
    e = Ent[: G * S * 64 * 2].view(G, S * 64, 2)
    valid = e[..., 0] >= 0
    cnt = valid.sum(-1)
    if int(cnt.max()) > cap:
        return None
    order = torch.argsort((~valid).int(), dim=-1, stable=True)  # each block's entries first
    eg = torch.gather(e, 1, order[..., None].expand(-1, -1, 2))[:, :cap]
    if eg.shape[1] < cap:
        eg = torch.cat([eg, eg.new_zeros(G, cap - eg.shape[1], 2)], 1)
    pos = torch.arange(cap, device=w.device)[None, :]
    eg = torch.where((pos < cnt[:, None])[..., None], eg, torch.tensor([-1, 0], dtype=torch.int32, device=w.device))
    Wy = Wy.view(G, -1, nw * tpw * 1536).transpose(0, 1).contiguous()
    return Wy, eg.contiguous(), Scale


def _fk_bank(weights):
    src = {"qkv": weights["qkv_gate"], "o": weights["o"], "u": weights["unpooler"], "p": weights["pooler"]}
    need = sorted({(name, c[0], c[1]) for t in FK_CFG.values() for name, c in t.items()})
    bank = {}
    for name, tpw, nw in need:
        pk = _fk_pack(src[name].contiguous(), tpw, nw)
        if pk is not None:
            bank[(name, tpw, nw)] = pk
    return bank


def _fk_cfg(tokens, bank):
    for (lo, hi), c in FK_CFG.items():
        if lo <= tokens <= hi:
            return {name: v for name, v in c.items() if (name, v[0], v[1]) in bank}
    return {}


def _fr_pack(w, ng, nw, cap=128):
    """[N, K] bf16 -> fr_kernel's (Wp uint8 [S][G][NW][NG][3][32][16], Ent int32 [G][cap][2], Scale f32 [N]) or None.
    Per-row 16-exponent window (pack_kq's), 12-bit codes laid out per lane as B fragments: unit (8-row group, 8 k16
    steps) = two planes of low bytes (wa, wb of decodes v, v + 1) and one of sign | code >> 1 nibbles. Checks the
    kernel's decode (emulated) plus the corrections reproduce W bit for bit."""
    n, k = w.shape
    rows, kst = ng * 8, nw * 128
    if n % rows or k % kst or k > 65536:
        return None
    G, S = n // rows, k // kst
    dev = w.device
    bits = w.contiguous().view(torch.int16).int() & 0xFFFF
    e = (bits >> 7) & 0xFF
    emax = e.max(-1).values
    eb, best = None, None
    for d in range(13, 20):  # per row: the 16-exponent window [eb, eb + 15] with the fewest misses
        c = (emax - d).clamp(1, 239)
        cnt = ((e < c[:, None]) | (e > c[:, None] + 15)).sum(-1)
        if eb is None:
            eb, best = c, cnt
        else:
            eb = torch.where(cnt < best, c, eb)
            best = torch.minimum(cnt, best)
    bad = (e < eb[:, None]) | (e > eb[:, None] + 15)
    code = (e - eb[:, None]).clamp(0, 15)
    sg = (bits >> 15) & 1
    m7 = bits & 0x7F
    lb = ((code & 1) << 7) | m7
    c1 = code >> 1
    dec_bits = (bits & 0x8000) | ((eb[:, None] + code) << 7) | m7
    dec = _qp_i16(dec_bits).view(torch.bfloat16)
    r, cc = bad.nonzero(as_tuple=True)
    delta = w[r, cc].double() - dec[r, cc].double()
    d32 = delta.float()
    if not (bool((d32.double() == delta).all()) and bool(torch.isfinite(d32).all())):
        return None
    # k = ((s NW + warp) 8 + 2 v + p) 16 + half 8 + q 2 + h; row = g rows + grp 8 + g8
    sh = (G, ng, 8, S, nw, 2, 2, 2, 2, 4, 2)  # G, grp, g8, S, warp, sl, vl, p, half, q, h
    low = lb.view(sh).permute(3, 0, 4, 1, 5, 2, 9, 6, 8, 7, 10).reshape(S, G, nw, ng, 2, 32, 16)
    perm = (3, 0, 4, 1, 2, 9, 5, 6, 8, 7, 10)  # S, G, warp, grp, g8, q, sl, vl, half, p, h
    C = c1.view(sh).permute(*perm).reshape(S, G, nw, ng, 32, 4, 2, 4)  # [.., lane, v, half, j]
    Sb = sg.view(sh).permute(*perm).reshape(S, G, nw, ng, 32, 4, 2, 4)
    nbb = C[..., 0, :] | (torch.roll(Sb[..., 1, :], 1, -1) << 3) | (C[..., 1, :] << 4) | (Sb[..., 0, :] << 7)
    nbb = nbb.to(torch.uint8).reshape(S, G, nw, ng, 1, 32, 16)
    Wp = torch.cat([low.to(torch.uint8), nbb], 4).contiguous()
    # decode check (torch emulation of the kernel's cy_decode on this layout)
    words = Wp[:, :, :, :, 2].contiguous().view(torch.int32).long() & 0xFFFFFFFF  # [S,G,nw,ng,32,4 v]
    rot = ((words >> 4) | (words << 28)) & 0xFFFFFFFF
    HA = (words & 0x87878787) | 0x38383838
    HB = (rot & 0x87878787) | 0x38383838
    hi = torch.stack([torch.stack([(H >> (8 * j)) & 0xFF for j in range(4)], -1) for H in (HA, HB)], -2)  # [..,32,v,half,j]
    lo = Wp[:, :, :, :, :2].long().view(S, G, nw, ng, 2, 32, 2, 2, 4).permute(0, 1, 2, 3, 5, 4, 6, 7, 8)
    lo = lo.reshape(S, G, nw, ng, 32, 4, 2, 4)
    kd = (hi << 8) | lo
    kd = kd.view(S, G, nw, ng, 8, 4, 2, 2, 2, 2, 2)  # S, G, warp, grp, g8, q, sl, vl, half, p, h
    kd = kd.permute(1, 3, 4, 0, 2, 6, 7, 9, 8, 5, 10).reshape(n, k)
    kd = (kd & 0x807F) | ((((kd >> 7) & 0xFF) - 112 + eb[:, None].long()) << 7)
    if not bool((kd == dec_bits.long()).all()):
        return None
    if not bool(((dec_bits == bits) | bad).all()):
        return None
    blk, rl = r // rows, r % rows
    cnt = torch.bincount(blk, minlength=G)
    if r.numel() and int(cnt.max()) > cap:
        return None
    order = torch.argsort(blk, stable=True)
    eoff = torch.zeros(G + 1, dtype=torch.int64, device=dev)
    eoff[1:] = torch.cumsum(cnt, 0)
    bs = blk[order]
    pos = torch.arange(bs.numel(), device=dev) - eoff[bs]
    Ent = torch.zeros(G * cap, 2, dtype=torch.int32, device=dev)
    Ent[:, 0] = -1
    if r.numel():
        Ent[bs * cap + pos] = torch.stack([(cc | (rl << 16)).int(), d32.view(torch.int32)], -1)[order]
    Scale = torch.pow(2.0, (eb - 112).double()).float().contiguous()
    return Wp.view(S, -1), Ent, Scale


def _fr_bank(weights):
    pk = _fr_pack(weights["qkv_gate"].contiguous(), FR_QKV_CFG[0], FR_QKV_CFG[1])
    return {} if pk is None else {"qkv": pk}


def _fk_run(state, name, x, out, c, zbuf=None):
    """out = x @ W.T on fk_kernel; zbuf (FP32, numel a multiple of 4) is zeroed meanwhile."""
    if c[0] == "frs":
        _fk().fr(*state["fr"][name], x, out, *c[1], out[:0] if zbuf is None else zbuf)
        return
    if name in state.get("fr", {}) and 1 < x.shape[0] <= FR_MAX_TOKENS:
        _fk().fr(*state["fr"][name], x, out, *FR_QKV_CFG, out[:0] if zbuf is None else zbuf)
        return
    _fk().fk(*state["fk"][(name, c[0], c[1])], x, out, *c, out[:0] if zbuf is None else zbuf)


def _qp_requant(Wc):
    """pack_x's 12-bit chunks [..., 3, 32, 16] -> pack_y's planes (cy_decode / cq_decode), or None. Checks the new
    decode against the old one bit for bit."""
    sh = Wc.shape
    words = Wc.view(torch.int32)  # [..., 3, 32, 4]
    smw = torch.stack([words[..., 0, :, 0:2], words[..., 0, :, 2:4], words[..., 1, :, 0:2], words[..., 1, :, 2:4]], -3)
    kd = _qp_decword(smw, words[..., 2, :, :].transpose(-1, -2))  # [..., 4 fragments, 32, 8]
    sg, c, mn = (kd >> 15) & 1, ((kd >> 7) & 0xFF) - 112, kd & 0x7F
    if not bool(((c >= 0) & (c < 16)).all()):
        return None
    lb = ((c & 1) << 7) | mn
    h = c >> 1
    nb = sum(((h[..., j] & 7) | (sg[..., j] << 7) | ((h[..., 4 + j] & 7) << 4) | (sg[..., 4 + (j - 1) % 4] << 3)) << (8 * j)
             for j in range(4))  # [..., 4, 32]
    lw = torch.stack([lb[..., 0] | (lb[..., 1] << 8) | (lb[..., 2] << 16) | (lb[..., 3] << 24),
                      lb[..., 4] | (lb[..., 5] << 8) | (lb[..., 6] << 16) | (lb[..., 7] << 24)], -1)  # [..., 4, 32, 2]
    o = torch.stack([torch.cat([lw[..., 0, :, :], lw[..., 1, :, :]], -1), torch.cat([lw[..., 2, :, :], lw[..., 3, :, :]], -1),
                     nb.transpose(-1, -2)], -3)  # [..., 3, 32, 4], 0..2^32 - 1
    nbx = o[..., 2, :, :].transpose(-1, -2)
    rot = ((nbx >> 4) | (nbx << 28)) & 0xFFFFFFFF
    ha, hb = (nbx & 0x87878787) | 0x38383838, (rot & 0x87878787) | 0x38383838
    lwx = torch.stack([o[..., 0, :, 0:2], o[..., 0, :, 2:4], o[..., 1, :, 0:2], o[..., 1, :, 2:4]], -3)
    dec = torch.stack([((((ha if e < 4 else hb) >> (8 * (e % 4))) & 0xFF) << 8) | ((lwx[..., e // 4] >> (8 * (e % 4))) & 0xFF)
                       for e in range(8)], -1)
    if not bool((dec == kd).all()):
        return None
    return (((o + (1 << 31)) % (1 << 32)) - (1 << 31)).to(torch.int32).contiguous().view(torch.uint8).view(sh)


def _bwc_pack(w, S):
    """[N, K] bf16 -> bwc's (Wc uint8 [N/64][K/64][4 warps][3][32][16], Ent int32 [N/64 * S][64][2], Scale f32
    [N/16]), or None if the weights don't fit: _qp_pack_x's lossless 12-bit format (natural k order, one 16-row
    tile per warp, bit-exact checked there), the corrections regrouped by block (64 rows, split s of K)."""
    n, k = w.shape
    if n % 64 or k % 64:
        return None
    pk = _qp_pack_x(w, 1, k // 16, 1, perm=False)
    if pk is None:
        return None
    wc, ent, scale = pk
    T, dev = n // 16, w.device
    wc = wc.view(n // 64, 4, k // 64, 3, 32, 16).permute(0, 2, 1, 3, 4, 5).contiguous()
    wc = _qp_requant(wc)  # cq_decode's planes
    if wc is None:
        return None
    e = ent[:T * 128].view(T, 64, 2)
    tt, slot = (e[..., 0] >= 0).nonzero(as_tuple=True)
    ex = e[tt, slot, 0]
    col, row, dl = ex & 0xFFFF, tt * 16 + (ex >> 16), e[tt, slot, 1]
    kt_end = torch.tensor([(s + 1) * (k // 64) // S for s in range(S)], device=dev)  # split s: k tiles below
    blk = (row // 64) * S + torch.searchsorted(kt_end, col // 64, right=True)
    rl = row % 64
    order = torch.argsort(blk * 65536 + rl, stable=True)
    nblk = (n // 64) * S
    cnt = torch.bincount(blk, minlength=nblk)
    if blk.numel() and int(cnt.max()) > 64:
        return None
    eoff = torch.zeros(nblk + 1, dtype=torch.int64, device=dev)
    eoff[1:] = torch.cumsum(cnt, 0)
    bs = blk[order]
    pos = torch.arange(bs.numel(), device=dev) - eoff[bs]
    E = torch.zeros(nblk * 64, 2, dtype=torch.int32, device=dev)
    E[:, 0] = -1
    if blk.numel():
        # the first entry of each run of one row's entries holds the run length (bits 22..28)
        key = bs * 64 + rl[order]
        _, rcnt = torch.unique_consecutive(key, return_counts=True)
        first = torch.cumsum(rcnt, 0) - rcnt
        run = torch.zeros_like(key)
        run[first] = rcnt
        E[bs * 64 + pos] = torch.stack([(col[order] | (rl[order] << 16) | (run << 22)).int(), dl[order].int()], -1)
    return wc, E.contiguous(), scale


def _bwq_bank(weights, hi, lo):
    """bwq's weights: (pooler Wc, Ent, Scale at BWQ_CFG's split, router hi | lo tiles), or None if they don't fit."""
    p = weights["pooler"]
    if tuple(p.shape) != (4096, HIDDEN) or tuple(hi.shape) != (256, HIDDEN) or HIDDEN % 64:
        return None
    pk = _bwc_pack(p, BWQ_CFG[0])
    if pk is None:
        return None
    return (*pk, _bwq_rpack(torch.cat((hi, lo))))


def _bwc_bank(weights):
    """Compressed weights by (projection, split-K S) for every BWC_CFG entry; a projection whose weights don't fit
    the format is left out (it keeps its uncompressed kernel)."""
    src = {"qkv": weights["qkv_gate"], "o": weights["o"], "u": weights["unpooler"], "p": weights["pooler"]}
    need = sorted({(name, c[0]) for t in BWC_CFG.values() for name, c in t.items()})
    bank = {}
    for name, S in need:
        pk = _bwc_pack(src[name], S)
        if pk is not None:
            bank[(name, S)] = pk
    return bank


def _bwc_cfg(tokens, bank):
    for (lo, hi), c in BWC_CFG.items():
        if lo <= tokens <= hi:
            return {name: v for name, v in c.items() if (name, v[0]) in bank}
    return {}

_PWG = None


def _pwg():
    global _PWG
    if _PWG is None:
        with _build_lock("pwg"):
            if _PWG is None:
                _PWG = load_inline(name="muse_layer_pwg_hybrid1", cpp_sources=PWG_CPP, cuda_sources=PWG_SRC, functions=["pwg", "pwgp", "bwg", "bwc", "bwq", "ohybrid"],
                                   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
                                   extra_ldflags=["-lcuda"], verbose=False)
    return _PWG


# qkv_gate from WBF_QKV_MIN to WBF_QKV_MAX tokens (wbf): pwgp's split-K over pre-packed tiles with no cluster and no
# DSMEM exchange. Block (group, s) runs W rows [64 group, +64) against all m tokens over k tiles
# [s KT / S, (s + 1) KT / S) (thread 0 the TMA producer, warpgroup 1 the wgmma consumer), stages its FP32 partial
# [token][64 rows] (row stride 68 floats, conflict-free) in the drained ring and adds it into the FP32 output by one
# 256 B bulk reduce per token. Warps 1-3 of block s = 0 zero the group's output tile after griddepcontrol.wait and
# publish flags[WBF_ZF + group] = call (fence + release); each block bumps its own call counter flags[b] and
# acquires that flag before its reduce (same launch, one wave). PDL as pwgp: the first ST weight stages go out
# before griddepcontrol.wait, launch_dependents once the loads are issued.
WBF_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>

__device__ __forceinline__ void mb_wait(uint32_t bar, uint32_t ph) {
    asm volatile("{\n.reg .pred p;\nWAIT_%=:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
                 "@!p bra WAIT_%=;\n}" :: "r"(bar), "r"(ph) : "memory");
}

__device__ __forceinline__ uint64_t sdesc(uint32_t addr) {
    return (uint64_t)((addr & 0x3FFFF) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
""" + _wgmma_ss(128) + r"""
#define WBF_ZF 512
template <int S, int ST>
__global__ void __launch_bounds__(256, 1) wbf_kernel(const __grid_constant__ CUtensorMap tx,
                                                     float* __restrict__ out, const __nv_bfloat16* __restrict__ wp,
                                                     int* __restrict__ flags, int m, int N, int KT) {
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    constexpr int MB = 128;
    constexpr int WB = 64 * 128;
    constexpr int SB = WB + MB * 128;
    const uint32_t raw = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
    const uint32_t base = (raw + 1023) & ~1023u;
    const uint32_t bars = base + ST * SB;  // full[ST], empty[ST], zready
    const uint32_t zrb = bars + 16 * ST;
    const int group = blockIdx.x / S, s = blockIdx.x - group * S;
    const int kt0 = s * KT / S, nk = (s + 1) * KT / S - kt0;
    const int n0 = group * 64;
    const int call = flags[blockIdx.x] + 1;
    if (threadIdx.x == 0) {
        for (int i = 0; i < ST; ++i) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bars + 8 * i) : "memory");
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 4;" :: "r"(bars + 8 * (ST + i)) : "memory");
        }
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(zrb) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    if (threadIdx.x < 128) {
        if (threadIdx.x == 0) {
            uint64_t pol;
            asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
            const int npre = nk < ST ? nk : ST;
            for (int i = 0; i < npre; ++i) {
                const uint32_t fb = bars + 8 * i;
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fb), "r"(WB + m * 128) : "memory");
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                             " [%0], [%1], 8192, [%2], %3;"
                             :: "r"(base + i * SB), "l"(wp + ((size_t)group * KT + kt0 + i) * 4096), "r"(fb), "l"(pol)
                             : "memory");
            }
            asm volatile("griddepcontrol.wait;" ::: "memory");
            for (int i = 0; i < npre; ++i)
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
                             " [%0], [%1, {%2, %3}], [%4];"
                             :: "r"(base + i * SB + WB), "l"(&tx), "r"((kt0 + i) * 64), "r"(0), "r"(bars + 8 * i) : "memory");
            for (int i = npre; i < nk; ++i) {
                const int st = i % ST;
                mb_wait(bars + 8 * (ST + st), ((i / ST) & 1) ^ 1);
                const uint32_t fb = bars + 8 * st;
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fb), "r"(WB + m * 128) : "memory");
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                             " [%0], [%1], 8192, [%2], %3;"
                             :: "r"(base + st * SB), "l"(wp + ((size_t)group * KT + kt0 + i) * 4096), "r"(fb), "l"(pol)
                             : "memory");
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
                             " [%0], [%1, {%2, %3}], [%4];"
                             :: "r"(base + st * SB + WB), "l"(&tx), "r"((kt0 + i) * 64), "r"(0), "r"(fb) : "memory");
            }
            asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
            flags[blockIdx.x] = call;
            int f;
            do {
                asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(f) : "l"(flags + WBF_ZF + group) : "memory");
            } while (f - call < 0);
            asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(zrb) : "memory");
        } else if (s == 0 && threadIdx.x >= 32) {
            const int zt = threadIdx.x - 32;
            asm volatile("griddepcontrol.wait;" ::: "memory");
            const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
            for (int idx = zt; idx < m * 16; idx += 96)
                *reinterpret_cast<float4*>(out + (size_t)(idx >> 4) * N + n0 + (idx & 15) * 4) = z;
            asm volatile("bar.sync 2, 96;" ::: "memory");
            if (zt == 0) {
                __threadfence();
                asm volatile("fence.proxy.async.global;" ::: "memory");
                asm volatile("st.release.gpu.global.b32 [%0], %1;" :: "l"(flags + WBF_ZF + group), "r"(call) : "memory");
            }
        }
        return;
    }
    float acc[MB / 2];
#pragma unroll
    for (int i = 0; i < MB / 2; ++i) acc[i] = 0.f;
    const int tid = threadIdx.x - 128;
    const int lane = threadIdx.x & 31, w = tid >> 5;
    for (int i = 0; i < nk; ++i) {
        const int st = i % ST;
        mb_wait(bars + 8 * st, (i / ST) & 1);
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
        const uint32_t a = base + st * SB, b = a + WB;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) wgmma_n128(acc, sdesc(a + kk * 32), sdesc(b + kk * 32));
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
        asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
        if (i > 0 && lane == 0)
            asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bars + 8 * (ST + (i - 1) % ST)) : "memory");
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    asm volatile("bar.sync 1, 128;" ::: "memory");  // every wgmma of the warpgroup is done reading the ring
    // acc[4j + e]: W row 16 w + g (+8 for e >= 2), token 8 j + 2 q (+1 for odd e); staged at token * 68 + row.
    float* stg = reinterpret_cast<float*>(smem_raw + (base - raw));
    const int g = lane >> 2, q = lane & 3, r = 16 * w + g;
#pragma unroll
    for (int j = 0; j < MB / 8; ++j) {
        const int t = 8 * j + 2 * q;
        stg[t * 68 + r] = acc[4 * j];
        stg[(t + 1) * 68 + r] = acc[4 * j + 1];
        stg[t * 68 + r + 8] = acc[4 * j + 2];
        stg[(t + 1) * 68 + r + 8] = acc[4 * j + 3];
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("bar.sync 1, 128;" ::: "memory");
    if (tid < m) {
        mb_wait(zrb, 0);
        asm volatile("fence.proxy.async.global;" ::: "memory");
        asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], 256;"
                     :: "l"(out + (size_t)tid * N + n0), "r"(base + tid * 272) : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    }
}

static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;

static CUtensorMap make_map(const void* p, uint64_t inner, uint64_t outer, uint32_t box_in, uint32_t box_out) {
    if (!g_encode) {
        cudaDriverEntryPointQueryResult q;
        void* fn = nullptr;
        cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q);
        TORCH_CHECK(fn != nullptr, "no cuTensorMapEncodeTiled");
        g_encode = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(fn);
    }
    CUtensorMap mp;
    cuuint64_t dims[2] = {inner, outer};
    cuuint64_t strides[1] = {inner * 2};
    cuuint32_t box[2] = {box_in, box_out};
    cuuint32_t es[2] = {1, 1};
    CUresult r = g_encode(&mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(p), dims, strides, box, es,
                          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                          CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
    return mp;
}

template <int S>
static void wbf_t(const torch::Tensor& Wp, const torch::Tensor& x, torch::Tensor& out, torch::Tensor& flags) {
    constexpr int ST = (227 * 1024 - 2048) / ((64 + 128) * 128);
    const int m = x.size(0), N = out.size(1), K = x.size(1);
    const CUtensorMap tx = make_map(x.data_ptr(), K, m, 64, m);
    auto kern = wbf_kernel<S, ST>;
    const size_t smem = (size_t)ST * (64 + 128) * 128 + 16 * ST + 16 + 1024;
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        attr_set = true;
    }
    cudaLaunchConfig_t lc = {};
    lc.gridDim = dim3((N / 64) * S);
    lc.blockDim = dim3(256);
    lc.dynamicSmemBytes = smem;
    lc.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    lc.attrs = at;
    lc.numAttrs = 1;
    cudaError_t err = cudaLaunchKernelEx(&lc, kern, tx, out.data_ptr<float>(),
                                         reinterpret_cast<const __nv_bfloat16*>(Wp.data_ptr()), flags.data_ptr<int>(),
                                         m, N, K / 64);
    TORCH_CHECK(err == cudaSuccess, "wbf launch: ", cudaGetErrorString(err));
}

// Split-K S over pre-packed weights Wp ([N / 64][K / 64][64 x 64], swizzled) with FP32 partials reduced into the FP32
// out (zeroed in the same launch); flags: int32 [1024], zero at first use, kept across calls.
void wbf(torch::Tensor Wp, torch::Tensor x, torch::Tensor out, torch::Tensor flags, int64_t S) {
    const int m = x.size(0);
    TORCH_CHECK(m <= 128 && m > 0 && out.size(1) % 64 == 0 && x.size(1) % 64 == 0 && x.is_contiguous() &&
                Wp.numel() == out.size(1) * x.size(1) && out.scalar_type() == torch::kFloat32 &&
                (out.size(1) / 64) * S <= 512 && flags.numel() >= 1024, "wbf: unsupported shape");
    if (S == 3) return wbf_t<3>(Wp, x, out, flags);
    TORCH_CHECK(false, "wbf: unsupported config");
}
"""
WBF_CPP = "void wbf(torch::Tensor Wp, torch::Tensor x, torch::Tensor out, torch::Tensor flags, int64_t S);\n"

_WBF = None


def _wbf():
    global _WBF
    if _WBF is None:
        with _build_lock("wbf"):
            if _WBF is None:
                _WBF = load_inline(name="muse_layer_wbf_v1", cpp_sources=WBF_CPP, cuda_sources=WBF_SRC, functions=["wbf"],
                                   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
                                   extra_ldflags=["-lcuda"], verbose=False)
    return _WBF


LZ_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

__device__ __forceinline__ uint4 lz_ldw(const uint4* p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
__device__ __forceinline__ uint4 lz_ldx(const void* p) {
    uint4 r;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
__device__ __forceinline__ void lz_mma(float* c, const uint4& a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

// Router split-K without a cluster: lat_kernel's (8,1,1,8) layout (block b = group * 8 + s owns 16 outputs
// and k range [s*1024, +1024); warp w its 128 k; hi and lo as two A tiles into one FP32 accumulator), plus
// block 0 on a spare SM that zeroes out and then publishes flags[LZ_ZF] = call + 1 (fence + release). Each
// mma block's 9th warp bumps the block's own call counter flags[b] and polls (acquire) for the zeroer's
// flag, so the zero stores' fence runs on an SM with no weight traffic, off the mma blocks' critical path.
// After the barrier the block adds its FP32 partial with red.global.add. Wp: [16][8][8 warps][8][2][32] uint4.
#define LZ_ZF 256
#define LZ_XF 260  // the pooler's x flag (260) and its arrival count (261)
// RT 16-row tiles per block: warp w = tg * WKs + ks (WKs = 8 / RT) owns tile tg and k16 steps [s*KC + ks*8, +8),
// KC = WKs * 8, so S = 8 * RT k splits and 16 / RT row groups: 128 mma blocks for every RT.
__device__ __forceinline__ uint4 lz_lds(uint32_t a) {
    uint4 r;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a));
    return r;
}
// XT: the block's x slice [m][KC*16] comes into shared memory by one cp.async.bulk per token row (issued by
// the 9th warp, one mbarrier), instead of per-warp ld.global, so each x byte crosses L2->SM once per block.
template <int MT, int RT, int TPW, int XT>
__global__ void __launch_bounds__(288, 1) lz_kernel(const uint4* __restrict__ Wp, const __nv_bfloat16* __restrict__ x,
                                                    float* __restrict__ out, int* __restrict__ flags, int m, int ldo, int pub) {
    constexpr int N = 256, K = 8192, NL = 16, KPW = 8 / TPW, M8 = MT * 8, WR = RT / TPW, WKs = 8 / WR, KC = WKs * KPW, S = 8 * RT;
    constexpr int RS = RT * WKs * M8 * 20 * 4, XB = KC * 32, XS = XB + 64;
    extern __shared__ __align__(128) unsigned char lsm[];
    float* red = reinterpret_cast<float*>(lsm);  // [tile][ks][tok][20]
    const uint32_t xbar = (uint32_t)__cvta_generic_to_shared(lsm) + RS, xs = xbar + 128;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    if (blockIdx.x == 0) {
        const int z = *reinterpret_cast<volatile int*>(flags + LZ_ZF);
        asm volatile("griddepcontrol.wait;" ::: "memory");
        if (pub && threadIdx.x == 0)  // x is complete: the pooler (fkx) may read it
            asm volatile("st.release.gpu.global.b32 [%0], %1;" :: "l"(flags + LZ_XF), "r"(1) : "memory");
        float4* o4 = reinterpret_cast<float4*>(out);
        for (int i = threadIdx.x; i < m * (ldo / 4); i += blockDim.x) o4[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence();
            asm volatile("st.release.gpu.global.b32 [%0], %1;" :: "l"(flags + LZ_ZF), "r"(z + 1) : "memory");
        }
        return;
    }
    const int b = blockIdx.x - 1;
    if (warp == 8) {
        if (XT) {
            const int s = b % S;
            if (lane == 0) {
                asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(xbar));
                asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(xbar), "r"(m * XB) : "memory");
            }
            __syncwarp();
            if (lane < m)
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                             :: "r"(xs + lane * XS), "l"(x + (size_t)lane * K + s * KC * 16), "r"(XB), "r"(xbar) : "memory");
            asm volatile("bar.arrive 1, 288;" ::: "memory");
        }
        if (lane == 0) {
            volatile int* fb = flags + b;
            const int c = *fb + 1;
            *fb = c;
            int f;
            do {
                asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(f) : "l"(flags + LZ_ZF) : "memory");
            } while (f - c < 0);
        }
        __syncthreads();
        return;
    }
    uint4 a[NL];
    const uint4* wp = Wp + ((size_t)b * 8 + warp) * (NL * 32) + lane;
#pragma unroll
    for (int j = 0; j < NL; ++j) a[j] = lz_ldw(wp + j * 32);
    const int group = b / S, s = b - group * S;
    const int tg = warp / WKs, ks = warp - tg * WKs;
    asm volatile("griddepcontrol.wait;" ::: "memory");  // x is the previous kernel's output
    const int g = lane >> 2, q = lane & 3;
    const __nv_bfloat16* xp = x + (size_t)(s * KC + ks * KPW) * 16 + q * 8;
    uint4 xv[KPW / 2][MT];
    if (XT) {
        asm volatile("bar.sync 1, 288;" ::: "memory");
        asm volatile("{\n .reg .pred p;\n LZW_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n @!p bra LZW_%=;\n}"
                     :: "r"(xbar) : "memory");
        const uint32_t xa = xs + g * XS + (ks * KPW * 16 + q * 8) * 2;
#pragma unroll
        for (int p = 0; p < KPW / 2; ++p)
#pragma unroll
            for (int j = 0; j < MT; ++j) xv[p][j] = lz_lds(xa + j * 8 * XS + p * 64);
    } else {
#pragma unroll
        for (int p = 0; p < KPW / 2; ++p)
#pragma unroll
            for (int j = 0; j < MT; ++j) {
                const int tok = j * 8 + g;
                xv[p][j] = tok < m ? lz_ldx(xp + (size_t)tok * K + p * 32) : make_uint4(0, 0, 0, 0);
            }
    }
    float acc[TPW][MT][4];
#pragma unroll
    for (int t = 0; t < TPW; ++t)
#pragma unroll
        for (int j = 0; j < MT; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[t][j][i] = 0.f;
#pragma unroll
    for (int p = 0; p < KPW / 2; ++p)
#pragma unroll
        for (int e = 0; e < 2; ++e)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int t = 0; t < TPW; ++t)
#pragma unroll
                    for (int j = 0; j < MT; ++j)
                        lz_mma(acc[t][j], a[((2 * p + e) * TPW + t) * 2 + h], e ? xv[p][j].z : xv[p][j].x,
                               e ? xv[p][j].w : xv[p][j].y);
#pragma unroll
    for (int t = 0; t < TPW; ++t) {
        float* rw = red + ((tg * TPW + t) * WKs + ks) * M8 * 20;
#pragma unroll
        for (int j = 0; j < MT; ++j) {
            const int tok = j * 8 + 2 * q;
            rw[tok * 20 + g] = acc[t][j][0];
            rw[(tok + 1) * 20 + g] = acc[t][j][1];
            rw[tok * 20 + g + 8] = acc[t][j][2];
            rw[(tok + 1) * 20 + g + 8] = acc[t][j][3];
        }
    }
    __syncthreads();
    for (int e = threadIdx.x; e < m * RT * 4; e += 256) {
        const int tok = e / (RT * 4), r4 = e - tok * (RT * 4);
        const float* p = red + (r4 >> 2) * WKs * M8 * 20 + tok * 20 + (r4 & 3) * 4;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int k2 = 0; k2 < WKs; ++k2) {
            float4 w = *reinterpret_cast<const float4*>(p + k2 * M8 * 20);
            v.x += w.x; v.y += w.y; v.z += w.z; v.w += w.w;
        }
        float* dst = out + (size_t)tok * ldo + group * RT * 16 + r4 * 4;
        asm volatile("red.global.add.v4.f32 [%0], {%1,%2,%3,%4};"
                     :: "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
    }
}

void lz(torch::Tensor Wp, torch::Tensor x, torch::Tensor out, torch::Tensor flags, int64_t RT, int64_t TPW, int64_t XT,
        int64_t pub) {
    const int m = x.size(0);
    TORCH_CHECK(m >= 1 && m <= 32 && x.size(1) == 8192 && out.size(1) >= 256 && out.stride(1) == 1 && out.stride(0) % 4 == 0, "lz: unsupported shape");
    auto st = at::cuda::getCurrentCUDAStream();
    const uint4* w = reinterpret_cast<const uint4*>(Wp.data_ptr());
    const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    float* o = out.data_ptr<float>();
    int* f = flags.data_ptr<int>();
    const int mt = m > 16 ? 4 : (m > 8 ? 2 : 1);
#define LZ(MT_, RT_, TPW_, XT_) \
    if (mt == MT_ && RT == RT_ && TPW == TPW_ && XT == XT_) { \
        constexpr int wks = 8 / (RT_ / TPW_), sm = RT_ * wks * MT_ * 8 * 20 * 4 + (XT_ ? 128 + 32 * (wks * (8 / TPW_) * 32 + 64) : 0); \
        static bool attr = false; \
        if (!attr) { cudaFuncSetAttribute(lz_kernel<MT_, RT_, TPW_, XT_>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm); attr = true; } \
        cudaLaunchConfig_t lc = {}; \
        lc.gridDim = dim3(129); lc.blockDim = dim3(288); lc.dynamicSmemBytes = sm; lc.stream = st; \
        cudaLaunchAttribute at[1]; \
        at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; \
        at[0].val.programmaticStreamSerializationAllowed = 1; \
        lc.attrs = at; lc.numAttrs = 1; \
        cudaError_t err = cudaLaunchKernelEx(&lc, lz_kernel<MT_, RT_, TPW_, XT_>, w, xp, o, f, m, (int)out.stride(0), (int)pub); \
        TORCH_CHECK(err == cudaSuccess, "lz launch: ", cudaGetErrorString(err)); \
        return; \
    }
    LZ_CASES
#undef LZ
    TORCH_CHECK(false, "lz: unsupported config");
}
"""
# The fork path's router (T 9..32) on the bf16-proj part's lz_kernel: [(max m, (RT, TPW, XT))]. 128 split-K blocks
# load all of W (hi and lo as two A tiles into one FP32 accumulator) before the PDL wait, and add their FP32
# partials with red.global.add into rl[:, :256], which block 0 zeroed (rl[:, 256:] stays 0: moe_prep1 adds it).
LZ_CFG = [(16, (4, 2, 0)), (32, (4, 1, 0))]
LZ_XF = 260  # lz_kernel's LZ_XF: the pooler's x flag and its arrival count
LZ_XF_MAX = 16  # up to here the pooler waits on the flag (T 17..32 read x0.993 on decode 32 sliding, job 22838)
LZ_CPP = "void lz(torch::Tensor Wp, torch::Tensor x, torch::Tensor out, torch::Tensor flags, int64_t RT, int64_t TPW, int64_t XT, int64_t pub);\n"
_LZ = None


def _lz():
    global _LZ
    if _LZ is None:
        with _build_lock("lz"):
            if _LZ is None:
                _LZ = load_inline(name="muse_layer_lz2", cpp_sources=LZ_CPP,
                                  cuda_sources=LZ_SRC.replace("LZ_CASES", "LZ(2, 4, 2, 0) LZ(4, 4, 1, 0)"),
                                  functions=["lz"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
                                  verbose=False)
    return _LZ


def _lz_frag(w: torch.Tensor) -> torch.Tensor:
    """[N, K] bf16 -> [T][KT][32 lanes][8] in mma.m16n8k16 A-fragment order."""
    n, k = w.shape
    v = w.reshape(n // 16, 2, 8, k // 16, 2, 4, 2)  # T, h, g, KT, q, tq, e
    return v.permute(0, 3, 2, 5, 4, 1, 6).contiguous().reshape(n // 16, k // 16, 32, 8)


def _lz_kperm(k: int) -> torch.Tensor:
    """Column order within each 32-wide k block such that a lane's B fragments for two k16 steps are
    8 contiguous x elements (logical k -> physical column)."""
    perm = []
    for lk in range(32):
        st, l = divmod(lk, 16)
        hi, l = divmod(l, 8)
        q, e = divmod(l, 2)
        perm.append(8 * q + 4 * st + 2 * hi + e)
    return (torch.arange(k // 32)[:, None] * 32 + torch.tensor(perm)[None]).flatten()


def _lz_pack(ws, nw: int, rt: int, tpw: int, kpw: int) -> torch.Tensor:
    """NH [N, K] bf16 weights -> [G][S][WR][WKs][KPW][TPW][NH][32][8] (k permuted by _kperm)."""
    n, k = ws[0].shape
    idx = _lz_kperm(k).to(ws[0].device)
    f = torch.stack([_lz_frag(w[:, idx].contiguous()) for w in ws], dim=2)  # [T][KT][NH][32][8]
    wr = rt // tpw
    wks = nw // wr
    s = (k // 16) // (wks * kpw)
    f = f.reshape(n // 16 // rt, wr, tpw, s, wks, kpw, len(ws), 32, 8)
    return f.permute(0, 3, 1, 4, 5, 2, 6, 7, 8).contiguous()


# Dense projections on the TMA + wgmma kernel: (split-K S, token tile, blocks per SM, early PDL trigger) per
# projection, by token range (lo, hi). The trigger lets the next kernel launch while the GEMM drains; it loses
# where it chains into a PDL GEMV that then preloads beside the GEMM (o at 9-16, before the pooler GEMV).
PWG_CFG = {
    (9, 16): {"qkv": (3, 16, 2, 1), "o": (1, 16, 2, 1), "u": (1, 16, 2, 1)},
    (17, 32): {"qkv": (3, 32, 2, 1), "o": (1, 32, 2, 1), "pr": (2, 32, 2, 1), "u": (1, 32, 2, 1)},
}


# qkv from PWGP_QKV_MIN to PWGP_QKV_MAX tokens: pwgp (split-K S, token tile, blocks per SM) over pre-packed tiles.
PWGP_QKV_MIN, PWGP_QKV_MAX = 65, 128
PWGP_QKV_CFG = (3, 128, 1, 1)  # early PDL trigger: the attention launches while qkv drains
# qkv from WBF_QKV_MIN to WBF_QKV_MAX tokens (checked first): wbf, split-K S with FP32 bulk-reduce partials.
WBF_QKV_MIN, WBF_QKV_MAX, WBF_QKV_S = 65, 128, 3


def _pack_tiles(w):
    """[N, K] -> [N/64][K/64][64 rows][8 chunks][8], each 64 x 64 tile in the 128B-swizzled shared memory layout of
    a TMA load (16 B chunk c of row r at chunk c ^ (r & 7)). A permutation only."""
    n, k = w.shape
    v = w.reshape(n // 64, 64, k // 64, 8, 8).permute(0, 2, 1, 3, 4)  # group, k tile, row, chunk, e
    r = torch.arange(64, device=w.device)[:, None]
    idx = torch.arange(8, device=w.device)[None, :] ^ (r & 7)
    return v[:, :, r, idx].contiguous()


def _pwg_cfg(tokens):
    for (lo, hi), c in PWG_CFG.items():
        if lo <= tokens <= hi:
            return c
    return {}
QP_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>

// NUMA-local weight copies. H200's two L2 partitions each home every other 4 KB chunk of physical memory
// (an XOR hash of address bits; the two chunks of an aligned 8 KB pair are on opposite partitions).
// A dup buffer stores logical chunk j twice, at physical chunks 2j and 2j + 1, and each SM reads the
// copy homed on its own partition, so no weight byte crosses the link between the partitions. Both
// copies are identical, so a wrong guess costs only speed. prepare() measures, by latency: hmask (the
// hash bits within a 2 MB page, as chunk-index bits), pg (one bit per 2 MB page of the buffer, page 0 at
// chunk b0) and pm (SM -> partition). lab = 1: the chunk is homed on partition 0. hmask = 0: plain buffer.
struct NumaDup {
    unsigned long long b0, pg, pm0, pm1, pm2;
    unsigned hmask;
};
__device__ __forceinline__ uint32_t numa_part(const NumaDup& nd) {
    uint32_t sm;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    const unsigned long long w = sm < 64 ? nd.pm0 : sm < 128 ? nd.pm1 : nd.pm2;
    return (uint32_t)(w >> (sm & 63)) & 1u;
}
// logical uint4 index -> physical uint4 index in the dup buffer
__device__ __forceinline__ uint32_t numa_idx(const NumaDup& nd, uint32_t part, uint32_t li) {
    const uint32_t j = li >> 8;  // logical 4 KB chunk (256 uint4)
    const unsigned long long ca = nd.b0 + 2ull * j;
    const uint32_t lab = (__popcll(ca & nd.hmask) ^ (uint32_t)(nd.pg >> ((ca >> 9) - (nd.b0 >> 9)))) & 1u;
    return li + ((j + (lab ^ 1u ^ part)) << 8);
}
static NumaDup numa_args(const std::vector<int64_t>& v) {
    TORCH_CHECK(v.size() == 6, "numa args");
    NumaDup nd;
    nd.b0 = (unsigned long long)v[0];
    nd.pg = (unsigned long long)v[1];
    nd.pm0 = (unsigned long long)v[2];
    nd.pm1 = (unsigned long long)v[3];
    nd.pm2 = (unsigned long long)v[4];
    nd.hmask = (unsigned)v[5];
    return nd;
}

__device__ __forceinline__ uint4 ldg_stream(const uint4* p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}

// Same load, ordered against the cp.async wait so the prologue prefetch is issued before it.
__device__ __forceinline__ uint4 ldg_stream_pin(const uint4* p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory");
    return r;
}

__device__ __forceinline__ void mma16816(float* c, const uint4& a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

template <bool F32>
__device__ __forceinline__ void store4(void* out, size_t o, float4 v) {
    if (F32) {
        *reinterpret_cast<float4*>(reinterpret_cast<float*>(out) + o) = v;
    } else {
        __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y), b = __floats2bfloat162_rn(v.z, v.w);
        uint2 u;
        u.x = *reinterpret_cast<uint32_t*>(&a);
        u.y = *reinterpret_cast<uint32_t*>(&b);
        *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(out) + o) = u;
    }
}

// Grid: groups * S blocks. Block (group, s) handles row tiles [group*RT, +RT) (16 rows each) over
// k16-tiles [s*KC, min(KT, (s+1)*KC)). Warp w handles tile w / WK and every WK-th k-tile from
// w % WK, so consecutive warps read consecutive 512 B fragments. Partials are reduced across the
// WK warps of a tile in shared memory; with S > 1 each block stores its partial to ws[s] and the
__device__ __forceinline__ void qp_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
// Every block waits for the previous kernel (if any) before it exits, so that this kernel's completion
// implies its predecessor's, as the PDL chain after it assumes.
__device__ __forceinline__ void qp_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
// Streaming kernel for the BF16 layers. Block (g, s): row tiles [g*RT, +RT) over k16 steps
// [s*KC, +KC); the S split blocks of a row group form one thread block cluster and sum their
// partials through distributed shared memory (no global workspace, fence or counter).
// Warp w owns TPW adjacent row tiles (tg = w / WK) and every WK-th k16 step from ks = w % WK, and
// keeps a rolling ring of U steps of weight fragments in registers. Weights are packed
// [s][g][kt local][tile local][32 lanes][8]. x is streamed in chunks of U*WK k16 steps (MT*8 rows,
// rows >= m zero-filled) through an XS-deep cp.async ring.
template <int MT, int TPW, int U, int XS, bool ROT>
__global__ void __launch_bounds__(512, 1) stream_kernel(
    const uint4* __restrict__ Wp, const __nv_bfloat16* __restrict__ x, float* __restrict__ out,
    int m, int N, int KT, int KC, int S, int RT, float4* __restrict__ zp, int zn4) {
    qp_launch();
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < zn4; i += gridDim.x * blockDim.x) zp[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int W = blockDim.x >> 5;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int WK = W * TPW / RT;
    const int tg = warp / WK, ks = warp - tg * WK;
    const int group = blockIdx.x / S;
    const int s = blockIdx.x - group * S;
    const int kt0 = s * KC;
    const int K = KT * 16;
    const int XC = U * WK;          // k16 steps per x chunk
    const int nchunk = KC / XC;
    const int ldx = XC * 16 + 8;    // smem row stride (bf16), padded by 16 B
    const int ROWS = MT * 8;
    const int xstage = ROWS * ldx;  // bf16 elements per stage
    const uint32_t xs_s0 = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
    // Each row group walks its k chunks starting at a different one, so the groups do not all read
    // the same x lines from L2 at the same time.
    const int rot = ROT ? group % nchunk : 0;
    auto phys = [&](int c) { int p = c + rot; return p >= nchunk ? p - nchunk : p; };

    auto load_x = [&](int c) {
        if (c < nchunk) {
            const int cpr = XC * 2;
            const int total = ROWS * cpr;
            const uint32_t base = xs_s0 + (c % XS) * xstage * 2;
            for (int i = threadIdx.x; i < total; i += blockDim.x) {
                int r = i / cpr, cc = i - r * cpr;
                const __nv_bfloat16* src = x + (size_t)(r < m ? r : 0) * K + (kt0 + phys(c) * XC) * 16 + cc * 8;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                             :: "r"(base + (r * ldx + cc * 8) * 2), "l"(src), "r"(r < m ? 16 : 0));
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    const size_t blk0 = (size_t)s * (N / 16) * KC + (size_t)group * RT * KC;  // fragment index
    const uint4* wp = Wp + (blk0 + (size_t)ks * RT + tg * TPW) * 32 + lane;
    const size_t wstep = (size_t)WK * RT * 32;  // uint4 per step

    for (int c = 0; c < XS - 1; ++c) load_x(c);

    uint4 a[U][TPW];
#pragma unroll
    for (int u = 0; u < U; ++u)
#pragma unroll
        for (int t = 0; t < TPW; ++t) a[u][t] = ldg_stream(wp + (phys(0) * U + u) * wstep + t * 32);

    float acc[TPW][MT][4];
#pragma unroll
    for (int t = 0; t < TPW; ++t)
#pragma unroll
        for (int j = 0; j < MT; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[t][j][i] = 0.f;

    const int lr = lane & 7, lm = lane >> 3;
    const uint32_t xb4 = ((((lm >> 1) * 8 + lr) * ldx + ks * 16 + (lm & 1) * 8) * 2);
    const uint32_t xb2 = ((lr * ldx + ks * 16 + (lm & 1) * 8) * 2);

    for (int c = 0; c < nchunk; ++c) {
        asm volatile("cp.async.wait_group %0;" :: "n"(XS - 2) : "memory");
        __syncthreads();
        load_x(c + XS - 1);
        const uint32_t sbase = xs_s0 + (c % XS) * xstage * 2;
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int koff = u * WK * 32;
            uint32_t b[MT][2];
#pragma unroll
            for (int t = 0; t < MT; t += 2) {
                if (t + 1 < MT) {
                    uint32_t addr = sbase + xb4 + t * 8 * ldx * 2 + koff;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                                 : "=r"(b[t][0]), "=r"(b[t][1]), "=r"(b[t + 1][0]), "=r"(b[t + 1][1]) : "r"(addr));
                } else {
                    uint32_t addr = sbase + xb2 + t * 8 * ldx * 2 + koff;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                                 : "=r"(b[t][0]), "=r"(b[t][1]) : "r"(addr));
                }
            }
#pragma unroll
            for (int t = 0; t < TPW; ++t)
#pragma unroll
                for (int j = 0; j < MT; ++j) mma16816(acc[t][j], a[u][t], b[j][0], b[j][1]);
            if (c + 1 < nchunk) {
                const int nxt = phys(c + 1) * U + u;
#pragma unroll
                for (int t = 0; t < TPW; ++t) a[u][t] = ldg_stream(wp + nxt * wstep + t * 32);
            }
        }
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");

    // Reduce over the WK warps of each tile: red[tile local][ks][tok][20] (16 rows used).
    const int M8 = MT * 8;
    float* red = reinterpret_cast<float*>(smem_raw);
    __syncthreads();
    {
        const int g = lane >> 2, q = lane & 3;
#pragma unroll
        for (int t = 0; t < TPW; ++t) {
            float* rw = red + ((tg * TPW + t) * WK + ks) * M8 * 20;
#pragma unroll
            for (int j = 0; j < MT; ++j) {
                const int tok = j * 8 + 2 * q;
                rw[tok * 20 + g] = acc[t][j][0];
                rw[(tok + 1) * 20 + g] = acc[t][j][1];
                rw[tok * 20 + g + 8] = acc[t][j][2];
                rw[(tok + 1) * 20 + g + 8] = acc[t][j][3];
            }
        }
    }
    __syncthreads();
    const int rows4 = RT * 4;
    const int rbase = group * RT * 16;
    const int nel = m * rows4;
    // The block's partial [tok][RT*16] (fp32) goes after red; each block of the cluster then sums
    // 1/S of the elements over the cluster's shared memory and writes them.
    float* part = red + RT * WK * M8 * 20;
    for (int e = threadIdx.x; e < nel; e += blockDim.x) {
        const int tok = e / rows4, r4 = e - tok * rows4;
        const int tl = r4 >> 2, r = (r4 & 3) * 4;
        const float* p = red + (tl * WK) * M8 * 20 + tok * 20 + r;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int k2 = 0; k2 < WK; ++k2) {
            float4 w = *reinterpret_cast<const float4*>(p + k2 * M8 * 20);
            v.x += w.x; v.y += w.y; v.z += w.z; v.w += w.w;
        }
        if (S == 1) store4<true>(out, (size_t)tok * N + rbase + r4 * 4, v);
        else *reinterpret_cast<float4*>(part + e * 4) = v;
    }
    if (S == 1) { qp_wait(); return; }
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    {
        const int per = (nel + S - 1) / S;
        const int e0 = s * per, e1 = min(nel, e0 + per);
        const uint32_t pl = static_cast<uint32_t>(__cvta_generic_to_shared(part));
        for (int e = e0 + threadIdx.x; e < e1; e += blockDim.x) {
            float4 w[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (j < S) {
                    uint32_t ra;
                    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(pl + e * 16), "r"(j));
                    asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];"
                                 : "=f"(w[j].x), "=f"(w[j].y), "=f"(w[j].z), "=f"(w[j].w) : "r"(ra));
                }
            }
            float4 v = w[0];
#pragma unroll
            for (int j = 1; j < 8; ++j)
                if (j < S) { v.x += w[j].x; v.y += w[j].y; v.z += w[j].z; v.w += w[j].w; }
            const int tok = e / rows4, r4 = e - tok * rows4;
            store4<true>(out, (size_t)tok * N + rbase + r4 * 4, v);
        }
    }
    // No block may exit while the others still read its shared memory.
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    qp_wait();
}

template <int MT, int TPW, int U, int XS, bool ROT>
static void stream_t(const torch::Tensor& Wp, const torch::Tensor& x, torch::Tensor& out, int m, int N, int KT,
                     int KC, int S, int RT, int W, torch::Tensor& z) {
    const int WK = W * TPW / RT;
    const int XC = U * WK;
    const size_t smem = std::max((size_t)XS * MT * 8 * (XC * 16 + 8) * 2,
                                 (size_t)RT * WK * MT * 8 * 20 * 4 + (S > 1 ? (size_t)m * RT * 16 * 4 : 0));
    auto kern = stream_kernel<MT, TPW, U, XS, ROT>;
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 220 * 1024);
        attr_set = true;
    }
    cudaLaunchConfig_t lc = {};
    lc.gridDim = dim3((N / 16 / RT) * S);
    lc.blockDim = dim3(W * 32);
    lc.dynamicSmemBytes = smem;
    lc.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = S;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    lc.attrs = at;
    lc.numAttrs = 1;
    cudaError_t err = cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const uint4*>(Wp.data_ptr()),
                                         reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                                         out.data_ptr<float>(), m, N, KT, KC, S, RT, reinterpret_cast<float4*>(z.data_ptr<float>()), (int)(z.numel() / 4));
    TORCH_CHECK(err == cudaSuccess, "stream launch: ", cudaGetErrorString(err));
}

void qstream(torch::Tensor Wp, torch::Tensor x, torch::Tensor out, int64_t N, int64_t K, int64_t KC, int64_t W,
            int64_t RT, int64_t U, int64_t TPW, int64_t rotate, torch::Tensor z) {
    const int m = x.size(0);
    const int KT = K / 16;
    const int S = KT / KC;
    const int mt = m > 16 ? 4 : (m > 8 ? 2 : 1);
    TORCH_CHECK(out.scalar_type() == torch::kFloat32 && out.stride(0) == N && m <= 32 && S >= 1 && S <= 8 && KT % KC == 0, "stream: unsupported shape");
#define SD(MT_, TPW_, U_, R_)                                                                          \
    if (mt == MT_ && TPW == TPW_ && U == U_ && (rotate != 0) == R_)                                    \
        return stream_t<MT_, TPW_, U_, 3, R_>(Wp, x, out, m, N, KT, KC, S, RT, W, z);
    SD(1, 2, 4, false) SD(2, 2, 4, false)
#undef SD
    TORCH_CHECK(false, "stream: unsupported config");
}

__device__ __forceinline__ uint4 ldg_nc(const void* p) {
    uint4 r;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}

// One-shot latency kernel for small layers (router, unpooler slice). Block b = group * S + s; the S
// k-split blocks of a row group form a cluster (up to 16, non-portable; with 8-warp blocks and three
// blocks per SM all clusters are resident at once, where 1 block/SM leaves a second wave).
// NW warps: warp w = tg * WKs + ks owns row tiles
// [group*RT + tg*TPW, +TPW) and k16 steps [s*KC + ks*KPW, +KPW). Every weight load of the block
// (KPW*TPW*NH per thread, the block's whole slice) is issued at entry. Inside each 32-column k block
// the k order is permuted in prepare() (on W), so a lane's B fragments for two k16 steps are 8
// contiguous x elements: x goes from global straight to registers, one 16 B load per token row.
// Wp: [G][S][WR][WKs][KPW][TPW][NH][32 lanes] uint4.
// The kernel is kept small (compile-time RT and S, no element loops: nel <= NW*32), since every
// replay fetches its code cold.
template <int NW, int MT, int NH, int TPW, int KPW, int RT, int S, bool F32, bool NM>
__global__ void __launch_bounds__(NW * 32, (KPW * TPW * NH > 8 ? 512 : 768) / (NW * 32)) lat_kernel(
    const uint4* __restrict__ Wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ out,
    int m, int N, int K, NumaDup nd, float4* __restrict__ zp, int zn4, int pw, int ldo) {
    qp_launch();
    constexpr int NL = KPW * TPW * NH;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    uint4 a[NL];
    if constexpr (NM) {  // Wp is a NUMA dup buffer: read the copies homed on this SM's L2 partition
        const uint32_t wli = ((uint32_t)blockIdx.x * NW + warp) * (NL * 32) + lane;
        const uint32_t npart = numa_part(nd);
#pragma unroll
        for (int j = 0; j < NL; ++j) a[j] = ldg_stream(Wp + numa_idx(nd, npart, wli + j * 32));
    } else {
        const uint4* wp = Wp + ((size_t)blockIdx.x * NW + warp) * (NL * 32) + lane;
#pragma unroll
        for (int j = 0; j < NL; ++j) a[j] = ldg_stream(wp + j * 32);
    }
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < zn4; i += gridDim.x * blockDim.x) zp[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    // pw: x is the previous kernel's output (PDL secondary): the weights above are in flight meanwhile. The wait's
    // condition is made to depend on them (min(pw, d | 1) == pw for pw in {0, 1}): with a plain `if (pw)`, ptxas
    // sinks the weight loads below the wait, so they would only start once the previous kernel is done.
    if (pw) {
        uint32_t dep = 0;
#pragma unroll
        for (int j = 0; j < NL; ++j) dep ^= a[j].x;
        int pwd;
        asm volatile("min.u32 %0, %1, %2;\n" : "=r"(pwd) : "r"(pw), "r"(dep | 1u));
        if (pwd) qp_wait();
    }
    const int WR = RT / TPW, WKs = NW / WR;
    const int tg = warp / WKs, ks = warp - tg * WKs;
    const int group = blockIdx.x / S, s = blockIdx.x - group * S;
    const int KC = WKs * KPW;
    const int g = lane >> 2, q = lane & 3;
    const __nv_bfloat16* xp = x + (size_t)(s * KC + ks * KPW) * 16 + q * 8;
    uint4 xv[KPW / 2][MT];
#pragma unroll
    for (int p = 0; p < KPW / 2; ++p)
#pragma unroll
        for (int j = 0; j < MT; ++j) {
            const int tok = j * 8 + g;
            xv[p][j] = tok < m ? ldg_nc(xp + (size_t)tok * K + p * 32) : make_uint4(0, 0, 0, 0);
        }
    // Split-K: block o of the cluster owns float4 elements [o*per, +per) of the partial; every block
    // pushes each owner its slice (st.async, counted on the owner's mbarrier). The mbarrier is set up
    // here, while the loads are in flight; the cluster barrier that publishes it is waited on only
    // just before the push.
    __shared__ __align__(8) unsigned long long mbar;
    const uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar));
    const int nel = m * RT * 4;  // float4 elements of the block's partial [tok][RT*16 rows]
    const int per = (nel + S - 1) / S;
    const int own0 = min(nel, s * per), own1 = min(nel, own0 + per);
    if (S > 1) {
        if (threadIdx.x == 0) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(mb) : "memory");
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                         :: "r"(mb), "r"(S * (own1 - own0) * 16) : "memory");
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
        asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    }
    float acc[TPW][MT][4];
#pragma unroll
    for (int t = 0; t < TPW; ++t)
#pragma unroll
        for (int j = 0; j < MT; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[t][j][i] = 0.f;
#pragma unroll
    for (int p = 0; p < KPW / 2; ++p)
#pragma unroll
        for (int e = 0; e < 2; ++e)
#pragma unroll
            for (int t = 0; t < TPW; ++t)
#pragma unroll
                for (int h = 0; h < NH; ++h)
#pragma unroll
                    for (int j = 0; j < MT; ++j)
                        mma16816(acc[t][j], a[((2 * p + e) * TPW + t) * NH + h], e ? xv[p][j].z : xv[p][j].x,
                                 e ? xv[p][j].w : xv[p][j].y);

    // Reduce over the WKs warps of each tile: red[tg][t][ks][tok][20] (16 rows used).
    const int M8 = MT * 8;
    float* red = reinterpret_cast<float*>(smem_raw);
#pragma unroll
    for (int t = 0; t < TPW; ++t) {
        float* rw = red + ((tg * TPW + t) * WKs + ks) * M8 * 20;
#pragma unroll
        for (int j = 0; j < MT; ++j) {
            const int tok = j * 8 + 2 * q;
            rw[tok * 20 + g] = acc[t][j][0];
            rw[(tok + 1) * 20 + g] = acc[t][j][1];
            rw[tok * 20 + g + 8] = acc[t][j][2];
            rw[(tok + 1) * 20 + g + 8] = acc[t][j][3];
        }
    }
    __syncthreads();
    const int rows4 = RT * 4;
    const int rbase = group * RT * 16;
    // recv[S][per] float4 after red.
    float* recv = red + RT * WKs * M8 * 20;
    const uint32_t recv_s = static_cast<uint32_t>(__cvta_generic_to_shared(recv));
    if (S > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    const int e = threadIdx.x;
    if (e < nel) {
        const int tok = e / rows4, r4 = e - tok * rows4;
        const int tl = r4 >> 2, r = (r4 & 3) * 4;
        const float* p = red + (tl * WKs) * M8 * 20 + tok * 20 + r;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int k2 = 0; k2 < WKs; ++k2) {
            float4 w = *reinterpret_cast<const float4*>(p + k2 * M8 * 20);
            v.x += w.x; v.y += w.y; v.z += w.z; v.w += w.w;
        }
        if (S == 1) {
            store4<F32>(out, (size_t)tok * ldo + rbase + r4 * 4, v);
            qp_wait();
            return;
        }
        const int o = e / per, i = e - o * per;
        uint32_t rdst, rmb;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rdst) : "r"(recv_s + (s * per + i) * 16), "r"(o));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rmb) : "r"(mb), "r"(o));
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1,%2,%3,%4}, [%5];"
                     :: "r"(rdst), "r"(__float_as_uint(v.x)), "r"(__float_as_uint(v.y)),
                        "r"(__float_as_uint(v.z)), "r"(__float_as_uint(v.w)), "r"(rmb) : "memory");
    }
    // A block exits once its pushes are issued unless it owns elements: nothing reads its shared memory.
    if (S == 1 || own1 <= own0) { qp_wait(); return; }
    asm volatile("{\n.reg .pred p;\nLAB_WAIT:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n"
                 "@!p bra LAB_WAIT;\n}" :: "r"(mb) : "memory");
    if (own0 + e < own1) {
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int j = 0; j < S; ++j) {
            float4 w = *reinterpret_cast<const float4*>(recv + (j * per + e) * 4);
            v.x += w.x; v.y += w.y; v.z += w.z; v.w += w.w;
        }
        const int tok = (own0 + e) / rows4, r4 = (own0 + e) - tok * rows4;
        store4<F32>(out, (size_t)tok * ldo + rbase + r4 * 4, v);
    }
    qp_wait();
}

template <int NW, int MT, int NH, int TPW, int KPW, int RT, int S, bool F32, bool NM>
static void lat_t(const torch::Tensor& Wp, const torch::Tensor& x, torch::Tensor& out, int m, int N, int K,
                  NumaDup nd, torch::Tensor& z, int pw) {
    const int WKs = NW / (RT / TPW);
    TORCH_CHECK(m * RT * 4 <= NW * 32, "lat: partial larger than the block");
    const size_t smem = (size_t)RT * WKs * MT * 8 * 20 * 4 + (size_t)S * m * RT * 16 * 4;
    auto kern = lat_kernel<NW, MT, NH, TPW, KPW, RT, S, F32, NM>;
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 220 * 1024);
        cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        attr_set = true;
    }
    cudaLaunchConfig_t lc = {};
    lc.gridDim = dim3((N / 16 / RT) * S);
    lc.blockDim = dim3(NW * 32);
    lc.dynamicSmemBytes = smem;
    lc.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute at[2];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = S;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[1].val.programmaticStreamSerializationAllowed = 1;
    lc.attrs = at;
    lc.numAttrs = pw ? 2 : 1;
    cudaError_t err = cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const uint4*>(Wp.data_ptr()),
                                         reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), out.data_ptr(),
                                         m, N, K, nd, reinterpret_cast<float4*>(z.data_ptr<float>()), (int)(z.numel() / 4), pw, (int)out.stride(0));
    TORCH_CHECK(err == cudaSuccess, "lat launch: ", cudaGetErrorString(err));
}

void qlat(torch::Tensor Wp, torch::Tensor x, torch::Tensor out, int64_t N, int64_t K, int64_t NW, int64_t RT,
         int64_t TPW, int64_t KPW, int64_t router, std::vector<int64_t> numa, torch::Tensor z, int64_t pw) {
    const NumaDup nd = numa_args(numa);
    const int m = x.size(0);
    const int WKs = NW / (RT / TPW);
    const int S = K / 16 / (WKs * KPW);
    const int mt = m > 16 ? 4 : (m > 8 ? 2 : 1);
    TORCH_CHECK(m <= 32 && out.scalar_type() == torch::kFloat32 && out.stride(1) == 1, "lat: unsupported shape");
    const bool nm = nd.hmask != 0;
#define LD(NW_, MT_, NH_, TPW_, KPW_, RT_, S_, F_, NM_)                                              \
    if (NW == NW_ && mt == MT_ && (router ? 2 : 1) == NH_ && TPW == TPW_ && KPW == KPW_ && RT == RT_ && \
        S == S_ && nm == NM_)                                                                      \
        return lat_t<NW_, MT_, NH_, TPW_, KPW_, RT_, S_, F_, NM_>(Wp, x, out, m, N, K, nd, z, (int)pw);
    LD(8, 1, 1, 1, 8, 1, 8, true, false) LD(8, 1, 1, 1, 8, 1, 8, true, true)
    LD(8, 1, 1, 1, 8, 1, 1, true, false) LD(8, 1, 2, 1, 8, 1, 8, true, false) LD(8, 1, 1, 2, 8, 2, 1, true, false)
#undef LD
    TORCH_CHECK(false, "lat: unsupported config");
}

// latq (T = 1, full layers): lat_kernel's o shape (no split-K) over kq_kernel's 12-bit lossless code. Every
// 4 A fragments of a lane are 3 uint4: two of low bytes (sign-less exponent bit 0 + mantissa) and one N-plane
// word per fragment, decoded with prmt to BF16 with exponent 112 + code; the mma accumulates in FP32, then the
// epilogue applies each row's FP32 2^(eb-112) scale and the exact FP32 corrections of the out-of-window weights
// (Ent [blocks][cap] int2: col | rowloc << 16, FP32 delta). Wq: [blocks * NW][NL / 4 * 3][32 lanes] uint4.
__device__ __forceinline__ uint4 latq_ldx(const void* p) {
    uint4 r;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory");
    return r;
}
__device__ __forceinline__ uint32_t latq_prmt(uint32_t a, uint32_t b, uint32_t s) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
    return r;
}
__device__ __forceinline__ uint4 latq_dec(uint32_t l0, uint32_t l1, uint32_t nb) {
    const uint32_t ha = (nb & 0x87878787u) | 0x38383838u;
    const uint32_t hb = (__funnelshift_r(nb, nb, 4) & 0x87878787u) | 0x38383838u;
    return make_uint4(latq_prmt(l0, ha, 0x5140), latq_prmt(l0, ha, 0x7362), latq_prmt(l1, hb, 0x5140),
                      latq_prmt(l1, hb, 0x7362));
}

template <int NW, int TPW, int KPW, int RT>
__global__ void __launch_bounds__(NW * 32, 512 / (NW * 32)) latq_kernel(
    const uint4* __restrict__ Wq, const int2* __restrict__ ent, const float* __restrict__ scale,
    const __nv_bfloat16* __restrict__ x, float* __restrict__ out, int cap) {
    qp_launch();
    constexpr int NL = KPW * TPW, NQ = NL / 4 * 3;
    static_assert(NL % 4 == 0, "latq: 4 fragments per code group");
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __shared__ float corr[RT * 16];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    uint4 a[NQ];
    const uint4* wp = Wq + ((size_t)blockIdx.x * NW + warp) * (NQ * 32) + lane;
#pragma unroll
    for (int j = 0; j < NQ; ++j) a[j] = ldg_stream(wp + j * 32);
    const int e = threadIdx.x;
    const int rows4 = RT * 4;
    const int rbase = blockIdx.x * RT * 16;
    float4 sc = make_float4(0.f, 0.f, 0.f, 0.f);
    if (e < rows4) sc = __ldg(reinterpret_cast<const float4*>(scale + rbase) + e);
    int2 en = make_int2(-1, 0);
    if (e < cap) en = __ldg(ent + (size_t)blockIdx.x * cap + e);
    if (e < RT * 16) corr[e] = 0.f;
    // x is the previous kernel's output (PDL secondary): the wait's condition depends on the weights, so ptxas
    // keeps their loads above it (see lat_kernel).
    {
        uint32_t dep = 0;
#pragma unroll
        for (int j = 0; j < NQ; ++j) dep ^= a[j].x;
        int pwd;
        asm volatile("min.u32 %0, %1, %2;\n" : "=r"(pwd) : "r"(1), "r"(dep | 1u));
        if (pwd) qp_wait();
    }
    const int WR = RT / TPW, WKs = NW / WR;
    const int tg = warp / WKs, ks = warp - tg * WKs;
    const int g = lane >> 2, q = lane & 3;
    // x after the wait: coherent loads with a memory clobber (ptxas hoists .nc loads above griddepcontrol.wait).
    const __nv_bfloat16* xp = x + (size_t)(ks * KPW) * 16 + q * 8;
    uint4 xv[KPW / 2];
#pragma unroll
    for (int p = 0; p < KPW / 2; ++p) xv[p] = g == 0 ? latq_ldx(xp + p * 32) : make_uint4(0, 0, 0, 0);
    float xc = 0.f;
    if (en.x >= 0) {
        unsigned short xb;
        asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(xb) : "l"(x + (en.x & 0xFFFF)) : "memory");
        xc = __bfloat162float(__ushort_as_bfloat16(xb));
    }
    float acc[TPW][4];
#pragma unroll
    for (int t = 0; t < TPW; ++t)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[t][i] = 0.f;
#pragma unroll
    for (int p = 0; p < KPW / 2; ++p)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int t = 0; t < TPW; ++t) {
                const int f = (2 * p + h) * TPW + t, gi = f >> 2, r = f & 3;
                const uint4& L = a[gi * 3 + (r >> 1)];
                const uint4& N = a[gi * 3 + 2];
                const uint32_t nb = r == 0 ? N.x : (r == 1 ? N.y : (r == 2 ? N.z : N.w));
                const uint4 af = latq_dec((r & 1) ? L.z : L.x, (r & 1) ? L.w : L.y, nb);
                mma16816(acc[t], af, h ? xv[p].z : xv[p].x, h ? xv[p].w : xv[p].y);
            }
    // Reduce over the WKs warps of each tile: red[tg][t][ks][tok][20] (16 rows used, token 0 only).
    float* red = reinterpret_cast<float*>(smem_raw);
#pragma unroll
    for (int t = 0; t < TPW; ++t) {
        float* rw = red + ((tg * TPW + t) * WKs + ks) * 8 * 20;
        const int tok = 2 * q;
        rw[tok * 20 + g] = acc[t][0];
        rw[(tok + 1) * 20 + g] = acc[t][1];
        rw[tok * 20 + g + 8] = acc[t][2];
        rw[(tok + 1) * 20 + g + 8] = acc[t][3];
    }
    __syncthreads();
    if (en.x >= 0) atomicAdd(&corr[en.x >> 16], __int_as_float(en.y) * xc);
    __syncthreads();
    if (e < rows4) {
        const int tl = e >> 2, r = (e & 3) * 4;
        const float* p = red + (tl * WKs) * 8 * 20 + r;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int k2 = 0; k2 < WKs; ++k2) {
            float4 w = *reinterpret_cast<const float4*>(p + k2 * 8 * 20);
            v.x += w.x; v.y += w.y; v.z += w.z; v.w += w.w;
        }
        const float* c = corr + e * 4;
        v.x = fmaf(v.x, sc.x, c[0]); v.y = fmaf(v.y, sc.y, c[1]);
        v.z = fmaf(v.z, sc.z, c[2]); v.w = fmaf(v.w, sc.w, c[3]);
        reinterpret_cast<float4*>(out + rbase)[e] = v;
    }
}

void qlatq(torch::Tensor Wq, torch::Tensor ent, torch::Tensor scale, torch::Tensor x, torch::Tensor out,
           int64_t NW, int64_t RT, int64_t TPW, int64_t KPW) {
    const int K = x.size(1), N = out.size(1);
    const int WKs = NW / (RT / TPW);
    TORCH_CHECK(x.size(0) == 1 && out.scalar_type() == torch::kFloat32 && K / 16 == WKs * KPW && N % (RT * 16) == 0,
                "latq: unsupported shape");
    const size_t smem = (size_t)RT * WKs * 8 * 20 * 4;
    cudaLaunchConfig_t lc = {};
    lc.gridDim = dim3(N / 16 / RT);
    lc.blockDim = dim3(NW * 32);
    lc.dynamicSmemBytes = smem;
    lc.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    lc.attrs = at;
    lc.numAttrs = 1;
#define LQ(NW_, TPW_, KPW_, RT_)                                                                         \
    if (NW == NW_ && TPW == TPW_ && KPW == KPW_ && RT == RT_) {                                          \
        cudaError_t err = cudaLaunchKernelEx(&lc, latq_kernel<NW_, TPW_, KPW_, RT_>, (const uint4*)Wq.data_ptr(), \
            (const int2*)ent.data_ptr(), (const float*)scale.data_ptr<float>(), (const __nv_bfloat16*)x.data_ptr(), \
            out.data_ptr<float>(), (int)ent.size(1));                                                    \
        TORCH_CHECK(err == cudaSuccess, "latq launch: ", cudaGetErrorString(err));                     \
        return;                                                                                          \
    }
    LQ(8, 2, 8, 2)
#undef LQ
    TORCH_CHECK(false, "latq: unsupported config");
}

__device__ __forceinline__ uint4 cs_ldg(const uint4* p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}

__device__ __forceinline__ void cs_mma(float* c, const uint4& a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

// One bf16x2 from two sign+mantissa bytes (selected from w with the sign replicated into the high
// byte) and two 4-bit exponent codes already at bits 7..10 / 23..26 of nsh: exponent 112 + code.
__device__ __forceinline__ uint32_t cs_dec2(uint32_t w, uint32_t sel, uint32_t nsh) {
    uint32_t h;
    asm("prmt.b32 %0, %1, 0, %2;" : "=r"(h) : "r"(w), "r"(sel));
    return (h & 0x807F807Fu) | (nsh & 0x07800780u) | 0x38003800u;
}

__device__ __forceinline__ uint4 cs_decode(uint32_t wa, uint32_t wb, uint32_t nb) {
    uint4 r;
    r.x = cs_dec2(wa, 0x9180, nb);
    r.y = cs_dec2(wa, 0xB3A2, nb >> 4);
    r.z = cs_dec2(wb, 0x9180, nb << 4);
    r.w = cs_dec2(wb, 0xB3A2, __funnelshift_l(nb, nb, 8));
    return r;
}

__device__ __forceinline__ uint4 cx_ldx(const uint4* p) {
    uint4 r;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}

// Compressed-weight GEMV with x read straight into the mma B fragments (no shared-memory x, no block
// sync in the main loop). Block (g, s) = blockIdx (g * S + s): TPW row tiles of 16 rows, k16 steps
// [s*KB, (s+1)*KB), split over NW warps (KW = KB / NW each, NC = KW / 4 chunks of 4 k16 steps). Each warp
// streams its chunks (TPW x 3 x 16 B per lane, cstream's chunk format) through a D-deep register ring;
// the weights' k order is permuted within each 32-column block (_kperm) so a lane's B fragments for two
// k16 steps are 8 contiguous x values (one 16 B load). Warps are summed in shared memory; S > 1 splits
// are summed over the S blocks of a cluster through distributed shared memory.
// Out-of-window weights: entry slots (up to 64 per block, sorted by row) hold the x column, local row
// and FP32 delta; the entry threads fetch their x values with cp.async after the first chunk (so they
// never stall on the Ent load), turn them into delta * x in shared memory at the end, and the final sum
// adds each row's run of entries (Rinfo, after the entries in Ent: first slot | count << 8). No atomics.
// Wc: [g][s][warp][c][t][3][32] uint4. Ent: [block][64] int2 (col | rowl << 16, delta; x < 0 = none).
template <int MT, int TPW, int D, int NW, int MINB>
__global__ void __launch_bounds__(NW * 32, MINB) cx_kernel(
    const uint4* __restrict__ Wc, const int2* __restrict__ Ent, const float* __restrict__ Scale,
    const __nv_bfloat16* __restrict__ x, float* __restrict__ out, int m, int N, int K, int KB, int S, int ldo,
    int pw) {
    qp_launch();
    constexpr int M8 = MT * 8;
    constexpr int RP = 17;
    constexpr int ROWS = TPW * 16;
    extern __shared__ __align__(16) float red[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = blockIdx.x / S, s = blockIdx.x - g * S;
    const int KW = KB / NW, NC = KW / 4;
    const uint4* wp = Wc + ((size_t)blockIdx.x * NW + warp) * NC * (TPW * 3 * 32) + lane;
    const int n = lane >> 2, q = lane & 3;
    const int kbase = (s * KB + warp * KW) * 16;
    const uint4* xp[MT];
    bool xok[MT];
#pragma unroll
    for (int j = 0; j < MT; ++j) {
        xok[j] = j * 8 + n < m;
        xp[j] = reinterpret_cast<const uint4*>(x + (size_t)(xok[j] ? j * 8 + n : 0) * K + kbase + 8 * q);
    }
    int2 ent = make_int2(-1, 0);
    if (threadIdx.x < 64) ent = Ent[(size_t)blockIdx.x * 64 + threadIdx.x];
    const int rinfo = reinterpret_cast<const int*>(Ent + (size_t)gridDim.x * 64)[
        (size_t)blockIdx.x * ROWS + (threadIdx.x & (ROWS - 1))];

    uint4 a[D][TPW][3];
    uint4 xv[D][MT][2];
    auto load = [&](int d, int c) {
#pragma unroll
        for (int t = 0; t < TPW; ++t)
#pragma unroll
            for (int sl = 0; sl < 3; ++sl) a[d][t][sl] = cs_ldg(wp + (size_t)c * (TPW * 3 * 32) + (t * 3 + sl) * 32);
#pragma unroll
        for (int j = 0; j < MT; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h)
                xv[d][j][h] = xok[j] ? cx_ldx(xp[j] + c * 8 + h * 4) : make_uint4(0, 0, 0, 0);
    };
    // PDL: the first D chunks' weights go out before waiting for the kernel that writes x.
#pragma unroll
    for (int d = 0; d < D; ++d)
        if (d < NC) {
#pragma unroll
            for (int t = 0; t < TPW; ++t)
#pragma unroll
                for (int sl = 0; sl < 3; ++sl) a[d][t][sl] = cs_ldg(wp + (size_t)d * (TPW * 3 * 32) + (t * 3 + sl) * 32);
        }
    if (pw) qp_wait();
#pragma unroll
    for (int d = 0; d < D; ++d)
        if (d < NC) {
#pragma unroll
            for (int j = 0; j < MT; ++j)
#pragma unroll
                for (int h = 0; h < 2; ++h)
                    xv[d][j][h] = xok[j] ? cx_ldx(xp[j] + d * 8 + h * 4) : make_uint4(0, 0, 0, 0);
        }
    float sc[TPW];
#pragma unroll
    for (int t = 0; t < TPW; ++t) sc[t] = Scale[g * TPW + t];
    uint32_t* xe = reinterpret_cast<uint32_t*>(red + NW * TPW * M8 * RP + ROWS * m);
    auto prefetch_xe = [&]() {  // 4 B holding each needed bf16 x value
        if (ent.x >= 0) {
            const int col = ent.x & 0xFFFF;
            const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(xe + threadIdx.x * M8));
            for (int tok = 0; tok < m; ++tok)
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"
                             :: "r"(dst + tok * 4), "l"(x + (size_t)tok * K + (col & ~1)) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    float acc[TPW][MT][4];
#pragma unroll
    for (int t = 0; t < TPW; ++t)
#pragma unroll
        for (int j = 0; j < MT; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[t][j][i] = 0.f;

    for (int c0 = 0; c0 < NC; c0 += D) {
#pragma unroll
        for (int d = 0; d < D; ++d) {
            const int c = c0 + d;
            if (c < NC) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
#pragma unroll
                    for (int t = 0; t < TPW; ++t) {
                        const uint4& s01 = a[d][t][i >> 1];
                        const uint32_t wa = (i & 1) ? s01.z : s01.x;
                        const uint32_t wb = (i & 1) ? s01.w : s01.y;
                        const uint32_t nb = i == 0 ? a[d][t][2].x : i == 1 ? a[d][t][2].y : i == 2 ? a[d][t][2].z : a[d][t][2].w;
                        const uint4 f = cs_decode(wa, wb, nb);
#pragma unroll
                        for (int j = 0; j < MT; ++j) {
                            const uint4& v = xv[d][j][i >> 1];
                            cs_mma(acc[t][j], f, (i & 1) ? v.z : v.x, (i & 1) ? v.w : v.y);
                        }
                    }
                }
                if (c + D < NC) load(d, c + D);
                if (d == 0 && c0 == 0) prefetch_xe();
            }
        }
    }

    {  // acc (rows n / n + 8, tokens 2q, 2q + 1 of tile j) -> red[warp][t][tok][row]
#pragma unroll
        for (int t = 0; t < TPW; ++t) {
            float* rw = red + ((warp * TPW + t) * M8) * RP;
#pragma unroll
            for (int j = 0; j < MT; ++j) {
                const int tok = j * 8 + 2 * q;
                rw[tok * RP + n] = acc[t][j][0] * sc[t];
                rw[(tok + 1) * RP + n] = acc[t][j][1] * sc[t];
                rw[tok * RP + n + 8] = acc[t][j][2] * sc[t];
                rw[(tok + 1) * RP + n + 8] = acc[t][j][3] * sc[t];
            }
        }
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    float* cv = reinterpret_cast<float*>(xe);  // delta * x, in place of the entry's own x values
    if (ent.x >= 0) {
        const int col = ent.x & 0xFFFF;
        const float dl = __int_as_float(ent.y);
        for (int tok = 0; tok < m; ++tok) {
            const uint32_t v = xe[threadIdx.x * M8 + tok];
            cv[threadIdx.x * M8 + tok] = __uint_as_float((col & 1) ? (v & 0xFFFF0000u) : (v << 16)) * dl;
        }
    }
    __syncthreads();
    const int nel = m * ROWS;
    float* part = red + NW * TPW * M8 * RP;
    const int rbase = g * ROWS;
    const int r0 = rinfo & 255, r1 = r0 + (rinfo >> 8);  // this thread's row (NW * 32 % ROWS == 0)
    for (int e = threadIdx.x; e < nel; e += NW * 32) {
        const int tok = e / ROWS, rl = e - tok * ROWS;
        const float* p = red + ((rl >> 4) * M8 + tok) * RP + (rl & 15);
        float v = 0.f;
#pragma unroll
        for (int w = 0; w < NW; ++w) v += p[w * TPW * M8 * RP];
        for (int j = r0; j < r1; ++j) v += cv[j * M8 + tok];
        if (S == 1) out[(size_t)tok * ldo + rbase + rl] = v;
        else part[e] = v;
    }
    if (S == 1) { qp_wait(); return; }
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    {
        const int per = (nel + S - 1) / S;
        const int e0 = s * per, e1 = min(nel, e0 + per);
        const uint32_t pl = static_cast<uint32_t>(__cvta_generic_to_shared(part));
        for (int e = e0 + threadIdx.x; e < e1; e += NW * 32) {
            float v = 0.f;
            for (int j = 0; j < S; ++j) {
                uint32_t ra;
                float w;
                asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(pl + e * 4), "r"(j));
                asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(w) : "r"(ra));
                v += w;
            }
            const int tok = e / ROWS, rl = e - tok * ROWS;
            out[(size_t)tok * ldo + rbase + rl] = v;
        }
    }
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    qp_wait();
}

template <int MT, int TPW, int D, int NW, int MINB>
static void cx_t(const torch::Tensor& Wc, const torch::Tensor& Ent, const torch::Tensor& Scale,
                 const torch::Tensor& x, torch::Tensor& out, int m, int N, int K, int KB, int S, int pw) {
    const size_t smem = ((size_t)NW * TPW * MT * 8 * 17 + TPW * 16 * m + 64 * MT * 8) * 4;
    auto kern = cx_kernel<MT, TPW, D, NW, MINB>;
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 100 * 1024);
        attr_set = true;
    }
    cudaLaunchConfig_t lc = {};
    lc.gridDim = dim3((N / 16 / TPW) * S);
    lc.blockDim = dim3(NW * 32);
    lc.dynamicSmemBytes = smem;
    lc.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute at[2];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = S;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[1].val.programmaticStreamSerializationAllowed = 1;
    lc.attrs = at;
    lc.numAttrs = pw ? 2 : 1;
    cudaError_t err = cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const uint4*>(Wc.data_ptr()),
                                         reinterpret_cast<const int2*>(Ent.data_ptr()), Scale.data_ptr<float>(),
                                         reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                                         out.data_ptr<float>(), m, N, K, KB, S, (int)out.stride(0), pw);
    TORCH_CHECK(err == cudaSuccess, "cx launch: ", cudaGetErrorString(err));
}

void qcx(torch::Tensor Wc, torch::Tensor Ent, torch::Tensor Scale, torch::Tensor x, torch::Tensor out, int64_t N,
         int64_t K, int64_t KB, int64_t TPW, int64_t D, int64_t NW, int64_t MINB, int64_t pw) {
    const int m = x.size(0);
    const int S = (K / 16) / KB;
    const int mt = m > 8 ? 2 : 1;
    TORCH_CHECK(out.scalar_type() == torch::kFloat32 && out.stride(1) == 1 && m <= 16 && S >= 1 && S <= 8 && (K / 16) % KB == 0 && KB % (NW * 4) == 0, "cx: unsupported shape");
#define CXD(MT_, TPW_, D_, NW_, MB_)                                                                   \
    if (mt == MT_ && TPW == TPW_ && D == D_ && NW == NW_ && MINB == MB_)                               \
        return cx_t<MT_, TPW_, D_, NW_, MB_>(Wc, Ent, Scale, x, out, m, N, K, KB, S, (int)pw);
    CXD(1, 1, 2, 16, 2)
#undef CXD
    TORCH_CHECK(false, "cx: unsupported config");
}

// SM `ref` runs numa_lat: per 4 KB chunk, a chain of 4 dependent L2-missing loads at line `line0`, mean
// cycles per load. numa_smmap: every block times nper chunks from list a and from list b (distinct per block).
// zero: 0 at run time, so the loads form a dependent chain whatever the buffer holds.
__global__ void numa_lat(const unsigned* __restrict__ buf, long nch, int line0, int ref, unsigned zero, int* lat) {
    extern __shared__ unsigned dyn[];
    uint32_t sm;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    if (threadIdx.x || sm != (uint32_t)ref) return;
    unsigned idx = 0;
    for (long c = 0; c < nch; c++) {
        const unsigned* base = buf + c * 1024 + line0 * 32;
        const long long t0 = clock64();
#pragma unroll
        for (int j = 0; j < 4; j++) {
            unsigned v;
            asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(base + j * 32 + idx) : "memory");
            idx += v & zero;
        }
        dyn[0] = idx;
        const long long t1 = clock64();
        lat[c] = (int)((t1 - t0) / 4);
    }
}
__global__ void numa_smmap(const unsigned* __restrict__ buf, const int* la, const int* lb, int nper, int line0,
                           unsigned zero, int* out) {
    extern __shared__ unsigned dyn[];
    if (threadIdx.x) return;
    int* o = out + blockIdx.x * (1 + 2 * nper);
    uint32_t sm;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    o[0] = sm;
    unsigned idx = 0;
    for (int which = 0; which < 2; which++) {
        const int* l = which ? lb : la;
        for (int i = 0; i < nper; i++) {
            const unsigned* base = buf + (long)l[blockIdx.x * nper + i] * 1024 + line0 * 32;
            const long long t0 = clock64();
#pragma unroll
            for (int j = 0; j < 4; j++) {
                unsigned v;
                asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(base + j * 32 + idx) : "memory");
                idx += v & zero;
            }
            dyn[0] = idx;
            const long long t1 = clock64();
            o[1 + which * nper + i] = (int)((t1 - t0) / 4);
        }
    }
}
void numa_probe(torch::Tensor buf, int64_t mode, int64_t a0, int64_t a1, torch::Tensor la, torch::Tensor lb,
                torch::Tensor out) {
    int nsm = 0;
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, buf.device().index());
    const int smem = 160 * 1024;
    auto st = at::cuda::getCurrentCUDAStream();
    if (mode == 0) {  // a0 line0, a1 ref SM
        cudaFuncSetAttribute(numa_lat, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        numa_lat<<<nsm, 32, smem, st>>>((const unsigned*)buf.data_ptr(), buf.numel() / 4096, (int)a0, (int)a1, 0u,
                                        out.data_ptr<int>());
    } else {  // a0 line0, a1 nper
        cudaFuncSetAttribute(numa_smmap, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        numa_smmap<<<nsm, 32, smem, st>>>((const unsigned*)buf.data_ptr(), la.data_ptr<int>(), lb.data_ptr<int>(),
                                          (int)a1, (int)a0, 0u, out.data_ptr<int>());
    }
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "numa probe launch");
}

__device__ __forceinline__ uint4 kq_ld(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ uint32_t kq_prmt(uint32_t a, uint32_t b, uint32_t s) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
    return r;
}
__device__ __forceinline__ float kq_dot8(uint32_t l0, uint32_t l1, uint32_t nb, const float* xf, float s) {
    const uint32_t ha = (nb & 0x87878787u) | 0x38383838u;
    const uint32_t hb = (__funnelshift_r(nb, nb, 4) & 0x87878787u) | 0x38383838u;
    const uint32_t p0 = kq_prmt(l0, ha, 0x5140), p1 = kq_prmt(l0, ha, 0x7362);
    const uint32_t p2 = kq_prmt(l1, hb, 0x5140), p3 = kq_prmt(l1, hb, 0x7362);
    s = fmaf(__uint_as_float(p0 << 16), xf[0], s); s = fmaf(__uint_as_float(p0 & 0xFFFF0000u), xf[1], s);
    s = fmaf(__uint_as_float(p1 << 16), xf[2], s); s = fmaf(__uint_as_float(p1 & 0xFFFF0000u), xf[3], s);
    s = fmaf(__uint_as_float(p2 << 16), xf[4], s); s = fmaf(__uint_as_float(p2 & 0xFFFF0000u), xf[5], s);
    s = fmaf(__uint_as_float(p3 << 16), xf[6], s); s = fmaf(__uint_as_float(p3 & 0xFFFF0000u), xf[7], s);
    return s;
}

// Block b owns rows [b NR, +NR) over all of K (UPR units of 32 per row). Thread t takes units t + T j
// (j < J = NR UPR / T). Ent [blocks][CAP] int2 (col | rowloc << 16, FP32 delta), col < 0 empty.
template <int T, int NR, int UPR, int CAP>
__global__ void __launch_bounds__(T) kq_kernel(const uint4* __restrict__ W, const int2* __restrict__ ent,
                                               const float* __restrict__ scale, const __nv_bfloat16* __restrict__ x,
                                               float* __restrict__ out, float4* __restrict__ zp, int zn4, int pw) {
    qp_launch();
    constexpr int J = NR * UPR / T, XU = UPR >= T ? UPR / T : 1, NACC = UPR >= T ? NR : J, NWP = T / 32;
    static_assert(J >= 1 && (UPR % T == 0 || T % UPR == 0) && UPR % 32 == 0, "kq shape");
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const uint4* wb = W + (size_t)blockIdx.x * J * 3 * T + t;
    uint4 a[J][3];
#pragma unroll
    for (int j = 0; j < J; ++j)
#pragma unroll
        for (int p = 0; p < 3; ++p) a[j][p] = kq_ld(wb + (j * 3 + p) * T);
    int2 e = make_int2(-1, 0);
    if (t < CAP) e = __ldg(ent + (size_t)blockIdx.x * CAP + t);
    const float scl = t < NR ? __ldg(scale + (size_t)blockIdx.x * NR + t) : 0.f;
    for (int i = blockIdx.x * T + t; i < zn4; i += gridDim.x * T) zp[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    // pw: x is the previous kernel's output (PDL secondary): the weights above are in flight meanwhile.
    if (pw) qp_wait();
    const int ku0 = UPR >= T ? t : t % UPR;
    uint4 xr[XU][4];
#pragma unroll
    for (int u = 0; u < XU; ++u)
#pragma unroll
        for (int q = 0; q < 4; ++q) xr[u][q] = __ldg(reinterpret_cast<const uint4*>(x + (ku0 + u * T) * 32) + q);
    // Everything the epilogue reads is fetched here, while the weights stream: a load after the barrier
    // would put a cold DRAM round trip after the last weight byte.
    const float xc = e.x >= 0 ? __bfloat162float(x[e.x & 0xFFFF]) : 0.f;
    __shared__ float corr[NR];
    __shared__ float red[NWP][NACC];
    if (t < NR) corr[t] = 0.f;
    float acc[NACC];
#pragma unroll
    for (int i = 0; i < NACC; ++i) acc[i] = 0.f;
#pragma unroll
    for (int u = 0; u < XU; ++u) {
        float xf[32];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint32_t w4[4] = {xr[u][q].x, xr[u][q].y, xr[u][q].z, xr[u][q].w};
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                xf[q * 8 + h * 2] = __uint_as_float(w4[h] << 16);
                xf[q * 8 + h * 2 + 1] = __uint_as_float(w4[h] & 0xFFFF0000u);
            }
        }
#pragma unroll
        for (int jj = 0; jj < J / XU; ++jj) {
            const int j = UPR >= T ? jj * XU + u : jj;  // unit j: k unit ku0 + u T when UPR >= T
            const int ai = UPR >= T ? jj : jj;
            const uint4 l0 = a[j][0], l1 = a[j][1], nb = a[j][2];
            float s = acc[ai];
            s = kq_dot8(l0.x, l0.y, nb.x, xf + 0, s);
            s = kq_dot8(l0.z, l0.w, nb.y, xf + 8, s);
            s = kq_dot8(l1.x, l1.y, nb.z, xf + 16, s);
            s = kq_dot8(l1.z, l1.w, nb.w, xf + 24, s);
            acc[ai] = s;
        }
    }
#pragma unroll
    for (int i = 0; i < NACC; ++i)
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], o);
    if (lane == 0) {
#pragma unroll
        for (int i = 0; i < NACC; ++i) red[warp][i] = acc[i];
    }
    __syncthreads();
    if (e.x >= 0) {
        const int rl = e.x >> 16;
        atomicAdd(&corr[rl], __int_as_float(e.y) * xc);
    }
    __syncthreads();
    if (t < NR) {
        float s = 0.f;
        if constexpr (UPR >= T) {
#pragma unroll
            for (int w = 0; w < NWP; ++w) s += red[w][t];
        } else {
            constexpr int G = T / UPR, WPG = UPR / 32;
            const int g = t % G, ai = t / G;
#pragma unroll
            for (int w = 0; w < WPG; ++w) s += red[g * WPG + w][ai];
        }
        const int row = blockIdx.x * NR + t;
        out[row] = s * scl + corr[t];
    }
}

void qkq(torch::Tensor W, torch::Tensor ent, torch::Tensor scale, torch::Tensor x, torch::Tensor out, int64_t T,
         int64_t NR, torch::Tensor z, int64_t pw) {
    const int K = x.size(1), N = out.size(1), UPR = K / 32;
    TORCH_CHECK(x.size(0) == 1 && out.scalar_type() == torch::kFloat32, "kq: m = 1, FP32 out");
    cudaLaunchConfig_t lc = {};
    lc.gridDim = dim3(N / NR);
    lc.blockDim = dim3(T);
    lc.dynamicSmemBytes = 0;
    lc.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    lc.attrs = at;
    lc.numAttrs = pw ? 1 : 0;
#define KQD(T_, NR_, UPR_)                                                                              \
    if (T == T_ && NR == NR_ && UPR == UPR_) {                                                          \
        cudaError_t err = cudaLaunchKernelEx(&lc, kq_kernel<T_, NR_, UPR_, 32>, (const uint4*)W.data_ptr(), \
            (const int2*)ent.data_ptr(), (const float*)scale.data_ptr<float>(), (const __nv_bfloat16*)x.data_ptr(), \
            out.data_ptr<float>(), reinterpret_cast<float4*>(z.data_ptr<float>()), (int)(z.numel() / 4), (int)pw); \
        TORCH_CHECK(err == cudaSuccess, "kq launch: ", cudaGetErrorString(err));                       \
        return;                                                                                         \
    }
    KQD(128, 2, 256) KQD(64, 8, 32) KQD(256, 4, 256) KQD(512, 4, 256)
#undef KQD
    TORCH_CHECK(false, "kq: unsupported config");
}

"""


# qkv_gate at T <= 8 on the bf16-proj part's one-shot (lat, T <= 4, over NUMA-local weight copies) and streaming
# (stream, T 5-8) split-K kernels, FP32 out. They run first in the graph and also zero the other GEMVs'
# accumulators, so the layer needs no zero kernel there.
QP_CPP = ("void qstream(torch::Tensor Wp, torch::Tensor x, torch::Tensor out, int64_t N, int64_t K, int64_t KC, "
          "int64_t W, int64_t RT, int64_t U, int64_t TPW, int64_t rotate, torch::Tensor z);\n"
          "void qlat(torch::Tensor Wp, torch::Tensor x, torch::Tensor out, int64_t N, int64_t K, int64_t NW, int64_t RT, "
          "int64_t TPW, int64_t KPW, int64_t router, std::vector<int64_t> numa, torch::Tensor z, int64_t pw);\n"
          "void qcx(torch::Tensor Wc, torch::Tensor Ent, torch::Tensor Scale, torch::Tensor x, torch::Tensor out, "
          "int64_t N, int64_t K, int64_t KB, int64_t TPW, int64_t D, int64_t NW, int64_t MINB, int64_t pw);\n"
          "void numa_probe(torch::Tensor buf, int64_t mode, int64_t a0, int64_t a1, torch::Tensor la, torch::Tensor lb, "
          "torch::Tensor out);\n"
          "void qkq(torch::Tensor W, torch::Tensor ent, torch::Tensor scale, torch::Tensor x, torch::Tensor out, "
          "int64_t T, int64_t NR, torch::Tensor z, int64_t pw);\n"
          "void qlatq(torch::Tensor Wq, torch::Tensor ent, torch::Tensor scale, torch::Tensor x, torch::Tensor out, "
          "int64_t NW, int64_t RT, int64_t TPW, int64_t KPW);\n")
QP_MAX_TOKENS = 8
QP_LAT_MAX_TOKENS = 8
QP_LAT_CFG = (8, 1, 1, 8)            # NW, RT, TPW, KPW
QP_O_CFG = (8, 2, 2, 8)              # o at T <= 8: one wave (256 blocks of two row tiles, 2 per SM)
QP_STREAM_CFG = (64, 8, 8, 4, 2, 0)  # KC, W, RT, U, TPW, rotate
_QP = None


def _qp():
    global _QP
    if _QP is None:
        with _build_lock("qp"):
            if _QP is None:
                _QP = load_inline(name="muse_layer_qp_v3kqo", cpp_sources=QP_CPP, cuda_sources=QP_SRC,
                                  functions=["qstream", "qlat", "qcx", "numa_probe", "qkq", "qlatq"],
                                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    return _QP


def _qp_frag(w):
    """[N, K] bf16 -> [T][KT][32 lanes][8] in mma.m16n8k16 A-fragment order."""
    n, k = w.shape
    v = w.reshape(n // 16, 2, 8, k // 16, 2, 4, 2)  # T, h, g, KT, q, tq, e
    return v.permute(0, 3, 2, 5, 4, 1, 6).contiguous().reshape(n // 16, k // 16, 32, 8)


def _qp_kperm(k):
    """Column order within each 32-wide k block such that a lane's B fragments for two k16 steps are
    8 contiguous x elements (logical k -> physical column)."""
    perm = []
    for lk in range(32):
        st, l = divmod(lk, 16)
        hi, l = divmod(l, 8)
        q, e = divmod(l, 2)
        perm.append(8 * q + 4 * st + 2 * hi + e)
    return (torch.arange(k // 32)[:, None] * 32 + torch.tensor(perm)[None]).flatten()


def _qp_pack_lat(w, nw, rt, tpw, kpw):
    """[N, K] bf16 -> [G][S][WR][WKs][KPW][TPW][1][32][8] (k permuted by _qp_kperm)."""
    n, k = w.shape
    idx = _qp_kperm(k).to(w.device)
    f = _qp_frag(w[:, idx].contiguous()).unsqueeze(2)  # [T][KT][1][32][8]
    wr = rt // tpw
    wks = nw // wr
    s = (k // 16) // (wks * kpw)
    f = f.reshape(n // 16 // rt, wr, tpw, s, wks, kpw, 1, 32, 8)
    return f.permute(0, 3, 1, 4, 5, 2, 6, 7, 8).contiguous()


def _qp_arrange_stream(frag, rt, kc):
    """[T][KT][32][8] fragments -> the streaming kernel's order [s][group][kt local][tile local][32][8]."""
    t, kt = frag.shape[:2]
    v = frag.reshape(t // rt, rt, kt // kc, kc, 32, 8)  # group, tile local, s, kt local
    return v.permute(2, 0, 3, 1, 4, 5).contiguous()


QP_PAGE = 2 << 20


def _qp_i64(v):
    return v - (1 << 64) if v >= 1 << 63 else v


def _qp_parity(x):
    r = torch.zeros_like(x)
    while bool((x != 0).any()):
        r ^= x & 1
        x = x >> 1
    return r


def _qp_numa_dup(ext, wc):
    """wc -> (NUMA dup buffer, numa params). H200's two L2 partitions each home every other 4 KB chunk of
    physical memory; the buffer holds each 4 KB chunk of wc twice, in both chunks of an aligned 8 KB pair (one on
    each partition), 2 MB aligned, and each SM reads the copy homed on its own partition. Which chunk is homed
    where, and which SM is on which partition, is measured here by load latency (prepare time only). Both copies
    are identical, so a wrong guess costs only speed; if any measurement is unclear, the plain buffer is returned
    with hmask 0."""
    plain = (wc, [0] * 6)
    dev = wc.device
    wb = wc.contiguous().view(torch.uint8).flatten()
    nch = -(-wb.numel() // 4096)
    phys = -(-2 * nch // 512) * 512  # whole 2 MB pages
    if phys > 64 * 512:  # one pg bit per 2 MB page
        return plain
    alloc = torch.zeros(phys * 4096 + QP_PAGE, dtype=torch.uint8, device=dev)
    off = (-alloc.data_ptr()) % QP_PAGE
    dup = alloc[off:off + phys * 4096]
    lp = torch.zeros(nch * 4096, dtype=torch.uint8, device=dev)
    lp[:wb.numel()] = wb
    dup[:2 * nch * 4096].view(nch, 2, 4096).copy_(lp.view(nch, 1, 4096).expand(nch, 2, 4096))
    del lp
    flush = torch.ones(128 * 1024 * 1024, dtype=torch.float32, device=dev)  # 512 MB, read to empty L2
    none = torch.zeros(1, dtype=torch.int32, device=dev)
    lat = torch.zeros(phys, dtype=torch.int32, device=dev)
    acc = torch.zeros(phys, dtype=torch.float64)
    for line0 in (0, 8, 16, 24):
        flush.sum()
        ext.numa_probe(dup, 0, line0, 0, none, none, lat)
        acc += lat.cpu().double()
    pr = acc.view(-1, 2)
    raw = torch.stack([pr[:, 0] < pr[:, 1], pr[:, 1] <= pr[:, 0]], 1).flatten()  # homed on SM 0's partition
    ci = torch.arange(phys)
    mask = 1
    for b in range(1, 9):
        f = (raw != raw[ci ^ (1 << b)]).float().mean().item()
        if 0.02 < f < 0.98:
            return plain
        if f >= 0.98:
            mask |= 1 << b
    low = _qp_parity(ci & mask).bool()
    pg = ((raw ^ low).view(-1, 512).float().mean(1) > 0.5)
    model = low ^ pg.repeat_interleave(512)
    if (model == raw).float().mean().item() < 0.995:
        return plain
    nsm = torch.cuda.get_device_properties(dev).multi_processor_count
    if nsm > 192:
        return plain
    la, lb = torch.nonzero(model).flatten().int(), torch.nonzero(~model).flatten().int()
    nper = 16
    if min(len(la), len(lb)) < nsm * nper:
        return plain
    maps = []
    for line0 in (4, 12):
        pa = la[torch.randperm(len(la))][:nsm * nper].contiguous().to(dev)
        pb = lb[torch.randperm(len(lb))][:nsm * nper].contiguous().to(dev)
        out = torch.zeros(nsm * (1 + 2 * nper), dtype=torch.int32, device=dev)
        flush.sum()
        ext.numa_probe(dup, 1, line0, nper, pa, pb, out)
        o = out.cpu().view(nsm, 1 + 2 * nper)
        ma = o[:, 1:1 + nper].double().median(1).values
        mb = o[:, 1 + nper:].double().median(1).values
        if len(set(o[:, 0].tolist())) != nsm or bool(((ma - mb).abs() < 60).any()):
            return plain
        p = torch.zeros(nsm, dtype=torch.int64)
        p[o[:, 0].long()] = (ma > mb).long()
        maps.append(p)
    if not bool((maps[0] == maps[1]).all()) or int(maps[0][0]) != 0 or min(int(maps[0].sum()), int((1 - maps[0]).sum())) < 16:
        return plain
    sm = maps[0]
    pm = [0, 0, 0]
    for s in range(len(sm)):
        if int(sm[s]):
            pm[s // 64] |= 1 << (s % 64)
    pgv = sum(1 << i for i in range(len(pg)) if bool(pg[i]))
    del flush
    return dup, [dup.data_ptr() >> 12, _qp_i64(pgv), _qp_i64(pm[0]), _qp_i64(pm[1]), _qp_i64(pm[2]), mask]


def _qp_bank(w):
    ext = _qp()
    kc, _, rt, _, _, _ = QP_STREAM_CFG
    return {"lat": _qp_numa_dup(ext, _qp_pack_lat(w, *QP_LAT_CFG)),
            "stream": _qp_arrange_stream(_qp_frag(w), rt, kc)}


def _qp_nibword(c):
    """c: [..., 8] int64 exponent codes of one fragment's 8 elements -> [...] int32 word."""
    w = ((c[..., 0] << 7) | (c[..., 1] << 23) | (c[..., 2] << 11) | (c[..., 3] << 27) | (c[..., 4] << 3)
         | (c[..., 5] << 19) | (c[..., 6] >> 1) | ((c[..., 6] & 1) << 31) | (c[..., 7] << 15))
    return (w - ((w >> 31) << 32)).to(torch.int32)  # to signed 32-bit


def _qp_decword(w, n):
    """Inverse of the kernel decode for checking: w [..., 2] int32 sm words, n [...] int32 nib word -> [..., 8] int16."""
    w = w.long() & 0xFFFFFFFF
    nb = n.long() & 0xFFFFFFFF
    sm = torch.stack([(w[..., i // 4] >> (8 * (i % 4))) & 0xFF for i in range(8)], -1)
    def rot8(v):
        return ((v << 8) | (v >> 24)) & 0xFFFFFFFF
    shs = [nb, nb >> 4, (nb << 4) & 0xFFFFFFFF, rot8(nb)]
    codes = []
    for r in range(4):
        codes.append((shs[r] >> 7) & 0xF)
        codes.append((shs[r] >> 23) & 0xF)
    code = torch.stack(codes, -1)
    v = ((sm & 0x80) << 8) | ((0x70 | code) << 7) | (sm & 0x7F)
    return v




def _qp_i16(v):
    """int tensor holding 0..65535 -> int16 with the same bits."""
    return (v - ((v >> 15) << 16)).to(torch.int16)


def _qp_pack_x(w, tpw, kb, nw, perm=True):
    """[N, K] bf16 -> cx_kernel's (Wc uint8 [G][S][NW][NC][tpw][3][32][16], Ent int32 (entries [G*S][64][2] then
    Rinfo [G*S][tpw*16]), Scale f32 [T]), or None if the weights don't fit the format. Same 12-bit format as
    pack_c, over the k order of _kperm. Checks that decoding plus corrections gives W back bit for bit."""
    n, k = w.shape
    T, KT = n // 16, k // 16
    S, G = KT // kb, T // tpw
    NC = kb // nw // 4
    assert KT % kb == 0 and kb % (4 * nw) == 0 and T % tpw == 0 and k <= 65536 and tpw * 16 <= 256
    dev = w.device
    idx = (_qp_kperm(k) if perm else torch.arange(k)).to(dev)
    wv = w[:, idx].contiguous()  # column v of wv is column idx[v] of w
    bits = wv.view(torch.int16).int() & 0xFFFF
    e = (bits >> 7) & 0xFF
    et = e.view(T, 16 * k)
    emax = et.max(-1).values
    eb, best = None, None
    for d in range(15, 19):  # per tile: the 16-exponent window with the fewest misses
        c = (emax - d).clamp(1, 239)
        cnt = ((et < c[:, None]) | (et > c[:, None] + 15)).sum(-1)
        if eb is None:
            eb, best = c, cnt
        else:
            eb = torch.where(cnt < best, c, eb)
            best = torch.minimum(cnt, best)
    ebr = eb.repeat_interleave(16)[:, None]
    bad = (e < ebr) | (e > ebr + 15)
    code = (e - ebr).clamp(0, 15)
    sm = ((bits >> 8) & 0x80) | (bits & 0x7F)
    dec_bits = (bits & 0x8000) | ((ebr + code) << 7) | (bits & 0x7F)
    dec = _qp_i16(dec_bits).view(torch.bfloat16)
    r, cv = bad.nonzero(as_tuple=True)
    delta = wv[r, cv].double() - dec[r, cv].double()
    d32 = delta.float()
    if not (bool((d32.double() == delta).all()) and bool(torch.isfinite(d32).all())):
        return None
    g = (r // 16) // tpw
    sk = (cv // 16) // kb
    blk = g * S + sk
    rowl = r - g * tpw * 16
    order = torch.argsort(blk * 65536 + rowl, stable=True)  # by block, then row (the kernel sums row runs)
    ent = torch.stack([(idx[cv] | (rowl << 16)).int(), d32.view(torch.int32)], -1)[order]
    nblk = G * S
    cnt = torch.bincount(blk, minlength=nblk)
    if r.numel() and int(cnt.max()) > 64:
        return None
    eoff = torch.zeros(nblk + 1, dtype=torch.int64, device=dev)
    eoff[1:] = torch.cumsum(cnt, 0)
    bs = blk[order]
    pos = torch.arange(bs.numel(), device=dev) - eoff[bs]
    Ent = torch.zeros(nblk * 64, 2, dtype=torch.int32, device=dev)
    Ent[:, 0] = -1
    rows = tpw * 16
    rfirst = torch.full((nblk * rows,), 1 << 30, dtype=torch.int64, device=dev)
    rcnt = torch.zeros(nblk * rows, dtype=torch.int64, device=dev)
    if r.numel():
        Ent[bs * 64 + pos] = ent
        key = bs * rows + rowl[order]
        rfirst.scatter_reduce_(0, key, pos, reduce="amin")
        rcnt = torch.bincount(key, minlength=nblk * rows)
    rinfo = torch.where(rcnt > 0, rfirst | (rcnt << 8), torch.zeros_like(rcnt)).to(torch.int32)
    Ent = torch.cat([Ent.flatten(), rinfo]).contiguous()

    def chunked(t):  # [N, K] -> [G][S][NW][NC][tpw][4][32][8]
        return _qp_frag(t).reshape(G, tpw, S, nw, NC, 4, 32, 8).permute(0, 2, 3, 4, 1, 5, 6, 7)
    smc = chunked(sm).to(torch.uint8)
    nib = _qp_nibword(chunked(code).long())  # [..., 4, 32]
    slot0 = torch.cat([smc[..., 0, :, :], smc[..., 1, :, :]], -1)
    slot1 = torch.cat([smc[..., 2, :, :], smc[..., 3, :, :]], -1)
    slot2 = nib.transpose(-1, -2).contiguous().view(torch.uint8)  # [..., 32, 16]
    Wc = torch.stack([slot0, slot1, slot2], -3).contiguous()  # [G][S][NW][NC][tpw][3][32][16]
    Scale = torch.pow(2.0, (eb - 112).double()).float().contiguous()
    # decode(encode(W)) + corrections == W, bit for bit
    words = Wc.view(torch.int32)  # [..., 3, 32, 4]
    smw = torch.stack([words[..., 0, :, 0:2], words[..., 0, :, 2:4], words[..., 1, :, 0:2], words[..., 1, :, 2:4]], -3)
    nbw = words[..., 2, :, :].transpose(-1, -2)  # [..., 4, 32]
    kd = _qp_decword(smw, nbw)  # [..., 4, 32, 8]: W * 2^(112 - eb)
    ebt = eb.view(G, tpw)[:, None, None, None, :, None, None, None]
    kd = (kd & 0x807F) | ((((kd >> 7) & 0xFF) - 112 + ebt) << 7)
    if not bool((kd == chunked(dec_bits)).all()):
        return None
    if not bool(((dec_bits == bits) | bad).all()):
        return None
    if not bool((dec[r, cv].double() + d32.double() == wv[r, cv].double()).all()):
        return None
    return Wc, Ent, Scale


# Up to 8 tokens the pooler + router run as two PDL kernels writing the FP32 pr buffer [T][pooler | hi | lo]:
# the router's hi + lo pair on the one-shot kernel (sums into the hi columns; the lo columns stay zero) and
# the pooler on cx_kernel over its losslessly 12-bit-packed weights (falls back to the dense GEMV if the
# weights don't fit the format).
QP_CX_CFG = (512, 1, 2, 16, 2)  # KB, TPW, D, NW, MINB


def _qp_pr_bank(pooler, hi, lo):
    kb, tpw, _, nw, _ = QP_CX_CFG
    px = _qp_pack_x(pooler, tpw, kb, nw)
    if px is None:
        return None
    nw_, rt, tpw_, kpw = QP_LAT_CFG
    idx = _qp_kperm(hi.shape[1]).to(hi.device)
    f = torch.stack([_qp_frag(w[:, idx].contiguous()) for w in (hi, lo)], dim=2)  # [T][KT][2][32][8]
    wr = rt // tpw_
    wks = nw_ // wr
    s = (hi.shape[1] // 16) // (wks * kpw)
    f = f.reshape(hi.shape[0] // 16 // rt, wr, tpw_, s, wks, kpw, 2, 32, 8)
    router = f.permute(0, 3, 1, 4, 5, 2, 6, 7, 8).contiguous()
    return {"cx": px, "router": router, "fkr": _fkr_pack(hi, lo)}


# T in FKR_TOKENS: the router rides in the fk pooler's ring (fkr: fk_kernel RT), no forked branch; sliding decode
# keeps the forked 12-bit router (kq), which overlaps the pooler better there.
FKR_TOKENS = (1, 1)


def _fkr_pack(hi, lo, s_k=512, nw=8):
    """router hi, lo [256, K] bf16 -> fkr's uint8 [G = 128][S][4096]: block g's rows 2g, 2g + 1 as m16 A rows
    (hi r0, lo r0, hi r1, lo r1), per stage s / warp w / lane (row * 4 + q) the 16 bf16 of its 4 k16 steps
    (k = s * 512 + w * 64 + i * 16 + half * 8 + q * 2 + e, stored in (i, half, e) order)."""
    n, k = hi.shape
    if n % 2 or k % s_k:
        return None
    g = n // 2
    rb = torch.stack([hi[0::2], lo[0::2], hi[1::2], lo[1::2]], dim=1)  # [G][4][K]
    rb = rb.reshape(g, 4, k // s_k, nw, 4, 2, 4, 2).permute(0, 2, 3, 1, 6, 4, 5, 7).contiguous()
    return rb.view(torch.uint8).view(g, k // s_k, -1)


def _qp_pr(state, x, pr, sliding=False):
    """pr [T, 4608] FP32 (zeroed): pooler columns and router hi + lo (into the hi columns)."""
    t, k = x.shape
    bank = state["qp_pr"]
    fc = _fk_cfg(t, state["fk"]).get("p")
    if (FKR_TOKENS[0] <= t <= FKR_TOKENS[1] and t != 1 and fc is not None and tuple(fc[:3]) == (2, 8, 4)
            and bank.get("fkr") is not None):
        _fk().fkr(*state["fk"][("p", fc[0], fc[1])], x, pr[:, :4096], bank["fkr"], pr[:, 4096:4352], *fc)
        return
    # The router on a forked graph branch beside the pooler (which stays a PDL secondary of the boundary), so
    # neither waits for the other; the join is before the routing.
    cur, side = torch.cuda.current_stream(), _side_stream()
    side.wait_stream(cur)
    kr = state.get("kq_router") if t == 1 else None
    with torch.cuda.stream(side):
        if kr is not None:
            _qp().qkq(kr[0], kr[1], kr[2], x, pr[:, 4096:4608], kr[3], kr[4], pr[:0, 0], 0)
        else:
            _qp().qlat(bank["router"], x, pr[:, 4096:4352], 256, k, *QP_LAT_CFG, 1, [0] * 6, pr[:0, 0], 0)
    fc = _fk_cfg(t, state["fk"]).get("p")
    if fc is not None and t == 1 and tuple(fc[:2]) == FK1_D1S_P[:2]:
        _fk().fk1(*state["fk"][("p", fc[0], fc[1])], x, pr[:, :4096], *(FK1_D1S_P if sliding else FK1_D1F_P), pr[:0, 0])
    elif fc is not None:
        _fk_run(state, "p", x, pr[:, :4096], fc)
    else:
        wc, ent, scale = bank["cx"]
        _qp().qcx(wc, ent, scale, x, pr[:, :4096], 4096, k, *QP_CX_CFG, 1)
    cur.wait_stream(side)


# m = 1: qkv_gate and o on the bf16-proj part's kq_kernel (31a1daecb408) over its 12-bit lossless format (pack_kq:
# one 16-exponent window per row, exact FP32 corrections for out-of-window weights), FP32 out: (threads, rows per block).
KQ_CFG = {"qkv": (128, 2)}
# m = 1: the router's hi | lo rows on kq_kernel (into pr's hi and lo columns; the routing sums them)
KQ_ROUTER_CFG = (512, 4)


def _kq_i16(v):
    """int tensor holding 0..65535 -> int16 with the same bits."""
    return (v - ((v >> 15) << 16)).to(torch.int16)


def pack_kq(w, T, NR, cap=32):
    """[N, K] bf16 -> (Wq uint8 [N/NR][J][3][T][16], Ent int32 [N/NR][cap][2], Scale f32 [N]) or None.
    Checks decode(encode(W)) + corrections == W bit for bit."""
    n, k = w.shape
    upr = k // 32
    if k % 32 or n % NR or not (upr % T == 0 or T % upr == 0) or upr % 32:
        return None
    J = NR * upr // T
    dev = w.device
    bits = w.contiguous().view(torch.int16).int() & 0xFFFF
    e = (bits >> 7) & 0xFF
    emax = e.max(-1).values
    eb, best = None, None
    for d in range(13, 20):  # per row: the 16-exponent window [eb, eb + 15] with the fewest misses
        c = (emax - d).clamp(1, 239)
        cnt = ((e < c[:, None]) | (e > c[:, None] + 15)).sum(-1)
        if eb is None:
            eb, best = c, cnt
        else:
            eb = torch.where(cnt < best, c, eb)
            best = torch.minimum(cnt, best)
    bad = (e < eb[:, None]) | (e > eb[:, None] + 15)
    code = (e - eb[:, None]).clamp(0, 15)
    s = (bits >> 15) & 1
    m7 = bits & 0x7F
    lb = ((code & 1) << 7) | m7  # [N, K]
    hb = (s << 7) | 0x38 | (code >> 1)  # [N, K]
    dec_bits = (bits & 0x8000) | ((eb[:, None] + code) << 7) | m7
    dec = _kq_i16(dec_bits).view(torch.bfloat16)
    r, cc = bad.nonzero(as_tuple=True)
    delta = w[r, cc].double() - dec[r, cc].double()
    d32 = delta.float()
    if not (bool((d32.double() == delta).all()) and bool(torch.isfinite(d32).all())):
        return None
    # N plane: per 8 weights (local 0..7) a word; byte b bits 7,2,1,0 = hb(b) bits 7,2,1,0;
    # byte b bits 6,5,4 = hb(4+b) bits 2,1,0; byte (b+1)%4 bit 3 = hb(4+b) bit 7.
    h8 = hb.view(n, k // 8, 8).long()
    nw = torch.zeros(n, k // 8, dtype=torch.long, device=dev)
    for b in range(4):
        ha, hbb = h8[..., b], h8[..., 4 + b]
        byte = (ha & 0x87) | ((hbb & 0x7) << 4)
        nw |= byte << (8 * b)
        nw |= ((hbb >> 7) & 1) << (8 * ((b + 1) % 4) + 3)
    nwi = (nw - ((nw >> 31) << 32)).to(torch.int32)  # [N, K/8]
    lplane = lb.to(torch.uint8).view(n, upr, 32)  # unit: 32 bytes -> 2 uint4
    nplane = nwi.view(n, upr, 4).contiguous().view(torch.uint8).view(n, upr, 16)
    units = torch.cat([lplane, nplane], -1).view(n, upr, 3, 16)  # [N][UPR][3][16]
    # block b, thread t, unit j: flat unit id within block = t + T j -> row = id // upr, ku = id % upr
    nb_ = n // NR
    blk_units = units.view(nb_, NR * upr, 3, 16)
    Wq = blk_units.view(nb_, J, T, 3, 16).permute(0, 1, 3, 2, 4).contiguous()
    # decode check (torch emulation of the kernel)
    words = nwi.long() & 0xFFFFFFFF
    rot = ((words >> 4) | (words << 28)) & 0xFFFFFFFF
    HA = (words & 0x87878787) | 0x38383838
    HB = (rot & 0x87878787) | 0x38383838
    hdec = torch.stack([(HA >> (8 * b)) & 0xFF for b in range(4)] + [(HB >> (8 * b)) & 0xFF for b in range(4)], -1)
    kd = (hdec.view(n, k) << 8) | lb.long()
    kd = (kd & 0x807F) | ((((kd >> 7) & 0xFF) - 112 + eb[:, None].long()) << 7)
    if not bool((kd == dec_bits.long()).all()):
        return None
    if not bool(((dec_bits == bits) | bad).all()):
        return None
    blk = r // NR
    rl = r % NR
    cnt = torch.bincount(blk, minlength=nb_)
    if r.numel() and int(cnt.max()) > cap:
        return None
    order = torch.argsort(blk, stable=True)
    eoff = torch.zeros(nb_ + 1, dtype=torch.int64, device=dev)
    eoff[1:] = torch.cumsum(cnt, 0)
    bs = blk[order]
    pos = torch.arange(bs.numel(), device=dev) - eoff[bs]
    Ent = torch.zeros(nb_ * cap, 2, dtype=torch.int32, device=dev)
    Ent[:, 0] = -1
    if r.numel():
        Ent[bs * cap + pos] = torch.stack([(cc | (rl << 16)).int(), d32.view(torch.int32)], -1)[order]
    Scale = torch.pow(2.0, (eb - 112).double()).float().contiguous()
    return Wq, Ent, Scale, int(r.numel()), int(cnt.max()) if r.numel() else 0


def _kq_bank(weights):
    bank = {}
    for name, src in (("qkv", "qkv_gate"), ("o", "o")):
        if name not in KQ_CFG:
            continue
        t, nr = KQ_CFG[name]
        pk = pack_kq(weights[src].contiguous(), t, nr)
        if pk is not None:
            bank[name] = (pk[0], pk[1], pk[2], t, nr)
    return bank


def _kq_router(hi, lo):
    """m = 1: the router's BF16 hi and lo rows [512, K] on kq_kernel's 12-bit lossless format, or None."""
    t, nr = KQ_ROUTER_CFG
    pk = pack_kq(torch.cat((hi, lo)).contiguous(), t, nr)
    return None if pk is None else (pk[0], pk[1], pk[2], t, nr)


# m = 1, full layers: o on latq_kernel (lat o's QP_O_CFG launch over kq's 12-bit lossless code)
LATQ_O = True


def pack_latq(w, nw, rt, tpw, kpw):
    """[N, K] bf16 -> (Wq uint8 [N/16/rt * nw][NL/4 * 3][32][16], Ent int32 [N/16/rt][cap][2], Scale f32 [N]) or
    None: _qp_pack_lat's fragment order, every 4 fragments of a lane in kq's 12-bit code (pack_kq). Checks that
    decode(encode(W)) * scale + corrections == W bit for bit."""
    n, k = w.shape
    nl = kpw * tpw
    if n % (16 * rt) or nl % 4 or k % 32:
        return None
    dev = w.device
    bits = w.contiguous().view(torch.int16).int() & 0xFFFF
    e = (bits >> 7) & 0xFF
    emax = e.max(-1).values
    eb, best = None, None
    for d in range(13, 20):  # per row: the 16-exponent window [eb, eb + 15] with the fewest misses
        c = (emax - d).clamp(1, 239)
        cnt = ((e < c[:, None]) | (e > c[:, None] + 15)).sum(-1)
        if eb is None:
            eb, best = c, cnt
        else:
            eb = torch.where(cnt < best, c, eb)
            best = torch.minimum(cnt, best)
    bad = (e < eb[:, None]) | (e > eb[:, None] + 15)
    code = (e - eb[:, None]).clamp(0, 15)
    m7 = bits & 0x7F
    dec_bits = (bits & 0x8000) | ((eb[:, None] + code) << 7) | m7
    if not bool(((dec_bits == bits) | bad).all()):
        return None
    dec = _kq_i16(dec_bits).view(torch.bfloat16)
    r, cc = bad.nonzero(as_tuple=True)
    delta = w[r, cc].double() - dec[r, cc].double()
    d32 = delta.float()
    if not (bool((d32.double() == delta).all()) and bool(torch.isfinite(d32).all())):
        return None
    # scaled code: BF16 with exponent 112 + code (decoded value = dec * 2^(112 - eb), exact)
    sbits = (bits & 0x8000) | ((112 + code) << 7) | m7
    f = _qp_pack_lat(_kq_i16(sbits).view(torch.bfloat16), nw, rt, tpw, kpw)
    v = f.view(torch.int16).int().reshape(-1, nl // 4, 4, 32, 8) & 0xFFFF  # [BW][grp][frag][lane][8]
    lb = (v & 0xFF).to(torch.uint8)
    hb = (v >> 8).long()
    nw_ = torch.zeros(hb.shape[:-1], dtype=torch.long, device=dev)
    for b in range(4):
        ha, hbb = hb[..., b], hb[..., 4 + b]
        nw_ |= ((ha & 0x87) | ((hbb & 0x7) << 4)) << (8 * b)
        nw_ |= ((hbb >> 7) & 1) << (8 * ((b + 1) % 4) + 3)
    nwi = (nw_ - ((nw_ >> 31) << 32)).to(torch.int32)  # [BW][grp][frag][lane]
    p0 = torch.cat([lb[:, :, 0], lb[:, :, 1]], -1)  # [BW][grp][lane][16]
    p1 = torch.cat([lb[:, :, 2], lb[:, :, 3]], -1)
    pn = nwi.permute(0, 1, 3, 2).contiguous().view(torch.uint8)  # [BW][grp][lane][16]
    Wq = torch.stack([p0, p1, pn], 2).contiguous()  # [BW][grp][3][lane][16]
    # decode check (torch emulation of latq_dec)
    words = nw_ & 0xFFFFFFFF
    rot = ((words >> 4) | (words << 28)) & 0xFFFFFFFF
    HA = (words & 0x87878787) | 0x38383838
    HB = (rot & 0x87878787) | 0x38383838
    hdec = torch.stack([(HA >> (8 * b)) & 0xFF for b in range(4)] + [(HB >> (8 * b)) & 0xFF for b in range(4)], -1)
    if not bool((((hdec << 8) | lb.long()) == v.long()).all()):
        return None
    nb_ = n // (16 * rt)
    blk = r // (16 * rt)
    rl = r % (16 * rt)
    cnt = torch.bincount(blk, minlength=nb_)
    mx = int(cnt.max()) if r.numel() else 0
    cap = max(8, (mx + 7) // 8 * 8)
    if cap > nw * 32:
        return None
    order = torch.argsort(blk, stable=True)
    eoff = torch.zeros(nb_ + 1, dtype=torch.int64, device=dev)
    eoff[1:] = torch.cumsum(cnt, 0)
    bs = blk[order]
    pos = torch.arange(bs.numel(), device=dev) - eoff[bs]
    Ent = torch.zeros(nb_ * cap, 2, dtype=torch.int32, device=dev)
    Ent[:, 0] = -1
    if r.numel():
        Ent[bs * cap + pos] = torch.stack([(cc | (rl << 16)).int(), d32.view(torch.int32)], -1)[order]
    Scale = torch.pow(2.0, (eb - 112).double()).float().contiguous()
    return Wq, Ent.view(nb_, cap, 2), Scale


def _qp_o(state, x, out, sliding=True):
    """out [T, 8192] FP32 = x @ o.T for T <= 8: the one-shot kernel without split-K, as a PDL secondary that
    has its whole weight share in flight before it waits for x."""
    t, k = x.shape
    kq = state["kq"].get("o") if t == 1 else None
    if kq is not None:
        _qp().qkq(kq[0], kq[1], kq[2], x, out, kq[3], kq[4], out[:0], 1)
        return
    lq = state["latq_o"] if t == 1 and not sliding else None
    if lq is not None:
        _qp().qlatq(lq[0], lq[1], lq[2], x, out, *QP_O_CFG)
        return
    _qp().qlat(state["qp_o"], x, out, out.shape[1], k, *QP_O_CFG, 0, [0] * 6, out[:0], 1)


def _qp_qkv(state, x, out, zbuf):
    """out [T, N] FP32 = x @ qkv_gate.T for T <= 8; zbuf (FP32, numel a multiple of 4) is zeroed meanwhile."""
    t, k = x.shape
    n = out.shape[1]
    bank = state["qp"]
    kq = state["kq"].get("qkv") if t == 1 else None
    if kq is not None:
        _qp().qkq(kq[0], kq[1], kq[2], x, out, kq[3], kq[4], zbuf, 0)
        return
    if t <= QP_LAT_MAX_TOKENS:
        wp, numa = bank["lat"]
        _qp().qlat(wp, x, out, n, k, *QP_LAT_CFG, 0, numa, zbuf, 0)
    else:
        _qp().qstream(bank["stream"], x, out, n, k, *QP_STREAM_CFG, zbuf)


# From this many tokens the experts run on moe_best's tiled RS-wgmma kernels (items of MB_TT tokens, 3 stages).
MB_WG_MIN_TOKENS = 128
MB_TT = 48


# From MK_MAX_TOKENS + 1 to SK_MAX_TOKENS tokens the experts run on moe_best's stream-K warp GEMMs.
SK_MAX_TOKENS = 32
SK_RT = 4  # row tiles per stream-K unit, must match gemm_sk


def _experts_sk(x, tw, ids, local_start, state):
    """moe_best's stream-K experts: routing (and the B-layout copy of x, zeroed partial sums), w13 + SwiGLU, w2,
    the post-expert norm + weighted sum. x is the pre-expert activation in natural K order."""
    bank, mk = state["mk"], _mk()
    m, dev = x.shape[0], x.device
    r = m * TOP_K
    nt = 1
    tt = 8 * nt
    max_items = min(r, min(r, LOCAL_EXPERTS) + (r + tt - 1) // tt)
    items = torch.empty((max_items, 4), dtype=torch.int32, device=dev)
    nitems = torch.empty((1,), dtype=torch.int32, device=dev)
    perm = torch.empty((r,), dtype=torch.int32, device=dev)
    xf = torch.empty_like(x)
    h = torch.empty((r, 2 * D_EXPERT), dtype=torch.float32, device=dev)
    y = torch.empty((r, D_EXPERT), dtype=torch.float32, device=dev)
    cnt = torch.empty((max_items * (bank["tiles13"] // SK_RT),), dtype=torch.int32, device=dev)
    mk.route_sk(ids, x, items, nitems, perm, xf, h, y, cnt, tt, local_start)
    inter = torch.empty((r, D_EXPERT), dtype=torch.bfloat16, device=dev)
    mk.gemm_sk(1, nt, bank["w13"], bank["s13"], bank["gs13"], items, nitems, perm, xf, h, inter, cnt,
               bank["tiles13"], bank["sms"])
    mk.gemm_sk(2, nt, bank["w2"], bank["s2"], bank["gs2"], items, nitems, perm, inter, y, inter, cnt,
               bank["tiles2"], bank["sms"])
    out = torch.empty((m, D_EXPERT), dtype=torch.bfloat16, device=dev)
    mk.mb_norm_sum(y, state["post_expert_gain"], tw, ids, out, POST_NORM_EPS, local_start)
    return out


def _experts_mb_wg(xp, tw, ids, local_start, state):
    """moe_best's tiled experts: route lists, w13 + SwiGLU, w2, the post-expert norm + weighted sum. xp is the
    K-permuted pre-expert activation."""
    bank, mk = state["mk"], _mk()
    m, dev = xp.shape[0], xp.device
    r = m * TOP_K
    tt = MB_TT
    max_items = min(r, min(r, LOCAL_EXPERTS) + (r + tt - 1) // tt)
    items = torch.empty((max_items, 4), dtype=torch.int32, device=dev)
    perm = torch.empty((r,), dtype=torch.int32, device=dev)
    mk.mb_route(ids, local_start, items, perm, tt)
    inter = torch.empty((r, D_EXPERT), dtype=torch.bfloat16, device=dev)
    mk.gemm_wg(1, tt, 3, bank["w13"], bank["s13"], bank["gs13"], items, perm, xp, inter, bank["tiles13"])
    y = torch.empty((r, D_EXPERT), dtype=torch.float32, device=dev)
    mk.gemm_wg(2, tt, 3, bank["w2"], bank["s2"], bank["gs2"], items, perm, inter, y, bank["tiles2"])
    out = torch.empty((m, D_EXPERT), dtype=torch.bfloat16, device=dev)
    mk.mb_norm_sum(y, state["post_expert_gain"], tw, ids, out, POST_NORM_EPS, local_start)
    return out


# moe_best (muse_moe_w4a16, its newer version) as its own extension. Changed from moe_best: the local expert range
# is read from the device (local_start). Its tiled kernels use [expert][group of 8 tiles][k chunk][tile] layouts.
MB2_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define KD 4096
#define NMMA @@NMMA@@
#define WAIT0 @@WAIT0@@
#define MINB @@MINB@@
// T 9..32 (!G2, TT <= 24): the cp.async ring fills a fixed 74.75 KB budget (still 3 CTAs/SM), up to 8 stages
#define DP_BUD 74752
#define DP_CAP 8
#define WIDE @@WIDE@@
#define WIDE_MINB @@WIDE_MINB@@
#define FINE @@FINE@@
#ifndef WG_S5
#define WG_S5 1
#endif
#define G2MINB @@G2MINB@@
#ifndef WGCOAL
#define WGCOAL 1
#endif

// Programmatic dependent launch: every kernel after the routing is launched with programmatic stream
// serialization. A kernel calls griddep_wait() before it reads its predecessor's output, and calls
// griddep_launch() only after its own wait, so a kernel's grand-predecessor is always complete when it starts.
__device__ __forceinline__ void griddep_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }

// Per-item ready counters between gemm1 and gemm2 (release after a CTA's stores, acquire before reading them).
__device__ __forceinline__ void flag_signal(int* f) {
  __syncthreads();
  if (threadIdx.x == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" :: "l"(f) : "memory");
}
__device__ __forceinline__ void flag_wait(const int* f, int need) {
  if (threadIdx.x == 0) {
    int v;
    while (true) {
      asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(f) : "memory");
      if (v >= need) break;
      __nanosleep(100);
    }
  }
  __syncthreads();
}

template <typename... KArgs, typename... Args>
static void launch_pdl(void (*kern)(KArgs...), dim3 grid, dim3 block, size_t smem, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, kern, static_cast<KArgs>(args)...);
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src));
}
// Shared loads at a uniform stage base plus a loop-invariant per-thread offset and an immediate, so ptxas emits
// LDS [R+UR+imm] with no per-k-step address math (moe 054cc4).
template <int IMM> __device__ __forceinline__ uint4 lds128(uint32_t base, uint32_t off) {
  uint4 v;
  asm volatile("{\n.reg .u32 a;\nadd.u32 a, %4, %5;\nld.shared.v4.u32 {%0,%1,%2,%3}, [a+%6];\n}\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(base), "r"(off), "n"(IMM));
  return v;
}
// j is a compile-time constant after unrolling, so only one branch survives.
__device__ __forceinline__ uint4 lds128q(uint32_t base, uint32_t off, int j) {
  return j == 0 ? lds128<0>(base, off) : j == 1 ? lds128<512>(base, off) : j == 2 ? lds128<1024>(base, off) : lds128<1536>(base, off);
}
__device__ __forceinline__ uint32_t lds32(uint32_t base, uint32_t off) {
  uint32_t v;
  asm volatile("{\n.reg .u32 a;\nadd.u32 a, %1, %2;\nld.shared.u32 %0, [a];\n}\n" : "=r"(v) : "r"(base), "r"(off));
  return v;
}
__device__ __forceinline__ uint32_t lds8(uint32_t base, uint32_t off) {
  uint32_t v;
  asm volatile("{\n.reg .u32 a;\nadd.u32 a, %1, %2;\nld.shared.u8 %0, [a];\n}\n" : "=r"(v) : "r"(base), "r"(off));
  return v;
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t bmul(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(0u), "r"(sel));
  return d;
}
// p = [b0, 0, b1, 0]: two E5M3 scale bytes -> bf16x2 of (e4m3 value * 2^17).
// (b << 4) is the bf16 of value * 2^-110, always normal with exponent field <= 31, so adding 127 to the
// exponent field (one IMAD, no carry between halves) multiplies by 2^127 exactly. A zero scale would turn
// into 1.0, so prepare() zeroes the codes of every zero-scale block (their weights are 0 either way).
__device__ __forceinline__ uint32_t scale_pair(uint32_t p) { return p * 16u + 0x3F803F80u; }
// 8 E2M1 codes -> A fragment (bf16 = e2m1 * 2^-126, then * scale), result = e2m1 * scale * 2^-109
// (bf16 normal for every nonzero code and scale; the 2^109 is folded into the global scales).
// Bit layout (prepare's _pack_codes): register i takes the bf16 positions (magnitude 6-8 / 22-24, sign 15 / 31)
// of q rotated left by 0, 10 and 13 for i < 3 (one rotate and one mask each). Register 3 is
// ((q & 0x001B001B) * (4 + 128 + 4096)) & K: the multiply adds three shifted copies of the 8 masked bits (by 2, 7
// and 12) whose bits never overlap, so it carries nothing (moe part 2ba87cb9f81f). 7 ALU + 1 IMAD per 8 codes.
__device__ __forceinline__ uint32_t rotl(uint32_t q, int n) { return __funnelshift_l(q, q, n); }
__device__ __forceinline__ void dequant(uint32_t q, uint32_t sg, uint32_t sh, uint32_t* a) {
  const uint32_t K = 0x81C081C0u;
  a[0] = bmul(q & K, sg);
  a[1] = bmul(rotl(q, 10) & K, sh);
  a[2] = bmul(rotl(q, 13) & K, sg);
  a[3] = bmul(((q & 0x001B001Bu) * 0x1084u) & K, sh);
}
// Multipliers held in registers whose values ptxas cannot prove (MulK), so scale_pair's multiply-add and register
// 3's multiply stay single IMADs on the FMA pipe instead of SHF/LEA chains. Same bits.
struct MulK {
  uint32_t m16, m3;
  // x is any kernel argument that is non-negative at runtime, so (x >> 31) == 0 but is unknown to the compiler.
  __device__ __forceinline__ explicit MulK(int x) : m16(16u + ((uint32_t)x >> 31)), m3(0x1084u + ((uint32_t)x >> 31)) {}
};
__device__ __forceinline__ uint32_t scale_pair(uint32_t p, const MulK& mk) { return p * mk.m16 + 0x3F803F80u; }
// wg 5-bit scale code (_pack_scales_wg5, moe 422c28b78eac): a k-step's 4 scale pairs per thread are offsets from
// per-row bases, in a word w ((kgl, mt) = (0,0) bits 0-4 / 16-20, (0,1) bits 5-9 / 21-25, (1,0) bits 10-14 / 26-30;
// (1,1)'s low bits at 15 / 31) and a byte h ((1,1)'s high 4 bits, one nibble per row; moe 583cb8f5dd52). bc[mt] = (base(row g) << 4 | base(row g + 8) << 20) + 0x3F803F80 folds the
// bases into the addend, so each pair is still two integer ops and equals scale_pair of the bytes.
__device__ __forceinline__ uint32_t wg_sp5(uint32_t w, uint32_t h, uint2 bc, int kgl, int mt, const MulK& mk) {
  if (kgl == 0 && mt == 0) return (w & 0x001F001Fu) * mk.m16 + bc.x;
  if (kgl == 0) return ((w & 0x03E003E0u) >> 1) + bc.y;
  if (mt == 0) return ((w & 0x7C007C00u) >> 6) + bc.x;
  // (1,1): byte h = (rh0 >> 1) | (rh1 >> 1) << 4 (the a << 17, c << 9 terms are masked off), low bits in w bits 15 / 31.
  return (((h * 0x00020020u) & 0x01E001E0u) | ((w >> 11) & 0x00100010u)) + bc.y;
}
__device__ __forceinline__ void dequant(uint32_t q, uint32_t sg, uint32_t sh, uint32_t* a, const MulK& mk) {
  const uint32_t K = 0x81C081C0u;
  a[0] = bmul(q & K, sg);
  a[1] = bmul(rotl(q, 10) & K, sh);
  a[2] = bmul(rotl(q, 13) & K, sg);
  a[3] = bmul(((q & 0x001B001Bu) * mk.m3) & K, sh);
}
// a * (low half of s, low half of s) and a * (high, high): ptxas folds the half selection into HMUL2's operand
// swizzle (.H0_H0 / .H1_H1), so one scale_pair serves both rows (g, g + 8) of a row tile (moe part 71d26a139060).
__device__ __forceinline__ uint32_t bmul_lo(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("{\n.reg .b16 l, h;\n.reg .b32 t;\nmov.b32 {l, h}, %2;\nmov.b32 t, {l, l};\nmul.rn.bf16x2 %0, %1, t;\n}\n"
      : "=r"(d) : "r"(a), "r"(s));
  return d;
}
__device__ __forceinline__ uint32_t bmul_hi(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("{\n.reg .b16 l, h;\n.reg .b32 t;\nmov.b32 {l, h}, %2;\nmov.b32 t, {h, h};\nmul.rn.bf16x2 %0, %1, t;\n}\n"
      : "=r"(d) : "r"(a), "r"(s));
  return d;
}
// dequant with row g's scale in the low half of s and row g + 8's in the high half.
__device__ __forceinline__ void dequant_gh(uint32_t q, uint32_t s, uint32_t* a, const MulK& mk) {
  const uint32_t K = 0x81C081C0u;
  a[0] = bmul_lo(q & K, s);
  a[1] = bmul_hi(rotl(q, 10) & K, s);
  a[2] = bmul_lo(rotl(q, 13) & K, s);
  a[3] = bmul_hi(((q & 0x001B001Bu) * mk.m3) & K, s);
}
__device__ __forceinline__ int kpos(int k) { return (k & ~31) | ((k & 15) << 1) | ((k >> 4) & 1); }
// The wg / mk kernels' K order (moe part c777c03eeb24, prepare's _korig_wg): in each 64-wide chunk, position
// 16 j + 8 kh + 2 t + kl holds feature 16 t + 4 j + 2 kh + kl, so the 16 K positions an A-fragment lane t holds per
// row are one NVFP4 block (t) and each lane applies one scale per row and k-chunk. kpos_wg: feature -> position.
__device__ __forceinline__ int kpos_wg(int k) {
  return (k & ~63) | (((k >> 2) & 3) << 4) | (((k >> 1) & 1) << 3) | (((k >> 4) & 3) << 1) | (k & 1);
}

// Block 0: routing. Blocks 1..M: K-permuted copy of x.
__global__ void route_kernel(const int* __restrict__ ids, int R, const int* __restrict__ lstart_ptr, int tt, int max_items,
                             int4* __restrict__ items, int* __restrict__ perm,
                             const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ xp, int late) {
  // late (forked router): the EARLY gemm1 reads the route lists before its griddepcontrol.wait, but an entry
  // trigger here let it read stale lists (cudaErrorInvalidAddressSpace), so trigger once they are written and fenced
  if (!late) griddep_launch();  // gemm1 waits for our completion itself
  griddep_wait();    // programmatic launch: ids and x come from the pre-expert norm
  const int lstart = *lstart_ptr;
  if (blockIdx.x > 0) {
    const int m = blockIdx.x - 1;
    __shared__ __align__(16) __nv_bfloat16 src[KD];
    for (int i = threadIdx.x; i < KD / 8; i += blockDim.x)
      reinterpret_cast<uint4*>(src)[i] = reinterpret_cast<const uint4*>(x + (size_t)m * KD)[i];
    __syncthreads();
    uint32_t* dst = reinterpret_cast<uint32_t*>(xp + (size_t)m * KD);
    // kpos_wg order: position pair w (8 j + 4 kh + t in its chunk) holds feature pair 8 t + 2 j + kh.
    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(src);
    // evict_last: gemm1's CTAs re-read these rows at every k-step while the weight stream passes through L2.
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
    // Position pairs 4 q .. 4 q + 3 (r & 3 = 0..3) take source pairs b, b + 8, b + 16, b + 24: one v4 store each.
    for (int q = threadIdx.x; q < KD / 8; q += blockDim.x) {
      const int w = 4 * q, r = w & 31;
      const uint32_t* sb = s32 + ((w & ~31) | ((r >> 3) << 1) | ((r >> 2) & 1));
      asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1, %2, %3, %4}, %5;\n"
                   :: "l"(dst + w), "r"(sb[0]), "r"(sb[8]), "r"(sb[16]), "r"(sb[24]), "l"(pol)
                   : "memory");
    }
    return;
  }
  __shared__ int cnt[32], start[32], fill[32];
  const int tid = threadIdx.x;
  if (tid < 32) { cnt[tid] = 0; fill[tid] = 0; }
  __syncthreads();
  for (int r = tid; r < R; r += blockDim.x) {
    const unsigned e = (unsigned)(ids[r] - lstart);
    if (e < 32u) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  __shared__ int total;
  if (tid < 32) {
    // Lane e = expert e. Tokens stay in expert order; the items go out busiest expert first (largest work
    // first, so the last wave holds the cheap items), each expert's items adjacent so they share its weights in L2.
    const int e = tid, c = cnt[e], ni = (c + tt - 1) / tt;
    int s = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, s, o);
      if (e >= o) s += v;
    }
    s -= c;
    start[e] = s;
    int off = 0, tot = 0;
    for (int j = 0; j < 32; ++j) {
      const int cj = __shfl_sync(0xffffffffu, c, j), nj = __shfl_sync(0xffffffffu, ni, j);
      if (cj > c || (cj == c && j < e)) off += nj;
      tot += nj;
    }
    if (tt > 48) {
      // Wide items (moe 70409e7b1dc6): the expert's tokens split evenly over its ni items (each <= tt).
      for (int j = 0; j < ni; ++j) {
        const int a0 = j * c / ni, a1 = (j + 1) * c / ni;
        items[off++] = make_int4(e, s + a0, a1 - a0, 0);
      }
    } else {
      for (int p = 0; p < c; p += tt) items[off++] = make_int4(e, s + p, min(tt, c - p), 0);
    }
    if (e == 0) total = tot;
  }
  __syncthreads();
  for (int it = total + tid; it < max_items; it += blockDim.x) items[it] = make_int4(0, 0, 0, 0);
  for (int r = tid; r < R; r += blockDim.x) perm[R + r] = 0;  // route counters (gemm2 -> norm)
  for (int r = tid; r < R; r += blockDim.x) {
    const unsigned e = (unsigned)(ids[r] - lstart);
    if (e < 32u) perm[start[e] + atomicAdd(&fill[e], 1)] = r;
  }
  if (late) {
    __threadfence();
    __syncthreads();
    griddep_launch();
  }
}

// zroute (T 25..32, fkz): one block after fk_kernel<RZ> on the main stream. It waits on fkz's router-done count
// (flags[129], 128 per call, an earlier kernel of this stream), routes each token as moe_prep1 does (warp t = token
// t: sigmoid(logit * mult), the biased SELQ top-8, renormalized weights), then builds the route lists as
// route_kernel's block 0. Its last act is griddepcontrol.wait, so its completion implies fkz's (gemm1 reads xn, ns).
__global__ void __launch_bounds__(1024, 1) zroute_kernel(const float* __restrict__ rl, const float* __restrict__ bias, float mult,
    int* __restrict__ ids_out, float* __restrict__ tw, int T, const int* __restrict__ lstart_ptr, int tt, int max_items,
    int4* __restrict__ items, int* __restrict__ perm, int late, int* flags) {
  if (!late) griddep_launch();
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
  __shared__ int sid[256];
  float bs[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) bs[i] = bias[lane + 32 * i];
  const int lstart = *lstart_ptr;
  if (tid == 0) {
    const int c = atomicAdd(flags + 130, 1) + 1;
    int f;
    do {
      asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(f) : "l"(flags + 129) : "memory");
    } while (f < c * 128);
  }
  __syncthreads();
  if (w < T) {
    float sc[8];
    unsigned key[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int e = lane + 32 * i;
      const float l = __ldcg(rl + (size_t)w * 256 + e);
      sc[i] = __fdividef(1.f, 1.f + __expf(-l * mult));
      const unsigned u = __float_as_uint(sc[i] + bs[i]);
      key[i] = (((u & 0x80000000u) ? ~u : (u | 0x80000000u)) & 0xFFFFFF00u) | (255u - e);
    }
    unsigned mykey = 0u;
#pragma unroll 1
    for (int k = 0; k < 8; ++k) {
      const unsigned m = max(max(max(key[0], key[1]), max(key[2], key[3])), max(max(key[4], key[5]), max(key[6], key[7])));
      const unsigned wm = __reduce_max_sync(0xffffffffu, m);
#pragma unroll
      for (int i = 0; i < 8; ++i) key[i] = key[i] == wm ? 0u : key[i];
      if (lane == k) mykey = wm;
    }
    const int mid = 255 - (int)(mykey & 0xFFu);
    float mine = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float v = __shfl_sync(0xffffffffu, sc[i], mid & 31);
      if ((mid >> 5) == i) mine = v;
    }
    float total = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) total += __shfl_sync(0xffffffffu, mine, k);
    if (lane < 8) {
      ids_out[w * 8 + lane] = mid;
      tw[w * 8 + lane] = mine / (total + 1e-15f);
      sid[w * 8 + lane] = mid;
    }
  }
  const int R = T * 8;
  __shared__ int cnt[32], start[32], fill[32];
  if (tid < 32) { cnt[tid] = 0; fill[tid] = 0; }
  __syncthreads();
  for (int r = tid; r < R; r += blockDim.x) {
    const unsigned e = (unsigned)(sid[r] - lstart);
    if (e < 32u) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  __shared__ int total;
  if (tid < 32) {
    const int e = tid, c = cnt[e], ni = (c + tt - 1) / tt;
    int s = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, s, o);
      if (e >= o) s += v;
    }
    s -= c;
    start[e] = s;
    int off = 0, tot = 0;
    for (int j = 0; j < 32; ++j) {
      const int cj = __shfl_sync(0xffffffffu, c, j), nj = __shfl_sync(0xffffffffu, ni, j);
      if (cj > c || (cj == c && j < e)) off += nj;
      tot += nj;
    }
    for (int p = 0; p < c; p += tt) items[off++] = make_int4(e, s + p, min(tt, c - p), 0);
    if (e == 0) total = tot;
  }
  __syncthreads();
  for (int it = total + tid; it < max_items; it += blockDim.x) items[it] = make_int4(0, 0, 0, 0);
  for (int r = tid; r < R; r += blockDim.x) perm[R + r] = 0;  // route counters (gemm2 -> norm)
  for (int r = tid; r < R; r += blockDim.x) {
    const unsigned e = (unsigned)(sid[r] - lstart);
    if (e < 32u) perm[start[e] + atomicAdd(&fill[e], 1)] = r;
  }
  if (late) {
    __threadfence();
    __syncthreads();
    griddep_launch();
  }
}

// ---------------- wgmma variant: A = dequantized weights in registers, B = tokens from swizzled smem ----------------
// K-major B, 128-byte swizzle: a slab is [rows][64 K] (128 B per row, 16 B chunk c of row r at c ^ (r & 7)),
// 8-row groups 1024 B apart. The k16 slice i of a slab starts 32 i bytes in.
__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFFu) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) |
         ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}
template <int N> __device__ __forceinline__ void wgmma_rs(float* d, const uint32_t* a, uint64_t desc);
@@WGMMA_DEFS@@
__device__ __forceinline__ void red_add_f32(float* p, float a) {
  asm volatile("red.global.add.f32 [%0], %1;\n" :: "l"(p), "f"(a) : "memory");
}

// One CTA: 128 weight rows (2 wgmma M=64 groups: warp w holds tiles 2w + mt) x N tokens of one item.
// KS > 1 (gemm2 only): the CTA takes K-slice ksi of KS and adds its partial sums into y, which gemm1 zeroed.
// G2: 256 threads, one warpgroup per wgmma M group (warpgroup mt holds tiles 2 w + mt): each thread dequantizes
// half as much per k-step, so a CTA's k-step chain is about half as long.
template <int MODE, int TT, int STAGES, int N, int KS, bool G2, bool EARLY = false, bool NS = false, bool DF = false,
          bool FX = false>
__device__ __forceinline__ void wg_main(const uint8_t* __restrict__ Wb, const uint8_t* __restrict__ Sb,
                                        uint8_t* smem, uint32_t sbase, const __nv_bfloat16* const* xrow,
                                        const __nv_bfloat16* __restrict__ X0, int ntok, float gs, int p0, int rb, const int* __restrict__ perm,
                                        void* __restrict__ out, const MulK mk, int* flag, int* rc, int ksi,
                                        float* __restrict__ yz, uint32_t fm, const float* __restrict__ ns,
                                        const int* __restrict__ df) {
  constexpr int BK = 128, NKS = KD / BK / KS;
  Wb += (size_t)ksi * NKS * 16384;  // NUMA copy: 16 KB per k-step (see wg_item)
#if WG_S5
  // 5-bit code: the group's 1 KB base table [thread][mt], then 640 B per k-step.
  const uint2 bcv = *reinterpret_cast<const uint2*>(Sb + (threadIdx.x & 127) * 8);
  Sb += 1024 + (size_t)ksi * NKS * 640;
  constexpr int S_CP = 40, S_KB = 640;
#else
  Sb += (size_t)ksi * NKS * 1024;
  constexpr int S_CP = 64, S_KB = 1024;
#endif
  constexpr int W_ST = 8192, S_ST = 1024, X_ST = TT * 256, ST = W_ST + S_ST + X_ST;
  constexpr int NTH = G2 ? 256 : 128;
  constexpr int NMT = G2 ? 1 : 2;  // wgmma M groups per thread
  constexpr int NWC = G2 ? 2 : 4;  // weight copies per thread and k-step
  constexpr int NXL = (N * 16 + NTH - 1) / NTH;
  const int tid = threadIdx.x, warp = (tid >> 5) & 3, lane = tid & 31;
  const int mt0 = G2 ? tid >> 7 : 0, tid7 = tid & 127;

  // Each thread's copies are fixed for the whole K loop; a k-step only moves the sources (running pointers) and
  // the stage. Global weight order [group of 8 tiles][k-chunk][tile][512 B], so a CTA's k-step is 8 KB contiguous:
  // copy i of thread (warp, lane) is 16 B of tile warp + 4 (i >> 1), k-chunk half kg = i & 1.
  const uint8_t* wsrc = Wb + warp * 512 + lane * 16;
  const uint32_t wdst = warp * 1024 + lane * 16;
  // Scales (_pack_scales_wg) [group][k-step][thread][kgl][mt][row g / g + 8]: a k-step's 1 KB is copied by
  // threads 0..63 as is.
  const uint8_t* ssrc = Sb + tid7 * 16;
  const uint32_t sdst = W_ST + tid7 * 16;
  // Wide items (N > 48, moe 70409e7b1dc6): no per-thread x pointer arrays (register pressure); each copy reads its
  // token row's base from the shared xrow table instead.
  constexpr bool WD = true;  // compact x copies (72ccf wide-item scheme) at every width
  constexpr int NXA = WD ? 1 : NXL;
  const uint8_t* xsrc[NXA];
  uint32_t xdst[NXA];
  bool xon[NXA];
  int xks = ksi * NKS * BK;
#pragma unroll
  for (int i = 0; i < (WD ? 0 : NXL); ++i) {
    const int idx = tid + i * NTH, row = idx >> 4, c = idx & 15;
    xon[i] = idx < N * 16 && row < ntok;
    xsrc[i] = reinterpret_cast<const uint8_t*>(xrow[xon[i] ? row : 0] + ksi * NKS * BK + c * 8);
    xdst[i] = W_ST + S_ST + (c >> 3) * (TT * 128) + row * 128 + (((c & 7) ^ (row & 7)) << 4);
  }
  // Running sources: each load call issues step `ks` and advances them by one k-step.
  // NUMA copy (moe f02e9e69ef8f): k-step page 0 sits at +0 and +4 KB, page 1 at +12 KB and +8 KB; bit ks of fm
  // picks this SM's partition's copy (see wg_item).
  auto load_ws = [&](uint32_t st) {
    const uint32_t d0 = (fm & 1u) << 12;
    fm >>= 1;
    const uint8_t* p0 = wsrc + d0;
    const uint8_t* p1 = wsrc + (12288 - d0);
#pragma unroll
    for (int j = 0; j < NWC; ++j) {
      const int i = G2 ? 2 * mt0 + j : j;
      cp_async16(st + wdst + (i >> 1) * 4096 + (i & 1) * 512, ((i & 1) ? p1 : p0) + (i >> 1) * 2048);
    }
    if (tid < S_CP) cp_async16(st + sdst, ssrc);
    wsrc += 16384;
    ssrc += S_KB;
  };
  // Wide items (moe 72ccf3747b9a): copy i of a thread is row (tid >> 4) + i * XRS with a fixed chunk, so its smem
  // offset is xgd + i * XRS * 128. gemm2's inter rows are contiguous (p0 + row): one running pointer plus i * XRS
  // rows. gemm1 keeps its token ids in registers (two 16-bit ids each, M < 65536). Only the last copy can hold
  // rows ntok..N-1 (ntok > N - 8), so only it has a predicate.
  constexpr int XRS = NTH / 16;
  const uint8_t* xg = nullptr;
  uint32_t xgd = 0;
  bool xlast = false;
  uint32_t xtk[WD && MODE == 1 ? (NXL + 1) / 2 : 1];
  if constexpr (WD) {
    const int c = tid & 15, row = tid >> 4;
    xlast = row + XRS * (NXL - 1) < ntok;
    xgd = W_ST + S_ST + (c >> 3) * (TT * 128) + row * 128 + (((c & 7) ^ (row & 7)) << 4);
    if constexpr (MODE == 2) {
      xg = reinterpret_cast<const uint8_t*>(xrow[0] + (size_t)row * KD + ksi * NKS * BK + c * 8);
    } else {
      xg = reinterpret_cast<const uint8_t*>(X0 + ksi * NKS * BK + c * 8);
#pragma unroll
      for (int j = 0; j < (NXL + 1) / 2; ++j) {
        const int r0 = row + XRS * 2 * j, r1 = r0 + XRS;
        const uint32_t t0 = r0 < ntok ? (uint32_t)(perm[p0 + r0] >> 3) : 0u;
        const uint32_t t1 = (2 * j + 1 < NXL && r1 < ntok) ? (uint32_t)(perm[p0 + r1] >> 3) : 0u;
        xtk[j] = t0 | (t1 << 16);
      }
    }
  }
  auto load_x = [&](uint32_t st) {
    if constexpr (WD) {
#pragma unroll
      for (int i = 0; i < NXL; ++i) {
        if (i < NXL - 1 || xlast) {
          if constexpr (MODE == 2) {
            cp_async16(st + xgd + i * XRS * 128, xg + (size_t)i * XRS * KD * 2);
          } else {
            const uint32_t t = (i & 1) ? (xtk[i >> 1] >> 16) : (xtk[i >> 1] & 0xffffu);
            cp_async16(st + xgd + i * XRS * 128, xg + (size_t)t * (KD * 2));
          }
        }
      }
      xg += BK * 2;
      return;
    }
#pragma unroll
    for (int i = 0; i < NXA; ++i) {
      if (xon[i]) cp_async16(st + xdst[i], xsrc[i]);
      xsrc[i] += BK * 2;
    }
  };
  // wgmma B descriptor, low word: start address >> 4 plus the leading byte offset field (1); high word constant.
  const uint32_t dhi = (uint32_t)(1024 >> 4) | (1u << 30);

  float acc[NMT][N / 2];
#pragma unroll
  for (int a = 0; a < NMT; ++a)
#pragma unroll
    for (int b = 0; b < N / 2; ++b) acc[a][b] = 0.f;

  // Prefetch distance STAGES - 2: the slot refilled at step ks was read by step ks - 2, whose wgmmas are done
  // (at most one wgmma group, the latest, is in flight after each commit).
  constexpr int DIST = (N <= NMMA || WAIT0) ? STAGES - 1 : STAGES - 2;
  // Weights do not depend on the previous kernel: issue the prologue's weight loads before waiting on it (PDL).
  // They all land in cp.async group 0, which every later wait covers.
#pragma unroll
  for (int s = 0; s < DIST; ++s) load_ws(sbase + s * ST);
  if (MODE == 1 && EARLY) {
    // EARLY (forked router: the route lists were complete before this kernel launched): only x waits for the
    // previous kernel, so the prologue's weight loads above went out first
    griddep_wait();
    griddep_launch();
    if constexpr (DF) flag_wait(df + 132, 128 * *reinterpret_cast<const volatile int*>(df + 130));
  }
  if (MODE == 1 && yz != nullptr) {
    // gemm2 adds K-split partials into y: zero this CTA's 64-column slice of its tokens' y rows (published to
    // gemm2 by this item's ready counter, like inter).
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
    for (int i = tid; i < ntok * 16; i += NTH)
      asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%1,%1,%1}, %2;\n"
                   :: "l"(reinterpret_cast<uint4*>(yz + (size_t)perm[p0 + (i >> 4)] * KD + rb * 64) + (i & 15)), "r"(0u), "l"(pol) : "memory");
  }
  if (MODE == 2) {
    // gemm1 waited for the routing and launched us only after all its CTAs started, so they can all finish
    // while we spin: wait only for this item's rows of inter.
    flag_wait(flag, 2 * KD / 128);
    griddep_launch();
  }
#pragma unroll
  for (int s = 0; s < DIST; ++s) { load_x(sbase + s * ST); cp_async_commit(); }
  // ns (gemm_wgn, the forked path): x is the pooler output times the norm's gain; the norm's scale per token,
  // rsqrt(mean of squares + eps), from the pooler's 128 FP32 partial sums of squares, multiplies the FP32
  // accumulators in the epilogue. Its loads go out behind the prologue's x copies.
  // NS: only gemm_wgn's own instances carry the fold, so every other launch's kernels are unchanged.
  __shared__ float sinv[NS ? N : 1];
  if constexpr (MODE == 1 && NS) {
    {
      constexpr int NWP = NTH / 32, NI = (N + NWP - 1) / NWP;
      const int wq = tid >> 5;
      float4 pv[NI];
#pragma unroll
      for (int j = 0; j < NI; ++j) {
        const int n = wq + NWP * j;
        pv[j] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (n < ntok) pv[j] = __ldcg(reinterpret_cast<const float4*>(ns + (size_t)((xrow[n] - X0) / KD) * 128) + lane);
      }
#pragma unroll
      for (int j = 0; j < NI; ++j) {
        float v = (pv[j].x + pv[j].y) + (pv[j].z + pv[j].w);
#pragma unroll
        for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        const int n = wq + NWP * j;
        if (lane == 0 && n < ntok) sinv[n] = rsqrtf(v * (1.f / KD) + 1e-5f);
      }
    }
  }

  const uint32_t qoff = warp * 2048 + mt0 * 1024 + lane * 16, swoff = W_ST + tid7 * 4, shoff = W_ST + 512 + tid7;
  const uint32_t send = sbase + STAGES * ST;
  uint32_t sld = sbase + DIST * ST, scp = sbase;  // stage being loaded, stage being computed
  for (int ks = 0; ks < NKS; ++ks) {
    cp_async_wait<DIST - 1>();
    __syncthreads();
    {
      const int nk = ks + DIST;
      if (nk < NKS) { load_ws(sld); load_x(sld); }
      cp_async_commit();
      sld += ST;
      if (sld == send) sld = sbase;
    }
    const uint32_t cur = scp;
    const uint32_t xs = scp + W_ST + S_ST;
    const uint64_t dbase = ((uint64_t)dhi << 32) | (uint64_t)((1u << 16) + (xs >> 4));
    scp += ST;
    if (scp == send) scp = sbase;
#if WG_S5
    const uint32_t s5w = lds32(cur, swoff);
    const uint32_t s5h = lds8(cur, shoff);
#define WG_SP(kgl, mt) wg_sp5(s5w, s5h, bcv, kgl, mt, mk)
#else
    const uint2 sc = *reinterpret_cast<const uint2*>(smem + (cur - sbase) + W_ST + tid7 * 8);
#define WG_SP(kgl, mt) scale_pair(prmt((kgl) ? sc.y : sc.x, 0x4140 + (mt) * 0x0202), mk)
#endif
    if constexpr (N >= FINE && !G2) {
      // Wide N (moe 70409e7b1dc6): one wgmma group per (kgl, mt) with one group in flight, so only 2 x 16 A
      // registers are live next to the N accumulators; the dequant of the next group overlaps the previous group's.
#pragma unroll
      for (int kgl = 0; kgl < 2; ++kgl)
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          uint32_t a[4][4];
          const uint4 q = lds128q(cur, qoff, mt * 2 + kgl);
          const uint32_t sp = WG_SP(kgl, mt);
          dequant_gh(q.x, sp, a[0], mk);
          dequant_gh(q.y, sp, a[1], mk);
          dequant_gh(q.z, sp, a[2], mk);
          dequant_gh(q.w, sp, a[3], mk);
          wg_fence();
#pragma unroll
          for (int i = 0; i < 4; ++i) wgmma_rs<N>(acc[mt], a[i], dbase + (uint64_t)(kgl * (TT * 8) + i * 2));
          wg_commit();
          if (kgl == 1 && mt == 1) wg_wait<0>(); else wg_wait<1>();
        }
      continue;
    }
    uint32_t a[2][NMT][4][4];
#pragma unroll
    for (int kgl = 0; kgl < 2; ++kgl) {
#pragma unroll
      for (int mi = 0; mi < NMT; ++mi) {
        const int mt = G2 ? mt0 : mi;
        const uint4 q = lds128q(cur, qoff, mi * 2 + kgl);
        // One block per row: both halves of every A register take the same scale (rows g and g + 8).
        const uint32_t sp = WG_SP(kgl, mt);
        dequant_gh(q.x, sp, a[kgl][mi][0], mk);
        dequant_gh(q.y, sp, a[kgl][mi][1], mk);
        dequant_gh(q.z, sp, a[kgl][mi][2], mk);
        dequant_gh(q.w, sp, a[kgl][mi][3], mk);
      }
      if constexpr (N <= NMMA) {
        // Small N: mma.sync overlaps with the dequant ALU work, RS wgmma does not.
#pragma unroll
        for (int nt = 0; nt < N / 8; ++nt)
#pragma unroll
          for (int jj = 0; jj < 2; ++jj) {
            const int row = nt * 8 + (lane & 7);
            uint32_t b0, b1, b2, b3;
            ldsm_x4(b0, b1, b2, b3, xs + kgl * (TT * 128) + row * 128 + (((jj * 4 + (lane >> 3)) ^ (row & 7)) << 4));
            mma16816(&acc[0][nt * 4], a[kgl][0][2 * jj], b0, b1);
            if constexpr (NMT > 1) mma16816(&acc[NMT - 1][nt * 4], a[kgl][NMT - 1][2 * jj], b0, b1);
            mma16816(&acc[0][nt * 4], a[kgl][0][2 * jj + 1], b2, b3);
            if constexpr (NMT > 1) mma16816(&acc[NMT - 1][nt * 4], a[kgl][NMT - 1][2 * jj + 1], b2, b3);
          }
      } else {
        wg_fence();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const uint64_t desc = dbase + (uint64_t)(kgl * (TT * 8) + i * 2);
          wgmma_rs<N>(acc[0], a[kgl][0][i], desc);
          if constexpr (NMT > 1) wgmma_rs<N>(acc[NMT - 1], a[kgl][NMT - 1][i], desc);
        }
        wg_commit();
        if (MINB >= 4) wg_wait<0>();
        else if (WAIT0) { if (kgl == 1) wg_wait<0>(); } else wg_wait<1>();
      }
    }
  }
#undef WG_SP
  wg_wait<0>();
  cp_async_wait<0>();
#pragma unroll
  for (int mi = 0; mi < NMT; ++mi)
#pragma unroll
    for (int b = 0; b < N / 2; ++b) asm volatile("" : "+f"(acc[mi][b]) :: "memory");

  const int g = lane >> 2, t = lane & 3;
#if WGCOAL
  if (MODE == 1 || KS == 1) {
    // Coalesced epilogue (moe e7f6e9c9a073): the CTA's output tile is staged in the (now idle) ring smem and
    // written as 16 B pieces of whole token rows. gemm1: 64 inter features (one 128 B K-chunk in kpos_wg order)
    // per token row, padded to 144 B. gemm2 without a K-split: 128 bf16 y rows per token, padded to 272 B.
    __syncthreads();
    if (MODE == 1) {
      constexpr int RS = 72;
      __nv_bfloat16* tile = reinterpret_cast<__nv_bfloat16*>(smem);
#pragma unroll
      for (int mi = 0; mi < NMT; ++mi) {
        const int mt = G2 ? mt0 : mi;
        const int f = kpos_wg((warp * 2 + mt) * 8 + g);
#pragma unroll
        for (int nt = 0; nt < N / 8; ++nt)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int n = nt * 8 + 2 * t + h;
            const float sg = NS ? gs * sinv[n] : gs;
            const float up = acc[mi][nt * 4 + 2 + h] * sg;
            if constexpr (FX) {
              // silu(g) = h + h tanh(h), h = g / 2 (tanh.approx, BF16-accurate)
              const float hg = acc[mi][nt * 4 + h] * (0.5f * sg);
              float th;
              asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(hg));
              tile[n * RS + f] = __float2bfloat16(fmaf(hg, th, hg) * up);
            } else {
              const float gt = acc[mi][nt * 4 + h] * sg;
              tile[n * RS + f] = __float2bfloat16(__fdividef(gt, 1.f + __expf(-gt)) * up);
            }
          }
      }
      __syncthreads();
      __nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(out) + (size_t)p0 * KD + rb * 64;
      // evict_last: inter stays in L2 for gemm2 (moe 583cb8)
      uint64_t pol;
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
      for (int i = tid; i < ntok * 8; i += NTH) {
        const int row = i >> 3, c = i & 7;
        const uint4 v = *reinterpret_cast<const uint4*>(tile + row * RS + c * 8);
        asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;\n"
                     :: "l"(o + (size_t)row * KD + c * 8), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol) : "memory");
      }
      flag_signal(flag);
    } else {
      constexpr int RS = 136;
      __nv_bfloat16* tile = reinterpret_cast<__nv_bfloat16*>(smem);
#pragma unroll
      for (int mi = 0; mi < NMT; ++mi) {
        const int mt = G2 ? mt0 : mi;
        const int r = (warp * 2 + mt) * 16 + g;
#pragma unroll
        for (int nt = 0; nt < N / 8; ++nt)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int n = nt * 8 + 2 * t + h;
            tile[n * RS + r] = __float2bfloat16(acc[mi][nt * 4 + h] * gs);
            tile[n * RS + r + 8] = __float2bfloat16(acc[mi][nt * 4 + 2 + h] * gs);
          }
      }
      __syncthreads();
      __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(out) + rb * 128;
      for (int i = tid; i < ntok * 16; i += NTH) {
        const int row = i >> 4, c = i & 15;
        *reinterpret_cast<uint4*>(yb + (size_t)perm[p0 + row] * KD + c * 8) = *reinterpret_cast<const uint4*>(tile + row * RS + c * 8);
      }
      __syncthreads();
      if (tid < ntok) asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" :: "l"(rc + perm[p0 + tid]) : "memory");
    }
    return;
  }
#endif
#pragma unroll
  for (int mi = 0; mi < NMT; ++mi) {
    const int mt = G2 ? mt0 : mi;
    const int T = rb * 8 + warp * 2 + mt;
#pragma unroll
    for (int nt = 0; nt < N / 8; ++nt) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int n = nt * 8 + 2 * t + h;
        if (n < ntok) {
          if (MODE == 1) {
            const float sg = NS ? gs * sinv[n] : gs;
            const float gt = acc[mi][nt * 4 + h] * sg, up = acc[mi][nt * 4 + 2 + h] * sg;
            const float v = __fdividef(gt, 1.f + __expf(-gt)) * up;
            reinterpret_cast<__nv_bfloat16*>(out)[(size_t)(p0 + n) * KD + kpos_wg(8 * T + g)] = __float2bfloat16(v);
          } else {
            const size_t yo = (size_t)perm[p0 + n] * KD + 16 * T + g;
            if (KS > 1) {
              float* y = reinterpret_cast<float*>(out) + yo;
              red_add_f32(y, acc[mi][nt * 4 + h] * gs);
              red_add_f32(y + 8, acc[mi][nt * 4 + 2 + h] * gs);
            } else {
              // No K-split: y is BF16, as SGLang's expert output cache.
              __nv_bfloat16* y = reinterpret_cast<__nv_bfloat16*>(out) + yo;
              y[0] = __float2bfloat16_rn(acc[mi][nt * 4 + h] * gs);
              y[8] = __float2bfloat16_rn(acc[mi][nt * 4 + 2 + h] * gs);
            }
          }
        }
      }
    }
  }
  if (MODE == 1) {
    flag_signal(flag);
  } else {
    // Route counters for the norm: each of the RB2 CTAs of an item adds 1 to each of its tokens' routes.
    __syncthreads();
    if (tid < ntok) asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" :: "l"(rc + perm[p0 + tid]) : "memory");
  }
}

// SM partitions (bit smid), region homes c(R) of the wg NUMA copy (_wg_numa) and whether the probe succeeded.
struct WgPL { uint32_t sm[8]; uint32_t c[16]; int ok; };
template <int MODE, int TT, int STAGES, int KS, bool G2, bool EARLY, bool NS = false, bool DF = false>
__device__ __forceinline__ void wg_item(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ gsc,
    const int4* __restrict__ items, const int* __restrict__ perm, const __nv_bfloat16* __restrict__ X,
    void* __restrict__ out, int tiles_per_expert, int* __restrict__ rc, float* __restrict__ yz, const int y,
    const WgPL& plt, const float* __restrict__ ns, const int* __restrict__ df) {
  constexpr int KG = KD / 64;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  __shared__ const __nv_bfloat16* xrow[TT];
  const int4 it = items[y];
  const int ntok = it.z;
  if (ntok == 0) return;
  const int nrb = tiles_per_expert >> 3;  // blockIdx.x = ksi * nrb + rb
  const int e = it.x, p0 = it.y, rb = blockIdx.x % nrb, ksi = blockIdx.x / nrb;
  const int tid = threadIdx.x;
  if (tid < TT) {
    int row = 0;
    if (tid < ntok) row = (MODE == 1) ? (perm[p0 + tid] >> 3) : (p0 + tid);
    xrow[tid] = X + (size_t)row * KD;
  }
  __syncthreads();
  // NUMA-local copy (moe f02e9e69ef8f, see _wg_dup): logical 8 KB k-step m (pages 2m, 2m + 1) is stored twice in
  // physical pages 4m..4m+3 as (2m, 2m, 2m+1, 2m+1) at slots (0, 1, 3, 2): slots 0 and 3 are homed in L2 partition
  // pi(m) = parity(m & 0x2A) ^ c(R), slots 1 and 2 in the other. A CTA's k-steps lie in one 2 MB region R; bit ks of
  // fm is pi(m0 + ks) ^ q for this SM's partition q (m0 is a multiple of 16, so bits 1 and 3 of ks and bit 5 of m0).
  const size_t m0 = (((size_t)e * tiles_per_expert + rb * 8) * KG * 512 + (size_t)ksi * (KD / 128 / KS) * 8192) >> 13;
  const uint8_t* Wb = W + (m0 - (size_t)ksi * (KD / 128 / KS)) * 16384;
  uint32_t fm = 0x55555555u;
  if (plt.ok) {
    unsigned smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    const int R = (int)(m0 >> 7);
    const uint32_t q = (plt.sm[(smid >> 5) & 7] >> (smid & 31)) & 1u;
    const uint32_t c = (plt.c[(R >> 5) & 15] >> (R & 31)) & 1u;
    fm = 0x33cc33ccu ^ (0u - ((((uint32_t)(m0 >> 5)) & 1u) ^ c ^ q));
  }
  const uint8_t* Sb = S + ((size_t)e * (tiles_per_expert >> 3) + rb) * (WG_S5 ? 1024 + KD / 128 * 640 : KD / 128 * 1024);
  const uint32_t sraw = smem_u32(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  uint8_t* smem = smem_raw + (sbase - sraw);
  const float gs = gsc[e];
  const int nt = (ntok + 7) >> 3;
  // The item's ready counter (its unused .w, zeroed by the routing): gemm1 CTAs add 1 when their rows of inter
  // are written, gemm2 CTAs wait for all RB1 of them instead of for the whole gemm1 grid.
  int* flag = const_cast<int*>(reinterpret_cast<const int*>(items + y)) + 3;
  // TT = WIDE (moe 70409e7b1dc6): items of up to 48 tokens run the TT48 ring (3 stages), wider ones a 2-stage ring
  // of WIDE-row x slots in the same shared memory.
  // STW: the item's x slot is sized to its own tokens (TT = 8K) and the ring takes as many stages (up to 6) as fit
  // in the launch's shared memory.
  constexpr int SBUD = TT == WIDE ? (STAGES * (9216 + 48 * 256) > 2 * (9216 + TT * 256) ? STAGES * (9216 + 48 * 256)
                                                                                          : 2 * (9216 + TT * 256))
                                  : (!G2 && TT <= 24 ? DP_BUD : STAGES * (9216 + TT * 256));
  constexpr int SCAP = !G2 && TT <= 24 ? DP_CAP : 6;
#define WG_CASE(K) \
  if (nt == K) { if constexpr (8 * K <= TT) { \
    constexpr int STW = SBUD / (9216 + 8 * K * 256) < SCAP ? SBUD / (9216 + 8 * K * 256) : SCAP; \
    wg_main<MODE, 8 * K, STW, 8 * K, KS, G2, EARLY, NS, DF, (MODE == 1 && TT == WIDE && 8 * K < 56)>(Wb, Sb, smem, sbase, xrow, X, ntok, gs, p0, rb, perm, out, MulK(tiles_per_expert), flag, rc, ksi, yz, fm, ns, df); } return; }
  WG_CASE(1) WG_CASE(2) WG_CASE(3) WG_CASE(4) WG_CASE(5) WG_CASE(6) WG_CASE(7) WG_CASE(8)
  WG_CASE(9) WG_CASE(10) WG_CASE(11) WG_CASE(12) WG_CASE(13)
#undef WG_CASE
}

// (moe e7f6e9c9a073) The main launch has one grid row per item row up to a likely-sufficient count (rows, see
// _wg_rows), so few empty CTAs delay gemm2's launch. SPILL launches (2 rows, after the main gemm2) loop over the
// item rows from y0 on, which are empty on almost every routing.
template <int MODE, int TT, int STAGES, int KS, bool G2 = false, bool EARLY = false, int SPILL = 0, bool NS = false, bool DF = false>
__global__ void __launch_bounds__(G2 ? 256 : 128, G2 ? G2MINB : (TT == WIDE ? WIDE_MINB : MINB)) wg_gemm_kernel(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ gsc,
    const int4* __restrict__ items, const int* __restrict__ perm, const __nv_bfloat16* __restrict__ X,
    void* __restrict__ out, int tiles_per_expert, int* __restrict__ rc, float* __restrict__ yz, int y0, int ny,
    const __grid_constant__ WgPL plt, const float* __restrict__ ns, const int* __restrict__ df) {
  // PDL: gemm1 needs the routing before anything else, and lets gemm2 launch only once the routing is complete,
  // so gemm2 may read items/perm (and stream its weights) before it waits for gemm1's inter.
  // A SPILL gemm1 needs no wait: it launches only after every main gemm2 CTA passed its item's flag wait, so the
  // routing (which every main gemm1 CTA waited for) is complete.
  if (MODE == 1 && !EARLY) {
    if (!SPILL) griddep_wait();
    griddep_launch();
  }
  if constexpr (!SPILL) {
    wg_item<MODE, TT, STAGES, KS, G2, EARLY, NS, DF>(W, S, gsc, items, perm, X, out, tiles_per_expert, rc, yz, blockIdx.y, plt, ns, df);
  } else {
    for (int y = y0 + blockIdx.y; y < ny; y += gridDim.y) {
      if (items[y].z == 0) return;
      __syncthreads();
      wg_item<MODE, TT, STAGES, KS, G2, EARLY, NS, DF>(W, S, gsc, items, perm, X, out, tiles_per_expert, rc, yz, y, plt, ns, df);
    }
  }
}

static const float* g_wg_ns = nullptr;  // gemm_wgn's norm partials for the launches it makes
static const int* g_wg_df = nullptr;  // gemm_wgz: fkz's flags (gemm1 waits on its done count, not on its completion)
template <int MODE, int TT, int STAGES, int KS, bool G2, bool EARLY, int SPILL, bool NS = false, bool DF = false>
static void launch_wg2(torch::Tensor W, torch::Tensor S, torch::Tensor gs, torch::Tensor items, torch::Tensor perm,
                       torch::Tensor X, torch::Tensor out, int tiles, float* yz, int y0, int rows, const WgPL& plt) {
  if constexpr (!NS && MODE == 1 && TT <= 24) {
    if (g_wg_ns != nullptr)
      return launch_wg2<MODE, TT, STAGES, KS, G2, EARLY, SPILL, true>(W, S, gs, items, perm, X, out, tiles, yz, y0, rows, plt);
  }
  if constexpr (NS && !DF && EARLY && !SPILL && MODE == 1) {
    if (g_wg_df != nullptr)
      return launch_wg2<MODE, TT, STAGES, KS, G2, EARLY, SPILL, true, true>(W, S, gs, items, perm, X, out, tiles, yz, y0, rows, plt);
  }
  constexpr int SMEM = (TT == WIDE ? std::max(STAGES * (9216 + 48 * 256), 2 * (9216 + TT * 256))
                                    : (!G2 && TT <= 24 ? DP_BUD : STAGES * (8192 + 1024 + TT * 256))) + 1024;
  auto kern = wg_gemm_kernel<MODE, TT, STAGES, KS, G2, EARLY, SPILL, NS, DF>;
  static bool init = false;
  if (!init) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM); init = true; }
  launch_pdl(kern, dim3(tiles / 8 * KS, rows), dim3(G2 ? 256 : 128), SMEM, W.data_ptr<uint8_t>(), S.data_ptr<uint8_t>(),
             gs.data_ptr<float>(), reinterpret_cast<const int4*>(items.data_ptr<int>()), perm.data_ptr<int>(),
             reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()), out.data_ptr(), tiles,
             perm.data_ptr<int>() + perm.size(0) / 2, yz, y0, (int)items.size(0), plt, g_wg_ns, DF ? g_wg_df : nullptr);  // perm's second half: the route counters
}
template <int MODE, int TT, int STAGES, int KS, bool G2 = false, bool EARLY = false>
static void launch_wg(torch::Tensor W, torch::Tensor S, torch::Tensor gs, torch::Tensor items, torch::Tensor perm,
                      torch::Tensor X, torch::Tensor out, int tiles, float* yz, int y0, int rows, const WgPL& plt) {
  if (y0 == 0) launch_wg2<MODE, TT, STAGES, KS, G2, EARLY, 0>(W, S, gs, items, perm, X, out, tiles, yz, 0, rows, plt);
  else if constexpr (!EARLY) launch_wg2<MODE, TT, STAGES, KS, G2, EARLY, 1>(W, S, gs, items, perm, X, out, tiles, yz, y0, rows, plt);
}

// Dependent-load latency chains (prepare only): which L2 partition homes a page, and which SMs sit in which.
__global__ void pl_chain_kernel(const uint8_t* buf, const int64_t* offs, int nchains, int n, int64_t* cyc, int* sm, int zero) {
  extern __shared__ uint8_t pl_dummy[];
  const int c = blockIdx.x;
  if (threadIdx.x != 0) return;
  unsigned s;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
  sm[c] = s;
  unsigned v = 0;
  for (int q = 0; q < nchains; ++q) {
    const int64_t* o = offs + ((long long)c * nchains + q) * n;
    const long long t0 = clock64();
    for (int i = 0; i < n; ++i) {
      const unsigned* p = (const unsigned*)(buf + o[i] + (long long)(v * zero));
      asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    }
    const long long t1 = clock64();
    cyc[c * nchains + q] = t1 - t0;
  }
  if (v == 0x12345678u) pl_dummy[0] = 1;
}
void pl_chain(torch::Tensor buf, torch::Tensor offs, int64_t nblocks, int64_t nchains, int64_t n, torch::Tensor cyc,
              torch::Tensor sm) {
  cudaFuncSetAttribute(pl_chain_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 150000);
  pl_chain_kernel<<<nblocks, 32, 150000, at::cuda::getCurrentCUDAStream()>>>(buf.data_ptr<uint8_t>(),
      offs.data_ptr<int64_t>(), (int)nchains, (int)n, cyc.data_ptr<int64_t>(), sm.data_ptr<int>(), 0);
}

// ks: gemm2's K-split (gemm2 then adds its partial sums into y). gemm1 with ks > 1 zeroes y (passed as yz) for it.
void gemm_wg(int64_t mode, int64_t tt, int64_t stages, int64_t ks, torch::Tensor W, torch::Tensor S,
             torch::Tensor gs, torch::Tensor items, torch::Tensor perm, torch::Tensor X, torch::Tensor out,
             int64_t tiles, torch::Tensor yz, int64_t y0, int64_t rows, torch::Tensor plh) {
  float* yzp = (mode == 1 && ks > 1) ? yz.data_ptr<float>() : nullptr;
  WgPL plt;
  static_assert(sizeof(WgPL) == 25 * 4, "WgPL");
  TORCH_CHECK(plh.numel() == 25 && !plh.is_cuda() && plh.dtype() == torch::kInt32, "gemm_wg: bad layout table");
  memcpy(&plt, plh.data_ptr<int>(), sizeof(WgPL));
#define WGL(MD, T, SG, K) \
  if (mode == MD && tt == T && stages == SG && (MD == 1 || ks == K)) return launch_wg<MD, T, SG, K>(W, S, gs, items, perm, X, out, (int)tiles, yzp, (int)y0, rows > 0 ? (int)rows : (int)items.size(0), plt);
  WGL(1, 8, 5, 1) WGL(1, 16, 4, 1) WGL(1, 48, 3, 1)
  WGL(2, 8, 5, 1) WGL(2, 16, 4, 1) WGL(2, 48, 3, 1)
  WGL(2, 8, 5, 2) WGL(2, 16, 4, 2)
  WGL(1, 24, 4, 1) WGL(2, 24, 4, 2)
  WGL(1, WIDE, 3, 1) WGL(2, WIDE, 3, 1)
#undef WGL
#define WGL2(MD, T, SG, K) \
  if (mode == MD && tt == T && stages == SG + 16 && (MD == 1 || ks == K)) return launch_wg<MD, T, SG, K, true>(W, S, gs, items, perm, X, out, (int)tiles, yzp, (int)y0, rows > 0 ? (int)rows : (int)items.size(0), plt);
  WGL2(1, 16, 4, 1) WGL2(2, 16, 4, 2) WGL2(1, 24, 4, 1) WGL2(2, 24, 4, 2)
#undef WGL2
  // gemm1 with its weight prologue before the PDL wait (route lists complete at launch): stages = SG + 16 G2 + 1000
#define WGLE(T, SG, G) \
  if (mode == 1 && tt == T && stages == SG + 16 * G + 1000) return launch_wg<1, T, SG, 1, (G != 0), true>(W, S, gs, items, perm, X, out, (int)tiles, yzp, (int)y0, rows > 0 ? (int)rows : (int)items.size(0), plt);
  WGLE(16, 4, 0) WGLE(24, 4, 0) WGLE(24, 4, 1)
#undef WGLE
  TORCH_CHECK(false, "bad wg config");
}

// gemm1 on the un-normalized pooler output (fkn: x * gain): ns [tokens][128] FP32 partial sums of squares; the
// norm's scale multiplies gemm1's FP32 accumulators.
void gemm_wgn(int64_t mode, int64_t tt, int64_t stages, int64_t ks, torch::Tensor W, torch::Tensor S,
              torch::Tensor gs, torch::Tensor items, torch::Tensor perm, torch::Tensor X, torch::Tensor out,
              int64_t tiles, torch::Tensor yz, int64_t y0, int64_t rows, torch::Tensor plh, torch::Tensor ns) {
  TORCH_CHECK(mode == 1 && tt <= 24 && ns.is_cuda() && ns.scalar_type() == torch::kFloat32 && ns.is_contiguous() &&
              X.size(1) == KD && ns.numel() == X.size(0) * 128, "gemm_wgn: bad norm partials");
  g_wg_ns = ns.data_ptr<float>();
  gemm_wg(mode, tt, stages, ks, W, S, gs, items, perm, X, out, tiles, yz, y0, rows, plh);
  g_wg_ns = nullptr;
}

// gemm_wgn after fkz + zroute: gemm1 (EARLY) waits on fkz's done count flags[132] (128 per call) after its PDL wait.
void gemm_wgz(int64_t mode, int64_t tt, int64_t stages, int64_t ks, torch::Tensor W, torch::Tensor S,
              torch::Tensor gs, torch::Tensor items, torch::Tensor perm, torch::Tensor X, torch::Tensor out,
              int64_t tiles, torch::Tensor yz, int64_t y0, int64_t rows, torch::Tensor plh, torch::Tensor ns,
              torch::Tensor flags) {
  TORCH_CHECK(stages >= 1000 && flags.numel() >= 133 && flags.scalar_type() == torch::kInt32, "gemm_wgz: EARLY only");
  g_wg_df = flags.data_ptr<int>();
  gemm_wgn(mode, tt, stages, ks, W, S, gs, items, perm, X, out, tiles, yz, y0, rows, plh, ns);
  g_wg_df = nullptr;
}

// ---------------- stream-K warp GEMM for small M (one n-tile of <= 8 tokens per item) ----------------
__device__ __forceinline__ uint4 ldg_stream(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint2 ldg_stream2(const void* p) {
  uint2 v;
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}
__device__ __forceinline__ void red_add(float* p, float a) {
  asm volatile("red.global.add.f32 [%0], %1;\n" :: "l"(p), "f"(a) : "memory");
}
__device__ __forceinline__ void red_add2(float* p, float a, float b) {
  asm volatile("red.global.add.v2.f32 [%0], {%1, %2};\n" :: "l"(p), "f"(a), "f"(b) : "memory");
}
// Feature f (natural order) -> offset in the B-fragment layout: per 64-wide chunk, lane t's 16 values
// (k16 steps j = 0..3, each {2t, 2t+1, 2t+8, 2t+9} of the K-permuted positions) are contiguous.
__device__ __forceinline__ int opos(int f) {
  const int pos = kpos(f), q = pos & 15;
  return (pos & ~63) | (((q & 7) >> 1) << 4) | (((pos >> 4) & 3) << 2) | (q & 1) | ((q >> 3) << 1);
}
__device__ __forceinline__ int osrc(int o) {  // inverse of opos: layout offset -> natural feature
  const int t = (o >> 4) & 3, j = (o >> 2) & 3, e = o & 3;
  const int pos = (o & ~63) | (j << 4) | (2 * t + (e & 1) + 8 * (e >> 1));
  const int w = pos & 31;
  return pos - w + (w >> 1) + 16 * (w & 1);
}

// Block 0: routing. Blocks 1..M: token m's B-layout copy of x, zeroing of its local h / y rows and a slice of cnt.
__global__ void route_sk_kernel(const int* __restrict__ ids, int M, const int* __restrict__ lstart_ptr, int tt, int4* __restrict__ items,
                                int* __restrict__ nitems, int* __restrict__ perm,
                                const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ xf,
                                float* __restrict__ h, float* __restrict__ y, int* __restrict__ cnt, int ncnt) {
  griddep_launch();  // gemm1 waits for our completion itself
  const int lstart = *lstart_ptr;
  const int tid = threadIdx.x;
  const int R = M * 8;
  if (blockIdx.x > 0) {  // one block per route: zero its h / y rows (if local) and a slice of cnt
    const int r = blockIdx.x - 1, m = r >> 3;
    if ((r & 7) == 0) {  // and token m's B-layout copy of x
      __shared__ __align__(16) __nv_bfloat16 xsm[KD];
      const uint4* src = reinterpret_cast<const uint4*>(x + (size_t)m * KD);
      __nv_bfloat16* dst = xf + (size_t)m * KD;
      for (int i = tid; i < KD / 8; i += blockDim.x) reinterpret_cast<uint4*>(xsm)[i] = src[i];
      __syncthreads();
      for (int o = tid; o < KD; o += blockDim.x) dst[o] = xsm[osrc(o)];
    }
    const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
    if ((unsigned)(ids[r] - lstart) < 32u) {
      float4* hr = reinterpret_cast<float4*>(h + (size_t)r * 2 * KD);
      float4* yr = reinterpret_cast<float4*>(y + (size_t)r * KD);
      for (int i = tid; i < 2 * KD / 4; i += blockDim.x) hr[i] = z;
      for (int i = tid; i < KD / 4; i += blockDim.x) yr[i] = z;
    }
    const int per = (ncnt + R - 1) / R;
    const int hi = min(ncnt, (r + 1) * per);
    for (int i = r * per + tid; i < hi; i += blockDim.x) cnt[i] = 0;
    return;
  }
  __shared__ int scnt[32], start[32], fill[32];
  if (tid < 32) { scnt[tid] = 0; fill[tid] = 0; }
  __syncthreads();
  for (int r = tid; r < R; r += blockDim.x) {
    const unsigned e = (unsigned)(ids[r] - lstart);
    if (e < 32u) atomicAdd(&scnt[e], 1);
  }
  __syncthreads();
  if (tid == 0) {
    int s = 0, it = 0;
    for (int e = 0; e < 32; ++e) {
      start[e] = s;
      const int c = scnt[e];
      for (int p = 0; p < c; p += tt) items[it++] = make_int4(e, s + p, min(tt, c - p), 0);
      s += c;
    }
    *nitems = it;
  }
  __syncthreads();
  for (int r = tid; r < R; r += blockDim.x) {
    const unsigned e = (unsigned)(ids[r] - lstart);
    if (e < 32u) perm[start[e] + atomicAdd(&fill[e], 1)] = r;
  }
}

// Work = nitems x (tiles / RT) units x 64 K-chunks of 64, split evenly over all warps (stream-K).
// Each chunk: RT x (16 rows x 64 K) of weights, loaded straight into mma A fragments, DEPTH chunks in flight.
// MODE 1: partial sums go to h[route][2f + {gate, up}] (fp32, red.add) and the warp that completes a unit
// applies SwiGLU into bf16 inter (B layout). MODE 2: partial sums * gs go to y[route][f] with red.add.
// Launched as exactly one wave (SMs x co-resident CTAs), since the work per warp is equal.
template <int MODE, int RT, int DEPTH, int NT>
__global__ void __launch_bounds__(128) sk_gemm_kernel(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ gsc,
    const int4* __restrict__ items, const int* __restrict__ nitems_p, const int* __restrict__ perm,
    const __nv_bfloat16* __restrict__ X, float* __restrict__ accb, __nv_bfloat16* __restrict__ inter,
    int* __restrict__ cnt, int tiles, int log2u) {
  if (MODE == 1) {  // everything gemm1 reads first comes from the routing kernel
    griddep_wait();
    griddep_launch();
  }
  const int lane = threadIdx.x & 31;
  const int gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int nw = (gridDim.x * blockDim.x) >> 5;
  const int g = lane >> 2, t = lane & 3;
  const long long T = (long long)(*nitems_p) << (log2u + 6);
  const int c0 = (int)(T * gw / nw), c1 = (int)(T * (gw + 1) / nw);
  if (c0 >= c1) return;
  const int umask = (1 << log2u) - 1;
  const MulK mk(tiles);

  const uint8_t* wp = nullptr;
  const uint8_t* sp = nullptr;
  const __nv_bfloat16* bp[NT];
  uint4 qa[DEPTH][RT];
  uint2 qs[DEPTH][RT];
  uint4 qb[DEPTH][NT][2];

  auto set_load = [&](int u) {
    const int4 it = items[u >> log2u];
    // Weights are in groups of 8 tiles ([group][k-chunk][8 tiles][512 B]); this unit is half h of its group.
    const size_t tb = (size_t)it.x * tiles + (size_t)(u & umask) * RT;
    const size_t h = (tb >> 2) & 1;
    wp = W + (tb & ~(size_t)7) * 64 * 512 + h * (4 * 512) + lane * 16;
    sp = S + (tb & ~(size_t)7) * 64 * 64 + h * (4 * 64) + g * 8;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int n = nt * 8 + g;
      bp[nt] = nullptr;
      if (n < it.z) {
        const int row = (MODE == 1) ? (perm[it.y + n] >> 3) : (it.y + n);
        bp[nt] = X + (size_t)row * KD + t * 16;
      }
    }
  };
// Weights (and the routing) first, then the activations: MODE 2 issues its first weight loads before it waits
// for gemm1 (PDL). Its activations are gemm1's output, so they are read through L2 (ld.cg), never the nc path.
#define SK_LOADW(C, D)                                                                 \
  {                                                                                    \
    const int c_ = (C);                                                                \
    const int kc = c_ & 63;                                                            \
    if (kc == 0 || c_ == c0) set_load(c_ >> 6);                                        \
    _Pragma("unroll") for (int r = 0; r < RT; ++r) {                                   \
      qa[D][r] = ldg_stream(wp + (size_t)(kc * 8 + r) * 512);                          \
      qs[D][r] = ldg_stream2(sp + (size_t)(kc * 8 + r) * 64);                          \
    }                                                                                  \
  }
#define SK_LOADB(C, D)                                                                 \
  {                                                                                    \
    const int kc = (C) & 63;                                                           \
    _Pragma("unroll") for (int nt = 0; nt < NT; ++nt) {                                \
      if (bp[nt] != nullptr) {                                                         \
        const uint4* b_ = reinterpret_cast<const uint4*>(bp[nt] + kc * 64);            \
        qb[D][nt][0] = (MODE == 1) ? __ldg(b_) : __ldcg(b_);                           \
        qb[D][nt][1] = (MODE == 1) ? __ldg(b_ + 1) : __ldcg(b_ + 1);                   \
      } else {                                                                         \
        qb[D][nt][0] = make_uint4(0, 0, 0, 0);                                         \
        qb[D][nt][1] = make_uint4(0, 0, 0, 0);                                         \
      }                                                                                \
    }                                                                                  \
  }
#define SK_LOAD(C, D) { SK_LOADW(C, D) SK_LOADB(C, D) }

  float acc[RT][NT][4];
#pragma unroll
  for (int r = 0; r < RT; ++r)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[r][nt][i] = 0.f;

#pragma unroll
  for (int d = 0; d < DEPTH; ++d)
    if (c0 + d < c1) SK_LOADW(c0 + d, d)
  if (MODE == 2) {
    griddep_wait();
    griddep_launch();
  }
#pragma unroll
  for (int d = 0; d < DEPTH; ++d)
    if (c0 + d < c1) SK_LOADB(c0 + d, d)

  int ustart = c0;
  for (int base = c0; base < c1; base += DEPTH) {
#pragma unroll
    for (int d = 0; d < DEPTH; ++d) {
      const int c = base + d;
      if (c < c1) {
#pragma unroll
        for (int r = 0; r < RT; ++r) {
          const uint4 q = qa[d][r];
          const uint2 sc = qs[d][r];
          const uint32_t g01 = scale_pair(prmt(sc.x, 0x4140), mk), g23 = scale_pair(prmt(sc.x, 0x4342), mk);
          const uint32_t h01 = scale_pair(prmt(sc.y, 0x4140), mk), h23 = scale_pair(prmt(sc.y, 0x4342), mk);
          uint32_t a[4];
          dequant(q.x, g01, h01, a, mk);
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) mma16816(acc[r][nt], a, qb[d][nt][0].x, qb[d][nt][0].y);
          dequant(q.y, g01, h01, a, mk);
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) mma16816(acc[r][nt], a, qb[d][nt][0].z, qb[d][nt][0].w);
          dequant(q.z, g23, h23, a, mk);
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) mma16816(acc[r][nt], a, qb[d][nt][1].x, qb[d][nt][1].y);
          dequant(q.w, g23, h23, a, mk);
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) mma16816(acc[r][nt], a, qb[d][nt][1].z, qb[d][nt][1].w);
        }
        if ((c & 63) == 63 || c == c1 - 1) {
          const int u = c >> 6, nch = c - ustart + 1;
          const int4 it = items[u >> log2u];
          const int tile0 = (u & umask) * RT;
          const float gs = gsc[it.x];
          // Token n = nt * 8 + 2t + hh of the item; its route is perm[it.y + n].
          int rr[NT][2];
#pragma unroll
          for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
              const int n = nt * 8 + 2 * t + hh;
              rr[nt][hh] = (n < it.z) ? perm[it.y + n] : -1;
            }
          if (MODE == 2) {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
#pragma unroll
              for (int r = 0; r < RT; ++r) {
                const int f = 16 * (tile0 + r) + g;
#pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                  if (rr[nt][hh] >= 0) {
                    red_add(accb + (size_t)rr[nt][hh] * KD + f, acc[r][nt][hh] * gs);
                    red_add(accb + (size_t)rr[nt][hh] * KD + f + 8, acc[r][nt][2 + hh] * gs);
                  }
                }
              }
          } else if (nch == 64) {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
#pragma unroll
              for (int r = 0; r < RT; ++r) {
                const int o = opos(8 * (tile0 + r) + g);
#pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                  if (rr[nt][hh] >= 0) {
                    const float gt = acc[r][nt][hh] * gs, up = acc[r][nt][2 + hh] * gs;
                    inter[(size_t)(it.y + nt * 8 + 2 * t + hh) * KD + o] = __float2bfloat16(__fdividef(gt, 1.f + __expf(-gt)) * up);
                  }
                }
              }
          } else {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
#pragma unroll
              for (int r = 0; r < RT; ++r) {
                const int f = 8 * (tile0 + r) + g;
#pragma unroll
                for (int hh = 0; hh < 2; ++hh)
                  if (rr[nt][hh] >= 0)
                    red_add2(accb + (size_t)rr[nt][hh] * 2 * KD + 2 * f, acc[r][nt][hh], acc[r][nt][2 + hh]);
              }
            __threadfence();
            __syncwarp();
            int last = 0;
            if (lane == 0) last = (atomicAdd(cnt + u, nch) + nch == 64);
            last = __shfl_sync(0xffffffffu, last, 0);
            if (last) {
              __threadfence();
#pragma unroll
              for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                for (int r = 0; r < RT; ++r) {
                  const int f = 8 * (tile0 + r) + g;
                  const int o = opos(f);
#pragma unroll
                  for (int hh = 0; hh < 2; ++hh) {
                    if (rr[nt][hh] >= 0) {
                      const float2 v = __ldcg(reinterpret_cast<const float2*>(accb + (size_t)rr[nt][hh] * 2 * KD + 2 * f));
                      const float gt = v.x * gs, up = v.y * gs;
                      inter[(size_t)(it.y + nt * 8 + 2 * t + hh) * KD + o] =
                          __float2bfloat16(__fdividef(gt, 1.f + __expf(-gt)) * up);
                    }
                  }
                }
            }
          }
#pragma unroll
          for (int r = 0; r < RT; ++r)
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
#pragma unroll
              for (int i = 0; i < 4; ++i) acc[r][nt][i] = 0.f;
          ustart = c + 1;
        }
        if (c + DEPTH < c1) SK_LOAD(c + DEPTH, d)
      }
    }
  }
#undef SK_LOAD
#undef SK_LOADW
#undef SK_LOADB
}

template <int MODE, int RT, int DEPTH, int NT>
static void launch_sk(torch::Tensor W, torch::Tensor S, torch::Tensor gs, torch::Tensor items, torch::Tensor nitems,
                      torch::Tensor perm, torch::Tensor X, torch::Tensor accb, torch::Tensor inter, torch::Tensor cnt,
                      int tiles, int sms) {
  int log2u = 0;
  while ((RT << log2u) < tiles) ++log2u;
  // One wave: stream-K splits the work evenly, so a partial second wave would double the time.
  static int occ = 0;
  if (occ == 0) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, sk_gemm_kernel<MODE, RT, DEPTH, NT>, 128, 0);
  const int blocks = sms * occ;
  launch_pdl(sk_gemm_kernel<MODE, RT, DEPTH, NT>, dim3(blocks), dim3(128), 0,
             W.data_ptr<uint8_t>(), S.data_ptr<uint8_t>(), gs.data_ptr<float>(),
             reinterpret_cast<const int4*>(items.data_ptr<int>()), nitems.data_ptr<int>(), perm.data_ptr<int>(),
             reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()), accb.data_ptr<float>(),
             reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()), cnt.data_ptr<int>(), tiles, log2u);
}

void route_sk(torch::Tensor ids, torch::Tensor x, torch::Tensor items, torch::Tensor nitems, torch::Tensor perm,
              torch::Tensor xf, torch::Tensor h, torch::Tensor y, torch::Tensor cnt, int64_t tt, torch::Tensor lstart) {
  const int M = x.size(0);
  route_sk_kernel<<<1 + 8 * M, 512, 0, at::cuda::getCurrentCUDAStream()>>>(
      ids.data_ptr<int>(), M, (const int*)lstart.data_ptr<int>(), (int)tt, reinterpret_cast<int4*>(items.data_ptr<int>()),
      nitems.data_ptr<int>(), perm.data_ptr<int>(), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(xf.data_ptr()), h.data_ptr<float>(), y.data_ptr<float>(),
      cnt.data_ptr<int>(), (int)cnt.numel());
}

// RT = 4 row tiles (64 rows) per warp and DEPTH = 1 measured best: more warps beat deeper per-warp queues.
// NT n-tiles of 8 tokens per item share each dequantized A fragment.
void gemm_sk(int64_t mode, int64_t nt, torch::Tensor W, torch::Tensor S, torch::Tensor gs, torch::Tensor items,
             torch::Tensor nitems, torch::Tensor perm, torch::Tensor X, torch::Tensor accb, torch::Tensor inter,
             torch::Tensor cnt, int64_t tiles, int64_t sms) {
#define SK_CASE(MD, N) \
  if (mode == MD && nt == N) return launch_sk<MD, 4, 1, N>(W, S, gs, items, nitems, perm, X, accb, inter, cnt, (int)tiles, (int)sms);
  // (the layer does not use the stream-K kernels: none are instantiated, to keep the compile short)
#undef SK_CASE
  TORCH_CHECK(false, "bad sk config");
}

// out[tok] = sum over local routes k of tw[k] * rmsnorm(y[k] * nw). One CTA per token, 8 features per thread.
// The routing fields and nw are read before waiting for the GEMM (PDL); y is read through L2.
template <typename YT>
__global__ void __launch_bounds__(512) norm_sum_kernel(const YT* __restrict__ y, const float* __restrict__ nw,
                                                       const float* __restrict__ tw, const int* __restrict__ ids,
                                                       __nv_bfloat16* __restrict__ out, float eps, const int* __restrict__ lo_ptr,
                                                       const int* __restrict__ rc, int need, int trig) {
  // trig: the unpooler GEMM after this gets SMs as gemm2's last CTAs retire and streams its first weight stages
  // before its own griddepcontrol.wait
  if (trig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int lo = *lo_ptr;
  const int tok = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  __shared__ float red[8][16];
  const float4 w0 = reinterpret_cast<const float4*>(nw)[tid * 2];
  const float4 w1 = reinterpret_cast<const float4*>(nw)[tid * 2 + 1];
  bool loc[8];
  float sc[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    loc[k] = (unsigned)(ids[tok * 8 + k] - lo) < 32u;
    sc[k] = tw[tok * 8 + k];
  }
  float v[8][8], ss[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    ss[k] = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) v[k][i] = 0.f;
  }
  // Route k's y row: its 8 values for this thread times nw, and their sum of squares.
  auto load_route = [&](int k) {
    float4 a, b;
    if constexpr (sizeof(YT) == 4) {
      const float4* yr = reinterpret_cast<const float4*>(y + (size_t)(tok * 8 + k) * KD) + tid * 2;
      a = __ldcg(yr);
      b = __ldcg(yr + 1);
    } else {
      const uint4 u = __ldcg(reinterpret_cast<const uint4*>(y + (size_t)(tok * 8 + k) * KD) + tid);
      const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
      const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
      const float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
      const float2 p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
      a = make_float4(p0.x, p0.y, p1.x, p1.y);
      b = make_float4(p2.x, p2.y, p3.x, p3.y);
    }
    v[k][0] = a.x * w0.x; v[k][1] = a.y * w0.y; v[k][2] = a.z * w0.z; v[k][3] = a.w * w0.w;
    v[k][4] = b.x * w1.x; v[k][5] = b.y * w1.y; v[k][6] = b.z * w1.z; v[k][7] = b.w * w1.w;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss[k] += v[k][i] * v[k][i];
  };
  if (rc == nullptr) {
    griddep_wait();
#pragma unroll
    for (int k = 0; k < 8; ++k)
      if (loc[k]) load_route(k);
  } else {
    // Each warp reads this token's local routes as they complete (moe 583cb8): lanes 0..7 poll the route
    // counters (complete when all `need` gemm2 CTAs of the item are done), and the warp loads the ready routes,
    // so only the last route's row is read after the last gemm2 CTA.
    unsigned pend = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) pend |= (unsigned)loc[k] << k;
    while (pend) {
      bool ready = false;
      if (lane < 8 && ((pend >> lane) & 1u)) {
        int c;
        asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(c) : "l"(rc + tok * 8 + lane) : "memory");
        ready = c >= need;
      }
      const unsigned rm = __ballot_sync(0xffffffffu, ready);
      __syncwarp();
      if (rm == 0u) {
        __nanosleep(100);
        continue;
      }
      pend &= ~rm;
#pragma unroll
      for (int k = 0; k < 8; ++k)
        if ((rm >> k) & 1u) load_route(k);
    }
  }
#pragma unroll
  for (int k = 0; k < 8; ++k) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss[k] += __shfl_xor_sync(0xffffffffu, ss[k], o);
    if (lane == 0) red[k][warp] = ss[k];
  }
  __syncthreads();
  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (loc[k]) {
      float tot = 0.f;
#pragma unroll
      for (int w = 0; w < 16; ++w) tot += red[k][w];
      const float r = rsqrtf(tot / KD + eps) * sc[k];
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] += v[k][i] * r;
    }
  }
  uint4 o;
  __nv_bfloat162 p[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) p[i] = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
  o.x = *reinterpret_cast<uint32_t*>(&p[0]);
  o.y = *reinterpret_cast<uint32_t*>(&p[1]);
  o.z = *reinterpret_cast<uint32_t*>(&p[2]);
  o.w = *reinterpret_cast<uint32_t*>(&p[3]);
  reinterpret_cast<uint4*>(out + (size_t)tok * KD)[tid] = o;
}

void norm_sum(torch::Tensor y, torch::Tensor nw, torch::Tensor tw, torch::Tensor ids, torch::Tensor out,
              double eps, torch::Tensor lo, torch::Tensor perm, int64_t need, int64_t trig) {
  // need > 0: perm's second half holds route counters that gemm2 completes to `need` (else wait for the grid).
  const int* rc = need > 0 ? perm.data_ptr<int>() + perm.size(0) / 2 : nullptr;
  if (y.scalar_type() == torch::kBFloat16)
    launch_pdl(norm_sum_kernel<__nv_bfloat16>, dim3(out.size(0)), dim3(512), 0,
               reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()), nw.data_ptr<float>(),
               tw.data_ptr<float>(), ids.data_ptr<int>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
               (float)eps, (const int*)lo.data_ptr<int>(), rc, (int)need, (int)trig);
  else
    launch_pdl(norm_sum_kernel<float>, dim3(out.size(0)), dim3(512), 0, (const float*)y.data_ptr<float>(),
               nw.data_ptr<float>(), tw.data_ptr<float>(), ids.data_ptr<int>(),
               reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (float)eps, (const int*)lo.data_ptr<int>(), rc,
               (int)need, (int)trig);
}

void zroute(torch::Tensor rl, torch::Tensor bias, double mult, torch::Tensor ids, torch::Tensor tw, torch::Tensor items,
            torch::Tensor perm, int64_t tt, torch::Tensor lstart, int64_t late, torch::Tensor flags) {
  const int T = (int)rl.size(0);
  TORCH_CHECK(T >= 1 && T <= 32 && rl.size(1) == 256 && tt <= 48 && flags.numel() >= 133, "zroute: unsupported shape");
  launch_pdl(zroute_kernel, dim3(1), dim3(1024), 0, (const float*)rl.data_ptr<float>(), (const float*)bias.data_ptr<float>(),
             (float)mult, ids.data_ptr<int>(), tw.data_ptr<float>(), T, (const int*)lstart.data_ptr<int>(), (int)tt,
             (int)items.size(0), reinterpret_cast<int4*>(items.data_ptr<int>()), perm.data_ptr<int>(), (int)late,
             flags.data_ptr<int>());
}

void route(torch::Tensor ids, torch::Tensor x, torch::Tensor items, torch::Tensor perm, torch::Tensor xp,
           int64_t tt, torch::Tensor lstart, int64_t late) {
  // x == xp: x is already K-permuted, run the routing block only
  const int M = x.data_ptr() == xp.data_ptr() ? 0 : (int)x.size(0);
  launch_pdl(route_kernel, dim3(1 + M), dim3(1024), 0,
             (const int*)ids.data_ptr<int>(), (int)ids.numel(), (const int*)lstart.data_ptr<int>(), (int)tt,
             (int)items.size(0), reinterpret_cast<int4*>(items.data_ptr<int>()), perm.data_ptr<int>(),
             reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<__nv_bfloat16*>(xp.data_ptr()), (int)late);
}
// ---------------- persistent kernel for M <= 8: routing, gemm1 + SwiGLU, gemm2, norm + sum in one launch ----------------
// Weights in a second, tile-contiguous copy: one 16-row tile (all 4096 K) is 32 KB of codes ([kc][512 B], the same
// A-fragment words as above) then 4 KB of scales ([kc][64 B]), so one cp.async.bulk moves one tile.
// One CTA per SM (cooperative launch), three roles:
// - the producer warp routes (every CTA redundantly, deterministically), then its lane 0 bulk-copies x into shared
//   memory and streams the CTA's gemm1 tiles and then its gemm2 tiles through a ring of whole-tile stages from
//   t = 0, never waiting on activations;
// - MK_NCW compute warps: warp w takes k-chunks [MK_KCW w, MK_KCW (w + 1)) of every tile, keeps the item's B
//   fragments in registers and leaves its partial sums in a shared slot;
// - the reducer warp adds a tile's partials and writes its outputs (SwiGLU into inter, or y and the norm's sums
//   of squares), so the compute warps never wait for an epilogue.
// A grid barrier separates gemm1 (inter) from gemm2 (y), and a second one gemm2 from the norm, done by CTA m for
// token m.
#define MK_TILE 36864
// Global bytes per tile: 32 KB of codes, then the scales: the dense 5-bit code (_pack_scales_mk5l: 80 bits per
// compute thread + 8 row-pair bases, 2592 B) or the 8-bit bytes (4 KB). The shared ring keeps MK_TILE slots.
#if WG_S5
#define MK_SB 2592
#else
#define MK_SB 4096
#endif
#define MK_GT (32768 + MK_SB)
// Global tile stride: padded to a multiple of 128 B so every tile starts on an L2 line (the copy stays MK_GT bytes).
#define MK_GS ((MK_GT + 127) & ~127)
#define MK_NCW 8
#define MK_KCW (64 / MK_NCW)
#define MK_NACC 2
#define MK_RS 1       // partial-sum slots
#define MK_SLEEP 0  // grid barrier poll backoff, ns
#define MK_EVF 1    // weights stream with L2 evict_first
#define MK_NWT 64     // most gemm2 tiles a CTA can get (ceil(256 * 32 / 132)), for its slice of 1 + w
#define MK_XROW 8208  // shared bytes per x row: 8 KB + 16 B, so the 8 token rows of a B gather hit distinct banks
#define MK_THREADS (32 * MK_NCW + 64)
// Dense mk 5-bit scale code (moe part's _pack_scales_mk5): thread tid's 80-bit stream S = A | B << 32 | H << 64 (A, B:
// u32 planes 0 and 1, H: u16 plane at byte 2048) holds kc 3 i + r's offsets of rows g / g + 8 at bits 30 i + 5 r /
// 30 i + 15 + 5 r (i < 2), kc 6 + r's at 60 + 5 r / 70 + 5 r. Rebuilt into words with kc 3 i + r at bits 5 r /
// 16 + 5 r of word i. bc: per g, (base(row g) << 4 | base(row g + 8) << 20) + 0x3F803F80, u32 at byte 2560.
__device__ __forceinline__ void mk5_words(const uint8_t* sb, int tid, int g, uint32_t* sw, uint32_t& bc) {
  const uint32_t* s32 = reinterpret_cast<const uint32_t*>(sb);
  const uint32_t A = s32[tid], B = s32[256 + tid];
  const uint32_t H = reinterpret_cast<const uint16_t*>(sb + 2048)[tid];
  bc = s32[640 + g];
  sw[0] = (A & 0x7FFFu) | ((A << 1) & 0x7FFF0000u);
  const uint32_t x1 = __funnelshift_r(A, B, 30);
  sw[1] = (x1 & 0x7FFFu) | ((x1 << 1) & 0x7FFF0000u);
  const uint32_t x2 = __funnelshift_r(B, H, 28);
  sw[2] = (x2 & 0x3FFu) | ((x2 << 6) & 0x03FF0000u);
}
__device__ __forceinline__ void mbar_init(uint32_t a, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t a, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(a), "r"(tx) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t a) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(a) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t par) {
  uint32_t ok;
  do {
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(a), "r"(par) : "memory");
  } while (!ok);
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t mbar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(mbar), "l"(pol) : "memory");
}
__device__ __forceinline__ unsigned long long ld_acquire64(const unsigned long long* p) {
  unsigned long long v;
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];\n" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ int ld_acquire32(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
// Grid barrier on a 64-bit counter that only grows (never reset): every barrier adds exactly n, so the value an
// arrival gets back lies in [k n, (k + 1) n) for the k-th barrier ever, and the barrier is done at (k + 1) n.
// One thread per CTA, all CTAs co-resident (cooperative launch).
// The arrival is a release (cumulative over the CTA's writes, which cons_sync ordered before it) and the polls are
// acquires, so no separate fences.
__device__ __forceinline__ void grid_sync(unsigned long long* bar, unsigned n) {
  unsigned long long v;
  asm volatile("atom.add.release.gpu.global.u64 %0, [%1], 1;\n" : "=l"(v) : "l"(bar) : "memory");
  const unsigned long long target = (v / n + 1) * n;
  while (ld_acquire64(bar) < target) {
    if (MK_SLEEP) __nanosleep(MK_SLEEP);
  }
}
#ifdef MK_DBG
__device__ __forceinline__ long long gtime() {
  long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
#define STAMP(k) if (dbg != nullptr && tid == 0) dbg[blockIdx.x * 8 + (k)] = gtime();
#else
#define STAMP(k)
#endif
// Compute and reducer warps.
__device__ __forceinline__ void cons_sync() { asm volatile("bar.sync 1, %0;\n" :: "n"(32 * MK_NCW + 32) : "memory"); }
__device__ __forceinline__ uint32_t pack2(uint16_t lo, uint16_t hi) { return (uint32_t)lo | ((uint32_t)hi << 16); }
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  return pack2(__bfloat16_as_ushort(__float2bfloat16(lo)), __bfloat16_as_ushort(__float2bfloat16(hi)));
}

// Loads meant to go out before griddepcontrol.wait: as asm volatile, so the compiler cannot sink them past it (plain
// loads through const __restrict__ pointers are moved to their first use, after the wait).
__device__ __forceinline__ float ld_pre(const float* p) {
  float v;
  asm volatile("ld.global.nc.f32 %0, [%1];\n" : "=f"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ float4 ld_pre4(const float* p) {
  float4 v;
  asm volatile("ld.global.nc.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ int ld_pre_i(const int* p) {
  int v;
  asm volatile("ld.global.nc.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}
// PREP: the routing and the pre-expert norm (moe_prep8's work) run in the prologue of every CTA, from the pooler +
// router GEMV's FP32 rows pr: warp m routes token m (each CTA redundantly, deterministically; CTA 0 writes ids), and
// the compute warps build the x rows of the CTA's gemm1 tokens in shared memory while the weight stream starts.
template <int MATH, int STAGES, int PREP>
__global__ void __launch_bounds__(MK_THREADS, 1) mk_kernel(
    const uint8_t* __restrict__ W13, const uint8_t* __restrict__ W2, const float* __restrict__ gs13,
    const float* __restrict__ gs2, int* __restrict__ ids, const float* __restrict__ tw,
    const float* __restrict__ nw, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ inter,
    float* __restrict__ y, float* __restrict__ gss, __nv_bfloat16* __restrict__ out,
    unsigned long long* __restrict__ gbar, int* __restrict__ ecnt, int ec, int M, const int* __restrict__ lstart_ptr,
    float eps, long long* __restrict__ dbg, const float* __restrict__ pr, const float* __restrict__ gain, const float* __restrict__ bias, float mult,
    int fin, const uint8_t* __restrict__ pfu, int pfu_bytes) {
  constexpr int PD = 4096, PE = 256, PLD = PD + 2 * PE;
  const int lstart = PREP == 2 ? ld_pre_i(lstart_ptr) : *lstart_ptr;
  extern __shared__ __align__(128) uint8_t smem[];  // [STAGES][MK_TILE] weight ring, [M][MK_XROW] x
  __shared__ __align__(8) uint64_t full[STAGES], empty[STAGES], rfull[MK_RS], rfree[MK_RS], xbar;
  __shared__ int s_cnt[32], s_start[32], s_perm[64], s_texp[32], s_ids[64], s_E;
  __shared__ __align__(16) float4 red[MK_RS][MK_NCW][32];
  __shared__ float s_nw[MK_NWT][16];  // 1 + w of the features of the CTA's gemm2 tiles
  __shared__ float s_tw[64], s_xss[MK_NCW][8], s_inv[8];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int R = M * 8, G = gridDim.x, b = blockIdx.x;
  const uint32_t sbase = smem_u32(smem);
  constexpr int PRODUCER = MK_NCW + 1, REDUCER = MK_NCW;
  STAMP(0)
  // The pre-expert norm's gain (cold in HBM) is loaded before the wait for pr: after it, the load would queue
  // behind the weight stream's start-up burst, on the critical path to the first tile's math.
  float4 gpre[4];
  if (PREP == 2 && warp < MK_NCW) {
#pragma unroll
    for (int q = 0; q < 4; ++q) gpre[q] = ld_pre4(gain + 4 * (warp * 128 + lane + 32 * q));
  }
  if (PREP) {
    // moe_prep8's routing: sigmoid(mult * (hi + lo)) + bias, biased top-8 (ties to the lower expert), weights
    // renormalized over the unbiased scores. Kept small and rolled: this code runs from a cold instruction cache
    // on the critical path before the weight stream can start.
    // PREP 2: launched programmatically behind the pr GEMV; the bias loads go out before the wait for it.
    float bb[8];
    if (warp < M) {
#pragma unroll
      for (int i = 0; i < 8; ++i) bb[i] = PREP == 2 ? ld_pre(bias + lane + 32 * i) : bias[lane + 32 * i];
    }
    // Behind a runtime condition (M > 0 always holds) the wait is its own block, which ptxas keeps after the loads
    // above; unconditional, it is hoisted to the kernel's first instructions.
    if (PREP == 2 && M > 0) asm volatile("griddepcontrol.wait;\n" ::: "memory");
    // The unpooler GEMV's weights, L2-prefetched while the routing runs and HBM idles before the expert weight
    // stream; the expert weights stream evict_first, so the slice is still in L2 after mk. No evict_last hint: a
    // weight line kept evict_last can outlive the next call's cache flush.
    if (PREP == 2 && pfu_bytes > 0 && tid == MK_THREADS - 1) {
      const int per = ((pfu_bytes / G + 4095) / 4096) * 4096;
      for (int o = b * per; o < min(pfu_bytes, (b + 1) * per); o += 16384) {
        const int n = min(16384, min(pfu_bytes, (b + 1) * per) - o);
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" :: "l"(pfu + o), "r"(n) : "memory");
      }
    }
    if (warp < M) {
      const float* row = pr + (size_t)warp * PLD + PD;
      float sc[8];
      unsigned key[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int e = lane + 32 * i;
        sc[i] = __fdividef(1.f, 1.f + __expf(-(row[e] + row[PE + e]) * mult));
        const unsigned u = __float_as_uint(sc[i] + bb[i]);
        key[i] = (((u & 0x80000000u) ? ~u : (u | 0x80000000u)) & 0xFFFFFF00u) | (255u - e);
      }
      float mysum = 0.f;
#pragma unroll 1
      for (int k = 0; k < 8; ++k) {
        unsigned m = key[0];
#pragma unroll
        for (int i = 1; i < 8; ++i) m = max(m, key[i]);
        const unsigned wm = __reduce_max_sync(0xffffffffu, m);
        const int be = 255 - (int)(wm & 0xFFu);
        // Keys are unique (the low byte is the expert), so the winner is the one key equal to wm: selects on every
        // element keep key[] and sc[] in registers (an index by be >> 5 put them on the stack).
        float sv = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const bool hit = key[i] == wm;
          sv = hit ? sc[i] : sv;
          key[i] = hit ? 0u : key[i];
        }
        mysum += sv;  // + 0 on every lane but the winner's
        if (lane == (be & 31)) s_tw[warp * 8 + k] = sv;
        if (lane == k) s_ids[warp * 8 + k] = be;
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) mysum += __shfl_xor_sync(0xffffffffu, mysum, o);
      __syncwarp();
      if (lane < 8) {
        s_tw[warp * 8 + lane] = s_tw[warp * 8 + lane] / (mysum + 1e-15f);
        if (b == 0) {
          ids[warp * 8 + lane] = s_ids[warp * 8 + lane];
          if (!fin) const_cast<float*>(tw)[warp * 8 + lane] = s_tw[warp * 8 + lane];
        }
      }
    }
    __syncthreads();
  }

  if (warp == PRODUCER) {
    // Routing. Route r = lane (and lane + 32): expert e, its position = start[e] + rank of r among e's routes.
    int e0 = 32, e1 = 32;
    if (lane < R) {
      if (!PREP) s_ids[lane] = ids[lane];
      const unsigned e = (unsigned)(s_ids[lane] - lstart);
      if (e < 32u) e0 = e;
    }
    if (lane + 32 < R) {
      if (!PREP) s_ids[lane + 32] = ids[lane + 32];
      const unsigned e = (unsigned)(s_ids[lane + 32] - lstart);
      if (e < 32u) e1 = e;
    }
    const unsigned m0 = __match_any_sync(0xffffffffu, e0), m1 = __match_any_sync(0xffffffffu, e1);
    const unsigned lt = (1u << lane) - 1u;
    s_cnt[lane] = 0;
    __syncwarp();
    if (e0 < 32 && (m0 & lt) == 0) s_cnt[e0] = __popc(m0);
    __syncwarp();
    const int rank0 = __popc(m0 & lt);
    const int rank1 = (e1 < 32) ? s_cnt[e1] + __popc(m1 & lt) : 0;
    __syncwarp();
    if (e1 < 32 && (m1 & lt) == 0) s_cnt[e1] += __popc(m1);
    __syncwarp();
    const int c = s_cnt[lane];
    int sc = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, sc, o);
      if (lane >= o) sc += v;
    }
    sc -= c;
    s_start[lane] = sc;
    const unsigned tm = __ballot_sync(0xffffffffu, c > 0);
    if (c > 0) s_texp[__popc(tm & lt)] = lane;
    if (lane == 0) s_E = __popc(tm);
    __syncwarp();
    if (e0 < 32) s_perm[s_start[e0] + rank0] = lane;
    if (e1 < 32) s_perm[s_start[e1] + rank1] = lane + 32;
    if (lane == 0) {
      for (int s = 0; s < STAGES; ++s) { mbar_init(smem_u32(&full[s]), 1); mbar_init(smem_u32(&empty[s]), MK_NCW); }
      for (int s = 0; s < MK_RS; ++s) { mbar_init(smem_u32(&rfull[s]), MK_NCW); mbar_init(smem_u32(&rfree[s]), 1); }
      mbar_init(smem_u32(&xbar), 1);
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
  }
  __syncthreads();
  STAMP(1)
  const int E = s_E;
  const int n1 = 512 * E, n2 = 256 * E;
  // 32-bit (n1 (b + 1) <= 512 * 32 * 132): a 64-bit division is a called subroutine, on the critical path.
  const unsigned UG = G;
  const int a1 = (int)((unsigned)(n1 * b) / UG), z1 = (int)((unsigned)(n1 * (b + 1)) / UG);
  const int a2 = (int)((unsigned)(n2 * b) / UG), z2 = (int)((unsigned)(n2 * (b + 1)) / UG);
  const uint32_t xbase = sbase + STAGES * MK_TILE;

  if (warp == PRODUCER) {
    if (lane == 0) {
      uint64_t pol_w, pol_x;
      if (MK_EVF) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol_w));
      else asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;\n" : "=l"(pol_w));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol_x));
      // x first: the B fragments are on the critical path, and a copy queued behind the weight burst waits for it.
      // Only the rows of tokens routed to this CTA's gemm1 experts (usually 1 or 2 experts).
      unsigned tmask = 0;
      if (!PREP) {
        if (z1 > a1)
          for (int ei = a1 >> 9; ei <= (z1 - 1) >> 9; ++ei) {
            const int e = s_texp[ei];
            for (int p = s_start[e]; p < s_start[e] + s_cnt[e]; ++p) tmask |= 1u << (s_perm[p] >> 3);
          }
        mbar_expect_tx(smem_u32(&xbar), __popc(tmask) * KD * 2);
        for (int m = 0; m < M; ++m)
          if ((tmask >> m) & 1) bulk_g2s(xbase + m * MK_XROW, x + (size_t)m * KD, KD * 2, smem_u32(&xbar), pol_x);
      }
      const int tot = (z1 - a1) + (z2 - a2);
      for (int i = 0; i < tot; ++i) {
        const int slot = i % STAGES, k = i / STAGES;
        if (k > 0) mbar_wait(smem_u32(&empty[slot]), (k - 1) & 1);
        // The second and third tiles go out only once the one before has landed: the start-up burst (3 tiles x every
        // SM) is served interleaved, so holding tiles back lands every CTA's first tile sooner and starts the math earlier.
        if (i == 2) mbar_wait(smem_u32(&full[i - 1 - (M == 1)]), 0);
        else if (i == 1 && M > 1) mbar_wait(smem_u32(&full[0]), 0);
        const uint8_t* src;
        if (i < z1 - a1) {
          const int u = a1 + i;
          src = W13 + ((size_t)s_texp[u >> 9] * 512 + (u & 511)) * MK_GS;
        } else {
          const int u = a2 + i - (z1 - a1);
          src = W2 + ((size_t)s_texp[u >> 8] * 256 + (u & 255)) * MK_GS;
        }
        mbar_expect_tx(smem_u32(&full[slot]), MK_GT);
        bulk_g2s(sbase + slot * MK_TILE, src, MK_GT, smem_u32(&full[slot]), pol_w);
      }
    }
    return;
  }

  const int g = lane >> 2, t = lane & 3;
  if (ec) {
    // The CTA with an expert's first gemm1 tile zeroes its routes' sums, ordered before gemm2's adds by its
    // release on the expert's counter.
    // (A CTA has at most 124 tiles, so at most one expert starts in [a1, z1).)
    const int ei = (a1 & 511) == 0 ? a1 >> 9 : (z1 - 1) >> 9;
    if (tid < 8 && z1 > a1 && ei * 512 >= a1) {
      const int e = s_texp[ei];
      if (tid < s_cnt[e]) gss[s_perm[s_start[e] + tid]] = 0.f;
    }
  } else if (b == 0 && tid < R) gss[tid] = 0.f;  // ordered before gemm2's adds by the first grid barrier
  if ((b >> 4) < M && tid == 0) asm volatile("prefetch.global.L2 [%0];\n" :: "l"(tw + (b >> 4) * 8));

  if (warp == REDUCER) {
    // The 1 + w of this CTA's gemm2 tiles, read at the start so the cold misses overlap gemm1.
    for (int j = lane; j < (z2 - a2) * 16; j += 32) s_nw[j >> 4][j & 15] = nw[16 * ((a2 + (j >> 4)) & 255) + (j & 15)];
    __syncwarp();
    const int ntot = (z1 - a1) + (z2 - a2);
    int i = 0;
#pragma unroll 1
    for (int phase = 0; phase < 2; ++phase) {
      const int ua = phase ? a2 : a1, uz = phase ? z2 : z1, sh = phase ? 8 : 9;
#pragma unroll 1
      for (int u = ua; u < uz; ++u, ++i) {
        const int ei = u >> sh, T = u & ((1 << sh) - 1);
        const int e = s_texp[ei], p0 = s_start[e], ntok = s_cnt[e];
        const float gs = phase ? gs2[e] : gs13[e];
        const int rs = i % MK_RS;
        if (!MATH) continue;
        // Named barriers for the partial handoff (MK_RS == 1): bar.sync parks the warp without issuing.
        asm volatile("bar.sync 6, %0;\n" :: "n"(32 * MK_NCW + 32) : "memory");
        float v[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int w = 0; w < MK_NCW; ++w) {
          const float4 r = red[rs][w][lane];
          v[0] += r.x; v[1] += r.y; v[2] += r.z; v[3] += r.w;
        }
        if (i + 1 < ntot) asm volatile("bar.arrive 5, %0;\n" :: "n"(32 * MK_NCW + 32) : "memory");
        if (phase == 0) {
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int n = 2 * t + hh;
            if (n < ntok) {
              const float gx = PREP ? gs * s_inv[s_perm[p0 + n] >> 3] : gs;
              const float gt = v[hh] * gx, up = v[2 + hh] * gx;
              inter[(size_t)(p0 + n) * KD + 8 * T + g] = __float2bfloat16(__fdividef(gt, 1.f + __expf(-gt)) * up);
            }
          }
        } else {
          const float w0 = s_nw[u - a2][g], w1 = s_nw[u - a2][g + 8];
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int n = 2 * t + hh;
            const float y0 = v[hh] * gs, y1 = v[2 + hh] * gs;
            float z = (y0 * w0) * (y0 * w0) + (y1 * w1) * (y1 * w1);
            z += __shfl_xor_sync(0xffffffffu, z, 4);
            z += __shfl_xor_sync(0xffffffffu, z, 8);
            z += __shfl_xor_sync(0xffffffffu, z, 16);
            if (n < ntok) {
              const int r = s_perm[p0 + n];
              float* yr = y + (size_t)r * KD + 16 * T + g;
              yr[0] = y0;
              yr[8] = y1;
              if (g == 0) atomicAdd(gss + r, z);
            }
          }
        }
      }
      cons_sync();
      cons_sync();
      // fin 0: the unpooler GEMV may launch now and stream its weights beside gemm2 (it waits for this grid).
      if (PREP == 2 && !fin) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    }
  } else {
    // Compute warps.
    if (PREP) {
      // The pre-expert norm's numerator (pooler row x gain, to BF16) of the tokens routed to this CTA's gemm1
      // experts, straight into the shared x rows (warp w takes features [512 w, 512 w + 512)); gemm1 is linear in x,
      // so the reducer applies the per-token 1 / rms (s_inv) to its outputs instead. One pass over pr.
      unsigned tmask = 0;
      if (z1 > a1)
        for (int ei = a1 >> 9; ei <= (z1 - 1) >> 9; ++ei) {
          const int e = s_texp[ei];
          for (int p = s_start[e]; p < s_start[e] + s_cnt[e]; ++p) tmask |= 1u << (s_perm[p] >> 3);
        }
      float4 gi[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) gi[q] = PREP == 2 ? gpre[q] : reinterpret_cast<const float4*>(gain)[warp * 128 + lane + 32 * q];
      if (lane < 8) s_xss[warp][lane] = 0.f;
      __syncwarp();
      // Rolled over the CTA's tokens, two per step (code size: cold instruction cache).
#pragma unroll 1
      for (unsigned tm = tmask; tm; ) {
        const int m0 = __ffs(tm) - 1;
        tm &= tm - 1;
        const int m1 = tm ? __ffs(tm) - 1 : m0;
        if (tm) tm &= tm - 1;
        float4 p[2][4];
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int q = 0; q < 4; ++q)
            p[h][q] = *reinterpret_cast<const float4*>(pr + (size_t)(h ? m1 : m0) * PLD + 4 * (warp * 128 + lane + 32 * q));
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int m = h ? m1 : m0;
          float ss = 0.f;
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            ss += p[h][q].x * p[h][q].x + p[h][q].y * p[h][q].y + p[h][q].z * p[h][q].z + p[h][q].w * p[h][q].w;
            *reinterpret_cast<uint2*>(smem + STAGES * MK_TILE + m * MK_XROW + 8 * (warp * 128 + lane + 32 * q)) =
                make_uint2(pack_bf16(p[h][q].x * gi[q].x, p[h][q].y * gi[q].y),
                           pack_bf16(p[h][q].z * gi[q].z, p[h][q].w * gi[q].w));
          }
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
          if (lane == 0) s_xss[warp][m] = ss;  // m1 == m0 rewrites the same value
        }
      }
      asm volatile("bar.sync 2, %0;\n" :: "n"(32 * MK_NCW) : "memory");
      if (warp == 0 && lane < 8) {
        float tot = 0.f;
#pragma unroll
        for (int w = 0; w < MK_NCW; ++w) tot += s_xss[w][lane];
        s_inv[lane] = rsqrtf(tot * (1.f / PD) + 1e-5f);
      }
      asm volatile("bar.sync 2, %0;\n" :: "n"(32 * MK_NCW) : "memory");
    }
    const MulK mk(M);
    int i = 0;
    bool xready = PREP;
    uint4 bq[MK_KCW][2];
#pragma unroll 1
    for (int phase = 0; phase < 2; ++phase) {
      const int ua = phase ? a2 : a1, uz = phase ? z2 : z1, sh = phase ? 8 : 9;
      int cur = -1;
#pragma unroll 1
      for (int u = ua; u < uz; ++u, ++i) {
        const int ei = u >> sh;
        if (ei != cur && MATH) {
          cur = ei;
          const int e = s_texp[ei], p0 = s_start[e], ntok = s_cnt[e];
          if (phase == 0 && !xready) { mbar_wait(smem_u32(&xbar), 0); xready = true; }
          if (phase == 1 && ec) {
            // The expert's 512 gemm1 tiles are done (their inter rows written).
            if (tid == 0)
              while (ld_acquire32(ecnt + ei) < 512) {
              }
            asm volatile("bar.sync 2, %0;\n" :: "n"(32 * MK_NCW) : "memory");
          }
          if (g < ntok) {
            if (phase == 0) {
              // B fragments: in the kpos_wg K order lane t's 16 values of a 64-chunk are features 16 t .. 16 t + 15.
              const uint16_t* xr = reinterpret_cast<const uint16_t*>(smem + STAGES * MK_TILE + (s_perm[p0 + g] >> 3) * MK_XROW);
#pragma unroll
              for (int kc = 0; kc < MK_KCW; ++kc) {
                const uint4* xs = reinterpret_cast<const uint4*>(xr + (warp * MK_KCW + kc) * 64 + 16 * t);
                bq[kc][0] = xs[0];
                bq[kc][1] = xs[1];
              }
            } else {
              const uint4* ir = reinterpret_cast<const uint4*>(inter + (size_t)(p0 + g) * KD + warp * (MK_KCW * 64) + t * 16);
#pragma unroll
              for (int kc = 0; kc < MK_KCW; ++kc) {
                bq[kc][0] = __ldcg(ir + kc * 8);
                bq[kc][1] = __ldcg(ir + kc * 8 + 1);
              }
            }
          } else {
#pragma unroll
            for (int kc = 0; kc < MK_KCW; ++kc) bq[kc][0] = bq[kc][1] = make_uint4(0, 0, 0, 0);
          }
        }
        const int slot = i % STAGES;
        mbar_wait(smem_u32(&full[slot]), (i / STAGES) & 1);
        if (i == 0) { STAMP(2) }
        float acc[MK_NACC][4];  // independent accumulators shorten the mma dependency chain
#pragma unroll
        for (int j = 0; j < MK_NACC; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
        if (MATH) {
          const uint8_t* st = smem + slot * MK_TILE;
#if WG_S5
          // 5-bit code: kc 3 i + r is the pair at bits 5 r / 16 + 5 r of word i, plus the row pair's base bc.
          uint32_t sw[3], bc;
          mk5_words(st + 32768, tid, g, sw, bc);
#else
          // This lane's scales of the warp's 8 k-chunks (_pack_scales_mk2): [kc][row g / g + 8], one block each.
          const uint4 s4 = *reinterpret_cast<const uint4*>(st + 32768 + tid * 16);
          const uint32_t sw[4] = {s4.x, s4.y, s4.z, s4.w};
#endif
#pragma unroll
          for (int kc = 0; kc < MK_KCW; ++kc) {
            const int kk = warp * MK_KCW + kc;
            const uint4 q = *reinterpret_cast<const uint4*>(st + kk * 512 + lane * 16);
#if WG_S5
            const uint32_t w5 = sw[kc / 3];
            const uint32_t sp = kc % 3 == 0 ? (w5 & 0x001F001Fu) * mk.m16 + bc
                              : kc % 3 == 1 ? ((w5 & 0x03E003E0u) >> 1) + bc : ((w5 & 0x7C007C00u) >> 6) + bc;
#else
            const uint32_t sp = scale_pair(prmt(sw[kc >> 1], 0x4140 + (kc & 1) * 0x0202), mk);
#endif
            uint32_t a[4];
            dequant_gh(q.x, sp, a, mk);
            mma16816(acc[0], a, bq[kc][0].x, bq[kc][0].y);
            dequant_gh(q.y, sp, a, mk);
            mma16816(acc[1 % MK_NACC], a, bq[kc][0].z, bq[kc][0].w);
            dequant_gh(q.z, sp, a, mk);
            mma16816(acc[2 % MK_NACC], a, bq[kc][1].x, bq[kc][1].y);
            dequant_gh(q.w, sp, a, mk);
            mma16816(acc[3 % MK_NACC], a, bq[kc][1].z, bq[kc][1].w);
          }
        }
#pragma unroll
        for (int j = 1; j < MK_NACC; ++j)
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[0][c] += acc[j][c];
        __syncwarp();
        if (lane == 0) mbar_arrive(smem_u32(&empty[slot]));
        if (MATH) {
          const int rs = i % MK_RS;
          if (i > 0) asm volatile("bar.sync 5, %0;\n" :: "n"(32 * MK_NCW + 32) : "memory");
          red[rs][warp][lane] = make_float4(acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
          asm volatile("bar.arrive 6, %0;\n" :: "n"(32 * MK_NCW + 32) : "memory");
        }
      }
      STAMP(3 + 2 * phase)
      cons_sync();  // the reducer has finished this phase's tiles
      if (phase == 0 && ec) {
        // Release this CTA's tiles of each expert on its counter (the CTA's ranges span at most two experts).
        if (tid == 0 && z1 > a1)
          for (int ei = a1 >> 9; ei <= (z1 - 1) >> 9; ++ei) {
            const int n = min(z1, (ei + 1) * 512) - max(a1, ei * 512);
            asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" :: "l"(ecnt + ei), "r"(n) : "memory");
          }
      } else if (tid == 0 && (fin || phase == 0)) {
        grid_sync(gbar, G);
        // Every poll of the expert counters is before the last barrier: reset them for the next call.
        if (phase == 1 && ec && b == 0)
          for (int ei = 0; ei < 32; ++ei) ecnt[ei] = 0;
      }
      cons_sync();
      if (PREP == 2 && !fin) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
      STAMP(4 + 2 * phase)
    }
  }

  // PREP 2: both grid barriers are behind every CTA, so the unpooler GEMV may launch now and stream its weights
  // beside the norm (it waits for this grid before it reads the output).
  if (PREP == 2) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  // fin 0: no final barrier, and the unpooler GEMV does the norm + weighted sum (dgemv_norm) and resets ecnt.
  if (!fin) return;
  // Norm + weighted sum: CTA 16 m + p does features [256 p, 256 p + 256) of token m, 4 per thread, so every load
  // it needs (sums of squares, y, weights) goes out at once.
  const int m = b >> 4, f4 = (b & 15) * 64 + tid;
  if (m >= M || tid >= 64) return;
  float4 a[8];
  float sc[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int r = m * 8 + k;
    a[k] = make_float4(0.f, 0.f, 0.f, 0.f);
    sc[k] = 0.f;
    if ((unsigned)(s_ids[r] - lstart) < 32u && MATH) {
      a[k] = __ldcg(reinterpret_cast<const float4*>(y + (size_t)r * KD) + f4);
      sc[k] = rsqrtf(__ldcg(gss + r) / KD + eps) * (PREP ? s_tw[r] : tw[r]);
    }
  }
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    acc.x += a[k].x * sc[k]; acc.y += a[k].y * sc[k]; acc.z += a[k].z * sc[k]; acc.w += a[k].w * sc[k];
  }
  const float4 w = reinterpret_cast<const float4*>(nw)[f4];
  reinterpret_cast<uint2*>(out + (size_t)m * KD)[f4] =
      make_uint2(pack_bf16(acc.x * w.x, acc.y * w.y), pack_bf16(acc.z * w.z, acc.w * w.w));
  STAMP(7)
}

template <int MATH, int STAGES, int PREP>
static void launch_mk(torch::Tensor W13, torch::Tensor W2, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor ids,
                      torch::Tensor tw, torch::Tensor nw, torch::Tensor x, torch::Tensor inter, torch::Tensor y,
                      torch::Tensor gss, torch::Tensor out, torch::Tensor gbar, torch::Tensor ecnt, int ec, const int* lstart,
                      float eps, int sms,
                      torch::Tensor pr, torch::Tensor gain, torch::Tensor bias, float mult, int fin,
                      const uint8_t* pfu, int pfu_bytes) {
  const int M = x.size(0);
  constexpr int XR = STAGES >= 5 ? 4 : 8;  // most x rows that fit beside the ring
  TORCH_CHECK(M <= XR && sms >= 16 * M && (256 * 32 + sms - 1) / sms <= MK_NWT, "mk kernel: unsupported shape");
  constexpr int SMEM_MAX = STAGES * MK_TILE + XR * MK_XROW;
  const int smem = STAGES * MK_TILE + M * MK_XROW;
  auto kern = mk_kernel<MATH, STAGES, PREP>;
  TORCH_CHECK(fin || (PREP == 2 && ec), "mk kernel: fin 0 needs PREP 2 and expert counters");
  TORCH_CHECK(!PREP || (pr.size(0) == M && pr.size(1) == 4096 + 512 && pr.stride(0) == pr.size(1)));
  static bool init = false;
  if (!init) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_MAX); init = true; }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(sms);
  cfg.blockDim = dim3(MK_THREADS);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  if (PREP == 2) {
    // Programmatic launch behind the pr GEMV instead of a cooperative one: one CTA per SM (shared memory) and
    // nothing ahead of it waits on it, so every CTA becomes resident as the GEMV's blocks retire.
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
  } else {
    attr[0].id = cudaLaunchAttributeCooperative;
    attr[0].val.cooperative = 1;
  }
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)W13.data_ptr<uint8_t>(), (const uint8_t*)W2.data_ptr<uint8_t>(),
                     (const float*)gs13.data_ptr<float>(), (const float*)gs2.data_ptr<float>(),
                     ids.data_ptr<int>(), (const float*)tw.data_ptr<float>(),
                     (const float*)nw.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                     reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()), y.data_ptr<float>(), gss.data_ptr<float>(),
                     reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                     reinterpret_cast<unsigned long long*>(gbar.data_ptr<int64_t>()), ecnt.data_ptr<int>(), ec, M, lstart, eps,
                     gbar.numel() > 8 ? reinterpret_cast<long long*>(gbar.data_ptr<int64_t>()) + 8 : nullptr,
                     PREP ? (const float*)pr.data_ptr<float>() : nullptr,
                     PREP ? (const float*)gain.data_ptr<float>() : nullptr,
                     PREP ? (const float*)bias.data_ptr<float>() : nullptr, mult, fin, pfu, pfu_bytes);
}

void mk_run(int64_t math, int64_t stages, torch::Tensor W13, torch::Tensor W2, torch::Tensor gs13, torch::Tensor gs2,
            torch::Tensor ids, torch::Tensor tw, torch::Tensor nw, torch::Tensor x, torch::Tensor inter,
            torch::Tensor y, torch::Tensor gss, torch::Tensor out, torch::Tensor gbar, torch::Tensor ecnt, int64_t ec,
            torch::Tensor lstart, double eps, int64_t sms, torch::Tensor pr, torch::Tensor gain, torch::Tensor bias, double mult, int64_t prep,
            int64_t fin, torch::Tensor pfu, int64_t pfu_bytes) {
#define MKL(MT, SG, PP) \
  if (math == MT && stages == SG && prep == PP) return launch_mk<MT, SG, PP>(W13, W2, gs13, gs2, ids, tw, nw, x, inter, y, gss, out, gbar, ecnt, (int)ec, (const int*)lstart.data_ptr<int>(), (float)eps, (int)sms, pr, gain, bias, (float)mult, (int)fin, (const uint8_t*)pfu.data_ptr(), (int)pfu_bytes);
  MKL(1, 3, 0)
  MKL(1, 3, 1)
  MKL(1, 3, 2)
#undef MKL
  TORCH_CHECK(false, "bad mk config");
}

"""


MB2_CPP = r"""
void mk_run(int64_t math, int64_t stages, torch::Tensor W13, torch::Tensor W2, torch::Tensor gs13, torch::Tensor gs2,
            torch::Tensor ids, torch::Tensor tw, torch::Tensor nw, torch::Tensor x, torch::Tensor inter,
            torch::Tensor y, torch::Tensor gss, torch::Tensor out, torch::Tensor gbar, torch::Tensor ecnt, int64_t ec,
            torch::Tensor lstart, double eps, int64_t sms, torch::Tensor pr, torch::Tensor gain, torch::Tensor bias, double mult, int64_t prep,
            int64_t fin, torch::Tensor pfu, int64_t pfu_bytes);
void route(torch::Tensor ids, torch::Tensor x, torch::Tensor items, torch::Tensor perm, torch::Tensor xp,
           int64_t tt, torch::Tensor lstart, int64_t late);
void zroute(torch::Tensor rl, torch::Tensor bias, double mult, torch::Tensor ids, torch::Tensor tw, torch::Tensor items,
            torch::Tensor perm, int64_t tt, torch::Tensor lstart, int64_t late, torch::Tensor flags);
void route_sk(torch::Tensor ids, torch::Tensor x, torch::Tensor items, torch::Tensor nitems, torch::Tensor perm,
              torch::Tensor xf, torch::Tensor h, torch::Tensor y, torch::Tensor cnt, int64_t tt, torch::Tensor lstart);
void gemm_sk(int64_t mode, int64_t nt, torch::Tensor W, torch::Tensor S, torch::Tensor gs, torch::Tensor items,
             torch::Tensor nitems, torch::Tensor perm, torch::Tensor X, torch::Tensor accb, torch::Tensor inter,
             torch::Tensor cnt, int64_t tiles, int64_t sms);
void gemm_wg(int64_t mode, int64_t tt, int64_t stages, int64_t ks, torch::Tensor W, torch::Tensor S,
             torch::Tensor gs, torch::Tensor items, torch::Tensor perm, torch::Tensor X, torch::Tensor out,
             int64_t tiles, torch::Tensor yz, int64_t y0, int64_t rows, torch::Tensor plh);
void gemm_wgn(int64_t mode, int64_t tt, int64_t stages, int64_t ks, torch::Tensor W, torch::Tensor S,
              torch::Tensor gs, torch::Tensor items, torch::Tensor perm, torch::Tensor X, torch::Tensor out,
              int64_t tiles, torch::Tensor yz, int64_t y0, int64_t rows, torch::Tensor plh, torch::Tensor ns);
void gemm_wgz(int64_t mode, int64_t tt, int64_t stages, int64_t ks, torch::Tensor W, torch::Tensor S,
              torch::Tensor gs, torch::Tensor items, torch::Tensor perm, torch::Tensor X, torch::Tensor out,
              int64_t tiles, torch::Tensor yz, int64_t y0, int64_t rows, torch::Tensor plh, torch::Tensor ns,
              torch::Tensor flags);
void norm_sum(torch::Tensor y, torch::Tensor nw, torch::Tensor tw, torch::Tensor ids, torch::Tensor out,
              double eps, torch::Tensor lo, torch::Tensor perm, int64_t need, int64_t trig);
void pl_chain(torch::Tensor buf, torch::Tensor offs, int64_t nblocks, int64_t nchains, int64_t n, torch::Tensor cyc,
              torch::Tensor sm);
"""



MB2_NMMA, MB2_WAIT0, MB2_MINB = 8, 1, 1
# wg_gemm with two warpgroups (G2, 256 threads) for gemm1 / gemm2, by item tokens: stages + 16 selects it
MB2_G2MINB = 3
MB2_G2 = {}
# gemm1 configs (item tokens, stages + 16 G2) with an EARLY instance
MB2_EARLY = {(16, 4), (24, 4)}  # (no G2: the e1 lineage's d32 fault was in G2 / EARLY, board 3180)
# WIDE (moe 70409e7b1dc6): above 64 tokens an expert's tokens split evenly into items of up to WIDE tokens (one
# weight pass per expert up to WIDE tokens); items over 48 tokens run a 2-stage ring in the TT48 shared memory.
# WIDE_MINB: its launch-bounds min blocks. FINE: wgmma items of at least FINE tokens issue one wgmma group per
# (k-group, M tile) with one group in flight.
MB2_WIDE, MB2_WIDE_MINB, MB2_FINE = 104, 3, 56
MB2_SRC = MB2_SRC.replace("@@WIDE@@", str(MB2_WIDE)).replace("@@WIDE_MINB@@", str(MB2_WIDE_MINB)).replace(
    "@@FINE@@", str(MB2_FINE))
MB2_SRC = MB2_SRC.replace("@@WGMMA_DEFS@@", _wgmma_defs_mb(MB2_WIDE)).replace("@@NMMA@@", str(MB2_NMMA)).replace(
    "@@WAIT0@@", str(MB2_WAIT0)).replace("@@MINB@@", str(MB2_MINB)).replace("@@G2MINB@@", str(MB2_G2MINB))
_MB2 = {}
# The wg scale layout of the last _mb2_bank(): 5-bit code (_pack_scales_wg5) or, when a row's scales do not fit it,
# the 8-bit bytes (_pack_scales_wg2) with an extension built for them (moe 422c28b78eac).
_MB2_S5 = True


def _mb2():
    if _MB2_S5 not in _MB2:
        with _build_lock("mb2"):
            if _MB2_S5 not in _MB2:
                _MB2[_MB2_S5] = load_inline(name="muse_layer_mb2_coal1l_l12nw_w1s5_mk5a_h8_stwnz5" + ("" if _MB2_S5 else "_s8"),
                                            cpp_sources=MB2_CPP, cuda_sources=MB2_SRC,
                                            functions=["route", "zroute", "route_sk", "gemm_sk", "gemm_wg", "gemm_wgn", "gemm_wgz", "norm_sum", "mk_run", "pl_chain"],
                                            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a",
                                                               "-DWG_S5=%d" % int(_MB2_S5)], verbose=False)
    return _MB2[_MB2_S5]


def _pack_codes_mb2(w, korig):
    """moe_best's _pack_codes (8-tile groups): uint8 [R, K/2] packed E2M1 -> [R/16, K/64, 32, 16], a bit
    permutation."""
    rows, k = w.shape[0], w.shape[1] * 2
    codes = torch.stack((w & 15, w >> 4), dim=-1).view(rows, k)[:, korig]
    a = codes.view(rows // 16, 2, 8, k // 64, 4, 2, 4, 2)
    p = a.permute(0, 3, 2, 6, 4, 7, 5, 1).reshape(rows // 16, k // 64, 32, 4, 8)
    p = p.to(torch.int64)
    out = torch.zeros(p.shape[:-1], dtype=torch.int64, device=p.device)
    for n in range(8):
        i, h = n % 4, n // 4
        for b in range(4):
            tgt = (6, 7, 8, 15)[b] + 16 * h
            out |= ((p[..., n] >> b) & 1) << _code_src(i, tgt)
    by = torch.stack([(out >> (8 * j)) & 255 for j in range(4)], dim=-1).to(torch.uint8)
    by = by.reshape(rows // 128, 8, k // 64, 512).permute(0, 2, 1, 3)
    return by.reshape(rows // 16, k // 64, 32, 16).contiguous()


def _pack_scales_mb2(sf):
    """moe_best's _pack_scales (8-tile groups): E4M3 [R, K/16] -> E5M3 uint8 [R/16, K/64, 64], bit-exact."""
    rows, nb = sf.shape
    b = sf.view(torch.uint8)
    b = torch.where(b == 0x80, torch.zeros_like(b), b)
    if bool(((b & 0x80) != 0).any()) or bool(((b & 0x7F) == 0x7F).any()):
        raise ValueError("negative or NaN NVFP4 block scales are not supported")
    v = b.view(torch.float8_e4m3fn).float() * (2.0 ** -110)
    s16 = v.to(torch.bfloat16).view(torch.int16).int()
    assert bool(((s16 & 15) == 0).all()) and bool((s16 < 4096).all())
    e5 = (s16 >> 4).to(torch.uint8)
    a = e5.view(rows // 16, 2, 8, nb // 4, 4)
    a = a.permute(0, 3, 2, 1, 4).reshape(rows // 128, 8, nb // 4, 64).permute(0, 2, 1, 3)
    return a.reshape(rows // 16, nb // 4, 64).contiguous()


def _korig_wg2(k, device):
    """moe part c777c03eeb24's K order (kpos_wg): position 16 j + 8 kh + 2 t + kl of each 64-chunk holds feature
    16 t + 4 j + 2 kh + kl, so an A-fragment lane's 16 K positions per row are one NVFP4 block."""
    p = torch.arange(k, device=device)
    c, r = p // 64, p % 64
    j, kh, t, kl = r // 16, (r // 8) % 2, (r // 2) % 4, r % 2
    return c * 64 + 16 * t + 4 * j + 2 * kh + kl


def _pack_scales_wg2(sf):
    """float8_e4m3fn [R, K/16] (rows in tile order) -> E5M3 uint8 [R/128 * K/128 * 1024] for wg_main:
    [group of 8 tiles][k-step][warp][lane g * 4 + t][kgl][mt][rh], the byte of row 16 (2 warp + mt) + 8 rh + g,
    block 8 k-step + 4 kgl + t."""
    rows, nb = sf.shape
    e5 = _pack_scales_mb2(sf).view(rows // 128, nb // 4, 8, 8, 2, 4)  # group, kc, tile, g, rh, blk
    a = e5.view(rows // 128, nb // 8, 2, 4, 2, 8, 2, 4)  # group, ks, kgl, warp, mt, g, rh, t
    return a.permute(0, 1, 3, 5, 7, 2, 4, 6).reshape(-1).contiguous()


def _pack_scales_wg5(sf):
    """float8_e4m3fn [R, K/16] (rows in tile order) -> the wg 5-bit scale code (see wg_sp5), or None when some row's
    nonzero E5M3 bytes span more than 32 values. Per group of 128 rows: [thread][mt] uint32 bc (1 KB), then per
    k-step 128 uint32 words w and 128 bytes h. Offsets are from the row's smallest nonzero byte; zero bytes (blocks
    whose codes _zero_dead_blocks_mk zeroed) get offset 0. Lossless: wg_sp5 rebuilds scale_pair of every nonzero
    byte (moe 422c28b78eac)."""
    rows, nb = sf.shape
    e5 = _pack_scales_mb2(sf).view(rows // 128, nb // 4, 8, 8, 2, 4)  # group, kc, tile, g, rh, blk
    e5 = e5.permute(0, 2, 4, 3, 1, 5).reshape(rows, nb).to(torch.int64)  # back to [row][block]
    nz = e5 != 0
    base = torch.where(nz, e5, torch.full_like(e5, 255)).amin(dim=1)
    base = torch.where(nz.any(dim=1), base, torch.zeros_like(base))
    off = torch.where(nz, e5 - base[:, None], torch.zeros_like(e5))
    if int(off.max()) > 31:
        return None
    g_, nks = rows // 128, nb // 8
    o = off.view(g_, 4, 2, 2, 8, nks, 2, 4).permute(0, 5, 1, 4, 7, 6, 2, 3).reshape(g_, nks, 128, 2, 2, 2)
    w = (o[..., 0, 0, 0] | o[..., 0, 0, 1] << 16 | o[..., 0, 1, 0] << 5 | o[..., 0, 1, 1] << 21
         | o[..., 1, 0, 0] << 10 | o[..., 1, 0, 1] << 26)
    h0, h1 = o[..., 1, 1, 0], o[..., 1, 1, 1]
    w = w | (h0 & 1) << 15 | (h1 & 1) << 31
    wb = torch.stack([(w >> (8 * j)) & 255 for j in range(4)], dim=-1).reshape(g_, nks, 512)
    hb = ((h0 >> 1) | (h1 >> 1) << 4).reshape(g_, nks, 128)
    steps = torch.cat((wb, hb), dim=-1).reshape(g_, nks * 640)
    b = base.view(g_, 4, 2, 2, 8)  # group, warp, mt, rh, g
    bc = ((b[:, :, :, 0] << 4) | (b[:, :, :, 1] << 20)) + 0x3F803F80  # group, warp, mt, g
    bc = bc.permute(0, 1, 3, 2)[:, :, :, None, :].expand(g_, 4, 8, 4, 2).reshape(g_, 256)  # [warp][g][t][mt]
    bcb = torch.stack([(bc >> (8 * j)) & 255 for j in range(4)], dim=-1).reshape(g_, 1024)
    return torch.cat((bcb, steps), dim=1).to(torch.uint8).reshape(-1).contiguous()


def _pack_scales_mk2(sf):
    """float8_e4m3fn [R, K/16] (rows in tile order) -> E5M3 uint8 [R/16, K] for the persistent kernel's tiles:
    per tile [compute warp][lane g * 4 + t][kc][rh], the byte of row 8 rh + g, block 4 (8 warp + kc) + t."""
    rows, nb = sf.shape
    b = _pack_scales_mb2(sf).view(rows // 128, nb // 4, 8, 8, 2, 4)  # group, kk, tile, g, rh, blk
    b = b.permute(0, 2, 4, 3, 1, 5).reshape(rows // 16, 2, 8, nb // 32, 8, 4)  # tile, rh, g, warp, kc, t
    return b.permute(0, 3, 2, 5, 4, 1).reshape(rows // 16, 16 * nb).contiguous()


def _pack_scales_mk5l(sf):
    """float8_e4m3fn [R, K/16] (rows in tile order) -> the dense mk 5-bit scale code [R/16, 2592] (moe part's
    _pack_scales_mk5; see mk5_words): per tile, thread tid's 80-bit stream (kc 3 i + r, rows g / g + 8 at bits
    30 i + 5 r / 30 i + 15 + 5 r for i < 2; kc 6 + r at 60 + 5 r / 70 + 5 r) as u32 plane 0 (bits 0-31), u32 plane 1
    (32-63) and u16 plane (64-79), then per g the uint32 bc = (base(row g) << 4 | base(row g + 8) << 20) + 0x3F803F80.
    Offsets and bases as in _pack_scales_wg5; the caller checked that every row fits (lossless)."""
    rows, nb = sf.shape
    e5 = _pack_scales_mb2(sf).view(rows // 128, nb // 4, 8, 8, 2, 4)  # group, kc, tile, g, rh, blk
    e5 = e5.permute(0, 2, 4, 3, 1, 5).reshape(rows, nb).to(torch.int64)  # back to [row][block]
    nz = e5 != 0
    base = torch.where(nz, e5, torch.full_like(e5, 255)).amin(dim=1)
    base = torch.where(nz.any(dim=1), base, torch.zeros_like(base))
    off = torch.where(nz, e5 - base[:, None], torch.zeros_like(e5))
    assert int(off.max()) <= 31
    T = rows // 16
    o = off.view(T, 2, 8, nb // 32, 8, 4).permute(0, 3, 2, 5, 4, 1).reshape(T, 256, 8, 2)  # tile, tid, kc, rh
    pos = []
    for kc in range(8):
        i, r = divmod(kc, 3)
        pos.append((30 * i + 5 * r, 30 * i + 15 + 5 * r) if i < 2 else (60 + 5 * r, 70 + 5 * r))
    lo = torch.zeros((T, 256), dtype=torch.int64, device=sf.device)  # bits 0-63
    hi = torch.zeros((T, 256), dtype=torch.int64, device=sf.device)  # bits 64-79
    for kc in range(8):
        for rh in range(2):
            v, b = o[:, :, kc, rh], pos[kc][rh]
            if b < 64:
                lo |= v << b  # wraps into bit 63 as two's complement; the planes are masked out below
            if b + 5 > 64:
                hi |= v << (b - 64) if b >= 64 else v >> (64 - b)
    lo_w = lo & 0xFFFFFFFF
    hi_w = (lo >> 32) & 0xFFFFFFFF
    b_ = base.view(T, 2, 8)
    bc = ((b_[:, 0] << 4) | (b_[:, 1] << 20)) + 0x3F803F80  # tile, g
    h2 = hi.view(T, 128, 2)
    hw = h2[:, :, 0] | (h2[:, :, 1] << 16)
    words = torch.cat((lo_w, hi_w, hw, bc), dim=1)
    words = torch.where(words >= 1 << 31, words - (1 << 32), words)
    return words.to(torch.int32).view(torch.uint8).reshape(T, 2592).contiguous()


def _tile_major_mk2(w, s):
    """wg-layout codes [R/16, K/64, 32, 16] ([group of 8 tiles][kc][tile]) and _pack_scales_mk2 scales [R/16, K]
    -> uint8 [R/16, 36864]: per tile, its 64 k-chunks of codes then its scales."""
    tiles, kcs = w.shape[0], w.shape[1]
    wc = w.view(tiles // 8, kcs, 8, 512).permute(0, 2, 1, 3).reshape(tiles, kcs * 512)
    pad = -(wc.shape[1] + s.shape[1]) % 128  # the kernel's MK_GS stride
    return torch.cat((wc, s, s.new_zeros((tiles, pad))), dim=1)


def _mb2_bank(weights):
    device = weights["w13"].device
    i_dim = weights["w13"].shape[1] // 2
    korig = _korig_wg2(D_EXPERT, device)
    a = torch.arange(i_dim, device=device).view(i_dim // 8, 8)
    rows13 = torch.cat((a, a + i_dim), dim=1).flatten()
    w13p, s13p, w2p, s2p, w13t, w2t = [], [], [], [], [], []
    for e in range(LOCAL_EXPERTS):
        w13p.append(_pack_codes_mb2(_zero_dead_blocks_mk(weights["w13"][e], weights["w13_sf"][e])[rows13], korig))
        s13p.append(_pack_scales_wg5(weights["w13_sf"][e][rows13]))
        w2p.append(_pack_codes_mb2(_zero_dead_blocks_mk(weights["w2"][e], weights["w2_sf"][e]), korig))
        s2p.append(_pack_scales_wg5(weights["w2_sf"][e]))
    global _MB2_S5
    _MB2_S5 = all(s_ is not None for s_ in s13p + s2p)
    # The persistent (mk) kernel's tile-major copy, in the same K order: the dense 5-bit scale code when every row
    # fits it (the same condition as the wg code), else the bytes.
    for e in range(LOCAL_EXPERTS):
        pk = _pack_scales_mk5l if _MB2_S5 else _pack_scales_mk2
        w13t.append(_tile_major_mk2(w13p[e], pk(weights["w13_sf"][e][rows13])))
        w2t.append(_tile_major_mk2(w2p[e], pk(weights["w2_sf"][e])))
    if not _MB2_S5:
        s13p = [_pack_scales_wg2(weights["w13_sf"][e][rows13]) for e in range(LOCAL_EXPERTS)]
        s2p = [_pack_scales_wg2(weights["w2_sf"][e]) for e in range(LOCAL_EXPERTS)]
    return {
        "s5": _MB2_S5,
        "w13": torch.stack(w13p).contiguous(), "s13": torch.stack(s13p).contiguous(),
        "w2": torch.stack(w2p).contiguous(), "s2": torch.stack(s2p).contiguous(),
        "w13t": torch.stack(w13t).contiguous(), "w2t": torch.stack(w2t).contiguous(),
        "tiles13": 2 * i_dim // 16, "tiles2": D_EXPERT // 16,
        "gs13": (weights["w13_gs"].float() * 2.0 ** 109).contiguous(),
        "gs2": (weights["w2_gs"].float() * 2.0 ** 109).contiguous(),
        "sms": torch.cuda.get_device_properties(device).multi_processor_count,
    }


def _pl_alloc(n, device):
    raw = torch.empty(n + (2 << 20), dtype=torch.uint8, device=device)
    off = (-raw.data_ptr()) % (2 << 20)
    return raw[off:off + n]


def _pl_words(bits, n):
    w = [0] * n
    for k, v in enumerate(bits):
        w[k >> 5] |= int(v) << (k & 31)
    return [x - (1 << 32) if x >= 1 << 31 else x for x in w]


# NUMA-local copy for the wg kernels: every 8 KB k-step (pages a, b) is stored twice in a 16 KB block as
# (a, a, b, b) in page slots (0, 1, 3, 2). Slots 0 and 3 share an L2-partition home and slots 1 and 2 have the
# other, so each CTA reads the copy homed in its own SM's partition (see wg_item). Lossless: two identical copies.
def _wg_dup(src):
    src = src.reshape(-1)
    buf = _pl_alloc(2 * src.numel(), src.device)
    s2, b4 = src.view(-1, 2, 4096), buf.view(-1, 4, 4096)
    b4[:, 0] = s2[:, 0]
    b4[:, 1] = s2[:, 0]
    b4[:, 3] = s2[:, 1]
    b4[:, 2] = s2[:, 1]
    return buf


def _wg_probe(bufs, sms):
    """Region homes c(R) of each 2 MB-aligned buffer and every SM's partition (as in _pl_layout), and whether the
    probe is clean."""
    ext = _mb2()
    dev = bufs[0].device
    junk = torch.empty((256 << 20) // 8 * 2, dtype=torch.int64, device=dev)
    sink = torch.empty((), dtype=torch.int64, device=dev)

    def rflush():
        torch.sum(junk, dim=0, out=sink)
        torch.cuda.synchronize()

    par = lambda p: bin(p & 0xAB).count("1") & 1
    p0 = [p for p in range(512) if par(p) == 0][:16]
    p1 = [p for p in range(512) if par(p) == 1][:16]
    base = min(bufs, key=lambda b: b.data_ptr())
    nregs = [-(-b.numel() // (2 << 20)) for b in bufs]
    offs = []
    for b, nr in zip(bufs, nregs):
        d = b.data_ptr() - base.data_ptr()
        for r in range(nr):
            for pl in (p0, p1):
                offs += [d + (r * 512 + p) * 4096 + 128 * (i % 32) for i, p in enumerate(pl)]
    nch = sum(nregs) * 2
    offs_r = torch.tensor(offs, dtype=torch.int64, device=dev)
    ok, cs, part = False, [[0] * n for n in nregs], {}
    for _ in range(4):
        d = []
        for _ in range(7):
            cyc = torch.zeros(nch, dtype=torch.int64, device=dev)
            smt = torch.zeros(sms, dtype=torch.int32, device=dev)
            rflush()
            ext.pl_chain(base, offs_r, 1, nch, 16, cyc, smt)
            torch.cuda.synchronize()
            dt = [a - b for a, b in cyc.view(-1, 2).cpu().tolist()]
            if d and sum((x < 0) != (y < 0) for x, y in zip(dt, d[0])) * 2 > len(dt):
                dt = [-x for x in dt]
            d.append(dt)
        med = [sorted(col)[3] for col in zip(*d)]
        cls = [0 if m < 0 else 1 for m in med]
        gap = min(abs(m) for m in med) / 16
        cs, k0 = [], 0
        for n in nregs:
            cs.append(cls[k0:k0 + n])
            k0 += n
        ok = gap > 8 and all(n <= 512 for n in nregs) and sms % 2 == 0 and sms <= 256
        offs = []
        for k in range(sms):
            r = k % nregs[0]
            for want in (0, 1):
                pg = [p for p in range(512) if par(p) ^ cs[0][r] == want][:16]
                offs += [(r * 512 + p) * 4096 + 128 * ((k * 7 + i) % 32) for i, p in enumerate(pg)]
        offs_t = torch.tensor(offs, dtype=torch.int64, device=dev)
        votes = {}
        for _ in range(7):
            cyc = torch.zeros(sms * 2, dtype=torch.int64, device=dev)
            rflush()
            ext.pl_chain(bufs[0], offs_t, sms, 2, 16, cyc, smt)
            torch.cuda.synchronize()
            for sm_, (a, b) in zip(smt.cpu().tolist(), cyc.view(-1, 2).cpu().tolist()):
                votes[sm_] = votes.get(sm_, 0) + (1 if a < b else -1)
        part = {sm_: 0 if v > 0 else 1 for sm_, v in votes.items()}
        ok = ok and len(votes) == sms and all(0 <= sm_ < 256 for sm_ in votes) and all(abs(v) >= 5 for v in votes.values())
        ok = ok and sum(1 for v in part.values() if v == 0) == sms // 2
        if ok:
            break
    del junk
    smw = _pl_words([part.get(sm_, 0) for sm_ in range(256)], 8)
    return [torch.tensor(smw + _pl_words(c, 16) + [1 if ok else 0], dtype=torch.int32) for c in cs]


# 8-token items up to 16 tokens (the moe part's 10 lost 2.8% on decode 16 sliding in the layer, bench 1094).
MB2_TINY = 16
MB2_CFG = ((MB2_TINY, (16, 4, 2)), (64, (24, 4, 2)), (1 << 30, (MB2_WIDE, 3, 1)))


def _mb2_cfg(m):
    """moe_best's (item tokens, stages, gemm2 K-split) by token count."""
    for hi, c in MB2_CFG:
        if m <= hi:
            return c


def _mb2_lists(m, dev):
    """The route lists of the tiled experts: items and [perm | route counters]."""
    r = m * TOP_K
    tt = _mb2_cfg(m)[0]
    max_items = min(r, min(r, LOCAL_EXPERTS) + (r + tt - 1) // tt)
    return (torch.empty((max_items, 4), dtype=torch.int32, device=dev),
            torch.empty((2 * r,), dtype=torch.int32, device=dev))


# Grid rows of the main wg launches (moe e7f6e9c9a073): items are compact, so few of max_items' empty rows need
# to reach the grid; the rare rest run in SPILL launches. In the layer's routing (12 seeds of every scored and
# nearby shape) items peaked at 12 (T 16), 16 (T 32), 20 (T 96), 23 (T 128), 24 (T 160) and 28 (T 256), against
# 20, 22, 24, 27, 30 and 38 rows here (items <= distinct experts + local routes / TT).
WG_ROWS_BASE, WG_ROWS_DIV = 16, 2


def _wg_rows(m, tt, max_items):
    base = 7 if 9 <= m <= 32 else 22 if 65 <= m <= 128 else WG_ROWS_BASE
    return min(max_items, base + (m * TOP_K + WG_ROWS_DIV * tt - 1) // (WG_ROWS_DIV * tt))


def _experts_mb2(x, tw, ids, local_start, state, routed=None, permuted=False, ns=None, df=None):
    """moe_best's tiled experts chained by ready counters: route (+ the K-permuted copy of x), w13 + SwiGLU, w2,
    the post-expert norm + weighted sum. x is the pre-expert activation in natural K order; with routed =
    (items, perm), the route lists are already built and x is K-permuted."""
    bank, ext = state["mb2"], _mb2()
    m, dev = x.shape[0], x.device
    r = m * TOP_K
    tt, stages, ks = _mb2_cfg(m)
    if routed is None:
        items, perm = _mb2_lists(m, dev)
        xp = x if permuted else torch.empty_like(x)
        ext.route(ids, x, items, perm, xp, tt, local_start, 0)
    else:
        (items, perm), xp = routed, x
    inter = torch.empty((r, D_EXPERT), dtype=torch.bfloat16, device=dev)
    # gemm2 without a K-split stores y as BF16 (SGLang's expert output cache); with one it adds FP32 partials.
    y = torch.empty((r, D_EXPERT), dtype=torch.bfloat16 if ks == 1 else torch.float32, device=dev)
    g2a, g2b = MB2_G2.get(tt, (False, False))
    # forked router: the route lists are complete when gemm1 launches, so its weights may go out before its wait
    early = 1000 if routed is not None and (tt, stages + 16 * g2a) in MB2_EARLY else 0
    max_items = items.shape[0]
    rows = _wg_rows(m, tt, max_items)
    # ns: x is the pooler output times the pre-expert gain; gemm1 applies the norm's scale (fkn's partials)
    g1 = ext.gemm_wg if ns is None else (lambda *a: ext.gemm_wgn(*a, ns))
    # df (fkz): the main gemm1 waits on fkz's done count, since zroute no longer waits on fkz's completion
    g1m = g1 if df is None else (lambda *a: ext.gemm_wgz(*a, ns, df))
    g1m(1, tt, stages + 16 * g2a + early, ks, bank["w13"], bank["s13"], bank["gs13"], items, perm, xp, inter, bank["tiles13"], y, 0, rows, bank["plw13"])
    ext.gemm_wg(2, tt, stages + 16 * g2b, ks, bank["w2"], bank["s2"], bank["gs2"], items, perm, inter, y, bank["tiles2"], y, 0, rows, bank["plw2"])
    if rows < max_items:
        # Item rows past `rows` (rare: more items than WG_ROWS_BASE + R / (8 TT)) run in two looping rows after
        # the main gemm2 (moe e7f6e9c9a073)
        g1(1, tt, stages + 16 * g2a, ks, bank["w13"], bank["s13"], bank["gs13"], items, perm, xp, inter, bank["tiles13"], y, rows, 2, bank["plw13"])
        ext.gemm_wg(2, tt, stages + 16 * g2b, ks, bank["w2"], bank["s2"], bank["gs2"], items, perm, inter, y, bank["tiles2"], y, rows, 2, bank["plw2"])
    out = torch.empty((m, D_EXPERT), dtype=torch.bfloat16, device=dev)
    ext.norm_sum(y, state["post_expert_gain"], tw, ids, out, POST_NORM_EPS, local_start, perm,
                 bank["tiles2"] // 8 * ks, int(NS_TRIG_MIN <= m <= NS_TRIG_MAX))
    return out


_EXT = None
_DENSE = None
_ATTN = None


def _attn():
    global _ATTN
    if _ATTN is None:
        with _build_lock("attn"):
            if _ATTN is None:
                _ATTN = load_inline(name="muse_layer_attn_redm13_vtab_cv_d1s_nc3_c8",cpp_sources=ATTN_CPP, cuda_sources=ATTN_SRC,
                                    functions=["forward", "set_carve"],
                                    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20"],
                                    verbose=False)
    return _ATTN


NUM_SMS = 132
MIN_TOKENS_PER_CTA = 256 # full layers: tokens per CTA before the grid reaches one wave
MIN_TOKENS_SLIDING = 64   # sliding layers: one tile per CTA, up to two CTAs per SM
LOG2E = 1.4426950408889634


def _attn_schedule(cfg, maxp):
    """(CTAs, kernel code) for the attention, from shapes only (attention-decode's schedule)."""
    batch, length = cfg["batch"], cfg["q_len"]
    hkv, page = cfg["num_kv_heads"], cfg["page_size"]
    per_req = maxp * page
    if cfg["window"]:
        per_req = min(per_req, cfg["window"] + length - 1)
    est = batch * per_req
    if cfg["window"]:
        nc = max(1, min(-(-est // MIN_TOKENS_SLIDING), 2 * NUM_SMS))
    else:
        nc = max(1, -(-est // MIN_TOKENS_PER_CTA))
    # Full layers and small-batch sliding ones take the whole-tile / wgmma kernels; sliding blocks of 1 to 8
    # tokens the one-kernel cluster path (forward() falls back where its merge does not fit).
    big = int(not cfg["window"] or batch <= 8)
    if cfg["window"] and 1 <= length <= 8:
        big = 2
    return nc, big


def _attn_supported(cfg):
    return (cfg["head_dim"] == 64 and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and cfg["num_kv_heads"] % 2 == 0
            and 1 <= cfg["q_len"] <= 8 and cfg["batch"] <= 128)


def _dense():
    global _DENSE
    if _DENSE is None:
        with _build_lock("dense"):
            if _DENSE is None:
                _DENSE = load_inline(name="muse_layer_dense_t8kwj_cv_k3", cpp_sources=DENSE_CPP, cuda_sources=DENSE_SRC,
                                     functions=["dgemv", "dgemv_norm", "zero", "qk_post", "norm_gate", "moe_prep", "moe_prep8", "moe_prep1",
                                                "moe_prep1s", "moe_prep1q", "boundary", "boundary_single", "boundary_single_z", "norm_sum8", "set_carve"],
                                     extra_cuda_cflags=["-O3", "-arch=sm_90a", "-lineinfo"], verbose=False)
    return _DENSE


def _ext():
    global _EXT
    if _EXT is None:
        with _build_lock("ext"):
            if _EXT is None:
                _EXT = load_inline(name="muse_layer_moe_mma_v9h", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                                   functions=["route", "gemm", "gemv", "wg", "wgf", "route_wg"],
                                   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"],
                                   verbose=False)
    return _EXT


def _pack_codes_gemv(w):
    """uint8 [R, K/2] packed E2M1 (rows in tile order) -> uint8 [R/16, K/64, 32 lanes, 16 bytes]. Lane (g, t)
    word j holds rows g and g+8 at k = 16t + 4j + 2kh + kl of each 64-wide chunk (nibble kl*4 + kh*2 + rh),
    so its 16 codes per row are one scale block. A lossless permutation of the codes."""
    rows, k = w.shape[0], w.shape[1] * 2
    codes = torch.stack((w & 15, w >> 4), dim=-1).view(rows, k)
    a = codes.view(rows // 16, 2, 8, k // 64, 4, 4, 2, 2)  # tile, rh, g, chunk, t, j, kh, kl
    p = a.permute(0, 3, 2, 4, 5, 7, 6, 1).reshape(rows // 16, k // 64, 32, 4, 8).to(torch.int32)
    # Code (kl, pair) -> its 4 bits (sign, e1, e0, m) at these positions of the word's half kl.
    word = torch.zeros(p.shape[:-1], dtype=torch.int32, device=w.device)
    for pair, pos in enumerate(_GEMV_BITS):
        for kl in range(2):
            c = p[..., kl * 4 + pair]
            for bit, at in zip((3, 2, 1, 0), pos):
                word |= ((c >> bit) & 1) << (16 * kl + at)
    return word.view(torch.uint8).reshape(rows // 16, k // 64, 32, 16).contiguous()


_GEMV_BITS = ((15, 8, 7, 6), (12, 5, 4, 3), (9, 2, 1, 0), (14, 11, 10, 13))


def _pack_scales_gemv(sf):
    """float8_e4m3fn [R, K/16] (rows in tile order) -> the same E4M3 bytes as uint8 [R/16, 8, 32 lanes, 16]:
    per 512-wide K slice, lane (g, t) holds blocks 4c + t of rows g and g+8 for its 8 chunks c."""
    rows, nb = sf.shape
    b = sf.view(torch.uint8)
    a = b.view(rows // 16, 2, 8, 8, 8, 4)  # tile, rh, g, slice, c, t
    return a.permute(0, 3, 2, 5, 4, 1).reshape(rows // 16, 8, 32, 16).contiguous()


def _gemv_bank(weights):
    """The local experts repacked for the GEMV kernels (gate and up rows interleaved 8/8)."""
    device = weights["w13"].device
    i_dim = weights["w13"].shape[1] // 2
    a = torch.arange(i_dim, device=device).view(i_dim // 8, 8)
    rows13 = torch.cat((a, a + i_dim), dim=1).flatten()
    w13p, s13p, w2p, s2p = [], [], [], []
    for e in range(LOCAL_EXPERTS):
        w13p.append(_pack_codes_gemv(weights["w13"][e][rows13]))
        s13p.append(_pack_scales_gemv(weights["w13_sf"][e][rows13]))
        w2p.append(_pack_codes_gemv(weights["w2"][e]))
        s2p.append(_pack_scales_gemv(weights["w2_sf"][e]))
    bank = {
        "w13": torch.stack(w13p).contiguous(), "s13": torch.stack(s13p).contiguous(),
        "w2": torch.stack(w2p).contiguous(), "s2": torch.stack(s2p).contiguous(),
        "gs13": (weights["w13_gs"].float() * 256.0).contiguous(),
        "gs2": (weights["w2_gs"].float() * 256.0).contiguous(),
        "tiles13": 2 * i_dim // 16, "tiles2": D_EXPERT // 16,
    }
    del w13p, s13p, w2p, s2p
    return bank


def _korig(k, device):
    """Inside each 32-wide K group, position 2i holds k = i and 2i+1 holds k = 16 + i."""
    kk = torch.arange(k, device=device)
    w = kk % 32
    return (kk - w) + w // 2 + 16 * (w % 2)


def _pack_codes(w, korig):
    """uint8 [R, K/2] packed E2M1 (rows already in tile order) -> uint8 [R/16, K/64, 32 lanes, 16 bytes]:
    each lane's 32-bit word holds its m16n8k16 A fragment (8 codes). A lossless permutation of the codes."""
    rows, k = w.shape[0], w.shape[1] * 2
    codes = torch.stack((w & 15, w >> 4), dim=-1).view(rows, k)[:, korig]
    a = codes.view(rows // 16, 2, 8, k // 64, 4, 2, 4, 2)  # tile, rh, g, kg, j, kh, t, kl
    p = a.permute(0, 3, 2, 6, 4, 7, 5, 1).reshape(rows // 16, k // 64, 32, 4, 8)  # nib = kl*4 + kh*2 + rh
    return (p[..., 0::2] | (p[..., 1::2] << 4)).reshape(rows // 16, k // 64, 32, 16).contiguous()


def _pack_scales(sf):
    """float8_e4m3fn [R, K/16] (rows in tile order) -> the same E4M3 bytes as uint8 [R/16, K/64, 64]:
    [g][row g / g+8][4 blocks]. A permutation only."""
    rows, nb = sf.shape
    b = sf.view(torch.uint8)
    a = b.view(rows // 16, 2, 8, nb // 4, 4)  # tile, rh, g, kg, blk
    return a.permute(0, 3, 2, 1, 4).reshape(rows // 16, nb // 4, 64).contiguous()


def _mma_bank(weights, natural=False):
    """The local experts repacked for the mma.sync kernels (gate and up rows interleaved 8/8)."""
    device = weights["w13"].device
    i_dim = weights["w13"].shape[1] // 2
    korig = torch.arange(D_EXPERT, device=device) if natural else _korig(D_EXPERT, device)
    a = torch.arange(i_dim, device=device).view(i_dim // 8, 8)
    rows13 = torch.cat((a, a + i_dim), dim=1).flatten()
    w13p, s13p, w2p, s2p = [], [], [], []
    for e in range(LOCAL_EXPERTS):
        w13p.append(_pack_codes(weights["w13"][e][rows13], korig))
        s13p.append(_pack_scales(weights["w13_sf"][e][rows13]))
        w2p.append(_pack_codes(weights["w2"][e], korig))
        s2p.append(_pack_scales(weights["w2_sf"][e]))
    bank = {
        "w13": torch.stack(w13p).contiguous(), "s13": torch.stack(s13p).contiguous(),
        "w2": torch.stack(w2p).contiguous(), "s2": torch.stack(s2p).contiguous(),
        "gs13": (weights["w13_gs"].float() * 256.0).contiguous(),
        "gs2": (weights["w2_gs"].float() * 256.0).contiguous(),
        "tiles13": 2 * i_dim // 16, "tiles2": D_EXPERT // 16,
    }
    del w13p, s13p, w2p, s2p
    return bank


_WG_POS = ((6, 7, 8, 15), (3, 4, 5, 12), (0, 1, 2, 9), (10, 11, 13, 14))
WG_KPERM = True  # the wgmma experts' activations are K-permuted (see _korig)


def _pack_codes_wg(w, korig):
    """uint8 [R, K/2] packed E2M1 (rows in tile order) -> uint8 [R/16, K/64, 32 lanes, 16 bytes]: lane (g, t)
    word j holds its m16n8k16 A fragment of k step j (K permuted by korig, so each bf16 pair spans the two scale
    blocks of its 32-wide group), code n = kl*4 + kh*2 + rh at bits (m, e0, e1, sign) = _WG_POS[n % 4] +
    16 * (n // 4) (see dequant_wg). A lossless bit permutation."""
    rows, k = w.shape[0], w.shape[1] * 2
    codes = torch.stack((w & 15, w >> 4), dim=-1).view(rows, k)[:, korig]
    a = codes.view(rows // 16, 2, 8, k // 64, 4, 2, 4, 2)  # tile, rh, g, kg, j, kh, t, kl
    p = a.permute(0, 3, 2, 6, 4, 7, 5, 1).reshape(rows // 16, k // 64, 32, 4, 8).to(torch.int32)
    word = torch.zeros(p.shape[:-1], dtype=torch.int64, device=w.device)
    for n in range(8):
        pos, h = _WG_POS[n % 4], n // 4
        for b in range(4):
            word |= ((p[..., n] >> b) & 1).to(torch.int64) << (pos[b] + 16 * h)
    by = torch.stack([(word >> (8 * j)) & 255 for j in range(4)], dim=-1).to(torch.uint8)
    return by.reshape(rows // 16, k // 64, 32, 16).contiguous()


def _pack_scales_wg(sf):
    """float8_e4m3fn [R, K/16] (rows in tile order) -> uint8 [R/16, K/64, 64] ([g][row g / g+8][4 blocks]), each
    E4M3 scale re-encoded bit-exactly as unsigned E5M3 so that (byte << 4) is the BF16 of value * 2^-110."""
    rows, nb = sf.shape
    b = sf.view(torch.uint8)
    b = torch.where(b == 0x80, torch.zeros_like(b), b)  # -0 -> +0
    if bool(((b & 0x80) != 0).any()) or bool(((b & 0x7F) == 0x7F).any()):
        raise ValueError("negative or NaN NVFP4 block scales are not supported")
    s16 = (b.view(torch.float8_e4m3fn).float() * (2.0 ** -110)).to(torch.bfloat16).view(torch.int16).int()
    assert bool(((s16 & 15) == 0).all()) and bool((s16 < 4096).all())
    e5 = (s16 >> 4).to(torch.uint8)
    a = e5.view(rows // 16, 2, 8, nb // 4, 4)  # tile, rh, g, kg, blk
    return a.permute(0, 3, 2, 1, 4).reshape(rows // 16, nb // 4, 64).contiguous()


def _wg_bank(weights):
    """The local experts for the wgmma kernels (gate and up rows interleaved 8/8)."""
    i_dim = weights["w13"].shape[1] // 2
    a = torch.arange(i_dim, device=weights["w13"].device).view(i_dim // 8, 8)
    rows13 = torch.cat((a, a + i_dim), dim=1).flatten()
    korig = _korig(D_EXPERT, weights["w13"].device)
    w13p, s13p, w2p, s2p = [], [], [], []
    for e in range(LOCAL_EXPERTS):
        w13p.append(_pack_codes_wg(weights["w13"][e][rows13], korig))
        s13p.append(_pack_scales_wg(weights["w13_sf"][e][rows13]))
        w2p.append(_pack_codes_wg(weights["w2"][e], korig))
        s2p.append(_pack_scales_wg(weights["w2_sf"][e]))
    def stream(codes, scales):
        # [tiles, KG, 512] + [tiles, KG, 64] -> [tiles/8, KG, 8 * 512 + 8 * 64]: one CTA's stage (8 tiles,
        # 64 K) of codes then scales, contiguous.
        t, kg = codes.shape[0], codes.shape[1]
        c = codes.view(t // 8, 8, kg, 512).permute(0, 2, 1, 3).reshape(t // 8, kg, 8 * 512)
        s = scales.view(t // 8, 8, kg, 64).permute(0, 2, 1, 3).reshape(t // 8, kg, 8 * 64)
        return torch.cat((c, s), dim=-1).contiguous()

    return {
        "w13": torch.stack([stream(c, s) for c, s in zip(w13p, s13p)]).contiguous(),
        "w2": torch.stack([stream(c, s) for c, s in zip(w2p, s2p)]).contiguous(),
        "s13": w13p[0][:0], "s2": w2p[0][:0],
        "gs13": (weights["w13_gs"].float() * 2.0 ** 109).contiguous(),
        "gs2": (weights["w2_gs"].float() * 2.0 ** 109).contiguous(),
        "tiles13": 2 * i_dim // 16, "tiles2": D_EXPERT // 16,
    }


def _gemm(x, w):
    return _bf16_gemm_dispatch_impl(x, w, None)


def _param(w):
    return nn.Parameter(w.contiguous(), requires_grad=False)


def _norm(cls, w, size, eps, **kw):
    """A Muse norm module holding w (applied as 1 + w), as the checkpoint loads it."""
    norm = cls(size, eps=eps, has_weight=w is not None, zero_centered_gamma=True, **kw)
    if w is not None:
        norm.weight = _param(w)
        norm.precompute_effective_weight()
    return norm


def _residual(w):
    gate = MuseSpark1xNormPreservingResidualConnection(HIDDEN, temperature=0.3)
    gate.gate = _param(w)
    gate.precompute_coefficients()
    return gate


def _marlin_bank(weights):
    """The local experts in Marlin's layout, via SGLang's own loader step."""
    device = weights["w13"].device
    layer = types.SimpleNamespace(
        quant_config=types.SimpleNamespace(group_size=16),
        moe_runner_config=types.SimpleNamespace(is_gated=True),
        intermediate_size_per_partition=weights["w13"].shape[1] // 2,
        params_dtype=torch.bfloat16,
        w13_weight=weights["w13"].contiguous(),
        w2_weight=weights["w2"].contiguous(),
        w13_weight_scale=weights["w13_sf"].contiguous(),
        w2_weight_scale=weights["w2_sf"].contiguous(),
        w13_weight_scale_2=weights["w13_gs"].contiguous(),
        w2_weight_scale_2=weights["w2_gs"].contiguous(),
    )
    prepare_moe_nvfp4_layer_for_marlin(layer)
    expert_map = torch.full((N_EXPERTS,), -1, dtype=torch.int32, device=device)
    expert_map[:LOCAL_EXPERTS] = torch.arange(LOCAL_EXPERTS, dtype=torch.int32, device=device)
    return {
        "w13": layer.w13_weight.data, "w13_s": layer.w13_weight_scale.data, "w13_gs": layer.w13_weight_scale_2.data,
        "w2": layer.w2_weight.data, "w2_s": layer.w2_weight_scale.data, "w2_gs": layer.w2_weight_scale_2.data,
        "expert_map": expert_map, "size_n": layer.intermediate_size_per_partition,
        "workspace": marlin_make_workspace(device, max_blocks_per_sm=4),
    }


def _pack_dense(w):
    """BF16 [N, K] -> the GEMV's A-fragment order [N/16][K/32][2][32][8 bf16]. A permutation only."""
    n, k = w.shape
    a = w.contiguous().view(n // 16, 2, 8, k // 32, 4, 2, 2, 2)  # mtile, rh, g, grp, t, s, h, e
    return a.permute(0, 3, 5, 2, 4, 6, 1, 7).contiguous().view(n, k)


def _residual_coefficients(gate):
    """MuseSpark1xNormPreservingResidualConnection's (alpha, beta), FP32."""
    w = gate.float() / 0.3
    beta = torch.sigmoid(w)
    alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=1e-3))
    return alpha.contiguous(), beta.contiguous()


def prepare(weights):
    device = weights["qkv_gate"].device
    # The cold nvcc builds run side by side (each in its own build directory), longest first, while the weights
    # are packed below; ninja and nvcc run outside the GIL.
    builds = ThreadPoolExecutor(max_workers=8)
    built = [builds.submit(f) for f in (_attn, _mb2, _qp, _dense, _pwg, _lt32, _fk, _lz, _wbf)]
    router = weights["router"]
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    # [2^21, 64] float32 cos | sin, as SGLang's RotaryEmbedding builds it.
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, 64, 2, dtype=torch.float, device=device) / 64))
    freqs = torch.einsum("i,j -> ij", torch.arange(ROPE_POSITIONS, dtype=torch.float, device=device), inv_freq)
    pre_ffn = _norm(MuseSpark1xRMSNorm, weights["pre_ffn_norm"], HIDDEN, RMS_EPS)
    next_pre_attn = _norm(MuseSpark1xRMSNorm, weights["next_pre_attn_norm"], HIDDEN, RMS_EPS)
    post_attn = _norm(MuseSpark1xRMSNorm, None, HIDDEN, POST_NORM_EPS, is_post_norm=True,
                      post_norm_gain_center_type="one", residual_id=1)
    post_ffn = _norm(MuseSpark1xRMSNormWithInputScale, weights["post_ffn_norm"], HIDDEN, POST_NORM_EPS,
                     is_post_norm=True, post_norm_gain_center_type="one", residual_id=2)
    post_expert = _norm(MuseSpark1xRMSNormWithInputScale, weights["post_expert_norm"], D_EXPERT, POST_NORM_EPS,
                        is_post_norm=True, post_norm_gain_center_type="one", residual_id=2)
    a1, b1 = _residual_coefficients(weights["attn_residual_gate"])
    a2, b2 = _residual_coefficients(weights["ffn_residual_gate"])
    state = {
        "packed": {
            "qkv": _pack_dense(weights["qkv_gate"]),
            "o": _pack_dense(weights["o"]),
            "pr": _pack_dense(torch.cat((weights["pooler"], hi, lo))),
            "u": _pack_dense(weights["unpooler"][:UNPOOL_SLICE]),
        },
        "coef": {
            "a1": a1, "b1": b1, "a2": a2, "b2": b2,
            "pre_ffn": (1.0 + weights["pre_ffn_norm"].float()).contiguous(),
            "post_ffn": (1.0 + weights["post_ffn_norm"].float()).contiguous(),
            "next_attn": (1.0 + weights["next_pre_attn_norm"].float()).contiguous(),
        },
        "dense": {name: weights[name].contiguous() for name in ("qkv_gate", "o", "pooler", "unpooler")},
        # The pooler and the router's BF16 hi/lo pair as one weight: one GEMM, FP32 out.
        "pooler_router": torch.cat((weights["pooler"], hi, lo)).contiguous(),
        # Pre-packed weight tiles of the bwg projections (64 < T <= 256), by (projection, consumer warpgroups).
        "bwc": _bwc_bank(weights),
        "fk": _fk_bank(weights),
        "fr": _fr_bank(weights),
        "bpk": _bwg_pack({"qkv": weights["qkv_gate"], "o": weights["o"], "u": weights["unpooler"],
                          "pr": torch.cat((weights["pooler"], hi, lo))}),
        "router_hilo": torch.cat((hi, lo)).contiguous(),
        "bwq": _bwq_bank(weights, hi, lo),
        "lzw": {c: _lz_pack([hi, lo], 8, c[0], c[1], 8 // c[1]) for _, c in LZ_CFG},
        "lzflags": torch.zeros(512, dtype=torch.int32, device=device),
        "fkzw": _fkz_pack(hi, lo),
        "fzflags": torch.zeros(256, dtype=torch.int32, device=device),
        "pre_expert_gain": (1.0 + weights["pre_expert_norm"].float()).contiguous(),
        "post_expert_gain": (1.0 + weights["post_expert_norm"].float()).contiguous(),
        "router_bias": weights["router_bias"].float().contiguous(),
        "routing": FusedMuseSparkRouting(expert_bias=weights["router_bias"].float().contiguous(), route_scale=1.0,
                                         router_output_multiplier=0.1767766952966369,
                                         router_score_division_eps=1e-15),
        "cos_sin": torch.cat((freqs.cos(), freqs.sin()), dim=-1),
        "qk_norm": FusedQKNorm(head_dim=64, num_q_heads=16, num_kv_heads=2, eps=RMS_EPS),
        "o_norm_gate": FusedRMSNormGate(MuseSpark1xRMSNorm(64, eps=RMS_EPS, has_weight=False), True, 64),
        "attn_boundary": FusedPostNormResidualPreNorm(post_attn, _residual(weights["attn_residual_gate"]), pre_ffn),
        "ffn_boundary": FusedPostNormResidualPreNorm(post_ffn, _residual(weights["ffn_residual_gate"]), next_pre_attn),
        # MuseSpark1xFp4Experts binds the post-expert norm's effective (1 + w) weight.
        "post_expert_w": post_expert._get_effective_weight().detach().to(torch.bfloat16),
        "bank": _marlin_bank(weights),
        "mma": _mma_bank(weights) if GEMV_MAX_TOKENS < MOE_MMA_MAX_TOKENS else None,
        "gemv": _gemv_bank(weights),
        "wg": _wg_bank(weights),
        "mk": _mk_bank(weights),
        "mb2": _mb2_bank(weights),
        "_modules": (pre_ffn, next_pre_attn, post_attn, post_ffn, post_expert),
        "qp": _qp_bank(weights["qkv_gate"].contiguous()),
        "qp_o": _qp_pack_lat(weights["o"].contiguous(), *QP_O_CFG),
        "latq_o": pack_latq(weights["o"].contiguous(), *QP_O_CFG) if LATQ_O else None,
        "qkv_tiles": _pack_tiles(weights["qkv_gate"].contiguous()),
        "o_tiles": _pack_tiles(weights["o"].contiguous()),
        "wbf_flags": torch.zeros((1024,), dtype=torch.int32, device=device),
        "qp_pr": _qp_pr_bank(weights["pooler"].contiguous(), hi, lo),
        "kq": _kq_bank(weights),
        "kq_router": _kq_router(hi, lo),
    }
    del freqs
    state["mk"]["w13t"] = state["mb2"].pop("w13t")
    state["mk"]["w2t"] = state["mb2"].pop("w2t")
    b_ = state["mb2"]
    b_["w13"], b_["w2"] = _wg_dup(b_["w13"]), _wg_dup(b_["w2"])
    b_["plw13"], b_["plw2"] = _wg_probe([b_["w13"], b_["w2"]], b_["sms"])
    # Up to 256 tokens every expert path runs on mb2 (and above, on SGLang's Marlin kernels), so the older expert
    # extensions (_ext, _mk) are not built: that keeps the cold compile inside prepare's time limit.
    for b in built:
        b.result()
    builds.shutdown()
    state["ltws"] = torch.empty(32 * 1024 * 1024, dtype=torch.uint8, device=device)
    # Transposed copies (a permutation only) for the pinned algorithms that read W as [k][n].
    srcw = {"qkv": weights["qkv_gate"], "o": weights["o"], "u": weights["unpooler"], "pr": state["pooler_router"]}
    state["lt_t"] = {name: srcw[name].t().contiguous() for name in LT32_T}
    _side_stream()  # the forked branch's stream, created outside any graph capture
    torch.cuda.synchronize()
    return state


@triton.jit
def _pooler_router_split_kernel(pr_ptr, gain_ptr, x_ptr, logits_ptr, eps,
                                D: tl.constexpr, E: tl.constexpr, PERMUTE: tl.constexpr):
    """One token: the pre-expert RMSNorm of its pooler columns (x gain, to BF16), and its
    router logits as the sum of the hi and lo columns. With PERMUTE, x is stored K-permuted
    for the mma kernels (inside each 32-wide group, k = i at 2i and k = 16 + i at 2i + 1)."""
    t = tl.program_id(0)
    row = pr_ptr + t * (D + 2 * E)
    cols = tl.arange(0, D)
    p = tl.load(row + cols)
    inv = tl.rsqrt(tl.sum(p * p, 0) / D + eps)
    g = tl.load(gain_ptr + cols)
    if PERMUTE:
        dst = (cols & ~31) | ((cols & 15) << 1) | ((cols >> 4) & 1)
    else:
        dst = cols
    tl.store(x_ptr + t * D + dst, (p * inv * g).to(tl.bfloat16))
    e = tl.arange(0, E)
    tl.store(logits_ptr + t * E + e, tl.load(row + D + e) + tl.load(row + D + E + e))


def _split_pooler_router(pr, gain, permute):
    tokens = pr.shape[0]
    x = torch.empty((tokens, D_EXPERT), dtype=torch.bfloat16, device=pr.device)
    logits = torch.empty((tokens, N_EXPERTS), dtype=torch.float32, device=pr.device)
    _pooler_router_split_kernel[(tokens,)](pr, gain, x, logits, RMS_EPS, D=D_EXPERT, E=N_EXPERTS,
                                           PERMUTE=permute, num_warps=8)
    return x, logits


@triton.jit
def _norm_sum_kernel(y_ptr, nw_ptr, s_ptr, ids_ptr, lo_ptr, out_ptr, eps, TOPK: tl.constexpr, H: tl.constexpr):
    """One token: sum over its local slots of topk_weight * RMSNorm(y * (1 + w)), to BF16."""
    tok = tl.program_id(0)
    offs = tl.arange(0, H)
    lo = tl.load(lo_ptr)
    w = tl.load(nw_ptr + offs)
    acc = tl.zeros([H], dtype=tl.float32)
    for k in tl.static_range(TOPK):
        e = tl.load(ids_ptr + tok * TOPK + k) - lo
        if (e >= 0) & (e < 32):
            yk = tl.load(y_ptr + (tok * TOPK + k).to(tl.int64) * H + offs) * w
            var = tl.sum(yk * yk, axis=0) / H
            acc += yk * (tl.rsqrt(var + eps) * tl.load(s_ptr + tok * TOPK + k))
    tl.store(out_ptr + tok.to(tl.int64) * H + offs, acc.to(tl.bfloat16))


def _tt(m):
    if m <= 8:
        return 8
    if m <= 32:
        return 16
    if m <= 128:
        return 32
    return 64


def _experts_mma(xp, topk_weights, topk_ids, local_start, state):
    """The local experts on our kernels. Up to GEMV_MAX_TOKENS, xp is the pre-expert activation
    [T, 4096] in natural K order (GEMV kernels); above, K-permuted (tiled kernels)."""
    ext = _ext()
    m = xp.shape[0]
    gemv = m <= GEMV_MAX_TOKENS
    bank = state["gemv"] if gemv else state["mma"]
    run = ext.gemv if gemv else ext.gemm
    r = m * TOP_K
    tt = (8 if m <= 16 else 16 if m <= 128 else 32) if gemv else _tt(m)
    max_items = min(r, min(r, LOCAL_EXPERTS) + (r + tt - 1) // tt)
    dev = xp.device
    ids = topk_ids.to(torch.int32).contiguous()
    tw = topk_weights.to(torch.float32).contiguous()
    items = torch.empty((max_items, 4), dtype=torch.int32, device=dev)
    perm = torch.empty((r,), dtype=torch.int32, device=dev)
    ext.route(ids, local_start, items, perm, tt)
    return _experts_listed(xp, tw, ids, items, perm, tt, gemv, local_start, state)


def _experts_listed(xp, tw, ids, items, perm, tt, gemv, local_start, state, wg=False, ctr=None):
    """The expert GEMMs and the post-expert norm + weighted sum, from built route lists."""
    ext = _ext()
    m, dev = xp.shape[0], xp.device
    r = m * TOP_K
    inter = torch.empty((r, D_EXPERT), dtype=torch.bfloat16, device=dev)
    y = torch.empty((r, D_EXPERT), dtype=torch.float32, device=dev)
    if wg and ctr is not None:
        bank = state["wg"]
        ext.wgf(bank["w13"], bank["gs13"], bank["w2"], bank["gs2"], items, perm, xp, inter, y, ctr,
                bank["tiles13"], bank["tiles2"])
    elif wg:
        bank = state["wg"]
        ext.wg(1, bank["w13"], bank["s13"], bank["gs13"], items, perm, xp, inter, bank["tiles13"])
        ext.wg(2, bank["w2"], bank["s2"], bank["gs2"], items, perm, inter, y, bank["tiles2"])
    else:
        bank = state["gemv"] if gemv else state["mma"]
        run = ext.gemv if gemv else ext.gemm
        run(1, tt, bank["w13"], bank["s13"], bank["gs13"], items, perm, xp, inter, bank["tiles13"])
        run(2, tt, bank["w2"], bank["s2"], bank["gs2"], items, perm, inter, y, bank["tiles2"])
    out = torch.empty((m, D_EXPERT), dtype=torch.bfloat16, device=dev)
    if m <= 8 and NORM_SUM8:
        _dense().norm_sum8(y, state["post_expert_gain"], tw, ids, local_start, out, POST_NORM_EPS)
        return out
    _norm_sum_kernel[(m,)](y, state["post_expert_gain"], tw, ids, local_start, out, POST_NORM_EPS,
                           TOPK=TOP_K, H=D_EXPERT, num_warps=8)
    return out


def _block_size_m(num_tokens):
    """Marlin's M tile from the mean routes per local expert. Routing is skewed, so a few
    experts get many more than the mean; smaller tiles than SGLang's rule win above ~16."""
    per_expert = num_tokens * TOP_K / LOCAL_EXPERTS
    for limit, block_size_m in BSM_TABLE:
        if per_expert <= limit:
            return block_size_m
    return BSM_TABLE[-1][1]


def _experts_marlin(x, topk_weights, topk_ids, state):
    """MuseSpark1xFp4Experts._marlin_expert_outputs and its post-expert-norm finalize."""
    bank = state["bank"]
    num_tokens, size_k = x.shape
    size_n = bank["size_n"]
    gemm1_n = 2 * size_n
    local_ids = bank["expert_map"][topk_ids].contiguous()
    topk_weights = topk_weights.to(torch.float32).contiguous()
    block_size_m = _block_size_m(num_tokens)
    sorted_ids, block_experts, n_padded = moe_align_block_size(local_ids, block_size_m, N_EXPERTS)
    cache2 = torch.empty((num_tokens * TOP_K, size_n), device=x.device, dtype=x.dtype)
    cache13 = torch.empty((num_tokens * TOP_K * max(gemm1_n, size_k),), device=x.device, dtype=x.dtype)
    cache1 = cache13[: num_tokens * TOP_K * gemm1_n].view(-1, gemm1_n)
    cache3 = cache13[: num_tokens * TOP_K * size_k].view(-1, size_k)
    common = dict(moe_block_size=block_size_m, mul_topk_weights=False, is_ep=True,
                  b_q_type=scalar_types.float4_e2m1f, is_k_full=True, use_atomic_add=ATOMIC,
                  use_fp32_reduce=True, is_zp_float=False)
    ws = bank["workspace"]
    cache1 = moe_wna16_marlin_gemm(
        x, cache1, bank["w13"], None, bank["w13_s"], bank["w13_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_weights, top_k=TOP_K,
        size_m=num_tokens, size_n=gemm1_n, size_k=size_k, **common)
    silu_and_mul(cache1.view(-1, gemm1_n), cache2, expert_ids=local_ids.view(-1), expert_step=1)
    y = moe_wna16_marlin_gemm(
        cache2, cache3, bank["w2"], None, bank["w2_s"], bank["w2_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_weights, top_k=1,
        size_m=num_tokens * TOP_K, size_n=size_k, size_k=size_n, **common).view(num_tokens, TOP_K, size_k)
    return fused_post_expert_norm_weighted_sum(
        y, topk_weights, norm_weight=state["post_expert_w"], eps=POST_NORM_EPS, weight_first=True,
        slot_expert_ids=local_ids)


# Layers whose attention runs on our split-KV FP8 kernel ("all", "sliding" or "none"); else FA3.
ATTN_LAYERS = "all"
# Dense projections on our split-K GEMV: (m-tiles per warp, warps, 128-wide K stages per CTA) per
# projection, by token bucket (1, 2-8, 9-16). The rest run on cuBLAS with FP32 out.
GEMV_CFG = {
    1: {"qkv": (1, 4, 1), "o": (2, 4, 1), "pr": (2, 4, 1), "u": (2, 4, 1)},
    8: {"qkv": (2, 4, 4), "o": (2, 4, 1), "pr": (2, 4, 2), "u": (2, 4, 1)},
    16: {},
}


def _gemv_bucket(tokens):
    for b in (1, 8, 16):
        if tokens <= b:
            return GEMV_CFG[b]
    return {}


# Up to 8 tokens the pre-expert norm, routing and route lists run in one CTA (moe_prep8), and
# the post-expert norm + weighted sum runs as a PDL kernel (norm_sum8).
NORM_SUM8 = True
# From this many tokens the pre-expert norm and routing run one token per CTA (moe_prep1).
PREP1_MIN_TOKENS = 9
# From MB2_MIN_TOKENS to MB2_MAX_TOKENS the experts run on the newer moe_best's counter-chained tiled kernels.
MB2_MIN_TOKENS, MB2_MAX_TOKENS = 9, 256
# From this many tokens the residual boundaries run one 1024-thread CTA per row (boundary_single).
BOUNDARY_SINGLE_MIN_TOKENS = 128
# Boundaries (boundary_single) store the post-attention stream with L2 evict_last for the post-FFN boundary's read.
BOUNDARY_KEEP_S = True
BOUNDARY_SINGLE_J = 2  # float4 per thread of a row in boundary_single: 2 (1024 threads), 4 or 8
# From this many tokens (boundary_single only) the o and unpooler branches are BF16.
BF16_BRANCH_MIN_TOKENS = 128


# full-layer decode steps of 2..REDM_DEC_MAX_BATCH requests: the additive split merge (needs qkv on fk / fr); at 32
# requests it measured x0.993-0.996 against the split partials + combine, at 16 x1.004-1.005
REDM_DEC, REDM_DEC_MAX_BATCH = True, 64


# Shared-memory carveout of the dense module's glue kernels (boundaries, pre-expert norm and routing) by token
# range: at 9-32 tokens the max carveout lets the fk pooler's CTAs land beside the post-attention boundary
# (d16/d32 +0.2-0.6%; 50 or 75 no better).
DENSE_CARVE = ((9, 32, 100),)


def _dense_carve(tokens):
    return next((c for lo, hi, c in DENSE_CARVE if lo <= tokens <= hi), -1)


# Shared-memory carveout of the attention launches by (requests, q_len) range and layer kind: (b_lo, b_hi, l_lo, l_hi,
# sliding, percent). One request's verify block: sliding at q_len 2-8 (sl1) x1.006-1.036, full at 5-8 (attn_ws +
# combine) x1.009-1.014; full q_len 2 (the split-tile kernel) lost 11%, so full layers start at 5.
ATTN_CARVE = ((1, 1, 2, 8, True, 0), (1, 1, 5, 8, False, 0))


def _attn_carve(batch, length, sliding):
    return next((c for b0, b1, l0, l1, sl, c in ATTN_CARVE
                 if b0 <= batch <= b1 and l0 <= length <= l1 and sl == sliding), -1)


def kernel_fn(data, state):
    global _MB2_S5
    _MB2_S5 = state["mb2"]["s5"]
    cfg = data["config"]
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    _dense().set_carve(_dense_carve(tokens))
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    dense, packed, coef = state["dense"], state["packed"], state["coef"]
    dn = _dense()
    dev = data["stream"].device
    gcfg = _gemv_bucket(tokens)
    pcfg = _pwg_cfg(tokens)
    bcfg = _bwg_cfg(tokens)
    ccfg = _bwc_cfg(tokens, state["bwc"])
    fcfg = _fk_cfg(tokens, state["fk"])
    if cfg["window"] and tokens > FK_SLIDING_QKV_MAX_TOKENS:
        fcfg = {name: FK_SLIDING.get(name, c) for name, c in fcfg.items() if name not in FK_FULL_ONLY}
        frs = next((c for mm, c in FR_SLIDING_CFG if tokens <= mm), None)
        if frs is not None and "qkv" in state["fr"]:
            fcfg["qkv"] = ("frs", frs)
    n_qkv, n_o, n_pr = dense["qkv_gate"].shape[0], HIDDEN, state["pooler_router"].shape[0]
    n_u = UNPOOL_SLICE if tokens <= SLICED_UNPOOL_MAX_TOKENS else HIDDEN
    accs = {}
    if BWQ_MIN_TOKENS <= tokens <= BWQ_MAX_TOKENS:
        # bwq's outputs, which its split-K reds add into: zeroed by the post-attention boundary when it runs as one
        # 1024-thread CTA per row (boundary_single_z), else by one memset ahead of the layer's first kernel
        zb = (tokens >= BOUNDARY_SINGLE_MIN_TOKENS and tokens <= NUM_SMS and BOUNDARY_SINGLE_J == 2
              and BOUNDARY_KEEP_S)
        raw = (torch.empty if zb else torch.zeros)((tokens * (D_EXPERT // 2 + 2 * N_EXPERTS),), dtype=torch.float32,
                                                  device=dev)
        accs["bwz"] = raw.split([tokens * D_EXPERT // 2, tokens * 2 * N_EXPERTS])
        if zb:
            accs["bwz_raw"] = raw

    # The o and unpooler outputs feed only a boundary; from BF16_BRANCH_MIN_TOKENS they are BF16, as SGLang keeps them.
    bdt = torch.bfloat16 if tokens >= max(BF16_BRANCH_MIN_TOKENS, BOUNDARY_SINGLE_MIN_TOKENS) else torch.float32

    def proj(x, name, w, n):
        odt = bdt if name in ("o", "u") else torch.float32
        if name in fcfg:
            out = torch.empty((tokens, n), dtype=torch.float32, device=dev)
            _fk_run(state, name, x, out, fcfg[name], zacc if name == "qkv" else None)
            return out
        lt = _lt32_pick(name, tokens)
        if lt is not None and x.is_contiguous() and w.is_contiguous():
            out = torch.empty((tokens, n), dtype=odt, device=dev)
            if _lt32().ltmm32(x, w if lt[0] else state["lt_t"][name], out, state["ltws"], *lt):
                return out
        if name in ccfg:
            out = torch.empty((tokens, n), dtype=torch.float32, device=dev)
            _pwg().bwc(*state["bwc"][(name, ccfg[name][0])], x, out, *ccfg[name])
            return out
        if name in bcfg:
            out = torch.empty((tokens, n), dtype=odt, device=dev)
            _pwg().bwg(state["bpk"][(name, bcfg[name][2])], x, out, *bcfg[name])
            return out
        if name in pcfg:
            out = torch.empty((tokens, n), dtype=torch.float32, device=dev)
            _pwg().pwg(w, x, out, *pcfg[name])
            return out
        if name in gcfg:
            dn.dgemv(packed[name], x, accs[name], n, x.shape[1], tokens, *gcfg[name])
            return accs[name]
        if odt == torch.bfloat16:
            return torch.mm(x, w.t())
        return torch.mm(x, w.t(), out_dtype=torch.float32)

    # Up to 8 tokens qkv runs on the part's lat / stream kernels, which also zero the other accumulators.
    use_qp = tokens <= QP_MAX_TOKENS and "qp" in state
    if gcfg:
        # FP32 accumulators of the GEMV projections, zeroed once.
        all_sizes = {"qkv": n_qkv, "o": n_o, "pr": n_pr, "u": n_u}
        sizes = {name: n for name, n in all_sizes.items() if name in gcfg and not (use_qp and name in ("qkv", "o"))}
        buf = torch.empty((tokens * sum(sizes.values()),), dtype=torch.float32, device=dev)
        off = 0
        for name, n in sizes.items():
            accs[name] = buf[off: off + tokens * n].view(tokens, n)
            off += tokens * n
        if not use_qp:
            dn.zero(buf)
    # REDM: a full-layer decode step of several requests adds its attention splits into an FP32 accumulator,
    # zeroed by the qkv GEMV meanwhile (the fused decode has no prologue to zero it)
    zacc = None
    if REDM_DEC and not cfg["window"] and length == 1 and 1 < batch <= REDM_DEC_MAX_BATCH and not use_qp and "qkv" in fcfg:
        zacc = torch.empty((((hkv // 2) * batch * 16 * 65 + 3) // 4 * 4,), dtype=torch.float32, device=dev)
    # Attention: MuseSpark1xAttention.forward.
    if use_qp and "qkv" in fcfg:
        qkv = torch.empty((tokens, n_qkv), dtype=torch.float32, device=dev)
        _fk_run(state, "qkv", data["attn_input"], qkv, fcfg["qkv"], buf if gcfg else None)
    elif use_qp:
        qkv = torch.empty((tokens, n_qkv), dtype=torch.float32, device=dev)
        _qp_qkv(state, data["attn_input"], qkv,
                buf if gcfg else torch.zeros((4,), dtype=torch.float32, device=dev))
    elif WBF_QKV_MIN <= tokens <= WBF_QKV_MAX:
        qkv = torch.empty((tokens, n_qkv), dtype=torch.float32, device=dev)
        _wbf().wbf(state["qkv_tiles"], data["attn_input"], qkv, state["wbf_flags"], WBF_QKV_S)
    elif PWGP_QKV_MIN <= tokens <= PWGP_QKV_MAX:
        qkv = torch.empty((tokens, n_qkv), dtype=torch.float32, device=dev)
        _pwg().pwgp(dense["qkv_gate"], state["qkv_tiles"], data["attn_input"], qkv, *PWGP_QKV_CFG)
    else:
        qkv = proj(data["attn_input"], "qkv", dense["qkv_gate"], n_qkv)
    k_cache, v_cache = data["k_cache"], data["v_cache"]
    if (ATTN_LAYERS == "all" or (ATTN_LAYERS == "sliding" and cfg["window"])) and _attn_supported(cfg):
        # QK-norm, RoPE, FP8 cache rows; split-KV FP8 attention; combine with RMSNorm x sigmoid(gate).
        nc, big = _attn_schedule(cfg, data["page_table"].shape[1])
        _attn().set_carve(_attn_carve(batch, length, bool(cfg["window"])))
        xo = _attn().forward(
            qkv, data["positions"], data["cache_loc"], data["cache_seqlens"], k_cache, v_cache,
            data["k_scale"], data["v_scale"], data["page_table"], batch, length, hq, hkv, cfg["page_size"],
            cfg["window"], float(cfg["rope_theta"]), cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, nc, big,
            qkv[:0] if zacc is None else zacc,
        ).view(tokens, hq * d)
    else:
        xo = _attention_fa3(data, state, qkv)
    if use_qp:
        attn_output = torch.empty((tokens, n_o), dtype=torch.float32, device=dev)
        _qp_o(state, xo, attn_output, bool(cfg["window"]))  # all-reduce: identity
    else:
        if cfg["window"] and length == 1 and 25 <= batch <= 32:
            attn_output = torch.empty((tokens, n_o), dtype=torch.float32, device=dev)
            _pwg().ohybrid(state["o_tiles"], xo, attn_output, 1)
        else:
            attn_output = proj(xo, "o", dense["o"], n_o)  # all-reduce: identity
    return _after_attention(data, state, attn_output, proj, accs, n_pr, n_u, gcfg)


def _attention_fa3(data, state, qkv):
    cfg = data["config"]
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    dn, dev = _dense(), qkv.device
    k_cache, v_cache = data["k_cache"], data["v_cache"]
    q8 = torch.empty((tokens, hq, d), dtype=FP8, device=dev)
    # QK-norm, RoPE, q to FP8 and the FP8 cache rows (k / k_scale, v / v_scale) in one kernel.
    dn.qk_post(qkv, data["positions"], data["cache_loc"], state["cos_sin"], 1 if cfg["rope_theta"] else 0,
               data["k_scale"], data["v_scale"], q8, k_cache, v_cache)
    window = cfg["window"]
    descale = {}
    if cfg["kv_scale"] != 1.0:
        descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
                       v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv))
    out = flash_attn_with_kvcache(
        q=q8,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=data["page_table"],
        cache_seqlens=data["cache_seqlens"],
        cu_seqlens_q=data["cu_seqlens_q"],
        max_seqlen_q=length,
        softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"],
        causal=True,
        window_size=(window - 1, 0) if window else (-1, -1),
        scheduler_metadata=data["scheduler_metadata"],
        **descale,
    )
    if isinstance(out, tuple):
        out = out[0]
    out = out.reshape(tokens, hq * d).to(torch.bfloat16).contiguous()
    xo = torch.empty((tokens, hq * d), dtype=torch.bfloat16, device=dev)
    dn.norm_gate(out, qkv[:, hq * d + 2 * hkv * d:], xo)
    return xo


# From FORK_MIN_TOKENS to FORK_MAX_TOKENS the router GEMV, the routing and the route lists run on a forked graph
# branch beside the pooler GEMV and the pre-expert norm, so they leave the critical path; the experts start at the
# join.
FORK_MIN_TOKENS, FORK_MAX_TOKENS = 9, 32
FORK_ROUTER_CFG = (8, 32, 2, 1)  # pwg (split-K S, token tile, blocks per SM, trigger) for the router's hi | lo rows
_SIDE = None
# T 185-256: cuBLASLt with a pinned algorithm (the bf16-proj part's ltmm, FP32 out as the layer's projections), where
# torch.mm's heuristic picks a slower kernel (board 714): name -> [((lo, hi), (ta, tile, custom option, cluster id))].
LT32_CFG = {"qkv": [((240, 256), (1, 124, 0, 2))], "pr": [((65, 128), (1, 134, 4, 5)), ((185, 256), (1, 183, 0, 2))],
            "u": [((241, 256), (0, 20, 4, 2))]}
LT32_T = ("u",)  # names that get a transposed weight copy (ta = 0 above)
LT32_SRC = r"""
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <map>
#include <tuple>

// out [m][n] FP32 or BF16 = x [m][k] @ W^T (BF16 in, FP32 accumulation). ta = 1: W is [n][k]; ta = 0: W is [k][n]. tile,
// cust and cl pin the sm90 kernel family's (algo 66) tile id, custom option and cluster shape id. Returns false
// without running when cublasLtMatmulAlgoCheck rejects the pinned algorithm. Plans are built once per shape (host
// calls only, so a graph capture is fine).
struct LtPlan {
    cublasLtMatmulDesc_t op;
    cublasLtMatrixLayout_t a, b, c;
    cublasLtMatmulAlgo_t algo;
    bool ok;
};
static cublasLtHandle_t g_lt = nullptr;
static std::map<std::tuple<int, int, int, int, int, int, int>, LtPlan> g_lt_plans;

bool ltmm32(torch::Tensor x, torch::Tensor W, torch::Tensor out, torch::Tensor ws, int64_t ta, int64_t tile, int64_t cust,
            int64_t cl) {
    const bool obf = out.scalar_type() == torch::kBFloat16;
    const cudaDataType_t ct = obf ? CUDA_R_16BF : CUDA_R_32F;
    const int m = x.size(0), k = x.size(1), n = out.size(1);
    TORCH_CHECK(x.is_contiguous() && W.is_contiguous() && out.is_contiguous(), "ltmm32: contiguous tensors only");
    const size_t wsz = ws.numel();
    auto key = std::make_tuple(m, n, k, (int)ta, (int)tile, (int)cust, (int)cl * 2 + (int)obf);
    auto it = g_lt_plans.find(key);
    if (it == g_lt_plans.end()) {
        if (!g_lt) TORCH_CHECK(cublasLtCreate(&g_lt) == CUBLAS_STATUS_SUCCESS, "cublasLtCreate");
        LtPlan p;
        p.ok = false;
        cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opa = ta ? CUBLAS_OP_T : CUBLAS_OP_N, opb = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &opa, sizeof(opa));
        cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &opb, sizeof(opb));
        if (ta) cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, k, n, k);
        else cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, n, k, n);
        cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, k, m, k);
        cublasLtMatrixLayoutCreate(&p.c, ct, n, m, n);
        cublasLtMatmulAlgo_t al;
        cublasLtMatmulAlgoInit(g_lt, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, ct, ct, 66, &al);
        const uint32_t t = tile, c = cust, s = 1, st = 35, z = 0;  // stages 35: 64xAUTO
        const uint16_t cs = cl, in = 0;
        cublasLtMatmulAlgoConfigSetAttribute(&al, CUBLASLT_ALGO_CONFIG_TILE_ID, &t, sizeof(t));
        cublasLtMatmulAlgoConfigSetAttribute(&al, CUBLASLT_ALGO_CONFIG_STAGES_ID, &st, sizeof(st));
        cublasLtMatmulAlgoConfigSetAttribute(&al, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &s, sizeof(s));
        cublasLtMatmulAlgoConfigSetAttribute(&al, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &z, sizeof(z));
        cublasLtMatmulAlgoConfigSetAttribute(&al, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &z, sizeof(z));
        cublasLtMatmulAlgoConfigSetAttribute(&al, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &c, sizeof(c));
        cublasLtMatmulAlgoConfigSetAttribute(&al, CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, &in, sizeof(in));
        cublasLtMatmulAlgoConfigSetAttribute(&al, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &cs, sizeof(cs));
        cublasLtMatmulHeuristicResult_t chk;
        if (cublasLtMatmulAlgoCheck(g_lt, p.op, p.a, p.b, p.c, p.c, &al, &chk) == CUBLAS_STATUS_SUCCESS &&
            chk.workspaceSize <= wsz) {
            p.algo = al;
            p.ok = true;
        }
        it = g_lt_plans.emplace(key, p).first;
    }
    const LtPlan& p = it->second;
    if (!p.ok) return false;
    const float alpha = 1.f, beta = 0.f;
    const cublasStatus_t st = cublasLtMatmul(g_lt, p.op, &alpha, W.data_ptr(), p.a, x.data_ptr(), p.b, &beta, out.data_ptr(),
                                             p.c, out.data_ptr(), p.c, &p.algo, ws.data_ptr(), wsz,
                                             at::cuda::getCurrentCUDAStream());
    TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "ltmm32: cublasLtMatmul failed: ", (int)st);
    return true;
}
"""
_LT32 = None


def _lt32():
    global _LT32
    if _LT32 is None:
        with _build_lock("lt32"):
            if _LT32 is None:
                _LT32 = load_inline(name="muse_layer_lt32_v2", cpp_sources="bool ltmm32(torch::Tensor x, torch::Tensor W, "
                                    "torch::Tensor out, torch::Tensor ws, int64_t ta, int64_t tile, int64_t cust, int64_t cl);\n",
                                    cuda_sources=LT32_SRC, functions=["ltmm32"], extra_ldflags=["-lcublasLt"], verbose=False)
    return _LT32


def _lt32_pick(name, tokens):
    for (lo, hi), c in LT32_CFG.get(name, ()):
        if lo <= tokens <= hi:
            return c
    return None




def _side_stream():
    global _SIDE
    if _SIDE is None:
        _SIDE = torch.cuda.Stream()
    return _SIDE


def _experts_fork(ffn_input, data, state):
    tokens, dev = ffn_input.shape[0], ffn_input.device
    dn, pw = _dense(), _pwg()
    gain, bias = state["pre_expert_gain"], state["router_bias"]
    rl = torch.empty((tokens, 2 * N_EXPERTS), dtype=torch.float32, device=dev)
    pool = torch.empty((tokens, D_EXPERT), dtype=torch.float32, device=dev)
    xp = torch.empty((tokens, D_EXPERT), dtype=torch.bfloat16, device=dev)
    topk_ids = torch.empty((tokens, TOP_K), dtype=torch.int32, device=dev)
    tw = torch.empty((tokens, TOP_K), dtype=torch.float32, device=dev)
    items, perm = _mb2_lists(tokens, dev)
    cur, side = torch.cuda.current_stream(), _side_stream()
    # The router GEMV first on the main branch: fk_kernel's one block per SM would hold it back until the pooler
    # drains; routing and the route lists then run beside the pooler.
    lzc = next((c for mt, c in LZ_CFG if tokens <= mt), None)
    ccfg = _bwc_cfg(tokens, state["bwc"])
    fcfg = _fk_cfg(tokens, state["fk"])
    fc, ns = fcfg.get("p"), None
    tt1, st1, _ = _mb2_cfg(tokens)
    fold = (FK_NORM and fc is not None and 8 < tokens <= 32 and tuple(fc[:3]) in FKN_INSTANCES and D_EXPERT == 4096
            and ((tt1, st1 + 16 * MB2_G2.get(tt1, (False, False))[0]) not in MB2_EARLY or tt1 in FKN_EARLY_TT))
    if (FKZ and fold and FKZ_MIN <= tokens <= 32 and tuple(fc) [:3] == (2, 8, 3) and fc[4] == 2 and tt1 <= 48
            and ffn_input.shape[1] == 8192 and (tt1, st1 + 16 * MB2_G2.get(tt1, (False, False))[0]) in MB2_EARLY):
        # fkz: the router as split-K inside the pooler's launch (no side stream), then zroute on the main stream
        rl = torch.empty((tokens, N_EXPERTS), dtype=torch.float32, device=dev)
        ns = torch.empty((tokens, D_EXPERT // 32), dtype=torch.float32, device=dev)
        _fk().fkz(*state["fk"][("p", fc[0], fc[1])], ffn_input, pool[:, :0], fc[0], fc[1], fc[2], 0, fc[4], gain, xp, ns,
                  state["fkzw"], rl, state["fzflags"])
        late = int((tt1, st1 + 16 * MB2_G2.get(tt1, (False, False))[0]) in MB2_EARLY)
        _mb2().zroute(rl, bias, ROUTER_MULTIPLIER, topk_ids, tw, items, perm, tt1, data["local_start"], late,
                      state["fzflags"])
        out = _experts_mb2(xp, tw, topk_ids, data["local_start"], state, routed=(items, perm), ns=ns, df=state["fzflags"])
        return out, topk_ids
    # the pooler right behind the router waits on the router's flag (x complete) instead of the router's drain
    xfl = (state["lzflags"][LZ_XF:LZ_XF + 2] if lzc is not None and tokens <= LZ_XF_MAX and fc is not None and fc[0] != "frs"
           and ("p" not in state.get("fr", {})) else None)
    if lzc is not None:
        _lz().lz(state["lzw"][lzc], ffn_input, rl, state["lzflags"], *lzc, int(xfl is not None))
    else:
        pw.pwg(state["router_hilo"], ffn_input, rl, *FORK_ROUTER_CFG)
    side.wait_stream(cur)
    with torch.cuda.stream(side):
        dn.moe_prep1s(pool, rl, 1, gain, bias, ROUTER_MULTIPLIER, 1, xp, topk_ids, tw)
        tt, stages, _ = _mb2_cfg(tokens)
        # EARLY gemm1 reads the lists before its wait: trigger only once they are written (route_kernel's late)
        late = int((tt, stages + 16 * MB2_G2.get(tt, (False, False))[0]) in MB2_EARLY)
        _mb2().route(topk_ids, xp, items, perm, xp, tt, data["local_start"], late)
    if fold:
        # the pooler with the pre-expert norm's gain in its epilogue and FP32 sums of squares per (token, block);
        # gemm1 applies the norm's scale
        ns = torch.empty((tokens, D_EXPERT // 32), dtype=torch.float32, device=dev)
        _fk().fkn(*state["fk"][("p", fc[0], fc[1])], ffn_input, pool[:, :0], *fc, gain, xp, ns,
                  state["lzflags"][:0] if xfl is None else xfl)
    else:
        if xfl is not None:
            _fk().fkx(*state["fk"][("p", fc[0], fc[1])], ffn_input, pool, *fc, pool[:0], xfl)
        elif "p" in fcfg:
            _fk_run(state, "p", ffn_input, pool, fcfg["p"])
        elif "p" in ccfg:
            pw.bwc(*state["bwc"][("p", ccfg["p"][0])], ffn_input, pool, *ccfg["p"])
        else:
            pw.pwg(state["dense"]["pooler"], ffn_input, pool, *_pwg_cfg(tokens)["pr"])
        dn.moe_prep1s(pool, rl, 2, gain, bias, ROUTER_MULTIPLIER, 1, xp, topk_ids, tw)
    cur.wait_stream(side)
    out = _experts_mb2(xp, tw, topk_ids, data["local_start"], state, routed=(items, perm), ns=ns)
    return out, topk_ids


def _after_attention(data, state, attn_output, proj, accs, n_pr, n_u, gcfg):
    """The post-attention boundary, router, experts, unpooler and post-FFN boundary."""
    tokens = data["config"]["tokens"]
    dense, coef = state["dense"], state["coef"]
    dn, dev = _dense(), attn_output.device
    # Many rows: one 1024-thread CTA per row; else a cluster of 8 CTAs per row.
    if tokens >= BOUNDARY_SINGLE_MIN_TOKENS:
        # More rows than SMs: 512-thread CTAs (two rows per SM, one wave) instead of one 1024-thread CTA per SM.
        bj = 4 if tokens > NUM_SMS else BOUNDARY_SINGLE_J

        def boundary(*a, keep=False):
            if keep and "bwz_raw" in accs:
                assert bj == 2 and BOUNDARY_KEEP_S
                return dn.boundary_single_z(*a, accs["bwz_raw"])
            return dn.boundary_single(*a, bj + 16 if keep and BOUNDARY_KEEP_S and bj in (2, 4, 8) else bj)
    else:
        def boundary(*a, keep=False):
            return dn.boundary(*a)
    # Post-attention boundary: post-norm, residual gate, pre-FFN norm.
    stream = torch.empty((tokens, HIDDEN), dtype=torch.float32, device=dev)
    ffn_input = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=dev)
    boundary(data["stream"], attn_output, HIDDEN, coef["a1"], 0, coef["a1"], coef["b1"], coef["pre_ffn"],
             stream, ffn_input, keep=True)
    # Pooler and router (BF16 hi + lo, FP32 accumulation) in one GEMM, or on two graph branches (fork).
    fork = (FORK_MIN_TOKENS <= tokens <= FORK_MAX_TOKENS and MB2_MIN_TOKENS <= tokens <= MB2_MAX_TOKENS
            and ("p" in _bwc_cfg(tokens, state["bwc"]) or "pr" in _pwg_cfg(tokens)))
    bwq = (not fork and BWQ_MIN_TOKENS <= tokens <= BWQ_MAX_TOKENS and tokens >= PREP1_MIN_TOKENS
           and tokens <= GEMV_MAX_TOKENS and not (MK_PREP and tokens <= MK_MAX_TOKENS) and state.get("bwq") is not None)
    if bwq:
        # bwq's split partials; moe_prep1q sums them.
        pr = None
        bwz = accs["bwz"]
        bpp, brp = bwz[0].view(torch.bfloat16).view(tokens, D_EXPERT), bwz[1].view(tokens, 2 * N_EXPERTS)
        _pwg().bwq(*state["bwq"], ffn_input, bpp, brp, *BWQ_CFG)
    elif not fork and tokens <= QP_MAX_TOKENS and state.get("qp_pr") is not None:
        pr = accs["pr"]
        _qp_pr(state, ffn_input, pr, bool(data["config"]["window"]))
    else:
        pr = None if fork else proj(ffn_input, "pr", state["pooler_router"], n_pr)
    use_mma = tokens <= MOE_MMA_MAX_TOKENS
    fused = False
    if fork:
        expert_output, topk_ids = _experts_fork(ffn_input, data, state)
    elif MK_PREP and tokens <= MK_MAX_TOKENS:
        fused = MK_FUSE_NORM and MK_PREP_MODE == 2 and MK_EC and "u" in gcfg and n_u < HIDDEN
        expert_output, topk_ids = _experts_mk_prep(pr, data["local_start"], state, fused,
                                                   n_u * D_EXPERT * 2 if fused and tokens <= MK_PREFETCH_U_MAX else 0)
    elif tokens <= GEMV_MAX_TOKENS:
        # Pre-expert norm and routing in one kernel (up to 8 tokens the route lists too); then the
        # expert GEMVs.
        wg = tokens >= WG_MIN_TOKENS
        tt, r = (64 if wg else 8 if tokens <= 16 else 16 if tokens <= 128 else 32), tokens * TOP_K
        max_items = min(r, min(r, LOCAL_EXPERTS) + (r + tt - 1) // tt)
        expert_input = torch.empty((tokens, D_EXPERT), dtype=torch.bfloat16, device=dev)
        topk_ids = torch.empty((tokens, TOP_K), dtype=torch.int32, device=dev)
        tw = torch.empty((tokens, TOP_K), dtype=torch.float32, device=dev)
        items = torch.empty((max_items, 4), dtype=torch.int32, device=dev)
        perm = torch.empty((r,), dtype=torch.int32, device=dev)
        if bwq:
            dn.moe_prep1q(bpp, brp, state["pre_expert_gain"], state["router_bias"], ROUTER_MULTIPLIER,
                          int(wg or MB2_MIN_TOKENS <= tokens <= MB2_MAX_TOKENS), expert_input, topk_ids, tw)
        elif tokens >= PREP1_MIN_TOKENS:
            dn.moe_prep1(pr, state["pre_expert_gain"], state["router_bias"], ROUTER_MULTIPLIER,
                         int(wg or MB2_MIN_TOKENS <= tokens <= MB2_MAX_TOKENS), expert_input, topk_ids, tw)
        else:
            (dn.moe_prep8 if tokens <= 8 else dn.moe_prep)(
                pr, state["pre_expert_gain"], state["router_bias"], data["local_start"], tt,
                ROUTER_MULTIPLIER, int(wg), expert_input, topk_ids, tw, items, perm)
        ctr = None
        if ((wg and tokens >= MB_WG_MIN_TOKENS) or tokens <= SK_MAX_TOKENS
                or MB2_MIN_TOKENS <= tokens <= MB2_MAX_TOKENS):
            pass
        elif wg and tokens >= WG_FUSED_MIN_TOKENS:
            ctr = torch.empty((max_items + 2,), dtype=torch.int32, device=dev)
            _ext().route_wg(topk_ids, data["local_start"], items, perm, ctr, tt)
        elif tokens > 8:
            _ext().route(topk_ids, data["local_start"], items, perm, tt)
        if tokens <= MK_MAX_TOKENS:
            expert_output = _experts_mk(expert_input, tw, topk_ids, data["local_start"], state)
        elif MB2_MIN_TOKENS <= tokens <= MB2_MAX_TOKENS:
            expert_output = _experts_mb2(expert_input, tw, topk_ids, data["local_start"], state, permuted=True)
        elif tokens <= SK_MAX_TOKENS:
            expert_output = _experts_sk(expert_input, tw, topk_ids, data["local_start"], state)
        elif wg and tokens >= MB_WG_MIN_TOKENS:
            expert_output = _experts_mb_wg(expert_input, tw, topk_ids, data["local_start"], state)
        else:
            expert_output = _experts_listed(expert_input, tw, topk_ids, items, perm, tt, True,
                                            data["local_start"], state, wg, ctr)
    elif use_mma:
        expert_input, logits = _split_pooler_router(pr, state["pre_expert_gain"], tokens > GEMV_MAX_TOKENS)
        topk_weights, topk_ids = state["routing"](None, logits, TOP_K, True)
        expert_output = _experts_mma(expert_input, topk_weights, topk_ids, data["local_start"], state)
    else:
        expert_input, logits = _split_pooler_router(pr, state["pre_expert_gain"], False)
        topk_weights, topk_ids = state["routing"](None, logits, TOP_K, True)
        # This GPU's experts start at local_start: as SGLang's expert_map on that EP rank.
        local_ids = (topk_ids - data["local_start"]) % N_EXPERTS
        expert_output = _experts_marlin(expert_input, topk_weights, local_ids, state)
    # Up to 8 tokens only this GPU's slice of the unpooler (all-gather: identity, the rest zero).
    unp = dense["unpooler"][:n_u] if n_u < HIDDEN else dense["unpooler"]
    if fused:
        y, gss, tw = expert_output
        dn.dgemv_norm(state["packed"]["u"], y, gss, tw, topk_ids, state["post_expert_gain"], data["local_start"],
                      state["mk"]["ecnt"], accs["u"], n_u, D_EXPERT, tokens, *(MK_FUSE_U1_CFG if tokens == 1 else MK_FUSE_U_CFG), POST_NORM_EPS)
        ffn_output = accs["u"]
    else:
        ffn_output = proj(expert_output.contiguous(), "u", unp, n_u)

    # Post-FFN boundary, with the next layer's pre-attention norm.
    next_stream = torch.empty((tokens, HIDDEN), dtype=torch.float32, device=dev)
    next_attn_input = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=dev)
    boundary(stream, ffn_output, n_u, coef["post_ffn"], 1, coef["a2"], coef["b2"], coef["next_attn"],
             next_stream, next_attn_input)
    return next_attn_input, next_stream, topk_ids


def _kernel_fn_sglang(data, state):
    cfg = data["config"]
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    dense = state["dense"]
    # Attention: MuseSpark1xAttention.forward.
    qkv = _gemm(data["attn_input"], dense["qkv_gate"])
    if cfg["rope_theta"]:
        q, k = state["qk_norm"](qkv, data["positions"], state["cos_sin"])
    else:
        q, k = state["qk_norm"](qkv)
    v = qkv[:, hq * d + hkv * d: hq * d + 2 * hkv * d]
    gate = qkv[:, hq * d + 2 * hkv * d:]
    k_cache, v_cache = data["k_cache"], data["v_cache"]
    scaled = cfg["kv_scale"] != 1.0
    k = k.reshape(tokens, hkv * d)
    if scaled:
        k, v = k / data["k_scale"], v / data["v_scale"]
    # The pool keeps FP8 rows as bytes; slot 0 is a live row here (SGLang reserves it for padding).
    store_cache(k.to(FP8).view(torch.uint8), v.to(FP8).view(torch.uint8),
                k_cache.view(-1, hkv * d).view(torch.uint8), v_cache.view(-1, hkv * d).view(torch.uint8),
                data["cache_loc"], reserved_skip_index=-1)
    window = cfg["window"]
    descale = {}
    if scaled:
        descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
                       v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv))
    out = flash_attn_with_kvcache(
        q=q.view(tokens, hq, d).to(FP8),
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=data["page_table"],
        cache_seqlens=data["cache_seqlens"],
        cu_seqlens_q=data["cu_seqlens_q"],
        max_seqlen_q=length,
        softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"],
        causal=True,
        window_size=(window - 1, 0) if window else (-1, -1),
        scheduler_metadata=data["scheduler_metadata"],
        **descale,
    )
    if isinstance(out, tuple):
        out = out[0]
    o = state["o_norm_gate"](out.reshape(tokens, hq * d).to(torch.bfloat16), gate)
    attn_output = _gemm(o, dense["o"])  # all-reduce: identity

    # Post-attention boundary, router and MoE block: MuseSpark1xMoE._forward_experts.
    ffn_input, stream, _ = state["attn_boundary"](
        data["stream"], attn_output, branch_dtype=torch.bfloat16, router_dtype=None)
    # Pooler and router (BF16 hi + lo, FP32 accumulation) in one GEMM.
    pr = torch.mm(ffn_input, state["pooler_router"].t(), out_dtype=torch.float32)
    use_mma = tokens <= MOE_MMA_MAX_TOKENS
    expert_input, logits = _split_pooler_router(pr, state["pre_expert_gain"],
                                                use_mma and tokens > GEMV_MAX_TOKENS)
    topk_weights, topk_ids = state["routing"](None, logits, TOP_K, True)
    # all-reduce: identity
    if use_mma:
        expert_output = _experts_mma(expert_input, topk_weights, topk_ids, data["local_start"], state)
    else:
        # This GPU's experts start at local_start: as SGLang's expert_map on that EP rank.
        local_ids = (topk_ids - data["local_start"]) % N_EXPERTS
        expert_output = _experts_marlin(expert_input, topk_weights, local_ids, state)
    if tokens <= SLICED_UNPOOL_MAX_TOKENS:
        unpooled = _gemm(expert_output, dense["unpooler"][:UNPOOL_SLICE])
        ffn_output = F.pad(unpooled, (0, HIDDEN - UNPOOL_SLICE))  # all-gather: identity
    else:
        ffn_output = _gemm(expert_output, dense["unpooler"])

    # Post-FFN boundary, with the next layer's pre-attention norm.
    next_attn_input, stream, _ = state["ffn_boundary"](stream, ffn_output, branch_dtype=torch.bfloat16)
    return next_attn_input, stream, topk_ids
