# okc: problem=muse_decode_layer
"""Muse decoder layer: SGLang's modules, with the routed experts replaced by custom NVFP4 CUDA kernels."""


from typing import TypedDict

import os
import types
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn.functional as F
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
# MuseSpark1xFp4Experts' candidates, smallest first.
BLOCK_SIZE_M_CANDIDATES = (8, 16, 32, 48, 64)
ROPE_POSITIONS = 1 << 21
ROPE_THETA = 500_000.0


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


CUDA_SRC = r"""
#include <torch/extension.h>
#include <cooperative_groups.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#define TOP_K 8

// Verify blocks share this fixed table to avoid repeated scale conversion.
__device__ __align__(16) const uint32_t universal_scale_lut[256] = {SCALE_TABLE_VALUES};

__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t s) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&s));
  return *reinterpret_cast<uint32_t*>(&r);
}

// This turns positive normal E4M3 bytes 2P and 2P + 1 into two BF16 scale halves times 2^119.
template <int P>
__device__ __forceinline__ uint32_t eng_scale2(uint32_t sw) { return __byte_perm(sw, 0, P ? 0x4342 : 0x4140) * 16u + 0x77807780u; }

// ptxas folds these half broadcasts into HMUL2 operand selectors, so they add no instruction.
__device__ __forceinline__ uint32_t bf_lo2(uint32_t t) {
  const __nv_bfloat162 r = __low2bfloat162(*reinterpret_cast<const __nv_bfloat162*>(&t));
  return *reinterpret_cast<const uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bf_hi2(uint32_t t) {
  const __nv_bfloat162 r = __high2bfloat162(*reinterpret_cast<const __nv_bfloat162*>(&t));
  return *reinterpret_cast<const uint32_t*>(&r);
}

__device__ __forceinline__ void dq_word(uint32_t v, uint32_t s, uint32_t* out) {
  // A packed word holds four BF16 pairs of E2M1 codes (scaled by 2^-126): one in place, two rotated, one spread.
  constexpr uint32_t PAIR = 0x81C081C0u;
  out[0] = hmul2(v & PAIR, s);
  out[1] = hmul2(__funnelshift_r(v, v, 22) & PAIR, s);
  out[2] = hmul2(__funnelshift_r(v, v, 19) & PAIR, s);
  // One multiply by 2^2 + 2^7 + 2^12 moves the fourth pair's bits, because its three shifted copies never overlap.
  out[3] = hmul2(((v & 0x001B001Bu) * 0x1084u) & PAIR, s);
}

__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
  const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(src));
}

__device__ __forceinline__ void cp_async4(void* dst, const void* src) {
  const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(d), "l"(src));
}

// These copies take a shared-memory address that the caller converts first.
__device__ __forceinline__ void cp_async16s(uint32_t d, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(src));
}

__device__ __forceinline__ void cp_async4s(uint32_t d, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(d), "l"(src));
}

// Expert weights stream once per call, so evict_first keeps the dirty lines of earlier kernels in L2.
__device__ __forceinline__ void cp_async16w(uint32_t d, const void* src) {
  uint64_t pol;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" :: "r"(d), "l"(src), "l"(pol));
}

__device__ __forceinline__ void cp_async4w(uint32_t d, const void* src) {
  uint64_t pol;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 4, %2;\n" :: "r"(d), "l"(src), "l"(pol));
}

// Stores to this call's scratch buffers keep L2 evict_last, because a later stage of the same call reads them.
__device__ __forceinline__ uint64_t call_policy() {
  uint64_t policy;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
  return policy;
}

__device__ __forceinline__ void st_call(float* p, float v, uint64_t policy) {
  asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;" :: "l"(p), "r"(__float_as_uint(v)), "l"(policy) : "memory");
}

__device__ __forceinline__ void st_call(__nv_bfloat16* p, __nv_bfloat16 v, uint64_t policy) {
  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;" :: "l"(p), "h"(__bfloat16_as_ushort(v)), "l"(policy) : "memory");
}

__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n"); }

// Programmatic dependent launch lets a kernel wait for the previous kernel's results and lets the next kernel start early.
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }

// Each fused block signals completion after its output stores.
__device__ __forceinline__ void signal_done(int* c) { asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" :: "l"(c) : "memory"); }

// Each fused block waits for the required producer count.
__device__ __forceinline__ void wait_done(const int* c, int need) {
  if (threadIdx.x == 0) {
    int v;
    // A complete count needs only this acquire load.
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(c) : "memory");
    if (v < need) {
      // One acquire load after the relaxed polls gives the acquire without a full fence.
      while (true) {
        __nanosleep(64);
        asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(c) : "memory");
        if (v >= need) break;
      }
      asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(c) : "memory");
    }
  }
  __syncthreads();
}

// Chain-written activations use the coherent L1 path, not the read-only path.
template <bool FUSED>
__device__ __forceinline__ uint4 ld_x(const uint4* p) { return __ldca(p); }

template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

// Writes meta = [n_items, n_lead, (expert, first, end) x max_items, route_tok, route_pos]; n_lead items precede full groups.
__global__ void route_kernel(const int* topk_ids, int routes, int local_start, int lc, int gt, int st,
                             int max_items, int* __restrict__ meta, const int* __restrict__ lsp) {
  auto lid = [&](int i) { return lsp ? (topk_ids[i] - *lsp) & 255 : topk_ids[i] - local_start; };
  pdl_wait();
  pdl_trigger();
  extern __shared__ int sm[];
  int* cnt = sm;
  int* base = sm + lc;
  int* items = meta + 2;
  int* route_tok = items + 3 * max_items;
  int* route_pos = route_tok + routes;
  for (int i = threadIdx.x; i <= max_items + routes / TOP_K; i += blockDim.x) route_pos[routes + i] = 0;
  for (int i = threadIdx.x; i < lc; i += blockDim.x) cnt[i] = 0;
  __syncthreads();
  // Each thread keeps four expert indices and four route ranks for the final pass.
  constexpr int RPT = 4;
  int le[RPT], rk[RPT];
#pragma unroll
  for (int k = 0; k < RPT; ++k) {
    const int i = threadIdx.x + k * blockDim.x;
    le[k] = i < routes ? lid(i) : -1;
    rk[k] = le[k] >= 0 && le[k] < lc ? atomicAdd(&cnt[le[k]], 1) : -1;
  }
  for (int i = threadIdx.x + RPT * blockDim.x; i < routes; i += blockDim.x) {
    const int e = lid(i);
    route_pos[i] = (e >= 0 && e < lc) ? atomicAdd(&cnt[e], 1) : -1;
  }
  __syncthreads();
  // The first warp scans token and item counts of 32 experts at a time to find each expert's offsets.
  if (threadIdx.x < 32) {
    const int lane = threadIdx.x;
    // Engine 64-token groups move a last group of at most 32 tokens into the lead items.
    auto has_rem = [&](int c) { return gt == 64 && c > st && c % 64 > 0 && c % 64 <= 32; };
    // A first pass counts the experts of at most st tokens, whose single items go before all other items.
    int n_small = 0, n_short = 0, n_rem = 0, n_rw = 0;
    for (int e0 = 0; e0 < lc; e0 += 32) {
      const int c = e0 + lane < lc ? cnt[e0 + lane] : 0;
      n_small += __popc(__ballot_sync(0xffffffffu, c > 0 && c <= st));
      n_short += __popc(__ballot_sync(0xffffffffu, c > 0 && c <= min(st, 8)));
      n_rem += __popc(__ballot_sync(0xffffffffu, has_rem(c)));
      n_rw += __popc(__ballot_sync(0xffffffffu, has_rem(c) && c % 64 > 8));
    }
    // Engine lead items alternate 9-32-token and 1-8-token items in the backward visit, so wide units share byte-bound rounds.
    auto lead_at = [&](int k, int cls, int rank) {
      if (gt != 64) return k;
      const int n0 = n_small - n_short + n_rw, n1 = n_small + n_rem - n0, r = (cls ? n1 : n0) - 1 - rank, m = min(n0, n1);
      return n0 + n1 - 1 - (r < m ? 2 * r + cls : m + r);
    };
    int n = 0, n_s = 0, n_l = 0, n_r = 0, n_rwr = 0, o = 0;
    for (int e0 = 0; e0 < lc; e0 += 32) {
      const int e = e0 + lane, c = e < lc ? cnt[e] : 0, small = c > 0 && c <= st, rem = has_rem(c);
      const int ni = small ? 0 : (c + gt - 1) / gt - rem;
      const unsigned sb = __ballot_sync(0xffffffffu, small), sl = __ballot_sync(0xffffffffu, small && c > 8);
      const unsigned rb = __ballot_sync(0xffffffffu, rem), rwb = __ballot_sync(0xffffffffu, rem && c % 64 > 8);
      int cs = c, ns = ni;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int ct = __shfl_up_sync(0xffffffffu, cs, d), nt = __shfl_up_sync(0xffffffffu, ns, d);
        if (lane >= d) {
          cs += ct;
          ns += nt;
        }
      }
      const int ob = o + cs - c, nb = n_small + n_rem + n + ns - ni;
      if (e < lc) base[e] = ob;
      if (rem) {
        const unsigned lower = (1u << lane) - 1;
        const int wide = c % 64 > 8;
        const int k = lead_at(n_small + n_r + __popc(rb & lower), !wide,
                              wide ? n_small - n_short + n_rwr + __popc(rwb & lower) : n_short + n_r - n_rwr + __popc(rb & ~rwb & lower));
        items[3 * k] = e;
        items[3 * k + 1] = ob + ni * gt;
        items[3 * k + 2] = ob + c;
      }
      if (small) {
        // Items of up to 8 tokens come first, so the reverse engine visit runs the 9-32-token items earlier.
        const unsigned lower = (1u << lane) - 1;
        const int k0 = c > 8 ? n_short + n_l + __popc(sl & lower) : n_s + __popc(sb & ~sl & lower);
        const int k = lead_at(k0, c <= 8, c > 8 ? k0 - n_short : k0);
        items[3 * k] = e;
        items[3 * k + 1] = ob;
        items[3 * k + 2] = ob + c;
      }
      n_s += __popc(sb & ~sl);
      n_l += __popc(sl);
      n_r += __popc(rb);
      n_rwr += __popc(rwb);
      for (int k = 0; k < ni; ++k) {
        items[3 * (nb + k)] = e;
        items[3 * (nb + k) + 1] = ob + k * gt;
        items[3 * (nb + k) + 2] = ob + min((k + 1) * gt, c);
      }
      o += __shfl_sync(0xffffffffu, cs, 31);
      n += __shfl_sync(0xffffffffu, ns, 31);
    }
    if (lane == 0) {
      meta[0] = n_small + n_rem + n;
      meta[1] = n_small + n_rem;
    }
  }
  __syncthreads();
#pragma unroll
  for (int k = 0; k < RPT; ++k) {
    const int i = threadIdx.x + k * blockDim.x;
    if (i < routes) {
      const int p = rk[k] >= 0 ? base[le[k]] + rk[k] : -1;
      route_pos[i] = p;
      if (p >= 0) route_tok[p] = i / TOP_K;
    }
  }
  for (int i = threadIdx.x + RPT * blockDim.x; i < routes; i += blockDim.x) {
    const int rank = route_pos[i];
    if (rank >= 0) {
      const int p = base[lid(i)] + rank;
      route_pos[i] = p;
      route_tok[p] = i / TOP_K;
    }
  }
}

constexpr int LOGIT_PARTS = 16;
// Two parts mean joint GEMM rows: 4096 pooler columns, then the router hi and lo columns.
constexpr int JOINT_PARTS = 2, JOINT_LD = 4096 + 2 * 256;

// This order-preserving key maps -0 and +0 to one value, as a float compare does.
__device__ __forceinline__ unsigned rt_ord(float k) {
  const unsigned bits = __float_as_uint(k == 0.f ? 0.f : k);
  return bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
}

// Lane l owns experts 8l to 8l + 7, so the lowest tie-ballot lane holds the lowest expert id.
template <int PARTS>
__device__ __forceinline__ void rt_keys(const float* logits, float4 bias0, float4 bias1, int token, int tokens,
                                        unsigned* s_ord, float* s_sc, unsigned (&h)[8]) {
  const int lane = threadIdx.x & 31;
  // K-split logits arrive as [parts, tokens, 256], and all loads issue before the in-order adds.
  float4 q[PARTS][2];
#pragma unroll
  for (int p = 0; p < PARTS; ++p) {
    const float* src = PARTS == JOINT_PARTS ? logits + (size_t)token * JOINT_LD + 4096 + p * 256 + lane * 8
                                            : logits + ((size_t)p * tokens + token) * 256 + lane * 8;
    q[p][0] = *(const float4*)src;
    q[p][1] = *(const float4*)(src + 4);
  }
#pragma unroll
  for (int p = 1; p < PARTS; ++p)
#pragma unroll
    for (int v = 0; v < 2; ++v) q[0][v].x += q[p][v].x, q[0][v].y += q[p][v].y, q[0][v].z += q[p][v].z, q[0][v].w += q[p][v].w;
  const float g[8] = {q[0][0].x, q[0][0].y, q[0][0].z, q[0][0].w, q[0][1].x, q[0][1].y, q[0][1].z, q[0][1].w};
  const float b[8] = {bias0.x, bias0.y, bias0.z, bias0.w, bias1.x, bias1.y, bias1.z, bias1.w};
  float s[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float z = (0.f - g[i] * 0.1767766952966369f) * 1.4426950408889634f;
    float e;
    asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(z));
    s[i] = __fdividef(1.f, e + 1.f);
    float key = b[i];
    key += s[i];
    h[i] = rt_ord(key);
  }
  *(uint4*)(s_ord + lane * 8) = make_uint4(h[0], h[1], h[2], h[3]);
  *(uint4*)(s_ord + lane * 8 + 4) = make_uint4(h[4], h[5], h[6], h[7]);
  *(float4*)(s_sc + lane * 8) = make_float4(s[0], s[1], s[2], s[3]);
  *(float4*)(s_sc + lane * 8 + 4) = make_float4(s[4], s[5], s[6], s[7]);
}

// These 19 compare-exchange steps are the optimal sort of eight values from high to low.
template <typename T>
__device__ __forceinline__ void sort8_desc(T (&h)[8]) {
#define RT_CAS(a, b) { const T x_ = h[a] > h[b] ? h[a] : h[b]; h[b] = h[a] > h[b] ? h[b] : h[a]; h[a] = x_; }
  RT_CAS(0, 2) RT_CAS(1, 3) RT_CAS(4, 6) RT_CAS(5, 7)
  RT_CAS(0, 4) RT_CAS(1, 5) RT_CAS(2, 6) RT_CAS(3, 7)
  RT_CAS(0, 1) RT_CAS(2, 3) RT_CAS(4, 5) RT_CAS(6, 7)
  RT_CAS(2, 4) RT_CAS(3, 5)
  RT_CAS(1, 4) RT_CAS(3, 6)
  RT_CAS(1, 2) RT_CAS(3, 4) RT_CAS(5, 6)
#undef RT_CAS
}

// FAST pops every lane that holds the maximum and flags ties between lanes for an exact rerun.
template <bool FAST>
__device__ __forceinline__ bool rt_rounds(unsigned (&h)[8], unsigned& my_v, int& my_w, int& my_j) {
  const int lane = threadIdx.x & 31;
  const unsigned lt = (1u << lane) - 1u;
  unsigned prev_v = 0u, tie = 0u;
  int prev_w = -1, run = 0;
  my_v = 0u;
  my_w = 0;
  my_j = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const unsigned best = __reduce_max_sync(0xffffffffu, h[0]);
    const bool eq = h[0] == best;
    const unsigned bal = __ballot_sync(0xffffffffu, eq);
    const bool pop = FAST ? eq : (eq && !(bal & lt));
    if (FAST) tie |= bal & (bal - 1);
    const int w = __ffs(bal) - 1;
#pragma unroll
    for (int i = 0; i < 7; ++i)
      if (i + k <= 6) h[i] = pop ? h[i + 1] : h[i];
    run = (best == prev_v && w == prev_w) ? run + 1 : 0;
    prev_v = best;
    prev_w = w;
    if (lane == k) {
      my_v = best;
      my_w = w;
      my_j = run;
    }
  }
  return tie != 0u;
}

// Lanes 0-7 map each round's key, owner lane and repeat count to an expert id and a weight.
__device__ __forceinline__ int rt_finish(unsigned my_v, int my_w, int my_j, const unsigned* s_ord, const float* s_sc,
                                         float* topk_w, int* topk_ids, int token, bool keep) {
  const int lane = threadIdx.x & 31;
  __syncwarp();
  int out_id = 0;
  float out_score = 0.f;
  if (lane < 8) {
    const uint4 q0 = *(const uint4*)(s_ord + my_w * 8), q1 = *(const uint4*)(s_ord + my_w * 8 + 4);
    unsigned m = (q0.x == my_v) | (q0.y == my_v) << 1 | (q0.z == my_v) << 2 | (q0.w == my_v) << 3 |
                 (q1.x == my_v) << 4 | (q1.y == my_v) << 5 | (q1.z == my_v) << 6 | (q1.w == my_v) << 7;
#pragma unroll
    for (int r = 0; r < 7; ++r)
      if (r < my_j) m &= m - 1;
    out_id = my_w * 8 + __ffs(m) - 1;
    out_score = s_sc[out_id];
  }
  float score_sum = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) score_sum += __shfl_sync(0xffffffffu, out_score, k);
  if (lane < 8 && keep) {
    const float inv_sum = __fdividef(1.f, score_sum + 1e-15f);
    topk_ids[token * 8 + lane] = out_id;
    topk_w[token * 8 + lane] = out_score * inv_sum;
  }
  return out_id;
}

template <int PARTS>
__device__ __forceinline__ int top8_rb(const float* logits, float4 bias0, float4 bias1, float* topk_w, int* topk_ids,
                                       int token, int tokens, unsigned* s_ord, float* s_sc, bool keep) {
  unsigned h[8], hs[8], my_v;
  int my_w, my_j;
  rt_keys<PARTS>(logits, bias0, bias1, token, tokens, s_ord, s_sc, h);
  sort8_desc(h);
#pragma unroll
  for (int i = 0; i < 8; ++i) hs[i] = h[i];
  if (rt_rounds<true>(h, my_v, my_w, my_j)) rt_rounds<false>(hs, my_v, my_w, my_j);
  return rt_finish(my_v, my_w, my_j, s_ord, s_sc, topk_w, topk_ids, token, keep);
}

// Each key carries its slot through the sort and the rounds, so only ties need the key search.
template <int PARTS>
__device__ __forceinline__ int top8_rc(const float* logits, float4 bias0, float4 bias1, float* topk_w, int* topk_ids,
                                       int token, int tokens, unsigned* s_ord, float* s_sc, bool keep) {
  const int lane = threadIdx.x & 31;
  unsigned h[8], hs[8];
  int p[8];
  rt_keys<PARTS>(logits, bias0, bias1, token, tokens, s_ord, s_sc, h);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    hs[i] = h[i];
    p[i] = i;
  }
#define RT_CASP(x, y) { const bool sw_ = h[y] > h[x]; const unsigned a_ = sw_ ? h[y] : h[x], b_ = sw_ ? h[x] : h[y]; \
    const int c_ = sw_ ? p[y] : p[x], d_ = sw_ ? p[x] : p[y]; h[x] = a_; h[y] = b_; p[x] = c_; p[y] = d_; }
  RT_CASP(0, 2) RT_CASP(1, 3) RT_CASP(4, 6) RT_CASP(5, 7)
  RT_CASP(0, 4) RT_CASP(1, 5) RT_CASP(2, 6) RT_CASP(3, 7)
  RT_CASP(0, 1) RT_CASP(2, 3) RT_CASP(4, 5) RT_CASP(6, 7)
  RT_CASP(2, 4) RT_CASP(3, 5)
  RT_CASP(1, 4) RT_CASP(3, 6)
  RT_CASP(1, 2) RT_CASP(3, 4) RT_CASP(5, 6)
#undef RT_CASP
  bool dup = false;
#pragma unroll
  for (int i = 0; i < 7; ++i) dup |= h[i] == h[i + 1];
  unsigned tie = __ballot_sync(0xffffffffu, dup);
  unsigned my_v = 0u;
  int my_w = 0, my_p = 0, my_j = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const unsigned best = __reduce_max_sync(0xffffffffu, h[0]);
    const bool pop = h[0] == best;
    const unsigned bal = __ballot_sync(0xffffffffu, pop);
    tie |= bal & (bal - 1);
    const int w = __ffs(bal) - 1;
    const int pk = __shfl_sync(0xffffffffu, p[0], w);
#pragma unroll
    for (int i = 0; i < 7; ++i)
      if (i + k <= 6) {
        h[i] = pop ? h[i + 1] : h[i];
        p[i] = pop ? p[i + 1] : p[i];
      }
    if (lane == k) {
      my_w = w;
      my_p = pk;
    }
  }
  if (tie) {
    sort8_desc(hs);
    rt_rounds<false>(hs, my_v, my_w, my_j);
    return rt_finish(my_v, my_w, my_j, s_ord, s_sc, topk_w, topk_ids, token, keep);
  }
  __syncwarp();
  const int out_id = my_w * 8 + my_p;
  const float out_score = lane < 8 ? s_sc[out_id] : 0.f;
  float score_sum = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) score_sum += __shfl_sync(0xffffffffu, out_score, k);
  if (lane < 8 && keep) {
    const float inv_sum = __fdividef(1.f, score_sum + 1e-15f);
    topk_ids[token * 8 + lane] = out_id;
    topk_w[token * 8 + lane] = out_score * inv_sum;
  }
  return out_id;
}

// Clusters use the token grouping of the next expert kernels.
template <int TPB, int GROUP_TOKENS, int SPLIT_TOKENS, int PARTS = 1>
__global__ void __launch_bounds__(TPB * 32 + (TPB == 4 ? 32 : 0), TPB == 8 ? 6 : 1)
routing_cluster(const float* logits, const float* __restrict__ bias, float* __restrict__ topk_w,
                int* __restrict__ topk_ids, int* __restrict__ meta, const int* __restrict__ local_start, int tokens) {
  __shared__ int local_ids[TPB * 8];
  __shared__ __align__(16) int counts[TPB / 4][32], received[TPB * 2][TPB == 4 ? 32 : TPB == 8 ? 4 : 8];
  __shared__ __align__(16) unsigned s_ord[TPB + (TPB == 4)][256];
  __shared__ __align__(16) float s_sc[TPB + (TPB == 4)][256];
  __shared__ uint64_t full;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int token = blockIdx.x * TPB + warp, first = *local_start;
  const float4 bias0 = *(const float4*)(bias + lane * 8);
  const float4 bias1 = *(const float4*)(bias + lane * 8 + 4);
  const uint32_t full_s = static_cast<uint32_t>(__cvta_generic_to_shared(&full));
  if (tid < TPB * 8) counts[warp][lane] = 0;
  if (gridDim.x > 1) {
    if (tid == 0) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n"
                   "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                   "fence.mbarrier_init.release.cluster;" :: "r"(full_s), "r"(static_cast<uint32_t>(gridDim.x * (TPB == 4 ? 128 : TPB == 8 ? 16 : 32))) : "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  // A spare warp runs the top-8 code on prepare() bias before its wait to warm the instruction cache (RQ-VS-2).
  const bool spare = warp == TPB;
  if (!spare) {
    pdl_wait();
    pdl_trigger();
  }
  if (spare || token < tokens) {
    const int id = TPB == 4 ? top8_rc<PARTS>(spare ? bias : logits, bias0, bias1, topk_w, topk_ids, spare ? 0 : token,
                                             spare ? 0 : tokens, s_ord[warp], s_sc[warp], !spare)
                            : top8_rb<PARTS>(logits, bias0, bias1, topk_w, topk_ids, token, tokens, s_ord[warp], s_sc[warp], true);
    if (lane < 8 && !spare) local_ids[warp * 8 + lane] = (id - first) & 255;
  } else if (lane < 8) {
    local_ids[warp * 8 + lane] = 256;
  }
  if (spare) {
    pdl_wait();
    pdl_trigger();
  }
  __syncthreads();
  int expert = 256, local_rank = 0;
  if (tid < TPB * 8) {
    expert = local_ids[tid];
    // Six ballots replace match_any, because only local experts below 32 use the peer mask.
    unsigned peers = __ballot_sync(0xffffffffu, expert < 32);
#pragma unroll
    for (int b = 0; b < 5; ++b) {
      const unsigned bb = __ballot_sync(0xffffffffu, (expert >> b) & 1);
      peers &= (expert >> b) & 1 ? bb : ~bb;
    }
    const int leader = __ffs(peers) - 1;
    local_rank = __popc(peers & ((1u << lane) - 1));
    if (expert < 32 && lane == leader) counts[warp][expert] = __popc(peers);
    __syncwarp();
  }
  uint4 packet = {}, packet2 = {};
  int own = 0;
  if constexpr (TPB == 16) {
    __syncthreads();
    // Per-warp counts fix the route order: each warp's four tokens come after those of lower warps.
#pragma unroll
    for (int w = 0; w < 3; ++w)
      if (w < warp && expert < 32) local_rank += counts[w][expert];
    own = counts[0][lane] + counts[1][lane] + counts[2][lane] + counts[3][lane];
    if (tid < 32) {
      // Sixteen tokens allow expert counts up to sixteen, so each count takes one byte.
      unsigned packed = static_cast<unsigned>(own) << (8 * (lane & 3));
      packed |= __shfl_xor_sync(0xffffffffu, packed, 1);
      packed |= __shfl_xor_sync(0xffffffffu, packed, 2);
      packet = make_uint4(__shfl_sync(0xffffffffu, packed, 0), __shfl_sync(0xffffffffu, packed, 4),
                          __shfl_sync(0xffffffffu, packed, 8), __shfl_sync(0xffffffffu, packed, 12));
      packet2 = make_uint4(__shfl_sync(0xffffffffu, packed, 16), __shfl_sync(0xffffffffu, packed, 20),
                           __shfl_sync(0xffffffffu, packed, 24), __shfl_sync(0xffffffffu, packed, 28));
    }
  } else if constexpr (TPB > 4) {
    __syncthreads();
    // Per-warp counts fix the route order: tokens of warp 0 come before tokens of warp 1.
    if (warp == 1 && expert < 32) local_rank += counts[0][expert];
    own = counts[0][lane] + counts[1][lane];
    if (tid < 32) {
      // Eight tokens limit each expert count to eight, so four bits preserve every count.
      unsigned packed = static_cast<unsigned>(own) << (4 * (lane & 7));
#pragma unroll
      for (int d = 4; d; d >>= 1) packed |= __shfl_xor_sync(0xffffffffu, packed, d);
      packet = make_uint4(__shfl_sync(0xffffffffu, packed, 0), __shfl_sync(0xffffffffu, packed, 8),
                          __shfl_sync(0xffffffffu, packed, 16), __shfl_sync(0xffffffffu, packed, 24));
    }
  }
  if (gridDim.x > 1) {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (tid < (TPB == 4 ? 8 : TPB == 8 ? 1 : 2)) {
      uint4 v;
      if constexpr (TPB == 4) v = reinterpret_cast<const uint4*>(counts[0])[tid];
      else if constexpr (TPB == 16) v = tid ? packet2 : packet;
      else v = packet;
      const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&received[blockIdx.x][tid * 4]));
      for (int r = 0; r < gridDim.x; ++r) {
        asm volatile("{\n .reg .b32 a, m;\n mapa.shared::cluster.u32 a, %0, %6;\n mapa.shared::cluster.u32 m, %1, %6;\n"
                     " st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [a], {%2, %3, %4, %5}, [m];\n}\n"
                     :: "r"(dst), "r"(full_s), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(r) : "memory");
      }
    }
    asm volatile("{\n .reg .pred p;\n W%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n @!p bra W%=;\n}\n"
                 :: "r"(full_s) : "memory");
    // A block arrives only after its incoming stores finish.
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  const int routes = tokens * 8, max_items = min(32, routes) + routes / GROUP_TOKENS;
  int* items = meta + 2;
  int* route_tok = items + 3 * max_items;
  int* route_pos = route_tok + routes;
  for (int i = blockIdx.x * blockDim.x + tid; i <= max_items + tokens; i += gridDim.x * blockDim.x)
    route_pos[routes + i] = 0;
  const int row = blockIdx.x * TPB + tid / 8;
  int pos = -1;
  if (tid < TPB * 8) {
    int count = 0, prior = 0;
#pragma unroll
    for (int r = 0; r < TPB * 2; ++r) {
      if (r < gridDim.x) {
        int c = TPB > 4 ? own : counts[0][lane];
        if (gridDim.x > 1) {
          if constexpr (TPB == 4) c = received[r][lane];
          else if constexpr (TPB == 16) c = (static_cast<unsigned>(received[r][lane / 4]) >> (8 * (lane & 3))) & 255;
          else c = (static_cast<unsigned>(received[r][lane / 8]) >> (4 * (lane & 7))) & 15;
        }
        count += c;
        if (r < blockIdx.x) prior += c;
      }
    }
    const bool small = SPLIT_TOKENS > 0 && count > 0 && count <= SPLIT_TOKENS;
    const unsigned small_set = __ballot_sync(0xffffffffu, small);
    // As in route_kernel, 64-token items move a last group of at most 32 tokens into the lead items.
    const bool rem = GROUP_TOKENS == 64 && count > SPLIT_TOKENS && count % 64 > 0 && count % 64 <= 32;
    const int n_small = __popc(small_set), ni = small ? 0 : (count + GROUP_TOKENS - 1) / GROUP_TOKENS - rem;
    int cs = count, ns = ni;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int ct = __shfl_up_sync(0xffffffffu, cs, d), nt = __shfl_up_sync(0xffffffffu, ns, d);
      if (lane >= d) { cs += ct; ns += nt; }
    }
    const int ob = cs - count;
    const int nb = small ? __popc(small_set & ((1u << lane) - 1)) : n_small + ns - ni;
    const int offset = __shfl_sync(0xffffffffu, ob + prior, expert & 31);
    if (row < tokens && expert < 32) pos = offset + local_rank;
    if (GROUP_TOKENS == 64 && blockIdx.x == 0 && warp == 0) {
      // This block copies the route_kernel lead-item order for 64-token groups and 32 local experts.
      const unsigned lower = (1u << lane) - 1, sl = __ballot_sync(0xffffffffu, small && count > 8);
      const unsigned rb = __ballot_sync(0xffffffffu, rem), rwb = __ballot_sync(0xffffffffu, rem && count % 64 > 8);
      const int n_short = __popc(small_set & ~sl), n_rem = __popc(rb), n0 = n_small - n_short + __popc(rwb);
      const int n1 = n_small + n_rem - n0, m = min(n0, n1);
      auto lead_at = [&](int cls, int rank) {
        const int r = (cls ? n1 : n0) - 1 - rank;
        return n0 + n1 - 1 - (r < m ? 2 * r + cls : m + r);
      };
      if (rem) {
        const int wide = count % 64 > 8;
        const int k = lead_at(!wide, wide ? n_small - n_short + __popc(rwb & lower) : n_short + __popc(rb & ~rwb & lower));
        items[3 * k] = lane;
        items[3 * k + 1] = ob + ni * 64;
        items[3 * k + 2] = ob + count;
      }
      if (small) {
        const int k0 = count > 8 ? n_short + __popc(sl & lower) : __popc(small_set & ~sl & lower);
        const int k = lead_at(count <= 8, count > 8 ? k0 - n_short : k0);
        items[3 * k] = lane;
        items[3 * k + 1] = ob;
        items[3 * k + 2] = ob + count;
      }
      for (int k = 0; k < ni; ++k) {
        const int at = n_small + n_rem + ns - ni + k;
        items[3 * at] = lane;
        items[3 * at + 1] = ob + k * 64;
        items[3 * at + 2] = ob + min((k + 1) * 64, count);
      }
      const int n = __shfl_sync(0xffffffffu, ns, 31);
      if (lane == 0) { meta[0] = n_small + n_rem + n; meta[1] = n_small + n_rem; }
    } else if (blockIdx.x == 0 && (TPB == 4 || warp == 0)) {
      // The engine visits items backward, so 9-32-token items alternate with 1-8-token items to mix compute-heavy units into byte-bound rounds.
      const unsigned wide_set = SPLIT_TOKENS == 32 ? __ballot_sync(0xffffffffu, small && count > 8) : 0u;
      for (int k = 0; k < (small ? 1 : ni); ++k) {
        int at = nb + k;
        if (SPLIT_TOKENS == 32 && small) {
          const int narrow = count <= 8, n0 = __popc(wide_set), n1 = n_small - n0, m = min(n0, n1);
          const int r = __popc((narrow ? small_set & ~wide_set : wide_set) & ~((2u << lane) - 1));
          at = n_small - 1 - (r < m ? 2 * r + narrow : m + r);
        }
        items[3 * at] = lane;
        items[3 * at + 1] = ob + k * GROUP_TOKENS;
        items[3 * at + 2] = ob + min((k + 1) * GROUP_TOKENS, count);
      }
      const int n = __shfl_sync(0xffffffffu, ns, 31);
      if (lane == 0) { meta[0] = n_small + n; meta[1] = n_small; }
    }
  }
  if (tid < TPB * 8 && row < tokens) {
    if (pos >= 0) route_tok[pos] = row;
    route_pos[row * 8 + tid % 8] = pos;
  }
  if (gridDim.x > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

__device__ __forceinline__ void dq_chunk(uint4 w, uint32_t s_lo, uint32_t s_hi, uint32_t (*a)[4]) {
  // This holds A fragments of four mma k-steps for rows r and r + 8 of a lane's 64-column chunk.
  uint32_t d[4][4];
  dq_word(w.x, s_lo, d[0]);
  dq_word(w.y, s_lo, d[1]);
  dq_word(w.z, s_hi, d[2]);
  dq_word(w.w, s_hi, d[3]);
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const int h = s >> 1, pp = (s & 1) * 2;
    a[s][0] = d[h][pp];
    a[s][2] = d[h][pp + 1];
    a[s][1] = d[2 + h][pp];
    a[s][3] = d[2 + h][pp + 1];
  }
}

template <int T>
__device__ __forceinline__ void mma_chunk(float (*acc)[4], uint4 w, uint32_t s_lo, uint32_t s_hi,
                                          const uint4 (*xv)[2], int nt) {
  uint32_t d[4][4];
  dq_word(w.x, s_lo, d[0]);
  dq_word(w.y, s_lo, d[1]);
  dq_word(w.z, s_hi, d[2]);
  dq_word(w.w, s_hi, d[3]);
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const int h = s >> 1, pp = (s & 1) * 2;
    const uint32_t a0 = d[h][pp], a2 = d[h][pp + 1], a1 = d[2 + h][pp], a3 = d[2 + h][pp + 1];
#pragma unroll
    for (int n = 0; n < T; ++n) {
      if (T == 1 || n < nt) {
        const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv[n][h]);
        mma_bf16(acc[n], a0, a1, a2, a3, xw[pp], xw[pp + 1]);
      }
    }
  }
}

constexpr int U = 2;                          // Each pipeline stage holds this many 64-column chunks.
constexpr int STAGE = 2 * U * 32 * 16 + 2 * 32 * 4;  // One warp's stage holds weights [rowgroup][chunk][lane] x 16 B, then scales [rowgroup][lane] x 4 B.

template <int WN, int WK, int T, int NS, int P>
constexpr int gemm_smem() {
  return WN * WK * NS * P * STAGE + 256 * 4 + (WK > 1 ? (WK - 1) * WN * 2 * P * T * 4 * 32 * 4 : 0);
}

// This returns 4 times 6-bit field q of the 48-bit value b:a, a LUT byte offset, for a compile-time q.
__device__ __forceinline__ uint32_t scale6(uint32_t a, uint32_t b, int q) {
  return (q == 0 ? a << 2 : q < 5 ? a >> (6 * q - 2) : q == 5 ? __funnelshift_r(a, b, 28) : b >> (6 * q - 34)) & 0xFCu;
}

// Each warp streams 2P row groups and a K slice through a private cp.async ring.
template <int MODE, int WN, int WK, int T, int NS, int P, bool FUSED, bool REC = false, bool SC6 = false, bool ONEP = false>
__device__ __forceinline__ void gemm_body(
    unsigned bid, const uint4* __restrict__ wq, const uint32_t* __restrict__ wsc, const float* __restrict__ gscale,
    const __nv_bfloat16* xin, const int* meta, void* __restrict__ out, int G, int K, int tiles,
    int local_start, int n_out, int up_rg, const int* direct_ids, int lc, int max_items, int split,
    const __nv_bfloat16* __restrict__ norm_w, float* __restrict__ ss_part, int* cnt, int need) {
  static_assert(WN == 1 && P == 1, "the weight layout holds the block's two row groups as one pair");
  constexpr int NT = WN * WK * 32;
  constexpr int R = 2 * P;          // Each warp has this many row groups.
  constexpr int WS = P * STAGE;     // One warp's stage holds weights [row group][chunk][lane] x 16 B, then scales [row group][lane] x 4 B.
  extern __shared__ __align__(16) uint8_t smem[];
  uint32_t* lut = reinterpret_cast<uint32_t*>(smem + WN * WK * NS * WS);
  float* red = reinterpret_cast<float*>(lut + 256);

  const int tile = bid % tiles;
  // Routing in this call writes both meta and direct_ids.
  if constexpr (!FUSED) pdl_wait();
  // With direct_ids (one token), route j is item j and row j of intermediate buffers, so no routing kernel runs.
  int e, t0, t1, item;
  const int* route_tok = nullptr;
  if (direct_ids) {
    item = bid / tiles;
    e = direct_ids[item];
    if (e - local_start < 0 || e - local_start >= lc) {
      return;
    }
    t0 = item;
    t1 = item + 1;
  } else {
    item = (split == 2 ? meta[1] : 0) + bid / tiles;
    if (item >= meta[split & 1]) {
      return;
    }
    const int* it = meta + 2 + 3 * item;
    e = it[0] + local_start;
    t0 = it[1];
    t1 = it[2];
    route_tok = meta + 2 + 3 * max_items;
  }
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int wn = warp % WN, wk = warp / WN;
  // MODE 1 takes gate row groups [0, P) and up groups [P, 2P), and MODE 2 takes 2P W2 groups.
  int rg[R];
#pragma unroll
  for (int j = 0; j < R; ++j)
    rg[j] = MODE == 1 ? (tile * WN + wn) * P + (j % P) + (j < P ? 0 : up_rg) : (tile * WN + wn) * R + j;
  const int C = K / 64, cpw = C / WK, ng = cpw / U, c_begin = wk * cpw;
  // A record holds a stage's codes then scales, and an SC6 pair holds both stages' 6-bit scales then codes.
  constexpr int RW = R * U * 128 + (SC6 ? 48 : R * 32), CS = REC ? 32 : R * 32;
  constexpr int WSTEP = REC ? (SC6 ? 2 : 1) * RW / 4 : U * R * 32, SSTEP = REC ? (SC6 ? 2 : 1) * RW : R * 32;
  // Under ONEP, row group j copies from a fixed offset of wp[0], so wp[1] is never used.
  const uint4* wp[ONEP ? 1 : R];
  const uint32_t* sp[R];
#pragma unroll
  for (int j = 0; j < R; ++j) {
    const size_t pb = (size_t)e * (G / 2) + tile;
    const uint4* rec = wq + (pb * (C / 2) + c_begin / 2) * (RW / 4);
    if (!ONEP || j == 0)
      wp[j] = REC ? rec + (SC6 ? 24 : 0) + j * U * 32 + lane : wq + (pb * C * R + c_begin * R + j) * 32 + lane;
    sp[j] = REC ? reinterpret_cast<const uint32_t*>(rec) + (SC6 ? (j ? 32 + lane / 2 : lane) : R * U * 128 + j * 32 + lane)
                : wsc + (pb * (C / 2) * R + (c_begin / 2) * R + j) * 32 + lane;
  }
  uint8_t* ring = smem + warp * NS * WS;
  const int r = lane / 4, q = lane % 4;
  const int nt = T == 1 ? 1 : (t1 - t0 + 7) / 8;

  const __nv_bfloat16* xrow[T];
#pragma unroll
  for (int n = 0; n < T; ++n) {
    const int p = t0 + n * 8 + r;
    // Lanes past the item's last token read its last token, whose products land in output columns nobody stores.
    const int pc = min(p, t1 - 1);
    xrow[n] = xin + (size_t)(MODE == 1 ? (direct_ids ? 0 : route_tok[pc]) : pc) * K + c_begin * 64 + q * 16;
  }

  // Compile-time ring slots and per-stage pointer steps keep address math out of the loop.
  const uint32_t ring_s = static_cast<uint32_t>(__cvta_generic_to_shared(ring)) + lane * 16;
  int left = ng;
  auto issue = [&](int slot) {
    if (left > 0) {
#pragma unroll
      for (int j = 0; j < R; ++j) {
        // Under SC6, slot parity equals stage parity, so odd stages read the second half of their stage pair.
#pragma unroll
        for (int u = 0; u < U; ++u)
          cp_async16w(ring_s + slot * WS + (j * U + u) * 512,
                      (ONEP ? wp[0] + j * (REC ? U * 32 : 32) : wp[ONEP ? 0 : j]) + u * CS + (SC6 && slot ? R * U * 32 : 0));
        // Under SC6 each lane copies its pair's high word into its own shared word, so lanes never share a word.
        cp_async4w(ring_s - lane * 12 + slot * WS + R * U * 512 + j * 128, sp[j] + (SC6 && slot ? 48 : 0));
        if (!SC6 || slot == NS - 1) {
          if (!ONEP) wp[ONEP ? 0 : j] += WSTEP;
          sp[j] += SSTEP;
        }
      }
      if (ONEP && (!SC6 || slot == NS - 1)) wp[0] += WSTEP;
      --left;
    }
    cp_async_commit();
  };

  float acc[R][T][4];
#pragma unroll
  for (int i = 0; i < R; ++i)
#pragma unroll
    for (int n = 0; n < T; ++n)
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[i][n][j] = 0.f;

  auto compute = [&](int slot) {
    cp_async_wait<NS - 2>();
    issue((slot + NS - 1) % NS);
    const uint8_t* st = ring + slot * WS;
    const uint32_t* sc = reinterpret_cast<const uint32_t*>(st + R * U * 32 * 16);
    const uint4* ws = reinterpret_cast<const uint4*>(st);
    // scale6 reads only the low 16 bits of fb, so the partner lane's upper half never changes a scale.
    const uint32_t fa = SC6 ? sc[lane] : 0u, fb = SC6 ? sc[32 + lane] >> (16 * (lane & 1)) : 0u;
#pragma unroll
    for (int u = 0; u < U; ++u) {
      uint4 xv[T][2];
#pragma unroll
      for (int n = 0; n < T; ++n) {
        if (T == 1 || n < nt) {
          const uint4* src = reinterpret_cast<const uint4*>(xrow[n] + u * 64);
          xv[n][0] = ld_x<FUSED && MODE == 2>(src);
          xv[n][1] = ld_x<FUSED && MODE == 2>(src + 1);
        }
      }
      // The code dequantizes all row groups first so that consecutive mma instructions use independent accumulators.
      uint32_t a[R][4][4];
#pragma unroll
      for (int j = 0; j < R; ++j) {
        uint32_t s_lo, s_hi;
        if constexpr (SC6) {
          // Field f holds scale byte f + 64, so its table entry sits 256 bytes after entry f.
          const uint8_t* lut6 = reinterpret_cast<const uint8_t*>(lut) + 256;
          s_lo = *reinterpret_cast<const uint32_t*>(lut6 + scale6(fa, fb, j * 4 + u * 2));
          s_hi = *reinterpret_cast<const uint32_t*>(lut6 + scale6(fa, fb, j * 4 + u * 2 + 1));
        } else {
          const uint32_t sv = sc[j * 32 + lane] >> (16 * u);
          s_lo = lut[sv & 0xff];
          s_hi = lut[(sv >> 8) & 0xff];
        }
        dq_chunk(ws[(j * U + u) * 32 + lane], s_lo, s_hi, a[j]);
      }
#pragma unroll
      for (int n = 0; n < T; ++n) {
        if (T > 1 && n >= nt) continue;
        const uint32_t* xw = reinterpret_cast<const uint32_t*>(xv[n]);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int h = k >> 1, pp = (k & 1) * 2;
#pragma unroll
          for (int j = 0; j < R; ++j)
            mma_bf16(acc[j][n], a[j][k][0], a[j][k][1], a[j][k][2], a[j][k][3], xw[4 * h + pp], xw[4 * h + pp + 1]);
        }
      }
    }
  };

#pragma unroll
  for (int g = 0; g < NS - 1; ++g) issue(g);
  // The code builds the table while the first weights are in flight.
  for (int i = threadIdx.x; i < 256; i += NT) {
    __nv_fp8_e4m3 f;
    f.__x = static_cast<__nv_fp8_storage_t>(i);
    // This is the block scale times 2^119, so A = E2M1 * scale * 2^-7 stays in BF16's normal range.
    __nv_bfloat16 b = __float2bfloat16(static_cast<float>(f) * 6.646139978924579e35f);
    uint32_t u = *reinterpret_cast<uint16_t*>(&b);
    lut[i] = u | (u << 16);
  }
  __syncthreads();
  // The norm weights of this block's rows load before the main loop, so the epilogue does not wait for them.
  float nw1[R][2];
#pragma unroll
  for (int j = 0; j < R; ++j)
#pragma unroll
    for (int half = 0; half < 2; ++half)
      nw1[j][half] = MODE == 2 && ss_part ? 1.f + __bfloat162float(norm_w[rg[j] * 16 + r + half * 8]) : 0.f;
  if (MODE == 2 && FUSED) wait_done(cnt + item, need);
  for (int g = 0; g < ng; g += NS) {
#pragma unroll
    for (int s = 0; s < NS; ++s) {
      if (g + s < ng) {
        compute(s);
#pragma unroll
        for (int n = 0; n < T; ++n) xrow[n] += U * 64;
      }
    }
  }
  pdl_trigger();

  if (WK > 1) {
    constexpr int PER = R * T * 4;
    if (wk > 0) {
      float* dst = red + ((wk - 1) * WN + wn) * PER * 32;
#pragma unroll
      for (int i = 0; i < R; ++i)
#pragma unroll
        for (int n = 0; n < T; ++n)
#pragma unroll
          for (int j = 0; j < 4; ++j) dst[((i * T + n) * 4 + j) * 32 + lane] = acc[i][n][j];
    }
    __syncthreads();
    if (wk > 0) return;
#pragma unroll
    for (int kk = 1; kk < WK; ++kk) {
      const float* src = red + ((kk - 1) * WN + wn) * PER * 32;
#pragma unroll
      for (int i = 0; i < R; ++i)
#pragma unroll
        for (int n = 0; n < T; ++n)
#pragma unroll
          for (int j = 0; j < 4; ++j) acc[i][n][j] += src[((i * T + n) * 4 + j) * 32 + lane];
    }
  }

  const float s_out = gscale[e] * 128.0f;
  const uint64_t policy = call_policy();
  // MODE 2 sums each token's squares of y * (1 + w) over this block's rows, for the final norm.
  float sq[T][2] = {};
#pragma unroll
  for (int n = 0; n < T; ++n) {
    if (n >= nt) continue;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int pos = t0 + n * 8 + 2 * q + j;
        if (pos >= t1) continue;
#pragma unroll
        for (int i = 0; i < P; ++i) {
          if (MODE == 1) {
            const float gt = acc[i][n][half * 2 + j] * s_out, v = acc[P + i][n][half * 2 + j] * s_out;
            st_call(reinterpret_cast<__nv_bfloat16*>(out) + (size_t)pos * n_out + rg[i] * 16 + r + half * 8,
                    __float2bfloat16(__fdividef(gt, 1.f + __expf(-gt)) * v), policy);
          } else {
            float* y = reinterpret_cast<float*>(out) + (size_t)pos * n_out + r + half * 8;
            const float v0 = acc[2 * i][n][half * 2 + j] * s_out, v1 = acc[2 * i + 1][n][half * 2 + j] * s_out;
            st_call(y + rg[2 * i] * 16, v0, policy);
            st_call(y + rg[2 * i + 1] * 16, v1, policy);
            if (ss_part) {
              const float n0 = v0 * nw1[2 * i][half], n1 = v1 * nw1[2 * i + 1][half];
              sq[n][j] += n0 * n0 + n1 * n1;
            }
          }
        }
      }
    }
  }
  if (MODE == 2 && ss_part) {
#pragma unroll
    for (int n = 0; n < T; ++n) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        float v = sq[n][j];
#pragma unroll
        for (int o = 4; o < 32; o <<= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        const int pos = t0 + n * 8 + 2 * q + j;
        if (r == 0 && n < nt && pos < t1) st_call(ss_part + (size_t)pos * tiles + tile, v, policy);
      }
    }
  }
  // The output warp orders its stores before the completion signal.
  if (FUSED) {
    __syncwarp();
    if (MODE == 1 && threadIdx.x == 0) signal_done(cnt + item);
    // Each output tile signals completion for every token that it writes.
    if (MODE == 2 && lane < t1 - t0) signal_done(cnt + max_items + route_tok[t0 + lane]);
  }
}

template <int MODE, int WN, int WK, int T, int NS, int P, int MINB>
__global__ void __launch_bounds__(WN * WK * 32, MINB)
gemm_kernel(const uint4* __restrict__ wq, const uint32_t* __restrict__ wsc, const float* __restrict__ gscale,
            const __nv_bfloat16* xin, const int* meta, void* __restrict__ out,
            int G, int K, int tiles, int local_start, int n_out, int up_rg, const int* direct_ids, int lc,
            int max_items, int split, const __nv_bfloat16* __restrict__ norm_w, float* __restrict__ ss_part) {
  gemm_body<MODE, WN, WK, T, NS, P, false>(blockIdx.x, wq, wsc, gscale, xin, meta, out, G, K, tiles, local_start, n_out,
                                           up_rg, direct_ids, lc, max_items, split, norm_w, ss_part, nullptr, 0);
}


// Each final block waits for complete expert outputs before it combines routes.
__device__ __forceinline__ void fused_final(int fb, const float* y, const int* route_pos,
                                            const float* topk_w, const __nv_bfloat16* __restrict__ norm_w,
                                            __nv_bfloat16* __restrict__ out, int H, const float* ss_part,
                                            int parts, const int* tok_cnt, float* scale, float4* stage) {
  const int per = H / 1024, t = fb / per, i = ((fb % per) * 128 + threadIdx.x) * 8;
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  int pos[TOP_K], n_loc = 0;
#pragma unroll
  for (int j = 0; j < TOP_K; ++j) {
    pos[j] = route_pos[t * TOP_K + j];
    n_loc += pos[j] >= 0;
  }
  float wp1[8];
  const uint4 nw = *reinterpret_cast<const uint4*>(norm_w + i);
#pragma unroll
  for (int k = 0; k < 8; ++k) wp1[k] = 1.f + __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&nw)[k]);
  const int j0 = 2 * warp, j1 = j0 + 1, p0 = pos[j0], p1 = pos[j1];
  const float w0 = topk_w[t * TOP_K + j0], w1 = topk_w[t * TOP_K + j1];
  wait_done(tok_cnt + t, n_loc * parts);
  // The first 4 local routes' y vectors copy into free ring memory during the partial-sum reduction.
  for (int j = 0, r = 0; j < TOP_K; ++j) {
    if (pos[j] < 0) continue;
    if (r < 4) {
      const float4* src = reinterpret_cast<const float4*>(y + (size_t)pos[j] * H + i);
      cp_async16(stage + (r * 128 + threadIdx.x) * 2, src);
      cp_async16(stage + (r * 128 + threadIdx.x) * 2 + 1, src + 1);
    }
    ++r;
  }
  cp_async_commit();
  // Each warp adds its two routes' partial sums in a fixed order, reading four adjacent partials per lane.
  float s0 = 0.f, s1 = 0.f;
  for (int k = 4 * lane; k < parts; k += 128) {
    if (p0 >= 0) {
      const float4 a = __ldcg(reinterpret_cast<const float4*>(ss_part + (size_t)p0 * parts + k));
      s0 += (a.x + a.y) + (a.z + a.w);
    }
    if (p1 >= 0) {
      const float4 b = __ldcg(reinterpret_cast<const float4*>(ss_part + (size_t)p1 * parts + k));
      s1 += (b.x + b.y) + (b.z + b.w);
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    s0 += __shfl_xor_sync(0xffffffffu, s0, o);
    s1 += __shfl_xor_sync(0xffffffffu, s1, o);
  }
  if (lane == 0) {
    scale[j0] = w0 * rsqrtf(s0 / H + 1e-8f);
    scale[j1] = w1 * rsqrtf(s1 / H + 1e-8f);
  }
  cp_async_wait<0>();
  __syncthreads();
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  int r = 0;
#pragma unroll
  for (int j = 0; j < TOP_K; ++j) {
    if (pos[j] < 0) continue;
    // Each thread reads back only its own copies, so its copy wait orders these reads.
    const float4* src = r < 4 ? stage + (r * 128 + threadIdx.x) * 2
                              : reinterpret_cast<const float4*>(y + (size_t)pos[j] * H + i);
    const float4 u0 = r < 4 ? src[0] : __ldca(src), u1 = r < 4 ? src[1] : __ldca(src + 1);
    ++r;
    const float v[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] += scale[j] * v[k] * wp1[k];
  }
  __align__(16) __nv_bfloat16 o[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) o[k] = __float2bfloat16(acc[k]);
  *reinterpret_cast<uint4*>(out + (size_t)t * H + i) = *reinterpret_cast<uint4*>(o);
}

// One launch runs expert input multiplication, output multiplication, and final combination in dependency order.
template <int WN, int WK, int T, int NS, int P, int MINB, bool LOOP, bool SC6>
__global__ void __launch_bounds__(WN * WK * 32, MINB)
fused_kernel(const uint4* __restrict__ w1, const uint32_t* __restrict__ s1, const float* __restrict__ g1,
             const uint4* __restrict__ w2, const uint32_t* __restrict__ s2, const float* __restrict__ g2,
             const __nv_bfloat16* x, __nv_bfloat16* inter, float* y, const int* meta,
             int G1, int G2, int H, int I, int local_start, int lc, int max_items,
             const __nv_bfloat16* __restrict__ norm_w, float* __restrict__ ss_part, int* ticket, int* cnt,
             const float* topk_w, __nv_bfloat16* __restrict__ out, int M, int routes, int cap, int resident) {
  static_assert(WN * WK == 4, "the final blocks need four warps");
  pdl_wait();
  const int n = meta[0];
  const int tiles1 = (G1 / 2) / (WN * P), tiles2 = G2 / (2 * P * WN), work = n * (tiles1 + tiles2);
  const int all = work + M * (H / 1024);
  // A looping side launch runs only the calls whose tickets exceed the grid cap.
  if (LOOP ? all <= cap : all > cap || blockIdx.x >= all) return;
  // First-wave blocks wait 0, 2 or 4 microseconds inside this kernel, so later tile waves do not all end together.
  if (!LOOP && blockIdx.x < resident && blockIdx.x % 3 > 0 && all >= 3 * resident) {
    const uint64_t delay = static_cast<uint64_t>(blockIdx.x % 3) * 2000;
    uint64_t t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do {
      __nanosleep(256);
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    } while (t - t0 < delay);
  }
  // The ticket and route scales share the reduction area to preserve the activation ring position.
  extern __shared__ __align__(16) uint8_t smem[];
  int* slot = reinterpret_cast<int*>(smem + WN * WK * NS * P * STAGE + 256 * 4);
  do {
    // The previous unit's threads must finish with the shared slot before the next ticket overwrites it.
    if (LOOP) __syncthreads();
    // Tickets follow block start order so waiting blocks cannot prevent required producer blocks from starting.
    if (threadIdx.x == 0) *slot = atomicAdd(ticket, 1);
    __syncthreads();
    const int vb = *slot;
    if (LOOP && vb >= all) return;
    if (vb < n * tiles1)
      gemm_body<1, WN, WK, T, NS, P, true, true, SC6, MINB == 6>(vb, w1, s1, g1, x, meta, inter, G1, H, tiles1, local_start, I, G1 / 2,
                                                      nullptr, lc, max_items, 0, nullptr, nullptr, cnt, 0);
    else if (vb < work)
      gemm_body<2, WN, WK, T, NS, P, true, true, SC6, MINB == 6>(vb - n * tiles1, w2, s2, g2, inter, meta, y, G2, I, tiles2, local_start,
                                                      H, G2 / 2, nullptr, lc, max_items, 0, norm_w, ss_part, cnt, tiles1);
    else {
      // Final blocks start after all expert tiles, so the next projection can stage its weights during their waits.
      pdl_trigger();
      fused_final(vb - work, y, meta + 2 + 3 * max_items + routes, topk_w, norm_w, out, H, ss_part, tiles2,
                  cnt + max_items, reinterpret_cast<float*>(slot), reinterpret_cast<float4*>(smem));
    }
  } while (LOOP);
}

template <int MODE, int MINB, bool NS = false>
__global__ void __launch_bounds__(128, MINB)
gemm_direct_half_kernel(const uint4* __restrict__ wq, const uint32_t* __restrict__ wsc,
                 const float* __restrict__ gscale, const __nv_bfloat16* xin,
                 const int* direct_ids, void* __restrict__ out, int local_start, int lc,
                 const __nv_bfloat16* __restrict__ norm_w, float* __restrict__ ss_part, int wave) {
  constexpr int K = 4096, C = 64, cpw = 16, ng = 8, WS = 1152, tiles = MODE == 1 ? 512 : 256;
  extern __shared__ __align__(16) uint8_t smem[];
  uint32_t* lut = reinterpret_cast<uint32_t*>(smem + 8 * WS);
  // With normal scales the LUT space is free, so 12 blocks per SM still fit the per-warp activation copies.
  float* red = NS ? reinterpret_cast<float*>(smem + 8 * WS) : reinterpret_cast<float*>(lut + 256);
  int vb = blockIdx.x, item = vb / tiles;
  int e;
  if constexpr (MODE == 2) {
    const int l8 = threadIdx.x % 32;
    const int id8 = l8 < TOP_K ? direct_ids[l8] : -1;
    const unsigned live = __ballot_sync(0xffffffffu, l8 < TOP_K && id8 - local_start >= 0 && id8 - local_start < lc);
    // Routes at positions 6 and 7 start behind empty blocks, so they move into the highest empty groups below 6.
    const unsigned late = live & 0xC0u, free6 = ~live & 0x3Fu;
    if (late != 0 && __popc(live) <= 6) {
      if (item >= 6) {
        pdl_wait();
        return;
      }
      if (free6 >> item & 1u) {
        const int j = __popc(free6 >> (item + 1));
        if (j >= __popc(late)) {
          pdl_wait();
          return;
        }
        item = __fns(late, 0, j + 1);
      }
    }
    e = __shfl_sync(0xffffffffu, id8, item);
  } else {
    const int4 i0 = reinterpret_cast<const int4*>(direct_ids)[0], i1 = reinterpret_cast<const int4*>(direct_ids)[1];
    const int ids[TOP_K] = {i0.x, i0.y, i0.z, i0.w, i1.x, i1.y, i1.z, i1.w};
    unsigned lv = 0;
#pragma unroll
    for (int k = 0; k < TOP_K; ++k) {
      lv |= static_cast<unsigned>(ids[k] - local_start >= 0 && ids[k] - local_start < lc) << k;
    }
    const int n = tiles * __popc(lv), t = vb - (wave - n);
    // At two or fewer routes, live items take the last first-wave blocks, because the first blocks crowd a few SMs.
    if (n <= 2 * tiles && 3 * n <= 2 * wave)
      vb = t >= 0 && vb < wave ? (t >= tiles ? 31 - __clz(lv) : __ffs(lv) - 1) * tiles + t % tiles : TOP_K * tiles;
    item = vb / tiles;
    e = -1;
#pragma unroll
    for (int k = 0; k < TOP_K; ++k) e = k == item ? ids[k] : e;
  }
  if (e - local_start < 0 || e - local_start >= lc) {
    pdl_wait();
    return;
  }
  const int tile = vb % tiles;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, r = lane / 4, q = lane % 4;
  const int c_begin = warp * cpw;
  const __nv_bfloat16* xrow = xin + static_cast<size_t>(MODE == 1 ? 0 : item) * K + c_begin * 64 + q * 16;
  const size_t pb = static_cast<size_t>(e) * tiles + tile;
  const uint4* wp = wq + (pb * C + c_begin) * 32 + lane;
  const uint32_t* sp = wsc + (pb * (C / 2) + c_begin / 2) * 32 + lane;
  uint8_t* ring = smem + warp * 2 * WS;
  const uint32_t ring_s = static_cast<uint32_t>(__cvta_generic_to_shared(ring)) + lane * 16;
  int left = ng;
  auto issue = [&](int slot) {
    if (left > 0) {
#pragma unroll
      for (int u = 0; u < U; ++u) cp_async16w(ring_s + slot * WS + u * 512, wp + u * 32);
      cp_async4w(ring_s - lane * 12 + slot * WS + U * 512, sp);
      wp += U * 32;
      sp += 32;
      --left;
    }
    cp_async_commit();
  };
  float acc[4] = {};
  uint4* xs = reinterpret_cast<uint4*>(smem + 8 * WS + 3 * 2 * 32 * 4) + warp * 128;
  const uint4* xsp = xs + q * 2;
  auto compute = [&](int slot) {
    cp_async_wait<0>();
    issue(slot ^ 1);
    const uint8_t* st = ring + slot * WS;
    const uint32_t sv = reinterpret_cast<const uint32_t*>(st + U * 512)[lane];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const uint4* src = NS ? xsp + u * 8 : reinterpret_cast<const uint4*>(xrow + u * 64);
      const uint4 xv[2] = {NS ? src[0] : __ldca(src), NS ? src[1] : __ldca(src + 1)};
      uint32_t a[4][4];
      if constexpr (NS) {
        const uint32_t t = u ? eng_scale2<1>(sv) : eng_scale2<0>(sv);
        dq_chunk(reinterpret_cast<const uint4*>(st)[u * 32 + lane], bf_lo2(t), bf_hi2(t), a);
      } else {
        const uint32_t sc = sv >> (16 * u);
        dq_chunk(reinterpret_cast<const uint4*>(st)[u * 32 + lane], lut[sc & 0xff], lut[(sc >> 8) & 0xff], a);
      }
      const uint32_t* xw = reinterpret_cast<const uint32_t*>(xv);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int h = k >> 1, pp = (k & 1) * 2;
        mma_bf16(acc, a[k][0], a[k][1], a[k][2], a[k][3], xw[4 * h + pp], xw[4 * h + pp + 1]);
      }
    }
    xrow += U * 64;
    xsp += U * 8;
  };
  issue(0);
  if constexpr (!NS) {
    for (int i = threadIdx.x; i < 256; i += 128) {
      __nv_fp8_e4m3 f;
      f.__x = static_cast<__nv_fp8_storage_t>(i);
      __nv_bfloat16 b = __float2bfloat16(static_cast<float>(f) * 6.646139978924579e35f);
      const uint32_t v = *reinterpret_cast<uint16_t*>(&b);
      lut[i] = v | (v << 16);
    }
    __syncthreads();
  }
  float nw[2];
#pragma unroll
  for (int half = 0; half < 2; ++half)
    nw[half] = MODE == 2 ? 1.f + __bfloat162float(norm_w[tile * 16 + r + half * 8]) : 0.f;
  // Only the gate/up output that compute reads needs this wait, because a plain launch ended the ids writer.
  pdl_wait();
  if constexpr (NS) {
    // Each warp copies its 2 KB activation quarter once, so no stage waits for an L2 activation load.
    const uint4* xq = reinterpret_cast<const uint4*>(xin + static_cast<size_t>(MODE == 1 ? 0 : item) * K + c_begin * 64);
    uint4 t4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) t4[i] = __ldca(xq + lane + 32 * i);
#pragma unroll
    for (int i = 0; i < 4; ++i) xs[lane + 32 * i] = t4[i];
    __syncwarp();
  }
  for (int g = 0; g < ng; g += 2) {
    // The down GEMM launches unpool_final halfway, so its weight preload overlaps only the second half of this loop.
    if (MODE == 2 && g == ng / 2) pdl_trigger();
    compute(0);
    compute(1);
  }
  if (MODE == 1) pdl_trigger();
  if (warp > 0) {
#pragma unroll
    for (int j = 0; j < 2; ++j) red[((warp - 1) * 2 + j) * 32 + lane] = acc[2 * j];
  }
  __syncthreads();
  if (warp > 0) return;
#pragma unroll
  for (int w = 1; w < 4; ++w)
#pragma unroll
    for (int j = 0; j < 2; ++j) acc[2 * j] += red[((w - 1) * 2 + j) * 32 + lane];
  const float scale = gscale[e] * 128.f;
  if constexpr (MODE == 1) {
    if (q == 0) {
      const float gate = acc[0] * scale, up = acc[2] * scale;
      reinterpret_cast<__nv_bfloat16*>(out)[static_cast<size_t>(item) * K + tile * 8 + r] =
          __float2bfloat16(__fdividef(gate, 1.f + __expf(-gate)) * up);
    }
  } else {
    const float v0 = acc[0] * scale, v1 = acc[2] * scale;
    if (q == 0) {
      float* y = reinterpret_cast<float*>(out) + static_cast<size_t>(item) * K + tile * 16 + r;
      y[0] = v0;
      y[8] = v1;
    }
    const float n0 = v0 * nw[0], n1 = v1 * nw[1];
    float square = n0 * n0 + n1 * n1;
#pragma unroll
    for (int offset = 4; offset < 32; offset <<= 1) square += __shfl_xor_sync(0xffffffffu, square, offset);
    if (lane == 0) ss_part[static_cast<size_t>(item) * tiles + tile] = square;
  }
}

__device__ __forceinline__ uint64_t smem_desc(const void* p, int lbo, int sbo) {
  // This builds a no-swizzle K-major matrix descriptor from start address, leading (K) and stride (N) byte offsets in 16-byte units.
  const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)((lbo & 0x3FFFF) >> 4) << 16) | ((uint64_t)((sbo & 0x3FFFF) >> 4) << 32);
}

__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }

WGMMA_DEFS

// This holds the main loop and epilogue of gemm_wg_kernel at wgmma width N, with NMAX sizing the shared activation buffers.
template <int MODE, int N, int NMAX, int NS, int MINB, bool NORMAL_SCALES = false>
__device__ __forceinline__ void wg_body(const uint4* __restrict__ wq, const uint32_t* __restrict__ wsc,
                                        const float* __restrict__ gscale, const __nv_bfloat16* xin,
                                        const int* route_tok, void* __restrict__ out, int G, int K, int e,
                                        int t0, int t1, int n_out, int rg0, int rg1, uint8_t* smem, const uint32_t* lut,
                                        const __nv_bfloat16* __restrict__ norm_w, float* __restrict__ ss_part) {
  constexpr int XST = U * 8 * N * 16;  // One stage of activations holds [chunk][8-column block][token] x 16 bytes.
  constexpr int XPER = 8 * N / 128;    // Each thread loads this many 16-byte activation segments per chunk.
  uint8_t* xs = smem;
  uint8_t* rings = smem + 2 * U * 8 * NMAX * 16;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int C = K / 64, ng = C / U;
  // This code finds the warp's row-group pair in the shared weight layout.
  const size_t pb = (size_t)e * (G / 2) + (MODE == 1 ? rg0 : rg0 / 2);
  const uint4* wp = wq + pb * C * 2 * 32 + lane;
  const uint32_t* sp = wsc + pb * (C / 2) * 2 * 32 + lane;
  uint8_t* ring = rings + warp * NS * STAGE;
  const int r = lane / 4, q = lane % 4;

  // Activation segment j of this thread is token n and physical 8-column segment seg of each chunk.
  const __nv_bfloat16* xsrc[XPER];
  int xoff[XPER];
#pragma unroll
  for (int j = 0; j < XPER; ++j) {
    // Each warp takes 8 tokens and the four segments of one parity, so its transposing stores hit 32 distinct banks.
    const int idx = threadIdx.x + j * 128, wb = idx / 32, n = (wb / 2) * 8 + (idx % 32) / 4, seg = 2 * (idx % 4) + wb % 2;
    // Token slots past the item's end copy its last token, whose products land in output columns nobody stores.
    const int p = min(t0 + n, t1 - 1);
    xsrc[j] = xin + (size_t)(MODE == 1 ? route_tok[p] : p) * K + seg * 8;
    // Each group of eight threads supplies row addresses for one stored matrix.
    xoff[j] = (4 * (wb % 2) + lane / 8) * N * 16 + ((wb / 2) * 8 + lane % 8) * 16;
  }
  // Compile-time buffer and ring slots and per-stage pointer steps keep address math out of the loop.
  uint4 xr[U][XPER];
  auto load_x = [&]() {
#pragma unroll
    for (int u = 0; u < U; ++u)
#pragma unroll
      for (int j = 0; j < XPER; ++j) xr[u][j] = __ldca(reinterpret_cast<const uint4*>(xsrc[j] + u * 64));
#pragma unroll
    for (int j = 0; j < XPER; ++j) xsrc[j] += U * 64;
  };
  auto store_x = [&](int slot) {
    uint8_t* dst = xs + slot * XST;
#pragma unroll
    for (int u = 0; u < U; ++u)
#pragma unroll
      for (int j = 0; j < XPER; ++j) {
        const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst + u * 8 * N * 16 + xoff[j]));
        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};"
                     :: "r"(d), "r"(xr[u][j].x), "r"(xr[u][j].y), "r"(xr[u][j].z), "r"(xr[u][j].w) : "memory");
      }
  };
  const uint32_t ring_s = static_cast<uint32_t>(__cvta_generic_to_shared(ring)) + lane * 16;
  int left = ng;
  auto issue = [&](int slot) {
    if (left > 0) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int u = 0; u < U; ++u) cp_async16s(ring_s + slot * STAGE + (i * U + u) * 512, wp + (u * 2 + i) * 32);
        cp_async4s(ring_s - lane * 12 + slot * STAGE + 2 * U * 512 + i * 128, sp + i * 32);
      }
      wp += U * 2 * 32;
      sp += 2 * 32;
      --left;
    }
    cp_async_commit();
  };
  const uint64_t xdesc = smem_desc(xs, N * 16, 128);

  float acc[2][N / 2];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < N / 2; ++j) acc[i][j] = 0.f;

  if constexpr (MODE == 2) {
    if (threadIdx.x < 16) {
      const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(lut + 256)) + threadIdx.x * 16;
      cp_async16s(dst, norm_w + (rg0 / 8) * 128 + threadIdx.x * 8);
    }
  }
#pragma unroll
  for (int g = 0; g < NS - 1; ++g) issue(g);
  load_x();
  store_x(0);
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  load_x();
  auto stage = [&](int g, int slot, int xslot) {
    cp_async_wait<NS - 2>();
    __syncthreads();
    if (g + 1 < ng) store_x(xslot ^ 1);
    if (g + 2 < ng) load_x();
    issue((slot + NS - 1) % NS);
    const uint8_t* st = ring + slot * STAGE;
    const uint32_t* sc = reinterpret_cast<const uint32_t*>(st + 2 * U * 32 * 16);
    const uint32_t sc_all[2] = {sc[lane], sc[32 + lane]};
#pragma unroll
    for (int u = 0; u < U; ++u) {
      uint32_t a[2][4][4];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const uint4 w = reinterpret_cast<const uint4*>(st)[(i * U + u) * 32 + lane];
        const uint32_t sv = sc_all[i] >> (16 * u);
        uint32_t s_lo, s_hi;
        if constexpr (MODE == 1 && NORMAL_SCALES) {
          // The bias matches the scaled BF16 table for positive normal scale codes.
          const uint32_t codes = __byte_perm(sv, 0, 0x4140);
          const uint32_t bits = codes * 16u + 0x77807780u;
          s_lo = bf_lo2(bits);
          s_hi = bf_hi2(bits);
        } else {
          s_lo = lut[sv & 0xff];
          s_hi = lut[(sv >> 8) & 0xff];
        }
        uint32_t d[4][4];
        dq_word(w.x, s_lo, d[0]);
        dq_word(w.y, s_lo, d[1]);
        dq_word(w.z, s_hi, d[2]);
        dq_word(w.w, s_hi, d[3]);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int h = k >> 1, pp = (k & 1) * 2;
          a[i][k][0] = d[h][pp];
          a[i][k][2] = d[h][pp + 1];
          a[i][k][1] = d[2 + h][pp];
          a[i][k][3] = d[2 + h][pp + 1];
        }
      }
      wg_fence();
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        // The descriptor's start address field counts 16-byte units.
        const uint64_t desc = xdesc + ((xslot * XST + u * 8 * N * 16 + 2 * k * N * 16) >> 4);
#pragma unroll
        for (int i = 0; i < 2; ++i) wgmma_m64<N>(acc[i], a[i][k], desc);
      }
      wg_commit();
      // This fence orders the next tile's stores before its later matrix reads.
      if (u == U - 1 && g + 1 < ng) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      // With MINB > 3 each chunk's wgmma finishes before the code builds the next chunk's fragments, which halves their registers.
      if constexpr (MINB > 3) wg_wait0();
    }
    wg_wait0();
  };
  for (int g = 0; g < ng; g += 2 * NS) {
#pragma unroll
    for (int s = 0; s < 2 * NS; ++s)
      if (g + s < ng) stage(g + s, s % NS, s % 2);
  }
  pdl_trigger();

  // These reads keep norm weights out of registers until the multiplication loop ends.
  const volatile uint16_t* norms = reinterpret_cast<const volatile uint16_t*>(lut + 256);
  float nw[2][2];
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    nw[0][half] = MODE == 2 ? 1.f + __uint_as_float(static_cast<uint32_t>(norms[(rg0 & 7) * 16 + r + half * 8]) << 16) : 0.f;
    nw[1][half] = MODE == 2 ? 1.f + __uint_as_float(static_cast<uint32_t>(norms[(rg1 & 7) * 16 + r + half * 8]) << 16) : 0.f;
  }
  const float s_out = gscale[e] * 128.0f;
  // Each warp contributes one norm partial for each token across its 32 output rows.
  float sq[N / 8][2] = {};
#pragma unroll
  for (int n = 0; n < N / 8; ++n) {
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int pos = t0 + n * 8 + 2 * q + j;
        if (pos >= t1) continue;
        const float v0 = acc[0][n * 4 + half * 2 + j] * s_out, v1 = acc[1][n * 4 + half * 2 + j] * s_out;
        if (MODE == 1) {
          reinterpret_cast<__nv_bfloat16*>(out)[(size_t)pos * n_out + rg0 * 16 + r + half * 8] =
              __float2bfloat16(__fdividef(v0, 1.f + __expf(-v0)) * v1);
        } else {
          float* y = reinterpret_cast<float*>(out) + (size_t)pos * n_out + r + half * 8;
          y[rg0 * 16] = v0;
          y[rg1 * 16] = v1;
          const float n0 = v0 * nw[0][half], n1 = v1 * nw[1][half];
          sq[n][j] += n0 * n0 + n1 * n1;
        }
      }
    }
  }
  if (MODE == 2) {
#pragma unroll
    for (int n = 0; n < N / 8; ++n) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        float v = sq[n][j];
#pragma unroll
        for (int o = 4; o < 32; o <<= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        const int pos = t0 + n * 8 + 2 * q + j;
        if (r == 0 && pos < t1) ss_part[(size_t)pos * (n_out / 32) + rg0 / 2] = v;
      }
    }
  }
}

// One warpgroup per block computes 64 gate (or W2) rows and 64 up (or next W2) rows of one item.
template <int MODE, int NMAX, int NS, int MINB, bool NORMAL_SCALES = false>
__global__ void __launch_bounds__(128, MINB)
gemm_wg_kernel(const uint4* __restrict__ wq, const uint32_t* __restrict__ wsc, const float* __restrict__ gscale,
               const __nv_bfloat16* xin, const int* meta, void* __restrict__ out,
               int G, int K, int tiles, int local_start, int n_out, int up_rg, int max_items, int split,
               const __nv_bfloat16* __restrict__ norm_w, float* __restrict__ ss_part) {
  extern __shared__ __align__(128) uint8_t smem[];
  uint32_t* lut = reinterpret_cast<uint32_t*>(smem + 2 * U * 8 * NMAX * 16 + 4 * NS * STAGE);

  const int tile = blockIdx.x % tiles;
  // Routing in this call writes meta.
  pdl_wait();
  // Split 0 takes all items, split 1 the first meta[1] items and split 2 the rest.
  const int item = (split == 2 ? meta[1] : 0) + blockIdx.x / tiles;
  if (item >= meta[split & 1]) {
    return;
  }
  // The first weight-copy group includes these table copies.
  if (threadIdx.x < 64) {
    const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(lut)) + threadIdx.x * 16;
    cp_async16s(dst, universal_scale_lut + threadIdx.x * 4);
  }

  const int* it = meta + 2 + 3 * item;
  const int e = it[0] + local_start, t0 = it[1], t1 = it[2];
  const int* route_tok = meta + 2 + 3 * max_items;
  const int warp = threadIdx.x / 32;
  const int rg0 = MODE == 1 ? tile * 4 + warp : tile * 8 + 2 * warp;
  const int rg1 = MODE == 1 ? rg0 + up_rg : rg0 + 1;
  // Items of at most 16 tokens use the narrower wgmma, so they compute fewer padding columns.
  if (NMAX > 16 && t1 - t0 > 16)
    wg_body<MODE, NMAX, NMAX, NS, MINB, NORMAL_SCALES>(wq, wsc, gscale, xin, route_tok, out, G, K, e, t0, t1, n_out, rg0, rg1, smem, lut,
                                        norm_w, ss_part);
  else
    wg_body<MODE, 16, NMAX, NS, MINB, NORMAL_SCALES>(wq, wsc, gscale, xin, route_tok, out, G, K, e, t0, t1, n_out, rg0, rg1, smem, lut,
                                      norm_w, ss_part);
}

// Each block scales and adds 1024 columns of one token's routes, and 64 registers fit 1024 blocks in one wave.
__global__ void __launch_bounds__(128, 8)
final_part_kernel(const float* y, const int* route_pos, const float* topk_w,
                  const __nv_bfloat16* __restrict__ norm_w, __nv_bfloat16* __restrict__ out, int H,
                  const int* direct_ids, int local_start, int lc, const float* ss_part, int parts) {
  __shared__ float scale[TOP_K];
  const int per = H / 1024, t = blockIdx.x / per, i = ((blockIdx.x % per) * 128 + threadIdx.x) * 8;
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  int pos[TOP_K];
  float wp1[8], v[TOP_K / 2][8];
  // Routing in this call writes both route_pos and direct_ids.
  pdl_trigger();
  pdl_wait();
#pragma unroll
  for (int j = 0; j < TOP_K; ++j)
    pos[j] = direct_ids ? (direct_ids[j] - local_start >= 0 && direct_ids[j] - local_start < lc ? j : -1)
                        : route_pos[t * TOP_K + j];
  const uint4 nw = *reinterpret_cast<const uint4*>(norm_w + i);
#pragma unroll
  for (int k = 0; k < 8; ++k) wp1[k] = 1.f + __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&nw)[k]);
  // The y rows of the first four routes load while the warps reduce the partial sums.
  auto load = [&](int j0) {
#pragma unroll
    for (int j = 0; j < TOP_K / 2; ++j) {
      if (pos[j0 + j] >= 0) {
        const float4* src = reinterpret_cast<const float4*>(y + (size_t)pos[j0 + j] * H + i);
        const float4 u0 = src[0], u1 = src[1];
        v[j][0] = u0.x; v[j][1] = u0.y; v[j][2] = u0.z; v[j][3] = u0.w;
        v[j][4] = u1.x; v[j][5] = u1.y; v[j][6] = u1.z; v[j][7] = u1.w;
      }
    }
  };
  load(0);
  // Warp w adds the partial sums of routes 2 w and 2 w + 1 in a fixed order.
#pragma unroll
  for (int jj = 0; jj < 2; ++jj) {
    const int j = 2 * warp + jj;
    if (pos[j] < 0) continue;
    float s = 0.f;
    // A fixed trip count for 4096 columns issues all four loads at once, in the same sum order.
    if (parts == 128) {
#pragma unroll
      for (int k = 0; k < 4; ++k) s += ss_part[(size_t)pos[j] * 128 + lane + 32 * k];
    } else {
      for (int k = lane; k < parts; k += 32) s += ss_part[(size_t)pos[j] * parts + k];
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) scale[j] = topk_w[t * TOP_K + j] * rsqrtf(s / H + 1e-8f);
  }
  __syncthreads();
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  // Routes add in ascending order in two batches of four, as one loop over all eight would.
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    if (h) load(TOP_K / 2);
#pragma unroll
    for (int j = 0; j < TOP_K / 2; ++j) {
      if (pos[h * TOP_K / 2 + j] < 0) continue;
#pragma unroll
      for (int k = 0; k < 8; ++k) acc[k] += scale[h * TOP_K / 2 + j] * v[j][k] * wp1[k];
    }
  }
  __align__(16) __nv_bfloat16 o[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) o[k] = __float2bfloat16(acc[k]);
  *reinterpret_cast<uint4*>(out + (size_t)t * H + i) = *reinterpret_cast<uint4*>(o);
}

constexpr int ENG_RING = 4;                    // Weight and activation rings hold four 128-K stages.
constexpr int ENG_WST = 9216;                  // One consumer stage holds 4 warps x (2048 B of codes, then 256 B of scales).
constexpr int ENG_AHALF = 8192;                // An item of at most 32 tokens has 128 K x 32 tokens of BF16 per stage.
constexpr int ENG_ASLOT = 2 * ENG_AHALF;       // A slot holds one 64-token stage, or the stages of the two items that a step spans.
constexpr int ENG_ITEM = 4096 * 64;            // One item's packed activations hold 4096 K x 64 tokens of BF16.
constexpr int ENG_BARS = ENG_RING * ENG_ASLOT + 3 * ENG_RING * ENG_WST;  // Barriers, step slots and unit fields follow the rings.
constexpr int ENG_INFO = ENG_BARS + 37 * 8;
constexpr int ENG_SMEM = ENG_INFO + 12 * 16;

// The engine reads its arguments from the parameter space, so they hold no registers in the consumer loop.
struct EngArgs {
  const uint8_t* r13;
  const uint8_t* r2;
  const float* g13;
  const float* g2;
  const __nv_bfloat16* xp;
  __nv_bfloat16* interp;
  float* y;
  const int* meta;
  int* sync;
  const __nv_bfloat16* norm_w;
  float* ss_part;
  int local_start, H;
};

__device__ __forceinline__ uint32_t sa(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mb_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(n)); }
__device__ __forceinline__ void mb_expect(uint32_t b, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mb_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(b) : "memory"); }
__device__ __forceinline__ void mb_wait(uint32_t b, uint32_t phase) {
  asm volatile("{ .reg .pred p; W%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra W%=; }"
               :: "r"(b), "r"(phase) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, int bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
// This bulk copy carries an L2 policy, so the engine weight stream can take the evict_first priority.
__device__ __forceinline__ void bulk_g2s_h(uint32_t dst, const void* src, int bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
template <int K> __device__ __forceinline__ void wg_waitn() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(K) : "memory"); }

// This turns positive normal E4M3 byte J into BF16x2 of the scale times 2^119, exact as prepare() proves.
template <int J>
__device__ __forceinline__ uint32_t eng_scale(uint32_t sw) { return __byte_perm(sw, 0, 0x4040 | (J << 8) | J) * 16u + 0x77807780u; }

// This computes BF16 pair J of dq_word, so a k16 step decodes only the pairs that it uses.
template <int J>
__device__ __forceinline__ uint32_t dq_pair(uint32_t v, uint32_t s) {
  constexpr uint32_t PAIR = 0x81C081C0u;
  if (J == 0) return hmul2(v & PAIR, s);
  if (J == 1) return hmul2(__funnelshift_r(v, v, 22) & PAIR, s);
  if (J == 2) return hmul2(__funnelshift_r(v, v, 19) & PAIR, s);
  return hmul2(((v & 0x001B001Bu) * 0x1084u) & PAIR, s);
}

// This dequantizes commit group G (two k16 steps) for both 64-row fragments of a warp.
template <int G>
__device__ __forceinline__ void eng_dq(const uint4 (&wv)[2][2], const uint32_t (&sl)[2][2], const uint32_t (&sh)[2][2],
                                       uint32_t (&a)[2][2][4]) {
  constexpr int UU = G / 2;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int k = (G % 2) * 2 + j;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const uint32_t lo = k < 2 ? wv[r][UU].x : wv[r][UU].y, hi = k < 2 ? wv[r][UU].z : wv[r][UU].w;
      if (k & 1) {
        a[r][j][0] = dq_pair<2>(lo, sl[r][UU]);
        a[r][j][2] = dq_pair<3>(lo, sl[r][UU]);
        a[r][j][1] = dq_pair<2>(hi, sh[r][UU]);
        a[r][j][3] = dq_pair<3>(hi, sh[r][UU]);
      } else {
        a[r][j][0] = dq_pair<0>(lo, sl[r][UU]);
        a[r][j][2] = dq_pair<1>(lo, sl[r][UU]);
        a[r][j][1] = dq_pair<0>(hi, sh[r][UU]);
        a[r][j][3] = dq_pair<1>(hi, sh[r][UU]);
      }
    }
  }
}

// Writes item activations as [item][stage][chunk][8-value block][token] x 16 B in the K order that the dequant produces.
__global__ void __launch_bounds__(256)
eng_pack_kernel(const __nv_bfloat16* x, const int* meta, __nv_bfloat16* __restrict__ xp,
                int max_items, int H) {
  pdl_wait();
  pdl_trigger();
  const int s = blockIdx.x % 32;
  const int* route_tok = meta + 2 + 3 * max_items;
  // A small grid loops over the items, so few blocks exit without work.
  for (int item = blockIdx.x / 32; item < meta[0]; item += gridDim.x / 32) {
    const int t0 = meta[3 + 3 * item], cnt = meta[4 + 3 * item] - t0, N = cnt > 32 ? 64 : cnt > 8 ? 32 : 8;
    for (int p = threadIdx.x; p < 16 * N; p += 256) {
      const int b = p & 7, n = (p >> 3) % N, uu = (p >> 3) / N;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (n < cnt) {
        // Value pair q of block b sits at word 8 q + b of the token's 64-K chunk.
        const uint32_t* src = reinterpret_cast<const uint32_t*>(x + (size_t)route_tok[t0 + n] * H) + (2 * s + uu) * 32 + b;
        v = make_uint4(src[0], src[8], src[16], src[24]);
      }
      *reinterpret_cast<uint4*>(xp + (size_t)item * ENG_ITEM + s * 128 * N + ((uu * 8 + b) * N + n) * 8) = v;
    }
  }
}

__device__ __forceinline__ void st_call32(void* p, uint32_t value, uint64_t policy) {
  asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;"
               :: "l"(p), "r"(value), "l"(policy) : "memory");
}

// One consumer warpgroup streams a 128-row tile over K, and the unit fields wait in its warps' shared slots.
template <int N, bool WIDE>
__device__ __forceinline__ void eng_unit(const EngArgs& A, int c, int warp, int lane, bool upper) {
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t bars = sa(smem) + ENG_BARS, wbar = bars + c * 64, abar = bars + 192;
  const uint8_t* rec0 = smem + ENG_RING * ENG_ASLOT + c * ENG_RING * ENG_WST + warp * (ENG_WST / 4);
  // A lane-0 broadcast marks the slot half as warp-uniform, so the descriptors stay in uniform registers.
  const uint32_t half = __shfl_sync(0xffffffffu, upper ? ENG_AHALF : 0, 0);
  uint64_t desc0 = (uint64_t)(((sa(smem) + half) & 0x3FFFF) >> 4) | ((uint64_t)N << 16) | ((uint64_t)8 << 32);
  float acc[2][N / 2];
#pragma unroll
  for (int r = 0; r < 2; ++r)
#pragma unroll
    for (int j = 0; j < N / 2; ++j) acc[r][j] = 0.f;
  // Four commit groups per stage need only two 16-register fragment buffers, so the consumer fits 128 registers.
  uint32_t ag[2][2][2][4];
  uint32_t ph = 0;
  auto stage = [&](int it, auto qc) {
    constexpr int q = decltype(qc)::value;
    // In the wide engine, an opaque base per stage keeps the descriptor adds inside the stage, in uniform registers.
    if constexpr (WIDE) asm volatile("" : "+l"(desc0));
    if constexpr (!(q & 1)) mb_wait(wbar + (q / 2) * 8, ph);
    const uint8_t* rec = rec0 + q * ENG_WST;
    uint4 wv[2][2];
    uint32_t sw[2];
    auto load = [&](int uu) {
#pragma unroll
      for (int r = 0; r < 2; ++r) wv[r][uu] = reinterpret_cast<const uint4*>(rec)[(r * 2 + uu) * 32 + lane];
    };
    auto release = [&] {
      if constexpr (q & 1) {
        // This fence orders both completed stage reads before the producer refills their paired slot.
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane == 0) mb_arrive(wbar + 32 + (q / 2) * 8);
      }
    };
    if constexpr (N == 64) {
#pragma unroll
      for (int r = 0; r < 2; ++r) sw[r] = reinterpret_cast<const uint32_t*>(rec + 2048)[r * 32 + lane];
      load(0);
    } else {
#pragma unroll
      for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int uu = 0; uu < 2; ++uu) wv[r][uu] = reinterpret_cast<const uint4*>(rec)[(r * 2 + uu) * 32 + lane];
        sw[r] = reinterpret_cast<const uint32_t*>(rec + 2048)[r * 32 + lane];
      }
      release();
    }
    uint32_t sl[2][2], sh[2][2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const uint32_t t01 = eng_scale2<0>(sw[r]), t23 = eng_scale2<1>(sw[r]);
      sl[r][0] = bf_lo2(t01);
      sh[r][0] = bf_hi2(t01);
      sl[r][1] = bf_lo2(t23);
      sh[r][1] = bf_hi2(t23);
    }
    auto group = [&](auto gc) {
      constexpr int g = decltype(gc)::value, b = g & 1;
      eng_dq<g>(wv, sl, sh, ag[b]);
      if (g == 0) mb_wait(abar + q * 8, ph);
      wg_fence();
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const uint64_t desc = desc0 + ((q * ENG_ASLOT + (g / 2) * 8 * N * 16 + 2 * ((g % 2) * 2 + j) * N * 16) >> 4);
#pragma unroll
        for (int r = 0; r < 2; ++r) wgmma_m64<N>(acc[r], ag[b][r][j], desc);
      }
      wg_commit();
      if constexpr (N == 64 && g == 1) {
        // A 64-token unit reads its second K chunk only now, so the two chunks never hold registers together.
        load(1);
        release();
      }
      wg_waitn<1>();
#pragma unroll
      for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int j = 0; j < 2; ++j)
          asm volatile("" : "+r"(ag[b ^ 1][r][j][0]), "+r"(ag[b ^ 1][r][j][1]), "+r"(ag[b ^ 1][r][j][2]), "+r"(ag[b ^ 1][r][j][3]));
      // After the first group's wait, the previous stage's last group is complete, so its activation slot is free.
      if (g == 0 && lane == 0 && (q > 0 || it > 0)) mb_arrive(abar + 32 + ((q + ENG_RING - 1) % ENG_RING) * 8);
    };
    group(std::integral_constant<int, 0>{});
    group(std::integral_constant<int, 1>{});
    group(std::integral_constant<int, 2>{});
    group(std::integral_constant<int, 3>{});
  };
  for (int it = 0; it < 32 / ENG_RING; ++it) {
    stage(it, std::integral_constant<int, 0>{});
    stage(it, std::integral_constant<int, 1>{});
    stage(it, std::integral_constant<int, 2>{});
    stage(it, std::integral_constant<int, 3>{});
    ph ^= 1;
  }
  wg_waitn<0>();
  __syncwarp();
  if (lane == 0) mb_arrive(abar + 32 + (ENG_RING - 1) * 8);
  const volatile int* info = reinterpret_cast<const volatile int*>(smem + ENG_INFO) + (c * 4 + warp) * 4;
  const int item = info[0], tile = info[1], gate = info[2];

  // The epilogue reads its item fields again, so they hold no registers during the main loop.
  const int* items = A.meta + 2;
  const int t0 = items[3 * item + 1], cnt = items[3 * item + 2] - t0, H = A.H;
  const float s_out = (gate ? A.g13 : A.g2)[items[3 * item] + A.local_start] * 128.0f;
  // The down GEMM rereads the SiLU product and the final kernel rereads y and ss_part, so these stores keep evict_last.
  uint64_t cache_policy;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(cache_policy));
  // A 64-token unit runs the 32-token epilogue twice and moves its upper accumulators down between passes.
  constexpr int NE = N > 32 ? 32 : N;
  auto shift = [&] {
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
      for (int j = 0; j < NE / 2 && N > NE; ++j) acc[r][j] = acc[r][j + NE / 2];
  };
  if (gate) {
    // The SiLU product goes straight into the down GEMM's packed activation layout.
    __nv_bfloat16* dst = A.interp + (size_t)item * ENG_ITEM;
    // Lanes 4 apart hold adjacent rows, so even lanes store first-half pairs and odd lanes second-half pairs.
    const int odd = (lane >> 2) & 1, k = tile * 64 + warp * 16 + (lane / 4 - odd) + 8 * odd, wd = (k & 63) >> 1;
    __nv_bfloat162* pair = reinterpret_cast<__nv_bfloat162*>(
        dst + (k >> 7) * 128 * N + ((((k >> 6) & 1) * 8 + (wd & 7)) * N) * 8 + 2 * (wd >> 3));
#pragma unroll 1
    for (int e = 0; e < N / NE; ++e, shift()) {
#pragma unroll
      for (int t = 0; t < NE / 8; ++t) {
#pragma unroll
        for (int cp = 0; cp < 2; ++cp) {
          float h[2];
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const float g = acc[0][t * 4 + 2 * hh + cp] * s_out, u = acc[1][t * 4 + 2 * hh + cp] * s_out;
            // This matches SGLang's fast-math SiLU, which tanh.approx would make coarser in the negative tail.
            h[hh] = __fdividef(g, 1.f + __expf(-g)) * u;
          }
          const float other = __shfl_xor_sync(0xffffffffu, odd ? h[0] : h[1], 4);
          const int col = NE * e + 8 * t + 2 * (lane % 4) + cp;
          if (col < cnt) {
            const __nv_bfloat162 v = odd ? __floats2bfloat162_rn(other, h[1]) : __floats2bfloat162_rn(h[0], other);
            st_call32(pair + col * 4, *reinterpret_cast<const uint32_t*>(&v), cache_policy);
          }
        }
      }
    }
    // Down producers read these stores with bulk copies, so a proxy fence and a warp barrier precede the release.
    asm volatile("fence.proxy.async.global;" ::: "memory");
    __syncwarp();
  } else {
    float* y = A.y;
    const __nv_bfloat16* norm_w = A.norm_w;
    float* ss_part = A.ss_part;
    const int row0 = (8 * tile + 2 * warp) * 16 + lane / 4;
    float nw[2][2];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
      for (int h = 0; h < 2; ++h) nw[r][h] = 1.f + __bfloat162float(norm_w[row0 + 16 * r + 8 * h]);
#pragma unroll 1
    for (int e = 0; e < N / NE; ++e, shift()) {
      float sq[NE / 8][2] = {};
#pragma unroll
      for (int j = 0; j < NE / 2; ++j) {
        const int col = NE * e + 8 * (j / 4) + 2 * (lane % 4) + (j & 1), h = (j % 4) >> 1;
        if (col < cnt) {
          const float v0 = acc[0][j] * s_out, v1 = acc[1][j] * s_out;
          float* yr = y + (size_t)(t0 + col) * H + row0 + 8 * h;
          st_call32(yr, __float_as_uint(v0), cache_policy);
          st_call32(yr + 16, __float_as_uint(v1), cache_policy);
          const float n0 = v0 * nw[0][h], n1 = v1 * nw[1][h];
          sq[j / 4][j & 1] += n0 * n0 + n1 * n1;
        }
      }
#pragma unroll
      for (int t = 0; t < NE / 8; ++t) {
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
          float v = sq[t][jj];
#pragma unroll
          for (int o = 4; o < 32; o <<= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
          const int col = NE * e + 8 * t + 2 * lane + jj;
          if (lane < 4 && col < cnt)
            st_call32(ss_part + (size_t)(t0 + col) * (H / 32) + 4 * tile + warp, __float_as_uint(v), cache_policy);
        }
      }
    }
  }
}

// An idle consumer still waits for and frees each activation stage, because parity waits cannot skip ring phases.
__device__ __forceinline__ void eng_idle(uint32_t abar, int lane) {
  uint32_t ph = 0;
  for (int it = 0; it < 32 / ENG_RING; ++it) {
    for (int q = 0; q < ENG_RING; ++q) {
      mb_wait(abar + q * 8, ph);
      __syncwarp();
      if (lane == 0) mb_arrive(abar + 32 + q * 8);
    }
    ph ^= 1;
  }
}

// A step covers up to three consecutive units of the gate-up list or the down list.
struct EngStep {
  bool gate;
  int tpi, u0, u1;
};

// The reverse visit runs 64-token items first, and pad units (lu >= tpi) end each one on a step boundary.
__device__ __forceinline__ int eng_item(int u, int tpi, int n, int n64, int& lu) {
  const int a = n64 * (tpi + tpi / 32);
  if (u < a) {
    const int k = tpi == 64 ? u / 66 : u / 33;
    lu = u - k * (tpi + tpi / 32);
    return n - 1 - k;
  }
  lu = (u - a) & (tpi - 1);
  return n - 1 - n64 - ((u - a) >> (tpi == 64 ? 6 : 5));
}

// Down steps from d2 on spread the last round over all blocks, larger steps first.
__device__ __forceinline__ EngStep eng_step(int t, int n, int n64, int gsteps, int d2, int q, int r, int kg) {
  EngStep st;
  st.gate = t < gsteps;
  st.tpi = st.gate ? 64 : 32;
  const int s = st.gate ? t : t - gsteps, i = s - d2, qs = max(q, 1);
  const bool tail = !st.gate && i >= 0;
  // Gate steps after the first round hold kg units when kg is below three.
  const int gx = st.gate && kg < 3 && s >= (int)gridDim.x ? s - (int)gridDim.x : -1;
  const int k = gx >= 0 ? kg : !tail ? 3 : i < r ? q + 1 : qs;
  st.u0 = gx >= 0 ? 3 * (int)gridDim.x + kg * gx : !tail ? 3 * s : 3 * d2 + (i < r ? i * (q + 1) : r * (q + 1) + (i - r) * qs);
  st.u1 = min(st.u0 + k, n * st.tpi + n64 * (st.tpi / 32));
  return st;
}

// Ticket order runs each 64-token item's steps before the steps of three narrow items, so wide units share byte-bound rounds.
__device__ __forceinline__ int eng_perm(int t, int n64, int gsteps, int d2) {
  const bool gate = t < gsteps;
  const int s = gate ? t : t - gsteps, a = gate ? 22 : 11, b = gate ? 64 : 32, lim = gate ? gsteps : d2;
  if (!n64 || s >= lim) return t;
  const int m = min(n64, (lim - a * n64) / b), g = s / (a + b), r = s - g * (a + b), x = s - m * (a + b);
  const int q = g < m ? (r < a ? a * g + r : a * n64 + b * g + r - a)
                      : (x < a * (n64 - m) ? a * m + x : a * n64 + b * m + x - a * (n64 - m));
  return gate ? q : gsteps + q;
}

// One block per SM draws steps of three 128-row units from one ticket, all gate-up steps before all down steps.
template <bool WIDE>
__global__ void __launch_bounds__(512, 1) eng_fused_kernel(const __grid_constant__ EngArgs A) {
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t abase = sa(smem), wbase = abase + ENG_RING * ENG_ASLOT, bars = abase + ENG_BARS;
  volatile int* slots = reinterpret_cast<volatile int*>(smem + ENG_BARS + 36 * 8);
  // Barrier bytes: weight slots at 64 c, activation full 192, activation empty 224, step full 256, step empty 272.
  if (threadIdx.x == 0) {
    for (int c = 0; c < 3; ++c)
      for (int s = 0; s < ENG_RING; ++s) {
        mb_init(bars + (c * 8 + s) * 8, 1);
        mb_init(bars + (c * 8 + 4 + s) * 8, 4);
      }
    for (int s = 0; s < ENG_RING; ++s) {
      mb_init(bars + (24 + s) * 8, 1);
      mb_init(bars + (28 + s) * 8, 12);
    }
    for (int s = 0; s < 2; ++s) {
      mb_init(bars + (32 + s) * 8, 1);
      mb_init(bars + (34 + s) * 8, 15);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  // Routing and packing in this call write meta and the activations, so every thread waits before it reads them.
  pdl_wait();
  const int* items = A.meta + 2;
  const int g = gridDim.x, n = A.meta[0], n64 = WIDE ? n - A.meta[1] : 0, gu = n * 64 + 2 * n64, du = n * 32 + n64;
  const int gb = (gu + 2) / 3, gr = gu - 3 * g, dr = 32 * (3 * g / 64) / 3;
  // Round-two gate units take one- or two-unit steps when the ready downs leave room and no 64-token item exists.
  const int kg = n64 == 0 && gb > g && gb <= 2 * g ? (gr + dr <= g ? 1 : (gr + 1) / 2 + dr <= g ? 2 : 3) : 3;
  const int gsteps = kg < 3 ? g + (gr + kg - 1) / kg : gb, dsteps = (du + 2) / 3, rem = (gsteps + dsteps) % g;
  // The last-round down units spread over all blocks, so no block idles for a whole step.
  const int d2r = rem <= dsteps ? dsteps - rem : dsteps;
  // When the gates end in round two, only down items with all gates in round one keep three-unit steps.
  const int d2s = gsteps <= 2 * g ? min(d2r, 32 * (3 * (gsteps > g ? g : 0) / 64) / 3) : d2r;
  // Last-round down units start after the 64-token items, which fill whole steps.
  const int d2 = max(d2s, 11 * n64), last = max(0, du - 3 * d2);
  const int q = last / g, r = q ? last % g : last, total = gsteps + d2 + (q ? g : r);
  const uint32_t sfull = bars + 256, sempty = bars + 272;
  // The weight stream takes evict_first, so it does not evict the live dirty lines of earlier kernels.
  uint64_t pf;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pf));
  const int wg = threadIdx.x / 128, warp = (threadIdx.x / 32) % 4, lane = threadIdx.x % 32;
  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n");
    if (lane == 0 && warp < 3) {
      int i = 0;
      for (int j = 0;; ++j) {
        mb_wait(sfull + (j & 1) * 8, (j >> 1) & 1);
        const int t = slots[j & 1];
        mb_arrive(sempty + (j & 1) * 8);
        if (t < 0) break;
        const EngStep st = eng_step(t, n, n64, gsteps, d2, q, r, kg);
        const int u = st.u0 + warp;
        int lu = st.tpi;
        const int item = u < st.u1 ? eng_item(u, st.tpi, n, n64, lu) : 0;
        if (lu >= st.tpi) continue;
        const uint8_t* src = (st.gate ? A.r13 : A.r2) + ((size_t)(items[3 * item] + A.local_start) * st.tpi + lu) * 32 * ENG_WST;
        // One bulk copy fills a pair of adjacent weight stages, so each pair needs one barrier phase.
        for (int k = 0; k < 32; k += 2, ++i) {
          const int slot = i & 1;
          const uint32_t full = bars + (warp * 8 + slot) * 8;
          if (i >= ENG_RING / 2) mb_wait(full + 32, ((i >> 1) - 1) & 1);
          mb_expect(full, 2 * ENG_WST);
          bulk_g2s_h(wbase + (warp * ENG_RING + 2 * slot) * ENG_WST, src + k * ENG_WST, 2 * ENG_WST, full, pf);
        }
      }
    } else if (lane == 0) {
      // This thread draws the tickets, so a step waits only for steps that started blocks drew earlier.
      int next = atomicAdd(A.sync, 1), i = 0;
      for (int j = 0;; ++j) {
        const int t = next < total ? eng_perm(next, n64, gsteps, d2) : -1;
        if (j >= 2) mb_wait(sempty + (j & 1) * 8, ((j >> 1) - 1) & 1);
        slots[j & 1] = t;
        mb_arrive(sfull + (j & 1) * 8);
        if (t < 0) break;
        const EngStep st = eng_step(t, n, n64, gsteps, d2, q, r, kg);
        // A step spans one 64-token item, or up to two smaller items in the two slot halves.
        int lu;
        const int ia = eng_item(st.u0, st.tpi, n, n64, lu), ib = eng_item(st.u1 - 1, st.tpi, n, n64, lu);
        if (!st.gate) {
          // Down units wait until all 256 gate-up warps of their items release their intermediate stores.
          for (int it = ib; it <= ia; ++it) {
            int v;
            do {
              asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(A.sync + 1 + it) : "memory");
            } while (v < 256);
          }
          asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
          asm volatile("fence.proxy.async.global;" ::: "memory");
        }
        const int ca = items[3 * ia + 2] - items[3 * ia + 1], ba = ca > 32 ? 16384 : ca > 8 ? 8192 : 2048;
        const int bb = ib == ia ? 0 : items[3 * ib + 2] - items[3 * ib + 1] > 8 ? 8192 : 2048;
        const __nv_bfloat16* act = st.gate ? A.xp : A.interp;
        const uint8_t* src_a = reinterpret_cast<const uint8_t*>(act + (size_t)ia * ENG_ITEM);
        const uint8_t* src_b = reinterpret_cast<const uint8_t*>(act + (size_t)ib * ENG_ITEM);
        for (int k = 0; k < 32; ++k, ++i) {
          const int slot = i & 3;
          const uint32_t full = bars + (24 + slot) * 8;
          if (i >= ENG_RING) mb_wait(full + 32, ((i >> 2) - 1) & 1);
          mb_expect(full, ba + bb);
          bulk_g2s(abase + slot * ENG_ASLOT, src_a + k * ba, ba, full);
          if (bb) bulk_g2s(abase + slot * ENG_ASLOT + ENG_AHALF, src_b + k * bb, bb, full);
        }
        // A draw after the last activation copy lets blocks that finish first take the next tickets.
        next = atomicAdd(A.sync, 1);
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n");
  // Every block of the next launch waits for this whole grid before it reads the outputs.
  pdl_trigger();
  const int c = wg - 1;
  volatile int* info = reinterpret_cast<volatile int*>(smem + ENG_INFO) + (c * 4 + warp) * 4;
  for (int j = 0;; ++j) {
    mb_wait(sfull + (j & 1) * 8, (j >> 1) & 1);
    const int t = slots[j & 1];
    __syncwarp();
    if (lane == 0) mb_arrive(sempty + (j & 1) * 8);
    if (t < 0) break;
    const EngStep st = eng_step(t, n, n64, gsteps, d2, q, r, kg);
    const int u = st.u0 + c;
    int lu = st.tpi, l0;
    const int item = u < st.u1 ? eng_item(u, st.tpi, n, n64, lu) : 0;
    if (lu < st.tpi) {
      if (lane == 0) {
        info[0] = item;
        info[1] = lu;
        info[2] = st.gate ? 1 : 0;
      }
      __syncwarp();
      const int cnt = items[3 * item + 2] - items[3 * item + 1];
      const bool upper = item != eng_item(st.u0, st.tpi, n, n64, l0);
      if (WIDE && cnt > 32) {
        if constexpr (WIDE) eng_unit<64, WIDE>(A, c, warp, lane, false);
      } else if (cnt > 8) {
        eng_unit<32, WIDE>(A, c, warp, lane, upper);
      } else {
        eng_unit<8, WIDE>(A, c, warp, lane, upper);
      }
    } else {
      eng_idle(bars + 192, lane);
    }
    if (st.gate) {
      // The block publishes gate units after all consumer threads finish their stores.
      asm volatile("bar.sync 4, 384;" ::: "memory");
      if (c == 0 && warp == 0 && lane == 0) {
        int l0, l1;
        const int count = st.u1 - st.u0, i0 = eng_item(st.u0, 64, n, n64, l0), first = min(count, 64 - l0);
        auto publish = [&](int item, int units) {
          asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(A.sync + 1 + item), "r"(4 * units) : "memory");
        };
        publish(i0, first);
        const int i1 = first < count ? eng_item(st.u0 + first, 64, n, n64, l1) : 0;
        // Pad units after a 64-token item publish nothing.
        if (first < count && l1 < 64) publish(i1, count - first);
      }
    }
  }
}

// A nonzero priority makes the blocks of this launch start before pending blocks of default-priority launches.
template <bool PDL = true, typename... KArgs, typename... Args>
void launch_pdl_prio(int prio, void (*kernel)(KArgs...), int grid, int block, int smem, cudaStream_t stream,
                     Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(block);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = PDL;
  attr[1].id = cudaLaunchAttributePriority;
  attr[1].val.priority = prio;
  cfg.attrs = attr;
  cfg.numAttrs = prio ? 2 : 1;
  cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...);
}

// Launches a kernel that may start before the previous kernel ends (it calls pdl_wait before using its results).
template <bool PDL = true, typename... KArgs, typename... Args>
void launch_pdl(void (*kernel)(KArgs...), int grid, int block, int smem, cudaStream_t stream, Args... args) {
  launch_pdl_prio<PDL>(0, kernel, grid, block, smem, stream, args...);
}

template <int MODE, int WN, int WK, int T, int NS, int P, int MINB>
void launch_gemm(const torch::Tensor& wq, const torch::Tensor& ws, const torch::Tensor& gs, const torch::Tensor& xin,
                 const torch::Tensor& meta, void* out, int max_items, int K, int local_start, int n_out,
                 const int* direct_ids, int lc, int grid_items, int split, const __nv_bfloat16* norm_w, float* ss_part,
                 cudaStream_t stream) {
  const int G = 2 * wq.size(1);
  const int tiles = MODE == 1 ? (G / 2) / (WN * P) : G / (2 * P * WN);
  constexpr int smem = gemm_smem<WN, WK, T, NS, P>();
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(gemm_kernel<MODE, WN, WK, T, NS, P, MINB>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    configured = true;
  }
  launch_pdl(gemm_kernel<MODE, WN, WK, T, NS, P, MINB>, grid_items * tiles, WN * WK * 32, smem, stream, 
      reinterpret_cast<const uint4*>(wq.data_ptr()), reinterpret_cast<const uint32_t*>(ws.data_ptr()),
      gs.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(xin.data_ptr()), direct_ids ? nullptr : meta.data_ptr<int>(), out, G, K,
      tiles, local_start, n_out, G / 2, direct_ids, lc, max_items, split, norm_w, ss_part);
}

template <int MODE>
void launch_direct_half(const torch::Tensor& wq, const torch::Tensor& ws, const torch::Tensor& gs,
                        const torch::Tensor& xin, const int* direct_ids, void* out, int local_start, int lc,
                        const __nv_bfloat16* norm_w, float* ss_part, cudaStream_t stream, bool normal) {
  constexpr int smem = 8 * 1152 + 1024 + 3 * 2 * 32 * 4, smem_ns = 8 * 1152 + 3 * 2 * 32 * 4 + 8192;
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(gemm_direct_half_kernel<MODE, 12>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaFuncSetAttribute(gemm_direct_half_kernel<MODE, 12, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_ns);
    configured = true;
  }
  // The wave is not a static local, because GNU unique statics are shared by every loaded copy of this library.
  TORCH_CHECK(reinterpret_cast<uintptr_t>(direct_ids) % 16 == 0, "the gate/up kernel loads route ids in 16-byte words");
  int wave = 0;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&wave, normal ? gemm_direct_half_kernel<MODE, 12, true> : gemm_direct_half_kernel<MODE, 12>,
                                                128, normal ? smem_ns : smem);
  wave *= at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  // The plain gate/up launch ends the pre-expert writer of direct_ids, so the down kernel may read them before its wait.
  launch_pdl<MODE == 2>(normal ? gemm_direct_half_kernel<MODE, 12, true> : gemm_direct_half_kernel<MODE, 12>,
      TOP_K * (MODE == 1 ? 512 : 256), 128, normal ? smem_ns : smem, stream,
      reinterpret_cast<const uint4*>(wq.data_ptr()) + wq.numel() / 8,
      reinterpret_cast<const uint32_t*>(ws.data_ptr()) + ws.numel() / 2,
      gs.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(xin.data_ptr()), direct_ids,
      out, local_start, lc, norm_w, ss_part, wave);
}

template <int MODE, int N, int NS, int MINB, bool NORMAL_SCALES = false>
void launch_gemm_wg(const torch::Tensor& wq, const torch::Tensor& ws, const torch::Tensor& gs, const torch::Tensor& xin,
                    const torch::Tensor& meta, void* out, int max_items, int K, int local_start, int n_out,
                    int grid_items, int split, const __nv_bfloat16* norm_w, float* ss_part, cudaStream_t stream) {
  const int G = 2 * wq.size(1);
  const int tiles = MODE == 1 ? (G / 2) / 4 : G / 8;
  constexpr int smem = 2 * U * 8 * N * 16 + 4 * NS * STAGE + 256 * 4 + (MODE == 2 ? 256 : 0);
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(gemm_wg_kernel<MODE, N, NS, MINB, NORMAL_SCALES>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaFuncSetAttribute(gemm_wg_kernel<MODE, N, NS, MINB, NORMAL_SCALES>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    configured = true;
  }
  launch_pdl(gemm_wg_kernel<MODE, N, NS, MINB, NORMAL_SCALES>, grid_items * tiles, 128, smem, stream,
      reinterpret_cast<const uint4*>(wq.data_ptr()), reinterpret_cast<const uint32_t*>(ws.data_ptr()),
      gs.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(xin.data_ptr()), meta.data_ptr<int>(), out, G, K,
      tiles, local_start, n_out, G / 2, max_items, split, norm_w, ss_part);
}

template <int MODE>
void dispatch_gemm(int cfg, const torch::Tensor& wq, const torch::Tensor& ws, const torch::Tensor& gs,
                   const torch::Tensor& xin, const torch::Tensor& meta, void* out, int max_items, int K,
                   int local_start, int n_out, const int* direct_ids, int lc, int grid_items, int split,
                   const __nv_bfloat16* norm_w, float* ss_part, cudaStream_t stream) {
#define GEMM_CASE(WN_, WK_, T_, NS_, P_, MINB_)                                                                  \
  case MINB_ * 1000000 + P_ * 10000 + WN_ * 1000 + WK_ * 100 + T_ * 10 + NS_:                                      \
    launch_gemm<MODE, WN_, WK_, T_, NS_, P_, MINB_>(wq, ws, gs, xin, meta, out, max_items, K, local_start, n_out, direct_ids, lc, grid_items, split, norm_w, ss_part, stream); \
    break;
  TORCH_CHECK(!direct_ids || cfg % 1000000 < 100000, "direct routing needs the mma.sync kernel");
  switch (cfg) {
    case 4100322: launch_gemm_wg<MODE, 32, 2, 4>(wq, ws, gs, xin, meta, out, max_items, K, local_start, n_out, grid_items, split, norm_w, ss_part, stream); break;
    case 14100322:
      if constexpr (MODE == 1)
        launch_gemm_wg<MODE, 32, 2, 4, true>(wq, ws, gs, xin, meta, out, max_items, K, local_start, n_out,
            grid_items, split, norm_w, ss_part, stream);
      else TORCH_CHECK(false, "normal scales require the gate kernel");
      break;
    GEMM_CASE(1, 4, 1, 2, 1, 6)
    GEMM_CASE(1, 4, 1, 2, 1, 8)
    GEMM_CASE(1, 2, 1, 2, 1, 8)
    default: TORCH_CHECK(false, "unsupported gemm config ", cfg);
  }
#undef GEMM_CASE
}

torch::Tensor moe_route(torch::Tensor topk_ids, torch::Tensor local_start, int64_t lc, int64_t cfg1, int64_t split_tokens) {
  const int routes = topk_ids.numel();
  const int64_t c = cfg1 % 1000000;
  const int gt = c >= 100000 ? static_cast<int>(c / 10 % 100) : static_cast<int>(c / 10 % 10) * 8;
  const int max_items = std::min<int>(lc, routes) + routes / gt;
  auto meta = torch::empty({2 + 3 * max_items + 2 * routes + 1 + max_items + routes / TOP_K}, topk_ids.options());
  launch_pdl(route_kernel, 1, 1024, 2 * lc * sizeof(int), at::cuda::getCurrentCUDAStream(), topk_ids.data_ptr<int>(), routes, 0,
             static_cast<int>(lc), gt, static_cast<int>(split_tokens), max_items, meta.data_ptr<int>(), local_start.data_ptr<int>());
  return meta;
}

std::vector<torch::Tensor> moe_routing_cluster(torch::Tensor logits, torch::Tensor bias, torch::Tensor local_start, bool engine,
                                               int64_t parts) {
  const int tokens = logits.size(0) / parts, routes = tokens * TOP_K;
  const bool wide = tokens > 40, joint = logits.size(1) == JOINT_LD;
  TORCH_CHECK(logits.size(0) == tokens * parts && (parts == 1 || (parts == LOGIT_PARTS && !wide && !engine)),
              "Routing reads 1 or 16 logit parts, and only the small plain plan reads 16.");
  TORCH_CHECK(tokens > 1 && (tokens <= 32 || (wide && tokens <= 128) || (joint && engine && tokens <= 256)),
              "The token count does not fit the routing cluster plans.");
  // The joint plan makes 64-token engine items, as the route kernel does above 128 tokens.
  const int max_items = std::min(32, routes) + (joint ? routes / 64 : wide ? routes / 32 : tokens);
  auto topk_w = torch::empty({tokens, TOP_K}, logits.options());
  auto topk_ids = torch::empty({tokens, TOP_K}, logits.options().dtype(torch::kInt32));
  auto meta = torch::empty({2 + 3 * max_items + 2 * routes + 1 + max_items + tokens}, topk_ids.options());
  const int blocks = joint ? (tokens + 15) / 16 : wide ? (tokens <= 64 ? 8 : 16) : tokens <= 4 ? 1 : tokens <= 8 ? 2 : tokens <= 16 ? 4 : 8;
  // The engine takes each expert of up to 32 tokens as one item, and the fused path needs 8-token items.
  auto kernel = joint ? routing_cluster<16, 64, 8, JOINT_PARTS> : wide ? routing_cluster<8, 32, 8> : engine ? routing_cluster<4, 32, 32>
                : parts > 1 ? routing_cluster<4, 8, 0, LOGIT_PARTS> : routing_cluster<4, 8, 0>;
  // This carveout hint keeps the executed shared-memory configs of the 2 KB form, so SM sharing with neighbors stays.
  TORCH_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, joint ? 28 : wide ? 14 : parts > 1 ? 7 : 28) == cudaSuccess,
              "The routing carveout hint failed.");
  if (blocks > 8)
    TORCH_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) == cudaSuccess,
                "The routing cluster size exceeds the device limit.");
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(blocks);
  cfg.blockDim = dim3(joint ? 512 : wide ? 256 : 160);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attrs[2];
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = 1;
  attrs[1].id = cudaLaunchAttributeClusterDimension;
  attrs[1].val.clusterDim.x = blocks;
  attrs[1].val.clusterDim.y = 1;
  attrs[1].val.clusterDim.z = 1;
  cfg.attrs = attrs;
  cfg.numAttrs = 2;
  const auto err = cudaLaunchKernelEx(&cfg, kernel, logits.data_ptr<float>(), bias.data_ptr<float>(),
                                     topk_w.data_ptr<float>(), topk_ids.data_ptr<int>(), meta.data_ptr<int>(),
                                     local_start.data_ptr<int>(), tokens);
  TORCH_CHECK(err == cudaSuccess, "routing cluster launch failed: ", cudaGetErrorString(err));
  return {topk_w, topk_ids, meta};
}

// The module creates the side stream and its events when it loads, so no graph capture sees their creation.
static cudaStream_t side = [] {
  cudaStream_t s;
  cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
  return s;
}();
static cudaEvent_t new_event() {
  cudaEvent_t e;
  cudaEventCreateWithFlags(&e, cudaEventDisableTiming);
  return e;
}
static cudaEvent_t fork_ev = new_event(), join_ev = new_event();

template <int WN, int WK, int T, int NS, int P, int MINB, bool SC6>
void launch_fused(const torch::Tensor& w13, const torch::Tensor& s13, const torch::Tensor& gs13, const torch::Tensor& w2,
                  const torch::Tensor& s2, const torch::Tensor& gs2, const torch::Tensor& x, const torch::Tensor& inter,
                  const torch::Tensor& y, const int* meta, int max_items, int grid_items, int local_start, int lc,
                  const __nv_bfloat16* norm_w, float* ss_part, int* ticket, int* cnt, const torch::Tensor& topk_w,
                  const torch::Tensor& out, cudaStream_t stream) {
  const int G1 = 2 * w13.size(1), G2 = 2 * w2.size(1), M = x.size(0), H = x.size(1);
  const int tiles = (G1 / 2) / (WN * P) + G2 / (2 * P * WN);
  constexpr int smem = gemm_smem<WN, WK, T, NS, P>();
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(fused_kernel<WN, WK, T, NS, P, MINB, false, SC6>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaFuncSetAttribute(fused_kernel<WN, WK, T, NS, P, MINB, true, SC6>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    configured = true;
  }
  // Empty blocks delay the end, so the grid covers at most M + 8 items, or 7M/8 above 16 tokens.
  const int cap_items = std::min(grid_items, M > 16 ? M * 7 / 8 : M + 8), cap = cap_items * tiles + M * (H / 1024);
  const int resident = MINB * at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  auto run = [&](auto&& go) {
    go(reinterpret_cast<const uint4*>(w13.data_ptr()), reinterpret_cast<const uint32_t*>(s13.data_ptr()),
       gs13.data_ptr<float>(), reinterpret_cast<const uint4*>(w2.data_ptr()),
       reinterpret_cast<const uint32_t*>(s2.data_ptr()), gs2.data_ptr<float>(),
       reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()),
       y.data_ptr<float>(), meta, G1, G2, H, static_cast<int>(inter.size(1)), local_start, lc, max_items, norm_w,
       ss_part, ticket, cnt, topk_w.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M,
       M * TOP_K, cap, resident);
  };
  // The grid_items bound holds for any routing, so only a smaller cap needs the looping fallback.
  const bool fallback = cap_items < grid_items;
  if (fallback) {
    // One resident wave of looping blocks runs all tickets of a call whose items exceed the cap.
    cudaEventRecord(fork_ev, stream);
    cudaStreamWaitEvent(side, fork_ev, 0);
    run([&](auto... a) { fused_kernel<WN, WK, T, NS, P, MINB, true, SC6><<<resident, WN * WK * 32, smem, side>>>(a...); });
    cudaEventRecord(join_ev, side);
  }
  // The one-ticket launch takes the highest priority, so the looping blocks start only after all its blocks start.
  static const int prio = [] {
    int least, greatest;
    cudaDeviceGetStreamPriorityRange(&least, &greatest);
    return greatest;
  }();
  run([&](auto... a) {
    launch_pdl_prio(fallback ? prio : 0, fused_kernel<WN, WK, T, NS, P, MINB, false, SC6>, cap, WN * WK * 32, smem, stream, a...);
  });
  if (fallback) cudaStreamWaitEvent(stream, join_ev, 0);
}

// Raw mode returns y and the partial square sums, and leaves the weighted sum to a fused consumer.
std::vector<torch::Tensor> moe_direct_half_raw(torch::Tensor x, torch::Tensor topk_ids, torch::Tensor w13, torch::Tensor s13,
                                               torch::Tensor gs13, torch::Tensor w2, torch::Tensor s2, torch::Tensor gs2,
                                               torch::Tensor norm_w, int64_t local_start, int64_t lc, bool normal) {
  constexpr int H = 4096;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int* direct_ids = topk_ids.data_ptr<int>();
  const __nv_bfloat16* nwp = reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr());
  auto inter = torch::empty({TOP_K, H}, x.options());
  auto y = torch::empty({TOP_K, H}, x.options().dtype(torch::kFloat32));
  auto ss_part = torch::empty({TOP_K, H / 16}, x.options().dtype(torch::kFloat32));
  launch_direct_half<1>(w13, s13, gs13, x, direct_ids, inter.data_ptr(), local_start, lc, nullptr, nullptr, stream, normal);
  launch_direct_half<2>(w2, s2, gs2, inter, direct_ids, y.data_ptr(), local_start, lc, nwp, ss_part.data_ptr<float>(), stream,
                        normal);
  return {y, ss_part};
}

torch::Tensor moe_direct_half_forward(torch::Tensor x, torch::Tensor topk_ids, torch::Tensor topk_w,
                                      torch::Tensor w13, torch::Tensor s13, torch::Tensor gs13,
                                      torch::Tensor w2, torch::Tensor s2, torch::Tensor gs2,
                                      torch::Tensor norm_w, int local_start, int lc) {
  constexpr int H = 4096;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int* direct_ids = topk_ids.data_ptr<int>();
  const __nv_bfloat16* nwp = reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr());
  const auto raw = moe_direct_half_raw(x, topk_ids, w13, s13, gs13, w2, s2, gs2, norm_w, local_start, lc, false);
  const torch::Tensor& y = raw[0];
  const torch::Tensor& ss_part = raw[1];
  auto out = torch::empty_like(x);
  launch_pdl(final_part_kernel, H / 1024, 128, 0, stream, y.data_ptr<float>(),
      static_cast<const int*>(nullptr), topk_w.data_ptr<float>(), nwp,
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), H, direct_ids, local_start, lc,
      ss_part.data_ptr<float>(), H / 16);
  return out;
}

torch::Tensor moe_forward(torch::Tensor x, torch::Tensor topk_ids, torch::Tensor topk_w, torch::Tensor w13,
                          torch::Tensor s13, torch::Tensor gs13, torch::Tensor w2, torch::Tensor s2, torch::Tensor gs2,
                          torch::Tensor norm_w, int64_t local_start, int64_t lc, int64_t cfg1, int64_t cfg2, int64_t split_tokens, torch::Tensor meta_in,
                          torch::Tensor f13, torch::Tensor f2, bool sc6) {
  const int M = x.size(0), H = x.size(1);
  const int I = w13.size(1) * 16;
  const int routes = M * TOP_K;
  if (M == 1 && H == 4096 && I == 4096 && !split_tokens && cfg1 == 6011412 && cfg2 == 6011412)
    return moe_direct_half_forward(x, topk_ids, topk_w, w13, s13, gs13, w2, s2, gs2, norm_w,
        static_cast<int>(local_start), static_cast<int>(lc));
  auto group = [](int64_t cfg) {
    cfg %= 1000000;
    return cfg >= 100000 ? static_cast<int>(cfg / 10 % 100) : static_cast<int>(cfg / 10 % 10) * 8;
  };
  const int gt = group(cfg1);
  TORCH_CHECK(gt == group(cfg2), "both GEMMs need the same token group");
  // One token needs no routing kernel: its top-8 experts are distinct, so each route is its own item.
  const bool direct = M == 1 && cfg1 % 1000000 < 100000 && cfg2 % 1000000 < 100000;
  const int st = static_cast<int>(split_tokens), split = st ? 2 : 0;
  const bool fuse = !direct && !split && cfg1 == 6011412 && cfg2 == 6011412;
  const int max_items = direct ? TOP_K : std::min<int>(lc, routes) + routes / gt;
  const int* direct_ids = direct ? topk_ids.data_ptr<int>() : nullptr;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  // Experts of at most split_tokens tokens run in a side stream, so their GEMMs fill the other stream's tails.
  const bool routed = meta_in.numel() > 0;
  auto meta = routed ? meta_in : torch::empty({direct ? 1 : 2 + 3 * max_items + 2 * routes + 1 + max_items + M}, x.options().dtype(torch::kInt32));
  if (!direct && !routed)
    launch_pdl(route_kernel, 1, 1024, 2 * lc * sizeof(int), stream, topk_ids.data_ptr<int>(), routes, local_start, lc, gt, st,
                                                            max_items, meta.data_ptr<int>(), nullptr);
  auto inter = torch::empty({routes, I}, x.options());
  auto y = torch::empty({routes, H}, x.options().dtype(torch::kFloat32));
  // The final kernel uses these partial square sums to avoid a row reduction.
  auto ss_part = torch::empty({routes, H / 32}, x.options().dtype(torch::kFloat32));
  const __nv_bfloat16* nwp = reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr());
  float* ssp = ss_part.data_ptr<float>();
  int* sync = direct ? nullptr : meta.data_ptr<int>() + 2 + 3 * max_items + 2 * routes;
  if (split) {
    cudaEventRecord(fork_ev, stream);
    cudaStreamWaitEvent(side, fork_ev, 0);
    const int small_items = std::min<int>(lc, routes);
    dispatch_gemm<1>(cfg1, w13, s13, gs13, x, meta, inter.data_ptr(), max_items, H, local_start, I, nullptr, lc, small_items, 1, nullptr, nullptr, side);
    dispatch_gemm<2>(cfg2, w2, s2, gs2, inter, meta, y.data_ptr(), max_items, I, local_start, H, nullptr, lc, small_items, 1, nwp, ssp, side);
    cudaEventRecord(join_ev, side);
  }
  auto out = torch::empty({M, H}, x.options());
  if (fuse) {
    // This item bound holds for any routing, because each local expert receives at most M tokens.
    const int d = std::min<int>(lc, routes), grid_items = std::min(d + (routes - d) / gt, d * ((M + gt - 1) / gt));
    // Above 16 tokens the calls hold more ticket waves, so seven resident blocks per SM add bytes in flight.
    const int gi = std::min(grid_items, max_items);
    auto go = [&](auto launch) {
      launch(f13, s13, gs13, f2, s2, gs2, x, inter, y, meta.data_ptr<int>(), max_items, gi, local_start, lc, nwp, ssp, sync,
             sync + 1, topk_w, out, stream);
    };
    if (M > 16)
      sc6 ? go(launch_fused<1, 4, 1, 2, 1, 7, true>) : go(launch_fused<1, 4, 1, 2, 1, 7, false>);
    else
      sc6 ? go(launch_fused<1, 4, 1, 2, 1, 6, true>) : go(launch_fused<1, 4, 1, 2, 1, 6, false>);
    return out;
  }
  dispatch_gemm<1>(cfg1, w13, s13, gs13, x, meta, inter.data_ptr(), max_items, H, local_start, I, direct_ids, lc, max_items, split, nullptr, nullptr, stream);
  dispatch_gemm<2>(cfg2, w2, s2, gs2, inter, meta, y.data_ptr(), max_items, I, local_start, H, direct_ids, lc, max_items, split, nwp, ssp, stream);
  if (split) cudaStreamWaitEvent(stream, join_ev, 0);
  const int* route_pos = direct ? nullptr : meta.data_ptr<int>() + 2 + 3 * max_items + routes;
  launch_pdl(final_part_kernel, M * (H / 1024), 128, 0, stream, y.data_ptr<float>(), route_pos, topk_w.data_ptr<float>(),
             nwp, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), H, direct_ids, static_cast<int>(local_start),
             static_cast<int>(lc), ss_part.data_ptr<float>(), H / 32);
  return out;
}

// Activation packing, one engine launch for both GEMMs and the final kernel form one programmatic launch chain.
torch::Tensor moe_engine_forward(torch::Tensor x, torch::Tensor topk_w, torch::Tensor meta, torch::Tensor r13,
                                 torch::Tensor r2, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor norm_w, int64_t lc) {
  // Route meta holds 64-token groups above 128 tokens, and the routing cluster holds 32-token groups up to 128 tokens.
  const int M = x.size(0), H = x.size(1), routes = M * TOP_K, gt = M > 128 ? 64 : 32;
  const int max_items = std::min<int>(lc, routes) + routes / gt;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  int* mp = meta.data_ptr<int>();
  auto xp = torch::empty({max_items, ENG_ITEM}, x.options());
  auto interp = torch::empty({max_items, ENG_ITEM}, x.options());
  auto y = torch::empty({routes, H}, x.options().dtype(torch::kFloat32));
  auto ss_part = torch::empty({routes, H / 32}, x.options().dtype(torch::kFloat32));
  const __nv_bfloat16* nwp = reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr());
  static int grid = 0;
  if (!grid) {
    cudaFuncSetAttribute(eng_fused_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, ENG_SMEM);
    cudaFuncSetAttribute(eng_fused_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, ENG_SMEM);
    int dev;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&grid, cudaDevAttrMultiProcessorCount, dev);
  }
  launch_pdl(eng_pack_kernel, std::min(max_items, 32) * 32, 256, 0, stream, reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
             static_cast<const int*>(mp), reinterpret_cast<__nv_bfloat16*>(xp.data_ptr()), max_items, H);
  // The side-stream route kernel clears the ticket and the item counters at this offset in each call.
  int* sync = mp + 2 + 3 * max_items + 2 * routes;
  // Route items hold local expert ids, so the engine's expert offset is zero.
  const EngArgs args = {reinterpret_cast<const uint8_t*>(r13.data_ptr()), reinterpret_cast<const uint8_t*>(r2.data_ptr()),
                        gs13.data_ptr<float>(), gs2.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(xp.data_ptr()),
                        reinterpret_cast<__nv_bfloat16*>(interp.data_ptr()), y.data_ptr<float>(), mp, sync, nwp,
                        ss_part.data_ptr<float>(), 0, H};
  // Above 128 tokens the wide form adds 64-token items, and the narrow form keeps the two-body engine code.
  launch_pdl(M > 128 ? eng_fused_kernel<true> : eng_fused_kernel<false>, grid, 512, ENG_SMEM, stream, args);
  auto out = torch::empty({M, H}, x.options());
  // At 17-32 tokens, unused dynamic shared memory caps final_part at 4 blocks per SM, so they spread over freed SMs.
  static bool fp_pad = false;
  if (!fp_pad) {
    cudaFuncSetAttribute(final_part_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 47104);
    fp_pad = true;
  }
  launch_pdl(final_part_kernel, M * (H / 1024), 128, M <= 32 ? 47104 : 0, stream, y.data_ptr<float>(),
             static_cast<const int*>(mp + 2 + 3 * max_items + routes), topk_w.data_ptr<float>(), nwp,
             reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), H, static_cast<const int*>(nullptr), 0,
             static_cast<int>(lc), ss_part.data_ptr<float>(), H / 32);
  return out;
}
"""


def _wgmma_defs():
    """This function emits C++ wrappers for wgmma m64nNk16 BF16 with A in registers, for each token count N."""
    out = ["template <int N> __device__ __forceinline__ void wgmma_m64(float* d, const uint32_t* a, uint64_t desc);"]
    for n in (8, 16, 32, 64):
        regs = n // 2
        d_list = ",".join(f"%{i}" for i in range(regs))
        a_list = ",".join(f"%{regs + i}" for i in range(4))
        outs = ", ".join(f'"+f"(d[{i}])' for i in range(regs))
        out.append(
            f"template <> __device__ __forceinline__ void wgmma_m64<{n}>(float* d, const uint32_t* a, uint64_t desc) {{\n"
            f'  asm volatile("{{.reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 '
            f'{{{d_list}}}, {{{a_list}}}, %{regs + 4}, p, 1, 1, 0;}}\\n"\n'
            f'               : {outs}\n'
            f'               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));\n'
            "}")
    return "\n".join(out)


def _scale_table_defs():
    """This function maps every FP8 code times 2^119 to two identical BF16 values."""
    values = []
    for code in range(256):
        magnitude = code & 127
        sign = (code & 128) << 8
        if magnitude == 127:
            bits = 0x7fff
        elif magnitude >= 8:
            bits = sign | (((127 - 7 + 119) << 7) + magnitude * 16)
        elif magnitude:
            exponent = magnitude.bit_length() - 1
            bits = sign | ((127 + 119 - 9 + exponent) << 7) | ((magnitude - (1 << exponent)) << (7 - exponent))
        else:
            bits = sign
        values.append(bits | (bits << 16))
    return ", ".join(f"0x{value:08x}u" for value in values)


CUDA_SRC = CUDA_SRC.replace("WGMMA_DEFS", _wgmma_defs())
CUDA_SRC = CUDA_SRC.replace("SCALE_TABLE_VALUES", _scale_table_defs())

CPP_SRC = """
torch::Tensor moe_forward(torch::Tensor x, torch::Tensor topk_ids, torch::Tensor topk_w, torch::Tensor w13,
                          torch::Tensor s13, torch::Tensor gs13, torch::Tensor w2, torch::Tensor s2, torch::Tensor gs2,
                          torch::Tensor norm_w, int64_t local_start, int64_t lc, int64_t cfg1, int64_t cfg2, int64_t split_tokens, torch::Tensor meta_in,
                          torch::Tensor f13, torch::Tensor f2, bool sc6);
torch::Tensor moe_route(torch::Tensor topk_ids, torch::Tensor local_start, int64_t lc, int64_t cfg1, int64_t split_tokens);
std::vector<torch::Tensor> moe_routing_cluster(torch::Tensor logits, torch::Tensor bias, torch::Tensor local_start, bool engine,
                                               int64_t parts);
std::vector<torch::Tensor> moe_direct_half_raw(torch::Tensor x, torch::Tensor topk_ids, torch::Tensor w13, torch::Tensor s13,
                                               torch::Tensor gs13, torch::Tensor w2, torch::Tensor s2, torch::Tensor gs2,
                                               torch::Tensor norm_w, int64_t local_start, int64_t lc, bool normal);
torch::Tensor moe_engine_forward(torch::Tensor x, torch::Tensor topk_w, torch::Tensor meta, torch::Tensor r13,
                                 torch::Tensor r2, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor norm_w, int64_t lc);
"""

_ext = None


def _module():
    global _ext
    if _ext is None:
        # The ptxas register usage level 10 measured up to 1.2% faster on the scored layer cases.
        _ext = load_inline(name="okc_moe_w4a16_v28", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                           functions=["moe_forward", "moe_route", "moe_routing_cluster", "moe_direct_half_raw", "moe_engine_forward"], extra_cuda_cflags=["-O3", "-Xptxas=--register-usage-level=10", "-prec-div=false", "-prec-sqrt=false", "-gencode=arch=compute_90a,code=sm_90a"])
    return _ext


# This table gives the position of each E2M1 code bit (m, e0, e1, sign) by [parity][pair], matching dq_word in CUDA_SRC.
_POS = [[[6, 7, 8, 15], [28, 29, 30, 5], [25, 26, 27, 2], [4, 0, 1, 3]],
        [[22, 23, 24, 31], [12, 13, 14, 21], [9, 10, 11, 18], [20, 16, 17, 19]]]


def _pack(w, sf):
    """Repacks codes and scales into int32 [E, N/16, K/64, 32, 4] and uint8 [E, N/16, K/128, 32, 2, 2]."""
    n_exp, n, half_k = w.shape
    k = half_k * 2
    g, c = n // 16, k // 64
    pos = torch.tensor(_POS, dtype=torch.int64, device=w.device)
    words = torch.empty((n_exp, g, c, 32, 4), dtype=torch.int32, device=w.device)
    for e in range(n_exp):
        codes = torch.stack((w[e] & 0xF, w[e] >> 4), -1).view(g, 2, 8, c, 4, 2, 4, 2)
        # This permute maps [g, rhalf, r, c, q, h, p, parity] to [g, c, r, q, rhalf, h, parity, p].
        codes = codes.permute(0, 3, 2, 4, 1, 5, 7, 6).to(torch.int64)
        bits = torch.stack([(codes >> b) & 1 for b in range(4)], -1)
        packed = (bits << pos).sum((-1, -2, -3))
        packed = torch.where(packed >= 2**31, packed - 2**32, packed)
        words[e] = packed.reshape(g, c, 32, 4).to(torch.int32)
    # This permute puts each lane's scales for two chunks in 4 bytes as [g, c/2, r, q, chunk, rhalf].
    scales = sf.view(torch.uint8).view(n_exp, g, 2, 8, c // 2, 2, 4).permute(0, 1, 4, 3, 6, 5, 2).contiguous()
    return words, scales


def _pair_layout(words, scales, gate_up):
    """Returns codes [E, pair, chunk pair, chunk, row group, lane] and scales [E, pair, chunk pair, row group, lane]."""
    n_exp, g, c = words.shape[:3]
    sc = scales.reshape(n_exp, g, c // 2, 128).view(torch.int32)
    # Gate row group i pairs with up row group i, and down row groups 2i and 2i + 1 pair.
    if gate_up:
        w = words.view(n_exp, 2, g // 2, c // 2, 2, 32, 4).permute(0, 2, 3, 4, 1, 5, 6)
        s = sc.view(n_exp, 2, g // 2, c // 2, 32).permute(0, 2, 3, 1, 4)
    else:
        w = words.view(n_exp, g // 2, 2, c // 2, 2, 32, 4).permute(0, 1, 3, 4, 2, 5, 6)
        s = sc.view(n_exp, g // 2, 2, c // 2, 32).permute(0, 1, 3, 2, 4)
    return w.contiguous(), s.contiguous()


def _fused_records(words, scales):
    """Returns lossless stage records [E, pair, stage, 576] int32: codes [row group, chunk, lane], then scales."""
    n_exp, pairs, stages = words.shape[:3]
    codes = words.permute(0, 1, 2, 4, 3, 5, 6).reshape(n_exp, pairs, stages, -1)
    return torch.cat((codes, scales.reshape(n_exp, pairs, stages, -1)), dim=-1).contiguous()


def _scale6_records(rec):
    """Returns stage-pair records [..., stage / 2, 1120] with 6-bit scales, or None for scale bytes outside [64, 126]."""
    scales = rec[..., 512:].contiguous().view(torch.uint8)
    if int(scales.min()) < 64 or int(scales.max()) > 126 or rec.shape[-2] % 8:
        return None
    lead = rec.shape[:-1]
    # Each field holds scale byte minus 64, so bytes 64 to 126 become 6-bit values 0 to 62 without loss.
    fields = (scales.view(*lead, 2, 32, 4).transpose(-3, -2).reshape(*lead, 32, 8).to(torch.int64) - 64)
    v = (fields << (torch.arange(8, device=rec.device) * 6)).sum(-1)
    low = v & 0xFFFFFFFF
    high = (v >> 32).view(*lead, 16, 2)
    pairs = high[..., 0] | (high[..., 1] << 16)
    out = torch.cat((low, pairs), dim=-1)
    out = (out - (out >> 31 << 32)).to(torch.int32).view(*lead[:-1], -1, 2, 48)
    codes = rec[..., :512].reshape(*lead[:-1], -1, 2, 512)
    return torch.cat((out[..., 0, :], out[..., 1, :], codes[..., 0, :], codes[..., 1, :]), dim=-1).contiguous()


def _direct_half_bank(words, scales, gate_up):
    """This function appends a lossless weight bank for half-size row tiles."""
    experts, pairs, chunk_pairs = words.shape[:3]
    if gate_up:
        packed = words.view(experts, pairs, chunk_pairs, 2, 2, 32, 2, 2).permute(0, 1, 6, 2, 3, 5, 4, 7)
        packed_scales = scales.view(torch.uint8).view(experts, pairs, chunk_pairs, 2, 32, 2, 2)
        packed_scales = packed_scales.permute(0, 1, 6, 2, 4, 5, 3)
    else:
        packed = words.permute(0, 1, 4, 2, 3, 5, 6)
        packed_scales = scales.permute(0, 1, 3, 2, 4)
    packed = packed.contiguous().view_as(words)
    packed_scales = packed_scales.contiguous().view(experts, -1, 4).view(torch.int32).view_as(scales)
    return torch.cat((words, packed), dim=0), torch.cat((scales, packed_scales), dim=0)


def _records(words, scales, gate_up):
    """Returns lossless stage records [E, tile, stage, warp, 576] int32: codes [row half, chunk, lane], then scales [row half, lane]."""
    n_exp, g, c = words.shape[:3]
    sc = scales.reshape(n_exp, g, c // 2, 128).view(torch.int32)
    tiles = g // 8
    # Gate-up warps pair gate and up groups, and down warps take two adjacent groups.
    if gate_up:
        w = words.view(n_exp, 2, tiles, 4, c // 2, 2, 32, 4).permute(0, 2, 4, 3, 1, 5, 6, 7)
        s = sc.view(n_exp, 2, tiles, 4, c // 2, 32).permute(0, 2, 4, 3, 1, 5)
    else:
        w = words.view(n_exp, tiles, 4, 2, c // 2, 2, 32, 4).permute(0, 1, 4, 2, 3, 5, 6, 7)
        s = sc.view(n_exp, tiles, 4, 2, c // 2, 32).permute(0, 1, 4, 2, 3, 5)
    rec = torch.empty((n_exp, tiles, c // 2, 4, 576), dtype=torch.int32, device=words.device)
    rec[..., :512].view(n_exp, tiles, c // 2, 4, 2, 2, 32, 4).copy_(w)
    rec[..., 512:].view(n_exp, tiles, c // 2, 4, 2, 32).copy_(s)
    return rec


def _moe_state(w13_q, w13_sf, w13_gs, w2_q, w2_sf, w2_gs, norm_w):
    """This function returns the packed experts and the compiled extension."""
    state = {"ext": _module(), "gs13": w13_gs.float().contiguous(), "gs2": w2_gs.float().contiguous(),
             "norm_w": norm_w.contiguous()}
    p13, p2 = _pack(w13_q, w13_sf), _pack(w2_q, w2_sf)
    state["w13"], state["s13"] = _pair_layout(*p13, True)
    state["w2"], state["s2"] = _pair_layout(*p2, False)
    state["f13"], state["f2"] = _fused_records(state["w13"], state["s13"]), _fused_records(state["w2"], state["s2"])
    c13, c2 = _scale6_records(state["f13"]), _scale6_records(state["f2"])
    state["sc6"] = c13 is not None and c2 is not None
    if state["sc6"]:
        state["f13"], state["f2"] = c13, c2
    verify_codes, down_codes = w13_sf.view(torch.uint8), w2_sf.view(torch.uint8)
    state["normal_verify_scales"] = int(verify_codes.min()) >= 8 and int(verify_codes.max()) <= 126
    shapes = w13_q.shape[1:] == (8192, 2048) and w2_q.shape[1:] == (4096, 2048)
    # The engine decodes scales arithmetically and streams K = 4096 in 32 stages.
    state["engine"] = (shapes and state["normal_verify_scales"] and int(down_codes.min()) >= 8
                       and int(down_codes.max()) <= 126)
    if shapes:
        state["w13"], state["s13"] = _direct_half_bank(state["w13"], state["s13"], True)
        state["w2"], state["s2"] = _direct_half_bank(state["w2"], state["s2"], False)
    if state["engine"]:
        state["r13"], state["r2"] = _records(*p13, True), _records(*p2, False)
    torch.cuda.synchronize()
    return state


def _moe_call(state, x, topk_ids, topk_w, local_start, lc, cfg, meta=None):
    """Returns this GPU's routed-expert output as bfloat16 [M, H], with cfg = (gate/up config, down config)."""
    if state["normal_verify_scales"] and cfg[0] == 4100322:
        cfg = (14100322, *cfg[1:])
    return state["ext"].moe_forward(x, topk_ids, topk_w, state["w13"], state["s13"], state["gs13"], state["w2"],
                                    state["s2"], state["gs2"], state["norm_w"], local_start, lc, cfg[0], cfg[1],
                                    cfg[2] if len(cfg) > 2 else 0,
                                    meta if meta is not None else x.new_empty(0, dtype=torch.int32), state["f13"], state["f2"],
                                    state["sc6"])


# From this many tokens on, the MV-2 engine runs both expert GEMMs in one launch.
ENGINE_MIN_TOKENS = 113


def _use_engine(state, tokens):
    return state["moe"]["engine"] and (tokens >= ENGINE_MIN_TOKENS or 16 < tokens <= 32)


def _moe_config(m):
    """Returns the gate-up and down kernel config codes, which pack the template parameters into decimal digits."""
    if m <= 40:
        return 6011412, 6011412
    return 4100322, 4100322, 8


PROJ_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define DEV __device__ __forceinline__

DEV uint32_t sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint32_t bar, uint32_t n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(n) : "memory"); }
DEV void mbar_expect(uint32_t bar, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory"); }
DEV void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
DEV void mbar_wait(uint32_t bar, uint32_t par) {
  asm volatile("{\n.reg .pred p;\nW%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W%=;\n}\n" :: "r"(bar), "r"(par) : "memory");
}
DEV void st_async4(uint32_t dst, uint32_t bar, float4 v) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
}
DEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEV void tma_x(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;"
               :: "r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar), "l"(pol) : "memory");
}
// Build the descriptor of a K-major operand with 128-byte swizzled rows in 1024-byte groups.
DEV uint64_t sdesc(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
DEV void wgmma_r8(float* d, uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, %4, %5, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "l"(da), "l"(db), "r"(1));
}
DEV uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
DEV void mma(float* c, uint4 a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
// These PDL helpers let the next kernel start early and make this kernel wait for the previous kernel.
DEV void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEV void pdl_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
static cudaLaunchAttribute pdl_attr() {
  cudaLaunchAttribute a;
  a.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  a.val.programmaticStreamSerializationAllowed = 1;
  return a;
}
DEV void bar_cons(int n) { asm volatile("bar.sync 1, %0;" :: "r"(n) : "memory"); }

// Return the slot of output (row, tok) in one warp's accumulator fragments, which are lane-fastest.
template <int NT> DEV int frag_index(int row, int tok) {
  const int c = ((row >> 3) & 1) * 2 + (tok & 1);
  const int lane = (row & 7) * 4 + ((tok & 7) >> 1);
  return (((row >> 4) * NT + (tok >> 3)) * 4 + c) * 32 + lane;
}

WGMMA_DEFS

template <bool F32OUT> DEV void store4(void* out, size_t idx, float4 v) {
  if constexpr (F32OUT) {
    *(float4*)((float*)out + idx) = v;
  } else {
    __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
    uint2 u;
    u.x = *(uint32_t*)&lo;
    u.y = *(uint32_t*)&hi;
    *(uint2*)((__nv_bfloat16*)out + idx) = u;
  }
}

template <int V> struct IntC { static constexpr int value = V; };
// Each warp transposes its 16 BF16 rows per token into shared memory, then writes 16-byte row chunks.
template <int NJ> DEV void store_tile_bf16(uint8_t* tile, const float* v, __nv_bfloat16* out, size_t gbase, int Nout,
                                           int tokbase, int nval, int lane) {
  const int i = lane >> 3, c = lane & 7;
#pragma unroll
  for (int jj = 0; jj < NJ; jj += 2) {
    uint32_t r[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const __nv_bfloat162 p = __floats2bfloat162_rn(v[(jj + (q >> 1)) * 4 + (q & 1) * 2], v[(jj + (q >> 1)) * 4 + (q & 1) * 2 + 1]);
      r[q] = *(const uint32_t*)&p;
    }
    const uint32_t a = sa(tile + ((jj + (i >> 1)) * 8 + c) * 32 + (i & 1) * 16);
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                 :: "r"(a), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
  }
  __syncwarp();
#pragma unroll
  for (int q = lane; q < NJ * 16; q += 32) {
    const int tok = tokbase + (q >> 1);
    if (tok < nval) *(uint4*)(out + gbase + (size_t)tok * Nout + (q & 1) * 8) = *(const uint4*)(tile + q * 16);
  }
}

// Each CTA computes 64*WGR weight rows and RR router rows over one K slice.
template <int WGR, int N, int KB, int XREP, int C, bool F32OUT, int RR>
__global__ void __launch_bounds__(128 * WGR + (RR > 0 && N < 64 ? 128 : 0) + 32 + ((RR == 0 && C == 1 && N <= 32) ? 32 : 0), 1)
wg_kernel(const __grid_constant__ CUtensorMap xmap, const __nv_bfloat16* __restrict__ wp, void* __restrict__ out,
          int m, int Nout, int K, int ld_rg, int stages, int xstages, const __nv_bfloat16* __restrict__ rwp,
          float* __restrict__ rout) {
  constexpr int NCT = WGR * 128;
  constexpr int RG = 64 * WGR;
  constexpr int KCX = 64 * KB, KCW = KCX * XREP;
  constexpr int SB = RG * KCW * 2;
  constexpr int XBOX = N * 128;
  constexpr int XB = KB * XBOX;
  constexpr int NACC = N / 2;
  // From 64 tokens the consumer warpgroup runs the router rows as m64n8 wgmma on swizzled 64-column chunks.
  constexpr bool RWG = RR > 0 && N >= 64;
  constexpr int RB = RWG ? RR * 2 * KCX * 2 : RR * 2 * (KCX + 8) * 2, RW = RR > 0 && !RWG ? 4 : 0;
  // Each cluster rank sums RS output rows from one partial buffer per source rank.
  constexpr int RS = RG / C, RSP = RS + 4;
  constexpr bool ASYNC_RED = C > 1 && RR == 0 && !F32OUT && N == 32;
  // A 128-token CTA that owns the full K stores BF16 rows from its accumulators without the FP32 reduction pass.
  constexpr bool DIRECT = C == 1 && RR == 0 && !F32OUT && WGR == 1 && N == 128;
  // The 2-CTA wgmma pooler pushes peer partials with st.async into a separate region and waits on one mbarrier.
  constexpr bool PUSH = RWG && C == 2 && !F32OUT && WGR == 1;

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint64_t* full = (uint64_t*)smem;
  uint64_t* empty = full + 16;
  uint64_t* xfull = empty + 16;
  uint64_t* xempty = xfull + 16;
  uint64_t* rbar = xempty + 16;
  uint8_t* ring = smem + 1024;
  uint8_t* xring = ring + stages * SB;
  uint8_t* rring = xring + xstages * XB;
  float* rred = (float*)(rring + stages * RB);
  float* recv = ASYNC_RED ? (float*)rring : (float*)ring;

  const int rg = blockIdx.x / C, rank = blockIdx.x % C, tt = blockIdx.y;
  const int ns = K / KCX / C, ks0 = rank * ns;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int tok0 = tt * N;
  const int nval = min(N, m - tok0);

  if (threadIdx.x == 0) {
    for (int s = 0; s < stages; ++s) { mbar_init(sa(&full[s]), 1); mbar_init(sa(&empty[s]), WGR * 4 + RW); }
    for (int s = 0; s < xstages; ++s) { mbar_init(sa(&xfull[s]), 1); mbar_init(sa(&xempty[s]), WGR * 4 + RW); }
    *(volatile int*)(rbar + 1) = 0;
    if constexpr (ASYNC_RED || PUSH) {
      mbar_init(sa(rbar), 1);
      mbar_expect(sa(rbar), PUSH ? (RS * N + NCT * N / 32) * 4 : C * ((nval + 1) & ~1) * RS * 4);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  pdl_launch();
  if constexpr (C > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

  if constexpr (RR == 0 && C == 1 && N <= 32) {
    if (warp == WGR * 4 + 1) {
      if (lane == 0) {
        uint64_t xpol;
        asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(xpol));
        pdl_wait();
        *(volatile int*)(rbar + 1) = 1;
        int xs = 0, xpar = 1;
        for (int jx = 0; jx < ns; ++jx) {
          mbar_wait(sa(&xempty[xs]), xpar);
          mbar_expect(sa(&xfull[xs]), XB);
#pragma unroll
          for (int kx = 0; kx < KB; ++kx)
            tma_x(sa(xring + xs * XB + kx * XBOX), &xmap, (ks0 + jx) * KCX + kx * 64, tok0, sa(&xfull[xs]), xpol);
          if (++xs == xstages) { xs = 0; xpar ^= 1; }
        }
      }
      if (lane != 0) pdl_wait();
      return;
    }
    if (warp == WGR * 4) {
      if (lane == 0) {
        uint64_t pol;
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
        const __nv_bfloat16* src = wp + ((size_t)ks0 * ld_rg + rg) * (RG * KCW);
        const size_t step = (size_t)ld_rg * (RG * KCW);
        int s = 0, par = 1;
        for (int j = 0; j < ns; ++j) {
          if (j >= 2) {
            const int q = j - 2;
            const uint32_t fb = sa(&full[q % stages]), fp = (q / stages) & 1;
            while (!*(volatile int*)(rbar + 1)) {
              uint32_t done;
              asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n" : "=r"(done) : "r"(fb), "r"(fp) : "memory");
              if (done) break;
              __nanosleep(64);
            }
          }
          mbar_wait(sa(&empty[s]), par);
          mbar_expect(sa(&full[s]), SB);
          bulk_g2s(sa(ring + s * SB), src, SB, sa(&full[s]), pol);
          src += step;
          if (++s == stages) { s = 0; par ^= 1; }
        }
      }
      pdl_wait();
      return;
    }
  }
  if (warp == WGR * 4 + RW) {
    if (lane == 0) {
      // Every row group rereads the x tiles within this call, so x stays resident while weights stream once.
      uint64_t pol, xpol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(xpol));
      const __nv_bfloat16* src = wp + ((size_t)ks0 * ld_rg + rg) * (RG * KCW);
      const size_t step = (size_t)ld_rg * (RG * KCW);
      const __nv_bfloat16* rsrc = rwp + ((size_t)ks0 * ld_rg + rg) * (RB / 2);
      // The x ring is shallower, so the producer issues each x tile lag steps after its weights.
      const int lag = stages - xstages;
      // At 9-32 tokens the o projection issues four weight stages before its wait; more stages slow its predecessor.
      const int pre = min(K == 4096 ? stages : K == 1024 && N <= 32 ? 4 : max(lag, 1), ns);
      int s = 0, par = 1, xs = 0, xpar = 1;
      auto issue_w = [&]() {
        mbar_wait(sa(&empty[s]), par);
        mbar_expect(sa(&full[s]), SB + RB);
        bulk_g2s(sa(ring + s * SB), src, SB, sa(&full[s]), pol);
        if constexpr (RR > 0) {
          bulk_g2s(sa(rring + s * RB), rsrc, RB, sa(&full[s]), pol);
          rsrc += (size_t)ld_rg * (RB / 2);
        }
        src += step;
        if (++s == stages) { s = 0; par ^= 1; }
      };
      // The weight stages that precede the first x tile need no activations, so they go out before the wait.
      for (int j = 0; j < pre; ++j) issue_w();
      pdl_wait();
      for (int j = 0; j < ns + lag; ++j) {
        if (j >= pre && j < ns) issue_w();
        const int jx = j - lag;
        if (jx >= 0) {
          mbar_wait(sa(&xempty[xs]), xpar);
          mbar_expect(sa(&xfull[xs]), XB);
#pragma unroll
          for (int kx = 0; kx < KB; ++kx)
            tma_x(sa(xring + xs * XB + kx * XBOX), &xmap, (ks0 + jx) * KCX + kx * 64, tok0, sa(&xfull[xs]), xpol);
          if (++xs == xstages) { xs = 0; xpar ^= 1; }
        }
      }
    }
    if (lane != 0) pdl_wait();
    return;
  }

  if constexpr (RR > 0 && !RWG) {
    if (warp >= WGR * 4) {
      // Each router warp runs mma.sync on every fourth k16 step of the RR hi rows and RR lo rows.
      constexpr int NT8 = N / 8, RS2 = (KCX + 8) * 2;
      const int rw = warp - WGR * 4;
      float racc[NT8][4];
#pragma unroll
      for (int i = 0; i < NT8; ++i)
#pragma unroll
        for (int k = 0; k < 4; ++k) racc[i][k] = 0.f;
      pdl_wait();
      int s = 0, par = 0, xs = 0, xpar = 0;
      for (int j = 0; j < ns; ++j) {
        mbar_wait(sa(&full[s]), par);
        mbar_wait(sa(&xfull[xs]), xpar);
        const uint32_t xt = sa(xring + xs * XB), wt = sa(rring + s * RB);
        for (int kk = rw; kk < KCX / 16; kk += 4) {
          // Rows 8-15 of the A tile repeat rows 0-7, and the code ignores their outputs.
          uint4 a;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                       : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "r"(wt + (lane & 7) * RS2 + kk * 32 + (lane >> 4) * 16));
          const int kx = kk >> 2, c = (kk & 3) * 2 + ((lane >> 3) & 1);
#pragma unroll
          for (int nt = 0; nt < NT8; nt += 2) {
            const int tok = nt * 8 + (lane >> 4) * 8 + (lane & 7);
            uint32_t b0, b1, b2, b3;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(xt + kx * XBOX + tok * 128 + ((c ^ (tok & 7)) << 4)));
            mma(racc[nt], a, b0, b1);
            mma(racc[nt + 1], a, b2, b3);
          }
        }
        // This fence orders the warp's generic reads before the next bulk copy overwrites the stage.
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane == 0) {
          mbar_arrive(sa(&empty[s]));
          mbar_arrive(sa(&xempty[xs]));
        }
        if (++s == stages) { s = 0; par ^= 1; }
        if (++xs == xstages) { xs = 0; xpar ^= 1; }
      }
      // Rank 0 receives each warp's sums of hi rows 0-3 and lo rows 4-7.
      if constexpr (C > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
      const int g = lane >> 2, t = lane & 3;
#pragma unroll
      for (int nt = 0; nt < NT8; ++nt) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const float v = racc[nt][h] + __shfl_down_sync(0xFFFFFFFFu, racc[nt][h], 16);
          if (g < RR) {
            uint32_t a = sa(rred + ((rank * 4 + rw) * RR + g) * N + nt * 8 + 2 * t + h);
            if constexpr (C > 1) {
              asm volatile("mapa.shared::cluster.u32 %0, %0, %1;" : "+r"(a) : "r"(0));
              asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(a), "f"(v) : "memory");
            } else {
              asm volatile("st.shared.f32 [%0], %1;" :: "r"(a), "f"(v) : "memory");
            }
          }
        }
      }
      if constexpr (C > 1) {
        asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
        asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
      } else {
        asm volatile("bar.sync 3, 128;" ::: "memory");
      }
      if (rank == 0) {
        for (int idx = threadIdx.x - WGR * 128; idx < RR * N; idx += 128) {
          const int row = idx / N, tok = idx % N;
          if (tok < nval) {
            float v = 0.f;
            for (int r = 0; r < C * 4; ++r) v += rred[(r * RR + row) * N + tok];
            rout[(size_t)(tok0 + tok) * (ld_rg * RR) + rg * RR + row] = v;
          }
        }
      }
      return;
    }
  }

  pdl_wait();
  const int wr = warp >> 2;
  float acc[NACC];
#pragma unroll
  for (int i = 0; i < NACC; ++i) acc[i] = 0.f;
  float racw[RWG ? N / 64 : 1][4] = {};

  int s = 0, par = 0, prev = -1, xs = 0, xpar = 0, xprev = -1;
  const uint32_t ring_a = sa(ring), xring_a = sa(xring);
  for (int j = 0; j < ns; ++j) {
    mbar_wait(sa(&full[s]), par);
    mbar_wait(sa(&xfull[xs]), xpar);
    const uint32_t st = ring_a + s * SB, xt = xring_a + xs * XB;
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
    for (int kx = 0; kx < KB; ++kx) {
      const uint64_t db = sdesc(xt + kx * XBOX);
#pragma unroll
      for (int r = 0; r < XREP; ++r) {
        const uint64_t da = sdesc(st + ((r * KB + kx) * WGR + wr) * 8192);
#pragma unroll
        for (int k16 = 0; k16 < 4; ++k16) wgmma_n<N>(acc, da + 2 * k16, db + 2 * k16);
      }
      if constexpr (RWG) {
        // The x tile of 64 tokens is the A operand, and the 8 router rows are the B operand.
        const uint64_t dr = sdesc(sa(rring + s * RB) + kx * 1024);
#pragma unroll
        for (int mt = 0; mt < N / 64; ++mt) {
          const uint64_t dx = sdesc(xt + kx * XBOX + mt * 8192);
#pragma unroll
          for (int k16 = 0; k16 < 4; ++k16) wgmma_r8(racw[mt], dx + 2 * k16, dr + 2 * k16);
        }
      }
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    if (prev >= 0 && lane == 0) {
      mbar_arrive(sa(&empty[prev]));
      mbar_arrive(sa(&xempty[xprev]));
    }
    prev = s;
    xprev = xs;
    if (++s == stages) { s = 0; par ^= 1; }
    if (++xs == xstages) { xs = 0; xpar ^= 1; }
  }
  if constexpr (DIRECT) {
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    // These empty statements keep every accumulator read after the wait.
#pragma unroll
    for (int i = 0; i < NACC; ++i) asm volatile("" : "+f"(acc[i]) :: "memory");
    // Ring reuse requires a fence between asynchronous reads and generic stores.
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    bar_cons(NCT);
    float v[NACC];
#pragma unroll
    for (int i = 0; i < NACC; ++i) v[i] = 0.f + acc[i];
    store_tile_bf16<N / 8>(ring + (warp & 3) * (N * 32), v, (__nv_bfloat16*)out, (size_t)tok0 * Nout + rg * RG + (warp & 3) * 16,
                           Nout, 0, nval, lane);
    return;
  }
  if constexpr (PUSH) {
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    // These empty statements keep every accumulator read after the wait.
#pragma unroll
    for (int i = 0; i < NACC; ++i) asm volatile("" : "+f"(acc[i]) :: "memory");
#pragma unroll
    for (int mt = 0; mt < N / 64; ++mt)
#pragma unroll
      for (int q = 0; q < 4; ++q) asm volatile("" : "+f"(racw[mt][q]) :: "memory");
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    const int g = lane >> 2, t = lane & 3, w4 = warp & 3;
    constexpr int NJ = N / 16;
    static_assert(N == 128, "each rank owns one 64-token router block");
    float4* rows_in = (float4*)rred;
    float4* rtr_in = rows_in + 4 * NJ * 32;
    // Rank H owns tokens H*N/2 to H*N/2+N/2-1 of all rows, so every warp shares the pushes and stores.
    auto epi = [&](auto hc) {
      constexpr int H = decltype(hc)::value, OWN = H * NJ, PEER = (1 - H) * NJ;
      uint32_t dst = sa(rows_in + w4 * NJ * 32 + lane), bar = sa(rbar);
      asm volatile("mapa.shared::cluster.u32 %0, %0, %1;" : "+r"(dst) : "r"(1 - H));
      asm volatile("mapa.shared::cluster.u32 %0, %0, %1;" : "+r"(bar) : "r"(1 - H));
#pragma unroll
      for (int jj = 0; jj < NJ; ++jj)
        st_async4(dst + jj * 512, bar, make_float4(acc[(PEER + jj) * 4], acc[(PEER + jj) * 4 + 1], acc[(PEER + jj) * 4 + 2],
                                                   acc[(PEER + jj) * 4 + 3]));
      uint32_t rdst = sa(rtr_in + w4 * 32 + lane), rb = sa(rbar);
      asm volatile("mapa.shared::cluster.u32 %0, %0, %1;" : "+r"(rdst) : "r"(1 - H));
      asm volatile("mapa.shared::cluster.u32 %0, %0, %1;" : "+r"(rb) : "r"(1 - H));
      st_async4(rdst, rb, make_float4(racw[1 - H][0], racw[1 - H][1], racw[1 - H][2], racw[1 - H][3]));
      mbar_wait(sa(rbar), 0);
      {
        // For its 64 tokens, each rank adds hi and lo parts per rank, then adds the ranks in rank order.
        const float4 p4 = rtr_in[w4 * 32 + lane];
        const float pv[4] = {p4.x, p4.y, p4.z, p4.w};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float vo = racw[H][q] + __shfl_down_sync(0xFFFFFFFFu, racw[H][q], 2);
          const float vp = pv[q] + __shfl_down_sync(0xFFFFFFFFu, pv[q], 2);
          const int tok = H * 64 + w4 * 16 + g + (q >> 1) * 8;
          if (t < 2 && tok < nval)
            rout[(size_t)(tok0 + tok) * (ld_rg * RR) + rg * RR + 2 * t + (q & 1)] = H == 0 ? (0.f + vo) + vp : (0.f + vp) + vo;
        }
      }
      float v[NJ * 4];
#pragma unroll
      for (int jj = 0; jj < NJ; ++jj) {
        const float4 p4 = rows_in[(w4 * NJ + jj) * 32 + lane];
        const float pv[4] = {p4.x, p4.y, p4.z, p4.w};
#pragma unroll
        for (int k = 0; k < 4; ++k)
          v[jj * 4 + k] = H == 0 ? (0.f + acc[(OWN + jj) * 4 + k]) + pv[k] : (0.f + pv[k]) + acc[(OWN + jj) * 4 + k];
      }
      // Every lane has read its partials before the transposed tile overwrites this warp's slot.
      __syncwarp();
      store_tile_bf16<NJ>((uint8_t*)(rows_in + w4 * NJ * 32), v, (__nv_bfloat16*)out, (size_t)tok0 * Nout + rg * RG + w4 * 16,
                          Nout, OWN * 8, nval, lane);
    };
    if (rank == 0) epi(IntC<0>{}); else epi(IntC<1>{});
    return;
  }
  if constexpr (ASYNC_RED) {
    // Result operands keep register reads after matrix completion.
    asm volatile("wgmma.wait_group.sync.aligned 0;"
                 : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]),
                   "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]),
                   "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]),
                   "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15])
                 :: "memory");
  } else {
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  }
  // Ring reuse requires a fence between asynchronous reads and generic stores.
  if constexpr (!ASYNC_RED) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  if constexpr (C > 1) {
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    if constexpr (!ASYNC_RED)
      asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  } else {
    bar_cons(NCT);
  }

  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int row = wr * 64 + (warp & 3) * 16 + h * 8 + g;
    const int owner = row / RS, lrow = row % RS;
    uint32_t base = sa(recv + rank * (N * RSP) + lrow), bar = sa(rbar);
    if constexpr (C > 1) asm volatile("mapa.shared::cluster.u32 %0, %0, %1;" : "+r"(base) : "r"(owner));
    if constexpr (ASYNC_RED) asm volatile("mapa.shared::cluster.u32 %0, %0, %1;" : "+r"(bar) : "r"(owner));
#pragma unroll
    for (int jn = 0; jn < N / 8; ++jn) {
      const int tok = jn * 8 + 2 * t;
      const uint32_t a0 = base + (tok * RSP) * 4, a1 = a0 + RSP * 4;
      if constexpr (ASYNC_RED) {
        const float x0 = acc[jn * 4 + h * 2], x1 = acc[jn * 4 + h * 2 + 1];
        const float4 v0 = make_float4(x0, __shfl_down_sync(0xFFFFFFFFu, x0, 4),
                                     __shfl_down_sync(0xFFFFFFFFu, x0, 8), __shfl_down_sync(0xFFFFFFFFu, x0, 12));
        const float4 v1 = make_float4(x1, __shfl_down_sync(0xFFFFFFFFu, x1, 4),
                                     __shfl_down_sync(0xFFFFFFFFu, x1, 8), __shfl_down_sync(0xFFFFFFFFu, x1, 12));
        if ((g & 3) == 0 && tok < nval) {
          st_async4(a0, bar, v0);
          st_async4(a1, bar, v1);
        }
      } else if (tok < nval) {
        if constexpr (C > 1) {
          asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(a0), "f"(acc[jn * 4 + h * 2]) : "memory");
          asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(a1), "f"(acc[jn * 4 + h * 2 + 1]) : "memory");
        } else {
          asm volatile("st.shared.f32 [%0], %1;" :: "r"(a0), "f"(acc[jn * 4 + h * 2]) : "memory");
          asm volatile("st.shared.f32 [%0], %1;" :: "r"(a1), "f"(acc[jn * 4 + h * 2 + 1]) : "memory");
        }
      }
    }
  }
  if constexpr (RWG) {
    // Lanes t and t+2 hold the hi and lo parts of one router row, so one shuffle adds them.
#pragma unroll
    for (int mt = 0; mt < N / 64; ++mt)
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float v = racw[mt][q] + __shfl_down_sync(0xFFFFFFFFu, racw[mt][q], 2);
        const int tok = mt * 64 + (warp & 3) * 16 + g + (q >> 1) * 8;
        if (t < 2) {
          uint32_t a = sa(rred + (rank * RR + 2 * t + (q & 1)) * N + tok);
          if constexpr (C > 1) {
            asm volatile("mapa.shared::cluster.u32 %0, %0, %1;" : "+r"(a) : "r"(0));
            asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(a), "f"(v) : "memory");
          } else {
            asm volatile("st.shared.f32 [%0], %1;" :: "r"(a), "f"(v) : "memory");
          }
        }
      }
  }
  if constexpr (ASYNC_RED) {
    mbar_wait(sa(rbar), 0);
  } else if constexpr (C > 1) {
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  } else {
    bar_cons(NCT);
  }
  if constexpr (RWG) {
    // Rank 0 adds the cluster partials of each router row in rank order.
    if (rank == 0)
      for (int idx = threadIdx.x; idx < RR * N; idx += NCT) {
        const int row = idx / N, tok = idx % N;
        if (tok < nval) {
          float v = 0.f;
          for (int r = 0; r < C; ++r) v += rred[(r * RR + row) * N + tok];
          rout[(size_t)(tok0 + tok) * (ld_rg * RR) + rg * RR + row] = v;
        }
      }
  }
  for (int idx = threadIdx.x; idx < nval * (RS / 4); idx += NCT) {
    const int tok = idx / (RS / 4), row = (idx % (RS / 4)) * 4;
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int r = 0; r < C; ++r) {
      const float4 b = *(const float4*)(recv + r * (N * RSP) + tok * RSP + row);
      a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
    }
    store4<F32OUT>(out, (size_t)(tok0 + tok) * Nout + rg * RG + rank * RS + row, a);
  }
}

// Each CTA computes 16*RT weight rows over one cluster-rank K slice with eight compute warps.
template <int RT, int NT, int KBX, int XREP, int C, bool F32OUT>
__global__ void __launch_bounds__(320, 1)
proj_kernel(const __nv_bfloat16* __restrict__ wp, const __nv_bfloat16* x, void* __restrict__ out,
            int m, int N, int K, int ld_rg, int stages) {
  constexpr int RG = 16 * RT, T = 8 * NT;
  constexpr int KCX = 256 * KBX, KCW = KCX * XREP;
  constexpr int SB = RG * KCW * 2;
  // Padding puts the two rows of one LDS.128 phase in different bank halves.
  constexpr int XS = KCX * 2 + 64;
  constexpr int XB = T * XS;
  constexpr int CLBYTES = C > 1 ? C * RG * T * 4 : 0;

  extern __shared__ __align__(128) uint8_t smem[];
  uint64_t* wfull = (uint64_t*)smem;
  uint64_t* xfull = wfull + 16;
  uint64_t* empty = xfull + 16;
  float* cl = (float*)(smem + 384);
  uint8_t* ring = smem + 384 + CLBYTES;
  uint8_t* xring = ring + stages * SB;

  const int rg = blockIdx.x / C, rank = blockIdx.x % C, tt = blockIdx.y;
  const int ns = K / KCX / C, ks0 = rank * ns;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int tok0 = tt * T;
  const int nval = min(T, m - tok0);

  if (threadIdx.x == 0) {
    for (int s = 0; s < stages; ++s) {
      mbar_init(sa(&wfull[s]), 1);
      mbar_init(sa(&xfull[s]), 32);
      mbar_init(sa(&empty[s]), 8);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  pdl_launch();
  if constexpr (C > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

  // Warp 8 bulk-copies weight stages, and warp 9 copies x tiles with cp.async.
  if (warp == 8) {
    if (lane == 0) {
      uint64_t pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      const __nv_bfloat16* src = wp + ((size_t)ks0 * ld_rg + rg) * (RG * KCW);
      const size_t step = (size_t)ld_rg * (RG * KCW);
      int s = 0, par = 1;
      for (int j = 0; j < ns; ++j) {
        mbar_wait(sa(&empty[s]), par);
        mbar_expect(sa(&wfull[s]), SB);
        bulk_g2s(sa(ring + s * SB), src, SB, sa(&wfull[s]), pol);
        src += step;
        if (++s == stages) { s = 0; par ^= 1; }
      }
    }
    pdl_wait();
    return;
  }
  // Only the weight warp may run before the previous kernel ends.
  pdl_wait();
  if (warp == 9) {
    const __nv_bfloat16* src = x + (size_t)tok0 * K + (size_t)ks0 * KCX;
    int s = 0, par = 1;
    for (int j = 0; j < ns; ++j) {
      mbar_wait(sa(&empty[s]), par);
      const uint32_t dst = sa(xring + s * XB);
      for (int idx = lane; idx < nval * (KCX / 8); idx += 32) {
        const int row = idx / (KCX / 8), ch = idx % (KCX / 8);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst + row * XS + ch * 16),
                     "l"(src + (size_t)row * K + (size_t)j * KCX + ch * 8) : "memory");
      }
      asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(sa(&xfull[s])) : "memory");
      if (++s == stages) { s = 0; par ^= 1; }
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    return;
  }

  const int g = lane >> 2, t = lane & 3;
  float acc[RT][NT][4];
#pragma unroll
  for (int i = 0; i < RT; ++i)
#pragma unroll
    for (int q = 0; q < NT; ++q)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[i][q][c] = 0.f;

  int s = 0, par = 0;
  const uint32_t ring_a = sa(ring), xring_a = sa(xring);
  for (int j = 0; j < ns; ++j) {
    mbar_wait(sa(&xfull[s]), par);
    mbar_wait(sa(&wfull[s]), par);
    const uint32_t st = ring_a + s * SB, xt = xring_a + s * XB;
#pragma unroll
    for (int i = 0; i < KBX; ++i) {
      uint4 b[NT];
#pragma unroll
      for (int q = 0; q < NT; ++q) b[q] = lds128(xt + (q * 8 + g) * XS + (warp + 8 * i) * 64 + t * 16);
#pragma unroll
      for (int r = 0; r < XREP; ++r) {
        const int wb = r * 8 * KBX + warp + 8 * i;
#pragma unroll
        for (int rt = 0; rt < RT; ++rt) {
          const uint32_t ap = st + ((wb * RT + rt) * 32 + lane) * 32;
          const uint4 a0 = lds128(ap), a1 = lds128(ap + 16);
#pragma unroll
          for (int q = 0; q < NT; ++q) { mma(acc[rt][q], a0, b[q].x, b[q].y); mma(acc[rt][q], a1, b[q].z, b[q].w); }
        }
      }
    }
    // This fence orders the warp's generic reads before the next bulk copy overwrites the stage.
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncwarp();
    if (lane == 0) mbar_arrive(sa(&empty[s]));
    if (++s == stages) { s = 0; par ^= 1; }
  }

  // Warps reduce their partials through the drained ring buffer in fragment order.
  bar_cons(256);
  float* red = (float*)ring;
#pragma unroll
  for (int i = 0; i < RT; ++i)
#pragma unroll
    for (int q = 0; q < NT; ++q)
#pragma unroll
      for (int c = 0; c < 4; ++c) red[warp * (RG * T) + ((i * NT + q) * 4 + c) * 32 + lane] = acc[i][q][c];
  bar_cons(256);
  if constexpr (C > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  const int ctid = threadIdx.x;
  for (int idx = ctid; idx < nval * (RG / 4); idx += 256) {
    const int tok = idx / (RG / 4), row = (idx % (RG / 4)) * 4;
    float v[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int f = frag_index<NT>(row + e, tok);
      float a = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) a += red[w * (RG * T) + f];
      v[e] = a;
    }
    const float4 p = make_float4(v[0], v[1], v[2], v[3]);
    if constexpr (C == 1) {
      store4<F32OUT>(out, (size_t)(tok0 + tok) * N + rg * RG + row, p);
    } else {
      uint32_t dst = sa(cl + rank * (RG * T) + tok * RG + row);
      asm volatile("mapa.shared::cluster.u32 %0, %0, 0;" : "+r"(dst));
      asm volatile("st.shared::cluster.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(dst), "f"(p.x), "f"(p.y), "f"(p.z), "f"(p.w) : "memory");
    }
  }
  if constexpr (C > 1) {
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    if (rank != 0) return;
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    for (int idx = ctid; idx < nval * (RG / 4); idx += 256) {
      const int tok = idx / (RG / 4), row = (idx % (RG / 4)) * 4;
      float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int r = 0; r < C; ++r) {
        const float4 b = *(const float4*)(cl + r * (RG * T) + tok * RG + row);
        a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
      }
      store4<F32OUT>(out, (size_t)(tok0 + tok) * N + rg * RG + row, a);
    }
  }
}

template <int RT, int NT, int KBX, int XREP, int C, bool F32OUT>
void launch_mma(torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t N, int64_t ld_rg, int64_t budget) {
  constexpr int RG = 16 * RT, T = 8 * NT, KCX = 256 * KBX, SB = RG * KCX * XREP * 2;
  constexpr int XB = T * (KCX * 2 + 64);
  constexpr int CLBYTES = C > 1 ? C * RG * T * 4 : 0;
  const int m = x.size(0), K = x.size(1);
  const int ns = K / KCX / C;
  TORCH_CHECK(ns * KCX * C == K && N % RG == 0, "shape does not fit the tile plan");
  const int stages = std::max(1, std::min<int>({16, ns, (int)((budget - 384 - CLBYTES) / (SB + XB))}));
  const int smem = 384 + CLBYTES + std::max(stages * (SB + XB), 8 * RG * T * 4);
  auto kern = proj_kernel<RT, NT, KBX, XREP, C, F32OUT>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((N / RG) * C, (m + T - 1) / T);
  cfg.blockDim = dim3(320);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr;
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = C;
  attr.val.clusterDim.y = 1;
  attr.val.clusterDim.z = 1;
  cudaLaunchAttribute attrs[2] = {pdl_attr(), attr};
  cfg.attrs = attrs;
  cfg.numAttrs = C > 1 ? 2 : 1;
  const cudaError_t err = cudaLaunchKernelEx(&cfg, kern, (const __nv_bfloat16*)wp.data_ptr(), (const __nv_bfloat16*)x.data_ptr(),
                                             out.data_ptr(), m, (int)N, K, (int)ld_rg, stages);
  TORCH_CHECK(err == cudaSuccess, "proj_kernel launch failed: ", cudaGetErrorString(err));
}

// Each CTA owns whole rows, so threads issue all weight loads first and need no cross-CTA reduction.
template <typename WT, int RPC, int TPR, int CPT>
__global__ void __launch_bounds__(256) gemv1_kernel(const WT* __restrict__ w, const __nv_bfloat16* x,
                                                    void* __restrict__ out, int K) {
  constexpr int E = 16 / sizeof(WT), G = 256 / TPR, WPG = TPR / 32;
  const int t = threadIdx.x, grp = t / TPR, tr = t % TPR;
  const int row0 = blockIdx.x * (G * RPC) + grp;
  // Only FP32 rows issue weight loads before the wait, because only they run faster in that order.
  if constexpr (sizeof(WT) == 2) { pdl_launch(); pdl_wait(); }
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  uint4 wv[RPC][CPT];
#pragma unroll
  for (int r = 0; r < RPC; ++r)
#pragma unroll
    for (int j = 0; j < CPT; ++j) {
      const WT* p = w + (size_t)(row0 + G * r) * K + (size_t)(tr + TPR * j) * E;
      asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                   : "=r"(wv[r][j].x), "=r"(wv[r][j].y), "=r"(wv[r][j].z), "=r"(wv[r][j].w) : "l"(p), "l"(pol));
    }
  if constexpr (sizeof(WT) == 4) { pdl_launch(); pdl_wait(); }
  float acc[RPC];
#pragma unroll
  for (int r = 0; r < RPC; ++r) acc[r] = 0.f;
#pragma unroll
  for (int j = 0; j < CPT; ++j) {
    float xf[E];
    const __nv_bfloat16* xp = x + (size_t)(tr + TPR * j) * E;
    if constexpr (E == 8) {
      const uint4 xv = __ldca((const uint4*)xp);
      const __nv_bfloat162* h = (const __nv_bfloat162*)&xv;
#pragma unroll
      for (int e = 0; e < 4; ++e) { const float2 f = __bfloat1622float2(h[e]); xf[2 * e] = f.x; xf[2 * e + 1] = f.y; }
    } else {
      const uint2 xv = __ldca((const uint2*)xp);
      const __nv_bfloat162* h = (const __nv_bfloat162*)&xv;
#pragma unroll
      for (int e = 0; e < 2; ++e) { const float2 f = __bfloat1622float2(h[e]); xf[2 * e] = f.x; xf[2 * e + 1] = f.y; }
    }
#pragma unroll
    for (int r = 0; r < RPC; ++r) {
      if constexpr (E == 8) {
        const __nv_bfloat162* h = (const __nv_bfloat162*)&wv[r][j];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 f = __bfloat1622float2(h[e]);
          acc[r] = fmaf(f.x, xf[2 * e], acc[r]);
          acc[r] = fmaf(f.y, xf[2 * e + 1], acc[r]);
        }
      } else {
        const float* f = (const float*)&wv[r][j];
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[r] = fmaf(f[e], xf[e], acc[r]);
      }
    }
  }
  __shared__ float red[8][RPC];
#pragma unroll
  for (int r = 0; r < RPC; ++r) {
    float v = acc[r];
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    if ((t & 31) == 0) red[t >> 5][r] = v;
  }
  __syncthreads();
  if (t < G * RPC) {
    const int g2 = t / RPC, r = t % RPC;
    float v = 0.f;
#pragma unroll
    for (int k = 0; k < WPG; ++k) v += red[g2 * WPG + k][r];
    const int row = blockIdx.x * (G * RPC) + g2 + G * r;
    if constexpr (E == 4) ((float*)out)[row] = v;
    else ((__nv_bfloat16*)out)[row] = __float2bfloat16_rn(v);
  }
}

template <typename WT, int RPC, int TPR, int CPT>
void launch_gemv(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t N) {
  const int K = x.size(1);
  TORCH_CHECK(x.size(0) == 1 && K == TPR * CPT * (int)(16 / sizeof(WT)) && N % (256 / TPR * RPC) == 0,
              "shape does not fit the GEMV plan");
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(N / (256 / TPR * RPC));
  cfg.blockDim = dim3(256);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr = pdl_attr();
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  const cudaError_t err = cudaLaunchKernelEx(&cfg, gemv1_kernel<WT, RPC, TPR, CPT>, (const WT*)w.data_ptr(),
                                             (const __nv_bfloat16*)x.data_ptr(), out.data_ptr(), K);
  TORCH_CHECK(err == cudaSuccess, "gemv1_kernel launch failed: ", cudaGetErrorString(err));
}

// A cluster splits K over 16*RT rows, and each 16-byte register load is half an mma A fragment.
template <int RT, int NT, int U, int C, int NW>
__global__ void __launch_bounds__(NW * 32) rg_kernel(const uint4* __restrict__ wp, const __nv_bfloat16* x,
                                                     __nv_bfloat16* __restrict__ out, int m, int N, int K) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int rg = blockIdx.x / C, rank = blockIdx.x % C;
  const int KB = K / 32, KW = KB / C / NW, kb0 = (rank * NW + warp) * KW;
  constexpr int FR = RT * NT * 4 * 32;
  __shared__ __align__(16) float red[NW * FR];
  __shared__ __align__(16) float cl[C * FR];
  __shared__ __align__(8) uint64_t rbar;
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  pdl_launch();
  pdl_wait();
  if constexpr (C > 1) {
    // The barrier on rank zero counts completion bytes for all partial sums.
    if (threadIdx.x == 0 && rank == 0) {
      mbar_init(sa(&rbar), 1);
      mbar_expect(sa(&rbar), C * FR * 4);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  float acc[RT][NT][4];
#pragma unroll
  for (int i = 0; i < RT; ++i)
#pragma unroll
    for (int q = 0; q < NT; ++q)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[i][q][c] = 0.f;
  const uint4* wbase = wp + ((size_t)rg * KB + kb0) * RT * 64 + lane;
  for (int b0 = 0; b0 < KW; b0 += U) {
    uint4 a[U][RT][2], bx[U][NT];
#pragma unroll
    for (int u = 0; u < U; ++u)
#pragma unroll
      for (int i = 0; i < RT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const uint4* p = wbase + ((size_t)(b0 + u) * RT + i) * 64 + h * 32;
          asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                       : "=r"(a[u][i][h].x), "=r"(a[u][i][h].y), "=r"(a[u][i][h].z), "=r"(a[u][i][h].w) : "l"(p), "l"(pol));
        }
#pragma unroll
    for (int u = 0; u < U; ++u)
#pragma unroll
      for (int q = 0; q < NT; ++q) {
        const int tok = q * 8 + g;
        bx[u][q] = tok < m ? __ldca((const uint4*)(x + (size_t)tok * K + (size_t)(kb0 + b0 + u) * 32 + t * 8)) : make_uint4(0, 0, 0, 0);
      }
#pragma unroll
    for (int u = 0; u < U; ++u)
#pragma unroll
      for (int i = 0; i < RT; ++i)
#pragma unroll
        for (int q = 0; q < NT; ++q) {
          mma(acc[i][q], a[u][i][0], bx[u][q].x, bx[u][q].y);
          mma(acc[i][q], a[u][i][1], bx[u][q].z, bx[u][q].w);
        }
  }
#pragma unroll
  for (int i = 0; i < RT; ++i)
#pragma unroll
    for (int q = 0; q < NT; ++q)
#pragma unroll
      for (int c = 0; c < 4; ++c) red[warp * FR + ((i * NT + q) * 4 + c) * 32 + lane] = acc[i][q][c];
  __syncthreads();
  if constexpr (C > 1) {
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    for (int i = threadIdx.x; i < FR / 4; i += NW * 32) {
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int w = 0; w < NW; ++w) {
        const float4 r = *(const float4*)(red + w * FR + 4 * i);
        v.x += r.x; v.y += r.y; v.z += r.z; v.w += r.w;
      }
      uint32_t dst = sa(cl + rank * FR + 4 * i), bar = sa(&rbar);
      asm volatile("mapa.shared::cluster.u32 %0, %0, 0;" : "+r"(dst));
      asm volatile("mapa.shared::cluster.u32 %0, %0, 0;" : "+r"(bar));
      st_async4(dst, bar, v);
    }
    if (rank != 0) return;
    mbar_wait(sa(&rbar), 0);
  } else {
    for (int e = threadIdx.x; e < FR; e += NW * 32) {
      float v = 0.f;
#pragma unroll
      for (int w = 0; w < NW; ++w) v += red[w * FR + e];
      cl[e] = v;
    }
    __syncthreads();
  }
  for (int e = threadIdx.x; e < FR; e += NW * 32) {
    float v = 0.f;
#pragma unroll
    for (int r = 0; r < C; ++r) v += cl[r * FR + e];
    const int ln = e & 31, c = (e >> 5) & 3, q = (e >> 7) % NT, i = (e >> 7) / NT;
    const int row = rg * RT * 16 + i * 16 + (ln >> 2) + (c >> 1) * 8, tok = q * 8 + (ln & 3) * 2 + (c & 1);
    if (tok < m) out[(size_t)tok * N + row] = __float2bfloat16_rn(v);
  }
}

template <int RT, int NT, int U, int C, int NW>
void launch_rg(torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t N) {
  const int m = x.size(0), K = x.size(1);
  TORCH_CHECK((K / 32) % (C * NW * U) == 0 && m <= NT * 8 && N % (RT * 16) == 0, "shape does not fit the rg plan");
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(N / (RT * 16) * C);
  cfg.blockDim = dim3(NW * 32);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr;
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = C;
  attr.val.clusterDim.y = 1;
  attr.val.clusterDim.z = 1;
  cudaLaunchAttribute attrs[2] = {pdl_attr(), attr};
  cfg.attrs = attrs;
  cfg.numAttrs = C > 1 ? 2 : 1;
  const cudaError_t err = cudaLaunchKernelEx(&cfg, rg_kernel<RT, NT, U, C, NW>, (const uint4*)wp.data_ptr(),
                                             (const __nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)out.data_ptr(), m, (int)N, K);
  TORCH_CHECK(err == cudaSuccess, "rg_kernel launch failed: ", cudaGetErrorString(err));
}

DEV uint32_t cmg_prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}
// The rotated fields let both compressed kernels share one fragment decoder.
DEV uint4 cmg_dec8(uint32_t lo0, uint32_t lo1, uint32_t nib, uint32_t eb) {
  constexpr uint32_t M = 0x87008700u;
  uint4 o;
  o.x = (nib & M) + cmg_prmt(lo0, 0u, 0x4140) + eb;
  o.y = (__funnelshift_l(nib, nib, 4) & M) + cmg_prmt(lo0, 0u, 0x4342) + eb;
  o.z = (__funnelshift_l(nib, nib, 8) & M) + cmg_prmt(lo1, 0u, 0x4140) + eb;
  o.w = (__funnelshift_l(nib, nib, 12) & M) + cmg_prmt(lo1, 0u, 0x4342) + eb;
  return o;
}

// Each lane decodes 12-bit weight codes into mma A fragments, and warp NW builds the exception corrections.
template <int RT, int NT, int U, int C, int NW>
__global__ void __launch_bounds__(NW * 32 + 32, RT == 1 && NT == 1 ? 5 : 3) crg_kernel(const uint4* __restrict__ lop, const int* __restrict__ eoff, const int* __restrict__ eidx,
                                                      const uint32_t* __restrict__ eval, uint32_t base,
                                                      const __nv_bfloat16* x, __nv_bfloat16* __restrict__ out,
                                                      int m, int N, int K, const uint4* __restrict__ rwp,
                                                      float* __restrict__ rout, int rtiles) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int rank = blockIdx.x % C;
  int rg = blockIdx.x / C;
  const int KB = K / 32, KW = KB / C / NW, kb0 = (rank * NW + warp) * KW;
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  pdl_launch();
  pdl_wait();
  constexpr int FR = RT * NT * 4 * 32;
  __shared__ __align__(16) float red[NW * FR];
  __shared__ __align__(16) float cl[C * FR];
  __shared__ float cf[FR];
  __shared__ float cv[FR];
  __shared__ __align__(8) uint64_t rbar;
  // The completion barrier replaces the cluster release after compressed partial stores.
  if constexpr (C > 1) {
    if (rg >= rtiles) {
      if (threadIdx.x == 0 && rank == 0) {
        mbar_init(sa(&rbar), 1);
        mbar_expect(sa(&rbar), C * FR * 4);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      }
      __syncthreads();
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  if constexpr (RT == 1) {
    // The first rtiles row groups compute router tiles, which hold 8 hi rows and then their 8 lo rows.
    if (rg < rtiles) {
      if (warp < NW) {
        float acc[NT][4];
#pragma unroll
        for (int q = 0; q < NT; ++q)
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[q][c] = 0.f;
        const uint4* wbase = rwp + ((size_t)rg * KB + kb0) * 64 + lane;
        for (int b0 = 0; b0 < KW; b0 += U) {
          uint4 a[U][2], bx[U][NT];
#pragma unroll
          for (int u = 0; u < U; ++u)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const uint4* p = wbase + (size_t)(b0 + u) * 64 + h * 32;
              asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                           : "=r"(a[u][h].x), "=r"(a[u][h].y), "=r"(a[u][h].z), "=r"(a[u][h].w) : "l"(p), "l"(pol));
            }
#pragma unroll
          for (int u = 0; u < U; ++u)
#pragma unroll
            for (int q = 0; q < NT; ++q) {
              const int tok = q * 8 + g;
              bx[u][q] = tok < m ? __ldca((const uint4*)(x + (size_t)tok * K + (size_t)(kb0 + b0 + u) * 32 + t * 8)) : make_uint4(0, 0, 0, 0);
            }
#pragma unroll
          for (int u = 0; u < U; ++u)
#pragma unroll
            for (int q = 0; q < NT; ++q) {
              mma(acc[q], a[u][0], bx[u][q].x, bx[u][q].y);
              mma(acc[q], a[u][1], bx[u][q].z, bx[u][q].w);
            }
        }
#pragma unroll
        for (int q = 0; q < NT; ++q)
#pragma unroll
          for (int c = 0; c < 4; ++c) red[warp * FR + (q * 4 + c) * 32 + lane] = acc[q][c];
      }
      __syncthreads();
      if constexpr (C > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
      for (int e = threadIdx.x; warp < NW && e < FR; e += NW * 32) {
        float v = 0.f;
#pragma unroll
        for (int w8 = 0; w8 < NW; ++w8) v += red[w8 * FR + e];
        if constexpr (C == 1) {
          cl[e] = v;
        } else {
          uint32_t dst = sa(cl + rank * FR + e);
          asm volatile("mapa.shared::cluster.u32 %0, %0, 0;" : "+r"(dst));
          asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(dst), "f"(v) : "memory");
        }
      }
      if constexpr (C > 1) {
        asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
        if (rank != 0) return;
      } else {
        __syncthreads();
      }
      // Slots c, c + 2 hold rows g, g + 8, the hi and lo parts of router row g.
      for (int e = threadIdx.x; warp < NW && e < FR; e += NW * 32) {
        const int ln = e & 31, c = (e >> 5) & 3, q = (e >> 7) % NT;
        if (c >= 2) continue;
        float v = 0.f;
#pragma unroll
        for (int r = 0; r < C; ++r) v += cl[r * FR + e] + cl[r * FR + e + 64];
        const int tok = q * 8 + (ln & 3) * 2 + (c & 1);
        if (tok < m) rout[(size_t)tok * (rtiles * 8) + rg * 8 + (ln >> 2)] = v;
      }
      return;
    }
  }
  rg -= rtiles;
  if (warp == NW) {
    // Rank 0 sums -x*d in cf and x*v in cv while the other warps stream the weights.
    if (rank == 0) {
      for (int e = lane; e < FR; e += 32) cf[e] = cv[e] = 0.f;
      __syncwarp();
      const int e0 = eoff[rg], ne = eoff[rg + 1] - e0;
      for (int b = 0; b < ne; b += 32) {
        // Lane j holds record b + j, and each lane reads x of its own token.
        const int nb = min(32, ne - b);
        const int id = lane < nb ? eidx[e0 + b + lane] : 0;
        const uint32_t vd = lane < nb ? eval[e0 + b + lane] : 0u;
        for (int j0 = 0; j0 < nb; j0 += 4) {
          float xv[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int k = __shfl_sync(0xFFFFFFFFu, id, (j0 + j) & 31) & 0xFFFF;
            xv[j] = lane < m && j0 + j < nb ? __bfloat162float(x[(size_t)lane * K + k]) : 0.f;
          }
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int r = __shfl_sync(0xFFFFFFFFu, id, (j0 + j) & 31) >> 16;
            const uint32_t w = __shfl_sync(0xFFFFFFFFu, vd, (j0 + j) & 31);
            const float v = __uint_as_float(w << 16), d = __uint_as_float(w & 0xffff0000u);
            if (lane < m && j0 + j < nb) {
              const int f = frag_index<NT>(r, lane);
              // Products within a factor of 2^8 of each other have an exact FP32 difference.
              if (fabsf(v) >= fabsf(d) * 0x1p-8f && fabsf(v) <= fabsf(d) * 0x1p8f) {
                cf[f] += xv[j] * v - xv[j] * d;
              } else {
                cf[f] -= xv[j] * d;
                cv[f] += xv[j] * v;
              }
            }
          }
        }
      }
    }
  } else {
    float acc[RT][NT][4];
#pragma unroll
    for (int i = 0; i < RT; ++i)
#pragma unroll
      for (int q = 0; q < NT; ++q)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[i][q][c] = 0.f;
    const size_t blk0 = ((size_t)rg * KB + kb0) * RT;
    for (int b0 = 0; b0 < KW; b0 += U) {
      uint4 lo[U][RT], bx[U][NT];
      uint2 nw[U][RT];
      const size_t blk = blk0 + (size_t)b0 * RT;
      ldcomp<U * RT>(lop + blk * 48 + lane, (const uint2*)(lop + blk * 48 + 32) + lane, pol, &lo[0][0], &nw[0][0]);
#pragma unroll
      for (int u = 0; u < U; ++u)
#pragma unroll
        for (int q = 0; q < NT; ++q) {
          const int tok = q * 8 + g;
          bx[u][q] = tok < m ? __ldca((const uint4*)(x + (size_t)tok * K + (size_t)(kb0 + b0 + u) * 32 + t * 8)) : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
      for (int u = 0; u < U; ++u)
#pragma unroll
        for (int i = 0; i < RT; ++i) {
          const uint4 a0 = cmg_dec8(lo[u][i].x, lo[u][i].y, nw[u][i].x, base);
          const uint4 a1 = cmg_dec8(lo[u][i].z, lo[u][i].w, nw[u][i].y, base);
#pragma unroll
          for (int q = 0; q < NT; ++q) {
            mma(acc[i][q], a0, bx[u][q].x, bx[u][q].y);
            mma(acc[i][q], a1, bx[u][q].z, bx[u][q].w);
          }
        }
    }
#pragma unroll
    for (int i = 0; i < RT; ++i)
#pragma unroll
      for (int q = 0; q < NT; ++q)
#pragma unroll
        for (int c = 0; c < 4; ++c) red[warp * FR + ((i * NT + q) * 4 + c) * 32 + lane] = acc[i][q][c];
  }
  __syncthreads();
  if constexpr (C > 1) {
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    for (int i = threadIdx.x; warp < NW && i < FR / 4; i += NW * 32) {
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int w = 0; w < NW; ++w) {
        const float4 r = *(const float4*)(red + w * FR + 4 * i);
        v.x += r.x; v.y += r.y; v.z += r.z; v.w += r.w;
      }
      uint32_t dst = sa(cl + rank * FR + 4 * i), bar = sa(&rbar);
      asm volatile("mapa.shared::cluster.u32 %0, %0, 0;" : "+r"(dst));
      asm volatile("mapa.shared::cluster.u32 %0, %0, 0;" : "+r"(bar));
      st_async4(dst, bar, v);
    }
    if (rank != 0) return;
    mbar_wait(sa(&rbar), 0);
  } else {
    for (int e = threadIdx.x; warp < NW && e < FR; e += NW * 32) {
      float v = 0.f;
#pragma unroll
      for (int w = 0; w < NW; ++w) v += red[w * FR + e];
      cl[e] = v;
    }
    __syncthreads();
  }
  for (int e = threadIdx.x; warp < NW && e < FR; e += NW * 32) {
    float v = 0.f;
#pragma unroll
    for (int r = 0; r < C; ++r) v += cl[r * FR + e];
    // The correction order preserves small weight contributions.
    v += cf[e];
    v += cv[e];
    const int ln = e & 31, c = (e >> 5) & 3, q = (e >> 7) % NT, i = (e >> 7) / NT;
    const int row = rg * RT * 16 + i * 16 + (ln >> 2) + (c >> 1) * 8, tok = q * 8 + (ln & 3) * 2 + (c & 1);
    if (tok < m) out[(size_t)tok * N + row] = __float2bfloat16_rn(v);
  }
}

template <int RT, int NT, int U, int C, int NW>
void launch_crg(torch::Tensor blocks, torch::Tensor eoff, torch::Tensor eidx, torch::Tensor eval, int64_t base, torch::Tensor x,
                torch::Tensor out, int64_t N, const uint4* rwp = nullptr, float* rout = nullptr, int rtiles = 0,
                int64_t carve = 0) {
  const int m = x.size(0), K = x.size(1);
  TORCH_CHECK((K / 32) % (C * NW * U) == 0 && m <= NT * 8 && N % (RT * 16) == 0, "shape does not fit the crg plan");
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((N / (RT * 16) + rtiles) * C);
  cfg.blockDim = dim3(NW * 32 + 32);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr;
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = C;
  attr.val.clusterDim.y = 1;
  attr.val.clusterDim.z = 1;
  cudaLaunchAttribute attrs[3] = {pdl_attr(), attr, attr};
  cfg.attrs = attrs;
  cfg.numAttrs = C > 1 ? 2 : 1;
  // One-token sliding attention enters beside these blocks only when both kernels execute the 228 KB configuration.
  if (carve) {
    attrs[cfg.numAttrs].id = cudaLaunchAttributePreferredSharedMemoryCarveout;
    attrs[cfg.numAttrs].val.sharedMemCarveout = 100;
    cfg.numAttrs += 1;
  }
  const cudaError_t err = cudaLaunchKernelEx(&cfg, crg_kernel<RT, NT, U, C, NW>, (const uint4*)blocks.data_ptr(),
                                             eoff.data_ptr<int>(), eidx.data_ptr<int>(),
                                             (const uint32_t*)eval.data_ptr(), (uint32_t)base,
                                             (const __nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)out.data_ptr(), m, (int)N, K,
                                             rwp, rout, rtiles);
  TORCH_CHECK(err == cudaSuccess, "crg_kernel launch failed: ", cudaGetErrorString(err));
}

typedef CUresult (*EncodeTiled)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                                const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

static EncodeTiled encode_fn() {
  static EncodeTiled fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    TORCH_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q) == cudaSuccess && fn,
                "cuTensorMapEncodeTiled is unavailable");
  }
  return fn;
}

template <int WGR, int N, int KB, int XREP, int C, bool F32OUT, int RR>
void launch_wg(torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t Nout, int64_t ld_rg, int64_t budget, int64_t xdepth,
               const __nv_bfloat16* rwp, float* rout) {
  // Each weight stage also holds router rows, and router partial sums need C * 4 * RR * N floats.
  constexpr int RG = 64 * WGR, KCX = 64 * KB, SB = RG * KCX * XREP * 2 + (N >= 64 ? RR * 2 * KCX * 2 : RR * 2 * (KCX + 8) * 2);
  constexpr int XB = KB * N * 128;
  constexpr int RECV = C * N * (RG / C + 4) * 4;
  constexpr bool ASYNC_RED = C > 1 && RR == 0 && !F32OUT && N == 32;
  const int m = x.size(0), K = x.size(1);
  const int ns = K / KCX / C;
  TORCH_CHECK(ns * KCX * C == K && Nout % RG == 0, "shape does not fit the tile plan");
  // The 2-CTA wgmma pooler keeps its pushed row and router partials outside the rings.
  constexpr bool PUSH = N >= 64 && RR > 0 && C == 2 && !F32OUT && WGR == 1;
  const int fixed = 2048 + (PUSH ? (RG / C * N + WGR * 128 * N / 32) * 4 : C * 4 * RR * N * 4);
  // The x ring holds at most xdepth stages, and the weight ring takes the remaining budget.
  const int xstages = std::max(1, std::min<int>({(int)xdepth, ns, (int)((budget - fixed) / (SB + XB))}));
  const int stages = std::max(xstages, std::min<int>({16, ns, (int)((budget - fixed - xstages * XB) / SB)}));
  // The consumer frees a stage after it issues the next one, so it needs two stages.
  TORCH_CHECK(xstages >= 2 || ns == 1, "shared memory budget too small for two pipeline stages");
  const int stream = stages * SB + xstages * XB;
  const int smem = fixed + (ASYNC_RED ? stream + RECV : std::max(stream, RECV));
  TORCH_CHECK(smem <= 227 * 1024, "reduction buffer does not fit in shared memory");
  CUtensorMap map;
  const cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
  const cuuint64_t strides[1] = {(cuuint64_t)K * 2};
  const cuuint32_t box[2] = {64, (cuuint32_t)N};
  const cuuint32_t estr[2] = {1, 1};
  TORCH_CHECK(encode_fn()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
                          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS, "tensor map encoding failed");
  auto kern = wg_kernel<WGR, N, KB, XREP, C, F32OUT, RR>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  // The extra shared memory lets boundary blocks run before this output projection ends.
  if (Nout == 8192 && K == 1024 && m > 8 && m <= 32)
    cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
  if (C > 8) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((Nout / RG) * C, (m + N - 1) / N);
  cfg.blockDim = dim3(WGR * 128 + (RR > 0 && N < 64 ? 128 : 0) + 32 + ((RR == 0 && C == 1 && N <= 32) ? 32 : 0));
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr;
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = C;
  attr.val.clusterDim.y = 1;
  attr.val.clusterDim.z = 1;
  cudaLaunchAttribute attrs[2] = {pdl_attr(), attr};
  cfg.attrs = attrs;
  cfg.numAttrs = C > 1 ? 2 : 1;
  const cudaError_t err = cudaLaunchKernelEx(&cfg, kern, map, (const __nv_bfloat16*)wp.data_ptr(), out.data_ptr(), m,
                                             (int)Nout, K, (int)ld_rg, stages, xstages, rwp, rout);
  TORCH_CHECK(err == cudaSuccess, "wg_kernel launch failed: ", cudaGetErrorString(err));
}

DEV uint32_t ocm_pick(uint4 v, int k) { return k == 0 ? v.x : k == 1 ? v.y : k == 2 ? v.z : v.w; }
// Lanes hold the first 32 records of a warp table, and later records come from memory.
DEV uint32_t rec_at(uint32_t mine, const uint32_t* __restrict__ tab, int e, int ecap) {
  uint32_t r = __shfl_sync(0xFFFFFFFFu, mine, e & 31);
  if (e >= 32) r = e < ecap ? __ldg(tab + e) : 0xFFFFFu;
  return r;
}

// The cmg kernel streams 12-bit weights through a private cp.async ring per warp and decodes them into mma A fragments.
DEV void cmg_cp16(uint32_t dst, const void* src) {
  // The weights stream once per call, so evict_first keeps the dirty lines of earlier kernels in L2.
  uint64_t pol;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "l"(pol) : "memory");
}
// The patch restores exponent bits before matrix arithmetic.
DEV void cmg_xor_patch(uint4 (&a)[4], int word, uint32_t mask) {
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    if (word == 4 * k) a[k].x ^= mask;
    if (word == 4 * k + 1) a[k].y ^= mask;
    if (word == 4 * k + 2) a[k].z ^= mask;
    if (word == 4 * k + 3) a[k].w ^= mask;
  }
}
// The record is warp-uniform, so a switch patches one word instead of a predicated pass over all sixteen.
DEV void cmg_xor_one(uint4 (&a)[4], int word, uint32_t mask) {
  switch (word) {
    case 0: a[0].x ^= mask; break;
    case 1: a[0].y ^= mask; break;
    case 2: a[0].z ^= mask; break;
    case 3: a[0].w ^= mask; break;
    case 4: a[1].x ^= mask; break;
    case 5: a[1].y ^= mask; break;
    case 6: a[1].z ^= mask; break;
    case 7: a[1].w ^= mask; break;
    case 8: a[2].x ^= mask; break;
    case 9: a[2].y ^= mask; break;
    case 10: a[2].z ^= mask; break;
    case 11: a[2].w ^= mask; break;
    case 12: a[3].x ^= mask; break;
    case 13: a[3].y ^= mask; break;
    case 14: a[3].z ^= mask; break;
    case 15: a[3].w ^= mask; break;
  }
}
// Partner lanes across bit O trade halves of their first N values and keep N / 2 sums.
template <int O, int N>
DEV void cmg_halve(float (&v)[8], int lane) {
  const bool up = lane & O;
#pragma unroll
  for (int j = 0; j < N / 2; ++j) {
    const float give = up ? v[j] : v[j + N / 2], keep = up ? v[j + N / 2] : v[j];
    v[j] = keep + __shfl_xor_sync(0xFFFFFFFFu, give, O);
  }
}
// One CTA computes 16 weight rows for up to 8*T tokens, and warp w handles 64-column chunks [w*C/WK, (w+1)*C/WK).
template <int T, int WK, int NS, int MINB, bool DIVISIBLE, int RW>
// One-token bounds cap registers at 64, or 56 for 16 warps, so a router CTA fits beside two pooler CTAs.
__global__ void __launch_bounds__(T == 1 ? (WK > 14 ? 576 : 512) : (WK + RW) * 32, MINB)
cmg_kernel(const uint4* __restrict__ wq, const uint32_t* __restrict__ wrec, int ecap,
           const __nv_bfloat16* x, __nv_bfloat16* __restrict__ out, int m, int n, int K, uint32_t eb,
           const float* __restrict__ rw, const float* h, float* __restrict__ rout) {
  constexpr int SLOT = 1536;
  extern __shared__ __align__(16) uint8_t cmg_smem[];
  float* red = (float*)(cmg_smem + WK * NS * SLOT);
  const int rg = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  // RW extra warps write FP32 router logits for 16 rows over one 512-column part of K.
  if constexpr (RW > 0) {
    if (warp >= WK) {
      // CTA rg takes router rows from 16 * (rg / P) and columns from 512 * (rg % P).
      const int P = K / 512, E = gridDim.x / P * 16, row0 = rg / P * 16, col0 = rg % P * 512, t = threadIdx.x - WK * 32;
      float* sw = red + (WK - 1) * T * 128;
      float* sh = sw + 16 * 512;
      const uint32_t bw = sa(sh + 8 * 512), bh = bw + 8;
      if (t == 0) {
        mbar_init(bw, 1);
        mbar_init(bh, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        uint64_t pol;
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
        mbar_expect(bw, 16 * 2048);
        // The copy of the prepare() weights starts before the wait.
        for (int r = 0; r < 16; ++r) bulk_g2s(sa(sw + r * 512), rw + (size_t)(row0 + r) * K + col0, 2048, bw, pol);
      }
      // Zero rows past the token count let the product loop run without a token test.
      for (int e = m * 512 + t; e < 8 * 512; e += RW * 32) sh[e] = 0.f;
      pdl_wait();
      if (t == 0) {
        mbar_expect(bh, m * 2048);
        for (int i = 0; i < m; ++i)
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 2048, [%2];"
                       :: "r"(sa(sh + i * 512)), "l"(h + (size_t)i * K + col0), "r"(bh) : "memory");
      }
      asm volatile("bar.sync 2, %0;" :: "r"(RW * 32) : "memory");
      mbar_wait(bw, 0);
      mbar_wait(bh, 0);
      const float4* sw4 = reinterpret_cast<const float4*>(sw);
      const float4* sh4 = reinterpret_cast<const float4*>(sh);
#pragma unroll 1
      for (int r = (warp - WK) * (16 / RW); r < (warp - WK + 1) * (16 / RW); ++r) {
        float v[8] = {};
        // One column step at a time keeps the router warps inside the 64-register bound.
#pragma unroll 1
        for (int j = 0; j < 4; ++j) {
          const float4 w4 = sw4[r * 128 + lane + 32 * j];
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const float4 x4 = sh4[i * 128 + lane + 32 * j];
            v[i] = fmaf(w4.x, x4.x, v[i]);
            v[i] = fmaf(w4.y, x4.y, v[i]);
            v[i] = fmaf(w4.z, x4.z, v[i]);
            v[i] = fmaf(w4.w, x4.w, v[i]);
          }
        }
        cmg_halve<16, 8>(v, lane);
        cmg_halve<8, 4>(v, lane);
        cmg_halve<4, 2>(v, lane);
        v[0] += __shfl_xor_sync(0xFFFFFFFFu, v[0], 2);
        v[0] += __shfl_xor_sync(0xFFFFFFFFu, v[0], 1);
        // Lane 4i now holds the sum of token i over this CTA's columns.
        if ((lane & 3) == 0 && lane / 4 < m) rout[((size_t)(rg % P) * m + lane / 4) * E + row0 + r] = v[0];
      }
      return;
    }
  }
  const int C = K / 64, c0 = DIVISIBLE ? warp * (C / WK) : warp * C / WK;
  // The divisible path gives every warp the same chunk count.
  const int nc = DIVISIBLE ? C / WK : (warp + 1) * C / WK - c0;
  const uint4* src = wq + ((size_t)rg * C + c0) * 96 + lane;
  const uint32_t ring = sa(cmg_smem + warp * NS * SLOT) + lane * 16;
  int issued = 0;
  auto issue = [&]() {
    if (issued < nc) {
      const uint32_t d = ring + (issued % NS) * SLOT;
      const uint4* sp = src + (size_t)issued * 96;
      cmg_cp16(d, sp);
      cmg_cp16(d + 512, sp + 32);
      cmg_cp16(d + 1024, sp + 64);
    }
    ++issued;
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
#pragma unroll
  for (int i = 0; i < NS - 1; ++i) issue();
  // The exception table of this warp sits at a fixed address, so its load overlaps the first ring stage.
  const uint32_t* tab = wrec + (size_t)(rg * WK + warp) * ecap;
  const uint32_t mine = lane < ecap ? __ldg(tab + lane) : 0xFFFFFu;
  int ne = 0, nk = 0;
  pdl_wait();
  const int g = lane >> 2, q = lane & 3;
  const __nv_bfloat16* xrow[T];
#pragma unroll
  for (int i = 0; i < T; ++i) xrow[i] = x + (size_t)min(i * 8 + g, m - 1) * K + c0 * 64 + q * 16;
  float acc[T][4];
#pragma unroll
  for (int i = 0; i < T; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;
  // Activations for chunk c + 1 load while chunk c computes, so their L2 latency stays off the critical path.
  uint4 xn[T][2];
#pragma unroll
  for (int i = 0; i < T; ++i) {
    xn[i][0] = __ldca((const uint4*)xrow[i]);
    xn[i][1] = __ldca((const uint4*)xrow[i] + 1);
  }
  const uint8_t* ringp = cmg_smem + warp * NS * SLOT + lane * 16;
  for (int c = 0; c < nc; ++c) {
    asm volatile("cp.async.wait_group %0;" :: "n"(NS - 2) : "memory");
    issue();
    const uint8_t* st = ringp + (c % NS) * SLOT;
    const uint4 l01 = *(const uint4*)st, l23 = *(const uint4*)(st + 512), nb = *(const uint4*)(st + 1024);
    uint4 a[4] = {cmg_dec8(l01.x, l01.y, nb.x, eb), cmg_dec8(l01.z, l01.w, nb.y, eb), cmg_dec8(l23.x, l23.y, nb.z, eb),
                  cmg_dec8(l23.z, l23.w, nb.w, eb)};
    if (c == 0) nk = (rec_at(mine, tab, 0, ecap) & 0xFFFF) >> 6;
    for (; nk == c0 + c; nk = (rec_at(mine, tab, ++ne, ecap) & 0xFFFF) >> 6) {
      const uint32_t r = rec_at(mine, tab, ne, ecap);
      const int row = (r >> 16) & 15, col = r & 63;
      const int word = ((col >> 3) & 1) * 8 + ((col >> 2) & 1) * 4 + ((col >> 1) & 1) * 2 + (row >> 3);
      const uint32_t mask = lane == (row & 7) * 4 + (col >> 4) ? ((r >> 20) & 127u) << (8 + 16 * (col & 1)) : 0u;
      if constexpr (T == 2) cmg_xor_one(a, word, mask);
      else cmg_xor_patch(a, word, mask);
    }
    uint4 xv[T][2];
#pragma unroll
    for (int i = 0; i < T; ++i) {
      xv[i][0] = xn[i][0];
      xv[i][1] = xn[i][1];
      if (c + 1 < nc) {
        xn[i][0] = __ldca((const uint4*)(xrow[i] + (c + 1) * 64));
        xn[i][1] = __ldca((const uint4*)(xrow[i] + (c + 1) * 64) + 1);
      }
    }
#pragma unroll
    for (int i = 0; i < T; ++i) {
      const uint32_t* xw = (const uint32_t*)xv[i];
      // Lane q holds columns 16q..16q+15 of the chunk for both operands, so step k pairs A words with x words.
#pragma unroll
      for (int k = 0; k < 4; ++k) mma(acc[i], a[k], xw[4 * (k >> 1) + (k & 1) * 2], xw[4 * (k >> 1) + (k & 1) * 2 + 1]);
    }
  }
  pdl_launch();
  if (warp > 0) {
#pragma unroll
    for (int i = 0; i < T; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j) red[(((warp - 1) * T + i) * 4 + j) * 32 + lane] = acc[i][j];
  }
  // Router warps never join this barrier, so it counts only the pooler warps.
  if constexpr (RW > 0) bar_cons(WK * 32);
  else __syncthreads();
  if (warp > 0) return;
#pragma unroll
  for (int w = 1; w < WK; ++w)
#pragma unroll
    for (int i = 0; i < T; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[i][j] += red[(((w - 1) * T + i) * 4 + j) * 32 + lane];
  // Fragment slot j holds row g + 8*(j >> 1) and token 8i + 2q + (j & 1).
#pragma unroll
  for (int i = 0; i < T; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int row = g + 8 * (j >> 1), tok = i * 8 + 2 * q + (j & 1);
      if (tok < m) out[(size_t)tok * n + rg * 16 + row] = __float2bfloat16_rn(acc[i][j]);
    }
}

template <int T, int WK, int NS, int MINB, int RW>
void launch_cmg(torch::Tensor wq, torch::Tensor wrec, int64_t ecap, torch::Tensor x, torch::Tensor out, int64_t eb,
                const float* rw, const float* h, float* rout, int64_t router_rows) {
  const int m = x.size(0), K = x.size(1), n = out.size(1);
  TORCH_CHECK(m <= 8 * T && K % 64 == 0 && n % 16 == 0 && wrec.numel() == (int64_t)n / 16 * WK * ecap, "cmg shape");
  TORCH_CHECK(RW == 0 || (T == 1 && 16 % RW == 0 && K % 512 == 0 && router_rows / 16 * (K / 512) == n / 16), "fused cmg router shape");
  const int smem = WK * NS * 1536 + (WK - 1) * T * 128 * 4 + (RW > 0 ? 24 * 2048 + 16 : 0);
  // The general chunk kernel avoids local memory for two token groups.
  auto kern = T == 1 && K % (64 * WK) == 0 ? cmg_kernel<T, WK, NS, MINB, true, RW>
                                           : cmg_kernel<T, WK, NS, MINB, false, RW>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  // At one token the staged router CTAs share these SMs, so both kernels ask for the largest carveout.
  if (T == 1) cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(n / 16);
  cfg.blockDim = dim3((WK + RW) * 32);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attrs[1] = {pdl_attr()};
  cfg.attrs = attrs;
  cfg.numAttrs = 1;
  const cudaError_t err = cudaLaunchKernelEx(&cfg, kern, (const uint4*)wq.data_ptr(), (const uint32_t*)wrec.data_ptr(), (int)ecap,
                                             (const __nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)out.data_ptr(), m, n, K, (uint32_t)eb,
                                             rw, h, rout);
  TORCH_CHECK(err == cudaSuccess, "cmg_kernel launch failed: ", cudaGetErrorString(err));
}

// Exact BF16 bits replace compressed placeholders before matrix multiplication.
DEV void xr_patch(uint4 (&a)[4], int w, int half, uint32_t bits) {
  const uint32_t keep = half ? 0x0000FFFFu : 0xFFFF0000u, v = half ? bits << 16 : bits;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    if (w == 4 * k) a[k].x = (a[k].x & keep) | v;
    if (w == 4 * k + 1) a[k].y = (a[k].y & keep) | v;
    if (w == 4 * k + 2) a[k].z = (a[k].z & keep) | v;
    if (w == 4 * k + 3) a[k].w = (a[k].w & keep) | v;
  }
}

// One weight copy and one activation copy fill each stage.
template <int T, int NW, int C, int KW, int RR, int RW = (T == 4 ? 2 : KW)>
__global__ void __launch_bounds__(NW * KW * 32 + 32 + (RR > 0 ? RW * 32 : 0), 1)
xr_kernel(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ wq, const int2* __restrict__ exc,
          int sc, __nv_bfloat16* __restrict__ out, int m, int n, int K, uint32_t eb, int depth,
          const uint8_t* __restrict__ rwp, float* __restrict__ rout) {
  // A fused stage adds RR router hi rows and RR lo rows of 64 BF16 columns after the x chunk.
  constexpr int R = 16 * NW, RS = R / C, RSP = RS + 4, WB = NW * 1536, RB = RR * 256, SB = WB + T * 1024 + RB, TP = 8 * T;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint64_t* full = (uint64_t*)smem;
  uint64_t* empty = full + 64;
  uint8_t* ring = smem + 1024;
  float* recv = (float*)(ring + depth * SB);
  float* rred = recv + C * KW * TP * RSP;
  const int rg = blockIdx.x / C, rank = blockIdx.x % C;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3;
  const int nc = K / 64 / C, ks0 = rank * nc;
  if (threadIdx.x == 0) {
    // Fused stages need one router arrival on each empty mbarrier even when fewer router warps share the stages.
    for (int s = 0; s < depth; ++s) { mbar_init(sa(&full[s]), 1); mbar_init(sa(&empty[s]), NW + (RR > 0 ? 1 : 0)); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  pdl_launch();
  if constexpr (C > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

  if (warp == NW * KW) {
    if (lane == 0) {
      // Every row group rereads the activation chunks within this call, so they stay resident while weights stream once.
      uint64_t pol, xpol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(xpol));
      // Stage j of all CTAs is contiguous, so concurrent CTA reads spread over all memory channels.
      const uint8_t* src = wq + (size_t)(rg * C + rank) * WB;
      const size_t jstep = (size_t)gridDim.x * WB;
      const uint8_t* rsrc = rwp + (size_t)(rg * C + rank) * RB;
      const size_t rstep = (size_t)gridDim.x * RB;
      const int pre = min(depth, nc), early = min(pre, 6);
      // Only 6 stages copy weights before the wait, so a late x chunk waits behind few weight copies.
      for (int j = 0; j < early; ++j) {
        mbar_expect(sa(&full[j]), SB);
        bulk_g2s(sa(ring + j * SB), src + j * jstep, WB, sa(&full[j]), pol);
        if constexpr (RR > 0) bulk_g2s(sa(ring + j * SB + WB + T * 1024), rsrc + j * rstep, RB, sa(&full[j]), pol);
      }
      pdl_wait();
      for (int j = 0; j < early; ++j) tma_x(sa(ring + j * SB + WB), &xmap, (ks0 + j) * 64, 0, sa(&full[j]), xpol);
      for (int j = early; j < pre; ++j) {
        mbar_expect(sa(&full[j]), SB);
        tma_x(sa(ring + j * SB + WB), &xmap, (ks0 + j) * 64, 0, sa(&full[j]), xpol);
        bulk_g2s(sa(ring + j * SB), src + j * jstep, WB, sa(&full[j]), pol);
        if constexpr (RR > 0) bulk_g2s(sa(ring + j * SB + WB + T * 1024), rsrc + j * rstep, RB, sa(&full[j]), pol);
      }
      for (int j = pre, s = 0, ph = 0; j < nc; ++j) {
        mbar_wait(sa(&empty[s]), ph);
        mbar_expect(sa(&full[s]), SB);
        tma_x(sa(ring + s * SB + WB), &xmap, (ks0 + j) * 64, 0, sa(&full[s]), xpol);
        bulk_g2s(sa(ring + s * SB), src + j * jstep, WB, sa(&full[s]), pol);
        if constexpr (RR > 0) bulk_g2s(sa(ring + s * SB + WB + T * 1024), rsrc + j * rstep, RB, sa(&full[s]), pol);
        if (++s == depth) { s = 0; ph ^= 1; }
      }
    }
    if (lane != 0) pdl_wait();
    return;
  }

  if constexpr (RR > 0) {
    if (warp > NW * KW) {
      // Router warp kw reads the stages of K phase kw and runs all four router k16 steps.
      const int kw = warp - NW * KW - 1;
      pdl_wait();
      float racc[T][4];
#pragma unroll
      for (int i = 0; i < T; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) racc[i][j] = 0.f;
      const uint32_t xofs = sa(ring) + WB + g * 128, rofs = sa(ring) + WB + T * 1024 + g * 128 + q * 32;
      const uint32_t o0 = ((2 * q) ^ g) << 4, o1 = ((2 * q + 1) ^ g) << 4;
      for (int c = kw, s = kw, ph = 0; c < nc; c += RW) {
        mbar_wait(sa(&full[s]), ph);
        const uint32_t st = s * SB;
        const uint4 r0 = lds128(rofs + st), r1 = lds128(rofs + st + 16);
        const uint32_t rw[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
#pragma unroll
        for (int i = 0; i < T; ++i) {
          const uint4 x0 = lds128(xofs + st + i * 1024 + o0), x1 = lds128(xofs + st + i * 1024 + o1);
          const uint32_t xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
          // Rows 8 to 15 of the router A tile are zero, so their outputs stay unused.
#pragma unroll
          for (int k = 0; k < 4; ++k) mma(racc[i], make_uint4(rw[2 * k], 0u, rw[2 * k + 1], 0u), xw[2 * k], xw[2 * k + 1]);
        }
        // This fence orders the warp's generic reads before the next bulk copy overwrites the stage.
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane == 0) mbar_arrive(sa(&empty[s]));
        s += RW;
        if (s >= depth) { s -= depth; ph ^= 1; }
      }
      if constexpr (C > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
      uint32_t rbase = sa(rred + ((rank * RW + kw) * RR + g % RR) * TP);
      if constexpr (C > 1) asm volatile("mapa.shared::cluster.u32 %0, %0, %1;" : "+r"(rbase) : "r"(0));
#pragma unroll
      for (int i = 0; i < T; ++i)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          // The lane sixteen above holds the lo row, so one shuffle adds both router parts.
          const float v = racc[i][e] + __shfl_down_sync(0xFFFFFFFFu, racc[i][e], 16);
          const int tok = i * 8 + 2 * q + e;
          if (g < RR && tok < m) {
            if constexpr (C > 1) asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(rbase + tok * 4), "f"(v) : "memory");
            else asm volatile("st.shared.f32 [%0], %1;" :: "r"(rbase + tok * 4), "f"(v) : "memory");
          }
        }
      if constexpr (C > 1) {
        asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
      } else {
        bar_cons(NW * KW * 32 + RW * 32);
      }
      return;
    }
  }

  // Warp kw consumes stages whose index modulo KW equals kw.
  const int tile = warp % NW, kw = warp / NW;
  // Each warp reads exception records in chunk order.
  const int2* erec = exc + (size_t)(((rg * NW + tile) * C + rank) * KW + kw) * sc;
  int2 rec = __ldg(erec + lane);
  int ep = 0, nxt = __shfl_sync(0xFFFFFFFFu, rec.x, 0) >> 16;
  pdl_wait();
  float acc[T][4];
#pragma unroll
  for (int i = 0; i < T; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;
  // Lane (g, q) reads token g at columns 16q through 16q+15 with the 128-byte address pattern.
  const uint32_t wofs = sa(ring) + tile * 1536 + lane * 16, xofs = sa(ring) + WB + g * 128;
  const uint32_t o0 = ((2 * q) ^ g) << 4, o1 = ((2 * q + 1) ^ g) << 4;
  for (int c = kw, s = kw, ph = 0; c < nc; c += KW) {
    mbar_wait(sa(&full[s]), ph);
    const uint32_t st = s * SB;
    const uint4 l01 = lds128(wofs + st), l23 = lds128(wofs + st + 512), nb = lds128(wofs + st + 1024);
    uint4 xv[T][2];
#pragma unroll
    for (int i = 0; i < T; ++i) {
      xv[i][0] = lds128(xofs + st + i * 1024 + o0);
      xv[i][1] = lds128(xofs + st + i * 1024 + o1);
    }
    uint4 a[4] = {cmg_dec8(l01.x, l01.y, nb.x, eb), cmg_dec8(l01.z, l01.w, nb.y, eb), cmg_dec8(l23.x, l23.y, nb.z, eb),
                  cmg_dec8(l23.z, l23.w, nb.w, eb)};
    // Exact fragment patches remove the need for output corrections.
    while (nxt == c) {
      const int rx = __shfl_sync(0xFFFFFFFFu, rec.x, ep & 31), ry = __shfl_sync(0xFFFFFFFFu, rec.y, ep & 31);
      if (((rx >> 8) & 31) == lane) xr_patch(a, (rx >> 1) & 15, rx & 1, (uint32_t)ry & 0xFFFFu);
      if ((++ep & 31) == 0 && ep < sc) rec = __ldg(erec + ep + lane);
      nxt = ep < sc ? __shfl_sync(0xFFFFFFFFu, rec.x, ep & 31) >> 16 : 1 << 30;
    }
#pragma unroll
    for (int i = 0; i < T; ++i) {
      const uint32_t* xw = (const uint32_t*)xv[i];
#pragma unroll
      for (int k = 0; k < 4; ++k) mma(acc[i], a[k], xw[4 * (k >> 1) + (k & 1) * 2], xw[4 * (k >> 1) + (k & 1) * 2 + 1]);
    }
    // This fence orders the warp's generic reads before the next bulk copy overwrites the stage.
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncwarp();
    if (lane == 0) mbar_arrive(sa(&empty[s]));
    s += KW;
    if (s >= depth) { s -= depth; ph ^= 1; }
  }

  if constexpr (C > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  {
    uint32_t base = sa(recv + (rank * KW + kw) * (TP * RSP) + (tile * 16) % RS + g);
    if constexpr (C > 1) asm volatile("mapa.shared::cluster.u32 %0, %0, %1;" : "+r"(base) : "r"((tile * 16) / RS));
#pragma unroll
    for (int i = 0; i < T; ++i)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int tok = i * 8 + 2 * q + e;
        if (tok < m) {
          const uint32_t a0 = base + tok * RSP * 4;
          if constexpr (C > 1) {
            asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(a0), "f"(acc[i][e]) : "memory");
            asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(a0 + 32), "f"(acc[i][2 + e]) : "memory");
          } else {
            asm volatile("st.shared.f32 [%0], %1;" :: "r"(a0), "f"(acc[i][e]) : "memory");
            asm volatile("st.shared.f32 [%0], %1;" :: "r"(a0 + 32), "f"(acc[i][2 + e]) : "memory");
          }
        }
      }
  }
  if constexpr (C > 1) {
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  } else {
    bar_cons(NW * KW * 32 + (RR > 0 ? RW * 32 : 0));
  }
  for (int idx = threadIdx.x; idx < m * (RS / 4); idx += NW * KW * 32) {
    const int tok = idx / (RS / 4), row = (idx % (RS / 4)) * 4;
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int r = 0; r < C * KW; ++r) {
      const float4 b = *(const float4*)(recv + r * (TP * RSP) + tok * RSP + row);
      a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
    }
    store4<false>(out, (size_t)tok * n + rg * R + rank * RS + row, a);
  }
  if constexpr (RR > 0) {
    if (rank == 0) {
      for (int idx = threadIdx.x; idx < RR * m; idx += NW * KW * 32) {
        const int row = idx / m, tok = idx % m;
        float v = 0.f;
        for (int r = 0; r < C * RW; ++r) v += rred[(r * RR + row) * TP + tok];
        rout[(size_t)tok * (n / R * RR) + rg * RR + row] = v;
      }
    }
  }
}

template <int T, int NW, int C, int KW, int RR, int RW = (T == 4 ? 2 : KW)>
void launch_xr(torch::Tensor wq, torch::Tensor exc, torch::Tensor x, torch::Tensor out, int64_t eb, int64_t budget,
               const uint8_t* rwp, float* rout) {
  constexpr int R = 16 * NW, RS = R / C, TP = 8 * T, SB = NW * 1536 + T * 1024 + RR * 256;
  const int m = x.size(0), K = x.size(1), n = out.size(1), nc = K / 64 / C;
  TORCH_CHECK(m <= TP && K % (64 * C) == 0 && n % R == 0 && RS % 16 == 0, "shape does not fit the xr plan");
  // Stage counts use multiples of KW so each warp observes the correct barrier phase.
  const int recv = C * KW * TP * (RS + 4) * 4 + C * RW * RR * TP * 4;
  const int depth = std::min({nc, 64, (int)(budget - 2048 - recv) / SB}) / KW * KW;
  TORCH_CHECK(depth >= 2 * KW, "shared memory budget too small for two xr stages per warp");
  const int smem = 2048 + depth * SB + recv;
  CUtensorMap map;
  const cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
  const cuuint64_t strides[1] = {(cuuint64_t)K * 2};
  const cuuint32_t box[2] = {64, (cuuint32_t)TP};
  const cuuint32_t estr[2] = {1, 1};
  TORCH_CHECK(encode_fn()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
                          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS, "tensor map encoding failed");
  auto kern = xr_kernel<T, NW, C, KW, RR, RW>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(n / R * C);
  cfg.blockDim = dim3(NW * KW * 32 + 32 + (RR > 0 ? RW * 32 : 0));
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr;
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = C;
  attr.val.clusterDim.y = 1;
  attr.val.clusterDim.z = 1;
  cudaLaunchAttribute attrs[2] = {pdl_attr(), attr};
  cfg.attrs = attrs;
  cfg.numAttrs = C > 1 ? 2 : 1;
  const int sc = (int)(exc.size(0) * (K / 64) * 1536 / (wq.numel() * C * KW));
  const cudaError_t err = cudaLaunchKernelEx(&cfg, kern, map, (const uint8_t*)wq.data_ptr(), (const int2*)exc.data_ptr(), sc,
                                             (__nv_bfloat16*)out.data_ptr(), m, n, K, (uint32_t)eb, depth, rwp, rout);
  TORCH_CHECK(err == cudaSuccess, "xr_kernel launch failed: ", cudaGetErrorString(err));
}

// One CTA multiplies all tokens by R packed weight rows over one K slice, and its cluster adds the slices.
template <int R, int NWG, int S>
__global__ void __launch_bounds__(NWG * 128 + 64, 1)
xa_kernel(const __grid_constant__ CUtensorMap xmap, const __nv_bfloat16* __restrict__ wpk, __nv_bfloat16* __restrict__ out, int m,
          int Nout, int K, int stages) {
  constexpr int T = NWG * 64, WB = R * 128, XB = T * 128, SB = WB + XB, NACC = R / 2, TS = T / S, RP = R + 4;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint64_t* full = (uint64_t*)smem;
  uint64_t* xfull = full + 16;
  uint64_t* empty = xfull + 16;
  uint8_t* ring = smem + 1024;
  float* recv = (float*)ring;
  const int rank = blockIdx.x % S, rt = blockIdx.x / S, ns = K / 64 / S, ch0 = rank * ns;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) {
    for (int s = 0; s < stages; ++s) {
      mbar_init(sa(&full[s]), 1);
      mbar_init(sa(&xfull[s]), 1);
      mbar_init(sa(&empty[s]), NWG * 4);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (warp == NWG * 4) {
    if (lane == 0) {
      uint64_t pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      // Weights come from prepare(), so their stages may load before the wait.
      for (int j = 0, s = 0, par = 1; j < ns; ++j) {
        mbar_wait(sa(&empty[s]), par);
        mbar_expect(sa(&full[s]), WB);
        bulk_g2s(sa(ring + s * SB), wpk + ((size_t)rt * (K / 64) + ch0 + j) * (R * 64), WB, sa(&full[s]), pol);
        if (++s == stages) { s = 0; par ^= 1; }
      }
    }
    pdl_wait();
    return;
  }
  pdl_wait();
  if (warp == NWG * 4 + 1) {
    if (lane == 0) {
      uint64_t pol;
      // Every row tile of this call rereads these x tiles.
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
      for (int j = 0, s = 0, par = 1; j < ns; ++j) {
        mbar_wait(sa(&empty[s]), par);
        mbar_expect(sa(&xfull[s]), XB);
        tma_x(sa(ring + s * SB + WB), &xmap, (ch0 + j) * 64, 0, sa(&xfull[s]), pol);
        if (++s == stages) { s = 0; par ^= 1; }
      }
    }
    return;
  }
  const int wg = warp >> 2;
  float acc[NACC];
#pragma unroll
  for (int i = 0; i < NACC; ++i) acc[i] = 0.f;
  const uint32_t ring_a = sa(ring);
  for (int j = 0, s = 0, par = 0; j < ns; ++j) {
    mbar_wait(sa(&full[s]), par);
    mbar_wait(sa(&xfull[s]), par);
    const uint32_t wt = ring_a + s * SB, xt = wt + WB;
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    const uint64_t da = sdesc(xt + wg * 8192), db = sdesc(wt);
#pragma unroll
    for (int k16 = 0; k16 < 4; ++k16) wgmma_n<R>(acc, da + 2 * k16, db + 2 * k16);
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    if (lane == 0) mbar_arrive(sa(&empty[s]));
    if (++s == stages) { s = 0; par ^= 1; }
  }
  pdl_launch();
  const int q = warp & 3, g = lane >> 2, tq = lane & 3;
  // Ring reuse for partial sums requires a fence between asynchronous reads and generic stores.
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  bar_cons(NWG * 128);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    float* rowp = recv + (wg * 64 + q * 16 + h * 8 + g) * RP + 2 * tq;
#pragma unroll
    for (int jn = 0; jn < R / 8; ++jn) *(float2*)(rowp + jn * 8) = make_float2(acc[jn * 4 + h * 2], acc[jn * 4 + h * 2 + 1]);
  }
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  // Each rank owns TS tokens and adds the S partial rows in rank order through 16-byte cluster loads.
  constexpr int ITEMS = (TS * (R / 4) + NWG * 128 - 1) / (NWG * 128);
  float4 b[ITEMS][S], sum[ITEMS];
#pragma unroll
  for (int it = 0; it < ITEMS; ++it) {
    const int idx = threadIdx.x + it * NWG * 128;
    const int lt = idx / (R / 4), col = (idx % (R / 4)) * 4;
    const uint32_t off = sa(recv + (rank * TS + (idx < TS * (R / 4) ? lt : 0)) * RP + (idx < TS * (R / 4) ? col : 0));
#pragma unroll
    for (int r = 0; r < S; ++r) {
      uint32_t ad = off;
      asm volatile("mapa.shared::cluster.u32 %0, %0, %1;" : "+r"(ad) : "r"(r));
      asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];"
                   : "=f"(b[it][r].x), "=f"(b[it][r].y), "=f"(b[it][r].z), "=f"(b[it][r].w) : "r"(ad));
    }
  }
#pragma unroll
  for (int it = 0; it < ITEMS; ++it) {
    sum[it] = b[it][0];
#pragma unroll
    for (int r = 1; r < S; ++r) {
      sum[it].x += b[it][r].x;
      sum[it].y += b[it][r].y;
      sum[it].z += b[it][r].z;
      sum[it].w += b[it][r].w;
    }
  }
  // The sums feed this empty statement, so every peer load returns before the arrive.
#pragma unroll
  for (int it = 0; it < ITEMS; ++it) asm volatile("" :: "f"(sum[it].x), "f"(sum[it].y), "f"(sum[it].z), "f"(sum[it].w));
  // The release form of this arrive is required, because the relaxed form crashed after DSMEM loads.
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
#pragma unroll
  for (int it = 0; it < ITEMS; ++it) {
    const int idx = threadIdx.x + it * NWG * 128;
    const int lt = idx / (R / 4), col = (idx % (R / 4)) * 4, tok = rank * TS + lt;
    if (idx < TS * (R / 4) && tok < m) {
      const __nv_bfloat162 lo = __floats2bfloat162_rn(sum[it].x, sum[it].y), hi = __floats2bfloat162_rn(sum[it].z, sum[it].w);
      uint2 u;
      u.x = *(const uint32_t*)&lo;
      u.y = *(const uint32_t*)&hi;
      *(uint2*)(out + (size_t)tok * Nout + rt * R + col) = u;
    }
  }
  // No CTA may exit while a peer still reads its partial rows.
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
}

// Computes x times the packed qkv weight for at most 128 tokens in one wave of 4-CTA clusters.
void run_xa(torch::Tensor wpk, torch::Tensor x, torch::Tensor out) {
  constexpr int R = 96, NWG = 2, S = 4, T = NWG * 64, SB = R * 128 + T * 128, STAGES = 7;
  const int m = x.size(0), K = x.size(1), Nout = out.size(1);
  TORCH_CHECK(m <= T && K % (64 * S) == 0 && Nout % R == 0 && out.size(0) == m, "shape does not fit the xa plan");
  CUtensorMap map;
  const cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
  const cuuint64_t strides[1] = {(cuuint64_t)K * 2};
  const cuuint32_t box[2] = {64, (cuuint32_t)T};
  const cuuint32_t estr[2] = {1, 1};
  TORCH_CHECK(encode_fn()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
                          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS, "tensor map encoding failed");
  const int smem = 2048 + std::max(STAGES * SB, T * (R + 4) * 4);
  auto kern = xa_kernel<R, NWG, S>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((Nout / R) * S);
  cfg.blockDim = dim3(NWG * 128 + 64);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attrs[2];
  attrs[0] = pdl_attr();
  attrs[1].id = cudaLaunchAttributeClusterDimension;
  attrs[1].val.clusterDim.x = S;
  attrs[1].val.clusterDim.y = 1;
  attrs[1].val.clusterDim.z = 1;
  cfg.attrs = attrs;
  cfg.numAttrs = 2;
  const cudaError_t err = cudaLaunchKernelEx(&cfg, kern, map, (const __nv_bfloat16*)wpk.data_ptr(), (__nv_bfloat16*)out.data_ptr(), m,
                                             Nout, K, STAGES);
  TORCH_CHECK(err == cudaSuccess, "xa_kernel launch failed: ", cudaGetErrorString(err));
}
"""


# mma.sync variants (RT, NT, KBX, XREP, C, F32OUT) set rows, tokens, stage columns, weight copies and cluster size.
MMA_VARIANTS = [
    (1, 1, 2, 2, 4, True),
    (1, 2, 1, 2, 4, True),
]

# wgmma variants (WGR, N, KB, XREP, C, F32OUT) set rows, tokens, stage columns, weight copies and cluster size.
WG_VARIANTS = [
    (1, 16, 2, 1, 1, False),
    (1, 32, 2, 1, 1, False),
    (1, 32, 4, 1, 2, False),
    (1, 64, 1, 2, 8, True),
    (1, 128, 2, 1, 2, False),
    (1, 32, 1, 2, 16, True),
    (1, 16, 4, 1, 2, False),
    (1, 128, 2, 1, 1, False),
]

# GEMV variants (weight dtype, RPC, TPR, CPT) set rows per thread group, threads per row and chunks per thread.
GEMV_VARIANTS = [
    ('bf16', 4, 256, 4),
    ('bf16', 1, 64, 2),
    ('bf16', 1, 256, 2),
    ('f32', 2, 256, 8),
]

# Register-fed mma GEMV variants (RT, NT, U, C, NW) set rows, tokens, batch blocks, cluster size and warps.
RG_VARIANTS = [
    (1, 2, 8, 4, 8),
    (1, 1, 4, 4, 8),
    (1, 1, 4, 1, 8),
]

# Compressed register-fed mma GEMV variants (RT, NT, U, C, NW) use the rg geometry on 12-bit weight codes.
CRG_VARIANTS = [
    (1, 1, 4, 4, 8),
    (1, 1, 8, 2, 8),
    (2, 2, 4, 2, 8),
    (1, 2, 4, 2, 8),
]

CL_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
using namespace cute;

// This producer adds only an EVICT_FIRST hint to the weight TMA loads: operand B if HINT_B, else A.
template <class Base, bool HINT_B = false>
struct HintedMain : Base {
  template <class TensorA, class TensorB, class KTileIterator, class BlockCoord>
  CUTLASS_DEVICE void load(typename Base::Params const& mainloop_params, typename Base::MainloopPipeline pipeline,
                           typename Base::PipelineState smem_pipe_write, cute::tuple<TensorA, TensorB> const& load_inputs,
                           BlockCoord const& blk_coord, KTileIterator k_tile_iter, int k_tile_count, int thread_idx,
                           uint32_t block_rank_in_cluster, typename Base::TensorStorage& shared_tensors) {
    static_assert(size(typename Base::DispatchPolicy::ClusterShape{}) == 1, "the hinted producer has no multicast");
    if (cute::elect_one_sync()) {
      Tensor sA = make_tensor(make_smem_ptr(shared_tensors.smem_A.data()), typename Base::SmemLayoutA{});
      Tensor sB = make_tensor(make_smem_ptr(shared_tensors.smem_B.data()), typename Base::SmemLayoutB{});
      auto block_tma_a = mainloop_params.tma_load_a.get_slice(0);
      auto block_tma_b = mainloop_params.tma_load_b.get_slice(0);
      auto [m_coord, n_coord, k_coord, l_coord] = blk_coord;
      Tensor tAgA = block_tma_a.partition_S(get<0>(load_inputs)(_, _, m_coord, _, l_coord));
      Tensor tAsA = block_tma_a.partition_D(sA);
      Tensor tBgB = block_tma_b.partition_S(get<1>(load_inputs)(_, _, n_coord, _, l_coord));
      Tensor tBsB = block_tma_b.partition_D(sB);
      CUTLASS_PRAGMA_NO_UNROLL
      for (; k_tile_count > 0; --k_tile_count) {
        pipeline.producer_acquire(smem_pipe_write);
        auto* tma_barrier = pipeline.producer_get_barrier(smem_pipe_write);
        const int write_stage = smem_pipe_write.index();
        constexpr auto first = cute::TMA::CacheHintSm90::EVICT_FIRST, normal = cute::TMA::CacheHintSm90::EVICT_NORMAL;
        copy(mainloop_params.tma_load_a.with(*tma_barrier, 0, HINT_B ? normal : first),
             tAgA(_, _, _, *k_tile_iter), tAsA(_, _, _, write_stage));
        copy(mainloop_params.tma_load_b.with(*tma_barrier, 0, HINT_B ? first : normal), tBgB(_, _, _, *k_tile_iter),
             tBsB(_, _, _, write_stage));
        ++k_tile_iter;
        ++smem_pipe_write;
      }
    }
  }
};

// This sm90 TMA GEMM computes column-major D[M, N] = W[M, K] * x[N, K]^T, which is row-major output [N, M].
template <int TM, int TN, int TK, bool COOP, bool PANEL, bool F32>
void run_cl_t(torch::Tensor w, torch::Tensor x, torch::Tensor d, int64_t splits) {
  using ED = std::conditional_t<F32, float, cutlass::bfloat16_t>;
  using LA = std::conditional_t<PANEL, cutlass::layout::ColumnMajor, cutlass::layout::RowMajor>;
  using LD = cutlass::layout::ColumnMajor;
  using Tile = Shape<Int<TM>, Int<TN>, Int<TK>>;
  using Cluster = Shape<_1, _1, _1>;
  // One compute group reuses shared memory between matrix math and output stores.
  using KSched = std::conditional_t<COOP, cutlass::gemm::KernelTmaWarpSpecializedCooperative,
      std::conditional_t<(!F32 && TN >= 64), cutlass::gemm::KernelTmaWarpSpecialized,
                                          cutlass::gemm::KernelTmaWarpSpecializedPingpong>>;
  using ESched = std::conditional_t<COOP, cutlass::epilogue::TmaWarpSpecializedCooperative,
                                    cutlass::epilogue::TmaWarpSpecialized>;
  using Epi = typename cutlass::epilogue::collective::CollectiveBuilder<
      cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, Tile, Cluster, cutlass::epilogue::collective::EpilogueTileAuto,
      float, float, void, LD, 16 / sizeof(ED), ED, LD, 16 / sizeof(ED), ESched>::CollectiveOp;
  using Main = typename cutlass::gemm::collective::CollectiveBuilder<
      cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, cutlass::bfloat16_t, LA, 8, cutlass::bfloat16_t,
      cutlass::layout::ColumnMajor, 8, float, Tile, Cluster,
      cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename Epi::SharedStorage))>,
      KSched>::CollectiveOp;
  using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, HintedMain<Main>, Epi, cutlass::gemm::PersistentScheduler>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
  static int sms = 0;
  if (!sms) cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, x.get_device());
  typename Kernel::StrideA sa{};
  typename Kernel::StrideB sb{};
  typename Kernel::StrideD sd{};
  int N = x.size(0), M, K, L;
  get<0>(sb) = x.stride(0);
  if constexpr (PANEL) {
    // Panel l holds M-major weight rows [l*TM, (l+1)*TM), reads the shared x, and writes output columns from l*TM.
    L = w.size(0), K = w.size(1), M = TM;
    get<1>(sa) = TM;
    get<2>(sa) = (int64_t)TM * K;
    get<1>(sd) = (int64_t)TM * L;
    get<2>(sd) = TM;
  } else {
    // Batch l multiplies K columns [l*K/L, (l+1)*K/L) and writes its own FP32 partial for the split-K sum.
    L = splits, M = w.size(0), K = w.size(1) / L;
    get<0>(sa) = w.stride(0);
    get<2>(sa) = K;
    get<2>(sb) = K;
    get<1>(sd) = M;
    get<2>(sd) = (int64_t)M * N;
  }
  cutlass::KernelHardwareInfo hw;
  hw.device_id = x.get_device();
  hw.sm_count = sms;
  typename Gemm::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm, {M, N, K, L},
      {(cutlass::bfloat16_t const*)w.data_ptr(), sa, (cutlass::bfloat16_t const*)x.data_ptr(), sb},
      {{1.f, 0.f}, nullptr, sd, (ED*)d.data_ptr(), sd}, hw};
  Gemm gemm;
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  TORCH_CHECK(Gemm::get_workspace_size(args) == 0, "CUTLASS GEMM needs a workspace");
  TORCH_CHECK(gemm.can_implement(args) == cutlass::Status::kSuccess, "CUTLASS GEMM cannot run this shape");
  TORCH_CHECK(gemm.initialize(args, nullptr, stream) == cutlass::Status::kSuccess, "CUTLASS GEMM init failed");
  TORCH_CHECK(gemm.run(stream, nullptr, true) == cutlass::Status::kSuccess, "CUTLASS GEMM launch failed");
}
"""

# The 144-row joint tile needs the extended wgmma N shapes, so only this unit defines them.
CL_JOINT_SRC = "#define CUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED\n" + CL_SRC.split("// This sm90")[0] + r"""
// Each CTA writes 64 tokens by 144 weight rows of the row-major FP32 product x * W^T.
void run_joint(torch::Tensor w, torch::Tensor x, torch::Tensor d) {
  using Tile = Shape<_64, Int<144>, _64>;
  using Cluster = Shape<_1, _1, _1>;
  using Epi = typename cutlass::epilogue::collective::CollectiveBuilder<
      cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, Tile, Cluster, cutlass::epilogue::collective::EpilogueTileAuto,
      float, float, void, cutlass::layout::RowMajor, 4, float, cutlass::layout::RowMajor, 4,
      cutlass::epilogue::TmaWarpSpecialized>::CollectiveOp;
  using Main = typename cutlass::gemm::collective::CollectiveBuilder<
      cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, cutlass::bfloat16_t, cutlass::layout::RowMajor, 8,
      cutlass::bfloat16_t, cutlass::layout::ColumnMajor, 8, float, Tile, Cluster,
      cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename Epi::SharedStorage))>,
      cutlass::gemm::KernelTmaWarpSpecialized>::CollectiveOp;
  using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, HintedMain<Main, true>, Epi,
                                                      cutlass::gemm::PersistentScheduler>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
  int sms = 0;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, x.get_device());
  typename Kernel::StrideA sa{};
  typename Kernel::StrideB sb{};
  typename Kernel::StrideD sd{};
  get<0>(sa) = x.stride(0);
  get<0>(sb) = w.stride(0);
  get<0>(sd) = d.stride(0);
  cutlass::KernelHardwareInfo hw;
  hw.device_id = x.get_device();
  hw.sm_count = sms;
  typename Gemm::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm, {(int)x.size(0), (int)w.size(0), (int)x.size(1), 1},
      {(cutlass::bfloat16_t const*)x.data_ptr(), sa, (cutlass::bfloat16_t const*)w.data_ptr(), sb},
      {{1.f, 0.f}, nullptr, sd, (float*)d.data_ptr(), sd}, hw};
  Gemm gemm;
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  TORCH_CHECK(Gemm::get_workspace_size(args) == 0, "CUTLASS GEMM needs a workspace");
  TORCH_CHECK(gemm.can_implement(args) == cutlass::Status::kSuccess, "CUTLASS GEMM cannot run this shape");
  TORCH_CHECK(gemm.initialize(args, nullptr, stream) == cutlass::Status::kSuccess, "CUTLASS GEMM init failed");
  TORCH_CHECK(gemm.run(stream, nullptr, true) == cutlass::Status::kSuccess, "CUTLASS GEMM launch failed");
}
"""

CL_SUM_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>

// Sums S FP32 partials [S, m, H*n] and the H halves (router hi and lo) into out [m, n].
template <typename OT, int S, int H>
__global__ void splitk_sum_k(const float* p, OT* __restrict__ out, int m, int n) {
  asm volatile("griddepcontrol.wait;" ::: "memory");
  int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
  if (i >= (int64_t)m * n) return;
  int t = i / n, j = i % n, w = n * H;
  // All partial loads issue before the first add, so their latencies overlap.
  float4 v[S * H];
#pragma unroll
  for (int r = 0; r < S * H; ++r) v[r] = __ldcg((const float4*)(p + ((int64_t)(r / H) * m + t) * w + (r % H) * n + j));
  float4 acc = v[0];
#pragma unroll
  for (int r = 1; r < S * H; ++r) { acc.x += v[r].x; acc.y += v[r].y; acc.z += v[r].z; acc.w += v[r].w; }
  if constexpr (sizeof(OT) == 4) {
    *(float4*)(out + i) = acc;
  } else {
    __nv_bfloat162 a = __floats2bfloat162_rn(acc.x, acc.y), b = __floats2bfloat162_rn(acc.z, acc.w);
    *(uint2*)(out + i) = make_uint2(*(uint32_t*)&a, *(uint32_t*)&b);
  }
}

void splitk_sum(torch::Tensor part, torch::Tensor out, int64_t halves) {
  int64_t threads = out.numel() / 4;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((threads + 127) / 128);
  cfg.blockDim = dim3(128);
  cfg.stream = at::cuda::getCurrentCUDAStream().stream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  TORCH_CHECK(part.size(0) == 4 && halves == 2 && out.scalar_type() == at::kFloat, "only the router split-K sum is built");
  cudaLaunchKernelEx(&cfg, splitk_sum_k<float, 4, 2>, (const float*)part.data_ptr(), (float*)out.data_ptr(),
                     (int)out.size(0), (int)out.size(1));
}
"""

# CUTLASS variants (TM, TN, TK, COOP, PANEL, SPLITS) read M-major TM-row weight panels or write FP32 split-K partials.
CL_VARIANTS = [
    (64, 64, 128, False, True, 1),
    (128, 64, 64, True, True, 1),
    (64, 64, 128, False, False, 4),
    (64, 16, 256, False, True, 1),
]

# cmg variants (T, WK, NS, MINB, RW): 8-token groups, warps per row group, ring stages, blocks per SM, router warps.
CMG_VARIANTS = [
    (1, 16, 2, 2, 0),
    (2, 8, 2, 4, 0),
    (1, 16, 2, 2, 0),
    (1, 16, 2, 2, 2),
]

XR_VARIANTS = [
    (4, 4, 1, 4),
    (2, 4, 2, 4),
    (4, 4, 2, 4),
]

LT_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <cstring>
#include <memory>

#define CK(x) do { cublasStatus_t s_ = (x); TORCH_CHECK(s_ == CUBLAS_STATUS_SUCCESS, #x " failed: ", (int)s_); } while (0)

static cublasLtHandle_t lt_handle() {
  static cublasLtHandle_t h = nullptr;
  if (!h) CK(cublasLtCreate(&h));
  return h;
}

// Column-major D[n, m] = W[n, k] * X[m, k]^T, which is the row-major out[m, n] = x @ W^T.
struct Prob {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
  Prob(int64_t m, int64_t n, int64_t k) {
    CK(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    CK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
    CK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
    CK(cublasLtMatrixLayoutCreate(&a, CUDA_R_16BF, k, n, k));
    CK(cublasLtMatrixLayoutCreate(&b, CUDA_R_16BF, k, m, k));
    CK(cublasLtMatrixLayoutCreate(&c, CUDA_R_16BF, n, m, n));
  }
  ~Prob() {
    cublasLtMatrixLayoutDestroy(a); cublasLtMatrixLayoutDestroy(b); cublasLtMatrixLayoutDestroy(c);
    cublasLtMatmulDescDestroy(op);
  }
};

// Rebuilds an algo from (id, tile, stages, split-K, reduction, swizzle, custom, inner, cluster); empty when it does not apply.
torch::Tensor lt_build(int64_t m, int64_t n, int64_t k, torch::Tensor row_t, int64_t ws_max) {
  Prob p(m, n, k);
  const int64_t* row = row_t.contiguous().data_ptr<int64_t>();
  cublasLtMatmulAlgo_t algo;
  if (cublasLtMatmulAlgoInit(lt_handle(), CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF,
                             (int)row[0], &algo) != CUBLAS_STATUS_SUCCESS)
    return torch::Tensor();
  uint32_t tile = row[1], stages = row[2], splitk = row[3], red = row[4], swz = row[5], custom = row[6];
  uint16_t cluster = row[8];
  cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile));
  cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stages, sizeof(stages));
  cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk));
  cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red));
  cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &swz, sizeof(swz));
  cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &custom, sizeof(custom));
  cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &cluster, sizeof(cluster));
  cublasLtMatmulHeuristicResult_t r;
  if (cublasLtMatmulAlgoCheck(lt_handle(), p.op, p.a, p.b, p.c, p.c, &algo, &r) != CUBLAS_STATUS_SUCCESS ||
      r.state != CUBLAS_STATUS_SUCCESS || r.workspaceSize > (size_t)ws_max)
    return torch::Tensor();
  auto raw = torch::empty({(int64_t)sizeof(algo)}, torch::kUInt8);
  std::memcpy(raw.data_ptr<uint8_t>(), &algo, sizeof(algo));
  return raw;
}

void lt_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor raw, torch::Tensor ws) {
  const int64_t m = x.size(0), k = x.size(1), n = w.size(0);
  // Descriptors only depend on the shape, so the last one is reused across calls of the same shape.
  static std::unique_ptr<Prob> prob;
  static int64_t key[3] = {-1, -1, -1};
  if (!prob || key[0] != m || key[1] != n || key[2] != k) {
    prob.reset(new Prob(m, n, k));
    key[0] = m, key[1] = n, key[2] = k;
  }
  cublasLtMatmulAlgo_t algo;
  std::memcpy(&algo, raw.data_ptr<uint8_t>(), sizeof(algo));
  const float alpha = 1.f, beta = 0.f;
  CK(cublasLtMatmul(lt_handle(), prob->op, &alpha, w.data_ptr(), prob->a, x.data_ptr(), prob->b, &beta, out.data_ptr(),
                    prob->c, out.data_ptr(), prob->c, &algo, ws.data_ptr(), ws.numel(), at::cuda::getCurrentCUDAStream()));
}
"""

# cuBLASLt configs (id, tile, stages, split-K, reduction, swizzle, custom, inner, cluster) found faster for exact (layer, m).
LT_CONFIGS = {
    ("qkv_gate", 128): (66, 92, 35, 1, 0, 0, 0, 0, 2),
    ("qkv_gate", 256): (66, 124, 35, 1, 0, 0, 0, 0, 2),
}
LT_WORKSPACE = 4 << 20

KB200, KB110 = 204800, 112640
# Each plan entry is (largest m, kernel, variant, smem budget, x ring depth), and larger m uses the "blas" kind.
try:
    # SGLang's BF16 dispatch picks its split-K GEMM, Hopper GEMV or CuTe GEMM where they beat cuBLAS.
    from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl
except ImportError:
    _bf16_gemm_dispatch_impl = None

PLANS = {
    "qkv_gate": [(8, "crg", 0, 0, 0), (16, "crg", 3, 0, 0), (32, "wg", 2, KB200, 16)],
    "o": [(1, "gemv", 1, 0, 0)],
    "pooler": [(8, "cmg", 0, 0, 0), (32, "cl", 3, 0, 0), (112, "blas", 0, 0, 0), (128, "cl", 0, 0, 0), (160, "blas", 0, 0, 0),
               (256, "cl", 1, 0, 0)],
    "unpooler": [(1, "gemv", 2, 0, 0), (8, "rg", 1, 0, 0), (16, "cmg", 1, 0, 0), (32, "xr", 0, KB200, 0),
                 (112, "blas", 0, 0, 0), (128, "cl", 1, 0, 0)],
    "router": [(1, "gemv", 3, 0, 0), (8, "mma", 0, KB110, 0), (16, "mma", 1, KB110, 0), (32, "wg", 5, KB110, 16),
               (448, "wg", 3, KB110, 4), (1 << 30, "hilo", 2, 0, 0)],
}

# The decode layer sets this flag, because PDL overlap there lets these plans beat cuBLAS.
LAYER_MODE = True
# The fused pooler kernel adds ROUTER_RR router rows to each 64-row pooler group, for these wgmma variants.
ROUTER_RR, FUSED_VIDS = 4, (2, 4, 6)
# The fused xr pooler adds ROUTER_RR router hi and lo rows to each 64-row tile group, for these xr variants.
FUSED_XR = (1, 2)
# The fused crg pooler prepends 32 router tiles of 8 rows each, for these one-row-tile crg variants.
FUSED_CRG = (1,)
if LAYER_MODE:
    PLANS["o"] += [(8, "rg", 2, 0, 0), (16, "wg", 0, KB200, 16), (32, "wg", 1, KB200, 16), (128, "wg", 7, KB200, 6)]
    PLANS["unpooler"][-1:] = [(128, "wg", 7, KB200, 6)]
    # The fused router uses the cmg, xr and wgmma pooler plans from 2 to 128 tokens.
    PLANS["pooler"] = [(1, "cmg", 2, 0, 0), (8, "cmg", 3, 0, 0), (16, "xr", 1, KB200, 0), (32, "xr", 2, 232448, 0), (112, "blas", 0, 0, 0),
                       (128, "wg", 4, 232448, 6), (160, "blas", 0, 0, 0), (256, "cl", 1, 0, 0)]

# Above 240 tokens one CUTLASS GEMM computes the pooler and the router hi and lo rows together.
PLANS["pooler"][-2:] = [(240, "blas", 0, 0, 0), (256, "joint", 0, 0, 0)]

RUN_MMA = ("void run_mma(int64_t vid, torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t N, int64_t ld_rg,"
           " int64_t budget)")
RUN_XA = "void run_xa(torch::Tensor wpk, torch::Tensor x, torch::Tensor out)"
RUN_GEMV = "void run_gemv(int64_t vid, torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t N)"
RUN_RG = "void run_rg(int64_t vid, torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t N)"
RUN_CRG = ("void run_crg(int64_t vid, torch::Tensor blocks, torch::Tensor eoff, torch::Tensor eidx, torch::Tensor eval,"
           " int64_t base, torch::Tensor x, torch::Tensor out, int64_t N, int64_t carve)")
RUN_WG = ("void run_wg(int64_t vid, torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t N, int64_t ld_rg,"
          " int64_t budget, int64_t xdepth)")
RUN_CRGR = ("void run_crgr(int64_t vid, torch::Tensor blocks, torch::Tensor eoff, torch::Tensor eidx, torch::Tensor eval,"
            " int64_t base, torch::Tensor rwp, torch::Tensor x, torch::Tensor out, torch::Tensor rout, int64_t N)")
RUN_CMG = ("void run_cmg(int64_t vid, torch::Tensor wq, torch::Tensor wrec, int64_t ecap, torch::Tensor x, torch::Tensor out,"
           " int64_t eb, torch::Tensor rw, torch::Tensor h, torch::Tensor rout)")
RUN_WGR = ("void run_wgr(int64_t vid, torch::Tensor wp, torch::Tensor rwp, torch::Tensor x, torch::Tensor out,"
           " torch::Tensor rout, int64_t N, int64_t ld_rg, int64_t budget, int64_t xdepth)")

RUN_XRR = ("void run_xrr(int64_t vid, torch::Tensor wq, torch::Tensor exc, torch::Tensor rwp, torch::Tensor x, torch::Tensor out,"
           " torch::Tensor rout, int64_t eb, int64_t budget)")
RUN_XR = ("void run_xr(int64_t vid, torch::Tensor wq, torch::Tensor exc, torch::Tensor x, torch::Tensor out, int64_t eb,"
          " int64_t budget)")

_proj_ext = None


def _proj_build():
    global _proj_ext
    if _proj_ext is None:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        targs = lambda var: ", ".join(str(v).lower() for v in var)
        mma_cases = "\n".join(f"  if (vid == {i}) return launch_mma<{targs(v)}>(wp, x, out, N, ld_rg, budget);"
                              for i, v in enumerate(MMA_VARIANTS))
        crgr_cases = "\n".join(f"  if (vid == {i}) return launch_crg<{targs(v)}>(blocks, eoff, eidx, eval, base, x, out, N,"
                               " (const uint4*)rwp.data_ptr(), rout.data_ptr<float>(), (int)(rout.size(1) / 8));"
                               for i, v in enumerate(CRG_VARIANTS) if i in FUSED_CRG)
        wg_cases = "\n".join(f"  if (vid == {i}) return launch_wg<{targs(v)}, 0>(wp, x, out, N, ld_rg, budget, xdepth,"
                             " nullptr, nullptr);" for i, v in enumerate(WG_VARIANTS))
        cmg_cases = "\n".join(f"  if (vid == {i}) return launch_cmg<{targs(v)}>(wq, wrec, ecap, x, out, eb,"
                              " rw.numel() ? rw.data_ptr<float>() : nullptr, h.numel() ? h.data_ptr<float>() : nullptr,"
                              " rout.numel() ? rout.data_ptr<float>() : nullptr, rw.size(0));" for i, v in enumerate(CMG_VARIANTS))
        xr_cases = "\n".join(f"  if (vid == {i}) return launch_xr<{targs(v)}, 0>(wq, exc, x, out, eb, budget, nullptr, nullptr);"
                             for i, v in enumerate(XR_VARIANTS))
        xrr_cases = "\n".join(f"  if (vid == {i}) return launch_xr<{targs(v)}, {ROUTER_RR}>(wq, exc, x, out, eb, budget,"
                              " (const uint8_t*)rwp.data_ptr(), rout.data_ptr<float>());" for i, v in enumerate(XR_VARIANTS)
                              if i in FUSED_XR)
        wgr_cases = "\n".join(f"  if (vid == {i}) return launch_wg<{targs(v)}, {ROUTER_RR}>(wp, x, out, N, ld_rg, budget, xdepth,"
                              " (const __nv_bfloat16*)rwp.data_ptr(), rout.data_ptr<float>());" for i, v in enumerate(WG_VARIANTS)
                              if i in FUSED_VIDS)
        gemv_cases = "\n".join(f"  if (vid == {i}) return launch_gemv<{'float' if v[0] == 'f32' else '__nv_bfloat16'}, "
                               f"{v[1]}, {v[2]}, {v[3]}>(w, x, out, N);" for i, v in enumerate(GEMV_VARIANTS))
        rg_cases = "\n".join(f"  if (vid == {i}) return launch_rg<{targs(v)}>(wp, x, out, N);" for i, v in enumerate(RG_VARIANTS))
        crg_cases = "\n".join(f"  if (vid == {i}) return launch_crg<{targs(v)}>(blocks, eoff, eidx, eval, base, x, out, N,"
                              " nullptr, nullptr, 0, carve);"
                              for i, v in enumerate(CRG_VARIANTS))
        defs = _proj_wgmma_defs([v[1] for v in WG_VARIANTS] + [96]) + "\n" + _load_defs([v[0] * v[2] for v in CRG_VARIANTS])
        src = (PROJ_CUDA_SRC.replace("WGMMA_DEFS", defs)
               + RUN_CRG + " {\n" + crg_cases + "\n  TORCH_CHECK(false, \"unknown crg variant\");\n}\n"
               + RUN_RG + " {\n" + rg_cases + "\n  TORCH_CHECK(false, \"unknown rg variant\");\n}\n"
               + RUN_GEMV + " {\n" + gemv_cases + "\n  TORCH_CHECK(false, \"unknown GEMV variant\");\n}\n"
               + RUN_MMA + " {\n" + mma_cases + "\n  TORCH_CHECK(false, \"unknown mma variant\");\n}\n"
               + RUN_WG + " {\n" + wg_cases + "\n  TORCH_CHECK(false, \"unknown wgmma variant\");\n}\n"
               + RUN_CRGR + " {\n" + crgr_cases + "\n  TORCH_CHECK(false, \"unknown fused router crg variant\");\n}\n"
               + RUN_WGR + " {\n" + wgr_cases + "\n  TORCH_CHECK(false, \"unknown fused router variant\");\n}\n"
               + RUN_CMG + " {\n" + cmg_cases + "\n  TORCH_CHECK(false, \"unknown cmg variant\");\n}\n"
               + RUN_XR + " {\n" + xr_cases + "\n  TORCH_CHECK(false, \"unknown xr variant\");\n}\n"
               + RUN_XRR + " {\n" + xrr_cases + "\n  TORCH_CHECK(false, \"unknown fused xr variant\");\n}\n")
        _proj_ext = load_inline("muse_bf16_proj_v6", cpp_sources=";\n".join([RUN_GEMV, RUN_RG, RUN_CRG, RUN_MMA, RUN_WG, RUN_WGR, RUN_CRGR, RUN_CMG, RUN_XR, RUN_XRR, RUN_XA, ""]),
                           cuda_sources=src, functions=["run_gemv", "run_rg", "run_crg", "run_mma", "run_wg", "run_wgr", "run_crgr", "run_cmg", "run_xr", "run_xrr", "run_xa"],
                           extra_cuda_cflags=["-O3", "-prec-div=false", "-prec-sqrt=false", "-std=c++20"], verbose=False)
    return _proj_ext


_rg_rul_ext = None


def _build_rg_rul():
    global _rg_rul_ext
    if _rg_rul_ext is None:
        start = PROJ_CUDA_SRC.index("// A cluster splits K over 16*RT rows")
        end = PROJ_CUDA_SRC.index("// Each lane decodes 12-bit weight codes", start)
        signature = RUN_RG.replace("run_rg(", "run_rg_rul(")
        params = ", ".join(str(value).lower() for value in RG_VARIANTS[1])
        src = PROJ_CUDA_SRC.split("WGMMA_DEFS", 1)[0] + PROJ_CUDA_SRC[start:end]
        src += signature + f" {{ launch_rg<{params}>(wp, x, out, N); }}\n"
        _rg_rul_ext = load_inline("muse_bf16_proj_rg_rul", cpp_sources=signature + ";", cuda_sources=src,
                                  functions=["run_rg_rul"], extra_cuda_cflags=["-O3", "-prec-div=false", "-prec-sqrt=false",
                                  "-std=c++20", "-Xptxas=--register-usage-level=10"], verbose=False)
    return _rg_rul_ext


_cl_ext = None
_lt_ext = None


def _build_lt():
    """Compile the cuBLASLt wrapper, which needs no CUDA source and links libcublasLt."""
    global _lt_ext
    if _lt_ext is None:
        _lt_ext = load_inline("muse_bf16_proj_lt", cpp_sources=LT_SRC, functions=["lt_build", "lt_run"], with_cuda=True,
                              extra_ldflags=["-lcublasLt"], verbose=False)
    return _lt_ext


def _build_cl():
    """Compile one CUTLASS translation unit per variant so that ninja builds them in parallel."""
    global _cl_ext
    if _cl_ext is None:
        # Local imports keep this section self-contained when tools/build_layer.py splices it into the decode layer.
        import importlib.util
        import tempfile
        from torch.utils.cpp_extension import load
        # The judge image ships CUTLASS headers inside the flashinfer package.
        root = importlib.util.find_spec("flashinfer").submodule_search_locations[0]
        inc = os.path.join(root, "data", "cutlass", "include")
        tmp = tempfile.mkdtemp(prefix="muse_bf16_proj_cl")
        sig = "void run_cl_{i}(torch::Tensor w, torch::Tensor x, torch::Tensor d, int64_t splits)"
        srcs = []
        for i, (tm, tn, tk, coop, panel, splits) in enumerate(CL_VARIANTS):
            targs = ", ".join(str(v).lower() for v in (tm, tn, tk, coop, panel, splits > 1))
            srcs.append(os.path.join(tmp, f"cl{i}.cu"))
            with open(srcs[-1], "w") as f:
                f.write(CL_SRC + f"{sig.format(i=i)} {{ run_cl_t<{targs}>(w, x, d, splits); }}\n")
        cases = "\n".join(f"  if (vid == {i}) return run_cl_{i}(w, x, d, splits);" for i in range(len(CL_VARIANTS)))
        srcs.append(os.path.join(tmp, "cl_joint.cu"))
        with open(srcs[-1], "w") as f:
            f.write(CL_JOINT_SRC)
        srcs.append(os.path.join(tmp, "cl_sum.cu"))
        with open(srcs[-1], "w") as f:
            f.write(CL_SUM_SRC + "".join(sig.format(i=i) + ";\n" for i in range(len(CL_VARIANTS)))
                    + "void run_cl(int64_t vid, torch::Tensor w, torch::Tensor x, torch::Tensor d, int64_t splits) {\n"
                    + cases + '\n  TORCH_CHECK(false, "unknown CUTLASS variant");\n}\n')
        srcs.append(os.path.join(tmp, "cl_bind.cpp"))
        with open(srcs[-1], "w") as f:
            f.write("#include <torch/extension.h>\nvoid splitk_sum(torch::Tensor part, torch::Tensor out, int64_t halves);\n"
                    "void run_cl(int64_t vid, torch::Tensor w, torch::Tensor x, torch::Tensor d, int64_t splits);\n"
                    "void run_joint(torch::Tensor w, torch::Tensor x, torch::Tensor d);\n"
                    'PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n  m.def("run_cl", &run_cl);\n  m.def("splitk_sum", &splitk_sum);\n'
                    '  m.def("run_joint", &run_joint);\n}\n')
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        _cl_ext = load("muse_bf16_proj_cl", srcs, extra_include_paths=[inc], verbose=False,
                       extra_cuda_cflags=["-O3", "-prec-div=false", "-prec-sqrt=false", "-std=c++20", "--expt-relaxed-constexpr", "-DNDEBUG",
                                          "-DCUTLASS_ENABLE_GDC_FOR_SM90", "-diag-suppress=2908"])
    return _cl_ext


def _geom(kind, vid):
    """Returns rows per CTA, x columns per stage and weight columns per stage of a variant."""
    if kind == "rg":
        return 16 * RG_VARIANTS[vid][0], 0, 0
    if kind == "mma":
        rt, _, kbx, xrep = MMA_VARIANTS[vid][:4]
        return 16 * rt, 256 * kbx, 256 * kbx * xrep
    wgr, _, kb, xrep = WG_VARIANTS[vid][:4]
    return 64 * wgr, 64 * kb, 64 * kb * xrep


def _proj_wgmma_defs(ns):
    """Emit one warpgroup mma wrapper per token width N, accumulating into N/2 floats per thread."""
    out = ["template <int N> DEV void wgmma_n(float* d, uint64_t da, uint64_t db);"]
    for n in sorted(set(ns)):
        regs = ", ".join(f"%{i}" for i in range(n // 2))
        ops = ", ".join(f'"+f"(d[{i}])' for i in range(n // 2))
        out.append(
            f"template <> DEV void wgmma_n<{n}>(float* d, uint64_t da, uint64_t db) {{\n"
            f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{n // 2 + 2}, 0;\\n"\n'
            f'               "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{n // 2}, %{n // 2 + 1}, p, 1, 1, 0, 0;\\n}}\\n"\n'
            f'               : {ops} : "l"(da), "l"(db), "r"(1));\n}}')
    return "\n".join(out)


def _load_defs(counts):
    """Emit one inline-asm block per batch size so every weight load of a batch issues before any math uses it."""
    out = []
    for n in sorted(set(counts)):
        body = []
        for j in range(n):
            body.append(f"ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {{%{4*j},%{4*j+1},%{4*j+2},%{4*j+3}}}, [%{6*n}+{768*j}], %{6*n+2};")
            body.append(f"ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {{%{4*n+2*j},%{4*n+2*j+1}}}, [%{6*n+1}+{768*j}], %{6*n+2};")
        outs = ", ".join([f'"=r"(lo[{j}].{c})' for j in range(n) for c in "xyzw"] + [f'"=r"(nw[{j}].{c})' for j in range(n) for c in "xy"])
        out.append(f"template <> DEV void ldcomp<{n}>(const uint4* lp, const uint2* np, uint64_t pol, uint4* lo, uint2* nw) {{\n"
                   f'  asm volatile("' + "\\n".join(body) + f'" : {outs} : "l"(lp), "l"(np), "l"(pol));\n}}')
    return "template <int N> DEV void ldcomp(const uint4* lp, const uint2* np, uint64_t pol, uint4* lo, uint2* nw);\n" + "\n".join(out)


def _pack_mma(w, rows, kcw):
    """Reorder W [N, Kw] as [K stage][row group][32-column block][16-row tile][lane][32 bytes of mma A fragments]."""
    n, kw = w.shape
    v = w.view(n // rows, rows // 16, 2, 8, kw // kcw, kcw // 32, 4, 2, 2, 2)
    return v.permute(4, 0, 5, 1, 3, 6, 7, 8, 2, 9).contiguous().view(-1)


def _pack_wg(w, rows, kcw):
    """Reorder W [N, Kw] as [K stage][row group][64-column block][64-row tile][128-byte swizzled 64 x 64 tile]."""
    n, kw = w.shape
    v = w.view(n // rows, rows // 64, 64, kw // kcw, kcw // 64, 8, 8)
    v = v.permute(3, 0, 4, 1, 2, 5, 6)
    r = torch.arange(64, device=w.device).view(64, 1)
    src_chunk = torch.arange(8, device=w.device).view(1, 8) ^ (r % 8)
    v = torch.gather(v, 5, src_chunk.view(1, 1, 1, 1, 64, 8, 1).expand(v.shape))
    return v.contiguous().view(-1)


def _pack_rg(w, rows, _):
    """Reorder W [N, K] as [16*RT-row group][k32 block][16-row tile][fragment half][lane][8 elements] for rg_kernel."""
    n, k = w.shape
    v = w.view(n // rows, rows // 16, 2, 8, k // 32, 4, 2, 2, 2)
    return v.permute(0, 4, 1, 6, 3, 5, 7, 2, 8).contiguous().view(-1)


def _pack_crg(w, rows):
    """Exception records keep the compressed BF16 format lossless."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).int() & 0xFFFF
    expo = (bits >> 7) & 0xFF
    cs = torch.cumsum(torch.bincount(expo.flatten(), minlength=256), 0)
    cover = cs[15:] - torch.cat([cs.new_zeros(1), cs[:-16]])
    lo_e = int(torch.argmax(cover))
    code = expo - lo_e
    exc = (code < 0) | (code > 15)
    code = torch.where(exc, torch.zeros_like(code), code)
    # An offset bit in each low byte lets the decoder keep windows with odd bases.
    lo = (bits & 0x7F) | ((code & 1) << 7)
    field = ((bits >> 8) & 0x80) | (code >> 1)
    order = (0, 4, 1, 3, 5, 6, 7, 2, 8)
    lo_p = lo.view(n // rows, rows // 16, 2, 8, k // 32, 4, 2, 2, 2).permute(*order).reshape(-1, 16)
    c_p = field.view(n // rows, rows // 16, 2, 8, k // 32, 4, 2, 2, 2).permute(*order).reshape(-1, 2, 4, 2).long()
    shifts = (torch.arange(4, device=w.device) * 4).view(1, 1, 4)
    fw = (c_p[..., 0] << 8) | (c_p[..., 1] << 24)
    words = (((fw >> shifts) | (fw << (32 - shifts))) & 0xFFFFFFFF).sum(-1)
    nib = (words - (words >= 2**31).long() * 2**32).to(torch.int32)
    r, c = exc.nonzero(as_tuple=True)
    d = (bits[r, c] & 0x807F) | (lo_e << 7)
    val = (bits[r, c].long() | (d.long() << 16))
    val = (val - (val >= 2**31).long() * 2**32).to(torch.int32)
    off = torch.zeros(n // rows + 1, dtype=torch.int32, device=w.device)
    off[1:] = torch.cumsum(torch.bincount(r // rows, minlength=n // rows), 0)
    blocks = torch.cat([lo_p.to(torch.uint8).view(-1, 512), nib.contiguous().view(torch.uint8).view(-1, 256)], dim=1)
    return {"blocks": blocks.contiguous(), "eoff": off,
            "eidx": (((r % rows) << 16) | c).to(torch.int32).contiguous(), "eval": val.contiguous(),
            "base": (lo_e << 7) | (lo_e << 23)}


def _pack_cmg(w):
    """Compress BF16 W losslessly into per-lane 12-bit mma A fragments plus the exact bits of out-of-window weights."""
    n, k = w.shape
    c = k // 64
    # Lane (g, q) holds rows g and g + 8 over columns 16q..16q+15 of each chunk, in A fragment order.
    v = w.view(n // 16, 2, 8, c, 4, 2, 2, 2, 2).permute(0, 3, 2, 4, 5, 6, 7, 1, 8).contiguous()
    bits = v.view(torch.int16).long() & 0xFFFF
    hexp = (bits >> 8) & 0x7F
    # The high byte's 7 exponent bits store a 3-bit offset from the base of the densest 8-value window.
    cnt = torch.cumsum(torch.bincount(hexp.flatten(), minlength=128), 0)
    base = int(torch.argmax(cnt[7:] - torch.cat([cnt.new_zeros(1), cnt[:-8]])))
    code = hexp - base
    exc = (code < 0) | (code > 7)
    c3 = code & 7
    field = ((bits >> 15) << 7) | c3
    dbits = ((((bits >> 15) << 7) | (base + c3)) << 8) | (bits & 0xFF)
    # Pair p of each 8-value fragment stores its two fields at bits 8 and 24, rotated right by 4p.
    f = field.view(-1, 4, 2)
    fw = (f[..., 0] << 8) | (f[..., 1] << 24)
    r = (torch.arange(4, device=w.device) * 4).view(1, 4)
    words = (((fw >> r) | (fw << (32 - r))) & 0xFFFFFFFF).sum(1)
    nib = (words - (words >= 2**31).long() * 2**32).to(torch.int32).view(n // 16, c, 32, 4)
    lo = (bits & 0xFF).to(torch.uint8).view(n // 16, c, 32, 2, 16)
    blocks = torch.stack([lo[:, :, :, 0], lo[:, :, :, 1], nib.view(torch.uint8).view(n // 16, c, 32, 16)], dim=2)
    idx = exc.view(-1).nonzero().flatten()
    rgi, ci, g, q, h, pp, jb, ja, e = torch.unravel_index(idx, exc.shape)
    col = ci * 64 + q * 16 + h * 8 + pp * 4 + jb * 2 + e
    # Each record keeps the exact BF16 bits of the true weight (low half) and of its decoded placeholder (high half).
    tv = bits.view(-1)[idx] | (dbits.view(-1)[idx] << 16)
    tv = (tv - (tv >= 2**31).long() * 2**32).to(torch.int32)
    key = rgi * c + ci
    order = torch.argsort(key, stable=True)
    rec = torch.stack([(((ja * 8 + g) << 16) | col)[order].to(torch.int32), tv[order]], 1)
    off = torch.zeros(n // 16 * c + 1, dtype=torch.int32, device=w.device)
    off[1:] = torch.cumsum(torch.bincount(key, minlength=n // 16 * c), 0)
    return {"wq": blocks.contiguous().view(-1), "exc": rec.contiguous(), "eoff": off, "eb": (base << 8) | (base << 24)}


def _warp_table(rec, wid, nw):
    """Sentinels mark unused slots in each warp's ordered exception table."""
    cnt = torch.bincount(wid, minlength=nw)
    ecap = max(int(cnt.max()) if wid.numel() else 0, 1)
    order = torch.argsort(wid, stable=True)
    ws = wid[order]
    slot = torch.arange(ws.numel(), device=wid.device) - (torch.cumsum(cnt, 0) - cnt)[ws]
    tab = torch.tensor([-1, 0], dtype=torch.int32, device=wid.device).repeat(nw, ecap, 1)
    tab[ws, slot] = rec[order]
    return tab.contiguous(), ecap


def _cmg_table(p, n, k, wk):
    """Each warp receives exact exponent patches for its owned weight chunks."""
    c, dev = k // 64, p["exc"].device
    key = torch.searchsorted(p["eoff"].long(), torch.arange(p["exc"].shape[0], device=dev), right=True) - 1
    starts = torch.arange(wk, device=dev) * c // wk
    wid = (key // c) * wk + torch.searchsorted(starts, key % c, right=True) - 1
    table, capacity = _warp_table(p["exc"], wid, n // 16 * wk)
    # The true weight and its placeholder differ only in the 7 high exponent bits, so one XOR mask restores it.
    values = table[..., 1].long() & 0xFFFFFFFF
    delta = ((values ^ (values >> 16)) >> 8) & 127
    compact = (table[..., 0].long() & 0xFFFFF) | (delta << 20)
    return compact.int().contiguous(), capacity


def _pack_xr(w, split, nw, kw):
    """Exact fragment patches preserve weights outside the compression window."""
    p = _pack_cmg(w)
    n, k = w.shape
    ch = k // 64
    nc = ch // split
    e, dev = p["exc"].shape[0], w.device
    tile = (torch.searchsorted(p["eoff"].long(), torch.arange(e, device=dev), right=True) - 1) // ch
    r, col = p["exc"][:, 0].long() >> 16, p["exc"][:, 0].long() & 0xFFFF
    cc = col % 64
    # The compressed layout orders each lane's values by (h, pp, jb, ja, e).
    v = ((cc >> 3) & 1) * 16 + ((cc >> 2) & 1) * 8 + ((cc >> 1) & 1) * 4 + (r >> 3) * 2 + (cc & 1)
    lane = (r & 7) * 4 + (cc >> 4)
    lc = (col // 64) % nc
    stream = (tile * split + (col // 64) // nc) * kw + lc % kw
    recx = (lc << 16) | (lane << 8) | ((v >> 1) << 1) | (v & 1)
    order = torch.argsort(stream * ch + lc, stable=True)
    stream = stream[order]
    cnt = torch.bincount(stream, minlength=n // 16 * split * kw)
    # Unused slots of each stream hold chunk 0x7FFF, which no real chunk index reaches.
    sc = max(32, (int(cnt.max()) + 31) // 32 * 32) if e else 32
    slot = torch.arange(e, device=dev) - (torch.cumsum(cnt, 0) - cnt)[stream]
    rec = torch.zeros(n // 16 * split * kw * sc, 2, dtype=torch.int64, device=dev)
    rec[:, 0] = 0x7FFF << 16
    rec[stream * sc + slot, 0] = recx[order]
    rec[stream * sc + slot, 1] = p["exc"][:, 1].long()[order] & 0xFFFF
    # Stage j of every CTA comes first, then row group, rank and row tile.
    wq = p["wq"].view(n // 16 // nw, nw, split, nc, 1536).permute(3, 0, 2, 1, 4).contiguous().view(-1)
    return {"wq": wq, "exc": rec.to(torch.int32).contiguous(), "eb": p["eb"]}


def _router_cat(w, kcx):
    """Split FP32 W into BF16 hi + lo and interleave them per kcx-column chunk so one x tile serves both."""
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    n, k = w.shape
    return torch.stack([hi.view(n, k // kcx, kcx), lo.view(n, k // kcx, kcx)], dim=2).reshape(n, 2 * k)


def _plan(layer, m):
    for plan in PLANS[layer]:
        if m <= plan[0]:
            return plan[1:]
    return ("blas", 0, 0, 0)


def _proj_prepare(weights: Weights):
    import threading
    # Set the arch list before the build threads start, because they read it for their arch flags.
    os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
    builds = [threading.Thread(target=f) for f in (_build_cl, _build_lt, _build_rg_rul)]
    for build in builds:
        build.start()
    ext = _proj_build()
    for build in builds:
        build.join()
    state = {"ext": ext, "rg_rul": _build_rg_rul(), "cl": _build_cl(), "lt_ext": _build_lt(), "packed": {},
             "dense": {k: v.contiguous() for k, v in weights.items() if k != "router"}}
    state["dense"]["router"] = weights["router"].contiguous()
    # Each cuBLASLt config is rebuilt and checked here; a shape whose config does not apply keeps the blas path.
    state["lt"], state["lt_ws"] = {}, torch.empty(LT_WORKSPACE, dtype=torch.uint8, device="cuda")
    for (layer, m), row in LT_CONFIGS.items():
        n, k = weights[layer].shape
        raw = _build_lt().lt_build(m, n, k, torch.tensor(row, dtype=torch.int64), LT_WORKSPACE)
        if raw is not None and raw.numel():
            state["lt"][(layer, m)] = raw
    for layer, plans in PLANS.items():
        for _, kind, vid, _, _ in plans:
            if kind in ("blas", "gemv"):
                continue
            if kind == "cmg":
                if ("cmg", layer) not in state["packed"]:
                    state["packed"][("cmg", layer)] = _pack_cmg(weights[layer])
                p, wk = state["packed"][("cmg", layer)], CMG_VARIANTS[vid][1]
                if ("wrec", wk) not in p:
                    p[("wrec", wk)] = _cmg_table(p, *weights[layer].shape, wk)
                continue
            if kind == "xr":
                key = ("xr", layer, *XR_VARIANTS[vid][1:])
                if key not in state["packed"]:
                    state["packed"][key] = _pack_xr(weights[layer], key[3], key[2], key[4])
                continue
            if kind == "joint":
                # The joint weight holds the pooler rows, then the router hi rows, then the router lo rows.
                hi = weights["router"].to(torch.bfloat16)
                state["packed"]["joint"] = torch.cat([weights[layer], hi, (weights["router"] - hi.float()).to(torch.bfloat16)])
                continue
            # The hilo plan reads the stacked hi and lo router rows of the unpaneled cl variant 2.
            if kind in ("cl", "hilo"):
                tm, _, _, _, panel, _ = CL_VARIANTS[vid]
                key = ("cl", layer, tm if panel else 0)
                if key not in state["packed"]:
                    w = weights[layer]
                    if layer == "router":
                        hi = w.to(torch.bfloat16)
                        w = torch.cat([hi, (w - hi.float()).to(torch.bfloat16)])
                    state["packed"][key] = (w.view(w.shape[0] // tm, tm, -1).transpose(1, 2) if panel else w).contiguous()
                continue
            if kind == "crg":
                key = ("crg", layer, 16 * CRG_VARIANTS[vid][0])
                if key not in state["packed"]:
                    state["packed"][key] = _pack_crg(weights[layer], key[2])
                continue
            rows, kcx, kcw = _geom(kind, vid)
            key = (kind, layer, rows, kcx, kcw)
            if key not in state["packed"]:
                w = _router_cat(weights[layer], kcx) if layer == "router" else weights[layer]
                state["packed"][key] = {"mma": _pack_mma, "wg": _pack_wg, "rg": _pack_rg}[kind](w.contiguous(), rows, kcw)
    if LAYER_MODE:
        # This packs router hi/lo rows as [K stage][pooler row group][RR hi + RR lo rows][stage columns + 8 pad].
        for _, kind, vid, _, _ in PLANS["pooler"]:
            if kind == "wg" and vid in FUSED_VIDS:
                rows, kcx, _ = _geom(kind, vid)
                groups = weights["pooler"].shape[0] // rows
                w = weights["router"].float()
                hi = w.to(torch.bfloat16)
                lo = (w - hi.float()).to(torch.bfloat16)
                r = torch.stack([hi.view(groups, ROUTER_RR, -1, kcx), lo.view(groups, ROUTER_RR, -1, kcx)], dim=1)
                r = r.view(groups, 2 * ROUTER_RR, -1, kcx).permute(2, 0, 1, 3)
                if WG_VARIANTS[vid][1] >= 64:
                    # The router wgmma reads [64-column chunk][8 rows][64 columns] with the 128-byte swizzle.
                    r = r.reshape(*r.shape[:3], kcx // 64, 8, 8).permute(0, 1, 3, 2, 4, 5)
                    src_chunk = torch.arange(8, device=r.device).view(1, 8) ^ torch.arange(8, device=r.device).view(8, 1)
                    r = torch.gather(r, 4, src_chunk.view(1, 1, 1, 8, 8, 1).expand(r.shape))
                else:
                    r = F.pad(r, (0, 8))
                state["packed"][("router_fused", kcx, WG_VARIANTS[vid][1] >= 64)] = r.contiguous().view(-1)
        # Each router tile has 8 hi rows and then their 8 lo rows, packed in the rg fragment order.
        if any(kind == "crg" and vid in FUSED_CRG for _, kind, vid, _, _ in PLANS["pooler"]):
            w = weights["router"].float()
            hi = w.to(torch.bfloat16)
            lo = (w - hi.float()).to(torch.bfloat16)
            tiles = torch.stack([hi.view(-1, 8, w.shape[1]), lo.view(-1, 8, w.shape[1])], dim=1).reshape(-1, w.shape[1])
            state["packed"]["router_crg"] = _pack_rg(tiles.contiguous(), 16, None)
        # Stages come first, and each holds a group's router hi rows, then its lo rows, for one 64-column chunk.
        for c in sorted({XR_VARIANTS[vid][2] for _, kind, vid, _, _ in PLANS["pooler"] if kind == "xr" and vid in FUSED_XR}):
            w = weights["router"].float()
            hi = w.to(torch.bfloat16)
            lo = (w - hi.float()).to(torch.bfloat16)
            groups, k = w.shape[0] // ROUTER_RR, w.shape[1]
            r = torch.stack([hi.view(groups, ROUTER_RR, k), lo.view(groups, ROUTER_RR, k)], dim=1)
            r = r.view(groups, 2 * ROUTER_RR, c, k // 64 // c, 64).permute(3, 0, 2, 1, 4)
            state["packed"][("router_xr", c)] = r.contiguous().view(torch.uint8).view(-1)
    torch.cuda.synchronize()
    return state


def _proj_fn(data: Inputs, state) -> torch.Tensor:
    x, cfg = data["x"].contiguous(), data["config"]
    layer, n, m = cfg["layer"], cfg["n"], x.shape[0]
    kind, vid, budget, xdepth = _plan(layer, m)
    if kind == "blas":
        if (layer, m) in state["lt"]:
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
            state["lt_ext"].lt_run(x, state["dense"][layer][:n], out, state["lt"][(layer, m)], state["lt_ws"])
            return out
        if _bf16_gemm_dispatch_impl is not None and layer != "router":
            return _bf16_gemm_dispatch_impl(x, state["dense"][layer][:n], None)
        return F.linear(x, state["dense"][layer][:n])
    if kind == "hilo":
        # One BF16 GEMM over the cl plan's stacked hi and lo router rows gives both FP32 partial products.
        acc = torch.mm(x, state["packed"][("cl", "router", 0)].t(), out_dtype=torch.float32)
        return acc[:, :n] + acc[:, n:]
    if kind == "cmg":
        p = state["packed"][("cmg", layer)]
        wrec, ecap = p[("wrec", CMG_VARIANTS[vid][1])]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        none = x.new_empty(0, dtype=torch.float32)
        state["ext"].run_cmg(vid, p["wq"], wrec, ecap, x, out, p["eb"], none, none, none)
        return out
    if kind == "xr":
        p = state["packed"][("xr", layer, *XR_VARIANTS[vid][1:])]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        state["ext"].run_xr(vid, p["wq"], p["exc"], x, out, p["eb"], budget)
        return out
    if kind == "cl":
        tm, _, _, _, panel, splits = CL_VARIANTS[vid]
        w = state["packed"][("cl", layer, tm if panel else 0)]
        out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
        if splits == 1:
            state["cl"].run_cl(vid, w, x, out, 1)
            return out
        part = torch.empty((splits, m, w.shape[0]), dtype=torch.float32, device=x.device)
        state["cl"].run_cl(vid, w, x, part, splits)
        state["cl"].splitk_sum(part, out, w.shape[0] // n)
        return out
    if kind == "crg":
        p = state["packed"][("crg", layer, 16 * CRG_VARIANTS[vid][0])]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        state["ext"].run_crg(vid, p["blocks"], p["eoff"], p["eidx"], p["eval"], p["base"], x, out, n, cfg.get("carve", 0))
        return out
    if kind == "gemv":
        out = torch.empty((m, n), dtype=state["dense"][layer].dtype, device=x.device)
        state["ext"].run_gemv(vid, state["dense"][layer], x, out, n)
        return out
    rows, kcx, kcw = _geom(kind, vid)
    out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
    wp = state["packed"][(kind, layer, rows, kcx, kcw)]
    full_rows = 256 if layer == "router" else state["dense"][layer].shape[0]
    if kind == "rg":
        if layer == "unpooler" and vid == 1:
            state["rg_rul"].run_rg_rul(vid, wp, x, out, n)
        else:
            state["ext"].run_rg(vid, wp, x, out, n)
    elif kind == "mma":
        state["ext"].run_mma(vid, wp, x, out, n, full_rows // rows, budget)
    else:
        state["ext"].run_wg(vid, wp, x, out, n, full_rows // rows, budget, xdepth)
    return out


def pooler_router_fn(x, state, h=None):
    """Return pooler output and FP32 router logits from one fused launch, or None without a fused plan."""
    x = x.contiguous()
    m = x.shape[0]
    kind, vid, budget, xdepth = _plan("pooler", m)
    if LAYER_MODE and kind == "cmg" and CMG_VARIANTS[vid][4] and m > 1:
        p, w = state["packed"][("cmg", "pooler")], state["dense"]["router"]
        wrec, ecap = p[("wrec", CMG_VARIANTS[vid][1])]
        out = torch.empty((m, 4096), dtype=torch.bfloat16, device=x.device)
        # Each 512-column part of K writes its own FP32 logits, and routing adds the parts in order.
        logits = torch.empty((x.shape[1] // 512 * m, w.shape[0]), dtype=torch.float32, device=x.device)
        state["ext"].run_cmg(vid, p["wq"], wrec, ecap, x, out, p["eb"], w, h, logits)
        return out, logits
    # At one token the separate FP32 GEMV router already overlaps the pooler, so fusion starts at two tokens.
    if LAYER_MODE and kind == "crg" and vid in FUSED_CRG and m > 1:
        p = state["packed"][("crg", "pooler", 16 * CRG_VARIANTS[vid][0])]
        out = torch.empty((m, 4096), dtype=torch.bfloat16, device=x.device)
        logits = torch.empty((m, 256), dtype=torch.float32, device=x.device)
        state["ext"].run_crgr(vid, p["blocks"], p["eoff"], p["eidx"], p["eval"], p["base"], state["packed"]["router_crg"], x,
                              out, logits, 4096)
        return out, logits
    if LAYER_MODE and kind == "xr" and vid in FUSED_XR and m > 1:
        p = state["packed"][("xr", "pooler", *XR_VARIANTS[vid][1:])]
        out = torch.empty((m, 4096), dtype=torch.bfloat16, device=x.device)
        logits = torch.empty((m, 256), dtype=torch.float32, device=x.device)
        state["ext"].run_xrr(vid, p["wq"], p["exc"], state["packed"][("router_xr", XR_VARIANTS[vid][2])], x, out, logits,
                             p["eb"], budget)
        return out, logits
    if kind == "joint":
        j = torch.empty((m, state["packed"]["joint"].shape[0]), dtype=torch.float32, device=x.device)
        state["cl"].run_joint(state["packed"]["joint"], x, j)
        # Routing and pre_expert read the router and pooler columns of the joint rows directly.
        return j[:, :4096], j
    if not (LAYER_MODE and kind == "wg" and vid in FUSED_VIDS):
        return None
    rows, kcx, kcw = _geom(kind, vid)
    out = torch.empty((m, 4096), dtype=torch.bfloat16, device=x.device)
    logits = torch.empty((m, 256), dtype=torch.float32, device=x.device)
    state["ext"].run_wgr(vid, state["packed"][(kind, "pooler", rows, kcx, kcw)],
                         state["packed"][("router_fused", kcx, WG_VARIANTS[vid][1] >= 64)], x,
                         out, logits, 4096, 4096 // rows, budget, xdepth)
    return out, logits


def _proj(state, x, layer, n=None, carve=0):
    n = n or state["proj"]["dense"][layer].shape[0]
    return _proj_fn({"x": x, "config": {"layer": layer, "n": n, "carve": carve}}, state["proj"])

ATTN_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>

#define NEG_INF (-__int_as_float(0x7f800000))

struct Params {
  const __nv_bfloat16* qkv;
  const int64_t* positions;
  const int64_t* cache_loc;
  const int* seq_lens;
  const int* page_table;
  uint8_t* kc;
  uint8_t* vc;
  const float* k_scale;
  const float* v_scale;
  const float* inv_freq;
  uint8_t* qbuf;      // Holds the prepared queries of each request and head pair in the attention kernel's shared-memory layout.
  float* part_o;
  float* part_ml;
  __nv_bfloat16* out;
  int B, L, Hq, Hkv, G, qkv_stride, pt_stride, page_shift, window, nsplit, min_chunk, qrows, qfp8;
  int cshift;         // 1 << cshift CTAs per cluster merge rows in shared memory, or -1 when the combine kernel merges.
  float qk_scale;
  int flat;
};

constexpr int DR = 8;          // Each decode warp has this many page-table ring slots.

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, int bytes) {
  unsigned s = (unsigned)__cvta_generic_to_shared(smem);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(gmem), "r"(bytes));
}
__device__ __forceinline__ void cp_async4(void* smem, const void* gmem) {
  unsigned s = (unsigned)__cvta_generic_to_shared(smem);
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

__device__ __forceinline__ void mma_f16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t e4m3x2_lo(uint32_t v) {
  uint32_t r;
  asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %1;\n cvt.rn.f16x2.e4m3x2 %0, l;\n}\n" : "=r"(r) : "r"(v));
  return r;
}
__device__ __forceinline__ uint32_t e4m3x2_hi(uint32_t v) {
  uint32_t r;
  asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %1;\n cvt.rn.f16x2.e4m3x2 %0, h;\n}\n" : "=r"(r) : "r"(v));
  return r;
}
__device__ __forceinline__ uint32_t pack_f16x2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
// Softmax uses ex2.approx.ftz, the hardware approximate exp2 instruction, and P is then rounded to FP16.
__device__ __forceinline__ float fast_exp2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float warp_sum(float v) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
// This XOR pattern on 16-byte chunks keeps the key and value fragment reads free of bank conflicts.
__device__ __forceinline__ int swz(int tok) { return (((tok ^ (tok >> 2)) & 1) << 2) | (tok & 2); }
__device__ __forceinline__ int toff(int tok, int ch) { return tok * 128 + ((ch ^ swz(tok)) << 4); }

__device__ __forceinline__ uint16_t to_e4m3x2(float a, float b) {
  return (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}

// Loads this lane's pair of gate logits for one output row.
__device__ __forceinline__ float2 load_gate(const Params& p, int b, int j, int qh, int lane) {
  size_t tok = (size_t)b * p.L + j;
  return __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(p.qkv + tok * p.qkv_stride + (p.Hq + 2 * p.Hkv) * 64 + qh * 64)[lane]);
}

// Writes rmsnorm(a) * sigmoid(gate) for one output row, where this lane holds dims 2*lane and 2*lane+1.
__device__ __forceinline__ void finalize_row(const Params& p, int b, int j, int qh, float x, float y, int lane, float2 g) {
  float inv = rsqrtf(warp_sum(x * x + y * y) / 64.f + 1e-5f);
  size_t tok = (size_t)b * p.L + j;
  float sx = __fdividef(1.f, 1.f + __expf(-g.x)), sy = __fdividef(1.f, 1.f + __expf(-g.y));
  reinterpret_cast<__nv_bfloat162*>(p.out + tok * p.Hq * 64 + qh * 64)[lane] = __floats2bfloat162_rn(x * inv * sx, y * inv * sy);
}

__device__ __forceinline__ int req_lo(const Params& p, int seq) { return p.window > 0 ? max(0, seq - p.window + 1) : 0; }

__device__ __forceinline__ int split_range(const Params& p, int seq, int split, int& cs, int& ce) {
  const int lo = req_lo(p, seq), len = seq + p.L - lo;
  int c = max((len + p.nsplit - 1) / p.nsplit, p.min_chunk);
  c = (c + 63) & ~63;
  cs = lo + split * c;
  ce = min(cs + c, seq + p.L);
  return (len + c - 1) / c;
}

constexpr int WT = 128;         // The pipelined verify kernel works on tiles of this many tokens.

__device__ __forceinline__ int flat_units(const Params& p, int seq) { return (seq + p.L - req_lo(p, seq) + WT - 1) / WT; }
constexpr int FX = 4;

__device__ __forceinline__ int flat_prefix(const Params& p, int b, int lane) {
  int s = 0;
  for (int r = lane; r < b; r += 32) s += flat_units(p, p.seq_lens[r]) + FX;
  return __reduce_add_sync(0xffffffffu, s);
}

__device__ __forceinline__ int flat_find(const Params& p, int x, int lane, int& P) {
  for (int base = 0, carry = 0;; base += 32) {
    const int r = base + lane, u = r < p.B ? flat_units(p, p.seq_lens[r]) + FX : 0;
    int inc = u;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, inc, o);
      if (lane >= o) inc += v;
    }
    const unsigned m = __ballot_sync(0xffffffffu, r < p.B && carry + inc - FX > x);
    if (m) {
      const int l = __ffs(m) - 1;
      P = carry + __shfl_sync(0xffffffffu, inc - u, l);
      return base + l;
    }
    carry += __shfl_sync(0xffffffffu, inc, 31);
    if (base + 32 >= p.B) {
      P = carry;
      return p.B;
    }
  }
}

struct Piece {
  int cs, ce, nt, u;
};
__device__ __forceinline__ Piece flat_piece(const Params& p, int seq, int P, int ua, int ue) {
  Piece q;
  const int lo = req_lo(p, seq), x0 = max(ua, P);
  q.u = flat_units(p, seq);
  q.nt = min(ue, P + q.u) - x0;
  q.cs = lo + (x0 - P) * WT;
  q.ce = min(q.cs + q.nt * WT, seq + p.L);
  q.u += FX;
  return q;
}

__device__ __forceinline__ int flat_tiles(const Params& p, int b, int P, int ua, int ue) {
  int n = 0;
  for (; P < ue; ++b) {
    const Piece q = flat_piece(p, p.seq_lens[b], P, ua, ue);
    n += max(q.nt, 0);
    P += q.u;
  }
  return n;
}

__device__ __forceinline__ void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_u32(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, int parity) {
  asm volatile("{\n .reg .pred P1;\n WAIT%=:\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n @P1 bra DONE%=;\n bra WAIT%=;\n DONE%=:\n}\n"
               :: "r"(smem_u32(bar)), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_expect(uint64_t* bar, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}
// Stores a float pair at one offset in cluster CTA rank's shared memory and counts its bytes on that mbarrier.
__device__ __forceinline__ void st_remote(const void* dst, uint64_t* bar, int rank, float x, float y) {
  asm volatile("{\n .reg .b32 a, m;\n mapa.shared::cluster.u32 a, %0, %4;\n mapa.shared::cluster.u32 m, %1, %4;\n"
               " st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [a], {%2, %3}, [m];\n}\n"
               :: "r"(smem_u32(dst)), "r"(smem_u32(bar)), "f"(x), "f"(y), "r"(rank) : "memory");
}
constexpr int RSTR = 68;       // A staged row holds 64 output sums, then its base and its probability sum.
constexpr int CMAX = 16;       // A cluster holds at most this many CTAs.

// Loads this lane's pair of one head row and applies RMSNorm and, on sliding layers, interleaved RoPE.
__device__ __forceinline__ float2 norm_rope(const Params& p, size_t tok, int head, bool norm, int lane) {
  float2 x = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(p.qkv + tok * p.qkv_stride + head * 64)[lane]);
  if (norm) {
    float inv = rsqrtf(warp_sum(x.x * x.x + x.y * x.y) / 64.f + 1e-5f);
    x.x *= inv;
    x.y *= inv;
    if (p.inv_freq) {
      float sn, cs;
      sincosf((float)p.positions[tok] * p.inv_freq[lane], &sn, &cs);
      x = make_float2(x.x * cs - x.y * sn, x.x * sn + x.y * cs);
    }
  }
  return x;
}

// Each warp writes a query row to qbuf (zero if padded) or a key/value row to the FP8 cache.
__global__ void __launch_bounds__(256) prep_kernel(Params p) {
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int lane = threadIdx.x & 31, w = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int hgs = p.Hkv / 2, qrows = p.B * hgs * 2 * p.qrows, GL = p.G * p.L;
  if (w < qrows) {
    const int i = w % p.qrows, rkh = (w / p.qrows) & 1, bh = w / (2 * p.qrows), hg = bh % hgs, b = bh / hgs;
    float2 x = make_float2(0.f, 0.f);
    if (i < GL) x = norm_rope(p, (size_t)b * p.L + i / p.G, (hg * 2 + rkh) * p.G + i % p.G, true, lane);
    if (p.qfp8) reinterpret_cast<uint16_t*>(p.qbuf + (size_t)w * 64)[lane] = to_e4m3x2(x.x, x.y);
    else reinterpret_cast<__half2*>(p.qbuf + (size_t)w * 128)[lane] = __floats2half2_rn(x.x, x.y);
    return;
  }
  const int r = w - qrows;
  if (r >= p.B * p.L * p.Hkv * 2) return;
  const bool isv = r & 1;
  const int kvh = (r >> 1) % p.Hkv;
  const size_t tok = (r >> 1) / p.Hkv;
  float2 x = norm_rope(p, tok, p.Hq + (isv ? p.Hkv : 0) + kvh, !isv, lane);
  const float sc = isv ? *p.v_scale : *p.k_scale;
  reinterpret_cast<uint16_t*>((isv ? p.vc : p.kc) + (size_t)p.cache_loc[tok] * p.Hkv * 64 + kvh * 64)[lane] = to_e4m3x2(__fdiv_rn(x.x, sc), __fdiv_rn(x.y, sc));
}

// Groups of eight lanes share rotation angles within a warp.
__global__ void __launch_bounds__(256) prep4_kernel(Params p) {
  // Triggering first lets the attention grid launch while the early loads below are in flight.
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int lane = threadIdx.x & 31, col = lane & 7;
  const int first = (blockIdx.x * 8 + (threadIdx.x >> 5)) * 4;
  const int qrows = p.B * p.Hkv * p.qrows, GL = p.G * p.L;
  // Each active warp contains four complete rows.
  if (first >= qrows + p.B * p.L * p.Hkv * 2) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    return;
  }
  const int job = first + (lane >> 3);
  const bool query = first < qrows;
  bool isv = false, valid = true;
  int head, source_head;
  size_t tok;
  if (query) {
    const int row = job % p.qrows;
    const int kv_head = (job / p.qrows) % p.Hkv;
    const int b = job / (p.qrows * p.Hkv);
    tok = (size_t)b * p.L + row / p.G;
    head = kv_head * p.G + row % p.G;
    source_head = head;
    valid = row < GL;
  } else {
    const int row = job - qrows;
    tok = row / (2 * p.Hkv);
    head = row % p.Hkv;
    isv = (row / p.Hkv) & 1;
    source_head = p.Hq + (isv ? p.Hkv : 0) + head;
  }
  const bool normalize = query || !isv;
  const unsigned normalizers = __ballot_sync(0xffffffffu, normalize && valid);
  const bool rotate = p.inv_freq && normalizers;
  // Layer inputs and RoPE angles come from no kernel in this call, so they load before the wait.
  const int64_t position = rotate ? p.positions[tok] : 0;
  const float frequency = rotate ? p.inv_freq[lane] : 0.f;
  const int64_t slot = query ? 0 : p.cache_loc[tok];
  const float scale = query ? 1.f : (isv ? *p.v_scale : *p.k_scale);
  float sn = 0.f, cs = 1.f;
  if (rotate) sincosf((float)position * frequency, &sn, &cs);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  uint4 raw = make_uint4(0, 0, 0, 0);
  if (valid) raw = reinterpret_cast<const uint4*>(p.qkv + tok * p.qkv_stride + source_head * 64)[col];
  const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
  float2 x[4];
  float sum = 0.f;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    x[i] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&words[i]));
    sum += x[i].x * x[i].x + x[i].y * x[i].y;
  }
  // Eight lanes sum each 64-value row without a block barrier.
  #pragma unroll
  for (int offset = 4; offset > 0; offset >>= 1)
    sum += __shfl_xor_sync(0xffffffffu, sum, offset, 8);
  const float inv = normalize ? rsqrtf(sum / 64.f + 1e-5f) : 1.f;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    x[i].x *= inv;
    x[i].y *= inv;
  }
  if (rotate) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      // Value rows join these shuffles to preserve the full warp mask.
      const float sine = __shfl_sync(0xffffffffu, sn, 4 * col + i);
      const float cosine = __shfl_sync(0xffffffffu, cs, 4 * col + i);
      if (normalize)
        x[i] = make_float2(x[i].x * cosine - x[i].y * sine, x[i].x * sine + x[i].y * cosine);
    }
  }
  if (query) {
    if (p.qfp8) {
      uint32_t codes[4];
      #pragma unroll
      for (int i = 0; i < 4; ++i) codes[i] = to_e4m3x2(x[i].x, x[i].y);
      reinterpret_cast<uint2*>(p.qbuf + (size_t)job * 64)[col] =
          make_uint2(codes[0] | (codes[1] << 16), codes[2] | (codes[3] << 16));
    } else {
      reinterpret_cast<uint4*>(p.qbuf + (size_t)job * 128)[col] =
          make_uint4(pack_f16x2(x[0].x, x[0].y), pack_f16x2(x[1].x, x[1].y),
                     pack_f16x2(x[2].x, x[2].y), pack_f16x2(x[3].x, x[3].y));
    }
  } else {
    uint32_t codes[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
      codes[i] = to_e4m3x2(__fdiv_rn(x[i].x, scale), __fdiv_rn(x[i].y, scale));
    uint8_t* dst = (isv ? p.vc : p.kc) + (size_t)slot * p.Hkv * 64 + head * 64;
    reinterpret_cast<uint2*>(dst)[col] =
        make_uint2(codes[0] | (codes[1] << 16), codes[2] | (codes[3] << 16));
  }
}

__device__ __forceinline__ uint32_t movtrans(uint32_t x) {
  uint32_t y;
  asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(y) : "r"(x));
  return y;
}

// The decode path serves at most 16 query columns per KV head, and each warp runs a private cp.async pipeline.
template <int NN, int DW, int DD, bool PS1, int HEADS = 2, bool FUSED = false, int CLUSTER_SHIFT = -1>
__global__ void __launch_bounds__(DW * 32) dec_kernel(Params p) {
  constexpr int NC = NN * 8;
  constexpr int WST = 2 * 16 * 128;   // A warp stage holds 16 tokens of K, then their V.
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* sKV = smem;                                            // The layout is [DW][DD][WST].
  __half* sQ = reinterpret_cast<__half*>(sKV + DW * DD * WST);    // The layout is [2][NC][64].
  int* sPT = reinterpret_cast<int*>(sQ + 2 * NC * 64);           // The layout is [DW][DR][16].

  if constexpr (!FUSED) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int split = blockIdx.x, b = blockIdx.y, hg = blockIdx.z;
  const int L = p.L, G = p.G, GL = G * L, RR = 2 * GL;
  // The length read starts the dependent read chain, so it goes first.
  const int seq = p.seq_lens[b];
  uint32_t rawq[8], rawk = 0, rawv = 0;
  int64_t rawpos = 0;
  float rawfreq = 0.f;
  if constexpr (FUSED) {
    // Positions and RoPE frequencies do not come from a kernel, so they load before the wait.
    if (p.inv_freq) {
      rawpos = reinterpret_cast<const volatile int64_t*>(p.positions)[b];
      rawfreq = reinterpret_cast<const volatile float*>(p.inv_freq)[lane];
    }
  }
  // The lane fields select a new cache chunk for the first step.
  const bool early = L <= 2;
  const int nj = lane >> 4, nisv = (lane >> 3) & 1, nch = lane & 7;
  const int64_t nl = FUSED ? p.cache_loc[b] : early && nj < L ? p.cache_loc[(size_t)b * L + nj] : 0;
  const float kscale = *p.k_scale, vsc = *p.v_scale;
  if constexpr (CLUSTER_SHIFT >= 0) {
    p.cshift = CLUSTER_SHIFT;
  }
  const int cs2 = p.cshift < 0 ? 0 : p.cshift, C = 1 << cs2, rank = p.cshift < 0 ? 0 : split;
  float2 gate = make_float2(0.f, 0.f);
  const int* pt = p.page_table + (size_t)b * p.pt_stride;
  const int sh = PS1 ? 0 : p.page_shift, pmask = (1 << sh) - 1;
  int cs, ce;
  {
    const int lo = req_lo(p, seq), len = seq + L - lo;
    // A cluster has a power-of-two split count, so a shift replaces the division.
    int c = max(p.cshift >= 0 ? (len + C - 1) >> cs2 : (len + p.nsplit - 1) / p.nsplit, p.min_chunk);
    c = (c + 63) & ~63;
    cs = lo + split * c;
    ce = min(cs + c, seq + L);
  }
  const bool idle = cs >= seq + L;
  const int nsteps = idle ? 0 : (ce - cs + 15) >> 4;
  const int mysteps = nsteps > warp ? (nsteps - warp + DW - 1) / DW : 0;
  const bool freshwarp = FUSED && seq >= cs && seq < ce && (((seq - cs) >> 4) % DW) == warp;
  uint16_t freshk = 0, freshv = 0;
  int ptv[DD - 1];
  #pragma unroll
  for (int k = 0; k < DD - 1; ++k) {
    const int pos = cs + (warp + k * DW) * 16 + (lane & 15);
    ptv[k] = (lane < 16 && k < mysteps && pos < ce) ? pt[pos >> sh] : 0;
  }
  if (idle && p.cshift < 0) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if constexpr (FUSED) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    return;
  }
  // The mbarrier after the staged rows completes when every cluster CTA stores this CTA's owned rows.
  uint64_t* mbar = reinterpret_cast<uint64_t*>(sPT + DW * DR * 16 + 2 * NC * RSTR);
  auto cluster_setup = [&]() {
    if (p.cshift >= 0) {
      if (tid == 0) {
        int owned = 0;
        for (int prow = rank; prow < HEADS * NC; prow += C) owned += prow % NC < GL;
        mbar_init(mbar, 1);
        mbar_expect(mbar, owned * C * 66 * 4);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
      }
      cluster_arrive_relaxed();
    }
  };
  // One-head kernels prepare the cluster before copies, and two-head kernels prepare it after copies.
  if constexpr (HEADS == 1) cluster_setup();
  // A split covered by one CTA outside a cluster finalizes its rows itself.
  const bool local = p.cshift >= 0 || (cs == req_lo(p, seq) && ce == seq + L);

  // A compile-time page size of 1 removes the page shift and mask from every row address.
  const unsigned rowB = p.Hkv * 64;
  const int hoff = hg * HEADS * 64;
  const int g = lane >> 2, t = lane & 3;
  const float qk = p.qk_scale * kscale;
  uint8_t* wKV = sKV + warp * DD * WST;
  int* wPT = sPT + warp * DR * 16;
  {
    const int npos = seq + nj;
    const bool nmine = early && nj < L && nch < HEADS * 4 && npos >= cs && npos < ce && ((npos - cs) >> 4) == warp;
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if constexpr (FUSED) {
      // The qkv projection writes these rows, so the fused path reads them only after the wait.
      const __nv_bfloat16* in = p.qkv + (size_t)b * p.qkv_stride;
      const __nv_bfloat16* q = in + (hg * G + (lane >> 2)) * 64 + (lane & 3) * 16;
      asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%8];\n"
                   "ld.global.v4.u32 {%4, %5, %6, %7}, [%8+16];\n"
                   : "=r"(rawq[0]), "=r"(rawq[1]), "=r"(rawq[2]), "=r"(rawq[3]),
                     "=r"(rawq[4]), "=r"(rawq[5]), "=r"(rawq[6]), "=r"(rawq[7]) : "l"(q));
      rawk = reinterpret_cast<const volatile uint32_t*>(in + (p.Hq + hg) * 64)[lane];
      rawv = reinterpret_cast<const volatile uint32_t*>(in + (p.Hq + p.Hkv + hg) * 64)[lane];
    }

    // Page ids of the first DD - 1 steps stay in registers, and later steps read them from the ring.
    auto issue = [&](int i, int pid) {
      const int p0 = cs + (warp + i * DW) * 16;
      uint8_t* dk = wKV + (i % DD) * WST;
      uint8_t* dv = dk + 16 * 128;
      int myrow = lane < 16 && p0 + lane < ce ? (pid << sh) + ((p0 + lane) & pmask) : 0;
      constexpr int CHUNKS = HEADS * 4;
      #pragma unroll
      for (int u = 0; u < HEADS * 2; ++u) {
        const int tok = (32 / CHUNKS) * u + lane / CHUNKS, ch = lane & (CHUNKS - 1), pos = p0 + tok;
        const unsigned row = __shfl_sync(0xffffffffu, myrow, tok);
        const int bytes = pos < ce ? 16 : 0;
        const size_t off = (size_t)row * rowB + hoff + ch * 16;
        // Later steps read new cache rows after griddepcontrol.wait confirms preparation.
        if ((FUSED ? pos < seq : !early || i > 0 || pos < seq) || pos >= ce) {
          cp_async16(dk + toff(tok, ch), p.kc + off, bytes);
          cp_async16(dv + toff(tok, ch), p.vc + off, bytes);
        }
      }
    };
    auto issue_pt = [&](int i) {
      int pos = cs + (warp + i * DW) * 16 + lane;
      if (lane < 16 && i < mysteps && pos < ce) cp_async4(wPT + (i % DR) * 16 + lane, pt + (pos >> sh));
    };
    // Only the first step loads before the queries, so the query reads do not wait behind later steps.
    if (mysteps > 0) issue(0, ptv[0]);
    issue_pt(DD - 1);
    cp_commit();
    // Cache reads start before output weight copies to reduce delays in the fused path.
    if constexpr (FUSED) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    if constexpr (HEADS != 1) cluster_setup();
    // The gate comes from the qkv projection, so each warp reads its first row's gate after the wait.
    if (local) {
      const int prow = p.cshift >= 0 ? rank + C * warp : warp, col = prow % NC;
      if (prow < HEADS * NC && col < GL) gate = load_gate(p, b, col / G, (hg * HEADS + prow / NC) * G + col % G, lane);
    }
    uint32_t qb[HEADS][NN][8];
    if constexpr (FUSED) {
      float2 q[8];
      float qs = 0.f;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        q[i] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rawq[i]));
        qs += q[i].x * q[i].x + q[i].y * q[i].y;
      }
      qs += __shfl_xor_sync(0xffffffffu, qs, 1);
      qs += __shfl_xor_sync(0xffffffffu, qs, 2);
      const float qi = rsqrtf(qs / 64.f + 1e-5f);
      float sn = 0.f, co = 1.f;
      if (p.inv_freq) sincosf((float)rawpos * rawfreq, &sn, &co);
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float si = __shfl_sync(0xffffffffu, sn, 8 * t + i);
        const float ci = __shfl_sync(0xffffffffu, co, 8 * t + i);
        const float x = q[i].x * qi, y = q[i].y * qi;
        qb[0][0][i] = pack_f16x2(x * ci - y * si, x * si + y * ci);
      }
      if (freshwarp) {
        float2 k = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rawk));
        const float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rawv));
        const float ki = rsqrtf(warp_sum(k.x * k.x + k.y * k.y) / 64.f + 1e-5f);
        const float x = k.x * ki, y = k.y * ki;
        k = make_float2(x * co - y * sn, x * sn + y * co);
        freshk = to_e4m3x2(__fdiv_rn(k.x, kscale), __fdiv_rn(k.y, kscale));
        freshv = to_e4m3x2(__fdiv_rn(v.x, vsc), __fdiv_rn(v.y, vsc));
        reinterpret_cast<uint16_t*>(p.kc + (size_t)nl * rowB + hoff)[lane] = freshk;
        reinterpret_cast<uint16_t*>(p.vc + (size_t)nl * rowB + hoff)[lane] = freshv;
      }
    } else {
      // Each lane reads its query fragments from the prep kernel's buffer, with no shared-memory pass or CTA barrier.
      const uint4* qg = reinterpret_cast<const uint4*>(p.qbuf + ((size_t)b * p.Hkv + hg * HEADS) * NC * 128);
      #pragma unroll
      for (int kh = 0; kh < HEADS; ++kh)
        #pragma unroll
        for (int nn = 0; nn < NN; ++nn) {
          const uint4* q0 = qg + (kh * NC + nn * 8 + g) * 8 + 2 * t;
          uint4 a = q0[0], c = q0[1];
          qb[kh][nn][0] = a.x; qb[kh][nn][1] = a.y; qb[kh][nn][2] = a.z; qb[kh][nn][3] = a.w;
          qb[kh][nn][4] = c.x; qb[kh][nn][5] = c.y; qb[kh][nn][6] = c.z; qb[kh][nn][7] = c.w;
        }
    }
    #pragma unroll
    for (int k = 1; k < DD - 1; ++k) {
      if (k < mysteps) issue(k, ptv[k]);
      issue_pt(k + DD - 1);
      cp_commit();
    }
    // The patch does not overwrite pending copies because the first step skips new rows.
    if constexpr (!FUSED) {
      if (nmine) {
        const uint4 nrow = *reinterpret_cast<const uint4*>((nisv ? p.vc : p.kc) + (size_t)nl * rowB + hoff + nch * 16);
        *reinterpret_cast<uint4*>(wKV + nisv * 16 * 128 + toff(npos - (cs + warp * 16), nch)) = nrow;
      }
    }
    auto patch_fresh = [&](int i) {
      if constexpr (FUSED) {
        if (freshwarp && ((seq - cs) >> 4) / DW == i) {
          uint8_t* dst = wKV + (i % DD) * WST;
          reinterpret_cast<uint16_t*>(dst + toff((seq - cs) & 15, lane >> 3))[lane & 7] = freshk;
          reinterpret_cast<uint16_t*>(dst + 16 * 128 + toff((seq - cs) & 15, lane >> 3))[lane & 7] = freshv;
        }
      }
    };
    patch_fresh(0);
    #pragma unroll
    for (int i = 1; i < DD - 1; ++i) patch_fresh(i);
    const int mask_lo = p.window > 0 ? max(0, seq + L - p.window) : 0;
    const int mask_hi = min(seq, ce - 1);

    float o[HEADS][4][NN][4];
    float base[HEADS][NN][2], l[HEADS][NN][2];
    #pragma unroll
    for (int kh = 0; kh < HEADS; ++kh)
      #pragma unroll
      for (int nn = 0; nn < NN; ++nn) {
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) o[kh][mi][nn][0] = o[kh][mi][nn][1] = o[kh][mi][nn][2] = o[kh][mi][nn][3] = 0.f;
        base[kh][nn][0] = base[kh][nn][1] = -1e30f;
        l[kh][nn][0] = l[kh][nn][1] = 0.f;
      }

    for (int i = 0; i < mysteps; ++i) {
      cp_wait<DD - 2>();
      __syncwarp();
      if (i + DD - 1 < mysteps) {
        issue(i + DD - 1, wPT[((i + DD - 1) % DR) * 16 + (lane & 15)]);
        patch_fresh(i + DD - 1);
      }
      issue_pt(i + 2 * DD - 2);
      cp_commit();
      const uint8_t* tK = wKV + (i % DD) * WST;
      const uint8_t* tV = tK + 16 * 128;
      const int p0 = cs + (warp + i * DW) * 16;

      float s[HEADS][NN][4];
      #pragma unroll
      for (int kh = 0; kh < HEADS; ++kh) {
        uint4 ka = *reinterpret_cast<const uint4*>(tK + toff(g, kh * 4 + t));
        uint4 kb = *reinterpret_cast<const uint4*>(tK + toff(g + 8, kh * 4 + t));
        uint32_t wa[4] = {ka.x, ka.y, ka.z, ka.w}, wb[4] = {kb.x, kb.y, kb.z, kb.w};
        #pragma unroll
        for (int nn = 0; nn < NN; ++nn) s[kh][nn][0] = s[kh][nn][1] = s[kh][nn][2] = s[kh][nn][3] = 0.f;
        #pragma unroll
        for (int s4 = 0; s4 < 4; ++s4) {
          uint32_t a[4] = {e4m3x2_lo(wa[s4]), e4m3x2_lo(wb[s4]), e4m3x2_hi(wa[s4]), e4m3x2_hi(wb[s4])};
          #pragma unroll
          for (int nn = 0; nn < NN; ++nn) mma_f16(s[kh][nn], a, qb[kh][nn][2 * s4], qb[kh][nn][2 * s4 + 1]);
        }
      }
      if (p0 < mask_lo || p0 + 15 > mask_hi) {
        #pragma unroll
        for (int kh = 0; kh < HEADS; ++kh)
          #pragma unroll
          for (int nn = 0; nn < NN; ++nn)
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
              int pos = p0 + g + (e >> 1) * 8;
              int j = (nn * 8 + 2 * t + (e & 1)) / G;
              bool ok = pos < ce && pos <= seq + j && (p.window <= 0 || pos > seq + j - p.window);
              if (!ok) s[kh][nn][e] = NEG_INF;
            }
      }
      // Rebase a column only when its scores exceed the base by 2^14, which keeps FP16 probabilities below 2^14.
      bool grow = false;
      #pragma unroll
      for (int kh = 0; kh < HEADS; ++kh)
        #pragma unroll
        for (int nn = 0; nn < NN; ++nn)
          #pragma unroll
          for (int e = 0; e < 2; ++e) grow |= fmaxf(s[kh][nn][e], s[kh][nn][e + 2]) * qk > base[kh][nn][e] + 14.f;
      if (__any_sync(0xffffffffu, grow)) {
        #pragma unroll
        for (int kh = 0; kh < HEADS; ++kh)
          #pragma unroll
          for (int nn = 0; nn < NN; ++nn)
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
              float mx = fmaxf(s[kh][nn][e], s[kh][nn][e + 2]);
              mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
              mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
              mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
              float nb = fmaxf(base[kh][nn][e], mx * qk);
              float alpha = fast_exp2(base[kh][nn][e] - nb);
              base[kh][nn][e] = nb;
              l[kh][nn][e] *= alpha;
              #pragma unroll
              for (int mi = 0; mi < 4; ++mi) {
                o[kh][mi][nn][e] *= alpha;
                o[kh][mi][nn][e + 2] *= alpha;
              }
            }
      }
      #pragma unroll
      for (int kh = 0; kh < HEADS; ++kh) {
        uint32_t pb[NN][2];
        #pragma unroll
        for (int nn = 0; nn < NN; ++nn) {
          float e0 = fast_exp2(fmaf(s[kh][nn][0], qk, -base[kh][nn][0]));
          float e1 = fast_exp2(fmaf(s[kh][nn][1], qk, -base[kh][nn][1]));
          float e2 = fast_exp2(fmaf(s[kh][nn][2], qk, -base[kh][nn][0]));
          float e3 = fast_exp2(fmaf(s[kh][nn][3], qk, -base[kh][nn][1]));
          l[kh][nn][0] += e0 + e2;
          l[kh][nn][1] += e1 + e3;
          pb[nn][0] = movtrans(pack_f16x2(e0, e1));
          pb[nn][1] = movtrans(pack_f16x2(e2, e3));
        }
        const int ch = kh * 4 + (g >> 1), sub = (g & 1) * 8;
        uint2 v0 = *reinterpret_cast<const uint2*>(tV + toff(2 * t, ch) + sub);
        uint2 v1 = *reinterpret_cast<const uint2*>(tV + toff(2 * t + 1, ch) + sub);
        uint2 v2 = *reinterpret_cast<const uint2*>(tV + toff(2 * t + 8, ch) + sub);
        uint2 v3 = *reinterpret_cast<const uint2*>(tV + toff(2 * t + 9, ch) + sub);
        uint32_t lo_pairs[4] = {__byte_perm(v0.x, v1.x, 0x5140), __byte_perm(v0.x, v1.x, 0x7362),
                                __byte_perm(v0.y, v1.y, 0x5140), __byte_perm(v0.y, v1.y, 0x7362)};
        uint32_t hi_pairs[4] = {__byte_perm(v2.x, v3.x, 0x5140), __byte_perm(v2.x, v3.x, 0x7362),
                                __byte_perm(v2.y, v3.y, 0x5140), __byte_perm(v2.y, v3.y, 0x7362)};
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          uint32_t a[4] = {e4m3x2_lo(lo_pairs[mi]), e4m3x2_hi(lo_pairs[mi]), e4m3x2_lo(hi_pairs[mi]), e4m3x2_hi(hi_pairs[mi])};
          #pragma unroll
          for (int nn = 0; nn < NN; ++nn) mma_f16(o[kh][mi][nn], a, pb[nn][0], pb[nn][1]);
        }
      }
    }

    cp_wait<0>();
    __syncthreads();
    float* red = reinterpret_cast<float*>(smem);     // The layout is [DW][HEADS][NC][64].
    float* redml = red + DW * HEADS * NC * 64;       // The layout is [DW][HEADS][NC][2].
    #pragma unroll
    for (int kh = 0; kh < HEADS; ++kh)
      #pragma unroll
      for (int nn = 0; nn < NN; ++nn)
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          float ls = l[kh][nn][e];
          ls += __shfl_xor_sync(0xffffffffu, ls, 4);
          ls += __shfl_xor_sync(0xffffffffu, ls, 8);
          ls += __shfl_xor_sync(0xffffffffu, ls, 16);
          int r = (warp * HEADS + kh) * NC + nn * 8 + 2 * t + e;
          if (g == 0) {
            redml[r * 2] = ls > 0.f ? base[kh][nn][e] : NEG_INF;
            redml[r * 2 + 1] = ls;
          }
          // Swizzling dim pairs by t = (r >> 1) & 3 makes a half-warp's 8-byte stores hit 32 distinct banks.
          #pragma unroll
          for (int mi = 0; mi < 4; ++mi) reinterpret_cast<float2*>(red + r * 64)[4 * g + (mi ^ t)] = make_float2(o[kh][mi][nn][e], o[kh][mi][nn][e + 2]);
        }
    __syncthreads();

    // Every thread merges dim pairs of padded rows prow = kh * NC + col across the warps.
    float* buf = reinterpret_cast<float*>(sPT + DW * DR * 16);  // This buffer stages each owner's partial rows across cluster slots.
    if (p.cshift >= 0) cluster_wait();
    for (int c = tid; c < HEADS * NC * 32; c += DW * 32) {
      const int prow = c >> 5, dp = c & 31, rkh = prow / NC, col = prow % NC;
      if (col >= GL) continue;
      float M = NEG_INF;
      #pragma unroll
      for (int u = 0; u < DW; ++u) M = fmaxf(M, redml[((u * HEADS + rkh) * NC + col) * 2]);
      const float bm = M == NEG_INF ? 0.f : M;
      float lsum = 0.f, ox = 0.f, oy = 0.f;
      #pragma unroll
      for (int u = 0; u < DW; ++u) {
        const int r = (u * HEADS + rkh) * NC + col;
        const float f = fast_exp2(redml[r * 2] - bm);
        const float2 v = reinterpret_cast<const float2*>(red + r * 64)[dp ^ ((r >> 1) & 3)];
        lsum += f * redml[r * 2 + 1];
        ox += f * v.x;
        oy += f * v.y;
      }
      if (local) {
        // The row goes to slot rank of its owner CTA prow % C.
        float* dst = buf + (((prow >> cs2) << cs2) + rank) * RSTR;
        if (p.cshift > 0) {
          st_remote(dst + 2 * dp, mbar, prow & (C - 1), ox, oy);
          if (dp == 0) st_remote(dst + 64, mbar, prow & (C - 1), M, lsum);
        } else {
          reinterpret_cast<float2*>(dst)[dp] = make_float2(ox, oy);
          if (dp == 0) reinterpret_cast<float2*>(dst + 64)[0] = make_float2(M, lsum);
        }
      } else {
        const int pair = HEADS == 1 ? hg / 2 : hg, part_head = HEADS == 1 ? hg & 1 : rkh;
        const size_t grow = (((size_t)b * (p.Hkv / 2) + pair) * p.nsplit + split) * RR + part_head * GL + col;
        reinterpret_cast<float2*>(p.part_o + grow * 64)[dp] = make_float2(ox, oy);
        if (dp == 0) reinterpret_cast<float2*>(p.part_ml)[grow] = make_float2(M, lsum);
      }
    }
    if (!local) return;
    // The mbarrier wait keeps each target block alive until all incoming stores finish.
    if (p.cshift > 0) mbar_wait(mbar, 0);
    else __syncthreads();
    // Each warp finalizes owned rows rank + C * k from the C staged slots.
    for (int k = warp; (rank + C * k) < HEADS * NC; k += DW) {
      const int prow = rank + C * k, rkh = prow / NC, col = prow % NC;
      if (col >= GL) continue;
      const float* slots = buf + k * C * RSTR;
      // The compiler unrolls the slots to the cluster limit so that their loads overlap.
      float2 ml[CMAX], v[CMAX];
      float M = NEG_INF;
      #pragma unroll
      for (int c = 0; c < CMAX; ++c)
        if (c < C) {
          ml[c] = *reinterpret_cast<const float2*>(slots + c * RSTR + 64);
          v[c] = reinterpret_cast<const float2*>(slots + c * RSTR)[lane];
          M = fmaxf(M, ml[c].x);
        }
      const float bm = M == NEG_INF ? 0.f : M;
      float lsum = 0.f, ox = 0.f, oy = 0.f;
      #pragma unroll
      for (int c = 0; c < CMAX; ++c)
        if (c < C) {
          const float f = fast_exp2(ml[c].x - bm);
          lsum += f * ml[c].y;
          ox += f * v[c].x;
          oy += f * v[c].y;
        }
      const float sc = __fdividef(vsc, lsum);
      const int j = col / G, qh = (hg * HEADS + rkh) * G + col % G;
      finalize_row(p, b, j, qh, ox * sc, oy * sc, lane, k == warp ? gate : load_gate(p, b, j, qh, lane));
    }
  }
}

// The combine kernel uses enough warps per output row that each warp loads at most 32 partials per round.
__host__ __device__ __forceinline__ int combine_warps(int nsplit) { return nsplit <= 32 ? 1 : nsplit <= 64 ? 2 : nsplit <= 128 ? 4 : 8; }

template <bool FLAT = false, int S = 32, bool ONE = false>
__global__ void __launch_bounds__(256, S == 8 ? 4 : 1) combine_kernel(Params p) {
  // One sliding sequence of 8 tokens triggers staged o before any load, so its weight copies start earlier.
  if (p.B == 1 && p.L == 8 && p.window > 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  __shared__ float sM[8], sL[8];
  __shared__ __align__(16) float sO[8][64];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int W = ONE ? 2 : combine_warps(p.nsplit), sub = warp % W;
  const int GL = p.G * p.L, RR = 2 * GL, hgs = p.Hkv / 2;
  const int gw = blockIdx.x * (8 / W) + warp / W;
  const bool live = gw < p.B * hgs * RR;
  const int row = gw % RR, bh = gw / RR, hg = bh % hgs, b = live ? bh / hgs : 0;
  int n, slot0 = 0;
  if constexpr (FLAT) {
    const int U = flat_prefix(p, p.B, lane), N = min(p.flat, U), P = flat_prefix(p, b, lane);
    const int first = ((P + 1) * N - 1) / U;
    n = ((P + flat_units(p, p.seq_lens[b])) * N - 1) / U - first + 1;
    slot0 = hg * (p.flat + p.B - 1) + first + b;
  } else {
    int cs, ce;
    n = split_range(p, p.seq_lens[b], 0, cs, ce);
  }
  // With one token, staged o copies its weights during attention.
  if (p.B * p.L == 1) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (p.B * p.L > 8 && p.B * p.L <= 32) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (!FLAT && n == 1) return;
  const int rkh = row / GL, ri = row % GL;
  const int qh = (hg * 2 + rkh) * p.G + ri % p.G;
  const float2 gate = live ? load_gate(p, b, ri / p.G, qh, lane) : make_float2(0.f, 0.f);
  // The input value scale loads early to shorten output scaling.
  const float vsc = *p.v_scale;
  asm volatile("griddepcontrol.wait;" ::: "memory");
  float M = NEG_INF, lsum = 0.f, ox = 0.f, oy = 0.f;
  for (int base = sub * S; live && base < n; base += W * S) {
    const size_t prow0 = ((size_t)(FLAT ? slot0 : bh * p.nsplit) + base) * RR + row;
    float2 v[S];
    #pragma unroll
    for (int s = 0; s < S; ++s)
      v[s] = base + s < n ? reinterpret_cast<const float2*>(p.part_o + (prow0 + (size_t)s * RR) * 64)[lane] : make_float2(0.f, 0.f);
    float2 ml = (S == 32 || lane < S) && base + lane < n ? reinterpret_cast<const float2*>(p.part_ml)[prow0 + (size_t)lane * RR] : make_float2(NEG_INF, 0.f);
    float nm = fmaxf(M, warp_max(ml.x));
    float bm = nm == NEG_INF ? 0.f : nm;
    float keep = fast_exp2(M - bm);
    float f = fast_exp2(ml.x - bm);
    lsum = lsum * keep + warp_sum(f * ml.y);
    ox *= keep;
    oy *= keep;
    #pragma unroll
    for (int s = 0; s < S; ++s) {
      float fs = __shfl_sync(0xffffffffu, f, s);
      ox += fs * v[s].x;
      oy += fs * v[s].y;
    }
    M = nm;
  }
  // At 2 to 8 tokens, the dead partial rows leave L2 without a write-back (RQ-IG-1).
  __syncwarp();
  for (int base = sub * S; live && lane < 2 && p.B * p.L > 1 && p.B * p.L <= 8 && base < n; base += W * S) {
    const size_t prow0 = ((size_t)(FLAT ? slot0 : bh * p.nsplit) + base) * RR + row;
    for (int s = 0; s < S && base + s < n; ++s)
      asm volatile("discard.global.L2 [%0], 128;" :: "l"(p.part_o + (prow0 + (size_t)s * RR) * 64 + lane * 32) : "memory");
  }
  if (W > 1) {
    if (lane == 0) {
      sM[warp] = M;
      sL[warp] = lsum;
    }
    reinterpret_cast<float2*>(sO[warp])[lane] = make_float2(ox, oy);
    __syncthreads();
    if (sub != 0) return;
    // The unrolled loops issue all partial reads together.
    float m[8], ls[8];
    float2 vo[8];
    float Mt = NEG_INF;
    #pragma unroll
    for (int u = 0; u < 8; ++u)
      if (u < W) {
        m[u] = sM[warp + u];
        ls[u] = sL[warp + u];
        vo[u] = reinterpret_cast<const float2*>(sO[warp + u])[lane];
        Mt = fmaxf(Mt, m[u]);
      }
    lsum = ox = oy = 0.f;
    #pragma unroll
    for (int u = 0; u < 8; ++u)
      if (u < W) {
        const float f = m[u] == NEG_INF ? 0.f : fast_exp2(m[u] - Mt);
        lsum += f * ls[u];
        ox += f * vo[u].x;
        oy += f * vo[u].y;
      }
  }
  if (!live) return;
  float sc = __fdividef(vsc, lsum);
  finalize_row(p, b, ri / p.G, qh, ox * sc, oy * sc, lane, gate);
}

__device__ __forceinline__ uint64_t smem_desc(const void* ptr, int lbo, int sbo, int layout = 1) {
  uint32_t addr = (uint32_t)__cvta_generic_to_shared(ptr);
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) |
         ((uint64_t)((sbo >> 4) & 0x3FFF) << 32) | ((uint64_t)layout << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
// Pins accumulator registers after a wgmma wait so the compiler cannot read them before the asynchronous MMA finishes.
__device__ __forceinline__ void fence_regs(float* r) {
  #pragma unroll
  for (int i = 0; i < 32; ++i) asm volatile("" : "+f"(r[i])::"memory");
}
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
// Computes S (64 rows x 64 keys) from shared memory, overwriting the accumulator with the first K slice.
template <bool FIRST>
__device__ __forceinline__ void wgmma_qk_ss(float* d, uint64_t qdesc, uint64_t kdesc) {
  if constexpr (FIRST)
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, 0, 1, 1;\n"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]) : "l"(qdesc), "l"(kdesc));
  else
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, 1, 1, 1;\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "l"(qdesc), "l"(kdesc));
}
// Accumulates O (64 rows x 64 dims) with P (registers, 16 keys) x V (FP16, dims contiguous in shared memory).
__device__ __forceinline__ void wgmma_pv(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

// Verify tiles hold 64 tokens, and VTB is the byte size of one FP8 tile for two heads.
constexpr int VT = 64, VTB = VT * 128;

__device__ __forceinline__ int sw128(int row, int ch) { return row * 128 + ((ch ^ (row & 7)) << 4); }

__device__ __forceinline__ float2 h2f(uint32_t a) { return __half22float2(*reinterpret_cast<__half2*>(&a)); }

__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void cp_async_arrive(uint64_t* bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void named_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }

constexpr int XS = 4;           // The batched verify kernel keeps this many tiles in its ring.
constexpr int XT = 256;         // The batched verify kernel runs one warpgroup per KV head.

// The batched verify path runs two CTAs per SM and one wgmma warpgroup per KV head.
template <bool PS1>
__device__ __forceinline__ void ver_body(const Params& p, uint8_t* smem) {
  uint8_t* sK = smem;                       // This buffer holds FP8 keys as [XS][VT][128] with the 128-byte swizzle.
  uint8_t* sV = sK + XS * VTB;              // This buffer holds FP8 values as [XS][VT][128] with the 128-byte swizzle.
  uint8_t* sVh = sV + XS * VTB;             // This buffer holds FP16 values as [2 heads][2 buffers][8 dim blocks][VT][8] in the unswizzled wgmma layout.
  uint8_t* sQ = sVh + 4 * VTB;              // This buffer holds FP8 queries as [2][64][64].
  uint64_t* full = reinterpret_cast<uint64_t*>(sQ + 2 * 64 * 64);
  uint64_t* empty = full + XS;

  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int split = blockIdx.x, b = blockIdx.y, hg = blockIdx.z;
  const int L = p.L, G = p.G, GL = G * L, RR = 2 * GL;
  const int seq = p.seq_lens[b];
  int cs, ce;
  const int active = split_range(p, seq, split, cs, ce);
  if (split >= active) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    return;
  }
  const bool whole = active == 1;
  const int ntiles = (ce - cs + VT - 1) / VT;
  if (tid == 0) {
    for (int s = 0; s < XS; ++s) {
      mbar_init(&full[s], XT);
      mbar_init(&empty[s], 8);
    }
  }

  const int sh = p.page_shift, pmask = (1 << sh) - 1;
  const unsigned rowB = p.Hkv * 64;
  // The lane-0 broadcast tells the compiler that the KV head index is warp-uniform, so descriptors stay in uniform registers.
  const int kh = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int wi = warp & 3, ct = tid & 127;
  const int g = lane >> 2, t = lane & 3;
  const int r0 = wi * 16 + g, r1 = r0 + 8;
  const float qk = p.qk_scale * *p.k_scale;
  const float vsc = *p.v_scale;
  const uint64_t kdesc = smem_desc(sK + kh * 64, 16, 1024);
  const uint64_t qdesc = smem_desc(sQ + kh * 4096, 16, 512, 2);
  // Each consumer thread converts one token half (32 dims) of this head's values from FP8 to FP16.
  const int vt = ct & 63, vhalf = ct >> 6;
  const int vsrc0 = sw128(vt, kh * 4 + vhalf * 2), vsrc1 = sw128(vt, kh * 4 + vhalf * 2 + 1);
  const int vd0 = vt * 16 + vhalf * 4096;
  {
    const int* pt = p.page_table + (size_t)b * p.pt_stride;
    // Each thread copies one 16-byte chunk of two tokens' K and V rows per tile.
    const int ltok = tid >> 3, lch = tid & 7;
    const int dst0 = sw128(ltok, lch), dst1 = sw128(ltok + 32, lch);
    const size_t hoff = hg * 128 + lch * 16;
    // This thread loads raw page ids of its tokens (k * VT + {0, 32} past ptok) early.
    const int ptok = cs + ltok, lim = ce - ptok;
    const uint8_t* kbase = p.kc + hoff;
    const uint8_t* vbase = p.vc + hoff;
    auto rows_of = [&](int k) {
      const int o = k * VT;
      int2 r = make_int2(0, 0);
      if (o < lim) r.x = PS1 ? pt[ptok + o] : pt[(ptok + o) >> sh];
      if (o + 32 < lim) r.y = PS1 ? pt[ptok + o + 32] : pt[(ptok + o + 32) >> sh];
      return r;
    };
    auto issue = [&](int k, int2 pages) {
      const int s = k % XS, o = k * VT;
      if (k >= XS) mbar_wait(&empty[s], ((k / XS) & 1) ^ 1);
      const unsigned row0 = PS1 ? (unsigned)pages.x : ((unsigned)pages.x << sh) + ((ptok + o) & pmask);
      const unsigned row1 = PS1 ? (unsigned)pages.y : ((unsigned)pages.y << sh) + ((ptok + o + 32) & pmask);
      const size_t r0 = (size_t)row0 * rowB, r1 = (size_t)row1 * rowB;
      const int b0 = o < lim ? 16 : 0, b1 = o + 32 < lim ? 16 : 0;
      uint8_t* dk = sK + s * VTB;
      cp_async16(dk + dst0, kbase + r0, b0);
      cp_async16(dk + XS * VTB + dst0, vbase + r0, b0);
      cp_async16(dk + dst1, kbase + r1, b1);
      cp_async16(dk + XS * VTB + dst1, vbase + r1, b1);
      cp_async_arrive(&full[s]);
    };
    int2 pre[XS - 1];
    #pragma unroll
    for (int k = 0; k < XS - 1; ++k) pre[k] = rows_of(k);
    int2 ring0 = rows_of(XS - 1), ring1 = rows_of(XS), ring2 = rows_of(XS + 1);
    __syncthreads();
    // The prep kernel writes the queries and new cache rows, so nothing loads before it finishes.
    asm volatile("griddepcontrol.wait;" ::: "memory");
    #pragma unroll
    for (int k = 0; k < XS - 1; ++k)
      if (k < ntiles) issue(k, pre[k]);
    {
      // The code stores queries as the wgmma A operand in 64-byte swizzled rows, one 4KB block per head.
      const uint4* qsrc = reinterpret_cast<const uint4*>(p.qbuf + ((size_t)b * (p.Hkv / 2) + hg) * 2 * 64 * 64);
      const uint4 q0 = qsrc[tid], q1 = qsrc[tid + XT];
      const int c0 = tid & 3, rr0 = tid >> 2, rr1 = rr0 + 64;
      *reinterpret_cast<uint4*>(sQ + rr0 * 64 + ((c0 ^ ((rr0 >> 1) & 3)) << 4)) = q0;
      *reinterpret_cast<uint4*>(sQ + rr1 * 64 + ((c0 ^ ((rr1 >> 1) & 3)) << 4)) = q1;
      fence_async_smem();
      __syncthreads();
    }
    {
      const int j0 = r0 / G, j1 = r1 / G;
      const int mask_lo = p.window > 0 ? max(0, seq + L - p.window) : 0;
      const int mask_hi = min(seq, ce - 1);
      float o[32], sc[32];
      #pragma unroll
      for (int i = 0; i < 32; ++i) o[i] = 0.f;
      float base0 = -1e30f, base1 = -1e30f, l0 = 0.f, l1 = 0.f;

      for (int k = 0; k < ntiles; ++k) {
        const int n = k, s = n % XS;
        if (k + XS - 1 < ntiles) issue(k + XS - 1, ring0);
        ring0 = ring1;
        ring1 = ring2;
        ring2 = rows_of(k + XS + 2);
        mbar_wait(&full[s], (n / XS) & 1);
        // The value conversion below runs while this QK executes.
        const uint64_t kd = kdesc + s * (VTB >> 4);
        wg_fence();
        wgmma_qk_ss<true>(sc, qdesc, kd);
        wgmma_qk_ss<false>(sc, qdesc + 2, kd + 2);
        wg_commit();
        uint8_t* vbuf = sVh + (kh * 2 + (n & 1)) * VTB;
        {
          const uint8_t* tV = sV + s * VTB;
          uint4 w0 = *reinterpret_cast<const uint4*>(tV + vsrc0);
          uint4 w1 = *reinterpret_cast<const uint4*>(tV + vsrc1);
          *reinterpret_cast<uint4*>(vbuf + vd0) = make_uint4(e4m3x2_lo(w0.x), e4m3x2_hi(w0.x), e4m3x2_lo(w0.y), e4m3x2_hi(w0.y));
          *reinterpret_cast<uint4*>(vbuf + vd0 + 1024) = make_uint4(e4m3x2_lo(w0.z), e4m3x2_hi(w0.z), e4m3x2_lo(w0.w), e4m3x2_hi(w0.w));
          *reinterpret_cast<uint4*>(vbuf + vd0 + 2048) = make_uint4(e4m3x2_lo(w1.x), e4m3x2_hi(w1.x), e4m3x2_lo(w1.y), e4m3x2_hi(w1.y));
          *reinterpret_cast<uint4*>(vbuf + vd0 + 3072) = make_uint4(e4m3x2_lo(w1.z), e4m3x2_hi(w1.z), e4m3x2_lo(w1.w), e4m3x2_hi(w1.w));
        }
        fence_async_smem();
        named_sync(1 + kh, 128);
        wg_wait0();
        fence_regs(sc);
        if (lane == 0) mbar_arrive(&empty[s]);

        const int p0 = cs + k * VT;
        if (p0 < mask_lo || p0 + VT - 1 > mask_hi) {
          #pragma unroll
          for (int i = 0; i < 32; ++i) {
            int pos = p0 + 8 * (i >> 2) + 2 * t + (i & 1);
            int j = (i & 2) ? j1 : j0;
            bool ok = pos < ce && pos <= seq + j && (p.window <= 0 || pos > seq + j - p.window);
            if (!ok) sc[i] = NEG_INF;
          }
        }
        // The code computes probabilities as FP16 pairs relative to a lazily raised base, which keeps them below 2^14.
        uint32_t pa[4][4];
        // The row sums add the FP32 exponentials before FP16 rounding, with ra for row r0 and rc for row r1.
        float2 ra, rc;
        auto exps = [&]() {
          ra = rc = make_float2(0.f, 0.f);
          #pragma unroll
          for (int kk = 0; kk < 4; ++kk)
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
              const int i = 8 * kk + 2 * r;
              const float bs = (r & 1) ? base1 : base0;
              const float e0 = fast_exp2(fmaf(sc[i], qk, -bs)), e1 = fast_exp2(fmaf(sc[i + 1], qk, -bs));
              float2& acc = (r & 1) ? rc : ra;
              acc.x += e0;
              acc.y += e1;
              pa[kk][r] = pack_f16x2(e0, e1);
            }
        };
        exps();
        // A partial row sum above 2^14 or infinite makes the code raise the row base exactly and redo the tile.
        if (__any_sync(0xffffffffu, fmaxf(fmaxf(ra.x, ra.y), fmaxf(rc.x, rc.y)) > 16384.f)) {
          float mx0 = NEG_INF, mx1 = NEG_INF;
          #pragma unroll
          for (int i = 0; i < 32; i += 4) {
            mx0 = fmaxf(mx0, fmaxf(sc[i], sc[i + 1]));
            mx1 = fmaxf(mx1, fmaxf(sc[i + 2], sc[i + 3]));
          }
          mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
          mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
          mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
          mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
          float nb0 = fmaxf(base0, mx0 * qk), nb1 = fmaxf(base1, mx1 * qk);
          float a0 = fast_exp2(base0 - nb0), a1 = fast_exp2(base1 - nb1);
          base0 = nb0;
          base1 = nb1;
          l0 *= a0;
          l1 *= a1;
          #pragma unroll
          for (int i = 0; i < 32; i += 4) {
            o[i] *= a0; o[i + 1] *= a0; o[i + 2] *= a1; o[i + 3] *= a1;
          }
          exps();
        }
        l0 += ra.x + ra.y;
        l1 += rc.x + rc.y;
        const uint64_t vd = smem_desc(vbuf, 128, 1024, 0);
        fence_regs(o);
        wg_fence();
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) wgmma_pv(o, pa[kk], vd + kk * (256 >> 4));
        wg_commit();
        wg_wait0();
        fence_regs(o);
      }
      l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
      l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
      l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
      l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
      cp_wait<0>();
      if (!whole) {
        // Split partials go straight from the accumulators to global memory, and the code skips padded rows.
        const size_t prow = (((size_t)b * (p.Hkv / 2) + hg) * p.nsplit + split) * RR + kh * GL;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int r = h ? r1 : r0;
          if (r < GL) {
            float2* dst = reinterpret_cast<float2*>(p.part_o + (prow + r) * 64);
            #pragma unroll
            for (int i = 0; i < 8; ++i) dst[4 * i + t] = make_float2(o[4 * i + 2 * h], o[4 * i + 2 * h + 1]);
            const float l = h ? l1 : l0;
            if (t == 0) reinterpret_cast<float2*>(p.part_ml)[prow + r] = make_float2(l > 0.f ? (h ? base1 : base0) : NEG_INF, l);
          }
        }
        return;
      }
      __syncthreads();
      float* red = reinterpret_cast<float*>(smem);   // The layout is [2][64][64].
      float* redml = red + 2 * 64 * 64;              // The layout is [2][64][2].
      #pragma unroll
      for (int i = 0; i < 32; ++i) {
        int row = (i & 2) ? r1 : r0, dcol = 8 * (i >> 2) + 2 * t + (i & 1);
        red[(kh * 64 + row) * 64 + dcol] = o[i];
      }
      if (t == 0) {
        redml[(kh * 64 + r0) * 2] = l0 > 0.f ? base0 : NEG_INF;
        redml[(kh * 64 + r0) * 2 + 1] = l0;
        redml[(kh * 64 + r1) * 2] = l1 > 0.f ? base1 : NEG_INF;
        redml[(kh * 64 + r1) * 2 + 1] = l1;
      }
    }
    __syncthreads();
    float* red = reinterpret_cast<float*>(smem);
    float* redml = red + 2 * 64 * 64;
    for (int row = warp; row < RR; row += XT / 32) {
      int rkh = row / GL, i = row % GL;
      float M = redml[(rkh * 64 + i) * 2], lsum = redml[(rkh * 64 + i) * 2 + 1];
      float2 v = reinterpret_cast<const float2*>(red + (rkh * 64 + i) * 64)[lane];
      float s = __fdividef(vsc, lsum);
      finalize_row(p, b, i / G, (hg * 2 + rkh) * G + i % G, v.x * s, v.y * s, lane,
                   load_gate(p, b, i / G, (hg * 2 + rkh) * G + i % G, lane));
    }
    __syncthreads();
  }
}

// Warpgroup kh runs the body for KV head kh, and both warpgroups share every CTA barrier instruction.
template <bool PS1>
__global__ void __launch_bounds__(XT, 2) ver_kernel(Params p) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024 - (smem_u32(smem_raw) & 1023)) & 1023);
  ver_body<PS1>(p, smem);
}

// This struct defines the shared memory, threads and kernel of one attention variant.
struct Variant {
  const void* fn;
  int threads;
  size_t smem;
};

template <int NN, int DW, int DD, int HEADS = 2, bool FUSED = false, int CLUSTER_SHIFT = -1>
static Variant dec_variant(bool ps1) {
  size_t smem = DW * DD * 2 * 16 * 128 + 2 * NN * 8 * 64 * 2 + DW * DR * 16 * 4 + 2 * NN * 8 * RSTR * 4 + 8;
  size_t red = DW * 2 * NN * 8 * 66 * 4;
  return {ps1 ? reinterpret_cast<const void*>(dec_kernel<NN, DW, DD, true, HEADS, FUSED, CLUSTER_SHIFT>) : reinterpret_cast<const void*>(dec_kernel<NN, DW, DD, false, HEADS, FUSED, CLUSTER_SHIFT>), DW * 32, smem > red ? smem : red};
}

template <bool PS1>
static Variant ver_variant() {
  return {reinterpret_cast<const void*>(ver_kernel<PS1>), XT, 1024 + 2 * XS * VTB + 4 * VTB + 2 * 64 * 64 + 2 * XS * 8};
}

constexpr int YS = 5;           // The verify kernel for two heads keeps this many tiles in its ring.
constexpr int YD = 2;           // The producer keeps this many tiles in flight before it converts a tile's values.
constexpr int YR = 8;           // The producer has this many page-table ring slots.

// A producer warpgroup gathers 64-token tiles for one consumer warpgroup per KV head in this FA3-style short-range verify path.
template <bool PS1, int HEADS = 2, bool FUSED = false>
__global__ void __launch_bounds__((HEADS + 1) * 128, HEADS == 1 ? 2 : 1) ver3_kernel(Params p) {
  static_assert(!FUSED || HEADS == 1, "Fused verify requires one cache head.");
  constexpr int CONSUMER_THREADS = HEADS * 128;
  constexpr int STAGES = HEADS == 1 ? 4 : YS;
  constexpr int STAGE_BYTES = (HEADS + 2) * VTB;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024 - (smem_u32(smem_raw) & 1023)) & 1023);
  uint8_t* sQ = smem + STAGES * STAGE_BYTES;                    // This buffer holds each head's FP8 queries with the 64-byte swizzle.
  int* sPT = reinterpret_cast<int*>(sQ + HEADS * 64 * 64);            // The layout is [YR][VT].
  uint64_t* full = reinterpret_cast<uint64_t*>(sPT + YR * VT);
  uint64_t* empty = full + STAGES;
  uint8_t* sNew = reinterpret_cast<uint8_t*>(empty + STAGES);

  // With batch 1 the fused grid triggers at entry, so later kernels start on SMs that idle blocks free.
  if (!FUSED || p.B == 1) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  // Adjacent blocks process separate heads of the same key range.
  const int split = HEADS == 1 ? blockIdx.x >> 1 : blockIdx.x;
  const int b = blockIdx.y, hg = HEADS == 1 ? blockIdx.z * 2 + (blockIdx.x & 1) : blockIdx.z;
  const int L = p.L, G = p.G, GL = G * L, RR = 2 * GL;
  const int seq = p.seq_lens[b];
  uint32_t rawq0[8], rawq1[8], rawk0 = 0, rawk1 = 0, rawv0 = 0, rawv1 = 0;
  int64_t loc0 = 0, loc1 = 0;
  float freq = 0.f, kscale = 1.f, vscale = 1.f;
  if constexpr (FUSED) {
    // These graph inputs do not come from a kernel, so they load before the wait.
    if (p.inv_freq) freq = reinterpret_cast<const volatile float*>(p.inv_freq)[lane];
    if (tid >= CONSUMER_THREADS) {
      const size_t tok = (size_t)b * 8 + 2 * (warp - HEADS * 4);
      loc0 = reinterpret_cast<const volatile int64_t*>(p.cache_loc)[tok];
      loc1 = reinterpret_cast<const volatile int64_t*>(p.cache_loc)[tok + 1];
      kscale = *p.k_scale;
      vscale = *p.v_scale;
    }
  }
  int cs, ce;
  const int active = split_range(p, seq, split, cs, ce);
  if (split >= active) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    return;
  }
  const bool whole = active == 1;
  const int ntiles = (ce - cs + VT - 1) / VT;
  const int sh = p.page_shift, pmask = (1 << sh) - 1;
  const int* pt = p.page_table + (size_t)b * p.pt_stride;
  if (tid == 0) {
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(&full[s], 128);
      mbar_init(&empty[s], HEADS * 4);
    }
  }
  if (tid >= CONSUMER_THREADS) {
    const int tp = tid - CONSUMER_THREADS;
    if (tp < VT)
      for (int k = 0; k < YD + 1; ++k) {
        const int pos = cs + k * VT + tp;
        sPT[k * VT + tp] = k < ntiles && pos < ce ? (PS1 ? pt[pos] : pt[pos >> sh]) : 0;
      }
  }
  __syncthreads();
  // The prepared path waits before it reads query and cache outputs.
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if constexpr (FUSED) {
    // The qkv projection writes these rows, so the fused path reads them only after the wait.
    if (tid < CONSUMER_THREADS) {
      const int row = tid >> 2, head = hg * 8 + (row & 7);
      const size_t tok = (size_t)b * 8 + (row >> 3);
      const __nv_bfloat16* q0 = p.qkv + tok * p.qkv_stride + head * 64 + (lane & 3) * 16;
      const __nv_bfloat16* q1 = q0 + 4 * p.qkv_stride;
      asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%16];\n"
                   "ld.global.v4.u32 {%4, %5, %6, %7}, [%16+16];\n"
                   "ld.global.v4.u32 {%8, %9, %10, %11}, [%17];\n"
                   "ld.global.v4.u32 {%12, %13, %14, %15}, [%17+16];\n"
                   : "=r"(rawq0[0]), "=r"(rawq0[1]), "=r"(rawq0[2]), "=r"(rawq0[3]),
                     "=r"(rawq0[4]), "=r"(rawq0[5]), "=r"(rawq0[6]), "=r"(rawq0[7]),
                     "=r"(rawq1[0]), "=r"(rawq1[1]), "=r"(rawq1[2]), "=r"(rawq1[3]),
                     "=r"(rawq1[4]), "=r"(rawq1[5]), "=r"(rawq1[6]), "=r"(rawq1[7]) : "l"(q0), "l"(q1));
    } else {
      const size_t tok = (size_t)b * 8 + 2 * (warp - HEADS * 4);
      const __nv_bfloat16* k0 = p.qkv + tok * p.qkv_stride + (p.Hq + hg) * 64;
      const __nv_bfloat16* v0 = k0 + p.Hkv * 64;
      rawk0 = reinterpret_cast<const volatile uint32_t*>(k0)[lane];
      rawk1 = reinterpret_cast<const volatile uint32_t*>(k0 + p.qkv_stride)[lane];
      rawv0 = reinterpret_cast<const volatile uint32_t*>(v0)[lane];
      rawv1 = reinterpret_cast<const volatile uint32_t*>(v0 + p.qkv_stride)[lane];
    }
  }

  if (warp >= HEADS * 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 56;\n" ::: "memory");
    const int tp = tid - CONSUMER_THREADS, ltok = tp / (HEADS * 4), lch = tp & (HEADS * 4 - 1);
    const unsigned rowB = p.Hkv * 64;
    const uint8_t* kbase = p.kc + hg * HEADS * 64 + lch * 16;
    const uint8_t* vbase = p.vc + hg * HEADS * 64 + lch * 16;
    // Producer threads divide each value row without sharing converted output elements.
    const int vt = tp >> 1, vh = HEADS == 1 ? 0 : tp & 1;
    auto patch_new = [&](int k) {
      if constexpr (FUSED) {
        uint8_t* st = smem + (k % STAGES) * STAGE_BYTES;
        #pragma unroll
        for (int u = 0; u < HEADS * 2; ++u) {
          const int tok = ltok + (32 / HEADS) * u, pos = cs + k * VT + tok;
          if (pos >= seq && pos < ce) {
            const uint8_t* src = sNew + (pos - seq) * 128 + lch * 16;
            *reinterpret_cast<uint4*>(st + sw128(tok, lch)) = *reinterpret_cast<const uint4*>(src);
            *reinterpret_cast<uint4*>(st + VTB + sw128(tok, lch)) = *reinterpret_cast<const uint4*>(src + 64);
          }
        }
      }
    };
    auto issue = [&](int k, bool prepared) {
      const int s = k % STAGES;
      if (k >= STAGES) mbar_wait(&empty[s], ((k / STAGES) & 1) ^ 1);
      uint8_t* st = smem + s * STAGE_BYTES;
      const int* ring = sPT + (k % YR) * VT;
      #pragma unroll
      for (int u = 0; u < HEADS * 2; ++u) {
        const int tok = ltok + (32 / HEADS) * u, pos = cs + k * VT + tok;
        const unsigned row = PS1 ? (unsigned)ring[tok] : ((unsigned)ring[tok] << sh) + (pos & pmask);
        const size_t off = (size_t)row * rowB;
        const int bytes = pos < ce ? 16 : 0;
        if (!FUSED || pos < seq || pos >= ce) {
          cp_async16(st + sw128(tok, lch), kbase + off, bytes);
          cp_async16(st + VTB + sw128(tok, lch), vbase + off, bytes);
        }
      }
      if (prepared) patch_new(k);
      const int kp = k + YD + 1, pos = cs + kp * VT + tp;
      if (tp < VT && kp < ntiles && pos < ce) cp_async4(sPT + (kp % YR) * VT + tp, PS1 ? pt + pos : pt + (pos >> sh));
    };
    if constexpr (FUSED) {
      // The first copy group skips new rows until local preparation finishes.
      issue(0, false);
      cp_commit();
      #pragma unroll 1
      for (int pass = 0; pass < 2; ++pass) {
        const int j = 2 * (warp - HEADS * 4) + pass;
        if (seq + j >= cs && seq + j < ce) {
          const uint32_t kw = pass ? rawk1 : rawk0, vw = pass ? rawv1 : rawv0;
          float2 key = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kw));
          const float2 value = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vw));
          const float inv = rsqrtf(warp_sum(key.x * key.x + key.y * key.y) / 64.f + 1e-5f);
          key.x *= inv; key.y *= inv;
          if (p.inv_freq) {
            float sn, co;
            sincosf((float)(seq + j) * freq, &sn, &co);
            key = make_float2(key.x * co - key.y * sn, key.x * sn + key.y * co);
          }
          const uint16_t k = to_e4m3x2(__fdiv_rn(key.x, kscale), __fdiv_rn(key.y, kscale));
          const uint16_t val = to_e4m3x2(__fdiv_rn(value.x, vscale), __fdiv_rn(value.y, vscale));
          reinterpret_cast<uint16_t*>(sNew + j * 128)[lane] = k;
          reinterpret_cast<uint16_t*>(sNew + j * 128 + 64)[lane] = val;
          const int64_t loc = pass ? loc1 : loc0;
          reinterpret_cast<uint16_t*>(p.kc + (size_t)loc * rowB + hg * 64)[lane] = k;
          reinterpret_cast<uint16_t*>(p.vc + (size_t)loc * rowB + hg * 64)[lane] = val;
        }
      }
      named_sync(3, 128);
      patch_new(0);
    }
    for (int k = 0; k < ntiles + YD; ++k) {
      if (!FUSED || k > 0) {
        if (k < ntiles) issue(k, true);
        cp_commit();
      }
      const int kc = k - YD;
      if (kc >= 0) {
        cp_wait<YD>();
        named_sync(3, 128);
        uint8_t* st = smem + (kc % STAGES) * STAGE_BYTES;
        uint8_t* dst = st + (2 + vh) * VTB + vt * 128;
        #pragma unroll
        for (int qi = 0; qi < HEADS * 2; ++qi) {
          const int q = HEADS == 1 ? 2 * (tp & 1) + qi : qi;
          const uint4 w = *reinterpret_cast<const uint4*>(st + VTB + sw128(vt, vh * 4 + q));
          *reinterpret_cast<uint4*>(dst + (((2 * q) ^ (vt & 7)) << 4)) =
              make_uint4(e4m3x2_lo(w.x), e4m3x2_hi(w.x), e4m3x2_lo(w.y), e4m3x2_hi(w.y));
          *reinterpret_cast<uint4*>(dst + (((2 * q + 1) ^ (vt & 7)) << 4)) =
              make_uint4(e4m3x2_lo(w.z), e4m3x2_hi(w.z), e4m3x2_lo(w.w), e4m3x2_hi(w.w));
        }
        fence_async_smem();
        mbar_arrive(&full[kc % STAGES]);
      }
    }
  } else {
    if constexpr (HEADS == 1) asm volatile("setmaxnreg.inc.sync.aligned.u32 200;\n" ::: "memory");
    else asm volatile("setmaxnreg.inc.sync.aligned.u32 224;\n" ::: "memory");
    const int kh = warp >> 2, wi = warp & 3, ct = tid & 127;
    const int g = lane >> 2, t = lane & 3;
    const int r0 = wi * 16 + g, r1 = r0 + 8;
    const float qk = p.qk_scale * *p.k_scale;
    {
      // The code stores queries as the wgmma A operand in 64-byte swizzled rows, one 4KB block per head.
      if constexpr (FUSED) {
        #pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
          float2 q[8];
          float sum = 0.f;
          #pragma unroll
          for (int i = 0; i < 8; ++i) {
            const uint32_t word = pass ? rawq1[i] : rawq0[i];
            q[i] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&word));
            sum += q[i].x * q[i].x + q[i].y * q[i].y;
          }
          sum += __shfl_xor_sync(0xffffffffu, sum, 1);
          sum += __shfl_xor_sync(0xffffffffu, sum, 2);
          const float inv = rsqrtf(sum / 64.f + 1e-5f);
          float sn = 0.f, co = 1.f;
          if (p.inv_freq) sincosf((float)(seq + wi + pass * 4) * freq, &sn, &co);
          uint16_t packed[8];
          #pragma unroll
          for (int i = 0; i < 8; ++i) {
            const float si = __shfl_sync(0xffffffffu, sn, 8 * t + i);
            const float ci = __shfl_sync(0xffffffffu, co, 8 * t + i);
            const float x = q[i].x * inv, y = q[i].y * inv;
            packed[i] = to_e4m3x2(x * ci - y * si, x * si + y * ci);
          }
          const int row = (ct >> 2) + pass * 32;
          *reinterpret_cast<uint4*>(sQ + row * 64 + ((t ^ ((row >> 1) & 3)) << 4)) = make_uint4(
              (uint32_t)packed[0] | ((uint32_t)packed[1] << 16), (uint32_t)packed[2] | ((uint32_t)packed[3] << 16),
              (uint32_t)packed[4] | ((uint32_t)packed[5] << 16), (uint32_t)packed[6] | ((uint32_t)packed[7] << 16));
        }
      } else {
        const uint4* qsrc = reinterpret_cast<const uint4*>(p.qbuf + ((size_t)b * p.Hkv + hg * HEADS) * 64 * 64 + kh * 4096);
        const uint4 q0 = qsrc[ct], q1 = qsrc[ct + 128];
        const int c0 = ct & 3, rr0 = ct >> 2, rr1 = rr0 + 32;
        uint8_t* qh = sQ + kh * 4096;
        *reinterpret_cast<uint4*>(qh + rr0 * 64 + ((c0 ^ ((rr0 >> 1) & 3)) << 4)) = q0;
        *reinterpret_cast<uint4*>(qh + rr1 * 64 + ((c0 ^ ((rr1 >> 1) & 3)) << 4)) = q1;
      }
      fence_async_smem();
      named_sync(1 + kh, 128);
    }
    const uint64_t qdesc = smem_desc(sQ + kh * 4096, 16, 512, 2);
    const uint64_t kdesc0 = smem_desc(smem + kh * 64, 16, 1024);
    const uint64_t vdesc0 = smem_desc(smem + (2 + kh) * VTB, 16, 1024);
    const int j0 = r0 / G, j1 = r1 / G;
    const int mask_lo = p.window > 0 ? max(0, seq + L - p.window) : 0;
    const int mask_hi = min(seq, ce - 1);
    float o[32], sc[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) o[i] = 0.f;
    float base0 = -1e30f, base1 = -1e30f, l0 = 0.f, l1 = 0.f;

    for (int k = 0; k < ntiles; ++k) {
      const int s = k % STAGES;
      mbar_wait(&full[s], (k / STAGES) & 1);
      // Fused consumers release dependent blocks after the first tile reaches shared memory.
      if constexpr (FUSED)
        if (k == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
      wg_fence();
      wgmma_qk_ss<true>(sc, qdesc, kdesc0 + s * (STAGE_BYTES >> 4));
      wgmma_qk_ss<false>(sc, qdesc + 2, kdesc0 + s * (STAGE_BYTES >> 4) + 2);
      wg_commit();
      wg_wait0();
      fence_regs(sc);
      const int p0 = cs + k * VT;
      if (p0 < mask_lo || p0 + VT - 1 > mask_hi) {
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
          int pos = p0 + 8 * (i >> 2) + 2 * t + (i & 1);
          int j = (i & 2) ? j1 : j0;
          bool ok = pos < ce && pos <= seq + j && (p.window <= 0 || pos > seq + j - p.window);
          if (!ok) sc[i] = NEG_INF;
        }
      }
      // The code computes probabilities as FP16 pairs relative to a lazily raised base, which keeps them below 2^14.
      uint32_t pa[4][4];
      // The row sums add the FP32 exponentials before FP16 rounding, with ra for row r0 and rc for row r1.
      float2 ra, rc;
      auto exps = [&]() {
        ra = rc = make_float2(0.f, 0.f);
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk)
          #pragma unroll
          for (int r = 0; r < 4; ++r) {
            const int i = 8 * kk + 2 * r;
            const float bs = (r & 1) ? base1 : base0;
            const float e0 = fast_exp2(fmaf(sc[i], qk, -bs)), e1 = fast_exp2(fmaf(sc[i + 1], qk, -bs));
            float2& acc = (r & 1) ? rc : ra;
            acc.x += e0;
            acc.y += e1;
            pa[kk][r] = pack_f16x2(e0, e1);
          }
      };
      // Tile 0 computes its row base from its scores before its only exponential pass, because the -1e30 base overflows.
      if (k > 0) exps();
      // A partial row sum above 2^14 or infinite makes the code raise the row base exactly and redo the tile.
      if (k == 0 || __any_sync(0xffffffffu, fmaxf(fmaxf(ra.x, ra.y), fmaxf(rc.x, rc.y)) > 16384.f)) {
        float mx0 = NEG_INF, mx1 = NEG_INF;
        #pragma unroll
        for (int i = 0; i < 32; i += 4) {
          mx0 = fmaxf(mx0, fmaxf(sc[i], sc[i + 1]));
          mx1 = fmaxf(mx1, fmaxf(sc[i + 2], sc[i + 3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        float nb0 = fmaxf(base0, mx0 * qk), nb1 = fmaxf(base1, mx1 * qk);
        float a0 = fast_exp2(base0 - nb0), a1 = fast_exp2(base1 - nb1);
        base0 = nb0;
        base1 = nb1;
        l0 *= a0;
        l1 *= a1;
        #pragma unroll
        for (int i = 0; i < 32; i += 4) {
          o[i] *= a0; o[i + 1] *= a0; o[i + 2] *= a1; o[i + 3] *= a1;
        }
        exps();
      }
      l0 += ra.x + ra.y;
      l1 += rc.x + rc.y;
      fence_regs(o);
      wg_fence();
      #pragma unroll
      for (int kk = 0; kk < 4; ++kk) wgmma_pv(o, pa[kk], vdesc0 + s * (STAGE_BYTES >> 4) + kk * (2048 >> 4));
      wg_commit();
      wg_wait0();
      fence_regs(o);
      if (lane == 0) mbar_arrive(&empty[s]);
    }
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    if (!whole) {
      // Split partials go straight from the accumulators to global memory, and the code skips padded rows.
      const int pair = HEADS == 1 ? hg / 2 : hg, part_head = HEADS == 1 ? hg & 1 : kh;
      const size_t prow = (((size_t)b * (p.Hkv / 2) + pair) * p.nsplit + split) * RR + part_head * GL;
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r = h ? r1 : r0;
        if (r < GL) {
          float2* dst = reinterpret_cast<float2*>(p.part_o + (prow + r) * 64);
          #pragma unroll
          for (int i = 0; i < 8; ++i) dst[4 * i + t] = make_float2(o[4 * i + 2 * h], o[4 * i + 2 * h + 1]);
          const float l = h ? l1 : l0;
          if (t == 0) reinterpret_cast<float2*>(p.part_ml)[prow + r] = make_float2(l > 0.f ? (h ? base1 : base0) : NEG_INF, l);
        }
      }
      return;
    }
    named_sync(4, CONSUMER_THREADS);
    float* red = reinterpret_cast<float*>(smem);   // The layout is [HEADS][64][64].
    float* redl = red + HEADS * 64 * 64;           // The layout is [HEADS][64].
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
      const int row = (i & 2) ? r1 : r0, dcol = 8 * (i >> 2) + 2 * t + (i & 1);
      red[(kh * 64 + row) * 64 + dcol] = o[i];
    }
    if (t == 0) {
      redl[kh * 64 + r0] = l0;
      redl[kh * 64 + r1] = l1;
    }
    named_sync(4, CONSUMER_THREADS);
    const float vsc = *p.v_scale;
    for (int row = warp; row < HEADS * GL; row += HEADS * 4) {
      const int rkh = row / GL, i = row % GL;
      const float2 v = reinterpret_cast<const float2*>(red + (rkh * 64 + i) * 64)[lane];
      const float s = __fdividef(vsc, redl[rkh * 64 + i]);
      finalize_row(p, b, i / G, (hg * HEADS + rkh) * G + i % G, v.x * s, v.y * s, lane,
                   load_gate(p, b, i / G, (hg * HEADS + rkh) * G + i % G, lane));
    }
  }
}

template <bool PS1, int HEADS = 2, bool FUSED = false>
static Variant ver3_variant() {
  constexpr int STAGES = HEADS == 1 ? 4 : YS;
  constexpr int STAGE_BYTES = (HEADS + 2) * VTB;
  return {reinterpret_cast<const void*>(ver3_kernel<PS1, HEADS, FUSED>), (HEADS + 1) * 128, 1024 + STAGES * STAGE_BYTES + HEADS * 64 * 64 + YR * VT * 4 + 2 * STAGES * 8 + (FUSED ? 1024 : 0)};
}

template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }

// Computes S (64 rows x 128 keys) from shared memory, overwriting the accumulator with the first K slice.
__device__ __forceinline__ void wgmma_qk128(float* d, uint64_t qdesc, uint64_t kdesc, bool first) {
  if (first)
    asm volatile("wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, 0, 1, 1;\n"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]), "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]), "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]), "=f"(d[56]), "=f"(d[57]), "=f"(d[58]), "=f"(d[59]), "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63]) : "l"(qdesc), "l"(kdesc));
  else
    asm volatile("wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, 1, 1, 1;\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]) : "l"(qdesc), "l"(kdesc));
}

// Accumulates O and the row sums of P (8 columns of ones in V) with P (registers) x V (FP16).
__device__ __forceinline__ void wgmma_pv72(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n72k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%36, %37, %38, %39}, %40, p, 1, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
__device__ __forceinline__ uint32_t hmax2(uint32_t a, uint32_t b) {
  __half2 r = __hmax2(*reinterpret_cast<__half2*>(&a), *reinterpret_cast<__half2*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}

constexpr int WTB = WT * 128;   // A tile holds this many bytes of FP8 keys or values for two heads, or FP16 values for one head.
constexpr int ZS = 4;           // The pipelined verify kernel keeps this many FP8 tiles of keys and values in its ring.
constexpr int ZD = 2;           // Each loader warp keeps this many tiles loading before it reads the page ids of the next one.
constexpr int ZV = 2;           // The pipelined verify kernel keeps this many tiles of FP16 values.
constexpr int ZR = ZD + 2;      // Each loader warp has this many page-table ring slots.
constexpr int ZT = 384;         // The kernel runs two consumer warpgroups (one per KV head) and one producer warpgroup.
constexpr int ZSB = 2 * WTB;    // An FP8 stage holds the keys, then the values, of one tile.
constexpr int VHB = 9 * WT * 16; // A head's FP16 values per tile hold 8 blocks of 8 dims, then a block of ones, each as [WT][8].

// This schedule keeps temporary scores within the complete matrix operation.
__device__ __forceinline__ void complete_consumer_step(float (&o)[36], uint32_t (&next)[8][4], const uint32_t (&previous)[8][4],
    float& base0, float& base1, uint64_t query, uint64_t key, uint64_t value, float scale,
    int first, int vwait, unsigned empty, int lane_zero, int masked, int limit0, int limit1, const uint32_t (&qa)[8]) {
  // The softmax exponentials use ex2.approx.ftz, the same approximate instruction as fast_exp2.
  asm volatile(
      "{\n"
      ".reg .f32 score<64>, x, y, neg0, neg1, m0, m1, ftmp, next0, next1, alpha0, alpha1;\n"
      ".reg .b32 mx<16>, bits, shuffle, threshold;\n"
      ".reg .b64 qhigh, khigh, vd<8>;\n"
      ".reg .pred first, masked, lane_zero, rescale, overflow, valid, accumulate, vok;\n"
      ".reg .b32 vaddr, vpar;\n"
      "and.b32 vpar, %107, 1;\n"
      "and.b32 vaddr, %107, -2;\n"
      "setp.eq.u32 accumulate, 0, 0;\n"
      "setp.ne.u32 first, %106, 0;\n"
      "setp.ne.u32 masked, %110, 0;\n"
      "setp.ne.u32 lane_zero, %109, 0;\n"
      "setp.ne.u32 rescale, 0, 0;\n"
      "mov.f32 alpha0, 0f3f800000;\n"
      "mov.f32 alpha1, 0f3f800000;\n"
      "add.u64 qhigh, %102, 2;\n"
      "add.u64 khigh, %103, 2;\n"
      "wgmma.fence.sync.aligned;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {score0, score1, score2, score3, score4, score5, score6, score7, score8, score9, score10, score11, score12, score13, score14, score15, score16, score17, score18, score19, score20, score21, score22, score23, score24, score25, score26, score27, score28, score29, score30, score31, score32, score33, score34, score35, score36, score37, score38, score39, score40, score41, score42, score43, score44, score45, score46, score47, score48, score49, score50, score51, score52, score53, score54, score55, score56, score57, score58, score59, score60, score61, score62, score63}, {%113, %114, %115, %116}, %103, 0, 1, 1;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {score0, score1, score2, score3, score4, score5, score6, score7, score8, score9, score10, score11, score12, score13, score14, score15, score16, score17, score18, score19, score20, score21, score22, score23, score24, score25, score26, score27, score28, score29, score30, score31, score32, score33, score34, score35, score36, score37, score38, score39, score40, score41, score42, score43, score44, score45, score46, score47, score48, score49, score50, score51, score52, score53, score54, score55, score56, score57, score58, score59, score60, score61, score62, score63}, {%117, %118, %119, %120}, khigh, 1, 1, 1;\n"
      "wgmma.commit_group.sync.aligned;\n"
      "@first bra L_NO_PREVIOUS_TILE;\n"
      "L_VWAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 vok, [vaddr], vpar;\n"
      "@!vok bra L_VWAIT;\n"
      "add.u64 vd0, %104, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n72k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%70, %71, %72, %73}, vd0, accumulate, 1, 1, 1;\n"
      "add.u64 vd1, %104, 16;\n"
      "wgmma.mma_async.sync.aligned.m64n72k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%74, %75, %76, %77}, vd1, accumulate, 1, 1, 1;\n"
      "add.u64 vd2, %104, 32;\n"
      "wgmma.mma_async.sync.aligned.m64n72k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%78, %79, %80, %81}, vd2, accumulate, 1, 1, 1;\n"
      "add.u64 vd3, %104, 48;\n"
      "wgmma.mma_async.sync.aligned.m64n72k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%82, %83, %84, %85}, vd3, accumulate, 1, 1, 1;\n"
      "add.u64 vd4, %104, 64;\n"
      "wgmma.mma_async.sync.aligned.m64n72k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%86, %87, %88, %89}, vd4, accumulate, 1, 1, 1;\n"
      "add.u64 vd5, %104, 80;\n"
      "wgmma.mma_async.sync.aligned.m64n72k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%90, %91, %92, %93}, vd5, accumulate, 1, 1, 1;\n"
      "add.u64 vd6, %104, 96;\n"
      "wgmma.mma_async.sync.aligned.m64n72k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%94, %95, %96, %97}, vd6, accumulate, 1, 1, 1;\n"
      "add.u64 vd7, %104, 112;\n"
      "wgmma.mma_async.sync.aligned.m64n72k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%98, %99, %100, %101}, vd7, accumulate, 1, 1, 1;\n"
      "wgmma.commit_group.sync.aligned;\n"
      "L_NO_PREVIOUS_TILE:\n"
      "@first bra L_FIRST_WAIT;\n"
      "wgmma.wait_group.sync.aligned 1;\n"
      "bra L_QUERY_DONE;\n"
      "L_FIRST_WAIT:\n"
      "wgmma.wait_group.sync.aligned 0;\n"
      "L_QUERY_DONE:\n"
      "@lane_zero mbarrier.arrive.shared::cta.b64 _, [%108];\n"
      "@!masked bra L_MASK_DONE;\n"
      "setp.le.s32 valid, 0, %111;\n"
      "@!valid mov.f32 score0, 0fff800000;\n"
      "setp.le.s32 valid, 1, %111;\n"
      "@!valid mov.f32 score1, 0fff800000;\n"
      "setp.le.s32 valid, 0, %112;\n"
      "@!valid mov.f32 score2, 0fff800000;\n"
      "setp.le.s32 valid, 1, %112;\n"
      "@!valid mov.f32 score3, 0fff800000;\n"
      "setp.le.s32 valid, 8, %111;\n"
      "@!valid mov.f32 score4, 0fff800000;\n"
      "setp.le.s32 valid, 9, %111;\n"
      "@!valid mov.f32 score5, 0fff800000;\n"
      "setp.le.s32 valid, 8, %112;\n"
      "@!valid mov.f32 score6, 0fff800000;\n"
      "setp.le.s32 valid, 9, %112;\n"
      "@!valid mov.f32 score7, 0fff800000;\n"
      "setp.le.s32 valid, 16, %111;\n"
      "@!valid mov.f32 score8, 0fff800000;\n"
      "setp.le.s32 valid, 17, %111;\n"
      "@!valid mov.f32 score9, 0fff800000;\n"
      "setp.le.s32 valid, 16, %112;\n"
      "@!valid mov.f32 score10, 0fff800000;\n"
      "setp.le.s32 valid, 17, %112;\n"
      "@!valid mov.f32 score11, 0fff800000;\n"
      "setp.le.s32 valid, 24, %111;\n"
      "@!valid mov.f32 score12, 0fff800000;\n"
      "setp.le.s32 valid, 25, %111;\n"
      "@!valid mov.f32 score13, 0fff800000;\n"
      "setp.le.s32 valid, 24, %112;\n"
      "@!valid mov.f32 score14, 0fff800000;\n"
      "setp.le.s32 valid, 25, %112;\n"
      "@!valid mov.f32 score15, 0fff800000;\n"
      "setp.le.s32 valid, 32, %111;\n"
      "@!valid mov.f32 score16, 0fff800000;\n"
      "setp.le.s32 valid, 33, %111;\n"
      "@!valid mov.f32 score17, 0fff800000;\n"
      "setp.le.s32 valid, 32, %112;\n"
      "@!valid mov.f32 score18, 0fff800000;\n"
      "setp.le.s32 valid, 33, %112;\n"
      "@!valid mov.f32 score19, 0fff800000;\n"
      "setp.le.s32 valid, 40, %111;\n"
      "@!valid mov.f32 score20, 0fff800000;\n"
      "setp.le.s32 valid, 41, %111;\n"
      "@!valid mov.f32 score21, 0fff800000;\n"
      "setp.le.s32 valid, 40, %112;\n"
      "@!valid mov.f32 score22, 0fff800000;\n"
      "setp.le.s32 valid, 41, %112;\n"
      "@!valid mov.f32 score23, 0fff800000;\n"
      "setp.le.s32 valid, 48, %111;\n"
      "@!valid mov.f32 score24, 0fff800000;\n"
      "setp.le.s32 valid, 49, %111;\n"
      "@!valid mov.f32 score25, 0fff800000;\n"
      "setp.le.s32 valid, 48, %112;\n"
      "@!valid mov.f32 score26, 0fff800000;\n"
      "setp.le.s32 valid, 49, %112;\n"
      "@!valid mov.f32 score27, 0fff800000;\n"
      "setp.le.s32 valid, 56, %111;\n"
      "@!valid mov.f32 score28, 0fff800000;\n"
      "setp.le.s32 valid, 57, %111;\n"
      "@!valid mov.f32 score29, 0fff800000;\n"
      "setp.le.s32 valid, 56, %112;\n"
      "@!valid mov.f32 score30, 0fff800000;\n"
      "setp.le.s32 valid, 57, %112;\n"
      "@!valid mov.f32 score31, 0fff800000;\n"
      "setp.le.s32 valid, 64, %111;\n"
      "@!valid mov.f32 score32, 0fff800000;\n"
      "setp.le.s32 valid, 65, %111;\n"
      "@!valid mov.f32 score33, 0fff800000;\n"
      "setp.le.s32 valid, 64, %112;\n"
      "@!valid mov.f32 score34, 0fff800000;\n"
      "setp.le.s32 valid, 65, %112;\n"
      "@!valid mov.f32 score35, 0fff800000;\n"
      "setp.le.s32 valid, 72, %111;\n"
      "@!valid mov.f32 score36, 0fff800000;\n"
      "setp.le.s32 valid, 73, %111;\n"
      "@!valid mov.f32 score37, 0fff800000;\n"
      "setp.le.s32 valid, 72, %112;\n"
      "@!valid mov.f32 score38, 0fff800000;\n"
      "setp.le.s32 valid, 73, %112;\n"
      "@!valid mov.f32 score39, 0fff800000;\n"
      "setp.le.s32 valid, 80, %111;\n"
      "@!valid mov.f32 score40, 0fff800000;\n"
      "setp.le.s32 valid, 81, %111;\n"
      "@!valid mov.f32 score41, 0fff800000;\n"
      "setp.le.s32 valid, 80, %112;\n"
      "@!valid mov.f32 score42, 0fff800000;\n"
      "setp.le.s32 valid, 81, %112;\n"
      "@!valid mov.f32 score43, 0fff800000;\n"
      "setp.le.s32 valid, 88, %111;\n"
      "@!valid mov.f32 score44, 0fff800000;\n"
      "setp.le.s32 valid, 89, %111;\n"
      "@!valid mov.f32 score45, 0fff800000;\n"
      "setp.le.s32 valid, 88, %112;\n"
      "@!valid mov.f32 score46, 0fff800000;\n"
      "setp.le.s32 valid, 89, %112;\n"
      "@!valid mov.f32 score47, 0fff800000;\n"
      "setp.le.s32 valid, 96, %111;\n"
      "@!valid mov.f32 score48, 0fff800000;\n"
      "setp.le.s32 valid, 97, %111;\n"
      "@!valid mov.f32 score49, 0fff800000;\n"
      "setp.le.s32 valid, 96, %112;\n"
      "@!valid mov.f32 score50, 0fff800000;\n"
      "setp.le.s32 valid, 97, %112;\n"
      "@!valid mov.f32 score51, 0fff800000;\n"
      "setp.le.s32 valid, 104, %111;\n"
      "@!valid mov.f32 score52, 0fff800000;\n"
      "setp.le.s32 valid, 105, %111;\n"
      "@!valid mov.f32 score53, 0fff800000;\n"
      "setp.le.s32 valid, 104, %112;\n"
      "@!valid mov.f32 score54, 0fff800000;\n"
      "setp.le.s32 valid, 105, %112;\n"
      "@!valid mov.f32 score55, 0fff800000;\n"
      "setp.le.s32 valid, 112, %111;\n"
      "@!valid mov.f32 score56, 0fff800000;\n"
      "setp.le.s32 valid, 113, %111;\n"
      "@!valid mov.f32 score57, 0fff800000;\n"
      "setp.le.s32 valid, 112, %112;\n"
      "@!valid mov.f32 score58, 0fff800000;\n"
      "setp.le.s32 valid, 113, %112;\n"
      "@!valid mov.f32 score59, 0fff800000;\n"
      "setp.le.s32 valid, 120, %111;\n"
      "@!valid mov.f32 score60, 0fff800000;\n"
      "setp.le.s32 valid, 121, %111;\n"
      "@!valid mov.f32 score61, 0fff800000;\n"
      "setp.le.s32 valid, 120, %112;\n"
      "@!valid mov.f32 score62, 0fff800000;\n"
      "setp.le.s32 valid, 121, %112;\n"
      "@!valid mov.f32 score63, 0fff800000;\n"
      "L_MASK_DONE:\n"
      "@first bra L_REBASE;\n"
      "bra L_EXP;\n"
      "L_REBASE:\n"
      "max.f32 m0, score0, score1;\n"
      "max.f32 m1, score2, score3;\n"
      "max.f32 ftmp, score4, score5;\n"
      "max.f32 m0, m0, ftmp;\n"
      "max.f32 ftmp, score6, score7;\n"
      "max.f32 m1, m1, ftmp;\n"
      "max.f32 ftmp, score8, score9;\n"
      "max.f32 m0, m0, ftmp;\n"
      "max.f32 ftmp, score10, score11;\n"
      "max.f32 m1, m1, ftmp;\n"
      "max.f32 ftmp, score12, score13;\n"
      "max.f32 m0, m0, ftmp;\n"
      "max.f32 ftmp, score14, score15;\n"
      "max.f32 m1, m1, ftmp;\n"
      "max.f32 ftmp, score16, score17;\n"
      "max.f32 m0, m0, ftmp;\n"
      "max.f32 ftmp, score18, score19;\n"
      "max.f32 m1, m1, ftmp;\n"
      "max.f32 ftmp, score20, score21;\n"
      "max.f32 m0, m0, ftmp;\n"
      "max.f32 ftmp, score22, score23;\n"
      "max.f32 m1, m1, ftmp;\n"
      "max.f32 ftmp, score24, score25;\n"
      "max.f32 m0, m0, ftmp;\n"
      "max.f32 ftmp, score26, score27;\n"
      "max.f32 m1, m1, ftmp;\n"
      "max.f32 ftmp, score28, score29;\n"
      "max.f32 m0, m0, ftmp;\n"
      "max.f32 ftmp, score30, score31;\n"
      "max.f32 m1, m1, ftmp;\n"
      "max.f32 ftmp, score32, score33;\n"
      "max.f32 m0, m0, ftmp;\n"
      "max.f32 ftmp, score34, score35;\n"
      "max.f32 m1, m1, ftmp;\n"
      "max.f32 ftmp, score36, score37;\n"
      "max.f32 m0, m0, ftmp;\n"
      "max.f32 ftmp, score38, score39;\n"
      "max.f32 m1, m1, ftmp;\n"
      "max.f32 ftmp, score40, score41;\n"
      "max.f32 m0, m0, ftmp;\n"
      "max.f32 ftmp, score42, score43;\n"
      "max.f32 m1, m1, ftmp;\n"
      "max.f32 ftmp, score44, score45;\n"
      "max.f32 m0, m0, ftmp;\n"
      "max.f32 ftmp, score46, score47;\n"
      "max.f32 m1, m1, ftmp;\n"
      "max.f32 ftmp, score48, score49;\n"
      "max.f32 m0, m0, ftmp;\n"
      "max.f32 ftmp, score50, score51;\n"
      "max.f32 m1, m1, ftmp;\n"
      "max.f32 ftmp, score52, score53;\n"
      "max.f32 m0, m0, ftmp;\n"
      "max.f32 ftmp, score54, score55;\n"
      "max.f32 m1, m1, ftmp;\n"
      "max.f32 ftmp, score56, score57;\n"
      "max.f32 m0, m0, ftmp;\n"
      "max.f32 ftmp, score58, score59;\n"
      "max.f32 m1, m1, ftmp;\n"
      "max.f32 ftmp, score60, score61;\n"
      "max.f32 m0, m0, ftmp;\n"
      "max.f32 ftmp, score62, score63;\n"
      "max.f32 m1, m1, ftmp;\n"
      "mov.b32 shuffle, m0;\n"
      "shfl.sync.bfly.b32 shuffle, shuffle, 1, 31, -1;\n"
      "mov.b32 ftmp, shuffle;\n"
      "max.f32 m0, m0, ftmp;\n"
      "mov.b32 shuffle, m0;\n"
      "shfl.sync.bfly.b32 shuffle, shuffle, 2, 31, -1;\n"
      "mov.b32 ftmp, shuffle;\n"
      "max.f32 m0, m0, ftmp;\n"
      "mov.b32 shuffle, m1;\n"
      "shfl.sync.bfly.b32 shuffle, shuffle, 1, 31, -1;\n"
      "mov.b32 ftmp, shuffle;\n"
      "max.f32 m1, m1, ftmp;\n"
      "mov.b32 shuffle, m1;\n"
      "shfl.sync.bfly.b32 shuffle, shuffle, 2, 31, -1;\n"
      "mov.b32 ftmp, shuffle;\n"
      "max.f32 m1, m1, ftmp;\n"
      "mul.f32 next0, m0, %105;\n"
      "mul.f32 next1, m1, %105;\n"
      "max.f32 next0, next0, %68;\n"
      "max.f32 next1, next1, %69;\n"
      "sub.f32 alpha0, %68, next0;\n"
      "sub.f32 alpha1, %69, next1;\n"
      "ex2.approx.ftz.f32 alpha0, alpha0;\n"
      "ex2.approx.ftz.f32 alpha1, alpha1;\n"
      "mov.f32 %68, next0;\n"
      "mov.f32 %69, next1;\n"
      "setp.eq.u32 rescale, 0, 0;\n"
      "L_EXP:\n"
      "neg.f32 neg0, %68;\n"
      "neg.f32 neg1, %69;\n"
      "fma.rn.f32 x, score0, %105, neg0;\n"
      "fma.rn.f32 y, score1, %105, neg0;\n"
      "ex2.approx.ftz.f32 x, x;\n"
      "ex2.approx.ftz.f32 y, y;\n"
      "cvt.rn.f16x2.f32 %36, y, x;\n"
      "fma.rn.f32 x, score2, %105, neg1;\n"
      "fma.rn.f32 y, score3, %105, neg1;\n"
      "ex2.approx.ftz.f32 x, x;\n"
      "ex2.approx.ftz.f32 y, y;\n"
      "cvt.rn.f16x2.f32 %37, y, x;\n"
      "fma.rn.f32 x, score4, %105, neg0;\n"
      "fma.rn.f32 y, score5, %105, neg0;\n"
      "ex2.approx.ftz.f32 x, x;\n"
      "ex2.approx.ftz.f32 y, y;\n"
      "cvt.rn.f16x2.f32 %38, y, x;\n"
      "fma.rn.f32 x, score6, %105, neg1;\n"
      "fma.rn.f32 y, score7, %105, neg1;\n"
      "ex2.approx.ftz.f32 x, x;\n"
      "ex2.approx.ftz.f32 y, y;\n"
      "cvt.rn.f16x2.f32 %39, y, x;\n"
      "fma.rn.f32 x, score8, %105, neg0;\n"
      "fma.rn.f32 y, score9, %105, neg0;\n"
      "ex2.approx.ftz.f32 x, x;\n"
      "ex2.approx.ftz.f32 y, y;\n"
      "cvt.rn.f16x2.f32 %40, y, x;\n"
      "fma.rn.f32 x, score10, %105, neg1;\n"
      "fma.rn.f32 y, score11, %105, neg1;\n"
      "ex2.approx.ftz.f32 x, x;\n"
      "ex2.approx.ftz.f32 y, y;\n"
      "cvt.rn.f16x2.f32 %41, y, x;\n"
      "fma.rn.f32 x, score12, %105, neg0;\n"
      "fma.rn.f32 y, score13, %105, neg0;\n"
      "ex2.approx.ftz.f32 x, x;\n"
      "ex2.approx.ftz.f32 y, y;\n"
      "cvt.rn.f16x2.f32 %42, y, x;\n"
      "fma.rn.f32 x, score14, %105, neg1;\n"
      "fma.rn.f32 y, score15, %105, neg1;\n"
      "ex2.approx.ftz.f32 x, x;\n"
      "ex2.approx.ftz.f32 y, y;\n"
      "cvt.rn.f16x2.f32 %43, y, x;\n"
      "fma.rn.f32 x, score16, %105, neg0;\n"
      "fma.rn.f32 y, score17, %105, neg0;\n"
      "ex2.approx.ftz.f32 x, x;\n"
      "ex2.approx.ftz.f32 y, y;\n"
      "cvt.rn.f16x2.f32 %44, y, x;\n"
      "fma.rn.f32 x, score18, %105, neg1;\n"
      "fma.rn.f32 y, score19, %105, neg1;\n"
      "ex2.approx.ftz.f32 x, x;\n"
      "ex2.approx.ftz.f32 y, y;\n"
      "cvt.rn.f16x2.f32 %45, y, x;\n"
      "fma.rn.f32 x, score20, %105, neg0;\n"
      "fma.rn.f32 y, score21, %105, neg0;\n"
      "ex2.approx.ftz.f32 x, x;\n"
      "ex2.approx.ftz.f32 y, y;\n"
      "cvt.rn.f16x2.f32 %46, y, x;\n"
      "fma.rn.f32 x, score22, %105, neg1;\n"
      "fma.rn.f32 y, score23, %105, neg1;\n"
      "ex2.approx.ftz.f32 x, x;\n"
      "ex2.approx.ftz.f32 y, y;\n"
      "cvt.rn.f16x2.f32 %47, y, x;\n"
      "fma.rn.f32 x, score24, %105, neg0;\n"
      "fma.rn.f32 y, score25, %105, neg0;\n"
      "ex2.approx.ftz.f32 x, x;\n"
      "ex2.approx.ftz.f32 y, y;\n"
      "cvt.rn.f16x2.f32 %48, y, x;\n"
      "fma.rn.f32 x, score26, %105, neg1;\n"
      "fma.rn.f32 y, score27, %105, neg1;\n"
      "ex2.approx.ftz.f32 x, x;\n"
      "ex2.approx.ftz.f32 y, y;\n"
      "cvt.rn.f16x2.f32 %49, y, x;\n"
      "fma.rn.f32 x, score28, %105, neg0;\n"
      "fma.rn.f32 y, score29, %105, neg0;\n"
      "ex2.approx.ftz.f32 x, x;\n"
      "ex2.approx.ftz.f32 y, y;\n"
      "cvt.rn.f16x2.f32 %50, y, x;\n"
      "fma.rn.f32 x, score30, %105, neg1;\n"
      "fma.rn.f32 y, score31, %105, neg1;\n"
      "ex2.approx.ftz.f32 x, x;\n"
      "ex2.approx.ftz.f32 y, y;\n"
      "cvt.rn.f16x2.f32 %51, y, x;\n"
      "fma.rn.f32 x, score32, %105, neg0;\n"
      "fma.rn.f32 y, score33, %105, neg0;\n"
      "ex2.approx.ftz.f32 x, x;\n"
      "ex2.approx.ftz.f32 y, y;\n"
      "cvt.rn.f16x2.f32 %52, y, x;\n"
      "fma.rn.f32 x, score34, %105, neg1;\n"
      "fma.rn.f32 y, score35, %105, neg1;\n"
      "ex2.approx.ftz.f32 x, x;\n"
      "ex2.approx.ftz.f32 y, y;\n"
      "cvt.rn.f16x2.f32 %53, y, x;\n"
      "fma.rn.f32 x, score36, %105, neg0;\n"
      "fma.rn.f32 y, score37, %105, neg0;\n"
      "ex2.approx.ftz.f32 x, x;\n"
      "ex2.approx.ftz.f32 y, y;\n"
      "cvt.rn.f16x2.f32 %54, y, x;\n"
      "fma.rn.f32 x, score38, %105, neg1;\n"
      "fma.rn.f32 y, score39, %105, neg1;\n"
      "ex2.approx.ftz.f32 x, x;\n"
      "ex2.approx.ftz.f32 y, y;\n"
      "cvt.rn.f16x2.f32 %55, y, x;\n"
      "fma.rn.f32 x, score40, %105, neg0;\n"
      "fma.rn.f32 y, score41, %105, neg0;\n"
      "ex2.approx.ftz.f32 x, x;\n"
      "ex2.approx.ftz.f32 y, y;\n"
      "cvt.rn.f16x2.f32 %56, y, x;\n"
      "fma.rn.f32 x, score42, %105, neg1;\n"
      "fma.rn.f32 y, score43, %105, neg1;\n"
      "ex2.approx.ftz.f32 x, x;\n"
      "ex2.approx.ftz.f32 y, y;\n"
      "cvt.rn.f16x2.f32 %57, y, x;\n"
      "fma.rn.f32 x, score44, %105, neg0;\n"
      "fma.rn.f32 y, score45, %105, neg0;\n"
      "ex2.approx.ftz.f32 x, x;\n"
      "ex2.approx.ftz.f32 y, y;\n"
      "cvt.rn.f16x2.f32 %58, y, x;\n"
      "fma.rn.f32 x, score46, %105, neg1;\n"
      "fma.rn.f32 y, score47, %105, neg1;\n"
      "ex2.approx.ftz.f32 x, x;\n"
      "ex2.approx.ftz.f32 y, y;\n"
      "cvt.rn.f16x2.f32 %59, y, x;\n"
      "fma.rn.f32 x, score48, %105, neg0;\n"
      "fma.rn.f32 y, score49, %105, neg0;\n"
      "ex2.approx.ftz.f32 x, x;\n"
      "ex2.approx.ftz.f32 y, y;\n"
      "cvt.rn.f16x2.f32 %60, y, x;\n"
      "fma.rn.f32 x, score50, %105, neg1;\n"
      "fma.rn.f32 y, score51, %105, neg1;\n"
      "ex2.approx.ftz.f32 x, x;\n"
      "ex2.approx.ftz.f32 y, y;\n"
      "cvt.rn.f16x2.f32 %61, y, x;\n"
      "fma.rn.f32 x, score52, %105, neg0;\n"
      "fma.rn.f32 y, score53, %105, neg0;\n"
      "ex2.approx.ftz.f32 x, x;\n"
      "ex2.approx.ftz.f32 y, y;\n"
      "cvt.rn.f16x2.f32 %62, y, x;\n"
      "fma.rn.f32 x, score54, %105, neg1;\n"
      "fma.rn.f32 y, score55, %105, neg1;\n"
      "ex2.approx.ftz.f32 x, x;\n"
      "ex2.approx.ftz.f32 y, y;\n"
      "cvt.rn.f16x2.f32 %63, y, x;\n"
      "fma.rn.f32 x, score56, %105, neg0;\n"
      "fma.rn.f32 y, score57, %105, neg0;\n"
      "ex2.approx.ftz.f32 x, x;\n"
      "ex2.approx.ftz.f32 y, y;\n"
      "cvt.rn.f16x2.f32 %64, y, x;\n"
      "fma.rn.f32 x, score58, %105, neg1;\n"
      "fma.rn.f32 y, score59, %105, neg1;\n"
      "ex2.approx.ftz.f32 x, x;\n"
      "ex2.approx.ftz.f32 y, y;\n"
      "cvt.rn.f16x2.f32 %65, y, x;\n"
      "fma.rn.f32 x, score60, %105, neg0;\n"
      "fma.rn.f32 y, score61, %105, neg0;\n"
      "ex2.approx.ftz.f32 x, x;\n"
      "ex2.approx.ftz.f32 y, y;\n"
      "cvt.rn.f16x2.f32 %66, y, x;\n"
      "fma.rn.f32 x, score62, %105, neg1;\n"
      "fma.rn.f32 y, score63, %105, neg1;\n"
      "ex2.approx.ftz.f32 x, x;\n"
      "ex2.approx.ftz.f32 y, y;\n"
      "cvt.rn.f16x2.f32 %67, y, x;\n"
      "max.f16x2 mx0, %36, %37;\n"
      "max.f16x2 mx1, %38, %39;\n"
      "max.f16x2 mx2, %40, %41;\n"
      "max.f16x2 mx3, %42, %43;\n"
      "max.f16x2 mx4, %44, %45;\n"
      "max.f16x2 mx5, %46, %47;\n"
      "max.f16x2 mx6, %48, %49;\n"
      "max.f16x2 mx7, %50, %51;\n"
      "max.f16x2 mx8, %52, %53;\n"
      "max.f16x2 mx9, %54, %55;\n"
      "max.f16x2 mx10, %56, %57;\n"
      "max.f16x2 mx11, %58, %59;\n"
      "max.f16x2 mx12, %60, %61;\n"
      "max.f16x2 mx13, %62, %63;\n"
      "max.f16x2 mx14, %64, %65;\n"
      "max.f16x2 mx15, %66, %67;\n"
      "max.f16x2 mx0, mx0, mx1;\n"
      "max.f16x2 mx1, mx2, mx3;\n"
      "max.f16x2 mx2, mx4, mx5;\n"
      "max.f16x2 mx3, mx6, mx7;\n"
      "max.f16x2 mx4, mx8, mx9;\n"
      "max.f16x2 mx5, mx10, mx11;\n"
      "max.f16x2 mx6, mx12, mx13;\n"
      "max.f16x2 mx7, mx14, mx15;\n"
      "max.f16x2 mx0, mx0, mx1;\n"
      "max.f16x2 mx1, mx2, mx3;\n"
      "max.f16x2 mx2, mx4, mx5;\n"
      "max.f16x2 mx3, mx6, mx7;\n"
      "max.f16x2 mx0, mx0, mx1;\n"
      "max.f16x2 mx1, mx2, mx3;\n"
      "max.f16x2 mx0, mx0, mx1;\n"
      "mov.b32 threshold, 0x74007400;\n"
      "set.gt.u32.f16x2 bits, mx0, threshold;\n"
      "setp.ne.u32 overflow, bits, 0;\n"
      // Each warp rebases its own rows, and every path still reaches the single wgmma wait below.
      "vote.sync.any.pred overflow, overflow, -1;\n"
      "@overflow bra L_REBASE;\n"
      "wgmma.wait_group.sync.aligned 0;\n"
      "@!rescale bra L_DONE;\n"
      "mul.f32 %0, %0, alpha0;\n"
      "mul.f32 %1, %1, alpha0;\n"
      "mul.f32 %2, %2, alpha1;\n"
      "mul.f32 %3, %3, alpha1;\n"
      "mul.f32 %4, %4, alpha0;\n"
      "mul.f32 %5, %5, alpha0;\n"
      "mul.f32 %6, %6, alpha1;\n"
      "mul.f32 %7, %7, alpha1;\n"
      "mul.f32 %8, %8, alpha0;\n"
      "mul.f32 %9, %9, alpha0;\n"
      "mul.f32 %10, %10, alpha1;\n"
      "mul.f32 %11, %11, alpha1;\n"
      "mul.f32 %12, %12, alpha0;\n"
      "mul.f32 %13, %13, alpha0;\n"
      "mul.f32 %14, %14, alpha1;\n"
      "mul.f32 %15, %15, alpha1;\n"
      "mul.f32 %16, %16, alpha0;\n"
      "mul.f32 %17, %17, alpha0;\n"
      "mul.f32 %18, %18, alpha1;\n"
      "mul.f32 %19, %19, alpha1;\n"
      "mul.f32 %20, %20, alpha0;\n"
      "mul.f32 %21, %21, alpha0;\n"
      "mul.f32 %22, %22, alpha1;\n"
      "mul.f32 %23, %23, alpha1;\n"
      "mul.f32 %24, %24, alpha0;\n"
      "mul.f32 %25, %25, alpha0;\n"
      "mul.f32 %26, %26, alpha1;\n"
      "mul.f32 %27, %27, alpha1;\n"
      "mul.f32 %28, %28, alpha0;\n"
      "mul.f32 %29, %29, alpha0;\n"
      "mul.f32 %30, %30, alpha1;\n"
      "mul.f32 %31, %31, alpha1;\n"
      "mul.f32 %32, %32, alpha0;\n"
      "mul.f32 %33, %33, alpha0;\n"
      "mul.f32 %34, %34, alpha1;\n"
      "mul.f32 %35, %35, alpha1;\n"
      "L_DONE:\n"
      "}\n"
      : "+f"(o[0]), "+f"(o[1]), "+f"(o[2]), "+f"(o[3]), "+f"(o[4]), "+f"(o[5]),
        "+f"(o[6]), "+f"(o[7]), "+f"(o[8]), "+f"(o[9]), "+f"(o[10]), "+f"(o[11]),
        "+f"(o[12]), "+f"(o[13]), "+f"(o[14]), "+f"(o[15]), "+f"(o[16]), "+f"(o[17]),
        "+f"(o[18]), "+f"(o[19]), "+f"(o[20]), "+f"(o[21]), "+f"(o[22]), "+f"(o[23]),
        "+f"(o[24]), "+f"(o[25]), "+f"(o[26]), "+f"(o[27]), "+f"(o[28]), "+f"(o[29]),
        "+f"(o[30]), "+f"(o[31]), "+f"(o[32]), "+f"(o[33]), "+f"(o[34]), "+f"(o[35]),
        "+r"(next[0][0]), "+r"(next[0][1]), "+r"(next[0][2]), "+r"(next[0][3]), "+r"(next[1][0]), "+r"(next[1][1]),
        "+r"(next[1][2]), "+r"(next[1][3]), "+r"(next[2][0]), "+r"(next[2][1]), "+r"(next[2][2]), "+r"(next[2][3]),
        "+r"(next[3][0]), "+r"(next[3][1]), "+r"(next[3][2]), "+r"(next[3][3]), "+r"(next[4][0]), "+r"(next[4][1]),
        "+r"(next[4][2]), "+r"(next[4][3]), "+r"(next[5][0]), "+r"(next[5][1]), "+r"(next[5][2]), "+r"(next[5][3]),
        "+r"(next[6][0]), "+r"(next[6][1]), "+r"(next[6][2]), "+r"(next[6][3]), "+r"(next[7][0]), "+r"(next[7][1]),
        "+r"(next[7][2]), "+r"(next[7][3]), "+f"(base0), "+f"(base1)
      : "r"(previous[0][0]), "r"(previous[0][1]), "r"(previous[0][2]), "r"(previous[0][3]), "r"(previous[1][0]), "r"(previous[1][1]),
        "r"(previous[1][2]), "r"(previous[1][3]), "r"(previous[2][0]), "r"(previous[2][1]), "r"(previous[2][2]), "r"(previous[2][3]),
        "r"(previous[3][0]), "r"(previous[3][1]), "r"(previous[3][2]), "r"(previous[3][3]), "r"(previous[4][0]), "r"(previous[4][1]),
        "r"(previous[4][2]), "r"(previous[4][3]), "r"(previous[5][0]), "r"(previous[5][1]), "r"(previous[5][2]), "r"(previous[5][3]),
        "r"(previous[6][0]), "r"(previous[6][1]), "r"(previous[6][2]), "r"(previous[6][3]), "r"(previous[7][0]), "r"(previous[7][1]),
        "r"(previous[7][2]), "r"(previous[7][3]), "l"(query), "l"(key), "l"(value), "f"(scale),
        "r"(first), "r"(vwait), "r"(empty), "r"(lane_zero), "r"(masked), "r"(limit0),
        "r"(limit1), "r"(qa[0]), "r"(qa[1]), "r"(qa[2]), "r"(qa[3]), "r"(qa[4]), "r"(qa[5]), "r"(qa[6]), "r"(qa[7])
      : "memory");
}

// These uses keep completed matrix results after the asynchronous wait.
template <int N>
__device__ __forceinline__ void complete_fence(float (&a)[N]) {
  #pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}

template <bool PS1>
__global__ void __launch_bounds__(ZT, 1) fa3_kernel(Params p) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024 - (smem_u32(smem_raw) & 1023)) & 1023);
  uint8_t* sVh = smem + ZS * ZSB;                                  // This buffer holds FP16 values as [ZV][2 heads][9 dim blocks][WT][8] in the unswizzled wgmma layout.
  uint8_t* sQ = sVh + ZV * 2 * VHB;                                // This buffer holds FP8 queries as [2][64][64] with the 64-byte swizzle.
  int* sPT = reinterpret_cast<int*>(sQ + 2 * 64 * 64);            // Each producer warp owns ZR page-table slots of 32 rows.
  uint64_t* full = reinterpret_cast<uint64_t*>(sPT + 2 * ZR * 64);
  uint64_t* empty = full + ZS;
  uint64_t* vfull = empty + ZS;
  uint64_t* vempty = vfull + ZV;

  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int cta = blockIdx.x, hg = blockIdx.z;
  const int L = p.L, G = p.G, GL = G * L, RR = 2 * GL;
  const int U = flat_prefix(p, p.B, lane), N = min(p.flat, U);
  if (cta >= N) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    return;
  }
  const int ua = cta * U / N, ue = (cta + 1) * U / N;
  int P0;
  const int b0 = flat_find(p, ua, lane, P0), ntiles = flat_tiles(p, b0, P0, ua, ue);
  if (ntiles == 0) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    return;
  }
  const int sh = p.page_shift, pmask = (1 << sh) - 1;
  if (tid == 0) {
    for (int s = 0; s < ZS; ++s) {
      mbar_init(&full[s], 128);
      mbar_init(&empty[s], 8);
    }
    for (int v = 0; v < ZV; ++v) {
      mbar_init(&vfull[v], 128);
      mbar_init(&vempty[v], 8);
    }
  }
  auto fetch_pt = [&](const Piece& q, const int* pt, int pw) {
    int v[ZR - 1];
    #pragma unroll
    for (int k = 0; k < ZR - 1; ++k) {
      const int pos = q.cs + k * WT + pw * 32 + lane;
      v[k] = k < q.nt && pos < q.ce ? (PS1 ? pt[pos] : pt[pos >> sh]) : 0;
    }
    #pragma unroll
    for (int k = 0; k < ZR - 1; ++k) sPT[(pw * ZR + k) * 32 + lane] = v[k];
  };
  if (warp >= 8) fetch_pt(flat_piece(p, p.seq_lens[b0], P0, ua, ue), p.page_table + (size_t)b0 * p.pt_stride, warp - 8);
  __syncthreads();
  // The prep kernel writes the queries and new cache rows, so nothing reads them before it finishes.
  asm volatile("griddepcontrol.wait;" ::: "memory");

  if (warp >= 8) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 72;\n" ::: "memory");
    const int pw = warp - 8;
    int* wPT = sPT + pw * ZR * 32;
    const unsigned rowB = p.Hkv * 64;
    const uint8_t* kbase = p.kc + hg * 128 + (lane & 7) * 16;
    const uint8_t* vbase = p.vc + hg * 128 + (lane & 7) * 16;
    // Each producer warp owns 32 rows through loading and conversion.
    int b = b0, P = P0, k0 = 0;
    Piece q = flat_piece(p, p.seq_lens[b0], P0, ua, ue);
    const int* pt = p.page_table + (size_t)b0 * p.pt_stride;
    for (int k = 0; k < ntiles + ZD; ++k) {
      if (k < ntiles) {
        if (k == k0 + q.nt) {
          P += q.u;
          ++b;
          k0 = k;
          q = flat_piece(p, p.seq_lens[b], P, ua, ue);
          pt = p.page_table + (size_t)b * p.pt_stride;
          fetch_pt(q, pt, pw);
        }
        const int kl = k - k0, st = k % ZS, t0 = q.cs + kl * WT + pw * 32;
        if (k >= ZS) mbar_wait(&empty[st], ((k / ZS) & 1) ^ 1);
        int row = 0;
        if (t0 + lane < q.ce) {
          const int pg = wPT[(kl % ZR) * 32 + lane];
          row = PS1 ? pg : (pg << sh) + ((t0 + lane) & pmask);
        }
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
          const int tok = 4 * u + (lane >> 3);
          const unsigned r = __shfl_sync(0xffffffffu, row, tok);
          const int bytes = t0 + tok < q.ce ? 16 : 0;
          const size_t off = (size_t)r * rowB;
          cp_async16(smem + st * ZSB + sw128(pw * 32 + tok, lane & 7), kbase + off, bytes);
          cp_async16(smem + st * ZSB + WTB + sw128(pw * 32 + tok, lane & 7), vbase + off, bytes);
        }
        cp_async_arrive(&full[st]);
        const int kp = kl + ZR - 1, pos = q.cs + kp * WT + pw * 32 + lane;
        if (kp < q.nt && pos < q.ce) cp_async4(wPT + (kp % ZR) * 32 + lane, PS1 ? pt + pos : pt + (pos >> sh));
      }
      cp_commit();
      const int kc = k - ZD;
      if (kc >= 0) {
        cp_wait<ZD>();
        // Each warp reads only rows that its own copy instructions fill.
        __syncwarp();
        if (kc >= ZV) mbar_wait(&vempty[kc % ZV], ((kc / ZV) & 1) ^ 1);
        const int vt = pw * 32 + lane;
        const uint8_t* src = smem + (kc % ZS) * ZSB + WTB;
        uint4 w[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) w[c] = *reinterpret_cast<const uint4*>(src + sw128(vt, c));
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
          const int vh = c >> 2, q = c & 3;
          uint8_t* dst = sVh + ((kc % ZV) * 2 + vh) * VHB + (2 * q) * WT * 16 + vt * 16;
          *reinterpret_cast<uint4*>(dst) = make_uint4(e4m3x2_lo(w[c].x), e4m3x2_hi(w[c].x), e4m3x2_lo(w[c].y), e4m3x2_hi(w[c].y));
          *reinterpret_cast<uint4*>(dst + WT * 16) = make_uint4(e4m3x2_lo(w[c].z), e4m3x2_hi(w[c].z), e4m3x2_lo(w[c].w), e4m3x2_hi(w[c].w));
        }
        fence_async_smem();
        mbar_arrive(&vfull[kc % ZV]);
      }
    }
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 216;\n" ::: "memory");
    const int kh = __shfl_sync(0xffffffffu, warp >> 2, 0), wi = warp & 3, ct = tid & 127;
    const int g = lane >> 2, t = lane & 3;
    const int r0 = wi * 16 + g, r1 = r0 + 8;
    const float qks = p.qk_scale * *p.k_scale;
    auto load_q = [&](int b) {
      const uint8_t* qsrc = p.qbuf + (((size_t)b * (p.Hkv / 2) + hg) * 2 + kh) * 4096;
      uint8_t* qh = sQ + kh * 4096;
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int c = ct + h * 128, rr = c >> 2;
        cp_async16(qh + rr * 64 + (((c & 3) ^ ((rr >> 1) & 3)) << 4), qsrc + c * 16, 16);
      }
      cp_commit();
    };
    load_q(b0);
    for (int c = ct; c < ZV * WT; c += 128)
      *reinterpret_cast<uint4*>(sVh + ((c / WT) * 2 + kh) * VHB + 8 * WT * 16 + (c % WT) * 16) = make_uint4(0x3c003c00u, 0x3c003c00u, 0x3c003c00u, 0x3c003c00u);
    cp_wait<0>();
    fence_async_smem();
    named_sync(1 + kh, 128);
    const uint64_t kdesc0 = smem_desc(smem + kh * 64, 16, 1024);
    const uint64_t vdesc0 = smem_desc(sVh + kh * VHB, 128, WT * 16, 0);
    const int j0 = r0 / G, j1 = r1 / G;
    // The first tile clears persistent accumulators when each later piece starts.
    float o[36] = {};
    uint32_t pA[8][4] = {}, pB[8][4] = {};
    float base0, base1;
    const uint64_t qdesc = smem_desc(sQ + kh * 4096, 16, 512, 2);
    int kb = 0, cs, ce;
    // Each thread holds its rows of the FP8 query in the register layout of the key product.
    uint32_t qa[8];
    auto load_qa = [&]() {
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int row = (i & 1) ? r1 : r0, d = (i >> 2) * 32 + ((i >> 1) & 1) * 16 + t * 4;
        qa[i] = *reinterpret_cast<const uint32_t*>(sQ + kh * 4096 + row * 64 + (((d >> 4) ^ ((row >> 1) & 3)) << 4) + (d & 15));
      }
    };
    load_qa();
    int b = b0, P = P0, seq = p.seq_lens[b0];
    auto store = [&](int r, float m0, float m1) {
      const size_t prow = ((size_t)hg * (p.flat + p.B - 1) + cta + r) * RR + kh * GL;
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int row = h ? r1 : r0;
        if (row < GL) {
          float2* dst = reinterpret_cast<float2*>(p.part_o + (prow + row) * 64);
          #pragma unroll
          for (int i = 0; i < 8; ++i) dst[4 * i + t] = make_float2(o[4 * i + 2 * h], o[4 * i + 2 * h + 1]);
          const float l = o[32 + 2 * h];
          if (t == 0) reinterpret_cast<float2*>(p.part_ml)[prow + row] = make_float2(l > 0.f ? (h ? m1 : m0) : NEG_INF, l);
        }
      }
    };
    auto step = [&](int k, const uint32_t (&previous)[8][4], uint32_t (&next)[8][4], bool first) {
      mbar_wait(&full[k % ZS], (k / ZS) & 1);
      // The asm waits for the previous values after the key product issue; bit 0 holds the parity.
      const int vw = first ? 0 : (int)(smem_u32(&vfull[(k - 1) % ZV]) | (((k - 1) / ZV) & 1));
      const uint64_t key = kdesc0 + (k % ZS) * (ZSB >> 4);
      const uint64_t value = vdesc0 + ((!first ? k - 1 : 0) % ZV) * ((2 * VHB) >> 4);
      const int start = cs + (k - kb) * WT;
      const int masked = start + WT - 1 > min(seq, ce - 1);
      const int limit0 = min(seq + j0, ce - 1) - start - 2 * t;
      const int limit1 = min(seq + j1, ce - 1) - start - 2 * t;
      complete_consumer_step(o, next, previous, base0, base1, qdesc, key, value, qks,
                            first, vw, smem_u32(&empty[k % ZS]), lane == 0, masked, limit0, limit1, qa);
      if (!first && lane == 0) mbar_arrive(&vempty[(k - 1) % ZV]);
    };
    auto last = [&](uint32_t (&pc)[8][4], int k) {
      mbar_wait(&vfull[k % ZV], (k / ZV) & 1);
      complete_fence(o);
      wg_fence();
      const uint64_t value = vdesc0 + (k % ZV) * ((2 * VHB) >> 4);
      #pragma unroll
      for (int kk = 0; kk < 8; ++kk) wgmma_pv72(o, pc[kk], value + kk * (256 >> 4));
      wg_commit();
      wg_wait<0>();
      complete_fence(o);
      if (lane == 0) mbar_arrive(&vempty[k % ZV]);
    };
    while (true) {
      const Piece q = flat_piece(p, seq, P, ua, ue);
      P += q.u;
      int nseq = 0;
      if (P < ue) {
        nseq = p.seq_lens[b + 1];
      }
      cs = q.cs;
      ce = q.ce;
      base0 = base1 = -1e30f;
      step(kb, pB, pA, true);
      const int ke = kb + q.nt;
      for (int k = kb + 1;; k += 2) {
        if (k >= ke) {
          last(pA, k - 1);
          break;
        }
        step(k, pA, pB, false);
        if (k + 1 >= ke) {
          last(pB, k);
          break;
        }
        step(k + 1, pB, pA, false);
      }
      store(b, base0, base1);
      kb = ke;
      if (P >= ue) break;
      // Other warps may still read sQ into qa, so the warpgroup syncs before it overwrites sQ.
      named_sync(1 + kh, 128);
      load_q(b + 1);
      cp_wait<0>();
      fence_async_smem();
      named_sync(1 + kh, 128);
      load_qa();
      ++b;
      seq = nseq;
    }
  }
}

template <bool PS1>
static Variant fa3_variant() {
  return {reinterpret_cast<const void*>(fa3_kernel<PS1>), ZT, 1024 + ZS * ZSB + ZV * 2 * VHB + 2 * 64 * 64 + 2 * ZR * 64 * 4 + (2 * ZS + 2 * ZV) * 8};
}

constexpr int MIN_FULL_CHUNK = 512;

static int splits_for(const Variant& v, int batch, int hgs) {
  static int sms = 0;
  if (!sms) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  }
  cudaFuncSetAttribute(v.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)v.smem);
  cudaFuncSetAttribute(v.fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  int per_sm = 0;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, v.fn, v.threads, v.smem);
  return std::max(1, sms * per_sm / (batch * hgs));
}

static void launch_pdl(const void* fn, dim3 grid, int threads, size_t smem, cudaStream_t stream, Params& p, int cluster = 0) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = dim3(threads);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  attr[1].id = cudaLaunchAttributeClusterDimension;
  attr[1].val.clusterDim.x = cluster;
  attr[1].val.clusterDim.y = 1;
  attr[1].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = cluster ? 2 : 1;
  void* args[] = {&p};
  cudaLaunchKernelExC(&cfg, fn, args);
}

int64_t run(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor seq_lens,
            torch::Tensor page_table, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale,
            torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor qbuf, torch::Tensor part_o, torch::Tensor part_ml,
            torch::Tensor out, int64_t L, int64_t Hq, int64_t Hkv, int64_t page_size, int64_t window,
            double qk_scale, bool rope, bool dry) {
  const int B = seq_lens.size(0), hgs = Hkv / 2, rows = Hq / Hkv * L;
  const bool short_range = window > 0 || B < 4;
  const bool wide = window == 0 && B * hgs >= 4;
  // Large batches over long contexts give each CTA many tiles, where the warp-specialized pipeline beats the two-CTA kernel.
  const bool pipelined = B >= 16 && page_table.size(1) * page_size >= 65536;
  const bool ps1 = page_size == 1;
  // Small batches use separate KV heads to shorten each block's attention work.
  bool fused_decode = L == 1 && rows == 8 && window > 0 && B * Hkv <= 4;
  const bool fused_verify = L == 8 && rows == 64 && window > 0 && B * Hkv <= 64;
  const bool split_heads = rows <= 8 && window > 0 && B * Hkv <= 4;
  const bool split_verify_heads = rows > 16 && short_range;
  int groups = split_heads || split_verify_heads ? Hkv : hgs;
  Variant v = rows <= 8 ? (split_heads ? dec_variant<1, 8, 4, 1>(ps1) : wide ? dec_variant<1, 4, 2>(ps1) : dec_variant<1, 8, 4>(ps1)) : rows <= 16 ? (wide ? dec_variant<2, 4, 2>(ps1) : dec_variant<2, 8, 4>(ps1))
              : short_range ? (page_size == 1 ? ver3_variant<true>() : ver3_variant<false>())
              : pipelined ? (page_size == 1 ? fa3_variant<true>() : fa3_variant<false>())
              : page_size == 1 ? ver_variant<true>() : ver_variant<false>();
  if (split_verify_heads) v = ps1 ? ver3_variant<true, 1>() : ver3_variant<false, 1>();
  if (fused_decode) v = dec_variant<1, 8, 4, 1, true>(ps1);
  if (fused_verify) v = ps1 ? ver3_variant<true, 1, true>() : ver3_variant<false, 1, true>();
  int nsplit = splits_for(v, B, groups);
  auto cluster_shift = [&](const Variant& w, int units, int& ns) {
    int c = 1;
    while (c * 2 <= std::min(ns, CMAX)) c *= 2;
    for (const int lo = std::min(c, 4); c >= lo; c /= 2) {
      cudaFuncSetAttribute(w.fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
      cudaLaunchConfig_t cfg = {};
      cfg.gridDim = dim3(c, B, units);
      cfg.blockDim = dim3(w.threads);
      cfg.dynamicSmemBytes = w.smem;
      cudaLaunchAttribute attr[1];
      attr[0].id = cudaLaunchAttributeClusterDimension;
      attr[0].val.clusterDim.x = c;
      attr[0].val.clusterDim.y = 1;
      attr[0].val.clusterDim.z = 1;
      cfg.attrs = attr;
      cfg.numAttrs = 1;
      int nc = 0;
      cudaOccupancyMaxActiveClusters(&nc, w.fn, &cfg);
      if (nc >= B * units) {
        ns = c;
        return __builtin_ctz(c);
      }
    }
    return -1;
  };
  int cshift = rows <= 16 && window > 0 ? cluster_shift(v, groups, nsplit) : -1;
  if (cshift < 0 && rows <= 8 && window > 0 && !split_heads) {
    const bool fuse = L == 1 && rows == 8;
    // One head per block permits smaller clusters when paired heads cannot fit.
    const Variant w = fuse ? dec_variant<1, 8, 4, 1, true>(ps1) : dec_variant<1, 8, 4, 1>(ps1);
    int ns = splits_for(w, B, Hkv);
    const int sh = cluster_shift(w, Hkv, ns);
    if (sh >= 0) {
      v = w;
      groups = Hkv;
      nsplit = ns;
      cshift = sh;
      // Fused blocks prepare queries and cache rows so this path needs no preparation launch.
      fused_decode = fuse;
    }
  }
  const int flat = rows > 16 && !short_range && pipelined ? splits_for(v, 1, hgs) : 0;
  // Each head pair needs flat + B - 1 partial slots.
  if (flat) nsplit = (flat + 2 * B - 2) / B;
  // Splits past the window's 64-key chunks hold no keys, and their idle CTAs delay combine and staged_o8 entry.
  if (fused_verify) nsplit = std::min(nsplit, (int)((window + L - 1 + 63) / 64));
  if (dry) return nsplit;
  if (fused_decode && (cshift == 1 || cshift == 4)) {
    v = cshift == 1 ? dec_variant<1, 8, 4, 1, true, 1>(ps1)
                    : dec_variant<1, 8, 4, 1, true, 4>(ps1);
    cudaFuncSetAttribute(v.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)v.smem);
    cudaFuncSetAttribute(v.fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(v.fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  }
  Params p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.positions = positions.data_ptr<int64_t>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.seq_lens = seq_lens.data_ptr<int>();
  p.page_table = page_table.data_ptr<int>();
  p.kc = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.inv_freq = rope ? inv_freq.data_ptr<float>() : nullptr;
  p.qbuf = reinterpret_cast<uint8_t*>(qbuf.data_ptr());
  p.part_o = part_o.data_ptr<float>();
  p.part_ml = part_ml.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.B = B;
  p.L = L;
  p.Hq = Hq;
  p.Hkv = Hkv;
  p.G = Hq / Hkv;
  p.qkv_stride = qkv.size(-1);
  p.pt_stride = page_table.size(1);
  p.page_shift = __builtin_ctzll(page_size);
  p.window = window;
  p.nsplit = nsplit;
  p.cshift = cshift;
  p.flat = flat;
  // Decode CTAs on full layers take at least MIN_FULL_CHUNK tokens, so each warp's pipeline runs several steps deep.
  p.min_chunk = rows <= 16 && window == 0 ? MIN_FULL_CHUNK : 64;
  p.qrows = rows <= 8 ? 8 : rows <= 16 ? 16 : 64;
  p.qfp8 = rows > 16;
  p.qk_scale = qk_scale;
  auto stream = at::cuda::getCurrentCUDAStream();
  if (fused_verify) {
    launch_pdl(v.fn, dim3(nsplit * 2, B, hgs), v.threads, v.smem, stream, p);
    // One sliding sequence merges each row in two warps, so 32 combine CTAs leave the free SMs to staged o.
    const int per_cta = B == 1 ? 4 : 8 / combine_warps(nsplit);
    launch_pdl(B == 1 ? reinterpret_cast<const void*>(combine_kernel<false, 32, true>) : nsplit <= 8 ? reinterpret_cast<const void*>(combine_kernel<false, 8>) : reinterpret_cast<const void*>(combine_kernel<>), dim3((B * hgs * 2 * rows + per_cta - 1) / per_cta), 256, 0, stream, p);
    return nsplit;
  }
  const int prep_rows = B * hgs * 2 * p.qrows + B * L * Hkv * 2;
  if (!fused_decode) {
    if (p.G % 4 == 0)
      launch_pdl(reinterpret_cast<const void*>(prep4_kernel), dim3((prep_rows + 31) / 32), 256, 0, stream, p);
    else
      launch_pdl(reinterpret_cast<const void*>(prep_kernel), dim3((prep_rows + 7) / 8), 256, 0, stream, p);
  }
  launch_pdl(v.fn, flat ? dim3(flat, 1, hgs) : dim3(split_verify_heads ? nsplit * 2 : nsplit, B, split_verify_heads ? hgs : groups), v.threads, v.smem, stream, p, cshift >= 0 ? nsplit : 0);
  if (cshift >= 0) return nsplit;
  const int per_cta = 8 / combine_warps(nsplit);
  // Short flat merges reduce register use so more blocks run together.
  const void* merge = flat && (flat + B - 1) / B + 1 <= 8 ? reinterpret_cast<const void*>(combine_kernel<true, 8>)
                    : flat ? reinterpret_cast<const void*>(combine_kernel<true>) : nsplit <= 8 ? reinterpret_cast<const void*>(combine_kernel<false, 8>) : reinterpret_cast<const void*>(combine_kernel<>);
  launch_pdl(merge, dim3((B * hgs * 2 * rows + per_cta - 1) / per_cta), 256, 0, stream, p);
  return nsplit;
}
"""

ATTN_CPP_SRC = """
int64_t run(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor seq_lens,
            torch::Tensor page_table, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale,
            torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor qbuf, torch::Tensor part_o, torch::Tensor part_ml,
            torch::Tensor out, int64_t L, int64_t Hq, int64_t Hkv, int64_t page_size, int64_t window,
            double qk_scale, bool rope, bool dry);
"""

# A literal build call lets each source use a separate build directory.
_attn_pool = ThreadPoolExecutor(1)
_attn_job = _attn_pool.submit(lambda: load_inline("muse_attn_decode_lean_d", cpp_sources=ATTN_CPP_SRC, cuda_sources=ATTN_CUDA_SRC, functions=["run"],
                   extra_cuda_cflags=["-O3", "-prec-div=false", "-prec-sqrt=false", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"], verbose=False))

LOG2E = 1.4426950408889634
_INV_FREQ = {}
_SPLITS = {}


def _inv_freq(theta, d, device):
    """This function computes RoPE frequencies exactly as SGLang's rotary embedding does and caches them per theta."""
    key = (theta, d, device)
    if key not in _INV_FREQ:
        _INV_FREQ[key] = 1.0 / (theta ** (torch.arange(0, d, 2, device=device).float() / d))
    return _INV_FREQ[key]


def _attn_fn(data: Inputs) -> torch.Tensor:
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    assert d == 64 and hkv % 2 == 0 and (hq // hkv) * length <= 64
    assert cfg["page_size"] & (cfg["page_size"] - 1) == 0
    qkv = data["qkv"]
    device = qkv.device
    rows = (hq // hkv) * length
    qrows = 8 if rows <= 8 else 16 if rows <= 16 else 64
    rope = bool(cfg["rope_theta"])
    out = torch.empty((batch, length, hq * d), dtype=torch.bfloat16, device=device)
    qbuf = torch.empty((batch * (hkv // 2) * 2 * qrows * 64 * (1 if rows > 16 else 2),), dtype=torch.uint8, device=device)
    args = [qkv, data["positions"], data["cache_loc"], data["seq_lens"], data["page_table"], data["k_cache"],
            data["v_cache"], data["k_scale"], data["v_scale"]]
    tail = [length, hq, hkv, cfg["page_size"], cfg["window"], cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, rope]
    # The kernel variant and split count depend on the window, page size, page-table width and shapes.
    key = (batch, rows, hkv, cfg["window"], cfg["page_size"], data["page_table"].shape[1])
    if key not in _SPLITS:
        _SPLITS[key] = _attn_ext.run(*args, qbuf, qbuf, qbuf, qbuf, out, *tail, True)
    slots = batch * (hkv // 2) * _SPLITS[key] * 2 * rows
    part_o = torch.empty((slots * 64,), dtype=torch.float32, device=device)
    part_ml = torch.empty((slots * 2,), dtype=torch.float32, device=device)
    inv_freq = _inv_freq(cfg["rope_theta"], d, device) if rope else part_ml
    nsplit = _attn_ext.run(*args, inv_freq, qbuf, part_o, part_ml, out, *tail, False)
    assert nsplit == _SPLITS[key]
    return out


LAYER_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cooperative_groups.h>

namespace cg = cooperative_groups;

// Kernels here start before the previous kernel in the stream ends, so they read its outputs only after this wait.
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

template <typename... KArgs, typename... Args>
void launch_k(bool pdl, void (*kernel)(KArgs...), int grid, int block, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(block);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...);
}

template <typename... KArgs, typename... Args>
void launch_pdl(void (*kernel)(KArgs...), int grid, int block, Args... args) {
  launch_k(true, kernel, grid, block, args...);
}

constexpr int O_STAGE_ROWS = 32;
constexpr int O_STAGE_BYTES = O_STAGE_ROWS * 2048;

__device__ __forceinline__ unsigned staged_o_addr(const void* p) {
  return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void staged_o_bar_wait(unsigned b) {
  asm volatile("{\n .reg .pred p;\n W%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n @!p bra W%=;\n}" ::"r"(b) : "memory");
}

// Weight copies overlap attention work before activation reads.
template <int ROWS>
__global__ void __launch_bounds__(256) staged_o_kernel(const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* x,
                                                    __nv_bfloat16* __restrict__ out) {
  extern __shared__ __align__(128) uint8_t sw[];
  static_assert(ROWS % 16 == 0, "The mma tiles cover 16 rows each.");
  __shared__ __align__(8) unsigned long long bar[8];
  __shared__ float red[8][ROWS];
  constexpr int MT = ROWS / 16, CHB = ROWS * 256;
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
  const char* src = reinterpret_cast<const char*>(w + (size_t)blockIdx.x * ROWS * 1024);
  if (t == 0) {
    for (int i = 0; i < 8; ++i) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(staged_o_addr(&bar[i])));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (t == 0) {
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    for (int i = 0; i < 8; ++i) {
      const unsigned b = staged_o_addr(&bar[i]);
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b), "r"(CHB) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                   ::"r"(staged_o_addr(sw + i * CHB)), "l"(src + (size_t)i * CHB), "r"(CHB), "r"(b), "l"(pol) : "memory");
    }
  }
  pdl_trigger();
  pdl_wait();
  // All 8 B columns hold the same x values, so every D column holds the same row sums.
  const unsigned* xw = reinterpret_cast<const unsigned*>(x) + warp * 64 + (lane & 3);
  unsigned xb[16];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    xb[2 * i] = __ldca(xw + 8 * i);
    xb[2 * i + 1] = __ldca(xw + 8 * i + 4);
  }
  const unsigned b = staged_o_addr(&bar[warp]);
  asm volatile("{\n .reg .pred p;\n W%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n @!p bra W%=;\n}" ::"r"(b) : "memory");
  // Chunk w holds the A fragments of K eighth w in prepare() order: k-tile, then 16-row tile, then lane.
  const uint4* frag = reinterpret_cast<const uint4*>(sw + warp * CHB) + lane;
  float acc[MT][4] = {};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      const uint4 a = frag[(i * MT + m) * 32];
      asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
          : "+f"(acc[m][0]), "+f"(acc[m][1]), "+f"(acc[m][2]), "+f"(acc[m][3])
          : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(xb[2 * i]), "r"(xb[2 * i + 1]));
    }
  }
  if ((lane & 3) == 0) {
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      red[warp][m * 16 + (lane >> 2)] = acc[m][0];
      red[warp][m * 16 + 8 + (lane >> 2)] = acc[m][2];
    }
  }
  __syncthreads();
  if (t < ROWS) {
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) s += red[k][t];
    out[(size_t)blockIdx.x * ROWS + t] = __float2bfloat16_rn(s);
  }
}

// With 8 tokens the weight copies overlap attention, and part of the fragments wait in registers.
template <int ROWS>
__global__ void __launch_bounds__(256) staged_o8_kernel(const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* x,
                                                     __nv_bfloat16* __restrict__ out, int m) {
  extern __shared__ __align__(128) uint8_t sw[];
  static_assert(ROWS % 16 == 0 && ROWS * 8 == 256, "The mma tiles cover 16 rows, and each thread sums one output value.");
  __shared__ __align__(8) unsigned long long bar[8];
  // The 4-word row padding puts the 32 partial sums of each warp store in 32 separate banks.
  __shared__ float red[8][8][ROWS + 4];
  constexpr int MT = ROWS / 16, CHB = ROWS * 256, KR = 4;
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
  const char* src = reinterpret_cast<const char*>(w + (size_t)blockIdx.x * ROWS * 1024);
  if (t == 0) {
    for (int i = 0; i < 8; ++i) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(staged_o_addr(&bar[i])));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (t == 0) {
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    for (int i = 0; i < 8; ++i) {
      const unsigned b = staged_o_addr(&bar[i]);
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b), "r"(CHB) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                   ::"r"(staged_o_addr(sw + i * CHB)), "l"(src + (size_t)i * CHB), "r"(CHB), "r"(b), "l"(pol) : "memory");
    }
  }
  // Chunk w holds the A fragments of K eighth w in prepare() order: k-tile, then 16-row tile, then lane.
  const uint4* frag = reinterpret_cast<const uint4*>(sw + warp * CHB) + lane;
  // The first KR k-tiles move to registers before the wait, so fewer shared reads follow it.
  uint4 fr[KR * MT];
  staged_o_bar_wait(staged_o_addr(&bar[warp]));
#pragma unroll
  for (int i = 0; i < KR * MT; ++i) fr[i] = frag[i * 32];
  pdl_wait();
  // The next kernels start after the wait, when only the short activation tail remains.
  pdl_trigger();
  // Lane group g takes token g, and lane quad q loads values 8q to 8q+7 of each 32-value K block.
  const uint4* xw = reinterpret_cast<const uint4*>(x + (size_t)min(lane >> 2, m - 1) * 1024 + warp * 128) + (lane & 3);
  uint4 xb[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) xb[j] = __ldca(xw + 4 * j);
  float acc[MT][4] = {};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const unsigned b0 = i & 1 ? xb[i >> 1].z : xb[i >> 1].x, b1 = i & 1 ? xb[i >> 1].w : xb[i >> 1].y;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const uint4 a = i < KR ? fr[i * MT + mt] : frag[(i * MT + mt) * 32];
      asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
          : "+f"(acc[mt][0]), "+f"(acc[mt][1]), "+f"(acc[mt][2]), "+f"(acc[mt][3])
          : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
    }
  }
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      red[warp][2 * (lane & 3) + j][mt * 16 + (lane >> 2)] = acc[mt][j];
      red[warp][2 * (lane & 3) + j][mt * 16 + 8 + (lane >> 2)] = acc[mt][2 + j];
    }
  __syncthreads();
  const int r = t % ROWS, c = t / ROWS;
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) s += red[k][c][r];
  if (c < m) out[(size_t)c * 8192 + blockIdx.x * ROWS + r] = __float2bfloat16_rn(s);
}

template <typename Kernel>
void configure_staged_kernel(Kernel kernel) {
  TORCH_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, O_STAGE_BYTES) == cudaSuccess,
              "Output projection cannot set shared memory size.");
  TORCH_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared) ==
                  cudaSuccess, "Output projection cannot set shared memory preference.");
}

void configure_staged_o() {
  configure_staged_kernel(staged_o_kernel<O_STAGE_ROWS>);
  configure_staged_kernel(staged_o8_kernel<O_STAGE_ROWS>);
}

void staged_o(torch::Tensor w, torch::Tensor x, torch::Tensor out) {
  const int m = x.size(0);
  TORCH_CHECK(m >= 1 && m <= 8 && x.size(1) == 1024 && w.size(0) == 8192 && w.size(1) == 1024,
              "Output projection requires 8192 weight rows and 1 to 8 input rows with 1024 values.");
  TORCH_CHECK(x.is_contiguous() && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
              "Output projection reads its input rows with 16-byte loads.");
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(8192 / O_STAGE_ROWS);
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = O_STAGE_BYTES;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  const auto wp = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr());
  const auto xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  const auto op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  const auto err = m == 1 ? cudaLaunchKernelEx(&cfg, staged_o_kernel<O_STAGE_ROWS>, wp, xp, op)
                          : cudaLaunchKernelEx(&cfg, staged_o8_kernel<O_STAGE_ROWS>, wp, xp, op, m);
  TORCH_CHECK(err == cudaSuccess, "Output projection cannot launch: ", cudaGetErrorString(err));
}

constexpr int ROUTER_K = 8192, ROUTER_ROWS = 2, ROUTER_BYTES = ROUTER_ROWS * ROUTER_K * 4;

// Router weights wait in shared memory, so each CTA needs few registers and fits beside two pooler CTAs.
__global__ void __launch_bounds__(128, 8) staged_router_kernel(const float* __restrict__ w, const float* x,
                                                               float* __restrict__ out) {
  extern __shared__ __align__(128) uint8_t sw[];
  __shared__ __align__(8) unsigned long long bar;
  __shared__ float red[4][ROUTER_ROWS];
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
  const unsigned b = staged_o_addr(&bar);
  if (t == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(b));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (t == 0) {
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b), "r"(ROUTER_BYTES) : "memory");
    const char* src = reinterpret_cast<const char*>(w + (size_t)blockIdx.x * ROUTER_ROWS * ROUTER_K);
    for (int r = 0; r < ROUTER_ROWS; ++r)
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                   ::"r"(staged_o_addr(sw + r * ROUTER_K * 4)), "l"(src + (size_t)r * ROUTER_K * 4), "r"(ROUTER_K * 4), "r"(b),
                   "l"(pol) : "memory");
  }
  pdl_trigger();
  pdl_wait();
  constexpr int J = ROUTER_K / 512;
  asm volatile("{\n .reg .pred p;\n W%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n @!p bra W%=;\n}" ::"r"(b) : "memory");
  float acc[ROUTER_ROWS] = {};
#pragma unroll
  for (int j = 0; j < J; ++j) {
    const float4 xf = __ldca(reinterpret_cast<const float4*>(x) + t + 128 * j);
#pragma unroll
    for (int r = 0; r < ROUTER_ROWS; ++r) {
      const float4 wv = reinterpret_cast<const float4*>(sw + r * ROUTER_K * 4)[t + 128 * j];
      acc[r] = fmaf(wv.x, xf.x, acc[r]);
      acc[r] = fmaf(wv.y, xf.y, acc[r]);
      acc[r] = fmaf(wv.z, xf.z, acc[r]);
      acc[r] = fmaf(wv.w, xf.w, acc[r]);
    }
  }
#pragma unroll
  for (int r = 0; r < ROUTER_ROWS; ++r) {
#pragma unroll
    for (int o = 16; o; o >>= 1) acc[r] += __shfl_xor_sync(0xffffffff, acc[r], o);
    if (lane == 0) red[warp][r] = acc[r];
  }
  __syncthreads();
  if (t < ROUTER_ROWS) out[blockIdx.x * ROUTER_ROWS + t] = red[0][t] + red[1][t] + red[2][t] + red[3][t];
}

void staged_router(torch::Tensor w, torch::Tensor x, torch::Tensor out) {
  TORCH_CHECK(w.scalar_type() == torch::kFloat32 && w.size(1) == ROUTER_K && w.size(0) % ROUTER_ROWS == 0 &&
                  x.scalar_type() == torch::kFloat32 && x.size(0) == 1 && x.size(1) == ROUTER_K && out.numel() == w.size(0),
              "Staged router requires FP32 rows with 8192 values and one FP32 input row.");
  cudaFuncSetAttribute(staged_router_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, ROUTER_BYTES);
  cudaFuncSetAttribute(staged_router_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(w.size(0) / ROUTER_ROWS);
  cfg.blockDim = dim3(128);
  cfg.dynamicSmemBytes = ROUTER_BYTES;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  // A plain launch starts the router copies after the boundary ends, so they do not meet the o copies.
  const auto err = cudaLaunchKernelEx(&cfg, staged_router_kernel, reinterpret_cast<const float*>(w.data_ptr()),
                                     reinterpret_cast<const float*>(x.data_ptr()),
                                     reinterpret_cast<float*>(out.data_ptr()));
  TORCH_CHECK(err == cudaSuccess, "Staged router cannot launch: ", cudaGetErrorString(err));
}

// Completion messages make each block sum visible before other blocks read it.
__device__ __forceinline__ float cluster_sum(float v, float* parts, uint64_t* bar) {
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  __shared__ float warp_part[8];
  if (threadIdx.x % 32 == 0) warp_part[threadIdx.x / 32] = v;
  __syncthreads();
  if (threadIdx.x < 32) {
    float s = threadIdx.x < 8 ? warp_part[threadIdx.x] : 0.f;
    for (int o = 4; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (threadIdx.x < 8) {
      const uint32_t dst = (uint32_t)__cvta_generic_to_shared(parts + blockIdx.x % 8);
      const uint32_t mb = (uint32_t)__cvta_generic_to_shared(bar);
      asm volatile("{\n .reg .b32 a, m;\n mapa.shared::cluster.u32 a, %0, %3;\n mapa.shared::cluster.u32 m, %1, %3;\n"
                   " st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [a], %2, [m];\n}\n"
                   :: "r"(dst), "r"(mb), "r"(__float_as_uint(s)), "r"(threadIdx.x) : "memory");
    }
  }
  const uint32_t mb = (uint32_t)__cvta_generic_to_shared(bar);
  asm volatile("{\n .reg .pred p;\n W%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n @!p bra W%=;\n}\n"
               :: "r"(mb) : "memory");
  float sum = 0.f;
  for (int i = 0; i < 8; ++i) sum += parts[i];
  return sum;
}

// This sum uses the shuffle and warp order of cluster_sum, so a lone nonzero block gives the same bits.
__device__ __forceinline__ float block_sum8(float v) {
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  __shared__ float wp8[8];
  if (threadIdx.x % 32 == 0) wp8[threadIdx.x / 32] = v;
  __syncthreads();
  float s = threadIdx.x % 32 < 8 ? wp8[threadIdx.x % 32] : 0.f;
  for (int o = 4; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  return 0.f + __shfl_sync(0xffffffffu, s, 0);
}

// A cluster of 8 blocks splits each 8192-wide row, and each of the 256 threads per block holds 4 values.
template <bool INPUT_SCALE>
__global__ void __cluster_dims__(8, 1, 1) __launch_bounds__(256)
boundary_kernel(const __nv_bfloat16* branch, const float* stream,
                const __nv_bfloat16* __restrict__ post_w, const float* __restrict__ alpha, const float* __restrict__ beta,
                const __nv_bfloat16* __restrict__ pre_w, __nv_bfloat16* __restrict__ out, float* __restrict__ new_stream,
                float* __restrict__ router_in, int branch_cols, float post_eps, float pre_eps, bool early_stream) {
  __shared__ float parts[2][8];
  __shared__ uint64_t bars[2];
  // The attention boundary up to 8 tokens releases the pooler at entry, so its ring fills while this kernel waits.
  if (router_in) pdl_trigger();
  if (threadIdx.x == 0) {
    for (int j = 0; j < 2; ++j) {
      const uint32_t mb = (uint32_t)__cvta_generic_to_shared(&bars[j]);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n"
                   "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 32;" :: "r"(mb) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  // A relaxed arrive skips the GPU-scope fence, and the wait before the PDL wait still precedes every norm sum.
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  const int col = (blockIdx.x % 8) * 1024 + threadIdx.x * 4;
  const size_t i = (size_t)(blockIdx.x / 8) * 8192 + col;
  const float4 a = *reinterpret_cast<const float4*>(alpha + col), be = *reinterpret_cast<const float4*>(beta + col);
  const __nv_bfloat162* pw = reinterpret_cast<const __nv_bfloat162*>(pre_w + col);
  const float2 w0 = __bfloat1622float2(pw[0]), w1 = __bfloat1622float2(pw[1]);
  float2 qw[2] = {make_float2(1.f, 1.f), make_float2(1.f, 1.f)};
  if (INPUT_SCALE)
    for (int j = 0; j < 2; ++j) qw[j] = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(post_w + col)[j]);
  // The attention boundary and the one-token FFN boundary read the stream early, as CC-1 and d1_chain RQ-1 allow.
  float4 s = early_stream ? *reinterpret_cast<const float4*>(stream + i) : make_float4(0.f, 0.f, 0.f, 0.f);
  // At one token only rank 0 holds branch columns, so the other ranks form their new stream before the wait.
  const bool lone = early_stream && branch_cols <= 1024, idle = lone && blockIdx.x % 8 > 0;
  float4 ns = make_float4(0.f, 0.f, 0.f, 0.f);
  if (idle) ns = make_float4(a.x * s.x + be.x * 0.f, a.y * s.y + be.y * 0.f, a.z * s.z + be.z * 0.f, a.w * s.w + be.w * 0.f);
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  pdl_wait();
  pdl_trigger();
  if (!early_stream) s = *reinterpret_cast<const float4*>(stream + i);
  if (!idle) {
    // A sliced unpooler gives only this GPU's columns, and the all-gather's other columns are zero.
    const uint2 braw = col < branch_cols ? *reinterpret_cast<const uint2*>(branch + (size_t)(blockIdx.x / 8) * branch_cols + col)
                                         : make_uint2(0, 0);
    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&braw);
    float b[4];
    for (int j = 0; j < 2; ++j) {
      float2 f = __bfloat1622float2(bp[j]);
      if (INPUT_SCALE) {
        // The input-scale post-norm multiplies by its weight in BF16 before it normalizes, as SGLang's module does.
        f = __bfloat1622float2(__floats2bfloat162_rn(f.x * qw[j].x, f.y * qw[j].y));
      }
      b[2 * j] = f.x;
      b[2 * j + 1] = f.y;
    }
    const float sq = b[0] * b[0] + b[1] * b[1] + b[2] * b[2] + b[3] * b[3];
    const float r1 = rsqrtf((lone ? block_sum8(sq) : cluster_sum(sq, parts[0], &bars[0])) / 8192.f + post_eps);
    // SGLang rounds the post-norm output to BF16, so this code rounds it before the residual add.
    const float n[4] = {__bfloat162float(__float2bfloat16(b[0] * r1)), __bfloat162float(__float2bfloat16(b[1] * r1)),
                        __bfloat162float(__float2bfloat16(b[2] * r1)), __bfloat162float(__float2bfloat16(b[3] * r1))};
    ns = make_float4(a.x * s.x + be.x * n[0], a.y * s.y + be.y * n[1], a.z * s.z + be.z * n[2], a.w * s.w + be.w * n[3]);
  }
  *reinterpret_cast<float4*>(new_stream + i) = ns;
  const float r2 = rsqrtf(cluster_sum(ns.x * ns.x + ns.y * ns.y + ns.z * ns.z + ns.w * ns.w, parts[1], &bars[1]) / 8192.f
                          + pre_eps);
  __nv_bfloat162 o[2] = {__floats2bfloat162_rn(ns.x * r2 * w0.x, ns.y * r2 * w0.y),
                         __floats2bfloat162_rn(ns.z * r2 * w1.x, ns.w * r2 * w1.y)};
  *reinterpret_cast<uint2*>(out + i) = *reinterpret_cast<const uint2*>(o);
  // SGLang's boundary gives the router this unrounded FP32 value up to 8 tokens.
  if (router_in)
    *reinterpret_cast<float4*>(router_in + i) = make_float4(ns.x * r2 * w0.x, ns.y * r2 * w0.y, ns.z * r2 * w1.x, ns.w * r2 * w1.y);
  // All blocks wait until every incoming store completes.
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}

// Each warp holds one warp's columns of the 8-block cluster form, so the sum keeps that fixed order.
__device__ __forceinline__ float row_sum(float (&p)[2], float (*warp_part)[8], float* parts) {
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
#pragma unroll
  for (int g = 0; g < 2; ++g)
    for (int o = 16; o; o >>= 1) p[g] += __shfl_xor_sync(0xffffffffu, p[g], o);
  if (lane == 0)
#pragma unroll
    for (int g = 0; g < 2; ++g) warp_part[g * 4 + warp / 8][warp % 8] = p[g];
  __syncthreads();
  if (warp < 8) {
    float s = lane < 8 ? warp_part[warp][lane] : 0.f;
    for (int o = 4; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) parts[warp] = s;
  }
  __syncthreads();
  float sum = 0.f;
  for (int i = 0; i < 8; ++i) sum += parts[i];
  return sum;
}

template <bool INPUT_SCALE>
__device__ __forceinline__ void group_branch(uint2 braw, const float2 (&qw)[2], float (&b)[4]) {
  const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&braw);
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    float2 f = __bfloat1622float2(bp[j]);
    if (INPUT_SCALE) f = __bfloat1622float2(__floats2bfloat162_rn(f.x * qw[j].x, f.y * qw[j].y));
    b[2 * j] = f.x;
    b[2 * j + 1] = f.y;
  }
}

// One 1024-thread block per row needs no cluster, so all rows up to 128 tokens run in one wave.
template <bool INPUT_SCALE>
__global__ void __launch_bounds__(1024)
row_boundary_kernel(const __nv_bfloat16* branch, const float* stream, const __nv_bfloat16* __restrict__ post_w,
                    const float* __restrict__ alpha, const float* __restrict__ beta,
                    const __nv_bfloat16* __restrict__ pre_w, __nv_bfloat16* __restrict__ out,
                    float* __restrict__ new_stream, float post_eps, float pre_eps, bool early_stream) {
  __shared__ float parts[2][8];
  __shared__ float warp_part[2][8][8];
  int col[2];
  float4 a[2], be[2], s[2];
  float2 w0[2], w1[2], qw[2][2];
  uint2 braw[2];
#pragma unroll
  for (int g = 0; g < 2; ++g) {
    col[g] = g * 4096 + threadIdx.x * 4;
    a[g] = *reinterpret_cast<const float4*>(alpha + col[g]);
    be[g] = *reinterpret_cast<const float4*>(beta + col[g]);
    const __nv_bfloat162* pw = reinterpret_cast<const __nv_bfloat162*>(pre_w + col[g]);
    w0[g] = __bfloat1622float2(pw[0]);
    w1[g] = __bfloat1622float2(pw[1]);
    qw[g][0] = qw[g][1] = make_float2(1.f, 1.f);
    if (INPUT_SCALE)
      for (int j = 0; j < 2; ++j) qw[g][j] = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(post_w + col[g])[j]);
  }
  const size_t row = (size_t)blockIdx.x * 8192;
  // The stream is a graph input or comes from a writer that ends before the plain pre_expert launch (BX-1).
#pragma unroll
  for (int g = 0; g < 2; ++g)
    s[g] = early_stream ? *reinterpret_cast<const float4*>(stream + row + col[g]) : make_float4(0.f, 0.f, 0.f, 0.f);
  pdl_wait();
  pdl_trigger();
#pragma unroll
  for (int g = 0; g < 2; ++g) {
    if (!early_stream) s[g] = *reinterpret_cast<const float4*>(stream + row + col[g]);
    braw[g] = *reinterpret_cast<const uint2*>(branch + row + col[g]);
  }
  float p[2];
#pragma unroll
  for (int g = 0; g < 2; ++g) {
    float b[4];
    group_branch<INPUT_SCALE>(braw[g], qw[g], b);
    p[g] = b[0] * b[0] + b[1] * b[1] + b[2] * b[2] + b[3] * b[3];
  }
  const float r1 = rsqrtf(row_sum(p, warp_part[0], parts[0]) / 8192.f + post_eps);
#pragma unroll
  for (int g = 0; g < 2; ++g) {
    float b[4];
    group_branch<INPUT_SCALE>(braw[g], qw[g], b);
    // SGLang needs BF16 rounding before the residual add.
    const float n[4] = {__bfloat162float(__float2bfloat16(b[0] * r1)), __bfloat162float(__float2bfloat16(b[1] * r1)),
                        __bfloat162float(__float2bfloat16(b[2] * r1)), __bfloat162float(__float2bfloat16(b[3] * r1))};
    // The explicit FMA order matches the code that nvcc emits for the other boundary forms.
    s[g] = make_float4(__fmaf_rn(a[g].x, s[g].x, __fmul_rn(be[g].x, n[0])), __fmaf_rn(a[g].y, s[g].y, __fmul_rn(be[g].y, n[1])),
                       __fmaf_rn(a[g].z, s[g].z, __fmul_rn(be[g].z, n[2])), __fmaf_rn(a[g].w, s[g].w, __fmul_rn(be[g].w, n[3])));
    *reinterpret_cast<float4*>(new_stream + row + col[g]) = s[g];
    p[g] = s[g].x * s[g].x + s[g].y * s[g].y + s[g].z * s[g].z + s[g].w * s[g].w;
  }
  const float r2 = rsqrtf(row_sum(p, warp_part[1], parts[1]) / 8192.f + pre_eps);
#pragma unroll
  for (int g = 0; g < 2; ++g) {
    __nv_bfloat162 o[2] = {__floats2bfloat162_rn(s[g].x * r2 * w0[g].x, s[g].y * r2 * w0[g].y),
                           __floats2bfloat162_rn(s[g].z * r2 * w1[g].x, s[g].w * r2 * w1[g].y)};
    *reinterpret_cast<uint2*>(out + row + col[g]) = *reinterpret_cast<const uint2*>(o);
  }
}

void boundary(torch::Tensor branch, torch::Tensor stream, torch::Tensor post_w, torch::Tensor alpha, torch::Tensor beta,
              torch::Tensor pre_w, torch::Tensor out, torch::Tensor new_stream, torch::Tensor router_in, bool input_scale,
              double post_eps, double pre_eps, bool early_stream, bool row_blocks) {
  TORCH_CHECK(stream.size(1) == 8192 && branch.size(1) % 1024 == 0, "boundary expects 8192 columns");
  TORCH_CHECK(router_in.numel() == 0 || (!row_blocks && router_in.scalar_type() == torch::kFloat32 &&
                                         router_in.numel() == stream.numel()),
              "the FP32 router input needs the cluster boundary");
  if (row_blocks) {
    TORCH_CHECK(branch.size(1) == 8192, "the row-block boundary expects a full branch");
    auto g = input_scale ? row_boundary_kernel<true> : row_boundary_kernel<false>;
    launch_pdl(g, branch.size(0), 1024, reinterpret_cast<const __nv_bfloat16*>(branch.data_ptr()),
        stream.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(post_w.data_ptr()), alpha.data_ptr<float>(),
        beta.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(pre_w.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), new_stream.data_ptr<float>(), static_cast<float>(post_eps),
        static_cast<float>(pre_eps), early_stream);
    return;
  }
  auto k = input_scale ? boundary_kernel<true> : boundary_kernel<false>;
  launch_pdl(k, branch.size(0) * 8, 256, reinterpret_cast<const __nv_bfloat16*>(branch.data_ptr()), stream.data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(post_w.data_ptr()), alpha.data_ptr<float>(), beta.data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(pre_w.data_ptr()), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      new_stream.data_ptr<float>(), router_in.numel() ? router_in.data_ptr<float>() : nullptr, static_cast<int>(branch.size(1)),
      static_cast<float>(post_eps), static_cast<float>(pre_eps), early_stream);
}

// One block per token: 256 threads hold the row's 4096 values in registers, 16 each.
template <bool F32>
__global__ void pre_expert_kernel(const uint4* x, const uint4* __restrict__ w, const int* ids,
                                  const int* __restrict__ local_start, uint4* __restrict__ out,
                                  int* __restrict__ local_ids, int top_k, float eps) {
  const int row = blockIdx.x, t = threadIdx.x;
  const uint4 wv[2] = {w[t], w[256 + t]};
  pdl_wait();
  pdl_trigger();
  // Ids become relative to this GPU's first expert modulo the 256 experts, as SGLang's expert map does.
  if (t < top_k) local_ids[row * top_k + t] = (ids[row * top_k + t] - local_start[0]) & 255;
  uint4 v[2];
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    if constexpr (F32) {
      // FP32 joint GEMM rows have 4608 columns, and the pooler part rounds to BF16 once here (RQ-2).
      const float4* f = reinterpret_cast<const float4*>(x) + (size_t)row * 1152 + (i * 256 + t) * 2;
      const float4 a = f[0], b = f[1];
      __nv_bfloat162 h[4] = {__floats2bfloat162_rn(a.x, a.y), __floats2bfloat162_rn(a.z, a.w),
                             __floats2bfloat162_rn(b.x, b.y), __floats2bfloat162_rn(b.z, b.w)};
      v[i] = *reinterpret_cast<const uint4*>(h);
    } else {
      v[i] = x[row * 512 + i * 256 + t];
    }
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v[i]);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(p[j]);
      ss += f.x * f.x + f.y * f.y;
    }
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  __shared__ float part[8];
  if (t % 32 == 0) part[t / 32] = ss;
  __syncthreads();
  ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss += part[i];
  const float r = rsqrtf(ss / 4096.f + eps);
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v[i]);
    const __nv_bfloat162* q = reinterpret_cast<const __nv_bfloat162*>(&wv[i]);
    uint4 o;
    __nv_bfloat162* d = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(p[j]), g = __bfloat1622float2(q[j]);
      // Like F.rms_norm, this code forms the product in FP32 and rounds it to BF16 once.
      d[j] = __floats2bfloat162_rn(f.x * r * g.x, f.y * r * g.y);
    }
    out[row * 512 + i * 256 + t] = o;
  }
}

// At one token, an 8-CTA cluster owns 32 sliced unpooler rows, and each CTA builds one 512-column x slice.
__global__ void __cluster_dims__(8, 1, 1) __launch_bounds__(256)
unpool_final_kernel(const float* y, const float* ss_part, const float* topk_w,
                    const int* ids, const __nv_bfloat16* __restrict__ norm_w, const uint4* __restrict__ w,
                    __nv_bfloat16* __restrict__ out, int lc) {
  constexpr int K = 4096, KS = 512, PARTS = K / 16;
  __shared__ float scale[8], part[8][32], quarter[4][32];
  __shared__ int live[8];
  __shared__ __align__(16) __nv_bfloat16 xs[KS];
  __shared__ __align__(8) uint64_t full;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, rank = blockIdx.x % 8, k0 = rank * KS;
  const uint32_t full_s = static_cast<uint32_t>(__cvta_generic_to_shared(&full));
  if (t == 0 && rank == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(full_s) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(full_s), "r"(8 * 32 * 4) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  // Each warp loads sixteen rows from one quarter of its block's input columns.
  uint4 wv[8];
#pragma unroll
  for (int i = 0; i < 8; ++i)
    wv[i] = __ldg(w + (((size_t)(blockIdx.x / 8) * 8 + rank) * 8 + warp) * 8 * 32 + i * 32 + lane);
  const float2 nw = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(norm_w + k0)[t]);
  const float2 wp1 = make_float2(1.f + nw.x, 1.f + nw.y);
  // The earlier plain gate/up launch completes every route input writer before these reads.
  const int id = ids[warp];
  const float route_weight = topk_w[warp];
  if (lane == 0) live[warp] = id >= 0 && id < lc;
  __syncthreads();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  pdl_wait();
  pdl_trigger();
  float2 v[8];
#pragma unroll
  for (int j = 0; j < 8; ++j)
    v[j] = live[j] ? reinterpret_cast<const float2*>(y + (size_t)j * K + k0)[t] : make_float2(0.f, 0.f);
  // Warp j adds route j's partial square sums in the same order as final_part_kernel.
  float s = 0.f;
  if (live[warp]) {
    // A fixed trip count lets all eight loads issue at once, in the same per-lane sum order.
#pragma unroll
    for (int k = 0; k < PARTS / 32; ++k) s += ss_part[warp * PARTS + lane + 32 * k];
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  if (lane == 0) scale[warp] = route_weight * rsqrtf(s / K + 1e-8f);
  __syncthreads();
  float2 acc = make_float2(0.f, 0.f);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    if (!live[j]) continue;
    acc.x += scale[j] * v[j].x * wp1.x;
    acc.y += scale[j] * v[j].y * wp1.y;
  }
  reinterpret_cast<__nv_bfloat162*>(xs)[t] = __floats2bfloat162_rn(acc.x, acc.y);
  __syncthreads();
  float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t* xv = reinterpret_cast<const uint32_t*>(xs) + (warp & 3) * 64 + i * 8 + (lane & 3);
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(wv[i].x), "r"(wv[i].y), "r"(wv[i].z), "r"(wv[i].w), "r"(xv[0]), "r"(xv[4]));
  }
  if ((lane & 3) == 0) {
    quarter[warp & 3][(warp / 4) * 16 + lane / 4] = d[0];
    quarter[warp & 3][(warp / 4) * 16 + lane / 4 + 8] = d[2];
  }
  __syncthreads();
  // Four warps add their partial sums in a fixed order.
  const float sum = t < 32 ? quarter[0][t] + quarter[1][t] + quarter[2][t] + quarter[3][t] : 0.f;
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  if (t < 32)
    asm volatile("{\n .reg .b32 a, m;\n mapa.shared::cluster.u32 a, %0, 0;\n mapa.shared::cluster.u32 m, %1, 0;\n"
                 " st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [a], %2, [m];\n}\n"
                 :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&part[rank][t]))), "r"(full_s),
                    "r"(__float_as_uint(sum)) : "memory");
  if (rank == 0 && t < 32) {
    asm volatile("{\n .reg .pred P;\n W%=:\n mbarrier.try_wait.parity.shared::cta.b64 P, [%0], 0;\n @!P bra W%=;\n}\n"
                 :: "r"(full_s) : "memory");
    float v = 0.f;
#pragma unroll
    for (int r = 0; r < 8; ++r) v += part[r][t];
    out[blockIdx.x / 8 * 32 + t] = __float2bfloat16_rn(v);
  }
}

void unpool_final(torch::Tensor y, torch::Tensor ss_part, torch::Tensor topk_w, torch::Tensor ids, torch::Tensor norm_w,
                  torch::Tensor w, torch::Tensor out, int64_t lc) {
  TORCH_CHECK(y.size(0) == 8 && y.size(1) == 4096 && ss_part.size(1) == 256 && w.size(1) == 4096 && out.size(1) % 32 == 0,
              "unpool_final expects one token");
  launch_pdl(unpool_final_kernel, out.size(1) / 32 * 8, 256, y.data_ptr<float>(), ss_part.data_ptr<float>(),
             topk_w.data_ptr<float>(), ids.data_ptr<int>(), reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr()),
             reinterpret_cast<const uint4*>(w.data_ptr()), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), static_cast<int>(lc));
}

void pre_expert(torch::Tensor x, torch::Tensor w, torch::Tensor ids, torch::Tensor local_start, torch::Tensor out,
                torch::Tensor local_ids, double eps) {
  const bool f32 = x.scalar_type() == torch::kFloat32;
  TORCH_CHECK(x.size(1) == 4096 && ids.scalar_type() == torch::kInt32 && (!f32 || x.stride(0) == 4608),
              "pre_expert expects 4096 BF16 columns or FP32 joint rows, and int32 ids");
  // Above one token, a plain launch measured slightly faster than a PDL launch.
  launch_k(x.size(0) == 1, f32 ? pre_expert_kernel<true> : pre_expert_kernel<false>, x.size(0), 256, reinterpret_cast<const uint4*>(x.data_ptr()), reinterpret_cast<const uint4*>(w.data_ptr()), ids.data_ptr<int>(),
      local_start.data_ptr<int>(), reinterpret_cast<uint4*>(out.data_ptr()), local_ids.data_ptr<int>(), ids.size(1),
      static_cast<float>(eps));
}
"""

LAYER_CPP_SRC = """
void configure_staged_o();
void staged_o(torch::Tensor w, torch::Tensor x, torch::Tensor out);
void staged_router(torch::Tensor w, torch::Tensor x, torch::Tensor out);
void boundary(torch::Tensor branch, torch::Tensor stream, torch::Tensor post_w, torch::Tensor alpha, torch::Tensor beta,
              torch::Tensor pre_w, torch::Tensor out, torch::Tensor new_stream, torch::Tensor router_in, bool input_scale,
              double post_eps, double pre_eps, bool early_stream, bool row_blocks);
void pre_expert(torch::Tensor x, torch::Tensor w, torch::Tensor ids, torch::Tensor local_start, torch::Tensor out,
                torch::Tensor local_ids, double eps);
void unpool_final(torch::Tensor y, torch::Tensor ss_part, torch::Tensor topk_w, torch::Tensor ids, torch::Tensor norm_w,
                  torch::Tensor w, torch::Tensor out, int64_t lc);
"""

_layer_ext = load_inline("muse_layer_kernels", cpp_sources=LAYER_CPP_SRC, cuda_sources=LAYER_CUDA_SRC,
                         functions=["boundary", "pre_expert", "unpool_final", "configure_staged_o", "staged_o", "staged_router"], extra_cuda_cflags=["-O3", "-prec-div=false", "-prec-sqrt=false", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
_attn_ext = _attn_job.result()
_attn_pool.shutdown(wait=True)


# One row per cluster gives the smallest boundary cost through this token count.
CLUSTER_BOUNDARY_MAX_TOKENS = 64
# One block per row runs the boundary in one wave through this token count.
GROUP_BOUNDARY_MAX_TOKENS = 128


def _boundary_state(fused):
    """This function returns the weights of one SGLang norm-residual boundary, with the input-scale post-norm's weight when it has one."""
    post_w = fused._post_norm._get_effective_weight()
    return (post_w.to(torch.bfloat16).contiguous() if post_w is not None else None,
            fused._residual_add._alpha.reshape(-1).float().contiguous(),
            fused._residual_add._beta.reshape(-1).float().contiguous(),
            fused._pre_norm._get_effective_weight().to(torch.bfloat16).contiguous())


def _boundary(stream, branch, state, name):
    if branch.shape[0] > GROUP_BOUNDARY_MAX_TOKENS:
        return state[name](stream, branch, branch_dtype=torch.bfloat16)
    post_w, alpha, beta, pre_w = state["boundary_w"][name]
    out, new_stream = torch.empty_like(stream, dtype=torch.bfloat16), torch.empty_like(stream)
    fp32_router = name == "attn_boundary" and branch.shape[0] <= ROUTER_FP32_MAX_TOKENS
    router_in = torch.empty_like(stream) if fp32_router else stream.new_empty(0)
    _layer_ext.boundary(branch.contiguous(), stream, pre_w if post_w is None else post_w, alpha, beta, pre_w, out,
                        new_stream, router_in, post_w is not None, POST_NORM_EPS, RMS_EPS,
                        # At 65-128 tokens the stream writer ends before the plain pre_expert launch starts (BX-1).
                        name == "attn_boundary" or branch.shape[0] == 1 or branch.shape[0] > CLUSTER_BOUNDARY_MAX_TOKENS,
                        branch.shape[0] > CLUSTER_BOUNDARY_MAX_TOKENS)
    return out, new_stream, router_in if fp32_router else None


def _pre_expert(x, topk_ids, local_start, w):
    x = x if x.dtype == torch.float32 else x.contiguous()
    out, local_ids = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device), torch.empty_like(topk_ids)
    _layer_ext.pre_expert(x, w, topk_ids.contiguous(), local_start, out, local_ids, RMS_EPS)
    return out, local_ids


def _route_meta(state, topk_ids, local_start, tokens):
    """This function builds the MoE routing metadata from the router's expert ids on the current stream."""
    cfg = _moe_config(tokens)
    if _use_engine(state, tokens):
        # Engine items hold up to 64 tokens, and meta lists all items of at most 32 tokens first.
        cfg = (4100642, cfg[1], 8)
    split = cfg[2] if len(cfg) > 2 else 0
    return state["moe"]["ext"].moe_route(topk_ids.contiguous(), local_start, LOCAL_EXPERTS, cfg[0], split)


def _o_frag(w):
    """Reorders the o weight losslessly into staged_o_kernel mma A fragments for 32-row blocks and 8 K eighths."""
    # The row axes are block, tile, half and group, and the column axes are eighth, k-tile, half, quad and pair.
    r = w.view(-1, 2, 2, 8, 8, 8, 2, 4, 2)
    return r.permute(0, 4, 5, 1, 3, 7, 6, 2, 8).contiguous().view(w.shape)



def _o_frag8(w):
    """Reorders the o weight losslessly into staged_o8_kernel mma A fragments, so each lane quad loads 16 input bytes."""
    # Rows split into block, tile, half and group, and columns into eighth, k-tile pair, quad, k-tile, half and pair.
    r = w.view(-1, 2, 2, 8, 8, 4, 4, 2, 2, 2)
    return r.permute(0, 4, 5, 7, 1, 3, 6, 8, 2, 9).contiguous().view(w.shape)

def _xa_pack(w, rows=96):
    """Losslessly packs a weight as [row tile][64-column chunk][rows][128-byte row with the 128-byte swizzle]."""
    n, k = w.shape
    swz = torch.arange(8, device=w.device)[None, :] ^ (torch.arange(rows, device=w.device)[:, None] & 7)
    pv = w.view(n // rows, rows, k // 64, 8, 8).permute(0, 2, 1, 3, 4)
    return torch.gather(pv, 3, swz[None, None, :, :, None].expand(n // rows, k // 64, rows, 8, 8)).contiguous()


def prepare(weights):
    import threading
    # This thread compiles the MoE extension while _proj_prepare runs.
    moe_build = threading.Thread(target=_module)
    moe_build.start()
    _layer_ext.configure_staged_o()
    device = weights["qkv_gate"].device
    router = weights["router"]
    pre_ffn = _norm(MuseSpark1xRMSNorm, weights["pre_ffn_norm"], HIDDEN, RMS_EPS)
    next_pre_attn = _norm(MuseSpark1xRMSNorm, weights["next_pre_attn_norm"], HIDDEN, RMS_EPS)
    post_attn = _norm(MuseSpark1xRMSNorm, None, HIDDEN, POST_NORM_EPS, is_post_norm=True,
                      post_norm_gain_center_type="one", residual_id=1)
    post_ffn = _norm(MuseSpark1xRMSNormWithInputScale, weights["post_ffn_norm"], HIDDEN, POST_NORM_EPS,
                     is_post_norm=True, post_norm_gain_center_type="one", residual_id=2)
    post_expert = _norm(MuseSpark1xRMSNormWithInputScale, weights["post_expert_norm"], D_EXPERT, POST_NORM_EPS,
                        is_post_norm=True, post_norm_gain_center_type="one", residual_id=2)
    proj = _proj_prepare({name: weights[name] for name in ("qkv_gate", "o", "pooler", "unpooler", "router")})
    moe_build.join()
    # Filling the RoPE table after the join keeps it out of captured graphs and avoids a sanitizer deadlock.
    _inv_freq(ROPE_THETA, 64, device)
    state = {
        "proj": proj,
        "router": router.contiguous(),
        "o_frag": _o_frag(proj["dense"]["o"]),
        "routing": FusedMuseSparkRouting(expert_bias=weights["router_bias"].float().contiguous(), route_scale=1.0,
                                         router_output_multiplier=0.1767766952966369,
                                         router_score_division_eps=1e-15),
        "attn_boundary": FusedPostNormResidualPreNorm(post_attn, _residual(weights["attn_residual_gate"]), pre_ffn),
        "ffn_boundary": FusedPostNormResidualPreNorm(post_ffn, _residual(weights["ffn_residual_gate"]), next_pre_attn),
        "pre_expert_w": _norm(MuseSpark1xRMSNorm, weights["pre_expert_norm"], D_EXPERT, RMS_EPS)._get_effective_weight().detach().to(torch.bfloat16),
        # MuseSpark1xFp4Experts binds the post-expert norm's effective (1 + w) weight.
        "moe": _moe_state(weights["w13"], weights["w13_sf"], weights["w13_gs"], weights["w2"],
                          weights["w2_sf"], weights["w2_gs"], weights["post_expert_norm"]),
        "side_stream": torch.cuda.Stream(device),
        # At one token the router GEMV uses a high-priority stream, so it gets SMs before the cmg pooler.
        "side_stream_hi": torch.cuda.Stream(device, priority=-1),
        "_modules": (pre_ffn, next_pre_attn, post_attn, post_ffn, post_expert),
    }
    # This lossless layout groups BF16 weights into register inputs for the final matrix projection.
    unpool = weights["unpooler"][:UNPOOL_SLICE].contiguous().view(UNPOOL_SLICE // 32, 2, 2, 8, 8, 4, 8, 2, 4, 2)
    state["unpool_mma_w"] = unpool.permute(0, 4, 1, 5, 6, 3, 8, 7, 2, 9).contiguous().view(UNPOOL_SLICE, D_EXPERT)
    state["boundary_w"] = {name: _boundary_state(state[name]) for name in ("attn_boundary", "ffn_boundary")}
    # The 8-token o layout goes last, so it does not shift the addresses of the other prepared tensors.
    state["o_frag8"] = _o_frag8(proj["dense"]["o"])
    state["xa_w"] = _xa_pack(proj["dense"]["qkv_gate"])
    torch.cuda.synchronize()
    return state


def kernel_fn(data, state):
    cfg = data["config"]
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    # Attention: MuseSpark1xAttention.forward.
    if 112 < tokens <= 128:
        # At 113-128 tokens, one wave of 4-CTA clusters reads each qkv weight byte exactly once.
        x = data["attn_input"].contiguous()
        qkv = torch.empty((tokens, state["xa_w"].numel() // x.shape[1]), dtype=torch.bfloat16, device=x.device)
        state["proj"]["ext"].run_xa(state["xa_w"], x, qkv)
    else:
        qkv = _proj(state, data["attn_input"], "qkv_gate", carve=int(tokens == 1 and cfg["window"] > 0))
    o = _attn_fn({**data, "qkv": qkv}).view(tokens, hq * d)
    # One sliding sequence of 8 tokens stages its o weights during the short attention, as one token does.
    if (tokens == 1 or (batch == 1 and length == 8 and cfg["window"] > 0)) and hq * d == 1024:
        attn_output = torch.empty((tokens, HIDDEN), dtype=o.dtype, device=o.device)
        _layer_ext.staged_o(state["o_frag"] if tokens == 1 else state["o_frag8"], o, attn_output)
    else:
        attn_output = _proj(state, o, "o")

    # Post-attention boundary, router and MoE block: MuseSpark1xMoE._forward_experts.
    ffn_input, stream, router_in = _boundary(data["stream"], attn_output, state, "attn_boundary")
    main_stream, side_stream = torch.cuda.current_stream(), state["side_stream_hi" if tokens == 1 else "side_stream"]
    # From two tokens on, the side stream builds the MoE routing metadata while the main stream normalizes.
    routed = tokens > 1
    route_meta = None
    fused = pooler_router_fn(ffn_input, state["proj"], router_in)
    # Above 128 tokens the router launches first, so the pooler does not take its SMs.
    router_first = fused is None and tokens > 128
    if fused is not None:
        expert_input, logits = fused
    joint = fused is not None and logits.shape[1] != state["router"].shape[0]
    if joint and not _use_engine(state, tokens):
        logits = logits[:, 4096:4352] + logits[:, 4352:]
        joint = False
    side_stream.wait_stream(main_stream)
    if fused is None and not router_first:
        expert_input = _proj(state, ffn_input, "pooler")
    with torch.cuda.stream(side_stream):
        if fused is None and tokens == 1:
            logits = torch.empty((1, state["router"].shape[0]), dtype=torch.float32, device=ffn_input.device)
            _layer_ext.staged_router(state["router"], router_in, logits)
        elif fused is None and tokens > ROUTER_FP32_MAX_TOKENS:
            logits = _proj(state, ffn_input, "router")
        if 1 < tokens <= 32 or 40 < tokens <= 128 or joint:
            topk_weights, topk_ids, route_meta = state["moe"]["ext"].moe_routing_cluster(
                logits, state["routing"].expert_bias, data["local_start"], _use_engine(state, tokens), logits.shape[0] // tokens)
        else:
            topk_weights, topk_ids = state["routing"](None, logits, TOP_K, True)
            if routed:
                route_meta = _route_meta(state, topk_ids, data["local_start"], tokens)
    if router_first:
        expert_input = _proj(state, ffn_input, "pooler")
    if routed:
        expert_x, _ = _pre_expert(expert_input, expert_input.new_empty((tokens, 0), dtype=torch.int32),
                                  data["local_start"], state["pre_expert_w"])
    main_stream.wait_stream(side_stream)
    # Only the eager allocator needs this record; graph capture keeps these buffers in its own pool.
    if not torch.cuda.is_current_stream_capturing():
        for tensor in (topk_weights, topk_ids) + ((route_meta,) if route_meta is not None else ()):
            tensor.record_stream(main_stream)
    # This GPU's experts start at local_start: as SGLang's expert_map on that EP rank.
    if routed:
        local_ids = topk_ids
    else:
        expert_x, local_ids = _pre_expert(expert_input, topk_ids, data["local_start"], state["pre_expert_w"])
    # all-reduce: identity
    topk_weights = topk_weights.to(torch.float32)
    if tokens == 1:
        # At one token, one fused kernel forms the expert sum and the sliced unpooler output.
        moe = state["moe"]
        y, ss_part = moe["ext"].moe_direct_half_raw(expert_x, local_ids, moe["w13"], moe["s13"], moe["gs13"], moe["w2"],
                                                    moe["s2"], moe["gs2"], moe["norm_w"], 0, LOCAL_EXPERTS,
                                                    bool(moe["engine"]))
        ffn_output = torch.empty((1, UNPOOL_SLICE), dtype=torch.bfloat16, device=expert_x.device)
        _layer_ext.unpool_final(y, ss_part, topk_weights, local_ids, moe["norm_w"], state["unpool_mma_w"],
                                ffn_output, LOCAL_EXPERTS)
    else:
        moe = state["moe"]
        if _use_engine(state, tokens):
            expert_output = moe["ext"].moe_engine_forward(expert_x, topk_weights, route_meta, moe["r13"], moe["r2"],
                                                          moe["gs13"], moe["gs2"], moe["norm_w"], LOCAL_EXPERTS)
        else:
            expert_output = _moe_call(moe, expert_x, local_ids, topk_weights, 0, LOCAL_EXPERTS, _moe_config(tokens),
                                      route_meta)
        if tokens <= SLICED_UNPOOL_MAX_TOKENS:
            unpooled = _proj(state, expert_output, "unpooler", UNPOOL_SLICE)
            ffn_output = unpooled  # The all-gather is an identity on one GPU.
        else:
            ffn_output = _proj(state, expert_output, "unpooler")

    # Post-FFN boundary, with the next layer's pre-attention norm.
    next_attn_input, stream, _ = _boundary(stream, ffn_output, state, "ffn_boundary")
    return next_attn_input, stream, topk_ids
