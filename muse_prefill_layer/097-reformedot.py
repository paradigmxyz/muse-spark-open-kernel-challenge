# okc: problem=muse_prefill_layer
"""Muse decoder layer at prefill sizes: SGLang's modules, with custom CUDA kernels for the routed NVFP4 experts."""


from typing import TypedDict

import os
import types

import torch
import torch.nn.functional as F
from sgl_kernel.flash_attn import flash_attn_with_kvcache
from torch import nn
from torch.utils.cpp_extension import load_inline

from sglang.kernels.ops.kvcache.kvcache import store_cache
from sglang.kernels.ops.muse_spark_v12.fused_muse_spark_routing import FusedMuseSparkRouting
from sglang.kernels.ops.muse_spark_v12.fused_norm_gate import FusedRMSNormGate
from sglang.kernels.ops.muse_spark_v12.fused_norm_residual import FusedPostNormResidualPreNorm
from sglang.kernels.ops.muse_spark_v12.fused_qk_norm import FusedQKNorm
from sglang.srt.layers.muse_spark_layers import (
    MuseSpark1xNormPreservingResidualConnection,
    MuseSpark1xRMSNorm,
    MuseSpark1xRMSNormWithInputScale,
)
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
ROPE_POSITIONS = 1 << 21
ROPE_THETA = 500_000.0
# Up to this many tokens one GEMM computes the pooler and the router.
FUSED_ROUTER_MAX_TOKENS = 4096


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



LAYER_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>

// Kernels here start before the previous kernel in the stream ends, so they read its outputs only after this wait.
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

template <typename... KArgs, typename... Args>
void launch_pdl(void (*kernel)(KArgs...), int grid, int block, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(block);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...);
}

// One block per token: 256 threads hold the row's 4096 values in registers, 16 each.
__global__ void pre_expert_kernel(const uint4* __restrict__ x, const uint4* __restrict__ w, const int* __restrict__ ids,
                                  const int* __restrict__ local_start, uint4* __restrict__ out,
                                  int* __restrict__ local_ids, int top_k, float eps) {
  const int row = blockIdx.x, t = threadIdx.x;
  pdl_wait();
  pdl_trigger();
  // Ids become relative to this GPU's first expert modulo the 256 experts, as SGLang's expert map does.
  if (t < top_k) local_ids[row * top_k + t] = (ids[row * top_k + t] - local_start[0]) & 255;
  uint4 v[2];
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    v[i] = x[row * 512 + i * 256 + t];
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
    const uint4 wv = w[i * 256 + t];
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v[i]);
    const __nv_bfloat162* q = reinterpret_cast<const __nv_bfloat162*>(&wv);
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

void pre_expert(torch::Tensor x, torch::Tensor w, torch::Tensor ids, torch::Tensor local_start, torch::Tensor out,
                torch::Tensor local_ids, double eps) {
  TORCH_CHECK(x.size(1) == 4096 && ids.scalar_type() == torch::kInt32, "pre_expert expects 4096 columns and int32 ids");
  launch_pdl(pre_expert_kernel, x.size(0), 256, reinterpret_cast<const uint4*>(x.data_ptr()), reinterpret_cast<const uint4*>(w.data_ptr()), ids.data_ptr<int>(),
      local_start.data_ptr<int>(), reinterpret_cast<uint4*>(out.data_ptr()), local_ids.data_ptr<int>(), ids.size(1),
      static_cast<float>(eps));
}
"""

LAYER_CPP_SRC = """
void pre_expert(torch::Tensor x, torch::Tensor w, torch::Tensor ids, torch::Tensor local_start, torch::Tensor out,
                torch::Tensor local_ids, double eps);
"""

_layer_ext = load_inline("muse_layer_kernels", cpp_sources=LAYER_CPP_SRC, cuda_sources=LAYER_CUDA_SRC,
                         functions=["pre_expert"], extra_cuda_cflags=["-O3", "-prec-div=false", "-prec-sqrt=false", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)


def _pre_expert(x, topk_ids, local_start, w):
    out, local_ids = torch.empty_like(x), torch.empty_like(topk_ids)
    _layer_ext.pre_expert(x.contiguous(), w, topk_ids.contiguous(), local_start, out, local_ids, RMS_EPS)
    return out, local_ids


_mb_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#define DEV __device__ __forceinline__
#define TOP_K 8
#define LC 32
#define KD 4096

// Expert blocks copy this immutable table to avoid repeated scale conversion.
__device__ __align__(16) const uint32_t universal_scale_lut[256] = {SCALE_TABLE_VALUES};

constexpr int SW = 6;              // weight stages in the ring
constexpr int SX = 4;              // activation stages in the ring
constexpr int WST = 9216;          // one weight stage: 128 rows x 128 columns of codes (8 KB), then their scales (1 KB)
constexpr int XSLOT = 256 * 128;   // one activation stage: up to 256 tokens x 64 BF16 columns
constexpr int STG = 36864;         // the epilogue's staging tile
constexpr int NC2 = KD / 128;      // weight stages per work item
constexpr int SMEM = 1024 + 2048 + SW * WST + SX * XSLOT + STG;

DEV uint32_t sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint32_t bar, uint32_t n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(n) : "memory"); }
DEV void mbar_expect(uint32_t bar, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory"); }
DEV void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
DEV void mbar_wait(uint32_t bar, uint32_t par) {
  asm volatile("{\n.reg .pred p;\nW%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W%=;\n}\n" :: "r"(bar), "r"(par) : "memory");
}
DEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEV void tma_x(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
// Descriptor of a K-major operand stored as 128-byte swizzled rows in 1024-byte groups of 8 rows.
DEV uint64_t sdesc(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
DEV uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
DEV uint32_t lds32(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
  return v;
}
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
DEV void bar_cons() { asm volatile("bar.sync 1, 256;" ::: "memory"); }

// One MUFU tanh gives silu(g) v as h v (1 + tanh h), with h = g / 2.
DEV float silu_mul(float g, float v) {
  const float h = 0.5f * g;
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(h));
  return h * v * (1.f + t);
}

DEV uint32_t hmul2(uint32_t a, uint32_t s) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&s));
  return *reinterpret_cast<uint32_t*>(&r);
}

DEV void dq_word(uint32_t v, uint32_t s, uint32_t* out) {
  // A word holds four BF16 pairs of E2M1 codes times 2^-126: one in place, two rotated, one spread out.
  constexpr uint32_t PAIR = 0x81C081C0u;
  out[0] = hmul2(v & PAIR, s);
  out[1] = hmul2(__funnelshift_r(v, v, 22) & PAIR, s);
  out[2] = hmul2(__funnelshift_r(v, v, 19) & PAIR, s);
  // One multiply by 2^2 + 2^7 + 2^12 moves the fourth pair's bits, because its three shifted copies never overlap.
  out[3] = hmul2(((v & 0x001B001Bu) * 0x1084u) & PAIR, s);
}

// Builds the A fragments of four k16 steps for rows r and r + 8 of one 16-row group.
DEV void dq_chunk(uint4 w, uint32_t s_lo, uint32_t s_hi, uint32_t (*a)[4]) {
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

WGMMA_DEFS

// Triton lowers tl.exp to ex2.approx.f32 after a multiply by log2(e).
DEV float ex2_approx(float x) {
  float r;
  asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

// Triton lowers an FP32 division to div.full.f32.
DEV float div_full(float a, float b) {
  float r;
  asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

constexpr int RW = 4;  // Each routing block has this many warps, and each warp routes one token.

// This is SGLang's 256-expert top-8 routing kernel, extended to add the logit halves and rank local routes.
__global__ void __launch_bounds__(RW * 32) route_kernel(const float* __restrict__ lhi, const float* __restrict__ llo,
                                                        int ld, const float* __restrict__ bias,
                                                        const int* __restrict__ local_start, int T, float mult,
                                                        float scale, float eps, float* __restrict__ topk_w,
                                                        int* __restrict__ topk_ids, int* __restrict__ meta,
                                                        int* __restrict__ pos) {
  constexpr int EPL = 8, GE = 128;
  const int lane = threadIdx.x & 31, token = blockIdx.x * RW + (threadIdx.x >> 5);
  if (token >= T) return;
  float score[EPL], key[EPL];
  int expert[EPL];
#pragma unroll
  for (int v = 0; v < 2; ++v) {
    const int base = v * GE + lane * 4;
    float4 g = *reinterpret_cast<const float4*>(lhi + (size_t)token * ld + base);
    if (llo) {
      // The router's BF16 hi and lo halves give two FP32 logits, which SGLang's caller adds before routing.
      const float4 l = *reinterpret_cast<const float4*>(llo + (size_t)token * ld + base);
      g = make_float4(g.x + l.x, g.y + l.y, g.z + l.z, g.w + l.w);
    }
    const float4 b = *reinterpret_cast<const float4*>(bias + base);
    score[v * 4 + 0] = g.x;
    score[v * 4 + 1] = g.y;
    score[v * 4 + 2] = g.z;
    score[v * 4 + 3] = g.w;
    key[v * 4 + 0] = b.x;
    key[v * 4 + 1] = b.y;
    key[v * 4 + 2] = b.z;
    key[v * 4 + 3] = b.w;
#pragma unroll
    for (int j = 0; j < 4; ++j) expert[v * 4 + j] = base + j;
  }
#pragma unroll
  for (int i = 0; i < EPL; ++i) {
    score[i] *= mult;
    // This is Triton's sigmoid, 1 / (1 + exp(-x)), with the same instructions.
    score[i] = div_full(1.0f, ex2_approx((0.0f - score[i]) * 1.4426950408889634f) + 1.0f);
    key[i] = key[i] + score[i];
  }
  // A stable sort keeps equal keys in expert order, which is tl.argmax's lowest-index tie-break.
#pragma unroll
  for (int r = 0; r < EPL; ++r) {
#pragma unroll
    for (int i = r % 2; i + 1 < EPL; i += 2) {
      const bool swap = key[i + 1] > key[i];
      const float k0 = swap ? key[i + 1] : key[i], k1 = swap ? key[i] : key[i + 1];
      const int e0 = swap ? expert[i + 1] : expert[i], e1 = swap ? expert[i] : expert[i + 1];
      const float s0 = swap ? score[i + 1] : score[i], s1 = swap ? score[i] : score[i + 1];
      key[i] = k0;
      key[i + 1] = k1;
      expert[i] = e0;
      expert[i + 1] = e1;
      score[i] = s0;
      score[i + 1] = s1;
    }
  }
  float score_sum = 0.f, out_score = 0.f;
  int out_id = 0;
#pragma unroll
  for (int k = 0; k < TOP_K; ++k) {
    float round_max = key[0];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) round_max = fmaxf(round_max, __shfl_xor_sync(0xffffffffu, round_max, o));
    const bool is_head = key[0] == round_max;
    // Among tied heads the lowest expert id wins, and ids rise with the lane inside each 128-expert group.
    unsigned owners = 0;
#pragma unroll
    for (int g = 1; g >= 0; --g) {
      const unsigned m = __ballot_sync(0xffffffffu, is_head && expert[0] / GE == g);
      owners = m != 0u ? m : owners;
    }
    const int owner = __ffs(owners) - 1;
    const int winner = __shfl_sync(0xffffffffu, expert[0], owner);
    const float selected = __shfl_sync(0xffffffffu, score[0], owner);
    const bool pop = expert[0] == winner;
#pragma unroll
    for (int i = 0; i + 1 < EPL; ++i)
      if (i + k <= TOP_K - 2) {
        key[i] = pop ? key[i + 1] : key[i];
        expert[i] = pop ? expert[i + 1] : expert[i];
        score[i] = pop ? score[i + 1] : score[i];
      }
    score_sum += selected;
    if (lane == k) {
      out_id = winner;
      out_score = selected;
    }
  }
  const float inv_sum_scaled = div_full(scale, score_sum + eps);
  if (lane < TOP_K) {
    const int i = token * TOP_K + lane;
    topk_ids[i] = out_id;
    topk_w[i] = out_score * inv_sum_scaled;
    // Ids become relative to this GPU's first expert modulo the 256 experts, as SGLang's expert map does.
    const int e = (out_id - local_start[0]) & 255;
    // Each local route takes its expert's next rank, so meta[2 + e] ends as that expert's route count.
    pos[i] = e < LC ? atomicAdd(&meta[2 + e], 1) : -1;
  }
}

// Sorts each token's rows to their expert positions, RMS-normalized if nw is set, and block 0 splits experts into tiles.
// With F32 set, x holds FP32 pooler rows of stride ld, and nw is the effective norm weight.
template <bool F32>
__global__ void __launch_bounds__(256) gather_kernel(const void* __restrict__ x, int ld, const __nv_bfloat16* __restrict__ nw,
                                                     const int* __restrict__ ids, const int* __restrict__ local_start,
                                                     int* __restrict__ meta, int* __restrict__ pos, int max_tiles,
                                                     __nv_bfloat16* __restrict__ xs) {
  // Each 32-word chunk takes 40 words, so the permuted reads of a warp hit distinct banks.
  __shared__ __align__(16) uint32_t row[KD / 64 * 40];
  __shared__ int base[LC], sp[TOP_K];
  __shared__ float red[8];
  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31;
  // Block 0 also clears the per-tile gate counters, which follow the route positions.
  if (t == 0)
    for (int i = tid; i < max_tiles; i += 256) pos[gridDim.x * TOP_K + i] = 0;
  // Every warp checks the token's ids itself, so the row loads start before the expert offsets are known.
  const bool any = __ballot_sync(0xffffffffu, lane < TOP_K && ((ids[t * TOP_K + lane] - local_start[0]) & 255) < LC);
  uint4 v[2];
  float4 a[4];
  if (any) {
    if (F32) {
      const float4* src = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(x) + (size_t)t * ld);
      a[0] = src[2 * tid];
      a[1] = src[2 * tid + 1];
      a[2] = src[2 * tid + 512];
      a[3] = src[2 * tid + 513];
    } else {
      const uint4* src = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(x) + (size_t)t * KD);
      v[0] = src[tid];
      v[1] = src[tid + 256];
    }
  }
  if (tid < 32) {
    const int n = meta[2 + lane], nt = (n + 255) / 256;
    int cs = n, ts = nt;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int a = __shfl_up_sync(0xffffffffu, cs, d), b = __shfl_up_sync(0xffffffffu, ts, d);
      if (lane >= d) {
        cs += a;
        ts += b;
      }
    }
    base[lane] = cs - n;
    if (t == 0) {
      // Except for one lead tile, tiles go out widest first, so the persistent GEMMs end on narrow tiles.
      int* tiles = meta + 2 + LC;
      // Above 1024 tokens, full 256-token tiles and one tail tile pad fewer rows than balanced tile widths.
      const int per = gridDim.x > 1024 ? 256 : nt ? (n + nt - 1) / nt : 0;
      // The narrowest wide tile goes first, so CTAs that also take last-round items start with light work.
      int cw = 9;
      for (int k = 0; k < nt; ++k) {
        const int c = (min(per, n - k * per) + 31) / 32;
        if (c >= 3) cw = min(cw, c);
      }
#pragma unroll
      for (int d = 16; d > 0; d >>= 1) cw = min(cw, __shfl_xor_sync(0xffffffffu, cw, d));
      int done = cw < 9 ? 1 : 0;
      for (int cl = 8; cl > 0; --cl) {
        int m = 0;
        for (int k = 0; k < nt; ++k) m += (min(per, n - k * per) + 31) / 32 == cl;
        int ms = m;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
          const int a = __shfl_up_sync(0xffffffffu, ms, d);
          if (lane >= d) ms += a;
        }
        int r = ms - m;
        for (int k = 0; k < nt; ++k) {
          const int c = min(per, n - k * per);
          if ((c + 31) / 32 != cl) continue;
          // In the first tile's class, rank 0 takes slot 0 and later ranks close the gap that it leaves.
          int* q = tiles + 4 * (cl != cw ? done + r : r ? done + r - 1 : 0);
          ++r;
          q[0] = lane;
          q[1] = cs - n + k * per;
          q[2] = c;
          q[3] = cl * 32;
        }
        done += __shfl_sync(0xffffffffu, ms, 31) - (cl == cw);
        // Tiles of at most 64 tokens go to the narrow kernel.
        if (cl == 3 && lane == 0) meta[1] = done;
      }
      if (lane == 31) meta[0] = ts;
    }
    __syncwarp();
    if (lane < TOP_K) {
      const int e = (ids[t * TOP_K + lane] - local_start[0]) & 255, r = pos[t * TOP_K + lane];
      const int p = r >= 0 ? base[e] + r : -1;
      sp[lane] = p;
      pos[t * TOP_K + lane] = p;
    }
  }
  __syncthreads();
  // Tokens without a local route have no row to copy.
  if (!any) return;
  float f[16];
  if (F32) {
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      // SGLang's pooler output is a BF16 tensor, so this code rounds the FP32 GEMM result before the norm.
      f[k] = __bfloat162float(__float2bfloat16(reinterpret_cast<const float*>(a)[k]));
    }
  }
  if (nw) {
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      if (!F32) f[k] = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(v)[k]);
      ss += f[k] * f[k];
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) red[tid >> 5] = ss;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += red[w];
    const float sc = rsqrtf(tot / KD + 1e-5f);
    const uint4 n0 = reinterpret_cast<const uint4*>(nw)[tid], n1 = reinterpret_cast<const uint4*>(nw)[tid + 256];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      // The FP32 path receives the effective BF16 weight 1 + w, so the code adds nothing to it.
      const float g = (F32 ? 0.f : 1.f) + __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(k < 8 ? &n0 : &n1)[k & 7]);
      reinterpret_cast<__nv_bfloat16*>(v)[k] = __float2bfloat16(f[k] * sc * g);
    }
  }
  *reinterpret_cast<uint4*>(row + (tid >> 3) * 40 + (tid & 7) * 4) = v[0];
  *reinterpret_cast<uint4*>(row + ((tid + 256) >> 3) * 40 + (tid & 7) * 4) = v[1];
  __syncthreads();
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int o = tid + 256 * k;
    const uint32_t* r = row + (o / 8) * 40 + o % 8;
    v[k] = make_uint4(r[0], r[8], r[16], r[24]);
  }
#pragma unroll
  for (int j = 0; j < TOP_K; ++j) {
    const int p = sp[j];
    if (p < 0) continue;
    uint4* dst = reinterpret_cast<uint4*>(xs + (size_t)p * KD);
    dst[tid] = v[0];
    dst[tid + 256] = v[1];
  }
}

// Returns the 64-column chunks per activation slot for tiles of nt padded tokens.
DEV int xchunks(int nt) { return nt <= 32 ? 8 : nt <= 64 ? 4 : nt <= 128 ? 2 : 1; }

struct Ring {
  int ws, wpar, xs, xpar;
};

// A finished gate tile's counter holds 512: 64 wide items add 8 each, or 32 narrow items add 16 each.
constexpr int GSIG = 512;

DEV int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

// One producer thread publishes each finished gate item to the down kernels, so no consumer waits on the fence.
DEV void publish_gate(uint64_t* bars, int k, int* done, int add) {
  mbar_wait(sa(&bars[48]), k & 1);
  __threadfence();
  atomicAdd(done, add);
  // Consumers wait for this phase before they arrive for their next item, so the parity wait never skips a phase.
  mbar_arrive(sa(&bars[49]));
}

// The down activation producer waits for its tile's gate outputs, starting from an earlier counter value.
DEV void wait_tile(const int* done, int ready) {
  while (ready < GSIG) {
    __nanosleep(128);
    ready = ld_acquire(done);
  }
  // The bulk tensor copies read the gate outputs through the async proxy, after the generic acquire.
  asm volatile("fence.proxy.async.global;" ::: "memory");
}

// One warpgroup computes 64 weight rows by nt tokens with one widest-tile accumulator, since split widths serialize wgmma.
template <int MODE>
DEV void item_body(Ring& rg, uint64_t* bars, const uint32_t* lut, uint32_t wring_a, uint32_t xring_a, uint8_t* stg,
                   int cw, int rgl, int start, int count, int nt, int rt, float so, __nv_bfloat16* __restrict__ out) {
  constexpr int NT = 256;
  uint64_t* wfull = bars;
  uint64_t* wempty = bars + 8;
  uint64_t* xfull = bars + 16;
  uint64_t* xempty = bars + 24;
  const int lane = threadIdx.x & 31;
  const uint32_t lut_a = sa(lut);
  float acc[NT / 2];
#pragma unroll
  for (int i = 0; i < NT / 2; ++i) acc[i] = 0.f;
  uint32_t a[2][4][4];
  // Narrow tiles pack cps chunks into one activation slot, so the ring holds more columns ahead of the wgmma.
  const int cps = xchunks(nt);
  int prev = -1;
  uint32_t xb = 0;
  for (int c2 = 0; c2 < NC2; ++c2) {
    mbar_wait(sa(&wfull[rg.ws]), rg.wpar);
    const uint32_t st = wring_a + rg.ws * WST;
    const uint4 w0 = lds128(st + rgl * 512 + lane * 16);
    const uint4 w1 = lds128(st + 4096 + rgl * 512 + lane * 16);
    const uint32_t sv = lds32(st + 8192 + (rgl * 32 + lane) * 4);
    // This fence orders the warp's generic reads before the next bulk copy overwrites the stage.
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncwarp();
    if (lane == 0) mbar_arrive(sa(&wempty[rg.ws]));
    if (++rg.ws == SW) { rg.ws = 0; rg.wpar ^= 1; }
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int c = 2 * c2 + u;
      dq_chunk(u ? w1 : w0, lds32(lut_a + ((sv >> (16 * u)) & 0xff) * 4), lds32(lut_a + ((sv >> (16 * u + 8)) & 0xff) * 4), a[u]);
      if (c % cps == 0) {
        mbar_wait(sa(&xfull[rg.xs]), rg.xpar);
        xb = xring_a + rg.xs * XSLOT;
      }
      const uint64_t d0 = sdesc(xb + (c % cps) * nt * 128);
      // Each width commits inside its own branch, because a commit after the branches makes ptxas add an empty group.
      switch (nt >> 5) {
#define MM(n) case n / 32: wg_fence(); for (int k = 0; k < 4; ++k) wgmma_rs<n>(acc, a[u][k], d0 + 2 * k); wg_commit(); break;
        MM(32) MM(64) MM(96) MM(128) MM(160) MM(192) MM(224) MM(256)
#undef MM
      }
      // After this wait the previous chunk's wgmma is done, so its fragments and finished slot are free.
      wg_wait<1>();
      if (prev >= 0 && lane == 0) mbar_arrive(sa(&xempty[prev]));
      prev = -1;
      if (c % cps == cps - 1) {
        prev = rg.xs;
        if (++rg.xs == SX) { rg.xs = 0; rg.xpar ^= 1; }
      }
    }
  }
  wg_wait<0>();
  if (lane == 0) mbar_arrive(sa(&xempty[prev]));

  const int r = (lane >> 2) & 7, q = lane & 3, ctid = threadIdx.x - 128;
  __nv_bfloat16* sb = reinterpret_cast<__nv_bfloat16*>(stg);
  if (MODE == 1) {
    // Row r is gate feature 8 rgl + r, and row r + 8 is its up feature.
    const int f = rgl * 8 + r, pr = f >> 1, pe = 2 * (4 * (pr & 7) + (pr >> 3)) + (f & 1);
    bar_cons();
#pragma unroll
    for (int j = 0; j < NT / 8; ++j)
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        if (8 * j >= nt) continue;
        const float g = acc[4 * j + b] * so, v = acc[4 * j + 2 + b] * so;
        sb[(8 * j + 2 * q + b) * 72 + pe] = __float2bfloat16(silu_mul(g, v));
      }
    bar_cons();
    for (int idx = ctid; idx < count * 8; idx += 256) {
      const int tok = idx >> 3, c = idx & 7;
      *reinterpret_cast<uint4*>(out + (size_t)(start + tok) * KD + rt * 64 + c * 8) =
          lds128(sa(stg) + tok * 144 + c * 16);
    }
  } else {
    const int feat = cw * 64 + (rgl & 3) * 16 + r;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      if (128 * p >= nt) break;
      bar_cons();
#pragma unroll
      for (int j = 16 * p; j < 16 * p + 16; ++j)
#pragma unroll
        for (int b = 0; b < 2; ++b) {
          if (8 * j >= nt) continue;
          const int tok = 8 * j + 2 * q + b - 128 * p;
          sb[tok * 136 + feat] = __float2bfloat16(acc[4 * j + b] * so);
          sb[tok * 136 + feat + 8] = __float2bfloat16(acc[4 * j + 2 + b] * so);
        }
      bar_cons();
      const int n = min(128, count - 128 * p);
      for (int idx = ctid; idx < n * 16; idx += 256) {
        const int tok = idx >> 4, c = idx & 15;
        *reinterpret_cast<uint4*>(out + (size_t)(start + 128 * p + tok) * KD + rt * 128 + c * 8) =
            lds128(sa(stg) + tok * 272 + c * 16);
      }
    }
  }
}

constexpr int SWN = 8;             // weight slots of the narrow kernel
constexpr int SXN = 3;             // activation slots of the narrow kernel
constexpr int SMEMN = 1024 + 2048 + SWN * WST + SXN * XSLOT + STG;
DEV void bar_cons4() { asm volatile("bar.sync 1, 512;" ::: "memory"); }

// Each of four consumer warpgroups computes 64 rows of a 256-row item for tiles of NT (32 or 64) tokens.
template <int MODE, int NT>
DEV void item_body_n(Ring& rg, uint64_t* bars, uint32_t lut_a, uint32_t wring_a, uint32_t xring_a, uint8_t* stg, int k,
                     int start, int count, int rt2, float so, __nv_bfloat16* __restrict__ out) {
  constexpr int CPS = NT == 32 ? 8 : 4, SPC = SWN / 2;
  static_assert(NT == 32 || NT == 64, "the narrow kernel takes tiles of 32 or 64 tokens");
  static_assert(NC2 % SPC == 0 && (2 * SPC) % CPS == 0, "an item must use whole weight ring cycles and activation slots");
  uint64_t* xfull = bars + 16;
  uint64_t* xempty = bars + 24;
  const int lane = threadIdx.x & 31, wi = (threadIdx.x >> 5) & 3, h = k >> 1, rgl = (k & 1) * 4 + wi;
  float acc[NT / 2];
#pragma unroll
  for (int i = 0; i < NT / 2; ++i) acc[i] = 0.f;
  uint32_t a[2][4][4];
  // Each item fills whole ring cycles, so it starts at weight slot 0 with parity 0.
  const uint32_t wst = wring_a + h * WST + rgl * 512 + lane * 16, sst = wring_a + h * WST + 8192 + (rgl * 32 + lane) * 4;
  const uint32_t wfull_a = sa(bars + h), wempty_a = sa(bars + 8 + h);
  int prev = -1;
  uint64_t dx = 0;
  for (int cy = 0; cy < NC2 / SPC; ++cy) {
#pragma unroll
    for (int j = 0; j < SPC; ++j) {
      mbar_wait(wfull_a + 16 * j, cy & 1);
      const uint4 w0 = lds128(wst + 2 * j * WST);
      const uint4 w1 = lds128(wst + 2 * j * WST + 4096);
      const uint32_t sv = lds32(sst + 2 * j * WST);
      // This fence orders the warp's generic reads before the next bulk copy overwrites the stage.
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncwarp();
      if (lane == 0) mbar_arrive(wempty_a + 16 * j);
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int c = 2 * j + u;
        dq_chunk(u ? w1 : w0, lds32(lut_a + ((sv >> (16 * u)) & 0xff) * 4), lds32(lut_a + ((sv >> (16 * u + 8)) & 0xff) * 4), a[u]);
        if (c % CPS == 0) {
          mbar_wait(sa(&xfull[rg.xs]), rg.xpar);
          dx = sdesc(xring_a + rg.xs * XSLOT);
        }
        const uint64_t d0 = dx + (c % CPS) * NT * 8;
        wg_fence();
#pragma unroll
        for (int i = 0; i < 4; ++i) wgmma_rs<NT>(acc, a[u][i], d0 + 2 * i);
        wg_commit();
        // After this wait the previous chunk's wgmma is done, so its fragments and finished slot are free.
        wg_wait<1>();
        if (c % CPS == 0 && prev >= 0 && lane == 0) mbar_arrive(sa(&xempty[prev]));
        if (c % CPS == CPS - 1) {
          prev = rg.xs;
          if (++rg.xs == SXN) { rg.xs = 0; rg.xpar ^= 1; }
        }
      }
    }
  }
  wg_wait<0>();
  if (lane == 0) mbar_arrive(sa(&xempty[prev]));

  const int r = (lane >> 2) & 7, q = lane & 3, ctid = threadIdx.x - 128;
  __nv_bfloat16* sb = reinterpret_cast<__nv_bfloat16*>(stg);
  bar_cons4();
  if (MODE == 1) {
    // Row r is gate feature 8 rgl + r of this half, and row r + 8 is its up feature.
    const int f = rgl * 8 + r, pr = f >> 1, pe = 2 * (4 * (pr & 7) + (pr >> 3)) + (f & 1);
#pragma unroll
    for (int j = 0; j < NT / 8; ++j)
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        const float g = acc[4 * j + b] * so, v = acc[4 * j + 2 + b] * so;
        sb[(8 * j + 2 * q + b) * 136 + h * 64 + pe] = __float2bfloat16(silu_mul(g, v));
      }
    bar_cons4();
    for (int idx = ctid; idx < count * 16; idx += 512) {
      const int tok = idx >> 4, c = idx & 15;
      *reinterpret_cast<uint4*>(out + (size_t)(start + tok) * KD + rt2 * 128 + c * 8) = lds128(sa(stg) + tok * 272 + c * 16);
    }
  } else {
    const int feat = h * 128 + (k & 1) * 64 + wi * 16 + r;
#pragma unroll
    for (int j = 0; j < NT / 8; ++j)
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        const int tok = 8 * j + 2 * q + b;
        sb[tok * 264 + feat] = __float2bfloat16(acc[4 * j + b] * so);
        sb[tok * 264 + feat + 8] = __float2bfloat16(acc[4 * j + 2 + b] * so);
      }
    bar_cons4();
    for (int idx = ctid; idx < count * 32; idx += 512) {
      const int tok = idx >> 5, c = idx & 31;
      *reinterpret_cast<uint4*>(out + (size_t)(start + tok) * KD + rt2 * 256 + c * 8) = lds128(sa(stg) + tok * 528 + c * 16);
    }
  }
}

// Persistent GEMM over tiles of at most 64 tokens with four consumer warpgroups, so more warps hide dequantization latency.
template <int MODE>
__global__ void __launch_bounds__(640, 1)
gemm_n_kernel(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ wpk, const float* __restrict__ gscale,
              const int* __restrict__ meta, int* __restrict__ done, __nv_bfloat16* __restrict__ out) {
  constexpr int R = MODE == 1 ? 32 : 16;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~static_cast<uintptr_t>(1023));
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem);
  uint32_t* lut = reinterpret_cast<uint32_t*>(smem + 1024);
  uint8_t* wring = smem + 2048;
  uint8_t* xring = wring + SWN * WST;
  uint8_t* stg = xring + SXN * XSLOT;
  if (threadIdx.x == 0) {
    for (int s = 0; s < SWN; ++s) { mbar_init(sa(&bars[s]), 1); mbar_init(sa(&bars[8 + s]), 8); }
    for (int s = 0; s < SXN; ++s) { mbar_init(sa(&bars[16 + s]), 1); mbar_init(sa(&bars[24 + s]), 16); }
    mbar_init(sa(&bars[48]), 16);
    mbar_init(sa(&bars[49]), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (threadIdx.x < 64) {
    reinterpret_cast<uint4*>(lut)[threadIdx.x] = reinterpret_cast<const uint4*>(universal_scale_lut)[threadIdx.x];
  }
  __syncthreads();
  // The down kernels may start on SMs that this kernel leaves, since they wait on per-tile gate counters.
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int t0 = meta[1], n_items = (meta[0] - meta[1]) * R;
  const int* tiles = meta + 2 + LC;

  if (threadIdx.x < 128) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;");
    if (threadIdx.x == 0) {
      // Each stage copies the same columns of row tiles 2 rt2 and 2 rt2 + 1 into consecutive slots.
      int ws = 0, wpar = 1;
      for (int item = blockIdx.x; item < n_items; item += gridDim.x) {
        const int e = tiles[4 * (t0 + item / R)], rt2 = item % R;
        const uint8_t* wsrc = wpk + (size_t)(e * 2 * R + 2 * rt2) * NC2 * WST;
        for (int c2 = 0; c2 < NC2; ++c2)
          for (int hh = 0; hh < 2; ++hh) {
            mbar_wait(sa(&bars[8 + ws]), wpar);
            mbar_expect(sa(&bars[ws]), WST);
            bulk_g2s(sa(wring + ws * WST), wsrc + ((size_t)hh * NC2 + c2) * WST, WST, sa(&bars[ws]));
            if (++ws == SWN) { ws = 0; wpar ^= 1; }
          }
      }
    } else if (threadIdx.x == 32) {
      // Activation slots stream independently of the weights, so a full weight ring never delays them.
      int xs = 0, xpar = 1;
      int ready = MODE == 2 && blockIdx.x < n_items ? ld_acquire(done + t0 + blockIdx.x / R) : 0;
      for (int item = blockIdx.x; item < n_items; item += gridDim.x) {
        if (MODE == 2) {
          wait_tile(done + t0 + item / R, ready);
          if (item + gridDim.x < n_items) ready = ld_acquire(done + t0 + (item + gridDim.x) / R);
        }
        const int* t = tiles + 4 * (t0 + item / R);
        const int start = t[1], nt = t[3], cps = xchunks(nt);
        for (int c = 0; c < 2 * NC2; c += cps) {
          mbar_wait(sa(&bars[24 + xs]), xpar);
          mbar_expect(sa(&bars[16 + xs]), cps * nt * 128);
          for (int hh = 0; hh < cps; ++hh)
            for (int b = 0; b < nt / 32; ++b)
              tma_x(sa(xring + xs * XSLOT + hh * nt * 128 + b * 4096), &xmap, (c + hh) * 64, start + 32 * b, sa(&bars[16 + xs]));
          if (++xs == SXN) { xs = 0; xpar ^= 1; }
        }
      }
    } else if (MODE == 1 && threadIdx.x == 64) {
      int k = 0;
      for (int item = blockIdx.x; item < n_items; item += gridDim.x, ++k) publish_gate(bars, k, done + t0 + item / R, GSIG / R);
    }
    return;
  }
  // The launch gives 96 registers per thread, and the producer's 72 freed registers cover 16 more per consumer thread.
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;");
  const int k = (threadIdx.x >> 7) - 1;
  Ring rg = {0, 0, 0, 0};
  const uint32_t wring_a = sa(wring), xring_a = sa(xring), lut_a = sa(lut);
  for (int item = blockIdx.x; item < n_items; item += gridDim.x) {
    const int* t = tiles + 4 * (t0 + item / R);
    const int e = t[0], start = t[1], count = t[2], nt = t[3], rt2 = item % R;
    if (nt == 32) item_body_n<MODE, 32>(rg, bars, lut_a, wring_a, xring_a, stg, k, start, count, rt2, gscale[e] * 128.f, out);
    else item_body_n<MODE, 64>(rg, bars, lut_a, wring_a, xring_a, stg, k, start, count, rt2, gscale[e] * 128.f, out);
    if (MODE == 1) {
      if (item >= gridDim.x) mbar_wait(sa(&bars[49]), (item / gridDim.x - 1) & 1);
      __syncwarp();
      if ((threadIdx.x & 31) == 0) mbar_arrive(sa(&bars[48]));
    }
  }
  // Waiting for the wide kernel here keeps this grid from completing before it, so later normal launches see both outputs.
  asm volatile("griddepcontrol.wait;" ::: "memory");
}

// Persistent grouped GEMM: MODE 1 writes silu(gate) * up for 64 features, MODE 2 writes 128 down rows.
template <int MODE>
__global__ void __launch_bounds__(384, 1)
gemm_kernel(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ wpk, const float* __restrict__ gscale,
            const int* __restrict__ meta, int* __restrict__ done, __nv_bfloat16* __restrict__ out) {
  constexpr int R = MODE == 1 ? 64 : 32;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~static_cast<uintptr_t>(1023));
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem);
  uint32_t* lut = reinterpret_cast<uint32_t*>(smem + 1024);
  uint8_t* wring = smem + 2048;
  uint8_t* xring = wring + SW * WST;
  uint8_t* stg = xring + SX * XSLOT;
  if (threadIdx.x == 0) {
    for (int s = 0; s < SW; ++s) { mbar_init(sa(&bars[s]), 1); mbar_init(sa(&bars[8 + s]), 8); }
    for (int s = 0; s < SX; ++s) { mbar_init(sa(&bars[16 + s]), 1); mbar_init(sa(&bars[24 + s]), 8); }
    mbar_init(sa(&bars[48]), 8);
    mbar_init(sa(&bars[49]), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (threadIdx.x < 64) {
    reinterpret_cast<uint4*>(lut)[threadIdx.x] = reinterpret_cast<const uint4*>(universal_scale_lut)[threadIdx.x];
  }
  __syncthreads();
  // The narrow kernel may start on the SMs this kernel leaves, because it reads nothing this kernel writes.
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int n_items = meta[1] * R;
  const int* tiles = meta + 2 + LC;

  if (threadIdx.x < 128) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
    if (threadIdx.x == 0) {
      // Weight stages stream as far ahead as their ring allows, also across work items.
      int ws = 0, wpar = 1;
      for (int item = blockIdx.x; item < n_items; item += gridDim.x) {
        const int e = tiles[4 * (item / R)], rt = item % R;
        const uint8_t* wsrc = wpk + (size_t)(e * R + rt) * NC2 * WST;
        for (int c2 = 0; c2 < NC2; ++c2) {
          mbar_wait(sa(&bars[8 + ws]), wpar);
          mbar_expect(sa(&bars[ws]), WST);
          bulk_g2s(sa(wring + ws * WST), wsrc + c2 * WST, WST, sa(&bars[ws]));
          if (++ws == SW) { ws = 0; wpar ^= 1; }
        }
      }
    } else if (threadIdx.x == 32) {
      // Activation slots stream independently of the weights, so a full weight ring never delays them.
      int xs = 0, xpar = 1;
      int ready = MODE == 2 && blockIdx.x < n_items ? ld_acquire(done + blockIdx.x / R) : 0;
      for (int item = blockIdx.x; item < n_items; item += gridDim.x) {
        if (MODE == 2) {
          wait_tile(done + item / R, ready);
          if (item + gridDim.x < n_items) ready = ld_acquire(done + (item + gridDim.x) / R);
        }
        const int* t = tiles + 4 * (item / R);
        const int start = t[1], nt = t[3], cps = xchunks(nt);
        for (int c = 0; c < 2 * NC2; c += cps) {
          mbar_wait(sa(&bars[24 + xs]), xpar);
          mbar_expect(sa(&bars[16 + xs]), cps * nt * 128);
          for (int h = 0; h < cps; ++h)
            for (int b = 0; b < nt / 32; ++b)
              tma_x(sa(xring + xs * XSLOT + h * nt * 128 + b * 4096), &xmap, (c + h) * 64, start + 32 * b, sa(&bars[16 + xs]));
          if (++xs == SX) { xs = 0; xpar ^= 1; }
        }
      }
    } else if (MODE == 1 && threadIdx.x == 64) {
      int k = 0;
      for (int item = blockIdx.x; item < n_items; item += gridDim.x, ++k) publish_gate(bars, k, done + item / R, GSIG / R);
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");
  const int cw = (threadIdx.x >> 7) - 1, rgl = cw * 4 + ((threadIdx.x >> 5) & 3);
  Ring rg = {0, 0, 0, 0};
  const uint32_t wring_a = sa(wring), xring_a = sa(xring);
  for (int item = blockIdx.x; item < n_items; item += gridDim.x) {
    const int* t = tiles + 4 * (item / R);
    const int e = t[0], start = t[1], count = t[2], nt = t[3], rt = item % R;
    const float so = gscale[e] * 128.f;
    item_body<MODE>(rg, bars, lut, wring_a, xring_a, stg, cw, rgl, start, count, nt, rt, so, out);
    if (MODE == 1) {
      if (item >= gridDim.x) mbar_wait(sa(&bars[49]), (item / gridDim.x - 1) & 1);
      __syncwarp();
      if ((threadIdx.x & 31) == 0) mbar_arrive(sa(&bars[48]));
    }
  }
  // The down kernel starts early with PDL, so it waits for the narrow gate kernel before it completes.
  asm volatile("griddepcontrol.wait;" ::: "memory");
}

// out[t] is the weighted sum of rmsnorm(y * (1 + w)) over its local routes, with one block per token.
__global__ void __launch_bounds__(128) final_kernel(const __nv_bfloat16* __restrict__ y, const int* __restrict__ pos,
                                                    const float* __restrict__ tw, const __nv_bfloat16* __restrict__ nw,
                                                    __nv_bfloat16* __restrict__ out) {
  // Each thread reads back only its own norm weights, so shared memory frees registers without a barrier.
  __shared__ uint4 snw[4][128];
  __shared__ float part[2][4];
  const int t = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  // Lanes 0 to 7 of every warp hold the token's route positions and weights.
  const int pl = lane < TOP_K ? pos[t * TOP_K + lane] : -1;
  const float wl = pl >= 0 ? tw[t * TOP_K + lane] : 0.f;
  unsigned mask = __ballot_sync(0xffffffffu, pl >= 0);
#pragma unroll
  for (int h = 0; h < 4; ++h) snw[h][threadIdx.x] = *reinterpret_cast<const uint4*>(nw + h * 1024 + threadIdx.x * 8);
  float acc[4][8] = {};
  for (int it = 0; mask; ++it) {
    const int jr = __ffs(mask) - 1;
    mask &= mask - 1;
    const int p = __shfl_sync(0xffffffffu, pl, jr);
    const float wr = __shfl_sync(0xffffffffu, wl, jr);
    uint4 u[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) u[h] = *reinterpret_cast<const uint4*>(y + (size_t)p * KD + h * 1024 + threadIdx.x * 8);
    float sq = 0.f;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const uint4 nv = snw[h][threadIdx.x];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const float v = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&u[h])[k]) *
                        (1.f + __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&nv)[k]));
        sq += v * v;
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    // Two alternating halves of part let a fast warp write one route while a slow warp reads another.
    if (lane == 0) part[it & 1][warp] = sq;
    __syncthreads();
    const float c = wr * rsqrtf((part[it & 1][0] + part[it & 1][1] + part[it & 1][2] + part[it & 1][3]) / KD + 1e-8f);
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const uint4 nv = snw[h][threadIdx.x];
#pragma unroll
      for (int k = 0; k < 8; ++k)
        acc[h][k] += c * __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&u[h])[k]) *
                     (1.f + __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&nv)[k]));
    }
  }
#pragma unroll
  for (int h = 0; h < 4; ++h) {
    __align__(16) __nv_bfloat16 o[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) o[k] = __float2bfloat16(acc[h][k]);
    *reinterpret_cast<uint4*>(out + (size_t)t * KD + h * 1024 + threadIdx.x * 8) = *reinterpret_cast<uint4*>(o);
  }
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

template <int MODE>
static void launch_gemm(const torch::Tensor& xin, const torch::Tensor& wpk, const torch::Tensor& gs, const torch::Tensor& meta,
                        int* done, torch::Tensor& out, cudaStream_t stream) {
  CUtensorMap map;
  const cuuint64_t dims[2] = {(cuuint64_t)KD, (cuuint64_t)xin.size(0)};
  const cuuint64_t strides[1] = {(cuuint64_t)KD * 2};
  const cuuint32_t box[2] = {64, 32};
  const cuuint32_t estr[2] = {1, 1};
  TORCH_CHECK(encode_fn()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, xin.data_ptr(), dims, strides, box, estr,
                          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS, "tensor map encoding failed");
  static int sms = 0;
  if (!sms) {
    cudaFuncSetAttribute(gemm_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    cudaFuncSetAttribute(gemm_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    cudaFuncSetAttribute(gemm_n_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEMN);
    cudaFuncSetAttribute(gemm_n_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEMN);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, xin.get_device());
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(sms);
  cfg.blockDim = dim3(384);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  // The down GEMM starts during the narrow gate kernel, because its items wait on per-tile gate counters.
  cfg.numAttrs = MODE == 2 ? 1 : 0;
  TORCH_CHECK(cudaLaunchKernelEx(&cfg, gemm_kernel<MODE>, map, wpk.data_ptr<uint8_t>(), gs.data_ptr<float>(),
                                 meta.data_ptr<int>(), done, reinterpret_cast<__nv_bfloat16*>(out.data_ptr())) == cudaSuccess,
              "wide gemm launch failed");
  cfg.blockDim = dim3(640);
  cfg.dynamicSmemBytes = SMEMN;
  cfg.numAttrs = 1;
  TORCH_CHECK(cudaLaunchKernelEx(&cfg, gemm_n_kernel<MODE>, map, wpk.data_ptr<uint8_t>(), gs.data_ptr<float>(),
                                 meta.data_ptr<int>(), done, reinterpret_cast<__nv_bfloat16*>(out.data_ptr())) == cudaSuccess,
              "narrow gemm launch failed");
}

// The caller zeroes meta's first 2 + LC entries, and route_count then fills them with route ranks and counts.
void route_count(torch::Tensor lhi, c10::optional<torch::Tensor> llo, torch::Tensor bias, torch::Tensor local_start,
                 torch::Tensor topk_w, torch::Tensor topk_ids, torch::Tensor meta, double mult, double scale, double eps) {
  const int T = lhi.size(0), routes = T * TOP_K, max_tiles = LC + routes / 256 + 1;
  TORCH_CHECK(lhi.scalar_type() == torch::kFloat32 && lhi.size(1) == 256 && lhi.stride(1) == 1 && lhi.stride(0) % 4 == 0,
              "logits must be FP32 [T, 256] rows with a 16-byte stride");
  TORCH_CHECK(!llo || (llo->scalar_type() == torch::kFloat32 && llo->sizes() == lhi.sizes() && llo->strides() == lhi.strides()),
              "both logit halves must have the same layout");
  TORCH_CHECK(bias.scalar_type() == torch::kFloat32 && bias.numel() == 256 && bias.is_contiguous(), "bias must be FP32 [256]");
  TORCH_CHECK(local_start.scalar_type() == torch::kInt32 && topk_ids.scalar_type() == torch::kInt32 &&
              topk_w.scalar_type() == torch::kFloat32 && topk_ids.is_contiguous() && topk_w.is_contiguous() &&
              topk_ids.numel() == routes && topk_w.numel() == routes, "bad routing outputs");
  TORCH_CHECK(meta.scalar_type() == torch::kInt32 && meta.numel() == 2 + LC + 5 * max_tiles + routes, "meta has the wrong size");
  if (T == 0) return;
  route_kernel<<<(T + RW - 1) / RW, RW * 32, 0, at::cuda::getCurrentCUDAStream()>>>(
      lhi.data_ptr<float>(), llo ? llo->data_ptr<float>() : nullptr, static_cast<int>(lhi.stride(0)), bias.data_ptr<float>(),
      local_start.data_ptr<int>(), T, static_cast<float>(mult), static_cast<float>(scale), static_cast<float>(eps),
      topk_w.data_ptr<float>(), topk_ids.data_ptr<int>(), meta.data_ptr<int>(), meta.data_ptr<int>() + 2 + LC + 4 * max_tiles);
}

// The caller passes meta after route_count has filled its counters and route ranks.
torch::Tensor moe_prefill(torch::Tensor x, torch::Tensor ids, torch::Tensor local_start, torch::Tensor tw,
                          torch::Tensor w13, torch::Tensor gs13, torch::Tensor w2, torch::Tensor gs2, torch::Tensor norm_w,
                          c10::optional<torch::Tensor> in_norm, torch::Tensor meta) {
  const int T = x.size(0), routes = T * TOP_K, max_tiles = LC + routes / 256 + 1;
  const bool f32 = x.scalar_type() == torch::kFloat32;
  TORCH_CHECK(x.size(1) == KD && x.stride(1) == 1 && (f32 ? x.stride(0) % 4 == 0 && in_norm.has_value() : x.is_contiguous()),
              "x must be [T, 4096] BF16 rows, or FP32 rows of 16-byte stride with a norm weight");
  TORCH_CHECK(ids.scalar_type() == torch::kInt32 && ids.is_contiguous() && local_start.scalar_type() == torch::kInt32,
              "ids and local_start must be int32");
  TORCH_CHECK(meta.scalar_type() == torch::kInt32 && meta.numel() == 2 + LC + 5 * max_tiles + routes, "meta has the wrong size");
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  int* pos = meta.data_ptr<int>() + 2 + LC + 4 * max_tiles;
  auto opts = x.options().dtype(torch::kBFloat16);
  auto xs = torch::empty({routes, KD}, opts);
  const __nv_bfloat16* nwp = in_norm ? reinterpret_cast<const __nv_bfloat16*>(in_norm->data_ptr()) : nullptr;
  auto gather = f32 ? gather_kernel<true> : gather_kernel<false>;
  gather<<<T, 256, 0, stream>>>(x.data_ptr(), static_cast<int>(x.stride(0)), nwp, ids.data_ptr<int>(),
                                local_start.data_ptr<int>(), meta.data_ptr<int>(), pos, max_tiles,
                                reinterpret_cast<__nv_bfloat16*>(xs.data_ptr()));
  auto inter = torch::empty({routes, KD}, opts);
  launch_gemm<1>(xs, w13, gs13, meta, pos + routes, inter, stream);
  // The down GEMM writes y over the sorted activations, which the gate/up GEMM no longer needs.
  launch_gemm<2>(inter, w2, gs2, meta, pos + routes, xs, stream);
  auto out = torch::empty({T, KD}, opts);
  final_kernel<<<T, 128, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(xs.data_ptr()), pos, tw.data_ptr<float>(),
                                      reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr()),
                                      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
  return out;
}
"""

_mb_CPP_SRC = """
torch::Tensor moe_prefill(torch::Tensor x, torch::Tensor ids, torch::Tensor local_start, torch::Tensor tw,
                          torch::Tensor w13, torch::Tensor gs13, torch::Tensor w2, torch::Tensor gs2, torch::Tensor norm_w,
                          c10::optional<torch::Tensor> in_norm, torch::Tensor meta);
void route_count(torch::Tensor lhi, c10::optional<torch::Tensor> llo, torch::Tensor bias, torch::Tensor local_start,
                 torch::Tensor topk_w, torch::Tensor topk_ids, torch::Tensor meta, double mult, double scale, double eps);
"""


def _mb_wgmma_defs():
    """Emits wgmma m64nNk16 wrappers with A in registers and B in shared memory for each token width."""
    out = ["template <int N> DEV void wgmma_rs(float* d, const uint32_t* a, uint64_t desc);"]
    for n in range(32, 257, 32):
        regs = n // 2
        d_list = ",".join(f"%{i}" for i in range(regs))
        a_list = ",".join(f"%{regs + i}" for i in range(4))
        outs = ", ".join(f'"+f"(d[{i}])' for i in range(regs))
        out.append(
            f"template <> DEV void wgmma_rs<{n}>(float* d, const uint32_t* a, uint64_t desc) {{\n"
            f'  asm volatile("{{.reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 '
            f'{{{d_list}}}, {{{a_list}}}, %{regs + 4}, p, 1, 1, 0;}}\\n"\n'
            f"               : {outs}\n"
            f'               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));\n'
            "}")
    return "\n".join(out)


_mb_ext = None
# Tools set this to print ptxas register and spill reports when the module compiles.
PTXAS_VERBOSE = False


def _mb_scale_table_defs():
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


def _mb_module():
    global _mb_ext
    if _mb_ext is None:
        # The ptxas register usage level 8 measured up to 0.5% faster on every scored case.
        flags = ["-O3", "-Xptxas=--register-usage-level=8", "-prec-div=false", "-prec-sqrt=false", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"]
        if PTXAS_VERBOSE:
            flags.append("-Xptxas=-v")
        _mb_ext = load_inline(name="moe_prefill_p14b", cpp_sources=_mb_CPP_SRC,
                           cuda_sources=_mb_CUDA_SRC.replace("WGMMA_DEFS", _mb_wgmma_defs()).replace("SCALE_TABLE_VALUES", _mb_scale_table_defs()),
                           functions=["moe_prefill", "route_count"], extra_cuda_cflags=flags,
                           verbose=PTXAS_VERBOSE)
    return _mb_ext


# Bit position of each E2M1 code bit (m, e0, e1, sign) in its word, by [parity][pair], as dq_word reads it.
_mb_POS = [[[6, 7, 8, 15], [28, 29, 30, 5], [25, 26, 27, 2], [4, 0, 1, 3]],
        [[22, 23, 24, 31], [12, 13, 14, 21], [9, 10, 11, 18], [20, 16, 17, 19]]]


def _words(c):
    """Packs uint8 codes [..., 2 (parity), 4 (pair)] into int32 words in the bit layout of dq_word."""
    c = c.to(torch.int32)
    w = torch.zeros(c.shape[:-2], dtype=torch.int32, device=c.device)
    for par in range(2):
        for pair in range(4):
            for b in range(4):
                w |= ((c[..., par, pair] >> b) & 1) << _mb_POS[par][pair][b]
    return w


def _codes(w):
    """Unpacks uint8 [N, K/2] E2M1 pairs into uint8 [N, K] codes."""
    return torch.stack((w & 0xF, w >> 4), -1).view(w.shape[0], -1)


def _stages_a(w, sf):
    """Packs codes and E4M3 scales into stages of 16-byte lane fragments per row group, then 4-byte lane scales."""
    n, k = w.shape[0], w.shape[1] * 2
    g, c = n // 16, k // 64
    # [g, rhalf, r, c, q, h, p, parity] -> [g, c, r, q, rhalf, h, parity, p]
    codes = _codes(w).view(g, 2, 8, c, 4, 2, 4, 2).permute(0, 3, 2, 4, 1, 5, 7, 6)
    words = _words(codes).reshape(g, c, 32, 4)
    # [g, rhalf, r, c/2, chunk, q] -> [g, c/2, r, q, chunk, rhalf], so a lane holds two chunks' scales.
    scales = sf.view(torch.uint8).view(g, 2, 8, c // 2, 2, 4).permute(0, 3, 2, 5, 4, 1)
    wv = words.view(g // 8, 8, c // 2, 2, 32, 4).permute(0, 2, 3, 1, 4, 5).contiguous().view(torch.uint8)
    sv = scales.reshape(g // 8, 8, c // 2, 128).permute(0, 2, 1, 3)
    return torch.cat((wv.reshape(g // 8, c // 2, 8192), sv.reshape(g // 8, c // 2, 1024)), -1)


def _mb_prepare(weights):
    """Repacks the 32 local experts' NVFP4 weights losslessly into the kernels' stage layout."""
    w13, s13, w2, s2 = weights["w13"], weights["w13_sf"], weights["w2"], weights["w2_sf"]
    n_exp, n13 = w13.shape[:2]
    half = n13 // 2
    p13, p2 = [], []
    for e in range(n_exp):
        # Each 16-row group holds 8 gate rows and then their 8 up rows, so one thread gets both.
        rows = torch.stack((w13[e, :half].view(half // 8, 8, -1), w13[e, half:].view(half // 8, 8, -1)), 1).reshape(n13, -1)
        srow = torch.stack((s13[e, :half].view(half // 8, 8, -1), s13[e, half:].view(half // 8, 8, -1)), 1).reshape(n13, -1)
        p13.append(_stages_a(rows, srow))
        p2.append(_stages_a(w2[e], s2[e]))
    state = {"ext": _mb_module(), "w13": torch.stack(p13), "w2": torch.stack(p2),
             "gs13": weights["w13_gs"].float().contiguous(), "gs2": weights["w2_gs"].float().contiguous(),
             "norm_w": weights["post_expert_norm"].contiguous()}
    torch.cuda.synchronize()
    return state


def _mb_meta(tokens, device):
    """Returns moe_prefill's metadata buffer: route counters, the tile list, the route positions and per-tile gate counters."""
    routes = tokens * TOP_K
    return torch.empty(2 + LOCAL_EXPERTS + 5 * (LOCAL_EXPERTS + routes // 256 + 1) + routes, dtype=torch.int32,
                       device=device)


def _route(state, lhi, llo, local_start, meta):
    """Returns SGLang's top-8 weights and ids for the logits lhi (+ llo), and ranks the local routes in meta."""
    routing, tokens = state["routing"], lhi.shape[0]
    topk_weights = torch.empty((tokens, TOP_K), dtype=torch.float32, device=lhi.device)
    topk_ids = torch.empty((tokens, TOP_K), dtype=torch.int32, device=lhi.device)
    state["moe"]["ext"].route_count(lhi, llo, routing.expert_bias, local_start.to(torch.int32), topk_weights, topk_ids,
                                    meta, routing.router_output_multiplier, routing.route_scale,
                                    routing.router_score_division_eps)
    return topk_weights, topk_ids


def _mb_call(state, x, topk_weights, topk_ids, local_start, meta, pre_norm_w=None):
    """Returns the weighted post-normed expert sum per token, applying the pre-expert RMSNorm first when pre_norm_w is set."""
    return state["ext"].moe_prefill(x, topk_ids.to(torch.int32).contiguous(), local_start.to(torch.int32),
                                    topk_weights.float().contiguous(), state["w13"], state["gs13"],
                                    state["w2"], state["gs2"], state["norm_w"], pre_norm_w, meta)

_pa_CUDA_SRC = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp8.h>
#include <cooperative_groups.h>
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
  uint8_t* qbuf;      // Prepared queries of each 8-token block and head pair, in the attention kernel's shared-memory layout.
  float* part_o;
  float* part_ml;
  int* cnt;           // Balanced mode: written partials per unit, which the merging CTA resets to zero.
  __nv_bfloat16* out;
  int B, L, NB, Hq, Hkv, G, qkv_stride, pt_stride, page_shift, window, nsplit;
  float qk_scale;
};

constexpr int PREP_STEPS = 8;  // The prep kernel holds up to this many steps of four head rows in registers.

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

// Each warp handles one padded token and reads its rows in steps of four heads.
__global__ void __launch_bounds__(64) prep_kernel(Params p) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int lane = threadIdx.x & 31, tw = blockIdx.x * 2 + (threadIdx.x >> 5);
  if (tw >= p.B * p.NB * 8) return;
  const int b = tw / (p.NB * 8), t = tw % (p.NB * 8), vb = b * p.NB + t / 8, j = t % 8, hgs = p.Hkv / 2;
  // Each lane holds 8 consecutive dims, and each group of 8 lanes holds one head row.
  const int sub = lane & 7, hg = lane >> 3, steps = (p.Hq + 2 * p.Hkv) / 4;
  const bool real = t < p.L;
  const size_t tok = (size_t)b * p.L + t;
  const uint4* row = reinterpret_cast<const uint4*>(p.qkv + tok * p.qkv_stride) + sub;
  uint4 raw[PREP_STEPS];
#pragma unroll
  for (int c = 0; c < PREP_STEPS; ++c) raw[c] = real && c < steps ? row[(4 * c + hg) * 8] : make_uint4(0, 0, 0, 0);
  // Lane i computes the angle of dim pair i, and lanes then share the four angles they need.
  float sn = 0.f, cs = 1.f;
  if (real && p.inv_freq) sincosf((float)p.positions[tok] * p.inv_freq[lane], &sn, &cs);
  float rs[4], rc[4];
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    rs[m] = __shfl_sync(0xffffffffu, sn, 4 * sub + m);
    rc[m] = __shfl_sync(0xffffffffu, cs, 4 * sub + m);
  }
  const size_t dst = real ? (size_t)p.cache_loc[tok] * p.Hkv * 64 + 8 * sub : 0;
  const float ks = *p.k_scale, vs = *p.v_scale;
#pragma unroll
  for (int c = 0; c < PREP_STEPS; ++c) {
    if (c >= steps) break;
    const int r = 4 * c + hg;
    float x[8];
    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&raw[c]);
    float ss = 0.f;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      const float2 f = __bfloat1622float2(h2[m]);
      x[2 * m] = f.x;
      x[2 * m + 1] = f.y;
      ss += f.x * f.x + f.y * f.y;
    }
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (r < p.Hq + p.Hkv) {
      const float inv = rsqrtf(ss / 64.f + 1e-5f);
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const float x0 = x[2 * m] * inv, x1 = x[2 * m + 1] * inv;
        x[2 * m] = p.inv_freq ? x0 * rc[m] - x1 * rs[m] : x0;
        x[2 * m + 1] = p.inv_freq ? x0 * rs[m] + x1 * rc[m] : x1;
      }
    }
    if (r < p.Hq) {
      const int kv = r / p.G;
      const size_t qrow = (((size_t)vb * hgs + kv / 2) * 2 + kv % 2) * 64 + j * p.G + r % p.G;
      uint2 q;
      q.x = to_e4m3x2(x[0], x[1]) | (uint32_t)to_e4m3x2(x[2], x[3]) << 16;
      q.y = to_e4m3x2(x[4], x[5]) | (uint32_t)to_e4m3x2(x[6], x[7]) << 16;
      *reinterpret_cast<uint2*>(p.qbuf + qrow * 64 + 8 * sub) = q;
    } else if (real) {
      const bool key = r < p.Hq + p.Hkv;
      const float sc = key ? ks : vs;
#pragma unroll
      for (int m = 0; m < 8; ++m) x[m] = __fdiv_rn(x[m], sc);
      uint2 q;
      q.x = to_e4m3x2(x[0], x[1]) | (uint32_t)to_e4m3x2(x[2], x[3]) << 16;
      q.y = to_e4m3x2(x[4], x[5]) | (uint32_t)to_e4m3x2(x[6], x[7]) << 16;
      uint8_t* cache = key ? p.kc + dst + (r - p.Hq) * 64 : p.vc + dst + (r - p.Hq - p.Hkv) * 64;
      *reinterpret_cast<uint2*>(cache) = q;
    }
  }
}

__device__ __forceinline__ uint64_t smem_desc(const void* ptr, int lbo, int sbo, int layout = 1) {
  uint32_t addr = (uint32_t)__cvta_generic_to_shared(ptr);
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) |
         ((uint64_t)((sbo >> 4) & 0x3FFF) << 32) | ((uint64_t)layout << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
// Pins accumulator registers after a wgmma wait so the compiler cannot read them before the asynchronous MMA has finished.
__device__ __forceinline__ void fence_regs(float* r) {
  #pragma unroll
  for (int i = 0; i < 32; ++i) asm volatile("" : "+f"(r[i])::"memory");
}
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
// S (64 rows x 64 keys) from shared-memory operands; the first K slice overwrites the accumulator.
__device__ __forceinline__ void wgmma_qk_ss(float* d, uint64_t qdesc, uint64_t kdesc, bool first) {
  if (first)
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, 0, 1, 1;\n"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]) : "l"(qdesc), "l"(kdesc));
  else
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, 1, 1, 1;\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "l"(qdesc), "l"(kdesc));
}



__device__ __forceinline__ float2 h2f(uint32_t a) { return __half22float2(*reinterpret_cast<__half2*>(&a)); }

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_u32(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, int parity) {
  asm volatile("{\n .reg .pred P1;\n WAIT%=:\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n @P1 bra DONE%=;\n bra WAIT%=;\n DONE%=:\n}\n"
               :: "r"(smem_u32(bar)), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void cp_async_arrive(uint64_t* bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void named_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
struct Variant {
  const void* fn;
  int threads;
  size_t smem;
};
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }


// Adds P (registers, 16 keys) x V to O, where 8 extra columns of ones in V accumulate row sums.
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

constexpr int NK = 64;          // Keys per tile.
#ifndef PF_NWG
#define PF_NWG 3
#endif
constexpr int NWG = PF_NWG;     // Consumer warpgroups, each with 64 query rows (an 8-token block of one KV head's 8 query heads).
constexpr int QS = 8;           // FP8 key/value ring stages.
constexpr int QD = 6;           // Each loader warp keeps this many tiles loading before it reads the page ids of the next one.
constexpr int QR = QD + 2;      // Each loader warp has this many page-table ring slots.
constexpr int QV = 3;           // FP16 value stages.
constexpr int PT = 128 * (NWG + 1);
constexpr int KTB = NK * 64;    // Bytes of one tile of FP8 keys (or values) of one head.
constexpr int V16B = 9 * NK * 16; // FP16 values of one tile: 8 blocks of 8 dims, then a block of ones, each as [NK][8].
constexpr int MAX_UNITS = 511;   // Balanced mode handles up to this many units, the size of its prefix sums in shared memory.

// The CTA's first block, its query start, its tokens and the part of its key range that split covers.
__device__ __forceinline__ int group_range(const Params& p, int grp, int split, int& b, int& t0, int& seq, int& cs, int& ce) {
  const int gpr = (p.NB + NWG - 1) / NWG;
  b = grp / gpr;
  t0 = (grp % gpr) * NWG * 8;
  seq = p.seq_lens[b] + t0;
  const int nt = min(NWG * 8, p.L - t0);
  const int lo = p.window > 0 ? max(0, seq - p.window + 1) : 0, len = seq + nt - lo;
  const int c = (((len + p.nsplit - 1) / p.nsplit) + NK - 1) & ~(NK - 1);
  cs = lo + split * c;
  ce = min(cs + c, seq + nt);
  return (len + c - 1) / c;
}

// Prefill attention in the FA3 style: a producer warpgroup feeds three consumer warpgroups that overlap QK^T, softmax and PV.
template <bool PS1, bool BAL>
__global__ void __launch_bounds__(PT, 1) pf_kernel(Params p) {
  static_assert(!BAL || NWG == 4, "the balanced mode runs only with four consumer warpgroups");
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024 - (smem_u32(smem_raw) & 1023)) & 1023);
  uint8_t* sK = smem;                                   // FP8 keys as [QS][NK][64] with the 64-byte swizzle.
  uint8_t* sVr = sK + QS * KTB;                         // FP8 values as [QS][NK][64] with a 16-byte chunk swizzle.
  uint8_t* sV = sVr + QS * KTB;                         // FP16 values as [QV][9 dim blocks][NK][8], the unswizzled wgmma layout.
  uint8_t* sQ = sV + QV * V16B;                         // FP8 queries as [NWG][64][64] with the 64-byte swizzle.
  int* sPT = reinterpret_cast<int*>(sQ + NWG * 4096);   // Laid out as [2 loader warps][QR][32].
  uint64_t* full = reinterpret_cast<uint64_t*>(sPT + 2 * QR * 32);
  uint64_t* empty = full + QS;
  uint64_t* vfull = empty + QS;
  uint64_t* vempty = vfull + QV;
  uint64_t* kfull = vempty + QV;
  int* sPre = reinterpret_cast<int*>(kfull + QS);       // Balanced mode: tile prefix sums of the (group, KV head) units.

  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int split = blockIdx.x, hgs = p.Hkv / 2, gpr = (p.NB + NWG - 1) / NWG;
  const int sh = p.page_shift, pmask = (1 << sh) - 1;
  // The current segment is one (group, KV head) unit's whole key range or one split of it.
  int b, t0, seq, cs, ce, kh, ntiles, slot = 0;
  bool whole;
  const int* pt;
  const int U = p.B * gpr * p.Hkv;
  int u = 0, lo = 0, hi = 0;
  // In balanced mode this CTA runs tiles lo to hi of all units' tiles.
  auto unit_segment = [&]() {
    const int grp = u / p.Hkv;
    kh = u % p.Hkv;
    b = grp / gpr;
    t0 = (grp % gpr) * NWG * 8;
    seq = p.seq_lens[b] + t0;
    const int s0 = max(lo, sPre[u]), s1 = min(hi, sPre[u + 1]);
    cs = (s0 - sPre[u]) * NK;
    ce = min(seq + min(NWG * 8, p.L - t0), (s1 - sPre[u]) * NK);
    ntiles = s1 - s0;
    whole = s0 == sPre[u] && s1 == sPre[u + 1];
    slot = 2 * blockIdx.x + (s0 == lo ? 0 : 1);
    pt = p.page_table + (size_t)b * p.pt_stride;
  };
  // Moves to this CTA's next unit segment and reports whether one exists.
  auto next_segment = [&]() {
    if (!BAL || ++u >= U || sPre[u] >= hi) return false;
    unit_segment();
    return true;
  };
  if (BAL) {
    if (warp == 0) {
      // A full-layer unit attends all keys up to seq_lens plus its tokens.
      int carry = 0;
      for (int base = 0; base < U; base += 32) {
        const int uu = base + lane, gg = uu / p.Hkv, tt = (gg % gpr) * NWG * 8;
        int n = uu < U ? (p.seq_lens[gg / gpr] + min(tt + NWG * 8, p.L) + NK - 1) / NK : 0;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
          const int v = __shfl_up_sync(0xffffffffu, n, d);
          if (lane >= d) n += v;
        }
        if (uu < U) sPre[uu + 1] = carry + n;
        carry += __shfl_sync(0xffffffffu, n, 31);
      }
      if (lane == 0) sPre[0] = 0;
    }
    __syncthreads();
    const int T = sPre[U];
    lo = (int)((long long)T * blockIdx.x / gridDim.x);
    hi = (int)((long long)T * (blockIdx.x + 1) / gridDim.x);
    if (lo >= hi) { asm volatile("griddepcontrol.wait;" ::: "memory"); return; }
    int a = 0, z = U - 1;
    while (a < z) {
      const int m = (a + z + 1) / 2;
      if (sPre[m] <= lo) a = m;
      else z = m - 1;
    }
    u = a;
    unit_segment();
  } else {
    // Groups run late ones first, since on full layers they attend the most keys.
    const int grp = (blockIdx.y / gpr) * gpr + gpr - 1 - blockIdx.y % gpr;
    kh = blockIdx.z;
    const int active = group_range(p, grp, split, b, t0, seq, cs, ce);
    if (split >= active) { asm volatile("griddepcontrol.wait;" ::: "memory"); return; }
    whole = active == 1;
    ntiles = (ce - cs + NK - 1) / NK;
    pt = p.page_table + (size_t)b * p.pt_stride;
  }
  if (tid == 0) {
    for (int s = 0; s < QS; ++s) {
      mbar_init(&full[s], 64);
      mbar_init(&empty[s], 4 * NWG + 2);
      mbar_init(&kfull[s], 64);
    }
    for (int v = 0; v < QV; ++v) {
      mbar_init(&vfull[v], 64);
      mbar_init(&vempty[v], 4 * NWG);
    }
  }
  if (warp >= 4 * NWG && warp < 4 * NWG + 2) {
    // Page ids of the first tiles are fetched while the prep kernel may still be running.
    const int pw = warp - 4 * NWG;
    for (int k = 0; k < QR - 1; ++k) {
      const int pos = cs + k * NK + pw * 32 + lane;
      sPT[(pw * QR + k) * 32 + lane] = k < ntiles && pos < ce ? (PS1 ? pt[pos] : pt[pos >> sh]) : 0;
    }
  }
  __syncthreads();
  // The prep kernel writes the queries and the new cache rows, so nothing reads them before it has finished.
  asm volatile("griddepcontrol.wait;" ::: "memory");

  if (warp >= 4 * NWG) {
#if PF_NWG == 4
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
#else
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
#endif
    const int pw = warp - 4 * NWG;
    if (pw < 2) {
      // Two loader warps copy 32 tokens each per tile, with eight lanes per token for its key and value.
      int* wPT = sPT + pw * QR * 32;
      const int c = lane & 3, isv = (lane >> 2) & 1;
      const unsigned rowB = p.Hkv * 64;
      // The ring stages and phases continue across segments through the count kb of earlier tiles.
      for (int kb = 0;;) {
      const uint8_t* src = (isv ? p.vc : p.kc) + kh * 64 + c * 16;
      for (int k = 0; k < ntiles; ++k) {
        const int kg = kb + k, s = kg % QS, t0k = cs + k * NK + pw * 32;
        if (kg >= QS) mbar_wait(&empty[s], ((kg / QS) & 1) ^ 1);
        int myrow = 0;
        if (t0k + lane < ce) {
          const int pg = wPT[(k % QR) * 32 + lane];
          myrow = PS1 ? pg : (pg << sh) + ((t0k + lane) & pmask);
        }
        uint8_t* dk = (isv ? sVr : sK) + s * KTB;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
          const int tl = 4 * u + (lane >> 3), tok = pw * 32 + tl;
          const unsigned row = __shfl_sync(0xffffffffu, myrow, tl);
          const int sw = isv ? (tok & 3) : ((tok >> 1) & 3);
          cp_async16(dk + tok * 64 + ((c ^ sw) << 4), src + (size_t)row * rowB, t0k + tl < ce ? 16 : 0);
        }
        cp_async_arrive(&full[s]);
        const int kp = k + QR - 1, pos = cs + kp * NK + pw * 32 + lane;
        if (kp < ntiles && pos < ce) cp_async4(wPT + (kp % QR) * 32 + lane, PS1 ? pt + pos : pt + (pos >> sh));
        cp_commit();
        // This bounds the tiles in flight and makes the page ids of the next tile visible.
        cp_wait<QD>();
      }
      kb += ntiles;
      if (!next_segment()) break;
      // The page ids of a later segment's first tiles are read directly, since its page id ring starts empty.
      for (int k = 0; k < QR - 1; ++k) {
        const int pos = cs + k * NK + pw * 32 + lane;
        wPT[k * 32 + lane] = k < ntiles && pos < ce ? (PS1 ? pt[pos] : pt[pos >> sh]) : 0;
      }
      }
    } else {
      // Two converter warps turn the FP8 values of 32 tokens each into FP16, one token per lane.
      const int vt = (pw - 2) * 32 + lane;
      for (int kb = 0;;) {
      for (int kc = 0; kc < ntiles; ++kc) {
        const int kg = kb + kc;
        mbar_wait(&full[kg % QS], (kg / QS) & 1);
        // The consumers may start QK^T(kc) and PV(kc-1) now: these keys landed and the values of tile kc-1 are converted.
        mbar_arrive(&kfull[kg % QS]);
        if (kg >= QV) mbar_wait(&vempty[kg % QV], ((kg / QV) & 1) ^ 1);
        const uint8_t* srcv = sVr + (kg % QS) * KTB + vt * 64;
        uint4 w[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) w[c] = *reinterpret_cast<const uint4*>(srcv + ((c ^ (vt & 3)) << 4));
        __syncwarp();
        if (lane == 0) mbar_arrive(&empty[kg % QS]);
        uint8_t* dst = sV + (kg % QV) * V16B + vt * 16;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
          *reinterpret_cast<uint4*>(dst + (2 * c) * NK * 16) = make_uint4(e4m3x2_lo(w[c].x), e4m3x2_hi(w[c].x), e4m3x2_lo(w[c].y), e4m3x2_hi(w[c].y));
          *reinterpret_cast<uint4*>(dst + (2 * c + 1) * NK * 16) = make_uint4(e4m3x2_lo(w[c].z), e4m3x2_hi(w[c].z), e4m3x2_lo(w[c].w), e4m3x2_hi(w[c].w));
        }
        fence_async_smem();
        // Consumers wait on vfull only for a segment's last tile, since each kfull wait orders the previous tile's values.
        mbar_arrive(&vfull[kg % QV]);
      }
      kb += ntiles;
      if (!next_segment()) break;
      }
    }
  } else {
#if PF_NWG == 4
    asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
#else
    asm volatile("setmaxnreg.inc.sync.aligned.u32 152;\n" ::: "memory");
#endif
    const int wg = warp >> 2, wi = warp & 3, ct = tid & 127;
    const int g = lane >> 2, t = lane & 3;
    const int r0 = wi * 16 + g, r1 = r0 + 8;
    const float qks = p.qk_scale * *p.k_scale;
    uint8_t* qh = sQ + wg * 4096;
    // The ring stages and phases continue across segments through the count kb of earlier tiles.
    for (int kb = 0;;) {
    const int G = 8, vb = b * p.NB + t0 / 8 + wg;
    const int tw = t0 + wg * 8, nt = min(8, p.L - tw), seqw = seq + wg * 8;
    {
      // Queries are stored as the wgmma A operand: 64-byte rows with the 64-byte swizzle.
      if (nt > 0) {
        const uint4* qsrc = reinterpret_cast<const uint4*>(p.qbuf + (((size_t)vb * hgs + kh / 2) * 2 + kh % 2) * 4096);
        const uint4 q0 = qsrc[ct], q1 = qsrc[ct + 128];
        const int c0 = ct & 3, rr0 = ct >> 2, rr1 = rr0 + 32;
        *reinterpret_cast<uint4*>(qh + rr0 * 64 + ((c0 ^ ((rr0 >> 1) & 3)) << 4)) = q0;
        *reinterpret_cast<uint4*>(qh + rr1 * 64 + ((c0 ^ ((rr1 >> 1) & 3)) << 4)) = q1;
      } else {
        reinterpret_cast<uint4*>(qh)[ct] = make_uint4(0, 0, 0, 0);
        reinterpret_cast<uint4*>(qh)[ct + 128] = make_uint4(0, 0, 0, 0);
      }
      // The block of ones after the values makes PV also accumulate the row sums of P.
      if (wg == 0 && kb == 0)
        for (int c = ct; c < QV * NK; c += 128)
          *reinterpret_cast<uint4*>(sV + (c / NK) * V16B + 8 * NK * 16 + (c % NK) * 16) = make_uint4(0x3c003c00u, 0x3c003c00u, 0x3c003c00u, 0x3c003c00u);
      fence_async_smem();
      named_sync(1, 128 * NWG);
    }
    const uint64_t qdesc = smem_desc(qh, 16, 512, 2);
    const uint64_t kdesc0 = smem_desc(sK, 16, 512, 2);
    const uint64_t vdesc0 = smem_desc(sV, 128, NK * 16, 0);
    const int j0 = r0 / G, j1 = r1 / G;
    const int mask_lo = p.window > 0 ? max(0, seqw + max(nt, 1) - p.window) : 0;
    const int mask_hi = min(seqw, ce - 1);
    // O as 32 accumulators, then the row sums of P for rows r0 (o[32]) and r1 (o[34]).
    float o[36], sc[32];
    #pragma unroll
    for (int i = 0; i < 36; ++i) o[i] = 0.f;
    float base0 = -1e30f, base1 = -1e30f, al0 = 1.f, al1 = 1.f;

    auto qk = [&](int k) {
      const uint64_t kd = kdesc0 + ((kb + k) % QS) * (KTB >> 4);
      wgmma_qk_ss(sc, qdesc, kd, true);
      wgmma_qk_ss(sc, qdesc + 2, kd + 2, false);
    };
    auto mask = [&](int k) {
      const int p0 = cs + k * NK;
      if (p0 < mask_lo || p0 + NK - 1 > mask_hi) {
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
          const int pos = p0 + 8 * (i >> 2) + 2 * t + (i & 1);
          const int q = seqw + ((i & 2) ? j1 : j0);
          const bool ok = pos < ce && pos <= q && (p.window <= 0 || pos > q - p.window);
          if (!ok) sc[i] = NEG_INF;
        }
      }
    };
    // The consumer warpgroups take turns issuing their wgmma in a fixed rotation, so that their softmax phases interleave.
    auto turn = [&]() { named_sync(2 + wg, 256); };
    auto handoff = [&]() { named_arrive(2 + (wg + 1) % NWG, 256); };

#if PF_NWG == 4
    // Four warpgroups fit in 112 registers each only with a single P buffer.
    uint32_t pa[4][4];
    auto pv = [&](int k) {
      const uint64_t vd = vdesc0 + ((kb + k) % QV) * (V16B >> 4);
      #pragma unroll
      for (int kk = 0; kk < 4; ++kk) wgmma_pv72(o, pa[kk], vd + kk * (256 >> 4));
    };
    // Exponentiates in place against row bases that keep every probability at or below 2^14.
    auto exps = [&]() {
      float m0 = sc[0], m1 = sc[2];
      #pragma unroll
      for (int i = 0; i < 32; i += 4) {
        m0 = fmaxf(m0, fmaxf(sc[i], sc[i + 1]));
        m1 = fmaxf(m1, fmaxf(sc[i + 2], sc[i + 3]));
      }
      bool resc = false;
      if (__any_sync(0xffffffffu, fmaf(m0, qks, -base0) > 14.f || fmaf(m1, qks, -base1) > 14.f)) {
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1));
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));
        const float nb0 = fmaxf(base0, m0 * qks), nb1 = fmaxf(base1, m1 * qks);
        al0 = fast_exp2(base0 - nb0);
        al1 = fast_exp2(base1 - nb1);
        base0 = nb0;
        base1 = nb1;
        resc = true;
      }
      #pragma unroll
      for (int i = 0; i < 32; ++i) sc[i] = fast_exp2(fmaf(sc[i], qks, (i & 2) ? -base1 : -base0));
      return resc;
    };
    // Packs the probabilities to FP16 pairs in the wgmma A-fragment order.
    auto pack = [&]() {
      #pragma unroll
      for (int kk = 0; kk < 4; ++kk)
        #pragma unroll
        for (int r = 0; r < 4; ++r) pa[kk][r] = pack_f16x2(sc[8 * kk + 2 * r], sc[8 * kk + 2 * r + 1]);
    };
    // The packed check keeps FP32 scores available for exact overflow recovery.
    auto exps16 = [&]() {
      #pragma unroll
      for (int kk = 0; kk < 4; ++kk)
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
          const int i = 8 * kk + 2 * r;
          const float bs = (r & 1) ? base1 : base0;
          pa[kk][r] = pack_f16x2(fast_exp2(fmaf(sc[i], qks, -bs)), fast_exp2(fmaf(sc[i + 1], qks, -bs)));
        }
      const float2 mx = h2f(hmax2(hmax2(hmax2(hmax2(pa[0][0], pa[0][1]), hmax2(pa[0][2], pa[0][3])), hmax2(hmax2(pa[1][0], pa[1][1]), hmax2(pa[1][2], pa[1][3]))),
                                  hmax2(hmax2(hmax2(pa[2][0], pa[2][1]), hmax2(pa[2][2], pa[2][3])), hmax2(hmax2(pa[3][0], pa[3][1]), hmax2(pa[3][2], pa[3][3])))));
      return __any_sync(0xffffffffu, fmaxf(mx.x, mx.y) > 16384.f);
    };
    // The complete matrix wait protects probability storage before the packed overflow check.
    auto step = [&](int k) {
      mbar_wait(&kfull[(kb + k) % QS], ((kb + k) / QS) & 1);
      turn();
      wg_fence();
      qk(k);
      wg_commit();
      handoff();
      pv(k - 1);
      wg_commit();
      wg_wait<1>();
      fence_regs(sc);
      if (lane == 0) mbar_arrive(&empty[(kb + k) % QS]);
      mask(k);
      wg_wait<0>();
      fence_regs(o);
      if (lane == 0) mbar_arrive(&vempty[(kb + k - 1) % QV]);
      bool resc = exps16();
      if (resc) {
        resc = exps();
        pack();
      }
      if (resc) {
        #pragma unroll
        for (int i = 0; i < 36; i += 4) {
          o[i] *= al0; o[i + 1] *= al0; o[i + 2] *= al1; o[i + 3] *= al1;
        }
      }
    };

    if (wg == NWG - 1) named_arrive(2, 256);
    mbar_wait(&kfull[kb % QS], (kb / QS) & 1);
    turn();
    wg_fence();
    qk(0);
    wg_commit();
    handoff();
    wg_wait<0>();
    fence_regs(sc);
    if (lane == 0) mbar_arrive(&empty[kb % QS]);
    mask(0);
    exps();
    pack();
    for (int k = 1; k < ntiles; ++k) step(k);
    mbar_wait(&vfull[(kb + ntiles - 1) % QV], ((kb + ntiles - 1) / QV) & 1);
    turn();
    fence_regs(o);
    wg_fence();
    pv(ntiles - 1);
    wg_commit();
    handoff();
    wg_wait<0>();
    fence_regs(o);
    // A later segment's converter waits for this last value stage too.
    if (lane == 0) mbar_arrive(&vempty[(kb + ntiles - 1) % QV]);
    // The last warpgroup's final hand-off is consumed here so that no barrier arrival is left pending.
    if (wg == 0) named_sync(2, 256);
#else
    uint32_t pA[4][4], pB[4][4];
    auto pv = [&](uint32_t (&pc)[4][4], int k) {
      const uint64_t vd = vdesc0 + (k % QV) * (V16B >> 4);
      #pragma unroll
      for (int kk = 0; kk < 4; ++kk) wgmma_pv72(o, pc[kk], vd + kk * (256 >> 4));
    };
    // Turns scores into FP16 probabilities and reports whether row bases rose, so O must be rescaled by al0 and al1.
    auto softmax = [&](uint32_t (&pa)[4][4]) {
      // Probabilities are computed as FP16 pairs relative to a lazily raised base, which keeps them below 2^14.
      auto exps = [&]() {
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk)
          #pragma unroll
          for (int r = 0; r < 4; ++r) {
            const int i = 8 * kk + 2 * r;
            const float bs = (r & 1) ? base1 : base0;
            pa[kk][r] = pack_f16x2(fast_exp2(fmaf(sc[i], qks, -bs)), fast_exp2(fmaf(sc[i + 1], qks, -bs)));
          }
      };
      exps();
      const float2 mx = h2f(hmax2(hmax2(hmax2(hmax2(pa[0][0], pa[0][1]), hmax2(pa[0][2], pa[0][3])), hmax2(hmax2(pa[1][0], pa[1][1]), hmax2(pa[1][2], pa[1][3]))),
                                  hmax2(hmax2(hmax2(pa[2][0], pa[2][1]), hmax2(pa[2][2], pa[2][3])), hmax2(hmax2(pa[3][0], pa[3][1]), hmax2(pa[3][2], pa[3][3])))));
      bool resc = false;
      // A probability above 2^14 (or infinite) means the row base is raised exactly and the tile redone.
      if (__any_sync(0xffffffffu, fmaxf(mx.x, mx.y) > 16384.f)) {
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
        const float nb0 = fmaxf(base0, mx0 * qks), nb1 = fmaxf(base1, mx1 * qks);
        al0 = fast_exp2(base0 - nb0);
        al1 = fast_exp2(base1 - nb1);
        base0 = nb0;
        base1 = nb1;
        resc = true;
        exps();
      }
      return resc;
    };
    // PV(k-1) uses pc while softmax(k) writes pn; O is rescaled only after PV(k-1) has retired.
    auto step = [&](int k, uint32_t (&pc)[4][4], uint32_t (&pn)[4][4]) {
      mbar_wait(&kfull[k % QS], (k / QS) & 1);
      turn();
      fence_regs(o);
      wg_fence();
      qk(k);
      wg_commit();
      pv(pc, k - 1);
      wg_commit();
      handoff();
      wg_wait<1>();
      fence_regs(sc);
      if (lane == 0) mbar_arrive(&empty[k % QS]);
      mask(k);
      const bool resc = softmax(pn);
      wg_wait<0>();
      fence_regs(o);
      if (lane == 0) mbar_arrive(&vempty[(k - 1) % QV]);
      if (resc) {
        #pragma unroll
        for (int i = 0; i < 36; i += 4) {
          o[i] *= al0; o[i + 1] *= al0; o[i + 2] *= al1; o[i + 3] *= al1;
        }
      }
    };
    auto last = [&](uint32_t (&pc)[4][4], int k) {
      mbar_wait(&vfull[k % QV], (k / QV) & 1);
      turn();
      fence_regs(o);
      wg_fence();
      pv(pc, k);
      wg_commit();
      handoff();
      wg_wait<0>();
      fence_regs(o);
      if (lane == 0) mbar_arrive(&vempty[k % QV]);
    };

    if (wg == NWG - 1) named_arrive(2, 256);
    mbar_wait(&kfull[0], 0);
    turn();
    wg_fence();
    qk(0);
    wg_commit();
    handoff();
    wg_wait<0>();
    fence_regs(sc);
    if (lane == 0) mbar_arrive(&empty[0]);
    mask(0);
    softmax(pA);
    int k = 1;
    for (; k + 1 < ntiles; k += 2) {
      step(k, pA, pB);
      step(k + 1, pB, pA);
    }
    if (k < ntiles) {
      step(k, pA, pB);
      last(pB, k);
    } else {
      last(pA, k - 1);
    }
    // The last warpgroup's final hand-off is consumed here so that no barrier arrival is left pending.
    if (wg == 0) named_sync(2, 256);
#endif

    const float vsc = *p.v_scale;
    bool fin = whole;
    if (!whole) {
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int i = h ? r1 : r0, j = i / G;
        const float l = o[32 + 2 * h], bs = h ? base1 : base0;
        if (j < nt) {
          // Split partials go straight from the accumulators to global memory; padded rows are skipped.
          const size_t prow = BAL ? ((size_t)slot * NWG + wg) * 64 + i : (((size_t)vb * hgs + kh / 2) * p.nsplit + split) * 128 + (kh % 2) * 64 + i;
          float2* dst = reinterpret_cast<float2*>(p.part_o + prow * 64);
          #pragma unroll
          for (int m = 0; m < 8; ++m) dst[4 * m + t] = make_float2(o[4 * m + 2 * h], o[4 * m + 2 * h + 1]);
          if (t == 0) reinterpret_cast<float2*>(p.part_ml)[prow] = make_float2(l > 0.f ? bs : NEG_INF, l);
        }
      }
      if (BAL) {
        // The CTA that writes a split unit's last partial merges all of the unit's partials.
        const int T = sPre[U], N = gridDim.x, first = sPre[u], last = sPre[u + 1] - 1;
        auto start = [&](int c) { return (int)((long long)T * c / N); };
        // The CTA whose tile range holds tile x.
        auto cta = [&](int x) {
          int c = (int)((long long)x * N / T);
          while (c + 1 < N && start(c + 1) <= x) ++c;
          while (start(c) > x) --c;
          return c;
        };
        const int c1 = cta(first), c2 = cta(last);
        // With fewer tiles than CTAs some tile ranges are empty, and those CTAs write no partial of this unit.
        auto empty_cta = [&](int c) { return start(c) == start(c + 1); };
        int pieces = 0;
        for (int c = c1; c <= c2; ++c) pieces += !empty_cta(c);
        int* sLast = sPre + MAX_UNITS + 1;
        __threadfence();
        named_sync(1, 128 * NWG);
        if (tid == 0) {
          // The acq_rel atomic releases this CTA's partials and, for the last arriver, acquires the other CTAs' partials.
          int r;
          asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(r) : "l"(p.cnt + u) : "memory");
          *sLast = r == pieces - 1;
          if (r == pieces - 1) p.cnt[u] = 0;
        }
        named_sync(1, 128 * NWG);
        fin = *sLast;
        if (fin) {
          __threadfence();
          #pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int i = h ? r1 : r0;
            // The first piece is its CTA's last segment, and each later piece is its CTA's first segment.
            auto prow = [&](int c) { return ((size_t)(2 * c + (c == c1 && first != start(c1) ? 1 : 0)) * NWG + wg) * 64 + i; };
            float M = NEG_INF;
            for (int c = c1; c <= c2; ++c)
              if (!empty_cta(c)) M = fmaxf(M, __ldcg(p.part_ml + 2 * prow(c)));
            const float bm = M == NEG_INF ? 0.f : M;
            float l = 0.f;
            #pragma unroll
            for (int m = 0; m < 8; ++m) o[4 * m + 2 * h] = o[4 * m + 2 * h + 1] = 0.f;
            for (int c = c1; c <= c2; ++c) {
              if (empty_cta(c)) continue;
              const size_t r = prow(c);
              const float2 ml = __ldcg(reinterpret_cast<const float2*>(p.part_ml) + r);
              const float f = fast_exp2(ml.x - bm);
              l += f * ml.y;
              const float2* src = reinterpret_cast<const float2*>(p.part_o + r * 64);
              #pragma unroll
              for (int m = 0; m < 8; ++m) {
                const float2 v = __ldcg(src + 4 * m + t);
                o[4 * m + 2 * h] += f * v.x;
                o[4 * m + 2 * h + 1] += f * v.y;
              }
            }
            o[32 + 2 * h] = l;
          }
        }
      }
    }
    // Each quad of lanes holds one row's 64 dims, 16 each, so the norm and the gate need no staging.
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int i = h ? r1 : r0, j = i / G, qh = kh * G + i % G;
      const float l = o[32 + 2 * h];
      if (fin) {
        const float s = vsc / l;
        float ss = 0.f;
        #pragma unroll
        for (int m = 0; m < 8; ++m) ss += o[4 * m + 2 * h] * o[4 * m + 2 * h] + o[4 * m + 2 * h + 1] * o[4 * m + 2 * h + 1];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        const float inv = s * rsqrtf(ss * s * s / 64.f + 1e-5f);
        if (j < nt) {
          const size_t tok = (size_t)b * p.L + tw + j;
          const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(p.qkv + tok * p.qkv_stride + (p.Hq + 2 * p.Hkv) * 64 + qh * 64);
          __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(p.out + tok * p.Hq * 64 + qh * 64);
          #pragma unroll
          for (int m = 0; m < 8; ++m) {
            const float2 gt = __bfloat1622float2(gp[4 * m + t]);
            const float sx = __fdividef(1.f, 1.f + __expf(-gt.x)), sy = __fdividef(1.f, 1.f + __expf(-gt.y));
            op[4 * m + t] = __floats2bfloat162_rn(o[4 * m + 2 * h] * inv * sx, o[4 * m + 2 * h + 1] * inv * sy);
          }
        }
      }
    }
    kb += ntiles;
    if (!next_segment()) break;
    }
  }
}

template <bool PS1, bool BAL>
static Variant pf_variant() {
  return {reinterpret_cast<const void*>(pf_kernel<PS1, BAL>), PT, 1024 + 2 * QS * KTB + QV * V16B + NWG * 4096 + 2 * QR * 32 * 4 + (3 * QS + 2 * QV) * 8 + (BAL ? 4 * (MAX_UNITS + 2) : 0)};
}


// One warp per output row merges its block's split partials, then applies the norm and the gate.
__global__ void __launch_bounds__(256) combine_kernel(Params p) {
  const int lane = threadIdx.x & 31, w = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int hgs = p.Hkv / 2;
  if (w >= p.B * p.NB * hgs * 128) return;
  const int row = w & 127, bh = w >> 7, hg = bh % hgs, vb = bh / hgs, rkh = row >> 6, i = row & 63;
  const int gpr = (p.NB + NWG - 1) / NWG;
  int b, t0, seq, cs, ce;
  const int n = group_range(p, (vb / p.NB) * gpr + (vb % p.NB) / NWG, 0, b, t0, seq, cs, ce);
  t0 = (vb % p.NB) * 8;
  const int nt = min(8, p.L - t0);
  if (n == 1 || i >= p.G * nt) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    return;
  }
  const int qh = (hg * 2 + rkh) * p.G + i % p.G;
  const float2 gate = load_gate(p, b, t0 + i / p.G, qh, lane);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const size_t prow0 = (size_t)bh * p.nsplit * 128 + row;
  float M = NEG_INF;
  for (int s = 0; s < n; ++s) M = fmaxf(M, p.part_ml[2 * (prow0 + (size_t)s * 128)]);
  const float bm = M == NEG_INF ? 0.f : M;
  float lsum = 0.f, ox = 0.f, oy = 0.f;
  for (int s = 0; s < n; ++s) {
    const size_t r = prow0 + (size_t)s * 128;
    const float f = fast_exp2(p.part_ml[2 * r] - bm);
    const float2 v = reinterpret_cast<const float2*>(p.part_o + r * 64)[lane];
    lsum += f * p.part_ml[2 * r + 1];
    ox += f * v.x;
    oy += f * v.y;
  }
  const float sc = *p.v_scale / lsum;
  finalize_row(p, b, t0 + i / p.G, qh, ox * sc, oy * sc, lane, gate);
}


static void launch_pdl(const void* fn, dim3 grid, int threads, size_t smem, cudaStream_t stream, Params& p) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = dim3(threads);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  void* args[] = {&p};
  cudaLaunchKernelExC(&cfg, fn, args);
}

void run(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor seq_lens,
         torch::Tensor page_table, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale,
         torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor qbuf, torch::Tensor part_o, torch::Tensor part_ml,
         torch::Tensor cnt, torch::Tensor out, int64_t L, int64_t Hq, int64_t Hkv, int64_t page_size, int64_t window,
         double qk_scale, bool rope, int64_t nsplit, bool bal) {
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
  p.cnt = cnt.data_ptr<int>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.B = seq_lens.size(0);
  p.L = L;
  p.NB = (L + 7) / 8;
  p.Hq = Hq;
  p.Hkv = Hkv;
  p.G = Hq / Hkv;
  p.qkv_stride = qkv.size(-1);
  p.pt_stride = page_table.size(1);
  p.page_shift = __builtin_ctzll(page_size);
  p.window = window;
  p.nsplit = nsplit;
  p.qk_scale = qk_scale;
  const int hgs = Hkv / 2, blocks = p.B * p.NB * hgs, groups = p.B * ((p.NB + NWG - 1) / NWG);
  auto stream = at::cuda::getCurrentCUDAStream();
  TORCH_CHECK(Hq % 4 == 0 && (Hq + 2 * Hkv) % 4 == 0 && Hq + 2 * Hkv <= 4 * PREP_STEPS, "prep_kernel needs heads in steps of four");
  const int prep_warps = p.B * p.NB * 8;
  // Two-warp blocks spread short prefills over all SMs.
  prep_kernel<<<(prep_warps + 1) / 2, 64, 0, stream>>>(p);
#if PF_NWG == 4
  if (bal) {
    // In balanced mode, nsplit holds the CTA count.
    const Variant v = page_size == 1 ? pf_variant<true, true>() : pf_variant<false, true>();
    cudaFuncSetAttribute(v.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)v.smem);
    launch_pdl(v.fn, dim3(nsplit), v.threads, v.smem, stream, p);
    return;
  }
#endif
  const Variant v = page_size == 1 ? pf_variant<true, false>() : pf_variant<false, false>();
  cudaFuncSetAttribute(v.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)v.smem);
  launch_pdl(v.fn, dim3(nsplit, groups, Hkv), v.threads, v.smem, stream, p);
  if (nsplit > 1) launch_pdl(reinterpret_cast<const void*>(combine_kernel), dim3(blocks * 128 / 8), 256, 0, stream, p);
}
"""

_pa_CPP_SRC = """
void run(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor seq_lens,
         torch::Tensor page_table, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale,
         torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor qbuf, torch::Tensor part_o, torch::Tensor part_ml,
         torch::Tensor cnt, torch::Tensor out, int64_t L, int64_t Hq, int64_t Hkv, int64_t page_size, int64_t window,
         double qk_scale, bool rope, int64_t nsplit, bool bal);
"""

# The ptxas register usage level 2 measured up to 1.5% faster on full layers.
_pa_FLAGS = ["-O3", "-Xptxas=--register-usage-level=2", "-prec-div=false", "-prec-sqrt=false", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"]
_pa_ext = load_inline("muse_prefill_attn", cpp_sources=_pa_CPP_SRC, cuda_sources=_pa_CUDA_SRC, functions=["run"],
                   extra_cuda_cflags=_pa_FLAGS, verbose=False)
# Larger CTAs with four consumer warpgroups pay off only when they fill at least two waves.
_pa_ext4 = load_inline("muse_prefill_attn4", cpp_sources=_pa_CPP_SRC, cuda_sources=_pa_CUDA_SRC, functions=["run"],
                    extra_cuda_cflags=_pa_FLAGS + ["-DPF_NWG=4"], verbose=False)

LOG2E = 1.4426950408889634
SMS = 132
_INV_FREQ = {}
_BAL_COUNTERS = {}


def _inv_freq(theta, d, device):
    """RoPE frequencies computed exactly as the reference does, cached per theta because they depend only on the config."""
    key = (theta, d, device)
    if key not in _INV_FREQ:
        _INV_FREQ[key] = 1.0 / (theta ** (torch.arange(0, d, 2, device=device).float() / d))
    return _INV_FREQ[key]


def splits(batch, length, hkv, window, nwg=3):
    """Returns key splits that fill one CTA wave on sliding layers and about two waves on full layers."""
    ctas = batch * -(-length // (8 * nwg)) * hkv
    return max(1, (1 if window else 2) * SMS // ctas)


def _bal_counters(device):
    """Zeroed per-unit partial counters of the balanced mode, kept per device because each merge resets its counter."""
    if device not in _BAL_COUNTERS:
        _BAL_COUNTERS[device] = torch.zeros(512, dtype=torch.int32, device=device)
    return _BAL_COUNTERS[device]


def _pa_attention(qkv, data):
    """Gated attention output [T, Hq * 64] (BF16) from the QKV projection output; also writes the new FP8 cache rows."""
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    assert d == 64 and hkv % 2 == 0 and hq // hkv == 8
    assert cfg["page_size"] & (cfg["page_size"] - 1) == 0
    device = qkv.device
    rope = bool(cfg["rope_theta"])
    units = batch * -(-length // 32) * hkv
    # Full layers with too few four-warpgroup units for two waves split all units' tiles evenly over one CTA per SM.
    bal = not cfg["window"] and units < 2 * SMS
    nwg = 4 if units >= 2 * SMS or bal else 3
    nsplit = SMS if bal else splits(batch, length, hkv, cfg["window"], nwg)
    blocks = batch * ((length + 7) // 8) * (hkv // 2)
    out = torch.empty((batch * length, hq * d), dtype=torch.bfloat16, device=device)
    qbuf = torch.empty((blocks * 2 * 64 * 64,), dtype=torch.uint8, device=device)
    rows = 2 * SMS * 4 * 64 if bal else blocks * nsplit * 128
    part_o = torch.empty((rows * 64 if nsplit > 1 else 1,), dtype=torch.float32, device=device)
    part_ml = torch.empty((rows * 2 if nsplit > 1 else 1,), dtype=torch.float32, device=device)
    cnt = _bal_counters(device)
    inv_freq = _inv_freq(cfg["rope_theta"], d, device) if rope else part_ml
    (_pa_ext4 if nwg == 4 else _pa_ext).run(qkv, data["positions"], data["cache_loc"], data["seq_lens"], data["page_table"], data["k_cache"],
             data["v_cache"], data["k_scale"], data["v_scale"], inv_freq, qbuf, part_o, part_ml, cnt, out, length, hq, hkv,
             cfg["page_size"], cfg["window"], cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, rope, nsplit, bal)
    return out


BOUNDARY_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>

// Each of the block's 1024 threads holds 8 columns of a row.
constexpr int NT = 1024;

// Consecutive calls alternate the two halves of red, so a call never overwrites values that another warp still reads.
__device__ __forceinline__ float block_sum(float v, float* red) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = v;
  __syncthreads();
  v = red[threadIdx.x % 32];
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ void unpack_bf16(uint4 u, float* v) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 f = __bfloat1622float2(h[j]);
    v[2 * j] = f.x;
    v[2 * j + 1] = f.y;
  }
}

__device__ __forceinline__ float round_bf16(float v) { return __bfloat162float(__float2bfloat16(v)); }

// Each thread copies only the coefficients that it reads itself, so its own wait replaces a block barrier.
__device__ __forceinline__ void stage16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((unsigned)__cvta_generic_to_shared(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void stage_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void stage_wait() { asm volatile("cp.async.wait_all;" ::: "memory"); }

__device__ __forceinline__ void unpack_f32(float4 x, float4 y, float* v) {
  v[0] = x.x; v[1] = x.y; v[2] = x.z; v[3] = x.w; v[4] = y.x; v[5] = y.y; v[6] = y.z; v[7] = y.w;
}

__device__ __forceinline__ uint4 pre_norm(const float* v, float r, uint4 w) {
  float g[8];
  unpack_bf16(w, g);
  uint4 o;
  __nv_bfloat162* d = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
  for (int j = 0; j < 4; ++j) d[j] = __floats2bfloat162_rn(v[2 * j] * r * g[2 * j], v[2 * j + 1] * r * g[2 * j + 1]);
  return o;
}

// One persistent block per SM stages the gate coefficients once and loads each next row before its reductions.
__global__ void __launch_bounds__(NT, 1) attn_bnd_kernel(
    const uint4* __restrict__ a, const float4* __restrict__ s, const float4* __restrict__ alpha,
    const float4* __restrict__ beta, const uint4* __restrict__ pre_w, uint4* __restrict__ out, float* __restrict__ r1_out,
    int* __restrict__ meta, int meta_n, int rows, float post_eps, float pre_eps) {
  extern __shared__ float4 smem[];
  float4* sal = smem;
  float4* sbe = smem + 2048;
  uint4* sw = reinterpret_cast<uint4*>(smem + 4096);
  __shared__ float red[2][32];
  const int t = threadIdx.x;
  // Block 0 also clears the MoE route counters, which replaces a graph memset node and its launch gap.
  if (blockIdx.x == 0 && t < meta_n) meta[t] = 0;
  for (int i = t; i < 2048; i += NT) {
    sal[i] = alpha[i];
    sbe[i] = beta[i];
  }
  sw[t] = pre_w[t];
  __syncthreads();
  int row = blockIdx.x;
  uint4 an = a[(size_t)row * 1024 + t];
  float4 s0n = s[(size_t)row * 2048 + 2 * t], s1n = s[(size_t)row * 2048 + 2 * t + 1];
  for (; row < rows; row += gridDim.x) {
    float av[8], sv[8];
    unpack_bf16(an, av);
    unpack_f32(s0n, s1n, sv);
    const int next = row + gridDim.x;
    if (next < rows) {
      an = a[(size_t)next * 1024 + t];
      s0n = s[(size_t)next * 2048 + 2 * t];
      s1n = s[(size_t)next * 2048 + 2 * t + 1];
    }
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) ss = fmaf(av[j], av[j], ss);
    const float r1 = rsqrtf(block_sum(ss, red[0]) / 8192.f + post_eps);
    float al[8], be[8];
    unpack_f32(sal[2 * t], sal[2 * t + 1], al);
    unpack_f32(sbe[2 * t], sbe[2 * t + 1], be);
    float ss2 = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      // SGLang keeps the post-norm output as a BF16 tensor, so this code rounds it before the residual gate.
      sv[j] = fmaf(al[j], sv[j], be[j] * round_bf16(av[j] * r1));
      ss2 = fmaf(sv[j], sv[j], ss2);
    }
    const float r2 = rsqrtf(block_sum(ss2, red[1]) / 8192.f + pre_eps);
    out[(size_t)row * 1024 + t] = pre_norm(sv, r2, sw[t]);
    if (t == 0) r1_out[row] = r1;
  }
}

// The FFN boundary recomputes the post-attention stream from the input stream, the attention output and its norm scale.
__global__ void __launch_bounds__(NT, 1) ffn_bnd_kernel(
    const uint4* __restrict__ f, const uint4* __restrict__ a, const float* __restrict__ r1_in,
    const float4* __restrict__ s, const float4* __restrict__ c_s, const float4* __restrict__ c_a,
    const float4* __restrict__ c_f, const uint4* __restrict__ post_w, const uint4* __restrict__ pre_w,
    uint4* __restrict__ out, float4* __restrict__ new_stream, int rows, float post_eps, float pre_eps) {
  extern __shared__ float4 smem[];
  float4* scs = smem;
  float4* sca = smem + 2048;
  float4* scf = smem + 4096;
  uint4* spw = reinterpret_cast<uint4*>(smem + 6144);
  uint4* sw = spw + 1024;
  __shared__ float red[2][32];
  const int t = threadIdx.x;
  // The coefficient copies overlap the first row's DRAM loads.
#pragma unroll
  for (int i = 2 * t; i < 2 * t + 2; ++i) {
    stage16(&scs[i], &c_s[i]);
    stage16(&sca[i], &c_a[i]);
    stage16(&scf[i], &c_f[i]);
  }
  stage16(&spw[t], &post_w[t]);
  stage16(&sw[t], &pre_w[t]);
  stage_commit();
  int row = blockIdx.x;
  uint4 fn = f[(size_t)row * 1024 + t], an = a[(size_t)row * 1024 + t];
  float4 s0n = s[(size_t)row * 2048 + 2 * t], s1n = s[(size_t)row * 2048 + 2 * t + 1];
  float r1n = r1_in[row];
  for (; row < rows; row += gridDim.x) {
    stage_wait();
    float fv[8], av[8], g[8], sv[8];
    unpack_bf16(fn, fv);
    unpack_bf16(an, av);
    unpack_bf16(spw[t], g);
    unpack_f32(s0n, s1n, sv);
    const float r1 = r1n;
    const int next = row + gridDim.x;
    if (next < rows) {
      fn = f[(size_t)next * 1024 + t];
      an = a[(size_t)next * 1024 + t];
      s0n = s[(size_t)next * 2048 + 2 * t];
      s1n = s[(size_t)next * 2048 + 2 * t + 1];
      r1n = r1_in[next];
    }
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      // The input-scale post-norm multiplies by its weight in BF16 before it normalizes, as SGLang's module does.
      fv[j] = round_bf16(fv[j] * g[j]);
      ss = fmaf(fv[j], fv[j], ss);
    }
    const float r3 = rsqrtf(block_sum(ss, red[0]) / 8192.f + post_eps);
    float cs[8], ca[8], cf[8];
    unpack_f32(scs[2 * t], scs[2 * t + 1], cs);
    unpack_f32(sca[2 * t], sca[2 * t + 1], ca);
    unpack_f32(scf[2 * t], scf[2 * t + 1], cf);
    float ss2 = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      sv[j] = cs[j] * sv[j] + ca[j] * round_bf16(av[j] * r1) + cf[j] * round_bf16(fv[j] * r3);
      ss2 = fmaf(sv[j], sv[j], ss2);
    }
    new_stream[(size_t)row * 2048 + 2 * t] = make_float4(sv[0], sv[1], sv[2], sv[3]);
    new_stream[(size_t)row * 2048 + 2 * t + 1] = make_float4(sv[4], sv[5], sv[6], sv[7]);
    const float r4 = rsqrtf(block_sum(ss2, red[1]) / 8192.f + pre_eps);
    out[(size_t)row * 1024 + t] = pre_norm(sv, r4, sw[t]);
  }
}

template <typename T>
const T* cp(const torch::Tensor& x) { return reinterpret_cast<const T*>(x.data_ptr()); }

static int grid_for(int rows) {
  static int sms = 0;
  if (!sms) cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
  return rows < sms ? rows : sms;
}

void attn_bnd(torch::Tensor a, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta, torch::Tensor pre_w,
              torch::Tensor out, torch::Tensor r1, torch::Tensor meta, double post_eps, double pre_eps) {
  TORCH_CHECK(a.size(1) == 8192 && a.is_contiguous() && s.is_contiguous(), "attn_bnd expects contiguous 8192-wide rows");
  constexpr int smem = (4096 + 1024) * 16;
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(attn_bnd_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    configured = true;
  }
  const int rows = a.size(0);
  attn_bnd_kernel<<<grid_for(rows), NT, smem, at::cuda::getCurrentCUDAStream()>>>(
      cp<uint4>(a), cp<float4>(s), cp<float4>(alpha), cp<float4>(beta), cp<uint4>(pre_w),
      reinterpret_cast<uint4*>(out.data_ptr()), r1.data_ptr<float>(), meta.data_ptr<int>(), static_cast<int>(meta.numel()),
      rows, static_cast<float>(post_eps),
      static_cast<float>(pre_eps));
}

void ffn_bnd(torch::Tensor f, torch::Tensor a, torch::Tensor r1, torch::Tensor s, torch::Tensor c_s, torch::Tensor c_a,
             torch::Tensor c_f, torch::Tensor post_w, torch::Tensor pre_w, torch::Tensor out, torch::Tensor new_stream,
             double post_eps, double pre_eps) {
  TORCH_CHECK(f.size(1) == 8192 && f.is_contiguous() && a.is_contiguous() && s.is_contiguous(),
              "ffn_bnd expects contiguous 8192-wide rows");
  constexpr int smem = (6144 + 2048) * 16;
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(ffn_bnd_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    configured = true;
  }
  const int rows = f.size(0);
  ffn_bnd_kernel<<<grid_for(rows), NT, smem, at::cuda::getCurrentCUDAStream()>>>(
      cp<uint4>(f), cp<uint4>(a), r1.data_ptr<float>(), cp<float4>(s), cp<float4>(c_s), cp<float4>(c_a), cp<float4>(c_f),
      cp<uint4>(post_w), cp<uint4>(pre_w), reinterpret_cast<uint4*>(out.data_ptr()),
      reinterpret_cast<float4*>(new_stream.data_ptr()), rows, static_cast<float>(post_eps), static_cast<float>(pre_eps));
}
"""

BOUNDARY_CPP_SRC = """
void attn_bnd(torch::Tensor a, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta, torch::Tensor pre_w,
              torch::Tensor out, torch::Tensor r1, torch::Tensor meta, double post_eps, double pre_eps);
void ffn_bnd(torch::Tensor f, torch::Tensor a, torch::Tensor r1, torch::Tensor s, torch::Tensor c_s, torch::Tensor c_a,
             torch::Tensor c_f, torch::Tensor post_w, torch::Tensor pre_w, torch::Tensor out, torch::Tensor new_stream,
             double post_eps, double pre_eps);
"""

_boundary_ext = load_inline("muse_prefill_boundary", cpp_sources=BOUNDARY_CPP_SRC, cuda_sources=BOUNDARY_CUDA_SRC,
                            functions=["attn_bnd", "ffn_bnd"],
                            extra_cuda_cflags=["-O3", "-prec-div=false", "-prec-sqrt=false", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)


def _boundary_coefficients(state):
    """Returns the FP32 gates and BF16 norm weights of both boundaries, with the FFN gates folded into the attention gates."""
    attn, ffn = state["attn_boundary"], state["ffn_boundary"]
    a1, b1 = attn._residual_add._alpha.reshape(-1).float(), attn._residual_add._beta.reshape(-1).float()
    a2, b2 = ffn._residual_add._alpha.reshape(-1).float(), ffn._residual_add._beta.reshape(-1).float()
    return {"a1": a1.contiguous(), "b1": b1.contiguous(), "c_s": (a2 * a1).contiguous(), "c_a": (a2 * b1).contiguous(),
            "c_f": b2.contiguous(), "pre1": attn._pre_norm._get_effective_weight().to(torch.bfloat16).contiguous(),
            "post2": ffn._post_norm._get_effective_weight().to(torch.bfloat16).contiguous(),
            "pre2": ffn._pre_norm._get_effective_weight().to(torch.bfloat16).contiguous()}


def _attn_boundary(stream, attn_output, w, counters):
    """Returns the FFN input and the per-row norm scale that the FFN boundary reuses, and zeroes counters."""
    out = torch.empty_like(attn_output)
    r1 = torch.empty(attn_output.shape[0], dtype=torch.float32, device=attn_output.device)
    _boundary_ext.attn_bnd(attn_output, stream, w["a1"], w["b1"], w["pre1"], out, r1, counters, POST_NORM_EPS, RMS_EPS)
    return out, r1


def _ffn_boundary(stream, attn_output, r1, ffn_output, w):
    """Returns the next layer's attention input and the new residual stream."""
    out, new_stream = torch.empty_like(ffn_output), torch.empty_like(stream)
    _boundary_ext.ffn_bnd(ffn_output, attn_output, r1, stream, w["c_s"], w["c_a"], w["c_f"], w["post2"], w["pre2"], out,
                          new_stream, POST_NORM_EPS, RMS_EPS)
    return out, new_stream


LT_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <cstring>
#include <map>
#include <memory>
#include <tuple>

#define LT_CHECK(x) TORCH_CHECK((x) == CUBLAS_STATUS_SUCCESS, #x " failed")

// The layer creates this one handle during prepare, when it first builds an algorithm.
static cublasLtHandle_t lt_handle() {
  static cublasLtHandle_t h = [] {
    cublasLtHandle_t v;
    LT_CHECK(cublasLtCreate(&v));
    return v;
  }();
  return h;
}

// Row-major out[m, n] = x[m, k] @ w[n, k]^T is cuBLASLt's column-major D[n, m] = W^T[n, k] X[k, m].
struct LtProblem {
  cublasLtMatmulDesc_t op;
  cublasLtMatrixLayout_t a, b, c;
  LtProblem(int64_t m, int64_t n, int64_t k, bool f32) {
    LT_CHECK(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    LT_CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
    LT_CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
    LT_CHECK(cublasLtMatrixLayoutCreate(&a, CUDA_R_16BF, k, n, k));
    LT_CHECK(cublasLtMatrixLayoutCreate(&b, CUDA_R_16BF, k, m, k));
    LT_CHECK(cublasLtMatrixLayoutCreate(&c, f32 ? CUDA_R_32F : CUDA_R_16BF, n, m, n));
  }
};

static LtProblem& lt_problem(int64_t m, int64_t n, int64_t k, bool f32) {
  static std::map<std::tuple<int64_t, int64_t, int64_t, bool>, std::unique_ptr<LtProblem>> cache;
  auto& p = cache[{m, n, k, f32}];
  if (!p) p.reset(new LtProblem(m, n, k, f32));
  return *p;
}

// Returns the checked algorithm bytes and its workspace size, or no bytes when this cuBLASLt rejects the config.
std::tuple<torch::Tensor, int64_t> lt_build(int64_t m, int64_t n, int64_t k, std::vector<int64_t> cfg, bool f32) {
  LtProblem& p = lt_problem(m, n, k, f32);
  const cudaDataType_t ct = f32 ? CUDA_R_32F : CUDA_R_16BF;
  cublasLtMatmulAlgo_t algo;
  const auto none = std::make_tuple(torch::empty({0}, torch::kUInt8), int64_t(0));
  if (cublasLtMatmulAlgoInit(lt_handle(), CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, ct, ct,
                             static_cast<int>(cfg[0]), &algo) != CUBLAS_STATUS_SUCCESS)
    return none;
  const uint32_t tile = cfg[1], stages = cfg[2], splitk = cfg[3], red = cfg[4], swz = cfg[5], custom = cfg[6];
  const uint16_t cluster = cfg[8];
  cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile));
  cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stages, sizeof(stages));
  cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk));
  cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red));
  cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &swz, sizeof(swz));
  cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &custom, sizeof(custom));
  cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &cluster, sizeof(cluster));
  cublasLtMatmulHeuristicResult_t check;
  if (cublasLtMatmulAlgoCheck(lt_handle(), p.op, p.a, p.b, p.c, p.c, &algo, &check) != CUBLAS_STATUS_SUCCESS ||
      check.state != CUBLAS_STATUS_SUCCESS)
    return none;
  auto raw = torch::empty({static_cast<int64_t>(sizeof(algo))}, torch::kUInt8);
  std::memcpy(raw.data_ptr<uint8_t>(), &algo, sizeof(algo));
  return std::make_tuple(raw, static_cast<int64_t>(check.workspaceSize));
}

void lt_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor raw, torch::Tensor ws) {
  LtProblem& p = lt_problem(x.size(0), w.size(0), x.size(1), out.scalar_type() == torch::kFloat32);
  cublasLtMatmulAlgo_t algo;
  std::memcpy(&algo, raw.data_ptr<uint8_t>(), sizeof(algo));
  const float alpha = 1.f, beta = 0.f;
  LT_CHECK(cublasLtMatmul(lt_handle(), p.op, &alpha, w.data_ptr(), p.a, x.data_ptr(), p.b, &beta, out.data_ptr(), p.c,
                          out.data_ptr(), p.c, &algo, ws.data_ptr(), ws.numel(), at::cuda::getCurrentCUDAStream()));
}
"""

LT_CPP_SRC = """
std::tuple<torch::Tensor, int64_t> lt_build(int64_t m, int64_t n, int64_t k, std::vector<int64_t> cfg, bool f32);
void lt_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor raw, torch::Tensor ws);
"""

_lt_ext = load_inline("muse_prefill_cublaslt", cpp_sources=LT_CPP_SRC, cuda_sources=LT_CUDA_SRC,
                      functions=["lt_build", "lt_run"], extra_ldflags=["-lcublasLt"],
                      extra_cuda_cflags=["-O3", "-prec-div=false", "-prec-sqrt=false", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)

# A cuBLASLt search timed and picked each config for its exact (tokens, n, k, FP32 output) key.
LT_CONFIGS = {
    (16384, 8192, 1024, False): (66, 201, 35, 1, 0, 0, 2, 0, 5),
    (16384, 8192, 4096, False): (66, 184, 35, 1, 0, 0, 0, 0, 2),
    (16384, 4096, 8192, False): (66, 29, 35, 1, 0, 0, 1, 0, 3),
    (16384, 2304, 8192, False): (66, 425, 35, 1, 0, 0, 7, 0, 3),
    (3012, 8192, 1024, False): (66, 166, 35, 1, 0, 0, 0, 0, 3),
    (3012, 8192, 4096, False): (66, 408, 35, 1, 0, 0, 1, 0, 3),
    (3012, 2304, 8192, False): (66, 496, 35, 1, 0, 0, 5, 0, 2),
    (3012, 4608, 8192, True): (66, 420, 35, 1, 0, 0, 5, 0, 3),
    (753, 8192, 1024, False): (66, 31, 35, 1, 0, 0, 6, 0, 5),
    (753, 8192, 4096, False): (66, 32, 35, 1, 0, 0, 5, 0, 3),
    (753, 4608, 8192, True): (66, 218, 35, 1, 0, 0, 4, 0, 2),
}


def _lt_prepare(device):
    """Returns the checked algorithms by shape and an empty workspace."""
    algos = {}
    for shape, cfg in LT_CONFIGS.items():
        raw, _ = _lt_ext.lt_build(*shape[:3], list(cfg), shape[3])
        if raw.numel():
            algos[shape] = raw
    # These configs run without a workspace, which removes the memset node that cuBLASLt adds before each GEMM.
    return {"algos": algos, "ws": torch.empty(0, dtype=torch.uint8, device=device)}


def _gemm(x, w, lt=None, out_dtype=torch.bfloat16):
    f32 = out_dtype == torch.float32
    algo = lt["algos"].get((x.shape[0], w.shape[0], w.shape[1], f32)) if lt is not None else None
    if algo is None or not (x.is_contiguous() and w.is_contiguous()):
        return torch.mm(x, w.t(), out_dtype=torch.float32) if f32 else _bf16_gemm_dispatch_impl(x, w, None)
    out = torch.empty((x.shape[0], w.shape[0]), dtype=out_dtype, device=x.device)
    _lt_ext.lt_run(x, w, out, algo, lt["ws"])
    return out


def prepare(weights):
    device = weights["qkv_gate"].device
    router = weights["router"]
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    pre_ffn = _norm(MuseSpark1xRMSNorm, weights["pre_ffn_norm"], HIDDEN, RMS_EPS)
    next_pre_attn = _norm(MuseSpark1xRMSNorm, weights["next_pre_attn_norm"], HIDDEN, RMS_EPS)
    post_attn = _norm(MuseSpark1xRMSNorm, None, HIDDEN, POST_NORM_EPS, is_post_norm=True,
                      post_norm_gain_center_type="one", residual_id=1)
    post_ffn = _norm(MuseSpark1xRMSNormWithInputScale, weights["post_ffn_norm"], HIDDEN, POST_NORM_EPS,
                     is_post_norm=True, post_norm_gain_center_type="one", residual_id=2)
    post_expert = _norm(MuseSpark1xRMSNormWithInputScale, weights["post_expert_norm"], D_EXPERT, POST_NORM_EPS,
                        is_post_norm=True, post_norm_gain_center_type="one", residual_id=2)
    state = {
        "dense": {name: weights[name].contiguous() for name in ("qkv_gate", "o", "pooler", "unpooler")},
        "router": router.contiguous(),
        "router_hilo_t": torch.cat((hi, lo)).t().contiguous(),
        "pooler_router": torch.cat((weights["pooler"], hi, lo)).contiguous(),
        "routing": FusedMuseSparkRouting(expert_bias=weights["router_bias"].float().contiguous(), route_scale=1.0,
                                         router_output_multiplier=0.1767766952966369,
                                         router_score_division_eps=1e-15),
        "attn_boundary": FusedPostNormResidualPreNorm(post_attn, _residual(weights["attn_residual_gate"]), pre_ffn),
        "ffn_boundary": FusedPostNormResidualPreNorm(post_ffn, _residual(weights["ffn_residual_gate"]), next_pre_attn),
        "pre_expert_w": _norm(MuseSpark1xRMSNorm, weights["pre_expert_norm"], D_EXPERT, RMS_EPS)._get_effective_weight().detach().to(torch.bfloat16),
        # MuseSpark1xFp4Experts binds the post-expert norm's effective (1 + w) weight.
        "moe": _mb_prepare(weights),
        "pre_expert_raw_w": weights["pre_expert_norm"].contiguous(),
        "side_stream": torch.cuda.Stream(device),
        "lt": _lt_prepare(device),
        "_modules": (pre_ffn, next_pre_attn, post_attn, post_ffn, post_expert),
    }
    state["bnd_w"] = _boundary_coefficients(state)
    torch.cuda.synchronize()
    return state


def kernel_fn(data, state):
    cfg = data["config"]
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    dense = state["dense"]
    # Attention: MuseSpark1xAttention.forward.
    qkv = _gemm(data["attn_input"], dense["qkv_gate"], state["lt"])
    o = _pa_attention(qkv, data)
    attn_output = _gemm(o, dense["o"], state["lt"])  # all-reduce: identity

    # Post-attention boundary, router and MoE block: MuseSpark1xMoE._forward_experts.
    split_router = tokens > ROUTER_FP32_MAX_TOKENS
    meta = _mb_meta(attn_output.shape[0], attn_output.device)
    ffn_input, attn_rstd = _attn_boundary(data["stream"], attn_output, state["bnd_w"], meta[:2 + LOCAL_EXPERTS])
    if split_router and tokens <= FUSED_ROUTER_MAX_TOKENS:
        # One FP32-output GEMM computes the pooler and both router halves, which beats the two-stream overlap here.
        both = _gemm(ffn_input, state["pooler_router"], state["lt"], torch.float32)
        topk_weights, topk_ids = _route(state, both[:, D_EXPERT:D_EXPERT + N_EXPERTS], both[:, D_EXPERT + N_EXPERTS:],
                                        data["local_start"], meta)
        # The expert gather rounds the FP32 pooler columns to BF16 and applies the pre-expert norm.
        expert_x, pre_norm_w = both[:, :D_EXPERT], state["pre_expert_w"]
    else:
        # The router and routing run on a side stream, overlapping the pooler on the main one.
        main_stream, side_stream = torch.cuda.current_stream(), state["side_stream"]
        side_stream.wait_stream(main_stream)
        expert_input = _gemm(ffn_input, dense["pooler"], state["lt"])
        with torch.cuda.stream(side_stream):
            if split_router:
                # One GEMM reads the FFN input once for both router halves.
                logits = torch.mm(ffn_input, state["router_hilo_t"], out_dtype=torch.float32)
                lhi, llo = logits[:, :N_EXPERTS], logits[:, N_EXPERTS:]
            else:
                lhi, llo = F.linear(ffn_input.float(), state["router"]), None
            topk_weights, topk_ids = _route(state, lhi, llo, data["local_start"], meta)
        main_stream.wait_stream(side_stream)
        if not torch.cuda.is_current_stream_capturing():
            for tensor in (topk_weights, topk_ids):
                tensor.record_stream(main_stream)
        # The expert module's gather applies the pre-expert norm to the raw pooler output.
        expert_x, pre_norm_w = expert_input, state["pre_expert_raw_w"]
    # all-reduce: identity
    # The MoE kernels map ids to this GPU's experts from local_start, as SGLang's expert_map does.
    expert_output = _mb_call(state["moe"], expert_x, topk_weights, topk_ids, data["local_start"], meta, pre_norm_w)
    if tokens <= SLICED_UNPOOL_MAX_TOKENS:
        unpooled = _gemm(expert_output, dense["unpooler"][:UNPOOL_SLICE], state["lt"])
        ffn_output = F.pad(unpooled, (0, HIDDEN - UNPOOL_SLICE))  # all-gather: identity
    else:
        ffn_output = _gemm(expert_output, dense["unpooler"], state["lt"])

    # Post-FFN boundary, with the next layer's pre-attention norm.
    next_attn_input, stream = _ffn_boundary(data["stream"], attn_output, attn_rstd, ffn_output,
                                            state["bnd_w"])
    return next_attn_input, stream, topk_ids
