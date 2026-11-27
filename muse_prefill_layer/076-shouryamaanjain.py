# okc: problem=muse_prefill_layer
"""One Muse Spark Open decoder layer at prefill sizes on an H200, as SGLang computes it, with the routed
experts on a Hopper grouped GEMM and the elementwise work fused.

  qkv_gate projection        cuBLAS (BF16)
  attention front            one kernel: per-head RMSNorm of q and k, interleaved RoPE on sliding layers,
                             q to FP8 E4M3, k and v to FP8 at their cache rows
  attention                  FlashAttention-3 (FP8, paged), as SGLang calls it
  output norm and gate       one kernel: per-head RMSNorm times sigmoid(gate)
  o projection               cuBLAS
  attention boundary         one kernel: post-norm, residual gate, pre-FFN norm
  pooler and router          one cuBLAS GEMM with FP32 output: the pooler's rows, then the router's FP32 rows
                             as a BF16 hi + lo pair (summed in FP32 by the routing kernel)
  routing                    sigmoid, biased top 8, renormalized weights, each local pick's rank in its expert
  pre-expert norm            RMSNorm of the pooler's output, written to each of the token's local experts'
                             rows (expert-sorted, each expert's rows padded to 64)
  experts                    two persistent grouped GEMMs on wgmma (below), then the post-expert norm and
                             weighted sum per token
  unpooler                   cuBLAS
  FFN boundary               one kernel: post-FFN norm, residual gate, the next layer's pre-attention norm

The grouped GEMM: a CTA tile is 128 rows of one expert's weights times up to 256 of its tokens, over all of
K. A producer warp streams each k-step's packed NVFP4 weights (one bulk copy) and the tokens' rows (TMA,
128-byte swizzle) into a ring of shared-memory stages; two consumer warpgroups each unpack 64 rows' A
fragments into registers (E2M1 codes and E4M3 scales to exact BF16 with a few integer ops and one BF16
multiply) and issue wgmma with the tokens as B. Up rows are gate/up pairs, so the epilogue writes
silu(gate) * up (both rounded to BF16 first, as SGLang does) straight to BF16; the down GEMM writes y in
BF16. Weights stay NVFP4: prepare() only permutes their bits and bytes (lossless)."""

import hashlib
import math
from typing import TypedDict

import torch
from torch.utils.cpp_extension import load_inline

try:
    from sgl_kernel.flash_attn import flash_attn_with_kvcache
except ImportError:  # local testing without SGLang
    flash_attn_with_kvcache = None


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


HIDDEN = 8192
D_EXPERT = 4096
LOCAL_EXPERTS = 32
TOP_K = 8
UNPOOL_SLICE = 1024
SLICED_MAX_TOKENS = 8
FP8 = torch.float8_e4m3fn
ROPE_THETA = 500_000.0
RESIDUAL_TEMPERATURE = 0.3
RESIDUAL_GATE_EPS = 1e-3

CUDA_SRC = r'''// Routed experts for prefill on Hopper: routing, expert-sorted inputs, two persistent grouped GEMMs on
// wgmma with the NVFP4 weights dequantized into the A operand's registers, and the combine.
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

constexpr int KD = 4096;          // K of both GEMMs (hidden and intermediate width)
constexpr int KSTAGES = KD / 64;  // k-steps of 64
constexpr int CHUNK = 4608;       // a slab's packed weights per k-step: 4096 code bytes, 512 scale bytes
constexpr int NLOCAL = 32;
constexpr int TOPK = 8;
constexpr int PAD = 32;           // each expert's rows start at a multiple of this (and token tiles come in
                                  // multiples of it: TMA boxes of PAD rows, wgmma N = PAD * classes)
constexpr int BOX = PAD * 128;    // bytes of one TMA box: PAD rows x 64 BF16

// Programmatic dependent launch: with the launch attribute a kernel may start while the one before it in the
// stream finishes; pdl_wait() returns once that kernel has completed and its writes are visible, and
// pdl_launch() lets the next kernel start launching. Without the attribute both are no-ops.
__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_launch() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// ------------------------------------------------------------------------------------------------
// Routing: one warp per token. Scores are sigmoid(0.1767767 * logit); the biased scores choose the
// top 8 and the chosen unbiased scores are renormalized. Each local pick takes a rank in its expert.
// ------------------------------------------------------------------------------------------------
__global__ void route_kernel(const float* __restrict__ logits, int ld, int hi_off, int lo_off,
                             const float* __restrict__ bias, int T, const int* __restrict__ local_start_p,
                             int* __restrict__ ids, float* __restrict__ wts, int* __restrict__ rank,
                             int* __restrict__ counts) {
  pdl_launch();
  pdl_wait();  // the logits come from the GEMM before (with set_pdl_dense)
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
  if (warp >= T) return;
  const int local_start = *local_start_p;
  const float* row = logits + (size_t)warp * ld;
  float s[8], b[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float l = row[hi_off + lane + 32 * i];
    if (lo_off >= 0) l += row[lo_off + lane + 32 * i];
    s[i] = 1.0f / (1.0f + expf(-l * 0.1767766952966369f));
    b[i] = s[i] + bias[lane + 32 * i];
  }
  unsigned taken = 0;
  float pick_s = 0.f;
  int pick_id = -1;
  float total = 0.f;
#pragma unroll 1
  for (int k = 0; k < TOPK; ++k) {
    float best = -INFINITY;
    int bi = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      if (!(taken >> i & 1) && b[i] > best) { best = b[i]; bi = i; }
    int col = lane + 32 * bi;
    float v = best;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, v, o);
      const int oc = __shfl_xor_sync(0xffffffffu, col, o);
      if (ov > v || (ov == v && oc < col)) { v = ov; col = oc; }
    }
    float sc = 0.f;
    if ((col & 31) == lane) {
      taken |= 1u << (col >> 5);
#pragma unroll
      for (int i = 0; i < 8; ++i) if (i == (col >> 5)) sc = s[i];
    }
    sc = __shfl_sync(0xffffffffu, sc, col & 31);
    total += sc;
    if (lane == k) { pick_s = sc; pick_id = col; }
  }
  if (lane < TOPK) {
    ids[warp * TOPK + lane] = pick_id;
    wts[warp * TOPK + lane] = pick_s / (total + 1e-15f);
    const int e = (pick_id - local_start) & 255;
    rank[warp * TOPK + lane] = e < NLOCAL ? atomicAdd(&counts[e], 1) : -1;
  }
}

// Each expert's first row: the counts padded to multiples of PAD, summed.
__device__ __forceinline__ void expert_offsets(const int* __restrict__ counts, int* off) {
  if (threadIdx.x == 0) {
    int acc = 0;
    for (int e = 0; e < NLOCAL; ++e) {
      off[e] = acc;
      acc += (counts[e] + PAD - 1) / PAD * PAD;
    }
    off[NLOCAL] = acc;
  }
  __syncthreads();
}

// ------------------------------------------------------------------------------------------------
// Pre-expert RMSNorm and scatter: x = bf16(rms(p) * (1 + w)) to each of the token's local rows.
// One block of 256 threads per token, 16 columns each.
// ------------------------------------------------------------------------------------------------
// p: BF16 rows of KD (ld == 0) or FP32 rows of ld floats (columns 0..KD-1).
__global__ void __launch_bounds__(256) scatter_kernel(const void* __restrict__ p, int ld, const __nv_bfloat16* __restrict__ w,
                                                      const int* ids, const int* rank, const int* counts,
                                                      const int* __restrict__ local_start_p, float eps,
                                                      __nv_bfloat16* __restrict__ xs, int* __restrict__ pos) {
  __shared__ int off[NLOCAL + 1];
  __shared__ float part[8];
  pdl_wait();  // routing's ids, ranks and counts
  pdl_launch();
  expert_offsets(counts, off);
  const int t = blockIdx.x, tid = threadIdx.x;
  float v[16], ss = 0.f;
  if (ld == 0) {
    const uint4* row = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(p) + (size_t)t * KD);
    uint4 raw[2] = {row[tid], row[tid + 256]};
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw[h]);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 f = __bfloat1622float2(b2[k]);
        v[8 * h + 2 * k] = f.x;
        v[8 * h + 2 * k + 1] = f.y;
      }
    }
  } else {
    const float4* row = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(p) + (size_t)t * ld);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const float4 a = row[2 * (tid + 256 * h)], b = row[2 * (tid + 256 * h) + 1];
      v[8 * h + 0] = a.x; v[8 * h + 1] = a.y; v[8 * h + 2] = a.z; v[8 * h + 3] = a.w;
      v[8 * h + 4] = b.x; v[8 * h + 5] = b.y; v[8 * h + 6] = b.z; v[8 * h + 7] = b.w;
    }
  }
#pragma unroll
  for (int k = 0; k < 16; ++k) ss += v[k] * v[k];
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if (tid % 32 == 0) part[tid / 32] = ss;
  __syncthreads();
  float total = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) total += part[i];
  const float r = rsqrtf(total / KD + eps);
  const uint4* wrow = reinterpret_cast<const uint4*>(w);
  uint4 wraw[2] = {wrow[tid], wrow[tid + 256]};
  uint4 out[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wraw[h]);
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out[h]);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 wf = __bfloat1622float2(w2[k]);
      o2[k] = __floats2bfloat162_rn(v[8 * h + 2 * k] * r * (1.0f + wf.x), v[8 * h + 2 * k + 1] * r * (1.0f + wf.y));
    }
  }
  const int local_start = *local_start_p;
#pragma unroll 1
  for (int k = 0; k < TOPK; ++k) {
    const int rk = rank[t * TOPK + k];
    int dst = -1;
    if (rk >= 0) {
      const int e = (ids[t * TOPK + k] - local_start) & 255;
      dst = off[e] + rk;
      uint4* drow = reinterpret_cast<uint4*>(xs + (size_t)dst * KD);
      drow[tid] = out[0];
      drow[tid + 256] = out[1];
    }
    if (tid == 0) pos[t * TOPK + k] = dst;
  }
}

// ------------------------------------------------------------------------------------------------
// Combine: out[t] = sum over the token's local picks of weight * rmsnorm(y * (1 + w)), eps 1e-8. One block of
// 256 threads per token, 16 columns each: a first pass sums each pick's squares, a second re-reads the rows
// (cache hits) and accumulates, so only one row's values are live at a time.
// ------------------------------------------------------------------------------------------------
__device__ __forceinline__ void load_row16(const __nv_bfloat16* row, int tid, float* v) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint4 raw = reinterpret_cast<const uint4*>(row)[tid + 256 * h];
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float2 f = __bfloat1622float2(b2[q]);
      v[8 * h + 2 * q] = f.x;
      v[8 * h + 2 * q + 1] = f.y;
    }
  }
}

__global__ void __launch_bounds__(256) combine_kernel(const __nv_bfloat16* y, const int* pos, const float* wts,
                                                      const __nv_bfloat16* __restrict__ w, float eps,
                                                      __nv_bfloat16* __restrict__ out) {
  __shared__ float part[TOPK][8];
  pdl_wait();  // the down GEMM's y
  const int t = blockIdx.x, tid = threadIdx.x;
  float nw[16];
  load_row16(w, tid, nw);
#pragma unroll
  for (int q = 0; q < 16; ++q) nw[q] += 1.0f;
  int ps[TOPK];
#pragma unroll
  for (int k = 0; k < TOPK; ++k) ps[k] = pos[t * TOPK + k];
#pragma unroll
  for (int k = 0; k < TOPK; ++k) {
    float ss = 0.f;
    if (ps[k] >= 0) {
      float v[16];
      load_row16(y + (size_t)ps[k] * KD, tid, v);
#pragma unroll
      for (int q = 0; q < 16; ++q) {
        const float u = v[q] * nw[q];
        ss += u * u;
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (tid % 32 == 0) part[k][tid / 32] = ss;
  }
  __syncthreads();
  float acc[16];
#pragma unroll
  for (int q = 0; q < 16; ++q) acc[q] = 0.f;
#pragma unroll
  for (int k = 0; k < TOPK; ++k) {
    if (ps[k] < 0) continue;
    float total = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) total += part[k][i];
    const float sc = wts[t * TOPK + k] * rsqrtf(total / KD + eps);
    float v[16];
    load_row16(y + (size_t)ps[k] * KD, tid, v);
#pragma unroll
    for (int q = 0; q < 16; ++q) acc[q] += sc * (v[q] * nw[q]);
  }
  uint4* orow = reinterpret_cast<uint4*>(out + (size_t)t * KD);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    uint4 o;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
    for (int q = 0; q < 4; ++q) o2[q] = __floats2bfloat162_rn(acc[8 * h + 2 * q], acc[8 * h + 2 * q + 1]);
    orow[tid + 256 * h] = o;
  }
}

// ------------------------------------------------------------------------------------------------
// Unpacking (see pack90.py). A word's four BF16x2 operands, codes * 2^-126, times the block scales
// * 2^119: exactly code * scale * 2^-7. 2^7 * the global scale is applied to the accumulators.
// ------------------------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t bf2u(__nv_bfloat162 v) { return *reinterpret_cast<uint32_t*>(&v); }
__device__ __forceinline__ __nv_bfloat162 u2bf(uint32_t v) { return *reinterpret_cast<__nv_bfloat162*>(&v); }

// Two E4M3 scales (low byte row g, high byte row g+8) -> BF16x2 of scale * 2^119. E4M3 -> F16 is exact
// (subnormals included); an F16 v (exponent field 6..23 here) times 2^119 is BF16 with exponent field
// e + 231 and the top 7 of its mantissa bits, which hold all 3 of E4M3's.
__device__ __forceinline__ uint32_t scales_bf16(uint16_t s2) {
  const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(s2, __NV_E4M3);
  const uint32_t x = (uint32_t)h.x | ((uint32_t)h.y << 16);
  // NVFP4 block scales are non-negative and an E4M3 value's FP16 form has its low 7 mantissa bits clear, so the
  // shift moves nothing across the halves and no sign into bit 12: no mask needed.
  return (x >> 3) + 0x73807380u;
}

__device__ __forceinline__ void unpack_word(uint32_t q, uint32_t sc, uint32_t (&a)[4]) {
  constexpr uint32_t BF = 0x81C081C0u;
  const __nv_bfloat162 s = u2bf(sc);
  const __nv_bfloat162 s_lo = __low2bfloat162(s), s_hi = __high2bfloat162(s);
  a[0] = bf2u(__hmul2(u2bf(q & BF), s_lo));
  a[1] = bf2u(__hmul2(u2bf((q << 6) & BF), s_hi));
  a[2] = bf2u(__hmul2(u2bf(((q << 2) & 0x80008000u) | ((q >> 4) & 0x01C001C0u)), s_lo));
  a[3] = bf2u(__hmul2(u2bf(((q << 1) & 0x80008000u) | ((q << 3) & 0x01C001C0u)), s_hi));
}

// A stage's 4 slices for one lane: codes (4 words) and scales (8 bytes: slice j's pair at bytes 2j, 2j+1).
__device__ __forceinline__ void unpack_stage(uint4 cw, uint2 sc, uint32_t (&a)[4][4]) {
  unpack_word(cw.x, scales_bf16((uint16_t)(sc.x & 0xFFFF)), a[0]);
  unpack_word(cw.y, scales_bf16((uint16_t)(sc.x >> 16)), a[1]);
  unpack_word(cw.z, scales_bf16((uint16_t)(sc.y & 0xFFFF)), a[2]);
  unpack_word(cw.w, scales_bf16((uint16_t)(sc.y >> 16)), a[3]);
}

// Probe: every lane of every warp dequantizes its words of one slab and writes the BF16 values to their
// natural places in out [rows of the slab in packed order, 4096]. Runs on any sm_80+.
__global__ void dequant_probe_kernel(const uint8_t* __restrict__ packed, int slab, __nv_bfloat16* __restrict__ out) {
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
  for (int ks = 0; ks < KSTAGES; ++ks) {
    const uint8_t* chunk = packed + ((size_t)slab * KSTAGES + ks) * CHUNK;
    const uint4 cw = reinterpret_cast<const uint4*>(chunk)[warp * 32 + lane];
    const uint2 sc = reinterpret_cast<const uint2*>(chunk + 4096)[warp * 8 + g];
    uint32_t a[4][4];
    unpack_stage(cw, sc, a);
    for (int j = 0; j < 4; ++j)
      for (int n = 0; n < 4; ++n) {
        const int row = warp * 16 + g + 8 * (n % 2);
        const int k = ks * 64 + 16 * j + 2 * t + 8 * (n / 2);
        *reinterpret_cast<uint32_t*>(out + (size_t)row * KD + k) = a[j][n];
      }
  }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define MOE_SM90 1
#endif

// ------------------------------------------------------------------------------------------------
// Hopper primitives.
// ------------------------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

#ifdef MOE_SM90
__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ bool mbar_try_wait(uint64_t* bar, uint32_t parity) {
  uint32_t ok;
  asm volatile(
      "{\n.reg .pred p;\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
      "selp.u32 %0, 1, 0, p;\n}"
      : "=r"(ok)
      : "r"(smem_u32(bar)), "r"(parity)
      : "memory");
  return ok != 0;
}
#ifdef MOE_DEBUG
// Debug builds: each warp notes where it is (code * 2^20 + pipeline counter) in shared memory; a wait that
// times out prints every warp's note, then traps, instead of hanging the run.
__device__ __forceinline__ volatile int* dbg_slots() {
  __shared__ int slots[16];
  return slots;
}
__device__ __forceinline__ void dbg_note(int code, uint32_t it) {
  if (threadIdx.x % 32 == 0) dbg_slots()[threadIdx.x / 32] = (code << 20) | (int)(it & 0xFFFFF);
}
#else
__device__ __forceinline__ void dbg_note(int, uint32_t) {}
#endif
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
#ifdef MOE_DEBUG
  for (long long i = 0; !mbar_try_wait(bar, parity); ++i) {
    if (i == (1ll << 26)) {
      if (threadIdx.x % 32 == 0) {
        volatile int* d = dbg_slots();
        printf("MOE DEADLOCK block %d warp %d bar %u parity %u | warps: %x %x %x %x %x %x %x %x %x %x %x %x\n",
               blockIdx.x, threadIdx.x / 32, smem_u32(bar), parity, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11]);
      }
      __trap();
    }
  }
#else
  asm volatile(
      "{\n.reg .pred p;\nWAIT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra WAIT_%=;\n}" ::"r"(smem_u32(bar)),
      "r"(parity)
      : "memory");
#endif
}
__device__ __forceinline__ void bulk_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
                   smem_u32(dst)),
               "l"(src), "r"(bytes), "r"(smem_u32(bar))
               : "memory");
}
__device__ __forceinline__ void tma_load_2d(void* dst, const CUtensorMap* map, uint64_t* bar, int c0, int c1) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];" ::"r"(
          smem_u32(dst)),
      "l"(map), "r"(smem_u32(bar)), "r"(c0), "r"(c1)
      : "memory");
}
__device__ __forceinline__ void tma_store_2d(const CUtensorMap* map, const void* src, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];" ::"l"(map),
               "r"(smem_u32(src)), "r"(c0), "r"(c1)
               : "memory");
}
__device__ __forceinline__ void tma_load_2d_mc(void* dst, const CUtensorMap* map, uint64_t* bar, int c0, int c1,
                                               uint16_t mask) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster"
      " [%0], [%1, {%3, %4}], [%2], %5;" ::"r"(smem_u32(dst)),
      "l"(map), "r"(smem_u32(bar)), "r"(c0), "r"(c1), "h"(mask)
      : "memory");
}
__device__ __forceinline__ uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
// Arrive on a stage's empty barrier in this CTA and, in a 2-CTA cluster, in the peer too (its producer multicasts
// into this CTA's stage as well, so it must know this CTA is done with it).
template <int CL>
__device__ __forceinline__ void release_stage(uint64_t* bar) {
  mbar_arrive(bar);
  if constexpr (CL == 2) {
    uint32_t remote;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(smem_u32(bar)), "r"(cluster_rank() ^ 1));
    asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" ::"r"(remote) : "memory");
  }
}
// The peer CTA's shared-memory address (2-CTA clusters) of a variable at the same offset in this CTA.
__device__ __forceinline__ uint32_t peer_addr(const void* p) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(smem_u32(p)), "r"(cluster_rank() ^ 1));
  return r;
}
__device__ __forceinline__ void st_cluster(uint32_t addr, int v) {
  asm volatile("st.shared::cluster.u32 [%0], %1;" ::"r"(addr), "r"(v) : "memory");
}
__device__ __forceinline__ void mbar_arrive_cluster(uint32_t addr) {
  asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" ::"r"(addr) : "memory");
}
// Wait on a barrier the peer CTA arrives on (acquire at cluster scope: its stores before the arrive are visible).
__device__ __forceinline__ void mbar_wait_cluster(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred p;\nWAITC_%=:\n"
      "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra WAITC_%=;\n}" ::"r"(smem_u32(bar)),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void bulk_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
__device__ __forceinline__ void bulk_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory"); }
__device__ __forceinline__ void bulk_wait0() { asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); }
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void named_barrier(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
template <int R>
__device__ __forceinline__ void setmaxnreg_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(R)); }
template <int R>
__device__ __forceinline__ void setmaxnreg_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(R)); }

__device__ __forceinline__ void stmatrix_x2_trans(uint32_t addr, uint32_t r0, uint32_t r1) {
  asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};" ::"r"(addr), "r"(r0), "r"(r1) : "memory");
}
__device__ __forceinline__ void stmatrix_x4_trans(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(r0), "r"(r1),
               "r"(r2), "r"(r3)
               : "memory");
}

// K-major operand in shared memory with the 128-byte swizzle: rows of 128 bytes, 8-row groups 1024 bytes apart.
__device__ __forceinline__ uint64_t desc_k128(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
// The same descriptor from its low word (start address >> 4 and the leading byte offset field).
__device__ __forceinline__ uint64_t desc_k128_lo(uint32_t lo) {
  return (uint64_t)lo | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}

template <int N> struct Mma;
template <> struct Mma<16> {
  static __device__ __forceinline__ void run(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
  }
};
template <> struct Mma<32> {
  static __device__ __forceinline__ void run(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
  }
};
template <> struct Mma<48> {
  static __device__ __forceinline__ void run(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %29, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
  }
};
template <> struct Mma<64> {
  static __device__ __forceinline__ void run(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
  }
};
template <> struct Mma<80> {
  static __device__ __forceinline__ void run(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %45, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39}, {%40, %41, %42, %43}, %44, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
  }
};
template <> struct Mma<96> {
  static __device__ __forceinline__ void run(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %53, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, {%48, %49, %50, %51}, %52, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
  }
};
template <> struct Mma<112> {
  static __device__ __forceinline__ void run(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %61, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55}, {%56, %57, %58, %59}, %60, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
  }
};
template <> struct Mma<128> {
  static __device__ __forceinline__ void run(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
  }
};
template <> struct Mma<160> {
  static __device__ __forceinline__ void run(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %85, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n160k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79}, {%80, %81, %82, %83}, %84, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
  }
};
template <> struct Mma<192> {
  static __device__ __forceinline__ void run(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %101, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95}, {%96, %97, %98, %99}, %100, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
  }
};
template <> struct Mma<224> {
  static __device__ __forceinline__ void run(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %117, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n224k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111}, {%112, %113, %114, %115}, %116, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
  }
};
template <> struct Mma<256> {
  static __device__ __forceinline__ void run(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %133, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, {%128, %129, %130, %131}, %132, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
  }
};
#endif  // MOE_SM90

// Keeps the compiler from moving accumulator registers across wgmma instructions in flight.
template <int NREG>
__device__ __forceinline__ void fence_acc(float (&acc)[128]) {
#pragma unroll
  for (int i = 0; i < NREG; ++i) asm volatile("" : "+f"(acc[i])::"memory");
}

__device__ __forceinline__ float silu(float v) { return __fdividef(v, 1.0f + __expf(-v)); }
__device__ __forceinline__ float bf16r(float v) { return __bfloat162float(__float2bfloat16(v)); }
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) { return bf2u(__floats2bfloat162_rn(lo, hi)); }

// ------------------------------------------------------------------------------------------------
// The grouped GEMM. A CTA tile is one slab of 128 weight rows of one expert times up to BN of its tokens
// (rows of act), over all of K. Warpgroup 0 produces: one thread streams each k-step's packed weights (one
// bulk copy) and token rows (BN/64 TMA boxes of 64 rows x 64 k, 128-byte swizzle) into a ring of STAGES slots.
// Warpgroups 1 and 2 consume: each owns 64 of the slab's rows, unpacks its A fragments from shared memory and
// issues wgmma m64nNk16 with N the tile's tokens rounded up to 64.
// UP: rows are gate/up pairs; the epilogue writes inter = silu(gate) * up (gate and up rounded to BF16 first),
//     64 columns per slab. DOWN: the epilogue writes y, 128 columns per slab.
// Tiles are (expert, token tile, slab), slab fastest, dealt round-robin to the persistent CTAs.
// ------------------------------------------------------------------------------------------------
// MB = 2 (PART 3): a CTA tile is MB adjacent 128-row slabs, which share every token stage; SLABS counts these.
template <int BN, int STAGES, bool UP, int MB = 1>
struct GemmCfg {
  static constexpr int SLABS = (UP ? 64 : 32) / MB;
  static constexpr int SLABS128 = UP ? 64 : 32;  // 128-row slabs per expert in the packed weights
  static constexpr int ACH = MB * CHUNK;          // packed weight bytes per stage
  static constexpr int B_STAGE = BN * 128;
  static constexpr int OFF_B = 0;
  static constexpr int OFF_A = OFF_B + STAGES * B_STAGE;
  static constexpr int OFF_EPI = OFF_A + STAGES * ACH;  // multiple of 1024 for STAGES % 2 == 0... checked below
  static constexpr int EPI_BYTES = (UP ? 1 : 2) * BN * 128;
  static constexpr int OFF_BAR = OFF_EPI + EPI_BYTES;
  static constexpr int OFF_TAB = OFF_BAR + (2 * STAGES + 1) * 8;  // + the unit barrier (CL = 2)
  static constexpr int SMEM = OFF_TAB + (4 * NLOCAL + 8) * 4;
};

// The tile schedule. A token tile is up to BN of one expert's tokens; each has SLABS slab tiles of equal cost.
// Order (longest first): every full token tile (expert-major), then the partial ones from largest to smallest.
// A unit is CL adjacent slab tiles of one token tile (a 2-CTA cluster takes one unit). The persistent CTAs (or
// clusters) claim units in this order from a counter, so the expensive ones go first and the cheap ones fill the
// gaps at the end (greedy longest-first): the load stays even when a few experts take most tokens.
struct Sched {
  int* off;   // [NLOCAL + 1] expert row offsets (padded to PAD)
  int* cumf;  // [NLOCAL + 1] full token tiles before each expert
  int* cnt;   // [NLOCAL] tokens per expert
  int* part;  // [NLOCAL] the experts with a partial token tile, largest remainder first
  int npart;  // how many
};

struct Tile {
  int e, j, s, nvalid, row0;
};

template <int BN, int SLABS, int CL>
__device__ __forceinline__ Tile tile_of(const Sched& sc, int u, int rank) {
  constexpr int UPP = SLABS / CL;
  const int q = u / UPP;
  Tile t;
  t.s = (u - q * UPP) * CL + rank;
  const int nf = sc.cumf[NLOCAL];
  if (q < nf) {
    int e = 0;
    while (sc.cumf[e + 1] <= q) ++e;
    t.e = e;
    t.j = q - sc.cumf[e];
    t.nvalid = BN;
  } else {
    t.e = sc.part[q - nf];
    t.j = sc.cnt[t.e] / BN;
    t.nvalid = sc.cnt[t.e] - t.j * BN;
  }
  t.row0 = sc.off[t.e] + t.j * BN;
  return t;
}



#ifdef MOE_TIMELINE
// Timeline builds: consumer thread 128 of each CTA records (tile, start, mainloop end, epilogue end) in ns per tile.
__device__ unsigned long long* g_timeline = nullptr;  // [grid][TL_MAX][6]: tile, start, main end, end (ns); start, end (SM clk)
constexpr int TL_MAX = 512;
// Per k-step trace of CTA 0's first two tiles (one consumer thread): [tile][k-step][stage ready, wgmmas issued].
__device__ unsigned long long* g_ktrace = nullptr;  // [2][KSTAGES][4]: ready, issued (ns); ready, issued (SM clk)
__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
#endif

#ifdef MOE_SM90

// One k-step on ring stage st (a compile-time constant once the caller's loop is unrolled, like the bank a): wait
// for the stage, unpack this lane's A fragments, issue the four k16 wgmmas, then retire the previous k-step's group
// and release its stage. dlo0 is the low word of stage 0's B descriptor; stages are B_STAGE bytes apart.
template <int N, int STAGES, int B_STAGE, int OFF_A, int CL>
__device__ __forceinline__ void kstep(float (&acc)[128], uint32_t (&a)[4][4], uint8_t* smem, uint64_t* full,
                                      uint64_t* empty, int st, uint32_t phase, uint32_t dlo0, int a_off, int s_off,
                                      int lane, bool first, unsigned long long* kt) {
  dbg_note(5, (phase << 16) | st);
  mbar_wait(&full[st], phase);
#ifdef MOE_TIMELINE
  if (kt != nullptr) {
    kt[0] = gtimer();
    kt[2] = clock64();
  }
#endif
  const uint8_t* ach = smem + OFF_A + st * CHUNK;
  const uint4 cw = *reinterpret_cast<const uint4*>(ach + a_off);
  const uint2 sc = *reinterpret_cast<const uint2*>(ach + s_off);
  unpack_stage(cw, sc, a);
  const uint32_t dlo = dlo0 + st * (B_STAGE >> 4);  // no carry out of the 14-bit address field: smem < 256 KB
  fence_acc<N / 2>(acc);
  wg_fence();
  Mma<N>::run(acc, a[0], desc_k128_lo(dlo), first ? 0 : 1);
  Mma<N>::run(acc, a[1], desc_k128_lo(dlo + 2), 1);
  Mma<N>::run(acc, a[2], desc_k128_lo(dlo + 4), 1);
  Mma<N>::run(acc, a[3], desc_k128_lo(dlo + 6), 1);
  wg_commit();
#ifdef MOE_TIMELINE
  if (kt != nullptr) {
    kt[1] = gtimer();
    kt[3] = clock64();
  }
#endif
  fence_acc<N / 2>(acc);
  // Unconditional (with no older group it returns at once): a wait skipped on some path would leave ptxas unable to
  // prove the other bank's group retired before the next k-step rewrites it, and it would serialize every wgmma.
  wg_wait<1>();
  if (!first && lane == 0) release_stage<CL>(&empty[(st + STAGES - 1) % STAGES]);
}

// The mainloop over all of K. Every tile is KSTAGES k-steps, a whole (even) number of ring rounds, so each tile
// starts on stage 0 with phase 0 and, unrolled over a round, stages, banks and addresses are constants.
template <int N, int BN, int STAGES, bool UP, int CL>
__device__ __forceinline__ void consume(float (&acc)[128], uint8_t* smem, uint64_t* full, uint64_t* empty,
                                        int wslot, int lane, int g, unsigned long long* kt) {
  using C = GemmCfg<BN, STAGES, UP>;
  uint32_t a0[4][4], a1[4][4];
  const uint32_t dlo0 = (uint32_t)desc_k128(smem_u32(smem) + C::OFF_B);
  const int a_off = wslot * 512 + lane * 16, s_off = 4096 + (wslot * 8 + g) * 8;
#pragma unroll 1
  for (int kr = 0; kr < KSTAGES / STAGES; ++kr) {
    const uint32_t phase = kr & 1;
#pragma unroll
    for (int st = 0; st < STAGES; st += 2) {
      kstep<N, STAGES, C::B_STAGE, C::OFF_A, CL>(acc, a0, smem, full, empty, st, phase, dlo0, a_off, s_off, lane,
                                                 kr == 0 && st == 0, kt == nullptr ? nullptr : kt + 4 * (kr * STAGES + st));
      kstep<N, STAGES, C::B_STAGE, C::OFF_A, CL>(acc, a1, smem, full, empty, st + 1, phase, dlo0, a_off, s_off, lane,
                                                 false, kt == nullptr ? nullptr : kt + 4 * (kr * STAGES + st + 1));
    }
  }
  wg_wait<0>();
  fence_acc<N / 2>(acc);
  if (lane == 0) release_stage<CL>(&empty[STAGES - 1]);
}

// A tile's epilogue for one 128-row slab s (UP: inter = silu(gate) * up, 64 columns per slab; DOWN: y, 128 columns
// per slab), staged through shared memory with stmatrix and written by TMA. Called again for the next slab of an
// MB = 2 tile: the staging buffer is reused once the previous TMA stores have read it.
template <int N, int BN, int STAGES, bool UP, int MB>
__device__ __forceinline__ void tile_epi(float (&acc)[128], uint8_t* smem, int w, int warp, int lane,
                                         const CUtensorMap* out_map, float gs, int s, int row0, int nclass) {
  using C = GemmCfg<BN, STAGES, UP, MB>;
  const int r = lane % 8, m = lane / 8;
  if constexpr (UP) {
    uint8_t* epi = smem + C::OFF_EPI;
    // The staging buffer is free once the previous tile's TMA stores have read it.
    if (threadIdx.x == 128) bulk_wait_read0();
    named_barrier(1, 256);
    const uint32_t base = smem_u32(epi);
    const int chunk = w * 4 + warp;  // 8 inter columns: the warp's gate/up rows
#pragma unroll
    for (int q = 0; q < N / 32; ++q) {
      uint32_t v[4];
#pragma unroll
      for (int mm = 0; mm < 4; ++mm) {
        const int i = 4 * q + mm;
        const float g0 = bf16r(acc[4 * i] * gs), g1 = bf16r(acc[4 * i + 1] * gs);
        const float u0 = bf16r(acc[4 * i + 2] * gs), u1 = bf16r(acc[4 * i + 3] * gs);
        v[mm] = pack_bf16(silu(g0) * u0, silu(g1) * u1);
      }
      const int tok = 8 * (4 * q + m) + r;
      stmatrix_x4_trans(base + tok * 128 + ((chunk ^ r) << 4), v[0], v[1], v[2], v[3]);
    }
    if constexpr (N % 32 == 16) {  // the last 16 tokens: two 8x8 matrices (lanes 0..15 give the rows)
      constexpr int q = N / 32;
      uint32_t v[2];
#pragma unroll
      for (int mm = 0; mm < 2; ++mm) {
        const int i = 4 * q + mm;
        const float g0 = bf16r(acc[4 * i] * gs), g1 = bf16r(acc[4 * i + 1] * gs);
        const float u0 = bf16r(acc[4 * i + 2] * gs), u1 = bf16r(acc[4 * i + 3] * gs);
        v[mm] = pack_bf16(silu(g0) * u0, silu(g1) * u1);
      }
      const int tok = 8 * (4 * q + (m & 1)) + r;
      stmatrix_x2_trans(base + tok * 128 + ((chunk ^ r) << 4), v[0], v[1]);
    }
    fence_async_smem();
    named_barrier(1, 256);
    if (threadIdx.x == 128) {
      for (int b = 0; b < nclass; ++b) tma_store_2d(out_map, epi + b * BOX, s * 64, row0 + PAD * b);
      bulk_commit();
    }
  } else {
    uint8_t* epi = smem + C::OFF_EPI + w * BN * 128;
    if (threadIdx.x % 128 == 0) bulk_wait_read0();
    named_barrier(2 + w, 128);
    const uint32_t base = smem_u32(epi);
#pragma unroll
    for (int q = 0; q < N / 16; ++q) {
      const int i0 = 2 * q;
      const uint32_t v0 = pack_bf16(acc[4 * i0] * gs, acc[4 * i0 + 1] * gs);
      const uint32_t v1 = pack_bf16(acc[4 * i0 + 2] * gs, acc[4 * i0 + 3] * gs);
      const uint32_t v2 = pack_bf16(acc[4 * i0 + 4] * gs, acc[4 * i0 + 5] * gs);
      const uint32_t v3 = pack_bf16(acc[4 * i0 + 6] * gs, acc[4 * i0 + 7] * gs);
      const int tok = 8 * (i0 + (m >> 1)) + r;
      const int chunk = 2 * warp + (m & 1);
      stmatrix_x4_trans(base + tok * 128 + ((chunk ^ r) << 4), v0, v1, v2, v3);
    }
    fence_async_smem();
    named_barrier(2 + w, 128);
    if (threadIdx.x % 128 == 0) {
      for (int b = 0; b < nclass; ++b) tma_store_2d(out_map, epi + b * BOX, s * 128 + w * 64, row0 + PAD * b);
      bulk_commit();
    }
  }
}

// One tile with N tokens: the mainloop, then the epilogue.
template <int N, int BN, int STAGES, bool UP, int CL>
__device__ __forceinline__ void run_tile(uint8_t* smem, uint64_t* full, uint64_t* empty, uint32_t& it, int w, int warp,
                                     int lane, const CUtensorMap* out_map, float gs, int s, int row0, int nclass,
                                     unsigned long long* tl, unsigned long long* kt) {
  float acc[128];
  consume<N, BN, STAGES, UP, CL>(acc, smem, full, empty, w * 4 + warp, lane, lane / 4, kt);
  it += KSTAGES;
#ifdef MOE_TIMELINE
  if (tl != nullptr) tl[2] = gtimer();
#endif
  dbg_note(6, it);
  tile_epi<N, BN, STAGES, UP, 1>(acc, smem, w, warp, lane, out_map, gs, s, row0, nclass);
}

// MB = 2 (PART 3): the CTA tile is two adjacent 128-row slabs (256 weight rows) x up to 128 tokens, and each consumer
// warpgroup owns 64 rows of each (two accumulators). A stage holds both slabs' packed weights and one token tile, so
// every token byte read from L2 feeds twice the MMAs of MB = 1 (the GEMM is L2-bound at ~5.7 TB/s otherwise). The two
// halves are separate wgmma groups: one half's unpack overlaps the other half's MMAs, and each half's A fragments
// are free once the group after its own is committed (wait_group 1), so A needs no second bank.
template <int N, int STAGES, int B_STAGE, int OFF_A, int CL>
__device__ __forceinline__ void kstep2(float (&acc0)[128], float (&acc1)[128], uint32_t (&a0)[4][4],
                                       uint32_t (&a1)[4][4], uint8_t* smem, uint64_t* full, uint64_t* empty, int st,
                                       uint32_t phase, uint32_t dlo0, int a_off, int s_off, int lane, bool first,
                                       unsigned long long* kt) {
  dbg_note(5, (phase << 16) | st);
  mbar_wait(&full[st], phase);
#ifdef MOE_TIMELINE
  if (kt != nullptr) {
    kt[0] = gtimer();
    kt[2] = clock64();
  }
#endif
  const uint8_t* ach = smem + OFF_A + st * (2 * CHUNK);
  const uint32_t dlo = dlo0 + st * (B_STAGE >> 4);
  {
    const uint4 cw = *reinterpret_cast<const uint4*>(ach + a_off);
    const uint2 sc = *reinterpret_cast<const uint2*>(ach + s_off);
    unpack_stage(cw, sc, a0);
  }
  fence_acc<N / 2>(acc0);
  wg_fence();
  Mma<N>::run(acc0, a0[0], desc_k128_lo(dlo), first ? 0 : 1);
  Mma<N>::run(acc0, a0[1], desc_k128_lo(dlo + 2), 1);
  Mma<N>::run(acc0, a0[2], desc_k128_lo(dlo + 4), 1);
  Mma<N>::run(acc0, a0[3], desc_k128_lo(dlo + 6), 1);
  wg_commit();
  fence_acc<N / 2>(acc0);
  wg_wait<1>();  // the previous k-step's second half retired: a1 is free and that k-step's stage fully read
  if (!first && lane == 0) release_stage<CL>(&empty[(st + STAGES - 1) % STAGES]);
  {
    const uint4 cw = *reinterpret_cast<const uint4*>(ach + CHUNK + a_off);
    const uint2 sc = *reinterpret_cast<const uint2*>(ach + CHUNK + s_off);
    unpack_stage(cw, sc, a1);
  }
  fence_acc<N / 2>(acc1);
  wg_fence();
  Mma<N>::run(acc1, a1[0], desc_k128_lo(dlo), first ? 0 : 1);
  Mma<N>::run(acc1, a1[1], desc_k128_lo(dlo + 2), 1);
  Mma<N>::run(acc1, a1[2], desc_k128_lo(dlo + 4), 1);
  Mma<N>::run(acc1, a1[3], desc_k128_lo(dlo + 6), 1);
  wg_commit();
#ifdef MOE_TIMELINE
  if (kt != nullptr) {
    kt[1] = gtimer();
    kt[3] = clock64();
  }
#endif
  fence_acc<N / 2>(acc1);
  wg_wait<1>();  // this k-step's first half retired: a0 is free
}

template <int N, int BN, int STAGES, bool UP, int CL>
__device__ __forceinline__ void consume2(float (&acc0)[128], float (&acc1)[128], uint8_t* smem, uint64_t* full,
                                         uint64_t* empty, int wslot, int lane, int g, unsigned long long* kt) {
  using C = GemmCfg<BN, STAGES, UP, 2>;
  uint32_t a0[4][4], a1[4][4];
  const uint32_t dlo0 = (uint32_t)desc_k128(smem_u32(smem) + C::OFF_B);
  const int a_off = wslot * 512 + lane * 16, s_off = 4096 + (wslot * 8 + g) * 8;
#pragma unroll 1
  for (int kr = 0; kr < KSTAGES / STAGES; ++kr) {
    const uint32_t phase = kr & 1;
#pragma unroll
    for (int st = 0; st < STAGES; ++st)
      kstep2<N, STAGES, C::B_STAGE, C::OFF_A, CL>(acc0, acc1, a0, a1, smem, full, empty, st, phase, dlo0, a_off, s_off,
                                                  lane, kr == 0 && st == 0,
                                                  kt == nullptr ? nullptr : kt + 4 * (kr * STAGES + st));
  }
  wg_wait<0>();
  fence_acc<N / 2>(acc0);
  fence_acc<N / 2>(acc1);
  if (lane == 0) release_stage<CL>(&empty[STAGES - 1]);
}

template <int N, int BN, int STAGES, bool UP, int CL>
__device__ __forceinline__ void run_tile2(uint8_t* smem, uint64_t* full, uint64_t* empty, uint32_t& it, int w, int warp,
                                      int lane, const CUtensorMap* out_map, float gs, int s, int row0, int nclass,
                                      unsigned long long* tl, unsigned long long* kt) {
  float acc0[128], acc1[128];
  consume2<N, BN, STAGES, UP, CL>(acc0, acc1, smem, full, empty, w * 4 + warp, lane, lane / 4, kt);
  it += KSTAGES;
#ifdef MOE_TIMELINE
  if (tl != nullptr) tl[2] = gtimer();
#endif
  dbg_note(6, it);
  tile_epi<N, BN, STAGES, UP, 2>(acc0, smem, w, warp, lane, out_map, gs, 2 * s, row0, nclass);
  tile_epi<N, BN, STAGES, UP, 2>(acc1, smem, w, warp, lane, out_map, gs, 2 * s + 1, row0, nclass);
}

#endif

template <int BN, int PART> __host__ __device__ __forceinline__ int tile_rows(int tokens) {
  if constexpr (BN == 256 && PART == 1) {
    if (tokens <= 160) return 160;
    if (tokens <= 192) return 192;
    if (tokens <= 224) return 224;
    return 256;
  } else
  if constexpr (BN == 128 && PART == 3) {
    if (tokens <= 32) return 32;
    if (tokens <= 64) return 64;
    if (tokens <= 96) return 96;
    return 128;
  } else
  if constexpr (BN == 256) {
    if (tokens <= 64) return 64;
    if (tokens <= 128) return 128;
    if (tokens <= 192) return 192;
    return 256;
  } else
  if constexpr (BN == 128) {
    if (tokens <= 16) return 16;
    if (tokens <= 32) return 32;
    if (tokens <= 48) return 48;
    if (tokens <= 64) return 64;
    if (tokens <= 80) return 80;
    if (tokens <= 96) return 96;
    if (tokens <= 112) return 112;
    return 128;
  } else
  if constexpr (BN == 96) {
    if (tokens <= 32) return 32;
    if (tokens <= 64) return 64;
    return 96;
  } else
  if constexpr (BN == 64) {
    if (tokens <= 16) return 16;
    if (tokens <= 32) return 32;
    if (tokens <= 48) return 48;
    return 64;
  } else
  return BN;
}


// Diagnostics switches (moe_set_flags): bit 0 turns the producer's L2 prefetch of weights off.
__device__ int g_moe_flags = 0;

// CL = 2: CTA pairs (clusters) take adjacent slabs of the same token tile; each loads half of the token boxes
// and multicasts them to both, halving the token traffic from L2.
// PART (hybrid launch, CL = 1): 0 every tile; 1 the tiles of more than 128 tokens (BN = 256); 2 the others (BN = 128,
// fine wgmma widths). Token tiles are always TBN tokens (256 with PART 1 / 2): both parts tile the experts alike.
// PART 3 (one launch, CL = 1, BN = 128): every tile, MB = 2 (256 weight rows x up to 128 tokens per CTA tile).
template <int BN, int STAGES, bool UP, int CL, int PART = 0>
__global__ void __launch_bounds__(384, 1) moe_gemm_kernel(const __grid_constant__ CUtensorMap act_map,
                                                         const __grid_constant__ CUtensorMap out_map,
                                                         const uint8_t* __restrict__ wpacked,
                                                         const float* __restrict__ gscale,
                                                         const int* __restrict__ counts, int* __restrict__ ctr) {
#ifdef MOE_SM90
  constexpr int MB = PART == 3 ? 2 : 1;
  using C = GemmCfg<BN, STAGES, UP, MB>;
  static_assert(KSTAGES % (2 * STAGES) == 0, "each tile must start on stage 0, phase 0");
  static_assert(PART == 0 || (CL == 1 && ((PART == 1 && BN == 256) || (PART == 2 && BN == 128))) || (PART == 3 && BN == 128),
                "hybrid parts");
  constexpr int TBN = (PART == 1 || PART == 2) ? 256 : BN;  // tokens per token tile (the tiling; BN is the smem tile)
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + C::OFF_BAR);
  uint64_t* empty = full + STAGES;
  uint64_t* ubar = empty + STAGES;  // CL == 2: the leader has published the next unit (1 arrival)
  Sched sc;
  sc.off = reinterpret_cast<int*>(smem + C::OFF_TAB);
  sc.cumf = sc.off + NLOCAL + 1;
  sc.cnt = sc.cumf + NLOCAL + 1;
  sc.part = sc.cnt + NLOCAL;
  int* npart = sc.part + NLOCAL;
  volatile int* tslot = npart + 1;  // the unit of the tile starting in stage 0 (-1: no more); [1]: the one after
  int* nbigp = npart + 3;           // partial tiles of more than 128 tokens (a prefix of part[])
  const int wg = threadIdx.x / 128;

  if (threadIdx.x < 32) {
    // The tables, one lane per expert: row offsets and full-tile counts are exclusive prefix sums; an expert's place
    // among the partial tiles is the number of experts with a larger remainder (ties: smaller expert first).
    static_assert(NLOCAL == 32, "one lane per expert");
    const int e = threadIdx.x;
    const int c = counts[e];
    const int padded = (c + PAD - 1) / PAD * PAD, nfull = c / TBN, r = c % TBN;
    int acc = padded, nf = nfull;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {  // inclusive scans
      const int a = __shfl_up_sync(0xffffffffu, acc, o), f = __shfl_up_sync(0xffffffffu, nf, o);
      if (e >= o) {
        acc += a;
        nf += f;
      }
    }
    sc.cnt[e] = c;
    sc.off[e] = acc - padded;
    sc.cumf[e] = nf - nfull;
    if (e == 31) {
      sc.off[NLOCAL] = acc;
      sc.cumf[NLOCAL] = nf;
    }
    int place = 0;
#pragma unroll
    for (int k = 0; k < 32; ++k) {
      const int rk = __shfl_sync(0xffffffffu, r, k);
      place += rk > r || (rk == r && k < e);
    }
    if (r > 0) sc.part[place] = e;  // experts without a partial tile have r = 0, so they sort after all others
    const unsigned has = __ballot_sync(0xffffffffu, r > 0), big = __ballot_sync(0xffffffffu, r > 128);
    if (e == 0) {
      *npart = __popc(has);
      *nbigp = __popc(big);
    }
  }
  if (threadIdx.x == 0) {
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(&full[s], 1);
      mbar_init(&empty[s], 8 * CL);
    }
    mbar_init(ubar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if constexpr (CL == 2) cluster_sync();  // the peer's barriers are initialized before anyone signals them
  sc.npart = *npart;
  const int units = (sc.cumf[NLOCAL] + sc.npart) * (C::SLABS / CL);
  const int ubig = (sc.cumf[NLOCAL] + *nbigp) * (C::SLABS / CL);  // units of more than 128 tokens come first
  const int unit_lo = PART == 2 ? ubig : 0, unit_hi = PART == 1 ? ubig : units;
  const int rank = CL == 2 ? (int)cluster_rank() : 0;
  // PART 1 lets the next kernel (PART 2, which reads the same inputs without waiting) launch only once its own
  // inputs are known complete, i.e. after its griddepcontrol.wait.
  if constexpr (PART != 1) pdl_launch();

  dbg_note(0, 0);
  if (wg == 0) {
    setmaxnreg_dec<24>();
    if (threadIdx.x == 0) {
      // Weights stream PF k-steps ahead of the ring into L2 (the ring alone holds too few k-steps of weights to
      // cover HBM latency when a tile has few tokens), continuing into the next tile's first k-steps.
      constexpr int PF = 16;
      const bool use_pf = (g_moe_flags & 1) == 0;
      auto wsrc = [&](int u) -> const uint8_t* {
        if (u < 0) return nullptr;
        const Tile t = tile_of<TBN, C::SLABS, CL>(sc, u, rank);
        return wpacked + ((size_t)(t.e * C::SLABS128 + t.s * MB) * KSTAGES) * CHUNK;
      };
      // L2 prefetch of k-steps [k0, k0 + n) of a tile's MB slabs (src: its first slab).
      auto prefetch = [&](const uint8_t* src, int k0, int n) {
        if (!use_pf) return;
#pragma unroll
        for (int h = 0; h < MB; ++h)
          asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src + (size_t)(h * KSTAGES + k0) * CHUNK),
                       "r"(n * CHUNK) : "memory");
      };
      // One tile's KSTAGES k-steps of loads; nsrc: the next tile's weights (prefetched into L2 at the end), or null.
      auto load_tile = [&](const Tile& t, const uint8_t* nsrc, uint32_t it) {
        const uint8_t* src = wpacked + ((size_t)(t.e * C::SLABS128 + t.s * MB) * KSTAGES) * CHUNK;
        const int nbox = (tile_rows<BN, PART>(t.nvalid) + PAD - 1) / PAD;  // boxes covering the consumer's wgmma N
        const uint32_t tx = C::ACH + nbox * BOX;
        // Not unrolled: the producer has 24 registers. Each tile is a whole (even) number of ring rounds, so it
        // starts on stage 0 waiting on parity 1.
        int st = 0;
        uint32_t ph = 1;
#pragma unroll 1
        for (int ks = 0; ks < KSTAGES; ++ks) {
          dbg_note(1, it + ks);
          mbar_wait(&empty[st], ph);
          mbar_expect_tx(&full[st], tx);
#pragma unroll
          for (int h = 0; h < MB; ++h)
            bulk_load(smem + C::OFF_A + st * C::ACH + h * CHUNK, src + (size_t)(h * KSTAGES + ks) * CHUNK, CHUNK, &full[st]);
          if (ks + PF < KSTAGES) prefetch(src, ks + PF, 1);
          else if (nsrc != nullptr) prefetch(nsrc, ks + PF - KSTAGES, 1);
          uint8_t* bdst = smem + C::OFF_B + st * C::B_STAGE;
          for (int b = 0; b < nbox; ++b) {
            if constexpr (CL == 2) {
              if (b % 2 == rank) tma_load_2d_mc(bdst + b * BOX, &act_map, &full[st], ks * 64, t.row0 + PAD * b, 0x3);
            } else {
              tma_load_2d(bdst + b * BOX, &act_map, &full[st], ks * 64, t.row0 + PAD * b);
            }
          }
          if (++st == STAGES) {
            st = 0;
            ph ^= 1;
          }
        }
      };
      if constexpr (CL == 1) {
        // Dynamic: claim units in order (longest first) from the launch's counter, one tile ahead, and announce
        // each tile to the consumers in tslot ahead of its stage-0 fill; -1 with a bare arrive ends the loop.
        auto claim = [&]() {
          const int v = atomicAdd(ctr, 1) + unit_lo;
          return v < unit_hi ? v : -1;
        };
        int u = claim();
        if (u >= 0) prefetch(wsrc(u), 0, PF);
        // The activations come from the kernel before. PART 2 runs beside PART 1 (launched once PART 1 knew its
        // inputs complete, the same inputs) and waits for it only at the end, so that its own completion implies
        // PART 1's for the kernels after.
        if constexpr (PART != 2) pdl_wait();
        if constexpr (PART == 1) pdl_launch();
        for (uint32_t it = 0;; it += KSTAGES) {
          const int un = u >= 0 ? claim() : -1;
          mbar_wait(&empty[0], 1);  // stage 0 free for the tile's first round
          *tslot = u;
          if (u < 0) {
            mbar_arrive(&full[0]);
            break;
          }
          load_tile(tile_of<TBN, C::SLABS, CL>(sc, u, 0), wsrc(un), it);
          u = un;
        }
        if constexpr (PART == 2) pdl_wait();
      } else if (rank == 0) {
        // 2-CTA clusters: the leader claims units (one tile ahead) and publishes each, with the one after it (for
        // the L2 prefetch), into both CTAs' tile slots; the peer's producer learns it from the unit barrier. Stage 0
        // being free in the leader (every consumer of both CTAs released it) means both CTAs read their slots.
        auto claim = [&]() {
          const int v = atomicAdd(ctr, 1);
          return v < units ? v : -1;
        };
        const uint32_t peer_slot = peer_addr(const_cast<int*>(tslot)), peer_ubar = peer_addr(ubar);
        int u = claim();
        if (u >= 0) asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(wsrc(u)), "r"(PF * CHUNK) : "memory");
        pdl_wait();  // the activations come from the kernel before
        for (uint32_t it = 0;; it += KSTAGES) {
          const int un = u >= 0 ? claim() : -1;
          mbar_wait(&empty[0], 1);
          tslot[0] = u;
          tslot[1] = un;
          st_cluster(peer_slot, u);
          st_cluster(peer_slot + 4, un);
          mbar_arrive_cluster(peer_ubar);
          if (u < 0) {
            mbar_arrive(&full[0]);
            break;
          }
          load_tile(tile_of<TBN, C::SLABS, CL>(sc, u, 0), wsrc(un), it);
          u = un;
        }
      } else {
        pdl_wait();  // the activations come from the kernel before
        uint32_t uph = 0;
        for (uint32_t it = 0;; it += KSTAGES, uph ^= 1) {
          mbar_wait_cluster(ubar, uph);
          const int u = tslot[0], un = tslot[1];
          if (u < 0) {
            mbar_wait(&empty[0], 1);
            mbar_arrive(&full[0]);
            break;
          }
          load_tile(tile_of<TBN, C::SLABS, CL>(sc, u, 1), wsrc(un), it);
        }
      }
      if constexpr (CL == 2) {
        // Stay until both CTAs' consumers have released every stage: no remote arrive or multicast can then
        // still be headed for this CTA's shared memory. (Every tile is a whole number of ring rounds, an even
        // number, so the next use of each stage would wait on parity 1.)
        for (int st = 0; st < STAGES; ++st) mbar_wait(&empty[st], 1);
      }
    }
    return;
  }

  dbg_note(3, 0);
  setmaxnreg_inc<240>();
  dbg_note(4, 0);
  const int w = wg - 1, warp = (threadIdx.x / 32) % 4, lane = threadIdx.x % 32;
  uint32_t it = 0;
#ifdef MOE_TIMELINE
  int ntl = 0;
#endif
  for (;;) {
    mbar_wait(&full[0], 0);  // the tile's first fill (each tile starts on stage 0, phase 0) carries its unit
    const int u = tslot[0];
    if (u < 0) break;
    const Tile t = tile_of<TBN, C::SLABS, CL>(sc, u, rank);
    const int s = t.s, row0 = t.row0;
    const int nclass = (t.nvalid + PAD - 1) / PAD;  // N = PAD * nclass
    const float gs = gscale[t.e] * 128.0f;
    unsigned long long* tl = nullptr;
    unsigned long long* kt = nullptr;
#ifdef MOE_TIMELINE
    if (g_ktrace != nullptr && blockIdx.x == 0 && threadIdx.x == 128 && ntl < 2) kt = g_ktrace + (size_t)ntl * KSTAGES * 4;
    if (g_timeline != nullptr && threadIdx.x == 128 && ntl < TL_MAX) {
      tl = g_timeline + ((size_t)blockIdx.x * TL_MAX + ntl) * 6;
      tl[0] = (unsigned long long)(t.e * 4096 + t.j * 64 + t.s);
      tl[1] = gtimer();
      tl[4] = clock64();
    }
    ++ntl;
#endif
    if constexpr (BN == 256 && PART == 1) {
      if (t.nvalid <= 160) run_tile<160, BN, STAGES, UP, CL>(smem, full, empty, it, w, warp, lane, &out_map, gs, s, row0, nclass, tl, kt);
      else if (t.nvalid <= 192) run_tile<192, BN, STAGES, UP, CL>(smem, full, empty, it, w, warp, lane, &out_map, gs, s, row0, nclass, tl, kt);
      else if (t.nvalid <= 224) run_tile<224, BN, STAGES, UP, CL>(smem, full, empty, it, w, warp, lane, &out_map, gs, s, row0, nclass, tl, kt);
      else if (true) run_tile<256, BN, STAGES, UP, CL>(smem, full, empty, it, w, warp, lane, &out_map, gs, s, row0, nclass, tl, kt);
    } else if constexpr (BN == 128 && PART == 3) {
      if (t.nvalid <= 32) run_tile2<32, BN, STAGES, UP, CL>(smem, full, empty, it, w, warp, lane, &out_map, gs, s, row0, nclass, tl, kt);
      else if (t.nvalid <= 64) run_tile2<64, BN, STAGES, UP, CL>(smem, full, empty, it, w, warp, lane, &out_map, gs, s, row0, nclass, tl, kt);
      else if (t.nvalid <= 96) run_tile2<96, BN, STAGES, UP, CL>(smem, full, empty, it, w, warp, lane, &out_map, gs, s, row0, nclass, tl, kt);
      else if (true) run_tile2<128, BN, STAGES, UP, CL>(smem, full, empty, it, w, warp, lane, &out_map, gs, s, row0, nclass, tl, kt);
    } else if constexpr (BN == 256) {
      if (t.nvalid <= 64) run_tile<64, BN, STAGES, UP, CL>(smem, full, empty, it, w, warp, lane, &out_map, gs, s, row0, nclass, tl, kt);
      else if (t.nvalid <= 128) run_tile<128, BN, STAGES, UP, CL>(smem, full, empty, it, w, warp, lane, &out_map, gs, s, row0, nclass, tl, kt);
      else if (t.nvalid <= 192) run_tile<192, BN, STAGES, UP, CL>(smem, full, empty, it, w, warp, lane, &out_map, gs, s, row0, nclass, tl, kt);
      else if (true) run_tile<256, BN, STAGES, UP, CL>(smem, full, empty, it, w, warp, lane, &out_map, gs, s, row0, nclass, tl, kt);
    } else if constexpr (BN == 128) {
      if (t.nvalid <= 16) run_tile<16, BN, STAGES, UP, CL>(smem, full, empty, it, w, warp, lane, &out_map, gs, s, row0, nclass, tl, kt);
      else if (t.nvalid <= 32) run_tile<32, BN, STAGES, UP, CL>(smem, full, empty, it, w, warp, lane, &out_map, gs, s, row0, nclass, tl, kt);
      else if (t.nvalid <= 48) run_tile<48, BN, STAGES, UP, CL>(smem, full, empty, it, w, warp, lane, &out_map, gs, s, row0, nclass, tl, kt);
      else if (t.nvalid <= 64) run_tile<64, BN, STAGES, UP, CL>(smem, full, empty, it, w, warp, lane, &out_map, gs, s, row0, nclass, tl, kt);
      else if (t.nvalid <= 80) run_tile<80, BN, STAGES, UP, CL>(smem, full, empty, it, w, warp, lane, &out_map, gs, s, row0, nclass, tl, kt);
      else if (t.nvalid <= 96) run_tile<96, BN, STAGES, UP, CL>(smem, full, empty, it, w, warp, lane, &out_map, gs, s, row0, nclass, tl, kt);
      else if (t.nvalid <= 112) run_tile<112, BN, STAGES, UP, CL>(smem, full, empty, it, w, warp, lane, &out_map, gs, s, row0, nclass, tl, kt);
      else if (true) run_tile<128, BN, STAGES, UP, CL>(smem, full, empty, it, w, warp, lane, &out_map, gs, s, row0, nclass, tl, kt);
    } else if constexpr (BN == 96) {
      if (t.nvalid <= 32) run_tile<32, BN, STAGES, UP, CL>(smem, full, empty, it, w, warp, lane, &out_map, gs, s, row0, nclass, tl, kt);
      else if (t.nvalid <= 64) run_tile<64, BN, STAGES, UP, CL>(smem, full, empty, it, w, warp, lane, &out_map, gs, s, row0, nclass, tl, kt);
      else if (true) run_tile<96, BN, STAGES, UP, CL>(smem, full, empty, it, w, warp, lane, &out_map, gs, s, row0, nclass, tl, kt);
    } else if constexpr (BN == 64) {
      if (t.nvalid <= 16) run_tile<16, BN, STAGES, UP, CL>(smem, full, empty, it, w, warp, lane, &out_map, gs, s, row0, nclass, tl, kt);
      else if (t.nvalid <= 32) run_tile<32, BN, STAGES, UP, CL>(smem, full, empty, it, w, warp, lane, &out_map, gs, s, row0, nclass, tl, kt);
      else if (t.nvalid <= 48) run_tile<48, BN, STAGES, UP, CL>(smem, full, empty, it, w, warp, lane, &out_map, gs, s, row0, nclass, tl, kt);
      else if (true) run_tile<64, BN, STAGES, UP, CL>(smem, full, empty, it, w, warp, lane, &out_map, gs, s, row0, nclass, tl, kt);
    }

#ifdef MOE_TIMELINE
    if (tl != nullptr) {
      tl[3] = gtimer();
      tl[5] = clock64();
    }
#endif
  }
  dbg_note(9, it);
  if (threadIdx.x % 128 == 0) bulk_wait0();
#endif  // MOE_SM90
}

// ------------------------------------------------------------------------------------------------
// Host side.
// ------------------------------------------------------------------------------------------------
typedef CUresult (*EncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                  const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                  CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

static EncodeTiledFn encode_fn() {
  static EncodeTiledFn fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* p = nullptr;
    C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q));
    TORCH_CHECK(p && q == cudaDriverEntryPointSuccess, "cuTensorMapEncodeTiled unavailable");
    fn = reinterpret_cast<EncodeTiledFn>(p);
  }
  return fn;
}

// A [rows, 4096] BF16 matrix in boxes of PAD rows x 64 columns, 128-byte swizzle.
static CUtensorMap make_map(const torch::Tensor& t) {
  CUtensorMap m;
  const cuuint64_t dims[2] = {(cuuint64_t)KD, (cuuint64_t)t.size(0)};
  const cuuint64_t strides[1] = {(cuuint64_t)KD * 2};
  const cuuint32_t box[2] = {64, PAD};
  const cuuint32_t estr[2] = {1, 1};
  CUresult r = encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, t.data_ptr(), dims, strides, box, estr,
                           CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                           CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  return m;
}

// logits: FP32 rows of ld floats; the router's scores are columns hi_off.. (+ lo_off.. when lo_off >= 0).
// Launches kernel on the current stream, with programmatic dependent launch if pdl and as clusters of cl CTAs.
template <typename... Params, typename... Args>
static void launch_ex(void (*kernel)(Params...), int grid, int block, int smem, bool pdl, int cl, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute attr[2];
  int n = 0;
  if (pdl) {
    attr[n].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[n].val.programmaticStreamSerializationAllowed = 1;
    ++n;
  }
  if (cl > 1) {
    attr[n].id = cudaLaunchAttributeClusterDimension;
    attr[n].val.clusterDim.x = cl;
    attr[n].val.clusterDim.y = 1;
    attr[n].val.clusterDim.z = 1;
    ++n;
  }
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(block);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cfg.attrs = attr;
  cfg.numAttrs = n;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, static_cast<Params>(args)...));
}

static bool g_pdl_route = false;  // set with layer90's set_pdl_dense (the route kernel follows the router GEMM)
// zero: clear counts (and the GEMMs' tile counters after them) first; false when an earlier kernel did.
void moe_route(torch::Tensor logits, int64_t hi_off, int64_t lo_off, torch::Tensor bias, torch::Tensor local_start,
               torch::Tensor ids, torch::Tensor wts, torch::Tensor rank, torch::Tensor counts, bool zero) {
  const int T = logits.size(0);
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  TORCH_CHECK(counts.numel() >= NLOCAL + 8, "moe_route: counts needs NLOCAL + 8 entries");
  if (zero) C10_CUDA_CHECK(cudaMemsetAsync(counts.data_ptr(), 0, (NLOCAL + 8) * sizeof(int), st));
  launch_ex(route_kernel, (T + 7) / 8, 256, 0, g_pdl_route && !zero, 1, (const float*)logits.data_ptr<float>(),
            (int)logits.stride(0), (int)hi_off, (int)lo_off, (const float*)bias.data_ptr<float>(), T,
            (const int*)local_start.data_ptr<int>(), ids.data_ptr<int>(), wts.data_ptr<float>(), rank.data_ptr<int>(),
            counts.data_ptr<int>());
}

void moe_scatter(torch::Tensor p, torch::Tensor w, torch::Tensor ids, torch::Tensor rank, torch::Tensor counts,
                 torch::Tensor local_start, double eps, torch::Tensor xs, torch::Tensor pos, bool pdl) {
  const int T = p.size(0);
  const int ld = p.scalar_type() == at::kFloat ? (int)p.stride(0) : 0;
  TORCH_CHECK(ld == 0 ? p.stride(0) == KD : ld % 4 == 0, "moe_scatter: bad row stride");
  launch_ex(scatter_kernel, T, 256, 0, pdl, 1, (const void*)p.data_ptr(), ld,
            reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()), (const int*)ids.data_ptr<int>(),
            (const int*)rank.data_ptr<int>(), (const int*)counts.data_ptr<int>(),
            (const int*)local_start.data_ptr<int>(), (float)eps, reinterpret_cast<__nv_bfloat16*>(xs.data_ptr()),
            pos.data_ptr<int>());
}

void moe_combine(torch::Tensor y, torch::Tensor pos, torch::Tensor wts, torch::Tensor w, double eps, torch::Tensor out,
                 bool pdl) {
  const int T = out.size(0);
  launch_ex(combine_kernel, T, 256, 0, pdl, 1, reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()),
            (const int*)pos.data_ptr<int>(), (const float*)wts.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()), (float)eps,
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
}

// Clock probe (diagnostics): one thread samples (SM cycles, global ns) every interval_ns, n times, into out [n, 2].
// Run on a side stream next to a workload, it shows the SM clock the workload runs at (power capping lowers it).
__global__ void clock_probe_kernel(unsigned long long* out, int n, unsigned long long interval_ns) {
  unsigned long long next;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(next));
  for (int i = 0; i < n; ++i) {
    unsigned long long now;
    do {
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    } while (now < next);
    out[2 * i] = clock64();
    out[2 * i + 1] = now;
    next = now + interval_ns;
  }
}

void clock_probe(torch::Tensor out, int64_t interval_ns) {
  clock_probe_kernel<<<1, 1, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<unsigned long long*>(out.data_ptr()), (int)out.size(0), (unsigned long long)interval_ns);
  C10_CUDA_CHECK(cudaGetLastError());
}

void moe_set_flags(int64_t flags) {
  const int f = (int)flags;
  C10_CUDA_CHECK(cudaMemcpyToSymbol(g_moe_flags, &f, sizeof(f)));
}

void moe_set_timeline(c10::optional<torch::Tensor> buf, c10::optional<torch::Tensor> ktrace) {
#ifdef MOE_TIMELINE
  unsigned long long* p = buf.has_value() ? reinterpret_cast<unsigned long long*>(buf->data_ptr()) : nullptr;
  C10_CUDA_CHECK(cudaMemcpyToSymbol(g_timeline, &p, sizeof(p)));
  unsigned long long* k = ktrace.has_value() ? reinterpret_cast<unsigned long long*>(ktrace->data_ptr()) : nullptr;
  C10_CUDA_CHECK(cudaMemcpyToSymbol(g_ktrace, &k, sizeof(k)));
#else
  TORCH_CHECK(!buf.has_value() && !ktrace.has_value(), "built without MOE_TIMELINE");
#endif
}

void dequant_probe(torch::Tensor packed, int64_t slab, torch::Tensor out) {
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  dequant_probe_kernel<<<1, 256, 0, st>>>(packed.data_ptr<uint8_t>(), (int)slab,
                                          reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
  C10_CUDA_CHECK(cudaGetLastError());
}

template <int BN, int STAGES, bool UP, int CL, int PART = 0>
static void launch_gemm(const torch::Tensor& act, const torch::Tensor& out, const torch::Tensor& wpacked,
                        const torch::Tensor& gscale, const torch::Tensor& counts, int grid, bool pdl) {
  TORCH_CHECK(at::cuda::getCurrentDeviceProperties()->major == 9, "moe_gemm needs sm_90a");
  using C = GemmCfg<BN, STAGES, UP, PART == 3 ? 2 : 1>;
  static_assert(C::SMEM <= 232448, "dynamic shared memory over the sm_90 limit");
  static_assert(C::OFF_A % 1024 == 0, "B stages must stay 1024-aligned");
  static_assert(C::OFF_EPI % 1024 == 0, "staging must be 1024-aligned");
  auto kernel = moe_gemm_kernel<BN, STAGES, UP, CL, PART>;
  static bool init = false;
  if (!init) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM));
    init = true;
  }
  const CUtensorMap am = make_map(act), om = make_map(out);
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  (void)st;
  TORCH_CHECK(counts.numel() >= NLOCAL + 4, "moe_gemm: counts needs NLOCAL + 4 entries (the tile counters)");
  // The tile counters (zeroed with the counts): up / down, and the hybrid's second part.
  int* ctr = counts.data_ptr<int>() + NLOCAL + (UP ? 0 : 1) + (PART == 2 ? 2 : 0);
  launch_ex(kernel, grid / CL * CL, 384, C::SMEM, pdl, CL, am, om, (const uint8_t*)wpacked.data_ptr<uint8_t>(),
            (const float*)gscale.data_ptr<float>(), (const int*)counts.data_ptr<int>(), ctr);
  C10_CUDA_CHECK(cudaGetLastError());
}

// part: 0 every tile; 1 / 2 the hybrid's tiles of more / at most 128 tokens (BN 256 / 128, CL 1; run 1 then 2);
// 3 every tile with 256-row CTA tiles (MB = 2, BN 128; CL 1, or 2: CTA pairs on adjacent slab pairs, token multicast).
void moe_gemm(torch::Tensor act, torch::Tensor out, torch::Tensor wpacked, torch::Tensor gscale, torch::Tensor counts,
              bool up, int64_t bn, int64_t grid, int64_t cl, bool pdl, int64_t part) {
  if (part == 0 && bn == 256 && cl == 1) { if (up) launch_gemm<256, 4, true, 1>(act, out, wpacked, gscale, counts, grid, pdl); else launch_gemm<256, 4, false, 1>(act, out, wpacked, gscale, counts, grid, pdl); return; }
  if (part == 0 && bn == 128 && cl == 1) { if (up) launch_gemm<128, 8, true, 1>(act, out, wpacked, gscale, counts, grid, pdl); else launch_gemm<128, 8, false, 1>(act, out, wpacked, gscale, counts, grid, pdl); return; }
  if (part == 0 && bn == 96 && cl == 1) { if (up) launch_gemm<96, 8, true, 1>(act, out, wpacked, gscale, counts, grid, pdl); else launch_gemm<96, 8, false, 1>(act, out, wpacked, gscale, counts, grid, pdl); return; }
  if (part == 0 && bn == 64 && cl == 1) { if (up) launch_gemm<64, 16, true, 1>(act, out, wpacked, gscale, counts, grid, pdl); else launch_gemm<64, 16, false, 1>(act, out, wpacked, gscale, counts, grid, pdl); return; }
  if (part == 1 && bn == 256 && cl == 1) { if (up) launch_gemm<256, 4, true, 1, 1>(act, out, wpacked, gscale, counts, grid, pdl); else launch_gemm<256, 4, false, 1, 1>(act, out, wpacked, gscale, counts, grid, pdl); return; }
  if (part == 2 && bn == 128 && cl == 1) { if (up) launch_gemm<128, 8, true, 1, 2>(act, out, wpacked, gscale, counts, grid, pdl); else launch_gemm<128, 8, false, 1, 2>(act, out, wpacked, gscale, counts, grid, pdl); return; }
  if (part == 3 && bn == 128 && cl == 1) { if (up) launch_gemm<128, 8, true, 1, 3>(act, out, wpacked, gscale, counts, grid, pdl); else launch_gemm<128, 4, false, 1, 3>(act, out, wpacked, gscale, counts, grid, pdl); return; }
  if (part == 3 && bn == 128 && cl == 2) { if (up) launch_gemm<128, 8, true, 2, 3>(act, out, wpacked, gscale, counts, grid, pdl); else launch_gemm<128, 4, false, 2, 3>(act, out, wpacked, gscale, counts, grid, pdl); return; }
  TORCH_CHECK(false, "moe_gemm: no config for bn ", bn);
}

// ------------------------------------------------------------------------------------------------
// The layer's elementwise kernels.
// ------------------------------------------------------------------------------------------------
constexpr int HID = 8192;
constexpr int QKV_N = 2304;  // q 0..1023, k 1024..1151, v 1152..1279, gate 1280..2303

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// Attention front, one warp per (token, head) for 16 q heads, 2 k heads and 2 v heads; lane i holds
// elements 2i and 2i+1 (one RoPE pair). q and k: RMSNorm (eps 1e-5), then the interleaved RoPE when
// inv_freq is given. q goes to FP8 E4M3 as is (the 5.473 factor is folded into the softmax scale); k / k_scale
// and v / v_scale go to FP8 at the token's cache row.
__global__ void qk_prep_kernel(const __nv_bfloat16* __restrict__ qkv, const int64_t* __restrict__ positions,
                               const int64_t* __restrict__ cache_loc, const float* __restrict__ k_scale,
                               const float* __restrict__ v_scale, const float* __restrict__ inv_freq, int T,
                               uint8_t* __restrict__ q8, uint8_t* __restrict__ k_cache, uint8_t* __restrict__ v_cache) {
  pdl_launch();  // the attention kernel may start its prologue (it waits for this kernel before reading)
  pdl_wait();    // qkv comes from the GEMM before (with set_pdl_dense)
  const int gw = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
  const int t = gw / 20, h = gw % 20;
  if (t >= T) return;
  const int col = h < 16 ? h * 64 : (h < 18 ? 1024 + (h - 16) * 64 : 1152 + (h - 18) * 64);
  float2 x = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(qkv + (size_t)t * QKV_N + col)[lane]);
  if (h < 18) {
    const float r = rsqrtf(warp_sum(x.x * x.x + x.y * x.y) / 64.0f + 1e-5f);
    x.x *= r;
    x.y *= r;
    if (inv_freq != nullptr) {
      const float ang = (float)positions[t] * inv_freq[lane];
      float sn, cs;
      sincosf(ang, &sn, &cs);
      x = make_float2(x.x * cs - x.y * sn, x.x * sn + x.y * cs);
    }
  }
  uint8_t* dst;
  if (h < 16) {
    dst = q8 + (size_t)t * 1024 + h * 64;
  } else {
    const float s = h < 18 ? *k_scale : *v_scale;
    x.x = x.x / s;
    x.y = x.y / s;
    dst = (h < 18 ? k_cache : v_cache) + ((size_t)cache_loc[t] * 2 + (h - (h < 18 ? 16 : 18))) * 64;
  }
  const __nv_fp8x2_storage_t v = __nv_cvt_float2_to_fp8x2(x, __NV_SATFINITE, __NV_E4M3);
  reinterpret_cast<__nv_fp8x2_storage_t*>(dst)[lane] = v;
}

// Gated output norm, one warp per (token, head): bf16(rmsnorm(attn) * sigmoid(gate)), eps 1e-5.
__global__ void o_gate_kernel(const __nv_bfloat16* __restrict__ attn, const __nv_bfloat16* __restrict__ qkv, int T,
                              __nv_bfloat16* __restrict__ out) {
  pdl_wait();  // the attention output (with set_pdl_dense)
  const int gw = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
  const int t = gw / 16, h = gw % 16;
  if (t >= T) return;
  const float2 x = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(attn + (size_t)t * 1024 + h * 64)[lane]);
  const float2 g =
      __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(qkv + (size_t)t * QKV_N + 1280 + h * 64)[lane]);
  const float r = rsqrtf(warp_sum(x.x * x.x + x.y * x.y) / 64.0f + 1e-5f);
  const float s0 = 1.0f / (1.0f + expf(-g.x)), s1 = 1.0f / (1.0f + expf(-g.y));
  reinterpret_cast<__nv_bfloat162*>(out + (size_t)t * 1024 + h * 64)[lane] =
      __floats2bfloat162_rn(x.x * r * s0, x.y * r * s1);
}

// Sum over a block of NT threads; red has NT / 32 floats. Ends with the result in every thread.
template <int NT>
__device__ __forceinline__ float block_sum(float v, float* red) {
  v = warp_sum(v);
  __syncthreads();
  if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = v;
  __syncthreads();
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < NT / 32; ++i) s += red[i];
  return s;
}

__device__ __forceinline__ void load_bf16x4(const __nv_bfloat16* p, float* f) {
  const uint2 u = *reinterpret_cast<const uint2*>(p);
  const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
  const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
  f[0] = lo.x; f[1] = lo.y; f[2] = hi.x; f[3] = hi.y;
}

__device__ __forceinline__ void store_bf16x4(__nv_bfloat16* p, const float* f) {
  uint2 u;
  *reinterpret_cast<__nv_bfloat162*>(&u.x) = __floats2bfloat162_rn(f[0], f[1]);
  *reinterpret_cast<__nv_bfloat162*>(&u.y) = __floats2bfloat162_rn(f[2], f[3]);
  *reinterpret_cast<uint2*>(p) = u;
}

// Residual boundary, one block of 256 threads per token, each 32 columns (8 runs of 4, 1024 apart).
//   b = branch (bf16), times (1 + bw) when bw is given; s_out = alpha * s_in + beta * b * rsqrt(mean(b^2) + 1e-8)
//   n_out = bf16(s_out * rsqrt(mean(s_out^2) + 1e-5) * (1 + nw))
//   s_out may be null (not stored); rb_out, if given, gets the branch's rsqrt factor (for ffn_boundary_kernel).
template <int NT>
__global__ void __launch_bounds__(NT) boundary_kernel(const float* __restrict__ s_in, const __nv_bfloat16* __restrict__ br,
                                                       const __nv_bfloat16* __restrict__ bw, const float* __restrict__ alpha,
                                                       const float* __restrict__ beta, const __nv_bfloat16* __restrict__ nw,
                                                       float* __restrict__ s_out, __nv_bfloat16* __restrict__ n_out,
                                                       float* __restrict__ rb_out, int* __restrict__ zero_buf, int zero_n) {
  constexpr int CH = HID / (4 * NT);  // runs of 4 columns per thread, 4 * NT apart
  __shared__ float red[NT / 32];
  const int t = blockIdx.x, tid = threadIdx.x;
  pdl_wait();  // br comes from the GEMM before (with set_pdl_dense)
  if (t == 0 && zero_buf != nullptr && tid < zero_n) zero_buf[tid] = 0;  // e.g. the routing counts (saves a memset node)
  const size_t row = (size_t)t * HID;
  float b[4 * CH], s[4 * CH];
  float ss = 0.f;
#pragma unroll
  for (int c = 0; c < CH; ++c) {
    const int col = c * 4 * NT + 4 * tid;
    load_bf16x4(br + row + col, b + 4 * c);
    if (bw != nullptr) {
      float w4[4];
      load_bf16x4(bw + col, w4);
#pragma unroll
      for (int k = 0; k < 4; ++k) b[4 * c + k] *= 1.0f + w4[k];
    }
    const float4 sv = *reinterpret_cast<const float4*>(s_in + row + col);
    s[4 * c] = sv.x; s[4 * c + 1] = sv.y; s[4 * c + 2] = sv.z; s[4 * c + 3] = sv.w;
#pragma unroll
    for (int k = 0; k < 4; ++k) ss += b[4 * c + k] * b[4 * c + k];
  }
  const float rb = rsqrtf(block_sum<NT>(ss, red) / HID + 1e-8f);
  if (rb_out != nullptr && tid == 0) rb_out[t] = rb;
  float ss2 = 0.f;
#pragma unroll
  for (int c = 0; c < CH; ++c) {
    const int col = c * 4 * NT + 4 * tid;
    const float4 al = *reinterpret_cast<const float4*>(alpha + col);
    const float4 be = *reinterpret_cast<const float4*>(beta + col);
    const float a4[4] = {al.x, al.y, al.z, al.w}, b4[4] = {be.x, be.y, be.z, be.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      s[4 * c + k] = fmaf(a4[k], s[4 * c + k], b4[k] * (b[4 * c + k] * rb));
      ss2 += s[4 * c + k] * s[4 * c + k];
    }
    if (s_out != nullptr)
      *reinterpret_cast<float4*>(s_out + row + col) = make_float4(s[4 * c], s[4 * c + 1], s[4 * c + 2], s[4 * c + 3]);
  }
  const float rs = rsqrtf(block_sum<NT>(ss2, red) / HID + 1e-5f);
#pragma unroll
  for (int c = 0; c < CH; ++c) {
    const int col = c * 4 * NT + 4 * tid;
    float w4[4], o[4];
    load_bf16x4(nw + col, w4);
#pragma unroll
    for (int k = 0; k < 4; ++k) o[k] = s[4 * c + k] * rs * (1.0f + w4[k]);
    store_bf16x4(n_out + row + col, o);
  }
}

// FFN boundary with the attention boundary's stream recomputed rather than stored and re-read:
//   s1 = alpha1 * s0 + beta1 * a * ra[t]   (exactly as boundary_kernel formed it)
//   b = f * (1 + fw); s2 = alpha2 * s1 + beta2 * b * rsqrt(mean(b^2) + 1e-8)
//   n_out = bf16(s2 * rsqrt(mean(s2^2) + 1e-5) * (1 + nw))
template <int NT>
__global__ void __launch_bounds__(NT) ffn_boundary_kernel(
    const float* __restrict__ s0, const __nv_bfloat16* __restrict__ a, const float* __restrict__ ra,
    const float* __restrict__ alpha1, const float* __restrict__ beta1, const __nv_bfloat16* __restrict__ f,
    const __nv_bfloat16* __restrict__ fw, const float* __restrict__ alpha2, const float* __restrict__ beta2,
    const __nv_bfloat16* __restrict__ nw, float* __restrict__ s_out, __nv_bfloat16* __restrict__ n_out) {
  constexpr int CH = HID / (4 * NT);
  __shared__ float red[NT / 32];
  const int t = blockIdx.x, tid = threadIdx.x;
  pdl_wait();  // f comes from the GEMM before (with set_pdl_dense)
  const size_t row = (size_t)t * HID;
  const float r1 = ra[t];
  float b[4 * CH], s[4 * CH];
  float ss = 0.f;
#pragma unroll
  for (int c = 0; c < CH; ++c) {
    const int col = c * 4 * NT + 4 * tid;
    float a4[4], w4[4];
    load_bf16x4(a + row + col, a4);
    const float4 sv = *reinterpret_cast<const float4*>(s0 + row + col);
    const float4 al = *reinterpret_cast<const float4*>(alpha1 + col);
    const float4 be = *reinterpret_cast<const float4*>(beta1 + col);
    const float sv4[4] = {sv.x, sv.y, sv.z, sv.w}, al4[4] = {al.x, al.y, al.z, al.w}, be4[4] = {be.x, be.y, be.z, be.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) s[4 * c + k] = fmaf(al4[k], sv4[k], be4[k] * (a4[k] * r1));
    load_bf16x4(f + row + col, b + 4 * c);
    load_bf16x4(fw + col, w4);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      b[4 * c + k] *= 1.0f + w4[k];
      ss += b[4 * c + k] * b[4 * c + k];
    }
  }
  const float rb = rsqrtf(block_sum<NT>(ss, red) / HID + 1e-8f);
  float ss2 = 0.f;
#pragma unroll
  for (int c = 0; c < CH; ++c) {
    const int col = c * 4 * NT + 4 * tid;
    const float4 al = *reinterpret_cast<const float4*>(alpha2 + col);
    const float4 be = *reinterpret_cast<const float4*>(beta2 + col);
    const float a4[4] = {al.x, al.y, al.z, al.w}, b4[4] = {be.x, be.y, be.z, be.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      s[4 * c + k] = fmaf(a4[k], s[4 * c + k], b4[k] * (b[4 * c + k] * rb));
      ss2 += s[4 * c + k] * s[4 * c + k];
    }
    *reinterpret_cast<float4*>(s_out + row + col) = make_float4(s[4 * c], s[4 * c + 1], s[4 * c + 2], s[4 * c + 3]);
  }
  const float rs = rsqrtf(block_sum<NT>(ss2, red) / HID + 1e-5f);
#pragma unroll
  for (int c = 0; c < CH; ++c) {
    const int col = c * 4 * NT + 4 * tid;
    float w4[4], o[4];
    load_bf16x4(nw + col, w4);
#pragma unroll
    for (int k = 0; k < 4; ++k) o[k] = s[4 * c + k] * rs * (1.0f + w4[k]);
    store_bf16x4(n_out + row + col, o);
  }
}

// The kernels that follow a cuBLAS GEMM (or FA3) launch with programmatic dependent launch when on: each waits
// (griddepcontrol.wait) before reading, so only the launch overlaps the kernel before.
static bool g_pdl_dense = false;
void set_pdl_dense(bool on) { g_pdl_dense = g_pdl_route = on; }
// Threads per row of the two boundary kernels (256: 32 values each; 512: 16, twice the loads in flight per SM).
static int g_boundary_threads = 256;
void set_boundary_threads(int64_t n) {
  TORCH_CHECK(n == 256 || n == 512, "set_boundary_threads: 256 or 512");
  g_boundary_threads = (int)n;
}

void qk_prep(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor k_scale,
             torch::Tensor v_scale, c10::optional<torch::Tensor> inv_freq, torch::Tensor q8, torch::Tensor k_cache,
             torch::Tensor v_cache) {
  const int T = qkv.size(0);
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const int warps = T * 20;
  (void)st;
  launch_ex(qk_prep_kernel, (warps + 7) / 8, 256, 0, g_pdl_dense, 1,
            reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()), (const int64_t*)positions.data_ptr<int64_t>(),
            (const int64_t*)cache_loc.data_ptr<int64_t>(), (const float*)k_scale.data_ptr<float>(),
            (const float*)v_scale.data_ptr<float>(), (const float*)(inv_freq.has_value() ? inv_freq->data_ptr<float>() : nullptr), T,
            reinterpret_cast<uint8_t*>(q8.data_ptr()), reinterpret_cast<uint8_t*>(k_cache.data_ptr()),
            reinterpret_cast<uint8_t*>(v_cache.data_ptr()));
}

void o_gate(torch::Tensor attn, torch::Tensor qkv, torch::Tensor out) {
  const int T = qkv.size(0);
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const int warps = T * 16;
  (void)st;
  launch_ex(o_gate_kernel, (warps + 7) / 8, 256, 0, g_pdl_dense, 1, reinterpret_cast<const __nv_bfloat16*>(attn.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()), T, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
}

void boundary(torch::Tensor s_in, torch::Tensor br, c10::optional<torch::Tensor> bw, torch::Tensor alpha,
              torch::Tensor beta, torch::Tensor nw, c10::optional<torch::Tensor> s_out, torch::Tensor n_out,
              c10::optional<torch::Tensor> rb_out, c10::optional<torch::Tensor> zero_buf) {
  const int T = s_in.size(0);
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  TORCH_CHECK(!zero_buf.has_value() || zero_buf->numel() <= 256, "boundary: zero_buf too large");
  (void)st;
  auto bk = g_boundary_threads == 512 ? boundary_kernel<512> : boundary_kernel<256>;
  launch_ex(bk, T, g_boundary_threads, 0, g_pdl_dense, 1,
            (const float*)s_in.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(br.data_ptr()),
            bw.has_value() ? reinterpret_cast<const __nv_bfloat16*>(bw->data_ptr()) : (const __nv_bfloat16*)nullptr,
            (const float*)alpha.data_ptr<float>(), (const float*)beta.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr()), s_out.has_value() ? s_out->data_ptr<float>() : (float*)nullptr,
            reinterpret_cast<__nv_bfloat16*>(n_out.data_ptr()), rb_out.has_value() ? rb_out->data_ptr<float>() : (float*)nullptr,
            zero_buf.has_value() ? zero_buf->data_ptr<int>() : (int*)nullptr, zero_buf.has_value() ? (int)zero_buf->numel() : 0);
}

void ffn_boundary(torch::Tensor s0, torch::Tensor a, torch::Tensor ra, torch::Tensor alpha1, torch::Tensor beta1,
                  torch::Tensor f, torch::Tensor fw, torch::Tensor alpha2, torch::Tensor beta2, torch::Tensor nw,
                  torch::Tensor s_out, torch::Tensor n_out) {
  const int T = s0.size(0);
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  auto bf = [](const torch::Tensor& x) { return reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()); };
  (void)st;
  auto fk = g_boundary_threads == 512 ? ffn_boundary_kernel<512> : ffn_boundary_kernel<256>;
  launch_ex(fk, T, g_boundary_threads, 0, g_pdl_dense, 1, (const float*)s0.data_ptr<float>(), bf(a),
            (const float*)ra.data_ptr<float>(), (const float*)alpha1.data_ptr<float>(), (const float*)beta1.data_ptr<float>(),
            bf(f), bf(fw), (const float*)alpha2.data_ptr<float>(), (const float*)beta2.data_ptr<float>(), bf(nw),
            s_out.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(n_out.data_ptr()));
}

// ------------------------------------------------------------------------------------------------
// Prefill attention on Hopper for this layer: 16 query heads of 64 sharing 2 KV heads, FP8 queries, a paged
// FP8 cache, causal, optional sliding window. The output goes straight through the gated output norm:
// out[t, h*64 + d] = bf16(rmsnorm(attn[t, h, :])[d] * sigmoid(gate[t, h*64 + d])).
//
// A work item is (request b, KV head g, a block of 16 queries, a chunk of the keys). Its 128 rows are the
// 16 queries x the 8 query heads of KV head g; consumer warpgroup w owns queries 8w..8w+7 of the block, with
// row r = 8 * head + query (so a thread's two accumulator rows, g and g+8, are one query: one causal limit).
// The producer warpgroup gathers each 128-key tile of K (FP8, its final layout) and V (FP8, staged) with
// cp.async, converts V to BF16, and hands the tile over. Consumers: S = Q K^T (FP8 wgmma), online softmax in
// registers, P to BF16 in the A registers, O += P V (BF16 wgmma, V MN-major).
// ------------------------------------------------------------------------------------------------
namespace attn {

// An item's rows: NW consumer warpgroups x 64 rows (8 queries x 8 heads each), so 8 * NW queries per item.
constexpr int KT = 128;        // keys per tile
constexpr int K_BYTES = KT * 64;             // FP8 K tile
constexpr int VRAW_BYTES = KT * 64;          // FP8 V tile as loaded

// Shared memory per P x V precision. FP16: V converted to FP16 [key][64], MN-major (16 KB), 6 stages. FP8: V^T
// [64 dims + the row-sum ones row and its zero padding][128 keys] (9 KB), so 8 stages fit: stage and phase are a
// mask and a shift (no division in the loop) and the producer runs 6 tiles ahead.
template <int F8, int NW = 2>
struct Lay {
  static constexpr int STAGES = F8 ? 8 : 6;  // the producer runs STAGES - 2 tiles ahead (see the producer loop)
  static constexpr int V_BYTES = F8 ? 72 * 128 : KT * 128;
  static constexpr int Q_BYTES = NW * 64 * 64;  // FP8 Q: NW warpgroups x 64 rows x 64 B
  static constexpr int OFF_Q = 0;
  static constexpr int OFF_K = OFF_Q + Q_BYTES;
  static constexpr int OFF_V = OFF_K + STAGES * K_BYTES;
  static constexpr int OFF_VRAW = OFF_V + STAGES * V_BYTES;
  static constexpr int OFF_BAR = OFF_VRAW + STAGES * VRAW_BYTES;
  static constexpr int OFF_SCRATCH = OFF_BAR + 4 * STAGES * 8;  // 8 bytes per warp
  static constexpr int SMEM = OFF_SCRATCH + 12 * 8;
  static_assert(OFF_V % 1024 == 0 && V_BYTES % 1024 == 0, "V tiles need 1024-byte alignment");
};
constexpr int SMEM = Lay<0>::SMEM > Lay<1, 3>::SMEM ? Lay<0>::SMEM : Lay<1, 3>::SMEM;

struct Params {
  const uint8_t* q8;         // [T, 16, 64] FP8
  const uint8_t* k_cache;    // [rows, 2, 64] FP8 (rows = pages * page_size)
  const uint8_t* v_cache;
  const int* page_table;     // [B, max_pages]
  const int* seq_lens;       // [B] cached tokens before the block
  const float* k_scale;      // []
  const float* v_scale;      // []
  const __nv_bfloat16* qkv;  // [T, 2304]: the gate is columns 1280..2303
  __nv_bfloat16* out;        // [T, 1024]
  float* part_o;             // [items, rows, 64] when split
  float* part_ml;            // [items, rows, 2] when split
  int B, L, page_size, max_pages, window, nqb, splits, chunk;
  int rows;                  // rows per item (64 per consumer warpgroup; 8 queries per 64 rows)
  float sm_scale_log2;       // softmax scale * log2(e), without k_scale
};

#ifdef MOE_SM90
// FP8 K-major operand, 64-byte rows with the 64-byte swizzle: 8-row groups 512 bytes apart.
__device__ __forceinline__ uint64_t desc_k64(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
// BF16 MN-major operand, 128-byte rows (64 values) with the 128-byte swizzle: 8-row (K) groups 1024 bytes apart.
__device__ __forceinline__ uint64_t desc_mn128(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)(1024 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) |
         ((uint64_t)1 << 62);
}

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }

__device__ __forceinline__ uint32_t pack_f16(float lo, float hi) {
  const __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&h);
}

// S (64 x 128 per warpgroup) = Q (smem, FP8) x K^T (smem, FP8), k = 64 in two k32 steps.
__device__ __forceinline__ void mma_qk(float (&s)[64], uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1;\n}\n"
               : "+f"(s[0]), "+f"(s[1]), "+f"(s[2]), "+f"(s[3]), "+f"(s[4]), "+f"(s[5]), "+f"(s[6]), "+f"(s[7]), "+f"(s[8]), "+f"(s[9]), "+f"(s[10]), "+f"(s[11]), "+f"(s[12]), "+f"(s[13]), "+f"(s[14]), "+f"(s[15]), "+f"(s[16]), "+f"(s[17]), "+f"(s[18]), "+f"(s[19]), "+f"(s[20]), "+f"(s[21]), "+f"(s[22]), "+f"(s[23]), "+f"(s[24]), "+f"(s[25]), "+f"(s[26]), "+f"(s[27]), "+f"(s[28]), "+f"(s[29]), "+f"(s[30]), "+f"(s[31]), "+f"(s[32]), "+f"(s[33]), "+f"(s[34]), "+f"(s[35]), "+f"(s[36]), "+f"(s[37]), "+f"(s[38]), "+f"(s[39]), "+f"(s[40]), "+f"(s[41]), "+f"(s[42]), "+f"(s[43]), "+f"(s[44]), "+f"(s[45]), "+f"(s[46]), "+f"(s[47]), "+f"(s[48]), "+f"(s[49]), "+f"(s[50]), "+f"(s[51]), "+f"(s[52]), "+f"(s[53]), "+f"(s[54]), "+f"(s[55]), "+f"(s[56]), "+f"(s[57]), "+f"(s[58]), "+f"(s[59]), "+f"(s[60]), "+f"(s[61]), "+f"(s[62]), "+f"(s[63])
               : "l"(da + 0), "l"(db + 0), "r"(0));
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1;\n}\n"
               : "+f"(s[0]), "+f"(s[1]), "+f"(s[2]), "+f"(s[3]), "+f"(s[4]), "+f"(s[5]), "+f"(s[6]), "+f"(s[7]), "+f"(s[8]), "+f"(s[9]), "+f"(s[10]), "+f"(s[11]), "+f"(s[12]), "+f"(s[13]), "+f"(s[14]), "+f"(s[15]), "+f"(s[16]), "+f"(s[17]), "+f"(s[18]), "+f"(s[19]), "+f"(s[20]), "+f"(s[21]), "+f"(s[22]), "+f"(s[23]), "+f"(s[24]), "+f"(s[25]), "+f"(s[26]), "+f"(s[27]), "+f"(s[28]), "+f"(s[29]), "+f"(s[30]), "+f"(s[31]), "+f"(s[32]), "+f"(s[33]), "+f"(s[34]), "+f"(s[35]), "+f"(s[36]), "+f"(s[37]), "+f"(s[38]), "+f"(s[39]), "+f"(s[40]), "+f"(s[41]), "+f"(s[42]), "+f"(s[43]), "+f"(s[44]), "+f"(s[45]), "+f"(s[46]), "+f"(s[47]), "+f"(s[48]), "+f"(s[49]), "+f"(s[50]), "+f"(s[51]), "+f"(s[52]), "+f"(s[53]), "+f"(s[54]), "+f"(s[55]), "+f"(s[56]), "+f"(s[57]), "+f"(s[58]), "+f"(s[59]), "+f"(s[60]), "+f"(s[61]), "+f"(s[62]), "+f"(s[63])
               : "l"(da + 2), "l"(db + 2), "r"(1));
}
// O (64 x 64 per warpgroup) += P (registers, FP16) x V (smem, FP16 MN-major), one k16 step.
__device__ __forceinline__ void mma_pv(float (&o)[32], const uint32_t (&a)[4], uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 1;\n}\n"
               : "+f"(o[0]), "+f"(o[1]), "+f"(o[2]), "+f"(o[3]), "+f"(o[4]), "+f"(o[5]), "+f"(o[6]), "+f"(o[7]), "+f"(o[8]), "+f"(o[9]), "+f"(o[10]), "+f"(o[11]), "+f"(o[12]), "+f"(o[13]), "+f"(o[14]), "+f"(o[15]), "+f"(o[16]), "+f"(o[17]), "+f"(o[18]), "+f"(o[19]), "+f"(o[20]), "+f"(o[21]), "+f"(o[22]), "+f"(o[23]), "+f"(o[24]), "+f"(o[25]), "+f"(o[26]), "+f"(o[27]), "+f"(o[28]), "+f"(o[29]), "+f"(o[30]), "+f"(o[31])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
// O += P (registers, FP8) x V (smem, V^T FP8 K-major, 128-byte swizzle), one k32 step.
__device__ __forceinline__ void mma_pv8(float (&o)[32], const uint32_t (&a)[4], uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
               : "+f"(o[0]), "+f"(o[1]), "+f"(o[2]), "+f"(o[3]), "+f"(o[4]), "+f"(o[5]), "+f"(o[6]), "+f"(o[7]), "+f"(o[8]), "+f"(o[9]), "+f"(o[10]), "+f"(o[11]), "+f"(o[12]), "+f"(o[13]), "+f"(o[14]), "+f"(o[15]), "+f"(o[16]), "+f"(o[17]), "+f"(o[18]), "+f"(o[19]), "+f"(o[20]), "+f"(o[21]), "+f"(o[22]), "+f"(o[23]), "+f"(o[24]), "+f"(o[25]), "+f"(o[26]), "+f"(o[27]), "+f"(o[28]), "+f"(o[29]), "+f"(o[30]), "+f"(o[31])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
// O (64 x 72: the 64 dims and V^T's ones row, so column 64 accumulates the row sum of P) += P x V, one k32 step.
__device__ __forceinline__ void mma_pv8s(float (&o)[36], const uint32_t (&a)[4], uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%36, %37, %38, %39}, %40, p, 1, 1;\n}\n"
               : "+f"(o[0]), "+f"(o[1]), "+f"(o[2]), "+f"(o[3]), "+f"(o[4]), "+f"(o[5]), "+f"(o[6]), "+f"(o[7]), "+f"(o[8]), "+f"(o[9]), "+f"(o[10]), "+f"(o[11]), "+f"(o[12]), "+f"(o[13]), "+f"(o[14]), "+f"(o[15]), "+f"(o[16]), "+f"(o[17]), "+f"(o[18]), "+f"(o[19]), "+f"(o[20]), "+f"(o[21]), "+f"(o[22]), "+f"(o[23]), "+f"(o[24]), "+f"(o[25]), "+f"(o[26]), "+f"(o[27]), "+f"(o[28]), "+f"(o[29]), "+f"(o[30]), "+f"(o[31]), "+f"(o[32]), "+f"(o[33]), "+f"(o[34]), "+f"(o[35])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
// Four FP32 values -> E4M3 bytes (a lowest), rounded to nearest, saturating.
__device__ __forceinline__ uint32_t pack_e4m3x4(float a, float b, float c, float d) {
  uint32_t r;
  asm("{\n.reg .b16 lo, hi;\ncvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\ncvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
      "mov.b32 %0, {lo, hi};\n}"
      : "=r"(r)
      : "f"(a), "f"(b), "f"(c), "f"(d));
  return r;
}

__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

// Register pins: wgmma reads A registers and writes accumulators asynchronously; these keep the compiler from
// moving other accesses to them across a wgmma wait.
template <int N>
__device__ __forceinline__ void pin(float* r) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i])::"memory");
}
template <int N>
__device__ __forceinline__ void pin(uint32_t* r) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(r[i])::"memory");
}

// 2^x for x <= 0 on the FMA pipe: n = round(x) with the 1.5 * 2^23 constant, 2^(x - n) by a quadratic
// (max relative error 1.8e-3, under BF16's rounding of P), n added to the exponent. Clamped at -125.
__device__ __forceinline__ float ex2_fma(float x) {
  x = fmaxf(x, -125.0f);
  const float t = x + 12582912.0f;
  const float f = x - (t - 12582912.0f);
  const float q = fmaf(fmaf(0.23783101762037406f, f, 0.7034000195498974f), f, 1.0005139580177635f);
  return __int_as_float(__float_as_int(q) + (__float_as_int(t) << 23));
}

// PIPE 0: per tile QK, softmax, PV in turn. PIPE 1: QK of the next tile and PV of the previous one run on the
// tensor cores while the softmax of this one runs. POLY: exps on the FMA pipe, 0 none, 1 a quarter, 2 3/8, 3 1/8,
// 4 3/16.
// F8: P x V in FP8 (as FA3's FP8 path, SGLang's): the producer transposes V to V^T (FP8 wgmma takes K-major B
// only), with the keys of each 32-key block in the order P's accumulator registers hold them, so P packs into
// A fragments in place: logical key 16k + 4t + i is physical key 16k + 2t + (i & 1) + 8 (i >> 1).
// RS (with F8): the row sums of P come from the P x V wgmma (N = 72 with a ones row in V^T) instead of an FADD per
// score; the sum is then rescaled with O for free.
template <int PIPE, int POLY, int LAZY = 0, int F8 = 0, int RS = 0, int NW = 2>
__global__ void __launch_bounds__(128 * (NW + 1), 1) attn_kernel(const __grid_constant__ Params p) {
  using L = Lay<F8, NW>;
  constexpr int ROWS = 64 * NW, QB = 8 * NW;
  constexpr int STAGES = L::STAGES, V_BYTES = L::V_BYTES;
  constexpr int OFF_Q = L::OFF_Q, OFF_K = L::OFF_K, OFF_V = L::OFF_V, OFF_VRAW = L::OFF_VRAW, OFF_BAR = L::OFF_BAR,
                OFF_SCRATCH = L::OFF_SCRATCH;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + OFF_BAR);  // K and V of a stage ready (1 arrival)
  uint64_t* empty = full + STAGES;                                // consumers done with a stage (8 warps)
  const int wg = threadIdx.x / 128;

  // The item: longest key ranges first (query blocks in descending order).
  const int item = blockIdx.x;
  const int sp = item % p.splits;
  const int rest = item / p.splits;
  const int qb = p.nqb - 1 - rest % p.nqb;
  const int g = (rest / p.nqb) % 2;
  const int b = rest / p.nqb / 2;
  const int seq = p.seq_lens[b];
  const int q0 = qb * QB;
  const int qn = min(QB, p.L - q0);  // queries in this block
  // Keys any row of the block sees: [lo, hi).
  const int hi = seq + q0 + qn;
  const int lo = p.window ? max(0, seq + q0 - (p.window - 1)) : 0;
  const int klo = lo + sp * p.chunk, khi = min(hi, klo + p.chunk);
  const int ntiles = khi > klo ? (khi - klo + KT - 1) / KT : 0;

  if (threadIdx.x == 0) {
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(&full[s], 1);
      mbar_init(&empty[s], 4 * NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  pdl_wait();  // q8 and the new cache rows come from the kernel before (with programmatic dependent launch)
  // Q: 128 rows x 64 B with the 64-byte swizzle; row r of warpgroup w is head 8g + r / 8, query q0 + 8w + r % 8.
  for (int i = threadIdx.x; i < ROWS * 4; i += blockDim.x) {
    const int row = i / 4, c = i % 4, w = row / 64, r = row % 64;
    const int q = q0 + 8 * w + r % 8;
    const int h = 8 * g + r / 8;
    const bool valid = q < p.L;
    const uint8_t* src = p.q8 + ((size_t)(b * p.L + (valid ? q : 0)) * 16 + h) * 64 + c * 16;
    cp_async16(smem_u32(smem + OFF_Q + row * 64 + ((c ^ ((row >> 1) & 3)) << 4)), src, valid);
  }
  cp_async_commit();
  cp_async_wait<0>();
  fence_async_smem();
  __syncthreads();

  if (wg == 0) {
    // Register split (the per-CTA pool needs (168 - dec) * 128 >= (inc - 168) * 256): FP16 P 40 / 232; with F8 the
    // producer's V transpose needs more and the consumers' P fragments are half the size: 56 / 224.
    // NW = 3 (512 threads, 128 registers each at launch): producer 56, consumers 152 (72 * 128 >= 24 * 384).
    if constexpr (PIPE == 1 && NW == 3) setmaxnreg_dec<56>();
    if constexpr (PIPE == 1 && NW == 2 && F8) setmaxnreg_dec<56>();
    if constexpr (PIPE == 1 && NW == 2 && !F8) setmaxnreg_dec<40>();
    // Thread k gathers 16-byte chunk ch = k % 4 of keys k / 4 + 32 i (i < 4) of each tile, K to its swizzled place, V
    // to staging: the four threads of a key read its 64-byte K and V rows as one contiguous segment each, so a warp
    // instruction fetches 8 whole rows. (One thread per key made each 16-byte piece its own half-sector request:
    // ~1,000 requests per tile, and the gathers request-bound at ~3,000+ clk per tile.)
    const int k = threadIdx.x;
    const int ch = k & 3, kq = k >> 2;
    const int* table = p.page_table + (size_t)b * p.max_pages;
    // Cache row of a key of a tile (the page-table reads are issued one tile ahead, so the gathers never wait on
    // them: tiles are issued in order).
    auto row_of = [&](int tile, int kk) {
      const int key = klo + tile * KT + kk;
      if (tile >= ntiles || key >= khi) return 0;
      return p.page_size == 1 ? table[key] : table[key / p.page_size] * p.page_size + key % p.page_size;
    };
    int next_row[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) next_row[i] = row_of(0, kq + 32 * i);
    if constexpr (RS) {
      static_assert(F8, "RS needs the FP8 V^T layout");
      for (int i = k; i < STAGES * 8 * 32; i += 128) {  // 4-byte words of rows 64..71 of each stage
        const int stg = i / 256, r = (i / 32) % 8, wd = i % 32;
        *reinterpret_cast<uint32_t*>(smem + OFF_V + stg * V_BYTES + (64 + r) * 128 + 4 * wd) = r == 0 ? 0x38383838u : 0u;
      }
    }
    auto issue = [&](int tile) {
      const int st = tile % STAGES;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int kk = kq + 32 * i;
        const bool valid = klo + tile * KT + kk < khi;
        const int row = next_row[i];
        next_row[i] = row_of(tile + 1, kk);
        const size_t src = ((size_t)row * 2 + g) * 64 + ch * 16;
        cp_async16(smem_u32(smem + OFF_K + st * K_BYTES + kk * 64 + ((ch ^ ((kk >> 1) & 3)) << 4)), p.k_cache + src, valid);
        cp_async16(smem_u32(smem + OFF_VRAW + st * VRAW_BYTES + kk * 64 + ((F8 ? ch ^ ((kk >> 1) & 3) : ch) << 4)),
                   p.v_cache + src, valid);
      }
    };
    // Prime: tiles 0 .. STAGES-3 in flight. In the loop, iteration t refills the stage of tile t - 2 with tile
    // t + STAGES - 2: the pipelined consumers release a tile only once they hold the next one (QK of t + 1 runs
    // with PV of t), so waiting for tile t - 1 here, before tile t is ready, would deadlock.
    for (int t = 0; t < STAGES - 2; ++t) {
      if (t < ntiles) issue(t);
      cp_async_commit();
    }
    for (int t = 0; t < ntiles; ++t) {
      const int st = t % STAGES;
      if (t + STAGES - 2 < ntiles) {
        const int t2 = t + STAGES - 2;
        if (t2 >= STAGES) mbar_wait(&empty[t2 % STAGES], ((t2 / STAGES) & 1) ^ 1);  // tile t - 2 released
        issue(t2);
      }
      cp_async_commit();
      cp_async_wait<STAGES - 2>();  // tile t's group has landed (this thread's copies)
      named_barrier(1, 128);        // ... and every producer thread's
      if constexpr (F8) {
        // V^T: FP8 [64 d][128 logical keys], 128-byte swizzle. ldmatrix.trans on the 16-bit view of the staged rows:
        // matrices A (keys 16H .. 16H+7) and B (16H+8 ..) of a 16-byte d chunk give each thread (jq = lane / 4,
        // wq = lane % 4) bytes of keys 16H + 2wq, +1 (A) and 16H + 8 + 2wq, +1 (B) at dims 16c + 2jq, +1: exactly the
        // logical keys 16H + 4wq .. +3 of the P packing, so one PRMT per V^T word. Warp j covers 16-key halves 2j and
        // 2j+1; lanes 16..31 build the odd row first, which spreads each store over all 32 banks.
        const int lane = k & 31, wj = k >> 5;
        const int jq = lane >> 2, wq = lane & 3, sw = jq >> 2;
        const uint32_t sel_a = sw ? 0x7531u : 0x6420u, sel_b = sw ? 0x6420u : 0x7531u;
        const int mi = lane >> 3, rkey = 16 * (2 * wj + (mi >> 1)) + 8 * (mi & 1) + (lane & 7);
        const uint32_t vr = smem_u32(smem + OFF_VRAW + st * VRAW_BYTES + rkey * 64);
        uint8_t* vt = smem + OFF_V + st * V_BYTES;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          uint32_t r[4];
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                       : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                       : "r"(vr + ((c ^ ((rkey >> 1) & 3)) << 4)));
          const int d0 = 16 * c + 2 * jq + sw, d1 = 16 * c + 2 * jq + (sw ^ 1);
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int H = 2 * wj + hh;
            *reinterpret_cast<uint32_t*>(vt + d0 * 128 + ((H ^ (d0 & 7)) << 4) + 4 * wq) =
                __byte_perm(r[2 * hh], r[2 * hh + 1], sel_a);
            *reinterpret_cast<uint32_t*>(vt + d1 * 128 + ((H ^ (d1 & 7)) << 4) + 4 * wq) =
                __byte_perm(r[2 * hh], r[2 * hh + 1], sel_b);
          }
        }
      } else {
      // V: FP8 [key][64] -> FP16 [key][64] in the MN-major 128-byte swizzle; thread k converts key k. Every E4M3
      // value is exact in FP16, and the conversion is one instruction per pair.
      {
        const uint8_t* vr = smem + OFF_VRAW + st * VRAW_BYTES + k * 64;
        uint8_t* vb = smem + OFF_V + st * V_BYTES + k * 128;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const uint4 raw = *reinterpret_cast<const uint4*>(vr + c * 16);
          const uint32_t w4[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            uint4 o;
            uint32_t* ou = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const uint32_t bytes = w4[2 * h + j / 2] >> (16 * (j % 2));
              const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((uint16_t)(bytes & 0xFFFF), __NV_E4M3);
              ou[j] = (uint32_t)hr.x | ((uint32_t)hr.y << 16);
            }
            const int chunk = 2 * c + h;  // 8 dims (16 B) of FP16
            *reinterpret_cast<uint4*>(vb + ((chunk ^ (k & 7)) << 4)) = o;
          }
        }
      }
      }
      fence_async_smem();
      named_barrier(1, 128);
      if (k == 0) mbar_arrive(&full[st]);
    }
    return;
  }

  if constexpr (PIPE == 1 && NW == 3) setmaxnreg_inc<152>();
  if constexpr (PIPE == 1 && NW == 2 && F8) setmaxnreg_inc<224>();
  if constexpr (PIPE == 1 && NW == 2 && !F8) setmaxnreg_inc<232>();
  const int w = wg - 1, warp = (threadIdx.x / 32) % 4, lane = threadIdx.x % 32, gq = lane / 4, t4 = lane % 4;
  // This thread's rows: heads 8g + 2*warp (+1), query q0 + 8w + gq.
  const int qi = q0 + 8 * w + gq;
  const int qpos = seq + qi;  // absolute position
  const float kscale = *p.k_scale;
  const float sl2 = p.sm_scale_log2 * kscale;
  constexpr int NO = RS ? 36 : 32;  // O accumulator registers (RS: + the row-sum column block)
  float o[NO];
#pragma unroll
  for (int i = 0; i < NO; ++i) o[i] = 0.f;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;  // rows g (head 2*warp) and g+8 (head 2*warp+1)
  const uint64_t dq = desc_k64(smem_u32(smem + OFF_Q + w * 64 * 64));
  static_assert(!(F8 && PIPE == 0), "FP8 P x V is in the pipelined path only");
  if constexpr (PIPE == 0) {
  for (int t = 0; t < ntiles; ++t) {
    const int st = t % STAGES;
    mbar_wait(&full[st], (t / STAGES) & 1);
    float s[64];
    const uint32_t kb = smem_u32(smem + OFF_K + st * K_BYTES);
    wg_fence();
    mma_qk(s, dq, desc_k64(kb));
    wg_commit();
    wg_wait<0>();
    // Mask keys outside [max(lo, qpos - window + 1), qpos].
    const int j0 = klo + t * KT;
    const int jmax = qpos;
    const int jmin = p.window ? qpos - (p.window - 1) : 0;
    const bool need_mask = (j0 + KT - 1 > jmax) || (j0 < jmin) || (j0 + KT > khi);
    if (need_mask) {
#pragma unroll
      for (int i = 0; i < 16; ++i)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const int j = j0 + 8 * i + 2 * t4 + c;
          const bool ok = j <= jmax && j >= jmin && j < khi;
          if (!ok) { s[4 * i + c] = -INFINITY; s[4 * i + 2 + c] = -INFINITY; }
        }
    }
    float mx0 = m0, mx1 = m1;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      mx0 = fmaxf(mx0, fmaxf(s[4 * i], s[4 * i + 1]));
      mx1 = fmaxf(mx1, fmaxf(s[4 * i + 2], s[4 * i + 3]));
    }
#pragma unroll
    for (int off = 1; off < 4; off <<= 1) {
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, off));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, off));
    }
    // Rows with nothing visible yet keep max -inf; use 0 as the offset so exp2(-inf - 0) = 0.
    const float b0 = mx0 == -INFINITY ? 0.f : mx0 * sl2, b1 = mx1 == -INFINITY ? 0.f : mx1 * sl2;
    const float a0 = m0 == -INFINITY ? 0.f : ex2(m0 * sl2 - b0), a1 = m1 == -INFINITY ? 0.f : ex2(m1 * sl2 - b1);
    m0 = mx0;
    m1 = mx1;
    float sum0 = 0.f, sum1 = 0.f;
    uint32_t pa[8][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float p0 = ex2(fmaf(s[4 * i], sl2, -b0)), p1 = ex2(fmaf(s[4 * i + 1], sl2, -b0));
      const float p2 = ex2(fmaf(s[4 * i + 2], sl2, -b1)), p3 = ex2(fmaf(s[4 * i + 3], sl2, -b1));
      sum0 += p0 + p1;
      sum1 += p2 + p3;
      // k16 slice i/2: chunk i even -> registers 0 (row g) and 1 (row g+8); odd -> 2 and 3.
      pa[i / 2][(i % 2) * 2] = pack_f16(p0, p1);
      pa[i / 2][(i % 2) * 2 + 1] = pack_f16(p2, p3);
    }
    l0 = l0 * a0 + sum0;
    l1 = l1 * a1 + sum1;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      o[4 * i] *= a0;
      o[4 * i + 1] *= a0;
      o[4 * i + 2] *= a1;
      o[4 * i + 3] *= a1;
    }
    const uint32_t vb = smem_u32(smem + OFF_V + st * V_BYTES);
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) mma_pv(o, pa[kk], desc_mn128(vb + kk * 2048));
    wg_commit();
    wg_wait<0>();
    if (lane == 0) mbar_arrive(&empty[st]);
  }
  } else {
    // FA3's order: QK of tile t+1 is issued, O rescaled, PV of tile t issued; the softmax of tile t+1 then runs
    // on the CUDA cores while PV(t) runs on the tensor cores, and P(t+1) is converted once PV(t) is done.
    float sc[64];
    uint32_t pa[F8 ? 4 : 8][4];  // P as A fragments: 8 k16 slices (FP16) or 4 k32 slices (FP8)
    float a0 = 1.f, a1 = 1.f;  // O's rescale for the tile about to be multiplied in
    // Stage 0's K and V descriptors; a stage's are these plus its byte offset / 16 (the start-address field is the
    // low 14 bits and shared memory is under 256 KB, so nothing carries into the other fields).
    const uint64_t dk0 = desc_k64(smem_u32(smem + OFF_K));
    const uint64_t dv0 = F8 ? desc_k128(smem_u32(smem + OFF_V)) : desc_mn128(smem_u32(smem + OFF_V));
    auto issue_pv = [&](int t) {
      const uint64_t dv = dv0 + (uint64_t)((t % STAGES) * (V_BYTES >> 4));
      if constexpr (F8 && RS) {
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) mma_pv8s(o, pa[kk], dv + 2 * kk);  // + 32 bytes along the keys
      } else if constexpr (F8) {
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) mma_pv8(*reinterpret_cast<float(*)[32]>(o), pa[kk], dv + 2 * kk);
      } else {
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) mma_pv(*reinterpret_cast<float(*)[32]>(o), pa[kk], dv + 128 * kk);  // + 2048 B
      }
    };
    auto softmax = [&](int t) {  // on sc (tile t's scores): masks, new maxima, exps in place, row sums, a0/a1
      const int j0 = klo + t * KT;
      const int jmax = qpos;
      const int jmin = p.window ? qpos - (p.window - 1) : 0;
      if ((j0 + KT - 1 > jmax) || (j0 < jmin) || (j0 + KT > khi)) {
#pragma unroll
        for (int i = 0; i < 16; ++i)
#pragma unroll
          for (int c = 0; c < 2; ++c) {
            const int j = j0 + 8 * i + 2 * t4 + c;
            if (!(j <= jmax && j >= jmin && j < khi)) { sc[4 * i + c] = -INFINITY; sc[4 * i + 2 + c] = -INFINITY; }
          }
      }
      float mx0 = m0, mx1 = m1;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        mx0 = fmaxf(mx0, fmaxf(sc[4 * i], sc[4 * i + 1]));
        mx1 = fmaxf(mx1, fmaxf(sc[4 * i + 2], sc[4 * i + 3]));
      }
#pragma unroll
      for (int off = 1; off < 4; off <<= 1) {
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, off));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, off));
      }
      // FP8 P (as FA3): P = 2^(x - max + 8) spans [0, 256], so the small probabilities of a long, diffuse row stay
      // above E4M3's underflow; the lazy threshold then stays under 0.75 so P <= 2^8.75 < 448. FP16 P needs no
      // offset and takes a threshold of 8 (P <= 256).
      constexpr float OFF = F8 ? 8.0f : 0.0f, LAZY_T = F8 ? 0.75f : 8.0f;
      if constexpr (LAZY) {
        // Keep the running max unless the new one is more than LAZY_T above it (in exp2 units): O and l need no
        // rescale for this tile.
        if (m0 != -INFINITY && (mx0 - m0) * sl2 <= LAZY_T) mx0 = m0;
        if (m1 != -INFINITY && (mx1 - m1) * sl2 <= LAZY_T) mx1 = m1;
      }
      const float b0 = mx0 == -INFINITY ? 0.f : mx0 * sl2, b1 = mx1 == -INFINITY ? 0.f : mx1 * sl2;
      a0 = m0 == -INFINITY ? 0.f : (m0 == mx0 ? 1.f : ex2(m0 * sl2 - b0));
      a1 = m1 == -INFINITY ? 0.f : (m1 == mx1 ? 1.f : ex2(m1 * sl2 - b1));
      m0 = mx0;
      m1 = mx1;
      const float c0 = b0 - OFF, c1 = b1 - OFF;  // P's exponent offsets (O and l both carry the 2^OFF)
      float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const bool fma_pipe = POLY == 2   ? ((i % 8) == 0 || (i % 8) == 3 || (i % 8) == 6)
                              : POLY == 1 ? (i % 4) == 0
                              : POLY == 3 ? (i % 8) == 0
                              : POLY == 4 ? (i == 0 || i == 5 || i == 10)
                                          : false;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const float x0 = fmaf(sc[4 * i + c], sl2, -c0), x1 = fmaf(sc[4 * i + 2 + c], sl2, -c1);
          sc[4 * i + c] = fma_pipe ? ex2_fma(x0) : ex2(x0);
          sc[4 * i + 2 + c] = fma_pipe ? ex2_fma(x1) : ex2(x1);
          if constexpr (!RS) {
            sum0 += sc[4 * i + c];
            sum1 += sc[4 * i + 2 + c];
          }
        }
      }
      if constexpr (!RS) {  // with RS the sums accumulate (and rescale) in O's column 64
        l0 = l0 * a0 + sum0;
        l1 = l1 * a1 + sum1;
      }
    };
    auto convert = [&]() {
      if constexpr (F8) {
        // k32 slice q: rows g / g+8 at logical keys 4t..4t+3 (physical 2t, 2t+1 of n8 blocks 4q and 4q+1) and
        // 16+4t.. (blocks 4q+2, 4q+3).
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float* s = sc + 16 * q;
          pa[q][0] = pack_e4m3x4(s[0], s[1], s[4], s[5]);
          pa[q][1] = pack_e4m3x4(s[2], s[3], s[6], s[7]);
          pa[q][2] = pack_e4m3x4(s[8], s[9], s[12], s[13]);
          pa[q][3] = pack_e4m3x4(s[10], s[11], s[14], s[15]);
        }
      } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          pa[i / 2][(i % 2) * 2] = pack_f16(sc[4 * i], sc[4 * i + 1]);
          pa[i / 2][(i % 2) * 2 + 1] = pack_f16(sc[4 * i + 2], sc[4 * i + 3]);
        }
      }
    };
    if (ntiles > 0) {
      mbar_wait(&full[0], 0);
      wg_fence();
      mma_qk(sc, dq, dk0);
      wg_commit();
      wg_wait<0>();
      pin<64>(sc);
      softmax(0);
      convert();
      // Every round but the last: QK(t+1) and PV(t) in flight, softmax(t+1) while PV(t) runs.
      for (int t = 0; t + 1 < ntiles; ++t) {
        if (!LAZY || __any_sync(0xffffffffu, a0 != 1.f || a1 != 1.f)) {
#pragma unroll
          for (int i = 0; i < NO / 4; ++i) {
            o[4 * i] *= a0; o[4 * i + 1] *= a0; o[4 * i + 2] *= a1; o[4 * i + 3] *= a1;
          }
        }
        const int st1 = (t + 1) % STAGES;
        mbar_wait(&full[st1], ((t + 1) / STAGES) & 1);
        wg_fence();
        mma_qk(sc, dq, dk0 + (uint64_t)(st1 * (K_BYTES >> 4)));
        wg_commit();
        wg_fence();
        issue_pv(t);
        wg_commit();
        wg_wait<1>();  // QK(t+1), committed before PV(t), is done
        pin<64>(sc);
        softmax(t + 1);
        // A shared-memory store of the softmax's results keeps ptxas from hoisting the wait below above it.
        if (lane == 0) asm volatile("st.shared.v2.f32 [%0], {%1, %2};" ::"r"(smem_u32(smem + OFF_SCRATCH + 8 * (threadIdx.x / 32))), "f"(l0), "f"(l1) : "memory");
        wg_wait<0>();  // PV(t) is done: its stage and P's registers are free
        pin<NO>(o);
        pin<F8 ? 16 : 32>(&pa[0][0]);
        if (lane == 0) mbar_arrive(&empty[t % STAGES]);
        convert();
      }
      const int tl = ntiles - 1;
      if (!LAZY || __any_sync(0xffffffffu, a0 != 1.f || a1 != 1.f)) {
#pragma unroll
        for (int i = 0; i < NO / 4; ++i) {
          o[4 * i] *= a0; o[4 * i + 1] *= a0; o[4 * i + 2] *= a1; o[4 * i + 3] *= a1;
        }
      }
      wg_fence();
      issue_pv(tl);
      wg_commit();
      wg_wait<0>();
      pin<NO>(o);
      if (lane == 0) mbar_arrive(&empty[tl % STAGES]);
    }
  }
  if constexpr (RS) {  // column 64 (lane t = 0's o[32], o[34]) holds the row sums; the other lanes' are zeros
    l0 = o[32];
    l1 = o[34];
  }
  // Row sums across the 4 threads of a row.
#pragma unroll
  for (int off = 1; off < 4; off <<= 1) {
    l0 += __shfl_xor_sync(0xffffffffu, l0, off);
    l1 += __shfl_xor_sync(0xffffffffu, l1, off);
  }
  const int h0 = 8 * g + 2 * warp, h1 = h0 + 1;
  const bool qvalid = qi < p.L;
  if (p.splits > 1) {
    // Partial: unnormalized O, the row max (in log2 units) and the row sum.
    if (qvalid) {
      const size_t base = (size_t)item * ROWS;
      const int r0 = w * 64 + 16 * warp + gq, r1 = r0 + 8;
      float* po0 = p.part_o + (base + r0) * 64;
      float* po1 = p.part_o + (base + r1) * 64;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        *reinterpret_cast<float2*>(po0 + 8 * i + 2 * t4) = make_float2(o[4 * i], o[4 * i + 1]);
        *reinterpret_cast<float2*>(po1 + 8 * i + 2 * t4) = make_float2(o[4 * i + 2], o[4 * i + 3]);
      }
      if (t4 == 0) {
        p.part_ml[(base + r0) * 2] = m0 == -INFINITY ? -INFINITY : m0 * sl2;
        p.part_ml[(base + r0) * 2 + 1] = l0;
        p.part_ml[(base + r1) * 2] = m1 == -INFINITY ? -INFINITY : m1 * sl2;
        p.part_ml[(base + r1) * 2 + 1] = l1;
      }
    }
    return;
  }
  // Final: O / l * v_scale, then rmsnorm over the head's 64 values (the v_scale cancels in the norm except for
  // eps, so it is applied) and the gate.
  const float vs = *p.v_scale;
  const float i0 = l0 > 0.f ? vs / l0 : 0.f, i1 = l1 > 0.f ? vs / l1 : 0.f;
  float ss0 = 0.f, ss1 = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    o[4 * i] *= i0; o[4 * i + 1] *= i0; o[4 * i + 2] *= i1; o[4 * i + 3] *= i1;
    ss0 += o[4 * i] * o[4 * i] + o[4 * i + 1] * o[4 * i + 1];
    ss1 += o[4 * i + 2] * o[4 * i + 2] + o[4 * i + 3] * o[4 * i + 3];
  }
#pragma unroll
  for (int off = 1; off < 4; off <<= 1) {
    ss0 += __shfl_xor_sync(0xffffffffu, ss0, off);
    ss1 += __shfl_xor_sync(0xffffffffu, ss1, off);
  }
  if (!qvalid) return;
  const float r0 = rsqrtf(ss0 / 64.0f + 1e-5f), r1 = rsqrtf(ss1 / 64.0f + 1e-5f);
  const size_t tok = (size_t)b * p.L + qi;
  const __nv_bfloat16* gate = p.qkv + tok * 2304 + 1280;
  __nv_bfloat16* out = p.out + tok * 1024;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int d = 8 * i + 2 * t4;
    const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate + h0 * 64 + d));
    const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate + h1 * 64 + d));
    *reinterpret_cast<__nv_bfloat162*>(out + h0 * 64 + d) = __floats2bfloat162_rn(
        o[4 * i] * r0 / (1.0f + __expf(-g0.x)), o[4 * i + 1] * r0 / (1.0f + __expf(-g0.y)));
    *reinterpret_cast<__nv_bfloat162*>(out + h1 * 64 + d) = __floats2bfloat162_rn(
        o[4 * i + 2] * r1 / (1.0f + __expf(-g1.x)), o[4 * i + 3] * r1 / (1.0f + __expf(-g1.y)));
  }
}
#else
template <int PIPE, int POLY, int LAZY = 0, int F8 = 0, int RS = 0, int NW = 2>
__global__ void attn_kernel(const __grid_constant__ Params p) {}
#endif  // MOE_SM90

// Merge of the splits, one warp per (item group, row): out = gated rmsnorm(sum_s e^(m_s - m) O_s / sum_s e^(m_s - m) l_s).
__global__ void attn_merge_kernel(const __grid_constant__ Params p) {
  const int gw = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
  const int groups = p.B * 2 * p.nqb, ROWS = p.rows, QB = p.rows / 8;
  if (gw >= groups * ROWS) return;
  const int grp = gw / ROWS, row = gw % ROWS;
  const int qb = p.nqb - 1 - grp % p.nqb;
  const int g = (grp / p.nqb) % 2;
  const int b = grp / p.nqb / 2;
  const int w = row / 64, r = row % 64;
  const int qi = qb * QB + 8 * w + r % 8;
  if (qi >= p.L) return;
  // Row r of warpgroup w: warp r / 16, g' = r % 8, head 8g + 2*(r/16) + (r % 16) / 8.
  const int h = 8 * g + 2 * (r / 16) + (r % 16) / 8;
  float m = -INFINITY;
  for (int s = 0; s < p.splits; ++s) m = fmaxf(m, p.part_ml[((size_t)(grp * p.splits + s) * ROWS + row) * 2]);
  float l = 0.f, o0 = 0.f, o1 = 0.f;
  for (int s = 0; s < p.splits; ++s) {
    const size_t base = (size_t)(grp * p.splits + s) * ROWS + row;
    const float ms = p.part_ml[base * 2];
    if (ms == -INFINITY) continue;
    const float f = exp2f(ms - m);
    l += f * p.part_ml[base * 2 + 1];
    const float2 v = *reinterpret_cast<const float2*>(p.part_o + base * 64 + 2 * lane);
    o0 += f * v.x;
    o1 += f * v.y;
  }
  const float vs = *p.v_scale;
  const float inv = l > 0.f ? vs / l : 0.f;
  o0 *= inv;
  o1 *= inv;
  float ss = o0 * o0 + o1 * o1;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
  const float rr = rsqrtf(ss / 64.0f + 1e-5f);
  const size_t tok = (size_t)b * p.L + qi;
  const float2 gt = __bfloat1622float2(
      *reinterpret_cast<const __nv_bfloat162*>(p.qkv + tok * 2304 + 1280 + h * 64 + 2 * lane));
  *reinterpret_cast<__nv_bfloat162*>(p.out + tok * 1024 + h * 64 + 2 * lane) =
      __floats2bfloat162_rn(o0 * rr / (1.0f + __expf(-gt.x)), o1 * rr / (1.0f + __expf(-gt.y)));
}

}  // namespace attn

// Rows per work item of an attention version (64 per consumer warpgroup; 8 queries per 64 rows): split buffers and
// split counts depend on it.
int64_t attn_rows(int64_t version) { return version >= 11 && version <= 13 ? 192 : 128; }

void attn_prefill(torch::Tensor q8, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor page_table,
                  torch::Tensor seq_lens, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor qkv,
                  torch::Tensor out, c10::optional<torch::Tensor> part_o, c10::optional<torch::Tensor> part_ml,
                  int64_t B, int64_t L, int64_t page_size, int64_t window, int64_t splits, int64_t chunk,
                  double sm_scale, int64_t version, bool pdl) {
  TORCH_CHECK(at::cuda::getCurrentDeviceProperties()->major == 9, "attn_prefill needs sm_90a");
  attn::Params p;
  p.q8 = reinterpret_cast<const uint8_t*>(q8.data_ptr());
  p.k_cache = reinterpret_cast<const uint8_t*>(k_cache.data_ptr());
  p.v_cache = reinterpret_cast<const uint8_t*>(v_cache.data_ptr());
  p.page_table = page_table.data_ptr<int>();
  p.seq_lens = seq_lens.data_ptr<int>();
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.part_o = part_o.has_value() ? part_o->data_ptr<float>() : nullptr;
  p.part_ml = part_ml.has_value() ? part_ml->data_ptr<float>() : nullptr;
  p.B = (int)B;
  p.L = (int)L;
  p.page_size = (int)page_size;
  p.max_pages = (int)page_table.size(1);
  p.window = (int)window;

  p.splits = (int)splits;
  p.chunk = (int)chunk;
  p.sm_scale_log2 = (float)(sm_scale * 1.4426950408889634);
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  // version 0: simple; 1: pipelined, 3/8 of the exps on the FMA pipe; 2: pipelined, 1/4; 3: pipelined, none;
  // 4: pipelined, 1/4, lazy rescaling; 5: as 4 with P x V in FP8; 6: FP8 P x V, lazy, no FMA-pipe exps;
  // 7: as 5 with the row sums from the P x V wgmma; 8: as 7 with 1/8 of the exps on the FMA pipe (with the FADDs
  // gone the quarter makes it issue-bound: ~16 vs ~18 scores/clk/SM by the instruction count); 9: as 7, no FMA exps;
  // 10: as 7 with 3/16 (with the lazy rescale's FMULs mostly skipped at run time, 1/8 leaves it MUFU-bound);
  // 11 / 12 / 13: 7 / 8 / 10 with three consumer warpgroups (24 queries x 8 heads per item, 152 registers each):
  // a third warp per scheduler to hide the QK -> softmax -> convert latency, and a third less K/V gathered per score.
  struct V { void (*k)(const attn::Params); int nw, smem; };
  static const V kernels[14] = {
      {attn::attn_kernel<0, 0>, 2, attn::Lay<0>::SMEM}, {attn::attn_kernel<1, 2>, 2, attn::Lay<0>::SMEM},
      {attn::attn_kernel<1, 1>, 2, attn::Lay<0>::SMEM}, {attn::attn_kernel<1, 0>, 2, attn::Lay<0>::SMEM},
      {attn::attn_kernel<1, 1, 1>, 2, attn::Lay<0>::SMEM}, {attn::attn_kernel<1, 1, 1, 1>, 2, attn::Lay<1>::SMEM},
      {attn::attn_kernel<1, 0, 1, 1>, 2, attn::Lay<1>::SMEM}, {attn::attn_kernel<1, 1, 1, 1, 1>, 2, attn::Lay<1>::SMEM},
      {attn::attn_kernel<1, 3, 1, 1, 1>, 2, attn::Lay<1>::SMEM}, {attn::attn_kernel<1, 0, 1, 1, 1>, 2, attn::Lay<1>::SMEM},
      {attn::attn_kernel<1, 4, 1, 1, 1>, 2, attn::Lay<1>::SMEM},
      {attn::attn_kernel<1, 1, 1, 1, 1, 3>, 3, attn::Lay<1, 3>::SMEM},
      {attn::attn_kernel<1, 3, 1, 1, 1, 3>, 3, attn::Lay<1, 3>::SMEM},
      {attn::attn_kernel<1, 4, 1, 1, 1, 3>, 3, attn::Lay<1, 3>::SMEM}};
  TORCH_CHECK(version >= 0 && version < 14, "attn_prefill: bad version");
  static bool init = false;
  if (!init) {
    for (const V& v : kernels)
      C10_CUDA_CHECK(cudaFuncSetAttribute(v.k, cudaFuncAttributeMaxDynamicSharedMemorySize, v.smem));
    init = true;
  }
  const V& kv = kernels[version];
  p.rows = 64 * kv.nw;
  p.nqb = (int)((L + 8 * kv.nw - 1) / (8 * kv.nw));
  const int items = p.B * 2 * p.nqb * p.splits;
  launch_ex(kv.k, items, 128 * (kv.nw + 1), kv.smem, pdl, 1, p);
  C10_CUDA_CHECK(cudaGetLastError());
  if (p.splits > 1) {
    const int warps = p.B * 2 * p.nqb * p.rows;
    attn::attn_merge_kernel<<<(warps + 7) / 8, 256, 0, st>>>(p);
    C10_CUDA_CHECK(cudaGetLastError());
  }
}
'''
CPP_SRC = '\nvoid moe_route(torch::Tensor logits, int64_t hi_off, int64_t lo_off, torch::Tensor bias, torch::Tensor local_start,\n               torch::Tensor ids, torch::Tensor wts, torch::Tensor rank, torch::Tensor counts, bool zero);\nvoid qk_prep(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor k_scale,\n             torch::Tensor v_scale, c10::optional<torch::Tensor> inv_freq, torch::Tensor q8, torch::Tensor k_cache,\n             torch::Tensor v_cache);\nvoid o_gate(torch::Tensor attn, torch::Tensor qkv, torch::Tensor out);\nvoid boundary(torch::Tensor s_in, torch::Tensor br, c10::optional<torch::Tensor> bw, torch::Tensor alpha,\n              torch::Tensor beta, torch::Tensor nw, c10::optional<torch::Tensor> s_out, torch::Tensor n_out,\n              c10::optional<torch::Tensor> rb_out,\n              c10::optional<torch::Tensor> zero_buf);\nvoid ffn_boundary(torch::Tensor s0, torch::Tensor a, torch::Tensor ra, torch::Tensor alpha1, torch::Tensor beta1,\n                  torch::Tensor f, torch::Tensor fw, torch::Tensor alpha2, torch::Tensor beta2, torch::Tensor nw,\n                  torch::Tensor s_out, torch::Tensor n_out);\nvoid moe_scatter(torch::Tensor p, torch::Tensor w, torch::Tensor ids, torch::Tensor rank, torch::Tensor counts,\n                 torch::Tensor local_start, double eps, torch::Tensor xs, torch::Tensor pos, bool pdl);\nvoid moe_combine(torch::Tensor y, torch::Tensor pos, torch::Tensor wts, torch::Tensor w, double eps, torch::Tensor out,\n                 bool pdl);\nvoid dequant_probe(torch::Tensor packed, int64_t slab, torch::Tensor out);\nvoid moe_gemm(torch::Tensor act, torch::Tensor out, torch::Tensor wpacked, torch::Tensor gscale, torch::Tensor counts,\n              bool up, int64_t bn, int64_t grid, int64_t cl, bool pdl, int64_t part);\nvoid moe_set_timeline(c10::optional<torch::Tensor> buf, c10::optional<torch::Tensor> ktrace);\nvoid set_pdl_dense(bool on);\nint64_t attn_rows(int64_t version);\nvoid moe_set_flags(int64_t flags);\nvoid set_boundary_threads(int64_t n);\nvoid clock_probe(torch::Tensor out, int64_t interval_ns);\nint64_t lt_count(int64_t M, int64_t N, int64_t K, bool out_f32);\nstd::vector<int64_t> lt_describe(int64_t M, int64_t N, int64_t K, bool out_f32, int64_t idx);\nvoid lt_matmul(torch::Tensor a, torch::Tensor w, torch::Tensor out, int64_t idx);\nvoid attn_prefill(torch::Tensor q8, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor page_table,\n                  torch::Tensor seq_lens, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor qkv,\n                  torch::Tensor out, c10::optional<torch::Tensor> part_o, c10::optional<torch::Tensor> part_ml,\n                  int64_t B, int64_t L, int64_t page_size, int64_t window, int64_t splits, int64_t chunk,\n                  double sm_scale, int64_t version, bool pdl);\n// ------------------------------------------------------------------------------------------------\n// Dense GEMMs through cuBLASLt with an explicit algorithm (host code, compiled by the host compiler): out[M, N] = a[M, K] @ w[N, K]^T, BF16 inputs, FP32\n// accumulation, BF16 or FP32 output. A shape\'s candidate algorithms come from cuBLASLt\'s heuristic; one is\n// chosen by index (benchmarked offline, baked into the submission).\n// ------------------------------------------------------------------------------------------------\n#include <ATen/cuda/CUDAContext.h>\n#include <c10/cuda/CUDAException.h>\n#include <cublasLt.h>\n#include <algorithm>\n#include <map>\n#include <tuple>\n#include <vector>\n\nnamespace lt {\n\nstruct Plan {\n  cublasLtMatmulDesc_t op = nullptr;\n  cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;\n  std::vector<cublasLtMatmulHeuristicResult_t> algos;\n};\n\nstatic cublasLtHandle_t handle() {\n  static cublasLtHandle_t h = nullptr;\n  if (!h) TORCH_CHECK(cublasLtCreate(&h) == CUBLAS_STATUS_SUCCESS, "cublasLtCreate failed");\n  return h;\n}\n\nconstexpr size_t WORKSPACE = 64ull << 20;\n\nstatic void* workspace() {\n  static void* ws = nullptr;\n  if (!ws) C10_CUDA_CHECK(cudaMalloc(&ws, WORKSPACE));\n  return ws;\n}\n\n// Row-major D[M, N] = A[M, K] W[N, K]^T is column-major D^T[N, M] = W^T... : with column-major views\n// Wc = [K, N], Ac = [K, M], Dc = [N, M]: Dc = Wc^T Ac (transa = T, transb = N).\nstatic Plan& plan(int64_t M, int64_t N, int64_t K, bool out_f32) {\n  static std::map<std::tuple<int64_t, int64_t, int64_t, bool>, Plan> plans;\n  auto key = std::make_tuple(M, N, K, out_f32);\n  auto it = plans.find(key);\n  if (it != plans.end()) return it->second;\n  Plan p;\n  TORCH_CHECK(cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS);\n  cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;\n  cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));\n  cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));\n  cublasLtMatrixLayoutCreate(&p.la, CUDA_R_16BF, K, N, K);\n  cublasLtMatrixLayoutCreate(&p.lb, CUDA_R_16BF, K, M, K);\n  cublasLtMatrixLayoutCreate(&p.lc, out_f32 ? CUDA_R_32F : CUDA_R_16BF, N, M, N);\n  cublasLtMatmulPreference_t pref;\n  cublasLtMatmulPreferenceCreate(&pref);\n  size_t ws = WORKSPACE;\n  cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));\n  std::vector<cublasLtMatmulHeuristicResult_t> res(64);\n  int n = 0;\n  cublasLtMatmulAlgoGetHeuristic(handle(), p.op, p.la, p.lb, p.lc, p.lc, pref, (int)res.size(), res.data(), &n);\n  cublasLtMatmulPreferenceDestroy(pref);\n  res.resize(n);\n  p.algos = res;\n  // Explicit cluster shapes for the heuristic\'s first candidates (token / weight tile multicast cuts L2 traffic per\n  // MAC), kept when cuBLASLt accepts them and they differ from every candidate so far. Deterministic order: the\n  // heuristic\'s list, then these, so an index means the same algorithm in every process.\n  auto sig = [](const cublasLtMatmulAlgo_t& a) {\n    int32_t id = 0, tile = 0, stages = 0, splitk = 0, red = 0, cs = 0;\n    uint16_t cluster = 0;\n    size_t w;\n    cublasLtMatmulAlgoConfigGetAttribute(&a, CUBLASLT_ALGO_CONFIG_ID, &id, sizeof(id), &w);\n    cublasLtMatmulAlgoConfigGetAttribute(&a, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &w);\n    cublasLtMatmulAlgoConfigGetAttribute(&a, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stages, sizeof(stages), &w);\n    cublasLtMatmulAlgoConfigGetAttribute(&a, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &w);\n    cublasLtMatmulAlgoConfigGetAttribute(&a, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red), &w);\n    cublasLtMatmulAlgoConfigGetAttribute(&a, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &cs, sizeof(cs), &w);\n    cublasLtMatmulAlgoConfigGetAttribute(&a, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &cluster, sizeof(cluster), &w);\n    return std::vector<int64_t>{id, tile, stages, splitk, red, cs, cluster};\n  };\n  std::vector<std::vector<int64_t>> seen;\n  for (const auto& r : p.algos) seen.push_back(sig(r.algo));\n  const uint16_t shapes[] = {CUBLASLT_CLUSTER_SHAPE_1x1x1, CUBLASLT_CLUSTER_SHAPE_2x1x1, CUBLASLT_CLUSTER_SHAPE_1x2x1,\n                             CUBLASLT_CLUSTER_SHAPE_2x2x1, CUBLASLT_CLUSTER_SHAPE_4x1x1, CUBLASLT_CLUSTER_SHAPE_1x4x1};\n  const int nbase = std::min<int>(n, 12);\n  for (int i = 0; i < nbase; ++i) {\n    for (uint16_t c : shapes) {\n      cublasLtMatmulHeuristicResult_t r = res[i];\n      if (cublasLtMatmulAlgoConfigSetAttribute(&r.algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &c, sizeof(c)) !=\n          CUBLAS_STATUS_SUCCESS)\n        continue;\n      cublasLtMatmulHeuristicResult_t chk = r;\n      if (cublasLtMatmulAlgoCheck(handle(), p.op, p.la, p.lb, p.lc, p.lc, &r.algo, &chk) != CUBLAS_STATUS_SUCCESS) continue;\n      if (chk.workspaceSize > WORKSPACE) continue;\n      std::vector<int64_t> s = sig(r.algo);\n      bool dup = false;\n      for (const auto& q : seen) dup = dup || q == s;\n      if (dup) continue;\n      seen.push_back(s);\n      chk.algo = r.algo;\n      p.algos.push_back(chk);\n    }\n  }\n  return plans.emplace(key, p).first->second;\n}\n\n}  // namespace lt\n\n// Number of candidate algorithms for this shape (0 if cuBLASLt offers none).\nint64_t lt_count(int64_t M, int64_t N, int64_t K, bool out_f32) {\n  return (int64_t)lt::plan(M, N, K, out_f32).algos.size();\n}\n\n// A short description of candidate idx: tile id, stages id, split-K, reduction scheme, swizzle, CTA swizzling.\nstd::vector<int64_t> lt_describe(int64_t M, int64_t N, int64_t K, bool out_f32, int64_t idx) {\n  lt::Plan& p = lt::plan(M, N, K, out_f32);\n  TORCH_CHECK(idx >= 0 && idx < (int64_t)p.algos.size(), "lt_describe: bad index");\n  const cublasLtMatmulAlgo_t& a = p.algos[idx].algo;\n  int32_t id = 0, tile = 0, stages = 0, splitk = 0, red = 0, cs = 0;\n  uint16_t cluster = 0, inner = 0;\n  size_t w;\n  cublasLtMatmulAlgoConfigGetAttribute(&a, CUBLASLT_ALGO_CONFIG_ID, &id, sizeof(id), &w);\n  cublasLtMatmulAlgoConfigGetAttribute(&a, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &w);\n  cublasLtMatmulAlgoConfigGetAttribute(&a, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stages, sizeof(stages), &w);\n  cublasLtMatmulAlgoConfigGetAttribute(&a, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &w);\n  cublasLtMatmulAlgoConfigGetAttribute(&a, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red), &w);\n  cublasLtMatmulAlgoConfigGetAttribute(&a, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &cs, sizeof(cs), &w);\n  cublasLtMatmulAlgoConfigGetAttribute(&a, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &cluster, sizeof(cluster), &w);\n  cublasLtMatmulAlgoConfigGetAttribute(&a, CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, &inner, sizeof(inner), &w);\n  return {id, tile, stages, splitk, red, cs, (int64_t)p.algos[idx].workspaceSize, (int64_t)(p.algos[idx].wavesCount * 1000),\n          (int64_t)cluster, (int64_t)inner};\n}\n\nvoid lt_matmul(torch::Tensor a, torch::Tensor w, torch::Tensor out, int64_t idx) {\n  const int64_t M = a.size(0), K = a.size(1), N = w.size(0);\n  TORCH_CHECK(w.size(1) == K && out.size(0) == M && out.size(1) == N, "lt_matmul: shapes");\n  TORCH_CHECK(a.is_contiguous() && w.is_contiguous() && out.is_contiguous(), "lt_matmul: contiguous");\n  const bool f32 = out.scalar_type() == at::kFloat;\n  lt::Plan& p = lt::plan(M, N, K, f32);\n  TORCH_CHECK(idx >= 0 && idx < (int64_t)p.algos.size(), "lt_matmul: bad algorithm index");\n  const float alpha = 1.0f, beta = 0.0f;\n  cublasStatus_t s = cublasLtMatmul(lt::handle(), p.op, &alpha, w.data_ptr(), p.la, a.data_ptr(), p.lb, &beta,\n                                    out.data_ptr(), p.lc, out.data_ptr(), p.lc, &p.algos[idx].algo, lt::workspace(),\n                                    lt::WORKSPACE, at::cuda::getCurrentCUDAStream());\n  TORCH_CHECK(s == CUBLAS_STATUS_SUCCESS, "cublasLtMatmul failed: ", (int)s);\n}\n'
FUNCS = ['moe_route', 'moe_scatter', 'moe_combine', 'moe_gemm', 'qk_prep', 'o_gate', 'boundary', 'attn_prefill', 'ffn_boundary', 'lt_count', 'lt_describe', 'lt_matmul', 'set_pdl_dense', 'attn_rows', 'set_boundary_threads', 'clock_probe']

# Grouped-GEMM shapes compiled in, as (largest token tile, pipeline stages).
GEMM_CONFIGS = ((256, 4), (128, 8), (96, 8), (64, 16))
GRAN = 32  # each expert's rows are padded to a multiple of this
_SIGN = (15, 9, 13, 14)
_MAG = (6, 0, 10, 3)
_EXTS = {}  # the compiled extension, under "ext"


def _hopper():
    return torch.cuda.get_device_capability() == (9, 0)


def _ext():
    if "ext" not in _EXTS:
        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}{minor}" + ("a" if (major, minor) == (9, 0) else "")
        flags = ["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"]
        tag = hashlib.sha1((CUDA_SRC + " ".join(flags)).encode()).hexdigest()[:12]
        _EXTS["ext"] = load_inline(name=f"prefill_layer_{tag}", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                                   functions=FUNCS, extra_cuda_cflags=flags, extra_ldflags=["-lcublasLt"],
                                   verbose=False)
    return _EXTS["ext"]


def _up_rowmap(device):
    """Packed row order of w13: per 16-row warp tile, 8 gate rows then the same 8 up rows."""
    s = torch.arange(64, device=device)[:, None, None, None]
    w = torch.arange(2, device=device)[None, :, None, None]
    v = torch.arange(4, device=device)[None, None, :, None]
    r = torch.arange(16, device=device)[None, None, None, :]
    col = 64 * s + 32 * w + 8 * v + (r % 8)
    return torch.where(r < 8, col, col + D_EXPERT).reshape(-1)


def _pack(w, sf, rowmap):
    """One expert's NVFP4 matrix -> uint8 [slabs of 128 rows, 64 k-steps, 4608]: per k-step, 4096 bytes of codes
    ([warp][lane][k16 slice] words, each lane's wgmma A fragment, with each operand's sign and magnitude bits
    placed for a cheap unpack) and 512 bytes of the same E4M3 block scales ([warp][g][slice][row g, g+8]).
    Lossless: a permutation of the same bits."""
    rows = rowmap.numel()
    slabs = rows // 128
    codes = torch.stack((w & 0xF, w >> 4), -1).view(w.shape[0], -1)[rowmap]
    c = codes.view(slabs, 8, 2, 8, 64, 4, 2, 4, 2).long()  # slab, warp, half, g; stage, slice, hi8, t, lo
    word = torch.zeros((slabs, 64, 8, 8, 4, 4), dtype=torch.long, device=w.device)  # slab, stage, warp, g, t, slice
    for n in range(4):
        half, hi8 = n % 2, n // 2
        for lo, base in ((0, 0), (1, 16)):
            code = c[:, :, half, :, :, :, hi8, :, lo].permute(0, 3, 1, 2, 5, 4)
            word |= (code >> 3) << (base + _SIGN[n])
            word |= (code & 7) << (base + _MAG[n])
    word = word.view(slabs, 64, 8, 32, 4)
    word = torch.where(word >= 1 << 31, word - (1 << 32), word).to(torch.int32)
    code_bytes = word.contiguous().view(torch.uint8).view(slabs, 64, 4096)
    s = sf.view(torch.uint8)[rowmap].view(slabs, 8, 2, 8, 64, 4).permute(0, 4, 1, 3, 5, 2).contiguous()
    return torch.cat((code_bytes, s.view(slabs, 64, 512)), -1).contiguous()


def _residual(gate):
    """MuseSpark1xNormPreservingResidualConnection: new = alpha * stream + beta * branch (FP32)."""
    w = gate.float() / RESIDUAL_TEMPERATURE
    beta = torch.sigmoid(w)
    alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=RESIDUAL_GATE_EPS))
    return alpha.contiguous(), beta.contiguous()


def _inv_freq(theta, device):
    return (1.0 / (theta ** (torch.arange(0, 64, 2, device=device).float() / 64))).contiguous()


def prepare(weights):
    dev = weights["qkv_gate"].device
    _ext()
    router = weights["router"].float()
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    up_rows, down_rows = _up_rowmap(dev), torch.arange(D_EXPERT, device=dev)
    w13p = torch.stack([_pack(weights["w13"][e], weights["w13_sf"][e], up_rows) for e in range(LOCAL_EXPERTS)])
    w2p = torch.stack([_pack(weights["w2"][e], weights["w2_sf"][e], down_rows) for e in range(LOCAL_EXPERTS)])
    alpha1, beta1 = _residual(weights["attn_residual_gate"])
    alpha2, beta2 = _residual(weights["ffn_residual_gate"])
    state = {
        "qkv": weights["qkv_gate"].contiguous(),
        "o": weights["o"].contiguous(),
        "pr": torch.cat((weights["pooler"], hi, lo)).contiguous(),  # [4096 + 256 + 256, 8192] BF16
        "pooler": weights["pooler"].contiguous(),
        "router_hilo": torch.cat((hi, lo)).contiguous(),  # [512, 8192] BF16
        "side_stream": torch.cuda.Stream(dev),
        "unpooler": weights["unpooler"].contiguous(),
        "alpha1": alpha1, "beta1": beta1, "alpha2": alpha2, "beta2": beta2,
        "pre_ffn": weights["pre_ffn_norm"].contiguous(),
        "post_ffn": weights["post_ffn_norm"].contiguous(),
        "next_norm": weights["next_pre_attn_norm"].contiguous(),
        "pre_expert": weights["pre_expert_norm"].contiguous(),
        "post_expert": weights["post_expert_norm"].contiguous(),
        "bias": weights["router_bias"].float().contiguous(),
        "w13p": w13p, "w2p": w2p,
        "gs13": weights["w13_gs"].float().contiguous(), "gs2": weights["w2_gs"].float().contiguous(),
        "inv_freq": _inv_freq(ROPE_THETA, dev),
        "grid": torch.cuda.get_device_properties(dev).multi_processor_count,
    }
    if not _hopper():  # the local fallback for the grouped GEMMs dequantizes the original weights
        state["fallback"] = {k: weights[k] for k in ("w13", "w13_sf", "w13_gs", "w2", "w2_sf", "w2_gs")}
    torch.cuda.synchronize()
    return state


# Switches.
OPT = {
    # Up to this many tokens the router's hi + lo rows ride along in the pooler GEMM (FP32 out); above, they run
    # as their own GEMM on a side stream and the pooler writes BF16 (half the bytes for the pre-expert norm).
    "fused_router_max_tokens": 1024,
    # Programmatic dependent launch through the expert kernels (scatter, the two GEMMs, combine).
    "use_pdl": False,
    # The kernels after cuBLAS GEMMs and FA3 (qk_prep, o_gate, both boundaries, routing) launch with programmatic
    # dependent launch: only their launch overlaps the kernel before (they wait before reading).
    "pdl_dense": False,
    # Threads per row of the two boundary kernels (512: twice the loads in flight per SM).
    "boundary_threads": 256,
    # Grouped GEMMs as two launches by tile size (see _expert_gemms) instead of one, up to this many tokens.
    "gemm_hybrid": False,
    # 256 weight rows x up to 128 tokens per CTA tile (two slabs share each token stage: ~31% less L2 traffic per MAC);
    # takes precedence over the hybrid and the BN override.
    "gemm_mb2": True,
    # MB = 2 up to this many tokens (measured: faster at T = 753 / 3012, 9% slower at 16384 than BN 256).
    "gemm_mb2_max_tokens": 8192,
    # 2: CTA pairs on adjacent slab pairs share (multicast) each token stage.
    "gemm_mb2_cluster": 1,
    "gemm_hybrid_max_tokens": 1 << 30,
    # The Hopper attention kernel (attention + gated output norm in one pass) instead of FA3 + o_gate, and its
    # version: 0 simple; 1/2/3 pipelined with 3/8, 1/4, none of the exps on the FMA pipe; 4 as 2 with lazy
    # rescaling; 5 as 4 with FP8 P x V; 6 FP8 P x V without FMA-pipe exps; 7 as 5 with the row sums from the MMA.
    # use_attn90 applies to every layer unless attn90_sliding / attn90_full (None: follow use_attn90) say otherwise.
    "use_attn90": False,
    "attn_version": 2,
    "attn90_sliding": None,
    "attn90_full": None,
    # Per-layer attention versions (None: attn_version).
    "attn_version_sliding": None,
    "attn_version_full": None,
    # A token tile for every shape instead of _gemm_bn's choice (for tuning).
    "gemm_bn_override": None,
}


def _attn_splits(cfg, max_pages, sms=132, qb=16):
    """Key-range splits for the attention kernel (one CTA per SM, qb queries per item): the fewest that fill the
    last wave to 90%, keeping chunks of at least 1024 keys; chunks are a multiple of 128 keys."""
    items = cfg["batch"] * 2 * ((cfg["q_len"] + qb - 1) // qb)
    max_keys = max_pages * cfg["page_size"]
    if cfg["window"]:
        max_keys = min(max_keys, cfg["window"] - 1 + 16)
    best, best_eff = 1, 0.0
    for splits in range(1, max(1, max_keys // 1024) + 1):
        total = items * splits
        eff = total / (-(-total // sms) * sms)
        if eff > best_eff + 1e-9:
            best, best_eff = splits, eff
        if eff >= 0.9:
            best = splits
            break
    chunk = -(-max_keys // best)
    return best, -(-chunk // 128) * 128


def _attn_version(cfg):
    v = OPT["attn_version_sliding"] if cfg["window"] else OPT["attn_version_full"]
    return OPT["attn_version"] if v is None else v


def _attention_gated(data, q8, qkv, cfg, ext):
    """Attention and the gated output norm in one kernel: bf16 [T, 1024]."""
    T, B, L = cfg["tokens"], cfg["batch"], cfg["q_len"]
    dev = q8.device
    version = _attn_version(cfg)
    rows = ext.attn_rows(version)
    qb = rows // 8
    splits, chunk = _attn_splits(cfg, data["page_table"].shape[1], qb=qb)
    out = torch.empty((T, 1024), dtype=torch.bfloat16, device=dev)
    po = pm = None
    if splits > 1:
        items = B * 2 * ((L + qb - 1) // qb) * splits
        po = torch.empty((items, rows, 64), dtype=torch.float32, device=dev)
        pm = torch.empty((items, rows, 2), dtype=torch.float32, device=dev)
    ext.attn_prefill(q8, data["k_cache"], data["v_cache"], data["page_table"], data["seq_lens"], data["k_scale"],
                     data["v_scale"], qkv, out, po, pm, B, L, cfg["page_size"], cfg["window"], splits, chunk,
                     cfg["sm_scale"] * cfg["qk_scale_factor"], version, OPT["use_pdl"])
    return out


def _attention(data, q8, cfg):
    """FlashAttention-3 on the FP8 queries and the paged FP8 cache, as SGLang calls it."""
    batch, length, window = cfg["batch"], cfg["q_len"], cfg["window"]
    if flash_attn_with_kvcache is None:
        return _attention_torch(data, q8, cfg)
    descale = {}
    if cfg["kv_scale"] != 1.0:
        descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, 2),
                       v_descale=data["v_scale"].reshape(1, 1).expand(batch, 2))
    out = flash_attn_with_kvcache(
        q=q8, k_cache=data["k_cache"], v_cache=data["v_cache"], page_table=data["page_table"],
        cache_seqlens=data["cache_seqlens"], cu_seqlens_q=data["cu_seqlens_q"], max_seqlen_q=length,
        softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"], causal=True,
        window_size=(window - 1, 0) if window else (-1, -1), scheduler_metadata=data["scheduler_metadata"], **descale)
    return out[0] if isinstance(out, tuple) else out


def _attention_torch(data, q8, cfg):
    """Local stand-in for FA3 (no SGLang here): the same FP8 queries and cache, in FP32."""
    batch, length, page = cfg["batch"], cfg["q_len"], cfg["page_size"]
    table = data["page_table"].long()
    kf = data["k_cache"].view(-1, 2, 64)
    vf = data["v_cache"].view(-1, 2, 64)
    t = torch.arange(table.shape[1] * page, device=q8.device)
    pos = data["positions"].view(batch, length)
    q = q8.float().view(batch, length, 2, 8, 64) * cfg["qk_scale_factor"]
    out = torch.empty((batch, length, 16, 64), device=q8.device)
    for b in range(batch):
        rows = table[b].clamp(min=0)[t // page] * page + t % page
        keys = kf[rows].float() * data["k_scale"]
        vals = vf[rows].float() * data["v_scale"]
        for c in range(0, length, 512):
            j = slice(c, min(c + 512, length))
            visible = t[None, :] <= pos[b, j][:, None]
            if cfg["window"]:
                visible &= t[None, :] > pos[b, j][:, None] - cfg["window"]
            att = torch.einsum("lkgd,skd->lkgs", q[b, j], keys) * cfg["sm_scale"]
            att = att.masked_fill(~visible[:, None, None, :], float("-inf")).softmax(-1)
            out[b, j] = torch.einsum("lkgs,skd->lkgd", att, vals).reshape(-1, 16, 64)
    return out.view(-1, 16, 64).to(torch.bfloat16)


def _gemm_bn(tokens):
    """The token tile for the grouped GEMMs. Routing is skewed (a few experts take most tokens, even at T=753), so
    256-token tiles for the big experts; partial tiles run the smallest compiled wgmma N that covers them."""
    if OPT["gemm_bn_override"] is not None:
        return OPT["gemm_bn_override"]
    return 256


def _expert_gemms(ext, state, xs, inter, y, counts, T):
    """The up and down grouped GEMMs: one launch each, or the hybrid (tiles of more than 128 tokens on the 256-token
    kernel, the rest on the 128-token one with 16-token wgmma widths, overlapped by PDL when enabled)."""
    grid, pdl = state["grid"], OPT["use_pdl"]
    for act, out, w, gs, up in ((xs, inter, state["w13p"], state["gs13"], True), (inter, y, state["w2p"], state["gs2"], False)):
        if OPT["gemm_mb2"] and T <= OPT["gemm_mb2_max_tokens"]:
            ext.moe_gemm(act, out, w, gs, counts, up, 128, grid, OPT["gemm_mb2_cluster"], pdl, 3)
        elif OPT["gemm_hybrid"] and T <= OPT["gemm_hybrid_max_tokens"] and OPT["gemm_bn_override"] is None:
            ext.moe_gemm(act, out, w, gs, counts, up, 256, grid, 1, pdl, 1)
            ext.moe_gemm(act, out, w, gs, counts, up, 128, grid, 1, pdl, 2)
        else:
            ext.moe_gemm(act, out, w, gs, counts, up, _gemm_bn(T), grid, 1, pdl, 0)


def _experts_fallback(act, out, state, counts, up):
    """Local stand-in for the Hopper grouped GEMM: the same rows, in torch, from the original weights."""
    from nvfp4 import dequantize
    fb = state["fallback"]
    key = "w13" if up else "w2"
    off = 0
    for e, n in enumerate(counts[:LOCAL_EXPERTS].tolist()):
        if n:
            w = dequantize(fb[key][e], fb[key + "_sf"][e], fb[key + "_gs"][e])
            h = act[off:off + n].float() @ w.T
            if up:
                h = h.to(torch.bfloat16).float()
                out[off:off + n] = (torch.nn.functional.silu(h[:, :D_EXPERT]) * h[:, D_EXPERT:]).to(torch.bfloat16)
            else:
                out[off:off + n] = h.to(torch.bfloat16)
        off += (n + GRAN - 1) // GRAN * GRAN


# cuBLASLt algorithms for dense GEMMs, keyed (M, N, K, FP32 output), measured on the H200 against torch.mm's own
# choice (only algorithms with no split-K reduction or one in an FP32 workspace). Other shapes use torch.mm.
LT_ALGO = {(753, 512, 8192, True): 6, (16384, 8192, 1024, False): 7, (16384, 4096, 8192, False): 1, (16384, 512, 8192, True): 0}


def _mm(a, w, out_f32=False):
    """a [M, K] @ w[N, K]^T with FP32 accumulation, BF16 (or FP32) out."""
    M, K = a.shape
    N = w.shape[0]
    idx = LT_ALGO.get((M, N, K, out_f32))
    if idx is None:
        return torch.mm(a, w.t(), out_dtype=torch.float32) if out_f32 else torch.mm(a, w.t())
    out = torch.empty((M, N), dtype=torch.float32 if out_f32 else torch.bfloat16, device=a.device)
    _ext().lt_matmul(a, w, out, idx)
    return out


def kernel_fn(data, state):
    cfg = data["config"]
    T, dev = cfg["tokens"], data["stream"].device
    ext = _ext()
    bf16, f32 = torch.bfloat16, torch.float32
    if _hopper():
        ext.set_pdl_dense(OPT["pdl_dense"])
    ext.set_boundary_threads(OPT["boundary_threads"])

    # Attention.
    qkv = _mm(data["attn_input"], state["qkv"])
    q8 = torch.empty((T, 16, 64), dtype=FP8, device=dev)
    inv_freq = None
    if cfg["rope_theta"]:
        inv_freq = state["inv_freq"] if cfg["rope_theta"] == ROPE_THETA else _inv_freq(cfg["rope_theta"], dev)
    ext.qk_prep(qkv, data["positions"], data["cache_loc"], data["k_scale"], data["v_scale"], inv_freq, q8,
                data["k_cache"], data["v_cache"])
    per_layer = OPT["attn90_sliding"] if cfg["window"] else OPT["attn90_full"]
    if (OPT["use_attn90"] if per_layer is None else per_layer) and _hopper():
        gated = _attention_gated(data, q8, qkv, cfg, ext)
    else:
        attn = _attention(data, q8, cfg)
        gated = torch.empty((T, 1024), dtype=bf16, device=dev)
        ext.o_gate(attn.reshape(T, 1024), qkv, gated)
    a = _mm(gated, state["o"])  # the all-reduce: identity

    # Attention boundary: the stream after attention is not stored; the FFN boundary recomputes it from the
    # input stream, a and this per-row factor.
    h = torch.empty((T, HIDDEN), dtype=bf16, device=dev)
    ra = torch.empty((T,), dtype=f32, device=dev)
    counts = torch.empty((LOCAL_EXPERTS + 8,), dtype=torch.int32, device=dev)  # + the GEMMs' tile counters
    # The boundary also zeroes the routing counts (no memset node).
    ext.boundary(data["stream"], a, None, state["alpha1"], state["beta1"], state["pre_ffn"], None, h, ra, counts)

    # Pooler and router, routing, expert inputs.
    ids = torch.empty((T, TOP_K), dtype=torch.int32, device=dev)
    wts = torch.empty((T, TOP_K), dtype=f32, device=dev)
    rank = torch.empty((T, TOP_K), dtype=torch.int32, device=dev)
    if T <= OPT["fused_router_max_tokens"]:
        # One GEMM: [T, 4096 pooler | 256 router hi | 256 router lo] in FP32.
        pr = _mm(h, state["pr"], True)
        ext.moe_route(pr, D_EXPERT, D_EXPERT + 256, state["bias"], data["local_start"], ids, wts, rank, counts, False)
        pooled = pr
    else:
        # The router's hi + lo GEMM on a side stream, overlapping the pooler (BF16 out) on this one.
        main, side = torch.cuda.current_stream(), state["side_stream"]
        side.wait_stream(main)
        pooled = _mm(h, state["pooler"])
        with torch.cuda.stream(side):
            logits = _mm(h, state["router_hilo"], True)  # [T, 256 hi | 256 lo]
            ext.moe_route(logits, 0, 256, state["bias"], data["local_start"], ids, wts, rank, counts, False)
        main.wait_stream(side)
    cap = TOP_K * T + LOCAL_EXPERTS * GRAN
    xs = torch.empty((cap, D_EXPERT), dtype=bf16, device=dev)
    pos = torch.empty((T, TOP_K), dtype=torch.int32, device=dev)
    ext.moe_scatter(pooled, state["pre_expert"], ids, rank, counts, data["local_start"], 1e-5, xs, pos, OPT["use_pdl"])

    # Experts.
    inter = torch.empty((cap, D_EXPERT), dtype=bf16, device=dev)
    y = torch.empty((cap, D_EXPERT), dtype=bf16, device=dev)
    if _hopper():
        _expert_gemms(ext, state, xs, inter, y, counts, T)
    else:
        _experts_fallback(xs, inter, state, counts, True)
        _experts_fallback(inter, y, state, counts, False)
    moe = torch.empty((T, D_EXPERT), dtype=bf16, device=dev)
    ext.moe_combine(y, pos, wts, state["post_expert"], 1e-8, moe, OPT["use_pdl"])  # the all-reduce: identity

    # Unpooler and FFN boundary.
    if T <= SLICED_MAX_TOKENS:
        f = torch.zeros((T, HIDDEN), dtype=bf16, device=dev)
        f[:, :UNPOOL_SLICE] = torch.mm(moe, state["unpooler"][:UNPOOL_SLICE].t())  # the all-gather: identity
    else:
        f = _mm(moe, state["unpooler"])
    s2 = torch.empty((T, HIDDEN), dtype=f32, device=dev)
    hidden = torch.empty((T, HIDDEN), dtype=bf16, device=dev)
    ext.ffn_boundary(data["stream"], a, ra, state["alpha1"], state["beta1"], f, state["post_ffn"], state["alpha2"],
                     state["beta2"], state["next_norm"], s2, hidden)
    return hidden, s2, ids
