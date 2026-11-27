# okc: problem=muse_attention_decode
"""Gated attention decode runs three CUDA kernels for prepare, split-K paged attention, and a gated RMSNorm combine."""

from typing import TypedDict

import torch
from torch.utils.cpp_extension import load_inline


class Config(TypedDict):
    batch: int
    q_len: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    page_size: int
    window: int
    rope_theta: float
    qk_scale_factor: float
    sm_scale: float
    kv_scale: float


class Inputs(TypedDict):
    qkv: torch.Tensor
    positions: torch.Tensor
    cache_loc: torch.Tensor
    cache_seqlens: torch.Tensor
    cu_seqlens_q: torch.Tensor
    scheduler_metadata: torch.Tensor | None
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    k_scale: torch.Tensor
    v_scale: torch.Tensor
    page_table: torch.Tensor
    seq_lens: torch.Tensor
    config: Config


CUDA_SRC = r"""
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
  int request_tokens;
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

// Returns the window start of the request block's first token, or 0 on full layers.
__device__ __forceinline__ int req_lo(const Params& p, int seq) { return p.window > 0 ? max(0, seq - p.window + 1) : 0; }

// Returns the part of request b's attended range [first window position, seq + L) that split covers, in tile-aligned chunks.
__device__ __forceinline__ int split_range(const Params& p, int seq, int split, int& cs, int& ce) {
  const int lo = req_lo(p, seq), len = seq + p.L - lo;
  int c = max((len + p.nsplit - 1) / p.nsplit, p.min_chunk);
  c = (c + 63) & ~63;
  cs = lo + split * c;
  ce = min(cs + c, seq + p.L);
  return (len + c - 1) / c;
}

constexpr int WT = 128;         // The pipelined verify kernel works on tiles of this many tokens.

// The flat plan combines request ranges in units of one WT-token tile.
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
    // The final empty units contain no later request.
    if (base + 32 >= p.B) {
      P = carry;
      return p.B;
    }
  }
}

// Each piece covers one request within a block's tile range.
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
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int lane = threadIdx.x & 31, col = lane & 7;
  const int first = (blockIdx.x * 8 + (threadIdx.x >> 5)) * 4;
  const int qrows = p.B * p.Hkv * p.qrows, GL = p.G * p.L;
  // Each active warp contains four complete rows.
  if (first >= qrows + p.B * p.L * p.Hkv * 2) return;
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
  uint4 raw = make_uint4(0, 0, 0, 0);
  if (valid) raw = reinterpret_cast<const uint4*>(p.qkv + tok * p.qkv_stride + source_head * 64)[col];
  // Independent metadata loads overlap input loads and rotation work.
  const int64_t position = rotate ? p.positions[tok] : 0;
  const float frequency = rotate ? p.inv_freq[lane] : 0.f;
  const int64_t slot = query ? 0 : p.cache_loc[tok];
  const float scale = query ? 1.f : (isv ? *p.v_scale : *p.k_scale);
  float sn = 0.f, cs = 1.f;
  if (rotate) sincosf((float)position * frequency, &sn, &cs);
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

  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int split = blockIdx.x, b = blockIdx.y, hg = blockIdx.z;
  const int L = p.L, G = p.G, GL = G * L, RR = 2 * GL;
  // The length read starts the dependent read chain, so it goes first.
  const int seq = p.seq_lens[b];
  uint32_t rawq[8], rawk = 0, rawv = 0;
  int64_t rawpos = 0;
  float rawfreq = 0.f;
  if constexpr (FUSED) {
    const __nv_bfloat16* in = p.qkv + (size_t)b * p.qkv_stride;
    const __nv_bfloat16* q = in + (hg * G + (lane >> 2)) * 64 + (lane & 3) * 16;
    asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%8];\n"
                 "ld.global.v4.u32 {%4, %5, %6, %7}, [%8+16];\n"
                 : "=r"(rawq[0]), "=r"(rawq[1]), "=r"(rawq[2]), "=r"(rawq[3]),
                   "=r"(rawq[4]), "=r"(rawq[5]), "=r"(rawq[6]), "=r"(rawq[7]) : "l"(q));
    rawk = reinterpret_cast<const volatile uint32_t*>(in + (p.Hq + hg) * 64)[lane];
    rawv = reinterpret_cast<const volatile uint32_t*>(in + (p.Hq + p.Hkv + hg) * 64)[lane];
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
  // The host capacity check proves this cluster shift before it selects this specialization.
  if constexpr (CLUSTER_SHIFT >= 0) {
    p.cshift = CLUSTER_SHIFT;
  }
  const int cs2 = p.cshift < 0 ? 0 : p.cshift, C = 1 << cs2, rank = p.cshift < 0 ? 0 : split;
  // In a cluster, each warp prefetches the gate of padded row rank + C * warp, which it finalizes first.
  float2 gate = make_float2(0.f, 0.f);
  if (p.cshift >= 0) {
    const int prow = rank + C * warp, col = prow % NC;
    if (prow < HEADS * NC && col < GL) gate = load_gate(p, b, col / G, (hg * HEADS + prow / NC) * G + col % G, lane);
  }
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
  // A split that starts past the request's end has no keys.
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
  // CTAs of a cluster all stay to merge, and a request covered by one CTA merges alone.
  if (idle && p.cshift < 0) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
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
  // One-head kernels set up the cluster before the first copies and two-head kernels after them, the faster order for each.
  if constexpr (HEADS == 1) cluster_setup();
  // A split covered by one CTA outside a cluster finalizes its rows itself.
  const bool local = p.cshift >= 0 || (cs == req_lo(p, seq) && ce == seq + L);
  if (local && p.cshift < 0) {
    const int prow = warp, col = prow % NC;
    if (prow < HEADS * NC && col < GL) gate = load_gate(p, b, col / G, (hg * HEADS + prow / NC) * G + col % G, lane);
  }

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
    if (!early || FUSED) asm volatile("griddepcontrol.wait;" ::: "memory");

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
    if constexpr (HEADS != 1) cluster_setup();
    if (early && !FUSED) asm volatile("griddepcontrol.wait;" ::: "memory");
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
        if (p.cshift >= 0) {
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
    if (p.cshift >= 0) mbar_wait(mbar, 0);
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

// Virtual requests give each verify token a complete paired-head decode.
template <bool PS1>
__global__ void __launch_bounds__(256) virtual_dec_kernel(Params p) {
  constexpr int NN = 1, DW = 8, DD = 4, HEADS = 2;
  constexpr int NC = NN * 8;
  constexpr int WST = 2 * 16 * 128;
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* sKV = smem;
  int* sPT = reinterpret_cast<int*>(sKV + DW * DD * WST);

  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int split = blockIdx.x, b = blockIdx.y, hg = blockIdx.z;
  const int L = p.L, G = p.G, GL = G * L;

  const int request = b / p.request_tokens;
  const int original_seq = p.seq_lens[request];
  const int seq = original_seq + b % p.request_tokens;

  const float kscale = *p.k_scale, vsc = *p.v_scale;
  const int cs2 = p.cshift < 0 ? 0 : p.cshift, C = 1 << cs2, rank = p.cshift < 0 ? 0 : split;

  float2 gate = make_float2(0.f, 0.f);
  if (p.cshift >= 0) {
    const int prow = rank + C * warp, col = prow % NC;
    if (prow < HEADS * NC && col < GL) gate = load_gate(p, b, col / G, (hg * HEADS + prow / NC) * G + col % G, lane);
  }
  const int* pt = p.page_table + (size_t)request * p.pt_stride;
  const int sh = PS1 ? 0 : p.page_shift, pmask = (1 << sh) - 1;
  int cs, ce;
  {
    const int lo = req_lo(p, seq), len = seq + L - lo;

    int c = max(p.cshift >= 0 ? (len + C - 1) >> cs2 : (len + p.nsplit - 1) / p.nsplit, p.min_chunk);
    c = (c + 63) & ~63;
    cs = lo + split * c;
    ce = min(cs + c, seq + L);
  }

  const bool idle = cs >= seq + L;
  const int nsteps = idle ? 0 : (ce - cs + 15) >> 4;
  const int mysteps = nsteps > warp ? (nsteps - warp + DW - 1) / DW : 0;
  int ptv[DD - 1];
  #pragma unroll
  for (int k = 0; k < DD - 1; ++k) {
    const int pos = cs + (warp + k * DW) * 16 + (lane & 15);
    ptv[k] = (lane < 16 && k < mysteps && pos < ce) ? pt[pos >> sh] : 0;
  }

  uint64_t* mbar = reinterpret_cast<uint64_t*>(sPT + DW * DR * 16 + 2 * NC * RSTR);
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

  const unsigned rowB = p.Hkv * 64;
  const int hoff = hg * HEADS * 64;
  const int g = lane >> 2, t = lane & 3;
  const float qk = p.qk_scale * kscale;
  uint8_t* wKV = sKV + warp * DD * WST;
  int* wPT = sPT + warp * DR * 16;
  {
    // Preparation finishes before fresh cache reads start.
    auto issue = [&](int i, int pid, bool fresh_only = false) {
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

        if (i > 0 || (fresh_only ? pos >= original_seq : pos < original_seq)) {
          cp_async16(dk + toff(tok, ch), p.kc + off, bytes);
          cp_async16(dv + toff(tok, ch), p.vc + off, bytes);
        }
      }
    };
    auto issue_pt = [&](int i) {
      int pos = cs + (warp + i * DW) * 16 + lane;
      if (lane < 16 && i < mysteps && pos < ce) cp_async4(wPT + (i % DR) * 16 + lane, pt + (pos >> sh));
    };

    if (mysteps > 0) issue(0, ptv[0]);
    issue_pt(DD - 1);
    cp_commit();

    asm volatile("griddepcontrol.wait;" ::: "memory");
    if (mysteps > 0 && cs + (warp + 1) * 16 > original_seq) issue(0, ptv[0], true);
    // The extra copy group makes the first wait cover fresh rows.
    cp_commit();

    const uint4* qg = reinterpret_cast<const uint4*>(p.qbuf + ((size_t)b * p.Hkv + hg * HEADS) * NC * 128);

    uint32_t qb[HEADS][NN][8];
    #pragma unroll
    for (int kh = 0; kh < HEADS; ++kh)
      #pragma unroll
      for (int nn = 0; nn < NN; ++nn) {
        const uint4* q0 = qg + (kh * NC + nn * 8 + g) * 8 + 2 * t;
        uint4 a = q0[0], c = q0[1];
        qb[kh][nn][0] = a.x; qb[kh][nn][1] = a.y; qb[kh][nn][2] = a.z; qb[kh][nn][3] = a.w;
        qb[kh][nn][4] = c.x; qb[kh][nn][5] = c.y; qb[kh][nn][6] = c.z; qb[kh][nn][7] = c.w;
      }
    #pragma unroll
    for (int k = 1; k < DD - 1; ++k) {
      if (k < mysteps) issue(k, ptv[k]);
      issue_pt(k + DD - 1);
      cp_commit();
    }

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
      if (i + DD - 1 < mysteps) issue(i + DD - 1, wPT[((i + DD - 1) % DR) * 16 + (lane & 15)]);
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
    float* red = reinterpret_cast<float*>(smem);
    float* redml = red + DW * HEADS * NC * 64;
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

          #pragma unroll
          for (int mi = 0; mi < 4; ++mi) reinterpret_cast<float2*>(red + r * 64)[4 * g + (mi ^ t)] = make_float2(o[kh][mi][nn][e], o[kh][mi][nn][e + 2]);
        }
    __syncthreads();

    float* buf = reinterpret_cast<float*>(sPT + DW * DR * 16);
    cluster_wait();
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
      float* dst = buf + (((prow >> cs2) << cs2) + rank) * RSTR;
      st_remote(dst + 2 * dp, mbar, prow & (C - 1), ox, oy);
      if (dp == 0) st_remote(dst + 64, mbar, prow & (C - 1), M, lsum);
    }

    mbar_wait(mbar, 0);

    for (int k = warp; (rank + C * k) < HEADS * NC; k += DW) {
      const int prow = rank + C * k, rkh = prow / NC, col = prow % NC;
      if (col >= GL) continue;
      const float* slots = buf + k * C * RSTR;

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

// Each half warp owns one complete row when few partial slots need merging.
template <int S>
__global__ void __launch_bounds__(256) combine16_kernel(Params p) {
  const int lane = threadIdx.x & 31, col = lane & 15;
  const unsigned mask = 0xffffu << (lane & 16);
  const int gw = blockIdx.x * 16 + (threadIdx.x >> 4);
  const int GL = p.G * p.L, RR = 2 * GL, hgs = p.Hkv / 2;
  if (gw >= p.B * hgs * RR) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    return;
  }
  const int row = gw % RR, bh = gw / RR, hg = bh % hgs, b = bh / hgs;
  int cs, ce;
  const int n = split_range(p, p.seq_lens[b], 0, cs, ce);
  if (n == 1) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    return;
  }
  const int ri = row % GL, qh = (hg * 2 + row / GL) * p.G + ri % p.G, j = ri / p.G;
  const size_t tok = (size_t)b * p.L + j;
  // The gate logits and value scale are harness inputs, so they load before the wait.
  const __nv_bfloat162* gatep = reinterpret_cast<const __nv_bfloat162*>(p.qkv + tok * p.qkv_stride + (p.Hq + 2 * p.Hkv) * 64 + qh * 64);
  const float2 g0 = __bfloat1622float2(gatep[2 * col]), g1 = __bfloat1622float2(gatep[2 * col + 1]);
  const float2 sg0 = make_float2(__fdividef(1.f, 1.f + __expf(-g0.x)), __fdividef(1.f, 1.f + __expf(-g0.y)));
  const float2 sg1 = make_float2(__fdividef(1.f, 1.f + __expf(-g1.x)), __fdividef(1.f, 1.f + __expf(-g1.y)));
  const float vsc = *p.v_scale;
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const size_t prow = (size_t)bh * p.nsplit * RR + row;
  float4 values[S];
  #pragma unroll
  for (int s = 0; s < S; ++s)
    values[s] = s < n ? reinterpret_cast<const float4*>(p.part_o + (prow + (size_t)s * RR) * 64)[col] : make_float4(0.f, 0.f, 0.f, 0.f);
  const float2 ml = col < n ? reinterpret_cast<const float2*>(p.part_ml)[prow + (size_t)col * RR] : make_float2(NEG_INF, 0.f);
  float M = ml.x;
  #pragma unroll
  for (int offset = 8; offset > 0; offset >>= 1) M = fmaxf(M, __shfl_xor_sync(mask, M, offset, 16));
  const float bm = M == NEG_INF ? 0.f : M, f = fast_exp2(ml.x - bm);
  float lsum = f * ml.y;
  #pragma unroll
  for (int offset = 8; offset > 0; offset >>= 1) lsum += __shfl_xor_sync(mask, lsum, offset, 16);
  float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
  #pragma unroll
  for (int s = 0; s < S; ++s) {
    const float fs = __shfl_sync(mask, f, s, 16);
    o.x += fs * values[s].x;
    o.y += fs * values[s].y;
    o.z += fs * values[s].z;
    o.w += fs * values[s].w;
  }
  const float scale = __fdividef(vsc, lsum);
  o.x *= scale; o.y *= scale; o.z *= scale; o.w *= scale;
  float ss = (o.x * o.x + o.y * o.y) + (o.z * o.z + o.w * o.w);
  #pragma unroll
  for (int offset = 8; offset > 0; offset >>= 1) ss += __shfl_xor_sync(mask, ss, offset, 16);
  const float inv = rsqrtf(ss / 64.f + 1e-5f);
  __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(p.out + tok * p.Hq * 64 + qh * 64);
  dst[2 * col] = __floats2bfloat162_rn(o.x * inv * sg0.x, o.y * inv * sg0.y);
  dst[2 * col + 1] = __floats2bfloat162_rn(o.z * inv * sg1.x, o.w * inv * sg1.y);
}

// The combine kernel uses enough warps per output row that each warp loads at most 32 partials per round.
__host__ __device__ __forceinline__ int combine_warps(int nsplit) { return nsplit <= 32 ? 1 : nsplit <= 64 ? 2 : nsplit <= 128 ? 4 : 8; }

// A group of warps per output row merges the partial results of every CTA that covers the row's request.
template <bool FLAT = false, int S = 32>
__global__ void __launch_bounds__(256, FLAT && S == 8 ? 4 : 0) combine_kernel(Params p) {
  __shared__ float sM[8], sL[8];
  __shared__ __align__(16) float sO[8][64];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int W = !FLAT && S == 16 ? (p.nsplit <= 32 ? 2 : 4) : combine_warps(p.nsplit), sub = warp % W;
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
    if (n == 1) {
      asm volatile("griddepcontrol.wait;" ::: "memory");
      return;
    }
  }
  const int rkh = row / GL, ri = row % GL;
  const int qh = (hg * 2 + rkh) * p.G + ri % p.G;
  const float2 gate = live ? load_gate(p, b, ri / p.G, qh, lane) : make_float2(0.f, 0.f);
  // The value scale is a harness input, so it loads before the wait and leaves the finalize chain.
  const float vsc = *p.v_scale;
  // The 32-slot variant also prepares the gate sigmoids and the output address before the wait.
  float2 sg = make_float2(0.f, 0.f);
  __nv_bfloat162* dst = nullptr;
  if constexpr (S == 32) {
    sg = make_float2(__fdividef(1.f, 1.f + __expf(-gate.x)), __fdividef(1.f, 1.f + __expf(-gate.y)));
    dst = reinterpret_cast<__nv_bfloat162*>(p.out + ((size_t)b * p.L + ri / p.G) * p.Hq * 64 + qh * 64) + lane;
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  float M = NEG_INF, lsum = 0.f, ox = 0.f, oy = 0.f;
  // A flat request can span more than S slots, so flat merges step by S slots per round.
  constexpr int R = FLAT || S == 16 ? S : 32;
  for (int base = sub * R; live && base < n; base += W * R) {
    const size_t prow0 = ((size_t)(FLAT ? slot0 : bh * p.nsplit) + base) * RR + row;
    float2 v[S];
    #pragma unroll
    for (int s = 0; s < S; ++s)
      v[s] = base + s < n ? reinterpret_cast<const float2*>(p.part_o + (prow0 + (size_t)s * RR) * 64)[lane] : make_float2(0.f, 0.f);
    float2 ml = (R == 32 || lane < S) && base + lane < n ? reinterpret_cast<const float2*>(p.part_ml)[prow0 + (size_t)lane * RR] : make_float2(NEG_INF, 0.f);
    float nm = fmaxf(M, warp_max(ml.x));
    float bm = nm == NEG_INF ? 0.f : nm;
    float keep = fast_exp2(M - bm);
    float f = fast_exp2(ml.x - bm);
    lsum = lsum * keep + warp_sum(f * ml.y);
    ox *= keep;
    oy *= keep;
    if constexpr (S == 32) {
      // Four partial sums shorten the dependent add chain over the 32 slots.
      float ax[4] = {0.f, 0.f, 0.f, 0.f}, ay[4] = {0.f, 0.f, 0.f, 0.f};
      #pragma unroll
      for (int s = 0; s < S; ++s) {
        const float fs = __shfl_sync(0xffffffffu, f, s);
        ax[s & 3] += fs * v[s].x;
        ay[s & 3] += fs * v[s].y;
      }
      ox += (ax[0] + ax[1]) + (ax[2] + ax[3]);
      oy += (ay[0] + ay[1]) + (ay[2] + ay[3]);
    } else {
      #pragma unroll
      for (int s = 0; s < S; ++s) {
        float fs = __shfl_sync(0xffffffffu, f, s);
        ox += fs * v[s].x;
        oy += fs * v[s].y;
      }
    }
    M = nm;
  }
  if (W > 1) {
    if (lane == 0) {
      sM[warp] = M;
      sL[warp] = lsum;
    }
    reinterpret_cast<float2*>(sO[warp])[lane] = make_float2(ox, oy);
    __syncthreads();
    if (sub != 0) return;
    // The loops unroll to the largest group of 8 warps, so all shared-memory reads issue together.
    float m[8], ls[8];
    float2 vo[8];
    float Mt = NEG_INF;
    if constexpr (S == 32) {
      // Branch-free loops over all 8 slots also let the exponentials issue together.
      #pragma unroll
      for (int u = 0; u < 8; ++u) {
        m[u] = u < W ? sM[warp + u] : NEG_INF;
        ls[u] = u < W ? sL[warp + u] : 0.f;
        vo[u] = u < W ? reinterpret_cast<const float2*>(sO[warp + u])[lane] : make_float2(0.f, 0.f);
        Mt = fmaxf(Mt, m[u]);
      }
      const float bt = Mt == NEG_INF ? 0.f : Mt;
      float f[8];
      #pragma unroll
      for (int u = 0; u < 8; ++u) f[u] = fast_exp2(m[u] - bt);
      lsum = ((f[0] * ls[0] + f[1] * ls[1]) + (f[2] * ls[2] + f[3] * ls[3])) + ((f[4] * ls[4] + f[5] * ls[5]) + (f[6] * ls[6] + f[7] * ls[7]));
      ox = ((f[0] * vo[0].x + f[1] * vo[1].x) + (f[2] * vo[2].x + f[3] * vo[3].x)) + ((f[4] * vo[4].x + f[5] * vo[5].x) + (f[6] * vo[6].x + f[7] * vo[7].x));
      oy = ((f[0] * vo[0].y + f[1] * vo[1].y) + (f[2] * vo[2].y + f[3] * vo[3].y)) + ((f[4] * vo[4].y + f[5] * vo[5].y) + (f[6] * vo[6].y + f[7] * vo[7].y));
    } else {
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
  }
  if (!live) return;
  float sc = __fdividef(vsc, lsum);
  if constexpr (S == 32) {
    const float x = ox * sc, y = oy * sc;
    const float inv = rsqrtf(warp_sum(x * x + y * y) / 64.f + 1e-5f);
    *dst = __floats2bfloat162_rn(x * inv * sg.x, y * inv * sg.y);
  } else {
    finalize_row(p, b, ri / p.G, qh, ox * sc, oy * sc, lane, gate);
  }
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
__device__ __forceinline__ void wgmma_qk_ss(float* d, uint64_t qdesc, uint64_t kdesc, bool first) {
  if (first)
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
  if (split >= active) { asm volatile("griddepcontrol.wait;" ::: "memory"); return; }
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
        wgmma_qk_ss(sc, qdesc, kd, true);
        wgmma_qk_ss(sc, qdesc + 2, kd + 2, false);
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
      // This code finalizes a request covered by one CTA, staging rows in FP32 after both groups finish with the tiles.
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

static Variant virtual_dec_variant(bool ps1) {
  constexpr int DW = 8, DD = 4, NC = 8;
  const size_t smem = DW * DD * 2 * 16 * 128 + DW * DR * 16 * 4 + 2 * NC * RSTR * 4 + 8;
  return {ps1 ? reinterpret_cast<const void*>(virtual_dec_kernel<true>) : reinterpret_cast<const void*>(virtual_dec_kernel<false>), DW * 32, smem};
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

  if constexpr (!FUSED) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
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
    if (p.inv_freq) freq = reinterpret_cast<const volatile float*>(p.inv_freq)[lane];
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
    // The code fetches page ids of the first tiles while the prep kernel may still run.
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
      wgmma_qk_ss(sc, qdesc, kdesc0 + s * (STAGE_BYTES >> 4), true);
      wgmma_qk_ss(sc, qdesc + 2, kdesc0 + s * (STAGE_BYTES >> 4) + 2, false);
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
    // This code finalizes a request covered by one CTA, staging rows in FP32 over the first stage.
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
constexpr int ZV = 2;           // The pipelined verify kernel keeps this many tiles of FP16 values.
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

// Each loader warp keeps ZD tiles loading before it reads the page ids of the next one.
template <bool PS1, int ZD>
__global__ void __launch_bounds__(ZT, 1) fa3_kernel(Params p) {
  constexpr int ZR = ZD + 2;  // Each loader warp has this many page-table ring slots.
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
    // Consumers run faster at 200 registers, which leaves 104 for the prefetching producer.
    asm volatile("setmaxnreg.dec.sync.aligned.u32 104;\n" ::: "memory");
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
      const int kc = k - ZD, vt = pw * 32 + lane;
      // The value loads of tile kc issue before the copies of tile k, which hide their latency.
      uint4 w[8];
      if (kc >= 0) {
        cp_wait<ZD - 1>();
        // Each warp reads only rows that its own copy instructions fill.
        __syncwarp();
        const uint8_t* src = smem + (kc % ZS) * ZSB + WTB;
        #pragma unroll
        for (int c = 0; c < 8; ++c) w[c] = *reinterpret_cast<const uint4*>(src + sw128(vt, c));
      }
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
      if (kc >= 0) {
        if (kc >= ZV) mbar_wait(&vempty[kc % ZV], ((kc / ZV) & 1) ^ 1);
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
    asm volatile("setmaxnreg.inc.sync.aligned.u32 200;\n" ::: "memory");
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
    // The explicit first-tile flag preserves matrix overlap across request pieces.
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

template <bool PS1, int ZD>
static Variant fa3_variant() {
  return {reinterpret_cast<const void*>(fa3_kernel<PS1, ZD>), ZT, 1024 + ZS * ZSB + ZV * 2 * VHB + 2 * 64 * 64 + 2 * (ZD + 2) * 64 * 4 + (2 * ZS + 2 * ZV) * 8};
}


constexpr int MIN_FULL_CHUNK = 512;

// This function picks splits per request, giving each request equal CTAs so the grid fills the GPU once.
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

static int virtual_verify_splits(const Variant& v, int batch, int groups) {
  const int nsplit = splits_for(v, batch, groups);
  int c = 1;
  while (c * 2 <= std::min(nsplit, CMAX)) c *= 2;
  for (const int lo = std::min(c, 4); c >= lo; c /= 2) {
    cudaFuncSetAttribute(v.fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(c, batch, groups);
    cfg.blockDim = dim3(v.threads);
    cfg.dynamicSmemBytes = v.smem;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = c;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    int nc = 0;
    cudaOccupancyMaxActiveClusters(&nc, v.fn, &cfg);
    if (nc >= batch * groups) return c;
  }
  return 0;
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
  // Sliding windows and single requests give each CTA few tiles, where the warp-specialized kernel's lower latency wins.
  const bool short_range = window > 0 || B < 4;
  // Several requests on a full layer use four-warp CTAs, while few or short ranges use eight warps with deep pipelines.
  const bool wide = window == 0 && B * hgs >= 4;
  // Large batches over long contexts give each CTA many tiles, where the warp-specialized pipeline beats the two-CTA kernel.
  const bool pipelined = B >= 16 && page_table.size(1) * page_size >= 65536;
  const bool ps1 = page_size == 1;
  // Small batches use separate KV heads to shorten each block's attention work.
  bool fused_small = L == 1 && rows == 8 && window > 0 && B * Hkv <= 4;
  const bool fused_verify = L == 8 && rows == 64 && window > 0 && B * Hkv <= 64;
  const bool split_heads = rows <= 8 && window > 0 && B * Hkv <= 4;
  const bool split_verify_heads = rows > 16 && short_range;
  int groups = split_heads || split_verify_heads ? Hkv : hgs;
  // A third copy tile in flight helps verify 32 full and slows verify 16 full in chain timing.
  Variant v = rows <= 8 ? (split_heads ? dec_variant<1, 8, 4, 1>(ps1) : wide ? dec_variant<1, 4, 2>(ps1) : dec_variant<1, 8, 4>(ps1)) : rows <= 16 ? (wide ? dec_variant<2, 4, 2>(ps1) : dec_variant<2, 8, 4>(ps1))
              : short_range ? (page_size == 1 ? ver3_variant<true>() : ver3_variant<false>())
              : pipelined ? (B >= 32 ? (ps1 ? fa3_variant<true, 3>() : fa3_variant<false, 3>()) : ps1 ? fa3_variant<true, 2>() : fa3_variant<false, 2>())
              : page_size == 1 ? ver_variant<true>() : ver_variant<false>();
  if (split_verify_heads) v = ps1 ? ver3_variant<true, 1>() : ver3_variant<false, 1>();
  if (fused_small) v = dec_variant<1, 8, 4, 1, true>(ps1);
  if (fused_verify) v = ps1 ? ver3_variant<true, 1, true>() : ver3_variant<false, 1, true>();
  int nsplit = splits_for(v, B, groups);
  // The host selects the largest cluster size that fits every request.
  auto cluster_shift = [&](const Variant& w, int units, int& ns, int least = 4) {
    int c = 1;
    while (c * 2 <= std::min(ns, CMAX)) c *= 2;
    for (const int lo = std::min(c, least); c >= lo; c /= 2) {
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
  int cshift = -1;
  if (L == 1 && rows == 8 && window > 0 && !split_heads) {
    // One-head fused clusters let batched sliding decode skip the prep kernel.
    const Variant w = dec_variant<1, 8, 4, 1, true>(ps1);
    int ns = splits_for(w, B, Hkv);
    // One-head clusters go down to two blocks, which still skip the prep kernel.
    const int sh = cluster_shift(w, Hkv, ns, 2);
    if (sh >= 0) {
      v = w;
      groups = Hkv;
      nsplit = ns;
      cshift = sh;
      fused_small = true;
    }
  }
  if (cshift < 0 && rows <= 16 && window > 0) cshift = cluster_shift(v, groups, nsplit);
  const int flat = rows > 16 && !short_range && pipelined ? splits_for(v, 1, hgs) : 0;
  // Each head pair needs flat + B - 1 partial slots.
  if (flat) nsplit = (flat + 2 * B - 2) / B;
  // One sliding verify request runs as L decode requests, one per token.
  const bool virtual_verify = rows > 32 && window > 0 && B * Hkv <= 4 && Hq == 8 * Hkv;
  const int virtual_splits = virtual_verify ? virtual_verify_splits(virtual_dec_variant(ps1), B * L, hgs) : 0;
  if (dry) return virtual_splits ? virtual_splits : nsplit;
  if (fused_small && (cshift == 1 || cshift == 4)) {
    v = cshift == 1 ? dec_variant<1, 8, 4, 1, true, 1>(ps1) : dec_variant<1, 8, 4, 1, true, 4>(ps1);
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
  p.request_tokens = L;
  auto stream = at::cuda::getCurrentCUDAStream();
  if (virtual_splits) {
    p.B *= p.L;
    p.L = 1;
    p.qrows = 8;
    p.qfp8 = 0;
    p.nsplit = virtual_splits;
    p.cshift = __builtin_ctz(virtual_splits);
    const int prep_rows = p.B * Hkv * (p.qrows + 2);
    prep4_kernel<<<(prep_rows + 31) / 32, 256, 0, stream>>>(p);
    const Variant vv = virtual_dec_variant(ps1);
    launch_pdl(vv.fn, dim3(virtual_splits, p.B, hgs), vv.threads, vv.smem, stream, p, virtual_splits);
    return virtual_splits;
  }
  if (fused_verify) {
    launch_pdl(v.fn, dim3(nsplit * 2, B, hgs), v.threads, v.smem, stream, p);
    const int per_cta = nsplit <= 16 ? 16 : 8 / combine_warps(nsplit);
    launch_pdl(nsplit <= 4 ? reinterpret_cast<const void*>(combine16_kernel<4>) : nsplit <= 8 ? reinterpret_cast<const void*>(combine16_kernel<8>) : nsplit <= 16 ? reinterpret_cast<const void*>(combine16_kernel<16>) : reinterpret_cast<const void*>(combine_kernel<false, 32>), dim3((B * hgs * 2 * rows + per_cta - 1) / per_cta), 256, 0, stream, p);
    return nsplit;
  }
  const int prep_rows = B * hgs * 2 * p.qrows + B * L * Hkv * 2;
  if (!fused_small) {
    if (p.G % 4 == 0) prep4_kernel<<<(prep_rows + 31) / 32, 256, 0, stream>>>(p);
    else prep_kernel<<<(prep_rows + 7) / 8, 256, 0, stream>>>(p);
  }
  launch_pdl(v.fn, flat ? dim3(flat, 1, hgs) : dim3(split_verify_heads ? nsplit * 2 : nsplit, B, split_verify_heads ? hgs : groups), v.threads, v.smem, stream, p, cshift >= 0 ? nsplit : 0);
  if (cshift >= 0) return nsplit;
  const bool mid = !flat && nsplit > 16 && nsplit <= 64;
  const int per_cta = !flat && nsplit <= 16 ? 16 : mid ? (nsplit <= 32 ? 4 : 2) : 8 / combine_warps(nsplit);
  // Short flat merges reduce register use so more blocks run together.
  const void* merge = flat && (flat + B - 1) / B + 1 <= 8 ? reinterpret_cast<const void*>(combine_kernel<true, 8>)
                    : flat ? reinterpret_cast<const void*>(combine_kernel<true>) : nsplit <= 4 ? reinterpret_cast<const void*>(combine16_kernel<4>) : nsplit <= 8 ? reinterpret_cast<const void*>(combine16_kernel<8>) : nsplit <= 16 ? reinterpret_cast<const void*>(combine16_kernel<16>) : mid ? reinterpret_cast<const void*>(combine_kernel<false, 16>) : reinterpret_cast<const void*>(combine_kernel<false, 32>);
  launch_pdl(merge, dim3((B * hgs * 2 * rows + per_cta - 1) / per_cta), 256, 0, stream, p);
  return nsplit;
}
"""

CPP_SRC = """
int64_t run(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor seq_lens,
            torch::Tensor page_table, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale,
            torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor qbuf, torch::Tensor part_o, torch::Tensor part_ml,
            torch::Tensor out, int64_t L, int64_t Hq, int64_t Hkv, int64_t page_size, int64_t window,
            double qk_scale, bool rope, bool dry);
"""

_ext = load_inline("muse_attn_decode_v21", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC, functions=["run"],
                   extra_cuda_cflags=["-O3", "-prec-div=false", "-prec-sqrt=false", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"], verbose=False)

LOG2E = 1.4426950408889634
_INV_FREQ = {}
_SPLITS = {}


def _inv_freq(theta, d, device):
    """This function computes RoPE frequencies exactly as the reference does and caches them per theta."""
    key = (theta, d, device)
    if key not in _INV_FREQ:
        _INV_FREQ[key] = 1.0 / (theta ** (torch.arange(0, d, 2, device=device).float() / d))
    return _INV_FREQ[key]


def kernel_fn(data: Inputs) -> torch.Tensor:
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
    virtual_verify = rows > 32 and cfg["window"] > 0 and batch * hkv <= 4 and hq == 8 * hkv
    qbuf = torch.empty((batch * (hkv // 2) * 2 * qrows * 64 * (1 if rows > 16 and not virtual_verify else 2),), dtype=torch.uint8, device=device)
    args = [qkv, data["positions"], data["cache_loc"], data["seq_lens"], data["page_table"], data["k_cache"],
            data["v_cache"], data["k_scale"], data["v_scale"]]
    tail = [length, hq, hkv, cfg["page_size"], cfg["window"], cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, rope]
    # The kernel variant and split count depend on the window, page size, page-table width and shapes.
    key = (batch, rows, hkv, cfg["window"], cfg["page_size"], data["page_table"].shape[1])
    if key not in _SPLITS:
        _SPLITS[key] = _ext.run(*args, qbuf, qbuf, qbuf, qbuf, out, *tail, True)
    slots = batch * (hkv // 2) * _SPLITS[key] * 2 * rows
    part_o = torch.empty((slots * 64,), dtype=torch.float32, device=device)
    part_ml = torch.empty((slots * 2,), dtype=torch.float32, device=device)
    inv_freq = _inv_freq(cfg["rope_theta"], d, device) if rope else part_ml
    nsplit = _ext.run(*args, inv_freq, qbuf, part_o, part_ml, out, *tail, False)
    assert nsplit == _SPLITS[key]
    return out
