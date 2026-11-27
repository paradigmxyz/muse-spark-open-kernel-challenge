// Muse Spark routed experts on SM90 (NVFP4 weights, BF16 activations, FP32 accumulation) in one persistent kernel.
//
// Adapted from the Open Kernel Challenge 2026 `muse_moe_w4a16` kernel by team alygg77
// (https://github.com/alygg77/okc-muse-spark-kernels, commit 6cae49a, kernels/muse_moe_w4a16.py),
// which is built on vjeux's kernels (https://github.com/vjeux/okc-2026, commit f35a41e).
// Copyright 2026 alygg77; portions Copyright vjeux. Licensed under the Apache License, Version 2.0
// (https://www.apache.org/licenses/LICENSE-2.0); challenge submissions are Apache-2.0 by the challenge
// terms. Their notices are retained here.
// The streaming build follows the persistent kernel of gauravjain14's `muse_moe_w4a16`
// (https://github.com/gauravjain14/muse-okc-submissions, Apache-2.0); see the SPDX snippet below.
//
// Changes for SGLang (2026-11): one packed weight copy (UNIT_BYTES), optional 6-bit block scales (W4A16_SC6), norm
// weight and eps as inputs, a TVM-FFI cooperative launcher, deterministic post-norm statistics (no float atomics).
//
// GEMM1 + SwiGLU -> `inter`, GEMM2 -> `ybuf` + per-16-row sums of squares; after a grid barrier
// out[t] = sum_s w[t, s] * rsqrt(ss / H + eps) * ybuf. Reused workspace: launches must be stream-ordered.
#include <sgl_kernel/tensor.h>  // For TensorMatcher, SymbolicSize, SymbolicDevice
#include <sgl_kernel/utils.h>   // For CHECK_HOST

#include <sgl_kernel/runtime.cuh>  // For runtime::get_sm_count
#include <sgl_kernel/utils.cuh>    // For LaunchKernel::resolve_device, CHECK_CUDA

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <type_traits>

#include "muse_spark_w4a16_scales.cuh"
#ifndef W4A16_FT_T
#define W4A16_FT_T 64
#endif
// warp index via a shuffle: warp-derived values stay in uniform registers
#define WARP_IDX(t) __shfl_sync(0xffffffffu, (t) >> 5, 0)
#ifndef W4A16_PRMTSC
#define W4A16_PRMTSC 0
#endif
#ifndef W4A16_BF16W
#define W4A16_BF16W 0  // streaming build over row-major BF16 weights
#endif

namespace sglang {
namespace {
namespace muse_w4a16_moe {

// L2 hints (CUTLASS CacheHintSm90): weights evict first; inter and ybuf, re-read in the same call, evict last.
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) {
  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;\n" ::"l"(a),
               "h"(*reinterpret_cast<unsigned short*>(&v)),
               "l"(0x14F0000000000000ull)
               : "memory");
}
__device__ __forceinline__ void st_keep_f32(float* a, float v) {
  asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;\n" ::"l"(a), "f"(v), "l"(0x14F0000000000000ull) : "memory");
}

constexpr int HD = 4096, ID = 4096;
constexpr int NW = 8, NT = NW * 32;
constexpr int NTL = NT + 32;  // compute warps + the producer warp
// barrier 1 over compute threads; the extra warp joins via barrier 2
#define CTA_SYNC() asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory")
#define WS_JOIN() asm volatile("bar.sync 2, %0;\n" ::"n"(NTL) : "memory")
constexpr int FT_T = W4A16_FT_T;                   // max tokens per fat job (streaming: per tile)
constexpr int RB_A = 2 * ID / 16, RB_B = HD / 16;  // 16-row blocks
// one slot per (route, 16-row block of down output), written once per launch
constexpr int SS_SLOTS = RB_B;
constexpr int MMAX = 384, EMAX = MMAX * 8, JMAX = 32 + EMAX / FT_T + 8;
constexpr int KS = W4A16_BF16W ? 64 : 256;  // K per k-stage
constexpr int XP_FT = KS + 8;  // staged activation row pitch (bf16)
constexpr float TWO62 = 4.611686018427388e18f;

struct Params {
  CUtensorMap mapA, mapB;  // streaming build: weights of GEMM1 / GEMM2, one box per (item, k-stage)
  const float* gsA;
  const float* gsB;  // per-expert global scales of GEMM1 / GEMM2
  const uint32_t* lut;
  const __nv_bfloat16* normw;
  const unsigned char* wAu;
  const unsigned char* wBu;  // unit-order weights (16 pieces per 16-row block)
  uint32_t sc_off4;          // W4A16_SC6: block scale offset byte, in all four bytes
  uint32_t zero;             // always 0, opaque to compiler
  float eps;
  const __nv_bfloat16* x;
  const int* topk_ids;
  const float* topk_w;
  int M, lo, nloc;
  int* ctr;              // [8]: 0 item queue, 3 launch generation, 4..5 grid barrier
  int* doneA;            // [JMAX]
  __nv_bfloat16* inter;  // [EMAX, ID]
  float* ybuf;           // [EMAX, HD]
  float* ss;             // [EMAX][SS_SLOTS] per-route sums of squares per 16-row block
  __nv_bfloat16* out;
};

struct Smem {
  uint32_t lut[256];
  int sinfo[6];       // item of each ring slot (-1: the queue is drained)
  uint64_t bars[12];  // 0..5 full, 6..11 empty
  int seq, preissued;
  int cnt[64], off[64];
  int wc[NW][32];
  int jE[JMAX], jS[JMAX], jC[JMAX], forder[JMAX];
  int njF, njS;
  int gen;  // grid barrier generation: picks this launch's counter
  uint32_t sc_off4;  // Params::sc_off4
  float* ssp;
  float fr[2][8];  // final pass: w * rsqrt(ss / HD + eps) per token route, double buffered
  short ent[EMAX];  // sorted entries (token*8+slot) by expert
  short pos[EMAX];  // entry -> pair position, -1 if not local
};
constexpr int RING_AL = W4A16_BF16W ? 1024 : 128;  // 128B-swizzled boxes: 1 KB aligned
constexpr int RING_OFF = (sizeof(Smem) + RING_AL - 1) / RING_AL * RING_AL;

__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}

__device__ __forceinline__ void
mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
extern __shared__ __align__(W4A16_BF16W ? 1024 : 16) unsigned char smem_raw[];
__device__ __forceinline__ float* ss_cur();  // sum-of-squares slots
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}

// One word (8 E2M1 codes) -> 4 bf16x2 A fragments (e2m1 * 2^-126); 0x81808180 never wraps, so IMAD.SHL is exact.
__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  constexpr uint32_t M = 0x81C081C0u;
  r0 = q & M;
  r1 = (q * 16u) & M;
  r2 = __funnelshift_l(q, q, 10) & M;
  r3 = ((q * 64u) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
}

// --- routing prologue (every CTA, identical result)
__device__ void route(const Params& p, Smem& S) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const int E = p.M * 8;
  const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;
  const int i0 = warp * CH, i1 = min(E, i0 + CH);
  signed char* const eid = reinterpret_cast<signed char*>(smem_raw + RING_OFF);  // ring idle while routing
  if (tid < NW * 32) S.wc[tid >> 5][tid & 31] = 0;
#pragma unroll 8
  for (int i = tid; i < E; i += NT) {
    int e = __ldg(p.topk_ids + i) - p.lo;
    eid[i] = (signed char)((e >= 0 && e < p.nloc) ? e : -1);
  }
  CTA_SYNC();
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? (int)eid[i] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
  }
  CTA_SYNC();
  if (warp == 0) {
    int c[NW];
    int tot = 0;
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      c[w] = (lane < p.nloc) ? S.wc[w][lane] : 0;
      tot += c[w];
    }
    int incl = tot;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      int v = __shfl_up_sync(0xffffffffu, incl, d);
      if (lane >= d) incl += v;
    }
    int off = incl - tot;
    S.cnt[lane] = tot;
    S.off[lane] = off;
    int o2 = off;
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      S.wc[w][lane] = o2;
      o2 += c[w];
    }
    const int nfj = (tot + FT_T - 1) / FT_T, nsj = 0;
    int fi = nfj, si = nsj;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      int v1 = __shfl_up_sync(0xffffffffu, fi, d), v2 = __shfl_up_sync(0xffffffffu, si, d);
      if (lane >= d) {
        fi += v1;
        si += v2;
      }
    }
    const int nfTot = __shfl_sync(0xffffffffu, fi, 31), nsTot = __shfl_sync(0xffffffffu, si, 31);
    int fj = fi - nfj;
    for (int q = 0; q < nfj; ++q) {
      S.jE[fj + q] = lane;
      S.jS[fj + q] = off + q * FT_T;
      S.jC[fj + q] = min(FT_T, tot - q * FT_T);
    }
    if (lane == 0) {
      S.njF = nfTot;
      S.njS = nsTot;
    }
    __syncwarp();
    int pos = 0;
    for (int key = FT_T / 8; key >= 1; --key) {
      for (int f0 = 0; f0 < nfTot; f0 += 32) {
        const int f = f0 + lane;
        const bool m = f < nfTot && ((S.jC[f] + 7) >> 3) == key;
        const unsigned bal = __ballot_sync(0xffffffffu, m);
        if (m) S.forder[pos + __popc(bal & ((1u << lane) - 1u))] = f;
        pos += __popc(bal);
      }
    }
  }
  CTA_SYNC();
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? (int)eid[i] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0) {
      const int q = S.wc[warp][e] + __popc(peers & ((1u << lane) - 1u));
      S.ent[q] = (short)i;
      S.pos[i] = (short)q;
    } else if (i < i1) {
      S.pos[i] = -1;
    }
    __syncwarp();
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
    __syncwarp();
  }
  CTA_SYNC();
}

#if W4A16_BF16W  // GEMM outputs round to bf16 where the Triton path stores them (gate/up, SwiGLU, down)
#define BF16R(v) __bfloat162float(__float2bfloat16(v))
#else
#define BF16R(v) (v)
#endif
// --- epilogues: r[0..1] row n0, r[2..3] row n1
__device__ __forceinline__ void
epi_A(const Params& p, int pstart, int ntok, int tok0, int col, float gsc, const float* r) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    int tk = tok0 + h;
    if (tk < ntok) {
      float gt = BF16R(r[h] * gsc), up = BF16R(r[2 + h] * gsc);
      float v = W4A16_BF16W ? gt / (1.f + expf(-gt)) * up : __fdividef(gt, 1.f + __expf(-gt)) * up;
      st_keep_bf16(p.inter + ((size_t)(pstart + tk) * ID + col), __float2bfloat16(v));
    }
  }
}
// Per-token partial sum of squares (2 values) for this lane's two tokens.
__device__ __forceinline__ void
epi_B(const Params& p, int pstart, int ntok, int tok0, int n0, float gsc, const float* r, float* sq) {
  const float w0 = __bfloat162float(p.normw[n0]), w1 = __bfloat162float(p.normw[n0 + 8]);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    int tk = tok0 + h;
    float v0 = BF16R(r[h]) * gsc * w0, v1 = BF16R(r[2 + h]) * gsc * w1;
    sq[h] = v0 * v0 + v1 * v1;
    if (tk < ntok) {
      st_keep_f32(p.ybuf + ((size_t)(pstart + tk) * HD + n0), v0);
      st_keep_f32(p.ybuf + ((size_t)(pstart + tk) * HD + n0 + 8), v1);
    }
  }
}
// Reduce 16-row block sums (rows g, g+8) across lanes; lane g==0 writes into block rb.
__device__ __forceinline__ void ss_store(int pstart, int ntok, int tok0, int rb, float* sq, int g) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 4);
    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 8);
    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 16);
  }
  if (g == 0) {
#pragma unroll
    for (int h = 0; h < 2; ++h)
      if (tok0 + h < ntok) st_keep_f32(ss_cur() + (size_t)(pstart + tok0 + h) * SS_SLOTS + rb, sq[h]);
  }
}

// --- shared-memory weight ring
// Unit = 16 k-stage pieces: [2 KB codes of 4 64-K chunks | their 256 B (W4A16_SC6: 192 B) scales].
constexpr int PIECE_CODES = 2048, PIECE_BYTES = PIECE_CODES + muse_w4a16_scales::kPieceScaleBytes;
// Unit = 16-row block x full K = 32 KB codes + 4 KB (3 KB) scales, contiguous in global.
constexpr int UNIT_BYTES = W4A16_BF16W ? 16 * HD * 2 : 16 * PIECE_BYTES;  // BF16W: 16 rows x K, bf16

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
#if W4A16_PRMTSC
// e4m3 byte b of word -> bf16x2 scale*2^64; exact only for bytes 0x08..0x7E (prepare() falls back to LUT).
#define SCD(word, b) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * 16u + 0x5C005C00u)
#endif
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_arrive1(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n" ::
          "r"(smem_u32(bar)),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
// global -> shared bulk copy completing on `bar`
__device__ __forceinline__ void bulk_load(void* dst, const void* src, int bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(
                     smem_u32(dst)),
                 "l"(src),
                 "r"(bytes),
                 "r"(smem_u32(bar))
                 : "memory");
}

// SPDX-SnippetBegin
// SPDX-SnippetCopyrightText: Copyright 2026 gauravjain14 (muse_moe_w4a16 persistent kernel design)
// SPDX-License-Identifier: Apache-2.0
// --- streaming build
// After gauravjain14's muse_moe_w4a16 (https://github.com/gauravjain14/muse-okc-submissions, milestones 01-11).
// Item = (<= FT_T tokens of one expert, SROWB 16-row blocks) x K: warp 8 streams k-stages into a ring, warps 0..7
// own SRB row blocks each (no cross-warp reduction). Queue: gate/up items, then down
// items (each waits for its tile's gate/up items), heaviest tiles first.
constexpr int SRB = W4A16_SRB;                             // 16-row blocks per warp
constexpr int SROWB = 8 * SRB;                             // 16-row blocks per item
constexpr int SUB_A = RB_A / SROWB, SUB_B = RB_B / SROWB;  // items per tile, gate/up and down
#if W4A16_BF16W  // two 128-row x 64-K boxes: an item's gate | up rows, or its down rows
constexpr int SX_OFF = SROWB * 16 * KS * 2;
#else
constexpr int SX_OFF = SROWB * PIECE_BYTES;  // activation rows follow the weight pieces
#endif
constexpr int SSTAGE = (SX_OFF + FT_T * XP_FT * 2 + RING_AL - 1) / RING_AL * RING_AL;
constexpr int SMEM_MAX = 227 * 1024;
constexpr int SNS = (SMEM_MAX - RING_OFF) / SSTAGE < 6 ? (SMEM_MAX - RING_OFF) / SSTAGE : 6;  // ring stages
constexpr int NKS = HD / KS;
static_assert(SNS >= 2 && FT_T <= 64 && FT_T % 8 == 0 && (SRB == 1 || SRB == 2), "streaming build shape");
static_assert(!W4A16_BF16W || SRB == 2, "BF16W: an item is two 128-row boxes");

__device__ __forceinline__ void item_of(const Smem& S, int it, bool& pb, int& j, int& ub) {
  const int nA = S.njF * SUB_A;
  pb = it >= nA;
  const int iq = pb ? it - nA : it;
  j = S.forder[pb ? iq / SUB_B : iq / SUB_A];
  ub = pb ? iq % SUB_B : iq % SUB_A;
}

__device__ void stream_producer(const Params& p, Smem& S, unsigned char* ring) {
  const int lane = threadIdx.x & 31;
  const int nI = S.njF * (SUB_A + SUB_B);
  uint64_t* const full = S.bars;
  uint64_t* const empty = S.bars + 6;
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // routing wrote the ring (generic proxy)
  int q = 0;
  for (int it = blockIdx.x;;) {
    if (it >= nI) {
      const int sl = q % SNS;
      mbar_wait(empty + sl, ((q / SNS) & 1) ^ 1);
      if (lane == 0) {
        S.sinfo[sl] = -1;
        mbar_arrive1(full + sl);
      }
      return;
    }
    bool pb;
    int j, ub;
    item_of(S, it, pb, j, ub);
    const int cnt = S.jC[j], st = S.jS[j];
    if (pb) {
      if (lane == 0)
        while (ld_acquire(p.doneA + j) < SUB_A * NW)
          __nanosleep(64);
      __syncwarp();
      asm volatile("fence.proxy.async.global;\n" ::: "memory");
    }
    const CUtensorMap* wmap = pb ? &p.mapB : &p.mapA;
    const int blk = S.jE[j] * (pb ? RB_B : RB_A) + ub * SROWB;
    const __nv_bfloat16* xsrc[(FT_T + 31) / 32];
#pragma unroll
    for (int h = 0; h < (FT_T + 31) / 32; ++h) {
      const int r = lane + 32 * h;
      xsrc[h] = r >= cnt ? nullptr : pb ? p.inter + (size_t)(st + r) * ID : p.x + (size_t)(S.ent[st + r] >> 3) * HD;
    }
    int next = 0;
    for (int ks = 0; ks < NKS; ++ks, ++q) {
      const int sl = q % SNS;
      if (ks == NKS - 1 && lane == 0) next = atomicAdd(p.ctr, 1);
      mbar_wait(empty + sl, ((q / SNS) & 1) ^ 1);
      unsigned char* slot = ring + sl * SSTAGE;
      if (lane == 0) {
        S.sinfo[sl] = it;
        mbar_expect_tx(full + sl, SX_OFF + cnt * KS * 2);
#if W4A16_BF16W
        for (int h = 0; h < 2; ++h)
          asm volatile(
              "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
              " [%0], [%1, {%2, %3}], [%4], %5;\n" ::"r"(smem_u32(slot + h * (SX_OFF / 2))),
              "l"(wmap),
              "r"(ks * KS),
              "r"(pb ? S.jE[j] * HD + ub * 256 + h * 128 : S.jE[j] * 2 * ID + ub * 128 + h * ID),
              "r"(smem_u32(full + sl)),
              "l"(0x12F0000000000000ull)
              : "memory");
#else
        asm volatile(
            "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
            " [%0], [%1, {%2, %3, %4}], [%5], %6;\n" ::"r"(smem_u32(slot)),
            "l"(wmap),
            "r"(0),
            "r"(2 * ks),
            "r"(blk),
            "r"(smem_u32(full + sl)),
            "l"(0x12F0000000000000ull)
            : "memory");
#endif
      }
      __syncwarp();
#pragma unroll
      for (int h = 0; h < (FT_T + 31) / 32; ++h)
        if (xsrc[h])
          bulk_load(slot + SX_OFF + (lane + 32 * h) * XP_FT * 2, xsrc[h] + ks * KS, KS * 2, full + sl);
    }
    it = __shfl_sync(0xffffffffu, next, 0) + gridDim.x;
  }
}

#if W4A16_BF16W
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a));
}
// BF16W: warp w owns rows 16w.. of both boxes (acc0 / acc1); ldmatrix A (chunk c of row r at c ^ (r & 7)) and B.
template <int NB, int NTT>
__device__ __forceinline__ void stage_compute(
    const Smem&,
    const unsigned char* slot,
    const __nv_bfloat16* xs,
    int warp,
    int lane,
    float (&acc0)[FT_T / 8][4],
    float (&acc1)[FT_T / 8][4]) {
  const int r = warp * 16 + (lane & 7) + (lane & 8);
  const uint32_t wa = smem_u32(slot) + r * 128, xa = smem_u32(xs + (lane & 7) * XP_FT + (lane >> 3) * 8);
#pragma unroll
  for (int kp = 0; kp < KS / 32; ++kp) {
    uint32_t a0[2][4], a1[2][4];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t c = (((4 * kp + 2 * h + (lane >> 4)) ^ (lane & 7)) << 4);
      ldsm4(a0[h], wa + c);
      ldsm4(a1[h], wa + SX_OFF / 2 + c);
    }
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt) {
      uint32_t b[4];
      ldsm4(b, xa + (nt * 8 * XP_FT + kp * 32) * 2);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        mma_bf16(acc0[nt], a0[h][0], a0[h][1], a0[h][2], a0[h][3], b[2 * h], b[2 * h + 1]);
        mma_bf16(acc1[nt], a1[h][0], a1[h][1], a1[h][2], a1[h][3], b[2 * h], b[2 * h + 1]);
      }
    }
  }
}
#else
// One k-stage: warp w owns 16-row blocks w (and w + 8 if NB == 2), NTT 8-token groups. Stale activation rows past
// the tile's tokens only reach those (unused) tokens' accumulator columns.
// 8 codes -> one A fragment, rows g / g + 8 scaled by s / s8
__device__ __forceinline__ void dq4s(uint32_t q, uint32_t s, uint32_t s8, uint32_t (&a)[4]) {
  uint32_t r0, r1, r2, r3;
  dq4(q, r0, r1, r2, r3);
  a[0] = bmul2(r0, s);
  a[1] = bmul2(r1, s8);
  a[2] = bmul2(r2, s);
  a[3] = bmul2(r3, s8);
}
template <int NB, int NTT>
__device__ __forceinline__ void stage_compute(
    const Smem& S,
    const unsigned char* slot,
    const __nv_bfloat16* xs,
    int warp,
    int lane,
    float (&acc0)[FT_T / 8][4],
    float (&acc1)[FT_T / 8][4]) {
  const int g = lane >> 2, t = lane & 3;
  const uint2 sc0 = muse_w4a16_scales::load_block_scales(slot + warp * PIECE_BYTES + PIECE_CODES, lane, S.sc_off4);
  uint2 sc1 = sc0;
  if constexpr (NB == 2)
    sc1 = muse_w4a16_scales::load_block_scales(slot + (warp + 8) * PIECE_BYTES + PIECE_CODES, lane, S.sc_off4);
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const uint4 w0 = *reinterpret_cast<const uint4*>(slot + warp * PIECE_BYTES + (cc * 32 + lane) * 16);
    uint4 w1 = w0;
    if constexpr (NB == 2)
      w1 = *reinterpret_cast<const uint4*>(slot + (warp + 8) * PIECE_BYTES + (cc * 32 + lane) * 16);
    const uint32_t q0 = cc < 2 ? sc0.x : sc0.y, q1 = cc < 2 ? sc1.x : sc1.y;
#if W4A16_PRMTSC
    const uint32_t sg0 = SCD(q0, (cc & 1) * 2), sg80 = SCD(q0, (cc & 1) * 2 + 1);
    const uint32_t sg1 = SCD(q1, (cc & 1) * 2), sg81 = SCD(q1, (cc & 1) * 2 + 1);
#else
    const uint32_t sw0 = q0 >> (cc & 1) * 16, sw1 = q1 >> (cc & 1) * 16;
    const uint32_t sg0 = S.lut[sw0 & 0xff], sg80 = S.lut[(sw0 >> 8) & 0xff];
    const uint32_t sg1 = S.lut[sw1 & 0xff], sg81 = S.lut[(sw1 >> 8) & 0xff];
#endif
    const __nv_bfloat16* xr = xs + g * XP_FT + cc * 64 + 16 * t;
#pragma unroll
    for (int sp = 0; sp < 2; ++sp) {
      uint32_t a0[2][4], a1[2][4];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int s2 = 2 * sp + h;
        dq4s((&w0.x)[s2], sg0, sg80, a0[h]);
        if constexpr (NB == 2) dq4s((&w1.x)[s2], sg1, sg81, a1[h]);
      }
#pragma unroll
      for (int nt = 0; nt < NTT; ++nt) {
        const uint4 bv = *reinterpret_cast<const uint4*>(xr + nt * 8 * XP_FT + 8 * sp);
        mma_bf16(acc0[nt], a0[0][0], a0[0][1], a0[0][2], a0[0][3], bv.x, bv.y);
        if constexpr (NB == 2) mma_bf16(acc1[nt], a1[0][0], a1[0][1], a1[0][2], a1[0][3], bv.x, bv.y);
        mma_bf16(acc0[nt], a0[1][0], a0[1][1], a0[1][2], a0[1][3], bv.z, bv.w);
        if constexpr (NB == 2) mma_bf16(acc1[nt], a1[1][0], a1[1][1], a1[1][2], a1[1][3], bv.z, bv.w);
      }
    }
  }
}

#endif
// stage_compute for the tile's live 8-token group count (1 <= ntile <= N): no MMAs on absent groups
template <int N>
__device__ __forceinline__ void stage_dispatch(
    int ntile,
    const Smem& S,
    const unsigned char* slot,
    int warp,
    int lane,
    float (&acc0)[FT_T / 8][4],
    float (&acc1)[FT_T / 8][4]) {
  if constexpr (N > 1) {
    if (ntile < N) return stage_dispatch<N - 1>(ntile, S, slot, warp, lane, acc0, acc1);
  }
  stage_compute<SRB, N>(S, slot, reinterpret_cast<const __nv_bfloat16*>(slot + SX_OFF), warp, lane, acc0, acc1);
}

__device__ void stream_consumer(const Params& p, Smem& S, const unsigned char* ring) {
  const int lane = threadIdx.x & 31, warp = WARP_IDX(threadIdx.x);
  const int g = lane >> 2, t = lane & 3;
  uint64_t* const full = S.bars;
  uint64_t* const empty = S.bars + 6;
  for (int q = 0;;) {
    mbar_wait(full + q % SNS, (q / SNS) & 1);
    const int it = S.sinfo[q % SNS];
    if (it < 0) break;
    bool pb;
    int j, ub;
    item_of(S, it, pb, j, ub);
    const int e = S.jE[j], cnt = S.jC[j], st = S.jS[j];
    const int ntile = (cnt + 7) >> 3;
    float acc0[FT_T / 8][4], acc1[FT_T / 8][4];
#pragma unroll
    for (int i = 0; i < FT_T / 8; ++i)
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        acc0[i][k] = 0.f;
        acc1[i][k] = 0.f;
      }
    for (int ks = 0; ks < NKS; ++ks, ++q) {
      const int sl = q % SNS;
      mbar_wait(full + sl, (q / SNS) & 1);
      stage_dispatch<FT_T / 8>(ntile, S, ring + sl * SSTAGE, warp, lane, acc0, acc1);
      __syncwarp();
      if (lane == 0) mbar_arrive1(empty + sl);
    }
    const int rb0 = ub * SROWB + warp, rb1 = rb0 + 8;
    const float gsc = W4A16_BF16W ? 1.f : (pb ? p.gsB[e] : p.gsA[e]) * TWO62;
    if (!pb) {
#if W4A16_BF16W
#pragma unroll
      for (int nt = 0; nt < FT_T / 8; ++nt)
        for (int h = 0; h < 2 && nt < ntile; ++h) {
          const float r[4] = {acc0[nt][2 * h], acc0[nt][2 * h + 1], acc1[nt][2 * h], acc1[nt][2 * h + 1]};
          epi_A(p, st, cnt, nt * 8 + 2 * t, ub * 128 + warp * 16 + 8 * h + g, gsc, r);
        }
#else
#pragma unroll
      for (int nt = 0; nt < FT_T / 8; ++nt)
        if (nt < ntile) {
          epi_A(p, st, cnt, nt * 8 + 2 * t, rb0 * 8 + g, gsc, acc0[nt]);
          if (SRB == 2) epi_A(p, st, cnt, nt * 8 + 2 * t, rb1 * 8 + g, gsc, acc1[nt]);
        }
#endif
      __threadfence();
      __syncwarp();
      if (lane == 0) {
        asm volatile("fence.proxy.async.global;\n" ::: "memory");
        atomicAdd(p.doneA + j, 1);
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < FT_T / 8; ++nt)
        if (nt < ntile) {
          float sq[2];
          epi_B(p, st, cnt, nt * 8 + 2 * t, rb0 * 16 + g, gsc, acc0[nt], sq);
          ss_store(st, cnt, nt * 8 + 2 * t, rb0, sq, g);
          if (SRB == 2) {
            epi_B(p, st, cnt, nt * 8 + 2 * t, rb1 * 16 + g, gsc, acc1[nt], sq);
            ss_store(st, cnt, nt * 8 + 2 * t, rb1, sq, g);
          }
        }
    }
  }
}
// SPDX-SnippetEnd

__device__ __forceinline__ float* ss_cur() {
  return reinterpret_cast<const Smem*>(smem_raw)->ssp;
}
static_assert(NW == 8, "final pass: one warp per top-k slot");
// final pass, token tk: warp s sums route s's slots in fixed order, fr[s] = w * rsqrt(ss / HD + eps)
__device__ __forceinline__ void route_factor(const Params& p, const Smem& S, int tk, float* fr) {
  const int lane = threadIdx.x & 31, s = WARP_IDX(threadIdx.x);
  const int q = S.pos[tk * 8 + s];
  if (q < 0) return;
  const float4* src = reinterpret_cast<const float4*>(ss_cur() + (size_t)q * SS_SLOTS) + 2 * lane;
  const float4 a = __ldcg(src), b = __ldcg(src + 1);
  float v = ((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w));
#pragma unroll
  for (int d = 16; d >= 1; d >>= 1)
    v += __shfl_xor_sync(0xffffffffu, v, d);
  if (lane == 0) fr[s] = __ldg(p.topk_w + tk * 8 + s) * rsqrtf(v * (1.f / HD) + p.eps);
}
static_assert(SS_SLOTS == 32 * 8, "route_factor: 8 slots per lane");
__global__ void __launch_bounds__(NTL, 1) moe_fused(const __grid_constant__ Params p) {
  Smem& S = *reinterpret_cast<Smem*>(smem_raw);
  unsigned char* const ring = smem_raw + RING_OFF;
  const int tid = threadIdx.x;
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  if (tid >= NT) {
    WS_JOIN();
    stream_producer(p, S, ring);
    return;
  }
  for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
  for (int i = tid; i < (W4A16_PRMTSC ? 0 : 256);
       i += NT) {
    const int sgn = i >> 7, ex = (i >> 3) & 15, mt = i & 7;
    uint32_t b;
    if (ex == 15 && mt == 7) {
      b = 0xFFFFu;
    } else {
      float v = ex == 0 ? (float)mt * 0x1p-9f : (1.f + (float)mt * 0.125f) * __int_as_float((ex - 7 + 127) << 23);
      v *= 0x1p64f;
      b = __float_as_uint(sgn ? -v : v) >> 16;
    }
    S.lut[i] = b | (b << 16);
  }
  if (tid == 0) {
    S.sc_off4 = p.sc_off4;
    for (int k = 0; k < 12; ++k)
      mbar_init(S.bars + k, k < 6 ? 1 : NW);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    S.seq = 0;
    const int gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);
    S.gen = gen;
    S.ssp = p.ss;
  }
  route(p, S);
  if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((S.gen + 1) & 1)] = 0;
  WS_JOIN();
  stream_consumer(p, S, ring);
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  CTA_SYNC();
  if (tid == 0) {
    int* bc = p.ctr + 4 + (S.gen & 1);
    __threadfence();
    const int old = atomicAdd(bc, 1);
    if (old == (int)gridDim.x - 1) atomicAdd(p.ctr + 3, 1);
    while (ld_acquire(bc) < (int)gridDim.x)
      __nanosleep(64);
  }
  CTA_SYNC();
  {
    const int G = gridDim.x, i0 = blockIdx.x * NT + tid;
    if (i0 < 2) p.ctr[i0] = 0;
    for (int i = i0; i < JMAX; i += G * NT)
      p.doneA[i] = 0;
  }
  constexpr int FSEG = HD / (NT * 8);
  int fb = 0;  // S.fr buffer of this item
  for (int it = blockIdx.x; it < p.M * FSEG; it += gridDim.x, fb ^= 1) {
    const int tk = it / FSEG, col = (it % FSEG) * (NT * 8) + tid * 8;
    int qv[8];
    float4 yv[8][2];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      qv[s] = S.pos[tk * 8 + s];
#pragma unroll
      for (int h = 0; h < 2; ++h)
        yv[s][h] = qv[s] >= 0 ? __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[s] * HD + col) + h)
                              : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    route_factor(p, S, tk, S.fr[fb]);
    CTA_SYNC();
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      if (qv[s] >= 0) {
        const float r = S.fr[fb][s];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          acc[4 * h] += r * yv[s][h].x;
          acc[4 * h + 1] += r * yv[s][h].y;
          acc[4 * h + 2] += r * yv[s][h].z;
          acc[4 * h + 3] += r * yv[s][h].w;
        }
      }
    }
    uint4 o;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
      (&o.x)[i] = *reinterpret_cast<uint32_t*>(&v);
    }
    *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + col) = o;
  }
}

}  // namespace muse_w4a16_moe

// --- host launcher
/**
 * \brief Muse Spark routed experts (NVFP4 W, BF16 x): persistent cooperative launch, one CTA per SM.
 *
 * out[t] += sum_s topk_w * rms_norm(silu(x@W13^T up) @ W2^T * gscale); FP32 accum.
 * Weights are unit-order packed; one launch handles <= kMaxTokens tokens.
 */
struct MuseSparkW4A16Moe {
  static constexpr int64_t kMaxTokens = muse_w4a16_moe::MMAX;
  static constexpr int64_t kTopK = 8;
  static constexpr int64_t kHidden = muse_w4a16_moe::HD;
  static constexpr int64_t kW13Bytes = (int64_t)muse_w4a16_moe::RB_A * muse_w4a16_moe::UNIT_BYTES;
  static constexpr int64_t kW2Bytes = (int64_t)muse_w4a16_moe::RB_B * muse_w4a16_moe::UNIT_BYTES;
  static constexpr int64_t kWsInts = 8 + 1024;
  static constexpr int64_t kWsFloats =
      (int64_t)muse_w4a16_moe::EMAX * muse_w4a16_moe::SS_SLOTS + (int64_t)muse_w4a16_moe::EMAX * muse_w4a16_moe::HD;
  static constexpr int64_t kWsBf16 = (int64_t)muse_w4a16_moe::EMAX * muse_w4a16_moe::ID;
  static_assert(muse_w4a16_moe::JMAX <= 1024, "per-job counters");

  static void encode_weight_map(CUtensorMap* map, const void* base, int64_t blocks) {
    using namespace host;
    namespace k = muse_w4a16_moe;
#if W4A16_BF16W  // [blocks * 16 rows, K] bf16, box 128 rows x 64 K
    const cuuint64_t gdim[2] = {k::HD, static_cast<cuuint64_t>(blocks) * 16}, gstride[1] = {k::HD * 2};
    const cuuint32_t box[2] = {k::KS, 128}, estride[2] = {1, 1};
    const CUresult res = cuTensorMapEncodeTiled(map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(base),
        gdim, gstride, box, estride, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
#else
    constexpr cuuint32_t half = k::PIECE_BYTES / 16;
    const cuuint64_t gdim[3] = {half, 2 * k::NKS, static_cast<cuuint64_t>(blocks)};
    const cuuint64_t gstride[2] = {k::PIECE_BYTES / 2, k::UNIT_BYTES};
    const cuuint32_t box[3] = {half, 2, k::SROWB}, estride[3] = {1, 1, 1};
    const CUresult res = cuTensorMapEncodeTiled(
        map,
        CU_TENSOR_MAP_DATA_TYPE_UINT64,
        3,
        const_cast<void*>(base),
        gdim,
        gstride,
        box,
        estride,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_NONE,
#endif
        CU_TENSOR_MAP_L2_PROMOTION_NONE,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    RuntimeCheck(res == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", static_cast<int>(res));
  }

  /**
   * \param w13           uint8 [E, kW13Bytes]: packed gate/up codes + block scales
   * \param w2            uint8 [E, kW2Bytes]: packed down codes + block scales
   * \param scale_offset  W4A16_SC6: the byte added to every stored 6-bit block scale
   * \param w13_scale_2   fp32 [E]: GEMM1 global scale
   * \param w2_scale_2    fp32 [E]: GEMM2 global scale
   * \param scale_lut     int32 [256]: e4m3 byte -> bf16x2 fallback decode
   * \param norm_weight   bf16 [kHidden]: post-expert RMSNorm weight
   * \param ws_i32 / ws_f32 / ws_bf16  persistent workspace, zeroed once
   * \param x             bf16 [M, kHidden], M <= kMaxTokens
   * \param topk_ids      int32 [M, kTopK]: non-local ids are skipped
   * \param topk_weights  fp32 [M, kTopK]
   * \param out           bf16 [M, kHidden]
   */
  static void
  run(const tvm::ffi::TensorView w13,
      const tvm::ffi::TensorView w2,
      const tvm::ffi::TensorView w13_scale_2,
      const tvm::ffi::TensorView w2_scale_2,
      const tvm::ffi::TensorView scale_lut,
      const tvm::ffi::TensorView norm_weight,
      const tvm::ffi::TensorView ws_i32,
      const tvm::ffi::TensorView ws_f32,
      const tvm::ffi::TensorView ws_bf16,
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView topk_ids,
      const tvm::ffi::TensorView topk_weights,
      const tvm::ffi::TensorView out,
      int64_t local_expert_offset,
      int64_t scale_offset,
      double eps) {
    using namespace host;
    namespace k = muse_w4a16_moe;

    auto E = SymbolicSize{"num_local_experts"};
    auto M = SymbolicSize{"num_tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({E, kW13Bytes}).with_dtype<uint8_t>().with_device(device).ensure_alignment(16).verify(w13);
    TensorMatcher({E, kW2Bytes}).with_dtype<uint8_t>().with_device(device).ensure_alignment(16).verify(w2);
    TensorMatcher({E}).with_dtype<fp32_t>().with_device(device).verify(w13_scale_2).verify(w2_scale_2);
    TensorMatcher({256}).with_dtype<int32_t>().with_device(device).verify(scale_lut);
    TensorMatcher({kHidden}).with_dtype<bf16_t>().with_device(device).verify(norm_weight);
    TensorMatcher({kWsInts}).with_dtype<int32_t>().with_device(device).ensure_alignment(16).verify(ws_i32);
    TensorMatcher({kWsFloats}).with_dtype<fp32_t>().with_device(device).ensure_alignment(16).verify(ws_f32);
    TensorMatcher({kWsBf16}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(ws_bf16);
    TensorMatcher({M, kHidden}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(x).verify(out);
    TensorMatcher({M, kTopK}).with_dtype<int32_t>().with_device(device).ensure_alignment(16).verify(topk_ids);
    TensorMatcher({M, kTopK}).with_dtype<fp32_t>().with_device(device).verify(topk_weights);

    const int64_t num_tokens = M.unwrap();
    const int64_t num_local = E.unwrap();
    CHECK_HOST(num_tokens > 0 && num_tokens <= kMaxTokens)
        << "muse_spark_w4a16_moe: 1 <= num_tokens <= " << kMaxTokens << " per launch, got " << num_tokens;
    CHECK_HOST(!W4A16_SC6 || (scale_offset >= 0 && scale_offset <= 0xFF - 63))
        << "muse_spark_w4a16_moe: 6-bit block scales need an offset in [0, 192], got " << scale_offset;

    k::Params p{};
    p.gsA = static_cast<const float*>(w13_scale_2.data_ptr());
    p.gsB = static_cast<const float*>(w2_scale_2.data_ptr());
    p.lut = static_cast<const uint32_t*>(scale_lut.data_ptr());
    p.normw = static_cast<const __nv_bfloat16*>(norm_weight.data_ptr());
    p.wAu = static_cast<const unsigned char*>(w13.data_ptr());
    p.wBu = static_cast<const unsigned char*>(w2.data_ptr());
    encode_weight_map(&p.mapA, p.wAu, num_local * k::RB_A);
    encode_weight_map(&p.mapB, p.wBu, num_local * k::RB_B);
    p.sc_off4 = W4A16_SC6 ? static_cast<uint32_t>(scale_offset) * 0x01010101u : 0u;
    p.eps = static_cast<float>(eps);
    p.x = static_cast<const __nv_bfloat16*>(x.data_ptr());
    p.topk_ids = static_cast<const int*>(topk_ids.data_ptr());
    p.topk_w = static_cast<const float*>(topk_weights.data_ptr());
    p.M = static_cast<int>(num_tokens);
    p.lo = static_cast<int>(local_expert_offset);
    p.nloc = static_cast<int>(num_local);
    int* ib = static_cast<int*>(ws_i32.data_ptr());
    p.ctr = ib;
    p.doneA = ib + 8;
    p.ss = static_cast<float*>(ws_f32.data_ptr());
    p.ybuf = p.ss + (size_t)k::EMAX * k::SS_SLOTS;
    p.inter = static_cast<__nv_bfloat16*>(ws_bf16.data_ptr());
    p.out = static_cast<__nv_bfloat16*>(out.data_ptr());

    const DLDevice dev = device.unwrap();
    const size_t smem = (size_t)k::RING_OFF + (size_t)k::SNS * k::SSTAGE;
    static const bool attr_set = [smem] {
      CHECK_CUDA(cudaFuncSetAttribute(k::moe_fused, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
      int blocks = 0;
      CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, k::moe_fused, k::NTL, smem));
      CHECK_HOST(blocks >= 1) << "muse_spark_w4a16_moe: one CTA does not fit on an SM (smem " << smem << " B)";
      return true;
    }();
    (void)attr_set;

    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(runtime::get_sm_count(dev.device_id));
    cfg.blockDim = dim3(k::NTL);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = LaunchKernel::resolve_device(dev);
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeCooperative;
    attrs[0].val.cooperative = 1;
    cfg.attrs = attrs;
    cfg.numAttrs = 1;
    CHECK_CUDA(cudaLaunchKernelEx(&cfg, k::moe_fused, p));
  }
};

}  // namespace
}  // namespace sglang
