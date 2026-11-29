"""Prefill attention for Muse Spark's full-attention layers on Hopper: FP8 wgmma kernels over the paged cache.

For a batch of requests that each extend by the same number of tokens, after the cache write:

    out = softmax(q K^T * scale) V        causal, every cached key attended

the same result FA3 returns on this path. Two launches (three when the key range is split): a staging kernel
copies each request's keys and values from the paged E4M3 cache into 128-key tiles laid out for the tensor
cores, then one CTA per (16 query tokens, KV head) streams those tiles through a shared-memory ring: S = Q K^T as
an FP8 wgmma, an online softmax in FP32, P rounded to E4M3 for the P.V wgmma. Precision matches FA3 over an FP8
cache: queries and probabilities in E4M3, FP32 accumulation, BF16 output.

The kernels, their launchers and the split heuristic are from vjeux/okc-2026 (https://github.com/vjeux/okc-2026,
commit f35a41e, muse_prefill_layer.py), Copyright vjeux, licensed under the Apache License, Version 2.0.
Changes: only the attention part is taken, built after the expert-GEMM source it shares helpers with (carried
by muse_spark_grouped_moe); ATTN_RAW_OUT (marked edits) skips the fused output norm and gate, which the model
applies after attention; the loader and the entry point, which take SGLang's attention metadata, are new.
"""

import hashlib
import tempfile

import torch

HQ, HKV, HD = 16, 2, 64        # heads per rank the kernels are written for
MIN_Q_LEN = 64                 # shorter blocks stay on FA3; arbitrary, below the shapes the kernels were tuned on
LOG2E = 1.4426950408889634
VARIANT = 43                   # the reference's pick for full attention: 3 consumer warpgroups
ATTN_ASTAGES = 4               # must match `#define ATTN_ASTAGES` in the CUDA source
ATTN_SMEM = 1024 + 1024 + 4096 * 3 + ATTN_ASTAGES * (8192 + 72 * 128)
ATTN_VARIANTS = {VARIANT: (3, 0)}   # (consumer warpgroups, FMA-pipe exponentials); sizes the split heuristic
ATTN_Q_ROWS_PER_WARPGROUP = 8
ATTN_KEY_TILE = 128
ATTN_MAX_SPLITS = 16
ATTN_SPLIT_PENALTY = 0.02
ATTN_SPLIT_MODE = 1
ATTN_SPLIT_SLOT = HD + 2       # per (split, token, head) partial: 64 unnormalised O + max + sum

ATTN_CUDA_SRC = r'''
#define ATTN_RAW_OUT 1  // plain attention output: the model applies the output norm and gate

// FP8 prefill attention for Muse Spark (hdim 64, 16 q heads / 2 kv heads), fused output RMSNorm * sigmoid(gate).
// Appended after moe_gemm.cu (uses its helpers).
//
// attn_prep_kernel gathers each request's attended keys/values from the paged cache into per-(request, kv head,
// 128-key tile) blocks: K tiles in the 64B-swizzled K-major layout; V tiles transposed (72 rows x 128 keys, 128B
// swizzle) with the keys permuted inside each 32-key chunk so that the QK^T accumulator registers are directly the
// FP8 A operand of the P.V wgmma, plus a row of ones (row 64) so the tensor core also sums P (the softmax
// denominator, exactly over the FP8-rounded P that multiplies V).
//
// attn_fwd_kernel: one CTA = 16 query tokens x the 8 query heads of one kv head (128 rows); 2 consumer warpgroups
// (64 rows each) + 1 producer warp streaming K/V tiles with bulk copies into a 4-stage ring. Per tile and
// warpgroup: S = Q K^T (FP8 wgmma) -> mask -> online softmax (P scaled by 2^8 like FA3) -> P.V (FP8 wgmma).
// EXPMODE n >= 0: n of each thread's 64 exponentials per tile as an FMA-pipe polynomial, the rest on the MUFU;
// -1: exp2 on f16 pairs converted straight to FP8 pairs. P is rounded to E4M3 for the P.V MMA in every mode.
DEVI void wgmma_fp8_ss_n128(float* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
    "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),
    "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
    "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]),
    "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]),
    "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]),
    "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]),
    "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "l"(da), "l"(db), "r"(scale_d));
}


DEVI void wgmma_fp8_rs_n72(float* d, const uint32_t* a, uint64_t db, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%36, %37, %38, %39}, %40, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
    "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),
    "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
    "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]),
    "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale_d));
}


DEVI void wgmma_fp8_ss_n64(float* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
    "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),
    "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
    "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "l"(da), "l"(db), "r"(scale_d));
}


namespace okc_attn {
using namespace okc_moe;

constexpr int NK = 128;                   // keys per tile
constexpr int TILE_K = NK * 64;           // 8 KB
constexpr int VROWS = 72;                 // 64 head dims + the ones row (+ 7 zero rows)
constexpr int TILE_V = VROWS * NK;        // 9 KB
constexpr int STAGE = TILE_K + TILE_V;    // 17 KB (1024-aligned)
#define ATTN_ASTAGES 4
constexpr int ASTAGES = ATTN_ASTAGES;
#define ATTN_VOTEMAX 1  // exp-turn softmax: skip the row-max shuffles and rescale exps when a warp's maxima did not grow
#define ATTN_VOTEMAX_ALL 0  // the same in the other softmax paths (slower for the sliding-window variant 8)
#define ATTN_GATE_PF 1
#define ATTN_RR_HAND2 48  // early hand-off point (exps per thread) of the non-pipelined RR step (variants 41/42: slower than 8 on sliding)


// grid (ntk * HALVES, 2, B), block 256; HALVES = 2: each block stages one 64-key half of a tile (short windows: more
// blocks in flight)
// ---- programmatic dependent launch: every kernel lets its successor launch as soon as all of its blocks
// are running, and waits for its predecessor's results before touching global memory (a no-op when the kernel was not
// launched with the PDL attribute) ----
__device__ __forceinline__ void pdl_enter_attn() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
}
__device__ __forceinline__ void pdl_trigger_attn() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
__device__ __forceinline__ void pdl_wait_attn() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}
// ATTN_EARLY_Q: the K/V staging kernels let the attention kernel launch only after their own wait (so qk_prep, which
// writes Q, is complete), and the attention kernel waits for the staged K/V in its producer only: barrier setup and the
// consumers' Q staging overlap the staging kernel.
#define ATTN_EARLY_Q 1  // (Oct 26: search +0.06..0.09% on v113; the staging kernel triggers only after its own wait, so Q is complete)
__device__ __forceinline__ void pdl_enter_prep() {
  if constexpr (ATTN_EARLY_Q) {
    pdl_wait_attn();
    pdl_trigger_attn();
  } else {
    pdl_enter_attn();
  }
}

template <int HALVES>
__global__ void __launch_bounds__(256) attn_prep_kernel(const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
                                                        const int* __restrict__ page_table, int max_pages, int page,
                                                        const int* __restrict__ seq_lens, int L, int window, int ntk,
                                                        uint8_t* __restrict__ kt, uint8_t* __restrict__ vt, int part = 0) {
  pdl_enter_prep();
  const int tile = blockIdx.x / HALVES, hf = blockIdx.x % HALVES, h = blockIdx.y, b = blockIdx.z;
  constexpr int NKH = NK / HALVES;  // keys staged by this block
  const int seq = seq_lens[b];
  const int first = window ? max(0, seq - window + 1) : 0;
  const int nk = seq + L - first;
  if (tile * NK >= nk) return;
  // part 1: only tiles made entirely of keys already in the cache before this call (they need nothing from this
  // call's qk_prep, so they are staged on a side stream during the qkv GEMM); part 2: the rest; part 0: all
  if (part && ((part == 1) != (tile < (seq - first) / NK))) return;
  constexpr int VPS = 68;  // padded rows (17 words): the transposing LDS.32 reads of 4 keys hit different banks
  __shared__ __align__(16) uint8_t vs[NK * VPS];
  const size_t tb = ((size_t)(b * 2 + h) * ntk + tile);
  uint8_t* ko = kt + tb * TILE_K;
  uint8_t* vo = vt + tb * TILE_V;
  for (int i = threadIdx.x; i < NKH * 4; i += 256) {
    const int r = hf * NKH + (i >> 2), c = i & 3;
    const int j = tile * NK + r;
    uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
    if (j < nk) {
      const int pos = first + j;
      const long row = (long)page_table[(long)b * max_pages + pos / page] * page + pos % page;
      kv = *reinterpret_cast<const uint4*>(kc + row * 128 + h * 64 + c * 16);
      vv = *reinterpret_cast<const uint4*>(vc + row * 128 + h * 64 + c * 16);
    }
    *reinterpret_cast<uint4*>(ko + r * 64 + ((c ^ ((r >> 1) & 3)) << 4)) = kv;
    uint32_t* vw = reinterpret_cast<uint32_t*>(vs + r * VPS + c * 16);
    vw[0] = vv.x; vw[1] = vv.y; vw[2] = vv.z; vw[3] = vv.w;
  }
  __syncthreads();
  // V^T by register 4x4 byte transposes (as attn_prep2): this block's chunks cc of 16 dim groups, then the ones and
  // zero rows
  for (int i = threadIdx.x; i < 16 * (8 / HALVES); i += 256) {
    const int dg = i / (8 / HALVES), cc = hf * (8 / HALVES) + i % (8 / HALVES);
    const int d0 = 4 * dg, kb = (cc >> 1) * 32 + (cc & 1) * 16;
    uint32_t w[4][4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const uint32_t* r0 = reinterpret_cast<const uint32_t*>(vs + (kb + 2 * q) * VPS + d0);
      const uint32_t a0 = r0[0], a1 = r0[VPS / 4], a2 = r0[8 * VPS / 4], a3 = r0[9 * VPS / 4];
      const uint32_t t0 = __byte_perm(a0, a1, 0x5140), t1 = __byte_perm(a2, a3, 0x5140);
      const uint32_t t2 = __byte_perm(a0, a1, 0x7362), t3 = __byte_perm(a2, a3, 0x7362);
      w[0][q] = __byte_perm(t0, t1, 0x5410);
      w[1][q] = __byte_perm(t0, t1, 0x7632);
      w[2][q] = __byte_perm(t2, t3, 0x5410);
      w[3][q] = __byte_perm(t2, t3, 0x7632);
    }
#pragma unroll
    for (int dd = 0; dd < 4; ++dd) {
      const int d = d0 + dd;
      *reinterpret_cast<uint4*>(vo + d * 128 + ((cc ^ (d & 7)) << 4)) = make_uint4(w[dd][0], w[dd][1], w[dd][2], w[dd][3]);
    }
  }
  for (int i = threadIdx.x; i < 8 * (8 / HALVES); i += 256) {
    const int d = 64 + i / (8 / HALVES), cc = hf * (8 / HALVES) + i % (8 / HALVES);
    const uint32_t one = d == 64 ? 0x38383838u : 0u;  // e4m3 1.0
    *reinterpret_cast<uint4*>(vo + d * 128 + ((cc ^ (d & 7)) << 4)) = make_uint4(one, one, one, one);
  }
}

// grid (ntk, 1, B), block 256: both heads of a 128-key tile per block (full 128-byte cache rows, one page-table read per
// key); V goes through shared memory with a 68-byte row pitch so the byte transpose reads are bank-conflict free
__global__ void __launch_bounds__(256) attn_prep2_kernel(const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
                                                         const int* __restrict__ page_table, int max_pages, int page,
                                                         const int* __restrict__ seq_lens, int L, int window, int ntk,
                                                         uint8_t* __restrict__ kt, uint8_t* __restrict__ vt, int part = 0) {
  pdl_enter_prep();
  const int tile = blockIdx.x, b = blockIdx.z;
  const int seq = seq_lens[b];
  const int first = window ? max(0, seq - window + 1) : 0;
  const int nk = seq + L - first;
  if (tile * NK >= nk) return;
  if (part && ((part == 1) != (tile < (seq - first) / NK))) return;  // (see attn_prep_kernel)
  constexpr int VP = 68;
  __shared__ __align__(16) uint8_t vs[2][NK * VP];
  // 128 keys x 8 chunks of 16 bytes (chunks 0-3: head 0, 4-7: head 1)
  // (explicitly batching a thread's 4 page lookups and 8 row loads measured slower: 12.0 -> 13.4 us at turn-1 full)
  for (int i = threadIdx.x; i < NK * 8; i += 256) {
    const int r = i >> 3, c8 = i & 7, h = c8 >> 2, c = c8 & 3;
    const int j = tile * NK + r;
    uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
    if (j < nk) {
      const int pos = first + j;
      const long row = (long)page_table[(long)b * max_pages + pos / page] * page + pos % page;
      kv = *reinterpret_cast<const uint4*>(kc + row * 128 + c8 * 16);
      vv = *reinterpret_cast<const uint4*>(vc + row * 128 + c8 * 16);
    }
    uint8_t* ko = kt + ((size_t)(b * 2 + h) * ntk + tile) * TILE_K;
    *reinterpret_cast<uint4*>(ko + r * 64 + ((c ^ ((r >> 1) & 3)) << 4)) = kv;
    uint32_t* vw = reinterpret_cast<uint32_t*>(vs[h] + r * VP + c * 16);  // 4-byte aligned (68 = 17 words)
    vw[0] = vv.x; vw[1] = vv.y; vw[2] = vv.z; vw[3] = vv.w;
  }
  __syncthreads();
  // V^T by 4x4 byte transposes in registers: thread (h, dims 4dg..4dg+3, chunk cc) reads, for each of the chunk's 4
  // words q, the 4 keys' 4-dim words (LDS.32) and transposes them with 8 PRMTs into 4 dims' words of 4 keys
  {
    const int h = threadIdx.x >> 7, dg = (threadIdx.x >> 3) & 15, cc = threadIdx.x & 7;
    const int d0 = 4 * dg;
    const int kb = (cc >> 1) * 32 + (cc & 1) * 16;
    uint32_t w[4][4];  // [dim dd][word q]
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const uint32_t* r0 = reinterpret_cast<const uint32_t*>(vs[h] + (kb + 2 * q) * VP + d0);
      const uint32_t a0 = r0[0], a1 = r0[VP / 4], a2 = r0[8 * VP / 4], a3 = r0[9 * VP / 4];  // keys 2q, 2q+1, 2q+8, 2q+9
      const uint32_t t0 = __byte_perm(a0, a1, 0x5140), t1 = __byte_perm(a2, a3, 0x5140);
      const uint32_t t2 = __byte_perm(a0, a1, 0x7362), t3 = __byte_perm(a2, a3, 0x7362);
      w[0][q] = __byte_perm(t0, t1, 0x5410);
      w[1][q] = __byte_perm(t0, t1, 0x7632);
      w[2][q] = __byte_perm(t2, t3, 0x5410);
      w[3][q] = __byte_perm(t2, t3, 0x7632);
    }
    uint8_t* vo = vt + ((size_t)(b * 2 + h) * ntk + tile) * TILE_V;
#pragma unroll
    for (int dd = 0; dd < 4; ++dd) {
      const int d = d0 + dd;
      *reinterpret_cast<uint4*>(vo + d * 128 + ((cc ^ (d & 7)) << 4)) = make_uint4(w[dd][0], w[dd][1], w[dd][2], w[dd][3]);
    }
    // the ones row (d = 64) and 7 zero rows: 2 heads x 8 rows x 8 chunks = 128 stores
    if (threadIdx.x < 128) {
      const int hh = threadIdx.x >> 6, dr = 64 + ((threadIdx.x >> 3) & 7), c2 = threadIdx.x & 7;
      const uint32_t one = dr == 64 ? 0x38383838u : 0u;  // e4m3 1.0
      uint8_t* vo2 = vt + ((size_t)(b * 2 + hh) * ntk + tile) * TILE_V;
      *reinterpret_cast<uint4*>(vo2 + dr * 128 + ((c2 ^ (dr & 7)) << 4)) = make_uint4(one, one, one, one);
    }
  }
}

struct AttnArgs {
  const uint8_t* q;         // [T, 16, 64] e4m3
  const uint8_t* kt;
  const uint8_t* vt;
  const int* seq_lens;
  const __nv_bfloat16* qkv; // [T, 2304]: gate at 1280 + head*64
  __nv_bfloat16* out;       // [T, 1024]
  int L, window, ntk, nqb;
  float c;                  // softmax scale * k_scale * log2(e)
  float v_scale;
  int nsplit;               // key-range splits (grid.y = 2 * nsplit); > 1 writes partials to ws
  float* ws;                // [nsplit, T, 16, 66] fp32: O (64, unnormalized), m, l
  int zero;                 // always 0: the first QK k-step's scale-d, opaque to the compiler
  const uint8_t* pf;        // ATTN_PF: the next GEMM's weight, prefetched into L2 by the producers (nullptr: none)
  unsigned long long pf_bytes;
  int sk;                   // stream-K (attn_fwd_sk_kernel): the grid size G; 0 otherwise
  int nb;                   // stream-K: batch count
  int* skbuf;               // stream-K: [0] = W (tiles per CTA), [1 .. npairs+1] = pair prefix, then each CTA's first pair
};
#define ATTN_PF 0  // (Oct 26 03:12: o-proj weight prefetch during the attention: no change, off)

DEVI uint64_t desc_sw64(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(512 >> 4) << 32;  // 8 rows x 64 B
  d |= (uint64_t)2 << 62;           // SWIZZLE_64B
  return d;
}


DEVI uint32_t pack_e4m3x4(float p0, float p1, float p2, float p3) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(p1), "f"(p0));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(p3), "f"(p2));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}

// e4m3 bytes of 2^y0..2^y3 (low to high) via f16 pairs: one MUFU op per two exponentials
DEVI uint32_t exp2_e4m3x4(float y0, float y1, float y2, float y3) {
  uint32_t h01, h23;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(h01) : "f"(y1), "f"(y0));
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(h23) : "f"(y3), "f"(y2));
  asm("ex2.approx.f16x2 %0, %0;" : "+r"(h01));
  asm("ex2.approx.f16x2 %0, %0;" : "+r"(h23));
  uint16_t b01, b23;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(b01) : "r"(h01));
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(b23) : "r"(h23));
  return (uint32_t)b01 | ((uint32_t)b23 << 16);
}

// 2^y on the FMA pipe (FA4-style): round-to-nearest split, degree-3 minimax on [-0.5, 0.5], exponent add.
DEVI float exp2_poly(float y) {
  y = fmaxf(y, -127.f);
  const float jm = y + 12582912.f;  // 1.5 * 2^23: integer part lands in the mantissa
  const float j = jm - 12582912.f;
  const float f = y - j;            // [-0.5, 0.5]
  float pf = fmaf(f, 0.0555041086648216f, 0.2402264923172690f);
  pf = fmaf(pf, f, 0.6931472028550421f);
  pf = fmaf(pf, f, 1.0f);
  return __int_as_float(__float_as_int(pf) + (__float_as_int(jm) << 23));
}


template <int N>
DEVI void fence_f(float* r) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i])::"memory");
}
template <int N>
DEVI void fence_u(uint32_t* r) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(r[i])::"memory");
}

// P = exp2(s * c - (m * c - ATTN_POFF)): P is 2^ATTN_POFF at the running maximum, rounded to e4m3 (max 448). Every
// softmax path (masked or not, split partials) must use the same offset: O and l carry the same 2^ATTN_POFF factor.
#define ATTN_POFF 8.f
// Late-max (exp-turn path, unmasked tiles): no row maximum before the exps. P is computed against the running
// maximum of earlier tiles, packed, then tested on the packed bytes: a byte of 0x7E (P >= ~432, or saturated) means a
// score jumped past the headroom (448 / 2^ATTN_POFF); only then (and on the first tile, whose running maximum is
// -1e30) the warp takes the exact path: row maxima, rescale factors, and the tile's P again from the fp32 scores.
// P below 448 against a stale maximum is still exact softmax arithmetic (O and l share the reference).
struct AttnState {
  float o[36];  // columns 0..63: O; column 64: the softmax denominator (ones row of V)
  float mA, mB;
  int nready;   // ATTN_EARLY_TEST: the next tile's K/V barrier already tested complete
};
__device__ int* g_attn_cnt;  // per (batch, query block, kv head) arrival counters (zeroed at prepare; reset by the merger)
struct AttnCtx {
  const AttnArgs& p;
  uint8_t* qs;
  uint8_t* ring;
  uint32_t bars;
  int wg, w, lane, g, t4;
  int kmaxA, kmaxB, kminA, kminB, nk, L, q_first, q_last, t_begin, t_end;
  uint64_t dq, dk0, dv0;  // wgmma descriptors of this warpgroup's Q tile and of stage 0's K / V tiles
  int t_ring;             // the tile that sits in ring position 0 (t_begin, or earlier for later stream-K segments)
};

DEVI int stage_of(const AttnCtx& cx, int t) { return (t - cx.t_ring) % ASTAGES; }
DEVI uint32_t phase_of(const AttnCtx& cx, int t) { return ((t - cx.t_ring) / ASTAGES) & 1; }


DEVI void issue_qk(const AttnCtx& cx, float* sacc, int stage) {
  uint8_t* kst = cx.ring + stage * STAGE;
  const uint64_t dq = desc_sw64(smem_u32(cx.qs + cx.wg * 64 * 64));
  const uint64_t dk = desc_sw64(smem_u32(kst));
  fence_f<64>(sacc);
  wg_fence();
  wgmma_fp8_ss_n128(sacc, dq, dk, cx.p.zero);
  wgmma_fp8_ss_n128(sacc, dq + 2, dk + 2, 1);
  wg_commit();
  fence_f<64>(sacc);
}


// one key tile, sequential within the warpgroup (QK -> softmax -> P.V); the two consumer warpgroups overlap each
// other's softmax with their MMAs.
// EXPMODE: -1 = exp2 on f16 pairs; 0..64 = that many of each thread's 64 exponentials per tile on the FMA pipe
DEVI void named_bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory"); }

// RR: the consumer warpgroups take turns on the softmax (named barriers 4..4+NWG-1), so each softmax has the SM's
// exp2 units to itself while the other warpgroups run their QK^T / P.V on the tensor cores.
template <int EXPMODE, bool OVL, int RR = 0>
DEVI void attn_step(const AttnCtx& cx, AttnState& st, float* sacc, int t) {
  const AttnArgs& p = cx.p;
  const int scu = stage_of(cx, t);
  if (!OVL) {  // OVL: S(t) was computed by the previous step (issued together with its P.V)
    mbar_wait(cx.bars + 8 * scu, phase_of(cx, t));
    issue_qk(cx, sacc, scu);
    wg_wait<0>();
  }
  const int k0 = t * NK;
  const int L = cx.L, nk = cx.nk;
  const bool need_mask = (k0 + NK - 1 > nk - L + cx.q_first) || (p.window && k0 < nk - L + cx.q_last - p.window + 1);
  if (need_mask) {
#pragma unroll
    for (int jj = 0; jj < 16; ++jj) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int key = k0 + 8 * jj + 2 * cx.t4 + e;
        if (key > cx.kmaxA || key < cx.kminA) sacc[4 * jj + e] = -INFINITY;
        if (key > cx.kmaxB || key < cx.kminB) sacc[4 * jj + 2 + e] = -INFINITY;
      }
    }
  }
  const float c = p.c;
  // tree reductions (short dependency chains): row A = elements 4jj, 4jj+1; row B = 4jj+2, 4jj+3
#define MX4(o) fmaxf(fmaxf(sacc[(o)], sacc[(o) + 1]), fmaxf(sacc[(o) + 4], sacc[(o) + 5]))
  const float a0 = fmaxf(MX4(0), MX4(8)), a1 = fmaxf(MX4(16), MX4(24)), a2 = fmaxf(MX4(32), MX4(40)), a3 = fmaxf(MX4(48), MX4(56));
  const float b0 = fmaxf(MX4(2), MX4(10)), b1 = fmaxf(MX4(18), MX4(26)), b2 = fmaxf(MX4(34), MX4(42)), b3 = fmaxf(MX4(50), MX4(58));
#undef MX4
  float tmA = fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)), tmB = fmaxf(fmaxf(b0, b1), fmaxf(b2, b3));
  float nmA = st.mA, nmB = st.mB;
  float scA = 1.f, scB = 1.f;
  // exact skip: when no lane's local maximum exceeds its row's running maximum, every row of this warp keeps
  // its maximum (rescale 1): no shuffles and no rescale exps on the exp2 units
  if (!ATTN_VOTEMAX_ALL || __any_sync(0xffffffffu, (tmA > st.mA) || (tmB > st.mB))) {
    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 1));
    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 2));
    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 1));
    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 2));
    nmA = fmaxf(st.mA, tmA); nmB = fmaxf(st.mB, tmB);
    scA = exp2f((st.mA - nmA) * c); scB = exp2f((st.mB - nmB) * c);
    st.mA = nmA; st.mB = nmB;
  }
  const float offA = nmA * c - ATTN_POFF, offB = nmB * c - ATTN_POFF;
  uint32_t pa[4][4];
  if constexpr (EXPMODE < 0) {
#pragma unroll
    for (int cc = 0; cc < 4; ++cc) {
      const float* x = sacc + 16 * cc;
      pa[cc][0] = exp2_e4m3x4(fmaf(x[0], c, -offA), fmaf(x[1], c, -offA), fmaf(x[4], c, -offA), fmaf(x[5], c, -offA));
      pa[cc][1] = exp2_e4m3x4(fmaf(x[2], c, -offB), fmaf(x[3], c, -offB), fmaf(x[6], c, -offB), fmaf(x[7], c, -offB));
      pa[cc][2] = exp2_e4m3x4(fmaf(x[8], c, -offA), fmaf(x[9], c, -offA), fmaf(x[12], c, -offA), fmaf(x[13], c, -offA));
      pa[cc][3] = exp2_e4m3x4(fmaf(x[10], c, -offB), fmaf(x[11], c, -offB), fmaf(x[14], c, -offB), fmaf(x[15], c, -offB));
    }
  } else {
    // RR: the warpgroups take turns on the exp2 units for the exp loop only (the max before it and the FP8 packing
    // after it run outside the turn), so the SM's MUFU pipe always has one warpgroup's exps to issue
    if constexpr (RR > 1) {
      named_bar_sync(4 + cx.wg, 256);
      fence_f<64>(sacc);
    }
#pragma unroll
    for (int jj = 0; jj < 16; ++jj) {
      if (4 * jj < EXPMODE) {
        sacc[4 * jj] = exp2_poly(fmaf(sacc[4 * jj], c, -offA));
        sacc[4 * jj + 1] = exp2_poly(fmaf(sacc[4 * jj + 1], c, -offA));
        sacc[4 * jj + 2] = exp2_poly(fmaf(sacc[4 * jj + 2], c, -offB));
        sacc[4 * jj + 3] = exp2_poly(fmaf(sacc[4 * jj + 3], c, -offB));
      } else {
        sacc[4 * jj] = exp2f(fmaf(sacc[4 * jj], c, -offA));
        sacc[4 * jj + 1] = exp2f(fmaf(sacc[4 * jj + 1], c, -offA));
        sacc[4 * jj + 2] = exp2f(fmaf(sacc[4 * jj + 2], c, -offB));
        sacc[4 * jj + 3] = exp2f(fmaf(sacc[4 * jj + 3], c, -offB));
      }
      if constexpr (RR > 1 && ATTN_RR_HAND2 < 64) {
        if (4 * jj + 4 == ATTN_RR_HAND2) {  // early hand-off: the next warpgroup's turn starts now
          fence_f<ATTN_RR_HAND2>(sacc);
          named_bar_arrive(4 + (cx.wg + 1 == RR ? 0 : cx.wg + 1), 256);
        }
      }
    }
    if constexpr (RR > 1) {
      if constexpr (ATTN_RR_HAND2 >= 64) {
        fence_f<64>(sacc);
        named_bar_arrive(4 + (cx.wg + 1 == RR ? 0 : cx.wg + 1), 256);  // the next warpgroup's turn
      }
    }
#pragma unroll
    for (int cc = 0; cc < 4; ++cc) {
      const float* x = sacc + 16 * cc;
      pa[cc][0] = pack_e4m3x4(x[0], x[1], x[4], x[5]);
      pa[cc][1] = pack_e4m3x4(x[2], x[3], x[6], x[7]);
      pa[cc][2] = pack_e4m3x4(x[8], x[9], x[12], x[13]);
      pa[cc][3] = pack_e4m3x4(x[10], x[11], x[14], x[15]);
    }
  }
  if (!__all_sync(0xffffffffu, scA == 1.f && scB == 1.f)) {  // the running max rarely moves after a few tiles
#pragma unroll
    for (int jj = 0; jj < 9; ++jj) {
      st.o[4 * jj] *= scA; st.o[4 * jj + 1] *= scA;
      st.o[4 * jj + 2] *= scB; st.o[4 * jj + 3] *= scB;
    }
  }
  uint8_t* vst = cx.ring + scu * STAGE + TILE_K;
  const uint64_t dv = desc_sw128(smem_u32(vst));
  fence_u<16>(&pa[0][0]);
  fence_f<36>(st.o);
  wg_fence();
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) wgmma_fp8_rs_n72(st.o, pa[cc], dv + 2 * cc, 1);
  wg_commit();
  fence_f<36>(st.o);
  if (OVL && t + 1 <= cx.t_end) {  // the next tile's QK^T runs on the tensor cores together with this P.V
    const int sn = stage_of(cx, t + 1);
    mbar_wait(cx.bars + 8 * sn, phase_of(cx, t + 1));
    issue_qk(cx, sacc, sn);
  }
  wg_wait<0>();
  __syncwarp();
  if (cx.lane == 0) mbar_arrive(cx.bars + 8 * ASTAGES + 8 * scu);
}

// ---------------- half tiles: each 128-key stage in two 64-key steps ----------------
// S and P are half as large (32 + 8 registers), so four consumer warpgroups fit the register file: more warps per
// scheduler keep the exp2 units busy while other warpgroups wait on their MMAs.
DEVI void issue_qk_h(const AttnCtx& cx, float* sacc, int stage, int h) {
  uint8_t* kst = cx.ring + stage * STAGE + h * 64 * 64;
  uint64_t dq0 = desc_sw64(smem_u32(cx.qs + cx.wg * 64 * 64));
  uint64_t dk0 = desc_sw64(smem_u32(kst));
  uint64_t dq1 = dq0 + 2, dk1 = dk0 + 2;
  // both k-steps' descriptors exist before the pipeline stage opens (a descriptor register rewritten between the two
  // wgmmas serializes every wgmma in the kernel, C7513)
  asm volatile("" : "+l"(dq0), "+l"(dk0), "+l"(dq1), "+l"(dk1));
  fence_f<32>(sacc);
  wg_fence();
  wgmma_fp8_ss_n64(sacc, dq0, dk0, cx.p.zero);
  wgmma_fp8_ss_n64(sacc, dq1, dk1, 1);
  wg_commit();
  fence_f<32>(sacc);
}

template <int EXPMODE>
DEVI void attn_step_h(const AttnCtx& cx, AttnState& st, float* sacc, int t) {
  const AttnArgs& p = cx.p;
  const int scu = stage_of(cx, t);
  mbar_wait(cx.bars + 8 * scu, phase_of(cx, t));
  uint8_t* vst = cx.ring + scu * STAGE + TILE_K;
  const uint64_t dv = desc_sw128(smem_u32(vst));
  const int L = cx.L, nk = cx.nk;
  const float c = p.c;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    issue_qk_h(cx, sacc, scu, h);
    wg_wait<0>();
    const int k0 = t * NK + 64 * h;
    const bool need_mask = (k0 + 63 > nk - L + cx.q_first) || (p.window && k0 < nk - L + cx.q_last - p.window + 1);
    if (need_mask) {
#pragma unroll
      for (int jj = 0; jj < 8; ++jj) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int key = k0 + 8 * jj + 2 * cx.t4 + e;
          if (key > cx.kmaxA || key < cx.kminA) sacc[4 * jj + e] = -INFINITY;
          if (key > cx.kmaxB || key < cx.kminB) sacc[4 * jj + 2 + e] = -INFINITY;
        }
      }
    }
#define MX4(o) fmaxf(fmaxf(sacc[(o)], sacc[(o) + 1]), fmaxf(sacc[(o) + 4], sacc[(o) + 5]))
    float tmA = fmaxf(fmaxf(MX4(0), MX4(8)), fmaxf(MX4(16), MX4(24)));
    float tmB = fmaxf(fmaxf(MX4(2), MX4(10)), fmaxf(MX4(18), MX4(26)));
#undef MX4
    float nmA = st.mA, nmB = st.mB;
    float scA = 1.f, scB = 1.f;
    // exact skip: when no lane's local maximum exceeds its row's running maximum, every row of this warp keeps
    // its maximum (rescale 1): no shuffles and no rescale exps on the exp2 units
    if (!ATTN_VOTEMAX_ALL || __any_sync(0xffffffffu, (tmA > st.mA) || (tmB > st.mB))) {
      tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 1));
      tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 2));
      tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 1));
      tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 2));
      nmA = fmaxf(st.mA, tmA); nmB = fmaxf(st.mB, tmB);
      scA = exp2f((st.mA - nmA) * c); scB = exp2f((st.mB - nmB) * c);
      st.mA = nmA; st.mB = nmB;
    }
    const float offA = nmA * c - ATTN_POFF, offB = nmB * c - ATTN_POFF;
#pragma unroll
    for (int jj = 0; jj < 8; ++jj) {
      if (4 * jj < EXPMODE) {
        sacc[4 * jj] = exp2_poly(fmaf(sacc[4 * jj], c, -offA));
        sacc[4 * jj + 1] = exp2_poly(fmaf(sacc[4 * jj + 1], c, -offA));
        sacc[4 * jj + 2] = exp2_poly(fmaf(sacc[4 * jj + 2], c, -offB));
        sacc[4 * jj + 3] = exp2_poly(fmaf(sacc[4 * jj + 3], c, -offB));
      } else {
        sacc[4 * jj] = exp2f(fmaf(sacc[4 * jj], c, -offA));
        sacc[4 * jj + 1] = exp2f(fmaf(sacc[4 * jj + 1], c, -offA));
        sacc[4 * jj + 2] = exp2f(fmaf(sacc[4 * jj + 2], c, -offB));
        sacc[4 * jj + 3] = exp2f(fmaf(sacc[4 * jj + 3], c, -offB));
      }
    }
    uint32_t pa[2][4];
#pragma unroll
    for (int cc = 0; cc < 2; ++cc) {
      const float* x = sacc + 16 * cc;
      pa[cc][0] = pack_e4m3x4(x[0], x[1], x[4], x[5]);
      pa[cc][1] = pack_e4m3x4(x[2], x[3], x[6], x[7]);
      pa[cc][2] = pack_e4m3x4(x[8], x[9], x[12], x[13]);
      pa[cc][3] = pack_e4m3x4(x[10], x[11], x[14], x[15]);
    }
    if (!__all_sync(0xffffffffu, scA == 1.f && scB == 1.f)) {
#pragma unroll
      for (int jj = 0; jj < 9; ++jj) {
        st.o[4 * jj] *= scA; st.o[4 * jj + 1] *= scA;
        st.o[4 * jj + 2] *= scB; st.o[4 * jj + 3] *= scB;
      }
    }
    fence_u<8>(&pa[0][0]);
    fence_f<36>(st.o);
    wg_fence();
#pragma unroll
    for (int cc = 0; cc < 2; ++cc) wgmma_fp8_rs_n72(st.o, pa[cc], dv + 2 * (2 * h + cc), 1);
    wg_commit();
    fence_f<36>(st.o);
    wg_wait<0>();
  }
  __syncwarp();
  if (cx.lane == 0) mbar_arrive(cx.bars + 8 * ASTAGES + 8 * scu);
}

// ---------------- software-pipelined consumer (FA3-style intra-warpgroup overlap) ----------------
// Tile t's softmax runs while the tensor cores do tile t-1's P.V: per tile, issue QK(t) and P.V(t-1), wait for QK(t),
// softmax(t) into a second P register set, wait for P.V(t-1), rescale O, release tile t-1's stage.
// Reads S without writing it (S is the accumulator of a wgmma still inside an open pipeline stage: writing it in place
// makes ptxas serialize every wgmma, C7513); masking is applied on the fly.
template <int EXPMODE, bool MASK>
DEVI void softmax_core(const AttnCtx& cx, AttnState& st, const float* sacc, int k0, uint32_t (&pa)[4][4], float& scA, float& scB) {
  auto V = [&](int i) -> float {
    if constexpr (!MASK) {
      return sacc[i];
    } else {
      const int key = k0 + 8 * (i >> 2) + 2 * cx.t4 + (i & 1);
      const bool bad = (i & 2) ? (key > cx.kmaxB || key < cx.kminB) : (key > cx.kmaxA || key < cx.kminA);
      return bad ? -INFINITY : sacc[i];
    }
  };
  const float c = cx.p.c;
#define MX4(o) fmaxf(fmaxf(V(o), V((o) + 1)), fmaxf(V((o) + 4), V((o) + 5)))
  const float a0 = fmaxf(MX4(0), MX4(8)), a1 = fmaxf(MX4(16), MX4(24)), a2 = fmaxf(MX4(32), MX4(40)), a3 = fmaxf(MX4(48), MX4(56));
  const float b0 = fmaxf(MX4(2), MX4(10)), b1 = fmaxf(MX4(18), MX4(26)), b2 = fmaxf(MX4(34), MX4(42)), b3 = fmaxf(MX4(50), MX4(58));
#undef MX4
  float tmA = fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)), tmB = fmaxf(fmaxf(b0, b1), fmaxf(b2, b3));
  float nmA = st.mA, nmB = st.mB;
  scA = 1.f; scB = 1.f;
  // exact skip: when no lane's local maximum exceeds its row's running maximum, every row of this warp keeps
  // its maximum (rescale 1): no shuffles and no rescale exps on the exp2 units
  if (!ATTN_VOTEMAX_ALL || __any_sync(0xffffffffu, (tmA > st.mA) || (tmB > st.mB))) {
    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 1));
    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 2));
    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 1));
    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 2));
    nmA = fmaxf(st.mA, tmA); nmB = fmaxf(st.mB, tmB);
    scA = exp2f((st.mA - nmA) * c); scB = exp2f((st.mB - nmB) * c);
    st.mA = nmA; st.mB = nmB;
  }
  const float offA = nmA * c - ATTN_POFF, offB = nmB * c - ATTN_POFF;
  auto E = [&](int i) -> float {
    const float y = fmaf(V(i), c, (i & 2) ? -offB : -offA);
    if (i < EXPMODE) return exp2_poly(y);
    return exp2f(y);
  };
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const int o = 16 * cc;
    pa[cc][0] = pack_e4m3x4(E(o + 0), E(o + 1), E(o + 4), E(o + 5));
    pa[cc][1] = pack_e4m3x4(E(o + 2), E(o + 3), E(o + 6), E(o + 7));
    pa[cc][2] = pack_e4m3x4(E(o + 8), E(o + 9), E(o + 12), E(o + 13));
    pa[cc][3] = pack_e4m3x4(E(o + 10), E(o + 11), E(o + 14), E(o + 15));
  }
}

#define ATTN_RR_HAND 24  // v64: 24 measured +0.16% with the vote-skip
// RR > 1: the softmax with the warpgroups taking turns on the exp2 units (named barriers 4..4+RR-1) for the exp loop
// only; the max before it and the FP8 packing after it run outside the turn. Exps are written over S in place.
template <bool MASK, int RR, int EXPMODE = 0>
DEVI void softmax_core_rr(const AttnCtx& cx, AttnState& st, float* sacc, int k0, uint32_t (&pa)[4][4], float& scA, float& scB) {
  // EXPMODE > 0: that many of the 64 exps per thread run as a cubic polynomial on the FMA pipe (every 64/EXPMODE-th),
  // off the exp2 units that bound the turns
  auto EXP = [&](int i, float y) -> float {
    if constexpr (EXPMODE > 0) {
      if (i % (64 / EXPMODE) == 0) return exp2_poly(y);
    }
    return exp2f(y);
  };
  if constexpr (MASK) {
#pragma unroll
    for (int i = 0; i < 64; ++i) {
      const int key = k0 + 8 * (i >> 2) + 2 * cx.t4 + (i & 1);
      const bool bad = (i & 2) ? (key > cx.kmaxB || key < cx.kminB) : (key > cx.kmaxA || key < cx.kminA);
      if (bad) sacc[i] = -INFINITY;
    }
  }
  const float c = cx.p.c;
#define MX4(o) fmaxf(fmaxf(sacc[(o)], sacc[(o) + 1]), fmaxf(sacc[(o) + 4], sacc[(o) + 5]))
  const float a0 = fmaxf(MX4(0), MX4(8)), a1 = fmaxf(MX4(16), MX4(24)), a2 = fmaxf(MX4(32), MX4(40)), a3 = fmaxf(MX4(48), MX4(56));
  const float b0 = fmaxf(MX4(2), MX4(10)), b1 = fmaxf(MX4(18), MX4(26)), b2 = fmaxf(MX4(34), MX4(42)), b3 = fmaxf(MX4(50), MX4(58));
#undef MX4
  float tmA = fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)), tmB = fmaxf(fmaxf(b0, b1), fmaxf(b2, b3));
  float nmA = st.mA, nmB = st.mB;
  scA = 1.f; scB = 1.f;
  // exact skip: when no lane's local maximum exceeds its row's running maximum, every row of this warp keeps
  // its maximum (rescale 1): no shuffles and no rescale exps on the exp2 units
  if (!ATTN_VOTEMAX || __any_sync(0xffffffffu, (tmA > st.mA) || (tmB > st.mB))) {
    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 1));
    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 2));
    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 1));
    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 2));
    nmA = fmaxf(st.mA, tmA); nmB = fmaxf(st.mB, tmB);
    scA = exp2f((st.mA - nmA) * c); scB = exp2f((st.mB - nmB) * c);
    st.mA = nmA; st.mB = nmB;
  }
  const float offA = nmA * c - ATTN_POFF, offB = nmB * c - ATTN_POFF;
  named_bar_sync(4 + cx.wg, 256);  // my turn
  fence_f<64>(sacc);
  // the next warpgroup's turn starts after the first ATTN_RR_HAND of my 64 exps: two warpgroups overlap on the exp2
  // units for the rest, which hides the hand-off latency
#pragma unroll
  for (int i = 0; i < ATTN_RR_HAND; ++i) sacc[i] = EXP(i, fmaf(sacc[i], c, (i & 2) ? -offB : -offA));
  fence_f<ATTN_RR_HAND>(sacc);
  named_bar_arrive(4 + (cx.wg + 1 == RR ? 0 : cx.wg + 1), 256);
#pragma unroll
  for (int i = ATTN_RR_HAND; i < 64; ++i) sacc[i] = EXP(i, fmaf(sacc[i], c, (i & 2) ? -offB : -offA));
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const float* x = sacc + 16 * cc;
    pa[cc][0] = pack_e4m3x4(x[0], x[1], x[4], x[5]);
    pa[cc][1] = pack_e4m3x4(x[2], x[3], x[6], x[7]);
    pa[cc][2] = pack_e4m3x4(x[8], x[9], x[12], x[13]);
    pa[cc][3] = pack_e4m3x4(x[10], x[11], x[14], x[15]);
  }
}

template <int EXPMODE, int RR = 0>
DEVI void softmax_tile(const AttnCtx& cx, AttnState& st, float* sacc, int t, uint32_t (&pa)[4][4], float& scA, float& scB) {
  const AttnArgs& p = cx.p;
  const int k0 = t * NK;
  const int L = cx.L, nk = cx.nk;
  const bool need_mask = (k0 + NK - 1 > nk - L + cx.q_first) || (p.window && k0 < nk - L + cx.q_last - p.window + 1);
  if constexpr (RR > 1) {
    if (need_mask) softmax_core_rr<true, RR, EXPMODE>(cx, st, sacc, k0, pa, scA, scB);
    else softmax_core_rr<false, RR, EXPMODE>(cx, st, sacc, k0, pa, scA, scB);
  } else {
    if (need_mask) softmax_core<EXPMODE, true>(cx, st, sacc, k0, pa, scA, scB);
    else softmax_core<EXPMODE, false>(cx, st, sacc, k0, pa, scA, scB);
  }
}

DEVI void issue_pv(const AttnCtx& cx, float* o, uint32_t (&pa)[4][4], int stage) {
  uint8_t* vst = cx.ring + stage * STAGE + TILE_K;
  const uint64_t dv = desc_sw128(smem_u32(vst));
  fence_u<16>(&pa[0][0]);
  fence_f<36>(o);
  wg_fence();
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) wgmma_fp8_rs_n72(o, pa[cc], dv + 2 * cc, 1);
  wg_commit();
  fence_f<36>(o);
}

DEVI void rescale_o(AttnState& st, float scA, float scB) {
  if (!__all_sync(0xffffffffu, scA == 1.f && scB == 1.f)) {
#pragma unroll
    for (int jj = 0; jj < 9; ++jj) {
      st.o[4 * jj] *= scA; st.o[4 * jj + 1] *= scA;
      st.o[4 * jj + 2] *= scB; st.o[4 * jj + 3] *= scB;
    }
  }
}

DEVI void release_stage(const AttnCtx& cx, int stage) {
  __syncwarp();
  if (cx.lane == 0) mbar_arrive(cx.bars + 8 * ASTAGES + 8 * stage);
}

#define ATTN_EARLY_TEST 0  // test the next tile's K/V barrier (non-blocking) before the P.V wait; skip the blocking wait
DEVI bool mbar_test(uint32_t bar, uint32_t parity) {
  uint32_t r;
  asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(r) : "r"(bar), "r"(parity) : "memory");
  return r != 0;
}
template <int EXPMODE, int RR = 0>
DEVI void pipe_step(const AttnCtx& cx, AttnState& st, float* sacc, int t, uint32_t (&pin)[4][4], uint32_t (&pout)[4][4]) {
  const int s = stage_of(cx, t), sp = stage_of(cx, t - 1);
  if (!ATTN_EARLY_TEST || !st.nready) mbar_wait(cx.bars + 8 * s, phase_of(cx, t));
  issue_qk(cx, sacc, s);
  issue_pv(cx, st.o, pin, sp);
  wg_wait<1>();  // QK(t) is done; P.V(t-1) may still run
  float scA, scB;
  softmax_tile<EXPMODE, RR>(cx, st, sacc, t, pout, scA, scB);
  if (ATTN_EARLY_TEST) st.nready = t + 1 <= cx.t_end && mbar_test(cx.bars + 8 * stage_of(cx, t + 1), phase_of(cx, t + 1));
  wg_wait<0>();  // P.V(t-1) is done
  fence_u<16>(&pin[0][0]);
  fence_f<36>(st.o);
  release_stage(cx, sp);
  rescale_o(st, scA, scB);
}

DEVI void pipe_last(const AttnCtx& cx, AttnState& st, uint32_t (&pin)[4][4]) {
  const int sl = stage_of(cx, cx.t_end);
  issue_pv(cx, st.o, pin, sl);
  wg_wait<0>();
  fence_u<16>(&pin[0][0]);
  fence_f<36>(st.o);
  release_stage(cx, sl);
}

// two P register sets alternate (no copies: a copy into an in-flight wgmma's operand serializes the pipeline)
template <int EXPMODE, int RR = 0>
DEVI void attn_pipe(const AttnCtx& cx, AttnState& st, float* sacc) {
  const int tb = cx.t_begin, te = cx.t_end;
  if (tb > te) return;
  uint32_t p0[4][4], p1[4][4];
  {
    const int s = stage_of(cx, tb);
    mbar_wait(cx.bars + 8 * s, phase_of(cx, tb));
    issue_qk(cx, sacc, s);
    wg_wait<0>();
    float scA, scB;
    softmax_tile<EXPMODE, RR>(cx, st, sacc, tb, p0, scA, scB);  // O is still zero: nothing to rescale
  }
  int t = tb + 1;
  for (; t + 1 <= te; t += 2) {
    pipe_step<EXPMODE, RR>(cx, st, sacc, t, p0, p1);
    pipe_step<EXPMODE, RR>(cx, st, sacc, t + 1, p1, p0);
  }
  if (t <= te) {
    pipe_step<EXPMODE, RR>(cx, st, sacc, t, p0, p1);
    pipe_last(cx, st, p1);
  } else {
    pipe_last(cx, st, p0);
  }
}

#define ATTN_EARLY_QK 0
// Early QK^T: QK(t+1) is issued as soon as softmax(t) has packed P(t) (S is dead then), so its latency hides behind the
// P.V(t-1) drain, the O rescale and the next step's P.V issue instead of opening the next step. On entry QK(t) is in
// flight.
template <int EXPMODE, int RR, bool MORE>
DEVI void pipe_step_eq(const AttnCtx& cx, AttnState& st, float* sacc, int t, uint32_t (&pin)[4][4], uint32_t (&pout)[4][4]) {
  // compile-time MORE: a wgmma issued under a runtime branch serializes the kernel (ptxas C7513)
  const int sp = stage_of(cx, t - 1);
  issue_pv(cx, st.o, pin, sp);
  wg_wait<1>();  // QK(t) is done; P.V(t-1) may still run
  float scA, scB;
  softmax_tile<EXPMODE, RR>(cx, st, sacc, t, pout, scA, scB);
  if constexpr (MORE) {
    const int sn = stage_of(cx, t + 1);
    mbar_wait(cx.bars + 8 * sn, phase_of(cx, t + 1));
    issue_qk(cx, sacc, sn);
  }
  if constexpr (MORE) wg_wait<1>();  // P.V(t-1) is done; QK(t+1) may still run
  else wg_wait<0>();
  fence_u<16>(&pin[0][0]);
  fence_f<36>(st.o);
  release_stage(cx, sp);
  rescale_o(st, scA, scB);
}

template <int EXPMODE, int RR = 0>
DEVI void attn_pipe_eq(const AttnCtx& cx, AttnState& st, float* sacc) {
  const int tb = cx.t_begin, te = cx.t_end;
  if (tb > te) return;
  uint32_t p0[4][4], p1[4][4];
  {
    const int s = stage_of(cx, tb);
    mbar_wait(cx.bars + 8 * s, phase_of(cx, tb));
    issue_qk(cx, sacc, s);
    wg_wait<0>();
    float scA, scB;
    softmax_tile<EXPMODE, RR>(cx, st, sacc, tb, p0, scA, scB);  // O is still zero: nothing to rescale
  }
  {  // QK(tb + 1) runs while the first tile's tail drains. Issued even for a single-tile range (the producer loads a
     // dummy tile): a separate single-tile path makes ptxas serialize every wgmma (C7511)
    const int sn = stage_of(cx, tb + 1);
    mbar_wait(cx.bars + 8 * sn, phase_of(cx, tb + 1));
    issue_qk(cx, sacc, sn);
  }
  int t = tb + 1;
  for (; t + 2 <= te; t += 2) {
    pipe_step_eq<EXPMODE, RR, true>(cx, st, sacc, t, p0, p1);
    pipe_step_eq<EXPMODE, RR, true>(cx, st, sacc, t + 1, p1, p0);
  }
  if (t + 1 == te) {
    pipe_step_eq<EXPMODE, RR, true>(cx, st, sacc, t, p0, p1);
    pipe_step_eq<EXPMODE, RR, false>(cx, st, sacc, t + 1, p1, p0);
    pipe_last(cx, st, p0);
  } else if (t == te) {
    pipe_step_eq<EXPMODE, RR, false>(cx, st, sacc, t, p0, p1);
    pipe_last(cx, st, p1);
  } else {  // a single-tile range: P(tb) is in p0; pipe_last's wait also retires the dummy QK
    pipe_last(cx, st, p0);
  }
}

// Deeper pipeline: QK(t+1) and P.V(t-1) both run on the tensor cores during softmax(t) (two S and two P register sets).
template <int EXPMODE>
DEVI void pipe2_step(const AttnCtx& cx, AttnState& st, int t, float* s_cur, float* s_next, uint32_t (&pin)[4][4],
                     uint32_t (&pout)[4][4]) {
  const bool more = t + 1 <= cx.t_end;
  if (more) {
    const int sn = stage_of(cx, t + 1);
    mbar_wait(cx.bars + 8 * sn, phase_of(cx, t + 1));
    issue_qk(cx, s_next, sn);
  }
  const int sp = stage_of(cx, t - 1);
  issue_pv(cx, st.o, pin, sp);
  if (more) wg_wait<2>();  // QK(t) is done
  else wg_wait<1>();
  float scA, scB;
  softmax_tile<EXPMODE>(cx, st, s_cur, t, pout, scA, scB);
  wg_wait<0>();  // P.V(t-1) (and QK(t+1), issued before it) are done
  fence_u<16>(&pin[0][0]);
  fence_f<36>(st.o);
  release_stage(cx, sp);
  rescale_o(st, scA, scB);
}

template <int EXPMODE>
DEVI void attn_pipe2(const AttnCtx& cx, AttnState& st, float* s0, float* s1) {
  const int tb = cx.t_begin, te = cx.t_end;
  if (tb > te) return;
  uint32_t p0[4][4], p1[4][4];
  {
    const int s = stage_of(cx, tb);
    mbar_wait(cx.bars + 8 * s, phase_of(cx, tb));
    issue_qk(cx, s0, s);
    wg_wait<0>();
    if (tb + 1 <= te) {
      const int sn = stage_of(cx, tb + 1);
      mbar_wait(cx.bars + 8 * sn, phase_of(cx, tb + 1));
      issue_qk(cx, s1, sn);
    }
    float scA, scB;
    softmax_tile<EXPMODE>(cx, st, s0, tb, p0, scA, scB);
  }
  int t = tb + 1;
  for (; t + 1 <= te; t += 2) {
    pipe2_step<EXPMODE>(cx, st, t, s1, s0, p0, p1);
    pipe2_step<EXPMODE>(cx, st, t + 1, s0, s1, p1, p0);
  }
  if (t <= te) {
    pipe2_step<EXPMODE>(cx, st, t, s1, s0, p0, p1);
    pipe_last(cx, st, p1);
  } else {
    pipe_last(cx, st, p0);
  }
}

// ---------------- variant 53: two consumer warpgroups (240 registers), two S register sets, one P set, exp turns ----------------
// Step t (QK(t) in flight on entry): issue P.V(t-1); issue QK(t+1) into the other S set; wait QK(t); softmax(t): row max
// (vote-skipped), my exp turn (the other warpgroup's turn starts after ATTN_RR_HAND exps), then wait P.V(t-1), rescale O,
// pack P(t). P.V(t-1) and QK(t+1) run on the tensor cores during the softmax; the two warpgroups alternate on the exp2
// units. MORE (another tile follows) is compile-time: a wgmma issued under a runtime branch serializes (C7513).
#define ATTN_P3_HAND ATTN_RR_HAND
#define ATTN_P3_PVW 0  // where softmax(t) waits for P.V(t-1): 0 after the exps, 1 after the row max, 2 before the row max
template <bool MASK, int RR, bool PVPEND, bool MORE>
DEVI void softmax_core_p3(const AttnCtx& cx, AttnState& st, float* sacc, int k0, uint32_t (&pa)[4][4]) {
  auto pv_wait = [&]() {
    if constexpr (PVPEND) {
      if constexpr (MORE) wg_wait<1>();  // QK(t+1), issued after P.V(t-1), may still run
      else wg_wait<0>();
    }
    fence_u<16>(&pa[0][0]);
    fence_f<36>(st.o);
  };
  if constexpr (ATTN_P3_PVW == 2) pv_wait();
  if constexpr (MASK) {
#pragma unroll
    for (int i = 0; i < 64; ++i) {
      const int key = k0 + 8 * (i >> 2) + 2 * cx.t4 + (i & 1);
      const bool bad = (i & 2) ? (key > cx.kmaxB || key < cx.kminB) : (key > cx.kmaxA || key < cx.kminA);
      if (bad) sacc[i] = -INFINITY;
    }
  }
  const float c = cx.p.c;
#define MX4(o) fmaxf(fmaxf(sacc[(o)], sacc[(o) + 1]), fmaxf(sacc[(o) + 4], sacc[(o) + 5]))
  const float a0 = fmaxf(MX4(0), MX4(8)), a1 = fmaxf(MX4(16), MX4(24)), a2 = fmaxf(MX4(32), MX4(40)), a3 = fmaxf(MX4(48), MX4(56));
  const float b0 = fmaxf(MX4(2), MX4(10)), b1 = fmaxf(MX4(18), MX4(26)), b2 = fmaxf(MX4(34), MX4(42)), b3 = fmaxf(MX4(50), MX4(58));
#undef MX4
  float tmA = fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)), tmB = fmaxf(fmaxf(b0, b1), fmaxf(b2, b3));
  float nmA = st.mA, nmB = st.mB;
  float scA = 1.f, scB = 1.f;
  if (!ATTN_VOTEMAX || __any_sync(0xffffffffu, (tmA > st.mA) || (tmB > st.mB))) {
    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 1));
    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 2));
    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 1));
    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 2));
    nmA = fmaxf(st.mA, tmA); nmB = fmaxf(st.mB, tmB);
    scA = exp2f((st.mA - nmA) * c); scB = exp2f((st.mB - nmB) * c);
    st.mA = nmA; st.mB = nmB;
  }
  const float offA = nmA * c - ATTN_POFF, offB = nmB * c - ATTN_POFF;
  if constexpr (ATTN_P3_PVW >= 1) {
    if constexpr (ATTN_P3_PVW == 1) pv_wait();
    rescale_o(st, scA, scB);
  }
  if constexpr (RR > 1) named_bar_sync(4 + cx.wg, 256);  // my turn
  fence_f<64>(sacc);
#pragma unroll
  for (int i = 0; i < ATTN_P3_HAND; ++i) sacc[i] = exp2f(fmaf(sacc[i], c, (i & 2) ? -offB : -offA));
  if constexpr (RR > 1) {
    fence_f<ATTN_P3_HAND>(sacc);
    named_bar_arrive(4 + (cx.wg + 1 == RR ? 0 : cx.wg + 1), 256);
  }
#pragma unroll
  for (int i = ATTN_P3_HAND; i < 64; ++i) sacc[i] = exp2f(fmaf(sacc[i], c, (i & 2) ? -offB : -offA));
  // P.V(t-1) reads P and accumulates into O: it must be done before O is rescaled and P is overwritten
  if constexpr (ATTN_P3_PVW == 0) {
    pv_wait();
    rescale_o(st, scA, scB);
  }
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const float* x = sacc + 16 * cc;
    pa[cc][0] = pack_e4m3x4(x[0], x[1], x[4], x[5]);
    pa[cc][1] = pack_e4m3x4(x[2], x[3], x[6], x[7]);
    pa[cc][2] = pack_e4m3x4(x[8], x[9], x[12], x[13]);
    pa[cc][3] = pack_e4m3x4(x[10], x[11], x[14], x[15]);
  }
}

template <int RR, bool PVPEND, bool MORE>
DEVI void softmax_tile_p3(const AttnCtx& cx, AttnState& st, float* sacc, int t, uint32_t (&pa)[4][4]) {
  const AttnArgs& p = cx.p;
  const int k0 = t * NK;
  const int L = cx.L, nk = cx.nk;
  const bool need_mask = (k0 + NK - 1 > nk - L + cx.q_first) || (p.window && k0 < nk - L + cx.q_last - p.window + 1);
  if (need_mask) softmax_core_p3<true, RR, PVPEND, MORE>(cx, st, sacc, k0, pa);
  else softmax_core_p3<false, RR, PVPEND, MORE>(cx, st, sacc, k0, pa);
}

template <int RR, bool MORE>
DEVI void pipe3_step(const AttnCtx& cx, AttnState& st, int t, float* s_cur, float* s_next, uint32_t (&pa)[4][4]) {
  const int sp = stage_of(cx, t - 1);
  issue_pv(cx, st.o, pa, sp);  // P(t-1), V(t-1)
  if constexpr (MORE) {
    const int sn = stage_of(cx, t + 1);
    mbar_wait(cx.bars + 8 * sn, phase_of(cx, t + 1));
    issue_qk(cx, s_next, sn);
  }
  if constexpr (MORE) wg_wait<2>();  // QK(t) is done; P.V(t-1) and QK(t+1) may still run
  else wg_wait<1>();
  softmax_tile_p3<RR, true, MORE>(cx, st, s_cur, t, pa);
  release_stage(cx, sp);
}

template <int RR>
DEVI void attn_pipe3(const AttnCtx& cx, AttnState& st, float* s0, float* s1) {
  const int tb = cx.t_begin, te = cx.t_end;
  if (tb > te) return;
  uint32_t pa[4][4];
  {
    // QK(tb + 1) is issued even for a single-tile range (the producer loads a dummy tile): one uniform prologue
    // (a separate single-tile path makes ptxas serialize every wgmma: C7511)
    const int s = stage_of(cx, tb), sn = stage_of(cx, tb + 1);
    mbar_wait(cx.bars + 8 * s, phase_of(cx, tb));
    issue_qk(cx, s0, s);
    mbar_wait(cx.bars + 8 * sn, phase_of(cx, tb + 1));
    issue_qk(cx, s1, sn);
    wg_wait<1>();  // QK(tb) is done; QK(tb+1) may still run
    softmax_tile_p3<RR, false, true>(cx, st, s0, tb, pa);  // O is still zero: nothing pending on it
  }
  int t = tb + 1;  // QK(t) in flight, into s1
  for (; t + 1 < te; t += 2) {
    pipe3_step<RR, true>(cx, st, t, s1, s0, pa);
    pipe3_step<RR, true>(cx, st, t + 1, s0, s1, pa);
  }
  if (t + 1 == te) {  // two tiles left
    pipe3_step<RR, true>(cx, st, t, s1, s0, pa);
    pipe3_step<RR, false>(cx, st, t + 1, s0, s1, pa);
  } else if (t == te) {  // one tile left
    pipe3_step<RR, false>(cx, st, t, s1, s0, pa);
  } else {  // a single-tile range: retire the dummy QK
    wg_wait<0>();
  }
  pipe_last(cx, st, pa);
}

// ---------------- half tiles, software-pipelined (QK of the next 64-key half and P.V of the previous one run on the
// tensor cores during this half's softmax; two S and two P register sets of half size fit three warpgroups) ----------------
template <bool MASK>
DEVI void softmax_half(const AttnCtx& cx, AttnState& st, const float* sacc, int k0, uint32_t (&pa)[2][4], float& scA, float& scB) {
  auto V = [&](int i) -> float {
    if constexpr (!MASK) {
      return sacc[i];
    } else {
      const int key = k0 + 8 * (i >> 2) + 2 * cx.t4 + (i & 1);
      const bool bad = (i & 2) ? (key > cx.kmaxB || key < cx.kminB) : (key > cx.kmaxA || key < cx.kminA);
      return bad ? -INFINITY : sacc[i];
    }
  };
  const float c = cx.p.c;
#define MX4(o) fmaxf(fmaxf(V(o), V((o) + 1)), fmaxf(V((o) + 4), V((o) + 5)))
  float tmA = fmaxf(fmaxf(MX4(0), MX4(8)), fmaxf(MX4(16), MX4(24)));
  float tmB = fmaxf(fmaxf(MX4(2), MX4(10)), fmaxf(MX4(18), MX4(26)));
#undef MX4
  float nmA = st.mA, nmB = st.mB;
  scA = 1.f; scB = 1.f;
  // exact skip: when no lane's local maximum exceeds its row's running maximum, every row of this warp keeps
  // its maximum (rescale 1): no shuffles and no rescale exps on the exp2 units
  if (!ATTN_VOTEMAX_ALL || __any_sync(0xffffffffu, (tmA > st.mA) || (tmB > st.mB))) {
    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 1));
    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 2));
    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 1));
    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 2));
    nmA = fmaxf(st.mA, tmA); nmB = fmaxf(st.mB, tmB);
    scA = exp2f((st.mA - nmA) * c); scB = exp2f((st.mB - nmB) * c);
    st.mA = nmA; st.mB = nmB;
  }
  const float offA = nmA * c - ATTN_POFF, offB = nmB * c - ATTN_POFF;
  auto E = [&](int i) -> float { return exp2f(fmaf(V(i), c, (i & 2) ? -offB : -offA)); };
#pragma unroll
  for (int cc = 0; cc < 2; ++cc) {
    const int o = 16 * cc;
    pa[cc][0] = pack_e4m3x4(E(o + 0), E(o + 1), E(o + 4), E(o + 5));
    pa[cc][1] = pack_e4m3x4(E(o + 2), E(o + 3), E(o + 6), E(o + 7));
    pa[cc][2] = pack_e4m3x4(E(o + 8), E(o + 9), E(o + 12), E(o + 13));
    pa[cc][3] = pack_e4m3x4(E(o + 10), E(o + 11), E(o + 14), E(o + 15));
  }
}

DEVI void softmax_half_tile(const AttnCtx& cx, AttnState& st, const float* sacc, int u, uint32_t (&pa)[2][4], float& scA, float& scB) {
  const AttnArgs& p = cx.p;
  const int k0 = (u >> 1) * NK + 64 * (u & 1);
  const int L = cx.L, nk = cx.nk;
  const bool need_mask = (k0 + 63 > nk - L + cx.q_first) || (p.window && k0 < nk - L + cx.q_last - p.window + 1);
  if (need_mask) softmax_half<true>(cx, st, sacc, k0, pa, scA, scB);
  else softmax_half<false>(cx, st, sacc, k0, pa, scA, scB);
}

template <int H>
DEVI void issue_pv_h(const AttnCtx& cx, float* o, uint32_t (&pa)[2][4], int stage) {
  uint8_t* vst = cx.ring + stage * STAGE + TILE_K;
  uint64_t dv0 = desc_sw128(smem_u32(vst)) + 4 * H;
  uint64_t dv1 = dv0 + 2;
  asm volatile("" : "+l"(dv0), "+l"(dv1));
  fence_u<8>(&pa[0][0]);
  fence_f<36>(o);
  wg_fence();
  wgmma_fp8_rs_n72(o, pa[0], dv0, 1);
  wgmma_fp8_rs_n72(o, pa[1], dv1, 1);
  wg_commit();
  fence_f<36>(o);
}

// sub-step u = 2 t + h covers keys [128 t + 64 h, +64); H (= u & 1) is a compile-time constant at every call
template <int H>
DEVI void issue_qk_u(const AttnCtx& cx, float* s, int u) {
  const int t = u >> 1;
  const int st = stage_of(cx, t);
  if (H == 0) mbar_wait(cx.bars + 8 * st, phase_of(cx, t));
  issue_qk_h(cx, s, st, H);
}

// MORE: issue the next half's QK (every step but the last; the wgmma groups never depend on a runtime branch)
template <int HC, bool MORE>
DEVI void pipe2h_step(const AttnCtx& cx, AttnState& st, int u, float* s_cur, float* s_next, uint32_t (&pin)[2][4],
                      uint32_t (&pout)[2][4]) {
  if constexpr (MORE) issue_qk_u<1 - HC>(cx, s_next, u + 1);
  const int up = u - 1;
  issue_pv_h<1 - HC>(cx, st.o, pin, stage_of(cx, up >> 1));
  if constexpr (MORE) wg_wait<2>();  // QK(u) is done
  else wg_wait<1>();
  float scA = 1.f, scB = 1.f;
  softmax_half_tile(cx, st, s_cur, u, pout, scA, scB);
  wg_wait<0>();  // P.V(u-1) (and QK(u+1), issued before it) are done
  fence_u<8>(&pin[0][0]);
  fence_f<36>(st.o);
  if (HC == 0) release_stage(cx, stage_of(cx, up >> 1));  // u-1 was the second half of its tile
  rescale_o(st, scA, scB);
}

DEVI void attn_pipe2h(const AttnCtx& cx, AttnState& st, float* s0, float* s1) {
  const int tb = cx.t_begin, te = cx.t_end;
  if (tb > te) return;
  const int u0 = 2 * tb, u_end = 2 * te + 1;
  uint32_t p0[2][4], p1[2][4];
  {
    issue_qk_u<0>(cx, s0, u0);
    wg_wait<0>();
    issue_qk_u<1>(cx, s1, u0 + 1);  // u_end >= u0 + 1 always (two halves per tile)
    float scA, scB;
    softmax_half_tile(cx, st, s0, u0, p0, scA, scB);
  }
  int u = u0 + 1;  // odd
  for (; u < u_end; u += 2) {
    pipe2h_step<1, true>(cx, st, u, s1, s0, p0, p1);
    pipe2h_step<0, true>(cx, st, u + 1, s0, s1, p1, p0);
  }
  // u == u_end here (odd: the last tile's second half)
  pipe2h_step<1, false>(cx, st, u, s1, s0, p0, p1);
  issue_pv_h<1>(cx, st.o, p1, stage_of(cx, te));
  wg_wait<0>();
  fence_u<8>(&p1[0][0]);
  fence_f<36>(st.o);
  release_stage(cx, stage_of(cx, te));
}

template <int NWG, int EXPMODE, bool OVL, bool PIPE = false, bool PIPE2 = false, bool RRS = false, bool HALF = false, bool PIPE2H = false,
          bool PIPE3 = false>
__global__ void __launch_bounds__(128 * (NWG + 1), 1) attn_fwd_kernel(AttnArgs p) {
  if constexpr (ATTN_EARLY_Q) pdl_trigger_attn();
  else pdl_enter_attn();
  constexpr int QBT = 8 * NWG;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t pad = ((raw + 1023) & ~1023u) - raw;
  uint8_t* base = smem_raw + pad;
  const uint32_t bars = smem_u32(base);           // full[4], empty[4]
  uint8_t* qs = base + 1024;                      // 64*NWG rows x 64 B (SW64)
  uint8_t* ring = qs + 4096 * NWG;                // ASTAGES x (K tile, V tile)
  const int qb = p.nqb - 1 - blockIdx.x;          // heaviest (latest) query blocks first
  const int h = blockIdx.y & 1, split = blockIdx.y >> 1, b = blockIdx.z;
  const int L = p.L;
  const int seq = p.seq_lens[b];
  const int first = p.window ? max(0, seq - p.window + 1) : 0;
  const int nk = seq + L - first;
  const int q_first = qb * QBT;
  const int q_last = min(q_first + QBT - 1, L - 1);
  const int kmax_last = nk - L + q_last;
  const int kmin_first = p.window ? max(0, nk - L + q_first - p.window + 1) : 0;
  int t_begin = kmin_first / NK, t_end = kmax_last / NK;
  if (p.nsplit > 1) {
    const int ntiles = t_end - t_begin + 1;
    const int per = (ntiles + p.nsplit - 1) / p.nsplit;
    const int tb = t_begin + split * per;
    t_end = min(t_end, tb + per - 1);
    t_begin = tb;  // may exceed t_end: empty split
  }
  const size_t tb0 = (size_t)(b * 2 + h) * p.ntk;
  if (threadIdx.x == 0) {
    for (int s = 0; s < ASTAGES; ++s) {
      mbar_init(bars + 8 * s, 1);
      mbar_init(bars + 8 * ASTAGES + 8 * s, 4 * NWG);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (threadIdx.x < 128) {
    // ---------------- producer warpgroup (one thread issues the bulk copies) ----------------
    const int ptid = threadIdx.x;
    if constexpr (NWG >= 3 || PIPE2 || PIPE3) asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n");
    else asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (ptid == 0) {
      if constexpr (ATTN_EARLY_Q) pdl_wait_attn();  // the staged K/V tiles
      if (ATTN_PF && p.pf != nullptr) {
        // the attention leaves DRAM mostly idle: warm L2 with this CTA's slice of the next GEMM's weight
        const unsigned long long nct = (unsigned long long)gridDim.x * gridDim.y * gridDim.z;
        const unsigned long long cid = ((unsigned long long)blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
        const unsigned long long per = (p.pf_bytes / nct + 255ull) & ~255ull;
        const unsigned long long b0 = cid * per, b1 = min(b0 + per, p.pf_bytes);
        for (unsigned long long off = b0; off < b1; off += 32768ull)
          prefetch_l2(p.pf + off, (uint32_t)min(32768ull, b1 - off) & ~15u);
      }
      int s = 0;
      uint32_t ph = 0;
      // PIPE3 always issues QK(t_begin + 1): a single-tile range gets a dummy second load (tile t_end again)
      constexpr bool DUMMY = PIPE3 || (PIPE && RRS && ATTN_EARLY_QK);  // always issue QK(t_begin + 1)
      const int t_last = (DUMMY && t_begin == t_end) ? t_end + 1 : t_end;
      for (int t = t_begin; t <= t_last; ++t) {
        mbar_wait(bars + 8 * ASTAGES + 8 * s, ph ^ 1);
        const uint32_t full = bars + 8 * s;
        mbar_expect_tx(full, STAGE);
        const uint32_t dst = smem_u32(ring + s * STAGE);
        const int tt = min(t, t_end);
        bulk_g2s(dst, p.kt + (tb0 + tt) * TILE_K, TILE_K, full);
        bulk_g2s(dst + TILE_K, p.vt + (tb0 + tt) * TILE_V, TILE_V, full);
        if (++s == ASTAGES) { s = 0; ph ^= 1; }
      }
    }
    return;
  }
  // ---------------- consumers (warpgroups 1 .. NWG) ----------------
  // setmaxnreg moves registers inside the CTA's launch allocation: 640 threads launch with 96 each, and the producer's
  // 72 x 128 freed registers cover at most +16 for each of the 512 consumer threads
  if constexpr (NWG == 4) asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n");
  else if constexpr (NWG == 3) asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n");
  else if constexpr (PIPE2 || PIPE3) asm volatile("setmaxnreg.inc.sync.aligned.u32 240;\n");
  else asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
  const int ctid = threadIdx.x - 128;
  const int wg = ctid >> 7, w = (ctid >> 5) & 3, lane = ctid & 31;
  const int g = lane >> 2, t4 = lane & 3;
  // stage Q: row r = (token q_first + r/8, head 8h + r%8) -> smem SW64
  for (int i = ctid; i < 64 * NWG * 4; i += 128 * NWG) {
    const int r = i >> 2, c = i & 3;
    const int tok = q_first + (r >> 3);
    uint4 v = make_uint4(0, 0, 0, 0);
    if (tok < L) {
      const size_t trow = (size_t)b * L + tok;
      v = *reinterpret_cast<const uint4*>(p.q + (trow * 16 + 8 * h + (r & 7)) * 64 + c * 16);
    }
    *reinterpret_cast<uint4*>(qs + r * 64 + ((c ^ ((r >> 1) & 3)) << 4)) = v;
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  named_bar_sync(1, 128 * NWG);
  // this thread's rows: A = (token q_first + 8wg + 2w, head g), B = token + 1
  const int tokA = q_first + 8 * wg + 2 * w, tokB = tokA + 1;
  const int kmaxA = nk - L + tokA, kmaxB = nk - L + tokB;
  const int kminA = p.window ? kmaxA - p.window + 1 : -1, kminB = p.window ? kmaxB - p.window + 1 : -1;
  AttnState stt;
#pragma unroll
  for (int i = 0; i < 36; ++i) stt.o[i] = 0.f;
  stt.mA = -1e30f; stt.mB = -1e30f; stt.nready = 0;
  AttnCtx cx{p, qs, ring, bars, wg, w, lane, g, t4, kmaxA, kmaxB, kminA, kminB, nk, L, q_first, q_last, t_begin, t_end,
             desc_sw64(smem_u32(qs + wg * 64 * 64)), desc_sw64(smem_u32(ring)), desc_sw128(smem_u32(ring + TILE_K)), t_begin};
  // the output gate, loaded before the tile loop so that the epilogue does not wait on global loads (variants with
  // registers to spare only: the pipelined ones would spill)
  constexpr bool GPF = ATTN_GATE_PF && !PIPE && !PIPE2 && !PIPE2H && !PIPE3 && !HALF && NWG <= 3;
  uint32_t gpf[2][8];
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int tok = half ? tokB : tokA;
#pragma unroll
    for (int jj = 0; jj < 8; ++jj) gpf[half][jj] = 0u;
    if (GPF && !ATTN_RAW_OUT && p.nsplit == 1 && tok < L) {  // ATTN_RAW_OUT: no gate to prefetch
      const __nv_bfloat16* gp = p.qkv + ((size_t)b * L + tok) * 2304 + 1280 + (8 * h + g) * 64;
#pragma unroll
      for (int jj = 0; jj < 8; ++jj) gpf[half][jj] = *reinterpret_cast<const uint32_t*>(gp + 8 * jj + 2 * t4);
    }
  }
  float s0[64];
  if (OVL && t_begin <= t_end) {
    mbar_wait(bars, 0);
    issue_qk(cx, s0, 0);
    wg_wait<0>();
  }
  if constexpr (PIPE2H) {
    float s1[32];
    attn_pipe2h(cx, stt, s0, s1);
  } else if constexpr (HALF) {
    for (int t = t_begin; t <= t_end; ++t) attn_step_h<EXPMODE>(cx, stt, s0, t);
  } else if constexpr (PIPE3) {
    if (wg == NWG - 1 && t_begin <= t_end) named_bar_arrive(4, 256);  // warpgroup 0 starts
    float s1[64];
#define ATTN_P3_RR NWG
    attn_pipe3<ATTN_P3_RR>(cx, stt, s0, s1);
  } else if constexpr (PIPE2) {
    float s1[64];
    attn_pipe2<EXPMODE>(cx, stt, s0, s1);
  } else if constexpr (PIPE && RRS) {
    if (wg == NWG - 1 && t_begin <= t_end) named_bar_arrive(4, 256);  // warpgroup 0 starts
    if constexpr (ATTN_EARLY_QK) attn_pipe_eq<EXPMODE, NWG>(cx, stt, s0);
    else attn_pipe<EXPMODE, NWG>(cx, stt, s0);
  } else if constexpr (PIPE) attn_pipe<EXPMODE>(cx, stt, s0);
  else if constexpr (RRS) {
    if (wg == NWG - 1 && t_begin <= t_end) named_bar_arrive(4, 256);  // warpgroup 0 starts
    for (int t = t_begin; t <= t_end; ++t) attn_step<EXPMODE, OVL, NWG>(cx, stt, s0, t);
  } else
    for (int t = t_begin; t <= t_end; ++t) attn_step<EXPMODE, OVL>(cx, stt, s0, t);
  float* o = stt.o;
  const float mA = stt.mA, mB = stt.mB;
  // the denominator (column 64) sits in the t4 == 0 lane of each quad
  const float lA = __shfl_sync(0xffffffffu, o[32], lane & ~3), lB = __shfl_sync(0xffffffffu, o[34], lane & ~3);
  const int head = 8 * h + g;
  // ---- epilogue: partials for a split, else O / l, per-head RMSNorm, * sigmoid(gate) ----
  if (p.nsplit > 1) {
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int tok = half ? tokB : tokA;
      if (tok >= L) continue;
      const size_t trow = (size_t)b * L + tok;
      const size_t T = (size_t)gridDim.z * L;
      float* wp = p.ws + ((size_t)split * T * 16 + trow * 16 + head) * 66;
#pragma unroll
      for (int jj = 0; jj < 8; ++jj)
        *reinterpret_cast<float2*>(wp + 8 * jj + 2 * t4) = make_float2(o[4 * jj + 2 * half], o[4 * jj + 2 * half + 1]);
      if (t4 == 0) {
        wp[64] = half ? mB : mA;
        wp[65] = half ? lB : lA;
      }
    }
    return;
  }
  const float iA = p.v_scale / lA, iB = p.v_scale / lB;
  float ssA = 0.f, ssB = 0.f;
#pragma unroll
  for (int jj = 0; jj < 8; ++jj) {
    o[4 * jj] *= iA; o[4 * jj + 1] *= iA; o[4 * jj + 2] *= iB; o[4 * jj + 3] *= iB;
    ssA += o[4 * jj] * o[4 * jj] + o[4 * jj + 1] * o[4 * jj + 1];
    ssB += o[4 * jj + 2] * o[4 * jj + 2] + o[4 * jj + 3] * o[4 * jj + 3];
  }
  ssA += __shfl_xor_sync(0xffffffffu, ssA, 1);
  ssA += __shfl_xor_sync(0xffffffffu, ssA, 2);
  ssB += __shfl_xor_sync(0xffffffffu, ssB, 1);
  ssB += __shfl_xor_sync(0xffffffffu, ssB, 2);
  // ATTN_RAW_OUT: no output norm
  const float rA = ATTN_RAW_OUT ? 1.f : rsqrtf(ssA / 64.f + 1e-5f), rB = ATTN_RAW_OUT ? 1.f : rsqrtf(ssB / 64.f + 1e-5f);
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int tok = half ? tokB : tokA;
    if (tok >= L) continue;
    const size_t trow = (size_t)b * L + tok;
    const float rr = half ? rB : rA;
    const __nv_bfloat16* gp = p.qkv + trow * 2304 + 1280 + head * 64;
    __nv_bfloat16* op = p.out + trow * 1024 + head * 64;
#pragma unroll
    for (int jj = 0; jj < 8; ++jj) {
      const int d = 8 * jj + 2 * t4;
      float2 gv;
      if constexpr (GPF || ATTN_RAW_OUT) {  // ATTN_RAW_OUT: the gate registers stay zero, nothing is loaded
        const uint32_t gbits = gpf[half][jj];
        gv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gbits));
      } else {
        gv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gp + d));
      }
      const float x0 = o[4 * jj + 2 * half] * rr, x1 = o[4 * jj + 2 * half + 1] * rr;
      // ATTN_RAW_OUT: no gate
      const float y0 = ATTN_RAW_OUT ? x0 : x0 / (1.f + __expf(-gv.x)), y1 = ATTN_RAW_OUT ? x1 : x1 / (1.f + __expf(-gv.y));
      *reinterpret_cast<__nv_bfloat162*>(op + d) = __floats2bfloat162_rn(y0, y1);
    }
  }
}

// ---------------- stream-K attention ----------------
// The (pair, key tile) space, pair = (batch, query block, kv head) in that order, is cut into gridDim.x equal ranges of W
// tiles, one per CTA, so every CTA (and SM) gets the same work: a fixed grid of nqb x 2 x B CTAs leaves the last wave
// part-empty (T=753 full: 128 CTAs on 132 SMs; T=3012 full: 256 CTAs = 1.94 waves). A CTA runs its range as one segment
// per pair it touches, each writing a partial (O, m, l) for the pair's QBT x 8 rows to ws slot pair + cta (unique: every
// segment starts at a pair or a CTA boundary, so slots run 0 .. npairs + G - 2); attn_combine_sk_kernel merges them. The ring (stage, phase) continues across segments, and the exp-turn
// hand-off of the last warpgroup at a segment's end opens the next segment (no extra start arrive after segment 0).
#define ATTN_SK_MAXPAIRS 1536
DEVI void sk_pair(const AttnArgs& p, int QBT, int pp, int& b, int& qb, int& h, int& tb, int& te, int& nk) {
  h = pp & 1;
  const int bq = pp >> 1;
  b = bq / p.nqb;
  qb = bq - b * p.nqb;
  const int L = p.L, seq = p.seq_lens[b];
  const int first = p.window ? max(0, seq - p.window + 1) : 0;
  nk = seq + L - first;
  const int q_first = qb * QBT, q_last = min(q_first + QBT - 1, L - 1);
  const int kmin_first = p.window ? max(0, nk - L + q_first - p.window + 1) : 0;
  tb = kmin_first / NK;
  te = (nk - L + q_last) / NK;
}

template <int NWG, int EXPMODE, bool PIPE, bool RRS>
__global__ void __launch_bounds__(128 * (NWG + 1), 1) attn_fwd_sk_kernel(AttnArgs p) {
  pdl_enter_attn();
  constexpr int QBT = 8 * NWG, NT = 128 * (NWG + 1);
  constexpr int PER = (ATTN_SK_MAXPAIRS + NT - 1) / NT;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t pad = ((raw + 1023) & ~1023u) - raw;
  uint8_t* base = smem_raw + pad;
  const uint32_t bars = smem_u32(base);
  uint8_t* qs = base + 1024;
  uint8_t* ring = qs + 4096 * NWG;
  __shared__ int s_pre[ATTN_SK_MAXPAIRS + 1];
  __shared__ int s_wsum[NT / 32];
  const int npairs = p.nb * p.nqb * 2;
  // per-pair tile counts -> inclusive prefix s_pre[pp + 1] (thread i owns pairs [i * PER, i * PER + PER))
  {
    int cnt[PER];
    int sum = 0;
#pragma unroll
    for (int k = 0; k < PER; ++k) {
      const int pp = threadIdx.x * PER + k;
      int n = 0;
      if (pp < npairs) {
        int b, qb, h, tb, te, nk;
        sk_pair(p, QBT, pp, b, qb, h, tb, te, nk);
        n = max(0, te - tb + 1);
      }
      cnt[k] = n;
      sum += n;
    }
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    int incl = sum;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += v;
    }
    if (lane == 31) s_wsum[wid] = incl;
    __syncthreads();
    int wbase = 0;
    for (int i = 0; i < wid; ++i) wbase += s_wsum[i];
    int run = wbase + incl - sum;  // exclusive prefix of this thread's first pair
#pragma unroll
    for (int k = 0; k < PER; ++k) {
      const int pp = threadIdx.x * PER + k;
      run += cnt[k];
      if (pp < npairs) s_pre[pp + 1] = run;
    }
    if (threadIdx.x == 0) s_pre[0] = 0;
  }
  if (threadIdx.x == 0) {
    for (int s = 0; s < ASTAGES; ++s) {
      mbar_init(bars + 8 * s, 1);
      mbar_init(bars + 8 * ASTAGES + 8 * s, 4 * NWG);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int total = s_pre[npairs];
  const int W = (total + (int)gridDim.x - 1) / (int)gridDim.x;
  const int r0 = min((int)blockIdx.x * W, total), r1 = min(r0 + W, total);
  // first pair of the range: the last pp with s_pre[pp] <= r0 (binary search)
  int lo = 0, hi = npairs - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (s_pre[mid] <= r0) lo = mid; else hi = mid - 1;
  }
  const int pp0 = lo;
  if (threadIdx.x == 0) {  // for attn_combine_sk_kernel: W, the prefix, each CTA's first pair
    p.skbuf[2 + npairs + blockIdx.x] = pp0;
    if (blockIdx.x == 0) p.skbuf[0] = W;
  }
  if (blockIdx.x == 0)
    for (int i = threadIdx.x; i <= npairs; i += NT) p.skbuf[1 + i] = s_pre[i];
  if (threadIdx.x < 128) {
    // ---------------- producer warpgroup ----------------
    if constexpr (NWG >= 3) asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n");
    else asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (threadIdx.x == 0) {
      int s = 0;
      uint32_t ph = 0;
      for (int pp = pp0; r0 < r1 && pp < npairs && s_pre[pp] < r1; ++pp) {
        int b, qb, h, tb, te, nk;
        sk_pair(p, QBT, pp, b, qb, h, tb, te, nk);
        const int l0 = max(r0, s_pre[pp]) - s_pre[pp], l1 = min(r1, s_pre[pp + 1]) - s_pre[pp];
        const size_t tb0 = (size_t)(b * 2 + h) * p.ntk;
        for (int t = tb + l0; t < tb + l1; ++t) {
          mbar_wait(bars + 8 * ASTAGES + 8 * s, ph ^ 1);
          const uint32_t full = bars + 8 * s;
          mbar_expect_tx(full, STAGE);
          const uint32_t dst = smem_u32(ring + s * STAGE);
          bulk_g2s(dst, p.kt + (tb0 + t) * TILE_K, TILE_K, full);
          bulk_g2s(dst + TILE_K, p.vt + (tb0 + t) * TILE_V, TILE_V, full);
          if (++s == ASTAGES) { s = 0; ph ^= 1; }
        }
      }
    }
    return;
  }
  // ---------------- consumers ----------------
  if constexpr (NWG == 3) asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n");
  else asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
  const int ctid = threadIdx.x - 128;
  const int wg = ctid >> 7, w = (ctid >> 5) & 3, lane = ctid & 31;
  const int g = lane >> 2, t4 = lane & 3;
  // the consumers' loop state (pair, ring position) lives in shared memory, not in registers across the tile loop:
  // ctid 0 writes the next segment's values after the post-staging barrier; everyone reads them after the top barrier
  __shared__ int s_loop[2];
  if (ctid == 0) { s_loop[0] = pp0; s_loop[1] = 0; }
  for (int seg = 0;; ++seg) {
    named_bar_sync(1, 128 * NWG);  // (also: every consumer warpgroup is done with the previous segment's Q)
    const int pp = reinterpret_cast<volatile int*>(s_loop)[0], ring0 = reinterpret_cast<volatile int*>(s_loop)[1];
    if (!(r0 < r1 && pp < p.nb * p.nqb * 2 && s_pre[pp] < r1)) break;
    int b, qb, h, tb, te, nk;
    sk_pair(p, QBT, pp, b, qb, h, tb, te, nk);
    const int l0 = max(r0, s_pre[pp]) - s_pre[pp], l1 = min(r1, s_pre[pp + 1]) - s_pre[pp];
    const int stb = tb + l0, ste = tb + l1 - 1;
    const int L = p.L;
    const int q_first = qb * QBT, q_last = min(q_first + QBT - 1, L - 1);
    for (int i = ctid; i < 64 * NWG * 4; i += 128 * NWG) {
      const int r = i >> 2, c = i & 3;
      const int tok = q_first + (r >> 3);
      uint4 v = make_uint4(0, 0, 0, 0);
      if (tok < L) {
        const size_t trow = (size_t)b * L + tok;
        v = *reinterpret_cast<const uint4*>(p.q + (trow * 16 + 8 * h + (r & 7)) * 64 + c * 16);
      }
      *reinterpret_cast<uint4*>(qs + r * 64 + ((c ^ ((r >> 1) & 3)) << 4)) = v;
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    named_bar_sync(1, 128 * NWG);
    if (ctid == 0) { s_loop[0] = pp + 1; s_loop[1] = ring0 + ste - stb + 1; }  // read after the next top barrier
    const int tokA = q_first + 8 * wg + 2 * w, tokB = tokA + 1;
    const int kmaxA = nk - L + tokA, kmaxB = nk - L + tokB;
    const int kminA = p.window ? kmaxA - p.window + 1 : -1, kminB = p.window ? kmaxB - p.window + 1 : -1;
    AttnState stt;
#pragma unroll
    for (int i = 0; i < 36; ++i) stt.o[i] = 0.f;
    stt.mA = -1e30f; stt.mB = -1e30f; stt.nready = 0;
    AttnCtx cx{p, qs, ring, bars, wg, w, lane, g, t4, kmaxA, kmaxB, kminA, kminB, nk, L, q_first, q_last, stb, ste,
               desc_sw64(smem_u32(qs + wg * 64 * 64)), desc_sw64(smem_u32(ring)), desc_sw128(smem_u32(ring + TILE_K)),
               stb - ring0};
    float s0[64];
    if constexpr (PIPE && RRS) {
      if (seg == 0 && wg == NWG - 1) named_bar_arrive(4, 256);  // warpgroup 0 starts (later segments: the last hand-off)
      attn_pipe<EXPMODE, NWG>(cx, stt, s0);
    } else {
      for (int t = stb; t <= ste; ++t) attn_step<EXPMODE, false>(cx, stt, s0, t);
    }
    // partial (O unnormalized, m, l) of this segment: slot blockIdx.x * MAXSEG + seg, row (token in block) * 8 + g
    float* o = stt.o;
    const float lA = __shfl_sync(0xffffffffu, o[32], lane & ~3), lB = __shfl_sync(0xffffffffu, o[34], lane & ~3);
    float* wslot = p.ws + ((size_t)pp + blockIdx.x) * (QBT * 8 * 66);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int tok = half ? tokB : tokA;
      if (tok >= L) continue;
      float* wp = wslot + ((tok - q_first) * 8 + g) * 66;
#pragma unroll
      for (int jj = 0; jj < 8; ++jj)
        *reinterpret_cast<float2*>(wp + 8 * jj + 2 * t4) = make_float2(o[4 * jj + 2 * half], o[4 * jj + 2 * half + 1]);
      if (t4 == 0) {
        wp[64] = half ? stt.mB : stt.mA;
        wp[65] = half ? lB : lA;
      }
    }
  }
}

// stream-K merge: one warp per R (token, head) rows (adjacent heads of one kv head), the pair's partials from the CTAs
// whose ranges cover it, then O / l, the per-head RMSNorm and * sigmoid(gate)
template <int R, int QBT>
__global__ void __launch_bounds__(256) attn_combine_sk_kernel(const float* __restrict__ ws, const int* __restrict__ skbuf,
                                                              int T, int L, int nqb, const __nv_bfloat16* __restrict__ qkv,
                                                              __nv_bfloat16* __restrict__ out, float c, float v_scale) {
  pdl_enter_attn();
  const int wid = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (wid >= T * (16 / R)) return;
  const int r0 = R * wid;
  const int tok = r0 >> 4, head = r0 & 15;
  const int b = tok / L, tq = tok - b * L, qb = tq / QBT;
  const int npairs = (T / L) * nqb * 2;
  const int pp = (b * nqb + qb) * 2 + (head >> 3);
  const int W = skbuf[0];
  const int* pre = skbuf + 1;
  const int i0 = pre[pp] / W, i1 = (pre[pp + 1] - 1) / W;
  const int rowp = (tq - qb * QBT) * 8 + (head & 7);
  float M[R], o0[R], o1[R], l[R];
#pragma unroll
  for (int r = 0; r < R; ++r) { M[r] = -1e30f; o0[r] = 0.f; o1[r] = 0.f; l[r] = 0.f; }
  for (int i = i0; i <= i1; ++i) {
    const float* wp = ws + (((size_t)pp + i) * (QBT * 8) + rowp) * 66;
#pragma unroll
    for (int r = 0; r < R; ++r) M[r] = fmaxf(M[r], wp[66 * r + 64]);
  }
  for (int i = i0; i <= i1; ++i) {
    const float* wp = ws + (((size_t)pp + i) * (QBT * 8) + rowp) * 66;
    float ls[R], ms[R];
    float2 v[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
      ls[r] = wp[66 * r + 65];
      ms[r] = wp[66 * r + 64];
      v[r] = *reinterpret_cast<const float2*>(wp + 66 * r + 2 * lane);
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if (ls[r] != 0.f) {
        const float sc = exp2f((ms[r] - M[r]) * c);
        o0[r] += sc * v[r].x; o1[r] += sc * v[r].y; l[r] += sc * ls[r];
      }
    }
  }
  float ss[R];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const float inv = v_scale / l[r];
    o0[r] *= inv; o1[r] *= inv;
    ss[r] = o0[r] * o0[r] + o1[r] * o1[r];
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
    for (int r = 0; r < R; ++r) ss[r] += __shfl_xor_sync(0xffffffffu, ss[r], off);
  }
  const __nv_bfloat16* gp = qkv + (size_t)tok * 2304 + 1280 + head * 64 + 2 * lane;
  __nv_bfloat16* op = out + (size_t)tok * 1024 + head * 64 + 2 * lane;
#pragma unroll
  for (int r = 0; r < R; ++r) {
    if (ATTN_RAW_OUT) {  // no output norm, no gate
      *reinterpret_cast<__nv_bfloat162*>(op + 64 * r) = __floats2bfloat162_rn(o0[r], o1[r]);
      continue;
    }
    const float rr = rsqrtf(ss[r] / 64.f + 1e-5f);
    const float2 gv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gp + 64 * r));
    *reinterpret_cast<__nv_bfloat162*>(op + 64 * r) =
        __floats2bfloat162_rn(o0[r] * rr / (1.f + __expf(-gv.x)), o1[r] * rr / (1.f + __expf(-gv.y)));
  }
}


// Same merge, R (token, head) rows per warp (adjacent heads of one token): all R rows' loads are in flight together.
template <int R>
__global__ void __launch_bounds__(256) attn_combine2_kernel(const float* __restrict__ ws, int nsplit, int T,
                                                            const __nv_bfloat16* __restrict__ qkv, __nv_bfloat16* __restrict__ out,
                                                            float c, float v_scale) {
  pdl_enter_attn();
  const int wid = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (wid >= T * (16 / R)) return;
  const int r0 = R * wid;  // rows r0 .. r0 + R - 1: token r0 >> 4, heads (r0 & 15) ..
  const int tok = r0 >> 4, head = r0 & 15;
  float M[R], o0[R], o1[R], l[R];
#pragma unroll
  for (int r = 0; r < R; ++r) { M[r] = -1e30f; o0[r] = 0.f; o1[r] = 0.f; l[r] = 0.f; }
  for (int s = 0; s < nsplit; ++s) {
    const float* wp = ws + ((size_t)s * T * 16 + r0) * 66;
#pragma unroll
    for (int r = 0; r < R; ++r) M[r] = fmaxf(M[r], wp[66 * r + 64]);
  }
  for (int s = 0; s < nsplit; ++s) {
    const float* wp = ws + ((size_t)s * T * 16 + r0) * 66;
    float ls[R], ms[R];
    float2 v[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
      ls[r] = wp[66 * r + 65];
      ms[r] = wp[66 * r + 64];
      v[r] = *reinterpret_cast<const float2*>(wp + 66 * r + 2 * lane);
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if (ls[r] != 0.f) {  // an empty split contributes nothing
        const float sc = exp2f((ms[r] - M[r]) * c);
        o0[r] += sc * v[r].x; o1[r] += sc * v[r].y; l[r] += sc * ls[r];
      }
    }
  }
  float ss[R];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const float inv = v_scale / l[r];
    o0[r] *= inv; o1[r] *= inv;
    ss[r] = o0[r] * o0[r] + o1[r] * o1[r];
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
    for (int r = 0; r < R; ++r) ss[r] += __shfl_xor_sync(0xffffffffu, ss[r], off);
  }
  const __nv_bfloat16* gp = qkv + (size_t)tok * 2304 + 1280 + head * 64 + 2 * lane;
  __nv_bfloat16* op = out + (size_t)tok * 1024 + head * 64 + 2 * lane;
#pragma unroll
  for (int r = 0; r < R; ++r) {
    if (ATTN_RAW_OUT) {  // no output norm, no gate
      *reinterpret_cast<__nv_bfloat162*>(op + 64 * r) = __floats2bfloat162_rn(o0[r], o1[r]);
      continue;
    }
    const float rr = rsqrtf(ss[r] / 64.f + 1e-5f);
    const float2 gv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gp + 64 * r));
    *reinterpret_cast<__nv_bfloat162*>(op + 64 * r) =
        __floats2bfloat162_rn(o0[r] * rr / (1.f + __expf(-gv.x)), o1[r] * rr / (1.f + __expf(-gv.y)));
  }
}

}  // namespace okc_attn
'''

ATTN_GLUE = r'''
#include <cuda_runtime.h>
using namespace okc_moe;

template <typename... KArgs, typename... Args>
static inline void okc_launch(void (*k)(KArgs...), dim3 g, dim3 b, size_t smem, cudaStream_t st, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = g; cfg.blockDim = b; cfg.dynamicSmemBytes = smem; cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, k, ((KArgs)args)...);
}
static int g_attn_merge_host = 0;
// ---- attention ----
#define ATTN_HALF_MAX 640  // per-head prep grids below this use half-tile blocks
void k_attn_prep(const void* kc, const void* vc, const int* page_table, int max_pages, int page, const int* seq_lens, int B, int L,
                 int window, int ntk, void* kt, void* vt, cudaStream_t st, int part) {
  if (ntk * B >= 264) {  // long contexts: both heads per block (full cache rows, one page-table read per key)
    dim3 grid((unsigned)ntk, 1, (unsigned)B);
    okc_launch(okc_attn::attn_prep2_kernel, grid, dim3(256), 0, st, (const uint8_t*)kc, (const uint8_t*)vc, page_table, max_pages, page, seq_lens, L,
               window, ntk, (uint8_t*)kt, (uint8_t*)vt, part);
  } else if (2 * ntk * B >= ATTN_HALF_MAX) {  // one head per block
    dim3 grid((unsigned)ntk, 2, (unsigned)B);
    okc_launch(okc_attn::attn_prep_kernel<1>, grid, dim3(256), 0, st, (const uint8_t*)kc, (const uint8_t*)vc, page_table, max_pages, page, seq_lens, L,
               window, ntk, (uint8_t*)kt, (uint8_t*)vt, part);
  } else {  // few tiles (short sliding windows): one head and half a tile per block
    dim3 grid((unsigned)(2 * ntk), 2, (unsigned)B);
    okc_launch(okc_attn::attn_prep_kernel<2>, grid, dim3(256), 0, st, (const uint8_t*)kc, (const uint8_t*)vc, page_table, max_pages, page, seq_lens, L,
               window, ntk, (uint8_t*)kt, (uint8_t*)vt, part);
  }
}
#define ATTN_CR 2  // (token, head) rows per warp in the split merge (Oct 26 search: 2 +0.03..0.06% over 4)
void k_attn_fwd(const void* q, const void* kt, const void* vt, const int* seq_lens, const void* qkv, void* out, int B, int L,
                int window, int ntk, float c, float v_scale, int smem, int nsplit, float* ws, int variant, cudaStream_t st,
                const void* pf, unsigned long long pf_bytes) {
  okc_attn::AttnArgs a;
  a.q = (const uint8_t*)q; a.kt = (const uint8_t*)kt; a.vt = (const uint8_t*)vt; a.seq_lens = seq_lens;
  a.qkv = (const __nv_bfloat16*)qkv; a.out = (__nv_bfloat16*)out;
  const int nwg = variant == 99 ? 1 : (variant == 64 ? 4 : ((variant & 8) ? 3 : 2));
  a.L = L; a.window = window; a.ntk = ntk; a.nqb = (L + 8 * nwg - 1) / (8 * nwg); a.c = c; a.v_scale = v_scale;
  a.zero = 0;
  a.pf = (const uint8_t*)pf; a.pf_bytes = pf_bytes;
  a.sk = 0; a.nb = B; a.skbuf = nullptr;
  if (nsplit < 0) {  // stream-K: grid -nsplit; ws = [int header: W, pair prefix, first pairs | partials]
    const int G = -nsplit, npairs = B * a.nqb * 2;
    const int hdr = ((2 + npairs + 1 + G) + 63) & ~63;
    a.sk = G; a.skbuf = reinterpret_cast<int*>(ws); a.ws = ws + hdr; a.nsplit = 1;
    if (variant == 43) okc_launch(okc_attn::attn_fwd_sk_kernel<3, 0, true, true>, dim3((unsigned)G), dim3(512), (size_t)smem, st, a);
    else okc_launch(okc_attn::attn_fwd_sk_kernel<3, 0, false, false>, dim3((unsigned)G), dim3(512), (size_t)smem, st, a);
    const int T = B * L;
    okc_launch(okc_attn::attn_combine_sk_kernel<ATTN_CR, 24>, dim3((T * (16 / ATTN_CR) + 7) / 8), dim3(256), 0, st, (const float*)(ws + hdr),
               (const int*)ws, T, L, a.nqb, (const __nv_bfloat16*)qkv, (__nv_bfloat16*)out, c, v_scale);
    return;
  }
  a.nsplit = nsplit; a.ws = nsplit > 1 ? ws : nullptr;
  dim3 grid((unsigned)a.nqb, (unsigned)(2 * nsplit), (unsigned)B);
  switch (variant) {
    case 0: okc_launch(okc_attn::attn_fwd_kernel<2, 0, false>, grid, dim3(384), (size_t)smem, st, a); break;
    case 1: okc_launch(okc_attn::attn_fwd_kernel<2, 16, false>, grid, dim3(384), (size_t)smem, st, a); break;
    case 8: okc_launch(okc_attn::attn_fwd_kernel<3, 0, false>, grid, dim3(512), (size_t)smem, st, a); break;
    case 9: okc_launch(okc_attn::attn_fwd_kernel<3, 16, false>, grid, dim3(512), (size_t)smem, st, a); break;
    case 16: okc_launch(okc_attn::attn_fwd_kernel<2, 0, true>, grid, dim3(384), (size_t)smem, st, a); break;
    case 43: okc_launch(okc_attn::attn_fwd_kernel<3, 0, false, true, false, true>, grid, dim3(512), (size_t)smem, st, a); break;
    default: okc_launch(okc_attn::attn_fwd_kernel<3, 0, true>, grid, dim3(512), (size_t)smem, st, a); break;
  }
  if (nsplit > 1 && !g_attn_merge_host) {  // (with the in-kernel merge the last split's CTA writes the output)
    const int T = B * L;
    okc_launch(okc_attn::attn_combine2_kernel<ATTN_CR>, dim3((T * (16 / ATTN_CR) + 7) / 8), dim3(256), 0, st, ws, nsplit, T, (const __nv_bfloat16*)qkv, (__nv_bfloat16*)out,
               c, v_scale);
  }
}
void k_attn_set_prof(void* p) {
}
void k_attn_init(int smem) {
  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<2, 0, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<2, 16, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<3, 0, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<3, 16, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<2, 0, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<3, 0, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaFuncSetAttribute(okc_attn::attn_fwd_kernel<3, 0, false, true, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaFuncSetAttribute(okc_attn::attn_fwd_sk_kernel<3, 0, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaFuncSetAttribute(okc_attn::attn_fwd_sk_kernel<3, 0, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
}
'''

ATTN_CPP = r'''
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
void k_attn_prep(const void* kc, const void* vc, const int* page_table, int max_pages, int page, const int* seq_lens, int B, int L,
                 int window, int ntk, void* kt, void* vt, cudaStream_t st, int part);
void k_attn_fwd(const void* q, const void* kt, const void* vt, const int* seq_lens, const void* qkv, void* out, int B, int L,
                int window, int ntk, float c, float v_scale, int smem, int nsplit, float* ws, int variant, cudaStream_t st,
                const void* pf, unsigned long long pf_bytes);
void k_attn_init(int smem);
void k_attn_set_prof(void* p);

static cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream(); }

void attn_prep(torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table, torch::Tensor seq_lens, int64_t page, int64_t L,
               int64_t window, int64_t ntk, torch::Tensor kt, torch::Tensor vt, int64_t part) {
  k_attn_prep(kc.data_ptr(), vc.data_ptr(), page_table.data_ptr<int>(), (int)page_table.size(1), (int)page, seq_lens.data_ptr<int>(),
              (int)seq_lens.size(0), (int)L, (int)window, (int)ntk, kt.data_ptr(), vt.data_ptr(), cur(), (int)part);
}
void attn_fwd(torch::Tensor q, torch::Tensor kt, torch::Tensor vt, torch::Tensor seq_lens, torch::Tensor qkv, torch::Tensor out,
              int64_t L, int64_t window, int64_t ntk, double c, double v_scale, int64_t smem, int64_t nsplit, torch::Tensor ws,
              int64_t variant, torch::Tensor pf) {
  k_attn_fwd(q.data_ptr(), kt.data_ptr(), vt.data_ptr(), seq_lens.data_ptr<int>(), qkv.data_ptr(), out.data_ptr(),
             (int)seq_lens.size(0), (int)L, (int)window, (int)ntk, (float)c, (float)v_scale, (int)smem, (int)nsplit,
             nsplit != 1 ? ws.data_ptr<float>() : nullptr, (int)variant, cur(), pf.numel() ? pf.data_ptr() : nullptr,
             (unsigned long long)(pf.numel() * pf.element_size()));
}
void attn_init(int64_t smem) { k_attn_init((int)smem); }
'''


_MOD = None


def _module():
    """The compiled extension, built once per process."""
    global _MOD
    if _MOD is None:
        from torch.utils.cpp_extension import load_inline

        from sglang.srt.layers.muse_spark.muse_spark_grouped_moe import CUDA_SRC as EXPERT_CUDA_SRC

        src = EXPERT_CUDA_SRC + ATTN_CUDA_SRC + ATTN_GLUE
        name = "muse_spark_prefill_attention_" + hashlib.sha1((src + ATTN_CPP).encode()).hexdigest()[:16]
        mod = load_inline(
            name=name,
            cpp_sources=ATTN_CPP,
            cuda_sources=src,
            functions=["attn_prep", "attn_fwd", "attn_init"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20", "--use_fast_math"],
            build_directory=tempfile.mkdtemp(prefix="muse_spark_prefill_attention_"),
            verbose=False,
        )
        mod.attn_init(ATTN_SMEM)
        _MOD = mod
    return _MOD


def _attn_splits(cfg, data, variant, nsm):
    """Key-range splits so that small batches still fill the GPU (each split keeps >= 8 key tiles)."""
    B, L, window = cfg["batch"], cfg["q_len"], cfg["window"]
    qb = ATTN_Q_ROWS_PER_WARPGROUP * ATTN_VARIANTS[variant][0]
    base = ((L + qb - 1) // qb) * 2 * B
    if base >= 2 * nsm:
        return 1
    keys = (window + qb) if window else data["page_table"].shape[1] * cfg["page_size"]
    nmax = max(1, min(ATTN_MAX_SPLITS, (keys // ATTN_KEY_TILE) // 8))
    if ATTN_SPLIT_MODE == 1:
        best = None
        for ns in range(1, nmax + 1):
            cost = -(-base * ns // nsm) / ns + (ATTN_SPLIT_PENALTY if ns > 1 else 0.0)
            if best is None or cost < best[0] - 1e-9:
                best = (cost, ns)
        return best[1]
    ns = min((2 * nsm + base - 1) // base, nmax)
    return max(1, min(ns, ATTN_MAX_SPLITS))



def _num_sms(device):
    return torch.cuda.get_device_properties(device).multi_processor_count


def fused_prefill_attention(*, q8, prefix_lens, k_cache, v_cache, page_table, q_len, page_size, softmax_scale,
                            out=None):
    """Causal attention of each request's q_len new tokens over its whole cached context.

    q8:          E4M3 [B * q_len, 16, 64]
    prefix_lens: int32 [B], cached tokens before the new block; the cache already holds the block's K/V
    k_cache:     E4M3 [pages, page_size, 2, 64]
    v_cache:     E4M3 [pages, page_size, 2, 64]
    page_table:  int32 [B, max_pages] covering at least prefix_lens + q_len tokens per request
    out:         optional bfloat16 [B * q_len, 16, 64] to write into
    Returns bfloat16 [B * q_len, 16, 64].
    """
    device = q8.device
    batch = prefix_lens.shape[0]
    tokens = batch * q_len
    mod = _module()
    cfg = {"batch": batch, "q_len": q_len, "window": 0, "page_size": page_size}
    nsplit = _attn_splits(cfg, {"page_table": page_table}, VARIANT, _num_sms(device))
    ntk = (page_table.shape[1] * page_size + ATTN_KEY_TILE - 1) // ATTN_KEY_TILE
    kt = torch.empty((batch, 2, ntk, ATTN_KEY_TILE * HD), dtype=torch.uint8, device=device)
    vt = torch.empty((batch, 2, ntk, 72 * ATTN_KEY_TILE), dtype=torch.uint8, device=device)
    mod.attn_prep(k_cache.view(torch.uint8), v_cache.view(torch.uint8), page_table, prefix_lens, page_size, q_len,
                  0, ntk, kt, vt, 0)
    if out is None:
        out = torch.empty((tokens, HQ, HD), dtype=torch.bfloat16, device=device)
    if nsplit > 1:
        ws = torch.empty((nsplit, tokens, HQ, ATTN_SPLIT_SLOT), dtype=torch.float32, device=device)
    else:
        ws = out
    no_pf = torch.empty((0,), dtype=torch.uint8, device=device)
    # With ATTN_RAW_OUT the kernels never read the gate operand; `out` stands in for it.
    mod.attn_fwd(q8.view(torch.uint8), kt, vt, prefix_lens, out, out, q_len, 0, ntk, softmax_scale * LOG2E, 1.0,
                 ATTN_SMEM, nsplit, ws, VARIANT, no_pf)
    return out


_FAILED = False


def _ready():
    """Build the extension on first use; on any failure log once and keep FA3."""
    global _FAILED
    if _FAILED:
        return False
    try:
        _module()
        return True
    except Exception as exc:  # noqa: BLE001
        _FAILED = True
        import logging

        logging.getLogger(__name__).warning("Muse Spark prefill attention unavailable, using FA3: %r", exc)
        return False


def maybe_fused_prefill_attention(*, q, layer, forward_batch, key_cache, value_cache, page_table, cache_seqlens,
                                  max_seqlen_q, page_size, causal, window_size, extra_kwargs, out):
    """Run the kernels in place of FA3 for a plain causal full-attention prefill, else return None.

    Called by the FA3 backend after the cache write, with FA3's own inputs: q already in the cache's E4M3, the
    paged cache, the request page table and the cache lengths (which count the new tokens).
    """
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    if not (
        forward_batch.forward_mode == ForwardMode.EXTEND
        and causal
        and tuple(window_size) == (-1, -1)
        and not extra_kwargs
        and layer.logit_cap == 0
        and not layer.is_cross_attention
        and layer.tp_q_head_num == HQ
        and layer.tp_k_head_num == HKV
        and layer.tp_v_head_num == HKV
        and layer.head_dim == HD
        and layer.v_head_dim == HD
        and q.dtype == torch.float8_e4m3fn
        and key_cache.dtype == torch.float8_e4m3fn
        and value_cache.dtype == torch.float8_e4m3fn
        and key_cache.is_contiguous()
        and value_cache.is_contiguous()
        and page_table is not None
        and page_table.dtype == torch.int32
        and page_table.is_contiguous()
        and cache_seqlens is not None
        and cache_seqlens.dtype == torch.int32
        and torch.cuda.get_device_capability(q.device)[0] == 9
    ):
        return None
    lens = forward_batch.extend_seq_lens_cpu
    if not lens:
        return None
    q_len = int(lens[0])
    batch = len(lens)
    # Uniform blocks only; short ones stay on FA3, whose launch is cheaper there.
    if (
        q_len < MIN_Q_LEN
        or any(int(n) != q_len for n in lens)
        or int(max_seqlen_q) != q_len
        or q.shape[0] != batch * q_len
        or cache_seqlens.shape[0] != batch
        or page_table.shape[0] != batch
    ):
        return None
    if out is not None and not (
        out.dtype == torch.bfloat16 and out.is_contiguous() and out.numel() == batch * q_len * HQ * HD
    ):
        out = None
    if not _ready():
        return None
    return fused_prefill_attention(
        q8=q.contiguous().view(-1, HQ, HD),
        prefix_lens=cache_seqlens - q_len,
        k_cache=key_cache,
        v_cache=value_cache,
        page_table=page_table,
        q_len=q_len,
        page_size=page_size,
        softmax_scale=layer.scaling,
        out=None if out is None else out.view(-1, HQ, HD),
    )
