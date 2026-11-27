# okc: problem=muse_prefill_layer
# Store original eight-bit block scales; form BF16 operands inside the timed kernel.
"""Muse prefill decoder layer on H200 (sm_90a).
- dense projections: cuBLAS BF16 GEMMs (torch.mm); router as SGLang's BF16 hi + lo pair with FP32 accumulation, both
  halves in one N=512 GEMM; top-8 + routing metadata in one multi-CTA CUDA kernel (per-CTA ranks, one global atomic per
  CTA and expert, last CTA builds the tile tables and resets its counters);
- attention: Triton QK-norm / RoPE / FP8 cache store + FP8 queries; per call, 128-key tiles per (request, kv-head) are
  built from the paged cache (K FP8 rows; V transposed, key order permuted inside 32-key chunks so softmax output packs
  straight into FP8 wgmma fragments); cached-prefix tiles on a side stream under the qkv GEMM. CUDA wgmma flash
  attention: FP8 Q.K^T (f16 accumulators), softmax without the exp unit (per-row reference maxima, E4M3 P codes from one
  f16 HFMA2 per two scores, lazy rescale, row sums from a row of ones under V^T on the tensor core), FP8 P.V, two
  consumer warpgroups (3, 192 GQA-packed rows per CTA) in a round-robin ping-pong, split-KV + merge, fused per-head
  output RMSNorm x sigmoid(gate);
- MoE: CUDA wgmma NVFP4 grouped GEMMs (up to 2K tokens both GEMMs run in one persistent kernel whose GEMM2 tiles start as
  soon as their GEMM1 row-blocks are stored; router GEMM + routing on a side stream under the pooler GEMM;
  swap-AB: weights are the RS-mode A operand, repacked losslessly into a bit layout
  where one shift + mask yields exact raw BF16 E2M1 bits, one HMUL2 applies the E4M3 block scale; tokens are bulk-copied
  pre-swizzled tiles), SwiGLU and post-expert-norm prep in the epilogues, routing metadata, pre-expert norm + scatter,
  weighted combine; Triton fallback for scale formats the fast path cannot take;
- residual boundaries: CUDA row kernels."""
import hashlib
import math
import os
import threading

import torch
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline


HIDDEN = 8192
BND_RC_MIN_T = 2000  # recompute-scheme boundaries from this token count
BND_M0_MIN_T = 2000  # plain 512-thread boundary kernels from this token count
D_EXPERT = 4096
LOCAL_EXPERTS = 32
N_EXPERTS = 256
TOP_K = 8
UNPOOL_SLICE = 1024
ROPE_THETA = 500000.0


# ======================================================================================================================
# CUDA: NVFP4 grouped expert GEMMs (wgmma), routing metadata, boundaries
NMAX = 128


def _wgmma_fn(n):
    nreg = n // 2
    dl = ",".join(f"%{i}" for i in range(nreg))
    a0 = nreg
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nreg))
    return (f"__device__ __forceinline__ void wgmma_n{n}(float* d, const uint32_t* a, uint64_t desc, int scale_d) {{\n"
            f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{a0 + 5}, 0;\\n"\n'
            f'    "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{dl}}}, {{%{a0},%{a0 + 1},%{a0 + 2},%{a0 + 3}}}, '
            f'%{a0 + 4}, p, 1, 1, 0;\\n}}\\n"\n'
            f"    : {outs}\n"
            f'    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));\n}}\n')


_MOE_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#ifndef G64N
#define G64N 64
#define HMMAN 16
#endif
#define NMAX 128
#ifndef HMMA4N
#define HMMA4N 32
#endif
#ifndef STAGES
#define STAGES 4
#endif
#define XS_BYTES (NMAX * 128)
#define WS_BYTES 8192
#define SS_BYTES 1024
#define STAGE_BYTES (XS_BYTES + WS_BYTES + SS_BYTES)
#define EPI_WG_BYTES 36864
#define EPI_BYTES (2 * EPI_WG_BYTES)
#define META_INTS 256
#define NBAR 8
#define SLOT_BYTES (STAGE_BYTES / 2)
#define PWS_OFF (STAGES * STAGE_BYTES + EPI_BYTES + 2 * NBAR * 8 + META_INTS * 4)
#define GSS_OFF (PWS_OFF + 4096 * 4)
#define PWB_OFF (GSS_OFF + 64 * 4)
#define PUB_OFF (PWB_OFF + 16)  // publisher: mail[2] (4 warp arrivals), sfree[2] (1), mailbox int[16]
#define SMEM_BYTES (PUB_OFF + 32 + 64 + 1024)
#ifndef PUBK
#define PUBK 1
#endif

__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_u32(b)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}\n"
               :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ bool mbar_try(uint64_t* b, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(smem_u32(b)), "r"(parity) : "memory");
  return ok != 0;
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void bulk_s2g(void* dst, const void* src, uint32_t bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;\n" :: "l"(dst), "r"(smem_u32(src)), "r"(bytes)
               : "memory");
}
__device__ __forceinline__ void bulk_commit() { asm volatile("cp.async.bulk.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void bulk_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
__device__ __forceinline__ void bulk_wait0() { asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory"); }
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void fence_mbar_init() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
__device__ __forceinline__ void named_bar_sync(int id, int count) {
  asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(count) : "memory");
}
template <int R> __device__ __forceinline__ void setmaxnreg_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(R)); }
template <int R> __device__ __forceinline__ void setmaxnreg_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(R)); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }

// K-major 128B-swizzle smem descriptor (8-row groups 1024 B apart)
__device__ __forceinline__ uint64_t make_desc(uint32_t addr) {
  uint64_t d = 0;
  d |= (uint64_t)((addr & 0x3FFFFu) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}

__device__ __forceinline__ float tanh_fast(float x) { float y; asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel)); return d;
}
// E2M1 -> BF16 by byte permutes (magnitudes {0,.5,1,1.5,2,3,4,6}); 4 codes in the low 16 bits -> (c0,c1), (c2,c3)
#define LO_TAB0 0xC0800000u
#define LO_TAB1 0xC0804000u
#define HI_TAB0 0x3F3F3F00u
#define HI_TAB1 0x40404040u
__device__ __forceinline__ void dq4(uint32_t w4, uint32_t& out0, uint32_t& out1) {
  uint32_t sel = w4 & 0x7777u;
  uint32_t L = prmt(LO_TAB0, LO_TAB1, sel);
  uint32_t H = prmt(HI_TAB0, HI_TAB1, sel);
  uint32_t Hs = prmt(H, H | 0x80808080u, 0x3210u | ((w4 & 0x8888u) >> 1));
  out0 = prmt(L, Hs, 0x5140u);
  out1 = prmt(L, Hs, 0x7362u);
}
__device__ __forceinline__ uint32_t bmul2(uint32_t a, __nv_bfloat162 s) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), s);
  return *reinterpret_cast<uint32_t*>(&r);
}
// one k16 step of one m64 block: codes word (8 nibbles), scale word holding (s_rowg, s_rowg8) e4m3 bytes at byte pair `pair`
// one k16 step of one m64 block. W holds 8 E2M1 codes in the repacked bit layout: fragment j's two codes sit where a single
// shift + mask places them as raw bf16 bits (magnitude at 6-8 / 22-24, sign at 15 / 31): value = code * 2^-126, exact
// (zero and the subnormal 0.5 included). Multiplying by S' = scale * 2^119 (exact) gives code * scale * 2^-7; the 2^7 is
// folded into the epilogue's global scale. scw holds this step's (row g, row g+8) E4M3 scale bytes at bytes (psel).
// as dequant_step, with the scale pair given as bf16x2 (scale x 2^119 for rows g / g+8), pre-expanded at prepare time
__device__ __forceinline__ void dequant_step2(uint32_t W, uint32_t sp, uint32_t* a) {
  __nv_bfloat162 s2 = *reinterpret_cast<__nv_bfloat162*>(&sp);
  __nv_bfloat162 sg = __low2bfloat162(s2), su = __high2bfloat162(s2);
  const uint32_t M = 0x81C081C0u;
  const uint32_t r0 = W & M;
  const uint32_t r1 = (W << 4) & M;
  const uint32_t r2 = __funnelshift_r(W, W, 6) & M;
  const uint32_t r3 = (__funnelshift_r(W, W, 2) & 0x81808180u) | ((W << 6) & 0x00400040u);
  a[0] = bmul2(r0, sg);
  a[1] = bmul2(r1, su);
  a[2] = bmul2(r2, sg);
  a[3] = bmul2(r3, su);
}
__device__ __forceinline__ void dequant_step(uint32_t W, uint32_t scw, uint32_t psel, uint32_t* a) {
  const uint32_t sx = prmt(scw, 0u, psel);              // [b_g, 0, b_g8, 0]
  uint32_t sp = sx * 16u + 0x77807780u;                 // bf16x2 (s_g * 2^119, s_g8 * 2^119), exact for normal e4m3
  __nv_bfloat162 s2 = *reinterpret_cast<__nv_bfloat162*>(&sp);
  __nv_bfloat162 sg = __low2bfloat162(s2), su = __high2bfloat162(s2);
  const uint32_t M = 0x81C081C0u;
  const uint32_t r0 = W & M;
  const uint32_t r1 = (W << 4) & M;
  const uint32_t r2 = __funnelshift_r(W, W, 6) & M;
  const uint32_t r3 = (__funnelshift_r(W, W, 2) & 0x81808180u) | ((W << 6) & 0x00400040u);
  a[0] = bmul2(r0, sg);
  a[1] = bmul2(r1, su);
  a[2] = bmul2(r2, sg);
  a[3] = bmul2(r3, su);
}

@@WGMMA@@

__device__ __forceinline__ void ldsm_x4(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void hmma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void sts_bf16(uint32_t addr, __nv_bfloat16 v) {
  asm volatile("st.shared.u16 [%0], %1;" :: "r"(addr), "h"(*reinterpret_cast<unsigned short*>(&v)));
}
__device__ __forceinline__ void sts_f32(uint32_t addr, float v) { asm volatile("st.shared.f32 [%0], %1;" :: "r"(addr), "f"(v)); }
__device__ __forceinline__ float lds_f32(uint32_t addr) { float v; asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(addr)); return v; }
template <int N> __device__ __forceinline__ void wgmma_t(float* d, const uint32_t* a, uint64_t desc, int sd);
template <> __device__ __forceinline__ void wgmma_t<32>(float* d, const uint32_t* a, uint64_t desc, int sd) { wgmma_n32(d, a, desc, sd); }
template <> __device__ __forceinline__ void wgmma_t<64>(float* d, const uint32_t* a, uint64_t desc, int sd) { wgmma_n64(d, a, desc, sd); }
template <> __device__ __forceinline__ void wgmma_t<96>(float* d, const uint32_t* a, uint64_t desc, int sd) { wgmma_n96(d, a, desc, sd); }
template <> __device__ __forceinline__ void wgmma_t<128>(float* d, const uint32_t* a, uint64_t desc, int sd) { wgmma_n128(d, a, desc, sd); }

struct MoeArgs {
  const uint8_t* wq;   // repacked codes [E][RB][64][8192]
  const uint8_t* ws;   // repacked scales [E][RB][64][1024]
  const float* gs;     // [E]
  const uint8_t* xin;  // input planes [64][S_pad][128]
  uint8_t* out;        // kernel 1: inter planes; kernel 2: y' [S_pad][4096] bf16
  float* ss;           // kernel 2: [S_pad][32]
  const float* pw;     // kernel 2: (1 + post_expert_norm) [4096]
  const int* meta;
  long long plane;     // S_pad * 128
};

// meta: [0..32] items1 prefix, [40..72] items2 prefix, [80..111] seg, [112..143] cnt, [144..175] tiles, [176] total slots
__device__ __forceinline__ void decode_item(const int* sm, int item, int off, int& e, int& rb, int& slot0, int& nvalid) {
  int lo = 0;
#pragma unroll
  for (int k = 16; k > 0; k >>= 1)
    if (sm[off + lo + k] <= item) lo += k;
  e = sm[224 + lo];
  int local = item - sm[off + lo];
  // experts with few token tiles: row-block-major (the CTAs of one weight block run together, one DRAM read of it);
  // many tiles (> 16 MB of token planes): tile-major, so a wave shares a few L2-resident token tiles and the expert's
  // weights instead of streaming every tile once per row block
  const int tiles = sm[144 + e];
  int tt;
  if (tiles <= 16) {
    rb = local / tiles;
    tt = local - rb * tiles;
  } else {
    const int sh = off ? 4 : 5;
    tt = local >> sh;
    rb = local & ((1 << sh) - 1);
  }
  slot0 = sm[80 + e] + tt * NMAX;
  nvalid = min(NMAX, sm[112 + e] - tt * NMAX);
}

template <int N, int GEMM, int HM4 = 0, int PUB = 0>
__device__ __forceinline__ void consume(const MoeArgs& args, uint8_t* smem, uint64_t* full, uint64_t* empty, int& stage,
                                        uint32_t& phase, int cw, int ctid, int e, int rb, int slot0, int nvalid,
                                        int* done, int& pend, int gtile, uint64_t* pubb = nullptr, int* mbox = nullptr,
                                        uint32_t* epar = nullptr) {
  const int q = ctid >> 5, lane = ctid & 31, g = lane >> 2, c = lane & 3;
  float acc0[N / 2], acc1[N / 2];
#pragma unroll
  for (int i = 0; i < N / 2; ++i) { acc0[i] = 0.f; acc1[i] = 0.f; }
  // STAGES divides the 64 k-blocks, so every item starts at stage 0 with phase 0 (16 ring cycles per item): the stage of
  // k-block kb is kb % STAGES, a compile-time constant in the unrolled body -> smem offsets and wgmma descriptors are
  // constants off one uniform base, no ring bookkeeping.
  uint32_t A[2][2][4];
  const uint32_t sbase = smem_u32(smem);
  const uint32_t coff0 = sbase + XS_BYTES + ((cw * 2 + 0) * 128 + ctid) * 16;
  const uint32_t coff1 = sbase + XS_BYTES + ((cw * 2 + 1) * 128 + ctid) * 16;
  const uint32_t soff0 = sbase + XS_BYTES + WS_BYTES + (((cw * 2 + 0) * 4 + q) * 8 + g) * 8;
  const uint32_t soff1 = sbase + XS_BYTES + WS_BYTES + (((cw * 2 + 1) * 4 + q) * 8 + g) * 8;
  const uint64_t dbase = make_desc(sbase);
  if constexpr (N <= HMMAN) {
    // mma.sync path: lane l supplies row (l & 7) + 8 (l >> 4) of a 16-token pair tile, k half (l >> 3) & 1
    const uint32_t lrow = (lane & 7) + ((lane >> 4) << 3), lk = (lane >> 3) & 1;
    constexpr int NB = N <= 8 ? N / 2 : 1;  // N <= 8: second accumulator set for the odd k16 steps
    float acc0b[NB], acc1b[NB];
#pragma unroll
    for (int i = 0; i < NB; ++i) { acc0b[i] = 0.f; acc1b[i] = 0.f; }
    const uint32_t xoff = 2048u - XS_BYTES;  // slot: 16 token rows (2 KB), then codes + scales
    for (int kq = 0; kq < 64 / NBAR; ++kq) {  // rounds of the 8 half-stage slots
      const uint32_t ph = kq & 1;
#pragma unroll 1
      for (int hh = 0; hh < 2; ++hh) {
#pragma unroll
      for (int s4 = 0; s4 < 4; ++s4) {
        const int st = 4 * hh + s4;
        const uint32_t so = (uint32_t)st * SLOT_BYTES;
        mbar_wait(&full[st], ph);
        uint32_t w0[4], w1[4], sc0[2], sc1[2];
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w0[0]), "=r"(w0[1]), "=r"(w0[2]), "=r"(w0[3]) : "r"(coff0 + xoff + so));
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w1[0]), "=r"(w1[1]), "=r"(w1[2]), "=r"(w1[3]) : "r"(coff1 + xoff + so));
        asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(sc0[0]), "=r"(sc0[1]) : "r"(soff0 + xoff + so));
        asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(sc1[0]), "=r"(sc1[1]) : "r"(soff1 + xoff + so));
        const uint32_t tb = sbase + so;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          uint32_t a0[4], a1[4];
          const uint32_t psel = (s & 1) ? 0x4342u : 0x4140u;
          dequant_step(w0[s], sc0[s >> 1], (s & 1) ? 0x4342u : 0x4140u, a0);
          dequant_step(w1[s], sc1[s >> 1], (s & 1) ? 0x4342u : 0x4140u, a1);
#pragma unroll
          for (int pp = 0; pp < (N + 15) / 16; ++pp) {
            const uint32_t n = 16 * pp + lrow;
            uint32_t b[4];
            ldsm_x4(b, tb + n * 128 + (((2 * s + lk) ^ (n & 7)) << 4));
            if constexpr (N <= 8) {
              if (s & 1) { hmma16816(acc0b, a0, b[0], b[1]); hmma16816(acc1b, a1, b[0], b[1]); }
              else { hmma16816(acc0, a0, b[0], b[1]); hmma16816(acc1, a1, b[0], b[1]); }
            } else {
              hmma16816(acc0 + 8 * pp, a0, b[0], b[1]);
              hmma16816(acc1 + 8 * pp, a1, b[0], b[1]);
            }
            if (16 * pp + 8 < N) {
              hmma16816(acc0 + 8 * pp + 4, a0, b[2], b[3]);
              hmma16816(acc1 + 8 * pp + 4, a1, b[2], b[3]);
            }
          }
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(&empty[st]);
      }
      }
    }
    if constexpr (N <= 8) {
#pragma unroll
      for (int i = 0; i < NB; ++i) { acc0[i] += acc0b[i]; acc1[i] += acc1b[i]; }
    }
  } else if constexpr (N <= HM4) {
    // mma.sync on the 4-stage ring: tokens at the stage base (32 rows loaded), codes / scales as the RS path
    const uint32_t lrow = (lane & 7) + ((lane >> 4) << 3), lk = (lane >> 3) & 1;
    for (int kq = 0; kq < 64 / STAGES; ++kq) {
      const uint32_t ph = kq & 1;
#pragma unroll
      for (int st = 0; st < STAGES; ++st) {
        mbar_wait(&full[2 * st], ph);
        uint32_t w0[4], w1[4], sc0[2], sc1[2];
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w0[0]), "=r"(w0[1]), "=r"(w0[2]), "=r"(w0[3]) : "r"(coff0 + st * STAGE_BYTES));
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w1[0]), "=r"(w1[1]), "=r"(w1[2]), "=r"(w1[3]) : "r"(coff1 + st * STAGE_BYTES));
        asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(sc0[0]), "=r"(sc0[1]) : "r"(soff0 + st * STAGE_BYTES));
        asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(sc1[0]), "=r"(sc1[1]) : "r"(soff1 + st * STAGE_BYTES));
        const uint32_t tb = sbase + st * STAGE_BYTES;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          uint32_t a0[4], a1[4];
          dequant_step(w0[s], sc0[s >> 1], (s & 1) ? 0x4342u : 0x4140u, a0);
          dequant_step(w1[s], sc1[s >> 1], (s & 1) ? 0x4342u : 0x4140u, a1);
#pragma unroll
          for (int pp = 0; pp < (N + 15) / 16; ++pp) {
            const uint32_t n = 16 * pp + lrow;
            uint32_t b[4];
            ldsm_x4(b, tb + n * 128 + (((2 * s + lk) ^ (n & 7)) << 4));
            hmma16816(acc0 + 8 * pp, a0, b[0], b[1]);
            hmma16816(acc1 + 8 * pp, a1, b[0], b[1]);
            if (16 * pp + 8 < N) {
              hmma16816(acc0 + 8 * pp + 4, a0, b[2], b[3]);
              hmma16816(acc1 + 8 * pp + 4, a1, b[2], b[3]);
            }
          }
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(&empty[2 * st]);
      }
    }
  } else if constexpr (N <= G64N) {
    for (int kq = 0; kq < 64 / STAGES; ++kq) {
      const uint32_t ph = kq & 1;
#pragma unroll
      for (int st = 0; st < STAGES; ++st) {
        mbar_wait(&full[2 * st], ph);
        uint32_t w0[4], w1[4], sc0[2], sc1[2];
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w0[0]), "=r"(w0[1]), "=r"(w0[2]), "=r"(w0[3]) : "r"(coff0 + st * STAGE_BYTES));
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w1[0]), "=r"(w1[1]), "=r"(w1[2]), "=r"(w1[3]) : "r"(coff1 + st * STAGE_BYTES));
        asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(sc0[0]), "=r"(sc0[1]) : "r"(soff0 + st * STAGE_BYTES));
        asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(sc1[0]), "=r"(sc1[1]) : "r"(soff1 + st * STAGE_BYTES));
        uint32_t A4[4][2][4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const uint32_t psel = (s & 1) ? 0x4342u : 0x4140u;
          dequant_step(w0[s], sc0[s >> 1], (s & 1) ? 0x4342u : 0x4140u, A4[s][0]);
          dequant_step(w1[s], sc1[s >> 1], (s & 1) ? 0x4342u : 0x4140u, A4[s][1]);
        }
        uint64_t dsc[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) dsc[s] = dbase + (uint64_t)((st * STAGE_BYTES + s * 32) >> 4);
        wg_fence();
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          wgmma_t<N>(acc0, A4[s][0], dsc[s], 1);
          wgmma_t<N>(acc1, A4[s][1], dsc[s], 1);
        }
        wg_commit();
        wg_wait<0>();
#pragma unroll
        for (int s = 0; s < 4; ++s)
          asm volatile("" :: "r"(A4[s][0][0]), "r"(A4[s][0][1]), "r"(A4[s][0][2]), "r"(A4[s][0][3]),
                       "r"(A4[s][1][0]), "r"(A4[s][1][1]), "r"(A4[s][1][2]), "r"(A4[s][1][3]) : "memory");
        if (lane == 0) mbar_arrive(&empty[2 * st]);
      }
    }
  } else {
    for (int kq = 0; kq < 64 / STAGES; ++kq) {
      const uint32_t ph = kq & 1;
  #pragma unroll
      for (int st = 0; st < STAGES; ++st) {
        mbar_wait(&full[2 * st], ph);
        uint32_t w0[4], w1[4], sc0[2], sc1[2];
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w0[0]), "=r"(w0[1]), "=r"(w0[2]), "=r"(w0[3]) : "r"(coff0 + st * STAGE_BYTES));
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w1[0]), "=r"(w1[1]), "=r"(w1[2]), "=r"(w1[3]) : "r"(coff1 + st * STAGE_BYTES));
        asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(sc0[0]), "=r"(sc0[1]) : "r"(soff0 + st * STAGE_BYTES));
        asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(sc1[0]), "=r"(sc1[1]) : "r"(soff1 + st * STAGE_BYTES));
  #pragma unroll
        for (int s = 0; s < 4; ++s) {
          const uint32_t psel = (s & 1) ? 0x4342u : 0x4140u;
          dequant_step(w0[s], sc0[s >> 1], (s & 1) ? 0x4342u : 0x4140u, A[s & 1][0]);
          dequant_step(w1[s], sc1[s >> 1], (s & 1) ? 0x4342u : 0x4140u, A[s & 1][1]);
          wg_fence();
          const uint64_t desc = dbase + (uint64_t)((st * STAGE_BYTES + s * 32) >> 4);
          wgmma_t<N>(acc0, A[s & 1][0], desc, 1);
          wgmma_t<N>(acc1, A[s & 1][1], desc, 1);
          wg_commit();
          wg_wait<1>();
          if (s == 0 && (kq | st) != 0) {
            if (lane == 0) mbar_arrive(&empty[2 * ((st + STAGES - 1) % STAGES)]);
          }
        }
      }
    }
    wg_wait<0>();
    if (lane == 0) mbar_arrive(&empty[2 * (STAGES - 1)]);
  }

  mbar_wait(reinterpret_cast<uint64_t*>(smem + PWB_OFF), 0);  // staged gains / scales (done long ago)
  const float gsv = lds_f32(smem_u32(smem + GSS_OFF) + ((GEMM - 1) * 32 + e) * 4) * 128.f;  // weights were dequantized x 2^-7
  uint8_t* epi = smem + STAGES * STAGE_BYTES + cw * EPI_WG_BYTES;
  const uint32_t epi_s = smem_u32(epi);
  if constexpr (PUB) {
    mbar_wait(&pubb[2 + cw], ((*epar) & 1u) ^ 1u);  // the publisher has finished reading this warpgroup's staging area
  } else {
    if (ctid == 0) {
      bulk_wait_read0();  // the staging area is free (a previous GEMM1 store is signalled after this item's store)
    }
    named_bar_sync(1 + cw, 128);
  }
  if (GEMM == 1) {
    // rows g = gate f, g+8 = up f; f (within this WG's 64 features) = 32 j + 8 q + g
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float* acc = j ? acc1 : acc0;
      const int f = 32 * j + 8 * q + g;
#pragma unroll
      for (int i = 0; i < N / 8; ++i) {
#pragma unroll
        for (int b = 0; b < 2; ++b) {
          const float gt = acc[4 * i + b] * gsv, up = acc[4 * i + 2 + b] * gsv;
          const float hg = 0.5f * gt;  // silu(x) = x * sigmoid(x) = hx + hx * tanh(hx), hx = x / 2: one MUFU op
          const float v = fmaf(hg, tanh_fast(hg), hg) * up;
          const int n = 8 * i + 2 * c + b;
          sts_bf16(epi_s + n * 128 + ((((f >> 3) ^ (n & 7))) << 4) + (f & 7) * 2, __float2bfloat16(v));
        }
      }
    }
    if constexpr (PUB) {
      if (ctid == 0) { mbox[cw * 8 + 1] = rb; mbox[cw * 8 + 2] = slot0; mbox[cw * 8 + 3] = nvalid; mbox[cw * 8 + 4] = gtile; mbox[cw * 8] = 1; }
      fence_proxy_async();
      __syncwarp();
      if (lane == 0) mbar_arrive(&pubb[cw]);
      *epar += 1u;
      return;
    }
    fence_proxy_async();
    named_bar_sync(1 + cw, 128);
    if (ctid == 0) {
      bulk_s2g(args.out + (long long)(2 * rb + cw) * args.plane + (long long)slot0 * 128, epi, nvalid * 128);
      bulk_commit();
      if (pend >= 0) {  // the previous store (one group older) has completed: count it for its token tile
        asm volatile("cp.async.bulk.wait_group 1;" ::: "memory");
        __threadfence();
        atomicAdd(done + pend, 1);
      }
      pend = gtile;
    }
  } else {
    // GEMM2: both warpgroups stage the y tile [n][256 features] (512-B rows, 16-B chunks swizzled by n & 7) in the shared
    // epilogue area; one bulk store writes the nvalid rows to the y' plane of row block rb ([16 rb][S_pad][256] bf16)
    uint8_t* tile = smem + STAGES * STAGE_BYTES;
    const uint32_t tile_s = smem_u32(tile);
    const uint32_t ssm_s = smem_u32(smem + STAGES * STAGE_BYTES + NMAX * 512) + cw * 4 * NMAX * 4;  // float [4 q][NMAX]
    if constexpr (!PUB) named_bar_sync(5, 256);  // both warpgroups' previous bulk stores have finished reading the area
    float part[N / 4];
#pragma unroll
    for (int i = 0; i < N / 4; ++i) part[i] = 0.f;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float* acc = j ? acc1 : acc0;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int fc = 128 * cw + 64 * j + 16 * q + g + 8 * h;  // feature within the CTA's 256
        const float sc = gsv * lds_f32(smem_u32(smem + PWS_OFF) + (256 * rb + fc) * 4);
#pragma unroll
        for (int i = 0; i < N / 8; ++i) {
          const float y0 = acc[4 * i + 2 * h] * sc, y1 = acc[4 * i + 2 * h + 1] * sc;
          part[2 * i] = fmaf(y0, y0, part[2 * i]);
          part[2 * i + 1] = fmaf(y1, y1, part[2 * i + 1]);
          const __nv_bfloat162 yy = __floats2bfloat162_rn(y0, y1);
          const int n0 = 8 * i + 2 * c;
          sts_bf16(tile_s + n0 * 512 + (((fc >> 3) ^ (n0 & 7)) << 4) + (fc & 7) * 2, yy.x);
          sts_bf16(tile_s + (n0 + 1) * 512 + (((fc >> 3) ^ ((n0 + 1) & 7)) << 4) + (fc & 7) * 2, yy.y);
        }
      }
    }
#pragma unroll
    for (int i = 0; i < N / 4; ++i) {
      float v = part[i];
      v += __shfl_xor_sync(0xffffffffu, v, 4);
      v += __shfl_xor_sync(0xffffffffu, v, 8);
      v += __shfl_xor_sync(0xffffffffu, v, 16);
      part[i] = v;
    }
    if (g == 0) {
#pragma unroll
      for (int i = 0; i < N / 8; ++i) {
        sts_f32(ssm_s + (q * NMAX + 8 * i + 2 * c) * 4, part[2 * i]);
        sts_f32(ssm_s + (q * NMAX + 8 * i + 2 * c + 1) * 4, part[2 * i + 1]);
      }
    }
    if constexpr (PUB) {
      if (ctid == 0) { mbox[cw * 8 + 1] = rb; mbox[cw * 8 + 2] = slot0; mbox[cw * 8 + 3] = nvalid; mbox[cw * 8 + 4] = gtile; mbox[cw * 8] = 1; }
      fence_proxy_async();
      __syncwarp();
      if (lane == 0) mbar_arrive(&pubb[cw]);
      *epar += 1u;
      return;
    }
    fence_proxy_async();
    named_bar_sync(1 + cw, 128);
    if (ctid < nvalid) {
      const float tot = lds_f32(ssm_s + ctid * 4) + lds_f32(ssm_s + (NMAX + ctid) * 4) + lds_f32(ssm_s + (2 * NMAX + ctid) * 4) +
                        lds_f32(ssm_s + (3 * NMAX + ctid) * 4);
      args.ss[(long long)(slot0 + ctid) * 32 + rb * 2 + cw] = tot;
    }
    named_bar_sync(5, 256);
    if (cw == 0 && ctid == 0) {
      bulk_s2g(args.out + ((long long)rb * (args.plane * 4) + (long long)slot0 * 512), tile, nvalid * 512);
      bulk_commit();
    }
  }
}

__device__ __forceinline__ int ld_acq_t(const int* p) {
  int v; asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void flush_pend_t(int* done, int& pend) {
  if (pend >= 0) { bulk_wait0(); __threadfence(); atomicAdd(done + pend, 1); pend = -1; }
}
template <int GEMM>
__global__ void __launch_bounds__(384, 1) moe_gemm_kernel(const MoeArgs args, int* ictr, int* done) {
  pdl_trigger();
  if (GEMM == 1 || done == nullptr) pdl_wait();  // GEMM1: the token planes; GEMM2 (T <= 4096) waits per token tile instead
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~(uintptr_t)1023);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + STAGES * STAGE_BYTES + EPI_BYTES);
  uint64_t* empty = full + NBAR;
  int* sm = reinterpret_cast<int*>(empty + NBAR);
  const int tid = threadIdx.x, wg = tid >> 7;
  for (int i = tid; i < META_INTS; i += 384) sm[i] = args.meta[i];
  if (tid == 0) {
    for (int s = 0; s < NBAR; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], 8); }
    mbar_init(reinterpret_cast<uint64_t*>(smem + PWB_OFF), 1);
    if (PUBK) {
      uint64_t* pb = reinterpret_cast<uint64_t*>(smem + PUB_OFF);
      mbar_init(&pb[0], 4); mbar_init(&pb[1], 4); mbar_init(&pb[2], 1); mbar_init(&pb[3], 1);
    }
    fence_mbar_init();
  }
  __syncthreads();
  if (tid == 0) {  // gains (GEMM2) and global scales -> smem, asynchronously
    uint64_t* pwb = reinterpret_cast<uint64_t*>(smem + PWB_OFF);
    mbar_expect_tx(pwb, (GEMM == 2 ? 16384 : 0) + 128);
    if (GEMM == 2) bulk_g2s(smem + PWS_OFF, args.pw, 16384, pwb);
    bulk_g2s(smem + GSS_OFF + (GEMM - 1) * 128, args.gs, 128, pwb);
  }
  const int off = GEMM == 1 ? 0 : 40;
  const int total = sm[off + 32];
  const int RBC = GEMM == 1 ? 32 : 16;
  if (wg == 0) {
    setmaxnreg_dec<40>();
    if (PUBK && (tid >> 5) == 1) {  // publisher warp: bulk stores, GEMM2 sum-of-squares totals, staging release, done signals
      const int lane = tid & 31;
      uint64_t* pb = reinterpret_cast<uint64_t*>(smem + PUB_OFF);
      const volatile int* mb = reinterpret_cast<const volatile int*>(smem + PUB_OFF + 32);
      uint32_t ep = 0;
      for (;;) {
        mbar_wait(&pb[0], ep & 1u);
        mbar_wait(&pb[1], ep & 1u);
        if (mb[0] == 0) break;
        const int rb = mb[1], slot0 = mb[2], nvalid = mb[3], gtile = mb[4];
        if (GEMM == 1) {
          if (lane == 0) {
            uint8_t* e0 = smem + STAGES * STAGE_BYTES;
            bulk_s2g(args.out + (long long)(2 * rb) * args.plane + (long long)slot0 * 128, e0, nvalid * 128);
            bulk_s2g(args.out + (long long)(2 * rb + 1) * args.plane + (long long)slot0 * 128, e0 + EPI_WG_BYTES, nvalid * 128);
            bulk_commit();
            bulk_wait_read0();
            mbar_arrive(&pb[2]); mbar_arrive(&pb[3]);
            if (done != nullptr) { bulk_wait0(); __threadfence(); atomicAdd(done + gtile, 2); }
          }
        } else {
          const uint32_t ss0 = smem_u32(smem + STAGES * STAGE_BYTES + NMAX * 512);
          for (int t = lane; t < nvalid; t += 32) {
#pragma unroll
            for (int w = 0; w < 2; ++w) {
              const uint32_t b = ss0 + w * 4 * NMAX * 4;
              const float tot = lds_f32(b + t * 4) + lds_f32(b + (NMAX + t) * 4) + lds_f32(b + (2 * NMAX + t) * 4) + lds_f32(b + (3 * NMAX + t) * 4);
              args.ss[(long long)(slot0 + t) * 32 + rb * 2 + w] = tot;
            }
          }
          __syncwarp();
          if (lane == 0) {
            bulk_s2g(args.out + ((long long)rb * (args.plane * 4) + (long long)slot0 * 512), smem + STAGES * STAGE_BYTES, nvalid * 512);
            bulk_commit();
            bulk_wait_read0();
            mbar_arrive(&pb[2]); mbar_arrive(&pb[3]);
          }
        }
        __syncwarp();
        ++ep;
      }
      if (lane == 0) bulk_wait0();
    }
    if (tid == 0) {
      int stage = 0; uint32_t phase = 0;
      int nxt = blockIdx.x;  // first item static; the counter hands out items from gridDim.x on
      for (;;) {
        const int item = nxt;
        if (item >= total) {
          mbar_wait(&empty[0], phase ^ 1);
          *reinterpret_cast<volatile int*>(sm + 190) = -1;
          mbar_arrive(&full[0]);
          break;
        }
        int e, rb, slot0, nvalid;
        decode_item(sm, item, off, e, rb, slot0, nvalid);
        if (GEMM == 2 && done != nullptr) {  // its inter planes: all 64 GEMM1 stores of this token tile
          const int gt = sm[192 + e] + (slot0 - sm[80 + e]) / NMAX;
          while (ld_acq_t(done + gt) < 64) __nanosleep(128);
          asm volatile("fence.proxy.async.global;" ::: "memory");
        }
        const int nrows = (nvalid + 31) & ~31;
        const uint8_t* wsrc = args.wq + (long long)(e * RBC + rb) * 64 * (WS_BYTES + SS_BYTES);
        const uint8_t* ssrc = args.ws + (long long)(e * RBC + rb) * 64 * SS_BYTES;
        const uint8_t* xsrc = args.xin + (long long)slot0 * 128;
        const bool s8 = nvalid <= HMMAN;  // small item: 8 half-stage slots, 8 k-blocks in flight
        const int bmask = s8 ? 7 : 3, bsh = s8 ? 3 : 2, bmul = s8 ? 1 : 2;  // big stage s = barrier / slot 2s
        const uint32_t xr = s8 ? 2048u : (uint32_t)nrows * 128u, wo = s8 ? 2048u : (uint32_t)XS_BYTES;
        for (int kb = 0; kb < 64; ++kb) {
          const int bi = (kb & bmask) * bmul;
          mbar_wait(&empty[bi], ((kb >> bsh) & 1) ^ 1);
          if (bmul == 2 && kb < STAGES) mbar_wait(&empty[bi + 1], 1);  // after a small item: its odd slot = this stage's 2nd half
          if (kb == 0) *reinterpret_cast<volatile int*>(sm + 190) = item;
          if (kb == 48) nxt = (int)gridDim.x + atomicAdd(ictr, 1);
          mbar_expect_tx(&full[bi], WS_BYTES + SS_BYTES + xr);
          uint8_t* st = smem + bi * SLOT_BYTES;
          bulk_g2s(st, xsrc + (long long)kb * args.plane, xr, &full[bi]);
          bulk_g2s(st + wo, wsrc + kb * (WS_BYTES + SS_BYTES), WS_BYTES + SS_BYTES, &full[bi]);
        }
      }
    }
  } else {
    setmaxnreg_inc<232>();
    const int cw = wg - 1, ctid = tid & 127;
    int stage = 0; uint32_t phase = 0;
    int pend0 = -1;
    uint32_t epar = 0;
    uint64_t* pubb = reinterpret_cast<uint64_t*>(smem + PUB_OFF);
    int* mbox = reinterpret_cast<int*>(smem + PUB_OFF + 32);
    for (;;) {
      if (!PUBK && GEMM == 1 && done != nullptr && ctid == 0 && pend0 >= 0 && !mbar_try(&full[0], 0)) flush_pend_t(done, pend0);
      mbar_wait(&full[0], 0);
      const int item = *reinterpret_cast<volatile int*>(sm + 190);
      if (item < 0) break;
      int e, rb, slot0, nvalid;
      decode_item(sm, item, off, e, rb, slot0, nvalid);
      const int gt1 = sm[192 + e] + (slot0 - sm[80 + e]) / NMAX;
      const int nv = (nvalid + 31) >> 5;
      if (nvalid <= 8) consume<8, GEMM, 0, PUBK>(args, smem, full, empty, stage, phase, cw, ctid, e, rb, slot0, nvalid, PUBK ? nullptr : (GEMM == 1 ? done : nullptr), pend0, PUBK ? gt1 : ((GEMM == 1 && done != nullptr) ? gt1 : -1), pubb, mbox, &epar);
        else if (nvalid <= 16) consume<16, GEMM, 0, PUBK>(args, smem, full, empty, stage, phase, cw, ctid, e, rb, slot0, nvalid, PUBK ? nullptr : (GEMM == 1 ? done : nullptr), pend0, PUBK ? gt1 : ((GEMM == 1 && done != nullptr) ? gt1 : -1), pubb, mbox, &epar);
        else if (nv == 1) consume<32, GEMM, 0, PUBK>(args, smem, full, empty, stage, phase, cw, ctid, e, rb, slot0, nvalid, PUBK ? nullptr : (GEMM == 1 ? done : nullptr), pend0, PUBK ? gt1 : ((GEMM == 1 && done != nullptr) ? gt1 : -1), pubb, mbox, &epar);
      else if (nv == 2) consume<64, GEMM, 0, PUBK>(args, smem, full, empty, stage, phase, cw, ctid, e, rb, slot0, nvalid, PUBK ? nullptr : (GEMM == 1 ? done : nullptr), pend0, PUBK ? gt1 : ((GEMM == 1 && done != nullptr) ? gt1 : -1), pubb, mbox, &epar);
      else if (nv == 3) consume<96, GEMM, 0, PUBK>(args, smem, full, empty, stage, phase, cw, ctid, e, rb, slot0, nvalid, PUBK ? nullptr : (GEMM == 1 ? done : nullptr), pend0, PUBK ? gt1 : ((GEMM == 1 && done != nullptr) ? gt1 : -1), pubb, mbox, &epar);
      else consume<128, GEMM, 0, PUBK>(args, smem, full, empty, stage, phase, cw, ctid, e, rb, slot0, nvalid, PUBK ? nullptr : (GEMM == 1 ? done : nullptr), pend0, PUBK ? gt1 : ((GEMM == 1 && done != nullptr) ? gt1 : -1), pubb, mbox, &epar);
    }
    if (PUBK) {  // stop the publisher (after it has taken this warpgroup's last mailbox entry)
      mbar_wait(&pubb[2 + cw], (epar & 1u) ^ 1u);
      if (ctid == 0) mbox[cw * 8] = 0;
      __syncwarp();
      if ((ctid & 31) == 0) mbar_arrive(&pubb[cw]);
    }
    if (ctid == 0) { if (GEMM == 1 && done != nullptr && !PUBK) flush_pend_t(done, pend0); bulk_wait0(); }
  }
}

// ---------------------------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(1024) route_meta_kernel(const int* __restrict__ ids, const int* __restrict__ lsp, int T,
                                                          int* __restrict__ slot_of, int* __restrict__ meta) {
  __shared__ int cnt[32];
  __shared__ int seg[32];
  const int tid = threadIdx.x, lane = tid & 31;
  if (tid < 32) cnt[tid] = 0;
  __syncthreads();
  const int ls = lsp[0];
  for (int base = 0; base < T; base += 1024) {
    const int t = base + tid;
    const bool tv = t < T;
    for (int k = 0; k < 8; ++k) {
      int e = 32;
      if (tv) { e = (ids[t * 8 + k] - ls) & 255; if (e > 32) e = 32; }
      const unsigned m = __match_any_sync(0xffffffffu, e);
      const int leader = __ffs(m) - 1;
      int r0 = 0;
      if (lane == leader && e < 32) r0 = atomicAdd(&cnt[e], __popc(m));
      r0 = __shfl_sync(0xffffffffu, r0, leader);
      if (tv) slot_of[t * 8 + k] = (e < 32) ? r0 + __popc(m & ((1u << lane) - 1u)) : -1;
    }
  }
  __syncthreads();
  if (tid == 0) {
    int s = 0, i1 = 0, i2 = 0;
    for (int e = 0; e < 32; ++e) {
      const int c = cnt[e], tiles = (c + NMAX - 1) / NMAX;
      seg[e] = s;
      meta[80 + e] = s; meta[112 + e] = c; meta[144 + e] = tiles;
      meta[e] = i1; meta[40 + e] = i2;
      s += (c + 7) & ~7; i1 += tiles * 32; i2 += tiles * 16;
    }
    meta[32] = i1; meta[72] = i2; meta[176] = s;
    for (int e = 33; e < 40; ++e) meta[e] = 0x7fffffff;
    for (int e = 73; e < 80; ++e) meta[e] = 0x7fffffff;
  }
  __syncthreads();
  for (int base = 0; base < T; base += 1024) {
    const int t = base + tid;
    if (t < T) {
      for (int k = 0; k < 8; ++k) {
        const int r = slot_of[t * 8 + k];
        if (r >= 0) slot_of[t * 8 + k] = r + seg[(ids[t * 8 + k] - ls) & 255];
      }
    }
  }
}


__device__ __forceinline__ int ld_acquire(const int* p) {
  int v; asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void fence_proxy_async_global() { asm volatile("fence.proxy.async.global;" ::: "memory"); }
__device__ __forceinline__ void flush_pend(int* done, int& pend) {
  if (pend >= 0) { bulk_wait0(); __threadfence(); atomicAdd(done + pend, 1); pend = -1; }
}
// one persistent kernel: items [0, total1) = GEMM1 (w13, SwiGLU -> inter planes), [total1, total1 + total2) = GEMM2
__global__ void __launch_bounds__(384, 1) moe_fused_kernel(const MoeArgs a1, const MoeArgs a2, int* done, int* ictr) {
  pdl_trigger();
  pdl_wait();  // the scattered token planes
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~(uintptr_t)1023);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + STAGES * STAGE_BYTES + EPI_BYTES);
  uint64_t* empty = full + NBAR;
  int* sm = reinterpret_cast<int*>(empty + NBAR);
  const int tid = threadIdx.x, wg = tid >> 7;
  for (int i = tid; i < META_INTS; i += 384) sm[i] = a1.meta[i];
  if (tid == 0) {
    for (int s = 0; s < NBAR; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], 8); }
    mbar_init(reinterpret_cast<uint64_t*>(smem + PWB_OFF), 1);
    fence_mbar_init();
  }
  __syncthreads();
  if (tid == 0) {  // GEMM2 gains and both global scale vectors -> smem, asynchronously
    uint64_t* pwb = reinterpret_cast<uint64_t*>(smem + PWB_OFF);
    mbar_expect_tx(pwb, 16384 + 256);
    bulk_g2s(smem + PWS_OFF, a2.pw, 16384, pwb);
    bulk_g2s(smem + GSS_OFF, a1.gs, 128, pwb);
    bulk_g2s(smem + GSS_OFF + 128, a2.gs, 128, pwb);
  }
  const int total1 = sm[32], total = total1 + sm[72];
  if (wg == 0) {
    setmaxnreg_dec<40>();
    if (tid == 0) {
      int stage = 0; uint32_t phase = 0;
      int nxt = blockIdx.x;  // first item static; the counter hands out items from gridDim.x on
      for (;;) {
        const int item = nxt;
        if (item >= total) {  // end: a plain arrive completes the next item-start phase of full[0] with id -1
          mbar_wait(&empty[0], phase ^ 1);
          *reinterpret_cast<volatile int*>(sm + 190) = -1;
          mbar_arrive(&full[0]);
          break;
        }
        const bool g2 = item >= total1;
        const uint8_t* wq = g2 ? a2.wq : a1.wq;
        const uint8_t* ws = g2 ? a2.ws : a1.ws;
        const uint8_t* xin = g2 ? a2.xin : a1.xin;
        const long long plane = a1.plane;
        int e, rb, slot0, nvalid;
        decode_item(sm, g2 ? item - total1 : item, g2 ? 40 : 0, e, rb, slot0, nvalid);
        const int RBC = g2 ? 16 : 32;
        if (g2) {  // its inter planes: all 64 GEMM1 stores of this token tile
          const int gt = sm[192 + e] + (slot0 - sm[80 + e]) / NMAX;
          while (ld_acquire(done + gt) < 64) __nanosleep(128);
          fence_proxy_async_global();
        }
        const int nrows = (nvalid + 31) & ~31;
        const uint8_t* wsrc = wq + (long long)(e * RBC + rb) * 64 * (WS_BYTES + SS_BYTES);
        const uint8_t* ssrc = ws + (long long)(e * RBC + rb) * 64 * SS_BYTES;
        const uint8_t* xsrc = xin + (long long)slot0 * 128;
        const bool s8 = nvalid <= HMMAN;  // small item: 8 half-stage slots, 8 k-blocks in flight
        const int bmask = s8 ? 7 : 3, bsh = s8 ? 3 : 2, bmul = s8 ? 1 : 2;  // big stage s = barrier / slot 2s
        const uint32_t xr = s8 ? 2048u : (uint32_t)nrows * 128u, wo = s8 ? 2048u : (uint32_t)XS_BYTES;
        for (int kb = 0; kb < 64; ++kb) {
          const int bi = (kb & bmask) * bmul;
          mbar_wait(&empty[bi], ((kb >> bsh) & 1) ^ 1);
          if (bmul == 2 && kb < STAGES) mbar_wait(&empty[bi + 1], 1);  // after a small item: its odd slot = this stage's 2nd half
          if (kb == 0) *reinterpret_cast<volatile int*>(sm + 190) = item;
          if (kb == 48) nxt = (int)gridDim.x + atomicAdd(ictr, 1);
          mbar_expect_tx(&full[bi], WS_BYTES + SS_BYTES + xr);
          uint8_t* st = smem + bi * SLOT_BYTES;
          bulk_g2s(st, xsrc + (long long)kb * plane, xr, &full[bi]);
          bulk_g2s(st + wo, wsrc + kb * (WS_BYTES + SS_BYTES), WS_BYTES + SS_BYTES, &full[bi]);
        }
      }
    }
  } else {
    setmaxnreg_inc<232>();
    const int cw = wg - 1, ctid = tid & 127;
    int stage = 0; uint32_t phase = 0;
    int pend = -1;
    for (;;) {
      // never block on the next item while holding a GEMM1 done-signal: the producer may be waiting for it
      if (ctid == 0 && pend >= 0 && !mbar_try(&full[0], 0)) flush_pend(done, pend);
      mbar_wait(&full[0], 0);  // every item starts at stage 0, phase 0
      const int item = *reinterpret_cast<volatile int*>(sm + 190);
      if (item < 0) break;
      const bool g2 = item >= total1;
      if (g2 && ctid == 0) flush_pend(done, pend);  // never hold a signal while possibly waiting on another tile
      int e, rb, slot0, nvalid;
      decode_item(sm, g2 ? item - total1 : item, g2 ? 40 : 0, e, rb, slot0, nvalid);
      const int gt = sm[192 + e] + (slot0 - sm[80 + e]) / NMAX;
      const int nv = (nvalid + 31) >> 5;
      if (!g2) {
        if (nvalid <= 8) consume<8, 1>(a1, smem, full, empty, stage, phase, cw, ctid, e, rb, slot0, nvalid, done, pend, gt);
        else if (nvalid <= 16) consume<16, 1>(a1, smem, full, empty, stage, phase, cw, ctid, e, rb, slot0, nvalid, done, pend, gt);
        else if (nvalid <= 24 && HMMA4N >= 24) consume<24, 1, HMMA4N>(a1, smem, full, empty, stage, phase, cw, ctid, e, rb, slot0, nvalid, done, pend, gt);
        else if (nv == 1) consume<32, 1, HMMA4N>(a1, smem, full, empty, stage, phase, cw, ctid, e, rb, slot0, nvalid, done, pend, gt);
        else if (nv == 2) consume<64, 1>(a1, smem, full, empty, stage, phase, cw, ctid, e, rb, slot0, nvalid, done, pend, gt);
        else if (nv == 3) consume<96, 1>(a1, smem, full, empty, stage, phase, cw, ctid, e, rb, slot0, nvalid, done, pend, gt);
        else consume<128, 1>(a1, smem, full, empty, stage, phase, cw, ctid, e, rb, slot0, nvalid, done, pend, gt);
      } else {
        if (nvalid <= 8) consume<8, 2>(a2, smem, full, empty, stage, phase, cw, ctid, e, rb, slot0, nvalid, done, pend, gt);
        else if (nvalid <= 16) consume<16, 2>(a2, smem, full, empty, stage, phase, cw, ctid, e, rb, slot0, nvalid, done, pend, gt);
        else if (nvalid <= 24 && HMMA4N >= 24) consume<24, 2, HMMA4N>(a2, smem, full, empty, stage, phase, cw, ctid, e, rb, slot0, nvalid, done, pend, gt);
        else if (nv == 1) consume<32, 2, HMMA4N>(a2, smem, full, empty, stage, phase, cw, ctid, e, rb, slot0, nvalid, done, pend, gt);
        else if (nv == 2) consume<64, 2>(a2, smem, full, empty, stage, phase, cw, ctid, e, rb, slot0, nvalid, done, pend, gt);
        else if (nv == 3) consume<96, 2>(a2, smem, full, empty, stage, phase, cw, ctid, e, rb, slot0, nvalid, done, pend, gt);
        else consume<128, 2>(a2, smem, full, empty, stage, phase, cw, ctid, e, rb, slot0, nvalid, done, pend, gt);
      }
    }
    if (ctid == 0) { flush_pend(done, pend); bulk_wait0(); }
  }
}
// ---------------------------------------------------------------------------------------------------------------------
// router top-8 + routing metadata in one multi-CTA kernel. logits2 [T][512] fp32 = (h @ hi^T | h @ lo^T); scores =
// sigmoid((hi + lo) * 0.1767766952966369); top 8 by scores + bias (ties: lower expert id); weights = picked scores /
// (sum + 1e-15). Local routes (e = (id - ls) & 255 < 32) get a within-expert offset: per-CTA ranks + one global atomic
// per (CTA, expert); the last CTA to finish builds meta and resets the counters for the next call. slot = seg[e] + off.
template <int TPW>
__global__ void __launch_bounds__(256) route_kernel(const float* __restrict__ logits, long long ld, const float* __restrict__ bias,
                                                    const int* __restrict__ lsp, int T, int* __restrict__ ids,
                                                    float* __restrict__ tw, int* __restrict__ off_of,
                                                    int* __restrict__ meta, int* __restrict__ gcnt) {
  pdl_trigger();
  __shared__ int cnt[32];
  __shared__ int base[32];
  __shared__ int last;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  if (tid < 32) cnt[tid] = 0;
  __syncthreads();
  const int ls = lsp[0];
  float bv[8];
  {
    const float4* bp = reinterpret_cast<const float4*>(bias) + lane * 2;
    const float4 b0 = bp[0], b1 = bp[1];
    bv[0] = b0.x; bv[1] = b0.y; bv[2] = b0.z; bv[3] = b0.w; bv[4] = b1.x; bv[5] = b1.y; bv[6] = b1.z; bv[7] = b1.w;
  }
  int myE[TPW], myR[TPW];
#pragma unroll
  for (int i = 0; i < TPW; ++i) {
    const int t = (blockIdx.x * 8 + w) * TPW + i;
    myE[i] = 32; myR[i] = 0;
    if (t >= T) continue;
    const float4* lp = reinterpret_cast<const float4*>(logits + (long long)t * ld) + lane * 2;
    const float4 h0 = lp[0], h1 = lp[1], l0 = lp[64], l1 = lp[65];
    float x[8] = {h0.x + l0.x, h0.y + l0.y, h0.z + l0.z, h0.w + l0.w, h1.x + l1.x, h1.y + l1.y, h1.z + l1.z, h1.w + l1.w};
    float sc[8], bs[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) { sc[j] = 1.f / (1.f + __expf(-x[j] * 0.1767766952966369f)); bs[j] = sc[j] + bv[j]; }
    float pick_s = 0.f, tot = 0.f;
    int pick_e = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float m = bs[0];
      int mj = 0;
#pragma unroll
      for (int j = 1; j < 8; ++j) if (bs[j] > m) { m = bs[j]; mj = j; }
      int ge = lane * 8 + mj;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, m, o);
        const int oe = __shfl_xor_sync(0xffffffffu, ge, o);
        if (om > m || (om == m && oe < ge)) { m = om; ge = oe; }
      }
      const int wl = ge >> 3, wj = ge & 7;
      float mine = 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j) if (j == wj) mine = sc[j];
      const float sk = __shfl_sync(0xffffffffu, mine, wl);
      if (lane == wl) {
#pragma unroll
        for (int j = 0; j < 8; ++j) if (j == wj) bs[j] = -INFINITY;
      }
      if (lane == k) { pick_s = sk; pick_e = ge; }
      tot += sk;
    }
    if (lane < 8) {
      ids[t * 8 + lane] = pick_e;
      tw[t * 8 + lane] = pick_s / (tot + 1e-15f);
      const int e = (pick_e - ls) & 255;
      if (e < 32) { myE[i] = e; myR[i] = atomicAdd(&cnt[e], 1); }
    }
  }
  __syncthreads();
  if (tid < 32) base[tid] = cnt[tid] ? atomicAdd(&gcnt[tid], cnt[tid]) : 0;
  __syncthreads();
#pragma unroll
  for (int i = 0; i < TPW; ++i) {
    const int t = (blockIdx.x * 8 + w) * TPW + i;
    if (t < T && lane < 8) off_of[t * 8 + lane] = myE[i] < 32 ? base[myE[i]] + myR[i] : -1;
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) last = atomicAdd(&gcnt[32], 1) == (int)gridDim.x - 1;
  __syncthreads();
  if (last) {
    __threadfence();
    if (tid < 32) cnt[tid] = atomicExch(&gcnt[tid], 0);
    __syncthreads();
    if (tid < 32) {  // LPT: rank by descending count (ties: lower id first)
      const int c = cnt[tid];
      int r = 0;
      for (int j = 0; j < 32; ++j) { const int cj = cnt[j]; r += (cj > c) || (cj == c && j < tid); }
      base[r] = tid;
    }
    __syncthreads();
  }
  __shared__ int ntile_s;
  if (last && tid < 32) {
    // warp 0: lane e = expert (slot segments, counts, tiles), then lane q = LPT position (item prefixes)
    const int e = tid, c = cnt[e], tl = (c + NMAX - 1) / NMAX;
    int x = (c + 7) & ~7;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, x, o); if (tid >= o) x += y; }
    meta[80 + e] = x - ((c + 7) & ~7); meta[112 + e] = c; meta[144 + e] = tl;
    if (tid == 31) meta[176] = x;
    const int eq = base[tid], tq = (cnt[eq] + NMAX - 1) / NMAX;
    int a1 = tq * 32, a2 = tq * 16;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int y1 = __shfl_up_sync(0xffffffffu, a1, o), y2 = __shfl_up_sync(0xffffffffu, a2, o);
      if (tid >= o) { a1 += y1; a2 += y2; }
    }
    const int ex1 = a1 - tq * 32;
    meta[tid] = ex1; meta[40 + tid] = a2 - tq * 16; meta[224 + tid] = eq; meta[192 + eq] = ex1 / 32;
    if (tid == 31) { meta[32] = a1; meta[72] = a2; ntile_s = a1 / 32; }  // token tiles of this call
    if (tid < 7) { meta[33 + tid] = 0x7fffffff; meta[73 + tid] = 0x7fffffff; }
    if (tid == 0) { gcnt[32] = 0; gcnt[40] = 0; gcnt[41] = 0; gcnt[42] = 0; }
  }
  if (last) {
    __syncthreads();
    const int ntile = ntile_s;
    for (int i = tid; i < ntile; i += 256) gcnt[64 + i] = 0;
  }
}

// pre-expert norm of p [T, 4096] bf16, scattered to each local route slot (seg[e] + off) in the swizzled K-tile planes
__global__ void __launch_bounds__(256) prenorm_scatter_kernel(const __nv_bfloat16* __restrict__ p, const float* __restrict__ gain,
                                                              const int* __restrict__ ids, const int* __restrict__ off_of,
                                                              const int* __restrict__ meta, const int* __restrict__ lsp,
                                                              uint8_t* __restrict__ xpl, long long plane) {
  __shared__ float red[8];
  __shared__ int sl[8];
  const int t = blockIdx.x, tid = threadIdx.x;
  if (tid < 8) {
    const int off = off_of[t * 8 + tid];
    sl[tid] = off >= 0 ? meta[80 + ((ids[t * 8 + tid] - lsp[0]) & 255)] + off : -1;
  }
  const uint4* src = reinterpret_cast<const uint4*>(p + (long long)t * 4096) + 2 * tid;
  uint4 v[2] = {src[0], src[1]};
  float x[16];
  const __nv_bfloat16* hv = reinterpret_cast<const __nv_bfloat16*>(v);
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) { x[i] = __bfloat162float(hv[i]); ss += x[i] * x[i]; }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if ((tid & 31) == 0) red[tid >> 5] = ss;
  __syncthreads();
  float tot = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) tot += red[i];
  const float r = rsqrtf(tot / 4096.f + 1e-5f);
  uint4 o[2];
  __nv_bfloat16* ov = reinterpret_cast<__nv_bfloat16*>(o);
#pragma unroll
  for (int i = 0; i < 16; ++i) ov[i] = __float2bfloat16(x[i] * r * gain[16 * tid + i]);
  const int kb = tid >> 2, pc = (tid & 3) * 2;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int s = sl[k];
    if (s >= 0) {
      uint8_t* dst = xpl + (long long)kb * plane + (long long)s * 128;
      *reinterpret_cast<uint4*>(dst + ((pc ^ (s & 7)) << 4)) = o[0];
      *reinterpret_cast<uint4*>(dst + (((pc + 1) ^ (s & 7)) << 4)) = o[1];
    }
  }
}


// pre-expert norm + scatter, one warp per token: chunk c = 32 i + lane holds elements [8c, 8c + 8) -> k-block c >> 3, row
// chunk c & 7, so every load / store instruction covers 512 contiguous bytes / 4 full 128-B rows. TIn = float: the fused
// pooler|router GEMM's fp32 output, rounded to bf16 first (= the bf16 pooler output).
template <typename TIn>
__global__ void __launch_bounds__(256) prenorm_scatter_w_kernel(const TIn* __restrict__ p, long long ld, const float* __restrict__ gain,
                                                                const int* __restrict__ ids, const int* __restrict__ off_of,
                                                                const int* __restrict__ meta, const int* __restrict__ lsp,
                                                                uint8_t* __restrict__ xpl, long long plane, int T) {
  pdl_trigger();
  pdl_wait();  // routing (route kernel) and the pooler output
  const int lane = threadIdx.x & 31;
  const int t = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (t >= T) return;
  int sl = -1;
  if (lane < 8) {
    const int off = off_of[t * 8 + lane];
    const int id = ids[t * 8 + lane];
    if (off >= 0) sl = meta[80 + ((id - lsp[0]) & 255)] + off;
  }
  uint4 v[16];
  const TIn* src = p + (long long)t * ld;
  if constexpr (sizeof(TIn) == 2) {
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = reinterpret_cast<const uint4*>(src)[32 * i + lane];
  } else {
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float4 f0 = reinterpret_cast<const float4*>(src)[2 * (32 * i + lane)];
      const float4 f1 = reinterpret_cast<const float4*>(src)[2 * (32 * i + lane) + 1];
      __nv_bfloat162 h[4] = {__floats2bfloat162_rn(f0.x, f0.y), __floats2bfloat162_rn(f0.z, f0.w),
                             __floats2bfloat162_rn(f1.x, f1.y), __floats2bfloat162_rn(f1.z, f1.w)};
      v[i] = *reinterpret_cast<const uint4*>(h);
    }
  }
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const __nv_bfloat16* hv = reinterpret_cast<const __nv_bfloat16*>(&v[i]);
#pragma unroll
    for (int j = 0; j < 8; ++j) { const float f = __bfloat162float(hv[j]); ss += f * f; }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float r = rsqrtf(ss / 4096.f + 1e-5f);
  const float4* gp = reinterpret_cast<const float4*>(gain);
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int c = 32 * i + lane;
    const float4 g0 = gp[2 * c], g1 = gp[2 * c + 1];
    const float gg[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
    __nv_bfloat16* hv = reinterpret_cast<__nv_bfloat16*>(&v[i]);
#pragma unroll
    for (int j = 0; j < 8; ++j) hv[j] = __float2bfloat16(__bfloat162float(hv[j]) * r * gg[j]);
  }
  const int jj = lane & 7, kb0 = lane >> 3;
#pragma unroll 1
  for (int k = 0; k < 8; ++k) {
    const int sk = __shfl_sync(0xffffffffu, sl, k);
    if (sk < 0) continue;
    uint8_t* dst = xpl + (long long)sk * 128 + ((jj ^ (sk & 7)) << 4);
#pragma unroll
    for (int i = 0; i < 16; ++i) *reinterpret_cast<uint4*>(dst + (long long)(4 * i + kb0) * plane) = v[i];
  }
}
// m[t] = sum_k w[t,k] * rsqrt(mean(y^2) + 1e-8) * y[slot]; warp k resolves route k (slot, norm) first
__global__ void __launch_bounds__(256) combine_kernel(const __nv_bfloat16* __restrict__ y, long long s_pad, const float* __restrict__ ss,
                                                      const int* __restrict__ ids, const int* __restrict__ off_of,
                                                      const int* __restrict__ meta, const int* __restrict__ lsp,
                                                      const float* __restrict__ tw, __nv_bfloat16* __restrict__ out) {
  pdl_wait();  // the expert outputs
  __shared__ int sl[8];
  __shared__ float rk[8];
  const int t = blockIdx.x, tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
  {
    const int off = off_of[t * 8 + w];
    const int s = off >= 0 ? meta[80 + ((ids[t * 8 + w] - lsp[0]) & 255)] + off : -1;
    float v = s >= 0 ? ss[(long long)s * 32 + lane] : 0.f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) { sl[w] = s; rk[w] = s >= 0 ? rsqrtf(v / 4096.f + 1e-8f) * tw[t * 8 + w] : 0.f; }
  }
  __syncthreads();
  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int s = sl[k];
    if (s < 0) continue;
    const float r = rk[k];
    const int j0 = 2 * (tid & 15), sw = s & 7;
    const uint4* srow = reinterpret_cast<const uint4*>(y + ((long long)(tid >> 4) * s_pad + s) * 256);
    uint4 v[2] = {srow[j0 ^ sw], srow[(j0 + 1) ^ sw]};
    const __nv_bfloat16* hv = reinterpret_cast<const __nv_bfloat16*>(v);
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] += r * __bfloat162float(hv[i]);
  }
  uint4 o[2];
  __nv_bfloat16* ov = reinterpret_cast<__nv_bfloat16*>(o);
#pragma unroll
  for (int i = 0; i < 16; ++i) ov[i] = __float2bfloat16(acc[i]);
  uint4* dst = reinterpret_cast<uint4*>(out + (long long)t * 4096) + 2 * tid;
  dst[0] = o[0];
  dst[1] = o[1];
}


template <typename... KArgs, typename... Args>
static void launch_pdl(void (*kern)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = smem; cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, kern, args...);
}
static int g_num_sms = 0;
void moe_forward(torch::Tensor ids, torch::Tensor local_start, torch::Tensor tw, torch::Tensor p, torch::Tensor gain_pre,
                 torch::Tensor w13q, torch::Tensor w13s, torch::Tensor gs13, torch::Tensor w2q, torch::Tensor w2s,
                 torch::Tensor gs2, torch::Tensor pw, torch::Tensor slot_of, torch::Tensor meta, torch::Tensor xpl,
                 torch::Tensor ipl, torch::Tensor ybuf, torch::Tensor ss, torch::Tensor m_out, int64_t s_pad, torch::Tensor gcnt) {
  const int T = (int)ids.size(0);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (g_num_sms == 0) {
    cudaDeviceGetAttribute(&g_num_sms, cudaDevAttrMultiProcessorCount, 0);
    cudaFuncSetAttribute(moe_fused_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    cudaFuncSetAttribute(moe_gemm_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    cudaFuncSetAttribute(moe_gemm_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
  }
  const long long plane = s_pad * 128;
  if (p.scalar_type() == torch::kFloat32)
    launch_pdl(prenorm_scatter_w_kernel<float>, dim3((T + 7) / 8), dim3(256), 0, stream, (const float*)p.data_ptr<float>(),
        (long long)p.stride(0), (const float*)gain_pre.data_ptr<float>(), (const int*)ids.data_ptr<int>(), (const int*)slot_of.data_ptr<int>(),
        (const int*)meta.data_ptr<int>(), (const int*)local_start.data_ptr<int>(), xpl.data_ptr<uint8_t>(), plane, T);
  else
    launch_pdl(prenorm_scatter_w_kernel<__nv_bfloat16>, dim3((T + 7) / 8), dim3(256), 0, stream,
        reinterpret_cast<const __nv_bfloat16*>(p.data_ptr()), (long long)p.stride(0), (const float*)gain_pre.data_ptr<float>(),
        (const int*)ids.data_ptr<int>(), (const int*)slot_of.data_ptr<int>(), (const int*)meta.data_ptr<int>(),
        (const int*)local_start.data_ptr<int>(), xpl.data_ptr<uint8_t>(), plane, T);
  MoeArgs a1{w13q.data_ptr<uint8_t>(), w13s.data_ptr<uint8_t>(), gs13.data_ptr<float>(), xpl.data_ptr<uint8_t>(),
             ipl.data_ptr<uint8_t>(), nullptr, nullptr, meta.data_ptr<int>(), plane};
  MoeArgs a2{w2q.data_ptr<uint8_t>(), w2s.data_ptr<uint8_t>(), gs2.data_ptr<float>(), ipl.data_ptr<uint8_t>(),
             reinterpret_cast<uint8_t*>(ybuf.data_ptr()), ss.data_ptr<float>(), pw.data_ptr<float>(), meta.data_ptr<int>(), plane};
  if (T <= 2048) {
    // small T: one persistent kernel for both GEMMs (GEMM2 tiles start as soon as their GEMM1 row-blocks are stored),
    // so the GEMM1 tail and the second launch disappear; above ~2K tokens the tails are negligible and the two-kernel
    // form is faster
    launch_pdl(moe_fused_kernel, dim3(g_num_sms), dim3(384), SMEM_BYTES, stream, a1, a2, gcnt.data_ptr<int>() + 64,
               gcnt.data_ptr<int>() + 40);
  } else {
    int* tdone = gcnt.data_ptr<int>() + 64;  // GEMM2 starts in GEMM1's tail (per-tile counters)
    launch_pdl(moe_gemm_kernel<1>, dim3(g_num_sms), dim3(384), SMEM_BYTES, stream, a1, gcnt.data_ptr<int>() + 41, tdone);
    launch_pdl(moe_gemm_kernel<2>, dim3(g_num_sms), dim3(384), SMEM_BYTES, stream, a2, gcnt.data_ptr<int>() + 42, tdone);
  }
  launch_pdl(combine_kernel, dim3(T), dim3(256), 0, stream, reinterpret_cast<const __nv_bfloat16*>(ybuf.data_ptr()), (long long)s_pad, ss.data_ptr<float>(),
                                        ids.data_ptr<int>(), slot_of.data_ptr<int>(), meta.data_ptr<int>(),
                                        local_start.data_ptr<int>(), tw.data_ptr<float>(),
                                        reinterpret_cast<__nv_bfloat16*>(m_out.data_ptr()));
}
void route(torch::Tensor logits, torch::Tensor bias, torch::Tensor local_start, torch::Tensor ids, torch::Tensor tw,
           torch::Tensor off_of, torch::Tensor meta, torch::Tensor gcnt) {
  const int T = (int)ids.size(0);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (T >= 4096) {
    route_kernel<4><<<(T + 31) / 32, 256, 0, stream>>>(logits.data_ptr<float>(), logits.stride(0), bias.data_ptr<float>(), local_start.data_ptr<int>(),
                                                       T, ids.data_ptr<int>(), tw.data_ptr<float>(), off_of.data_ptr<int>(),
                                                       meta.data_ptr<int>(), gcnt.data_ptr<int>());
  } else {
    route_kernel<1><<<(T + 7) / 8, 256, 0, stream>>>(logits.data_ptr<float>(), logits.stride(0), bias.data_ptr<float>(), local_start.data_ptr<int>(),
                                                     T, ids.data_ptr<int>(), tw.data_ptr<float>(), off_of.data_ptr<int>(),
                                                     meta.data_ptr<int>(), gcnt.data_ptr<int>());
  }
}
// ---------------------------------------------------------------------------------------------------------------------
// residual boundaries: one 256-thread block per row of 8192; each thread owns 32 elements (4 runs of 8)
__device__ __forceinline__ float block_sum256(float v, float* red) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  __syncthreads();
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  float t = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) t += red[i];
  return t;
}
__device__ __forceinline__ void ld_bf16x8(const __nv_bfloat16* p, float* x) {
  const uint4 v = *reinterpret_cast<const uint4*>(p);
  const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&v);
#pragma unroll
  for (int i = 0; i < 8; ++i) x[i] = __bfloat162float(h[i]);
}
__device__ __forceinline__ void ld_f32x8(const float* p, float* x) {
  const float4 a = *reinterpret_cast<const float4*>(p), b = *reinterpret_cast<const float4*>(p + 4);
  x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w; x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
}
__device__ __forceinline__ void st_f32x8(float* p, const float* x) {
  *reinterpret_cast<float4*>(p) = make_float4(x[0], x[1], x[2], x[3]);
  *reinterpret_cast<float4*>(p + 4) = make_float4(x[4], x[5], x[6], x[7]);
}
__device__ __forceinline__ void st_bf16x8(__nv_bfloat16* p, const float* x) {
  uint4 v; __nv_bfloat16* h = reinterpret_cast<__nv_bfloat16*>(&v);
#pragma unroll
  for (int i = 0; i < 8; ++i) h[i] = __float2bfloat16(x[i]);
  *reinterpret_cast<uint4*>(p) = v;
}
// s1 = a1*s + b1*rms(a, 1e-8); h = bf16(rms(s1, 1e-5) * g)
__global__ void __launch_bounds__(256) boundary1_kernel(const float* __restrict__ s, const __nv_bfloat16* __restrict__ a,
    const float* __restrict__ al, const float* __restrict__ be, const float* __restrict__ gw, float* __restrict__ s1,
    __nv_bfloat16* __restrict__ h) {
  __shared__ float red[8];
  const long long row = (long long)blockIdx.x * 8192;
  const int tid = threadIdx.x;
  float av[32], sv[32];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int c = r * 2048 + tid * 8;
    ld_bf16x8(a + row + c, av + 8 * r);
    ld_f32x8(s + row + c, sv + 8 * r);
  }
  float q = 0.f;
#pragma unroll
  for (int i = 0; i < 32; ++i) q += av[i] * av[i];
  const float ra = rsqrtf(block_sum256(q, red) / 8192.f + 1e-8f);
  q = 0.f;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int c = r * 2048 + tid * 8;
    float A[8], B[8];
    ld_f32x8(al + c, A);
    ld_f32x8(be + c, B);
#pragma unroll
    for (int i = 0; i < 8; ++i) { const float v = A[i] * sv[8 * r + i] + B[i] * (av[8 * r + i] * ra); sv[8 * r + i] = v; q += v * v; }
    st_f32x8(s1 + row + c, sv + 8 * r);
  }
  const float r1 = rsqrtf(block_sum256(q, red) / 8192.f + 1e-5f);
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int c = r * 2048 + tid * 8;
    float G[8], o[8];
    ld_f32x8(gw + c, G);
#pragma unroll
    for (int i = 0; i < 8; ++i) o[i] = sv[8 * r + i] * r1 * G[i];
    st_bf16x8(h + row + c, o);
  }
}
// fs = f*gp; s2 = a2*s1 + b2*rms(fs, 1e-8); hid = bf16(rms(s2, 1e-5) * gn)
__global__ void __launch_bounds__(256) boundary2_kernel(const float* __restrict__ s1, const __nv_bfloat16* __restrict__ f,
    const float* __restrict__ gp, const float* __restrict__ al, const float* __restrict__ be, const float* __restrict__ gn,
    float* __restrict__ s2, __nv_bfloat16* __restrict__ hid) {
  __shared__ float red[8];
  const long long row = (long long)blockIdx.x * 8192;
  const int tid = threadIdx.x;
  float fv[32], sv[32];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int c = r * 2048 + tid * 8;
    ld_bf16x8(f + row + c, fv + 8 * r);
    ld_f32x8(s1 + row + c, sv + 8 * r);
  }
  float q = 0.f;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    float G[8];
    ld_f32x8(gp + r * 2048 + tid * 8, G);
#pragma unroll
    for (int i = 0; i < 8; ++i) { const float v = fv[8 * r + i] * G[i]; fv[8 * r + i] = v; q += v * v; }
  }
  const float rf = rsqrtf(block_sum256(q, red) / 8192.f + 1e-8f);
  q = 0.f;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int c = r * 2048 + tid * 8;
    float A[8], B[8];
    ld_f32x8(al + c, A);
    ld_f32x8(be + c, B);
#pragma unroll
    for (int i = 0; i < 8; ++i) { const float v = A[i] * sv[8 * r + i] + B[i] * (fv[8 * r + i] * rf); sv[8 * r + i] = v; q += v * v; }
    st_f32x8(s2 + row + c, sv + 8 * r);
  }
  const float r2 = rsqrtf(block_sum256(q, red) / 8192.f + 1e-5f);
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int c = r * 2048 + tid * 8;
    float G[8], o[8];
    ld_f32x8(gn + c, G);
#pragma unroll
    for (int i = 0; i < 8; ++i) o[i] = sv[8 * r + i] * r2 * G[i];
    st_bf16x8(hid + row + c, o);
  }
}
void boundary1(torch::Tensor s, torch::Tensor a, torch::Tensor al, torch::Tensor be, torch::Tensor gw, torch::Tensor s1,
               torch::Tensor h) {
  boundary1_kernel<<<(int)s.size(0), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      s.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(a.data_ptr()), al.data_ptr<float>(), be.data_ptr<float>(),
      gw.data_ptr<float>(), s1.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(h.data_ptr()));
}
void boundary2(torch::Tensor s1, torch::Tensor f, torch::Tensor gp, torch::Tensor al, torch::Tensor be, torch::Tensor gn,
               torch::Tensor s2, torch::Tensor hid) {
  boundary2_kernel<<<(int)s1.size(0), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      s1.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(f.data_ptr()), gp.data_ptr<float>(), al.data_ptr<float>(),
      be.data_ptr<float>(), gn.data_ptr<float>(), s2.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(hid.data_ptr()));
}

// ---------------------------------------------------------------------------------------------------------------------
// q/k head RMS norm + RoPE, FP8 Q into the GQA-packed rows, FP8 K/V into the cache. One warp per token: lane l owns q head
// l/2, elements 32 (l & 1) .. +31; lanes 0..3 also the 2 k heads, lanes 4..7 the 2 v heads (same split).
__device__ __forceinline__ uint32_t f8x4(float a, float b, float c, float d) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(a), "f"(b));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(c), "f"(d));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ void ld_bf16x32(const __nv_bfloat16* src, float* x) {
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    const uint4 v = reinterpret_cast<const uint4*>(src)[u];
    const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&v);
#pragma unroll
    for (int j = 0; j < 8; ++j) x[8 * u + j] = __bfloat162float(h[j]);
  }
}
// (sn, cs) of angle index = lane (computed once per token); this lane rotates pairs 16 half + m
__device__ __forceinline__ void rope32(float* x, float sn_l, float cs_l, int half) {
#pragma unroll
  for (int m = 0; m < 16; ++m) {
    const float sn = __shfl_sync(0xffffffffu, sn_l, 16 * half + m), cs = __shfl_sync(0xffffffffu, cs_l, 16 * half + m);
    const float e = x[2 * m], o = x[2 * m + 1];
    x[2 * m] = e * cs - o * sn;
    x[2 * m + 1] = e * sn + o * cs;
  }
}
__device__ __forceinline__ void st_f8x32(uint8_t* dst, const float* x, float mul) {
  uint4 a, b;
  a.x = f8x4(x[0] * mul, x[1] * mul, x[2] * mul, x[3] * mul);       a.y = f8x4(x[4] * mul, x[5] * mul, x[6] * mul, x[7] * mul);
  a.z = f8x4(x[8] * mul, x[9] * mul, x[10] * mul, x[11] * mul);     a.w = f8x4(x[12] * mul, x[13] * mul, x[14] * mul, x[15] * mul);
  b.x = f8x4(x[16] * mul, x[17] * mul, x[18] * mul, x[19] * mul);   b.y = f8x4(x[20] * mul, x[21] * mul, x[22] * mul, x[23] * mul);
  b.z = f8x4(x[24] * mul, x[25] * mul, x[26] * mul, x[27] * mul);   b.w = f8x4(x[28] * mul, x[29] * mul, x[30] * mul, x[31] * mul);
  reinterpret_cast<uint4*>(dst)[0] = a;
  reinterpret_cast<uint4*>(dst)[1] = b;
}
template <typename TP>
__global__ void __launch_bounds__(256) qkv_post_kernel(const __nv_bfloat16* __restrict__ qkv, uint8_t* __restrict__ q8,
                                                       uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
                                                       const TP* __restrict__ pos, const int64_t* __restrict__ loc,
                                                       const float* __restrict__ inv_freq, const float* __restrict__ ksp,
                                                       const float* __restrict__ vsp, int T, int L, int Rpad, int rope) {
  pdl_trigger();  // the tail-tile builder may launch now (it waits for this grid before reading the cache rows)
  const int lane = threadIdx.x & 31, half = lane & 1;
  const int t = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (t >= T) return;
  const int bb = t / L, ii = t - bb * L;
  const __nv_bfloat16* base = qkv + (long long)t * 2304;
  const float p = (float)pos[t];
  float sn_l = 0.f, cs_l = 1.f;
  if (rope) sincosf(p * inv_freq[lane], &sn_l, &cs_l);
  float x[32];
  ld_bf16x32(base + lane * 32, x);
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < 32; ++j) ss += x[j] * x[j];
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  const float r = rsqrtf(ss / 64.f + 1e-5f);
#pragma unroll
  for (int j = 0; j < 32; ++j) x[j] *= r;
  if (rope) rope32(x, sn_l, cs_l, half);
  const int qh = lane >> 1;
  const long long qrow = (long long)(bb * 2 + qh / 8) * Rpad + ii * 8 + qh % 8;
  st_f8x32(q8 + qrow * 64 + half * 32, x, 1.f);
  // k (lanes 0..3) and v (lanes 4..7)
  float y[32];
  const bool isk = lane < 4;
  const int hl = (lane & 3) >> 1;
  ld_bf16x32(base + (isk ? 1024 : 1152) + hl * 64 + half * 32, y);
  float sk = 0.f;
#pragma unroll
  for (int j = 0; j < 32; ++j) sk += y[j] * y[j];
  sk += __shfl_xor_sync(0xffffffffu, sk, 1);
  if (isk) {
    const float rk = rsqrtf(sk / 64.f + 1e-5f);
#pragma unroll
    for (int j = 0; j < 32; ++j) y[j] *= rk;
  }
  if (rope) {  // all lanes take part in the shuffles; only lanes 0..3 keep the result
    float yr[32];
#pragma unroll
    for (int j = 0; j < 32; ++j) yr[j] = y[j];
    rope32(yr, sn_l, cs_l, half);
    if (isk) {
#pragma unroll
      for (int j = 0; j < 32; ++j) y[j] = yr[j];
    }
  }
  if (lane < 8) {
    const long long lc = (long long)loc[t];
    if (isk) {
      st_f8x32(kc + lc * 128 + hl * 64 + half * 32, y, 1.f / ksp[0]);
    } else {
      st_f8x32(vc + lc * 128 + hl * 64 + half * 32, y, 1.f / vsp[0]);
    }
  }
}
void qkv_post(torch::Tensor qkv, torch::Tensor q8, torch::Tensor kc, torch::Tensor vc, torch::Tensor pos, torch::Tensor loc,
              torch::Tensor inv_freq, torch::Tensor ks, torch::Tensor vs, int64_t L, int64_t Rpad, int64_t rope) {
  const int T = (int)qkv.size(0);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  auto q = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  auto k8 = reinterpret_cast<uint8_t*>(kc.data_ptr());
  auto v8 = reinterpret_cast<uint8_t*>(vc.data_ptr());
  if (pos.scalar_type() == torch::kInt64)
    qkv_post_kernel<int64_t><<<(T + 7) / 8, 256, 0, stream>>>(q, q8.data_ptr<uint8_t>(), k8, v8, pos.data_ptr<int64_t>(),
        loc.data_ptr<int64_t>(), inv_freq.data_ptr<float>(), ks.data_ptr<float>(), vs.data_ptr<float>(), T, (int)L, (int)Rpad, (int)rope);
  else
    qkv_post_kernel<int><<<(T + 7) / 8, 256, 0, stream>>>(q, q8.data_ptr<uint8_t>(), k8, v8, pos.data_ptr<int>(),
        loc.data_ptr<int64_t>(), inv_freq.data_ptr<float>(), ks.data_ptr<float>(), vs.data_ptr<float>(), T, (int)L, (int)Rpad, (int)rope);
}

// ---- residual boundary kernels with the "recompute" scheme (taken from keell0renz's public prefill file, Apache-2.0;
// portions alygg77 / vjeux, Apache-2.0): MODE 0 plain; MODE 1 first boundary keeps only the branch's rms factor r1 per row;
// MODE 2 second boundary rebuilds the fp32 stream from (stream, branch1, r1) instead of reading it back.
namespace okc_rc {
__device__ __forceinline__ float4 rc_g1p4(const __nv_bfloat16* g) {
  const uint2 v = __ldg(reinterpret_cast<const uint2*>(g));
  const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
  const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
  return make_float4(1.f + a.x, 1.f + a.y, 1.f + b.x, 1.f + b.y);
}
#define BND_RC_MINB 2  // MODE 2 at 512 threads compiled to 74 registers (1 block/SM, half the bytes in flight)
template <int TPB, bool GPOST, bool STREAMHINT, int MODE = 0>
__global__ void __launch_bounds__(TPB, MODE == 2 ? BND_RC_MINB : (TPB <= 512 ? 2 : 1)) boundary_kernel(const __nv_bfloat16* __restrict__ branch, const float* __restrict__ stream,
                                           const __nv_bfloat16* __restrict__ gpost, const float* __restrict__ alpha,
                                           const float* __restrict__ beta, const __nv_bfloat16* __restrict__ gpre,
                                           float* __restrict__ sout, __nv_bfloat16* __restrict__ nout, int* __restrict__ zp = nullptr, int zn = 0,
                                           const __nv_bfloat16* __restrict__ br1 = nullptr, float* __restrict__ rio = nullptr,
                                           const float* __restrict__ alpha1 = nullptr, const float* __restrict__ beta1 = nullptr) {
  
  // block 0 also zeroes the MoE's per-call counters (counts | work counter | tile done): saves a fill kernel
  if (zn > 0 && blockIdx.x == 0)
    for (int i = threadIdx.x; i < zn; i += TPB) zp[i] = 0;
  constexpr int H = 8192, C = H / (TPB * 8), NW = TPB / 32;
  const size_t row = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ float red[2][NW];
  float b[C * 8], s[C * 8];
  const __nv_bfloat16* br = branch + row * H;
  const float* sr = stream + row * H;
#pragma unroll
  for (int c = 0; c < C; ++c) {
    const int off = c * TPB * 8 + tid * 8;
    uint4 v; float4 s0, s1;
    if (STREAMHINT) { v = __ldcs(reinterpret_cast<const uint4*>(br + off)); s0 = __ldcs(reinterpret_cast<const float4*>(sr + off)); s1 = __ldcs(reinterpret_cast<const float4*>(sr + off + 4)); }
    else { v = *reinterpret_cast<const uint4*>(br + off); s0 = *reinterpret_cast<const float4*>(sr + off); s1 = *reinterpret_cast<const float4*>(sr + off + 4); }
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int i = 0; i < 4; ++i) { float2 f = __bfloat1622float2(h[i]); b[c * 8 + 2 * i] = f.x; b[c * 8 + 2 * i + 1] = f.y; }
    s[c * 8 + 0] = s0.x; s[c * 8 + 1] = s0.y; s[c * 8 + 2] = s0.z; s[c * 8 + 3] = s0.w;
    s[c * 8 + 4] = s1.x; s[c * 8 + 5] = s1.y; s[c * 8 + 6] = s1.z; s[c * 8 + 7] = s1.w;
    if constexpr (MODE == 2) {
      const uint4 u = *reinterpret_cast<const uint4*>(br1 + row * H + off);
      const __nv_bfloat162* hu = reinterpret_cast<const __nv_bfloat162*>(&u);
      const float r1p = rio[row];
      const float4 a0 = __ldg(reinterpret_cast<const float4*>(alpha1 + off)), a1 = __ldg(reinterpret_cast<const float4*>(alpha1 + off + 4));
      const float4 e0 = __ldg(reinterpret_cast<const float4*>(beta1 + off)), e1 = __ldg(reinterpret_cast<const float4*>(beta1 + off + 4));
      const float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
      const float bv[8] = {e0.x, e0.y, e0.z, e0.w, e1.x, e1.y, e1.z, e1.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(hu[i]);
        s[c * 8 + 2 * i] = __fmaf_rn(av[2 * i], s[c * 8 + 2 * i], bv[2 * i] * (f.x * r1p));
        s[c * 8 + 2 * i + 1] = __fmaf_rn(av[2 * i + 1], s[c * 8 + 2 * i + 1], bv[2 * i + 1] * (f.y * r1p));
      }
    }
  }
  float ss = 0.f;
#pragma unroll
  for (int c = 0; c < C; ++c) {
    const int off = c * TPB * 8 + tid * 8;
    if constexpr (GPOST) {
      const float4 g0 = rc_g1p4(gpost + off), g1 = rc_g1p4(gpost + off + 4);
      b[c * 8 + 0] *= g0.x; b[c * 8 + 1] *= g0.y; b[c * 8 + 2] *= g0.z; b[c * 8 + 3] *= g0.w;
      b[c * 8 + 4] *= g1.x; b[c * 8 + 5] *= g1.y; b[c * 8 + 6] *= g1.z; b[c * 8 + 7] *= g1.w;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += b[c * 8 + i] * b[c * 8 + i];
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if ((tid & 31) == 0) red[0][tid >> 5] = ss;
  __syncthreads();
  float tot = 0.f;
#pragma unroll
  for (int i = 0; i < NW; ++i) tot += red[0][i];
  const float r1 = rsqrtf(tot / H + 1e-8f);
  if constexpr (MODE == 1) {
    if (tid == 0) rio[row] = r1;
  }
  float ss2 = 0.f;
  float* so = sout + row * H;
#pragma unroll
  for (int c = 0; c < C; ++c) {
    const int off = c * TPB * 8 + tid * 8;
    const float4 a0 = __ldg(reinterpret_cast<const float4*>(alpha + off)), a1 = __ldg(reinterpret_cast<const float4*>(alpha + off + 4));
    const float4 e0 = __ldg(reinterpret_cast<const float4*>(beta + off)), e1 = __ldg(reinterpret_cast<const float4*>(beta + off + 4));
    const float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
    const float bv[8] = {e0.x, e0.y, e0.z, e0.w, e1.x, e1.y, e1.z, e1.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if constexpr (MODE == 0) s[c * 8 + i] = av[i] * s[c * 8 + i] + bv[i] * (b[c * 8 + i] * r1);
      else s[c * 8 + i] = __fmaf_rn(av[i], s[c * 8 + i], bv[i] * (b[c * 8 + i] * r1));  // MODE 2 rebuilds it identically
      ss2 += s[c * 8 + i] * s[c * 8 + i];
    }
    if constexpr (MODE != 1) {
      float4 o0 = make_float4(s[c * 8 + 0], s[c * 8 + 1], s[c * 8 + 2], s[c * 8 + 3]), o1 = make_float4(s[c * 8 + 4], s[c * 8 + 5], s[c * 8 + 6], s[c * 8 + 7]);
      if (STREAMHINT) { __stcs(reinterpret_cast<float4*>(so + off), o0); __stcs(reinterpret_cast<float4*>(so + off + 4), o1); }
      else { *reinterpret_cast<float4*>(so + off) = o0; *reinterpret_cast<float4*>(so + off + 4) = o1; }
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss2 += __shfl_xor_sync(0xffffffffu, ss2, o);
  if ((tid & 31) == 0) red[1][tid >> 5] = ss2;
  __syncthreads();
  float tot2 = 0.f;
#pragma unroll
  for (int i = 0; i < NW; ++i) tot2 += red[1][i];
  const float r2 = rsqrtf(tot2 / H + 1e-5f);
  __nv_bfloat16* no = nout + row * H;
#pragma unroll
  for (int c = 0; c < C; ++c) {
    const int off = c * TPB * 8 + tid * 8;
    const float4 g0 = rc_g1p4(gpre + off), g1 = rc_g1p4(gpre + off + 4);
    const float gv[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
    uint4 o;
    __nv_bfloat162* ho = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
    for (int i = 0; i < 4; ++i) ho[i] = __floats2bfloat162_rn(s[c * 8 + 2 * i] * r2 * gv[2 * i], s[c * 8 + 2 * i + 1] * r2 * gv[2 * i + 1]);
    if (STREAMHINT) __stcs(reinterpret_cast<uint4*>(no + off), o); else *reinterpret_cast<uint4*>(no + off) = o;
  }
}
}  // namespace okc_rc
void boundary_rc(torch::Tensor branch, torch::Tensor stream, torch::Tensor gpost, torch::Tensor alpha, torch::Tensor beta,
                 torch::Tensor gpre, torch::Tensor sout, torch::Tensor nout, int64_t mode, torch::Tensor br1, torch::Tensor rio,
                 torch::Tensor alpha1, torch::Tensor beta1) {
  const int T = (int)branch.size(0);
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  auto B = reinterpret_cast<const __nv_bfloat16*>(branch.data_ptr());
  auto GP = reinterpret_cast<const __nv_bfloat16*>(gpost.data_ptr());
  auto GN = reinterpret_cast<const __nv_bfloat16*>(gpre.data_ptr());
  auto NO = reinterpret_cast<__nv_bfloat16*>(nout.data_ptr());
  auto BR1 = reinterpret_cast<const __nv_bfloat16*>(br1.data_ptr());
  const float* S = stream.data_ptr<float>();
  const float* AL = alpha.data_ptr<float>();
  const float* BE = beta.data_ptr<float>();
  float* SO = sout.data_ptr<float>();
  float* RIO = rio.data_ptr<float>();
  const float* AL1 = alpha1.data_ptr<float>();
  const float* BE1 = beta1.data_ptr<float>();
  if (mode == 1)
    okc_rc::boundary_kernel<128, false, false, 1><<<T, 128, 0, st>>>(B, S, GP, AL, BE, GN, SO, NO, nullptr, 0, BR1, RIO, AL1, BE1);
  else if (mode == 2)
    okc_rc::boundary_kernel<512, true, false, 2><<<T, 512, 0, st>>>(B, S, GP, AL, BE, GN, SO, NO, nullptr, 0, BR1, RIO, AL1, BE1);
  else if (mode == 3)  // plain first boundary, 512 threads
    okc_rc::boundary_kernel<512, false, false, 0><<<T, 512, 0, st>>>(B, S, GP, AL, BE, GN, SO, NO, nullptr, 0, BR1, RIO, AL1, BE1);
  else  // plain second boundary (post-norm gain applied), 512 threads
    okc_rc::boundary_kernel<512, true, false, 0><<<T, 512, 0, st>>>(B, S, GP, AL, BE, GN, SO, NO, nullptr, 0, BR1, RIO, AL1, BE1);
}
"""

_MOE_CPP = r"""
void qkv_post(torch::Tensor qkv, torch::Tensor q8, torch::Tensor kc, torch::Tensor vc, torch::Tensor pos, torch::Tensor loc,
              torch::Tensor inv_freq, torch::Tensor ks, torch::Tensor vs, int64_t L, int64_t Rpad, int64_t rope);
void route(torch::Tensor logits, torch::Tensor bias, torch::Tensor local_start, torch::Tensor ids, torch::Tensor tw,
           torch::Tensor off_of, torch::Tensor meta, torch::Tensor gcnt);
void moe_forward(torch::Tensor ids, torch::Tensor local_start, torch::Tensor tw, torch::Tensor p, torch::Tensor gain_pre,
                 torch::Tensor w13q, torch::Tensor w13s, torch::Tensor gs13, torch::Tensor w2q, torch::Tensor w2s,
                 torch::Tensor gs2, torch::Tensor pw, torch::Tensor slot_of, torch::Tensor meta, torch::Tensor xpl,
                 torch::Tensor ipl, torch::Tensor ybuf, torch::Tensor ss, torch::Tensor m_out, int64_t s_pad, torch::Tensor gcnt);
void boundary1(torch::Tensor s, torch::Tensor a, torch::Tensor al, torch::Tensor be, torch::Tensor gw, torch::Tensor s1,
               torch::Tensor h);
void boundary2(torch::Tensor s1, torch::Tensor f, torch::Tensor gp, torch::Tensor al, torch::Tensor be, torch::Tensor gn,
               torch::Tensor s2, torch::Tensor hid);
void boundary_rc(torch::Tensor branch, torch::Tensor stream, torch::Tensor gpost, torch::Tensor alpha, torch::Tensor beta,
                 torch::Tensor gpre, torch::Tensor sout, torch::Tensor nout, int64_t mode, torch::Tensor br1, torch::Tensor rio,
                 torch::Tensor alpha1, torch::Tensor beta1);
"""

_MOE_EXT = None


def _moe_ext():
    global _MOE_EXT
    if _MOE_EXT is None:
        src = _MOE_CUDA.replace("@@WGMMA@@", "".join(_wgmma_fn(n) for n in (32, 64, 96, 128)))
        _MOE_EXT = load_inline(name="okc_prefill_moe_scale8", cpp_sources=_MOE_CPP, cuda_sources=src, functions=["moe_forward", "boundary1", "boundary2", "route", "qkv_post", "boundary_rc"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"],
                           verbose=False)
    return _MOE_EXT


def _repack_codes(W, src):
    """W uint8 [E, R, 2048], src long [R] (source row of packed row P = rb*256 + rho) -> [E, RB, 64, 8192] uint8."""
    E, R, _ = W.shape
    RB = R // 256
    dev = W.device
    Wp = W[:, src].view(E, RB, 256, 64, 32).permute(0, 1, 3, 2, 4)  # [E, RB, kb, rho, 32]
    cw, j, q, lane, s, b = torch.meshgrid(*(torch.arange(n, device=dev) for n in (2, 2, 4, 32, 4, 4)), indexing="ij")
    g, c = lane // 4, lane % 4
    rho = 128 * cw + 64 * j + 16 * q + g + 8 * (b % 2)
    col = s * 8 + c + 4 * (b // 2)
    out = Wp[:, :, :, rho, col]  # [E, RB, kb, 2,2,4,32,4,4]
    return out.reshape(E, RB, 64, 8192).contiguous()


def _repack_scales(S, src):
    """S uint8 (e4m3 bits) [E, R, 256] -> [E, RB, 64, 1024]: (cw, j, q, g, s, u) with row 128cw+64j+16q+g+8u, k16 block kb*4+s."""
    E, R, _ = S.shape
    RB = R // 256
    dev = S.device
    Sp = S[:, src].view(E, RB, 256, 64, 4).permute(0, 1, 3, 2, 4)  # [E, RB, kb, rho, 4]
    cw, j, q, g, s, u = torch.meshgrid(*(torch.arange(n, device=dev) for n in (2, 2, 4, 8, 4, 2)), indexing="ij")
    rho = 128 * cw + 64 * j + 16 * q + g + 8 * u
    out = Sp[:, :, :, rho, s]
    return out.reshape(E, RB, 64, 1024).contiguous()





def w13_src_rows(dev):
    P = torch.arange(8192, device=dev)
    rb, rho = P // 256, P % 256
    cw, j, q, h = rho // 128, (rho // 64) % 2, (rho // 16) % 4, rho % 16
    f = 128 * rb + 64 * cw + 32 * j + 8 * q + (h % 8)
    return f + 4096 * (h // 8)


def scales_ok(sf):
    b = sf.view(torch.uint8)
    return bool(((b & 0x78) != 0).all()) and bool(((b & 0x80) == 0).all())


# bit positions of (fragment j, half h): magnitude bits 0..2, sign
_POS = {(0, 0): (6, 7, 8, 15), (0, 1): (22, 23, 24, 31), (1, 0): (2, 3, 4, 11), (1, 1): (18, 19, 20, 27),
        (2, 0): (12, 13, 14, 21), (2, 1): (28, 29, 30, 5), (3, 0): (0, 9, 10, 17), (3, 1): (16, 25, 26, 1)}


def _bitlayout(q):
    """q uint8 [..., 8192] in byte-pair layout (word = 4 bytes, byte j = fragment j's codes, low nibble first) -> the
    shift/mask layout, per 32-bit word. Done per expert to bound memory."""
    out = torch.empty_like(q)
    for e in range(q.shape[0]):
        b = q[e].reshape(-1, 4).to(torch.int32)
        w = torch.zeros(b.shape[0], dtype=torch.int64, device=q.device)
        for j in range(4):
            for h in range(2):
                c = (b[:, j] >> (4 * h)) & 0xF
                p0, p1, p2, ps = _POS[(j, h)]
                w |= ((c & 1).long() << p0) | (((c >> 1) & 1).long() << p1) | (((c >> 2) & 1).long() << p2)                     | (((c >> 3) & 1).long() << ps)
        w = torch.where(w >= 2 ** 31, w - 2 ** 32, w).to(torch.int32)
        out[e] = w.view(torch.uint8).view(q[e].shape)
    return out


def repack(weights):
    dev = weights["w13"].device
    s13 = w13_src_rows(dev)
    s2 = torch.arange(4096, device=dev)
    out = {
        "w13s": _repack_scales(weights["w13_sf"].view(torch.uint8), s13),
        "w2s": _repack_scales(weights["w2_sf"].view(torch.uint8), s2),
    }
    # codes and scales of each (expert, row block, k-block) adjacent: one 9216-byte bulk copy per stage
    out["w13q"] = torch.cat([_bitlayout(_repack_codes(weights["w13"].view(torch.uint8), s13)), out["w13s"]], 3).contiguous()
    out["w2q"] = torch.cat([_bitlayout(_repack_codes(weights["w2"].view(torch.uint8), s2)), out["w2s"]], 3).contiguous()
    torch.cuda.synchronize()
    return out


# ======================================================================================================================
# CUDA: prefill attention (wgmma), full-attention layers
def _wg_e4m3(n, name):
    nreg = n // 2
    dl = ",".join(f"%{i}" for i in range(nreg))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nreg))
    return (f"__device__ __forceinline__ void {name}(float* d, const uint32_t* a, uint64_t desc, int scale_d) {{\n"
            f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nreg + 5}, 0;\\n"\n'
            f'    "wgmma.mma_async.sync.aligned.m64n{n}k32.f32.e4m3.e4m3 {{{dl}}}, {{%{nreg},%{nreg + 1},%{nreg + 2},%{nreg + 3}}}, %{nreg + 4}, p, 1, 1;\\n}}\\n"\n'
            f"    : {outs}\n"
            '    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));\n}\n')


_ATT_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>

// Prefill attention v10: FP8 Q.K^T (f16 accumulators) and FP8 P.V on wgmma, exp-unit-free softmax (f16 codes). Per call, each request's keys are linearized into 128-key tiles
// per (b, kv-head): K tile [128 keys][64 B] (64B swizzle) and V^T tile [64 dims][128 B] (128B swizzle) whose key order
// inside every 32-key chunk is permuted (slot s holds key SIGMA[s]) so that each consumer thread's softmax output packs
// straight into its FP8 A fragment. Cached-prefix tiles are built on a side stream (they do not depend on this call's
// projection); tiles holding new keys are built after the cache store.

#define NCW 3
#define PPR (8 * NCW)
#define ABN 128
#define ASTAGES 6
#define KT_BYTES (ABN * 64)
#define VT_BYTES (64 * ABN)
#define VT_OFF 0
#define ONES_OFF VT_BYTES
#define KT_OFF (VT_BYTES + 1024)
#define AST_BYTES (KT_OFF + KT_BYTES)
#define QS_OFF (ASTAGES * AST_BYTES + 1024)
#define GS_OFF (QS_OFF + NCW * 4096)
#define ASMEM (GS_OFF + PPR * 1024 + 1024)

__constant__ int c_sigma[32] = {0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15,
                                16, 17, 24, 25, 18, 19, 26, 27, 20, 21, 28, 29, 22, 23, 30, 31};

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_u32(b)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}\n"
               :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void fence_mbar_init() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
template <typename... KArgs, typename... Args>
static void launch_pdl(void (*kern)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = smem; cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, kern, args...);
}
template <int R> __device__ __forceinline__ void setmaxnreg_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(R)); }
template <int R> __device__ __forceinline__ void setmaxnreg_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(R)); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void pp_sync(int id) { asm volatile("bar.sync %0, 256;" :: "r"(id) : "memory"); }
__device__ __forceinline__ void pp_arrive(int id) { asm volatile("bar.arrive %0, 256;" :: "r"(id) : "memory"); }
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel)); return d;
}
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }

// K tile: FP8 K-major rows of 64 B, 64B swizzle (8-row groups 512 B apart)
__device__ __forceinline__ uint64_t desc_k(uint32_t addr) {
  uint64_t d = 0;
  d |= (uint64_t)((addr & 0x3FFFFu) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(512 >> 4) << 32;
  d |= (uint64_t)2 << 62;
  return d;
}
// V^T tile: FP8 K-major rows of 128 B (one dim, 128 keys), 128B swizzle (8-row groups 1024 B apart)
__device__ __forceinline__ uint64_t desc_vt(uint32_t addr) {
  uint64_t d = 0;
  d |= (uint64_t)((addr & 0x3FFFFu) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}

@@WGMMA@@

// two fp32 -> e4m3x2 (lo byte = a)
__device__ __forceinline__ uint32_t e4m3x2(float a, float b) {
  unsigned short r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(b), "f"(a));
  return (uint32_t)r;
}
__device__ __forceinline__ uint32_t pack4(float a, float b, float c, float d) { return e4m3x2(a, b) | (e4m3x2(c, d) << 16); }

// ---------------------------------------------------------------------------------------------------------------------
// tile builder: one CTA per (128-key tile, b * 2 + h); 128 threads. MODE 0 = prefix tiles (all keys cached, < seq - klo);
// MODE 1 = tail tiles (those holding new keys, or past the end: zero fill), run after the cache store.
template <int MODE>
__global__ void __launch_bounds__(128) kv_tile_kernel(const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
    const int* __restrict__ pt, const int* __restrict__ seq, int L, int max_pages, int page, int window, int spad,
    uint8_t* __restrict__ klin, uint8_t* __restrict__ vtlin) {
  __shared__ __align__(16) uint8_t vs[128][80];
  if (MODE == 1) pdl_trigger();
  const int bh = blockIdx.y, b = bh >> 1, h = bh & 1;
  const int sb = seq[b];
  const int klo = window ? max(0, sb - window + 1) : 0;
  const int npre = sb - klo, n = sb + L - klo;
  int tile;
  if (MODE == 0) {
    tile = blockIdx.x;
    if ((tile + 1) * ABN > npre) return;  // not fully cached: the tail pass builds it
  } else {
    tile = npre / ABN + blockIdx.x;
    if (tile * ABN >= ((n + ABN - 1) & ~(ABN - 1))) return;
  }
  const int t = threadIdx.x;
  const int kk = tile * ABN + t;
  uint4 kr[4], vr[4];
  if (kk < n) {
    const int kp = klo + kk;
    const long long row = (long long)pt[(long long)b * max_pages + kp / page] * page + kp % page;
    const uint4* ks = reinterpret_cast<const uint4*>(kc + row * 128 + h * 64);
    const uint4* vsrc = reinterpret_cast<const uint4*>(vc + row * 128 + h * 64);
    if (MODE == 1) pdl_wait();  // the new keys' cache rows (cache store)
#pragma unroll
    for (int c = 0; c < 4; ++c) { kr[c] = ks[c]; vr[c] = vsrc[c]; }
  } else {
    if (MODE == 1) pdl_wait();  // zero-fill rows: order the tile writes after the previous kernel too
#pragma unroll
    for (int c = 0; c < 4; ++c) { kr[c] = make_uint4(0u, 0u, 0u, 0u); vr[c] = kr[c]; }
  }
  uint8_t* kd = klin + ((long long)bh * spad + kk) * 64;
  const int sw4 = (t >> 1) & 3;
#pragma unroll
  for (int c = 0; c < 4; ++c) *reinterpret_cast<uint4*>(kd + ((c ^ sw4) << 4)) = kr[c];
#pragma unroll
  for (int c = 0; c < 4; ++c) *reinterpret_cast<uint4*>(&vs[t][c * 16]) = vr[c];
  __syncthreads();
  // V^T: thread t owns dims 4 dg .. 4 dg + 3 (dg = t & 15) and slots 16 sg .. 16 sg + 15 (sg = t >> 4); one word per slot
  // (4 dims of its key), 4x4 byte transposes -> 4 16-byte chunks (one per dim)
  const int dg = t & 15, sg = t >> 4;
  uint32_t w[16];
#pragma unroll
  for (int m = 0; m < 16; ++m) {
    const int sl = 16 * sg + m;
    const int key = (sl & ~31) + c_sigma[sl & 31];
    w[m] = *reinterpret_cast<const uint32_t*>(&vs[key][4 * dg]);
  }
  uint32_t o[4][4];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    uint32_t t0, t1, t2, t3;
    asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(t0) : "r"(w[4 * q]), "r"(w[4 * q + 1]));
    asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(t1) : "r"(w[4 * q + 2]), "r"(w[4 * q + 3]));
    asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(t2) : "r"(w[4 * q]), "r"(w[4 * q + 1]));
    asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(t3) : "r"(w[4 * q + 2]), "r"(w[4 * q + 3]));
    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(o[0][q]) : "r"(t0), "r"(t1));
    asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(o[1][q]) : "r"(t0), "r"(t1));
    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(o[2][q]) : "r"(t2), "r"(t3));
    asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(o[3][q]) : "r"(t2), "r"(t3));
  }
  uint8_t* vtb = vtlin + ((long long)bh * spad + (long long)tile * ABN) * 64;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int d = 4 * dg + i;
    *reinterpret_cast<uint4*>(vtb + d * 128 + ((sg ^ (d & 7)) << 4)) = make_uint4(o[i][0], o[i][1], o[i][2], o[i][3]);
  }
}

struct AttnArgs {
  const uint8_t* q8;    // [B][2][Rpad][64] e4m3
  const uint8_t* klin;  // [B][2][Spad][64] e4m3 (64B-swizzled rows)
  const uint8_t* vtlin; // [B][2][Spad/128][64][128] e4m3 (V^T tiles, 128B swizzle, sigma-permuted keys)
  const int* seq;
  const __nv_bfloat16* qkv;
  const float* kscale;
  const float* vscale;
  __nv_bfloat16* out;
  float* po;
  float* plse;
  int B, L, Rpad, Spad, window, nsplit, n_rb;
  float scale;
};

// Softmax without the exp unit (as our decode kernels): with a per-row reference r (a multiple of 1/8, an upper bound of
// the running max up to +3.5), c = 8 * scale * s + (1120 - 8 r) in f16 lies in [1024, 1152) for x = s*scale - r in
// [-12, 3.5]; the low byte of c's f16 bits, read as E4M3, is 2^floor(x+5) * (1 + frac) ~ 2^(x + 5). Codes below 1024 clamp
// to 0. Row sums come from the tensor core (a row of ones under V^T), so no per-score max/sum/exp instructions remain.
#define NEGR (-1.0e30f)

// P.V with the ones group: m64n72k32 (V^T rows 0-63 + 8 rows of ones)
__device__ __forceinline__ void pv72(float* O, const uint32_t (&P)[4][4], uint32_t va) {
#pragma unroll
  for (int t = 0; t < 4; ++t) wgmma_e4m3_n72(O, P[t], desc_vt(va + t * 32));
}

// returns true when this warp took the slow path (references moved: O and l must be rescaled by al_lo / al_hi)
__device__ __forceinline__ void codes_softmax(uint32_t* S16, uint32_t (&P)[4][4], float& r_lo, float& r_hi, float& al_lo,
                                              float& al_hi, float scale, bool need, int kp0, int qp0, int qp1, int W,
                                              int c) {
  if (need) {
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      uint32_t mlo = 0u, mhi = 0u;
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int kp = kp0 + 8 * i + 2 * c + e;
        const bool v0 = kp <= qp0 && (!W || kp > qp0 - W);
        const bool v1 = kp <= qp1 && (!W || kp > qp1 - W);
        mlo |= v0 ? (0xFFFFu << (16 * e)) : 0u;
        mhi |= v1 ? (0xFFFFu << (16 * e)) : 0u;
      }
      S16[2 * i] = (S16[2 * i] & mlo) | (0xFC00FC00u & ~mlo);
      S16[2 * i + 1] = (S16[2 * i + 1] & mhi) | (0xFC00FC00u & ~mhi);
    }
  }
  const __half2 k2 = __float2half2_rn(8.f * scale);
  uint32_t cw[32];
  {
    const __half2 clo = __float2half2_rn(r_lo == NEGR ? 1080.f : 1120.f - 8.f * r_lo);
    const __half2 chi = __float2half2_rn(r_hi == NEGR ? 1080.f : 1120.f - 8.f * r_hi);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const __half2 a = __hfma2(*reinterpret_cast<const __half2*>(&S16[2 * i]), k2, clo);
      const __half2 b = __hfma2(*reinterpret_cast<const __half2*>(&S16[2 * i + 1]), k2, chi);
      cw[2 * i] = *reinterpret_cast<const uint32_t*>(&a);
      cw[2 * i + 1] = *reinterpret_cast<const uint32_t*>(&b);
    }
  }
  __half2 mxl = *reinterpret_cast<const __half2*>(&cw[0]), mxh = *reinterpret_cast<const __half2*>(&cw[1]);
#pragma unroll
  for (int i = 1; i < 16; ++i) {
    mxl = __hmax2(mxl, *reinterpret_cast<const __half2*>(&cw[2 * i]));
    mxh = __hmax2(mxh, *reinterpret_cast<const __half2*>(&cw[2 * i + 1]));
  }
  const bool over = (r_lo == NEGR) || (r_hi == NEGR) || (fmaxf(__low2float(mxl), __high2float(mxl)) > 1148.f) ||
                    (fmaxf(__low2float(mxh), __high2float(mxh)) > 1148.f);
  al_lo = 1.f; al_hi = 1.f;
  if (__any_sync(0xffffffffu, over)) {
    __half2 sl = *reinterpret_cast<const __half2*>(&S16[0]), sh = *reinterpret_cast<const __half2*>(&S16[1]);
#pragma unroll
    for (int i = 1; i < 16; ++i) {
      sl = __hmax2(sl, *reinterpret_cast<const __half2*>(&S16[2 * i]));
      sh = __hmax2(sh, *reinterpret_cast<const __half2*>(&S16[2 * i + 1]));
    }
    float lm_lo = fmaxf(__low2float(sl), __high2float(sl)), lm_hi = fmaxf(__low2float(sh), __high2float(sh));
    lm_lo = fmaxf(lm_lo, __shfl_xor_sync(0xffffffffu, lm_lo, 1));
    lm_lo = fmaxf(lm_lo, __shfl_xor_sync(0xffffffffu, lm_lo, 2));
    lm_hi = fmaxf(lm_hi, __shfl_xor_sync(0xffffffffu, lm_hi, 1));
    lm_hi = fmaxf(lm_hi, __shfl_xor_sync(0xffffffffu, lm_hi, 2));
    const float nr_lo = (lm_lo < -1e30f) ? r_lo : fmaxf(r_lo, ceilf(lm_lo * scale * 8.f) * 0.125f);
    const float nr_hi = (lm_hi < -1e30f) ? r_hi : fmaxf(r_hi, ceilf(lm_hi * scale * 8.f) * 0.125f);
    al_lo = ex2(r_lo - nr_lo);  // NEGR - finite -> 0 (accumulators are zero then)
    al_hi = ex2(r_hi - nr_hi);
    r_lo = nr_lo; r_hi = nr_hi;
    const __half2 clo = __float2half2_rn(r_lo == NEGR ? 1080.f : 1120.f - 8.f * r_lo);
    const __half2 chi = __float2half2_rn(r_hi == NEGR ? 1080.f : 1120.f - 8.f * r_hi);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const __half2 a = __hfma2(*reinterpret_cast<const __half2*>(&S16[2 * i]), k2, clo);
      const __half2 b = __hfma2(*reinterpret_cast<const __half2*>(&S16[2 * i + 1]), k2, chi);
      cw[2 * i] = *reinterpret_cast<const uint32_t*>(&a);
      cw[2 * i + 1] = *reinterpret_cast<const uint32_t*>(&b);
    }
  }
  const __half2 cmin = __float2half2_rn(1024.f);
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const __half2 v = __hmax2(*reinterpret_cast<const __half2*>(&cw[i]), cmin);
    cw[i] = *reinterpret_cast<const uint32_t*>(&v);
  }
  // FP8 A fragments (keys sigma-permuted in V^T): chunk t = n-tiles 4t..4t+3
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    P[t][0] = prmt(cw[2 * (4 * t)], cw[2 * (4 * t + 1)], 0x6420u);
    P[t][1] = prmt(cw[2 * (4 * t) + 1], cw[2 * (4 * t + 1) + 1], 0x6420u);
    P[t][2] = prmt(cw[2 * (4 * t + 2)], cw[2 * (4 * t + 3)], 0x6420u);
    P[t][3] = prmt(cw[2 * (4 * t + 2) + 1], cw[2 * (4 * t + 3) + 1], 0x6420u);
  }
}

// codes softmax computed in place (S16 holds the f16 scores on entry and the f16 codes on exit), so no second 32-register
// array is live: the slow path re-references from the code maxima (codes are exact integers in [1024, 2048) here:
// c = 8 x + 1120 for x = s*scale - r_eff) and shifts the codes by the integer 8 (nr - r_eff).
__device__ __forceinline__ void codes_softmax2(uint32_t* S16, float& r_lo, float& r_hi, float& al_lo, float& al_hi,
                                               float scale, bool need, int kp0, int qp0, int qp1, int W, int c) {
  if (need) {
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      uint32_t mlo = 0u, mhi = 0u;
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int kp = kp0 + 8 * i + 2 * c + e;
        const bool v0 = kp <= qp0 && (!W || kp > qp0 - W);
        const bool v1 = kp <= qp1 && (!W || kp > qp1 - W);
        mlo |= v0 ? (0xFFFFu << (16 * e)) : 0u;
        mhi |= v1 ? (0xFFFFu << (16 * e)) : 0u;
      }
      S16[2 * i] = (S16[2 * i] & mlo) | (0xFC00FC00u & ~mlo);
      S16[2 * i + 1] = (S16[2 * i + 1] & mhi) | (0xFC00FC00u & ~mhi);
    }
  }
  const __half2 k2 = __float2half2_rn(8.f * scale);
  const float re_lo = r_lo == NEGR ? 5.f : r_lo, re_hi = r_hi == NEGR ? 5.f : r_hi;
  {
    const __half2 clo = __float2half2_rn(1120.f - 8.f * re_lo);
    const __half2 chi = __float2half2_rn(1120.f - 8.f * re_hi);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const __half2 a = __hfma2(*reinterpret_cast<const __half2*>(&S16[2 * i]), k2, clo);
      const __half2 b = __hfma2(*reinterpret_cast<const __half2*>(&S16[2 * i + 1]), k2, chi);
      S16[2 * i] = *reinterpret_cast<const uint32_t*>(&a);
      S16[2 * i + 1] = *reinterpret_cast<const uint32_t*>(&b);
    }
  }
  __half2 mxl = *reinterpret_cast<const __half2*>(&S16[0]), mxh = *reinterpret_cast<const __half2*>(&S16[1]);
#pragma unroll
  for (int i = 1; i < 16; ++i) {
    mxl = __hmax2(mxl, *reinterpret_cast<const __half2*>(&S16[2 * i]));
    mxh = __hmax2(mxh, *reinterpret_cast<const __half2*>(&S16[2 * i + 1]));
  }
  float lm_lo = fmaxf(__low2float(mxl), __high2float(mxl)), lm_hi = fmaxf(__low2float(mxh), __high2float(mxh));
  const bool over = (r_lo == NEGR) || (r_hi == NEGR) || (lm_lo > 1148.f) || (lm_hi > 1148.f);
  al_lo = 1.f; al_hi = 1.f;
  if (__any_sync(0xffffffffu, over)) {
    lm_lo = fmaxf(lm_lo, __shfl_xor_sync(0xffffffffu, lm_lo, 1));
    lm_lo = fmaxf(lm_lo, __shfl_xor_sync(0xffffffffu, lm_lo, 2));
    lm_hi = fmaxf(lm_hi, __shfl_xor_sync(0xffffffffu, lm_hi, 1));
    lm_hi = fmaxf(lm_hi, __shfl_xor_sync(0xffffffffu, lm_hi, 2));
    // a row with no unmasked score so far keeps its reference (its codes are -inf)
    const float nr_lo = (lm_lo < 0.f) ? r_lo : fmaxf(r_lo, re_lo + ceilf(lm_lo - 1120.f) * 0.125f);
    const float nr_hi = (lm_hi < 0.f) ? r_hi : fmaxf(r_hi, re_hi + ceilf(lm_hi - 1120.f) * 0.125f);
    al_lo = ex2(r_lo - nr_lo);  // NEGR - finite -> 0 (accumulators are zero then)
    al_hi = ex2(r_hi - nr_hi);
    const float ne_lo = nr_lo == NEGR ? 5.f : nr_lo, ne_hi = nr_hi == NEGR ? 5.f : nr_hi;
    const __half2 slo = __float2half2_rn(8.f * (re_lo - ne_lo)), shi = __float2half2_rn(8.f * (re_hi - ne_hi));
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const __half2 a = __hadd2(*reinterpret_cast<const __half2*>(&S16[2 * i]), slo);
      const __half2 b = __hadd2(*reinterpret_cast<const __half2*>(&S16[2 * i + 1]), shi);
      S16[2 * i] = *reinterpret_cast<const uint32_t*>(&a);
      S16[2 * i + 1] = *reinterpret_cast<const uint32_t*>(&b);
    }
    r_lo = nr_lo; r_hi = nr_hi;
  }
}
// clamp the codes to >= 1024 and pack their low bytes (E4M3 ~ 2^(x+5)) into the FP8 A fragments (keys sigma-permuted)
__device__ __forceinline__ void pack_p(uint32_t* cw, uint32_t (&P)[4][4]) {
  const __half2 cmin = __float2half2_rn(1024.f);
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const __half2 v = __hmax2(*reinterpret_cast<const __half2*>(&cw[i]), cmin);
    cw[i] = *reinterpret_cast<const uint32_t*>(&v);
  }
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    P[t][0] = prmt(cw[2 * (4 * t)], cw[2 * (4 * t + 1)], 0x6420u);
    P[t][1] = prmt(cw[2 * (4 * t) + 1], cw[2 * (4 * t + 1) + 1], 0x6420u);
    P[t][2] = prmt(cw[2 * (4 * t + 2)], cw[2 * (4 * t + 3)], 0x6420u);
    P[t][3] = prmt(cw[2 * (4 * t + 2) + 1], cw[2 * (4 * t + 3) + 1], 0x6420u);
  }
}

// the original per-element integer mask (for variants that keep it)
__device__ __forceinline__ void mask_old(uint32_t* S16, int kp0, int qp0, int qp1, int W, int c) {
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    uint32_t mlo = 0u, mhi = 0u;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int kp = kp0 + 8 * i + 2 * c + e;
      const bool v0 = kp <= qp0 && (!W || kp > qp0 - W);
      const bool v1 = kp <= qp1 && (!W || kp > qp1 - W);
      mlo |= v0 ? (0xFFFFu << (16 * e)) : 0u;
      mhi |= v1 ? (0xFFFFu << (16 * e)) : 0u;
    }
    S16[2 * i] = (S16[2 * i] & mlo) | (0xFC00FC00u & ~mlo);
    S16[2 * i + 1] = (S16[2 * i + 1] & mhi) | (0xFC00FC00u & ~mhi);
  }
}
// x1: masks from half2 compares: row lo valid iff 8i+e <= dlo (causal) and 8i+e > dlo - W (window); row hi: dlo + 1
template <bool MC, bool MW>
__device__ __forceinline__ void mask_scores(uint32_t* S16, int dlo, int W) {
  const __half2 Dlo = __float2half2_rn((float)min(max(dlo, -1), 127));
  const __half2 Dhi = __float2half2_rn((float)min(max(dlo + 1, -1), 127));
  const __half2 Elo = __float2half2_rn((float)min(max(dlo - W, -1), 127));
  const __half2 Ehi = __float2half2_rn((float)min(max(dlo + 1 - W, -1), 127));
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const __half2 idx = __floats2half2_rn((float)(8 * i), (float)(8 * i + 1));
    uint32_t mlo = 0xFFFFFFFFu, mhi = 0xFFFFFFFFu;
    if (MC) { mlo = __hle2_mask(idx, Dlo); mhi = __hle2_mask(idx, Dhi); }
    if (MW) { mlo &= __hgt2_mask(idx, Elo); mhi &= __hgt2_mask(idx, Ehi); }
    S16[2 * i] = (S16[2 * i] & mlo) | (0xFC00FC00u & ~mlo);
    S16[2 * i + 1] = (S16[2 * i + 1] & mhi) | (0xFC00FC00u & ~mhi);
  }
}
// x1: codes in place with the per-row constants c2 = (1120 - 8 re_lo, 1120 - 8 re_hi) kept across steps; fin = both
// references finite; resc (warp-uniform) = references moved this step (O and l must be rescaled by al_lo / al_hi)
__device__ __forceinline__ void codes_softmax3(uint32_t* S16, float& r_lo, float& r_hi, __half2& c2, bool& fin,
                                               float& al_lo, float& al_hi, bool& resc, const __half2 k2) {
  const __half2 clo = __low2half2(c2), chi = __high2half2(c2);
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const __half2 a = __hfma2(*reinterpret_cast<const __half2*>(&S16[2 * i]), k2, clo);
    const __half2 b = __hfma2(*reinterpret_cast<const __half2*>(&S16[2 * i + 1]), k2, chi);
    S16[2 * i] = *reinterpret_cast<const uint32_t*>(&a);
    S16[2 * i + 1] = *reinterpret_cast<const uint32_t*>(&b);
  }
  __half2 mxl = *reinterpret_cast<const __half2*>(&S16[0]), mxh = *reinterpret_cast<const __half2*>(&S16[1]);
#pragma unroll
  for (int i = 1; i < 16; ++i) {
    mxl = __hmax2(mxl, *reinterpret_cast<const __half2*>(&S16[2 * i]));
    mxh = __hmax2(mxh, *reinterpret_cast<const __half2*>(&S16[2 * i + 1]));
  }
  const bool over = !fin || !__hble2(__hmax2(mxl, mxh), __float2half2_rn(1148.f));
  resc = false;
  if (__any_sync(0xffffffffu, over)) {
    resc = true;
    float lm_lo = fmaxf(__low2float(mxl), __high2float(mxl)), lm_hi = fmaxf(__low2float(mxh), __high2float(mxh));
    lm_lo = fmaxf(lm_lo, __shfl_xor_sync(0xffffffffu, lm_lo, 1));
    lm_lo = fmaxf(lm_lo, __shfl_xor_sync(0xffffffffu, lm_lo, 2));
    lm_hi = fmaxf(lm_hi, __shfl_xor_sync(0xffffffffu, lm_hi, 1));
    lm_hi = fmaxf(lm_hi, __shfl_xor_sync(0xffffffffu, lm_hi, 2));
    const float re_lo = r_lo == NEGR ? 5.f : r_lo, re_hi = r_hi == NEGR ? 5.f : r_hi;
    // a row with no unmasked score so far keeps its reference (its codes are -inf)
    const float nr_lo = (lm_lo < 0.f) ? r_lo : fmaxf(r_lo, re_lo + ceilf(lm_lo - 1120.f) * 0.125f);
    const float nr_hi = (lm_hi < 0.f) ? r_hi : fmaxf(r_hi, re_hi + ceilf(lm_hi - 1120.f) * 0.125f);
    al_lo = ex2(r_lo - nr_lo);  // NEGR - finite -> 0 (accumulators are zero then)
    al_hi = ex2(r_hi - nr_hi);
    const float ne_lo = nr_lo == NEGR ? 5.f : nr_lo, ne_hi = nr_hi == NEGR ? 5.f : nr_hi;
    const __half2 slo = __float2half2_rn(8.f * (re_lo - ne_lo)), shi = __float2half2_rn(8.f * (re_hi - ne_hi));
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const __half2 a = __hadd2(*reinterpret_cast<const __half2*>(&S16[2 * i]), slo);
      const __half2 b = __hadd2(*reinterpret_cast<const __half2*>(&S16[2 * i + 1]), shi);
      S16[2 * i] = *reinterpret_cast<const uint32_t*>(&a);
      S16[2 * i + 1] = *reinterpret_cast<const uint32_t*>(&b);
    }
    r_lo = nr_lo; r_hi = nr_hi;
    c2 = __floats2half2_rn(1120.f - 8.f * ne_lo, 1120.f - 8.f * ne_hi);
    fin = (r_lo != NEGR) && (r_hi != NEGR);
  }
}
// P.V with precomputed descriptor words (k-chunk t at +32 B = +2 in the address field)
__device__ __forceinline__ void pv72d(float* O, const uint32_t (&P)[4][4], uint32_t dlo, uint32_t dhi) {
#pragma unroll
  for (int t = 0; t < 4; ++t) wgmma_e4m3_n72(O, P[t], ((uint64_t)dhi << 32) | (uint64_t)(dlo + 2u * t));
}

__global__ void __launch_bounds__(128 * (NCW + 1), 1) attn_kernel(const AttnArgs args) {
  extern __shared__ uint8_t smem_raw[];
  pdl_trigger();
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~(uintptr_t)1023);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + ASTAGES * AST_BYTES);
  uint64_t* empty = full + ASTAGES;
  const int tid = threadIdx.x, wg = tid >> 7;
  int idx = blockIdx.x;
  const int sp = idx % args.nsplit; idx /= args.nsplit;
  const int bh = idx % (args.B * 2);
  const int rb = args.n_rb - 1 - idx / (args.B * 2);
  const int b = bh >> 1;
  const int L = args.L;
  const int sb = args.seq[b];
  const int i_min = PPR * rb, i_max = min(PPR * rb + PPR - 1, L - 1);
  const int W = args.window;
  const int klo = W ? max(0, sb - W + 1) : 0;
  const int kbase = W ? max(0, sb + i_min - W + 1) : 0;
  const int t_lo = (kbase - klo) & ~(ABN - 1);
  const int kp_hi = sb + i_max + 1;
  const int nblk = (kp_hi - klo - t_lo + ABN - 1) / ABN;
  const int chunk = (nblk + args.nsplit - 1) / args.nsplit;
  const int blk0 = sp * chunk, blk1 = min(nblk, blk0 + chunk);
  if (tid == 0) {
    for (int s = 0; s < ASTAGES; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], NCW); }
    mbar_init(full + 2 * ASTAGES, 1);  // output-gate rows
    fence_mbar_init();
  }
  // the 8 rows of ones under each stage's V^T tile (E4M3 1.0 = 0x38); never touched by the bulk copies
  for (int i = tid; i < ASTAGES * 256; i += 128 * (NCW + 1))
    reinterpret_cast<uint32_t*>(smem + (i >> 8) * AST_BYTES + ONES_OFF)[i & 255] = 0x38383838u;
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  pdl_wait();  // q8 and the K / V^T tiles (previous kernels)
  const long long row0 = (long long)bh * args.Spad + t_lo;
  if (wg == 0) {
    setmaxnreg_dec<24>();
    if (tid == 0) {
      int si = 0; uint32_t pi = 0;
      for (int j = blk0; j < blk1; ++j) {
        mbar_wait(&empty[si], pi ^ 1);
        mbar_expect_tx(&full[si], KT_BYTES + VT_BYTES);
        uint8_t* st = smem + si * AST_BYTES;
        bulk_g2s(st + KT_OFF, args.klin + (row0 + (long long)j * ABN) * 64, KT_BYTES, &full[si]);
        bulk_g2s(st + VT_OFF, args.vtlin + (row0 + (long long)j * ABN) * 64, VT_BYTES, &full[si]);
        if (++si == ASTAGES) { si = 0; pi ^= 1; }
      }
      if (args.nsplit == 1) {  // the epilogue's output-gate rows, long before it needs them
        uint64_t* gb = full + 2 * ASTAGES;
        const int npos = min(PPR, L - i_min);
        mbar_expect_tx(gb, (uint32_t)npos * 1024u);
        for (int i = 0; i < npos; ++i)
          bulk_g2s(smem + GS_OFF + i * 1024, args.qkv + ((long long)b * L + i_min + i) * 2304 + 1280 + (bh & 1) * 512, 1024, gb);
      }
    }
    return;
  }
  setmaxnreg_inc<160>();
  const int cw = wg - 1, ctid = tid & 127, q = ctid >> 5, lane = ctid & 31, g = lane >> 2, c = lane & 3;
  const uint8_t* qb = args.q8 + ((long long)bh * args.Rpad + 64 * NCW * rb + 64 * cw + 16 * q) * 64;
  // this warpgroup's 64 Q rows -> smem in the K-tile layout (64 B rows, 64B swizzle: chunk j of row r at j ^ ((r >> 1) & 3))
  uint8_t* qs = smem + QS_OFF + cw * 4096;
  {
    const int r = ctid >> 1, h = ctid & 1;
    const uint4 v0 = *reinterpret_cast<const uint4*>(qb - (long long)16 * q * 64 + r * 64 + h * 32);
    const uint4 v1 = *reinterpret_cast<const uint4*>(qb - (long long)16 * q * 64 + r * 64 + h * 32 + 16);
    const int sw = (r >> 1) & 3;
    *reinterpret_cast<uint4*>(qs + r * 64 + (((2 * h) ^ sw) << 4)) = v0;
    *reinterpret_cast<uint4*>(qs + r * 64 + (((2 * h + 1) ^ sw) << 4)) = v1;
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("bar.sync %0, 128;" :: "r"(4 + cw) : "memory");
  const uint32_t qsa = smem_u32(qs);
  const float scale = args.scale * args.kscale[0];
  const int i0 = PPR * rb + 8 * cw + 2 * q;
  const int pp_next = 8 + (cw + 1) % NCW;
  const int qp0 = sb + i0, qp1 = qp0 + 1;
  float r_lo = NEGR, r_hi = NEGR, al_lo = 1.f, al_hi = 1.f;
  float O[36];
#pragma unroll
  for (int i = 0; i < 36; ++i) O[i] = 0.f;
  uint32_t S16[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) S16[i] = 0u;
  uint32_t PA0[4][4], PA1[4][4];
  // one P buffer: the step of block j issues Q.K^T(j) and P.V(j-1), computes block j's codes in place while P.V(j-1)
  // runs, and packs P(j) only after P.V(j-1) has retired (this keeps a consumer under ~112 registers -> 4 warpgroups)
  int stage = 0, prev = 0; uint32_t phase = 0;
  uint32_t PA[4][4];
  const uint64_t dq0 = desc_k(qsa), dq1 = desc_k(qsa + 32);
  const uint64_t dk_ = desc_k(smem_u32(smem) + KT_OFF), dv_ = desc_vt(smem_u32(smem) + VT_OFF);
  const uint32_t dk0 = (uint32_t)dk_, dkh = (uint32_t)(dk_ >> 32), dv0 = (uint32_t)dv_, dvh = (uint32_t)(dv_ >> 32);
#define SOFF(S) ((uint32_t)(S) * (uint32_t)(AST_BYTES >> 4))
#define Q4_QK()                                                                              \
  {                                                                                          \
    wg_fence();                                                                              \
    wgmma_e4m3_f16_n128_ss(S16, dq0, dK0_, 0);                                          \
    wgmma_e4m3_f16_n128_ss(S16, dq1, dK1_, 1);                                     \
    wg_commit();                                                                             \
  }
#define Q4_SOFT_BODY \
    codes_softmax2(S16, r_lo, r_hi, al_lo, al_hi, scale, mc || mw, kp0, qp0, qp1, W, c);
#define Q4_SOFT_D(J, MCW)                                                            \
  {                                                                                      \
    const int kp0 = klo + t_lo + (J) * ABN;                                                  \
    const bool mc = (MCW) & 1, mw = (MCW) & 2;                                               \
    Q4_SOFT_BODY                                                                            \
  }
#define Q4_SOFT(J)                                                                           \
  {                                                                                          \
    const int kp0 = klo + t_lo + (J) * ABN;                                                  \
    const bool mc = kp0 + ABN - 1 > sb + i_min, mw = W && kp0 < sb + i_max - W + 1;         \
    codes_softmax2(S16, r_lo, r_hi, al_lo, al_hi, scale, mc || mw, kp0, qp0, qp1, W, c);         \
  }
#define Q4_RESCALE()                                                                         \
  {                                                                                          \
    if (al_lo != 1.f || al_hi != 1.f) {                                                      \
      _Pragma("unroll") for (int i = 0; i < 9; ++i) {                                        \
        O[4 * i] *= al_lo; O[4 * i + 1] *= al_lo; O[4 * i + 2] *= al_hi; O[4 * i + 3] *= al_hi; \
      }                                                                                      \
    }                                                                                        \
  }
#define Q4_STEP(J)                                                                           \
  {                                                                                          \
    mbar_wait(&full[stage], phase);                                                          \
    const uint64_t dK0_ = ((uint64_t)dkh << 32) | (uint64_t)(dk0 + SOFF(stage));\
    const uint64_t dK1_ = dK0_ + 2u;\
    const uint64_t dV0_ = ((uint64_t)dvh << 32) | (uint64_t)(dv0 + SOFF(prev));\
    const uint64_t dV1_ = dV0_ + 2u, dV2_ = dV0_ + 4u, dV3_ = dV0_ + 6u;\
    const int kp0_ = klo + t_lo + (J) * ABN;\
    const int mcw_ = (kp0_ + ABN - 1 > sb + i_min ? 1 : 0) | (W && kp0_ < sb + i_max - W + 1 ? 2 : 0);\
    asm volatile("" :: "l"(dK0_), "l"(dK1_), "l"(dV0_), "l"(dV1_), "l"(dV2_), "l"(dV3_), "r"(mcw_));\
    pp_sync(8 + cw);                                                                         \
    Q4_QK()                                                                                  \
    wgmma_e4m3_n72(O, PA[0], dV0_); wgmma_e4m3_n72(O, PA[1], dV1_);\
    wgmma_e4m3_n72(O, PA[2], dV2_); wgmma_e4m3_n72(O, PA[3], dV3_);\
    wg_commit();                                                                             \
    pp_arrive(pp_next);                                                                      \
    wg_wait<1>();                                                                            \
    Q4_SOFT_D(J, mcw_)                                                                        \
    wg_wait<0>();                                                                            \
    if (ctid == 0) mbar_arrive(&empty[prev]);                                                \
    Q4_RESCALE()                                                                             \
    pack_p(S16, PA);                                                                         \
    prev = stage;                                                                            \
    if (++stage == ASTAGES) { stage = 0; phase ^= 1; }                                       \
  }
  if (blk0 < blk1) {
    if (cw == NCW - 1) pp_arrive(8);
    mbar_wait(&full[stage], phase);
    pp_sync(8 + cw);
    { const uint64_t dK0_ = ((uint64_t)dkh << 32) | (uint64_t)(dk0 + SOFF(stage)); const uint64_t dK1_ = dK0_ + 2u; Q4_QK() }
    pp_arrive(pp_next);
    wg_wait<0>();
    Q4_SOFT(blk0)
    pack_p(S16, PA);
    prev = stage;
    if (++stage == ASTAGES) { stage = 0; phase ^= 1; }
    for (int j = blk0 + 1; j < blk1; ++j) Q4_STEP(j)
    pp_sync(8 + cw);
    wg_fence();
    pv72d(O, PA, dv0 + SOFF(prev), dvh);
    wg_commit();
    if (cw == 0 && NCW > 1) pp_arrive(9);
    if (NCW >= 3 && cw == 1) pp_arrive(10);
    if (NCW >= 4 && cw == 2) pp_arrive(11);
    wg_wait<0>();
    if (ctid == 0) mbar_arrive(&empty[prev]);
  }
  // row sums of the (2^5-scaled) probabilities: the ones columns 64..71 of O (any of them)
  const float l0 = O[32], l1 = O[34];
  const int head = (bh & 1) * 8 + g;
  const bool ok0 = i0 < L, ok1 = i0 + 1 < L;
  const long long tok0 = (long long)b * L + i0, tok1 = tok0 + 1;
  if (args.nsplit > 1) {
    const float inv0 = l0 > 0.f ? 1.f / l0 : 0.f, inv1 = l1 > 0.f ? 1.f / l1 : 0.f;
    const long long T = (long long)args.B * L;
    float* p0 = args.po + (((long long)sp * T + tok0) * 16 + head) * 64;
    float* p1 = args.po + (((long long)sp * T + tok1) * 16 + head) * 64;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (ok0) *reinterpret_cast<float2*>(p0 + 8 * i + 2 * c) = make_float2(O[4 * i] * inv0, O[4 * i + 1] * inv0);
      if (ok1) *reinterpret_cast<float2*>(p1 + 8 * i + 2 * c) = make_float2(O[4 * i + 2] * inv1, O[4 * i + 3] * inv1);
    }
    if (c == 0) {
      if (ok0) args.plse[((long long)sp * T + tok0) * 16 + head] = l0 > 0.f ? r_lo - 5.f + __log2f(l0) : -INFINITY;
      if (ok1) args.plse[((long long)sp * T + tok1) * 16 + head] = l1 > 0.f ? r_hi - 5.f + __log2f(l1) : -INFINITY;
    }
    return;
  }
  const float vs = args.vscale[0];
  const float f0 = vs / l0, f1 = vs / l1;
  float q0 = 0.f, q1 = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    O[4 * i] *= f0; O[4 * i + 1] *= f0; O[4 * i + 2] *= f1; O[4 * i + 3] *= f1;
    q0 += O[4 * i] * O[4 * i] + O[4 * i + 1] * O[4 * i + 1];
    q1 += O[4 * i + 2] * O[4 * i + 2] + O[4 * i + 3] * O[4 * i + 3];
  }
  q0 += __shfl_xor_sync(0xffffffffu, q0, 1);
  q0 += __shfl_xor_sync(0xffffffffu, q0, 2);
  q1 += __shfl_xor_sync(0xffffffffu, q1, 1);
  q1 += __shfl_xor_sync(0xffffffffu, q1, 2);
  const float rr0 = rsqrtf(q0 / 64.f + 1e-5f), rr1 = rsqrtf(q1 / 64.f + 1e-5f);
  mbar_wait(full + 2 * ASTAGES, 0);  // the gate rows staged by the producer
  const __nv_bfloat16* g0 = reinterpret_cast<const __nv_bfloat16*>(smem + GS_OFF + (i0 - i_min) * 1024 + g * 128);
  const __nv_bfloat16* g1 = g0 + 512;
  __nv_bfloat16* o0 = args.out + tok0 * 1024 + head * 64;
  __nv_bfloat16* o1 = args.out + tok1 * 1024 + head * 64;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int d = 8 * i + 2 * c;
    if (ok0) {
      const __nv_bfloat162 gg = *reinterpret_cast<const __nv_bfloat162*>(g0 + d);
      const float a = O[4 * i] * rr0 / (1.f + __expf(-__bfloat162float(gg.x)));
      const float bb = O[4 * i + 1] * rr0 / (1.f + __expf(-__bfloat162float(gg.y)));
      *reinterpret_cast<__nv_bfloat162*>(o0 + d) = __floats2bfloat162_rn(a, bb);
    }
    if (ok1) {
      const __nv_bfloat162 gg = *reinterpret_cast<const __nv_bfloat162*>(g1 + d);
      const float a = O[4 * i + 2] * rr1 / (1.f + __expf(-__bfloat162float(gg.x)));
      const float bb = O[4 * i + 3] * rr1 / (1.f + __expf(-__bfloat162float(gg.y)));
      *reinterpret_cast<__nv_bfloat162*>(o1 + d) = __floats2bfloat162_rn(a, bb);
    }
  }
}


// persistent prefix tile builder: CTA c handles work items c, c + G, ... (item = b * ntile + tile; only fully cached tiles)
__device__ __forceinline__ bool kvp_item(int w, int ntile, const int* seq, int window, int& b, int& tile, int& klo) {
  b = w / ntile; tile = w - b * ntile;
  const int sb = seq[b];
  klo = window ? max(0, sb - window + 1) : 0;
  return (tile + 1) * ABN <= sb - klo;
}
__device__ __forceinline__ void kvp_load(uint4* r, int w, int ntile, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
    const int* __restrict__ pt, const int* __restrict__ seq, int max_pages, int page, int window, int key, int part) {
  int b, tile, klo;
  kvp_item(w, ntile, seq, window, b, tile, klo);
  const int kp = klo + tile * ABN + key;
  const long long row = (long long)pt[(long long)b * max_pages + kp / page] * page + kp % page;
  const uint4* src = reinterpret_cast<const uint4*>((part ? vc : kc) + row * 128);
#pragma unroll
  for (int c = 0; c < 8; ++c) r[c] = __ldg(src + c);
}
__device__ __forceinline__ void kvp_store(const uint4* r, uint8_t (*vs)[128][80], int w, int ntile, const int* __restrict__ seq,
    int window, int spad, int t, uint8_t* __restrict__ klin, uint8_t* __restrict__ vtlin) {
  int b, tile, klo;
  kvp_item(w, ntile, seq, window, b, tile, klo);
  const int key = t & 127, part = t >> 7;
  const int kk = tile * ABN + key;
  if (part == 0) {
    const int sw4 = (key >> 1) & 3;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint8_t* kd = klin + ((long long)(b * 2 + h) * spad + kk) * 64;
#pragma unroll
      for (int c = 0; c < 4; ++c) *reinterpret_cast<uint4*>(kd + ((c ^ sw4) << 4)) = r[4 * h + c];
    }
  } else {
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int c = 0; c < 4; ++c) *reinterpret_cast<uint4*>(&vs[h][key][c * 16]) = r[4 * h + c];
  }
  __syncthreads();
  {  // V^T of head h = t >> 7: thread owns dims 4 dg .. +3 and slots 16 sg .. +15
    const int h = t >> 7, tt = t & 127, dg = tt & 15, sg = tt >> 4;
    uint32_t wv[16];
#pragma unroll
    for (int m = 0; m < 16; ++m) {
      const int sl = 16 * sg + m;
      const int kq = (sl & ~31) + c_sigma[sl & 31];
      wv[m] = *reinterpret_cast<const uint32_t*>(&vs[h][kq][4 * dg]);
    }
    uint32_t o[4][4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      uint32_t t0, t1, t2, t3;
      asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(t0) : "r"(wv[4 * q]), "r"(wv[4 * q + 1]));
      asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(t1) : "r"(wv[4 * q + 2]), "r"(wv[4 * q + 3]));
      asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(t2) : "r"(wv[4 * q]), "r"(wv[4 * q + 1]));
      asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(t3) : "r"(wv[4 * q + 2]), "r"(wv[4 * q + 3]));
      asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(o[0][q]) : "r"(t0), "r"(t1));
      asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(o[1][q]) : "r"(t0), "r"(t1));
      asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(o[2][q]) : "r"(t2), "r"(t3));
      asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(o[3][q]) : "r"(t2), "r"(t3));
    }
    uint8_t* vtb = vtlin + ((long long)(b * 2 + h) * spad + (long long)tile * ABN) * 64;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int d = 4 * dg + i;
      *reinterpret_cast<uint4*>(vtb + d * 128 + ((sg ^ (d & 7)) << 4)) = make_uint4(o[i][0], o[i][1], o[i][2], o[i][3]);
    }
  }
  __syncthreads();
}
__global__ void __launch_bounds__(256, 2) kv_tile_p_kernel(const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
    const int* __restrict__ pt, const int* __restrict__ seq, int B, int ntile, int max_pages, int page, int window,
    int spad, uint8_t* __restrict__ klin, uint8_t* __restrict__ vtlin) {
  __shared__ __align__(16) uint8_t vs[2][128][80];
  const int t = threadIdx.x, key = t & 127, part = t >> 7, G = gridDim.x, total = B * ntile;
  int b_, tl_, kl_;
  int w0 = blockIdx.x;
  while (w0 < total && !kvp_item(w0, ntile, seq, window, b_, tl_, kl_)) w0 += G;
  if (w0 >= total) return;
  uint4 r0[8], r1[8];
  kvp_load(r0, w0, ntile, kc, vc, pt, seq, max_pages, page, window, key, part);
  for (;;) {
    int w1 = w0 + G;
    while (w1 < total && !kvp_item(w1, ntile, seq, window, b_, tl_, kl_)) w1 += G;
    if (w1 < total) kvp_load(r1, w1, ntile, kc, vc, pt, seq, max_pages, page, window, key, part);
    kvp_store(r0, vs, w0, ntile, seq, window, spad, t, klin, vtlin);
    if (w1 >= total) break;
    w0 = w1 + G;
    while (w0 < total && !kvp_item(w0, ntile, seq, window, b_, tl_, kl_)) w0 += G;
    if (w0 < total) kvp_load(r0, w0, ntile, kc, vc, pt, seq, max_pages, page, window, key, part);
    kvp_store(r1, vs, w1, ntile, seq, window, spad, t, klin, vtlin);
    if (w0 >= total) break;
  }
}


// ---------------------------------------------------------------------------------------------------------------------
// prefix tile builder with cp.async gathers into 6 smem slots per SM (see the generator's docstring)
#define KQ_NBUF 6
#define KQ_KEYB 272
#define KQ_SLOT (128 * KQ_KEYB)
#define KQ_MAXIT 64
#define KQ_SMEM (KQ_NBUF * KQ_SLOT + KQ_MAXIT * 4 + 128)
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void kvq_issue(uint32_t slot, int w, int ntile, const uint8_t* __restrict__ kc,
    const uint8_t* __restrict__ vc, const int* __restrict__ pt, const int* __restrict__ seq, int max_pages, int page,
    int window, int t) {
  const int b = w / ntile, tile = w - b * ntile;
  const int sb = seq[b];
  const int klo = window ? max(0, sb - window + 1) : 0;
#pragma unroll
  for (int r = 0; r < 4; ++r) {  // 2048 chunks of 16 B: q = (key, part, c)
    const int q = t + 512 * r, key = q >> 4, part = (q >> 3) & 1, c = q & 7;
    const int kp = klo + tile * ABN + key;
    const long long row = (long long)pt[(long long)b * max_pages + kp / page] * page + kp % page;
    cp_async16(slot + key * KQ_KEYB + part * 128 + c * 16, (part ? vc : kc) + row * 128 + c * 16);
  }
}
__device__ __forceinline__ void kvq_write(const uint8_t* slotp, int w, int ntile, int spad, int t,
    uint8_t* __restrict__ klin, uint8_t* __restrict__ vtlin) {
  const int b = w / ntile, tile = w - b * ntile;
  // K tile rows: 2 heads x 128 keys x 4 chunks = 1024 chunks, 2 per thread
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int q = t + 512 * r, h = q >> 9, key = (q >> 2) & 127, c = q & 3;
    const uint4 v = *reinterpret_cast<const uint4*>(slotp + key * KQ_KEYB + h * 64 + c * 16);
    uint8_t* kd = klin + ((long long)(b * 2 + h) * spad + (long long)tile * ABN + key) * 64;
    *reinterpret_cast<uint4*>(kd + ((c ^ ((key >> 1) & 3)) << 4)) = v;
  }
  // V^T: threads 0..255 = (head h, dims 4 dg .. +3, slots 16 sg .. +15)
  if (t < 256) {
    const int h = t >> 7, tt = t & 127, dg = tt & 15, sg = tt >> 4;
    uint32_t wv[16];
#pragma unroll
    for (int m = 0; m < 16; ++m) {
      const int sl = 16 * sg + m;
      const int kq = (sl & ~31) + c_sigma[sl & 31];
      wv[m] = *reinterpret_cast<const uint32_t*>(slotp + kq * KQ_KEYB + 128 + h * 64 + 4 * dg);
    }
    uint32_t o[4][4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      uint32_t t0, t1, t2, t3;
      asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(t0) : "r"(wv[4 * q]), "r"(wv[4 * q + 1]));
      asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(t1) : "r"(wv[4 * q + 2]), "r"(wv[4 * q + 3]));
      asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(t2) : "r"(wv[4 * q]), "r"(wv[4 * q + 1]));
      asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(t3) : "r"(wv[4 * q + 2]), "r"(wv[4 * q + 3]));
      asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(o[0][q]) : "r"(t0), "r"(t1));
      asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(o[1][q]) : "r"(t0), "r"(t1));
      asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(o[2][q]) : "r"(t2), "r"(t3));
      asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(o[3][q]) : "r"(t2), "r"(t3));
    }
    uint8_t* vtb = vtlin + ((long long)(b * 2 + h) * spad + (long long)tile * ABN) * 64;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int d = 4 * dg + i;
      *reinterpret_cast<uint4*>(vtb + d * 128 + ((sg ^ (d & 7)) << 4)) = make_uint4(o[i][0], o[i][1], o[i][2], o[i][3]);
    }
  }
}
__global__ void __launch_bounds__(512, 1) kv_tile_q_kernel(const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
    const int* __restrict__ pt, const int* __restrict__ seq, int B, int ntile, int max_pages, int page, int window,
    int spad, uint8_t* __restrict__ klin, uint8_t* __restrict__ vtlin) {
  extern __shared__ uint8_t kq_raw[];
  uint8_t* sm = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(kq_raw) + 127) & ~(uintptr_t)127);
  int* items = reinterpret_cast<int*>(sm + KQ_NBUF * KQ_SLOT);
  __shared__ int nit_s;
  const int t = threadIdx.x, G = gridDim.x, total = B * ntile;
  if (t == 0) {  // this CTA's fully cached tiles
    int n = 0;
    for (int w = blockIdx.x; w < total && n < KQ_MAXIT; w += G) {
      const int b = w / ntile, tile = w - b * ntile;
      const int sb = seq[b];
      const int klo = window ? max(0, sb - window + 1) : 0;
      if ((tile + 1) * ABN <= sb - klo) items[n++] = w;
    }
    nit_s = n;
  }
  __syncthreads();
  const int nit = nit_s;
  const uint32_t sbase = smem_u32(sm);
  for (int k = 0; k < KQ_NBUF; ++k) {  // prologue: one commit group per slot (empty groups past the end)
    if (k < nit) kvq_issue(sbase + k * KQ_SLOT, items[k], ntile, kc, vc, pt, seq, max_pages, page, window, t);
    cp_commit();
  }
  for (int k = 0; k < nit; ++k) {
    cp_wait<KQ_NBUF - 1>();  // the oldest group (item k) has landed for this thread
    __syncthreads();
    const int sl = k % KQ_NBUF;
    kvq_write(sm + sl * KQ_SLOT, items[k], ntile, spad, t, klin, vtlin);
    __syncthreads();  // slot sl is free again
    if (k + KQ_NBUF < nit) kvq_issue(sbase + sl * KQ_SLOT, items[k + KQ_NBUF], ntile, kc, vc, pt, seq, max_pages, page, window, t);
    cp_commit();
  }
  cp_wait<0>();
}
static bool g_attn_init = false;
void kv_tiles(torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq, torch::Tensor klin,
              torch::Tensor vtlin, int64_t B, int64_t L, int64_t Spad, int64_t S_max, int64_t page, int64_t window,
              int64_t mode) {
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int max_pages = (int)pt.size(1);
  if (mode == 0) {
    dim3 grid((unsigned)((S_max + ABN - 1) / ABN), (unsigned)(B * 2));
    kv_tile_kernel<0><<<grid, 128, 0, stream>>>(reinterpret_cast<const uint8_t*>(kc.data_ptr()),
        reinterpret_cast<const uint8_t*>(vc.data_ptr()), pt.data_ptr<int>(), seq.data_ptr<int>(), (int)L, max_pages,
        (int)page, (int)window, (int)Spad, klin.data_ptr<uint8_t>(), vtlin.data_ptr<uint8_t>());
  } else if (mode == 2) {
    const int ntile = (int)((S_max + ABN - 1) / ABN);
    static int nsm = 0;
    if (!nsm) cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0);
    const int nwork = ntile * (int)B;
    static bool kq_init = false;
    if (!kq_init) { cudaFuncSetAttribute(kv_tile_q_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, KQ_SMEM); kq_init = true; }
    const int gq = nwork < nsm ? nwork : nsm;
    if ((nwork + gq - 1) / gq <= KQ_MAXIT) {
      kv_tile_q_kernel<<<gq, 512, KQ_SMEM, stream>>>(reinterpret_cast<const uint8_t*>(kc.data_ptr()),
          reinterpret_cast<const uint8_t*>(vc.data_ptr()), pt.data_ptr<int>(), seq.data_ptr<int>(), (int)B, ntile,
          max_pages, (int)page, (int)window, (int)Spad, klin.data_ptr<uint8_t>(), vtlin.data_ptr<uint8_t>());
      return;
    }
    const int grid = nwork < 2 * nsm ? nwork : 2 * nsm;
    kv_tile_p_kernel<<<grid, 256, 0, stream>>>(reinterpret_cast<const uint8_t*>(kc.data_ptr()),
        reinterpret_cast<const uint8_t*>(vc.data_ptr()), pt.data_ptr<int>(), seq.data_ptr<int>(), (int)B, ntile,
        max_pages, (int)page, (int)window, (int)Spad, klin.data_ptr<uint8_t>(), vtlin.data_ptr<uint8_t>());
  } else {
    dim3 grid((unsigned)((L + ABN - 1) / ABN + 2), (unsigned)(B * 2));
    launch_pdl(kv_tile_kernel<1>, grid, dim3(128), 0, stream, reinterpret_cast<const uint8_t*>(kc.data_ptr()),
        reinterpret_cast<const uint8_t*>(vc.data_ptr()), (const int*)pt.data_ptr<int>(), (const int*)seq.data_ptr<int>(), (int)L, max_pages,
        (int)page, (int)window, (int)Spad, klin.data_ptr<uint8_t>(), vtlin.data_ptr<uint8_t>());
  }
}
void attn_forward(torch::Tensor q8, torch::Tensor klin, torch::Tensor vtlin, torch::Tensor seq, torch::Tensor qkv,
                  torch::Tensor kscale, torch::Tensor vscale, torch::Tensor out, torch::Tensor po, torch::Tensor plse,
                  int64_t B, int64_t L, int64_t Rpad, int64_t Spad, int64_t window, int64_t nsplit, double scale) {
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (!g_attn_init) {
    cudaFuncSetAttribute(attn_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, ASMEM);
    g_attn_init = true;
  }
  AttnArgs a;
  a.q8 = q8.data_ptr<uint8_t>(); a.klin = klin.data_ptr<uint8_t>(); a.vtlin = vtlin.data_ptr<uint8_t>();
  a.seq = seq.data_ptr<int>(); a.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  a.kscale = kscale.data_ptr<float>(); a.vscale = vscale.data_ptr<float>();
  a.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  a.po = nsplit > 1 ? po.data_ptr<float>() : nullptr; a.plse = nsplit > 1 ? plse.data_ptr<float>() : nullptr;
  a.B = (int)B; a.L = (int)L; a.Rpad = (int)Rpad; a.Spad = (int)Spad; a.window = (int)window; a.nsplit = (int)nsplit;
  a.n_rb = (int)((L + PPR - 1) / PPR); a.scale = (float)scale;
  const int grid = a.n_rb * (int)B * 2 * (int)nsplit;
  launch_pdl(attn_kernel, dim3(grid), dim3(128 * (NCW + 1)), (size_t)ASMEM, stream, a);
}
"""

_ATT_CPP = r"""
void kv_tiles(torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq, torch::Tensor klin,
              torch::Tensor vtlin, int64_t B, int64_t L, int64_t Spad, int64_t S_max, int64_t page, int64_t window,
              int64_t mode);
void attn_forward(torch::Tensor q8, torch::Tensor klin, torch::Tensor vtlin, torch::Tensor seq, torch::Tensor qkv,
                  torch::Tensor kscale, torch::Tensor vscale, torch::Tensor out, torch::Tensor po, torch::Tensor plse,
                  int64_t B, int64_t L, int64_t Rpad, int64_t Spad, int64_t window, int64_t nsplit, double scale);
"""

def _wg_e4m3_f16_n128():
    nreg = 32
    dl = ",".join(f"%{i}" for i in range(nreg))
    outs = ", ".join(f'"+r"(d[{i}])' for i in range(nreg))
    return ("__device__ __forceinline__ void wgmma_e4m3_f16_n128(uint32_t* d, const uint32_t* a, uint64_t desc, int scale_d) {\n"
            '  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %' + str(nreg + 5) + ', 0;\\n"\n'
            '    "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 {' + dl + '}, {%' + str(nreg) + ',%' + str(nreg + 1) +
            ',%' + str(nreg + 2) + ',%' + str(nreg + 3) + '}, %' + str(nreg + 4) + ', p, 1, 1;\\n}\\n"\n'
            "    : " + outs + "\n"
            '    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));\n}\n')


def _wg_e4m3_f16_n128_ss():
    nreg = 32
    nl = chr(92) + "n"
    dl = ",".join(f"%{i}" for i in range(nreg))
    outs = ", ".join(f'"+r"(d[{i}])' for i in range(nreg))
    return ("__device__ __forceinline__ void wgmma_e4m3_f16_n128_ss(uint32_t* d, uint64_t da, uint64_t db, int scale_d) {" + chr(10) +
            '  asm volatile("{' + nl + '.reg .pred p;' + nl + 'setp.ne.b32 p, %' + str(nreg + 2) + ', 0;' + nl + '"' + chr(10) +
            '    "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 {' + dl + '}, %' + str(nreg) + ', %' + str(nreg + 1) +
            ', p, 1, 1;' + nl + '}' + nl + '"' + chr(10) +
            "    : " + outs + chr(10) +
            '    : "l"(da), "l"(db), "r"(scale_d));' + chr(10) + "}" + chr(10))


def _wg_e4m3_n72():
    nreg = 36
    dl = ",".join(f"%{i}" for i in range(nreg))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nreg))
    return ("__device__ __forceinline__ void wgmma_e4m3_n72(float* d, const uint32_t* a, uint64_t desc) {\n"
            '  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, 1, 0;\\n"\n'
            '    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {' + dl + '}, {%' + str(nreg) + ',%' + str(nreg + 1) +
            ',%' + str(nreg + 2) + ',%' + str(nreg + 3) + '}, %' + str(nreg + 4) + ', p, 1, 1;\\n}\\n"\n'
            "    : " + outs + "\n"
            '    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));\n}\n')


_ATT_EXT = None


def _att_ext():
    global _ATT_EXT
    if _ATT_EXT is None:
        wg = _wg_e4m3_f16_n128() + _wg_e4m3_f16_n128_ss() + _wg_e4m3_n72()
        src = _ATT_CUDA.replace("@@WGMMA@@", wg)
        _ATT_EXT = load_inline(name="okc_prefill_attn_m7s", cpp_sources=_ATT_CPP, cuda_sources=src,
                           functions=["kv_tiles", "attn_forward"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"],
                           verbose=False)
    return _ATT_EXT


def _wg_e4m3_rs64():
    # m64n64k32 e4m3 RS, always accumulate
    nreg = 32
    dl = ",".join(f"%{i}" for i in range(nreg))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nreg))
    return ("__device__ __forceinline__ void wgmma_e4m3_n64(float* d, const uint32_t* a, uint64_t desc) {\n"
            f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, 1, 0;\\n"\n'
            f'    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {{{dl}}}, {{%{nreg},%{nreg + 1},%{nreg + 2},%{nreg + 3}}}, %{nreg + 4}, p, 1, 1;\\n}}\\n"\n'
            f"    : {outs}\n"
            '    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));\n}\n')


# ======================================================================================================================
# CUDA: prefill attention (wgmma), sliding-window layers (window-mask-optimized build of the same kernels)
def _wg_e4m3_sw(n, name):
    nreg = n // 2
    dl = ",".join(f"%{i}" for i in range(nreg))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nreg))
    return (f"__device__ __forceinline__ void {name}(float* d, const uint32_t* a, uint64_t desc, int scale_d) {{\n"
            f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nreg + 5}, 0;\\n"\n'
            f'    "wgmma.mma_async.sync.aligned.m64n{n}k32.f32.e4m3.e4m3 {{{dl}}}, {{%{nreg},%{nreg + 1},%{nreg + 2},%{nreg + 3}}}, %{nreg + 4}, p, 1, 1;\\n}}\\n"\n'
            f"    : {outs}\n"
            '    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));\n}\n')


_ATS_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>

// Prefill attention v10: FP8 Q.K^T (f16 accumulators) and FP8 P.V on wgmma, exp-unit-free softmax (f16 codes). Per call, each request's keys are linearized into 128-key tiles
// per (b, kv-head): K tile [128 keys][64 B] (64B swizzle) and V^T tile [64 dims][128 B] (128B swizzle) whose key order
// inside every 32-key chunk is permuted (slot s holds key SIGMA[s]) so that each consumer thread's softmax output packs
// straight into its FP8 A fragment. Cached-prefix tiles are built on a side stream (they do not depend on this call's
// projection); tiles holding new keys are built after the cache store.

#define NCW 3
#define PPR (8 * NCW)
#define ABN 128
#define ASTAGES 4
#define KT_BYTES (ABN * 64)
#define VT_BYTES (64 * ABN)
#define VT_OFF 0
#define ONES_OFF VT_BYTES
#define KT_OFF (VT_BYTES + 1024)
#define AST_BYTES (KT_OFF + KT_BYTES)
#define QS_OFF (ASTAGES * AST_BYTES + 1024)
#define GS_OFF (QS_OFF + NCW * 4096)
#define ASMEM (GS_OFF + PPR * 1024 + 1024)

__constant__ int c_sigma[32] = {0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15,
                                16, 17, 24, 25, 18, 19, 26, 27, 20, 21, 28, 29, 22, 23, 30, 31};

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_u32(b)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}\n"
               :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void fence_mbar_init() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
template <typename... KArgs, typename... Args>
static void launch_pdl(void (*kern)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = smem; cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, kern, args...);
}
template <int R> __device__ __forceinline__ void setmaxnreg_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(R)); }
template <int R> __device__ __forceinline__ void setmaxnreg_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(R)); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void pp_sync(int id) { asm volatile("bar.sync %0, 256;" :: "r"(id) : "memory"); }
__device__ __forceinline__ void pp_arrive(int id) { asm volatile("bar.arrive %0, 256;" :: "r"(id) : "memory"); }
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel)); return d;
}
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }

// K tile: FP8 K-major rows of 64 B, 64B swizzle (8-row groups 512 B apart)
__device__ __forceinline__ uint64_t desc_k(uint32_t addr) {
  uint64_t d = 0;
  d |= (uint64_t)((addr & 0x3FFFFu) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(512 >> 4) << 32;
  d |= (uint64_t)2 << 62;
  return d;
}
// V^T tile: FP8 K-major rows of 128 B (one dim, 128 keys), 128B swizzle (8-row groups 1024 B apart)
__device__ __forceinline__ uint64_t desc_vt(uint32_t addr) {
  uint64_t d = 0;
  d |= (uint64_t)((addr & 0x3FFFFu) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}

@@WGMMA@@

// two fp32 -> e4m3x2 (lo byte = a)
__device__ __forceinline__ uint32_t e4m3x2(float a, float b) {
  unsigned short r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(b), "f"(a));
  return (uint32_t)r;
}
__device__ __forceinline__ uint32_t pack4(float a, float b, float c, float d) { return e4m3x2(a, b) | (e4m3x2(c, d) << 16); }

// ---------------------------------------------------------------------------------------------------------------------
// tile builder: one CTA per (128-key tile, b * 2 + h); 128 threads. MODE 0 = prefix tiles (all keys cached, < seq - klo);
// MODE 1 = tail tiles (those holding new keys, or past the end: zero fill), run after the cache store.
template <int MODE>
__global__ void __launch_bounds__(128) kv_tile_kernel(const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
    const int* __restrict__ pt, const int* __restrict__ seq, int L, int max_pages, int page, int window, int spad,
    uint8_t* __restrict__ klin, uint8_t* __restrict__ vtlin) {
  __shared__ __align__(16) uint8_t vs[128][80];
  if (MODE == 1) pdl_trigger();
  const int bh = blockIdx.y, b = bh >> 1, h = bh & 1;
  const int sb = seq[b];
  const int klo = window ? max(0, sb - window + 1) : 0;
  const int npre = sb - klo, n = sb + L - klo;
  int tile;
  if (MODE == 0) {
    tile = blockIdx.x;
    if ((tile + 1) * ABN > npre) return;  // not fully cached: the tail pass builds it
  } else {
    tile = npre / ABN + blockIdx.x;
    if (tile * ABN >= ((n + ABN - 1) & ~(ABN - 1))) return;
  }
  const int t = threadIdx.x;
  const int kk = tile * ABN + t;
  uint4 kr[4], vr[4];
  if (kk < n) {
    const int kp = klo + kk;
    const long long row = (long long)pt[(long long)b * max_pages + kp / page] * page + kp % page;
    const uint4* ks = reinterpret_cast<const uint4*>(kc + row * 128 + h * 64);
    const uint4* vsrc = reinterpret_cast<const uint4*>(vc + row * 128 + h * 64);
    if (MODE == 1) pdl_wait();  // the new keys' cache rows (cache store)
#pragma unroll
    for (int c = 0; c < 4; ++c) { kr[c] = ks[c]; vr[c] = vsrc[c]; }
  } else {
    if (MODE == 1) pdl_wait();  // zero-fill rows: order the tile writes after the previous kernel too
#pragma unroll
    for (int c = 0; c < 4; ++c) { kr[c] = make_uint4(0u, 0u, 0u, 0u); vr[c] = kr[c]; }
  }
  uint8_t* kd = klin + ((long long)bh * spad + kk) * 64;
  const int sw4 = (t >> 1) & 3;
#pragma unroll
  for (int c = 0; c < 4; ++c) *reinterpret_cast<uint4*>(kd + ((c ^ sw4) << 4)) = kr[c];
#pragma unroll
  for (int c = 0; c < 4; ++c) *reinterpret_cast<uint4*>(&vs[t][c * 16]) = vr[c];
  __syncthreads();
  // V^T: thread t owns dims 4 dg .. 4 dg + 3 (dg = t & 15) and slots 16 sg .. 16 sg + 15 (sg = t >> 4); one word per slot
  // (4 dims of its key), 4x4 byte transposes -> 4 16-byte chunks (one per dim)
  const int dg = t & 15, sg = t >> 4;
  uint32_t w[16];
#pragma unroll
  for (int m = 0; m < 16; ++m) {
    const int sl = 16 * sg + m;
    const int key = (sl & ~31) + c_sigma[sl & 31];
    w[m] = *reinterpret_cast<const uint32_t*>(&vs[key][4 * dg]);
  }
  uint32_t o[4][4];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    uint32_t t0, t1, t2, t3;
    asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(t0) : "r"(w[4 * q]), "r"(w[4 * q + 1]));
    asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(t1) : "r"(w[4 * q + 2]), "r"(w[4 * q + 3]));
    asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(t2) : "r"(w[4 * q]), "r"(w[4 * q + 1]));
    asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(t3) : "r"(w[4 * q + 2]), "r"(w[4 * q + 3]));
    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(o[0][q]) : "r"(t0), "r"(t1));
    asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(o[1][q]) : "r"(t0), "r"(t1));
    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(o[2][q]) : "r"(t2), "r"(t3));
    asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(o[3][q]) : "r"(t2), "r"(t3));
  }
  uint8_t* vtb = vtlin + ((long long)bh * spad + (long long)tile * ABN) * 64;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int d = 4 * dg + i;
    *reinterpret_cast<uint4*>(vtb + d * 128 + ((sg ^ (d & 7)) << 4)) = make_uint4(o[i][0], o[i][1], o[i][2], o[i][3]);
  }
}

struct AttnArgs {
  const uint8_t* q8;    // [B][2][Rpad][64] e4m3
  const uint8_t* klin;  // [B][2][Spad][64] e4m3 (64B-swizzled rows)
  const uint8_t* vtlin; // [B][2][Spad/128][64][128] e4m3 (V^T tiles, 128B swizzle, sigma-permuted keys)
  const int* seq;
  const __nv_bfloat16* qkv;
  const float* kscale;
  const float* vscale;
  __nv_bfloat16* out;
  float* po;
  float* plse;
  int B, L, Rpad, Spad, window, nsplit, n_rb;
  float scale;
};

// Softmax without the exp unit (as our decode kernels): with a per-row reference r (a multiple of 1/8, an upper bound of
// the running max up to +3.5), c = 8 * scale * s + (1120 - 8 r) in f16 lies in [1024, 1152) for x = s*scale - r in
// [-12, 3.5]; the low byte of c's f16 bits, read as E4M3, is 2^floor(x+5) * (1 + frac) ~ 2^(x + 5). Codes below 1024 clamp
// to 0. Row sums come from the tensor core (a row of ones under V^T), so no per-score max/sum/exp instructions remain.
#define NEGR (-1.0e30f)

// P.V with the ones group: m64n72k32 (V^T rows 0-63 + 8 rows of ones)
__device__ __forceinline__ void pv72(float* O, const uint32_t (&P)[4][4], uint32_t va) {
#pragma unroll
  for (int t = 0; t < 4; ++t) wgmma_e4m3_n72(O, P[t], desc_vt(va + t * 32));
}

// returns true when this warp took the slow path (references moved: O and l must be rescaled by al_lo / al_hi)
__device__ __forceinline__ void codes_softmax(uint32_t* S16, uint32_t (&P)[4][4], float& r_lo, float& r_hi, float& al_lo,
                                              float& al_hi, float scale, bool need, int kp0, int qp0, int qp1, int W,
                                              int c) {
  if (need) {
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      uint32_t mlo = 0u, mhi = 0u;
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int kp = kp0 + 8 * i + 2 * c + e;
        const bool v0 = kp <= qp0 && (!W || kp > qp0 - W);
        const bool v1 = kp <= qp1 && (!W || kp > qp1 - W);
        mlo |= v0 ? (0xFFFFu << (16 * e)) : 0u;
        mhi |= v1 ? (0xFFFFu << (16 * e)) : 0u;
      }
      S16[2 * i] = (S16[2 * i] & mlo) | (0xFC00FC00u & ~mlo);
      S16[2 * i + 1] = (S16[2 * i + 1] & mhi) | (0xFC00FC00u & ~mhi);
    }
  }
  const __half2 k2 = __float2half2_rn(8.f * scale);
  uint32_t cw[32];
  {
    const __half2 clo = __float2half2_rn(r_lo == NEGR ? 1080.f : 1120.f - 8.f * r_lo);
    const __half2 chi = __float2half2_rn(r_hi == NEGR ? 1080.f : 1120.f - 8.f * r_hi);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const __half2 a = __hfma2(*reinterpret_cast<const __half2*>(&S16[2 * i]), k2, clo);
      const __half2 b = __hfma2(*reinterpret_cast<const __half2*>(&S16[2 * i + 1]), k2, chi);
      cw[2 * i] = *reinterpret_cast<const uint32_t*>(&a);
      cw[2 * i + 1] = *reinterpret_cast<const uint32_t*>(&b);
    }
  }
  __half2 mxl = *reinterpret_cast<const __half2*>(&cw[0]), mxh = *reinterpret_cast<const __half2*>(&cw[1]);
#pragma unroll
  for (int i = 1; i < 16; ++i) {
    mxl = __hmax2(mxl, *reinterpret_cast<const __half2*>(&cw[2 * i]));
    mxh = __hmax2(mxh, *reinterpret_cast<const __half2*>(&cw[2 * i + 1]));
  }
  const bool over = (r_lo == NEGR) || (r_hi == NEGR) || (fmaxf(__low2float(mxl), __high2float(mxl)) > 1148.f) ||
                    (fmaxf(__low2float(mxh), __high2float(mxh)) > 1148.f);
  al_lo = 1.f; al_hi = 1.f;
  if (__any_sync(0xffffffffu, over)) {
    __half2 sl = *reinterpret_cast<const __half2*>(&S16[0]), sh = *reinterpret_cast<const __half2*>(&S16[1]);
#pragma unroll
    for (int i = 1; i < 16; ++i) {
      sl = __hmax2(sl, *reinterpret_cast<const __half2*>(&S16[2 * i]));
      sh = __hmax2(sh, *reinterpret_cast<const __half2*>(&S16[2 * i + 1]));
    }
    float lm_lo = fmaxf(__low2float(sl), __high2float(sl)), lm_hi = fmaxf(__low2float(sh), __high2float(sh));
    lm_lo = fmaxf(lm_lo, __shfl_xor_sync(0xffffffffu, lm_lo, 1));
    lm_lo = fmaxf(lm_lo, __shfl_xor_sync(0xffffffffu, lm_lo, 2));
    lm_hi = fmaxf(lm_hi, __shfl_xor_sync(0xffffffffu, lm_hi, 1));
    lm_hi = fmaxf(lm_hi, __shfl_xor_sync(0xffffffffu, lm_hi, 2));
    const float nr_lo = (lm_lo < -1e30f) ? r_lo : fmaxf(r_lo, ceilf(lm_lo * scale * 8.f) * 0.125f);
    const float nr_hi = (lm_hi < -1e30f) ? r_hi : fmaxf(r_hi, ceilf(lm_hi * scale * 8.f) * 0.125f);
    al_lo = ex2(r_lo - nr_lo);  // NEGR - finite -> 0 (accumulators are zero then)
    al_hi = ex2(r_hi - nr_hi);
    r_lo = nr_lo; r_hi = nr_hi;
    const __half2 clo = __float2half2_rn(r_lo == NEGR ? 1080.f : 1120.f - 8.f * r_lo);
    const __half2 chi = __float2half2_rn(r_hi == NEGR ? 1080.f : 1120.f - 8.f * r_hi);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const __half2 a = __hfma2(*reinterpret_cast<const __half2*>(&S16[2 * i]), k2, clo);
      const __half2 b = __hfma2(*reinterpret_cast<const __half2*>(&S16[2 * i + 1]), k2, chi);
      cw[2 * i] = *reinterpret_cast<const uint32_t*>(&a);
      cw[2 * i + 1] = *reinterpret_cast<const uint32_t*>(&b);
    }
  }
  const __half2 cmin = __float2half2_rn(1024.f);
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const __half2 v = __hmax2(*reinterpret_cast<const __half2*>(&cw[i]), cmin);
    cw[i] = *reinterpret_cast<const uint32_t*>(&v);
  }
  // FP8 A fragments (keys sigma-permuted in V^T): chunk t = n-tiles 4t..4t+3
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    P[t][0] = prmt(cw[2 * (4 * t)], cw[2 * (4 * t + 1)], 0x6420u);
    P[t][1] = prmt(cw[2 * (4 * t) + 1], cw[2 * (4 * t + 1) + 1], 0x6420u);
    P[t][2] = prmt(cw[2 * (4 * t + 2)], cw[2 * (4 * t + 3)], 0x6420u);
    P[t][3] = prmt(cw[2 * (4 * t + 2) + 1], cw[2 * (4 * t + 3) + 1], 0x6420u);
  }
}

// codes softmax computed in place (S16 holds the f16 scores on entry and the f16 codes on exit), so no second 32-register
// array is live: the slow path re-references from the code maxima (codes are exact integers in [1024, 2048) here:
// c = 8 x + 1120 for x = s*scale - r_eff) and shifts the codes by the integer 8 (nr - r_eff).
__device__ __forceinline__ void codes_softmax2(uint32_t* S16, float& r_lo, float& r_hi, float& al_lo, float& al_hi,
                                               float scale, bool need, int kp0, int qp0, int qp1, int W, int c) {
  if (need) {
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      uint32_t mlo = 0u, mhi = 0u;
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int kp = kp0 + 8 * i + 2 * c + e;
        const bool v0 = kp <= qp0 && (!W || kp > qp0 - W);
        const bool v1 = kp <= qp1 && (!W || kp > qp1 - W);
        mlo |= v0 ? (0xFFFFu << (16 * e)) : 0u;
        mhi |= v1 ? (0xFFFFu << (16 * e)) : 0u;
      }
      S16[2 * i] = (S16[2 * i] & mlo) | (0xFC00FC00u & ~mlo);
      S16[2 * i + 1] = (S16[2 * i + 1] & mhi) | (0xFC00FC00u & ~mhi);
    }
  }
  const __half2 k2 = __float2half2_rn(8.f * scale);
  const float re_lo = r_lo == NEGR ? 5.f : r_lo, re_hi = r_hi == NEGR ? 5.f : r_hi;
  {
    const __half2 clo = __float2half2_rn(1120.f - 8.f * re_lo);
    const __half2 chi = __float2half2_rn(1120.f - 8.f * re_hi);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const __half2 a = __hfma2(*reinterpret_cast<const __half2*>(&S16[2 * i]), k2, clo);
      const __half2 b = __hfma2(*reinterpret_cast<const __half2*>(&S16[2 * i + 1]), k2, chi);
      S16[2 * i] = *reinterpret_cast<const uint32_t*>(&a);
      S16[2 * i + 1] = *reinterpret_cast<const uint32_t*>(&b);
    }
  }
  __half2 mxl = *reinterpret_cast<const __half2*>(&S16[0]), mxh = *reinterpret_cast<const __half2*>(&S16[1]);
#pragma unroll
  for (int i = 1; i < 16; ++i) {
    mxl = __hmax2(mxl, *reinterpret_cast<const __half2*>(&S16[2 * i]));
    mxh = __hmax2(mxh, *reinterpret_cast<const __half2*>(&S16[2 * i + 1]));
  }
  float lm_lo = fmaxf(__low2float(mxl), __high2float(mxl)), lm_hi = fmaxf(__low2float(mxh), __high2float(mxh));
  const bool over = (r_lo == NEGR) || (r_hi == NEGR) || (lm_lo > 1148.f) || (lm_hi > 1148.f);
  al_lo = 1.f; al_hi = 1.f;
  if (__any_sync(0xffffffffu, over)) {
    lm_lo = fmaxf(lm_lo, __shfl_xor_sync(0xffffffffu, lm_lo, 1));
    lm_lo = fmaxf(lm_lo, __shfl_xor_sync(0xffffffffu, lm_lo, 2));
    lm_hi = fmaxf(lm_hi, __shfl_xor_sync(0xffffffffu, lm_hi, 1));
    lm_hi = fmaxf(lm_hi, __shfl_xor_sync(0xffffffffu, lm_hi, 2));
    // a row with no unmasked score so far keeps its reference (its codes are -inf)
    const float nr_lo = (lm_lo < 0.f) ? r_lo : fmaxf(r_lo, re_lo + ceilf(lm_lo - 1120.f) * 0.125f);
    const float nr_hi = (lm_hi < 0.f) ? r_hi : fmaxf(r_hi, re_hi + ceilf(lm_hi - 1120.f) * 0.125f);
    al_lo = ex2(r_lo - nr_lo);  // NEGR - finite -> 0 (accumulators are zero then)
    al_hi = ex2(r_hi - nr_hi);
    const float ne_lo = nr_lo == NEGR ? 5.f : nr_lo, ne_hi = nr_hi == NEGR ? 5.f : nr_hi;
    const __half2 slo = __float2half2_rn(8.f * (re_lo - ne_lo)), shi = __float2half2_rn(8.f * (re_hi - ne_hi));
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const __half2 a = __hadd2(*reinterpret_cast<const __half2*>(&S16[2 * i]), slo);
      const __half2 b = __hadd2(*reinterpret_cast<const __half2*>(&S16[2 * i + 1]), shi);
      S16[2 * i] = *reinterpret_cast<const uint32_t*>(&a);
      S16[2 * i + 1] = *reinterpret_cast<const uint32_t*>(&b);
    }
    r_lo = nr_lo; r_hi = nr_hi;
  }
}
// clamp the codes to >= 1024 and pack their low bytes (E4M3 ~ 2^(x+5)) into the FP8 A fragments (keys sigma-permuted)
__device__ __forceinline__ void pack_p(uint32_t* cw, uint32_t (&P)[4][4]) {
  const __half2 cmin = __float2half2_rn(1024.f);
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const __half2 v = __hmax2(*reinterpret_cast<const __half2*>(&cw[i]), cmin);
    cw[i] = *reinterpret_cast<const uint32_t*>(&v);
  }
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    P[t][0] = prmt(cw[2 * (4 * t)], cw[2 * (4 * t + 1)], 0x6420u);
    P[t][1] = prmt(cw[2 * (4 * t) + 1], cw[2 * (4 * t + 1) + 1], 0x6420u);
    P[t][2] = prmt(cw[2 * (4 * t + 2)], cw[2 * (4 * t + 3)], 0x6420u);
    P[t][3] = prmt(cw[2 * (4 * t + 2) + 1], cw[2 * (4 * t + 3) + 1], 0x6420u);
  }
}

// x1: masks from half2 compares: row lo valid iff 8i+e <= dlo (causal) and 8i+e > dlo - W (window); row hi: dlo + 1
template <bool MC, bool MW>
__device__ __forceinline__ void mask_scores(uint32_t* S16, int dlo, int W) {
  const __half2 Dlo = __float2half2_rn((float)min(max(dlo, -1), 127));
  const __half2 Dhi = __float2half2_rn((float)min(max(dlo + 1, -1), 127));
  const __half2 Elo = __float2half2_rn((float)min(max(dlo - W, -1), 127));
  const __half2 Ehi = __float2half2_rn((float)min(max(dlo + 1 - W, -1), 127));
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const __half2 idx = __floats2half2_rn((float)(8 * i), (float)(8 * i + 1));
    uint32_t mlo = 0xFFFFFFFFu, mhi = 0xFFFFFFFFu;
    if (MC) { mlo = __hle2_mask(idx, Dlo); mhi = __hle2_mask(idx, Dhi); }
    if (MW) { mlo &= __hgt2_mask(idx, Elo); mhi &= __hgt2_mask(idx, Ehi); }
    S16[2 * i] = (S16[2 * i] & mlo) | (0xFC00FC00u & ~mlo);
    S16[2 * i + 1] = (S16[2 * i + 1] & mhi) | (0xFC00FC00u & ~mhi);
  }
}
// x1: codes in place with the per-row constants c2 = (1120 - 8 re_lo, 1120 - 8 re_hi) kept across steps; fin = both
// references finite; resc (warp-uniform) = references moved this step (O and l must be rescaled by al_lo / al_hi)
__device__ __forceinline__ void codes_softmax3(uint32_t* S16, float& r_lo, float& r_hi, __half2& c2, bool& fin,
                                               float& al_lo, float& al_hi, bool& resc, const __half2 k2) {
  const __half2 clo = __low2half2(c2), chi = __high2half2(c2);
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const __half2 a = __hfma2(*reinterpret_cast<const __half2*>(&S16[2 * i]), k2, clo);
    const __half2 b = __hfma2(*reinterpret_cast<const __half2*>(&S16[2 * i + 1]), k2, chi);
    S16[2 * i] = *reinterpret_cast<const uint32_t*>(&a);
    S16[2 * i + 1] = *reinterpret_cast<const uint32_t*>(&b);
  }
  __half2 mxl = *reinterpret_cast<const __half2*>(&S16[0]), mxh = *reinterpret_cast<const __half2*>(&S16[1]);
#pragma unroll
  for (int i = 1; i < 16; ++i) {
    mxl = __hmax2(mxl, *reinterpret_cast<const __half2*>(&S16[2 * i]));
    mxh = __hmax2(mxh, *reinterpret_cast<const __half2*>(&S16[2 * i + 1]));
  }
  const bool over = !fin || !__hble2(__hmax2(mxl, mxh), __float2half2_rn(1148.f));
  resc = false;
  if (__any_sync(0xffffffffu, over)) {
    resc = true;
    float lm_lo = fmaxf(__low2float(mxl), __high2float(mxl)), lm_hi = fmaxf(__low2float(mxh), __high2float(mxh));
    lm_lo = fmaxf(lm_lo, __shfl_xor_sync(0xffffffffu, lm_lo, 1));
    lm_lo = fmaxf(lm_lo, __shfl_xor_sync(0xffffffffu, lm_lo, 2));
    lm_hi = fmaxf(lm_hi, __shfl_xor_sync(0xffffffffu, lm_hi, 1));
    lm_hi = fmaxf(lm_hi, __shfl_xor_sync(0xffffffffu, lm_hi, 2));
    const float re_lo = r_lo == NEGR ? 5.f : r_lo, re_hi = r_hi == NEGR ? 5.f : r_hi;
    // a row with no unmasked score so far keeps its reference (its codes are -inf)
    const float nr_lo = (lm_lo < 0.f) ? r_lo : fmaxf(r_lo, re_lo + ceilf(lm_lo - 1120.f) * 0.125f);
    const float nr_hi = (lm_hi < 0.f) ? r_hi : fmaxf(r_hi, re_hi + ceilf(lm_hi - 1120.f) * 0.125f);
    al_lo = ex2(r_lo - nr_lo);  // NEGR - finite -> 0 (accumulators are zero then)
    al_hi = ex2(r_hi - nr_hi);
    const float ne_lo = nr_lo == NEGR ? 5.f : nr_lo, ne_hi = nr_hi == NEGR ? 5.f : nr_hi;
    const __half2 slo = __float2half2_rn(8.f * (re_lo - ne_lo)), shi = __float2half2_rn(8.f * (re_hi - ne_hi));
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const __half2 a = __hadd2(*reinterpret_cast<const __half2*>(&S16[2 * i]), slo);
      const __half2 b = __hadd2(*reinterpret_cast<const __half2*>(&S16[2 * i + 1]), shi);
      S16[2 * i] = *reinterpret_cast<const uint32_t*>(&a);
      S16[2 * i + 1] = *reinterpret_cast<const uint32_t*>(&b);
    }
    r_lo = nr_lo; r_hi = nr_hi;
    c2 = __floats2half2_rn(1120.f - 8.f * ne_lo, 1120.f - 8.f * ne_hi);
    fin = (r_lo != NEGR) && (r_hi != NEGR);
  }
}
// P.V with precomputed descriptor words (k-chunk t at +32 B = +2 in the address field)
__device__ __forceinline__ void pv72d(float* O, const uint32_t (&P)[4][4], uint32_t dlo, uint32_t dhi) {
#pragma unroll
  for (int t = 0; t < 4; ++t) wgmma_e4m3_n72(O, P[t], ((uint64_t)dhi << 32) | (uint64_t)(dlo + 2u * t));
}

__global__ void __launch_bounds__(128 * (NCW + 1), 1) attn_kernel(const AttnArgs args) {
  extern __shared__ uint8_t smem_raw[];
  pdl_trigger();
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~(uintptr_t)1023);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + ASTAGES * AST_BYTES);
  uint64_t* empty = full + ASTAGES;
  const int tid = threadIdx.x, wg = tid >> 7;
  int idx = blockIdx.x;
  const int sp = idx % args.nsplit; idx /= args.nsplit;
  const int bh = idx % (args.B * 2);
  const int rb = args.n_rb - 1 - idx / (args.B * 2);
  const int b = bh >> 1;
  const int L = args.L;
  const int sb = args.seq[b];
  const int i_min = PPR * rb, i_max = min(PPR * rb + PPR - 1, L - 1);
  const int W = args.window;
  const int klo = W ? max(0, sb - W + 1) : 0;
  const int kbase = W ? max(0, sb + i_min - W + 1) : 0;
  const int t_lo = (kbase - klo) & ~(ABN - 1);
  const int kp_hi = sb + i_max + 1;
  const int nblk = (kp_hi - klo - t_lo + ABN - 1) / ABN;
  const int chunk = (nblk + args.nsplit - 1) / args.nsplit;
  const int blk0 = sp * chunk, blk1 = min(nblk, blk0 + chunk);
  if (tid == 0) {
    for (int s = 0; s < ASTAGES; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], NCW); }
    mbar_init(full + 2 * ASTAGES, 1);  // output-gate rows
    fence_mbar_init();
  }
  // the 8 rows of ones under each stage's V^T tile (E4M3 1.0 = 0x38); never touched by the bulk copies
  for (int i = tid; i < ASTAGES * 256; i += 128 * (NCW + 1))
    reinterpret_cast<uint32_t*>(smem + (i >> 8) * AST_BYTES + ONES_OFF)[i & 255] = 0x38383838u;
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  pdl_wait();  // q8 and the K / V^T tiles (previous kernels)
  const long long row0 = (long long)bh * args.Spad + t_lo;
  if (wg == 0) {
    setmaxnreg_dec<24>();
    if (tid == 0) {
      int si = 0; uint32_t pi = 0;
      for (int j = blk0; j < blk1; ++j) {
        mbar_wait(&empty[si], pi ^ 1);
        mbar_expect_tx(&full[si], KT_BYTES + VT_BYTES);
        uint8_t* st = smem + si * AST_BYTES;
        bulk_g2s(st + KT_OFF, args.klin + (row0 + (long long)j * ABN) * 64, KT_BYTES, &full[si]);
        bulk_g2s(st + VT_OFF, args.vtlin + (row0 + (long long)j * ABN) * 64, VT_BYTES, &full[si]);
        if (++si == ASTAGES) { si = 0; pi ^= 1; }
      }
      if (args.nsplit == 1) {  // the epilogue's output-gate rows, long before it needs them
        uint64_t* gb = full + 2 * ASTAGES;
        const int npos = min(PPR, L - i_min);
        mbar_expect_tx(gb, (uint32_t)npos * 1024u);
        for (int i = 0; i < npos; ++i)
          bulk_g2s(smem + GS_OFF + i * 1024, args.qkv + ((long long)b * L + i_min + i) * 2304 + 1280 + (bh & 1) * 512, 1024, gb);
      }
    }
    return;
  }
  setmaxnreg_inc<160>();
  const int cw = wg - 1, ctid = tid & 127, q = ctid >> 5, lane = ctid & 31, g = lane >> 2, c = lane & 3;
  const uint8_t* qb = args.q8 + ((long long)bh * args.Rpad + 64 * NCW * rb + 64 * cw + 16 * q) * 64;
  // this warpgroup's 64 Q rows -> smem in the K-tile layout (64 B rows, 64B swizzle: chunk j of row r at j ^ ((r >> 1) & 3))
  uint8_t* qs = smem + QS_OFF + cw * 4096;
  {
    const int r = ctid >> 1, h = ctid & 1;
    const uint4 v0 = *reinterpret_cast<const uint4*>(qb - (long long)16 * q * 64 + r * 64 + h * 32);
    const uint4 v1 = *reinterpret_cast<const uint4*>(qb - (long long)16 * q * 64 + r * 64 + h * 32 + 16);
    const int sw = (r >> 1) & 3;
    *reinterpret_cast<uint4*>(qs + r * 64 + (((2 * h) ^ sw) << 4)) = v0;
    *reinterpret_cast<uint4*>(qs + r * 64 + (((2 * h + 1) ^ sw) << 4)) = v1;
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("bar.sync %0, 128;" :: "r"(4 + cw) : "memory");
  const uint32_t qsa = smem_u32(qs);
  const float scale = args.scale * args.kscale[0];
  const int i0 = PPR * rb + 8 * cw + 2 * q;
  const int pp_next = 8 + (cw + 1) % NCW;
  const int qp0 = sb + i0, qp1 = qp0 + 1;
  float r_lo = NEGR, r_hi = NEGR, al_lo = 1.f, al_hi = 1.f;
  float O[36];
#pragma unroll
  for (int i = 0; i < 36; ++i) O[i] = 0.f;
  uint32_t S16[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) S16[i] = 0u;
  uint32_t PA0[4][4], PA1[4][4];
  // one P buffer: the step of block j issues Q.K^T(j) and P.V(j-1), computes block j's codes in place while P.V(j-1)
  // runs, and packs P(j) only after P.V(j-1) has retired (this keeps a consumer under ~112 registers -> 4 warpgroups)
  int stage = 0, prev = 0; uint32_t phase = 0;
  uint32_t PA[4][4];
  const uint64_t dq0 = desc_k(qsa), dq1 = desc_k(qsa + 32);
  const uint64_t dk_ = desc_k(smem_u32(smem) + KT_OFF), dv_ = desc_vt(smem_u32(smem) + VT_OFF);
  const uint32_t dk0 = (uint32_t)dk_, dkh = (uint32_t)(dk_ >> 32), dv0 = (uint32_t)dv_, dvh = (uint32_t)(dv_ >> 32);
  // mask decision per block j: causal iff j * ABN > Ac (Ac = sb + i_min - klo - t_lo - (ABN - 1)); window iff W and
  // j * ABN < Bw (Bw = sb + i_max - W + 1 - klo - t_lo)
  const int Ac_ = sb + i_min - klo - t_lo - (ABN - 1), Bw_ = sb + i_max - W + 1 - klo - t_lo;
  const int jc0_ = Ac_ < 0 ? 0 : Ac_ / ABN + 1;
  const int jw1_ = (!W || Bw_ <= 0) ? -1 : (Bw_ + ABN - 1) / ABN - 1;
#define SOFF(S) ((uint32_t)(S) * (uint32_t)(AST_BYTES >> 4))
#define Q4_QK()                                                                              \
  {                                                                                          \
    wg_fence();                                                                              \
    wgmma_e4m3_f16_n128_ss(S16, dq0, dK0_, 0);                                          \
    wgmma_e4m3_f16_n128_ss(S16, dq1, dK1_, 1);                                     \
    wg_commit();                                                                             \
  }
#define Q4_SOFT_BODY \
    if (mc || mw) {\
      const int dlo = qp0 - kp0 - 2 * c;\
      if (mc && mw) mask_scores<true, true>(S16, dlo, W);\
      else if (mc) mask_scores<true, false>(S16, dlo, W);\
      else mask_scores<false, true>(S16, dlo, W);\
    }\
    codes_softmax2(S16, r_lo, r_hi, al_lo, al_hi, scale, false, kp0, qp0, qp1, W, c);
#define Q4_SOFT_D(J, MCW)                                                            \
  {                                                                                      \
    const int kp0 = klo + t_lo + (J) * ABN;                                                  \
    const bool mc = (MCW) & 1, mw = (MCW) & 2;                                               \
    Q4_SOFT_BODY                                                                            \
  }
#define Q4_SOFT(J)                                                                           \
  {                                                                                          \
    const int kp0 = klo + t_lo + (J) * ABN;                                                  \
    const bool mc = kp0 + ABN - 1 > sb + i_min, mw = W && kp0 < sb + i_max - W + 1;         \
    if (mc || mw) {\
      const int dlo = qp0 - kp0 - 2 * c;\
      if (mc && mw) mask_scores<true, true>(S16, dlo, W);\
      else if (mc) mask_scores<true, false>(S16, dlo, W);\
      else mask_scores<false, true>(S16, dlo, W);\
    }\
    codes_softmax2(S16, r_lo, r_hi, al_lo, al_hi, scale, false, kp0, qp0, qp1, W, c);         \
  }
#define Q4_RESCALE()                                                                         \
  {                                                                                          \
    if (al_lo != 1.f || al_hi != 1.f) {                                                      \
      _Pragma("unroll") for (int i = 0; i < 9; ++i) {                                        \
        O[4 * i] *= al_lo; O[4 * i + 1] *= al_lo; O[4 * i + 2] *= al_hi; O[4 * i + 3] *= al_hi; \
      }                                                                                      \
    }                                                                                        \
  }
#define Q4_STEP(J)                                                                           \
  {                                                                                          \
    mbar_wait(&full[stage], phase);                                                          \
    const uint64_t dK0_ = ((uint64_t)dkh << 32) | (uint64_t)(dk0 + SOFF(stage));\
    const uint64_t dK1_ = dK0_ + 2u;\
    const uint64_t dV0_ = ((uint64_t)dvh << 32) | (uint64_t)(dv0 + SOFF(prev));\
    const uint64_t dV1_ = dV0_ + 2u, dV2_ = dV0_ + 4u, dV3_ = dV0_ + 6u;\
    const int mcw_ = ((J) >= jc0_ ? 1 : 0) | ((J) <= jw1_ ? 2 : 0);\
    asm volatile("" :: "l"(dK0_), "l"(dK1_), "l"(dV0_), "l"(dV1_), "l"(dV2_), "l"(dV3_), "r"(mcw_));\
    pp_sync(8 + cw);                                                                         \
    Q4_QK()                                                                                  \
    wgmma_e4m3_n72(O, PA[0], dV0_); wgmma_e4m3_n72(O, PA[1], dV1_);\
    wgmma_e4m3_n72(O, PA[2], dV2_); wgmma_e4m3_n72(O, PA[3], dV3_);\
    wg_commit();                                                                             \
    pp_arrive(pp_next);                                                                      \
    wg_wait<1>();                                                                            \
    Q4_SOFT_D(J, mcw_)                                                                        \
    wg_wait<0>();                                                                            \
    if (ctid == 0) mbar_arrive(&empty[prev]);                                                \
    Q4_RESCALE()                                                                             \
    pack_p(S16, PA);                                                                         \
    prev = stage;                                                                            \
    if (++stage == ASTAGES) { stage = 0; phase ^= 1; }                                       \
  }
  if (blk0 < blk1) {
    if (cw == NCW - 1) pp_arrive(8);
    mbar_wait(&full[stage], phase);
    pp_sync(8 + cw);
    { const uint64_t dK0_ = ((uint64_t)dkh << 32) | (uint64_t)(dk0 + SOFF(stage)); const uint64_t dK1_ = dK0_ + 2u; Q4_QK() }
    pp_arrive(pp_next);
    wg_wait<0>();
    Q4_SOFT(blk0)
    pack_p(S16, PA);
    prev = stage;
    if (++stage == ASTAGES) { stage = 0; phase ^= 1; }
    for (int j = blk0 + 1; j < blk1; ++j) Q4_STEP(j)
    pp_sync(8 + cw);
    wg_fence();
    pv72d(O, PA, dv0 + SOFF(prev), dvh);
    wg_commit();
    if (cw == 0 && NCW > 1) pp_arrive(9);
    if (NCW >= 3 && cw == 1) pp_arrive(10);
    if (NCW >= 4 && cw == 2) pp_arrive(11);
    wg_wait<0>();
    if (ctid == 0) mbar_arrive(&empty[prev]);
  }
  // row sums of the (2^5-scaled) probabilities: the ones columns 64..71 of O (any of them)
  const float l0 = O[32], l1 = O[34];
  const int head = (bh & 1) * 8 + g;
  const bool ok0 = i0 < L, ok1 = i0 + 1 < L;
  const long long tok0 = (long long)b * L + i0, tok1 = tok0 + 1;
  if (args.nsplit > 1) {
    const float inv0 = l0 > 0.f ? 1.f / l0 : 0.f, inv1 = l1 > 0.f ? 1.f / l1 : 0.f;
    const long long T = (long long)args.B * L;
    float* p0 = args.po + (((long long)sp * T + tok0) * 16 + head) * 64;
    float* p1 = args.po + (((long long)sp * T + tok1) * 16 + head) * 64;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (ok0) *reinterpret_cast<float2*>(p0 + 8 * i + 2 * c) = make_float2(O[4 * i] * inv0, O[4 * i + 1] * inv0);
      if (ok1) *reinterpret_cast<float2*>(p1 + 8 * i + 2 * c) = make_float2(O[4 * i + 2] * inv1, O[4 * i + 3] * inv1);
    }
    if (c == 0) {
      if (ok0) args.plse[((long long)sp * T + tok0) * 16 + head] = l0 > 0.f ? r_lo - 5.f + __log2f(l0) : -INFINITY;
      if (ok1) args.plse[((long long)sp * T + tok1) * 16 + head] = l1 > 0.f ? r_hi - 5.f + __log2f(l1) : -INFINITY;
    }
    return;
  }
  const float vs = args.vscale[0];
  const float f0 = vs / l0, f1 = vs / l1;
  float q0 = 0.f, q1 = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    O[4 * i] *= f0; O[4 * i + 1] *= f0; O[4 * i + 2] *= f1; O[4 * i + 3] *= f1;
    q0 += O[4 * i] * O[4 * i] + O[4 * i + 1] * O[4 * i + 1];
    q1 += O[4 * i + 2] * O[4 * i + 2] + O[4 * i + 3] * O[4 * i + 3];
  }
  q0 += __shfl_xor_sync(0xffffffffu, q0, 1);
  q0 += __shfl_xor_sync(0xffffffffu, q0, 2);
  q1 += __shfl_xor_sync(0xffffffffu, q1, 1);
  q1 += __shfl_xor_sync(0xffffffffu, q1, 2);
  const float rr0 = rsqrtf(q0 / 64.f + 1e-5f), rr1 = rsqrtf(q1 / 64.f + 1e-5f);
  mbar_wait(full + 2 * ASTAGES, 0);  // the gate rows staged by the producer
  const __nv_bfloat16* g0 = reinterpret_cast<const __nv_bfloat16*>(smem + GS_OFF + (i0 - i_min) * 1024 + g * 128);
  const __nv_bfloat16* g1 = g0 + 512;
  __nv_bfloat16* o0 = args.out + tok0 * 1024 + head * 64;
  __nv_bfloat16* o1 = args.out + tok1 * 1024 + head * 64;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int d = 8 * i + 2 * c;
    if (ok0) {
      const __nv_bfloat162 gg = *reinterpret_cast<const __nv_bfloat162*>(g0 + d);
      const float a = O[4 * i] * rr0 / (1.f + __expf(-__bfloat162float(gg.x)));
      const float bb = O[4 * i + 1] * rr0 / (1.f + __expf(-__bfloat162float(gg.y)));
      *reinterpret_cast<__nv_bfloat162*>(o0 + d) = __floats2bfloat162_rn(a, bb);
    }
    if (ok1) {
      const __nv_bfloat162 gg = *reinterpret_cast<const __nv_bfloat162*>(g1 + d);
      const float a = O[4 * i + 2] * rr1 / (1.f + __expf(-__bfloat162float(gg.x)));
      const float bb = O[4 * i + 3] * rr1 / (1.f + __expf(-__bfloat162float(gg.y)));
      *reinterpret_cast<__nv_bfloat162*>(o1 + d) = __floats2bfloat162_rn(a, bb);
    }
  }
}


// persistent prefix tile builder: CTA c handles work items c, c + G, ... (item = b * ntile + tile; only fully cached tiles)
__device__ __forceinline__ bool kvp_item(int w, int ntile, const int* seq, int window, int& b, int& tile, int& klo) {
  b = w / ntile; tile = w - b * ntile;
  const int sb = seq[b];
  klo = window ? max(0, sb - window + 1) : 0;
  return (tile + 1) * ABN <= sb - klo;
}
__device__ __forceinline__ void kvp_load(uint4* r, int w, int ntile, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
    const int* __restrict__ pt, const int* __restrict__ seq, int max_pages, int page, int window, int key, int part) {
  int b, tile, klo;
  kvp_item(w, ntile, seq, window, b, tile, klo);
  const int kp = klo + tile * ABN + key;
  const long long row = (long long)pt[(long long)b * max_pages + kp / page] * page + kp % page;
  const uint4* src = reinterpret_cast<const uint4*>((part ? vc : kc) + row * 128);
#pragma unroll
  for (int c = 0; c < 8; ++c) r[c] = __ldg(src + c);
}
__device__ __forceinline__ void kvp_store(const uint4* r, uint8_t (*vs)[128][80], int w, int ntile, const int* __restrict__ seq,
    int window, int spad, int t, uint8_t* __restrict__ klin, uint8_t* __restrict__ vtlin) {
  int b, tile, klo;
  kvp_item(w, ntile, seq, window, b, tile, klo);
  const int key = t & 127, part = t >> 7;
  const int kk = tile * ABN + key;
  if (part == 0) {
    const int sw4 = (key >> 1) & 3;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint8_t* kd = klin + ((long long)(b * 2 + h) * spad + kk) * 64;
#pragma unroll
      for (int c = 0; c < 4; ++c) *reinterpret_cast<uint4*>(kd + ((c ^ sw4) << 4)) = r[4 * h + c];
    }
  } else {
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int c = 0; c < 4; ++c) *reinterpret_cast<uint4*>(&vs[h][key][c * 16]) = r[4 * h + c];
  }
  __syncthreads();
  {  // V^T of head h = t >> 7: thread owns dims 4 dg .. +3 and slots 16 sg .. +15
    const int h = t >> 7, tt = t & 127, dg = tt & 15, sg = tt >> 4;
    uint32_t wv[16];
#pragma unroll
    for (int m = 0; m < 16; ++m) {
      const int sl = 16 * sg + m;
      const int kq = (sl & ~31) + c_sigma[sl & 31];
      wv[m] = *reinterpret_cast<const uint32_t*>(&vs[h][kq][4 * dg]);
    }
    uint32_t o[4][4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      uint32_t t0, t1, t2, t3;
      asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(t0) : "r"(wv[4 * q]), "r"(wv[4 * q + 1]));
      asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(t1) : "r"(wv[4 * q + 2]), "r"(wv[4 * q + 3]));
      asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(t2) : "r"(wv[4 * q]), "r"(wv[4 * q + 1]));
      asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(t3) : "r"(wv[4 * q + 2]), "r"(wv[4 * q + 3]));
      asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(o[0][q]) : "r"(t0), "r"(t1));
      asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(o[1][q]) : "r"(t0), "r"(t1));
      asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(o[2][q]) : "r"(t2), "r"(t3));
      asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(o[3][q]) : "r"(t2), "r"(t3));
    }
    uint8_t* vtb = vtlin + ((long long)(b * 2 + h) * spad + (long long)tile * ABN) * 64;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int d = 4 * dg + i;
      *reinterpret_cast<uint4*>(vtb + d * 128 + ((sg ^ (d & 7)) << 4)) = make_uint4(o[i][0], o[i][1], o[i][2], o[i][3]);
    }
  }
  __syncthreads();
}
__global__ void __launch_bounds__(256, 2) kv_tile_p_kernel(const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
    const int* __restrict__ pt, const int* __restrict__ seq, int B, int ntile, int max_pages, int page, int window,
    int spad, uint8_t* __restrict__ klin, uint8_t* __restrict__ vtlin) {
  __shared__ __align__(16) uint8_t vs[2][128][80];
  const int t = threadIdx.x, key = t & 127, part = t >> 7, G = gridDim.x, total = B * ntile;
  int b_, tl_, kl_;
  int w0 = blockIdx.x;
  while (w0 < total && !kvp_item(w0, ntile, seq, window, b_, tl_, kl_)) w0 += G;
  if (w0 >= total) return;
  uint4 r0[8], r1[8];
  kvp_load(r0, w0, ntile, kc, vc, pt, seq, max_pages, page, window, key, part);
  for (;;) {
    int w1 = w0 + G;
    while (w1 < total && !kvp_item(w1, ntile, seq, window, b_, tl_, kl_)) w1 += G;
    if (w1 < total) kvp_load(r1, w1, ntile, kc, vc, pt, seq, max_pages, page, window, key, part);
    kvp_store(r0, vs, w0, ntile, seq, window, spad, t, klin, vtlin);
    if (w1 >= total) break;
    w0 = w1 + G;
    while (w0 < total && !kvp_item(w0, ntile, seq, window, b_, tl_, kl_)) w0 += G;
    if (w0 < total) kvp_load(r0, w0, ntile, kc, vc, pt, seq, max_pages, page, window, key, part);
    kvp_store(r1, vs, w1, ntile, seq, window, spad, t, klin, vtlin);
    if (w0 >= total) break;
  }
}

static bool g_attn_init = false;
void kv_tiles(torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq, torch::Tensor klin,
              torch::Tensor vtlin, int64_t B, int64_t L, int64_t Spad, int64_t S_max, int64_t page, int64_t window,
              int64_t mode) {
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int max_pages = (int)pt.size(1);
  if (mode == 0) {
    dim3 grid((unsigned)((S_max + ABN - 1) / ABN), (unsigned)(B * 2));
    kv_tile_kernel<0><<<grid, 128, 0, stream>>>(reinterpret_cast<const uint8_t*>(kc.data_ptr()),
        reinterpret_cast<const uint8_t*>(vc.data_ptr()), pt.data_ptr<int>(), seq.data_ptr<int>(), (int)L, max_pages,
        (int)page, (int)window, (int)Spad, klin.data_ptr<uint8_t>(), vtlin.data_ptr<uint8_t>());
  } else if (mode == 2) {
    const int ntile = (int)((S_max + ABN - 1) / ABN);
    static int nsm = 0;
    if (!nsm) cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0);
    const int nwork = ntile * (int)B;
    const int grid = nwork < 2 * nsm ? nwork : 2 * nsm;
    kv_tile_p_kernel<<<grid, 256, 0, stream>>>(reinterpret_cast<const uint8_t*>(kc.data_ptr()),
        reinterpret_cast<const uint8_t*>(vc.data_ptr()), pt.data_ptr<int>(), seq.data_ptr<int>(), (int)B, ntile,
        max_pages, (int)page, (int)window, (int)Spad, klin.data_ptr<uint8_t>(), vtlin.data_ptr<uint8_t>());
  } else {
    dim3 grid((unsigned)((L + ABN - 1) / ABN + 2), (unsigned)(B * 2));
    launch_pdl(kv_tile_kernel<1>, grid, dim3(128), 0, stream, reinterpret_cast<const uint8_t*>(kc.data_ptr()),
        reinterpret_cast<const uint8_t*>(vc.data_ptr()), (const int*)pt.data_ptr<int>(), (const int*)seq.data_ptr<int>(), (int)L, max_pages,
        (int)page, (int)window, (int)Spad, klin.data_ptr<uint8_t>(), vtlin.data_ptr<uint8_t>());
  }
}
void attn_forward(torch::Tensor q8, torch::Tensor klin, torch::Tensor vtlin, torch::Tensor seq, torch::Tensor qkv,
                  torch::Tensor kscale, torch::Tensor vscale, torch::Tensor out, torch::Tensor po, torch::Tensor plse,
                  int64_t B, int64_t L, int64_t Rpad, int64_t Spad, int64_t window, int64_t nsplit, double scale) {
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (!g_attn_init) {
    cudaFuncSetAttribute(attn_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, ASMEM);
    g_attn_init = true;
  }
  AttnArgs a;
  a.q8 = q8.data_ptr<uint8_t>(); a.klin = klin.data_ptr<uint8_t>(); a.vtlin = vtlin.data_ptr<uint8_t>();
  a.seq = seq.data_ptr<int>(); a.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  a.kscale = kscale.data_ptr<float>(); a.vscale = vscale.data_ptr<float>();
  a.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  a.po = nsplit > 1 ? po.data_ptr<float>() : nullptr; a.plse = nsplit > 1 ? plse.data_ptr<float>() : nullptr;
  a.B = (int)B; a.L = (int)L; a.Rpad = (int)Rpad; a.Spad = (int)Spad; a.window = (int)window; a.nsplit = (int)nsplit;
  a.n_rb = (int)((L + PPR - 1) / PPR); a.scale = (float)scale;
  const int grid = a.n_rb * (int)B * 2 * (int)nsplit;
  launch_pdl(attn_kernel, dim3(grid), dim3(128 * (NCW + 1)), (size_t)ASMEM, stream, a);
}
"""

_ATS_CPP = r"""
void kv_tiles(torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq, torch::Tensor klin,
              torch::Tensor vtlin, int64_t B, int64_t L, int64_t Spad, int64_t S_max, int64_t page, int64_t window,
              int64_t mode);
void attn_forward(torch::Tensor q8, torch::Tensor klin, torch::Tensor vtlin, torch::Tensor seq, torch::Tensor qkv,
                  torch::Tensor kscale, torch::Tensor vscale, torch::Tensor out, torch::Tensor po, torch::Tensor plse,
                  int64_t B, int64_t L, int64_t Rpad, int64_t Spad, int64_t window, int64_t nsplit, double scale);
"""

def _wg_e4m3_f16_n128_sw():
    nreg = 32
    dl = ",".join(f"%{i}" for i in range(nreg))
    outs = ", ".join(f'"+r"(d[{i}])' for i in range(nreg))
    return ("__device__ __forceinline__ void wgmma_e4m3_f16_n128(uint32_t* d, const uint32_t* a, uint64_t desc, int scale_d) {\n"
            '  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %' + str(nreg + 5) + ', 0;\\n"\n'
            '    "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 {' + dl + '}, {%' + str(nreg) + ',%' + str(nreg + 1) +
            ',%' + str(nreg + 2) + ',%' + str(nreg + 3) + '}, %' + str(nreg + 4) + ', p, 1, 1;\\n}\\n"\n'
            "    : " + outs + "\n"
            '    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));\n}\n')


def _wg_e4m3_f16_n128_ss_sw():
    nreg = 32
    nl = chr(92) + "n"
    dl = ",".join(f"%{i}" for i in range(nreg))
    outs = ", ".join(f'"+r"(d[{i}])' for i in range(nreg))
    return ("__device__ __forceinline__ void wgmma_e4m3_f16_n128_ss(uint32_t* d, uint64_t da, uint64_t db, int scale_d) {" + chr(10) +
            '  asm volatile("{' + nl + '.reg .pred p;' + nl + 'setp.ne.b32 p, %' + str(nreg + 2) + ', 0;' + nl + '"' + chr(10) +
            '    "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 {' + dl + '}, %' + str(nreg) + ', %' + str(nreg + 1) +
            ', p, 1, 1;' + nl + '}' + nl + '"' + chr(10) +
            "    : " + outs + chr(10) +
            '    : "l"(da), "l"(db), "r"(scale_d));' + chr(10) + "}" + chr(10))


def _wg_e4m3_n72_sw():
    nreg = 36
    dl = ",".join(f"%{i}" for i in range(nreg))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nreg))
    return ("__device__ __forceinline__ void wgmma_e4m3_n72(float* d, const uint32_t* a, uint64_t desc) {\n"
            '  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, 1, 0;\\n"\n'
            '    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {' + dl + '}, {%' + str(nreg) + ',%' + str(nreg + 1) +
            ',%' + str(nreg + 2) + ',%' + str(nreg + 3) + '}, %' + str(nreg + 4) + ', p, 1, 1;\\n}\\n"\n'
            "    : " + outs + "\n"
            '    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));\n}\n')


_ATS_EXT = None


def _ats_ext():
    global _ATS_EXT
    if _ATS_EXT is None:
        wg = _wg_e4m3_f16_n128_sw() + _wg_e4m3_f16_n128_ss_sw() + _wg_e4m3_n72_sw()
        src = _ATS_CUDA.replace("@@WGMMA@@", wg)
        _ATS_EXT = load_inline(name="okc_prefill_atsw_m7s", cpp_sources=_ATS_CPP, cuda_sources=src,
                           functions=["kv_tiles", "attn_forward"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"],
                           verbose=False)
    return _ATS_EXT


def _wg_e4m3_rs64_sw():
    # m64n64k32 e4m3 RS, always accumulate
    nreg = 32
    dl = ",".join(f"%{i}" for i in range(nreg))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nreg))
    return ("__device__ __forceinline__ void wgmma_e4m3_n64(float* d, const uint32_t* a, uint64_t desc) {\n"
            f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, 1, 0;\\n"\n'
            f'    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {{{dl}}}, {{%{nreg},%{nreg + 1},%{nreg + 2},%{nreg + 3}}}, %{nreg + 4}, p, 1, 1;\\n}}\\n"\n'
            f"    : {outs}\n"
            '    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));\n}\n')


# ======================================================================================================================
# CUDA: fused qkv_post + new-key attention tiles
_QKT_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define ABN 128
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
// ---------------------------------------------------------------------------------------------------------------------
// fused qkv_post + tail tiles (see the module docstring of the generator: one CTA per 16-key group, warp per key)
__device__ __forceinline__ uint32_t qf8x4(float a, float b, float c, float d) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(a), "f"(b));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(c), "f"(d));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ void qld_bf16x32(const __nv_bfloat16* src, float* x) {
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    const uint4 v = reinterpret_cast<const uint4*>(src)[u];
    const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&v);
#pragma unroll
    for (int j = 0; j < 8; ++j) x[8 * u + j] = __bfloat162float(h[j]);
  }
}
__device__ __forceinline__ void qrope32(float* x, float sn_l, float cs_l, int half) {
#pragma unroll
  for (int m = 0; m < 16; ++m) {
    const float sn = __shfl_sync(0xffffffffu, sn_l, 16 * half + m), cs = __shfl_sync(0xffffffffu, cs_l, 16 * half + m);
    const float e = x[2 * m], o = x[2 * m + 1];
    x[2 * m] = e * cs - o * sn;
    x[2 * m + 1] = e * sn + o * cs;
  }
}
// 32 floats * mul -> 32 e4m3 bytes (two 16-B chunks)
__device__ __forceinline__ void qf8x32(const float* x, float mul, uint4& a, uint4& b) {
  a.x = qf8x4(x[0] * mul, x[1] * mul, x[2] * mul, x[3] * mul);       a.y = qf8x4(x[4] * mul, x[5] * mul, x[6] * mul, x[7] * mul);
  a.z = qf8x4(x[8] * mul, x[9] * mul, x[10] * mul, x[11] * mul);     a.w = qf8x4(x[12] * mul, x[13] * mul, x[14] * mul, x[15] * mul);
  b.x = qf8x4(x[16] * mul, x[17] * mul, x[18] * mul, x[19] * mul);   b.y = qf8x4(x[20] * mul, x[21] * mul, x[22] * mul, x[23] * mul);
  b.z = qf8x4(x[24] * mul, x[25] * mul, x[26] * mul, x[27] * mul);   b.w = qf8x4(x[28] * mul, x[29] * mul, x[30] * mul, x[31] * mul);
}
__constant__ int c_sig16[16] = {0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15};
template <typename TP>
__global__ void __launch_bounds__(512, 1) qkv_tile_kernel(const __nv_bfloat16* __restrict__ qkv, uint8_t* __restrict__ q8,
    uint8_t* __restrict__ kc, uint8_t* __restrict__ vc, const TP* __restrict__ pos, const int64_t* __restrict__ loc,
    const float* __restrict__ inv_freq, const float* __restrict__ ksp, const float* __restrict__ vsp,
    const int* __restrict__ pt, const int* __restrict__ seq, int L, int Rpad, int rope, int max_pages, int page,
    int window, int spad, uint8_t* __restrict__ klin, uint8_t* __restrict__ vtlin) {
  pdl_trigger();  // the attention kernel may launch now; it waits for this grid before reading q8 and the tiles
  __shared__ __align__(16) uint8_t vsm[16][128];
  const int b = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, half = lane & 1;
  const int sb = seq[b];
  const int klo = window ? max(0, sb - window + 1) : 0;
  const int npre = sb - klo, n = sb + L - klo;
  const int g = ((npre >> 7) << 3) + (int)blockIdx.x;  // 16-key group (window-relative keys 16 g .. 16 g + 15)
  if (g * 16 >= ((n + ABN - 1) & ~(ABN - 1))) return;  // past the last tail tile (CTA-uniform)
  const int kk = g * 16 + warp;
  const int sw4 = (kk >> 1) & 3;
  uint8_t* krow = klin + ((long long)(b * 2) * spad + kk) * 64;  // + h * spad * 64 for head h
  if (kk >= npre && kk < n) {  // a new token: the qkv_post math
    const int ii = kk - npre;
    const long long t = (long long)b * L + ii;
    const __nv_bfloat16* base = qkv + t * 2304;
    const float p = (float)pos[t];
    float sn_l = 0.f, cs_l = 1.f;
    if (rope) sincosf(p * inv_freq[lane], &sn_l, &cs_l);
    float x[32];
    qld_bf16x32(base + lane * 32, x);
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 32; ++j) ss += x[j] * x[j];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    const float r = rsqrtf(ss / 64.f + 1e-5f);
#pragma unroll
    for (int j = 0; j < 32; ++j) x[j] *= r;
    if (rope) qrope32(x, sn_l, cs_l, half);
    const int qh = lane >> 1;
    const long long qrow = (long long)(b * 2 + qh / 8) * Rpad + ii * 8 + qh % 8;
    {
      uint4 a, c;
      qf8x32(x, 1.f, a, c);
      reinterpret_cast<uint4*>(q8 + qrow * 64 + half * 32)[0] = a;
      reinterpret_cast<uint4*>(q8 + qrow * 64 + half * 32)[1] = c;
    }
    // k (lanes 0..3) and v (lanes 4..7): head hl, elements 32 half .. +31
    float y[32];
    const bool isk = lane < 4;
    const int hl = (lane & 3) >> 1;
    qld_bf16x32(base + (isk ? 1024 : 1152) + hl * 64 + half * 32, y);
    float sk = 0.f;
#pragma unroll
    for (int j = 0; j < 32; ++j) sk += y[j] * y[j];
    sk += __shfl_xor_sync(0xffffffffu, sk, 1);
    if (isk) {
      const float rk = rsqrtf(sk / 64.f + 1e-5f);
#pragma unroll
      for (int j = 0; j < 32; ++j) y[j] *= rk;
    }
    if (rope) {  // all lanes take part in the shuffles; only lanes 0..3 keep the result
      float yr[32];
#pragma unroll
      for (int j = 0; j < 32; ++j) yr[j] = y[j];
      qrope32(yr, sn_l, cs_l, half);
      if (isk) {
#pragma unroll
        for (int j = 0; j < 32; ++j) y[j] = yr[j];
      }
    }
    if (lane < 8) {
      const long long lc = (long long)loc[t];
      uint4 a, c;
      qf8x32(y, isk ? 1.f / ksp[0] : 1.f / vsp[0], a, c);
      uint8_t* cdst = (isk ? kc : vc) + lc * 128 + hl * 64 + half * 32;
      reinterpret_cast<uint4*>(cdst)[0] = a;
      reinterpret_cast<uint4*>(cdst)[1] = c;
      if (isk) {
        uint8_t* kd = krow + (long long)hl * spad * 64;
        *reinterpret_cast<uint4*>(kd + (((2 * half) ^ sw4) << 4)) = a;
        *reinterpret_cast<uint4*>(kd + (((2 * half + 1) ^ sw4) << 4)) = c;
      } else {
        *reinterpret_cast<uint4*>(&vsm[warp][hl * 64 + half * 32]) = a;
        *reinterpret_cast<uint4*>(&vsm[warp][hl * 64 + half * 32 + 16]) = c;
      }
    }
  } else if (lane < 16) {  // cached key of the boundary tile (copied from the cache) or past the end (zeros)
    const int part = lane >> 3, h = (lane >> 2) & 1, c = lane & 3;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (kk < npre) {
      const int kp = klo + kk;
      const long long row = (long long)pt[(long long)b * max_pages + kp / page] * page + kp % page;
      v = *reinterpret_cast<const uint4*>((part ? vc : kc) + row * 128 + h * 64 + c * 16);
    }
    if (part == 0) *reinterpret_cast<uint4*>(krow + (long long)h * spad * 64 + ((c ^ sw4) << 4)) = v;
    else *reinterpret_cast<uint4*>(&vsm[warp][h * 64 + c * 16]) = v;
  }
  __syncthreads();
  if (warp == 0) {  // V^T: lane = (head h, dims 4 dg .. 4 dg + 3); the group's 16 slots (sigma order) = one 16-B chunk per row
    const int h = lane >> 4, dg = lane & 15;
    uint32_t w[16];
#pragma unroll
    for (int m = 0; m < 16; ++m) w[m] = *reinterpret_cast<const uint32_t*>(&vsm[c_sig16[m]][h * 64 + 4 * dg]);
    uint32_t o[4][4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      uint32_t t0, t1, t2, t3;
      asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(t0) : "r"(w[4 * q]), "r"(w[4 * q + 1]));
      asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(t1) : "r"(w[4 * q + 2]), "r"(w[4 * q + 3]));
      asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(t2) : "r"(w[4 * q]), "r"(w[4 * q + 1]));
      asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(t3) : "r"(w[4 * q + 2]), "r"(w[4 * q + 3]));
      asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(o[0][q]) : "r"(t0), "r"(t1));
      asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(o[1][q]) : "r"(t0), "r"(t1));
      asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(o[2][q]) : "r"(t2), "r"(t3));
      asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(o[3][q]) : "r"(t2), "r"(t3));
    }
    const int tile = g >> 3, sgr = g & 7;
    uint8_t* vtb = vtlin + ((long long)(b * 2 + h) * spad + (long long)tile * ABN) * 64;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int d = 4 * dg + i;
      *reinterpret_cast<uint4*>(vtb + d * 128 + ((sgr ^ (d & 7)) << 4)) = make_uint4(o[i][0], o[i][1], o[i][2], o[i][3]);
    }
  }
}
#define QKT_SIG(TP) const __nv_bfloat16* __restrict__, uint8_t* __restrict__, uint8_t* __restrict__, uint8_t* __restrict__,     const TP* __restrict__, const int64_t* __restrict__, const float* __restrict__, const float* __restrict__,     const float* __restrict__, const int* __restrict__, const int* __restrict__, int, int, int, int, int, int, int,     uint8_t* __restrict__, uint8_t* __restrict__
template __global__ void qkv_tile_kernel<int64_t>(QKT_SIG(int64_t));
template __global__ void qkv_tile_kernel<int>(QKT_SIG(int));
void qkv_tiles(torch::Tensor qkv, torch::Tensor q8, torch::Tensor kc, torch::Tensor vc, torch::Tensor pos, torch::Tensor loc,
               torch::Tensor inv_freq, torch::Tensor ks, torch::Tensor vs, torch::Tensor pt, torch::Tensor seq,
               torch::Tensor klin, torch::Tensor vtlin, int64_t B, int64_t L, int64_t Rpad, int64_t Spad, int64_t page,
               int64_t window, int64_t rope) {
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int max_pages = (int)pt.size(1);
  dim3 grid((unsigned)(8 * ((L + ABN - 1) / ABN + 2)), (unsigned)B);
  auto q = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  auto k8 = reinterpret_cast<uint8_t*>(kc.data_ptr());
  auto v8 = reinterpret_cast<uint8_t*>(vc.data_ptr());
  if (pos.scalar_type() == torch::kInt64)
    qkv_tile_kernel<int64_t><<<grid, 512, 0, stream>>>(q, q8.data_ptr<uint8_t>(), k8, v8, pos.data_ptr<int64_t>(),
        loc.data_ptr<int64_t>(), inv_freq.data_ptr<float>(), ks.data_ptr<float>(), vs.data_ptr<float>(), pt.data_ptr<int>(),
        seq.data_ptr<int>(), (int)L, (int)Rpad, (int)rope, max_pages, (int)page, (int)window, (int)Spad,
        klin.data_ptr<uint8_t>(), vtlin.data_ptr<uint8_t>());
  else
    qkv_tile_kernel<int><<<grid, 512, 0, stream>>>(q, q8.data_ptr<uint8_t>(), k8, v8, pos.data_ptr<int>(),
        loc.data_ptr<int64_t>(), inv_freq.data_ptr<float>(), ks.data_ptr<float>(), vs.data_ptr<float>(), pt.data_ptr<int>(),
        seq.data_ptr<int>(), (int)L, (int)Rpad, (int)rope, max_pages, (int)page, (int)window, (int)Spad,
        klin.data_ptr<uint8_t>(), vtlin.data_ptr<uint8_t>());
}
"""

_QKT_CPP = r"""
void qkv_tiles(torch::Tensor qkv, torch::Tensor q8, torch::Tensor kc, torch::Tensor vc, torch::Tensor pos, torch::Tensor loc,
               torch::Tensor inv_freq, torch::Tensor ks, torch::Tensor vs, torch::Tensor pt, torch::Tensor seq,
               torch::Tensor klin, torch::Tensor vtlin, int64_t B, int64_t L, int64_t Rpad, int64_t Spad, int64_t page,
               int64_t window, int64_t rope);
"""

_QKT_EXT = None


def _qkt_ext():
    global _QKT_EXT
    if _QKT_EXT is None:
        _QKT_EXT = load_inline(name="okc_prefill_qkt_m7s", cpp_sources=_QKT_CPP, cuda_sources=_QKT_CUDA, functions=["qkv_tiles"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"], verbose=False)
    return _QKT_EXT


# built at import
_moe_ext()
_att_ext()
_ats_ext()
_qkt_ext()


# ----------------------------------------------------------------------------------------------------------------------
# q/k norm, RoPE, q scale, FP8 cache store
@triton.jit
def _qkv_post_kernel(qkv_ptr, q_out_ptr, kc_ptr, vc_ptr, pos_ptr, loc_ptr, inv_freq_ptr, ks_ptr, vs_ptr, qk_factor,
                     L, Rpad, ROPE: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    bb = t // L
    ii = t - bb * L
    d = tl.arange(0, 64)
    qh = tl.arange(0, 16)
    kh = tl.arange(0, 2)
    base = qkv_ptr + t * 2304
    q = tl.load(base + qh[:, None] * 64 + d[None, :]).to(tl.float32)
    q = q * tl.rsqrt(tl.sum(q * q, 1) / 64 + 1e-5)[:, None]
    k = tl.load(base + 1024 + kh[:, None] * 64 + d[None, :]).to(tl.float32)
    k = k * tl.rsqrt(tl.sum(k * k, 1) / 64 + 1e-5)[:, None]
    if ROPE:
        p = tl.load(pos_ptr + t).to(tl.float32)
        i = tl.arange(0, 32)
        ang = p * tl.load(inv_freq_ptr + i)
        c = tl.cos(ang)[None, :]
        s = tl.sin(ang)[None, :]
        qe, qo = tl.split(tl.reshape(q, (16, 32, 2)))
        q = tl.reshape(tl.join(qe * c - qo * s, qe * s + qo * c), (16, 64))
        ke, ko = tl.split(tl.reshape(k, (2, 32, 2)))
        k = tl.reshape(tl.join(ke * c - ko * s, ke * s + ko * c), (2, 64))
    qrow = (bb * 2 + qh // 8) * Rpad + ii * 8 + qh % 8
    tl.store(q_out_ptr + qrow[:, None] * 64 + d[None, :], q.to(tl.float8e4nv).to(tl.uint8, bitcast=True))
    loc = tl.load(loc_ptr + t)
    ks = tl.load(ks_ptr)
    vs = tl.load(vs_ptr)
    tl.store(kc_ptr + loc * 128 + kh[:, None] * 64 + d[None, :], (k / ks).to(tl.float8e4nv))
    v = tl.load(base + 1152 + kh[:, None] * 64 + d[None, :]).to(tl.float32)
    v8 = (v / vs).to(tl.float8e4nv)
    tl.store(vc_ptr + loc * 128 + kh[:, None] * 64 + d[None, :], v8)



# ----------------------------------------------------------------------------------------------------------------------
# split-KV attention merge + per-head output RMSNorm x sigmoid(gate)

@triton.jit
def _attn_merge_kernel(po_ptr, plse_ptr, gate_ptr, out_ptr, vs_ptr, T, NSPLIT: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    hh = tl.arange(0, 16)
    d = tl.arange(0, 64)
    m = tl.full((16,), float("-inf"), tl.float32)
    for s in tl.static_range(NSPLIT):
        m = tl.maximum(m, tl.load(plse_ptr + (s * T + t) * 16 + hh))
    acc = tl.zeros((16, 64), tl.float32)
    den = tl.zeros((16,), tl.float32)
    for s in tl.static_range(NSPLIT):
        w = tl.exp2(tl.load(plse_ptr + (s * T + t) * 16 + hh) - m)
        acc += w[:, None] * tl.load(po_ptr + ((s * T + t) * 16 + hh)[:, None] * 64 + d[None, :])
        den += w
    o = acc / den[:, None] * tl.load(vs_ptr)
    o = o * tl.rsqrt(tl.sum(o * o, 1) / 64 + 1e-5)[:, None]
    gt = tl.load(gate_ptr + t * 2304 + 1280 + hh[:, None] * 64 + d[None, :]).to(tl.float32)
    o = o * tl.sigmoid(gt)
    tl.store(out_ptr + t * 1024 + hh[:, None] * 64 + d[None, :], o.to(tl.bfloat16))


# ----------------------------------------------------------------------------------------------------------------------
# boundaries


@triton.jit
def _rownorm_kernel(x_ptr, w_ptr, y_ptr, N: tl.constexpr, X_ROW_STRIDE: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, N)
    x = tl.load(x_ptr + t * X_ROW_STRIDE + c).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, 0) / N + 1e-5)
    tl.store(y_ptr + t * N + c, (x * r * tl.load(w_ptr + c)).to(tl.bfloat16))


# ----------------------------------------------------------------------------------------------------------------------
# routing: sigmoid scores, biased top-8, renormalized weights
@triton.jit
def _route_kernel(logit_ptr, bias_ptr, ids_ptr, w_ptr):
    t = tl.program_id(0).to(tl.int64)
    e = tl.arange(0, 256)
    x = tl.load(logit_ptr + t * 256 + e)
    sc = tl.sigmoid(x * 0.1767766952966369)
    biased = sc + tl.load(bias_ptr + e)
    tot = 0.0
    for k in tl.static_range(8):
        mx = tl.max(biased, 0)
        idx = tl.min(tl.where(biased == mx, e, 256), 0)
        sk = tl.sum(tl.where(e == idx, sc, 0.0), 0)
        tl.store(ids_ptr + t * 8 + k, idx.to(tl.int32))
        tl.store(w_ptr + t * 8 + k, sk)
        tot += sk
        biased = tl.where(e == idx, float("-inf"), biased)
    k8 = tl.arange(0, 8)
    wv = tl.load(w_ptr + t * 8 + k8)
    tl.store(w_ptr + t * 8 + k8, wv / (tot + 1e-15))


# ----------------------------------------------------------------------------------------------------------------------
# NVFP4 grouped expert GEMMs (tokens sorted by expert; weights dequantized in-kernel, exact in BF16)
@triton.jit
def _dequant(codes, sf, BN: tl.constexpr, BK: tl.constexpr):
    c = codes.to(tl.int32)
    v = tl.reshape(tl.join(c & 15, c >> 4), (BN, BK))
    mag = v & 7
    bits = tl.where(mag < 2, mag * 0x3F00, (((mag >> 1) + 126) << 7) | ((mag & 1) << 6)) | ((v & 8) << 12)
    w = bits.to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    w = tl.reshape(w, (BN, BK // 16, 16)) * sf.to(tl.float32)[:, :, None]
    return tl.reshape(w, (BN, BK)).to(tl.bfloat16)


@triton.jit
def _find_tile(tiles_ptr, pid_m):
    e8 = tl.arange(0, 32)
    ends = tl.load(tiles_ptr + 1 + e8)
    return tl.sum((ends <= pid_m).to(tl.int32), 0)


@triton.jit
def _moe_gemm1_kernel(x_ptr, tok_ptr, w_ptr, sf_ptr, gs_ptr, cnt_ptr, seg_ptr, tiles_ptr, inter_ptr,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    if pid_m >= tl.load(tiles_ptr + 32):
        return
    e = _find_tile(tiles_ptr, pid_m)
    t0 = tl.load(tiles_ptr + e)
    cnt = tl.load(cnt_ptr + e)
    seg = tl.load(seg_ptr + e)
    r = (pid_m - t0) * BLOCK_M + tl.arange(0, BLOCK_M)
    rv = r < cnt
    slot = seg + r
    tok = tl.load(tok_ptr + slot, mask=rv, other=0).to(tl.int64)
    n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    wbase = w_ptr + e.to(tl.int64) * (8192 * 2048)
    sbase = sf_ptr + e.to(tl.int64) * (8192 * 256)
    acc_g = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    acc_u = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for k0 in range(0, 4096, BLOCK_K):
        kk = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(x_ptr + tok[:, None] * 4096 + kk[None, :], mask=rv[:, None], other=0.0)
        kb = k0 // 2 + tl.arange(0, BLOCK_K // 2)
        ks = k0 // 16 + tl.arange(0, BLOCK_K // 16)
        cg = tl.load(wbase + n[:, None] * 2048 + kb[None, :])
        sg = tl.load(sbase + n[:, None] * 256 + ks[None, :])
        acc_g = tl.dot(x, tl.trans(_dequant(cg, sg, BLOCK_N, BLOCK_K)), acc_g)
        cu = tl.load(wbase + (n[:, None] + 4096) * 2048 + kb[None, :])
        su = tl.load(sbase + (n[:, None] + 4096) * 256 + ks[None, :])
        acc_u = tl.dot(x, tl.trans(_dequant(cu, su, BLOCK_N, BLOCK_K)), acc_u)
    gs = tl.load(gs_ptr + e)
    gg = acc_g * gs
    uu = acc_u * gs
    inter = gg * tl.sigmoid(gg) * uu
    tl.store(inter_ptr + slot.to(tl.int64)[:, None] * 4096 + n[None, :], inter.to(tl.bfloat16), mask=rv[:, None])


@triton.jit
def _moe_gemm2_kernel(x_ptr, w_ptr, sf_ptr, gs_ptr, pw_ptr, cnt_ptr, seg_ptr, tiles_ptr, y_ptr, ss_ptr,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    if pid_m >= tl.load(tiles_ptr + 32):
        return
    e = _find_tile(tiles_ptr, pid_m)
    t0 = tl.load(tiles_ptr + e)
    cnt = tl.load(cnt_ptr + e)
    seg = tl.load(seg_ptr + e)
    r = (pid_m - t0) * BLOCK_M + tl.arange(0, BLOCK_M)
    rv = r < cnt
    slot = (seg + r).to(tl.int64)
    n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    wbase = w_ptr + e.to(tl.int64) * (4096 * 2048)
    sbase = sf_ptr + e.to(tl.int64) * (4096 * 256)
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for k0 in range(0, 4096, BLOCK_K):
        kk = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(x_ptr + slot[:, None] * 4096 + kk[None, :], mask=rv[:, None], other=0.0)
        kb = k0 // 2 + tl.arange(0, BLOCK_K // 2)
        ks = k0 // 16 + tl.arange(0, BLOCK_K // 16)
        c = tl.load(wbase + n[:, None] * 2048 + kb[None, :])
        s = tl.load(sbase + n[:, None] * 256 + ks[None, :])
        acc = tl.dot(x, tl.trans(_dequant(c, s, BLOCK_N, BLOCK_K)), acc)
    y = (acc * tl.load(gs_ptr + e) * tl.load(pw_ptr + n)[None, :]).to(tl.bfloat16)
    tl.store(y_ptr + slot[:, None] * 4096 + n[None, :], y, mask=rv[:, None])
    yf = y.to(tl.float32)
    tl.store(ss_ptr + slot * 32 + pid_n, tl.sum(yf * yf, 1), mask=rv)


@triton.jit
def _moe_combine_kernel(y_ptr, ss_ptr, inv_ptr, w_ptr, out_ptr, NSS: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, 4096)
    j = tl.arange(0, NSS)
    acc = tl.zeros((4096,), tl.float32)
    for k in tl.static_range(8):
        s = tl.load(inv_ptr + t * 8 + k)
        if s >= 0:
            s64 = s.to(tl.int64)
            ss = tl.sum(tl.load(ss_ptr + s64 * 32 + j), 0)
            r = tl.rsqrt(ss / 4096 + 1e-8) * tl.load(w_ptr + t * 8 + k)
            acc += r * tl.load(y_ptr + s64 * 4096 + c).to(tl.float32)
    tl.store(out_ptr + t * 4096 + c, acc.to(tl.bfloat16))


# ----------------------------------------------------------------------------------------------------------------------
def _residual_coefficients(gate):
    w = gate.float() / 0.3
    beta = torch.sigmoid(w)
    alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=1e-3))
    return alpha.contiguous(), beta.contiguous()


# ======================================================================================================================
# cuBLASLt algorithm pins for the dense GEMMs (T = 3012 / 16384). The host wrapper below (LT_CPP / LT_GLUE) and the pin
# tables are taken from keell0renz's public prefill file (Apache-2.0; portions by alygg77 / vjeux, Apache-2.0):
# https://github.com/keell0renz/muse-open-kernel-challenge kernels/muse_prefill_layer.py. Each pin is raced against torch.mm
# in prepare() on the machine that runs it and is kept only if it wins by >= 1% (otherwise the GEMM stays on torch.mm).
LT_CPP = r'''
#include <torch/extension.h>
int64_t lt_plan(int64_t M, int64_t N, int64_t K, bool out_f32, int64_t ws_bytes, int64_t max_algos);
int64_t lt_plan_sm(int64_t M, int64_t N, int64_t K, bool out_f32, int64_t ws_bytes, int64_t max_algos, int64_t sm_count);
int64_t lt_nalgo(int64_t id);
std::vector<int64_t> lt_info(int64_t id, int64_t algo);
int64_t lt2_add(int64_t m, int64_t n, int64_t k, bool out_f32, int64_t lay, std::vector<int64_t> cfg, int64_t ws_bytes);
void lt2_run(int64_t h, torch::Tensor x, torch::Tensor w, torch::Tensor wt, torch::Tensor out, torch::Tensor ws);
void lt_run(int64_t id, int64_t algo, torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws);
'''

LT_GLUE = r'''
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cublasLt.h>
#include <vector>
struct LtPlan {
  cublasLtMatmulDesc_t op;
  cublasLtMatrixLayout_t la, lb, lc;
  std::vector<cublasLtMatmulHeuristicResult_t> res;
};
static std::vector<LtPlan*> g_lt_plans;
static cublasLtHandle_t g_lt = nullptr;

// ---- explicit-config cuBLASLt algorithms (algo 66 sweep winners; layouts as in the bf16 board's LTCPP) ----
// layout bit 0: row-major descriptors with x as A (else column-major, W as A); bit 1: W pre-transposed [K, N] (wt)
struct Lt2Algo { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t a, b, c; cublasLtMatmulAlgo_t algo; int lay; size_t ws; };
static std::vector<Lt2Algo> g_lt2;
static bool lt2_set(cublasLtMatmulAlgo_t& a, int attr, int64_t v) {
  if (attr >= 7) { uint16_t x = (uint16_t)v; return cublasLtMatmulAlgoConfigSetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)attr, &x, sizeof(x)) == CUBLAS_STATUS_SUCCESS; }
  uint32_t x = (uint32_t)v; return cublasLtMatmulAlgoConfigSetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)attr, &x, sizeof(x)) == CUBLAS_STATUS_SUCCESS;
}
// cfg: CUBLASLT_ALGO_CONFIG_{ID, TILE_ID, SPLITK_NUM, REDUCTION_SCHEME, CTA_SWIZZLING, CUSTOM_OPTION, STAGES_ID, INNER_SHAPE_ID, CLUSTER_SHAPE_ID}
// returns a handle, or -1 when this cuBLASLt does not offer / accept the configuration
int64_t lt2_add(int64_t m, int64_t n, int64_t k, bool out_f32, int64_t lay, std::vector<int64_t> cfg, int64_t ws_bytes) {
  if (cfg.size() != 9) return -1;
  if (!g_lt && cublasLtCreate(&g_lt) != CUBLAS_STATUS_SUCCESS) return -1;
  Lt2Algo r{};
  r.lay = (int)lay;
  const bool row = lay & 1, pk = lay & 2;
  const cudaDataType_t ct = out_f32 ? CUDA_R_32F : CUDA_R_16BF;
  if (cublasLtMatmulDescCreate(&r.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return -1;
  cublasOperation_t ta = !row && !pk ? CUBLAS_OP_T : CUBLAS_OP_N, tb = row && !pk ? CUBLAS_OP_T : CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(r.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
  cublasLtMatmulDescSetAttribute(r.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
  if (row) {
    cublasLtMatrixLayoutCreate(&r.a, CUDA_R_16BF, m, k, k);
    cublasLtMatrixLayoutCreate(&r.b, CUDA_R_16BF, pk ? k : n, pk ? n : k, pk ? n : k);
    cublasLtMatrixLayoutCreate(&r.c, ct, m, n, n);
    cublasLtOrder_t o = CUBLASLT_ORDER_ROW;
    for (auto d : {r.a, r.b, r.c}) cublasLtMatrixLayoutSetAttribute(d, CUBLASLT_MATRIX_LAYOUT_ORDER, &o, sizeof(o));
  } else {
    cublasLtMatrixLayoutCreate(&r.a, CUDA_R_16BF, pk ? n : k, pk ? k : n, pk ? n : k);
    cublasLtMatrixLayoutCreate(&r.b, CUDA_R_16BF, k, m, k);
    cublasLtMatrixLayoutCreate(&r.c, ct, n, m, n);
  }
  cublasLtMatmulAlgo_t a;
  if (cublasLtMatmulAlgoInit(g_lt, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, ct, ct, (int)cfg[0], &a) != CUBLAS_STATUS_SUCCESS) return -1;
  for (int i = 1; i < 9; i++) if (!lt2_set(a, i, cfg[i]) && cfg[i]) return -1;
  if (cfg[2] > 1 && cfg[3] != CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE) return -1;
  uint64_t fl = 0; size_t w = 0;
  if (cublasLtMatmulAlgoCapGetAttribute(&a, CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS, &fl, sizeof(fl), &w) != CUBLAS_STATUS_SUCCESS) return -1;
  if ((fl & CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_TYPE_MASK) != CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32F || (fl & CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_TF32)) return -1;
  cublasLtMatmulHeuristicResult_t hr{};
  if (cublasLtMatmulAlgoCheck(g_lt, r.op, r.a, r.b, r.c, r.c, &a, &hr) != CUBLAS_STATUS_SUCCESS || hr.state != CUBLAS_STATUS_SUCCESS ||
      (int64_t)hr.workspaceSize > ws_bytes) return -1;
  r.algo = a;
  r.ws = hr.workspaceSize;
  g_lt2.push_back(r);
  return (int64_t)g_lt2.size() - 1;
}
void lt2_run(int64_t h, torch::Tensor x, torch::Tensor w, torch::Tensor wt, torch::Tensor out, torch::Tensor ws) {
  const Lt2Algo& r = g_lt2.at(h);
  const float alpha = 1.f, beta = 0.f;
  const void* wp = (r.lay & 2) ? wt.data_ptr() : w.data_ptr();
  const void* a = (r.lay & 1) ? x.data_ptr() : wp;
  const void* b = (r.lay & 1) ? wp : x.data_ptr();
  auto s = cublasLtMatmul(g_lt, r.op, &alpha, a, r.a, b, r.b, &beta, out.data_ptr(), r.c, out.data_ptr(), r.c, &r.algo,
                          ws.data_ptr(), (size_t)ws.numel(), c10::cuda::getCurrentCUDAStream());
  TORCH_CHECK(s == CUBLAS_STATUS_SUCCESS, "cublasLtMatmul (lt2) failed: ", (int)s);
}
int64_t lt_plan_sm(int64_t M, int64_t N, int64_t K, bool out_f32, int64_t ws_bytes, int64_t max_algos, int64_t sm_count) {
  if (!g_lt) TORCH_CHECK(cublasLtCreate(&g_lt) == CUBLAS_STATUS_SUCCESS, "cublasLtCreate");
  auto* p = new LtPlan();
  TORCH_CHECK(cublasLtMatmulDescCreate(&p->op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS, "desc");
  if (sm_count > 0) {  // size the kernel for fewer SMs: a concurrent stream keeps the rest
    const int32_t smc = (int32_t)sm_count;
    cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET, &smc, sizeof(smc));
  }
  cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
  cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
  // column-major views: A = W^T (K x N, ld K) used transposed, B = X^T (K x M, ld K), C = out^T (N x M, ld N)
  cublasLtMatrixLayoutCreate(&p->la, CUDA_R_16BF, K, N, K);
  cublasLtMatrixLayoutCreate(&p->lb, CUDA_R_16BF, K, M, K);
  cublasLtMatrixLayoutCreate(&p->lc, out_f32 ? CUDA_R_32F : CUDA_R_16BF, N, M, N);
  cublasLtMatmulPreference_t pref;
  cublasLtMatmulPreferenceCreate(&pref);
  uint64_t ws = (uint64_t)ws_bytes;
  cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
  p->res.resize(max_algos);
  int n = 0;
  cublasLtMatmulAlgoGetHeuristic(g_lt, p->op, p->la, p->lb, p->lc, p->lc, pref, (int)max_algos, p->res.data(), &n);
  p->res.resize(n);
  cublasLtMatmulPreferenceDestroy(pref);
  g_lt_plans.push_back(p);
  return (int64_t)g_lt_plans.size() - 1;
}
int64_t lt_plan(int64_t M, int64_t N, int64_t K, bool out_f32, int64_t ws_bytes, int64_t max_algos) {
  return lt_plan_sm(M, N, K, out_f32, ws_bytes, max_algos, 0);
}
int64_t lt_nalgo(int64_t id) { return (int64_t)g_lt_plans[id]->res.size(); }
std::vector<int64_t> lt_info(int64_t id, int64_t algo) {
  const auto& r = g_lt_plans[id]->res[algo];
  int tile = 0, splitk = 0, stages = 0, cluster = 0, aid = 0, red = 0, swz = 0, cust = 0, inner = 0;
  size_t sz = 0;
  cublasLtMatmulAlgoConfigGetAttribute(&r.algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &sz);
  cublasLtMatmulAlgoConfigGetAttribute(&r.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &sz);
  cublasLtMatmulAlgoConfigGetAttribute(&r.algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stages, sizeof(stages), &sz);
  cublasLtMatmulAlgoConfigGetAttribute(&r.algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &cluster, sizeof(cluster), &sz);
  cublasLtMatmulAlgoConfigGetAttribute(&r.algo, CUBLASLT_ALGO_CONFIG_ID, &aid, sizeof(aid), &sz);
  cublasLtMatmulAlgoConfigGetAttribute(&r.algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red), &sz);
  cublasLtMatmulAlgoConfigGetAttribute(&r.algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &swz, sizeof(swz), &sz);
  cublasLtMatmulAlgoConfigGetAttribute(&r.algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &cust, sizeof(cust), &sz);
  cublasLtMatmulAlgoConfigGetAttribute(&r.algo, CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, &inner, sizeof(inner), &sz);
  // [0..3] as before; [4] workspace; [5..9] algo id, reduction scheme, CTA swizzling, custom option, inner shape
  return {tile, splitk, stages, cluster, (int64_t)r.workspaceSize, aid, red, swz, cust, inner};
}
void lt_run(int64_t id, int64_t algo, torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws) {
  auto* p = g_lt_plans[id];
  const float alpha = 1.f, beta = 0.f;
  auto st = c10::cuda::getCurrentCUDAStream();
  auto s = cublasLtMatmul(g_lt, p->op, &alpha, w.data_ptr(), p->la, x.data_ptr(), p->lb, &beta, out.data_ptr(), p->lc,
                          out.data_ptr(), p->lc, &p->res[algo].algo, ws.data_ptr(), (size_t)ws.numel(), st);
  TORCH_CHECK(s == CUBLAS_STATUS_SUCCESS, "cublasLtMatmul failed: ", (int)s);
}
'''

# (T, gemm) -> cuBLASLt heuristic signature (tile id, split-K, reduction scheme, custom option)
LT_PIN = {(16384, "o"): (201, 1, 0, 2), (16384, "unpooler"): (201, 1, 0, 2), (16384, "pooler"): (29, 1, 0, 1),
          (3012, "pooler"): (24, 1, 0, 7)}
# (T, gemm) -> explicit algo-66 configs, best first: (layout, [algo id, tile, split-K, reduction, swizzle, custom option, stages,
# inner shape, cluster shape]); layout bit 0 = row-major descriptors (x as A), bit 1 = W pre-transposed
LT_PIN2 = {
    (3012, "o"): [(0, [66, 189, 1, 0, 0, 2, 35, 0, 5]), (0, [66, 197, 1, 0, 0, 2, 35, 0, 5])],
    (3012, "qkv"): [(0, [66, 496, 1, 0, 0, 5, 35, 0, 2])],
    (16384, "o"): [(3, [66, 29, 1, 0, 0, 1, 35, 0, 3])],
}
LT_NAMES = {"qkv": "qkv_gate", "o": "o", "pooler": "pooler", "unpooler": "unpooler", "pooler_router": "pooler_router"}
LT_F32 = {"pooler_router"}
LT_WS_BYTES = 32 << 20
LT_MIN_GAIN = 0.99  # a pin is kept only if it measures at least 1% faster than torch.mm on the machine running prepare
_LT = {}


def _lt_build_thread():
    try:
        name = "okc_prefill_lt_" + hashlib.sha1((LT_GLUE + LT_CPP).encode()).hexdigest()[:16]
        _LT["ext"] = load_inline(name, cpp_sources=[LT_CPP, LT_GLUE],
                                 functions=["lt_plan", "lt_plan_sm", "lt_nalgo", "lt_info", "lt_run", "lt2_add", "lt2_run"],
                                 extra_cflags=["-O3", "-std=c++20"], extra_ldflags=["-lcublasLt"], with_cuda=True)
    except Exception as exc:  # noqa: BLE001
        _LT["err"] = repr(exc)[-400:]


_LT_THREAD = threading.Thread(target=_lt_build_thread, daemon=True)
_LT_THREAD.start()


def _lt_cold_time(fn, flush, reps=11):
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(reps):
        flush.sum()
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1000.0)
    ts.sort()
    return ts[len(ts) // 2]


def _lt_pin_index(lt, pid, pin):
    for a in range(lt.lt_nalgo(pid)):
        info = list(lt.lt_info(pid, a))
        if (info[0], info[1], info[6], info[8]) == tuple(pin):
            return a
    return -1


def _init_lt(st, dev):
    """Pick, per (T, gemm), the fastest of {torch.mm, pinned cuBLASLt algorithms} on this machine. {} on any failure."""
    choice = {}
    try:
        _LT_THREAD.join()
        lt = _LT.get("ext")
        if lt is None:
            print("LT unavailable:", _LT.get("err"), flush=True)
            return choice
        st["lt"] = lt
        st["lt_ws"] = torch.empty(LT_WS_BYTES, dtype=torch.uint8, device=dev)
        st["lt_wt"] = {}
        flush = torch.empty(64 * 1024 * 1024, dtype=torch.float32, device=dev).fill_(1.0)
        keys = sorted(set(LT_PIN) | set(LT_PIN2))
        for T, name in keys:
            wn = LT_NAMES[name]
            w = st[wn]
            N, K = w.shape
            x = torch.randn((T, K), device=dev, dtype=torch.bfloat16)
            out = torch.empty((T, N), dtype=torch.float32 if name in LT_F32 else torch.bfloat16, device=dev)
            ref_fn = (lambda: torch.mm(x, w.t(), out_dtype=torch.float32)) if name in LT_F32 else (lambda: torch.mm(x, w.t()))
            ref = ref_fn().float()
            cands = []  # (label, kind, payload, run)
            for lay, cfg in LT_PIN2.get((T, name), []):
                wt = None
                if lay & 2:
                    wt = st["lt_wt"].get(wn)
                    if wt is None:
                        wt = w.t().contiguous()
                h = lt.lt2_add(T, N, K, name in LT_F32, lay, cfg, LT_WS_BYTES)
                if h >= 0:
                    cands.append((f"lt2 lay{lay} {cfg[1]}/{cfg[5]}/{cfg[8]}", "lt2", (h, wt),
                                  (lambda h=h, wt=wt: lt.lt2_run(h, x, w, wt if wt is not None else w, out, st["lt_ws"]))))
            if (T, name) in LT_PIN:
                pid = lt.lt_plan(T, N, K, name in LT_F32, LT_WS_BYTES, 32)
                a = _lt_pin_index(lt, pid, LT_PIN[(T, name)])
                if a >= 0:
                    cands.append((f"pin{LT_PIN[(T, name)]}", "lt", (pid, a),
                                  (lambda pid=pid, a=a: lt.lt_run(pid, a, x, w, out, st["lt_ws"]))))
            ok = []
            for label, kind, payload, run in cands:
                try:
                    run()
                    torch.cuda.synchronize()
                    err = float((out.float() - ref).abs().max() / ref.abs().max().clamp_min(1e-6))
                except Exception as exc:  # noqa: BLE001
                    print(f"LT T={T} {name} {label}: failed {repr(exc)[:100]}", flush=True)
                    continue
                if err < 2e-2:
                    ok.append((label, kind, payload, run))
            if ok:
                tref = []
                tc = {i: [] for i in range(len(ok))}
                for _ in range(3):
                    tref.append(_lt_cold_time(ref_fn, flush))
                    for i, (_, _, _, run) in enumerate(ok):
                        tc[i].append(_lt_cold_time(run, flush))
                mref = min(tref)
                best = min(range(len(ok)), key=lambda i: min(tc[i]))
                tb = min(tc[best])
                print(f"LT T={T} {name}: torch.mm {mref:.1f}us; best {ok[best][0]} {tb:.1f}us (x{mref / tb:.3f})", flush=True)
                if tb < mref * LT_MIN_GAIN:
                    kind, payload = ok[best][1], ok[best][2]
                    choice[(T, name)] = (kind, payload)
                    if kind == "lt2" and payload[1] is not None:
                        st["lt_wt"][wn] = payload[1]
            del x, out
        del flush
        torch.cuda.empty_cache()
    except Exception as exc:  # noqa: BLE001
        print("LT tuning failed:", repr(exc)[:300], flush=True)
        choice = {}
    return choice


def _mm(st, x, name):
    """x [T, K] @ W[N, K]^T (bf16) with the pinned cuBLASLt algorithm chosen for this (T, gemm), else torch.mm."""
    w = st[LT_NAMES[name]]
    ch = st["lt_choice"].get((x.shape[0], name))
    if ch is None:
        return torch.mm(x, w.t(), out_dtype=torch.float32) if name in LT_F32 else torch.mm(x, w.t())
    out = torch.empty((x.shape[0], w.shape[0]), dtype=torch.float32 if name in LT_F32 else torch.bfloat16, device=x.device)
    lt = st["lt"]
    if ch[0] == "lt2":
        h, wt = ch[1]
        lt.lt2_run(h, x, w, wt if wt is not None else w, out, st["lt_ws"])
    else:
        lt.lt_run(ch[1][0], ch[1][1], x, w, out, st["lt_ws"])
    return out


def prepare(weights):
    dev = weights["qkv_gate"].device
    router = weights["router"]
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    a1, b1 = _residual_coefficients(weights["attn_residual_gate"])
    a2, b2 = _residual_coefficients(weights["ffn_residual_gate"])
    st = {
        "qkv_gate": weights["qkv_gate"].contiguous(),
        "o": weights["o"].contiguous(),
        "pooler": weights["pooler"].contiguous(),
        "unpooler": weights["unpooler"].contiguous(),
        "router_hl_t": torch.cat([hi.t(), lo.t()], 1).contiguous(),
        "pooler_router": torch.cat([weights["pooler"], hi, lo], 0).contiguous(),  # [4096 + 512, 8192]: small-T fused GEMM
        "router_bias": weights["router_bias"].float().contiguous(),
        "a1": a1, "b1": b1, "a2": a2, "b2": b2,
        "g_pre_ffn": weights["pre_ffn_norm"].contiguous(),
        "g_pre_ffn_raw": weights["pre_ffn_norm"].contiguous(), "g_post_ffn_raw": weights["post_ffn_norm"].contiguous(),
        "g_next_raw": weights["next_pre_attn_norm"].contiguous(),
        "g_pre_expert": weights["pre_expert_norm"].contiguous(),
        "g_post_expert": weights["post_expert_norm"].contiguous(),
        "g_post_ffn": weights["post_ffn_norm"].contiguous(),
        "g_next": weights["next_pre_attn_norm"].contiguous(),
        "w13": weights["w13"].contiguous(), "w13_sf": weights["w13_sf"].contiguous(),
        "w13_gs": weights["w13_gs"].float().contiguous(),
        "w2": weights["w2"].contiguous(), "w2_sf": weights["w2_sf"].contiguous(),
        "w2_gs": weights["w2_gs"].float().contiguous(),
        "inv_freq": (1.0 / (ROPE_THETA ** (torch.arange(0, 64, 2, device=dev).float() / 64))).contiguous(),
        "bufs": {},
        "side": torch.cuda.Stream(dev),
        "nsm": torch.cuda.get_device_properties(dev).multi_processor_count,
    }
    st["cuda_moe"] = scales_ok(weights["w13_sf"]) and scales_ok(weights["w2_sf"])
    if st["cuda_moe"]:
        st.update(repack(weights))
        _moe_ext()
    _att_ext()
    _ats_ext()
    _qkt_ext()
    st["lt_choice"] = _init_lt(st, dev)
    return st


def _attn_nsplit(B, L, window, s_max):
    base = triton.cdiv(L, 24) * B * 2
    if window:  # short key ranges: split only when the CTAs would not fill one wave
        return 2 if base * 2 <= 145 else 1
    for n in range(1, 17):
        tot = base * n
        # >= ~2 waves of 132 CTAs at >= 90% wave efficiency (uneven CTA lengths balance out), unless chunks get short
        if (tot >= 238 and tot / (triton.cdiv(tot, 132) * 132) >= 0.9) or s_max / n < 4096:
            return n
    return 16


def _attn_bufs(state, B, L, window, cap, dev):
    key = ("attn", B, L, window, cap)
    b = state["bufs"].get(key)
    if b is None:
        s_max = (window - 1 + L) if window else cap
        spad = triton.cdiv(s_max, 128) * 128 + 128
        rpad = triton.cdiv(L * 8, 192) * 192
        nsplit = _attn_nsplit(B, L, window, s_max)
        T = B * L
        b = {"S_max": s_max, "Spad": spad, "Rpad": rpad, "nsplit": nsplit,
             "q8": torch.empty(B * 2 * rpad * 64, device=dev, dtype=torch.uint8),
             "klin": torch.empty(B * 2 * spad * 64, device=dev, dtype=torch.uint8),
             "vlin": torch.empty(B * 2 * spad * 64, device=dev, dtype=torch.uint8),
             "po": torch.empty((nsplit, T, 16, 64) if nsplit > 1 else (1,), device=dev, dtype=torch.float32),
             "plse": torch.empty((nsplit, T, 16) if nsplit > 1 else (1,), device=dev, dtype=torch.float32)}
        state["bufs"][key] = b
    return b


def _moe_triton(state, ids, tw, p, local_start, T, dev):
    local = (ids.long() - local_start.long()) % N_EXPERTS
    key = torch.where(local < LOCAL_EXPERTS, local, LOCAL_EXPERTS).view(-1)
    order = torch.argsort(key, stable=True)
    counts = torch.zeros(LOCAL_EXPERTS + 1, device=dev, dtype=torch.int64)
    counts.scatter_add_(0, key, torch.ones_like(key))
    seg = (torch.cumsum(counts, 0) - counts)[:LOCAL_EXPERTS].to(torch.int32)
    cnt = counts[:LOCAL_EXPERTS].to(torch.int32)
    BM = 64
    tiles = torch.zeros(LOCAL_EXPERTS + 1, device=dev, dtype=torch.int32)
    tiles[1:] = torch.cumsum((cnt + BM - 1) // BM, 0).to(torch.int32)
    tok = (order // 8).to(torch.int32)
    inv = torch.empty(T * 8, device=dev, dtype=torch.int64)
    inv[order] = torch.arange(T * 8, device=dev)
    inv = torch.where(key < LOCAL_EXPERTS, inv, -1).to(torch.int32)
    max_tiles = triton.cdiv(T * 8, BM) + LOCAL_EXPERTS
    inter = torch.empty((T * 8, D_EXPERT), device=dev, dtype=torch.bfloat16)
    _moe_gemm1_kernel[(max_tiles, D_EXPERT // 64)](p, tok, state["w13"], state["w13_sf"], state["w13_gs"], cnt, seg,
                                                   tiles, inter, BLOCK_M=BM, BLOCK_N=64, BLOCK_K=64, num_warps=4,
                                                   num_stages=3)
    y = torch.empty((T * 8, D_EXPERT), device=dev, dtype=torch.bfloat16)
    ss = torch.empty((T * 8, 32), device=dev, dtype=torch.float32)
    _moe_gemm2_kernel[(max_tiles, D_EXPERT // 128)](inter, state["w2"], state["w2_sf"], state["w2_gs"],
                                                    state["g_post_expert"], cnt, seg, tiles, y, ss, BLOCK_M=BM,
                                                    BLOCK_N=128, BLOCK_K=64, num_warps=4, num_stages=3)
    m = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)
    _moe_combine_kernel[(T,)](y, ss, inv, tw, m, NSS=32, num_warps=8)
    return m


def _bufs(state, T, dev):
    key = T
    b = state["bufs"].get(key)
    if b is None:
        s_pad = T * 8 + 32 * 8 + NMAX
        b = {"s_pad": s_pad,
             "slot_of": torch.empty(T * 8, device=dev, dtype=torch.int32),
             "meta": torch.zeros(256, device=dev, dtype=torch.int32),
             "gcnt": torch.zeros(64 + T * 8 // 128 + 64, device=dev, dtype=torch.int32),  # route counters (self-resetting)
             "xpl": torch.empty(64 * s_pad * 128, device=dev, dtype=torch.uint8),
             "ipl": torch.empty(64 * s_pad * 128, device=dev, dtype=torch.uint8),
             "y": torch.empty((s_pad, D_EXPERT), device=dev, dtype=torch.bfloat16),
             "ss": torch.empty((s_pad, 32), device=dev, dtype=torch.float32)}
        state["bufs"][key] = b
    return b


def _moe_cuda(state, ids, tw, pr, local_start, T, dev):
    b = _bufs(state, T, dev)
    m = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)
    _moe_ext().moe_forward(ids, local_start, tw, pr, state["g_pre_expert"], state["w13q"], state["w13s"],
                              state["w13_gs"], state["w2q"], state["w2s"], state["w2_gs"], state["g_post_expert"],
                              b["slot_of"], b["meta"], b["xpl"], b["ipl"], b["y"], b["ss"], m, b["s_pad"], b["gcnt"])
    return m


def kernel_fn(data, state):
    # Learned norm vectors remain original BF16 in prepared state. Form the
    # effective FP32 gains inside this timed call, without caching them.
    gains = torch.empty((32768,), device=data["attn_input"].device, dtype=torch.float32)
    _timed_norm_gains[(64,)](state["g_pre_ffn"], state["g_pre_expert"], state["g_post_expert"],
                            state["g_post_ffn"], state["g_next"], gains, num_warps=4)
    state = dict(state)
    for key, start, end in (("g_pre_ffn", 0, 8192), ("g_pre_expert", 8192, 12288),
                            ("g_post_expert", 12288, 16384), ("g_post_ffn", 16384, 24576),
                            ("g_next", 24576, 32768)):
        state[key] = gains[start:end]
    cfg = data["config"]
    B, L, T = cfg["batch"], cfg["q_len"], cfg["tokens"]
    dev = data["attn_input"].device
    x = data["attn_input"]
    # --- attention
    rope = cfg["rope_theta"] != 0
    window = cfg["window"]
    page = cfg["page_size"]
    max_pages = data["page_table"].shape[1]
    o = torch.empty((T, 1024), device=dev, dtype=torch.bfloat16)
    ab = _attn_bufs(state, B, L, window, max_pages * page, dev)
    att = _ats_ext() if window else _att_ext()  # sliding layers: window-mask-optimized build
    main, side = torch.cuda.current_stream(), state["side"]
    # the cached prefix does not depend on this call's projection: full layers build its (long) tiles under the qkv GEMM;
    # sliding layers (<= window keys) after it, next to qkv_post (a kernel launched before the GEMM delays its start)
    big_pre = triton.cdiv(ab["S_max"], 128) * B > 2 * state["nsm"]  # long prefix: persistent builder after the GEMM
    pre_first = window == 0 and not big_pre
    pre_mode = 2 if big_pre else 0
    if pre_first:
        side.wait_stream(main)
        with torch.cuda.stream(side):
            att.kv_tiles(data["k_cache"], data["v_cache"], data["page_table"], data["seq_lens"], ab["klin"], ab["vlin"], B,
                         L, ab["Spad"], ab["S_max"], page, window, pre_mode)
    qkv = _mm(state, x, "qkv")
    if not pre_first:
        side.wait_stream(main)
        with torch.cuda.stream(side):
            att.kv_tiles(data["k_cache"], data["v_cache"], data["page_table"], data["seq_lens"], ab["klin"], ab["vlin"], B,
                         L, ab["Spad"], ab["S_max"], page, window, pre_mode)
    cuda_qkv = data["cache_loc"].dtype == torch.int64 and data["positions"].dtype in (torch.int32, torch.int64)
    if cuda_qkv and T <= 4096:
        # one kernel: q/k norm + RoPE, FP8 Q rows and cache store, and the tail tiles (new keys + the boundary tile)
        _qkt_ext().qkv_tiles(qkv, ab["q8"], data["k_cache"], data["v_cache"], data["positions"], data["cache_loc"],
                      state["inv_freq"], data["k_scale"], data["v_scale"], data["page_table"], data["seq_lens"],
                      ab["klin"], ab["vlin"], B, L, ab["Rpad"], ab["Spad"], page, window, int(rope))
        main.wait_stream(side)
    else:  # large T: warp-per-token qkv_post (more CTAs per SM) + the tail-tile builder
        if cuda_qkv:
            _moe_ext().qkv_post(qkv, ab["q8"], data["k_cache"], data["v_cache"], data["positions"], data["cache_loc"],
                                   state["inv_freq"], data["k_scale"], data["v_scale"], L, ab["Rpad"], int(rope))
        else:
            _qkv_post_kernel[(T,)](qkv, ab["q8"], data["k_cache"], data["v_cache"], data["positions"], data["cache_loc"],
                                   state["inv_freq"], data["k_scale"], data["v_scale"], float(cfg["qk_scale_factor"]), L,
                                   ab["Rpad"], ROPE=rope, num_warps=4)
        main.wait_stream(side)
        att.kv_tiles(data["k_cache"], data["v_cache"], data["page_table"], data["seq_lens"], ab["klin"], ab["vlin"], B, L,
                     ab["Spad"], ab["S_max"], page, window, 1)
    nsplit = ab["nsplit"]
    scale = float(cfg["sm_scale"]) * float(cfg["qk_scale_factor"]) * 1.4426950408889634
    att.attn_forward(ab["q8"], ab["klin"], ab["vlin"], data["seq_lens"], qkv, data["k_scale"], data["v_scale"], o, ab["po"],
                     ab["plse"], B, L, ab["Rpad"], ab["Spad"], window, nsplit, scale)
    if nsplit > 1:
        _attn_merge_kernel[(T,)](ab["po"], ab["plse"], qkv, o, data["v_scale"], T, NSPLIT=nsplit, num_warps=4)
    a = _mm(state, o, "o")
    # --- boundary 1
    rc = T >= BND_RC_MIN_T
    m0 = (not rc) and T >= BND_M0_MIN_T
    h = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
    if rc:  # first boundary keeps only the branch's rms factor; the second rebuilds the fp32 stream (16 KB bf16 read, not 32 KB)
        r1 = torch.empty((T,), device=dev, dtype=torch.float32)
        _moe_ext().boundary_rc(a, data["stream"], state["g_pre_ffn_raw"], state["a1"], state["b1"], state["g_pre_ffn_raw"],
                               data["stream"], h, 1, a, r1, state["a1"], state["b1"])
    else:
        s1 = torch.empty((T, HIDDEN), device=dev, dtype=torch.float32)
        if m0:
            _moe_ext().boundary_rc(a, data["stream"], state["g_pre_ffn_raw"], state["a1"], state["b1"], state["g_pre_ffn_raw"],
                                   s1, h, 3, a, state["a1"], state["a1"], state["b1"])
        else:
            _moe_ext().boundary1(data["stream"], a, state["a1"], state["b1"], state["g_pre_ffn"], s1, h)
    # --- router + routing on the side stream, overlapping the pooler GEMM (as SGLang does)
    ids = torch.empty((T, 8), device=dev, dtype=torch.int32)
    tw = torch.empty((T, 8), device=dev, dtype=torch.float32)
    b = _bufs(state, T, dev)
    if T > 2048:  # large T: overlap the router with the pooler GEMM; small T: its split-K GEMM is faster alone
        side.wait_stream(main)
        with torch.cuda.stream(side):
            logits = torch.mm(h, state["router_hl_t"], out_dtype=torch.float32)  # [T, 512]: hi | lo halves
            _moe_ext().route(logits, state["router_bias"], data["local_start"], ids, tw, b["slot_of"], b["meta"], b["gcnt"])
        pr = _mm(state, h, "pooler")
        main.wait_stream(side)
    else:  # small T: one GEMM for pooler | router hi | lo (fp32 out; the scatter rounds the pooler part to bf16)
        hp = _mm(state, h, "pooler_router")
        _moe_ext().route(hp[:, 4096:], state["router_bias"], data["local_start"], ids, tw, b["slot_of"], b["meta"], b["gcnt"])
        pr = hp[:, :4096]
    p = None
    if not state["cuda_moe"]:
        p = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)
        _rownorm_kernel[(T,)](pr, state["g_pre_expert"], p, N=D_EXPERT, X_ROW_STRIDE=pr.stride(0), num_warps=8)
    # --- experts
    if state["cuda_moe"]:
        m = _moe_cuda(state, ids, tw, pr, data["local_start"], T, dev)
    else:
        m = _moe_triton(state, ids, tw, p, data["local_start"], T, dev)
    # --- unpooler + boundary 2
    if T <= 8:
        f = torch.zeros((T, HIDDEN), device=dev, dtype=torch.bfloat16)
        f[:, :UNPOOL_SLICE] = torch.mm(m, state["unpooler"][:UNPOOL_SLICE].t())
    else:
        f = _mm(state, m, "unpooler")
    s2 = torch.empty((T, HIDDEN), device=dev, dtype=torch.float32)
    hid = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
    if rc:
        _moe_ext().boundary_rc(f, data["stream"], state["g_post_ffn_raw"], state["a2"], state["b2"], state["g_next_raw"], s2, hid,
                               2, a, r1, state["a1"], state["b1"])
    elif m0:
        _moe_ext().boundary_rc(f, s1, state["g_post_ffn_raw"], state["a2"], state["b2"], state["g_next_raw"], s2, hid, 0, a,
                               state["a1"], state["a1"], state["b1"])
    else:
        _moe_ext().boundary2(s1, f, state["g_post_ffn"], state["a2"], state["b2"], state["g_next"], s2, hid)
    return hid, s2, ids


@triton.jit
def _timed_norm_gains(PF, PE, QE, QF, NX, OUT):
    pid = tl.program_id(0)
    lane = tl.arange(0, 512)
    if pid < 16:
        v = tl.load(PF + pid * 512 + lane).to(tl.float32)
    elif pid < 24:
        v = tl.load(PE + (pid - 16) * 512 + lane).to(tl.float32)
    elif pid < 32:
        v = tl.load(QE + (pid - 24) * 512 + lane).to(tl.float32)
    elif pid < 48:
        v = tl.load(QF + (pid - 32) * 512 + lane).to(tl.float32)
    else:
        v = tl.load(NX + (pid - 48) * 512 + lane).to(tl.float32)
    tl.store(OUT + pid * 512 + lane, 1.0 + v)

# Eight-op FP4 layout adapted from openkernels by Lee Penkman.
# Copyright 2026 Lee Penkman. Licensed Apache-2.0; see LICENSE.lee101.
# Source: https://github.com/lee101/openkernels/blob/master/docs/fp4_dequant_survey.md
# Modified by this campaign: current a0..a3 fragment/scale assignment preserved; CPU proofs and private code-generation probes added. No production integration.

# 
#                                  Apache License
#                            Version 2.0, January 2004
#                         http://www.apache.org/licenses/
# 
#    TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION
# 
#    1. Definitions.
# 
#       "License" shall mean the terms and conditions for use, reproduction,
#       and distribution as defined by Sections 1 through 9 of this document.
# 
#       "Licensor" shall mean the copyright owner or entity authorized by
#       the copyright owner that is granting the License.
# 
#       "Legal Entity" shall mean the union of the acting entity and all
#       other entities that control, are controlled by, or are under common
#       control with that entity. For the purposes of this definition,
#       "control" means (i) the power, direct or indirect, to cause the
#       direction or management of such entity, whether by contract or
#       otherwise, or (ii) ownership of fifty percent (50%) or more of the
#       outstanding shares, or (iii) beneficial ownership of such entity.
# 
#       "You" (or "Your") shall mean an individual or Legal Entity
#       exercising permissions granted by this License.
# 
#       "Source" form shall mean the preferred form for making modifications,
#       including but not limited to software source code, documentation
#       source, and configuration files.
# 
#       "Object" form shall mean any form resulting from mechanical
#       transformation or translation of a Source form, including but
#       not limited to compiled object code, generated documentation,
#       and conversions to other media types.
# 
#       "Work" shall mean the work of authorship, whether in Source or
#       Object form, made available under the License, as indicated by a
#       copyright notice that is included in or attached to the work
#       (an example is provided in the Appendix below).
# 
#       "Derivative Works" shall mean any work, whether in Source or Object
#       form, that is based on (or derived from) the Work and for which the
#       editorial revisions, annotations, elaborations, or other modifications
#       represent, as a whole, an original work of authorship. For the purposes
#       of this License, Derivative Works shall not include works that remain
#       separable from, or merely link (or bind by name) to the interfaces of,
#       the Work and Derivative Works thereof.
# 
#       "Contribution" shall mean any work of authorship, including
#       the original version of the Work and any modifications or additions
#       to that Work or Derivative Works thereof, that is intentionally
#       submitted to Licensor for inclusion in the Work by the copyright owner
#       or by an individual or Legal Entity authorized to submit on behalf of
#       the copyright owner. For the purposes of this definition, "submitted"
#       means any form of electronic, verbal, or written communication sent
#       to the Licensor or its representatives, including but not limited to
#       communication on electronic mailing lists, source code control systems,
#       and issue tracking systems that are managed by, or on behalf of, the
#       Licensor for the purpose of discussing and improving the Work, but
#       excluding communication that is conspicuously marked or otherwise
#       designated in writing by the copyright owner as "Not a Contribution."
# 
#       "Contributor" shall mean Licensor and any individual or Legal Entity
#       on behalf of whom a Contribution has been received by Licensor and
#       subsequently incorporated within the Work.
# 
#    2. Grant of Copyright License. Subject to the terms and conditions of
#       this License, each Contributor hereby grants to You a perpetual,
#       worldwide, non-exclusive, no-charge, royalty-free, irrevocable
#       copyright license to reproduce, prepare Derivative Works of,
#       publicly display, publicly perform, sublicense, and distribute the
#       Work and such Derivative Works in Source or Object form.
# 
#    3. Grant of Patent License. Subject to the terms and conditions of
#       this License, each Contributor hereby grants to You a perpetual,
#       worldwide, non-exclusive, no-charge, royalty-free, irrevocable
#       (except as stated in this section) patent license to make, have made,
#       use, offer to sell, sell, import, and otherwise transfer the Work,
#       where such license applies only to those patent claims licensable
#       by such Contributor that are necessarily infringed by their
#       Contribution(s) alone or by combination of their Contribution(s)
#       with the Work to which such Contribution(s) was submitted. If You
#       institute patent litigation against any entity (including a
#       cross-claim or counterclaim in a lawsuit) alleging that the Work
#       or a Contribution incorporated within the Work constitutes direct
#       or contributory patent infringement, then any patent licenses
#       granted to You under this License for that Work shall terminate
#       as of the date such litigation is filed.
# 
#    4. Redistribution. You may reproduce and distribute copies of the
#       Work or Derivative Works thereof in any medium, with or without
#       modifications, and in Source or Object form, provided that You
#       meet the following conditions:
# 
#       (a) You must give any other recipients of the Work or
#           Derivative Works a copy of this License; and
# 
#       (b) You must cause any modified files to carry prominent notices
#           stating that You changed the files; and
# 
#       (c) You must retain, in the Source form of any Derivative Works
#           that You distribute, all copyright, patent, trademark, and
#           attribution notices from the Source form of the Work,
#           excluding those notices that do not pertain to any part of
#           the Derivative Works; and
# 
#       (d) If the Work includes a "NOTICE" text file as part of its
#           distribution, then any Derivative Works that You distribute must
#           include a readable copy of the attribution notices contained
#           within such NOTICE file, excluding those notices that do not
#           pertain to any part of the Derivative Works, in at least one
#           of the following places: within a NOTICE text file distributed
#           as part of the Derivative Works; within the Source form or
#           documentation, if provided along with the Derivative Works; or,
#           within a display generated by the Derivative Works, if and
#           wherever such third-party notices normally appear. The contents
#           of the NOTICE file are for informational purposes only and
#           do not modify the License. You may add Your own attribution
#           notices within Derivative Works that You distribute, alongside
#           or as an addendum to the NOTICE text from the Work, provided
#           that such additional attribution notices cannot be construed
#           as modifying the License.
# 
#       You may add Your own copyright statement to Your modifications and
#       may provide additional or different license terms and conditions
#       for use, reproduction, or distribution of Your modifications, or
#       for any such Derivative Works as a whole, provided Your use,
#       reproduction, and distribution of the Work otherwise complies with
#       the conditions stated in this License.
# 
#    5. Submission of Contributions. Unless You explicitly state otherwise,
#       any Contribution intentionally submitted for inclusion in the Work
#       by You to the Licensor shall be under the terms and conditions of
#       this License, without any additional terms or conditions.
#       Notwithstanding the above, nothing herein shall supersede or modify
#       the terms of any separate license agreement you may have executed
#       with Licensor regarding such Contributions.
# 
#    6. Trademarks. This License does not grant permission to use the trade
#       names, trademarks, service marks, or product names of the Licensor,
#       except as required for reasonable and customary use in describing the
#       origin of the Work and reproducing the content of the NOTICE file.
# 
#    7. Disclaimer of Warranty. Unless required by applicable law or
#       agreed to in writing, Licensor provides the Work (and each
#       Contributor provides its Contributions) on an "AS IS" BASIS,
#       WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
#       implied, including, without limitation, any warranties or conditions
#       of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
#       PARTICULAR PURPOSE. You are solely responsible for determining the
#       appropriateness of using or redistributing the Work and assume any
#       risks associated with Your exercise of permissions under this License.
# 
#    8. Limitation of Liability. In no event and under no legal theory,
#       whether in tort (including negligence), contract, or otherwise,
#       unless required by applicable law (such as deliberate and grossly
#       negligent acts) or agreed to in writing, shall any Contributor be
#       liable to You for damages, including any direct, indirect, special,
#       incidental, or consequential damages of any character arising as a
#       result of this License or out of the use or inability to use the
#       Work (including but not limited to damages for loss of goodwill,
#       work stoppage, computer failure or malfunction, or any and all
#       other commercial damages or losses), even if such Contributor
#       has been advised of the possibility of such damages.
# 
#    9. Accepting Warranty or Additional Liability. While redistributing
#       the Work or Derivative Works thereof, You may choose to offer,
#       and charge a fee for, acceptance of support, warranty, indemnity,
#       or other liability obligations and/or rights consistent with this
#       License. However, in accepting such obligations, You may act only
#       on Your own behalf and on Your sole responsibility, not on behalf
#       of any other Contributor, and only if You agree to indemnify,
#       defend, and hold each Contributor harmless for any liability
#       incurred by, or claims asserted against, such Contributor by reason
#       of your accepting any such warranty or additional liability.
# 
#    END OF TERMS AND CONDITIONS
# 
#    APPENDIX: How to apply the Apache License to your work.
# 
#       To apply the Apache License to your work, attach the following
#       boilerplate notice, with the fields enclosed by brackets "[]"
#       replaced with your own identifying information. (Don't include
#       the brackets!)  The text should be enclosed in the appropriate
#       comment syntax for the file format. We also recommend that a
#       file or class name and description of purpose be included on the
#       same "printed page" as the copyright notice for easier
#       identification within third-party archives.
# 
#    Copyright [yyyy] [name of copyright owner]
# 
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
# 
#        http://www.apache.org/licenses/LICENSE-2.0
# 
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.

# Lossless packed-code-only experiment. Lee Penkman, Apache-2.0.
# https://github.com/lee101/openkernels/blob/master/docs/fp4_dequant_survey.md
# Original scale bytes, BF16 multiplies, schedules and fallback are preserved.
_LEE8_MOE_EXT = None
_LEE8_MOE_LOCK = threading.Lock()
_LEE8_CODE_MAPPING = [[6, 6], [7, 7], [8, 8], [15, 15], [22, 22], [23, 23], [24, 24], [31, 31], [2, 28], [3, 29], [4, 30], [11, 5], [18, 12], [19, 13], [20, 14], [27, 21], [12, 25], [13, 26], [14, 27], [21, 2], [28, 9], [29, 10], [30, 11], [5, 18], [0, 4], [9, 0], [10, 1], [17, 3], [16, 20], [25, 16], [26, 17], [1, 19]]
_LEE8_MOE_CUDA = _MOE_CUDA.replace('  const uint32_t r0 = W & M;\n  const uint32_t r1 = (W << 4) & M;\n  const uint32_t r2 = __funnelshift_r(W, W, 6) & M;\n  const uint32_t r3 = (__funnelshift_r(W, W, 2) & 0x81808180u) | ((W << 6) & 0x00400040u);', '  // Lee Penkman, Apache-2.0: lossless eight-op FP4 placement.\n  const uint32_t r0 = W & M;\n  const uint32_t r1 = __funnelshift_l(W, W, 10) & M;\n  const uint32_t r2 = __funnelshift_l(W, W, 13) & M;\n  const uint32_t r3 = ((W & 0x001B001Bu) * 0x1084u) & M;')

def _lee8_moe_ext():
    global _LEE8_MOE_EXT
    with _LEE8_MOE_LOCK:
        if _LEE8_MOE_EXT is None:
            src = _LEE8_MOE_CUDA.replace("@@WGMMA@@", "".join(_wgmma_fn(n) for n in (32,64,96,128)))
            tag = hashlib.sha1((src + _MOE_CPP).encode()).hexdigest()[:16]
            _LEE8_MOE_EXT = load_inline(name="okc_prefill_lee8_" + tag, cpp_sources=_MOE_CPP, cuda_sources=src,
                functions=["moe_forward","boundary1","boundary2","route","qkv_post","boundary_rc"],
                extra_cuda_cflags=["-O3","-gencode=arch=compute_90a,code=sm_90a","-lineinfo"], verbose=False)
        return _LEE8_MOE_EXT

def _lee8_repack_private(q):
    assert q.dtype == torch.uint8 and q.is_contiguous() and q.shape[-1] == 9216
    out = q.clone()
    # Work expert-by-expert; original 1024-byte scale tails are never written.
    for e in range(q.shape[0]):
        words = q[e,...,:8192].contiguous().view(torch.int32).to(torch.int64)
        packed = torch.zeros_like(words)
        for oldbit,newbit in _LEE8_CODE_MAPPING:
            packed |= ((words >> oldbit) & 1) << newbit
        out[e,...,:8192] = packed.to(torch.int32).view(torch.uint8)
    return out

_lee8_parent_prepare = prepare
def prepare(weights):
    state = _lee8_parent_prepare(weights)
    if state["cuda_moe"]:
        ext = _lee8_moe_ext()
        w13q = _lee8_repack_private(state["w13q"])
        w2q = _lee8_repack_private(state["w2q"])
        state["lee8_moe"] = {"ext":ext,"w13q":w13q,"w2q":w2q}
    return state

_lee8_parent_moe_cuda = _moe_cuda
def _moe_cuda(state, ids, tw, pr, local_start, T, dev):
    private = state.get("lee8_moe")
    if private is None:
        return _lee8_parent_moe_cuda(state, ids, tw, pr, local_start, T, dev)
    b = _bufs(state,T,dev)
    m = torch.empty((T,D_EXPERT), device=dev, dtype=torch.bfloat16)
    private["ext"].moe_forward(ids,local_start,tw,pr,state["g_pre_expert"],private["w13q"],state["w13s"],
        state["w13_gs"],private["w2q"],state["w2s"],state["w2_gs"],state["g_post_expert"],
        b["slot_of"],b["meta"],b["xpl"],b["ipl"],b["y"],b["ss"],m,b["s_pad"],b["gcnt"])
    return m
