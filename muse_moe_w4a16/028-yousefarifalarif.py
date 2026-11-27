# okc: problem=muse_moe_w4a16
"""Routed experts as one persistent CUDA kernel (v1: the simple correct version).

prepare() repacks every expert's NVFP4 weights, losslessly, into the order the kernel's mma.sync
fragments read them: per (expert, 16-row tile, warp) a 4608-byte block of E2M1 codes (32 bits per
thread per k16 step, bits placed so 4 bf16x2 registers come out with 9 ALU ops) followed by the
E4M3 block scales (unchanged bytes, reordered). W13's tiles hold 8 gate rows and the 8 matching
up rows, so SwiGLU happens in the tile's epilogue. Codes and scales stay bit-exact.

kernel_fn launches one kernel with one CTA per SM (all co-resident):
  phase 0  every CTA builds the per-expert token lists from topk_ids in shared memory
  phase 1  h = x @ W13^T over (expert, 16-row tile) items split evenly across CTAs; the 8 warps
           split K; inter = silu(gate) * up, stored bf16; a per-expert counter counts done tiles
  phase 2  y = inter @ W2^T once that expert's counter is full; y * (1 + w) in fp32 to a buffer,
           and its sum of squares per (token, expert) by atomics
  barrier  then out[t] = sum over t's local experts of weight * rsqrt(mean(y^2) + eps) * y.
Dequantization is exact: e2m1 * e4m3 fits bf16 (biased by 2^-62, undone with the global scale).
"""

import os
from typing import TypedDict

import torch
from torch.utils.cpp_extension import load_inline

from nvfp4 import dequantize

DEBUG = False


class Weights(TypedDict):
    w13: torch.Tensor          # uint8 [256, 2I, H/2], gate rows [0, I) then up rows [I, 2I), packed E2M1
    w13_sf: torch.Tensor       # float8_e4m3fn [256, 2I, H/16]
    w13_gs: torch.Tensor       # float32 [256]
    w2: torch.Tensor           # uint8 [256, H, I/2]
    w2_sf: torch.Tensor        # float8_e4m3fn [256, H, I/16]
    w2_gs: torch.Tensor        # float32 [256]
    post_norm_w: torch.Tensor  # bfloat16 [H], the post-expert RMSNorm's weight (applied as 1 + w)


class Config(TypedDict):
    bs: int
    d_hidden: int
    d_expert: int
    n_experts: int
    local_start: int
    local_count: int
    top_k: int
    sharding: str


class Inputs(TypedDict):
    hidden_states: torch.Tensor  # bfloat16 [M, H]
    topk_ids: torch.Tensor       # int32 [M, 8], global expert ids (0-255)
    topk_weights: torch.Tensor   # float32 [M, 8]
    config: Config


H = 4096
MAX_BS = 2048   # token lists live in shared memory: 8 * MAX_BS uint16
BIG_MINBS = int(__import__("os").environ.get("BIG_MINBS", 32))  # moe_big (M-split) from this batch size up
BIG_MAXBS = 512  # ... to this one (its phase-0 scratch and sorted buffers)
SMALL_MAXBS = 31  # moe_small up to this batch size (bs 32: moe_big, ~6% faster on the H200 proxy)
SMALL_RMAX = 6  # its ring in stages of 18 KB (fewer when the token rows need the room)

CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define NW 8                 // warps per CTA, each takes 1/8 of K
#define NT (NW * 32)
#define KD 4096
#define TC 16                // tokens per chunk (two n8 tiles)
#define BST (KD + 8)         // smem row stride in bf16 (16 bytes of pad: conflict-free ldmatrix)
#define WBLK 4608            // per (tile, warp): 4096 code bytes + 512 scale bytes
#define ITEMB (NW * WBLK)    // one 16-row tile of one expert
#define RED_FLOATS (NW * 2 * 32 * 4)

struct Params {
  CUtensorMap tmx[5], tmi[5];  // xs and inter (expert-sorted rows), boxes of 64 x {8..128} rows
  const __nv_bfloat16* x; const int* ids; const float* tw;
  const uint8_t* w13; const uint8_t* w2; const float* gs13; const float* gs2;
  const __nv_bfloat16* pw;
  __nv_bfloat16* out; __nv_bfloat16* inter; float* ybuf; float* ss; int* sync;
  __nv_bfloat16* xs;
  int bs, lstart, lcount;
  long long* dbg;  // BGDBG timing stamps, 16 per CTA
};

__device__ __forceinline__ uint32_t rotr(uint32_t x, uint32_t s) { return __funnelshift_r(x, x, s); }
__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
  uint32_t d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d;
}
__device__ __forceinline__ uint32_t madlo(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d; asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d;
}
__device__ __forceinline__ uint32_t madhi(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d; asm("mad.hi.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d;
}
// bf16x2 multiply by one half of s, broadcast (ptxas folds the broadcast into HMUL2's operand)
__device__ __forceinline__ uint32_t bmul_lo(uint32_t a, uint32_t s) {
  const __nv_bfloat162 x = *reinterpret_cast<const __nv_bfloat162*>(&a), y = *reinterpret_cast<const __nv_bfloat162*>(&s);
  const __nv_bfloat162 r = __hmul2(x, __low2bfloat162(y));
  return *reinterpret_cast<const uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul_hi(uint32_t a, uint32_t s) {
  const __nv_bfloat162 x = *reinterpret_cast<const __nv_bfloat162*>(&a), y = *reinterpret_cast<const __nv_bfloat162*>(&s);
  const __nv_bfloat162 r = __hmul2(x, __high2bfloat162(y));
  return *reinterpret_cast<const uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t prmt0(uint32_t a, uint32_t sel) {
  uint32_t d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(0u), "r"(sel)); return d;
}
// One k16 step's A fragment from its 32-bit code word w (8 E2M1 codes) and the scale word swd
// (bytes: rows g and g+8 for an even step, then for the odd one). Each register's halves come out
// as e2m1 * 2^-126 with sign at bit 15, exponent at 8..7, mantissa at 6 (and +16): w masked as it
// is, rotated by 4 and by 10, and two rotations combined (9 ALU ops). The scale byte becomes bf16
// (scale * 2^64; the 2^-62 product bias is undone with the global scale) in one PRMT + IMAD, both
// rows in one register, broadcast per half in the HMUL2s.
__device__ __forceinline__ void dq_frag(uint32_t w, uint32_t swd, int odd, uint32_t* a) {
  const uint32_t M = 0x81C081C0u;
  const uint32_t s2 = madlo(prmt0(swd, odd ? 0x4342u : 0x4140u), 16u, 0x5C005C00u);  // (row g, row g+8)
  a[0] = bmul_lo(w & M, s2);
  a[1] = bmul_hi(rotr(w, 4) & M, s2);
  a[2] = bmul_lo(rotr(w, 10) & M, s2);
  a[3] = bmul_hi((rotr(w, 14) & 0x00400040u) | (rotr(w, 6) & 0x81808180u), s2);
}
// dq_frag for moe_big, whose copy of the weights stores each scale word w' with the even k-step's
// two bytes at bits 4..11 and 20..27 and the odd step's at 12..19 and 28..3 (rotated): the
// bf16x2 scales are then w' & 0x0FF00FF0 | bias and the same of rotr(w', 8), 3 ops per 2 steps.
// bias 0x5000 makes them scale * 2^40 (the 2^-86 product bias is undone with the global scale).
// The bias comes from constant memory, so the mask and the OR stay one LOP3 (with an immediate
// bias ptxas splits them, as LOP3 takes one immediate).
__constant__ uint32_t c_sbias = 0x50005000u;
__device__ __forceinline__ uint32_t big_scale(uint32_t wp, int odd) {
  uint32_t d;
  asm("lop3.b32 %0, %1, 0x0FF00FF0, %2, 0xEA;" : "=r"(d) : "r"(odd ? rotr(wp, 8) : wp), "r"(c_sbias));
  return d;
}
// Shift multipliers for dq_frag_s's IMADs. In constant memory (writable, so ptxas can't fold them):
// the shifts then stay IMADs on the FMA pipe instead of becoming LEA / SHF on the ALU pipe, which
// the masks, the rotation and the scales keep busy.
__constant__ uint32_t c_mul[3] = {4u, 64u, 16u};
// moe_big's code words use moe_small's XOR layout (_sm_xor_words, l8-poly's r3): register k is
// T & (w ^ w << 2), T & (w ^ w << 6), T & rotl(w, 8), T & rotl(w, 12), T = 0x81C081C0 (4 masks,
// 2 rotations, 2 IMADs: 12 ops per word with the scales, the v18 layout's 13.5)
__device__ __forceinline__ void dq_frag_s(uint32_t w, uint32_t s2, uint32_t* a) {
  const uint32_t v1 = w * c_mul[0], v2 = w * c_mul[1];
  a[0] = bmul_lo((w ^ v1) & 0x81C081C0u, s2);
  a[1] = bmul_hi((w ^ v2) & 0x81C081C0u, s2);
  a[2] = bmul_lo(__funnelshift_l(w, w, 8) & 0x81C081C0u, s2);
  a[3] = bmul_hi(__funnelshift_l(w, w, 12) & 0x81C081C0u, s2);
}
__device__ __forceinline__ uint4 ldg_stream(const void* p) {
  uint4 r;
  asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm4(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void cpa16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src));
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v; asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}

// One item: this warp's 32 k16 steps of a 16-row tile against NTILE n8 tiles of tokens in smem.
// cw: 8 x 16 B of codes (4 k-steps each); sw: 4 x 16 B of scales (8 k-steps x rows g, g+8).
template <int NTILE>
__device__ __forceinline__ void item_mma(const uint4* cw, const uint4* sw, uint32_t baddr, float (*acc)[4]) {
  static_assert(NTILE >= 1 && NTILE <= 2, "");
  uint32_t b[NTILE][4];  // ldmatrix.x4: k-steps s and s+1 of one n8 tile
#pragma unroll
  for (int q = 0; q < 8; ++q) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int s = q * 4 + i;
      const uint32_t w = (&cw[q].x)[i];
      const uint32_t swd = (&sw[s >> 3].x)[(s & 7) >> 1];
      uint32_t a[4];
      dq_frag(w, swd, s & 1, a);
      if ((s & 1) == 0) {
#pragma unroll
        for (int t = 0; t < NTILE; ++t) ldsm4(b[t], baddr + t * 8 * BST * 2 + s * 32);
      }
#pragma unroll
      for (int t = 0; t < NTILE; ++t) mma16816(acc[t], a, b[t][(s & 1) * 2], b[t][(s & 1) * 2 + 1]);
    }
  }
}

template <int PH>
__device__ __forceinline__ void run_phase(const Params& P, uint8_t* smem, const int* s_cnt, const int* s_off,
                                          const int* s_texp, int D) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __nv_bfloat16* Bs = reinterpret_cast<__nv_bfloat16*>(smem);
  float* red = reinterpret_cast<float*>(smem + TC * BST * 2);
  const uint16_t* lst = reinterpret_cast<const uint16_t*>(red + RED_FLOATS);
  const uint32_t bs_addr = (uint32_t)__cvta_generic_to_shared(Bs);
  // this lane's ldmatrix row address: token row lane%8, k offset 8*(lane/8), plus this warp's K slice
  const uint32_t baddr = bs_addr + (lane & 7) * BST * 2 + (lane >> 3) * 16 + warp * 32 * 32;
  const int TPE = PH == 1 ? 512 : 256;
  const long long T = (long long)D * TPE;
  const int i0 = (int)((long long)blockIdx.x * T / gridDim.x);
  const int i1 = (int)((long long)(blockIdx.x + 1) * T / gridDim.x);
  const uint8_t* wbase = PH == 1 ? P.w13 : P.w2;
  for (int i = i0; i < i1;) {
    const int d = i / TPE, e = s_texp[d];
    const int a = i - d * TPE, b = min(i1 - d * TPE, TPE);
    const int n = s_cnt[e];
    const uint16_t* L = lst + s_off[e];
    const int eg = P.lstart + e;
    const float gsc = (PH == 1 ? P.gs13[eg] : P.gs2[eg]) * 0x1p62f;
    if (PH == 2) {
      if (tid == 0) {
        while (ld_acquire(P.sync + e) < 512) __nanosleep(32);
      }
      __syncthreads();
    }
    const uint8_t* ebase = wbase + (size_t)eg * TPE * ITEMB + warp * WBLK;
    for (int c0 = 0; c0 < n; c0 += TC) {
      const int nc = min(TC, n - c0);
      __syncthreads();  // previous chunk's readers are done with Bs
      for (int idx = tid; idx < nc * (KD / 8); idx += NT) {
        const int j = idx / (KD / 8), part = idx % (KD / 8);
        const int p = L[c0 + j];
        const __nv_bfloat16* src = PH == 1 ? P.x + (size_t)(p >> 3) * KD : P.inter + (size_t)p * KD;
        cpa16(bs_addr + (j * BST + part * 8) * 2, src + part * 8);
      }
      asm volatile("cp.async.commit_group;");
      asm volatile("cp.async.wait_all;" ::: "memory");
      __syncthreads();
      const uint8_t* blk = ebase + (size_t)a * ITEMB;
      uint4 cw[8], sw[4];
#pragma unroll
      for (int q = 0; q < 8; ++q) cw[q] = ldg_stream(blk + (q >> 1) * 1152 + (q & 1) * 512 + lane * 16);
#pragma unroll
      for (int q = 0; q < 4; ++q) sw[q] = ldg_stream(blk + q * 1152 + 1024 + (lane >> 2) * 16);
      for (int t = a; t < b; ++t) {
        uint4 ncw[8], nsw[4];
        if (t + 1 < b) {
          const uint8_t* nb = blk + ITEMB;
#pragma unroll
          for (int q = 0; q < 8; ++q) ncw[q] = ldg_stream(nb + (q >> 1) * 1152 + (q & 1) * 512 + lane * 16);
#pragma unroll
          for (int q = 0; q < 4; ++q) nsw[q] = ldg_stream(nb + q * 1152 + 1024 + (lane >> 2) * 16);
        }
        float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
        if (nc > 8) item_mma<2>(cw, sw, baddr, acc);
        else item_mma<1>(cw, sw, baddr, acc);
        const int ntile = nc > 8 ? 2 : 1;
        for (int q = 0; q < ntile; ++q)
          *reinterpret_cast<float4*>(red + ((warp * 2 + q) * 32 + lane) * 4) =
              make_float4(acc[q][0], acc[q][1], acc[q][2], acc[q][3]);
        __syncthreads();
        if (PH == 1) {
          if (tid < 128) {
            const int j = tid >> 3, cc = tid & 7;
            if (j < nc) {
              const int q = j >> 3, jj = j & 7, ln = cc * 4 + (jj >> 1), odd = jj & 1;
              float gt = 0.f, up = 0.f;
#pragma unroll
              for (int w = 0; w < NW; ++w) {
                const float* r = red + ((w * 2 + q) * 32 + ln) * 4;
                gt += r[odd];
                up += r[2 + odd];
              }
              gt *= gsc; up *= gsc;
              const float v = gt / (1.f + __expf(-gt)) * up;
              const int p = L[c0 + j];
              P.inter[(size_t)p * KD + 8 * t + cc] = __float2bfloat16(v);
            }
          }
        } else {
          const int j = tid >> 4, r = tid & 15;
          const bool valid = j < nc;
          float yp = 0.f;
          int p = 0;
          if (valid) {
            const int q = j >> 3, jj = j & 7, ln = (r & 7) * 4 + (jj >> 1), idx = (r >> 3) * 2 + (jj & 1);
            float sum = 0.f;
#pragma unroll
            for (int w = 0; w < NW; ++w) sum += red[((w * 2 + q) * 32 + ln) * 4 + idx];
            const int col = 16 * t + r;
            yp = sum * gsc * (1.f + __bfloat162float(P.pw[col]));
            p = L[c0 + j];
            P.ybuf[(size_t)p * KD + col] = yp;
          }
          float sq = yp * yp;
          sq += __shfl_xor_sync(0xffffffffu, sq, 8);
          sq += __shfl_xor_sync(0xffffffffu, sq, 4);
          sq += __shfl_xor_sync(0xffffffffu, sq, 2);
          sq += __shfl_xor_sync(0xffffffffu, sq, 1);
          if (valid && r == 0) atomicAdd(P.ss + p, sq);
        }
        __syncthreads();
        blk += ITEMB;
#pragma unroll
        for (int q = 0; q < 8; ++q) cw[q] = ncw[q];
#pragma unroll
        for (int q = 0; q < 4; ++q) sw[q] = nsw[q];
      }
    }
    if (PH == 1) {
      __syncthreads();
      if (tid == 0) {
        __threadfence();
        atomicAdd(P.sync + e, b - a);
      }
    }
    i = d * TPE + b;
  }
}

// Phase 0, run by every CTA: count each local expert's (token, slot) pairs, list the touched
// experts in order (s_texp), and list each expert's pairs (lst, from s_off[e], in any order: every
// buffer is indexed by pair, so the order only has to be consistent inside a CTA).
__device__ __forceinline__ void route(const Params& P, uint16_t* lst, int* s_cnt, int* s_off, int* s_fill,
                                      int* s_texp, int* s_D) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nthr = blockDim.x;
  const int np = P.bs * 8;
  if (tid < 32) { s_cnt[tid] = 0; s_fill[tid] = 0; }
  __syncthreads();
  for (int p = tid; p < np; p += nthr) {
    const int e = P.ids[p] - P.lstart;
    if ((unsigned)e < (unsigned)P.lcount) atomicAdd(&s_cnt[e], 1);
  }
  __syncthreads();
  if (warp == 0) {
    const int c = lane < P.lcount ? s_cnt[lane] : 0;
    int incl = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += v;
    }
    s_off[lane] = incl - c;
    const unsigned m = __ballot_sync(0xffffffffu, c > 0);
    if (c > 0) s_texp[__popc(m & ((1u << lane) - 1u))] = lane;
    if (lane == 0) *s_D = __popc(m);
  }
  __syncthreads();
  for (int p = tid; p < np; p += nthr) {
    const int e = P.ids[p] - P.lstart;
    if ((unsigned)e < (unsigned)P.lcount) lst[s_off[e] + atomicAdd(&s_fill[e], 1)] = (uint16_t)p;
  }
  __syncthreads();
}

__device__ void finish(const Params& P, const uint16_t* pos);

__global__ void __launch_bounds__(NT, 1) moe_kernel(Params P) {
  extern __shared__ __align__(16) uint8_t smem[];
  __shared__ int s_cnt[32], s_off[32], s_fill[32], s_texp[32], s_D;
  uint16_t* lst = reinterpret_cast<uint16_t*>(smem + TC * BST * 2 + RED_FLOATS * 4);
  route(P, lst, s_cnt, s_off, s_fill, s_texp, &s_D);
  const int D = s_D;

  run_phase<1>(P, smem, s_cnt, s_off, s_texp, D);
  run_phase<2>(P, smem, s_cnt, s_off, s_texp, D);

  finish(P, nullptr);
}

// After phase 2: a grid barrier (all CTAs are co-resident: grid = SMs x occupancy), then each
// token's output from its experts' y' rows and sums of squares (row pos[pair], or the pair index
// when pos is null). Resets the counters it used.
__device__ void finish(const Params& P, const uint16_t* pos) {
  __shared__ float s_scl[8];
  __shared__ int s_pair[8];
  const int tid = threadIdx.x;
  __syncthreads();
  if (tid == 0) {
    volatile unsigned* gen = reinterpret_cast<volatile unsigned*>(P.sync + 33);
    unsigned* cnt = reinterpret_cast<unsigned*>(P.sync + 32);
    const unsigned g0 = *gen;
    __threadfence();
    if (atomicAdd(cnt, 1u) == gridDim.x - 1) {
      *cnt = 0;
      __threadfence();
      atomicAdd(const_cast<unsigned*>(gen), 1u);
    } else {
      while (*gen == g0) __nanosleep(32);
    }
    __threadfence();
  }
  __syncthreads();
  if (blockIdx.x == 0 && tid < 32) P.sync[tid] = 0;  // per-expert counters, for the next call
  if (blockIdx.x == 0 && tid == 32) P.sync[34] = 0;  // gather counter
  if (blockIdx.x == 0 && tid == 33) P.sync[35] = 0;  // moe_big's item queue

  for (int t = blockIdx.x; t < P.bs; t += gridDim.x) {
    if (tid < 8) {
      const int p = t * 8 + tid;
      const int e = P.ids[p] - P.lstart;
      const bool loc = (unsigned)e < (unsigned)P.lcount;
      float scl = 0.f;
      if (loc) scl = P.tw[p] * rsqrtf(__ldcg(P.ss + (pos ? (int)pos[p] : p)) * (1.f / KD) + 1e-8f);
      s_scl[tid] = scl;
      s_pair[tid] = loc ? (pos ? (int)pos[p] : p) : -1;
    }
    __syncthreads();
    if (tid < 256) {
    float acc[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) acc[k] = 0.f;
    for (int s = 0; s < 8; ++s) {
      const int p = s_pair[s];
      if (p < 0) continue;
      const float g = s_scl[s];
      const float4* src = reinterpret_cast<const float4*>(P.ybuf + (size_t)p * KD + tid * 16);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float4 v = __ldcg(src + k);
        acc[4 * k] += g * v.x; acc[4 * k + 1] += g * v.y; acc[4 * k + 2] += g * v.z; acc[4 * k + 3] += g * v.w;
      }
    }
    uint4 o[2];
    uint32_t* ow = reinterpret_cast<uint32_t*>(o);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      __nv_bfloat162 h2 = __floats2bfloat162_rn(acc[2 * k], acc[2 * k + 1]);
      ow[k] = *reinterpret_cast<uint32_t*>(&h2);
    }
    uint4* dst = reinterpret_cast<uint4*>(P.out + (size_t)t * KD + tid * 16);
    dst[0] = o[0]; dst[1] = o[1];
    }
    __syncthreads();
    if (tid < 8 && s_pair[tid] >= 0) P.ss[s_pair[tid]] = 0.f;
  }
}

// ---------------------------------------------------------------------------------------------
// Big-batch kernel: M-split items. An item is (expert, 128-row block, token pass): 8 consumer
// warps own one 16-row tile each and run over all K, so each weight is dequantized once per pass
// (a pass holds up to 128 of the expert's tokens: one pass unless the expert has more). A producer
// warp streams K in chunks through a BG_STAGES-deep ring with TMA: per stage the 8 tiles' codes
// and scales for KC values of K (bulk copies), and the pass's token rows for the same K range (2D
// tensor-map boxes, 128B-swizzled). Token rows are read from expert-sorted buffers: phase 0 gives
// every (token, expert) pair a position (pairs grouped by expert, in token order: the same in every
// CTA) and gathers x into xs in that order; phase 1 writes inter in that order. CTAs take items
// from a shared queue, longest first by cost per item (max(memory, dequant + issue, mma) for its
// token-tile count), from this call's routing.
#define BG_NC 16            // consumer warps: an item is 16 tiles of 16 rows
#define BG_THREADS ((BG_NC + 2) * 32)  // + the producer warp and the signaler warp
#define BG_STAGES 4
#define BG_STAGE 53248
#define BG_NP 64
#define BG_ACH (16 * 1152)  // a stage's codes and scales for 128 of K, all 16 tiles
#define BG_MAXBS 512
#define BG_KP 4             // phase-2 items of the last experts take KD / BG_KP of K (partial sums added
                            // into ybuf), the others all of K: short items only where the tail is
#define BG_ILV 1            // queue order: the cost order's two ends interleaved (see the plan)
#define BG_KPTAIL 4         // ... the last experts with at least BG_KPTAIL * grid phase-2 items
#define BG_SYNC_P2 192      // sync[192 + e]: phase-2 items of expert e done (its y rows complete at 64 per pass)
#define BG_SYNC_P1 64       // sync[64 + 4 e + kp]: phase-1 items of expert e done for K-part kp
#define BGDBG 0  // 1: per-CTA clock64 stamps into P.dbg (moe_dbg_run.py)
#define BXP 0    // experiments: 1 the producer copies nothing, 2 the consumers skip the math, 4 math twice
#if BGDBG
__shared__ long long s_dbg[32];  // copied to P.dbg at the end
#define DBG(i, v) do { s_dbg[i] = (v); } while (0)
#define DBGADD(i, v) do { s_dbg[i] += (v); } while (0)
#else
#define DBG(i, v) do {} while (0)
#define DBGADD(i, v) do {} while (0)
#endif

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void red_add4(float* p, float a, float b, float c, float d) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
__device__ __forceinline__ void st4(float* p, float a, float b, float c, float d) {
  asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
__device__ __forceinline__ void red_add(float* p, float v) {
#if BXP & 8  // timing experiment: plain stores instead of the reductions
  asm volatile("st.global.f32 [%0], %1;" ::"l"(p), "f"(v) : "memory");
#else
  asm volatile("red.global.add.f32 [%0], %1;" ::"l"(p), "f"(v) : "memory");
#endif
}
__device__ __forceinline__ void mb_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mb_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mb_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mb_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred p;\nMB_WAIT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra MB_WAIT_%=;\n}\n" ::"r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
// L2 policies: the weights stream through once (evict first), so the token rows, inter and ybuf
// (read and added to all through the call) stay in L2 instead of going back and forth to HBM
__device__ __forceinline__ uint64_t pol_evict_first() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint64_t pol_evict_last() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ void tma2d_hint(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;"
               ::"r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void bulk_g2s_hint(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void tma2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               ::"r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 r;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a));
  return r;
}
// wgmma (from muse_prefill_layer's moe.cu): fence / commit / wait, and the descriptor of a K-major
// operand in the 128B-swizzled layout (8-row atoms 1024 bytes apart), as the token boxes are.
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
template <int N>
__device__ __forceinline__ void fence_regs(float* r) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i])::"memory");
}
__device__ __forceinline__ uint64_t desc_sw128(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFFu) >> 4) | (1ull << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}
// wgmma_n<N>(d, a, desc): D[64 x N] += A[64 x 16] (bf16, registers) x B[16 x N] (bf16, K-major smem)
WGMMA_DEFS


// Phase 0 for moe_big, run by every CTA: per local expert its pair count (s_cnt) and first sorted
// position (s_off), the touched experts in order (s_texp), and each pair's sorted position (pos,
// 0xFFFF if not local; srt is its inverse). Ranks inside an expert follow pair order, found with
// match_any per 32-pair chunk and a scan of per-chunk counts (cc, scratch), so every CTA agrees.
#define RS_RK 4  // chunks per warp held in registers: 18 warps cover bs 288
__device__ __forceinline__ void rs_prefetch(const Params& P, int (&ev)[RS_RK]) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5, np = P.bs * 8;
#pragma unroll
  for (int k = 0; k < RS_RK; ++k) {
    const int p = (warp + k * nw) * 32 + lane;
    ev[k] = p < np ? P.ids[p] - P.lstart : -1;
  }
}
__device__ __forceinline__ void route_sorted(const Params& P, int* s_cnt, int* s_off, int* s_texp, int* s_D,
                                             uint16_t* pos, uint16_t* srt, uint16_t* cc, const int (&ev)[RS_RK]) {
  __shared__ int s_part[8][32];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
  const int np = P.bs * 8, nch = (np + 31) >> 5;
  for (int i = tid; i < nch * 32; i += blockDim.x) cc[i] = 0;
  __syncthreads();
  auto pass1 = [&](int ch, int e) {
    const bool loc = (unsigned)e < (unsigned)P.lcount;
    const unsigned peers = __match_any_sync(0xffffffffu, loc ? e : -1);
    if (loc && (peers & ((1u << lane) - 1u)) == 0) cc[ch * 32 + e] = (uint16_t)__popc(peers);
  };
#pragma unroll
  for (int k = 0; k < RS_RK; ++k)
    if (warp + k * nw < nch) pass1(warp + k * nw, ev[k]);
  for (int ch = warp + RS_RK * nw; ch < nch; ch += nw) {
    const int p = ch * 32 + lane;
    pass1(ch, p < np ? P.ids[p] - P.lstart : -1);
  }
  __syncthreads();
  if (tid < 256) {  // exclusive scan of cc[.][e] over chunks: 8 parts per expert
    const int e = tid & 31, part = tid >> 5, c0 = part * nch / 8, c1 = (part + 1) * nch / 8;
    int run = 0;
    for (int ch = c0; ch < c1; ++ch) { const int v = cc[ch * 32 + e]; cc[ch * 32 + e] = (uint16_t)run; run += v; }
    s_part[part][e] = run;
  }
  __syncthreads();
  if (warp == 0) {
    int c = 0;
#pragma unroll
    for (int part = 0; part < 8; ++part) { const int v = s_part[part][lane]; s_part[part][lane] = c; c += v; }
    if (lane >= P.lcount) c = 0;
    s_cnt[lane] = c;
    int incl = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += v;
    }
    s_off[lane] = incl - c;
    const unsigned m = __ballot_sync(0xffffffffu, c > 0);
    if (c > 0) s_texp[__popc(m & ((1u << lane) - 1u))] = lane;
    if (lane == 0) *s_D = __popc(m);
  }
  __syncthreads();
  auto pass2 = [&](int ch, int e) {
    const int p = ch * 32 + lane;
    const bool loc = (unsigned)e < (unsigned)P.lcount;
    const unsigned peers = __match_any_sync(0xffffffffu, loc ? e : -1);
    if (p < np) {
      if (loc) {
        const int part = (ch * 8) / nch;  // inverse of c0 = part * nch / 8 (largest part with c0 <= ch)
        int pp = part;
        while (pp < 7 && (pp + 1) * nch / 8 <= ch) ++pp;
        while (pp > 0 && pp * nch / 8 > ch) --pp;
        const int ps = s_off[e] + s_part[pp][e] + cc[ch * 32 + e] + __popc(peers & ((1u << lane) - 1u));
        pos[p] = (uint16_t)ps;
        srt[ps] = (uint16_t)p;
      } else {
        pos[p] = 0xFFFFu;
      }
    }
  };
#pragma unroll
  for (int k = 0; k < RS_RK; ++k)
    if (warp + k * nw < nch) pass2(warp + k * nw, ev[k]);
  for (int ch = warp + RS_RK * nw; ch < nch; ch += nw) {
    const int p = ch * 32 + lane;
    pass2(ch, p < np ? P.ids[p] - P.lstart : -1);
  }
  __syncthreads();
}

// Per touched expert (index into s_texp): passes, tokens per pass, cost per item. The CTAs take
// items from one shared queue (an atomic counter) in this order: phase 1, then phase 2, each with
// the experts by decreasing cost per item (longest first, so the last items are the short ones),
// an expert's items in a row. ord[r] is the r-th expert of that order, I[ph][r] its first item.
struct BigPlan {
  int pass[32], np[32], cost[32], ord[32], kpl[32];  // kpl: log2 of the expert's phase-2 K split
  int I[2][33];
  int kple[32];  // kpl by local expert (finish)
  int po[2][32];  // the queue's expert order per phase (index into s_texp)
};

// One item: phase, expert (index into s_texp), item k within that expert's phase.
struct BSeq {
  int ph, d, k;
};
__device__ __forceinline__ BSeq item_of(int it, const BigPlan& pl, int D) {
  BSeq q;
  q.ph = it < pl.I[0][D] ? 1 : 2;
  const int* S = pl.I[q.ph - 1];
  const int x = q.ph == 1 ? it : it - pl.I[0][D];
  int lo = 0, hi = D - 1;  // the last r with S[r] <= x
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (S[mid] <= x) lo = mid; else hi = mid - 1;
  }
  q.d = pl.po[q.ph - 1][lo];
  q.k = x - S[lo];
  return q;
}

// An item as the producer hands it to the consumers: x = sorted position of its first token,
// y = tokens | phase << 8 | tensor-map box index << 12, z = global expert | row block << 16,
// w = local expert. x < 0: no more items.
struct ItemDesc {
  int pos0, npp, ph, ri, eg, rb, e, kpl;  // kpl: log2 of the phase-2 item's K split
};
__device__ __forceinline__ int4 item_pack(const ItemDesc& d) {
  return make_int4(d.pos0, d.npp | (d.ph << 8) | (d.ri << 12) | (d.kpl << 16), d.eg | (d.rb << 16), d.e);
}
__device__ __forceinline__ ItemDesc item_unpack(int4 v) {
  ItemDesc d;
  d.pos0 = v.x; d.npp = v.y & 255; d.ph = (v.y >> 8) & 15; d.ri = (v.y >> 12) & 15; d.kpl = v.y >> 16;
  d.eg = v.z & 0xFFFF; d.rb = v.z >> 16; d.e = v.w;
  return d;
}

// Stage geometry from the expert's tokens per pass: K per stage, and the tensor-map box rows.
struct BigGeo {
  int KC, alen, R, ri;
};
__device__ __forceinline__ BigGeo geo_ri(int ri) {
  BigGeo g;
  g.ri = ri;
  g.R = 8 << g.ri;
  g.KC = g.ri <= 2 ? 256 : 128;
  g.alen = g.KC / 128 * 1152;
  return g;
}
__device__ __forceinline__ BigGeo big_geo(int npf) {
  BigGeo g;
  g.ri = npf <= 8 ? 0 : npf <= 16 ? 1 : npf <= 32 ? 2 : 3;
  g.R = 8 << g.ri;
  g.KC = g.ri <= 2 ? 256 : 128;
  g.alen = g.KC / 128 * 1152;
  return g;
}

// One item for a consumer warp, NTL n8 token tiles (the pass's tokens rounded up). With one or two
// tiles the k-steps alternate between two accumulator sets, so consecutive mmas don't wait on
// each other.
// The signaler warp counts items done (phase 1 for phase 2's producers, phase 2 for finish), off the
// consumers' path: after an item's stores the consumers leave the counter's index in g_sigq and
// arrive on named barrier 3 + jq % 4; the signaler syncs there, then fences (waiting for the stores to
// reach L2) and adds. g_sigdone: rounds the signaler has passed, so no barrier is reused early.
__shared__ int g_sigq[4];
__shared__ int g_sigdone;
__device__ __forceinline__ void sig_send(int jq, int idx) {
  if ((threadIdx.x & 31) == 0) {
    while (*reinterpret_cast<volatile int*>(&g_sigdone) < jq - 3) {}
    if (threadIdx.x == 0) g_sigq[jq & 3] = idx;
  }
  __syncwarp();
  asm volatile("bar.arrive %0, %1;" ::"r"(3 + (jq & 3)), "r"((BG_NC + 1) * 32) : "memory");
}

// With WG (3 or more tiles), each warpgroup (4 consecutive warps, 64 rows) multiplies its dequantized
// fragments by the pass's N = 8 NTL tokens with wgmma, which reads the token box from shared memory
// once per warpgroup instead of an ldmatrix per warp (the mma.sync loop's bound at 4+ tiles).
template <int NTL, bool WG = false>
__device__ __forceinline__ void big_item(const Params& P, const ItemDesc& q, uint32_t ring, uint32_t full0,
                                         uint32_t empty0, int& ks, int jq) {
#if BGDBG
  const long long tb0 = clock64();
#endif
  constexpr int NA = NTL <= 2 && !WG ? 2 : 1;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, c = lane & 3;
  const int e = q.e, eg = q.eg, npp = q.npp, rb = q.rb, pos0 = q.pos0;
  // the stage geometry follows from the tile count (the producer picks it from the same npp)
  constexpr int RI = NTL <= 1 ? 0 : NTL <= 2 ? 1 : NTL <= 4 ? 2 : 3, R = 8 << RI, KC = RI <= 2 ? 256 : 128;
  const int tt = rb * BG_NC + warp;
  // the epilogue's constants: loads issued now, used (converted) after the item's math
  float gsr;
  unsigned short pw0 = 0, pw1 = 0;
  if (q.ph == 1) {
    gsr = __ldg(P.gs13 + eg);
  } else {
    gsr = __ldg(P.gs2 + eg);
    pw0 = __ldg(reinterpret_cast<const unsigned short*>(P.pw) + 16 * tt + g);
    pw1 = __ldg(reinterpret_cast<const unsigned short*>(P.pw) + 16 * tt + g + 8);
  }
  // swizzled 16-byte chunk of this lane's ldmatrix row: k-step pair at (s & 3) == 0 or 2
  const int m = lane >> 3, r7 = lane & 7;
  const uint32_t off0 = (uint32_t)(m ^ r7) << 4, off1 = (uint32_t)((4 + m) ^ r7) << 4;
  float acc[NA][NTL][4];
#pragma unroll
  for (int a = 0; a < NA; ++a)
#pragma unroll
    for (int t = 0; t < NTL; ++t) acc[a][t][0] = acc[a][t][1] = acc[a][t][2] = acc[a][t][3] = 0.f;
  const int nch = (q.ph == 1 ? KD : KD >> q.kpl) / KC;
#if BGDBG
  const long long tl0 = clock64();
  if (threadIdx.x == 0) DBGADD(19, tl0 - tb0);
#endif
  for (int ch = 0; ch < nch; ++ch, ++ks) {
    const int slot = ks % BG_STAGES;
#if BGDBG
    const long long tw0 = clock64();
#endif
    mb_wait(full0 + 8 * slot, (ks / BG_STAGES) & 1);
#if BGDBG
    const long long tw1 = clock64();
    if (threadIdx.x == 0) { DBGADD(9, tw1 - tw0); if (WG) DBGADD(22, tw1 - tw0); }
#endif
    const uint32_t st = ring + slot * BG_STAGE;
    const uint32_t A = st + warp * 1152;
    // the stage's codes and scales for this warp, all loaded first (the math then reads only tokens)
    uint4 cw[KC / 128][3];
#pragma unroll
    for (int pc = 0; pc < KC / 128; ++pc) {
      cw[pc][0] = lds128(A + pc * BG_ACH + lane * 16);
      cw[pc][1] = lds128(A + pc * BG_ACH + 512 + lane * 16);
      cw[pc][2] = lds128(A + pc * BG_ACH + 1024 + g * 16);
    }
    if (BXP & 16) {  // timing experiment: release the stage once its codes are in registers
      __syncwarp();
      if (lane == 0) mb_arrive(empty0 + 8 * slot);
    }
    if (WG) {
      // descriptors: only the low word (start address >> 4, LBO 1) varies, by compile-time offsets
      const uint32_t dlo = (((st + KC / 128 * BG_ACH) & 0x3FFFFu) >> 4) | (1u << 16);
      constexpr uint32_t DHI = (1024 >> 4) | (1u << 30);
      float* d = &acc[0][0][0];
      uint32_t aa[2][2][4];
#pragma unroll
      for (int pc = 0; pc < ((BXP & 2) ? 0 : KC / 128); ++pc) {
        const uint4 c0 = cw[pc][0], c1 = cw[pc][1], sc = cw[pc][2];
#pragma unroll
        for (int ip = 0; ip < 4; ++ip) {
          const uint32_t w0 = ip == 0 ? c0.x : ip == 1 ? c0.z : ip == 2 ? c1.x : c1.z;
          const uint32_t w1 = ip == 0 ? c0.y : ip == 1 ? c0.w : ip == 2 ? c1.y : c1.w;
          const uint32_t swd = ip == 0 ? sc.x : ip == 1 ? sc.y : ip == 2 ? sc.z : sc.w;
          dq_frag_s(w0, big_scale(swd, 0), aa[ip & 1][0]);
          dq_frag_s(w1, big_scale(swd, 1), aa[ip & 1][1]);
          // k-steps 2 (ip & 1) and + 1 of box pc * 2 + (ip >> 1): 32 bytes each along the swizzled rows
          const uint64_t desc = ((uint64_t)DHI << 32) | (dlo + (((pc * 2 + (ip >> 1)) * R * 128) >> 4) + 4 * (ip & 1));
          wg_fence();
          wgmma_n<8 * NTL>(d, aa[ip & 1][0], desc);
          wgmma_n<8 * NTL>(d, aa[ip & 1][1], desc + 2);
          wg_commit();
          // the group before this one is done: its fragment buffer is free for the next ip
          wg_wait<1>();
        }
      }
      wg_wait<0>();
      fence_regs<4 * NTL>(d);
    }
    const uint32_t Bb = st + KC / 128 * BG_ACH + r7 * 128;
#pragma unroll
    for (int pc = 0; pc < ((BXP & 2) || WG ? 0 : KC / 128); ++pc) {
      const uint4 c0 = cw[pc][0], c1 = cw[pc][1], sc = cw[pc][2];
#pragma unroll
      for (int ip = 0; ip < 4; ++ip) {
        uint32_t a0[4], a1[4];
        const uint32_t w0 = ip == 0 ? c0.x : ip == 1 ? c0.z : ip == 2 ? c1.x : c1.z;
        const uint32_t w1 = ip == 0 ? c0.y : ip == 1 ? c0.w : ip == 2 ? c1.y : c1.w;
        const uint32_t swd = ip == 0 ? sc.x : ip == 1 ? sc.y : ip == 2 ? sc.z : sc.w;
        dq_frag_s(w0, big_scale(swd, 0), a0);
        dq_frag_s(w1, big_scale(swd, 1), a1);
        const uint32_t bk = Bb + (pc * 2 + (ip >> 1)) * R * 128 + ((ip & 1) ? off1 : off0);
#pragma unroll
        for (int t = 0; t < NTL; ++t) {
          uint32_t b[4];
          ldsm4(b, bk + t * 1024);
          mma16816(acc[0][t], a0, b[0], b[1]);
          mma16816(acc[NA - 1][t], a1, b[2], b[3]);
        }
      }
    }
    __syncwarp();
#if BGDBG
    if (threadIdx.x == 0) { DBGADD(10, clock64() - tw1); DBGADD(11, 1); if (WG) { DBGADD(23, clock64() - tw1); DBGADD(24, 1); } }
#endif
    if (!(BXP & 16) && lane == 0) mb_arrive(empty0 + 8 * slot);
  }
#if BGDBG
  if (threadIdx.x == 0) DBGADD(17, clock64() - tl0);
#endif
  if (NA == 2) {
#pragma unroll
    for (int t = 0; t < NTL; ++t)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[0][t][i] += acc[NA - 1][t][i];
  }
#if BGDBG
  const long long te0 = clock64();
#endif
  if (threadIdx.x == 0) { DBG(q.ph, clock64()); DBGADD(6 + q.ph, 1); }
  const float gsc = gsr * 0x1p86f;
  if (q.ph == 1) {
#pragma unroll
    for (int t = 0; t < NTL; ++t) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tok = 8 * t + 2 * c + h;
        if (tok < npp) {
          const float gt = acc[0][t][h] * gsc, up = acc[0][t][2 + h] * gsc;
          P.inter[(size_t)(pos0 + tok) * KD + 8 * tt + g] = __float2bfloat16(__fdividef(gt, 1.f + __expf(-gt)) * up);
        }
      }
    }
    if (q.kpl != 0)  // a split expert: its phase-2 items add into y, so zero y's columns 128 rb .. + 128 here
      for (int i = lane; i < 2 * npp; i += 32)
        *reinterpret_cast<float4*>(P.ybuf + (size_t)(pos0 + (i >> 1)) * KD + 128 * rb + 8 * warp + 4 * (i & 1)) =
            make_float4(0.f, 0.f, 0.f, 0.f);
    sig_send(jq, BG_SYNC_P1 + 4 * e + rb / (2 * KD / 16 / BG_NC / BG_KP));
  } else {
    // y * (1 + w) for this K-part: stored into ybuf (all of K), or added into it (a split expert's rows,
    // zeroed at the start of the call)
    // thread (g, c) holds tokens 2c + h of each tile at columns 16 tt + g and + 8; two exchanges (with
    // g ^ 1, then g ^ 2) leave it 4 adjacent columns of one token, added with one 16-byte reduction
    const float s0 = gsc * (1.f + __uint_as_float((uint32_t)pw0 << 16)), s1 = gsc * (1.f + __uint_as_float((uint32_t)pw1 << 16));
    const int hb = g & 1, b2 = (g >> 1) & 1;
#pragma unroll
    for (int t = 0; t < NTL; ++t) {
      const float y00 = acc[0][t][0] * s0, y10 = acc[0][t][1] * s0, y01 = acc[0][t][2] * s1, y11 = acc[0][t][3] * s1;
      const float r0 = __shfl_xor_sync(0xffffffffu, hb ? y00 : y10, 4), r1 = __shfl_xor_sync(0xffffffffu, hb ? y01 : y11, 4);
      const float p0l = hb ? r0 : y00, p0h = hb ? y10 : r0, p1l = hb ? r1 : y01, p1h = hb ? y11 : r1;
      const float q0 = __shfl_xor_sync(0xffffffffu, b2 ? p0l : p1l, 8), q1 = __shfl_xor_sync(0xffffffffu, b2 ? p0h : p1h, 8);
      const int tok = 8 * t + 2 * c + hb;
      if (tok < npp) {
        float* yr = P.ybuf + (size_t)(pos0 + tok) * KD + 16 * tt + (g & 4) + 8 * b2;
        const float v0 = b2 ? q0 : p0l, v1 = b2 ? q1 : p0h, v2 = b2 ? p1l : q0, v3 = b2 ? p1h : q1;
        if (q.kpl == 0) st4(yr, v0, v1, v2, v3);
        else red_add4(yr, v0, v1, v2, v3);
      }
    }
    sig_send(jq, BG_SYNC_P2 + e);  // finish waits for an expert's count before it reads its y rows
  }
#if BGDBG
  if (threadIdx.x == 0) { DBGADD(14, clock64() - te0); DBGADD(16, clock64() - tb0); }
#endif
}

// moe_big's end, without a grid barrier: per token (as each CTA leaves the queue), once its local
// experts' phase-2 items are all counted, its pairs' y rows (512 threads x 8 columns), their sums of
// squares (block reduction), and out = sum of weight * rsqrt(mean(y^2) + eps) * y. The last CTA to
// finish resets the counters for the next call.
__device__ void finish_big(const Params& P, int* S, const uint16_t* pos, const int* s_cnt, const int* kple) {
  __shared__ float s_red[BG_NC][8];
  __shared__ float s_scl[8], s_tw[8];
  __shared__ int s_row[8], s_tk[8], s_ns;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, G = gridDim.x;
#if BGDBG
  if (tid == 0) DBG(28, clock64());
#endif
  for (int t = blockIdx.x; t < P.bs;) {
    // this round: token t, and t + G too when both tokens' local pairs fit the 8 slots
    if (warp == 0) {
      const int j = lane >> 3, tt = t + j * G;
      const int r = lane < 16 && tt < P.bs ? pos[tt * 8 + (lane & 7)] : 0xFFFF;
      const unsigned m = __ballot_sync(0xffffffffu, r != 0xFFFF);
      const bool two = t + G < P.bs && __popc(m & 0xFFFFu) <= 8;
      const unsigned mm = m & (two ? 0xFFFFu : 0xFFu);
      const int ns = __popc(mm);
      if ((mm >> lane) & 1u) {
        const int s = __popc(mm & ((1u << lane) - 1u));
        s_row[s] = r; s_tk[s] = j; s_tw[s] = P.tw[tt * 8 + (lane & 7)];
        const int e = P.ids[tt * 8 + (lane & 7)] - P.lstart, n2 = ((KD / 16 / BG_NC) << kple[e]) * ((s_cnt[e] + BG_NP - 1) / BG_NP);
        while (ld_acquire(S + BG_SYNC_P2 + e) < n2) __nanosleep(64);
      }
      if (lane >= ns && lane < 8) s_row[lane] = -1;
      if (lane == 0) s_ns = two ? 2 : 1;
    }
    __syncthreads();
#if BGDBG
    if (tid == 0 && t == blockIdx.x) DBG(29, clock64());
#endif
    float4 v[8][2];
    float sq[8];
    if (warp < BG_NC) {
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const int r = s_row[s];
        if (r >= 0) {
          const float4* src = reinterpret_cast<const float4*>(P.ybuf + (size_t)r * KD + tid * 8);
          v[s][0] = __ldcg(src);
          v[s][1] = __ldcg(src + 1);
        } else {
          v[s][0] = v[s][1] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
      }
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        float a = v[s][0].x * v[s][0].x + v[s][0].y * v[s][0].y + v[s][0].z * v[s][0].z + v[s][0].w * v[s][0].w;
        a += v[s][1].x * v[s][1].x + v[s][1].y * v[s][1].y + v[s][1].z * v[s][1].z + v[s][1].w * v[s][1].w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        sq[s] = a;
      }
      if (lane < 8) {
        float a = sq[0];
#pragma unroll
        for (int s = 1; s < 8; ++s) a = lane == s ? sq[s] : a;
        s_red[warp][lane] = a;
      }
    }
    __syncthreads();
    if (tid < 8) {
      float a = 0.f;
#pragma unroll
      for (int w = 0; w < BG_NC; ++w) a += s_red[w][tid];
      s_scl[tid] = s_row[tid] >= 0 ? s_tw[tid] * rsqrtf(a * (1.f / KD) + 1e-8f) : 0.f;
    }
    __syncthreads();
    const int nt = s_ns;
    if (warp < BG_NC) {
      for (int j = 0; j < nt; ++j) {
        float o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int s = 0; s < 8; ++s) {
          const float gn = s_tk[s] == j ? s_scl[s] : 0.f;
          o[0] += gn * v[s][0].x; o[1] += gn * v[s][0].y; o[2] += gn * v[s][0].z; o[3] += gn * v[s][0].w;
          o[4] += gn * v[s][1].x; o[5] += gn * v[s][1].y; o[6] += gn * v[s][1].z; o[7] += gn * v[s][1].w;
        }
        uint4 ob;
        uint32_t* ow = reinterpret_cast<uint32_t*>(&ob);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          __nv_bfloat162 h2 = __floats2bfloat162_rn(o[2 * k], o[2 * k + 1]);
          ow[k] = *reinterpret_cast<uint32_t*>(&h2);
        }
        *reinterpret_cast<uint4*>(P.out + (size_t)(t + j * G) * KD + tid * 8) = ob;
      }
    }
    t += nt * G;
    __syncthreads();
  }
#if BGDBG
  if (tid == 0) DBG(30, clock64());
#endif
}

__global__ void __launch_bounds__(BG_THREADS, 1) moe_big(const __grid_constant__ Params P) {
  extern __shared__ __align__(16) uint8_t smem_raw[];
  __shared__ int s_cnt[32], s_off[32], s_texp[32], s_D;
  __shared__ BigPlan pl;
  __shared__ __align__(8) uint64_t s_full[BG_STAGES], s_empty[BG_STAGES];
  __shared__ int4 itemq[4];  // the producer's items in order (item_pack); x < 0: no more
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  uint8_t* smem = smem_raw + ((1024 - (smem_u32(smem_raw) & 1023)) & 1023);  // swizzle atoms need 1024 B
  uint16_t* pos = reinterpret_cast<uint16_t*>(smem + BG_STAGES * BG_STAGE);
  uint16_t* srt = reinterpret_cast<uint16_t*>(smem);             // phase-0 scratch in the ring
  uint16_t* cc = reinterpret_cast<uint16_t*>(smem + 2 * 8 * BG_MAXBS);
  const uint32_t ring = smem_u32(smem), full0 = smem_u32(s_full), empty0 = smem_u32(s_empty);
#if BGDBG
  if (tid < 32) s_dbg[tid] = 0;
  __syncthreads();
  if (tid == 0) DBG(15, clock64());
  if (tid == 0) { unsigned long long gt; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gt)); DBG(20, (long long)gt); }
#endif
  // The counters: P.sync[0] is the call number E; call E counts in bank E & 1 (S, 256 words at
  // 256 (1 + (E & 1))), and CTA 0 zeroes the other bank for call E + 1 (call E - 1, its last user, is
  // over). The queue's last fetch (every CTA ends on one past the items) moves E on: every CTA read E
  // before its first fetch, so no reset waits at the end.
  int ev[RS_RK];
  rs_prefetch(P, ev);
  const int E = *reinterpret_cast<volatile const int*>(P.sync);
  int* S = P.sync + 256 * (1 + (E & 1));
  if (blockIdx.x == 0)
    for (int i = tid; i < 256; i += blockDim.x) P.sync[256 * (2 - (E & 1)) + i] = 0;
  if (tid == 0) g_sigdone = 0;
  if (tid < BG_STAGES) {
    mb_init(full0 + 8 * tid, 1);
    mb_init(empty0 + 8 * tid, BG_NC);
  }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  route_sorted(P, s_cnt, s_off, s_texp, &s_D, pos, srt, cc, ev);
  const int D = s_D;
  if (warp == 0) {
    int cost = -1;
    if (lane < D) {
      // cost per item ~ cycles per k16 step per SM: memory ~8, dequant+issue ~7 + tiles, mma ~2 per tile
      const int n = s_cnt[s_texp[lane]];
      const int pass = (n + BG_NP - 1) / BG_NP, np = (n + pass - 1) / pass, nt = (np + 7) >> 3;
      const int ntr = nt <= 4 ? nt : nt <= 6 ? 6 : 8;  // big_item's rounding
      cost = max(max(8, 7 + ntr), 2 * ntr);
      pl.pass[lane] = pass; pl.np[lane] = np; pl.cost[lane] = cost;
    }
    int rank = 0;  // by decreasing cost, ties in expert order (lanes >= D rank last)
    for (int o = 0; o < 32; ++o) {
      const int co = __shfl_sync(0xffffffffu, cost, o);
      rank += co > cost || (co == cost && o < lane);
    }
    if (lane < D) pl.ord[rank] = lane;
    __syncwarp();
    const int ps = lane < D ? pl.pass[pl.ord[lane]] : 0;
    // phase 2 split BG_KP ways for the last experts in the order, until they hold BG_KPTAIL * grid
    // items (the queue's tail), whole K before them: fewer items, and a quarter of the additions
    int tl = (KD / 16 / BG_NC) * BG_KP * ps;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {  // suffix sum: this and the later experts' items, split
      const int v = __shfl_down_sync(0xffffffffu, tl, o);
      if (lane + o < 32) tl += v;
    }
    const int prev = __shfl_down_sync(0xffffffffu, tl, 1);
    const bool split = lane + 1 >= D || prev < BG_KPTAIL * (int)gridDim.x;
    const int kpl = split ? 2 : 0;
    static_assert(BG_KP == 4, "kpl");
    if (lane < D) { pl.kpl[pl.ord[lane]] = kpl; pl.kple[s_texp[pl.ord[lane]]] = kpl; }
    // the queue's order per phase: the cost order with its two ends interleaved (heavy experts' items,
    // compute-bound, run beside light ones', memory-bound), phase 2's split tail kept last
    const int rs = __popc(__ballot_sync(0xffffffffu, lane < D && kpl == 0));
    if (lane < D) {
      const int h1 = (D + 1) >> 1, h2 = (rs + 1) >> 1;
      const int p1 = (!BG_ILV || P.bs <= 32) ? lane : lane < h1 ? 2 * lane : 2 * (D - 1 - lane) + 1;
      const int p2 = lane;
      pl.po[0][p1] = pl.ord[lane];
      pl.po[1][p2] = pl.ord[lane];
    }
    __syncwarp();
    const int d1 = lane < D ? pl.po[0][lane] : 0, d2 = lane < D ? pl.po[1][lane] : 0;
    int i1 = lane < D ? (2 * KD / 16 / BG_NC) * pl.pass[d1] : 0;
    int i2 = lane < D ? ((KD / 16 / BG_NC) << pl.kpl[d2]) * pl.pass[d2] : 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v1 = __shfl_up_sync(0xffffffffu, i1, o), v2 = __shfl_up_sync(0xffffffffu, i2, o);
      if (lane >= o) { i1 += v1; i2 += v2; }
    }
    pl.I[0][lane + 1] = i1; pl.I[1][lane + 1] = i2;
    if (lane == 0) { pl.I[0][0] = 0; pl.I[1][0] = 0; }
  }
  __syncthreads();  // the plan is ready, and the ring's phase-0 scratch is free

  const int ntot = pl.I[0][D] + pl.I[1][D];
#if BGDBG
  if (tid == 0) DBG(0, clock64());
#endif
  if (warp == BG_NC) {
    // ---- producer ----
    int ks = 0, waited = -1, nxt = 0;
    bool gathered = false;
    const uint64_t wpol = pol_evict_first(), apol = pol_evict_last();
    if (lane == 0) nxt = atomicAdd(S + 35, 1);
    for (int jq = 0;; ++jq) {
      const int it = __shfl_sync(0xffffffffu, nxt, 0);
      if (it >= ntot) {  // no more: wake the consumers on the next stage with an item of -1
        if (lane == 0 && it == ntot + (int)gridDim.x - 1) *reinterpret_cast<volatile int*>(P.sync) = E + 1;
        const int slot = ks % BG_STAGES;
        mb_wait(empty0 + 8 * slot, ((ks / BG_STAGES) & 1) ^ 1);
        if (lane == 0) {
          itemq[jq & 3] = make_int4(-1, 0, 0, 0);
          mb_arrive(full0 + 8 * slot);
        }
        break;
      }
      if (lane == 0) nxt = atomicAdd(S + 35, 1);  // the next item, ahead of time
      const BSeq q = item_of(it, pl, D);
      const int e = s_texp[q.d], eg = P.lstart + e;
      const int pass = pl.pass[q.d], npf = pl.np[q.d];
      const int r = q.k / pass, t0 = (q.k % pass) * npf;
      const int rb = q.ph == 1 ? r : r % (KD / 16 / BG_NC), kp = q.ph == 1 ? 0 : r / (KD / 16 / BG_NC);
      const int kpl = q.ph == 1 ? 0 : pl.kpl[q.d];
      const int npp = min(npf, s_cnt[e] - t0);
      const BigGeo geo = big_geo(npp);  // must match big_item's geometry for (npp + 7) / 8 tiles
      const int pos0 = s_off[e] + t0;
      ItemDesc dsc;
      dsc.pos0 = pos0; dsc.npp = npp; dsc.ph = q.ph; dsc.ri = geo.ri; dsc.eg = eg; dsc.rb = rb; dsc.e = e;
      dsc.kpl = pl.kpl[q.d];  // (phase 1: tells the item to zero its share of a split expert's y rows)
      const int4 dpk = item_pack(dsc);
      const uint8_t* wsrc = (q.ph == 1 ? P.w13 + ((size_t)eg * 512 + rb * BG_NC) * ITEMB
                                       : P.w2 + ((size_t)eg * 256 + rb * BG_NC) * ITEMB);
      const CUtensorMap* tm = q.ph == 1 ? &P.tmx[geo.ri] : &P.tmi[geo.ri];
      const uint32_t bbytes = geo.KC / 64 * geo.R * 128;
      const int nch = (q.ph == 1 ? KD : KD >> kpl) / geo.KC;
      for (int ch = 0; ch < nch; ++ch, ++ks) {
        const int slot = ks % BG_STAGES;
#if BGDBG
        const long long t0e = clock64();
#endif
        mb_wait(empty0 + 8 * slot, ((ks / BG_STAGES) & 1) ^ 1);
#if BGDBG
        if (lane == 0) { DBGADD(5, clock64() - t0e); if (npp > 16) { DBGADD(26, clock64() - t0e); DBGADD(27, 1); } }
#endif
        const uint32_t st = ring + slot * BG_STAGE, fb = full0 + 8 * slot;
        if (lane == 0) {
          if (ch == 0) itemq[jq & 3] = dpk;  // published by the arrive below
          if (BXP & 1) mb_arrive(fb);
          else mb_expect_tx(fb, BG_NC * geo.alen + bbytes);
        }
        __syncwarp();
        const int k0 = kp * (KD >> kpl) + ch * geo.KC;
        // moe_big's weight copy is ordered [expert][16-tile block][128 of K][tile][1152 B]: a stage's
        // codes and scales are KC / 128 contiguous copies of 16 x 1152 B
        if (lane < geo.KC / 128 && !(BXP & 1))
          bulk_g2s_hint(st + lane * BG_ACH, wsrc + (size_t)(k0 / 128 + lane) * BG_ACH, BG_ACH, fb, wpol);
        // token rows: wait (once) for every CTA's gather, or (phase 2) for this expert's inter rows
        if (q.ph == 1 && !gathered) {
          if (lane == 0) {
            while (ld_acquire(S + 34) < (int)gridDim.x) __nanosleep(32);
            asm volatile("fence.proxy.async.global;" ::: "memory");
          }
          __syncwarp();
          gathered = true;
        }
        if (q.ph == 2 && waited != q.d) {
          // all of the expert's phase-1 items: they wrote the inter columns (and zeroed a split expert's y)
          if (lane < BG_KP) {
#if BGDBG
            const long long t0w = clock64();
#endif
            while (ld_acquire(S + BG_SYNC_P1 + 4 * e + lane) < (2 * KD / 16 / BG_NC / BG_KP) * pass) __nanosleep(64);
#if BGDBG
            if (lane == 0) DBGADD(4, clock64() - t0w);
#endif
            asm volatile("fence.proxy.async.global;" ::: "memory");
          }
          __syncwarp();
          waited = q.d;
        }
        if (lane < geo.KC / 64 && !(BXP & 1)) tma2d_hint(st + BG_NC * geo.alen + lane * geo.R * 128, tm, k0 + 64 * lane, pos0, fb, apol);
      }
    }
  } else if (warp == BG_NC + 1) {
    // ---- signaler ----
    for (int jq = 0;; ++jq) {
      asm volatile("bar.sync %0, %1;" ::"r"(3 + (jq & 3)), "r"((BG_NC + 1) * 32) : "memory");
      const int idx = g_sigq[jq & 3];
      __syncwarp();
      if (lane == 0) *reinterpret_cast<volatile int*>(&g_sigdone) = jq + 1;
      if (idx < 0) break;
      if (lane == 0) {
        __threadfence();
        atomicAdd(S + idx, 1);
      }
    }
  } else {
    // ---- consumers: warp owns tile rb * BG_NC + warp ----
    {  // first, this CTA's share of the pairs: copy each local pair's x row to its sorted position
      const int np = P.bs * 8;
      const int p0 = (int)((long long)blockIdx.x * np / gridDim.x), p1 = (int)((long long)(blockIdx.x + 1) * np / gridDim.x);
      for (int i = tid; i < (p1 - p0) * (KD / 8); i += BG_NC * 32) {
        const int p = p0 + i / (KD / 8), part = i % (KD / 8), r = pos[p];
        if (r != 0xFFFF) {
          const uint4 v = __ldg(reinterpret_cast<const uint4*>(P.x + (size_t)(p >> 3) * KD) + part);
          reinterpret_cast<uint4*>(P.xs + (size_t)r * KD)[part] = v;
        }
      }
      asm volatile("bar.sync 2, %0;" ::"r"(BG_NC * 32) : "memory");
#if BGDBG
      if (tid == 0) DBG(18, clock64());
#endif
      if (tid == 0) {
        __threadfence();
        atomicAdd(S + 34, 1);
      }
    }
    int ks = 0;
    for (int jq = 0;; ++jq) {
      // the item's first stage carries it: wait for that stage (big_item's wait then passes at once)
#if BGDBG
      const long long tp0 = clock64();
#endif
      mb_wait(full0 + 8 * (ks % BG_STAGES), (ks / BG_STAGES) & 1);
#if BGDBG
      if (threadIdx.x == 0) DBGADD(13, clock64() - tp0);
#endif
      int4 v;
      asm volatile("ld.shared.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                   : "r"(smem_u32(itemq + (jq & 3))));
      if (v.x < 0) {
        sig_send(jq, -1);
        break;
      }
      const ItemDesc q = item_unpack(v);
      const int ntile = (q.npp + 7) >> 3;
      if (ntile <= 1) big_item<1>(P, q, ring, full0, empty0, ks, jq);
      else if (ntile <= 2) big_item<2>(P, q, ring, full0, empty0, ks, jq);
      else if (ntile <= 3) big_item<3, true>(P, q, ring, full0, empty0, ks, jq);
      else if (ntile <= 4) big_item<4, true>(P, q, ring, full0, empty0, ks, jq);
      else if (ntile <= 5) big_item<5, true>(P, q, ring, full0, empty0, ks, jq);
      else if (ntile <= 6) big_item<6, true>(P, q, ring, full0, empty0, ks, jq);
      else if (ntile <= 7) big_item<7, true>(P, q, ring, full0, empty0, ks, jq);
      else big_item<8, true>(P, q, ring, full0, empty0, ks, jq);
    }
  }
#if BGDBG
  if (tid == BG_NC * 32) DBG(12, clock64());
#endif
  finish_big(P, S, pos, s_cnt, pl.kple);
#if BGDBG
  if (tid == 0) { unsigned long long gt; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gt)); DBG(21, (long long)gt); }
  if (tid == 0) DBG(3, clock64());
  __syncthreads();
  if (tid < 32) P.dbg[blockIdx.x * 32 + tid] = s_dbg[tid];
#endif
}

static size_t smem_big(int bs) { return 1024 + (size_t)BG_STAGES * BG_STAGE + (((size_t)bs * 8 * 2 + 15) / 16) * 16; }

static size_t smem_bytes(int bs) {
  return (size_t)TC * BST * 2 + RED_FLOATS * 4 + (((size_t)bs * 8 * 2 + 15) / 16) * 16;
}

#define MAXBS 2048

static void set_attrs() {
  static bool done = false;
  if (done) return;
  cudaFuncSetAttribute(moe_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes(MAXBS));
  cudaFuncSetAttribute(moe_big, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_big(BG_MAXBS));
  done = true;
}

// mode 0: moe_kernel (K-split, small batches), 1: moe_big (M-split)
int64_t max_ctas_per_sm(int64_t bs, int64_t mode) {
  set_attrs();
  int n = 0;
  if (mode == 0) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, moe_kernel, NT, smem_bytes((int)bs));
  else cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, moe_big, BG_THREADS, smem_big((int)bs));
  return n;
}

// 10 CUtensorMaps (CPU uint8 [1280]): xs then inter, [rows, 4096] bf16, boxes 64 x {8, 16, 32, 64, 128}
torch::Tensor make_tmaps(torch::Tensor xs, torch::Tensor inter) {
  static PFN_cuTensorMapEncodeTiled_v12000 encode = nullptr;
  if (!encode) {
    cudaDriverEntryPointQueryResult qr;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&encode, cudaEnableDefault, &qr);
    TORCH_CHECK(encode != nullptr, "cuTensorMapEncodeTiled not found");
  }
  auto out = torch::zeros({10 * (int64_t)sizeof(CUtensorMap)}, torch::dtype(torch::kUInt8));
  CUtensorMap* m = reinterpret_cast<CUtensorMap*>(out.data_ptr());
  for (int b = 0; b < 2; ++b) {
    torch::Tensor t = b == 0 ? xs : inter;
    for (int i = 0; i < 5; ++i) {
      cuuint64_t dims[2] = {(cuuint64_t)KD, (cuuint64_t)t.size(0)};
      cuuint64_t strides[1] = {(cuuint64_t)KD * 2};
      cuuint32_t box[2] = {64, (cuuint32_t)(8 << i)};
      cuuint32_t es[2] = {1, 1};
      CUtensorMap tmp;
      CUresult r = encode(&tmp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, t.data_ptr(), dims, strides, box, es,
                          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                          CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
      TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
      memcpy(&m[b * 5 + i], &tmp, sizeof(CUtensorMap));
    }
  }
  return out;
}

void moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor w13, torch::Tensor w2,
                 torch::Tensor gs13, torch::Tensor gs2, torch::Tensor pw, torch::Tensor out,
                 torch::Tensor inter, torch::Tensor ybuf, torch::Tensor ss, torch::Tensor sync,
                 int64_t lstart, int64_t lcount, int64_t grid, int64_t mode, torch::Tensor dbg,
                 torch::Tensor xs, torch::Tensor tmaps) {
  Params P;
  memcpy(&P.tmx[0], tmaps.data_ptr(), 10 * sizeof(CUtensorMap));
  P.xs = reinterpret_cast<__nv_bfloat16*>(xs.data_ptr());
  P.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  P.ids = ids.data_ptr<int>();
  P.tw = tw.data_ptr<float>();
  P.w13 = w13.data_ptr<uint8_t>();
  P.w2 = w2.data_ptr<uint8_t>();
  P.gs13 = gs13.data_ptr<float>();
  P.gs2 = gs2.data_ptr<float>();
  P.pw = reinterpret_cast<const __nv_bfloat16*>(pw.data_ptr());
  P.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  P.inter = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr());
  P.ybuf = ybuf.data_ptr<float>();
  P.ss = ss.data_ptr<float>();
  P.sync = sync.data_ptr<int>();
  P.bs = (int)x.size(0);
  P.lstart = (int)lstart;
  P.lcount = (int)lcount;
  P.dbg = dbg.numel() ? reinterpret_cast<long long*>(dbg.data_ptr<int64_t>()) : nullptr;
  set_attrs();
  if (mode == 0) moe_kernel<<<(int)grid, NT, smem_bytes(P.bs), at::cuda::getCurrentCUDAStream()>>>(P);
  else moe_big<<<(int)grid, BG_THREADS, smem_big(P.bs), at::cuda::getCurrentCUDAStream()>>>(P);
}
// ---------------------------------------------------------------------------------------------
// moe_small: the small-batch path (bs <= 32). One persistent CTA per SM streams the touched experts'
// NVFP4 weights once, at the HBM rate, every weight load issued ahead by a TMA warp.
// Work: 16-row tiles of W13 (512 per expert) and W2 (256). A run is (phase, expert, group of up to 8 of
// its tokens): an expert with more than 8 tokens has several runs, each streaming its tiles again (from
// L2 after the first), so every mma has n = 8. The list is phase
// major, then run major. CTAs claim the list in chunks of SM_CH tiles from one counter (CTA k's first
// chunk is k), so every CTA does about an equal share of every run, in list order (an expert's W13
// completes early and its W2 rarely waits for it), and a CTA that the HBM serves faster takes more.
// In a CTA the 8 consumer warps split K (32 k16 steps each); the tile's partial sums meet in shared
// memory and an epilogue warp finishes them. For each of its runs a CTA stages the run's token rows
// (x for W13, inter for W2, after that expert's W13 is complete) in one of two buffers, the next run's
// while the consumers work on this one, and the consumers ldmatrix their B fragments from it.
//   warps 0-7 consumers, 8 weights (TMA ring of half tiles), 9 token rows, 10.. epilogue (one per partials
// buffer, so on every SMSP: the consumers leave them few issue slots), last: W13 counts to the other CTAs
// (a gpu-scope release waits microseconds for the epilogue's stores under the weight stream, so the
// epilogue hands its counts over in shared memory and this warp publishes them)
#define SM_NC 8
#define SM_THREADS ((SM_NC + 3 + SM_NRB) * 32)
#define SM_HALF 18432          // a piece: 2 tiles (32 rows) x 1024 K
// XD (the kernel's template parameter): pieces per ring stage. With 2 the consumers wait and arrive once per
// 36 KB (decode-layer's v27): on the H200 proxy (70% copies) d1 and v1 gain 1.6% and 2.7% over 1 piece, but
// only while the ring has 3 stages; with 8-token runs the two token-rows buffers leave room for 2, and 18 KB
// stages (4 of them) do better. Calls with bs <= SM_XD2_MAXBS (runs mostly <= 4 tokens) use 2 pieces.
#ifndef SM_XD2_MAXBS
#define SM_XD2_MAXBS 8
#endif
#define SM_STG (XD * SM_HALF)
#ifndef SM_HB
#define SM_HB SM_HALF           // bytes copied per piece (an H200 proxy copies less)
#endif
#define SM_ROW 8208            // token row stride in shared memory, bytes (4096 bf16 + 16: conflict-free ldmatrix)
#define SM_RMAX 10             // ring slots at most (the call picks R <= this / XD stages)
#define SM_XOR 1               // code words in the XOR layout (assemble.py)
#define SM_PAIRS 1             // weights: per tile pair 4 stages x 8 warps x 2 tiles x 1152 bytes (assemble.py)
#define SM_MAXNT 1             // n8 tiles per mma run (one group of 8 tokens)
#define SM_MAXBS 32
#define SM_MAXP (SM_MAXBS * 8)
#define SM_MAXRUN 64           // runs per phase: sum over experts of ceil(n / 8) <= 256 / 8 + 32 * 7 / 8
#ifndef SM_NRB
#define SM_NRB 2               // tile-partials buffers, one per epilogue warp
#endif
#define SM_QN 16               // tile queue (the CTA's tile sequence as its producer claims it)
#define SM_CH 2                // tiles per claim
#define SM_DYN (201 * 1024)    // two token-rows buffers + ring (with the static shared memory, at most 227 KB)

struct SmParams {
  const __nv_bfloat16* x; const int* ids; const float* tw;
  const uint8_t* w13; const uint8_t* w2; const float* gs13; const float* gs2;
  const __nv_bfloat16* pw;
  __nv_bfloat16* out; __nv_bfloat16* inter; __nv_bfloat16* ybuf; float* ss; int* sync;
  int bs, lstart, lcount, rmax;
  long long* dbg;  // SMDBG: 64 stamps per CTA
};
#define SMDBG 0
#ifndef SMEXP
#define SMEXP 0
#endif
// SMEXP ablations: 8 loads not awaited, 10 no math and no token rows, 11 math only (no loads), 12 as 11 without the epilogue,
#define SMX_NOEPI (SMEXP == 12)
#ifndef SM_DRYFIN
#define SM_DRYFIN 1  // the signal warp runs the outputs' code once, dry, when the weight warp is done (its first
                     // run after the grid barrier fetched instructions for ~1.5 us after the L2 flush)
#endif
#ifndef SM_SIGWAIT
#define SM_SIGWAIT 1  // (SM_EPIREL: the idle signal warp waits for the epilogue warps instead of exiting)
#endif
#ifndef SM_EPIREL
#define SM_EPIREL 0  // 1: an epilogue warp publishes its W13 tile itself (gpu-scope release); 0: via the signal warp
#endif
#ifndef SM_DIRECT
#define SM_DIRECT SM_MAXRUN  // (SM_EPIREL) ... only for the last SM_DIRECT W13 runs, whose W2 runs follow soonest; the
                     // others go through the signal warp (each fence slows the SM's consumers)
#endif
#if SMDBG
__device__ __forceinline__ long long gtime() { long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
#define SDBG(i, v) do { P.dbg[blockIdx.x * 64 + (i)] = (v); } while (0)
#define SDBGADD(i, v) do { dacc[(i) - 10] += (v); } while (0)
#define SDBGFLUSH(lo, hi) do { for (int _i = (lo); _i < (hi); ++_i) P.dbg[blockIdx.x * 64 + _i] = dacc[_i - 10]; } while (0)
#else
__device__ __forceinline__ long long gtime() { return 0; }
#define SDBG(i, v) do {} while (0)
#define SDBGADD(i, v) do {} while (0)
#define SDBGFLUSH(lo, hi) do {} while (0)
#endif

__device__ __forceinline__ bool mb_test(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok != 0;
}
__device__ __forceinline__ void bulk_g2s_ef(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}

// a half tile in SM_SPLIT copies: bulk copies over ~12 KB in flight make every gpu-scope fence of the SM
// (the W13 count releases, the grid barrier) wait microseconds
#ifndef SM_SPLIT
#define SM_SPLIT 1  // (2 and 4 were slower: 2210 and 2345 vs 2155 cycles per tile, emulated H200)
#endif
__device__ __forceinline__ void bulk_half(uint32_t dst, const uint8_t* src, uint32_t bar, uint64_t pol) {
#pragma unroll
  for (int q = 0; q < SM_SPLIT; ++q)
    bulk_g2s_ef(dst + q * (SM_HALF / SM_SPLIT), src + q * (SM_HALF / SM_SPLIT), SM_HB / SM_SPLIT, bar, pol);
}

// expect bytes on an mbarrier without arriving (the phase then also waits for an arrive)
__device__ __forceinline__ void mb_expect_only(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
// mbarrier arrive under a predicate (no branch: the tile loop stays one block)
__device__ __forceinline__ void mb_arrive_if(uint32_t bar, int pred) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %1, 0;\n@p mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n" ::"r"(bar), "r"(pred) : "memory");
}

// gpu-scope release/acquire without a full fence
__device__ __forceinline__ void red_release(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ unsigned atom_add_acqrel(unsigned* p, unsigned v) {
  unsigned old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
  return old;
}
__device__ __forceinline__ void st_release(unsigned* p, unsigned v) {
  asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ unsigned ld_acquire_u(const unsigned* p) {
  unsigned v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ int ld_relaxed_gpu(const int* p) {
  int v; asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void red_release_cta(uint32_t a, int v) {
  asm volatile("red.release.cta.shared::cta.add.s32 [%0], %1;" ::"r"(a), "r"(v) : "memory");
}
__device__ __forceinline__ void st_release_cta(uint32_t a, int v) {
  asm volatile("st.release.cta.shared::cta.s32 [%0], %1;" ::"r"(a), "r"(v) : "memory");
}
__device__ __forceinline__ int ld_acquire_cta(uint32_t a) {
  int v;
  asm volatile("ld.acquire.cta.shared::cta.s32 %0, [%1];" : "=r"(v) : "r"(a) : "memory");
  return v;
}

// Tile j of this call's list: phase (1: W13, 2: W2), run r of the phase, tile t of the run's matrix.
struct SmTile { int ph, r, t; };
__device__ __forceinline__ SmTile sm_tile(int j, int NR) {
  SmTile q;
  if (j < 512 * NR) { q.ph = 1; q.r = j >> 9; q.t = j & 511; }
  else { const int j2 = j - 512 * NR; q.ph = 2; q.r = j2 >> 8; q.t = j2 & 255; }
  return q;
}

// Dequantization (moe_big's, on moe_small's own copy of the weights, the per-tile layout with moe_big's
// bit layout _SRC_BIG and scale words): a code word's 4 registers from 5 masks, 1 rotation and 3 IMADs
// (multipliers in constant memory, so they stay IMADs on the FMA pipe), the scale word's bf16x2 for
// an even k-step in one LOP3 and for the odd one after a rotation. Products carry a 2^-86 bias.
__constant__ uint32_t sm_cmul[3] = {4u, 64u, 16u};
__constant__ uint32_t sm_xmul[2] = {4u, 64u};
__constant__ uint32_t sm_csbias = 0x50005000u;
__device__ __forceinline__ uint32_t sm_scale(uint32_t wp, int odd) {
  uint32_t d;
  asm("lop3.b32 %0, %1, 0x0FF00FF0, %2, 0xEA;" : "=r"(d) : "r"(odd ? __funnelshift_r(wp, wp, 8) : wp), "r"(sm_csbias));
  return d;
}
// (XOR layout, l8-poly's r3: T & (w ^ w << 2), T & (w ^ w << 6), T & rotl(w, 8), T & rotl(w, 12),
// T = 0x81C081C0; the shifts are IMADs by constants in constant memory, on the FMA pipe)
__device__ __forceinline__ void sm_dq(uint32_t w, uint32_t s2, uint32_t* a) {
  const uint32_t v1 = w * sm_xmul[0], v2 = w * sm_xmul[1];
  a[0] = bmul_lo((w ^ v1) & 0x81C081C0u, s2);
  a[1] = bmul_hi((w ^ v2) & 0x81C081C0u, s2);
  a[2] = bmul_lo(__funnelshift_l(w, w, 8) & 0x81C081C0u, s2);
  a[3] = bmul_hi(__funnelshift_l(w, w, 12) & 0x81C081C0u, s2);
}

// One chunk of the warp's K-slice (8 k16 steps, 1152 bytes: codes c0/c1, scales sc): dequantize and
// multiply by the B fragments of steps 8 pc .. 8 pc + 7 (ldmatrix from the run's rows at bb).
template <int NTL>
__device__ __forceinline__ void sm_chunk(const uint4& c0, const uint4& c1, const uint4& sc, uint32_t bb,
                                         int pc, float (&acc)[2][SM_MAXNT][4]) {
#pragma unroll
  for (int ip = 0; ip < 4; ++ip) {
    const int s = pc * 8 + ip * 2;
    const uint32_t w0 = ip == 0 ? c0.x : ip == 1 ? c0.z : ip == 2 ? c1.x : c1.z;
    const uint32_t w1 = ip == 0 ? c0.y : ip == 1 ? c0.w : ip == 2 ? c1.y : c1.w;
    const uint32_t swd = ip == 0 ? sc.x : ip == 1 ? sc.y : ip == 2 ? sc.z : sc.w;
    uint32_t a0[4], a1[4], b[4];
    ldsm4(b, bb + s * 32);
    sm_dq(w0, sm_scale(swd, 0), a0);
    sm_dq(w1, sm_scale(swd, 1), a1);
#pragma unroll
    for (int t = 0; t < NTL; ++t) {
      mma16816(acc[0][t], a0, b[0], b[1]);
      mma16816(acc[1][t], a1, b[2], b[3]);
    }
  }
}

// Half a stage of the warp's two tiles (a chunk: 32 rows; per tile and stage 8 k16 steps, 1152 bytes:
// codes c0/c1, scales sc; the half: steps 4 H .. 4 H + 3): dequantize both tiles' fragments, each
// ldmatrix'ed B fragment feeds both tiles' mmas.
template <int H>
__device__ __forceinline__ void sm_stage(const uint4& c0, const uint4& c1, const uint4& sc, const uint4& d0,
                                         const uint4& d1, const uint4& dc, uint32_t bb,
                                         float (&acc)[2][4], float (&acd)[2][4]) {
#pragma unroll
  for (int ip = 2 * H; ip < 2 * H + 2; ++ip) {
    const uint32_t w0 = ip == 0 ? c0.x : ip == 1 ? c0.z : ip == 2 ? c1.x : c1.z;
    const uint32_t w1 = ip == 0 ? c0.y : ip == 1 ? c0.w : ip == 2 ? c1.y : c1.w;
    const uint32_t swd = ip == 0 ? sc.x : ip == 1 ? sc.y : ip == 2 ? sc.z : sc.w;
    const uint32_t v0 = ip == 0 ? d0.x : ip == 1 ? d0.z : ip == 2 ? d1.x : d1.z;
    const uint32_t v1 = ip == 0 ? d0.y : ip == 1 ? d0.w : ip == 2 ? d1.y : d1.w;
    const uint32_t svd = ip == 0 ? dc.x : ip == 1 ? dc.y : ip == 2 ? dc.z : dc.w;
    uint32_t a0[4], a1[4], e0[4], e1[4], b[4];
    ldsm4(b, bb + ip * 64);
    sm_dq(w0, sm_scale(swd, 0), a0);
    sm_dq(w1, sm_scale(swd, 1), a1);
    sm_dq(v0, sm_scale(svd, 0), e0);
    sm_dq(v1, sm_scale(svd, 1), e1);
    mma16816(acc[0], a0, b[0], b[1]);
    mma16816(acc[1], a1, b[2], b[3]);
    mma16816(acd[0], e0, b[0], b[1]);
    mma16816(acd[1], e1, b[2], b[3]);
  }
}

template <int XD>
__global__ void __launch_bounds__(SM_THREADS, 1) moe_small(const __grid_constant__ SmParams P) {
  extern __shared__ __align__(128) uint8_t sm_dyn[];
  __shared__ int s_cnt[32], s_off[32], s_texp[32], s_wc[SM_THREADS / 32][32];
  __shared__ int s_D, s_NR, s_ncap;
  __shared__ int s_tq[SM_QN];                    // tile i of this CTA: list index at i % SM_QN (-1: no more)
  __shared__ int s_td[SM_QN];                    // ... and for the consumers: its run's index in this CTA's run
                                                 // sequence, | 256 for the run's first tile (-1: no more)
  __shared__ uint8_t s_rq[2 * SM_MAXRUN];        // this CTA's runs in order (phase-1 run r: r, phase 2: NR + r)
  __shared__ __align__(16) __nv_bfloat16 s_ist[SM_NRB][8][8];  // (bst) a W13 tile's inter rows for the bulk stores
  __shared__ __align__(16) __nv_bfloat16 s_pw[KD];  // (pws) the post-expert gains
  __shared__ int s_nrq;                          // runs published, | 1 << 30 when the producer is done
  __shared__ int s_sig[32], s_edone;              // epilogue -> signal warp: W13 tiles done per expert; epilogue warps done
  __shared__ uint16_t s_run[SM_MAXRUN];          // run r of a phase: touched-expert index | token group << 8
  __shared__ uint16_t s_list[SM_MAXP];
  __shared__ __align__(16) float4 s_red[SM_NRB][SM_NC][32];  // per warp: its tile partials
  __shared__ __align__(8) uint64_t s_full[SM_RMAX], s_empty[SM_RMAX], s_bar[2 + 2 * SM_NRB];  // (unused x2), rfull[], rempty[]
  __shared__ __align__(8) uint64_t s_rbar[4];   // token rows, two buffers (run r in buffer r & 1): full[2], empty[2]
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int G = gridDim.x, k = blockIdx.x;
#if SMDBG
  long long dacc[12] = {0};
#endif
  if (tid == 0) { SDBG(0, gtime()); SDBG(26, clock64()); }
  // the routing first (phase 0 waits for it; the call index's load below would hold it back: the stores
  // that depend on that index may alias it)
  const int np = P.bs * 8;
  int e_my = -1;
  if (tid < np) {
    e_my = __ldg(P.ids + tid) - P.lstart;
    if ((unsigned)e_my >= (unsigned)P.lcount) e_my = -1;
  }
  unsigned cidx;
  // the call index too: issued here, in flight with the ids (issued after the weight pre-issue it went to DRAM
  // behind that burst and its first use stalled every warp before phase 0 by ~1.5 us)
  asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(cidx) : "l"(P.sync + 68));
  // the weight warp starts streaming before phase 0 is done: its first chunk is in the first run (the
  // first token group of the lowest touched expert), whose bytes it expects now; it arrives on those
  // stages (completing them) once it has published their list entries
  int pre = 0;
  if (warp == SM_NC) {
    // (its ring barriers: initialized here, so that the first copies go out before the call index's and the
    // routing's loads, which every thread waits for before the first __syncthreads)
    if (lane < SM_RMAX) { mb_init(smem_u32(&s_full[lane]), 1); mb_init(smem_u32(&s_empty[lane]), SM_NC * 32); }  // (every consumer lane arrives)
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    __syncwarp();
  }
  if (warp == SM_NC && SMEXP < 9) {
    if (lane == 0) SDBG(5, gtime());
    int idv[SM_MAXP / 32], emin = 1 << 30;
#pragma unroll
    for (int q = 0; q < SM_MAXP / 32; ++q) {
      idv[q] = lane + 32 * q < np ? P.ids[lane + 32 * q] - P.lstart : -1;
      if ((unsigned)idv[q] < (unsigned)P.lcount) emin = min(emin, idv[q]);
    }
    emin = __reduce_min_sync(0xffffffffu, emin);
    if (lane == 0) SDBG(4, gtime());
    if (emin < (1 << 30) && (k + 1) * SM_CH <= 512) {
      int cm = 0;
#pragma unroll
      for (int q = 0; q < SM_MAXP / 32; ++q) cm += idv[q] == emin;
      cm = __reduce_add_sync(0xffffffffu, cm);
      if (lane == 0) {
        uint64_t pol;
        if (cm > 8) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
        else asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
        for (int st = 0; st < 2 * SM_CH / XD; ++st) {
          const uint32_t fb = smem_u32(&s_full[st]);
          mb_expect_only(fb, XD * SM_HB);
#pragma unroll
          for (int h = 0; h < XD; ++h)
            bulk_half(smem_u32(sm_dyn) + st * SM_STG + h * SM_HALF,
                      P.w13 + ((size_t)(P.lstart + emin) * 512 + k * SM_CH) * (2 * SM_HALF) + st * SM_STG + h * SM_HALF, fb, pol);
        }
        pre = 1;
        SDBG(25, gtime());
      }
    }
  }
  // x's rows into L2 now (CTA k < bs: row k), so that the first run's rows load hits L2 behind the weight burst
  if (warp == SM_NC + 1 && lane == 0 && k < P.bs && SMEXP < 10)
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(P.x + (size_t)k * KD), "r"(KD * 2) : "memory");
  // first touch of the parameters' and the dequantization constants' cache lines (a constant-cache miss
  // after the L2 flush costs microseconds; their first use would be on the weight warp's start)
  if (warp == SM_NC) {
    asm volatile("" ::"l"(P.x), "l"(P.ids), "l"(P.tw), "l"(P.w13), "l"(P.w2), "l"(P.gs13), "l"(P.gs2), "l"(P.pw));
    asm volatile("" ::"l"(P.out), "l"(P.inter), "l"(P.ybuf), "l"(P.ss), "l"(P.sync), "l"(P.dbg));
    asm volatile("" ::"r"(P.bs), "r"(P.lstart), "r"(P.lcount), "r"(P.rmax), "r"(sm_xmul[0]), "r"(sm_xmul[1]), "r"(sm_csbias));
  }
  // P.sync: W13 counts per expert [32 p + e], grid-barrier arrivals [64 + p], the claim counter [66 + p]
  // and the call index [68], with p the call's parity: this call's set, and the next call's (zeroed now,
  // like the next call's sums of squares of y' per pair)
  // (the call index: loaded at entry, with the ids)
  const int spar = cidx & 1;
  int* const cnt13 = P.sync + 32 * spar;
  float* const ss = P.ss + spar * SM_MAXP;
  if (k == G - 1 && tid < SM_MAXP) P.ss[(spar ^ 1) * SM_MAXP + tid] = 0.f;
  if (k == 0 && tid < 32) P.sync[32 * (spar ^ 1) + tid] = 0;
  if (k == 0 && tid == 32) { P.sync[64 + (spar ^ 1)] = 0; P.sync[66 + (spar ^ 1)] = 0; }

  // ---- phase 0 (every CTA, same result): per local expert its pairs in pair order; the runs ----
  for (int i = tid; i < (SM_THREADS / 32) * 32; i += SM_THREADS) (&s_wc[0][0])[i] = 0;
  if (tid < 32) s_sig[tid] = 0;
  if (tid == 0) { s_edone = 0; s_nrq = 0; }
  if (tid == 0) {
    mb_init(smem_u32(&s_bar[0]), 1);
    mb_init(smem_u32(&s_rbar[0]), 1); mb_init(smem_u32(&s_rbar[1]), 1);
    mb_init(smem_u32(&s_rbar[2]), SM_NC); mb_init(smem_u32(&s_rbar[3]), SM_NC);
    for (int b = 0; b < SM_NRB; ++b) { mb_init(smem_u32(&s_bar[2 + b]), SM_NC * 32); mb_init(smem_u32(&s_bar[2 + SM_NRB + b]), 1); }
  }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  __syncthreads();
  const unsigned peers = __match_any_sync(0xffffffffu, e_my);
  const int rank = __popc(peers & ((1u << lane) - 1u));
  if (e_my >= 0 && rank == 0) s_wc[warp][e_my] = __popc(peers);
  __syncthreads();
  if (warp == 0) {
    int c = 0;
#pragma unroll
    for (int w = 0; w < SM_THREADS / 32; ++w) { const int v = s_wc[w][lane]; s_wc[w][lane] = c; c += v; }
    s_cnt[lane] = c;
    int incl = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += v;
    }
    s_off[lane] = incl - c;
    const unsigned m = __ballot_sync(0xffffffffu, c > 0);
    const int D = __popc(m);
    if (c > 0) s_texp[__popc(m & ((1u << lane) - 1u))] = lane;
    int mx = c;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    __syncwarp();
    // runs: touched expert d has ceil(n / 8) token groups
    const int ng = lane < D ? (s_cnt[s_texp[lane]] + 7) >> 3 : 0;
    int rin = ng;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, rin, o);
      if (lane >= o) rin += v;
    }
    for (int g = 0; g < ng; ++g) s_run[rin - ng + g] = (uint16_t)(lane | g << 8);
    if (lane == 31) s_NR = rin;
    if (lane == 0) { s_D = D; s_ncap = min(mx, 8); }
  }
  __syncthreads();
  if (e_my >= 0) s_list[s_off[e_my] + s_wc[warp][e_my] + rank] = (uint16_t)tid;
  __syncthreads();

  const int NR = s_NR;
  if (tid == 0) SDBG(1, gtime());
  if (warp == SM_NC && lane == 0) SDBG(29, gtime());
  const int ntot = 768 * NR, nch = (ntot + SM_CH - 1) / SM_CH;
  const uint32_t stg = smem_u32(sm_dyn);
  const uint32_t rowsz = (uint32_t)(((s_ncap + 1) / 2) * 2) * SM_ROW;  // one token-rows buffer
  // the ring first (the weight warp's first stages are issued before rowsz is known), then the rows;
  // R >= 2 SM_CH (the first stages)
  const uint32_t ring = stg;
  const int R = max(min(min(P.rmax, SM_RMAX) / XD, (int)((SM_DYN - 2 * rowsz) / SM_STG)), 2 * SM_CH / XD);  // (>= the first stages)
  const uint32_t rows = ring + R * SM_STG;
  const uint32_t rbar = smem_u32(&s_rbar[0]);  // rows buffer b: full at rbar + 8 b, empty at rbar + 16 + 8 b
  const bool r0rows = NR > 0 && (k + 1) * SM_CH <= 512 && SMEXP < 10;  // the weight warp stages run 0's rows

  if (warp == SM_NC) {
    // ---- weight producer: claims chunks of the list, publishes each tile (and each new run, for the
    // token-row warp) and streams its half tiles through the ring; a tile that a later token group of
    // its expert reads again is kept in L2 for it ----
    if (lane == 0) {
      SDBG(28, gtime());
      uint64_t pol_first, pol_last;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_first));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_last));
      int i = 0, slot = 0, par = 0, st = 0, lastrun = -1, nr = 0;
      SDBG(13, gtime());
      // one chunk of the list (false: past the end)
      auto chunk = [&](int c) -> bool {
        if (c >= nch) return false;
        for (int q = 0; q < SM_CH; ++q) {
          const int j = c * SM_CH + q;
          if (j >= ntot) break;
          const SmTile tl = sm_tile(j, NR);
          const int run = (tl.ph - 1) * NR + tl.r;
          const int first = run != lastrun;
          if (first) { lastrun = run; s_rq[nr++] = (uint8_t)run; st_release_cta(smem_u32(&s_nrq), nr); }
          const int rd = s_run[tl.r], e = s_texp[rd & 255], eg = P.lstart + e;
          const bool again = (rd >> 8) + 1 < ((s_cnt[e] + 7) >> 3);
          const uint8_t* src = tl.ph == 1 ? P.w13 + ((size_t)eg * 512 + tl.t) * (2 * SM_HALF)
                                          : P.w2 + ((size_t)eg * 256 + tl.t) * (2 * SM_HALF);
#pragma unroll
          for (int u = 0; u < 2 / XD; ++u, ++st) {  // (the tile's 2 pieces: 2 / XD stages)
            { const long long t0 = clock64();
            if (st >= R) mb_wait(smem_u32(&s_empty[slot]), par ^ 1);
            SDBGADD(14, clock64() - t0); }
            if (u == 0) { s_tq[i % SM_QN] = j; s_td[i % SM_QN] = (nr - 1) | first << 8; }
            const uint32_t fb = smem_u32(&s_full[slot]);
            if (SMEXP >= 11 || SMEXP == 9 || (pre && i < SM_CH)) mb_arrive(fb);  // (pre: bytes already expected)
            else {
              mb_expect_tx(fb, XD * SM_HB);
#pragma unroll
              for (int h = 0; h < XD; ++h)
                bulk_half(ring + slot * SM_STG + h * SM_HALF, src + (u * XD + h) * SM_HALF, fb, again ? pol_last : pol_first);
            }
            if (++slot == R) { slot = 0; par ^= 1; }
          }
          ++i;
        }
        return true;
      };
      // chunks k and k + G, then claimed ones (from 2 G): a claim's atomic takes microseconds under the weight
      // stream, so three are kept in flight in registers that rotate with the loop's three steps (no moves)
      if (chunk(k)) {
        // the first run's rows (phase 1's run 0: chunk k is in it), from here rather than the token-row
        // warp, whose first instructions are fetched late (cold after the L2 flush, behind the other roles')
        if (r0rows) {
          const int e = s_texp[s_run[0] & 255], n = min(8, s_cnt[e]);
          mb_expect_tx(rbar, n * KD * 2);
          for (int q = 0; q < n; ++q) bulk_g2s(rows + q * SM_ROW, P.x + (size_t)(s_list[s_off[e] + q] >> 3) * KD, KD * 2, rbar);
          SDBG(22, gtime());
        }
        int r0 = 2 * G + atomicAdd(P.sync + 66 + spar, 1);
        if (chunk(k + G)) {
          int r1 = 2 * G + atomicAdd(P.sync + 66 + spar, 1);
          while (true) {
            if (!chunk(r0)) break;
            r0 = 2 * G + atomicAdd(P.sync + 66 + spar, 1);
            if (!chunk(r1)) break;
            r1 = 2 * G + atomicAdd(P.sync + 66 + spar, 1);
          }
        }
      }
      // the end: no more runs; tile i (and the epilogue warps' next ones) is -1, both its stages arrive empty
      st_release_cta(smem_u32(&s_nrq), nr | 1 << 30);
      int sl[2];
#pragma unroll
      for (int h = 0; h < 2; ++h, ++st) {
        if (st >= R) mb_wait(smem_u32(&s_empty[slot]), par ^ 1);
        sl[h] = slot;
        if (++slot == R) { slot = 0; par ^= 1; }
      }
      for (int q = 0; q <= SM_NRB; ++q) { s_tq[(i + q) % SM_QN] = -1; s_td[(i + q) % SM_QN] = -1; }
      mb_arrive(smem_u32(&s_full[sl[0]]));
      mb_arrive(smem_u32(&s_full[sl[1]]));
      SDBG(15, gtime());
      SDBGFLUSH(14, 15);
    }
  } else if (warp == SM_NC + 1) {
    // ---- token rows: run r's rows into buffer r & 1 once the consumers are done with run r-2 (W2: once its
    // expert's W13 is done) ----
    if (lane == 0 && SMEXP < 10 && SMEXP != 7 && SMEXP != 6) {
      for (int rr = r0rows;; ++rr) {  // (run 0's rows: the weight warp's)
        {
          int nq;
          while (((nq = ld_acquire_cta(smem_u32(&s_nrq))) & 0xFFFF) <= rr && !(nq >> 30)) __nanosleep(64);
          if ((nq & 0xFFFF) <= rr) break;
        }
        const int run = s_rq[rr], ph = run < NR ? 1 : 2;
        { const long long t0 = clock64();
        if (rr >= 2) mb_wait(rbar + 16 + 8 * (rr & 1), ((rr - 2) >> 1) & 1);
        SDBGADD(17, clock64() - t0); }
        const int rd = s_run[run - (ph - 1) * NR], e = s_texp[rd & 255], g = rd >> 8;
        const int n = min(8, s_cnt[e] - 8 * g);
        const uint16_t* L = s_list + s_off[e] + 8 * g;
        if (ph == 2) {
          const long long t0 = clock64();
          const int need = 512 * ((s_cnt[e] + 7) >> 3);
          // (spin relaxed: a gpu-scope acquire per poll invalidates the SM's L1 each time)
          while (ld_relaxed_gpu(cnt13 + e) < need) __nanosleep(64);
          (void)ld_acquire(cnt13 + e);
          SDBGADD(16, clock64() - t0);
          asm volatile("fence.proxy.async.global;" ::: "memory");
        }
        const uint32_t fb = rbar + 8 * (rr & 1), dst = rows + (rr & 1) * rowsz;
        mb_expect_tx(fb, n * KD * 2);
        for (int q = 0; q < n; ++q) {
          const __nv_bfloat16* src = ph == 1 ? P.x + (size_t)(L[q] >> 3) * KD : P.inter + (size_t)L[q] * KD;
          bulk_g2s(dst + q * SM_ROW, src, KD * 2, fb);
        }
      }
      SDBGFLUSH(16, 18);
    }
    __syncwarp();
  } else if (warp == SM_THREADS / 32 - 1) {
    // ---- signal warp: lane e publishes expert e's W13 tile count (gpu-scope release after acquiring the
    // epilogue's handover), until all epilogue warps are done ----
    if (SM_DRYFIN && SM_EPIREL) { while (!(ld_acquire_cta(smem_u32(&s_nrq)) >> 30)) __nanosleep(256); }  // (then the dry outputs)
    else if (SM_EPIREL && SM_SIGWAIT && SM_DIRECT >= SM_MAXRUN) { while (ld_acquire_cta(smem_u32(&s_edone)) < SM_NRB) __nanosleep(128); }
    int sent = 0;
    while (!SM_EPIREL || SM_DIRECT < SM_MAXRUN) {
      const int done = ld_acquire_cta(smem_u32(&s_edone));
      const int v = ld_acquire_cta(smem_u32(&s_sig[lane]));
      const bool ch = v != sent;
      if (__any_sync(0xffffffffu, ch)) {
#if SMDBG
        const long long f0 = clock64();
#endif
        // (bst: the epilogue's bulk stores are complete before it counts: no fence)
#if SMDBG
        if (lane == 0) { SDBGADD(10, clock64() - f0); SDBGADD(11, 1); }
#endif
        if (ch) { asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(cnt13 + lane), "r"(v - sent) : "memory"); sent = v; }
      }
      if (done == SM_NRB) break;
      __nanosleep(128);
    }
    if (lane == 0 && !SM_EPIREL) SDBGFLUSH(10, 12);  // (SM_EPIREL: the consumers' wait sums)
  } else if (warp >= SM_NC + 2) {
    // ---- epilogue (warp 10 + b: tiles i = b mod SM_NRB, partials buffer b): tile sums -> inter
    // (W13: silu(gate) * up) or y' = y * (1 + w) and its sums of squares ----
    const int ew = warp - SM_NC - 2;
    // the post-expert gains (8 KB) in shared memory first: a W2 tile's epilogue then has no global load
    for (int i = ew * 32 + lane; i < KD / 8; i += SM_NRB * 32)
      reinterpret_cast<uint4*>(s_pw)[i] = __ldg(reinterpret_cast<const uint4*>(P.pw) + i);
    asm volatile("bar.sync 15, %0;" ::"r"(SM_NRB * 32) : "memory");
    const int g = lane >> 2, c = lane & 3;
    volatile int* tq = s_tq;
    int cur = -1, ph = 1, e = 0, row0 = -1, row1 = -1;  // the run: phase, expert, this lane's two pairs
    float gsc = 0.f;                                                   // its global scale x 2^86 (W13 or W2)
#if SMDBG
    const long long el0 = clock64();
    long long emath = 0, em0 = 0;
#endif
    for (int i = ew;; i += SM_NRB) {
      if (SMX_NOEPI) break;
      { const long long t0 = clock64();
      mb_wait(smem_u32(&s_bar[2 + ew]), (i / SM_NRB) & 1);
      if (lane == 0) SDBGADD(18, clock64() - t0); }
      const int j = tq[i % SM_QN];
      const SmTile tl = sm_tile(j < 0 ? 0 : j, NR);
      const int run = j < 0 ? -2 : (tl.ph - 1) * NR + tl.r;
      if (j < 0) break;
      if (run != cur) {
        cur = run; ph = tl.ph;
        const int rd = s_run[tl.r];
        e = s_texp[rd & 255];
        const int n = min(8, s_cnt[e] - 8 * (rd >> 8));
        const uint16_t* L = s_list + s_off[e] + 8 * (rd >> 8);
        row0 = 2 * c < n ? L[2 * c] : -1;
        row1 = 2 * c + 1 < n ? L[2 * c + 1] : -1;
        gsc = __ldg((ph == 1 ? P.gs13 : P.gs2) + P.lstart + e) * 0x1p86f;
      }
      if (SMEXP == 13) {  // (ablation: the handoff only)
        if (s_red[ew][lane & 7][lane].x == 1.2345f) P.ss[1] = 0.f;  // (keeps the partials' stores alive)
        __syncwarp();
        if (lane == 0) mb_arrive(smem_u32(&s_bar[2 + SM_NRB + ew]));
        continue;
      }
      float v[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int w = 0; w < SM_NC; ++w) {
        const float4 a = s_red[ew][w][lane];
        v[0] += a.x; v[1] += a.y; v[2] += a.z; v[3] += a.w;
      }
      __syncwarp();
      if (lane == 0) mb_arrive(smem_u32(&s_bar[2 + SM_NRB + ew]));
#if SMDBG
      em0 = clock64();
#endif
      if (SMEXP >= 10) {
        if (v[0] + v[1] + v[2] + v[3] == 1.2345f) P.ss[1] = v[0];  // (keeps the ablated math alive)
      } else if (ph == 1) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int row = h ? row1 : row0;
          if (row >= 0) {
            const float gt = v[h] * gsc, up = v[2 + h] * gsc;
            s_ist[ew][2 * c + h][g] = __float2bfloat16(__fdividef(gt, 1.f + __expf(-gt)) * up);
          }
        }
        // the tile's rows (16 B each) go to inter by bulk stores that only this warp waits for (a gpu-scope
        // fence would wait for the SM's whole weight stream in flight); then counted for the signal warp
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();  // (g: every lane's s_ist writes before lane 0's bulk stores read them)
        int rq[8];
#pragma unroll
        for (int q = 0; q < 8; ++q) rq[q] = __shfl_sync(0xffffffffu, (q & 1) ? row1 : row0, q >> 1);
        if (lane == 0) {
#pragma unroll
          for (int q = 0; q < 8; ++q)
            if (rq[q] >= 0)
              asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], 16;"
                           :: "l"(P.inter + (size_t)rq[q] * KD + 8 * tl.t), "r"(smem_u32(&s_ist[ew][q][0])) : "memory");
          asm volatile("cp.async.bulk.commit_group;" ::: "memory");
          asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
          asm volatile("fence.proxy.async.global;" ::: "memory");  // (g: the async-proxy writes before the generic release chain)
          red_release_cta(smem_u32(&s_sig[e]), 1);
        }
        __syncwarp();
      } else {
        const int col0 = 16 * tl.t + g;
        const float w0 = gsc * (1.f + __bfloat162float(s_pw[col0])), w1 = gsc * (1.f + __bfloat162float(s_pw[col0 + 8]));
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int row = h ? row1 : row0;
          const __nv_bfloat16 b0 = __float2bfloat16(v[h] * w0), b1 = __float2bfloat16(v[2 + h] * w1);
          float sq = 0.f;
          if (row >= 0) {
            P.ybuf[(size_t)row * KD + col0] = b0;
            P.ybuf[(size_t)row * KD + col0 + 8] = b1;
            const float f0 = __bfloat162float(b0), f1 = __bfloat162float(b1);
            sq = f0 * f0 + f1 * f1;
          }
          sq += __shfl_xor_sync(0xffffffffu, sq, 4);
          sq += __shfl_xor_sync(0xffffffffu, sq, 8);
          sq += __shfl_xor_sync(0xffffffffu, sq, 16);
          if (row >= 0 && g == 0) atomicAdd(ss + row, sq);
        }
      }
#if SMDBG
      emath += clock64() - em0;
#endif
    }
    __syncwarp();
    if (lane == 0) red_release_cta(smem_u32(&s_edone), 1);
    if (lane == 0 && ew == 0) { SDBG(7, gtime()); SDBGFLUSH(18, 19); }
#if SMDBG
    if (lane == 0) { SDBG(50 + 3 * ew, clock64() - el0); SDBG(52 + 3 * ew, emath); }
#endif
  } else {
    // ---- consumers: a chunk (2 tiles of a run, 32 rows) is 4 stages of 1024 K; warp w takes K 128 w ..
    // 128 w + 127 of each stage, for both tiles (its B fragments feed both). A chunk is one straight
    // block: the next stage's data is loaded half a stage ahead, its barrier tested before that.
    // token slots past the buffer's rows read its last row (a broadcast; those columns are never stored)
    const uint32_t bbase = rows + min(lane & 7, (int)(rowsz / SM_ROW) - 1) * SM_ROW + (lane >> 3) * 16 + warp * 256;
    const uint32_t aoff = warp * 2304 + lane * 16, soff = warp * 2304 + 1024 + (lane >> 2) * 16;
    volatile int* td = s_td;
    const uint32_t fullb = smem_u32(&s_full[0]), emptyb = smem_u32(&s_empty[0]);
    const uint32_t rfullb = smem_u32(&s_bar[2]), remptyb = smem_u32(&s_bar[2 + SM_NRB]);
    int slot = 0, par = 0;  // stage 4 c + q: slot = stage % R, par = (stage / R) & 1
    int rb = 0, rpar = 0;   // the chunk's partials buffers rb, rb + 1 (tile i: i % SM_NRB) and their use parity
    int cr = -1;            // the current run's index in this CTA's run sequence
    bool oks = false;       // the next run's rows are staged (tested ahead)
    mb_wait(fullb, 0);
    if (tid == 0) SDBG(24, gtime());
    int j = td[0];
    uint4 p0 = lds128(ring + aoff), p1 = lds128(ring + aoff + 512), ps = lds128(ring + soff),
          q0 = lds128(ring + aoff + 1152), q1 = lds128(ring + aoff + 1664), qs = lds128(ring + soff + 1152);
    if (lane == 0) SDBG(32 + 2 * warp, clock64());
    int i = 0;
    for (; j >= 0; i += 2) {
      if (j & 256) {  // a new run: the last one's rows buffer is free; this one's rows (buffer cr & 1)
        if (cr >= 0 && SMEXP < 10) mb_arrive_if(rbar + 16 + 8 * (cr & 1), lane == 0);
        cr = j & 255;
        { const long long t0 = clock64();
        if (!oks && SMEXP < 10) mb_wait(rbar + 8 * (cr & 1), (cr >> 1) & 1);
        if (tid == 0) { SDBGADD(19, clock64() - t0); SDBGADD(21, 1); } }
        if (tid == 0 && cr == 0) SDBG(2, gtime());
      }
      if (tid == 0 && i == 0) SDBG(3, gtime());
      const uint32_t bb = bbase + (cr & 1) * rowsz;
      int jn = -1;
      float acc[2][4], acd[2][4];  // tiles 2 c and 2 c + 1, even and odd k16 steps
#pragma unroll
      for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int v = 0; v < 4; ++v) acc[a][v] = acd[a][v] = 0.f;
      bool okr = true;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const bool endst = (q + 1) % XD == 0;  // the stage's last piece: the next piece is the next stage's first
        int ns = slot, np = par;
        if (endst) { ns = slot + 1; if (ns == R) { ns = 0; np ^= 1; } }
        const uint4 c0 = p0, c1 = p1, sc = ps, d0 = q0, d1 = q1, dc = qs;  // this piece's, loaded during the last
        const bool okf = !endst || mb_test(fullb + 8 * ns, np);
        if (q == 3 && !SMX_NOEPI) okr = mb_test(remptyb + 8 * rb, rpar ^ 1) && mb_test(remptyb + 8 * (rb + 1), rpar ^ 1);
        if (endst) mb_arrive(emptyb + 8 * slot);  // (the stage's loads were issued; each lane's arrive releases its own)
        if (SMEXP == 10) acc[0][0] += __uint_as_float(c0.x & c1.y & sc.z & d0.x & d1.y & dc.z) * 0.f;
        else sm_stage<0>(c0, c1, sc, d0, d1, dc, bb + q * 2048, acc, acd);
#if SMDBG
        { const long long t0 = clock64();
        if (!okf) mb_wait(fullb + 8 * ns, np);
        if (tid == 0) SDBGADD(10, clock64() - t0); }
#else
        if (!okf) mb_wait(fullb + 8 * ns, np);
#endif
        if (q == 3) {
          jn = td[(i + 2) % SM_QN];
          oks = jn >= 0 && (jn & 256) && SMEXP < 10 && mb_test(rbar + 8 * ((cr + 1) & 1), ((cr + 1) >> 1) & 1);
        }
        const uint32_t An = endst ? ring + ns * SM_STG : ring + slot * SM_STG + SM_HALF;  // (stale after the last chunk: unused)
        p0 = lds128(An + aoff); p1 = lds128(An + aoff + 512); ps = lds128(An + soff);
        q0 = lds128(An + aoff + 1152); q1 = lds128(An + aoff + 1664); qs = lds128(An + soff + 1152);
        if (SMEXP != 10) sm_stage<1>(c0, c1, sc, d0, d1, dc, bb + q * 2048, acc, acd);
        slot = ns; par = np;
      }
      // the tiles' partial sums to the epilogue
      if (SMX_NOEPI) { if (acc[0][0] == 1.2345f) P.ss[0] = acd[1][0]; }
      else {
#if SMDBG
        { const long long t0 = clock64();
        if (!okr) { mb_wait(remptyb + 8 * rb, rpar ^ 1); mb_wait(remptyb + 8 * (rb + 1), rpar ^ 1); }
        if (tid == 0) SDBGADD(11, clock64() - t0); }
#else
        if (!okr) { mb_wait(remptyb + 8 * rb, rpar ^ 1); mb_wait(remptyb + 8 * (rb + 1), rpar ^ 1); }
#endif
        s_red[rb][warp][lane] = make_float4(acc[0][0] + acc[1][0], acc[0][1] + acc[1][1], acc[0][2] + acc[1][2], acc[0][3] + acc[1][3]);
        s_red[rb + 1][warp][lane] = make_float4(acd[0][0] + acd[1][0], acd[0][1] + acd[1][1], acd[0][2] + acd[1][2], acd[0][3] + acd[1][3]);
      }
      if (!SMX_NOEPI) { mb_arrive(rfullb + 8 * rb); mb_arrive(rfullb + 8 * (rb + 1)); }
      rb += 2;
      if (rb == SM_NRB) { rb = 0; rpar ^= 1; }
      j = jn;
    }
    // the epilogue warps' end: one empty partials buffer each (their tiles' list entries are -1)
    if (!SMX_NOEPI) {
      for (int q = 0; q < SM_NRB; ++q) {
        mb_wait(smem_u32(&s_bar[2 + SM_NRB + rb]), rpar ^ 1);
        mb_arrive(smem_u32(&s_bar[2 + rb]));
        if (++rb == SM_NRB) { rb = 0; rpar ^= 1; }
      }
    }
    if (tid == 0) { SDBG(6, gtime()); SDBG(20, i); SDBGFLUSH(19, 20); SDBGFLUSH(21, 22); if (SM_EPIREL) SDBGFLUSH(10, 12); }
    if (lane == 0) SDBG(33 + 2 * warp, clock64());
  }

  // ---- grid barrier, then the outputs: (token, 512 columns) items over all CTAs, 64 threads each, item q
  // on CTA q mod G (spread: a CTA's first item takes microseconds, cold); an item's token weights
  // (inputs, 0 for pairs of other ranks' experts) are loaded before the barrier ----
  const bool sigw = warp == (SM_EPIREL ? SM_THREADS / 32 - 1 : SM_NC + 1);
#pragma unroll 1
  for (int pass = SM_DRYFIN && sigw; pass >= 0; --pass) {  // (the signal warp: pass 1 dry, item 0, no stores)
    const bool dry = pass == 1;
    if (!dry && SM_DRYFIN && sigw) { while (ld_acquire_cta(smem_u32(&s_edone)) < SM_NRB) __nanosleep(128); }
    const int q0 = dry ? 0 : k + G * (tid >> 6);
    float twp[8];
    if (!dry) {
      if (tid < (SM_THREADS / 64) * 64 && q0 < P.bs * 8) {
#pragma unroll
        for (int s2 = 0; s2 < 8; ++s2) {
          const int p = (q0 >> 3) * 8 + s2;
          twp[s2] = (unsigned)(__ldg(P.ids + p) - P.lstart) < (unsigned)P.lcount ? __ldg(P.tw + p) : 0.f;
        }
      }
      __syncthreads();
      if (tid == 0) {  // arrive (release: this CTA's y' rows and sums of squares), wait (acquire)
        red_release(P.sync + 64 + spar, 1);
        while (ld_acquire(P.sync + 64 + spar) < G) {}
      }
      __syncthreads();
      if (tid == 0) SDBG(8, gtime());
      if (k == 0 && tid == 0) P.sync[68] = cidx + 1;  // (every CTA has read cidx: it is past the barrier)
    }
    if (tid < (SM_THREADS / 64) * 64 || dry) {
      for (int q = q0; q < (dry ? 1 : P.bs * 8); q += (SM_THREADS / 64) * G) {  // (q0 + rounds of all item slots)
        const int t = q >> 3, c0 = (q & 7) * 512 + (tid & 63) * 8;
        if (q != q0 || dry) {
#pragma unroll
          for (int s2 = 0; s2 < 8; ++s2)
            twp[s2] = (unsigned)(__ldg(P.ids + t * 8 + s2) - P.lstart) < (unsigned)P.lcount ? __ldg(P.tw + t * 8 + s2) : 0.f;
        }
        float sv[8];
        uint4 u[8];
#pragma unroll
        for (int s2 = 0; s2 < 8; ++s2) {
          sv[s2] = __ldcg(ss + t * 8 + s2);
          u[s2] = __ldcg(reinterpret_cast<const uint4*>(P.ybuf + (size_t)(t * 8 + s2) * KD + c0));
        }
        float acc[8];
#pragma unroll
        for (int v = 0; v < 8; ++v) acc[v] = 0.f;
        if (SMDBG && (tid & 63) == 0 && q == q0 && !dry) { if (__float_as_uint(sv[0]) + u[0].x + 1u == 0u) acc[0] = 1.f; SDBG(30, gtime()); }
#pragma unroll
        for (int s2 = 0; s2 < 8; ++s2) {
          if (twp[s2] == 0.f) continue;
          const float gw = twp[s2] * rsqrtf(sv[s2] * (1.f / KD) + 1e-8f);
          const uint32_t uw[4] = {u[s2].x, u[s2].y, u[s2].z, u[s2].w};
#pragma unroll
          for (int h = 0; h < 4; ++h) {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uw[h]));
            acc[2 * h] += gw * f.x;
            acc[2 * h + 1] += gw * f.y;
          }
        }
        uint4 o;
        uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          __nv_bfloat162 h2 = __floats2bfloat162_rn(acc[2 * h], acc[2 * h + 1]);
          ow[h] = *reinterpret_cast<uint32_t*>(&h2);
        }
        uint4* const dst = reinterpret_cast<uint4*>(P.out + (size_t)t * KD + c0);
        if (!dry) *dst = o;
        else {  // (the output's page and the stored values' dependency, without a store)
          uint32_t z;
          asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(z) : "l"(dst) : "memory");
          if ((z & o.x & o.y & o.z & o.w) == 0x12345678u) P.ss[2] = 0.f;
        }
        if (SMDBG && (tid & 63) == 0 && q == q0 && !dry) SDBG(31, gtime());
      }
    }
  }
  if (tid == 0) { SDBG(9, gtime()); SDBG(27, clock64()); }
}

void moe_small_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor w13, torch::Tensor w2,
                       torch::Tensor gs13, torch::Tensor gs2, torch::Tensor pw, torch::Tensor out,
                       torch::Tensor inter, torch::Tensor ybuf, torch::Tensor ss, torch::Tensor sync,
                       int64_t lstart, int64_t lcount, int64_t grid, int64_t rmax, torch::Tensor dbg) {
  SmParams P;
  P.dbg = dbg.numel() ? reinterpret_cast<long long*>(dbg.data_ptr<int64_t>()) : nullptr;
  P.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  P.ids = ids.data_ptr<int>();
  P.tw = tw.data_ptr<float>();
  P.w13 = w13.data_ptr<uint8_t>();
  P.w2 = w2.data_ptr<uint8_t>();
  P.gs13 = gs13.data_ptr<float>();
  P.gs2 = gs2.data_ptr<float>();
  P.pw = reinterpret_cast<const __nv_bfloat16*>(pw.data_ptr());
  P.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  P.inter = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr());
  P.ybuf = reinterpret_cast<__nv_bfloat16*>(ybuf.data_ptr());
  P.ss = ss.data_ptr<float>();
  P.sync = sync.data_ptr<int>();
  P.bs = (int)x.size(0);
  P.lstart = (int)lstart;
  P.lcount = (int)lcount;
  P.rmax = (int)rmax;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(moe_small<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM_DYN);
    cudaFuncSetAttribute(moe_small<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM_DYN);
    attr = true;
  }
  if (P.bs <= SM_XD2_MAXBS) moe_small<2><<<(int)grid, SM_THREADS, SM_DYN, at::cuda::getCurrentCUDAStream()>>>(P);
  else moe_small<1><<<(int)grid, SM_THREADS, SM_DYN, at::cuda::getCurrentCUDAStream()>>>(P);
}
"""

CPP_SRC = r"""
#include <torch/extension.h>
int64_t max_ctas_per_sm(int64_t bs, int64_t mode);
void moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor w13, torch::Tensor w2,
                 torch::Tensor gs13, torch::Tensor gs2, torch::Tensor pw, torch::Tensor out,
                 torch::Tensor inter, torch::Tensor ybuf, torch::Tensor ss, torch::Tensor sync,
                 int64_t lstart, int64_t lcount, int64_t grid, int64_t mode, torch::Tensor dbg,
                 torch::Tensor xs, torch::Tensor tmaps);
torch::Tensor make_tmaps(torch::Tensor xs, torch::Tensor inter);
void moe_small_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor w13, torch::Tensor w2,
                       torch::Tensor gs13, torch::Tensor gs2, torch::Tensor pw, torch::Tensor out,
                       torch::Tensor inter, torch::Tensor ybuf, torch::Tensor ss, torch::Tensor sync,
                       int64_t lstart, int64_t lcount, int64_t grid, int64_t rmax, torch::Tensor dbg);
"""

_EXT = None
_BGDBG = False
_SMDBG = False  # small/sm_dbg_run.py sets this: moe_small timing stamps  # moe_dbg_run.py sets this before the first call


def _wgmma_defs(ns=(24, 32, 40, 48, 56, 64)):
    """wgmma_n<N>(d, a, desc): D[64 x N] += A[64 x 16] (bf16, registers) x B[16 x N] (bf16, K-major smem)."""
    out = ["template <int N> __device__ __forceinline__ void wgmma_n(float* d, const uint32_t* a, uint64_t desc);"]
    for n in ns:
        r = n // 2
        dl = ", ".join(f"%{i}" for i in range(r))
        al = ", ".join(f"%{r + i}" for i in range(4))
        outs = ", ".join(f'"+f"(d[{i}])' for i in range(r))
        out.append(
            f"template <> __device__ __forceinline__ void wgmma_n<{n}>(float* d, const uint32_t* a, uint64_t desc) {{\n"
            f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{r + 5}, 0;\\n"\n'
            f'      "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{dl}}}, {{{al}}}, %{r + 4}, p, 1, 1, 0;\\n}}\\n"\n'
            f"      : {outs}\n"
            f'      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));\n'
            f"}}")
    return "\n".join(out)


def _ext():
    global _EXT
    if _EXT is None:
        src = CUDA_SRC.replace("#define BGDBG 0", "#define BGDBG 1") if _BGDBG else CUDA_SRC
        src = src.replace("#define BXP 0", "#define BXP " + __import__("os").environ.get("BXP", "0"))
        src = src.replace("WGMMA_DEFS", _wgmma_defs())
        _EXT = load_inline(name="muse_moe_w4a16_c10" + ("_dbg" if _BGDBG else "") + ("_x" + __import__("os").environ["BXP"] if __import__("os").environ.get("BXP") else ""), cpp_sources=CPP_SRC, cuda_sources=src,
                           functions=["moe_forward", "max_ctas_per_sm", "make_tmaps", "moe_small_forward"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"])
    return _EXT


# Where each E2M1 bit goes in a thread's 32-bit word, so that dq_frag's extractions (w & M,
# rotr(w,4) & M, rotr(w,10) & M, rotr(w,14) & 0x00400040 | rotr(w,6) & 0x81808180, with
# M = 0x81C081C0) leave bf16x2 registers whose halves are e2m1 * 2^-126: sign at bit 15, the exponent
# bits at 8..7 and the mantissa bit at 6 (and 16 higher for the upper half).
def _src_bits():
    src = {}
    for j in range(4):
        for h in range(2):
            for b in range(4):
                x = (6, 7, 8, 15)[b] + 16 * h
                if j < 3:
                    s = (0, 4, 10)[j]
                else:
                    s = 14 if x in (6, 22) else 6
                src[(j, h, b)] = (x + s) % 32
    assert len(set(src.values())) == 32
    return src


_SRC = _src_bits()


# moe_big's layout (dq_frag_s): registers 0 and 1 take target bit t from bit t - 2 and t - 6 of w,
# 2 from bit t - 4 of x = rotr(w, 8) (bit t + 4 of w), 3 from bit t + 8 of w (x's bit t) for
# t in {6, 22} and from bit t of w otherwise.
def _src_bits_big():
    src = {}
    for j in range(4):
        for h in range(2):
            for b in range(4):
                t = (6, 7, 8, 15)[b] + 16 * h
                if j < 2:
                    src[(j, h, b)] = t - (2, 6)[j]
                elif j == 2:
                    src[(j, h, b)] = (t + 4) % 32
                else:
                    src[(j, h, b)] = (t + 8) % 32 if t in (6, 22) else t
    assert len(set(src.values())) == 32
    return src


_SRC_BIG = _src_bits_big()


def _pack_expert(codes, sf, interleave, src=None, xor=False):
    """codes uint8 [R, 2048], sf uint8 [R, 256] -> uint8 [R/16, 8, 4608] in the kernel's order."""
    dev = codes.device
    R = codes.shape[0]
    nib = torch.stack((codes & 15, codes >> 4), -1).view(R, 2 * codes.shape[1])
    if interleave:  # tile t = gate rows 8t..8t+7, then up rows 8t..8t+7
        perm = torch.arange(R, device=dev).view(2, R // 16, 8).permute(1, 0, 2).reshape(R)
        nib, sf = nib[perm], sf[perm]
    T = R // 16
    n = nib.view(T, 16, 256, 16).permute(0, 2, 1, 3)  # [t, k-step, row, k in step]
    g = torch.arange(8, device=dev).view(8, 1, 1, 1)
    c = torch.arange(4, device=dev).view(1, 4, 1, 1)
    j = torch.arange(4, device=dev).view(1, 1, 4, 1)
    h = torch.arange(2, device=dev).view(1, 1, 1, 2)
    vals = n[:, :, g + 8 * (j % 2), 2 * c + 8 * (j // 2) + h].to(torch.int64)  # [T, S, 8, 4, 4, 2]
    if xor:  # (moe_big: moe_small's XOR code words, checked bit-exact)
        word = _sm_xor_words(vals)
    else:
        word = torch.zeros(vals.shape[:4], dtype=torch.int64, device=dev)
        for (jj, hh, b), pos in (src or _SRC).items():
            word |= ((vals[..., jj, hh] >> b) & 1) << pos
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    # k-step S = 32w + 4q + i -> [t, w, q, g, c, i]; lane = 4g + c
    word = word.view(T, 8, 8, 4, 8, 4).permute(0, 1, 2, 4, 5, 3).contiguous()
    cb = word.view(torch.uint8).view(T, 8, 4, 1024)
    # scales [row = 8 half + g, S = 32w + 8q + i] -> [t, w, q, g, i, half]
    sb = sf.reshape(T, 2, 8, 8, 4, 8).permute(0, 3, 4, 2, 5, 1).contiguous().view(T, 8, 4, 128)
    # per (tile, warp-slice): 4 pieces of 8 k-steps, each 1024 code bytes then 128 scale bytes
    return torch.cat((cb, sb), dim=3).view(T, 8, 4608)


def _scales_fast_ok(sf):
    b = sf.view(torch.uint8)
    return not bool(((b & 0x80) != 0).any()) and not bool(((b & 0x78) == 0).any())


def _big_scale_words(wb):
    """In place, each piece's 32 scale words [b0 b1 b2 b3] (even step rows g, g+8, odd step rows
    g, g+8) -> b0 << 4 | b2 << 12 | b1 << 20 | rotl(b3, 28), the layout big_scale reads."""
    sw = wb.view(-1, 1152)[:, 1024:]
    b = sw.contiguous().view(-1, 32, 4).to(torch.int64)
    b0, b1, b2, b3 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    w = (b0 << 4) | (b2 << 12) | (b1 << 20) | ((b3 << 28) & 0xF0000000) | (b3 >> 4)
    out = torch.stack([(w >> (8 * i)) & 0xFF for i in range(4)], dim=-1).to(torch.uint8).view(-1, 128)
    sw.copy_(out)


# ---- moe_small's copy of the weights: the per-tile order of w13p (per 16-row tile, 8 warp slices of
# 4 pieces of 1024 code bytes + 128 scale bytes) with moe_big's bit layout (sm_dq: registers 0 and 1
# take target bit t from bits t - 2 and t - 6 of w, 2 from bit t + 4, 3 from t + 8 for t in {6, 22}
# and t otherwise) and scale words (sm_scale: [b0 b1 b2 b3] -> b0 << 4 | b2 << 12 | b1 << 20 | rotl(b3, 28)).
# Codes and scales stay bit-exact, only their bit positions change. ----
def _sm_src_bits():
    src = {}
    for j in range(4):
        for h in range(2):
            for b in range(4):
                t = (6, 7, 8, 15)[b] + 16 * h
                src[(j, h, b)] = t - (2, 6)[j] if j < 2 else (t + 4) % 32 if j == 2 else (t + 8) % 32 if t in (6, 22) else t
    assert len(set(src.values())) == 32
    return src


_SM_SRC = _sm_src_bits()


def _sm_xor_masks():
    """sm_dq reads register k of a code word w as T & (w ^ w << 2), T & (w ^ w << 6), T & rotl(w, 8),
    T & rotl(w, 12), T = 0x81C081C0. As a map of w's 32 bits to d's (d bit 8 k + q = register k's
    q-th T bit, i.e. d holds the eight E2M1 nibbles in register / half order) it is linear over GF(2)
    and invertible: w bit i = parity(d & mask[i])."""
    T = (6, 7, 8, 15, 22, 23, 24, 31)
    rows = []
    for tb in range(32):
        k, q = divmod(tb, 8)
        m = 0
        for b in range(32):
            if _sm_xor_regs(1 << b)[k] >> T[q] & 1:
                m |= 1 << b
        rows.append([m, 1 << tb])
    r = 0
    for b in range(32):
        pv = next(i for i in range(r, 32) if rows[i][0] >> b & 1)
        rows[r], rows[pv] = rows[pv], rows[r]
        for i in range(32):
            if i != r and rows[i][0] >> b & 1:
                rows[i][0] ^= rows[r][0]
                rows[i][1] ^= rows[r][1]
        r += 1
    return [rows[i][1] for i in range(32)]


def _sm_xor_regs(w):  # sm_dq's four registers of w (Python ints or int64 tensors of 32-bit values)
    M = 0xFFFFFFFF
    return ((w ^ (w << 2)) & M & 0x81C081C0, (w ^ (w << 6)) & M & 0x81C081C0,
            (((w << 8) & M) | (w >> 24)) & 0x81C081C0, (((w << 12) & M) | (w >> 20)) & 0x81C081C0)


_SM_XOR = _sm_xor_masks()


def _sm_xor_words(vals):
    """vals int64 [..., 4 registers, 2 halves] of E2M1 nibbles -> int64 code words in sm_dq's layout,
    checked bit-exact: decoding every word gives back every nibble."""
    d = torch.zeros(vals.shape[:-2], dtype=torch.int64, device=vals.device)
    for jj in range(4):
        for hh in range(2):
            d |= vals[..., jj, hh] << (8 * jj + 4 * hh)
    word = torch.zeros_like(d)
    for i, m in enumerate(_SM_XOR):
        x = d & m
        x ^= x >> 16
        x ^= x >> 8
        x ^= x >> 4
        x ^= x >> 2
        x ^= x >> 1
        word |= (x & 1) << i
    regs = _sm_xor_regs(word)
    for jj in range(4):
        for hh in range(2):
            r = regs[jj] >> (16 * hh)
            nib = ((r >> 6) & 1) | (((r >> 7) & 1) << 1) | (((r >> 8) & 1) << 2) | (((r >> 15) & 1) << 3)
            if not torch.equal(nib, vals[..., jj, hh]):
                raise RuntimeError("moe_small XOR repack is not bit-exact")
    return word



def _sm_pack_expert(codes, sf, interleave):
    """codes uint8 [R, 2048], sf uint8 [R, 256] -> uint8 [R/16, 8, 4608] in moe_small's order."""
    dev = codes.device
    R = codes.shape[0]
    nib = torch.stack((codes & 15, codes >> 4), -1).view(R, 2 * codes.shape[1])
    if interleave:  # tile t = gate rows 8t..8t+7, then up rows 8t..8t+7
        perm = torch.arange(R, device=dev).view(2, R // 16, 8).permute(1, 0, 2).reshape(R)
        nib, sf = nib[perm], sf[perm]
    T = R // 16
    n = nib.view(T, 16, 256, 16).permute(0, 2, 1, 3)  # [t, k-step, row, k in step]
    g = torch.arange(8, device=dev).view(8, 1, 1, 1)
    c = torch.arange(4, device=dev).view(1, 4, 1, 1)
    j = torch.arange(4, device=dev).view(1, 1, 4, 1)
    h = torch.arange(2, device=dev).view(1, 1, 1, 2)
    vals = n[:, :, g + 8 * (j % 2), 2 * c + 8 * (j // 2) + h].to(torch.int64)  # [T, S, 8, 4, 4, 2]
    word = _sm_xor_words(vals)
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    # k-step S = 32w + 4q + i -> [t, w, q, g, c, i]; lane = 4g + c
    word = word.view(T, 8, 8, 4, 8, 4).permute(0, 1, 2, 4, 5, 3).contiguous()
    cb = word.view(torch.uint8).view(T, 8, 4, 1024)
    # scales [row = 8 half + g, S = 32w + 8q + i] -> [t, w, q, g, i, half] -> scale words
    b = sf.reshape(T, 2, 8, 8, 4, 8).permute(0, 3, 4, 2, 5, 1).contiguous().view(T, 8, 4, 32, 4).to(torch.int64)
    b0, b1, b2, b3 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    sw = (b0 << 4) | (b2 << 12) | (b1 << 20) | ((b3 << 28) & 0xF0000000) | (b3 >> 4)
    sb = torch.stack([(sw >> (8 * i)) & 0xFF for i in range(4)], dim=-1).to(torch.uint8).view(T, 8, 4, 128)
    x = torch.cat((cb, sb), dim=3).view(T // 2, 2, 4, 2, 4, 1152)  # [pair, tile, q, w >> 2, w & 3, 1152]
    return x.permute(0, 2, 3, 4, 1, 5).contiguous().view(T, 8, 4608)


def prepare(weights: Weights):
    ext = _ext()
    dev = weights["w13"].device
    E = weights["w13"].shape[0]
    fast = _scales_fast_ok(weights["w13_sf"]) and _scales_fast_ok(weights["w2_sf"])
    state = {"weights": weights, "fast": fast}
    if fast:
        w13p = torch.empty((E, weights["w13"].shape[1] // 16, 8, 4608), dtype=torch.uint8, device=dev)
        w2p = torch.empty((E, weights["w2"].shape[1] // 16, 8, 4608), dtype=torch.uint8, device=dev)
        for e in range(E):
            w13p[e] = _pack_expert(weights["w13"][e], weights["w13_sf"][e].view(torch.uint8), True)
            w2p[e] = _pack_expert(weights["w2"][e], weights["w2_sf"][e].view(torch.uint8), False)
        # moe_big's copy: [expert][16-tile block][128 of K][tile][1152 B], so a stage is one or two
        # contiguous 18 KB copies (TMA bulk copies stream far better large than per tile)
        w13b = torch.empty_like(w13p)
        w2b = torch.empty_like(w2p)
        for e in range(E):
            p13 = _pack_expert(weights["w13"][e], weights["w13_sf"][e].view(torch.uint8), True, xor=True)
            p2 = _pack_expert(weights["w2"][e], weights["w2_sf"][e].view(torch.uint8), False, xor=True)
            w13b[e].view(-1, 32, 16, 1152).copy_(p13.view(-1, 16, 32, 1152).permute(0, 2, 1, 3))
            w2b[e].view(-1, 32, 16, 1152).copy_(p2.view(-1, 16, 32, 1152).permute(0, 2, 1, 3))
            _big_scale_words(w13b[e])
            _big_scale_words(w2b[e])
        state.update(
            w13p=w13p, w2p=w2p, w13b=w13b, w2b=w2b,
            gs13=weights["w13_gs"].float().contiguous(), gs2=weights["w2_gs"].float().contiguous(),
            pw=weights["post_norm_w"].contiguous(),
            ss=torch.zeros(8 * MAX_BS, dtype=torch.float32, device=dev),
            sync=torch.zeros(256, dtype=torch.int32, device=dev),
            sync_b=torch.zeros(768, dtype=torch.int32, device=dev),  # moe_big: call number, two counter banks
            ybuf_s=torch.zeros((8 * BIG_MAXBS, H), dtype=torch.float32, device=dev),  # moe_big adds into it
            sms=torch.cuda.get_device_properties(dev).multi_processor_count,
            grid={},
            sdbg=torch.zeros((132 * 64 if _SMDBG else 0,), dtype=torch.int64, device=dev),
            sss=torch.zeros((2 * 256,), dtype=torch.float32, device=dev),  # moe_small: sums of squares, two calls
            ssync=torch.zeros((128,), dtype=torch.int32, device=dev),  # moe_small: W13 counters, barrier, claims, call index
            dbg=torch.zeros((1024 * 32 if _BGDBG else 0,), dtype=torch.int64, device=dev),
            xs=torch.zeros((8 * BIG_MAXBS, H), dtype=torch.bfloat16, device=dev),
            inter_s=torch.zeros((8 * BIG_MAXBS, H), dtype=torch.bfloat16, device=dev),
        )
    if fast:  # moe_small's copy of the weights
        state["w13s"] = torch.empty_like(state["w13p"])
        state["w2s"] = torch.empty_like(state["w2p"])
        for e in range(E):
            state["w13s"][e] = _sm_pack_expert(weights["w13"][e], weights["w13_sf"][e].view(torch.uint8), True)
            state["w2s"][e] = _sm_pack_expert(weights["w2"][e], weights["w2_sf"][e].view(torch.uint8), False)
    if fast:
        state["tmaps"] = ext.make_tmaps(state["xs"], state["inter_s"])
        state["tmaps_ptr"] = (state["xs"].data_ptr(), state["inter_s"].data_ptr())  # (see kernel_fn)
    torch.cuda.synchronize()
    return state


def _reference_path(data, weights):
    cfg = data["config"]
    x = data["hidden_states"]
    ids = data["topk_ids"].long()
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    for e in range(cfg["local_start"], cfg["local_start"] + cfg["local_count"]):
        g = (data["topk_weights"] * (ids == e)).sum(-1)
        w13 = dequantize(weights["w13"][e], weights["w13_sf"][e], weights["w13_gs"][e]).to(torch.bfloat16)
        hh = x @ w13.T
        inter = torch.nn.functional.silu(hh[:, :cfg["d_expert"]].float()) * hh[:, cfg["d_expert"]:].float()
        w2 = dequantize(weights["w2"][e], weights["w2_sf"][e], weights["w2_gs"][e]).to(torch.bfloat16)
        y = (inter.to(torch.bfloat16) @ w2.T).float() * (1.0 + weights["post_norm_w"].float())
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-8)
        out += g[:, None] * y
    return out.to(torch.bfloat16)


def kernel_fn(data: Inputs, state) -> torch.Tensor:
    cfg = data["config"]
    x = data["hidden_states"]
    bs = x.shape[0]
    if (not state["fast"] or cfg["local_count"] > 32 or bs > MAX_BS or cfg["d_hidden"] != H
            or cfg["d_expert"] != H or cfg["top_k"] != 8):
        return _reference_path(data, state["weights"])
    if bs <= SMALL_MAXBS and cfg["local_count"] <= 32:
        out = torch.empty_like(x)
        inter = torch.empty((bs * 8, H), dtype=torch.bfloat16, device=x.device)
        ybuf = torch.empty((bs * 8, H), dtype=torch.bfloat16, device=x.device)
        _ext().moe_small_forward(x.contiguous(), data["topk_ids"].contiguous(), data["topk_weights"].contiguous(),
                                 state["w13s"], state["w2s"], state["gs13"], state["gs2"], state["pw"], out,
                                 inter, ybuf, state["sss"], state["ssync"], cfg["local_start"], cfg["local_count"],
                                 min(128, state["sms"]) if bs == 1 else state["sms"], SMALL_RMAX, state["sdbg"])
        return out
    mode = 1 if BIG_MINBS <= bs <= BIG_MAXBS else 0
    grid = state["grid"].get(bs)
    if grid is None:
        grid = state["grid"][bs] = state["sms"] * max(1, _ext().max_ctas_per_sm(bs, mode))
    out = torch.empty_like(x)
    inter = state["inter_s"] if mode == 1 else torch.empty((bs * 8, H), dtype=torch.bfloat16, device=x.device)
    ybuf = state["ybuf_s"] if mode == 1 else torch.empty((bs * 8, H), dtype=torch.float32, device=x.device)
    if state.get("tmaps_ptr") != (state["xs"].data_ptr(), state["inter_s"].data_ptr()):
        # the TMA descriptors hold xs / inter_s addresses: re-encode them for a copied state (the judge runs
        # kernel_fn on cloned copies of prepare()'s state, whose tmaps would still point at the originals)
        state["tmaps"] = _ext().make_tmaps(state["xs"], state["inter_s"])
        state["tmaps_ptr"] = (state["xs"].data_ptr(), state["inter_s"].data_ptr())
    _ext().moe_forward(x.contiguous(), data["topk_ids"].contiguous(), data["topk_weights"].contiguous(),
                       state["w13b" if mode == 1 else "w13p"], state["w2b" if mode == 1 else "w2p"], state["gs13"], state["gs2"], state["pw"], out,
                       inter, ybuf, state["ss"], state["sync_b" if mode == 1 else "sync"], cfg["local_start"], cfg["local_count"], grid, mode, state["dbg"],
                       state["xs"], state["tmaps"])
    return out
