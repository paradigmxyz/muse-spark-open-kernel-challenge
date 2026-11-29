// Copyright vjeux (https://github.com/vjeux/okc-2026, f35a41e, muse_prefill_layer.py).
// Modified by lxe, November 2026: serving precision and SGLang's packed NVFP4 bank.
// Licensed under the Apache License, Version 2.0.
// You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0.
// Unless required by applicable law or agreed to in writing, software is
// distributed on an AS IS BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND.
// See the License for the specific language governing permissions and limitations.

// Grouped NVFP4 (W4A16) expert GEMMs for SM90 at many rows per expert (prefill chunks, above 3,072 local routes).
// Rows are gathered per expert into 32..256-row token tiles; one persistent kernel runs both GEMMs, streaming weights
// through a smem ring to two consumer warpgroups that decode NVFP4 in registers (wgmma A operand, token rows B).
// Lossless: FP32 accumulation with no split of K, Marlin's two BF16 roundings per GEMM, stock's SiLU bit for bit.
// The tile width sets the FP32 sum order, so outputs match Marlin to the last bits, not bit for bit.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include "../muse_spark/sm90_ptx.cuh"
#include "sm90_nvfp4_moe_common.cuh"
#include <cstdint>
#include <cuda_bf16.h>

namespace sglang {

namespace sm90_nvfp4_moe_grouped {
using namespace sm90_nvfp4_moe_common;
using namespace muse_ptx;

#define DEVI __device__ __forceinline__

__device__ __forceinline__ void pdl_enter() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
}

constexpr int KS = 64;             // k-blocks of 64 columns (K = 4096)
constexpr int WBLK = 4096;         // code bytes of one k-block (128 rows x 64 columns) in the packed bank
constexpr int SCALE_BYTES = 2048;  // block scales of one 128-row x 256-column half-stage
// Local id of the optional helper expert (another rank's expert run here for one launch).
constexpr int HELPER_EXPERT = 32;
// Packed bytes of one expert: rows x (4096 columns at 4 bits + one FP8 scale per 16 columns); gate/up has 8192 rows.
constexpr int64_t GATE_UP_EXPERT_BYTES = 8192LL * (4096 / 2 + 4096 / 16);
constexpr int64_t DOWN_EXPERT_BYTES = 4096LL * (4096 / 2 + 4096 / 16);

// wgmma descriptor for a K-major, 128B-swizzled B tile: rows of 128 B, 8-row atoms of 1024 B (SBO).
DEVI uint64_t desc_sw128(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}

DEVI uint32_t bf162_u32(__nv_bfloat162 v) {
  return *reinterpret_cast<uint32_t*>(&v);
}
DEVI void stmatrix_x4_trans(uint32_t addr, const uint32_t (&r)[4]) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr),
               "r"(r[0]),
               "r"(r[1]),
               "r"(r[2]),
               "r"(r[3])
               : "memory");
}
// Packed bank (sm90_nvfp4_moe.py, _pack_tile): per expert, 256-row tiles of 16 stages; a stage is two 128-row
// halves of 4 x WBLK code bytes followed by SCALE_BYTES.
DEVI const uint8_t* bank_half(const uint8_t* bank, int e, int NT, int ntile, int kb) {
  constexpr size_t HALF = 4 * WBLK + SCALE_BYTES;
  return bank + ((size_t)((e * (NT >> 1) + (ntile >> 1)) * 16 + (kb >> 2))) * (2 * HALF) + (size_t)(ntile & 1) * HALF;
}

struct Args {
  const uint8_t* wrep;  // packed bank, addressed through bank_half
  const uint8_t* xt;    // activations in tile layout: a tile starting at row r0 is at byte r0 * 8192
  const int4* tiles;    // (expert, row0, width, real rows)
  const int* ntiles;
  const float* gscale;
  const uint8_t* wrep_h;  // one-expert helper bank for local expert 32 (unused without a helper)
  const float* gscale_h;
  uint8_t* out;  // GATED: tile layout; else row-major bf16 [rows, 4096]
  int NT;
  int* counter;  // persistent work queue (zeroed before launch)
  // 16 from the host: multiplies by it stay IMAD (FMA pipe), where a literal becomes an integer-pipe shift.
  uint32_t mul16;
};
constexpr int SLOT = 43008;  // bytes per ring slot (1024-aligned): fits one stage of any tile width
constexpr int NSLOT = 4;

// k-blocks per ring stage by tile width: a stage must fit SLOT and kps must divide 64 (stage_fits, asserted per width
// in consumer_item).
__host__ __device__ constexpr int kps_for(int n) {
  return n >= 160 ? 1 : (n <= 32 ? 4 : 2);
}
__host__ __device__ constexpr bool stage_fits(int n) {
  return kps_for(n) * (n * 128 + WBLK) + SCALE_BYTES <= SLOT && KS % kps_for(n) == 0;
}
// Widest tile that takes the small-tile schedule in consumer_item (GROUP4).
constexpr int GROUP4_MAX_N = 128;

// pubq in smem: 8 entries of 32 B (dst, done, kind, amount) at base + 256; base + 240 = jobs published (release by
// consumer thread 0), + 244 = its own count, + 248 = jobs whose staging the publisher has read.
DEVI void enqueue_out(volatile long long* pubq, void* dst, int* done, int kind, int amount) {
  volatile int* cnt = reinterpret_cast<volatile int*>(pubq) - 3;
  const int n = *cnt;
  volatile long long* e = pubq + 4 * (n & 7);
  e[0] = (long long)dst;
  e[1] = (long long)done;
  reinterpret_cast<volatile int*>(e)[4] = kind;
  reinterpret_cast<volatile int*>(e)[5] = amount;
  *cnt = n + 1;
  asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32((const void*)(pubq - 2))), "r"(n + 1) : "memory");
}
DEVI void wait_staging_free(volatile long long* pubq) {
  const int n = *(reinterpret_cast<volatile int*>(pubq) - 3);
  const uint32_t a = smem_u32((const void*)(reinterpret_cast<volatile int*>(pubq) - 2));
  while (true) {
    int f;
    asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(f) : "r"(a) : "memory");
    if (f >= n) break;
  }
}

// Fused kernel threads: producer warpgroup 0..127 (thread 0 loads, warp 1 publishes), consumers 128..383.
constexpr int CONSUMER_BASE = 128, PRODUCER_BASE = 0, FUSED_THREADS = 384;
// IMAD multipliers only for small tiles (N = 128 measured 2-3% slower with them).
constexpr int IMAD_MAX_N = 64;
// One work item on the 256 consumer threads: a tile of N token rows times one 128-row weight n-tile over K = 4096.
// GEMM1 (GATED) writes silu(gate) * up in tile layout; GEMM2 writes BF16 rows.
template <int N>
DEVI void consumer_item(
    const Args& p,
    uint8_t* ring,
    uint8_t* stg,
    uint32_t bars,
    int& slot,
    uint32_t& ph,
    int e,
    int row0,
    int ntile,
    bool GATED,
    int* done,
    volatile long long* pubq) {
  const uint32_t m16 = N <= IMAD_MAX_N ? p.mul16 : 16u;
  constexpr int KPS = kps_for(N);
  static_assert(stage_fits(N), "stage does not fit a ring slot");
  constexpr int XB = N * 128;
  const int ctid = threadIdx.x - CONSUMER_BASE;
  const int wg = ctid >> 7;
  const int w = (ctid >> 5) & 3;
  const int lane = ctid & 31;
  const int g = lane >> 2, t = lane & 3;
  constexpr bool GROUP4 = N <= GROUP4_MAX_N;
  // Small tiles: one commit group per stage with the next stage's decode overlapping it, and 2 or 4 FP32 accumulator
  // sets summed in the epilogue so short groups do not form one dependency chain.
  constexpr int NACC = GROUP4 ? (N <= 32 ? 4 : 2) : 1;
  float acc[128];
  float acc2[128];
  float acc3[128], acc4[128];
#pragma unroll
  for (int i = 0; i < N / 2; ++i) {
    acc[i] = 0.f;
    if (NACC > 1) acc2[i] = 0.f;
    if (NACC > 2) acc3[i] = acc4[i] = 0.f;
  }
  uint32_t afrag[GROUP4 ? 8 : 2][4];
  int prev = -1;
  const int woff = ((wg * 4 + w) * 32 + lane) * 16, soff = KPS * WBLK + ((wg * 4 + w) * 32 + lane) * 8;
  mbar_wait(bars + 8 * slot, ph);
  uint4 nwq = *reinterpret_cast<const uint4*>(ring + slot * SLOT + KPS * XB + woff);
  uint2 nsc = *reinterpret_cast<const uint2*>(ring + slot * SLOT + KPS * XB + soff);
  for (int it = 0; it < KS / KPS; ++it) {
    uint8_t* st = ring + slot * SLOT;
    const uint8_t* wbase = st + KPS * XB + woff;
    const uint8_t* sbase = st + KPS * XB + soff;
    const uint64_t dbase = desc_sw128(smem_u32(st));
    if (it > 0) {
      mbar_wait(bars + 8 * slot, ph);
      nwq = *reinterpret_cast<const uint4*>(wbase);
      nsc = *reinterpret_cast<const uint2*>(sbase);
    }
#pragma unroll
    for (int kk = 0; kk < KPS; ++kk) {
      const uint4 wq = nwq;
      const uint2 sc = nsc;
      if (kk + 1 < KPS) {
        nwq = *reinterpret_cast<const uint4*>(wbase + (kk + 1) * WBLK);
        nsc = *reinterpret_cast<const uint2*>(sbase);
      }
      const uint64_t desc = dbase + (uint64_t)((kk * XB) >> 4);
      if constexpr (GROUP4) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
          const uint32_t sw = j < 2 ? sc.x : sc.y;
          decode_scaled_word(q, sw, j, m16, afrag[(kk & 1) * 4 + j]);
        }
        wg_fence();
#pragma unroll
        for (int j = 0; j < 4; ++j)
          wgmma_rs<N>(
              NACC > 2 ? ((kk & 1) ? ((j & 1) ? acc4 : acc2) : ((j & 1) ? acc3 : acc))
                       : ((NACC > 1 && (kk & 1)) ? acc2 : acc),
              afrag[(kk & 1) * 4 + j],
              desc + 2 * j);
        wg_commit();
        wg_wait<1>();
        // the previous stage's MMAs are complete: hand its slot back early
        if (kk == 0 && prev >= 0) {
          mbar_arrive(bars + 8 * NSLOT + 8 * prev);
        }
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
          const uint32_t sw = j < 2 ? sc.x : sc.y;
          decode_scaled_word(q, sw, j, m16, afrag[j & 1]);
          wg_fence();
          wgmma_rs<N>(acc, afrag[j & 1], desc + 2 * j);
          wg_commit();
          wg_wait<1>();
          if (kk == 0 && j == 0 && prev >= 0) {
            mbar_arrive(bars + 8 * NSLOT + 8 * prev);
          }
        }
      }
    }
    prev = slot;
    if (++slot == NSLOT) {
      slot = 0;
      ph ^= 1;
    }
  }
  wg_wait<0>();
  mbar_arrive(bars + 8 * NSLOT + 8 * prev);
  if constexpr (NACC > 3) {
#pragma unroll
    for (int i = 0; i < N / 2; ++i)
      acc[i] = (acc[i] + acc3[i]) + (acc2[i] + acc4[i]);
  } else if constexpr (NACC > 1) {
#pragma unroll
    for (int i = 0; i < N / 2; ++i)
      acc[i] += acc2[i];
  }
  const float cs = e == HELPER_EXPERT ? p.gscale_h[0] : p.gscale[e];
  // Epilogue through the staging buffer, once the publisher has read the previous item's.
  if (ctid == 0) wait_staging_free(pubq);
  named_bar_sync(1, 256);
  if (GATED) {
    // stmatrix.trans: each 8-token fragment is an 8x8 [row][token] matrix, stored transposed into tile layout
    const int q = wg * 4 + w;
#pragma unroll
    for (int j4 = 0; j4 < N / 32; ++j4) {
      uint32_t r[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int jj = 4 * j4 + u;
        const float h0 = silu_mul_as_stock(marlin_round(acc[4 * jj], cs), marlin_round(acc[4 * jj + 2], cs));
        const float h1 = silu_mul_as_stock(marlin_round(acc[4 * jj + 1], cs), marlin_round(acc[4 * jj + 3], cs));
        r[u] = bf162_u32(__floats2bfloat162_rn(h0, h1));
      }
      const int rr = lane & 7, tokr = 8 * (4 * j4 + (lane >> 3)) + rr;
      const uint32_t addr = smem_u32(stg + tokr * 128 + ((q ^ rr) << 4));
      stmatrix_x4_trans(addr, r);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    named_bar_sync(1, 256);
    if (ctid == 0) enqueue_out(pubq, p.out + (size_t)row0 * 8192 + (size_t)ntile * N * 128, done, 0, N * 128);
  } else {
    // Halves of up to 128 tokens via staging (272 B pitch): the publisher copies the last, consumers the first.
    const int c0 = (wg * 4 + w) * 16 + g;
    auto gemm2_half = [&]<int half, int NJ>() {
      if (half) named_bar_sync(1, 256);
      if constexpr (NJ >= 2) {
#pragma unroll
        for (int j2 = 0; j2 < NJ / 2; ++j2) {
          uint32_t r[4];
#pragma unroll
          for (int u = 0; u < 2; ++u) {
            const int ai = 4 * (2 * j2 + u + half * 16);
            r[2 * u] = bf162_u32(__floats2bfloat162_rn(marlin_round(acc[ai], cs), marlin_round(acc[ai + 1], cs)));
            r[2 * u + 1] =
                bf162_u32(__floats2bfloat162_rn(marlin_round(acc[ai + 2], cs), marlin_round(acc[ai + 3], cs)));
          }
          const int m = lane >> 3, rr = lane & 7;
          const int tl = 8 * (2 * j2 + (m >> 1)) + rr;
          const uint32_t addr = smem_u32(stg + tl * 272 + ((wg * 4 + w) * 16 + 8 * (m & 1)) * 2);
          stmatrix_x4_trans(addr, r);
        }
      } else {
#pragma unroll
        for (int jj = 0; jj < NJ; ++jj) {
#pragma unroll
          for (int b = 0; b < 2; ++b) {
            const int tl = 8 * jj + 2 * t + b;
            const int ai = 4 * (jj + half * 16) + b;
            __nv_bfloat16* r = reinterpret_cast<__nv_bfloat16*>(stg + tl * 272);
            r[c0] = __float2bfloat16_rn(marlin_round(acc[ai], cs));
            r[c0 + 8] = __float2bfloat16_rn(marlin_round(acc[ai + 2], cs));
          }
        }
      }
      constexpr int ntok = 8 * NJ;
      if (half == (N > 128 ? 1 : 0)) {
        named_bar_sync(1, 256);
        if (ctid == 0) enqueue_out(pubq, p.out + ((size_t)(row0 + half * 128) * 4096 + ntile * 128) * 2, done, 1, ntok);
      } else {
        named_bar_sync(1, 256);
        for (int i = ctid; i < ntok * 16; i += 256) {
          const int tl = i >> 4, c = i & 15;
          *reinterpret_cast<uint4*>(p.out + ((size_t)(row0 + half * 128 + tl) * 4096 + ntile * 128) * 2 + c * 16) =
              *reinterpret_cast<const uint4*>(stg + tl * 272 + c * 16);
        }
      }
    };
    gemm2_half.template operator()<0, (N > 128 ? 16 : N / 8)>();
    if constexpr (N > 128) gemm2_half.template operator()<1, (N - 128) / 8>();
  }
}

struct FusedArgs {
  Args g1, g2;  // GEMM1 (gate/up, gated, writes intermediate in tile layout) and GEMM2 (down)
  int* done;    // [max tiles] GEMM1 n-tiles finished per token tile (zeroed before launch)
};

// Both expert GEMMs in one persistent launch (grid = #SMs): the queue holds every GEMM1 item, then every GEMM2 item;
// a GEMM2 item waits for all GEMM1 n-tiles of its token tile. FINE adds the 160/192 widths.
template <int FINE>
__global__ void __launch_bounds__(FUSED_THREADS, 1) moe_fused_persistent(FusedArgs fa) {
  pdl_enter();
  // smem: barriers at base, pubq counters at 240, pubq at 256, item ring at 512, slot ring at 1024, then staging
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t pad = ((raw + 1023) & ~1023u) - raw;
  uint8_t* base = smem_raw + pad;
  const uint32_t bars = smem_u32(base);
  const uint32_t ibar = bars + 16 * NSLOT;
  volatile int* iring = reinterpret_cast<volatile int*>(base + 512);
  uint8_t* ring = base + 1024;
  uint8_t* stg = ring + NSLOT * SLOT;
  volatile long long* pubq = reinterpret_cast<volatile long long*>(base + 256);
  if (threadIdx.x == 0) {
    *reinterpret_cast<volatile int*>(base + 240) = 0;
    *reinterpret_cast<volatile int*>(base + 244) = 0;
    *reinterpret_cast<volatile int*>(base + 248) = 0;
    for (int s = 0; s < NSLOT; ++s) {
      mbar_init(bars + 8 * s, 1);
      mbar_init(bars + 8 * NSLOT + 8 * s, 8 * 32);  // empty: every consumer lane arrives, ordering its own reads
    }
    for (int k = 0; k < 2; ++k) {
      mbar_init(ibar + 8 * k, 1);
      mbar_init(ibar + 16 + 8 * k, 256);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int nt = *fa.g1.ntiles;
  const int n1 = nt * fa.g1.NT, nitems = n1 + nt * fa.g2.NT;
  int slot = 0;
  uint32_t ph = 0;
  if (threadIdx.x < 128) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (threadIdx.x == PRODUCER_BASE) {
      // loader: claims items into a 2-entry item ring and streams their stages into the slot ring
      int k = 0;
      uint32_t iph = 0;
      while (true) {
        mbar_wait(ibar + 16 + 8 * k, iph ^ 1);
        const int item = atomicAdd(fa.g1.counter, 1);
        iring[k] = item;
        mbar_arrive(ibar + 8 * k);
        if (item >= nitems) break;
        const bool second = item >= n1;
        const Args& p = second ? fa.g2 : fa.g1;
        const int it2 = second ? item - n1 : item;
        const int tile = it2 / p.NT, ntile = it2 - tile * p.NT;
        const int4 ti = p.tiles[tile];
        const int e = ti.x, row0 = ti.y, n = ti.z;
        const uint8_t* wb = e == HELPER_EXPERT ? p.wrep_h : p.wrep;
        const int eb = e == HELPER_EXPERT ? 0 : e;
        // GEMM2 reads intermediate rows other CTAs wrote: acquire the tile's done count, then order the bulk loads
        // after it
        if (second) {
          const int need = fa.g1.NT;
          int v;
          while (true) {
            asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(fa.done + tile) : "memory");
            if (v >= need) break;
            __nanosleep(64);
          }
          asm volatile("fence.proxy.async.global;" ::: "memory");
        }
        const int kps = kps_for(n);
        const uint32_t xb = n * 128;
        const uint8_t* xsrc = p.xt + (size_t)row0 * 8192;
        prefetch_l2(bank_half(wb, eb, p.NT, ntile, 0), kps * WBLK);
        for (int it = 0; it < KS / kps; ++it) {
          if (it + 1 < KS / kps)
            prefetch_l2(bank_half(wb, eb, p.NT, ntile, (it + 1) * kps) + (((it + 1) * kps) & 3) * WBLK, kps * WBLK);
          mbar_wait(bars + 8 * NSLOT + 8 * slot, ph ^ 1);
          const uint32_t full = bars + 8 * slot;
          mbar_expect_tx(full, kps * (xb + WBLK) + SCALE_BYTES);
          const uint32_t dst = smem_u32(ring + slot * SLOT);
          const uint8_t* half = bank_half(wb, eb, p.NT, ntile, it * kps);
          bulk_g2s(dst, xsrc + (size_t)it * kps * xb, kps * xb, full);
          bulk_g2s(dst + kps * xb, half + ((it * kps) & 3) * WBLK, kps * WBLK, full);
          bulk_g2s(dst + kps * (xb + WBLK), half + 4 * WBLK, SCALE_BYTES, full);
          if (++slot == NSLOT) {
            slot = 0;
            ph ^= 1;
          }
        }
        k ^= 1;
        if (k == 0) iph ^= 1;
      }
    } else if (threadIdx.x >= PRODUCER_BASE + 32 && threadIdx.x < PRODUCER_BASE + 64) {
      // publisher: copies staged tiles out, frees the staging buffer once read, and for GEMM1 tiles waits for the
      // writes, then bumps the tile's done count with a GPU-scope release
      const int lane = threadIdx.x - (PRODUCER_BASE + 32);
      const uint32_t stg_s = smem_u32(stg);
      int seen = 0;
      while (true) {
        int r = 0;
        asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(r) : "r"(smem_u32(base + 240)) : "memory");
        r = __shfl_sync(0xffffffffu, r, 0);
        const int avail = r < 0 ? -r - 1 : r;
        while (seen < avail) {
          volatile long long* e = pubq + 4 * (seen & 7);
          uint8_t* dst = reinterpret_cast<uint8_t*>(e[0]);
          int* d = reinterpret_cast<int*>(e[1]);
          const int kind = reinterpret_cast<volatile int*>(e)[4], amount = reinterpret_cast<volatile int*>(e)[5];
          if (kind == 0) {
            if (lane == 0) {
              bulk_s2g(dst, stg_s, amount);
              asm volatile("cp.async.bulk.commit_group;" ::: "memory");
              asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
            }
          } else {
            for (int i = lane; i < amount * 16; i += 32) {
              const int tl = i >> 4, c = i & 15;
              *reinterpret_cast<uint4*>(dst + (size_t)tl * 8192 + c * 16) =
                  *reinterpret_cast<const uint4*>(stg + tl * 272 + c * 16);
            }
          }
          __syncwarp();
          asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(base + 248)), "r"(seen + 1) : "memory");
          if (lane == 0) {
            if (d) {
              if (kind == 0) {
                asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
                asm volatile("fence.proxy.async.global;" ::: "memory");
              }
              asm volatile("fence.acq_rel.gpu;" ::: "memory");
              atomicAdd(d, 1);
            }
          }
          ++seen;
        }
        if (r < 0) break;
        __nanosleep(64);
      }
      asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    }
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
    int k = 0;
    uint32_t iph = 0;
    volatile long long* pq = pubq;
    while (true) {
      mbar_wait(ibar + 8 * k, iph);
      const int item = iring[k];
      named_bar_sync(1, 256);
      mbar_arrive(ibar + 16 + 8 * k);  // all: each reader orders its own read
      if (item >= nitems) {
        // queue drained: publish -(count + 1) so the publisher exits after the last job
        if (threadIdx.x == CONSUMER_BASE) {
          const int pubn = *reinterpret_cast<volatile int*>(base + 244);
          asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(base + 240)), "r"(-(pubn + 1)) : "memory");
        }
        break;
      }
      k ^= 1;
      if (k == 0) iph ^= 1;
      const bool first = item < n1;
      const Args& p = first ? fa.g1 : fa.g2;
      const int it2 = first ? item : item - n1;
      const int tile = it2 / p.NT, ntile = it2 - tile * p.NT;
      const int4 ti = p.tiles[tile];
      int* dn = first ? fa.done + tile : nullptr;
      switch (ti.z) {
        case 32:
          consumer_item<32>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pq);
          break;
        case 64:
          consumer_item<64>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pq);
          break;
        case 128:
          consumer_item<128>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pq);
          break;
        case 160:
          if constexpr (FINE != 0) {
            consumer_item<160>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pq);
          }
          break;
        case 192:
          if constexpr (FINE != 0) {
            consumer_item<192>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pq);
          }
          break;
        default:
          consumer_item<256>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pq);
          break;
      }
    }
  }
}

// Last tile of an expert: 32/64 rows if they fit; fine adds 160, 192 (a third width serializes wgmma, ptxas C7512).
DEVI int rem_tile(int r, int fine) {
  if (r == 0) return 0;
  if (r <= 32) return 32;
  if (r <= 64) return 64;
  if (!fine) return r <= 128 ? 128 : 256;
  if (r <= 128) return 128;
  if (r <= 160) return 160;
  if (r <= 192) return 192;
  return 256;
}
// Without fine widths, 129..192 remainder rows become 128 + 32/64 (cheaper than one 256-row tile).
DEVI void rem_tiles(int r, int fine, int& na, int& nb) {
  if (!fine && r > 128 && r <= 192) {
    na = 128;
    nb = rem_tile(r - 128, 0);
  } else {
    na = rem_tile(r, fine);
    nb = 0;
  }
}
// One warp, lane e = expert e: offsets, rows per expert and the tile list, widest first (longest processing time first).
DEVI void plan_warp(
    const int* __restrict__ counts,
    int* __restrict__ offsets,
    int4* __restrict__ tiles,
    int* __restrict__ ntiles,
    int* __restrict__ rows_per_expert,
    int fine,
    int e,
    int helper) {
  const int c = counts[e];
  const int full = c >> 8, r = c & 255;
  int nr, nb;
  rem_tiles(r, fine, nr, nb);
  const int rows = full * 256 + nr + nb;
  const int nt = full + (nr > 0) + (nb > 0);
  int cnt[10];
  cnt[0] = rows;
#pragma unroll
  for (int k = 0; k < 8; ++k)
    cnt[1 + k] = (k == 0 ? full : 0) + (nr == 256 - 32 * k) + (nb == 256 - 32 * k);
  cnt[9] = nt;
  int incl[10];
#pragma unroll
  for (int k = 0; k < 10; ++k) {
    int v = cnt[k];
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int a2 = __shfl_up_sync(0xffffffffu, v, o);
      if (e >= o) v += a2;
    }
    incl[k] = v;
  }
  int tot[10];
#pragma unroll
  for (int k = 0; k < 10; ++k)
    tot[k] = __shfl_sync(0xffffffffu, incl[k], 31);
  const int r0 = incl[0] - rows;
  offsets[e] = r0;
  rows_per_expert[e] = rows;
  if (e == 31) {
    // The helper (local expert 32) appends its tiles after the bank experts'.
    int nt_all = tot[9];
    if (helper) {
      const int ch = counts[HELPER_EXPERT], hf = ch >> 8, hr = ch & 255;
      int hnr, hnb;
      rem_tiles(hr, fine, hnr, hnb);
      const int h0 = tot[0];
      offsets[HELPER_EXPERT] = h0;
      rows_per_expert[HELPER_EXPERT] = hf * 256 + hnr + hnb;
      for (int i = 0; i < hf; ++i)
        tiles[nt_all++] = make_int4(HELPER_EXPERT, h0 + 256 * i, 256, 256);
      if (hnr) tiles[nt_all++] = make_int4(HELPER_EXPERT, h0 + 256 * hf, hnr, hnb ? hnr : hr);
      if (hnb) tiles[nt_all++] = make_int4(HELPER_EXPERT, h0 + 256 * hf + hnr, hnb, hr - hnr);
    }
    *ntiles = nt_all;
  }
  int cbase[8];
  {
    int acc = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      cbase[k] = (k == 6) ? 0 : acc;
      acc = (k == 5) ? 0 : acc + tot[1 + k];
    }
  }
  // 256..96-row tiles first, then the 64- and 32-row ones.
  const int B = tot[1] + tot[2] + tot[3] + tot[4] + tot[5] + tot[6];
  const int p256 = cbase[0] + incl[1] - cnt[1];
  for (int i = 0; i < full; ++i)
    tiles[p256 + i] = make_int4(e, r0 + 256 * i, 256, 256);
  if (nr == 256) tiles[p256 + full] = make_int4(e, r0 + 256 * full, 256, r);
#pragma unroll
  for (int k = 1; k < 6; ++k)
    if (nr == 256 - 32 * k) tiles[cbase[k] + incl[1 + k] - 1] = make_int4(e, r0 + 256 * full, nr, nb ? nr : r);
  if (nr == 64) tiles[B + cbase[6] + incl[7] - 1] = make_int4(e, r0 + 256 * full, 64, r);
  if (nr == 32) tiles[B + cbase[7] + incl[8] - 1] = make_int4(e, r0 + 256 * full, 32, r);
  if (nb == 64) tiles[B + cbase[6] + incl[7] - 1] = make_int4(e, r0 + 256 * full + nr, 64, r - nr);
  if (nb == 32) tiles[B + cbase[7] + incl[8] - 1] = make_int4(e, r0 + 256 * full + nr, 32, r - nr);
}

// One block per token: scatters its row into its local routes' tile rows (tile layout, 128B-swizzled); blocks past T
// zero the pad rows of each expert's last tiles. Every block scans the counts for offsets; block 0 writes the plan.
constexpr int PADFILL_PARTS = 8;
__global__ void __launch_bounds__(256, 1) moe_gather_kernel(
    const __nv_bfloat16* __restrict__ p,
    const int* __restrict__ lid,
    const int* __restrict__ pos,
    const int* __restrict__ counts,
    uint8_t* __restrict__ xt,
    int* __restrict__ rrow,
    int T,
    int* __restrict__ offsets_out,
    int4* __restrict__ tiles,
    int* __restrict__ ntiles,
    int* __restrict__ rows_out,
    int fine,
    int helper) {
  pdl_enter();
  const int tok = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ int off_s[HELPER_EXPERT + 1];
  if (tid < 32) {
    const int c = counts[tid];
    const int full = c >> 8, r = c & 255;
    int nr, nb;
    rem_tiles(r, fine, nr, nb);
    const int rows = full * 256 + nr + nb;
    int v = rows;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int a2 = __shfl_up_sync(0xffffffffu, v, o);
      if (tid >= o) v += a2;
    }
    off_s[tid] = v - rows;
    if (helper && tid == 31) off_s[HELPER_EXPERT] = v;
    if (blockIdx.x == 0) plan_warp(counts, offsets_out, tiles, ntiles, rows_out, fine, tid, helper);
  }
  const int* offsets = off_s;
  if (tok >= T) {
    __syncthreads();
    const int idx = tok - T, e = idx / PADFILL_PARTS, part = idx % PADFILL_PARTS;
    const int c = counts[e];
    const int full = c >> 8, r = c & 255;
    int nr, nb;
    rem_tiles(r, fine, nr, nb);
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int n = q ? nb : nr;
      if (n == 0) continue;
      const int r0 = offsets[e] + 256 * full + (q ? nr : 0);
      const int used = q ? r - nr : (r < nr ? r : nr);
      for (int lr = used + part; lr < n; lr += PADFILL_PARTS) {
        for (int i = tid; i < 64 * 8; i += 256) {
          const int stg = i >> 3, ch = i & 7;
          *reinterpret_cast<uint4*>(xt + (size_t)r0 * 8192 + (size_t)stg * n * 128 + lr * 128 + ch * 16) =
              make_uint4(0, 0, 0, 0);
        }
      }
    }
    return;
  }
  // Thread tid owns the 16 values of k16 step (tid & 15) of 256-column stage (tid >> 4), in the bank's stage column
  // order (_stage_column_order in sm90_nvfp4_moe.py): position c of the step is column 16 * (4 * t + j) + 4 * lg + i
  // with t = (c >> 1) & 3, i = (c & 1) | ((c >> 3) << 1), lg = step >> 2, j = step & 3: four 4-value runs, 64 apart.
  const int step = tid & 15;
  const uint2* src =
      reinterpret_cast<const uint2*>(p + (size_t)tok * 4096 + (tid >> 4) * 256 + 16 * (step & 3) + 4 * (step >> 2));
  const uint2 e0 = src[0], e1 = src[16], e2 = src[32], e3 = src[48];
  __shared__ long long mrow[8];
  __shared__ int mn[8], mlr[8];
  __syncwarp();
  if (tid < 8) {
    const int k = tid;
    const int l = lid[tok * 8 + k];
    if (l < 0) {
      rrow[tok * 8 + k] = -1;
      mn[k] = 0;
    } else {
      const int ps = pos[tok * 8 + k];
      const int c = counts[l];
      const int full = c >> 8, r = c & 255;
      int nr, nb;
      rem_tiles(r, fine, nr, nb);
      const int tl = ps >> 8;
      int row0 = offsets[l] + 256 * tl, lr = ps & 255, n = tl < full ? 256 : nr;
      if (tl >= full && nb && lr >= nr) {
        row0 += nr;
        lr -= nr;
        n = nb;
      }
      rrow[tok * 8 + k] = row0 + lr;
      mrow[k] = (long long)row0 * 8192 + lr * 128;
      mn[k] = n;
      mlr[k] = lr;
    }
  }
  __syncthreads();
  const uint32_t outw[8] = {e0.x, e1.x, e2.x, e3.x, e0.y, e1.y, e2.y, e3.y};
  const int stg = tid >> 2, ch0 = 2 * (tid & 3);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int n = mn[k];
    if (n == 0) continue;
    const int lr = mlr[k];
    uint8_t* rowp = xt + mrow[k] + (size_t)stg * n * 128;
    const int x = lr & 7;
    *reinterpret_cast<uint4*>(rowp + ((ch0 ^ x) << 4)) = make_uint4(outw[0], outw[1], outw[2], outw[3]);
    *reinterpret_cast<uint4*>(rowp + (((ch0 + 1) ^ x) << 4)) = make_uint4(outw[4], outw[5], outw[6], outw[7]);
  }
}

}  // namespace sm90_nvfp4_moe_grouped

struct Sm90Nvfp4MoeGrouped {
  // x: [T, 4096]; local_ids / positions: [T, 8] (-1 if not local); writes route rows into `rows` (per expert,
  // padded to token tiles) and each slot's row index into slot_rows (-1 if not local).
  static void
  run(tvm::ffi::TensorView x,
      tvm::ffi::TensorView local_ids,
      tvm::ffi::TensorView positions,
      tvm::ffi::TensorView counts,
      tvm::ffi::TensorView gate_up,
      tvm::ffi::TensorView down,
      tvm::ffi::TensorView gate_up_scale,
      tvm::ffi::TensorView down_scale,
      tvm::ffi::TensorView helper_gate_up,  // one-expert bank for local id 32 (counts of 33), else any bank
      tvm::ffi::TensorView helper_down,
      tvm::ffi::TensorView helper_gate_up_scale,
      tvm::ffi::TensorView helper_down_scale,
      tvm::ffi::TensorView rows,          // [R, 4096] bf16: gathered inputs, then the outputs
      tvm::ffi::TensorView intermediate,  // [R, 4096] bf16
      tvm::ffi::TensorView slot_rows,
      tvm::ffi::TensorView plan,
      tvm::ffi::TensorView progress,
      int64_t fine_tiles) {
    using namespace host;
    using namespace sm90_nvfp4_moe_grouped;
    SymbolicSize T{"tokens"}, H{"hidden"}, K{"topk"}, C{"count_slots"}, E{"experts"}, R{"rows"},
        GateUp{"gate_up_bytes"}, Down{"down_bytes"};
    SymbolicSize P{"plan"}, Z{"progress"}, HG{"helper_gate_up_bytes"}, HD{"helper_down_bytes"}, HS{"helper_experts"},
        HS2{"helper_down_experts"};
    SymbolicDevice device_;
    device_.set_options<kDLCUDA>();
    TensorMatcher({T, H}).with_dtype<bf16_t>().with_device(device_).verify(x);
    TensorMatcher({T, K}).with_dtype<int32_t>().with_device(device_).verify(local_ids);
    TensorMatcher({T, K}).with_dtype<int32_t>().with_device(device_).verify(positions);
    TensorMatcher({C}).with_dtype<int32_t>().with_device(device_).verify(counts);
    TensorMatcher({GateUp}).with_dtype<uint8_t>().with_device(device_).verify(gate_up);
    TensorMatcher({Down}).with_dtype<uint8_t>().with_device(device_).verify(down);
    TensorMatcher({E}).with_dtype<fp32_t>().with_device(device_).verify(gate_up_scale);
    TensorMatcher({E}).with_dtype<fp32_t>().with_device(device_).verify(down_scale);
    TensorMatcher({HG}).with_dtype<uint8_t>().with_device(device_).verify(helper_gate_up);
    TensorMatcher({HD}).with_dtype<uint8_t>().with_device(device_).verify(helper_down);
    TensorMatcher({HS}).with_dtype<fp32_t>().with_device(device_).verify(helper_gate_up_scale);
    TensorMatcher({HS2}).with_dtype<fp32_t>().with_device(device_).verify(helper_down_scale);
    TensorMatcher({R, H}).with_dtype<bf16_t>().with_device(device_).verify(rows);
    TensorMatcher({R, H}).with_dtype<bf16_t>().with_device(device_).verify(intermediate);
    TensorMatcher({T, K}).with_dtype<int32_t>().with_device(device_).verify(slot_rows);
    TensorMatcher({P}).with_dtype<int32_t>().with_device(device_).verify(plan);
    TensorMatcher({Z}).with_dtype<int32_t>().with_device(device_).verify(progress);
    const int tokens = static_cast<int>(T.unwrap());
    const int64_t max_tiles = Z.unwrap() - 1;
    // counts has 32 entries, or 33 when local id 32 is the helper expert in the one-expert helper bank. The bank
    // holds experts [0, E): every other local id and nonzero count must fall below E.
    const int64_t experts = E.unwrap();
    const int helper = C.unwrap() == HELPER_EXPERT + 1 ? 1 : 0;
    RuntimeCheck(
        H.unwrap() == 4096 && K.unwrap() == 8 && (C.unwrap() == 32 || helper) && experts >= 1 && experts <= 32,
        "unsupported expert shape");
    RuntimeCheck(
        !helper || (HG.unwrap() == GATE_UP_EXPERT_BYTES && HD.unwrap() == DOWN_EXPERT_BYTES && HS.unwrap() == 1 &&
                    HS2.unwrap() == 1),
        "the helper bank must hold exactly one expert");
    RuntimeCheck(
        GateUp.unwrap() == experts * GATE_UP_EXPERT_BYTES && Down.unwrap() == experts * DOWN_EXPERT_BYTES,
        "unexpected packed bank size");
    RuntimeCheck(R.unwrap() >= int64_t(tokens) * 8 + (32 + helper) * 256, "row buffers are too small");
    RuntimeCheck(
        max_tiles >= int64_t(tokens) * 8 / 32 + 64 + 2 * helper && P.unwrap() >= 132 + 4 * max_tiles,
        "plan buffers are too small");

    // plan: offsets[64] | rows[64] | ntiles[1] | pad[3] | tiles[4 * max_tiles]; progress: counter[1] | done[max_tiles]
    int* plan_ptr = static_cast<int*>(plan.data_ptr());
    int* offsets = plan_ptr;
    int* rows_per_expert = plan_ptr + 64;
    int* ntiles = plan_ptr + 128;
    int4* tiles = reinterpret_cast<int4*>(plan_ptr + 132);
    int* work = static_cast<int*>(progress.data_ptr());

    const DLDevice device = device_.unwrap();
    constexpr size_t smem = 227 * 1024;
    static const bool configured = [] {
      RuntimeDeviceCheck(
          cudaFuncSetAttribute(moe_fused_persistent<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem)));
      RuntimeDeviceCheck(
          cudaFuncSetAttribute(moe_fused_persistent<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem)));
      return true;
    }();
    (void)configured;
    int sm_count = 0;
    RuntimeDeviceCheck(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device.device_id));

    LaunchKernel(dim3(tokens + (32 + helper) * PADFILL_PARTS), dim3(256), device, 0)
        .enable_pdl(true)(
            moe_gather_kernel,
            static_cast<const __nv_bfloat16*>(x.data_ptr()),
            static_cast<const int*>(local_ids.data_ptr()),
            static_cast<const int*>(positions.data_ptr()),
            static_cast<const int*>(counts.data_ptr()),
            static_cast<uint8_t*>(rows.data_ptr()),
            static_cast<int*>(slot_rows.data_ptr()),
            tokens,
            offsets,
            tiles,
            ntiles,
            rows_per_expert,
            int(fine_tiles != 0),  // 160 / 192-row tiles: needs moe_fused_persistent<1>
            helper);

    FusedArgs fa{};
    auto side = [&](const tvm::ffi::TensorView& bank,
                    const tvm::ffi::TensorView& hbank,
                    const void* in,
                    const tvm::ffi::TensorView& scale,
                    const tvm::ffi::TensorView& hscale,
                    void* out,
                    int nt) {
      Args a{};
      a.wrep = static_cast<const uint8_t*>(bank.data_ptr());
      a.wrep_h = static_cast<const uint8_t*>(hbank.data_ptr());
      a.gscale_h = static_cast<const float*>(hscale.data_ptr());
      a.xt = static_cast<const uint8_t*>(in);
      a.tiles = tiles;
      a.ntiles = ntiles;
      a.gscale = static_cast<const float*>(scale.data_ptr());
      a.out = static_cast<uint8_t*>(out);
      a.NT = nt;
      a.counter = work;
      a.mul16 = 16u;
      return a;
    };
    // The outputs reuse the gathered rows: a tile's down projection starts only after all of its gate/up n-tiles
    // are done (FusedArgs::done).
    fa.g1 = side(
        gate_up, helper_gate_up, rows.data_ptr(), gate_up_scale, helper_gate_up_scale, intermediate.data_ptr(), 64);
    fa.g2 = side(down, helper_down, intermediate.data_ptr(), down_scale, helper_down_scale, rows.data_ptr(), 32);
    fa.done = work + 1;
    if (fine_tiles) {
      LaunchKernel(dim3(sm_count), dim3(FUSED_THREADS), device, smem).enable_pdl(true)(moe_fused_persistent<1>, fa);
    } else {
      LaunchKernel(dim3(sm_count), dim3(FUSED_THREADS), device, smem).enable_pdl(true)(moe_fused_persistent<0>, fa);
    }
  }
};

}  // namespace sglang
