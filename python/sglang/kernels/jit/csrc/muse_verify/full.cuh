// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 SGLang Team. All Rights Reserved.
// Credits and sources: see the notes in muse_verify/common.cuh.
// Full-attention layers: one grid over all requests' keys, split evenly.
// Rows are merged with FP32 atomics into a self-zeroing workspace; the grid then waits for all CTAs,
// so it must be fully resident, which the launcher checks.

#pragma once

#include "common.cuh"

#include <type_traits>

namespace sglang {
namespace muse_verify {

constexpr int kConsumers = 256;
constexpr int kProducers = 128;
constexpr int kThreads = kConsumers + kProducers;
constexpr int kProducerRegs = 32, kConsumerRegs = 104;
constexpr int kStages = 4;
constexpr int kTileKeys = 64;
constexpr int kStageBytes = kTileKeys * kKvRowBytes;
constexpr int kVtBytes = 4608;
constexpr int kSegmentGap = 600;
constexpr int kMaxFullBatch = 32;
constexpr int kMinKeysPerCta = 250;
constexpr int kArriveCounter = 0, kEpochCounter = 2;

struct FullSmem {
  uint8_t k[kStages * kStageBytes];
  uint8_t v[kStages * kStageBytes];
  uint64_t full[kStages];   // stage landed
  uint64_t empty[kStages];  // stage consumed
  alignas(1024) uint8_t kvq[4 * kVtBytes];
  alignas(1024) uint8_t q8s[8192];
  __nv_bfloat16 kvst[kBlockLen * 4 * kHeadDim];  // raw k and v rows of the block
  uint8_t kn[kBlockLen * kKvRowBytes];           // the block's keys, e4m3
  uint8_t vn[kBlockLen * kKvRowBytes];
  long long cloc[kBlockLen];
  int sense;  // this launch's epoch
  int seg[kMaxFullBatch][3];  // request, first key, end key
  int nseg;
  int fcs, fce;  // this CTA's range of all keys
};

__device__ __forceinline__ void consumers_sync() { asm volatile("bar.sync 1, %0;\n" ::"n"(kConsumers) : "memory"); }
__device__ __forceinline__ void red_f32(float* a, float x) {
  asm volatile("red.global.add.f32 [%0], %1;" ::"l"(a), "f"(x) : "memory");
}
__device__ __forceinline__ void red_f32x4(float* a, float x, float y, float z, float w) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}
__device__ __forceinline__ const uint8_t* swizzled(const uint8_t* base, int stage, int row, int chunk) {
  return base + stage * kStageBytes + row * kKvRowBytes + ((chunk ^ (row & 7)) << 4);
}

// Producer: 16-byte chunk (q & 7) of rows (q >> 3) + 16 k of every tile, zeros past the range. The
__device__ __forceinline__ void produce_segment(const Params& p, FullSmem& S, int b, int start, int end, int seq,
                                                int tiles_done) {
  constexpr int kRowsPerPass = kProducers / 8, kPasses = kTileKeys / kRowsPerPass;
  __syncthreads();
  const int q = threadIdx.x - kConsumers, ch = q & 7, r0 = q >> 3;
  const int* ptr = p.page_table + (long long)b * p.page_stride;
  const int cache_end = min(end, seq), ntiles = (end - start + kTileKeys - 1) / kTileKeys;
  const uint32_t col = (uint32_t)(ch * 16), row_ofs = r0 * kKvRowBytes + ((ch ^ (r0 & 7)) << 4);
  auto load_pages = [&](int x, int* dst) {
#pragma unroll
    for (int k = 0; k < kPasses; ++k) {
      const int pos = start + x * kTileKeys + r0 + kRowsPerPass * k;
      dst[k] = (x < ntiles && pos < cache_end) ? __ldg(ptr + pos) : 0;
    }
  };
  int pg[kPasses], pg_next[kPasses];
  load_pages(0, pg);
  for (int x = 0; x < ntiles; ++x) {
    const int st = (tiles_done + x) % kStages;
    load_pages(x + 1, pg_next);
    if (tiles_done + x >= kStages) mbar_wait(&S.empty[st], (((tiles_done + x) / kStages) - 1) & 1);
    const uint32_t kb = smem_u32(S.k + st * kStageBytes), vb = smem_u32(S.v + st * kStageBytes);
    if (start + x * kTileKeys + kTileKeys <= cache_end) {  // every row cached: no per-row branches
#pragma unroll
      for (int k = 0; k < kPasses; ++k) {
        const uint32_t off = ((uint32_t)pg[k] * kKvRowBytes) + col;
        cp_async16(kb + row_ofs + k * (kRowsPerPass * kKvRowBytes), p.k_cache + off);
        cp_async16(vb + row_ofs + k * (kRowsPerPass * kKvRowBytes), p.v_cache + off);
      }
    } else {
#pragma unroll
      for (int k = 0; k < kPasses; ++k) {
        const int r = r0 + kRowsPerPass * k, pos = start + x * kTileKeys + r;
        const uint32_t so = r * kKvRowBytes + ((ch ^ (r & 7)) << 4);
        if (pos < cache_end) {
          const uint32_t off = ((uint32_t)pg[k] * kKvRowBytes) + col;
          cp_async16(kb + so, p.k_cache + off);
          cp_async16(vb + so, p.v_cache + off);
        } else if (pos >= end) {
          cp_async16_zero(kb + so, p.k_cache);
          cp_async16_zero(vb + so, p.v_cache);
        }
      }
    }
    cp_async_mbar_arrive(&S.full[st]);
#pragma unroll
    for (int k = 0; k < kPasses; ++k) pg[k] = pg_next[k];
  }
  cp_wait<0>();
  __syncthreads();
}

// The rare new-row patch as a call, so ptxas cannot hoist its bounds math into every tile.
__device__ __noinline__ bool patch_block_rows(FullSmem* Sp, int i, int st, int start, int seq, int end, int tid) {
  FullSmem& S = *Sp;
  const int t0 = start + i * kTileKeys;
  const int lo = max(t0, seq), hi = min(t0 + kTileKeys, end);
  if (lo >= hi) return false;
  for (int e = tid; e < (hi - lo) * 8; e += kConsumers) {
    const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
    const uint4* kn = reinterpret_cast<const uint4*>(S.kn + (pos - seq) * kKvRowBytes + c * 16);
    const uint4* vn = reinterpret_cast<const uint4*>(S.vn + (pos - seq) * kKvRowBytes + c * 16);
    *reinterpret_cast<uint4*>(const_cast<uint8_t*>(swizzled(S.k, st, r, c))) = *kn;
    *reinterpret_cast<uint4*>(const_cast<uint8_t*>(swizzled(S.v, st, r, c))) = *vn;
  }
  fence_proxy_async();
  return true;
}

// Stage the block: q to unit RMS (f16, in place), new K / V normalized, FP8, into the cache.
__device__ __forceinline__ void consume_prologue(const Params& p, FullSmem& S, int b, int start, int end, int seq,
                                                 bool first_segment) {
  const int tid = threadIdx.x, part = tid & 7;
  constexpr int kRowsPerPass = kConsumers / 8;
  const bool has_new = end > seq;
  __nv_bfloat16* qst = reinterpret_cast<__nv_bfloat16*>(S.kvq);
  for (int e = tid; e < kOutRows * 8; e += kConsumers) {
    const int rr = e >> 3, ch = e & 7;
    cp_async16(smem_u32(&qst[rr * 64 + ch * 8]), p.qkv + (long long)(b * kBlockLen + (rr >> 4)) * kQkvWidth + (rr & 15) * 64 + ch * 8);
  }
  if (has_new) {
    for (int e = tid; e < kBlockLen * 4 * 8; e += kConsumers) {
      const int rr = e >> 3, ch = e & 7, kind = rr / (2 * kBlockLen), jj = (rr % (2 * kBlockLen)) >> 1, hh = rr & 1;
      const int col = (kind == 0 ? kKOffset : kVOffset) + hh * 64 + ch * 8;
      cp_async16(smem_u32(&S.kvst[rr * 64 + ch * 8]), p.qkv + (long long)(b * kBlockLen + jj) * kQkvWidth + col);
    }
  }
  if (tid >= 16 && tid < 16 + kBlockLen) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_u32(&S.cloc[tid - 16])), "l"(p.cache_loc + b * kBlockLen + tid - 16));
  }
  cp_commit();
  if (first_segment) {
    for (int e = tid; e < kOutRows; e += kConsumers)
      asm volatile("prefetch.global.L2 [%0];" ::"l"(p.qkv + (long long)(b * kBlockLen + (e >> 4)) * kQkvWidth + kGateOffset + (e & 15) * 64));
  }
  cp_wait<0>();
  consumers_sync();
#pragma unroll
  for (int ps = 0; ps < kOutRows / kRowsPerPass; ++ps) {
    const int rr = ps * kRowsPerPass + (tid >> 3);
    const uint4 qv = *reinterpret_cast<const uint4*>(&qst[rr * 64 + part * 8]);
    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
    float x[8];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 f = __bfloat1622float2(h2[e]);
      x[2 * e] = f.x;
      x[2 * e + 1] = f.y;
    }
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
    ss = oct_sum(ss);
    const float r = rsqrtf(ss * (1.f / 64.f) + kNormEps);
    uint4 qw;
    uint32_t* qwp = reinterpret_cast<uint32_t*>(&qw);
#pragma unroll
    for (int e = 0; e < 4; ++e) qwp[e] = pack_h2(bf16r(x[2 * e] * r), bf16r(x[2 * e + 1] * r));  // exact in f16
    *reinterpret_cast<uint4*>(S.kvq + rr * 128 + part * 16) = qw;
  }
  if (has_new) {
#pragma unroll
    for (int ps = 0; ps < (kBlockLen * 4 + kRowsPerPass - 1) / kRowsPerPass; ++ps) {
      const int rr = ps * kRowsPerPass + (tid >> 3);
      const bool live = rr < kBlockLen * 4;
      const int kind = rr / (2 * kBlockLen), jj = (rr % (2 * kBlockLen)) >> 1, hh = rr & 1;
      const uint4 kvv = live ? *reinterpret_cast<const uint4*>(&S.kvst[rr * 64 + part * 8]) : make_uint4(0, 0, 0, 0);
      const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&kvv);
      float x[8];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 f = __bfloat1622float2(h2[e]);
        x[2 * e] = f.x;
        x[2 * e + 1] = f.y;
      }
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
      ss = oct_sum(ss);
      if (kind == 0) {
        const float r = rsqrtf(ss * (1.f / 64.f) + kNormEps);
#pragma unroll
        for (int e = 0; e < 8; ++e) x[e] = bf16r(x[e] * r);
      }
      if (live) {
        uint32_t w0 = 0, w1 = 0;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          w0 |= (uint32_t)to_e4m3(x[e]) << (8 * e);
          w1 |= (uint32_t)to_e4m3(x[4 + e]) << (8 * e);
        }
        uint8_t* dst = (kind == 0 ? S.kn : S.vn) + jj * kKvRowBytes + hh * 64 + part * 8;
        *reinterpret_cast<uint2*>(dst) = make_uint2(w0, w1);
        const int pos = seq + jj;
        if (pos >= start && pos < end) {
          uint8_t* cache = kind == 0 ? p.k_cache : p.v_cache;
          *reinterpret_cast<uint2*>(cache + S.cloc[jj] * kKvRowBytes + hh * 64 + part * 8) = make_uint2(w0, w1);
        }
      }
    }
  }
  consumers_sync();
}

__device__ __forceinline__ void consume_segment(const Params& p, FullSmem& S, int b_, int start_, int end_, int seq_,
                                                int tiles_done_, bool first_segment) {
  // Lane-0 broadcasts: provably warp-uniform, so ptxas keeps the addresses derived from them in
  // uniform registers.
#define UNI(x) __shfl_sync(0xffffffffu, (x), 0)
  const int b = UNI(b_), start = UNI(start_), end = UNI(end_), seq = UNI(seq_), tb = UNI(tiles_done_);
  const int tid = threadIdx.x, lane = tid & 31, warp = UNI(tid >> 5);
  const int g = lane >> 2, tig = lane & 3;
  const int ntiles = (end - start + kTileKeys - 1) / kTileKeys;
  if (tid == 0) {
#pragma unroll
    for (int st = 0; st < kStages; ++st) {
      mbar_init(&S.full[st], kProducers);
      mbar_init(&S.empty[st], kConsumers);
    }
    mbar_fence_init();
  }
  __syncthreads();
  consume_prologue(p, S, b, start, end, seq, first_segment);

  const int hk = UNI((warp & 7) >> 2);  // warpgroup = KV head
  const int wsub = UNI(warp & 3);
  float o[32];
#pragma unroll
  for (int e = 0; e < 32; ++e) o[e] = 0.f;
  const int hi_all = UNI(min(end - 1, seq));

  // e4m3 queries of this warp's two rows, into the A tile of the QK wgmma.
  const int r0 = 16 * wsub + g, r1 = r0 + 8;
  const uint8_t* q0 = S.kvq + ((r0 >> 3) * 16 + hk * 8 + (r0 & 7)) * 128;
  const uint8_t* q1 = S.kvq + ((r1 >> 3) * 16 + hk * 8 + (r1 & 7)) * 128;
#pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {  // dims 32 ks + 16 hf + 4 tig .. + 3
      const int kb = 32 * ks + 16 * hf + 4 * tig;
      const uint2 lo = *reinterpret_cast<const uint2*>(q0 + kb * 2);
      const uint2 hi = *reinterpret_cast<const uint2*>(q1 + kb * 2);
      *reinterpret_cast<uint32_t*>(S.q8s + hk * 4096 + r0 * 64 + (((kb >> 4) ^ ((r0 >> 1) & 3)) << 4) + (kb & 15)) = pack_e4m3x4(lo.x, lo.y);
      *reinterpret_cast<uint32_t*>(S.q8s + hk * 4096 + r1 * 64 + (((kb >> 4) ^ ((r1 >> 1) & 3)) << 4) + (kb & 15)) = pack_e4m3x4(hi.x, hi.y);
    }
  }
  fence_proxy_async();

  const float ssc = p.scale_log2;
  float cr[2] = {0.f, 0.f};
  float lrow[2] = {0.f, 0.f};
  bool first = true;
#pragma unroll
  for (int e = 0; e < 32; ++e) reg_fence(o[e]);

  // Hoisted V^T addressing: the 8 stores per tile are one per-thread base plus immediates.
  const int vwq = warp & 3, vq = lane & 3, vw = lane >> 2;
  uint32_t vsel0 = (vw >= 4) ? 0x7531u : 0x6420u, vsel1 = (vw >= 4) ? 0x6420u : 0x7531u;
  const int vr0 = (vw >= 4) ? 1 : 0;
  const uint32_t vt_off0 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * vr0;
  const uint32_t vt_off1 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * (1 - vr0);
  const int vkey = 16 * vwq + 8 * ((lane >> 3) & 1) + (lane & 7);
  const uint32_t vld_off = vkey * kKvRowBytes + (((4 * hk + 0 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
  uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};  // live until the next wgmma wait
  int st_c = tb % kStages;
  uint32_t ph_c = (uint32_t)(tb / kStages) & 1u;
  const uint32_t qlo = UNI((uint32_t)((smem_u32(S.q8s) + hk * 4096) >> 4) | 0x10000u);
  const uint32_t klo = UNI((uint32_t)((smem_u32(S.k) + hk * 64) >> 4) | 0x10000u);
  constexpr uint64_t kQHi = (uint64_t)((512 >> 4) | (2u << 30)) << 32, kKHi = (uint64_t)((1024 >> 4) | (1u << 30)) << 32;
  const uint32_t vsrc0 = smem_u32(S.v);
  uint8_t* vtb_c = S.kvq + hk * kVtBytes;
  const uintptr_t vtb_x = uintptr_t(S.kvq + hk * kVtBytes) ^ uintptr_t(S.kvq + (2 + hk) * kVtBytes);
  uint64_t vdesc_c = desc_sw64(smem_u32(S.kvq + hk * kVtBytes));
  const uint64_t vdesc_x = vdesc_c ^ desc_sw64(smem_u32(S.kvq + (2 + hk) * kVtBytes));
  const int i_new = seq > start ? (seq - start) / kTileKeys : 0;  // first tile that can hold block rows
  // Common tiles (no mask, no new rows) are i in [r_lo, r_lo + r_span], found once.
  const int bz_num = min(end - 1, seq - 1) - (kTileKeys - 1) - start;
  const int bz = bz_num >= 0 ? bz_num / kTileKeys : -1;
  const uint32_t r_lo = UNI(bz >= 1 ? 1u : 0x7fffffffu), r_span = UNI(bz >= 1 ? (uint32_t)(bz - 1) : 0u);
#undef UNI

#pragma unroll 2
  for (int i = 0; i < ntiles; ++i) {
    const bool rare = (uint32_t)i - r_lo > r_span;
    mbar_wait(&S.full[st_c], ph_c);
    if (rare) {
      const bool patched = i >= i_new && patch_block_rows(&S, i, st_c, start, seq, end, tid);
      if (patched || i == 0) consumers_sync();
    }
    const int st = st_c;
    float sf[32];
    wgmma_fence();
    const uint32_t kl = klo + (uint32_t)(st * (kStageBytes >> 4));
    wgmma_qk_f32(sf, kQHi | qlo, kKHi | kl, 0);
    wgmma_qk_f32(sf, kQHi | (qlo + 2u), kKHi | (kl + 2u), 1);
    wgmma_commit();
    // The previous tile's PV is done: its P registers are free for the transpose below.
    wgmma_wait<1>();
#pragma unroll
    for (int e = 0; e < 8; ++e) reg_fence(pa[e >> 2][e & 3]);
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(o[e]);

    uint8_t* vtb = vtb_c;
    // This head's V tile -> V^T (64 x 64, keys in P-register order, K-major).
    const uint32_t vsrc = vsrc0 + st * kStageBytes;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      uint32_t r[4];
      ldmatrix_x4_trans(vsrc + (u ? (vld_off ^ 32u) : vld_off), r[0], r[1], r[2], r[3]);
#pragma unroll
      for (int g2 = 0; g2 < 2; ++g2) {
        const uint32_t R0 = r[2 * g2], R1 = r[2 * g2 + 1];
        *reinterpret_cast<uint32_t*>(vtb + vt_off0 + 1024 * (2 * u + g2)) = prmt(R0, R1, vsel0);
        *reinterpret_cast<uint32_t*>(vtb + vt_off1 + 1024 * (2 * u + g2)) = prmt(R0, R1, vsel1);
      }
    }
    wgmma_wait<0>();
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(sf[e]);
#pragma unroll
    for (int e = 0; e < 8; ++e) reg_fence(pa[e >> 2][e & 3]);
    mbar_arrive(&S.empty[st]);

    const int t0 = start + i * kTileKeys;
    if (rare && !(t0 + kTileKeys - 1 <= hi_all)) {  // causal and range mask
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int vhi = min(end - 1, seq + 2 * wsub + hf);
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
          for (int e = 0; e < 2; ++e)
            if (t0 + 8 * nt + 2 * tig + e > vhi) sf[4 * nt + 2 * hf + e] = -INFINITY;
      }
    }
    // Row maxima of the tile (log2 units). The reference moves when a row would give P > 256, which
    float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) mx[hf] = fmaxf(mx[hf], fmaxf(sf[4 * nt + 2 * hf], sf[4 * nt + 2 * hf + 1]));
    mx[0] = quad_max(mx[0]) * ssc;
    mx[1] = quad_max(mx[1]) * ssc;
    if (__any_sync(0xffffffffu, first || mx[0] > cr[0] + 8.f || mx[1] > cr[1] + 8.f)) {
      if (first) {
        cr[0] = (mx[0] == -INFINITY) ? 0.f : mx[0];
        cr[1] = (mx[1] == -INFINITY) ? 0.f : mx[1];
        first = false;
      } else {
        const float nlo = fmaxf(mx[0], cr[0]), nhi = fmaxf(mx[1], cr[1]);
        const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
          o[4 * t] *= alo;
          o[4 * t + 1] *= alo;
          o[4 * t + 2] *= ahi;
          o[4 * t + 3] *= ahi;
        }
        lrow[0] *= alo;
        lrow[1] *= ahi;
        cr[0] = nlo;
        cr[1] = nhi;
      }
    }
    float pf[32];
#pragma unroll
    for (int e = 0; e < 32; ++e) {
      pf[e] = ex2(fmaf(sf[e], ssc, -cr[(e >> 1) & 1]));
      lrow[(e >> 1) & 1] += pf[e];
    }
    // A fragment of the PV wgmma: register 2 j + hf of k-step kk holds keys of n-tiles 4 kk + 2 j, + 1.
#pragma unroll
    for (int kk = 0; kk < 2; ++kk)
#pragma unroll
      for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int n0 = 4 * kk + 2 * j;
          pa[kk][2 * j + hf] = e4m3x4(pf[4 * n0 + 2 * hf], pf[4 * n0 + 2 * hf + 1], pf[4 * n0 + 4 + 2 * hf], pf[4 * n0 + 4 + 2 * hf + 1]);
        }
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(o[e]);
#pragma unroll
    for (int e = 0; e < 8; ++e) reg_fence(pa[e >> 2][e & 3]);
    fence_proxy_async();
    asm volatile("bar.sync %0, 128;\n" ::"r"(3 + hk) : "memory");
    wgmma_fence();
    wgmma_pv64(o, pa[0], vdesc_c);
    wgmma_pv64(o, pa[1], vdesc_c + 2);
    wgmma_commit();
    wgmma_wait<0>();
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(o[e]);
#pragma unroll
    for (int e = 0; e < 8; ++e) reg_fence(pa[e >> 2][e & 3]);
    if (++st_c == kStages) {
      st_c = 0;
      ph_c ^= 1u;
    }
    vtb_c = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(vtb_c) ^ vtb_x);
    vdesc_c ^= vdesc_x;
  }
  wgmma_wait<0>();
#pragma unroll
  for (int e = 0; e < 8; ++e) reg_fence(pa[e >> 2][e & 3]);
#pragma unroll
  for (int e = 0; e < 32; ++e) reg_fence(o[e]);

  // Rescale to the fixed reference 2^0 and merge in FP32: lanes tig, tig ^ 1 pair up so each owns
  const int hh = hk * 8 + g;
#pragma unroll
  for (int hf = 0; hf < 2; ++hf) {
    const int j = 2 * wsub + hf;
    const float lsum = quad_sum(lrow[hf]);
    const float f = first ? 0.f : ex2(fminf(cr[hf], 126.f));
    const long long row = (long long)((b * kBlockLen + j) * 16 + hh);
    float* acc = p.ws_acc + row * 64;
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      const float x0 = o[4 * t + 2 * hf] * f, x1 = o[4 * t + 2 * hf + 1] * f;
      const float y0 = __shfl_xor_sync(0xffffffffu, x0, 1), y1 = __shfl_xor_sync(0xffffffffu, x1, 1);
      if ((t & 1) == (tig & 1)) {
        const bool lo = (tig & 1) == 0;  // dims 8 t + 2 (tig & ~1) .. + 3
        red_f32x4(acc + 8 * t + 2 * (tig & ~1), lo ? x0 : y0, lo ? x1 : y1, lo ? y0 : x0, lo ? y1 : x1);
      }
    }
    if (tig == 0) red_f32(p.ws_l + row, lsum * f);
  }
  consumers_sync();
  __syncthreads();
}

// Sum of one row's 8-dim part from the merge workspace, which it zeroes.
__device__ __forceinline__ void take_row(const Params& p, int row, int part, float (&y)[8], float& lsum) {
  float* acc = p.ws_acc + (long long)row * 64 + part * 8;
  const float4 a = __ldcg(reinterpret_cast<const float4*>(acc)), c = __ldcg(reinterpret_cast<const float4*>(acc + 4));
  y[0] = a.x; y[1] = a.y; y[2] = a.z; y[3] = a.w;
  y[4] = c.x; y[5] = c.y; y[6] = c.z; y[7] = c.w;
  lsum = __ldcg(p.ws_l + row);
  *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
  *reinterpret_cast<float4*>(acc + 4) = make_float4(0.f, 0.f, 0.f, 0.f);
  if (part == 0) p.ws_l[row] = 0.f;
}

// Once every CTA has merged all its segments, each CTA finalizes a slice of all requests' rows.
__device__ __forceinline__ void full_finalize(const Params& p, const int* sense) {
  const int tid = threadIdx.x;
  const int cta_count = gridDim.x, cta = blockIdx.x;
  consumers_sync();
  if (tid == 0) {
    // Two grid counters alternate per launch: the last CTA resets the other one and bumps the epoch,
    cp_wait<0>();
    const int ep = *reinterpret_cast<const volatile int*>(sense);
    int* arrive = p.ws_cnt + kArriveCounter + (ep & 1);
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(arrive) : "memory");
    if (old + 1 == cta_count) {
      p.ws_cnt[kArriveCounter + ((ep & 1) ^ 1)] = 0;
      p.ws_cnt[kEpochCounter] = ep + 1;
    } else {
      int v;
      unsigned spins = 0;
      for (;;) {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(arrive) : "memory");
        if (v >= cta_count) break;
        if (++spins > (1u << 28)) spin_fail();
        __nanosleep(64);
      }
    }
  }
  consumers_sync();
  const int rows = p.batch * kOutRows;
  const int slice = (rows + cta_count - 1) / cta_count;
  const int r_lo = cta * slice, r_hi = min(rows, r_lo + slice);
  const int part = tid & 7;
  for (int rbase = r_lo; rbase < r_hi; rbase += kConsumers / 8) {  // warp-uniform trip count
    const int r = rbase + (tid >> 3);
    const bool act = r < r_hi;
    const uint4 graw = act ? *reinterpret_cast<const uint4*>(p.qkv + (long long)(r >> 4) * kQkvWidth + kGateOffset + (r & 15) * 64 + part * 8)
                           : make_uint4(0, 0, 0, 0);
    float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float lsum = 0.f;
    if (act) take_row(p, r, part, y, lsum);
    const float inv = lsum > 0.f ? 1.f / lsum : 0.f;
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      y[e] = bf16r(y[e] * inv);
      ss += y[e] * y[e];
    }
    ss = oct_sum(ss);
    const float rn = rsqrtf(ss * (1.f / 64.f) + kNormEps);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
    uint4 ov;
    uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 gt = __bfloat1622float2(g2[e]);
      const __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * sigmoid(gt.x), y[2 * e + 1] * rn * sigmoid(gt.y));
      ow[e] = *reinterpret_cast<const uint32_t*>(&r2);
    }
    if (act) *reinterpret_cast<uint4*>(p.out + (long long)r * kHeadDim + part * 8) = ov;
  }
}

// This CTA's segments: warp 0 cuts the keys in a virtual space with kSegmentGap keys before each
__device__ __forceinline__ void plan_segments(const Params& p, FullSmem& S) {
  constexpr unsigned kAll = 0xffffffffu;
  const int lane = threadIdx.x;
  int n = 0, seq = 0;
  if (lane < p.batch) {
    n = p.cache_seqlens[lane];
    seq = n - kBlockLen;
  }
  int incl = n;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int t = __shfl_up_sync(kAll, incl, o);
    if (lane >= o) incl += t;
  }
  const int excl = incl - n;
  const int64_t total = (int64_t)__shfl_sync(kAll, incl, 31) + (int64_t)(p.batch - 1) * kSegmentGap;
  // Short contexts use only total / kMinKeysPerCta CTAs (as FA3 sizes its splits by length); the others only join
  const int work = (int)max((int64_t)1, min((int64_t)gridDim.x, total / kMinKeysPerCta));
  const int wi = min((int)blockIdx.x, work);
  int cs = (int)((int64_t)wi * total / work), ce = (int)((int64_t)min(wi + 1, work) * total / work);
  if ((int)blockIdx.x >= work) cs = ce = (int)total;
  const int vstart = excl + lane * kSegmentGap;
  const unsigned ms = __ballot_sync(kAll, lane < p.batch && vstart <= cs);
  const unsigned me = __ballot_sync(kAll, lane < p.batch && vstart <= ce);
  const int bs = 31 - __clz(ms), be = 31 - __clz(me);
  cs = min(cs - bs * kSegmentGap, __shfl_sync(kAll, incl, bs));
  ce = min(ce - be * kSegmentGap, __shfl_sync(kAll, incl, be));
  const bool in = lane < p.batch && incl > cs && excl < ce;  // a contiguous run of lanes
  const unsigned mi = __ballot_sync(kAll, in);
  const int rank = __popc(mi & ((1u << lane) - 1u));
  if (in) {
    S.seg[rank][0] = lane;
    S.seg[rank][1] = max(cs, excl) - excl;
    S.seg[rank][2] = min(ce, incl) - excl;
  }
  if (lane == 0) {
    S.nseg = __popc(mi);
    S.fcs = cs;
    S.fce = ce;
  }
  if (mi != 0u && cs < ce) {
    const int b0 = __ffs(mi) - 1;
    const int seqb = __shfl_sync(kAll, seq, b0), exb = __shfl_sync(kAll, excl, b0), inb = __shfl_sync(kAll, incl, b0);
    const int s0 = max(cs, exb) - exb, s1 = min(ce, inb) - exb;
    const int cend = min(min(s1, seqb), s0 + kStages * kTileKeys);
    if (cend > s0) {
      const long long e0 = (long long)b0 * p.page_stride + s0, e1 = (long long)b0 * p.page_stride + cend - 1;
      const long long l0 = e0 >> 5, l1 = e1 >> 5;  // 128-byte lines of int32 page indices
      if (l0 + lane <= l1) asm volatile("prefetch.global.L2 [%0];" ::"l"(p.page_table + ((l0 + lane) << 5)));
    }
  }
}

__global__ void __launch_bounds__(kThreads, 2) full_kernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  FullSmem& S = *reinterpret_cast<FullSmem*>(smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u));
  const int tid = threadIdx.x;
  // The epoch, read from L2: the previous full launch wrote it, and L1 is not coherent.
  if (tid == 0) S.sense = __ldcg(p.ws_cnt + kEpochCounter);
  if (tid < 32) plan_segments(p, S);
  __syncthreads();
  pdl_wait_trig(p.early_trig);
  if (S.fcs >= S.fce) {
    if (tid < kConsumers) full_finalize(p, &S.sense);
    return;
  }
  const int nseg = S.nseg;
  auto run_segments = [&](auto role) {
    constexpr bool kProducer = decltype(role)::value;
#pragma unroll 1
    for (int k = 0; k < nseg; ++k) {
      const int b = S.seg[k][0], s0 = S.seg[k][1], s1 = S.seg[k][2];
      const int seq = __ldg(p.cache_seqlens + b) - kBlockLen;
      // Each segment re-inits the stage barriers (phase 0), so its stage count starts at 0 too: a
      if (s0 < s1) {
        if constexpr (kProducer) {
          produce_segment(p, S, b, s0, s1, seq, 0);
        } else {
          consume_segment(p, S, b, s0, s1, seq, 0, s0 == 0);
        }
      }
    }
  };
  if (tid >= kConsumers) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(kProducerRegs));
    run_segments(std::true_type());
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(kConsumerRegs));
    run_segments(std::false_type());
    full_finalize(p, &S.sense);
  }
}

}  // namespace muse_verify
}  // namespace sglang
