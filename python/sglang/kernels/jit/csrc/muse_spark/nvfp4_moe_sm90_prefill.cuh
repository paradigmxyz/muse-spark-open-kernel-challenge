#ifndef MOE_PREFILL_EPILOGUE_WARPS
#define MOE_PREFILL_EPILOGUE_WARPS 0
#endif
#ifndef MOE_PREFILL_BF16
#define MOE_PREFILL_BF16 0
#endif
#if MOE_PREFILL_BF16 && MOE_PREFILL_EPILOGUE_WARPS
#error "BF16 weights leave no shared memory for the epilogue handoff"
#endif
#define MOE_PREFILL_FIN_STAGES 4
#define MOE_PREFILL_PRODUCER_REGS 56
#define MOE_PREFILL_CONSUMER_REGS 224

#include "nvfp4_moe_sm90_common.cuh"

namespace sglang {
enum : int {
  kKDim = 4096,
  kKSteps = 64,
  kTileN = 256,
  kTileM = 128,
  kCluster = 2,
  kGemm = MOE_PREFILL_GEMM,
  kEpilogueWarps = MOE_PREFILL_EPILOGUE_WARPS,
#if MOE_PREFILL_BF16
  kStages = 4,
#else
  kStages = kEpilogueWarps ? 4 : 5,
#endif
  kMaxExperts = 32,
  kFinStages = MOE_PREFILL_FIN_STAGES,
  kFinTok = 4,
  kXBytes = kTileN * 128,
  kWBytes = kTileM * (MOE_PREFILL_BF16 ? 128 : 32),
  kSBytes = MOE_PREFILL_BF16 ? 0 : kTileM * 4,
  kSlotBytes = (kXBytes + kWBytes + kSBytes + 1023) / 1024 * 1024
};

// clang-format off
SGL_DEVICE u32 cvt_bf16x2(float lo, float hi) { u32 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
SGL_DEVICE uint2 lds_v2(u32 a) { uint2 r; asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "r"(a)); return r; }
SGL_DEVICE void sts_u32(u32 a, u32 v) { asm volatile("st.shared.u32 [%0], %1;" ::"r"(a), "r"(v) : "memory"); }
SGL_DEVICE void named_barrier(int id, int th) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(th) : "memory"); }
SGL_DEVICE void mbar_arrive_cluster(u32 b) { asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" ::"r"(b) : "memory"); }
SGL_DEVICE u32 cl_rank() { u32 r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
SGL_DEVICE void cluster_sync() { asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory"); }
SGL_DEVICE u32 map_rk(u32 a, u32 rk) { u32 r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rk)); return r; }
struct __align__(64) TMap { u64 opaque[16]; };
SGL_DEVICE void tma_mc(u32 dst, const TMap* m, int k, int row, u32 bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;"
               ::"r"(dst), "l"((u64)m), "r"(k), "r"(row), "r"(bar), "h"((u16)((1 << kCluster) - 1)) : "memory");
}
SGL_DEVICE void tma_5d(u32 dst, const TMap* m, int c0, int c3, int c4, u32 bar) {
  asm volatile("cp.async.bulk.tensor.5d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, 0, 0, %3, %4}], [%5];"
               ::"r"(dst), "l"((u64)m), "r"(c0), "r"(c3), "r"(c4), "r"(bar) : "memory");
}
SGL_DEVICE void ldm_x4(u32 (&r)[4], u32 a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
SGL_DEVICE void stm_x4(u32 a, const u32 (&r)[4]) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(a), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
}
SGL_DEVICE void stm_x4_tr(u32 a, const u32 (&r)[4]) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(a), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
}
SGL_DEVICE void bulk_load(u32 dst, const void* src, u32 n, u32 bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst), "l"(src), "r"(n), "r"(bar) : "memory");
}
SGL_DEVICE void tma_store(const TMap* m, int col, int row, u32 src) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\ncp.async.bulk.commit_group;"
               ::"l"((u64)m), "r"(col), "r"(row), "r"(src) : "memory");
}
// clang-format on

SGL_DEVICE int tile_i(int n) {
  return (n > 16) + (n > 32) + (n > 64) + (n > 128) + (n > 192);
}
constexpr int kWidths[6] = {16, 32, 64, 128, 192, 256};
SGL_DEVICE u32 ho_off(int row, int tok) {
  return (u32)(row * 512 + ((((tok >> 3) ^ row) & 7) | (tok >> 3 & ~7)) * 16 + (tok & 7) * 2);
}
SGL_DEVICE float handoff_load(u32 tile, int row, int tok) {
  return __uint_as_float(lds_u16(tile + ho_off(row, tok)) << 16);
}
SGL_DEVICE void handoff_epilogue(u32 tile, int start, int group, float gscale, u16* dst) {
#pragma unroll 1
  for (int tok = (int)threadIdx.x - 32; tok < kTileN; tok += 96) {
    uint4* out = (uint4*)(dst + (size_t)(start + tok) * kKDim);
    alignas(16) u32 r[4];
    if (kGemm == 0) {
#pragma unroll
      for (int b = 0; b < 8; b++) {
        for (int e = 0; e < 8; e += 2) {
          float v[2];
          for (int h = 0; h < 2; h++) {
            const int f = 8 * e + 4 * (b >> 1) + 2 * (b & 1) + h, row = 64 * (f >> 5) + 16 * ((f >> 3) & 3) + (f & 7);
            v[h] = swiglu(handoff_load(tile, row, tok), handoff_load(tile, row + 8, tok), gscale);
          }
          r[e >> 1] = pack_bf16x2(v[0], v[1]);
        }
        out[8 * group + b] = *(const uint4*)r;
      }
    } else {
#pragma unroll 1
      for (int b = 0; b < 16; b++) {
        for (int e = 0; e < 8; e += 2)
          r[e >> 1] =
              pack_bf16x2(handoff_load(tile, 8 * b + e, tok) * gscale, handoff_load(tile, 8 * b + e + 1, tok) * gscale);
        out[16 * group + b] = *(const uint4*)r;
      }
    }
  }
}

extern "C" __global__ void __launch_bounds__(1024)
    nvfp4_moe_sm90_prefill_count(cip ids, int np, int per, int ls, int lc, ip bcnt) {
  __shared__ int cts[kMaxExperts];
  const int tid = threadIdx.x, ln = tid & 31, i0 = blockIdx.x * per, i1 = min(i0 + per, np);
  if (tid < kMaxExperts) cts[tid] = 0;
  __syncthreads();
  for (int i = i0 + tid; i < i0 + per; i += 1024) {
    const int e = i < i1 ? ids[i] - ls : -1;
    const bool on = (unsigned)e < (unsigned)lc;
    const unsigned pr = __match_any_sync(kAll, on ? e : -1);
    if (on && (__ffs(pr) - 1) == ln) atomicAdd(&cts[e], __popc(pr));
  }
  __syncthreads();
  if (tid < kMaxExperts) bcnt[blockIdx.x * kMaxExperts + tid] = cts[tid];
}

extern "C" __global__ void __launch_bounds__(1024)
    nvfp4_moe_sm90_prefill_table(int nb, int lc, cip bcnt, ip boff, i4p chunks, ip nchunks, ip expert_hits) {
  __shared__ int tot[kMaxExperts], eoff[kMaxExperts];
  const int tid = threadIdx.x, ln = tid & 31, e = tid >> 5;
  int run = 0;
  for (int b = ln; b < ((nb + 31) & ~31); b += 32) {
    const int v = (b < nb && e < lc) ? bcnt[b * kMaxExperts + e] : 0, inc = warp_scan(v, ln);
    if (b < nb) boff[b * kMaxExperts + e] = run + inc - v;
    run += __shfl_sync(kAll, inc, 31);
  }
  if (ln == 0) tot[e] = run;
  __syncthreads();
  if (tid < 32) {
    const int c = tid < lc ? tot[tid] : 0, nf = c / kTileN, rem = c - nf * kTileN;
    const int inc = warp_scan(c, ln), finc = warp_scan(nf, ln), off = inc - c, tf = __shfl_sync(kAll, finc, 31);
    if (tid < lc) {
      eoff[tid] = off;
      if (expert_hits) {
        expert_hits[2 * tid] += c > 0;
        expert_hits[2 * tid + 1] += c;
      }
    }
    for (int s = 0; s < nf; s++)
      chunks[finc - nf + s] = make_int4(tid, off + s * kTileN, kTileN, 0);
    int rk = 0;
    for (int y = 0, ry; y < 32; y++)
      rk += (ry = __shfl_sync(kAll, rem, y)) > 0 && (ry > rem || (ry == rem && y < tid));
    if (rem > 0) chunks[tf + rk] = make_int4(tid, off + nf * kTileN, rem, 0);
    const int nrem = __popc(__ballot_sync(kAll, rem > 0));
    if (!tid) nchunks[0] = tf + nrem;
    if (tid == 31) nchunks[1] = inc;
  }
  __syncthreads();
  if (e < lc)
    for (int b = ln; b < nb; b += 32)
      boff[b * kMaxExperts + e] += eoff[e];
}

extern "C" __global__ void __launch_bounds__(1024)
    nvfp4_moe_sm90_prefill_scatter(cip ids, int np, int per, int ls, int lc, cip boff, ip inv) {
  __shared__ int wcnt[32][kMaxExperts + 1], cur[kMaxExperts];
  const int tid = threadIdx.x, ln = tid & 31, wp = tid >> 5, i0 = blockIdx.x * per;
  if (tid < kMaxExperts) cur[tid] = boff[blockIdx.x * kMaxExperts + tid];
  for (int base = i0; base < i0 + per; base += 1024) {
    const int i = base + tid, e = i < min(i0 + per, np) ? ids[i] - ls : -1;
    const bool on = (unsigned)e < (unsigned)lc;
    const unsigned pr = __match_any_sync(kAll, on ? e : -1), rk = __popc(pr & ((1u << ln) - 1u));
    wcnt[wp][ln] = 0;
    __syncwarp();
    if (on && !rk) wcnt[wp][e] = __popc(pr);
    __syncthreads();
    const int v = wcnt[ln][wp], inc = warp_scan(v, ln), c0 = cur[wp];
    __syncthreads();
    wcnt[ln][wp] = c0 + inc - v;
    if (ln == 31) cur[wp] = c0 + inc;
    __syncthreads();
    if (on) inv[i] = wcnt[wp][e] + rk;
    __syncthreads();
  }
}

SGL_DEVICE void bfly_u32(u32& a, u32& b, int ln, int m) {
  const bool odd = (ln & m) != 0;
  const u32 t = __shfl_xor_sync(kAll, odd ? a : b, m);
  (odd ? a : b) = t;
}

extern "C" __global__ void __launch_bounds__(512)
    nvfp4_moe_sm90_prefill_gather(cu4p x, cip ids, cip inv, int ntok, int ls, int lc, u4p xg) {
  const int tid = threadIdx.x, ln = tid & 31;
  for (int tok = blockIdx.x; tok < ntok; tok += gridDim.x) {
    const int p = tok * 8 + ln;
    const bool loc = ln < 8 && (unsigned)(ids[p] - ls) < (unsigned)lc;
    if (unsigned msk = __ballot_sync(kAll, loc)) {
      const int pos = loc ? inv[p] : 0;
      uint4 v = x[(size_t)tok * 512 + tid];
#if !MOE_PREFILL_BF16
      for (int m : {1, 4, 2}) {
        bfly_u32(v.x, v.y, ln, m);
        bfly_u32(v.z, v.w, ln, m);
      }
      bfly_u32(v.x, v.z, ln, 2);
      bfly_u32(v.y, v.w, ln, 2);
#endif
      for (; msk; msk &= msk - 1)
        xg[(size_t)__shfl_sync(kAll, pos, __ffs(msk) - 1) * 512 + tid] = v;
    }
  }
}

SGL_DEVICE int cl_item(int k, int cid, int ncl) {
  return k * ncl + ((k & 1) ? ncl - 1 - cid : cid);
}
SGL_DEVICE void rel_slot(u32 b) {
  __syncwarp();
  if ((threadIdx.x & 31) == 0)
    for (int r = 0; r < kCluster; r++)
      mbar_arrive_cluster(map_rk(b, r));
}

template <int N>
SGL_DEVICE int run_tile(
    u32 ring, u32 f0, u32 e0, int it, int cw, int n, int st, int grp, float gs, u16p dst, const TMap* omap, int& ho) {
  const int t = threadIdx.x & 127, warp = t >> 5, lane = t & 31, g = lane >> 2, c = lane & 3;
  constexpr int kCh = N <= 32 ? 4 : N <= 64 ? 2 : 1;
  float accs[kCh][N / 2];
  zero_fill(accs);
  float* acc = accs[0];
#if !MOE_PREFILL_BF16
  const u32 wo = (u32)kXBytes + (u32)(cw * 128 + t) * 16u;
  const u32 so = (u32)(kXBytes + kWBytes) + (u32)(cw * 32 + warp * 8 + g) * 8u;
#endif
  int sl = it % kStages;
  u32 ph = (u32)(it / kStages) & 1u;
  const u64 d0 = smem_desc(ring);
  mbar_wait(f0 + 8 * sl, ph);
  u32 A[4][4];
#if MOE_PREFILL_BF16
  const u32 a_row = (u32)kXBytes + (u32)(64 * cw + 16 * warp + 8 * ((lane >> 3) & 1) + (lane & 7)) * 128u;
  auto ld_step = [&](int s) {
    for (int j = 0; j < 4; j++)
      ldm_x4(A[j], ring + (u32)s * kSlotBytes + a_row + (((u32)(2 * j + (lane >> 4)) ^ (u32)(lane & 7)) << 4));
  };
#else
  uint4 q;
  uint2 sc;
  auto ld_step = [&](int s) {
    q = lds_v4(ring + (u32)s * kSlotBytes + wo);
    sc = lds_v2(ring + (u32)s * kSlotBytes + so);
  };
#endif
  ld_step(sl);
#pragma unroll 1
  for (int s = 0; s < kKSteps; s++, it++) {
    const int cur = sl;
#if !MOE_PREFILL_BF16
    const u32 sb = e4m3_bf16x2((c < 2 ? sc.x : sc.y) >> (16 * (c & 1))), wds[4] = {q.x, q.y, q.z, q.w};
    for (int j = 0; j < 4; j++)
      deq_e2m1(wds[j], sb, A[j]);
#endif
    const u64 d = d0 + (u64)(((u32)cur * kSlotBytes) >> 4);
    wgmma_fence();
#pragma unroll
    for (int j = 0; j < 4; j++)
      Wgmma<N>::run(accs[j % kCh], A[j], d + 2 * j);
    wgmma_commit();
    if (++sl == kStages) {
      sl = 0;
      ph ^= 1u;
    }
    if (s + 1 < kKSteps) mbar_wait(f0 + 8 * sl, ph);
    wgmma_wait<0>();
    rel_slot(e0 + 8 * cur);
    if (s + 1 < kKSteps) ld_step(sl);
  }
  for (int h = 1; h < kCh; h++)
    for (int i = 0; i < N / 2; i++)
      accs[0][i] += accs[h][i];
  const int ft = 32 * cw + 8 * warp + g, col = MOE_PREFILL_BF16 ? ft : permute_k(ft);
  if (N < 256 || n < 256) {
#pragma unroll
    for (int j = 0; j < N / 8; j++)
      for (int h = 0; h < 2; h++)
        if (const int tok = 8 * j + 2 * c + h; tok < n) {
          if (kGemm == 0) {
            dst[(size_t)(st + tok) * kKDim + 64 * grp + col] =
                float_to_bf16(swiglu(acc[4 * j + h], acc[4 * j + 2 + h], gs));
          } else {
            u16* o = dst + (size_t)(st + tok) * kKDim + 128 * grp + 64 * cw + 16 * warp + g;
            o[0] = float_to_bf16(round_to_bf16(acc[4 * j + h]) * gs);
            o[8] = float_to_bf16(round_to_bf16(acc[4 * j + 2 + h]) * gs);
          }
        }
    return it;
  }
  const u32 stg = ring + kStages * kSlotBytes;
  if (kEpilogueWarps) {
    const u32 ef = f0 + 16 * kStages;
    mbar_wait(ef + 8, (ho++ & 1) ^ 1);
    const int row = 64 * cw + 16 * warp + (lane & 15), tok = 8 * (lane >> 4);
    for (int j = 0; j < N / 8; j += 2) {
      u32 R[4];
      for (int q = 0; q < 4; q++)
        R[q] = cvt_bf16x2(acc[4 * j + 2 * q], acc[4 * j + 2 * q + 1]);
      stm_x4(stg + ho_off(row, 8 * j + tok), R);
    }
    mbar_arrive(ef);
    return it;
  }
  auto wait_rd = [](bool p) {
    if (p) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
  };
  if (kGemm == 0) {
    const bool iss = threadIdx.x == 128, odd = g & 1;
    const int c0 = odd ? col - 1 : col;
    wait_rd(iss);
    named_barrier(1, 256);
#pragma unroll
    for (int j = 0; j < N / 8; j++) {
      const float v0 = swiglu(acc[4 * j], acc[4 * j + 2], gs), v1 = swiglu(acc[4 * j + 1], acc[4 * j + 3], gs);
      const float oth = __shfl_xor_sync(kAll, odd ? v0 : v1, 4);
      const int tok = 8 * j + 2 * c + odd;
      sts_u32(
          stg + tok * 128 + ((((c0 >> 3) ^ tok) & 7) << 4) + (c0 & 7) * 2,
          odd ? pack_bf16x2(oth, v1) : pack_bf16x2(v0, oth));
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    named_barrier(1, 256);
    if (iss) tma_store(omap, 64 * grp, st, stg);
    return it;
  }
  const u32 sb = stg + (u32)cw * 16384u;
  for (int hf = 0; hf < 2; hf++) {
    wait_rd(!t);
    named_barrier(2 + cw, 128);
    for (int jq = 0; jq < 16; jq += 2) {
      const int j = 16 * hf + jq, tok = 8 * (jq + (lane >> 4)) + (lane & 7);
      u32 R[4];
      for (int q = 0, a0; q < 4; q++)
        R[q] = pack_bf16x2(
            round_to_bf16(acc[a0 = 4 * (j + (q >> 1)) + 2 * (q & 1)]) * gs, round_to_bf16(acc[a0 + 1]) * gs);
      stm_x4_tr(sb + (u32)tok * 128u + ((u32)((2 * warp + ((lane >> 3) & 1)) ^ (tok & 7)) << 4), R);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    named_barrier(2 + cw, 128);
    if (!t) tma_store(omap, 128 * grp + 64 * cw, st + 128 * hf, sb);
  }
  return it;
}

// clang-format off
#define GCM const __grid_constant__ TMap
extern "C" __global__ void __cluster_dims__(kCluster, 1, 1) __launch_bounds__(384, 1) nvfp4_moe_sm90_prefill_gemm(
    cu8p wts, cu8p scs, cfp gscales, ci4p chunks, cip nchunks, u16p dst,
    GCM xm8, GCM xm16, GCM xm32, GCM xm64, GCM xm96, GCM xm128, GCM omap
#if MOE_PREFILL_BF16
    , GCM wmap
#endif
) {
#undef GCM
  // clang-format on
  extern __shared__ __align__(1024) u8 smem[];
  __shared__ __align__(8) u64 bars[2 * kStages + 2 * kEpilogueWarps];
  constexpr int kTiles = kGemm == 0 ? 512 : 256, kIPC = (kTiles / 8) / kCluster;
  const int tid = threadIdx.x, wg = tid >> 7;
  const u32 rk = cl_rank(), ring = ((u32)__cvta_generic_to_shared(smem) + 1023u) & ~1023u;
  const u32 f0 = (u32)__cvta_generic_to_shared(&bars[0]), empty0 = f0 + 8 * kStages;
  if (!tid) {
    for (int i = 0; i < kStages; i++) {
      mbar_init(f0 + 8 * i, 1);
      mbar_init(empty0 + 8 * i, 8 * kCluster);
    }
    if (kEpilogueWarps) {
      mbar_init(empty0 + 8 * kStages, 256);
      mbar_init(empty0 + 8 * kStages + 8, 96);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  cluster_sync();
  const int ncl = gridDim.x / kCluster, cid = blockIdx.x / kCluster, nit = nchunks[0] * kIPC;
  if (!wg) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(MOE_PREFILL_PRODUCER_REGS));
    if (!tid) {
      const TMap* ms[6] = {&xm8, &xm16, &xm32, &xm64, &xm96, &xm128};
      for (int k = 0, it = 0, q; (q = cl_item(k, cid, ncl)) < nit; k++) {
        const int4 ch = chunks[q / kIPC];
        const int ti = tile_i(ch.z), grp = (q % kIPC) * kCluster + rk, hf = kWidths[ti] / kCluster;
#pragma unroll 1
        for (int s = 0; s < kKSteps; s++, it++) {
          const int sl = it % kStages;
          mbar_wait(empty0 + 8 * sl, ((it / kStages) & 1) ^ 1);
          const u32 buf = ring + sl * kSlotBytes, full = f0 + 8 * sl;
          mbar_expect_tx(full, 2 * hf * 128 + kWBytes + kSBytes);
          tma_mc(buf + rk * hf * 128, ms[ti], s * 64, ch.y + rk * hf, full);
#if MOE_PREFILL_BF16
          tma_5d(buf + kXBytes, &wmap, s * 64, 8 * grp, ch.x, full);
#else
          const size_t tl = ((size_t)ch.x * kKSteps + s) * kTiles + 8 * grp;
          bulk_load(buf + kXBytes, wts + tl * 512, kWBytes, full);
          bulk_load(buf + kXBytes + kWBytes, scs + tl * 64, kSBytes, full);
#endif
        }
      }
    } else if (kEpilogueWarps && tid >= 32) {
      const u32 epi_full = f0 + 16 * kStages;
      for (int k = 0, handoffs = 0, q; (q = cl_item(k, cid, ncl)) < nit; k++) {
        const int4 ch = chunks[q / kIPC];
        if (ch.z != kTileN) continue;
        mbar_wait(epi_full, handoffs++ & 1);
        handoff_epilogue(ring + kStages * kSlotBytes, ch.y, (q % kIPC) * kCluster + rk, gscales[ch.x], dst);
        mbar_arrive(epi_full + 8);
      }
    }
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(MOE_PREFILL_CONSUMER_REGS));
    for (int k = 0, it = 0, ho = 0, q; (q = cl_item(k, cid, ncl)) < nit; k++) {
      const int4 ch = chunks[q / kIPC];
      const int grp = (q % kIPC) * kCluster + rk, n = ch.z, ti = tile_i(n);
      const float gs = gscales[ch.x];
      // clang-format off
#define _RT(N) run_tile<N>(ring, f0, empty0, it, wg - 1, n, ch.y, grp, gs, dst, &omap, ho)
      it = ti == 0 ? _RT(16) : ti == 1 ? _RT(32) : ti == 2 ? _RT(64) : ti == 3 ? _RT(128) : ti == 4 ? _RT(192) : _RT(256);
#undef _RT
      // clang-format on
    }
    if ((tid & 127) == 0) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
  }
  __syncwarp();
  cluster_sync();
}

SGL_DEVICE void unpack_bf16x16(uint4 a, uint4 b, float (&dst)[16], float add) {
  const u32 v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
  for (int i = 0; i < 8; i++) {
    dst[2 * i] = add + __uint_as_float(v[i] << 16);
    dst[2 * i + 1] = add + __uint_as_float(v[i] & 0xffff0000u);
  }
}

extern "C" __global__ void __launch_bounds__(256)
    nvfp4_moe_sm90_prefill_finalize(cu16p y, cip inv, cip ids, cfp tw, cu16p nw, u16p out, int ls, int lc, int ntok) {
  __shared__ __align__(16) uint4 ring[kFinStages][512];
  __shared__ int2 picks[kFinTok * 8];
  __shared__ u8 msk[kFinTok];
  __shared__ float partial[2][8];
  const int tid = threadIdx.x, ln = tid & 31, wp = tid >> 5;
  const int bx = blockIdx.x, gx = gridDim.x, cnt = (ntok - bx + gx - 1) / gx;
  for (int i = tid; i < cnt * 8; i += 256) {
    const int p = (bx + (i >> 3) * gx) * 8 + (i & 7);
    const bool loc = (unsigned)(ids[p] - ls) < (unsigned)lc;
    picks[i] = make_int2(loc ? inv[p] : -1, __float_as_int(tw[p]));
    const unsigned b = __ballot_sync(__activemask(), loc);
    if ((ln & 7) == 0) msk[i >> 3] = (b >> (ln & 24)) & 0xffu;
  }
  float wv[16];
  unpack_bf16x16(((const uint4*)nw)[tid], ((const uint4*)nw)[256 + tid], wv, 1.f);
  __syncthreads();
  int nt = 0, slot = 0, buf = 0;
  unsigned nm = cnt > 0 ? msk[0] : 0u;
  auto issue = [&](int sl) {
    while (!nm && ++nt < cnt)
      nm = msk[nt];
    if (nm) {
      const uint4* row = (const uint4*)(y + (size_t)picks[nt * 8 + __ffs(nm) - 1].x * kKDim);
      nm &= nm - 1;
      const u32 dst = (u32)__cvta_generic_to_shared(&ring[sl][tid]);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(row + tid) : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst + 4096), "l"(row + 256 + tid) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  for (int s = 0; s < kFinStages; s++)
    issue(s);
  for (int i = 0; i < cnt; i++) {
    float o[16] = {};
    for (unsigned m = msk[i]; m; m &= m - 1) {
      const int k = __ffs(m) - 1;
      asm volatile("cp.async.wait_group %0;" ::"n"(MOE_PREFILL_FIN_STAGES - 1) : "memory");
      const uint4 a = ring[slot][tid], b = ring[slot][256 + tid];
      float yk[16], ss = 0.f, tot = 0.f;
      unpack_bf16x16(a, b, yk, 0.f);
      for (int c = 0; c < 16; c++) {
        const float z = __fmul_rn(yk[c], wv[c]);
        yk[c] = z;
        ss += z * z;
      }
      issue(slot);
      slot = (slot + 1) % kFinStages;
      for (int d = 16; d > 0; d >>= 1)
        ss += __shfl_xor_sync(kAll, ss, d);
      if (!ln) partial[buf][wp] = ss;
      __syncthreads();
      for (int c = 0; c < 8; c++)
        tot += partial[buf][c];
      buf ^= 1;
      const float r = rsqrtf(tot * (1.f / 4096.f) + 1e-8f), s = __int_as_float(picks[i * 8 + k].y);
      for (int c = 0; c < 16; c++)
        o[c] += __fmul_rn(yk[c], r) * s;
    }
    alignas(16) u32 r[8];
    for (int c = 0; c < 8; c++)
      r[c] = pack_bf16x2(o[2 * c], o[2 * c + 1]);
    uint4* d = (uint4*)(out + (size_t)(bx + i * gx) * kKDim);
    d[tid] = ((const uint4*)r)[0];
    d[256 + tid] = ((const uint4*)r)[1];
  }
}
}  // namespace sglang
