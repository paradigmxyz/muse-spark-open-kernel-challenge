// SPDX-License-Identifier: Apache-2.0
// Adapted from vjeux/okc-2026 @ f35a41e and gauravjain14/muse-okc-submissions @ 30a2bcf (Apache-2.0).
// Above 1,792 tokens, offsets 0, 32, ..., 224 use wide NVFP4 prefill. Other
// offsets use 2,048-row launches. nvfp4_persistent.py appends this header to
// nvfp4_persistent_experts.cuh for SM90 BF16 MMA. Gather, GEMMs and combine
// cover each assigned route once. The lending plan follows.

typedef unsigned char u8;

// One expert's weights, IPC-mapped from its owner at load.
struct PfBank {
  const u8 *w13, *s13, *w2, *s2;
  const float *g13, *g2;
};

// At hidden and intermediate width 4096, lbank holds PF_NB w13/w2 code and
// block-scale slots, then their FP32 global scale pairs. PF_CPS CTAs copy a slot.
constexpr size_t PF_S13 = 16777216, PF_W2 = 18874368, PF_S2 = 27262976, PF_SLOT = 28311552;
constexpr int PF_EID = 3584, PF_NB = 8, PF_CPS = 4;

// 32 local slots precede up to PF_NB loans. cnt counts routes and off gives
// the first tile row. pos holds (slot << 24 | place), then the row. hist holds
// 256-token block counts per expert, then exclusive prefixes.
struct PfParams {
  const u16 *x;
  const int *ids;
  const float *tw;
  const u32 *w13, *w2;
  const u8 *s13, *s2;
  const float *g13, *g2, *nw;
  u16 *xt, *inter, *y, *out;
  int *pos, *cnt, *off, *nt, *counter, *done;
  int4 *tiles;
  int M, start;
  const PfBank *gtab;
  int *hist, *plan;
  int nb, lend;
  u8 *lbank;
};

DEVI uint4 &pf_u4(void *p, size_t i = 0) { return reinterpret_cast<uint4 *>(p)[i]; }
DEVI const uint4 &pf_cu4(const void *p, size_t i = 0) { return reinterpret_cast<const uint4 *>(p)[i]; }
DEVI u32 pf_f2bf2(float a, float b) {
  u32 r;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
  return r;
}
DEVI void pf_copy_in(u32 dst, const void *src, u32 bytes, u32 bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEVI uint4 pf_ld_s4(const void *src) {
  uint4 q;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w) : "r"(smem_addr(src)) : "memory");
  return q;
}
DEVI int pf_width(int r) {
  return !r ? 0 : r <= 8 ? 8 : r <= 16 ? 16 : r <= 32 ? 32 : r <= 64 ? 64
            : r <= 96 ? 96 : r <= 128 ? 128 : r <= 192 ? 192 : 256;
}
DEVI constexpr int pf_kps(int n) { return n >= 160 ? 1 : (n <= 32 ? 4 : 2); }
DEVI uint2 pf_scale_pairs(uint2 nsc, int ksub) {
  const u32 sw = ((ksub & 2) ? nsc.y : nsc.x) >> ((ksub & 1) * 16);
  return make_uint2(scale_pair(sw & 0xFFu), scale_pair((sw >> 8) & 0xFFu));
}

// Zero unused rows in each slot's final MMA tile.
extern "C" __global__ void __launch_bounds__(256) pf_gather(const PfParams p) {
  const int tok = blockIdx.x, tid = threadIdx.x;
  if (tok >= p.M) {
    const int e = tok - p.M, c = p.cnt[e], r = c & 255, n = pf_width(r), row = p.off[e] + (c & ~255);
    for (int lr = r + (tid >> 6); lr < n; lr += 4)
      for (int u = tid & 63; u < 512; u += 64)
        pf_u4(p.xt, (size_t)row * 512 + (size_t)(u >> 3) * n * 8 + lr * 8 + (u & 7)) = make_uint4(0, 0, 0, 0);
    return;
  }
  __shared__ __align__(16) u32 sx[8][4][40];
  __shared__ int rr[8], nn[8], ll[8], any;
  if (tid < 8) {
    const int pk = p.pos[tok * 8 + tid];
    if (pk >= 0) {
      const int e = pk >> 24, ps = pk & 0xffffff, c = p.cnt[e], tile = ps >> 8;
      rr[tid] = p.off[e] + (tile << 8);
      ll[tid] = ps & 255;
      nn[tid] = tile < (c >> 8) ? 256 : pf_width(c & 255);
      p.pos[tok * 8 + tid] = rr[tid] + ll[tid];
    } else {
      nn[tid] = 0;
    }
    const unsigned m = __ballot_sync(0xffu, pk >= 0);
    if (tid == 0) any = (int)m;
  }
  __syncthreads();
  if (!any) return;
  const int w = tid >> 5, lane = tid & 31, sl = lane >> 3, c = lane & 7;
  for (int base_u4 = w * 32; base_u4 < 512; base_u4 += 256) {
    pf_u4(sx[w][sl] + c * 4) = pf_cu4(p.x, (size_t)tok * 512 + base_u4 + lane);
    __syncwarp();
    const u32 *src = sx[w][sl] + c;
    const uint4 v = make_uint4(src[0], src[8], src[16], src[24]);
    const int st = (base_u4 >> 3) + sl;
#pragma unroll
    for (int j = 0; j < 8; ++j)
      if (nn[j])
        pf_u4(p.xt, (size_t)rr[j] * 512 + (size_t)st * nn[j] * 8 + ll[j] * 8 + (c ^ (ll[j] & 7))) = v;
    __syncwarp();
  }
}

constexpr int PF_NSX = 4, PF_XSLOT = 32768, PF_NSW = 2, PF_WSLOT = 18432;

DEVI void pf_publish(u8 *base, u32 pbar, u32 &pp, int etid, void *dst,
                     int *done, int kind, int amt) {
  if (etid == 0) {
    *reinterpret_cast<void **>(base + 256) = dst;
    *reinterpret_cast<int **>(base + 264) = done;
    *reinterpret_cast<int2 *>(base + 272) = make_int2(kind, amt);
  }
  fence_async_smem();
  mbar_arrive(pbar);
  pp ^= 1;
}
DEVI void pf_fetch(u32 ibar, volatile int *items, int &k, int &kcur, int &item, u32 &ip) {
  mbar_wait(ibar + 8 * k, ip);
  item = items[k];
  kcur = k;
  k ^= 1;
  if (!k) ip ^= 1;
}
template <int HALF, int NJ, bool LAST>
DEVI void pf_half_ep(u8 *base, u8 *stg, u32 pbar, u32 &pp, u16 *y, int row0,
                     int ntile, const float (&acc)[128], float cs, int etid,
                     int eq, int elane) {
  if constexpr (HALF > 0) group_sync(1, 256);
#pragma unroll
  for (int j2 = 0; j2 < NJ / 2; ++j2) {
    u32 r[4];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int ai = 4 * (2 * j2 + u + HALF * 16);
      r[2 * u] = pf_f2bf2(acc[ai] * cs, acc[ai + 1] * cs);
      r[2 * u + 1] = pf_f2bf2(acc[ai + 2] * cs, acc[ai + 3] * cs);
    }
    const int m = elane >> 3, rr = elane & 7, tl = 8 * (2 * j2 + (m >> 1)) + rr;
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                 ::"r"(smem_addr(stg + tl * 272 + (eq * 16 + 8 * (m & 1)) * 2)),
                   "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
  }
  if constexpr (NJ & 1) {
    const int c0 = eq * 16 + (elane >> 2), et = elane & 3, j = NJ - 1;
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      const int tl = 8 * j + 2 * et + b, ai = 4 * (HALF * 16 + j) + b;
      u16 *row = reinterpret_cast<u16 *>(stg + tl * 272);
      row[c0] = f2bf(acc[ai] * cs);
      row[c0 + 8] = f2bf(acc[ai + 2] * cs);
    }
  }
  u16 *dst = y + ((size_t)row0 + HALF * 128) * 4096 + ntile * 128;
  if constexpr (LAST) {
    pf_publish(base, pbar, pp, etid, dst, nullptr, 1, 8 * NJ);
  } else {
    group_sync(1, 256);
    for (int i = etid; i < 8 * NJ * 16; i += 256)
      pf_u4(dst + (size_t)(i >> 4) * 4096 + (i & 15) * 8) = pf_cu4(stg + (i >> 4) * 272 + (i & 15) * 16);
  }
}

// BF16 weight fragments feed FP32 MMA accumulators.
template <int N>
DEVI void pf_consume(const PfParams &p, u8 *base, int n1, u32 pbar, u32 &pp,
                     u32 ibar, volatile int *items, int &k, int &kcur, int &item, u32 &ip) {
  constexpr int KPS = pf_kps(N), XB = N * 128;
  constexpr bool GROUP = N <= 64 || N == 128;
  constexpr int NACC = GROUP ? (N <= 32 ? 4 : 2) : 1;
  const int ct = threadIdx.x - 128, rg = __shfl_sync(~0u, ct >> 5, 0);
  const int lane = ct & 31, g = lane >> 2, t = lane & 3;
  const u32 xbars = smem_addr(base), wbars = xbars + 64;
  u8 *xbuf = base + 1024, *wbuf = xbuf + PF_NSX * PF_XSLOT, *stg = wbuf + PF_NSW * PF_WSLOT;

  float acc[128] = {}, acc2[128] = {}, acc3[128] = {}, acc4[128] = {};
  const int woff = rg * 2048 + lane * 16, soff = 16384 + rg * 256 + g * 32 + t * 8;
  u32 fr[GROUP ? 4 : 2][4];
  uint2 nsc;

#pragma unroll 1
  for (int it = 0; it < 64 / KPS; ++it) {
    const int sub0 = (it * KPS) & 3, kc = (it * KPS) >> 2, ws = kc & 1, xs = it & 3;
    const u8 *wst = wbuf + ws * PF_WSLOT;
    if (sub0 == 0) {
      mbar_wait(wbars + 8 * ws, (kc >> 1) & 1);
      asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(nsc.x), "=r"(nsc.y) : "r"(smem_addr(wst + soff)) : "memory");
    }
    uint4 nwq = pf_ld_s4(wst + woff + sub0 * 512);
    const uint2 nsp = pf_scale_pairs(nsc, sub0);
    if (sub0 == 3) mbar_arrive(wbars + 24 + 8 * ws);
    mbar_wait(xbars + 8 * xs, (it >> 2) & 1);
    const u64 dbase = wg_desc(smem_addr(xbuf + xs * PF_XSLOT));
#pragma unroll
    for (int kk = 0; kk < KPS; ++kk) {
      const int ksub = sub0 + kk;
      const uint4 q = nwq;
      uint2 sp = nsp;
      if (kk + 1 < KPS) {
        nwq = pf_ld_s4(wst + woff + (ksub + 1) * 512);
        if (ksub + 1 == 3) mbar_arrive(wbars + 24 + 8 * ws);
      }
      if (kk > 0) sp = pf_scale_pairs(nsc, ksub);
      const u64 d = dbase + (u64)((kk * XB) >> 4);
      constexpr int STEP = GROUP ? 2 : 1;
#pragma unroll
      for (int pair = 0; pair < 4 / STEP; ++pair) {
#pragma unroll
        for (int u = 0; u < STEP; ++u) {
          const int j = STEP * pair + u, s = GROUP ? j : (j & 1);
          dequant(j == 0 ? q.x : j == 1 ? q.y : j == 2 ? q.z : q.w, sp.x, sp.y, fr[s][0], fr[s][1], fr[s][2], fr[s][3]);
        }
        wg_fence();
#pragma unroll
        for (int u = 0; u < STEP; ++u) {
          const int j = STEP * pair + u, s = GROUP ? j : (j & 1);
          const bool odd_k = NACC > 1 && (kk & 1), odd_j = NACC > 2 && (j & 1);
          pf_wgmma<N>(odd_k ? (odd_j ? acc4 : acc2) : (odd_j ? acc3 : acc), fr[s], d + 2 * j);
        }
        wg_commit();
        wg_wait<1>();
        if (kk == 0 && pair == 0 && it > 0) mbar_arrive(xbars + 32 + 8 * ((it - 1) & 3));
      }
    }
  }
  wg_wait<0>();
  mbar_arrive(xbars + 32 + 24);

  const bool first = item < n1;
  const u32 ba = smem_addr(base + 576 + 32 * kcur);
  int e, row0, ntile, ftile;
  asm volatile("ld.shared.v2.s32 {%0, %1}, [%2];" : "=r"(e), "=r"(row0) : "r"(ba) : "memory");
  asm volatile("ld.shared.v2.s32 {%0, %1}, [%2];" : "=r"(ntile), "=r"(ftile) : "r"(ba + 16) : "memory");
  e = __shfl_sync(~0u, e, 0);
  row0 = __shfl_sync(~0u, row0, 0);
  ntile = __shfl_sync(~0u, ntile, 0);
  ftile = __shfl_sync(~0u, ftile, 0);
  mbar_arrive(ibar + 16 + 8 * kcur);
  pf_fetch(ibar, items, k, kcur, item, ip);

#pragma unroll
  for (int i = 0; i < N / 2; ++i) {
    if constexpr (NACC == 4) acc[i] = (acc[i] + acc3[i]) + (acc2[i] + acc4[i]);
    if constexpr (NACC == 2) acc[i] += acc2[i];
  }

  u32 ep_tid;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(ep_tid) :: "memory");
  const int etid = (int)ep_tid - 128, eq = etid >> 5, elane = etid & 31;
  const float *lg = e < 32 ? nullptr : reinterpret_cast<const float *>(p.lbank + PF_NB * PF_SLOT) + 2 * (e - 32);
  const float cs = (lg ? lg[first ? 0 : 1] : (first ? p.g13 : p.g2)[e]) * 256.f;
  mbar_wait(pbar + 8, pp ^ 1);

  if (first) {
    const int k = eq * 8 + (elane >> 2), et = elane & 3;
    const int k0 = ((k & 12) << 2) + ((k & 2) << 2) + ((k >> 4) << 1) + (k & 1);
#pragma unroll
    for (int j = 0; j < N / 8; ++j)
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        const int tok = 8 * j + 2 * et + b;
        reinterpret_cast<u16 *>(stg)[tok * 64 + (k0 ^ ((tok & 7) * 8))] =
            f2bf(silu_mul_stock(acc[4 * j + b] * cs, acc[4 * j + b + 2] * cs));
      }
    pf_publish(base, pbar, pp, etid,
               p.inter + (size_t)row0 * 4096 + (size_t)ntile * N * 64,
               p.done + ftile, 0, N * 128);
  } else {
    pf_half_ep<0, (N > 128 ? 16 : N / 8), (N <= 128)>(
        base, stg, pbar, pp, p.y, row0, ntile, acc, cs, etid, eq, elane);
    if constexpr (N > 128)
      pf_half_ep<1, (N - 128) / 8, true>(base, stg, pbar, pp, p.y, row0, ntile,
                                         acc, cs, etid, eq, elane);
  }
}

// One CTA fits per SM. Thread 0 claims and loads (tile, 128 weight rows).
// Warp 1 stores and two warpgroups run MMA. Down waits for 64 gate/up items per tile.
extern "C" __global__ void __launch_bounds__(384, 1) pf_experts(const PfParams p) {
  const int nt = *p.nt, n1 = nt * 64, nall = nt * 96;
  if (!nt) return;
  extern __shared__ __align__(1024) u8 shared[];
  u8 *base = shared, *xbuf = base + 1024, *wbuf = xbuf + PF_NSX * PF_XSLOT, *stg = wbuf + PF_NSW * PF_WSLOT;
  const u32 xbars = smem_addr(base), wbars = xbars + 64, ibar = xbars + 112, pbar = xbars + 144;
  volatile int *items = reinterpret_cast<volatile int *>(base + 512);
  if (threadIdx.x == 0) {
    for (int i = 0; i < PF_NSX; ++i) { mbar_init(xbars + 8 * i, 1); mbar_init(xbars + 32 + 8 * i, 256); }
    for (int i = 0; i < PF_NSW; ++i) { mbar_init(wbars + 8 * i, 1); mbar_init(wbars + 24 + 8 * i, 256); }
    for (int i = 0; i < 2; ++i) { mbar_init(ibar + 8 * i, 1); mbar_init(ibar + 16 + 8 * i, 256); }
    mbar_init(pbar, 256);
    mbar_init(pbar + 8, 32);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (threadIdx.x < 128) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
    if (threadIdx.x == 0) {
      int k = 0;
      u32 ip = 0;
      for (;;) {
        mbar_wait(ibar + 16 + 8 * k, ip ^ 1);
        const int item = atomicAdd(p.counter, 1);
        const bool first = item < n1;
        const int z = first ? item : item - n1, cols = first ? 64 : 32, tile = z / cols, col = z % cols;
        int4 ti = make_int4(0, 0, 0, 0);
        if (item < nall) {
          ti = p.tiles[tile];
          *reinterpret_cast<int4 *>(base + 576 + 32 * k) = ti;
          *reinterpret_cast<int2 *>(base + 576 + 32 * k + 16) = make_int2(col, tile);
        }
        items[k] = item;
        mbar_arrive(ibar + 8 * k);
        if (item >= nall) break;
        const int n = ti.z, KPS = pf_kps(n), XB = n * 128;
        if (!first) {
          while (ld_acquire(p.done + tile) < 64) __nanosleep(64);
          fence_async_global();
        }
        const u8 *lb = ti.x < 32 ? nullptr : p.lbank + (size_t)(ti.x - 32) * PF_SLOT;
        const u8 *w = lb ? lb + (first ? 0 : PF_W2) : reinterpret_cast<const u8 *>(first ? p.w13 : p.w2);
        const u8 *sf = lb ? lb + (first ? PF_S13 : PF_S2) : first ? p.s13 : p.s2;
        const u8 *x = reinterpret_cast<const u8 *>(first ? p.xt : p.inter) + (size_t)ti.y * 8192;
#pragma unroll 1
        for (int it = 0; it < 64 / KPS; ++it) {
          const int sub0 = (it * KPS) & 3, kc = (it * KPS) >> 2, ws = kc & 1, xs = it & 3;
          if (sub0 == 0) {
            mbar_wait(wbars + 24 + 8 * ws, ((kc >> 1) & 1) ^ 1);
            fence_async_smem();
            const u32 wb = wbars + 8 * ws, wd = smem_addr(wbuf + ws * PF_WSLOT);
            const size_t group = ((size_t)(lb ? 0 : ti.x) * 16 + kc) * (cols * 8) + col * 8;
            mbar_arrive_tx(wb, PF_WSLOT);
            pf_copy_in(wd, w + group * 2048, 16384, wb);
            pf_copy_in(wd + 16384, sf + group * 256, 2048, wb);
          }
          mbar_wait(xbars + 32 + 8 * xs, ((it >> 2) & 1) ^ 1);
          fence_async_smem();
          const u32 xb = xbars + 8 * xs, xd = smem_addr(xbuf + xs * PF_XSLOT);
          mbar_arrive_tx(xb, KPS * XB);
          pf_copy_in(xd, x + (size_t)it * KPS * XB, KPS * XB, xb);
        }
        k ^= 1;
        if (!k) ip ^= 1;
      }
    } else if (threadIdx.x >= 32 && threadIdx.x < 64) {
      const int lane = threadIdx.x - 32;
      const u32 stg_s = smem_addr(stg);
      for (u32 pub_p = 0;; pub_p ^= 1) {
        mbar_wait(pbar, pub_p);
        u8 *dst = *reinterpret_cast<u8 **>(base + 256);
        int *dn = *reinterpret_cast<int **>(base + 264);
        const int2 ka = *reinterpret_cast<int2 *>(base + 272);
        if (!ka.y) break;
        if (ka.x == 0) {
          if (lane == 0) {
            fence_async_smem();
            asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(dst), "r"(stg_s), "r"(ka.y) : "memory");
            asm volatile("cp.async.bulk.commit_group; cp.async.bulk.wait_group.read 0;" ::: "memory");
          }
        } else {
          for (int i = lane; i < ka.y * 16; i += 32)
            pf_u4(dst + (size_t)(i >> 4) * 8192 + (i & 15) * 16) = pf_cu4(stg + (i >> 4) * 272 + (i & 15) * 16);
        }
        fence_async_smem();
        mbar_arrive(pbar + 8);
        if (lane == 0 && dn) {
          asm volatile("cp.async.bulk.wait_group 0; fence.proxy.async.global; fence.acq_rel.gpu;" ::: "memory");
          atomicAdd(dn, 1);
        }
      }
      asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    }
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");
    int k = 0, kcur = 0, item = 0;
    u32 ip = 0, pp = 0;
    pf_fetch(ibar, items, k, kcur, item, ip);
    while (item < nall) {
      int tw = *reinterpret_cast<volatile int *>(base + 576 + 32 * kcur + 8);
      tw = __shfl_sync(~0u, tw, 0);
#define PF_CASE(W) case W: pf_consume<W>(p, base, n1, pbar, pp, ibar, items, k, kcur, item, ip); break
      switch (tw) {
        PF_CASE(8); PF_CASE(16); PF_CASE(32); PF_CASE(64); PF_CASE(96); PF_CASE(128); PF_CASE(192);
        default: PF_CASE(256);
      }
#undef PF_CASE
    }
    mbar_wait(pbar + 8, pp ^ 1);
    pf_publish(base, pbar, pp, threadIdx.x - 128, nullptr, nullptr, 0, 0);
  }
}

// Weight-first RMSNorm feeds the FP32 route sum, rounded once to BF16.
extern "C" __global__ void __launch_bounds__(256, 3) pf_combine(const PfParams p) {
  const int tok = blockIdx.x, tid = threadIdx.x;
  __shared__ int srows[8];
  __shared__ float stw[8], sws[2][8];
  if (tid < 8) {
    srows[tid] = p.pos[tok * 8 + tid];
    stw[tid] = p.tw[tok * 8 + tid];
  }
  __syncthreads();
  float wv[16], acc[16] = {};
#pragma unroll
  for (int u = 0; u < 2; ++u)
#pragma unroll
    for (int v = 0; v < 8; v += 4)
      *reinterpret_cast<float4 *>(wv + 8 * u + v) = *reinterpret_cast<const float4 *>(p.nw + u * 2048 + tid * 8 + v);
  int sel = 0;
#pragma unroll 1
  for (int k = 0; k < 8; ++k) {
    const int r = srows[k];
    if (r < 0) continue;
    float yw[16], ss = 0.f;
    const u16 *src = p.y + (size_t)r * 4096 + tid * 8;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const uint4 q = __ldcs(reinterpret_cast<const uint4 *>(src + u * 2048));
      const u32 v[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int idx = 8 * u + 2 * i;
        const float a = u2f(v[i] << 16) * wv[idx], b = u2f(v[i] & 0xFFFF0000u) * wv[idx + 1];
        yw[idx] = a;
        yw[idx + 1] = b;
        ss += a * a + b * b;
      }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) ss += __shfl_xor_sync(~0u, ss, d);
    if ((tid & 31) == 0) sws[sel][tid >> 5] = ss;
    __syncthreads();
    const float sc = rsqrtf(((sws[sel][0] + sws[sel][1]) + (sws[sel][2] + sws[sel][3]) +
                             (sws[sel][4] + sws[sel][5]) + (sws[sel][6] + sws[sel][7])) *
                                (1.f / 4096.f) + 1e-8f) * stw[k];
    sel ^= 1;
#pragma unroll
    for (int m = 0; m < 16; ++m) acc[m] += yw[m] * sc;
  }
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int idx = 8 * u;
    pf_u4(p.out + (size_t)tok * 4096 + u * 2048 + tid * 8) =
        make_uint4(pf_f2bf2(acc[idx], acc[idx + 1]), pf_f2bf2(acc[idx + 2], acc[idx + 3]),
                   pf_f2bf2(acc[idx + 4], acc[idx + 5]), pf_f2bf2(acc[idx + 6], acc[idx + 7]));
  }
}

// The int plan counts retained routes and up to PF_NP lent pieces per expert.
// Each piece has [start, end) and (rank << 8 | slot). PF_EID maps borrowed slots to experts.
constexpr int PF_NP = 4, PF_KEEP = 0, PF_NPC = 256, PF_PST = 512, PF_PEN = 1536, PF_PDS = 2560;
// Charge the tail of the second pf_experts launch once per borrower, in routes.
constexpr int PF_COPY = 256;

// List the rank's own and borrowed tiles separately, widest first. Full tiles
// have 256 rows. Round each tail to a width pf_experts supports.
DEVI void pf_plan_slots(const PfParams &p, int (&tw)[2][10]) {
  constexpr int NW = 8, ws[NW] = {256, 192, 128, 96, 64, 32, 16, 8};
  const int e = threadIdx.x, w = e >> 5, c = p.cnt[e], full = c >> 8, r = c & 255, n = pf_width(r);
  const int rows = (full << 8) + n;
  int ct[NW + 2], inc[NW + 2];
  ct[0] = rows;
  ct[NW + 1] = full + (n != 0);
#pragma unroll
  for (int j = 0; j < NW; ++j) ct[j + 1] = (j == 0 ? full : 0) + (n == ws[j]);
#pragma unroll
  for (int j = 0; j < NW + 2; ++j) {
    int v = ct[j];
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int q = __shfl_up_sync(~0u, v, d);
      if ((e & 31) >= d) v += q;
    }
    inc[j] = v;
    if ((e & 31) == 31) tw[w][j] = v;
  }
  nb_sync(1, 64);
  const int row = (w ? tw[0][0] : 0) + inc[0] - rows;
  p.off[e] = row;
  if ((e & 31) == 0) p.nt[w] = tw[w][NW + 1];
  int base = w ? p.M / 32 + 32 : 0;
#pragma unroll
  for (int j = 0; j < NW; ++j) {
    int at = base + inc[j + 1] - ct[j + 1];
    if (j == 0)
      for (int i = 0; i < full; ++i) p.tiles[at++] = make_int4(e, row + (i << 8), 256, 256);
    if (n == ws[j]) p.tiles[at] = make_int4(e, row + (full << 8), n, r);
    base += tw[w][j + 1];
  }
}

// Count each expert's routes in a block of 256 tokens.
extern "C" __global__ void __launch_bounds__(256) pf_bcount(const PfParams p) {
  __shared__ int sc[256];
  const int tid = threadIdx.x, tok = blockIdx.x * 256 + tid;
  sc[tid] = 0;
  __syncthreads();
  if (tok < p.M)
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int e = p.ids[tok * 8 + k];
      if ((u32)e < 256u) atomicAdd(&sc[e], 1);
    }
  __syncthreads();
  p.hist[blockIdx.x * 256 + tid] = sc[tid];
}

// All ranks use the same routes to lend full 256-route tiles from the heaviest
// rank to the lightest after its copy charge. Lower ranks and expert IDs win ties.
extern "C" __global__ void __launch_bounds__(256) pf_lend(const PfParams p) {
  __shared__ int load[8], nsl[8], left[256], np[256], pr[256][PF_NP], pt[256][PF_NP], ps[256][PF_NP];
  const int e = threadIdx.x, lane = e & 31, me = p.start >> 5;
  int s = 0;
  for (int b0 = 0; b0 < p.nb; b0 += 16) {
    int v[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) v[j] = b0 + j < p.nb ? p.hist[(b0 + j) * 256 + e] : 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      if (b0 + j < p.nb) p.hist[(b0 + j) * 256 + e] = s;
      s += v[j];
    }
  }
  left[e] = s >> 8;
  np[e] = 0;
  const int v = __reduce_add_sync(~0u, s);
  if (lane == 0) {
    load[e >> 5] = v;
    nsl[e >> 5] = 0;
  }
  __syncthreads();
  if (e < 32 && p.lend) {
    // A loan can put the receiver less than one tile above the rounded-up mean route count.
    const int mean = (__reduce_add_sync(~0u, lane < 8 ? load[lane] : 0) + 7) >> 3;
    for (int it = 0; it < 1024; ++it) {
      const int hv = lane < 8 ? load[lane] : -1, lv = lane < 8 ? load[lane] + (nsl[lane] ? 0 : PF_COPY) : 0x7fffffff;
      const int hi = __reduce_max_sync(~0u, hv), hr = __ffs(__ballot_sync(~0u, hv == hi)) - 1;
      const int lo = __reduce_min_sync(~0u, lv), lr = __ffs(__ballot_sync(~0u, lv == lo)) - 1;
      // A one-tile loan closes a two-tile load gap.
      if (hi - lo < 512 || nsl[hr]) break;
      const int tv = left[hr * 32 + lane], t = __reduce_max_sync(~0u, tv);
      const int tx = hr * 32 + __ffs(__ballot_sync(~0u, tv == t)) - 1;
      if (!t) break;  // The donor has no lendable full tile.
      __syncwarp();  // All lanes read before lane 0 writes.
      if (lane == 0) {
        const int n = np[tx];
        int k = min(t, max(1, min(hi - mean, mean - lo) / 256));
        if (n && pr[tx][n - 1] == lr) {
          pt[tx][n - 1] += k;
        } else if (n < PF_NP && nsl[lr] < PF_NB) {
          pr[tx][n] = lr;
          pt[tx][n] = k;
          ps[tx][n] = 32 + nsl[lr]++;
          np[tx] = n + 1;
          if (nsl[lr] == 1) load[lr] += PF_COPY;
        } else {
          left[tx] = k = 0;
        }
        load[hr] -= 256 * k;
        load[lr] += 256 * k;
        left[tx] -= k;
      }
      __syncwarp();
    }
  }
  __syncthreads();
  int lent = 0;
  for (int j = 0; j < np[e]; ++j) lent += pt[e][j];
  const int keep = s - 256 * lent;
  p.plan[PF_KEEP + e] = keep;
  p.plan[PF_NPC + e] = np[e];
  int at = keep;
  for (int j = 0; j < np[e]; ++j) {
    p.plan[PF_PST + e * PF_NP + j] = at;
    at += 256 * pt[e][j];
    p.plan[PF_PEN + e * PF_NP + j] = at;
    p.plan[PF_PDS + e * PF_NP + j] = pr[e][j] << 8 | ps[e][j];
    if (pr[e][j] == me) {
      p.cnt[ps[e][j]] = 256 * pt[e][j];
      p.plan[PF_EID + ps[e][j]] = e;
    }
  }
  if ((e >> 5) == me) p.cnt[e & 31] = keep;
  __syncthreads();
  __shared__ int tws[2][10];
  if (e < 64) pf_plan_slots(p, tws);
}

// Copy each occupied borrowed slot once per chunk while the rank's own tiles can run.
extern "C" __global__ void __launch_bounds__(768) pf_lcopy(const PfParams p) {
  const int s = 32 + blockIdx.x / PF_CPS, part = blockIdx.x % PF_CPS;
  if (!p.cnt[s]) return;
  const PfBank &g = p.gtab[p.plan[PF_EID + s]];
  if (part == 0 && threadIdx.x < 2)
    reinterpret_cast<float *>(p.lbank + PF_NB * PF_SLOT)[2 * (s - 32) + threadIdx.x] = *(threadIdx.x ? g.g2 : g.g13);
  uint4 *dst = reinterpret_cast<uint4 *>(p.lbank + (size_t)(s - 32) * PF_SLOT);
  constexpr size_t PER = PF_SLOT / 16 / PF_CPS;
  for (size_t i0 = part * PER + threadIdx.x; i0 < (part + 1) * PER; i0 += 8 * 768) {
    uint4 v[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const size_t b = (i0 + u * 768) * 16;
      v[u] = *reinterpret_cast<const uint4 *>(b < PF_S13 ? g.w13 + b : b < PF_W2 ? g.s13 + (b - PF_S13)
                                              : b < PF_S2 ? g.w2 + (b - PF_W2) : g.s2 + (b - PF_S2));
    }
#pragma unroll
    for (int u = 0; u < 8; ++u) dst[i0 + u * 768] = v[u];
  }
}

// Distinct top-k IDs allow one route bit per expert and token.
extern "C" __global__ void __launch_bounds__(256) pf_route2(const PfParams p) {
  __shared__ u32 bits[256][8];
  const int tid = threadIdx.x, tok = blockIdx.x * 256 + tid, me = p.start >> 5, wd = tid >> 5;
  for (int i = tid; i < 256 * 8; i += 256) (&bits[0][0])[i] = 0u;
  __syncthreads();
  int ex[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    ex[k] = tok < p.M ? p.ids[tok * 8 + k] : -1;
    if ((u32)ex[k] < 256u) atomicOr(&bits[ex[k]][wd], 1u << (tid & 31));
  }
  __syncthreads();
  if (tok >= p.M) return;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int e = ex[k];
    int pk = -1;
    if ((u32)e < 256u) {
      int q = p.hist[blockIdx.x * 256 + e] + __popc(bits[e][wd] & ((1u << (tid & 31)) - 1u));
      for (int j = 0; j < wd; ++j) q += __popc(bits[e][j]);
      int dest = (e >> 5) << 8 | (e & 31);
      if (q >= p.plan[PF_KEEP + e])
        for (int j = 0; j < p.plan[PF_NPC + e]; ++j)
          if (q >= p.plan[PF_PST + e * PF_NP + j] && q < p.plan[PF_PEN + e * PF_NP + j]) {
            dest = p.plan[PF_PDS + e * PF_NP + j];
            q -= p.plan[PF_PST + e * PF_NP + j];
          }
      if ((dest >> 8) == me) pk = (dest & 255) << 24 | q;
    }
    p.pos[tok * 8 + k] = pk;
  }
}

// In token order, the owner takes the retained prefix and borrowers take the lent ranges.
// pf_gather maps (slot, place) to a tile row and preserves -1 on other ranks for pf_combine.
