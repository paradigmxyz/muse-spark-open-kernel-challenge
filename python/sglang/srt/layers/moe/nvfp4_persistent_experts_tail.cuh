// SPDX-License-Identifier: Apache-2.0
// Adapted from https://github.com/gauravjain14/muse-okc-submissions,
// commit 30a2bcf, muse_moe_w4a16/11_cold_start_end_chain_item_loop/build.py.
// Original code is Apache-2.0. The second half of nvfp4_persistent_experts.cuh:
// moe_body (the retained persistent producer/consumer schedule) and the
// moe_* kernel entry points.

template <int RW, int NT, int KS2, int NS, int MW>
__device__ __forceinline__ void moe_body(const Params &P) {
  static_assert(RW == 8 && (NT == 4 || NT >= 8) && KS2 == 1,
                "moe_body requires RW == 8, NT == 4 or NT >= 8, and KS2 == 1");
  static_assert(NT != 4 || MW == 1,
                "four-group tiles are moe_medium's, of one mask word");
  constexpr bool WARM = NT >= ((MW < 8 || (NS == 3 && MW == 8)) ? 9 : 5);

  constexpr int RB = 32 * RW;
  constexpr int RGS = RB / 16;
  constexpr int KST = 256;
  constexpr int T = 8 * NT;
  constexpr int XP = KST * 2 + 16;
  constexpr int WB = RGS * 2048;

  // WGMIN is the smallest group count for wgmma. Smaller tiles use mma.sync.
  constexpr int WGMIN = 3;
  // A 16-row group needs 256 rebiased E4M3 bytes per stage, one per 16 weights.
  constexpr int SRG = 256;
  constexpr int SB = RGS * SRG;

  // Four 64-wide wgmma K chunks fit in T * 512 bytes. Smaller tiles use at
  // most 16 XP-byte rows. XTIGHT omits the unused T * 16 bytes to fit the ring.
  constexpr bool XTIGHT = (NS == 3 && MW == 8) || (NS == 4 && MW == 1);
  constexpr int XB = (T * XP > T * 512 && !XTIGHT) ? T * XP : T * 512;
  constexpr int STAGE_LOAD = WB + SB + XB;
  constexpr int SP = RB + 4; // FP32 staging row pitch, in floats
  constexpr int STAGE_EPI = NT > 8 ? T * SP * 4 + 256 : 0;
  constexpr int STAGE =
      ((STAGE_LOAD > STAGE_EPI ? STAGE_LOAD : STAGE_EPI) + 1023) / 1024 * 1024;

  // ITX stages up to two groups after 16 activation rows. IT2X stages one
  // group after eight rows so the epilogue can reuse the remaining space.
  constexpr bool ITX = NT == 8 && MW <= 8;
  constexpr int ITXOFF = WB + SB + 16 * XP;
  constexpr bool IT2X = NT == 4;
  constexpr int IT2XOFF = WB + SB + 8 * XP;
  static_assert(!ITX || (ITXOFF % 128 == 0 && ITXOFF + 16 * SP * 4 <= STAGE),
                "MOE_IT_XS: the staging past row 16 must fit");
  static_assert(!IT2X || (IT2XOFF % 128 == 0 && IT2XOFF + 8 * SP * 4 <= STAGE),
                "MOE_IT2_XS: the staging past row 8 must fit");
  constexpr int NRB1 = 8192 / RB, NRB2 = 4096 / RB;
  constexpr int ST1 = 16;
  constexpr int MAXP = MW * 32 * 8;
  constexpr int MAXT = 32 + MAXP / T;

#define MOE_WP32_DEPN (512 / RB)
  constexpr int KSX = 4; // K split of phase-two items in the last nspl tiles

#define NBC (NT != 4)
#define LEANC (NT != 4)
#define MOE_L2_CLMW 4
#define MOE_L2_CLMIN 8
// Smaller classes partition gathers by CTA. Waiting for all CTAs at CB[3]
// can stall behind a co-resident kernel. Above 256 tokens, warps 9-11 claim
// CAP rows from CB[3] and release counts in cnt_g. Warp 8 claims every item
// from CB[0] and waits only for its tile's gathered rows.
#define MOE_BFREE (NT >= 8 && MW >= 16)
// With MW >= MOE_L2_CLMW and at least MOE_L2_CLMIN stages, claim the next
// item MOE_L2_CLD stages before the last stage.
#define MOE_L2_CLDV (MW >= MOE_L2_CLMW)

  constexpr int NSIG = 4;
  extern __shared__ __align__(128) unsigned char smem[];

  static_assert(
      NS <= 4,
      "4 ring stages at most: the asynchronous-epilogue queue holds 4");
  u64 *bars = reinterpret_cast<u64 *>(smem);
  u64 *epi = reinterpret_cast<u64 *>(smem + 64);
  u64 *sfree = reinterpret_cast<u64 *>(smem + 96);
  StageInfo *info = reinterpret_cast<StageInfo *>(smem + 128);
  int2 *sinfo = reinterpret_cast<int2 *>(smem + 320);
  int *scal = reinterpret_cast<int *>(smem + 352);
  int *ftile = reinterpret_cast<int *>(smem + 416);
  int *off = reinterpret_cast<int *>(smem + 544);
  u64 *rdy = reinterpret_cast<u64 *>(smem + 672);
  u64 *rtd = reinterpret_cast<u64 *>(smem + 688);
  u64 *plr = reinterpret_cast<u64 *>(smem + 752);
  float *gsm = reinterpret_cast<float *>(smem + 768);
  u64 *aq_full = reinterpret_cast<u64 *>(smem + 704);
  int *aq_slot = reinterpret_cast<int *>(smem + 736);
  u32 *bm = reinterpret_cast<u32 *>(smem + 1024);
  int *wpre = reinterpret_cast<int *>(bm + 32 * MW);
  int4 *tiles = reinterpret_cast<int4 *>(wpre + 32 * MW);
  // Wide tiles reuse the smaller classes' epilogue scratch for pair_tok and
  // lid so their ring stages fit in shared memory.
  u16 *pair_tok = NT >= 12 ? reinterpret_cast<u16 *>(const_cast<u32 *>(P.w2h)) +
                                 (size_t)blockIdx.x * (MAXP * 3 / 2)
                           : reinterpret_cast<u16 *>(tiles + MAXT);
  signed char *lid = reinterpret_cast<signed char *>(pair_tok + MAXP);
  constexpr int ROUTE_BYTES =
      (32 * MW * 8 + MAXT * 16 + (NT >= 12 ? 0 : MAXP * 3) + 127) / 128 * 128;

  unsigned char *stages = smem + (1024 + ROUTE_BYTES + 1023) / 1024 * 1024;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int M = P.M;

  int *CB = P.ctr;
  bool split_k_setup_ready = (NT >= 12);

  int4 hv0 = make_int4(0, 0, 0, 0), hv1 = hv0;
  {
    const int t = warp * 32 + lane;
    if (t < M) {
      hv0 = reinterpret_cast<const int4 *>(P.ids)[t * 2];
      hv1 = reinterpret_cast<const int4 *>(P.ids)[t * 2 + 1];
    }
  }

  const float hgs =
      tid < 64 ? (tid < 32 ? P.gs13[tid] : P.gs2[tid - 32]) * 256.f : 0.f;
  for (int i = tid; i < 32 * MW; i += blockDim.x)
    bm[i] = 0u;
  if (tid == 352) {
    for (int s = 0; s < NS; ++s) {
      mbar_init(smem_addr(&bars[s]), 1);
      mbar_init(smem_addr(&bars[NS + s]), 8);
    }
    for (int s = 0; s < NSIG; ++s) {
      mbar_init(smem_addr(&epi[s]), 8);
      mbar_init(smem_addr(&sfree[s]), 1);
    }
    for (int s = 0; s < NS; ++s)
      mbar_init(smem_addr(&aq_full[s]), 8);
    if constexpr (MOE_WPA_BUFB > 0)
      mbar_init(smem_addr(stages + NS * STAGE + MOE_WPA_BUFB - 16), 1);
    mbar_init(smem_addr(rdy), 1);
    mbar_init(smem_addr(rtd), 1);
    mbar_init(smem_addr(plr), 1);
#define MOE_GBULK (MOE_BFREE && NS <= 2)
    if constexpr (MOE_GBULK)
      mbar_init(smem_addr(&aq_full[2]), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    fence_async_smem();
  }
  __syncthreads();

  for (int t0 = warp * 32; t0 < MW * 32; t0 += 12 * 32) {
    const int t = t0 + lane;
    u32 em = 0;
    if (t < M) {
      int4 v0 = hv0, v1 = hv1;
      if (t0 != warp * 32) {
        v0 = reinterpret_cast<const int4 *>(P.ids)[t * 2];
        v1 = reinterpret_cast<const int4 *>(P.ids)[t * 2 + 1];
      }
      const int ev[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int e = ev[j] - P.local_start;
        const bool loc = (unsigned)e < 32u;
        lid[t * 8 + j] = loc ? (signed char)e : (signed char)-1;
        em |= loc ? 1u << e : 0u;
      }
    }
    u32 mine = 0;
#pragma unroll
    for (int e = 0; e < 32; ++e) {
      const u32 b = __ballot_sync(0xffffffffu, (em >> e) & 1u);
      if (lane == e)
        mine = b;
    }
    bm[lane * MW + (t0 >> 5)] = mine;
  }
  if (tid < 64)
    gsm[tid] = hgs;
  __syncthreads();
#define MOE_FSTV (NT == 4)
  if constexpr (MOE_FSTV) {
    static_assert(KST == 256 && sizeof(StageInfo) == 48 && ST1 > NS,
                  "wp32_fst: one-k-warp stages, 48-byte records");
    if (warp == 8) {
      asm volatile("bar.arrive 2, 384;" ::: "memory");
      wp32_fst(bm, P.w13, P.s13, P.x, M,
               reinterpret_cast<unsigned char *>(info), smem_addr(stages),
               smem_addr(bars), (int)blockIdx.x, NRB1, NS, STAGE, WB, SB, SRG,
               RGS, XP, 8 * (WGMIN - 1));
    }
  }
  if (warp == 0) {
    int c = 0;
    for (int w = 0; w < MW; ++w) {
      wpre[lane * MW + w] = c;
      c += __popc(bm[lane * MW + w]);
    }
    const int nt = (c + T - 1) / T;

    u32 gtm = 0u, eqm = 0xffffffffu;
#pragma unroll
    for (int b = 9; b >= 0; --b) {
      const bool one = (c >> b) & 1;
      const u32 B = __ballot_sync(0xffffffffu, one);
      if (one)
        eqm &= B;
      else {
        gtm |= eqm & B;
        eqm &= ~B;
      }
    }
    int rank = __popc(gtm) + __popc(eqm & ((1u << lane) - 1u));
    if constexpr (NT >= 8 && MW <= 8) {
      const int nz = __popc(__ballot_sync(0xffffffffu, c > 0));
      const int m = nz - min(5, nz);
      if (rank < m)
        rank = rank < (m + 1) / 2 ? 2 * rank : 2 * (m - 1 - rank) + 1;
    }

    int2 *rk = reinterpret_cast<int2 *>(tiles);
    rk[rank] = make_int2(c, nt);
    __syncwarp();
    const int2 mine = rk[lane];
    int sc = mine.x, st = mine.y;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int a = __shfl_up_sync(0xffffffffu, sc, d),
                b = __shfl_up_sync(0xffffffffu, st, d);
      if (lane >= d) {
        sc += a;
        st += b;
      }
    }
    __syncwarp();
    rk[lane] = make_int2(sc - mine.x, st - mine.y);
    __syncwarp();
    const int2 ex = rk[rank];
    const int o = ex.x, to = ex.y;
    __syncwarp();
    ftile[lane] = to;
    off[lane] = o;
    for (int k = 0; k < nt; ++k)
      tiles[to + k] = make_int4(lane, o + k * T, min(T, c - k * T), 0);
    int tot_t = nt, tot_p = c;
    for (int s = 16; s > 0; s >>= 1) {
      tot_t += __shfl_xor_sync(0xffffffffu, tot_t, s);
      tot_p += __shfl_xor_sync(0xffffffffu, tot_p, s);
    }
    __syncwarp();
    if (lane == 0) {
      const int nspl =
          min(tot_t, (int)ceilf((NT >= 8 ? 0.6f : 1.0f) * gridDim.x / NRB2));
      const int tsplit = tot_t - nspl;
      scal[0] = tot_t;
      scal[1] = NRB1 * tot_t;
      scal[2] = NRB1 * tot_t + NRB2 * tsplit + NRB2 * KSX * nspl;
      scal[3] = tot_p;
      scal[4] = tsplit;
      scal[5] = nspl > 0 ? tiles[tsplit].y : tot_p;
    }
  }
  if constexpr (MOE_FSTV) {
    if (warp != 8)
      asm volatile("bar.sync 2, 384;" ::: "memory");
  } else
    __syncthreads();
  if (tid == 0)
    mbar_arrive(smem_addr(rtd));
#define MOE_XDIRV (NT == 4 && MW <= 16)
#define MOE_XRELV (NT == 4)

  constexpr bool GCP = NT >= 8;
  static_assert(!MOE_BFREE || GCP, "MOE_BFREE requires GCP");

  if (warp < 8) {
#pragma unroll 1
    for (int i0 = tid; i0 < M * 8; i0 += 1024) {
      int ev[4], pv[4];
#pragma unroll
      for (int u = 0; u < 4; ++u)
        ev[u] = i0 + 256 * u < M * 8 ? (int)lid[i0 + 256 * u] : -1;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int t = (i0 + 256 * u) >> 3;
        pv[u] = 0;
        if (ev[u] >= 0) {
          const u32 word = bm[ev[u] * MW + (t >> 5)];
          pv[u] = off[ev[u]] + wpre[ev[u] * MW + (t >> 5)] +
                  __popc(word & ((1u << (t & 31)) - 1u));
        }
      }
#pragma unroll
      for (int u = 0; u < 4; ++u)
        if (ev[u] >= 0)
          pair_tok[pv[u]] = (u16)((i0 + 256 * u) >> 3);
    }
    consumer_sync();
    if constexpr (GCP) {
      if (tid == 0)
        mbar_arrive(smem_addr(plr));
    } else {
      if (MOE_XDIRV && tid == 0)
        mbar_arrive(smem_addr(plr));

      zero_split_rows(P.ypart, scal[5], scal[3], tid, 256);

      int pb, pe;
      cta_share(scal[3], pb, pe);

      int tile = 0;
      for (int pg = pb; pg < pe; pg += 4) {
        uint4 val[4][2];
        int tl[4], ri[4];
        bool wg[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const int p = pg + r;
          tl[r] = 0;
          ri[r] = 0;
          wg[r] = false;
          if (p < pe) {
            while (tile + 1 < scal[0] && tiles[tile + 1].y <= p)
              ++tile;
            tl[r] = tile;
            ri[r] = p - tiles[tile].y;
            wg[r] = (tiles[tile].z + 7) / 8 >= WGMIN;
            const u16 *srow = P.x + (size_t)pair_tok[p] * 4096;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const int ch = tid + 256 * h;
              if (wg[r]) {
                u32 v[4];
#pragma unroll
                for (int e2 = 0; e2 < 4; ++e2)
                  v[e2] = __ldg(reinterpret_cast<const unsigned int *>(
                      srow + wg_col(ch, ri[r], e2)));
                val[r][h] = make_uint4(v[0], v[1], v[2], v[3]);
              } else {
                val[r][h] = __ldg(reinterpret_cast<const uint4 *>(srow) + ch);
              }
            }
          }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          if (pg + r < pe) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const int ch = tid + 256 * h;
              if (wg[r]) {
                const int c64 = ch >> 3, pc = ch & 7;
                u16 *dtile = P.xs + (size_t)tl[r] * 16 * T * XP / 2;
                uint4 vv = val[r][h];

                *reinterpret_cast<uint4 *>(
                    dtile + ((size_t)c64 * T + ri[r]) * 64 + pc * 8) = vv;
              } else {
                unsigned char *dst = reinterpret_cast<unsigned char *>(P.xs) +
                                     ((size_t)tl[r] * 16 * T + ri[r]) * XP;
                const int st = ch / (KST / 8), w = ch - st * (KST / 8);
                uint4 vv = val[r][h];

                *reinterpret_cast<uint4 *>(dst + (size_t)st * T * XP + w * 16) =
                    vv;
              }
            }
          }
        }
      }
      consumer_sync();

      if (!MOE_XRELV && tid == 0)
        red_release_add(CB + 3, 1);
    }
    if (tid == 0)
      mbar_arrive(smem_addr(rdy));
  }
  if constexpr (MOE_FSTV) {
    if (warp == 8) {
      if (lane == 0)
        mbar_sleep(smem_addr(rtd), 0);
      __syncwarp();
    }
  }
  const int ntiles = scal[0], total = scal[2], tsplit = scal[4],
            psplit = scal[5];
  int *head = CB;
  static_assert(14336 + MAXT <= 16384, "gather counters fit row");
  int *cnt_g = CB + 14336;
  int *cnt1 = CB + 8;
  int *cnt2 = CB + 8192;

  if (warp >= 8) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 72;" ::: "memory");
    if constexpr (GCP) {
      if (warp >= 9) {
        constexpr int RPS = XB / 8192, CAP = RPS * (NS - 1);
        static_assert(
            CAP >= 1,
            "MOE_GCP: no room for a gathered row in the ring's x regions");
        const int gt = tid - 288;
        if (lane == 0)
          mbar_sleep(smem_addr(plr), 0);
        __syncwarp();
        const int np_all = scal[3];
        int pb, pe;
        cta_share(np_all, pb, pe);
        int tile = 0;
        u32 gph = 0u;
        for (int q0 = pb; MOE_BFREE ? np_all > 0 : q0 < pe; q0 += CAP) {
          if constexpr (MOE_BFREE) {
            if (gt == 0)
              scal[10] = atomicAdd(CB + 3, CAP);
            group_sync(3, 96);
            q0 = scal[10];
            if (q0 >= np_all)
              break;
          }
          const int nr = min(CAP, (MOE_BFREE ? np_all : pe) - q0);
          const int tl0 = MOE_BFREE ? tile : 0;
          if constexpr (MOE_GBULK) {
            const u32 grow = smem_addr(&aq_full[2]);
            if (gt == 0)
              mbar_arrive_tx(grow, (u32)nr * 8192u);
            if (gt < nr)
              bulk_g2s(smem_addr(stages + (1 + gt / RPS) * STAGE + WB + SB +
                                 (gt % RPS) * 8192),
                       P.x + (size_t)pair_tok[q0 + gt] * 4096, 8192, grow,
                       policy_evict_first());
            mbar_wait(grow, gph);
            gph ^= 1u;
          } else {
            for (int i = gt; i < nr * 512; i += 96) {
              const int r = i >> 9, ch = i & 511;
              const u32 dst = smem_addr(stages + (1 + r / RPS) * STAGE + WB +
                                        SB + (r % RPS) * 8192 + ch * 16);
              const u16 *src = P.x + (size_t)pair_tok[q0 + r] * 4096 + ch * 8;
              // clang-format off
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src)
                         : "memory");
              // clang-format on
            }
            // clang-format off
          asm volatile("cp.async.commit_group;" ::: "memory");
          asm volatile("cp.async.wait_group 0;" ::: "memory");
            // clang-format on
            group_sync(3, 96);
          }
          for (int r = 0; r < nr; ++r) {
            const int p = q0 + r;
            while (tile + 1 < ntiles && tiles[tile + 1].y <= p)
              ++tile;
            const int ri = p - tiles[tile].y;
            const bool wg = (tiles[tile].z + 7) / 8 >= WGMIN;
            const unsigned char *srow =
                stages + (1 + r / RPS) * STAGE + WB + SB + (r % RPS) * 8192;
            for (int ch = gt; ch < 512; ch += 96) {
              if (wg) {
                u32 v[4];
#pragma unroll
                for (int e2 = 0; e2 < 4; ++e2)
                  v[e2] = *reinterpret_cast<const u32 *>(
                      srow + wg_col(ch, ri, e2) * 2);
                u16 *dtile = P.xs + (size_t)tile * 16 * T * XP / 2;
                *reinterpret_cast<uint4 *>(
                    dtile + ((size_t)(ch >> 3) * T + ri) * 64 + (ch & 7) * 8) =
                    make_uint4(v[0], v[1], v[2], v[3]);
              } else {
                unsigned char *dst = reinterpret_cast<unsigned char *>(P.xs) +
                                     ((size_t)tile * 16 * T + ri) * XP;
                const int st = ch / (KST / 8), w = ch - st * (KST / 8);
                uint4 vv = *reinterpret_cast<const uint4 *>(srow + ch * 16);

                *reinterpret_cast<uint4 *>(dst + (size_t)st * T * XP + w * 16) =
                    vv;
              }
            }
          }
          if constexpr (MOE_BFREE) {
            const int zp0 = max(q0, scal[5]), zp1 = q0 + nr;
            if (zp0 < zp1) {
              float4 *yz =
                  reinterpret_cast<float4 *>(P.ypart + (size_t)zp0 * 4096);
              for (int i = gt; i < (zp1 - zp0) * 1024; i += 96)
                yz[i] = make_float4(0.f, 0.f, 0.f, 0.f);
            }
          }
          if constexpr (MOE_GBULK)
            fence_async_smem();
          group_sync(3, 96);
          if constexpr (MOE_BFREE) {
            if (gt == 0) {
              for (int tl_c = tl0, p = q0; p < q0 + nr;) {
                while (tl_c + 1 < ntiles && tiles[tl_c + 1].y <= p)
                  ++tl_c;
                const int pe_tl = min(q0 + nr, tiles[tl_c].y + tiles[tl_c].z);
                red_release_add(&cnt_g[tl_c], pe_tl - p);
                p = pe_tl;
              }
            }
          }
        }
        if constexpr (!MOE_BFREE) {
          zero_split_rows(P.ypart, scal[5], scal[3], gt, 96);
          group_sync(3, 96);
        }

        fence_async_smem();
        if constexpr (!MOE_BFREE) {
          if (gt == 0)
            red_release_add(CB + 3, 1);
        }
      }
    }
    if constexpr (MOE_BFREE) {
      if (scal[3] > 0)
        group_sync(14, 128);
    }
    if (warp >= 10) {
      const int et = tid - 320;
      // Apply the global scale to down rows [tlo, min(thi, f.n)). Full-K
      // rounds to BF16 in yh. Split-K adds to the FP32 ypart slice.
      auto rows2 = [&](const StageInfo &f, const float *src, int tlo, int thi) {
        const float gsc = gsm[32 + f.e];
        const int o0 = et + tlo * (RB / 4), o1 = min(thi, f.n) * (RB / 4);
        if (f.tile < tsplit) {
          for (int o = o0; o < o1; o += 64) {
            const int tok = o / (RB / 4), r4 = o - tok * (RB / 4);
            const float4 v = scaled4(
                *reinterpret_cast<const float4 *>(src + tok * SP + 4 * r4),
                gsc);
            st_bf4(P.yh + (size_t)(f.p0 + tok) * 4096 + f.rb * RB + 4 * r4, v);
          }
        } else
          for (int o = o0; o < o1; o += 64) {
            const int tok = o / (RB / 4), r4 = o - tok * (RB / 4);
            const float4 v = scaled4(
                *reinterpret_cast<const float4 *>(src + tok * SP + 4 * r4),
                gsc);
            if (MOE_BFREE || split_k_setup_seen(CB + 3, split_k_setup_ready))
              red_add4(P.ypart + (size_t)(f.p0 + tok) * 4096 + f.rb * RB +
                           4 * r4,
                       v);
          }
      };
      // Write BF16 SwiGLU for valid gate/up rows in [tlo, thi) to P.inter,
      // using the B operand layout for wgmma tiles.
      auto rows1 = [&](const StageInfo &f, const float *src, int tlo, int thi) {
        const int nn = f.n, ntl = (nn + 7) >> 3;
        const float gsc = gsm[f.e];
        auto ld2 = [&](int tok, int row) {
          return swiglu_pair(src + tok * SP + row, gsc);
        };
        if (ntl >= WGMIN) {
          u16 *dt = P.inter + (size_t)f.tile * 16 * T * XP / 2;
          const int len = min(thi, nn) - tlo;
          const int pc = et & 7;
          for (int o = et; o < len * (RB / 16); o += 64) {
            const int rest = o >> 3, c64l = rest >= len ? 1 : 0,
                      tok = tlo + rest - (c64l ? len : 0);
            const int lc = pc ^ (tok & 7);
            u32 h[4];
#pragma unroll
            for (int e2 = 0; e2 < 4; ++e2) {
              const int il = 64 * c64l + 16 * e2 + 4 * (lc >> 1) + 2 * (lc & 1);
              h[e2] = ld2(tok, 16 * (il >> 3) + (il & 7));
            }
            const int c64g = (RB / 128) * f.rb + c64l;
            *reinterpret_cast<uint4 *>(dt + ((size_t)c64g * T + tok) * 64 +
                                       pc * 8) =
                make_uint4(h[0], h[1], h[2], h[3]);
          }
        } else {
          const int te = min(thi, nn);
          for (int o = et + tlo * (RB / 16); o < te * (RB / 16); o += 64) {
            const int tok = o / (RB / 16), j8 = o - tok * (RB / 16);
            u32 h[4];
#pragma unroll
            for (int q = 0; q < 4; ++q)
              h[q] = ld2(tok, 16 * j8 + 2 * q);
            const int ig = (RB / 2) * f.rb + 8 * j8;
            *reinterpret_cast<uint4 *>(
                reinterpret_cast<unsigned char *>(P.inter) +
                (((size_t)f.tile * 16 + ig / KST) * T + tok) * XP +
                (ig % KST) * 2) = make_uint4(h[0], h[1], h[2], h[3]);
          }
        }
      };
      auto rows = [&](const StageInfo &f, const float *src, int tlo, int thi) {
        if (f.phase == 1)
          rows1(f, src, tlo, thi);
        else
          rows2(f, src, tlo, thi);
      };
      auto release_epi_stage = [&](int sl) {
        fence_async_smem();
        __syncwarp();
        if constexpr (NBC)
          nb_arrive(MOE_WPN_NBID + sl, 96);
        else if (lane == 0)
          mbar_arrive_n(smem_addr(&bars[NS + sl]), 4);
      };
      int q_sig = 0;
      u32 tmc_ph = 0u;
      for (int qe = 0;; ++qe) {
        mbar_sleep(smem_addr(&aq_full[qe % NS]), (qe / NS) & 1);
        const int sl = aq_slot[qe % NS];
        const int j = q_sig % NSIG;
        if (sl >= 0) {
          const StageInfo f = info[sl];
          if constexpr (MOE_WPA_BUFB > 0) {
            unsigned char *const wbuf = stages + NS * STAGE;
            const float *const stg = reinterpret_cast<const float *>(
                stages + sl * STAGE + (ITX && f.n <= 16 ? ITXOFF : 0) +
                (IT2X && f.n <= 8 ? IT2XOFF : 0));

            int nn = f.n;
            const int nb = min(nn, (int)((MOE_WPA_BUFB - 16) / (SP * 4)));
            const u32 bytes = (u32)(nb * (SP * 4));
            const u32 cb = smem_addr(wbuf + MOE_WPA_BUFB - 16);
            group_sync(MOE_WPA_EB, 64);
            [[maybe_unused]] float *gscr =
                reinterpret_cast<float *>(const_cast<u32 *>(P.w2h)) +
                (size_t)blockIdx.x * (MOE_WPA_GSCR / 4);
            for (u32 o = 16u * (u32)et; o < bytes; o += 16u * 64u)
              *reinterpret_cast<uint4 *>(wbuf + o) =
                  *reinterpret_cast<const uint4 *>(
                      reinterpret_cast<const unsigned char *>(stg) + o);
            fence_async_smem();
            group_sync(MOE_WPA_EB, 64);
            if (et == 0) {
              mbar_arrive(cb);
              if (MOE_TMGV && nn > nb) {
                for (int t0 = nb; t0 < nn; t0 += nb) {
                  const u32 cbytes = (u32)(min(nb, nn - t0) * (SP * 4));
                  // clang-format off
                  asm volatile(
                      "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(
                          gscr + (size_t)(t0 - nb) * SP),
                      "r"(smem_addr(stg + t0 * SP)), "r"(cbytes)
                      : "memory");
                  // clang-format on
                }
                asm volatile("cp.async.bulk.commit_group;" ::: "memory");
                asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
              }
            }
            if constexpr (MOE_TMGV) {
              if (nn > nb)
                group_sync(MOE_WPA_EB, 64);
            } else {
              if (nn > nb)
                rows(f, stg, nb, 1 << 20);
            }
            mbar_wait(cb, tmc_ph);
            tmc_ph ^= 1u;
            release_epi_stage(sl);
            const float *cpy = reinterpret_cast<const float *>(wbuf);
            rows(f, cpy, 0, nb);
            if constexpr (MOE_TMGV)
              if (nn > nb) {
                if (et == 0)
                  asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
                for (int t0 = nb; t0 < nn; t0 += nb) {
                  const u32 cbytes = (u32)(min(nb, nn - t0) * (SP * 4));
                  group_sync(MOE_WPA_EB, 64);
                  if (et == 0) {
                    mbar_arrive_tx(cb, cbytes);
                    // clang-format off
                    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::"
                                 "bytes [%0], [%1], %2, [%3];" ::"r"(smem_addr(wbuf)),
                                 "l"(gscr + (size_t)(t0 - nb) * SP), "r"(cbytes), "r"(cb)
                                 : "memory");
                    // clang-format on
                  }
                  mbar_sleep(cb, tmc_ph);
                  tmc_ph ^= 1u;
                  rows(f, cpy - (size_t)t0 * SP, t0, t0 + nb);
                }
              }
          } else {
            rows(f, reinterpret_cast<const float *>(stages + sl * STAGE), 0,
                 f.n);
            release_epi_stage(sl);
          }
          if (et == 0) {
            mbar_sleep(smem_addr(&sfree[j]), ((q_sig / NSIG) & 1) ^ 1);
            sinfo[j] = make_int2(
                f.phase, f.phase == 1 ? f.tile * 16 + f.rb * RB / 512 : f.tile);
          }
        } else if (et == 0) {
          mbar_sleep(smem_addr(&sfree[j]), ((q_sig / NSIG) & 1) ^ 1);
          sinfo[j] = make_int2(-1, 0);
        }
        __syncwarp();
        if (lane == 0)
          mbar_arrive_n(smem_addr(&epi[j]), 4);
        ++q_sig;
        if (sl < 0)
          break;
      }
      return;
    }
    if (warp == 8) {
      // The 96-row class favors L2 reuse of weights. Other classes stream them.
      const u64 pol_w = NT >= 12 ? policy_evict_last() : policy_evict_first();
      const u64 pol_x = policy_evict_last();
      const u32 stage0 = smem_addr(stages), bars0 = smem_addr(bars);
      int it = 0;
      int item = 0;
      bool gathered = false;
      int gtile = -1;

      if constexpr (MOE_BFREE) {
        int first = 0;
        if (total > 0)
          first = claim_item(lane, head);
        item = __shfl_sync(0xffffffffu, first, 0);
      } else {
        item = blockIdx.x;
      }
      int nb_le = -1000;
      // The last reader releases the slot for refill.
      auto slot_free = [&](int s, u32 ph, bool by_epilogue) {
        if constexpr (NBC) {
          if (it >= NS)
            nb_sync(MOE_WPN_NBID + s, by_epilogue ? 96 : 288);
        } else if (lane == 0) {
          mbar_sleep(smem_addr(&bars[NS + s]), ph ^ 1);
        }
      };
      if constexpr (WARM) {
        if (item < total) {
          int ph2, tl2, rb2, ks2, kss2;
          decode_item2(item, ntiles, tsplit, NRB1, NRB2, KSX, ph2, tl2, rb2,
                       ks2, kss2);
          if (lane == 0) {
            int4 *fi = reinterpret_cast<int4 *>(&info[0]);
            fi[0] = make_int4(-2, 1, tl2, 0);
            fi[1] = make_int4(0, 0, 1, tiles[tl2].z);
            fi[2] = make_int4(0, 0, 0, 0);
            mbar_arrive(smem_addr(&bars[0]));
          }
          __syncwarp();
          it = 1;
        }
      }
      for (;;) {
        if (item >= total) {
          const int s = it % NS;
          const u32 ph = (it / NS) & 1;
          slot_free(s, ph, it - NS == nb_le);
          if (lane == 0) {
            info[s].item = -1;
            mbar_arrive(smem_addr(&bars[s]));
          }
          break;
        }
        int next;

        if constexpr (!MOE_L2_CLDV)
          next = claim_item(lane, head);
        int phase, tile, rb, ks, kss;
        decode_item2(item, ntiles, tsplit, NRB1, NRB2, KSX, phase, tile, rb, ks,
                     kss);
        const int nst = phase == 1 ? ST1 : (kss == KSX ? 16 / KSX : 16);

        int ccl =
            MOE_L2_CLDV && nst >= MOE_L2_CLMIN ? nst - 1 - (MOE_L2_CLD) : 0;
        if constexpr (MOE_L2_CLDV) {
          if (ccl <= 0) {
            next = claim_item(lane, head);
            ccl = 1 << 20;
          }
        }
        const int4 tl = tiles[tile];
        const int e = tl.x, p0 = tl.y, n = tl.z;
        const int nrg_tot = phase == 1 ? 512 : 256;
        const unsigned char *wsrc = reinterpret_cast<const unsigned char *>(
            phase == 1 ? P.w13 + (size_t)e * (8192 * 512)
                       : P.w2 + (size_t)e * (4096 * 512));
        const unsigned char *ssrc = phase == 1
                                        ? P.s13 + (size_t)e * (8192 * SRG)
                                        : P.s2 + (size_t)e * (4096 * SRG);
        const int kc_item = phase == 1 ? 0 : ks * (kss == KSX ? 16 / KSX : 16);

        const u16 *xrow0 = nullptr;
        u32 rmask = 0;

        const int pkw = lane >> 1;
        const bool pscl = lane & 1;

        const int crb = rb * RGS;
        const unsigned char *csrc =
            pscl ? ssrc + ((size_t)(kc_item + pkw) * nrg_tot + crb) * SRG
                 : wsrc + ((size_t)(kc_item + pkw) * nrg_tot + crb) * 2048;
        typename wpn_cond<LEANC, u32, size_t>::type cstep =
            (typename wpn_cond<LEANC, u32, size_t>::type)nrg_tot *
            (pscl ? SRG : 2048);
        u32 cdst = pscl ? WB + pkw * RGS * SRG : pkw * RGS * 2048;
        u32 cbytes = pscl ? RGS * SRG : RGS * 2048;

        const unsigned char *xreg = reinterpret_cast<const unsigned char *>(
                                        phase == 2 ? P.inter : P.xs) +
                                    (size_t)tile * 16 * T * XP;
#define LX0 2
        u32 ltx = 0;
        int lnl = 0;
        u32 lrdy = 0;
        const bool wgl = (n + 7) / 8 >= WGMIN;
        if constexpr (LEANC) {
          lnl = LX0 + (wgl ? 4 : 1);
          ltx = WB + SB + (wgl ? 4 * ((n + 7) & ~7) * 128 : n * XP);
          if (lane >= LX0) {
            const int c = (lane - LX0) & 3;
            if (wgl) {
              csrc = xreg + ((size_t)(kc_item * 4 + c) * T) * 128;
              cstep = 4 * T * 128;
              cdst = WB + SB + c * T * 128;
              cbytes = ((n + 7) & ~7) * 128;
            } else {
              csrc = xreg + (size_t)kc_item * T * XP;
              cstep = T * XP;
              cdst = WB + SB;
              cbytes = n * XP;
            }
          }
        }

        // Consumers and the epilogue share this stage record.
        auto post_info = [&](int s, int st) {
          int4 *fi = reinterpret_cast<int4 *>(&info[s]);
          fi[0] = make_int4(item, phase, tile, rb);
          fi[1] = make_int4(ks, st, st == nst - 1, n);
          fi[2] = make_int4(p0, e, 0, 0);
        };
        const bool xdir = MOE_XDIRV && item == (int)blockIdx.x && phase == 1 &&
                          (n + 7) / 8 < WGMIN;
        if (xdir) {
          if (lane == 0)
            mbar_sleep(smem_addr(plr), 0);
          __syncwarp();
          if (lane < n)
            xrow0 = P.x + (size_t)pair_tok[p0 + lane] * 4096;
        }
        if constexpr (LEANC)
          lrdy = phase == 1 && (MOE_BFREE ? gtile == tile : gathered) && !xdir
                     ? 0xffffffffu
                     : 0u;
        int st_first = 0;
        if (MOE_FSTV && xdir) {
          st_first = NS;
          it += NS;
          csrc += NS * cstep;
        }
        for (int st = st_first; st < nst; ++st, ++it) {
          if constexpr (MOE_L2_CLDV) {
            if (st >= ccl) {
              next = claim_item(lane, head);
              ccl = 1 << 20;
            }
          }
          u32 nb_was = 0;
          if constexpr (NBC) {
            static_assert(ST1 >= NS && 16 / KSX >= NS,
                          "LEAN: items of >= NS stages");
            nb_was = it - NS == nb_le;
            if (st == nst - 1)
              nb_le = it;
          }
          const int s = it % NS;
          const u32 ph = (it / NS) & 1;
          unsigned char *sbase = stages + s * STAGE;
          const u32 full = bars0 + s * 8;
          const int kc0 = kc_item + st;
          if constexpr (LEANC) {
            if ((lrdy >> kc0) & 1) {
              slot_free(s, ph, nb_was);
              if (lane == 0) {
                if (st == 0 || st == nst - 1)
                  post_info(s, st);
                mbar_arrive_tx(full, ltx);
              }
              __syncwarp();
              if (lane < LX0)
                bulk_g2s(stage0 + s * STAGE + cdst, csrc, cbytes, full, pol_w);
              else if (lane < lnl)
                bulk_g2s(stage0 + s * STAGE + cdst, csrc, cbytes, full, pol_x);
              csrc += cstep;
              continue;
            }
          }
          slot_free(s, ph, nb_was);
          if (lane == 0) {
            post_info(s, st);
            mbar_arrive_tx(
                full, WB + SB +
                          (wgl ? 4 * ((n + 7) & ~7) * 128
                               : (phase == 2 || !xdir ? n * XP : n * KST * 2)));
          }
          __syncwarp();
          if (lane < 2)
            bulk_g2s(stage0 + s * STAGE + cdst, csrc, cbytes, full, pol_w);
          csrc += cstep;
          if (phase == 2) {
            const u32 need = 1u << kc0;
            if ((rmask & need) != need) {
              const bool ok =
                  lane < 16 &&
                  ld_acquire(&cnt1[tile * 16 + lane]) >= MOE_WP32_DEPN;
              rmask = __ballot_sync(0xffffffffu, ok);
              if constexpr (LEANC)
                lrdy = rmask;
              if (lane == 0)
                fence_async_global();
            }
            if (lane == 0 && (rmask & need) != need) {
              while (ld_acquire(&cnt1[tile * 16 + kc0]) < MOE_WP32_DEPN) {
              }
              fence_async_global();
            }
            __syncwarp();
          }
          if (xdir) {
            if (xrow0)
              bulk_g2s(smem_addr(sbase + WB + SB + lane * XP),
                       xrow0 + kc0 * 256, KST * 2, full, pol_x);
          } else {
            if (phase == 1 && (MOE_BFREE ? gtile != tile : !gathered)) {
              if (lane == 0) {
                while ((MOE_BFREE ? ld_acquire(&cnt_g[tile])
                                  : ld_acquire(CB + 3)) <
                       (MOE_BFREE ? n : (int)gridDim.x)) {
                }
                fence_async_global();
              }
              __syncwarp();
              gathered = true;
              if constexpr (MOE_BFREE)
                gtile = tile;
              if constexpr (LEANC)
                lrdy = 0xffffffffu;
            }
            if (wgl) {
              if (lane < 4)
                bulk_g2s(smem_addr(sbase + WB + SB + lane * T * 128),
                         xreg + ((size_t)(kc0 * 4 + lane) * T) * 128,
                         ((n + 7) & ~7) * 128, full, pol_x);
            } else if (lane == 0) {
              bulk_g2s(smem_addr(sbase + WB + SB), xreg + (size_t)kc0 * T * XP,
                       n * XP, full, pol_x);
            }
          }
        }
        if constexpr (MOE_L2_CLDV) {
          if (ccl < (1 << 20))
            next = claim_item(lane, head);
        }
        item = (MOE_BFREE ? 0 : (int)gridDim.x) +
               __shfl_sync(0xffffffffu, next, 0);
      }
      return;
    }

    if (warp == 9) {
      if constexpr (MOE_XRELV) {
        if (lane == 0) {
          mbar_sleep(smem_addr(rdy), 0);
          red_release_add(CB + 3, 1);
        }
      }
      if (lane == 0) {
        for (int q = 0;; ++q) {
          const int j = q % NSIG;
          mbar_sleep<200>(smem_addr(&epi[j]), (q / NSIG) & 1);
          const int2 si = sinfo[j];
          mbar_arrive(smem_addr(&sfree[j]));
          if (si.x < 0)
            break;

          red_release_add(si.x == 1 ? &cnt1[si.y] : &cnt2[si.y], 1);
        }
      }
      return;
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 216;" ::: "memory");

  const int rw = warp; // Each warp's two 16-row groups start at 2 * rw.
  int q_epi = 0;
  const int g = lane >> 2, tig = lane & 3;
#define MOE_WOFF (rw * 2 * 2048 + lane * 16)
#define MOE_SOFF (WB + rw * 2 * SRG + lane * 8)
#define MOE_XOFF (WB + SB + g * XP + tig * 32)
  float acc[2][NT][4];
  zero_acc<NT>(acc);
  auto release_stage = [&](int s) {
    if constexpr (NBC)
      nb_arrive(MOE_WPN_NBID + s, 288);
    else if (lane == 0)
      mbar_arrive(smem_addr(&bars[NS + s]));
  };

  int it = 0;
  for (;;) {
    int s = it % NS;
    u32 ph = (it / NS) & 1;
    mbar_wait(smem_addr(&bars[s]), ph);
    const StageInfo f = info[s];
    const bool warm = WARM && f.item == -2;
    if (f.item < 0 && !warm) {
      __syncwarp();
      if (warp == 0 && lane == 0)
        aq_slot[q_epi % NS] = -1;
      if (lane == 0)
        mbar_arrive(smem_addr(&aq_full[q_epi % NS]));
      break;
    }

    const int ntl = (f.n + 7) >> 3;

    const int nst =
        warm ? 1 : (f.phase == 1 ? ST1 : (f.tile >= tsplit ? 16 / KSX : 16));

    auto next_stage = [&] {
      release_stage(s);
      if (++s == NS) {
        s = 0;
        ph ^= 1;
      }
      mbar_wait(smem_addr(&bars[s]), ph);
    };
// For G eight-token groups, pass G for mma.sync or 100 + G for wgmma.
#define MOE_RUN_ITEM(K)                                                        \
  for (int st = 0; st < nst; ++st) {                                           \
    if (st > 0)                                                                \
      next_stage();                                                            \
    const unsigned char *sbase = stages + s * STAGE;                           \
    const unsigned char *wbase = sbase + MOE_WOFF;                             \
    const unsigned char *sclb = sbase + MOE_SOFF;                              \
    if constexpr ((K) >= 100) {                                                \
      stage_compute_wg<NT, (K) - 100>(acc, wbase, sclb,                        \
                                      smem_addr(sbase + WB + SB), T);          \
    } else {                                                                   \
      stage_compute<NT, (K)>(acc, wbase, sclb, sbase + MOE_XOFF, XP);          \
    }                                                                          \
    fence_async_smem();                                                        \
    __syncwarp();                                                              \
  }
    if (ntl >= WGMIN) {
      switch (ntl) {
      case 2:
        break;
      case 3:
        MOE_RUN_ITEM(103)
        break;
      case 4:
        MOE_RUN_ITEM(104)
        break;
      case 5:
        if constexpr (NT >= 5) {
          MOE_RUN_ITEM(105)
        }
        break;
      case 6:
        if constexpr (NT >= 6) {
          MOE_RUN_ITEM(106)
        }
        break;
      case 7:
        if constexpr (NT >= 7) {
          MOE_RUN_ITEM(107)
        }
        break;
      case 8:
        if constexpr (NT >= 8) {
          MOE_RUN_ITEM(108)
        }
        break;
      default:
        if constexpr (NT >= 12) {
          MOE_RUN_ITEM(112)
        }
        break;
      }
    } else {
      switch (ntl) {
      case 1:
        MOE_RUN_ITEM(1) break;
      case 2:
        MOE_RUN_ITEM(2) break;
      }
    }
#undef MOE_RUN_ITEM
    it += nst;

    if (warm) {
      // With no warm-up epilogue, release the slot after its last read.
      zero_acc<NT>(acc);
      __syncwarp();
      release_stage(s);
      continue;
    }
    {
      static_assert(T * SP * 4 <= STAGE,
                    "epilogue staging must fit in one stage slot");
      const bool itxs = ITX && ntl <= 2;
      const bool it2xs = IT2X && ntl == 1;
      float *stg = reinterpret_cast<float *>(
          stages + s * STAGE + (itxs ? ITXOFF : 0) + (it2xs ? IT2XOFF : 0));
      if (!(itxs || it2xs))
        consumer_sync();
      auto stage_groups = [&](int b0, int b1) {
#pragma unroll
        for (int b = 0; b < NT; ++b)
          if (b >= b0 && b < b1 && b < ntl)
#pragma unroll
            for (int a = 0; a < 2; ++a)
#pragma unroll
              for (int c = 0; c < 4; ++c)
                stg[(b * 8 + 2 * tig + (c & 1)) * SP + 16 * (2 * rw + a) + g +
                    8 * (c >> 1)] = acc[a][b][c];
      };
      // Up to XG groups fit past live input rows. Larger tiles need a barrier.
      constexpr int XG = ITX ? 2 : (IT2X ? 1 : 0);
      stage_groups(0, XG);
      if (!(itxs || it2xs))
        stage_groups(XG, NT);
      fence_async_smem();
      __syncwarp();
      if (warp == 0 && lane == 0)
        aq_slot[q_epi % NS] = s;
      if (lane == 0)
        mbar_arrive(smem_addr(&aq_full[q_epi % NS]));
      ++q_epi;
    }
    zero_acc<NT>(acc);
  }

  // CB[4] assigns tokens to combine.
  {
    float *rbuf = reinterpret_cast<float *>(stages + (NS - 1) * STAGE +
                                            (T * SP * 4 + 127) / 128 * 128);
    static_assert((T * SP * 4 + 127) / 128 * 128 + 256 <= STAGE,
                  "combine scratch past the staging bytes");

#define MOE_END_ROV (MW <= 1)
    float4 w4s[4];
#pragma unroll
    for (int k = 0; k < 4; ++k)
      w4s[k] = *reinterpret_cast<const float4 *>(P.nw1 + (tid + 256 * k) * 4);

    if (tid == 0)
      scal[8] = atomicAdd(CB + 4, 1);
    consumer_sync();
    int ci = scal[8];
    consumer_sync();
    for (int epar = 0; ci < M; epar ^= 1) {
      const int t = ci;
      int np, pl = 0, tlq = -1;
      float wq = 0.f;
      {
        const int e = lane < 8 ? (int)lid[t * 8 + lane] : -1;
        const u32 vm = __ballot_sync(0xffffffffu, e >= 0);
        np = __popc(vm);
        int pv = 0, tv = -1;
        float wv = 0.f;
        if (e >= 0) {
          const u32 word = bm[e * MW + (t >> 5)];
          const int pr =
              wpre[e * MW + (t >> 5)] + __popc(word & ((1u << (t & 31)) - 1u));
          pv = off[e] + pr;
          wv = P.topk_w[t * 8 + lane];
          tv = ftile[e] + pr / T;
        }
        const int src = lane < np ? (int)__fns(vm, 0, lane + 1) : 0;
        pl = __shfl_sync(0xffffffffu, pv, src);
        wq = __shfl_sync(0xffffffffu, wv, src);
        tlq = __shfl_sync(0xffffffffu, tv, src);
        if (lane >= np)
          tlq = -1;
      }
      if (!MOE_END_ROV && warp == 0 && tlq >= 0) {
        const int want = NRB2 * (tlq >= tsplit ? KSX : 1);
        while (ld_relaxed(&cnt2[tlq]) < want) {
        }
        (void)ld_acquire(&cnt2[tlq]);
      }
      if constexpr (!MOE_END_ROV)
        consumer_sync();
      int next_ci = M;
      if (!MOE_END_ROV && tid == 0)
        next_ci = atomicAdd(CB + 4, 1);
      float accv[16];
#pragma unroll
      for (int k = 0; k < 16; ++k)
        accv[k] = 0.f;
      // Each live qv lane supplies a BF16 down row for full K or an FP32
      // red.add sum for split K. Apply the norm weight before RMSNorm and the
      // top-k weight after. rnd alternates rbuf halves for the per-warp sums of
      // squares.
      auto add_pairs = [&](const int (&qv)[2], const bool (&live)[2], int rnd) {
        float v[2][16];
        float ss[2];
#pragma unroll
        for (int gq = 0; gq < 2; ++gq) {
          ss[gq] = 0.f;
          const int p = __shfl_sync(0xffffffffu, pl, qv[gq]);
          const bool whole_k = p < psplit;
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const int n = (tid + 256 * k) * 4;
            float4 y = make_float4(0.f, 0.f, 0.f, 0.f);
            if (live[gq] && whole_k)
              y = ld_bf4(P.yh + (size_t)p * 4096 + n);
            if (live[gq] && !whole_k) {
              const float4 u = __ldcg(reinterpret_cast<const float4 *>(
                  P.ypart + (size_t)p * 4096 + n));
              y.x += u.x;
              y.y += u.y;
              y.z += u.z;
              y.w += u.w;
            }
            const float4 w = MOE_END_ROV
                                 ? *reinterpret_cast<const float4 *>(P.nw1 + n)
                                 : w4s[k];
            v[gq][4 * k + 0] = y.x * w.x;
            v[gq][4 * k + 1] = y.y * w.y;
            v[gq][4 * k + 2] = y.z * w.z;
            v[gq][4 * k + 3] = y.w * w.w;
            ss[gq] += v[gq][4 * k] * v[gq][4 * k] +
                      v[gq][4 * k + 1] * v[gq][4 * k + 1] +
                      v[gq][4 * k + 2] * v[gq][4 * k + 2] +
                      v[gq][4 * k + 3] * v[gq][4 * k + 3];
          }
        }
#pragma unroll
        for (int s2 = 16; s2 > 0; s2 >>= 1)
#pragma unroll
          for (int gq = 0; gq < 2; ++gq)
            ss[gq] += __shfl_xor_sync(0xffffffffu, ss[gq], s2);
        if (lane == 0)
#pragma unroll
          for (int gq = 0; gq < 2; ++gq)
            rbuf[(rnd & 1) * 32 + gq * 8 + warp] = ss[gq];
        consumer_sync();
#pragma unroll
        for (int gq = 0; gq < 2; ++gq) {
          if (live[gq]) {
            float tot = 0.f;
#pragma unroll
            for (int w = 0; w < 8; ++w)
              tot += rbuf[(rnd & 1) * 32 + gq * 8 + w];
            const float gw = __shfl_sync(0xffffffffu, wq, qv[gq]);
            float r = rsqrtf(tot * (1.f / 4096.f) + 1e-8f) * gw;
#pragma unroll
            for (int k = 0; k < 16; ++k)
              accv[k] += r * v[gq][k];
          }
        }
      };

      if constexpr (MOE_END_ROV) {
        u32 left = (1u << np) - 1u;
        int rnd = 0;
        if (np == 0 && tid == 0)
          next_ci = atomicAdd(CB + 4, 1);
        for (;;) {
          if (warp == 0) {
            const bool mine = ((left >> lane) & 1u) != 0u;
            const int want = NRB2 * (tlq >= tsplit ? KSX : 1);
            const int *pa = &cnt2[tlq];
            u32 rm;
            do {
              rm = __ballot_sync(0xffffffffu, mine && ld_relaxed(pa) >= want);
            } while (rm == 0u && left != 0u);
            if (((rm >> lane) & 1u) != 0u)
              (void)ld_acquire(pa);
            if (lane == 0)
              scal[15] = (int)rm;
          }
          consumer_sync();
          u32 rmask = (u32)scal[15];
          left &= ~rmask;
          if (left == 0u && rmask != 0u && tid == 0)
            next_ci = atomicAdd(CB + 4, 1);
          u32 mq = rmask;
          while (mq != 0u) {
            int qv[2];
            qv[0] = __ffs(mq) - 1;
            mq &= mq - 1u;
            qv[1] = mq != 0u ? __ffs(mq) - 1 : -1;
            if (mq != 0u)
              mq &= mq - 1u;
            add_pairs({qv[0] >= 0 ? qv[0] : 0, qv[1] >= 0 ? qv[1] : 0},
                      {qv[0] >= 0, qv[1] >= 0}, rnd);
            ++rnd;
          }
          if (left == 0u)
            break;
        }
      } else {
        for (int q0 = 0, rnd = 0; q0 < np; q0 += 2, ++rnd)
          add_pairs({q0 & 31, (q0 + 1) & 31}, {q0 < np, q0 + 1 < np}, rnd);
      }
#pragma unroll
      for (int k = 0; k < 4; ++k)
        st_bf4(P.out + (size_t)t * 4096 + (tid + 256 * k) * 4,
               make_float4(accv[4 * k], accv[4 * k + 1], accv[4 * k + 2],
                           accv[4 * k + 3]));
      if (tid == 0)
        scal[12 + epar] = next_ci;
      consumer_sync();
      ci = scal[12 + epar];
    }
  }

  // Peers can poll the counters until the last CTA arrives.
  if (tid == 0) {
    int prev;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;"
                 : "=r"(prev)
                 : "l"(P.ctr + 2)
                 : "memory");
    scal[9] = prev == (int)gridDim.x - 1;
  }
  consumer_sync();
  if (scal[9]) {
    for (int i = tid; i < ntiles * 16; i += 256)
      cnt1[i] = 0;
    for (int i = tid; i < ntiles; i += 256) {
      cnt2[i] = 0;
      if constexpr (MOE_BFREE)
        cnt_g[i] = 0;
    }
    if (tid < 6)
      P.ctr[tid] = 0;
  }
}

// The last template argument counts 32-token routing mask words per expert.
extern "C" __global__ void __launch_bounds__(384, 1) __cluster_dims__(1, 1, 1)
    moe_medium(Params p) {
  moe_body<8, 4, 1, 4, 1>(p);
}
extern "C" __global__ void __launch_bounds__(384, 1) __cluster_dims__(1, 1, 1)
    moe_large(Params p) {
  moe_body<8, 8, 1, 3, 4>(p);
}
extern "C" __global__ void __launch_bounds__(384, 1) __cluster_dims__(1, 1, 1)
    moe_xlarge(Params p) {
  moe_body<8, 8, 1, 3, 8>(p);
}

extern "C" __global__ void __launch_bounds__(384, 1) __cluster_dims__(1, 1, 1)
    moe_repair_512(Params p) {
  moe_body<8, 8, 1, 3, 16>(p);
}
extern "C" __global__ void __launch_bounds__(384, 1) __cluster_dims__(1, 1, 1)
    moe_repair_1024(Params p) {
  moe_body<8, 8, 1, 2, 32>(p);
}

extern "C" __global__ void __launch_bounds__(384, 1) __cluster_dims__(1, 1, 1)
    moe_wide_2048(Params p) {
  moe_body<8, 12, 1, 2, 64>(p);
}
