namespace MS3_NS {
constexpr int BK = 64, THREADS = 384, HELPERS = 96;
template <int BN, int MB, bool BF>
struct Smem {
  static constexpr int HF = MB * 64, BM = 2 * HF, STAGES = BF ? 3 : BN >= 256 ? 4 : 5;
  static constexpr int A_BYTES = BN * BK * 2, W_BYTES = BF ? BM * BK * 2 : BM * BK / 2, S_BYTES = BF ? 0 : BM * BK / 16;
  // 1024 B aligned for the 128B swizzle
  static constexpr int TX = A_BYTES + W_BYTES + S_BYTES, STAGE = (TX + 1023) / 1024 * 1024, PIPE = STAGE * STAGES;
  static constexpr int OUT_STRIDE = BM + 8, TOTAL = PIPE + BN * OUT_STRIDE * 2 + 1024;
};
struct Params {
  __nv_bfloat16* C;
  const uint16_t* Wg;
  const int32_t *sorted_ids, *expert_ids, *tiles;
  int N, K, num_valid, fuse_silu, narrow, ebase;
  const uint16_t* Wg2;
  const int32_t* bsrc;
  const int64_t* push;
  int push_ts;
};
SGL_DEVICE __nv_bfloat16* push_row(const int64_t* push, int ts, int sid, int n) {
  const int tok = sid >> 3, r = tok / ts;
  return reinterpret_cast<__nv_bfloat16*>(push[r]) + ((size_t)(tok - r * ts) * 8 + (sid & 7)) * n;
}
SGL_DEVICE void bulk_wait_end(const Params& p) {
  asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
  if (p.push) asm volatile("fence.proxy.async.global;\nfence.acq_rel.sys;\n" ::: "memory");
}
struct RowTile {
  int row0, rows, expert;
};
SGL_DEVICE RowTile row_tile(const Params& p, int i) {
  const int b = p.tiles[1 + 2 * i], f = p.tiles[2 + 2 * i];
  return {b * 64, p.narrow ? f * 32 : f * 64, p.expert_ids[b]};
}
constexpr int ALIGN_THREADS = 1024, ALIGN_MAX_E = 64;
constexpr int EP_W = 8, EP_E = 32, EP_G = EP_W * EP_E, EP_SLOTS = 2, EP_MOVES = 8, EP_PULL_CTAS = 16;
struct EpPlan {
  uint16_t gs[2][EP_SLOTS];
  int32_t map[EP_G];
  int32_t lo[EP_E + EP_SLOTS], hi[EP_E + EP_SLOTS];
  int32_t src[EP_SLOTS][2];
};
struct SlotIds {
  const int32_t* p;
  int ld;
  const int32_t* nr;
  SGL_DEVICE int rows() const { return nr ? *nr : 0x7fffffff; }
  SGL_DEVICE int at(int i, int rows) const { return i / 8 < rows ? p[(size_t)(i / 8) * ld + i % 8] : -1; }
};
SGL_DEVICE int slot_local(int g, const int32_t* map) { return map == nullptr || g < 0 ? g : map[g]; }
__global__ void __launch_bounds__(ALIGN_THREADS) align_count_kernel(SlotIds ids, int32_t* counts, int n, int chunk) {
  __shared__ int cnt[EP_G];
  for (int e = threadIdx.x; e < EP_G; e += blockDim.x) cnt[e] = 0;
  __syncthreads();
  const int lo = blockIdx.x * chunk, hi = min(n, lo + chunk), lane = threadIdx.x % 32, rows = ids.rows();
  for (int i = lo + threadIdx.x; i - lane < hi; i += blockDim.x) {
    const int g = i < hi ? ids.at(i, rows) : -1;
    const unsigned m = __match_any_sync(0xffffffffu, g);
    if (g >= 0 && g < EP_G && lane == __ffs(m) - 1) atomicAdd(&cnt[g], __popc(m));
  }
  __syncthreads();
  for (int e = threadIdx.x; e < EP_G; e += blockDim.x) counts[blockIdx.x * EP_G + e] = cnt[e];
}
__global__ void __launch_bounds__(ALIGN_THREADS)
    align_scatter_kernel(SlotIds ids, const int32_t* map, int32_t* local, int E_own, const int32_t* counts,
                         int32_t* sorted_ids, int32_t* expert_ids, int32_t* num_post_pad, int32_t* wide, int32_t* narrow,
                         int n, int chunk, int E_tot, EpPlan* ep, int32_t* twl, int cold, int32_t* scores) {
  __shared__ int base[ALIGN_MAX_E], run[ALIGN_MAX_E], total[ALIGN_MAX_E], keep[ALIGN_MAX_E];
  __shared__ int wcnt[ALIGN_THREADS / 32][ALIGN_MAX_E];
  const int tid = threadIdx.x, lane = tid % 32, wid = tid / 32, G = gridDim.x;
  if (tid < E_tot) run[tid] = keep[tid] = 0;
  __syncthreads();
  const int lg = tid < EP_G ? (map ? map[tid] : tid) : -1;
  if (lg >= 0 && lg < E_tot) {
    int t = 0, before = 0;
    for (int c = 0; c < G; c++) {
      const int v = counts[c * EP_G + tid];
      before += c < (int)blockIdx.x ? v : 0;
      t += v;
    }
    atomicAdd(&run[lg], before);
    atomicAdd(&keep[lg], t);
  }
  __syncthreads();
  if (tid < E_tot && ep) keep[tid] = max(0, min(keep[tid], ep->hi[tid]) - ep->lo[tid]);
  __syncthreads();
  if (wid == 0) {
    const int e = 2 * lane, a0 = e < E_tot ? (keep[e] + 63) & ~63 : 0, a1 = e + 1 < E_tot ? (keep[e + 1] + 63) & ~63 : 0;
    const int x = sglang::device::warp::inclusive_sum(a0 + a1, threadIdx.x % 32);
    base[e] = x - a0 - a1, base[e + 1] = x - a1;
    if (blockIdx.x == 0 && lane == 31) num_post_pad[0] = x;
  }
  __syncthreads();
  if (blockIdx.x == 0) {
    __shared__ int sc[9][ALIGN_MAX_E], tot[9];
    for (int e = wid; e < E_tot; e += ALIGN_THREADS / 32) {
      const int rows = (keep[e] + 63) & ~63;
      for (int r = keep[e] + lane; r < rows; r += 32) sorted_ids[base[e] + r] = n;
      for (int b = lane; b < rows / 64; b += 32) expert_ids[base[e] / 64 + b] = e;
    }
    const int k = tid < E_tot ? keep[tid] : 0, nb = (k + 63) / 64, r = (nb + 3) % 4 + 1;
    const bool tw = twl && tid < E_own && k <= cold, nar = r <= 2 && tid < E_own;
    const int f = nar ? (min(r * 64, k - (nb - r) * 64) + 31) / 32 : r, q = nar ? 8 - f : 4 - f;
    if (tid < 9 * ALIGN_MAX_E) (&sc[0][0])[tid] = 0;
    __syncthreads();
    if (tid < E_tot && nb) {
      if (tw) sc[8][tid] = nb;
      else sc[0][tid] = nb / 4, sc[q][tid] += q > 0;
    }
    __syncthreads();
    if (wid < 9) {
      const int a0 = sc[wid][2 * lane], a1 = sc[wid][2 * lane + 1];
      const int x = sglang::device::warp::inclusive_sum(a0 + a1, threadIdx.x % 32);
      sc[wid][2 * lane] = x - a0 - a1, sc[wid][2 * lane + 1] = x - a1;
      if (lane == 31) tot[wid] = x;
    }
    __syncthreads();
    if (tid < E_tot) {
      const int b0 = base[tid] / 64, *o = &sc[0][tid];
      for (int j = 0; j < nb && tw; j++) twl[2 * E_tot + 1 + o[8 * ALIGN_MAX_E] + j] = tid << 16 | j * 64;
      for (int t = 0; t < nb / 4 && !tw; t++) wide[1 + 2 * (*o + t)] = b0 + 4 * t, wide[2 + 2 * (*o + t)] = 4;
      int pos = o[q * ALIGN_MAX_E];
      for (int c = nar ? 4 : 0; c < q; c++) pos += tot[c];
      if (nb && !tw && q) (nar ? narrow : wide)[1 + 2 * pos] = b0 + nb - r, (nar ? narrow : wide)[2 + 2 * pos] = f;
      if (twl) twl[tid] = base[tid], twl[E_tot + tid] = base[tid] + k;
    }
    if (tid == 0) {
      wide[0] = tot[0] + tot[1] + tot[2] + tot[3], narrow[0] = tot[4] + tot[5] + tot[6] + tot[7];
      if (twl) twl[2 * E_tot] = tot[8];
    }
  }
  const int lo = blockIdx.x * chunk, hi = min(n, lo + chunk), rows = ids.rows();
  for (int i0 = lo; i0 < hi; i0 += blockDim.x) {
    for (int k = tid; k < (ALIGN_THREADS / 32) * E_tot; k += blockDim.x)
      (&wcnt[0][0])[(k / E_tot) * ALIGN_MAX_E + k % E_tot] = 0;
    __syncthreads();
    const int i = i0 + tid, l = i < hi ? slot_local(ids.at(i, rows), map) : -1;
    const bool live = l >= 0 && l < E_tot;
    if (i < hi) local[i] = l < E_own ? l : -1;
    if (i < hi && scores) scores[i] = ids.p[(size_t)(i / 8) * ids.ld + 8 + i % 8];
    const unsigned grp = __match_any_sync(0xffffffffu, live ? l : -1);
    const int rank = __popc(grp & ((1u << lane) - 1u));
    if (live && rank == 0) wcnt[wid][l] = __popc(grp);
    __syncthreads();
    if (tid < E_tot) {
      int acc = 0;
      for (int w = 0; w < ALIGN_THREADS / 32; w++) {
        const int v = wcnt[w][tid];
        wcnt[w][tid] = acc;
        acc += v;
      }
      total[tid] = acc;
    }
    __syncthreads();
    if (live) {
      const int occ = run[l] + wcnt[wid][l] + rank;
      const int olo = ep ? ep->lo[l] : 0, ohi = ep ? ep->hi[l] : n;
      if (occ >= olo && occ < ohi) sorted_ids[base[l] + occ - olo] = i;
    }
    __syncthreads();
    if (tid < E_tot) run[tid] += total[tid];
    __syncthreads();
  }
}
template <int BN, int MB, bool BF>
__global__ void __launch_bounds__(THREADS, 1)
    moe_w4a16_kernel(const __grid_constant__ CUtensorMap amap, const __grid_constant__ CUtensorMap wmap,
                     const __grid_constant__ CUtensorMap smap, const __grid_constant__ CUtensorMap wmap2,
                     const __grid_constant__ CUtensorMap smap2, const Params p) {
  using S = Smem<BN, MB, BF>;
  constexpr int STAGES = S::STAGES, BM = S::BM, HF = S::HF;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(smem + S::PIPE);
  // out0: consumers' tile in `out`; out0 + 8: helpers have read `out`
  __shared__ __align__(8) uint64_t bars[2 * STAGES + 2];
  const uint32_t full0 = smem_u32(bars), empty0 = full0 + 8 * STAGES, out0 = empty0 + 8 * STAGES;
  const int tid = threadIdx.x, wg = tid / 128, n_tiles_feat = p.N / BM, kg_total = p.K / 16, KT = p.K / BK;
  const int items = p.tiles[0] * n_tiles_feat;
  static_assert(EP_SLOTS == 2, "two slots");
  const int G = gridDim.x - (p.bsrc && (p.bsrc[0] >= 0 || p.bsrc[2] >= 0) ? EP_PULL_CTAS : 0), B = blockIdx.x;
  if (B >= G) return;
  auto snake = [&](int r) { return r * G + (r & 1 ? G - 1 - B : B); };
  if (tid == 0) {
    for (int s = 0; s < STAGES; s++) {
      mbar_init(full0 + 8 * s, 1);
      mbar_init(empty0 + 8 * s, 256);
    }
    mbar_init(out0, 256);
    mbar_init(out0 + 8, HELPERS);
    cutlass::arch::fence_barrier_init();
  }
  __syncthreads();
  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (tid >= 128 - HELPERS) {  // epilogue helpers, under the next mainloop
      const int ht = tid - (128 - HELPERS);
      int n = 0;
      for (int rnd = 0, item = snake(0); item < items; item = snake(++rnd)) {
        const RowTile rt = row_tile(p, item / n_tiles_feat);
        const int ft = item % n_tiles_feat;
        if (rt.expert < 0) continue;
        mbar_wait(out0, n & 1);
        if (p.fuse_silu) {
          for (int c = ht; c < rt.rows * (HF / 8); c += HELPERS) {
            uint4* o = reinterpret_cast<uint4*>(out + (c / (HF / 8)) * S::OUT_STRIDE + (c % (HF / 8)) * 8);
            uint4 a = o[0];
            const uint4 b = o[HF / 8];
            __nv_bfloat16* av = reinterpret_cast<__nv_bfloat16*>(&a);
            const __nv_bfloat16* bv = reinterpret_cast<const __nv_bfloat16*>(&b);
#pragma unroll
            for (int k = 0; k < 8; k++) av[k] = silu_mul(av[k], bv[k]);
            o[0] = a;
          }
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          bar_sync(2, HELPERS);
        }
        for (int r = ht; r < rt.rows; r += HELPERS) {
          const int j = rt.row0 + r, sid = p.sorted_ids[j];
          if (sid < p.num_valid) {
            __nv_bfloat16* dst = p.fuse_silu ? p.C + (size_t)j * (p.N / 2) + ft * HF
                                 : (p.push ? push_row(p.push, p.push_ts, sid, p.N)
                                           : p.C + (size_t)sid * p.N) + ft * BM;
            asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;\n" ::"l"(dst),
                         "r"(smem_u32(out + r * S::OUT_STRIDE)), "r"(p.fuse_silu ? HF * 2 : BM * 2) : "memory");
          }
        }
        asm volatile("cp.async.bulk.commit_group;\ncp.async.bulk.wait_group.read 0;\n" ::: "memory");
        mbar_arrive(out0 + 8);
        ++n;
      }
      bulk_wait_end(p);
      return;
    }
    if (tid != 0) return;
    int it = 0;
    for (int rnd = 0, item = snake(0); item < items; item = snake(++rnd)) {
      const RowTile rt = row_tile(p, item / n_tiles_feat);
      const int ft = item % n_tiles_feat, expert = rt.expert;
      if (expert < 0) continue;
      for (int kt = 0; kt < KT; kt++, it++) {
        const int slot = it % STAGES;
        const uint32_t bar = full0 + 8 * slot;
        if (it >= STAGES) mbar_wait(empty0 + 8 * slot, ((it / STAGES) - 1) & 1);
        uint8_t* st = smem + slot * S::STAGE;
        mbar_arrive_expect_tx(bar, S::TX);
        tma_load(smem_u32(st), &amap, bar, kt * BK, rt.row0);
        const bool bor = expert >= p.ebase;
        const int le = bor ? expert - p.ebase : expert, krow = le * kg_total + kt * 4;
        const CUtensorMap *wm = bor ? &wmap2 : &wmap, *sm = bor ? &smap2 : &smap;
#pragma unroll
        for (int h = 0; h < 2; h++) {
          const int fbase = p.fuse_silu ? h * (p.N / 2) + ft * HF : ft * BM + h * HF;
          uint8_t* w = st + S::A_BYTES + h * (S::W_BYTES / 2);
          if constexpr (BF) {
            tma_load(smem_u32(w), wm, bar, kt * BK, le * p.N + fbase);
          } else {
            tma_load(smem_u32(w), wm, bar, fbase, krow);
            tma_load(smem_u32(st + S::A_BYTES + S::W_BYTES + h * (S::S_BYTES / 2)), sm, bar, fbase, krow);
          }
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
  const int lt = tid - 128, cw = lt / 128, warp = (lt / 32) % 4, lane = lt % 32, g = lane / 4, t = lane % 4;
  int it = 0, n = 0;
  for (int rnd = 0, item = snake(0); item < items; item = snake(++rnd)) {
    const RowTile rt = row_tile(p, item / n_tiles_feat);
    const int expert = rt.expert;
    if (expert < 0) continue;
    float acc[MB][BN / 2];
    for_frag<1, MB, BN / 2>([&](int, int mb, int i) {
      acc[mb][i] = 0.f;
      cute::warpgroup_fence_operand(acc[mb][i]);
    });
    int prev_slot = -1;
    auto mainloop = [&](auto ns_c) {
    constexpr int NS = decltype(ns_c)::value;
    constexpr int NB = MB == 2 ? 2 : 4;
    uint32_t afrag[NB][MB][4];
    for (int kt = 0; kt < KT; kt++, it++) {
      const int slot = it % STAGES;
      mbar_wait(full0 + 8 * slot, (it / STAGES) & 1);
      const uint8_t* st = smem + slot * S::STAGE;
      const uint32_t a_addr = smem_u32(st);
      const int* wsm = reinterpret_cast<const int*>(st + S::A_BYTES);
      const uint8_t* ssm = st + S::A_BYTES + S::W_BYTES;
      int qv[4][MB];
      nv_bfloat162 sc[4 * MB];
      uint32_t own[MB];
#pragma unroll
      for (int j = 0; j < MB; j++) {
        const int p = t + 4 * j, kk = p / MB, mb = p % MB;
        const int* sq = reinterpret_cast<const int*>(ssm + cw * (4 * HF) + kk * HF + mb * 64 + g * 8);
        own[j] = e4m3_scales_bf16x2(warp & 1 ? sq[warp >> 1] : sq[warp >> 1] << 8);
      }
#pragma unroll
      for (int kk = 0; kk < 4; kk++)
#pragma unroll
        for (int mb = 0; mb < MB; mb++)
          qv[kk][mb] = wsm[cw * (4 * MB * 128) + kk * (MB * 128) + mb * 128 + lane * 4 + warp];
#pragma unroll
      for (int p = 0; p < 4 * MB; p++) {
        const uint32_t v = __shfl_sync(0xffffffffu, own[p >> 2], (lane & ~3) | (p & 3));
        sc[p] = ldv<nv_bfloat162>(&v);
      }
#pragma unroll
      for (int kk = 0; kk < 4; kk++) {
        uint32_t (*af)[4] = afrag[kk % NB];
#pragma unroll
        for (int mb = 0; mb < MB; mb++) {
          if constexpr (BF) {
            const int row = cw * HF + mb * 64 + warp * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
            const uint32_t ad = smem_u32(wsm) + row * 128 + (((kk * 2 + (lane >> 4)) ^ (row & 7)) << 4);
            ldsm_x4(af[mb], ad);
            continue;
          }
          dequant_fp4_word(qv[kk][mb], af[mb], sc[kk * MB + mb]);
        }
        const uint64_t desc = gmma_desc(a_addr + kk * 32);
        cute::warpgroup_arrive();
#pragma unroll
        for (int mb = 0; mb < MB; mb++)
          wgmma_rs<BN / 4 * NS>(acc[mb], af[mb], desc, (kt | kk) != 0, std::make_index_sequence<BN / 8 * NS>{});
        cute::warpgroup_commit_batch();
        cute::warpgroup_wait<NB / 2>();
        if (kk == 1 && prev_slot >= 0) mbar_arrive(empty0 + 8 * prev_slot);
      }
      prev_slot = slot;
    }
    };
    switch (rt.rows / (BN / 4)) {
      case 4: mainloop(cute::Int<4>{}); break;
      case 3: mainloop(cute::Int<3>{}); break;
      case 2: mainloop(cute::Int<2>{}); break;
      default: mainloop(cute::Int<1>{}); break;
    }
    cute::warpgroup_wait<0>();
    for_frag<1, MB, BN / 2>([&](int, int mb, int i) { cute::warpgroup_fence_operand(acc[mb][i]); });
    mbar_arrive(empty0 + 8 * prev_slot);
    const uint16_t graw = BF ? 0x3F80 : expert >= p.ebase ? p.Wg2[expert - p.ebase] : p.Wg[expert];
    const nv_bfloat162 gsc = __bfloat162bfloat162(ldv<__nv_bfloat16>(&graw));
    if (n > 0) mbar_wait(out0 + 8, (n - 1) & 1);
    // [token][feature] tile: stmatrix.trans stores 2 x 8 tokens x the warp's 16 features
#pragma unroll
    for (int mb = 0; mb < MB; mb++) {
      const uint32_t o0 = smem_u32(out + ((lane >> 4) * 8 + (lane & 7)) * S::OUT_STRIDE + cw * HF + mb * 64 + warp * 16 +
                                   ((lane >> 3) & 1) * 8);
#pragma unroll
      for (int i = 0; i < BN / 8; i += 2) {
        uint32_t v[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const float* a = &acc[mb][4 * (i + j / 2) + 2 * (j & 1)];
          v[j] = ldv<uint32_t>(&static_cast<const nv_bfloat162&>(__hmul2(__floats2bfloat162_rn(a[0], a[1]), gsc)));
        }
        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(
                         o0 + i * 8 * S::OUT_STRIDE * 2), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]) : "memory");
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // deep_gemm's cutlass copy lacks the clobber
    mbar_arrive(out0);
    ++n;
  }
}
SGL_DEVICE void copy16(int4* dst, const int4* src, int64_t i, int64_t n, int64_t stride) {
  for (; i < n; i += 8 * stride) {
    int4 v[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) v[u] = i + u * stride < n ? src[i + u * stride] : int4{};
#pragma unroll
    for (int u = 0; u < 8; ++u)
      if (i + u * stride < n) dst[i + u * stride] = v[u];
  }
}
// xs row j = x row sorted_ids[j] / 8; padding rows unwritten (row-local GEMM, their outputs never stored)
__global__ void gather_rows_kernel(const __nv_bfloat16* x, __nv_bfloat16* xs, const int32_t* sorted_ids,
                                   const int32_t* num_post_pad, int K, int num_valid) {
  const int end = num_post_pad[0], warps = gridDim.x * (blockDim.x / 32);
  for (int j = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; j < end; j += warps) {
    const int sid = sorted_ids[j];
    if (sid < num_valid)
      copy16(reinterpret_cast<int4*>(xs + (size_t)j * K), reinterpret_cast<const int4*>(x + (size_t)(sid / 8) * K),
             threadIdx.x % 32, K / 8, 32);
  }
}
// Greedy row moves from the busiest rank to the idlest one with a free slot. A rank's load is in row units: each
// active expert costs its rows plus `arow` (its weight stream); a move costs the receiver `arow + pull` more.
__global__ void __launch_bounds__(EP_G) ep_plan_kernel(const int32_t* hist, int G, int rank, int min_move, int pull,
                                                        int arow, const uint16_t* g13, const uint16_t* g2, EpPlan* P) {
  __shared__ int cnt[EP_G], moved[EP_G], mv[EP_MOVES][4], nmv;
  const int t = threadIdx.x;
  int c = 0;
#pragma unroll 8
  for (int b = 0; b < G; b++) c += hist[b * EP_G + t];
  cnt[t] = c;
  moved[t] = 0;
  __syncthreads();
  if (t < 32) {
    int load = 0, taken = 0, k = 0;
    for (int x = 0; t < EP_W && x < EP_E; x++) load += cnt[t * EP_E + x] > 0 ? cnt[t * EP_E + x] + arow : 0;
    for (; k < EP_MOVES; k++) {
      const int hk = __reduce_max_sync(~0u, t < EP_W ? load << 3 | (EP_W - 1 - t) : -1);
      const int h = EP_W - 1 - (hk & 7), lk = __reduce_min_sync(~0u, t < EP_W && t != h && taken < EP_SLOTS ?
                                                                      load << 3 | t : 0x7fffffff);
      const int ek = __reduce_max_sync(~0u, moved[h * EP_E + t] ? -1 : cnt[h * EP_E + t] << 5 | (31 - t));
      if (lk == 0x7fffffff || ek < 0) break;
      const int l = lk & 7, e = h * EP_E + 31 - (ek & 31);
      const int m = min(ek >> 5, ((hk >> 3) - (lk >> 3) - arow - pull) / 2) / 64 * 64;
      if (m < min_move) break;
      if (t == 0) mv[k][0] = e, mv[k][1] = h, mv[k][2] = l, mv[k][3] = (ek >> 5) - m, moved[e] = 1;
      if (t == h) load -= m + (m == ek >> 5 ? arow : 0);
      if (t == l) load += m + arow + pull, taken++;
      __syncwarp();
    }
    if (t == 0) nmv = k;
  }
  P->map[t] = t / EP_E == rank ? t % EP_E : -1;
  if (t < EP_E + EP_SLOTS) P->lo[t] = 0, P->hi[t] = t < EP_E ? 1 << 30 : 0;
  if (t < EP_SLOTS) P->src[t][0] = -1;
  __syncthreads();
  for (int k = 0, j = 0; t == 0 && k < nmv; k++) {
    const int e = mv[k][0], h = mv[k][1];
    if (h == rank) P->hi[e % EP_E] = mv[k][3];
    if (mv[k][2] != rank) continue;
    P->map[e] = EP_E + j, P->lo[EP_E + j] = mv[k][3], P->hi[EP_E + j] = cnt[e];
    P->src[j][0] = h, P->src[j][1] = e % EP_E, P->gs[0][j] = g13[e], P->gs[1][j++] = g2[e];
  }
}
struct EpSrc {
  const int4* p[EP_W][4];
  int4* dst[4];
  int64_t n[4];
};
__global__ void __launch_bounds__(512) ep_pull_kernel(const EpPlan* P, const __grid_constant__ EpSrc s, int q0, int q1) {
  const int j = blockIdx.x % EP_SLOTS, h = P->src[j][0], e = P->src[j][1];
  if (h < 0) return;
  const int64_t stride = (int64_t)(gridDim.x / EP_SLOTS) * blockDim.x;
  for (int q = q0; q < q1; q++) {
    copy16(s.dst[q] + j * s.n[q], s.p[h][q] + e * s.n[q], (blockIdx.x / EP_SLOTS) * (int64_t)blockDim.x + threadIdx.x,
           s.n[q], stride);
  }
}
inline void make_map(CUtensorMap* map, CUtensorMapDataType dt, int esize, const void* base, uint64_t rows, uint64_t cols,
                     int box_cols, int box_rows, bool swz = false) {
  tmap(map, dt, 2, base, {cols, rows}, {cols * esize}, {cuuint32_t(box_cols), cuuint32_t(box_rows)}, swz);
}
inline void make_bf16_map(CUtensorMap* map, const void* base, uint64_t rows, int K, int box_rows) {
  make_map(map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, base, rows, K, 64, box_rows, true);
}
}
#include <cstring>
using namespace MS3_NS;
inline cudaStream_t ms3_stream(const TensorView& t) { return sglang::host::LaunchKernel::resolve_device(t.device()); }
// BF16 [E * N, K], or FP4 [E * K / 16, N] int64 words plus uint8 scales
inline void make_wmaps(CUtensorMap* w, CUtensorMap* s, bool bf, TensorView q, TensorView sc, int N, int K, int hf) {
  if (bf) return make_bf16_map(w, q.data_ptr(), q.size(0) * N, K, hf);
  const uint64_t krows = q.size(0) * (K / 16);
  make_map(w, CU_TENSOR_MAP_DATA_TYPE_INT64, 8, q.data_ptr(), krows, N, hf, 4);
  make_map(s, CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, sc.data_ptr(), krows, N, hf, 4);
}
template <int BN, int MB, bool BF>
void launch(TensorView A, TensorView Wq, TensorView Ws, TensorView Wq2, TensorView Ws2, const Params& p, int grid,
            cudaStream_t stream) {
  using S = Smem<BN, MB, BF>;
  static const int once = (set_dyn_smem(moe_w4a16_kernel<BN, MB, BF>, S::TOTAL), 0);
  CUtensorMap amap, wmap, smap, wmap2, smap2;
  make_bf16_map(&amap, A.data_ptr(), (int)A.size(0), p.K, BN);
  make_wmaps(&wmap, &smap, BF, Wq, Ws, p.N, p.K, S::HF);
  make_wmaps(&wmap2, &smap2, BF, Wq2, Ws2, p.N, p.K, S::HF);
  if (BF) smap = smap2 = wmap;
  moe_w4a16_kernel<BN, MB, BF><<<grid, THREADS, S::TOTAL, stream>>>(amap, wmap, smap, wmap2, smap2, p);
}
inline void ms3_moe_gather(TensorView x, TensorView xs, TensorView sorted_ids, TensorView num_post_pad,
                           int64_t num_valid, int64_t grid) {
  gather_rows_kernel<<<int(grid), 256, 0, ms3_stream(x)>>>(
      dp<const __nv_bfloat16>(x), dp<__nv_bfloat16>(xs), dp<const int32_t>(sorted_ids), dp<const int32_t>(num_post_pad),
      int(x.size(1)), int(num_valid));
}
inline SlotIds ms3_slot_ids(TensorView ids, int64_t nr) {
  return {dp<const int32_t>(ids), (int)ids.size(1), reinterpret_cast<const int32_t*>(nr)};
}
inline void ms3_moe_align_count(TensorView ids, int64_t nr, TensorView counts) {
  const int n = (int)ids.size(0) * 8, G = (int)(counts.numel() / EP_G);
  align_count_kernel<<<G, ALIGN_THREADS, 0, ms3_stream(ids)>>>(ms3_slot_ids(ids, nr), dp<int32_t>(counts), n,
                                                               (n + G - 1) / G);
}
inline void ms3_moe_align_scatter(TensorView ids, int64_t nr, TensorView expert_map, int64_t mapped, TensorView local,
                                  TensorView counts, TensorView sorted_ids, TensorView expert_ids,
                                  TensorView num_post_pad, TensorView wide, TensorView narrow, int64_t E_tot,
                                  int64_t ep, int64_t twl, int64_t cold, int64_t scores) {
  const int n = (int)ids.size(0) * 8, G = (int)(counts.numel() / EP_G);
  auto* P = reinterpret_cast<EpPlan*>(ep);
  const int32_t* map = P ? P->map : mapped ? nullptr : dp<const int32_t>(expert_map);
  align_scatter_kernel<<<G, ALIGN_THREADS, 0, ms3_stream(ids)>>>(
      ms3_slot_ids(ids, nr), map, dp<int32_t>(local), P ? EP_E : int(E_tot), dp<const int32_t>(counts),
      dp<int32_t>(sorted_ids), dp<int32_t>(expert_ids), dp<int32_t>(num_post_pad), dp<int32_t>(wide),
      dp<int32_t>(narrow), n, (n + G - 1) / G, int(E_tot), P, reinterpret_cast<int32_t*>(twl), int(cold),
      reinterpret_cast<int32_t*>(scores));
}
inline void ms3_moe_w4a16_var(TensorView A, TensorView C, TensorView Wq, TensorView Ws, TensorView Wg,
                                 TensorView Wq2, TensorView Ws2, TensorView Wg2, TensorView sorted_ids,
                                 TensorView expert_ids, TensorView tiles, int64_t N, int64_t num_valid, int64_t grid,
                                 int64_t fuse_silu, int64_t narrow, int64_t ebase, int64_t bf16, int64_t bplan,
                                 int64_t push, int64_t push_ts) {
  const Params p{dp<__nv_bfloat16>(C), dp<const uint16_t>(Wg), dp<const int32_t>(sorted_ids),
                 dp<const int32_t>(expert_ids), dp<const int32_t>(tiles), int(N), (int)A.size(1), int(num_valid),
                 int(fuse_silu), int(narrow), int(ebase), dp<const uint16_t>(Wg2),
                 bplan ? reinterpret_cast<const EpPlan*>(bplan)->src[0] : nullptr,
                 reinterpret_cast<const int64_t*>(push), int(push_ts)};
  sglang::host::RuntimeCheck(!push || (!fuse_silu && push_ts > 0 && N % 8 == 0), "push: down rows, tokens per rank");
  (bf16 ? narrow ? launch<128, 2, true> : launch<256, 1, true> : narrow ? launch<128, 2, false> : launch<256, 1, false>)(
      A, Wq, Ws, Wq2, Ws2, p, int(grid), ms3_stream(A));
}
inline void ms3_moe_check_maps(TensorView A, TensorView Wq, TensorView Ws, int64_t N, int64_t kind) {
  CUtensorMap m;
  const int K = (int)A.size(1);
  make_bf16_map(&m, A.data_ptr(), (int)A.size(0), K, 256);
  for (int hf = 64; hf <= 128; hf += 64) make_wmaps(&m, &m, kind, Wq, Ws, int(N), K, hf);
}
inline void ms3_ep_plan(TensorView counts, int64_t rank, int64_t min_move, int64_t pull, int64_t arow, TensorView g13,
                        TensorView g2, TensorView plan) {
  static_assert(sizeof(EpPlan) <= 2048 && offsetof(EpPlan, gs) == 0 && offsetof(EpPlan, src) == 1304,
                "plan buffer size and the offsets the Python side uses");
  ep_plan_kernel<<<1, EP_G, 0, ms3_stream(counts)>>>(dp<const int32_t>(counts), (int)(counts.numel() / EP_G),
                                                    int(rank), int(min_move), int(pull), int(arow), dp<const uint16_t>(g13),
                                                    dp<const uint16_t>(g2), dp<EpPlan>(plan));
}
inline void ms3_ep_pull(TensorView plan, TensorView src, TensorView s0, TensorView s1, TensorView s2, TensorView s3,
                        int64_t q0, int64_t q1) {
  EpSrc e;
  const int64_t* a = dp<const int64_t>(src);
  TensorView* d[4] = {&s0, &s1, &s2, &s3};
  for (int q = 0; q < 4; q++) {
    for (int w = 0; w < EP_W; w++) e.p[w][q] = reinterpret_cast<const int4*>(a[4 * w + q]);
    e.dst[q] = dp<int4>(*d[q]);
    e.n[q] = d[q]->numel() * (d[q]->dtype().bits / 8) / EP_SLOTS / 16;
  }
  ep_pull_kernel<<<EP_PULL_CTAS, 512, 0, ms3_stream(plan)>>>(dp<const EpPlan>(plan), e, int(q0), int(q1));
}
