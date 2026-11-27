// One CTA's work on one key range of one (request, KV pair): q / k / v preparation, the FP8 cache write, the
// pipelined QK^T / softmax / PV loop and the merge into the split workspace.
// Portions derived from Apache-2.0 licensed submissions, notices retained:
//   alygg77/okc-muse-spark-kernels kernels/muse_decode_layer.py (commit 6cae49a), submitted by alygg77 under the
//   Apache License 2.0 with this notice retained; patched by team keell0renz;
//   keell0renz/muse-open-kernel-challenge kernels/muse_decode_layer.py (commit 8e30e1b), Apache-2.0;
//   Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e), licensed under the
//   Apache License 2.0.

#pragma once

#include "common.cuh"

namespace {

template <int L, bool FLAT, int ROLE, int MODE = 0>
__device__ __forceinline__ bool segment(
    const Params& p,
    Smem<L, FLAT>& S,
    const int b_,
    const int pair_,
    const bool first,
    const int start_,
    const int end_,
    const int seq_,
    const int n_keys_,
    const int copy_,
    const int chunk_,
    const int tb_ = 0,
    const int seq_real_ = 0,
    const bool skip_init_ = false) {
  // (returns false only in the OKC_SPEC builds, when the speculated length missed: nothing global was written yet and
  // the caller re-runs the segment with the real length)
  // per-segment values as lane-0 broadcasts (OKC_UARGS): provably warp-uniform, so ptxas keeps the address math
  // derived from them in uniform registers (they come from shared memory or per-CTA math, uniform but unproven)
#define UNI(x) __shfl_sync(0xffffffffu, (x), 0)
  const int b = UNI(b_), pair = UNI(pair_), start = UNI(start_), end = UNI(end_), seq = UNI(seq_);
  const int n_keys = UNI(n_keys_), copy = UNI(copy_), chunk = UNI(chunk_), tb = UNI(tb_);
#undef UNI
  // tb: tiles this CTA's pipeline has already run (flat producer mode: the stage ring and its mbarrier phases
  // continue across segments, so the producer runs ahead into the next segment instead of draining)
  // MODE: the per-request (non-flat) kernel is built once per launch mode, so each build carries only its own
  // epilogue (once-per-launch code runs from a cold instruction cache): 1 plain split-KV, 2 clusters,
  // 3 cooperative; 0 = decided at run time (flat kernels)
  // OKC_ONE: MODE | 4 = a build for grids whose every split holds at most one tile (the host checks): the tile loop,
  // the in-loop copies and the first-tile tests fold at compile time (scout's once-path census, s1 / vs1)
  constexpr bool ONE = !FLAT && (MODE & 4) != 0;
  const bool M_CL = !FLAT && ((MODE & 3) == 0 ? p.cs > 1 : (MODE & 3) == 2);
  const bool M_COOP = (MODE & 3) == 0 ? p.coop != 0 : (MODE & 3) == 3;
  constexpr int NT = Cfg<L, FLAT>::NT;
  constexpr int STAGES = Cfg<L, FLAT>::STAGES;
  constexpr bool CONT = FLAT && Cfg<L, FLAT>::WS && OKC_CONT;
  // flat q_len 8 with FP8 PV: the producer warps (idle most of the time) build each tile's V^T for the PV wgmma
  constexpr bool PTR = (L == 8) && FLAT && Cfg<L, FLAT>::WS && OKC_PTR && PV8ON && OKC_PV8FLAT && OKC_QSS && !OKC_CONT;
  constexpr int IDX_SLOTS = 2 * STAGES;
  constexpr bool WS = Cfg<L, FLAT>::WS;
  // (OKC_UWARP: the warp index as a lane-0 broadcast, so ptxas can prove it warp-uniform and keep the addresses
  // derived from it (KV head, descriptors, buffers) in uniform registers; CUTLASS's canonical_warp_idx_sync idiom)
  const int tid = threadIdx.x, lane = tid & 31, warp = OKC_UWARP ? __shfl_sync(0xffffffffu, tid >> 5, 0) : tid >> 5;
  const int g = lane >> 2, tig = lane & 3;
  const int split = first ? 0 : 1;
  const int pairs = p.Hkv >> 1;
  const int bp = b * pairs + pair;
  const int ntiles = ONE ? 1 : (end - start + TILE - 1) / TILE;  // (ONE: a CTA without keys returned earlier)

  if constexpr (WS) {
    constexpr int NP = Cfg<L, FLAT>::NP;
    constexpr int PR = NP / 8;      // rows per producer pass
    constexpr int PK = TILE / PR;   // passes per tile
    if (!CONT && !skip_init_) {     // (OKC_EARLYBAR: the first segment's barriers were set up at kernel start)
      if (ROLE == 2 && tid == 0) {  // fresh phases for this segment (the previous one ended with every stage consumed)
        for (int st = 0; st < STAGES; ++st) {
          mbar_init_n(&S.full[st], NP);
          mbar_init_n(
              &S.empty[st],
              Cfg<L, FLAT>::F2 ? 8 : (OKC_XP_ARRALL ? NT : NT / 32));  // F2: one warpgroup per head takes each tile
        }
        if constexpr (PTR) {
          for (int k = 0; k < 2; ++k) {
            mbar_init_n(&S.vtf[k], NP);
            mbar_init_n(&S.vte[k], NT / 32);
          }
          mbar_init_n(&S.qdone, NT / 32);
        }
        mbar_fence_init();
      }
      __syncthreads();
    }
    if constexpr (ROLE == 1) {
      // ---- producer threads: 16-byte chunk (q & 7) of rows (q >> 3) + PR*k; the cache rows of every tile,
      // zeros past the range; the block's own new keys are patched in by the consumers
      const int q = tid - NT;
      if (q == 0) FPRO_STAMP(42);
      const int ch = q & 7, r0 = q >> 3;
      const int* ptr = p.page_table + (ix_t)b * p.max_pages;
      const int cache_end = min(end, seq);
      int pg[PK];
      static_assert(PR % 8 == 0, "PFAST: the swizzle chunk is the same for all of a thread's rows");
      const bool pfast = OKC_OFF32 && p.off32 && p.lp == 0;
      const uint32_t pcol = (uint32_t)(pair * 128 + ch * 16);
      const uint32_t pso = r0 * ROWB + ((ch ^ (r0 & 7)) << 4);
      // OKC_TMAPG: page indices by TMA (q_len 1 flat only: f16 -2.4%, f32 -1.7%; the q_len 8 flat kernel lost ~0.7%)
      constexpr bool TMAPG_ON = OKC_TMAPG && (L == 1 || OKC_TMAPG8);
      // page indices by TMA: one 64-entry box per tile, PD tiles ahead, PS slots, producer barrier per tile
      constexpr int PS = 4, PD = 3;
      int pgb = 0;  // OKC_PGCONT: fills issued by earlier segments (slot / phase base)
      if constexpr (TMAPG_ON) {
        if constexpr (OKC_PGCONT) {
          pgb = S.pgc;
        } else {
          if (q == 0) {
            for (int st = 0; st < PS; ++st)
              mbar_init_n(&S.pbar[st], 1);
            mbar_fence_init();
          }
          asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
        }
      }
      // the 16-byte aligned window holding the tile's page indices; reads stay inside the table's allocation
      // (CUDA allocations are 256-byte aligned and sized in larger multiples than 16 bytes)
      const long long pt_total = (long long)p.B * p.max_pages;
      const long long pt_lim = (pt_total + 3) & ~3LL;
      auto fetch_pages = [&](int x) {
        if (q == 0 && x < ntiles) {
          const int slot = (pgb + x) % PS;
          const long long e0 = (long long)b * p.max_pages + ((start + x * TILE) >> p.lp);
          const long long w0 = e0 & ~3LL;
          const long long w1 = min(pt_lim, (e0 + 64 + 3) & ~3LL);
          const int bytes = (int)(w1 - w0) * 4;
          mbar_expect_tx(&S.pbar[slot], bytes);
          bulk_load(&S.pidx[slot][0], p.page_table + w0, bytes, &S.pbar[slot]);
        }
      };
      if constexpr (TMAPG_ON) {
        for (int x = 0; x < PD; ++x)
          fetch_pages(x);
      }
      auto load_pages_t = [&](int x, int* dst) {
        const int slot = (pgb + x) % PS;
        mbar_wait_full(&S.pbar[slot], ((pgb + x) / PS) & 1);
        const int fp = (start + x * TILE) >> p.lp;
        const int dl = (int)(((long long)b * p.max_pages + fp) & 3);  // window offset of the first page
#pragma unroll
        for (int k = 0; k < PK; ++k) {
          const int pos = start + x * TILE + r0 + PR * k;
          dst[k] = (pos < cache_end) ? S.pidx[slot][(pos >> p.lp) - fp + dl] : 0;
        }
      };
      auto load_pages = [&](int x, int* dst) {
#pragma unroll
        for (int k = 0; k < PK; ++k) {
          const int pos = start + x * TILE + r0 + PR * k;
          dst[k] = (x < ntiles && pos < cache_end) ? __ldg(ptr + (pos >> p.lp)) : 0;
        }
      };
      if constexpr (!TMAPG_ON) load_pages(0, pg);
      if (OKC_FPRO >= 2 && q == 0) {  // (debug) when the first tile's page indices have landed
        asm volatile("" ::"r"(pg[0]), "r"(pg[PK - 1]));
        volatile int sink = pg[0] + pg[PK - 1];
        (void)sink;
        FPRO_STAMP(45);
      }
      // OKC_PTR: tile y's V (both KV heads) -> V^T slot y & 1 (72 x 64 per head: 64 dims + 8 rows of e4m3 ones for the
      // row sums, keys permuted to the P register order, K-major, 64B swizzle), the layout the PV wgmma reads
      auto ptr_transpose = [&](int y) {
        if constexpr (PTR) {
          const int sty = (tb + y) % STAGES;
          if (y == 0) {  // the q staging in S.kvq is read and S.kn / S.vn are staged: write the ones rows
            mbar_wait_full(&S.qdone, 0);
            for (int e = q; e < 4 * 32; e += NP)
              *reinterpret_cast<uint4*>(S.kvq + (e >> 5) * 4608 + 4096 + (e & 31) * 16) =
                  make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
          }
          mbar_wait_full(&S.full[sty], ((tb + y) / STAGES) & 1);  // tile y landed
          const int t0 = start + y * TILE;
          const int nlo = max(t0, seq), nhi = min(t0 + TILE, end);
          if (nlo < nhi) {  // the block's own new values (the consumers patch the new keys)
            for (int e = q; e < (nhi - nlo) * 8; e += NP) {
              const int pos = nlo + (e >> 3), c = e & 7, r = pos - t0;
              *reinterpret_cast<uint4*>(S.v + sty * STAGE_BYTES + r * ROWB + ((c ^ (r & 7)) << 4)) =
                  *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
            }
            asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
          }
          if (y >= 2) mbar_wait_full(&S.vte[y & 1], ((y >> 1) - 1) & 1);  // PV of tile y - 2 done with the slot
          const int pl = q & 31, pw = (q >> 5) & 3, pvq = pl & 3, pvw = pl >> 2;
          const uint32_t s0 = (pvw >= 4) ? 0x7531u : 0x6420u, s1 = (pvw >= 4) ? 0x6420u : 0x7531u;
          const int pr0 = (pvw >= 4) ? 1 : 0;
          const uint32_t o0 = 128 * pvw + ((pw ^ (pvw & 3)) << 4) + 4 * pvq + 64 * pr0;
          const uint32_t o1 = 128 * pvw + ((pw ^ (pvw & 3)) << 4) + 4 * pvq + 64 * (1 - pr0);
          const int pkey = 16 * pw + 8 * ((pl >> 3) & 1) + (pl & 7);
          const uint32_t vsrc = smem_u32(S.v + sty * STAGE_BYTES) + pkey * ROWB;
          uint8_t* vt = S.kvq + (y & 1) * 2 * 4608;
#pragma unroll
          for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int u = 0; u < 2; ++u) {
              uint32_t r0, r1, r2, r3;
              ldsm_x4_t(vsrc + (((4 * h + 2 * u + ((pl >> 3) >> 1)) ^ (pl & 7)) << 4), r0, r1, r2, r3);
#pragma unroll
              for (int g2 = 0; g2 < 2; ++g2) {
                const uint32_t R0 = g2 ? r2 : r0, R1 = g2 ? r3 : r1;
                *reinterpret_cast<uint32_t*>(vt + h * 4608 + o0 + 1024 * (2 * u + g2)) = prmt(R0, R1, s0);
                *reinterpret_cast<uint32_t*>(vt + h * 4608 + o1 + 1024 * (2 * u + g2)) = prmt(R0, R1, s1);
              }
            }
          }
          fence_proxy_async();  // V^T written with st.shared, read by the PV wgmma
          mbar_arrive(&S.vtf[y & 1]);
        }
      };
      PROF_INIT
      for (int x = 0; x < ntiles; ++x) {
        const int st = (tb + x) % STAGES;
        int pgn[PK];
        if constexpr (TMAPG_ON) {
          fetch_pages(x + PD);
          load_pages_t(x, pg);
        } else {
          load_pages(x + 1, pgn);  // in flight while this tile's copies issue
        }
        PROF_MARK(2);
        if (tb + x >= STAGES) mbar_wait_full(&S.empty[st], (((tb + x) / STAGES) - 1) & 1);
        PROF_MARK(0);
        if (x == 0 && q == 0) FPRO_STAMP(46);
        const uint32_t kb = smem_u32(S.k + st * STAGE_BYTES), vb = smem_u32(S.v + st * STAGE_BYTES);
        // common tiles (every row cached, page size 1, caches below 4 GB): one shift-add per row, no per-row
        // branches (the producer's instructions take issue slots from the consumers on the same SMSPs)
        if (pfast && start + x * TILE + TILE <= cache_end) {
#pragma unroll
          for (int k = 0; k < PK; ++k) {
            const uint32_t off = ((uint32_t)pg[k] << p.lrb) + pcol;
            cp_async16(kb + pso + k * (PR * ROWB), p.k_cache + off, 16);
            cp_async16(vb + pso + k * (PR * ROWB), p.v_cache + off, 16);
          }
        } else
#pragma unroll
          for (int k = 0; k < PK; ++k) {
            const int r = r0 + PR * k;
            const int pos = start + x * TILE + r;
            const uint32_t so = r * ROWB + ((ch ^ (r & 7)) << 4);
            if (pos < cache_end) {
              if (p.off32) {  // caches below 4 GB: 32-bit offsets (uniform branch)
                const uint32_t off = ((((uint32_t)pg[k] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) +
                                     (uint32_t)(pair * 128 + ch * 16);
                cp_async16(kb + so, p.k_cache + off, 16);
                cp_async16(vb + so, p.v_cache + off, 16);
              } else {
                const int64_t off = (((int64_t)pg[k] << p.lp) + (pos & (p.P - 1))) * p.row_bytes + pair * 128 + ch * 16;
                cp_async16(kb + so, p.k_cache + off, 16);
                cp_async16(vb + so, p.v_cache + off, 16);
              }
            } else if (pos >= end) {
              cp_async16_zero(kb + so, p.k_cache);
              cp_async16_zero(vb + so, p.v_cache);
            }
          }
        cp_async_mbar_arrive(&S.full[st]);
        if (x == 0 && q == 0) FPRO_STAMP(43);
        if constexpr (PTR) {
          if (x >= OKC_PTRD) ptr_transpose(x - OKC_PTRD);
        }
        PROF_MARK(1);
        PROF_TILE;
        if constexpr (TMAPG_ON) {
          asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");  // slot x % PS is free for tile x + PS
        } else {
#pragma unroll
          for (int k = 0; k < PK; ++k)
            pg[k] = pgn[k];
        }
      }
      if constexpr (PTR) {
        for (int y = max(0, ntiles - OKC_PTRD); y < ntiles; ++y)
          ptr_transpose(y);
      }
      if constexpr (TMAPG_ON && OKC_PGCONT) {  // every producer read pgb at the segment start (tile barriers since)
        if (q == 0) S.pgc = pgb + ntiles;
      }
      PROF_DUMP;
      if constexpr (!CONT) {
        cp_wait<0>();
        __syncthreads();  // matches the consumers' end-of-segment barrier
      }
      return true;
    }
  }
  if constexpr (ROLE != 1) {
    const int prow = tid >> 1, phalf = tid & 1;
    const int* pt_row = p.page_table + (ix_t)b * p.max_pages;
    const int part = tid & 7;

    // ---- producer helpers ----
    // K/V: thread -> 16-byte chunk (tid & 7) of rows (tid >> 3) + 16*k: a warp copies 4 whole 128-byte rows.
    // New-token rows come from S.kn / S.vn; rows past the range are zeroed.
    const int cchunk = tid & 7, crow0 = tid >> 3;
    constexpr int RPP = NT / 8;  // rows per pass
    auto issue_kv = [&](int x, bool with_new) {
      const int st = x % STAGES;
      const int* idxs = &S.idx[(x % IDX_SLOTS) * TILE];
      bool generic = false;  // st.shared into a K stage: the wgmma (async proxy) needs a proxy fence
      // OKC_PFASTPR: every row of the tile cached (pos < min(end, seq)), page size 1, caches below 4 GB: one shift-add
      // per row, no per-row branches (the per-request issue runs from a cold instruction cache, mostly once)
      if (with_new && p.off32 && p.lp == 0 && start + x * TILE + TILE <= min(end, seq)) {  // (in-loop issues only: the
        // prologue's cold copy of the tile-0 issue stays the plain one, s1 measured +1.5% with it)
        const uint32_t kst = smem_u32(S.k + st * STAGE_BYTES), vst = smem_u32(S.v + st * STAGE_BYTES);
        const uint32_t col = (uint32_t)(pair * 128 + cchunk * 16);
#pragma unroll
        for (int k = 0; k < TILE / RPP; ++k) {
          const int r = crow0 + RPP * k;
          const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);
          const uint32_t off = ((uint32_t)idxs[r] << p.lrb) + col;
          cp_async16(kst + so, p.k_cache + off, 16);
          cp_async16(vst + so, p.v_cache + off, 16);
        }
        return;
      }
#pragma unroll
      for (int k = 0; k < TILE / RPP; ++k) {
        const int r = crow0 + RPP * k;
        const int pos = start + x * TILE + r;
        const int sw = ((cchunk ^ (r & 7)) << 4);
        uint8_t* dk = S.k + st * STAGE_BYTES + r * ROWB + sw;
        uint8_t* dv = S.v + st * STAGE_BYTES + r * ROWB + sw;
        if (pos < end && pos < seq) {
          if (p.off32) {  // caches below 4 GB: 32-bit offsets (uniform branch)
            const uint32_t off = ((((uint32_t)idxs[r] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) +
                                 (uint32_t)(pair * 128 + cchunk * 16);
            cp_async16(smem_u32(dk), p.k_cache + off, 16);
            cp_async16(smem_u32(dv), p.v_cache + off, 16);
          } else {
            const int64_t row = ((int64_t)idxs[r] << p.lp) + (pos & (p.P - 1));
            const int64_t off = row * p.row_bytes + pair * 128 + cchunk * 16;
            cp_async16(smem_u32(dk), p.k_cache + off, 16);
            cp_async16(smem_u32(dv), p.v_cache + off, 16);
          }
        } else if (pos < end) {
          if (with_new) {
            *reinterpret_cast<uint4*>(dk) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + cchunk * 16);
            *reinterpret_cast<uint4*>(dv) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + cchunk * 16);
            generic = true;
          }
        } else {  // past the range: masked out of S; V must be finite (P = 0 times V)
          *reinterpret_cast<uint4*>(dk) = make_uint4(0, 0, 0, 0);
          *reinterpret_cast<uint4*>(dv) = make_uint4(0, 0, 0, 0);
        }
      }
      if (L == 8 && generic) fence_proxy_async();
    };
    auto issue_idx = [&](int y) {
      if (phalf == 0 && prow < TILE && y < ntiles) {
        const int pos = start + y * TILE + prow;
        if (pos < end && pos < seq) cp_async4(smem_u32(&S.idx[(y % IDX_SLOTS) * TILE + prow]), pt_row + (pos >> p.lp));
      }
    };
    // producer mode: wait for stage `st` (tile i) and write the block's own new keys / values into it
    auto ws_patch = [&](int i, int st) {  // the block's own new rows (positions >= seq) into tile i's stage
      const int t0 = start + i * TILE;
      const int lo = max(t0, seq), hi = min(t0 + TILE, end);
      if (lo < hi) {  // same for every consumer thread
        for (int e = tid; e < (hi - lo) * 8; e += NT) {
          const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
          const int sw = ((c ^ (r & 7)) << 4);
          *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) =
              *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
          if constexpr (!PTR)
            *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) =
                *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
        }
        if (L == 8) fence_proxy_async();
      }
      return lo < hi;
    };
    auto ws_acquire = [&](int i, int st) {
      mbar_wait_full(&S.full[st], ((tb + i) / STAGES) & 1);
      const int t0 = start + i * TILE;
      const int lo = max(t0, seq), hi = min(t0 + TILE, end);
      if (lo < hi) {  // same for every consumer thread
        for (int e = tid; e < (hi - lo) * 8; e += NT) {
          const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
          const int sw = ((c ^ (r & 7)) << 4);
          *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) =
              *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
          if constexpr (!PTR)  // (OKC_PTR: the producers patch the values before their transpose)
            *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) =
                *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
        }
        if (L == 8) fence_proxy_async();
      }
      return lo < hi;
    };

    // ---- 1. page indices of the first STAGES-1 tiles; raw q / k / v rows into registers ----
    int tidL = tid, partL = part;        // (OKC_LATETID: re-read after the page-index copies are issued)
    constexpr int QPASS = L * 16 / RPP;  // L*16 rows, RPP rows per pass
    const bool has_new = end > seq;
    constexpr int KPASS = (L * 4 + RPP - 1) / RPP;  // L*4 rows (k, v of 2 heads), RPP rows per pass
    constexpr bool QDIR = OKC_QDIRECT && L == 8 && !WS && !Cfg<L, FLAT>::S2 && PV8ON && OKC_QSS && OKC_SM90 &&
                          OKC_Q8RAW && (!FLAT || OKC_PV8FLAT);
    constexpr bool IDXF = OKC_IDXFIRST && !WS && !Cfg<L, FLAT>::S2 && !OKC_PDLKV;
    {
      if constexpr (!WS) {
#pragma unroll
        for (int y = 0; y < STAGES - 1; ++y)
          issue_idx(y);
      }
      cp_commit();
      if (OKC_LATETID && !WS &&
          (MODE & 8)) {  // (speculative builds only: Oct 26 01:33, vs1 -3%, vf1 -1.6%, but s32/vs32 +1.5%) a late copy
                         // of tid: the q / new-row / table math below cannot be hoisted above the page-index
        // copies (or out of the speculative retry loop to the kernel top: scout's v200 census, segment head 21 ->
        // 62/97)
        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tidL));
        partL = tidL & 7;
      }

      pdl_wait();  // qkv (q, new k / v, gate) is the preceding kernel's output; nothing above reads or writes it
      pdl_launch_dependents();
      if (tid == 0) FPRO_STAMP(44);
      // raw q rows: L*16 rows x 128 B = 8 chunks of 16 B per row
      tfor<L * 16 * 8, NT>(tidL, [&](int e) {  // (straight-line: no loop branches on the once-path)
        const int rr = e >> 3, ch = e & 7;
        const int j = rr >> 4, hh = rr & 15;
        cp_async16(
            smem_u32(&S.qst()[rr * 64 + ch * 8]),
            p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (16 * pair + hh) * 64 + ch * 8,
            16);
      });
      if (has_new) {
        tfor<L * 4 * 8, NT>(tidL, [&](int e) {  // (straight-line: no loop branches on the once-path)
          const int rr = e >> 3, ch = e & 7;
          const int kind = rr / (2 * L), jj = (rr % (2 * L)) >> 1, hh = rr & 1;
          const int col = (kind == 0 ? p.Hq : p.Hq + p.Hkv) * 64 + (2 * pair + hh) * 64 + ch * 8;
          cp_async16(smem_u32(&S.kvst[rr * 64 + ch * 8]), p.qkv + (ix_t)(b * L + jj) * p.ld_qkv + col, 16);
        });
      }
      if (M_CL) cluster_stage_gate<L>(p, S, b, pair);
      // small per-call constants: staged with the same group instead of cold loads in the middle of the prologue
      if (tidL == 8)
        cp_async4(smem_u32(&S.scl[0]), p.k_scale);
      else if (tidL == 9)
        cp_async4(smem_u32(&S.scl[1]), p.v_scale);
      else if ((OKC_SENSE2 || OKC_PARITY) && !FLAT && M_COOP && tidL == 10)  // the coop barrier's flag / epoch, early
        cp_async4(smem_u32(&S.sense), p.ws_cnt + 24576 + bp);
      else if (tidL >= 16 && tidL < 16 + L) {
        const int jj = tidL - 16;
        asm volatile(
            "cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_u32(&S.cloc[jj])), "l"(p.cache_loc + b * L + jj));
      }
      cp_commit();
      if (split == 0 && (FLAT || !M_CL)) {   // warm L2 with the gate rows for whichever CTA finishes last
        tfor<L * 16, NT>(tidL, [&](int e) {  // (straight-line: no loop branches on the once-path)
          const __nv_bfloat16* gp =
              p.qkv + (ix_t)(b * L + (e >> 4)) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + (e & 15)) * 64;
          asm volatile("prefetch.global.L2 [%0];" ::"l"(gp));
        });
      }

      // ---- 2. K/V of the first STAGES-1 tiles in flight as soon as their page indices land ----
      // OKC_IDXFIRST (per-request kernels): wait for the page-index group only (committed first, 256 B); the q / new
      // k,v / constants group (up to 16 KB) may still be in flight while the K/V copies go out
      cp_wait<IDXF ? 1 : 0>();
      csync<WS, NT>();
      if constexpr (!FLAT && (MODE & 8) != 0) {
        // OKC_SPEC: this CTA's ranges and page indices came from the speculated length (see the kernel); the real
        // cache_seqlens value has landed by now (it was loaded alongside the indices). On a miss, nothing global has
        // been written: drain the copies and let the caller redo the segment with the real length (today's path)
        if (seq_real_ != seq) {
          cp_wait<0>();
          __syncthreads();
          return false;
        }
      }
      DBG(1);
      if constexpr (!WS) {
        constexpr int PRE = Cfg<L, FLAT>::S2
                                ? STAGES - 2
                                : STAGES - 1;  // two streams: one cp.async group per tile, the loop issues pairs
        bool one = false;
        // OKC_ONETILE: a CTA with a single fully cached tile (page size 1, caches < 4 GB): its copies straight-line
        // (one shift-add per row), none of the loop / per-row tests / issue_idx past the last tile, then the commits
        // the pipeline's group count expects (scout's census: ~168 instr, 11 taken branches here on s1, cold)
        if (ONE && !Cfg<L, FLAT>::S2 && p.off32 && p.lp == 0 && (OKC_ONENEW || start + TILE <= min(end, seq))) {
          one = true;
          const uint32_t kst = smem_u32(S.k), vst = smem_u32(S.v);
          const uint32_t col = (uint32_t)(pair * 128 + cchunk * 16);
          const int cend = min(end, seq);
#pragma unroll
          for (int k = 0; k < TILE / RPP; ++k) {
            const int r = crow0 + RPP * k;
            const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);
            if constexpr (OKC_ONEPRED) {
              // branch-free (scout's v200 census: the per-row branches cost 16 instr + 4 taken branches per warp,
              // cold): cached rows copy, rows past the range zero-fill (masked out of S; V must be finite), the block's
              // new rows are skipped (written by the patch pass after the new-k/v pass)
              const int pr = start + r;
              const bool cached = !OKC_ONENEW || pr < cend;
              const bool doit = cached || pr >= end;
              const uint32_t off = ((uint32_t)S.idx[r] << p.lrb) + col;  // (zero-filled index past the cached rows)
              cp_async16_pred(kst + so, p.k_cache + off, cached ? 16 : 0, doit);
              cp_async16_pred(vst + so, p.v_cache + off, cached ? 16 : 0, doit);
            } else if (!OKC_ONENEW || start + r < cend) {
              const uint32_t off = ((uint32_t)S.idx[r] << p.lrb) + col;
              cp_async16(kst + so, p.k_cache + off, 16);
              cp_async16(vst + so, p.v_cache + off, 16);
            } else if (start + r >= end) {  // (OKC_ONENEW) past the range: zero (masked out of S; V must be finite)
              cp_async16_zero(kst + so, p.k_cache);
              cp_async16_zero(vst + so, p.v_cache);
            }  // (the block's new rows: written by the patch pass after the new-k/v pass, as with the general issue)
          }
#pragma unroll
          for (int k = 0; k < STAGES - 1; ++k)
            cp_commit();
        }
        if (!one) {
#pragma unroll
          for (int k = 0; k < STAGES - 1; ++k) {  // (unrolled: no loop branches; rolled: one copy of the issue code)
            if (k < PRE && k < ntiles) issue_kv(k, false);
            issue_idx(k + STAGES - 1);
            if (k < PRE - 1 || k == STAGES - 2) cp_commit();
          }
        }
      }
      DBG(8);
    }

    if constexpr (IDXF) {  // the q group (all but the STAGES-1 K/V groups just committed), visible to every thread
      cp_wait<STAGES - 1>();
      csync<WS, NT>();
    }
    // ---- 3. while they load: RoPE table, queries, the block's new keys / values ----
    if (p.rope) {
      tfor<L * 32, NT>(tidL, [&](int e) {  // (straight-line: no loop branches on the once-path)
        const int j = e >> 5, i = e & 31;
        const float* row = p.cos_sin + __ldg(p.positions + b * L + j) * 64;
        S.cs[e] = __ldg(row + i);
        S.sn[e] = __ldg(row + 32 + i);
      });
    }
    csync<WS, NT>();
    DBG(9);

    const float kscale = S.scl[0], vscale = S.scl[1];
    const float sl2 = p.scale_log2 * kscale;

    if constexpr (QDIR && OKC_QP16) {
      // OKC_QP16 (q_len 8, QDIRECT): four threads per query row, 16 dims each (half the passes of the 8-thread
      // layout, two shuffle levels instead of three, one 16-byte e4m3 store); same math per element
      constexpr int RP4 = NT / 4;  // rows per pass
      constexpr int QP4 = L * 16 / RP4;
      const int q4 = tidL & 3;
#pragma unroll
      for (int ps = 0; ps < QP4; ++ps) {
        const int rr = ps * RP4 + (tidL >> 2);
        const int j = rr >> 4, hh = rr & 15;
        const uint4 qa = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + q4 * 16]);
        const uint4 qb = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + q4 * 16 + 8]);
        const __nv_bfloat162* ha = reinterpret_cast<const __nv_bfloat162*>(&qa);
        const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&qb);
        float x[16];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 fa = __bfloat1622float2(ha[e]);
          const float2 fb = __bfloat1622float2(hb[e]);
          x[2 * e] = fa.x;
          x[2 * e + 1] = fa.y;
          x[8 + 2 * e] = fb.x;
          x[8 + 2 * e + 1] = fb.y;
        }
        float ss = 0.f;
#pragma unroll
        for (int e = 0; e < 16; ++e)
          ss += x[e] * x[e];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
        for (int e = 0; e < 16; ++e)
          x[e] *= r;
        if (p.rope) {
#pragma unroll
          for (int e = 0; e < 16; ++e)
            x[e] = bf16r(x[e]);
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const int i = q4 * 8 + e;
            const float c = S.cs[j * 32 + i], sn = S.sn[j * 32 + i];
            const float a0 = x[2 * e], a1 = x[2 * e + 1];
            x[2 * e] = a0 * c - a1 * sn;
            x[2 * e + 1] = a0 * sn + a1 * c;
          }
        }
#pragma unroll
        for (int e = 0; e < 16; ++e)
          x[e] = bf16r(x[e]);
        const int hk4 = hh >> 3, gg4 = hh & 7;
        const int r4 = j * 8 + gg4, kb = q4 * 16;
        *reinterpret_cast<uint4*>(S.q8s + hk4 * 4096 + r4 * 64 + (((kb >> 4) ^ ((r4 >> 1) & 3)) << 4)) = make_uint4(
            e4m3x4f(x[0], x[1], x[2], x[3]),
            e4m3x4f(x[4], x[5], x[6], x[7]),
            e4m3x4f(x[8], x[9], x[10], x[11]),
            e4m3x4f(x[12], x[13], x[14], x[15]));
      }
    } else
#pragma unroll
      for (int ps = 0; ps < QPASS; ++ps) {
        const int rr = ps * RPP + (tidL >> 3);
        const int j = rr >> 4, hh = rr & 15;
        const uint4 qv = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + partL * 8]);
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
        for (int e = 0; e < 8; ++e)
          ss += x[e] * x[e];
        ss = oct_sum(ss);
        const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
        for (int e = 0; e < 8; ++e)
          x[e] *= r;
        if (p.rope) {
#pragma unroll
          for (int e = 0; e < 8; ++e)
            x[e] = bf16r(x[e]);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int i = partL * 4 + e;
            const float c = S.cs[j * 32 + i], sn = S.sn[j * 32 + i];
            const float a0 = x[2 * e], a1 = x[2 * e + 1];
            x[2 * e] = a0 * c - a1 * sn;
            x[2 * e + 1] = a0 * sn + a1 * c;
          }
        }
#pragma unroll
        for (int e = 0; e < 8; ++e)
          x[e] = bf16r(x[e]);
        // f16 query staged in the (still free) last pipeline stage: q_len 1 holds the e4m3-rounded query (exact in f16)
        // and scales the scores after QK^T
        uint4 qw;
        uint32_t* qwp = reinterpret_cast<uint32_t*>(&qw);
        // (q_len 8 on sm_90 rounds the query to e4m3: keep it unit-RMS like SGLang does -- pre-scaling it by the
        // kv scale would push it into e4m3's subnormals -- and scale the scores instead)
        const float qsc = (L == 8 && OKC_SM90 && OKC_Q8RAW) ? 1.f : sl2;
        const int hk = hh >> 3, gg = hh & 7;
        if constexpr (QDIR) {
          // OKC_QDIRECT: straight to the e4m3 A tile of the SS QK^T wgmma (64-byte rows, 16-byte chunks swizzled by
          // (row >> 1) & 3), one fp32 -> e4m3 rounding, no f16 staging / re-read (scout's census: ~90 instr / warp)
          const int r = j * 8 + gg, kb = partL * 8;
          *reinterpret_cast<uint2*>(S.q8s + hk * 4096 + r * 64 + (((kb >> 4) ^ ((r >> 1) & 3)) << 4) + (kb & 15)) =
              make_uint2(e4m3x4f(x[0], x[1], x[2], x[3]), e4m3x4f(x[4], x[5], x[6], x[7]));
          continue;
        }
#pragma unroll
        for (int e = 0; e < 4; ++e)
          qwp[e] = (L == 1) ? pack_h2_e4m3(x[2 * e], x[2 * e + 1]) : pack_h2(x[2 * e] * qsc, x[2 * e + 1] * qsc);
        if constexpr (L == 1) {
          const uint32_t t1 = qwp[1];
          qwp[1] = qwp[2];
          qwp[2] = t1;
        }  // (scout: quad order 0,2,1,3)
        if constexpr (WS) {  // in place over the raw row (same thread, same 16 bytes)
          *reinterpret_cast<uint4*>(S.kvq + rr * 128 + partL * 16) = qw;
        } else {
          uint8_t* qs = (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
          *reinterpret_cast<uint4*>(qs + (j * 8 + gg) * 128 + partL * 16) = qw;
        }
      }
    if constexpr (QDIR)
      fence_proxy_async();  // the e4m3 q tile (st.shared) is read by the wgmma after the loop's first barrier
    DBG(10);

    if (has_new) {
#pragma unroll
      for (int ps = 0; ps < KPASS; ++ps) {
        const int rr = ps * RPP + (tidL >> 3);
        const bool live = rr < L * 4;
        const int kind = rr / (2 * L);
        const int jj = (rr % (2 * L)) >> 1, hh = rr & 1;
        float x[8];
        const uint4 kvv = live ? *reinterpret_cast<const uint4*>(&S.kvst[rr * 64 + partL * 8]) : make_uint4(0, 0, 0, 0);
        const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&kvv);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 f = __bfloat1622float2(h2[e]);
          x[2 * e] = f.x;
          x[2 * e + 1] = f.y;
        }
        float ss = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e)
          ss += x[e] * x[e];
        ss = oct_sum(ss);  // every lane of the warp (rows of both kinds share warps)
        float sc;
        if (kind == 0) {
          const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
          for (int e = 0; e < 8; ++e)
            x[e] *= r;
          if (p.rope && live) {
#pragma unroll
            for (int e = 0; e < 8; ++e)
              x[e] = bf16r(x[e]);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const int i = partL * 4 + e;
              const float c = S.cs[jj * 32 + i], sn = S.sn[jj * 32 + i];
              const float a0 = x[2 * e], a1 = x[2 * e + 1];
              x[2 * e] = a0 * c - a1 * sn;
              x[2 * e + 1] = a0 * sn + a1 * c;
            }
          }
#pragma unroll
          for (int e = 0; e < 8; ++e)
            x[e] = bf16r(x[e]);
          sc = __fdividef(1.f, kscale);  // (MUFU.RCP: no IEEE slow-path call and its branches on the once-path;
        } else {                         //  exact for the power-of-two scales)
          sc = __fdividef(1.f, vscale);
        }
        if (live) {
          uint32_t w0 = 0, w1 = 0;
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            w0 |= (uint32_t)to_e4m3(x[e] * sc) << (8 * e);
            w1 |= (uint32_t)to_e4m3(x[4 + e] * sc) << (8 * e);
          }
          uint8_t* dst = (kind == 0 ? S.kn : S.vn) + jj * ROWB + hh * 64 + partL * 8;
          *reinterpret_cast<uint2*>(dst) = make_uint2(w0, w1);
          const int pos = seq + jj;
          if (pos >= start && pos < end) {
            const int64_t row = S.cloc[jj];
            uint8_t* g8 = const_cast<uint8_t*>(
                cache_row(kind == 0 ? p.k_cache : p.v_cache, p, row, (2 * pair + hh) * 64 + partL * 8));
            *reinterpret_cast<uint2*>(g8) = make_uint2(w0, w1);
          }
        }
      }
    }
    csync<WS, NT>();
    DBG(11);
    if (!WS && has_new) {
      // new-token rows of the tiles already issued (their cached rows are in flight with cp.async)
      for (int x = 0; x < (Cfg<L, FLAT>::S2 ? STAGES - 2 : STAGES - 1) && x < ntiles; ++x) {
        const int st = x % STAGES;
#pragma unroll
        for (int k = 0; k < TILE / RPP; ++k) {
          const int r = crow0 + RPP * k;
          const int pos = start + x * TILE + r;
          if (pos >= seq && pos < end) {
            const int sw = ((cchunk ^ (r & 7)) << 4);
            *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) =
                *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + cchunk * 16);
            *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) =
                *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + cchunk * 16);
          }
        }
      }
      if (L == 8) fence_proxy_async();  // new keys written with st.shared, read by the QK wgmma
    }

    if constexpr (!FLAT && OKC_FINWARM) {  // warm the cold last-CTA finalize code while the first tiles load
      if (p.cs <= 1 && !p.coop && p.nc == 1) fin_nc1<L, NT>(p, b, pair, bp, 0.f, 1);
    }
    DBG(2);
    // ---- consumer state ----
    constexpr int MT = 1;                   // m-tiles per warp
    constexpr int NROW = (L == 1) ? 1 : 2;  // rows per thread
    constexpr bool S2 = Cfg<L, FLAT>::S2;
    constexpr bool F2 = Cfg<L, FLAT>::F2;
    const int sid = (S2 || F2) ? (warp >> 3) : 0;  // two streams: warps 8..15
    // (OKC_INV2: lane-0 broadcasts, so ptxas keeps them in uniform registers instead of re-deriving them every tile)
    const int hk = OKC_INV2 ? __shfl_sync(0xffffffffu, (L == 1) ? (warp & 1) : ((warp & 7) >> 2), 0)
                            : ((L == 1) ? (warp & 1) : ((warp & 7) >> 2));  // L==8: warpgroup = KV head
    const int wsub =
        OKC_INV2 ? __shfl_sync(0xffffffffu, (L == 1) ? (warp >> 1) : (warp & 3), 0)
                 : ((L == 1) ? (warp >> 1) : (warp & 3));  // L==1: key half; L==8: m-tile (tokens 2*wsub, 2*wsub+1)
    const int wgi = (S2 || F2) ? 2 * sid + hk : hk;        // named barrier of this warpgroup
    float o[MT][8][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int t = 0; t < 8; ++t)
#pragma unroll
        for (int e = 0; e < 4; ++e)
          o[mt][t][e] = 0.f;
    float m_r[NROW], l_r[NROW];
#pragma unroll
    for (int r = 0; r < NROW; ++r) {
      m_r[r] = -INFINITY;
      l_r[r] = 0.f;
    }
    // tiles with no window / causal / range edge skip the per-element mask
    const int lo_all = (L == 1 || !p.window) ? start : max(start, seq + (L - 1) - p.window + 1);
    const int hi_all = OKC_INV2 ? __shfl_sync(0xffffffffu, min(end - 1, seq), 0) : min(end - 1, seq);

    if constexpr (L == 1) {
      // Q A-fragments (e4m3 values in f16; scores scaled to log2 units after QK^T) for 4 k-steps of 16 dims: thread
      // holds dims 16*tig + 4*ks + {0,1} (a0) and + {2,3} (a2); the K B-fragments use the same dims.
      uint32_t qa[4][2];
      {
        const uint8_t* qs = WS ? S.kvq + hk * 8 * 128 : (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
        const uint4 l0 = *reinterpret_cast<const uint4*>(qs + g * 128 + 32 * tig);
        const uint4 l1 = *reinterpret_cast<const uint4*>(qs + g * 128 + 32 * tig + 16);
        // (scout: chunk words stored (0, 2, 1, 3): l0 = {ks0 a0, ks1 a0, ks0 a2, ks1 a2}, l1 the same for ks 2, 3)
        qa[0][0] = l0.x;
        qa[0][1] = l0.y;
        qa[1][0] = l0.z;
        qa[1][1] = l0.w;
        qa[2][0] = l1.x;
        qa[2][1] = l1.y;
        qa[3][0] = l1.z;
        qa[3][1] = l1.w;
      }

      PROF_INIT
      for (int i = 0; i < ntiles; ++i) {
        if constexpr (WS) {
          if (ws_acquire(i, (tb + i) % STAGES)) csync<WS, NT>();
          PROF_MARK(0);
          if (i == 0) DBG(12);
        } else {
          cp_wait<STAGES - 2>();
          __syncthreads();
          PROF_MARK(0);
          if (i == 0) DBG(12);
          if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
          issue_idx(i + 2 * STAGES - 2);
          cp_commit();
          PROF_MARK(1);
        }

        const uint8_t* K = S.k + ((tb + i) % STAGES) * STAGE_BYTES;
        const uint8_t* V = S.v + ((tb + i) % STAGES) * STAGE_BYTES;
        const int t0 = start + i * TILE;
        const bool interior = (t0 >= lo_all) && (t0 + TILE - 1 <= hi_all);
        // warp: kv head hk, keys [32*wsub, 32*wsub+32) of the tile
        float s[4][4];
        uint32_t kw[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int key = 32 * wsub + 8 * nt + g;
          const uint4 kb = lds128(K + key * ROWB + (((hk * 4 + tig) ^ (key & 7)) << 4));
          kw[nt][0] = kb.x;
          kw[nt][1] = kb.y;
          kw[nt][2] = kb.z;
          kw[nt][3] = kb.w;
        }
#pragma unroll
        for (int nt = 0; nt < 4;
             ++nt) {  // (scout: unpadded quads; even k-steps -> rows g of se, odd -> rows g+8 of so)
          float se[4] = {0.f, 0.f, 0.f, 0.f}, so[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            mma_f16(
                se,
                qa[2 * h][0],
                qa[2 * h][1],
                qa[2 * h + 1][0],
                qa[2 * h + 1][1],
                cvt2(kw[nt][2 * h]),
                cvt2h(kw[nt][2 * h]));
            mma_f16(
                so,
                qa[2 * h][0],
                qa[2 * h][1],
                qa[2 * h + 1][0],
                qa[2 * h + 1][1],
                cvt2(kw[nt][2 * h + 1]),
                cvt2h(kw[nt][2 * h + 1]));
          }
          s[nt][0] = (se[0] + so[2]) * sl2;
          s[nt][1] = (se[1] + so[3]) * sl2;
          s[nt][2] = 0.f;
          s[nt][3] = 0.f;
        }
        PROF_MARK(2);
        if (!interior) {
#pragma unroll
          for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const int pos = t0 + 32 * wsub + 8 * nt + 2 * tig + e;
              if (pos >= end) s[nt][e] = -INFINITY;
            }
        }
        float mx = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
          mx = fmaxf(mx, fmaxf(s[nt][0], s[nt][1]));
        mx = quad_max(mx);
        const float m_new = fmaxf(m_r[0], mx);
        if (m_new != -INFINITY) {
          const float alpha = ex2(m_r[0] - m_new);
          m_r[0] = m_new;
          float ls = 0.f;
#pragma unroll
          for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const float pv = ex2(s[nt][e] - m_new);
              s[nt][e] = pv;
              ls += pv;
            }
          if constexpr (ONE) {  // (scout: the only tile: o = 0 and l = 0, alpha would only multiply zeros)
            l_r[0] = ls;
          } else {
            l_r[0] = l_r[0] * alpha + ls;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
              o[0][t][0] *= alpha;
              o[0][t][1] *= alpha;
            }
          }
#pragma unroll
          for (int ks = 0; ks < (OKC_XHALFPV ? 1 : 2); ++ks) {  // (OKC_XHALFPV: timing probe only, wrong results)
            uint32_t b0[8], b1[8];
            load_v_frags(V, 32 * wsub + 16 * ks, hk, g, tig, b0, b1);
            const uint32_t a0 = pack_h2(s[2 * ks][0], s[2 * ks][1]);
            const uint32_t a2 = pack_h2(s[2 * ks + 1][0], s[2 * ks + 1][1]);
#pragma unroll
            for (int t = 0; t < 8; ++t)
              mma_f16(o[0][t], a0, 0u, a2, 0u, b0[t], b1[t]);
          }
        }
        if constexpr (WS) {  // this warp is done with the stage
          __syncwarp();
          if (OKC_XP_ARRALL || lane == 0) mbar_arrive(&S.empty[(tb + i) % STAGES]);
        }
        PROF_MARK(3);
        PROF_TILE;
        if (i == 0) DBG(13);
      }
      PROF_DUMP;
    } else {
      // ---- L == 8 on sm_90: QK^T with FP8 wgmma straight from the FP8 K tile in shared memory (warpgroup =
      // KV head, 64 rows = 8 tokens x 8 heads, K-major 128B-swizzled B operand), PV with f16 mma.sync from a
      // per-tile f16 copy of V. Softmax with a lazily updated per-row offset; row sums from a ones column.
      uint8_t* V16 = S.kvq;
      const uint32_t v16_base = smem_u32(V16) + hk * 8192;
      uint32_t qa8[2][4];  // e4m3 A fragments, k-steps of 32 dims
      if constexpr (!QDIR) {
        const uint8_t* qs = (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;  // f16 staging, row = j*8 + g
        const int r0 = 16 * wsub + g, r1 = r0 + 8;
        // producer mode: in place in S.kvq, row j*16 + hk*8 + g
        const uint8_t* q0 = WS ? S.kvq + ((r0 >> 3) * 16 + hk * 8 + (r0 & 7)) * 128 : qs + r0 * 128;
        const uint8_t* q1 = WS ? S.kvq + ((r1 >> 3) * 16 + hk * 8 + (r1 & 7)) * 128 : qs + r1 * 128;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
          for (int hf = 0; hf < 2; ++hf) {  // dims 32*ks + 16*hf + 4*tig .. +3
            const int dofs = (32 * ks + 16 * hf + 4 * tig) * 2;
            const uint2 lo = *reinterpret_cast<const uint2*>(q0 + dofs);
            const uint2 hi = *reinterpret_cast<const uint2*>(q1 + dofs);
            qa8[ks][2 * hf] = pack_e4m3x4(lo.x, lo.y);
            qa8[ks][2 * hf + 1] = pack_e4m3x4(hi.x, hi.y);
          }
        }
        if constexpr (PV8ON && OKC_QSS && (!FLAT || OKC_PV8FLAT)) {  // the A tile for the SS QK^T wgmma
#pragma unroll
          for (int ks = 0; ks < 2; ++ks)
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
              const int kb = 32 * ks + 16 * hf + 4 * tig;
              *reinterpret_cast<uint32_t*>(
                  S.q8s + hk * 4096 + r0 * 64 + (((kb >> 4) ^ ((r0 >> 1) & 3)) << 4) + (kb & 15)) = qa8[ks][2 * hf];
              *reinterpret_cast<uint32_t*>(
                  S.q8s + hk * 4096 + r1 * 64 + (((kb >> 4) ^ ((r1 >> 1) & 3)) << 4) + (kb & 15)) = qa8[ks][2 * hf + 1];
            }
          fence_proxy_async();  // read by the wgmma after the loop's first barrier
        }
        if constexpr (PTR) {  // q staging read, S.kn / S.vn staged: the producers may write V^T into S.kvq
          __syncwarp();
          if (lane == 0) mbar_arrive(&S.qdone);
        }
      }
      float cr[2] = {0.f, 0.f};                 // per-row offsets (log2 units), rows g and g+8
      const float ssc = OKC_Q8RAW ? sl2 : 1.f;  // raw score -> log2 units
      // OKC_RAWTHR: the lazy-max test on raw scores against (offset + 8) / ssc (ssc > 0), updated with the offset
      const float rssc = OKC_RAWTHR ? __fdividef(1.f, ssc) : 1.f;
      float thr[2] = {0.f, 0.f};
      float lacc[4] = {0.f, 0.f, 0.f, 0.f};
      bool first = true;
      if constexpr (OKC_OZF) {    // the zero init stays before the loop: ptxas had sunk these moves into the first QK^T
        float* oz = &o[0][0][0];  // wgmma's pipeline stage (warning C7515: every wgmma of the kernel serialized)
#pragma unroll
        for (int e = 0; e < 32; ++e)
          reg_fence(oz[e]);
#pragma unroll
        for (int e = 0; e < 4; ++e)
          reg_fence(lacc[e]);
      }
      const uint32_t ONES = 0x3C003C00u;        // f16 {1, 1}
      const int ckey = tid >> 2, cq = tid & 3;  // V conversion: key, two 16-byte chunks
      // FP8 PV: the per-CTA kernels (the flat kernel's register budget serializes its wgmmas: measured slower)
      constexpr bool PV8 = PV8ON && (!FLAT || OKC_PV8FLAT);
      // transpose roles (warpgroup = head): warp wq takes keys 16wq..16wq+15, lane = (q, w) of the ldmatrix fragments
      const int vwq = warp & 3, vq = lane & 3, vw = lane >> 2;  // (warp: uniform, OKC_UWARP)
      const uint32_t vsel0 = (vw >= 4) ? 0x7531u : 0x6420u, vsel1 = (vw >= 4) ? 0x6420u : 0x7531u;
      const int vr0 = (vw >= 4) ? 1 : 0;  // rows d + vr0 then d + 1 - vr0 (bank spread)
      // hoisted addressing (registers are tight in the flat kernel): V^T row n = 16*dgrp + 2*vw + r has swizzle chunk
      // vwq ^ (vw & 3) for every dgrp, so the 8 stores per tile are one per-thread base plus immediates; the two
      // ldmatrix rows are key = 16*vwq + 8*(mat & 1) + (lane & 7) with chunk (4*hk + 2u + (mat >> 1)) ^ (lane & 7)
      const uint32_t vt_off0 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * vr0;
      const uint32_t vt_off1 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * (1 - vr0);
      const int vkey_t = 16 * vwq + 8 * ((lane >> 3) & 1) + (lane & 7);
      const uint32_t vld_off0 = vkey_t * ROWB + (((4 * hk + 0 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
      const uint32_t vld_off1 = vkey_t * ROWB + (((4 * hk + 2 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
      // OKC_STSM: the V^T stores as two stmatrix.x4 per thread (instead of eight 4-byte stores). For ldmatrix group u,
      // matrix m = 2*g2 + ab holds, in row j, the 16 key bytes of V^T row 16(2u+g2) + 2j + (ab ^ (j >= 4)) (the same
      // rows and the same half swap for bank spread as the per-thread stores: thread (q, w) supplies row j = w)
      const int stj = lane & 7, stm = lane >> 3;
      const uint32_t vst_off = 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((vwq ^ (stj & 3)) << 4);
      // (per-request kernels: stmatrix measured vs16 -2.5%, vs1/vs32 -1.5%, vf1 -1%; the flat kernel: +0..1.5%)
      constexpr bool STSM_ON = OKC_STSM || (OKC_STSMPR && !FLAT);
      // P fragments of the in-flight PV wgmma: kept live (fenced) until the next wgmma wait, so the compiler cannot
      // hand their registers to anything the next tile writes before that
      uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
      // OKC_ADDR: per-tile addressing as loop-carried values instead of re-derived from (tb + i) every tile: stage and
      // full-barrier phase counters, wgmma descriptors as base + stage offset (the 14-bit address field takes it
      // without a carry: shared memory < 256 KB), the V^T buffer and its descriptor toggled, new-row tiles found once
      constexpr bool ADDR = OKC_ADDR && !S2 && !F2 && (WS || OKC_ADDRN);  // (OKC_ADDRN: per-request kernels too)
      constexpr bool PVSPLIT = OKC_PVSPLIT && !S2 && !F2 && PV8 && !PTR && !OKC_PROF;
      // OKC_LATESYNCN: per-request (non-producer) q8 kernels with the split PV and the consumers' own V^T
      constexpr bool LSYNCN = OKC_LATESYNCN && !WS && !FLAT && PV8 && !PTR && PVSPLIT && !OKC_XP_NOFENCE && !S2 && !F2;
      constexpr bool LSYNC = OKC_LATESYNC && OKC_PK2 &&
                             (OKC_PCHK && OKC_LAZYMAX && !OKC_RAWTHR && PV8 && !OKC_EXH8 && !OKC_PROF && !PTR && WS) &&
                             PVSPLIT && OKC_PVSPLIT == 1 && !OKC_XP_NOEXP && OKC_EXPPOLY == 0 &&
                             !(OKC_TURN && WS && PV8 && !S2 && !F2 && !OKC_PROF) && !OKC_XP_NOFENCE;
      int st_c = tb % STAGES;
      uint32_t ph_c = (uint32_t)(tb / STAGES) & 1u;
      // descriptor low words broadcast from lane 0: a shuffle result is uniform and is not rematerialized, so the
      // bases stay in uniform registers (the high words are constants); +st*512 / +2 never carry out of the low word
      const uint32_t qlo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.q8s) + hk * 4096) >> 4) | 0x10000u, 0);
      const uint32_t klo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.k) + hk * 64) >> 4) | 0x10000u, 0);
      const uint64_t qdesc0 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | qlo0;
      const uint64_t kdesc0 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | klo0;
      const uint32_t vsrc0 = smem_u32(S.v);
      uint8_t* vtb_c = S.kvq + hk * 4608;
      const uintptr_t vtb_x = (uintptr_t)(S.kvq + hk * 4608) ^ (uintptr_t)(S.kvq + (2 + hk) * 4608);
      uint64_t vdesc_c = desc_sw64(smem_u32(S.kvq + hk * 4608));
      const uint64_t vdesc_x = vdesc_c ^ desc_sw64(smem_u32(S.kvq + (2 + hk) * 4608));
      const int i_new = seq > start ? (seq - start) / TILE : 0;  // first tile that can hold the block's new rows
      // OKC_IRANGE: interior tiles (no mask) are i in [i_lo, i_lo + i_span], found once (shuffled: kept uniform)
      uint32_t i_lo = 0, i_span = 0;
      if constexpr (OKC_IRANGE) {
        const int a = (lo_all - start + TILE - 1) / TILE;  // first tile with t0 >= lo_all (lo_all >= start)
        const int z = hi_all - (TILE - 1) - start;         // last tile with t0 + 63 <= hi_all
        const int bz = z >= 0 ? z / TILE : -1;
        i_lo = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)a : 0x7fffffffu, 0);
        i_span = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)(bz - a) : 0u, 0);
      }

      // OKC_RARE (producer mode): the common tiles -- no mask, no new rows (every key before the block's first new
      // position seq) -- are i in [r_lo, r_lo + r_span], found once; the per-tile test is then one compare, and t0, the
      // exact mask test and the new-row patch run only on the rare tiles
      uint32_t r_lo = 0x7fffffffu, r_span = 0u;
      if constexpr (OKC_RARE && WS && ADDR) {
        const int hi2 = min(end - 1, seq - 1);
        const int a = (lo_all - start + TILE - 1) / TILE;
        const int z = hi2 - (TILE - 1) - start;
        const int bz = z >= 0 ? z / TILE : -1;
        r_lo = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)a : 0x7fffffffu, 0);
        r_span = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)(bz - a) : 0u, 0);
      }
      PROF_INIT
      // OKC_TURN (flat producer mode): the two KV heads' warpgroups take turns in the exponential phase (named barriers
      // 5 / 6), so the 4 consumer warps of an SMSP do not all queue on the MUFU unit at once (scout: the exps segment
      // takes ~650-820 cycles for ~110 instructions; both warpgroups start each tile together on the same stage)
      constexpr bool TURN = OKC_TURN && WS && PV8 && !S2 && !F2 && !OKC_PROF;
      if constexpr (TURN && OKC_TURN == 1) {
        if (hk == 1 && ntiles > 0) bar_arrive_n(5, 256);  // head 0 goes first
      }
      int i_cur = 0, cnt2 = 0;  // F2: this warpgroup's claimed tile, and how many it has taken
      if constexpr (F2) {
        if (tid == 0) {
          S.claim[0] = 0;
          S.claim[1] = 0;
        }
        csync<WS, NT>();  // the q staging (S.q8s) is complete for both streams; counters reset
        if ((tid & 127) == 0) S.nxt[wgi][0] = atomicAdd(&S.claim[hk], 1);
        wgsync(wgi);
        i_cur = S.nxt[wgi][0];
      }
      const int nit = S2 ? ((ntiles + 1) >> 1) : (F2 ? 0x7fffffff : ntiles);
      constexpr int UNR8 =
          WS ? OKC_UNR8 : ((MODE & 3) == 1 ? OKC_UNRN : 1);  // (pragma arguments are not macro-expanded;
      // plain split-KV with many tiles per CTA (b32 q8 sliding: 9) gains from the unroll, 1-tile coop grids lose)
#pragma unroll(UNR8)
      for (int jj = 0; jj < nit; ++jj) {
        const int i = S2 ? 2 * jj + sid : (F2 ? i_cur : jj);  // S2: tiles 2jj and 2jj + 1; F2: claimed
        if (F2 && i >= ntiles) break;
        if constexpr (F2) {
          // the next claim, read after this tile's warpgroup barrier
          if ((tid & 127) == 0) S.nxt[wgi][(cnt2 + 1) & 1] = atomicAdd(&S.claim[hk], 1);
          const int st0 = (tb + i) % STAGES;
          mbar_wait_full(&S.full[st0], ((tb + i) / STAGES) & 1);  // tile i landed
          const int t0n = start + i * TILE;
          const int nlo = max(t0n, seq), nhi = min(t0n + TILE, end);
          if (nlo < nhi) {  // this head's half of the block's own new rows (same for the whole warpgroup)
            for (int e = (tid & 127); e < (nhi - nlo) * 4; e += 128) {
              const int pos = nlo + (e >> 2), c = 4 * hk + (e & 3), r = pos - t0n;
              const int sw = ((c ^ (r & 7)) << 4);
              *reinterpret_cast<uint4*>(S.k + st0 * STAGE_BYTES + r * ROWB + sw) =
                  *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
              *reinterpret_cast<uint4*>(S.v + st0 * STAGE_BYTES + r * ROWB + sw) =
                  *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
            }
            fence_proxy_async();
            wgsync(wgi);
          }
          PROF_MARK(0);
        } else if constexpr (WS) {
          // tile i landed (+ new rows); previous tile's PV of this warpgroup done (its V16 half is free). The two
          // warpgroups (one per KV head) only meet when both must: tile 0 (q staging) and tiles with new rows.
          bool patched;
          if constexpr (ADDR) {
            mbar_wait_full(&S.full[st_c], ph_c);
            if constexpr (OKC_RARE)
              patched = ((uint32_t)i - r_lo > r_span) && (i >= i_new) &&
                        ws_patch_ni<L, NT, PTR>(&S, i, st_c, start, seq, end, tid);
            else if constexpr (OKC_PATCHNI && WS)
              patched = (i >= i_new) && ws_patch_ni<L, NT, PTR>(&S, i, st_c, start, seq, end, tid);
            else
              patched = (i >= i_new) && ws_patch(i, st_c);
          } else if constexpr (OKC_INEW) {  // new rows only in tiles >= i_new (found once per segment)
            mbar_wait_full(&S.full[(tb + i) % STAGES], ((tb + i) / STAGES) & 1);
            patched = (i >= i_new) && ws_patch(i, (tb + i) % STAGES);
          } else {
            patched = ws_acquire(i, (tb + i) % STAGES);
          }
          if (patched || i == 0 || !OKC_WGDEC)
            csync<WS, NT>();
          else if (!(PV8ON && OKC_PV8FLAT && OKC_NOSYNC0))
            wgsync(hk);
          // (FP8 PV: V^T is double-buffered and each warp's wgmma wait already covers the PV that read this tile's
          // buffer, so the tile needs no warpgroup barrier before its transpose)
          PROF_MARK(0);
          if (i == 0) DBG(12);
        } else if constexpr (S2) {
          cp_wait<2>();     // tiles 2jj and 2jj + 1 landed (one group per tile)
          __syncthreads();  // and both streams' previous PVs read their V^T (the stages of tiles 2jj-2, 2jj-1 are free)
          PROF_MARK(0);
          if (jj == 0) DBG(12);
          if (2 * jj + 4 < ntiles) issue_kv(2 * jj + 4, true);
          issue_idx(2 * jj + 2 * STAGES - 2);
          cp_commit();
          if (2 * jj + 5 < ntiles) issue_kv(2 * jj + 5, true);
          issue_idx(2 * jj + 2 * STAGES - 1);
          cp_commit();
          PROF_MARK(1);
          if (i >= ntiles) continue;  // odd tile count: the second stream sits out the last pair
        } else {
          if constexpr (!OKC_XNOWAIT) cp_wait<STAGES - 2>();  // (OKC_XNOWAIT: timing probe only, wrong results)
          __syncthreads();                                    // tile i landed; previous tile's PV done (V16 free)
          PROF_MARK(0);
          if (i == 0) DBG(12);
          if constexpr (!OKC_QKFIRST) {
            if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
            issue_idx(i + 2 * STAGES - 2);
            cp_commit();
          }
          PROF_MARK(1);
        }

        const int st = ADDR ? st_c : (tb + i) % STAGES;
        const uint32_t kaddr = smem_u32(S.k + st * STAGE_BYTES) + hk * 64;
        if constexpr (PVSPLIT && OKC_PVSPLIT == 2) {  // the previous tile's PV ran across the stage wait
          wgmma_wait<0>();
          float* od = &o[0][0][0];
#pragma unroll
          for (int e = 0; e < 32; ++e)
            reg_fence(od[e]);
#pragma unroll
          for (int e = 0; e < 4; ++e)
            reg_fence(lacc[e]);
#pragma unroll
          for (int e = 0; e < 8; ++e)
            asm volatile("" : "+r"(pa[e >> 2][e & 3]));
        }
        float s[32];
        wgmma_fence();
        if constexpr (PV8 && OKC_QSS && ADDR) {
          const uint32_t kl = klo0 + (uint32_t)(st * (STAGE_BYTES >> 4));
          const uint64_t kd = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | kl;
          const uint64_t kd2 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | (kl + 2u);
          const uint64_t qd2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 2u);
          if constexpr (OKC_QKZ)
            wgmma_m64n64k32_e4m3_ss_z(s, qdesc0, kd);
          else
            wgmma_m64n64k32_e4m3_ss(s, qdesc0, kd, 0);
          wgmma_m64n64k32_e4m3_ss(s, qd2, kd2, 1);
        } else if constexpr (PV8 && OKC_QSS) {
          const uint32_t qaddr = smem_u32(S.q8s) + hk * 4096;
          if constexpr (OKC_QKZ)
            wgmma_m64n64k32_e4m3_ss_z(s, desc_sw64(qaddr), desc_sw128(kaddr));
          else
            wgmma_m64n64k32_e4m3_ss(s, desc_sw64(qaddr), desc_sw128(kaddr), 0);
          wgmma_m64n64k32_e4m3_ss(s, desc_sw64(qaddr + 32), desc_sw128(kaddr + 32), 1);
        } else {
          wgmma_m64n64k32_e4m3(s, qa8[0][0], qa8[0][1], qa8[0][2], qa8[0][3], desc_sw128(kaddr), 0);
          wgmma_m64n64k32_e4m3(s, qa8[1][0], qa8[1][1], qa8[1][2], qa8[1][3], desc_sw128(kaddr + 32), 1);
        }
        wgmma_commit();
        if constexpr (OKC_QKFIRST && !WS && !Cfg<L, FLAT>::S2) {  // (OKC_QKFIRST) the copies for tile i + STAGES - 1
          if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
          issue_idx(i + 2 * STAGES - 2);
          cp_commit();
        }
        if constexpr (PV8 && FLAT && OKC_PVW1) {
          // the previous tile's PV (committed before this QK^T) is done: its P registers are free for the transpose
          // below (the flat kernel's 104-register consumers spilled there) and o / lacc are settled
          wgmma_wait<1>();
#pragma unroll
          for (int e = 0; e < 8; ++e)
            asm volatile("" : "+r"(pa[e >> 2][e & 3]));
          float* od0 = &o[0][0][0];
#pragma unroll
          for (int e = 0; e < 32; ++e)
            reg_fence(od0[e]);
#pragma unroll
          for (int e = 0; e < 4; ++e)
            reg_fence(lacc[e]);
        }
        uint8_t* V16t = V16 + (OKC_PVW ? (i & 1) * 16384 : 0);  // PV reads it asynchronously: double buffer
        const uint32_t v16b = smem_u32(V16t) + hk * 8192;
        // this head's V^T for this tile (PV reads it asynchronously: double buffer per stream)
        uint8_t* vtb =
            ADDR ? vtb_c : S.kvq + ((S2 ? 2 * sid + (jj & 1) : (F2 ? 2 * sid + (cnt2 & 1) : (i & 1))) * 2 + hk) * 4608;
        if constexpr (PV8 && !PTR) {
          if (F2 ? cnt2 == 0 : jj == 0) {  // rows 64..71 of this head's two V^T buffers: e4m3 ones (0x38), so the PV
                                           // wgmma also produces the row sums (after the first barrier: the q staging
                                           // shares this space)
            const int wt = tid & 127;
            *reinterpret_cast<uint2*>(
                S.kvq + ((((S2 || F2) ? 2 * sid : 0) + (wt >> 6)) * 2 + hk) * 4608 + 4096 + (wt & 63) * 8) =
                make_uint2(0x38383838u, 0x38383838u);
          }
        }
        if constexpr (PTR) {
          // the producers build V^T
        } else if constexpr (PV8) {  // meanwhile: this head's V tile -> V^T (FP8, 72 x 64, keys in P-register order: k
                                     // = 4q + 2h + b for
          // key = 8h + 2q + b within each 16-key block), two ldmatrix.trans (b16 pairs) + byte permutes per thread
          const uint32_t vsrc = ADDR ? vsrc0 + st * STAGE_BYTES : smem_u32(S.v + st * STAGE_BYTES);
#pragma unroll
          for (int u = 0; u < (OKC_XP_NOTR ? 0 : 2); ++u) {
            uint32_t r0, r1, r2, r3;
            ldsm_x4_t(
                vsrc + (u ? (OKC_INV2 ? (vld_off0 ^ 32u) : vld_off1) : vld_off0),
                r0,
                r1,
                r2,
                r3);  // (scout: off1 == off0 ^ 32)
            // r0/r1: dims group 2u (h = 0 / 1), r2/r3: dims group 2u+1
            if constexpr (STSM_ON) {
              stsm_x4(
                  smem_u32(vtb) + vst_off + 2048 * u,
                  prmt(r0, r1, vsel0),
                  prmt(r0, r1, vsel1),
                  prmt(r2, r3, vsel0),
                  prmt(r2, r3, vsel1));
            } else {
#pragma unroll
              for (int g2 = 0; g2 < 2; ++g2) {
                const uint32_t R0 = g2 ? r2 : r0, R1 = g2 ? r3 : r1;
                const uint32_t w0 = prmt(R0, R1, vsel0), w1 = prmt(R0, R1, vsel1);
                *reinterpret_cast<uint32_t*>(vtb + vt_off0 + 1024 * (2 * u + g2)) = w0;  // row 16(2u+g2) + 2vw + vr0
                *reinterpret_cast<uint32_t*>(vtb + vt_off1 + 1024 * (2 * u + g2)) =
                    w1;  // row 16(2u+g2) + 2vw + 1 - vr0
              }
            }
          }
          if (!OKC_XP_NOFENCE && !LSYNC && !LSYNCN)
            fence_proxy_async();  // V^T written with st.shared, read by the PV wgmma
        } else {  // meanwhile: this tile's V -> f16 (both heads; in producer mode each warpgroup converts its own head)
          const uint8_t* V = S.v + st * STAGE_BYTES;
          const bool dec = WS && OKC_WGDEC;
          const int wt = tid & 127;
          const int vkey = dec ? (wt >> 1) : ckey;
#pragma unroll
          for (int u = 0; u < 2; ++u) {
            const int c = dec ? (hk * 4 + (wt & 1) * 2 + u) : (2 * cq + u);
            const int hd = c >> 2, fc = (c & 3) * 2;
            const int ckey = vkey;
            const uint4 vb = lds128(V + ckey * ROWB + ((c ^ (ckey & 7)) << 4));
            *reinterpret_cast<uint4*>(V16t + hd * 8192 + ckey * 128 + ((fc ^ (ckey & 7)) << 4)) =
                make_uint4(cvt2(vb.x), cvt2(vb.x >> 16), cvt2(vb.y), cvt2(vb.y >> 16));
            *reinterpret_cast<uint4*>(V16t + hd * 8192 + ckey * 128 + (((fc + 1) ^ (ckey & 7)) << 4)) =
                make_uint4(cvt2(vb.z), cvt2(vb.z >> 16), cvt2(vb.w), cvt2(vb.w >> 16));
          }
          if (OKC_PVW) fence_proxy_async();  // V16 written with st.shared, read by the PV wgmma
        }
        if constexpr (PTR) {
        } else if (LSYNC || LSYNCN) {  // (OKC_LATESYNC / N: fence + barrier just before the PV)
        } else if ((WS && OKC_WGDEC) || PV8)
          wgsync(wgi);  // this head's V16 / V^T ready
        else
          csync<WS, NT>();  // V16 ready
        PROF_MARK(2);
        wgmma_wait<0>();
#pragma unroll
        for (int e = 0; e < 32; ++e)
          reg_fence(s[e]);
        if constexpr (PV8) {
#pragma unroll
          for (int e = 0; e < 8; ++e)
            asm volatile("" : "+r"(pa[e >> 2][e & 3]));
        }
        if constexpr (WS) {  // K (wgmma) and V (conversion) of the stage are consumed
          if (OKC_XP_ARRALL || lane == 0) mbar_arrive(&S.empty[st]);
        }
        if constexpr (PTR) {  // the previous tile's PV is done with its V^T slot
          if (i >= 1 && lane == 0) mbar_arrive(&S.vte[(i - 1) & 1]);
        }
        PROF_MARK(3);

        const bool common_t = OKC_RARE && WS && ADDR && ((uint32_t)i - r_lo <= r_span);
        const int t0 = start + i * TILE;
        const bool interior =
            OKC_XP_NOMASK || common_t ||
            (OKC_IRANGE ? ((uint32_t)i - i_lo <= i_span) : ((t0 >= lo_all) && (t0 + TILE - 1 <= hi_all)));
        if (!interior) {
#pragma unroll
          for (int hf = 0; hf < 2; ++hf) {
            const int pj = seq + 2 * wsub + hf;
            const int vlo = p.window ? max(start, pj - p.window + 1) : start;
            const int vhi = min(end - 1, pj);
#pragma unroll
            for (int nt = 0; nt < 8; ++nt)
#pragma unroll
              for (int e = 0; e < 2; ++e) {
                const int pos = t0 + 8 * nt + 2 * tig + e;
                if (pos < vlo || pos > vhi) s[4 * nt + 2 * hf + e] = -INFINITY;
              }
          }
        }
        // OKC_PCHK: after a segment's first tile the offset test runs on the packed P instead of on 32 row-max steps:
        // an e4m3 byte above 0x78 (P > 256, i.e. a score past the offset + 8) sets bit 7 when 0x07 is added to every
        // byte (P >= 0: no carry between bytes); the (rare) hit moves the offset and repacks that half (see the PV
        // loop)
        constexpr bool PCHK = OKC_PCHK && OKC_LAZYMAX && !OKC_RAWTHR && PV8 && !OKC_EXH8 && !OKC_PROF && !PTR && WS;
        const bool chk = PCHK && !first;
        float mlo = -INFINITY, mhi = -INFINITY;
        if (!chk) {
#pragma unroll
          for (int nt = 0; nt < 8; ++nt) {
            mlo = fmaxf(mlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
            mhi = fmaxf(mhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
          }
        }
        // the threshold check needs no row reduction: any element past the offset + 8 shows in its own thread's
        // partial max; only the (rare) offset move and the first tile reduce over the row's quad
        if (!OKC_RAWTHR && !chk) {
          mlo *= ssc;  // scores -> log2 units (ssc > 0; ssc = 1 when the query was pre-scaled)
          mhi *= ssc;
        }
        float dlo, dhi;
        if (first) {
          if (OKC_LAZYMAX) {
            mlo = quad_max(mlo);
            mhi = quad_max(mhi);
          }
          if (OKC_LAZYMAX && OKC_RAWTHR) {
            mlo *= ssc;
            mhi *= ssc;
          }
          dlo = (mlo == -INFINITY) ? 0.f : mlo;
          dhi = (mhi == -INFINITY) ? 0.f : mhi;
          cr[0] = dlo;
          cr[1] = dhi;
          if (OKC_RAWTHR) {
            thr[0] = (dlo + 8.f) * rssc;
            thr[1] = (dhi + 8.f) * rssc;
          }
          first = false;
        } else {
          dlo = cr[0];
          dhi = cr[1];
          if (!PCHK && __any_sync(
                           0xffffffffu,
                           (OKC_LAZYMAX && OKC_RAWTHR) ? (mlo > thr[0] || mhi > thr[1])
                                                       : (mlo > cr[0] + 8.f || mhi > cr[1] + 8.f))) {
            // rare: a score grew past 2^8 relative to the offset -> move the offset up, rescale the state
            if (OKC_LAZYMAX) {
              mlo = quad_max(mlo);
              mhi = quad_max(mhi);
            }  // (warp-uniform branch: full-mask shuffles)
            if (OKC_LAZYMAX && OKC_RAWTHR) {
              mlo *= ssc;
              mhi *= ssc;
            }
            const float nlo = fmaxf(mlo, cr[0]), nhi = fmaxf(mhi, cr[1]);
            const float a_lo = ex2(cr[0] - nlo), a_hi = ex2(cr[1] - nhi);
            // (the previous tile's PV wgmma completed at this tile's wgmma wait)
#pragma unroll
            for (int t = 0; t < 8; ++t) {
              o[0][t][0] *= a_lo;
              o[0][t][1] *= a_lo;
              o[0][t][2] *= a_hi;
              o[0][t][3] *= a_hi;
            }
            lacc[0] *= a_lo;
            lacc[1] *= a_lo;
            lacc[2] *= a_hi;
            lacc[3] *= a_hi;  // (FP8 PV: the row sums live here too)
            cr[0] = nlo;
            cr[1] = nhi;
            dlo = nlo;
            dhi = nhi;
            if (OKC_RAWTHR) {
              thr[0] = (nlo + 8.f) * rssc;
              thr[1] = (nhi + 8.f) * rssc;
            }
          }
        }
        PROF_MARK(4);
        if constexpr (TURN && OKC_TURN == 1) bar_sync_n(5 + hk, 256);  // my turn for the exponentials
        if constexpr (TURN && OKC_TURN == 2) {  // (2: one offset only: head 1's first exponentials after head 0's)
          if (hk == 1 && jj == 0) bar_sync_n(6, 256);
        }
        if constexpr (PV8) {  // P (e4m3, registers, k-steps of 32 permuted keys) x V^T (e4m3, K-major, 72 columns: 64
                              // dims + 8 copies of
          // the row sum) as an asynchronous wgmma; the next tile's wgmma wait covers it before P, o or V^T are reused
          constexpr bool PK2 = OKC_PK2 && PCHK && PVSPLIT && OKC_PVSPLIT == 1 && !OKC_EXH8 && !OKC_XP_NOEXP &&
                               OKC_EXPPOLY == 0 && !TURN && !PTR;
          if constexpr (PK2) {
            auto pack2 = [&]() {  // both halves of P from the scores (32 independent chains)
#pragma unroll
              for (int kk = 0; kk < 2; ++kk) {
                const float* sv = s + 16 * kk;
                pa[kk][0] = e4m3x4f(
                    ex2(fmaf(sv[0], ssc, -dlo)),
                    ex2(fmaf(sv[1], ssc, -dlo)),
                    ex2(fmaf(sv[4], ssc, -dlo)),
                    ex2(fmaf(sv[5], ssc, -dlo)));
                pa[kk][1] = e4m3x4f(
                    ex2(fmaf(sv[2], ssc, -dhi)),
                    ex2(fmaf(sv[3], ssc, -dhi)),
                    ex2(fmaf(sv[6], ssc, -dhi)),
                    ex2(fmaf(sv[7], ssc, -dhi)));
                pa[kk][2] = e4m3x4f(
                    ex2(fmaf(sv[8], ssc, -dlo)),
                    ex2(fmaf(sv[9], ssc, -dlo)),
                    ex2(fmaf(sv[12], ssc, -dlo)),
                    ex2(fmaf(sv[13], ssc, -dlo)));
                pa[kk][3] = e4m3x4f(
                    ex2(fmaf(sv[10], ssc, -dhi)),
                    ex2(fmaf(sv[11], ssc, -dhi)),
                    ex2(fmaf(sv[14], ssc, -dhi)),
                    ex2(fmaf(sv[15], ssc, -dhi)));
              }
            };
            pack2();
            if (chk) {
              // an e4m3 byte above 0x78 (P > 256: a score past its row's offset + 8) sets bit 7 when 0x07 is added
              constexpr uint32_t PB = OKC_PCHKTEST ? 0x47474747u : 0x07070707u;
              const uint32_t ov = ((pa[0][0] + PB) | (pa[0][1] + PB) | (pa[0][2] + PB) | (pa[0][3] + PB) |
                                   (pa[1][0] + PB) | (pa[1][1] + PB) | (pa[1][2] + PB) | (pa[1][3] + PB)) &
                                  0x80808080u;
              if (__any_sync(0xffffffffu, ov != 0u)) {
                // rare: offsets up to the tile's row maxima, state rescaled (no PV of this tile issued yet; the
                // previous tile's finished at its end), both halves repacked (P <= 1 afterwards: one pass)
                float hlo = -INFINITY, hhi = -INFINITY;
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                  hlo = fmaxf(hlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
                  hhi = fmaxf(hhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
                }
                hlo = quad_max(hlo) * ssc;
                hhi = quad_max(hhi) * ssc;
                const float nlo = fmaxf(hlo, cr[0]), nhi = fmaxf(hhi, cr[1]);
                const float a_lo = ex2(cr[0] - nlo), a_hi = ex2(cr[1] - nhi);
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                  o[0][t][0] *= a_lo;
                  o[0][t][1] *= a_lo;
                  o[0][t][2] *= a_hi;
                  o[0][t][3] *= a_hi;
                }
                lacc[0] *= a_lo;
                lacc[1] *= a_lo;
                lacc[2] *= a_hi;
                lacc[3] *= a_hi;
                cr[0] = nlo;
                cr[1] = nhi;
                dlo = nlo;
                dhi = nhi;
                pack2();
              }
            }
            float* odk = &o[0][0][0];
#pragma unroll
            for (int e = 0; e < 32; ++e)
              reg_fence(odk[e]);
#pragma unroll
            for (int e = 0; e < 4; ++e)
              reg_fence(lacc[e]);
#pragma unroll
            for (int e = 0; e < 8; ++e)
              asm volatile("" : "+r"(pa[e >> 2][e & 3]));
            if constexpr (LSYNC) {  // every warp's V^T for this tile written (and visible to the async proxy)
              fence_proxy_async();
              wgsync(wgi);
            }
            wgmma_fence();
            if constexpr (ADDR) {
              wgmma_m64n72k32_e4m3(odk, lacc, pa[0], vdesc_c);
              wgmma_m64n72k32_e4m3(odk, lacc, pa[1], vdesc_c + 2);
            } else {
              wgmma_m64n72k32_e4m3(odk, lacc, pa[0], desc_sw64(smem_u32(vtb)));
              wgmma_m64n72k32_e4m3(odk, lacc, pa[1], desc_sw64(smem_u32(vtb) + 32));
            }
            wgmma_commit();
          }
#pragma unroll
          for (int kk = 0; kk < (PK2 ? 0 : 2); ++kk) {
            const float* sv = s + 16 * kk;
#define EXQ(x, q) ex2(x)
            bool rchk =
                chk;  // one retry at most: after the offset move every finite P is <= 1 (NaN / garbage scores
                      // would otherwise retrigger the check forever: the SASS oracle's value-perturbing probe hung)
#pragma unroll 1
            for (;;) {  // (OKC_PCHK: repeated once after a rare offset move; otherwise a single pass)
              pa[kk][0] = e4m3x4f(
                  EXQ(fmaf(sv[0], ssc, -dlo), 0),
                  EXQ(fmaf(sv[1], ssc, -dlo), 1),
                  EXQ(fmaf(sv[4], ssc, -dlo), 2),
                  EXQ(fmaf(sv[5], ssc, -dlo), 3));
              pa[kk][1] = e4m3x4f(
                  EXQ(fmaf(sv[2], ssc, -dhi), 0),
                  EXQ(fmaf(sv[3], ssc, -dhi), 1),
                  EXQ(fmaf(sv[6], ssc, -dhi), 2),
                  EXQ(fmaf(sv[7], ssc, -dhi), 3));
              pa[kk][2] = e4m3x4f(
                  EXQ(fmaf(sv[8], ssc, -dlo), 0),
                  EXQ(fmaf(sv[9], ssc, -dlo), 1),
                  EXQ(fmaf(sv[12], ssc, -dlo), 2),
                  EXQ(fmaf(sv[13], ssc, -dlo), 3));
              pa[kk][3] = e4m3x4f(
                  EXQ(fmaf(sv[10], ssc, -dhi), 0),
                  EXQ(fmaf(sv[11], ssc, -dhi), 1),
                  EXQ(fmaf(sv[14], ssc, -dhi), 2),
                  EXQ(fmaf(sv[15], ssc, -dhi), 3));
              if constexpr (!PCHK)
                break;
              else {
                if (!rchk) break;
                {
                  // (OKC_PCHKTEST: test hook, a hit at P > 1 instead of P > 256: exercises the offset move on most
                  // tiles)
                  constexpr uint32_t PB = OKC_PCHKTEST ? 0x47474747u : 0x07070707u;
                  const uint32_t ov =
                      ((pa[kk][0] + PB) | (pa[kk][1] + PB) | (pa[kk][2] + PB) | (pa[kk][3] + PB)) & 0x80808080u;
                  if (!__any_sync(0xffffffffu, ov != 0u)) break;
                  {
                    // rare: a score of this half passed its row's offset + 8: offsets up to the half's row maxima,
                    // state rescaled (half 0's PV wgmma finished first), this half repacked
                    float hlo = fmaxf(
                        fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[4], sv[5])),
                        fmaxf(fmaxf(sv[8], sv[9]), fmaxf(sv[12], sv[13])));
                    float hhi = fmaxf(
                        fmaxf(fmaxf(sv[2], sv[3]), fmaxf(sv[6], sv[7])),
                        fmaxf(fmaxf(sv[10], sv[11]), fmaxf(sv[14], sv[15])));
                    hlo = quad_max(hlo) * ssc;
                    hhi = quad_max(hhi) * ssc;
                    const float nlo = fmaxf(hlo, cr[0]), nhi = fmaxf(hhi, cr[1]);
                    const float a_lo = ex2(cr[0] - nlo), a_hi = ex2(cr[1] - nhi);
                    if (PVSPLIT && (kk == 1 || OKC_PVSPLIT == 2)) {  // (a PV wgmma may still accumulate into o)
                      wgmma_wait<0>();
                      float* odw = &o[0][0][0];
#pragma unroll
                      for (int e = 0; e < 32; ++e)
                        reg_fence(odw[e]);
#pragma unroll
                      for (int e = 0; e < 4; ++e)
                        reg_fence(lacc[e]);
                    }
#pragma unroll
                    for (int t = 0; t < 8; ++t) {
                      o[0][t][0] *= a_lo;
                      o[0][t][1] *= a_lo;
                      o[0][t][2] *= a_hi;
                      o[0][t][3] *= a_hi;
                    }
                    lacc[0] *= a_lo;
                    lacc[1] *= a_lo;
                    lacc[2] *= a_hi;
                    lacc[3] *= a_hi;
                    cr[0] = nlo;
                    cr[1] = nhi;
                    dlo = nlo;
                    dhi = nhi;
                    rchk = false;
                  }
                }
              }
            }  // (pack / check loop)
#undef EXQ
            if constexpr (PVSPLIT) {  // each half of P goes to the tensor cores as soon as it is packed
              float* od = &o[0][0][0];
              if constexpr (LSYNCN) {  // every warp's V^T for this tile written (and visible to the async proxy)
                if (kk == 0) {
                  fence_proxy_async();
                  wgsync(wgi);
                }
              }
              if (kk == 0) {
#pragma unroll
                for (int e = 0; e < 32; ++e)
                  reg_fence(od[e]);
#pragma unroll
                for (int e = 0; e < 4; ++e)
                  reg_fence(lacc[e]);
              }
#pragma unroll
              for (int e = 0; e < 4; ++e)
                asm volatile("" : "+r"(pa[kk][e]));
              wgmma_fence();
              if constexpr (ADDR)
                wgmma_m64n72k32_e4m3(od, lacc, pa[kk], vdesc_c + 2 * kk);
              else
                wgmma_m64n72k32_e4m3(od, lacc, pa[kk], desc_sw64(smem_u32(vtb) + 32 * kk));
              wgmma_commit();
            }
          }
          if constexpr (TURN && OKC_TURN == 1) {  // the other head's turn (head 1 skips its last hand-back)
            if (!(hk == 1 && i == ntiles - 1)) bar_arrive_n(6 - hk, 256);
          }
          if constexpr (TURN && OKC_TURN == 2) {
            if (hk == 0 && jj == 0) bar_arrive_n(6, 256);
          }
          float* od = &o[0][0][0];
          if constexpr (PVSPLIT) {
            if constexpr (OKC_PVSPLIT == 1) {  // done before the next tile (no wgmma in flight across the loop edge)
              wgmma_wait<0>();
#pragma unroll
              for (int e = 0; e < 32; ++e)
                reg_fence(od[e]);
#pragma unroll
              for (int e = 0; e < 4; ++e)
                reg_fence(lacc[e]);
#pragma unroll
              for (int e = 0; e < 8; ++e)
                asm volatile("" : "+r"(pa[e >> 2][e & 3]));
            }
          } else {
#pragma unroll
            for (int e = 0; e < 32; ++e)
              reg_fence(od[e]);
#pragma unroll
            for (int e = 0; e < 4; ++e)
              reg_fence(lacc[e]);
#pragma unroll
            for (int e = 0; e < 8; ++e)
              asm volatile("" : "+r"(pa[e >> 2][e & 3]));
            if constexpr (PTR) mbar_wait_full(&S.vtf[i & 1], (i >> 1) & 1);  // this tile's V^T is written
            wgmma_fence();
            if constexpr (ADDR) {
              wgmma_m64n72k32_e4m3(od, lacc, pa[0], vdesc_c);
              wgmma_m64n72k32_e4m3(od, lacc, pa[1], vdesc_c + 2);
            } else {
              const uint32_t vtaddr = smem_u32(vtb);
              wgmma_m64n72k32_e4m3(od, lacc, pa[0], desc_sw64(vtaddr));
              wgmma_m64n72k32_e4m3(od, lacc, pa[1], desc_sw64(vtaddr + 32));
            }
            wgmma_commit();
            if (OKC_PV8SYNC) {
              wgmma_wait<0>();
#pragma unroll
              for (int e = 0; e < 32; ++e)
                reg_fence(od[e]);
#pragma unroll
              for (int e = 0; e < 4; ++e)
                reg_fence(lacc[e]);
            }
          }  // (!PVSPLIT)
        } else {
#pragma unroll
          for (int ks = 0; ks < 4; ++ks) {
            const uint32_t a0 = ex2h2(fmaf(s[8 * ks], ssc, -dlo), fmaf(s[8 * ks + 1], ssc, -dlo));
            const uint32_t a1 = ex2h2(fmaf(s[8 * ks + 2], ssc, -dhi), fmaf(s[8 * ks + 3], ssc, -dhi));
            const uint32_t a2 = ex2h2(fmaf(s[8 * ks + 4], ssc, -dlo), fmaf(s[8 * ks + 5], ssc, -dlo));
            const uint32_t a3 = ex2h2(fmaf(s[8 * ks + 6], ssc, -dhi), fmaf(s[8 * ks + 7], ssc, -dhi));
            const int mi = lane >> 3;
            const int key = 16 * ks + (mi & 1) * 8 + (lane & 7);
#pragma unroll
            for (int dp = 0; dp < 4; ++dp) {
              uint32_t b0a, b1a, b0b, b1b;
              ldsm_x4_t(v16b + key * 128 + (((2 * dp + (mi >> 1)) ^ (key & 7)) << 4), b0a, b1a, b0b, b1b);
              mma_f16(o[0][2 * dp], a0, a1, a2, a3, b0a, b1a);
              mma_f16(o[0][2 * dp + 1], a0, a1, a2, a3, b0b, b1b);
            }
            mma_f16(lacc, a0, a1, a2, a3, ONES, ONES);
          }
        }
        PROF_MARK(5);
        PROF_TILE;
        if (i == 0) DBG(13);
        if constexpr (F2) {
          i_cur = S.nxt[wgi][(cnt2 + 1) & 1];  // written before this tile's warpgroup barrier
          ++cnt2;
        }
        if constexpr (ADDR) {
          if (++st_c == STAGES) {
            st_c = 0;
            ph_c ^= 1u;
          }
          vtb_c = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(vtb_c) ^ vtb_x);
          vdesc_c ^= vdesc_x;
        }
      }
      PROF_DUMP;
      if constexpr ((OKC_PVW && !OKC_PROF) || PV8) {
        wgmma_wait<0>();
        if constexpr (PV8) {
#pragma unroll
          for (int e = 0; e < 8; ++e)
            asm volatile("" : "+r"(pa[e >> 2][e & 3]));
        }
        {
          float* od = &o[0][0][0];
#pragma unroll
          for (int e = 0; e < 32; ++e)
            reg_fence(od[e]);
#pragma unroll
          for (int e = 0; e < 4; ++e)
            reg_fence(lacc[e]);
        }
      }
      m_r[0] = first ? -INFINITY : cr[0];
      m_r[1] = first ? -INFINITY : cr[1];
      l_r[0] = 0.25f * lacc[0];  // every lane of the quad holds the full row sum; the epilogue quad-sums
      l_r[1] = 0.25f * lacc[2];
      if constexpr (F2) {  // stream 1's warpgroup of each head hands its state to stream 0's (same rows)
        csync<WS, NT>();   // every tile of the segment is consumed: the K stages are free scratch
        float* xs = reinterpret_cast<float*>(S.k) + (hk * 128 + (tid & 127)) * 37;
        if (sid == 1) {
          xs[0] = m_r[0];
          xs[1] = m_r[1];
          xs[2] = l_r[0];
          xs[3] = l_r[1];
#pragma unroll
          for (int t = 0; t < 8; ++t)
#pragma unroll
            for (int e = 0; e < 4; ++e)
              xs[4 + 4 * t + e] = o[0][t][e];
        }
        csync<WS, NT>();
        if (sid == 0) {
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            const float m1 = xs[r], mm = fmaxf(m_r[r], m1);
            const float f0 = (m_r[r] == -INFINITY) ? 0.f : ex2(m_r[r] - mm);
            const float f1 = (m1 == -INFINITY) ? 0.f : ex2(m1 - mm);
            m_r[r] = mm;
            l_r[r] = l_r[r] * f0 + xs[2 + r] * f1;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
              o[0][t][2 * r] = o[0][t][2 * r] * f0 + xs[4 + 4 * t + 2 * r] * f1;
              o[0][t][2 * r + 1] = o[0][t][2 * r + 1] * f0 + xs[4 + 4 * t + 2 * r + 1] * f1;
            }
          }
        }
      }
    }

    DBG(3);
    // ---- merge: rescale to the fixed reference 2^0 and accumulate with FP32 atomics ----
    bool do_red = true;
    if constexpr (Cfg<L, FLAT>::F2) do_red = (warp >> 3) == 0;  // stream 1's state was merged into stream 0
    if (L == 1 && !CONT && !(OKC_NOXCH1 && !M_CL)) {
      // warps 2,3 (second key half) hand their state to warps 0,1 (same heads) through shared memory
      // (OKC_NOXCH1: outside cluster mode both halves add their own rescaled state to the workspace instead)
      cp_wait<0>();
      csync<WS, NT>();
      float* xs = reinterpret_cast<float*>(S.k) + ((warp & 1) * 32 + lane) * 18;
      if (wsub == 1) {
        xs[0] = m_r[0];
        xs[1] = l_r[0];
#pragma unroll
        for (int t = 0; t < 8; ++t) {
          xs[2 + 2 * t] = o[0][t][0];
          xs[3 + 2 * t] = o[0][t][1];
        }
      }
      csync<WS, NT>();
      if (wsub == 0) {
        const float m1 = xs[0], l1 = xs[1];
        const float mm = fmaxf(m_r[0], m1);
        const float f0 = (m_r[0] == -INFINITY) ? 0.f : ex2(m_r[0] - mm);
        const float f1 = (m1 == -INFINITY) ? 0.f : ex2(m1 - mm);
        m_r[0] = mm;
        l_r[0] = l_r[0] * f0 + l1 * f1;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
          o[0][t][0] = o[0][t][0] * f0 + xs[2 + 2 * t] * f1;
          o[0][t][1] = o[0][t][1] * f0 + xs[3 + 2 * t] * f1;
        }
      } else {
        do_red = false;
      }
    }
    if (M_CL) {
      cp_wait<0>();
      csync<WS, NT>();
      float* PB = reinterpret_cast<float*>(S.k);
      float* PL = PB + L * 16 * 64;
      // two tile streams (Cfg::S2): stream 0 writes its rows, then stream 1 (same rows) adds its own
#pragma unroll 1
      for (int ph = 0; ph < (Cfg<L, FLAT>::S2 ? 2 : 1); ++ph) {
        if (ph == 1) csync<WS, NT>();
        const bool mine = !Cfg<L, FLAT>::S2 || (warp >> 3) == ph;
#pragma unroll
        for (int r = 0; r < NROW; ++r) {
          const int mt = r >> 1, hf = r & 1;
          const int j = (L == 1) ? 0 : 2 * (wsub + mt) + hf;
          const int row = j * 16 + hk * 8 + g;
          const float lsum = quad_sum(l_r[r]);
          if (do_red && mine) {
            const float f = (m_r[r] == -INFINITY) ? 0.f : ex2(fminf(m_r[r], 126.f));
            if constexpr (L == 1) {  // permuted dims: n-tile t, column c <-> dim 16*tig + 8*c + t
#pragma unroll
              for (int c = 0; c < 2; ++c)
#pragma unroll
                for (int t4 = 0; t4 < 8; t4 += 4)
                  *reinterpret_cast<float4*>(&PB[row * 64 + 16 * tig + 8 * c + t4]) = make_float4(
                      o[mt][t4][2 * hf + c] * f,
                      o[mt][t4 + 1][2 * hf + c] * f,
                      o[mt][t4 + 2][2 * hf + c] * f,
                      o[mt][t4 + 3][2 * hf + c] * f);
            } else {  // natural dims: n-tile t, column c <-> dim 8*t + 2*tig + c
#pragma unroll
              for (int t = 0; t < 8; ++t) {
                float2* d2 = reinterpret_cast<float2*>(&PB[row * 64 + 8 * t + 2 * tig]);
                const float2 pv = ph ? *d2 : make_float2(0.f, 0.f);
                *d2 = make_float2(pv.x + o[mt][t][2 * hf] * f, pv.y + o[mt][t][2 * hf + 1] * f);
              }
            }
            if (tig == 0) PL[row] = (ph ? PL[row] : 0.f) + lsum * f;
          }
        }
      }
      csync<WS, NT>();
      cluster_finish<L>(p, S, b, pair, n_keys, chunk);
      return true;
    }
    if (do_red) {  // (one branch, not one per row: the post-loop merge runs straight-line from a cold cache)
#pragma unroll
      for (int r = 0; r < NROW; ++r) {
        const int mt = r >> 1, hf = r & 1;
        const int j = (L == 1) ? 0 : 2 * (wsub + mt) + hf;
        const int hh = hk * 8 + g;
        const float lsum = quad_sum(l_r[r]);
        const float f = (m_r[r] == -INFINITY) ? 0.f : ex2(fminf(m_r[r], 126.f));
        float* acc = p.ws_acc + ((ix_t)((bp * p.nc + copy) * L + j) * 16 + hh) * 64;
        if constexpr (L == 1) {
#pragma unroll
          for (int c = 0; c < 2; ++c)
#pragma unroll
            for (int t4 = 0; t4 < 8; t4 += 4)
              red_v4(
                  acc + 16 * tig + 8 * c + t4,
                  o[mt][t4][2 * hf + c] * f,
                  o[mt][t4 + 1][2 * hf + c] * f,
                  o[mt][t4 + 2][2 * hf + c] * f,
                  o[mt][t4 + 3][2 * hf + c] * f);
        } else if constexpr (OKC_RED4) {
          // 16-byte atomics (half the L2 atomic operations of 8-byte ones): lane pairs (tig, tig ^ 1) swap halves so
          // each lane holds 4 consecutive dims: even tig keeps t even, odd tig keeps t odd (dims 8t + 4(tig >> 1) +
          // 0..3)
          const bool odd = tig & 1;
#pragma unroll
          for (int t = 0; t < 8; t += 2) {
            // mine: (t, 2tig..2tig+1) and (t+1, same); partner's: same t's at 2(tig^1)..
            const float a0 = o[mt][t][2 * hf] * f, a1 = o[mt][t][2 * hf + 1] * f;
            const float b0 = o[mt][t + 1][2 * hf] * f, b1 = o[mt][t + 1][2 * hf + 1] * f;
            // even lane sends its t+1 pair, odd lane sends its t pair
            const float s0 = odd ? a0 : b0, s1 = odd ? a1 : b1;
            const float r0 = __shfl_xor_sync(0xffffffffu, s0, 1), r1 = __shfl_xor_sync(0xffffffffu, s1, 1);
            // even lane: t (dims 2tig, 2tig+1, then the partner's); odd lane: t+1 (the partner's, then mine) --
            // selects, one atomic, no branch
            red_v4(
                acc + 8 * (t + (odd ? 1 : 0)) + 4 * (tig >> 1),
                odd ? r0 : a0,
                odd ? r1 : a1,
                odd ? b0 : r0,
                odd ? b1 : r1);
          }
        } else {
#pragma unroll
          for (int t = 0; t < 8; ++t)
            red_v2(acc + 8 * t + 2 * tig, o[mt][t][2 * hf] * f, o[mt][t][2 * hf + 1] * f);
        }
        if (tig == 0) red_f32(p.ws_l + ((bp * p.nc + copy) * L + j) * 16 + hh, lsum * f);
      }
    }
    if (OKC_MRGDBG) DBG(7);  // (debug: reds issued)
    // OKC_MERGE2 (last-CTA finalizes): no per-thread fences; one acq_rel atomic by thread 0 after the CTA barrier
    // releases every thread's reds (cumulativity through bar.sync, as CUTLASS's semaphore release) and acquires the
    // others' for the last CTA's reads
    constexpr bool MRG2 = OKC_MERGE2;  // (the cluster path returned above)
    const bool mode1 = !((FLAT && (L == 8 || OKC_FLATCOOP1C)) && M_COOP) && !(!FLAT && M_COOP);
    // OKC_MERGE3: the same for the cooperative grids (the barrier's arrive is an acq_rel atomic after a CTA barrier)
    if (!((MRG2 && mode1) || (OKC_MERGE3 && !mode1))) gpu_fence();
    csync<WS, NT>();
    if (OKC_MRGDBG) DBG(6);  // (debug: every thread's reds performed)
    if ((FLAT && (L == 8 || OKC_FLATCOOP1C)) && M_COOP) {
      // flat cooperative mode: every request is finalized after all CTAs have merged all their segments
      DBG(4);
    } else if (!FLAT && M_COOP) {
      // ---- all splits of this (request, kv pair) are resident: wait for every split's merge, then each
      // CTA finalizes its own slice of the rows (instead of one CTA doing all of them)
      // (the slice arithmetic first: it does not depend on the merge, so its divisions leave the barrier's chain)
      const int split_idx = (int)blockIdx.x;
      int nact = (OKC_UNEV && (MODE & 3) == 3 && p.unev > 0 && ((n_keys + 63) >> 6) >= 2 * p.n_splits)
                     ? p.n_splits
                     : fdiv_i(n_keys + chunk - 1, chunk);  // splits with keys
      int R = fdiv_i(L * 16 + nact - 1, nact);             // rows per CTA
      // OKC_PINDIV: keep both divisions above the barrier wait (ptxas otherwise sinks them below the spin, where
      // they are first used: scout's v200 census found them after the poll); volatile asm keeps program order
      if (OKC_PINDIV) asm volatile("" : "+r"(nact), "+r"(R));
      if (tid == 0 && (OKC_SENSE || OKC_SENSE2)) {
        // sense-reversing barrier: the last split to arrive resets the key counter and flips this request's flag;
        // the others wait for the flip (no departure counter: no extra atomic round trip after the finalize).
        // OKC_SENSE2: the flag was read in the prologue (it can only flip after every split has arrived)
        int* flag = p.ws_cnt + 24576 + bp;
        int sense;
        if (OKC_SENSE2)
          sense = S.sense;
        else
          asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(sense) : "l"(flag) : "memory");
        const int mine = end - start;
        int old;  // acq_rel: the last arrival synchronizes with every earlier one, then releases the flag
        asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n"
                     : "=r"(old)
                     : "l"(p.ws_cnt + bp), "r"(mine)
                     : "memory");
        if (old + mine == n_keys) {
          p.ws_cnt[bp] = 0;
          asm volatile("st.release.gpu.global.s32 [%0], %1;\n" ::"l"(flag), "r"(sense ^ 1) : "memory");
        } else {
          int v;
          SPIN_T0;
          for (;;) {
            asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(flag) : "memory");
            if (v != sense) break;
            SPIN_CHECK;
            __nanosleep(64);
          }
        }
      } else if (tid == 0 && OKC_PARITY) {
        // two key counters alternating per launch (parity = this slot's epoch, read in the prologue): the last split
        // to arrive resets the OTHER counter (unused until the next launch) and bumps the epoch, so nobody needs a
        // departure counter (no atomic round trip at the very end of the kernel)
        const int ep = S.sense;
        int* c = p.ws_cnt + ((ep & 1) ? 12288 : 8192) + bp;
        const int mine = end - start;
        int old;
        if constexpr (OKC_MERGE3)
          asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(c), "r"(mine) : "memory");
        else
          old = atomicAdd(c, mine);
        if (old + mine == n_keys) {
          p.ws_cnt[((ep & 1) ? 8192 : 12288) + bp] = 0;
          p.ws_cnt[24576 + bp] = ep + 1;
        } else {
          int v;
          SPIN_T0;
          for (;;) {
            asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(c) : "memory");
            if (v >= n_keys) break;
            SPIN_CHECK;
            __nanosleep(64);
          }
        }
      } else if (tid == 0) {
        atomicAdd(p.ws_cnt + bp, end - start);
        int v;
        SPIN_T0;
        for (int spin = 0;; ++spin) {
          asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt + bp) : "memory");
          if (v >= n_keys) break;
          SPIN_CHECK;
          if (OKC_SPINDBG && spin > (1 << 20)) {  // debug builds: report and give up instead of hanging
            printf(
                "coop wait stuck: block (%d,%d,%d) bp %d counter %d n_keys %d start %d end %d\n",
                blockIdx.x,
                blockIdx.y,
                blockIdx.z,
                bp,
                v,
                n_keys,
                start,
                end);
            break;
          }
          __nanosleep(64);
        }
      }
      csync<WS, NT>();
      DBG(4);
      const int r_lo = split_idx * R, r_hi = min(L * 16, r_lo + R);
      const int part = tid & 7;
      for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {  // warp-uniform trip count (shuffles below)
        const int rr = rbase + (tid >> 3);
        const bool act = rr < r_hi;
        const int j = act ? rr >> 4 : 0, hh = act ? rr & 15 : 0;
        const uint4 graw =
            act ? *reinterpret_cast<const uint4*>(
                      p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
                : make_uint4(0, 0, 0, 0);
        float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float lsum = 0.f;
        sum_copies<L>(p, bp, j, hh, part, act, y, lsum);
        const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
        float ss = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          y[e] = pr8(y[e] * inv);
          ss += y[e] * y[e];
        }
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
        uint4 ov;
        uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 gt = __bfloat1622float2(g2[e]);
          const float s0 = sigm(gt.x), s1 = sigm(gt.y);
          __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
          ow[e] = *reinterpret_cast<uint32_t*>(&r2);
        }
        if (act)
          *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
      }
      if (!OKC_SENSE && !OKC_SENSE2 && !OKC_PARITY) {
        csync<WS, NT>();
        if (tid == 0) {  // the last CTA out resets both counters (every CTA has left the wait by then)
          const int old = atomicAdd(p.ws_cnt + 16384 + bp, 1);
          if (old + 1 == nact) {
            p.ws_cnt[bp] = 0;
            p.ws_cnt[16384 + bp] = 0;
          }
        }
      }
      DBG(5);
    } else {
      if (tid == 0) {
        const int mine = end - start;
        int old;
        if constexpr (MRG2)
          asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n"
                       : "=r"(old)
                       : "l"(p.ws_cnt + bp), "r"(mine)
                       : "memory");
        else
          old = atomicAdd(p.ws_cnt + bp, mine);
        S.flag = (old + mine == n_keys);
      }
      csync<WS, NT>();
      DBG(4);
      if (S.flag) {
        if constexpr (!MRG2) gpu_fence();
        DBG(14);

        // ---- last CTA: sum the copies, normalize, rmsnorm * sigmoid(gate), store; reset the workspace ----
        if (p.nc == 1) {
          fin_nc1<L, NT>(p, b, pair, bp, vscale, 0);
        } else {
          const int part = tid & 7;
          for (int rr = tid >> 3; rr < L * 16; rr += NT / 8) {
            const int j = rr >> 4, hh = rr & 15;
            float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            float lsum = 0.f;
            // gate row in flight with the copies (one L2 round trip per row instead of two)
            const uint4 graw = *reinterpret_cast<const uint4*>(
                p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
            sum_copies<L>(p, bp, j, hh, part, true, y, lsum);
            const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
            float ss = 0.f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              y[e] = pr8(y[e] * inv);
              ss += y[e] * y[e];
            }
            ss = oct_sum(ss);
            const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
            const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
            uint4 ov;
            uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const float2 gt = __bfloat1622float2(g2[e]);
              const float s0 = sigm(gt.x), s1 = sigm(gt.y);
              __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
              ow[e] = *reinterpret_cast<uint32_t*>(&r2);
            }
            *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
          }
        }
        if (tid == 0) p.ws_cnt[bp] = 0;
        DBG(5);
        if (p.dbg && tid == 0)
          p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 6] = 1;
      }
    }
    if constexpr (CONT)
      csync<WS, NT>();  // consumers' shared memory is reused by the next segment
    else
      __syncthreads();  // shared memory is reused by the next segment
  }
  return true;
}

// Flat grids whose CTAs are all resident: once every CTA has merged all its segments (grid-wide count),
// each CTA finalizes its own slice of all requests' rows (sum the copies, normalize, rmsnorm * gate, store,
// zero the workspace). Runs on the NT consumer threads; the last CTA out resets the two counters.

}  // namespace
