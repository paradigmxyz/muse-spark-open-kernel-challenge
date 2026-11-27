/**
 * \brief Fused decode / verify attention for MuseSpark over SGLang's paged FP8 KV cache.
 *
 * One launch per layer and step: QK RMSNorm, RoPE, FP8 cache write, split-KV attention, merge, and the
 * output's per-head RMSNorm times sigmoid(gate). q_len 1 (decode) and q_len 8 (verify, sm_90a only).
 */
// Portions derived from Apache-2.0 licensed submissions, notices retained:
//   alygg77/okc-muse-spark-kernels kernels/muse_decode_layer.py (commit 6cae49a), submitted by alygg77 under the
//   Apache License 2.0 with this notice retained; patched by team keell0renz;
//   keell0renz/muse-open-kernel-challenge kernels/muse_decode_layer.py (commit 8e30e1b), Apache-2.0;
//   Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e), licensed under the
//   Apache License 2.0.

#include "segment.cuh"

namespace {

template <int L, bool WS, int NT>
__device__ __forceinline__ void flat_finalize(const Params& p, const int* sense_s) {
  const int tid = threadIdx.x;
  pdl_wait();  // a CTA without segments has not waited yet (the gate rows are qkv)
  const int G = gridDim.x * gridDim.y * gridDim.z;
  const int c = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  int* cnt = p.ws_cnt + 30000;
  if constexpr (!OKC_MERGE3) gpu_fence();  // (OKC_MERGE3: thread 0's acq_rel arrive releases the CTA's reds)
  csync<WS, NT>();
  constexpr bool PAR = OKC_PARITY;
  if (tid == 0 && PAR) {
    // two grid counters alternating per launch (parity = the epoch thread 0 read at kernel start): the last CTA
    // to arrive resets the other counter and bumps the epoch; no departure counter at the end of the kernel
    cp_wait<0>();
    const int ep = *reinterpret_cast<const volatile int*>(sense_s);
    int* ac = p.ws_cnt + 30020 + (ep & 1);
    int old;
    if constexpr (OKC_MERGE3)
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(ac) : "memory");
    else
      old = atomicAdd(ac, 1);
    if (old + 1 == G) {
      p.ws_cnt[30020 + ((ep & 1) ^ 1)] = 0;
      p.ws_cnt[30022] = ep + 1;
      if (OKC_W0ENABLE) {  // the per-SM rank registration (read by every CTA at kernel start, before arriving here)
        cnt[2] = 0;
        cnt[3] = 0;
        for (int k = 0; k < 8; ++k)
          p.ws_cnt[30030 + k] = 0;
        for (int i = 0; i < G / 2 && i < 1700; ++i)
          p.ws_cnt[31000 + i] = 0;
      }
    } else {
      int v;
      SPIN_T0;
      for (;;) {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(ac) : "memory");
        if (v >= G) break;
        SPIN_CHECK;
        __nanosleep(64);
      }
    }
  } else if (tid == 0 && OKC_SENSE) {  // sense-reversing grid barrier (flag at cnt[8]): no departure counter
    int sense;
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(sense) : "l"(cnt + 8) : "memory");
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(cnt) : "memory");
    if (old + 1 == G) {
      cnt[0] = 0;
      asm volatile("st.release.gpu.global.s32 [%0], %1;\n" ::"l"(cnt + 8), "r"(sense ^ 1) : "memory");
    } else {
      int v;
      SPIN_T0;
      for (;;) {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(cnt + 8) : "memory");
        if (v != sense) break;
        SPIN_CHECK;
        __nanosleep(64);
      }
    }
  } else if (tid == 0) {
    atomicAdd(cnt, 1);
    int v;
    SPIN_T0;
    for (;;) {
      asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(cnt) : "memory");
      if (v >= G) break;
      SPIN_CHECK;
      __nanosleep(64);
    }
  }
  csync<WS, NT>();
  const int pairs = p.Hkv >> 1;
  const int rows = p.B * pairs * L * 16;
  const int R = fdiv_i(rows + G - 1, G);
  const int r_lo = c * R, r_hi = min(rows, r_lo + R);
  const float vscale = __ldg(p.v_scale);
  const int part = tid & 7;
  for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {  // warp-uniform trip count (shuffles below)
    const int r = rbase + (tid >> 3);
    const bool act = r < r_hi;
    const int bp = act ? r / (L * 16) : 0, rr = act ? r % (L * 16) : 0;
    const int j = rr >> 4, hh = rr & 15;
    const int b = (pairs == 1) ? bp : fdiv_i(bp, pairs), pair = bp - b * pairs;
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
    if (act) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
  }
  if (!OKC_SENSE && !PAR) {
    csync<WS, NT>();
    if (tid == 0) {
      const int old = atomicAdd(cnt + 1, 1);
      if (old + 1 == G) {
        cnt[0] = 0;
        cnt[1] = 0;
        cnt[2] = 0;  // weighted partition: arrivals, placement flag, per-SM ranks
        cnt[3] = 0;
        for (int i = 0; i < G / 2 && i < 1700; ++i)
          p.ws_cnt[31000 + i] = 0;
      }
    }
  }
}

template <int L, bool FLAT, int MODE = 0>
__global__ void __launch_bounds__(Cfg<L, FLAT>::NTX, Cfg<L, FLAT>::MINB) attn_kernel(const __grid_constant__ Params p) {
  constexpr int NT = Cfg<L, FLAT>::NT;
  constexpr int STAGES = Cfg<L, FLAT>::STAGES;
  constexpr int IDX_SLOTS = 2 * STAGES;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  // 1024-byte aligned base: the 128B-swizzled tiles must start on swizzle-pattern boundaries (wgmma)
  Smem<L, FLAT>& S = *reinterpret_cast<Smem<L, FLAT>*>(smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u));
  const int pair = blockIdx.z;
  DBG(0);
  if (p.pf_chunk && threadIdx.x == 0) {
    const uint8_t* src = p.pf + (size_t)(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * p.pf_chunk;
    for (unsigned o = 0; o < p.pf_chunk; o += 32768u) {
      const unsigned n = min(32768u, p.pf_chunk - o);
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src + o), "r"(n) : "memory");
    }
  }
  if (!FLAT) {
    // grid (n_splits, B): request b, split s of its window / context
    const int split = blockIdx.x, b = blockIdx.y;
    // OKC_SPEC (MODE | 8 builds, chosen by the host for one request with page size 1): SGLang's FA3 backend builds
    // page_table = req_to_token[req_pool_indices, :max_seq_len_k] (sglang/srt/layers/attention/
    // flashattention_backend.py, init_forward_metadata: decode / target-verify paths), so with one request its row
    // is exactly seq_len + q_len entries wide. The page table's width is a shape: speculate seq = width - q_len and
    // issue the window's page indices in the same trip as cache_seqlens; the real length is checked (segment) before
    // the indices are used for any K/V address or any softmax work, and a miss re-runs everything with the real one
    const int seq_ld = __ldg(p.seq_lens + b) - L;
    constexpr bool SPEC = (MODE & 8) != 0;
    int seq = SPEC ? p.max_pages - L : seq_ld;
    for (;;) {
      const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
      const int n_keys = seq + L - lo;
      int chunk = fdiv_i(n_keys + p.n_splits - 1, p.n_splits);
      chunk = (chunk + 15) & ~15;
      // plain split-KV: whole tiles per split (the per-CTA tile count is what costs); trailing splits may get no keys:
      // they skip the workspace merge (the merge counts keys, the cooperative finalize counts the splits with keys).
      // Not for clusters (an empty cluster CTA still runs the cluster epilogue: measured slower)
      if ((MODE & 3) == 0 ? p.cs <= 1 : (MODE & 3) != 2) {
        const int ntl = ((n_keys + 63) >> 6) + p.n_splits - 1;
        // OKC_MAGICDIV: ceil(2^32 / n_splits) from the host (exact for ntl < 2^20, n_splits <= 1024): one IMAD.HI
        // instead of the ~20-instruction fdiv_i on the once-path (scout's census)
        if constexpr (OKC_MAGICDIV)
          chunk = (p.ns_magic ? (int)__umulhi((unsigned)ntl, p.ns_magic) : ntl) << 6;
        else
          chunk = fdiv_i(ntl, p.n_splits) << 6;
      }
      int start = lo + split * chunk;
      int end = min(seq + L, start + chunk);
      // OKC_UNEV: splits beyond the SM count share an SM with an earlier split, which gets the warp schedulers'
      // priority: the first-wave splits take w0/1024 of a second-wave split's tiles (only when every split still gets
      // at least one tile, so all splits have keys and the cooperative finalize counts all of them)
      const int unev_tiles = (n_keys + 63) >> 6;
      const bool unev = OKC_UNEV && (MODE & 3) == 3 && p.unev > 0 && unev_tiles >= 2 * p.n_splits;
      if (unev) {
        const int H = p.unev;
        const long long wn = (long long)p.w0 * min(p.n_splits, H) + 1024LL * max(0, p.n_splits - H);
        const long long w_s = (long long)p.w0 * min(split, H) + 1024LL * max(0, split - H);
        const long long w_e = (long long)p.w0 * min(split + 1, H) + 1024LL * max(0, split + 1 - H);
        start = lo + (int)(unev_tiles * w_s / wn) * 64;
        end = min(seq + L, lo + (int)(unev_tiles * w_e / wn) * 64);
      }
      if (start >= end) {
        if (SPEC && seq != seq_ld) {
          seq = seq_ld;
          continue;
        }  // (OKC_SPEC: an empty split only on the real length)
        if ((MODE & 3) == 0
                ? p.cs > 1
                : (MODE & 3) == 2) {  // still part of its cluster: contributes an empty partial, finalizes its slice
          pdl_wait();                 // (the gate rows are qkv)
          cluster_stage_gate<L>(p, S, b, pair);
          if (threadIdx.x == 0) cp_async4(smem_u32(&S.scl[1]), p.v_scale);
          cp_commit();
          float* PB = reinterpret_cast<float*>(S.k);
          float* PL = PB + L * 16 * 64;
          for (int e = threadIdx.x; e < L * 16 * 64; e += NT)
            PB[e] = 0.f;
          for (int e = threadIdx.x; e < L * 16; e += NT)
            PL[e] = 0.f;
          cp_wait<0>();
          __syncthreads();
          cluster_finish<L>(p, S, b, pair, n_keys, chunk);
        }
        return;
      }
      if (segment<L, FLAT, 0, MODE>(
              p,
              S,
              b,
              pair,
              split == 0,
              start,
              end,
              seq,
              n_keys,
              split - fdiv_i(split, p.nc) * p.nc,
              chunk,
              0,
              SPEC ? seq_ld : seq))
        return;
      seq = seq_ld;  // (OKC_SPEC miss: today's path with the real length)
    }
  }
  if constexpr (FLAT && (L == 8 || OKC_FLATCOOP1C) && OKC_PARITY) {
    if (p.coop && threadIdx.x == 0) {  // the grid barrier's epoch, long before it is needed
      cp_async4(smem_u32(&S.sense), p.ws_cnt + 30022);
      cp_commit();
    }
  }
  // OKC_W0EARLY: the per-SM registration's atomics go out from warp 1 while warp 0 builds the prefix sums
  const bool w0on =
      OKC_W0ENABLE && p.coop && p.resident && p.w0 != 1024 && gridDim.y * gridDim.z == 1 && (gridDim.x & 1) == 0;
  // OKC_W0L1: the same uneven per-SM shares for the non-cooperative (q_len 1) flat grids. No grid barrier ends those,
  // so the registration state is generation-tagged: a monotonic launch counter picks one of two state copies, and
  // the launch's last registrant clears the other copy (the previous launch's) for the next launch
  const bool w0g = OKC_W0L1 && OKC_W0ENABLE && !p.coop && p.resident && p.w0 != 1024;
  int w0g_rank = 2, w0g_par = 0, w0g_gen = 0;
  unsigned w0_smid = 0;
  int w0_rank = 0;
  if (OKC_W0EARLY && w0on && threadIdx.x == 32) {
    asm volatile("mov.u32 %0, %%smid;" : "=r"(w0_smid));
    const int Gx = gridDim.x;
    w0_rank = ((int)w0_smid < Gx / 2) ? atomicAdd(p.ws_cnt + 31000 + w0_smid, 1) : 2;
    if (w0_rank >= 2 || OKC_W0FORCEBAD) atomicExch(p.ws_cnt + 30003, 1);
    if (OKC_W0BID && w0_rank < 2) p.ws_cnt[31200 + 2 * w0_smid + w0_rank] = (int)blockIdx.x + 1;
    gpu_fence();
    atomicAdd(p.ws_cnt + (OKC_W0SPREAD ? 30030 + (blockIdx.x & 7) : 30002), 1);  // (8 counters: no single hot address)
  }
  if (w0g && threadIdx.x == 32) {
    unsigned smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    const int Gx = gridDim.x;
    const unsigned og = (unsigned)atomicAdd(p.ws_cnt + 32000, 1);  // launch generation (G registrants per launch)
    w0g_gen = (int)(og / (unsigned)Gx);
    w0g_par = w0g_gen & 1;
    if (og % (unsigned)Gx == (unsigned)Gx - 1) {  // the launch's last registrant: clear the copy the next launch uses
      for (int i = 0; i < Gx / 2; ++i)
        p.ws_cnt[32010 + (w0g_par ^ 1) * 136 + i] = 0;
      p.ws_cnt[32002 + (w0g_par ^ 1)] = 0;
    }
    w0g_rank = ((int)smid < Gx / 2) ? atomicAdd(p.ws_cnt + 32010 + w0g_par * 136 + smid, 1) : 2;
    if (w0g_rank >= 2 || OKC_W0FORCEBAD) atomicExch(p.ws_cnt + 32002 + w0g_par, 1);
    if (w0g_rank < 2) p.ws_cnt[32300 + 2 * smid + w0g_rank] = (int)blockIdx.x + 1;
    __threadfence();
    atomicAdd(p.ws_cnt + 32001, 1);  // registered (monotonic: launch g is complete at (g + 1) * G)
    w0g_rank = (w0g_rank & 3) | ((int)smid << 2);
  }
  // grid (G): CTA c takes keys [c*T/G, (c+1)*T/G) of all requests' keys laid end to end (equal work)
  // OKC_FPART: warp 0 computes the key range and the segment list right after its prefix sums (one request per lane)
  constexpr bool fpart = OKC_FPART && L == 1 && !OKC_W0ENABLE && !OKC_W0L1 && OKC_WSPLIT == 500 && !OKC_BALPART &&
                         !OKC_SWAPHALF && !OKC_DYN;  // (compile time: no run-time branch in the main flow)
  if constexpr (OKC_EARLYBAR && L == 1 && Cfg<L, FLAT>::WS && !OKC_CONT && !OKC_PTR) {
    if (threadIdx.x == 32) {  // the first segment's stage barriers (segment() skips its init for that segment)
      for (int st = 0; st < Cfg<L, FLAT>::STAGES; ++st) {
        mbar_init_n(&S.full[st], Cfg<L, FLAT>::NP);
        mbar_init_n(&S.empty[st], Cfg<L, FLAT>::F2 ? 8 : (OKC_XP_ARRALL ? Cfg<L, FLAT>::NT : Cfg<L, FLAT>::NT / 32));
      }
      mbar_fence_init();
    }
  }
  if (threadIdx.x < 32) {
    int run = 0;
    int incl_l = 0, n_l = 0, seq_l = 0;
    for (int b0 = 0; b0 < p.B; b0 += 32) {
      const int b = b0 + (int)threadIdx.x;
      int n = 0;
      if (b < p.B) {
        const int seq = __ldg(p.seq_lens + b) - L;
        const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
        n = seq + L - lo;
        seq_l = seq;
      }
      int incl = n;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int t = __shfl_up_sync(0xffffffffu, incl, o);
        if ((int)threadIdx.x >= o) incl += t;
      }
      if (b < p.B) S.cum[b + 1] = run + incl;
      run += __shfl_sync(0xffffffffu, incl, 31);
      incl_l = incl;
      n_l = n;
    }
    if (threadIdx.x == 0) S.cum[0] = 0;
    if (fpart && p.B > 32) {  // many requests: the generic partition by lane 0 (after the whole prefix sum)
      __syncwarp();
      if (threadIdx.x == 0) {
        constexpr int SEGKF = (L == 8) ? OKC_SEGK8 : OKC_SEGK1;
        const int64_t Tg = (int64_t)S.cum[p.B] + (SEGKF > 0 ? (int64_t)(p.B - 1) * SEGKF : 0);
        int csg = (int)((int64_t)blockIdx.x * Tg / gridDim.x), ceg = (int)((int64_t)(blockIdx.x + 1) * Tg / gridDim.x);
        if (SEGKF > 0) {
          auto vmapg = [&](int v) -> int {
            int lo_b = 0, hi_b = p.B - 1;
            while (lo_b < hi_b) {
              const int mid = (lo_b + hi_b + 1) >> 1;
              if (S.cum[mid] + mid * SEGKF <= v)
                lo_b = mid;
              else
                hi_b = mid - 1;
            }
            return min(v - lo_b * SEGKF, S.cum[lo_b + 1]);
          };
          csg = vmapg(csg);
          ceg = vmapg(ceg);
        }
        int b = 0, n = 0;
        while (S.cum[b + 1] <= csg)
          ++b;
        for (; b < p.B && S.cum[b] < ceg && n < MAXSEG; ++b) {
          S.seg[n][0] = b;
          S.seg[n][1] = max(csg, S.cum[b]) - S.cum[b];
          S.seg[n][2] = min(ceg, S.cum[b + 1]) - S.cum[b];
          ++n;
        }
        S.nseg = n;
        S.fcs = csg;
        S.fce = ceg;
      }
    } else if (fpart) {  // (one iteration above: lane b holds cum[b + 1] = incl_l, cum[b] = incl_l - n_l; lanes >= B: n
                         // = 0)
      const unsigned FULL = 0xffffffffu;
      const int lane_f = (int)threadIdx.x;
      constexpr int SEGKF = (L == 8) ? OKC_SEGK8 : OKC_SEGK1;
      const int excl = incl_l - n_l;
      const int64_t Tf = (int64_t)__shfl_sync(FULL, incl_l, 31) + (SEGKF > 0 ? (int64_t)(p.B - 1) * SEGKF : 0);
      const int cf = blockIdx.x, Gf = gridDim.x;
      int csf = (int)((int64_t)cf * Tf / Gf), cef = (int)((int64_t)(cf + 1) * Tf / Gf);
      if (SEGKF > 0) {  // virtual -> real: the last request whose virtual start (cum[b] + b * SEGK) is <= v
        const int vstart = excl + lane_f * SEGKF;
        const unsigned ms = __ballot_sync(FULL, lane_f < p.B && vstart <= csf);
        const unsigned me = __ballot_sync(FULL, lane_f < p.B && vstart <= cef);
        const int bs = 31 - __clz(ms), be = 31 - __clz(me);  // (lane 0 always qualifies: virtual start 0)
        const int is = __shfl_sync(FULL, incl_l, bs), ie = __shfl_sync(FULL, incl_l, be);
        csf = min(csf - bs * SEGKF, is);
        cef = min(cef - be * SEGKF, ie);
      }
      // segment list: the requests with cum[b + 1] > cs and cum[b] < ce (a contiguous run of lanes)
      const bool in = lane_f < p.B && incl_l > csf && excl < cef;
      const unsigned mi = __ballot_sync(FULL, in);
      const int rank = __popc(mi & ((1u << lane_f) - 1u));
      if (in && rank < MAXSEG) {
        S.seg[rank][0] = lane_f;
        S.seg[rank][1] = max(csf, excl) - excl;
        S.seg[rank][2] = min(cef, incl_l) - excl;
      }
      if (lane_f == 0) {
        S.nseg = min(__popc(mi), MAXSEG);
        S.fcs = csf;
        S.fce = cef;
      }
      if (OKC_PTPF && mi != 0u && csf < cef) {  // the first segment's first STAGES tiles of page indices toward L2
        const int b0 = __ffs(mi) - 1;
        const int seqb = __shfl_sync(FULL, seq_l, b0), exb = __shfl_sync(FULL, excl, b0),
                  inb = __shfl_sync(FULL, incl_l, b0);
        const int lob = p.window ? max(0, seqb + 1 - p.window) : 0;
        const int s0 = max(csf, exb) - exb + lob, s1 = min(cef, inb) - exb + lob;
        const int cend = min(min(s1, seqb), s0 + Cfg<L, FLAT>::STAGES * TILE);
        if (cend > s0) {
          const long long e0 = (long long)b0 * p.max_pages + (s0 >> p.lp);
          const long long e1 = (long long)b0 * p.max_pages + ((cend - 1) >> p.lp);
          const long long l0 = e0 >> 5, l1 = e1 >> 5;  // 128-byte lines of int32 page indices
          if (l0 + lane_f <= l1) asm volatile("prefetch.global.L2 [%0];" ::"l"(p.page_table + ((l0 + lane_f) << 5)));
        }
      }
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) FPRO_STAMP(40);
  const int64_t T0 = S.cum[p.B];
  // OKC_SEGK: every request boundary costs a CTA that crosses it a whole extra segment (q staging, pipeline refill,
  // merge: ~7 us at q_len 8), so the shares are cut in a virtual key space with SEGK keys inserted before each
  // request after the first, then mapped back (a CTA crossing a boundary gets SEGK fewer real keys)
  constexpr int SEGK = (L == 8) ? OKC_SEGK8 : OKC_SEGK1;
  const int64_t T = T0 + (SEGK > 0 ? (int64_t)(p.B - 1) * SEGK : 0);
  const int c = blockIdx.x, G = gridDim.x;
  // (OKC_SWAPHALF, experiment: the first-dispatched half of the grid takes the second half of the keys)
  const int cpart = (OKC_SWAPHALF && (G & 1) == 0) ? (c + (G >> 1)) % G : c;
  int cs, ce;
  if constexpr (fpart) {  // (OKC_FPART: computed by warp 0)
    cs = S.fcs;
    ce = S.fce;
  } else {
    cs = (int)((int64_t)cpart * T / G);
    ce = (int)((int64_t)(cpart + 1) * T / G);
  }  // (a float-estimate + correction
  // version without the 64-bit division call measured slower: q_len 1 b16 full +3 us, likely code layout)
  if (OKC_WSPLIT != 500 && (G & 1) == 0 && gridDim.y * gridDim.z == 1) {
    // CTAs c and c + G/2 are dispatched to the same SM, and the first one dispatched runs faster: give the first
    // half of the grid OKC_WSPLIT per mille of the keys
    const int64_t Th = T * OKC_WSPLIT / 1000, H = G >> 1;
    if (c < H) {
      cs = (int)((int64_t)c * Th / H);
      ce = (int)((int64_t)(c + 1) * Th / H);
    } else {
      cs = (int)(Th + (int64_t)(c - H) * (T - Th) / H);
      ce = (int)(Th + (int64_t)(c + 1 - H) * (T - Th) / H);
    }
  }
  int vc = c;
  if (w0on) {
    // The two CTAs sharing an SM do not progress equally (the first one dispatched gets more issue slots), so
    // give the first one a larger share: slot 2 * SM + arrival rank. Every CTA waits until all have registered;
    // any SM with more than two (another kernel holding SMs) falls back to the even split.
    if (threadIdx.x == (OKC_W0EARLY ? 32 : 0)) {
      unsigned smid = w0_smid;
      int* reg = p.ws_cnt + 31000;
      int* arrive = p.ws_cnt + 30002;
      int* bad = p.ws_cnt + 30003;
      int rank = w0_rank;
      if (!OKC_W0EARLY) {
        asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
        rank = ((int)smid < G / 2) ? atomicAdd(reg + smid, 1) : 2;
        if (rank >= 2 || OKC_W0FORCEBAD) atomicExch(bad, 1);  // (OKC_W0FORCEBAD: test the even-split fallback)
        if (OKC_W0BID && rank < 2) p.ws_cnt[31200 + 2 * smid + rank] = c + 1;  // who took this SM's slot
        gpu_fence();
        atomicAdd(OKC_W0SPREAD ? p.ws_cnt + 30030 + (c & 7) : arrive, 1);
      }
      int v;
      SPIN_T0;
      if (OKC_W0SPREAD) {  // every CTA registered: counter k holds the CTAs c with c % 8 == k
        for (int k = 0; k < 8; ++k) {
          const int need = (G - k + 7) >> 3;
          for (;;) {
            asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt + 30030 + k) : "memory");
            if (v >= need) break;
            SPIN_CHECK;
          }
        }
      } else {
        for (;;) {
          asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(arrive) : "memory");
          if (v >= G) break;
          SPIN_CHECK;
        }
      }
      asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(bad) : "memory");
      if (OKC_W0BID && !v) {  // rank by blockIdx order on the SM (the lower index gets the issue-slot priority)
        int other;
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n"
                     : "=r"(other)
                     : "l"(p.ws_cnt + 31200 + 2 * smid + (rank ^ 1))
                     : "memory");
        rank = (other > 0 && other - 1 < c) ? 1 : 0;
      }
      S.vidx = v ? -1 : (int)(smid * 2 + rank);
    }
    __syncthreads();
    if (S.vidx >= 0) {
      vc = S.vidx;
      const int64_t sp = vc >> 1, r = vc & 1;
      cs = (int)(T * (2048 * sp + r * p.w0) / (1024LL * G));
      ce = (int)(T * (2048 * sp + (r ? 2048 : p.w0)) / (1024LL * G));
    }
  }
  if (w0g) {
    if (threadIdx.x == 32) {
      const unsigned smid = (unsigned)w0g_rank >> 2;
      int rank = w0g_rank & 3;
      int v;
      const unsigned need = ((unsigned)w0g_gen + 1u) * (unsigned)G;
      SPIN_T0;
      for (;;) {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt + 32001) : "memory");
        if ((int)((unsigned)v - need) >= 0) break;
        SPIN_CHECK;
      }
      asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt + 32002 + w0g_par) : "memory");
      if (!v) {
        int other;
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n"
                     : "=r"(other)
                     : "l"(p.ws_cnt + 32300 + 2 * smid + (rank ^ 1))
                     : "memory");
        rank = (other > 0 && other - 1 < c) ? 1 : 0;
      }
      S.vidx = v ? -1 : (int)(smid * 2 + rank);
    }
    __syncthreads();
    if (S.vidx >= 0) {
      vc = S.vidx;
      const int64_t sp = vc >> 1, r = vc & 1;
      cs = (int)(T * (2048 * sp + r * p.w0) / (1024LL * G));
      ce = (int)(T * (2048 * sp + (r ? 2048 : p.w0)) / (1024LL * G));
    }
  }
  if (SEGK > 0 && !fpart) {  // virtual -> real key positions
    auto vmap = [&](int v) -> int {
      int lo_b = 0, hi_b = p.B - 1;  // the last request whose virtual start is <= v
      while (lo_b < hi_b) {
        const int mid = (lo_b + hi_b + 1) >> 1;
        if (S.cum[mid] + mid * SEGK <= v)
          lo_b = mid;
        else
          hi_b = mid - 1;
      }
      return min(v - lo_b * SEGK, S.cum[lo_b + 1]);
    };
    cs = vmap(cs);
    ce = vmap(ce);
  }
  if (!(OKC_DYN && Cfg<L, FLAT>::WS) && cs >= ce) {
    if constexpr (L == 8 || OKC_FLATCOOP1C) {
      if (p.coop) {  // still part of the grid-wide finalize
        if constexpr (Cfg<L, FLAT>::WS) {
          if (threadIdx.x < Cfg<L, FLAT>::NT) flat_finalize<L, true, Cfg<L, FLAT>::NT>(p, &S.sense);
        } else {
          flat_finalize<L, false, Cfg<L, FLAT>::NTX>(p, &S.sense);
        }
      }
    }
    return;
  }
  if constexpr (Cfg<L, FLAT>::WS && OKC_TMAPG && OKC_PGCONT && (L == 1 || OKC_TMAPG8)) {
    // OKC_PGCONT: the page-index TMA ring's barriers set up once per launch; slots and phases continue across this
    // CTA's segments (no per-segment re-init of an mbarrier an earlier async copy completed)
    if (threadIdx.x == Cfg<L, FLAT>::NT) {
      for (int st = 0; st < 4; ++st)
        mbar_init_n(&S.pbar[st], 1);
      S.pgc = 0;
      mbar_fence_init();
    }
    __syncthreads();
  }
  if constexpr (Cfg<L, FLAT>::WS && OKC_CONT) {  // continuous pipeline: stage barriers set up once per launch
    if (threadIdx.x == 0) {
      for (int st = 0; st < Cfg<L, FLAT>::STAGES; ++st) {
        mbar_init_n(&S.full[st], Cfg<L, FLAT>::NP);
        mbar_init_n(&S.empty[st], OKC_XP_ARRALL ? Cfg<L, FLAT>::NT : Cfg<L, FLAT>::NT / 32);
      }
      mbar_fence_init();
    }
  }
  // segment list in shared memory (keeps the per-segment loop state out of registers)
  if (threadIdx.x == 0 && !fpart) {
    int b = 0, n = 0;
    while (S.cum[b + 1] <= cs)
      ++b;
    for (; b < p.B && S.cum[b] < ce && n < MAXSEG; ++b) {
      S.seg[n][0] = b;
      S.seg[n][1] = max(cs, S.cum[b]) - S.cum[b];
      S.seg[n][2] = min(ce, S.cum[b + 1]) - S.cum[b];
      ++n;
    }
    S.nseg = n;
  }
  if (!fpart) __syncthreads();  // (OKC_FPART: warp 0 wrote the list before the barrier above)
  if (threadIdx.x == 0) FPRO_STAMP(41);
  const int nseg = S.nseg;
  auto run_segments = [&](auto role) {
    constexpr int R = decltype(role)::value;
    int tb = 0;
#pragma unroll 1
    for (int k = 0; k < nseg; ++k) {
      const int b = S.seg[k][0];
      const int seq = __ldg(p.seq_lens + b) - L;
      const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
      const int n_keys = seq + L - lo;
      const int s0 = S.seg[k][1] + lo, s1 = S.seg[k][2] + lo;
      const bool lead = OKC_SEGDBG && p.dbg && threadIdx.x == 0 && k < 2;
      const int dbase = (blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 16 + 4 * k;
      if (lead) {
        p.dbg[dbase] = gtime();
        p.dbg[dbase + 2] = s1 - s0;
        p.dbg[dbase + 3] = b;
      }
      if (s0 < s1) {
        segment<L, FLAT, R>(
            p,
            S,
            b,
            pair,
            s0 == lo,
            s0,
            s1,
            seq,
            n_keys,
            vc - fdiv_i(vc, p.nc) * p.nc,
            0,
            OKC_CONT ? tb : 0,
            0,
            OKC_EARLYBAR && L == 1 && Cfg<L, FLAT>::WS && !OKC_CONT && !OKC_PTR && k == 0);
        tb += (s1 - s0 + TILE - 1) / TILE;
      }
      if (lead) p.dbg[dbase + 1] = gtime();
    }
    if constexpr (R == 1 && OKC_CONT) cp_wait<0>();  // the producer leaves with its copies landed
  };
  if constexpr (Cfg<L, FLAT>::WS) {
    // separate code for the two roles, so the producer warpgroup can hand its registers to the consumers
    if (threadIdx.x >= Cfg<L, FLAT>::NT) {
      if constexpr (OKC_SETMAXNREG) asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::PREGS));
      run_segments(std::integral_constant<int, 1>());
    } else {
      if constexpr (OKC_SETMAXNREG) asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::CREGS));
      run_segments(std::integral_constant<int, 2>());
      if constexpr (L == 8 || OKC_FLATCOOP1C) {
        if (p.coop) flat_finalize<L, true, Cfg<L, FLAT>::NT>(p, &S.sense);
      }
    }
  } else {
    run_segments(std::integral_constant<int, 0>());
    if constexpr (FLAT && (L == 8 || OKC_FLATCOOP1C)) {
      if (p.coop) flat_finalize<L, false, Cfg<L, FLAT>::NTX>(p, &S.sense);
    }
  }
}

}  // namespace

namespace sglang {

// One launch: picks the instance for the plan (flat, or split-KV with or without whole-tile splits).
template <int L>
void launch_muse_spark_decode(const Params& p, dim3 grid, cudaStream_t stream) {
  typedef void (*KernFn)(const Params);
  static const KernFn k_split = attn_kernel<L, false, 1>;  // plain split-KV, the last CTA finalizes
  static const KernFn k_one = attn_kernel<L, false, 5>;    // plain split-KV, at most one tile per split
  static const KernFn k_flat = attn_kernel<L, true>;       // equal key shares over all requests (full layers)
  const int sm_f = (int)sizeof(Smem<L, true>) + 1024, sm_n = (int)sizeof(Smem<L, false>) + 1024;
  static bool init = false;
  if (!init) {
    for (KernFn k : {k_split, k_one})
      host::RuntimeCheck(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n) == cudaSuccess);
    host::RuntimeCheck(cudaFuncSetAttribute(k_flat, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_f) == cudaSuccess);
    init = true;
  }
  KernFn kern = p.flat ? k_flat : k_split;
  if (!p.flat) {
    // whole tiles per split, and at least as many splits as the longest request's tiles (sliding: window + L - 1 keys)
    const long long kmax = p.window ? std::min<long long>((long long)p.window + L - 1, (long long)p.max_pages * p.P)
                                    : (long long)p.max_pages * p.P;
    if (OKC_TCHUNK && (long long)p.n_splits * 64 >= kmax) kern = k_one;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = dim3(p.flat ? Cfg<L, true>::NTX : Cfg<L, false>::NTX, 1, 1);
  cfg.dynamicSmemBytes = p.flat ? sm_f : sm_n;
  cfg.stream = stream;
  const cudaError_t err = cudaLaunchKernelEx(&cfg, kern, p);
  host::RuntimeCheck(err == cudaSuccess, "muse_spark_decode_attention launch failed: ", cudaGetErrorString(err));
}

/**
 * \brief Fused decode / verify attention of one MuseSpark layer over a paged FP8 KV cache.
 *
 * Per token block (q_len new tokens per request): per-head RMSNorm of q and k, RoPE from the model's table,
 * FP8 cache write of the new k / v, split-KV attention with FP8 queries, the split merge, and the output's
 * weightless per-head RMSNorm times sigmoid(gate).
 *
 * \param qkv [B * q_len, >= (2 * Hq + 2 * Hkv) * 64] bf16, rows q | k | v | gate (unit inner stride)
 * \param cache_seqlens [B] int32, cached tokens plus q_len per request
 * \param positions [B * q_len] int64, RoPE positions (read only with cos_sin)
 * \param cache_loc [B * q_len] int64, cache row of each new token
 * \param k_cache, v_cache [rows, Hkv * 64] e4m3 bytes, rows = pages * page_size
 * \param page_table [B, max_pages] int32, physical page of each logical page
 * \param cos_sin [max_pos, 64] fp32 (cos | sin), or none for layers without RoPE
 * \param kv_scale [2] fp32: k_scale, v_scale (cache value = e4m3 * scale)
 * \param out [B * q_len, Hq * 64] bf16
 * \param ws_acc, ws_l, ws_cnt split-merge workspace (fp32, fp32, int32), zero on entry and left zero
 */
void muse_spark_decode_attention(
    tvm::ffi::TensorView qkv,
    tvm::ffi::TensorView cache_seqlens,
    tvm::ffi::TensorView positions,
    tvm::ffi::TensorView cache_loc,
    tvm::ffi::TensorView k_cache,
    tvm::ffi::TensorView v_cache,
    tvm::ffi::TensorView page_table,
    tvm::ffi::Optional<tvm::ffi::TensorView> cos_sin,
    tvm::ffi::TensorView kv_scale,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView ws_acc,
    tvm::ffi::TensorView ws_l,
    tvm::ffi::TensorView ws_cnt,
    int64_t q_len,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t page_size,
    int64_t window,
    int64_t n_splits,
    int64_t flat,
    int64_t nc,
    double scale_log2) {
  using namespace host;
  const auto is = [](const tvm::ffi::TensorView& t, DLDataTypeCode code, int bits) {
    return t.dtype().code == code && t.dtype().bits == bits;
  };
  const int64_t B = cache_seqlens.size(0), T = B * q_len;
  const int64_t Hq = num_q_heads, Hkv = num_kv_heads;
  RuntimeCheck(q_len == 1 || (q_len == 8 && OKC_SM90), "q_len 8 needs the sm_90a build");
  RuntimeCheck(Hq == 8 * Hkv && Hkv % 2 == 0 && (Hkv & (Hkv - 1)) == 0, "need 8 query heads per KV head, KV pairs");
  RuntimeCheck(page_size > 0 && (page_size & (page_size - 1)) == 0, "page size must be a power of two");
  RuntimeCheck(B > 0 && B <= MAXB && B * (Hkv / 2) <= 4096, "batch out of range");
  RuntimeCheck(n_splits >= 1 && n_splits <= 1024, "n_splits out of range");
  RuntimeCheck(
      qkv.device().device_type == kDLCUDA && is(qkv, kDLBfloat, 16) && qkv.ndim() == 2 && qkv.size(0) == T &&
          qkv.stride(1) == 1 && qkv.size(1) >= (2 * Hq + 2 * Hkv) * 64,
      "qkv");
  RuntimeCheck(is(cache_seqlens, kDLInt, 32) && cache_seqlens.is_contiguous(), "cache_seqlens");
  RuntimeCheck(is(cache_loc, kDLInt, 64) && cache_loc.is_contiguous() && cache_loc.size(0) >= T, "cache_loc");
  RuntimeCheck(
      is(page_table, kDLInt, 32) && page_table.ndim() == 2 && page_table.size(0) == B && page_table.is_contiguous(),
      "page_table");
  RuntimeCheck(
      k_cache.dtype().bits == 8 && v_cache.dtype().bits == 8 && k_cache.is_contiguous() && v_cache.is_contiguous() &&
          k_cache.numel() == v_cache.numel() && k_cache.numel() % (Hkv * 64) == 0,
      "k_cache / v_cache");
  RuntimeCheck(k_cache.numel() / (Hkv * 64) < (1LL << 31), "cache rows must fit in 31 bits");
  RuntimeCheck(is(kv_scale, kDLFloat, 32) && kv_scale.numel() == 2 && kv_scale.is_contiguous(), "kv_scale");
  RuntimeCheck(is(out, kDLBfloat, 16) && out.is_contiguous() && out.numel() == T * Hq * 64, "out");
  RuntimeCheck(is(ws_acc, kDLFloat, 32) && is(ws_l, kDLFloat, 32) && is(ws_cnt, kDLInt, 32), "workspace");
  RuntimeCheck(ws_cnt.numel() >= 32768 && ws_l.numel() * 64 <= ws_acc.numel(), "workspace");
  RuntimeCheck(B * (Hkv / 2) * nc * q_len * 16 <= ws_l.numel(), "workspace too small for the plan");
  RuntimeCheck(
      !OKC_OFF32 || (ws_acc.numel() < (1LL << 31) && qkv.size(0) * qkv.stride(0) < (1LL << 31) &&
                     out.numel() < (1LL << 31) && page_table.numel() < (1LL << 31)),
      "32-bit offsets");
  if (cos_sin.has_value()) {
    const auto& t = cos_sin.value();
    RuntimeCheck(is(t, kDLFloat, 32) && t.ndim() == 2 && t.size(1) == 64 && t.is_contiguous(), "cos_sin");
    RuntimeCheck(is(positions, kDLInt, 64) && positions.is_contiguous() && positions.size(0) >= T, "positions");
  }

  Params p;
  std::memset(&p, 0, sizeof(p));
  p.qkv = static_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.seq_lens = static_cast<const int*>(cache_seqlens.data_ptr());
  p.cache_loc = static_cast<const int64_t*>(cache_loc.data_ptr());
  p.k_cache = static_cast<uint8_t*>(k_cache.data_ptr());
  p.v_cache = static_cast<uint8_t*>(v_cache.data_ptr());
  p.page_table = static_cast<const int*>(page_table.data_ptr());
  p.k_scale = static_cast<const float*>(kv_scale.data_ptr());
  p.v_scale = p.k_scale + 1;
  p.rope = cos_sin.has_value() ? 1 : 0;
  p.cos_sin = p.rope ? static_cast<const float*>(cos_sin.value().data_ptr()) : nullptr;
  p.positions = p.rope ? static_cast<const int64_t*>(positions.data_ptr()) : nullptr;
  p.out = static_cast<__nv_bfloat16*>(out.data_ptr());
  p.ws_acc = static_cast<float*>(ws_acc.data_ptr());
  p.ws_l = static_cast<float*>(ws_l.data_ptr());
  p.ws_cnt = static_cast<int*>(ws_cnt.data_ptr());
  p.B = (int)B;
  p.Hq = (int)Hq;
  p.Hkv = (int)Hkv;
  p.P = (int)page_size;
  while ((1 << p.lp) < p.P)
    ++p.lp;
  p.max_pages = (int)page_table.size(1);
  p.window = (int)window;
  p.n_splits = (int)n_splits;
  p.flat = (int)flat;
  p.nc = (int)nc;
  p.cs = 0;
  p.ncl = 1;
  p.ns_magic = n_splits >= 2 ? (unsigned)(((1ull << 32) + (uint64_t)n_splits - 1) / (uint64_t)n_splits) : 0u;
  p.ld_qkv = (int)qkv.stride(0);
  p.row_bytes = (int)(Hkv * 64);
  while ((1 << p.lrb) < p.row_bytes)
    ++p.lrb;
  p.off32 = (k_cache.numel() < (1LL << 32)) ? 1 : 0;  // larger caches: 64-bit offsets
  p.scale_log2 = (float)scale_log2;
  p.w0 = 1024;
  const dim3 grid((unsigned)n_splits, flat ? 1u : (unsigned)B, (unsigned)(Hkv / 2));
  const cudaStream_t stream = LaunchKernel::resolve_device(qkv.device());
  if (q_len == 1) {
    launch_muse_spark_decode<1>(p, grid, stream);
  } else {
#if OKC_SM90
    launch_muse_spark_decode<8>(p, grid, stream);
#endif
  }
}

}  // namespace sglang
