#pragma once

namespace sglang::muse_moe_w4a16 {

constexpr int L2_T = 256, L2_RB = 128, L2_NRB1 = 8192 / L2_RB, L2_NRB2 = 4096 / L2_RB, L2_NST = 64;
constexpr int L2_XB = L2_T * 128, L2_WKB = 8 * 2048, L2_SKB = 8 * 256, L2_WSLOT = L2_WKB + L2_SKB;
constexpr int L2_HDR = 2048;
constexpr int L2_MAXE = 64, L2_META_OFS = 64, L2_META_FT = 128, L2_META_SCAL = 192, L2_META_WORDS = 256;
constexpr size_t L2_TILE_EL = (size_t)64 * L2_T * 64;  // bf16 per tile in xs / inter: [64 k-chunks][256][64]

template <int NSX, int NSW> constexpr size_t l2_smem_bytes() { return 1024 + L2_HDR + (size_t)NSX * L2_XB + (size_t)NSW * L2_WSLOT; }


// Even tiles: an expert's c routed rows form q = ceil(c / 64) row blocks spread over nt = ceil(q / 4) tiles, bigger
// tiles first (5 -> 3 + 2, 9 -> 3 + 3 + 3). Packed as b = blocks per tile, r = tiles with b + 1 blocks, h = r * (b + 1);
// l2_split maps a row index to (tile, row in tile). even = 0 gives 256-row tiles and one remainder tile.
SGL_MOE_DEVI int l2_sp(int c, int even) {
  const int q = (c + 63) >> 6, nt = max((q + 3) >> 2, 1), b = even ? q / nt : 4, r = even ? q - b * nt : 0;
  return r * (b + 1) << 16 | r << 8 | b;
}

SGL_MOE_DEVI int2 l2_split(int idx, int sp) {
  const int b = sp & 255, r = sp >> 8 & 255, h = sp >> 16, j = idx >> 6, u = j < h;
  const int k = (u ? 0 : r) + __float2int_rz(__fdividef((u ? j : j - h) + 0.5f, u ? b + 1 : b));
  return make_int2(k, idx - 64 * (k * b + min(k, r)));
}

#ifdef SGL_MUSE_MOE_SM90A
// One wgmma m64n(64 * NQ)k16 per k16 step instead of NQ m64n64k16; L2_P1..L2_P4 spell out its operand lists.
#define L2_F4(i) "+f"(acc[i]), "+f"(acc[i + 1]), "+f"(acc[i + 2]), "+f"(acc[i + 3])
#define L2_F16(i) L2_F4(i), L2_F4(i + 4), L2_F4(i + 8), L2_F4(i + 12)
#define L2_F64(i) L2_F16(i), L2_F16(i + 16), L2_F16(i + 32), L2_F16(i + 48)
#define L2_D(t) "%" #t "0,%" #t "1,%" #t "2,%" #t "3,%" #t "4,%" #t "5,%" #t "6,%" #t "7,%" #t "8,%" #t "9,"
#define L2_P1 L2_D() L2_D(1) L2_D(2) "%30,%31"
#define L2_P2 L2_P1 ",%32,%33,%34,%35,%36,%37,%38,%39," L2_D(4) L2_D(5) "%60,%61,%62,%63"
#define L2_P3 L2_P2 ",%64,%65,%66,%67,%68,%69," L2_D(7) L2_D(8) "%90,%91,%92,%93,%94,%95"
#define L2_P4 L2_P3 ",%96,%97,%98,%99," L2_D(10) L2_D(11) "%120,%121,%122,%123,%124,%125,%126,%127"
#define L2_WG(m, n) \
  if constexpr (NQ == m) \
    asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n" #n "k16.f32.bf16.bf16 {" L2_P##m \
                 "}, {%128,%129,%130,%131}, %132, p, 1, 1, 0; }" : L2_F64(0), L2_F64(64) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
template <int NQ> SGL_MOE_DEVI void l2_wgmma_wide(float (&acc)[128], const u32 (&a)[4], u64 desc) {
  L2_WG(1, 64) L2_WG(2, 128) L2_WG(3, 192) L2_WG(4, 256)
}
template <int O> SGL_MOE_DEVI void l2_wgmma_n64(float (&acc)[128], const u32 (&a)[4], u64 desc) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {" L2_P1
               "}, {%32,%33,%34,%35}, %36, p, 1, 1, 0; }" : L2_F16(O), L2_F16(O + 16) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

template <int NSX, int NSW, int NQ>
SGL_MOE_DEVI void l2_mainloop(float (&acc)[128], unsigned char* xst, const unsigned char* wst, u64* xb, u64* wb, int& s, u32& ph,
                             int& ws, u32& wph, int warp, int lane) {
#pragma unroll
  for (int i = 0; i < 32 * NQ; ++i) acc[i] = 0.f;
  u32 afr[2][4];
  int prev = -1, wprev = -1, wcur = 0, wnext = ws;
  mbar_wait(smem_addr(&wb[ws]), wph);
  if (++ws == NSW) { ws = 0; wph ^= 1; }
  const unsigned char* wsb_n = wst + wnext * L2_WSLOT;
  uint4 wq_n = *reinterpret_cast<const uint4*>(wsb_n + warp * 2048 + lane * 16);
  uint2 sv_n = *reinterpret_cast<const uint2*>(wsb_n + L2_WKB + warp * 256 + lane * 8);
  for (int kc = 0; kc < 16; ++kc) {
    wcur = wnext;
    const unsigned char* wsb = wsb_n;
    const uint2 sv = sv_n;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const uint4 wq = wq_n;
      const u32 sw = kk < 2 ? sv.x : sv.y;
      const u32 sg = (kk & 1) ? scale_of<2>(sw) : scale_of<0>(sw), sg8 = (kk & 1) ? scale_of<3>(sw) : scale_of<1>(sw);
      constexpr int XG = NQ == 1 ? 4 : NQ == 2 ? 2 : 1;  // narrow tiles: one X stage holds XG consecutive 64-wide k chunks
      const int xu = kk & (XG - 1);
      const u64 d0 = wg_desc(smem_addr(xst + s * L2_XB + xu * (L2_XB / XG)));
      int sn = s; u32 phn = ph;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const u32 q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
        u32(&a)[4] = afr[j & 1];
        dequant(q, sg, sg8, a[0], a[1], a[2], a[3]);
        wg_fence();
        l2_wgmma_wide<NQ>(acc, a, d0 + 2 * j);
        wg_commit();
        if (j == 2 && (kk < 3 || kc < 15)) {
          if (xu == XG - 1) {
            if (++sn == NSX) { sn = 0; phn ^= 1; }
            mbar_sleep(smem_addr(&xb[sn]), phn);
          }
          if (kk < 3) {
            wq_n = *reinterpret_cast<const uint4*>(wsb + warp * 2048 + (kk + 1) * 512 + lane * 16);
          } else {
            wnext = ws;
            mbar_wait(smem_addr(&wb[ws]), wph);
            if (++ws == NSW) { ws = 0; wph ^= 1; }
            wsb_n = wst + wnext * L2_WSLOT;
            wq_n = *reinterpret_cast<const uint4*>(wsb_n + warp * 2048 + lane * 16);
            sv_n = *reinterpret_cast<const uint2*>(wsb_n + L2_WKB + warp * 256 + lane * 8);
          }
        }
        wg_wait<1>();
        if (j == 0 && lane == 0) {
          if (xu == 0 && prev >= 0) mbar_arrive(smem_addr(&xb[NSX + prev]));
          if (kk == 0 && wprev >= 0) mbar_arrive(smem_addr(&wb[NSW + wprev]));
        }
      }
      if (xu == XG - 1) { prev = s; s = sn; ph = phn; }
    }
    wprev = wcur;
  }
  wg_wait<0>();
  if (lane == 0) mbar_arrive(smem_addr(&wb[NSW + wcur]));  // the epilogue does not read weights
#pragma unroll
  for (int i = 0; i < 32 * NQ; ++i) asm volatile("" : "+f"(acc[i])::"memory");
}

// One 16-byte global store (the compiler splits the plain uint4 store of a shuffled value into four 4-byte stores).
SGL_MOE_DEVI void l2_st16(void* p, const uint4 v) {
  asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

SGL_MOE_DEVI uint4 l2_xpose(const uint4 S, int lane, int x) {
  const int j = lane & 7, gb = lane & 24, lc = j ^ x;
  u32 d0 = 0, d1 = 0, d2 = 0, d3 = 0;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int si = (k + (j >> 1)) & 3, c = ((lc & 3) - k) & 3;
    const u32 got = __shfl_sync(0xffffffffu, si == 0 ? S.x : si == 1 ? S.y : si == 2 ? S.z : S.w, gb + 2 * c + (lc >> 2));
    d0 = c == 0 ? got : d0; d1 = c == 1 ? got : d1; d2 = c == 2 ? got : d2; d3 = c == 3 ? got : d3;
  }
  return make_uint4(d0, d1, d2, d3);
}

// n / d rounded to nearest, by the fast path of div.rn.f32 (refined reciprocal, one remainder step) without its range check
// and slow-path branch. ok is false unless 1 <= d <= 2^20 and |n| is in [2^-60, 2^60] or n = +0: inside that range the
// quotient, the reciprocal and the remainder are normal numbers and the result is the correctly rounded n / d.
SGL_MOE_DEVI float l2_div_fast(float n, float d, bool& ok) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
  const float e = __fmaf_rn(-d, r, 1.f), r1 = __fmaf_rn(r, e, r);
  const float q0 = __fmaf_rn(n, r1, 0.f), rem = __fmaf_rn(-d, q0, n);
  const u32 nb = __float_as_uint(n), ab = nb & 0x7fffffffu, db = __float_as_uint(d);
  ok = (db - 0x3f800000u <= 0x0a000000u) & ((ab - 0x21800000u <= 0x3c000000u) | (nb == 0u));
  return __fmaf_rn(r1, rem, q0);
}

template <int NSX, int NSW>
__device__ __forceinline__ void l2_body(const Params& P) {
  extern __shared__ __align__(128) unsigned char smem[];
  unsigned char* base = smem + ((1024u - (smem_addr(smem) & 1023u)) & 1023u);
  u64* bars = reinterpret_cast<u64*>(base);         // X ring: full[NSX] at 0, empty[NSX] at 64
  u64* wbars = reinterpret_cast<u64*>(base + 128);  // weight ring: full[NSW] at 128, empty[NSW] at 192
  u64* ifull = reinterpret_cast<u64*>(base + 256);
  u64* iempty = reinterpret_cast<u64*>(base + 272);
  u64* epi = reinterpret_cast<u64*>(base + 288);
  u64* sfree = reinterpret_cast<u64*>(base + 320);
  int* s_last_cta = reinterpret_cast<int*>(base + 352);
  volatile int* iring = reinterpret_cast<volatile int*>(base + 356);
  int* scal = reinterpret_cast<int*>(base + 368);
  StageInfo* info = reinterpret_cast<StageInfo*>(base + 400);
  int2* sinfo = reinterpret_cast<int2*>(base + 1536);
  float* gsm = reinterpret_cast<float*>(base + 704);  // 3 x L2_MAXE global scales (gate, up, down) x 256
  int* ssp = reinterpret_cast<int*>(base + 1600);
  unsigned char* xst = base + L2_HDR;
  unsigned char* wst = xst + NSX * L2_XB;
  const int4* tiles = P.g_tiles;
  const u16* pair_tok = P.g_pair_tok;
  constexpr int NSIG = 4;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, M = P.M;
  if (tid < 6) scal[tid] = P.g_meta[L2_META_SCAL + tid];
  if (tid < 3 * L2_MAXE) {
    const int e = tid % L2_MAXE, kind = tid / L2_MAXE;
    float v = 0.f;
    if (e < 32) v = kind == 0 ? P.gs13_gate[e] : (kind == 1 ? P.gs13_up[e] : P.gs2[e]);
    else if (e < P.ne) v = kind == 0 ? P.gs13_gate_c[e - 32] : (kind == 1 ? P.gs13_up_c[e - 32] : P.gs2_c[e - 32]);
    gsm[tid] = v * 256.f;
    if (tid < P.ne) ssp[tid] = l2_sp(P.g_meta[tid], 1);
  }
  if (tid == 0) {
    *s_last_cta = 0;
    for (int s = 0; s < NSX; ++s) { mbar_init(smem_addr(&bars[s]), 1); mbar_init(smem_addr(&bars[NSX + s]), 8); }
    for (int s = 0; s < NSW; ++s) { mbar_init(smem_addr(&wbars[s]), 1); mbar_init(smem_addr(&wbars[NSW + s]), 8); }
    for (int s = 0; s < 2; ++s) { mbar_init(smem_addr(&ifull[s]), 1); mbar_init(smem_addr(&iempty[s]), 2); }
    for (int s = 0; s < NSIG; ++s) { mbar_init(smem_addr(&epi[s]), 8); mbar_init(smem_addr(&sfree[s]), 1); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  __syncthreads();

  if (warp < 8 && P.fc_rows) {
    // FC row copy. Each token's ids and pair indices are loaded together, the owner-offset and first-tile tables sit in
    // X ring stage 0 (idle until every CTA's copy is in, ctr[3]), so the scatter below waits on no global load.
    int* smeta = reinterpret_cast<int*>(xst);
    if (tid < 64) smeta[tid] = P.g_meta[P.meta_ofs + tid];
    else if (tid < 128) smeta[tid] = P.g_meta[L2_META_FT + tid - 64];
    consumer_sync();
    const int tb = (int)((long long)M * blockIdx.x / gridDim.x), te = (int)((long long)M * (blockIdx.x + 1) / gridDim.x);
    for (int t0 = tb; t0 < te; t0 += 4) {
      uint4 val[4][2]; int ev[4][8], ix[4][8], od[4];
      bool hit[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int t = t0 + r;
        hit[r] = false;
        if (t < te) {
          const int4 a = __ldg(reinterpret_cast<const int4*>(P.local_ids) + 2 * t), b = __ldg(reinterpret_cast<const int4*>(P.local_ids) + 2 * t + 1);
          const int4 c = __ldg(reinterpret_cast<const int4*>(P.g_pair_idx) + 2 * t), d = __ldg(reinterpret_cast<const int4*>(P.g_pair_idx) + 2 * t + 1);
          ev[r][0] = a.x; ev[r][1] = a.y; ev[r][2] = a.z; ev[r][3] = a.w; ev[r][4] = b.x; ev[r][5] = b.y; ev[r][6] = b.z; ev[r][7] = b.w;
          ix[r][0] = c.x; ix[r][1] = c.y; ix[r][2] = c.z; ix[r][3] = c.w; ix[r][4] = d.x; ix[r][5] = d.y; ix[r][6] = d.z; ix[r][7] = d.w;
        } else {
#pragma unroll
          for (int sl = 0; sl < 8; ++sl) { ev[r][sl] = -1; ix[r][sl] = 0; }
        }
#pragma unroll
        for (int sl = 0; sl < 8; ++sl) hit[r] |= (unsigned)ev[r][sl] < (unsigned)P.ne;
      }
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int t = t0 + r;
        od[r] = (t / P.fc_rows) << 28 | (t % P.fc_rows) * 8;
        if (hit[r]) {
          const uint4* srow = reinterpret_cast<const uint4*>(P.fc_x[t / P.fc_rows] + (size_t)(t % P.fc_rows) * 4096);
#pragma unroll
          for (int h = 0; h < 2; ++h) val[r][h] = __ldg(srow + tid + 256 * h);
        }
      }
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        if (!hit[r]) continue;
#pragma unroll
        for (int sl = 0; sl < 8; ++sl) {
          const int e = ev[r][sl];
          if ((unsigned)e >= (unsigned)P.ne) continue;
          const int idx = ix[r][sl];
          const int2 kr = l2_split(idx, ssp[e]);
          const int ri = kr.y;
          if (P.fc_own && tid == 0) reinterpret_cast<int*>(P.y_bf16)[smeta[e] + idx] = od[r] + sl;
          u16* dtile = P.xs + (size_t)(smeta[64 + e] + kr.x) * L2_TILE_EL;
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int ch = tid + 256 * h;
            l2_st16(dtile + ((size_t)(ch >> 3) * L2_T + ri) * 64 + (ch & 7) * 8, l2_xpose(val[r][h], lane, ri & 7));
          }
        }
      }
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // stage 0 is written by the X ring's bulk copies later
    consumer_sync();
    if (tid == 0) red_release_add(P.ctr + 3, 1);
  } else if (warp < 8) {
    const int np_all = scal[3], ntl = scal[0];
    const int pb = (int)((long long)np_all * blockIdx.x / gridDim.x);
    const int pe = (int)((long long)np_all * (blockIdx.x + 1) / gridDim.x);
    int tile = 0;
    if (pb < pe && ntl > 1) {
      int lo_t = 0, hi_t = ntl - 1;
      while (lo_t < hi_t) {
        const int mid = (lo_t + hi_t + 1) >> 1;
        if (tiles[mid].y <= pb) lo_t = mid; else hi_t = mid - 1;
      }
      tile = lo_t;
    }
    for (int pg = pb; pg < pe; pg += 4) {
      uint4 val[4][2]; int tl[4], ri[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int p = pg + r;
        tl[r] = 0; ri[r] = 0;
        if (p < pe) {
          while (tile + 1 < ntl && tiles[tile + 1].y <= p) ++tile;
          tl[r] = tile; ri[r] = p - tiles[tile].y;
          const int tk = pair_tok[p];
          const u16* srow = P.x + (size_t)tk * 4096;
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int ch = tid + 256 * h, c64 = ch >> 3, lc = (ch & 7) ^ (ri[r] & 7);
            u32 v[4];
#pragma unroll
            for (int e2 = 0; e2 < 4; ++e2) {
              const int qp = lc * 8 + e2 * 2, jj = qp >> 4, pp = qp & 15;
              v[e2] = __ldg(reinterpret_cast<const unsigned int*>(srow + c64 * 64 + 16 * ((pp & 7) >> 1) + 4 * jj + ((pp >> 3) << 1)));
            }
            val[r][h] = make_uint4(v[0], v[1], v[2], v[3]);
          }
        }
      }
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        if (pg + r < pe) {
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int ch = tid + 256 * h;
            u16* dtile = P.xs + (size_t)tl[r] * L2_TILE_EL;
            *reinterpret_cast<uint4*>(dtile + ((size_t)(ch >> 3) * L2_T + ri[r]) * 64 + (ch & 7) * 8) = val[r][h];
          }
        }
      }
    }
    consumer_sync();
    if (tid == 0) red_release_add(P.ctr + 3, 1);
  }

  const int ntiles = scal[0], n1 = L2_NRB1 * ntiles, total = (L2_NRB1 + L2_NRB2) * ntiles;
  int *head = P.ctr, *cnt1 = P.ctr + 8, *cnt2 = P.ctr + 40960;

  if (warp >= 8) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 64;" ::: "memory");
    auto next_item = [&](int q) -> int {
      const int j = q & 1;
      if (lane == 0) mbar_sleep(smem_addr(&ifull[j]), (q >> 1) & 1);
      __syncwarp();
      const int item = iring[j];
      __syncwarp();
      if (lane == 0) mbar_arrive(smem_addr(&iempty[j]));
      return item;
    };
    auto decode = [&](int item, bool& p1, int& tile, int& rb) {
      p1 = item < n1;
      tile = p1 ? item / L2_NRB1 : (item - n1) / L2_NRB2;
      rb = p1 ? item - tile * L2_NRB1 : item - n1 - tile * L2_NRB2;
    };
    if (warp == 11) {
      if (lane == 0) {
        int item = blockIdx.x;
        for (int q = 0;; ++q) {
          const int j = q & 1;
          mbar_sleep(smem_addr(&iempty[j]), ((q >> 1) & 1) ^ 1);
          iring[j] = item < total ? item : -1;
          mbar_arrive(smem_addr(&ifull[j]));
          if (item >= total) break;
          item = (int)gridDim.x + atomicAdd(head, 1);
        }
      }
      return;
    }
    if (warp == 10) {
      const u64 pol_w = policy_evict_first();
      int wit = 0;
      for (int q = 0;; ++q) {
        const int item = next_item(q);
        if (item < 0) break;
        bool p1; int tile, rb;
        decode(item, p1, tile, rb);
        const int e = tiles[tile].x, nrg = p1 ? 512 : 256;
        const bool cp = e >= 32;  // hot-expert copy
        const int ei = cp ? e - 32 : e;
        const unsigned char* wsrc = reinterpret_cast<const unsigned char*>(p1 ? (cp ? P.w13c : P.w13) + (size_t)ei * (8192 * 512)
                                                                              : (cp ? P.w2c : P.w2) + (size_t)ei * (4096 * 512));
        const unsigned char* ssrc = p1 ? (cp ? P.s13c : P.s13) + (size_t)ei * (8192 * 256) : (cp ? P.s2c : P.s2) + (size_t)ei * (4096 * 256);
        for (int kc = 0; kc < 16; ++kc, ++wit) {
          const int s = wit % NSW; const u32 ph = (wit / NSW) & 1;
          unsigned char* wb = wst + s * L2_WSLOT;
          const u32 full = smem_addr(&wbars[s]);
          if (lane == 0) { mbar_sleep(smem_addr(&wbars[NSW + s]), ph ^ 1); mbar_arrive_tx(full, L2_WSLOT); }
          __syncwarp();
          const size_t blk = (size_t)kc * nrg + rb * 8;
          if (lane == 0) bulk_g2s(smem_addr(wb), wsrc + blk * 2048, L2_WKB, full, pol_w);
          else if (lane == 1) bulk_g2s(smem_addr(wb + L2_WKB), ssrc + blk * 256, L2_SKB, full, pol_w);
        }
      }
      return;
    }
    if (warp == 8) {
      const u64 pol_x = policy_evict_last();
      int it = 0;
      bool gathered = false;
      int xsl = 0; u32 xpl = 0;
      for (int q = 0;; ++q) {
        const int item = next_item(q);
        if (item < 0) {
          const int s = xsl; const u32 ph = xpl;
          if (lane == 0) { mbar_sleep(smem_addr(&bars[NSX + s]), ph ^ 1); info[s].item = -1; mbar_arrive(smem_addr(&bars[s])); }
          break;
        }
        bool p1; int tile, rb;
        decode(item, p1, tile, rb);
        const int4 tl = tiles[tile];
        const int n = tl.z, n8 = (n + 7) & ~7;
        const u16* xreg = (p1 ? P.xs : P.inter) + (size_t)tile * L2_TILE_EL;
        if (p1 && !gathered) {
          if (lane == 0) while (ld_acquire(P.ctr + 3) < (int)gridDim.x) {}
          __syncwarp();
          asm volatile("fence.proxy.async.global;" ::: "memory");
          gathered = true;
        }
        u32 rmask = 0;
        const int xg = n <= 64 ? 4 : n <= 128 ? 2 : 1;
        for (int st = 0; st < L2_NST; st += xg, ++it) {
          const int s = xsl; const u32 ph = xpl;
          if (++xsl == NSX) { xsl = 0; xpl ^= 1; }
          const u32 full = smem_addr(&bars[s]);
          const int kc = st >> 2, kk = st & 3;
          if (lane == 0) {
            mbar_sleep(smem_addr(&bars[NSX + s]), ph ^ 1);
            if (st == 0) {
              StageInfo& f = info[s];
              f.item = item; f.phase = p1 ? 1 : 2; f.tile = tile; f.rb = rb; f.n = n; f.p0 = tl.y; f.e = tl.x;
            }
            mbar_arrive_tx(full, xg * n8 * 128);
          }
          __syncwarp();
          if (!p1 && kk == 0 && !((rmask >> kc) & 1u)) {
            rmask = __ballot_sync(0xffffffffu, lane < 16 && ld_acquire(&cnt1[tile * 16 + lane]) >= 512 / L2_RB);
            if (lane == 0 && !((rmask >> kc) & 1u)) while (ld_acquire(&cnt1[tile * 16 + kc]) < 512 / L2_RB) {}
            rmask |= 1u << kc;
            __syncwarp();
            asm volatile("fence.proxy.async.global;" ::: "memory");
          }
          if (lane < xg)
            bulk_g2s(smem_addr(xst + s * L2_XB + lane * (L2_XB >> (xg >> 1))), xreg + (size_t)(st + lane) * L2_T * 64, n8 * 128, full, pol_x);
        }
      }
      return;
    }
    // Phase-1 epilogue store: the consumers leave the SiLU output in X stage s; warp 9 bulk-stores it to P.inter, frees
    // the stage, and releases cnt1 for phase 2 only after the write completes.
    auto on_sig = [&](int2 si) {
      if ((si.x & 3) == 1) {
        const int s = si.x >> 2 & 7, rb = (si.y & 15) * 4 + (si.x >> 5 & 3);
        asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;\n\tcp.async.bulk.commit_group;\n\tcp.async.bulk.wait_group.read 0;"
                     ::"l"(P.inter + (size_t)(si.y >> 4) * L2_TILE_EL + (size_t)rb * L2_T * 64), "r"(smem_addr(xst + s * L2_XB)), "r"((si.x >> 7) * 1024) : "memory");
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], 8;" ::"r"(smem_addr(&bars[NSX + s])) : "memory");
        asm volatile("cp.async.bulk.wait_group 0;\n\tfence.proxy.async.global;" ::: "memory");
        si.x = 1;
      }
      red_release_add(si.x == 1 ? &cnt1[si.y] : &cnt2[si.y], 1);
    };
    if (warp == 9 && lane == 0) {
      for (int q = 0;; ++q) {
        const int j = q % NSIG;
        mbar_sleep(smem_addr(&epi[j]), (q / NSIG) & 1);
        const int2 si = sinfo[j];
        mbar_arrive(smem_addr(&sfree[j]));
        if (si.x < 0) break;
        on_sig(si);
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 216;" ::: "memory");
  const int g = lane >> 2, tig = lane & 3;
  int q_item = 0;
  auto post_signal = [&](int phase, int sig) {
    const int j = q_item % NSIG;
    if (warp == 0 && lane == 0) {
      mbar_wait(smem_addr(&sfree[j]), ((q_item / NSIG) & 1) ^ 1);
      sinfo[j] = make_int2(phase, sig);
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(smem_addr(&epi[j]));
    ++q_item;
  };
  float acc[128];
#pragma unroll
  for (int i = 0; i < 128; ++i) acc[i] = 0.f;
  int s = 0, ws = 0; u32 ph = 0, wph = 0;
  for (;;) {
    mbar_sleep(smem_addr(&bars[s]), ph);
    const StageInfo f = info[s];
    if (f.item < 0) { post_signal(-1, 0); break; }
    const int nq = (f.n + 63) >> 6;
    switch (nq) {
      case 1: l2_mainloop<NSX, NSW, 1>(acc, xst, wst, bars, wbars, s, ph, ws, wph, warp, lane); break;
      case 2: l2_mainloop<NSX, NSW, 2>(acc, xst, wst, bars, wbars, s, ph, ws, wph, warp, lane); break;
      case 3: l2_mainloop<NSX, NSW, 3>(acc, xst, wst, bars, wbars, s, ph, ws, wph, warp, lane); break;
      default: l2_mainloop<NSX, NSW, 4>(acc, xst, wst, bars, wbars, s, ph, ws, wph, warp, lane); break;
    }
    unsigned char* stg = xst + s * L2_XB;
    const int nn = f.n, n8 = (nn + 7) & ~7;
    consumer_sync();  // both warpgroups' wgmmas are done reading stage s
    if (f.phase == 1) {
      const float gsc_gate = gsm[f.e], gsc_up = gsm[L2_MAXE + f.e];
      const int ic = 8 * warp + g, e2 = ic >> 4, lc = ((ic >> 2) & 3) * 2 + ((ic >> 1) & 1), bo = (2 * e2 + (ic & 1)) * 2;
      // SiLU on 8 elements at a time with the branch-free division, so their dependency chains overlap. A group with an
      // operand outside the fast range is divided again with '/', which gives the same bits.
      const int jn = n8 >> 3;
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        if (4 * c < jn) {
          float gv[8], uv[8], dv[8], qv[8];
          bool fast = true;
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const int jj = 4 * c + (k >> 1), b = k & 1;
            gv[k] = (0.f + acc[4 * jj + b]) * gsc_gate; uv[k] = (0.f + acc[4 * jj + 2 + b]) * gsc_up;
            dv[k] = 1.f + expf(-gv[k]);
            bool ok;
            qv[k] = l2_div_fast(gv[k], dv[k], ok);
            fast &= ok | (jj >= jn);
          }
          if (!fast) {
#pragma unroll
            for (int k = 0; k < 8; ++k) qv[k] = gv[k] / dv[k];
          }
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const int jj = 4 * c + (k >> 1), tok = 8 * jj + 2 * tig + (k & 1);
            if (jj < jn) *reinterpret_cast<u16*>(stg + tok * 128 + ((lc ^ (tok & 7)) << 4) + bo) = f2bf(qv[k] * uv[k]);
          }
        }
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    } else {
      const float gsc = gsm[2 * L2_MAXE + f.e];
      const int r0 = 16 * warp + g;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        if (128 * h < nn) {
          if (h) consumer_sync();
#pragma unroll
          for (int jj = 16 * h; jj < 16 * h + 16; ++jj) {
            if (jj < (n8 >> 3)) {
#pragma unroll
              for (int b = 0; b < 2; ++b) {
                const int tl = 8 * jj + 2 * tig + b - 128 * h;
                unsigned char* rowp = stg + tl * 256 + (r0 & 7) * 2;
                *reinterpret_cast<u16*>(rowp + ((((r0 >> 3)) ^ (tl & 15)) << 4)) = f2bf(acc[4 * jj + b] * gsc);
                *reinterpret_cast<u16*>(rowp + ((((r0 >> 3) + 1) ^ (tl & 15)) << 4)) = f2bf(acc[4 * jj + 2 + b] * gsc);
              }
            }
          }
          consumer_sync();
          const int cnt = min(128, nn - 128 * h);
          u16* yb = P.y_bf16 + (size_t)(f.p0 + 128 * h) * 4096 + f.rb * L2_RB;
          if (P.fc_own) {
            // Push to the owners: thread tid stores column c = tid & 15 of tokens (tid >> 4) + 16 i. The 8 destination
            // words are loaded together first, so the stores do not wait on one load each.
            const int c = tid & 15, tk0 = tid >> 4;
            int dv[8];
            {
              const int* dsrc = reinterpret_cast<const int*>(P.y_bf16) + f.p0 + 128 * h + tk0;
#pragma unroll
              for (int i = 0; i < 8; ++i) dv[i] = tk0 + 16 * i < cnt ? __ldcg(dsrc + 16 * i) : 0;
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              const int tok = tk0 + 16 * i;
              if (tok < cnt) {
                const int d = dv[i], ds = d & 0xfffffff;
                u16* row = P.fc_slot[d >> 28] + (size_t)ds * 4096 + f.rb * L2_RB;
                if (c == 0 && f.rb == 0) P.fc_flag[d >> 28][ds] = P.fc_own;
                *reinterpret_cast<uint4*>(row + c * 8) = *reinterpret_cast<const uint4*>(stg + tok * 256 + ((c ^ (tok & 15)) << 4));
              }
            }
          } else {  // plain path (run()): c17's loop, unchanged; its fc_own branch is no longer reached
            for (int o = tid; o < cnt * 16; o += 256) {
              const int tok = o >> 4, c = o & 15;
              u16* row = yb + (size_t)tok * 4096;
              if (P.fc_own) {
                const int d = __ldcg(reinterpret_cast<const int*>(P.y_bf16) + f.p0 + 128 * h + tok), ds = d & 0xfffffff;
                row = P.fc_slot[d >> 28] + (size_t)ds * 4096 + f.rb * L2_RB;
                if (c == 0 && f.rb == 0) P.fc_flag[d >> 28][ds] = P.fc_own;
              }
              *reinterpret_cast<uint4*>(row + c * 8) = *reinterpret_cast<const uint4*>(stg + tok * 256 + ((c ^ (tok & 15)) << 4));
            }
          }
        }
      }
    }
    __syncwarp();
    if (lane == 0 && f.phase != 1) mbar_arrive(smem_addr(&bars[NSX + s]));
    // phase 1: x = 1 | stage << 2 | (rb & 3) << 5 | n8 << 4 (n8 is a multiple of 8), y = tile * 16 + rb / 4
    post_signal(f.phase == 1 ? 1 | s << 2 | (f.rb & 3) << 5 | n8 << 4 : f.phase, f.phase == 1 ? f.tile * 16 + f.rb / 4 : f.tile);
    if (++s == NSX) { s = 0; ph ^= 1; }
  }

  if (P.fc_own) __threadfence_system();
  consumer_sync();
  if (tid == 0) {
    int prev;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(prev) : "l"(P.ctr + 2) : "memory");
    if (prev == (int)gridDim.x - 1) *s_last_cta = 1;
  }
  consumer_sync();
  if (*s_last_cta) {
    if (tid == 0 && P.fc_own) {
      const int e = P.fc_state[0] + 1;
      for (int d = 0; d < 8; ++d) asm volatile("st.release.sys.global.b32 [%0], %1;" ::"l"(P.fc_epoch[d]), "r"(e) : "memory");
    }
    for (int i = tid; i < ntiles * 16; i += 256) cnt1[i] = 0;
    for (int i = tid; i < ntiles; i += 256) cnt2[i] = 0;
    if (tid == 0) { P.ctr[0] = 0; P.ctr[1] = 0; P.ctr[3] = 0; }
    consumer_sync();
    if (tid == 0) asm volatile("st.release.gpu.global.b32 [%0], 0;" ::"l"(P.ctr + 2) : "memory");
  }
}

template <int CG>
SGL_MOE_DEVI void l2_route(float (&accv)[16], const u16* yrow, float gw, const float4 (&nw)[4], float eps, float* rb, int tid, int lane, int warp) {
  float v[16], ss = 0.f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint2* yp = reinterpret_cast<const uint2*>(yrow + (tid + 256 * k) * 4);
    const uint2 u = CG ? __ldcg(yp) : __ldcs(yp);
    const float4 y = make_float4(u2f((u.x & 0xffffu) << 16), u2f(u.x & 0xffff0000u), u2f((u.y & 0xffffu) << 16), u2f(u.y & 0xffff0000u));
    v[4 * k + 0] = y.x * nw[k].x; v[4 * k + 1] = y.y * nw[k].y; v[4 * k + 2] = y.z * nw[k].z; v[4 * k + 3] = y.w * nw[k].w;
    ss += v[4 * k] * v[4 * k] + v[4 * k + 1] * v[4 * k + 1] + v[4 * k + 2] * v[4 * k + 2] + v[4 * k + 3] * v[4 * k + 3];
  }
#pragma unroll
  for (int s2 = 16; s2 > 0; s2 >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, s2);
  if (lane == 0) rb[warp] = ss;
  __syncthreads();
  float tot = 0.f;
#pragma unroll
  for (int w = 0; w < 8; ++w) tot += rb[w];
  const float r = rsqrtf(tot * (1.f / 4096.f) + eps) * gw;
#pragma unroll
  for (int k = 0; k < 16; ++k) accv[k] += r * v[k];
}

__device__ __forceinline__ void l2_combine_body(const Params& P) {
  __shared__ float rbuf[16];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  float4 nw[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) nw[k] = __ldg(reinterpret_cast<const float4*>(P.nw1 + (tid + 256 * k) * 4));
  for (int t = blockIdx.x; t < P.M; t += gridDim.x) {
    const int4 i0 = __ldg(reinterpret_cast<const int4*>(P.local_ids) + 2 * t), i1 = __ldg(reinterpret_cast<const int4*>(P.local_ids) + 2 * t + 1);
    const int ev[8] = {i0.x, i0.y, i0.z, i0.w, i1.x, i1.y, i1.z, i1.w};
    float accv[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) accv[k] = 0.f;
    int q = 0;
#pragma unroll
    for (int sl = 0; sl < 8; ++sl) {
      const int e = ev[sl];
      if ((unsigned)e < (unsigned)P.ne) {
        const int p = P.g_meta[P.meta_ofs + e] + P.g_pair_idx[t * 8 + sl];
        l2_route<0>(accv, P.y_bf16 + (size_t)p * 4096, P.topk_w[t * 8 + sl], nw, P.eps, rbuf + (q & 1) * 8, tid, lane, warp);
        ++q;
      }
    }
    u16* orow = P.out + (size_t)t * 4096;
    int dst = 0, r = 0;
    if (P.fc_rows) {  // push into the owner's slot for this rank (skipped when no local route: the owner reads a 0 flag)
      dst = t / P.fc_rows; r = t - dst * P.fc_rows;
      orow = q ? P.fc_slot[dst] + (size_t)r * 4096 : nullptr;
    }
    if (orow) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int n = (tid + 256 * k) * 4;
        const u32 lo = (u32)f2bf(accv[4 * k]) | ((u32)f2bf(accv[4 * k + 1]) << 16);
        const u32 hi = (u32)f2bf(accv[4 * k + 2]) | ((u32)f2bf(accv[4 * k + 3]) << 16);
        *reinterpret_cast<uint2*>(orow + n) = make_uint2(lo, hi);
      }
    }
    if (P.fc_rows && tid == 0 && q) P.fc_flag[dst][r] = 1;
    __syncthreads();  // rbuf reuse by the next token
  }
  if (!P.fc_rows) return;
  __threadfence_system();
  __syncthreads();
  if (tid == 0 && atomicAdd(P.fc_state + 1, 1) == (int)gridDim.x - 1) {
    const int e = P.fc_state[0] + 1;
    for (int d = 0; d < 8; ++d) asm volatile("st.release.sys.global.b32 [%0], %1;" ::"l"(P.fc_epoch[d]), "r"(e) : "memory");
    P.fc_state[1] = 0;
  }
}

#endif  // SGL_MUSE_MOE_SM90A

struct FcReduceArgs { const u16* slots; int* flags; const int* epochs; int* state; u16* out; int rows, maxrows; };
__global__ void __launch_bounds__(256) muse_moe_fc_reduce_kernel(const __grid_constant__ FcReduceArgs a) {
#ifdef SGL_MUSE_MOE_SM90A
  __shared__ int s_f[8];
  const int r = blockIdx.x, tid = threadIdx.x;
  const int e = a.state[0] + 1;
  if (tid < 8) {
    int v;
    do { asm volatile("ld.acquire.sys.global.b32 %0, [%1];" : "=r"(v) : "l"(a.epochs + tid) : "memory"); } while (v < e);
    s_f[tid] = a.flags[tid * a.maxrows + r];
  }
  __syncthreads();
  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.f;
  for (int src = 0; src < 8; ++src) {
    if (!s_f[src]) continue;
    const u16* row = a.slots + ((size_t)src * a.maxrows + r) * 4096;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint2 u = __ldcg(reinterpret_cast<const uint2*>(row + (tid + 256 * k) * 4));
      acc[4 * k + 0] += u2f((u.x & 0xffffu) << 16); acc[4 * k + 1] += u2f(u.x & 0xffff0000u);
      acc[4 * k + 2] += u2f((u.y & 0xffffu) << 16); acc[4 * k + 3] += u2f(u.y & 0xffff0000u);
    }
  }
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const u32 lo = (u32)f2bf(acc[4 * k]) | ((u32)f2bf(acc[4 * k + 1]) << 16);
    const u32 hi = (u32)f2bf(acc[4 * k + 2]) | ((u32)f2bf(acc[4 * k + 3]) << 16);
    *reinterpret_cast<uint2*>(a.out + (size_t)r * 4096 + (tid + 256 * k) * 4) = make_uint2(lo, hi);
  }
  __syncthreads();
  if (tid < 8) a.flags[tid * a.maxrows + r] = 0;
  if (tid == 0 && atomicAdd(a.state + 2, 1) == (int)gridDim.x - 1) { a.state[0] = e; a.state[2] = 0; }
#endif
}

struct FcOwnArgs { const u16* slots; int* tags; const int* epochs; int* state; u16* out; const float* topk_w; const float* nw1; float eps; };
__global__ void __launch_bounds__(256) muse_moe_fc_own_kernel(const __grid_constant__ FcOwnArgs a) {
#ifdef SGL_MUSE_MOE_SM90A
  __shared__ float rbuf[16];
  __shared__ int s_t[8];
  const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int e = a.state[0] + 1;
  if (tid < 8) {
    int v;
    do { asm volatile("ld.acquire.sys.global.b32 %0, [%1];" : "=r"(v) : "l"(a.epochs + tid) : "memory"); } while (v < e);
  }
  __syncthreads();
  if (tid < 8) s_t[tid] = __ldcg(a.tags + r * 8 + tid);
  float4 nw[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) nw[k] = __ldg(reinterpret_cast<const float4*>(a.nw1 + (tid + 256 * k) * 4));
  __syncthreads();
  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.f;
  int q = 0;
  for (int src = 1; src <= 8; ++src) {
    float accv[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) accv[i] = 0.f;
    const int q0 = q;
#pragma unroll
    for (int sl = 0; sl < 8; ++sl) {
      if (s_t[sl] != src) continue;
      l2_route<1>(accv, a.slots + (size_t)(r * 8 + sl) * 4096, a.topk_w[r * 8 + sl], nw, a.eps, rbuf + (q & 1) * 8, tid, lane, warp);
      ++q;
    }
    if (q == q0) continue;
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] += bf16_round(accv[i]);
  }
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const u32 lo = (u32)f2bf(acc[4 * k]) | ((u32)f2bf(acc[4 * k + 1]) << 16);
    const u32 hi = (u32)f2bf(acc[4 * k + 2]) | ((u32)f2bf(acc[4 * k + 3]) << 16);
    *reinterpret_cast<uint2*>(a.out + (size_t)r * 4096 + (tid + 256 * k) * 4) = make_uint2(lo, hi);
  }
  __syncthreads();
  if (tid < 8) a.tags[r * 8 + tid] = 0;
  if (tid == 0 && atomicAdd(a.state + 2, 1) == (int)gridDim.x - 1) { a.state[0] = e; a.state[2] = 0; }
#endif
}


__global__ void __launch_bounds__(256) muse_moe_plan_pack256_kernel(
    int M, int ne, const u16* __restrict__ tmp_tok, u16* __restrict__ pair_tok, int4* __restrict__ tiles, int* __restrict__ meta, int even) {
  __shared__ int2 s_rk[L2_MAXE];
  __shared__ int s_off, s_ftile, s_cnt, s_nt;
  const int e = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if (warp == 0) {
    int c[2], nt[2], rank[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) { const int x = lane + 32 * h; c[h] = x < ne ? meta[x] : -1; nt[h] = c[h] > 0 ? (c[h] + L2_T - 1) / L2_T : 0; rank[h] = 0; }
#pragma unroll
    for (int h2 = 0; h2 < 2; ++h2)
#pragma unroll
      for (int j = 0; j < 32; ++j) {
        const int cj = __shfl_sync(0xffffffffu, c[h2], j), xj = j + 32 * h2;
#pragma unroll
        for (int h = 0; h < 2; ++h) rank[h] += (cj > c[h]) || (cj == c[h] && xj < lane + 32 * h);
      }
#pragma unroll
    for (int h = 0; h < 2; ++h) s_rk[rank[h]] = make_int2(max(c[h], 0), nt[h]);
    __syncwarp();
    const int2 a0 = s_rk[2 * lane], a1 = s_rk[2 * lane + 1];
    int sc = a0.x + a1.x, st = a0.y + a1.y;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int u = __shfl_up_sync(0xffffffffu, sc, d), v = __shfl_up_sync(0xffffffffu, st, d);
      if (lane >= d) { sc += u; st += v; }
    }
    const int ex0 = sc - a0.x - a1.x, et0 = st - a0.y - a1.y;
    __syncwarp();
    s_rk[2 * lane] = make_int2(ex0, et0);
    s_rk[2 * lane + 1] = make_int2(ex0 + a0.x, et0 + a0.y);
    __syncwarp();
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (lane + 32 * h == e) {
        const int2 ex = s_rk[rank[h]];
        s_off = ex.x; s_ftile = ex.y; s_cnt = c[h]; s_nt = nt[h];
        meta[L2_META_OFS + e] = ex.x;
        meta[L2_META_FT + e] = ex.y;
      }
    }
    if (e == 0) {
      int tot_t = nt[0] + nt[1], tot_p = max(c[0], 0) + max(c[1], 0);
#pragma unroll
      for (int s = 16; s > 0; s >>= 1) {
        tot_t += __shfl_xor_sync(0xffffffffu, tot_t, s);
        tot_p += __shfl_xor_sync(0xffffffffu, tot_p, s);
      }
      if (lane == 0) {
        meta[L2_META_SCAL + 0] = tot_t; meta[L2_META_SCAL + 1] = L2_NRB1 * tot_t; meta[L2_META_SCAL + 2] = (L2_NRB1 + L2_NRB2) * tot_t;
        meta[L2_META_SCAL + 3] = tot_p; meta[L2_META_SCAL + 4] = tot_t; meta[L2_META_SCAL + 5] = tot_p;
      }
    }
  }
  __syncthreads();
  const int o = s_off, to = s_ftile, c = s_cnt, nt = s_nt, sp = l2_sp(c, even), b = sp & 255, r = sp >> 8 & 255;
  for (int k = tid; k < nt; k += 256) {
    const int s = 64 * (k * b + min(k, r));
    tiles[to + k] = make_int4(e, o + s, min(64 * (b + (k < r)), c - s), 0);
  }
  const u16* src = tmp_tok + (size_t)e * M;
  for (int i = tid; i < c; i += 256) pair_tok[o + i] = src[i];
}

__global__ void __launch_bounds__(256) muse_moe_l256_combine_kernel_entry(const __grid_constant__ Params p) {
#ifdef SGL_MUSE_MOE_SM90A
  l2_combine_body(p);
#endif
}

template <int NSX, int NSW>
__global__ void __launch_bounds__(384, 1) muse_moe_l256_kernel(const __grid_constant__ Params p) {
#ifdef SGL_MUSE_MOE_SM90A
  l2_body<NSX, NSW>(p);
#endif
}

__global__ void __launch_bounds__(256) muse_moe_hot_map_kernel(
    const int* __restrict__ ids, int n, int rank, const int* __restrict__ frac, const int* __restrict__ slot,
    int* __restrict__ counts, int* __restrict__ lids) {
  __shared__ int hist[256];
  for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
  __syncthreads();
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    const int e = ids[i], t = i >> 3;
    if (counts) atomicAdd(&hist[e], 1);
    const int h = static_cast<int>(((static_cast<unsigned long long>(t) * 0x9E3779B1ull) >> 28) & 15ull);
    const bool moved = h < __ldg(frac + e);
    const int sl = __ldg(slot + e);
    int out = -1;
    if ((e >> 5) == rank && !moved) out = e - 32 * rank;
    else if (moved && sl >= 0) out = 32 + sl;
    lids[i] = out;
  }
  __syncthreads();
  if (counts)
    for (int i = threadIdx.x; i < 256; i += blockDim.x)
      if (hist[i]) atomicAdd(counts + i, hist[i]);
}

__global__ void __launch_bounds__(256) muse_moe_hot_count_kernel(const int* __restrict__ ids, int n, int* __restrict__ counts) {
  __shared__ int hist[256];
  for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
  __syncthreads();
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) atomicAdd(&hist[ids[i]], 1);
  __syncthreads();
  for (int i = threadIdx.x; i < 256; i += blockDim.x)
    if (hist[i]) atomicAdd(counts + i, hist[i]);
}

// Hot-expert planner cost model: time of one tile with q 64-row blocks (18.3 / 23.0 / 28.5 / 35.9 us, x10), and of an
// expert with c rows under 256-row (even = 0) or even tiles. hot_plan mode 0 balances row counts, 1 / 2 these costs.
SGL_MOE_DEVI int l2_tq(int q) { return q == 1 ? 183 : q == 2 ? 230 : q == 3 ? 285 : q == 4 ? 359 : 0; }

SGL_MOE_DEVI int l2_tcost(int c, int even) {
  const int q = (c + 63) >> 6, nt = (q + 3) >> 2, s = 4 * nt - q;
  return !even ? (q >> 2) * 359 + l2_tq(q & 3) : nt < 2 ? l2_tq(q) : nt == 2 && s == 3 ? 515 : (nt - s) * 359 + s * 285;
}

__global__ void __launch_bounds__(32) muse_moe_hot_plan_kernel(
    const int* __restrict__ counts, int rank, int k_slots, const float* __restrict__ gs_all,
    int* __restrict__ frac, int* __restrict__ slot, int* __restrict__ fetch, float* __restrict__ gsc, int* __restrict__ cached, int mode) {
  __shared__ float load[8];
  __shared__ int freeslots[8], used[256], c[256], w[256];
  const int lane = threadIdx.x;
  for (int i = lane; i < 256; i += 32) { c[i] = counts[i]; w[i] = mode ? l2_tcost(c[i], mode > 1) : c[i]; used[i] = 0; frac[i] = 0; slot[i] = -1; }
  if (lane < 8) freeslots[lane] = k_slots;
  for (int i = lane; i < k_slots; i += 32) { fetch[i] = -1; gsc[i] = 0.f; gsc[k_slots + i] = 0.f; gsc[2 * k_slots + i] = 0.f; }
  __syncwarp();
  if (lane < 8) {
    int s = 0;
    for (int j = 0; j < 32; ++j) s += w[lane * 32 + j];
    load[lane] = static_cast<float>(s);
  }
  __syncwarp();
  for (int it = 0; it < 8 * k_slots; ++it) {
    int hi = 0, lo = -1;
    for (int r = 1; r < 8; ++r) if (load[r] > load[hi]) hi = r;
    for (int r = 0; r < 8; ++r) if (r != hi && freeslots[r] > 0 && (lo < 0 || load[r] < load[lo])) lo = r;
    const int e = hi * 32 + lane;
    int key = used[e] ? -1 : c[e];
    int best = lane;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
      const int ok = __shfl_xor_sync(0xffffffffu, key, d), ob = __shfl_xor_sync(0xffffffffu, best, d);
      if (ok > key || (ok == key && ob < best)) { key = ok; best = ob; }
    }
    if (lo < 0 || key <= 0) break;
    const int eb = hi * 32 + best;
    int f;
    float nh, nl;
    if (mode) {
      int g = (lane & 15) + 1, m = (key * g + 8) >> 4;
      nh = load[hi] - l2_tcost(key, mode > 1) + l2_tcost(key - m, mode > 1); nl = load[lo] + l2_tcost(m, mode > 1);
      float x = fmaxf(nh, nl), sm = nh + nl;
#pragma unroll
      for (int d = 8; d > 0; d >>= 1) {
        const float ox = __shfl_xor_sync(0xffffffffu, x, d), os = __shfl_xor_sync(0xffffffffu, sm, d);
        const int og = __shfl_xor_sync(0xffffffffu, g, d);
        if (ox < x || (ox == x && (os < sm || (os == sm && og < g)))) { x = ox; sm = os; g = og; }
      }
      if (!(x < load[hi])) break;
      f = g; nh = __shfl_sync(0xffffffffu, nh, g - 1); nl = __shfl_sync(0xffffffffu, nl, g - 1);
    } else {
      f = __float2int_rn(16.f * fminf(1.f, (load[hi] - load[lo]) * 0.5f / static_cast<float>(key)));
      if (f <= 0) break;
      const float moved = static_cast<float>(key) * static_cast<float>(f) * (1.f / 16.f);
      nh = load[hi] - moved; nl = load[lo] + moved;
    }
    __syncwarp();
    if (lane == 0) {
      load[hi] = nh; load[lo] = nl;
      const int k = k_slots - freeslots[lo];
      freeslots[lo] -= 1; used[eb] = 1; frac[eb] = f;
      if (lo == rank) {
        slot[eb] = k; fetch[k] = eb;
        gsc[k] = gs_all[eb]; gsc[k_slots + k] = gs_all[256 + eb]; gsc[2 * k_slots + k] = gs_all[512 + eb];
      }
    }
    __syncwarp();
  }
  if (cached != nullptr && lane < k_slots) {
    const int e = fetch[lane];
    if (e >= 0 && e == cached[lane]) fetch[lane] = -1;
    else if (e >= 0) cached[lane] = e;
  }
}

struct HotPullArgs { const unsigned char* peers[4][8]; unsigned char* dst[4]; };
__global__ void __launch_bounds__(256) muse_moe_hot_pull_kernel(const __grid_constant__ HotPullArgs a, const int* __restrict__ fetch, int k_slots,
                                                                const int* __restrict__ gate) {
  if (gate != nullptr && gate[0] != 1) return;  // decode replicas: pull only right after placement
  constexpr unsigned long long BYTES[4] = {8192ull * 2048, 8192ull * 256, 4096ull * 2048, 4096ull * 256};
  for (int k = 0; k < k_slots; ++k) {
    const int e = fetch[k];
    if (e < 0) continue;
    const int o = e >> 5, el = e & 31;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const uint4* src = reinterpret_cast<const uint4*>(a.peers[t][o] + (unsigned long long)el * BYTES[t]);
      uint4* dst = reinterpret_cast<uint4*>(a.dst[t] + (unsigned long long)k * BYTES[t]);
      const unsigned long long n16 = BYTES[t] / 16;
      for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += (unsigned long long)gridDim.x * blockDim.x)
        dst[i] = src[i];
    }
  }
}

struct MuseMoeHotDyn {
  static void prepare(const tvm::ffi::TensorView ids, int64_t rank, int64_t k_slots, const tvm::ffi::TensorView counts,
                      const tvm::ffi::TensorView gs_all, const tvm::ffi::TensorView frac, const tvm::ffi::TensorView slot,
                      const tvm::ffi::TensorView fetch, const tvm::ffi::TensorView gsc, const tvm::ffi::TensorView cached,
                      const tvm::ffi::TensorView peers_host,
                      const tvm::ffi::TensorView w13c, const tvm::ffi::TensorView s13c, const tvm::ffi::TensorView w2c,
                      const tvm::ffi::TensorView s2c, const tvm::ffi::TensorView lids, int64_t num_sms, int64_t mode) {
    using namespace host;
    const int n = static_cast<int>(ids.size(0) * ids.size(1));
    if (n <= 0) return;
    cudaStream_t stream = LaunchKernel::resolve_device(ids.device());
    RuntimeDeviceCheck(cudaMemsetAsync(counts.data_ptr(), 0, 256 * sizeof(int), stream));
    const int blocks = std::min((n + 255) / 256, 128);
    LaunchKernel(static_cast<uint32_t>(blocks), 256, stream)(muse_moe_hot_count_kernel, static_cast<const int*>(ids.data_ptr()), n, static_cast<int*>(counts.data_ptr()));
    LaunchKernel(1, 32, stream)(muse_moe_hot_plan_kernel, static_cast<const int*>(counts.data_ptr()), static_cast<int>(rank), static_cast<int>(k_slots),
                                static_cast<const float*>(gs_all.data_ptr()), static_cast<int*>(frac.data_ptr()), static_cast<int*>(slot.data_ptr()),
                                static_cast<int*>(fetch.data_ptr()), static_cast<float*>(gsc.data_ptr()),
                                cached.size(0) ? static_cast<int*>(cached.data_ptr()) : static_cast<int*>(nullptr), static_cast<int>(mode));
    HotPullArgs a{};
    const int64_t* pp = static_cast<const int64_t*>(peers_host.data_ptr());  // host (CPU) tensor [4, 8]
    for (int t = 0; t < 4; ++t) for (int r = 0; r < 8; ++r) a.peers[t][r] = reinterpret_cast<const unsigned char*>(pp[t * 8 + r]);
    a.dst[0] = static_cast<unsigned char*>(w13c.data_ptr()); a.dst[1] = static_cast<unsigned char*>(s13c.data_ptr());
    a.dst[2] = static_cast<unsigned char*>(w2c.data_ptr()); a.dst[3] = static_cast<unsigned char*>(s2c.data_ptr());
    LaunchKernel(static_cast<uint32_t>(num_sms * 2), 256, stream)(muse_moe_hot_pull_kernel, a, static_cast<const int*>(fetch.data_ptr()), static_cast<int>(k_slots),
                                                                  static_cast<const int*>(nullptr));
    LaunchKernel(static_cast<uint32_t>(blocks), 256, stream)(
        muse_moe_hot_map_kernel, static_cast<const int*>(ids.data_ptr()), n, static_cast<int>(rank),
        static_cast<const int*>(frac.data_ptr()), static_cast<const int*>(slot.data_ptr()), static_cast<int*>(nullptr), static_cast<int*>(lids.data_ptr()));
  }
};


template <int NSX, int NSW>
struct MuseMoeL256Launcher {
#define L2_TV const tvm::ffi::TensorView
#define L2_ARGS L2_TV local_ids, L2_TV topk_w, L2_TV w13, L2_TV s13, L2_TV gs13_gate, L2_TV gs13_up, L2_TV w2, L2_TV s2, L2_TV gs2, \
    L2_TV nw1, L2_TV w13c, L2_TV s13c, L2_TV gs13_gate_c, L2_TV gs13_up_c, L2_TV w2c, L2_TV s2c, L2_TV gs2c, int64_t ne, L2_TV inter, \
    L2_TV y_bf16, L2_TV out, L2_TV ctr, L2_TV xs, L2_TV tmp_tok, L2_TV pair_tok, L2_TV pair_idx, L2_TV tiles, L2_TV meta, double eps, int64_t num_sms
#define L2_FWD local_ids, topk_w, w13, s13, gs13_gate, gs13_up, w2, s2, gs2, nw1, w13c, s13c, gs13_gate_c, gs13_up_c, w2c, s2c, gs2c, ne, \
    inter, y_bf16, out, ctr, xs, tmp_tok, pair_tok, pair_idx, tiles, meta, eps, num_sms
  static Params prep(int M, cudaStream_t stream, const DLDevice& dl, L2_TV x, L2_ARGS, int even = 0) {
    using namespace host;
    CHECK_HOST(ne >= 32 && ne <= L2_MAXE);
    static uint32_t inited = 0;
    const uint32_t dm = 1u << (dl.device_id & 15);
    if ((inited & dm) == 0) {
      RuntimeDeviceCheck(::cudaFuncSetAttribute(reinterpret_cast<const void*>(muse_moe_l256_kernel<NSX, NSW>),
                                                cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(l2_smem_bytes<NSX, NSW>())));
      inited |= dm;
    }
    LaunchKernel(static_cast<uint32_t>(ne), PLAN_THREADS, stream)(
        muse_moe_plan_count_kernel, static_cast<const int*>(local_ids.data_ptr()), M,
        static_cast<u16*>(tmp_tok.data_ptr()), static_cast<int*>(pair_idx.data_ptr()), static_cast<int*>(meta.data_ptr()));
    LaunchKernel(static_cast<uint32_t>(ne), 256, stream)(
        muse_moe_plan_pack256_kernel, M, static_cast<int>(ne), static_cast<const u16*>(tmp_tok.data_ptr()),
        static_cast<u16*>(pair_tok.data_ptr()), static_cast<int4*>(tiles.data_ptr()), static_cast<int*>(meta.data_ptr()), even);
    Params p = MuseMoeW4A16Launcher<8, 8, 1, 3, 0>::make_base_params(
        x, local_ids, topk_w, w13, s13, gs13_gate, gs13_up, w2, s2, gs2, nw1, inter, y_bf16, out, ctr, xs, y_bf16, eps);
    p.M = M; p.pmax = M * 8; p.ypart = nullptr; p.ssq = nullptr;
    p.y_bf16 = static_cast<u16*>(y_bf16.data_ptr());
    p.g_tiles = static_cast<const int4*>(tiles.data_ptr());
    p.g_pair_tok = static_cast<const u16*>(pair_tok.data_ptr());
    p.g_pair_idx = static_cast<const int*>(pair_idx.data_ptr());
    p.g_meta = static_cast<const int*>(meta.data_ptr());
    p.w13c = static_cast<const u32*>(w13c.data_ptr());
    p.s13c = static_cast<const unsigned char*>(s13c.data_ptr());
    p.w2c = static_cast<const u32*>(w2c.data_ptr());
    p.s2c = static_cast<const unsigned char*>(s2c.data_ptr());
    p.gs13_gate_c = static_cast<const float*>(gs13_gate_c.data_ptr());
    p.gs13_up_c = static_cast<const float*>(gs13_up_c.data_ptr());
    p.gs2_c = static_cast<const float*>(gs2c.data_ptr());
    p.ne = static_cast<int>(ne);
    p.meta_ofs = L2_META_OFS;
    return p;
  }

  static void run(L2_TV x, L2_ARGS) {
    using namespace host;
    const int M = static_cast<int>(x.size(0));
    if (M <= 0) return;
    const DLDevice dl = x.device();
    cudaStream_t stream = LaunchKernel::resolve_device(dl);
    Params p = prep(M, stream, dl, x, L2_FWD);
    LaunchKernel(static_cast<uint32_t>(num_sms), 384, stream, l2_smem_bytes<NSX, NSW>())(muse_moe_l256_kernel<NSX, NSW>, p);
    LaunchKernel(static_cast<uint32_t>(M), 256, stream)(muse_moe_l256_combine_kernel_entry, p);
  }

  static void run_fc(int64_t m, L2_ARGS, L2_TV fc_ptrs, L2_TV fc_state, L2_TV slots, L2_TV flags, L2_TV epochs, int64_t rows, int64_t phase) {
    using namespace host;
    const int M = static_cast<int>(m);
    if (M <= 0) return;
    CHECK_HOST(rows > 0 && rows <= slots.size(1));
    const DLDevice dl = local_ids.device();
    cudaStream_t stream = LaunchKernel::resolve_device(dl);
    FcReduceArgs a{static_cast<const u16*>(slots.data_ptr()), static_cast<int*>(flags.data_ptr()), static_cast<const int*>(epochs.data_ptr()),
                   static_cast<int*>(fc_state.data_ptr()), static_cast<u16*>(out.data_ptr()), static_cast<int>(rows), static_cast<int>(slots.size(1))};
    const int own = (phase & 4) ? static_cast<int>(phase >> 8) + 1 : 0;
    if (phase & 1) {
      Params p = prep(M, stream, dl, local_ids, L2_FWD, /*even=*/1);
      const int64_t* fp = static_cast<const int64_t*>(fc_ptrs.data_ptr());  // host
      for (int r = 0; r < 8; ++r) {
        p.fc_x[r] = reinterpret_cast<const u16*>(fp[r]); p.fc_slot[r] = reinterpret_cast<u16*>(fp[8 + r]);
        p.fc_flag[r] = reinterpret_cast<int*>(fp[16 + r]); p.fc_epoch[r] = reinterpret_cast<int*>(fp[24 + r]);
      }
      p.fc_state = a.state; p.fc_rows = static_cast<int>(rows); p.x = p.fc_x[0]; p.out = nullptr;
      p.fc_own = own;
      for (int r = 0; own && r < 8; ++r) {
        p.fc_slot[r] -= static_cast<size_t>(own - 1) * a.maxrows * 4096; p.fc_flag[r] -= static_cast<size_t>(own - 1) * a.maxrows;
      }
      static int cpb = 0;
      if (cpb == 0) RuntimeDeviceCheck(::cudaOccupancyMaxActiveBlocksPerMultiprocessor(&cpb, muse_moe_l256_combine_kernel_entry, 256, 0));
      LaunchKernel(static_cast<uint32_t>(num_sms), 384, stream, l2_smem_bytes<NSX, NSW>())(muse_moe_l256_kernel<NSX, NSW>, p);
      if (!own) LaunchKernel(static_cast<uint32_t>(std::min<int64_t>(M, (int64_t)cpb * num_sms)), 256, stream)(muse_moe_l256_combine_kernel_entry, p);
    }
    if ((phase & 2) && own) {
      const FcOwnArgs b{a.slots, a.flags, a.epochs, a.state, a.out, static_cast<const float*>(topk_w.data_ptr()) + static_cast<size_t>(own - 1) * rows * 8,
                        static_cast<const float*>(nw1.data_ptr()), static_cast<float>(eps)};
      LaunchKernel(static_cast<uint32_t>(rows), 256, stream)(muse_moe_fc_own_kernel, b);
    } else if (phase & 2) {
      LaunchKernel(static_cast<uint32_t>(rows), 256, stream)(muse_moe_fc_reduce_kernel, a);
    }
  }
#undef L2_FWD
#undef L2_ARGS
#undef L2_TV
};

}  // namespace sglang::muse_moe_w4a16
