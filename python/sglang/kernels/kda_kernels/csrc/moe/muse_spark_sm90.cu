// Muse Spark MoE on SM90: decode / verify experts, prefill experts, the block's glue, small-M BF16 projections.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include "../muse_spark_sm90_common.cuh"
#include <algorithm>
#include <cooperative_groups.h>
#include <cstdint>
#include <cstdlib>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <deque>
#include <vector>

#define DEVI __device__ __forceinline__

namespace decode {

constexpr int H = 4096;
constexpr int I = 4096;
constexpr int LOCAL = 32;
constexpr int TOPK = 8;
constexpr int KU = 256;
constexpr int KC = H / KU;
constexpr int WU = 18432;
constexpr int HU = 9216;
constexpr int MAXP = 2056;
constexpr int MAXB = 168;
constexpr int NWMAX = 11;
constexpr int NTM = 128;
constexpr int NCLS = 10;
constexpr int NMS = 4;
constexpr int SWMAX = 12;
constexpr int SXMAX = 8;
constexpr int SQ = 8;
constexpr int QN = 16;
constexpr int RD = 2;
constexpr int CNT_ZR = 0, CNT_YD = CNT_ZR + MAXB * KC;
constexpr int MAXSP = 320;
constexpr int CNT_XR = CNT_YD + MAXB, CNT_CL = CNT_XR + MAXB, CNT_SP = CNT_CL + 2, CNT_PER = CNT_SP + 2 * MAXSP;
constexpr int CNT_TK = CNT_PER - 1;

__host__ __device__ constexpr int cls_n(int c) {
  return c == 0   ? 8
         : c == 1 ? 16
         : c == 2 ? 24
         : c == 3 ? 32
         : c == 4 ? 48
         : c == 5 ? 64
         : c == 6 ? 80
         : c == 7 ? 96
         : c == 8 ? 112
                  : 128;
}
DEVI int cls_of(int sz) {
  int c = 0;
  while (c < NCLS - 1 && cls_n(c) < sz)
    ++c;
  return c;
}
constexpr int OFF_FOP = 0;
constexpr int OFF_POF = OFF_FOP + MAXP * 2;
constexpr int OFF_MISC = OFF_POF + MAXP * 2;
constexpr int MISC_INTS = 33 + 33 + 4 * MAXB + 1 + 33 + 4 + MAXB + 2 * (MAXB + 1) + 8 + QN * 8 + SQ;
constexpr int OFF_BAR = (OFF_MISC + MISC_INTS * 4 + 63) / 64 * 64;
constexpr int NBAR = 2 * SWMAX + 2 * SXMAX + QN + 2 * SQ;
constexpr int BAR_SIG = 2 * SWMAX + 2 * SXMAX + QN;
constexpr int OFF_RING = (OFF_BAR + NBAR * 8 + 1023) / 1024 * 1024;
constexpr int OFF_BAL = OFF_RING;

template <int WGN>
struct KS {
  static constexpr int NCT = 128 * WGN;
  static constexpr int THREADS = NCT + (WGN == 2 ? 96 : 64);
  static constexpr int NW = THREADS / 32;
  static constexpr int UB = 9216 * WGN;
  static constexpr int TT1 = 128 / WGN;
  static constexpr int TT2 = 64 / WGN;
  static constexpr int ZT = 8 / WGN;
  static constexpr int SMEM = WGN == 2 ? 232448 : 115712;
  static constexpr int AVAIL = SMEM - 1024 - OFF_RING;
  static_assert(OFF_BAL + 2 * NW * 32 * 4 <= SMEM - 1024, "ballots");
};
static_assert(KS<2>::AVAIL >= 2 * NTM * 512 + 4 * KS<2>::UB && KS<1>::AVAIL >= 3 * 32 * 512 + 4 * KS<1>::UB, "rings");

struct Maps {
  CUtensorMap x[NCLS];
  CUtensorMap z[NCLS];
};

struct MP {
  const __nv_bfloat16* x;
  const int* ids;
  const float* tw;
  const uint8_t* w13;
  const uint8_t* w2;
  int tm;
  const float* gs13;
  const float* gs2;
  const float* normw;
  __nv_bfloat16* out;
  __nv_bfloat16* xg;
  __nv_bfloat16* inter;
  __nv_bfloat16* y;
  int* cnt;
  float* part;
  unsigned* gbar;
  int m, start;
};

DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}" ::"r"(bar), "r"(bytes)
               : "memory");
}
DEVI bool mbar_test(uint32_t bar, int parity) {
  uint32_t ok;
  asm volatile(
      "{\n .reg .pred P1;\n mbarrier.test_wait.parity.shared::cta.b64 P1, [%1], %2;\n selp.u32 %0, 1, 0, P1;\n}"
      : "=r"(ok)
      : "r"(bar), "r"(parity)
      : "memory");
  return ok != 0;
}
DEVI void tma3d(uint32_t dst, const CUtensorMap* map, int c1, int c2, uint32_t bar) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];" ::
          "r"(dst),
      "l"(reinterpret_cast<uint64_t>(map)),
      "r"(0),
      "r"(c1),
      "r"(c2),
      "r"(bar)
      : "memory");
}

DEVI int atom_acq_rel(int* p, int v) {
  int old;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
  return old;
}
DEVI float marlin_out(float sum, float gscale) {
  return bf16r(bf16r(sum) * gscale);
}
DEVI void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}
DEVI void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, "
      "%3};"
      : ACC4(d, 0)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

DEVI void wgrs24(float* d, const uint32_t (&a)[4], uint64_t db) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %17, 0;\n"
      " wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, "
      "%13, %14, %15}, %16, p, 1, 1, 0;\n}\n"
      : ACC8(d, 0), ACC4(d, 8)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
template <int N>
DEVI void wgrs(float* d, const uint32_t (&a)[4], uint64_t db) {
  if constexpr (N == 24)
    wgrs24(d, a, db);
  else if constexpr (N == 32)
    wgrs32(d, a, db);
  else if constexpr (N == 48)
    wgrs48(d, a, db);
  else if constexpr (N == 64)
    wgrs64(d, a, db);
  else if constexpr (N == 80)
    wgrs80(d, a, db);
  else if constexpr (N == 96)
    wgrs96(d, a, db);
  else if constexpr (N == 112)
    wgrs112(d, a, db);
  else
    wgrs128(d, a, db);
}

struct Tab {
  uint8_t* s;
  DEVI int* mi(int o) const {
    return reinterpret_cast<int*>(s + OFF_MISC) + o;
  }
  DEVI int* cnt() const {
    return mi(0);
  }
  DEVI int* off() const {
    return mi(33);
  }
  DEVI int* blk_e() const {
    return mi(66);
  }
  DEVI int* blk_p() const {
    return mi(66 + MAXB);
  }
  DEVI int* blk_n() const {
    return mi(66 + 2 * MAXB);
  }
  DEVI int* blk_c() const {
    return mi(66 + 3 * MAXB);
  }
  DEVI int* nblk() const {
    return mi(66 + 4 * MAXB);
  }
  DEVI int* eb() const {
    return mi(67 + 4 * MAXB);
  }
  DEVI int* flag() const {
    return mi(100 + 4 * MAXB);
  }
  DEVI int* ord() const {
    return mi(104 + 4 * MAXB);
  }
  DEVI int* cp() const {
    return mi(104 + 5 * MAXB);
  }
  DEVI int* meta() const {
    return mi(106 + 7 * MAXB);
  }
  DEVI int* queue() const {
    return mi(114 + 7 * MAXB);
  }
  DEVI int* sigq() const {
    return mi(114 + 7 * MAXB + QN * 8);
  }
  DEVI int* wpre() const {
    return reinterpret_cast<int*>(s + OFF_BAL);
  }
  DEVI unsigned* bal() const {
    return reinterpret_cast<unsigned*>(s + OFF_BAL) + NWMAX * 32;
  }
  DEVI int16_t* fop() const {
    return reinterpret_cast<int16_t*>(s + OFF_FOP);
  }
  DEVI int16_t* pof() const {
    return reinterpret_cast<int16_t*>(s + OFF_POF);
  }
  DEVI int blk_of(int pr) const {
    int e = 0;
    while (off()[e + 1] <= pr)
      ++e;
    int b = eb()[e];
    while (blk_p()[b] + blk_n()[b] <= pr)
      ++b;
    return b;
  }
};
static_assert(114 + 7 * MAXB + QN * 8 + SQ <= MISC_INTS, "misc");

struct Ring {
  int xsz, sx, sw;
};
template <int WGN>
DEVI Ring ring_of(const Tab& t) {
  using S = KS<WGN>;
  const int nmax = t.meta()[6];
  Ring r;
  r.xsz = nmax * 512;
  if constexpr (WGN == 2)
    r.sx = r.xsz <= 8192 ? 32768 / r.xsz : r.xsz <= 32768 ? 3 : 2;
  else
    r.sx = r.xsz <= 4096 ? 4 : 3;
  r.sw = min(WGN == 1 ? 4 : SWMAX, (S::AVAIL - r.sx * r.xsz) / S::UB);
  return r;
}
struct Cur {
  int ws, wrap;
  int xs, xlap;
  int sseq;
};
DEVI void post_signal(const Tab& tab, uint32_t sbase, Cur& cur, int idx) {
  const uint32_t sigF = sbase + OFF_BAR + 8 * BAR_SIG, sigE = sigF + 8 * SQ;
  const int q = cur.sseq % SQ;
  if (cur.sseq >= SQ) mbar_wait(sigE + 8 * q, (cur.sseq / SQ - 1) & 1);
  if (threadIdx.x == 0) tab.sigq()[q] = idx;
  __syncwarp();
  if ((threadIdx.x & 31) == 0) mbar_arrive(sigF + 8 * q);
  ++cur.sseq;
}

template <int N, int NA, class Load>
DEVI void units_ms(float (&acc)[NA], int len, Load&& load, uint32_t emptyX, int lane) {
  constexpr int NT = N / 8;
  float c2[NT][2][4];
#pragma unroll
  for (int j = 0; j < NT; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e)
      c2[j][0][e] = c2[j][1][e] = 0.f;
  const int lr = lane & 7, lm = lane >> 3;
#pragma unroll 1
  for (int k = 0; k < len; ++k) {
    uint4 cw[4];
    uint2 sv;
    uint32_t xa;
    const int xt = load(N, cw, sv, xa);
    const uint32_t xr = xa + lr * 128;
#pragma unroll
    for (int kq = 0; kq < 4; ++kq) {
      uint32_t slo, shi;
      scales(sv, kq, slo, shi);
      uint32_t bf[NT][8];
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        const uint32_t ra = xr + kq * (N * 128) + j * 1024;
        ldsm_x4(ra + ((lm ^ lr) << 4), bf[j][0], bf[j][1], bf[j][2], bf[j][3]);
        ldsm_x4(ra + (((lm + 4) ^ lr) << 4), bf[j][4], bf[j][5], bf[j][6], bf[j][7]);
      }
      const uint32_t ww[4] = {cw[kq].x, cw[kq].y, cw[kq].z, cw[kq].w};
#pragma unroll
      for (int s4 = 0; s4 < 4; ++s4) {
        uint32_t a[4];
        expand(ww[s4], slo, shi, a);
#pragma unroll
        for (int j = 0; j < NT; ++j)
          mma16816(c2[j][s4 & 1], a, bf[j][2 * s4], bf[j][2 * s4 + 1]);
      }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(emptyX + 8 * xt);
  }
#pragma unroll
  for (int j = 0; j < NT; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e)
      acc[4 * j + e] = c2[j][0][e] + c2[j][1][e];
}

template <int N, int NG>
DEVI void
slab_mma(float (&acc)[NG][2][N / 8][4], const uint4 (&cw)[NG][4], const uint2 (&sv)[NG], uint32_t xr, int lm, int lr) {
  constexpr int NT = N / 8;
#pragma unroll
  for (int kq = 0; kq < 4; ++kq) {
    uint32_t bf[NT][8];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
      const uint32_t ra = xr + kq * (N * 128) + j * 1024;
      ldsm_x4(ra + ((lm ^ lr) << 4), bf[j][0], bf[j][1], bf[j][2], bf[j][3]);
      ldsm_x4(ra + (((lm + 4) ^ lr) << 4), bf[j][4], bf[j][5], bf[j][6], bf[j][7]);
    }
#pragma unroll
    for (int g = 0; g < NG; ++g) {
      uint32_t slo, shi;
      scales(sv[g], kq, slo, shi);
      const uint32_t ww[4] = {cw[g][kq].x, cw[g][kq].y, cw[g][kq].z, cw[g][kq].w};
#pragma unroll
      for (int s4 = 0; s4 < 4; ++s4) {
        uint32_t a[4];
        expand(ww[s4], slo, shi, a);
#pragma unroll
        for (int j = 0; j < NT; ++j)
          mma16816(acc[g][s4 & 1][j], a, bf[j][2 * s4], bf[j][2 * s4 + 1]);
      }
    }
  }
}

template <int N, bool REL, bool PP, int NA>
DEVI void unit_rs(float (&acc)[NA], const uint4 (&cw)[4], uint2 sv, uint32_t dlo, int prev, uint32_t emptyX, int lane) {
  constexpr uint64_t DHI = (uint64_t)((1024 >> 4) | (1u << 30)) << 32;
  const int wg = static_cast<int>(threadIdx.x >> 7);
  uint32_t a[2][4][4];
#pragma unroll
  for (int kq = 0; kq < 4; ++kq) {
    wg_wait<1>();
    if constexpr (REL) {
      if (kq == 1) {
        __syncwarp();
        if (lane == 0) mbar_arrive(emptyX + 8 * prev);
      }
    }
    uint32_t slo, shi;
    scales(sv, kq, slo, shi);
    const uint32_t ww[4] = {cw[kq].x, cw[kq].y, cw[kq].z, cw[kq].w};
#pragma unroll
    for (int s4 = 0; s4 < 4; ++s4)
      expand(ww[s4], slo, shi, a[kq & 1][s4]);
    if constexpr (PP) bar_sync_id(2 + wg, 256);
    wg_fence();
#pragma unroll
    for (int s4 = 0; s4 < 4; ++s4)
      wgrs<N>(acc, a[kq & 1][s4], DHI | (dlo + ((kq * N * 128 + 32 * s4) >> 4)));
    wg_commit();
    if constexpr (PP) bar_arrive_id(3 - wg, 256);
  }
}
template <int N, bool PP, int NA, class Load>
DEVI void units_rs(float (&acc)[NA], int len, Load&& load, uint32_t emptyX, int lane) {
  uint4 cw[4];
  uint2 sv;
  uint32_t xa;
  int xt = load(N, cw, sv, xa);
  unit_rs<N, false, PP>(acc, cw, sv, ((xa & 0x3FFFFu) >> 4) | (1u << 16), 0, emptyX, lane);
#pragma unroll 1
  for (int k = 1; k < len; ++k) {
    const int prev = xt;
    xt = load(N, cw, sv, xa);
    unit_rs<N, true, PP>(acc, cw, sv, ((xa & 0x3FFFFu) >> 4) | (1u << 16), prev, emptyX, lane);
  }
  wg_wait<0>();
  fence_acc(acc);
  __syncwarp();
  if (lane == 0) mbar_arrive(emptyX + 8 * xt);
}

struct Grp {
  int b, t0, ng, lo, hi;
  int slot, sp;
};
template <int WGN>
DEVI int gmax(int c) {
  return c == 0 ? 4 : c == 1 ? 2 : WGN == 2 && c == 2 ? 2 : 1;
}
template <int WGN, bool SP>
DEVI Grp decode(const Tab& tab, int ph, int q) {
  using S = KS<WGN>;
  const int* cp = tab.cp() + (ph - 1) * (MAXB + 1);
  int lo = 0, hi = tab.nblk()[0] - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (cp[mid] <= q)
      lo = mid;
    else
      hi = mid - 1;
  }
  const int k = lo, r = q - cp[k], b = tab.ord()[k], kt = tab.meta()[ph - 1];
  if constexpr (SP) {
    const int sp = (tab.meta()[7] >> (4 * (ph - 1))) & 15;
    if (sp > 1) {
      const int h = r % sp, w = KC / sp;
      return Grp{b, r / sp, 1, h * w, h * w + w - 1, q, sp};
    }
  }
  if (k < kt) {
    const int c = tab.blk_c()[b], ng = c < NMS ? min(tab.meta()[2 + ph - 1], gmax<WGN>(c)) : 1;
    return Grp{b, r * ng, ng, 0, KC - 1, -1, 1};
  }
  return Grp{b, r, 1, 0, KC - 1, -1, 1};
}
template <bool SP>
DEVI void post(const Tab& tab, uint32_t cbar, int seq, int ph, const Grp& g) {
  int* e = tab.queue() + (seq % QN) * 8;
  e[0] = ph;
  e[1] = g.b;
  e[2] = g.t0;
  e[3] = g.ng;
  e[4] = g.lo;
  e[5] = g.hi;
  if constexpr (SP) {
    e[6] = g.slot;
    e[7] = g.sp;
  }
  mbar_arrive(cbar + 8 * (seq % QN));
}
template <bool SP>
DEVI int take(const Tab& tab, uint32_t cbar, int seq, Grp& g) {
  mbar_wait(cbar + 8 * (seq % QN), (seq / QN) & 1);
  const int* e = tab.queue() + (seq % QN) * 8;
  g = Grp{e[1], e[2], e[3], e[4], e[5], SP ? e[6] : -1, SP ? e[7] : 1};
  return e[0];
}

template <int WGN, bool SP>
DEVI void produce_w(const MP& p, const Tab& tab, int* cntp, uint32_t sbase, const Ring& rg) {
  using S = KS<WGN>;
  const uint32_t fullW = sbase + OFF_BAR, emptyW = fullW + 8 * SWMAX, wring = sbase + OFF_RING + rg.sx * rg.xsz;
  const uint32_t cbar = sbase + OFF_BAR + 8 * (2 * SWMAX + 2 * SXMAX);
  int ws = 0, wrap = 0, seq = 0, ph = 1;
  const uint32_t sigF = sbase + OFF_BAR + 8 * BAR_SIG, sigE = sigF + 8 * SQ;
  int sq = 0;
  bool sdone = false;
  auto serve = [&]() {
    while (!sdone && mbar_test(sigF + 8 * (sq % SQ), (sq / SQ) & 1)) {
      const int idx = tab.sigq()[sq % SQ];
      mbar_arrive(sigE + 8 * (sq % SQ));
      ++sq;
      if (idx < 0)
        sdone = true;
      else
        red_release(cntp + idx, 1);
    }
  };
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  int q = atomicAdd(cntp + CNT_CL, 1);
#pragma unroll 1
  for (;;) {
    if (q >= tab.meta()[4 + ph - 1]) {
      if (ph == 2) break;
      ph = 2;
      q = atomicAdd(cntp + CNT_CL + 1, 1);
      continue;
    }
    const Grp gr = decode<WGN, SP>(tab, ph, q);
    post<SP>(tab, cbar, seq++, ph, gr);
    const int tt = ph == 1 ? S::TT1 : S::TT2, e = tab.blk_e()[gr.b];
    const uint8_t* wbase = ph == 1 ? p.w13 : p.w2;
    const int trig = max(0, (gr.hi - gr.lo + 1) * gr.ng - RD);
    int u = 0;
#pragma unroll 1
    for (int kc = gr.lo; kc <= gr.hi; ++kc) {
#pragma unroll 1
      for (int g = 0; g < gr.ng; ++g) {
        if (u++ == trig) q = atomicAdd(cntp + CNT_CL + ph - 1, 1);
        const int tile = gr.t0 + g;
        if constexpr (WGN == 1) {
          if (wrap > 0)
            while (!mbar_test(emptyW + 8 * ws, (wrap - 1) & 1))
              serve();
        } else {
          if (wrap > 0) mbar_wait(emptyW + 8 * ws, (wrap - 1) & 1);
        }
        const uint32_t bar = fullW + 8 * ws, dst = wring + ws * S::UB;
        mbar_expect_tx(bar, S::UB);
        if constexpr (WGN == 2) {
          bulk1d_stream(dst, wbase + ((int64_t)(e * tt + tile) * KC + kc) * WU, WU, bar, pol);
        } else {
          bulk1d_stream(
              dst, wbase + ((int64_t)(e * (tt / 2) + tile / 2) * KC + kc) * WU + (tile & 1) * HU, HU, bar, pol);
        }
        if (++ws == rg.sw) {
          ws = 0;
          ++wrap;
        }
      }
    }
  }
  post<SP>(tab, cbar, seq, 0, Grp{0, 0, 0, 0, -1, -1, 1});
  if constexpr (WGN == 1)
    while (!sdone) {
      serve();
      if (!sdone) __nanosleep(32);
    }
}
template <int WGN, bool SP>
DEVI void produce_x(const Maps& maps, const Tab& tab, uint32_t sbase, const int* cntp, const Ring& rg) {
  using S = KS<WGN>;
  const uint32_t fullX = sbase + OFF_BAR + 16 * SWMAX, emptyX = fullX + 8 * SXMAX, xring = sbase + OFF_RING;
  const uint32_t cbar = sbase + OFF_BAR + 8 * (2 * SWMAX + 2 * SXMAX);
  const int lane = threadIdx.x & 31;
  int xs = 0, lap = 0;
  int seen = -1;
  unsigned ready = 0;
#pragma unroll 1
  for (int seq = 0;; ++seq) {
    Grp gr;
    const int ph = take<SP>(tab, cbar, seq, gr);
    if (ph == 0) return;
    const int b = gr.b, c = tab.blk_c()[b], n = cls_n(c);
    const CUtensorMap* xmaps = ph == 1 ? maps.x : maps.z;
    if (ph * MAXB + b != seen) {
      seen = ph * MAXB + b;
      ready = 0;
    }
#pragma unroll 1
    for (int kc = gr.lo; kc <= gr.hi; ++kc) {
      if (ph == 1 ? ready == 0 : !((ready >> kc) & 1)) {
        for (;;) {
          bool ok;
          if (ph == 1) {
            const int tmm = tab.flag()[2];
            ok = tmm ? ld_relaxed(cntp + CNT_XR) >= tmm : ld_relaxed(cntp + CNT_XR + b) >= tab.blk_n()[b];
            ready = ok ? 1u : 0u;
          } else {
            const bool mine = lane < KC && ld_relaxed(cntp + CNT_ZR + b * KC + lane) >= S::ZT;
            ready |= __ballot_sync(0xffffffffu, mine) & 0xFFFFu;
            ok = (ready >> kc) & 1;
          }
          if (__all_sync(0xffffffffu, ok)) break;
          __nanosleep(32);
        }
        fence_acquire();
        asm volatile("fence.proxy.async.global;" ::: "memory");
      }
      if (lane == 0) {
        if (lap > 0) mbar_wait(emptyX + 8 * xs, (lap - 1) & 1);
        const uint32_t bar = fullX + 8 * xs, dst = xring + xs * rg.xsz;
        mbar_expect_tx(bar, n * 512);
        tma3d(dst, &xmaps[c], ph == 1 && tab.flag()[2] ? 0 : tab.blk_p()[b], kc * (KU / 64), bar);
      }
      if (++xs == rg.sx) {
        xs = 0;
        ++lap;
      }
      __syncwarp();
    }
  }
}

template <int PH, int N, int WGN>
DEVI void finish(
    const MP& p,
    const Tab& tab,
    uint32_t sbase,
    Cur& cur,
    int* cntp,
    const float (&v)[N / 2],
    int b,
    int tile,
    int ncols,
    int prow0,
    float gscale) {
  using S = KS<WGN>;
  const int tid = threadIdx.x, lane = tid & 31, q = tid >> 5, g = lane >> 2, t = lane & 3;
  const bool ev = (g & 1) == 0;
  if constexpr (PH == 1) {
    const int col = tile * (32 * WGN) + 8 * q + (ev ? g : g - 1);
#pragma unroll
    for (int k = 0; k < N / 8; ++k) {
      const int row = 8 * k + 2 * t + (ev ? 0 : 1);
      const float g0 = marlin_out(v[4 * k], gscale), g1 = marlin_out(v[4 * k + 1], gscale);
      const float z0 = __fdividef(g0, 1.f + __expf(-g0)) * marlin_out(v[4 * k + 2], gscale);
      const float z1 = __fdividef(g1, 1.f + __expf(-g1)) * marlin_out(v[4 * k + 3], gscale);
      const float rv = __shfl_xor_sync(0xffffffffu, ev ? z1 : z0, 4);
      const uint32_t pv = ev ? pack_bf2(z0, rv) : pack_bf2(rv, z1);
      if (row < ncols) *reinterpret_cast<uint32_t*>(p.inter + (int64_t)(prow0 + row) * I + col) = pv;
    }
  } else {
    const int o0 = tile * (64 * WGN) + 16 * q + g;
#pragma unroll
    for (int k = 0; k < N / 8; ++k) {
      const int row = 8 * k + 2 * t + (ev ? 0 : 1);
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int o = o0 + 8 * hh;
        const float v0 = marlin_out(v[4 * k + 2 * hh], gscale), v1 = marlin_out(v[4 * k + 2 * hh + 1], gscale);
        const float rv = __shfl_xor_sync(0xffffffffu, ev ? v1 : v0, 4);
        const uint32_t pv = ev ? pack_bf2(v0, rv) : pack_bf2(rv, v1);
        if (row < ncols) *reinterpret_cast<uint32_t*>(p.y + (int64_t)(prow0 + row) * H + (ev ? o : o - 1)) = pv;
      }
    }
  }
  const int idx = PH == 1 ? CNT_ZR + b * KC + tile / S::ZT : CNT_YD + b;
  post_signal(tab, sbase, cur, idx);
}

template <int PH, int N, int WGN, bool SP = false>
DEVI void tile_end(
    const MP& p,
    const Tab& tab,
    uint32_t sbase,
    Cur& cur,
    int* cntp,
    float (&acc)[N / 2],
    int b,
    int tile,
    int slot,
    int sp) {
  const int e = tab.blk_e()[b], ncols = tab.blk_n()[b], prow0 = tab.blk_p()[b];
  const float gscale = (PH == 1 ? p.gs13 : p.gs2)[e];
  if constexpr (WGN == 1 && SP) {
    if (slot >= 0) {
      constexpr int NA = N / 2;
      static_assert(NA <= 16, "a part's partials: 16 floats per thread");
      float* base = p.part + (int64_t)(PH - 1) * MAXSP * (KS<1>::NCT * 16);
      const int tid = threadIdx.x;
      float4* mine = reinterpret_cast<float4*>(base + ((int64_t)slot * KS<1>::NCT + tid) * 16);
#pragma unroll
      for (int i = 0; i < NA / 4; ++i)
        mine[i] = make_float4(acc[4 * i], acc[4 * i + 1], acc[4 * i + 2], acc[4 * i + 3]);
      __threadfence();
      named_bar<1, KS<1>::NCT>();
      if (tid == 0) tab.flag()[0] = atom_acq_rel(cntp + CNT_SP + (PH - 1) * MAXSP + slot / sp, 1) == sp - 1;
      named_bar<1, KS<1>::NCT>();
      if (!tab.flag()[0]) return;
      const int s0 = slot - slot % sp;
#pragma unroll
      for (int i = 0; i < NA; ++i)
        acc[i] = 0.f;
      for (int h = 0; h < sp; ++h) {
        const float4* src = reinterpret_cast<const float4*>(base + ((int64_t)(s0 + h) * KS<1>::NCT + tid) * 16);
#pragma unroll
        for (int i = 0; i < NA / 4; ++i) {
          const float4 v = __ldcg(src + i);
          acc[4 * i] += v.x;
          acc[4 * i + 1] += v.y;
          acc[4 * i + 2] += v.z;
          acc[4 * i + 3] += v.w;
        }
      }
    }
  }
  finish<PH, N, WGN>(p, tab, sbase, cur, cntp, acc, b, tile, ncols, prow0, gscale);
}

template <int PH, int C, int WGN, bool SP, class Load>
DEVI void tile_one(
    const MP& p, const Tab& tab, uint32_t sbase, Cur& cur, int* cntp, Load&& load, uint32_t emptyX, const Grp& gr) {
  constexpr int N = cls_n(C), NA = N / 2;
  float acc[NA];
#pragma unroll
  for (int i = 0; i < NA; ++i)
    acc[i] = 0.f;
  if constexpr (C < NMS)
    units_ms<N>(acc, gr.hi - gr.lo + 1, load, emptyX, threadIdx.x & 31);
  else
    units_rs<N, WGN == 2>(acc, gr.hi - gr.lo + 1, load, emptyX, threadIdx.x & 31);
  tile_end<PH, N, WGN, SP>(p, tab, sbase, cur, cntp, acc, gr.b, gr.t0, gr.slot, gr.sp);
}

template <int PH, int C, int WGN, int NG>
DEVI void group_ms(
    const MP& p, const Tab& tab, int* cntp, uint8_t* smem, uint32_t sbase, Cur& cur, const Ring& rg, const Grp& gr) {
  using S = KS<WGN>;
  constexpr int N = cls_n(C), NT = N / 8;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const uint32_t fullW = sbase + OFF_BAR, emptyW = fullW + 8 * SWMAX, fullX = emptyW + 8 * SWMAX;
  const uint32_t emptyX = fullX + 8 * SXMAX;
  const uint8_t* wring = smem + OFF_RING + rg.sx * rg.xsz;
  const int coff = (warp >> 2) * HU + (warp & 3) * 2048 + lane * 16,
            soff = (warp >> 2) * HU + 8192 + (warp & 3) * 256 + lane * 8;
  const int lr = lane & 7, lm = lane >> 3;
  float acc[NG][2][NT][4];
#pragma unroll
  for (int g = 0; g < NG; ++g)
#pragma unroll
    for (int c = 0; c < 2; ++c)
#pragma unroll
      for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e)
          acc[g][c][j][e] = 0.f;
#pragma unroll 1
  for (int kc = 0; kc < KC; ++kc) {
    const int xs = cur.xs;
    mbar_wait(fullX + 8 * xs, cur.xlap & 1);
    if (++cur.xs == rg.sx) {
      cur.xs = 0;
      ++cur.xlap;
    }
    uint4 cw[NG][4];
    uint2 sv[NG];
#pragma unroll
    for (int g = 0; g < NG; ++g) {
      const int ws = cur.ws;
      mbar_wait(fullW + 8 * ws, cur.wrap & 1);
      const uint8_t* base = wring + ws * S::UB;
#pragma unroll
      for (int kq = 0; kq < 4; ++kq)
        cw[g][kq] = *reinterpret_cast<const uint4*>(base + coff + kq * 512);
      sv[g] = *reinterpret_cast<const uint2*>(base + soff);
      __syncwarp();
      if (lane == 0) mbar_arrive(emptyW + 8 * ws);
      if (++cur.ws == rg.sw) {
        cur.ws = 0;
        ++cur.wrap;
      }
    }
    slab_mma<N, NG>(acc, cw, sv, sbase + OFF_RING + xs * rg.xsz + lr * 128, lm, lr);
    __syncwarp();
    if (lane == 0) mbar_arrive(emptyX + 8 * xs);
  }
#pragma unroll
  for (int g = 0; g < NG; ++g) {
    float v[N / 2];
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e)
        v[4 * j + e] = acc[g][0][j][e] + acc[g][1][j][e];
    tile_end<PH, N, WGN>(p, tab, sbase, cur, cntp, v, gr.b, gr.t0 + g, -1, 1);
  }
}

template <int PH, int WGN, bool SP, class Load>
DEVI void run_claim(
    const MP& p,
    const Tab& tab,
    int* cntp,
    uint8_t* smem,
    uint32_t sbase,
    Cur& cur,
    const Ring& rg,
    Load&& load,
    uint32_t emptyX,
    const Grp& gr) {
  switch (tab.blk_c()[gr.b]) {
    case 0:
      if (gr.ng == 4)
        group_ms<PH, 0, WGN, 4>(p, tab, cntp, smem, sbase, cur, rg, gr);
      else if (gr.ng == 2)
        group_ms<PH, 0, WGN, 2>(p, tab, cntp, smem, sbase, cur, rg, gr);
      else
        tile_one<PH, 0, WGN, SP>(p, tab, sbase, cur, cntp, load, emptyX, gr);
      break;
    case 1:
      if (gr.ng == 2)
        group_ms<PH, 1, WGN, 2>(p, tab, cntp, smem, sbase, cur, rg, gr);
      else
        tile_one<PH, 1, WGN, SP>(p, tab, sbase, cur, cntp, load, emptyX, gr);
      break;
    case 2:
      if constexpr (WGN == 2) {
        if (gr.ng == 2) {
          group_ms<PH, 2, WGN, 2>(p, tab, cntp, smem, sbase, cur, rg, gr);
          break;
        }
      }
      tile_one<PH, 2, WGN, SP>(p, tab, sbase, cur, cntp, load, emptyX, gr);
      break;
    case 3:
      tile_one<PH, 3, WGN, SP>(p, tab, sbase, cur, cntp, load, emptyX, gr);
      break;
    case 4:
      if constexpr (WGN == 2) tile_one<PH, 4, WGN, SP>(p, tab, sbase, cur, cntp, load, emptyX, gr);
      break;
    case 5:
      if constexpr (WGN == 2) tile_one<PH, 5, WGN, SP>(p, tab, sbase, cur, cntp, load, emptyX, gr);
      break;
    case 6:
      if constexpr (WGN == 2) tile_one<PH, 6, WGN, SP>(p, tab, sbase, cur, cntp, load, emptyX, gr);
      break;
    case 7:
      if constexpr (WGN == 2) tile_one<PH, 7, WGN, SP>(p, tab, sbase, cur, cntp, load, emptyX, gr);
      break;
    case 8:
      if constexpr (WGN == 2) tile_one<PH, 8, WGN, SP>(p, tab, sbase, cur, cntp, load, emptyX, gr);
      break;
    default:
      if constexpr (WGN == 2) tile_one<PH, 9, WGN, SP>(p, tab, sbase, cur, cntp, load, emptyX, gr);
      break;
  }
}

template <int WGN, bool SP>
DEVI void gemm_claims(const MP& p, const Tab& tab, uint8_t* smem, uint32_t sbase, Cur& cur, const Ring& rg, int* cntp) {
  using S = KS<WGN>;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const uint32_t fullW = sbase + OFF_BAR, emptyW = fullW + 8 * SWMAX, fullX = emptyW + 8 * SWMAX;
  const uint32_t emptyX = fullX + 8 * SXMAX, cbar = emptyX + 8 * SXMAX;
  const int coff = (warp >> 2) * HU + (warp & 3) * 2048 + lane * 16,
            soff = (warp >> 2) * HU + 8192 + (warp & 3) * 256 + lane * 8;
  auto load = [&](int n, uint4(&cw)[4], uint2& sv, uint32_t& xa) {
    const int ws = cur.ws;
    mbar_wait(fullW + 8 * ws, cur.wrap & 1);
    const uint8_t* base = smem + OFF_RING + rg.sx * rg.xsz + ws * S::UB;
#pragma unroll
    for (int kq = 0; kq < 4; ++kq)
      cw[kq] = *reinterpret_cast<const uint4*>(base + coff + kq * 512);
    sv = *reinterpret_cast<const uint2*>(base + soff);
    __syncwarp();
    if (lane == 0) mbar_arrive(emptyW + 8 * ws);
    if (++cur.ws == rg.sw) {
      cur.ws = 0;
      ++cur.wrap;
    }
    (void)n;
    const int xs = cur.xs;
    mbar_wait(fullX + 8 * xs, cur.xlap & 1);
    xa = sbase + OFF_RING + xs * rg.xsz;
    if (++cur.xs == rg.sx) {
      cur.xs = 0;
      ++cur.xlap;
    }
    return xs;
  };
#pragma unroll 1
  for (int seq = 0;; ++seq) {
    Grp gr;
    const int ph = take<SP>(tab, cbar, seq, gr);
    if (ph == 0) break;
    if (ph == 1)
      run_claim<1, WGN, SP>(p, tab, cntp, smem, sbase, cur, rg, load, emptyX, gr);
    else
      run_claim<2, WGN, SP>(p, tab, cntp, smem, sbase, cur, rg, load, emptyX, gr);
  }
}

template <int WGN, bool SP>
__global__ void __launch_bounds__(KS<WGN>::THREADS, 3 - WGN) moe_kernel(const __grid_constant__ Maps maps, MP p) {
  using S = KS<WGN>;
  constexpr int NCT = S::NCT, NW = S::NW;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  const uint32_t sbase = smem_u32(smem);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const Tab tab{smem};
  const uint32_t bars = sbase + OFF_BAR;
  const int m = p.m, G = gridDim.x;

  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (tid == 0) {
    for (int i = 0; i < SWMAX; ++i) {
      mbar_init(bars + 8 * i, 1);
      mbar_init(bars + 8 * (SWMAX + i), NCT / 32);
    }
    for (int i = 0; i < SXMAX; ++i) {
      mbar_init(bars + 8 * (2 * SWMAX + i), 1);
      mbar_init(bars + 8 * (2 * SWMAX + SXMAX + i), NCT / 32);
    }
    for (int i = 0; i < QN; ++i)
      mbar_init(bars + 8 * (2 * SWMAX + 2 * SXMAX + i), 1);
    for (int i = 0; i < SQ; ++i) {
      mbar_init(bars + 8 * (BAR_SIG + i), NCT / 32);
      mbar_init(bars + 8 * (BAR_SIG + SQ + i), 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const unsigned epoch = ld_relaxed_u(p.gbar + 1);
  int es[TOPK];
  uint32_t mask = 0;
#pragma unroll
  for (int s = 0; s < TOPK; ++s)
    es[s] = -1;
  if (tid < m) {
    const int4 i0 = __ldg(reinterpret_cast<const int4*>(p.ids + tid * TOPK));
    const int4 i1 = __ldg(reinterpret_cast<const int4*>(p.ids + tid * TOPK) + 1);
    const int v[TOPK] = {i0.x, i0.y, i0.z, i0.w, i1.x, i1.y, i1.z, i1.w};
#pragma unroll
    for (int s = 0; s < TOPK; ++s) {
      const int e = v[s] - p.start;
      if (e >= 0 && e < LOCAL) {
        es[s] = e;
        mask |= 1u << e;
      }
    }
  }
  unsigned myb = 0;
#pragma unroll
  for (int e = 0; e < LOCAL; ++e) {
    const unsigned bb = __ballot_sync(0xffffffffu, (mask >> e) & 1u);
    if (lane == e) myb = bb;
  }
  tab.bal()[warp * 32 + lane] = myb;
  __syncthreads();
  if (warp == 0) {
    int np = 0;
    for (int w = 0; w < NW; ++w) {
      tab.wpre()[w * 32 + lane] = np;
      np += __popc(tab.bal()[w * 32 + lane]);
    }
    const int n = p.tm ? (np > 0 ? 8 : 0) : np;
    if (lane == 0) tab.flag()[2] = p.tm ? m : 0;
    int incl = n;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += v;
    }
    tab.cnt()[lane] = n;
    tab.off()[lane] = incl - n;
    if (lane == 31) tab.off()[32] = incl;
    const int nbk = (n + NTM - 1) / NTM;
    int binc = nbk;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, binc, o);
      if (lane >= o) binc += v;
    }
    const int b0 = binc - nbk;
    tab.eb()[lane] = b0;
    if (lane == 31) tab.eb()[32] = binc;
    int ccls[3];
#pragma unroll
    for (int qq = 0; qq < 3; ++qq)
      ccls[qq] = cls_of(n / max(nbk, 1) + (qq < n % max(nbk, 1) ? 1 : 0));
    int ppre = incl - n;
#pragma unroll
    for (int qq = 0; qq < 3; ++qq) {
      if (qq < nbk) {
        const int sz = n / nbk + (qq < n % nbk ? 1 : 0);
        tab.blk_e()[b0 + qq] = lane;
        tab.blk_p()[b0 + qq] = ppre;
        tab.blk_n()[b0 + qq] = sz;
        tab.blk_c()[b0 + qq] = ccls[qq];
        ppre += sz;
      }
    }
    int cmax = nbk > 0 ? ccls[0] : 0;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
      cmax = max(cmax, __shfl_xor_sync(0xffffffffu, cmax, o));
    if (lane == 31) tab.nblk()[0] = binc;
    if (lane == 0) {
      tab.meta()[6] = cls_n(cmax);
      if constexpr (SP) tab.meta()[7] = 0;
    }
  }
  __syncthreads();
  {
    const int nb = tab.nblk()[0];
    if (tid < nb) {
      const int c = tab.blk_c()[tid];
      int r = 0;
      for (int j = 0; j < nb; ++j) {
        const int cj = tab.blk_c()[j];
        r += cj > c || (cj == c && j < tid);
      }
      tab.ord()[r] = tid;
    }
  }
  __syncthreads();
  if (warp < 2) {
    const int ph = warp + 1, tt = ph == 1 ? S::TT1 : S::TT2, nb = tab.nblk()[0];
    const int share = nb * tt * KC / G;
    const int sp = WGN == 1 && SP ? (nb * tt * 4 <= G ? 4 : nb * tt * 2 <= G ? 2 : 1) : 1;
    const int ngp = sp > 1                                     ? 1
                    : share >= 128                             ? 4
                    : share >= (WGN == 2 && ph == 2 ? 32 : 64) ? 2
                    : (WGN == 1 && !SP && ph == 1)             ? 2
                                                               : 1;
    const int kt = WGN == 1 ? nb : max(0, nb - G / tt);
    int* cp = tab.cp() + (ph - 1) * (MAXB + 1);
    int carry = 0;
#pragma unroll 1
    for (int base = 0; base < nb; base += 32) {
      const int k = base + lane;
      int v = 0;
      if (k < nb) {
        const int c = tab.blk_c()[tab.ord()[k]];
        v = sp > 1 ? tt * sp : k < kt ? tt / (c < NMS ? min(ngp, gmax<WGN>(c)) : 1) : tt;
      }
      int incl = v;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int u = __shfl_up_sync(0xffffffffu, incl, o);
        if (lane >= o) incl += u;
      }
      if (k < nb) cp[k] = carry + incl - v;
      carry += __shfl_sync(0xffffffffu, incl, 31);
    }
    if (lane == 0) {
      cp[nb] = carry;
      tab.meta()[ph - 1] = kt;
      tab.meta()[2 + ph - 1] = ngp;
      tab.meta()[4 + ph - 1] = carry;
      if constexpr (SP) atomicOr(&tab.meta()[7], sp << (4 * (ph - 1)));
    }
  }
  if (tid < m) {
    const unsigned lt = (1u << lane) - 1u;
#pragma unroll
    for (int s = 0; s < TOPK; ++s) {
      const int e = es[s];
      int pos = -1;
      if (e >= 0) {
        pos = p.tm ? tab.off()[e] + tid
                   : tab.off()[e] + tab.wpre()[warp * 32 + e] + __popc(tab.bal()[warp * 32 + e] & lt);
        tab.fop()[pos] = (int16_t)(tid * TOPK + s);
      }
      tab.pof()[tid * TOPK + s] = (int16_t)pos;
    }
  }
  __syncthreads();
  const Ring rg = ring_of<WGN>(tab);
  int* cntp = p.cnt + (epoch & 1) * CNT_PER;
  if (warp == NCT / 32) {
    if (lane == 0) produce_w<WGN, SP>(p, tab, cntp, sbase, rg);
    return;
  }
  if (warp == NCT / 32 + 1) {
    produce_x<WGN, SP>(maps, tab, sbase, cntp, rg);
    return;
  }
  if (WGN == 2 && warp == NCT / 32 + 2) {
    if (lane == 0) {
      const uint32_t sigF = bars + 8 * BAR_SIG, sigE = sigF + 8 * SQ;
#pragma unroll 1
      for (int s = 0;; ++s) {
        const int q = s % SQ;
        mbar_wait(sigF + 8 * q, (s / SQ) & 1);
        const int idx = tab.sigq()[q];
        if (idx < 0) break;
        mbar_arrive(sigE + 8 * q);
        red_release(cntp + idx, 1);
      }
    }
    return;
  }
  {
    int* other = p.cnt + ((epoch + 1) & 1) * CNT_PER;
    const int per = (CNT_PER + G - 1) / G, z0 = blockIdx.x * per, z1 = min(CNT_PER, z0 + per);
    for (int i = z0 + tid; i < z1; i += NCT)
      other[i] = 0;
  }
  {
    const int pairs = p.tm ? m : tab.off()[LOCAL];
    constexpr int PER = H / 8 / NCT, RG = WGN == 2 ? 4 : 2;
    for (int pr0 = blockIdx.x; pr0 < pairs; pr0 += RG * G) {
      uint4 v[RG][PER];
#pragma unroll
      for (int r = 0; r < RG; ++r) {
        const int pr = pr0 + r * G;
        if (pr < pairs) {
          const uint4* src = reinterpret_cast<const uint4*>(p.x + (int64_t)(p.tm ? pr : tab.fop()[pr] / TOPK) * H);
#pragma unroll
          for (int i = 0; i < PER; ++i)
            v[r][i] = __ldg(src + tid + i * NCT);
        }
      }
#pragma unroll
      for (int r = 0; r < RG; ++r) {
        const int pr = pr0 + r * G;
        if (pr < pairs) {
          uint32_t* dst = reinterpret_cast<uint32_t*>(p.xg + (int64_t)pr * H);
#pragma unroll
          for (int i = 0; i < PER; ++i) {
            const uint32_t vv[4] = {v[r][i].x, v[r][i].y, v[r][i].z, v[r][i].w};
            const int ch = tid + i * NCT, grp = ch >> 3, qq = ch & 7;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const int wp = 4 * qq + k;
              dst[grp * 32 + 8 * ((wp >> 1) & 3) + 4 * (wp & 1) + (wp >> 3)] = vv[k];
            }
          }
        }
      }
    }
    asm volatile("fence.proxy.async.global;" ::: "memory");  // read by TMA (async proxy) in other CTAs
    named_bar<1, NCT>();
    if (tid == 0) {
      int* xr = cntp + CNT_XR;
      for (int pr = blockIdx.x; pr < pairs; pr += G)
        red_release(xr + (p.tm ? 0 : tab.blk_of(pr)), 1);
    }
  }
  Cur cur{0, 0, 0, 0, 0};
  if (WGN == 2 && warp >= 4) bar_arrive_id(2, 256);
  gemm_claims<WGN, SP>(p, tab, smem, sbase, cur, rg, cntp);
  post_signal(tab, sbase, cur, -1);
  if (WGN == 2 && warp < 4) bar_sync_id(2, 256);

  uint4* stg = reinterpret_cast<uint4*>(smem + OFF_RING);
  float* scl = reinterpret_cast<float*>(smem + OFF_RING + TOPK * H * 2);
  const float4* nw4 = reinterpret_cast<const float4*>(p.normw);
  const int* ydone = cntp + CNT_YD;
  const bool dyn = m > G;
  int tok = blockIdx.x;
  for (;; tok += G) {
    if (dyn && tid == 0) tab.flag()[1] = atomicAdd(cntp + CNT_TK, 1);
    named_bar<1, NCT>();
    if (dyn) tok = tab.flag()[1];
    if (tok >= m) break;
    if (warp == 0) {
      const int pos = lane < TOPK ? tab.pof()[tok * TOPK + lane] : -1;
      const int b = pos >= 0 ? tab.blk_of(pos) : -1;
      while (!__all_sync(0xffffffffu, b < 0 || ld_relaxed(ydone + b) >= S::TT2))
        __nanosleep(32);
      fence_acquire();
    }
    named_bar<1, NCT>();
    for (int sl = warp; sl < TOPK; sl += NCT / 32) {
      const int pos = tab.pof()[tok * TOPK + sl];
      if (pos < 0) continue;
      const uint4* yr = reinterpret_cast<const uint4*>(p.y + (int64_t)pos * H);
      constexpr int NQ = H / 8 / 32;
      uint4 q[NQ];
#pragma unroll
      for (int i = 0; i < NQ; ++i)
        q[i] = __ldcg(yr + lane + 32 * i);
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < NQ; ++i) {
        const uint32_t vv[4] = {q[i].x, q[i].y, q[i].z, q[i].w};
        const float4 wa = __ldg(nw4 + 2 * (lane + 32 * i)), wb = __ldg(nw4 + 2 * (lane + 32 * i) + 1);
        const float wk[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float2 two = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv[k]));
          const float fx = two.x * wk[2 * k], fy = two.y * wk[2 * k + 1];
          ss = fmaf(fx, fx, fmaf(fy, fy, ss));
        }
        stg[sl * (H / 8) + lane + 32 * i] = q[i];
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        ss += __shfl_xor_sync(0xffffffffu, ss, off);
      if (lane == 0) {
        scl[sl] = rsqrtf(ss / H + 1e-8f);
        scl[TOPK + sl] = p.tw[tok * TOPK + sl];
      }
    }
    named_bar<1, NCT>();
    constexpr int EPT = H / NCT, NV = EPT / 8;
    float o[EPT], wv[EPT];
#pragma unroll
    for (int k = 0; k < EPT / 4; ++k) {
      const float4 w4 = __ldg(nw4 + tid * (EPT / 4) + k);
      wv[4 * k] = w4.x, wv[4 * k + 1] = w4.y, wv[4 * k + 2] = w4.z, wv[4 * k + 3] = w4.w;
    }
#pragma unroll
    for (int k = 0; k < EPT; ++k)
      o[k] = 0.f;
    for (int sl = 0; sl < TOPK; ++sl) {
      if (tab.pof()[tok * TOPK + sl] < 0) continue;
      const float rs = scl[sl], sc = scl[TOPK + sl];
#pragma unroll
      for (int v = 0; v < NV; ++v) {
        const uint4 q4 = stg[sl * (H / 8) + tid * NV + v];
        const uint32_t vv[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float2 two = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv[k]));
          o[8 * v + 2 * k] = fmaf(two.x * wv[8 * v + 2 * k] * rs, sc, o[8 * v + 2 * k]);
          o[8 * v + 2 * k + 1] = fmaf(two.y * wv[8 * v + 2 * k + 1] * rs, sc, o[8 * v + 2 * k + 1]);
        }
      }
    }
    uint4* orow = reinterpret_cast<uint4*>(p.out + (int64_t)tok * H) + tid * NV;
#pragma unroll
    for (int v = 0; v < NV; ++v)
      orow[v] = make_uint4(
          pack_bf2(o[8 * v], o[8 * v + 1]),
          pack_bf2(o[8 * v + 2], o[8 * v + 3]),
          pack_bf2(o[8 * v + 4], o[8 * v + 5]),
          pack_bf2(o[8 * v + 6], o[8 * v + 7]));
  }
  named_bar<1, NCT>();
  if (tid == 0) {
    __threadfence();
    if (atomicAdd(p.gbar, 1u) == gridDim.x - 1) {
      p.gbar[0] = 0;
      __threadfence();
      atomicAdd(p.gbar + 1, 1u);
    }
  }
}

CUtensorMap make_map(const void* ptr, int64_t rows, int64_t cols, int box_rows) {
  CUtensorMap map;
  const cuuint64_t dims[3] = {64, (cuuint64_t)rows, (cuuint64_t)(cols / 64)};
  const cuuint64_t strides[2] = {(cuuint64_t)cols * 2, 128};
  const cuuint32_t box[3] = {64, (cuuint32_t)box_rows, 4};
  const cuuint32_t estr[3] = {1, 1, 1};
  const CUresult r = cuTensorMapEncodeTiled(
      &map,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      3,
      const_cast<void*>(ptr),
      dims,
      strides,
      box,
      estr,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  return map;
}

}  // namespace decode

void moe(
    torch::Tensor x,
    torch::Tensor ids,
    torch::Tensor tw,
    torch::Tensor w13,
    torch::Tensor w2,
    torch::Tensor gs13,
    torch::Tensor gs2,
    torch::Tensor normw,
    torch::Tensor out,
    torch::Tensor xg,
    torch::Tensor inter,
    torch::Tensor y,
    torch::Tensor part,
    torch::Tensor cnt,
    torch::Tensor gbar,
    int64_t start,
    int64_t grid) {
  using namespace decode;
  MP p;
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.ids = ids.data_ptr<int>();
  p.tw = tw.data_ptr<float>();
  p.w13 = reinterpret_cast<const uint8_t*>(w13.data_ptr());
  p.w2 = reinterpret_cast<const uint8_t*>(w2.data_ptr());
  p.gs13 = gs13.data_ptr<float>();
  p.gs2 = gs2.data_ptr<float>();
  p.normw = normw.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.xg = reinterpret_cast<__nv_bfloat16*>(xg.data_ptr());
  p.inter = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr());
  p.y = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
  p.cnt = cnt.data_ptr<int>();
  p.part = part.data_ptr<float>();
  p.gbar = reinterpret_cast<unsigned*>(gbar.data_ptr());
  p.m = static_cast<int>(x.size(0));
  p.tm = p.m <= 8 ? 1 : 0;
  p.start = static_cast<int>(start);
  const int wgn = p.m <= 32 ? 1 : 2, ctas = static_cast<int>(grid) * (3 - wgn);
  TORCH_CHECK(
      p.m * TOPK <= MAXP && x.size(1) == H && p.m <= (wgn == 1 ? KS<1>::THREADS : KS<2>::THREADS), "moe shapes");
  TORCH_CHECK(
      cnt.numel() >= 2 * CNT_PER && xg.size(0) >= MAXP && part.numel() >= 2 * MAXSP * KS<1>::NCT * 16, "moe scratch");
  static Maps maps;
  static const void* mapped[2] = {nullptr, nullptr};
  if (mapped[0] != p.xg || mapped[1] != p.inter) {
    for (int c = 0; c < NCLS; ++c) {
      maps.x[c] = make_map(p.xg, MAXP, H, cls_n(c));
      maps.z[c] = make_map(p.inter, MAXP, I, cls_n(c));
    }
    mapped[0] = p.xg;
    mapped[1] = p.inter;
  }
  static bool configured = false;
  if (!configured) {
    C10_CUDA_CHECK(
        cudaFuncSetAttribute(moe_kernel<1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, KS<1>::SMEM));
    C10_CUDA_CHECK(cudaFuncSetAttribute(moe_kernel<1, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, KS<1>::SMEM));
    C10_CUDA_CHECK(
        cudaFuncSetAttribute(moe_kernel<2, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, KS<2>::SMEM));
    configured = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(ctas);
  cfg.blockDim = dim3(wgn == 1 ? KS<1>::THREADS : KS<2>::THREADS);
  cfg.dynamicSmemBytes = wgn == 1 ? KS<1>::SMEM : KS<2>::SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  if (wgn == 1 && p.m == 1)
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, moe_kernel<1, true>, maps, p));
  else if (wgn == 1)
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, moe_kernel<1, false>, maps, p));
  else
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, moe_kernel<2, false>, maps, p));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace prefill {

constexpr int H = 4096;
constexpr int I = 4096;
constexpr int LOCAL = 32;
constexpr int KU = 256;
constexpr int KC = H / KU;
constexpr int WU = 18432;
constexpr int HU = 9216;
constexpr int T1 = I / 64;
constexpr int T2 = H / 128;
constexpr int NTW = 256;
constexpr int NCLS = 13;
__host__ __device__ constexpr int cls_w(int c) {
  return c < 2 ? 8 << c : c < 9 ? 32 + 16 * (c - 2) : 128 + 32 * (c - 8);
}
__host__ __device__ constexpr int cls_of(int n) {
  return n <= 8 ? 0 : n <= 16 ? 1 : n <= 128 ? (n + 15) / 16 : 8 + (n - 97) / 32;
}
constexpr int JC = 4;
constexpr int NCT = 256;
constexpr int THREADS = NCT + 128;
constexpr int SWMAX = 12, SXMAX = 8, QN = 16;
constexpr int SMEM = 232448;
constexpr int TB_CNT = 0, TB_OFF = 32, TB_NJ = 64, TB_RTB = 96, TB_ORD = 128, TB_CP1 = 160, TB_CP2 = 196;
constexpr int TB_META = 232;
constexpr int TB_Q = 240;
constexpr int QE = 16;
constexpr int OFF_BAR = 2048;
constexpr int NBAR = 2 * SWMAX + 2 * SXMAX + QN;
constexpr int OFF_RING = (OFF_BAR + 512 + 1023) / 1024 * 1024;
constexpr int EPI_BAR = 4;
constexpr int AVAIL = SMEM - 1024 - OFF_RING;
static_assert((TB_Q + QE * QN) * 4 <= OFF_BAR && NBAR * 8 <= 512, "smem layout");
static_assert(AVAIL >= 5 * NTW * 128 + 3 * WU, "rings");
constexpr int CNT_HDR = 16;
constexpr int SET_ZR = 16;

DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}" ::"r"(bar), "r"(bytes)
               : "memory");
}
DEVI void tma2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(
          dst),
      "l"(reinterpret_cast<uint64_t>(map)),
      "r"(c0),
      "r"(c1),
      "r"(bar)
      : "memory");
}
DEVI void bulk1d(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
               "l"(src),
               "r"(bytes),
               "r"(bar)
               : "memory");
}
DEVI void mbar_arrive_cnt(uint32_t bar, uint32_t n) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0], %1;\n}" ::"r"(bar), "r"(n) : "memory");
}
DEVI void stsm4t(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr),
               "r"(r0),
               "r"(r1),
               "r"(r2),
               "r"(r3)
               : "memory");
}
DEVI void stsm2t(uint32_t addr, uint32_t r0, uint32_t r1) {
  asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};" ::"r"(addr), "r"(r0), "r"(r1)
               : "memory");
}
DEVI void stsm1t(uint32_t addr, uint32_t r0) {
  asm volatile("stmatrix.sync.aligned.m8n8.x1.trans.shared.b16 [%0], {%1};" ::"r"(addr), "r"(r0) : "memory");
}
DEVI void tma_store2d(const CUtensorMap* map, uint32_t src, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];" ::"l"(
                   reinterpret_cast<uint64_t>(map)),
               "r"(src),
               "r"(c0),
               "r"(c1)
               : "memory");
}
DEVI float marlin_out(float sum, float gs) {
  return bf16r(bf16r(sum) * gs);
}
DEVI void pdl_trigger() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
DEVI void pdl_wait() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}

DEVI void wgrs160(float* d, const uint32_t (&a)[4], uint64_t db) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %85, 0;\n"
      " wgmma.mma_async.sync.aligned.m64n160k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
      "%13, "
      "%14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, "
      "%36, "
      "%37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, "
      "%59, "
      "%60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79}, {%80, %81, "
      "%82, %83}, %84, p, 1, 1, 0;\n}\n"
      : ACC8(d, 0),
        ACC8(d, 8),
        ACC8(d, 16),
        ACC8(d, 24),
        ACC8(d, 32),
        ACC8(d, 40),
        ACC8(d, 48),
        ACC8(d, 56),
        ACC8(d, 64),
        ACC8(d, 72)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
DEVI void wgrs192(float* d, const uint32_t (&a)[4], uint64_t db) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %101, 0;\n"
      " wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
      "%13, "
      "%14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, "
      "%36, "
      "%37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, "
      "%59, "
      "%60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, "
      "%82, "
      "%83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95}, {%96, %97, %98, %99}, %100, p, 1, 1, 0;\n}\n"
      : ACC8(d, 0),
        ACC8(d, 8),
        ACC8(d, 16),
        ACC8(d, 24),
        ACC8(d, 32),
        ACC8(d, 40),
        ACC8(d, 48),
        ACC8(d, 56),
        ACC8(d, 64),
        ACC8(d, 72),
        ACC8(d, 80),
        ACC8(d, 88)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
DEVI void wgrs224(float* d, const uint32_t (&a)[4], uint64_t db) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %117, 0;\n"
      " wgmma.mma_async.sync.aligned.m64n224k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
      "%13, "
      "%14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, "
      "%36, "
      "%37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, "
      "%59, "
      "%60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, "
      "%82, "
      "%83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, "
      "%104, "
      "%105, %106, %107, %108, %109, %110, %111}, {%112, %113, %114, %115}, %116, p, 1, 1, 0;\n}\n"
      : ACC8(d, 0),
        ACC8(d, 8),
        ACC8(d, 16),
        ACC8(d, 24),
        ACC8(d, 32),
        ACC8(d, 40),
        ACC8(d, 48),
        ACC8(d, 56),
        ACC8(d, 64),
        ACC8(d, 72),
        ACC8(d, 80),
        ACC8(d, 88),
        ACC8(d, 96),
        ACC8(d, 104)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
DEVI void wgrs256(float* d, const uint32_t (&a)[4], uint64_t db) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %133, 0;\n"
      " wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
      "%13, "
      "%14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, "
      "%36, "
      "%37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, "
      "%59, "
      "%60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, "
      "%82, "
      "%83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, "
      "%104, "
      "%105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, "
      "%123, "
      "%124, %125, %126, %127}, {%128, %129, %130, %131}, %132, p, 1, 1, 0;\n}\n"
      : ACC8(d, 0),
        ACC8(d, 8),
        ACC8(d, 16),
        ACC8(d, 24),
        ACC8(d, 32),
        ACC8(d, 40),
        ACC8(d, 48),
        ACC8(d, 56),
        ACC8(d, 64),
        ACC8(d, 72),
        ACC8(d, 80),
        ACC8(d, 88),
        ACC8(d, 96),
        ACC8(d, 104),
        ACC8(d, 112),
        ACC8(d, 120)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
DEVI void wgrs8(float* d, const uint32_t (&a)[4], uint64_t db) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %9, 0;\n"
      " wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
      : ACC4(d, 0)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
DEVI void wgrs16(float* d, const uint32_t (&a)[4], uint64_t db) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %13, 0;\n"
      " wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, "
      "%12, p, 1, 1, 0;\n}\n"
      : ACC8(d, 0)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
template <int N>
DEVI void wgrs(float* d, const uint32_t (&a)[4], uint64_t db) {
  if constexpr (N == 8)
    wgrs8(d, a, db);
  else if constexpr (N == 16)
    wgrs16(d, a, db);
  else if constexpr (N == 48)
    wgrs48(d, a, db);
  else if constexpr (N == 80)
    wgrs80(d, a, db);
  else if constexpr (N == 112)
    wgrs112(d, a, db);
  else if constexpr (N == 32)
    wgrs32(d, a, db);
  else if constexpr (N == 64)
    wgrs64(d, a, db);
  else if constexpr (N == 96)
    wgrs96(d, a, db);
  else if constexpr (N == 128)
    wgrs128(d, a, db);
  else if constexpr (N == 160)
    wgrs160(d, a, db);
  else if constexpr (N == 192)
    wgrs192(d, a, db);
  else if constexpr (N == 224)
    wgrs224(d, a, db);
  else
    wgrs256(d, a, db);
}

DEVI int kperm(int j) {
  const int jj = j & 63, c = jj >> 4, s = (jj >> 2) & 3, h = (jj >> 1) & 1, b = jj & 1;
  return (j & ~63) | (16 * s + 8 * h + 2 * c + b);
}

struct Maps {
  CUtensorMap x[NCLS];
  CUtensorMap z[NCLS];
  CUtensorMap y[NCLS];
};
struct PP {
  const uint8_t* w13;
  const uint8_t* w2;
  const float* gs13;
  const float* gs2;
  const int* cnt;
  int* counters;
  int rows, cnt_per, cap;
};
struct Ent {
  int ph, e, t, row0, ncols, cls, rt, nj, xrow0;
};
struct Ring {
  int xsz, sx, sw;
};
DEVI Ring ring_of(int nmax) {
  Ring r;
  r.xsz = nmax * 128;
  r.sx = min(SXMAX, max(3, (AVAIL - 3 * WU) / r.xsz));
  r.sw = min(SWMAX, (AVAIL - r.sx * r.xsz) / WU);
  return r;
}
struct Cur {
  int ws, wrap;
  int xs, xlap;
};

DEVI void build_table(const PP& p, int* tb, int lane) {
  int c = min(max(0, p.cnt[lane]), p.cap);
  const int cp = (c + 31) & ~31;
  int incl = cp;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += v;
  }
  const int off = min(incl - cp, p.rows);
  c = min(c, max(0, p.rows - 32 - off));
  const int nj = (c + NTW - 1) / NTW;
  int rinc = nj;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, rinc, o);
    if (lane >= o) rinc += v;
  }
  int r = 0;
#pragma unroll 1
  for (int i = 0; i < LOCAL; ++i) {
    const int ci = __shfl_sync(0xffffffffu, c, i);
    r += (ci > c) || (ci == c && i < lane);
  }
  tb[TB_CNT + lane] = c;
  tb[TB_OFF + lane] = off;
  tb[TB_NJ + lane] = nj;
  tb[TB_RTB + lane] = rinc - nj;
  tb[TB_ORD + r] = lane;
  __syncwarp();
  const int er = tb[TB_ORD + lane];
  const int njr = __shfl_sync(0xffffffffu, nj, er);
  int pinc = njr;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, pinc, o);
    if (lane >= o) pinc += v;
  }
  tb[TB_CP1 + lane] = T1 * (pinc - njr);
  tb[TB_CP2 + lane] = T2 * (pinc - njr);
  const int total = __shfl_sync(0xffffffffu, pinc, 31);
  int w = c > 0 ? cls_w(cls_of(min(NTW, c))) : 8;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    w = max(w, __shfl_xor_sync(0xffffffffu, w, o));
  if (lane == 0) {
    tb[TB_CP1 + 32] = T1 * total;
    tb[TB_CP2 + 32] = T2 * total;
    tb[TB_META] = T1 * total;
    tb[TB_META + 1] = (T1 + T2) * total;
    tb[TB_META + 2] = w;
    tb[TB_META + 3] = p.cap;
  }
}

DEVI Ent decode(const int* tb, int q) {
  const int c1 = tb[TB_META];
  const int ph = q < c1 ? 1 : 2, r = ph == 1 ? q : q - c1, tt = ph == 1 ? T1 : T2;
  const int* cp = tb + (ph == 1 ? TB_CP1 : TB_CP2);
  int lo = 0, hi = LOCAL - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (cp[mid] <= r)
      lo = mid;
    else
      hi = mid - 1;
  }
  const int e = tb[TB_ORD + lo], nj = tb[TB_NJ + e], rr = r - cp[lo];
  const int nfull = nj / JC, span = tt * JC;
  int t, j;
  if (rr < nfull * span) {
    const int jc = rr / span, u = rr - jc * span;
    t = u / JC;
    j = jc * JC + (u - t * JC);
  } else {
    const int m = nj - nfull * JC, u = rr - nfull * span;
    t = u / m;
    j = nfull * JC + (u - t * m);
  }
  Ent en;
  en.ph = ph;
  en.e = e;
  en.t = t;
  en.row0 = tb[TB_OFF + e] + NTW * j;
  en.ncols = min(NTW, tb[TB_CNT + e] - NTW * j);
  en.cls = cls_of(en.ncols);
  en.rt = tb[TB_RTB + e] + j;
  en.nj = nj;
  en.xrow0 = e * tb[TB_META + 3] + NTW * j;
  return en;
}
DEVI void post(int* queue, uint32_t cbar, int seq, const Ent& en) {
  int* q = queue + (seq % QN) * QE;
  q[0] = en.ph;
  q[1] = en.e;
  q[2] = en.t;
  q[3] = en.row0;
  q[4] = en.ncols;
  q[5] = en.cls;
  q[6] = en.rt;
  q[7] = en.nj;
  q[8] = en.xrow0;
  mbar_arrive(cbar + 8 * (seq % QN));
}
DEVI Ent take(const int* queue, uint32_t cbar, int seq) {
  mbar_wait(cbar + 8 * (seq % QN), (seq / QN) & 1);
  const int* q = queue + (seq % QN) * QE;
  return Ent{q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7], q[8]};
}

DEVI void produce_w(const PP& p, int* cntp, int* tb, uint32_t sbase, const Ring& rg, int q) {
  const uint32_t fullW = sbase + OFF_BAR, emptyW = fullW + 8 * SWMAX, cbar = fullW + 8 * (2 * SWMAX + 2 * SXMAX);
  const uint32_t wring = sbase + OFF_RING + rg.sx * rg.xsz;
  const int total = tb[TB_META + 1];
  int ws = 0, wrap = 0, seq = 0;
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
#pragma unroll 1
  for (; q < total; ++seq) {
    const Ent en = decode(tb, q);
    q = atomicAdd(cntp, 1);
    post(tb + TB_Q, cbar, seq, en);

    const uint8_t* src =
        en.ph == 1 ? p.w13 + (int64_t)(en.e * T1 + en.t) * KC * WU : p.w2 + (int64_t)(en.e * T2 + en.t) * KC * WU;
#pragma unroll 1
    for (int kc = 0; kc < KC; ++kc) {
      if (wrap > 0) mbar_wait(emptyW + 8 * ws, (wrap - 1) & 1);

      const uint32_t bar = fullW + 8 * ws;
      mbar_expect_tx(bar, WU);
      if (en.nj == 1)
        bulk1d_stream(wring + ws * WU, src + kc * WU, WU, bar, pol);
      else
        bulk1d(wring + ws * WU, src + kc * WU, WU, bar);
      if (++ws == rg.sw) {
        ws = 0;
        ++wrap;
      }
    }
  }
  post(tb + TB_Q, cbar, seq, Ent{0, 0, 0, 0, 0, 0, 0, 0, 0});
}

DEVI void produce_x(const PP& p, const Maps& maps, int* cntp, const int* tb, uint32_t sbase, const Ring& rg) {
  const uint32_t fullX = sbase + OFF_BAR + 16 * SWMAX, emptyX = fullX + 8 * SXMAX, cbar = emptyX + 8 * SXMAX;
  const uint32_t xring = sbase + OFF_RING;
  const int lane = threadIdx.x & 31;
  int xs = 0, lap = 0, seen = -1;
  unsigned ready = 0;
#pragma unroll 1
  for (int seq = 0;; ++seq) {
    const Ent en = take(tb + TB_Q, cbar, seq);
    if (en.ph == 0) return;
    const CUtensorMap* map = en.ph == 1 ? &maps.x[en.cls] : &maps.z[en.cls];
    if (en.ph == 2 && en.rt != seen) {
      seen = en.rt;
      ready = 0;
    }
    const uint32_t bytes = (uint32_t)cls_w(en.cls) * 128;
    const int* zr = cntp + SET_ZR + en.rt * 16;
    const int brow = en.ph == 1 ? en.xrow0 : en.row0;

#pragma unroll 1
    for (int s = 0; s < 4 * KC; ++s) {
      if (en.ph == 2 && !((ready >> (s >> 2)) & 1)) {
        for (;;) {
          const bool mine = lane < KC && ld_relaxed(zr + lane) >= 4;
          ready |= __ballot_sync(0xffffffffu, mine) & 0xFFFFu;
          if ((ready >> (s >> 2)) & 1) break;
          __nanosleep(64);
        }
        fence_acquire();
        asm volatile("fence.proxy.async.global;" ::: "memory");
      }

      if (lap > 0) mbar_wait(emptyX + 8 * xs, (lap - 1) & 1);

      if (lane == 0) {
        const uint32_t bar = fullX + 8 * xs;
        mbar_expect_tx(bar, bytes);
        tma2d(xring + xs * rg.xsz, map, 64 * s, brow, bar);
      }
      if (++xs == rg.sx) {
        xs = 0;
        ++lap;
      }
      __syncwarp();
    }
  }
}

DEVI void load_unit(const uint8_t* smem, uint32_t sbase, Cur& cur, const Ring& rg, uint4 (&cw)[4], uint2& sv) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const uint32_t fullW = sbase + OFF_BAR, emptyW = fullW + 8 * SWMAX;

  mbar_wait(fullW + 8 * cur.ws, cur.wrap & 1);

  const uint8_t* base = smem + OFF_RING + rg.sx * rg.xsz + cur.ws * WU;
  const uint8_t* half = base + (warp >> 2) * HU;
#pragma unroll
  for (int kq = 0; kq < 4; ++kq)
    cw[kq] = *reinterpret_cast<const uint4*>(half + (warp & 3) * 2048 + lane * 16 + kq * 512);
  sv = *reinterpret_cast<const uint2*>(half + 8192 + (warp & 3) * 256 + lane * 8);
  __syncwarp();
  if (lane == 0) mbar_arrive(emptyW + 8 * cur.ws);
  if (++cur.ws == rg.sw) {
    cur.ws = 0;
    ++cur.wrap;
  }
}

DEVI void expand_group(const uint4 (&cw)[4], uint2 sv, int kq, uint32_t (&a)[4][4]) {
  uint32_t slo, shi;
  scales(sv, kq, slo, shi);
  const uint32_t ww[4] = {cw[kq].x, cw[kq].y, cw[kq].z, cw[kq].w};
#pragma unroll
  for (int s4 = 0; s4 < 4; ++s4)
    expand(ww[s4], slo, shi, a[s4]);
}
template <int N, bool LAST, int HOLD>
DEVI void unit_pp(
    float (&acc)[N / 2],
    uint32_t (&a)[2][4][4],
    uint4 (&cw)[4],
    uint2& sv,
    const uint8_t* smem,
    uint32_t sbase,
    Cur& cur,
    const Ring& rg) {
  constexpr uint64_t DHI = (uint64_t)((1024 >> 4) | (1u << 30)) << 32;
  const int tid = threadIdx.x, lane = tid & 31, wg = tid >> 7;
  const uint32_t fullX = sbase + OFF_BAR + 16 * SWMAX, emptyX = fullX + 8 * SXMAX, xring = sbase + OFF_RING;
#pragma unroll
  for (int kp = 0; kp < 4; ++kp) {
    if (!LAST && kp == 3) load_unit(smem, sbase, cur, rg, cw, sv);
    uint64_t desc[4];

    mbar_wait(fullX + 8 * cur.xs, cur.xlap & 1);
    const uint32_t dlo = (((xring + cur.xs * rg.xsz) & 0x3FFFFu) >> 4) | (1u << 16);
#pragma unroll
    for (int s4 = 0; s4 < 4; ++s4) {
      desc[s4] = DHI | (uint64_t)(dlo + 2 * s4);
      asm volatile("" : "+l"(desc[s4]));  // computed ahead of the wgmma fence
    }

    bar_sync_id(2 + wg, 256);

    wg_fence();
#pragma unroll
    for (int s4 = 0; s4 < 4; ++s4)
      wgrs<N>(acc, a[kp & 1][s4], desc[s4]);
    wg_commit();
    bar_arrive_id(3 - wg, 256);
    if (kp < 3 || !LAST) expand_group(cw, sv, (kp + 1) & 3, a[(kp + 1) & 1]);
    wg_wait<0>();
    if (!(LAST && kp >= 4 - HOLD)) {
      __syncwarp();
      if (lane == 0) mbar_arrive(emptyX + 8 * cur.xs);
    }
    if (++cur.xs == rg.sx) {
      cur.xs = 0;
      ++cur.xlap;
    }
  }
}

DEVI float ex2f(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
DEVI float rcpf(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
template <int N>
DEVI void end_gemm1(const float (&v)[N / 2], float gs, uint32_t st) {
  constexpr int NB = N / 8;
  const int lane = threadIdx.x & 31, warp = (threadIdx.x >> 5) & 7, i = lane & 7;
  constexpr float NL2E = -1.4426950408889634f;
  uint32_t r[NB];
#pragma unroll
  for (int k = 0; k < NB; ++k) {
    const float g0 = marlin_out(v[4 * k], gs), g1 = marlin_out(v[4 * k + 1], gs);
    const float z0 = g0 * rcpf(1.f + ex2f(g0 * NL2E)) * marlin_out(v[4 * k + 2], gs);
    const float z1 = g1 * rcpf(1.f + ex2f(g1 * NL2E)) * marlin_out(v[4 * k + 3], gs);
    r[k] = pack_bf2(z0, z1);
  }
  const uint32_t base = st + i * 128 + ((warp ^ i) << 4);
  named_bar<1, NCT>();
#pragma unroll
  for (int k = 0; k + 4 <= NB; k += 4)
    stsm4t(base + 1024 * (k + (lane >> 3)), r[k], r[k + 1], r[k + 2], r[k + 3]);
  if constexpr (NB % 4 == 2) stsm2t(base + 1024 * (NB - 2 + ((lane >> 3) & 1)), r[NB - 2], r[NB - 1]);
  if constexpr (NB % 4 == 1) stsm1t(base + 1024 * (NB - 1), r[NB - 1]);
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // read by the storer's TMA store (async proxy)
  bar_arrive_id(EPI_BAR, NCT + 32);
}
template <int N>
DEVI void end_gemm2(const float (&v)[N / 2], float gs, uint32_t st0, uint32_t st1) {
  constexpr int NB = N / 8;
  const int lane = threadIdx.x & 31, warp = (threadIdx.x >> 5) & 7, i = lane & 7;
  uint32_t a[NB], b[NB];
#pragma unroll
  for (int k = 0; k < NB; ++k) {
    a[k] = pack_bf2(marlin_out(v[4 * k], gs), marlin_out(v[4 * k + 1], gs));
    b[k] = pack_bf2(marlin_out(v[4 * k + 2], gs), marlin_out(v[4 * k + 3], gs));
  }
  const uint32_t base = (warp < 4 ? st0 : st1) + i * 128 + (((2 * (warp & 3) + ((lane >> 3) & 1)) ^ i) << 4);
  named_bar<1, NCT>();
#pragma unroll
  for (int k = 0; k + 2 <= NB; k += 2)
    stsm4t(base + 1024 * (k + (lane >> 4)), a[k], b[k], a[k + 1], b[k + 1]);
  if constexpr (NB % 2 == 1) stsm2t(base + 1024 * (NB - 1), a[NB - 1], b[NB - 1]);
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  bar_arrive_id(EPI_BAR, NCT + 32);
}

DEVI void store_out(const Maps& maps, int* cntp, const int* tb, uint32_t sbase, const Ring& rg) {
  const uint32_t emptyX = sbase + OFF_BAR + 16 * SWMAX + 8 * SXMAX, cbar = emptyX + 8 * SXMAX;
  const uint32_t xring = sbase + OFF_RING;
  const int lane = threadIdx.x & 31;
#pragma unroll 1
  for (int seq = 0;; ++seq) {
    const Ent en = take(tb + TB_Q, cbar, seq);
    if (en.ph == 0) break;
    const int s63 = (int)(((long long)4 * KC * (seq + 1) - 1) % rg.sx), s62 = (s63 + rg.sx - 1) % rg.sx;
    bar_sync_id(EPI_BAR, NCT + 32);
    if (lane == 0) {
      if (en.ph == 1) {
        tma_store2d(&maps.z[en.cls], xring + s63 * rg.xsz, 64 * en.t, en.row0);
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
        mbar_arrive_cnt(emptyX + 8 * s63, NCT / 32);
        asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
        asm volatile("fence.proxy.async.global;" ::: "memory");
        red_release(cntp + SET_ZR + en.rt * 16 + (en.t >> 2), 1);
      } else {
        tma_store2d(&maps.y[en.cls], xring + s62 * rg.xsz, 128 * en.t, en.row0);
        tma_store2d(&maps.y[en.cls], xring + s63 * rg.xsz, 128 * en.t + 64, en.row0);
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
        mbar_arrive_cnt(emptyX + 8 * s62, NCT / 32);
        mbar_arrive_cnt(emptyX + 8 * s63, NCT / 32);
      }
    }
    __syncwarp();
  }
  if (lane == 0) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");  // y written before the CTA exits
}

template <int PH, int N>
DEVI void run_tile(const PP& p, const uint8_t* smem, uint32_t sbase, Cur& cur, const Ring& rg, const Ent& en) {
  constexpr int NA = N / 2;
  const float gs = (PH == 1 ? p.gs13 : p.gs2)[en.e];
  float acc[NA];
#pragma unroll
  for (int i = 0; i < NA; ++i)
    acc[i] = 0.f;
  uint4 cw[4];
  uint2 sv;
  uint32_t a[2][4][4];
  load_unit(smem, sbase, cur, rg, cw, sv);

  expand_group(cw, sv, 0, a[0]);
#pragma unroll 1
  for (int kc = 0; kc < KC - 1; ++kc)
    unit_pp<N, false, PH>(acc, a, cw, sv, smem, sbase, cur, rg);
  unit_pp<N, true, PH>(acc, a, cw, sv, smem, sbase, cur, rg);
  fence_acc(acc);

  const uint32_t xring = sbase + OFF_RING;
  const int s63 = (cur.xs + rg.sx - 1) % rg.sx, s62 = (cur.xs + rg.sx - 2) % rg.sx;
  if constexpr (PH == 1)
    end_gemm1<N>(acc, gs, xring + s63 * rg.xsz);
  else
    end_gemm2<N>(acc, gs, xring + s62 * rg.xsz, xring + s63 * rg.xsz);
}
template <int PH>
DEVI void run_claim(const PP& p, const uint8_t* smem, uint32_t sbase, Cur& cur, const Ring& rg, const Ent& en) {
  switch (en.cls) {
    case 0:
      run_tile<PH, 8>(p, smem, sbase, cur, rg, en);
      break;
    case 1:
      run_tile<PH, 16>(p, smem, sbase, cur, rg, en);
      break;
    case 2:
      run_tile<PH, 32>(p, smem, sbase, cur, rg, en);
      break;
    case 3:
      run_tile<PH, 48>(p, smem, sbase, cur, rg, en);
      break;
    case 4:
      run_tile<PH, 64>(p, smem, sbase, cur, rg, en);
      break;
    case 5:
      run_tile<PH, 80>(p, smem, sbase, cur, rg, en);
      break;
    case 6:
      run_tile<PH, 96>(p, smem, sbase, cur, rg, en);
      break;
    case 7:
      run_tile<PH, 112>(p, smem, sbase, cur, rg, en);
      break;
    case 8:
      run_tile<PH, 128>(p, smem, sbase, cur, rg, en);
      break;
    case 9:
      run_tile<PH, 160>(p, smem, sbase, cur, rg, en);
      break;
    case 10:
      run_tile<PH, 192>(p, smem, sbase, cur, rg, en);
      break;
    case 11:
      run_tile<PH, 224>(p, smem, sbase, cur, rg, en);
      break;
    default:
      run_tile<PH, 256>(p, smem, sbase, cur, rg, en);
      break;
  }
}

__global__ void __launch_bounds__(THREADS, 1) moe_prefill_kernel(const __grid_constant__ Maps maps, const PP p) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  const uint32_t sbase = smem_u32(smem);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  int* tb = reinterpret_cast<int*>(smem);
  unsigned* gbar = reinterpret_cast<unsigned*>(p.counters);
  const unsigned epoch = ld_relaxed_u(gbar + 1);
  int* cntp = p.counters + CNT_HDR + (int)(epoch & 1) * p.cnt_per;
  pdl_trigger();
  const int q0 = tid == NCT ? atomicAdd(cntp, 1) : 0;
  const uint32_t bars = sbase + OFF_BAR;
  if (tid == 0) {
    for (int i = 0; i < SWMAX; ++i) {
      mbar_init(bars + 8 * i, 1);
      mbar_init(bars + 8 * (SWMAX + i), NCT / 32);
    }
    for (int i = 0; i < SXMAX; ++i) {
      mbar_init(bars + 8 * (2 * SWMAX + i), 1);
      mbar_init(bars + 8 * (2 * SWMAX + SXMAX + i), NCT / 32);
    }
    for (int i = 0; i < QN; ++i)
      mbar_init(bars + 8 * (2 * SWMAX + 2 * SXMAX + i), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  pdl_wait();
  if (warp == 0) build_table(p, tb, lane);
  __syncthreads();
  const Ring rg = ring_of(tb[TB_META + 2]);
  if (warp >= NCT / 32) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (warp == NCT / 32) {
      if (lane == 0) produce_w(p, cntp, tb, sbase, rg, q0);
    } else if (warp == NCT / 32 + 1) {
      produce_x(p, maps, cntp, tb, sbase, rg);
    } else if (warp == NCT / 32 + 2) {
      store_out(maps, cntp, tb, sbase, rg);
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  {
    int* other = p.counters + CNT_HDR + (int)((epoch + 1) & 1) * p.cnt_per;
    const int G = gridDim.x, per = (p.cnt_per + G - 1) / G, z0 = blockIdx.x * per, z1 = min(p.cnt_per, z0 + per);
    for (int i = z0 + tid; i < z1; i += NCT)
      other[i] = 0;
  }
  const uint32_t cbar = bars + 8 * (2 * SWMAX + 2 * SXMAX);
  Cur cur{0, 0, 0, 0};
  if (warp >= 4) bar_arrive_id(2, 256);
#pragma unroll 1
  for (int seq = 0;; ++seq) {
    const Ent en = take(tb + TB_Q, cbar, seq);
    if (en.ph == 0) break;
    if (en.ph == 1)
      run_claim<1>(p, smem, sbase, cur, rg, en);
    else
      run_claim<2>(p, smem, sbase, cur, rg, en);
  }
  if (warp < 4) bar_sync_id(2, 256);
  named_bar<1, NCT>();
  if (tid == 0) {
    __threadfence();
    if (atomicAdd(gbar, 1u) == gridDim.x - 1) {
      gbar[0] = 0;
      __threadfence();
      atomicAdd(gbar + 1, 1u);
    }
  }
}

CUtensorMap make_map(const void* ptr, int64_t rows, int64_t cols, int box_rows) {
  CUtensorMap map;
  const cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  const cuuint64_t strides[1] = {(cuuint64_t)cols * 2};
  const cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  const cuuint32_t estr[2] = {1, 1};
  const CUresult r = cuTensorMapEncodeTiled(
      &map,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      2,
      const_cast<void*>(ptr),
      dims,
      strides,
      box,
      estr,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  return map;
}

}  // namespace prefill

void moe_prefill(
    torch::Tensor xs,
    torch::Tensor cnt,
    torch::Tensor w13,
    torch::Tensor w2,
    torch::Tensor gs13,
    torch::Tensor gs2,
    torch::Tensor z,
    torch::Tensor y,
    torch::Tensor counters,
    int64_t rmax,
    int64_t cap) {
  using namespace prefill;
  const int64_t nrt = (rmax + NTW - 1) / NTW + LOCAL;
  const int64_t cnt_per = (counters.numel() - CNT_HDR) / 2;
  const int64_t rows = z.size(0);
  TORCH_CHECK(
      rmax > 0 && rmax < (1 << 24) && cap > 0 && LOCAL * cap < (1 << 24) && xs.size(0) >= LOCAL * cap &&
          xs.size(1) == H && rows >= rmax + 32 * LOCAL && rows < (1 << 24) && z.size(1) == I && y.size(0) == rows &&
          y.size(1) == H,
      "moe_prefill shapes");
  TORCH_CHECK(
      cnt.numel() == LOCAL && cnt.scalar_type() == torch::kInt32 && counters.scalar_type() == torch::kInt32 &&
          cnt_per >= SET_ZR + 16 * nrt && cnt_per < (1 << 30),
      "moe_prefill counters");
  TORCH_CHECK(
      w13.numel() == (int64_t)LOCAL * T1 * KC * WU && w2.numel() == (int64_t)LOCAL * T2 * KC * WU,
      "moe_prefill weights");
  TORCH_CHECK(xs.is_contiguous() && z.is_contiguous() && y.is_contiguous(), "moe_prefill layout");
  PP p;
  p.w13 = reinterpret_cast<const uint8_t*>(w13.data_ptr());
  p.w2 = reinterpret_cast<const uint8_t*>(w2.data_ptr());
  p.gs13 = gs13.data_ptr<float>();
  p.gs2 = gs2.data_ptr<float>();
  p.cnt = cnt.data_ptr<int>();
  p.counters = counters.data_ptr<int>();
  p.rows = static_cast<int>(rows);
  p.cnt_per = static_cast<int>(cnt_per);
  p.cap = static_cast<int>(cap);
  static Maps maps;
  static const void* mapped[3] = {nullptr, nullptr, nullptr};
  static int64_t mapped_rows[2] = {-1, -1};
  if (mapped[0] != xs.data_ptr() || mapped[1] != z.data_ptr() || mapped[2] != y.data_ptr() || mapped_rows[0] != rows ||
      mapped_rows[1] != cap) {
    for (int c = 0; c < NCLS; ++c) {
      maps.x[c] = make_map(xs.data_ptr(), LOCAL * cap, H, cls_w(c));
      maps.z[c] = make_map(z.data_ptr(), rows, I, cls_w(c));
      maps.y[c] = make_map(y.data_ptr(), rows, H, cls_w(c));
    }
    mapped[0] = xs.data_ptr();
    mapped[1] = z.data_ptr();
    mapped[2] = y.data_ptr();
    mapped_rows[0] = rows;
    mapped_rows[1] = cap;
  }
  static int grid = 0;
  if (grid == 0) {
    int dev = 0, sms = 0;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    C10_CUDA_CHECK(cudaFuncSetAttribute(moe_prefill_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    grid = sms;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid, 1, 1);
  cfg.blockDim = dim3(THREADS, 1, 1);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, moe_prefill_kernel, maps, p));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace glue {

constexpr int N = 8192, NT = 256;
constexpr int NLOCAL = 32;

template <int NTH = NT>
__device__ __forceinline__ float block_sum(float v, float* red) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    v += __shfl_xor_sync(0xffffffffu, v, o);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  __syncthreads();
  if (l == 0) red[w] = v;
  __syncthreads();
  float t = 0.f;
#pragma unroll
  for (int i = 0; i < NTH / 32; ++i)
    t += red[i];
  return t;
}
__device__ __forceinline__ float4 bf4(uint2 u) {
  const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
  const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
  return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ uint2 pack4(float4 v) {
  const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y), b = __floats2bfloat162_rn(v.z, v.w);
  return make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
}
__device__ __forceinline__ float4 ldcs4(const float4* p) {
  return __ldcs(p);
}
__device__ __forceinline__ void pdl_trigger() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
__device__ __forceinline__ void pdl_wait() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}
__device__ __forceinline__ float4 resid4(float4 al, float4 s, float4 be, float4 x, float r) {
  return make_float4(
      __fmaf_rn(al.x, s.x, __fmul_rn(be.x, __fmul_rn(x.x, r))),
      __fmaf_rn(al.y, s.y, __fmul_rn(be.y, __fmul_rn(x.y, r))),
      __fmaf_rn(al.z, s.z, __fmul_rn(be.z, __fmul_rn(x.z, r))),
      __fmaf_rn(al.w, s.w, __fmul_rn(be.w, __fmul_rn(x.w, r))));
}

__device__ __forceinline__ void mc_st8(uint64_t addr, uint2 v) {
  asm volatile("multimem.st.weak.global.v2.f32 [%0], {%1, %2};" ::"l"(addr), "r"(v.x), "r"(v.y) : "memory");
}
// The row's first CTA arrives for this rank and waits for every rank; the cluster barrier then releases the row's
// other CTAs.
template <int C>
__device__ __forceinline__ void
row_barrier(int part, int row, const uint32_t* sig, uint64_t sig_mc, uint32_t* epoch, uint32_t world) {
  __syncthreads();
  if (part == 0 && threadIdx.x == 0) {
    const uint32_t e = epoch[row] + 1;
    epoch[row] = e;
    asm volatile("fence.acq_rel.sys;" ::: "memory");
    asm volatile("multimem.red.release.sys.global.add.u32 [%0], %1;" ::"l"(sig_mc + 4ull * row), "r"(1u) : "memory");
    uint32_t v;
    do {
      asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(sig + row) : "memory");
    } while ((int32_t)(v - e * world) < 0);
  }
  if constexpr (C > 1) cooperative_groups::this_cluster().sync();
  __syncthreads();
}

template <int C, int NTH = NT>
__device__ __forceinline__ float row_sum(float v, float* red, float* xch) {
  v = block_sum<NTH>(v, red);
  if constexpr (C > 1) {
    cooperative_groups::cluster_group cl = cooperative_groups::this_cluster();
    if (threadIdx.x == 0) *xch = v;
    cl.sync();
    float t = 0.f;
#pragma unroll
    for (int r = 0; r < C; ++r)
      t += *cl.map_shared_rank(xch, r);
    cl.sync();
    v = t;
  }
  return v;
}

// A row of N columns split over a cluster of C CTAs (C = 1: one CTA per row, rows on blockIdx.x).
template <int C>
struct Part {
  static constexpr int CH = N / 4 / NT / C;
  int64_t row;
  int part, q0;  // q0: the chunk's first float4 column
  __device__ __forceinline__ Part()
      : row(C == 1 ? blockIdx.x : blockIdx.y), part(C == 1 ? 0 : blockIdx.x), q0(part * (N / 4 / C)) {}
  __device__ __forceinline__ int q(int c) const {
    return q0 + threadIdx.x + NT * c;
  }
  __device__ __forceinline__ int64_t at(int c) const {
    return row * (N / 4) + q(c);
  }
};

template <int C>
__device__ __forceinline__ void attn_math(
    const Part<C>& p,
    float4 (&sv)[Part<C>::CH],
    const float4 (&av)[Part<C>::CH],
    float ss,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ gain,
    float* __restrict__ ra_out,
    __nv_bfloat16* __restrict__ h,
    float* red,
    float* xch) {
  const float ra = rsqrtf(row_sum<C>(ss, red, xch) / N + 1e-8f);
  if (p.part == 0 && threadIdx.x == 0) ra_out[p.row] = ra;
  float s2 = 0.f;
#pragma unroll
  for (int c = 0; c < Part<C>::CH; ++c) {
    const float4 al = __ldg(reinterpret_cast<const float4*>(alpha) + p.q(c));
    const float4 be = __ldg(reinterpret_cast<const float4*>(beta) + p.q(c));
    const float4 v = resid4(al, sv[c], be, av[c], ra);
    sv[c] = v;
    s2 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  }
  const float rh = rsqrtf(row_sum<C>(s2, red, xch) / N + 1e-5f);
#pragma unroll
  for (int c = 0; c < Part<C>::CH; ++c) {
    const float4 g = __ldg(reinterpret_cast<const float4*>(gain) + p.q(c));
    reinterpret_cast<uint2*>(h)[p.at(c)] =
        pack4(make_float4(sv[c].x * rh * g.x, sv[c].y * rh * g.y, sv[c].z * rh * g.z, sv[c].w * rh * g.w));
  }
}

template <int C>
__global__ void __launch_bounds__(NT) attn_boundary_kernel(
    const __nv_bfloat16* __restrict__ a,
    const float* __restrict__ s,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ gain,
    float* __restrict__ ra_out,
    __nv_bfloat16* __restrict__ h,
    int* __restrict__ cnt) {
  __shared__ float red[NT / 32], xch;
  pdl_trigger();
  const Part<C> p;
  if (p.row == 0 && p.part == 0 && threadIdx.x < NLOCAL) cnt[threadIdx.x] = 0;
  float4 sv[Part<C>::CH], av[Part<C>::CH];
#pragma unroll
  for (int c = 0; c < Part<C>::CH; ++c)
    sv[c] = ldcs4(reinterpret_cast<const float4*>(s) + p.at(c));
  pdl_wait();
  float ss = 0.f;
#pragma unroll
  for (int c = 0; c < Part<C>::CH; ++c) {
    av[c] = bf4(__ldcs(reinterpret_cast<const uint2*>(a) + p.at(c)));
    ss += av[c].x * av[c].x + av[c].y * av[c].y + av[c].z * av[c].z + av[c].w * av[c].w;
  }
  attn_math<C>(p, sv, av, ss, alpha, beta, gain, ra_out, h, red, &xch);
}

// Column-sharded decode boundaries: rank r owns columns [r * SN, (r + 1) * SN) of the residual stream. The row norms
// come from four partial sums per rank reduced in the switch (multimem.ld_reduce), the output rows are broadcast as
// BF16 slices (multimem.st).
constexpr int SN = N / 8;
__device__ __forceinline__ void rbar(int row, const uint32_t* sig, uint64_t sig_mc, uint32_t* epoch, uint32_t world) {
  __syncthreads();
  if (threadIdx.x == 0) {
    const uint32_t e = epoch[row] + 1;
    epoch[row] = e;
    asm volatile("fence.acq_rel.sys;" ::: "memory");
    asm volatile("multimem.red.release.sys.global.add.u32 [%0], %1;" ::"l"(sig_mc + 4ull * row), "r"(1u) : "memory");
    uint32_t v;
    do {
      asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(sig + row) : "memory");
    } while ((int32_t)(v - e * world) < 0);
  }
  __syncthreads();
}
__device__ __forceinline__ float4 ldr4(uint64_t addr) {
  float4 v;
  asm volatile("multimem.ld_reduce.weak.global.add.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(addr)
               : "memory");
  return v;
}
__device__ __forceinline__ float dot4(float4 a, float4 b) {
  return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}
__device__ __forceinline__ float4 mul4(float4 a, float4 b) {
  return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
}
// The row's four partial sums reduced over the CTA, then over the ranks in the switch.
__device__ __forceinline__ float4 row_stats(
    float4 q,
    float4* st,
    uint64_t st_mc,
    int row,
    float4* red4,
    const uint32_t* sig,
    uint64_t sig_mc,
    uint32_t* epoch,
    uint32_t world) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    q.x += __shfl_xor_sync(0xffffffffu, q.x, o);
    q.y += __shfl_xor_sync(0xffffffffu, q.y, o);
    q.z += __shfl_xor_sync(0xffffffffu, q.z, o);
    q.w += __shfl_xor_sync(0xffffffffu, q.w, o);
  }
  if ((threadIdx.x & 31) == 0) red4[threadIdx.x >> 5] = q;
  __syncthreads();
  if (threadIdx.x == 0) {
    float4 t = red4[0];
#pragma unroll
    for (int i = 1; i < NT / 32; ++i)
      t = make_float4(t.x + red4[i].x, t.y + red4[i].y, t.z + red4[i].z, t.w + red4[i].w);
    st[row] = t;
  }
  rbar(row, sig, sig_mc, epoch, world);
  if (threadIdx.x == 0) red4[0] = ldr4(st_mc + 16ull * row);
  __syncthreads();
  return red4[0];
}

__global__ void __launch_bounds__(NT) sattn_kernel(
    const __nv_bfloat16* __restrict__ a_part,
    __nv_bfloat16* __restrict__ slot,
    uint64_t slot_mc,
    float4* __restrict__ st,
    uint64_t st_mc,
    uint64_t h_mc,
    const uint32_t* __restrict__ sig,
    uint64_t sig_mc,
    uint32_t* __restrict__ epoch,
    uint32_t world,
    int rank,
    const float* __restrict__ s,
    int64_t s_ld,
    int64_t s_off,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ gain,
    __nv_bfloat16* __restrict__ a_own,
    float* __restrict__ ra_out,
    int* __restrict__ cnt) {
  __shared__ float4 red4[NT / 32];
  pdl_trigger();
  const int64_t row = blockIdx.x;
  const int tid = threadIdx.x, q = rank * (SN / 4) + tid;
  if (row == 0 && tid < NLOCAL) cnt[tid] = 0;
  const float4 sv = ldcs4(reinterpret_cast<const float4*>(s + row * s_ld + s_off) + tid);
  const float4 al = __ldg(reinterpret_cast<const float4*>(alpha) + q),
               be = __ldg(reinterpret_cast<const float4*>(beta) + q);
  const float4 g = __ldg(reinterpret_cast<const float4*>(gain) + q);
  pdl_wait();
#pragma unroll
  for (int c = 0; c < N / 4 / NT; ++c)
    reinterpret_cast<uint2*>(slot)[row * (N / 4) + tid + NT * c] =
        __ldcs(reinterpret_cast<const uint2*>(a_part) + row * (N / 4) + tid + NT * c);
  rbar((int)row, sig, sig_mc, epoch, world);
  uint2 u;
  asm volatile("multimem.ld_reduce.weak.global.add.acc::f32.v2.bf16x2 {%0, %1}, [%2];"
               : "=r"(u.x), "=r"(u.y)
               : "l"(slot_mc + 8ull * (row * (N / 4) + q))
               : "memory");
  reinterpret_cast<uint2*>(a_own)[row * (SN / 4) + tid] = u;
  const float4 av = bf4(u), as = mul4(al, sv), ba = mul4(be, av);
  const float4 t = row_stats(
      make_float4(dot4(av, av), dot4(as, as), dot4(as, ba), dot4(ba, ba)),
      st,
      st_mc,
      (int)row,
      red4,
      sig,
      sig_mc,
      epoch,
      world);
  const float ra = rsqrtf(t.x / N + 1e-8f);
  const float rh = rsqrtf((t.y + 2.f * ra * t.z + ra * ra * t.w) / N + 1e-5f);
  if (tid == 0) ra_out[row] = ra;
  const float4 s1 = resid4(al, sv, be, av, ra);
  mc_st8(
      h_mc + 8ull * (row * (N / 4) + q),
      pack4(make_float4(s1.x * rh * g.x, s1.y * rh * g.y, s1.z * rh * g.z, s1.w * rh * g.w)));
  rbar((int)row, sig, sig_mc, epoch, world);
}

__global__ void __launch_bounds__(NT) sffn_kernel(
    const __nv_bfloat16* __restrict__ f,
    int64_t f_ld,
    int64_t f_off,
    float4* __restrict__ st,
    uint64_t st_mc,
    uint64_t h_mc,
    const uint32_t* __restrict__ sig,
    uint64_t sig_mc,
    uint32_t* __restrict__ epoch,
    uint32_t world,
    int rank,
    const float* __restrict__ s,
    int64_t s_ld,
    int64_t s_off,
    const __nv_bfloat16* __restrict__ a_own,
    const float* __restrict__ ra_p,
    const float* __restrict__ alpha1,
    const float* __restrict__ beta1,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ post,
    const float* __restrict__ next,
    float* __restrict__ s2o,
    uint64_t sfull_mc) {
  __shared__ float4 red4[NT / 32];
  pdl_trigger();
  const int64_t row = blockIdx.x;
  const int tid = threadIdx.x, q = rank * (SN / 4) + tid;
  const float4 sv = ldcs4(reinterpret_cast<const float4*>(s + row * s_ld + s_off) + tid);
  const float4 av = bf4(__ldcs(reinterpret_cast<const uint2*>(a_own) + row * (SN / 4) + tid));
  const float ra = __ldg(ra_p + row);
  const float4 al1 = __ldg(reinterpret_cast<const float4*>(alpha1) + q),
               be1 = __ldg(reinterpret_cast<const float4*>(beta1) + q);
  const float4 al = __ldg(reinterpret_cast<const float4*>(alpha) + q),
               be = __ldg(reinterpret_cast<const float4*>(beta) + q);
  const float4 pg = __ldg(reinterpret_cast<const float4*>(post) + q),
               ng = __ldg(reinterpret_cast<const float4*>(next) + q);
  pdl_wait();
  const float4 fv = mul4(bf4(__ldcs(reinterpret_cast<const uint2*>(f + row * f_ld + f_off) + tid)), pg);
  const float4 s1 = resid4(al1, sv, be1, av, ra), as = mul4(al, s1), bf = mul4(be, fv);
  const float4 t = row_stats(
      make_float4(dot4(fv, fv), dot4(as, as), dot4(as, bf), dot4(bf, bf)),
      st,
      st_mc,
      (int)row,
      red4,
      sig,
      sig_mc,
      epoch,
      world);
  const float rf = rsqrtf(t.x / N + 1e-8f);
  const float rh = rsqrtf((t.y + 2.f * rf * t.z + rf * rf * t.w) / N + 1e-5f);
  float4 v;
  v.x = al.x * s1.x + be.x * (fv.x * rf);
  v.y = al.y * s1.y + be.y * (fv.y * rf);
  v.z = al.z * s1.z + be.z * (fv.z * rf);
  v.w = al.w * s1.w + be.w * (fv.w * rf);
  reinterpret_cast<float4*>(s2o)[row * (SN / 4) + tid] = v;
  if (sfull_mc)
    asm volatile("multimem.st.weak.global.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(sfull_mc + 16ull * (row * (N / 4) + q)),
                 "f"(v.x),
                 "f"(v.y),
                 "f"(v.z),
                 "f"(v.w)
                 : "memory");
  mc_st8(
      h_mc + 8ull * (row * (N / 4) + q),
      pack4(make_float4(v.x * rh * ng.x, v.y * rh * ng.y, v.z * rh * ng.z, v.w * rh * ng.w)));
  rbar((int)row, sig, sig_mc, epoch, world);
}

// Sequence-parallel prefill: this rank owns rows [row_base, row_base + n) of the chunk. A cross-rank wait spins in one
// CTA only (sig: one counter raised on every rank; st: this rank's [uses, CTAs done]); work kernels never wait.
__device__ __forceinline__ void spin_ranks(const uint32_t* sig, uint32_t want, int site) {
  const long long t0 = clock64();
  bool told = false;
  uint32_t v;
  do {
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(sig) : "memory");
    const long long dt = clock64() - t0;
    if (dt > (1ll << 34) && !told) {
      told = true;
      printf(
          "SM90 SP wait timed out: site %d counter %u want %u at %llx\n",
          site,
          v,
          want,
          (unsigned long long)sig & 0xffffffffull);
    }
    if (dt > (1ll << 36)) __trap();
  } while ((int32_t)(v - want) < 0);
}
__device__ __forceinline__ void arrive_ranks(uint64_t sig_mc) {
  asm volatile("fence.acq_rel.sys;" ::: "memory");
  asm volatile("multimem.red.release.sys.global.add.u32 [%0], %1;" ::"l"(sig_mc), "r"(1u) : "memory");
}
// After the kernel's own work: its last CTA arrives for this rank and waits for every rank.
__device__ __forceinline__ void barrier_after(const uint32_t* sig, uint64_t sig_mc, uint32_t* st, uint32_t world) {
  __syncthreads();
  if (threadIdx.x == 0) {
    asm volatile("fence.acq_rel.sys;" ::: "memory");
    if (atomicAdd(st + 1, 1u) == gridDim.x * gridDim.y - 1) {
      const uint32_t e = st[0] + 1;
      st[0] = e;
      st[1] = 0;
      arrive_ranks(sig_mc);
      spin_ranks(sig, e * world, 1);
    }
  }
}

// This rank's rows of a reduce-scatter: o is its [sources, slot_rows, N] partials, each written by its source; summed
// in source order in FP32, BF16 out.
__global__ void __launch_bounds__(NT)
    sum_slots_kernel(const uint2* __restrict__ o, int64_t slot_rows, int nsrc, __nv_bfloat16* __restrict__ out) {
  pdl_trigger();
  pdl_wait();
  const int64_t row = blockIdx.x;
#pragma unroll
  for (int c = 0; c < N / 4 / NT; ++c) {
    const int q = threadIdx.x + NT * c;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int g = 0; g < nsrc; ++g) {
      const float4 v = bf4(__ldcv(o + (g * slot_rows + row) * (N / 4) + q));
      acc = make_float4(acc.x + v.x, acc.y + v.y, acc.z + v.z, acc.w + v.w);
    }
    reinterpret_cast<uint2*>(out)[row * (N / 4) + q] = pack4(acc);
  }
}
// One barrier across the ranks after the previous kernel (one block).
__global__ void __launch_bounds__(32) xbar_kernel(
    const uint32_t* __restrict__ sig,
    uint64_t sig_mc,
    uint32_t* __restrict__ epoch,
    uint32_t world,
    int idx,
    int site) {
  pdl_trigger();
  pdl_wait();
  if (threadIdx.x == 0) {
    const uint32_t e = epoch[idx] + 1;
    epoch[idx] = e;
    asm volatile("fence.acq_rel.sys;" ::: "memory");
    asm volatile("multimem.red.release.sys.global.add.u32 [%0], %1;" ::"l"(sig_mc + 4ull * idx), "r"(1u) : "memory");
    spin_ranks(sig + idx, e * world, site);
  }
}
// Until every rank has raised sig once per use of this rank's (uses: this rank's count, kept by the producer).
__global__ void __launch_bounds__(32)
    wait_kernel(const uint32_t* __restrict__ sig, const uint32_t* __restrict__ uses, uint32_t world, int site) {
  pdl_trigger();
  pdl_wait();
  if (threadIdx.x == 0) spin_ranks(sig, *reinterpret_cast<const volatile uint32_t*>(uses) * world, site);
}

// This rank's rows broadcast to every rank's gathered rows.
__global__ void __launch_bounds__(NT) bcast_rows_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint64_t g_mc,
    int64_t row_base,
    const uint32_t* __restrict__ sig,
    uint64_t sig_mc,
    uint32_t* __restrict__ epoch,
    uint32_t world) {
  pdl_trigger();
  pdl_wait();
  const int64_t row = blockIdx.x;
#pragma unroll
  for (int c = 0; c < N / 4 / NT; ++c)
    mc_st8(
        g_mc + 8ull * ((row_base + row) * (N / 4) + threadIdx.x + NT * c),
        __ldcs(reinterpret_cast<const uint2*>(x) + row * (N / 4) + threadIdx.x + NT * c));
  barrier_after(sig, sig_mc, epoch, world);
}

template <int C, int AG>
__global__ void __launch_bounds__(NT) ffn_boundary_kernel(
    const __nv_bfloat16* __restrict__ f,
    const float* __restrict__ s,
    const __nv_bfloat16* __restrict__ a,
    const float* __restrict__ ra_p,
    const float* __restrict__ alpha1,
    const float* __restrict__ beta1,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ post,
    const float* __restrict__ next,
    float* __restrict__ s2o,
    __nv_bfloat16* __restrict__ h,
    __nv_bfloat16* __restrict__ fg,
    uint64_t fg_mc,
    const uint32_t* __restrict__ sig,
    uint64_t sig_mc,
    uint32_t* __restrict__ epoch,
    uint32_t world,
    int rank) {
  constexpr int CH = Part<C>::CH;
  __shared__ float red[NT / 32], xch;
  pdl_trigger();
  const Part<C> p;
  float4 sv[CH], fv[CH];
  uint2 au[CH];
#pragma unroll
  for (int c = 0; c < CH; ++c)
    sv[c] = ldcs4(reinterpret_cast<const float4*>(s) + p.at(c));
#pragma unroll
  for (int c = 0; c < CH; ++c)
    au[c] = __ldcs(reinterpret_cast<const uint2*>(a) + p.at(c));
  const float ra = __ldg(ra_p + p.row);
  pdl_wait();
#pragma unroll
  for (int c = 0; c < CH; ++c)
    fv[c] = bf4(__ldcv(reinterpret_cast<const uint2*>(f) + p.at(c)));
#pragma unroll
  for (int c = 0; c < CH; ++c)
    sv[c] = resid4(
        __ldg(reinterpret_cast<const float4*>(alpha1) + p.q(c)),
        sv[c],
        __ldg(reinterpret_cast<const float4*>(beta1) + p.q(c)),
        bf4(au[c]),
        ra);
  float ss = 0.f;
#pragma unroll
  for (int c = 0; c < CH; ++c) {
    const float4 pg = __ldg(reinterpret_cast<const float4*>(post) + p.q(c));
    fv[c] = make_float4(fv[c].x * pg.x, fv[c].y * pg.y, fv[c].z * pg.z, fv[c].w * pg.w);
    ss += fv[c].x * fv[c].x + fv[c].y * fv[c].y + fv[c].z * fv[c].z + fv[c].w * fv[c].w;
  }
  const float rf = rsqrtf(row_sum<C>(ss, red, &xch) / N + 1e-8f);
  float s2 = 0.f;
#pragma unroll
  for (int c = 0; c < CH; ++c) {
    const float4 al = __ldg(reinterpret_cast<const float4*>(alpha) + p.q(c));
    const float4 be = __ldg(reinterpret_cast<const float4*>(beta) + p.q(c));
    float4 v;
    v.x = al.x * sv[c].x + be.x * (fv[c].x * rf);
    v.y = al.y * sv[c].y + be.y * (fv[c].y * rf);
    v.z = al.z * sv[c].z + be.z * (fv[c].z * rf);
    v.w = al.w * sv[c].w + be.w * (fv[c].w * rf);
    sv[c] = v;
    s2 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    reinterpret_cast<float4*>(s2o)[p.at(c)] = v;
  }
  const float rh = rsqrtf(row_sum<C>(s2, red, &xch) / N + 1e-5f);
#pragma unroll
  for (int c = 0; c < CH; ++c) {
    const float4 g = __ldg(reinterpret_cast<const float4*>(next) + p.q(c));
    const uint2 hv = pack4(make_float4(sv[c].x * rh * g.x, sv[c].y * rh * g.y, sv[c].z * rh * g.z, sv[c].w * rh * g.w));
    reinterpret_cast<uint2*>(h)[p.at(c)] = hv;
  }
}

constexpr int DE = 4096, NE = 256, TOPK = 8, NLOC = 32, RT = 128;
__device__ __forceinline__ void argmax2(float& v, int& i, float v2, int i2) {
  if (v2 > v || (v2 == v && i2 < i)) {
    v = v2;
    i = i2;
  }
}
// One row's expert input (normed pooled row, in the experts' K order) into xrow and its top-k into sel / sc.
__device__ __forceinline__ void route_row(
    const float* __restrict__ row,
    const float* __restrict__ bias,
    const float* __restrict__ gain,
    __nv_bfloat16* xrow,
    float* red,
    float* scur,
    float* sscr,
    int* sel,
    float* sc,
    bool natural = false) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  float4 p[8];
  float ss = 0.f;
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    float4 v = __ldcs(reinterpret_cast<const float4*>(row) + tid + RT * c);
    v.x = __bfloat162float(__float2bfloat16_rn(v.x));
    v.y = __bfloat162float(__float2bfloat16_rn(v.y));
    v.z = __bfloat162float(__float2bfloat16_rn(v.z));
    v.w = __bfloat162float(__float2bfloat16_rn(v.w));
    p[c] = v;
    ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  }
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int e = tid + RT * k;
    const float lg = row[DE + e] + row[DE + NE + e];
    const float sv = 1.f / (1.f + expf(-(lg * 0.1767766952966369f)));
    sscr[e] = sv;
    scur[e] = sv + bias[e];
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  const float rp = rsqrtf((red[0] + red[1] + red[2] + red[3]) / DE + 1e-5f);
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    const int j = 4 * (tid + RT * c), jj = j & 63, base = j - jj;
    const float4 g = __ldg(reinterpret_cast<const float4*>(gain) + tid + RT * c);
    const int sq = (jj >> 2) & 3, cq = jj >> 4;
    const __nv_bfloat162 lo = __floats2bfloat162_rn(p[c].x * rp * g.x, p[c].y * rp * g.y);
    const __nv_bfloat162 hi = __floats2bfloat162_rn(p[c].z * rp * g.z, p[c].w * rp * g.w);
    if (natural) {  // BF16 experts (a dense GEMM): columns in order
      *reinterpret_cast<__nv_bfloat162*>(xrow + j) = lo;
      *reinterpret_cast<__nv_bfloat162*>(xrow + j + 2) = hi;
    } else {
      *reinterpret_cast<__nv_bfloat162*>(xrow + base + 16 * sq + 2 * cq) = lo;
      *reinterpret_cast<__nv_bfloat162*>(xrow + base + 16 * sq + 8 + 2 * cq) = hi;
    }
  }
  if (warp == 0) {
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j)
      v[j] = scur[lane + 32 * j];
#pragma unroll 1
    for (int r = 0; r < TOPK; ++r) {
      float bv = v[0];
      int bi = lane;
#pragma unroll
      for (int j = 1; j < 8; ++j)
        argmax2(bv, bi, v[j], lane + 32 * j);
#pragma unroll
      for (int o = 16; o > 0; o >>= 1)
        argmax2(bv, bi, __shfl_xor_sync(0xffffffffu, bv, o), __shfl_xor_sync(0xffffffffu, bi, o));
#pragma unroll
      for (int j = 0; j < 8; ++j)
        if (bi == lane + 32 * j) v[j] = -INFINITY;
      if (lane == 0) {
        sel[r] = bi;
        sc[r] = sscr[bi];
      }
    }
  }
  __syncthreads();
  __syncthreads();
}

__global__ void __launch_bounds__(RT) routing_kernel(
    const float* __restrict__ pr,
    const float* __restrict__ bias,
    const float* __restrict__ gain,
    const int* __restrict__ start_p,
    __nv_bfloat16* __restrict__ xs,
    int* __restrict__ ids,
    float* __restrict__ wts,
    int* __restrict__ cnt,
    int* __restrict__ rank,
    int64_t cap) {
  __shared__ __align__(16) __nv_bfloat16 xrow[DE];
  __shared__ float red[RT / 32];
  __shared__ int sel[TOPK], loc[TOPK], rk[TOPK];
  __shared__ float sc[TOPK];
  __shared__ float scur[NE], sscr[NE];
  const int tid = threadIdx.x;
  const int64_t t = blockIdx.x;
  pdl_trigger();
  pdl_wait();
  route_row(pr + t * (DE + 2 * NE), bias, gain, xrow, red, scur, sscr, sel, sc);
  if (tid < TOPK) {
    float sum = 0.f;
#pragma unroll
    for (int k = 0; k < TOPK; ++k)
      sum += sc[k];
    const int id = sel[tid], start = *start_p;
    const int l = (id - start + NE) % NE;
    const int lc = l < NLOC ? l : -1;
    const int r = lc >= 0 ? atomicAdd(cnt + lc, 1) : -1;
    loc[tid] = lc;
    rk[tid] = r;
    ids[t * TOPK + tid] = id;
    wts[t * TOPK + tid] = sc[tid] / (sum + 1e-15f);
    rank[t * TOPK + tid] = r;
  }
  __syncthreads();
#pragma unroll 1
  for (int k = 0; k < TOPK; ++k) {
    const int lc = loc[k];
    if (lc < 0) continue;
    uint4* dst = reinterpret_cast<uint4*>(xs + ((int64_t)lc * cap + rk[k]) * DE);
#pragma unroll
    for (int c = 0; c < 4; ++c)
      dst[tid + RT * c] = reinterpret_cast<const uint4*>(xrow)[tid + RT * c];
  }
}

template <int C, bool AG>
__global__ void __launch_bounds__(RT) routing_decode_kernel(
    const float* __restrict__ pool,
    int64_t pool_ld,
    int64_t r_ld,
    const float* __restrict__ rhi,
    const float* __restrict__ rlo,
    __nv_bfloat16* __restrict__ pg,
    uint64_t pg_mc,
    const uint32_t* __restrict__ sig,
    uint64_t sig_mc,
    uint32_t* __restrict__ epoch,
    uint32_t world,
    int rank,
    const float* __restrict__ bias,
    const float* __restrict__ gain,
    const int* __restrict__ start_p,
    __nv_bfloat16* __restrict__ x,
    int* __restrict__ ids,
    int* __restrict__ local,
    float* __restrict__ wts) {
  constexpr int CH = DE / 4 / RT / C, W = DE / 8 / 4;
  __shared__ float red[RT / 32], xch;
  __shared__ int sel[TOPK];
  __shared__ float sc[TOPK];
  __shared__ float scur[NE], sscr[NE];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int64_t t = C == 1 ? blockIdx.x : blockIdx.y;
  const int part = C == 1 ? 0 : blockIdx.x, q0 = part * (DE / 4 / C);
  pdl_trigger();
  float4 g[CH];
#pragma unroll
  for (int c = 0; c < CH; ++c)
    g[c] = __ldg(reinterpret_cast<const float4*>(gain) + q0 + tid + RT * c);
  const float b0 = __ldg(bias + tid), b1 = __ldg(bias + tid + RT);
  const int start = __ldg(start_p);
  pdl_wait();
  if constexpr (AG) {
    if (part == 0)
      for (int i = tid; i < W; i += RT)
        mc_st8(
            pg_mc + 8ull * (t * (DE / 4) + rank * W + i),
            pack4(__ldcs(reinterpret_cast<const float4*>(pool + t * pool_ld) + i)));
    row_barrier<C>(part, (int)t, sig, sig_mc, epoch, world);
  }
  float4 p[CH];
  float ss = 0.f;
#pragma unroll
  for (int c = 0; c < CH; ++c) {
    if constexpr (AG) {
      p[c] = bf4(__ldcv(reinterpret_cast<const uint2*>(pg + t * DE) + q0 + tid + RT * c));
    } else {
      float4 v = __ldcs(reinterpret_cast<const float4*>(pool + t * pool_ld) + q0 + tid + RT * c);
      p[c] = bf4(pack4(v));
    }
    ss += p[c].x * p[c].x + p[c].y * p[c].y + p[c].z * p[c].z + p[c].w * p[c].w;
  }
  if (part == 0) {
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int e = tid + RT * k;
      const float lg = rhi[t * r_ld + e] + rlo[t * r_ld + e];
      const float sv = 1.f / (1.f + expf(-(lg * 0.1767766952966369f)));
      sscr[e] = sv;
      scur[e] = sv + (k ? b1 : b0);
    }
  }
  const float rp = rsqrtf(row_sum<C, RT>(ss, red, &xch) / DE + 1e-5f);
#pragma unroll
  for (int c = 0; c < CH; ++c)
    reinterpret_cast<uint2*>(x + t * DE)[q0 + tid + RT * c] =
        pack4(make_float4(p[c].x * rp * g[c].x, p[c].y * rp * g[c].y, p[c].z * rp * g[c].z, p[c].w * rp * g[c].w));
  if (part != 0) return;
  if (warp == 0) {
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j)
      v[j] = scur[lane + 32 * j];
#pragma unroll 1
    for (int r = 0; r < TOPK; ++r) {
      float bv = v[0];
      int bi = lane;
#pragma unroll
      for (int j = 1; j < 8; ++j)
        argmax2(bv, bi, v[j], lane + 32 * j);
#pragma unroll
      for (int o = 16; o > 0; o >>= 1)
        argmax2(bv, bi, __shfl_xor_sync(0xffffffffu, bv, o), __shfl_xor_sync(0xffffffffu, bi, o));
#pragma unroll
      for (int j = 0; j < 8; ++j)
        if (bi == lane + 32 * j) v[j] = -INFINITY;
      if (lane == 0) {
        sel[r] = bi;
        sc[r] = sscr[bi];
      }
    }
  }
  __syncthreads();
  if (tid < TOPK) {
    const int id = sel[tid], l = (id - start + NE) % NE;
    ids[t * TOPK + tid] = id;
    local[t * TOPK + tid] = l < NLOC ? l : -1;
    wts[t * TOPK + tid] = sc[tid];
  }
}

__global__ void __launch_bounds__(256) combine_kernel(
    const __nv_bfloat16* __restrict__ y,
    const int* __restrict__ ids,
    const int* __restrict__ rank,
    const float* __restrict__ wts,
    const float* __restrict__ nw,
    const int* __restrict__ cnt,
    const int* __restrict__ start_p,
    __nv_bfloat16* __restrict__ out) {
  __shared__ int64_t pos[TOPK];
  __shared__ float fac[TOPK], gw[TOPK];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int64_t t = blockIdx.x;
  pdl_trigger();
  pdl_wait();
  if (warp < TOPK) {
    const int k = warp, r = rank[t * TOPK + k];
    int64_t pp = -1;
    float f = 0.f, g = 0.f;
    if (r >= 0) {
      const int l = (ids[t * TOPK + k] - *start_p + NE) % NE;
      const int c = lane < NLOC ? (cnt[lane] + 31) & ~31 : 0;
      int incl = c;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, incl, o);
        if (lane >= o) incl += v;
      }
      const int off = __shfl_sync(0xffffffffu, incl - c, l);
      pp = (int64_t)off + r;
      const uint4* yr = reinterpret_cast<const uint4*>(y + pp * DE);
      float q = 0.f;
#pragma unroll 4
      for (int i = 0; i < DE / 256; ++i) {
        const uint4 u = yr[lane + 32 * i];
        const uint32_t w[4] = {u.x, u.y, u.z, u.w};
        const float4 wa = __ldg(reinterpret_cast<const float4*>(nw) + 2 * (lane + 32 * i));
        const float4 wb = __ldg(reinterpret_cast<const float4*>(nw) + 2 * (lane + 32 * i) + 1);
        const float wk[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[e]));
          const float fx = v.x * wk[2 * e], fy = v.y * wk[2 * e + 1];
          q = fmaf(fx, fx, q);
          q = fmaf(fy, fy, q);
        }
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1)
        q += __shfl_xor_sync(0xffffffffu, q, o);
      f = rsqrtf(q / DE + 1e-8f);
      g = wts[t * TOPK + k];
    }
    if (lane == 0) {
      pos[k] = pp;
      fac[k] = f;
      gw[k] = g;
    }
  }
  __syncthreads();
  float acc[16], wv[16];
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    const float4 wa = __ldg(reinterpret_cast<const float4*>(nw) + 2 * (tid + 256 * c));
    const float4 wb = __ldg(reinterpret_cast<const float4*>(nw) + 2 * (tid + 256 * c) + 1);
    wv[8 * c] = wa.x, wv[8 * c + 1] = wa.y, wv[8 * c + 2] = wa.z, wv[8 * c + 3] = wa.w;
    wv[8 * c + 4] = wb.x, wv[8 * c + 5] = wb.y, wv[8 * c + 6] = wb.z, wv[8 * c + 7] = wb.w;
  }
#pragma unroll
  for (int i = 0; i < 16; ++i)
    acc[i] = 0.f;
#pragma unroll 1
  for (int k = 0; k < TOPK; ++k) {
    if (pos[k] < 0) continue;
    const uint4* yr = reinterpret_cast<const uint4*>(y + pos[k] * DE);
    const float f = fac[k], g = gw[k];
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const uint4 u = __ldcs(yr + tid + 256 * c);
      const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[q]));
        acc[8 * c + 2 * q] = fmaf(v.x * wv[8 * c + 2 * q] * f, g, acc[8 * c + 2 * q]);
        acc[8 * c + 2 * q + 1] = fmaf(v.y * wv[8 * c + 2 * q + 1] * f, g, acc[8 * c + 2 * q + 1]);
      }
    }
  }
  uint4* orow = reinterpret_cast<uint4*>(out + t * DE);
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    uint32_t w[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const __nv_bfloat162 b = __floats2bfloat162_rn(acc[8 * c + 2 * q], acc[8 * c + 2 * q + 1]);
      w[q] = *reinterpret_cast<const uint32_t*>(&b);
    }
    orow[tid + 256 * c] = make_uint4(w[0], w[1], w[2], w[3]);
  }
}

// Sequence-parallel experts without staging: this rank's routed rows written straight into each expert owner's
// input slots, and each expert owner's weighted outputs added into the token owner's FP32 rows.
constexpr int WORLD = 8;
struct Push {
  uint64_t xs[WORLD];    // each rank's expert inputs, [NLOC * cap, DE]
  uint64_t meta[WORLD];  // each rank's [cap, TOPK] expert ids, slots (-1: not on that rank), weights
  uint64_t cnt[WORLD];   // each rank's [NLOC] slot counters
  uint64_t acc[WORLD];   // each rank's [rows, DE] FP32 sums of its rows' expert outputs
  uint64_t done_mc;      // [ranks whose rows are all routed, ranks whose sums are all stored] (multicast)
  uint32_t* st;          // this rank's [routings, CTAs done, combines, CTAs done]
  int64_t cap, rows;     // cap: rows of the chunk; rows: rows per rank
};
__device__ __forceinline__ int* meta_ids(uint64_t m) {
  return reinterpret_cast<int*>(m);
}
// Every CTA after its stores; the last of the kernel's CTAs counts the use and raises the counter on every rank.
__device__ __forceinline__ void raise_done(uint32_t* st, uint64_t mc) {
  __syncthreads();
  if (threadIdx.x == 0) {
    asm volatile("fence.acq_rel.sys;" ::: "memory");
    if (atomicAdd(st + 1, 1u) == gridDim.x - 1) {
      asm volatile("fence.acq_rel.sys;" ::: "memory");
      st[1] = 0;
      st[0] += 1;
      asm volatile("multimem.red.release.sys.global.add.u32 [%0], %1;" ::"l"(mc), "r"(1u) : "memory");
    }
  }
}

// The same pushes for rows routed elsewhere: x is this rank's normed expert input rows, ids / wts their top-k expert
// ids and weights.
__global__ void __launch_bounds__(RT) dispatch_push_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int* __restrict__ ids,
    const float* __restrict__ wts,
    const Push q,
    int rank,
    int64_t ntok,
    int* __restrict__ ranks_hit,
    int* __restrict__ hist,
    int natural) {
  __shared__ __align__(16) __nv_bfloat16 xrow[DE];
  __shared__ int sel[TOPK], slot[TOPK];
  const int tid = threadIdx.x;
  const int64_t t = blockIdx.x, gt = rank * q.rows + t;
  pdl_trigger();
  pdl_wait();
  const bool live = gt < ntok;
  if (tid < TOPK) {
    const int id = ids[t * TOPK + tid];
    const int g = id / NLOC, s = live ? atomicAdd(reinterpret_cast<int*>(q.cnt[g]) + id % NLOC, 1) : -1;
    if (live && hist != nullptr) atomicAdd(hist + id, 1);
    sel[tid] = id;
    slot[tid] = s;
  }
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    const int j = 4 * (tid + RT * c), jj = j & 63, base = j - jj;
    const uint2 u = __ldcs(reinterpret_cast<const uint2*>(x + t * DE) + tid + RT * c);
    const int sq = (jj >> 2) & 3, cq = jj >> 4;
    if (natural) {
      *reinterpret_cast<uint2*>(xrow + j) = u;
    } else {
      *reinterpret_cast<uint32_t*>(xrow + base + 16 * sq + 2 * cq) = u.x;
      *reinterpret_cast<uint32_t*>(xrow + base + 16 * sq + 8 + 2 * cq) = u.y;
    }
  }
  __syncthreads();
  if (tid < WORLD * TOPK) {
    const int g = tid / TOPK, k = tid % TOPK, id = sel[k];
    int* m = meta_ids(q.meta[g]) + gt * TOPK + k;
    m[0] = id;
    m[q.cap * TOPK] = id / NLOC == g ? slot[k] : -1;
    reinterpret_cast<float*>(m)[2 * q.cap * TOPK] = wts[t * TOPK + k];
  }
  if (tid == 0) {
    unsigned hit = 0;
#pragma unroll
    for (int k = 0; k < TOPK; ++k)
      hit |= 1u << (sel[k] / NLOC);
    ranks_hit[t] = live ? (int)hit : 0;
  }
  uint4 v[4];
#pragma unroll
  for (int c = 0; c < 4; ++c)
    v[c] = reinterpret_cast<const uint4*>(xrow)[tid + RT * c];
#pragma unroll 1
  for (int k = 0; k < TOPK; ++k) {
    if (slot[k] < 0) continue;
    const int id = sel[k];
    uint4* dst = reinterpret_cast<uint4*>(q.xs[id / NLOC]) + ((int64_t)(id % NLOC) * q.cap + slot[k]) * (DE / 8);
#pragma unroll
    for (int c = 0; c < 4; ++c)
      dst[tid + RT * c] = v[c];
  }
  raise_done(q.st, q.done_mc);
}

// Every token with experts on this rank: its experts' normed, weighted outputs summed and added into its owner's row.
// y rows per local expert at prefix sums of the counts rounded up to pad + 1 (31: the expert kernel's layout, 0:
// packed).
__global__ void __launch_bounds__(256) combine_push_kernel(
    const __nv_bfloat16* __restrict__ y, const Push q, int me, const float* __restrict__ nw, int pad) {
  __shared__ int64_t pos[TOPK];
  __shared__ float fac[TOPK], gw[TOPK];
  __shared__ int any;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int64_t t = blockIdx.x;
  const int* ids = meta_ids(q.meta[me]);
  const int* rank = ids + q.cap * TOPK;
  const float* wts = reinterpret_cast<const float*>(ids + 2 * q.cap * TOPK);
  const int* cnt = reinterpret_cast<const int*>(q.cnt[me]);
  pdl_trigger();
  if (tid == 0) any = 0;
  pdl_wait();
  __syncthreads();
  if (warp < TOPK) {
    const int k = warp, r = rank[t * TOPK + k];
    int64_t pp = -1;
    float f = 0.f, g = 0.f;
    if (r >= 0) {
      if (lane == 0) any = 1;
      const int l = ids[t * TOPK + k] % NLOC;
      const int c = lane < NLOC ? (cnt[lane] + pad) & ~pad : 0;
      int incl = c;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, incl, o);
        if (lane >= o) incl += v;
      }
      const int off = __shfl_sync(0xffffffffu, incl - c, l);
      pp = (int64_t)off + r;
      const uint4* yr = reinterpret_cast<const uint4*>(y + pp * DE);
      float s = 0.f;
#pragma unroll 4
      for (int i = 0; i < DE / 256; ++i) {
        const uint4 u = yr[lane + 32 * i];
        const uint32_t w[4] = {u.x, u.y, u.z, u.w};
        const float4 wa = __ldg(reinterpret_cast<const float4*>(nw) + 2 * (lane + 32 * i));
        const float4 wb = __ldg(reinterpret_cast<const float4*>(nw) + 2 * (lane + 32 * i) + 1);
        const float wq[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[e]));
          const float fx = v.x * wq[2 * e], fy = v.y * wq[2 * e + 1];
          s = fmaf(fx, fx, s);
          s = fmaf(fy, fy, s);
        }
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1)
        s += __shfl_xor_sync(0xffffffffu, s, o);
      f = rsqrtf(s / DE + 1e-8f);
      g = wts[t * TOPK + k];
    }
    if (lane == 0) {
      pos[k] = pp;
      fac[k] = f;
      gw[k] = g;
    }
  }
  __syncthreads();
  if (!any) {
    raise_done(q.st + 2, q.done_mc + 4);
    return;
  }
  float acc[16], wv[16];
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    const float4 wa = __ldg(reinterpret_cast<const float4*>(nw) + 2 * (tid + 256 * c));
    const float4 wb = __ldg(reinterpret_cast<const float4*>(nw) + 2 * (tid + 256 * c) + 1);
    wv[8 * c] = wa.x, wv[8 * c + 1] = wa.y, wv[8 * c + 2] = wa.z, wv[8 * c + 3] = wa.w;
    wv[8 * c + 4] = wb.x, wv[8 * c + 5] = wb.y, wv[8 * c + 6] = wb.z, wv[8 * c + 7] = wb.w;
  }
#pragma unroll
  for (int i = 0; i < 16; ++i)
    acc[i] = 0.f;
#pragma unroll 1
  for (int k = 0; k < TOPK; ++k) {
    if (pos[k] < 0) continue;
    const uint4* yr = reinterpret_cast<const uint4*>(y + pos[k] * DE);
    const float f = fac[k], g = gw[k];
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const uint4 u = __ldcs(yr + tid + 256 * c);
      const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[e]));
        acc[8 * c + 2 * e] = fmaf(v.x * wv[8 * c + 2 * e] * f, g, acc[8 * c + 2 * e]);
        acc[8 * c + 2 * e + 1] = fmaf(v.y * wv[8 * c + 2 * e + 1] * f, g, acc[8 * c + 2 * e + 1]);
      }
    }
  }
  const int owner = (int)(t / q.rows);
  uint4* dst = reinterpret_cast<uint4*>(q.acc[owner]) + ((t % q.rows) * WORLD + me) * (DE / 8);
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    uint32_t o[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const __nv_bfloat162 b = __floats2bfloat162_rn(acc[8 * c + 2 * e], acc[8 * c + 2 * e + 1]);
      o[e] = *reinterpret_cast<const uint32_t*>(&b);
    }
    dst[tid + 256 * c] = make_uint4(o[0], o[1], o[2], o[3]);
  }
  raise_done(q.st + 2, q.done_mc + 4);
}

// This rank's rows (after every rank's combine): the partials summed in rank
// order, BF16 out.
__global__ void __launch_bounds__(256)
    take_sums_kernel(const Push q, int me, const int* __restrict__ ranks_hit, __nv_bfloat16* __restrict__ out) {
  const int tid = threadIdx.x;
  const int64_t t = blockIdx.x;
  const uint2* src = reinterpret_cast<const uint2*>(q.acc[me]) + t * WORLD * (DE / 4);
  pdl_trigger();
  pdl_wait();
  if (t == 0 && tid < NLOC) reinterpret_cast<int*>(q.cnt[me])[tid] = 0;
  const uint32_t hit = (uint32_t)ranks_hit[t];
#pragma unroll
  for (int c = 0; c < DE / 4 / 256; ++c) {
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 1
    for (int g = 0; g < WORLD; ++g) {
      if (!(hit >> g & 1)) continue;
      const float4 v = bf4(__ldcv(src + g * (DE / 4) + tid + 256 * c));
      a = make_float4(a.x + v.x, a.y + v.y, a.z + v.z, a.w + v.w);
    }
    reinterpret_cast<uint2*>(out)[t * (DE / 4) + tid + 256 * c] = pack4(a);
  }
}

__global__ void __launch_bounds__(256) dense_kv_kernel(
    const uint4* __restrict__ kc,
    const uint4* __restrict__ vc,
    const int* __restrict__ pt,
    uint4* __restrict__ kd,
    uint4* __restrict__ vd,
    int pages,
    int ps,
    int64_t rows) {
  pdl_trigger();
  pdl_wait();
  const int64_t r = (int64_t)blockIdx.x * 16 + (threadIdx.x >> 4);
  if (r >= rows) return;
  const int c = threadIdx.x & 15, lp = pages * ps;
  const int64_t b = r / lp, pos = r - b * lp;
  const int pg = pt[b * pages + pos / ps];
  const int64_t src = (int64_t)(pg < 0 ? 0 : pg) * ps + pos % ps;
  if (c < 8)
    kd[r * 8 + c] = kc[src * 8 + c];
  else
    vd[r * 8 + c - 8] = vc[src * 8 + c - 8];
}

template <typename... KArgs, typename... Args>
void launch_pdl(void (*k)(KArgs...), unsigned grid, unsigned block, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid, 1, 1);
  cfg.blockDim = dim3(block, 1, 1);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k, static_cast<KArgs>(args)...));
}
inline int cluster_for(int64_t rows) {
  return rows <= 16 ? 8 : rows <= 32 ? 4 : rows <= 64 ? 2 : 1;
}
template <typename... KArgs, typename... Args>
void launch_rows(void (*k)(KArgs...), int C, unsigned rows, unsigned block, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = C == 1 ? dim3(rows, 1, 1) : dim3(C, rows, 1);
  cfg.blockDim = dim3(block, 1, 1);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  attr[1].id = cudaLaunchAttributeClusterDimension;
  attr[1].val.clusterDim.x = C;
  attr[1].val.clusterDim.y = 1;
  attr[1].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = C > 1 ? 2 : 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k, static_cast<KArgs>(args)...));
}
#define ROWS(KERNEL, C, ...)                  \
  switch (C) {                                \
    case 8:                                   \
      launch_rows(KERNEL<8>, 8, __VA_ARGS__); \
      break;                                  \
    case 4:                                   \
      launch_rows(KERNEL<4>, 4, __VA_ARGS__); \
      break;                                  \
    case 2:                                   \
      launch_rows(KERNEL<2>, 2, __VA_ARGS__); \
      break;                                  \
    default:                                  \
      launch_rows(KERNEL<1>, 1, __VA_ARGS__); \
  }

}  // namespace glue

void attn_boundary(
    torch::Tensor a,
    torch::Tensor s,
    torch::Tensor alpha,
    torch::Tensor beta,
    torch::Tensor gain,
    torch::Tensor ra,
    torch::Tensor h,
    torch::Tensor cnt) {
  using namespace glue;
  TORCH_CHECK(
      a.size(1) == N && s.size(1) == N && a.is_contiguous() && s.is_contiguous() && cnt.numel() == NLOCAL &&
          ra.numel() >= a.size(0),
      "attn_boundary shapes");
  ROWS(
      attn_boundary_kernel,
      cluster_for(a.size(0)),
      (unsigned)a.size(0),
      NT,
      reinterpret_cast<const __nv_bfloat16*>(a.data_ptr()),
      s.data_ptr<float>(),
      alpha.data_ptr<float>(),
      beta.data_ptr<float>(),
      gain.data_ptr<float>(),
      ra.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(h.data_ptr()),
      cnt.data_ptr<int>());
}
template <int AG, typename... Args>
void ffn_rows(int C, unsigned rows, Args... args) {
  using namespace glue;
  switch (C) {
    case 8:
      launch_rows(ffn_boundary_kernel<8, AG>, 8, rows, NT, args...);
      break;
    case 4:
      launch_rows(ffn_boundary_kernel<4, AG>, 4, rows, NT, args...);
      break;
    case 2:
      launch_rows(ffn_boundary_kernel<2, AG>, 2, rows, NT, args...);
      break;
    default:
      launch_rows(ffn_boundary_kernel<1, AG>, 1, rows, NT, args...);
  }
}
#define FFN_ARGS                                                                                          \
  s.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(a.data_ptr()), ra.data_ptr<float>(),        \
      alpha1.data_ptr<float>(), beta1.data_ptr<float>(), alpha.data_ptr<float>(), beta.data_ptr<float>(), \
      post.data_ptr<float>(), next.data_ptr<float>(), s2.data_ptr<float>(),                               \
      reinterpret_cast<__nv_bfloat16*>(h.data_ptr())
void ffn_boundary(
    torch::Tensor f,
    torch::Tensor s,
    torch::Tensor a,
    torch::Tensor ra,
    torch::Tensor alpha1,
    torch::Tensor beta1,
    torch::Tensor alpha,
    torch::Tensor beta,
    torch::Tensor post,
    torch::Tensor next,
    torch::Tensor s2,
    torch::Tensor h) {
  using namespace glue;
  TORCH_CHECK(
      f.size(1) == N && s.size(1) == N && a.size(1) == N && f.is_contiguous() && s.is_contiguous() &&
          a.is_contiguous() && ra.numel() >= f.size(0),
      "ffn_boundary shapes");
  ffn_rows<0>(
      cluster_for(f.size(0)),
      (unsigned)f.size(0),
      reinterpret_cast<const __nv_bfloat16*>(f.data_ptr()),
      FFN_ARGS,
      (__nv_bfloat16*)nullptr,
      (uint64_t)0,
      (const uint32_t*)nullptr,
      (uint64_t)0,
      (uint32_t*)nullptr,
      (uint32_t)0,
      0);
}
template <bool AG, typename... Args>
void routing_rows(int C, unsigned rows, Args... args) {
  using namespace glue;
  switch (C) {
    case 8:
      launch_rows(routing_decode_kernel<8, AG>, 8, rows, RT, args...);
      break;
    case 4:
      launch_rows(routing_decode_kernel<4, AG>, 4, rows, RT, args...);
      break;
    case 2:
      launch_rows(routing_decode_kernel<2, AG>, 2, rows, RT, args...);
      break;
    default:
      launch_rows(routing_decode_kernel<1, AG>, 1, rows, RT, args...);
  }
}
void sattn(
    torch::Tensor a,
    torch::Tensor slot,
    int64_t slot_mc,
    torch::Tensor st,
    int64_t st_mc,
    int64_t h_mc,
    torch::Tensor sig,
    int64_t sig_mc,
    torch::Tensor epoch,
    int64_t world,
    int64_t rank,
    torch::Tensor s,
    torch::Tensor alpha,
    torch::Tensor beta,
    torch::Tensor gain,
    torch::Tensor a_own,
    torch::Tensor ra,
    torch::Tensor cnt) {
  using namespace glue;
  const int64_t T = a.size(0), s_ld = s.stride(0), s_off = s.size(1) == N ? rank * SN : 0;
  TORCH_CHECK(
      world == 8 && a.size(1) == N && a.is_contiguous() && (s.size(1) == N || s.size(1) == SN) && s.stride(1) == 1 &&
          a_own.size(1) == SN && st.numel() >= 4 * T && sig.numel() >= T && epoch.numel() >= T && cnt.numel() == NLOCAL,
      "sattn shapes");
  launch_rows(
      sattn_kernel,
      1,
      (unsigned)T,
      NT,
      reinterpret_cast<const __nv_bfloat16*>(a.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(slot.data_ptr()),
      (uint64_t)slot_mc,
      reinterpret_cast<float4*>(st.data_ptr()),
      (uint64_t)st_mc,
      (uint64_t)h_mc,
      reinterpret_cast<const uint32_t*>(sig.data_ptr()),
      (uint64_t)sig_mc,
      reinterpret_cast<uint32_t*>(epoch.data_ptr()),
      (uint32_t)world,
      (int)rank,
      s.data_ptr<float>(),
      s_ld,
      s_off,
      alpha.data_ptr<float>(),
      beta.data_ptr<float>(),
      gain.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(a_own.data_ptr()),
      ra.data_ptr<float>(),
      cnt.data_ptr<int>());
}
// f: this rank's columns of the unpooler output ([T, SN], or the full [T, N]); s2: this rank's [T, SN] stream; the
// full stream also broadcast when sfull_mc != 0.
void sffn(
    torch::Tensor f,
    torch::Tensor st,
    int64_t st_mc,
    int64_t h_mc,
    torch::Tensor sig,
    int64_t sig_mc,
    torch::Tensor epoch,
    int64_t world,
    int64_t rank,
    torch::Tensor s,
    torch::Tensor a_own,
    torch::Tensor ra,
    torch::Tensor alpha1,
    torch::Tensor beta1,
    torch::Tensor alpha,
    torch::Tensor beta,
    torch::Tensor post,
    torch::Tensor next,
    torch::Tensor s2,
    int64_t sfull_mc) {
  using namespace glue;
  const int64_t T = f.size(0), f_off = f.size(1) == N ? rank * SN : 0, s_off = s.size(1) == N ? rank * SN : 0;
  TORCH_CHECK(
      world == 8 && (f.size(1) == N || f.size(1) == SN) && f.stride(1) == 1 && (s.size(1) == N || s.size(1) == SN) &&
          s.stride(1) == 1 && a_own.size(1) == SN && s2.size(1) == SN && s2.is_contiguous() && st.numel() >= 4 * T &&
          sig.numel() >= T && epoch.numel() >= T,
      "sffn shapes");
  launch_rows(
      sffn_kernel,
      1,
      (unsigned)T,
      NT,
      reinterpret_cast<const __nv_bfloat16*>(f.data_ptr()),
      f.stride(0),
      f_off,
      reinterpret_cast<float4*>(st.data_ptr()),
      (uint64_t)st_mc,
      (uint64_t)h_mc,
      reinterpret_cast<const uint32_t*>(sig.data_ptr()),
      (uint64_t)sig_mc,
      reinterpret_cast<uint32_t*>(epoch.data_ptr()),
      (uint32_t)world,
      (int)rank,
      s.data_ptr<float>(),
      s.stride(0),
      s_off,
      reinterpret_cast<const __nv_bfloat16*>(a_own.data_ptr()),
      ra.data_ptr<float>(),
      alpha1.data_ptr<float>(),
      beta1.data_ptr<float>(),
      alpha.data_ptr<float>(),
      beta.data_ptr<float>(),
      post.data_ptr<float>(),
      next.data_ptr<float>(),
      s2.data_ptr<float>(),
      (uint64_t)sfull_mc);
}
void sum_slots(torch::Tensor o, torch::Tensor out) {
  using namespace glue;
  TORCH_CHECK(
      o.dim() == 3 && o.size(2) == N && o.is_contiguous() && out.size(1) == N && out.is_contiguous() &&
          out.size(0) <= o.size(1) && o.size(0) <= 8,
      "sum_slots shapes");
  launch_rows(
      sum_slots_kernel,
      1,
      (unsigned)out.size(0),
      NT,
      reinterpret_cast<const uint2*>(o.data_ptr()),
      o.size(1),
      (int)o.size(0),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
}
void wait_ranks(torch::Tensor sig, torch::Tensor uses, int64_t world, int64_t site) {
  using namespace glue;
  launch_rows(
      wait_kernel,
      1,
      1u,
      32u,
      reinterpret_cast<const uint32_t*>(sig.data_ptr()),
      reinterpret_cast<const uint32_t*>(uses.data_ptr()),
      (uint32_t)world,
      (int)site);
}
void xbar(torch::Tensor sig, int64_t sig_mc, torch::Tensor epoch, int64_t world, int64_t idx, int64_t site) {
  using namespace glue;
  launch_rows(
      xbar_kernel,
      1,
      1u,
      32u,
      reinterpret_cast<const uint32_t*>(sig.data_ptr()),
      (uint64_t)sig_mc,
      reinterpret_cast<uint32_t*>(epoch.data_ptr()),
      (uint32_t)world,
      (int)idx,
      (int)site);
}
void bcast_rows(
    torch::Tensor x,
    int64_t g_mc,
    int64_t row_base,
    torch::Tensor sig,
    int64_t sig_mc,
    torch::Tensor epoch,
    int64_t world) {
  using namespace glue;
  TORCH_CHECK(x.size(1) == N && x.is_contiguous() && sig.numel() >= 1 && epoch.numel() >= 3, "bcast_rows shapes");
  launch_rows(
      bcast_rows_kernel,
      1,
      (unsigned)x.size(0),
      NT,
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      (uint64_t)g_mc,
      row_base,
      reinterpret_cast<const uint32_t*>(sig.data_ptr()),
      (uint64_t)sig_mc,
      reinterpret_cast<uint32_t*>(epoch.data_ptr()),
      (uint32_t)world);
}
// Each local expert's slot rows [e * cap, e * cap + cnt[e]) packed one after another into out, each expert's rows
// padded to 16; ends: the row offset after each expert.
__global__ void __launch_bounds__(256) pack_slots_kernel(
    const uint4* __restrict__ xs,
    const int* __restrict__ cnt,
    int64_t cap,
    uint4* __restrict__ out,
    int* __restrict__ ends) {
  __shared__ int off[glue::NLOC + 1];
  glue::pdl_trigger();
  glue::pdl_wait();
  if (threadIdx.x < 32) {
    const int c = (cnt[threadIdx.x] + 15) & ~15;
    int incl = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (threadIdx.x >= o) incl += v;
    }
    off[threadIdx.x + 1] = incl;
    if (threadIdx.x == 0) off[0] = 0;
    if (blockIdx.x == 0) ends[threadIdx.x] = incl;
  }
  __syncthreads();
  constexpr int RQ = glue::DE / 8;
  for (int r = blockIdx.x; r < off[glue::NLOC]; r += gridDim.x) {
    int e = 0;
    while (off[e + 1] <= r)
      ++e;
    if (r - off[e] >= cnt[e]) continue;  // the expert's rows padded to 16
    const uint4* src = xs + ((int64_t)e * cap + (r - off[e])) * RQ;
    for (int i = threadIdx.x; i < RQ; i += 256)
      out[(int64_t)r * RQ + i] = src[i];
  }
}
void pack_slots(torch::Tensor xs, torch::Tensor cnt, int64_t cap, torch::Tensor out, torch::Tensor ends) {
  using namespace glue;
  TORCH_CHECK(
      xs.size(1) == DE && out.size(1) == DE && cnt.numel() == NLOC && ends.numel() == NLOC && xs.size(0) >= NLOC * cap,
      "pack_slots shapes");
  launch_pdl(
      pack_slots_kernel,
      528u,
      256u,
      reinterpret_cast<const uint4*>(xs.data_ptr()),
      cnt.data_ptr<int>(),
      cap,
      reinterpret_cast<uint4*>(out.data_ptr()),
      ends.data_ptr<int>());
}
// out = bf16(bf16(silu(gate)) * up) on the rows below *total (gu: [rows, 2 I] gate then up).
__global__ void __launch_bounds__(256) silu_mul_kernel(
    const __nv_bfloat16* __restrict__ gu,
    __nv_bfloat16* __restrict__ out,
    int64_t half,
    const int* __restrict__ total) {
  glue::pdl_trigger();
  glue::pdl_wait();
  const int64_t n = *total;
  for (int64_t r = blockIdx.x; r < n; r += gridDim.x)
    for (int64_t i = threadIdx.x; i < half / 2; i += 256) {
      const float2 g = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(gu + r * 2 * half)[i]);
      const float2 u = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(gu + r * 2 * half + half)[i]);
      const float sx = __bfloat162float(__float2bfloat16_rn(g.x / (1.f + expf(-g.x))));
      const float sy = __bfloat162float(__float2bfloat16_rn(g.y / (1.f + expf(-g.y))));
      reinterpret_cast<__nv_bfloat162*>(out + r * half)[i] = __floats2bfloat162_rn(sx * u.x, sy * u.y);
    }
}
void silu_mul(torch::Tensor gu, torch::Tensor out, torch::Tensor total) {
  using namespace glue;
  const int64_t half = out.size(1);
  TORCH_CHECK(
      gu.size(1) == 2 * half && gu.is_contiguous() && out.is_contiguous() && half % 2 == 0 && total.numel() == 1,
      "silu_mul shapes");
  launch_pdl(
      silu_mul_kernel,
      1056u,
      256u,
      reinterpret_cast<const __nv_bfloat16*>(gu.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      half,
      total.data_ptr<int>());
}
// pool: this rank's [T, DE / 8] slice of the pooler output (gathered across the ranks through pg) when gather, else
// the full [T, DE] rows; rhi, rlo: the router logits' two halves (row strides r_ld).
void routing_decode(
    torch::Tensor pool,
    torch::Tensor rhi,
    torch::Tensor rlo,
    bool gather,
    torch::Tensor pg,
    int64_t pg_mc,
    torch::Tensor sig,
    int64_t sig_mc,
    torch::Tensor epoch,
    int64_t world,
    int64_t rank,
    torch::Tensor bias,
    torch::Tensor gain,
    torch::Tensor start,
    torch::Tensor x,
    torch::Tensor ids,
    torch::Tensor local,
    torch::Tensor wts) {
  using namespace glue;
  const int64_t T = pool.size(0);
  const int C = cluster_for(T);
  TORCH_CHECK(
      pool.stride(1) == 1 && rhi.stride(1) == 1 && rlo.stride(1) == 1 && rhi.stride(0) == rlo.stride(0) &&
          pool.size(1) == (gather ? DE / 8 : DE) && rhi.size(1) == NE && rlo.size(1) == NE && x.size(1) == DE &&
          (!gather || (world == 8 && pg.numel() >= T * DE && sig.numel() >= T && epoch.numel() >= T)),
      "routing_decode shapes");
  auto launch = [&](auto ag) {
    routing_rows<decltype(ag)::value>(
        C,
        (unsigned)T,
        pool.data_ptr<float>(),
        pool.stride(0),
        rhi.stride(0),
        rhi.data_ptr<float>(),
        rlo.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(pg.data_ptr()),
        (uint64_t)pg_mc,
        reinterpret_cast<const uint32_t*>(sig.data_ptr()),
        (uint64_t)sig_mc,
        reinterpret_cast<uint32_t*>(epoch.data_ptr()),
        (uint32_t)world,
        (int)rank,
        bias.data_ptr<float>(),
        gain.data_ptr<float>(),
        start.data_ptr<int>(),
        reinterpret_cast<__nv_bfloat16*>(x.data_ptr()),
        ids.data_ptr<int>(),
        local.data_ptr<int>(),
        wts.data_ptr<float>());
  };
  if (gather)
    launch(std::true_type{});
  else
    launch(std::false_type{});
}
void routing(
    torch::Tensor pr,
    torch::Tensor bias,
    torch::Tensor gain,
    torch::Tensor start,
    torch::Tensor xs,
    torch::Tensor ids,
    torch::Tensor wts,
    torch::Tensor cnt,
    torch::Tensor rank,
    int64_t cap) {
  using namespace glue;
  TORCH_CHECK(
      pr.size(1) == DE + 2 * NE && pr.is_contiguous() && xs.size(1) == DE && xs.size(0) >= NLOC * cap,
      "routing shapes");
  launch_pdl(
      routing_kernel,
      (unsigned)pr.size(0),
      RT,
      pr.data_ptr<float>(),
      bias.data_ptr<float>(),
      gain.data_ptr<float>(),
      start.data_ptr<int>(),
      reinterpret_cast<__nv_bfloat16*>(xs.data_ptr()),
      ids.data_ptr<int>(),
      wts.data_ptr<float>(),
      cnt.data_ptr<int>(),
      rank.data_ptr<int>(),
      cap);
}
void dense_kv(torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, int64_t ps, torch::Tensor kd, torch::Tensor vd) {
  using namespace glue;
  const int64_t pages = pt.size(1), rows = pt.size(0) * pages * ps;
  TORCH_CHECK(
      pt.scalar_type() == at::kInt && pt.is_contiguous() && kc.is_contiguous() && vc.is_contiguous() &&
          kd.is_contiguous() && vd.is_contiguous() && kd.numel() == rows * 128 && vd.numel() == rows * 128 &&
          kc.numel() % 128 == 0,
      "dense_kv shapes");
  launch_pdl(
      dense_kv_kernel,
      (unsigned)((rows + 15) / 16),
      256u,
      reinterpret_cast<const uint4*>(kc.data_ptr()),
      reinterpret_cast<const uint4*>(vc.data_ptr()),
      pt.data_ptr<int>(),
      reinterpret_cast<uint4*>(kd.data_ptr()),
      reinterpret_cast<uint4*>(vd.data_ptr()),
      (int)pages,
      (int)ps,
      rows);
}
// ptrs: the ranks' expert inputs, slot tables, slot counters, FP32 sums, arrival counts (8 each), then the routed
// counter's multicast address; st: this rank's [routings, CTAs done]; cap: the chunk's rows (slot capacity per
// expert); rows: rows per rank.
inline glue::Push make_push(torch::Tensor ptrs, torch::Tensor st, int64_t cap, int64_t rows) {
  using namespace glue;
  TORCH_CHECK(
      ptrs.device().is_cpu() && ptrs.scalar_type() == torch::kInt64 && ptrs.numel() == 4 * WORLD + 1 &&
          st.numel() >= 4 && cap >= rows * WORLD,
      "push args");
  const int64_t* v = ptrs.data_ptr<int64_t>();
  Push q;
  for (int g = 0; g < WORLD; ++g) {
    q.xs[g] = v[g];
    q.meta[g] = v[WORLD + g];
    q.cnt[g] = v[2 * WORLD + g];
    q.acc[g] = v[3 * WORLD + g];
  }
  q.done_mc = v[4 * WORLD];
  q.st = reinterpret_cast<uint32_t*>(st.data_ptr());
  q.cap = cap;
  q.rows = rows;
  return q;
}
void dispatch_push(
    torch::Tensor x,
    torch::Tensor ids,
    torch::Tensor wts,
    torch::Tensor ptrs,
    torch::Tensor st,
    int64_t cap,
    int64_t rank,
    int64_t ntok,
    torch::Tensor ranks_hit,
    torch::Tensor hist,
    bool natural) {
  using namespace glue;
  const int64_t n = x.size(0);
  TORCH_CHECK(
      x.size(1) == DE && x.is_contiguous() && ids.size(0) == n && ids.size(1) == TOPK && ids.is_contiguous() &&
          wts.size(0) == n && wts.size(1) == TOPK && wts.is_contiguous() && ranks_hit.numel() >= n,
      "dispatch_push shapes");
  launch_pdl(
      dispatch_push_kernel,
      (unsigned)n,
      RT,
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      ids.data_ptr<int>(),
      wts.data_ptr<float>(),
      make_push(ptrs, st, cap, n),
      (int)rank,
      ntok,
      ranks_hit.data_ptr<int>(),
      hist.numel() ? hist.data_ptr<int>() : (int*)nullptr,
      natural ? 1 : 0);
}
void combine_push(
    torch::Tensor y,
    torch::Tensor ptrs,
    torch::Tensor st,
    int64_t cap,
    int64_t rows,
    int64_t rank,
    torch::Tensor normw,
    int64_t pad) {
  using namespace glue;
  TORCH_CHECK(y.size(1) == DE && normw.numel() == DE, "combine_push shapes");
  launch_pdl(
      combine_push_kernel,
      (unsigned)(rows * WORLD),
      256u,
      reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()),
      make_push(ptrs, st, cap, rows),
      (int)rank,
      normw.data_ptr<float>(),
      (int)pad);
}
void take_sums(
    torch::Tensor ptrs, torch::Tensor st, int64_t cap, int64_t rank, torch::Tensor ranks_hit, torch::Tensor out) {
  using namespace glue;
  const int64_t n = out.size(0);
  TORCH_CHECK(out.size(1) == DE && out.is_contiguous() && ranks_hit.numel() >= n, "take_sums shapes");
  launch_pdl(
      take_sums_kernel,
      (unsigned)n,
      256u,
      make_push(ptrs, st, cap, n),
      (int)rank,
      ranks_hit.data_ptr<int>(),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
}
void combine(
    torch::Tensor y,
    torch::Tensor ids,
    torch::Tensor rank,
    torch::Tensor wts,
    torch::Tensor normw,
    torch::Tensor cnt,
    torch::Tensor start,
    torch::Tensor out) {
  using namespace glue;
  TORCH_CHECK(y.size(1) == DE && out.size(1) == DE && normw.numel() == DE, "combine shapes");
  launch_pdl(
      combine_kernel,
      (unsigned)out.size(0),
      256u,
      reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()),
      ids.data_ptr<int>(),
      rank.data_ptr<int>(),
      wts.data_ptr<float>(),
      normw.data_ptr<float>(),
      cnt.data_ptr<int>(),
      start.data_ptr<int>(),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
}

// Small-M BF16 projections, weights read in place.
namespace strip_rm {

constexpr int NCW = 8;
constexpr int THREADS = NCW * 32 + 32;
constexpr int RING = 216 * 1024;
constexpr int MAXST = 16;
constexpr int SLACK = 2048;
constexpr int OFF_BAR = RING + SLACK;
constexpr int SMEM = OFF_BAR + 2 * MAXST * 8 + 1024;
static_assert(SMEM <= 232448, "shared memory");

struct RP {
  void* out;
  int m, n;
  int nb, nx;
  int xs, nch;
  int nst, stage;
  int wal;
  int xb0, xb1;
  int out_f32;
};

DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}" ::"r"(bar), "r"(bytes)
               : "memory");
}
DEVI void fence_init() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
DEVI void griddep_wait() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}
DEVI void griddep_launch() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
DEVI void prefetch_map(const CUtensorMap* m) {
  asm volatile("prefetch.tensormap [%0];" ::"l"(reinterpret_cast<uint64_t>(m)) : "memory");
}
DEVI void tma3d(uint32_t dst, const CUtensorMap* map, int c0, int c1, int c2, uint32_t bar) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];" ::
          "r"(dst),
      "l"(reinterpret_cast<uint64_t>(map)),
      "r"(c0),
      "r"(c1),
      "r"(c2),
      "r"(bar)
      : "memory");
}
DEVI void ldsm4(uint32_t addr, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}
DEVI void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};"
      : ACC4(d, 0)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <int MT, int WN, int TPW>
__global__ void __launch_bounds__(THREADS, 1) strip_rm_kernel(
    const __grid_constant__ CUtensorMap wmap_hi,
    const __grid_constant__ CUtensorMap wmap_lo,
    const __grid_constant__ CUtensorMap xmap0,
    const __grid_constant__ CUtensorMap xmap1,
    const RP p) {
  constexpr int WK = NCW / WN, QS = WK / 2;
  static_assert(WK == 2 || WK == 8, "warp grid");
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  const uint32_t sbase = smem_u32(smem);
  const uint32_t bar_full = sbase + OFF_BAR, bar_empty = bar_full + MAXST * 8;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int strip = blockIdx.x;
  const bool big = strip < p.nx;
  const int r0 = strip * p.nb + min(strip, p.nx), R = p.nb + (big ? 1 : 0);
  const int nst = p.nst, nch = p.nch, stage = p.stage, xs = p.xs;
  auto meet = [&]() { asm volatile("bar.sync 2, %0;" ::"n"(THREADS) : "memory"); };

  if (lane == 0 && warp < NCW) {
    for (int i = warp; i < nst; i += NCW)
      mbar_init(bar_empty + 8 * i, NCW);
    fence_init();
  }

  if (warp == NCW) {
    const CUtensorMap* wm = big ? &wmap_hi : &wmap_lo;
    const int nfirst = min(nch, nst);
    const uint32_t wtx = static_cast<uint32_t>(R * xs * 128);
    const uint32_t xtx = static_cast<uint32_t>(p.m * xs * 128);
    auto arm_w = [&](int t, int s) {
      const uint32_t bar = bar_full + 8 * s;
      mbar_expect_tx(bar, wtx);
      tma3d(sbase + s * stage, wm, 0, r0, t * xs, bar);
    };
    auto arm_x = [&](int t, int s) {
      const uint32_t dst = sbase + s * stage + p.wal, bar = bar_full + 8 * s;
      mbar_expect_tx(bar, xtx);
      tma3d(dst, &xmap0, 0, 0, t * xs, bar);
      if (MT == 2) tma3d(dst + xs * 2048, &xmap1, 0, 0, t * xs, bar);
    };
    if (lane == 0) {
      griddep_launch();
      prefetch_map(wm);
      mbar_init(bar_full, 2);
      fence_init();
      arm_w(0, 0);
      for (int i = 1; i < nfirst; ++i)
        mbar_init(bar_full + 8 * i, 2);
      fence_init();
      for (int t = 1; t < nfirst; ++t)
        arm_w(t, t);
      prefetch_map(&xmap0);
      if (MT == 2) prefetch_map(&xmap1);
      griddep_wait();
      for (int t = 0; t < nfirst; ++t)
        arm_x(t, t);
    }
    __syncwarp();
    meet();
    if (lane == 0) {
      int slot = 0, ph = 0;
      for (int t = nfirst; t < nch; ++t) {
        mbar_wait(bar_empty + 8 * slot, ph);
        arm_w(t, slot);
        arm_x(t, slot);
        if (++slot == nst) slot = 0, ph ^= 1;
      }
    }
    __syncwarp();
    return;
  }

  const int wn = warp % WN, wk = warp / WN;
  const int hk = wk & 1, q0 = wk >> 1;
  const int T = (R + 7) >> 3;
  int brow[TPW];
  bool tv[TPW];
#pragma unroll
  for (int j = 0; j < TPW; ++j) {
    const int tl = wn + WN * j;
    tv[j] = tl < T;
    brow[j] = 8 * tl + (lane & 7);
  }
  const int bc = hk * 4 + (lane >> 3);
  const int xr = lane & 15, xc = hk * 4 + (lane >> 4);
  float acc[TPW][MT][4];
#pragma unroll
  for (int j = 0; j < TPW; ++j)
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
      acc[j][mt][0] = acc[j][mt][1] = acc[j][mt][2] = acc[j][mt][3] = 0.f;
  meet();
  int slot = 0, ph = 0;
#pragma unroll 1
  for (int t = 0; t < nch; ++t) {
    mbar_wait(bar_full + 8 * slot, ph);
    const uint32_t wb = sbase + slot * stage, xb = wb + p.wal;
#pragma unroll 1
    for (int q = q0; q < xs; q += QS) {
      uint32_t a[MT][2][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int row = q * (mt ? p.xb1 : p.xb0) + xr;
        const uint32_t rb = xb + mt * xs * 2048 + row * 128;
#pragma unroll
        for (int h = 0; h < 2; ++h)
          ldsm4(rb + ((((xc + 2 * h) ^ row) & 7) << 4), a[mt][h]);
      }
      uint32_t b[TPW][4];
      const int qr = q * R;
#pragma unroll
      for (int j = 0; j < TPW; ++j) {
        if (tv[j]) {
          const int g = qr + brow[j];
          ldsm4(wb + g * 128 + (((bc ^ g) & 7) << 4), b[j]);
        }
      }
#pragma unroll
      for (int j = 0; j < TPW; ++j) {
        if (tv[j]) {
#pragma unroll
          for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int h = 0; h < 2; ++h)
              mma(acc[j][mt], a[mt][h], b[j][2 * h], b[j][2 * h + 1]);
        }
      }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(bar_empty + 8 * slot);
    if (++slot == nst) slot = 0, ph ^= 1;
  }

  named_bar<1, NCW * 32>();
  float* red = reinterpret_cast<float*>(smem);
#pragma unroll
  for (int j = 0; j < TPW; ++j)
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
      *reinterpret_cast<float4*>(red + (((warp * TPW + j) * MT + mt) * 32 + lane) * 4) =
          make_float4(acc[j][mt][0], acc[j][mt][1], acc[j][mt][2], acc[j][mt][3]);
  named_bar<1, NCW * 32>();
  float* const out_f = reinterpret_cast<float*>(p.out);
  __nv_bfloat16* const out_h = reinterpret_cast<__nv_bfloat16*>(p.out);
  constexpr int NOUT = WN * TPW * MT * 128;
  for (int idx = tid; idx < NOUT; idx += NCW * 32) {
    const int e = idx & 3, l = (idx >> 2) & 31, rest = idx >> 7;
    const int mt = rest % MT, wj = rest / MT, j = wj % TPW, w = wj / TPW;
    const int token = 16 * mt + (l >> 2) + 8 * (e >> 1), row = 8 * (w + WN * j) + 2 * (l & 3) + (e & 1);
    if (token >= p.m || row >= R) continue;
    float v = 0.f;
#pragma unroll
    for (int kq = 0; kq < WK; ++kq)
      v += red[((((kq * WN + w) * TPW + j) * MT + mt) * 32 + l) * 4 + e];
    const int64_t o = (int64_t)token * p.n + r0 + row;
    if (p.out_f32)
      out_f[o] = v;
    else
      out_h[o] = __float2bfloat16_rn(v);
  }
}

CUtensorMap make_map(const void* ptr, int64_t rows, int64_t cols, int box_rows, int nbox) {
  CUtensorMap map;
  const cuuint64_t dims[3] = {64, (cuuint64_t)rows, (cuuint64_t)cols / 64};
  const cuuint64_t strides[2] = {(cuuint64_t)cols * 2, 128};
  const cuuint32_t box[3] = {64, (cuuint32_t)box_rows, (cuuint32_t)nbox};
  const cuuint32_t estr[3] = {1, 1, 1};
  const CUresult r = cuTensorMapEncodeTiled(
      &map,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      3,
      const_cast<void*>(ptr),
      dims,
      strides,
      box,
      estr,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  return map;
}

struct Plan {
  CUtensorMap whi, wlo;
  CUtensorMap x0, x1;
  const void* wptr = nullptr;
  const void* xptr = nullptr;
  int xm = 0;
  int dev = 0, n = 0, k = 0, strips = 0, nb = 0, nx = 0, rmax = 0, kc = 0, xs = 0, nch = 0, wal = 0, wn = 0, tpw = 0;
  int out_f32 = 0;
};
std::deque<Plan>& plans() {
  static std::deque<Plan> d;
  return d;
}

template <int MT, int WN, int TPW>
struct Cfg {};

template <typename F>
void visit(int mt, int wn, int tpw, F&& f) {
#define SRM_V(M, W, T) \
  if (mt == M && wn == W && tpw == T) return f(Cfg<M, W, T>{})
  SRM_V(1, 1, 1);
  SRM_V(1, 1, 2);
  SRM_V(1, 1, 3);
  SRM_V(1, 1, 4);
  SRM_V(1, 1, 5);
  SRM_V(1, 1, 6);
  SRM_V(1, 1, 7);
  SRM_V(1, 4, 2);
  SRM_V(1, 4, 4);
  SRM_V(1, 4, 6);
  SRM_V(1, 4, 8);
  SRM_V(2, 1, 1);
  SRM_V(2, 1, 2);
  SRM_V(2, 1, 3);
  SRM_V(2, 1, 4);
  SRM_V(2, 1, 5);
  SRM_V(2, 1, 6);
  SRM_V(2, 1, 7);
  SRM_V(2, 4, 2);
  SRM_V(2, 4, 4);
  SRM_V(2, 4, 6);
  SRM_V(2, 4, 8);
#undef SRM_V
  TORCH_CHECK(false, "strip_rm: no instantiation for mt ", mt, ", wn ", wn, ", tpw ", tpw);
}

template <int MT, int WN, int TPW>
void configure(Cfg<MT, WN, TPW>) {
  C10_CUDA_CHECK(cudaFuncSetAttribute(strip_rm_kernel<MT, WN, TPW>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
}

template <int MT, int WN, int TPW>
void launch(Cfg<MT, WN, TPW>, const Plan& pl, const RP& p, cudaStream_t s) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(pl.strips, 1, 1);
  cfg.blockDim = dim3(THREADS, 1, 1);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = s;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, strip_rm_kernel<MT, WN, TPW>, pl.whi, pl.wlo, pl.x0, pl.x1, p));
}

}  // namespace strip_rm

int64_t strip_rm_plan(torch::Tensor w, int64_t out_f32, int64_t kc_req) {
  using namespace strip_rm;
  TORCH_CHECK(
      w.is_cuda() && w.scalar_type() == torch::kBFloat16 && w.dim() == 2 && w.is_contiguous(),
      "strip_rm: w must be a contiguous 2D BF16 CUDA tensor");
  const c10::cuda::CUDAGuard guard(w.device());
  const int64_t n = w.size(0), k = w.size(1);
  TORCH_CHECK(
      n >= 8 && n < (int64_t)1 << 30 && k >= 256 && k % 256 == 0 && k < (1 << 24),
      "strip_rm: N >= 8, K a multiple of 256");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0, "strip_rm: w must be 16-byte aligned");
  const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  Plan pl;
  pl.dev = w.device().index();
  pl.n = static_cast<int>(n);
  pl.k = static_cast<int>(k);
  pl.strips = static_cast<int>(std::min<int64_t>(sms, n / 8));
  if ((n + pl.strips - 1) / pl.strips > 256) pl.strips = static_cast<int>((n + 255) / 256);
  pl.nb = pl.n / pl.strips;
  pl.nx = pl.n % pl.strips;
  pl.rmax = pl.nb + (pl.nx > 0 ? 1 : 0);
  const int T = (pl.rmax + 7) / 8;
  if (T <= 7) {
    pl.wn = 1, pl.tpw = T;
  } else {
    pl.wn = 4, pl.tpw = (((T + 3) / 4) + 1) & ~1;
  }
  TORCH_CHECK(pl.tpw >= 1 && pl.tpw <= 8, "strip_rm: tiles per warp ", pl.tpw);
  auto walf = [&](int c) { return (pl.rmax * c * 2 + 1023) & ~1023; };
  auto legal = [&](int c) {
    return c >= 64 && c % 64 == 0 && k % c == 0 && (c / 64) % (pl.wn == 1 ? 4 : 1) == 0 && c / 64 <= 256;
  };
  const int quarter = RING / 4;
  int kc = 0;
  if (kc_req) {
    TORCH_CHECK(legal(static_cast<int>(kc_req)), "strip_rm: kc ", kc_req, " illegal for this weight");
    kc = static_cast<int>(kc_req);
  } else {
    const int cands[4] = {512, 256, 128, 64};
    for (int c : cands)
      if (!kc && c >= 256 && legal(c) && walf(c) + (c / 64) * 4096 <= quarter) kc = c;
    for (int c : cands)
      if (!kc && c >= 128 && legal(c) && walf(c) + (c / 64) * 2048 <= quarter) kc = c;
    const int up[4] = {64, 128, 256, 512};
    for (int c : up)
      if (!kc && legal(c)) kc = c;
  }
  TORCH_CHECK(kc, "strip_rm: no legal k chunk");
  pl.kc = kc;
  pl.xs = kc / 64;
  pl.nch = pl.k / kc;
  pl.wal = walf(kc);
  TORCH_CHECK(
      ((pl.wal + pl.xs * 128 * 32 + 1023) & ~1023) * 2 <= RING, "strip_rm: stage too large for 2 slots (kc ", kc, ")");
  pl.out_f32 = out_f32 ? 1 : 0;
  pl.wptr = w.data_ptr();
  pl.whi = make_map(w.data_ptr(), n, k, pl.rmax, pl.xs);
  pl.wlo = make_map(w.data_ptr(), n, k, pl.nb, pl.xs);
  visit(1, pl.wn, pl.tpw, [&](auto c) { configure(c); });
  visit(2, pl.wn, pl.tpw, [&](auto c) { configure(c); });
  plans().push_back(pl);
  return static_cast<int64_t>(plans().size() - 1);
}

void strip_rm_run(int64_t h, torch::Tensor x, torch::Tensor out) {
  using namespace strip_rm;
  TORCH_CHECK(h >= 0 && h < (int64_t)plans().size(), "strip_rm: bad plan handle");
  Plan& pl = plans()[h];
  TORCH_CHECK(
      x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.dim() == 2 && x.is_contiguous() && x.size(1) == pl.k &&
          x.device().index() == pl.dev,
      "strip_rm: x must be contiguous BF16 [M, K] on the weight's device");
  const int m = static_cast<int>(x.size(0));
  TORCH_CHECK(m >= 1 && m <= 32, "strip_rm: M must be in 1..32, got ", m);
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "strip_rm: x must be 16-byte aligned");
  TORCH_CHECK(
      out.is_cuda() && out.dim() == 2 && out.is_contiguous() && out.size(0) == m && out.size(1) == pl.n &&
          out.device().index() == pl.dev && out.scalar_type() == (pl.out_f32 ? torch::kFloat32 : torch::kBFloat16),
      "strip_rm: out must be contiguous [M, N] of the plan's dtype");
  const c10::cuda::CUDAGuard guard(x.device());
  RP p;
  p.out = out.data_ptr();
  p.m = m;
  p.n = pl.n;
  p.nb = pl.nb;
  p.nx = pl.nx;
  p.xs = pl.xs;
  p.nch = pl.nch;
  p.wal = pl.wal;
  p.xb0 = std::min(m, 16);
  p.xb1 = std::max(m - 16, 0);
  p.stage = (pl.wal + pl.xs * 128 * m + 1023) & ~1023;
  p.nst = std::min(MAXST, RING / p.stage);
  p.out_f32 = pl.out_f32;
  TORCH_CHECK(p.nst >= 2, "strip_rm: fewer than 2 ring slots");
  if (x.data_ptr() != pl.xptr || m != pl.xm) {
    pl.x0 = make_map(x.data_ptr(), p.xb0, pl.k, p.xb0, pl.xs);
    pl.x1 =
        p.xb1
            ? make_map(
                  reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()) + (int64_t)16 * pl.k, p.xb1, pl.k, p.xb1, pl.xs)
            : pl.x0;
    pl.xptr = x.data_ptr();
    pl.xm = m;
  }
  cudaStream_t s = at::cuda::getCurrentCUDAStream();
  visit(m > 16 ? 2 : 1, pl.wn, pl.tpw, [&](auto c) { launch(c, pl, p, s); });
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("moe", &moe);
  m.def("moe_prefill", &moe_prefill);
  m.def("strip_rm_plan", &strip_rm_plan);
  m.def("strip_rm_run", &strip_rm_run);
  m.def("wait_ranks", &wait_ranks);
  m.def("dispatch_push", &dispatch_push);
  m.def("combine_push", &combine_push);
  m.def("bcast_rows", &bcast_rows);
  m.def("xbar", &xbar);
  m.def("sum_slots", &sum_slots);
  m.def("take_sums", &take_sums);
  m.def("sattn", &sattn);
  m.def("sffn", &sffn);
  m.def("attn_boundary", &attn_boundary);
  m.def("ffn_boundary", &ffn_boundary);
  m.def("routing", &routing);
  m.def("routing_decode", &routing_decode);
  m.def("combine", &combine);
  m.def("dense_kv", &dense_kv);
  m.def("pack_slots", &pack_slots);
  m.def("silu_mul", &silu_mul);
}
