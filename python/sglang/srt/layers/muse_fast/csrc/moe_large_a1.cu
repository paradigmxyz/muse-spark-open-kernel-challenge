






namespace mla1 {
using mf::asb;
using mf::asu;
using mf::bulk_load;
using mf::fence_proxy_async_smem;
using mf::mbar_arrive;
using mf::mbar_expect_tx;
using mf::mbar_init;
using mf::mbar_wait;
using mf::policy_evict_first;
using mf::policy_evict_last;
using mf::prmt;
using mf::smem_u32;
using mf::wg_commit;
using mf::wg_fence;
using mf::wg_wait;
constexpr int H = 4096;
constexpr int MMAX = 512;
constexpr int NCHUNK = MMAX / 32;
constexpr int SSR = 16;
constexpr int SYNC_BANK = 8192;
constexpr int SYNC_CNT2 = 1024;
constexpr int SYNC_WORK = 1025;
constexpr int SYNC_XT = 1026;
constexpr int SYNC_ZERO = 1032;
constexpr int SYNC_TICKET = 16382;
constexpr int SYNC_INTS = 16384;

struct Params {
  const __nv_bfloat16* x;
  const int* ids;
  const float* tw;
  const uint8_t* w13;
  const uint8_t* w2;
  const float* gs13;
  const float* gs2;
  const float* w1;
  __nv_bfloat16* inter;
  __nv_bfloat16* y;
  __nv_bfloat16* out;
  int* sync;
  float* ss;
  const int* nvalid;
  int M;
  int local_start;
  float scale_fix;
  mf::Ar2 ar2;
};

DEV bool mbar_test(uint32_t a, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(a), "r"(parity) : "memory");
  return ok != 0;
}
DEV void prefetch_l2(const void* src, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"(bytes) : "memory");
}
DEV void red_release_add(int* ptr, int v) { mf::red_release_gpu_add(ptr, v); }
DEV int ld_acquire(const int* ptr) { return mf::ld_acquire_gpu(ptr); }
DEV void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}
DEV void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEV uint32_t opaque_u32(uint32_t x) { uint32_t r; asm volatile("mov.b32 %0, %1;" : "=r"(r) : "r"(x)); return r; }
DEV void lds128(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d, uint32_t addr) {
  asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr));
}
DEV void lds64(uint32_t& a, uint32_t& b, uint32_t addr) {
  asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];" : "=r"(a), "=r"(b) : "r"(addr));
}
DEV void sts128(uint32_t addr, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" ::"r"(addr), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}

DEV float ssum(const float* ss, int pk) {
  const float4* s = reinterpret_cast<const float4*>(ss + (size_t)pk * SSR);
  const float4 a = __ldcg(s), b = __ldcg(s + 1), c = __ldcg(s + 2), d = __ldcg(s + 3);
  return (((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w))) + (((c.x + c.y) + (c.z + c.w)) + ((d.x + d.y) + (d.z + d.w)));
}






#define SH(x, s) ((x) << (s))
template <bool FAST>
DEV void dequant_mw(int WHICH, uint32_t q0, uint32_t q1, uint32_t sp, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  const uint32_t M = 0x81C081C0u;
  uint32_t t0, t1, t2, t3;
  if (WHICH == 0) {
    t0 = SH(q0, 6) & M;
    t1 = SH(__funnelshift_r(q0, q0, 6), 2) & M;
    t2 = q0 & M;
    t3 = prmt(__funnelshift_r(q0, q0, 6), q1, 0x6341) & M;
  } else {
    t0 = SH(__funnelshift_r(q1, q1, 6), 4) & M;
    t1 = SH(q1, 4) & M;
    t2 = __funnelshift_r(q1, q1, 6) & M;
    t3 = (__funnelshift_r(q0, q0, 6) & 0x01800180u) | (q1 & 0x80408040u);
  }
  __nv_bfloat162 s = asb(sp);
  __nv_bfloat162 slo = __low2bfloat162(s), shi = __high2bfloat162(s);
  if (!FAST) {
    const __nv_bfloat162 c100 = asb(0x71807180u);
    a0 = asu(__hmul2(__hmul2(asb(t0), c100), slo));
    a1 = asu(__hmul2(__hmul2(asb(t1), c100), shi));
    a2 = asu(__hmul2(__hmul2(asb(t2), c100), slo));
    a3 = asu(__hmul2(__hmul2(asb(t3), c100), shi));
  } else {
    a0 = asu(__hmul2(asb(t0), slo));
    a1 = asu(__hmul2(asb(t1), shi));
    a2 = asu(__hmul2(asb(t2), slo));
    a3 = asu(__hmul2(asb(t3), shi));
  }
}



template <bool FAST>
DEV uint32_t scale_pair(uint32_t s0, uint32_t s1, int kb) {
  const uint32_t sel = (uint32_t)kb | ((8u | kb) << 4) | ((4u + kb) << 8) | ((8u | kb) << 12);
  const uint32_t pr = prmt(s0, s1, sel);
  if (FAST) return pr * 16u + 0x77007700u;

  const uint32_t v = ((pr & 0x007F007Fu) << 4) | ((pr & 0x00800080u) << 8);
  return asu(__hmul2(asb(v), asb(0x7F007F00u)));
}


template <int NTH>
DEV int phase_d_chunks(int M, int G) {
  int chunks = 1;
  while (chunks < 8 && M * chunks * 2 <= G) chunks *= 2;
  return chunks;
}

DEV void phase_d_tables(const Params& p, const int* off, const int* cpre, const uint32_t* cbal, int* dpk, float* dgk,
                        int lane, int G, int cta, int nv) {
  const int M = p.M, ls = p.local_start;
  const int chunks = phase_d_chunks<0>(M, G);
  for (int idx = lane; idx < 64; idx += 32) {
    const int i = idx >> 3, k = idx & 7;
    const int item = cta + i * G;
    int pk = -1;
    float gk = 0.f;
    if (item < M * chunks) {
      const int t = item / chunks;
      const unsigned le = (unsigned)(__ldcg(p.ids + t * 8 + k) - ls);
      if (le < 32u && t < nv) {
        const int c = t >> 5;
        pk = off[le] + cpre[c * 32 + le] + __popc(cbal[c * 32 + le] & ((1u << (t & 31)) - 1u));
        gk = __ldcg(p.tw + t * 8 + k);
      }
    }
    dpk[idx] = pk;
    dgk[idx] = gk;
  }
}






template <int NTH>
DEV void phase_d(const Params& p, const int* off, const int* cpre, const uint32_t* cbal, const int* dpk,
                 const float* dgk, int tid, int G, int cta, float* scf, int nv) {
  const int M = p.M, ls = p.local_start;
  const int chunks = phase_d_chunks<0>(M, G);
  const int cols = H / chunks;
  const int nitems = M * chunks;
  if (cta >= nitems) return;
  constexpr int NJ = H / (NTH * 4);
  for (int item = cta, ii = 0; item < nitems; item += G, ++ii) {
    const int t = item / chunks, c0 = (item - t * chunks) * cols;
    int pk[8];
    float gk[8];
    if (ii < 8) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        pk[k] = dpk[ii * 8 + k];
        gk[k] = pk[k] >= 0 ? dgk[ii * 8 + k] : 0.f;
      }
    } else {
      const int c = t >> 5;
      const uint32_t below = (1u << (t & 31)) - 1u;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const unsigned le = (unsigned)(__ldcg(p.ids + t * 8 + k) - ls);
        pk[k] = -1;
        gk[k] = 0.f;
        if (le < 32u && t < nv) {
          pk[k] = off[le] + cpre[c * 32 + le] + __popc(cbal[c * 32 + le] & below);
          gk[k] = __ldcg(p.tw + t * 8 + k);
        }
      }
    }
    uint2 yr[NJ][8];
    float4 wr[NJ];
#pragma unroll
    for (int jj = 0; jj < NJ; ++jj) {
      const int j = c0 + tid * 4 + jj * NTH * 4;
      const bool ok = j < c0 + cols;
#pragma unroll
      for (int k = 0; k < 8; ++k)
        yr[jj][k] = ok && pk[k] >= 0 ? __ldcg(reinterpret_cast<const uint2*>(p.y + (size_t)pk[k] * H + j)) : make_uint2(0u, 0u);
      wr[jj] = ok ? __ldcg(reinterpret_cast<const float4*>(p.w1 + j)) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    if (ii == 0) {
      if (tid < 32) {
        const int item0 = cta + (tid >> 3) * G, pkk = dpk[tid];
        float cf0 = 0.f;
        if (item0 < nitems && pkk >= 0) cf0 = dgk[tid] * rsqrtf(ssum(p.ss, pkk) * (1.f / H) + 1e-8f);
        scf[tid] = cf0;
      }
      asm volatile("bar.sync 1, %0;" ::"n"(NTH) : "memory");
    }
    float cf[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      if (ii < 4) cf[k] = scf[ii * 8 + k];
      else cf[k] = pk[k] >= 0 ? gk[k] * rsqrtf(ssum(p.ss, pk[k]) * (1.f / H) + 1e-8f) : 0.f;
    }
#pragma unroll
    for (int jj = 0; jj < NJ; ++jj) {
      const int j = c0 + tid * 4 + jj * NTH * 4;
      if (j >= c0 + cols) continue;
      float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const float2 lo = __bfloat1622float2(asb(yr[jj][k].x)), hi = __bfloat1622float2(asb(yr[jj][k].y));
        o.x += cf[k] * lo.x; o.y += cf[k] * lo.y; o.z += cf[k] * hi.x; o.w += cf[k] * hi.y;
      }
      o.x *= wr[jj].x; o.y *= wr[jj].y; o.z *= wr[jj].z; o.w *= wr[jj].w;
      uint2 pk2;
      pk2.x = asu(__floats2bfloat162_rn(o.x, o.y));
      pk2.y = asu(__floats2bfloat162_rn(o.z, o.w));
      if (p.ar2.mc) mf::ar2_st8(p.ar2, *p.ar2.ph & 1, M, t, j, pk2);
      else *reinterpret_cast<uint2*>(p.out + (size_t)t * H + j) = pk2;
    }
  }
}




template <int NTH>
DEV void phase_d_l(const Params& p, const int* dpk, const float* dgk, int tid, int G, int cta, float* scf) {
  static_assert(NTH * 8 == H, "8 columns per thread");
  const int M = p.M, j = tid * 8;
  const float4 wa = __ldcg(reinterpret_cast<const float4*>(p.w1 + j)), wb = __ldcg(reinterpret_cast<const float4*>(p.w1 + j + 4));
  for (int t = cta, ii = 0; t < M; t += G, ++ii) {
    uint4 yv[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int pk = dpk[ii * 8 + k];
      yv[k] = pk >= 0 ? __ldcg(reinterpret_cast<const uint4*>(p.y + (size_t)pk * H + j)) : make_uint4(0u, 0u, 0u, 0u);
    }
    if (ii == 0) {
      if (tid < 32) {
        const int pkk = dpk[tid];
        float cf0 = 0.f;
        if (cta + (tid >> 3) * G < M && pkk >= 0) cf0 = dgk[tid] * rsqrtf(ssum(p.ss, pkk) * (1.f / H) + 1e-8f);
        scf[tid] = cf0;
      }
      asm volatile("bar.sync 1, %0;" ::"n"(NTH) : "memory");
    }
    float o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float cf = scf[ii * 8 + k];
      const uint32_t w4[4] = {yv[k].x, yv[k].y, yv[k].z, yv[k].w};
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float2 f = __bfloat1622float2(asb(w4[q]));
        o[2 * q] += cf * f.x;
        o[2 * q + 1] += cf * f.y;
      }
    }
    const float w8[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
    uint32_t r[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) r[q] = mf::pack_bf16(o[2 * q] * w8[2 * q], o[2 * q + 1] * w8[2 * q + 1]);
    if (p.ar2.mc) mf::ar2_st16(p.ar2, *p.ar2.ph & 1, M, t, j, make_uint4(r[0], r[1], r[2], r[3]));
    else *reinterpret_cast<uint4*>(p.out + (size_t)t * H + j) = make_uint4(r[0], r[1], r[2], r[3]);
  }
}

constexpr int LKC = 64;
constexpr int LNMAX = 128;
constexpr int LW_BYTES = 16 * 576;
constexpr int LX_BYTES = 16640;


DEV constexpr int lxrs(int n) { return (n <= 8 ? 16 : 8) * 128 + 16; }
constexpr int LWE = 8;
constexpr int LNWS = 2;
constexpr int LNXS = 4;
constexpr int LNCW = 16;
constexpr int LTHREADS = (LNCW + 4) * 32;
constexpr int L1RB = 32, L2RB = 16;



#define A1_D4(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3])
#define A1_D8(i) A1_D4(i), A1_D4(i + 4)
#define A1_D16(i) A1_D8(i), A1_D8(i + 8)
#define A1_A(k) "r"(a[k][0]), "r"(a[k][1]), "r"(a[k][2]), "r"(a[k][3])
#define A1_G0 "%0,%1,%2,%3,%4,%5,%6,%7"
#define A1_G1 ",%8,%9,%10,%11,%12,%13,%14,%15"
#define A1_G2 ",%16,%17,%18,%19,%20,%21,%22,%23"
#define A1_G3 ",%24,%25,%26,%27,%28,%29,%30,%31"
#define A1_G4 ",%32,%33,%34,%35,%36,%37,%38,%39"
#define A1_G5 ",%40,%41,%42,%43,%44,%45,%46,%47"
#define A1_G6 ",%48,%49,%50,%51,%52,%53,%54,%55"
#define A1_G7 ",%56,%57,%58,%59,%60,%61,%62,%63"
#define A1_WGX4(NN, ACC, B0, B1, B2, B3, ...)                                                                  \
  template <> DEV void wgmma_x4<NN>(float* d, const uint32_t(&a)[4][4], uint64_t d0, uint64_t d1, uint64_t d2, \
                                    uint64_t d3) {                                                             \
    asm volatile("wgmma.fence.sync.aligned;\n"                                                                 \
                 "wgmma.mma_async.sync.aligned.m64n" #NN "k16.f32.bf16.bf16 {" ACC "}, " B0 ", 1, 1, 1, 0;\n"  \
                 "wgmma.mma_async.sync.aligned.m64n" #NN "k16.f32.bf16.bf16 {" ACC "}, " B1 ", 1, 1, 1, 0;\n"  \
                 "wgmma.mma_async.sync.aligned.m64n" #NN "k16.f32.bf16.bf16 {" ACC "}, " B2 ", 1, 1, 1, 0;\n"  \
                 "wgmma.mma_async.sync.aligned.m64n" #NN "k16.f32.bf16.bf16 {" ACC "}, " B3 ", 1, 1, 1, 0;\n"  \
                 "wgmma.commit_group.sync.aligned;\n"                                                          \
                 : __VA_ARGS__                                                                                 \
                 : A1_A(0), A1_A(1), A1_A(2), A1_A(3), "l"(d0), "l"(d1), "l"(d2), "l"(d3)                      \
                 : "memory");                                                                                  \
  }
template <int N>
DEV void wgmma_x4(float* d, const uint32_t (&a)[4][4], uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3);
A1_WGX4(32, A1_G0 A1_G1, "{%16,%17,%18,%19}, %32", "{%20,%21,%22,%23}, %33",
        "{%24,%25,%26,%27}, %34", "{%28,%29,%30,%31}, %35", A1_D16(0))
A1_WGX4(48, A1_G0 A1_G1 A1_G2, "{%24,%25,%26,%27}, %40", "{%28,%29,%30,%31}, %41",
        "{%32,%33,%34,%35}, %42", "{%36,%37,%38,%39}, %43", A1_D16(0), A1_D8(16))
A1_WGX4(64, A1_G0 A1_G1 A1_G2 A1_G3, "{%32,%33,%34,%35}, %48", "{%36,%37,%38,%39}, %49",
        "{%40,%41,%42,%43}, %50", "{%44,%45,%46,%47}, %51", A1_D16(0), A1_D16(16))
A1_WGX4(80, A1_G0 A1_G1 A1_G2 A1_G3 A1_G4, "{%40,%41,%42,%43}, %56", "{%44,%45,%46,%47}, %57",
        "{%48,%49,%50,%51}, %58", "{%52,%53,%54,%55}, %59", A1_D16(0), A1_D16(16),
        A1_D8(32))
A1_WGX4(96, A1_G0 A1_G1 A1_G2 A1_G3 A1_G4 A1_G5, "{%48,%49,%50,%51}, %64",
        "{%52,%53,%54,%55}, %65", "{%56,%57,%58,%59}, %66", "{%60,%61,%62,%63}, %67",
        A1_D16(0), A1_D16(16), A1_D16(32))
A1_WGX4(112, A1_G0 A1_G1 A1_G2 A1_G3 A1_G4 A1_G5 A1_G6, "{%56,%57,%58,%59}, %72",
        "{%60,%61,%62,%63}, %73", "{%64,%65,%66,%67}, %74", "{%68,%69,%70,%71}, %75",
        A1_D16(0), A1_D16(16), A1_D16(32), A1_D8(48))
A1_WGX4(128, A1_G0 A1_G1 A1_G2 A1_G3 A1_G4 A1_G5 A1_G6 A1_G7, "{%64,%65,%66,%67}, %80",
        "{%68,%69,%70,%71}, %81", "{%72,%73,%74,%75}, %82", "{%76,%77,%78,%79}, %83",
        A1_D16(0), A1_D16(16), A1_D16(32), A1_D16(48))

DEV void bar_lcons() { asm volatile("bar.sync 1, %0;" ::"n"(LNCW * 32) : "memory"); }

struct LSmem {
  static constexpr int OFF_W = 0;
  static constexpr int OFF_X = OFF_W + LNWS * LWE * LW_BYTES;
  static constexpr int OFF_PAIRS = OFF_X + LNXS * LX_BYTES;
  static constexpr int OFF_TOKL = OFF_PAIRS + LNCW * 512;
  static constexpr int OFF_TOKMASK = OFF_TOKL + LNMAX * 4;
  static constexpr int OFF_CBAL = OFF_TOKMASK + MMAX * 4;
  static constexpr int OFF_CPRE = OFF_CBAL + NCHUNK * 32 * 4;
  static constexpr int OFF_MISC = OFF_CPRE + NCHUNK * 32 * 4;
  static constexpr int OFF_BAR = OFF_MISC + 4 * 512;
  static constexpr int TOTAL = OFF_BAR + 8 * (2 * LNWS + 2 * LNXS + 4 + 4);
};

DEV int lbucket(int n) {
  return n <= 8 ? 8 : n <= 16 ? 16 : n <= 32 ? 32 : n <= 48 ? 48 : n <= 64 ? 64 : n <= 80 ? 80 : n <= 96 ? 96 : n <= 112 ? 112 : 128;
}



struct LRing {
  int we, wph, xs, xph;
};


DEV constexpr int lxc(int n) { return n <= 8 ? 16 : n <= 16 ? 8 : n <= 32 ? 4 : n <= 64 ? 2 : 1; }





constexpr int LDBL = 32;
static_assert(LDBL <= 64, "double GEMM1 units: consumer cases 33 / 49 / 65 only");

DEV bool ldbl(bool on, bool g2, int n) { return on && !g2 && n > 16 && n <= LDBL; }
DEV int lrot(int rb, int xc, bool dbl) { return dbl ? ((rb >> 1) * LWE) & 63 : (rb * max(LWE, xc)) & 63; }
static_assert(L1RB % 2 == 0 && LWE % 2 == 0 && (LWE / 2) % 4 == 0, "rowblock pairs; half entries hold whole token slots");

template <int N, bool FAST>
DEV void lunit_mma(float* acc, LRing& R, int kc0, int kc1, uint32_t wfull, uint32_t wempty, uint32_t xfull,
                   uint32_t xempty, const uint8_t* smem, uint32_t smem_base, int warp, int lane) {
  constexpr int XC = lxc(N);
  const int g8 = lane >> 2;
#pragma unroll
  for (int i = 0; i < N / 2; ++i) acc[i] = 0.f;
#pragma unroll 1
  for (int e4 = kc0 / LWE; e4 < kc1 / LWE; ++e4) {
    { mbar_wait(wfull + 8 * R.we, R.wph); }
    const uint8_t* wq = smem + LSmem::OFF_W + R.we * (LWE * LW_BYTES) + warp * 512 + lane * 16;
    const uint8_t* ws = smem + LSmem::OFF_W + R.we * (LWE * LW_BYTES) + 8192 + warp * 64 + g8 * 8;
#pragma unroll
    for (int sub = 0; sub < LWE; ++sub) {
      const int j = (e4 * LWE + sub) % XC;
      const uint4 q = *reinterpret_cast<const uint4*>(wq + sub * LW_BYTES);
      const uint2 sw = *reinterpret_cast<const uint2*>(ws + sub * LW_BYTES);
      if (sub == LWE - 1) {

        fence_proxy_async_smem();
        __syncwarp();
        if (lane == 0) mbar_arrive(wempty + 8 * R.we);
      }
      if (j == 0) {
        mbar_wait(xfull + 8 * R.xs, R.xph);

      }
      const uint32_t xs = smem_base + LSmem::OFF_X + R.xs * LX_BYTES + j * (N * 128);
      const uint64_t dbase = (uint64_t)((xs & 0x3FFFF) >> 4) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32);
      {
        const uint32_t qq[4] = {q.x, q.y, q.z, q.w};
        uint32_t a[4][4];
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
          dequant_mw<FAST>(kk & 1, qq[kk & ~1], qq[kk | 1], scale_pair<FAST>(sw.x, sw.y, kk), a[kk][0], a[kk][1], a[kk][2], a[kk][3]);
        wgmma_x4<N>(acc, a, dbase, dbase + 16, dbase + 32, dbase + 48);
        wg_wait<0>();
      }
      if (j == XC - 1) {
        __syncwarp();
        if (lane == 0) mbar_arrive(xempty + 8 * R.xs);
        if (++R.xs == LNXS) { R.xs = 0; R.xph ^= 1; }
      }
    }
    if (++R.we == LNWS) { R.we = 0; R.wph ^= 1; }
  }
}





template <int N, bool FAST>
DEV void lunit_mma2(float* acc, float* acc1, LRing& R, uint32_t wfull, uint32_t wempty, uint32_t xfull, uint32_t xempty,
                    const uint8_t* smem, uint32_t smem_base, int warp, int lane) {
  constexpr int XC = lxc(N);
  constexpr int HC = LWE / 2;
  static_assert(HC % XC == 0 && (64 / HC) % (2 * LNWS) == 0, "token slots inside a weight entry, whole ring rounds");
  const int g8 = lane >> 2;
#pragma unroll
  for (int i = 0; i < N / 2; ++i) acc[i] = acc1[i] = 0.f;
#pragma unroll 1
  for (int e4 = 0; e4 < 64 / HC; ++e4) {
    { mbar_wait(wfull + 8 * R.we, R.wph); }
    const uint8_t* wq = smem + LSmem::OFF_W + R.we * (LWE * LW_BYTES) + warp * 512 + lane * 16;
    const uint8_t* ws = smem + LSmem::OFF_W + R.we * (LWE * LW_BYTES) + 8192 + warp * 64 + g8 * 8;
#pragma unroll
    for (int sub = 0; sub < HC; ++sub) {
      const int j = sub % XC;
      const uint4 q0 = *reinterpret_cast<const uint4*>(wq + sub * LW_BYTES);
      const uint2 s0 = *reinterpret_cast<const uint2*>(ws + sub * LW_BYTES);
      const uint4 q1 = *reinterpret_cast<const uint4*>(wq + (HC + sub) * LW_BYTES);
      const uint2 s1 = *reinterpret_cast<const uint2*>(ws + (HC + sub) * LW_BYTES);
      if (sub == HC - 1) {

        fence_proxy_async_smem();
        __syncwarp();
        if (lane == 0) mbar_arrive(wempty + 8 * R.we);
      }
      if (j == 0) {
        mbar_wait(xfull + 8 * R.xs, R.xph);

      }
      const uint32_t xs = smem_base + LSmem::OFF_X + R.xs * LX_BYTES + j * (N * 128);
      const uint64_t dbase = (uint64_t)((xs & 0x3FFFF) >> 4) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32);
      {
        {
          const uint32_t qq[4] = {q0.x, q0.y, q0.z, q0.w};
          uint32_t a[4][4];
#pragma unroll
          for (int kk = 0; kk < 4; ++kk)
            dequant_mw<FAST>(kk & 1, qq[kk & ~1], qq[kk | 1], scale_pair<FAST>(s0.x, s0.y, kk), a[kk][0], a[kk][1], a[kk][2], a[kk][3]);
          wgmma_x4<N>(acc, a, dbase, dbase + 16, dbase + 32, dbase + 48);
          wg_wait<0>();
        }
        {
          const uint32_t qq[4] = {q1.x, q1.y, q1.z, q1.w};
          uint32_t a[4][4];
#pragma unroll
          for (int kk = 0; kk < 4; ++kk)
            dequant_mw<FAST>(kk & 1, qq[kk & ~1], qq[kk | 1], scale_pair<FAST>(s1.x, s1.y, kk), a[kk][0], a[kk][1], a[kk][2], a[kk][3]);
          wgmma_x4<N>(acc1, a, dbase, dbase + 16, dbase + 32, dbase + 48);
          wg_wait<0>();
        }
      }
      if (j == XC - 1) {
        __syncwarp();
        if (lane == 0) mbar_arrive(xempty + 8 * R.xs);
        if (++R.xs == LNXS) { R.xs = 0; R.xph ^= 1; }
      }
    }
    if (++R.we == LNWS) { R.we = 0; R.wph ^= 1; }
  }
}









DEV size_t ltile_base(const Params& p, int g, int p0) { return ((size_t)p.M * 8 + p0 + 8 * g) * H; }

DEV size_t ltile_x(const Params& p, int g, int p0) { return ((size_t)p.M * 16 + 512 + p0 + 8 * g) * H; }
template <int NB>
DEV void lunit_epi(const float* acc, const Params& p, bool g2, int p0, int rb, int warp, int g8, int t4, int n, float gsv,
                   float w0, float w8, float* ssp, int g, float* colp, int tid) {


  const float fix = p.scale_fix;
  const __nv_bfloat162 gsb2 = __bfloat162bfloat162(__float2bfloat16_rn(gsv));
  if (!g2 && NB >= 32) {
    const int ch = rb * 128 + warp * 8 + g8, n8 = (n + 7) & ~7;
    __nv_bfloat16* dst = p.inter + (size_t)p0 * H + ch;
    __nv_bfloat16* dt = p.inter + ltile_base(p, g, p0) + (size_t)(ch >> 6) * n8 * 64 + ((ch & 63) >> 3) * 64 + (ch & 7);
#pragma unroll
    for (int j = 0; j < NB / 8; ++j) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int col = 8 * j + 2 * t4 + h;
        if (col < n) {
          const float2 gu = __bfloat1622float2(__hmul2(__floats2bfloat162_rn(acc[4 * j + h] * fix, acc[4 * j + 2 + h] * fix), gsb2));
          const float gt = gu.x, up = gu.y;
          const __nv_bfloat16 v = __float2bfloat16_rn(__fdividef(gt, 1.f + __expf(-gt)) * up);
          dt[(col >> 3) * 512 + (col & 7) * 8] = v;
        }
      }
    }
    (void)dst;
  } else if (!g2) {
    __nv_bfloat16* dst = p.inter + (size_t)p0 * H + rb * 128 + warp * 8 + g8;
#pragma unroll
    for (int j = 0; j < NB / 8; ++j) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int col = 8 * j + 2 * t4 + h;
        if (col < n) {
          const float2 gu = __bfloat1622float2(__hmul2(__floats2bfloat162_rn(acc[4 * j + h] * fix, acc[4 * j + 2 + h] * fix), gsb2));
          const float gt = gu.x, up = gu.y;
          dst[(size_t)col * H] = __float2bfloat16_rn(__fdividef(gt, 1.f + __expf(-gt)) * up);
        }
      }
    }
  } else {


    constexpr int CS = NB <= 32 ? 32 : 128;
    float* const cp = NB <= 32 ? colp - (LSmem::OFF_PAIRS - LSmem::OFF_TOKMASK) / 4 : colp;
    const int row = rb * 256 + warp * 16 + g8;
    __nv_bfloat16* dst = p.y + (size_t)p0 * H + row;
#pragma unroll
    for (int j = 0; j < NB / 8; ++j) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int col = 8 * j + 2 * t4 + h;
        const float2 yy = __bfloat1622float2(__hmul2(__floats2bfloat162_rn(acc[4 * j + h] * fix, acc[4 * j + 2 + h] * fix), gsb2));
        const float y0 = yy.x, y8 = yy.y;
        if (col < n) {
          dst[(size_t)col * H] = __float2bfloat16_rn(y0);
          dst[(size_t)col * H + 8] = __float2bfloat16_rn(y8);
        }

        const float z0 = y0 * w0, z8 = y8 * w8;
        float q2 = z0 * z0 + z8 * z8;
        q2 += __shfl_xor_sync(0xffffffffu, q2, 4);
        q2 += __shfl_xor_sync(0xffffffffu, q2, 8);
        q2 += __shfl_xor_sync(0xffffffffu, q2, 16);
        if (g8 == 0) cp[warp * CS + col] = q2;
      }
    }

    bar_lcons();
    if (tid < n) {
      float sacc = 0.f;
#pragma unroll
      for (int w = 0; w < LNCW; ++w) sacc += cp[w * CS + tid];
      ssp[(size_t)(p0 + tid) * SSR + rb] = sacc;
    }
    if (NB > 32) bar_lcons();
  }
}









template <int NT, bool FAST>
DEV void lunit_mma_lean(float* acc, LRing& R, uint32_t wfull, uint32_t wempty, uint32_t xfull, uint32_t xempty,
                        uint32_t smem_base, int warp, int lane, uint8_t* pairs) {
  constexpr int N = NT * 8;
  constexpr int XC = lxc(N);
  static_assert(XC % LWE == 0 && XC / LWE <= 2 && LWE == 8, "token slots hold one or two whole weight entries");
  const int g8 = lane >> 2, kg = warp & 1, mt0 = warp & ~1;
  float c[2][NT][4];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int jn = 0; jn < NT; ++jn) c[i][jn][0] = c[i][jn][1] = c[i][jn][2] = c[i][jn][3] = 0.f;
  const uint32_t pu = smem_u32(pairs);
  const uint32_t wq0 = opaque_u32(smem_base + LSmem::OFF_W + kg * 4 * LW_BYTES + mt0 * 512 + lane * 16);

  const uint32_t ws0 = opaque_u32(smem_base + LSmem::OFF_W + (kg * 4 + ((lane >> 3) & 1)) * LW_BYTES + 8192 +
                                  (mt0 + (lane >> 4)) * 64 + (lane & 7) * 8);
  const uint32_t pst = opaque_u32(pu + lane * 16), pld = opaque_u32(pu + g8 * 16);
  constexpr int RS = lxrs(N);
  const uint32_t x0 = opaque_u32(smem_base + LSmem::OFF_X + (lane & 7) * RS + (lane >> 3) * 16 + kg * 4 * 128);
  static_assert(LNWS == 2 && (64 / LWE) % (2 * LNWS) == 0 && (64 / 16) % LNXS == 0, "ring positions repeat per unit");
  uint32_t wo = 0, wb = 0, wp = 0, xo = 0, xb = 0, xp = R.xph;
#pragma unroll 1
  for (int sl = 0; sl < 64 / XC; ++sl) {
    { mbar_wait(xfull + xb, xp); }
    const uint32_t tb = x0 + xo;
#pragma unroll 1
    do {
      { mbar_wait(wfull + wb, wp); }
      const uint32_t te = tb + (XC / LWE == 2 ? wb * (LWE * 128 / 8) : 0);
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        if (s % 2 == 0) {
          if (s) __syncwarp();
          {
            uint32_t s0, s1;
            lds64(s0, s1, ws0 + wo + s * LW_BYTES);
            sts128(pst, scale_pair<FAST>(s0, s1, 0), scale_pair<FAST>(s0, s1, 1), scale_pair<FAST>(s0, s1, 2),
                   scale_pair<FAST>(s0, s1, 3));
          }
          __syncwarp();
        }
        uint32_t q[2][4], sp[2][4];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          lds128(q[i][0], q[i][1], q[i][2], q[i][3], wq0 + wo + s * LW_BYTES + i * 512);
          lds128(sp[i][0], sp[i][1], sp[i][2], sp[i][3], pld + i * 256 + (s % 2) * 128);
        }
        uint32_t bl[2][NT][4];
        if (s == 3) {
#pragma unroll
          for (int kp = 0; kp < 2; ++kp)
#pragma unroll
            for (int jn = 0; jn < NT; ++jn)
              ldsm_x4(bl[kp][jn][0], bl[kp][jn][1], bl[kp][jn][2], bl[kp][jn][3], te + s * 128 + jn * (8 * RS) + kp * 64);
          const bool xlast = XC / LWE == 1 || wb != 0;
          fence_proxy_async_smem();
          __syncwarp();
          if (lane == 0) mbar_arrive(wempty + wb);
          if (lane == 0 && xlast) mbar_arrive(xempty + xb);
        }
        {
#pragma unroll
          for (int kp = 0; kp < 2; ++kp) {
            uint32_t a0[2][4], a1[2][4];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
              dequant_mw<FAST>(0, q[i][2 * kp], q[i][2 * kp + 1], sp[i][2 * kp], a0[i][0], a0[i][1], a0[i][2], a0[i][3]);
              dequant_mw<FAST>(1, q[i][2 * kp], q[i][2 * kp + 1], sp[i][2 * kp + 1], a1[i][0], a1[i][1], a1[i][2], a1[i][3]);
            }
#pragma unroll
            for (int jn = 0; jn < NT; ++jn) {
              uint32_t b0, b1, b2, b3;
              if (s == 3) {
                b0 = bl[kp][jn][0]; b1 = bl[kp][jn][1]; b2 = bl[kp][jn][2]; b3 = bl[kp][jn][3];
              } else {
                ldsm_x4(b0, b1, b2, b3, te + s * 128 + jn * (8 * RS) + kp * 64);
              }
#pragma unroll
              for (int i = 0; i < 2; ++i) {
                mma_bf16(c[i][jn], a0[i][0], a0[i][1], a0[i][2], a0[i][3], b0, b1);
                mma_bf16(c[i][jn], a1[i][0], a1[i][1], a1[i][2], a1[i][3], b2, b3);
              }
            }
          }
        }
      }
      wo ^= LWE * LW_BYTES;
      wb ^= 8;
      wp ^= (wb >> 3) ^ 1;
    } while (XC / LWE == 2 && wb != 0);
    xo += LX_BYTES;
    xb += 8;
    if (xb == 8 * LNXS) { xo = 0; xb = 0; xp ^= 1; }
  }
  R.xph = xp;



  const uint32_t ppart = pu + (kg ? -512 : 512) + lane * 16;
  const int bid = 4 + (warp >> 1);
#pragma unroll
  for (int jn = 0; jn < NT; ++jn) {
    float o[4], k[4];
#pragma unroll
    for (int z = 0; z < 4; ++z) { o[z] = kg ? c[0][jn][z] : c[1][jn][z]; k[z] = kg ? c[1][jn][z] : c[0][jn][z]; }
    if (jn) asm volatile("bar.sync %0, 64;" ::"r"(bid) : "memory");
    sts128(pst, __float_as_uint(o[0]), __float_as_uint(o[1]), __float_as_uint(o[2]), __float_as_uint(o[3]));
    asm volatile("bar.sync %0, 64;" ::"r"(bid) : "memory");
    uint32_t v0, v1, v2, v3;
    lds128(v0, v1, v2, v3, ppart);
    acc[4 * jn + 0] = k[0] + __uint_as_float(v0); acc[4 * jn + 1] = k[1] + __uint_as_float(v1);
    acc[4 * jn + 2] = k[2] + __uint_as_float(v2); acc[4 * jn + 3] = k[3] + __uint_as_float(v3);
  }
  asm volatile("bar.sync %0, 64;" ::"r"(bid) : "memory");
}






DEV void ldecode(int d, int U1, int P, int B, const int* gord, bool& g2, int& g, int& rb) {
  int j = d, v = -1;
  if (d >= P) {
    if (d < P + B) v = d - P;
    else if (d < U1 + B) j = d - B;
    else v = d - U1;
  }
  g2 = v >= 0;
  if (!g2) {
    g = gord[64 + j / L1RB];
    rb = j % L1RB;
  } else {
    g = gord[v / L2RB];
    rb = v % L2RB;
  }
}

template <bool FAST>
__global__ void __launch_bounds__(LTHREADS, 1) moe_kernel_l(Params p) {
  extern __shared__ __align__(1024) uint8_t smem[];
  uint32_t* tokmask = reinterpret_cast<uint32_t*>(smem + LSmem::OFF_TOKMASK);
  uint32_t* cbal = reinterpret_cast<uint32_t*>(smem + LSmem::OFF_CBAL);
  int* cpre = reinterpret_cast<int*>(smem + LSmem::OFF_CPRE);
  int* cnt = reinterpret_cast<int*>(smem + LSmem::OFF_MISC);
  int* off = cnt + 32;
  int* gbase = off + 33;
  int* flag = gbase + 33;
  int* dpk = flag + 8;
  float* dgk = reinterpret_cast<float*>(dpk + 64);
  int* uq = reinterpret_cast<int*>(dgk + 64);
  int* gexp = uq + 4;
  int* gsz = gexp + 64;
  int* gord = gsz + 64;
  int* pubg = gord + 128;
  volatile int* xstart = pubg + 4;
  int* const xd0 = pubg + 5;
  int* tokl = reinterpret_cast<int*>(smem + LSmem::OFF_TOKL);
  const uint32_t wfull = smem_u32(smem + LSmem::OFF_BAR);
  const uint32_t wempty = wfull + 8 * LNWS;
  const uint32_t xfull = wempty + 8 * LNWS;
  const uint32_t xempty = xfull + 8 * LNXS;
  const uint32_t uqfull = xempty + 8 * LNXS;
  const uint32_t pubbar = uqfull + 8 * 4;
  const uint32_t smem_base = smem_u32(smem);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int M = p.M, ls = p.local_start;
  const int nchunks = (M + 31) >> 5;

  if (tid == 0) {
    for (int s = 0; s < LNWS; ++s) {
      mbar_init(wfull + 8 * s, 1);
      mbar_init(wempty + 8 * s, LNCW);
    }
    for (int s = 0; s < LNXS; ++s) {
      mbar_init(xfull + 8 * s, 96);
      mbar_init(xempty + 8 * s, LNCW);
    }
    for (int s = 0; s < 4; ++s) mbar_init(uqfull + 8 * s, 1);
    for (int s = 0; s < 4; ++s) mbar_init(pubbar + 8 * s, LNCW);
    xstart[0] = 0;
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }

  mf::pdl_wait();
  mf::pdl_trigger();
  const int nv = p.nvalid ? min(M, *p.nvalid) : M;

  unsigned long long tk = 0;
  if (tid == LNCW * 32) tk = atomicAdd(reinterpret_cast<unsigned long long*>(p.sync + SYNC_TICKET), 1ull);

  if (tid == LNCW * 32 + 32)
    for (int r = blockIdx.x; r < M; r += gridDim.x) prefetch_l2(p.x + (size_t)r * H, H * 2);
  for (int t = tid; t < nchunks * 32; t += LTHREADS) {
    uint32_t m = 0;
    if (t < nv) {
      const int4* r = reinterpret_cast<const int4*>(p.ids + t * 8);
      const int4 v0 = __ldcg(r), v1 = __ldcg(r + 1);
      const int e[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const unsigned le = (unsigned)(e[k] - ls);
        if (le < 32u) m |= 1u << le;
      }
    }
    tokmask[t] = m;
  }
  __syncthreads();
  for (int c = warp; c < nchunks; c += LNCW + 4) {
    const uint32_t m = tokmask[c * 32 + lane];
    uint32_t mine = 0;
#pragma unroll
    for (int e = 0; e < 32; ++e) {
      const uint32_t b = __ballot_sync(0xffffffffu, (m >> e) & 1u);
      if (lane == e) mine = b;
    }
    cbal[c * 32 + lane] = mine;
  }
  __syncthreads();
  if (warp == 0) {
    int run = 0;
    for (int c = 0; c < nchunks; ++c) {
      cpre[c * 32 + lane] = run;
      run += __popc(cbal[c * 32 + lane]);
    }
    const int ng = (run + LNMAX - 1) / LNMAX;
    int so = run, sg = ng;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int a = __shfl_up_sync(0xffffffffu, so, d), b = __shfl_up_sync(0xffffffffu, sg, d);
      if (lane >= d) { so += a; sg += b; }
    }
    cnt[lane] = run;
    off[lane] = so - run;
    gbase[lane] = sg - ng;
    if (lane == 31) { off[32] = so; gbase[32] = sg; }



    gsz[lane] = 0;
    gsz[lane + 32] = 0;
    __syncwarp();
    for (int j = 0; j < ng; ++j) {
      gexp[sg - ng + j] = lane;
      gsz[sg - ng + j] = min(LNMAX, run - j * LNMAX);
    }
    __syncwarp();
    const int NGw = __shfl_sync(0xffffffffu, sg, 31);
    const int s0 = gsz[lane], s1 = gsz[lane + 32];
    int r0 = 0, r1 = 0;
#pragma unroll 4
    for (int h = 0; h < 32; ++h) {
      const int a = __shfl_sync(0xffffffffu, s0, h), b = __shfl_sync(0xffffffffu, s1, h);
      r0 += (a > s0 || (a == s0 && h < lane)) + (b > s0);
      r1 += (a >= s1) + (b > s1 || (b == s1 && h < lane));
    }
    auto pos1 = [&](int r) { return r < (NGw + 1) / 2 ? 2 * r : 2 * (NGw - 1 - r) + 1; };





    const int nb2 = __popc(__ballot_sync(0xffffffffu, s0 > 48)) + __popc(__ballot_sync(0xffffffffu, s1 > 48));
    const int n8 = __popc(__ballot_sync(0xffffffffu, s0 > 8)) + __popc(__ballot_sync(0xffffffffu, s1 > 8));
    const int KG = min(n8 - nb2, 4), SG = min(NGw - n8, max(0, ((int)gridDim.x - 16 * KG + (8)) >> 4));
    auto pos2 = [&](int r) {
      if (r < nb2) return r;
      if (r < nb2 + KG) return NGw - SG - KG + (r - nb2);
      if (r < n8) return r - KG;
      const int k = NGw - 1 - r;
      return n8 + k - (k < NGw - n8 - SG ? KG : 0);
    };
    if (lane < NGw) { gord[pos2(r0)] = lane; gord[64 + pos1(r0)] = lane; }
    if (lane + 32 < NGw) { gord[pos2(r1)] = lane + 32; gord[64 + pos1(r1)] = lane + 32; }
  }
  if (tid == LNCW * 32) flag[2] = (int)((tk / (unsigned long long)gridDim.x) & 1ull);
  __syncthreads();

  const int NG = gbase[32];
  const int G = gridDim.x, cta = blockIdx.x;
  const int U1 = NG * L1RB, U2 = NG * L2RB;
  const int bank = flag[2];
  int* const sy = p.sync + bank * SYNC_BANK;
  const int UT = U1 + U2;






  const int nbig = __popc(__ballot_sync(0xffffffffu, gsz[lane] > 48)) + __popc(__ballot_sync(0xffffffffu, gsz[lane + 32] > 48));
  const int H1 = (NG + 1) / 2;
  const int last1 = nbig == 0 ? 0 : nbig <= H1 ? 2 * (nbig - 1) : max(2 * (H1 - 1), 2 * (NG - 1 - H1) + 1);
  const int B2 = nbig * L2RB, P2 = max((2 * U1) / 3, (last1 + 1) * L1RB);


  const int ndbl = __popc(__ballot_sync(0xffffffffu, gsz[lane] > 16 && gsz[lane] <= LDBL)) +
                   __popc(__ballot_sync(0xffffffffu, gsz[lane + 32] > 16 && gsz[lane + 32] <= LDBL));
  const bool dblon = U1 - (L1RB / 2) * ndbl >= 3 * G;

  const int xtn = 16 * __reduce_add_sync(0xffffffffu, (gsz[lane] > 16 ? gsz[lane] : 0) + (gsz[lane + 32] > 16 ? gsz[lane + 32] : 0));





  bool pre1 = false;
  if (tid == LNCW * 32) xd0[0] = cta;
  if (tid == LNCW * 32 && cta < UT) {
    bool g2;
    int g, rb, d0 = cta;
    ldecode(cta, U1, P2, B2, gord, g2, g, rb);
    if (ldbl(dblon, g2, gsz[g]) && (rb & 1)) {
      d0 = G + atomicAdd(sy + SYNC_WORK, 1);
      xd0[0] = d0;
      g2 = true;
      if (d0 < UT) ldecode(d0, U1, P2, B2, gord, g2, g, rb);
    }
    const bool dbl0 = ldbl(dblon, g2, gsz[g]);
    if (!g2 && !(dbl0 && (rb & 1))) {
      pubg[0] = g | (dbl0 ? 256 : 0);
      uq[0] = d0;
      mbar_arrive(uqfull);
      const uint8_t* wsrc = p.w13 + ((size_t)gexp[g] * L1RB + rb) * 64 * LW_BYTES;
      const int rot = lrot(rb, lxc(lbucket(gsz[g])), dbl0);
      mbar_expect_tx(wfull, LWE * LW_BYTES);
      if (dbl0) {
        bulk_load(smem_base + LSmem::OFF_W, wsrc + (size_t)rot * LW_BYTES, (LWE / 2) * LW_BYTES, wfull, policy_evict_first());
        bulk_load(smem_base + LSmem::OFF_W + (LWE / 2) * LW_BYTES, wsrc + (size_t)(64 + rot) * LW_BYTES, (LWE / 2) * LW_BYTES,
                 wfull, policy_evict_first());
      } else {
        bulk_load(smem_base + LSmem::OFF_W, wsrc + (size_t)rot * LW_BYTES, LWE * LW_BYTES, wfull, policy_evict_first());
      }
      pre1 = true;
    }
  }

  if (warp >= LNCW) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;" ::: "memory");
    if (warp == LNCW) {

      if (lane == 0) {
        const uint64_t pol = policy_evict_first();
        int it = 0;


        int k1i = 0, k1p = 0;
        auto publish_ready = [&]() {
          while (k1p < k1i && mbar_test(pubbar + 8 * (k1p & 3), (k1p >> 2) & 1)) {
            const int pg = pubg[k1p & 3];
            red_release_add(sy + (pg & 255), (pg >> 8) ? 2 * LNCW : LNCW);
            ++k1p;
          }
        };
        auto wait_poll = [&](uint32_t bar, uint32_t par) {
          while (!mbar_test(bar, par)) {
            publish_ready();
            __nanosleep(32);
          }
        };
        for (int i = 0;; ++i) {


          int dn = xd0[0];
          bool g2 = false;
          int g = 0, rb = 0;


          for (bool grab = i != 0;; grab = true) {
            if (grab) dn = G + atomicAdd(sy + SYNC_WORK, 1);
            if (dn >= UT) break;
            ldecode(dn, U1, P2, B2, gord, g2, g, rb);
            if (!(ldbl(dblon, g2, gsz[g]) && (rb & 1))) break;
          }
          const int d = dn < UT ? dn : -1;
          if (d >= 0) {
            if (!g2) {
              while (k1i - k1p >= 4) {
                wait_poll(pubbar + 8 * (k1p & 3), (k1p >> 2) & 1);
                publish_ready();
              }
              pubg[k1i & 3] = g | (ldbl(dblon, g2, gsz[g]) ? 256 : 0);
              ++k1i;
            }
          }
          if (!(pre1 && i == 0)) {
            uq[i & 3] = d;
            mbar_arrive(uqfull + 8 * (i & 3));
          }
          if (d < 0) break;
          const int RBN = g2 ? L2RB : L1RB;
          const int e = gexp[g];
          const uint8_t* wsrc = (g2 ? p.w2 : p.w13) + ((size_t)e * RBN + rb) * 64 * LW_BYTES;


          const int nbk = lbucket(gsz[g]);
          const bool dbl = ldbl(dblon, g2, gsz[g]);
          const int rot = lrot(rb, lxc(nbk), dbl);
          for (int kc = 0; kc < 64; kc += dbl ? LWE / 2 : LWE, ++it) {
            if (pre1 && it == 0) continue;
            const int s = it % LNWS;
            wait_poll(wempty + 8 * s, ((it / LNWS) & 1) ^ 1);


            if (it == 1) while (xstart[0] < 3) __nanosleep(32);
            mbar_expect_tx(wfull + 8 * s, LWE * LW_BYTES);
            if (dbl) {

              bulk_load(smem_base + LSmem::OFF_W + s * LWE * LW_BYTES, wsrc + (size_t)((kc + rot) & 63) * LW_BYTES,
                       (LWE / 2) * LW_BYTES, wfull + 8 * s, pol);
              bulk_load(smem_base + LSmem::OFF_W + s * LWE * LW_BYTES + (LWE / 2) * LW_BYTES,
                       wsrc + (size_t)(64 + ((kc + rot) & 63)) * LW_BYTES, (LWE / 2) * LW_BYTES, wfull + 8 * s, pol);
            } else {
              bulk_load(smem_base + LSmem::OFF_W + s * LWE * LW_BYTES, wsrc + (size_t)((kc + rot) & 63) * LW_BYTES,
                       LWE * LW_BYTES, wfull + 8 * s, pol);
            }
          }

          if (nbk >= 64) {
            const int t = it - 2;
            wait_poll(wempty + 8 * (t % LNWS), (t / LNWS) & 1);
          }
        }
        while (k1p < k1i) {
          wait_poll(pubbar + 8 * (k1p & 3), (k1p >> 2) & 1);
          publish_ready();
        }
      }
    } else {



      const int lw = warp - (LNCW + 1);
      const uint64_t polx = policy_evict_last();
      int it = 0;
      bool xtok = false;
      for (int i = 0;; ++i) {
        mbar_wait(uqfull + 8 * (i & 3), (i >> 2) & 1);
        const int d = uq[i & 3];
        if (d < 0) break;
        bool g2;
        int g, rb;
        ldecode(d, U1, P2, B2, gord, g2, g, rb);
        const int e = gexp[g];
        const int lo = (g - gbase[e]) * LNMAX;
        const int n = min(LNMAX, cnt[e] - lo);
        const int p0 = off[e] + lo;

        asm volatile("bar.sync 2, 96;" ::: "memory");
        if (lw == 0) {
          if (!g2 && n <= 16) {
            for (int c = 0; c < nchunks; ++c) {
              const uint32_t b = cbal[c * 32 + e];
              if ((b >> lane) & 1u) {
                const int r = cpre[c * 32 + e] + __popc(b & ((1u << lane) - 1u)) - lo;
                if (r >= 0 && r < n) tokl[r] = c * 32 + lane;
              }
            }
          } else if (g2) {
            for (int r = lane; r < n; r += 32) tokl[r] = p0 + r;
          }
        }
        if (g2) {
          while (ld_acquire(sy + g) < L1RB * LNCW) __nanosleep(64);
          mf::fence_proxy_async_global();
        } else if (n > 16 && !xtok) {
          while (ld_acquire(sy + SYNC_XT) < (int)gridDim.x) __nanosleep(64);
          mf::fence_proxy_async_global();
          xtok = true;
        }
        asm volatile("bar.sync 2, 96;" ::: "memory");
        const __nv_bfloat16* base = g2 ? p.inter : p.x;
        const int nbk = lbucket(n), xc = lxc(nbk);
        const int rot = lrot(rb, xc, ldbl(dblon, g2, n));
        for (int kcs = 0; kcs < 64; kcs += xc, ++it) {
          const int s = it % LNXS;
          mbar_wait(xempty + 8 * s, ((it / LNXS) & 1) ^ 1);
          const uint32_t xs = smem_base + LSmem::OFF_X + s * LX_BYTES;
          if (nbk <= 16) {

            const uint32_t rl = xc * 128;
            if (lw == 0) {
              if (lane == 0) mbar_expect_tx(xfull + 8 * s, n * rl);
              __syncwarp();
              if (lane < n)
                bulk_load(xs + lane * lxrs(nbk), base + (size_t)tokl[lane] * H + ((kcs + rot) & 63) * LKC, rl, xfull + 8 * s, polx);
              if (lane != 0) mbar_arrive(xfull + 8 * s);
            } else {
              mbar_arrive(xfull + 8 * s);
            }
            if (it == 0) {
              __syncwarp();
              if (lane == 0) atomicAdd((int*)xstart, 1);
            }
            continue;
          }


          const uint32_t cb = ((n + 7) & ~7) * 128;
          if (lw == 0) {
            if (lane == 0) mbar_expect_tx(xfull + 8 * s, xc * cb);
            __syncwarp();
            if (lane < xc)
              bulk_load(xs + lane * (nbk * 128),
                       p.inter + (g2 ? ltile_base(p, g, p0) : ltile_x(p, g, p0)) + (size_t)(((kcs + rot) & 63) + lane) * (cb / 2),
                       cb, xfull + 8 * s, polx);
            if (lane != 0) mbar_arrive(xfull + 8 * s);
          } else {
            mbar_arrive(xfull + 8 * s);
          }
          if (it == 0) {
            __syncwarp();
            if (lane == 0) atomicAdd((int*)xstart, 1);
          }
        }
      }
    }
    return;
  }


  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;" ::: "memory");
  if (xtn) {




    for (int s = (int)(((long long)cta * xtn) / G) + warp, s1 = (int)(((long long)(cta + 1) * xtn) / G); s < s1; s += LNCW) {
      int g = 0, sb = s;
      for (;; ++g) {
        const int ns = gsz[g] > 16 ? gsz[g] * 16 : 0;
        if (sb < ns) break;
        sb -= ns;
      }
      const int e = gexp[g], lo = (g - gbase[e]) * LNMAX, r = sb >> 4, rank = lo + r;

      int c = 0;
      while (c + 1 < nchunks && cpre[(c + 1) * 32 + e] <= rank) ++c;
      const int tok = c * 32 + (int)__fns(cbal[c * 32 + e], 0, rank - cpre[c * 32 + e] + 1);
      const int ch = 4 * (sb & 15) + (lane >> 3), k8 = lane & 7, n8 = (gsz[g] + 7) & ~7;
      const uint4 v = __ldcg(reinterpret_cast<const uint4*>(p.x + (size_t)tok * H + ch * LKC + k8 * 8));
      *reinterpret_cast<uint4*>(p.inter + ltile_x(p, g, off[e] + lo) + (size_t)ch * n8 * 64 + (r >> 3) * 512 + k8 * 64 +
                                (r & 7) * 8) = v;
    }
    bar_lcons();
    if (tid == 0) {
      __threadfence();
      red_release_add(sy + SYNC_XT, 1);
    }
  }
  const int g8 = lane >> 2, t4 = lane & 3;
  uint8_t* lpairs = smem + LSmem::OFF_PAIRS + warp * 512;
  float* const colp = reinterpret_cast<float*>(smem + LSmem::OFF_PAIRS);
  LRing R = {0, 0, 0, 0};
  int n2done = 0, k1c = 0;
  constexpr int kc0 = 0, kc1 = 64;
  for (int i = 0;; ++i) {
    mbar_wait(uqfull + 8 * (i & 3), (i >> 2) & 1);
    const int d = uq[i & 3];
    if (d < 0) break;
    bool g2;
    int g, rb;
    ldecode(d, U1, P2, B2, gord, g2, g, rb);
    const int e = gexp[g];
    const int lo = (g - gbase[e]) * LNMAX;
    const int n = min(LNMAX, cnt[e] - lo);
    const int p0 = off[e] + lo;




    const int lz = (int)(opaque_u32((uint32_t)lane) >> 5);
    const float gsv = g2 ? p.gs2[e + lz] : p.gs13[e + lz];
    const int nb = lbucket(n);
    float pw0 = 0.f, pw8 = 0.f;
    if (g2) {
      const int row = rb * 256 + warp * 16 + g8;
      pw0 = __ldcg(p.w1 + row);
      pw8 = __ldcg(p.w1 + row + 8);
    }

#define LCASE(NB, CALL)                                                                       \
      {                                                                                       \
        float acc[NB / 2];                                                                    \
        CALL;                                                                                 \
        lunit_epi<NB>(acc, p, g2, p0, rb, warp, g8, t4, n, gsv, pw0, pw8, p.ss, g, colp, tid); \
      }                                                                                       \
      break;
#define LCASE2(NB)                                                                                              \
      {                                                                                                         \
        float acc[NB / 2], acc1[NB / 2];                                                                        \
        lunit_mma2<NB, FAST>(acc, acc1, R, wfull, wempty, xfull, xempty, smem, smem_base, warp, lane); \
        lunit_epi<NB>(acc, p, false, p0, rb, warp, g8, t4, n, gsv, pw0, pw8, p.ss, g, colp, tid);                \
        lunit_epi<NB>(acc1, p, false, p0, rb + 1, warp, g8, t4, n, gsv, pw0, pw8, p.ss, g, colp, tid);           \
      }                                                                                                         \
      break;
    switch (ldbl(dblon, g2, n) ? nb + 1 : nb) {
      case 33: LCASE2(32)
      case 8: LCASE(8, (lunit_mma_lean<1, FAST>(acc, R, wfull, wempty, xfull, xempty, smem_base, warp, lane, lpairs)))
      case 16: LCASE(16, (lunit_mma_lean<2, FAST>(acc, R, wfull, wempty, xfull, xempty, smem_base, warp, lane, lpairs)))


      case 32: LCASE(32, (lunit_mma<32, FAST>(acc, R, kc0, kc1, wfull, wempty, xfull, xempty, smem, smem_base, warp, lane)))
      case 64: LCASE(64, (lunit_mma<64, FAST>(acc, R, kc0, kc1, wfull, wempty, xfull, xempty, smem, smem_base, warp, lane)))
      case 48: LCASE(48, (lunit_mma<48, FAST>(acc, R, kc0, kc1, wfull, wempty, xfull, xempty, smem, smem_base, warp, lane)))
      case 80: LCASE(80, (lunit_mma<80, FAST>(acc, R, kc0, kc1, wfull, wempty, xfull, xempty, smem, smem_base, warp, lane)))
      case 96: LCASE(96, (lunit_mma<96, FAST>(acc, R, kc0, kc1, wfull, wempty, xfull, xempty, smem, smem_base, warp, lane)))
      case 112: LCASE(112, (lunit_mma<112, FAST>(acc, R, kc0, kc1, wfull, wempty, xfull, xempty, smem, smem_base, warp, lane)))
      default: LCASE(128, (lunit_mma<128, FAST>(acc, R, kc0, kc1, wfull, wempty, xfull, xempty, smem, smem_base, warp, lane)))
    }
#undef LCASE
#undef LCASE2
    {



      if (g2) {
        ++n2done;
      } else {
        __syncwarp();
        if (lane == 0) mbar_arrive(pubbar + 8 * (k1c & 3));
        ++k1c;
      }
    }
  }
  __syncwarp();
  if (lane == 0 && n2done > 0) red_release_add(sy + SYNC_CNT2, n2done);
  {


    int* const osy = p.sync + (bank ^ 1) * SYNC_BANK;
    for (int i = cta + tid * G; i < SYNC_ZERO; i += LNCW * 32 * G) osy[i] = 0;
  }



  if (warp == 1) phase_d_tables(p, off, cpre, cbal, dpk, dgk, lane, gridDim.x, blockIdx.x, nv);
  if (tid == 0) {
    while (ld_acquire(sy + SYNC_CNT2) < U2 * LNCW) __nanosleep(32);
  }
  bar_lcons();
  constexpr int NCT_L = LNCW * 32;


  if (2 * M > G && M <= 4 * G) phase_d_l<NCT_L>(p, dpk, dgk, tid, G, cta, reinterpret_cast<float*>(smem + LSmem::OFF_PAIRS));
  else phase_d<NCT_L>(p, off, cpre, cbal, dpk, dgk, tid, G, cta, reinterpret_cast<float*>(smem + LSmem::OFF_PAIRS), nv);
}

}




void mla1_moe(torch::Tensor pn, torch::Tensor ids, torch::Tensor tw, int64_t ls, torch::Tensor w13p, torch::Tensor w2p,
              torch::Tensor gs13, torch::Tensor gs2, bool fast, torch::Tensor post_w, torch::Tensor out,
              std::optional<torch::Tensor> nv, torch::Tensor state, torch::Tensor work, int64_t ar2_mc,
              std::optional<torch::Tensor> ar2_ph, int64_t ar2_half, int64_t rank) {
  using namespace mla1;
  const int T = (int)pn.size(0);
  TORCH_CHECK(T > 0 && T <= MMAX && pn.size(1) == 4096 && pn.is_contiguous() && ids.is_contiguous() &&
                  tw.is_contiguous() && out.is_contiguous() && ids.size(0) == T && ids.size(1) == 8 && tw.size(0) == T &&
                  tw.size(1) == 8 && out.size(0) == T && out.size(1) == 4096 && post_w.numel() == 4096 &&
                  post_w.is_contiguous(),
              "moe_large_a1: bad shapes");
  TORCH_CHECK(pn.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16 && ids.scalar_type() == at::kInt &&
                  tw.scalar_type() == at::kFloat && post_w.scalar_type() == at::kFloat &&
                  (!nv.has_value() || nv->scalar_type() == at::kInt),
              "moe_large_a1: bad dtypes");
  TORCH_CHECK(w13p.size(0) == 32 && w13p.size(1) == L1RB && w2p.size(1) == L2RB && w13p.size(3) == 9216,
              "moe_large_a1: weights");
  TORCH_CHECK(state.numel() >= SYNC_INTS + 8 * MMAX * SSR && work.numel() >= (int64_t)(32 * T + 1024) * H,
              "moe_large_a1: small buffers");
  Params p;
  p.x = reinterpret_cast<const __nv_bfloat16*>(pn.data_ptr());
  p.ids = ids.data_ptr<int>();
  p.tw = tw.data_ptr<float>();
  p.w13 = w13p.data_ptr<uint8_t>();
  p.w2 = w2p.data_ptr<uint8_t>();
  p.gs13 = gs13.data_ptr<float>();
  p.gs2 = gs2.data_ptr<float>();
  p.w1 = post_w.data_ptr<float>();
  p.inter = reinterpret_cast<__nv_bfloat16*>(work.data_ptr());
  p.y = p.inter + (size_t)(24 * T + 1024) * H;
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.sync = state.data_ptr<int>();
  p.ss = reinterpret_cast<float*>(p.sync + SYNC_INTS);
  p.nvalid = nv.has_value() ? nv->data_ptr<int>() : nullptr;
  p.M = T;
  p.local_start = (int)ls;
  p.scale_fix = fast ? 256.f : 524288.f;
  p.ar2 = {reinterpret_cast<uint8_t*>(ar2_mc), ar2_ph.has_value() ? ar2_ph->data_ptr<int>() : nullptr, (uint32_t)ar2_half,
           (int)rank};
  TORCH_CHECK(!ar2_mc || p.ar2.ph, "moe_large_a1: AR2 push needs its phase counter");
  static const int nsm = mfh::num_sms();
  mfh::launch(fast ? moe_kernel_l<true> : moe_kernel_l<false>, dim3(nsm), dim3(LTHREADS), LSmem::TOTAL, true, p);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("moe_large_a1", &mla1_moe); }
