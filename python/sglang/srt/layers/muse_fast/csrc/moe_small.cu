





namespace mfs {
using namespace mf;

constexpr int H = 4096, NCW = 16, NCT = NCW * 32, WARP_PROD = NCW, WARP_EPI = NCW + 1, NEPI = 2;
constexpr int NTHREADS = (NCW + 1 + NEPI) * 32;
constexpr int NS = 3, UNIT = 36864, CODES = 32768, XS = 8192 + 16, U1E = 512, U2E = 256, MMAX = 64;

constexpr int W8 = 10, W16 = 15, SW1 = 2, SW2 = 3, SWD1 = 20, SWD2 = 30;


constexpr int SY_BANK = 128, SY_CNT2 = 64, SY_ZERO = 72, SY_CLAIM = 256, SY_INTS = 258;
constexpr int OFF_X = NS * UNIT, OFF_RED = OFF_X + 8 * XS, RED_BYTES = NCW * 16 * 8 * 4, OFF_PAIRS = OFF_RED + 2 * RED_BYTES;
constexpr int OFF_TOKM = OFF_PAIRS + NCW * 512, OFF_CBAL = OFF_TOKM + MMAX * 4, OFF_CPRE = OFF_CBAL + MMAX * 4;
constexpr int OFF_MISC = OFF_CPRE + MMAX * 4, OFF_NW = OFF_MISC + 4 * 400, OFF_BAR = OFF_NW + H * 4;
constexpr int SMEM = OFF_BAR + 8 * (2 * NS + 9);

struct Params {
  const __nv_bfloat16* x;
  const int* ids;
  const float* tw;
  const float* gs13;
  const float* gs2;
  const float* nw;
  __nv_bfloat16* inter;
  __nv_bfloat16* y;
  __nv_bfloat16* out;
  float* ssp;
  int* sync;
  const int* nvalid;
  int M, ls;
  float fix;
  Ar2 ar2;
};

DEV int ldr(const int* p) {
  int v;
  asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
DEV float ldrf(const float* p) {
  float v;
  asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
  return v;
}
DEV float rbf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
DEV void fence_acq_rel() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }
DEV void bar_consumers() { asm volatile("bar.sync 1, %0;" ::"n"(NCT) : "memory"); }
DEV uint32_t opaque_u32(uint32_t x) {
  uint32_t r;
  asm volatile("mov.b32 %0, %1;" : "=r"(r) : "r"(x));
  return r;
}
template <int N> DEV void ring_next(int& s, uint32_t& ph) {
  asm("{\n.reg .pred p;\nadd.s32 %0, %0, 1;\nsetp.eq.s32 p, %0, %2;\n@p mov.u32 %0, 0;\n@p xor.b32 %1, %1, 1;\n}\n"
      : "+r"(s), "+r"(ph)
      : "n"(N));
}

DEV uint32_t bit_transpose32(uint32_t v, int lane) {
  uint32_t mk = 0x0000FFFFu;
#pragma unroll
  for (int j = 16; j; j >>= 1, mk ^= mk << j) {
    const uint32_t x = __shfl_xor_sync(0xffffffffu, v, j);
    v = (lane & j) ? (v & ~mk) | ((x >> j) & mk) : (v & mk) | ((x << j) & ~mk);
  }
  return v;
}
DEV void lds128(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d, uint32_t addr) {
  asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr));
}
DEV void lds64(uint32_t& a, uint32_t& b, uint32_t addr) {
  asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];" : "=r"(a), "=r"(b) : "r"(addr));
}
DEV void sts128(uint32_t addr, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" ::"r"(addr), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}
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




template <bool FAST>
DEV void dequant2(int which, uint32_t q0, uint32_t q1, uint32_t sp, uint32_t& a0, uint32_t& a1, uint32_t& a2,
                  uint32_t& a3) {
  const uint32_t M = 0x81C081C0u;
  uint32_t t0, t1, t2, t3;
  if (which == 0) {
    t0 = (q0 << 6) & M;
    t1 = (__funnelshift_r(q0, q0, 6) << 2) & M;
    t2 = q0 & M;
    t3 = prmt(__funnelshift_r(q0, q0, 6), q1, 0x6341) & M;
  } else {
    t0 = (__funnelshift_r(q1, q1, 6) << 4) & M;
    t1 = (q1 << 4) & M;
    t2 = __funnelshift_r(q1, q1, 6) & M;
    t3 = (__funnelshift_r(q0, q0, 6) & 0x01800180u) | (q1 & 0x80408040u);
  }
  const __nv_bfloat162 s = asb(sp), slo = __low2bfloat162(s), shi = __high2bfloat162(s);
  if (!FAST) {
    const __nv_bfloat162 c100 = asb(0x71807180u);
    t0 = asu(__hmul2(asb(t0), c100));
    t1 = asu(__hmul2(asb(t1), c100));
    t2 = asu(__hmul2(asb(t2), c100));
    t3 = asu(__hmul2(asb(t3), c100));
  }
  a0 = asu(__hmul2(asb(t0), slo));
  a1 = asu(__hmul2(asb(t1), shi));
  a2 = asu(__hmul2(asb(t2), slo));
  a3 = asu(__hmul2(asb(t3), shi));
}

template <bool FAST>
DEV uint32_t scale_pair(uint32_t s0, uint32_t s1, int kb) {
  const uint32_t sel = (uint32_t)kb | ((8u | kb) << 4) | ((4u + kb) << 8) | ((8u | kb) << 12);
  const uint32_t pr = prmt(s0, s1, sel);
  if (FAST) return pr * 16u + 0x77007700u;
  const uint32_t v = ((pr & 0x007F007Fu) << 4) | ((pr & 0x00800080u) << 8);
  return asu(__hmul2(asb(v), asb(0x7F007F00u)));
}

DEV int rsplit(int c, int NGv, int UE, int S, int G) {
  const unsigned C = ((unsigned)c * (unsigned)(NGv * (UE + S))) / (unsigned)G;
  const int g = (int)(C / (unsigned)(UE + S)), o = (int)(C - (unsigned)g * (UE + S)) - S;
  return g * UE + max(o, 0);
}


struct Ev {
  int ng, nd, cost, cs, sg, NG, CS;
};
template <bool DUAL>
DEV Ev ev_make(int run) {
  constexpr int GT = DUAL ? 16 : 8;
  const int lane = threadIdx.x & 31;
  Ev v;
  v.ng = (run + GT - 1) / GT;
  v.nd = DUAL && v.ng > 0 ? v.ng - 1 + (run - (v.ng - 1) * GT > 8 ? 1 : 0) : 0;
  v.cost = v.nd * W16 + (v.ng - v.nd) * W8;
  v.cs = v.cost;
  v.sg = v.ng;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int a = __shfl_up_sync(0xffffffffu, v.cs, d), b = __shfl_up_sync(0xffffffffu, v.sg, d);
    if (lane >= d) { v.cs += a; v.sg += b; }
  }
  v.NG = __shfl_sync(0xffffffffu, v.sg, 31);
  v.CS = __shfl_sync(0xffffffffu, v.cs, 31);
  return v;
}


template <bool DUAL>
DEV int seg_start(const Ev& v, int c, int ph, int G) {
  const int UE = ph ? U2E : U1E;
  if (!DUAL) return rsplit(c, v.NG, UE, ph ? SW2 : SW1, G);
  const int S = ph ? SWD2 : SWD1, SP = W16 * UE + S, wl = v.nd == v.ng ? W16 : W8;
  const int C = (int)(((unsigned)c * (unsigned)(v.CS * UE + v.NG * S) + G - 1) / G);
  const uint32_t hit = __ballot_sync(0xffffffffu, v.ng > 0 && v.cs * UE + v.sg * S - wl >= C);
  const int rel = max(C - ((v.cs - v.cost) * UE + (v.sg - v.ng) * S), 0);
  int j = max(min(rel / SP, v.ng - 1), 0);
  const int r2 = max(rel - j * SP - S, 0);
  int t = j < v.nd ? (r2 + W16 - 1) / W16 : (r2 + W8 - 1) / W8;
  j = t >= UE ? j + 1 : j;
  t = t >= UE ? 0 : t;
  const int r = __shfl_sync(0xffffffffu, (v.sg - v.ng + j) * UE + t, (__ffs(hit) - 1) & 31);
  return hit ? r : v.NG * UE;
}

template <bool DUAL>
DEV int4 item_range(const Ev& ev, int v, int G) {
  if (v >= 2 * G) return make_int4(2, 0, 0, 0);
  const int ph = v >= G, c = v - ph * G;
  return make_int4(ph, seg_start<DUAL>(ev, c, ph, G), seg_start<DUAL>(ev, c + 1, ph, G), 0);
}

struct UnitIter {
  int e = 0;
  DEV int expert(const int* gbase, int g) {
    if (gbase[e + 1] <= g) {
      int lo = e, hi = 32;
      while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (gbase[mid] <= g) lo = mid; else hi = mid;
      }
      e = lo;
    }
    return e;
  }
};

DEV int pd_chunks(int T, int G) {
  int c = 1;
  while (c < 8 && T * c * 2 <= G) c *= 2;
  return c;
}

template <bool FAST, bool DUAL>
__global__ void __launch_bounds__(NTHREADS, 1)
    moe_small_kernel(const __grid_constant__ CUtensorMap mc1, const __grid_constant__ CUtensorMap ms1,
                     const __grid_constant__ CUtensorMap mc2, const __grid_constant__ CUtensorMap ms2, const Params p) {
  constexpr int GT = DUAL ? 16 : 8;
  extern __shared__ __align__(1024) uint8_t smem[];
  int4* qitem = reinterpret_cast<int4*>(smem + OFF_MISC);
  int* cnt = reinterpret_cast<int*>(smem + OFF_MISC) + 8;
  int* off = cnt + 32;
  int* gbase = off + 33;
  int* toklist = gbase + 33;
  int* flag = toklist + 16;
  volatile int* xissued = flag + 1;
  int* dpk = flag + 8;
  float* dgk = reinterpret_cast<float*>(dpk + 8);
  int* gcost = dpk + 16;
  uint32_t* tokmask = reinterpret_cast<uint32_t*>(smem + OFF_TOKM);
  uint32_t* cbal = reinterpret_cast<uint32_t*>(smem + OFF_CBAL);
  int* cpre = reinterpret_cast<int*>(smem + OFF_CPRE);
  const float* nws = reinterpret_cast<const float*>(smem + OFF_NW);
  float* redbase = reinterpret_cast<float*>(smem + OFF_RED);
  const uint32_t bar_full = smem_u32(smem + OFF_BAR), bar_empty = bar_full + 8 * NS;
  const uint32_t bar_redfull = bar_empty + 8 * NS, bar_redfree = bar_redfull + 16, bar_x = bar_redfree + 16;
  const uint32_t bar_qfull = bar_x + 8, bar_qempty = bar_qfull + 16;
  const uint32_t stage0 = smem_u32(smem), xbuf = smem_u32(smem + OFF_X);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, G = gridDim.x, cta = blockIdx.x;
  unsigned long long* claimp = reinterpret_cast<unsigned long long*>(p.sync + SY_CLAIM);


  if (warp == WARP_PROD && lane == 0) {
    for (int s = 0; s < NS; ++s) {
      mbar_init(bar_full + 8 * s, 1);
      mbar_init(bar_empty + 8 * s, NCW);
    }
    for (int b = 0; b < 2; ++b) {
      mbar_init(bar_redfull + 8 * b, NCT);
      mbar_init(bar_redfree + 8 * b, 32);
      mbar_init(bar_qfull + 8 * b, 1);
      mbar_init(bar_qempty + 8 * b, NCW + NEPI);
    }
    mbar_init(bar_x, 1);
    xissued[0] = 0;
    fence_barrier_init();
    prefetch_tma(&mc1);
    prefetch_tma(&ms1);
    prefetch_tma(&mc2);
    prefetch_tma(&ms2);
  }
  for (int i = tid; i < H / 4; i += NTHREADS)
    reinterpret_cast<float4*>(smem + OFF_NW)[i] = ld_coherent_f4(p.nw + 4 * i);
  pdl_wait();
  pdl_trigger();

  const int T = p.M, ls = p.ls;
  const int M = p.nvalid ? max(0, min(T, ldr(p.nvalid))) : T;
  const int nchunks = (M + 31) >> 5;
  if (tid == WARP_EPI * 32 + 32)
    for (int r = cta; r < M; r += G)
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p.x + (size_t)r * H), "r"(H * 2) : "memory");


  bool pre = false;
  int4 cur = make_int4(0, 0, 0, 0);
  long long base = 0;
  Ev ev{};
  uint32_t qps = 0, qpp = 0;
  auto push = [&](const int4& v) {
    if (lane == 0) {
      mbar_wait(bar_qempty + 8 * qps, qpp ^ 1);
      qitem[qps] = v;
      mbar_arrive(bar_qfull + 8 * qps);
    }
    qps ^= 1;
    qpp ^= qps == 0;
  };
  auto issue = [&](int ph, int e, int tile, uint32_t dst, uint32_t bar, uint64_t pol) {
    const int row = (e * (ph ? 16 : 32) + (tile >> 4)) * 64, m = tile & 15;
    mbar_expect_tx(bar, UNIT);
    tma_load_2d_hint(dst, ph ? &mc2 : &mc1, bar, m * 64, row, pol);
    tma_load_2d_hint(dst + CODES, ph ? &ms2 : &ms1, bar, 1024 + m * 8, row, pol);
  };
  if (warp == WARP_PROD) {
    unsigned long long c0 = 0;
    if (lane == 0) c0 = atomicAdd(claimp, 1ull);
    uint32_t m = 0;
    if (nchunks == 1 && lane < M) {
      const int4 v0 = ld_relaxed_v4(p.ids + lane * 8), v1 = ld_relaxed_v4(p.ids + lane * 8 + 4);
      const int e8[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
      for (int k = 0; k < 8; ++k)
        if ((unsigned)(e8[k] - ls) < 32u) m |= 1u << (e8[k] - ls);
    }
    c0 = __shfl_sync(0xffffffffu, c0, 0);
    const long long launch = (long long)(c0 / (unsigned long long)(3 * G));
    base = launch * 3 * G;
    if (lane == 0) flag[2] = (int)(launch & 1);
    if (nchunks == 1) {
      ev = ev_make<DUAL>(__popc(bit_transpose32(m, lane)));
      cur = item_range<DUAL>(ev, (int)((long long)c0 - base), G);
      push(cur);
      if (cur.x == 0 && cur.z > cur.y) {
        const int g = cur.y >> 9;
        const int e = __ffs(__ballot_sync(0xffffffffu, ev.sg - ev.ng <= g && g < ev.sg)) - 1;
        if (lane == 0) issue(0, e, cur.y & (U1E - 1), stage0, bar_full, policy_evict_first());
        pre = true;
      }
    } else {
      cur.w = (int)((long long)c0 - base);
    }
  }


  for (int t = tid; t < nchunks * 32; t += NTHREADS) {
    uint32_t m = 0;
    if (t < M) {
      const int4 v0 = ld_relaxed_v4(p.ids + t * 8), v1 = ld_relaxed_v4(p.ids + t * 8 + 4);
      const int e8[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
      for (int k = 0; k < 8; ++k)
        if ((unsigned)(e8[k] - ls) < 32u) m |= 1u << (e8[k] - ls);
    }
    tokmask[t] = m;
  }
  if (warp < nchunks) asm volatile("bar.sync 3, %0;" ::"r"(nchunks * 32) : "memory");
  if (warp < nchunks) cbal[warp * 32 + lane] = bit_transpose32(tokmask[warp * 32 + lane], lane);
  if (warp < nchunks) asm volatile("bar.sync 3, %0;" ::"r"(nchunks * 32) : "memory");
  if (warp == 0) {
    int run = 0;
    for (int c = 0; c < nchunks; ++c) {
      cpre[c * 32 + lane] = run;
      run += __popc(cbal[c * 32 + lane]);
    }
    const Ev v = ev_make<DUAL>(run);
    int so = run;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int a = __shfl_up_sync(0xffffffffu, so, d);
      if (lane >= d) so += a;
    }
    cnt[lane] = run;
    off[lane] = so - run;
    gbase[lane] = v.sg - v.ng;
    if (lane == 31) { off[32] = so; gbase[32] = v.sg; }
    if (DUAL) {
      for (int j = 0; j < v.ng; ++j) gcost[v.sg - v.ng + j] = v.cs - v.cost + j * W16;
      const int ds = __reduce_add_sync(0xffffffffu, v.nd);
      if (lane == 31) { gcost[v.sg] = v.cs; gcost[66] = ds; }
    }
  }
  __syncthreads();
  if (warp == 1 && lane < 8) {

    const int chunks = pd_chunks(T, G), t = cta / chunks;
    int pk = -1;
    float gk = 0.f;
    if (cta < T * chunks && t < M) {
      const unsigned le = (unsigned)(ldr(p.ids + t * 8 + lane) - ls);
      if (le < 32u) {
        const int c = t >> 5;
        pk = off[le] + cpre[c * 32 + le] + __popc(cbal[c * 32 + le] & ((1u << (t & 31)) - 1u));
        gk = ldrf(p.tw + t * 8 + lane);
      }
    }
    dpk[lane] = pk;
    dgk[lane] = gk;
  }

  const int NG = gbase[32], bank = flag[2];
  int* const sy = p.sync + bank * SY_BANK;
  const int U2V = DUAL ? (NG + gcost[66]) * U2E : NG * U2E;

  if (warp == WARP_PROD) {


    if (nchunks != 1) {
      ev = ev_make<DUAL>(cnt[lane]);
      cur = item_range<DUAL>(ev, cur.w, G);
      push(cur);
    }
    const uint64_t pol = policy_evict_first();
    const bool waitx = cur.x == 0 && cur.z - cur.y >= 2;
    int it = 0, ps = 0;
    uint32_t pph = 0;
    while (cur.x < 2) {
      unsigned long long nc = 0;
      if (lane == 0) {
        const int ph = cur.x, sh = ph ? 8 : 9, UE = ph ? U2E : U1E, kc = max(cur.y, cur.z - 4);
        bool claimed = false;
        UnitIter ui;
        for (int u = cur.y; u < cur.z; ++u, ++it) {
          if (u == kc) { nc = atomicAdd(claimp, 1ull); claimed = true; }
          const int e = ui.expert(gbase, u >> sh);
          if (it == 0 && pre) { ++ps; continue; }
          mbar_wait(bar_empty + 8 * ps, pph ^ 1);

          if (it == 1 && waitx) while (xissued[0] == 0) {}
          issue(ph, e, u & (UE - 1), stage0 + ps * UNIT, bar_full + 8 * ps, pol);
          if (++ps == NS) { ps = 0; pph ^= 1; }
        }
        if (!claimed) nc = atomicAdd(claimp, 1ull);
      }
      nc = __shfl_sync(0xffffffffu, nc, 0);
      cur = item_range<DUAL>(ev, (int)((long long)nc - base), G);
      push(cur);
    }
    return;
  }

  uint32_t qs = 0, qph = 0;
  auto pop = [&]() -> int4 {
    mbar_wait(bar_qfull + 8 * qs, qph);
    const int4 r = qitem[qs];
    __syncwarp();
    if (lane == 0) mbar_arrive(bar_qempty + 8 * qs);
    qs ^= 1;
    qph ^= qs == 0;
    return r;
  };

  if (warp >= WARP_EPI) {

    const int epi = warp - WARP_EPI;
    if (epi == 0) {
      int* const osy = p.sync + (bank ^ 1) * SY_BANK;
      for (int i = cta + lane * G; i < SY_ZERO; i += 32 * G) osy[i] = 0;
    }
    const float fix = p.fix;
    uint32_t it = 0;
    for (;;) {
      const int4 itm = pop();
      const int ph = itm.x;
      if (ph == 2) break;
      UnitIter ui;
      const int sh = ph ? 8 : 9, UE = ph ? U2E : U1E;
      int curg = -1, curk = -1, ndone = 0, n = 0, p0 = 0;
      float gsb = 0.f;
      for (int u = itm.y; u < itm.z; ++u) {
        const int g = u >> sh, tile = u & (UE - 1);
        const int halves = DUAL && gcost[g + 1] - gcost[g] == W16 ? 2 : 1;
        for (int hh = 0; hh < halves; ++hh, ++it) {
          if (it % NEPI != (uint32_t)epi) continue;
          if (g * 2 + hh != curk) {
            if (ph == 0 && curg >= 0 && g != curg) {
              fence_acq_rel();
              __syncwarp();
              if (lane == 0) atomicAdd(sy + curg, ndone);
              ndone = 0;
            }
            const int e = ui.expert(gbase, g);
            const int lo = (g - gbase[e]) * GT + hh * 8;
            n = min(8, cnt[e] - lo);
            p0 = off[e] + lo;
            gsb = rbf(ph ? p.gs2[e] : p.gs13[e]);
            curg = g;
            curk = g * 2 + hh;
          }
          const int rb2 = it % NEPI;
          const float* red = redbase + rb2 * (RED_BYTES / 4);
          mbar_wait(bar_redfull + 8 * rb2, (it / NEPI) & 1);

          const int r = lane >> 2, tp = 2 * (lane & 3);
          float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 8
          for (int w = 0; w < NCW; ++w) {
            const float4 v = *reinterpret_cast<const float4*>(red + (w * 32 + lane) * 4);
            a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
          }
          mbar_arrive(bar_redfree + 8 * rb2);

          const float v[4] = {rbf(rbf(a.x * fix) * gsb), rbf(rbf(a.y * fix) * gsb), rbf(rbf(a.z * fix) * gsb),
                              rbf(rbf(a.w * fix) * gsb)};
          if (ph == 0) {
#pragma unroll
            for (int j = 0; j < 2; ++j)
              if (tp + j < n)
                p.inter[(size_t)(p0 + tp + j) * H + tile * 8 + r] =
                    __float2bfloat16_rn(__fdividef(v[j], 1.f + __expf(-v[j])) * v[2 + j]);
          } else {
            const float w1a = nws[tile * 16 + r], w1b = nws[tile * 16 + r + 8];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              if (tp + j < n) {
                __nv_bfloat16* yr = p.y + (size_t)(p0 + tp + j) * H + tile * 16 + r;
                yr[0] = __float2bfloat16_rn(v[j]);
                yr[8] = __float2bfloat16_rn(v[2 + j]);
              }
              float qa = v[j] * w1a, qb = v[2 + j] * w1b;
              float q2 = __fadd_rn(qa * qa, qb * qb);
#pragma unroll
              for (int d = 16; d > 2; d >>= 1) q2 += __shfl_xor_sync(0xffffffffu, q2, d);
              if (lane < 4 && tp + j < n) p.ssp[(size_t)(p0 + tp + j) * U2E + tile] = q2;
            }
          }
          ++ndone;
        }
      }
      fence_acq_rel();
      __syncwarp();
      if (lane == 0) {
        if (ph == 0 && curg >= 0) atomicAdd(sy + curg, ndone);
        if (ph == 1 && ndone > 0) atomicAdd(sy + SY_CNT2, ndone);
      }
    }
    return;
  }


  const int g8 = lane >> 2;
  const uint64_t pol_keep = policy_evict_last();
  uint32_t it = 0, xphase = 0;
  const uint32_t xlane = opaque_u32(xbuf + (lane & 7) * XS + (256 * warp + 8 * (lane >> 3)) * 2);
  const uint32_t qaddr = opaque_u32(stage0 + warp * 2048 + lane * 16);
  const uint32_t saddr = opaque_u32(stage0 + CODES + (4 * warp + (lane >> 3)) * 64 + (lane & 7) * 8);
  const uint32_t pbase = smem_u32(smem + OFF_PAIRS + warp * 512);
  const uint32_t pst = opaque_u32(pbase + lane * 16), pld = opaque_u32(pbase + g8 * 16);
  const uint32_t raddr = opaque_u32(smem_u32(redbase) + (warp * 32 + lane) * 16);
  const uint32_t dxs = opaque_u32(raddr ^ (raddr + RED_BYTES));
  uint32_t rf = bar_redfree, st = raddr, pr = 1, rb = 0;
  uint32_t bfr[4][8];
  int s = 0;
  uint32_t cph = 0;
  for (;;) {
    const int4 itm = pop();
    const int ph = itm.x;
    if (ph == 2) break;
    UnitIter ui;
    const int ue = itm.z, sh = ph ? 8 : 9;
    for (int u0 = itm.y; u0 < ue;) {
      const int g = u0 >> sh;
      const int u1 = (int)opaque_u32((uint32_t)min(ue, (g + 1) << sh));
      const uint32_t itend = it + (uint32_t)(u1 - u0);
      bool dual = false;
      {

        if (it > 0) bar_consumers();
        const int e = ui.expert(gbase, g);
        const int lo = (g - gbase[e]) * GT;
        const int n = min(GT, cnt[e] - lo);
        const int p0 = off[e] + lo;
        dual = DUAL && n > 8;
        const int n0 = min(n, 8);
        if (warp == 0) {
          if (ph == 0) {
            for (int c = 0; c < nchunks; ++c) {
              const uint32_t b = cbal[c * 32 + e];
              if ((b >> lane) & 1u) {
                const int r = cpre[c * 32 + e] + __popc(b & ((1u << lane) - 1u)) - lo;
                if (r >= 0 && r < n) toklist[r] = c * 32 + lane;
              }
            }
            __syncwarp();
            if (lane == 0) {
              if (it > 0) fence_proxy_async_smem();
              mbar_expect_tx(bar_x, n0 * 8192);
            }
            __syncwarp();
            if (lane < n0) bulk_load(xbuf + lane * XS, p.x + (size_t)toklist[lane] * H, 8192, bar_x, pol_keep);
            __syncwarp();
            if (lane == 0) xissued[0] = 1;
          } else {
            if (lane == 0) {

              while (ld_acquire_gpu(sy + g) < U1E * (dual ? 2 : 1)) __nanosleep(32);
              fence_proxy_async_global();
              fence_proxy_async_smem();
              mbar_expect_tx(bar_x, n0 * 8192);
            }
            __syncwarp();
            if (lane < n0) bulk_load(xbuf + lane * XS, p.inter + (size_t)(p0 + lane) * H, 8192, bar_x, pol_keep);
          }
        }
        mbar_wait(bar_x, xphase);
        xphase ^= 1;
#pragma unroll
        for (int kg = 0; kg < 4; ++kg) {
          ldsm_x4(bfr[kg][0], bfr[kg][1], bfr[kg][2], bfr[kg][3], xlane + kg * 128);
          ldsm_x4(bfr[kg][4], bfr[kg][5], bfr[kg][6], bfr[kg][7], xlane + kg * 128 + 64);
        }
        if (dual) {

          bar_consumers();
          if (warp == 0) {
            if (lane == 0) {
              fence_proxy_async_smem();
              mbar_expect_tx(bar_x, (n - 8) * 8192);
            }
            __syncwarp();
            if (lane < n - 8)
              bulk_load(xbuf + lane * XS, ph ? p.inter + (size_t)(p0 + 8 + lane) * H : p.x + (size_t)toklist[8 + lane] * H,
                        8192, bar_x, pol_keep);
          }
          mbar_wait(bar_x, xphase);
          xphase ^= 1;
        }
      }
      if (DUAL && dual) {


        const uint32_t frb = opaque_u32(rf ^ 8u), srb = opaque_u32(st ^ dxs);
        uint32_t pa = pr, pb = pr ^ rb;
        const uint32_t itend2 = it + 2u * (uint32_t)(u1 - u0);
        for (; it != itend2; it += 2) {
          mbar_wait(bar_full + 8 * s, cph);
          const uint32_t soff = (uint32_t)s * UNIT;
          {
            uint32_t s0, s1;
            lds64(s0, s1, saddr + soff);
            sts128(pst, scale_pair<FAST>(s0, s1, 0), scale_pair<FAST>(s0, s1, 1), scale_pair<FAST>(s0, s1, 2),
                   scale_pair<FAST>(s0, s1, 3));
          }
          __syncwarp();
          float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
          for (int kg = 0; kg < 4; ++kg) {
            uint32_t q[4], sp[4], b2[8];
            lds128(q[0], q[1], q[2], q[3], qaddr + soff + kg * 512);
            lds128(sp[0], sp[1], sp[2], sp[3], pld + kg * 128);
            ldsm_x4(b2[0], b2[1], b2[2], b2[3], xlane + kg * 128);
            ldsm_x4(b2[4], b2[5], b2[6], b2[7], xlane + kg * 128 + 64);
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
              uint32_t a0, a1, a2, a3;
              dequant2<FAST>(kb & 1, q[kb & ~1], q[kb | 1], sp[kb], a0, a1, a2, a3);
              mma_bf16(acc, a0, a1, a2, a3, bfr[kg][2 * kb], bfr[kg][2 * kb + 1]);
              mma_bf16(acc2, a0, a1, a2, a3, b2[2 * kb], b2[2 * kb + 1]);
            }
          }
          fence_proxy_async_smem();
          __syncwarp();
          if (lane == 0) mbar_arrive(bar_empty + 8 * s);
          if (++s == NS) { s = 0; cph ^= 1; }
          mbar_wait(rf, pa);
          sts128(st, __float_as_uint(acc[0]), __float_as_uint(acc[1]), __float_as_uint(acc[2]), __float_as_uint(acc[3]));
          mbar_arrive(rf - 16);
          mbar_wait(frb, pb);
          sts128(srb, __float_as_uint(acc2[0]), __float_as_uint(acc2[1]), __float_as_uint(acc2[2]),
                 __float_as_uint(acc2[3]));
          mbar_arrive(frb - 16);
          pa ^= 1u;
          pb ^= 1u;
        }
        pr = pa;
        u0 = u1;
        continue;
      }
      for (int u = u0; DUAL ? u < u1 : it != itend; ++u) {
        mbar_wait(bar_full + 8 * s, cph);
        const uint32_t soff = (uint32_t)s * UNIT;
        {
          uint32_t s0, s1;
          lds64(s0, s1, saddr + soff);
          sts128(pst, scale_pair<FAST>(s0, s1, 0), scale_pair<FAST>(s0, s1, 1), scale_pair<FAST>(s0, s1, 2),
                 scale_pair<FAST>(s0, s1, 3));
        }
        __syncwarp();
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int kg = 0; kg < 4; ++kg) {
          uint32_t q[4], sp[4];
          lds128(q[0], q[1], q[2], q[3], qaddr + soff + kg * 512);
          lds128(sp[0], sp[1], sp[2], sp[3], pld + kg * 128);
#pragma unroll
          for (int kb = 0; kb < 4; ++kb) {
            uint32_t a0, a1, a2, a3;
            dequant2<FAST>(kb & 1, q[kb & ~1], q[kb | 1], sp[kb], a0, a1, a2, a3);
            mma_bf16(acc, a0, a1, a2, a3, bfr[kg][2 * kb], bfr[kg][2 * kb + 1]);
          }
        }
        fence_proxy_async_smem();
        __syncwarp();
        if (lane == 0) mbar_arrive(bar_empty + 8 * s);
        if constexpr (DUAL) {
          if (++s == NS) { s = 0; cph ^= 1; }
        } else {
          ring_next<NS>(s, cph);
        }
        mbar_wait(rf, pr);
        sts128(st, __float_as_uint(acc[0]), __float_as_uint(acc[1]), __float_as_uint(acc[2]), __float_as_uint(acc[3]));
        mbar_arrive(rf - 16);
        if constexpr (!DUAL) {
          pr ^= it & 1u;
          ++it;
        } else {
          pr ^= rb;
          rb ^= 1u;
        }
        rf ^= 8u;
        st ^= dxs;
      }
      if constexpr (DUAL) it += (uint32_t)(u1 - u0);
      u0 = u1;
    }
  }


  if (tid == 0)
    while (ld_acquire_gpu(sy + SY_CNT2) < U2V) __nanosleep(32);
  bar_consumers();
  const int chunks = pd_chunks(T, G), cols = H / chunks;
  if (cta >= T * chunks) return;
  const int t = cta / chunks, j = (cta - t * chunks) * cols + tid * 4;
  const bool ok = tid * 4 < cols;
  uint2 yv[8];
#pragma unroll
  for (int k = 0; k < 8; ++k)
    yv[k] = ok && dpk[k] >= 0 ? __ldcg(reinterpret_cast<const uint2*>(p.y + (size_t)dpk[k] * H + j)) : make_uint2(0u, 0u);
  float* scf = redbase;
  if (warp < 8) {
    const int pk = dpk[warp];
    float ss = 0.f;
    if (pk >= 0) {
      const float4* sp = reinterpret_cast<const float4*>(p.ssp + (size_t)pk * U2E) + 2 * lane;
      const float4 a = __ldcg(sp), b = __ldcg(sp + 1);
      ss = (a.x + a.y) + (a.z + a.w) + ((b.x + b.y) + (b.z + b.w));
    }
    ss = warp_sum(ss);
    if (lane == 0) scf[warp] = pk >= 0 ? dgk[warp] * rsqrtf(ss * (1.f / H) + 1e-8f) : 0.f;
  }
  bar_consumers();
  if (!ok) return;
  float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const float cf = scf[k];
    const float2 lo = __bfloat1622float2(asb(yv[k].x)), hi = __bfloat1622float2(asb(yv[k].y));
    o.x += cf * lo.x; o.y += cf * lo.y; o.z += cf * hi.x; o.w += cf * hi.y;
  }
  const float4 w = *reinterpret_cast<const float4*>(nws + j);
  const uint2 r = make_uint2(pack_bf16(o.x * w.x, o.y * w.y), pack_bf16(o.z * w.z, o.w * w.w));
  if (p.ar2.mc) ar2_st8(p.ar2, *p.ar2.ph & 1, T, t, j, r);
  else *reinterpret_cast<uint2*>(p.out + (size_t)t * H + j) = r;
}

}

void moe_small_fwd(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor w13, torch::Tensor w2,
                   torch::Tensor gs13, torch::Tensor gs2, torch::Tensor nw, torch::Tensor inter, torch::Tensor y,
                   torch::Tensor out, torch::Tensor ssp, torch::Tensor state, torch::Tensor nvalid, int64_t local_start,
                   bool fast, int64_t ar2_mc, c10::optional<torch::Tensor> ar2_ph, int64_t ar2_half, int64_t rank) {
  const int T = (int)x.size(0), G = mfh::num_sms();
  TORCH_CHECK(T >= 1 && T <= 56 && 2 * T <= G, "moe_small: T out of range");
  TORCH_CHECK(x.is_contiguous() && ids.is_contiguous() && tw.is_contiguous() && out.is_contiguous(), "moe_small: layout");
  TORCH_CHECK(w13.size(0) == 32 && w13.size(1) == 32 && w13.size(3) == 9216 && w2.size(1) == 16, "moe_small: weights");
  TORCH_CHECK(inter.size(0) >= 8 * T && y.size(0) >= 8 * T && ssp.numel() >= 8 * T * mfs::U2E &&
                  state.numel() >= mfs::SY_INTS, "moe_small: workspace");
  auto tm = [](const torch::Tensor& w, uint32_t box) {
    return mfh::tma_2d(w.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT64, 8, (uint64_t)w.numel() / 9216, 1152, 1152, 64, box,
                       CU_TENSOR_MAP_SWIZZLE_NONE);
  };
  const CUtensorMap mc1 = tm(w13, 64), ms1 = tm(w13, 8), mc2 = tm(w2, 64), ms2 = tm(w2, 8);
  mfs::Params p;
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.ids = ids.data_ptr<int>();
  p.tw = tw.data_ptr<float>();
  p.gs13 = gs13.data_ptr<float>();
  p.gs2 = gs2.data_ptr<float>();
  p.nw = nw.data_ptr<float>();
  p.inter = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr());
  p.y = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.ssp = ssp.data_ptr<float>();
  p.sync = state.data_ptr<int>();
  p.nvalid = nvalid.numel() ? nvalid.data_ptr<int>() : nullptr;
  p.M = T;
  p.ls = (int)local_start;
  p.fix = fast ? 256.f : 524288.f;
  p.ar2 = {reinterpret_cast<uint8_t*>(ar2_mc), ar2_ph.has_value() ? ar2_ph->data_ptr<int>() : nullptr, (uint32_t)ar2_half,
           (int)rank};
  TORCH_CHECK(!ar2_mc || p.ar2.ph, "moe_small: AR2 push needs its phase counter");
  auto k = fast ? (T > 8 ? mfs::moe_small_kernel<true, true> : mfs::moe_small_kernel<true, false>)
                : (T > 8 ? mfs::moe_small_kernel<false, true> : mfs::moe_small_kernel<false, false>);
  mfh::launch(k, dim3(G), dim3(mfs::NTHREADS), mfs::SMEM, true, mc1, ms1, mc2, ms2, p);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("moe_small", &moe_small_fwd); }
