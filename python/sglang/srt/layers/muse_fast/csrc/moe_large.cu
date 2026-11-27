




namespace ml {

constexpr int NLOC = 32, BM = 128, RH_G = 32, SORT_MAX = 2048, GB = 8;
constexpr int NCWG = 4, NCONS = NCWG * 128, NTHREADS = NCONS + 128, NS = 6, KST = 64;
constexpr int XST = 128 * 128, WST = 9216, STG = 144, STG_BYTES = 128 * STG;
constexpr int SMEM = NS * (XST + WST) + NCWG * STG_BYTES + 1024 + 256;
constexpr int DONE_FULL = NCWG * 32, TQ_READERS = 1 + NCWG * 4, REG_CONS = 112, REG_PROD = 32;
constexpr int RS_INTS = 128 + RH_G * NLOC, CNT_OFF = RS_INTS, DONE_OFF = RS_INTS + 8;
using bf16 = __nv_bfloat16;
using mf::asb;
using mf::asu;
using mf::named_bar;
using mf::pack_bf16;
using mf::prmt;
using mf::smem_u32;



DEV void dec_w62b(uint32_t q0, uint32_t q1, uint32_t (&t)[4], uint32_t (&u)[4]) {
  const uint32_t M = 0x81C081C0u;
  const uint32_t r0 = __funnelshift_r(q0, q0, 6), r1 = __funnelshift_r(q1, q1, 6);
  t[0] = (q0 << 6) & M;
  t[1] = (r0 << 2) & M;
  t[2] = q0 & M;
  t[3] = prmt(r0, q1, 0x6341) & M;
  u[0] = (r1 << 4) & M;
  u[1] = (q1 << 4) & M;
  u[2] = r1 & M;
  u[3] = (r0 & 0x01800180u) | (q1 & 0x80408040u);
}
template <bool FAST>
DEV void scale4(const uint32_t (&t)[4], uint32_t sp, uint32_t* a) {
  const __nv_bfloat162 s = asb(sp), slo = __low2bfloat162(s), shi = __high2bfloat162(s);
  if (FAST) {
    a[0] = asu(__hmul2(asb(t[0]), slo));
    a[1] = asu(__hmul2(asb(t[1]), shi));
    a[2] = asu(__hmul2(asb(t[2]), slo));
    a[3] = asu(__hmul2(asb(t[3]), shi));
  } else {
    const __nv_bfloat162 c100 = asb(0x71807180u);
    a[0] = asu(__hmul2(__hmul2(asb(t[0]), c100), slo));
    a[1] = asu(__hmul2(__hmul2(asb(t[1]), c100), shi));
    a[2] = asu(__hmul2(__hmul2(asb(t[2]), c100), slo));
    a[3] = asu(__hmul2(__hmul2(asb(t[3]), c100), shi));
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

template <int N> DEV void wgmma_rs(float* d, const uint32_t* a, uint64_t desc);
#define ML_D4(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3])
#define ML_D8(i) ML_D4(i), ML_D4(i + 4)
#define ML_D16(i) ML_D8(i), ML_D8(i + 8)
#define ML_G0 "%0,%1,%2,%3,%4,%5,%6,%7"
#define ML_G1 ",%8,%9,%10,%11,%12,%13,%14,%15"
#define ML_G2 ",%16,%17,%18,%19,%20,%21,%22,%23"
#define ML_G3 ",%24,%25,%26,%27,%28,%29,%30,%31"
#define ML_G4 ",%32,%33,%34,%35,%36,%37,%38,%39"
#define ML_G5 ",%40,%41,%42,%43,%44,%45,%46,%47"
#define ML_G6 ",%48,%49,%50,%51,%52,%53,%54,%55"
#define ML_G7 ",%56,%57,%58,%59,%60,%61,%62,%63"
#define ML_WGRS(NN, ACC, AB, ...)                                                                        \
  template <> DEV void wgmma_rs<NN>(float* d, const uint32_t* a, uint64_t desc) {                        \
    asm volatile("wgmma.mma_async.sync.aligned.m64n" #NN "k16.f32.bf16.bf16 {" ACC "}, " AB ", 1, 1, 1, 0;\n" \
                 : __VA_ARGS__                                                                           \
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));                               \
  }
ML_WGRS(16, ML_G0, "{%8,%9,%10,%11}, %12", ML_D8(0))
ML_WGRS(32, ML_G0 ML_G1, "{%16,%17,%18,%19}, %20", ML_D16(0))
ML_WGRS(48, ML_G0 ML_G1 ML_G2, "{%24,%25,%26,%27}, %28", ML_D16(0), ML_D8(16))
ML_WGRS(64, ML_G0 ML_G1 ML_G2 ML_G3, "{%32,%33,%34,%35}, %36", ML_D16(0), ML_D16(16))
ML_WGRS(80, ML_G0 ML_G1 ML_G2 ML_G3 ML_G4, "{%40,%41,%42,%43}, %44", ML_D16(0), ML_D16(16), ML_D8(32))
ML_WGRS(96, ML_G0 ML_G1 ML_G2 ML_G3 ML_G4 ML_G5, "{%48,%49,%50,%51}, %52", ML_D16(0), ML_D16(16), ML_D16(32))
ML_WGRS(128, ML_G0 ML_G1 ML_G2 ML_G3 ML_G4 ML_G5 ML_G6 ML_G7, "{%64,%65,%66,%67}, %68", ML_D16(0), ML_D16(16),
        ML_D16(32), ML_D16(48))

DEV void stsm_x4_trans(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(r0), "r"(r1),
               "r"(r2), "r"(r3)
               : "memory");
}
DEV void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr)
               : "memory");
}
DEV void hmma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV void fence_acc(float& r) { asm volatile("" : "+f"(r)::"memory"); }
DEV float silu_mul(float g, float u) { return __fdividef(g, 1.f + __expf(-g)) * u; }
DEV float rbf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

DEV float gsc_mul(float a, float fix, float gsb) { return rbf(a * fix) * gsb; }










DEV void group_order(int li, int nb, int J, int& j, int& b) {
  const int nfull = nb / GB;
  int g = li / (GB * J), gsize, rem;
  if (g < nfull) {
    gsize = GB;
    rem = li - g * GB * J;
  } else {
    g = nfull;
    gsize = nb - nfull * GB;
    rem = li - nfull * GB * J;
  }
  j = rem / gsize;
  b = g * GB + rem % gsize;
}

__global__ void __launch_bounds__(1024) route_hist(const int* ids, const int* nvp, int T, int ls, int* rs, int4* tiles,
                                                   int* counts, int* done, int* pos) {
  __shared__ int hc[NLOC], off[NLOC], nb[NLOC], tb[NLOC + 1];
  __shared__ int wc[32][NLOC + 1];
  __shared__ int is_last;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if (tid < NLOC) hc[tid] = 0;
  mf::pdl_wait();
  mf::pdl_trigger();
  const int ch = (8 * T + RH_G - 1) / RH_G, r0 = blockIdx.x * ch;
  const int r1 = min(r0 + ch, 8 * (nvp ? max(0, min(T, *nvp)) : T));
  for (int b = r0; b < r0 + ch; b += 1024) {
    const int r = b + tid;
    const unsigned e = r < r1 ? min((unsigned)(ids[r] - ls), (unsigned)NLOC) : NLOC;
    const unsigned m = __match_any_sync(0xffffffffu, e);
    const int wr = __popc(m & ((1u << lane) - 1));
    wc[warp][lane] = 0;
    __syncwarp();
    if (wr == 0) wc[warp][e] = __popc(m);
    __syncthreads();
    if (tid < NLOC) {
      int sum = hc[tid];
      for (int w = 0; w < 32; ++w) {
        const int v = wc[w][tid];
        wc[w][tid] = sum;
        sum += v;
      }
      hc[tid] = sum;
    }
    __syncthreads();
    if (e < NLOC) pos[r] = wc[warp][e] + wr;
    __syncthreads();
  }
  if (tid < NLOC) rs[128 + blockIdx.x * NLOC + tid] = hc[tid];
  __syncthreads();
  if (tid == 0) {
    unsigned o;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(o) : "l"(rs + 96) : "memory");
    is_last = o % RH_G == RH_G - 1;
  }
  __syncthreads();
  if (!is_last) return;
  if (tid < NLOC) {
    int h = 0;
    for (int c = 0; c < RH_G; ++c) h += __ldcg(rs + 128 + c * NLOC + tid);
    hc[tid] = h;
  }
  __syncthreads();
  if (tid < 32) {
    const int h = hc[tid], n = (h + BM - 1) / BM;
    int o = h, t = n;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int uo = __shfl_up_sync(0xffffffffu, o, d), ut = __shfl_up_sync(0xffffffffu, t, d);
      if (tid >= d) {
        o += uo;
        t += ut;
      }
    }
    off[tid] = o - h;
    nb[tid] = n;
    tb[tid] = t - n;
    if (tid == 31) {
      tb[NLOC] = t;
      counts[0] = t * 48;
      counts[4] = 0;
    }
  }
  __syncthreads();
  if (tid < NLOC) {
    int sum = off[tid];
    for (int c = 0; c < RH_G; ++c) {
      const int v = __ldcg(rs + 128 + c * NLOC + tid);
      rs[128 + c * NLOC + tid] = sum;
      sum += v;
    }
  }
  const int nblocks = tb[NLOC];
  for (int i = tid; i < nblocks; i += 1024) done[i] = 0;
  int4* const t2 = tiles + nblocks * 32;
  if (nblocks * 32 <= SORT_MAX) {

    __shared__ int2 binfo[SORT_MAX / 32];
    __shared__ int bord[SORT_MAX / 32];
    __shared__ int ccnt[2][5];
    int cls = 5, within = 0;
    if (tid < 64) {
      const int lane = tid & 31;
      if (tid < nblocks) {
        int e = 0;
#pragma unroll
        for (int step = 16; step > 0; step >>= 1)
          if (tb[e + step] <= tid) e += step;
        const int b = tid - tb[e], nv = min(BM, hc[e] - b * BM);
        binfo[tid] = make_int2(off[e] + b * BM, nv | (e << 16));
        cls = nv <= 8 ? 4 : 4 - ((nv + 31) >> 5);
      }
#pragma unroll
      for (int c = 0; c < 5; ++c) {
        const unsigned m = __ballot_sync(0xffffffffu, cls == c);
        if (cls == c) within = __popc(m & ((1u << lane) - 1));
        if (lane == 0) ccnt[tid >> 5][c] = __popc(m);
      }
    }
    __syncthreads();
    if (tid < nblocks) {
      int base = within + ((tid >> 5) ? ccnt[0][cls] : 0);
      for (int c = 0; c < cls; ++c) base += ccnt[0][c] + ccnt[1][c];
      bord[base] = tid;
    }
    __syncthreads();
    for (int i = tid; i < nblocks * 32; i += 1024) {
      const int k = bord[i >> 5];
      const int2 bi = binfo[k];
      tiles[i] = make_int4(bi.x, bi.y & 0xFFFF, (bi.y >> 16) | ((i & 31) << 8), k);
    }
    const int nk = ccnt[0][4] + ccnt[1][4], nw = nblocks - nk, n2 = nw * 16 + nk * 64;
    if (tid == 0) counts[0] = nblocks * 32 + n2;
    for (int i = tid; i < n2; i += 1024) {
      const bool ks = i >= nw * 16;
      const int ik = i - nw * 16;
      const int k = ks ? bord[nw + (ik >> 6)] : bord[i >> 4];
      const int jj = ks ? (ik & 63) >> 2 : (i & 15), bb = ks ? (ik & 3) : 0;
      const int2 bi = binfo[k];
      t2[i] = make_int4(bi.x, bi.y & 0xFFFF, (bi.y >> 16) | (jj << 8) | (1 << 16) | ((int)ks << 19) | (bb << 20), k);
    }
    return;
  }

  for (int i = tid; i < nblocks * 32; i += 1024) {
    int e = 0;
    while (tb[e + 1] * 32 <= i) ++e;
    int j, b;
    group_order(i - tb[e] * 32, nb[e], 32, j, b);
    tiles[i] = make_int4(off[e] + b * BM, min(BM, hc[e] - b * BM), e | (j << 8), tb[e] + b);
  }
  for (int i = tid; i < nblocks * 16; i += 1024) {
    int e = 0;
    while (tb[e + 1] * 16 <= i) ++e;
    int j, b;
    group_order(i - tb[e] * 16, nb[e], 16, j, b);
    t2[i] = make_int4(off[e] + b * BM, min(BM, hc[e] - b * BM), e | (j << 8) | (1 << 16), tb[e] + b);
  }
}







struct GemmParams {
  const uint8_t* w;
  const float* gs;
  bf16* out;
  const int4* tiles;
  const int* ntiles;
  float gscale;
  float* ss;
  const float* w1;
  const uint8_t* w2;
  const float* gs2;
  bf16* out2;
  int* done;
};
struct TileInfo {
  int row0, nvalid, e, j, g, blk, ks, kb;
};
DEV TileInfo tile_info(const GemmParams& p, int tile) {
  const int4 tl = p.tiles[tile];
  TileInfo t;
  t.row0 = __shfl_sync(0xffffffffu, tl.x, 0);
  t.nvalid = __shfl_sync(0xffffffffu, tl.y, 0);
  const int z = __shfl_sync(0xffffffffu, tl.z, 0);
  t.blk = __shfl_sync(0xffffffffu, tl.w, 0);
  t.e = z & 255;
  t.j = (z >> 8) & 255;
  t.g = (z >> 16) & 1;
  t.ks = (z >> 19) & 1;
  t.kb = (z >> 20) & 3;
  return t;
}
DEV void ring_next(uint32_t& slot, uint32_t& phase) {
  if (++slot == NS) {
    slot = 0;
    phase ^= 1;
  }
}


template <int N, bool FAST>
DEV void mainloop(float (&acc)[64], uint32_t xs_base, uint32_t ws_base, uint32_t full_base, uint32_t empty_base,
                  uint32_t& ring, int wg, int warp_in_wg, int lane) {
#pragma unroll
  for (int i = 0; i < N / 2; ++i) acc[i] = 0.f;
  uint4 q;
  uint2 sc;
  uint32_t slot = ring % NS, phase = (ring / NS) & 1;
  const uint32_t dlo0 = ((xs_base & 0x3FFFF) >> 4) | 0x10000u;
  const uint32_t wl = ws_base + wg * 2048 + (warp_in_wg * 32 + lane) * 16;
  const uint32_t sl = ws_base + 8192 + wg * 256 + (warp_in_wg * 8 + (lane >> 2)) * 8;
  auto lds = [&](uint32_t s) {
    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w) : "r"(wl + s * WST));
    asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];" : "=r"(sc.x), "=r"(sc.y) : "r"(sl + s * WST));
  };
  mf::mbar_wait(full_base + slot * 8, phase);
  lds(slot);
#pragma unroll 1
  for (int s = 0; s < KST; ++s) {
    uint32_t a[4][4];
    {
      uint32_t t[4], u[4];
      dec_w62b(q.x, q.y, t, u);
      scale4<FAST>(t, scale_pair<FAST>(sc.x, sc.y, 0), a[0]);
      scale4<FAST>(u, scale_pair<FAST>(sc.x, sc.y, 1), a[1]);
      dec_w62b(q.z, q.w, t, u);
      scale4<FAST>(t, scale_pair<FAST>(sc.x, sc.y, 2), a[2]);
      scale4<FAST>(u, scale_pair<FAST>(sc.x, sc.y, 3), a[3]);
    }
    const uint32_t dlo = dlo0 + slot * (XST >> 4);
    mf::wg_fence();
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) wgmma_rs<N>(acc, a[kb], ((uint64_t)0x40000040u << 32) | (dlo + 2 * kb));
    mf::wg_commit();
    const uint32_t cur = slot;
    ring_next(slot, phase);
    if (s + 1 < KST) {
      mf::mbar_wait(full_base + slot * 8, phase);
      lds(slot);
    }
    mf::wg_wait<0>();
#pragma unroll
    for (int i = 0; i < N / 2; ++i) fence_acc(acc[i]);
    __syncwarp();
    if (lane == 0) mf::mbar_arrive(empty_base + cur * 8);
  }
  ring += KST;
}



template <bool FAST>
DEV void mainloop_ms8(float (&acc)[64], uint32_t xs_base, uint32_t ws_base, uint32_t full_base, uint32_t empty_base,
                      uint32_t& ring, int wg, int warp_in_wg, int lane, int nst) {
#pragma unroll
  for (int i = 0; i < 4; ++i) acc[i] = 0.f;
  uint4 q;
  uint2 sc;
  uint32_t slot = ring % NS, phase = (ring / NS) & 1;
  const uint32_t wl = ws_base + wg * 2048 + (warp_in_wg * 32 + lane) * 16;
  const uint32_t sl = ws_base + 8192 + wg * 256 + (warp_in_wg * 8 + (lane >> 2)) * 8;
  const int lr = lane & 7, li = lane >> 3;
  const uint32_t xs_lane = xs_base + lr * 128;
  auto lds = [&](uint32_t s) {
    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w) : "r"(wl + s * WST));
    asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];" : "=r"(sc.x), "=r"(sc.y) : "r"(sl + s * WST));
  };


  auto stage = [&]() {
    uint32_t a[4][4];
    {
      uint32_t t[4], u[4];
      dec_w62b(q.x, q.y, t, u);
      scale4<FAST>(t, scale_pair<FAST>(sc.x, sc.y, 0), a[0]);
      scale4<FAST>(u, scale_pair<FAST>(sc.x, sc.y, 1), a[1]);
      dec_w62b(q.z, q.w, t, u);
      scale4<FAST>(t, scale_pair<FAST>(sc.x, sc.y, 2), a[2]);
      scale4<FAST>(u, scale_pair<FAST>(sc.x, sc.y, 3), a[3]);
    }
    const uint32_t xsl = xs_lane + slot * XST;
    uint32_t bf[8];
    ldsm_x4(xsl + ((li ^ lr) << 4), bf[0], bf[1], bf[2], bf[3]);
    ldsm_x4(xsl + (((4 + li) ^ lr) << 4), bf[4], bf[5], bf[6], bf[7]);
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) hmma16816(acc, a[kb], bf[2 * kb], bf[2 * kb + 1]);
    const uint32_t cur = slot;
    ring_next(slot, phase);
    __syncwarp();
    if (lane == 0) mf::mbar_arrive(empty_base + cur * 8);
  };
  mf::mbar_wait(full_base + slot * 8, phase);
  lds(slot);
#pragma unroll 1
  for (int s = 0; s + 1 < nst; ++s) {
    stage();
    mf::mbar_wait(full_base + slot * 8, phase);
    lds(slot);
  }
  stage();
  ring += nst;
}



DEV void epilogue_ks(float (&acc)[64], const GemmParams& p, uint8_t* stg_base, int row0, int nvalid, int e, int j,
                     int kb, int wg, int warp_in_wg, int lane) {
  const int g = lane >> 2, t = lane & 3, tid = warp_in_wg * 32 + lane;
  named_bar(1 + NCWG, NCONS);
  if (wg != 0)
    *reinterpret_cast<float4*>(stg_base + wg * STG_BYTES + tid * 16) = make_float4(acc[0], acc[1], acc[2], acc[3]);
  named_bar(1 + NCWG, NCONS);
  if (wg == 0) {
    float* sw = reinterpret_cast<float*>(stg_base);
    float v[4] = {acc[0], acc[1], acc[2], acc[3]};
#pragma unroll
    for (int q = 1; q < NCWG; ++q) {
      const float4 u = *reinterpret_cast<const float4*>(stg_base + q * STG_BYTES + tid * 16);
      v[0] += u.x;
      v[1] += u.y;
      v[2] += u.z;
      v[3] += u.w;
    }
    const float fix = p.gscale, gsb = rbf(p.gs2[e]);
    const int c0 = 256 * j + 64 * kb + 16 * warp_in_wg + g;
    const float wa = p.w1[c0], wb = p.w1[c0 + 8];
    bf16* op = p.out2 + (size_t)row0 * 4096 + c0;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int n = 2 * t + h;
      const bf16 ya = __float2bfloat16_rn(gsc_mul(v[h], fix, gsb)), yb = __float2bfloat16_rn(gsc_mul(v[2 + h], fix, gsb));
      if (n < nvalid) {
        op[(size_t)n * 4096] = ya;
        op[(size_t)n * 4096 + 8] = yb;
      }
      const float fa = __bfloat162float(ya) * wa, fb = __bfloat162float(yb) * wb;
      float sq = fa * fa + fb * fb;
      sq += __shfl_xor_sync(0xffffffffu, sq, 4);
      sq += __shfl_xor_sync(0xffffffffu, sq, 8);
      sq += __shfl_xor_sync(0xffffffffu, sq, 16);
      if (g == 0) sw[warp_in_wg * 8 + n] = sq;
    }
    named_bar(1, 128);
    if (tid < nvalid) p.ss[(size_t)(row0 + tid) * 64 + 4 * j + kb] = sw[tid] + sw[8 + tid] + sw[16 + tid] + sw[24 + tid];
  }
}



template <int G, int N>
DEV void epilogue(float (&acc)[64], const GemmParams& p, uint8_t* stg, int row0, int nvalid, int e, int j, int wg,
                  int warp_in_wg, int lane) {
  const float fix = p.gscale, gsb = rbf(G ? p.gs2[e] : p.gs[e]);
  const int tid = warp_in_wg * 32 + lane;
  const uint32_t stg_s = smem_u32(stg);
  if (G == 0) {
    named_bar(1 + wg, 128);
#pragma unroll
    for (int jq = 0; jq < (N + 31) / 32; ++jq) {
      uint32_t r[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int jn = 4 * jq + k;
        float v[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {

          const float gt = 8 * jn < N ? rbf(gsc_mul(acc[4 * jn + h], fix, gsb)) : 0.f;
          const float up = 8 * jn < N ? rbf(gsc_mul(acc[4 * jn + 2 + h], fix, gsb)) : 0.f;
          v[h] = silu_mul(gt, up);
        }
        r[k] = pack_bf16(v[0], v[1]);
      }
      stsm_x4_trans(stg_s + (32 * jq + lane) * STG + 16 * warp_in_wg, r[0], r[1], r[2], r[3]);
    }
    named_bar(1 + wg, 128);
    bf16* outp = p.out + (size_t)row0 * 4096 + 128 * j + 32 * wg;
    for (int i = tid; i < nvalid * 4; i += 128) {
      const int r = i >> 2, c = i & 3;
      *reinterpret_cast<uint4*>(outp + (size_t)r * 4096 + c * 8) = *reinterpret_cast<const uint4*>(stg + r * STG + c * 16);
    }
  } else {
    named_bar(1 + wg, 128);
    const int kq = lane >> 3, kr = lane & 7;
    auto pk = [&](int i) { return pack_bf16(gsc_mul(acc[i], fix, gsb), gsc_mul(acc[i + 1], fix, gsb)); };
#pragma unroll
    for (int q = 0; q < N / 16; ++q) {
      stsm_x4_trans(stg_s + (16 * q + 8 * (kq >> 1) + kr) * STG + (16 * warp_in_wg + 8 * (kq & 1)) * 2, pk(8 * q),
                    pk(8 * q + 2), pk(8 * q + 4), pk(8 * q + 6));
    }
    named_bar(1 + wg, 128);
    bf16* outp = p.out2 + (size_t)row0 * 4096 + 256 * j + 64 * wg;
    const float* w1p = p.w1 + 256 * j + 64 * wg + (tid & 7) * 8;
    const float4 wa = *reinterpret_cast<const float4*>(w1p), wb = *reinterpret_cast<const float4*>(w1p + 4);
    float* ssp = p.ss + (size_t)row0 * 64 + 4 * j + wg;
    for (int i = tid; i < N * 8; i += 128) {
      const int r = i >> 3, c = i & 7;
      const uint4 v = *reinterpret_cast<const uint4*>(stg + r * STG + c * 16);
      if (r < nvalid) *reinterpret_cast<uint4*>(outp + (size_t)r * 4096 + c * 8) = v;
      const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&v);
      const float2 f0 = __bfloat1622float2(hv[0]), f1 = __bfloat1622float2(hv[1]);
      const float2 f2 = __bfloat1622float2(hv[2]), f3 = __bfloat1622float2(hv[3]);
      float sq = (f0.x * wa.x) * (f0.x * wa.x) + (f0.y * wa.y) * (f0.y * wa.y) + (f1.x * wa.z) * (f1.x * wa.z) +
                 (f1.y * wa.w) * (f1.y * wa.w) + (f2.x * wb.x) * (f2.x * wb.x) + (f2.y * wb.y) * (f2.y * wb.y) +
                 (f3.x * wb.z) * (f3.x * wb.z) + (f3.y * wb.w) * (f3.y * wb.w);
#pragma unroll
      for (int d = 4; d > 0; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d);
      if (c == 0 && r < nvalid) ssp[(size_t)r * 64] = sq;
    }
  }
}



template <int G, int N>
DEV void epilogue_small(float (&acc)[64], const GemmParams& p, uint8_t* stg, int row0, int nvalid, int e, int j, int wg,
                        int warp_in_wg, int lane) {
  const float fix = p.gscale, gsb = rbf(G ? p.gs2[e] : p.gs[e]);
  const int g = lane >> 2, t = lane & 3, tid = warp_in_wg * 32 + lane;
  if (G == 0) {
    bf16* op = p.out + (size_t)row0 * 4096 + 128 * j + 32 * wg + 8 * warp_in_wg + g;
#pragma unroll
    for (int jn = 0; jn < N / 8; ++jn)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int n = 8 * jn + 2 * t + h;
        const float v = silu_mul(rbf(gsc_mul(acc[4 * jn + h], fix, gsb)), rbf(gsc_mul(acc[4 * jn + 2 + h], fix, gsb)));
        if (n < nvalid) op[(size_t)n * 4096] = __float2bfloat16_rn(v);
      }
  } else {
    float* sw = reinterpret_cast<float*>(stg);
    named_bar(1 + wg, 128);
    float sq[N / 8][2];
    const int c0 = 256 * j + 64 * wg + 16 * warp_in_wg + g;
    const float wa = p.w1[c0], wb = p.w1[c0 + 8];
    bf16* op = p.out2 + (size_t)row0 * 4096 + c0;
#pragma unroll
    for (int jn = 0; jn < N / 8; ++jn)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int n = 8 * jn + 2 * t + h;
        const bf16 ya = __float2bfloat16_rn(gsc_mul(acc[4 * jn + h], fix, gsb));
        const bf16 yb = __float2bfloat16_rn(gsc_mul(acc[4 * jn + 2 + h], fix, gsb));
        if (n < nvalid) {
          op[(size_t)n * 4096] = ya;
          op[(size_t)n * 4096 + 8] = yb;
        }
        const float fa = __bfloat162float(ya) * wa, fb = __bfloat162float(yb) * wb;
        sq[jn][h] = fa * fa + fb * fb;
      }
#pragma unroll
    for (int jn = 0; jn < N / 8; ++jn)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float v = sq[jn][h];
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 16);
        if (g == 0) sw[warp_in_wg * 16 + 8 * jn + 2 * t + h] = v;
      }
    named_bar(1 + wg, 128);
    if (tid < nvalid) p.ss[(size_t)(row0 + tid) * 64 + 4 * j + wg] = sw[tid] + sw[16 + tid] + sw[32 + tid] + sw[48 + tid];
  }
}


DEV int tq_read(uint32_t tq, const int* tqs, int& tk, uint32_t& tph, int lane) {
  mf::mbar_wait(tq + 16 * tk, tph);
  const int tile = __shfl_sync(0xffffffffu, tqs[tk], 0);
  if (lane == 0) mf::mbar_arrive(tq + 16 * tk + 8);
  if (++tk == 2) {
    tk = 0;
    tph ^= 1;
  }
  return tile;
}


template <int PI>
DEV void producer(const CUtensorMap* tmx, const CUtensorMap* tmx2, const GemmParams& p, int ntiles, uint32_t xs_base,
                  uint32_t ws_base, uint32_t full_base, uint32_t empty_base, uint32_t tq, int* tqs, int lane) {
  if (PI == 0 && lane == 0) {
    mf::prefetch_tma(tmx);
    mf::prefetch_tma(tmx2);
  }
  const uint64_t pol_w = mf::policy_evict_first();
  int* ctr = const_cast<int*>(p.ntiles) + 4;
  int slot = PI, tk = 0, next = 0;
  uint32_t phase = 0, tph = 0;
  if (PI == 0) next = __shfl_sync(0xffffffffu, lane == 0 ? atomicAdd(ctr, 1) : 0, 0);
  auto get_tile = [&]() -> int {
    if (PI != 0) return tq_read(tq, tqs, tk, tph, lane);
    const int tile = next < ntiles ? next : -1;
    if (tile >= 0) {
      const TileInfo ti = tile_info(p, tile);
      if (ti.g == 1)
        while (mf::ld_acquire_gpu(p.done + ti.blk) < DONE_FULL) __nanosleep(256);
    }
    mf::mbar_wait(tq + 16 * tk + 8, tph ^ 1);
    if (lane == 0) {
      tqs[tk] = tile;
      mf::mbar_arrive(tq + 16 * tk);
    }
    if (++tk == 2) {
      tk = 0;
      tph ^= 1;
    }
    return tile;
  };
  int ks_first = -1;
  for (;;) {
    const int tile = get_tile();
    if (tile < 0) break;
    const TileInfo ti = tile_info(p, tile);
    if (ti.ks) {
      ks_first = tile;
      break;
    }
    const int nb = (ti.nvalid + 31) >> 5;
    const bool g2 = ti.g == 1;
    if (g2) mf::fence_proxy_async_global();
    const uint8_t* wsrc = (g2 ? p.w2 : p.w) + ((size_t)(ti.e * (g2 ? 16 : 32) + ti.j) * KST) * WST;
    const CUtensorMap* tm = g2 ? tmx2 : tmx;
    for (int s = PI; s < KST; s += 2) {
      mf::mbar_wait(empty_base + slot * 8, phase ^ 1);
      if (lane == 0) {
        const uint32_t fb = full_base + slot * 8;
        mf::mbar_expect_tx(fb, WST + nb * 4096);
        mf::bulk_load(ws_base + slot * WST, wsrc + (size_t)s * WST, WST, fb, pol_w);
        for (int c = 0; c < nb; ++c) mf::tma_load_2d(xs_base + slot * XST + c * 4096, tm, fb, s * 64, ti.row0 + 32 * c);
      }
      slot += 2;
      if (slot >= NS) {
        slot -= NS;
        phase ^= 1;
      }
    }
    if (PI == 0) next = __shfl_sync(0xffffffffu, lane == 0 ? atomicAdd(ctr, 1) : 0, 0);
  }
  if (ks_first < 0) return;

  for (int tile = ks_first; tile >= 0; tile = get_tile()) {
    const TileInfo ti = tile_info(p, tile);
    mf::fence_proxy_async_global();
    const uint8_t* wsrc = p.w2 + ((size_t)(ti.e * 16 + ti.j) * KST) * WST;
#pragma unroll 1
    for (int s = PI; s < KST / 4; s += 2) {
      mf::mbar_wait(empty_base + slot * 8, phase ^ 1);
      if (lane == 0) {
        const uint32_t fb = full_base + slot * 8;
        mf::mbar_expect_tx(fb, 4 * (2048 + 256 + 4096));
#pragma unroll 1
        for (int q = 0; q < 4; ++q) {
          const uint8_t* src = wsrc + (size_t)(4 * s + q) * WST;
          mf::bulk_load(ws_base + slot * WST + q * 2048, src + ti.kb * 2048, 2048, fb, pol_w);
          mf::bulk_load(ws_base + slot * WST + 8192 + q * 256, src + 8192 + ti.kb * 256, 256, fb, pol_w);
          mf::tma_load_2d(xs_base + slot * XST + q * 4096, tmx2, fb, (4 * s + q) * 64, ti.row0);
        }
      }
      slot += 2;
      if (slot >= NS) {
        slot -= NS;
        phase ^= 1;
      }
    }
    if (PI == 0) next = __shfl_sync(0xffffffffu, lane == 0 ? atomicAdd(ctr, 1) : 0, 0);
  }
}

template <bool FAST>
__global__ void __launch_bounds__(NTHREADS, 1) moe_gemm(const __grid_constant__ CUtensorMap tmx,
                                                        const __grid_constant__ CUtensorMap tmx2, const GemmParams p) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  const uint32_t xs_base = smem_u32(smem), ws_base = xs_base + NS * XST;
  uint8_t* stg_base = smem + NS * (XST + WST);
  const uint32_t bar_base = xs_base + NS * (XST + WST) + NCWG * STG_BYTES;
  const uint32_t full_base = bar_base, empty_base = bar_base + NS * 8, tq = bar_base + 2 * NS * 8;
  int* tqs = reinterpret_cast<int*>(smem + NS * (XST + WST) + NCWG * STG_BYTES + 2 * NS * 8 + 32);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) {
    for (int i = 0; i < NS; ++i) {
      mf::mbar_init(full_base + i * 8, 1);
      mf::mbar_init(empty_base + i * 8, NCWG * 4);
    }
    for (int k = 0; k < 2; ++k) {
      mf::mbar_init(tq + 16 * k, 1);
      mf::mbar_init(tq + 16 * k + 8, TQ_READERS);
    }
    mf::fence_barrier_init();
  }
  __syncthreads();
  mf::pdl_wait();
  mf::pdl_trigger();
  const int ntiles = *p.ntiles;
  if (warp < 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(REG_PROD));
    const int wu = __shfl_sync(0xffffffffu, warp, 0);
    if (wu >= 2) return;
    mf::fence_proxy_async_global();
    if (wu == 0)
      producer<0>(&tmx, &tmx2, p, ntiles, xs_base, ws_base, full_base, empty_base, tq, tqs, lane);
    else
      producer<1>(&tmx, &tmx2, p, ntiles, xs_base, ws_base, full_base, empty_base, tq, tqs, lane);
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(REG_CONS));
  const int wg = (warp >> 2) - 1, warp_in_wg = warp & 3;
  uint8_t* stg = stg_base + wg * STG_BYTES;
  uint32_t ring = 0, tph = 0;
  float acc[64];
  int tk = 0, ks_first = -1;
  for (;;) {
    const int tile = tq_read(tq, tqs, tk, tph, lane);
    if (tile < 0) break;
    const TileInfo ti = tile_info(p, tile);
    const int row0 = ti.row0, nvalid = ti.nvalid, e = ti.e, j = ti.j, nb = (nvalid + 31) >> 5;
    if (ti.ks) {
      ks_first = tile;
      break;
    }
#define ML_TILE(NN, G)                                                                                    \
  mainloop<NN, FAST>(acc, xs_base, ws_base, full_base, empty_base, ring, wg, warp_in_wg, lane); \
  epilogue<G, NN>(acc, p, stg, row0, nvalid, e, j, wg, warp_in_wg, lane)
    if (nvalid <= 8) {
      mainloop_ms8<FAST>(acc, xs_base, ws_base, full_base, empty_base, ring, wg, warp_in_wg, lane, KST);
      if (ti.g == 0)
        epilogue_small<0, 8>(acc, p, stg, row0, nvalid, e, j, wg, warp_in_wg, lane);
      else
        epilogue_small<1, 8>(acc, p, stg, row0, nvalid, e, j, wg, warp_in_wg, lane);
    } else if (nvalid <= 16) {
      mainloop<16, FAST>(acc, xs_base, ws_base, full_base, empty_base, ring, wg, warp_in_wg, lane);
      if (ti.g == 0)
        epilogue_small<0, 16>(acc, p, stg, row0, nvalid, e, j, wg, warp_in_wg, lane);
      else
        epilogue_small<1, 16>(acc, p, stg, row0, nvalid, e, j, wg, warp_in_wg, lane);
    } else if (ti.g == 0) {
      switch (nb) {
        case 1: ML_TILE(32, 0); break;
        case 2: if (nvalid <= 48) { ML_TILE(48, 0); } else { ML_TILE(64, 0); } break;
        case 3: if (nvalid <= 80) { ML_TILE(80, 0); } else { ML_TILE(96, 0); } break;
        default: ML_TILE(128, 0); break;
      }
    } else {
      switch (nb) {
        case 1: ML_TILE(32, 1); break;
        case 2: if (nvalid <= 48) { ML_TILE(48, 1); } else { ML_TILE(64, 1); } break;
        case 3: if (nvalid <= 80) { ML_TILE(80, 1); } else { ML_TILE(96, 1); } break;
        default: ML_TILE(128, 1); break;
      }
    }
#undef ML_TILE
    if (ti.g == 0) {
      named_bar(1 + wg, 128);
      if (warp_in_wg == 0 && lane == 0) mf::red_release_gpu_add(p.done + ti.blk, 1);
    }
  }

  if (ks_first < 0) return;
  for (int tile = ks_first; tile >= 0; tile = tq_read(tq, tqs, tk, tph, lane)) {
    const TileInfo ti = tile_info(p, tile);
    mainloop_ms8<FAST>(acc, xs_base + wg * 4096, ws_base, full_base, empty_base, ring, wg, warp_in_wg, lane, KST / 4);
    epilogue_ks(acc, p, stg_base, ti.row0, ti.nvalid, ti.e, ti.j, ti.kb, wg, warp_in_wg, lane);
  }
}


__global__ void __launch_bounds__(256) pre_scatter(const bf16* pn, const int* ids, const int* nvp, int T, int ls,
                                                   const int* rs, int* pos, bf16* xp) {
  __shared__ int sp[8];
  const int t = blockIdx.x, tid = threadIdx.x;
  const bf16* x = pn + (size_t)t * 4096 + tid * 8;
  const int4 v0 = mf::ld_relaxed_v4(x), v1 = mf::ld_relaxed_v4(x + 2048);
  mf::pdl_wait();
  mf::pdl_trigger();
  if (tid < 8) {
    const int nv = nvp ? *nvp : T, r = t * 8 + tid;
    const unsigned e = (unsigned)(ids[r] - ls);
    int p = -1;
    if (t < nv && e < NLOC) p = rs[128 + r / ((8 * T + RH_G - 1) / RH_G) * NLOC + e] + pos[r];
    pos[r] = p;
    sp[tid] = p;
  }
  __syncthreads();
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int p = sp[k];
    if (p < 0) continue;
    bf16* dst = xp + (size_t)p * 4096 + tid * 8;
    *reinterpret_cast<int4*>(dst) = v0;
    *reinterpret_cast<int4*>(dst + 2048) = v1;
  }
}



__global__ void __launch_bounds__(256) post_sum(const bf16* y, const int* pos, const float* tw, const float* ss,
                                                const float* w1, bf16* out) {
  __shared__ float cs[8];
  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, k8 = tid >> 5;
  const int4 pa = mf::ld_relaxed_v4(pos + t * 8), pb = mf::ld_relaxed_v4(pos + t * 8 + 4);
  mf::pdl_wait();
  mf::pdl_trigger();
  const int p[8] = {pa.x, pa.y, pa.z, pa.w, pb.x, pb.y, pb.z, pb.w};
  {
    const int pk = pos[t * 8 + k8];
    float sq = pk >= 0 ? ss[(size_t)pk * 64 + lane] + ss[(size_t)pk * 64 + 32 + lane] : 0.f;
    sq = mf::warp_sum(sq);
    if (lane == 0) cs[k8] = pk >= 0 ? tw[t * 8 + k8] * rsqrtf(sq * (1.f / 4096.f) + 1e-8f) : 0.f;
  }
  __syncthreads();
  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (p[k] < 0) continue;
    const float c = cs[k];
    const bf16* row = y + (size_t)p[k] * 4096 + tid * 8;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint4 u = *reinterpret_cast<const uint4*>(row + h * 2048);
      const uint32_t wd[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(asb(wd[i]));
        acc[h * 8 + 2 * i] += c * f.x;
        acc[h * 8 + 2 * i + 1] += c * f.y;
      }
    }
  }
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const float4 wa = *reinterpret_cast<const float4*>(w1 + h * 2048 + tid * 8);
    const float4 wb = *reinterpret_cast<const float4*>(w1 + h * 2048 + tid * 8 + 4);
    const float wv[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
    uint32_t o[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i] = pack_bf16(acc[h * 8 + 2 * i] * wv[2 * i], acc[h * 8 + 2 * i + 1] * wv[2 * i + 1]);
    *reinterpret_cast<uint4*>(out + (size_t)t * 4096 + h * 2048 + tid * 8) = make_uint4(o[0], o[1], o[2], o[3]);
  }
}







template <int KIND>
__global__ void __launch_bounds__(256) relayout_k(const uint8_t* w, const uint8_t* sf, uint8_t* out, int* flag) {
  constexpr int R = KIND == 13 ? 8192 : 4096, J = KIND == 13 ? 32 : 16;
  constexpr uint8_t P[8][8] = {{0, 1, 2, 9, 16, 17, 18, 25},
                               {10, 11, 12, 19, 26, 27, 28, 3},
                               {6, 7, 8, 15, 22, 23, 24, 31},
                               {20, 21, 32, 39, 4, 5, 48, 55},
                               {40, 41, 42, 49, 56, 57, 58, 33},
                               {34, 35, 36, 43, 50, 51, 52, 59},
                               {44, 45, 46, 53, 60, 61, 62, 37},
                               {38, 13, 14, 47, 54, 29, 30, 63}};
  mf::pdl_wait();
  mf::pdl_trigger();
  const int s = blockIdx.x, j = blockIdx.y, e = blockIdx.z, tid = threadIdx.x;
  const uint8_t* we = w + (size_t)e * R * 2048 + s * 32;
  const uint8_t* se = sf + (size_t)e * R * 256 + s * 4;
  uint8_t* o = out + (((size_t)e * J + j) * KST + s) * WST;
  auto row = [&](int b, int ww, int g, int h) {
    return KIND == 13 ? 128 * j + 32 * b + 8 * ww + g + 4096 * h : 256 * j + 64 * b + 16 * ww + g + 8 * h;
  };
  for (int u = tid; u < 512; u += 256) {
    const int b = u >> 7, ln = u & 127, ww = ln >> 5, g = (ln >> 2) & 7, t = ln & 3;
    uint32_t src[2][8];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint4* rp = reinterpret_cast<const uint4*>(we + (size_t)row(b, ww, g, h) * 2048);
      const uint4 x0 = rp[0], x1 = rp[1];
      src[h][0] = x0.x, src[h][1] = x0.y, src[h][2] = x0.z, src[h][3] = x0.w;
      src[h][4] = x1.x, src[h][5] = x1.y, src[h][6] = x1.z, src[h][7] = x1.w;
    }
    uint32_t q[4];
#pragma unroll
    for (int kp = 0; kp < 2; ++kp) {
      uint64_t v = 0;
#pragma unroll
      for (int c = 0; c < 2; ++c)
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t by = (src[h][2 * (2 * kp + c) + a] >> (8 * t)) & 0xFFu;
#pragma unroll
            for (int i = 0; i < 8; ++i) v |= (uint64_t)((by >> i) & 1u) << P[4 * c + 2 * a + h][i];
          }
      q[2 * kp] = (uint32_t)v, q[2 * kp + 1] = (uint32_t)(v >> 32);
    }
    *reinterpret_cast<uint4*>(o + b * 2048 + ln * 16) = make_uint4(q[0], q[1], q[2], q[3]);
  }
  const int b = tid >> 6, ww = (tid >> 4) & 3, g = (tid >> 1) & 7, h = tid & 1;
  const uint32_t v = *reinterpret_cast<const uint32_t*>(se + (size_t)row(b, ww, g, h) * 256);
  *reinterpret_cast<uint32_t*>(o + 8192 + b * 256 + (ww * 8 + g) * 8 + h * 4) = v;
  const uint32_t neg = v & 0x80808080u, expz = ~v & 0x78787878u;
  bool bad = neg != 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) bad |= ((expz >> (8 * i)) & 0x78u) == 0x78u;
  if (__any_sync(0xffffffffu, bad) && (tid & 31) == 0) atomicOr(flag, 1);
}

}




static int64_t ml_state_ints(int64_t T) {
  const int64_t nr = 8 * T, mb = nr / ml::BM + 32;
  return ((ml::DONE_OFF + mb + 3) & ~3LL) + mb * 384 + 65 * nr;
}

void ml_moe_large(torch::Tensor pn, torch::Tensor ids, torch::Tensor tw, int64_t ls, torch::Tensor w13p,
                  torch::Tensor w2p, torch::Tensor gs13, torch::Tensor gs2, bool fast, torch::Tensor post_w,
                  torch::Tensor out, std::optional<torch::Tensor> nv, torch::Tensor state, torch::Tensor work) {
  using namespace ml;
  const int T = (int)pn.size(0), nr = 8 * T, mb = nr / BM + 32;
  TORCH_CHECK(T > 0 && pn.size(1) == 4096 && pn.is_contiguous() && ids.is_contiguous() && tw.is_contiguous() &&
                  out.is_contiguous() && ids.size(0) == T && ids.size(1) == 8 && tw.size(0) == T && tw.size(1) == 8 &&
                  out.size(0) == T && out.size(1) == 4096 && post_w.numel() == 4096 && post_w.is_contiguous(),
              "moe_large: bad shapes");
  TORCH_CHECK(pn.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16 && ids.scalar_type() == at::kInt &&
                  tw.scalar_type() == at::kFloat && post_w.scalar_type() == at::kFloat &&
                  (!nv.has_value() || nv->scalar_type() == at::kInt),
              "moe_large: bad dtypes");
  TORCH_CHECK(state.numel() >= ml_state_ints(T) && work.numel() >= (int64_t)2 * nr * 4096, "moe_large: small buffers");
  int* st = state.data_ptr<int>();
  const int toff = (DONE_OFF + mb + 3) & ~3;
  int4* tiles = reinterpret_cast<int4*>(st + toff);
  int* pos = st + toff + mb * 384;
  float* ss = reinterpret_cast<float*>(pos + nr);
  bf16* xp = reinterpret_cast<bf16*>(work.data_ptr());
  bf16* inter = xp + (size_t)nr * 4096;
  const int* nvp = nv.has_value() ? nv->data_ptr<int>() : nullptr;
  const int* idp = ids.data_ptr<int>();
  mfh::launch(route_hist, dim3(RH_G), dim3(1024), 0, true, idp, nvp, T, (int)ls, st, tiles, st + CNT_OFF,
              st + DONE_OFF, pos);
  mfh::launch(pre_scatter, dim3(T), dim3(256), 0, true, (const bf16*)pn.data_ptr(), idp, nvp, T, (int)ls,
              (const int*)st, pos, xp);
  GemmParams p;
  p.w = w13p.data_ptr<uint8_t>();
  p.gs = gs13.data_ptr<float>();
  p.out = inter;
  p.tiles = tiles;
  p.ntiles = st + CNT_OFF;
  p.gscale = fast ? 256.f : 524288.f;
  p.ss = ss;
  p.w1 = post_w.data_ptr<float>();
  p.w2 = w2p.data_ptr<uint8_t>();
  p.gs2 = gs2.data_ptr<float>();
  p.out2 = xp;
  p.done = st + DONE_OFF;
  const CUtensorMap tm1 = mfh::tma_2d(xp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, nr, 4096, 4096, 32, 64, CU_TENSOR_MAP_SWIZZLE_128B);
  const CUtensorMap tm2 = mfh::tma_2d(inter, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, nr, 4096, 4096, 32, 64, CU_TENSOR_MAP_SWIZZLE_128B);
  static const int nsm = mfh::num_sms();
  mfh::launch(fast ? moe_gemm<true> : moe_gemm<false>, dim3(nsm), dim3(NTHREADS), SMEM, true, tm1, tm2, p);
  mfh::launch(post_sum, dim3(T), dim3(256), 0, true, (const bf16*)xp, (const int*)pos, (const float*)tw.data_ptr<float>(),
              (const float*)ss, (const float*)post_w.data_ptr<float>(), (bf16*)out.data_ptr());
}

void ml_relayout(torch::Tensor w, torch::Tensor sf, torch::Tensor out, torch::Tensor flag, int64_t kind) {
  const int64_t E = w.size(0), R = kind == 13 ? 8192 : 4096;
  TORCH_CHECK(w.is_contiguous() && sf.is_contiguous() && w.size(1) == R && w.size(2) == 2048 && sf.size(0) == E &&
                  sf.size(1) == R && sf.size(2) == 256 && out.numel() == E * R * 2304,
              "relayout: bad shapes");
  const dim3 grid(64, (unsigned)(R / 256), (unsigned)E);
  auto k = kind == 13 ? ml::relayout_k<13> : ml::relayout_k<2>;
  mfh::launch(k, grid, dim3(256), 0, true, (const uint8_t*)w.data_ptr(), (const uint8_t*)sf.data_ptr(),
              out.data_ptr<uint8_t>(), flag.data_ptr<int>());
}

#ifndef ML_NO_PYBIND
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("moe_large", &ml_moe_large);
  m.def("relayout", &ml_relayout);
}
#endif
