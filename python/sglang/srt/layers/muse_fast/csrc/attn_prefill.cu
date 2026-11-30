



namespace mfap {
constexpr int LW = 3, TOK = 8 * LW, BN = 128, NJ = BN / 8, NK = BN / 32, ST = 6;
constexpr int KB = BN * 64, VB = 72 * BN, NTH = 128 + LW * 128;
constexpr int SMEM = ST * (KB + VB) + 1024 + 256;
constexpr int REGP = 24, REGC = 160, POLY = 1, POFF = 8, NBIN = 2048, MAXB = 1024;



struct Req {
  int qs, L, ctx, kst, kvo, nkeys, r0, r1;
};

DEV void unit_range(int L, int ctx, int kst, int W, int qb, int& lo, int& hi) {
  const int t0 = qb * TOK, tlast = min(L, t0 + TOK) - 1;
  lo = W ? max(0, ctx + t0 - W + 1 - kst) / BN : 0;
  hi = (ctx + tlast + 1 - kst + BN - 1) / BN;
}


DEV int block_scan(int v, int* ws) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int x = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, x, o);
    if (lane >= o) x += y;
  }
  if (lane == 31) ws[warp] = x;
  __syncthreads();
  if (warp == 0) {
    int s = ws[lane];
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int y = __shfl_up_sync(0xffffffffu, s, o);
      if (lane >= o) s += y;
    }
    ws[lane] = s;
  }
  __syncthreads();
  const int r = x - v + (warp ? ws[warp - 1] : 0);
  __syncthreads();
  return r;
}

DEV int upper_idx(const int* off, int n, int i) {
  int lo = 0, hi = n - 1;
  while (lo < hi) {
    const int m = (lo + hi + 1) >> 1;
    if (off[m] <= i) lo = m; else hi = m - 1;
  }
  return lo;
}




__global__ void __launch_bounds__(1024, 1) plan_kernel(const int* cu_q, const int* seqlens, int B, int W, int ns,
                                                       int max_items, int max_kb, Req* req, int* items, int* blk,
                                                       int* counts) {
  __shared__ int hist[NBIN], s_ioff[MAXB + 1], s_koff[MAXB + 1], ws[32];
  __shared__ int4 s_r[MAXB];
  const int tid = threadIdx.x;
  for (int i = tid; i < NBIN; i += 1024) hist[i] = 0;
  mf::pdl_wait();
  mf::pdl_trigger();
  int nq = 0, nk = 0, nkeys = 0;
  int4 r = make_int4(0, 0, 0, 0);
  if (tid < B) {
    const int q0 = cu_q[tid], L = cu_q[tid + 1] - q0, sl = seqlens[tid], ctx = sl - L;
    r = make_int4(q0, L, ctx, W ? max(0, ctx - W + 1) : 0);
    if (L > 0) {
      nkeys = sl - r.w;
      nq = (L + TOK - 1) / TOK * ns;
      nk = (nkeys + BN - 1) / BN;
    }
  }
  const int iq = block_scan(nq, ws), ik = block_scan(nk, ws);
  if (tid < B) {
    s_r[tid] = r;
    s_ioff[tid] = iq;
    s_koff[tid] = ik;
    req[tid] = Req{r.x, r.y, r.z, r.w, ik * BN, nkeys, 0, 0};
    if (tid == B - 1) {
      s_ioff[B] = iq + nq;
      s_koff[B] = ik + nk;
    }
  }
  __syncthreads();
  const int n_items = min(s_ioff[B], max_items), n_kb = min(s_koff[B], max_kb);
  auto cost = [&](int i, int& code) {
    const int b = upper_idx(s_ioff, B, i), j = i - s_ioff[b], qb = j / ns, sp = j - qb * ns;
    const int4 q = s_r[b];
    int lo, hi;
    unit_range(q.y, q.z, q.w, W, qb, lo, hi);
    const int n = hi - lo;
    code = (b << 20) | (qb << 4) | sp;
    return min(n * (sp + 1) / ns - n * sp / ns, NBIN - 1);
  };
  for (int i = tid; i < n_items; i += 1024) {
    int code;
    atomicAdd(&hist[cost(i, code)], 1);
  }
  __syncthreads();
  {
    const int c0 = hist[NBIN - 1 - 2 * tid], c1 = hist[NBIN - 2 - 2 * tid];
    const int e = block_scan(c0 + c1, ws);
    hist[NBIN - 1 - 2 * tid] = e;
    hist[NBIN - 2 - 2 * tid] = e + c0;
  }
  __syncthreads();
  for (int i = tid; i < n_items; i += 1024) {
    int code;
    const int pos = atomicAdd(&hist[cost(i, code)], 1);
    items[pos] = code;
  }
  for (int i = tid; i < n_kb; i += 1024) blk[i] = upper_idx(s_koff, B, i);
  if (tid == 0) {
    counts[0] = n_items;
    counts[1] = n_kb;
    counts[2] = cu_q[B];
  }
}

struct Params {
  const uint8_t* q;
  const __nv_bfloat16* gate;
  __nv_bfloat16* out;
  const Req* req;
  const int* items;
  const int* counts;
  float* part_o;
  float2* part_ml;
  int ld_gate, ktot, window, nsplit, T;
  float c;

  const long long* own_off;
  long long own_rpo, own_ld;
};

DEV void ffence(float& r) { asm volatile("" : "+f"(r)::"memory"); }

DEV uint32_t pin(uint32_t x) {
  uint32_t y;
  asm volatile("mov.b32 %0, %1;" : "=r"(y) : "r"(x));
  return y;
}
DEV uint64_t pin64(uint64_t x) {
  uint64_t y;
  asm volatile("mov.b64 %0, %1;" : "=l"(y) : "l"(x));
  return y;
}

DEV uint64_t desc64(uint32_t a) {
  return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
DEV uint32_t pack_e4m3(float lo0, float lo1, float hi0, float hi1) {
  uint16_t a, b;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(a) : "f"(lo1), "f"(lo0));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(b) : "f"(hi1), "f"(hi0));
  return (uint32_t)a | ((uint32_t)b << 16);
}

DEV float ex2_p2(float x) {
  x = fmaxf(x, -127.f);
  const float t = x + 12582912.f;
  const float f = x - (t - 12582912.f);
  const float p = fmaf(fmaf(0.2378887f, f, 0.70340478f), f, 1.00050706f);
  return __int_as_float(__float_as_int(p) + (__float_as_int(t) << 23));
}
DEV float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

#define AP_F4(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3])
#define AP_F16(i) AP_F4(i), AP_F4(i + 4), AP_F4(i + 8), AP_F4(i + 12)

DEV void wg_pv(float* d, const uint32_t* a, uint64_t db) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,"
      "%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, 1, 1, 1;\n"
      : AP_F16(0), AP_F16(16), AP_F4(32)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}

DEV void wg_qk(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\nwgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,"
      "%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,"
      "%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, %68, p, 1, 1;\n}\n"
      : AP_F16(0), AP_F16(16), AP_F16(32), AP_F16(48)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
#undef AP_F16
#undef AP_F4

DEV void bar_wait(uint32_t a, uint32_t ph) {
  asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}\n" ::"r"(a),
               "r"(ph)
               : "memory");
}



template <bool WIN, bool OWN>
__global__ void __launch_bounds__(NTH, 1)
    attn_kernel(const __grid_constant__ CUtensorMap tk, const __grid_constant__ CUtensorMap tv, const Params p) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  if (threadIdx.x == 0) {
    mf::prefetch_tma(&tk);
    mf::prefetch_tma(&tv);
  }
  mf::pdl_wait();
  const int item = blockIdx.x >> 1, h = blockIdx.x & 1;
  if (item >= p.counts[0]) return;
  mf::pdl_trigger();
  const int code = p.items[item];
  const int b = code >> 20, qb = (code >> 4) & 0xFFFF, sp = code & 15;
  const int4 rq = reinterpret_cast<const int4*>(p.req)[2 * b];
  const int kvo = p.req[b].kvo;
  const int qs = rq.x, L = rq.y, ctx = rq.z, kst = rq.w;
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  const uint32_t k_s = mf::smem_u32(smem), v_s = k_s + ST * KB;
  const uint32_t bar = v_s + ST * VB;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int W = WIN ? p.window : 0;
  const int t0 = qb * TOK;
  int kblo, kbhi;
  unit_range(L, ctx, kst, W, qb, kblo, kbhi);
  const int nkb_all = kbhi - kblo;
  const int kb0 = kblo + nkb_all * sp / p.nsplit, kb1 = kblo + nkb_all * (sp + 1) / p.nsplit;
  for (int i = threadIdx.x; i < ST * 2 * BN; i += NTH)
    reinterpret_cast<uint32_t*>(smem + ST * KB + (i / (2 * BN)) * VB + 64 * BN)[i % (2 * BN)] = 0x38383838u;
  mf::fence_proxy_async_smem();
  if (threadIdx.x == 0) {
    for (int i = 0; i < ST; ++i) {
      mf::mbar_init(bar + 8 * i, 1);
      mf::mbar_init(bar + 8 * ST + 8 * i, LW * 4);
    }
    mf::fence_barrier_init();
  }
  __syncthreads();
  if (warp < 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(REGP));
    if (warp == 0 && lane == 0) {
      const int krow = h * p.ktot + kvo;
      for (int i = 0; i < kb1 - kb0; ++i) {
        const int s = i % ST;
        bar_wait(bar + 8 * ST + 8 * s, ((i / ST) & 1) ^ 1);
        const uint32_t fb = bar + 8 * s;
        mf::mbar_expect_tx(fb, KB + 64 * BN);
        mf::tma_load_2d(k_s + s * KB, &tk, fb, 0, krow + (kb0 + i) * BN);
        mf::tma_load_2d(v_s + s * VB, &tv, fb, kvo + (kb0 + i) * BN, h * 64);
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(REGC));
  const int wg = (warp >> 2) - 1, w = warp & 3, g = lane >> 2, t = lane & 3;

  const int tokA = t0 + 8 * wg + 2 * w, tokB = tokA + 1;
  const int posA = ctx + tokA - kst, posB = ctx + tokB - kst;
  const float c = p.c;
  float o[36];
#pragma unroll
  for (int i = 0; i < 36; ++i) o[i] = 0.f;
  const int head = 8 * h + g;
  uint32_t qa[2][4];
  {
    const uint8_t* qA = p.q + ((size_t)(qs + min(tokA, L - 1)) * 16 + head) * 64;
    const uint8_t* qB = p.q + ((size_t)(qs + min(tokB, L - 1)) * 16 + head) * 64;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      qa[k][0] = *reinterpret_cast<const uint32_t*>(qA + 32 * k + 4 * t);
      qa[k][1] = *reinterpret_cast<const uint32_t*>(qB + 32 * k + 4 * t);
      qa[k][2] = *reinterpret_cast<const uint32_t*>(qA + 32 * k + 16 + 4 * t);
      qa[k][3] = *reinterpret_cast<const uint32_t*>(qB + 32 * k + 16 + 4 * t);
    }
  }

  float mA = -1e30f, mB = -1e30f, thA = -1e30f, thB = -1e30f, eoA = (float)POFF + 1e30f, eoB = (float)POFF + 1e30f;
  float sc[BN / 2];
  uint32_t pa[NK][4];
  const int nkb = kb1 - kb0;
  const uint64_t kd0 = pin64(desc64(k_s)), vd0 = pin64(mf::desc_kmajor_sw128(v_s));
  const uint32_t fbar = pin(bar), ebar = pin(bar + 8 * ST);
  const bool lane0 = pin(lane) == 0;
  int slot = 0, pslot = 0;
  uint32_t phase = 0;
  for (int i = 0; i < nkb; ++i) {
    bar_wait(fbar + 8 * slot, phase);
    const uint64_t kd = kd0 + (uint64_t)(slot * (KB >> 4));
    mf::wg_fence();
    wg_qk(sc, qa[0], kd, 0);
    wg_qk(sc, qa[1], kd + 2, 1);
    mf::wg_commit();
    mf::wg_wait<0>();
#pragma unroll
    for (int x = 0; x < BN / 2; ++x) ffence(sc[x]);
#pragma unroll
    for (int x = 0; x < 36; ++x) ffence(o[x]);
    if (i > 0) {
      __syncwarp();
      if (lane0) mf::mbar_arrive(ebar + 8 * pslot);
    }
    const int k0 = (kb0 + i) * BN;
    if (k0 + BN - 1 > posA) {
#pragma unroll
      for (int j = 0; j < NJ; ++j) {
        const int key = k0 + 8 * j + 2 * t;
        if (key > posA) sc[4 * j] = -INFINITY;
        if (key + 1 > posA) sc[4 * j + 1] = -INFINITY;
        if (key > posB) sc[4 * j + 2] = -INFINITY;
        if (key + 1 > posB) sc[4 * j + 3] = -INFINITY;
      }
    }
    if (WIN && k0 <= posB - W) {
#pragma unroll
      for (int j = 0; j < NJ; ++j) {
        const int key = k0 + 8 * j + 2 * t;
        if (key <= posA - W) sc[4 * j] = -INFINITY;
        if (key + 1 <= posA - W) sc[4 * j + 1] = -INFINITY;
        if (key <= posB - W) sc[4 * j + 2] = -INFINITY;
        if (key + 1 <= posB - W) sc[4 * j + 3] = -INFINITY;
      }
    }
    {
      float tA[NJ], tB[NJ];
#pragma unroll
      for (int j = 0; j < NJ; ++j) {
        tA[j] = fmaxf(sc[4 * j], sc[4 * j + 1]);
        tB[j] = fmaxf(sc[4 * j + 2], sc[4 * j + 3]);
      }
#define AP_TREE(WD)                                         \
  _Pragma("unroll") for (int j = 0; j < WD; ++j) {          \
    tA[j] = fmaxf(tA[j], tA[j + WD]);                       \
    tB[j] = fmaxf(tB[j], tB[j + WD]);                       \
  }
      AP_TREE(8) AP_TREE(4) AP_TREE(2) AP_TREE(1)
#undef AP_TREE
      float xA = tA[0], xB = tB[0];
      xA = fmaxf(xA, __shfl_xor_sync(0xffffffffu, xA, 1));
      xB = fmaxf(xB, __shfl_xor_sync(0xffffffffu, xB, 1));
      xA = fmaxf(xA, __shfl_xor_sync(0xffffffffu, xA, 2));
      xB = fmaxf(xB, __shfl_xor_sync(0xffffffffu, xB, 2));
      if (xA > thA) {
        const float mn = xA * c, f = ex2(mA - mn);
        mA = mn;
        thA = xA;
        eoA = (float)POFF - mn;
#pragma unroll
        for (int j = 0; j < 9; ++j) {
          o[4 * j] *= f;
          o[4 * j + 1] *= f;
        }
      }
      if (xB > thB) {
        const float mn = xB * c, f = ex2(mB - mn);
        mB = mn;
        thB = xB;
        eoB = (float)POFF - mn;
#pragma unroll
        for (int j = 0; j < 9; ++j) {
          o[4 * j + 2] *= f;
          o[4 * j + 3] *= f;
        }
      }
    }

#pragma unroll
    for (int q = 0; q < NK; ++q) {
      float e[16];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int j = 4 * q + u;
#pragma unroll
        for (int v = 0; v < 4; ++v) {
          const float x = fmaf(sc[4 * j + v], c, v < 2 ? eoA : eoB);
          e[4 * u + v] = j < POLY ? ex2_p2(x) : ex2(x);
        }
      }
      pa[q][0] = pack_e4m3(e[0], e[1], e[4], e[5]);
      pa[q][1] = pack_e4m3(e[2], e[3], e[6], e[7]);
      pa[q][2] = pack_e4m3(e[8], e[9], e[12], e[13]);
      pa[q][3] = pack_e4m3(e[10], e[11], e[14], e[15]);
    }
    const uint64_t vd = vd0 + (uint64_t)(slot * (VB >> 4));
    mf::wg_fence();
#pragma unroll
    for (int q = 0; q < NK; ++q) wg_pv(o, pa[q], vd + 2 * q);
    mf::wg_commit();
    pslot = slot;
    if (++slot == ST) {
      slot = 0;
      phase ^= 1;
    }
  }

  uint32_t gv[2][8];
  if (p.nsplit == 1) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int tok = qs + min(r ? tokB : tokA, L - 1);
      const uint32_t* gp = reinterpret_cast<const uint32_t*>(p.gate + (size_t)tok * p.ld_gate + head * 64);
#pragma unroll
      for (int j = 0; j < 8; ++j) gv[r][j] = gp[4 * j + t];
    }
  }
  mf::wg_wait<0>();
#pragma unroll
  for (int x = 0; x < 36; ++x) ffence(o[x]);
  if (p.nsplit > 1) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int tok = r ? tokB : tokA;
      if (tok >= L) continue;
      const size_t row = ((size_t)sp * p.T + qs + tok) * 16 + head;
      const float l = o[32 + 2 * r], il = l > 0.f ? 1.f / l : 0.f;
      float* op = p.part_o + row * 64;
#pragma unroll
      for (int j = 0; j < 8; ++j)
        *reinterpret_cast<float2*>(op + 8 * j + 2 * t) = make_float2(o[4 * j + 2 * r] * il, o[4 * j + 2 * r + 1] * il);
      if (t == 0) p.part_ml[row] = make_float2(r ? mB : mA, l);
    }
    return;
  }

  const float iA = 1.f / o[32], iB = 1.f / o[34];
  float qA = 0.f, qB = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    o[4 * j] *= iA;
    o[4 * j + 1] *= iA;
    o[4 * j + 2] *= iB;
    o[4 * j + 3] *= iB;
    qA += o[4 * j] * o[4 * j] + o[4 * j + 1] * o[4 * j + 1];
    qB += o[4 * j + 2] * o[4 * j + 2] + o[4 * j + 3] * o[4 * j + 3];
  }
  qA += __shfl_xor_sync(0xffffffffu, qA, 1);
  qA += __shfl_xor_sync(0xffffffffu, qA, 2);
  qB += __shfl_xor_sync(0xffffffffu, qB, 1);
  qB += __shfl_xor_sync(0xffffffffu, qB, 2);
  const float nrA = rsqrtf(qA / 64.f + 1e-5f), nrB = rsqrtf(qB / 64.f + 1e-5f);
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int tok = r ? tokB : tokA;
    if (tok >= L) continue;
    __nv_bfloat16* op;
    if constexpr (OWN) {
      const long long row = qs + tok, ow = row / p.own_rpo;
      op = p.out + __ldg(p.own_off + ow) + (row - ow * p.own_rpo) * p.own_ld + head * 64;
    } else {
      op = p.out + (size_t)(qs + tok) * 1024 + head * 64;
    }
    const float nr = r ? nrB : nrA;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float2 gg = __bfloat1622float2(mf::asb(gv[r][j]));
      const float v0 = o[4 * j + 2 * r] * nr * __fdividef(1.f, 1.f + __expf(-gg.x));
      const float v1 = o[4 * j + 2 * r + 1] * nr * __fdividef(1.f, 1.f + __expf(-gg.y));
      *reinterpret_cast<__nv_bfloat162*>(op + 8 * j + 2 * t) = __floats2bfloat162_rn(v0, v1);
    }
  }
}
}

void ap_plan(torch::Tensor cu_q, torch::Tensor seqlens, int64_t B, int64_t window, int64_t ns, torch::Tensor req,
             torch::Tensor items, torch::Tensor blk, torch::Tensor counts) {
  TORCH_CHECK(B >= 1 && B <= mfap::MAXB && ns >= 1 && ns <= 15, "attn_prefill plan: bad B / ns");
  mfh::launch(mfap::plan_kernel, dim3(1), dim3(1024), 0, true, (const int*)cu_q.data_ptr<int>(),
              (const int*)seqlens.data_ptr<int>(), (int)B, (int)window, (int)ns, (int)items.numel(), (int)blk.numel(),
              (mfap::Req*)req.data_ptr<int>(), items.data_ptr<int>(), blk.data_ptr<int>(), counts.data_ptr<int>());
}

void ap_attn(torch::Tensor q8, torch::Tensor khm, torch::Tensor vt, torch::Tensor gate, torch::Tensor out,
             torch::Tensor req, torch::Tensor items, torch::Tensor counts, torch::Tensor part_o, torch::Tensor part_ml,
             int64_t ktot, int64_t window, int64_t ns, double scale, c10::optional<torch::Tensor> own_off,
             int64_t own_rpo, int64_t own_ld) {
  using namespace mfap;
  const int64_t max_items = items.numel();
  if (max_items == 0) return;
  const CUtensorMap tk = mfh::tma_2d(khm.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, 2 * ktot, 64, 64, BN, 64,
                                     CU_TENSOR_MAP_SWIZZLE_64B);
  const CUtensorMap tv = mfh::tma_2d(vt.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, 128, ktot, ktot, 64, BN,
                                     CU_TENSOR_MAP_SWIZZLE_128B);
  Params p;
  p.q = (const uint8_t*)q8.data_ptr();
  p.gate = (const __nv_bfloat16*)gate.data_ptr();
  p.ld_gate = (int)gate.stride(0);
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.req = (const Req*)req.data_ptr<int>();
  p.items = items.data_ptr<int>();
  p.counts = counts.data_ptr<int>();
  p.part_o = ns > 1 ? part_o.data_ptr<float>() : nullptr;
  p.part_ml = ns > 1 ? (float2*)part_ml.data_ptr<float>() : nullptr;
  p.ktot = (int)ktot;
  p.window = (int)window;
  p.nsplit = (int)ns;
  p.T = (int)q8.size(0);
  p.c = (float)(scale * 1.4426950408889634);
  p.own_off = own_off.has_value() ? (const long long*)own_off->data_ptr<int64_t>() : nullptr;
  p.own_rpo = own_rpo;
  p.own_ld = own_ld;
  const dim3 grid((unsigned)(2 * max_items));
  const bool own = p.own_off != nullptr;
  if (window > 0 && own) mfh::launch(attn_kernel<true, true>, grid, dim3(NTH), SMEM, true, tk, tv, p);
  else if (window > 0) mfh::launch(attn_kernel<true, false>, grid, dim3(NTH), SMEM, true, tk, tv, p);
  else if (own) mfh::launch(attn_kernel<false, true>, grid, dim3(NTH), SMEM, true, tk, tv, p);
  else mfh::launch(attn_kernel<false, false>, grid, dim3(NTH), SMEM, true, tk, tv, p);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("plan", &ap_plan);
  m.def("attn", &ap_attn);
}
