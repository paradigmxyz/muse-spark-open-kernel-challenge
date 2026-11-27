#define MOE_SM90_GROUPS 32
#include "nvfp4_moe_sm90_common.cuh"

namespace sglang {
enum : int { kKDim = 4096, kKSteps = kKDim / 64, kMaxExperts = 32, kSlotKSteps = 2 };
using cu32p = const u32* __restrict__;
using u32p = u32* __restrict__;
using cu64p = const u64* __restrict__;
#ifdef MOE_SM90_SMALL_BATCH
enum : int { kChunk = 16, kPermuteX = 0 };
#else
enum : int { kChunk = 64, kPermuteX = 1 };
#endif

// clang-format off
SGL_DEVICE float bf16_lo(u32 v) { return __uint_as_float(v << 16); }
SGL_DEVICE float bf16_hi(u32 v) { return __uint_as_float(v & 0xffff0000u); }
SGL_DEVICE uint4 ld_relaxed_v4(const void* p) {
  uint4 r;
  asm volatile("ld.relaxed.gpu.global.v4.u32 {%0,%1,%2,%3},[%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
SGL_DEVICE int ld_relaxed_s32(const int* p) { int r; asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(r) : "l"(p)); return r; }
SGL_DEVICE void cpa16_h(u32 s, const void* g, u64 p) { asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" ::"r"(s), "l"(g), "l"(p)); }
SGL_DEVICE void cpa16(u32 s, const void* g) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(s), "l"(g)); }
// clang-format on

SGL_DEVICE float warp_sum16(float s) {
#pragma unroll
  for (int d = 16; d >= 1; d >>= 1)
    s += __shfl_xor_sync(kAll, s, d);
  return s;
}

SGL_DEVICE void rms_slice(u32& lo, u32& hi, const u32* wt, float eps) {
  __shared__ float ws[32];
  const float v[4] = {bf16_lo(lo), bf16_hi(lo), bf16_lo(hi), bf16_hi(hi)};
  float s = warp_sum16(fmaf(v[3], v[3], fmaf(v[2], v[2], fmaf(v[1], v[1], v[0] * v[0]))));
  if ((threadIdx.x & 31) == 0) ws[threadIdx.x >> 5] = s;
  __syncthreads();
  const float r = rsqrtf(warp_sum16(ws[threadIdx.x & 31]) * (1.f / 4096.f) + eps);
  const float w[4] = {bf16_lo(wt[0]), bf16_hi(wt[0]), bf16_lo(wt[1]), bf16_hi(wt[1])};
  lo = pack_bf16x2(w[0] * (r * v[0]), w[1] * (r * v[1]));
  hi = pack_bf16x2(w[2] * (r * v[2]), w[3] * (r * v[3]));
}

// clang-format off
extern "C" __global__ void __launch_bounds__(1024) nvfp4_moe_sm90_route(
    cip ids, int np, int ls, cip lsp, int lc, ip plist, i4p chunks, ip nchunks,
    ip cnts, int ncnt, cu32p x, u32p xp, cu32p nw, float eps, ip eh) {
  asm volatile("griddepcontrol.launch_dependents;");
  // clang-format on
  const int tid = threadIdx.x;
  if (blockIdx.x > 0) {
    const int row = blockIdx.x - 1, kc = tid >> 4, c = (tid >> 2) & 3, j = tid & 3;
    const u32* src = x + (size_t)row * 2048 + (kc * 64 + 16 * c + 4 * j) / 2;
    u32 lo = src[0], hi = src[1];
    if (nw != nullptr) rms_slice(lo, hi, nw + 2 * tid, eps);
    u32* dst = xp + (size_t)row * 2048 + (kPermuteX ? (kc * 64 + 16 * j + 2 * c) / 2 : 2 * tid);
    dst[0] = lo;
    dst[kPermuteX ? 4 : 1] = hi;
    return;
  }
  for (int i = tid; i < ncnt; i += blockDim.x)
    cnts[i] = 0;
  __shared__ int cts[kMaxExperts], cur[kMaxExperts];
  const int eb = ls + (lsp ? lsp[0] : 0);
  if (tid < kMaxExperts) cts[tid] = 0;
  __syncthreads();
  for (int i = tid; i < np; i += blockDim.x)
    if ((unsigned)(ids[i] - eb) < (unsigned)lc) atomicAdd(&cts[ids[i] - eb], 1);
  __syncthreads();
  if (tid < 32) {
    const int cc = tid < lc ? cts[tid] : 0;
    if (eh != nullptr && cc > 0) {
      atomicAdd(eh + 2 * tid, 1);
      atomicAdd(eh + 2 * tid + 1, cc);
    }
    const int o = warp_scan(cc, tid), k = warp_scan((cc + kChunk - 1) / kChunk, tid);
    const int o0 = o - cc, nf = cc / kChunk, rem = cc - nf * kChunk;
    const int f = warp_scan(nf, tid), tf = __shfl_sync(kAll, f, 31);
    int rk = 0;
    for (int l = 0; l < 32; l++) {
      const int rl = __shfl_sync(kAll, rem, l);
      rk += rl > rem || (rl == rem && l < tid);
    }
    if (tid < lc) {
      cur[tid] = o0;
      for (int q = 0; q < nf; q++)
        chunks[f - nf + q] = make_int4(tid, o0 + q * kChunk, kChunk, 0);
      if (rem > 0) chunks[tf + rk] = make_int4(tid, o0 + nf * kChunk, rem, 0);
    }
    if (tid == 31) nchunks[0] = k;
  }
  __syncthreads();
  for (int i = tid; i < np; i += blockDim.x)
    if ((unsigned)(ids[i] - eb) < (unsigned)lc) plist[atomicAdd(&cur[ids[i] - eb], 1)] = i;
}

#ifndef MOE_SM90_SMALL_BATCH
template <int GM>
struct SLayout {
  static constexpr int kWT = (GM == 0) ? 2 : 1, kXB = kChunk * 128;
  static constexpr int kWB = 8 * kWT * 32 * 16, kScB = 8 * kWT * 32 * 2;
  static constexpr int kSB = (kXB + kWB + kScB + 1023) / 1024 * 1024;
  static constexpr int kStg = MOE_SM90_STAGES, kPf = MOE_SM90_PREFETCH;
};

// clang-format off
template <int GM, int NT>
SGL_DEVICE void chunk_gemm(cu4p wts, cu4p scs, float gscale, cu16p act, u16p dst, const int* xr,
    const int* pair_idx, int n, u8* rptr, int group, fp sum_sq, cu16p nw, float (*wsums)[kChunk]) {
  using G = SLayout<GM>;
  // clang-format on
  constexpr int kWT = G::kWT, kWB = G::kWB;
  constexpr int kNSB = (NT * 128 + kWB + G::kScB + 1023) / 1024 * 1024;
  constexpr int kSS = (G::kStg * G::kSB) / (kSlotKSteps * kNSB) >= 3 ? kSlotKSteps : 1;
  constexpr int kXB = kSS > 1 ? NT * 128 : G::kXB;
  constexpr int kSB = kSS > 1 ? (kXB + kWB + G::kScB + 1023) / 1024 * 1024 : G::kSB;
  constexpr int kSlB = kSS * kSB, kSl = kSS > 1 ? (G::kStg * G::kSB) / kSlB : G::kStg;
  static_assert(kSl <= 8, "ring");
  constexpr int kPS = kSS > 1 ? kSl - 2 : G::kPf, kSteps = kKSteps / kSS;
  static_assert(kKSteps % kSS == 0 && kSl - kPS >= 2 && kPS >= 1, "ring");
  constexpr int kXC = (NT * 8 + 255) / 256, kWC = (8 * kWT * 32) / 256, kTiles = (GM == 0) ? 512 : 256;
  const int tid = threadIdx.x, ln = tid & 31, ws = tid >> 5, g = ln >> 2, c = ln & 3;
  const u32 ring = (u32)__cvta_generic_to_shared(rptr);
  auto tidx = [&](int w, int t) { return (GM == 0) ? 2 * (8 * group + w) + t : 8 * group + w; };
  const u16* xs[kXC];
  bool xon[kXC];
  for (int i = 0; i < kXC; i++) {
    int v = tid + 256 * i;
    xon[i] = v < NT * 8;
    xs[i] = act + (size_t)xr[xon[i] ? (v >> 3) : 0] * kKDim + (v & 7) * 8;
  }
  const bool son = tid < 8 * kWT * 4;
  const uint4* ssrc = scs + (size_t)tidx(son ? tid / (kWT * 4) : 0, (tid / 4) % kWT) * 4 + (tid & 3);
  u64 pol = 0;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  float acc[kWT][NT / 2];
  zero_fill(acc);
  const u64 d0 = smem_desc(ring);
  u32 A[kWT][4][4];
  static_assert(kWC == 1 || GM == 0, "wc");
  const u32 xd0 = (tid >> 3) * 128 + (((tid & 7) ^ ((tid >> 3) & 7)) << 4), wd0 = (u32)(ws * kWT * 32 + ln);
  const uint4* w0 = wts + (size_t)tidx(ws, 0) * 32 + ln;
  constexpr int kWS = GM == 0 ? 32 : 256;
  constexpr u32 kWDS = GM == 0 ? 512u : 4096u;
  auto load_sl = [&](u32 sl) {
    for (int h = 0; h < kSS; h++) {
      const u32 buf = sl + h * kSB;
      for (int i = 0; i < kXC; i++)
        if (NT * 8 >= 256 * (i + 1) || xon[i]) cpa16(buf + xd0 + 4096 * i, xs[i] + h * 64);
      u32 wd;
      asm("mad.lo.u32 %0, %1, 16, %2;" : "=r"(wd) : "r"(wd0), "r"(buf + kXB));
      for (int i = 0; i < kWC; i++)
        cpa16_h(wd + kWDS * i, w0 + i * kWS + h * (kTiles * 32), pol);
      if (son) {
        u32 sd;
        asm("mad.lo.u32 %0, %1, 16, %2;" : "=r"(sd) : "r"(tid), "r"(buf + kXB + kWB));
        cpa16_h(sd, ssrc + h * (kTiles * 4), pol);
      }
    }
    for (int i = 0; i < kXC; i++)
      xs[i] += kSS * 64;
    w0 += kSS * kTiles * 32;
    ssrc += kSS * kTiles * 4;
  };
  for (int t = 0; t < kPS; t++) {
    load_sl(ring + t * kSlB);
    asm volatile("cp.async.commit_group;");
  }
  u32 rd = 0, wr = (u32)(kPS * kSlB);
  u64 dk[kSS * 4];
  for (int q = 0; q < kSS * 4; q++)
    asm volatile("mov.b64 %0, %1;" : "=l"(dk[q]) : "l"((u64)((q >> 2) * (kSB >> 4) + 2 * (q & 3))));
#pragma unroll 1
  for (int stp = 0; stp < kSteps; stp++) {
    asm volatile("cp.async.wait_group %0;" ::"n"(kPS - 1));
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    if (stp + kPS < kSteps) load_sl(ring + wr);
    asm volatile("cp.async.commit_group;");
    wr = (wr + kSlB == (u32)(kSl * kSlB)) ? 0u : wr + kSlB;
    const u64 db = d0 + (u64)(rd >> 4);
    for (int h = 0; h < kSS; h++) {
      const u32 buf = ring + rd + h * kSB;
      uint4 wq[kWT];
      u32 sc[kWT];
      for (int t = 0; t < kWT; t++) {
        wq[t] = lds_v4(buf + kXB + ((ws * kWT + t) * 32 + ln) * 16);
        sc[t] = lds_u16(buf + kXB + kWB + ((ws * kWT + t) * 32 + ln) * 2);
      }
      wgmma_wait<0>();
      for (int t = 0; t < kWT; t++) {
        u32 qs[4] = {wq[t].x, wq[t].y, wq[t].z, wq[t].w}, sb = e4m3_bf16x2(sc[t]);
        for (int j = 0; j < 4; j++)
          deq_e2m1(qs[j], sb, A[t][j]);
      }
      wgmma_fence();
      for (int j = 0; j < 4; j++)
        for (int t = 0; t < kWT; t++)
          Wgmma<NT>::run(acc[t], A[t][j], h == 0 && j == 0 ? db : db + dk[h * 4 + j]);
      wgmma_commit();
    }
    rd = (rd + kSlB == (u32)(kSl * kSlB)) ? 0u : rd + kSlB;
  }
  wgmma_wait<0>();
  const int t0 = tidx(ws, 0);
  __syncthreads();
  u16* tl = (u16*)rptr;
  if constexpr (GM == 0) {
    const int p0 = permute_k((t0 >> 1) * 16 + g) - group * 128, p1 = permute_k((t0 >> 1) * 16 + g + 8) - group * 128;
    for (int i = 0; i < NT / 8; i++)
      for (int q = 0; q < 4; q++) {
        const int t = q >> 1, col = 8 * i + 2 * c + (q & 1);
        tl[col * 136 + (t ? p1 : p0)] =
            float_to_bf16(swiglu(acc[t][4 * i + (q & 1)], acc[t][4 * i + 2 + (q & 1)], gscale));
      }
  } else {
    const float w0 = 1.f + bf16_lo(nw[t0 * 16 + g]), w1 = 1.f + bf16_lo(nw[t0 * 16 + g + 8]);
    for (int i = 0; i < NT / 8; i++) {
      float sc[2] = {};
      for (int q = 0; q < 4; q++) {
        const u16 b = float_to_bf16(round_to_bf16(acc[0][4 * i + q]) * gscale);
        tl[(8 * i + 2 * c + (q & 1)) * 136 + ws * 16 + g + 8 * (q >> 1)] = b;
        const float z = bf16_lo(b) * ((q >> 1) ? w1 : w0);
        sc[q & 1] += z * z;
      }
      for (int u = 0; u < 2; u++) {
        for (int d = 4; d <= 16; d <<= 1)
          sc[u] += __shfl_xor_sync(kAll, sc[u], d);
        if (g == 0) wsums[ws][8 * i + 2 * c + u] = sc[u];
      }
    }
  }
  __syncthreads();
  if constexpr (GM == 1) {
    if (tid < n) {
      float v = 0.f;
      for (int w = 0; w < 8; w++)
        v += wsums[w][tid];
      sum_sq[pair_idx[tid] * MOE_SM90_GROUPS + group] = v;
    }
  }
  for (int idx = tid; idx < n * 16; idx += 256)
    *(uint4*)(dst + (size_t)pair_idx[idx >> 4] * 4096 + group * 128 + (idx & 15) * 8) =
        *(const uint4*)(tl + (idx >> 4) * 136 + (idx & 15) * 8);
}

// clang-format off
extern "C" __global__ void __launch_bounds__(256, MOE_SM90_MIN_BLOCKS) nvfp4_moe_sm90_gemm(
    cu4p wts, cu4p scs, cfp gscales, cu16p act, cip plist, ci4p chunks, cip nchunks, u16p dst, ip cdone, fp sum_sq, cu16p nw) {
  extern __shared__ __align__(1024) u8 smem[];
  // clang-format on
  __shared__ int xr[kChunk], pidx[kChunk];
  __shared__ float wsums[MOE_SM90_GEMM == 1 ? 8 : 1][kChunk];
  constexpr int GM = MOE_SM90_GEMM;
  const int ch = blockIdx.x / MOE_SM90_GROUPS, group = blockIdx.x % MOE_SM90_GROUPS;
  if (GM == 0) asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;");
  if (ch >= ld_relaxed_s32(nchunks)) return;
  if (GM == 1) {
    if (threadIdx.x == 0) {
      while (*(volatile int*)(cdone + ch) < MOE_SM90_GROUPS)
        __nanosleep(200);
      __threadfence();
    }
    __syncthreads();
  }
  u8* ring = (u8*)(((size_t)smem + 1023) & ~(size_t)1023);
  const uint4 cv = ld_relaxed_v4(chunks + ch);
  const int e = (int)cv.x, start = (int)cv.y, n = (int)cv.z;
  if (threadIdx.x < kChunk) {
    int pr = ld_relaxed_s32(plist + start + (threadIdx.x < n ? threadIdx.x : 0));
    pidx[threadIdx.x] = pr;
    xr[threadIdx.x] = (GM == 0) ? (pr >> 3) : pr;
  }
  __syncthreads();
  const int nt = (GM == 0) ? 512 : 256;
  const uint4 *we = wts + (size_t)e * nt * kKSteps * 32, *se = scs + (size_t)e * nt * kKSteps * 4;
  const float gs = gscales[e];
  // clang-format off
#define _CG(NT) chunk_gemm<GM, NT>(we, se, gs, act, dst, xr, pidx, n, ring, group, sum_sq, nw, wsums)
  switch ((n + 7) >> 3) {
    case 0: case 1: _CG(8); break; case 2: _CG(16); break; case 3: _CG(24); break; case 4: _CG(32); break;
    case 5: _CG(40); break; case 6: _CG(48); break; case 7: _CG(56); break; default: _CG(64); break;
  }
#undef _CG
  __syncthreads();
  // clang-format on
  if (GM == 0 && threadIdx.x == 0) {
    __threadfence();
    atomicAdd(cdone + ch, 1);
  }
}
#endif

struct FinIn {
  cu16p y;
  cfp ssq;
  cip ids;
  cfp tw;
  int ls, lc;
};

SGL_DEVICE uint4 pack_bf16x8(const float* o) {
  return make_uint4(pack_bf16x2(o[0], o[1]), pack_bf16x2(o[2], o[3]), pack_bf16x2(o[4], o[5]), pack_bf16x2(o[6], o[7]));
}

SGL_DEVICE void reduce_ssq_64(const float* ssq, const int* ids, int t, int eb, int lc, int tid, float* psq) {
  static_assert(MOE_SM90_GROUPS == 32, "8x4");
  const int k = tid >> 3, j = tid & 7;
  float s = 0.f;
  if ((unsigned)(ids[t * 8 + k] - eb) < (unsigned)lc) {
    const uint4 p = ld_relaxed_v4(ssq + (size_t)(t * 8 + k) * MOE_SM90_GROUPS + 4 * j);
    s = (__uint_as_float(p.x) + __uint_as_float(p.y)) + (__uint_as_float(p.z) + __uint_as_float(p.w));
  }
#pragma unroll
  for (int d = 1; d <= 4; d <<= 1)
    s += __shfl_xor_sync(kAll, s, d);
  if (j == 0) psq[k] = s;
}

SGL_DEVICE void unpack_nw(const u16* nw, int col, float* wv) {
  const uint4 a = *(const uint4*)(nw + col);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const u32 v = (&a.x)[i];
    wv[2 * i] = 1.f + bf16_lo(v);
    wv[2 * i + 1] = 1.f + bf16_hi(v);
  }
}

template <int NP, int NW, bool kNullSsq = true>
SGL_DEVICE void
combine_cols(FinIn in, int t, int col0, const float wv[NP][8], float* psq, float (*wsq)[NW], uint4* out) {
  const int tid = threadIdx.x;
  bool loc[8];
  uint4 yk[NP][8];
#pragma unroll
  for (int k = 0; k < 8; k++) {
    loc[k] = (unsigned)(in.ids[t * 8 + k] - in.ls) < (unsigned)in.lc;
    for (int p = 0; p < NP; p++)
      yk[p][k] =
          loc[k] ? ld_relaxed_v4(in.y + (size_t)(t * 8 + k) * 4096 + col0 + p * 2048) : make_uint4(0u, 0u, 0u, 0u);
  }
  if (in.ssq != nullptr) {
    if (tid < 64) reduce_ssq_64(in.ssq, in.ids, t, in.ls, in.lc, tid, psq);
  } else if constexpr (kNullSsq) {
#pragma unroll
    for (int k = 0; k < 8; k++) {
      float s = 0.f;
      if (loc[k]) {
        for (int i = 0; i < 4; i++)
          for (int p = 0; p < NP; p++) {
            const u32 v = (&yk[p][k].x)[i];
            const float a = wv[p][2 * i] * bf16_lo(v), b = wv[p][2 * i + 1] * bf16_hi(v);
            s = fmaf(b, b, fmaf(a, a, s));
          }
        s = warp_sum16(s);
      }
      if ((tid & 31) == 0) wsq[k][tid >> 5] = s;
    }
    __syncthreads();
    if (tid < 8) {
      float v = 0.f;
#pragma unroll
      for (int w = 0; w < NW; w++)
        v += wsq[tid][w];
      psq[tid] = v;
    }
  }
  __syncthreads();
#pragma unroll
  for (int p = 0; p < NP; p++) {
    float o[8] = {};
#pragma unroll
    for (int k = 0; k < 8; k++) {
      if (!loc[k]) continue;
      const float r = rsqrtf(psq[k] * (1.f / 4096.f) + 1e-8f), s = in.tw[t * 8 + k];
      for (int i = 0; i < 4; i++) {
        const u32 v = (&yk[p][k].x)[i];
        o[2 * i] += __fmul_rn(__fmul_rn(wv[p][2 * i], bf16_lo(v)), r) * s;
        o[2 * i + 1] += __fmul_rn(__fmul_rn(wv[p][2 * i + 1], bf16_hi(v)), r) * s;
      }
    }
    out[p] = pack_bf16x8(o);
  }
}

extern "C" __global__ void __launch_bounds__(64)
    nvfp4_moe_sm90_finalize(cu16p y, cfp sum_sq, cip ids, cfp tw, cu16p nw, u16p out, int ls, cip lsp, int lc) {
  const int t = blockIdx.x, col = blockIdx.y * 512 + threadIdx.x * 8, eb = ls + (lsp ? lsp[0] : 0);
  float wv[1][8];
  unpack_nw(nw, col, wv[0]);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  __shared__ float psq[8];
  uint4 r[1];
  combine_cols<1, 1, false>(FinIn{y, sum_sq, ids, tw, eb, lc}, t, col, wv, psq, nullptr, r);
  *(uint4*)(out + (size_t)t * 4096 + col) = r[0];
}

#ifndef MOE_SM90_SMALL_BATCH
// clang-format off
SGL_DEVICE void st_sys_mc(u64 a, uint4 v) { asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%4],{%0,%1,%2,%3};" ::"r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(a) : "memory"); }
SGL_DEVICE void st_sys_v4(u64 a, uint4 v) { asm volatile("st.relaxed.sys.global.v4.b32 [%4],{%0,%1,%2,%3};" ::"r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(a) : "memory"); }
SGL_DEVICE uint4 ld_sys_v4(u64 a) { uint4 r; asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3},[%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(a) : "memory"); return r; }
SGL_DEVICE uint4 ld_mc_bf16x8(u64 a) {
  uint4 r;
  asm volatile("multimem.ld_reduce.weak.global.add.acc::f32.v4.bf16x2 {%0,%1,%2,%3},[%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(a) : "memory");
  return r;
}
SGL_DEVICE void st_mc_v4(u64 a, uint4 v) { asm volatile("multimem.st.weak.global.v4.f32 [%4],{%0,%1,%2,%3};" ::"r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(a) : "memory"); }
SGL_DEVICE u32 ld_acq_gpu(const u32* p) { u32 v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
SGL_DEVICE u32 ld_acq_sys(const u32* p) { u32 v; asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
// clang-format on

extern "C" __global__ void __launch_bounds__(512)
    nvfp4_moe_sm90_finalize_ar(cu16p y, cfp sum_sq, cip ids, cfp tw, cu16p nw, u16p out, int lsc, cu64p wm, u32p cnt) {
  const int tid = threadIdx.x, t = blockIdx.x, col = tid * 8, n = gridDim.x - 1;
  const int rank = (int)wm[10], wsz = (int)wm[11];
  float wv[1][8];
  unpack_nw(nw, col, wv[0]);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const u32 phase = cnt[t] & 1u;
  if (t == n) {
    asm volatile("griddepcontrol.launch_dependents;");
    __syncthreads();
    for (int i = n + tid; i < (int)wm[12]; i += 512)
      cnt[i] = phase ^ 1u;
    return;
  }
  __shared__ float psq[8], wsq[8][16];
  uint4 pk[1];
  combine_cols<1, 16>(FinIn{y, sum_sq, ids, tw, lsc >> 16, lsc & 0xffff}, t, col, wv, psq, wsq, pk);
  for (int i = 0; i < 4; i++)
    if ((&pk[0].x)[i] == 0u) (&pk[0].x)[i] = 0x8000u;
  const u64 sb = wm[9], hoff = (u64)phase * (u64)wsz * sb, vb = ((u64)t * 512u + (u64)tid) * 16u;
  const u64 pva = hoff + (u64)rank * sb + vb, lbase = wm[rank] + hoff;
  if (wm[8] != 0ull) {
    st_sys_mc(wm[8] + pva, pk[0]);
  } else {
#pragma unroll
    for (int r = 0; r < 8; r++)
      if (r < wsz) st_sys_v4(wm[r] + pva, pk[0]);
  }
  uint4 rv[8];
  for (u32 ok = 0u; !ok;) {
    ok = 1u;
#pragma unroll
    for (int s = 0; s < 8; s++)
      if (s < wsz) {
        rv[s] = ld_sys_v4(lbase + (u64)s * sb + vb);
        ok &= (rv[s].x != 0u) & (rv[s].y != 0u) & (rv[s].z != 0u) & (rv[s].w != 0u);
      }
  }
  float acc[8] = {};
#pragma unroll
  for (int s = 0; s < 8; s++)
    if (s < wsz) {
      for (int i = 0; i < 4; i++) {
        acc[2 * i] += bf16_lo((&rv[s].x)[i]);
        acc[2 * i + 1] += bf16_hi((&rv[s].x)[i]);
      }
      *(uint4*)(lbase + (u64)s * sb + vb) = make_uint4(0u, 0u, 0u, 0u);
    }
  *(uint4*)(out + (size_t)t * 4096 + col) = pack_bf16x8(acc);
  asm volatile("griddepcontrol.launch_dependents;");
  __syncthreads();
  if (tid == 0) cnt[t] = phase ^ 1u;
}

SGL_DEVICE void sync_2shot_grid(u32 step, u32 pass, u32 win, cu64p wm, u32* st) {
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    u32* const d = (u32*)wm[15];
    const u32 wsz = (u32)wm[11], done2 = step * 2u + pass + 1u;
    u32 v;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(v) : "l"(st + 32) : "memory");
    if (blockIdx.x == 0) {
      while (ld_acq_gpu(st + 32) - step * 64u < (pass + 1u) * 32u) {
      }
      asm volatile("fence.acq_rel.sys;" ::: "memory");
      asm volatile("multimem.red.release.sys.global.add.u32 [%0], 1;" ::"l"(wm[16]) : "memory");
      while (ld_acq_sys(d) - (win + pass * wsz) < wsz) {
      }
      asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(st + 33), "r"(done2) : "memory");
    } else {
      while ((int)(ld_acq_gpu(st + 33) - done2) < 0) {
      }
      const u32 want = d[1] - (1u - pass) * wsz;
      while ((int)(ld_acq_sys(d) - want) < 0) {
      }
    }
  }
  __syncthreads();
}

extern "C" __global__ void __launch_bounds__(256) nvfp4_moe_sm90_finalize_ar_2shot(
    cu16p y, cfp sum_sq, cip ids, cfp tw, cu16p nw, int n, int lsc, cu64p wm, u32p st) {
  const int tid = threadIdx.x, bx = blockIdx.x, col0 = tid * 8;
  const u32 rank = (u32)wm[10], wsz = (u32)wm[11];
  u16* const pws = (u16*)wm[13];
  float wv[2][8];
  unpack_nw(nw, col0, wv[0]);
  unpack_nw(nw, col0 + 2048, wv[1]);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const u32 step = st[bx], win = (bx == 0 && tid == 0) ? atomicAdd((u32*)wm[15] + 1, 2u * wsz) : 0u;
  __shared__ float psq[2][8], wsq[2][8][8];
  const FinIn in{y, sum_sq, ids, tw, lsc >> 16, lsc & 0xffff};
  for (int t = bx, par = 0; t < n; t += 32, par ^= 1) {
    uint4 pk[2];
    combine_cols<2, 8>(in, t, col0, wv, psq[par], wsq[par], pk);
    *(uint4*)(pws + (size_t)t * 4096 + col0) = pk[0];
    *(uint4*)(pws + (size_t)t * 4096 + col0 + 2048) = pk[1];
  }
  sync_2shot_grid(step, 0u, win, wm, st);
  const u32 tot = (u32)n * 512u, q = tot / wsz, rm = tot % wsz;
  const u32 cnt = q + (rank < rm ? 1u : 0u), str = 32u * 256u;
  const u64 mc = wm[14] + (u64)(rank * q + (rank < rm ? rank : rm)) * 16ull, s16 = (u64)str * 16ull;
  u32 vid = (u32)bx * 256u + (u32)tid;
  for (; vid + 3u * str < cnt; vid += 4u * str) {
    const u64 m = mc + (u64)vid * 16ull;
    uint4 v[4];
#pragma unroll
    for (u32 i = 0; i < 4; i++)
      v[i] = ld_mc_bf16x8(m + i * s16);
#pragma unroll
    for (u32 i = 0; i < 4; i++)
      st_mc_v4(m + i * s16, v[i]);
  }
  for (; vid < cnt; vid += str)
    st_mc_v4(mc + (u64)vid * 16ull, ld_mc_bf16x8(mc + (u64)vid * 16ull));
  if (tid == 0) st[bx] = step + 1u;
  sync_2shot_grid(step, 1u, win, wm, st);
  asm volatile("griddepcontrol.launch_dependents;");
}
#endif
}  // namespace sglang
