// SM90 MoE expert GEMMs for Muse Spark (NVFP4 E2M1 weights, BF16 rows); hopper/pg_moe.py
// and cuda_ext.py hold the layouts and the build variants.
#pragma once
#include <cute/arch/copy_sm90.hpp>

#include "hopper_ptx.cuh"

namespace sglang {

namespace pgk {
using namespace hop;

DINL void dq3(u32 t, bf162 d[4]) {
  d[0] = u32b2(t & 0x81C081C0u);
  d[1] = u32b2(__funnelshift_l(t, t, 10) & 0x81C081C0u);
  d[2] = u32b2(__funnelshift_l(t, t, 13) & 0x81C081C0u);
  d[3] = u32b2(((t & 0x001B001Bu) * 0x1084u) & 0x81C081C0u);
}

#ifdef PGN_WSET
#ifndef PGN_XNT
#define PGN_XNT 128
#endif
constexpr int XNT = PGN_XNT;
#else
constexpr int XNT = 256;
#endif
constexpr int BK = 64;
constexpr int NKT = 64;
constexpr int XB = XNT * BK * 2;
constexpr int WSB = 4608;  // 4096 B E2M1 + 512 B E4M3 scales
#ifdef PGN_WSET
constexpr int PSUB = 4, PXB = 32768, SB = PXB + PSUB * WSB;
#else
constexpr int PSUB = 2, PXB = 16384, SB = 37888;
#endif
// setmaxnreg split of the 384-thread CTA: producer warpgroup 40 registers, two consumer warpgroups 232;
// the static_assert keeps the sum within the 168 a thread the launch allows (64K registers a SM).
constexpr int PREGS = 40, CREGS = 232;
static_assert(128 * PREGS + 256 * CREGS <= 384 * 168, "reg budget");
constexpr int EPI1 = XB / 2;
// 128 B of bf16 a row + 16 B pad: stmatrix's 8 row addresses then fall on 32 distinct banks.
constexpr int EPI2_PITCH = 144;
constexpr int EPI2 = 64 * EPI2_PITCH;
constexpr int BAR_BYTES = 256;
constexpr int RIDB = 2 * XNT * 4;
template <int GATED>
constexpr int smem_bytes(int nst) {
  return nst * SB + BAR_BYTES + 2 * (GATED ? EPI1 : EPI2) + (GATED ? 0 : RIDB);
}

DINL int rep_w(int c) {
  if (c <= 0) return 0;
  const int full = (c - 1) / XNT, tail = c - full * XNT;
  return (12 + XNT / 8) * full + 12 +
         (XNT == 64 ? (tail <= 8    ? 1
                       : tail <= 16 ? 2
                       : tail <= 32 ? 4
                                    : 8)
                    : (tail <= 16   ? 2
                       : tail <= 64 ? 8
                                    : 16 << (XNT > 128 && tail > 128)));
}

DINL void rep_owner(
    const int* __restrict__ ids,
    int n_routes,
    const int* __restrict__ tab,
    int n_rep,
    int* tabs,
    int* cnt,
    int* owner,
    int* ord,
    int* load) {
  constexpr int NPRE = 2;
  const int t = threadIdx.x, nt = blockDim.x;
  int v = 0, pre[NPRE];
  if (t < 256) v = tab[t];
  if (t < n_rep) ord[t] = tab[256 + t];
#pragma unroll
  for (int j = 0; j < NPRE; j++)
    pre[j] = t + j * nt < n_routes ? (int)ids[t + j * nt] : -1;
  if (t < 256) {
    tabs[t] = v;
    cnt[t] = 0;
    owner[t] = (v >> 8) & 7;
  }
  if (t < 8) load[t] = 0;
  __syncthreads();
#pragma unroll
  for (int j = 0; j < NPRE; j++)
    if ((u32)pre[j] < 256u) atomicAdd(&cnt[pre[j]], 1);
  for (int i = t + NPRE * nt; i < n_routes; i += nt) {
    const int e = (int)ids[i];
    if ((u32)e < 256u) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  if (t < 256) {
    const int w = rep_w(cnt[t]);
    if (w && !((v >> 11) & 1)) atomicAdd(&load[(v >> 8) & 7], w);
    cnt[t] = w;
  }
  __syncthreads();
  if (t < 32) {
    for (int j = t; j < n_rep; j += 32) {
      const int e = ord[j], ve = tabs[e], h = (ve >> 8) & 7, r = (ve >> 12) & 7;
      if (cnt[e]) owner[e] = load[r] < load[h] ? r : h;
    }
    __syncwarp();
    for (int j = t; j < n_rep; j += 32)
      if (cnt[ord[j]]) atomicAdd(&load[owner[ord[j]]], cnt[ord[j]]);
    __syncwarp();
    int e[2], ve[2], h[2], c[2], ow[2], o[2];
#pragma unroll
    for (int k = 0; k < 2; k++) {
      const int j = t + 32 * k;
      e[k] = j < n_rep ? ord[j] : 0, ve[k] = tabs[e[k]], h[k] = (ve[k] >> 8) & 7;
      c[k] = j < n_rep ? cnt[e[k]] : 0, ow[k] = owner[e[k]];
    }
    int lq[2], lo[2];
#pragma unroll
    for (int k = 0; k < 2; k++) {
      o[k] = ow[k] == h[k] ? (ve[k] >> 12) & 7 : h[k];
      lq[k] = load[ow[k]], lo[k] = load[o[k]];
    }
    for (int round = 0; round < 64; round++) {
      int nm[2];
      u32 kt = 0;
#pragma unroll
      for (int k = 0; k < 2; k++) {
        nm[k] = max(lq[k] - c[k], lo[k] + c[k]);
        if (c[k] && nm[k] < lq[k]) kt = max(kt, ((u32)lq[k] << 3) | (7 - ow[k]));
      }
      kt = __reduce_max_sync(~0u, kt);
      if (!kt) break;
      const int top = 7 - (int)(kt & 7), ltop = (int)(kt >> 3);
      u32 key = ~0u;
#pragma unroll
      for (int k = 0; k < 2; k++)
        if (c[k] && ow[k] == top && nm[k] < ltop) key = min(key, ((u32)nm[k] << 6) | (t + 32 * k));
      const u32 best = __reduce_min_sync(~0u, key);
      const int ln = (int)(best & 31u), kb = (int)(best >> 5) & 1;
      const int cb = __shfl_sync(~0u, kb ? c[1] : c[0], ln), ob = __shfl_sync(~0u, kb ? o[1] : o[0], ln);
#pragma unroll
      for (int k = 0; k < 2; k++) {
        lq[k] += (ow[k] == ob ? cb : 0) - (ow[k] == top ? cb : 0);
        lo[k] += (o[k] == ob ? cb : 0) - (o[k] == top ? cb : 0);
        const int x = lq[k];
        if (t == ln && k == kb) owner[e[k]] = ow[k] = ob, o[k] = top, lq[k] = lo[k], lo[k] = x;
      }
    }
  }
  __syncthreads();
}

DINL int warp_prefix_sum(int sum, int lane) {
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(~0u, sum, o);
    if (lane >= o) sum += v;
  }
  return sum;
}

// Route capacity in token-expert rows; hopper/__init__.py's PG64_MAX_T / PG_NARROW_MAX_T are these / top-k.
constexpr int RT_MAX = XNT == 64 ? 2048 : 24576, RT_G = RT_MAX / 1024, RT_E = 64, RT_NB = RT_E + RT_MAX / XNT;
constexpr int RT_NCLS = XNT == 128 ? 6 : 7, RT_FULL = XNT;
DINL int route_code(int v, int wmask) {
  constexpr int widths[] = {224, 192, 128, 96, 64, 32, 16, 8};
  constexpr int masks[] = {512, 64, 2, 128, 1, 8, 16, 32};
  int code = RT_FULL;
  constexpr int first = XNT == 256 ? 0 : XNT == 128 ? 3 : 4;
#pragma unroll
  for (int i = first; i < 8; i++)
    if ((wmask & masks[i]) && v <= widths[i]) code = widths[i];
  return code;
}
DINL int route_cls(int i) {
  if (XNT == 256) return i == 0 ? 256 : i == 1 ? 224 : i == 2 ? 192 : i == 3 ? 128 : i == 4 ? 96 : i == 5 ? 64 : 32;
  constexpr int cls[] = {
      XNT == 128 ? 128 : 256,
      XNT == 128 ? 96 : 192,
      XNT == 128 ? 64 : 128,
      XNT == 128 ? 32 : 64,
      XNT == 128 ? 16 : 32,
      XNT == 128 ? 8 : 16,
      8};
  return cls[i];
}

DINL void img_st(char* xg, int p, int nv, int i, uint2 o) {
  const int t = p & (XNT - 1);
  store_vec(
      xg + (size_t)(p / XNT) * NKT * XB + (size_t)(i >> 4) * nv * 128 + t * 128 + ((((i & 15) >> 1) ^ (t & 7)) << 4) +
          ((i & 1) << 3),
      o);
}

template <int WSET>
__global__ void __launch_bounds__(1024) pg_route(
    const int* __restrict__ topk_ids,
    const int* __restrict__ emap,
    int n_global,
    int numel,
    int wmask,
    int nl,
    int* __restrict__ local_ids,
    int* __restrict__ sorted_ids,
    int* __restrict__ block_experts,
    int* __restrict__ live,
    const int* __restrict__ rtab,
    int n_rep,
    int me,
    const bf16* __restrict__ xin,
    const bf16* __restrict__ gamma,
    float eps,
    char* __restrict__ xg) {
  __shared__ int wc[32][RT_E + 1];
  __shared__ int r_tabs[256], r_cnt[256], r_own[256], r_ord[256], r_load[8], r_map[256];
  __shared__ int cnt[RT_E], bstart[RT_E], bexp[RT_NB], ltot[2 * RT_NCLS], nblk, bcode[RT_E], ppre[RT_E + 1], mp[16];
  __shared__ float rsv[2];
  __shared__ __align__(16) uint2 xs[3][1024];
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, gc = (int)blockIdx.x - 1, G = (int)gridDim.x - 1;
  const bool lead = gc < 0;
  const u32 lt = (1u << lane) - 1u;
  wc[w][lane] = 0;
  wc[w][32 + lane] = 0;
  if (!lead) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(smem_u32(&xs[2][tid])),
                 "l"(reinterpret_cast<const uint2*>(gamma) + tid)
                 : "memory");
    asm volatile("cp.async.commit_group;" ::: "memory");
    if (tid < 16) mp[tid] = -1;
  }
  __syncwarp();
  device::PDLWaitPrimary<true>();
  device::PDLTriggerSecondary<true>();
  const int sk = w - 30, tk = gc + sk * G;
  const bool rw = !lead && w >= 30 && tk < (numel >> 3);
  if (rw) {
    for (int j = lane; j < 512; j += 32)
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_u32(&xs[sk][2 * j])),
                   "l"(reinterpret_cast<const uint4*>(xin + (size_t)tk * (NKT * 64)) + j)
                   : "memory");
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
  auto row_rs = [&]() {
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncwarp();
    const int vy = lane >> 3, vi = lane & 7;
    float sq[4];
#pragma unroll
    for (int q = 0; q < 4; q++) {
      float a = 0.f;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const uint2 v = xs[sk][128 * j + 32 * vy + vi + 8 * q];
        const float2 lo = u32f2(v.x), hi = u32f2(v.y);
        a = __fmaf_rn(lo.x, lo.x, a);
        a = __fmaf_rn(lo.y, lo.y, a);
        a = __fmaf_rn(hi.x, hi.x, a);
        a = __fmaf_rn(hi.y, hi.y, a);
      }
      sq[q] = a;
    }
    float c = __fadd_rn(__fadd_rn(sq[0], sq[2]), __fadd_rn(sq[1], sq[3]));
    c = __fadd_rn(c, __shfl_down_sync(~0u, c, 4));
    c = __fadd_rn(c, __shfl_down_sync(~0u, c, 2));
    c = __fadd_rn(c, __shfl_down_sync(~0u, c, 1));
    const float w0 = __shfl_sync(~0u, c, 0), w1 = __shfl_sync(~0u, c, 8);
    const float w2 = __shfl_sync(~0u, c, 16), w3 = __shfl_sync(~0u, c, 24);
    const float m2 = __fdiv_rn(__fadd_rn(__fadd_rn(w0, w2), __fadd_rn(w1, w3)), 4096.f);
    if (lane == 0) rsv[sk] = rsqrtf(__fadd_rn(m2, eps));
  };
  if (rtab != nullptr) {
    rep_owner(topk_ids, numel, rtab, n_rep, r_tabs, r_cnt, r_own, r_ord, r_load);
    if (tid < 256) {
      const int v = r_tabs[tid];
      r_map[tid] = (r_own[tid] == me && (v & 0xFF) != 0xFF) ? (v & 0xFF) : -1;
    }
    __syncthreads();
  }
  const int ng = (numel + 1023) / 1024;
  const int r0 = w * ng * 32;
  int er[RT_G];
#pragma unroll
  for (int k = 0; k < RT_G; k++) {
    const int r = r0 + k * 32 + lane;
    int e = -1;
    if (k < ng && r < numel) {
      const int g = topk_ids[r];
      if (rtab != nullptr)
        e = (u32)g < 256u ? r_map[g] : -1;
      else if ((u32)g < (u32)n_global)
        e = emap ? emap[g] : g;
      if ((u32)e >= (u32)nl) e = -1;
      if (lead) local_ids[r] = e;
    }
    er[k] = e;
  }
#pragma unroll
  for (int k = 0; k < RT_G; k++) {
    if (k < ng) {
      const u32 peers = __match_any_sync(~0u, er[k]);
      if (er[k] >= 0 && (peers & lt) == 0) wc[w][er[k]] += __popc(peers);
      __syncwarp();
    }
  }
  __syncthreads();
#pragma unroll
  for (int x = w; x < RT_E; x += 32) {
    const int c = wc[lane][x];
    int inc = warp_prefix_sum(c, lane);
    wc[lane][x] = inc - c;
    if (lane == 31) cnt[x] = inc;
  }
  __syncthreads();
  int nbx[2], code[2], b0[2], carry = 0, pos = 0;
  if (w < 2 * RT_NCLS) {
#pragma unroll
    for (int hf = 0; hf < 2; hf++) {
      const int x = 32 * hf + lane;
      const int c = cnt[x];
      nbx[hf] = (c + XNT - 1) / XNT;
      int bs = warp_prefix_sum(nbx[hf], lane);
      b0[hf] = carry + bs - nbx[hf];
      carry += __shfl_sync(~0u, bs, 31);
      if (w == 0) {
        bstart[x] = b0[hf];
        for (int j = 0; j < nbx[hf]; j++) {
          bexp[b0[hf] + j] = x;
          if (lead) block_experts[b0[hf] + j] = x;
        }
      }
      const int vl = nbx[hf] > 0 ? c - (nbx[hf] - 1) * XNT : 0;
      code[hf] = route_code(vl, wmask);
      if (w == 0) bcode[x] = code[hf];
    }
    const int cls = route_cls(w >> 1), n = nbx[w & 1], cd = code[w & 1];
    const int k_c = n == 0 ? 0 : (cls == RT_FULL ? n - 1 : 0) + (cd == cls ? 1 : 0);
    int inc = warp_prefix_sum(k_c, lane);
    pos = inc - k_c;
    if (lane == 31) ltot[w] = inc;
    if (w == 0 && lane == 0) {
      if (lead) live[0] = carry, live[1 + carry] = 0;
      nblk = carry;
    }
  } else if (rw) {
    row_rs();
  }
  __syncthreads();
  if (!lead && w == 0) {
    int pc = 0;
    for (int hf = 0; hf < 2; hf++) {
      const int x = 32 * hf + lane, c = cnt[x];
      const int pd = c > 0 ? bcode[x] - (c - 1) % XNT - 1 : 0, ps = warp_prefix_sum(pd, lane);
      ppre[x] = pc + ps - pd;
      pc += __shfl_sync(~0u, ps, 31);
    }
    if (lane == 0) ppre[RT_E] = pc;
  }
  if (lead && w < 2 * RT_NCLS) {
    for (int j = 0; j < w; j++)
      pos += ltot[j];
    const int hf = w & 1, cls = route_cls(w >> 1), n = nbx[hf];
    if (cls == RT_FULL)
      for (int j = 0; j < n - 1; j++)
        live[1 + pos++] = (b0[hf] + j) | (RT_FULL << 20);
    if (n > 0 && code[hf] == cls) live[1 + pos] = (b0[hf] + n - 1) | (code[hf] << 20);
  }
#pragma unroll
  for (int k = 0; k < RT_G; k++) {
    if (k < ng) {
      const int e = er[k];
      const u32 peers = __match_any_sync(~0u, e);
      const int r = r0 + k * 32 + lane, p = e >= 0 ? bstart[e] * XNT + wc[w][e] + __popc(peers & lt) : 0;
      if (e >= 0 && lead) sorted_ids[p] = r;
      const int s = (r >> 3) - gc, j = p / XNT - (e >= 0 ? bstart[e] : 0);
      if (e >= 0 && !lead && (s == 0 || s == G))
        mp[(s ? 8 : 0) + (r & 7)] = p | (j < (cnt[e] - 1) / XNT ? RT_FULL : bcode[e]) << 16;
      __syncwarp();
      if (e >= 0 && (peers & lt) == 0) wc[w][e] += __popc(peers);
      __syncwarp();
    }
  }
  const int nb = nblk;
  if (lead) {
    for (int i = tid; i < nb * XNT; i += 1024) {
      const int x = bexp[i / XNT];
      if (i - bstart[x] * XNT >= cnt[x]) sorted_ids[i] = numel;
    }
    return;
  }
  asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();
  const uint2 gm = xs[2][tid];
  for (int s = 0; s < 2 && gc + s * G < (numel >> 3); s++) {
    const uint2 v = xs[s][tid];
    const float r = rsv[s];
    const float2 xl = u32f2(v.x), xh = u32f2(v.y), gl = u32f2(gm.x), gh = u32f2(gm.y);
    const uint2 o = make_uint2(
        b2u32(__floats2bfloat162_rn(__fmul_rn(gl.x, __fmul_rn(r, xl.x)), __fmul_rn(gl.y, __fmul_rn(r, xl.y)))),
        b2u32(__floats2bfloat162_rn(__fmul_rn(gh.x, __fmul_rn(r, xh.x)), __fmul_rn(gh.y, __fmul_rn(r, xh.y)))));
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const int q = mp[8 * s + j];
      if (q >= 0) img_st(xg, q & 0xFFFF, q >> 16, tid, o);
    }
  }
  for (int q = gc; q < ppre[RT_E]; q += G) {
    const int ex = __popc(__ballot_sync(~0u, ppre[lane] <= q)) + __popc(__ballot_sync(~0u, ppre[32 + lane] <= q)) - 1;
    const int c = cnt[ex] - 1;
    img_st(xg, (bstart[ex] + c / XNT) * XNT + c % XNT + 1 + q - ppre[ex], bcode[ex], tid, make_uint2(0u, 0u));
  }
}

DINL int sched_item(int j, int b, int G, int early) {
  if (b < early && --j < 0) return b;
  return early + j * G + ((j & 1) ? G - 1 - b : b);
}

DINL int early_items(int n2, int nwt2, int G, int& rounds1) {
  const int r1 = 2 * n2 % G, r2 = n2 % G;
  rounds1 = (2 * nwt2 * ((r2 + nwt2 - 1) / nwt2) + G - 1) / G;
  return r1 > 0 && r2 > 0 && r1 + r2 <= G && rounds1 <= 2 * n2 / G ? r2 : 0;
}

struct Ctx {
  char* smem;
  u32 sbase, mb, epi;
  u64 dhi;
  int ctid, wtid, lw, lane, cw, sfo, bar;
  uint4 w1, sf1;
  int sl, cph;
};

DINL u32 sf8(const uint2& s, int q) {
  return __byte_perm(q < 2 ? s.x : s.y, 0u, (q & 1) ? 0x4342 : 0x4140) * 16u + 0x77007700u;
}

#ifdef PGN_WSET
constexpr int RELN = 256;
#else
constexpr int RELN = 8;
#endif
DINL void pg_release(const Ctx& c, int nst, bool cur = false) {
  if constexpr (RELN == 8) __syncwarp();
  if (RELN == 256 || c.lane == 0) mbar_arrive(c.mb + nst * 8 + (cur ? c.sl : c.sl == 0 ? nst - 1 : c.sl - 1) * 8);
}

template <int GATED, int NV, int NST, int LAG, int PAIR = 0, int SUB = 0, int SN = PSUB>
DINL void kstep(Ctx& c, int kt, float* acc, u32 (&ab)[16]) {
  constexpr u32 XOFF = PAIR ? SUB * NV * 128 : 0;
  constexpr u32 WOFF = PAIR ? PXB + SUB * WSB : XB;
  if (!PAIR || SUB == 0) mbar_wait(c.mb + c.sl * 8, c.cph);
  const char* stp = c.smem + c.sl * SB;
  uint4 w;
  uint2 sfp;
  if (PAIR && (SUB & 1)) {
    w = c.w1;
  } else {
    w = load_vec<uint4>(stp + WOFF + c.ctid * 16);
    sfp = load_vec<uint2>(stp + WOFF + 4096 + c.sfo);
    if (PAIR) {
      c.w1 = load_vec<uint4>(stp + WOFF + WSB + c.ctid * 16);
      const uint2 s1 = load_vec<uint2>(stp + WOFF + WSB + 4096 + c.sfo);
      c.sf1 = make_uint4(sf8(s1, 0), sf8(s1, 1), sf8(s1, 2), sf8(s1, 3));
    }
  }
  const u32* sfq = reinterpret_cast<const u32*>(&c.sf1);
  const u32* wq = reinterpret_cast<const u32*>(&w);
#ifdef PGN_WSET
  fence_bank(ab);
#endif
#pragma unroll
  for (int q = 0; q < 4; q++) {
    bf162 d[4];
    dq3(wq[q], d);
    const bf162 sf2 = u32b2(PAIR && (SUB & 1) ? sfq[q] : sf8(sfp, q));
    const bf162 s0 = __bfloat162bfloat162(__low2bfloat16(sf2));
    const bf162 s1 = __bfloat162bfloat162(__high2bfloat16(sf2));
#pragma unroll
    for (int j = 0; j < 4; j++)
      ab[4 * q + j] = b2u32(__hmul2(d[j], j & 1 ? s1 : s0));
  }
  constexpr u32 HS = NV * 64;

  static_assert(SB % 16 == 0 && XOFF % 16 == 0, "descriptor units");
  u64 db = c.dhi + ((c.sbase + c.sl * SB) >> 4) + (XOFF >> 4);
  cute::warpgroup_arrive();
#pragma unroll
  for (int q = 0; q < 4; q++) {
    wgmma_rs<cute::bfloat16_t, NV, 16>(acc, ab + 4 * q, db, (kt > 0 || q > 0) ? 1 : 0);
    db += GATED ? 2 : (q == 1 ? (HS >> 4) - 2 : 2);
  }
  cute::warpgroup_commit_batch();
  cute::warpgroup_wait<LAG>();
  if (!LAG)
    pg_release(c, NST, true);
  else if (PAIR ? (SUB == 0 && kt >= 2) : (kt >= LAG))
    pg_release(c, NST);
  if (!PAIR || SUB == SN - 1) {
    if (++c.sl == NST) {
      c.sl = 0;
      c.cph ^= 1;
    }
  }
}

DINL float silu_mul_f32(float a, float b, float ngl, float gsq) {
  float e, s;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(a * ngl));
  asm("div.full.f32 %0, %1, %2;" : "=f"(s) : "f"(1.0f), "f"(1.0f + e));
  return a * b * gsq * s;
}

DINL unsigned silu_mul_pair(const float* acc, float ngl, float gsq) {
  return b2u32(__floats2bfloat162_rn(silu_mul_f32(acc[0], acc[2], ngl, gsq), silu_mul_f32(acc[1], acc[3], ngl, gsq)));
}

template <int GATED, int NST, int NV, int ACC = XNT / 2>
DINL void item_body(
    Ctx& c,
    float (&acc)[ACC],
    u32 (&bA)[16],
    u32 (&bB)[16],
    int pm,
    int wt,
    float gsv,
    const int* rids,
    void* __restrict__ out,
    int NWT,
    int numel,
    bf16* m1,
    int m1_rows) {
  constexpr int PR = (NV <= PXB / (PSUB * 128)) ? 1 : 0;

  constexpr int P2 = (!PR && NV <= PXB / 256) ? 1 : 0;

  constexpr int LG = NV == 256 || (XNT == 256 && NV % 96 == 0) || NV == 224 ? 0 : 1;
  constexpr int STEPS = PR ? PSUB : 2, LAG = P2 || (PR && PSUB == 4) ? 1 : LG;
  constexpr int PAIR = PR || P2, SN = P2 ? 2 : PSUB;
  for (int kt = 0; kt < NKT; kt += STEPS) {
    kstep<GATED, NV, NST, LAG, PAIR, 0, SN>(c, kt, acc, bA);
    kstep<GATED, NV, NST, LAG, PAIR, 1, SN>(c, kt + 1, acc, bB);
    if constexpr (STEPS == 4) {
      kstep<GATED, NV, NST, LAG, PAIR, 2, SN>(c, kt + 2, acc, bA);
      kstep<GATED, NV, NST, LAG, PAIR, 3, SN>(c, kt + 3, acc, bB);
    }
  }
  cute::warpgroup_wait<0>();
  if (LG) pg_release(c, NST);
  fence_bank(bA);
  fence_bank(bB);
  fence_acc(acc, NV / 2);
  const int lw = c.lw, lane = c.lane, wtid = c.wtid, cw = c.cw, bar = c.bar;
  const unsigned epi = c.epi;
  if (GATED) {
    const float gsc = gsv * 256.0f;
    const float ngl = -1.4426950408889634f * gsc, gsq = gsc * gsc;
    constexpr bool TSTORE = XNT == 64;
    if constexpr (!TSTORE) {
      if (wtid == 0) bulk_wait_read0();
      named_bar_sync(bar, 128);
    }
    const unsigned lanebase = epi + ((lane >> 3) * 8 + (lane & 7)) * 64 + ((lw ^ (((lane & 7) >> 1) & 3)) << 4);
    constexpr int NR = NV < 32 ? NV / 8 : 4;
#pragma unroll
    for (int s = 0; s < (NV + 31) / 32; s++) {
      unsigned r[NR];
#pragma unroll
      for (int m = 0; m < NR; m++)
        r[m] = silu_mul_pair(acc + 16 * s + 4 * m, ngl, gsq);
      stsm<true>(lanebase + s * 32 * 64, r);
    }
    char* ihalf = reinterpret_cast<char*>(out) + (size_t)pm * NWT * XB + (size_t)wt * (NV * 128) + cw * (NV * 64);
    if constexpr (TSTORE) {
      named_bar_sync(bar, 128);
      const char* esrc = c.smem + (epi - c.sbase);
#pragma unroll
      for (int o = wtid * 16; o < NV * 64; o += 128 * 16)
        store_vec(ihalf + o, load_vec<uint4>(esrc + o));
    } else {
      fence_proxy_async();
      named_bar_sync(bar, 128);
      if (wtid == 0) {
        bulk_s2g(ihalf, epi, NV * 64);
        bulk_commit();
      }
    }
  } else {
    const float sc2 = 256.0f * gsv;
    bf16* yp = reinterpret_cast<bf16*>(out);
#ifdef PG_M1RS
    const u32 rs_rows = (u32)m1_rows;
    const u64 rs_mg = ((1ull << 40) + rs_rows - 1) / (rs_rows ? rs_rows : 1u);
#endif
    const char* epp = c.smem + (epi - c.sbase);
    constexpr int NPS = (NV + 63) / 64, NSG = NV >= 64 ? 4 : NV == 8 ? 1 : NV / 16;
#pragma unroll
    for (int p = 0; p < NPS; p++) {
#ifdef PGN_WSET
      if (p > 0)
#endif
        named_bar_sync(bar, 128);
#pragma unroll
      for (int s = 0; s < NSG; s++) {
        constexpr int NR = NV == 8 ? 2 : 4;
        u32 r[NR];
#pragma unroll
        for (int m = 0; m < NR; m++) {
          const int mm = 4 * s + m;
          const int i = 8 * p + (mm >> 1), h = mm & 1;
          bf162 v = __floats2bfloat162_rn(acc[4 * i + 2 * h] * sc2, acc[4 * i + 2 * h + 1] * sc2);
          r[m] = b2u32(v);
        }
        const int mm = 4 * s + (lane >> 3);
        const int il = mm >> 1, h = mm & 1;
        const u32 a = epi + (8 * il + (lane & 7)) * EPI2_PITCH + (lw * 16 + 8 * h) * 2;
        stsm<true>(a, r);
      }
      named_bar_sync(bar, 128);
#pragma unroll
      for (int cc = 0; cc < NSG; cc++) {
        const int idx = cc * 128 + wtid;
        const int row = idx >> 3, ch = idx & 7;
        const int rid = rids[64 * p + row];
        if (rid < numel) {
          const uint4 v = load_vec<uint4>(epp + row * EPI2_PITCH + ch * 16);
          const size_t off = (size_t)rid * (NWT * 128) + wt * 128 + cw * 64 + ch * 8;
#ifdef PG_M1RS
          if (m1 != nullptr) {
            const int home = (int)(((u64)rid * rs_mg) >> 40);
            bf16* dst = reinterpret_cast<bf16*>(__ldg(reinterpret_cast<const u64*>(m1) + home));
            store_vec(dst + (off - (size_t)home * rs_rows * (NWT * 128)), v);
          } else
#endif
            store_vec(yp + off, v);
        }
      }
    }
  }
}

template <int WSET, int KTB>
__global__ void __launch_bounds__(256) pg_gather(
    const bf16* __restrict__ x,
    char* __restrict__ xg,
    const int* __restrict__ sorted_ids,
    const int* __restrict__ live,
    int numel,
    int sm,
    int lo,
    int hi) {
  device::PDLWaitPrimary<true>();
  device::PDLTriggerSecondary<true>();
  const int li = blockIdx.y;
  if (li >= live[0]) return;
  const int ent = live[1 + li];
  const int pm = ent & 0xFFFFF;
  const int nv = ent >> 20;
  const int kt0 = blockIdx.x * KTB;
  const int cc = threadIdx.x & 7;
  for (int t = threadIdx.x >> 3; t < nv; t += 32) {
    const int rid = sorted_ids[pm * XNT + t];
    const bool ok = rid < numel;

    const int r = ok ? (rid >> 3) % sm : lo;
    if (r < lo || r >= hi) continue;
    const uint4* src =
        reinterpret_cast<const uint4*>(x + (size_t)(ok ? (rid >> 3) : 0) * (NKT * 64) + kt0 * 64 + cc * 8);
    char* dst = xg + (size_t)pm * NKT * XB + (size_t)kt0 * nv * 128 + t * 128 + ((cc ^ (t & 7)) << 4);
    uint4 v[KTB];
#pragma unroll
    for (int k = 0; k < KTB; k++)
      v[k] = ok ? src[k * 8] : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int k = 0; k < KTB; k++)
      store_vec(dst + (size_t)k * nv * 128, v[k]);
  }
}

template <int GATED, int NST, int WSET = 3>
__global__ void __launch_bounds__(384, 1) pg_gemm(
    const char* __restrict__ xg,
    const char* __restrict__ wsf,
    const float* __restrict__ gs,
    void* __restrict__ out,
    const int* __restrict__ sorted_ids,
    const int* __restrict__ block_experts,
    const int* __restrict__ live,
    int NWT,
    int numel,
    bf16* m1,
    u32* m1_ep,
    int m1_rows) {
  extern __shared__ __align__(1024) char smem[];
  const int tid = threadIdx.x;
  const u32 sbase = smem_u32(smem);
  if (sbase & 1023) __trap();
  const u32 mb = sbase + NST * SB;
  int* meta = reinterpret_cast<int*>(smem + NST * SB + 2 * NST * 8);
  const u32 ebase = mb + BAR_BYTES;
  const u32 rbase = ebase + 2 * (GATED ? EPI1 : EPI2);
  mbar_init_ring<NST>(mb, RELN);
  fence_proxy_async();

  constexpr bool OVERLAP = (WSET & 32) != 0;
  if (!OVERLAP || GATED) device::PDLWaitPrimary<true>();
  const auto ld_acq = [](const int* p) {
    int v;
    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
  };
  const int n_blocks = ld_acq(live), n_items = n_blocks * NWT;

  int* ctr = const_cast<int*>(live) + 1 + n_blocks + 2 * GATED * (XNT == 256);
  const int wg = tid >> 7;
  int early = 0, launch_j = -1;
  if constexpr (OVERLAP) {
    int r = 0;
    early = early_items(GATED ? n_items / 2 : n_items, GATED ? NWT / 2 : NWT, gridDim.x, r);
    if (GATED && early) launch_j = r - 1;
    if (GATED) early = 0;
  }
  // PDL order (64-row build). gg1 waits before it reads pg_route's words, like every build. gg2 starts under gg1's
  // last round and reads before its wait only (a) pg_route's words, which gg1 never writes and which were complete
  // before any gg1 CTA could trigger, and (b) in its early CTAs, their first item's rows of gg1, once the ready word
  // (live[1 + n_blocks], zeroed by pg_route) reads gridDim.x: each gg1 CTA adds 1 after bar.sync and a release fence
  // in round launch_j, by when every row of the early blocks is stored. A CTA that finds the word short waits.
  const int rdy = !tid && blockIdx.x < early && ld_acq(ctr) >= (int)gridDim.x;
  if (rdy) asm volatile("fence.proxy.async.global;" ::: "memory");
  __syncthreads();
  if (launch_j < 0) device::PDLTriggerSecondary<true>();

  if (wg == 0) {
    cutlass::arch::warpgroup_reg_dealloc<PREGS>();
    if (tid == 0) {
      int sl = 0, rnd = 0;
      int item = sched_item(0, blockIdx.x, gridDim.x, early);
      int ent_n = item < n_items ? ld_acq(live + 1 + item / NWT) : 0;
      int e_n = item < n_items ? ld_acq(block_experts + (ent_n & 0xFFFFF)) : 0;
      float g_n = item < n_items ? gs[e_n] : 0.f;
      int j = 0;
      for (; item < n_items; j++) {
        const int wt = item % NWT;
        const int ent = ent_n, e = e_n;
        const float gsv = g_n;
        const int pm = ent & 0xFFFFF, wcode = ent >> 20;
        const int nv = wcode;
        const int nxt = XNT == 256 ? __shfl_sync(1u, (int)gridDim.x + atomicAdd(ctr, 1), 0)
                                   : sched_item(j + 1, blockIdx.x, gridDim.x, early);
        if (OVERLAP && !GATED && j == rdy) device::PDLWaitPrimary<true>();
        if (XNT != 256 && nxt < n_items) ent_n = live[1 + nxt / NWT];
        int* mt = meta + (j & 1) * 4;
        mt[0] = pm;
        mt[1] = wt;
        mt[2] = wcode;
        mt[3] = __float_as_int(gsv);
        const char* xs = xg + (size_t)pm * NKT * XB;
        const char* ws = wsf + ((size_t)e * NWT + wt) * (size_t)NKT * WSB;
        const int sn = nv <= PXB / (PSUB * 128) ? PSUB : (nv <= PXB / 256 ? 2 : 1);
        const int nslot = NKT / sn;
        int ks = 0;
        for (; ks < nslot; ks++) {
          if (rnd > 0) mbar_wait(mb + NST * 8 + sl * 8, (rnd - 1) & 1);
          const u32 st = sbase + sl * SB;
          const bool rid_tma = !GATED && ks == 0;
          const u32 ridb = rid_tma ? XNT * 4 : 0;
          if (rid_tma) bulk_g2s(rbase + (j & 1) * (XNT * 4), sorted_ids + (size_t)pm * XNT, XNT * 4, mb + sl * 8);
          const int kt = sn * ks, xb = sn == 1 ? XB : PXB;
          mbar_expect_tx(mb + sl * 8, sn * (nv * 128 + WSB) + ridb);
          bulk_g2s(st, xs + (size_t)kt * nv * 128, sn * nv * 128, mb + sl * 8, 1);
          bulk_g2s(st + xb, ws + (size_t)kt * WSB, sn * WSB, mb + sl * 8);
          if (++sl == NST) {
            sl = 0;
            rnd++;
          }
          if (XNT == 256 && ks == 4 && nxt < n_items) ent_n = live[1 + nxt / NWT];
          if (ks == 16 / PSUB && nxt < n_items) e_n = block_experts[ent_n & 0xFFFFF];
          if (ks == 32 / PSUB && nxt < n_items) g_n = gs[e_n];
        }
        item = nxt;
      }
      if (XNT == 256) {
        if (rnd > 0) mbar_wait(mb + NST * 8 + sl * 8, (rnd - 1) & 1);
        meta[(j & 1) * 4] = -1;
        mbar_expect_tx(mb + sl * 8, 0);
        if (atomicAdd(ctr + 1, 1) == (int)gridDim.x - 1) ctr[0] = ctr[1] = 0;
      }
    }
    return;
  }

  cutlass::arch::warpgroup_reg_alloc<CREGS>();
  const int cw = wg - 1, wtid = tid & 127, lw = (tid >> 5) & 3, lane = tid & 31;
  Ctx c{
      smem,
      sbase,
      mb,
      ebase + cw * (GATED ? EPI1 : EPI2),
      GATED ? ((1ull << 16) | ((u64)(1024 >> 4) << 32) | (1ull << 62))
            : ((1ull << 16) | ((u64)(512 >> 4) << 32) | (2ull << 62)),
      tid - 128,
      wtid,
      lw,
      lane,
      cw,
      8 * (cw * 32 + lw * 8 + (lane >> 2)),
      1 + cw,
      {},
      {},
      0,
      0};
  const int* rid_s = reinterpret_cast<const int*>(smem + (rbase - sbase));

  for (int j = 0, item = sched_item(0, blockIdx.x, gridDim.x, early); item < n_items;
       j++, item = XNT == 256 ? 0 : sched_item(j, blockIdx.x, gridDim.x, early)) {
    mbar_wait(c.mb + c.sl * 8, c.cph);
    const volatile int* mt = meta + (j & 1) * 4;
    const int pm = mt[0], wt = mt[1], wcode = mt[2];
    if (XNT == 256 && pm < 0) break;
    const float gsv = __int_as_float(mt[3]);
    const int* rids = rid_s + (j & 1) * XNT;
    float acc[XNT / 2];
    u32 bA[16], bB[16];
    const int nv = wcode;
#define PG_ITEM(NV) item_body<GATED, NST, NV>(c, acc, bA, bB, pm, wt, gsv, rids, out, NWT, numel, m1, m1_rows)
#define PG_IF(B, NV)          \
  if ((WSET & B) && nv == NV) \
    PG_ITEM(NV);              \
  else
    PG_IF(32, 8)
    PG_IF(16, 16)
    PG_IF(8, 32)
    PG_IF(1, 64)
    PG_IF(128, 96)
    PG_IF(64, 192)
    PG_IF(512, 224)
    PG_IF(2, 128)
    PG_ITEM(XNT);
#undef PG_IF
#undef PG_ITEM
    if (j == launch_j) {
      named_bar_sync(3, 256);
      if (!c.ctid) {  // release this CTA's early rows to gg2 (ready word), then let it launch
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        atomicAdd(ctr, 1);
        device::PDLTriggerSecondary<true>();
      }
    }
  }
  if (GATED && wtid == 0) bulk_wait0();
#if defined(PG_M1RS)
  if (!GATED && m1_ep != nullptr) {
    named_bar_sync(3, 256);
    if (c.ctid == 0)
      asm volatile("fence.acq_rel.sys;\n\tmultimem.red.release.sys.global.add.u32 [%0], %1;" ::"l"(m1_ep), "r"(1u)
                   : "memory");
  }
#endif
}

constexpr int AL_MAX = 64;

__global__ void __launch_bounds__(256) pg_rep_count(
    const int* __restrict__ ids,
    int n_routes,
    int topk,
    const int* __restrict__ tab,
    int n_rep,
    int sb,
    int nb,
    int* __restrict__ cnt,
    int* __restrict__ bc) {
  __shared__ int c_s[256], ridx[256], b_s[64];
  const int t = threadIdx.x, b = blockIdx.x;
  c_s[t] = 0;
  ridx[t] = -1;
  if (t < 64) b_s[t] = 0;
  __syncthreads();
  if (t < n_rep) ridx[tab[256 + t]] = t;
  __syncthreads();
  const int i1 = min(n_routes, (b + 1) * sb * topk);
  for (int i = b * sb * topk + t; i < i1; i += 256) {
    const int e = ids[i];
    if ((u32)e >= 256u) continue;
    atomicAdd(&c_s[e], 1);
    if (ridx[e] >= 0) atomicAdd(&b_s[ridx[e]], 1);
  }
  __syncthreads();
  if (c_s[t]) atomicAdd(&cnt[t], c_s[t]);
  if (t < n_rep) bc[t * nb + b] = b_s[t];
}

__global__ void __launch_bounds__(1024) pg_plan(
    const int* __restrict__ ids,
    int topk,
    const int* __restrict__ tab,
    int n_rep,
    const int* __restrict__ emap,
    int n_global,
    int nl,
    int me,
    int sb,
    int nb,
    int numel,
    int nblocks,
    int cap,
    int wmask,
    const int* __restrict__ cnt_g,
    const int* __restrict__ bc_g,
    int* __restrict__ map,
    int* __restrict__ cur,
    int* __restrict__ sorted_ids,
    int* __restrict__ block_experts,
    int* __restrict__ live,
    const long long* __restrict__ wv) {
  extern __shared__ int bc[];
  __shared__ int cnt[256], ridx[256], cut_r[64], part_r[64], load[8], lc[AL_MAX], so[AL_MAX + 1], wsum[32], tot;
  const int t = threadIdx.x, lane = t & 31, w = t >> 5;
  if (t < 256) {
    cnt[t] = cnt_g[t];
    ridx[t] = -1;
  }
  if (t < 8) load[t] = 0;
  if (t < AL_MAX) lc[t] = 0;
  for (int i = t; i < n_rep * nb; i += 1024)
    bc[i] = bc_g[i];
  __syncthreads();
  if (t < n_rep) ridx[tab[256 + t]] = t;
  __syncthreads();
  if (n_rep && t < 256 && ridx[t] < 0) atomicAdd(&load[(tab[t] >> 8) & 7], rep_w(cnt[t]));
  __shared__ int ord[64];
  if (t < n_rep) {
    int e = tab[256 + t], k = 0;
    for (int i = 0, f; i < n_rep; i++)
      f = tab[256 + i], k += cnt[f] > cnt[e] || (cnt[f] == cnt[e] && f < e);
    ord[k] = e;
  }
  for (int j = w; j < n_rep; j += 32) {
    const int per = (nb + 31) / 32, b0 = lane * per, b1 = min(nb, b0 + per);
    int* row = bc + j * nb;
    int acc = 0;
    for (int b = b0; b < b1; b++)
      acc += row[b];
    int run = warp_prefix_sum(acc, lane) - acc;
    for (int b = b0; b < b1; b++) {
      run += row[b];
      row[b] = run;
    }
  }
  __syncthreads();
  if (w == 0) {
    float wr[8], ws = 0.f;
    int np = 0;
    for (int q = 0; q < 8; q++) {
      wr[q] = wv ? (float)wv[2 * q] : 0.f;
      if (wr[q] > 0.f) ws += wr[q], np++;
    }

    for (int q = 0; q < 8; q++)
      wr[q] = wr[q] > 0.f ? fminf(fmaxf(wr[q] * np / ws, 0.9f), 1.1f) : 1.f;

    for (int pass = 0; pass < PG_REP_CUT_PASSES; pass++) {
      for (int j = 0; j < n_rep; j++) {
        const int e = ord[j], v = tab[e], h = (v >> 8) & 7, r = (v >> 12) & 7, c = cnt[e], i = ridx[e];
        int lh = load[h], lr = load[r];
        if (pass) lr -= rep_w(part_r[i]), lh -= rep_w(c - part_r[i]);
        const float x = ((wr[h] * lh - wr[r] * lr) * XNT / (12 + XNT / 8) + wr[h] * c) / (wr[h] + wr[r]);
        const int o = lane & 2 ? c % XNT : 0, q = min(max(o + XNT * ((int)floorf((x - o) / XNT) + (lane & 1)), 0), c);
        const float f = fmaxf(wr[r] * (lr + rep_w(q)), wr[h] * (lh + rep_w(c - q)));
        const int p =
            __shfl_sync(~0u, q, __reduce_min_sync(~0u, lane < 4 ? (__float_as_uint(f) & ~3u) | lane : ~0u) & 3);
        __syncwarp();
        if (!lane) part_r[i] = p, load[r] = lr + rep_w(p), load[h] = lh + rep_w(c - p);
        __syncwarp();
      }
    }
  }
  __syncthreads();
  for (int j = w; j < n_rep; j += 32) {
    const int e = tab[256 + j], c = cnt[e], p = part_r[j], *cum = bc + j * nb;
    int u = 0;
    if (!lane && (!p || p >= c)) cut_r[j] = p ? numel / topk : 0;
    for (int b = 0, m = 0; !m && b < nb; b += 32)
      if ((m = __ballot_sync(~0u, b + lane < nb && cum[b + lane] >= p))) u = b + __ffs(m) - 1;
    for (int k = p - (u ? cum[u - 1] : 0), b = u * sb; p && p < c && k > 0; b += 32) {
      int n = 0;
      for (int q = 0; q < topk && b + lane < numel / topk; q++)
        n += ids[(size_t)(b + lane) * topk + q] == e;
      const int s = warp_prefix_sum(n, lane);
      if (n && s >= k && s - n < k) cut_r[j] = b + lane + 1, part_r[j] = p - k + s;
      k -= __shfl_sync(~0u, s, 31);
    }
  }
  __syncthreads();
  if (t < 256) {
    int s = -1, lo = 0, hi = 0x7FFFFFFF, c = cnt[t];
    if (tab) {
      const int v = tab[t], j = ridx[t];
      const int own = j >= 0 && ((v >> 12) & 7) == me ? 1 : ((v >> 8) & 7) == me ? 2 : 0;
      if (own == 1) hi = cut_r[j], c = part_r[j];
      if (own == 2 && j >= 0) lo = cut_r[j], c -= part_r[j];
      if (own && (v & 0xFF) != 0xFF) s = v & 0xFF;
    } else if (t < n_global) {
      s = emap ? emap[t] : t;
    }
    if ((unsigned)s >= (unsigned)nl) s = -1;
    map[t] = s;
    map[256 + t] = lo;
    map[512 + t] = hi;
    if (s >= 0) atomicAdd(&lc[s], c);
  }
  __syncthreads();
  if (t == 0) {
    int acc = 0;
    for (int e = 0; e < nl; e++) {
      so[e] = acc;
      acc += (lc[e] + XNT - 1) / XNT * XNT;
    }
    so[nl] = acc;
    tot = 0;
  }
  __syncthreads();
  for (int b = t; b < nblocks; b += 1024) {
    int ex = -1;
    for (int e = 0; e < nl; e++)
      if (b * XNT >= so[e] && b * XNT < so[e + 1]) ex = e;
    block_experts[b] = ex;
  }
  for (int e = 0; e < nl; e++)
    for (int p = so[e] + lc[e] + t; p < so[e + 1]; p += 1024)
      sorted_ids[p] = numel;
  if (t < nl) cur[t] = so[t];
  __syncthreads();
  const int npm = min(nblocks, so[nl] / XNT);
  for (int lo = 0; lo < nblocks; lo += cap, live += cap + 5) {
    const int hi = min(npm, lo + cap);
    for (int ci = 0; ci < 7; ci++) {
      const int cls = route_cls(ci);
      for (int base = lo; base < hi; base += 1024) {
        const int pm = base + t, e = pm < hi ? block_experts[pm] : 0, rows = so[e] + lc[e] - pm * XNT;
        const int code = route_code(rows, wmask);
        const bool ok = pm < hi && code == cls;
        const unsigned bal = __ballot_sync(0xFFFFFFFFu, ok);
        if (lane == 0) wsum[w] = __popc(bal);
        __syncthreads();
        int off = tot;
        for (int j = 0; j < w; j++)
          off += wsum[j];
        if (ok) live[1 + off + __popc(bal & ((1u << lane) - 1u))] = (pm - lo) | (code << 20);
        __syncthreads();
        if (t == 0) {
          int n = 0;
          for (int j = 0; j < 32; j++)
            n += wsum[j];
          tot += n;
        }
        __syncthreads();
      }
    }
    if (t == 0) {
      live[0] = tot;
      for (int i = 1; i <= 4; i++)
        live[tot + i] = 0;
      tot = 0;
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(256) pg_scatter(
    const int* __restrict__ ids,
    int numel,
    int topk,
    const int* __restrict__ map,
    int* __restrict__ cur,
    int* __restrict__ lids,
    int* __restrict__ sorted_ids,
    int chunk) {
  __shared__ int m[768], h[AL_MAX], base[AL_MAX];
  for (int i = threadIdx.x; i < 768; i += 256)
    m[i] = map[i];
  if (threadIdx.x < AL_MAX) h[threadIdx.x] = 0;
  __syncthreads();
  const int lo = blockIdx.x * chunk, hi = min(numel, lo + chunk);
  for (int i = lo + threadIdx.x; i < hi; i += 256) {
    const int g = ids[i], tok = i / topk;
    const int e = (u32)g < 256u && tok >= m[256 + g] && tok < m[512 + g] ? m[g] : -1;
    lids[i] = e;
    if (e >= 0) atomicAdd(&h[e], 1);
  }
  __syncthreads();
  if (threadIdx.x < AL_MAX) {
    base[threadIdx.x] = h[threadIdx.x] ? atomicAdd(&cur[threadIdx.x], h[threadIdx.x]) : 0;
    h[threadIdx.x] = 0;
  }
  __syncthreads();
  for (int i = lo + threadIdx.x; i < hi; i += 256) {
    const int e = lids[i];
    if (e >= 0) sorted_ids[base[e] + atomicAdd(&h[e], 1)] = i;
  }
}

__global__ void __launch_bounds__(512) pg_rows_mc(const uint4* __restrict__ x, char* mc, u32 nv) {
  const u32 stride = gridDim.x * 512;
  for (u32 v = blockIdx.x * 512 + threadIdx.x; v < nv; v += 8 * stride) {
    uint4 r[8];
#pragma unroll
    for (int k = 0; k < 8; k++)
      if (v + k * stride < nv) r[k] = x[v + k * stride];
#pragma unroll
    for (int k = 0; k < 8; k++)
      if (v + k * stride < nv) mc_st16(mc + (size_t)(v + k * stride) * 16, r[k]);
  }
  __syncthreads();
  if (threadIdx.x == 0) asm volatile("fence.proxy.alias;\nfence.acq_rel.sys;" ::: "memory");
}

}  // namespace pgk

#ifdef PGN_WSET
constexpr int PG_WS = PGN_WSET, PG_NS = PGN_NST;
#else
constexpr int PG_WS = 715, PG_NS = 5;
#endif
template <class T>
static bool pg_tensor(const Tensor& t, int64_t n = 0) {
  return is_type<T>(t.dtype()) && contig(t) && t.numel() >= n;
}
static int pg_sms(const Tensor& t) {
  return host::runtime::get_sm_count(t.device().device_id);
}
static int* pi(const Tensor& t) {
  return dp<int>(t);
}
static const bf16* pb(const Tensor& t) {
  return dp<const bf16>(t);
}
static const char* pc(const Tensor& t) {
  return dp<const char>(t);
}

void gather(Tensor x, Tensor xg, Tensor sids, Tensor live, int64_t n, int64_t pdl, int64_t sm, int64_t lo, int64_t hi) {
  RuntimeCheck(x.size(1) == pgk::NKT * 64 && n == x.size(0) * 8 && 0 <= lo && lo < hi && hi <= sm, "pg gather");
  LaunchKernel lk(dim3(pgk::NKT / 8, live.size(0) - 1), dim3(256), x.device());
  lk.enable_pdl(pdl != 0);
  lk(pgk::pg_gather<PG_WS, 8>, pb(x), dp<char>(xg), pi(sids), pi(live), (int)n, (int)sm, (int)lo, (int)hi);
}

void route(
    Tensor ids,
    Tensor emap,
    Tensor rtab,
    Tensor lids,
    Tensor sids,
    Tensor bexp,
    Tensor live,
    Tensor x,
    Tensor gamma,
    Tensor xg,
    double eps,
    int64_t n,
    int64_t ng,
    int64_t nl,
    int64_t pdl,
    int64_t me) {
  const int64_t nb = nl + (n + pgk::XNT - 1) / pgk::XNT;
  const int *em = emap.numel() > 0 ? pi(emap) : nullptr, *rt = rtab.numel() > 0 ? pi(rtab) : nullptr;
  const int T = (int)(n / 8), G = x.numel() ? std::min(std::max(T, 32), pg_sms(x) - 1) : 0;
  RuntimeCheck(
      pg_tensor<int32_t>(ids, n) && n <= pgk::RT_MAX && nl >= 1 && nl <= pgk::RT_E && sids.numel() >= nb * pgk::XNT &&
          live.numel() >= nb + 1 &&
          (!rt || (t_i32(rtab) && rtab.numel() >= 256 && rtab.numel() <= 512 && (u64)me < 8)) &&
          (!G ||
           (x.size(0) == T && x.size(1) == pgk::NKT * 64 && contig(x) && T <= 2 * G && gamma.numel() == pgk::NKT * 64 &&
            t_b16(gamma) && xg.numel() * 2 >= (live.numel() - 1) * pgk::NKT * pgk::XB)),
      "pg route");
  LaunchKernel lk(dim3(1 + G), dim3(1024), ids.device());
  lk.enable_pdl(pdl != 0)(
      pgk::pg_route<PG_WS>,
      pi(ids),
      em,
      (int)ng,
      (int)n,
      PG_WS,
      (int)nl,
      pi(lids),
      pi(sids),
      pi(bexp),
      pi(live),
      rt,
      rt ? (int)rtab.numel() - 256 : 0,
      (int)me,
      G ? pb(x) : nullptr,
      G ? pb(gamma) : nullptr,
      (float)eps,
      G ? dp<char>(xg) : nullptr);
}

void rows_mc(Tensor x, int64_t mc, int64_t grid) {
  const int64_t nb = x.numel() * (x.dtype().bits / 8);
  RuntimeCheck(contig(x) && nb % 16 == 0 && mc % 16 == 0, "pg rows_mc");
  const u32 nv = (u32)(nb / 16);
  LaunchKernel(dim3((u32)(std::min<int64_t>(grid, (nv + 511) / 512) + 1) / 2 * 2), dim3(512), x.device())
      .enable_cluster(dim3(2))(pgk::pg_rows_mc, dp<const uint4>(x), reinterpret_cast<char*>(mc), nv);
}

void align(
    Tensor ids,
    Tensor tab,
    Tensor emap,
    Tensor cnt,
    Tensor bc,
    Tensor map,
    Tensor cur,
    Tensor local_ids,
    Tensor sorted_ids,
    Tensor block_experts,
    Tensor live,
    Tensor w,
    int64_t me,
    int64_t sb,
    int64_t nl,
    int64_t n_global,
    int64_t cap) {
  const int n_rep = tab.numel() ? (int)tab.numel() - 256 : 0, topk = (int)ids.size(1), numel = (int)ids.numel();
  const int nb = (int)((ids.size(0) + sb - 1) / sb), smem = n_rep * nb * 4, nblocks = (int)block_experts.numel();

  const int rc = cap > 0 && cap < nblocks ? (int)cap : nblocks, rounds = (nblocks + rc - 1) / rc;
  RuntimeCheck(
      pg_tensor<int32_t>(ids, numel) && pg_tensor<int32_t>(cnt, 256) && pg_tensor<int32_t>(bc, n_rep * nb) &&
          pg_tensor<int32_t>(map, 768) && pg_tensor<int32_t>(cur, nl) && pg_tensor<int32_t>(local_ids, numel) &&
          pg_tensor<int32_t>(sorted_ids, nblocks * pgk::XNT) &&
          pg_tensor<int32_t>(live, rounds > 1 ? rounds * (rc + 5) : nblocks + 1) &&
          (tab.numel() == 0 || pg_tensor<int32_t>(tab, 256)) && n_rep <= 64 &&
          (emap.numel() == 0 || pg_tensor<int32_t>(emap, n_global)) && nl >= 1 && nl <= pgk::AL_MAX &&
          n_global <= 256 && me >= 0 && me < 8 && nb >= 1 && smem <= 44 * 1024,
      "pg align");
  auto st = LaunchKernel::resolve_device(ids.device());
  const int *ip = pi(ids), *tp = tab.numel() ? pi(tab) : nullptr, *ep = emap.numel() ? pi(emap) : nullptr;
  int *c = pi(cnt), *b = pi(bc), *m = pi(map), *cu = pi(cur), *sp = pi(sorted_ids);
  const long long* wp = w.numel() >= 16 && is_type<int64_t>(w.dtype()) ? dp<long long>(w) : nullptr;
  pgk::pg_rep_count<<<nb, 256, 0, st>>>(ip, numel, topk, tp, n_rep, (int)sb, nb, c, b);
  pgk::pg_plan<<<1, 1024, smem, st>>>(
      ip,
      topk,
      tp,
      n_rep,
      ep,
      (int)n_global,
      (int)nl,
      (int)me,
      (int)sb,
      nb,
      numel,
      nblocks,
      rc,
      PG_WS,
      c,
      b,
      m,
      cu,
      sp,
      pi(block_experts),
      pi(live),
      wp);
  pgk::pg_scatter<<<(numel + 4095) / 4096, 256, 0, st>>>(ip, numel, topk, m, cu, pi(local_ids), sp, 4096);
  RuntimeDeviceCheck();
}

template <int GATED>
static void launch(
    const Tensor& xg,
    const Tensor& wsf,
    const Tensor& gs,
    void* out,
    const int* sids,
    const Tensor& bexp,
    const Tensor& live,
    int n,
    int64_t pdl,
    int64_t m1 = 0,
    int64_t m1_ep = 0,
    int64_t m1_rows = 0) {
  constexpr auto fn = pgk::pg_gemm<GATED, PG_NS, PG_WS>;
  constexpr int smem = pgk::smem_bytes<GATED>(PG_NS);
  host::runtime::set_max_dynamic_smem_per_device<fn>(xg.device(), smem);
  const int64_t npm = live.numel() - 1;
  RuntimeCheck(
      pg_tensor<bf16_t>(xg, npm * pgk::NKT * pgk::XB / 2) && t_u8(wsf) && contig(wsf) && wsf.ndim() == 4 &&
          wsf.size(2) == pgk::NKT && wsf.size(3) == pgk::WSB && pg_tensor<float>(gs, wsf.size(0)) &&
          pg_tensor<int32_t>(bexp, npm) && pg_tensor<int32_t>(live, 1),
      "pg launch");
  LaunchKernel lk(dim3(pg_sms(xg)), dim3(384), xg.device(), smem);
  lk.enable_pdl(pdl != 0);
  bf16* mp = reinterpret_cast<bf16*>(m1);
  u32* ep = reinterpret_cast<u32*>(m1_ep);
  lk(fn, pc(xg), pc(wsf), dp<float>(gs), out, sids, pi(bexp), pi(live), (int)wsf.size(1), n, mp, ep, (int)m1_rows);
}

void gg1(Tensor xg, Tensor wsf, Tensor gs, Tensor inter, Tensor bexp, Tensor live, int64_t n, int64_t pdl) {
  RuntimeCheck(pg_tensor<bf16_t>(inter, xg.numel()) && wsf.ndim() == 4 && wsf.size(1) == pgk::NKT, "pg gg1");
  launch<1>(xg, wsf, gs, inter.data_ptr(), nullptr, bexp, live, 0, pdl);
}

void gg2(
    Tensor xg,
    Tensor wsf,
    Tensor gs,
    Tensor y,
    Tensor sids,
    Tensor bexp,
    Tensor live,
    int64_t n,
    int64_t pdl,
    int64_t m1,
    int64_t m1_ep,
    int64_t m1_rows) {
  RuntimeCheck(
      gs.numel() == wsf.size(0) && pg_tensor<int32_t>(sids) && pg_tensor<bf16_t>(y) && wsf.ndim() == 4 &&
          (m1 != 0 || (y.ndim() == 2 && y.size(0) >= n && y.size(1) == wsf.size(1) * 128)) &&
          (m1 == 0 || (m1_rows > 0 && n % m1_rows == 0)),
      "pg gg2");
  launch<0>(xg, wsf, gs, y.data_ptr(), pi(sids), bexp, live, (int)n, pdl, m1, m1_ep, m1_rows);
}

DINL void m1_ld(const bf16* __restrict__ y, int tok, uint4 (&xr)[8]) {
#pragma unroll
  for (int k = 0; k < 8; k++)
    xr[k] = __ldcg(reinterpret_cast<const uint4*>(y + ((size_t)tok * 8 + k) * 4096 + threadIdx.x * 8));
}
__global__ void __launch_bounds__(512, 1) m1_recv_kernel(
    const bf16* __restrict__ y,
    const float* __restrict__ s,
    const bf16* __restrict__ w,
    bf16* __restrict__ out,
    float eps,
    int wfirst,
    u32* __restrict__ epoch,
    u32 want,
    int S) {
  const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
  __shared__ float red[16][8];
  __shared__ float tot[8];
  if (tid == 0) {
    u32 have;
    do {
      asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(have) : "l"(epoch) : "memory");
    } while (have < want);
  }
  __syncthreads();
  const uint4 wr = hop::load_vec<uint4>(w + tid * 8);
  const u32 wu[4] = {wr.x, wr.y, wr.z, wr.w};
  uint4 xr[8], xn[8];
  if ((int)blockIdx.x < S) m1_ld(y, blockIdx.x, xr);
  for (int tok = blockIdx.x; tok < S; tok += gridDim.x) {
    if (tok + (int)gridDim.x < S) m1_ld(y, tok + gridDim.x, xn);
    float ss[8];
#pragma unroll
    for (int k = 0; k < 8; k++) {
      const u32 xu[4] = {xr[k].x, xr[k].y, xr[k].z, xr[k].w};
      float a = 0.f;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        float2 f = hop::u32f2(xu[i]);
        if (wfirst) {
          const float2 g = hop::u32f2(wu[i]);
          f.x *= g.x;
          f.y *= g.y;
        }
        a += f.x * f.x + f.y * f.y;
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1)
        a += __shfl_xor_sync(~0u, a, o);
      ss[k] = a;
    }
    if (lane == 0) {
#pragma unroll
      for (int k = 0; k < 8; k++)
        red[wp][k] = ss[k];
    }
    __syncthreads();
    if (tid < 8) {
      float t = 0.f;
#pragma unroll
      for (int i = 0; i < 16; i++)
        t += red[i][tid];
      tot[tid] = t;
    }
    __syncthreads();
    float acc[8] = {};
#pragma unroll
    for (int k = 0; k < 8; k++) {
      const float rk = rsqrtf(tot[k] * (1.0f / 4096) + eps) * s[tok * 8 + k];
      const u32 xu[4] = {xr[k].x, xr[k].y, xr[k].z, xr[k].w};
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const float2 f = hop::u32f2(xu[i]), g = hop::u32f2(wu[i]);
        acc[2 * i] += (f.x * g.x) * rk;
        acc[2 * i + 1] += (f.y * g.y) * rk;
      }
    }
    uint4 o;
    bf162* ob = reinterpret_cast<bf162*>(&o);
#pragma unroll
    for (int i = 0; i < 4; i++)
      ob[i] = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
    hop::store_vec(out + (size_t)tok * 4096 + tid * 8, o);
#pragma unroll
    for (int k = 0; k < 8; k++)
      xr[k] = xn[k];
  }
  if (tid == 0 && atomicAdd(epoch + 1, 1u) == gridDim.x - 1) {
    epoch[0] = 0;
    epoch[1] = 0;
  }
}

void m1_recv(Tensor y, Tensor s, Tensor w, Tensor out, double eps, int64_t wfirst, int64_t epoch, int64_t want) {
  const int64_t H = pgk::NKT * 64, S = out.ndim() == 2 ? out.size(0) : -1;
  RuntimeCheck(
      S >= 0 && pg_tensor<bf16_t>(out) && out.size(1) == H && pg_tensor<bf16_t>(y, S * 8 * H) &&
          pg_tensor<float>(s, S * 8) && pg_tensor<bf16_t>(w, H) && w.numel() == H && epoch != 0,
      "pg m1_recv");
  LaunchKernel lk(dim3((u32)std::min<int64_t>(S, pg_sms(out))), dim3(512), out.device());
  lk.enable_pdl();
  u32* ep = reinterpret_cast<u32*>(epoch);
  lk(m1_recv_kernel, pb(y), dp<const float>(s), pb(w), dp<bf16>(out), (float)eps, (int)wfirst, ep, (u32)want, (int)S);
}

}  // namespace sglang
