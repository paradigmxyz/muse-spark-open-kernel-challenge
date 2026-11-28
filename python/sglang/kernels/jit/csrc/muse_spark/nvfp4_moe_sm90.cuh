// NVFP4 MoE experts for sm_90a.
#pragma once

#include <sgl_kernel/tensor.h>
#include <algorithm>

#include "sm90_common.cuh"

namespace sglang::muse_spark_nvfp4_moe_sm90 {

#define KD 4096  // hidden size
#define YS (KD + 64)  // wide-path y row stride
#define WIDE 96  // wide path: max item tokens
#define NDEEP 16  // N <= NDEEP: deeper ring
#define FINE 56  // N >= FINE: group per M tile
#define TILE_BYTES 36864  // 16 rows: codes + scales
#define TOPK 8  // max routes per token
#define UNROLL _Pragma("unroll")

SGL_DEVICE void red_release(int* p) { asm("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(p) : "memory"); }
SGL_DEVICE int ld_acquire32(const int* p) {
  int v;
  asm("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
SGL_DEVICE void cp_async16(u32 dst, const void* src) {
  asm("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src));
}
template <int IMM> SGL_DEVICE uint4 lds128(u32 base, u32 off) {
  uint4 v;
  asm("{\n.reg .u32 a;\nadd.u32 a, %4, %5;\nld.shared.v4.u32 {%0,%1,%2,%3}, [a+%6];\n}\n" : "=r"(v.x), "=r"(v.y),
      "=r"(v.z), "=r"(v.w) : "r"(base), "r"(off), "n"(IMM));
  return v;
}
SGL_DEVICE uint4 lds128q(u32 base, u32 off, int j) {
  return j == 0 ? lds128<0>(base, off) : j == 1 ? lds128<512>(base, off) : j == 2 ? lds128<1024>(base, off) : lds128<1536>(base, off);
}
SGL_DEVICE u32 lds32(u32 base, u32 off) {
  u32 v;
  asm("{\n.reg .u32 a;\nadd.u32 a, %1, %2;\nld.shared.u32 %0, [a];\n}\n" : "=r"(v) : "r"(base), "r"(off));
  return v;
}
SGL_DEVICE void ldsm_x4(u32& r0, u32& r1, u32& r2, u32& r3, u32 addr) {
  asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(addr));
}
SGL_DEVICE void mma16816(float* c, const u32* a, u32 b0, u32 b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
SGL_DEVICE u32 prmt(u32 a, u32 sel) {
  u32 d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(0), "r"(sel));
  return d;
}
struct MulK {
  u32 m16, m3;
  SGL_DEVICE MulK(int x, int y) : m16(16 + ((u32)x >> 31)), m3(0x1084 + ((u32)y >> 31)) {}
};
// e5m3 scale bytes -> bf16x2 (exponent + 127).
SGL_DEVICE u32 scale_pair(u32 p, const MulK& mk) { return p * mk.m16 + 0x3F803F80; }
// a * (low or high bf16 half of s), bf16x2.
#define BMUL(name, half) \
  SGL_DEVICE u32 name(u32 a, u32 s) { \
    u32 d; \
    asm("{\n.reg .b16 l, h;\n.reg .b32 t;\nmov.b32 {l, h}, %2;\nmov.b32 t, {" #half ", " #half "};\nmul.rn.bf16x2 %0, %1, t;\n}\n" \
        : "=r"(d) : "r"(a), "r"(s)); \
    return d; \
  }
BMUL(bmul_lo, l)
BMUL(bmul_hi, h)
// 8 packed E2M1 codes per word: rotate/multiply + mask gives bf16 code * 2^-126;
// the bf16x2 multiply applies the block scale.
SGL_DEVICE void dequant(u32 q, u32 sp, u32* a, const MulK& mk) {
  u32 K = 0x81C081C0;
  a[0] = bmul_lo(q & K, sp);
  a[1] = bmul_hi(__funnelshift_l(q, q, 10) & K, sp);
  a[2] = bmul_lo(__funnelshift_l(q, q, 13) & K, sp);
  a[3] = bmul_hi(((q & 0x001B001B) * mk.m3) & K, sp);
}
// L2 evict_last store hint.
SGL_DEVICE u64 pol_evict_last() {
  u64 pol;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}
SGL_DEVICE void st_el_v4(void* p, uint4 v, u64 pol) {
  asm("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w),
      "l"(pol) : "memory");
}
SGL_DEVICE int kpos_wg(int k) {
  return (k & ~63) | (((k >> 2) & 3) << 4) | (((k >> 1) & 1) << 3) | (((k >> 4) & 3) << 1) | (k & 1);
}
// silu(gate) * up with the projection's global scale applied to both, in FP32.
SGL_DEVICE float swiglu(float gate, float up, float scale) {
  float g = gate * scale;
  return __fdividef(g, 1.f + __expf(-g)) * (up * scale);
}
SGL_DEVICE u32 pack_bf16(float lo, float hi) {
  return __bfloat16_as_ushort(__float2bfloat16(lo)) | (__bfloat16_as_ushort(__float2bfloat16(hi)) << 16);
}

// Block 0: counting-sort routes into perm + items; block 1 + m: k-interleave token m into xp.
__global__ void route_kernel(const int* __restrict__ ids, int M, int topk, int rs, int lstart, int lcount, int tt, int max_items,
    int4* items, int* perm, const bf16_t* __restrict__ x, bf16_t* xp) {
  pdl_launch();
  if (blockIdx.x > 0) {
    int m = blockIdx.x - 1;
    __shared__ __align__(16) bf16_t src[KD];
    for (int i = threadIdx.x; i < KD / 8; i += blockDim.x)
      ((uint4*)src)[i] = ((uint4*)(x + (size_t)m * KD))[i];
    __syncthreads();
    u32* dst = (u32*)(xp + (size_t)m * KD);
    u64 pol = pol_evict_last();
    for (int q = threadIdx.x; q < KD / 8; q += blockDim.x) {
      int w = 4 * q, r = w & 31;
      u32* sb = (u32*)src + ((w & ~31) | ((r >> 3) << 1) | ((r >> 2) & 1));
      st_el_v4(dst + w, make_uint4(sb[0], sb[8], sb[16], sb[24]), pol);
    }
    return;
  }
  __shared__ int cnt[32], start[32], fill[32], total;
  int tid = threadIdx.x, R = M * topk, S = M << rs;
  if (tid < 32) { cnt[tid] = 0; fill[tid] = 0; }
  __syncthreads();
  for (int r = tid; r < R; r += blockDim.x) {
    if (u32 e = ids[r] - lstart; e < lcount) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  if (tid < 32) {
    int e = tid, c = cnt[e], ni = (c + tt - 1) / tt, s = c;
    for (int o = 1; o < 32; o <<= 1) {
      int v = __shfl_up_sync(~0u, s, o);
      if (e >= o) s += v;
    }
    start[e] = s -= c;
    int off = 0, tot = 0;
    for (int j = 0; j < 32; ++j) {
      int cj = __shfl_sync(~0u, c, j), nj = __shfl_sync(~0u, ni, j);
      if (cj > c || (cj == c && j < e)) off += nj;
      tot += nj;
    }
    if (tt > 48)
      for (int j = 0; j < ni; ++j) {
        int a0 = j * c / ni, a1 = (j + 1) * c / ni;
        items[off++] = make_int4(e, s + a0, a1 - a0, 0);
      }
    else
      for (int p = 0; p < c; p += tt) items[off++] = make_int4(e, s + p, min(tt, c - p), 0);
    if (e == 0) total = tot;
  }
  __syncthreads();
  for (int it = total + tid; it < max_items; it += blockDim.x) items[it] = int4{};
  for (int r = tid; r < S; r += blockDim.x) perm[S + r] = 0;
  for (int r = tid; r < R; r += blockDim.x) {
    if (u32 e = ids[r] - lstart; e < lcount) perm[start[e] + atomicAdd(&fill[e], 1)] = ((r / topk) << rs) + r % topk;
  }
}

template <int N> SGL_DEVICE void wgmma_rs(float* d, const u32* a, u64 desc);
// Accumulator registers 4..N/2-1 of an N-wide wgmma, four per X().
#define WG_16(X) X(4, 5, 6, 7)
#define WG_24(X) WG_16(X) X(8, 9, 10, 11)
#define WG_32(X) WG_24(X) X(12, 13, 14, 15)
#define WG_40(X) WG_32(X) X(16, 17, 18, 19)
#define WG_48(X) WG_40(X) X(20, 21, 22, 23)
#define WG_56(X) WG_48(X) X(24, 25, 26, 27)
#define WG_64(X) WG_56(X) X(28, 29, 30, 31)
#define WG_72(X) WG_64(X) X(32, 33, 34, 35)
#define WG_80(X) WG_72(X) X(36, 37, 38, 39)
#define WG_88(X) WG_80(X) X(40, 41, 42, 43)
#define WG_96(X) WG_88(X) X(44, 45, 46, 47)
#define WG_REG(a, b, c, e) ",%" #a ",%" #b ",%" #c ",%" #e
#define WG_ACC(a, b, c, e) , D4(a)
#define WGMMA_RS(N, A0, A1, A2, A3, DESC) \
  template <> \
  SGL_DEVICE void wgmma_rs<N>(float* d, const u32* a, u64 desc) { \
    asm("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n" #N "k16.f32.bf16.bf16 {%0,%1,%2,%3" \
        WG_##N(WG_REG) "}, {%" #A0 ",%" #A1 ",%" #A2 ",%" #A3 "}, %" #DESC ", p, 1, 1, 0;\n}\n" \
        : D4(0) WG_##N(WG_ACC) \
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc)); \
  }
WGMMA_RS(16, 8, 9, 10, 11, 12)
WGMMA_RS(24, 12, 13, 14, 15, 16)
WGMMA_RS(32, 16, 17, 18, 19, 20)
WGMMA_RS(40, 20, 21, 22, 23, 24)
WGMMA_RS(48, 24, 25, 26, 27, 28)
WGMMA_RS(56, 28, 29, 30, 31, 32)
WGMMA_RS(64, 32, 33, 34, 35, 36)
WGMMA_RS(72, 36, 37, 38, 39, 40)
WGMMA_RS(80, 40, 41, 42, 43, 44)
WGMMA_RS(88, 44, 45, 46, 47, 48)
WGMMA_RS(96, 48, 49, 50, 51, 52)
SGL_DEVICE void red_add_f32(float* p, float a) {
  asm("red.global.add.f32 [%0], %1;" :: "l"(p), "f"(a) : "memory");
}
// 0xFFFF sentinels in y, polled by norm_sent_kernel.
SGL_DEVICE void wg_sent_fill(float* yz, const int* perm, int p0, int ntok, int rb) {
  u64 pol = pol_evict_last();
  for (int i = threadIdx.x; i < ntok * 8; i += blockDim.x) {
    bf16_t* row = (bf16_t*)yz + (size_t)perm[p0 + (i >> 3)] * YS;
    st_el_v4((uint4*)(row + rb * 64) + (i & 7), make_uint4(~0u, ~0u, ~0u, ~0u), pol);
  }
}

// One warpgroup: 128 weight rows x N tokens, K slice ksi; all threads load and MMA.
template <int MODE, int TT, int STAGES, int N, int KS, bool LR = false>
SGL_DEVICE void wg_main(const u8* Wb, const u8* Sb, u8* smem, u32 sbase,
    const bf16_t* const* xrow, int ntok, float gs, int p0, int rb, const int* perm, void* out,
    const MulK mk, int* flag, int* rc, int ksi, float* yz, int sent, int rs) {
  constexpr int BK = 128, NKS = KD / BK / KS;
  Wb += (size_t)ksi * NKS * 1024;
  Sb += (size_t)ksi * NKS * 128;
  constexpr int W_ST = 8192, S_ST = 1024, ST = W_ST + S_ST + TT * 256, NXL = (N * 16 + 127) / 128;
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const u8 *wsrc = Wb + (size_t)warp * TILE_BYTES + lane * 16,
      *ssrc = Sb + (size_t)(tid >> 3) * TILE_BYTES + (tid & 7) * 16;
  u32 wdst = warp * 1024 + lane * 16;
  constexpr bool WD = N > 48;
  constexpr int NXA = WD ? 1 : NXL;
  const u8* xsrc[NXA];
  u32 xdst[NXA];
  bool xon[NXA];
  const u8* xg = nullptr;
  bool xlast = (tid >> 4) + 8 * (NXL - 1) < ntok;
  int c = tid & 15, row = tid >> 4;
#define WG_XDST(c, row) W_ST + S_ST + (c >> 3) * (TT * 128) + row * 128 + (((c & 7) ^ (row & 7)) << 4)
  if (WD && MODE == 2) xg = (u8*)(xrow[0] + (size_t)(tid >> 4) * KD + ksi * NKS * BK + (tid & 15) * 8);
  u32 xtk[WD && MODE == 1 ? (NXL + 1) / 2 : 1];
  if (WD && MODE == 1) {
    xg = (u8*)xrow[0] - (size_t)(perm[p0] >> rs) * KD * 2 + (size_t)(ksi * NKS * BK + c * 8) * 2;
    for (int j = 0, r0 = row; j < (NXL + 1) / 2; ++j, r0 += 16) {
      int r1 = r0 + 8;
      u32 t0 = r0 < ntok ? perm[p0 + r0] >> rs : 0, t1 = 2 * j + 1 < NXL && r1 < ntok ? perm[p0 + r1] >> rs : 0;
      xtk[j] = t0 | (t1 << 16);
    }
  }
  u32 xgd = WD ? WG_XDST(c, row) : 0;
  for (int i = 0; i < (WD ? 0 : NXL); ++i) {
    int idx = tid + i * 128, row = idx >> 4, c = idx & 15;
    xon[i] = idx < N * 16 && row < ntok;
    xsrc[i] = (u8*)(xrow[xon[i] ? row : 0] + ksi * NKS * BK + c * 8);
    xdst[i] = WG_XDST(c, row);
  }
  auto load_ws = [&](u32 st) {
    cp_async16(st + wdst, wsrc);
    cp_async16(st + wdst + 512, wsrc + 512);
    cp_async16(st + wdst + 4096, wsrc + 4 * TILE_BYTES);
    cp_async16(st + wdst + 4608, wsrc + 4 * TILE_BYTES + 512);
    if (tid < 64) cp_async16(st + W_ST + tid * 16, ssrc);
    wsrc += 1024;
    ssrc += 128;
  };
  auto load_x = [&](u32 st) {
    if (WD) {
      for (int i = 0; i < NXL; ++i) {
        u32 t = xtk[i >> 1] >> (i & 1) * 16 & 0xffff;
        if (i < NXL - 1 || xlast) cp_async16(st + xgd + i * 1024, MODE == 2 ? xg + i * 8 * KD * 2 : xg + t * (KD * 2));
      }
      xg += BK * 2;
      return;
    }
    for (int i = 0; i < NXA; ++i) {
      if (xon[i]) cp_async16(st + xdst[i], xsrc[i]);
      xsrc[i] += BK * 2;
    }
  };
  float acc[2][N / 2];
  for (int a = 0; a < 2; ++a)
    for (int b = 0; b < N / 2; ++b) acc[a][b] = 0.f;
  constexpr int DIST = STAGES - 1;
  for (int s = 0; s < DIST; ++s) load_ws(sbase + s * ST);
  if (MODE == 1 && yz) {
    if (sent) {
      wg_sent_fill(yz, perm, p0, ntok, rb);
    } else {
      u64 pol = pol_evict_last();
      for (int i = tid; i < ntok * 16; i += 128)
        st_el_v4((uint4*)(yz + (size_t)perm[p0 + (i >> 4)] * KD + rb * 64) + (i & 15), uint4{}, pol);
    }
  }
  // Wait for this item's gate-up blocks (flag), then PDL-release.
  if (MODE == 2) {
    if (tid == 0)
      while (ld_acquire32(flag) < 2 * KD / 128) __nanosleep(100);
    __syncthreads();
    pdl_launch();
  }
  for (int s = 0; s < DIST; ++s) { load_x(sbase + s * ST); ASM("cp.async.commit_group;"); }
  u32 qoff = warp * 2048 + lane * 16, soff = W_ST + warp * 256 + lane * 4,
      send = sbase + STAGES * ST, sld = sbase + DIST * ST, scp = sbase;
  // Per K step: wait oldest stage, refill, dequant + MMA.
  for (int ks = 0; ks < NKS; ++ks) {
    asm("cp.async.wait_group %0;" :: "n"(DIST - 1));
    __syncthreads();
    if (ks + DIST < NKS) { load_ws(sld); load_x(sld); }
    ASM("cp.async.commit_group;");
    if ((sld += ST) == send) sld = sbase;
    u32 cur = scp, xs = scp + W_ST + S_ST;
    u64 dbase = ((u64)((1024 >> 4) | (1 << 30)) << 32) | ((1 << 16) + (xs >> 4));
    if ((scp += ST) == send) scp = sbase;
    u32 sc0 = lds32(cur, soff), sc1 = lds32(cur, soff + 128);
    auto dequant_tile = [&](int kgl, int mt, u32 (*a)[4]) {
      uint4 q = lds128q(cur, qoff, mt * 2 + kgl);
      u32 sp = scale_pair(prmt(mt ? sc1 : sc0, 0x4140 + kgl * 0x0202), mk);
      dequant(q.x, sp, a[0], mk);
      dequant(q.y, sp, a[1], mk);
      dequant(q.z, sp, a[2], mk);
      dequant(q.w, sp, a[3], mk);
    };
    if (N >= FINE || LR) {
      UNROLL for (int kgl = 0; kgl < 2; ++kgl)
        for (int mt = 0; mt < 2; ++mt) {
          u32 a[4][4];
          dequant_tile(kgl, mt, a);
          wg_fence();
          for (int i = 0; i < 4; ++i) wgmma_rs<N>(acc[mt], a[i], dbase + kgl * (TT * 8) + i * 2);
          wg_commit();
          if (kgl == 1 && mt == 1) wg_wait<0>(); else wg_wait<1>();
        }
      continue;
    }
    u32 a[2][2][4][4];
    for (int kgl = 0; kgl < 2; ++kgl) {
      for (int mt = 0; mt < 2; ++mt) dequant_tile(kgl, mt, a[kgl][mt]);
      if (N <= 8) {
        for (int nt = 0; nt < N / 8; ++nt)
          for (int jj = 0; jj < 2; ++jj) {
            int row = nt * 8 + (lane & 7);
            u32 b0, b1, b2, b3;
            ldsm_x4(b0, b1, b2, b3, xs + kgl * (TT * 128) + row * 128 + (((jj * 4 + (lane >> 3)) ^ (row & 7)) << 4));
            mma16816(&acc[0][nt * 4], a[kgl][0][2 * jj], b0, b1);
            mma16816(&acc[1][nt * 4], a[kgl][1][2 * jj], b0, b1);
            mma16816(&acc[0][nt * 4], a[kgl][0][2 * jj + 1], b2, b3);
            mma16816(&acc[1][nt * 4], a[kgl][1][2 * jj + 1], b2, b3);
          }
      } else {
        wg_fence();
        for (int i = 0; i < 4; ++i)
          for (int mt = 0; mt < 2; ++mt) wgmma_rs<N>(acc[mt], a[kgl][mt][i], dbase + kgl * (TT * 8) + i * 2);
        wg_commit();
        if (kgl == 1) wg_wait<0>();
      }
    }
  }
  wg_wait<0>();
  asm("cp.async.wait_group 0;" ::);
  fence_regs(acc[0]);
  fence_regs(acc[1]);
  int g = lane >> 2, t = lane & 3;
  auto each_out = [&](auto body) {
    for (int nt = 0; nt < N / 8; ++nt)
      for (int h = 0, n = nt * 8 + 2 * t; h < 2; ++h, ++n) body(nt, h, n);
  };
  if (MODE == 1 || KS == 1) {
    __syncthreads();
    bf16_t* tile = (bf16_t*)smem;
    if (MODE == 1) {
      constexpr int RS = 72;
      for (int mt = 0; mt < 2; ++mt) {
        int f = kpos_wg((warp * 2 + mt) * 8 + g);
        each_out([&](int nt, int h, int n) {
          float gt = acc[mt][nt * 4 + h] * gs, up = acc[mt][nt * 4 + 2 + h] * gs;
          tile[n * RS + f] = __float2bfloat16(__fdividef(gt, 1.f + __expf(-gt)) * up);
        });
      }
      __syncthreads();
      bf16_t* o = (bf16_t*)out + (size_t)p0 * KD + rb * 64;
      u64 pol = pol_evict_last();
      for (int i = tid; i < ntok * 8; i += 128) {
        int row = i >> 3, c = i & 7;
        st_el_v4(o + (size_t)row * KD + c * 8, *(uint4*)(tile + row * RS + c * 8), pol);
      }
      __syncthreads();
      if (tid == 0) red_release(flag);
    } else {
      constexpr int RS = 136;
      for (int mt = 0; mt < 2; ++mt) {
        int r = (warp * 2 + mt) * 16 + g;
        each_out([&](int nt, int h, int n) {
          tile[n * RS + r] = __float2bfloat16(acc[mt][nt * 4 + h] * gs);
          tile[n * RS + r + 8] = __float2bfloat16(acc[mt][nt * 4 + 2 + h] * gs);
        });
      }
      __syncthreads();
      int c = tid & 15;
      for (int i = tid; i < ntok * 16; i += 128) {
        int row = i >> 4;
        *(uint4*)((bf16_t*)out + (size_t)perm[p0 + row] * YS + rb * 128 + c * 8) = *(uint4*)(tile + row * RS + c * 8);
      }
    }
    return;
  }
  // Split-K: atomic adds into fp32 y, then bump route counters.
  for (int mt = 0; mt < 2; ++mt) {
    int T = rb * 8 + warp * 2 + mt;
    for (int nt = 0; nt < N / 8; ++nt)
      for (int h = 0, n = nt * 8 + 2 * t; h < 2; ++h, ++n)
        if (n < ntok) {
          float* y = (float*)out + (size_t)perm[p0 + n] * KD + 16 * T + g;
          red_add_f32(y, acc[mt][nt * 4 + h] * gs);
          red_add_f32(y + 8, acc[mt][nt * 4 + 2 + h] * gs);
        }
  }
  __syncthreads();
  if (tid < ntok) red_release(rc + perm[p0 + tid]);
}

// Grid x: column block x K slice; grid y: item (SPILL: loops items).
template <int MODE, int TT, int STAGES, int KS, int SPILL>
__global__ void __launch_bounds__(128, TT == WIDE ? 3 : 1) wg_gemm_kernel(const u8* W,
    const float* __restrict__ gsc, const int4* items, const int* __restrict__ perm, const bf16_t* X,
    void* out, int tpe, int* rc, float* yz, int y0, int ny, int sent, int rs) {
  if (MODE == 1) {
    if (!SPILL) ASM("griddepcontrol.wait;");
    if (SPILL && sent && yz)
      for (int y = y0 + blockIdx.y; y < ny; y += gridDim.y) {
        int4 it = items[y];
        if (it.z == 0) break;
        wg_sent_fill(yz, perm, it.y, it.z, blockIdx.x % (tpe >> 3));
      }
    pdl_launch();
  }
  extern __shared__ __align__(1024) u8 smem_raw[];
  constexpr int XR = TT == 16 ? 32 : TT;
  __shared__ const bf16_t* xrow[XR];
  auto run_item = [&](int y) {
    int4 it = items[y];
    int ntok = it.z, nrb = tpe >> 3;
    if (ntok == 0) return;
    int e = it.x, p0 = it.y, rb = blockIdx.x % nrb, ksi = blockIdx.x / nrb, tid = threadIdx.x;
    if (tid < XR) {
      int row = tid >= ntok ? 0 : MODE == 1 ? perm[p0 + tid] >> rs : p0 + tid;
      xrow[tid] = X + (size_t)row * KD;
    }
    __syncthreads();
    const u8 *Wb = W + ((size_t)e * tpe + rb * 8) * TILE_BYTES, *Sb = Wb + 32768;
    u32 sraw = saddr(smem_raw), sbase = (sraw + 1023) & ~1023u;
    float gs = gsc[e];
    int nt = (ntok + 7) >> 3, *flag = (int*)(items + y) + 3;
#define WG_CASE(K) \
    if (nt == K) { \
      constexpr int N = 8 * K; \
      constexpr bool lr = TT == 16 && N > 16 && N <= 32, wide = TT == WIDE && N > 48; \
      constexpr bool deep = TT == WIDE && N <= NDEEP; \
      constexpr int DSTG = std::max(STAGES * (9216 + 48 * 256), 2 * (9216 + TT * 256)) / (9216 + N * 256); \
      if (lr || N <= TT) \
        wg_main<MODE, lr ? 32 : deep ? N : TT == WIDE && !wide ? 48 : TT, \
            lr ? STAGES * (9216 + 16 * 256) / (9216 + 32 * 256) : wide ? 2 : deep ? DSTG : STAGES, N, KS, lr>( \
            Wb, Sb, smem_raw + (sbase - sraw), sbase, xrow, ntok, gs, p0, rb, perm, out, MulK(tpe, tpe), flag, rc, \
            ksi, yz, sent, rs); \
      return; \
    }
    WG_CASE(1) WG_CASE(2) WG_CASE(3) WG_CASE(4) WG_CASE(5) WG_CASE(6)
    WG_CASE(7) WG_CASE(8) WG_CASE(9) WG_CASE(10) WG_CASE(11) WG_CASE(12)
  };
  if (!SPILL) return run_item(blockIdx.y);
  for (int y = y0 + blockIdx.y; y < ny; y += gridDim.y) {
    if (items[y].z == 0) return;
    __syncthreads();
    run_item(y);
  }
}

#define NORM_ROUTES() \
  int tok = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31; \
  float4 w0 = ((float4*)nw)[tid * 2], w1 = ((float4*)nw)[tid * 2 + 1]; \
  bool loc[TOPK]; \
  float sc[TOPK]; \
  for (int k = 0; k < TOPK; ++k) { \
    loc[k] = k < topk && (ids[tok * topk + k] - lo) < (u32)lcount; \
    sc[k] = loc[k] ? tw[tok * topk + k] : 0.f; \
  }
#define NORM_STORE() \
  bf16x2_t p[4]; \
  for (int i = 0; i < 4; ++i) p[i] = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]); \
  ((uint4*)(out + (size_t)tok * KD))[tid] = *(uint4*)p;
// Block per token: waits on route counters, sums tw * RMS-normed (y * nw).
__global__ void __launch_bounds__(512) norm_sum_kernel(const float* y, const float* __restrict__ nw, const float* __restrict__ tw,
    const int* __restrict__ ids, bf16_t* out, float eps, int lo, int lcount, int topk, int rs, const int* rc, int need) {
  __shared__ float red[TOPK][16];
  NORM_ROUTES()
  float v[TOPK][8] = {}, ss[TOPK] = {};
  auto load_route = [&](int k) {
    float4* yr = (float4*)(y + (size_t)((tok << rs) + k) * KD) + tid * 2;
    float4 a = __ldcg(yr), b = __ldcg(yr + 1);
    v[k][0] = a.x * w0.x; v[k][1] = a.y * w0.y; v[k][2] = a.z * w0.z; v[k][3] = a.w * w0.w;
    v[k][4] = b.x * w1.x; v[k][5] = b.y * w1.y; v[k][6] = b.z * w1.z; v[k][7] = b.w * w1.w;
    for (int i = 0; i < 8; ++i) ss[k] += v[k][i] * v[k][i];
  };
  u32 pend = 0;
  for (int k = 0; k < TOPK; ++k) pend |= loc[k] << k;
  while (pend) {
    bool ready = false;
    if (lane < TOPK && (pend >> lane & 1)) ready = ld_acquire32(rc + (tok << rs) + lane) >= need;
    u32 rm = __ballot_sync(~0u, ready);
    __syncwarp();
    if (rm == 0) {
      __nanosleep(100);
      continue;
    }
    pend &= ~rm;
    for (int k = 0; k < TOPK; ++k)
      if ((rm >> k) & 1) load_route(k);
  }
  for (int k = 0; k < TOPK; ++k) {
    for (int o = 16; o > 0; o >>= 1) ss[k] += __shfl_xor_sync(~0u, ss[k], o);
    if (lane == 0) red[k][warp] = ss[k];
  }
  __syncthreads();
  float acc[8] = {};
  for (int k = 0; k < TOPK; ++k)
    if (loc[k]) {
      float tot = 0.f;
      for (int w = 0; w < 16; ++w) tot += red[k][w];
      float r = rsqrtf(tot / KD + eps) * sc[k];
      for (int i = 0; i < 8; ++i) acc[i] += v[k][i] * r;
    }
  NORM_STORE()
}

SGL_DEVICE uint4 ld_relaxed_v4(const void* p) {
  uint4 v;
  asm("ld.relaxed.gpu.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)
      : "memory");
  return v;
}
SGL_DEVICE void unpack_scaled(const uint4& q, float4 w0, float4 w1, float (&v)[8]) {
  auto f = [&](int i) { return __bfloat1622float2(((const bf16x2_t*)&q)[i]); };
  float2 f0 = f(0), f1 = f(1), f2 = f(2), f3 = f(3);
  v[0] = f0.x * w0.x; v[1] = f0.y * w0.y; v[2] = f1.x * w0.z; v[3] = f1.y * w0.w;
  v[4] = f2.x * w1.x; v[5] = f2.y * w1.y; v[6] = f3.x * w1.z; v[7] = f3.y * w1.w;
}
SGL_DEVICE bool has_sent16(uint4 q) {
  return (__vcmpeq2(q.x, ~0u) | __vcmpeq2(q.y, ~0u) | __vcmpeq2(q.z, ~0u) | __vcmpeq2(q.w, ~0u)) != 0;
}
// Same for bf16 y: re-reads rows until no 0xFFFF sentinel.
__global__ void __launch_bounds__(512) norm_sent_kernel(const bf16_t* y, const float* __restrict__ nw,
    const float* __restrict__ tw, const int* __restrict__ ids, bf16_t* out, float eps, int lo, int lcount, int topk, int rs) {
  NORM_ROUTES()
  __shared__ float tot[TOPK], red[16][TOPK];
  uint4 q[TOPK];
#define NS_LOAD(k) q[k] = ld_relaxed_v4((uint4*)(y + (size_t)((tok << rs) + k) * YS) + tid)
  for (int k = 0; k < TOPK; ++k)
    if (loc[k]) NS_LOAD(k);
  u32 pend = 0;
  for (int k = 0; k < TOPK; ++k)
    if (loc[k] && has_sent16(q[k])) pend |= 1 << k;
  while (pend) {
    for (int k = 0; k < TOPK; ++k)
      if (pend & (1 << k)) NS_LOAD(k);
    for (int k = 0; k < TOPK; ++k)
      if ((pend & (1 << k)) && !has_sent16(q[k])) pend &= ~(1 << k);
  }
  float ss[TOPK] = {};
  for (int k = 0; k < TOPK; ++k)
    if (loc[k]) {
      float v[8];
      unpack_scaled(q[k], w0, w1, v);
      ss[k] = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3] + v[4] * v[4] +
          v[5] * v[5] + v[6] * v[6] + v[7] * v[7];
    }
  float a4[4], a2[2];
  bool b4 = lane & 16, b3 = lane & 8, b2 = lane & 4;
  for (int j = 0; j < 4; ++j)
    a4[j] = (b4 ? ss[j + 4] : ss[j]) + __shfl_xor_sync(~0u, b4 ? ss[j] : ss[j + 4], 16);
  for (int j = 0; j < 2; ++j)
    a2[j] = (b3 ? a4[j + 2] : a4[j]) + __shfl_xor_sync(~0u, b3 ? a4[j] : a4[j + 2], 8);
  float s1 = (b2 ? a2[1] : a2[0]) + __shfl_xor_sync(~0u, b2 ? a2[0] : a2[1], 4);
  s1 += __shfl_xor_sync(~0u, s1, 2);
  s1 += __shfl_xor_sync(~0u, s1, 1);
  if ((lane & 3) == 0) red[warp][lane >> 2] = s1;
  __syncthreads();
  if (tid < 128) {
    float s = red[tid & 15][tid >> 4];
    for (int o = 8; o > 0; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    if ((tid & 15) == 0) tot[tid >> 4] = s;
  }
  __syncthreads();
  float acc[8] = {};
  for (int k = 0; k < TOPK; ++k)
    if (loc[k]) {
      float v[8];
      unpack_scaled(q[k], w0, w1, v);
      float r = rsqrtf(tot[k] / KD + eps) * sc[k];
      for (int i = 0; i < 8; ++i) acc[i] += v[i] * r;
    }
  NORM_STORE()
}

constexpr int NKS = 32, CODE_BYTES = 16384, WCHUNK = 18432, WS = 4, TSLOT = 256 * 144;
constexpr int NCONS = 256, NTHREADS = 384, CBASE = 128, MB = 2, UQ = 4, NLOCAL = 64, NW = 7;
constexpr int MAXTILES = 1536, FIRSTMAX = 264, FIRST_OFF = MAXTILES * 48, FTAB = 4097, RT = 1024;
constexpr int PART = 2 * (MB * 48 / 8) * NCONS;
constexpr u32 OFF_TRING = WS * WCHUNK, OFF_FULL = OFF_TRING + WS * TSLOT, OFF_EMPTY = OFF_FULL + 8 * WS;

// narrow_kernel args: scales, tile/unit tables, split-K partials, gate-up mid, y, counters, maps.
struct Params {
  const float *gs13, *gs2;
  const int *tiles, *units, *hdr;
  float4* part;
  u8* inter;
  bf16_t* y;
  u32 *ready1, *ctr;
  CUtensorMap tmap[NW], wmap[4];
};
// Shared memory: weight and tile rings, their full/empty mbarriers, the unit queue.
struct __align__(128) Smem {
  u8 wring[WS * WCHUNK];
  u8 tile_ring[WS * TSLOT];
  u64 full[WS], empty[WS], uq_full[UQ], uq_empty[UQ], staged, need;
  int uq[UQ][8], ks_old;
};

// Ring cursor: slot in the low 16 bits, phase parity above (flips on wrap).
SGL_DEVICE u32 ring_next(u32 k) { return (k & 0xFFFF) + 1 == WS ? (k & 0xFFFF0000) + 0x10000 : k + 1; }
SGL_DEVICE void bar_cons() { asm("bar.sync 1, %0;" :: "n"(NCONS) : "memory"); }
SGL_DEVICE void sts32(u32 a, u32 v) { asm("st.shared.u32 [%0], %1;" :: "r"(a), "r"(v) : "memory"); }
// Byte offset of (col, f) in an N-token swizzled tile slot; SwiGLU output is the down tile.
SGL_DEVICE u32 sw_offset(int n, int col, int f) {
  int nn = f & 63;
  return (f >> 6) * 128 * n + col * 128 + (((2 * ((nn >> 2) & 3) + ((nn >> 1) & 1)) ^ (col & 7)) << 4) + (2 * (nn >> 4) + (nn & 1)) * 2;
}

// Unit record d[8]: d[0] kind (0: gate-up; split-K half in bits 1-2, partial slot from bit 3), d[1] column
// block, d[2] tile, d[3..6] the tile's int4 (d[3] expert), d[7] its w again.
#define X1_REC() \
  d[0] = wv >> 30; d[1] = (wv >> 16) & 0x3FFF; d[2] = tile; \
  *(int4*)(d + 3) = t; d[7] = t.w; \
  if (u >= ks0) d[0] |= ((1 + ((u - ks0) & 1)) << 1) | (((u - ks0) >> 1) << 3);

// Ranks routes per expert, cuts them into ftab-width tiles, lists GEMM units.
__global__ void __launch_bounds__(RT, 1) plan_kernel(const int* ids, int lstart, int lcount, int* local, int* rank, int n_routes,
    const int* ftab, int* seg, int* tiles, int* units, int* hdr, u32* ready1, u32* ctr, int big_w, int ksplit) {
  __shared__ int s_nb[NLOCAL], s_ns[NLOCAL], s_bb[NLOCAL], s_sb[NLOCAL], s_cnt[NLOCAL];
  __shared__ int s_u1b[NLOCAL], s_u1s[NLOCAL], s_u2b[NLOCAL], s_u2s[NLOCAL], s_wc[RT / 32][NLOCAL], s_cw[NLOCAL];
  __shared__ short s_ftab[FTAB];
  __shared__ int s_ntiles, s_NB;
  int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if (tid < 4) ctr[tid] = 0;
  for (int i = tid; i < FTAB; i += RT) s_ftab[i] = __ldg(ftab + i);
  for (int j = lane; j < NLOCAL; j += 32) s_wc[warp][j] = 0;
  __syncthreads();
  int per = (n_routes + 4 * RT - 1) / (4 * RT) * 128, begin = warp * per, end = min(begin + per, n_routes);
  for (int pass = 0; pass < 2; ++pass) {
    for (int b0 = begin; b0 < end; b0 += 128) {
      int ev[4];
      for (int j = 0; j < 4; ++j) {
        int i = b0 + 32 * j + lane;
        ev[j] = i < end ? __ldg(ids + i) - lstart : -1;
      }
      for (int j = 0, i = b0 + lane; j < 4; ++j, i += 32) {
        int e = ev[j];
        bool loc = e < (u32)lcount;
        if (!pass) {
          if (loc) atomicAdd(&s_wc[warp][e], 1);
          continue;
        }
        u32 peers = __match_any_sync(~0u, loc ? e : -1);
        int leader = __ffs(peers) - 1, b = loc && lane == leader ? s_wc[warp][e] : 0;
        b = __shfl_sync(~0u, b, leader);
        if (loc && lane == leader) s_wc[warp][e] = b + __popc(peers);
        if (i < end) {
          local[i] = loc ? e : 0;
          rank[i] = loc ? b + __popc(peers & ((1u << lane) - 1)) : -1;
        }
      }
    }
    __syncthreads();
    if (tid < NLOCAL) {
      int run = 0;
      for (int w = 0; w < RT / 32; ++w) {
        int v = s_wc[w][tid];
        s_wc[w][tid] = pass ? 0 : run;
        run += v;
      }
      if (!pass) s_cnt[tid] = run;
    }
    __syncthreads();
  }
  // A thread per local slot (home experts, then hot-expert copies).
  int e = tid, c = 0, nb = 0, ns = 0, cw = 0, pos = 0, seg_e = 0;
  if (tid < NLOCAL) {
    c = s_cnt[e];
    for (int r = c; r > 0;) {
      int w = s_ftab[min(r, FTAB - 1)];
      r -= min(w, r);
      cw += w;
      if (w >= big_w) ++nb; else ++ns;
    }
    s_cw[e] = cw;
  }
  __syncthreads();
  if (tid < NLOCAL) {
    for (int j = 0; j < NLOCAL; ++j) {
      int cj = s_cnt[j];
      if (j < e) seg_e += s_cw[j];
      pos += (cj > c || (cj == c && j < e)) ? 1 : 0;
    }
    seg[e] = seg_e;
    s_nb[pos] = nb;
    s_ns[pos] = ns;
  }
  __syncthreads();
  if (tid < NLOCAL) {
    int ib = 0, is = 0, NB = 0, NS = 0;
    for (int j = 0; j < NLOCAL; ++j) {
      int b2 = s_nb[j], s2 = s_ns[j];
      if (j < tid) { ib += b2; is += s2; }
      NB += b2;
      NS += s2;
    }
    s_bb[tid] = ib;
    s_sb[tid] = NB + is;
    s_u1b[tid] = 32 * ib;
    s_u2b[tid] = 16 * ib;
    s_u1s[tid] = 32 * is;
    s_u2s[tid] = 16 * is;
    if (tid == 0) {
      s_NB = NB;
      s_ntiles = min(NB + NS, MAXTILES);
    }
  }
  __syncthreads();
  if (tid < NLOCAL) {
    int bi = s_bb[pos], si = s_sb[pos], off = 0;
    for (int r = c; r > 0;) {
      int w = s_ftab[min(r, FTAB - 1)], nt = min(w, r), idx = w >= big_w ? bi++ : si++;
      if (idx < MAXTILES) *(int4*)(tiles + idx * 8) = make_int4(e, w, nt, seg_e + off);
      off += w;
      r -= nt;
    }
  }
  __syncthreads();
  int ntiles = s_ntiles, NB = s_NB, NS = ntiles - NB, nu0 = ntiles * 48,
      ks0 = nu0 - min(min(ksplit, 16 * NS), MAXTILES * 48 - nu0);
  if (tid == 0) {
    hdr[0] = 2 * nu0 - ks0;
    hdr[1] = ks0;
  }
  for (int t = tid; t < ntiles; t += RT) ready1[t] = 0;
  for (int j = tid; j < nu0 - ks0; j += RT) ready1[MAXTILES + j] = 0;
  auto g = [&](const int* ub, const int* n, const int* b, int u, int kind) {
    int p = 0, hi = NLOCAL - 1;
    while (p < hi) {
      int mid = (p + hi + 1) >> 1;
      if (ub[mid] <= u) p = mid; else hi = mid - 1;
    }
    int i = u - ub[p];
    return kind | ((i / n[p]) << 16) | (b[p] + i % n[p]);
  };
  for (int u = tid; u < 32 * NB; u += RT) units[u] = g(s_u1b, s_nb, s_bb, u, 0);
  int L = 32 * NS + 16 * NB, S2 = 16 * NB;
  for (int u = tid; u < L; u += RT) {
    int c1 = (long long)(u + 1) * S2 / L, c0 = (long long)u * S2 / L;
    units[32 * NB + u] = c1 > c0 ? g(s_u2b, s_nb, s_bb, c1 - 1, 1 << 30) : g(s_u1s, s_ns, s_sb, u - c1, 0);
  }
  for (int u = tid; u < 16 * NS; u += RT) {
    int idx = 32 * ntiles + 16 * NB + u, v = g(s_u2s, s_ns, s_sb, u, 1 << 30);
    if (idx < ks0) {
      units[idx] = v;
    } else {
      units[2 * idx - ks0] = v;
      units[2 * idx - ks0 + 1] = v;
    }
  }
  __syncthreads();
  for (int u = tid; u < FIRSTMAX; u += RT) {
    int d[8] = {-1};
    if (u < 2 * nu0 - ks0) {
      int wv = units[u], tile = wv & 0xFFFF;
      int4 t = ((int4*)tiles)[2 * tile];
      X1_REC()
    }
    int4* fr = (int4*)(units + FIRST_OFF + u * 8);
    fr[0] = *(int4*)d;
    fr[1] = *(int4*)(d + 4);
  }
}

constexpr int HC_E = 256, HC_T = 1024, HC_R = 64;
// Hot-expert copies: global slot ids -> this rank's local ones.
__global__ void __launch_bounds__(HC_T, 1) split_kernel(const int* ids, const int* cps,
    int* out, long long* stat, int n, int topk, int J, int X, int M, int me, int iters) {
  __shared__ int s_h[HC_E], s_thr[HC_E], s_dst[HC_E], s_m[HC_E], s_ld[HC_R];
  int tid = threadIdx.x;
  if (tid < HC_E) { s_h[tid] = 0; s_thr[tid] = 0; s_dst[tid] = -1; s_m[tid] = 0; }
  if (tid < HC_R) s_ld[tid] = 0;
  __syncthreads();
  for (int i = tid; i < n; i += HC_T) {
    u32 s = (u32)__ldg(ids + i);
    if (s < (u32)HC_E) atomicAdd(&s_h[s], 1);
  }
  __syncthreads();
  if (tid < HC_E) atomicAdd(&s_ld[min(tid / M, HC_R - 1)], s_h[tid]);
  __syncthreads();
  if (tid == 0) {
    // stat += {busiest rank load before the split, after it, routes, 1}.
    int hi0 = 0, hi = 0, tot = 0;
    for (int r = 0; r < HC_R; ++r) { hi0 = max(hi0, s_ld[r]); tot += s_ld[r]; }
    for (int it = 0; it < iters; ++it) {
      for (int j = 0; j < J; ++j) {
        int s = __ldg(cps + j);
        if ((u32)s >= (u32)HC_E) continue;
        int a = s / M, b = j / X;
        int v = min(max(s_m[j] + ((s_ld[a] - s_ld[b]) >> 1), 0), s_h[s]), d = v - s_m[j];
        s_m[j] = v;
        s_ld[a] -= d;
        s_ld[b] += d;
      }
    }
    for (int j = 0; j < J; ++j) {
      int s = __ldg(cps + j);
      if ((u32)s >= (u32)HC_E || s_h[s] == 0) continue;
      s_thr[s] = (int)(((long long)s_m[j] << 16) / s_h[s]);
      s_dst[s] = j;
    }
    for (int r = 0; r < HC_R; ++r) hi = max(hi, s_ld[r]);
    if (tot) { stat[0] += hi0; stat[1] += hi; stat[2] += tot; stat[3] += 1; }
  }
  __syncthreads();
  for (int i = tid; i < n; i += HC_T) {
    int s = __ldg(ids + i), o = -1;
    if ((u32)s < (u32)HC_E) {
      if ((int)(((u32)(i / topk) * 40503u) & 65535u) < s_thr[s]) {  // row hash
        int j = s_dst[s];
        o = j / X == me ? M + j % X : -1;
      } else {
        o = s / M == me ? s - me * M : -1;
      }
    }
    out[i] = o;
  }
}

// Block per token: copies x, k-interleaved, to its routes' xp rows.
__global__ void __launch_bounds__(256) scatter_kernel(const bf16_t* x, const int* __restrict__ local,
    const int* __restrict__ rank, const int* __restrict__ seg, int topk, bf16_t* xp, int* pos) {
  __shared__ int dst[TOPK];
  int t = blockIdx.x, tid = threadIdx.x;
  if (tid < topk) {
    int i = t * topk + tid, r = rank[i];
    pos[i] = dst[tid] = r >= 0 ? seg[local[i]] + r : -1;
  }
  __syncthreads();
  u32* src = (u32*)(x + (size_t)t * KD);
  for (int h = 0; h < 2; ++h) {
    int w = 4 * (tid + 256 * h), b = (w & ~31) | ((w & 31) >> 2);
    uint4 v = make_uint4(__ldg(src + b), __ldg(src + b + 8), __ldg(src + b + 16), __ldg(src + b + 24));
    for (int k = 0; k < topk; ++k)
      if (dst[k] >= 0) ((uint4*)(xp + (size_t)dst[k] * KD))[tid + 256 * h] = v;
  }
}
// Split-K: kind bits 1-2 select the whole K range or half of the NKS ring stages.
SGL_DEVICE int unit_k0(int kind) { return ((kind >> 1) & 3) == 2 ? NKS / 2 : 0; }
SGL_DEVICE int unit_nks(int kind) { return (kind >> 1) & 3 ? NKS / 2 : NKS; }
// This thread's weight codes (cw) and block scales (s, bf16x2 pairs) for MB slabs from a ring slot.
SGL_DEVICE void load_stage(u32 tc, u32 tsc, u32 (&cw)[MB][8], u32 (&s)[MB][2]) {
  for (int m = 0; m < MB; ++m) {
    for (int h = 0; h < 2; ++h) ((uint4*)cw[m])[h] = lds128q(tc, m * 4096, h);
    u32 sw = lds32(tsc, m * 512);
    for (int h = 0; h < 2; ++h) s[m][h] = scale_pair(prmt(sw, 0x4140 + h * 0x0202), MulK(0, 0));
  }
}
// The same after waiting for ring slot rk.
SGL_DEVICE u32 ring_stage(u32 sbase, u32 rk, u32 tc, u32 tsc, u32 (&cw)[MB][8], u32 (&s)[MB][2]) {
  u32 slot = rk & 0xFFFF;
  mbar_wait(sbase + OFF_FULL + 8 * slot, (rk >> 16) & 1);
  load_stage(tc + slot * WCHUNK, tsc + slot * WCHUNK, cw, s);
  return slot;
}

// Unit K loop: per ring slot, dequant + wgmma; frees the previous slot.
template <int N>
SGL_DEVICE void run_wg(u32 sbase, float (&acc)[MB][N / 2], u32 tc, u32 tsc, int lane, u32& rk, u32& last, int nks) {
  u64 dbase = (((sbase + OFF_TRING) & 0x3FFFF) >> 4) | (1 << 16) | ((u64)(1024 >> 4) << 32) | ((u64)1 << 62);
  u32 A[2][MB][4];
  for (int ks = 0; ks < nks; ++ks) {
    u32 cw[MB][8], s[MB][2], slot = ring_stage(sbase, rk, tc, tsc, cw, s);
    u64 dslot = dbase + ((slot * TSLOT) >> 4);
    for (int gi = 0; gi < 8; ++gi) {
      int b = gi & 1;
      for (int m = 0; m < MB; ++m) dequant(cw[m][gi], s[m][gi >> 2], A[b][m], MulK(0, 0));
      wg_fence();
      for (int m = 0; m < MB; ++m) {
        u64 dd = dslot + (gi >> 2) * 8 * N + (gi & 3) * 2;
        if (N > 96) {
          wgmma_rs<72>(acc[m], A[b][m], dd);
          wgmma_rs<N - 72>(acc[m] + 36, A[b][m], dd + 576);
        } else {
          wgmma_rs<N>(acc[m], A[b][m], dd);
        }
      }
      wg_commit();
      wg_wait<1>();
      if (gi == 0 && lane == 0 && ks > 0) mbar_arrive(sbase + OFF_EMPTY + 8 * last);
    }
    last = slot;
    rk = ring_next(rk);
  }
}

// N <= 16: ldmatrix + mma.sync.
template <int N>
SGL_DEVICE void run_mma(u32 sbase, float (&acc)[MB][N / 2], u32 tc, u32 tsc, int lane, u32& rk, u32& last, int nks) {
  constexpr int NB = N / 8, NL = 4 * NB;
  int r = lane & 7, mi = lane >> 3;
  u32 loff[NL];
  for (int t = 0; t < NL; ++t) {
    int x = 4 * t + mi, h = x & 1, j = (x >> 1) % NB, s = (x >> 1) / NB;
    loff[t] = (s >> 2) * 128 * N + (8 * j + r) * 128 + (((2 * (s & 3) + h) ^ r) << 4);
  }
  for (int ks = 0; ks < nks; ++ks) {
    u32 cw[MB][8], s[MB][2], slot = ring_stage(sbase, rk, tc, tsc, cw, s);
    u32 tb = sbase + OFF_TRING + slot * TSLOT, B[NL][4];
    for (int t = 0; t < NL; ++t) ldsm_x4(B[t][0], B[t][1], B[t][2], B[t][3], tb + loff[t]);
    for (int k = 0; k < 8; ++k)
      for (int m = 0; m < MB; ++m) {
        u32 A[4];
        dequant(cw[m][k], s[m][k >> 2], A, MulK(0, 0));
        for (int j = 0; j < NB; ++j) {
          int x = 2 * (k * NB + j);
          mma16816(&acc[m][4 * j], A, B[x >> 2][x & 3], B[(x + 1) >> 2][(x + 1) & 3]);
        }
      }
    __syncwarp();
    if (ks + 1 < nks && lane == 0) mbar_arrive(sbase + OFF_EMPTY + 8 * slot);
    last = slot;
    rk = ring_next(rk);
  }
}
// Swap one value with the lane 4 apart: each lane stores two adjacent rows as bf16x2.
SGL_DEVICE u32 pair_rows(float c0, float c1, bool odd) {
  float other = __shfl_xor_sync(~0u, odd ? c0 : c1, 4);
  return odd ? pack_bf16(other, c1) : pack_bf16(c0, other);
}

// Consumer. Gate-up: SwiGLU into the last ring slot. Down: bf16 y.
template <int N>
SGL_DEVICE void unit_body(Smem& S, const Params& p, const int (&d)[8], u32& rk) {
  int ctid = threadIdx.x - CBASE, lane = ctid & 31, c = ctid >> 7, w = (ctid >> 5) & 3, g = lane >> 2, q = lane & 3;
  bool odd = g & 1;
  float acc[MB][N / 2] = {};
  for (int m = 0; m < MB; ++m) fence_regs(acc[m]);
  u32 last = 0, sbase = saddr(&S), tc = sbase + c * MB * 4096 + w * 1024 + lane * 16,
      tsc = sbase + CODE_BYTES + (c * MB * 128 + (ctid & 127)) * 4;
  (N <= 16 ? run_mma<N> : run_wg<N>)(sbase, acc, tc, tsc, lane, rk, last, unit_nks(d[0]));
  wg_wait<0>();
  for (int m = 0; m < MB; ++m) fence_regs(acc[m]);
  if (d[0] == 0) {
    bar_cons();
    float gsc = __ldg(p.gs13 + d[3]);
    int col = 2 * q + odd, f = 8 * w + (g & ~1);
    u32 stage = sbase + OFF_TRING + last * TSLOT, a0 = stage + sw_offset(N, col, 32 * (MB * c) + f),
        a1 = stage + sw_offset(N, col, 32 * (MB * c + 1) + f);
    UNROLL for (int jn = 0; jn < N / 8; ++jn) {
      u32 wd[MB];
      for (int m = 0; m < MB; ++m)
        wd[m] = pair_rows(swiglu(acc[m][4 * jn], acc[m][4 * jn + 2], gsc), swiglu(acc[m][4 * jn + 1], acc[m][4 * jn + 3], gsc), odd);
      sts32((odd ? a1 : a0) + 1024 * jn, odd ? wd[1] : wd[0]);
      sts32((odd ? a0 : a1) + 1024 * jn, odd ? wd[0] : wd[1]);
    }
    ASM("fence.proxy.async.shared::cta;");
    __syncwarp();
    if (lane == 0) mbar_arrive(&S.staged);
    return;
  }
  if (lane == 0) mbar_arrive(sbase + OFF_EMPTY + 8 * last);
  // Split-K: park half in p.part; the second arrival adds its half and stores.
  if (int half = N <= 48 ? (d[0] >> 1) & 3 : 0) {
    float4 *base = p.part + (size_t)(d[0] >> 3) * PART + ctid, *mine = base + (half - 1) * (PART / 2),
        *other = base + (2 - half) * (PART / 2);
    for (int m = 0; m < MB; ++m)
      for (int i = 0; i < N / 8; ++i)
        mine[(m * N / 8 + i) * NCONS] = *(float4*)&acc[m][4 * i];
    bar_cons();
    if (ctid == 0) {
      __threadfence();
      S.ks_old = atomicAdd(p.ready1 + MAXTILES + (d[0] >> 3), 1);
      __threadfence();
    }
    bar_cons();
    int old = S.ks_old;
    bar_cons();
    if (old != 1) return;
    for (int m = 0; m < MB; ++m)
      for (int i = 0; i < N / 8; ++i) {
        float4 v = __ldcg(other + (m * N / 8 + i) * NCONS);
        for (int j = 0; j < 4; ++j) acc[m][4 * i + j] += (&v.x)[j];
      }
  }
  float gsc = __ldg(p.gs2 + d[3]);
  bf16_t* base = p.y + (size_t)d[6] * KD + 256 * d[1] + 128 * c + 32 * w + 4 * g;
  UNROLL for (int jn = 0; jn < N / 8; ++jn)
    for (int v = 0, col = 8 * jn + 2 * q; v < 2; ++v, ++col)
      if (col < d[5])
        *(uint2*)(base + col * KD) = make_uint2(pack_bf16(acc[0][4 * jn + v] * gsc, acc[0][4 * jn + 2 + v] * gsc),
            pack_bf16(acc[1][4 * jn + v] * gsc, acc[1][4 * jn + 2 + v] * gsc));
}
// Unit queue from the scheduler warp; blocks < FIRSTMAX start from p.units.
SGL_DEVICE void uq_read(Smem& S, int i, int (&d)[8]) {
  mbar_wait(saddr(&S.uq_full[i % UQ]), (i / UQ) & 1);
  for (int j = 0; j < 8; ++j) d[j] = *(volatile int*)&S.uq[i % UQ][j];
}
SGL_DEVICE void first_rec(const Params& p, int (&d)[8]) {
  int4* fr = (int4*)(p.units + FIRST_OFF + blockIdx.x * 8);
  for (int h = 0; h < 2; ++h) ((int4*)d)[h] = __ldg(fr + h);
}
SGL_DEVICE bool uq_read_warp(Smem& S, const Params& p, int i, int lane, int (&d)[8]) {
  if (lane == 0) {
    if (i == 0 && blockIdx.x < FIRSTMAX)
      first_rec(p, d);
    else
      uq_read(S, i, d);
  }
  for (int j = 0; j < 8; ++j) d[j] = __shfl_sync(~0u, d[j], 0);
  if (lane == 0) mbar_arrive(&S.uq_empty[i % UQ]);
  return d[0] >= 0;
}

// Warp 2: claims units, publishes records via uq.
__device__ void scheduler(Smem& S, const Params& p) {
  int nu = __ldg(p.hdr), ks0 = __ldg(p.hdr + 1);
  for (int i = 0;; ++i) {
    if (i > 0) {
      mbar_wait(&S.uq_empty[(i - 1) % UQ], ((i - 1) / UQ) & 1);
      mbar_wait(&S.need, (i - 1) & 1);
    }
    int d[8] = {-1};
    if (i == 0 && blockIdx.x < FIRSTMAX) {
      first_rec(p, d);
    } else {
      int u = i == 0 ? blockIdx.x : atomicAdd(p.ctr, 1) + gridDim.x;
      if (u < nu) {
        int wv = __ldg(p.units + u), tile = wv & 0xFFFF;
        int4 t = __ldg((int4*)p.tiles + 2 * tile);
        X1_REC()
      }
    }
    for (int j = 0; j < 8; ++j) S.uq[i % UQ][j] = d[j];
    mbar_arrive(&S.uq_full[i % UQ]);
    if (d[0] < 0) return;
  }
}
SGL_DEVICE void wait_free(Smem& S, u32 k, int lane) {
  if (lane == 0) mbar_wait(saddr(&S.empty[k & 0xFFFF]), ((k >> 16) & 1) ^ 1);
  __syncwarp();
}

// Warp 3: copies gate-up tiles to inter, frees the slot, bumps ready1.
__device__ void store_warp(Smem& S, const Params& p, int lane) {
  u32 sbase = saddr(&S), last = sbase + OFF_TRING + (WS - 1) * TSLOT;
  for (int i = 0, n1 = 0, d[8]; uq_read_warp(S, p, i, lane, d); ++i) {
    if (d[0] != 0 || lane != 0) continue;
    mbar_wait(&S.staged, n1++ & 1);
    asm("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
        :: "l"(p.inter + (size_t)d[7] * 8192 + (size_t)d[1] * 256 * d[4]), "r"(last), "r"(256 * d[4]) : "memory");
    ASM("cp.async.bulk.commit_group;\ncp.async.bulk.wait_group.read 0;");
    asm("mbarrier.arrive.shared::cta.b64 _, [%0], %1;" :: "r"(sbase + OFF_EMPTY + 8 * (WS - 1)), "r"(NCONS / 32) : "memory");
    ASM("cp.async.bulk.wait_group 0;\nfence.proxy.async.global;");
    asm("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(p.ready1 + d[2]) : "memory");
  }
}

// Warp 0: TMA-loads codes + scales into the ring.
__device__ void producer_weights(Smem& S, const Params& p, int lane) {
  u32 rk = 0;
  for (int i = 0, d[8]; uq_read_warp(S, p, i, lane, d); ++i) {
    u64 map = (u64)&p.wmap[d[0] ? 2 : 0];
    int tile = d[3] * (d[0] ? 256 : 512) + d[1] * 16, k0 = unit_k0(d[0]), k1 = k0 + unit_nks(d[0]),
        kneed = max(k1 - (d[4] <= 8 ? 3 : d[4] <= 32 ? 2 : d[4] <= 48 ? 1 : 0), k0);
    for (int ks = k0; ks < k1; ++ks, rk = ring_next(rk)) {
      wait_free(S, rk, lane);
      if (lane != 0) continue;
      u32 slot = rk & 0xFFFF, full = saddr(&S.full[slot]), dst = saddr(S.wring) + slot * WCHUNK;
      if (ks == kneed) mbar_arrive(&S.need);
      mbar_expect_tx(full, WCHUNK + 256 * d[4]);
      for (int h = 0; h < 2; ++h)
        asm("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
            :: "r"(dst + h * CODE_BYTES), "l"(map + h * sizeof(CUtensorMap)), "r"(0), "r"(ks), "r"(tile), "r"(full) : "memory");
    }
    if (lane == 0 && kneed == k1) mbar_arrive(&S.need);
  }
}

// Warp 1: X tiles via TMA from xp, or from inter once ready1 >= 32.
__device__ void producer_tiles(Smem& S, const Params& p, int lane) {
  u32 rk = 0;
  for (int i = 0, d[8]; uq_read_warp(S, p, i, lane, d); ++i) {
    int n = d[4], k0 = unit_k0(d[0]), k1 = k0 + unit_nks(d[0]);
    u64 map = (u64)&p.tmap[n == 16 ? 0 : n == 32 ? 1 : n == 48 ? 2 : n == 80 ? 3 : n == 96 ? 4 : n == 120 ? 5 : 6];
    for (int ks = k0; ks < k1; ++ks, rk = ring_next(rk)) {
      wait_free(S, rk, lane);
      if (d[0] != 0 && ks == k0 && lane == 0) {
        while (ld_acquire32((int*)(p.ready1 + d[2])) < 32) __nanosleep(64);
        ASM("fence.proxy.async.global;");
      }
      __syncwarp();
      if (lane != 0) continue;
      u32 slot = rk & 0xFFFF, dst = saddr(S.tile_ring + slot * TSLOT), bar = saddr(&S.full[slot]);
      if (d[0] == 0) {
        for (int h = 0; h < 2; ++h)
          asm("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
              :: "r"(dst + h * 128 * n), "l"(map), "r"(ks * 128 + 64 * h), "r"(d[7]), "r"(bar) : "memory");
      } else {
        asm("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
            :: "r"(dst), "l"(p.inter + (size_t)d[7] * 8192 + (size_t)ks * 256 * n), "r"(256 * n), "r"(bar) : "memory");
      }
    }
  }
}

// Block per SM. Warps 0-3: weight TMA, tile TMA, scheduler, store; 4-11: MMA.
__global__ void __launch_bounds__(NTHREADS, 1) narrow_kernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) u8 smem_x1[];
  Smem& S = *(Smem*)smem_x1;
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) {
    for (int s = 0; s < WS; ++s) { mbar_init(&S.full[s], 1); mbar_init(&S.empty[s], NCONS / 32); }
    for (int s = 0; s < UQ; ++s) { mbar_init(&S.uq_full[s], 1); mbar_init(&S.uq_empty[s], NCONS + 3); }
    mbar_init(&S.staged, NCONS / 32);
    mbar_init(&S.need, 1);
    ASM("fence.mbarrier_init.release.cluster;\nfence.proxy.async.shared::cta;");
  }
  __syncthreads();
  if (warp < CBASE / 32) {
    ASM("setmaxnreg.dec.sync.aligned.u32 40;");
    if (warp == 0) producer_weights(S, p, lane);
    else if (warp == 1) producer_tiles(S, p, lane);
    else if (warp == 2) { if (lane == 0) scheduler(S, p); }
    else store_warp(S, p, lane);
    return;
  }
  ASM("setmaxnreg.inc.sync.aligned.u32 232;");
  u32 rk = 0;
  for (int i = 0;; ++i) {
    int d[8];
    uq_read(S, i, d);
    mbar_arrive(&S.uq_empty[i % UQ]);
    if (d[0] < 0) break;
#define UNIT_CASE(N) case N / 8: unit_body<N>(S, p, d, rk); break;
    switch (d[4] >> 3) {
      UNIT_CASE(16) UNIT_CASE(32) UNIT_CASE(48) UNIT_CASE(80) UNIT_CASE(96) UNIT_CASE(120)
      default: unit_body<144>(S, p, d, rk);
    }
  }
}

using TV = tvm::ffi::TensorView;
inline cudaStream_t stream_of(TV t) { return host::LaunchKernel::resolve_device(t.device()); }
template <typename T> inline T* dptr(TV t) { return (T*)t.data_ptr(); }
#define SMEM_ATTR(k, n) host::RuntimeDeviceCheck(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, n))
#define PDL cudaLaunchAttributeProgrammaticStreamSerialization
#define KCHECK() host::RuntimeDeviceCheck(cudaGetLastError())
template <typename T> T arg(T v) { return v; }
inline void* arg(TV t) { return t.data_ptr(); }
template <typename... KArgs, typename... Args>
static void launch(cudaStream_t s, cudaLaunchAttributeID id, void (*k)(KArgs...), dim3 g, dim3 b, size_t smem, Args... args) {
  cudaLaunchAttribute a;
  a.id = id;
  a.val.cooperative = 1;  // shares its int slot with programmaticStreamSerializationAllowed
  cudaLaunchConfig_t c = {g, b, smem, s, &a, 1};
  host::RuntimeDeviceCheck(cudaLaunchKernelEx(&c, k, (KArgs)arg(args)...));
}

// Gate-up + down, PDL-chained; items past `rows` share 2 SPILL rows.
template <int TT, int ST, int KS>
static void gemm(cudaStream_t s, TV w13, TV w2, TV gs13, TV gs2, TV items, TV perm, TV xp, TV inter, TV y, TV nw, int rows,
    int rs) {
  constexpr int SMEM = (TT == WIDE ? std::max(ST * (9216 + 48 * 256), 2 * (9216 + TT * 256)) : ST * (8192 + 1024 + TT * 256)) + 1024;
  int ni = items.size(0), t13 = w13.size(1), t2 = w2.size(1), sent = KS == 1;
  int* rc = dptr<int>(perm) + perm.size(0) / 2;
  auto run = [&](auto spill, int y0, int g) {
    constexpr int SP = decltype(spill)::value;
    auto k1 = wg_gemm_kernel<1, TT, ST, 1, SP>;
    auto k2 = wg_gemm_kernel<2, TT, ST, KS, SP>;
    static int init = (SMEM_ATTR(k1, SMEM), SMEM_ATTR(k2, SMEM), 0);
    launch(s, PDL, k1, dim3(t13 / 8, g), dim3(128), SMEM, w13, gs13, items, perm, xp, inter, t13, rc, y, y0, ni,
        sent, rs);
    launch(s, PDL, k2, dim3(t2 / 8 * KS, g), dim3(128), SMEM, w2, gs2, items, perm, inter, y, t2, rc,
        sent ? nw.data_ptr() : nullptr, y0, ni, sent, rs);
  };
  run(std::false_type{}, 0, rows);
  if (rows < ni) run(std::true_type{}, rows, 2);
}

// M <= 64: split-K 2, fp32 y + counters; else bf16 y + sentinels.
inline void moe(TV ids, TV x, TV tw, TV nw, TV out, TV items, TV perm, TV xp, TV inter, TV y, TV w13, TV w2, TV gs13, TV gs2,
    double eps, int64_t lstart, int64_t rs, int64_t rows) {
  int M = x.size(0), topk = ids.size(1), lc = w13.size(0);
  cudaStream_t s = stream_of(x);
  route_kernel<<<1 + M, 1024, 0, s>>>(dptr<int>(ids), M, topk, rs, lstart, lc, M <= 64 ? 32 : WIDE, items.size(0),
      dptr<int4>(items), dptr<int>(perm), dptr<bf16_t>(x), dptr<bf16_t>(xp));
  KCHECK();
  (M <= 64 ? gemm<16, 4, 2> : gemm<WIDE, 3, 1>)(s, w13, w2, gs13, gs2, items, perm, xp, inter, y, nw, rows, rs);
  if (M <= 64)
    launch(s, PDL, norm_sum_kernel, dim3(M), dim3(512), 0, y, nw, tw, ids, out, eps, lstart, lc, topk, rs,
        dptr<int>(perm) + perm.size(0) / 2, w2.size(1) / 8 * 2);
  else
    launch(s, PDL, norm_sent_kernel, dim3(M), dim3(512), 0, y, nw, tw, ids, out, eps, lstart, lc, topk, rs);
}

inline void split(TV ids, TV cps, TV out, TV stat, int64_t copies, int64_t num_local, int64_t rank, int64_t iters) {
  int n = ids.size(0) * ids.size(1), J = cps.size(0);
  host::RuntimeCheck(J <= HC_E && copies > 0 && J <= copies * HC_R && num_local > 0 && (HC_E - 1) / num_local < HC_R && stat.size(0) >= 4,
      "split: bad copy table");
  split_kernel<<<1, HC_T, 0, stream_of(ids)>>>(dptr<const int>(ids), dptr<const int>(cps), dptr<int>(out), dptr<long long>(stat), n, (int)ids.size(1), J,
      (int)copies, (int)num_local, (int)rank, (int)iters);
  KCHECK();
}

// Plan + scatter, TMA maps, narrow_kernel.
inline void x1(TV x, TV ids, TV w13, TV w2, TV gs13, TV gs2, TV ftab, TV work, TV part, TV idx, TV buf, int64_t lstart,
    int64_t ksplit, int64_t sms) {
  int M = x.size(0), topk = ids.size(1), R = M * topk, rows = buf.size(1);
  int *seg = dptr<int>(work), *tiles = seg + 64, *units = tiles + MAXTILES * 8, *hdr = units + FIRST_OFF + 8 * FIRSTMAX;
  int* local = dptr<int>(idx);
  u32* ready1 = (u32*)(hdr + 4);
  bf16_t* xp = dptr<bf16_t>(buf);
  cudaStream_t s = stream_of(x);
  plan_kernel<<<1, RT, 0, s>>>(dptr<int>(ids), lstart, w13.size(0), local, local + R, R, dptr<int>(ftab), seg, tiles,
      units, hdr, ready1, ready1 + 2 * MAXTILES, 80, ksplit);
  scatter_kernel<<<M, 256, 0, s>>>(dptr<bf16_t>(x), local, local + R, seg, topk, xp, local + 2 * R);
  Params p{dptr<float>(gs13), dptr<float>(gs2), tiles, units, hdr, dptr<float4>(part),
      (u8*)(xp + rows * KD), xp, ready1, ready1 + 2 * MAXTILES};
  cuuint32_t widths[NW] = {16, 32, 48, 80, 96, 120, 144};
  cuuint64_t dims[2] = {KD, (cuuint64_t)rows}, strides[1] = {2 * KD};
  for (int i = 0; i < NW; ++i) {
    cuuint32_t box[2] = {64, widths[i]};
    tma_encode(&p.tmap[i], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, xp, dims, strides, box, CU_TENSOR_MAP_SWIZZLE_128B);
  }
  for (int i = 0; i < 4; ++i) {
    const TV& w = i < 2 ? w13 : w2;
    cuuint64_t wdims[3] = {i & 1 ? 32u : 256u, NKS, (cuuint64_t)(w.size(0) * w.size(1))};
    cuuint64_t wstrides[2] = {i & 1 ? 128u : 1024u, TILE_BYTES};
    cuuint32_t box[3] = {i & 1 ? 32u : 256u, 1, 16};
    tma_encode(&p.wmap[i], CU_TENSOR_MAP_DATA_TYPE_UINT32, 3, dptr<u8>(w) + (i & 1) * 32768, wdims, wstrides, box,
        CU_TENSOR_MAP_SWIZZLE_NONE);
  }
  SMEM_ATTR(narrow_kernel, sizeof(Smem));
  narrow_kernel<<<sms, NTHREADS, sizeof(Smem), s>>>(p);
  KCHECK();
}

}
