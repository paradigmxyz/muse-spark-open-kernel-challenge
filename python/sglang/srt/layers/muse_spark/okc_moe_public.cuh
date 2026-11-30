#define MOE_WPA_BUFB 0
#define MOE_KSX1 4
#define MOE_KSX2 4
#define MOE_KSX8 4
#define MOE_FT_PARM 1
#define MOE_FT_CFG 4
#define MOE_E2_KSXNT2 2
#define MOE_LATE9 1500
#define MOE_LATE9_CFG 1
#define MOE_E2_KSXNT1 4
#define MOE_SPLW (KW>1?0.75f:1.0f)
#define MOE_GATHER_MIN0 (MW<8?9:5)
#define MOE_L2_CLD 3
#define MOE_SPLW8 0.6f
#define MOE_WPS_SSUS 200
#define MOE_PREG 72
#ifndef OKCK_FAST_SF
#define OKCK_FAST_SF 0
#endif
#ifndef OKCK_D2U_ORDER
#define OKCK_D2U_ORDER 1
#define OKCK_NATIVE_SF 1
#endif
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned long long u64;
#define DEVI __device__ __forceinline__
#define MOE_IT_XSV true
#define MOE_IT2_XSV false
#define IT2K (AEPI && KW == 1 && NT == 4 && MW == 1)
#define IT2X (IT2K && MOE_IT2_XSV && !MOE_XB0V && HASWG && WGMIN == 3 && MOE_WPA_BUFB > 0)
#define IT2XOFF (WB + SB + 8 * XP)
#define W0KB (SEPIC ? (NT == 1 ? 1 : 2) : (IT2K ? 4 : ((ITK && MW == 4) ? 8 : ((ITK && MW == 8) ? 16 : 0))))
#undef MOE_W0_S6E_M
#undef MOE_W0_SA_M
#define MOE_W0_SA_M 0
#define MOE_W0_SA_S 0
#define W0SA(site) (((MOE_W0_SA_M) & W0KB) && ((MOE_W0_SA_S) & (site)))
#undef MOE_W0_CS_M
#undef MOE_W0_QM_M
#undef MOE_W0_HP_M
#undef MOE_W0_EB_M
#define MOE_W0_HPK 0
#define W0CSSK false
struct __align__(16) StageInfo { int item, phase, tile, rb, ks, st, last, n, p0, e, pad0, pad1; };
DEVI u32 smem_addr(const void* p) {
 u32 r;
 asm volatile("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(r) : "l"(p));
 return r;
}
template <bool C> DEVI u32 w0_sa(const void* p) {
 if constexpr (C) return (u32)__cvta_generic_to_shared(p);
 else return smem_addr(p);
}
DEVI float u2f(u32 x) { float f; asm("mov.b32 %0, %1;" : "=f"(f) : "r"(x)); return f; }
DEVI void mbar_init(u32 bar, u32 count) {
 asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
DEVI void mbar_arrive_tx(u32 bar, u32 bytes) {
 asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEVI void mbar_arrive(u32 bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
DEVI void mbar_arrive4(u32 bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], 4;" :: "r"(bar) : "memory"); }
DEVI bool mbar_try(u32 bar, u32 parity) {
 u32 ok;
 asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
  : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
 return ok != 0;
}
#define MOE_SUSPEND 1000000
DEVI bool mbar_try_s(u32 bar, u32 parity) {
 u32 ok;
 asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3; selp.u32 %0, 1, 0, p; }"
  : "=r"(ok) : "r"(bar), "r"(parity), "n"(MOE_SUSPEND) : "memory");
 return ok != 0;
}
DEVI void mbar_wait(u32 bar, u32 parity) { while (!mbar_try(bar, parity)) {} }
DEVI void mbar_sleep(u32 bar, u32 parity) {
 while (!mbar_try_s(bar, parity)) {}
}
template <int HINT> DEVI void mbar_sleep_h(u32 bar, u32 parity) {
 u32 ok = 0;
 while (!ok)
  asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3; selp.u32 %0, 1, 0, p; }"
   : "=r"(ok) : "r"(bar), "r"(parity), "n"(HINT) : "memory");
}
DEVI void bulk_g2s(u32 dst, const void* src, u32 bytes, u32 bar, u64 pol) {
 asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
  :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEVI u64 policy_evict_first() { u64 p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
DEVI u64 policy_evict_last() { u64 p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p; }
DEVI int ld_acquire(const int* p) {
 int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
DEVI int ld_relaxed(const int* p) {
 int v; asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
DEVI void red_release_add(int* p, int v) {
 asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
DEVI u32 gtimer() { u32 t; asm volatile("mov.u32 %0, %globaltimer_lo;" : "=r"(t)); return t; }
#define FTKB (RW == 4 ? (NT == 1 ? 1 : (NT == 2 ? 2 : 0)) : ((RW == 8 && NT == 4 && MW == 1) ? 4 : 0))
#define FTON (((MOE_FT_CFG) & FTKB) != 0)
#define FT_GSDV FTON
#define FT_PARV ((((MOE_FT_PARM) & FTKB) != 0) && PARV)
#define SU_EPM 3
#define SUEPV ((((SU_EPM) & FTKB) != 0) && EARLY && WBLKC)
template <bool B, class T, class F> struct wpn_cond { using type = T; };
template <class T, class F> struct wpn_cond<false, T, F> { using type = F; };
#define MOE_WPN_L3MV false
DEVI void consumer_sync() { asm volatile("bar.sync 1, 256;" ::: "memory"); }
DEVI u32 bmul2(u32 a, u32 b) { u32 d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
DEVI u16 f2bf(float f) { u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f)); return r; }
DEVI void mma16816(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
 asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
  : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
  : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEVI u32 scale_pair(u32 b);
template <int K, bool IM = false> DEVI u32 scale_of(u32 w) { return scale_pair((w >> (8 * K)) & 0xFF); }
DEVI u32 scale_pair(u32 b) {
 if constexpr (OKCK_FAST_SF) return b * 0x00100010u + 0x77007700u;
 float f = u2f(((b & 0x80u) << 24) | ((b & 0x7Fu) << 20));
 f = f * 6.6461399789245794e35f;
 f = f * 6.6461399789245794e35f;
 u32 r; asm("cvt.rn.bf16x2.f32 %0, %1, %1;" : "=r"(r) : "f"(f)); return r;
}
#define M_BF 0x81C081C0u
DEVI u32 rotl(u32 x, u32 r) { u32 d; asm("shf.l.wrap.b32 %0, %1, %1, %2;" : "=r"(d) : "r"(x), "r"(r)); return d; }
__constant__ u32 c_shl[2] = {16u, 64u};
DEVI void dequant(u32 q, u32 sg, u32 sg8, u32& a0, u32& a1, u32& a2, u32& a3) {
 u32 o0 = q & M_BF;
 u32 o1 = (q * c_shl[0]) & M_BF;
 u32 o2 = rotl(q, 10) & M_BF;
 u32 o3 = ((q * c_shl[1]) & 0x80C080C0u) | (rotl(q, 14) & 0x01000100u);
 a0 = bmul2(o0, sg);
 a1 = bmul2(o1, sg8);
 a2 = bmul2(o2, sg);
 a3 = bmul2(o3, sg8);
}
DEVI uint4 okck_weight(const unsigned char* base, int row, int kk) {
 const int lane=threadIdx.x & 31;
 const unsigned char* origin=base-lane*16+row*512+kk*4608;
 const u32 address=smem_addr(origin+(lane & 7)*64+(lane >> 3)*16);
 uint4 v;
 asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
  : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "r"(address) : "memory");
 return make_uint4(v.x,v.z,v.y,v.w);
}
DEVI uint2 okck_scales(const unsigned char* base, int row) {
 constexpr int stride=OKCK_D2U_ORDER ? 4608 : 512;
 const unsigned char* p=base+row*64+(threadIdx.x & 3)*2;
 const u32 a=*reinterpret_cast<const u16*>(p);
 const u32 b=*reinterpret_cast<const u16*>(p+stride);
 const u32 c=*reinterpret_cast<const u16*>(p+2*stride);
 const u32 d=*reinterpret_cast<const u16*>(p+3*stride);
 return make_uint2(a | (b<<16),c | (d<<16));
}
template<int WORD> DEVI void native_fields(uint4 v,u32 sg,u32 sg8,
 u32& d0,u32& d1,u32& d2,u32& d3) {
 const u32 a=WORD==0?v.x:(WORD==1?v.y:(WORD==2?v.z:v.w));
 const u32 b=WORD==0?v.z:(WORD==1?v.w:(WORD==2?v.x:v.y));
 u32 o0,o1,o2,o3;
 if constexpr(WORD<2) {
  o0=(a & 0x81c081c0u);
  o1=(rotl(a,4) & 0x81c081c0u);
  o2=(b & 0x81c081c0u);
  o3=(rotl(b,4) & 0x81c081c0u);
 } else {
  o0=(rotl(b,10) & 0x81c081c0u);
  o1=(rotl(b,6) & 0x80c080c0u) | (rotl(b,14) & 0x01000100u);
  o2=(rotl(a,10) & 0x81c081c0u);
  o3=(rotl(a,6) & 0x80c080c0u) | (rotl(a,14) & 0x01000100u);
 }
 d0=bmul2(o0,sg);d1=bmul2(o1,sg8);
 d2=bmul2(o2,sg);d3=bmul2(o3,sg8);
}
#define MOE_DQO(...) dequant(__VA_ARGS__)
DEVI u64 wg_desc(u32 saddr) {
 return (u64)((saddr & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)(1024 >> 4) << 32) | ((u64)1 << 62);
}
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
#define WGMMA_ACC(R) "+f"(acc[R][0]), "+f"(acc[R][1]), "+f"(acc[R][2]), "+f"(acc[R][3])
#define WGMMA_TILE(N, REGS, INPUT, ...) \
 template <int NT> DEVI void wgmma_n##N(float (&acc)[NT][4], const u32* a, u64 desc) { \
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n" #N "k16.f32.bf16.bf16 " \
   "{" REGS "}, " INPUT ", p, 1, 1, 0; }" : __VA_ARGS__ \
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc)); }
WGMMA_TILE(8,"%0,%1,%2,%3","{%4,%5,%6,%7}, %8",WGMMA_ACC(0))
WGMMA_TILE(16,"%0,%1,%2,%3,%4,%5,%6,%7","{%8,%9,%10,%11}, %12",WGMMA_ACC(0), WGMMA_ACC(1))
WGMMA_TILE(24,"%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11","{%12,%13,%14,%15}, %16",WGMMA_ACC(0), WGMMA_ACC(1), WGMMA_ACC(2))
WGMMA_TILE(32,"%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15","{%16,%17,%18,%19}, %20",WGMMA_ACC(0), WGMMA_ACC(1), WGMMA_ACC(2), WGMMA_ACC(3))
WGMMA_TILE(40,"%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19","{%20,%21,%22,%23}, %24",WGMMA_ACC(0), WGMMA_ACC(1), WGMMA_ACC(2), WGMMA_ACC(3), WGMMA_ACC(4))
WGMMA_TILE(48,"%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23","{%24,%25,%26,%27}, %28",WGMMA_ACC(0), WGMMA_ACC(1), WGMMA_ACC(2), WGMMA_ACC(3), WGMMA_ACC(4), WGMMA_ACC(5))
WGMMA_TILE(56,"%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27","{%28,%29,%30,%31}, %32",WGMMA_ACC(0), WGMMA_ACC(1), WGMMA_ACC(2), WGMMA_ACC(3), WGMMA_ACC(4), WGMMA_ACC(5), WGMMA_ACC(6))
WGMMA_TILE(64,"%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31","{%32,%33,%34,%35}, %36",WGMMA_ACC(0), WGMMA_ACC(1), WGMMA_ACC(2), WGMMA_ACC(3), WGMMA_ACC(4), WGMMA_ACC(5), WGMMA_ACC(6), WGMMA_ACC(7))
#undef WGMMA_TILE
#undef WGMMA_ACC
template <int NT> DEVI void pin_acc(float (&acc)[2][NT][4]) {
#pragma unroll
 for (int a = 0; a < 2; ++a)
#pragma unroll
  for (int b = 0; b < NT; ++b)
#pragma unroll
   for (int c = 0; c < 4; ++c) asm volatile("" : "+f"(acc[a][b][c]) :: "memory");
}
template <int NT, int NTL, bool S6V = false, bool SPL = false>
DEVI void stage_compute_wg(float (&acc)[2][NT][4], const unsigned char* wbase, const unsigned char* sclb,
 u32 xaddr, int T) {
 uint4 qw[2][4];
#pragma unroll
 for (int kk = 0; kk < 4; ++kk) {
  qw[0][kk] = okck_weight(wbase,0,kk);
  qw[1][kk] = okck_weight(wbase,1,kk);
 }
 uint2 sv0, sv1;
 u32 s6w0 = 0, s6w1 = 0, s6w2 = 0;
 {
  sv0 = okck_scales(sclb,0);
  sv1 = okck_scales(sclb,1);
 }
 u32 R6[8];
 u32 A[2][2][4][4];
#pragma unroll
 for (int kk = 0; kk < 4; ++kk) {
  const uint4 q0 = qw[0][kk], q1 = qw[1][kk];
  constexpr bool SIM = NTL == 1;
  u32 sg0, sg80, sg1, sg81;
  {
   const u32 sw0 = kk < 2 ? sv0.x : sv0.y, sw1 = kk < 2 ? sv1.x : sv1.y;
   sg0 = (kk & 1) ? scale_of<2, SIM>(sw0) : scale_of<0, SIM>(sw0);
   sg80 = (kk & 1) ? scale_of<3, SIM>(sw0) : scale_of<1, SIM>(sw0);
   sg1 = (kk & 1) ? scale_of<2, SIM>(sw1) : scale_of<0, SIM>(sw1);
   sg81 = (kk & 1) ? scale_of<3, SIM>(sw1) : scale_of<1, SIM>(sw1);
  }
  u32 (&Ab)[2][4][4] = A[kk & 1];
  native_fields<0>(q0, sg0, sg80, Ab[0][0][0], Ab[0][0][1], Ab[0][0][2], Ab[0][0][3]);
  native_fields<1>(q0, sg0, sg80, Ab[0][1][0], Ab[0][1][1], Ab[0][1][2], Ab[0][1][3]);
  native_fields<2>(q0, sg0, sg80, Ab[0][2][0], Ab[0][2][1], Ab[0][2][2], Ab[0][2][3]);
  native_fields<3>(q0, sg0, sg80, Ab[0][3][0], Ab[0][3][1], Ab[0][3][2], Ab[0][3][3]);
  native_fields<0>(q1, sg1, sg81, Ab[1][0][0], Ab[1][0][1], Ab[1][0][2], Ab[1][0][3]);
  native_fields<1>(q1, sg1, sg81, Ab[1][1][0], Ab[1][1][1], Ab[1][1][2], Ab[1][1][3]);
  native_fields<2>(q1, sg1, sg81, Ab[1][2][0], Ab[1][2][1], Ab[1][2][2], Ab[1][2][3]);
  native_fields<3>(q1, sg1, sg81, Ab[1][3][0], Ab[1][3][1], Ab[1][3][2], Ab[1][3][3]);
  wg_fence();
  const u64 d0 = wg_desc(xaddr + kk * T * 128);
#define MOE_WGDJ (d0 + 2 * jj)
#pragma unroll
  for (int jj = 0; jj < 4; ++jj) {
#pragma unroll
   for (int r = 0; r < 2; ++r) {
    if constexpr (NTL == 1) wgmma_n8<NT>(acc[r], Ab[r][jj], MOE_WGDJ);
    else if constexpr (NTL == 2) wgmma_n16<NT>(acc[r], Ab[r][jj], MOE_WGDJ);
    else if constexpr (NTL == 3) wgmma_n24<NT>(acc[r], Ab[r][jj], MOE_WGDJ);
    else if constexpr (NTL == 4) wgmma_n32<NT>(acc[r], Ab[r][jj], MOE_WGDJ);
    else if constexpr (NTL == 5) wgmma_n40<NT>(acc[r], Ab[r][jj], MOE_WGDJ);
    else if constexpr (NTL == 6) wgmma_n48<NT>(acc[r], Ab[r][jj], MOE_WGDJ);
    else if constexpr (NTL == 7) wgmma_n56<NT>(acc[r], Ab[r][jj], MOE_WGDJ);
    else wgmma_n64<NT>(acc[r], Ab[r][jj], MOE_WGDJ);
   }
  }
  wg_commit();
  wg_wait<1>();
 }
#undef MOE_WGDJ
 wg_wait<0>();
 pin_acc<NT>(acc);
}
template <int NT, int NTL, bool S6V = false, bool ZP = false>
DEVI void stage_compute(float (&acc)[2][NT][4], float (&acc2)[2][NT][4], const unsigned char* wbase, const unsigned char* sclb,
 const unsigned char* xbase, int XP, const unsigned char* xlast = nullptr) {
 uint4 qw[2][4];
#pragma unroll
 for (int kk = 0; kk < 4; ++kk) {
  qw[0][kk] = okck_weight(wbase,0,kk);
  qw[1][kk] = okck_weight(wbase,1,kk);
 }
 uint2 sv0, sv1;
 u32 s6w0 = 0, s6w1 = 0, s6w2 = 0;
 {
  sv0 = okck_scales(sclb,0);
  sv1 = okck_scales(sclb,1);
 }
 u32 R6[8];
 uint4 bx[2][NTL][2];
#pragma unroll
 for (int nt = 0; nt < NTL; ++nt) {
  const unsigned char* xp = (ZP && nt == NTL - 1) ? xlast : xbase + nt * 8 * XP;
  bx[0][nt][0] = *reinterpret_cast<const uint4*>(xp);
  bx[0][nt][1] = *reinterpret_cast<const uint4*>(xp + 16);
 }
#pragma unroll
 for (int kk = 0; kk < 4; ++kk) {
  if (kk < 3) {
#pragma unroll
   for (int nt = 0; nt < NTL; ++nt) {
    const unsigned char* xp = ((ZP && nt == NTL - 1) ? xlast : xbase + nt * 8 * XP) + (kk + 1) * 128;
    bx[(kk + 1) & 1][nt][0] = *reinterpret_cast<const uint4*>(xp);
    bx[(kk + 1) & 1][nt][1] = *reinterpret_cast<const uint4*>(xp + 16);
   }
  }
  const uint4 q0 = qw[0][kk], q1 = qw[1][kk];
  constexpr bool SIM = NTL == 1;
  u32 sg0, sg80, sg1, sg81;
  {
   const u32 sw0 = kk < 2 ? sv0.x : sv0.y, sw1 = kk < 2 ? sv1.x : sv1.y;
   sg0 = (kk & 1) ? scale_of<2, SIM>(sw0) : scale_of<0, SIM>(sw0);
   sg80 = (kk & 1) ? scale_of<3, SIM>(sw0) : scale_of<1, SIM>(sw0);
   sg1 = (kk & 1) ? scale_of<2, SIM>(sw1) : scale_of<0, SIM>(sw1);
   sg81 = (kk & 1) ? scale_of<3, SIM>(sw1) : scale_of<1, SIM>(sw1);
  }
  u32 A[2][4][4];
#define MOE_DQB(...) dequant(__VA_ARGS__)
  native_fields<0>(q0, sg0, sg80, A[0][0][0], A[0][0][1], A[0][0][2], A[0][0][3]);
  native_fields<1>(q0, sg0, sg80, A[0][1][0], A[0][1][1], A[0][1][2], A[0][1][3]);
  native_fields<2>(q0, sg0, sg80, A[0][2][0], A[0][2][1], A[0][2][2], A[0][2][3]);
  native_fields<3>(q0, sg0, sg80, A[0][3][0], A[0][3][1], A[0][3][2], A[0][3][3]);
  native_fields<0>(q1, sg1, sg81, A[1][0][0], A[1][0][1], A[1][0][2], A[1][0][3]);
  native_fields<1>(q1, sg1, sg81, A[1][1][0], A[1][1][1], A[1][1][2], A[1][1][3]);
  native_fields<2>(q1, sg1, sg81, A[1][2][0], A[1][2][1], A[1][2][2], A[1][2][3]);
  native_fields<3>(q1, sg1, sg81, A[1][3][0], A[1][3][1], A[1][3][2], A[1][3][3]);
#pragma unroll
  for (int nt = 0; nt < NTL; ++nt) {
   const uint4 b0 = bx[kk & 1][nt][0], b1 = bx[kk & 1][nt][1];
   const u32 B[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
   for (int jj = 0; jj < 4; ++jj)
#pragma unroll
    for (int r = 0; r < 2; ++r)
     mma16816(acc[r][nt], A[r][jj][0], A[r][jj][1], A[r][jj][2], A[r][jj][3], B[2 * jj], B[2 * jj + 1]);
  }
 }
}
template <int NTL> struct DsCarry { u32 A[2][4][4]; uint4 b[NTL][2]; };
#define MOE_DS41 0
#define MOE_DS42 0
#define MOE_DS81 0
#define MOE_DS82 0
#define MOE_DS42M1 0
#define MOE_DS41M1 0
__host__ __device__ constexpr int ds_code(int rw, int kw, int nt, int k, int mw) {
 return (rw != 8 || kw != 1) ? 0 : (mw == 1 ? (nt == 4 ? (k == 1 ? MOE_DS41M1 : (k == 2 ? MOE_DS42M1 : 0)) : 0)
  : (nt == 4 ? (k == 1 ? MOE_DS41 : (k == 2 ? MOE_DS42 : 0)) : (nt == 8 ? (k == 1 ? MOE_DS81 : (k == 2 ? MOE_DS82 : 0)) : 0)));
}
__host__ __device__ constexpr int ds_def(int c) { return c >= 100000000 ? c % 10 : 0; }
DEVI void decode_item2(int item, int ntiles, int tsplit, int NRB1, int NRB2, int KS2, int KSX,
 int& phase, int& tile, int& rb, int& ks, int& kss) {
 const int n1 = ntiles * NRB1;
 if (item < n1) { phase = 1; tile = item / NRB1; rb = item - tile * NRB1; ks = 0; kss = 1; return; }
 phase = 2;
 int j = item - n1;
 const int na = tsplit * NRB2 * KS2;
 if (j < na) { kss = KS2; tile = j / (NRB2 * KS2); j -= tile * NRB2 * KS2; rb = j / KS2; ks = j - rb * KS2; }
 else { kss = KSX; j -= na; const int t2 = j / (NRB2 * KSX); j -= t2 * NRB2 * KSX; tile = tsplit + t2; rb = j / KSX; ks = j - rb * KSX; }
}
DEVI int4 okck_ids4(const int* p, size_t index) {
 if constexpr (OKCK_IDS64) {
  const long long* q = reinterpret_cast<const long long*>(p) + 4 * index;
  return make_int4((int)q[0], (int)q[1], (int)q[2], (int)q[3]);
 } else return reinterpret_cast<const int4*>(p)[index];
}
struct Params {
 const u16* x; const int* ids; const float* topk_w; int M; int local_start;
 const u32* w13; const unsigned char* s13; const float* gs13;
 const u32* w2; const unsigned char* s2; const float* gs2; const float* nw1;
 u16* inter; float* ypart; u16* out; int* ctr; int pmax;
 u16* xs;
 float* ssq;
 const unsigned char* tmap;
 u16* yh;
 const unsigned char* wc13; const unsigned char* wc2;
 const unsigned char* wc13h; const unsigned char* wc2h;
 const u32* w13h; const u32* w2h;
 const unsigned char* wb13; const unsigned char* wb2;
 float eps;
};
DEVI void st_bf4(u16* p, float4 v) {
 const u32 lo = (u32)f2bf(v.x) | ((u32)f2bf(v.y) << 16), hi = (u32)f2bf(v.z) | ((u32)f2bf(v.w) << 16);
 *reinterpret_cast<uint2*>(p) = make_uint2(lo, hi);
}
DEVI float4 ld_bf4(const u16* p) {
 const uint2 u = __ldcg(reinterpret_cast<const uint2*>(p));
 return make_float4(u2f(u.x << 16), u2f(u.x & 0xFFFF0000u), u2f(u.y << 16), u2f(u.y & 0xFFFF0000u));
}
#define MOE_CREG 216
#define MOE_STR2(x) #x
#define MOE_STR(x) MOE_STR2(x)
#define MOE_WGMIN 3
#define MOE_XB0V false
template <int RW, int NT, int KS2, int NS, int MW>
__device__ __forceinline__ void moe_body(const Params& P) {
 constexpr int KW = 8 / RW;
 constexpr bool WG4 = true;
#define MOE_WARM_ALL 0
 constexpr bool WARM = NT >= MOE_GATHER_MIN0 || MOE_WARM_ALL;
 constexpr bool DEPI = KW == 1 && NT <= 2;
 constexpr bool WSC = false;
 constexpr bool AEPI = NT==8;
 constexpr bool ITK = AEPI;
#define MOE_GATHER_MIN 4
 constexpr bool XW = false;
 constexpr int RB = 32 * RW;
 constexpr int RGS = RB / 16;
 constexpr int KST = 256 * KW;
 constexpr int T = 8 * NT;
 constexpr int XP = KST * 2 + 16;
 constexpr int WB = RGS * 2048 * KW;
#define MOE_WGMIN4 3
 constexpr int WGMIN = (KW == 1 && NT >= 8) ? MOE_WGMIN : ((KW == 1 && NT == 4 && WG4) ? MOE_WGMIN4 : 99);
 constexpr bool HASWG = WGMIN < 99;
 constexpr bool WGSPL = false;
 constexpr bool S6 = false;
 static_assert(!OKCK_NATIVE_SF || !S6,"Native scales are full E4M3");
 constexpr int SRG = S6 ? 192 : 256;
 constexpr int SB = RGS * SRG * KW;
 constexpr bool ZPV = false;
 static_assert(!HASWG || (WGMIN >= 2 && WGMIN <= 5), "token groups 5..8 need wgmma");
 constexpr int XB = HASWG ? (T * XP > T * 512 ? T * XP : T * 512) : T * XP;
 constexpr int STAGE = HASWG ? (WB + SB + XB + 1023) / 1024 * 1024 : (WB + SB + XB + 127) / 128 * 128;
 constexpr bool ITX = ITK && MOE_IT_XSV && !MOE_XB0V && MW <= 8 && HASWG && WGMIN == 3;
 constexpr int ITXOFF = WB + SB + 16 * XP;
 static_assert(!ITX || (ITXOFF % 128 == 0 && ITXOFF + 16 * (RB + 4) * 4 <= STAGE), "MOE_IT_XS: the staging past row 16 must fit");
 static_assert(!IT2X || (IT2XOFF % 128 == 0 && IT2XOFF + 8 * (RB + 4) * 4 <= STAGE), "MOE_IT2_XS: the staging past row 8 must fit");
 constexpr int NRB1 = 8192 / RB, NRB2 = 4096 / RB;
 constexpr int ST1 = 16 / KW;
 constexpr int ST2 = 16 / (KW * KS2);
 constexpr int MAXP = MW * 32 * 8;
 constexpr int MAXT = 32 + MAXP / T;
 static_assert(ST2 >= 1, "k split");
#define MOE_WP32_DEPN (512 / RB)
 constexpr int KSXK2C = KW != 2 ? 0 : (NT == 1 ? MOE_E2_KSXNT1 : MOE_E2_KSXNT2);
 constexpr int KSX = KW == 1 ? (NT >= 8 ? MOE_KSX8 : (NT <= 2 ? MOE_KSX2 : MOE_KSX1)) : (KSXK2C > KS2 ? KSXK2C : KS2);
 constexpr int KSM = KSX > KS2 ? KSX : KS2;
#define MOE_WZ_KSXR 31
#define MOE_KSXP (((MOE_WZ_KSXR) & 1) ? KSX : KS2)
#define MOE_KSXC (((MOE_WZ_KSXR) >> 1) & 1 ? KSX : KS2)
#define MOE_KSXM (((MOE_WZ_KSXR) >> 3) & 1 ? KSX : KS2)
 constexpr bool TILEDONE = KW <= 2;
 constexpr bool HSPLC = false;
 constexpr bool HSPLP = HSPLC;
 constexpr bool HSPLW = HSPLC;
#define MOE_SSQ_NT 1
 constexpr bool SSQ = (NT <= MOE_SSQ_NT || (KW == 2 && NT <= 2)) && KS2 == 1 && KSX == 1;
 constexpr bool WBLKC = false;
 constexpr bool SEPIC = false;
#undef NBC
#define NBC (AEPI && KW == 1 && !XW && !SEPIC && !DEPI && !MOE_XB0V && NS <= 4 && !(NT == 4 && MW == 1))
#undef LEANC
#define LEANC (AEPI && KW == 1 && NT >= MOE_GATHER_MIN && !XW && !HSPLP && !MOE_XB0V && !(NT == 4 && MW == 1 && !MOE_WPN_L3MV))
#undef LEAN3C
#define LEAN3C (LEANC && WSC && (NBC || (MOE_WPN_L3MV && NT == 4 && MW == 1)))
#define MOE_L2_CLMW 4
#define MOE_L2_CLMIN 8
#undef MOE_L2_CLDV
#define MOE_L2_CLDV (KW == 1 && NT >= 4 && MW >= MOE_L2_CLMW && LEAN3C && !MOE_PNEXT && MOE_PD == 0)
 constexpr int NSIG = 4;
 static_assert(!AEPI || NS<NSIG,"AQ signal ring must exceed the stage window");
 extern __shared__ __align__(128) unsigned char smem[];
 static_assert(NS <= 5, "the header holds at most 5 ring stages");
 static_assert(NS <= 4 || !AEPI, "5 ring stages: no asynchronous-epilogue queue in the header");
 constexpr bool H5 = NS == 5;
 u64* bars = reinterpret_cast<u64*>(smem);
 u64* epi = reinterpret_cast<u64*>(smem + (H5 ? 80 : 64));
 u64* sfree = reinterpret_cast<u64*>(smem + (H5 ? 112 : 96));
 StageInfo* info = reinterpret_cast<StageInfo*>(smem + (H5 ? 144 : 128));
 int2* sinfo = reinterpret_cast<int2*>(smem + (H5 ? 384 : 320));
 int* scal = reinterpret_cast<int*>(smem + (H5 ? 416 : 352));
 int* ftile = reinterpret_cast<int*>(smem + (H5 ? 480 : 416));
 int* off = reinterpret_cast<int*>(smem + (H5 ? 608 : 544));
 u64* rdy = reinterpret_cast<u64*>(smem + (H5 ? 736 : 672));
 u64* rtd = reinterpret_cast<u64*>(smem + (H5 ? 744 : 688));
 u64* plr = reinterpret_cast<u64*>(smem + (H5 ? 760 : 752));
 u64* eis = reinterpret_cast<u64*>(smem + (H5 ? 752 : 696));
 float* gsm = reinterpret_cast<float*>(smem + 768);
 u64* aq_full = reinterpret_cast<u64*>(smem + 704);
 int* aq_slot = reinterpret_cast<int*>(smem + 736);
 u64* xq = aq_full;
 u32* bm = reinterpret_cast<u32*>(smem + 1024);
 int* wpre = reinterpret_cast<int*>(bm + 32 * MW);
 int4* tiles = reinterpret_cast<int4*>(wpre + 32 * MW);
 u16* pair_tok = reinterpret_cast<u16*>(tiles + MAXT);
 signed char* lid = reinterpret_cast<signed char*>(pair_tok + MAXP);
 constexpr int ROUTE_BYTES = (32 * MW * 8 + MAXT * 16 + MAXP * 3 + 127) / 128 * 128;
 constexpr int RPAD = (KW - 1) * RW * 1024 * NT;
 unsigned char* stages = smem + (1024 + ROUTE_BYTES + (2 * RPAD + 127) / 128 * 128 + 1023) / 1024 * 1024;
 const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
 const int M = P.M;
 unsigned char* zbase = stages + NS * STAGE;
 constexpr bool EARLY = NT == 1 && KW == 4 && MW == 1;
 constexpr bool PARV = !EARLY;
#define MOE_PAR_OFF 65536
 constexpr int PAR_OFF = MOE_PAR_OFF, PAR_WORD = MOE_PAR_OFF + 16384;
 int par_r = 0;
 if (PARV && tid == 0) par_r = __ldcg(P.ctr + PAR_WORD);
 int* CB = P.ctr;
 int4 hv0 = make_int4(0, 0, 0, 0), hv1 = hv0;
 {
  const int t = (SUEPV && warp == 8) ? lane : warp * 32 + lane;
  if (t < M && (warp < 8 || !EARLY || (SUEPV && warp == 8))) { hv0 = okck_ids4(P.ids, t * 2); hv1 = okck_ids4(P.ids, t * 2 + 1); }
 }
 const float hgs = tid < 64 ? (tid < 32 ? P.gs13[tid] : P.gs2[tid - 32]) * (FT_GSDV ? 1.f : 256.f) : 0.f;
 for (int i = tid; i < 32 * MW; i += blockDim.x) bm[i] = 0u;
 if (tid == 0) {
  for (int s = 0; s < NS; ++s) {
   mbar_init(smem_addr(&bars[s]), 1);
   mbar_init(smem_addr(&bars[NS + s]), 8);
  }
  for (int s = 0; s < NSIG; ++s) {
   mbar_init(smem_addr(&epi[s]), 8);
   mbar_init(smem_addr(&sfree[s]), 1);
  }
  if constexpr(AEPI) for(int s=0;s<NS;++s) mbar_init(smem_addr(&aq_full[s]),8);
  mbar_init(smem_addr(rdy), 1);
  mbar_init(smem_addr(rtd), 1);
  mbar_init(smem_addr(eis), 1);
  mbar_init(smem_addr(plr), 1);
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
 }
 __syncthreads();
 {
  for (int t0 = warp * 32; t0 < MW * 32; t0 += (EARLY ? 8 : 12) * 32) {
   const int t = t0 + lane;
   u32 em = 0;
   if (t < M) {
    int4 v0 = hv0, v1 = hv1;
    if (t0 != warp * 32) { v0 = okck_ids4(P.ids, t * 2); v1 = okck_ids4(P.ids, t * 2 + 1); }
    const int ev[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
     const int e = ev[j] - P.local_start;
     const bool loc = (unsigned)e < 32u;
     lid[t * 8 + j] = loc ? (signed char)e : (signed char)-1;
     em |= loc ? 1u << e : 0u;
    }
   }
   u32 mine = 0;
#pragma unroll
   for (int e = 0; e < 32; ++e) {
    const u32 b = __ballot_sync(0xffffffffu, (em >> e) & 1u);
    if (lane == e) mine = b;
   }
   bm[lane * MW + (t0 >> 5)] = mine;
  }
  if (tid < 64) gsm[tid] = FT_GSDV ? hgs * 256.f : hgs;
  if (PARV && tid == 0) scal[14] = par_r;
  __syncthreads();
  {
   const int par = scal[14];
   CB = P.ctr + par * PAR_OFF;
   int* OB = P.ctr + (1 - par) * PAR_OFF;
   for (int i = blockIdx.x * (EARLY ? 256 : (int)blockDim.x) + tid; i < 8192 + 256; i += (int)gridDim.x * (EARLY ? 256 : (int)blockDim.x)) OB[i] = 0;
   if (!FT_PARV && (EARLY ? tid == 32 : (warp == 9 && lane == 0))) {
    if (atomicAdd(CB + 6, 1) == (int)gridDim.x - 1) atomicExch(P.ctr + PAR_WORD, 1 - par);
   }
  }
  if (warp == 0) {
   int c = 0;
   for (int w = 0; w < MW; ++w) {
    wpre[lane * MW + w] = c;
    c += __popc(bm[lane * MW + w]);
   }
   const int nt = (c + T - 1) / T;
   int rank = lane;
   if constexpr (NT > 1 && !EARLY) {
    rank = 0;
    for (int j = 0; j < 32; ++j) {
     const int cj = __shfl_sync(0xffffffffu, c, j);
     rank += (cj > c) || (cj == c && j < lane);
    }
#define MOE_WPMIX_K 5
#define MOE_WPMIX_NT 8
#define MOE_WPMIX_MW 8
    if constexpr (NT >= MOE_WPMIX_NT && MW <= MOE_WPMIX_MW) {
     const int nz = __popc(__ballot_sync(0xffffffffu, c > 0));
     {
      const int m = nz - min((int)(MOE_WPMIX_K), nz);
      if (rank < m) rank = rank < (m + 1) / 2 ? 2 * rank : 2 * (m - 1 - rank) + 1;
     }
    }
   }
   int2* rk = reinterpret_cast<int2*>(tiles);
   rk[rank] = make_int2(c, nt);
   __syncwarp();
   const int2 mine = rk[lane];
   int sc = mine.x, st = mine.y;
#pragma unroll
   for (int d = 1; d < 32; d <<= 1) {
    const int a = __shfl_up_sync(0xffffffffu, sc, d), b = __shfl_up_sync(0xffffffffu, st, d);
    if (lane >= d) { sc += a; st += b; }
   }
   __syncwarp();
   rk[lane] = make_int2(sc - mine.x, st - mine.y);
   __syncwarp();
   const int2 ex = rk[rank];
   const int o = ex.x, to = ex.y;
   __syncwarp();
   ftile[lane] = to;
   off[lane] = o;
   for (int k = 0; k < nt; ++k) tiles[to + k] = make_int4(lane, o + k * T, min(T, c - k * T), 0);
   int tot_t = nt, tot_p = c;
   for (int s = 16; s > 0; s >>= 1) {
    tot_t += __shfl_xor_sync(0xffffffffu, tot_t, s);
    tot_p += __shfl_xor_sync(0xffffffffu, tot_p, s);
   }
   __syncwarp();
   if (lane == 0) {
    const int nspl = KSX > KS2 ? min(tot_t, (int)ceilf((NT >= 8 ? MOE_SPLW8 : MOE_SPLW) * gridDim.x / (NRB2 * KS2))) : 0;
    const int tsplit = tot_t - nspl;
    scal[0] = tot_t;
    scal[1] = NRB1 * tot_t;
    scal[2] = NRB1 * tot_t + NRB2 * KS2 * tsplit + NRB2 * KSX * nspl;
    scal[3] = tot_p;
    scal[4] = tsplit;
    scal[5] = nspl > 0 ? tiles[tsplit].y : tot_p;
   }
  }
  __syncthreads();
  if (tid == 0) mbar_arrive(smem_addr(rtd));
 }
 constexpr bool GATHER = NT >= MOE_GATHER_MIN;
#define MOE_KSMC KSM
 if (warp < 8) {
  for (int i = tid; i < M * 8; i += 256) {
   const int e = lid[i];
   if (e >= 0) {
    const int t = i >> 3;
    const u32 word = bm[e * MW + (t >> 5)];
    const int p = off[e] + wpre[e * MW + (t >> 5)] + __popc(word & ((1u << (t & 31)) - 1u));
    pair_tok[p] = (u16)t;
   }
  }
  consumer_sync();
  if constexpr (GATHER) {
   const int np_all = scal[3];
   const int pb = np_all * (int)blockIdx.x / (int)gridDim.x;
   const int pe = np_all * ((int)blockIdx.x + 1) / (int)gridDim.x;
   int tile = 0;
   for (int pg = pb; pg < pe; pg += 4) {
    uint4 val[4][2];
    int tl[4], ri[4];
    bool wg[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
     const int p = pg + r;
     tl[r] = 0; ri[r] = 0; wg[r] = false;
     if (p < pe) {
      while (tile + 1 < scal[0] && tiles[tile + 1].y <= p) ++tile;
      tl[r] = tile; ri[r] = p - tiles[tile].y;
      wg[r] = HASWG && (tiles[tile].z + 7) / 8 >= WGMIN;
      const u16* srow = P.x + (size_t)pair_tok[p] * 4096;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
       const int ch = tid + 256 * h;
       if (wg[r]) {
        const int c64 = ch >> 3, pc = ch & 7, lc = pc ^ (ri[r] & 7);
        u32 v[4];
#pragma unroll
        for (int e2 = 0; e2 < 4; ++e2) {
         const int qp = lc * 8 + e2 * 2;
         const int jj = qp >> 4, pp = qp & 15;
         const int k = c64 * 64 + 16 * ((pp & 7) >> 1) + 4 * jj + ((pp >> 3) << 1);
         v[e2] = __ldg(reinterpret_cast<const unsigned int*>(srow + k));
        }
        val[r][h] = make_uint4(v[0], v[1], v[2], v[3]);
       } else {
        val[r][h] = __ldg(reinterpret_cast<const uint4*>(srow) + ch);
       }
      }
     }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
     if (pg + r < pe) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
       const int ch = tid + 256 * h;
       if (wg[r]) {
        const int c64 = ch >> 3, pc = ch & 7;
        u16* dtile = P.xs + (size_t)tl[r] * (16 / KW) * T * XP / 2;
        uint4 vv = val[r][h];
        *reinterpret_cast<uint4*>(dtile + ((size_t)c64 * T + ri[r]) * 64 + pc * 8) = vv;
       } else {
        unsigned char* dst = reinterpret_cast<unsigned char*>(P.xs) + ((size_t)tl[r] * (16 / KW) * T + ri[r]) * XP;
        const int st = ch / (KST / 8), w = ch - st * (KST / 8);
        uint4 vv = val[r][h];
        *reinterpret_cast<uint4*>(dst + (size_t)st * T * XP + w * 16) = vv;
       }
      }
     }
    }
   }
   consumer_sync();
   if (tid == 0) red_release_add(CB + 3, 1);
  }
  if (tid == 0) mbar_arrive(smem_addr(rdy));
 }
 int ntiles = 0, n1 = 0, total = 0, tsplit = 0, psplit = 0;
 { ntiles = scal[0]; n1 = scal[1]; total = scal[2]; tsplit = scal[4]; psplit = scal[5]; }
 int* head = CB;
 int* done2 = CB + 1;
 int* cnt1 = CB + 8;
 int* cnt2 = CB + 8192;
 auto epi_stores = [&](const StageInfo& f,const float* stg,int et,int nthr) {
  constexpr int SP=RB+4;const int ntl=(f.n+7)>>3;
  const int nn = f.n;
  if (f.phase == 1) {
   const float gsc = gsm[f.e];
   auto swiglu2 = [&](int tok, int row) -> u32 {
    float g0 = 0.f, g1 = 0.f, u0 = 0.f, u1 = 0.f;
#pragma unroll
    for (int k2 = 0; k2 < KW; ++k2) {
     const float* r = stg + (k2 * T + tok) * SP + row;
     const float2 gv = *reinterpret_cast<const float2*>(r), uv = *reinterpret_cast<const float2*>(r + 8);
     g0 += gv.x; g1 += gv.y; u0 += uv.x; u1 += uv.y;
    }
    g0 *= gsc; g1 *= gsc; u0 *= gsc; u1 *= gsc;
    return (u32)f2bf(__fdividef(g0, 1.f + __expf(-g0)) * u0) | ((u32)f2bf(__fdividef(g1, 1.f + __expf(-g1)) * u1) << 16);
   };
   if (HASWG && ntl >= WGMIN) {
    u16* dt = P.inter + (size_t)f.tile * (16 / KW) * T * XP / 2;
    const int nr = ZPV ? (nn + 7) & ~7 : nn;
    for (int o = et; o < nr * (RB / 16); o += nthr) {
     const int pc = o & 7, rest = o >> 3;
     const int c64l = rest / nr, tok = rest - c64l * nr;
     const int lc = pc ^ (tok & 7);
     u32 h[4] = {0u, 0u, 0u, 0u};
     {
#pragma unroll
      for (int e2 = 0; e2 < 4; ++e2) {
       const int il = 64 * c64l + 16 * e2 + 4 * (lc >> 1) + 2 * (lc & 1);
       h[e2] = swiglu2(tok, 16 * (il >> 3) + (il & 7));
      }
     }
     const int c64g = (RB / 128) * f.rb + c64l;
     *reinterpret_cast<uint4*>(dt + ((size_t)c64g * T + tok) * 64 + pc * 8) = make_uint4(h[0], h[1], h[2], h[3]);
    }
   } else {
    for (int o = et; o < nn * (RB / 16); o += nthr) {
     const int tok = o / (RB / 16), j8 = o - tok * (RB / 16);
     u32 h[4];
#pragma unroll
     for (int q = 0; q < 4; ++q) h[q] = swiglu2(tok, 16 * j8 + 2 * q);
     const int ig = (RB / 2) * f.rb + 8 * j8;
     *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(P.inter) +
      (((size_t)f.tile * (16 / KW) + ig / KST) * T + tok) * XP + (ig % KST) * 2) = make_uint4(h[0], h[1], h[2], h[3]);
    }
   }
  } else {
   const float gsc = gsm[32 + f.e];
   float* yb = P.ypart + (size_t)f.ks * P.pmax * 4096 + (size_t)f.p0 * 4096 + f.rb * RB;
   {
    const bool full_k = (f.tile >= tsplit ? KSX : KS2) == 1;
    for (int o = et; o < nn * (RB / 4); o += nthr) {
     const int tok = o / (RB / 4), r4 = o - tok * (RB / 4);
     float4 v = *reinterpret_cast<const float4*>(stg + tok * SP + 4 * r4);
#pragma unroll
     for (int k2 = 1; k2 < KW; ++k2) {
      const float4 w = *reinterpret_cast<const float4*>(stg + (k2 * T + tok) * SP + 4 * r4);
      v.x += w.x; v.y += w.y; v.z += w.z; v.w += w.w;
     }
     v.x *= gsc; v.y *= gsc; v.z *= gsc; v.w *= gsc;
     if (full_k) st_bf4(P.yh + (size_t)(f.p0 + tok) * 4096 + f.rb * RB + 4 * r4, v);
     else *reinterpret_cast<float4*>(yb + (size_t)tok * 4096 + 4 * r4) = v;
    }
   }
  }
 };
 if (warp >= 8) {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 " MOE_STR(MOE_PREG) ";" ::: "memory");
  {
   constexpr int L9B = RW == 2 ? 16 : (RW == 4 ? (NT == 1 ? 1 : 2) : (NT == 4 ? 4 : 8));
   if ((MOE_LATE9_CFG & L9B) && warp >= 9) { const u32 t0 = gtimer(); while ((int)(gtimer() - t0) < (MOE_LATE9)) {} }
  }
  if (warp >= 10) {
   if constexpr(AEPI) {
    const int et=tid-320;
    for(int q=0;;++q) {
     mbar_sleep(smem_addr(&aq_full[q%NS]),(q/NS)&1);
     const int sl=aq_slot[q%NS],j=q%NSIG;
     StageInfo f;
     if(sl>=0) {
      f=info[sl];
      const int shift=ITX && f.n<=16 ? ITXOFF : 0;
      epi_stores(f,reinterpret_cast<const float*>(stages+sl*STAGE+shift),et,64);
      __syncwarp();
      if(lane==0) mbar_arrive4(smem_addr(&bars[NS+sl]));
     }
     if(et==0) {
      mbar_sleep(smem_addr(&sfree[j]),((q/NSIG)&1)^1);
      sinfo[j]=sl<0 ? make_int2(-1,0) : make_int2(f.phase,f.phase==1 ? f.tile*16+f.rb*RB/512 : f.tile);
     }
     __syncwarp();
     if(lane==0) mbar_arrive4(smem_addr(&epi[j]));
     if(sl<0) break;
    }
   }
   return;
  }
  if (warp == 8) {
   const u64 pol_w = policy_evict_first();
   const u64 pol_x = policy_evict_last();
   const u32 stage0 = smem_addr(stages), bars0 = smem_addr(bars);
   int it = 0;
   int item = 0;
   bool gathered = false, routed = false;
   item = blockIdx.x;
   int early = 0;
#define MOE_PD 0
   if constexpr (WARM) {
    if (item < total && early == 0) {
     int ph2, tl2, rb2, ks2, kss2;
     decode_item2(item, ntiles, tsplit, NRB1, NRB2, KS2, MOE_KSXP, ph2, tl2, rb2, ks2, kss2);
     if (lane == 0) {
      int4* fi = reinterpret_cast<int4*>(&info[0]);
      fi[0] = make_int4(-2, 1, tl2, 0);
      fi[1] = make_int4(0, 0, 1, tiles[tl2].z);
      fi[2] = make_int4(0, 0, 0, 0);
      mbar_arrive(smem_addr(&bars[0]));
     }
     __syncwarp();
     it = 1;
    }
   }
#define MOE_PNEXT 0
   int pn_item = -1, pn_pack = 0;
   for (;;) {
    if (item >= total) {
     const int s = it % NS;
     const u32 ph = (it / NS) & 1;
     if (lane == 0) {
      mbar_sleep(smem_addr(&bars[NS + s]), ph ^ 1);
      info[s].item = -1;
      mbar_arrive(smem_addr(&bars[s]));
     }
     break;
    }
    int next;
    {
     if constexpr (KW == 2) {
      asm volatile("{ .reg .pred p; setp.eq.u32 p, %1, 0; @p atom.global.inc.u32 %0, [%2], 0x7fffffff; }"
       : "=r"(next) : "r"(lane), "l"(head) : "memory");
     } else
      asm volatile("{ .reg .pred p; setp.eq.u32 p, %1, 0; @p atom.global.add.u32 %0, [%2], 1; }"
       : "=r"(next) : "r"(lane), "l"(head) : "memory");
    }
    int phase, tile, rb, ks, kss;
    int hh = 0;
    {
     decode_item2(item, ntiles, tsplit, NRB1, NRB2, KS2, MOE_KSXP, phase, tile, rb, ks, kss);
    }
    const int nst = phase == 1 ? ST1 : (HSPLP && hh ? 4 : (kss == MOE_KSXP ? 16 / (KW * MOE_KSXP) : 16 / (KW * KS2)));
    int ccl = MOE_L2_CLDV && nst >= MOE_L2_CLMIN ? nst - 1 - (MOE_L2_CLD) : 0;
    const int4 tl = tiles[tile];
    const int e = tl.x, p0 = tl.y, n = tl.z;
    const int kc_item = phase == 1 ? 0 : ks * (kss == MOE_KSXP ? 16 / MOE_KSXP : 16 / KS2);
    const u16* xrow0 = nullptr;
    const u16* xrow1 = nullptr;
    int nnrg = 0, nrbo = 0, nkc = 0, nns = 0;
    u32 rmask = 0;
#undef LX0
    ;
    ;
    for (int st = 0; st < nst; ++st, ++it) {
     const int s = it % NS;
     const u32 ph = (it / NS) & 1;
     unsigned char* sbase = stages + s * STAGE;
     const u32 full = bars0 + s * 8;
     const int kc0 = kc_item + st * (HSPLP && hh ? 4 : KW);
     if (lane == 0) {
      mbar_sleep(smem_addr(&bars[NS + s]), ph ^ 1);
      {
       int4* fi = reinterpret_cast<int4*>(&info[s]);
       fi[0] = make_int4(item, phase, tile, rb);
       fi[1] = make_int4(ks, st, st == nst - 1, n);
       fi[2] = make_int4(p0, e, hh, 0);
      }
      const bool wgt = HASWG && (n + 7) / 8 >= WGMIN;
      mbar_arrive_tx(full, WB + SB + (wgt ? 4 * ((n + 7) & ~7) * 128 : (phase == 2 || GATHER ? n * XP * (HSPLP && hh ? 2 : 1) : n * KST * 2)));
     }
     __syncwarp();
     {
      {
       if (lane < RB/128) {
        const unsigned char* bank=reinterpret_cast<const unsigned char*>(phase==1 ? P.w13 : P.w2);
        const int ntotal=phase==1 ? 64 : 32;
        const size_t index=((size_t)e*ntotal+rb*(RB/128)+lane)*64+kc0*4;
        bulk_g2s(stage0+s*STAGE+lane*KW*4*4608,bank+index*4608,KW*4*4608,full,pol_w);
       }
      }
     }
     if (phase == 2) {
      u32 need = ((1u << (HSPLP && hh ? 4 : KW)) - 1u) << kc0;
      if ((rmask & need) != need) {
       const bool ok = lane < 16 && ld_acquire(&cnt1[tile * 16 + lane]) >= MOE_WP32_DEPN;
       rmask = __ballot_sync(0xffffffffu, ok);
       if (lane == 0) asm volatile("fence.proxy.async.global;" ::: "memory");
      }
      if (lane == 0 && (rmask & need) != need) {
       for (int kw = 0; kw < (HSPLP && hh ? 4 : KW); ++kw)
        while (ld_acquire(&cnt1[tile * 16 + kc0 + kw]) < MOE_WP32_DEPN) {}
       asm volatile("fence.proxy.async.global;" ::: "memory");
      }
      __syncwarp();
     }
     if (phase == 2 || GATHER) {
      bool xdef = false;
      if (phase == 1 && !gathered) {
       if (lane == 0) {
        while (ld_acquire(CB + 3) < (int)gridDim.x) {}
        asm volatile("fence.proxy.async.global;" ::: "memory");
       }
       __syncwarp();
       gathered = true;
      }
      const unsigned char* xreg = reinterpret_cast<const unsigned char*>(phase == 2 ? P.inter : P.xs) +
       (size_t)tile * (16 / KW) * T * XP;
      if (xdef) {
      } else if (HASWG && (n + 7) / 8 >= WGMIN) {
       if (lane < 4)
        bulk_g2s(smem_addr(sbase + WB + SB + lane * T * 128), xreg + ((size_t)(kc0 * 4 + lane) * T) * 128,
         ((n + 7) & ~7) * 128, full, pol_x);
      } else if (lane == 0) {
       bulk_g2s(smem_addr(sbase + WB + SB), xreg + (size_t)(kc0 / KW) * T * XP, n * XP, full, pol_x);
      }
     } else {
      if (st == 0 || (early > 0 && it == early)) {
       if (!routed) {
        if (lane == 0) mbar_sleep(smem_addr(rdy), 0);
        __syncwarp();
        routed = true;
       }
       if (lane < n) xrow0 = P.x + (size_t)pair_tok[p0 + lane] * 4096;
       if (lane + 32 < n) xrow1 = P.x + (size_t)pair_tok[p0 + lane + 32] * 4096;
      }
      if (xrow0) bulk_g2s(smem_addr(sbase + WB + SB + lane * XP), xrow0 + kc0 * 256, KST * 2, full, pol_x);
      if (xrow1) bulk_g2s(smem_addr(sbase + WB + SB + (lane + 32) * XP), xrow1 + kc0 * 256, KST * 2, full, pol_x);
     }
    }
    item = MOE_PNEXT ? pn_item : (int)gridDim.x + __shfl_sync(0xffffffffu, next, 0);
   }
   return;
  }
  if (warp == 9) {
   if constexpr (FT_PARV) {
    if (lane == 0) { if (atomicAdd(CB + 6, 1) == (int)gridDim.x - 1) atomicExch(P.ctr + PAR_WORD, 1 - scal[14]); ; }
   }
   if (lane == 0) {
    for (int q = 0;; ++q) {
     const int j = q % NSIG;
     mbar_sleep_h<MOE_WPS_SSUS>(smem_addr(&epi[j]), (q / NSIG) & 1);
     const int2 si = sinfo[j];
     mbar_arrive(smem_addr(&sfree[j]));
     if (si.x < 0) break;
     red_release_add(si.x == 1 ? &cnt1[si.y] : (TILEDONE ? &cnt2[si.y] : done2), HSPLW && TILEDONE && si.x >= 2 ? (si.x == 3 ? 1 : 2) : 1);
    }
   }
   return;
  }
  return;
 }
 asm volatile("setmaxnreg.inc.sync.aligned.u32 " MOE_STR(MOE_CREG) ";" ::: "memory");
 const int kw = warp % KW, rw = warp / KW;
 int q_item = 0, q_epi = 0;
 auto post_signal = [&](int phase, int tile, int rb) {
  const int j = q_item % NSIG;
  if (warp == 0 && lane == 0) {
   mbar_wait(smem_addr(&sfree[j]), ((q_item / NSIG) & 1) ^ 1);
   sinfo[j] = make_int2(phase, phase == 1 ? tile * 16 + rb * RB / 512 : tile);
  }
  __syncwarp();
  if (lane == 0) mbar_arrive(smem_addr(&epi[j]));
  ++q_item;
 };
 const int g = lane >> 2, tig = lane & 3;
#define MOE_WOFF (OKCK_D2U_ORDER ? ((rw * 2 / 8) * KW * 4 + kw * 4) * 4608 + (rw * 2 % 8) * 512 + lane * 16 : (kw * RGS + rw * 2) * 2048 + lane * 16)
#define MOE_SOFF (OKCK_NATIVE_SF ? (OKCK_D2U_ORDER ? ((rw * 2 / 8) * KW * 4 + kw * 4) * 4608 + 4096 : WB + ((rw * 2 / 8) * KW * 4 + kw * 4) * 512) + (rw * 2 % 8) * 64 + (lane >> 2) * 8 : WB + (kw * RGS + rw * 2) * SRG + lane * (S6 ? 12 : 8))
#define MOE_XOFF (WB + SB + g * XP + kw * 512 + tig * 32)
 float acc[2][NT][4], acc2[2][NT][4];
#pragma unroll
 for (int a = 0; a < 2; ++a)
#pragma unroll
  for (int b = 0; b < NT; ++b)
#pragma unroll
   for (int c = 0; c < 4; ++c) { acc[a][b][c] = 0.f; acc2[a][b][c] = 0.f; }
 int it = 0;
 typename wpn_cond<((MOE_W0_HPK) & 4) != 0, u32, bool>::type w0hp = 0;
 for (;;) {
  int s, ntl;
  u32 ph;
  StageInfo f;
  {
   s = it % NS;
   ph = (it / NS) & 1;
   {
    mbar_wait(w0_sa<W0SA(2)>(&bars[s]), ph);
   }
   f = info[s];
   const bool warm = WARM && f.item == -2;
   if (f.item < 0 && !warm) {
    {
     if constexpr(AEPI) {
      if(tid==0) aq_slot[q_epi%NS]=-1;
      __syncwarp();if(lane==0) mbar_arrive(smem_addr(&aq_full[q_epi%NS]));
     } else post_signal(-1, 0, 0);
    }
    break;
   }
   if (warm && lane == 0) mbar_arrive(smem_addr(&bars[NS + s]));
   ntl = (f.n + 7) >> 3;
   const bool zpl = ZPV && g >= f.n - 8 * (ntl - 1);
   const int nst = warm ? 1 : (f.phase == 1 ? ST1 : (f.tile >= tsplit ? 16 / (KW * MOE_KSXC) : 16 / (KW * KS2)));
#define MOE_BOT1V false
#define MOE_DSKV(K) false
#define MOE_RUN_ITEM(K) ; if constexpr (NT == 1 || ((K) == 1 && MOE_BOT1V)) { MOE_RUN_ITEM_BOT(K) } else { MOE_RUN_ITEM_TOP(K) }
#define MOE_RUN_ITEM_BOT(K) DsCarry<((K) >= 1 && (K) <= 4) ? (K) : 1> ds_cr; static_assert(!(MOE_DSKV(K) && ds_def(ds_code(RW, KW, NT, (K), MW)) != 0), "MOE_DS DEF: not with MOE_BOT1"); for (int st = 0;;) {   const unsigned char* sbase = stages + s * STAGE; const unsigned char* wbase = sbase + MOE_WOFF; const unsigned char* sclb = sbase \
     + MOE_SOFF; if constexpr ((K) >= 100) { if constexpr (HASWG) stage_compute_wg<NT, (K) - 100, S6, WGSPL>(acc, wbase, sclb, smem_addr((MOE_XB0V ? stages : sbase) + WB + SB), T); } else { stage_compute<NT, (K), S6, ZPV && !MOE_XB0V>(acc, acc2, wbase, sclb, (MOE_XB0V ? stages - WB - SB - g * XP - kw * 512 - tig * 32 + WB + SB : sbase) + \
       MOE_XOFF, XP, zpl ? zbase : sbase + MOE_XOFF + ((K) - 1) * 8 * XP); } __syncwarp();   if (++st == nst) break; if (lane == 0) mbar_arrive(smem_addr(&bars[NS + s])); if (++s == NS) { s = 0; ph ^= 1; }  mbar_wait(smem_addr(&bars[s]), ph);  }
#define MOE_RUN_ITEM_TOP(K) DsCarry<((K) >= 1 && (K) <= 4) ? (K) : 1> ds_cr; ; for (int st = 0; st < nst; ++st) { if (st > 0) {  if (lane == 0) mbar_arrive(smem_addr(&bars[NS + s])); if (++s == NS) { s = 0; ph ^= 1; }  mbar_wait(smem_addr(&bars[s]), ph);  }   const unsigned char* sbase = stages + s * STAGE; const unsigned char* wbase = \
     sbase + MOE_WOFF; const unsigned char* sclb = sbase + MOE_SOFF; if constexpr ((K) >= 100) { if constexpr (HASWG) stage_compute_wg<NT, (K) - 100, S6, WGSPL>(acc, wbase, sclb, smem_addr((MOE_XB0V ? stages : sbase) + WB + SB), T); } else { stage_compute<NT, (K), S6, ZPV && !MOE_XB0V>(acc, acc2, wbase, sclb, (MOE_XB0V ? stages - WB - SB - \
        g * XP - kw * 512 - tig * 32 + WB + SB : sbase) + MOE_XOFF, XP, zpl ? zbase : sbase + MOE_XOFF + ((K) - 1) * 8 * XP); } __syncwarp();   } ;
#define CDZ_CASE(K) ;
   if (!warm) ;
   { if (!warm) ; }
   if (HASWG && ntl >= WGMIN) {
    {
     switch (ntl) {
      case 2: ; break;
      case 3:
      { CDZ_CASE(103) MOE_RUN_ITEM(103) } break;
      case 4: { CDZ_CASE(104) MOE_RUN_ITEM(104) } break;
      case 5: if constexpr (NT >= 5) { CDZ_CASE(105) MOE_RUN_ITEM(105) } break;
      case 6: if constexpr (NT >= 6) { CDZ_CASE(106) MOE_RUN_ITEM(106) } break;
      case 7: if constexpr (NT >= 7) { CDZ_CASE(107) MOE_RUN_ITEM(107) } break;
      default: if constexpr (NT >= 8) { CDZ_CASE(108) MOE_RUN_ITEM(108) } break;
     }
    }
   } else {
#define MOE_DEAD_ABOVE(K) if constexpr ((K) < NT) { _Pragma("unroll") for (int a = 0; a < 2; ++a) _Pragma("unroll") for (int b = (K); b < NT; ++b) _Pragma("unroll") for (int c = 0; c < 4; ++c) { acc[a][b][c] = 0.f; acc2[a][b][c] = 0.f; } }
    switch (ntl) {
     case 1: CDZ_CASE(1) MOE_RUN_ITEM(1) MOE_DEAD_ABOVE(1) break;
     case 2: if constexpr (NT >= 2) { CDZ_CASE(2) MOE_RUN_ITEM(2) MOE_DEAD_ABOVE(2) } break;
     case 3: ; break;
     default: ; break;
    }
#undef CDZ_CASE
#undef MOE_DEAD_ABOVE
   }
#undef MOE_RUN_ITEM
#undef MOE_RUN_ITEM_BOT
#undef MOE_RUN_ITEM_TOP
#undef MOE_RUN_ITEM_WGS
#undef MOE_DSKV
   it += nst;
   if (!warm) { ; ; }
   if (warm) {
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
     for (int b = 0; b < NT; ++b)
#pragma unroll
      for (int c = 0; c < 4; ++c) { acc[a][b][c] = 0.f; acc2[a][b][c] = 0.f; }
    __syncwarp();
    continue;
   }
  }
  {
   {
    constexpr int SP = RB + 4;
    static_assert(MOE_XB0V || KW * T * SP * 4 <= STAGE, "epilogue staging must fit in one stage slot");
    const bool itxs = ITX && ntl <= 2;
    const bool it2xs = IT2X && ntl == 1;
    float* stg = reinterpret_cast<float*>(stages + (MOE_XB0V ? 0 : (W0CSSK ? NS - 1 : s)) * STAGE + (itxs ? ITXOFF : 0) + (it2xs ? IT2XOFF : 0));
    if(!(itxs || it2xs)) consumer_sync();
#pragma unroll
    for (int b = 0; b < NT; ++b)
     if (NT == 1 || b < ntl)
#pragma unroll
      for (int a = 0; a < 2; ++a)
#pragma unroll
       for (int c = 0; c < 4; ++c)
        stg[(kw * T + b * 8 + 2 * tig + (c & 1)) * SP + 16 * (2 * rw + a) + g + 8 * (c >> 1)] = acc[a][b][c];
    if constexpr(AEPI) {
     __syncwarp();
     if(tid==0) aq_slot[q_epi%NS]=s;
     if(lane==0) mbar_arrive(smem_addr(&aq_full[q_epi%NS]));
     ++q_epi;
    } else {
     consumer_sync();
     epi_stores(f,stg,tid,256);
    }
   }
   {
    __syncwarp();
    if constexpr(!AEPI) if (lane == 0) mbar_arrive(smem_addr(&bars[NS + s]));
   }
  }
  if constexpr(!AEPI) post_signal(f.phase, f.tile, f.rb);
#pragma unroll
  for (int a = 0; a < 2; ++a)
#pragma unroll
   for (int b = 0; b < NT; ++b)
#pragma unroll
    for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.f;
 }
 {
  float* rbuf = reinterpret_cast<float*>(stages + (AEPI ? (MOE_XB0V ? 0 : (NS - 1) * STAGE) + (KW * T * (RB + 4) * 4 + 127) / 128 * 128 : 0));
  static_assert(MOE_XB0V || !AEPI || (KW * T * (RB + 4) * 4 + 127) / 128 * 128 + 256 <= STAGE, "combine scratch past the staging bytes");
  constexpr bool DYN = !SSQ;
  auto claim = [&](int* ctr_word, int static_first, int static_step, int& prev) -> int {
   if (tid == 0) scal[8] = atomicAdd(ctr_word, 1);
   consumer_sync();
   const int v = scal[8];
   consumer_sync();
   return v;
  };
  int tprev = -1;
  {
   float4 w4s[4];
#pragma unroll
   for (int k = 0; k < 4; ++k) w4s[k] = *reinterpret_cast<const float4*>(P.nw1 + (tid + 256 * k) * 4);
   int* cbl = CB;
   int* const cnt2l = cbl + 8192;
#define MOE_CBL cbl
#define MOE_CNT2L cnt2l
#define MOE_TSPL tsplit
#define MOE_PSPL psplit
   int ci = SSQ ? blockIdx.x : claim(MOE_CBL + 4, blockIdx.x, gridDim.x, tprev);
   for (int epar = 0; ci < M; epar ^= 1) {
    const int t = ci;
    int plist[8];
    float wl[8];
    (void)plist; (void)wl;
    int np, pl = 0, tlq = -1;
    float wq = 0.f;
    {
     const int e = lane < 8 ? (int)lid[t * 8 + lane] : -1;
     const u32 vm = __ballot_sync(0xffffffffu, e >= 0);
     np = __popc(vm);
     int pv = 0, tv = -1;
     float wv = 0.f;
     if (e >= 0) {
      const u32 word = bm[e * MW + (t >> 5)];
      const int pr = wpre[e * MW + (t >> 5)] + __popc(word & ((1u << (t & 31)) - 1u));
      pv = off[e] + pr;
      wv = P.topk_w[t * 8 + lane];
      tv = ftile[e] + pr / T;
     }
     const int src = lane < np ? (int)__fns(vm, 0, lane + 1) : 0;
     pl = __shfl_sync(0xffffffffu, pv, src);
     wq = __shfl_sync(0xffffffffu, wv, src);
     tlq = __shfl_sync(0xffffffffu, tv, src);
     if (lane >= np) tlq = -1;
    }
    if (TILEDONE && warp == 0 && tlq >= 0) {
     const int want = NRB2 * (tlq >= MOE_TSPL ? MOE_KSXM : KS2) * (HSPLW ? 2 : 1);
     while (ld_relaxed(&MOE_CNT2L[tlq]) < want) {}
     (void)ld_acquire(&MOE_CNT2L[tlq]);
    }
    consumer_sync();
    int enxt = M;
    if (!SSQ && DYN && tid == 0) enxt = atomicAdd(MOE_CBL + 4, 1);
    float accv[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) accv[k] = 0.f;
    {
     constexpr int CG = (KSM > 2 || KW == 1) ? 2 : 4;
     int rnd = 0;
     for (int q0 = 0; q0 < np; q0 += CG, ++rnd) {
      float v[CG][16];
      float ss[CG];
      int tidn = tid;
#pragma unroll
      for (int gq = 0; gq < CG; ++gq) {
       ss[gq] = 0.f;
       const int p = __shfl_sync(0xffffffffu, pl, (q0 + gq) & 31);
       const bool live = q0 + gq < np;
       const int kp = p >= MOE_PSPL ? MOE_KSXM : KS2;
#pragma unroll
       for (int k = 0; k < 4; ++k) {
        const int n = (tidn + 256 * k) * 4;
        float4 y = make_float4(0.f, 0.f, 0.f, 0.f);
        if (live && kp == 1) y = ld_bf4(P.yh + (size_t)p * 4096 + n);
#pragma unroll
        for (int k2 = 0; k2 < (((MOE_WZ_KSXR) >> 3) & 1 ? MOE_KSMC : 1); ++k2)
         if (live && kp > 1 && k2 < kp) {
          const float4 u = __ldcg(reinterpret_cast<const float4*>(P.ypart + ((size_t)k2 * P.pmax + p) * 4096 + n));
          y.x += u.x; y.y += u.y; y.z += u.z; y.w += u.w;
         }
        const float4 w = w4s[k];
        v[gq][4 * k + 0] = y.x * w.x; v[gq][4 * k + 1] = y.y * w.y; v[gq][4 * k + 2] = y.z * w.z; v[gq][4 * k + 3] = y.w * w.w;
        ss[gq] += v[gq][4 * k] * v[gq][4 * k] + v[gq][4 * k + 1] * v[gq][4 * k + 1] +
         v[gq][4 * k + 2] * v[gq][4 * k + 2] + v[gq][4 * k + 3] * v[gq][4 * k + 3];
       }
      }
      {
#pragma unroll
       for (int s2 = 16; s2 > 0; s2 >>= 1)
#pragma unroll
        for (int gq = 0; gq < CG; ++gq) ss[gq] += __shfl_xor_sync(0xffffffffu, ss[gq], s2);
      }
      if (lane == 0)
#pragma unroll
       for (int gq = 0; gq < CG; ++gq) rbuf[(rnd & 1) * 32 + gq * 8 + warp] = ss[gq];
      consumer_sync();
#pragma unroll
      for (int gq = 0; gq < CG; ++gq) {
       if (q0 + gq < np) {
        float tot = 0.f;
        {
#pragma unroll
         for (int w = 0; w < 8; ++w) tot += rbuf[(rnd & 1) * 32 + gq * 8 + w];
        }
        const float gw = __shfl_sync(0xffffffffu, wq, (q0 + gq) & 31);
        float r = rsqrtf(tot * (1.f / 4096.f) + P.eps) * gw;
#pragma unroll
        for (int k = 0; k < 16; ++k) accv[k] += r * v[gq][k];
       }
      }
     }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
     const int n = (tid + 256 * k) * 4;
     const u32 lo = (u32)f2bf(accv[4 * k]) | ((u32)f2bf(accv[4 * k + 1]) << 16);
     const u32 hi = (u32)f2bf(accv[4 * k + 2]) | ((u32)f2bf(accv[4 * k + 3]) << 16);
     *reinterpret_cast<uint2*>(P.out + (size_t)t * 4096 + n) = make_uint2(lo, hi);
    }
    {
     if (tid == 0) scal[12 + epar] = enxt;
     consumer_sync();
     ci = scal[12 + epar];
    }
   }
  }
 }
}
#define MOE_CLU_8
#define MOE_CLU_4
#define MOE_CLU_2
#define INST(RW,NT,KS2,NS,MW) extern "C" __global__ void __launch_bounds__(384, 1) MOE_CLU_ ##RW moe_ ##RW ##_ ##NT ##_ ##KS2 ##_ ##NS ##_ ##MW(Params p) { moe_body<RW, NT, KS2, NS, MW>(p); }
