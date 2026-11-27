// Routed NVFP4 experts for Muse Spark on Hopper: a route-sorted activation gather, then one persistent grid that runs
// W13, SiLU * up, W2, the post-expert RMSNorm and the weighted route sum in a single launch.
//
// Portions adapted from vjeux/okc-2026 (https://github.com/vjeux/okc-2026, commit f35a41e), Apache License 2.0.
// The finalizer is adapted from SGLang a55ab7d5's muse_spark_v12/fused_post_expert_norm_weighted_sum_triton.py (guard
// 1<=M<=8 / EP8 bank (0, 32), upper-bound local-id check, masked Y loads, fixed launch, no FP fusion; the BF16-rounded
// gain is unchanged).
//
// Precision: same input/output precision as stock's Marlin MoE on SM90 (BF16 activations, NVFP4 weights dequantized to
// BF16, BF16 out), FP32 accumulation, its operand bits, rounding points, SiLU * up and finalize forms; reduction order
// differs: K and RMSNorm sums in this kernel's order, the same in every schedule.

// Licence of the adapted work:
//
// G42 CTA load ring adapted from Lee Penkman, Copyright 2026, Apache-2.0.
// Source: https://github.com/lee101/openkernels at 95494eb99cf1c0264b71cdd9f2c87285a4df4843
// Modified: separate ordered GEMM phases, fresh queues, BF16 intermediates,
// stock finalizer, explicit async fences and barrier retirement. No global completion spins.
//
// SPDX-License-Identifier: Apache-2.0
// The portions adapted from lee101/openkernels and vjeux/okc-2026 (above) are under the Apache License, Version 2.0:
// https://www.apache.org/licenses/LICENSE-2.0 (also the LICENSE file of each repository at the commit named above).

#pragma once

#include <sgl_kernel/utils.cuh>

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace sglang {
namespace muse_spark_moe_x1 {

// One ring of 4-chunk slots filled by TMA (activation tile, 8 tiles x 576 B of weights); a unit is (W13 or W2, expert, 256
// weight rows, one pass of up to TPX tokens). Four consumer warpgroups run wgmma RS on dequantized fragments (CUTLASS
// mixed-input RS order: four A register sets in rotation).
#define NCW 16
#define WCH 4
#define HD 4096
#define MAX_TOKENS 512
#define MAX_LARGE_T_TOKENS 32768
static_assert((8ull * MAX_LARGE_T_TOKENS + 7) * 8192 < (1ull << 32), "large-T block offsets must fit 32 bits");
#define NLOC 32
#define NSLOT 33
#define NREP 8
#define BC (NLOC + 2 * NREP)
#define TPU 8
#define REC 576
#define WREC (TPU * REC)
#define NCH 64
#define TPX 64
#define XB (TPX * 128)
#define XN(n) ((n) * 128)
#define PADB(c) ((c) <= 64 ? ((c) <= 8 ? 8 : (c) <= 16 ? 16 : (c) <= 32 ? 32 : 64) : (((c) + 7) & ~7))
#define UBL (NCW / 8)
#define WSB (WCH * WREC * UBL)
#define ASB (WCH * XB)
#define GSB (((ASB + WSB) + 1023) & ~1023)
#define NSL (GSB <= 73728 ? 3 : 2)
#define RING (NSL * GSB)
#define STGB 8192
#define DNO (NSL * 8 + STGB)
#define SMO (RING + 2 * NSL * 8 + STGB + 16)
#define STGA (empty + NSL * 8 + wid * 512)
#define NRB1 (64 / UBL)
#define NRB2 (32 / UBL)
#define NTH ((NCW + 1) * 32)
#define C_Q 33
#define C_DONE 34
#define C_W2E 64
#define NCTR 96
#define ZPOS(rk, na_) ((rk) < ((na_) + 1) / 2 ? 2 * (rk) : 2 * ((na_) - 1 - (rk)) + 1)

struct P {
  const uint8_t* w1; const uint8_t* w2; const float* g1; const float* g2;
  const uint8_t* xg; uint8_t* ig; const int* ids; const float* tw; const float* nw;
  __nv_bfloat16* y; __nv_bfloat16* out; int* ctr;
  int M, lo; float eps;
#define DTN 4
#define DTI(n) ((n) == 64 ? 3 : (n) == 32 ? 2 : (n) == 16 ? 1 : 0)
  unsigned long long dt[DTN][NSL][16];
};
struct Hdr { int g, e, rb, ps, ntok, pad[3]; };
#define RBU(h) ((h).rb * UBL)
struct Sm {
  Hdr hdr[NSL];
  int cnt[NSLOT], off[NSLOT], act[NSLOT], np[NSLOT], npad[NSLOT];
  long long xoff[NSLOT];
  int segst[2 * NSLOT + 1], segk[2 * NSLOT];
  int nseg, na, ntot, nw2;
};

struct RouteMeta {
  int cnt[NSLOT], off[NSLOT], act[NSLOT], np[NSLOT], npad[NSLOT];
  long long xoff[NSLOT];
  int segst[2 * NSLOT + 1], segk[2 * NSLOT];
  int nseg, na, ntot, nw2, rx[NREP];
};
static_assert(sizeof(RouteMeta) <= 8192, "metadata header allocation");

SGL_DEVICE int kperm(int col) {
  const int a = col & 63;
  return (col & ~63) | (((a >> 2) & 3) << 4) | (((a & 3) >> 1) << 3) | ((a >> 4) << 1) | (a & 1);
}
SGL_DEVICE uint32_t xaddr_of(int pcol, int pos, int npad) {
  const int b = (pcol & 63) * 2;
  return ((uint32_t)(pcol >> 6) * npad + pos) * 128u + ((((b >> 4) ^ (pos & 7))) << 4) + (b & 15);
}
SGL_DEVICE uint32_t bmul(uint32_t a, uint32_t b) { uint32_t d; asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(0x80008000u)); return d; }
SGL_DEVICE void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
SGL_DEVICE int ldacq(const int* p) { int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory"); return v; }
SGL_DEVICE void wait_count(const int* c, int tgt, unsigned ns) {
  while (ldacq(c) < tgt) __nanosleep(ns);
}
SGL_DEVICE void red_rel(int* p, int v) { asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" :: "l"(p), "r"(v) : "memory"); }
SGL_DEVICE uint32_t bc_lo(uint32_t s) { uint32_t d; asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %1;\nmov.b32 %0, {l, l};\n}\n" : "=r"(d) : "r"(s)); return d; }
SGL_DEVICE uint32_t bc_hi(uint32_t s) { uint32_t d; asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %1;\nmov.b32 %0, {h, h};\n}\n" : "=r"(d) : "r"(s)); return d; }
SGL_DEVICE void scale_pair(uint32_t s16, uint32_t& sA, uint32_t& sB) {
  const uint32_t s = __byte_perm(s16, 0, 0x4140) * 16u + 0x3F803F80u;
  sA = bc_lo(s); sB = bc_hi(s);
}
SGL_DEVICE void dequant(uint32_t (&a)[4], uint32_t qq, uint32_t sA, uint32_t sB) {
  const uint32_t r8 = __funnelshift_l(qq, qq, 8);
  a[0] = bmul(qq & 0x81C081C0u, sA);
  a[1] = bmul((r8 ^ (qq << 2)) & 0x81C081C0u, sB);
  a[2] = bmul(__funnelshift_l(qq, qq, 12) & 0x81C081C0u, sA);
  a[3] = bmul((r8 ^ (qq << 6)) & 0x81C081C0u, sB);
}
// Ring slot reuse, proxy rule: a slot's generic reads (LDS, LDSM) and the async proxy's overwrite of it use different proxies,
// so a proxy fence orders them (CCCL for_each_canceled; CUTLASS's epilogue and FMHA's circular buffer fence the same pair).
SGL_DEVICE void ring_fence() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
SGL_DEVICE void mbinit(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(b), "r"(n)); }
SGL_DEVICE void mbarrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory"); }
SGL_DEVICE void mbwait(uint32_t b, uint32_t ph) {
  asm volatile("{\n.reg .pred p;\nW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W;\n}\n" :: "r"(b), "r"(ph) : "memory");
}
SGL_DEVICE void mbinval(uint32_t b) { asm volatile("mbarrier.inval.shared::cta.b64 [%0];\n" :: "r"(b) : "memory"); }
SGL_DEVICE uint32_t lds16(uint32_t a) { unsigned short v; asm volatile("ld.shared.u16 %0, [%1];\n" : "=h"(v) : "r"(a)); return v; }
SGL_DEVICE uint4 lds128(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }

SGL_DEVICE float warp_sum(float a) {
#pragma unroll
  for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
  return a;
}
SGL_DEVICE void expect_tx(uint32_t bar, uint32_t n) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(n) : "memory"); }
SGL_DEVICE void bulk_pw(uint32_t dst, const void* src, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
      :: "r"(dst), "l"(src), "n"(WSB), "r"(bar), "l"(pol) : "memory");
}
SGL_DEVICE void bulk(uint32_t dst, const void* src, uint32_t n, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" :: "r"(dst), "l"(src), "r"(n), "r"(bar) : "memory");
}
SGL_DEVICE void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
SGL_DEVICE void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int K> SGL_DEVICE void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(K) : "memory"); }
template <int N> SGL_DEVICE void fence_acc(float* d) {
#pragma unroll
  for (int i = 0; i < N / 2; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}

template <int N> SGL_DEVICE void wg_rd(float* d, const uint32_t* a, uint64_t dl, int sd);
#define WF8(o) "+f"(d[o]), "+f"(d[o + 1]), "+f"(d[o + 2]), "+f"(d[o + 3]), "+f"(d[o + 4]), "+f"(d[o + 5]), "+f"(d[o + 6]), "+f"(d[o + 7])
#define WF32(o) WF8(o), WF8(o + 8), WF8(o + 16), WF8(o + 24)
#define WS(a) "%" #a ","
#define WS10(t) WS(t##0) WS(t##1) WS(t##2) WS(t##3) WS(t##4) WS(t##5) WS(t##6) WS(t##7) WS(t##8) WS(t##9)
#define WS40 "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9," WS10(1) WS10(2) WS10(3)
#define WS60 WS40 WS10(4) WS10(5)
#define WG(N, REGS, TAIL, ...) \
  template <> SGL_DEVICE void wg_rd<N>(float* d, const uint32_t* a, uint64_t dl, int sd) { \
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %" TAIL ", 0;\nwgmma.mma_async.sync.aligned.m64n" #N "k16.f32.bf16.bf16 {" REGS ", p, 1, 1, 0;\n}\n" \
      : __VA_ARGS__ : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(dl), "r"(sd)); \
  }
WG(16, "%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12", "13", WF8(0))
WG(32, "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20", "21", WF8(0), WF8(8))
WG(64, "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9," WS10(1) WS10(2) "%30,%31}, {%32,%33,%34,%35}, %36", "37", WF32(0))
WG(96, WS40 "%40,%41,%42,%43,%44,%45,%46,%47}, {%48,%49,%50,%51}, %52", "53", WF32(0), WF8(32), WF8(40))
WG(128, WS60 "%60,%61,%62,%63}, {%64,%65,%66,%67}, %68", "69", WF32(0), WF32(32))
WG(160, WS60 WS10(6) "%70,%71,%72,%73,%74,%75,%76,%77,%78,%79}, {%80,%81,%82,%83}, %84", "85", WF32(0), WF32(32), WF8(64), WF8(72))
WG(192, WS60 WS10(6) WS10(7) WS10(8) "%90,%91,%92,%93,%94,%95}, {%96,%97,%98,%99}, %100", "101", WF32(0), WF32(32), WF32(64))
WG(224, WS60 WS10(6) WS10(7) WS10(8) WS10(9) WS10(10) "%110,%111}, {%112,%113,%114,%115}, %116", "117", WF32(0), WF32(32), WF32(64), WF8(96), WF8(104))
WG(256, WS60 WS10(6) WS10(7) WS10(8) WS10(9) WS10(10) WS10(11) "%120,%121,%122,%123,%124,%125,%126,%127}, {%128,%129,%130,%131}, %132", "133",
   WF32(0), WF32(32), WF32(64), WF32(96))

template <int NR>
SGL_DEVICE void norm_stage(uint4* nr, const __nv_bfloat16* x, int t0, int M, const float* pw, float peps, int tid, int lane, int wid) {
  const int n = min(NR, M - t0);
  const float4* wr = (const float4*)(nr + NR * (HD / 8));
  float* st = (float*)(wr + HD / 4);
  const uint32_t bar = (uint32_t)__cvta_generic_to_shared(st + 16), sa = (uint32_t)__cvta_generic_to_shared(nr);
  if (tid == 0) mbinit(bar, 1);
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  __syncthreads();
  if (tid == 0) {
    expect_tx(bar, HD * 4 + n * HD * 2);
    bulk(sa + NR * HD * 2, pw, HD * 4, bar);
    for (int r = 0; r < n; r++) bulk(sa + r * HD * 2, x + (size_t)(t0 + r) * HD, HD * 2, bar);
  }
  mbwait(bar, 0);
  for (int r = 0; r < n; r++) {
    float a = 0.f;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (tid < HD / 8) {
      v = nr[r * (HD / 8) + tid];
      const __nv_bfloat16* h = (const __nv_bfloat16*)&v;
#pragma unroll
      for (int j = 0; j < 8; j++) { const float f = __bfloat162float(h[j]); a += f * f; }
    }
    a = warp_sum(a);
    if (lane == 0 && wid < 16) st[wid] = a;
    __syncthreads();
    if (tid == 0) {
      float t = 0.f;
      for (int w = 0; w < 16; w++) t += st[w];
      st[0] = rsqrtf(t * (1.f / HD) + peps);
    }
    __syncthreads();
    if (tid < HD / 8) {
      const float q = st[0];
      const float4 w0 = wr[2 * tid], w1 = wr[2 * tid + 1];
      const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
      const __nv_bfloat16* h = (const __nv_bfloat16*)&v;
      __nv_bfloat16 o[8];
#pragma unroll
      for (int j = 0; j < 8; j++) o[j] = __float2bfloat16(__bfloat162float(h[j]) * q * wv[j]);
      nr[r * (HD / 8) + tid] = *(const uint4*)o;
    }
    __syncthreads();
  }
  if (tid == 0) mbinval(bar);
}

SGL_DEVICE int warp_scan(int v, int lane) {
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) { const int n = __shfl_up_sync(0xffffffffu, v, o); if (lane >= o) v += n; }
  return v;
}

SGL_DEVICE void load8(float (&w)[8], const float* p) {
  const float4 a = *(const float4*)p, b = *(const float4*)(p + 4);
  w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w; w[4] = b.x; w[5] = b.y; w[6] = b.z; w[7] = b.w;
}

SGL_DEVICE void route_meta(RouteMeta* dm, int* actS, int lane, int c0, int pd, int v, int vc, int wmin = 1 << 30) {
  const int c = c0 < wmin ? c0 : 0;
  const int npl = (c + TPX - 1) / TPX;
  dm->cnt[lane] = c0; dm->off[lane] = vc - c0; dm->np[lane] = npl; dm->npad[lane] = pd; dm->xoff[lane] = (long long)(v - pd) * NCH * 128;
  int rk = 0;
#pragma unroll
  for (int j = 0; j < 32; j++) { const int cj = __shfl_sync(0xffffffffu, c, j); rk += (cj > c) || (cj == c && j < lane); }
  const unsigned am = __ballot_sync(0xffffffffu, c > 0);
  { const int na_ = __popc(am); if (c > 0) actS[ZPOS(rk, na_)] = lane; }
  int w2 = c > 0 ? NRB2 * npl * NCW : 0;
#pragma unroll
  for (int o = 16; o; o >>= 1) w2 += __shfl_xor_sync(0xffffffffu, w2, o);
  __syncwarp();
  const int na = __popc(am);
  const int ea = lane < na ? actS[lane] : 0;
  const int npe = __shfl_sync(0xffffffffu, npl, ea);
  const int npa = lane < na ? npe : 0;
  const int s1 = NRB1 * npa, s2 = NRB2 * npa;
  int i1 = s1, i2 = s2;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int n1 = __shfl_up_sync(0xffffffffu, i1, o), n2 = __shfl_up_sync(0xffffffffu, i2, o);
    if (lane >= o) { i1 += n1; i2 += n2; }
  }
  const int t1 = __shfl_sync(0xffffffffu, i1, 31), t2 = __shfl_sync(0xffffffffu, i2, 31);
  if (lane < na) { dm->act[lane] = ea; dm->segst[lane] = i1 - s1; dm->segk[lane] = lane; dm->segst[na + lane] = t1 + i2 - s2; dm->segk[na + lane] = 64 + lane; }
  if (lane == 0) { dm->segst[2 * na] = t1 + t2; dm->nseg = 2 * na; dm->ntot = t1 + t2; dm->na = na; dm->nw2 = w2; }
}

SGL_DEVICE void store_row(uint8_t* dst, const uint4 (&vv)[HD / 256], int lane, int pos, int npd) {
#pragma unroll
  for (int k = 0; k < HD / 256; k++) {
    const int q = lane + 32 * k;
    const uint4 v = vv[k];
    *(uint32_t*)(dst + xaddr_of(kperm(q * 8), pos, npd)) = v.x;
    *(uint32_t*)(dst + xaddr_of(kperm(q * 8 + 2), pos, npd)) = v.y;
    *(uint32_t*)(dst + xaddr_of(kperm(q * 8 + 4), pos, npd)) = v.z;
    *(uint32_t*)(dst + xaddr_of(kperm(q * 8 + 6), pos, npd)) = v.w;
  }
}

template <int NTHR, int NR>
__global__ void __launch_bounds__(NTHR, 1) xgather(const __nv_bfloat16* x, const int* ids, int M, const int* rank, uint8_t* xg, uint8_t* metadata, int* local_ids, int* ctr, const float* pw, float peps) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int lo = rank[0];
  if (blockIdx.x == 0 && threadIdx.x < NCTR) ctr[threadIdx.x] = 0;
  __shared__ int cnt[NLOC];
  __shared__ long long xo[NLOC];
  __shared__ int npad[NLOC];
  __shared__ int offs[NLOC], actS[NLOC];
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, R = M * 8;
  extern __shared__ __align__(128) uint8_t lidx[];
  const int Rp = (R + 127) & ~127;
  if (tid < NLOC) cnt[tid] = 0;
  __syncthreads();
  for (int i = tid; i < Rp; i += NTHR) {
    const unsigned e = i < R ? (unsigned)ids[i] - (unsigned)lo : 255u;
    lidx[i] = e < NLOC ? (uint8_t)e : (uint8_t)0xff;
    if (e < NLOC) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  if (wid == 0) {
    const int pd = (cnt[lane] + 7) & ~7;
    const int v = warp_scan(pd, lane);
    npad[lane] = pd; xo[lane] = (long long)(v - pd) * NCH * 128;
    {
      const int c = cnt[lane];
      const int vc = warp_scan(c, lane);
      offs[lane] = vc - c;
      if (blockIdx.x == 0) {
        route_meta((RouteMeta*)metadata, actS, lane, c, pd, v, vc);
      }
    }
  }
  __syncthreads();
  uint4* nr = (uint4*)(lidx + Rp);
  if (pw) norm_stage<NR>(nr, x, blockIdx.x * NR, M, pw, peps, tid, lane, wid);
  if (wid >= 8 * NR) return;
  const int i = blockIdx.x * (8 * NR) + wid;
  if (i >= R) return;
  const unsigned e = lidx[i];
  if (lane == 0) local_ids[i] = e < NLOC ? (int)e : -1;
  if (e >= NLOC) return;
  const uint32_t ee = e * 0x01010101u;
  int pc = 0;
  for (int j0 = 0; j0 < i; j0 += 128) {
    const int j = j0 + lane * 4;
    uint32_t eq = __vcmpeq4(*(const uint32_t*)(lidx + j), ee);
    const int lim = i - j;
    if (lim < 4) eq = lim <= 0 ? 0u : (eq & ((1u << (8 * lim)) - 1u));
    pc += __popc(eq) >> 3;
  }
  const int pos = __reduce_add_sync(0xffffffffu, pc);
  if (lane == 0) {
    uint16_t* mlist = (uint16_t*)((RouteMeta*)metadata + 1);
    mlist[offs[e] + pos] = (uint16_t)i; mlist[R + i] = (uint16_t)pos;
  }
  const uint32_t* src = (const uint32_t*)(x + (size_t)(i >> 3) * HD);
  uint8_t* dst = xg + xo[e];
  {
    const int npd = npad[e];
    const uint4* src4 = (const uint4*)src;
    uint4 vv[HD / 256];
#pragma unroll
    for (int k = 0; k < HD / 256; k++) {
      if (pw) vv[k] = nr[(NR == 1 ? 0 : (wid >> 3) * (HD / 8)) + lane + 32 * k];
      else vv[k] = __ldg(src4 + lane + 32 * k);
    }
    store_row(dst, vv, lane, pos, npd);
  }
}

#define RPB 1024

// Replica split (large T): same weights, operations, precision and terms; only which rank's FP32-summed, BF16-rounded
// partial a term joins changes (reduction order), chosen per forward from its routing, deterministic given the batch.
SGL_DEVICE int route_key(int id, int lo, const int* rs) {
#pragma unroll
  for (int j = 0; j < NREP; j++)
    if (rs[j] == id && id >= 0) return NLOC + j;
  const unsigned e = (unsigned)id - (unsigned)lo;
  return e < NLOC ? (int)e : -1;
}
SGL_DEVICE void load_rep(int* rs, const int* rep, int tid) {
  if (tid < NREP) rs[tid] = rep ? rep[tid] : -1;
  __syncthreads();
}

__global__ void __launch_bounds__(RPB) route_count(const int* ids, int R, const int* rank, int* blk, const int* rep) {
  __shared__ int c[BC], rs[NREP];
  const int lo = rank[0], tid = threadIdx.x, i = blockIdx.x * RPB + tid;
  if (tid < BC) c[tid] = 0;
  load_rep(rs, rep, tid);
  const int id = i < R ? ids[i] : -1, k = route_key(id, lo, rs);
  const unsigned q = (unsigned)id / NLOC;
  const int bin = rep && k < NLOC && q < NREP ? NLOC + NREP + q : -1;
  const int kb[2] = {k, bin};
#pragma unroll
  for (int u = 0; u < 2; u++) {
    const int b = kb[u];
    const unsigned m = __match_any_sync(0xffffffffu, b);
    if (b >= 0 && __ffs(m) - 1 == (tid & 31)) atomicAdd(&c[b], __popc(m));
  }
  __syncthreads();
  if (tid < BC) blk[blockIdx.x * BC + tid] = c[tid];
}

__global__ void __launch_bounds__(RPB) route_scan(int* blk, int nb, uint8_t* metadata, int* ctr, int wmin, const int* rep, const int* rank) {
  __shared__ int tot[BC], cnt[NSLOT], npS[NSLOT], zS[NSLOT], rs[NREP], x[NREP], ord[NREP];
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, lo = rank[0];
  if (tid < NCTR) ctr[tid] = 0;
  load_rep(rs, rep, tid);
  for (int col = wid; col < BC; col += RPB / 32) {
    int run = 0;
    for (int b0 = 0; b0 < nb; b0 += 32) {
      const int b = b0 + lane;
      const int v = b < nb ? blk[b * BC + col] : 0;
      const int s = warp_scan(v, lane);
      if (b < nb) blk[b * BC + col] = run + s - v;
      run += __shfl_sync(0xffffffffu, s, 31);
    }
    if (lane == 0) tot[col] = run;
  }
  __syncthreads();
  RouteMeta* dm = (RouteMeta*)metadata;
  if (tid < NSLOT) cnt[tid] = tid < NLOC ? tot[tid] : 0;
  __syncthreads();
  if (tid == 0 && rep) {
    int* ld = tot + NLOC + NREP;
    for (int j = 0; j < NREP; j++) {
      x[j] = 0; ord[j] = j;
      for (int a = j; a > 0 && tot[NLOC + ord[a - 1]] < tot[NLOC + j]; a--) { ord[a] = ord[a - 1]; ord[a - 1] = j; }
    }
    for (int j = 0; j < NREP; j++) if (rs[j] >= 0) ld[rs[j] / NLOC] += tot[NLOC + j];
    for (int it = 0, moved = 1; it < 9 && moved; it++)
      for (int a = moved = 0; a < NREP; a++) {
        const int j = ord[a], c = tot[NLOC + j], o = rs[j] / NLOC;
        if (rs[j] < 0 || c == 0 || o == j) continue;
        const int lo_ = ld[o] - (c - x[j]), lh = ld[j] - x[j];
        int xn = min(max((lo_ + c - lh) / 2, 0), c);
        if (xn != c) xn = min((xn + 128) & ~255, c);
        moved |= xn != x[j];
        ld[o] = lo_ + c - xn; ld[j] = lh + xn; x[j] = xn;
      }
    for (int j = 0; j < NREP; j++) {
      dm->rx[j] = x[j];
      if (rs[j] >= 0 && rs[j] / NLOC == lo / NLOC) cnt[rs[j] - lo] = tot[NLOC + j] - x[j];
    }
    if (lo / NLOC < NREP) cnt[NLOC] = x[lo / NLOC];
  }
  __syncthreads();
  int z = 64, na = 0;
  if (tid < NSLOT) {
    const int c0 = cnt[tid], c = c0 < wmin ? c0 : 0;
    int vc = 0, v = 0, rk = 0;
    for (int j = 0; j < NSLOT; j++) {
      const int d0 = cnt[j], d = d0 < wmin ? d0 : 0;
      if (j <= tid) { vc += d0; v += (d0 + 7) & ~7; }
      rk += d > c || (d == c && j < tid);
      na += d > 0;
    }
    const int pd = (c0 + 7) & ~7;
    z = c > 0 ? ZPOS(rk, na) : 64;
    npS[tid] = (c + TPX - 1) / TPX; zS[tid] = z;
    dm->cnt[tid] = c0; dm->off[tid] = vc - c0; dm->np[tid] = npS[tid]; dm->npad[tid] = pd;
    dm->xoff[tid] = (long long)(v - pd) * NCH * 128;
  }
  __syncthreads();
  if (tid < NSLOT) {
    int s = 0, t = 0;
    for (int j = 0; j < NSLOT; j++) { s += zS[j] < z ? npS[j] : 0; t += zS[j] < 64 ? npS[j] : 0; }
    if (z < 64) {
      dm->act[z] = tid; dm->segst[z] = NRB1 * s; dm->segk[z] = z;
      dm->segst[na + z] = NRB1 * t + NRB2 * s; dm->segk[na + z] = 64 + z;
    }
    if (tid == 0) { dm->na = na; dm->segst[2 * na] = (NRB1 + NRB2) * t; dm->nseg = 2 * na; dm->ntot = (NRB1 + NRB2) * t; dm->nw2 = NCW * NRB2 * t; }
  }
}

__global__ void __launch_bounds__(RPB) route_place(const int* ids, int R, const int* rank, const int* blk, int* local_ids, int* pos,
    const int* rep, const uint8_t* metadata, uint8_t* rkb) {
  constexpr int NK = NLOC + NREP;
  __shared__ int wc[RPB / 32][NK], rs[NREP];
  const int lo = rank[0], tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, i = blockIdx.x * RPB + tid;
  for (int c = lane; c < NK; c += 32) wc[wid][c] = 0;
  load_rep(rs, rep, tid);
  const int id = i < R ? ids[i] : -1, k = route_key(id, lo, rs);
  const unsigned same = __match_any_sync(0xffffffffu, k);
  const int rk = __popc(same & ((1u << lane) - 1u));
  if (k >= 0 && rk == 0) wc[wid][k] = __popc(same);
  __syncthreads();
  for (int c = wid; c < NK; c += RPB / 32) {
    const int v = wc[lane][c];
    const int s = warp_scan(v, lane);
    __syncwarp();
    wc[lane][c] = s - v;
  }
  __syncthreads();
  if (i < R) {
    int le = -1, p = 0;
    unsigned dst = (unsigned)id / NLOC;
    if (k >= 0) {
      p = blk[blockIdx.x * BC + k] + wc[wid][k] + rk;
      le = k;
      if (k >= NLOC) {
        const int j = k - NLOC, xj = ((const RouteMeta*)metadata)->rx[j];
        dst = p < xj ? j : rs[j] / NLOC;
        le = dst != (unsigned)lo / NLOC ? -1 : p < xj ? NLOC : rs[j] - lo;
        p -= p < xj ? 0 : xj;
      }
    }
    local_ids[i] = le;
    if (le >= 0) pos[i] = p;
    if (rkb) rkb[i] = (uint8_t)min(dst, 255u);
  }
}

// peer_rows > 0: x is a pointer table; a row is read from its owner, and only if a local route reads it.
__global__ void __launch_bounds__(256) xgather_big(const __nv_bfloat16* x, int M, uint8_t* xg, const uint8_t* metadata, const int* local_ids, const int* posv, const float* pw, float peps,
    int peer_rows, int t0) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  __shared__ long long xo[NSLOT];
  __shared__ int npad[NSLOT];
  const RouteMeta* dm = (const RouteMeta*)metadata;
  if (threadIdx.x < NSLOT) { xo[threadIdx.x] = dm->xoff[threadIdx.x]; npad[threadIdx.x] = dm->npad[threadIdx.x]; }
  __syncthreads();
  const int lane = threadIdx.x & 31;
  for (int t = blockIdx.x * 8 + (threadIdx.x >> 5); t < M; t += gridDim.x * 8) {
    const int e = lane < 8 ? local_ids[t * 8 + lane] : -1;
    const int pos = e >= 0 ? posv[t * 8 + lane] : 0;
    const unsigned live = __ballot_sync(0xffffffffu, e >= 0);
    if (!live) continue;
    const uint4* src4 = (const uint4*)(peer_rows ? ((const __nv_bfloat16* const*)x)[(t0 + t) / peer_rows] + (size_t)((t0 + t) % peer_rows) * HD : x + (size_t)t * HD);
    uint4 vv[HD / 256];
#pragma unroll
    for (int k = 0; k < HD / 256; k++) vv[k] = __ldg(src4 + lane + 32 * k);
    if (pw) {
      float tot = 0.f;
#pragma unroll
      for (int k = 0; k < HD / 256; k++) {
        const __nv_bfloat16* h = (const __nv_bfloat16*)&vv[k];
        float a = 0.f;
#pragma unroll
        for (int j = 0; j < 8; j++) { const float f = __bfloat162float(h[j]); a += f * f; }
        tot += warp_sum(a);
      }
      const float q = rsqrtf(tot * (1.f / HD) + peps);
#pragma unroll
      for (int k = 0; k < HD / 256; k++) {
        const int c = lane + 32 * k;
        float wv[8];
        load8(wv, pw + c * 8);
        const __nv_bfloat16* h = (const __nv_bfloat16*)&vv[k];
        __nv_bfloat16 o[8];
#pragma unroll
        for (int j = 0; j < 8; j++) o[j] = __float2bfloat16(__bfloat162float(h[j]) * q * wv[j]);
        vv[k] = *(const uint4*)o;
      }
    }
#pragma unroll 1
    for (int r = 0; r < 8; r++) {
      if (!((live >> r) & 1)) continue;
      const int er = __shfl_sync(0xffffffffu, e, r), pr = __shfl_sync(0xffffffffu, pos, r);
      uint8_t* dst = xg + xo[er];
      const int npd = npad[er];
      store_row(dst, vv, lane, pr, npd);
    }
  }
}

SGL_DEVICE float silu_mul(float g, float u) {
  float r;
  asm("{\n.reg .f32 t, e, d, s;\nmul.ftz.f32 t, %1, 0fBFB8AA3B;\nex2.approx.ftz.f32 e, t;\nadd.ftz.f32 d, e, 0f3F800000;\n"
      "div.approx.ftz.f32 s, %1, d;\nmul.ftz.f32 %0, s, %2;\n}\n" : "=f"(r) : "f"(g), "f"(u));
  return r;
}
SGL_DEVICE void stm_x4(uint32_t a, const uint32_t (&r)[4]) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n" :: "r"(a), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
}
SGL_DEVICE uint32_t bf16x2(float g) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(g, g);
  return *(const uint32_t*)&v;
}
SGL_DEVICE float2 gate_up(float g, float u, uint32_t gs) {
  const __nv_bfloat162 gu = __floats2bfloat162_rn(g, u);
  const uint32_t scaled = bmul(*(const uint32_t*)&gu, gs);
  return __bfloat1622float2(*(const __nv_bfloat162*)&scaled);
}
template <int N, bool BIG>
SGL_DEVICE void epilogue(const P& p, const Sm* sm, const uint16_t* list, float* acc, const Hdr& h, int mt, int lane, uint32_t stg) {
  const int g = lane >> 2, t = lane & 3, e = h.e, ntok = h.ntok;
  const uint16_t* lst = list + sm->off[e] + h.ps * TPX;
  if (h.g) {
    const uint32_t gs = bf16x2(p.g2[e]);
    __nv_bfloat16* yb = p.y + mt * 16 + 8 * (lane & 1);
    const int m = lane >> 3;
    const uint32_t ad = stg + (8 * (m >> 1) + (lane & 7)) * 32 + 16 * (m & 1);
#pragma unroll
    for (int j2 = 0; j2 < (N + 15) / 16; j2++) {
      uint32_t r[4];
#pragma unroll
      for (int u = 0; u < 2; u++) {
        const int ai = 4 * (2 * j2 + u);
        if (2 * j2 + u < N / 8) {
          const __nv_bfloat162 a = __floats2bfloat162_rn(acc[ai], acc[ai + 1]), b = __floats2bfloat162_rn(acc[ai + 2], acc[ai + 3]);
          r[2 * u] = bmul(*(const uint32_t*)&a, gs); r[2 * u + 1] = bmul(*(const uint32_t*)&b, gs);
        } else { r[2 * u] = 0; r[2 * u + 1] = 0; }
      }
      stm_x4(ad, r);
      const int tok = j2 * 16 + (lane >> 1);
      if (tok < ntok) {
        const uint4 v = lds128(stg + lane * 16);
        const size_t row = BIG ? (size_t)(sm->xoff[e] >> 13) + h.ps * TPX + tok : (size_t)lst[tok];
        *(uint4*)(yb + row * HD) = v;
      }
    }
    return;
  }
  {
    const uint32_t gs = bf16x2(p.g1[e]);
    uint8_t* ib = p.ig + sm->xoff[e];
    const int pc = kperm(mt * 8 + g), npad = sm->npad[e];
#pragma unroll
    for (int i = 0; i < N / 8; i++)
#pragma unroll
      for (int hh = 0; hh < 2; hh++) {
        const int tok = i * 8 + 2 * t + hh;
        const float2 f = gate_up(acc[i * 4 + hh], acc[i * 4 + 2 + hh], gs);
        if (tok < ntok) *(__nv_bfloat16*)(ib + xaddr_of(pc, h.ps * TPX + tok, npad)) = __float2bfloat16_rn(silu_mul(f.x, f.y));
      }
  }
}

template <int N, bool FG>
SGL_DEVICE void group(float (&acc)[N / 2], uint32_t (&A)[4][4], int& qs, int& ps_,
    uint32_t sbase, uint32_t full, uint32_t empty, int wid, int lane, const P& p) {
  const int s = qs % NSL;
  mbwait(full + s * 8, (qs / NSL) & 1);
  qs++;
  const uint32_t sb = sbase + s * GSB;
#pragma unroll
  for (int cc = 0; cc < WCH; cc++) {
    const uint32_t wb = sb + ASB + ((wid >> 3) * WCH + cc) * WREC + (wid & 7) * REC;
    const uint4 w = lds128(wb + lane * 16);
    uint32_t sA, sB;
    scale_pair(lds16(wb + 512 + lane * 2), sA, sB);
    const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int pair = 0; pair < 2; pair++) {
      wg_wait<1>();
      if (!FG && cc == 0 && pair == 1) mbarrive(empty + ps_ * 8);
#pragma unroll
      for (int j = pair * 2; j < pair * 2 + 2; j++) dequant(A[j], ww[j], sA, sB);
      fence_acc<N>(acc);
      wg_fence();
#pragma unroll
      for (int j = pair * 2; j < pair * 2 + 2; j++) wg_rd<N>(acc, A[j], p.dt[DTI(N)][s][cc * 4 + j], (FG && cc == 0 && j == 0) ? 0 : 1);
      wg_commit();
    }
  }
  ps_ = s;
}

template <int N, bool BIG>
SGL_DEVICE void unit(const P& p, const Sm* sm, const uint16_t* list, uint32_t sbase, uint32_t full, uint32_t empty,
    int& qs, int wid, int lane, const Hdr& h0) {
  float acc[N / 2];
  uint32_t A[4][4];
  int ps_ = 0;
  group<N, true>(acc, A, qs, ps_, sbase, full, empty, wid, lane, p);
#pragma unroll 1
  for (int c4 = 1; c4 < NCH / WCH; c4++) group<N, false>(acc, A, qs, ps_, sbase, full, empty, wid, lane, p);
  wg_wait<0>();
  fence_acc<N>(acc);
  mbarrive(empty + ps_ * 8);
  epilogue<N, BIG>(p, sm, list, acc, h0, (RBU(h0) + (wid >> 3)) * TPU + (wid & 7), lane, STGA);
  mbarrive(empty + DNO);
}

SGL_DEVICE void ldsm4(uint32_t a, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
template <int N, bool BIG>
SGL_DEVICE void unit_ms(const P& p, const Sm* sm, const uint16_t* list, uint32_t sbase, uint32_t full, uint32_t empty,
    int& qs, int wid, int lane, const Hdr& h0) {
  constexpr int NT = N / 8;
  float acc[N / 2];
#pragma unroll
  for (int i = 0; i < N / 2; i++) acc[i] = 0.f;
  const int lr = lane & 7, lm = lane >> 3;
  const uint32_t wofs = ((wid >> 3) * WCH) * WREC + (wid & 7) * REC;
#pragma unroll 1
  for (int c4 = 0; c4 < NCH / WCH; c4++) {
    const int s = qs % NSL;
    mbwait(full + s * 8, (qs / NSL) & 1);
    qs++;
    const uint32_t sb = sbase + s * GSB;
    uint4 wn = lds128(sb + ASB + wofs + lane * 16);
    uint32_t sn = lds16(sb + ASB + wofs + 512 + lane * 2);
#pragma unroll
    for (int cc = 0; cc < WCH; cc++) {
      const uint32_t xa = sb + cc * XN(N);
      const uint4 w = wn;
      const uint32_t s16 = sn;
      if (cc + 1 < WCH) {
        wn = lds128(sb + ASB + wofs + (cc + 1) * WREC + lane * 16);
        sn = lds16(sb + ASB + wofs + (cc + 1) * WREC + 512 + lane * 2);
      }
      uint32_t sA, sB;
      scale_pair(s16, sA, sB);
      uint32_t bf[NT][2][4];
#pragma unroll
      for (int i = 0; i < NT; i++)
#pragma unroll
        for (int hh = 0; hh < 2; hh++) ldsm4(xa + (i * 8 + lr) * 128 + (((hh * 4 + lm) ^ lr) << 4), bf[i][hh]);
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
      for (int j = 0; j < 4; j++) {
        uint32_t a[4];
        dequant(a, ww[j], sA, sB);
#pragma unroll
        for (int i = 0; i < NT; i++)
          mma(acc + i * 4, a[0], a[1], a[2], a[3], bf[i][j >> 1][(j & 1) * 2], bf[i][j >> 1][(j & 1) * 2 + 1]);
      }
    }
    mbarrive(empty + s * 8);
  }
  epilogue<N, BIG>(p, sm, list, acc, h0, (RBU(h0) + (wid >> 3)) * TPU + (wid & 7), lane, STGA);
  mbarrive(empty + DNO);
}

SGL_DEVICE void decode(const Sm* sm, int u, int& g, int& e, int& rb, int& ps, int& k) {
  while (sm->segst[k + 1] <= u) k++;
  const int code = sm->segk[k];
  g = code >> 6; e = sm->act[code & 63];
  const int np = sm->np[e];
  const int v = u - sm->segst[k];
  if (np == 1) { ps = 0; rb = v; } else { ps = v % np; rb = v / np; }
}

template <bool BIG>
__global__ void __launch_bounds__(NTH, 1) moe_x(P p, const uint8_t* metadata) {
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31;
  const int wid = __shfl_sync(0xffffffffu, tid >> 5, 0);
  Sm* sm = (Sm*)(smem + SMO);
  uint16_t* list = (uint16_t*)(sm + 1);
  const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
  const uint32_t full = sbase + RING, empty = full + NSL * 8;
  if (tid < NSL) { mbinit(full + tid * 8, 1); mbinit(empty + tid * 8, NCW * 32); }
  if (tid == NSL) mbinit(empty + DNO, NCW * 32);
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
  int u = 0, nx = 0, pvc = -1;
  if (tid == NCW * 32) u = blockIdx.x;
  const RouteMeta* meta = (const RouteMeta*)metadata;
  if (tid < NSLOT) {
    sm->cnt[tid] = meta->cnt[tid]; sm->off[tid] = meta->off[tid];
    sm->np[tid] = meta->np[tid]; sm->npad[tid] = meta->npad[tid];
    sm->xoff[tid] = meta->xoff[tid];
    sm->act[tid] = meta->act[tid];
  }
  if (tid < 2 * NSLOT + 1) sm->segst[tid] = meta->segst[tid];
  if (tid < 2 * NSLOT) sm->segk[tid] = meta->segk[tid];
  if (tid == 0) { sm->nseg = meta->nseg; sm->na = meta->na; sm->ntot = meta->ntot; sm->nw2 = meta->nw2; }
  __syncthreads();
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  const int ntot = sm->ntot;
  if (wid == NCW) {
    u = __shfl_sync(0xffffffffu, u, 0);
    unsigned long long depok = 0;
    int sq = 0;
    int sl4 = 0; uint32_t pa4 = 1;
    uint64_t pol0;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol0));
    int k0 = 0;
    for (; u < ntot;) {
      int g, e, rb, ps;
      decode(sm, u, g, e, rb, ps, k0);
      const int ntok = min(TPX, sm->cnt[e] - ps * TPX), rows = (ntok + 7) & ~7;
      const int binr = PADB(rows);
      const uint8_t* wsrc = (g ? p.w2 + ((size_t)e * 32 + rb * UBL) * NCH * WREC : p.w1 + ((size_t)e * 64 + rb * UBL) * NCH * WREC);
      const uint8_t* xsrc = (g ? p.ig : p.xg) + sm->xoff[e] + (size_t)ps * TPX * 128;
      const int npad = sm->npad[e];
      const bool x1 = npad == binr;
      if (g && !(depok >> e & 1)) {
        if (lane == 0) {
          const int tgt = NRB1 * sm->np[e] * NCW;
          if (ldacq(p.ctr + e) < tgt) {
            if (pvc >= 0) { mbwait(empty + DNO, (uint32_t)((sq >> 4) - 1) & 1u); red_rel(p.ctr + pvc, NCW); pvc = -1; }
            wait_count(p.ctr + e, tgt, 64);
          }
        }
        __syncwarp();
        asm volatile("fence.proxy.async.global;\n" ::: "memory");
        depok |= 1ull << e;
      }
      if (lane == 0) nx = gridDim.x + atomicAdd(p.ctr + C_Q, 1);
      const uint8_t* ws3 = wsrc; const uint8_t* xs3 = xsrc; const size_t xst3 = (size_t)WCH * npad * 128;
      for (int c = 0; c < NCH; c += WCH, sq++) {
        const int s = sl4;
        if (sq >= NSL) { mbwait(empty + s * 8, pa4); ring_fence(); }
        if (lane == 0 && c == 0) { sm->hdr[s] = Hdr{g, e, rb, ps, ntok}; __threadfence_block(); }
        const uint32_t dst = sbase + s * GSB, fb = full + s * 8;
        if (lane == 0) {
          expect_tx(fb, WCH * (x1 ? binr : rows) * 128 + WSB);
          bulk_pw(dst + ASB, ws3, fb, pol0);
          if (x1) bulk(dst, xs3, WCH * binr * 128, fb);
          else
#pragma unroll
            for (int cc = 0; cc < WCH; cc++) bulk(dst + cc * binr * 128, xsrc + (size_t)(c + cc) * npad * 128, rows * 128, fb);
        }
        ws3 += WSB; xs3 += xst3;
        if (c == NSL * WCH && lane == 0) { if (pvc >= 0) red_rel(p.ctr + pvc, NCW); pvc = g ? C_W2E + e : e; }
        if (++sl4 == NSL) { sl4 = 0; pa4 ^= 1; }
      }
      u = __shfl_sync(0xffffffffu, nx, 0);
    }
    const int s = sq % NSL;
    if (sq >= NSL) mbwait(empty + s * 8, ((sq / NSL) - 1) & 1);
    if (lane == 0) sm->hdr[s].g = -1;
    if (lane == 0) mbarrive(full + s * 8);
  } else {
    if (!BIG) { const uint16_t* sl_ = (const uint16_t*)(meta + 1);
      const int tot_ = sm->off[NLOC - 1] + sm->cnt[NLOC - 1];
      for (int i = tid; i < tot_; i += NCW * 32) list[i] = sl_[i];
      asm volatile("bar.sync 1, %0;" :: "n"(NCW * 32) : "memory"); }
    int qs = 0;
    for (;;) {
      const int s = qs % NSL;
      mbwait(full + s * 8, (qs / NSL) & 1);
      Hdr h = sm->hdr[s];
      h.g = __shfl_sync(0xffffffffu, h.g, 0);
      if (h.g < 0) break;
      const int n8 = __shfl_sync(0xffffffffu, (h.ntok + 7) >> 3, 0);
      int qq = qs;
      if (n8 <= 1) unit_ms<8, BIG>(p, sm, list, sbase, full, empty, qq, wid, lane, h);
      else if (n8 <= 2) unit<16, BIG>(p, sm, list, sbase, full, empty, qq, wid, lane, h);
      else if (n8 <= 4) unit<32, BIG>(p, sm, list, sbase, full, empty, qq, wid, lane, h);
      else unit<64, BIG>(p, sm, list, sbase, full, empty, qq, wid, lane, h);
      qs += NCH / WCH;
    }
  }
  __syncthreads();
  if (tid == NCW * 32 && pvc >= 0) red_rel(p.ctr + pvc, NCW);
  if (tid == NSL) mbinval(empty + DNO);
  if (tid < NSL) { mbinval(full + tid * 8); mbinval(empty + tid * 8); }
  if (!BIG && p.out) {
    float* ssw = (float*)smem;
    float* coef = ssw + 16 * 8;
    const bool act = tid < 512;
    const int c0 = (tid & 511) * 8;
    const int lo = p.lo;
    float w[8];
    load8(w, p.nw + c0);
    int* tkb = (int*)(ssw + 16 * 8 + 8);
    const bool ftk = p.M > gridDim.x;
    for (int tk = ftk ? (blockIdx.x < p.M ? blockIdx.x : p.M) : blockIdx.x; tk < p.M; ) {
      if (wid == 0) {
        bool l = false;
        if (lane < 8) {
          const int g = p.ids[tk * 8 + lane];
          const float twl = p.tw[tk * 8 + lane];
          l = g >= lo && g < lo + NLOC;
          coef[lane] = twl;
          if (l) { const int e = g - lo, tgt = NRB2 * sm->np[e] * NCW; wait_count(p.ctr + C_W2E + e, tgt, 32); }
        }
        const unsigned m = __ballot_sync(0xffffffffu, l);
        if (lane == 0) *(unsigned*)(coef + 8) = m;
      }
      __syncthreads();
      const unsigned live = *(const unsigned*)(coef + 8);
      uint4 yv[8];
#pragma unroll
      for (int k = 0; k < 8; k++) yv[k] = (act && ((live >> k) & 1)) ? __ldcg((const uint4*)(p.y + (size_t)(tk * 8 + k) * HD + c0)) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
      for (int k = 0; k < 8; k++) {
        float a = 0.f;
        if ((live >> k) & 1) {
          const __nv_bfloat16* h = (const __nv_bfloat16*)&yv[k];
#pragma unroll
          for (int j = 0; j < 8; j++) { const float z = __bfloat162float(h[j]) * w[j]; a += z * z; }
          a = warp_sum(a);
        }
        if (lane == 0 && act) ssw[wid * 8 + k] = a;
      }
      __syncthreads();
      if (tid < 8) {
        float sum = 0.f;
        for (int i = 0; i < 16; i++) sum += ssw[i * 8 + tid];
        float var, rs;
        asm("div.full.f32 %0, %1, 0f45800000;\n" : "=f"(var) : "f"(sum));
        asm("rsqrt.approx.ftz.f32 %0, %1;\n" : "=f"(rs) : "f"(__fadd_rn(var, p.eps)));
        coef[16 + tid] = ((live >> tid) & 1) ? rs : 0.f;
      }
      __syncthreads();
      float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int k = 0; k < 8; k++) {
        if ((live >> k) & 1) {
          const float r = coef[16 + k], s = coef[k];
          const __nv_bfloat16* h = (const __nv_bfloat16*)&yv[k];
#pragma unroll
          for (int j = 0; j < 8; j++) acc[j] = __fmaf_rn(__fmul_rn(__fmul_rn(__bfloat162float(h[j]), w[j]), r), s, acc[j]);
        }
      }
      uint4 ov;
      __nv_bfloat16* oh = (__nv_bfloat16*)&ov;
#pragma unroll
      for (int j = 0; j < 8; j++) oh[j] = __float2bfloat16(acc[j]);
      if (act) *(uint4*)(p.out + (size_t)tk * HD + c0) = ov;
      __syncthreads();
      if (ftk) {
        if (tid == 0) *tkb = gridDim.x + atomicAdd(p.ctr + C_DONE, 1);
        __syncthreads();
        tk = *tkb;
      } else tk += gridDim.x;
    }
  }
}

__global__ void __launch_bounds__(128) finalize_big(const int* lids, const float* tw, const float* nw, const uint8_t* xg, const uint8_t* metadata,
    const int* posv, __nv_bfloat16* out, int M, float eps) {
  __shared__ long long xo[NSLOT], yo[8];
  __shared__ float part[8][16], rs[8], sw[8];
  __shared__ unsigned liveS;
  const int tid = threadIdx.x, lane = tid & 31, v = tid >> 5;
  if (tid < NSLOT) xo[tid] = ((const RouteMeta*)metadata)->xoff[tid];
  __syncthreads();
  for (int tk = blockIdx.x; tk < M; tk += gridDim.x) {
    if (v == 0) {
      bool l = false;
      if (lane < 8) {
        const int e = lids[tk * 8 + lane];
        sw[lane] = tw[tk * 8 + lane];
        l = e >= 0;
        yo[lane] = l ? xo[e] + (long long)posv[tk * 8 + lane] * (HD * 2) : 0;
      }
      const unsigned m = __ballot_sync(0xffffffffu, l);
      if (lane == 0) liveS = m;
    }
    __syncthreads();
    const unsigned live = liveS;
#pragma unroll 1
    for (int k = 0; k < 8; k++) {
      if (!((live >> k) & 1)) continue;
      const __nv_bfloat16* y = (const __nv_bfloat16*)(xg + yo[k]);
      uint4 yv[4];
#pragma unroll
      for (int i = 0; i < 4; i++) yv[i] = __ldcg((const uint4*)(y + ((4 * v + i) * 32 + lane) * 8));
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int c0 = ((4 * v + i) * 32 + lane) * 8;
        float wv[8];
        load8(wv, nw + c0);
        const __nv_bfloat16* h = (const __nv_bfloat16*)&yv[i];
        float a = 0.f;
#pragma unroll
        for (int j = 0; j < 8; j++) { const float z = __bfloat162float(h[j]) * wv[j]; a += z * z; }
        a = warp_sum(a);
        if (lane == 0) part[k][4 * v + i] = a;
      }
    }
    __syncthreads();
    if (tid < 8 && ((live >> tid) & 1)) {
      float sum = 0.f;
      for (int w = 0; w < 16; w++) sum += part[tid][w];
      float var, r;
      asm("div.full.f32 %0, %1, 0f45800000;\n" : "=f"(var) : "f"(sum));
      asm("rsqrt.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(__fadd_rn(var, eps)));
      rs[tid] = r;
    }
    __syncthreads();
    float acc[4][8];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
      for (int j = 0; j < 8; j++) acc[i][j] = 0.f;
#pragma unroll 1
    for (int k = 0; k < 8; k++) {
      if (!((live >> k) & 1)) continue;
      const float r = rs[k], sk = sw[k];
      const __nv_bfloat16* y = (const __nv_bfloat16*)(xg + yo[k]);
      uint4 yv[4];
#pragma unroll
      for (int i = 0; i < 4; i++) yv[i] = __ldcg((const uint4*)(y + ((4 * v + i) * 32 + lane) * 8));
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int c0 = ((4 * v + i) * 32 + lane) * 8;
        float wv[8];
        load8(wv, nw + c0);
        const __nv_bfloat16* h = (const __nv_bfloat16*)&yv[i];
#pragma unroll
        for (int j = 0; j < 8; j++) acc[i][j] = __fmaf_rn(__fmul_rn(__fmul_rn(__bfloat162float(h[j]), wv[j]), r), sk, acc[i][j]);
      }
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
      uint4 ov;
      __nv_bfloat16* oh = (__nv_bfloat16*)&ov;
#pragma unroll
      for (int j = 0; j < 8; j++) oh[j] = __float2bfloat16(acc[i][j]);
      *(uint4*)(out + (size_t)tk * HD + ((4 * v + i) * 32 + lane) * 8) = ov;
    }
    __syncthreads();
  }
}

// Wide large-T pass: operands, K order, accumulation and epilogue are unit<>'s, so the same output bits.
#define WSL 43008
#define WNS 4
#define WCQ 35
#define WMIN 129
#define WST (256 * 128)
#define WSM ((WNS * WSL + 2 * WNS * 8 + 8 * 512 + 127) & ~127)
struct Wm { Hdr hdr[WNS]; int ts[NSLOT + 1]; Hdr sh; unsigned long long sbar[2]; };
#define WI(n) if (h.ntok <= n) witem<n>(p, sm, sbase, full, empty, qs, wid, lane, h, sfree, nst); else

template <int N>
SGL_DEVICE void witem(const P& p, const Sm* sm, uint32_t sbase, uint32_t full, uint32_t empty, int& qs, int wid, int lane, const Hdr& h, uint32_t sfree, int nst) {
  constexpr int KP = N > 128 ? 1 : 2;
  float acc[N / 2];
#pragma unroll
  for (int i = 0; i < N / 2; i++) acc[i] = 0.f;
  uint32_t A[4][4];
#pragma unroll 1
  for (int c = 0; c < NCH; c += KP) {
    const int s = qs % WNS;
    mbwait(full + s * 8, (qs / WNS) & 1);
    qs++;
    const uint32_t sb = sbase + s * WSL;
#pragma unroll
    for (int k = 0; k < KP; k++) {
      const uint32_t wb = sb + 256 * 128 + k * WREC + wid * REC;
      const uint4 w = lds128(wb + lane * 16);
      uint32_t sA, sB;
      scale_pair(lds16(wb + 512 + lane * 2), sA, sB);
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
      const uint64_t dl = 0x4000004000010000ull + ((sb + k * N * 128) >> 4);
#pragma unroll
      for (int j = 0; j < 4; j++) dequant(A[j], ww[j], sA, sB);
      wg_fence();
#pragma unroll
      for (int j = 0; j < 4; j++) wg_rd<N>(acc, A[j], dl + 2 * j, c | k | j);
      wg_commit();
      wg_wait<0>();
    }
    mbarrive(empty + s * 8);
  }
  if (h.g) { epilogue<N, true>(p, sm, (const uint16_t*)sm, acc, h, h.rb * TPU + wid, lane, empty + WNS * 8 + wid * 512); return; }
  if (nst) mbwait(sfree, (nst - 1) & 1);
  const uint32_t gs = bf16x2(p.g1[h.e]);
  const int b = (kperm(wid * 8 + (lane >> 2)) & 63) * 2, t = lane & 3;
  uint8_t* stg = (uint8_t*)sm - WST;
#pragma unroll
  for (int i = 0; i < N / 8; i++)
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
      const int tok = i * 8 + 2 * t + hh;
      const float2 f = gate_up(acc[i * 4 + hh], acc[i * 4 + 2 + hh], gs);
      *(__nv_bfloat16*)(stg + tok * 128 + (((b >> 4) ^ (tok & 7)) << 4) + (b & 15)) = __float2bfloat16_rn(silu_mul(f.x, f.y));
    }
  ring_fence();
}

__global__ void __launch_bounds__(384, 1) moe_w(P p, const uint8_t* metadata) {
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem), full = sbase + WNS * WSL, empty = full + WNS * 8;
  Sm* sm = (Sm*)(smem + WSM + WST);
  Wm* wm = (Wm*)(sm + 1);
  if (tid < WNS) { mbinit(full + tid * 8, 1); mbinit(empty + tid * 8, 256); }
  const uint32_t sfull = (uint32_t)__cvta_generic_to_shared(wm->sbar), sfree = sfull + 8;
  if (tid == WNS) { mbinit(sfull, 1); mbinit(sfree, 1); }
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const RouteMeta* meta = (const RouteMeta*)metadata;
  if (tid < NSLOT) { sm->cnt[tid] = meta->cnt[tid]; sm->npad[tid] = meta->npad[tid]; sm->xoff[tid] = meta->xoff[tid]; }
  if (tid == NSLOT) {
    int t = 0;
    for (int i = 0; i <= NSLOT; i++) { wm->ts[i] = t; if (i < NSLOT && meta->cnt[i] >= WMIN) t += (meta->cnt[i] + 255) >> 8; }
  }
  __syncthreads();
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  const int T = wm->ts[NSLOT];
  if (tid >= 256) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (tid == 256) {
      int u = blockIdx.x, sq = 0;
      unsigned long long depok = 0;
      while (u < 96 * T) {
        const int g = u >= 64 * T, v = g ? u - 64 * T : u, nb = g ? 32 : 64;
        int i = 0;
        while (wm->ts[i + 1] * nb <= v) i++;
        const int e = i, nt = wm->ts[i + 1] - wm->ts[i], q = v - wm->ts[i] * nb, tl = q / nb, blk = q % nb;
        const int ntok = min(256, sm->cnt[e] - tl * 256), rows = (ntok + 7) & ~7, npad = sm->npad[e];
        if (g && !(depok >> e & 1)) {
          wait_count(p.ctr + e, 64 * nt, 64);
          asm volatile("fence.proxy.async.global;\n" ::: "memory");
          depok |= 1ull << e;
        }
        const int nx = gridDim.x + atomicAdd(p.ctr + WCQ, 1);
        const uint8_t* ws = (g ? p.w2 : p.w1) + ((size_t)e * nb + (blk & ~1)) * NCH * WREC + (blk & 1) * WCH * WREC;
        const uint8_t* xs = (g ? p.ig : p.xg) + sm->xoff[e] + (size_t)tl * 256 * 128;
        const int kp = ntok > 128 ? 1 : 2, nw = ntok > 64 ? (ntok + 31) & ~31 : 64;
        for (int c = 0; c < NCH; c += kp, sq++) {
          const int s = sq % WNS;
          if (sq >= WNS) { mbwait(empty + s * 8, (sq / WNS - 1) & 1); ring_fence(); }
          if (c == 0) { wm->hdr[s] = Hdr{g, e, blk, tl * (256 / TPX), ntok}; __threadfence_block(); }
          const uint32_t dst = sbase + s * WSL, fb = full + s * 8;
          expect_tx(fb, kp * (rows * 128 + WREC));
          for (int k = 0; k < kp; k++) bulk(dst + k * nw * 128, xs + (size_t)(c + k) * npad * 128, rows * 128, fb);
          bulk(dst + 256 * 128, ws + ((c >> 2) * UBL * WCH + (c & 3)) * WREC, kp * WREC, fb);
        }
        u = nx;
      }
      const int s = sq % WNS;
      if (sq >= WNS) mbwait(empty + s * 8, (sq / WNS - 1) & 1);
      wm->hdr[s].g = -1;
      mbarrive(full + s * 8);
    }
    if (tid == 288) {
      for (int n = 0;; n++) {
        mbwait(sfull, n & 1);
        const Hdr hs = wm->sh;
        if (hs.g < 0) break;
        asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;\ncp.async.bulk.commit_group;\ncp.async.bulk.wait_group 0;\nfence.proxy.async.global;\n"
            :: "l"(p.ig + sm->xoff[hs.e] + ((size_t)hs.rb * sm->npad[hs.e] + hs.ps * TPX) * 128), "r"(sbase + WSM), "r"(((hs.ntok + 7) & ~7) * 128) : "memory");
        red_rel(p.ctr + hs.e, 1);
        mbarrive(sfree);
      }
    }
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
    int qs = 0, nst = 0;
    for (;;) {
      const int s = qs % WNS;
      mbwait(full + s * 8, (qs / WNS) & 1);
      const Hdr h = wm->hdr[s];
      if (h.g < 0) break;
      WI(64) WI(96) WI(128) WI(160) WI(192) WI(224) witem<256>(p, sm, sbase, full, empty, qs, wid, lane, h, sfree, nst);
      asm volatile("bar.sync 1, 256;" ::: "memory");
      if (!h.g) {
        if (tid == 0) { wm->sh = h; __threadfence_block(); mbarrive(sfull); }
        nst++;
      }
    }
    if (tid == 0) { if (nst) mbwait(sfree, (nst - 1) & 1); wm->sh.g = -1; __threadfence_block(); mbarrive(sfull); }
  }
  __syncthreads();
  if (tid < WNS) { mbinval(full + tid * 8); mbinval(empty + tid * 8); }
}

#define MAX_DEVICES 64
struct DevState { int grid; uint32_t sb; int big; };
static DevState g_dev[MAX_DEVICES];
__global__ void sb_probe(uint32_t* o) {
  extern __shared__ __align__(1024) uint8_t smem[];
  if (threadIdx.x == 0) o[blockIdx.x] = (uint32_t)__cvta_generic_to_shared(smem);
}
static size_t smem_x(int M) { return (size_t)SMO + sizeof(Sm) + (size_t)M * 8 * 2 + 1024; }
static size_t smem_w() { return WSM + WST + sizeof(Sm) + sizeof(Wm); }
static void moe_check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) TVM_FFI_THROW(RuntimeError) << "moe_x " << what << ": " << cudaGetErrorString(e);
}
static const DevState& dev_state() {
  int dev;
  moe_check(cudaGetDevice(&dev), "device");
  if (dev < 0 || dev >= MAX_DEVICES) TVM_FFI_THROW(RuntimeError) << "moe_x: device " << dev << " out of range";
  return g_dev[dev];
}

}

inline int muse_spark_moe_x1_setup() {
  using namespace muse_spark_moe_x1;
  int dev, mx, grid;
  moe_check(cudaGetDevice(&dev), "device");
  if (dev < 0 || dev >= MAX_DEVICES) return 0;
  DevState& ds = g_dev[dev];
  moe_check(cudaDeviceGetAttribute(&mx, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev), "smem limit");
  moe_check(cudaDeviceGetAttribute(&grid, cudaDevAttrMultiProcessorCount, dev), "SM count");
  if (smem_x(MAX_TOKENS) > (size_t)mx || grid > 1024) return 0;
  auto smem_attr = [](auto* f, int n) {
    moe_check(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, n), "smem attribute");
  };
  smem_attr(moe_x<false>, mx);
  smem_attr(moe_x<true>, mx);
  smem_attr(sb_probe, mx);
  smem_attr(xgather<NTH, 1>, mx - 4096);
  smem_attr(xgather<512, 2>, mx - 4096);
  int active = 0;
  moe_check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, moe_x<false>, NTH, smem_x(MAX_TOKENS)), "occupancy");
  if (active < 1) return 0;
  moe_check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, moe_x<true>, NTH, smem_x(0)), "occupancy");
  ds.big = active >= 1;
  smem_attr(moe_w, mx);
  moe_check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, moe_w, 384, smem_w()), "occupancy");
  if (ds.big && active >= 1 && smem_w() <= (size_t)mx) ds.big = 2;
  uint32_t* po = nullptr;
  static uint32_t ph[1024];
  moe_check(cudaMalloc(&po, grid * sizeof(uint32_t)), "probe alloc");
  sb_probe<<<grid, NTH, smem_x(MAX_TOKENS)>>>(po);
  moe_check(cudaGetLastError(), "probe launch");
  moe_check(cudaDeviceSynchronize(), "probe wait");
  moe_check(cudaMemcpy(ph, po, grid * sizeof(uint32_t), cudaMemcpyDeviceToHost), "probe copy");
  moe_check(cudaFree(po), "probe free");
  for (int i = 1; i < grid; i++)
    if (ph[i] != ph[0]) return 0;
  ds.sb = ph[0];
  ds.grid = grid;
  return 1 + ds.big;
}

namespace muse_spark_moe_x1 {
template <bool BIG>
static void launch_moe_x(P& p, const uint8_t* meta, size_t smem, cudaStream_t st, const DevState& ds, bool wide = false) {
  for (int b_ = 0; b_ < DTN; b_++)
    for (int s_ = 0; s_ < NSL; s_++)
      for (int q_ = 0; q_ < 16; q_++)
        p.dt[b_][s_][q_] = 0x4000004000000000ull | (unsigned long long)(((ds.sb + s_ * GSB) >> 4) + 0x10000u + (((q_ >> 2) * XN(8 << b_) + (q_ & 3) * 32) >> 4));
  cudaLaunchConfig_t c = {};
  c.gridDim = dim3(ds.grid);
  c.blockDim = dim3(wide ? 384 : NTH);
  c.dynamicSmemBytes = wide ? smem_w() : smem;
  c.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  c.attrs = at;
  c.numAttrs = 1;
  moe_check(wide ? cudaLaunchKernelEx(&c, moe_w, p, meta) : cudaLaunchKernelEx(&c, moe_x<BIG>, p, meta), "launch");
}
}

inline void muse_spark_moe_x1_run(int64_t x, int64_t ids, int64_t tw, int64_t w1, int64_t w2, int64_t g1, int64_t g2,
    int64_t nw, int64_t rank, int64_t xg, int64_t ig, int64_t y, int64_t ctr, int64_t meta,
    int64_t local_ids, int64_t out, int64_t M_, int64_t lo, double eps, int64_t stream,
    int64_t pre_w, double pre_eps) {
  using namespace muse_spark_moe_x1;
  const int M = (int)M_;
  const DevState& ds = dev_state();
  if (ds.grid == 0 || M < 1 || M > MAX_TOKENS) TVM_FFI_THROW(RuntimeError) << "moe_x: bad launch, M=" << M;
  const cudaStream_t st = (cudaStream_t)stream;
  const int* idp = (const int*)ids;
  const int nr = M > ds.grid ? 2 : 1;
  auto* gather = nr == 2 ? xgather<512, 2> : xgather<NTH, 1>;
  gather<<<(M + nr - 1) / nr, nr == 2 ? 512 : NTH, sizeof(Sm) + (size_t)M * 8 * 3 + (pre_w ? HD * (4 + 2 * nr) + 256 : 0), st>>>((const __nv_bfloat16*)x, idp,
      M, (const int*)rank, (uint8_t*)xg, (uint8_t*)meta, (int*)local_ids, (int*)ctr, (const float*)pre_w, (float)pre_eps);
  moe_check(cudaGetLastError(), "gather launch");
  P p{(const uint8_t*)w1, (const uint8_t*)w2, (const float*)g1, (const float*)g2, (const uint8_t*)xg, (uint8_t*)ig, idp,
      (const float*)tw, (const float*)nw, (__nv_bfloat16*)y, (__nv_bfloat16*)out, (int*)ctr, M, (int)lo, (float)eps};
  launch_moe_x<false>(p, (const uint8_t*)meta, smem_x(M), st, ds);
}

inline void muse_spark_moe_x1_run_big(int64_t x, int64_t ids, int64_t tw, int64_t w1, int64_t w2, int64_t g1, int64_t g2,
    int64_t nw, int64_t rank, int64_t xg, int64_t ig, int64_t ctr, int64_t meta, int64_t blk,
    int64_t local_ids, int64_t pos, int64_t out, int64_t M_, int64_t lo, double eps, int64_t stream,
    int64_t pre_w, double pre_eps, int64_t wide, int64_t peer_rows, int64_t t0, int64_t rep, int64_t rkb) {
  using namespace muse_spark_moe_x1;
  const int M = (int)M_;
  const DevState& ds = dev_state();
  if (ds.big == 0 || M < 1 || M > MAX_LARGE_T_TOKENS) TVM_FFI_THROW(RuntimeError) << "moe_x: bad large-T launch, M=" << M;
  const cudaStream_t st = (cudaStream_t)stream;
  const int R = M * 8, nb = (R + RPB - 1) / RPB;
  const int* idp = (const int*)ids;
  const int* rk = (const int*)rank;
  const int* rp = (const int*)rep;
  route_count<<<nb, RPB, 0, st>>>(idp, R, rk, (int*)blk, rp);
  const bool wd = wide && ds.big == 2;
  route_scan<<<1, RPB, 0, st>>>((int*)blk, nb, (uint8_t*)meta, (int*)ctr, wd ? WMIN : 1 << 30, rp, rk);
  route_place<<<nb, RPB, 0, st>>>(idp, R, rk, (const int*)blk, (int*)local_ids, (int*)pos, rp, (const uint8_t*)meta, (uint8_t*)rkb);
  xgather_big<<<(M + 7) / 8, 256, 0, st>>>((const __nv_bfloat16*)x, M, (uint8_t*)xg, (const uint8_t*)meta, (const int*)local_ids,
      (const int*)pos, (const float*)pre_w, (float)pre_eps, (int)peer_rows, (int)t0);
  moe_check(cudaGetLastError(), "large-T gather launch");
  P p{(const uint8_t*)w1, (const uint8_t*)w2, (const float*)g1, (const float*)g2, (const uint8_t*)xg, (uint8_t*)ig, idp,
      (const float*)tw, (const float*)nw, (__nv_bfloat16*)xg, nullptr, (int*)ctr, M, (int)lo, (float)eps};
  launch_moe_x<true>(p, (const uint8_t*)meta, smem_x(0), st, ds);
  if (wd) launch_moe_x<true>(p, (const uint8_t*)meta, 0, st, ds, true);
  finalize_big<<<M < ds.grid * 16 ? M : ds.grid * 16, 128, 0, st>>>((const int*)local_ids, (const float*)tw, (const float*)nw, (const uint8_t*)xg,
      (const uint8_t*)meta, (const int*)pos, (__nv_bfloat16*)out, M, (float)eps);
  moe_check(cudaGetLastError(), "large-T finalize launch");
}

}
