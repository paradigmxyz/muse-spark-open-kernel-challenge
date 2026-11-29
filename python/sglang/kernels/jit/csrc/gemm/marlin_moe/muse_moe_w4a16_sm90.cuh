#pragma once

#include <sgl_kernel/distributed/communicator.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cstdint>

namespace sglang::muse_moe_w4a16 {

using u32 = uint32_t;
using u16 = uint16_t;
using u64 = uint64_t;
using sglang::device::distributed::Counter;
using sglang::host::distributed::CommunicatorRef;
#define SGL_MOE_DEVI __device__ __forceinline__

struct __align__(16) StageInfo { int item, phase, tile, rb, ks, st, last, n, p0, e, pad0, pad1; };

struct Params {
  const u16* x; const int* local_ids; const float* topk_w; int M;
  const u32* w13; const unsigned char* s13; const float* gs13_gate; const float* gs13_up;
  const u32* w2; const unsigned char* s2; const float* gs2; const float* nw1;
  u16* inter; float* ypart; u16* out; int* ctr; int pmax; u16* xs; float* ssq; float eps;
  uint8_t* ar_ws_local;
  uint8_t* ar_ws_mc;
  Counter* ar_counter;
  u32 ar_num_counters;
  u32 ar_slot_bytes;
  u32 ar_half_bytes;
  u32 ar_rank;
  u32 ar_world;
  const int4* g_tiles;
  const u16* g_pair_tok;
  const int* g_pair_idx;
  const int* g_meta;
  u16* y_bf16;
  const u32* w13c; const unsigned char* s13c; const u32* w2c; const unsigned char* s2c;
  const float* gs13_gate_c; const float* gs13_up_c; const float* gs2_c;
  int ne;        // local expert ids in use (combine bound)
  int meta_ofs;  // index of the per-expert pair offsets in g_meta (64 for L256, 32 for the 64-token large-M path)
  const u16* fc_x[8]; u16* fc_slot[8]; int* fc_flag[8]; int* fc_epoch[8]; int* fc_state; int fc_rows;
  int fc_own;
  const int* dr_gids; const int* dr_table; int dr_nrep; int dr_rank; int dr_k;
  const u32* dr_w13; const unsigned char* dr_s13; const u32* dr_w2; const unsigned char* dr_s2; const float* dr_gs;
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define SGL_MUSE_MOE_SM90A 1
#endif

__constant__ u32 c_moe_shl[2] = {16u, 64u};

#ifdef SGL_MUSE_MOE_SM90A

SGL_MOE_DEVI u32 smem_addr(const void* p) { return static_cast<u32>(__cvta_generic_to_shared(p)); }
SGL_MOE_DEVI float u2f(u32 x) { return __uint_as_float(x); }
SGL_MOE_DEVI void mbar_init(u32 bar, u32 count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory"); }
SGL_MOE_DEVI void mbar_arrive_tx(u32 bar, u32 bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory"); }
SGL_MOE_DEVI void mbar_arrive(u32 bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory"); }
SGL_MOE_DEVI bool mbar_try(u32 bar, u32 parity) {
  u32 ok; asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(ok) : "r"(bar), "r"(parity) : "memory"); return ok != 0;
}
SGL_MOE_DEVI bool mbar_try_s(u32 bar, u32 parity) {
  u32 ok; asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, 1000000; selp.u32 %0, 1, 0, p; }" : "=r"(ok) : "r"(bar), "r"(parity) : "memory"); return ok != 0;
}
SGL_MOE_DEVI void mbar_wait(u32 bar, u32 parity) { while (!mbar_try(bar, parity)) {} }
SGL_MOE_DEVI void mbar_sleep(u32 bar, u32 parity) { while (!mbar_try_s(bar, parity)) {} }
SGL_MOE_DEVI void bulk_g2s(u32 dst, const void* src, u32 bytes, u32 bar, u64 pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
SGL_MOE_DEVI u64 policy_evict_first() { u64 p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
SGL_MOE_DEVI u64 policy_evict_last() { u64 p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p; }
SGL_MOE_DEVI int ld_acquire(const int* p) { int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
SGL_MOE_DEVI void red_release_add(int* p, int v) { asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory"); }
SGL_MOE_DEVI void consumer_sync() { asm volatile("bar.sync 1, 256;" ::: "memory"); }
SGL_MOE_DEVI u32 bmul2(u32 a, u32 b) { u32 d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
SGL_MOE_DEVI u16 f2bf(float f) { u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f)); return r; }
SGL_MOE_DEVI float bf16_round(float f) { return u2f(static_cast<u32>(f2bf(f)) << 16); }

SGL_MOE_DEVI bool vector_pending(uint4 raw) {
  return (raw.x & 0xffffu) == 0 || (raw.x >> 16) == 0 ||
         (raw.y & 0xffffu) == 0 || (raw.y >> 16) == 0 ||
         (raw.z & 0xffffu) == 0 || (raw.z >> 16) == 0 ||
         (raw.w & 0xffffu) == 0 || (raw.w >> 16) == 0;
}

SGL_MOE_DEVI void clear_pos_zero_bf16x8(uint4& raw) {
  u32* w = reinterpret_cast<u32*>(&raw);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if ((w[j] & 0xffffu) == 0) w[j] |= 0x8000u;
    if ((w[j] >> 16) == 0) w[j] |= 0x80000000u;
  }
}
SGL_MOE_DEVI void mma16816(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

SGL_MOE_DEVI u32 scale_pair(u32 b) {
  float f = u2f(((b & 0x80u) << 24) | ((b & 0x7Fu) << 20));
  f = f * 6.6461399789245794e35f * 6.6461399789245794e35f;
  u32 r; asm("cvt.rn.bf16x2.f32 %0, %1, %1;" : "=r"(r) : "f"(f)); return r;
}
template <int K> SGL_MOE_DEVI u32 scale_of(u32 w) { return scale_pair((w >> (8 * K)) & 0xFFu); }

#define SGL_M_BF 0x81C081C0u
SGL_MOE_DEVI u32 rotl(u32 x, u32 r) { u32 d; asm("shf.l.wrap.b32 %0, %1, %1, %2;" : "=r"(d) : "r"(x), "r"(r)); return d; }
SGL_MOE_DEVI void dequant(u32 q, u32 sg, u32 sg8, u32& a0, u32& a1, u32& a2, u32& a3) {
  u32 o0 = q & SGL_M_BF, o1 = (q * c_moe_shl[0]) & SGL_M_BF, o2 = rotl(q, 10) & SGL_M_BF;
  u32 o3 = ((q * c_moe_shl[1]) & 0x80C080C0u) | (rotl(q, 14) & 0x01000100u);
  a0 = bmul2(o0, sg); a1 = bmul2(o1, sg8); a2 = bmul2(o2, sg); a3 = bmul2(o3, sg8);
}

SGL_MOE_DEVI u64 wg_desc(u32 saddr) { return (u64)((saddr & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)(1024 >> 4) << 32) | ((u64)1 << 62); }
SGL_MOE_DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
SGL_MOE_DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> SGL_MOE_DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }

template <int NT> SGL_MOE_DEVI void wgmma_n24(float (&acc)[NT][4], const u32* a, u64 desc) {
  asm volatile(
      "{ .reg .pred p; setp.ne.b32 p, 1, 0; "
      "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, p, 1, 1, 0; }"
      : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]),
        "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]),
        "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int NT> SGL_MOE_DEVI void wgmma_n32(float (&acc)[NT][4], const u32* a, u64 desc) {
  asm volatile(
      "{ .reg .pred p; setp.ne.b32 p, 1, 0; "
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
      "{%16,%17,%18,%19}, %20, p, 1, 1, 0; }"
      : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]),
        "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]),
        "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]),
        "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int NT> SGL_MOE_DEVI void wgmma_n40(float (&acc)[NT][4], const u32* a, u64 desc) {
  asm volatile(
      "{ .reg .pred p; setp.ne.b32 p, 1, 0; "
      "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, "
      "{%20,%21,%22,%23}, %24, p, 1, 1, 0; }"
      : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]),
        "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]),
        "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]),
        "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]),
        "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int NT> SGL_MOE_DEVI void wgmma_n48(float (&acc)[NT][4], const u32* a, u64 desc) {
  asm volatile(
      "{ .reg .pred p; setp.ne.b32 p, 1, 0; "
      "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, "
      "{%24,%25,%26,%27}, %28, p, 1, 1, 0; }"
      : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]),
        "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]),
        "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]),
        "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]),
        "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]),
        "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int NT> SGL_MOE_DEVI void wgmma_n56(float (&acc)[NT][4], const u32* a, u64 desc) {
  asm volatile(
      "{ .reg .pred p; setp.ne.b32 p, 1, 0; "
      "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,"
      "%20,%21,%22,%23,%24,%25,%26,%27}, {%28,%29,%30,%31}, %32, p, 1, 1, 0; }"
      : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]),
        "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]),
        "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]),
        "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]),
        "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]),
        "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]),
        "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int NT> SGL_MOE_DEVI void wgmma_n64(float (&acc)[NT][4], const u32* a, u64 desc) {
  asm volatile(
      "{ .reg .pred p; setp.ne.b32 p, 1, 0; "
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,"
      "%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0; }"
      : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]),
        "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]),
        "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]),
        "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]),
        "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]),
        "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]),
        "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3]),
        "+f"(acc[7][0]), "+f"(acc[7][1]), "+f"(acc[7][2]), "+f"(acc[7][3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int NT> SGL_MOE_DEVI void pin_acc(float (&acc)[2][NT][4]) {
#pragma unroll
  for (int a = 0; a < 2; ++a)
#pragma unroll
    for (int b = 0; b < NT; ++b)
#pragma unroll
      for (int c = 0; c < 4; ++c) asm volatile("" : "+f"(acc[a][b][c]) :: "memory");
}

template <int NT, int NTL>
SGL_MOE_DEVI void stage_compute_wg(float (&acc)[2][NT][4], const unsigned char* wbase, const unsigned char* sclb, u32 xaddr, int T) {
  uint4 qw[2][4];
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    qw[0][kk] = *reinterpret_cast<const uint4*>(wbase + kk * 512);
    qw[1][kk] = *reinterpret_cast<const uint4*>(wbase + 2048 + kk * 512);
  }
  const uint2 sv0 = *reinterpret_cast<const uint2*>(sclb), sv1 = *reinterpret_cast<const uint2*>(sclb + 256);
  u32 A[2][2][4][4];
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    const uint4 q0 = qw[0][kk], q1 = qw[1][kk];
    const u32 sw0 = kk < 2 ? sv0.x : sv0.y, sw1 = kk < 2 ? sv1.x : sv1.y;
    const u32 sg0 = (kk & 1) ? scale_of<2>(sw0) : scale_of<0>(sw0), sg80 = (kk & 1) ? scale_of<3>(sw0) : scale_of<1>(sw0);
    const u32 sg1 = (kk & 1) ? scale_of<2>(sw1) : scale_of<0>(sw1), sg81 = (kk & 1) ? scale_of<3>(sw1) : scale_of<1>(sw1);
    u32(&Ab)[2][4][4] = A[kk & 1];
    dequant(q0.x, sg0, sg80, Ab[0][0][0], Ab[0][0][1], Ab[0][0][2], Ab[0][0][3]);
    dequant(q0.y, sg0, sg80, Ab[0][1][0], Ab[0][1][1], Ab[0][1][2], Ab[0][1][3]);
    dequant(q0.z, sg0, sg80, Ab[0][2][0], Ab[0][2][1], Ab[0][2][2], Ab[0][2][3]);
    dequant(q0.w, sg0, sg80, Ab[0][3][0], Ab[0][3][1], Ab[0][3][2], Ab[0][3][3]);
    dequant(q1.x, sg1, sg81, Ab[1][0][0], Ab[1][0][1], Ab[1][0][2], Ab[1][0][3]);
    dequant(q1.y, sg1, sg81, Ab[1][1][0], Ab[1][1][1], Ab[1][1][2], Ab[1][1][3]);
    dequant(q1.z, sg1, sg81, Ab[1][2][0], Ab[1][2][1], Ab[1][2][2], Ab[1][2][3]);
    dequant(q1.w, sg1, sg81, Ab[1][3][0], Ab[1][3][1], Ab[1][3][2], Ab[1][3][3]);
    wg_fence();
    const u64 d0 = wg_desc(xaddr + kk * T * 128);
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) {
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        if constexpr (NTL == 3) wgmma_n24<NT>(acc[r], Ab[r][jj], d0 + 2 * jj);
        else if constexpr (NTL == 4) wgmma_n32<NT>(acc[r], Ab[r][jj], d0 + 2 * jj);
        else if constexpr (NTL == 5) wgmma_n40<NT>(acc[r], Ab[r][jj], d0 + 2 * jj);
        else if constexpr (NTL == 6) wgmma_n48<NT>(acc[r], Ab[r][jj], d0 + 2 * jj);
        else if constexpr (NTL == 7) wgmma_n56<NT>(acc[r], Ab[r][jj], d0 + 2 * jj);
        else wgmma_n64<NT>(acc[r], Ab[r][jj], d0 + 2 * jj);
      }
    }
    wg_commit();
    wg_wait<1>();
  }
  wg_wait<0>();
  pin_acc<NT>(acc);
}

template <int NT, int NTL>
SGL_MOE_DEVI void stage_compute(float (&acc)[2][NT][4], const unsigned char* wbase, const unsigned char* sclb, const unsigned char* xbase, int XP) {
  uint4 qw[2][4];
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    qw[0][kk] = *reinterpret_cast<const uint4*>(wbase + kk * 512);
    qw[1][kk] = *reinterpret_cast<const uint4*>(wbase + 2048 + kk * 512);
  }
  const uint2 sv0 = *reinterpret_cast<const uint2*>(sclb), sv1 = *reinterpret_cast<const uint2*>(sclb + 256);
  uint4 bx[2][NTL][2];
#pragma unroll
  for (int nt = 0; nt < NTL; ++nt) {
    const unsigned char* xp = xbase + nt * 8 * XP;
    bx[0][nt][0] = *reinterpret_cast<const uint4*>(xp);
    bx[0][nt][1] = *reinterpret_cast<const uint4*>(xp + 16);
  }
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    if (kk < 3) {
#pragma unroll
      for (int nt = 0; nt < NTL; ++nt) {
        const unsigned char* xp = xbase + nt * 8 * XP + (kk + 1) * 128;
        bx[(kk + 1) & 1][nt][0] = *reinterpret_cast<const uint4*>(xp);
        bx[(kk + 1) & 1][nt][1] = *reinterpret_cast<const uint4*>(xp + 16);
      }
    }
    const uint4 q0 = qw[0][kk], q1 = qw[1][kk];
    const u32 sw0 = kk < 2 ? sv0.x : sv0.y, sw1 = kk < 2 ? sv1.x : sv1.y;
    const u32 sg0 = (kk & 1) ? scale_of<2>(sw0) : scale_of<0>(sw0), sg80 = (kk & 1) ? scale_of<3>(sw0) : scale_of<1>(sw0);
    const u32 sg1 = (kk & 1) ? scale_of<2>(sw1) : scale_of<0>(sw1), sg81 = (kk & 1) ? scale_of<3>(sw1) : scale_of<1>(sw1);
    u32 A[2][4][4];
    dequant(q0.x, sg0, sg80, A[0][0][0], A[0][0][1], A[0][0][2], A[0][0][3]);
    dequant(q0.y, sg0, sg80, A[0][1][0], A[0][1][1], A[0][1][2], A[0][1][3]);
    dequant(q0.z, sg0, sg80, A[0][2][0], A[0][2][1], A[0][2][2], A[0][2][3]);
    dequant(q0.w, sg0, sg80, A[0][3][0], A[0][3][1], A[0][3][2], A[0][3][3]);
    dequant(q1.x, sg1, sg81, A[1][0][0], A[1][0][1], A[1][0][2], A[1][0][3]);
    dequant(q1.y, sg1, sg81, A[1][1][0], A[1][1][1], A[1][1][2], A[1][1][3]);
    dequant(q1.z, sg1, sg81, A[1][2][0], A[1][2][1], A[1][2][2], A[1][2][3]);
    dequant(q1.w, sg1, sg81, A[1][3][0], A[1][3][1], A[1][3][2], A[1][3][3]);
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

SGL_MOE_DEVI void decode_item(int item, int ntiles, int B1, int B2, int& phase, int& tile, int& idx) {
  const int n1 = ntiles * B1;
  if (item < n1) { phase = 1; tile = item / B1; idx = item - tile * B1; }
  else { phase = 2; tile = (item - n1) / B2; idx = item - n1 - tile * B2; }
}
SGL_MOE_DEVI void decode_item2(int item, int ntiles, int tsplit, int NRB1, int NRB2, int KS2, int KSX, int& phase, int& tile, int& rb, int& ks, int& kss) {
  const int n1 = ntiles * NRB1;
  if (item < n1) { phase = 1; tile = item / NRB1; rb = item - tile * NRB1; ks = 0; kss = 1; return; }
  phase = 2;
  int j = item - n1;
  const int na = tsplit * NRB2 * KS2;
  if (j < na) { kss = KS2; tile = j / (NRB2 * KS2); j -= tile * NRB2 * KS2; }
  else { kss = KSX; j -= na; const int t2 = j / (NRB2 * KSX); j -= t2 * NRB2 * KSX; tile = tsplit + t2; }
  rb = j / kss; ks = j - rb * kss;
}

template <int RW, int NT, int KS2, int NS, int MW>
__device__ __forceinline__ void moe_body(const Params& P) {
  constexpr bool LARGE_M = (MW == 0);
  constexpr int EFF_MW = LARGE_M ? 1 : MW;
  constexpr int KW = 8 / RW, RB = 32 * RW, RGS = RB / 16, KST = 256 * KW, T = 8 * NT, XP = KST * 2 + 16;
  constexpr int WB = RGS * 2048 * KW, SB = RGS * 256 * KW;
  constexpr int WGMIN = (KW == 1 && NT >= 8) ? 5 : 99;
  constexpr bool HASWG = WGMIN < 99;
  constexpr int XB = HASWG ? (T * XP > T * 512 ? T * XP : T * 512) : T * XP;
  constexpr int STAGE = HASWG ? (WB + SB + XB + 1023) / 1024 * 1024 : (WB + SB + XB + 127) / 128 * 128;
  constexpr int RED = (KW - 1) * RW * 1024 * NT, NRB1 = 8192 / RB, NRB2 = 4096 / RB, ST1 = 16 / KW;
  constexpr int MAXP = EFF_MW * 32 * 8, MAXT = 32 + MAXP / T;
  constexpr int KSX = LARGE_M ? 1 : (KW == 1 ? 4 : KS2), KSM = KSX > KS2 ? KSX : KS2;
  constexpr bool TILEDONE = KW <= 2, SSQ = (!LARGE_M && NT == 1), GATHER = NT >= 4;
  constexpr int NSIG = 4;

  extern __shared__ __align__(128) unsigned char smem[];
  u64* bars = reinterpret_cast<u64*>(smem);
  u64* epi = reinterpret_cast<u64*>(smem + 64);
  u64* sfree = reinterpret_cast<u64*>(smem + 96);
  StageInfo* info = reinterpret_cast<StageInfo*>(smem + 128);
  int2* sinfo = reinterpret_cast<int2*>(smem + 320);
  int* scal = reinterpret_cast<int*>(smem + 352);
  int* ftile = reinterpret_cast<int*>(smem + 416);
  int* off = reinterpret_cast<int*>(smem + 544);
  u64* rdy = reinterpret_cast<u64*>(smem + 672);
  int* s_last_cta = reinterpret_cast<int*>(smem + 752);
  float* gsm = reinterpret_cast<float*>(smem + 768);
  u32* bm = reinterpret_cast<u32*>(smem + 1152);
  int* wpre = reinterpret_cast<int*>(bm + 32 * EFF_MW);
  int4* smem_tiles = reinterpret_cast<int4*>(wpre + 32 * EFF_MW);
  u16* smem_pair_tok = reinterpret_cast<u16*>(smem_tiles + MAXT);
  signed char* lid = reinterpret_cast<signed char*>(smem_pair_tok + MAXP);
  constexpr int ROUTE_BYTES = LARGE_M ? 0 : ((32 * EFF_MW * 8 + MAXT * 16 + MAXP * 3 + 127) / 128 * 128);
  unsigned char* stages = smem + (1152 + ROUTE_BYTES + (2 * RED + 127) / 128 * 128 + 1023) / 1024 * 1024;
  const int4* tiles = LARGE_M ? P.g_tiles : smem_tiles;
  const u16* pair_tok = LARGE_M ? P.g_pair_tok : smem_pair_tok;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, M = P.M;
  if constexpr (!LARGE_M) {
    for (int i = tid; i < 32 * EFF_MW; i += blockDim.x) bm[i] = 0u;
  } else if (tid < 32) {
    off[tid] = P.g_meta[32 + tid];
    ftile[tid] = P.g_meta[64 + tid];
    if (tid < 6) scal[tid] = P.g_meta[96 + tid];
  }
  if (tid < 96) gsm[tid] = (tid < 32 ? P.gs13_gate[tid] : (tid < 64 ? P.gs13_up[tid - 32] : P.gs2[tid - 64])) * 256.f;
  signed char* s_slot = reinterpret_cast<signed char*>(smem + 680);  // local id -> decode-replica slot (-1: own expert)
  if (tid < 32) s_slot[tid] = -1;
  if (tid == 0) {
    *s_last_cta = 0;
    for (int s = 0; s < NS; ++s) { mbar_init(smem_addr(&bars[s]), 1); mbar_init(smem_addr(&bars[NS + s]), 8); }
    for (int s = 0; s < NSIG; ++s) { mbar_init(smem_addr(&epi[s]), 8); mbar_init(smem_addr(&sfree[s]), 1); }
    mbar_init(smem_addr(rdy), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  __syncthreads();

  if constexpr (!LARGE_M) {
    const int4* ids = reinterpret_cast<const int4*>(P.dr_gids ? P.dr_gids : P.local_ids);
    for (int t0 = warp * 32; t0 < EFF_MW * 32; t0 += (int)(blockDim.x / 32) * 32) {
      const int t = t0 + lane;
      u32 em = 0;
      if (t < M) {
        const int4 v0 = ids[t * 2], v1 = ids[t * 2 + 1];
        int ev[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        if (P.dr_gids) {
#pragma unroll
          for (int j = 0; j < 8; ++j) ev[j] -= P.dr_rank * 32;
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int e = ev[j];
          const bool loc = (unsigned)e < 32u;
          lid[t * 8 + j] = loc ? (signed char)e : (signed char)-1;
          em |= loc ? (1u << e) : 0u;
        }
      }
      u32 mine = 0;
#pragma unroll
      for (int e = 0; e < 32; ++e) {
        const u32 b = __ballot_sync(0xffffffffu, (em >> e) & 1u);
        if (lane == e) mine = b;
      }
      bm[lane * EFF_MW + (t0 >> 5)] = mine;
    }
    __syncthreads();

    if (warp == 0) {
      int c = 0;
      for (int w = 0; w < EFF_MW; ++w) { wpre[lane * EFF_MW + w] = c; c += __popc(bm[lane * EFF_MW + w]); }
      const int nt = (c + T - 1) / T;
      int rank = 0;
      for (int j = 0; j < 32; ++j) {
        const int cj = __shfl_sync(0xffffffffu, c, j);
        rank += (cj > c) || (cj == c && j < lane);
      }
      int2* rk = reinterpret_cast<int2*>(smem_tiles);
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
      ftile[lane] = to; off[lane] = o;
      for (int k = 0; k < nt; ++k) smem_tiles[to + k] = make_int4(lane, o + k * T, min(T, c - k * T), 0);
      int tot_t = nt, tot_p = c;
      for (int s = 16; s > 0; s >>= 1) { tot_t += __shfl_xor_sync(0xffffffffu, tot_t, s); tot_p += __shfl_xor_sync(0xffffffffu, tot_p, s); }
      __syncwarp();
      if (lane == 0) {
        const int nspl = KSX > KS2 ? min(tot_t, (int)ceilf(1.0f * gridDim.x / (NRB2 * KS2))) : 0;
        const int tsplit = tot_t - nspl;
        scal[0] = tot_t; scal[1] = NRB1 * tot_t;
        scal[2] = NRB1 * tot_t + NRB2 * KS2 * tsplit + NRB2 * KSX * nspl;
        scal[3] = tot_p; scal[4] = tsplit; scal[5] = nspl > 0 ? smem_tiles[tsplit].y : tot_p;
      }
    }
    __syncthreads();
  }

  if (warp < 8) {
    if constexpr (!LARGE_M) {
      for (int i = tid; i < M * 8; i += 256) {
        const int e = lid[i];
        if (e >= 0) {
          const int t = i >> 3;
          const u32 word = bm[e * EFF_MW + (t >> 5)];
          smem_pair_tok[off[e] + wpre[e * EFF_MW + (t >> 5)] + __popc(word & ((1u << (t & 31)) - 1u))] = (u16)t;
        }
      }
      consumer_sync();
    }
    if constexpr (GATHER) {
      const int np_all = scal[3];
      const int pb = (int)((long long)np_all * blockIdx.x / gridDim.x);
      const int pe = (int)((long long)np_all * (blockIdx.x + 1) / gridDim.x);
      int tile = 0;
      if (pb < pe && scal[0] > 1) {
        int lo_t = 0, hi_t = scal[0] - 1;
        while (lo_t < hi_t) {
          const int mid = (lo_t + hi_t + 1) >> 1;
          if (tiles[mid].y <= pb) lo_t = mid; else hi_t = mid - 1;
        }
        tile = lo_t;
      }
      for (int pg = pb; pg < pe; pg += 4) {
        uint4 val[4][2]; int tl[4], ri[4]; bool wg[4];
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
                  const int qp = lc * 8 + e2 * 2, jj = qp >> 4, pp = qp & 15;
                  v[e2] = __ldg(reinterpret_cast<const unsigned int*>(srow + c64 * 64 + 16 * ((pp & 7) >> 1) + 4 * jj + ((pp >> 3) << 1)));
                }
                val[r][h] = make_uint4(v[0], v[1], v[2], v[3]);
              } else val[r][h] = __ldg(reinterpret_cast<const uint4*>(srow) + ch);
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
                u16* dtile = P.xs + (size_t)tl[r] * (16 / KW) * T * XP / 2;
                *reinterpret_cast<uint4*>(dtile + ((size_t)(ch >> 3) * T + ri[r]) * 64 + (ch & 7) * 8) = val[r][h];
              } else {
                unsigned char* dst = reinterpret_cast<unsigned char*>(P.xs) + ((size_t)tl[r] * (16 / KW) * T + ri[r]) * XP;
                const int st = ch / (KST / 8), w = ch - st * (KST / 8);
                *reinterpret_cast<uint4*>(dst + (size_t)st * T * XP + w * 16) = val[r][h];
              }
            }
          }
        }
      }
      consumer_sync();
      if (tid == 0) red_release_add(P.ctr + 3, 1);
    }
    if (tid == 0) mbar_arrive(smem_addr(rdy));
  }

  const int ntiles = scal[0], n1 = scal[1], total = scal[2], tsplit = scal[4], psplit = scal[5];
  int *head = P.ctr, *done2 = P.ctr + 1, *cnt1 = P.ctr + 8, *cnt2 = P.ctr + 40960;

  if (warp >= 8) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 64;" ::: "memory");
    if (warp >= 10) return;
    if (warp == 8) {
      const u64 pol_w = policy_evict_first(), pol_x = policy_evict_last();
      int it = 0, item = blockIdx.x;
      bool gathered = false, routed = false;
      for (;;) {
        if (item >= total) {
          const int s = it % NS; const u32 ph = (it / NS) & 1;
          if (lane == 0) { mbar_sleep(smem_addr(&bars[NS + s]), ph ^ 1); info[s].item = -1; mbar_arrive(smem_addr(&bars[s])); }
          break;
        }
        int next;
        asm volatile("{ .reg .pred p; setp.eq.u32 p, %1, 0; @p atom.global.add.u32 %0, [%2], 1; }" : "=r"(next) : "r"(lane), "l"(head) : "memory");
        int phase, tile, rb, ks, kss;
        if constexpr (KSX == KS2) {
          int idx; decode_item(item, ntiles, NRB1, NRB2 * KS2, phase, tile, idx);
          if (phase == 1) { rb = idx; ks = 0; kss = 1; } else { rb = idx / KS2; ks = idx - rb * KS2; kss = KS2; }
        } else decode_item2(item, ntiles, tsplit, NRB1, NRB2, KS2, KSX, phase, tile, rb, ks, kss);
        const int nst = phase == 1 ? ST1 : 16 / (KW * kss);
        const int4 tl = tiles[tile];
        const int e = tl.x, p0 = tl.y, n = tl.z, nrg_tot = phase == 1 ? 512 : 256;
        const int rsl = s_slot[e];  // decode replica slot, -1 for this rank's own expert
        const unsigned char* wsrc = reinterpret_cast<const unsigned char*>(
            rsl < 0 ? (phase == 1 ? P.w13 + (size_t)e * (8192 * 512) : P.w2 + (size_t)e * (4096 * 512))
                    : (phase == 1 ? P.dr_w13 + (size_t)rsl * (8192 * 512) : P.dr_w2 + (size_t)rsl * (4096 * 512)));
        const unsigned char* ssrc = rsl < 0 ? (phase == 1 ? P.s13 + (size_t)e * (8192 * 256) : P.s2 + (size_t)e * (4096 * 256))
                                            : (phase == 1 ? P.dr_s13 + (size_t)rsl * (8192 * 256) : P.dr_s2 + (size_t)rsl * (4096 * 256));
        const int kc_item = phase == 1 ? 0 : ks * (16 / kss);
        const u16 *xrow0 = nullptr, *xrow1 = nullptr;
        u32 rmask = 0;
        for (int st = 0; st < nst; ++st, ++it) {
          const int s = it % NS; const u32 ph = (it / NS) & 1;
          unsigned char* sbase = stages + s * STAGE;
          const u32 full = smem_addr(&bars[s]);
          const int kc0 = kc_item + st * KW;
          if (lane == 0) {
            mbar_sleep(smem_addr(&bars[NS + s]), ph ^ 1);
            StageInfo& f = info[s];
            f.item = item; f.phase = phase; f.tile = tile; f.rb = rb; f.ks = ks; f.st = st;
            f.last = st == nst - 1; f.n = n; f.p0 = p0; f.e = e;
            const bool wgt = HASWG && (n + 7) / 8 >= WGMIN;
            mbar_arrive_tx(full, WB + SB + (wgt ? 4 * ((n + 7) & ~7) * 128 : (phase == 2 || GATHER ? n * XP : n * KST * 2)));
          }
          __syncwarp();
          for (int pc = lane; pc < KW * 2; pc += 32) {
            const int kw = pc >> 1;
            const size_t blk = (size_t)(kc0 + kw) * nrg_tot + rb * RGS;
            if (pc & 1) bulk_g2s(smem_addr(sbase + WB + kw * RGS * 256), ssrc + blk * 256, RGS * 256, full, pol_w);
            else bulk_g2s(smem_addr(sbase + kw * RGS * 2048), wsrc + blk * 2048, RGS * 2048, full, pol_w);
          }
          if (phase == 2) {
            u32 need = ((1u << KW) - 1u) << kc0;
            if ((rmask & need) != need) {
              rmask = __ballot_sync(0xffffffffu, lane < 16 && ld_acquire(&cnt1[tile * 16 + lane]) >= 512 / RB);
              if (lane == 0) asm volatile("fence.proxy.async.global;" ::: "memory");
            }
            if (lane == 0 && (rmask & need) != need) {
              for (int kw = 0; kw < KW; ++kw) while (ld_acquire(&cnt1[tile * 16 + kc0 + kw]) < 512 / RB) {}
              asm volatile("fence.proxy.async.global;" ::: "memory");
            }
            __syncwarp();
          }
          if (phase == 2 || GATHER) {
            if (phase == 1 && !gathered) {
              if (lane == 0) { while (ld_acquire(P.ctr + 3) < (int)gridDim.x) {} asm volatile("fence.proxy.async.global;" ::: "memory"); }
              __syncwarp(); gathered = true;
            }
            const unsigned char* xreg = reinterpret_cast<const unsigned char*>(phase == 2 ? P.inter : P.xs) + (size_t)tile * (16 / KW) * T * XP;
            if (HASWG && (n + 7) / 8 >= WGMIN) {
              if (lane < 4) bulk_g2s(smem_addr(sbase + WB + SB + lane * T * 128), xreg + ((size_t)(kc0 * 4 + lane) * T) * 128, ((n + 7) & ~7) * 128, full, pol_x);
            } else if (lane == 0) bulk_g2s(smem_addr(sbase + WB + SB), xreg + (size_t)(kc0 / KW) * T * XP, n * XP, full, pol_x);
          } else {
            if (st == 0) {
              if (!routed) { if (lane == 0) mbar_sleep(smem_addr(rdy), 0); __syncwarp(); routed = true; }
              if (lane < n) xrow0 = P.x + (size_t)pair_tok[p0 + lane] * 4096;
              if (lane + 32 < n) xrow1 = P.x + (size_t)pair_tok[p0 + lane + 32] * 4096;
            }
            if (xrow0) bulk_g2s(smem_addr(sbase + WB + SB + lane * XP), xrow0 + kc0 * 256, KST * 2, full, pol_x);
            if (xrow1) bulk_g2s(smem_addr(sbase + WB + SB + (lane + 32) * XP), xrow1 + kc0 * 256, KST * 2, full, pol_x);
          }
        }
        item = (int)gridDim.x + __shfl_sync(0xffffffffu, next, 0);
      }
      return;
    }
    if (warp == 9 && lane == 0) {
      for (int q = 0;; ++q) {
        const int j = q % NSIG;
        mbar_sleep(smem_addr(&epi[j]), (q / NSIG) & 1);
        const int2 si = sinfo[j];
        mbar_arrive(smem_addr(&sfree[j]));
        if (si.x < 0) break;
        red_release_add(si.x == 1 ? &cnt1[si.y] : (TILEDONE ? &cnt2[si.y] : done2), 1);
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 216;" ::: "memory");
  const int kw = warp % KW, rw = warp / KW, g = lane >> 2, tig = lane & 3;
  int q_item = 0;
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
  float acc[2][NT][4];
#pragma unroll
  for (int a = 0; a < 2; ++a)
#pragma unroll
    for (int b = 0; b < NT; ++b)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.f;

  int it = 0;
  for (;;) {
    int s = it % NS; u32 ph = (it / NS) & 1;
    mbar_wait(smem_addr(&bars[s]), ph);
    StageInfo f = info[s];
    if (f.item < 0) { post_signal(-1, 0, 0); break; }
    const int ntl = (f.n + 7) >> 3;
    const int nst = f.phase == 1 ? ST1 : 16 / (KW * (f.tile >= tsplit ? KSX : KS2));

#define SGL_RUN_ITEM(K) if constexpr (NT == 1) { SGL_RUN_BOT(K) } else { SGL_RUN_TOP(K) }
#define SGL_RUN_BOT(K) \
  for (int st = 0;;) { \
    const unsigned char* sbase = stages + s * STAGE; \
    const unsigned char* wbase = sbase + (kw * RGS + rw * 2) * 2048 + lane * 16; \
    const unsigned char* sclb = sbase + WB + (kw * RGS + rw * 2) * 256 + lane * 8; \
    if constexpr ((K) >= 100) { \
      if constexpr (HASWG) stage_compute_wg<NT, (K) - 100>(acc, wbase, sclb, smem_addr(sbase + WB + SB), T); \
    } else stage_compute<NT, (K)>(acc, wbase, sclb, sbase + WB + SB + g * XP + kw * 512 + tig * 32, XP); \
    __syncwarp(); \
    if (++st == nst) break; \
    if (lane == 0) mbar_arrive(smem_addr(&bars[NS + s])); \
    if (++s == NS) { s = 0; ph ^= 1; } \
    mbar_wait(smem_addr(&bars[s]), ph); \
  }
#define SGL_RUN_TOP(K) \
  for (int st = 0; st < nst; ++st) { \
    if (st > 0) { \
      if (lane == 0) mbar_arrive(smem_addr(&bars[NS + s])); \
      if (++s == NS) { s = 0; ph ^= 1; } \
      mbar_wait(smem_addr(&bars[s]), ph); \
    } \
    const unsigned char* sbase = stages + s * STAGE; \
    const unsigned char* wbase = sbase + (kw * RGS + rw * 2) * 2048 + lane * 16; \
    const unsigned char* sclb = sbase + WB + (kw * RGS + rw * 2) * 256 + lane * 8; \
    if constexpr ((K) >= 100) { \
      if constexpr (HASWG) stage_compute_wg<NT, (K) - 100>(acc, wbase, sclb, smem_addr(sbase + WB + SB), T); \
    } else stage_compute<NT, (K)>(acc, wbase, sclb, sbase + WB + SB + g * XP + kw * 512 + tig * 32, XP); \
    __syncwarp(); \
  }
    if (HASWG && ntl >= WGMIN) {
      if constexpr (HASWG) {
        switch (ntl) {
          case 3: SGL_RUN_ITEM(103) break; case 4: SGL_RUN_ITEM(104) break;
          case 5: if constexpr (NT >= 5) { SGL_RUN_ITEM(105) } break;
          case 6: if constexpr (NT >= 6) { SGL_RUN_ITEM(106) } break;
          case 7: if constexpr (NT >= 7) { SGL_RUN_ITEM(107) } break;
          default: if constexpr (NT >= 8) { SGL_RUN_ITEM(108) } break;
        }
      }
    } else {
      switch (ntl) {
        case 1: SGL_RUN_ITEM(1) break;
        case 2: if constexpr (NT >= 2) { SGL_RUN_ITEM(2) } break;
        case 3: if constexpr (NT >= 3) { SGL_RUN_ITEM(3) } break;
        default: if constexpr (NT >= 4) { SGL_RUN_ITEM((NT < 4 ? NT : 4)) } break;
      }
    }
#undef SGL_RUN_ITEM
#undef SGL_RUN_BOT
#undef SGL_RUN_TOP
    it += nst;

    constexpr int SP = RB + 4;
    float* stg = reinterpret_cast<float*>(stages + s * STAGE);
    consumer_sync();
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
      for (int b = 0; b < NT; ++b)
#pragma unroll
        for (int c = 0; c < 4; ++c)
          stg[(kw * T + b * 8 + 2 * tig + (c & 1)) * SP + 16 * (2 * rw + a) + g + 8 * (c >> 1)] = acc[a][b][c];
    consumer_sync();

    const int nn = f.n;
    if (f.phase == 1) {
      const float gsc_gate = gsm[f.e], gsc_up = gsm[32 + f.e];
      auto swiglu2 = [&](int tok, int row) -> u32 {
        float g0 = 0.f, g1 = 0.f, u0 = 0.f, u1 = 0.f;
#pragma unroll
        for (int k2 = 0; k2 < KW; ++k2) {
          const float* r = stg + (k2 * T + tok) * SP + row;
          const float2 gv = *reinterpret_cast<const float2*>(r), uv = *reinterpret_cast<const float2*>(r + 8);
          g0 += gv.x; g1 += gv.y; u0 += uv.x; u1 += uv.y;
        }
        g0 *= gsc_gate; g1 *= gsc_gate; u0 *= gsc_up; u1 *= gsc_up;
        const float s0 = (g0 / (1.f + expf(-g0))) * u0;
        const float s1 = (g1 / (1.f + expf(-g1))) * u1;
        return (u32)f2bf(s0) | ((u32)f2bf(s1) << 16);
      };
      if (HASWG && ntl >= WGMIN) {
        u16* dt = P.inter + (size_t)f.tile * (16 / KW) * T * XP / 2;
        for (int o = tid; o < nn * (RB / 16); o += 256) {
          const int pc = o & 7, rest = o >> 3, c64l = rest / nn, tok = rest - c64l * nn, lc = pc ^ (tok & 7);
          u32 h[4];
#pragma unroll
          for (int e2 = 0; e2 < 4; ++e2) {
            const int il = 64 * c64l + 16 * e2 + 4 * (lc >> 1) + 2 * (lc & 1);
            h[e2] = swiglu2(tok, 16 * (il >> 3) + (il & 7));
          }
          *reinterpret_cast<uint4*>(dt + ((size_t)((RB / 128) * f.rb + c64l) * T + tok) * 64 + pc * 8) = make_uint4(h[0], h[1], h[2], h[3]);
        }
      } else {
        for (int o = tid; o < nn * (RB / 16); o += 256) {
          const int tok = o / (RB / 16), j8 = o - tok * (RB / 16);
          u32 h[4];
#pragma unroll
          for (int q = 0; q < 4; ++q) h[q] = swiglu2(tok, 16 * j8 + 2 * q);
          const int ig = (RB / 2) * f.rb + 8 * j8;
          *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(P.inter) + (((size_t)f.tile * (16 / KW) + ig / KST) * T + tok) * XP + (ig % KST) * 2) = make_uint4(h[0], h[1], h[2], h[3]);
        }
      }
    } else {
      const float gsc = gsm[64 + f.e];
      if constexpr (LARGE_M) {
        u16* yb16 = P.y_bf16 + (size_t)f.p0 * 4096 + f.rb * RB;
        for (int o = tid; o < nn * (RB / 4); o += 256) {
          const int tok = o / (RB / 4), r4 = o - tok * (RB / 4);
          float4 v = *reinterpret_cast<const float4*>(stg + tok * SP + 4 * r4);
#pragma unroll
          for (int k2 = 1; k2 < KW; ++k2) {
            const float4 w = *reinterpret_cast<const float4*>(stg + (k2 * T + tok) * SP + 4 * r4);
            v.x += w.x; v.y += w.y; v.z += w.z; v.w += w.w;
          }
          const u32 lo = (u32)f2bf(v.x * gsc) | ((u32)f2bf(v.y * gsc) << 16);
          const u32 hi = (u32)f2bf(v.z * gsc) | ((u32)f2bf(v.w * gsc) << 16);
          *reinterpret_cast<uint2*>(yb16 + (size_t)tok * 4096 + 4 * r4) = make_uint2(lo, hi);
        }
      } else if constexpr (SSQ) {
        float* yb = P.ypart + (size_t)f.ks * P.pmax * 4096 + (size_t)f.p0 * 4096 + f.rb * RB;
        const bool full_k = (f.tile >= tsplit ? KSX : KS2) == 1;
        const int lim = nn * (RB / 4);
        for (int o0 = 0; o0 < lim; o0 += 256) {
          const int o = o0 + tid; const bool live = o < lim;
          const int tok = o / (RB / 4), r4 = o - tok * (RB / 4);
          float sq = 0.f;
          if (live) {
            float4 v = *reinterpret_cast<const float4*>(stg + tok * SP + 4 * r4);
#pragma unroll
            for (int k2 = 1; k2 < KW; ++k2) {
              const float4 w = *reinterpret_cast<const float4*>(stg + (k2 * T + tok) * SP + 4 * r4);
              v.x += w.x; v.y += w.y; v.z += w.z; v.w += w.w;
            }
            v.x *= gsc; v.y *= gsc; v.z *= gsc; v.w *= gsc;
            *reinterpret_cast<float4*>(yb + (size_t)tok * 4096 + 4 * r4) = v;
            if (full_k) {
              const float4 w = *reinterpret_cast<const float4*>(P.nw1 + f.rb * RB + 4 * r4);
              const float a = v.x * w.x, b = v.y * w.y, c = v.z * w.z, d = v.w * w.w;
              sq = a * a + b * b + c * c + d * d;
            }
          }
          if (full_k) {
#pragma unroll
            for (int s2 = 8; s2 > 0; s2 >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, s2);
            if (live && (lane & 15) == 0) P.ssq[(size_t)(f.p0 + tok) * 64 + (f.rb * RB + 4 * r4) / 64] = sq;
          }
        }
      } else {
        float* yb = P.ypart + (size_t)f.ks * P.pmax * 4096 + (size_t)f.p0 * 4096 + f.rb * RB;
        for (int o = tid; o < nn * (RB / 4); o += 256) {
          const int tok = o / (RB / 4), r4 = o - tok * (RB / 4);
          float4 v = *reinterpret_cast<const float4*>(stg + tok * SP + 4 * r4);
#pragma unroll
          for (int k2 = 1; k2 < KW; ++k2) {
            const float4 w = *reinterpret_cast<const float4*>(stg + (k2 * T + tok) * SP + 4 * r4);
            v.x += w.x; v.y += w.y; v.z += w.z; v.w += w.w;
          }
          v.x *= gsc; v.y *= gsc; v.z *= gsc; v.w *= gsc;
          *reinterpret_cast<float4*>(yb + (size_t)tok * 4096 + 4 * r4) = v;
        }
      }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(smem_addr(&bars[NS + s]));
    post_signal(f.phase, f.tile, f.rb);
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
      for (int b = 0; b < NT; ++b)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.f;
  }

  float* rbuf = reinterpret_cast<float*>(stages);
  if constexpr (!TILEDONE) {
    if (tid == 0) while (ld_acquire(done2) < total - n1) {}
    consumer_sync();
  }
  const bool fuse_push_ar = (!LARGE_M && P.ar_ws_mc != nullptr);
  const u32 ar_phase = fuse_push_ar ? (P.ar_counter[0].get() & 1u) : 0u;
  const size_t ar_half_off = static_cast<size_t>(ar_phase) * P.ar_half_bytes;
  const size_t ar_rank_base = ar_half_off + static_cast<size_t>(P.ar_rank) * P.ar_slot_bytes;

  auto emit_u2 = [&](int tok, int col_bf16, u32 lo, u32 hi) {
    if (!fuse_push_ar) {
      *reinterpret_cast<uint2*>(P.out + (size_t)tok * 4096 + col_bf16) = make_uint2(lo, hi);
    } else {
      const u32 nb_lo = __shfl_down_sync(0xffffffffu, lo, 1);
      const u32 nb_hi = __shfl_down_sync(0xffffffffu, hi, 1);
      if ((lane & 1) == 0) {
        uint4 raw = make_uint4(lo, hi, nb_lo, nb_hi);
        clear_pos_zero_bf16x8(raw);
        sglang::device::ptx::st_multimem_16B(
            raw, P.ar_ws_mc + ar_rank_base + ((size_t)tok * 4096 + col_bf16) * 2, 0);
      }
    }
  };

  auto token_fast = [&](int t) -> bool {
    if constexpr (!SSQ) return false;
    bool fast = true;
#pragma unroll
    for (int sl = 0; sl < 8; ++sl) {
      const int e = lid[t * 8 + sl];
      if (e >= 0) {
        const u32 word = bm[e * EFF_MW + (t >> 5)];
        const int pr = wpre[e * EFF_MW + (t >> 5)] + __popc(word & ((1u << (t & 31)) - 1u));
        const int tl = ftile[e] + pr / T;
        fast = fast && (tl >= tsplit ? KSX : KS2) == 1;
      }
    }
    return fast;
  };
  for (int t = LARGE_M ? M : blockIdx.x; t < M; t += gridDim.x) {
    if constexpr (SSQ) { if (token_fast(t)) continue; }
    int plist[8]; float wl[8]; int np = 0;
#pragma unroll
    for (int sl = 0; sl < 8; ++sl) {
      const int e = LARGE_M ? P.local_ids[t * 8 + sl] : (int)lid[t * 8 + sl];
      plist[sl] = 0; wl[sl] = 0.f;
      if ((unsigned)e < 32u) {
        int pr;
        if constexpr (LARGE_M) {
          pr = P.g_pair_idx[t * 8 + sl];
        } else {
          const u32 word = bm[e * EFF_MW + (t >> 5)];
          pr = wpre[e * EFF_MW + (t >> 5)] + __popc(word & ((1u << (t & 31)) - 1u));
        }
        plist[np] = off[e] + pr; wl[np] = P.topk_w[t * 8 + sl];
        if (TILEDONE && tid == np * 32) {
          const int tl = ftile[e] + pr / T, want = NRB2 * (tl >= tsplit ? KSX : KS2);
          while (ld_acquire(&cnt2[tl]) < want) {}
        }
        ++np;
      }
    }
    if constexpr (TILEDONE) consumer_sync();
    float accv[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) accv[k] = 0.f;
    if constexpr (KW > 1) {
      constexpr int CG = KSM > 2 ? 2 : 4;
      for (int q0 = 0, rnd = 0; q0 < np; q0 += CG, ++rnd) {
        float v[CG][16], ss[CG];
#pragma unroll
        for (int gq = 0; gq < CG; ++gq) {
          ss[gq] = 0.f; int p = 0;
#pragma unroll
          for (int j = 0; j < 8; ++j) if (j == q0 + gq) p = plist[j];
          const bool live = q0 + gq < np;
          const int kp = p >= psplit ? KSX : KS2;
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const int n = (tid + 256 * k) * 4;
            float4 y = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int k2 = 0; k2 < KSM; ++k2) if (live && k2 < kp) {
              const float4 u = __ldcg(reinterpret_cast<const float4*>(P.ypart + ((size_t)k2 * P.pmax + p) * 4096 + n));
              y.x += u.x; y.y += u.y; y.z += u.z; y.w += u.w;
            }
            const float4 w = *reinterpret_cast<const float4*>(P.nw1 + n);
            v[gq][4 * k + 0] = y.x * w.x; v[gq][4 * k + 1] = y.y * w.y; v[gq][4 * k + 2] = y.z * w.z; v[gq][4 * k + 3] = y.w * w.w;
            ss[gq] += v[gq][4 * k] * v[gq][4 * k] + v[gq][4 * k + 1] * v[gq][4 * k + 1] + v[gq][4 * k + 2] * v[gq][4 * k + 2] + v[gq][4 * k + 3] * v[gq][4 * k + 3];
          }
        }
#pragma unroll
        for (int s2 = 16; s2 > 0; s2 >>= 1)
#pragma unroll
          for (int gq = 0; gq < CG; ++gq) ss[gq] += __shfl_xor_sync(0xffffffffu, ss[gq], s2);
        if (lane == 0)
#pragma unroll
          for (int gq = 0; gq < CG; ++gq) rbuf[(rnd & 1) * 32 + gq * 8 + warp] = ss[gq];
        consumer_sync();
#pragma unroll
        for (int gq = 0; gq < CG; ++gq) if (q0 + gq < np) {
          float tot = 0.f, gw = 0.f;
#pragma unroll
          for (int w = 0; w < 8; ++w) tot += rbuf[(rnd & 1) * 32 + gq * 8 + w];
#pragma unroll
          for (int j = 0; j < 8; ++j) if (j == q0 + gq) gw = wl[j];
          const float r = rsqrtf(tot * (1.f / 4096.f) + P.eps) * gw;
#pragma unroll
          for (int k = 0; k < 16; ++k) accv[k] += r * v[gq][k];
        }
      }
    } else {
      float4 cur[4 * KSM];
      auto load_pair = [&](int p, float4* dst) {
        if constexpr (LARGE_M) {
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const int n = (tid + 256 * k) * 4;
            const uint2 u = __ldcg(reinterpret_cast<const uint2*>(P.y_bf16 + (size_t)p * 4096 + n));
            dst[k] = make_float4(
                u2f((u.x & 0xffffu) << 16), u2f(u.x & 0xffff0000u),
                u2f((u.y & 0xffffu) << 16), u2f(u.y & 0xffff0000u));
          }
        } else {
          const int kp = p >= psplit ? KSX : KS2;
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const int n = (tid + 256 * k) * 4;
#pragma unroll
            for (int k2 = 0; k2 < KSM; ++k2)
              dst[k * KSM + k2] = k2 < kp ? __ldcg(reinterpret_cast<const float4*>(P.ypart + ((size_t)k2 * P.pmax + p) * 4096 + n)) : make_float4(0.f, 0.f, 0.f, 0.f);
          }
        }
      };
      if (np > 0) load_pair(plist[0], cur);
      for (int q = 0; q < np; ++q) {
        float v[16], ss = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          float4 y = cur[k * KSM];
#pragma unroll
          for (int k2 = 1; k2 < KSM; ++k2) { const float4 u = cur[k * KSM + k2]; y.x += u.x; y.y += u.y; y.z += u.z; y.w += u.w; }
          const float4 w = *reinterpret_cast<const float4*>(P.nw1 + (tid + 256 * k) * 4);
          v[4 * k + 0] = y.x * w.x; v[4 * k + 1] = y.y * w.y; v[4 * k + 2] = y.z * w.z; v[4 * k + 3] = y.w * w.w;
          ss += v[4 * k] * v[4 * k] + v[4 * k + 1] * v[4 * k + 1] + v[4 * k + 2] * v[4 * k + 2] + v[4 * k + 3] * v[4 * k + 3];
        }
        int pn = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) if (j == q + 1) pn = plist[j];
        if (q + 1 < np) load_pair(pn, cur);
#pragma unroll
        for (int s2 = 16; s2 > 0; s2 >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, s2);
        if (lane == 0) rbuf[(q & 1) * 8 + warp] = ss;
        consumer_sync();
        float tot = 0.f, gw = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += rbuf[(q & 1) * 8 + w];
#pragma unroll
        for (int j = 0; j < 8; ++j) if (j == q) gw = wl[j];
        const float r = rsqrtf(tot * (1.f / 4096.f) + P.eps) * gw;
#pragma unroll
        for (int k = 0; k < 16; ++k) accv[k] += r * v[k];
      }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int n = (tid + 256 * k) * 4;
      const u32 lo = (u32)f2bf(accv[4 * k]) | ((u32)f2bf(accv[4 * k + 1]) << 16);
      const u32 hi = (u32)f2bf(accv[4 * k + 2]) | ((u32)f2bf(accv[4 * k + 3]) << 16);
      emit_u2(t, n, lo, hi);
    }
  }
  if constexpr (SSQ) {
    for (int u = blockIdx.x; u < M * 4; u += gridDim.x) {
      const int t = u >> 2, c = u & 3;
      if (!token_fast(t)) continue;
      int plist[8]; float wl[8]; int np = 0;
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) {
        const int e = lid[t * 8 + sl];
        plist[sl] = 0; wl[sl] = 0.f;
        if (e >= 0) {
          const u32 word = bm[e * EFF_MW + (t >> 5)];
          const int pr = wpre[e * EFF_MW + (t >> 5)] + __popc(word & ((1u << (t & 31)) - 1u));
          plist[np] = off[e] + pr; wl[np] = P.topk_w[t * 8 + sl];
          if (TILEDONE && tid == np * 32) {
            const int tl = ftile[e] + pr / T, want = NRB2 * (tl >= tsplit ? KSX : KS2);
            while (ld_acquire(&cnt2[tl]) < want) {}
          }
          ++np;
        }
      }
      if constexpr (TILEDONE) consumer_sync();
      const int n = c * 1024 + tid * 4;
      float4 yv[8]; float sv[8][2];
#pragma unroll
      for (int q = 0; q < 8; ++q) if (q < np) {
        yv[q] = __ldcg(reinterpret_cast<const float4*>(P.ypart + (size_t)plist[q] * 4096 + n));
        sv[q][0] = __ldcg(P.ssq + (size_t)plist[q] * 64 + lane);
        sv[q][1] = __ldcg(P.ssq + (size_t)plist[q] * 64 + 32 + lane);
      }
      const float4 w = *reinterpret_cast<const float4*>(P.nw1 + n);
      float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int q = 0; q < 8; ++q) if (q < np) {
        float ss = sv[q][0] + sv[q][1];
#pragma unroll
        for (int s2 = 16; s2 > 0; s2 >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, s2);
        const float r = rsqrtf(ss * (1.f / 4096.f) + P.eps) * wl[q];
        a.x += r * (yv[q].x * w.x); a.y += r * (yv[q].y * w.y); a.z += r * (yv[q].z * w.z); a.w += r * (yv[q].w * w.w);
      }
      const u32 lo = (u32)f2bf(a.x) | ((u32)f2bf(a.y) << 16), hi = (u32)f2bf(a.z) | ((u32)f2bf(a.w) << 16);
      emit_u2(t, n, lo, hi);
    }
  }

  if (fuse_push_ar) {
    sglang::device::AlignedVector<u32, 4> zero;
    zero.fill(0);
    const u32 world = P.ar_world;
    for (int t = blockIdx.x; t < M; t += gridDim.x) {
#pragma unroll
      for (int pack = 0; pack < 2; ++pack) {
        const int col = (tid + pack * 256) * 8;
        const size_t elem_bytes = ((size_t)t * 4096 + col) * 2;
        uint4 raws[8];
        bool pending;
        do {
          pending = false;
#pragma unroll
          for (u32 p = 0; p < 8; ++p) {
            if (p < world) {
              const uint8_t* src = P.ar_ws_local + ar_half_off + (size_t)p * P.ar_slot_bytes + elem_bytes;
              sglang::device::ptx::ld_relaxed_16B(raws[p], src, 0);
              pending |= vector_pending(raws[p]);
            }
          }
        } while (pending);

        float sum[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (u32 p = 0; p < 8; ++p) {
          if (p < world) {
            const nv_bfloat16* bp = reinterpret_cast<const nv_bfloat16*>(&raws[p]);
#pragma unroll
            for (int c = 0; c < 8; ++c) sum[c] += __bfloat162float(bp[c]);
            uint8_t* src = P.ar_ws_local + ar_half_off + (size_t)p * P.ar_slot_bytes + elem_bytes;
            zero.store(src);
          }
        }
        uint4 out_v;
        nv_bfloat16* op = reinterpret_cast<nv_bfloat16*>(&out_v);
#pragma unroll
        for (int c = 0; c < 8; ++c) op[c] = __float2bfloat16(sum[c]);
        *reinterpret_cast<uint4*>(P.out + (size_t)t * 4096 + col) = out_v;
      }
    }
  }

  consumer_sync();
  if (tid == 0) {
    int prev;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(prev) : "l"(P.ctr + 2) : "memory");
    if (prev == (int)gridDim.x - 1) *s_last_cta = 1;
  }
  consumer_sync();
  if (*s_last_cta) {
    for (int i = tid; i < ntiles * 16; i += 256) cnt1[i] = 0;
    for (int i = tid; i < ntiles; i += 256) cnt2[i] = 0;
    if (fuse_push_ar) {
      for (u32 i = tid; i < P.ar_num_counters; i += 256) P.ar_counter[i].set(ar_phase ^ 1u);
    }
    if (tid == 0) {
      P.ctr[0] = 0; P.ctr[1] = 0; P.ctr[3] = 0;
    }
    consumer_sync();
    if (tid == 0) {
      asm volatile("st.release.gpu.global.b32 [%0], 0;" ::"l"(P.ctr + 2) : "memory");
    }
  }
}

#endif  // SGL_MUSE_MOE_SM90A

constexpr int PLAN_THREADS = 1024;
__global__ void __launch_bounds__(PLAN_THREADS) muse_moe_plan_count_kernel(
    const int* __restrict__ local_ids,
    int M,
    u16* __restrict__ tmp_tok,
    int* __restrict__ pair_idx,
    int* __restrict__ meta) {
  constexpr int NW = PLAN_THREADS / 32, B = 4;
  __shared__ int s_wcnt[NW];
  const int e = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int per = (M + PLAN_THREADS - 1) / PLAN_THREADS * 32;
  const int tb = warp * per, te = min(M, tb + per);
  auto load = [&](int t, int (&ev)[8]) {
    if (t < te) {
      const int4 v0 = __ldg(reinterpret_cast<const int4*>(local_ids) + t * 2), v1 = __ldg(reinterpret_cast<const int4*>(local_ids) + t * 2 + 1);
      ev[0] = v0.x; ev[1] = v0.y; ev[2] = v0.z; ev[3] = v0.w; ev[4] = v1.x; ev[5] = v1.y; ev[6] = v1.z; ev[7] = v1.w;
    } else {
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) ev[sl] = -1;
    }
  };
  int cnt = 0;
  for (int t0 = tb; t0 < te; t0 += 32 * B) {
    int ev[B][8];
#pragma unroll
    for (int b = 0; b < B; ++b) load(t0 + 32 * b + lane, ev[b]);
#pragma unroll
    for (int b = 0; b < B; ++b) {
      bool hit = false;
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) hit |= ev[b][sl] == e;
      cnt += __popc(__ballot_sync(0xffffffffu, hit));
    }
  }
  if (lane == 0) s_wcnt[warp] = cnt;
  __syncthreads();
  int base = 0, total = 0;
#pragma unroll
  for (int w = 0; w < NW; ++w) { base += w < warp ? s_wcnt[w] : 0; total += s_wcnt[w]; }
  for (int t0 = tb; t0 < te; t0 += 32 * B) {
    int ev[B][8];
#pragma unroll
    for (int b = 0; b < B; ++b) load(t0 + 32 * b + lane, ev[b]);
#pragma unroll
    for (int b = 0; b < B; ++b) {
      const int t = t0 + 32 * b + lane;
      bool hit = false;
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) hit |= ev[b][sl] == e;
      const u32 mask = __ballot_sync(0xffffffffu, hit);
      if (hit) {
        const int pos = base + __popc(mask & ((1u << lane) - 1u));
        tmp_tok[(size_t)e * M + pos] = static_cast<u16>(t);
#pragma unroll
        for (int sl = 0; sl < 8; ++sl) if (ev[b][sl] == e) pair_idx[t * 8 + sl] = pos;
      }
      base += __popc(mask);
    }
  }
  if (tid == 0) meta[e] = total;
}

__global__ void __launch_bounds__(256) muse_moe_plan_pack_kernel(
    int M,
    const u16* __restrict__ tmp_tok,
    u16* __restrict__ pair_tok,
    int4* __restrict__ tiles,
    int* __restrict__ meta) {
  __shared__ int2 s_rk[32];
  __shared__ int s_off, s_ftile, s_cnt, s_nt;
  const int e = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if (warp == 0) {
    const int c = meta[lane];
    const int nt = (c + 63) >> 6;
    int rank = 0;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      const int cj = __shfl_sync(0xffffffffu, c, j);
      rank += (cj > c) || (cj == c && j < lane);
    }
    s_rk[rank] = make_int2(c, nt);
    __syncwarp();
    const int2 mine = s_rk[lane];
    int sc = mine.x, st = mine.y;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int a = __shfl_up_sync(0xffffffffu, sc, d), b = __shfl_up_sync(0xffffffffu, st, d);
      if (lane >= d) { sc += a; st += b; }
    }
    __syncwarp();
    s_rk[lane] = make_int2(sc - mine.x, st - mine.y);
    __syncwarp();
    const int2 ex = s_rk[rank];
    if (lane == e) {
      s_off = ex.x; s_ftile = ex.y; s_cnt = c; s_nt = nt;
      meta[32 + e] = ex.x;
      meta[64 + e] = ex.y;
    }
    if (e == 0) {
      int tot_t = nt, tot_p = c;
#pragma unroll
      for (int s = 16; s > 0; s >>= 1) {
        tot_t += __shfl_xor_sync(0xffffffffu, tot_t, s);
        tot_p += __shfl_xor_sync(0xffffffffu, tot_p, s);
      }
      if (lane == 0) {
        meta[96] = tot_t;
        meta[97] = 32 * tot_t;
        meta[98] = 48 * tot_t;
        meta[99] = tot_p;
        meta[100] = tot_t;
        meta[101] = tot_p;
      }
    }
  }
  __syncthreads();
  const int o = s_off, to = s_ftile, c = s_cnt, nt = s_nt;
  for (int k = tid; k < nt; k += 256) {
    tiles[to + k] = make_int4(e, o + k * 64, min(64, c - k * 64), 0);
  }
  const u16* src = tmp_tok + (size_t)e * M;
  for (int i = tid; i < c; i += 256) {
    pair_tok[o + i] = src[i];
  }
}

template <int RW, int NT, int KS2, int NS, int MW>
__global__ void __launch_bounds__(384, 1) muse_moe_w4a16_kernel(const __grid_constant__ Params p) {
#ifdef SGL_MUSE_MOE_SM90A
  moe_body<RW, NT, KS2, NS, MW>(p);
#endif
}

template <int RW, int NT, int KS2, int NS, int MW>
constexpr size_t calc_smem_bytes() {
  constexpr bool LARGE_M = (MW == 0);
  constexpr int EFF_MW = LARGE_M ? 1 : MW;
  constexpr int KW = 8 / RW, RGS = 2 * RW, T = 8 * NT;
  constexpr int WB = RGS * 2048 * KW, SB = RGS * 256 * KW, XB = T * (256 * KW * 2 + 16);
  constexpr bool HASWG = (RW == 8 && NT >= 8);
  constexpr int STAGE = HASWG ? (WB + SB + (XB > T * 512 ? XB : T * 512) + 1023) / 1024 * 1024 : (WB + SB + XB + 127) / 128 * 128;
  constexpr int MAXP = EFF_MW * 32 * 8, MAXT = 32 + MAXP / T;
  constexpr int ROUTE = LARGE_M ? 0 : ((32 * EFF_MW * 8 + MAXT * 16 + MAXP * 3 + 127) / 128 * 128);
  constexpr int RED = (KW - 1) * RW * 1024 * NT;
  return (1152 + ROUTE + (2 * RED + 127) / 128 * 128 + 1023) / 1024 * 1024 + NS * STAGE;
}

__global__ void muse_moe_l256_combine_kernel_entry(const __grid_constant__ Params p);

template <int RW, int NT, int KS2, int NS, int MW>
struct MuseMoeW4A16Launcher {
  static void ensure_smem(const DLDevice& dl, size_t kSmem) {
    if (kSmem > 48 * 1024) {
      static uint32_t inited = 0;
      const uint32_t dm = 1u << (dl.device_id & 15);
      if ((inited & dm) == 0) {
        host::RuntimeDeviceCheck(::cudaFuncSetAttribute(
            reinterpret_cast<const void*>(muse_moe_w4a16_kernel<RW, NT, KS2, NS, MW>),
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(kSmem)));
        inited |= dm;
      }
    }
  }

  static Params make_base_params(
      const tvm::ffi::TensorView x, const tvm::ffi::TensorView local_ids, const tvm::ffi::TensorView topk_w,
      const tvm::ffi::TensorView w13, const tvm::ffi::TensorView s13, const tvm::ffi::TensorView gs13_gate, const tvm::ffi::TensorView gs13_up,
      const tvm::ffi::TensorView w2, const tvm::ffi::TensorView s2, const tvm::ffi::TensorView gs2, const tvm::ffi::TensorView nw1,
      const tvm::ffi::TensorView inter, const tvm::ffi::TensorView ypart, const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView ctr, const tvm::ffi::TensorView xs, const tvm::ffi::TensorView ssq,
      double eps) {
    const int M = static_cast<int>(x.size(0));
    Params p{};
    p.x = static_cast<const u16*>(x.data_ptr());
    p.local_ids = static_cast<const int*>(local_ids.data_ptr());
    p.topk_w = static_cast<const float*>(topk_w.data_ptr());
    p.M = M;
    p.w13 = static_cast<const u32*>(w13.data_ptr());
    p.s13 = static_cast<const unsigned char*>(s13.data_ptr());
    p.gs13_gate = static_cast<const float*>(gs13_gate.data_ptr());
    p.gs13_up = static_cast<const float*>(gs13_up.data_ptr());
    p.w2 = static_cast<const u32*>(w2.data_ptr());
    p.s2 = static_cast<const unsigned char*>(s2.data_ptr());
    p.gs2 = static_cast<const float*>(gs2.data_ptr());
    p.nw1 = static_cast<const float*>(nw1.data_ptr());
    p.inter = static_cast<u16*>(inter.data_ptr());
    p.ypart = static_cast<float*>(ypart.data_ptr());
    p.out = static_cast<u16*>(out.data_ptr());
    p.ctr = static_cast<int*>(ctr.data_ptr());
    p.pmax = M * 8;
    p.xs = static_cast<u16*>(xs.data_ptr());
    p.ssq = static_cast<float*>(ssq.data_ptr());
    p.eps = static_cast<float>(eps);
    return p;
  }

#define MUSE_MOE_SMALL_ARGS \
  const tvm::ffi::TensorView x, const tvm::ffi::TensorView local_ids, const tvm::ffi::TensorView topk_w, \
      const tvm::ffi::TensorView w13, const tvm::ffi::TensorView s13, const tvm::ffi::TensorView gs13_gate, \
      const tvm::ffi::TensorView gs13_up, const tvm::ffi::TensorView w2, const tvm::ffi::TensorView s2, \
      const tvm::ffi::TensorView gs2, const tvm::ffi::TensorView nw1, const tvm::ffi::TensorView inter, \
      const tvm::ffi::TensorView ypart, const tvm::ffi::TensorView out, const tvm::ffi::TensorView ctr, \
      const tvm::ffi::TensorView xs, const tvm::ffi::TensorView ssq, double eps, int64_t num_sms
#define MUSE_MOE_DR_ARGS \
  const tvm::ffi::TensorView gids, const tvm::ffi::TensorView table, const tvm::ffi::TensorView w13r, \
      const tvm::ffi::TensorView s13r, const tvm::ffi::TensorView w2r, const tvm::ffi::TensorView s2r, \
      const tvm::ffi::TensorView gsr, int64_t rank
  static Params small_params(MUSE_MOE_SMALL_ARGS) {
    return make_base_params(x, local_ids, topk_w, w13, s13, gs13_gate, gs13_up, w2, s2, gs2, nw1, inter, ypart, out, ctr, xs, ssq, eps);
  }

  static void launch(const Params& p, const DLDevice& dl, int64_t num_sms) {
    using namespace host;
    if (p.M <= 0) return;
    constexpr size_t kSmem = calc_smem_bytes<RW, NT, KS2, NS, MW>();
    ensure_smem(dl, kSmem);
    LaunchKernel(static_cast<uint32_t>(num_sms), 384, LaunchKernel::resolve_device(dl), kSmem)(muse_moe_w4a16_kernel<RW, NT, KS2, NS, MW>, p);
  }

  static void set_dr(Params& p, MUSE_MOE_DR_ARGS) {
    p.dr_gids = static_cast<const int*>(gids.data_ptr());
    p.dr_table = static_cast<const int*>(table.data_ptr());
    p.dr_nrep = static_cast<int>(table.size(0));
    p.dr_rank = static_cast<int>(rank);
    p.dr_k = static_cast<int>(gsr.size(0) / 3);
    p.dr_w13 = static_cast<const u32*>(w13r.data_ptr());
    p.dr_s13 = static_cast<const unsigned char*>(s13r.data_ptr());
    p.dr_w2 = static_cast<const u32*>(w2r.data_ptr());
    p.dr_s2 = static_cast<const unsigned char*>(s2r.data_ptr());
    p.dr_gs = static_cast<const float*>(gsr.data_ptr());
  }

  static void set_push_ar(Params& p, CommunicatorRef comm_ref) {
    using namespace host;
    const auto& push = comm_ref.get()->get_push_obj();
    CHECK_HOST(push.world_size == 4 || push.world_size == 8);
    CHECK_HOST(int64_t(p.M) * 4096 * 2 <= push.slot_bytes);
    CHECK_HOST(push.mc_workspace != nullptr);
    p.ar_ws_local = push.workspaces[push.rank];
    p.ar_ws_mc = push.mc_workspace;
    p.ar_counter = push.counter;
    p.ar_num_counters = static_cast<u32>(push.num_blocks);
    p.ar_slot_bytes = static_cast<u32>(push.slot_bytes);
    p.ar_half_bytes = static_cast<u32>(push.slot_bytes * push.world_size);
    p.ar_rank = static_cast<u32>(push.rank);
    p.ar_world = static_cast<u32>(push.world_size);
  }

#define MUSE_MOE_SMALL_PASS x, local_ids, topk_w, w13, s13, gs13_gate, gs13_up, w2, s2, gs2, nw1, inter, ypart, out, ctr, xs, ssq, eps, num_sms
  static void run(MUSE_MOE_SMALL_ARGS) { launch(small_params(MUSE_MOE_SMALL_PASS), x.device(), num_sms); }

  static void run_push_ar(CommunicatorRef comm_ref, MUSE_MOE_SMALL_ARGS) {
    Params p = small_params(MUSE_MOE_SMALL_PASS);
    if (p.M > 0) set_push_ar(p, comm_ref);
    launch(p, x.device(), num_sms);
  }

  static void run_dr(MUSE_MOE_SMALL_ARGS, MUSE_MOE_DR_ARGS) {
    Params p = small_params(MUSE_MOE_SMALL_PASS);
    set_dr(p, gids, table, w13r, s13r, w2r, s2r, gsr, rank);
    launch(p, x.device(), num_sms);
  }

  static void run_push_ar_dr(CommunicatorRef comm_ref, MUSE_MOE_SMALL_ARGS, MUSE_MOE_DR_ARGS) {
    Params p = small_params(MUSE_MOE_SMALL_PASS);
    set_dr(p, gids, table, w13r, s13r, w2r, s2r, gsr, rank);
    if (p.M > 0) set_push_ar(p, comm_ref);
    launch(p, x.device(), num_sms);
  }
#undef MUSE_MOE_SMALL_PASS

  static void run_large_m(
      const tvm::ffi::TensorView x, const tvm::ffi::TensorView local_ids, const tvm::ffi::TensorView topk_w,
      const tvm::ffi::TensorView w13, const tvm::ffi::TensorView s13, const tvm::ffi::TensorView gs13_gate, const tvm::ffi::TensorView gs13_up,
      const tvm::ffi::TensorView w2, const tvm::ffi::TensorView s2, const tvm::ffi::TensorView gs2, const tvm::ffi::TensorView nw1,
      const tvm::ffi::TensorView inter, const tvm::ffi::TensorView y_bf16, const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView ctr, const tvm::ffi::TensorView xs,
      const tvm::ffi::TensorView tmp_tok, const tvm::ffi::TensorView pair_tok,
      const tvm::ffi::TensorView pair_idx, const tvm::ffi::TensorView tiles, const tvm::ffi::TensorView meta,
      double eps, int64_t num_sms) {
    using namespace host;
    const int M = static_cast<int>(x.size(0));
    if (M <= 0) return;
    const DLDevice dl = x.device();
    cudaStream_t stream = LaunchKernel::resolve_device(dl);
    constexpr size_t kSmem = calc_smem_bytes<RW, NT, KS2, NS, MW>();
    ensure_smem(dl, kSmem);

    LaunchKernel(32, PLAN_THREADS, stream)(
        muse_moe_plan_count_kernel,
        static_cast<const int*>(local_ids.data_ptr()),
        M,
        static_cast<u16*>(tmp_tok.data_ptr()),
        static_cast<int*>(pair_idx.data_ptr()),
        static_cast<int*>(meta.data_ptr()));
    LaunchKernel(32, 256, stream)(
        muse_moe_plan_pack_kernel,
        M,
        static_cast<const u16*>(tmp_tok.data_ptr()),
        static_cast<u16*>(pair_tok.data_ptr()),
        static_cast<int4*>(tiles.data_ptr()),
        static_cast<int*>(meta.data_ptr()));

    Params p = make_base_params(
        x, local_ids, topk_w, w13, s13, gs13_gate, gs13_up, w2, s2, gs2, nw1, inter, y_bf16, out, ctr, xs, y_bf16, eps);
    p.ypart = nullptr;
    p.ssq = nullptr;
    p.y_bf16 = static_cast<u16*>(y_bf16.data_ptr());
    p.g_tiles = static_cast<const int4*>(tiles.data_ptr());
    p.g_pair_tok = static_cast<const u16*>(pair_tok.data_ptr());
    p.g_pair_idx = static_cast<const int*>(pair_idx.data_ptr());
    p.g_meta = static_cast<const int*>(meta.data_ptr());
    p.ne = 32;
    p.meta_ofs = 32;
    LaunchKernel(static_cast<uint32_t>(num_sms), 384, stream, kSmem)(muse_moe_w4a16_kernel<RW, NT, KS2, NS, MW>, p);
    LaunchKernel(static_cast<uint32_t>(M), 256, stream)(muse_moe_l256_combine_kernel_entry, p);
  }
};

}  // namespace sglang::muse_moe_w4a16

#include "muse_moe_l256_sm90.cuh"
