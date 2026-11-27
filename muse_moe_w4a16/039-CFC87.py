# okc: problem=muse_moe_w4a16
"""W4A16 (NVFP4 weights, BF16 activations) routed-expert MoE for H200.

Four hand-written CUDA kernels, chained with programmatic dependent launch (PDL):
  0. prep: copies hidden_states into a K-interleaved order (see below) and zeroes the
     per-pair sum-of-squares buffer.
  1. gemm<1>: per (local expert, tile of intermediate columns, token chunk) streams the gate+up
     NVFP4 rows once (warp-specialized: one producer thread issues cp.async.bulk copies into
     an S-deep shared-memory ring, 8 consumer warps dequantize in registers and run
     mma.sync m16n8k16 with the expert's tokens as N), and writes silu(gate)*up as bf16.
  2. gemm<2>: same streaming GEMM over W2; writes y (fp32) and accumulates each pair's sum of
     squares of y*(1+w) for the post-expert RMSNorm.
  3. combine: out[t] = sum over local slots of g * rmsnorm(y*(1+w)), bf16.
Routing (tokens per local expert) is rebuilt inside every CTA from topk_ids, deterministically.

Dequantization: prepare() repacks codes/scales losslessly into per-lane mma fragment order.
Codes are bit-permuted so each bf16x2 A register is (w << a) & mask (| one more masked shift),
giving bf16(e2m1 * 2^-126); one bf16x2 multiply by the block scale (built from the e4m3 byte as
bf16(sf * 2^104)) makes it exact e2m1*sf*2^-22. The K index is permuted inside each 32-wide
group so the two halves of every A register belong to the two different 16-wide scale blocks:
one scale register then serves a whole row of a k-pair, and the activations are stored with the
matching interleave (prep kernel for x, GEMM1 epilogue for the intermediate)."""

import os
from typing import TypedDict

import torch

from nvfp4 import dequantize


class Weights(TypedDict):
    w13: torch.Tensor          # uint8 [256, 2I, H/2], gate rows [0, I) then up rows [I, 2I), packed E2M1
    w13_sf: torch.Tensor       # float8_e4m3fn [256, 2I, H/16]
    w13_gs: torch.Tensor       # float32 [256]
    w2: torch.Tensor           # uint8 [256, H, I/2]
    w2_sf: torch.Tensor        # float8_e4m3fn [256, H, I/16]
    w2_gs: torch.Tensor        # float32 [256]
    post_norm_w: torch.Tensor  # bfloat16 [H], the post-expert RMSNorm's weight (applied as 1 + w)


class Config(TypedDict):
    bs: int
    d_hidden: int
    d_expert: int
    n_experts: int
    local_start: int
    local_count: int
    top_k: int
    sharding: str


class Inputs(TypedDict):
    hidden_states: torch.Tensor  # bfloat16 [M, H]
    topk_ids: torch.Tensor       # int32 [M, 8]
    topk_weights: torch.Tensor   # float32 [M, 8]
    config: Config


H = 4096
I = 4096
NLOC = 32
# packed layouts (WM, WK, STEPS): WM m-tiles of 16 rows x WK K-splits = 8 consumer warps,
# STEPS 64-wide k sub-steps per pipeline stage.

CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <type_traits>

#define DEVI __device__ __forceinline__

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
DEVI void mma_bf16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEVI uint32_t bmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
DEVI void griddep_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
DEVI void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }

// Scale word (bytes: row g blk 0 | row g+8 blk 0 | row g blk 1 | row g+8 blk 1) -> two bf16x2
// registers sf*2^104 per half: (byte << 4) + 0x7000. One LOP + one IMAD each (the IMADs run on
// the FMA pipe, which has spare issue capacity, the LOP3/shift ALU pipe does not).
DEVI uint32_t scale_lo(uint32_t w) {
  uint32_t d;
  asm("mad.lo.u32 %0, %1, 16, 0x70007000;\n" : "=r"(d) : "r"(w & 0x00FF00FFu));
  return d;
}
DEVI uint32_t scale_lo_r(uint32_t w, uint32_t k16) {
  uint32_t d;
  asm("mad.lo.u32 %0, %1, %2, 0x70007000;\n" : "=r"(d) : "r"(w & 0x00FF00FFu), "r"(k16));
  return d;
}
DEVI uint32_t and_or(uint32_t a, uint32_t c) {  // (a & 0x0FF00FF0) | c in one LOP3
  uint32_t d;
  asm("lop3.b32 %0, %1, 0x0FF00FF0, %2, 0xEA;\n" : "=r"(d) : "r"(a), "r"(c));
  return d;
}
DEVI uint32_t scale_hi_p(uint32_t w, uint32_t k16) {
  uint32_t d;
  asm("mad.lo.u32 %0, %1, %2, 0x70007000;\n" : "=r"(d) : "r"(__byte_perm(w, 0u, 0x4341)), "r"(k16));
  return d;
}
// 5-bit scale fields f = e4m3 code - 96: bf16 pair = (f_lo << 4 | f_hi << 20) | 0x76007600 (x 2^104 like scale_lo)
DEVI uint32_t c5_s0(uint32_t w, uint32_t k16, uint32_t c) {
  uint32_t d;
  asm("mad.lo.u32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(w & 0x001F001Fu), "r"(k16), "r"(c));
  return d;
}
DEVI uint32_t c5_s1(uint32_t w, uint32_t c) {
  uint32_t d;
  asm("mad.hi.u32 %0, %1, 0x80000000, %2;\n" : "=r"(d) : "r"(w & 0x03E003E0u), "r"(c));
  return d;
}
DEVI uint32_t c5_s2(uint32_t w, uint32_t c) {
  uint32_t d;
  asm("mad.hi.u32 %0, %1, 0x04000000, %2;\n" : "=r"(d) : "r"(w & 0x7C007C00u), "r"(c));
  return d;
}
DEVI uint32_t c5_r(uint32_t w, uint32_t r, uint32_t one, uint32_t c) {
  uint32_t d;
  asm("mad.lo.u32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(__funnelshift_r(w, w, r) & 0x01F001F0u), "r"(one), "r"(c));
  return d;
}
template <int P> DEVI float g5(uint32_t w, uint32_t c) {  // 5-bit field at bit P -> fp32 scale (x 2^?), c = addend
  uint32_t d;
  if constexpr (P <= 20) {
    asm("mad.lo.u32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(w & (0x1Fu << P)), "n"(1u << (20 - P)), "r"(c));
  } else {
    asm("mad.hi.u32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(w & (0x1Fu << P)), "n"(1u << (52 - P)), "r"(c));
  }
  return __uint_as_float(d);
}
DEVI uint32_t scale_hi(uint32_t w) {
  uint32_t d;
  asm("mad.hi.u32 %0, %1, 0x10000000, 0x70007000;\n" : "=r"(d) : "r"(w & 0xFF00FF00u));
  return d;
}

// One 32-bit word = 8 E2M1 codes of an m16n8k16 A fragment (bit-permuted at prepare time so that
// the four bf16x2 registers take 9 integer ops: shift / rotate / shift / masked shift-add).
template <bool D8>
DEVI void dequant_word(uint32_t w, uint32_t s0, uint32_t s1, uint32_t* a) {
  const uint32_t M = 0x81C081C0u;
  uint32_t r0, r1, r2, r3;
  if constexpr (D8) {  // 8 ops: mask / rotate / rotate / masked multiply-spread (carry-free)
    r0 = w & M;
    { const uint32_t t = __funnelshift_l(w, w, 10); r1 = t & M; r2 = (t << 3) & M; }
    asm("mul.lo.u32 %0, %1, 0x4108;\n" : "=r"(r3) : "r"(w & 0x001B001Bu));
    r3 &= M;
  } else {  // 9 ops: shift / rotate / shift / masked shift-add
    r0 = (w << 6) & M;
    r1 = __funnelshift_l(w, w, 12) & M;
    r2 = (w << 2) & M;
    asm("mad.hi.u32 %0, %1, 0x01000000, %2;\n" : "=r"(r3) : "r"(w & 0x40004000u), "r"(w & 0x81808180u));
  }
  a[0] = bmul2(r0, s0);
  a[1] = bmul2(r1, s1);
  a[2] = bmul2(r2, s0);
  a[3] = bmul2(r3, s1);
}

DEVI void gv_deq(uint32_t w, uint32_t (&r)[4]) {
  const uint32_t M = 0x81C081C0u;
  r[0] = w & M;
  { const uint32_t t = __funnelshift_l(w, w, 10); r[1] = t & M; r[2] = (t << 3) & M; }
  asm("mul.lo.u32 %0, %1, 0x4108;\n" : "=r"(r[3]) : "r"(w & 0x001B001Bu));
  r[3] &= M;
}
DEVI void gv_fma(const uint32_t (&r)[4], const uint4& X, uint32_t& h) {
  asm("fma.rn.bf16x2 %0, %1, %2, %0;\n" : "+r"(h) : "r"(r[0]), "r"(X.x));
  asm("fma.rn.bf16x2 %0, %1, %2, %0;\n" : "+r"(h) : "r"(r[1]), "r"(X.y));
  asm("fma.rn.bf16x2 %0, %1, %2, %0;\n" : "+r"(h) : "r"(r[2]), "r"(X.z));
  asm("fma.rn.bf16x2 %0, %1, %2, %0;\n" : "+r"(h) : "r"(r[3]), "r"(X.w));
}
DEVI void gv_word(uint32_t w, const uint4& X, uint32_t& h) {
  const uint32_t M = 0x81C081C0u;
  uint32_t r[4];
  r[0] = w & M;
  { const uint32_t t = __funnelshift_l(w, w, 10); r[1] = t & M; r[2] = (t << 3) & M; }
  asm("mul.lo.u32 %0, %1, 0x4108;\n" : "=r"(r[3]) : "r"(w & 0x001B001Bu));
  r[3] &= M;
  asm("fma.rn.bf16x2 %0, %1, %2, %0;\n" : "+r"(h) : "r"(r[0]), "r"(X.x));
  asm("fma.rn.bf16x2 %0, %1, %2, %0;\n" : "+r"(h) : "r"(r[1]), "r"(X.y));
  asm("fma.rn.bf16x2 %0, %1, %2, %0;\n" : "+r"(h) : "r"(r[2]), "r"(X.z));
  asm("fma.rn.bf16x2 %0, %1, %2, %0;\n" : "+r"(h) : "r"(r[3]), "r"(X.w));
}

DEVI void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(count));
}
DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(bytes) : "memory");
}
DEVI void mbar_expect_only(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(bytes) : "memory");
}
DEVI void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(bar) : "memory");
}
DEVI void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "WAIT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra WAIT_%=;\n"
      "}\n" :: "r"(bar), "r"(parity) : "memory");
}
DEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEVI void bulk_g2s_h(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEVI uint64_t pol_evict_first() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p)); return p; }
DEVI uint64_t pol_evict_last() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(p)); return p; }
DEVI int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
DEVI void red_relaxed1(int* p) {
  asm volatile("red.relaxed.gpu.global.add.s32 [%0], 1;\n" :: "l"(p) : "memory");
}
DEVI void red_relaxed_n(int* p, int v) {
  asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
DEVI void red_release(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" :: "l"(p), "r"(v) : "memory");
}
DEVI int atom_add_acqrel_cta(int* p, int v) {
  int old;
  asm volatile("atom.acq_rel.cta.shared::cta.add.s32 %0, [%1], %2;\n" : "=r"(old) : "r"(smem_u32(p)), "r"(v) : "memory");
  return old;
}
DEVI int ld_acquire_cta(const int* p) {
  int v;
  asm volatile("ld.acquire.cta.shared::cta.b32 %0, [%1];\n" : "=r"(v) : "r"(smem_u32(p)) : "memory");
  return v;
}
DEVI void st_release_cta(int* p, int v) {
  asm volatile("st.release.cta.shared::cta.b32 [%0], %1;\n" :: "r"(smem_u32(p)), "r"(v) : "memory");
}
DEVI void fence_proxy_async() { asm volatile("fence.proxy.async.global;\n" ::: "memory"); }
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
template <int G> DEVI void wgmma_rs(float (&d)[G][4], const uint32_t (&a)[4], uint64_t desc, int acc_in);
template <> DEVI void wgmma_rs<1>(float (&d)[1][4], const uint32_t (&a)[4], uint64_t desc, int acc_in) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1, 0;\n}\n"
               : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc_in));
}
template <> DEVI void wgmma_rs<2>(float (&d)[2][4], const uint32_t (&a)[4], uint64_t desc, int acc_in) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0;\n}\n"
               : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc_in));
}
template <> DEVI void wgmma_rs<3>(float (&d)[3][4], const uint32_t (&a)[4], uint64_t desc, int acc_in) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %17, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, p, 1, 1, 0;\n}\n"
               : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc_in));
}
template <> DEVI void wgmma_rs<4>(float (&d)[4][4], const uint32_t (&a)[4], uint64_t desc, int acc_in) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}\n"
               : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc_in));
}
template <> DEVI void wgmma_rs<5>(float (&d)[5][4], const uint32_t (&a)[4], uint64_t desc, int acc_in) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %25, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, {%20,%21,%22,%23}, %24, p, 1, 1, 0;\n}\n"
               : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc_in));
}
template <> DEVI void wgmma_rs<6>(float (&d)[6][4], const uint32_t (&a)[4], uint64_t desc, int acc_in) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %29, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, p, 1, 1, 0;\n}\n"
               : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc_in));
}
template <> DEVI void wgmma_rs<7>(float (&d)[7][4], const uint32_t (&a)[4], uint64_t desc, int acc_in) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %33, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27}, {%28,%29,%30,%31}, %32, p, 1, 1, 0;\n}\n"
               : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc_in));
}
template <> DEVI void wgmma_rs<8>(float (&d)[8][4], const uint32_t (&a)[4], uint64_t desc, int acc_in) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}\n"
               : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc_in));
}
// SW128 K-major descriptor high bits: layout 1 (128B swizzle), 8-row group stride 4096 B, LBO 1 (unused)
constexpr uint64_t WG_DESC_HI = (1ull << 62) | ((uint64_t)(4096 >> 4) << 32) | (1ull << 16);
DEVI void consumer_bar() { asm volatile("bar.sync 1, 256;\n" ::: "memory"); }

constexpr int KDIM = 4096;
constexpr int NTHR = 256;
constexpr int NCW = 8;  // consumer warps
constexpr int NPRO = 1;  // weight stages issued before the previous kernel finishes (one keeps the start-up burst small)

// position of logical column j inside its 32-wide group after the K interleave
DEVI int kperm(int j) { return (j & ~31) | ((j & 15) << 1) | ((j >> 4) & 1); }
// logical column -> physical position in a GEMM whose stages are KSC wide with WKC K-split warps
template <int KSC, int WKC> DEVI int kperm4(int col) {
  constexpr int SW = KSC / 64;
  const int C = col >> 6, l = col & 63;
  const int s = C / SW, c = C % SW, stl = c / WKC, kw = c % WKC;
  const int u = stl >> 1, t1 = stl & 1;
  const int t0 = l >> 5, h = (l >> 4) & 1, v = (l >> 3) & 1, p = (l >> 2) & 1, jq = (l >> 1) & 1, kh = l & 1;
  const int Cp = s * SW + (2 * u + v) * WKC + kw;
  return 64 * Cp + 16 * (2 * p + jq) + 8 * kh + 2 * (2 * t1 + t0) + h;
}

struct RouteSmem {
  int cnt[32];
  int off[33];
  int ibase[33];
  int order[32];   // local experts by decreasing token count (heaviest work items first)
};

// Tokens per local expert and their exclusive prefix (every CTA computes the same thing).
// The pair list sorted by (expert, token) is implicit: pair q = off[e] + rank of the token among
// the tokens routed to e. The prep kernel writes q -> pair id (token*8+slot) to qpid.
DEVI void count_routes(RouteSmem& rs, const int* __restrict__ ids, int M, int lstart, bool pad = false) {
  const int tid = threadIdx.x, lane = tid & 31;
  if (tid < 32) rs.cnt[tid] = 0;
  __syncthreads();
  // M * 8 ids, read 4 at a time (the ids tensor is a fresh contiguous int32 allocation)
  const uint4* ids4 = reinterpret_cast<const uint4*>(ids);
  for (int i = tid; i < M * 2; i += blockDim.x) {
    const uint4 v = ids4[i];
    const int e0 = (int)v.x - lstart, e1 = (int)v.y - lstart, e2 = (int)v.z - lstart, e3 = (int)v.w - lstart;
    if ((unsigned)e0 < 32u) atomicAdd(&rs.cnt[e0], 1);
    if ((unsigned)e1 < 32u) atomicAdd(&rs.cnt[e1], 1);
    if ((unsigned)e2 < 32u) atomicAdd(&rs.cnt[e2], 1);
    if ((unsigned)e3 < 32u) atomicAdd(&rs.cnt[e3], 1);
  }
  __syncthreads();
  if (tid < 32) {
    int v = rs.cnt[lane];
    if (pad) v = (v + 7) & ~7;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { int t = __shfl_up_sync(0xffffffffu, v, o); if (lane >= o) v += t; }
    rs.off[lane + 1] = v;
    if (lane == 0) rs.off[0] = 0;
  }
  __syncthreads();
}

// Activation layout shared by GEMM inputs: [stage][q][KS] bf16 with the 16-byte chunks of each
// row XOR-swizzled by (q & 7), so one bulk copy per stage brings a chunk of consecutive pairs and
// ldmatrix stays conflict-free. Within each 32-wide K group the order is interleaved (kperm).
template <int KS, bool CAN = false>
DEVI size_t act_index(int q, int k, int PST) {
  const int s = k / KS, kk = k % KS;
  if constexpr (CAN)  // [stage][q/8][kk/64][q%8][64]: 8-row x 128 B SW128 atoms (wgmma K-major B)
    return ((size_t)s * PST + (q & ~7)) * KS + (kk >> 6) * 512 + (q & 7) * 64 + (((((kk >> 3) & 7) ^ (q & 7))) << 3) + (kk & 7);
  return ((size_t)s * PST + q) * KS + ((((kk >> 3) ^ (q & 7))) << 3) + (kk & 7);
}

struct Item { int e, T, cnt, pbase, pr; };

// x -> sorted/staged/swizzled copy per local pair (K-interleaved: out[2q+h] = in[16h+q] per 32
// group), q -> pair map, zero ssq. One block per token.
template <int KS, bool CAN = false, int PWK = 1>
__global__ void __launch_bounds__(128) moe_prep(const __nv_bfloat16* __restrict__ x, const int* __restrict__ ids,
                                                __nv_bfloat16* __restrict__ xg, int* __restrict__ qpid,
                                                float* __restrict__ ssq, int* __restrict__ wctr, int M, int lstart) {
  griddep_launch();
  const int t = blockIdx.x, gi = threadIdx.x;
  // thread gi builds output chunks j = gi + 128 r: out[8j + 2m + h] = x[32 (j >> 2) + 16 h + 4 (j & 3) + m]
  const uint2* xr = reinterpret_cast<const uint2*>(x + (size_t)t * KDIM);
  uint2 lo[4], hi[4];
  if (M == 1) {
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int j = gi + 128 * r;
      lo[r] = xr[8 * (j >> 2) + (j & 3)];
      hi[r] = xr[8 * (j >> 2) + 4 + (j & 3)];
    }
  } else {  // pair-shared scale blocks: element (t, h) of chunk j <- x[B(t >> 1) + 32 (t & 1) + 16 h]
    const unsigned short* xh = reinterpret_cast<const unsigned short*>(xr);
    constexpr int SW = KS / 64;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int j = gi + 128 * r;
      const int C = j >> 3, jj = j & 7;
      const int sg = C / SW, c = C % SW, st = c / PWK, kw = c % PWK;
      const int b8 = 8 * (st & 1) + 2 * jj;  // 8v + 4p + 2j + kh with jj = 4p + 2j + kh... (2*jj = 8p+4j+2kh) halved below
      const int bb = 8 * (st & 1) + (jj >> 2) * 4 + ((jj >> 1) & 1) * 2 + (jj & 1);
      const int B0 = 64 * (sg * SW + (st & ~1) * PWK + kw) + bb;
      const int B1 = 64 * (sg * SW + ((st & ~1) + 1) * PWK + kw) + bb;
      (void)b8;
      auto pk = [&](int a, int b) { return (uint32_t)xh[a] | ((uint32_t)xh[b] << 16); };
      lo[r] = make_uint2(pk(B0, B0 + 32), pk(B1, B1 + 32));
      hi[r] = make_uint2(pk(B0 + 16, B0 + 48), pk(B1 + 16, B1 + 48));
    }
  }
  __shared__ int cnt[32], cb[32], off[33], qs[8];
  if (gi < 32) { cnt[gi] = 0; cb[gi] = 0; }
  __syncthreads();
  const uint4* ids4 = reinterpret_cast<const uint4*>(ids);
  for (int i = gi; i < M * 2; i += 128) {
    const uint4 v = ids4[i];
    const bool before = i < t * 2;  // these 4 ids belong to earlier tokens
    const int ev[4] = {(int)v.x - lstart, (int)v.y - lstart, (int)v.z - lstart, (int)v.w - lstart};
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      if ((unsigned)ev[u] < 32u) {
        atomicAdd(&cnt[ev[u]], 1);
        if (before) atomicAdd(&cb[ev[u]], 1);
      }
    }
  }
  __syncthreads();
  if (gi < 32) {
    int v = cnt[gi];
    if (CAN) v = (v + 7) & ~7;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { int u = __shfl_up_sync(0xffffffffu, v, o); if (gi >= o) v += u; }
    off[gi + 1] = v;
    if (gi == 0) off[0] = 0;
  }
  __syncthreads();
  if (gi < 8) {
    int e = ids[t * 8 + gi] - lstart;
    int q = -1;
    if ((unsigned)e < 32u) { q = off[e] + cb[e]; qpid[q] = t * 8 + gi; }
    qs[gi] = q;
  }
  __syncthreads();
  uint4 o[4];
#pragma unroll
  for (int r = 0; r < 4; ++r)
    o[r] = make_uint4(__byte_perm(lo[r].x, hi[r].x, 0x5410), __byte_perm(lo[r].x, hi[r].x, 0x7632),
                      __byte_perm(lo[r].y, hi[r].y, 0x5410), __byte_perm(lo[r].y, hi[r].y, 0x7632));
  if (M == 1) {  // GEMV path: activations prescaled by 2^100 (exact)
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      o[r].x = bmul2(o[r].x, 0x71807180u); o[r].y = bmul2(o[r].y, 0x71807180u);
      o[r].z = bmul2(o[r].z, 0x71807180u); o[r].w = bmul2(o[r].w, 0x71807180u);
    }
  }
  const int PST = M * 8 + (CAN ? 224 : 0);
  for (int s = 0; s < 8; ++s) {
    const int q = qs[s];
    if (q < 0) continue;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      uint4* dst = reinterpret_cast<uint4*>(xg + act_index<KS, CAN>(q, 8 * (gi + 128 * r), PST));
      *dst = o[r];
    }
  }
  if (t == 0) {
    for (int i = gi; i < M * 8; i += 128) ssq[i] = 0.f;
    if (gi < 34) wctr[gi] = 0;
  }
}

// MODE 1: X = staged x (act_index<KS>), W = W13 tiles (each m-tile: 8 gate + 8 up rows),
//         out = staged inter (act_index<KSO>, the next GEMM's stage width).
// MODE 2: X = staged inter, W = W2 tiles, out = y fp32 [M*8, 4096] (by pair id) and ssq.
// A stage = STEPS sub-steps; in sub-step st, warp (mt, kw) handles 64-wide k chunk st*WK + kw.
template <int MODE, int WM, int WK, int NT, int S, int STEPS, int KSO, int WKO = 1, int CMPA = 0, int XF = 0>
__global__ void __launch_bounds__((MODE == 1 && NT == 64) ? 320 : 288, (NT == 8) ? (S == 3 ? 2 : 3) : (NT == 32 ? (MODE == 1 ? 3 : 2) : (NT == 64 ? 2 : 0))) moe_gemm(
    const uint8_t* __restrict__ wq, const float* __restrict__ gsc,
    const __nv_bfloat16* __restrict__ X, const int* __restrict__ ids, const int* __restrict__ qpid,
    int M, int lstart,
    __nv_bfloat16* __restrict__ out_inter, __nv_bfloat16* __restrict__ out_y, float* __restrict__ ssq,
    const float* __restrict__ normw1, int* __restrict__ wctr, int dep_tiles) {
  static_assert(WM * WK == NCW, "8 consumer warps");
  constexpr int KS = STEPS * WK * 64;            // k per stage
  constexpr int NSTG = KDIM / KS;                // stages per item
  constexpr int ROWS = WM * 16;                  // weight rows per tile
  constexpr int OUTC = (MODE == 1) ? ROWS / 2 : ROWS;
  constexpr int TILES = 4096 / OUTC;
  constexpr bool CMP = CMPA && !(NT == 8 && S == 3);  // 5-bit scale stream after the codes
  constexpr bool GVC = CMPA && (NT == 8 && S == 3);               // same for the GEMV kernels
  constexpr int SUB = (CMP || GVC) ? NCW * 512 : NCW * 576;  // bytes per sub-step: codes 4096 | scales 512
  constexpr int SCW = (STEPS / 4) * 176;           // CMP: scale bytes per warp per stage
  constexpr int WB = (CMP || GVC) ? STEPS * SUB + NCW * SCW : STEPS * SUB;
  constexpr int XROWB = KS * 2;                  // activation bytes per row per stage
  constexpr int WBS = (NT >= 32) ? ((WB + 1023) & ~1023) : WB;  // smem weight region (X tile 1024-aligned)
  constexpr int ST = WBS + NT * XROWB;
  constexpr int NG = NT / 8;
  constexpr int NTP = NT + 1;
  constexpr int RED = (WK > 1) ? WK * ROWS * NTP * 4 : 0;

  extern __shared__ __align__(128) uint8_t smem_raw[];
  constexpr bool CAN = (NT >= 32);  // canonical (wgmma) activation layout, 1024-aligned stage ring
  uint8_t* const smem = smem_raw + (CAN ? ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u) : 0u);  // keeps the shared address space
  __shared__ RouteSmem rs;
  __shared__ __align__(8) uint64_t bars[2 * S];
  __shared__ __align__(8) uint64_t wbars[2];
  __shared__ int s_spec;
  constexpr bool EARLY = NT >= 16 || (MODE == 2 && (XF & 1));  // GEMM2 starts per expert as soon as its GEMM1 items are done
  constexpr bool MT2K = (NT == 64 && MODE == 1) && WM == 8 && WK == 1 && S == 2 && !(NT == 8 && S == 3);  // pair items: 2 tiles, <=8 tokens
  __shared__ int s_item[S];
  __shared__ uint4 s_dec[S];   // decoded item of the slot's first stage (e, T, cnt, pbase)
  __shared__ float s_gs[32];   // global scales of the local experts (x 2^22)
  __shared__ int s_fin, s_fe[16], s_pend, s_nit;  // GEMM1 items finished by this CTA and their experts
  __shared__ int s_done[2];   // warps finished with the current item (by item parity)   // work item whose first stage sits in this slot (-1: no more work)
  float* red = reinterpret_cast<float*>(smem + S * ST);
  const int PST = M * 8 + (CAN ? 224 : 0);

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  constexpr bool OV = (NT == 8 && S == 3) || NT == 16;
  constexpr bool GV = (NT == 8 && S == 3);
  constexpr bool PDQ = GV && MODE == 2;
  constexpr int NPD = 2;
  constexpr bool NP1 = false;  // GEMV GEMM1 without the prep kernel  // M == 1: CUDA-core GEMV (no tensor cores)  // M == 1 kernels: keep loop constants in registers
  uint32_t k16 = 16u + (blockDim.x >> 12);
  uint32_t c7 = 0x70007000u + (blockDim.x >> 12);
  if constexpr (OV) asm volatile("" : "+r"(k16), "+r"(c7));
  if (tid == 0 && !(MODE == 1 && NT >= 16)) griddep_launch();
  const float gs_r = ((NT >= 16 || (MODE == 2 && (XF & 1))) && tid < 32) ? gsc[tid] : 0.f;
  const uint32_t bar0 = smem_u32(bars);
  bool spec = false;  // first weight stage already issued (producer thread only)
  if (tid == NCW * 32) {
    for (int i = 0; i < S; ++i) { mbar_init(bar0 + 8 * i, 1); mbar_init(bar0 + 8 * (S + i), NCW); }
    if constexpr (PDQ) { mbar_init(smem_u32(wbars), 1); mbar_init(smem_u32(wbars) + 8, 1); s_spec = 0; }
    s_done[0] = 0; s_done[1] = 0; s_fin = 0; s_pend = 0; s_nit = 0;
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if constexpr (NT == 8) {
      if (M == 1) {
        // one token: every local expert has count 1, so the item order is expert index order
        const uint4* ids4 = reinterpret_cast<const uint4*>(ids);
        const uint4 v0 = ids4[0], v1 = ids4[1];
        const int ev[8] = {(int)v0.x, (int)v0.y, (int)v0.z, (int)v0.w, (int)v1.x, (int)v1.y, (int)v1.z, (int)v1.w};
        uint32_t mask = 0;
#pragma unroll
        for (int u = 0; u < 8; ++u) { const int e = ev[u] - lstart; if ((unsigned)e < 32u) mask |= 1u << e; }
        const int p = (int)blockIdx.x / TILES;
        if (p < __popc(mask)) {
          for (int r = 0; r < p; ++r) mask &= mask - 1;
          const int e = __ffs(mask) - 1, T = (int)blockIdx.x % TILES;
          constexpr int NSP = (MODE == 1) ? 1 : ((NT == 8 && S == 3) ? 2 : S);  // GEMM2 prologue fills the whole ring
#pragma unroll
          for (int jj = 0; jj < NSP; ++jj) {
            const uint32_t wbj = PDQ ? (smem_u32(wbars) + 8 * jj) : (bar0 + 8 * jj);
            if constexpr (PDQ) mbar_expect_tx(wbj, WB); else mbar_expect_only(wbj, WB);
            bulk_g2s_h(smem_u32(smem) + jj * ST, wq + (((size_t)e * TILES + T) * NSTG + jj) * WB, WB, wbj, pol_evict_first());
          }
          spec = true;
          if constexpr (PDQ) s_spec = 1;
        }
      }
    }
  }

  count_routes(rs, ids, M, lstart, CAN);
  if (tid < 32) {
    const int c = rs.cnt[tid];
    int rank = 0;
#pragma unroll
    for (int o = 0; o < 32; ++o) {
      const int co = __shfl_sync(0xffffffffu, c, o);
      rank += (co > c) || (co == c && o < tid);
    }
    {
      const int nz = __popc(__ballot_sync(0xffffffffu, c > 0));
      int pos = rank;
      if (NT >= 32 && rank < nz) pos = (rank < (nz + 1) / 2) ? 2 * rank : 2 * (nz - 1 - rank) + 1;
      rs.order[pos] = tid;
    }
    __syncwarp();
    const int ce = rs.cnt[rs.order[tid]];
    int v = (MT2K && ce > 0 && ce <= 16) ? TILES / 2 : ((ce + NT - 1) / NT) * TILES;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { int t = __shfl_up_sync(0xffffffffu, v, o); if (tid >= o) v += t; }
    rs.ibase[tid + 1] = v;
    if (tid == 0) rs.ibase[0] = 0;
  }
  if ((NT >= 16 || (MODE == 2 && (XF & 1))) && tid < 32) s_gs[tid] = gs_r * 4194304.f;
  __syncthreads();
  const int total = rs.ibase[32];
  if constexpr (NP1) {
    if (blockIdx.x == 0) {
      if (tid < 8) { const int e = ids[tid] - lstart; if ((unsigned)e < 32u) const_cast<int*>(qpid)[rs.off[e]] = tid; ssq[tid] = 0.f; }
      if (tid >= 1 && tid < 34) wctr[tid] = 0;
    }
  }
  static_assert(NSTG >= S, "an item spans at least S stages");

  // work items: the first one per CTA is static (blockIdx.x), the rest come from an atomic
  // counter (zeroed by the prep kernel) so faster CTAs take more items
  int phint = 0;
  auto decode = [&](int it) {
    Item r;
    int p = phint;
    while (rs.ibase[p + 1] <= it) ++p;
    phint = p;
    const int e = rs.order[p];
    const int loc = it - rs.ibase[p];
    const int cnt_e = rs.cnt[e];
    r.pr = 0;
    if constexpr (MT2K) if (cnt_e <= 16) { r.e = e; r.T = 2 * loc; r.cnt = cnt_e; r.pbase = rs.off[e]; r.pr = 1; return r; }
    const int nch = (cnt_e + NT - 1) / NT;
    const int ch = loc % nch;
    r.e = e; r.T = loc / nch; r.cnt = min(NT, cnt_e - ch * NT); r.pbase = rs.off[e] + ch * NT;
    return r;
  };
  const uint32_t sbase = smem_u32(smem);
  constexpr bool PW9 = MODE == 1 && EARLY && NT == 64;  // 10th warp publishes GEMM1 items

  if (warp == NCW) {
    // ---------------- producer (one thread) ----------------
    if (lane == 0) {
      int it = blockIdx.x;
      // prologue: weights of the first S stages do not depend on the previous kernel
      int npro = 0;
      if (it < total) {
        const Item ci = decode(it);
        s_item[0] = it;
        s_dec[0] = make_uint4(ci.e, ci.T, (MT2K ? (ci.cnt | (ci.pr << 16)) : ci.cnt), ci.pbase);
        constexpr int NP = (MODE == 1) ? ((NT == 8 && S == 3) ? 1 : NPRO) : ((NT == 8 && S == 3) ? 2 : S);
        npro = NP;
        for (int j = 0; j < NP; ++j) {
          const uint32_t fb = bar0 + 8 * j;
          if ((j == 0 || MODE == 2) && spec) { mbar_expect_tx(fb, (NP1 ? 0 : (CAN ? ((ci.cnt + 7) & ~7) : ci.cnt)) * XROWB); continue; }  // weights already in flight
          mbar_expect_tx(fb, (ci.pr ? 2 * WB : WB) + (NP1 ? 0 : (CAN ? ((ci.cnt + 7) & ~7) : ci.cnt)) * XROWB);
          bulk_g2s_h(sbase + j * ST, wq + (((size_t)ci.e * TILES + ci.T) * NSTG + j) * WB, WB, fb, pol_evict_first());
          if (MT2K && ci.pr) bulk_g2s_h(sbase + j * ST + WBS, wq + (((size_t)ci.e * TILES + ci.T + 1) * NSTG + j) * WB, WB, fb, pol_evict_first());
        }
      }
      if constexpr (MODE == 1 || !EARLY) griddep_wait();
      int* done1 = wctr + (MODE == 1 ? 2 : 1);  // per-expert count of finished GEMM1 items
      constexpr bool PUB = MODE == 1 && EARLY && NT == 16;
      int pub = 0, nit = 0;
      auto publish = [&]() {
        if constexpr (PUB) {
          const int fin = ld_acquire_cta(&s_fin);
          if (pub < fin) {
            fence_proxy_async();
            while (pub < fin) { red_release(done1 + s_fe[pub & 15], 1); ++pub; }
          }
        }
      };
      int j = 0;
      while (true) {
        if (it >= total) {
          const int slot = j % S;
          if (j >= S) mbar_wait(bar0 + 8 * (S + slot), ((j / S) & 1) ^ 1);
          s_item[slot] = -1;
          mbar_arrive(bar0 + 8 * slot);
          if constexpr (PUB) while (pub < nit) { publish(); if (pub < nit) __nanosleep(32); }
          if constexpr (PW9) { s_nit = nit; st_release_cta(&s_pend, 1); }
          break;
        }
        const Item ci = decode(it);
        ++nit;
        for (int st = 0; st < NSTG; ++st, ++j) {
          const int slot = j % S;
          const uint32_t fb = bar0 + 8 * slot;
          publish();
          if (j >= npro) {
            if (j >= S) { mbar_wait(bar0 + 8 * (S + slot), ((j / S) & 1) ^ 1); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }  // consumers' generic reads before the async-proxy refill
            if (st == 0) { s_item[slot] = it; s_dec[slot] = make_uint4(ci.e, ci.T, (MT2K ? (ci.cnt | (ci.pr << 16)) : ci.cnt), ci.pbase); }
            mbar_expect_tx(fb, (ci.pr ? 2 * WB : WB) + (NP1 ? 0 : (CAN ? ((ci.cnt + 7) & ~7) : ci.cnt)) * XROWB);
            bulk_g2s_h(sbase + slot * ST, wq + (((size_t)ci.e * TILES + ci.T) * NSTG + st) * WB, WB, fb, pol_evict_first());
            if (MT2K && ci.pr) bulk_g2s_h(sbase + slot * ST + WBS, wq + (((size_t)ci.e * TILES + ci.T + 1) * NSTG + st) * WB, WB, fb, pol_evict_first());
          }
          if constexpr (MODE == 2 && EARLY) {
            if (st == 0) {  // the expert's intermediate must be complete before its first X copy
              const int n1t = (dep_tiles >> 16) ? (dep_tiles >> 16) : NT;
              const int tgt = (dep_tiles & 0xFFFF) * ((rs.cnt[ci.e] + n1t - 1) / n1t);
              while (ld_acquire(done1 + ci.e) < tgt) __nanosleep(64);
              fence_proxy_async();
            }
          }
          if constexpr (!NP1) bulk_g2s(sbase + slot * ST + WBS + ((MT2K && ci.pr) ? WBS : 0), X + ((size_t)st * PST + ci.pbase) * KS, (CAN ? ((ci.cnt + 7) & ~7) : ci.cnt) * XROWB, fb);
        }
        it = NP1 ? it + (int)gridDim.x : atomicAdd(wctr, 1) + (int)gridDim.x;
      }
    }
    return;
  }
  if (warp == NCW + 1) {  // ---------------- publisher (NT64 GEMM1) ----------------
    if constexpr (PW9) {
      if (lane == 0) {
        int* done1 = wctr + 2;
        int pub = 0;
        while (true) {
          const int fin = ld_acquire_cta(&s_fin);
          if (pub < fin) {
            fence_proxy_async();
            asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
            while (pub < fin) { const int fv = s_fe[pub & 15]; if (fv >> 8) red_relaxed_n(done1 + (fv & 255), 1 + (fv >> 8)); else red_relaxed1(done1 + fv); ++pub; }
          } else {
            if (ld_acquire_cta(&s_pend) && pub >= *(volatile int*)&s_nit) break;
            __nanosleep(64);
          }
        }
      }
    }
    return;
  }

  // ---------------- consumers ----------------
  uint32_t pd[PDQ ? NPD : 1][4][4];
  bool pdv = false;
  if constexpr (PDQ) {
    if (s_spec) {
      mbar_wait(smem_u32(wbars), 0);
      pdv = true;
#pragma unroll
      for (int st = 0; st < NPD; ++st) {
        const uint4 q = *reinterpret_cast<const uint4*>(smem + st * SUB + warp * 512 + lane * 16);
        gv_deq(q.x, pd[st][0]); gv_deq(q.y, pd[st][1]); gv_deq(q.z, pd[st][2]); gv_deq(q.w, pd[st][3]);
      }
    }
  }
  if constexpr (MODE == 1 || !EARLY) griddep_wait();
  if constexpr (MODE == 1 && EARLY) { if (tid == 0) griddep_launch(); }  // prep (counter zeroing) is done
  if constexpr (NP1) {  // x row: K-interleaved (out[8j+2m+h] = x[32(j>>2)+16h+4(j&3)+m]) and x 2^100, into slot 0's X area
    const uint2* xr = reinterpret_cast<const uint2*>(X);
    uint4* xb = reinterpret_cast<uint4*>(smem + WB);
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int jj = tid + 256 * r;
      const uint2 lo = xr[8 * (jj >> 2) + (jj & 3)], hi = xr[8 * (jj >> 2) + 4 + (jj & 3)];
      uint4 o = make_uint4(__byte_perm(lo.x, hi.x, 0x5410), __byte_perm(lo.x, hi.x, 0x7632), __byte_perm(lo.y, hi.y, 0x5410), __byte_perm(lo.y, hi.y, 0x7632));
      o.x = bmul2(o.x, 0x71807180u); o.y = bmul2(o.y, 0x71807180u); o.z = bmul2(o.z, 0x71807180u); o.w = bmul2(o.w, 0x71807180u);
      xb[jj] = o;
    }
    consumer_bar();
  }
  int nitem = 0;
  const int g = lane >> 2, t4 = lane & 3;
  const int mt = warp % WM, kw = warp / WM;
  const int mi = lane >> 3, rr = lane & 7;
  uint32_t q_off = warp * 512 + lane * 16;
  uint32_t s_off = 4096 + warp * 64 + g * 8;
  uint32_t s_off1 = s_off + (lane & 1) * 4 + ((lane & 3) >> 1) * SUB;  // pair-shared scale word of this lane
  if constexpr (OV) asm volatile("" : "+r"(q_off), "+r"(s_off), "+r"(s_off1));
  uint32_t c_off = STEPS * SUB + warp * SCW + (lane / 3) * 16 + (lane % 3) * 4;  // CMP: own scale word
  uint32_t c_off2 = STEPS * SUB + warp * SCW + (lane / 3) * 16 + 12;             // CMP: triple-shared word
  uint32_t c_rot = (5u * (lane % 3) + 28u) & 31u;
  const uint32_t c_gsh = 10u * (lane % 3);
  uint32_t c_offb = STEPS * SUB + warp * SCW + 168;  // CMP: group addend word (base code)
  uint32_t c_one = 1u + (blockDim.x >> 12);
  const int m0 = (mi >> 1) * 2 + (mi & 1);
  int j = 0;
  while (true) {
    {
      const int slot = j % S;
      mbar_wait(bar0 + 8 * slot, (j / S) & 1);
    }
    const int itx = s_item[j % S];
    if (itx < 0) break;
    Item ci;
    int prq = 0;
    { const uint4 dd = s_dec[j % S]; ci.e = (int)dd.x; ci.T = (int)dd.y; ci.cnt = MT2K ? (int)(dd.z & 0xFFFFu) : (int)dd.z; ci.pbase = (int)dd.w; if constexpr (MT2K) prq = (int)(dd.z >> 16); }
    const int key = (ci.pbase + rr) & 7;
    uint32_t x_off = CAN ? (WBS + rr * 128 + kw * 1024 + ((m0 ^ key) << 4)) : (WBS + rr * XROWB + kw * 128 + ((m0 ^ key) << 4));
    uint32_t x_off2 = (((m0 + 4) ^ key) - (m0 ^ key)) * 16;
    if (MT2K && prq) x_off += WBS;
    float acc2[3][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    if constexpr (OV) asm volatile("" : "+r"(x_off), "+r"(x_off2));
    const int ngr = (ci.cnt + 7) >> 3;
    float acc[NG][4];
#pragma unroll
    for (int i = 0; i < NG; ++i) { acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f; }
    // epilogue scale factors, read before the main loop to hide their latency
    float scl = (NT >= 16 || (MODE == 2 && (XF & 1))) ? s_gs[ci.e] : gsc[ci.e];
    float nw0 = 0.f, nw1 = 0.f;
    if constexpr (MODE == 2 && WK == 1 && NT != 32) {
      const int r0 = ci.T * ROWS + mt * 16 + g;
      nw0 = normw1[r0]; nw1 = normw1[r0 + 8];
    }
    int ep_pid = 0;
    float ep_nw = 0.f;
    if constexpr (MODE == 2 && WK > 1) {
      if (tid < ci.cnt * OUTC) { ep_pid = qpid[ci.pbase + tid / OUTC]; ep_nw = normw1[ci.T * OUTC + tid % OUTC]; }
    }
    // main loop, specialized on the number of 8-token groups that hold valid tokens
    auto mainloop = [&](auto ngr_c) {
      constexpr int NGR = decltype(ngr_c)::value;
      // independent accumulator sets (A register i -> set i*NS/4): shorter dependent mma chains
      constexpr int NS = (NT == 32 && MODE == 1) ? 2 : ((NGR == 1) ? ((NT == 8 && MODE == 1) ? 4 : 2) : ((NGR == 2 || (NGR == 3 && NT == 32)) ? 2 : 1));
      if constexpr ((NT == 64 || (NT == 32 && S == 2)) && WM == 8 && WK == 1 && NGR >= (NT == 32 ? 2 : 3)) {
        float (&d)[NGR][4] = *reinterpret_cast<float (*)[NGR][4]>(&acc[0][0]);
        static_assert(NGR < 0 || (S == 2 && NSTG % 2 == 0), "slot = stage parity");
        uint32_t ph_h = (uint32_t)(j / S) & 1u;  // both stages of an s2 iteration share the ring phase
        for (int s2 = 0; s2 < NSTG; s2 += 2, ph_h ^= 1u)
#pragma unroll
        for (int u = 0; u < 2; ++u, ++j) {
          const int slot = u;  // every item spans an even number of stages, so items start on slot 0
          mbar_wait(bar0 + 8 * slot, ph_h);
          const uint8_t* sp = smem + slot * ST;
          const int s = s2 + u;
          const uint64_t dbase = WG_DESC_HI | (uint64_t)(((sbase + slot * ST + WBS) >> 4) & 0x3FFFu);
          constexpr int PB = (MODE == 2) ? 2 : 1;
          uint32_t sa0 = 0u, sb0 = 0u, cwo = 0u, cws = 0u, cb = 0u;
#pragma unroll
          for (int st0 = 0; st0 < STEPS; st0 += PB) {
            uint32_t a[PB][4][4];
#pragma unroll
            for (int p = 0; p < PB; ++p) {
              const int st = st0 + p;
              const uint4 q = *reinterpret_cast<const uint4*>(sp + st * SUB + q_off);
              if constexpr (CMP) {
                if ((st & 3) == 0) {
                  cwo = *reinterpret_cast<const uint32_t*>(sp + c_off + (st >> 2) * 176);
                  cws = *reinterpret_cast<const uint32_t*>(sp + c_off2 + (st >> 2) * 176);
                  if (st == 0) cb = *reinterpret_cast<const uint32_t*>(sp + c_offb);
                  sa0 = c5_s0(cwo, k16, cb); sb0 = c5_s1(cwo, cb);
                } else if ((st & 3) == 2) {
                  sa0 = c5_s2(cwo, cb); sb0 = c5_r(cws, c_rot, c_one, cb);
                }
              } else if ((st & 1) == 0) {
                const uint32_t scw = *reinterpret_cast<const uint32_t*>(sp + st * SUB + s_off1);
                sa0 = and_or(scw, c7); sb0 = and_or(__funnelshift_l(scw, scw, 8), c7);
              }
              dequant_word<true>(q.x, sa0, sb0, a[p][0]);
              dequant_word<true>(q.y, sa0, sb0, a[p][1]);
              dequant_word<true>(q.z, sa0, sb0, a[p][2]);
              dequant_word<true>(q.w, sa0, sb0, a[p][3]);
            }
            const int ain = (s | st0) != 0;
            wg_fence();
#pragma unroll
            for (int p = 0; p < PB; ++p)
#pragma unroll
              for (int i = 0; i < 4; ++i) wgmma_rs<NGR>(d, a[p][i], dbase + (uint64_t)((st0 + p) * 64 + i * 2), (p | i) ? 1 : ain);
            wg_commit();
            wg_wait<0>();
          }
          __syncwarp();
          if (lane == 0) mbar_arrive(bar0 + 8 * (S + slot));
        }
        return;
      }
      float ax[NS][NGR][4];
#pragma unroll
      for (int u = 0; u < NS; ++u)
#pragma unroll
        for (int i = 0; i < NGR; ++i) { ax[u][i][0] = ax[u][i][1] = ax[u][i][2] = ax[u][i][3] = 0.f; }
      int slot_i = j % S;
      uint32_t ph_i = (uint32_t)(j / S) & 1u;
      constexpr bool LU = (S == 2 && NSTG % 2 == 0 && !OV);
      uint32_t ph_l = ph_i;  // LU: both stages of an s2 iteration share the ring phase
      for (int s2 = 0; s2 < NSTG; s2 += (LU ? 2 : 1), ph_l ^= (LU ? 1u : 0u))
#pragma unroll
      for (int u = 0; u < (LU ? 2 : 1); ++u, ++j) {
        const int slot = LU ? u : (OV ? slot_i : j % S);
        mbar_wait(bar0 + 8 * slot, LU ? ph_l : (OV ? ph_i : ((j / S) & 1)));
        const uint8_t* sp = smem + slot * ST;
        const uint32_t xs = sbase + slot * ST + x_off;
        uint32_t sa0 = 0u, sb0 = 0u, cwo = 0u, cws = 0u, cb = 0u;
#pragma unroll
        for (int st = 0; st < STEPS; ++st) {
          const uint4 q = *reinterpret_cast<const uint4*>(sp + st * SUB + q_off);
          if constexpr (CMP) {
            if ((st & 3) == 0) {
              cwo = *reinterpret_cast<const uint32_t*>(sp + c_off + (st >> 2) * 176);
              cws = *reinterpret_cast<const uint32_t*>(sp + c_off2 + (st >> 2) * 176);
              if (st == 0) cb = *reinterpret_cast<const uint32_t*>(sp + c_offb);
              sa0 = c5_s0(cwo, k16, cb); sb0 = c5_s1(cwo, cb);
            } else if ((st & 3) == 2) {
              sa0 = c5_s2(cwo, cb); sb0 = c5_r(cws, c_rot, c_one, cb);
            }
          } else if ((st & 1) == 0) {
            const uint32_t scw = *reinterpret_cast<const uint32_t*>(sp + st * SUB + s_off1);
            if constexpr (WM == 8 || NT == 8) {  // rotated scale word layout (see _place_scales)
              sa0 = and_or(scw, c7); sb0 = and_or(__funnelshift_l(scw, scw, 8), c7);
            } else {
              sa0 = scale_lo_r(scw, k16); sb0 = scale_hi_p(scw, k16);
            }
          }
          uint32_t a[4][4];
          dequant_word<true>(q.x, sa0, sb0, a[0]);
          dequant_word<true>(q.y, sa0, sb0, a[1]);
          dequant_word<true>(q.z, sa0, sb0, a[2]);
          dequant_word<true>(q.w, sa0, sb0, a[3]);
          const uint32_t xst = xs + st * WK * (CAN ? 1024 : 128);
          // two k-halves: B fragments of all token groups for one half, then its mmas
#pragma unroll
          if constexpr (NGR <= 4) {
#pragma unroll
          for (int hf = 0; hf < 2; ++hf) {
            uint32_t b[NGR][4];
#pragma unroll
            for (int ng = 0; ng < NGR; ++ng)
              ldsm_x4(xst + ng * 8 * XROWB + (hf ? x_off2 : 0u), b[ng][0], b[ng][1], b[ng][2], b[ng][3]);
#pragma unroll
            for (int i = 2 * hf; i < 2 * hf + 2; ++i)
#pragma unroll
              for (int ng = 0; ng < NGR; ++ng)
                mma_bf16(ax[i * NS / 4][ng], a[i], b[ng][(i & 1) * 2], b[ng][(i & 1) * 2 + 1]);
          }
          } else {
#pragma unroll
          for (int hf = 0; hf < 2; ++hf) {
            constexpr int GC = (NGR > 4) ? (NGR + 1) / 2 : NGR;  // token groups per B-fragment batch
#pragma unroll
            for (int g0 = 0; g0 < NGR; g0 += GC) {
              uint32_t b[GC][4];
#pragma unroll
              for (int u = 0; u < GC; ++u)
                if (g0 + u < NGR)
                  ldsm_x4(xst + (g0 + u) * 8 * XROWB + (hf ? x_off2 : 0u), b[u][0], b[u][1], b[u][2], b[u][3]);
#pragma unroll
              for (int i = 2 * hf; i < 2 * hf + 2; ++i)
#pragma unroll
                for (int u = 0; u < GC; ++u)
                  if (g0 + u < NGR)
                    mma_bf16(ax[i * NS / 4][g0 + u], a[i], b[u][(i & 1) * 2], b[u][(i & 1) * 2 + 1]);
            }
          }
          }
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(bar0 + 8 * (S + slot));
        if constexpr (OV) { if (++slot_i == S) { slot_i = 0; ph_i ^= 1u; } }
      }
#pragma unroll
      for (int ng = 0; ng < NGR; ++ng)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float v = ax[0][ng][i];
#pragma unroll
          for (int u = 1; u < NS; ++u) v += ax[u][ng][i];
          acc[ng][i] = v;
        }
    };
    auto mainloop_pair = [&](auto ngr_c) {
      constexpr int NGR = decltype(ngr_c)::value;
      if constexpr (MT2K) {
        float ax[NGR][4], bx[NGR][4];
#pragma unroll
        for (int u = 0; u < NGR; ++u)
#pragma unroll
          for (int i = 0; i < 4; ++i) { ax[u][i] = 0.f; bx[u][i] = 0.f; }
        uint32_t ph_l = (uint32_t)(j / S) & 1u;
        for (int s2 = 0; s2 < NSTG; s2 += 2, ph_l ^= 1u)
#pragma unroll
        for (int u = 0; u < 2; ++u, ++j) {
          const int slot = u;
          mbar_wait(bar0 + 8 * slot, ph_l);
          const uint8_t* sp = smem + slot * ST;
          const uint8_t* sq = sp + WBS;
          const uint32_t xs = sbase + slot * ST + x_off;
          uint32_t sa0 = 0u, sb0 = 0u, sa1 = 0u, sb1 = 0u, cwo = 0u, cws = 0u, cb = 0u, cwo1 = 0u, cws1 = 0u, cb1 = 0u;
#pragma unroll
          for (int st = 0; st < STEPS; ++st) {
            const uint4 q = *reinterpret_cast<const uint4*>(sp + st * SUB + q_off);
            const uint4 q1 = *reinterpret_cast<const uint4*>(sq + st * SUB + q_off);
            if constexpr (CMP) {
              if ((st & 3) == 0) {
                cwo = *reinterpret_cast<const uint32_t*>(sp + c_off + (st >> 2) * 176);
                cws = *reinterpret_cast<const uint32_t*>(sp + c_off2 + (st >> 2) * 176);
                cwo1 = *reinterpret_cast<const uint32_t*>(sq + c_off + (st >> 2) * 176);
                cws1 = *reinterpret_cast<const uint32_t*>(sq + c_off2 + (st >> 2) * 176);
                if (st == 0) { cb = *reinterpret_cast<const uint32_t*>(sp + c_offb); cb1 = *reinterpret_cast<const uint32_t*>(sq + c_offb); }
                sa0 = c5_s0(cwo, k16, cb); sb0 = c5_s1(cwo, cb);
                sa1 = c5_s0(cwo1, k16, cb1); sb1 = c5_s1(cwo1, cb1);
              } else if ((st & 3) == 2) {
                sa0 = c5_s2(cwo, cb); sb0 = c5_r(cws, c_rot, c_one, cb);
                sa1 = c5_s2(cwo1, cb1); sb1 = c5_r(cws1, c_rot, c_one, cb1);
              }
            } else if ((st & 1) == 0) {
              const uint32_t scw = *reinterpret_cast<const uint32_t*>(sp + st * SUB + s_off1);
              const uint32_t scw1 = *reinterpret_cast<const uint32_t*>(sq + st * SUB + s_off1);
              sa0 = and_or(scw, c7); sb0 = and_or(__funnelshift_l(scw, scw, 8), c7);
              sa1 = and_or(scw1, c7); sb1 = and_or(__funnelshift_l(scw1, scw1, 8), c7);
            }
            const uint32_t xst = xs + st * 1024;
            uint32_t b[NGR][2][4];
#pragma unroll
            for (int ng = 0; ng < NGR; ++ng) {
              ldsm_x4(xst + ng * 8 * XROWB, b[ng][0][0], b[ng][0][1], b[ng][0][2], b[ng][0][3]);
              ldsm_x4(xst + ng * 8 * XROWB + x_off2, b[ng][1][0], b[ng][1][1], b[ng][1][2], b[ng][1][3]);
            }
            uint32_t a[4][4];
            dequant_word<true>(q.x, sa0, sb0, a[0]);
            dequant_word<true>(q.y, sa0, sb0, a[1]);
            dequant_word<true>(q.z, sa0, sb0, a[2]);
            dequant_word<true>(q.w, sa0, sb0, a[3]);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
              for (int ng = 0; ng < NGR; ++ng) mma_bf16(ax[ng], a[i], b[ng][i >> 1][(i & 1) * 2], b[ng][i >> 1][(i & 1) * 2 + 1]);
            dequant_word<true>(q1.x, sa1, sb1, a[0]);
            dequant_word<true>(q1.y, sa1, sb1, a[1]);
            dequant_word<true>(q1.z, sa1, sb1, a[2]);
            dequant_word<true>(q1.w, sa1, sb1, a[3]);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
              for (int ng = 0; ng < NGR; ++ng) mma_bf16(bx[ng], a[i], b[ng][i >> 1][(i & 1) * 2], b[ng][i >> 1][(i & 1) * 2 + 1]);
          }
          __syncwarp();
          if (lane == 0) mbar_arrive(bar0 + 8 * (S + slot));
        }
#pragma unroll
        for (int ng = 0; ng < NGR; ++ng)
#pragma unroll
          for (int i = 0; i < 4; ++i) { acc[ng][i] = ax[ng][i]; acc2[ng][i] = bx[ng][i]; }
      }
    };
    [[maybe_unused]] int pf_pid = 0; [[maybe_unused]] float pf_nw = 0.f;
    if constexpr (GV && MODE == 2) if (warp == 0) { pf_pid = qpid[ci.pbase]; pf_nw = normw1[ci.T * OUTC + lane]; }
    if constexpr (GV) {
      float gacc = 0.f;
      const int key = ci.pbase & 7;
      uint32_t xo2[4];
      if constexpr (MODE == 2) {
#pragma unroll
        for (int k = 0; k < 4; ++k) xo2[k] = (uint32_t)(((warp * 4 + k) ^ key) << 4);
      }
      int slot_i = j % S;
      uint32_t ph_i = (uint32_t)(j / S) & 1u;
      uint32_t gw = 0u, gs = 0u, gc = 0u;
      auto gvst = [&](auto pre_c, int s) {
        constexpr bool PRE = decltype(pre_c)::value;
        const int slot = slot_i;
        mbar_wait(bar0 + 8 * slot, ph_i);
        if constexpr (PDQ) if (pdv && s == 1) mbar_wait(smem_u32(wbars) + 8, 0);
        const uint8_t* sp = smem + slot * ST;
#pragma unroll
        for (int st = 0; st < STEPS; ++st) {
          uint4 q = make_uint4(0u, 0u, 0u, 0u);
          if (!(PRE && st < NPD)) q = *reinterpret_cast<const uint4*>(sp + st * SUB + q_off);
          uint32_t sc = 0u;
          if constexpr (GVC) {
            if (st == 0) {
              gw = *reinterpret_cast<const uint32_t*>(sp + c_off);
              gs = *reinterpret_cast<const uint32_t*>(sp + c_off2) >> c_gsh;
              gc = *reinterpret_cast<const uint32_t*>(sp + c_offb);
            }
          } else {
            sc = *reinterpret_cast<const uint16_t*>(sp + st * SUB + 4096 + warp * 64 + lane * 2);
          }
          const int c0 = (st * NCW + warp) * 4;
          const uint8_t* xp = sp + WB;
          uint4 x0;
          if constexpr (MODE == 2) x0 = *reinterpret_cast<const uint4*>(xp + st * (NCW * 64) + xo2[0]);
          else x0 = *reinterpret_cast<const uint4*>(NP1 ? (smem + WB + ((s * (KS / 8) + c0 + 0) << 4)) : (xp + (((c0 + 0) ^ key) << 4)));
          uint4 x1;
          if constexpr (MODE == 2) x1 = *reinterpret_cast<const uint4*>(xp + st * (NCW * 64) + xo2[1]);
          else x1 = *reinterpret_cast<const uint4*>(NP1 ? (smem + WB + ((s * (KS / 8) + c0 + 1) << 4)) : (xp + (((c0 + 1) ^ key) << 4)));
          uint4 x2;
          if constexpr (MODE == 2) x2 = *reinterpret_cast<const uint4*>(xp + st * (NCW * 64) + xo2[2]);
          else x2 = *reinterpret_cast<const uint4*>(NP1 ? (smem + WB + ((s * (KS / 8) + c0 + 2) << 4)) : (xp + (((c0 + 2) ^ key) << 4)));
          uint4 x3;
          if constexpr (MODE == 2) x3 = *reinterpret_cast<const uint4*>(xp + st * (NCW * 64) + xo2[3]);
          else x3 = *reinterpret_cast<const uint4*>(NP1 ? (smem + WB + ((s * (KS / 8) + c0 + 3) << 4)) : (xp + (((c0 + 3) ^ key) << 4)));
          uint32_t hA = 0u, hB = 0u;
          if constexpr (PRE) { if (st < NPD) { gv_fma(pd[st < NPD ? st : 0][0], x0, hA); gv_fma(pd[st < NPD ? st : 0][1], x1, hA); gv_fma(pd[st < NPD ? st : 0][2], x2, hB); gv_fma(pd[st < NPD ? st : 0][3], x3, hB); }
            else { gv_word(q.x, x0, hA); gv_word(q.y, x1, hA); gv_word(q.z, x2, hB); gv_word(q.w, x3, hB); } }
          else { gv_word(q.x, x0, hA); gv_word(q.y, x1, hA); gv_word(q.z, x2, hB); gv_word(q.w, x3, hB); }
          float sA, sB;
          if constexpr (GVC) {
            if (st == 0) { sA = g5<0>(gw, gc); sB = g5<5>(gw, gc); }
            else if (st == 1) { sA = g5<10>(gw, gc); sB = g5<15>(gw, gc); }
            else if (st == 2) { sA = g5<20>(gw, gc); sB = g5<25>(gw, gc); }
            else { sA = g5<0>(gs, gc); sB = g5<5>(gs, gc); }
          } else {
            sA = __uint_as_float(((sc & 0xFFu) << 20) + 0x49000000u);
            sB = __uint_as_float(((sc & 0xFF00u) << 12) + 0x49000000u);
          }
          float lo, hi;
          if constexpr (MODE == 2) {
            uint32_t h; asm("add.rn.bf16x2 %0, %1, %2;\n" : "=r"(h) : "r"(hA), "r"(hB));
            lo = __uint_as_float(h << 16); hi = __uint_as_float(h & 0xFFFF0000u);
          } else {
            lo = __uint_as_float(hA << 16) + __uint_as_float(hB << 16);
            hi = __uint_as_float(hA & 0xFFFF0000u) + __uint_as_float(hB & 0xFFFF0000u);
          }
          gacc = fmaf(lo, sA, fmaf(hi, sB, gacc));
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(bar0 + 8 * (S + slot));
        if (++slot_i == S) { slot_i = 0; ph_i ^= 1u; }
      };
      int s0 = 0;
      if constexpr (PDQ) if (pdv) { gvst(std::true_type{}, 0); ++j; s0 = 1; }
      for (int s = s0; s < NSTG; ++s, ++j) gvst(std::false_type{}, s);
      pdv = false;
      red[warp * 32 + lane] = gacc;
    } else if constexpr (NG <= 4) {
      switch (ngr) {
        case 1: mainloop(std::integral_constant<int, 1>{}); break;
        case 2: if constexpr (NG >= 2) mainloop(std::integral_constant<int, 2>{}); break;
        case 3: if constexpr (NG >= 3) mainloop(std::integral_constant<int, 3>{}); break;
        default: if constexpr (NG >= 4) mainloop(std::integral_constant<int, NG>{}); break;
      }
    } else {
      switch (ngr) {
        case 1: if (MT2K && prq) { mainloop_pair(std::integral_constant<int, 1>{}); break; } mainloop(std::integral_constant<int, 1>{}); break;
        case 2: if (MT2K && prq) { mainloop_pair(std::integral_constant<int, 2>{}); break; } mainloop(std::integral_constant<int, 2>{}); break;
        case 3: mainloop(std::integral_constant<int, 3>{}); break;
        case 4: if constexpr (NG >= 4) mainloop(std::integral_constant<int, 4>{}); break;
        case 5: if constexpr (NG >= 5) mainloop(std::integral_constant<int, 5>{}); break;
        case 6: if constexpr (NG >= 6) mainloop(std::integral_constant<int, 6>{}); break;
        case 7: if constexpr (NG >= 7) mainloop(std::integral_constant<int, 7>{}); break;
        default: mainloop(std::integral_constant<int, NG>{}); break;
      }
    }
    if constexpr (!(NT >= 16 || (MODE == 2 && (XF & 1)))) { asm volatile("" : "+f"(scl)); scl *= 4194304.f; }
    if constexpr (GV) {
      consumer_bar();
      const float gsr = scl * (1.f / 4194304.f);
      if constexpr (MODE == 1) {
        if (tid < OUTC) {
          const int jr = tid, gr = (jr >> 3) * 16 + (jr & 7);
          float gt = 0.f, up = 0.f;
#pragma unroll
          for (int w = 0; w < NCW; ++w) { gt += red[w * 32 + gr]; up += red[w * 32 + gr + 8]; }
          gt *= gsr; up *= gsr;
          const float v = __fdividef(gt, 1.f + __expf(-gt)) * up;
          out_inter[act_index<KSO, CAN>(ci.pbase, kperm(ci.T * OUTC + jr), PST)] = __float2bfloat16(v * 0x1p100f);
        }
      } else {
        if (warp == 0) {
          float y = 0.f;
#pragma unroll
          for (int w = 0; w < NCW; ++w) y += red[w * 32 + lane];
          y *= gsr;
          const int col = ci.T * OUTC + lane;
          asm volatile("" : "+r"(pf_pid), "+f"(pf_nw));
          const int pid = pf_pid;
          out_y[(size_t)pid * KDIM + col] = __float2bfloat16(y);
          const float z = y * pf_nw;
          float v2 = z * z;
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) v2 += __shfl_xor_sync(0xffffffffu, v2, o);
          if (lane == 0) atomicAdd(&ssq[pid], v2);
        }
      }
      consumer_bar();
    } else if constexpr (WK == 1) {
     for (int pt = 0; pt <= prq; ++pt) {
      if (MT2K && pt) {
        ci.T += 1;
#pragma unroll
        for (int i = 0; i < 4; ++i) { acc[0][i] = acc2[0][i]; acc[1][i] = acc2[1][i]; acc[2][i] = acc2[2][i]; }
        if constexpr (MODE == 2 && NT != 32) { const int r0 = ci.T * ROWS + mt * 16 + g; nw0 = normw1[r0]; nw1 = normw1[r0 + 8]; }
      }
      // ---- epilogue straight from registers: rows g / g+8 of this warp's m-tile
      [[maybe_unused]] __nv_bfloat16* iab = nullptr;
      if constexpr (MODE == 1)
        iab = out_inter + act_index<KSO, CAN>(ci.pbase + 2 * t4 + (g & 1), ci.T * OUTC + mt * 8 + (g & ~1), PST);
#pragma unroll
      for (int ng = 0; ng < NG; ++ng) {
        if (ng < ngr) {
          const int n0 = ng * 8 + 2 * t4;
          const bool v0 = n0 < ci.cnt, v1 = n0 + 1 < ci.cnt;
          const int q0 = ci.pbase + n0;
          if constexpr (MODE == 1) {
            const float g0 = acc[ng][0] * scl, g1 = acc[ng][1] * scl;
            const float u0 = acc[ng][2] * scl, u1 = acc[ng][3] * scl;
            float t0, t1;
            asm("tanh.approx.f32 %0, %1;" : "=f"(t0) : "f"(0.5f * g0));
            asm("tanh.approx.f32 %0, %1;" : "=f"(t1) : "f"(0.5f * g1));
            const float h0 = fmaf(0.5f * g0, t0, 0.5f * g0) * u0, h1 = fmaf(0.5f * g1, t1, 0.5f * g1) * u1;
            const bool od = (g & 1) != 0;
            const float rcv = __shfl_xor_sync(0xffffffffu, od ? h0 : h1, 4);
            const float lo = od ? rcv : h0, hi = od ? h1 : rcv;
            if (od ? v1 : v0)
              *reinterpret_cast<__nv_bfloat162*>(iab + (size_t)ng * 8 * KSO) = __floats2bfloat162_rn(lo, hi);
          } else {
            const int p0 = v0 ? qpid[q0] : 0;
            const int p1 = v1 ? qpid[q0 + 1] : 0;
            const int r0 = ci.T * ROWS + mt * 16 + g;
            const float y00 = acc[ng][0] * scl, y01 = acc[ng][1] * scl;
            const float y10 = acc[ng][2] * scl, y11 = acc[ng][3] * scl;
            {
              const bool od = (g & 1) != 0;
              const float ra = __shfl_xor_sync(0xffffffffu, od ? y00 : y01, 4);
              const float rb = __shfl_xor_sync(0xffffffffu, od ? y10 : y11, 4);
              // even lane: token n0 rows (g, g+1) and (g+8, g+9); odd lane: token n0+1 rows (g-1, g), (g+7, g+8)
              const float a0 = od ? ra : y00, a1 = od ? y01 : ra, b0 = od ? rb : y10, b1 = od ? y11 : rb;
              if (od ? v1 : v0) {
                __nv_bfloat16* yp = out_y + (size_t)(od ? p1 : p0) * KDIM + (r0 & ~1);
                *reinterpret_cast<__nv_bfloat162*>(yp) = __floats2bfloat162_rn(a0, a1);
                *reinterpret_cast<__nv_bfloat162*>(yp + 8) = __floats2bfloat162_rn(b0, b1);
              }
            }
            const float w0 = (NT == 32) ? normw1[ci.T * ROWS + mt * 16 + g] : nw0;
            const float w1 = (NT == 32) ? normw1[ci.T * ROWS + mt * 16 + g + 8] : nw1;
            float q0 = y00 * y00 * w0 * w0 + y10 * y10 * w1 * w1;
            float q1 = y01 * y01 * w0 * w0 + y11 * y11 * w1 * w1;
            {  // even g lanes reduce token n0, odd g lanes token n0+1 (one exchange, then two)
              const bool odq = (g & 1) != 0;
              float kq = odq ? q1 : q0;
              kq += __shfl_xor_sync(0xffffffffu, odq ? q0 : q1, 4);
              kq += __shfl_xor_sync(0xffffffffu, kq, 8);
              kq += __shfl_xor_sync(0xffffffffu, kq, 16);
              if (g < 2 && (odq ? v1 : v0)) atomicAdd(&ssq[odq ? p1 : p0], kq);
            }
          }
        }
      }
     }
    } else {
      // ---- epilogue: cross-warp (K-split) reduction through shared memory
#pragma unroll
      for (int ng = 0; ng < NG; ++ng) {
        if (ng < ngr) {
          const int r = mt * 16 + g, n = ng * 8 + 2 * t4;
          float* base = red + kw * ROWS * NTP;
          base[r * NTP + n] = acc[ng][0];
          base[r * NTP + n + 1] = acc[ng][1];
          base[(r + 8) * NTP + n] = acc[ng][2];
          base[(r + 8) * NTP + n + 1] = acc[ng][3];
        }
      }
      consumer_bar();
      if constexpr (MODE == 1) {
        for (int idx = tid; idx < ci.cnt * OUTC; idx += NTHR) {
          const int n = idx / OUTC, jr = idx % OUTC;
          const int gr = (jr >> 3) * 16 + (jr & 7);
          float gt = 0.f, up = 0.f;
#pragma unroll
          for (int kk = 0; kk < WK; ++kk) {
            gt += red[(kk * ROWS + gr) * NTP + n];
            up += red[(kk * ROWS + gr + 8) * NTP + n];
          }
          gt *= scl; up *= scl;
          const float v = gt / (1.f + __expf(-gt)) * up;
          out_inter[act_index<KSO, CAN>(ci.pbase + n, kperm4<KSO, WKO>(ci.T * OUTC + jr), PST)] = __float2bfloat16(v);
        }
      } else {
        static_assert(OUTC % 32 == 0, "warp per token row segment");
        for (int idx = tid; idx < ci.cnt * OUTC; idx += NTHR) {
          const int n = idx / OUTC, jr = idx % OUTC;
          float y = 0.f;
#pragma unroll
          for (int kk = 0; kk < WK; ++kk) y += red[(kk * ROWS + jr) * NTP + n];
          y *= scl;
          const int col = ci.T * OUTC + jr;
          const int pid = (idx == tid) ? ep_pid : qpid[ci.pbase + n];
          out_y[(size_t)pid * KDIM + col] = __float2bfloat16(y);
          const float z = y * ((idx == tid) ? ep_nw : normw1[col]);
          float v2 = z * z;
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) v2 += __shfl_xor_sync(0xffffffffu, v2, o);
          if (lane == 0) atomicAdd(&ssq[pid], v2);
        }
      }
      consumer_bar();
    }
    if constexpr (MODE == 1 && EARLY) {
      // the last warp done with this item publishes it (cumulative release covers all warps)
      __syncwarp();
      if (lane == 0) {
        int* c = &s_done[nitem & 1];
        if (atom_add_acqrel_cta(c, 1) == NCW - 1) {
          *c = 0;
          if constexpr (NT == 16 || NT == 64) {  // the producer thread (NT16) / publisher warp (NT64) publishes it
            s_fe[nitem & 15] = ci.e | (prq << 8);
            st_release_cta(&s_fin, nitem + 1);
          } else {
            fence_proxy_async();
            red_release(wctr + 2 + ci.e, 1);
          }
        }
      }
      __syncwarp();
      ++nitem;
    }
  }
}

__global__ void __launch_bounds__(512) moe_combine(
    const __nv_bfloat16* __restrict__ y, const float* __restrict__ ssq, const int* __restrict__ ids,
    const float* __restrict__ tw, const float* __restrict__ normw1, __nv_bfloat16* __restrict__ out,
    int lstart) {
  // routing, gate weights and the norm weight do not depend on the GEMMs: read them before the wait
  const int cs = 512 / blockDim.x;
  const int t = blockIdx.x / cs;
  const int c0 = ((blockIdx.x % cs) * blockDim.x + threadIdx.x) * 8;
  bool loc[8];
  float g[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    loc[s] = (unsigned)(__ldcg(ids + t * 8 + s) - lstart) < 32u;
    g[s] = __ldcg(tw + t * 8 + s);
  }
  const float4* wp = reinterpret_cast<const float4*>(normw1 + c0);
  const float4 w0 = __ldcg(wp), w1 = __ldcg(wp + 1);
  griddep_wait();
  float acc[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) acc[j] = 0.f;
  uint4 qv[8];
  float sv[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {  // issue every slot's loads before any use
    qv[s] = loc[s] ? __ldcg(reinterpret_cast<const uint4*>(y + (size_t)(t * 8 + s) * 4096 + c0)) : make_uint4(0u, 0u, 0u, 0u);
    sv[s] = loc[s] ? __ldcg(ssq + t * 8 + s) : 0.f;
  }
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    if (loc[s]) {
      const uint4 q = qv[s];
      const float2 a01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.x));
      const float2 a23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.y));
      const float2 b01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.z));
      const float2 b23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.w));
      const float4 a = make_float4(a01.x, a01.y, a23.x, a23.y), b = make_float4(b01.x, b01.y, b23.x, b23.y);
      const float cf = g[s] * rsqrtf(sv[s] * (1.f / 4096.f) + 1e-8f);
      acc[0] += cf * a.x; acc[1] += cf * a.y; acc[2] += cf * a.z; acc[3] += cf * a.w;
      acc[4] += cf * b.x; acc[5] += cf * b.y; acc[6] += cf * b.z; acc[7] += cf * b.w;
    }
  }
  acc[0] *= w0.x; acc[1] *= w0.y; acc[2] *= w0.z; acc[3] *= w0.w;
  acc[4] *= w1.x; acc[5] *= w1.y; acc[6] *= w1.z; acc[7] *= w1.w;
  uint4 o;
  __nv_bfloat162 h0 = __floats2bfloat162_rn(acc[0], acc[1]);
  __nv_bfloat162 h1 = __floats2bfloat162_rn(acc[2], acc[3]);
  __nv_bfloat162 h2 = __floats2bfloat162_rn(acc[4], acc[5]);
  __nv_bfloat162 h3 = __floats2bfloat162_rn(acc[6], acc[7]);
  o.x = *reinterpret_cast<uint32_t*>(&h0); o.y = *reinterpret_cast<uint32_t*>(&h1);
  o.z = *reinterpret_cast<uint32_t*>(&h2); o.w = *reinterpret_cast<uint32_t*>(&h3);
  *reinterpret_cast<uint4*>(out + (size_t)t * 4096 + c0) = o;
}

__device__ __forceinline__ void cb_acc(float* acc, const uint4 q, const float cf) {
  const float2 a01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.x));
  const float2 a23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.y));
  const float2 b01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.z));
  const float2 b23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.w));
  acc[0] += cf * a01.x; acc[1] += cf * a01.y; acc[2] += cf * a23.x; acc[3] += cf * a23.y;
  acc[4] += cf * b01.x; acc[5] += cf * b01.y; acc[6] += cf * b23.x; acc[7] += cf * b23.y;
}

__global__ void __launch_bounds__(512) moe_combine_c(
    const __nv_bfloat16* __restrict__ y, const float* __restrict__ ssq, const int* __restrict__ ids,
    const float* __restrict__ tw, const float* __restrict__ normw1, __nv_bfloat16* __restrict__ out,
    int lstart) {
  const int cs = 512 / blockDim.x;
  const int t = blockIdx.x / cs;
  const int c0 = ((blockIdx.x % cs) * blockDim.x + threadIdx.x) * 8;
  const int4 i0 = __ldcg(reinterpret_cast<const int4*>(ids + t * 8));
  const int4 i1 = __ldcg(reinterpret_cast<const int4*>(ids + t * 8) + 1);
  uint32_t lm = 0;
  lm |= (uint32_t)((unsigned)(i0.x - lstart) < 32u) << 0; lm |= (uint32_t)((unsigned)(i0.y - lstart) < 32u) << 1;
  lm |= (uint32_t)((unsigned)(i0.z - lstart) < 32u) << 2; lm |= (uint32_t)((unsigned)(i0.w - lstart) < 32u) << 3;
  lm |= (uint32_t)((unsigned)(i1.x - lstart) < 32u) << 4; lm |= (uint32_t)((unsigned)(i1.y - lstart) < 32u) << 5;
  lm |= (uint32_t)((unsigned)(i1.z - lstart) < 32u) << 6; lm |= (uint32_t)((unsigned)(i1.w - lstart) < 32u) << 7;
  const float4* wp = reinterpret_cast<const float4*>(normw1 + c0);
  const float4 w0 = __ldcg(wp), w1 = __ldcg(wp + 1);
  const float4 ta = __ldcg(reinterpret_cast<const float4*>(tw + t * 8)), tb = __ldcg(reinterpret_cast<const float4*>(tw + t * 8) + 1);
  const float tg[8] = {ta.x, ta.y, ta.z, ta.w, tb.x, tb.y, tb.z, tb.w};
  griddep_wait();
  float acc[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) acc[j] = 0.f;
  while (lm) {
    int sx[4]; bool vx[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) { vx[u] = lm != 0u; sx[u] = vx[u] ? __ffs(lm) - 1 : 0; if (vx[u]) lm &= lm - 1; }
    uint4 qx[4]; float vv[4], gg[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int p = t * 8 + sx[u];
      qx[u] = vx[u] ? __ldcg(reinterpret_cast<const uint4*>(y + (size_t)p * 4096 + c0)) : make_uint4(0u, 0u, 0u, 0u);
      vv[u] = vx[u] ? __ldcg(ssq + p) : 1.f;
      gg[u] = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) if (vx[u] && sx[u] == w) gg[u] = tg[w];
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) cb_acc(acc, qx[u], gg[u] * rsqrtf(vv[u] * (1.f / 4096.f) + 1e-8f));
  }
  acc[0] *= w0.x; acc[1] *= w0.y; acc[2] *= w0.z; acc[3] *= w0.w;
  acc[4] *= w1.x; acc[5] *= w1.y; acc[6] *= w1.z; acc[7] *= w1.w;
  uint4 o;
  __nv_bfloat162 h0 = __floats2bfloat162_rn(acc[0], acc[1]);
  __nv_bfloat162 h1 = __floats2bfloat162_rn(acc[2], acc[3]);
  __nv_bfloat162 h2 = __floats2bfloat162_rn(acc[4], acc[5]);
  __nv_bfloat162 h3 = __floats2bfloat162_rn(acc[6], acc[7]);
  o.x = *reinterpret_cast<uint32_t*>(&h0); o.y = *reinterpret_cast<uint32_t*>(&h1);
  o.z = *reinterpret_cast<uint32_t*>(&h2); o.w = *reinterpret_cast<uint32_t*>(&h3);
  *reinterpret_cast<uint4*>(out + (size_t)t * 4096 + c0) = o;
}

template <typename... KArgs, typename... Args>
static void launch_pdl(void (*kern)(KArgs...), dim3 grid, dim3 block, int smem, cudaStream_t stream, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, kern, args...);
}

template <int MODE, int WM, int WK, int NT, int S, int STEPS, int KSO, int WKO = 1, int CMPA = 0, int XF = 0>
static void launch_gemm(const torch::Tensor& wq, const torch::Tensor& gsc,
                        const torch::Tensor& X, const torch::Tensor& ids, const torch::Tensor& qpid,
                        int M, int lstart,
                        torch::Tensor& inter, torch::Tensor& y, torch::Tensor& ssq, const torch::Tensor& normw1,
                        int* wctr, int dep_tiles, cudaStream_t stream) {
  constexpr int KS = STEPS * WK * 64;
  constexpr bool CMP = CMPA;
  constexpr int WB = CMP ? STEPS * NCW * 512 + NCW * (STEPS / 4) * 176 : STEPS * NCW * 576;
  constexpr int ST = ((NT >= 32) ? ((WB + 1023) & ~1023) : WB) + NT * KS * 2;
  constexpr int RED = (WK > 1) ? WK * WM * 16 * (NT + 1) * 4 : 0;
  const int smem = S * ST + RED + (NT >= 32 ? 1024 : 0);
  auto kern = moe_gemm<MODE, WM, WK, NT, S, STEPS, KSO, WKO, CMPA, XF>;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 220 * 1024);
    cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, 100);  // same smem carveout for every GEMM: no reconfiguration drain at the GEMM1->GEMM2 handover
    attr = true;
  }
  int dev; cudaGetDevice(&dev);
  int nsm; cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
  int occ = 1;
  constexpr int NTH = (MODE == 1 && NT == 64) ? 320 : 288;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kern, NTH, smem);
  if (occ < 1) occ = 1;
  launch_pdl(kern, dim3(nsm * occ), dim3(NTH), smem, stream,
             (const uint8_t*)wq.data_ptr(), (const float*)gsc.data_ptr<float>(),
             (const __nv_bfloat16*)X.data_ptr(), (const int*)ids.data_ptr<int>(),
             (const int*)qpid.data_ptr<int>(), M, lstart,
             (__nv_bfloat16*)inter.data_ptr(), (__nv_bfloat16*)y.data_ptr(), ssq.data_ptr<float>(),
             (const float*)normw1.data_ptr<float>(), wctr, dep_tiles);
}

// per-NT configuration: (WM, WK, S stages, STEPS sub-steps per stage) for GEMM1 and GEMM2
template <int NT> struct Cfg;
#define CFG_DEF(NT) template <> struct Cfg<NT> { static constexpr int \
    W1M = CFG##NT##_W1M, W1K = 8 / CFG##NT##_W1M, S1 = CFG##NT##_S1, T1 = CFG##NT##_T1, \
    W2M = CFG##NT##_W2M, W2K = 8 / CFG##NT##_W2M, S2 = CFG##NT##_S2, T2 = CFG##NT##_T2; };
CFG_DEF(8)
CFG_DEF(16)
CFG_DEF(32)
CFG_DEF(64)

template <int NT, int S2X = 0, int S1X = 0, int CM = 0, int NT2 = 0>  // S2X: GEMM2 ring depth override (M == 1 path)
static void run_nt(const torch::Tensor& x, const torch::Tensor& ids, const torch::Tensor& tw,
                   const torch::Tensor& w13q, const torch::Tensor& gs13,
                   const torch::Tensor& w2q, const torch::Tensor& gs2,
                   const torch::Tensor& normw1, torch::Tensor& xs, torch::Tensor& inter, torch::Tensor& y,
                   torch::Tensor& ssq, torch::Tensor& out, int lstart) {
  using C = Cfg<NT>;
  constexpr int KS1 = C::T1 * C::W1K * 64, KS2 = C::T2 * C::W2K * 64;
  const int M = x.size(0);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  auto qpid = torch::empty({(int64_t)M * 8 + (NT >= 32 ? 224 : 0)}, ids.options());
  auto wctr = torch::empty({34}, ids.options());
  constexpr bool NP1 = false;
  if constexpr (NT >= 32) cudaFuncSetAttribute(moe_prep<KS1, NT >= 32, C::W1K>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);  // avoid an L1/smem reconfiguration drain before GEMM1
  if constexpr (!NP1) moe_prep<KS1, NT >= 32, C::W1K><<<M, 128, 0, stream>>>((const __nv_bfloat16*)x.data_ptr(), (const int*)ids.data_ptr<int>(),
                                       (__nv_bfloat16*)xs.data_ptr(), qpid.data_ptr<int>(), ssq.data_ptr<float>(),
                                       wctr.data_ptr<int>(), M, lstart);
  launch_gemm<1, C::W1M, C::W1K, NT, (S1X ? S1X : C::S1), C::T1, KS2, C::W2K, (CM ? 1 : 0)>(w13q, gs13, NP1 ? x : xs, ids, qpid, M, lstart, inter, y, ssq, normw1,
                                                        wctr.data_ptr<int>(), 0, stream);
  if constexpr (NT2 != 0) {
    using C2 = Cfg<(NT2 ? NT2 : NT)>;
    static_assert(C2::T2 * C2::W2K == C::T2 * C::W2K, "same GEMM2 stage K");
    launch_gemm<2, C2::W2M, C2::W2K, (NT2 ? NT2 : NT), C2::S2, C2::T2, KS2, 1, ((NT2 >= 64) ? 0 : (CM == 1 ? 1 : 0)), ((NT2 < 16) ? 1 : 0)>(w2q, gs2, inter, ids, qpid, M, lstart, inter, y, ssq, normw1,
                                                        wctr.data_ptr<int>() + 1, (4096 / (C::W1M * 8)) | (NT << 16), stream);
  } else {
  launch_gemm<2, C::W2M, C::W2K, NT, (S2X ? S2X : C::S2), C::T2, KS2, 1, (CM == 1 ? 1 : 0)>(w2q, gs2, inter, ids, qpid, M, lstart, inter, y, ssq, normw1,
                                                        wctr.data_ptr<int>() + 1, 4096 / (C::W1M * 8), stream);
  }
  const int ccs = (M <= 32) ? 4 : 8;
  launch_pdl((M > 128) ? moe_combine_c : moe_combine, dim3(M * ccs), dim3(512 / ccs), 0, stream,
             (const __nv_bfloat16*)y.data_ptr(), (const float*)ssq.data_ptr<float>(), (const int*)ids.data_ptr<int>(),
             (const float*)tw.data_ptr<float>(), (const float*)normw1.data_ptr<float>(),
             (__nv_bfloat16*)out.data_ptr(), lstart);
}

torch::Tensor moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor tw,
                          torch::Tensor w13q, torch::Tensor gs13,
                          torch::Tensor w2q, torch::Tensor gs2,
                          torch::Tensor normw1, int64_t nt, int64_t lstart, int64_t cmp) {
  const int M = x.size(0);
  auto opts = x.options();
  const int64_t PR = (int64_t)M * 8 + (nt >= 32 ? 224 : 0);  // padded pair rows (NT48 canonical layout)
  auto xs = torch::empty({PR, 4096}, opts);
  auto inter = torch::empty({PR, 4096}, opts);
  auto y = torch::empty({(int64_t)M * 8, 4096}, opts.dtype(torch::kBFloat16));
  auto ssq = torch::empty({(int64_t)M * 8}, opts.dtype(torch::kFloat32));
  auto out = torch::empty({(int64_t)M, 4096}, opts);
  if (nt == 1 && !cmp) run_nt<8, 3, 3>(x, ids, tw, w13q, gs13, w2q, gs2, normw1, xs, inter, y, ssq, out, (int)lstart);
  else if (nt == 1 && cmp) run_nt<8, 3, 3, 1>(x, ids, tw, w13q, gs13, w2q, gs2, normw1, xs, inter, y, ssq, out, (int)lstart);
  else if (nt == 8 && cmp) run_nt<8, 0, 0, 1>(x, ids, tw, w13q, gs13, w2q, gs2, normw1, xs, inter, y, ssq, out, (int)lstart);
  else if (nt == 16 && cmp) run_nt<16, 0, 0, 1>(x, ids, tw, w13q, gs13, w2q, gs2, normw1, xs, inter, y, ssq, out, (int)lstart);
  else if (nt == 8) run_nt<8>(x, ids, tw, w13q, gs13, w2q, gs2, normw1, xs, inter, y, ssq, out, (int)lstart);
  else if (nt == 16) run_nt<16>(x, ids, tw, w13q, gs13, w2q, gs2, normw1, xs, inter, y, ssq, out, (int)lstart);
  else if (nt == 1608 && cmp) run_nt<16, 0, 0, 1, 8>(x, ids, tw, w13q, gs13, w2q, gs2, normw1, xs, inter, y, ssq, out, (int)lstart);
  else if (nt == 1608) run_nt<16, 0, 0, 0, 8>(x, ids, tw, w13q, gs13, w2q, gs2, normw1, xs, inter, y, ssq, out, (int)lstart);
  else if (nt == 3264 && cmp) run_nt<32, 0, 0, 1, 64>(x, ids, tw, w13q, gs13, w2q, gs2, normw1, xs, inter, y, ssq, out, (int)lstart);
  else if (nt == 3264) run_nt<32, 0, 0, 0, 64>(x, ids, tw, w13q, gs13, w2q, gs2, normw1, xs, inter, y, ssq, out, (int)lstart);
  else if (nt == 64 && cmp) run_nt<64, 0, 0, 2>(x, ids, tw, w13q, gs13, w2q, gs2, normw1, xs, inter, y, ssq, out, (int)lstart);
  else if (cmp && nt == 32) run_nt<32, 0, 0, 1>(x, ids, tw, w13q, gs13, w2q, gs2, normw1, xs, inter, y, ssq, out, (int)lstart);
  else if (nt == 64) run_nt<64>(x, ids, tw, w13q, gs13, w2q, gs2, normw1, xs, inter, y, ssq, out, (int)lstart);
  else run_nt<32>(x, ids, tw, w13q, gs13, w2q, gs2, normw1, xs, inter, y, ssq, out, (int)lstart);
  return out;
}
"""

CPP_SRC = r"""
torch::Tensor moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor tw,
                          torch::Tensor w13q, torch::Tensor gs13,
                          torch::Tensor w2q, torch::Tensor gs2,
                          torch::Tensor normw1, int64_t nt, int64_t lstart, int64_t cmp);
"""

# per-NT pipeline of GEMM1 and GEMM2: (WM m-tiles per CTA tile, stages, sub-steps per stage) each;
# WK = 8 / WM K-split warps. Compiled into Cfg<NT> in CUDA_SRC.
NT_PIPE = {8: (2, 2, 4, 2, 2, 4), 16: (8, 2, 8, 2, 2, 4), 32: (8, 2, 4, 8, 2, 4), 64: (8, 2, 4, 8, 2, 4)}
NT_CFG = {nt: ((p[0], 8 // p[0], p[2], p[0] == 8 or nt == 8), (p[3], 8 // p[3], p[5], p[3] == 8 or nt == 8))
          for nt, p in NT_PIPE.items()}  # (WM, WK, STEPS, rotated scale layout)
W13_LAYOUTS = sorted({c[0] for c in NT_CFG.values()})
W2_LAYOUTS = sorted({c[1] for c in NT_CFG.values()})


def _build_ext():
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    from torch.utils.cpp_extension import load_inline
    return load_inline(
        name="muse_gpq2",
        cpp_sources=CPP_SRC,
        cuda_sources=CUDA_SRC,
        functions=["moe_forward"],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"] + [
            f"-DCFG{nt}_{k}={v}" for nt, p in NT_PIPE.items() for k, v in zip(("W1M", "S1", "T1", "W2M", "S2", "T2"), p)],
        verbose=False,
    )


# ---------------------------------------------------------------------------------------------
# Lossless repack of NVFP4 codes / scales into per-lane mma fragment order.

def _place_bits(c, d8=False):
    """c: int64 [..., 8] codes in order (reg = rb + 2*kh, half h) -> int32 words (see dequant_word)."""
    # source bit of (m, e0, e1, sign) for (low half, high half) of each register
    src = ((0, 1, 2, 9, 16, 17, 18, 25),
           (26, 27, 28, 3, 10, 11, 12, 19),
           (4, 5, 6, 13, 20, 21, 22, 29),
           (14, 7, 8, 15, 30, 23, 24, 31))
    if d8:  # 8-op layout (mask / rot10 / rot13 / multiply by 0x4108)
        src = ((6, 7, 8, 15, 22, 23, 24, 31),
               (28, 29, 30, 5, 12, 13, 14, 21),
               (25, 26, 27, 2, 9, 10, 11, 18),
               (3, 4, 0, 1, 19, 20, 16, 17))
    w = torch.zeros(c.shape[:-1], dtype=torch.int64, device=c.device)
    for r in range(4):
        for h in range(2):
            code = c[..., 2 * r + h]
            for b in range(4):
                w |= ((code >> b) & 1) << src[r][4 * h + b]
    w = torch.where(w >= 2 ** 31, w - 2 ** 32, w)
    return w.to(torch.int32)


def _place_scales(b, rot=False):
    """b: int64 [..., 2(rb), 2(h)] scale bytes -> int32 word (see scale_lo / scale_hi)."""
    b00, b01, b10, b11 = b[..., 0, 0], b[..., 0, 1], b[..., 1, 0], b[..., 1, 1]
    if rot:
        w = (b00 << 4) | (b01 << 20) | ((b10 & 0xF) << 28) | (b10 >> 4) | (b11 << 12)
    else:
        w = b00 | (b10 << 8) | (b01 << 16) | (b11 << 24)
    w = torch.where(w >= 2 ** 31, w - 2 ** 32, w)
    return w.to(torch.int32)


def _pack_scales_c5(sc, TT, WM, WK, NSTG, STEPS):
    """sc int64 scale bytes view (T, mt, rb, g, s, u, t1, kw, t0, h) -> per stage [warp][half][44 words] (see c5_*)."""
    HH = STEPS // 4
    f = sc.view(TT, WM, 2, 8, NSTG, HH, 2, 2, WK, 2, 2)      # T, mt, rb, g, s, hh, u', t1, kw, t0, h
    f = f.permute(0, 4, 8, 1, 5, 3, 7, 9, 6, 2, 10).reshape(TT, NSTG, WK * WM, HH, 32, 4, 2)  # .., lane, q = 2u'+rb, h
    base = f.amin(dim=(3, 4, 5, 6))
    f = f - base[..., None, None, None, None]
    if int(f.max()) > 31:
        raise ValueError('c5 window')
    f = torch.cat((f, torch.zeros_like(f[:, :, :, :, :1])), dim=4).view(TT, NSTG, WK * WM, HH, 11, 3, 4, 2)
    own = torch.zeros(f.shape[:6], dtype=torch.int64, device=f.device)
    for k in range(3):
        own |= (f[..., k, 0] << (5 * k)) | (f[..., k, 1] << (16 + 5 * k))
    shr = torch.zeros(f.shape[:5], dtype=torch.int64, device=f.device)
    for j in range(3):
        shr |= (f[..., j, 3, 0] << (5 * j)) | (f[..., j, 3, 1] << (16 + 5 * j))
    own[..., 10, 2] = (0x70007000 + base * 0x00100010)[..., None]        # word 42: (warp, stage) addend
    w = torch.cat((own, shr[..., None]), dim=-1)                          # T, s, warp, hh, 11, 4
    w = torch.where(w >= 2 ** 31, w - 2 ** 32, w).to(torch.int32)
    return w.contiguous().view(torch.uint8).view(TT, NSTG, -1)


def _pack_expert(codes, sf, row_order, WM, WK, STEPS, d8=None, rot=False, cmp=False):
    """codes uint8 [N, K/2], sf e4m3 [N, K/16] of one expert -> uint8 stream
    [tile][stage][sub-step][codes (8 warps x 32 lanes x 16 B) | scales (8 warps x 8 g x 8 B)].
    Sub-step st of stage s, warp (mt, kw) covers the 64-wide k chunk (s*STEPS + st)*WK + kw; inside
    it k = 32p + 16h + 8j + 4kh + t for mma (p, j), register (kh, rb), half h."""
    N = codes.shape[0]
    K = codes.shape[1] * 2
    TT = N // (WM * 16)
    NSTG = K // (64 * WK * STEPS)
    cb = codes[row_order]
    c = torch.stack(((cb & 0xF), (cb >> 4)), dim=-1).reshape(N, K).to(torch.int64)
    # two-block K permutation: k = 32 t1 + 16 h + 8 p + 4 j + 2 kh + t0 (lane t = 2 t1 + t0)
    # pair-shared blocks: logical k = 64 chunk(2u + t1, kw) + 32 t0 + 16 h + 8 v + 4 p + 2 j + kh, sub-step 2u + v
    c = c.view(TT, WM, 2, 8, NSTG, STEPS // 2, 2, WK, 2, 2, 2, 2, 2, 2)  # T, mt, rb, g, s, u, t1, kw, t0, h, v, p, j, kh
    c = c.permute(0, 4, 5, 10, 7, 1, 3, 6, 8, 11, 12, 13, 2, 9)          # T, s, u, v, kw, mt, g, t1, t0, p, j, kh, rb, h
    c = c.reshape(TT, NSTG, STEPS, 8 * 32 * 4, 8)
    words = _place_bits(c, True).contiguous().view(torch.uint8).view(TT, NSTG, STEPS, -1)
    sc = sf[row_order].view(torch.uint8).to(torch.int64).view(TT, WM, 2, 8, NSTG, STEPS // 2, 2, WK, 2, 2)  # T, mt, rb, g, s, u, t1, kw, t0, h
    if cmp:
        return torch.cat((words.reshape(TT, NSTG, -1), _pack_scales_c5(sc, TT, WM, WK, NSTG, STEPS)), dim=-1).contiguous().reshape(-1)
    sc = sc.permute(0, 4, 5, 6, 7, 1, 3, 8, 2, 9)              # T, s, u, t1 (stored in sub-step 2u + t1), kw, mt, g, t0, rb, h
    swords = _place_scales(sc, rot).contiguous().view(torch.uint8).view(TT, NSTG, STEPS, -1)
    return torch.cat((words, swords), dim=-1).contiguous().reshape(-1)


def _pack_gv(codes, sf, row_order, cmp=False):
    """GEMV layout for the M == 1 kernels (32-row tiles, KS 1024, 4 stages x 4 sub-steps x 8 warps):
    lane = row, warp w / sub-step st / stage s -> 32-k group G = 32 s + 8 st + w; word i, reg j, half h
    -> k = 32 G + 16 h + 4 i + j (matching the K-interleaved activation chunks); scales u16 per lane =
    blocks (2G, 2G+1)."""
    N = codes.shape[0]
    K = codes.shape[1] * 2
    TT = N // 32
    cb = codes[row_order]
    c = torch.stack(((cb & 0xF), (cb >> 4)), dim=-1).reshape(N, K).to(torch.int64)
    c = c.view(TT, 32, 4, 4, 8, 2, 4, 4)                 # T, lane, s, st, w, h, i, j
    c = c.permute(0, 2, 3, 4, 1, 6, 7, 5).reshape(TT, 4, 4, 8 * 32 * 4, 8)   # T, s, st, (w, lane, i), (j, h)
    words = _place_bits(c, True).contiguous().view(torch.uint8).view(TT, 4, 4, -1)
    sc = sf[row_order].view(torch.uint8).to(torch.int64).view(TT, 32, 4, 4, 8, 2)   # T, lane, s, st, w, h
    if cmp:
        f = sc.permute(0, 2, 4, 1, 3, 5).reshape(TT, 4, 8, 32, 8)      # T, s, w, lane, q = 2 st + h
        base = f.amin(dim=(3, 4))
        f = f - base[..., None, None]
        if int(f.max()) > 31:
            raise ValueError('c5 window')
        f = torch.cat((f, torch.zeros_like(f[:, :, :, :1])), dim=3).view(TT, 4, 8, 11, 3, 8)
        own = torch.zeros(f.shape[:5], dtype=torch.int64, device=f.device)
        for k in range(6):
            own |= f[..., k] << (5 * k)
        shr = torch.zeros(f.shape[:4], dtype=torch.int64, device=f.device)
        for jj in range(3):
            shr |= (f[..., jj, 6] << (10 * jj)) | (f[..., jj, 7] << (10 * jj + 5))
        own[..., 10, 2] = 0x49000000 + (base << 20)
        w = torch.cat((own, shr[..., None]), dim=-1)
        w = torch.where(w >= 2 ** 31, w - 2 ** 32, w).to(torch.int32).contiguous().view(torch.uint8).view(TT, 4, -1)
        return torch.cat((words.reshape(TT, 4, -1), w), dim=-1).contiguous().reshape(-1)
    sc = sc.permute(0, 2, 3, 4, 1, 5).contiguous().to(torch.uint8).view(TT, 4, 4, -1)
    return torch.cat((words, sc), dim=-1).contiguous().reshape(-1)


def _kperm4(col, KSC=256, WKC=1):
    SW = KSC // 64
    C, l = col >> 6, col & 63
    s_, c = C // SW, C % SW
    stl, kw = c // WKC, c % WKC
    u, t1 = stl >> 1, stl & 1
    t0, h, v, p, jq, kh = l >> 5, (l >> 4) & 1, (l >> 3) & 1, (l >> 2) & 1, (l >> 1) & 1, l & 1
    Cp = s_ * SW + (2 * u + v) * WKC + kw
    return 64 * Cp + 16 * (2 * p + jq) + 8 * kh + 2 * (2 * t1 + t0) + h


def _row_order_w13(WM, WK=0, ST=0):
    """Tile of WM m-tiles; each m-tile = 8 gate rows then the 8 matching up rows. For the register-epilogue
    layouts (WM 8, WK 1) row g of m-tile mt in tile T holds channel kperm4^-1(T*64 + mt*8 + g)."""
    ch = list(range(I))
    if WM == 8 and WK == 1:
        inv = [0] * I
        for c in range(I):
            inv[_kperm4(c, *((256, 1) if ST == 4 else (1024, 4)))] = c  # consumer: GEMM2 NT64/NT32 (KS 256, WK 1) or NT8 (KS 1024, WK 4)
        ch = inv
    ch = torch.tensor(ch)
    rows = []
    for j0 in range(0, I, 8):
        rows.append(ch[j0:j0 + 8])
        rows.append(I + ch[j0:j0 + 8])
    return torch.cat(rows)


def _scales_fast_ok(sf):
    b = sf.view(torch.uint8)
    e = (b >> 3) & 0xF
    return bool(((b & 0x80) == 0).all()) and bool((e >= 1).all()) and bool((b != 0x7F).all())


def prepare(weights: Weights):
    dev = weights["w13"].device
    sl = slice(0, NLOC)
    fast = _scales_fast_ok(weights["w13_sf"][sl]) and _scales_fast_ok(weights["w2_sf"][sl])
    state = {"weights": weights, "fast": fast}
    if not fast:
        return state
    ro2 = torch.arange(H, device=dev)
    cmp = True
    c13 = {NT_CFG[8][0], NT_CFG[16][0]}; c2 = {NT_CFG[8][1], NT_CFG[16][1]}
    def _packall(cmp):
        w13 = {}
        for WM, WK, ST, RT in W13_LAYOUTS:
            ro13 = _row_order_w13(WM, WK, ST).to(dev)
            w13[(WM, WK, ST, RT)] = torch.cat([_pack_expert(weights["w13"][e], weights["w13_sf"][e], ro13, WM, WK, ST, None, RT, cmp)
                                           for e in range(NLOC)])
        w2 = {}
        for WM, WK, ST, RT in W2_LAYOUTS:
            w2[(WM, WK, ST, RT)] = torch.cat([_pack_expert(weights["w2"][e], weights["w2_sf"][e], ro2, WM, WK, ST, True, RT, cmp)
                                          for e in range(NLOC)])
        ro13g = _row_order_w13(2).to(dev)
        if cmp:
            for k in []:
                ro13 = _row_order_w13(k[0]).to(dev)
                w13[k + ('u',)] = torch.cat([_pack_expert(weights["w13"][e], weights["w13_sf"][e], ro13, k[0], k[1], k[2], None, k[3], False)
                                             for e in range(NLOC)])
            for k in [NT_CFG[64][1]]:
                w2[k + ('u',)] = torch.cat([_pack_expert(weights["w2"][e], weights["w2_sf"][e], ro2, k[0], k[1], k[2], True, k[3], False)
                                            for e in range(NLOC)])
        w13gv = torch.cat([_pack_gv(weights["w13"][e], weights["w13_sf"][e], ro13g, cmp) for e in range(NLOC)])
        w2gv = torch.cat([_pack_gv(weights["w2"][e], weights["w2_sf"][e], ro2, cmp) for e in range(NLOC)])
        return w13, w2, w13gv, w2gv
    try:
        w13, w2, w13gv, w2gv = _packall(True)
    except ValueError:
        cmp = False
        w13, w2, w13gv, w2gv = _packall(False)
    state.update(
        w13=w13, w2=w2, w13gv=w13gv, w2gv=w2gv, cmp=cmp,
        gs13=weights["w13_gs"][sl].float().contiguous(), gs2=weights["w2_gs"][sl].float().contiguous(),
        normw1=(1.0 + weights["post_norm_w"].float()).contiguous(),
        ext=_build_ext(),
    )
    torch.cuda.synchronize()
    return state


def _post_expert_norm(y, w, eps=1e-8):
    y = y.float() * (1.0 + w.float())
    return y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)


def _slow_path(data, weights):
    cfg = data["config"]
    x = data["hidden_states"]
    ids = data["topk_ids"].long()
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    for e in range(cfg["local_start"], cfg["local_start"] + cfg["local_count"]):
        g = (data["topk_weights"] * (ids == e)).sum(-1)
        w13 = dequantize(weights["w13"][e], weights["w13_sf"][e], weights["w13_gs"][e]).to(torch.bfloat16)
        h = x @ w13.T
        inter = torch.nn.functional.silu(h[:, :cfg["d_expert"]]) * h[:, cfg["d_expert"]:]
        w2 = dequantize(weights["w2"][e], weights["w2_sf"][e], weights["w2_gs"][e]).to(torch.bfloat16)
        out += g[:, None] * _post_expert_norm(inter @ w2.T, weights["post_norm_w"])
    return out.to(torch.bfloat16)


def kernel_fn(data: Inputs, state) -> torch.Tensor:
    cfg = data["config"]
    if not state["fast"] or cfg["local_start"] != 0 or cfg["local_count"] != NLOC:
        return _slow_path(data, state["weights"])
    x = data["hidden_states"].contiguous()
    ids = data["topk_ids"].to(torch.int32).contiguous()
    tw = data["topk_weights"].to(torch.float32).contiguous()
    M = x.shape[0]
    nt = (1 if M == 1 else (1608 if M >= 6 else 8)) if M <= 8 else (1608 if M <= 56 else (32 if M <= 64 else (3264 if M <= 96 else 64)))
    l13, l2 = NT_CFG[8 if nt == 1 else (32 if nt == 3264 else (16 if nt == 1608 else nt))]  # nt 1 = the NT8 tiles with a 3-stage GEMM2 ring
    if nt == 3264:
        l2 = NT_CFG[64][1]
    if nt == 1608:
        l2 = NT_CFG[8][1]
    if nt in (64, 3264) and state["cmp"]:
        l2 = l2 + ('u',)
    w13q, w2q = (state["w13gv"], state["w2gv"]) if nt == 1 else (state["w13"][l13], state["w2"][l2])
    return state["ext"].moe_forward(x, ids, tw, w13q, state["gs13"],
                                    w2q, state["gs2"], state["normw1"], nt, cfg["local_start"], int(state["cmp"]))
