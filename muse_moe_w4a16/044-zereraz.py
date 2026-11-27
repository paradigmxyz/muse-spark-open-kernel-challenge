# okc: problem=muse_moe_w4a16
"""Routed NVFP4 experts with two custom grouped GEMMs (CUDA, tensor cores) instead of SGLang's Marlin kernels.

prepare() repacks this GPU's 32 experts into tiles in mma-fragment order (nibbles + E4M3 block scales, lossless);
kernel_fn(): expert-sorted routing, GEMM1 = gate/up with the SiLU * up epilogue fused, GEMM2 = down projection, then the fused
per-expert RMSNorm * routing weight * sum (Triton). Each weight tile is dequantized once in registers and reused for every token of
the expert's block; weights stream straight into registers (small batches) or through a TMA producer warp (large batches)."""

import os
from pathlib import Path
from typing import TypedDict

import torch
import triton
import triton.language as tl


class Weights(TypedDict):
    w13: torch.Tensor          # uint8 [256, 2I, H/2], gate rows [0, I) then up rows [I, 2I), packed E2M1
    w13_sf: torch.Tensor       # float8_e4m3fn [256, 2I, H/16]
    w13_gs: torch.Tensor       # float32 [256]
    w2: torch.Tensor           # uint8 [256, H, I/2]
    w2_sf: torch.Tensor        # float8_e4m3fn [256, H, I/16]
    w2_gs: torch.Tensor        # float32 [256]
    post_norm_w: torch.Tensor  # bfloat16 [H], the post-expert RMSNorm's weight (applied as 1 + w)


# <<CUDA_SRC
_CUDA_SRC = r'''// Grouped NVFP4 (W4A16) GEMMs for the Muse routed experts.
//
//   GATEUP = true : inter[pair, n] = silu(gate) * up,  gate/up = x[token(pair)] @ W13[e][n / n + 4096]^T
//   GATEUP = false: y[pair, n] = inter[pair] @ W2[e][n]^T
//
// Weights are repacked once in prepare() into 16-row x 64-column "tiles" of 576 bytes: 512 bytes of E2M1 nibbles in
// mma-A-fragment order (lane l = 4g + t owns 16 contiguous bytes = 4 k16-steps x one u32 of 8 nibbles:
// [row g: k 2t, 2t+1, 2t+8, 2t+9][row g+8: same]) and 64 bytes of E4M3 block scales ([step][g][row g, row g+8]).
// Tiles are stored as [expert][feature group of 8 tiles][k-block][tile in group][gate/up][576 B], so everything one CTA needs
// for one k-block is contiguous. A tile is dequantized straight in registers (nibble -> E4M3 byte, cvt.rn.f16x2.e4m3x2, one
// HMUL2 by scale*64) and is the A operand of mma.m16n8k16 (fp16 in, fp32 accumulate); the activation tile (tokens of one
// expert block, fp16) is the B operand, so each dequantized weight tile is reused for all 8-token n-tiles of the block. A CTA =
// W warps x KG k-groups; warp (wf, kgi) owns 16 output features over K / KG; k-groups are summed through shared memory.
//
// Two main loops, selected by the plan's ns code:
//   v4 (ns = 10 SX + D, or 100 + SX with the weights through a warp-private cp.async ring): weights go global -> registers with a
//      software prefetch D k-blocks ahead, the activation rows of the block's valid tokens go through a cp.async ring.
//   v5 (ns = 200 + S): a producer warp fills S shared-memory stages with 1D bulk copies (cp.async.bulk + mbarrier) of the
//      weights and of the activation image (see gather_x), the consumer warps only wait for their stage.
// Both specialise the compute loop on the number of active 8-token n-tiles, so empty tiles cost nothing.
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <torch/extension.h>

#ifndef MINB_CFG
#define MINB_CFG 1
#endif
// 1: the epilogues round where stock's Marlin path rounds (the serving build, -DMOE_MARLIN_ROUND=1; MuseOkcExperts passes the matching scales): GEMM1 gate and up are
// bf16(bf16(acc) * bf16(global scale of the gate)), the SiLU product is rounded to bf16 (stored in the fp16 image: bf16 values, shifted by an exact power of two against
// overflow), GEMM2 is bf16(bf16(acc) * bf16(global scale)). Stock differs from itself by 1e-4 per layer between batch compositions, an unrounded chain from stock by 5e-3.
#ifndef MOE_MARLIN_ROUND
#define MOE_MARLIN_ROUND 0
#endif
#ifndef MOE_L2
#define MOE_L2 0  // 1: weight tiles in layout 2 (see dequant_step)
#endif
// 1: the tensor cores take BFLOAT16 operands: the activation images (x16, inter) are bf16 as SGLang's kernels keep them, the weights are dequantized to bf16 (e2m1 x e4m3 block scale is exact in
// bf16), the products accumulate in fp32 as before. The tiles are then in layout 3 (see dequant_step): prepare() of muse_moe_w4a16 must agree. 0: float16 operands.
#ifndef MOE_BF16
#define MOE_BF16 0
#endif
#if MOE_BF16
typedef __nv_bfloat16 act_t;   // element type of the activation images and of the tensor-core operands
typedef __nv_bfloat162 act2_t;
#else
typedef __half act_t;
typedef __half2 act2_t;
#endif

namespace {

__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16(x)); }
// bf16 pair -> the operand type of the activation images (identity for bf16, a widening for fp16), fp32 -> that type
__device__ __forceinline__ act2_t to_act2(__nv_bfloat162 v) {
#if MOE_BF16
  return v;
#else
  return __float22half2_rn(__bfloat1622float2(v));
#endif
}
__device__ __forceinline__ act_t to_act(float v) {
#if MOE_BF16
  return __float2bfloat16(v);
#else
  return __float2half(v);
#endif
}
// The epilogues multiply the fp32 accumulators by the expert's global scale and this: the dequantized weights carry a power-of-two factor so that they stay in the normal range of
// their operand type (fp16: 2^-6, see dequant_step; bf16: 2^-63)
static constexpr float ACC_SCALE = MOE_BF16 ? 0x1p63f : 64.f;
#if MOE_MARLIN_ROUND
#define EPI_ACC(acc, s) bf16r(bf16r(acc) * (s))                          // an accumulator times its (64 x) global scale, as stock rounds it
#define EPI_SILU_MUL(g, u) bf16r((g) / (1.f + __expf(-(g))) * (u))     // silu_and_mul in bf16
#else
#define EPI_ACC(acc, s) ((acc) * (s))
#define EPI_SILU_MUL(g, u) ((g) / (1.f + __expf(-(g))) * (u))
#endif

// Programmatic dependent launch (sm_90+): `wait` returns once every kernel this one depends on has finished and its writes are visible
// (a no-op when the kernel was launched without the attribute); `trigger` lets the next kernel of the stream start.
#ifdef MOE_MUT_NOWAIT  // test-the-test mutant (never in the shipped build): with every wait removed the layer tests must fail
__device__ __forceinline__ void gdc_wait() {}
#else
__device__ __forceinline__ void gdc_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
#endif
__device__ __forceinline__ void gdc_trigger() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
// Per-block hand-off between the two GEMMs of a chain: n_post[1 + block] counts the feature tiles of the block's `inter` rows that GEMM1 has written
// (KDIM / 16 of them when the block is complete). GEMM2's CTAs of a block start as soon as that block is complete instead of waiting for GEMM1's whole grid.
__device__ __forceinline__ int ld_acquire_gpu(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
static int g_carveout = -1;     // cudaFuncAttributePreferredSharedMemoryCarveout (-1: the default) set on the GEMM kernels before every launch (set_carveout)
static int g_pdl = 0;          // 1: the GEMM / norm launches carry the programmatic-serialization attribute (set_pdl)
static int g_route_ready = 0;  // 1: the block list (n_post, expert ids, sorted ids) is complete when a GEMM grid launches: it was built beside the producer of x
#ifdef MOE_TRACE
// per-CTA timeline of the two v4 GEMMs of a call (dev: -DMOE_TRACE, tools/_moe_trace.py): [GEMM1 / GEMM2][cta = blockIdx.y * gridDim.x + blockIdx.x] = start, resolved wait, end (max over the warps),
// smid | block << 16, expert, valid rows; %globaltimer ns. CTAs that return early leave their slot untouched (moe_trace(true) clears the arrays before the replay that is read)
__device__ unsigned long long g_mtrace[2][8192][6];
__device__ __forceinline__ unsigned long long mgtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;\n" : "=l"(t));
  return t;
}
#endif
template <typename... KArgs, typename... Args>
static void launch_pdl(void (*kfn)(KArgs...), dim3 grid, dim3 block, size_t smem, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = g_pdl ? 1 : 0;
  cudaLaunchKernelEx(&cfg, kfn, args...);  // (by value: tools/build_layer.py renames the identifier `forward`)
}

constexpr int KDIM = 4096;            // hidden size = expert intermediate size
constexpr int KB_TOTAL = KDIM / 64;   // 64 k-blocks of 64
constexpr int TILE_B = 576;           // 512 weight bytes + 64 scale bytes
constexpr int TOPK = 8;
constexpr int WGRP = 8;               // feature tiles per group in the weight layout (a CTA's warps lie inside one group)

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
#ifndef MOE_LEAN
#define MOE_LEAN 1  // 1: the cp.async-ring main loop is unrolled by the ring depth with running pointers (H100 L2-resident: -3..-5% at bs 32 / 128 / 256); 0: the earlier loop
#endif
#ifndef W_L2_PF
#define W_L2_PF 128  // L2 prefetch size hint of the weight stream in bytes (0: none, 64 / 128 / 256); H100 A/B: bs1 -2%, bs8 -1.5%, bs16 -1.2%, bs32 -0.5%, bs256 -0.4%, bs128 0
#endif
#if W_L2_PF == 64
#define W_L2_QUAL ".L2::64B"
#elif W_L2_PF == 128
#define W_L2_QUAL ".L2::128B"
#elif W_L2_PF == 256
#define W_L2_QUAL ".L2::256B"
#else
#define W_L2_QUAL ""
#endif
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {  // weights
  asm volatile("cp.async.cg.shared.global" W_L2_QUAL " [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_async16p(uint32_t dst, const void* src, bool pred) {
  int sz = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(sz));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}
__device__ __forceinline__ void mma_act(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
#if MOE_BF16
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
#else
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
#endif
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// two e4m3 bytes (low 16 bits of x) -> f16x2
__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint32_t x) {
  uint32_t d;
  asm("{ .reg .b16 lo, hi; mov.b32 {lo, hi}, %1; cvt.rn.f16x2.e4m3x2 %0, lo; }\n" : "=r"(d) : "r"(x));
  return d;
}
// two e4m3 bytes (high 16 bits of x) -> f16x2, no shift needed
__device__ __forceinline__ uint32_t e4m3x2_hi_to_f16x2(uint32_t x) {
  uint32_t d;
  asm("{ .reg .b16 lo, hi; mov.b32 {lo, hi}, %1; cvt.rn.f16x2.e4m3x2 %0, hi; }\n" : "=r"(d) : "r"(x));
  return d;
}
// a * {b.lo, b.lo} and a * {b.hi, b.hi}: ptxas turns the pair selection into HMUL2 operand modifiers (no PRMT)
__device__ __forceinline__ uint32_t hmul2_lo(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("{ .reg .b16 lo, hi; .reg .b32 bb; mov.b32 {lo, hi}, %2; mov.b32 bb, {lo, lo}; mul.rn.f16x2 %0, %1, bb; }\n" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ uint32_t hmul2_hi(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("{ .reg .b16 lo, hi; .reg .b32 bb; mov.b32 {lo, hi}, %2; mov.b32 bb, {hi, hi}; mul.rn.f16x2 %0, %1, bb; }\n" : "=r"(d) : "r"(a), "r"(b));
  return d;
}

#if !MOE_BF16
// One k16 step of a tile: w = the lane's 8 nibbles, sc = f16x2 {scale(row g) * 64, scale(row g + 8) * 64} -> mma A regs.
// Nibble j holds (row g + 8 (j & 1), k = [2t, 2t+1, 2t+8, 2t+9][j >> 1]); the low nibbles of the 4 bytes are therefore row g's
// (a0, a2) pairs and the high nibbles row g+8's (a1, a3) pairs. nibble (s e1 e0 m) -> e4m3 byte (s 0 0 e1 e0 m 0 0) = e2m1
// value / 64; the 64 sits in the expert's global scale (applied in the epilogue).
__device__ __forceinline__ void dequant_step(uint32_t w, uint32_t sc, uint32_t (&a)[4]) {
#if MOE_L2
  // layout 2 (prepare() permutes the bits of every nibble byte, _L2_LUT): row g's weights already sit where cvt reads them (bits 7, 4, 3, 2 of each byte),
  // row g+8's are two shifts away (sign at bit 5, e1 at 6, e0 at 1, m at 0): 5 integer ops per word instead of 7, the same f16x2 values
  const uint32_t cx = w & 0x9C9C9C9Cu;                                         // row g,   [a0 pair | a2 pair]
  const uint32_t cy = ((w << 2) & 0x8C8C8C8Cu) | ((w >> 2) & 0x10101010u);    // row g+8, [a1 pair | a3 pair]
#else
  const uint32_t cx = ((w << 2) & 0x1C1C1C1Cu) | ((w << 4) & 0x80808080u);  // low nibbles: row g,   [a0 pair | a2 pair]
  const uint32_t cy = ((w >> 2) & 0x1C1C1C1Cu) | (w & 0x80808080u);          // high nibbles: row g+8, [a1 pair | a3 pair]
#endif
  a[0] = hmul2_lo(e4m3x2_to_f16x2(cx), sc);
  a[2] = hmul2_lo(e4m3x2_hi_to_f16x2(cx), sc);
  a[1] = hmul2_hi(e4m3x2_to_f16x2(cy), sc);
  a[3] = hmul2_hi(e4m3x2_hi_to_f16x2(cy), sc);
}
// Scales of one step: two e4m3 bytes (row g, row g+8), in the low or high 16 bits of x -> f16x2 {s_g, s_g8}.
__device__ __forceinline__ uint32_t scale_lo(uint32_t x) { return e4m3x2_to_f16x2(x); }
__device__ __forceinline__ uint32_t scale_hi(uint32_t x) { return e4m3x2_hi_to_f16x2(x); }
#else
// bfloat16 operands. Layout 3 (prepare() permutes the 32 bits of every word of nibbles): a nibble is (s e1 e0 m) = sign and the 3-bit magnitude code u. A bf16 pair register holds, per 16-bit
// lane, s at bit 15 and u at bits 8..6: that is e2m1 x 2^-126 exactly (u = 0, 1 become zero and the subnormal 2^-127, the others normal numbers), so placing the bits needs no conversion. The four pairs
// of a word (a0, a2, a1, a3) sit at distances 0, 3, 6 bits, the fourth in the bits that are left (per lane 14, 13, 11, 10): r = (w << k) & mask for the first three.
// The block scale arrives as bf16x2 {s_g, s_g8} * 2^63 (see scale_lo): one bf16 multiply gives the weight times 2^-63 (a normal number, exact: the product of a 2-bit and a 4-bit significand),
// the epilogue multiplies by 2^63 (ACC_SCALE). The scale bytes are positive normal E4M3 values (prepare() checks).
__device__ __forceinline__ uint32_t bmul2_lo(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("{ .reg .b16 lo, hi; .reg .b32 bb; mov.b32 {lo, hi}, %2; mov.b32 bb, {lo, lo}; mul.rn.bf16x2 %0, %1, bb; }\n" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ uint32_t bmul2_hi(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("{ .reg .b16 lo, hi; .reg .b32 bb; mov.b32 {lo, hi}, %2; mov.b32 bb, {hi, hi}; mul.rn.bf16x2 %0, %1, bb; }\n" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ void dequant_step(uint32_t w, uint32_t sc, uint32_t (&a)[4]) {
  const uint32_t r0 = w & 0x81C081C0u;                                                                  // a0: row g,   k 2t, 2t+1
  const uint32_t r1 = (w << 3) & 0x81C081C0u;                                                           // a2: row g,   k 2t+8, 2t+9
  const uint32_t r2 = (w << 6) & 0x81C081C0u;                                                           // a1: row g+8, k 2t, 2t+1
  const uint32_t r3 = ((w << 1) & 0x80008000u) | ((w >> 5) & 0x01000100u) | ((w >> 4) & 0x00C000C0u);  // a3: row g+8, k 2t+8, 2t+9
  a[0] = bmul2_lo(r0, sc);
  a[2] = bmul2_lo(r1, sc);
  a[1] = bmul2_hi(r2, sc);
  a[3] = bmul2_hi(r3, sc);
}
// Scales of one step: two e4m3 bytes (row g, row g+8), in the low or high 16 bits of x -> bf16x2 {s_g, s_g8} * 2^63: the bf16 bits of a normal e4m3 byte b = (e, m) are (b << 4) + ((e + 120) << 7), times 2^63 adds 63 to the exponent.
__device__ __forceinline__ uint32_t scale_lo(uint32_t x) { return __byte_perm(x, 0u, 0x4140) * 16u + 0x5B805B80u; }
__device__ __forceinline__ uint32_t scale_hi(uint32_t x) { return __byte_perm(x, 0u, 0x4342) * 16u + 0x5B805B80u; }
#endif

// Sum the k-groups of a CTA through shared memory (group 0 ends up with the totals). `sync` is the barrier of the consumers.
template <int W, int KG, int NTA, bool GATEUP, typename Sync>
__device__ __forceinline__ void reduce_kgroups(uint8_t* smem, int wf, int kgi, int lane, float (&accg)[NTA][4], float (&accu)[NTA][4], Sync sync) {
  sync();
  float* red = reinterpret_cast<float*>(smem);  // [KG - 1][W][NTA][8][32 lanes]
  if (kgi > 0) {
#pragma unroll
    for (int nt = 0; nt < NTA; ++nt) {
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        red[((((kgi - 1) * W + wf) * NTA + nt) * 8 + c) * 32 + lane] = accg[nt][c];
        if (GATEUP) red[((((kgi - 1) * W + wf) * NTA + nt) * 8 + 4 + c) * 32 + lane] = accu[nt][c];
      }
    }
  }
  sync();
  if (kgi == 0) {
#pragma unroll
    for (int k2 = 1; k2 < KG; ++k2) {
#pragma unroll
      for (int nt = 0; nt < NTA; ++nt) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          accg[nt][c] += red[((((k2 - 1) * W + wf) * NTA + nt) * 8 + c) * 32 + lane];
          if (GATEUP) accu[nt][c] += red[((((k2 - 1) * W + wf) * NTA + nt) * 8 + 4 + c) * 32 + lane];
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// v4 main loop.
#ifndef W_EVICT
#define W_EVICT 0  // 1: L2 evict_first policy on the weight stream (every weight is read once per call)
#endif
__device__ __forceinline__ uint64_t w_evict_first_policy() {
  uint64_t pol;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
  return pol;
}
__device__ __forceinline__ uint4 ldg_stream_v4(const void* p) {
  uint4 r;
#if W_EVICT
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint" W_L2_QUAL ".v4.u32 {%0,%1,%2,%3}, [%4], %5;\n" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(w_evict_first_policy()));
#else
  asm volatile("ld.global.nc.L1::no_allocate" W_L2_QUAL ".v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
#endif
  return r;
}
__device__ __forceinline__ uint2 ldg_stream_v2(const void* p) {
  uint2 r;
#if W_EVICT
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint" W_L2_QUAL ".v2.u32 {%0,%1}, [%2], %3;\n" : "=r"(r.x), "=r"(r.y) : "l"(p), "l"(w_evict_first_policy()));
#else
  asm volatile("ld.global.nc.L1::no_allocate" W_L2_QUAL ".v2.u32 {%0,%1}, [%2];\n" : "=r"(r.x), "=r"(r.y) : "l"(p));
#endif
  return r;
}

template <int W, int KG, int NT, int SX, int D, int NTA, bool GATEUP, bool WSM>
__device__ __forceinline__ void moe_body4(const act_t* __restrict__ xin, const uint8_t* __restrict__ wexp,
                                          const float* __restrict__ gscale, void* __restrict__ out, int num_pairs, int e,
                                          const int* sm_pair, int nb0, int route_ready, int* block_done) {
  constexpr int G = GATEUP ? 2 : 1;
  constexpr int NTHR = 32 * W * KG;
  constexpr int KBG = KB_TOTAL / KG;                 // k-blocks per k-group
  constexpr int XGRP = NTA * 8 * 128;                // bytes of one k-group's activation tile (valid rows only)
  constexpr int XST = KG * XGRP;                     // bytes per ring stage
  constexpr int XCH = KG * NTA * 64;                 // 16-byte activation chunks per stage
  constexpr int XPT = (XCH + NTHR - 1) / NTHR;
  constexpr size_t KSTRIDE = (size_t)WGRP * G * TILE_B;  // bytes between consecutive k-blocks of a feature group
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wf = warp % W, kgi = warp / W;           // feature warp, k-group
  const uint32_t sbase = smem_u32(smem);

  const act_t* xsrc[XPT];
  uint32_t xdst[XPT];
  bool xok[XPT];
#pragma unroll
  for (int u = 0; u < XPT; ++u) {
    const int q = tid + NTHR * u;
    const bool inb = q < XCH;
    const int kgq = q / (NTA * 64), r = q % (NTA * 64), row = r >> 3, c = r & 7;
    const int pid = inb ? sm_pair[row] : num_pairs;
    xok[u] = inb && pid < num_pairs;
    xsrc[u] = xin + (size_t)(xok[u] ? (GATEUP ? pid / TOPK : pid) : 0) * KDIM + kgq * KBG * 64 + c * 8;
    xdst[u] = kgq * XGRP + row * 128 + ((c ^ (row & 7)) << 4);
  }
  auto issue_x = [&](int j, int stage) {
    if (j < KBG) {
      const uint32_t st = sbase + stage * XST;
#pragma unroll
      for (int u = 0; u < XPT; ++u)
        if (tid + NTHR * u < XCH) { cp_async16p(st + xdst[u], xsrc[u], xok[u]); xsrc[u] += 64; }
    }
  };

  // weight stream of this warp: tile (feature tile nb0 + wf) at k-block kgi * KBG + j; the up tile follows the gate tile
  const int nbw = nb0 + wf;
  const uint8_t* wtile = wexp + (((size_t)(nbw / WGRP) * KB_TOTAL + (size_t)kgi * KBG) * WGRP + (nbw % WGRP)) * G * TILE_B;
  const uint8_t* wl = wtile + lane * 16;
  const uint8_t* sl = wtile + 512 + g * 8;
  uint4 wg[WSM ? 1 : D], wu[WSM ? 1 : D];
  uint2 sg[WSM ? 1 : D], su[WSM ? 1 : D];
  constexpr int WOFF = SX * KG * NT * 8 * 128;  // warp-private weight rings follow the (largest) activation ring
  auto issue_w = [&](int j, int slot) {
    if (j < KBG) {
      const uint32_t dst = sbase + WOFF + (uint32_t)((warp * SX + slot) * G * TILE_B);
      const uint8_t* src = wl + (size_t)j * KSTRIDE;
      cp_async16(dst + lane * 16, src);
      if (lane < 4) cp_async16(dst + 512 + lane * 16, src + 512);
      if (GATEUP) {
        cp_async16(dst + TILE_B + lane * 16, src + TILE_B);
        if (lane < 4) cp_async16(dst + TILE_B + 512 + lane * 16, src + TILE_B + 512);
      }
    }
  };
  if constexpr (!WSM) {
#pragma unroll
    for (int d = 0; d < D; ++d) { wu[d] = make_uint4(0, 0, 0, 0); su[d] = make_uint2(0, 0); }
#pragma unroll
    for (int d = 0; d < D - 1; ++d) {
      wg[d] = ldg_stream_v4(wl + (size_t)d * KSTRIDE);
      sg[d] = ldg_stream_v2(sl + (size_t)d * KSTRIDE);
      if (GATEUP) { wu[d] = ldg_stream_v4(wl + (size_t)d * KSTRIDE + TILE_B); su[d] = ldg_stream_v2(sl + (size_t)d * KSTRIDE + TILE_B); }
    }
  }
  if constexpr (WSM) {  // the first weight slots are true inputs too: they stream in while the kernel ahead is still running (they join commit group 0)
#pragma unroll
    for (int s = 0; s < SX - 1; ++s) issue_w(s, s);
  }
  if (route_ready) {  // everything above read weights and the block list only; the activations (x16 / inter) come from the kernel ahead
    if constexpr (GATEUP) {
      gdc_wait();
    } else {
      // GEMM2: this block's `inter` rows are complete once all KDIM / 16 feature tiles of the block have been published by GEMM1's warps; the rest of
      // GEMM1's grid may still be running (its CTAs have all started: they trigger at their first instruction, which is what let this grid launch)
#ifndef MOE_MUT_NOCTR  // test-the-test mutant (never in the shipped build): without the wait the layer race checks must fail
      if (tid == 0) {
        while (ld_acquire_gpu(block_done) < KDIM / 16) __nanosleep(20);
      }
      __syncthreads();
#endif
    }
  }
#pragma unroll
  for (int s = 0; s < SX - 1; ++s) {
    issue_x(s, s);
    cp_commit();
  }

  float accg[NTA][4], accu[NTA][4];
#pragma unroll
  for (int i = 0; i < NTA; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) accg[i][j] = accu[i][j] = 0.f;
  }

  // ldmatrix address of the activation fragment (n-tile nt, k32 half ksp) inside a stage: constant per lane
  uint32_t xoff[NTA][2];
#pragma unroll
  for (int nt = 0; nt < NTA; ++nt) {
#pragma unroll
    for (int ksp = 0; ksp < 2; ++ksp) {
      const int row = nt * 8 + (lane & 7);
      const int csel = 2 * (2 * ksp + (lane >> 4)) + ((lane >> 3) & 1);
      xoff[nt][ksp] = row * 128 + ((csel ^ (row & 7)) << 4);
    }
  }
  const uint32_t xbase = sbase + kgi * XGRP;

  // Dequantisation and the MMAs of one k-block: weights wgc / wuc (gate, up) with their scales, activations of the stage at `st`.
  auto compute = [&](uint32_t st, const uint4 wgc, const uint2 sgc, const uint4 wuc, const uint2 suc) {
    const uint32_t wgs[4] = {wgc.x, wgc.y, wgc.z, wgc.w};
    const uint32_t wus[4] = {wuc.x, wuc.y, wuc.z, wuc.w};
#pragma unroll
    for (int ksp = 0; ksp < 2; ++ksp) {
      uint32_t xb[NTA][2][2];  // activation fragments of k16 steps 2 ksp, 2 ksp + 1: B[k][token]
#pragma unroll
      for (int nt = 0; nt < NTA; ++nt) {
        uint32_t r[4];
        ldsm_x4(r, st + xoff[nt][ksp]);
        xb[nt][0][0] = r[0]; xb[nt][0][1] = r[1]; xb[nt][1][0] = r[2]; xb[nt][1][1] = r[3];
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int s = 2 * ksp + h;
        uint32_t ag[4], au[4];
#ifdef MOE_DIAG_NODEQ  // dev diagnostic (wrong results): the raw words are the A fragments
        ag[0] = wgs[s]; ag[1] = wgs[(s + 1) & 3]; ag[2] = wgs[(s + 2) & 3]; ag[3] = wgs[(s + 3) & 3];
        au[0] = wus[s]; au[1] = wus[(s + 1) & 3]; au[2] = wus[(s + 2) & 3]; au[3] = wus[(s + 3) & 3];
        asm volatile("" ::"r"(sgc.x), "r"(sgc.y), "r"(suc.x), "r"(suc.y));
#else
        dequant_step(wgs[s], (s & 1) ? scale_hi(s < 2 ? sgc.x : sgc.y) : scale_lo(s < 2 ? sgc.x : sgc.y), ag);
        if (GATEUP) dequant_step(wus[s], (s & 1) ? scale_hi(s < 2 ? suc.x : suc.y) : scale_lo(s < 2 ? suc.x : suc.y), au);
#endif
#ifdef MOE_DIAG_NOMMA  // dev diagnostic (wrong results): no tensor-core work, the fragments are only kept alive
        asm volatile("" ::"r"(ag[0]), "r"(ag[1]), "r"(ag[2]), "r"(ag[3]));
        if (GATEUP) asm volatile("" ::"r"(au[0]), "r"(au[1]), "r"(au[2]), "r"(au[3]));
#pragma unroll
        for (int nt = 0; nt < NTA; ++nt) asm volatile("" ::"r"(xb[nt][h][0]), "r"(xb[nt][h][1]));
#else
#pragma unroll
        for (int nt = 0; nt < NTA; ++nt) {
          mma_act(accg[nt], ag, xb[nt][h][0], xb[nt][h][1]);
          if (GATEUP) mma_act(accu[nt], au, xb[nt][h][0], xb[nt][h][1]);
        }
#endif
      }
    }
  };

  if constexpr (!WSM) {
    int ps = SX - 1, cs = 0;  // activation ring slots: producer / consumer
    for (int j0 = 0; j0 < KBG; j0 += D) {
#pragma unroll
      for (int u = 0; u < D; ++u) {
        const int j = j0 + u;
        cp_wait<SX - 2>();
        __syncthreads();
        issue_x(j + SX - 1, ps);
        cp_commit();
        ps = ps + 1 == SX ? 0 : ps + 1;
        if (j + D - 1 < KBG) {  // weights D - 1 blocks ahead go into the slot consumed one iteration ago
          const size_t off = (size_t)(j + D - 1) * KSTRIDE;
          wg[(u + D - 1) % D] = ldg_stream_v4(wl + off);
          sg[(u + D - 1) % D] = ldg_stream_v2(sl + off);
          if (GATEUP) { wu[(u + D - 1) % D] = ldg_stream_v4(wl + off + TILE_B); su[(u + D - 1) % D] = ldg_stream_v2(sl + off + TILE_B); }
        }
        const uint32_t st = xbase + cs * XST;
        cs = cs + 1 == SX ? 0 : cs + 1;
        compute(st, wg[u], sg[u], wu[u], su[u]);
      }
    }
  } else if constexpr (MOE_LEAN == 2) {
    // ring slots and global pointers kept in running registers (wrap by compare / select), no unrolling: the address arithmetic of the old loop
    // without the code size of the unrolled one
    const uint32_t wring0 = sbase + WOFF + (uint32_t)(warp * SX * G * TILE_B) + lane * 16;
    const uint32_t wring_end = wring0 + SX * G * TILE_B;
    uint32_t wdst = wring0 + (SX - 1) * G * TILE_B;              // destination slot of k-block j + SX - 1
    const uint8_t* wsrc = wl + (size_t)(SX - 1) * KSTRIDE;       // its global source
    const uint8_t* wsm = smem + WOFF + warp * SX * G * TILE_B;
    uint32_t wcon = 0, xps = (SX - 1) * XST, xcs = 0;           // consumer weight slot, producer / consumer activation stage (byte offsets)
    for (int j = 0; j < KBG; ++j) {
      cp_wait<SX - 2>();
      __syncthreads();
      if (j + SX - 1 < KBG) {
        cp_async16(wdst, wsrc);
        if (lane < 4) cp_async16(wdst + 512, wsrc + 512);
        if (GATEUP) {
          cp_async16(wdst + TILE_B, wsrc + TILE_B);
          if (lane < 4) cp_async16(wdst + TILE_B + 512, wsrc + TILE_B + 512);
        }
        const uint32_t stg = sbase + xps;
#pragma unroll
        for (int q = 0; q < XPT; ++q)
          if (tid + NTHR * q < XCH) cp_async16p(stg + xdst[q], xsrc[q], xok[q]);
      }
      cp_commit();
      wsrc += KSTRIDE;
#pragma unroll
      for (int q = 0; q < XPT; ++q) xsrc[q] += 64;
      wdst += G * TILE_B;
      if (wdst == wring_end) wdst = wring0;
      xps += XST;
      if (xps == SX * XST) xps = 0;
      const uint8_t* wsl = wsm + wcon;
      const uint4 wgc = *reinterpret_cast<const uint4*>(wsl + lane * 16);
      const uint2 sgc = *reinterpret_cast<const uint2*>(wsl + 512 + g * 8);
      uint4 wuc = make_uint4(0, 0, 0, 0);
      uint2 suc = make_uint2(0, 0);
      if (GATEUP) {
        wuc = *reinterpret_cast<const uint4*>(wsl + TILE_B + lane * 16);
        suc = *reinterpret_cast<const uint2*>(wsl + TILE_B + 512 + g * 8);
      }
      wcon += G * TILE_B;
      if (wcon == SX * G * TILE_B) wcon = 0;
      const uint32_t st = xbase + xcs;
      xcs += XST;
      if (xcs == SX * XST) xcs = 0;
      compute(st, wgc, sgc, wuc, suc);
    }
  } else if constexpr (!MOE_LEAN) {
    // the loop before the diet: ring slots and global pointers recomputed per k-block (kept for side-by-side builds, -DMOE_LEAN=0)
    int ps = SX - 1, cs = 0;
    for (int j0 = 0; j0 < KBG; ++j0) {
      const int j = j0;
      cp_wait<SX - 2>();
      __syncthreads();
      issue_w(j + SX - 1, ps);
      issue_x(j + SX - 1, ps);
      cp_commit();
      ps = ps + 1 == SX ? 0 : ps + 1;
      const uint8_t* wsl = smem + WOFF + (warp * SX + cs) * G * TILE_B;
      const uint4 wgc = *reinterpret_cast<const uint4*>(wsl + lane * 16);
      const uint2 sgc = *reinterpret_cast<const uint2*>(wsl + 512 + g * 8);
      uint4 wuc = make_uint4(0, 0, 0, 0);
      uint2 suc = make_uint2(0, 0);
      if (GATEUP) {
        wuc = *reinterpret_cast<const uint4*>(wsl + TILE_B + lane * 16);
        suc = *reinterpret_cast<const uint2*>(wsl + TILE_B + 512 + g * 8);
      }
      const uint32_t st = xbase + cs * XST;
      cs = cs + 1 == SX ? 0 : cs + 1;
      compute(st, wgc, sgc, wuc, suc);
    }
  } else {
    // Weights through the warp-private cp.async ring. The k-loop is unrolled by SX so that the ring slots are compile-time constants (every smem
    // address is a register plus an immediate), and the global pointers are advanced once per SX k-blocks instead of recomputed per copy.
    const uint32_t wring = sbase + WOFF + (uint32_t)(warp * SX * G * TILE_B) + lane * 16;  // this lane's destination in slot 0
    const uint8_t* wsm = smem + WOFF + warp * SX * G * TILE_B;                              // the consumer's view of slot 0
    const uint8_t* wptr = wl;                                                               // k-block j0 of this warp's weight stream
    auto issue_w2 = [&](int kb, int slot) {
      const uint32_t dst = wring + slot * (G * TILE_B);
      const uint8_t* src = wptr + (size_t)kb * KSTRIDE;
      cp_async16(dst, src);
      if (lane < 4) cp_async16(dst + 512, src + 512);
      if (GATEUP) {
        cp_async16(dst + TILE_B, src + TILE_B);
        if (lane < 4) cp_async16(dst + TILE_B + 512, src + TILE_B + 512);
      }
    };
    auto issue_x2 = [&](int kb, int slot) {  // activation chunks of the k-block kb (relative to j0) into stage `slot`
      const uint32_t stg = sbase + slot * XST;
#pragma unroll
      for (int q = 0; q < XPT; ++q)
        if (tid + NTHR * q < XCH) cp_async16p(stg + xdst[q], xsrc[q] + kb * 64, xok[q]);
    };
    // (the SX - 1 stages in flight were issued above with the generic lambdas; they used xsrc[q] += 64 per stage, so rewind that)
#pragma unroll
    for (int q = 0; q < XPT; ++q) xsrc[q] -= (SX - 1) * 64;
    for (int j0 = 0; j0 < KBG; j0 += SX) {
#pragma unroll
      for (int u = 0; u < SX; ++u) {
        const int j = j0 + u;
        if constexpr (KBG % SX != 0) {
          if (j >= KBG) break;  // KBG is not a multiple of SX (uniform across the CTA)
        }
        cp_wait<SX - 2>();
        __syncthreads();
        if (j + SX - 1 < KBG) {
          issue_w2(u + SX - 1, (u + SX - 1) % SX);
          issue_x2(u + SX - 1, (u + SX - 1) % SX);
        }
        cp_commit();
        const uint8_t* wsl = wsm + u * (G * TILE_B);
        const uint4 wgc = *reinterpret_cast<const uint4*>(wsl + lane * 16);
        const uint2 sgc = *reinterpret_cast<const uint2*>(wsl + 512 + g * 8);
        uint4 wuc = make_uint4(0, 0, 0, 0);
        uint2 suc = make_uint2(0, 0);
        if (GATEUP) {
          wuc = *reinterpret_cast<const uint4*>(wsl + TILE_B + lane * 16);
          suc = *reinterpret_cast<const uint2*>(wsl + TILE_B + 512 + g * 8);
        }
        compute(xbase + u * XST, wgc, sgc, wuc, suc);
      }
      wptr += (size_t)SX * KSTRIDE;
#pragma unroll
      for (int q = 0; q < XPT; ++q) xsrc[q] += SX * 64;
    }
  }
  cp_wait<0>();

  if (KG > 1) reduce_kgroups<W, KG, NTA, GATEUP>(smem, wf, kgi, lane, accg, accu, [] { __syncthreads(); });
  if (kgi > 0) return;

  // epilogue: lane holds [feature g / g+8][token 2t, 2t+1] of every active n-tile
  const float gs = gscale[GATEUP ? 2 * e : e] * ACC_SCALE, gsu = GATEUP ? gscale[2 * e + 1] * ACC_SCALE : 0.f;
  const int feat0 = 16 * (nb0 + wf) + g;
#pragma unroll
  for (int nt = 0; nt < NTA; ++nt) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int col = nt * 8 + 2 * t + (c & 1);
      const int pid = sm_pair[col];
      if (pid < num_pairs) {
        const int feat = feat0 + 8 * (c >> 1);
        if (GATEUP) {
          const float gv = EPI_ACC(accg[nt][c], gs), uv = EPI_ACC(accu[nt][c], gsu);
          const float v = EPI_SILU_MUL(gv, uv);
          reinterpret_cast<act_t*>(out)[(size_t)pid * KDIM + feat] = to_act(v);
        } else {
          reinterpret_cast<__nv_bfloat16*>(out)[(size_t)pid * KDIM + feat] = __float2bfloat16(EPI_ACC(accg[nt][c], gs));
        }
      }
    }
  }
  if constexpr (GATEUP) {  // publish this warp's 16 feature tiles of the block (release: the stores above are visible to whoever sees the count)
    __threadfence();
    __syncwarp();
    if (lane == 0) atomicAdd(block_done, 1);
  }
}

template <int W, int KG, int NT, int SX, int D, bool GATEUP, bool WSM>
__global__ void __launch_bounds__(32 * W * KG, MINB_CFG)
moe_gemm4(const act_t* __restrict__ xin, const uint8_t* __restrict__ wp, const float* __restrict__ gscale,
          const int* __restrict__ sorted_ids, const int* __restrict__ expert_ids, const int* __restrict__ n_post,
          void* __restrict__ out, int num_pairs, int route_ready) {
  constexpr int BSM = 8 * NT;
  constexpr int G = GATEUP ? 2 : 1;
  constexpr int RING = SX * KG * BSM * 128 + (WSM ? W * KG * SX * G * TILE_B : 0);
  constexpr int RED = (KG - 1) * W * NT * 8 * 32 * 4;
  extern __shared__ __align__(128) uint8_t smem[];
  int* sm_pair = reinterpret_cast<int*>(smem + (RING > RED ? RING : RED));  // [BSM] pair ids of this block
#ifdef MOE_TRACE
  const unsigned long long t_start = mgtimer();
#endif
  gdc_trigger();                  // the next kernel of the chain may launch (its CTAs wait for this grid before reading what it writes)
  if (!route_ready) gdc_wait();   // the block list is the previous kernel's output
#ifdef MOE_TRACE
  const unsigned long long t_wait = mgtimer();
#endif
  const int blk = blockIdx.y, nb0 = blockIdx.x * W, tid = threadIdx.x;
  int* block_done = const_cast<int*>(n_post) + 1 + blk;  // n_post is the block count followed by one hand-off counter per block (zeroed by the routing prep)
  if (blk * BSM >= n_post[0]) return;
  const int e = expert_ids[blk];
  if (e < 0) return;
  if (tid < BSM) sm_pair[tid] = sorted_ids[blk * BSM + tid];
  __syncthreads();
  int valid = 0;
#pragma unroll
  for (int r = 0; r < BSM; ++r) valid += sm_pair[r] < num_pairs ? 1 : 0;
  const int nt_active = (valid + 7) >> 3;
  if (nt_active == 0) return;
  const uint8_t* wexp = wp + (size_t)e * (G * (KDIM / 16) * KB_TOTAL * TILE_B);
  switch (nt_active) {
    case 1: moe_body4<W, KG, NT, SX, D, 1, GATEUP, WSM>(xin, wexp, gscale, out, num_pairs, e, sm_pair, nb0, route_ready, block_done); break;
    case 2: if constexpr (NT >= 2) moe_body4<W, KG, NT, SX, D, 2, GATEUP, WSM>(xin, wexp, gscale, out, num_pairs, e, sm_pair, nb0, route_ready, block_done); break;
    case 3: if constexpr (NT >= 4) moe_body4<W, KG, NT, SX, D, 3, GATEUP, WSM>(xin, wexp, gscale, out, num_pairs, e, sm_pair, nb0, route_ready, block_done); break;
    case 4: if constexpr (NT >= 4) moe_body4<W, KG, NT, SX, D, 4, GATEUP, WSM>(xin, wexp, gscale, out, num_pairs, e, sm_pair, nb0, route_ready, block_done); break;
    default:  // 5 .. 8 active n-tiles (blocks of 64 pairs for prefill-size batches): one 8-tile specialisation
      if constexpr (NT >= 8) moe_body4<W, KG, NT, SX, D, 8, GATEUP, WSM>(xin, wexp, gscale, out, num_pairs, e, sm_pair, nb0, route_ready, block_done);
      break;
  }
#ifdef MOE_TRACE
  {
    unsigned long long (*tr)[6] = g_mtrace[GATEUP ? 0 : 1];
    const int cta = blockIdx.y * gridDim.x + blockIdx.x;
    if ((tid & 31) == 0) atomicMax(&tr[cta][2], mgtimer());
    if (tid == 0) {
      unsigned smid;
      asm volatile("mov.u32 %0, %%smid;\n" : "=r"(smid));
      tr[cta][0] = t_start;
      tr[cta][1] = t_wait;
      tr[cta][3] = smid | ((unsigned long long)blk << 16);
      tr[cta][4] = e;
      tr[cta][5] = valid;
    }
  }
#endif
}

// ---------------------------------------------------------------------------------------------------------------------
// v5 main loop: producer warp + mbarrier ring. Activation image layout: [block][k-block][row][128 B] with the 16-byte chunks of
// a row swizzled like the smem tile (chunk c at position c ^ (row & 7)): GEMM1 reads the image written by gather_x, GEMM2 the
// "inter" image GEMM1 writes.
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred P1;\n LAB_WAIT:\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n @P1 bra DONE;\n bra LAB_WAIT;\n DONE:\n}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(dst), "l"(src),
               "r"(bytes), "r"(bar)
               : "memory");
}
__device__ __forceinline__ void named_bar_sync(int threads) { asm volatile("bar.sync 1, %0;\n" ::"r"(threads) : "memory"); }

template <int W, int KG, int NT, int S, int NTA, bool GATEUP>
__device__ __forceinline__ void moe_body5(const uint8_t* __restrict__ ximg, const uint8_t* __restrict__ wexp,
                                          const float* __restrict__ gscale, void* __restrict__ out, int num_pairs, int e,
                                          const int* sm_pair, int blk, int nb0, uint32_t bar_full, uint32_t bar_empty) {
  constexpr int G = GATEUP ? 2 : 1;
  constexpr int NCW = W * KG;                     // consumer warps; warp NCW is the producer
  constexpr int KBG = KB_TOTAL / KG;
  constexpr int XMAX = 8 * NT * 128;              // x bytes per k-group and stage (largest tile)
  constexpr int XB = NTA * 8 * 128;               // bytes actually copied
  constexpr int WB = W * G * TILE_B;              // weight bytes per k-group and stage
  constexpr int STAGE = KG * (XMAX + WB);
  constexpr uint32_t TX = KG * (XB + WB);
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const uint32_t sbase = smem_u32(smem);

  if (warp == NCW) {  // ---- producer
    if (lane == 0) {
      const size_t xblk = (size_t)blk * KB_TOTAL * (8 * NT) * 128;
      const uint8_t* wbase = wexp + ((size_t)(nb0 / WGRP) * KB_TOTAL) * (WGRP * G * TILE_B) + (size_t)(nb0 % WGRP) * G * TILE_B;
      for (int j = 0; j < KBG; ++j) {
        const int s = j % S, round = j / S;
        if (round > 0) mbar_wait(bar_empty + s * 8, (round - 1) & 1);
        mbar_expect_tx(bar_full + s * 8, TX);
#pragma unroll
        for (int kgq = 0; kgq < KG; ++kgq) {
          const int kb = kgq * KBG + j;
          const uint32_t st = sbase + s * STAGE + kgq * (XMAX + WB);
          bulk_g2s(st, ximg + xblk + (size_t)kb * (8 * NT) * 128, XB, bar_full + s * 8);
          bulk_g2s(st + XMAX, wbase + (size_t)kb * (WGRP * G * TILE_B), WB, bar_full + s * 8);
        }
      }
    }
    return;
  }

  // ---- consumers
  const int wf = warp % W, kgi = warp / W;
  float accg[NTA][4], accu[NTA][4];
#pragma unroll
  for (int i = 0; i < NTA; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) accg[i][j] = accu[i][j] = 0.f;
  }
  int cs = 0;
  uint32_t phase = 0;
  for (int j = 0; j < KBG; ++j) {
    mbar_wait(bar_full + cs * 8, phase);
    const uint32_t st = sbase + cs * STAGE + kgi * (XMAX + WB);
    const uint8_t* wsl = smem + cs * STAGE + kgi * (XMAX + WB) + XMAX + wf * G * TILE_B;
    const uint4 wgc = *reinterpret_cast<const uint4*>(wsl + lane * 16);
    const uint2 sgc = *reinterpret_cast<const uint2*>(wsl + 512 + g * 8);
    uint4 wuc = make_uint4(0, 0, 0, 0);
    uint2 suc = make_uint2(0, 0);
    if (GATEUP) {
      wuc = *reinterpret_cast<const uint4*>(wsl + TILE_B + lane * 16);
      suc = *reinterpret_cast<const uint2*>(wsl + TILE_B + 512 + g * 8);
    }
    const uint32_t wgs[4] = {wgc.x, wgc.y, wgc.z, wgc.w};
    const uint32_t wus[4] = {wuc.x, wuc.y, wuc.z, wuc.w};
#pragma unroll
    for (int ksp = 0; ksp < 2; ++ksp) {
      uint32_t xb[NTA][2][2];
#pragma unroll
      for (int nt = 0; nt < NTA; ++nt) {
        const int row = nt * 8 + (lane & 7);
        const int csel = 2 * (2 * ksp + (lane >> 4)) + ((lane >> 3) & 1);
        uint32_t r[4];
        ldsm_x4(r, st + row * 128 + ((csel ^ (row & 7)) << 4));
        xb[nt][0][0] = r[0]; xb[nt][0][1] = r[1]; xb[nt][1][0] = r[2]; xb[nt][1][1] = r[3];
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int s2 = 2 * ksp + h;
        uint32_t ag[4], au[4];
        dequant_step(wgs[s2], (s2 & 1) ? scale_hi(s2 < 2 ? sgc.x : sgc.y) : scale_lo(s2 < 2 ? sgc.x : sgc.y), ag);
        if (GATEUP) dequant_step(wus[s2], (s2 & 1) ? scale_hi(s2 < 2 ? suc.x : suc.y) : scale_lo(s2 < 2 ? suc.x : suc.y), au);
#pragma unroll
        for (int nt = 0; nt < NTA; ++nt) {
          mma_act(accg[nt], ag, xb[nt][h][0], xb[nt][h][1]);
          if (GATEUP) mma_act(accu[nt], au, xb[nt][h][0], xb[nt][h][1]);
        }
      }
    }
    __syncwarp();  // all lanes' reads of this stage are done; the proxy fence orders them before the producer's next bulk copy
    if (lane == 0) {
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      mbar_arrive(bar_empty + cs * 8);
    }
    if (++cs == S) { cs = 0; phase ^= 1; }
  }

  if (KG > 1) reduce_kgroups<W, KG, NTA, GATEUP>(smem, wf, kgi, lane, accg, accu, [] { named_bar_sync(NCW * 32); });
  if (kgi > 0) return;

  const float gs = gscale[GATEUP ? 2 * e : e] * ACC_SCALE, gsu = GATEUP ? gscale[2 * e + 1] * ACC_SCALE : 0.f;
  const int feat0 = 16 * (nb0 + wf) + g;
#pragma unroll
  for (int nt = 0; nt < NTA; ++nt) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int col = nt * 8 + 2 * t + (c & 1);
      const int pid = sm_pair[col];
      if (pid < num_pairs) {
        const int feat = feat0 + 8 * (c >> 1);
        if (GATEUP) {  // inter image: [block][k-block][row][swizzled 128 B]
          const float gv = EPI_ACC(accg[nt][c], gs), uv = EPI_ACC(accu[nt][c], gsu);
          const float v = EPI_SILU_MUL(gv, uv);
          const size_t o = ((size_t)blk * KB_TOTAL + (feat >> 6)) * (8 * NT) * 128 + (size_t)col * 128 +
                           ((((feat >> 3) & 7) ^ (col & 7)) << 4) + (feat & 7) * 2;
          *reinterpret_cast<act_t*>(reinterpret_cast<uint8_t*>(out) + o) = to_act(v);
        } else {
          reinterpret_cast<__nv_bfloat16*>(out)[(size_t)pid * KDIM + feat] = __float2bfloat16(EPI_ACC(accg[nt][c], gs));
        }
      }
    }
  }
}

template <int W, int KG, int NT, int S, bool GATEUP>
__global__ void __launch_bounds__(32 * (W * KG + 1), MINB_CFG)
moe_gemm5(const uint8_t* __restrict__ ximg, const uint8_t* __restrict__ wp, const float* __restrict__ gscale,
          const int* __restrict__ sorted_ids, const int* __restrict__ expert_ids, const int* __restrict__ n_post,
          void* __restrict__ out, int num_pairs, int route_ready) {
  constexpr int BSM = 8 * NT;
  constexpr int G = GATEUP ? 2 : 1;
  constexpr int RING = S * KG * (BSM * 128 + W * G * TILE_B);
  constexpr int RED = (KG - 1) * W * NT * 8 * 32 * 4;
  extern __shared__ __align__(128) uint8_t smem[];
  const int OFF = (RING > RED ? RING : RED);
  int* sm_pair = reinterpret_cast<int*>(smem + OFF);                            // [BSM]
  const uint32_t bar_full = smem_u32(smem + ((OFF + BSM * 4 + 7) & ~7));
  const uint32_t bar_empty = bar_full + S * 8;
  gdc_trigger();
  gdc_wait();  // the TMA family has no work to do ahead of its inputs
  const int blk = blockIdx.y, nb0 = blockIdx.x * W, tid = threadIdx.x;
  if (blk * BSM >= n_post[0]) return;
  const int e = expert_ids[blk];
  if (e < 0) return;
  if (tid < BSM) sm_pair[tid] = sorted_ids[blk * BSM + tid];
  if (tid == 0) {
    for (int s = 0; s < S; ++s) {
      mbar_init(bar_full + s * 8, 1);
      mbar_init(bar_empty + s * 8, W * KG);  // one arrival per consumer warp
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  int valid = 0;
#pragma unroll
  for (int r = 0; r < BSM; ++r) valid += sm_pair[r] < num_pairs ? 1 : 0;
  const int nt_active = (valid + 7) >> 3;
  if (nt_active == 0) return;
  const uint8_t* wexp = wp + (size_t)e * (G * (KDIM / 16) * KB_TOTAL * TILE_B);
  switch (nt_active) {
    case 1: moe_body5<W, KG, NT, S, 1, GATEUP>(ximg, wexp, gscale, out, num_pairs, e, sm_pair, blk, nb0, bar_full, bar_empty); break;
    case 2: if constexpr (NT >= 2) moe_body5<W, KG, NT, S, 2, GATEUP>(ximg, wexp, gscale, out, num_pairs, e, sm_pair, blk, nb0, bar_full, bar_empty); break;
    case 3: if constexpr (NT >= 4) moe_body5<W, KG, NT, S, 3, GATEUP>(ximg, wexp, gscale, out, num_pairs, e, sm_pair, blk, nb0, bar_full, bar_empty); break;
    default: if constexpr (NT >= 4) moe_body5<W, KG, NT, S, 4, GATEUP>(ximg, wexp, gscale, out, num_pairs, e, sm_pair, blk, nb0, bar_full, bar_empty); break;
  }
}

// x image for GEMM1: block b, row r <- x16[token of the r-th pair of the block] (8 KB), 16-byte chunks swizzled by row. One CTA per
// (block, 8 k-blocks); rows beyond the block's pairs are left as they are.
__global__ void __launch_bounds__(256)
gather_x(const act_t* __restrict__ x16, const int* __restrict__ sorted_ids, const int* __restrict__ n_post, uint8_t* __restrict__ ximg,
         int num_pairs, int bsm) {
  const int blk = blockIdx.x;
  if (blk * bsm >= n_post[0]) return;
  const int kb0 = blockIdx.y * 8;
  for (int q = threadIdx.x; q < 8 * bsm * 8; q += blockDim.x) {  // 8 k-blocks x bsm rows x 8 chunks
    const int kbl = q / (bsm * 8), r8 = q % (bsm * 8), row = r8 >> 3, c = r8 & 7;
    const int pid = sorted_ids[blk * bsm + row];
    if (pid >= num_pairs) continue;
    const int kb = kb0 + kbl;
    const uint4 v = *reinterpret_cast<const uint4*>(x16 + (size_t)(pid / TOPK) * KDIM + kb * 64 + c * 8);
    *reinterpret_cast<uint4*>(ximg + (((size_t)blk * KB_TOTAL + kb) * bsm + row) * 128 + ((c ^ (row & 7)) << 4)) = v;
  }
}

// ---------------------------------------------------------------------------------------------------------------------
template <int W, int KG, int NT, int SX, int D, bool GATEUP, bool WSM>
void launch4(const at::Tensor& xin, const at::Tensor& wp, const at::Tensor& gs, const at::Tensor& sorted_ids,
             const at::Tensor& expert_ids, const at::Tensor& n_post, at::Tensor& out, int64_t num_pairs, int64_t max_blocks) {
  constexpr int BSM = 8 * NT;
  constexpr int G = GATEUP ? 2 : 1;
  constexpr int RING = SX * KG * BSM * 128 + (WSM ? W * KG * SX * G * TILE_B : 0);
  constexpr int RED = (KG - 1) * W * NT * 8 * 32 * 4;
  const int smem = (RING > RED ? RING : RED) + BSM * 4;
  auto kfn = moe_gemm4<W, KG, NT, SX, D, GATEUP, WSM>;
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    init = true;
  }
  dim3 grid(KDIM / 16 / W, max_blocks);
  cudaFuncSetAttribute(kfn, cudaFuncAttributePreferredSharedMemoryCarveout, g_carveout);  // (-1: the default carveout)
  launch_pdl(kfn, grid, dim3(32 * W * KG), (size_t)smem,
             reinterpret_cast<const act_t*>(xin.data_ptr()), reinterpret_cast<const uint8_t*>(wp.data_ptr()), gs.data_ptr<float>(),
             sorted_ids.data_ptr<int>(), expert_ids.data_ptr<int>(), n_post.data_ptr<int>(), out.data_ptr(), (int)num_pairs,
             (int)g_route_ready);
}

template <int W, int KG, int NT, int S, bool GATEUP>
void launch5(const at::Tensor& ximg, const at::Tensor& wp, const at::Tensor& gs, const at::Tensor& sorted_ids,
             const at::Tensor& expert_ids, const at::Tensor& n_post, at::Tensor& out, int64_t num_pairs, int64_t max_blocks) {
  constexpr int BSM = 8 * NT;
  constexpr int G = GATEUP ? 2 : 1;
  constexpr int RING = S * KG * (BSM * 128 + W * G * TILE_B);
  constexpr int RED = (KG - 1) * W * NT * 8 * 32 * 4;
  const int smem = ((RING > RED ? RING : RED) + BSM * 4 + 7 & ~7) + 2 * S * 8;
  auto kfn = moe_gemm5<W, KG, NT, S, GATEUP>;
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    init = true;
  }
  dim3 grid(KDIM / 16 / W, max_blocks);
  cudaFuncSetAttribute(kfn, cudaFuncAttributePreferredSharedMemoryCarveout, g_carveout);  // (-1: the default carveout)
  launch_pdl(kfn, grid, dim3(32 * (W * KG + 1)), (size_t)smem,
             reinterpret_cast<const uint8_t*>(ximg.data_ptr()), reinterpret_cast<const uint8_t*>(wp.data_ptr()), gs.data_ptr<float>(),
             sorted_ids.data_ptr<int>(), expert_ids.data_ptr<int>(), n_post.data_ptr<int>(), out.data_ptr(), (int)num_pairs, (int)g_route_ready);
}

}  // namespace

// ns = 10 SX + D: v4; ns = 100 + SX: v4 with the weights through a warp-private cp.async ring; ns = 200 + S: v5.
#define CASE4(W_, KG_, NT_, SX_, D_)                                                                                  \
  if (w == W_ && kg == KG_ && nt == NT_ && ns == (SX_) * 10 + (D_)) {                                                \
    launch4<W_, KG_, NT_, SX_, D_, GU, false>(xin, wp, gs, sorted_ids, expert_ids, n_post, out, num_pairs, max_blocks); \
    return;                                                                                                           \
  }
#define CASE5(W_, KG_, NT_, NS_)                                                                                      \
  if (w == W_ && kg == KG_ && nt == NT_ && ns == 100 + (NS_)) {                                                      \
    launch4<W_, KG_, NT_, NS_, 1, GU, true>(xin, wp, gs, sorted_ids, expert_ids, n_post, out, num_pairs, max_blocks); \
    return;                                                                                                           \
  }
#define CASE5T(W_, KG_, NT_, S_)                                                                                      \
  if (w == W_ && kg == KG_ && nt == NT_ && ns == 200 + (S_)) {                                                       \
    launch5<W_, KG_, NT_, S_, GU>(xin, wp, gs, sorted_ids, expert_ids, n_post, out, num_pairs, max_blocks);          \
    return;                                                                                                           \
  }

template <bool GU>
static void dispatch(const at::Tensor& xin, const at::Tensor& wp, const at::Tensor& gs, const at::Tensor& sorted_ids,
                     const at::Tensor& expert_ids, const at::Tensor& n_post, at::Tensor& out, int64_t num_pairs,
                     int64_t nt, int64_t w, int64_t kg, int64_t ns, int64_t max_blocks) {
  // nt = 8-token n-tiles per block, w = feature warps, kg = k-groups per CTA, ns = see above
  // __CASES__
  TORCH_CHECK(false, "unsupported moe_gemm config");
}

void moe_gather(torch::Tensor x16, torch::Tensor sorted_ids, torch::Tensor n_post, torch::Tensor ximg, int64_t num_pairs,
                int64_t bsm, int64_t max_blocks) {
  gather_x<<<dim3(max_blocks, KB_TOTAL / 8), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const act_t*>(x16.data_ptr()), sorted_ids.data_ptr<int>(), n_post.data_ptr<int>(),
      reinterpret_cast<uint8_t*>(ximg.data_ptr()), (int)num_pairs, (int)bsm);
}

void moe_gemm1(torch::Tensor xin, torch::Tensor wp, torch::Tensor gs, torch::Tensor sorted_ids,
               torch::Tensor expert_ids, torch::Tensor n_post, torch::Tensor out, int64_t num_pairs, int64_t nt,
               int64_t w, int64_t kg, int64_t ns, int64_t max_blocks) {
  dispatch<true>(xin, wp, gs, sorted_ids, expert_ids, n_post, out, num_pairs, nt, w, kg, ns, max_blocks);
}

void moe_gemm2(torch::Tensor xin, torch::Tensor wp, torch::Tensor gs, torch::Tensor sorted_ids,
               torch::Tensor expert_ids, torch::Tensor n_post, torch::Tensor out, int64_t num_pairs, int64_t nt,
               int64_t w, int64_t kg, int64_t ns, int64_t max_blocks) {
  dispatch<false>(xin, wp, gs, sorted_ids, expert_ids, n_post, out, num_pairs, nt, w, kg, ns, max_blocks);
}

// ---- routing prep: local expert ids, expert-sorted pair ids padded to blocks of bsm, block->expert map and
// the activations as fp16, in one launch. CTA 0 does the (tiny) routing, the other CTAs convert x.
namespace {
// Routing of one CTA: local expert ids, the expert-sorted pair ids padded to blocks of bsm and the block -> expert map.
__device__ __forceinline__ void routing_prep(const int* __restrict__ topk_ids, int bs, const int* __restrict__ ls_ptr, int bsm,
                                             int max_blocks, int* __restrict__ local_ids, int* __restrict__ sorted_ids,
                                             int* __restrict__ block_experts, int* __restrict__ n_post) {
  __shared__ int cnt[32], start[32], cursor[32];
  const int pairs = bs * TOPK;
  const int tid = threadIdx.x;
  const int local_start = ls_ptr[0];
  if (tid < 32) cnt[tid] = cursor[tid] = 0;
  for (int i = tid; i < max_blocks * bsm; i += blockDim.x) sorted_ids[i] = pairs;  // padding sentinel
  for (int i = tid; i < max_blocks; i += blockDim.x) {
    block_experts[i] = -1;
    n_post[1 + i] = 0;  // the GEMM1 -> GEMM2 hand-off counters of the blocks (n_post holds max_blocks + 1 ints)
  }
  __syncthreads();
  for (int i = tid; i < pairs; i += blockDim.x) {
    const int lid = topk_ids[i] - local_start;
    const bool loc = (unsigned)lid < 32u;
    local_ids[i] = loc ? lid : -1;
    if (loc) atomicAdd(&cnt[lid], 1);
  }
  __syncthreads();
  if (tid < 32) {
    const int nblk = (cnt[tid] + bsm - 1) / bsm;
    int inc = nblk;
    for (int d = 1; d < 32; d <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, inc, d);
      if (tid >= d) inc += v;
    }
    const int ex = inc - nblk;
    start[tid] = ex * bsm;
    for (int b = 0; b < nblk; ++b) block_experts[ex + b] = tid;
    if (tid == 31) n_post[0] = inc * bsm;
  }
  __syncthreads();
  for (int i = tid; i < pairs; i += blockDim.x) {
    const int lid = local_ids[i];
    if (lid >= 0) sorted_ids[start[lid] + atomicAdd(&cursor[lid], 1)] = i;
  }
}

__global__ void __launch_bounds__(256)
prep_kernel(const int* __restrict__ topk_ids, const __nv_bfloat16* __restrict__ x, int bs, const int* __restrict__ ls_ptr, int bsm,
            int max_blocks, int* __restrict__ local_ids, int* __restrict__ sorted_ids, int* __restrict__ block_experts,
            int* __restrict__ n_post, act_t* __restrict__ x16) {
  if (blockIdx.x == 0) {
    routing_prep(topk_ids, bs, ls_ptr, bsm, max_blocks, local_ids, sorted_ids, block_experts, n_post);
  } else {
    const long idx = ((long)(blockIdx.x - 1) * blockDim.x + threadIdx.x) * 8;
    if (idx < (long)bs * KDIM) {
      const uint4 v = *reinterpret_cast<const uint4*>(x + idx);
      const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
      uint4 o;
      act2_t* h2 = reinterpret_cast<act2_t*>(&o);
#pragma unroll
      for (int i = 0; i < 4; ++i) h2[i] = to_act2(b2[i]);
      *reinterpret_cast<uint4*>(x16 + idx) = o;
    }
  }
}

// Same, with the pre-expert RMSNorm folded into the conversion: CTA t + 1 normalises token t (512 threads x 8 features),
// y = bf16(x * rsqrt(mean(x^2) + eps) * w) exactly as the separate norm kernel rounds it, then widened to fp16.
__global__ void __launch_bounds__(512)
prep_norm_kernel(const int* __restrict__ topk_ids, const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ norm_w,
                 float eps, int bs, const int* __restrict__ ls_ptr, int bsm, int max_blocks, int* __restrict__ local_ids,
                 int* __restrict__ sorted_ids, int* __restrict__ block_experts, int* __restrict__ n_post, act_t* __restrict__ x16) {
  if (blockIdx.x == 0) {
    routing_prep(topk_ids, bs, ls_ptr, bsm, max_blocks, local_ids, sorted_ids, block_experts, n_post);
    return;
  }
  __shared__ float red[16];
  const int tid = threadIdx.x;
  const size_t off = (size_t)(blockIdx.x - 1) * KDIM + tid * 8;
  const uint4 v = *reinterpret_cast<const uint4*>(x + off);
  const uint4 wv = *reinterpret_cast<const uint4*>(norm_w + tid * 8);
  const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
  const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
  float f[8], ss = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 t = __bfloat1622float2(b2[i]);
    f[2 * i] = t.x;
    f[2 * i + 1] = t.y;
    ss += t.x * t.x + t.y * t.y;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if ((tid & 31) == 0) red[tid >> 5] = ss;
  __syncthreads();
  float tot = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) tot += red[i];
  const float rstd = rsqrtf(tot * (1.f / KDIM) + eps);
  uint4 o;
  act2_t* h2 = reinterpret_cast<act2_t*>(&o);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 w = __bfloat1622float2(w2[i]);
    const __nv_bfloat162 y = __floats2bfloat162_rn(f[2 * i] * rstd * w.x, f[2 * i + 1] * rstd * w.y);
    h2[i] = to_act2(y);
  }
  *reinterpret_cast<uint4*>(x16 + off) = o;
}
}  // namespace

void moe_prep(torch::Tensor topk_ids, torch::Tensor x, torch::Tensor local_ids, torch::Tensor sorted_ids,
              torch::Tensor block_experts, torch::Tensor n_post, torch::Tensor x16, int64_t bs, torch::Tensor ls,
              int64_t bsm, int64_t max_blocks) {
  const int conv_blocks = (int)(((long)bs * KDIM / 8 + 255) / 256);
  prep_kernel<<<1 + conv_blocks, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      topk_ids.data_ptr<int>(), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), (int)bs, ls.data_ptr<int>(),
      (int)bsm, (int)max_blocks, local_ids.data_ptr<int>(), sorted_ids.data_ptr<int>(),
      block_experts.data_ptr<int>(), n_post.data_ptr<int>(), reinterpret_cast<act_t*>(x16.data_ptr()));
}

namespace {
// The block list alone (one CTA): depends on the routing only, so the layer runs it on the router's stream while the pooler is still going.
__global__ void __launch_bounds__(256)
route_kernel(const int* __restrict__ topk_ids, int bs, const int* __restrict__ ls_ptr, int bsm, int max_blocks, int* __restrict__ local_ids,
             int* __restrict__ sorted_ids, int* __restrict__ block_experts, int* __restrict__ n_post) {
  routing_prep(topk_ids, bs, ls_ptr, bsm, max_blocks, local_ids, sorted_ids, block_experts, n_post);
}

// The pre-expert RMSNorm alone: CTA t normalises token t of x (the pooler's output) into x16 (bf16 rounding as the ATen kernel, widened to fp16).
__global__ void __launch_bounds__(512)
norm_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ norm_w, float eps, act_t* __restrict__ x16) {
  gdc_trigger();  // the first GEMM may launch and fetch its weights while this tiny kernel runs
  __shared__ float red[16];
  const int tid = threadIdx.x;
  const size_t off = (size_t)blockIdx.x * KDIM + tid * 8;
  const uint4 wv = *reinterpret_cast<const uint4*>(norm_w + tid * 8);  // a weight: not produced by a kernel
  gdc_wait();                                                          // x is the previous kernel's output
  const uint4 v = *reinterpret_cast<const uint4*>(x + off);
  const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
  const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
  float f[8], ss = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 t = __bfloat1622float2(b2[i]);
    f[2 * i] = t.x;
    f[2 * i + 1] = t.y;
    ss += t.x * t.x + t.y * t.y;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if ((tid & 31) == 0) red[tid >> 5] = ss;
  __syncthreads();
  float tot = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) tot += red[i];
  const float rstd = rsqrtf(tot * (1.f / KDIM) + eps);
  uint4 o;
  act2_t* h2 = reinterpret_cast<act2_t*>(&o);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 w = __bfloat1622float2(w2[i]);
    const __nv_bfloat162 y = __floats2bfloat162_rn(f[2 * i] * rstd * w.x, f[2 * i + 1] * rstd * w.y);
    h2[i] = to_act2(y);
  }
  *reinterpret_cast<uint4*>(x16 + off) = o;
}

// bf16 -> fp16 widening of x (the MoE problem's own input: nothing to wait for), one CTA per token.
__global__ void __launch_bounds__(512)
cvt_kernel(const __nv_bfloat16* __restrict__ x, act_t* __restrict__ x16) {
  gdc_trigger();
  const size_t off = (size_t)blockIdx.x * KDIM + threadIdx.x * 8;
  const uint4 v = *reinterpret_cast<const uint4*>(x + off);
  const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
  uint4 o;
  act2_t* h2 = reinterpret_cast<act2_t*>(&o);
#pragma unroll
  for (int i = 0; i < 4; ++i) h2[i] = to_act2(b2[i]);
  *reinterpret_cast<uint4*>(x16 + off) = o;
}
}  // namespace

void moe_cvt(torch::Tensor x, torch::Tensor x16, int64_t bs) {
  launch_pdl(cvt_kernel, dim3((unsigned)bs), dim3(512), (size_t)0, reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
             reinterpret_cast<act_t*>(x16.data_ptr()));
}

#ifdef MOE_TRACE
torch::Tensor moe_trace(bool reset) {
  cudaDeviceSynchronize();
  auto t = torch::empty({2, 8192, 6}, torch::dtype(torch::kInt64).device(torch::kCPU));
  cudaMemcpyFromSymbol(t.data_ptr(), g_mtrace, sizeof(unsigned long long) * 2 * 8192 * 6);
  if (reset) {
    void* p = nullptr;
    cudaGetSymbolAddress(&p, g_mtrace);
    cudaMemset(p, 0, sizeof(unsigned long long) * 2 * 8192 * 6);
  }
  return t;
}
#endif
void set_carveout(int64_t percent) { g_carveout = (int)percent; }

void set_pdl(int64_t pdl, int64_t route_ready) {
  g_pdl = (int)pdl;
  g_route_ready = (int)route_ready;
}

void moe_route(torch::Tensor topk_ids, torch::Tensor local_ids, torch::Tensor sorted_ids, torch::Tensor block_experts, torch::Tensor n_post,
               int64_t bs, torch::Tensor ls, int64_t bsm, int64_t max_blocks) {
  route_kernel<<<1, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      topk_ids.data_ptr<int>(), (int)bs, ls.data_ptr<int>(), (int)bsm, (int)max_blocks, local_ids.data_ptr<int>(), sorted_ids.data_ptr<int>(),
      block_experts.data_ptr<int>(), n_post.data_ptr<int>());
}

void moe_norm(torch::Tensor x, torch::Tensor norm_w, double eps, torch::Tensor x16, int64_t bs) {
  launch_pdl(norm_kernel, dim3((unsigned)bs), dim3(512), (size_t)0, reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
             reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr()), (float)eps, reinterpret_cast<act_t*>(x16.data_ptr()));
}

void moe_prep_norm(torch::Tensor topk_ids, torch::Tensor x, torch::Tensor norm_w, double eps, torch::Tensor local_ids,
                   torch::Tensor sorted_ids, torch::Tensor block_experts, torch::Tensor n_post, torch::Tensor x16, int64_t bs,
                   torch::Tensor ls, int64_t bsm, int64_t max_blocks) {
  prep_norm_kernel<<<1 + (int)bs, 512, 0, at::cuda::getCurrentCUDAStream()>>>(
      topk_ids.data_ptr<int>(), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr()), (float)eps, (int)bs, ls.data_ptr<int>(), (int)bsm,
      (int)max_blocks, local_ids.data_ptr<int>(), sorted_ids.data_ptr<int>(), block_experts.data_ptr<int>(),
      n_post.data_ptr<int>(), reinterpret_cast<act_t*>(x16.data_ptr()));
}
'''
# CUDA_SRC>>
_DECL = ("void moe_gemm1(torch::Tensor xin, torch::Tensor wp, torch::Tensor gs, torch::Tensor sorted_ids,"
         " torch::Tensor expert_ids, torch::Tensor n_post, torch::Tensor out, int64_t num_pairs, int64_t nt, int64_t w,"
         " int64_t kg, int64_t ns, int64_t max_blocks);"
         "void moe_gemm2(torch::Tensor xin, torch::Tensor wp, torch::Tensor gs, torch::Tensor sorted_ids,"
         " torch::Tensor expert_ids, torch::Tensor n_post, torch::Tensor out, int64_t num_pairs, int64_t nt, int64_t w,"
         " int64_t kg, int64_t ns, int64_t max_blocks);"
         "void moe_prep(torch::Tensor topk_ids, torch::Tensor x, torch::Tensor local_ids, torch::Tensor sorted_ids,"
         " torch::Tensor block_experts, torch::Tensor n_post, torch::Tensor x16, int64_t bs, torch::Tensor ls,"
         " int64_t bsm, int64_t max_blocks);"
         "void moe_gather(torch::Tensor x16, torch::Tensor sorted_ids, torch::Tensor n_post, torch::Tensor ximg, int64_t num_pairs,"
         " int64_t bsm, int64_t max_blocks);"
         "void moe_prep_norm(torch::Tensor topk_ids, torch::Tensor x, torch::Tensor norm_w, double eps, torch::Tensor local_ids,"
         " torch::Tensor sorted_ids, torch::Tensor block_experts, torch::Tensor n_post, torch::Tensor x16, int64_t bs,"
         " torch::Tensor ls, int64_t bsm, int64_t max_blocks);"
         "void set_pdl(int64_t pdl, int64_t route_ready);"
         "void moe_route(torch::Tensor topk_ids, torch::Tensor local_ids, torch::Tensor sorted_ids, torch::Tensor block_experts,"
         " torch::Tensor n_post, int64_t bs, torch::Tensor ls, int64_t bsm, int64_t max_blocks);"
         "void moe_norm(torch::Tensor x, torch::Tensor norm_w, double eps, torch::Tensor x16, int64_t bs);"
         "void moe_cvt(torch::Tensor x, torch::Tensor x16, int64_t bs);\n"
         "void set_carveout(int64_t percent);")
_EXT = None

N_EXPERTS = 256
TOP_K = 8
LOCAL = 32
H = 4096
POST_NORM_EPS = 1e-8
KB = H // 64  # k-blocks of 64


# Plan per batch size: ((nt, w, kg, ns) of GEMM1, (nt, w, kg, ns) of GEMM2). nt = 8-token n-tiles per block (a block is 8 nt tokens
# of one expert), w = feature warps per CTA, kg = k-groups per CTA, ns: 10 SX + D = register-prefetch main loop (SX activation ring
# stages, weights D k-blocks ahead), 100 + SX = weights through a warp-private cp.async ring, 200 + S = TMA producer warp with S
# stages (both GEMMs of a batch size must use the same family: the TMA family hands GEMM2 the activations as an image).
# Tuned per scored batch size with tools/moe_dev.py (H100 cold time, L2-resident time) and confirmed with H200 checks.
PLAN = {
    1: ((2, 2, 2, 44), (2, 2, 4, 32)),
    # bs 8 / 16 / 32: weights through the cp.async ring with 4-warp CTAs, -14 / -16 / -4% (GEMM1) and -13 / -11 / -16% (GEMM2) against the register-prefetch plans
    # (H200 judge-side sweep e3d21731: profiler kernel time, read-flushed L2). Ring depth matters inside the layer: CTAs above ~40 KB cannot start beside the
    # pooler's CTAs; bs 8 on the H200: SX 4 / 6 1.830x against SX 3 / 4 1.751x in the MoE check, and -6..-8% in the layer check (d4c2fd7a).
    8: ((2, 2, 2, 104), (2, 2, 2, 106)),
    16: ((2, 2, 2, 106), (2, 2, 2, 106)),
    32: ((2, 2, 2, 104), (2, 2, 2, 105)),
    128: ((4, 4, 1, 104), (4, 4, 1, 104)),   # H200 whole-chain plan sweep 335251cb: 226.0 -> 211.0 us (the TMA family, ns 200+, measured equal or slightly slower: 1.719x vs 1.738x)
    256: ((4, 4, 1, 104), (4, 4, 1, 104)),   # GEMM2 through the cp.async weight ring (sweep 90d83b31: 115.2 -> 109.5 us), ring depth 4 on both GEMMs (chain sweep 335251cb: 240.7 -> 228.7 us)
}
CONFIGS = sorted({(w, kg, nt, ns) for pl in PLAN.values() for (nt, w, kg, ns) in pl}
                 | {tuple(int(v) for v in (c[1], c[2], c[0], c[3])) for c in (e.split(",") for e in os.environ.get("OKC_MOE_EXTRA", "").split(";") if e)})  # instantiated in the kernel dispatcher; OKC_MOE_EXTRA="nt,w,kg,ns;..." adds instances for plan sweeps (dev)


def _case(c):
    w, kg, nt, ns = c
    if ns >= 200:
        return "CASE5T(%d, %d, %d, %d)" % (w, kg, nt, ns - 200)
    if ns >= 100:
        return "CASE5(%d, %d, %d, %d)" % (w, kg, nt, ns - 100)
    return "CASE4(%d, %d, %d, %d, %d)" % (w, kg, nt, ns // 10, ns % 10)


EXTRA_NVCC = []  # extra nvcc flags (development: tools/bench.py --variants builds compile-time options side by side)
# Layout 2 of the nibble bytes (see dequant_step under MOE_L2): the bits of every byte of a tile's nibbles are permuted by _L2_LUT in prepare() so that the dequantization needs 5 integer
# ops per word instead of 7 (the dequantization is bound by the integer / cvt pipe at bs >= 16). Lossless (a bijection of the byte values), bit-identical results.
LAYOUT2 = os.environ.get("OKC_MOE_L2", "1") == "1"  # on: -3..-4.5% at bs >= 16 (H200 node bench: problem 2.069x -> 2.133x), bit-identical outputs; OKC_MOE_L2=0 for the old order
# bfloat16 operands for the tensor cores (-DMOE_BF16=1 in the kernel): the activation images stay bf16 as SGLang's kernels keep them, the weights are dequantized to bf16, fp32 accumulation. The nibble words are then
# in layout 3 (BF16_POS: where every bit of a nibble goes) instead of layout 2. OKC_MOE_BF16=1 turns it on.
BF16 = os.environ.get("OKC_MOE_BF16", "0") == "1"
ACT_DT = torch.bfloat16 if BF16 else torch.float16  # dtype of the activation images x16 / inter
# layout 3: per pair register of the A fragment (slot order a0, a2, a1, a3 = nibbles (0, 2), (4, 6), (1, 3), (5, 7)) the destination bits of (sign, e1, e0, m) of the first element (second: + 16); see dequant_step
_BF16_SLOTS = (((0, 2), (15, 8, 7, 6)), ((4, 6), (12, 5, 4, 3)), ((1, 3), (9, 2, 1, 0)), ((5, 7), (14, 13, 11, 10)))
BF16_POS = {(j, b): pos + 16 * lane for js, ps in _BF16_SLOTS for lane, j in enumerate(js) for b, pos in zip((3, 2, 1, 0), ps)}


def _l2_byte_lut() -> torch.Tensor:
    b = torch.arange(256, dtype=torch.int32)
    lo, hi = b & 15, b >> 4
    bit = lambda v, i: (v >> i) & 1  # noqa: E731
    out = (bit(lo, 3) << 7) | (bit(lo, 2) << 4) | (bit(lo, 1) << 3) | (bit(lo, 0) << 2) | (bit(hi, 3) << 5) | (bit(hi, 2) << 6) | (bit(hi, 1) << 1) | bit(hi, 0)
    return out.to(torch.uint8)


_L2_LUT = _l2_byte_lut()


def _cuda_ext():
    global _EXT
    if _EXT is None:
        import hashlib

        from torch.utils.cpp_extension import load_inline

        src = _CUDA_SRC
        if src is None or os.environ.get("OKC_DEV") == "1":  # dev: always use the live tools/moe_fp4.cu
            src = (Path(__file__).resolve().parent.parent / "tools" / "moe_fp4.cu").read_text()
        cases = " ".join(_case(c) for c in CONFIGS)
        src = src.replace("// __CASES__", cases)
        flags = os.environ.get("OKC_MOE_FLAGS", "").split() + list(EXTRA_NVCC) + (["-DMOE_BF16=1"] if BF16 else ["-DMOE_L2=1"] if LAYOUT2 else [])
        tag = hashlib.md5((cases + " ".join(flags) + src).encode()).hexdigest()[:8]  # (the source is part of the name: two versions of the .cu must not share a build directory)
        trace = "-DMOE_TRACE" in flags  # dev: per-CTA timeline of the v4 GEMMs (tools/_moe_trace.py)
        _EXT = load_inline(name="okc_moe_fp4_" + tag, cpp_sources=_DECL + ("\ntorch::Tensor moe_trace(bool reset);" if trace else ""), cuda_sources=src,
                           functions=["moe_gemm1", "moe_gemm2", "moe_prep", "moe_gather", "moe_prep_norm", "set_pdl", "moe_route", "moe_norm", "moe_cvt", "set_carveout"] + (["moe_trace"] if trace else []),
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90,code=sm_90"] + flags, verbose=os.environ.get("OKC_VERBOSE") == "1")
    return _EXT


def _pack_matrix(w: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    """One expert: packed E2M1 uint8 [R, K/2] + E4M3 scales [R, K/16] -> uint8 [R/16, K/64, 576] tiles.
    Tile = 512 bytes of nibbles (lane l = 4g + t owns 16 bytes: 4 k16-steps x u32 holding 8 nibbles
    nibble j = (row g + 8 (j & 1), k [2t, 2t+1, 2t+8, 2t+9][j >> 1])) + 64 bytes of scales ([g][step][row g, row g+8])."""
    dev = w.device
    rows, kdim = w.shape[0], w.shape[1] * 2
    nb, kb = rows // 16, kdim // 64
    nib = torch.stack((w & 0xF, w >> 4), dim=-1).reshape(nb, 16, kb, 4, 16)  # element 2i = low nibble
    g = torch.arange(8, device=dev)
    t = torch.arange(4, device=dev)
    j = torch.arange(8, device=dev)
    row = (8 * (j % 2))[None, None, :] + g[:, None, None]                               # [8, 1, 8]
    kk = torch.tensor([0, 1, 8, 9], device=dev)[j // 2][None, None, :] + 2 * t[None, :, None]  # [1, 4, 8]
    vals = nib[:, row, :, :, kk].to(torch.int32)  # [8 (g), 4 (t), 8 (j), nb, kb, 4 (step)]
    if BF16:  # layout 3: every bit of every nibble to its place in the word (BF16_POS)
        words = torch.zeros_like(vals[:, :, 0])
        for (jj, bit), pos in BF16_POS.items():
            words = words | (((vals[:, :, jj] >> bit) & 1) << pos)
    else:
        words = vals[:, :, 0]
        for jj in range(1, 8):
            words = words | (vals[:, :, jj] << (4 * jj))
    words = words.permute(2, 3, 0, 1, 4).reshape(nb, kb, 128).contiguous().view(torch.uint8).reshape(nb, kb, 512)
    if LAYOUT2 and not BF16:
        words = _L2_LUT.to(dev)[words.long()]
    scales = sf.view(torch.uint8).reshape(nb, 2, 8, kb, 4).permute(0, 3, 2, 4, 1).reshape(nb, kb, 64)  # [g][step][row g, row g+8]
    if BF16 and bool(((scales & 0x80) != 0).any() | (((scales >> 3) & 0xF) == 0).any()):  # the bf16 scale conversion of the kernel (scale_lo) is exact for positive normal E4M3 only
        raise ValueError("OKC_MOE_BF16=1 needs block scales that are positive normal E4M3 numbers")
    return torch.cat([words, scales], dim=-1).contiguous()




def _to_layout(packed: torch.Tensor, g: int) -> torch.Tensor:
    """[E, g * 256 feature tiles, 64 k-blocks, 576] -> [E, 32 groups of 8 tiles, 64 k-blocks, 8 tiles, g, 576] (gate then up for g = 2):
    everything a CTA needs for one k-block is contiguous."""
    return packed.view(packed.shape[0], g, 32, 8, KB, 576).permute(0, 2, 4, 3, 1, 5).contiguous()


def prepare(weights: Weights):
    dev = weights["w13"].device
    w13p = _to_layout(torch.stack([_pack_matrix(weights["w13"][e], weights["w13_sf"][e]) for e in range(LOCAL)]), 2)
    w2p = _to_layout(torch.stack([_pack_matrix(weights["w2"][e], weights["w2_sf"][e]) for e in range(LOCAL)]), 1)
    _cuda_ext()
    torch.cuda.synchronize()
    return {
        "w13p": w13p, "w2p": w2p,
        "gs13": weights["w13_gs"][:LOCAL].float().unsqueeze(1).repeat(1, 2).contiguous(),  # [LOCAL, 2]: gate, up
        "gs2": weights["w2_gs"][:LOCAL].contiguous(),
        "ls0": torch.zeros(1, dtype=torch.int32, device=dev),
        "norm_w": (weights["post_norm_w"].float() + 1.0).to(torch.bfloat16),
        "side": torch.cuda.Stream(dev),
    }


@triton.jit
def _post_norm_sum_kernel(x_ptr, w_ptr, s_ptr, out_ptr, ids_ptr, TOPK: tl.constexpr, H: tl.constexpr, eps,
                          BLOCK_H: tl.constexpr, PDLK: tl.constexpr, HOIST: tl.constexpr):
    """Per token: sum over live slots of score * rmsnorm(y * w)."""
    tok = tl.program_id(0)
    if PDLK:
        tl.extra.cuda.gdc_launch_dependents()  # the unpooler behind us may launch and fetch its weights
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if HOIST:  # the slot ids and scores were complete before this grid launched: they are loaded before the wait, so that the loads of y (behind the branch on the id) start right after it
        ar = tl.arange(0, TOPK)
        ids = tl.load(ids_ptr + tok * TOPK + ar)
        scs = tl.load(s_ptr + tok * TOPK + ar).to(tl.float32)
    if PDLK:
        tl.extra.cuda.gdc_wait()  # y is the second GEMM's output (the scores and slot ids were complete before this grid launched)
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    for k in tl.static_range(TOPK):
        if HOIST:
            idk = tl.sum(tl.where(ar == k, ids, 0), axis=0)
            sck = tl.sum(tl.where(ar == k, scs, 0.0), axis=0)
        else:
            idk = tl.load(ids_ptr + tok * TOPK + k)
        if idk >= 0:
            x = tl.load(x_ptr + (tok * TOPK + k) * H + offs, mask=mask, other=0.0).to(tl.float32)
            y = x * w
            y = y * tl.rsqrt(tl.sum(y * y, axis=0) / H + eps)
            if not HOIST:
                sck = tl.load(s_ptr + tok * TOPK + k).to(tl.float32)
            acc += y * sck
    tl.store(out_ptr + tok * H + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)


CARVEOUT = int(os.environ.get("OKC_CARVEOUT", "-1"))  # >= 0: preferred shared-memory carveout (percent) of the GEMM kernels


POST_WARPS = 0  # warps of the post kernel's programs (0: 8 for the 4096-wide rows); A/B knob
POST_HOIST = False  # the post kernel loads the slot ids and scores before its wait for the second GEMM


def _post_norm_sum(y, topk_scores, norm_weight, eps, slot_ids, pdl=False):
    tokens, topk, hidden = y.shape
    out = torch.empty((tokens, hidden), dtype=y.dtype, device=y.device)
    block_h = triton.next_power_of_2(hidden)
    _post_norm_sum_kernel[(tokens,)](y, norm_weight, topk_scores, out, slot_ids, TOPK=topk, H=hidden, eps=eps,
                                     BLOCK_H=block_h, PDLK=pdl, HOIST=POST_HOIST, launch_pdl=pdl, num_warps=POST_WARPS or (8 if block_h >= 4096 else 4), num_stages=2)
    return out


def _max_blocks(num_pairs, bsm):
    """Most blocks (of bsm pairs of one expert) any routing of num_pairs pairs can fill, i.e. the rows the GEMM grids launch: no more than one
    block per pair, and once every local expert holds a pair, each further bsm pairs open at most one more. (The grid has to be fixed when
    the graph is captured; at 8 pairs the old bound LOCAL + ceil(pairs / bsm) = 33 rows launched 4,000 CTAs that leave at once: ~4.6 us.)"""
    return num_pairs if num_pairs <= LOCAL else LOCAL + (num_pairs - LOCAL) // bsm


def _plan(bs):
    for key in (1, 8, 16, 64, 160):
        if bs <= key:
            return PLAN[{64: 32, 160: 128}.get(key, key)]
    return PLAN[256]


PDL = True  # programmatic dependent launch along norm / widen -> GEMM1 -> GEMM2 -> post (the layer sets it too): programmatic dependent launch along norm -> GEMM1 -> GEMM2 -> post, with the block list built beside the pooler


def route(topk_ids, local_start, state):
    """The block list of the routed pairs (local expert ids, expert-sorted pair ids, block -> expert map): depends on the routing only, so the
    layer builds it on the router's stream while the pooler is still running; forward(..., routed=...) takes it."""
    bs = topk_ids.shape[0]
    p1, _ = _plan(bs)
    bsm = 8 * p1[0]
    max_blocks = _max_blocks(bs * TOP_K, bsm)
    dev = topk_ids.device
    ls = local_start if torch.is_tensor(local_start) else (
        state["ls0"] if local_start == 0 else torch.tensor([local_start], dtype=torch.int32, device=dev))
    local_ids = torch.empty((bs, TOP_K), dtype=torch.int32, device=dev)
    sorted_ids = torch.empty((max_blocks * bsm,), dtype=torch.int32, device=dev)
    block_experts = torch.empty((max_blocks,), dtype=torch.int32, device=dev)
    n_post = torch.empty((max_blocks + 1,), dtype=torch.int32, device=dev)  # block count + one GEMM1 -> GEMM2 hand-off counter per block
    _cuda_ext().moe_route(topk_ids, local_ids, sorted_ids, block_experts, n_post, bs, ls, bsm, max_blocks)
    return local_ids, sorted_ids, block_experts, n_post


def forward(x, topk_ids, topk_weights, local_start, state, norm_w, pre_norm=None, routed=None, side=None):
    """x bf16 [bs, 4096]; topk_ids int32 [bs, 8] (global expert ids); topk_weights float32 [bs, 8]; local_start: this GPU's
    first expert (int, or an int32 [1] tensor). Returns bf16 [bs, 4096]: sum over local experts of weight * RMSNorm(expert out).
    pre_norm = (bf16 weight [4096], eps): x is the un-normalised input and the pre-expert RMSNorm is folded into the prep kernel."""
    bs = x.shape[0]
    p1, p2 = _plan(bs)
    bsm = 8 * p1[0]
    num_pairs = bs * TOP_K
    max_blocks = _max_blocks(num_pairs, bsm)
    dev = x.device
    ext = _cuda_ext()
    ext.set_carveout(CARVEOUT)  # (also -1: a launch must not inherit the previous case's setting)
    ls = local_start if torch.is_tensor(local_start) else (
        state["ls0"] if local_start == 0 else torch.tensor([local_start], dtype=torch.int32, device=dev))
    pdl = bool(PDL and routed is not None and p1[3] < 200)  # the TMA family keeps the plain launch chain
    if routed is not None:
        local_ids, sorted_ids, block_experts, n_post = routed
        x16 = torch.empty((bs, H), dtype=ACT_DT, device=dev)
        ext.set_pdl(int(pdl), int(pdl))  # the block list is complete when the GEMM grids launch (it was built beside the producer of x)
        if pre_norm is None:
            ext.moe_cvt(x, x16, bs)
        else:
            ext.moe_norm(x, pre_norm[0], pre_norm[1], x16, bs)
        if side is not None:  # join the block-list stream behind the widening kernel: the GEMMs then launch programmatically after it
            torch.cuda.current_stream().wait_stream(side)
    else:
        local_ids = torch.empty((bs, TOP_K), dtype=torch.int32, device=dev)
        sorted_ids = torch.empty((max_blocks * bsm,), dtype=torch.int32, device=dev)
        block_experts = torch.empty((max_blocks,), dtype=torch.int32, device=dev)
        n_post = torch.empty((max_blocks + 1,), dtype=torch.int32, device=dev)  # block count + one GEMM1 -> GEMM2 hand-off counter per block
        x16 = torch.empty((bs, H), dtype=ACT_DT, device=dev)
        ext.set_pdl(0, 0)
        if pre_norm is None:
            ext.moe_prep(topk_ids, x, local_ids, sorted_ids, block_experts, n_post, x16, bs, ls, bsm, max_blocks)
        else:
            ext.moe_prep_norm(topk_ids, x, pre_norm[0], pre_norm[1], local_ids, sorted_ids, block_experts, n_post, x16, bs, ls, bsm,
                              max_blocks)
    y = torch.empty((num_pairs, H), dtype=torch.bfloat16, device=dev)
    if p1[3] >= 200:  # TMA family: the activations travel as images [block][k-block][row][128 B]
        ximg = torch.empty((max_blocks * KB * bsm * 128,), dtype=torch.uint8, device=dev)
        inter = torch.empty_like(ximg)
        ext.moe_gather(x16, sorted_ids, n_post, ximg, num_pairs, bsm, max_blocks)
        ext.moe_gemm1(ximg, state["w13p"], state["gs13"], sorted_ids, block_experts, n_post, inter, num_pairs, *p1, max_blocks)
    else:
        inter = torch.empty((num_pairs, H), dtype=ACT_DT, device=dev)
        ext.moe_gemm1(x16, state["w13p"], state["gs13"], sorted_ids, block_experts, n_post, inter, num_pairs, *p1, max_blocks)
    chain = bool(CHAIN_PDL and routed is None and p1[3] < 200 and p2[3] < 200)
    if chain:  # GEMM1 (just launched without the attribute) waits for the prep kernel at its start; GEMM2's block list was complete before GEMM1 launched
        ext.set_pdl(1, 1)
    ext.moe_gemm2(inter, state["w2p"], state["gs2"], sorted_ids, block_experts, n_post, y, num_pairs, *p2, max_blocks)
    out = _post_norm_sum(y.view(bs, TOP_K, H), topk_weights, norm_w, POST_NORM_EPS, local_ids, pdl=pdl or chain)
    ext.set_pdl(0, 0)
    return out


SPLIT = False  # the block list on a side stream while x is widened: +0.8..2.5 us in the MoE problem on the H100 (nothing to overlap with there); the layer builds it beside the pooler
CHAIN_PDL = True  # GEMM2 and the post kernel launch programmatically behind the previous kernel; GEMM2's CTAs of a block start as soon as GEMM1 has written that block's rows
# (per-block counters in n_post), not when its whole grid is done. H100, interleaved A/B: bs 1 / 8 / 16 / 32 / 128 / 256 -3.0 / -5.3 / -4.3 / -10.2 / -5.2 / -21.3 us
# (without the counters the same chain measured -0.5 .. -1.2 us at some shapes and +0.5 .. +0.9 us at others)


def kernel_fn(data, state):
    x, topk_ids, local_start = data["hidden_states"], data["topk_ids"], data["config"]["local_start"]
    if not SPLIT or x.shape[0] > 256:
        return forward(x, topk_ids, data["topk_weights"], local_start, state, state["norm_w"])
    main, side = torch.cuda.current_stream(), state["side"]
    side.wait_stream(main)
    with torch.cuda.stream(side):
        routed = route(topk_ids, local_start, state)
    out = forward(x, topk_ids, data["topk_weights"], local_start, state, state["norm_w"], routed=routed, side=side)
    return out

# ======================================================================================================================================================
# Vendored expert kernel: team vjeux's muse_moe_w4a16 kernels (Apache-2.0, github.com/vjeux), with our edits (see tools/make_moe_mix.py in the repo):
# KPERM3 K-permutation of the weight stages after alygg77/okc-muse-spark-kernels (Apache-2.0), BF16 stream-K partial tiles, BF16 per-route output.
# Used for 1, 8, 128 and 256 tokens only; the other batch sizes run the grouped GEMMs above (our own).
# ======================================================================================================================================================
from torch.utils.cpp_extension import load_inline
vm_CUDA_SRC = r'''
#include <cuda_bf16.h>
#include <type_traits>
#include <cuda_runtime.h>
#include <stdint.h>
#ifndef OKC_DEBUG
#define OKC_DEBUG 0
#endif
#ifndef OKC_EARLYW
#define OKC_EARLYW 0  /* (changed from the published source) 1: the griddepcontrol.wait moves from the first instruction to the first read of x: routing and the first weight copies run before it */
#endif
#if OKC_EARLYW
#define EARLYW_WAIT() asm volatile("griddepcontrol.wait;\n" ::: "memory")
#else
#define EARLYW_WAIT() ((void)0)
#endif
#ifndef OKC_NS
#define OKC_NS 4
#endif
#ifndef OKC_FNST
#define OKC_FNST 4
#endif
#ifndef OKC_USE_TMA
#define OKC_USE_TMA 1
#endif
#ifndef OKC_TWOACC
#define OKC_TWOACC 1
#endif
#ifndef OKC_NACC
#define OKC_NACC 2
#endif
#ifndef OKC_BEPI
#define OKC_BEPI 0
#endif
#ifndef OKC_FPF
#define OKC_FPF 4
#endif
#ifndef OKC_RLOAD
#define OKC_RLOAD 1
#endif
#ifndef OKC_SKSC2
#define OKC_SKSC2 0
#endif
#ifndef OKC_FTSC2
#define OKC_FTSC2 0
#endif
#ifndef OKC_F1EARLY
#define OKC_F1EARLY 1
#endif
#ifndef OKC_WGSFINSS
#define OKC_WGSFINSS 1
#endif
#ifndef OKC_WGSDESC0
#define OKC_WGSDESC0 1
#endif
#ifndef OKC_WGSSC2
#define OKC_WGSSC2 1
#endif
#ifndef OKC_FINCOL
#define OKC_FINCOL 1
#endif
#ifndef OKC_WGMIN
#define OKC_WGMIN 9
#endif
#ifndef OKC_WGALU
#define OKC_WGALU 1
#endif
#ifndef OKC_XPRE
#define OKC_XPRE 1
#endif
#ifndef OKC_PROBE
#define OKC_PROBE 0
#endif
#ifndef OKC_EPI4
#define OKC_EPI4 1
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define FAST1_ARCH 1
#else
#define FAST1_ARCH 0
#endif
#ifndef OKC_FAST1
#define OKC_FAST1 3
#endif
#define FAST1_ON (OKC_FAST1 > 0 && OKC_TINY && FAST1_ARCH && OKC_USE_TMA)
#ifndef OKC_CPFF
#define OKC_CPFF 1
#endif
#ifndef OKC_FCOSTBB
#define OKC_FCOSTBB OKC_FCOSTB
#endif
#ifndef OKC_FCOSTSB
#define OKC_FCOSTSB OKC_FCOST
#endif
#ifndef OKC_DYN
#define OKC_DYN 1
#endif
#ifndef OKC_DYNK
#define OKC_DYNK 4
#endif
#ifndef OKC_TDYN
#define OKC_TDYN 0
#endif
#define SKDYN (OKC_DYN && (!OKC_TINY || OKC_TDYN) && FAST1_ARCH && OKC_USE_TMA && OKC_SKT == 8 && !OKC_XPF && !OKC_NOLOAD)
#ifndef OKC_FT_T
#define OKC_FT_T 64
#endif
#ifndef OKC_SPLIT
#define OKC_SPLIT 0
#endif
#ifndef OKC_TINY
#define OKC_TINY 0
#endif
#ifndef OKC_NW
#define OKC_NW 8
#endif
#ifndef OKC_EARLYN
#define OKC_EARLYN 1
#endif
#ifndef OKC_BIGM
#define OKC_BIGM 64
#endif
#ifndef OKC_XPF2
#define OKC_XPF2 1
#endif
#ifndef OKC_XPF
#define OKC_XPF 0
#endif
#ifndef OKC_CPF
#define OKC_CPF 1
#endif
#ifndef OKC_FATSTATIC
#define OKC_FATSTATIC 1
#endif
#ifndef OKC_FCOST
#define OKC_FCOST 40
#endif
#ifndef OKC_FCOST2
#define OKC_FCOST2 OKC_FCOST
#endif
#ifndef OKC_FCOSTB
#define OKC_FCOSTB 40
#endif
#ifndef OKC_FCOSTB2
#define OKC_FCOSTB2 OKC_FCOSTB
#endif
#ifndef OKC_WS
#define OKC_WS 0
#endif
#ifndef OKC_LAUNCHCHK
#define OKC_LAUNCHCHK 0
#endif
#ifndef OKC_WGSX
#define OKC_WGSX 0
#endif
#ifndef OKC_WGSREL32
#define OKC_WGSREL32 0
#endif
#ifndef OKC_WGS
#define OKC_WGS 0
#endif
#if OKC_WGS && !(OKC_NW == 16 && !OKC_FAST1 && OKC_PRMTSC && !OKC_WS && OKC_FINCOL)
#error "OKC_WGS: 16 warps, PRMT scales, column final pass, no FAST1 / WS"
#endif
#ifndef OKC_FDIV
#define OKC_FDIV 1
#endif
#if OKC_FDIV
#define SILU_DIV(a, b) __fdividef((a), (b))
#else
#define SILU_DIV(a, b) ((a) / (b))
#endif
#ifndef OKC_UWARP
#define OKC_UWARP 1
#endif
#if OKC_UWARP
#define WARP_IDX(t) __shfl_sync(0xffffffffu, (t) >> 5, 0)
#else
#define WARP_IDX(t) ((t) >> 5)
#endif
#ifndef OKC_DQ7
#define OKC_DQ7 0
#endif
#ifndef OKC_DQIMAD
#define OKC_DQIMAD 1
#endif
#ifndef OKC_PRMTSC
#define OKC_PRMTSC 0
#endif
#ifndef OKC_FINPF
#define OKC_FINPF 0
#endif
#ifndef OKC_XNOLUT
#define OKC_XNOLUT 0
#endif
#ifndef OKC_XNODQ
#define OKC_XNODQ 0
#endif
#ifndef OKC_XNOMMA
#define OKC_XNOMMA 0
#endif
#ifndef OKC_WSNR
#define OKC_WSNR 4
#endif
#if OKC_WS && !(OKC_TINY && OKC_FAST1 && OKC_USE_TMA && OKC_FATSTATIC)
#error "OKC_WS: tiny TMA build with FAST1 only"
#endif
#ifndef OKC_NOLOAD
#define OKC_NOLOAD 0
#endif
#ifndef OKC_NOCOMPUTE
#define OKC_NOCOMPUTE 0
#endif
namespace okc {
#ifndef OKC_L2H
#define OKC_L2H 1
#endif
#if OKC_L2H
#define L2H_SUFFIX ".L2::cache_hint"
#define L2H_OPERAND ", %4"
#define L2H_ARG , "l"(0x12F0000000000000ull)
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) {
  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;\n" ::"l"(a), "h"(*reinterpret_cast<unsigned short*>(&v)), "l"(0x14F0000000000000ull) : "memory");
}
__device__ __forceinline__ void st_keep_f32(float* a, float v) {
  asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;\n" ::"l"(a), "f"(v), "l"(0x14F0000000000000ull) : "memory");
}
#else
#define L2H_SUFFIX ""
#define L2H_OPERAND ""
#define L2H_ARG
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) { *a = v; }
__device__ __forceinline__ void st_keep_f32(float* a, float v) { *a = v; }
#endif
constexpr int HD = 4096, ID = 4096;
constexpr int NW = OKC_NW, NT = NW * 32;
constexpr int NTL = NT + (OKC_WGS ? 64 : OKC_WS ? 32 : 0);
constexpr int NRB = OKC_WS ? OKC_WSNR : 2;
#if OKC_WS || OKC_WGS
#define CTA_SYNC() asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory")
#define WS_JOIN() asm volatile("bar.sync 2, %0;\n" ::"n"(NTL) : "memory")
#else
#define CTA_SYNC() __syncthreads()
#endif
constexpr int NCH = 64 / NW;
#ifndef OKC_SKT
#define OKC_SKT 8
#endif
#if OKC_SKT > 8 && OKC_EPI4
#error "OKC_EPI4 assumes single-tile skinny jobs"
#endif
constexpr int SK_T = OKC_SKT;
constexpr int RED_W = OKC_SKT > 8 ? 8 : 4;
static_assert(!OKC_WS || OKC_SKT == 8, "OKC_WS assumes single-tile skinny jobs");
constexpr int FT_T = OKC_FT_T;
constexpr int RB_A = 2 * ID / 16, RB_B = HD / 16;
constexpr int UB_A = RB_A / 16, UB_B = RB_B / 16;
constexpr int RB_A_LOG = 9, RB_B_LOG = 8;
static_assert((1 << RB_B_LOG) == RB_B, "RB_B must be 256");
constexpr int BFLAG = 1 << 30;
__device__ __forceinline__ int dyn_pool(int nS, int G) { const int d = G * OKC_DYNK; return SKDYN ? (d < nS ? d : nS) : 0; }
static_assert((1 << RB_A_LOG) == RB_A, "RB_A must be 512");
static_assert(OKC_NSF <= 7 && OKC_NS <= 5, "barrier slots");
constexpr int MMAX = 384, EMAX = MMAX * 8, JMAX = 32 + EMAX / FT_T + 8;
constexpr int XP_SK = HD + 8;
constexpr int KS = 256;
constexpr int XP_FT = KS + 8;
constexpr int NST = 3;
constexpr float TWO62 = 4.611686018427388e18f;
struct Params {
  const uint4* wA; const uint4* sA; const float* gsA;
  const uint4* wB; const uint4* sB; const float* gsB;
  const uint32_t* lut; const __nv_bfloat16* normw;
  const unsigned char* wAf; const unsigned char* wBf;
  const unsigned char* wAu; const unsigned char* wBu;
  const unsigned char* wAn; const unsigned char* wBn;
  const unsigned char* wAs; const unsigned char* wBs;
  __nv_bfloat16* xA; __nv_bfloat16* xB;
  int* xready;
  int* doneAs;
  uint32_t zero;
  const __nv_bfloat16* x; const int* topk_ids; const float* topk_w;
  int M, lo, nloc;
  float* pnss;
  int* ctr;
  int* doneA;
  __nv_bfloat16* inter;
  float* ybuf;
  float* ss;
  float* ss1;
  __nv_bfloat16* out;
  unsigned long long* dbg;
};
struct Smem {
  uint32_t lut[256];
#if !OKC_WGS
  float red[NRB][NW][32][RED_W];
#else
  float red[1][1][1][RED_W];
#endif
#if OKC_WS
  uint64_t wse[8], wsrf[8], wsre[8];
  int wsr[4];
#endif
#if OKC_WGS
  uint64_t bars[24];
  int wglast[4];
  int wcp[JMAX + 1];
  int wcpB[JMAX + 1];
  int jrow[JMAX + 1];
  uint32_t wtot;
  uint32_t wtotB;
#else
  uint64_t bars[12];
#endif
#if OKC_WGS
  int wgr[4];
#endif
  int seq, fseq, preissued, preissuedB;
  int fcnt[32];
  void* xbuf_ptr;
  int cnt[64], off[64];
  int wc[NW][32];
  int jE[JMAX], jS[JMAX], jC[JMAX], forder[JMAX];
  int njF, njS, unit;
  int gen;
  float* ssp;
  int uslot[8];
  int dync[JMAX];
  int unit_next, unit_next2;
  signed char eid[EMAX];
  short ent[EMAX];
  short pos[EMAX];
};
__device__ __forceinline__ int muldiv_g(int a, int c, int G, float rG) {
  const int p = a * c;
  int q = __float2int_rz((float)p * rG);
  if (q * G > p) --q;
  else if ((q + 1) * G <= p) ++q;
  return q;
}
__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t dq_hi(uint32_t q) { return (q & 0x80008000u) | ((q & 0x70007000u) >> 6); }
__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint4 ldg_stream(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {
  uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
  int sz = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(sz));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
#define DBG(k) do { if (OKC_DEBUG && threadIdx.x == 0 && p.dbg) p.dbg[blockIdx.x * 8 + (k)] = gtimer(); } while (0)
extern __shared__ __align__(16) unsigned char smem_raw[];
__device__ __forceinline__ float* ss_cur();
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  constexpr uint32_t M = 0x81C081C0u;
  r0 = q & M;
  r1 = __funnelshift_r(q, q, 6) & M;
  r2 = __funnelshift_r(q, q, 10) & M;
#if OKC_DQ7
  r1 = (q * 16u) & M;
  r2 = __funnelshift_l(q, q, 10) & M;
  r3 = ((q * 64u) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
  return;
#endif
#if OKC_DQIMAD
  r3 = ((q * 16u) & 0x81808180u) | (__funnelshift_r(q, q, 4) & 0x00400040u);
#else
  r3 = (__funnelshift_l(q, q, 4) & 0x81808180u) | (__funnelshift_r(q, q, 4) & 0x00400040u);
#endif
}
__device__ __forceinline__ void chunk_mma(uint4 w, uint32_t sg, uint32_t sg8, const uint32_t* b, float* acc) {
  const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
  for (int st = 0; st < 4; ++st) {
    uint32_t r0, r1, r2, r3;
    dq4(ww[st], r0, r1, r2, r3);
    mma_bf16(acc, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg), bmul2(r3, sg8), b[2 * st], b[2 * st + 1]);
  }
}
__device__ void early_issue(const Params& p, Smem& S);
__device__ void route(const Params& p, Smem& S) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const int E = p.M * 8;
  const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;
  const int i0 = warp * CH, i1 = min(E, i0 + CH);
  if (tid < NW * 32) S.wc[tid >> 5][tid & 31] = 0;
#if OKC_RLOAD && OKC_WGS
  {
    constexpr int LPT = (EMAX / 4 + NT - 1) / NT;
    int4 ev[LPT];
    const int E4 = E >> 2;
#pragma unroll
    for (int k = 0; k < LPT; ++k) {
      const int i4 = tid + k * NT;
      ev[k] = i4 < E4 ? __ldg(reinterpret_cast<const int4*>(p.topk_ids) + i4) : make_int4(0, 0, 0, 0);
    }
#pragma unroll
    for (int k = 0; k < LPT; ++k) {
      const int i4 = tid + k * NT;
      if (i4 < E4) {
        const int v[4] = {ev[k].x - p.lo, ev[k].y - p.lo, ev[k].z - p.lo, ev[k].w - p.lo};
        char4 c;
        c.x = (signed char)((v[0] >= 0 && v[0] < p.nloc) ? v[0] : -1);
        c.y = (signed char)((v[1] >= 0 && v[1] < p.nloc) ? v[1] : -1);
        c.z = (signed char)((v[2] >= 0 && v[2] < p.nloc) ? v[2] : -1);
        c.w = (signed char)((v[3] >= 0 && v[3] < p.nloc) ? v[3] : -1);
        *reinterpret_cast<char4*>(&S.eid[i4 * 4]) = c;
      }
    }
  }
#else
#pragma unroll 8
  for (int i = tid; i < E; i += NT) {
    int e = __ldg(p.topk_ids + i) - p.lo;
    S.eid[i] = (signed char)((e >= 0 && e < p.nloc) ? e : -1);
  }
#endif
  CTA_SYNC();
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? (int)S.eid[i] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
  }
  CTA_SYNC();
  if (warp == 0) {
    int c[NW];
    int tot = 0;
#pragma unroll
    for (int w = 0; w < NW; ++w) { c[w] = (lane < p.nloc) ? S.wc[w][lane] : 0; tot += c[w]; }
    int incl = tot;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { int v = __shfl_up_sync(0xffffffffu, incl, d); if (lane >= d) incl += v; }
    int off = incl - tot;
    S.cnt[lane] = tot;
    S.off[lane] = off;
    int o2 = off;
#pragma unroll
    for (int w = 0; w < NW; ++w) { S.wc[w][lane] = o2; o2 += c[w]; }
#if OKC_SPLIT
    static_assert(OKC_TINY, "OKC_SPLIT: skinny-only (tiny-style) build");
    const int nfj = 0;
    const int nsj = (tot + SK_T - 1) / SK_T;
#else
    const int nfj = tot > SK_T ? (tot + FT_T - 1) / FT_T : 0;
    const int nsj = (tot > 0 && tot <= SK_T) ? 1 : 0;
#endif
    int fi = nfj, si = nsj;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      int v1 = __shfl_up_sync(0xffffffffu, fi, d), v2 = __shfl_up_sync(0xffffffffu, si, d);
      if (lane >= d) { fi += v1; si += v2; }
    }
    const int nfTot = __shfl_sync(0xffffffffu, fi, 31), nsTot = __shfl_sync(0xffffffffu, si, 31);
    int fj = fi - nfj, sj = nfTot + si - nsj;
    for (int q = 0; q < nfj; ++q) {
      S.jE[fj + q] = lane; S.jS[fj + q] = off + q * FT_T; S.jC[fj + q] = min(FT_T, tot - q * FT_T);
    }
#if OKC_SPLIT
    for (int q = 0; q < nsj; ++q) { S.jE[sj + q] = lane; S.jS[sj + q] = off + q * SK_T; S.jC[sj + q] = min(SK_T, tot - q * SK_T); }
#else
    if (nsj) { S.jE[sj] = lane; S.jS[sj] = off; S.jC[sj] = tot; }
#endif
    if (lane == 0) { S.njF = nfTot; S.njS = nsTot; }
    __syncwarp();
#if !OKC_WGS
    int pos = 0;
    for (int key = FT_T / 8; key >= 1; --key) {
      for (int f0 = 0; f0 < nfTot; f0 += 32) {
        const int f = f0 + lane;
        const bool m = f < nfTot && ((S.jC[f] + 7) >> 3) == key;
        const unsigned bal = __ballot_sync(0xffffffffu, m);
        if (m) S.forder[pos + __popc(bal & ((1u << lane) - 1u))] = f;
        pos += __popc(bal);
      }
    }
#endif
  }
  CTA_SYNC();
  early_issue(p, S);
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? (int)S.eid[i] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0) {
      const int q = S.wc[warp][e] + __popc(peers & ((1u << lane) - 1u));
      S.ent[q] = (short)i;
      S.pos[i] = (short)q;
    } else if (i < i1) {
      S.pos[i] = -1;
    }
    __syncwarp();
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
    __syncwarp();
  }
  CTA_SYNC();
}
template <bool PB>
__device__ __forceinline__ void sk_load_w(const Params& p, int e, int rb, int lane, int warp, uint4 (&w)[NCH], uint4& s) {
  const int rbs = PB ? RB_B : RB_A;
  const uint4* wb = (PB ? p.wB : p.wA) + ((size_t)(e * rbs + rb) * NW + warp) * (NCH * 32) + lane;
  const uint4* sb = (PB ? p.sB : p.sA) + ((size_t)(e * rbs + rb) * NW + warp) * 32 + lane;
#pragma unroll
  for (int c = 0; c < NCH; ++c) w[c] = ldg_stream(wb + c * 32);
  s = ldg_stream(sb);
}
template <bool PB>
__device__ __forceinline__ void sk_stage_x(const Params& p, const Smem& S, int j, __nv_bfloat16* xs, int nrows) {
  const int tid = threadIdx.x;
  const int cnt = S.jC[j], st = S.jS[j];
  const int tot = nrows * (HD / 8);
#pragma unroll 4
  for (int i = tid; i < tot; i += NT) {
    int r = i >> 9, c = i & 511;
    bool v = r < cnt;
    const __nv_bfloat16* src;
    if (PB) src = p.inter + (size_t)(st + (v ? r : 0)) * ID + c * 8;
    else src = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + c * 8;
    cp_async16(xs + r * XP_SK + c * 8, src, v);
  }
  cp_commit();
}
__device__ __forceinline__ float probe_q(float v) {
#if OKC_PROBE
  uint32_t b = __float_as_uint(v);
  b += 0x7FFFFu + ((b >> 20) & 1u);
  return __uint_as_float(b & 0xFFF00000u);
#else
  return v;
#endif
}
__device__ __forceinline__ void epi_A(const Params& p, int pstart, int ntok, int tok0, int col, float gsc, const float* r) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    int tk = tok0 + h;
    if (tk < ntok) {
      float gt = r[h] * gsc, up = r[2 + h] * gsc;
      float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;
      st_keep_bf16(p.inter + ((size_t)(pstart + tk) * ID + col), __float2bfloat16(probe_q(v)));
    }
  }
}
__device__ __forceinline__ void epi_B(const Params& p, int pstart, int ntok, int tok0, int n0, float gsc, const float* r,
                                      float* sq) {
  const float w0 = 1.f + __bfloat162float(p.normw[n0]), w1 = 1.f + __bfloat162float(p.normw[n0 + 8]);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    int tk = tok0 + h;
    float v0 = r[h] * gsc * w0, v1 = r[2 + h] * gsc * w1;
    sq[h] = v0 * v0 + v1 * v1;
    if (tk < ntok) {
      st_keep_f32(p.ybuf + ((size_t)(pstart + tk) * HD + n0), v0);
      st_keep_f32(p.ybuf + ((size_t)(pstart + tk) * HD + n0 + 8), v1);
    }
  }
}
__device__ __forceinline__ void ss_reduce_add(const Params& p, int pstart, int ntok, int tok0, float* sq, int g) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 4);
    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 8);
    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 16);
  }
  if (g == 0) {
#pragma unroll
    for (int h = 0; h < 2; ++h)
      if (tok0 + h < ntok) atomicAdd(&ss_cur()[pstart + tok0 + h], sq[h]);
  }
}
__device__ __forceinline__ int fat_cost(int cnt) {
  int nt = (cnt + 7) >> 3;
  int c = 22 + 8 * nt;
  return c < 32 ? 32 : c;
}
struct UnitIter {
  int j, nj, njF, ubs, rbs, ul, uh;
  long long Jc, lo, hi;
  __device__ int cost(const Smem& S, int jj) const { return jj < njF ? fat_cost(S.jC[jj]) : 4; }
  __device__ int count(int jj) const { return jj < njF ? ubs : rbs; }
  __device__ bool seek(const Smem& S) {
    while (j < nj && Jc < hi) {
      int c = cost(S, j), n = count(j);
      long long a = lo - Jc, b = hi - Jc;
      int l = a <= 0 ? 0 : (int)min((long long)n, (a + c - 1) / c);
      int h = b <= 0 ? 0 : (int)min((long long)n, (b + c - 1) / c);
      if (l < h) { ul = l; uh = h; return true; }
      Jc += (long long)c * n;
      ++j;
    }
    j = nj;
    return false;
  }
  __device__ bool next(const Smem& S, int u, int& jn, int& un) {
    if (u + 1 < uh) { jn = j; un = u + 1; return true; }
    Jc += (long long)cost(S, j) * count(j);
    ++j;
    if (seek(S)) { jn = j; un = ul; return true; }
    return false;
  }
};
constexpr int UNIT_CODES = 32768, UNIT_SC = 4096, UNIT_BYTES = UNIT_CODES + UNIT_SC;
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
#if OKC_PRMTSC
#define SCD(word, b) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * 16u + 0x5C005C00u)
#define SCDK(word, b, k16) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * (k16) + 0x5C005C00u)
#endif
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_arrive1(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
      ::"r"(smem_u32(bar)), "r"(parity) : "memory");
#else
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.test_wait.parity.shared.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
      ::"r"(smem_u32(bar)), "r"(parity) : "memory");
#endif
}
template <bool PB>
__device__ __forceinline__ void ring_issue(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
  const size_t blk = (size_t)S.jE[j] * rbs + rb;
  const unsigned char* src = (PB ? p.wBu : p.wAu) + blk * (size_t)UNIT_BYTES;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && OKC_USE_TMA
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
               ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
#else
  for (int i = threadIdx.x; i < UNIT_BYTES / 16; i += NT)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(slot + i * 16)), "l"(src + i * 16));
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
#endif
}
template <bool PB>
__device__ __forceinline__ void ring_issue_all(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && OKC_USE_TMA
  if (threadIdx.x == 0) ring_issue<PB>(p, S, v, slot, bar);
#else
  ring_issue<PB>(p, S, v, slot, bar);
#endif
}
template <bool PB>
__device__ __forceinline__ void load_x_regs(const Params& p, const Smem& S, int j, int lane, int warp,
                                            uint4 (&x)[2 * NCH]) {
  const int g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], st = S.jS[j];
  {
    const int r = g;
    if (r < cnt) {
      const __nv_bfloat16* row;
      if (PB) row = p.inter + (size_t)(st + r) * ID;
      else row = p.x + (size_t)(S.ent[st + r] >> 3) * HD;
      const uint4* src = reinterpret_cast<const uint4*>(row + warp * (64 * NCH) + 16 * t);
#pragma unroll
      for (int c = 0; c < NCH; ++c) {
        x[2 * c] = PB ? __ldcg(src + c * 8) : __ldg(src + c * 8);
        x[2 * c + 1] = PB ? __ldcg(src + c * 8 + 1) : __ldg(src + c * 8 + 1);
      }
    } else {
#pragma unroll
      for (int c = 0; c < 2 * NCH; ++c) x[c] = make_uint4(0, 0, 0, 0);
    }
  }
}
constexpr int X1P = 512 + 8;
template <bool PB>
__device__ __forceinline__ void load_x1_smem(const Params& p, const Smem& S, int j, int lane, int warp,
                                             __nv_bfloat16* x1s) {
  const int cnt = S.jC[j], st = S.jS[j];
  for (int i = lane; i < 8 * 64; i += 32) {
    const int r = i >> 6, c = i & 63;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (8 + r < cnt) {
      const __nv_bfloat16* row = PB ? p.inter + (size_t)(st + 8 + r) * ID : p.x + (size_t)(S.ent[st + 8 + r] >> 3) * HD;
      const uint4* src = reinterpret_cast<const uint4*>(row + warp * 512) + c;
      v = PB ? __ldcg(src) : __ldg(src);
    }
    *reinterpret_cast<uint4*>(x1s + r * X1P + c * 8) = v;
  }
  __syncwarp();
}
#if SKDYN
template <bool PB>
__device__ void skinny_ring(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq,
                            __nv_bfloat16* x1base, bool cpf_ok, int cB0, int cBn, int nSall, int poolBase) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const uint32_t k16 = 16u + p.zero;
  (void)k16;
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int nU = v1 - v0;
  const int rsh = PB ? RB_B_LOG : RB_A_LOG;
  const int seq0 = seq;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
  int preB = 0;
  const bool cpf = OKC_CPF && !PB && cpf_ok;
  const int v0B = cB0, nB = cBn;
  const int pre = PB ? S.preissuedB : S.preissued;
  int snext = v0 + pre, pend = -2, jdmin = 1 << 30, jdmax = -1;
  bool exh = poolBase >= nSall;
  int* pctr = p.ctr + (PB ? 1 : 0);
  auto take = [&]() -> int {
    if (snext < v1) return snext++;
    if (exh) return -1;
    const int cl = pend >= 0 ? pend : atomicAdd(pctr, 1);
    const int v = poolBase + cl;
    if (v >= nSall) { exh = true; pend = -2; return -1; }
    pend = atomicAdd(pctr, 1);
    if (!PB) {
      const int jj = njF + (v >> rsh);
      S.dync[jj] += 1;
      jdmin = min(jdmin, jj); jdmax = max(jdmax, jj);
    }
    return v;
  };
  auto refill = [&](int sl) {
    const int v = take();
    if (v >= 0) { ring_issue<PB>(p, S, v, ring + sl * UNIT_BYTES, bars + sl); S.uslot[sl] = v; }
    else if (cpf && preB < nB) {
      ring_issue<true>(p, S, v0B + preB, ring + sl * UNIT_BYTES, bars + sl);
      S.uslot[sl] = BFLAG | (v0B + preB);
      ++preB;
    } else {
      S.uslot[sl] = -1;
    }
  };
  if (tid == 0)
    for (int i = pre; i < OKC_NS; ++i) {
      const int sl = (seq0 + i) % OKC_NS;
      if (i < nU) { ring_issue<PB>(p, S, v0 + i, ring + sl * UNIT_BYTES, bars + sl); ++snext; }
      else refill(sl);
    }
  if (nU < OKC_NS) CTA_SYNC();
  uint4 x0[2 * NCH];
  int curj = -1;
  bool two = false;
  __nv_bfloat16* x1s = x1base + warp * 8 * X1P;
  float nwc0 = 0.f, nwc1 = 0.f;
#if OKC_EPI4
  const int egg = ((tid >> 5) & 1) * 4 + ((tid & 15) >> 2);
#else
  const int egg = (tid & 31) >> 2;
#endif
  if (PB && tid < 128) {
    const int u0 = nU > 0 ? v0 : (S.uslot[seq0 % OKC_NS] & ~BFLAG);
    const int rbq = (u0 < 0 ? 0 : u0) & (rbs - 1);
    nwc0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwc1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));
  }
  int nproc = 0;
  for (int i = 0;; ++i) {
    int v;
    if (i < nU) {
      v = v0 + i;
    } else {
      v = S.uslot[(seq0 + i) % OKC_NS];
      if (v < 0 || (!PB && (v & BFLAG))) break;
      v &= ~BFLAG;
    }
    const int j = njF + (v >> rsh), rb = v & (rbs - 1);
    float nwn0 = 0.f, nwn1 = 0.f;
    int vn = -1;
    if (PB) vn = i + 1 < nU ? v + 1 : S.uslot[(seq0 + i + 1) % OKC_NS];
    if (PB && tid < 128 && vn >= 0) {
      const int rbq = (vn & ~BFLAG) & (rbs - 1);
      nwn0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwn1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));
    }
#if OKC_XPF
    if (!PB) {
      const int va = v + OKC_NS;
      if (i + OKC_NS < nU && va / rbs != v / rbs) {
        const int ja = njF + va / rbs;
        const int ga = lane >> 2, ta = lane & 3;
        if (ga < S.jC[ja]) {
          const char* row = reinterpret_cast<const char*>(p.x + (size_t)(S.ent[S.jS[ja] + ga] >> 3) * HD + warp * 512) + 256 * ta;
          asm volatile("prefetch.global.L2 [%0];\n" ::"l"(row));
          asm volatile("prefetch.global.L2 [%0];\n" ::"l"(row + 128));
        }
      }
    }
#endif
    if (j != curj) {
      curj = j;
      two = (OKC_SKT > 8) && S.jC[j] > 8;
      if (PB) {
        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }
        __syncwarp();
      }
      load_x_regs<PB>(p, S, j, lane, warp, x0);
      if (two) load_x1_smem<PB>(p, S, j, lane, warp, x1s);
    }
    const int sl = (seq0 + i) % OKC_NS;
    const uint32_t par = (uint32_t)(((seq0 + i) / OKC_NS) & 1);
#if !OKC_NOLOAD
    mbar_wait(bars + sl, par);
#else
    if (i < OKC_NS) mbar_wait(bars + sl, par);
#endif
    const unsigned char* slot = ring + sl * UNIT_BYTES;
#if OKC_NW == 16
    const uint2 sc2 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp >> 1) * 512 + lane * 16 + (warp & 1) * 8);
    const uint4 sc = make_uint4(sc2.x, sc2.y, 0u, 0u);
#else
    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
#endif
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
#if OKC_NACC == 4
    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
#endif
    const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);
#if !OKC_NOCOMPUTE
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#if OKC_PRMTSC
      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
#if OKC_SKSC2
      const uint32_t sgp = __byte_perm(swd, 0u, (c & 1) ? 0x4342u : 0x4140u) * k16 + 0x5C005C00u;
#define MULG(r) bmul2l((r), sgp)
#define MULG8(r) bmul2h((r), sgp)
#else
      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
#endif
#else
      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);
      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
#endif
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,
                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
      if (!two) {
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4(ww[st], r0, r1, r2, r3);
#if OKC_NACC == 4
          mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
#elif OKC_TWOACC
          mma_bf16((st & 1) ? acc2 : acc, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
#else
          mma_bf16(acc, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
#endif
        }
      } else {
        const uint4 c0 = *reinterpret_cast<const uint4*>(x1r + c * 64);
        const uint4 c1 = *reinterpret_cast<const uint4*>(x1r + c * 64 + 8);
        const uint32_t bb[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4(ww[st], r0, r1, r2, r3);
          const uint32_t a0 = MULG(r0), a1 = MULG8(r1), a2 = MULG(r2), a3 = MULG8(r3);
          mma_bf16(acc, a0, a1, a2, a3, b[2 * st], b[2 * st + 1]);
          mma_bf16(acc2, a0, a1, a2, a3, bb[2 * st], bb[2 * st + 1]);
        }
      }
    }
#endif
#undef MULG
#undef MULG8
#if OKC_NACC == 4
    if (!two) {
#pragma unroll
      for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
    }
#elif OKC_TWOACC
    if (!two) { acc[0] += acc2[0]; acc[1] += acc2[1]; acc[2] += acc2[2]; acc[3] += acc2[3]; }
#endif
    float* rd = &S.red[i & 1][warp][lane][0];
    *reinterpret_cast<float4*>(rd) = make_float4(acc[0], acc[1], acc[2], acc[3]);
#if OKC_SKT > 8
    if (two) *reinterpret_cast<float4*>(rd + 4) = make_float4(acc2[0], acc2[1], acc2[2], acc2[3]);
#endif
    CTA_SYNC();
    if (tid == 0) {
      if (i + OKC_NS < nU) { ring_issue<PB>(p, S, v + OKC_NS, ring + sl * UNIT_BYTES, bars + sl); ++snext; }
      else refill(sl);
    }
#if OKC_BEPI
    {
      const int hw = tid >> 5, h = hw >> 2, tt = hw & 3, gg = (tid >> 2) & 7, q = tid & 3;
      const int ln = gg * 4 + tt;
      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
      const int ntiles = two ? 2 : 1;
      for (int nt = 0; nt < ntiles; ++nt) {
        const int kk = nt * 4 + h + ((q & 2) ? 2 : 0);
        const int w0 = (q & 1) * 4;
        float v = S.red[i & 1][w0][ln][kk] + S.red[i & 1][w0 + 1][ln][kk] + S.red[i & 1][w0 + 2][ln][kk] +
                  S.red[i & 1][w0 + 3][ln][kk];
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        const float s1 = __shfl_xor_sync(0xffffffffu, v, 2);
        const float s0 = v;
        const int tk = nt * 8 + 2 * tt + h;
        if (!PB) {
          if (q == 0 && tk < cnt) {
            const float gsc = p.gsA[ce] * TWO62;
            const float gt = s0 * gsc, up = s1 * gsc;
            st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
          }
        } else {
          const float gsc = p.gsB[ce] * TWO62;
          const int n0 = rb * 16 + gg;
          const float v0f = s0 * gsc * (1.f + __bfloat162float(p.normw[n0])), v1f = s1 * gsc * (1.f + __bfloat162float(p.normw[n0 + 8]));
          float sq = v0f * v0f + v1f * v1f;
          if (q == 0 && tk < cnt) {
            st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
            st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
          }
          sq += __shfl_xor_sync(0xffffffffu, sq, 4);
          sq += __shfl_xor_sync(0xffffffffu, sq, 8);
          sq += __shfl_xor_sync(0xffffffffu, sq, 16);
          if (q == 0 && gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
        }
      }
    }
#elif OKC_EPI4
    if (tid < 128) {
      const int half = (tid >> 4) & 1;
      const int o = (tid >> 5) * 16 + (tid & 15);
      const int h = o >> 5, ln = o & 31;
      const int gg = ln >> 2, tt = ln & 3;
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int k = 0; k < NW / 2; ++k) {
        const float* q = &S.red[i & 1][half * (NW / 2) + k][ln][0];
        s0 += q[h];
        s1 += q[2 + h];
      }
      s0 += __shfl_xor_sync(0xffffffffu, s0, 16);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 16);
      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
      const int tk = 2 * tt + h;
      if (!PB) {
        if (half == 0 && tk < cnt) {
          const float gsc = p.gsA[ce] * TWO62;
          const float gt = s0 * gsc, up = s1 * gsc;
          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
        }
      } else {
        const float gsc = p.gsB[ce] * TWO62;
        const int n0 = rb * 16 + gg;
        const float v0f = s0 * gsc * nwc0, v1f = s1 * gsc * nwc1;
        float sq = v0f * v0f + v1f * v1f;
        if (half == 0 && tk < cnt) {
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        if (half == 0 && (tid & 12) == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
      }
    }
#else
    if (tid < (two ? 128 : 64)) {
      const int nt = tid >> 6, h = (tid >> 5) & 1, ln = tid & 31;
      const int gg = ln >> 2, tt = ln & 3;
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int ww = 0; ww < NW; ++ww) {
        const float* q = &S.red[i & 1][ww][ln][nt * 4];
        s0 += q[h];
        s1 += q[2 + h];
      }
      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
      const int tk = nt * 8 + 2 * tt + h;
      if (!PB) {
        if (tk < cnt) {
          const float gsc = p.gsA[ce] * TWO62;
          const float gt = s0 * gsc, up = s1 * gsc;
          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
        }
      } else {
        const float gsc = p.gsB[ce] * TWO62;
        const int n0 = rb * 16 + gg;
        const float v0f = s0 * gsc * nwc0, v1f = s1 * gsc * nwc1;
        float sq = v0f * v0f + v1f * v1f;
        if (tk < cnt) {
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 16);
        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
      }
    }
#endif
    nwc0 = nwn0; nwc1 = nwn1;
    ++nproc;
  }
  seq = seq0 + nproc;
  if (!PB) {
    __threadfence();
    CTA_SYNC();
    if (tid == 0) {
      if (nU > 0) {
        const int jf = njF + (v0 >> rsh), jl = njF + ((v1 - 1) >> rsh);
        for (int jj = jf; jj <= jl; ++jj) {
          const int a = max(v0, (jj - njF) * rbs), b = min(v1, (jj - njF + 1) * rbs);
          atomicAdd(p.doneA + jj, b - a);
        }
      }
      for (int jj = jdmin; jj <= jdmax; ++jj) {
        const int k = S.dync[jj];
        if (k) { atomicAdd(p.doneA + jj, k); S.dync[jj] = 0; }
      }
    }
  }
  if (!PB && tid == 0) S.preissuedB = preB;
  if (PB && tid == 0) S.preissuedB = 0;
  CTA_SYNC();
}
#else
template <bool PB>
__device__ void skinny_ring(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq,
                            __nv_bfloat16* x1base, bool cpf_ok, int cB0, int cBn, int nSall, int poolBase) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const uint32_t k16 = 16u + p.zero;
  (void)k16;
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int nU = v1 - v0;
  if (nU <= 0) return;
  const int seq0 = seq;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
  int preB = 0;
  const bool cpf = OKC_CPF && !PB && cpf_ok;
  const int v0B = cB0, nB = cBn;
  const int pre = PB ? S.preissuedB : S.preissued;
  for (int i = pre; i < OKC_NS; ++i) {
    const int sl = (seq0 + i) % OKC_NS;
    if (i < nU) ring_issue_all<PB>(p, S, v0 + i, ring + sl * UNIT_BYTES, bars + sl);
    else if (cpf && i - nU < nB) { ring_issue_all<true>(p, S, v0B + (i - nU), ring + sl * UNIT_BYTES, bars + sl); ++preB; }
  }
  uint4 x0[2 * NCH];
  int curj = -1;
  bool two = false;
  __nv_bfloat16* x1s = x1base + warp * 8 * X1P;
  float nwc0 = 0.f, nwc1 = 0.f;
#if OKC_EPI4
  const int egg = ((tid >> 5) & 1) * 4 + ((tid & 15) >> 2);
#else
  const int egg = (tid & 31) >> 2;
#endif
  if (PB && tid < 128) { const int rbq = v0 % rbs; nwc0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwc1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8)); }
  for (int i = 0; i < nU; ++i) {
    const int v = v0 + i;
    const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
    float nwn0 = 0.f, nwn1 = 0.f;
    if (PB && tid < 128 && i + 1 < nU) {
      const int rbq = (v + 1) % rbs;
      nwn0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwn1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));
    }
#if OKC_XPF
    if (!PB) {
      const int va = v + OKC_NS;
      if (i + OKC_NS < nU && va / rbs != v / rbs) {
        const int ja = njF + va / rbs;
        const int ga = lane >> 2, ta = lane & 3;
        if (ga < S.jC[ja]) {
          const char* row = reinterpret_cast<const char*>(p.x + (size_t)(S.ent[S.jS[ja] + ga] >> 3) * HD + warp * 512) + 256 * ta;
          asm volatile("prefetch.global.L2 [%0];\n" ::"l"(row));
          asm volatile("prefetch.global.L2 [%0];\n" ::"l"(row + 128));
        }
      }
    }
#endif
    if (j != curj) {
      curj = j;
      two = (OKC_SKT > 8) && S.jC[j] > 8;
      if (PB) {
        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }
        __syncwarp();
      }
      load_x_regs<PB>(p, S, j, lane, warp, x0);
      if (two) load_x1_smem<PB>(p, S, j, lane, warp, x1s);
    }
    const int sl = (seq0 + i) % OKC_NS;
    const uint32_t par = (uint32_t)(((seq0 + i) / OKC_NS) & 1);
#if !OKC_NOLOAD
    mbar_wait(bars + sl, par);
#else
    if (i < OKC_NS) mbar_wait(bars + sl, par);
#endif
    const unsigned char* slot = ring + sl * UNIT_BYTES;
#if OKC_NW == 16
    const uint2 sc2 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp >> 1) * 512 + lane * 16 + (warp & 1) * 8);
    const uint4 sc = make_uint4(sc2.x, sc2.y, 0u, 0u);
#else
    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
#endif
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
#if OKC_NACC == 4
    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
#endif
    const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);
#if !OKC_NOCOMPUTE
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#if OKC_PRMTSC
      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
#if OKC_SKSC2
      const uint32_t sgp = __byte_perm(swd, 0u, (c & 1) ? 0x4342u : 0x4140u) * k16 + 0x5C005C00u;
#define MULG(r) bmul2l((r), sgp)
#define MULG8(r) bmul2h((r), sgp)
#else
      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
#endif
#else
      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);
      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
#endif
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,
                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
      if (!two) {
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4(ww[st], r0, r1, r2, r3);
#if OKC_NACC == 4
          mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
#elif OKC_TWOACC
          mma_bf16((st & 1) ? acc2 : acc, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
#else
          mma_bf16(acc, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
#endif
        }
      } else {
        const uint4 c0 = *reinterpret_cast<const uint4*>(x1r + c * 64);
        const uint4 c1 = *reinterpret_cast<const uint4*>(x1r + c * 64 + 8);
        const uint32_t bb[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4(ww[st], r0, r1, r2, r3);
          const uint32_t a0 = MULG(r0), a1 = MULG8(r1), a2 = MULG(r2), a3 = MULG8(r3);
          mma_bf16(acc, a0, a1, a2, a3, b[2 * st], b[2 * st + 1]);
          mma_bf16(acc2, a0, a1, a2, a3, bb[2 * st], bb[2 * st + 1]);
        }
      }
    }
#endif
#undef MULG
#undef MULG8
#if OKC_NACC == 4
    if (!two) {
#pragma unroll
      for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
    }
#elif OKC_TWOACC
    if (!two) { acc[0] += acc2[0]; acc[1] += acc2[1]; acc[2] += acc2[2]; acc[3] += acc2[3]; }
#endif
    float* rd = &S.red[i & 1][warp][lane][0];
    *reinterpret_cast<float4*>(rd) = make_float4(acc[0], acc[1], acc[2], acc[3]);
#if OKC_SKT > 8
    if (two) *reinterpret_cast<float4*>(rd + 4) = make_float4(acc2[0], acc2[1], acc2[2], acc2[3]);
#endif
    CTA_SYNC();
#if !OKC_NOLOAD
    if (i + OKC_NS < nU) ring_issue_all<PB>(p, S, v + OKC_NS, ring + sl * UNIT_BYTES, bars + sl);
    else if (cpf && i + OKC_NS - nU < nB) {
      ring_issue_all<true>(p, S, v0B + (i + OKC_NS - nU), ring + sl * UNIT_BYTES, bars + sl);
      ++preB;
    }
#endif
#if OKC_BEPI
    {
      const int hw = tid >> 5, h = hw >> 2, tt = hw & 3, gg = (tid >> 2) & 7, q = tid & 3;
      const int ln = gg * 4 + tt;
      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
      const int ntiles = two ? 2 : 1;
      for (int nt = 0; nt < ntiles; ++nt) {
        const int kk = nt * 4 + h + ((q & 2) ? 2 : 0);
        const int w0 = (q & 1) * 4;
        float v = S.red[i & 1][w0][ln][kk] + S.red[i & 1][w0 + 1][ln][kk] + S.red[i & 1][w0 + 2][ln][kk] +
                  S.red[i & 1][w0 + 3][ln][kk];
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        const float s1 = __shfl_xor_sync(0xffffffffu, v, 2);
        const float s0 = v;
        const int tk = nt * 8 + 2 * tt + h;
        if (!PB) {
          if (q == 0 && tk < cnt) {
            const float gsc = p.gsA[ce] * TWO62;
            const float gt = s0 * gsc, up = s1 * gsc;
            st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
          }
        } else {
          const float gsc = p.gsB[ce] * TWO62;
          const int n0 = rb * 16 + gg;
          const float v0f = s0 * gsc * (1.f + __bfloat162float(p.normw[n0])), v1f = s1 * gsc * (1.f + __bfloat162float(p.normw[n0 + 8]));
          float sq = v0f * v0f + v1f * v1f;
          if (q == 0 && tk < cnt) {
            st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
            st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
          }
          sq += __shfl_xor_sync(0xffffffffu, sq, 4);
          sq += __shfl_xor_sync(0xffffffffu, sq, 8);
          sq += __shfl_xor_sync(0xffffffffu, sq, 16);
          if (q == 0 && gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
        }
      }
    }
#elif OKC_EPI4
    if (tid < 128) {
      const int half = (tid >> 4) & 1;
      const int o = (tid >> 5) * 16 + (tid & 15);
      const int h = o >> 5, ln = o & 31;
      const int gg = ln >> 2, tt = ln & 3;
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int k = 0; k < NW / 2; ++k) {
        const float* q = &S.red[i & 1][half * (NW / 2) + k][ln][0];
        s0 += q[h];
        s1 += q[2 + h];
      }
      s0 += __shfl_xor_sync(0xffffffffu, s0, 16);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 16);
      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
      const int tk = 2 * tt + h;
      if (!PB) {
        if (half == 0 && tk < cnt) {
          const float gsc = p.gsA[ce] * TWO62;
          const float gt = s0 * gsc, up = s1 * gsc;
          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
        }
      } else {
        const float gsc = p.gsB[ce] * TWO62;
        const int n0 = rb * 16 + gg;
        const float v0f = s0 * gsc * nwc0, v1f = s1 * gsc * nwc1;
        float sq = v0f * v0f + v1f * v1f;
        if (half == 0 && tk < cnt) {
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        if (half == 0 && (tid & 12) == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
      }
    }
#else
    if (tid < (two ? 128 : 64)) {
      const int nt = tid >> 6, h = (tid >> 5) & 1, ln = tid & 31;
      const int gg = ln >> 2, tt = ln & 3;
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int ww = 0; ww < NW; ++ww) {
        const float* q = &S.red[i & 1][ww][ln][nt * 4];
        s0 += q[h];
        s1 += q[2 + h];
      }
      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
      const int tk = nt * 8 + 2 * tt + h;
      if (!PB) {
        if (tk < cnt) {
          const float gsc = p.gsA[ce] * TWO62;
          const float gt = s0 * gsc, up = s1 * gsc;
          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
        }
      } else {
        const float gsc = p.gsB[ce] * TWO62;
        const int n0 = rb * 16 + gg;
        const float v0f = s0 * gsc * nwc0, v1f = s1 * gsc * nwc1;
        float sq = v0f * v0f + v1f * v1f;
        if (tk < cnt) {
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 16);
        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
      }
    }
#endif
    nwc0 = nwn0; nwc1 = nwn1;
  }
#if OKC_NOLOAD
  seq = seq0 + min(nU, OKC_NS);
#else
  seq = seq0 + nU;
#endif
  if (!PB) {
    __threadfence();
    CTA_SYNC();
    if (tid == 0) {
      const int jf = njF + v0 / rbs, jl = njF + (v1 - 1) / rbs;
      for (int jj = jf; jj <= jl; ++jj) {
        const int a = max(v0, (jj - njF) * rbs), b = min(v1, (jj - njF + 1) * rbs);
        atomicAdd(p.doneA + jj, b - a);
      }
    }
  }
  if (!PB && tid == 0) S.preissuedB = preB;
  if (PB && tid == 0) S.preissuedB = 0;
  CTA_SYNC();
}
#endif
#ifndef OKC_NSF
#define OKC_NSF 3
#endif
constexpr int NSF = OKC_NSF;
template <bool PB>
__device__ __forceinline__ void fat_issue(const Params& p, int e, int ub, int ks, unsigned char* slot, uint64_t* bar, bool nat = false) {
  const int nub = PB ? UB_B : UB_A;
  const unsigned char* src = (nat ? (PB ? p.wBn : p.wAn) : (PB ? p.wBf : p.wAf)) + (((size_t)e * nub + ub) * 16 + ks) * (size_t)UNIT_BYTES;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && OKC_USE_TMA
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                 ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
  }
#else
  for (int i = threadIdx.x; i < UNIT_BYTES / 16; i += NT)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(slot + i * 16)), "l"(src + i * 16));
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
#endif
}
__device__ __forceinline__ uint64_t wg_desc_sw128(uint32_t saddr) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}
__device__ __forceinline__ void wg_pin(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
  asm volatile("" : "+r"(a), "+r"(b), "+r"(c), "+r"(d));
}
__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) | ((uint64_t)((sbo >> 4) & 0x3FFF) << 32);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
template <int NTT> struct WG;
template <> struct WG<1> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
#endif
  }
};
template <> struct WG<2> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
#endif
  }
};
template <> struct WG<3> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
#endif
  }
};
template <> struct WG<4> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
#endif
  }
};
template <> struct WG<5> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
#endif
  }
};
template <> struct WG<6> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
#endif
  }
};
template <> struct WG<7> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
#endif
  }
};
template <> struct WG<8> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3]), "+f"(acc[7][0]), "+f"(acc[7][1]), "+f"(acc[7][2]), "+f"(acc[7][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
#endif
  }
};
template <int NTT>
__device__ __forceinline__ void fat_compute_wg(const Smem& S, const unsigned char* slot, const __nv_bfloat16* xs, int warp,
                                               int lane, float (&acc0)[FT_T / 8][4], float (&acc1)[FT_T / 8][4], uint32_t zero) {
  const int g = lane >> 2;
  const uint32_t xb = smem_u32(xs);
  uint32_t A[2][8][4];
  uint32_t keep = 0;
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const int sb = cc & 1;
    const uint4 w0 = *reinterpret_cast<const uint4*>(slot + ((warp * 4 + cc) * 32 + lane) * 16);
    const uint4 w1 = *reinterpret_cast<const uint4*>(slot + (((warp + 8) * 4 + cc) * 32 + lane) * 16);
    const uint2 sc0 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + ((warp * 4 + cc) * 8 + g) * 8);
    const uint2 sc1 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (((warp + 8) * 4 + cc) * 8 + g) * 8);
#pragma unroll
    for (int st = 0; st < 4; ++st) {
#if OKC_WGALU
      const uint32_t K92 = 0x6D806D80u;
      const uint32_t p0 = bmul2(bmul2((__byte_perm(sc0.x, sc0.y, 0x0400u | st | ((st + 4) << 8)) & 0x00FF00FFu) << 4, K92), K92);
      const uint32_t p1 = bmul2(bmul2((__byte_perm(sc1.x, sc1.y, 0x0400u | st | ((st + 4) << 8)) & 0x00FF00FFu) << 4, K92), K92);
#if OKC_FTSC2
#define FMG0(r) bmul2l((r), p0)
#define FMG80(r) bmul2h((r), p0)
#define FMG1(r) bmul2l((r), p1)
#define FMG81(r) bmul2h((r), p1)
#else
      const uint32_t sg0 = __byte_perm(p0, p0, 0x1010u), sg80 = __byte_perm(p0, p0, 0x3232u);
      const uint32_t sg1 = __byte_perm(p1, p1, 0x1010u), sg81 = __byte_perm(p1, p1, 0x3232u);
#define FMG0(r) bmul2((r), sg0)
#define FMG80(r) bmul2((r), sg80)
#define FMG1(r) bmul2((r), sg1)
#define FMG81(r) bmul2((r), sg81)
#endif
#else
      const uint32_t sg0 = S.lut[(sc0.x >> (8 * st)) & 0xff], sg80 = S.lut[(sc0.y >> (8 * st)) & 0xff];
      const uint32_t sg1 = S.lut[(sc1.x >> (8 * st)) & 0xff], sg81 = S.lut[(sc1.y >> (8 * st)) & 0xff];
#define FMG0(r) bmul2((r), sg0)
#define FMG80(r) bmul2((r), sg80)
#define FMG1(r) bmul2((r), sg1)
#define FMG81(r) bmul2((r), sg81)
#endif
      uint32_t r0, r1, r2, r3, q0, q1, q2, q3;
      dq4((&w0.x)[st], r0, r1, r2, r3);
      dq4((&w1.x)[st], q0, q1, q2, q3);
      A[sb][2 * st][0] = FMG0(r0); A[sb][2 * st][1] = FMG80(r1);
      A[sb][2 * st][2] = FMG0(r2); A[sb][2 * st][3] = FMG80(r3);
      A[sb][2 * st + 1][0] = FMG1(q0); A[sb][2 * st + 1][1] = FMG81(q1);
      A[sb][2 * st + 1][2] = FMG1(q2); A[sb][2 * st + 1][3] = FMG81(q3);
#undef FMG0
#undef FMG80
#undef FMG1
#undef FMG81
    }
    wg_fence();
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const uint64_t dk = wg_desc_sw128(xb + cc * 8192 + st * 32);
      WG<NTT>::mma(acc0, A[sb][2 * st][0], A[sb][2 * st][1], A[sb][2 * st][2], A[sb][2 * st][3], dk);
      WG<NTT>::mma(acc1, A[sb][2 * st + 1][0], A[sb][2 * st + 1][1], A[sb][2 * st + 1][2], A[sb][2 * st + 1][3], dk);
    }
    wg_commit();
    if (cc >= 1) {
      wg_wait<1>();
#pragma unroll
      for (int k = 0; k < 8; ++k) keep ^= A[sb ^ 1][k][0] ^ A[sb ^ 1][k][1] ^ A[sb ^ 1][k][2] ^ A[sb ^ 1][k][3];
    }
  }
  wg_wait<0>();
#pragma unroll
  for (int k = 0; k < 8; ++k) keep ^= A[1][k][0] ^ A[1][k][1] ^ A[1][k][2] ^ A[1][k][3];
  acc0[0][0] += __uint_as_float(keep & zero);
}
template <int NTT>
__device__ __forceinline__ void fat_compute(const Smem& S, const unsigned char* slot, const __nv_bfloat16* xs, int warp,
                                            int lane, float (&acc0)[FT_T / 8][4], float (&acc1)[FT_T / 8][4]) {
  const int g = lane >> 2, t = lane & 3;
  const uint2 sc0 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp * 32 + lane) * 8);
#if OKC_NW == 8
  const uint2 sc1 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + ((warp + 8) * 32 + lane) * 8);
#endif
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const uint4 w0 = *reinterpret_cast<const uint4*>(slot + ((warp * 4 + cc) * 32 + lane) * 16);
#if OKC_NW == 8
    const uint4 w1 = *reinterpret_cast<const uint4*>(slot + (((warp + 8) * 4 + cc) * 32 + lane) * 16);
#endif
#if OKC_PRMTSC
    const uint32_t sg0 = SCD(cc < 2 ? sc0.x : sc0.y, (cc & 1) * 2), sg80 = SCD(cc < 2 ? sc0.x : sc0.y, (cc & 1) * 2 + 1);
#if OKC_NW == 8
    const uint32_t sg1 = SCD(cc < 2 ? sc1.x : sc1.y, (cc & 1) * 2), sg81 = SCD(cc < 2 ? sc1.x : sc1.y, (cc & 1) * 2 + 1);
#endif
#else
    const int sh = (cc & 1) * 16;
    const uint32_t sw0 = (cc < 2 ? sc0.x : sc0.y) >> sh;
#if OKC_NW == 8
    const uint32_t sw1 = (cc < 2 ? sc1.x : sc1.y) >> sh;
#endif
    const uint32_t sg0 = S.lut[sw0 & 0xff], sg80 = S.lut[(sw0 >> 8) & 0xff];
#if OKC_NW == 8
    const uint32_t sg1 = S.lut[sw1 & 0xff], sg81 = S.lut[(sw1 >> 8) & 0xff];
#endif
#endif
    const __nv_bfloat16* xr = xs + g * XP_FT + cc * 64 + 16 * t;
#pragma unroll
    for (int sp = 0; sp < 2; ++sp) {
      uint32_t a0[2][4], a1[2][4];
      (void)a1;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int s2 = 2 * sp + h;
        uint32_t r0, r1, r2, r3;
        dq4((&w0.x)[s2], r0, r1, r2, r3);
        a0[h][0] = bmul2(r0, sg0); a0[h][1] = bmul2(r1, sg80); a0[h][2] = bmul2(r2, sg0); a0[h][3] = bmul2(r3, sg80);
#if OKC_NW == 8
        dq4((&w1.x)[s2], r0, r1, r2, r3);
        a1[h][0] = bmul2(r0, sg1); a1[h][1] = bmul2(r1, sg81); a1[h][2] = bmul2(r2, sg1); a1[h][3] = bmul2(r3, sg81);
#endif
      }
#pragma unroll
      for (int nt = 0; nt < NTT; ++nt) {
        const uint4 bv = *reinterpret_cast<const uint4*>(xr + nt * 8 * XP_FT + 8 * sp);
        mma_bf16(acc0[nt], a0[0][0], a0[0][1], a0[0][2], a0[0][3], bv.x, bv.y);
#if OKC_NW == 8
        mma_bf16(acc1[nt], a1[0][0], a1[0][1], a1[0][2], a1[0][3], bv.x, bv.y);
#endif
        mma_bf16(acc0[nt], a0[1][0], a0[1][1], a0[1][2], a0[1][3], bv.z, bv.w);
#if OKC_NW == 8
        mma_bf16(acc1[nt], a1[1][0], a1[1][1], a1[1][2], a1[1][3], bv.z, bv.w);
#endif
      }
    }
  }
}
template <bool PB, bool BIG>
__device__ __forceinline__ void fat_stream(const Params& p, Smem& S, __nv_bfloat16* xbuf, int nF, int ubs) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const int g = lane >> 2, t = lane & 3;
  int* ctr = p.ctr + (PB ? 1 : 0);
  unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);
  uint64_t* fb = S.bars + 5;
  __nv_bfloat16* xs0 = reinterpret_cast<__nv_bfloat16*>(ring + NSF * UNIT_BYTES);
  constexpr int NKS = HD / KS;
#if OKC_FATSTATIC
  int u = blockIdx.x;
  (void)ctr;
#else
  if (tid == 0) S.unit = atomicAdd(ctr, 1);
  CTA_SYNC();
  int u = S.unit;
  CTA_SYNC();
#endif
  if (u >= nF) return;
  constexpr int UBS = PB ? UB_B : UB_A;
  (void)ubs;
  auto job_of = [&](int uu, int& j, int& ub) { const int jq = uu / UBS; ub = uu - jq * UBS; j = S.forder[jq]; };
  auto wait_A = [&](int j) {
    if (PB) {
      if (tid == 0) { while (ld_acquire(p.doneA + j) < UB_A) __nanosleep(64); }
      CTA_SYNC();
    }
  };
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  auto is_nat = [&](int j) { return BIG && OKC_WGMIN <= 8 && ((S.jC[j] + 7) >> 3) >= OKC_WGMIN; };
#else
  auto is_nat = [&](int j) { (void)j; return false; };
#endif
  auto stage_x = [&](int j, int ks, int xsl) {
    const int cnt = S.jC[j], st = S.jS[j];
    const int ntl = (cnt + 7) >> 3;
    const int nrow = ntl * 8;
    __nv_bfloat16* xs = xs0 + xsl * (FT_T * XP_FT);
    const int per = nrow * (KS / 8);
    if (is_nat(j)) {
      unsigned char* xsb = reinterpret_cast<unsigned char*>(xs);
      for (int i = tid; i < per; i += NT) {
        const int r = i >> 5, ch = i & 31;
        const bool v = r < cnt;
        const __nv_bfloat16* src;
        if (PB) src = p.inter + (size_t)(st + (v ? r : 0)) * ID + ks * KS + ch * 8;
        else src = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + ks * KS + ch * 8;
        cp_async16(reinterpret_cast<__nv_bfloat16*>(xsb + (ch >> 3) * 8192 + r * 128 + (((ch & 7) ^ (r & 7)) << 4)), src, v);
      }
    } else {
      for (int i = tid; i < per; i += NT) {
        int r = i / (KS / 8), c = i - r * (KS / 8);
        bool v = r < cnt;
        const __nv_bfloat16* src;
        if (PB) src = p.inter + (size_t)(st + (v ? r : 0)) * ID + ks * KS + c * 8;
        else src = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + ks * KS + c * 8;
        cp_async16(xs + r * XP_FT + c * 8, src, v);
      }
    }
    cp_commit();
  };
  const __nv_bfloat16* xsrc[8];
  uint32_t xdst[8];
  uint32_t xval = 0;
  int xn = 0;
  auto prep_x = [&](int j) {
    const int cnt = S.jC[j], st = S.jS[j];
    const int per = ((cnt + 7) >> 3) * 8 * (KS / 8);
    xval = 0;
    xn = per > tid ? min(8, (per - tid + NT - 1) / NT) : 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int i = tid + k * NT;
      const int r = i >> 5, c = i & 31;
      const bool v = i < per && r < cnt;
      if (PB) xsrc[k] = p.inter + (size_t)(st + (v ? r : 0)) * ID + c * 8;
      else xsrc[k] = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + c * 8;
      xdst[k] = r * XP_FT + c * 8;
      if (v) xval |= 1u << k;
    }
  };
  auto stage_xp = [&](int ks, int xsl) {
    __nv_bfloat16* xs = xs0 + xsl * (FT_T * XP_FT);
#pragma unroll
    for (int k = 0; k < 8; ++k)
      if (k < xn) cp_async16(xs + xdst[k], xsrc[k] + ks * KS, (xval >> k) & 1u);
    cp_commit();
  };
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
  int f = S.fseq;
  int xq = 0;
  int j, ub;
  job_of(u, j, ub);
#pragma unroll
  for (int k = 0; k < NSF; ++k) fat_issue<PB>(p, S.jE[j], ub, k, ring + ((f + k) % NSF) * UNIT_BYTES, fb + (f + k) % NSF, is_nat(j));
  wait_A(j);
  if (OKC_XPRE) { prep_x(j); stage_xp(0, 0); } else stage_x(j, 0, 0);
  while (true) {
#if OKC_FATSTATIC
    const int un = u + gridDim.x;
#else
    if (tid == 0) S.unit_next = atomicAdd(ctr, 1);
    CTA_SYNC();
    const int un = S.unit_next;
#endif
    int jn = 0, ubn = 0;
    if (un < nF) job_of(un, jn, ubn);
    const int e = S.jE[j], cnt = S.jC[j], st = S.jS[j];
    const int ntile = (cnt + 7) >> 3;
    const int ntc = ntile;
    const bool nat = is_nat(j);
    const int rb0 = ub * 16 + warp, rb1 = rb0 + 8;
    float acc0[FT_T / 8][4], acc1[FT_T / 8][4];
#pragma unroll
    for (int i = 0; i < FT_T / 8; ++i)
#pragma unroll
      for (int k = 0; k < 4; ++k) { acc0[i][k] = 0.f; acc1[i][k] = 0.f; }
    for (int ks = 0; ks < NKS; ++ks) {
      if (OKC_XPRE) {
        if (ks + 1 < NKS) stage_xp(ks + 1, (xq + 1) & 1);
        else if (un < nF) { wait_A(jn); prep_x(jn); stage_xp(0, (xq + 1) & 1); }
        else cp_commit();
      } else {
        if (ks + 1 < NKS) stage_x(j, ks + 1, (xq + 1) & 1);
        else if (un < nF) { wait_A(jn); stage_x(jn, 0, (xq + 1) & 1); }
        else cp_commit();
      }
      cp_wait<1>();
      const int q = f + ks, sl = q % NSF;
      mbar_wait(fb + sl, (uint32_t)((q / NSF) & 1));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      if (nat) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
      CTA_SYNC();
      const unsigned char* slot = ring + sl * UNIT_BYTES;
      const __nv_bfloat16* xs = xs0 + (xq & 1) * (FT_T * XP_FT);
      if (nat) {
        switch (ntc) {
          case 1: fat_compute_wg<1>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 2: fat_compute_wg<2>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 3: fat_compute_wg<3>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 4: fat_compute_wg<4>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 5: fat_compute_wg<5>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 6: fat_compute_wg<6>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 7: fat_compute_wg<7>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          default: fat_compute_wg<8>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
        }
      } else {
        switch (ntc) {
          case 1: fat_compute<1>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 2: fat_compute<2>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 3: fat_compute<3>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 4: fat_compute<4>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 5: fat_compute<5>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 6: fat_compute<6>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 7: fat_compute<7>(S, slot, xs, warp, lane, acc0, acc1); break;
          default: fat_compute<8>(S, slot, xs, warp, lane, acc0, acc1); break;
        }
      }
      CTA_SYNC();
      ++xq;
      const int kn = ks + NSF;
      if (kn < NKS) fat_issue<PB>(p, e, ub, kn, ring + sl * UNIT_BYTES, fb + sl, nat);
      else if (un < nF) fat_issue<PB>(p, S.jE[jn], ubn, kn - NKS, ring + sl * UNIT_BYTES, fb + sl, is_nat(jn));
    }
    const float gsc = (PB ? p.gsB[e] : p.gsA[e]) * TWO62;
    if (!PB) {
#pragma unroll
      for (int nt = 0; nt < FT_T / 8; ++nt)
        if (nt < ntile) {
          epi_A(p, st, cnt, nt * 8 + 2 * t, rb0 * 8 + g, gsc, acc0[nt]);
#if OKC_NW == 8
          epi_A(p, st, cnt, nt * 8 + 2 * t, rb1 * 8 + g, gsc, acc1[nt]);
#endif
        }
      __threadfence();
      CTA_SYNC();
      if (tid == 0) atomicAdd(p.doneA + j, 1);
    } else {
#pragma unroll
      for (int nt = 0; nt < FT_T / 8; ++nt)
        if (nt < ntile) {
          float sq0[2], sq1[2];
          epi_B(p, st, cnt, nt * 8 + 2 * t, rb0 * 16 + g, gsc, acc0[nt], sq0);
#if OKC_NW == 8
          epi_B(p, st, cnt, nt * 8 + 2 * t, rb1 * 16 + g, gsc, acc1[nt], sq1);
          sq0[0] += sq1[0]; sq0[1] += sq1[1];
#else
          (void)sq1;
#endif
          ss_reduce_add(p, st, cnt, nt * 8 + 2 * t, sq0, g);
        }
    }
    f += NKS;
    if (un >= nF) break;
    u = un; j = jn; ub = ubn;
  }
  cp_wait<0>();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
  if (tid == 0) S.fseq = f;
  CTA_SYNC();
}
template <bool PB>
__device__ __noinline__ void fat_stream_ni(const Params& p, Smem& S, __nv_bfloat16* xbuf, int nF, int ubs) {
  fat_stream<PB, false>(p, S, xbuf, nF, ubs);
}
__device__ void early_issue(const Params& p, Smem& S) {
#if FAST1_ON || OKC_WGS
  return;
#endif
  if (OKC_FATSTATIC && S.njF > 0) {
    if (threadIdx.x == 0) S.preissued = 0;
    return;
  }
  const int nS = S.njS * RB_A - dyn_pool(S.njS * RB_A, gridDim.x);
  const float rG = __fdividef(1.f, (float)gridDim.x);
  const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);
  unsigned char* ring = reinterpret_cast<unsigned char*>(S.xbuf_ptr);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && OKC_USE_TMA
  const int n = min(OKC_EARLYN, v1 - v0);
  if (threadIdx.x == NT - 32) {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    for (int i = 0; i < n; ++i) { ring_issue<false>(p, S, v0 + i, ring + i * UNIT_BYTES, S.bars + i); S.uslot[i] = v0 + i; }
    S.preissued = n > 0 ? n : 0;
  }
#else
  const int n = min(OKC_NS, v1 - v0);
  for (int i = 0; i < n; ++i) ring_issue_all<false>(p, S, v0 + i, ring + i * UNIT_BYTES, S.bars + i);
  if (threadIdx.x == 0) S.preissued = n > 0 ? n : 0;
#endif
}
#if OKC_WS
#ifndef OKC_WSBL
#define OKC_WSBL 0
#endif
#ifndef OKC_WSBLK
#define OKC_WSBLK 1
#endif
static_assert(!OKC_WS || !OKC_WSBL || OKC_WSBLK <= OKC_WSNR, "OKC_WSBLK must not exceed OKC_WSNR");
#ifndef OKC_WSB
#define OKC_WSB 0
#endif
#ifndef OKC_WSRF
#define OKC_WSRF 0
#endif
__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring);
template <bool PB>
__device__ void skinny_ring_ws(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const uint32_t k16 = 16u + p.zero;
  (void)k16;
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int nU = v1 - v0;
  const int seq0 = seq;
  uint4 x0[2 * NCH];
  int curj = -1;
#if OKC_WSB && OKC_WSBL
  float lgs = 0.f;
  uint32_t lnw0 = 0u, lnw1 = 0u;
#endif
  for (int i = 0; i < nU; ++i) {
    const int v = v0 + i;
    const int j = njF + v / rbs;
#if OKC_WSB && OKC_WSBL == 2
    if (PB && warp < OKC_WSBLK && i == nU - 1 - warp) {
      const int rbl = v - (v / RB_B) * RB_B, n0l = rbl * 16 + (lane >> 2);
      lgs = __ldg(p.gsB + S.jE[j]); lnw0 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l);
      lnw1 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l + 8);
    }
#endif
    if (j != curj) {
      curj = j;
      if (PB) {
        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }
        __syncwarp();
      }
      load_x_regs<PB>(p, S, j, lane, warp, x0);
    }
    const int q = seq0 + i;
    const int sl = q % OKC_NS;
#if OKC_NOLOAD
    if (q < OKC_NS)
#endif
    mbar_wait(bars + sl, (uint32_t)((q / OKC_NS) & 1));
    const unsigned char* slot = ring + sl * UNIT_BYTES;
#if OKC_NW == 16
    const uint2 sc2 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp >> 1) * 512 + lane * 16 + (warp & 1) * 8);
    const uint4 sc = make_uint4(sc2.x, sc2.y, 0u, 0u);
#else
    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
#endif
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
#if OKC_NACC == 4
    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
#endif
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#if OKC_PRMTSC
      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
#else
      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);
#if OKC_XNOLUT
      const uint32_t sg = 0x3F803F80u ^ (sw & 1), sg8 = 0x3F803F80u ^ (sw & 2);
#else
      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];
#endif
#endif
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,
                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        uint32_t r0, r1, r2, r3;
#if OKC_XNODQ
        r0 = ww[st]; r1 = ww[st] >> 1; r2 = ww[st] >> 2; r3 = ww[st] >> 3;
#else
        dq4(ww[st], r0, r1, r2, r3);
#endif
#if OKC_XNOMMA
        float* aa = (st & 1) ? acc2 : acc;
        aa[0] += __uint_as_float(bmul2(r0, sg) ^ b[2 * st]); aa[1] += __uint_as_float(bmul2(r1, sg8) ^ b[2 * st + 1]);
        aa[2] += __uint_as_float(bmul2(r2, sg)); aa[3] += __uint_as_float(bmul2(r3, sg8));
#elif OKC_NACC == 4
        mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg), bmul2(r3, sg8), b[2 * st], b[2 * st + 1]);
#else
        mma_bf16((st & 1) ? acc2 : acc, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg), bmul2(r3, sg8), b[2 * st], b[2 * st + 1]);
#endif
      }
    }
#if OKC_NACC == 4 && !OKC_XNOMMA
#pragma unroll
    for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
#else
    acc[0] += acc2[0]; acc[1] += acc2[1]; acc[2] += acc2[2]; acc[3] += acc2[3];
#endif
#if OKC_WSB
    const int bb = q % NRB;
    mbar_wait(S.wsre + bb, (uint32_t)(((q / NRB) & 1) ^ 1));
    *reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    CTA_SYNC();
    if (tid == 0) {
      const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);
      if (q + OKC_NS < N) ws_issue(p, S, q + OKC_NS, nA, S.wsr[0], S.wsr[2], ring);
      if (!(OKC_WSBL && PB && i >= nU - OKC_WSBLK)) mbar_arrive1(S.wsrf + bb);
    }
#else
    __syncwarp();
    if (lane == 0) mbar_arrive1(S.wse + sl);
#if OKC_WSRF
    if (warp == 0 && lane == 0) {
      const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);
      if (q + OKC_NS < N) { mbar_wait(S.wse + sl, (uint32_t)((q / OKC_NS) & 1)); ws_issue(p, S, q + OKC_NS, nA, S.wsr[0], S.wsr[2], ring); }
    }
#endif
    const int bb = q % NRB;
    mbar_wait(S.wsre + bb, (uint32_t)(((q / NRB) & 1) ^ 1));
    *reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    __syncwarp();
    if (lane == 0) mbar_arrive1(S.wsrf + bb);
#endif
  }
#if OKC_WSB && OKC_WSBL
  if (PB && warp < OKC_WSBLK && warp < nU) {
    const int ul = nU - 1 - warp;
    const int q = seq0 + ul, bb = q % NRB;
    const int v = v0 + ul, j = njF + v / RB_B, rb = v - (v / RB_B) * RB_B;
    const int gg = lane >> 2, tt = lane & 3;
    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);
      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;
    }
    const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
    const int n0 = rb * 16 + gg;
#if OKC_WSBL == 2
    const float gsc = lgs * TWO62;
    const float nw0 = 1.f + __uint_as_float(lnw0 << 16), nw1 = 1.f + __uint_as_float(lnw1 << 16);
#else
    (void)lgs; (void)lnw0; (void)lnw1;
    const float gsc = p.gsB[ce] * TWO62;
    const float nw0 = 1.f + __bfloat162float(p.normw[n0]), nw1 = 1.f + __bfloat162float(p.normw[n0 + 8]);
#endif
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = 2 * tt + h;
      const float v0f = (h ? sm.y : sm.x) * gsc * nw0, v1f = (h ? sm.w : sm.z) * gsc * nw1;
      float sq = v0f * v0f + v1f * v1f;
      if (tk < cnt) {
        st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
        st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
      }
      sq += __shfl_xor_sync(0xffffffffu, sq, 4);
      sq += __shfl_xor_sync(0xffffffffu, sq, 8);
      sq += __shfl_xor_sync(0xffffffffu, sq, 16);
      if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
    }
  }
#endif
  seq = seq0 + nU;
}
__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring) {
  const int sl = q % OKC_NS;
  if (q < nA) ring_issue<false>(p, S, a0 + q, ring + sl * UNIT_BYTES, S.bars + sl);
  else ring_issue<true>(p, S, b0 + (q - nA), ring + sl * UNIT_BYTES, S.bars + sl);
}
__device__ void ws_helper(const Params& p, Smem& S, unsigned char* ring) {
  const int lane = threadIdx.x & 31;
  WS_JOIN();
  const int a0 = S.wsr[0], a1 = S.wsr[1], b0 = S.wsr[2], b1 = S.wsr[3];
  const int nA = a1 - a0, N = nA + (b1 - b0);
  const int njF = S.njF;
  if (lane == 0)
    for (int q = S.preissued; q < OKC_NS && q < N; ++q) ws_issue(p, S, q, nA, a0, b0, ring);
  const int gg = lane >> 2, tt = lane & 3;
  float rs_my = 1.f;
  bool rs_have = false;
  const int Nh = (OKC_WSB && OKC_WSBL) ? N - min(OKC_WSBLK, b1 - b0) : N;
  for (int q = 0; q < Nh; ++q) {
#if !OKC_NOLOAD
    if (!OKC_WSRF && !OKC_WSB && lane == 0 && q + OKC_NS < N) {
      mbar_wait(S.wse + q % OKC_NS, (uint32_t)((q / OKC_NS) & 1));
      ws_issue(p, S, q + OKC_NS, nA, a0, b0, ring);
    }
#endif
    const bool PB = q >= nA;
    const int v = PB ? b0 + (q - nA) : a0 + q;
    const int rbs = PB ? RB_B : RB_A;
    const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
    const int bb = q % NRB;
    mbar_wait(S.wsrf + bb, (uint32_t)((q / NRB) & 1));
    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);
      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;
    }
    __syncwarp();
    if (lane == 0) mbar_arrive1(S.wsre + bb);
    const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
    if (!PB) {
      const float gsc = p.gsA[ce] * TWO62;
      float rsh[2] = {1.f, 1.f};
      if (p.pnss) {
        if (!rs_have) {
          float ssum = 0.f;
          for (int i = 0; i < 4; ++i) ssum += __ldcg(p.pnss + (lane & 7) * 16 + (lane >> 3) * 4 + i);
          ssum += __shfl_xor_sync(0xffffffffu, ssum, 8);
          ssum += __shfl_xor_sync(0xffffffffu, ssum, 16);
          rs_my = rsqrtf(ssum * (1.f / 4096.f) + 1e-5f);
          rs_have = true;
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int tq = 2 * tt + h;
          const int tkn = tq < cnt ? (S.ent[st + tq] >> 3) : 0;
          rsh[h] = __shfl_sync(0xffffffffu, rs_my, tkn & 7);
        }
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tk = 2 * tt + h;
        if (tk < cnt) {
          const float gt = (h ? sm.y : sm.x) * gsc * rsh[h], up = (h ? sm.w : sm.z) * gsc * rsh[h];
          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
        }
      }
      if (q == nA - 1) {
        __threadfence();
        __syncwarp();
        if (lane == 0) {
          const int jf = njF + a0 / RB_A, jl = njF + (a1 - 1) / RB_A;
          for (int jj = jf; jj <= jl; ++jj) {
            const int a = max(a0, (jj - njF) * RB_A), b = min(a1, (jj - njF + 1) * RB_A);
            atomicAdd(p.doneA + jj, b - a);
          }
        }
      }
    } else {
      const float gsc = p.gsB[ce] * TWO62;
      const int n0 = rb * 16 + gg;
      const float nw0 = 1.f + __bfloat162float(p.normw[n0]), nw1 = 1.f + __bfloat162float(p.normw[n0 + 8]);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tk = 2 * tt + h;
        const float v0f = (h ? sm.y : sm.x) * gsc * nw0, v1f = (h ? sm.w : sm.z) * gsc * nw1;
        float sq = v0f * v0f + v1f * v1f;
        if (tk < cnt) {
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 16);
        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
      }
    }
  }
  __threadfence();
  WS_JOIN();
}
#endif
template <bool BIG, bool PB>
__device__ __forceinline__ void skinny_split(int nS, int nF, int G, int c, int& v0, int& v1) {
  const float rG = __fdividef(1.f, (float)G);
  const int q = muldiv_g(nF, 1, G, rG), r = nF - q * G;
  auto fcost = [](long long k) -> long long {
    const int fc = BIG ? (PB ? OKC_FCOSTBB : OKC_FCOSTB) : (PB ? OKC_FCOSTSB : OKC_FCOST);
    return k > 0 ? (long long)fc * k : 0;
  };
  const long long T = (long long)nS + (long long)r * fcost(q + 1) + (long long)(G - r) * fcost(q);
  long long wA = T - (long long)G * fcost(q + 1); if (wA < 0) wA = 0;
  long long wB = T - (long long)G * fcost(q); if (wB < 0) wB = 0;
  auto W = [&](int cc) -> long long { return cc <= r ? (long long)cc * wA : (long long)r * wA + (long long)(cc - r) * wB; };
  const long long WG = W(G);
  if (nF > 0 && WG > 0) {
    const float sc = __fdividef((float)nS, (float)WG);
    auto split = [&](int x) -> int {
      if (x >= G) return nS;
      const int v = __float2int_rz((float)W(x) * sc);
      return v < nS ? v : nS;
    };
    v0 = split(c); v1 = split(c + 1);
  } else {
    v0 = muldiv_g(nS, c, G, rG); v1 = muldiv_g(nS, c + 1, G, rG);
  }
}
#if OKC_WGS
#ifndef OKC_WGSNX
#define OKC_WGSNX 3
#endif
constexpr int WGS_NS = 3;
constexpr int WGS_NX = OKC_WGSNX;
constexpr int WGS_NT = FT_T / 8;
constexpr int WGS_PIECE = 9216;
constexpr int WGS_XS = WGS_NT * 4096;
constexpr int BW_F = 0, BW_E = 3, BX_F = 6, BX_E = 6 + WGS_NX;
static_assert(BX_E + WGS_NX <= 24, "WGS barriers");
constexpr int WGS_SLOTS = 160;
constexpr int WGS_FIXW = WGS_NT * 512;
constexpr size_t WGS_FIXF = (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW + 2 * WGS_SLOTS * 4 + 136 * 16;
__device__ __forceinline__ float* wgs_fix(const Params& p, int pb) {
  return p.ybuf + (size_t)EMAX * HD + (size_t)pb * WGS_SLOTS * 4 * WGS_FIXW;
}
__device__ __forceinline__ int* wgs_cnt(const Params& p, int pb) {
  return reinterpret_cast<int*>(p.ybuf + (size_t)EMAX * HD + (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW) + pb * WGS_SLOTS * 4;
}
#ifndef OKC_WGSA
#define OKC_WGSA 112, 135, 140, 158, 173, 185, 200, 207
#endif
#ifndef OKC_WGSB
#define OKC_WGSB 100, 105, 117, 126, 137, 151, 164, 185
#endif
constexpr unsigned long long wgs_pack8(const int (&c)[8]) {
  unsigned long long r = 0;
  for (int i = 0; i < 8; ++i) r |= (unsigned long long)(c[i] & 255) << (8 * i);
  return r;
}
constexpr int WGS_CA[8] = {OKC_WGSA};
constexpr int WGS_CB[8] = {OKC_WGSB};
constexpr unsigned long long WGS_PA = wgs_pack8(WGS_CA), WGS_PB = wgs_pack8(WGS_CB);
static_assert(WGS_CA[0] > 0 && WGS_CA[7] < 256 && WGS_CB[0] > 0 && WGS_CB[7] < 256, "WGS cost tables: 1..255");
__device__ __forceinline__ int wgs_cost(int pb, int cnt) {
  return (int)(((pb ? WGS_PB : WGS_PA) >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);
}
#ifndef OKC_WGSPROF
#define OKC_WGSPROF 0
#endif
#ifndef OKC_WGSREORD
#define OKC_WGSREORD 1
#endif
#ifndef OKC_GATHB
#define OKC_GATHB 8
#endif
#ifndef OKC_WGSPR
#define OKC_WGSPR 1
#endif
#ifndef OKC_WGSDFIN
#define OKC_WGSDFIN 2
#endif
#ifndef OKC_WGSFCI
#define OKC_WGSFCI 3
#endif
#ifndef OKC_WGSGS
#define OKC_WGSGS 2
#endif
#ifndef OKC_WGSFIT
#define OKC_WGSFIT 0
#endif
#ifndef OKC_WGSDBG
#define OKC_WGSDBG 0
#endif
__device__ __forceinline__ void wgs_wait(uint64_t* bar, uint32_t parity, int tag) {
#if OKC_WGSDBG
  uint32_t ok = 0;
  for (long long it = 0; it < (1ll << 22); ++it) {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(smem_u32(bar)), "r"(parity) : "memory");
    if (ok) return;
  }
  printf("WGS hang: block %d thread %d tag %d parity %u\n", (int)blockIdx.x, (int)threadIdx.x, tag, parity);
  __trap();
#else
  (void)tag;
  mbar_wait(bar, parity);
#endif
}
template <int NTT> struct WGSMMA;
template <> struct WGSMMA<1> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
};
template <> struct WGSMMA<2> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
};
template <> struct WGSMMA<3> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
};
template <> struct WGSMMA<4> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
};
template <> struct WGSMMA<5> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
};
template <> struct WGSMMA<6> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
};
template <> struct WGSMMA<7> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
};
template <> struct WGSMMA<8> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
};
__device__ __forceinline__ int wgs_split(int pb, int g0, int g1) {
  const int ue = ((g1 - 1) >> 4) << 4;
  return (OKC_WGSREORD && pb == 0 && (g1 & 15) != 0 && ue > g0) ? ue : g0;
}
__device__ void wgs_ranges(const Params& p, Smem& S);
__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
  WS_JOIN();
  if ((threadIdx.x & 31) != 0) return;
  int ws = 0, n = 0;
  uint32_t wph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
    const int ubl = pb ? 4 : 5;
    const unsigned char* base = pb ? p.wBs : p.wAs;
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == g1) gs = g0;
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
      if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);
      uint64_t* bar = S.bars + BW_F + ws;
      const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)UNIT_BYTES;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                   ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
      if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
    }
  }
}
constexpr int WGS_XROWS = EMAX + 8 * JMAX;
__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {
#if OKC_WGSPR
  asm volatile("bar.sync 7, %0;\n" ::"n"(NT + 32) : "memory");
  if ((threadIdx.x & 31) == 0) wgs_ranges(p, S);
  __syncwarp();
#endif
  WS_JOIN();
  if ((threadIdx.x & 31) != 0) return;
  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;
  int xs = 0, n = 0;
  uint32_t xph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
    const int ubl = pb ? 4 : 5;
    const __nv_bfloat16* xsrc = pb ? p.xB : p.xA;
    int curj = -1, npad = 8;
    const __nv_bfloat16* jb = xsrc;
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == g1) gs = g0;
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl;
      if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);
      if (j != curj) {
        curj = j;
        npad = ((S.jC[j] + 7) >> 3) << 3;
        jb = xsrc + (size_t)S.jrow[j] * HD;
        if (!pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.xready + j) < npad) __nanosleep(32); }
      }
      if (pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.doneAs + j * 16 + st) < 8) __nanosleep(32); }
      uint64_t* bar = S.bars + BX_F + xs;
      const uint32_t bytes = (uint32_t)npad * 512u;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                   ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");
      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
    }
  }
}
__device__ void wgs_gather(const Params& p, Smem& S) {
  const int tid = threadIdx.x, nj = S.njF + S.njS;
  const int R = S.jrow[nj];
  const float rG = __fdividef(1.f, (float)gridDim.x);
  const int q0 = muldiv_g(R, blockIdx.x, gridDim.x, rG), q1 = muldiv_g(R, blockIdx.x + 1, gridDim.x, rG);
  int j = 0;
#if OKC_GATHB
  static_assert(NT * 8 == HD, "one 16 B chunk per thread per row");
  constexpr int GB = OKC_GATHB;
  for (int qb = q0; qb < q1; qb += GB) {
    uint4 v[GB];
    uint4* d[GB];
#pragma unroll
    for (int k = 0; k < GB; ++k) {
      const int q = qb + k;
      d[k] = nullptr;
      if (q < q1) {
        while (S.jrow[j + 1] <= q) ++j;
        const int r = q - S.jrow[j], cnt = S.jC[j];
        if (r < cnt) {
          const int ntt = (cnt + 7) >> 3;
          d[k] = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD) + ((((tid >> 5) * ntt + (r >> 3)) * 32 + (tid & 31)) * 8 + (r & 7));
          v[k] = __ldg(reinterpret_cast<const uint4*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD) + tid);
        }
      }
    }
#pragma unroll
    for (int k = 0; k < GB; ++k)
      if (d[k]) *d[k] = v[k];
  }
#else
  for (int q = q0; q < q1; ++q) {
    while (S.jrow[j + 1] <= q) ++j;
    const int r = q - S.jrow[j], cnt = S.jC[j];
    if (r < cnt) {
      const int ntt = (cnt + 7) >> 3;
      const uint4* src = reinterpret_cast<const uint4*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD);
      uint4* dst = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD);
      for (int kc = tid; kc < HD / 8; kc += NT) {
        const uint4 v = __ldg(src + kc);
        dst[(((kc >> 5) * ntt + (r >> 3)) * 32 + (kc & 31)) * 8 + (r & 7)] = v;
      }
    }
  }
#endif
  CTA_SYNC();
  if (tid == 0) {
    int jj = 0;
    for (int q = q0; q < q1;) {
      while (S.jrow[jj + 1] <= q) ++jj;
      const int e = min(q1, S.jrow[jj + 1]);
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.xready + jj), "r"(e - q) : "memory");
      q = e;
    }
  }
}
struct WgsPend { int kind, u, slot, nst; };
template <bool PB>
__device__ __forceinline__ void wgs_epi_tile(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], jst = S.jS[j], e = S.jE[j];
  if (!PB) {
    const int col = r16 * 8 + g, ntt = (cnt + 7) >> 3;
    const float gsc = p.gsA[e] * TWO62;
    __nv_bfloat16* xb = p.xB + (size_t)S.jrow[j] * HD + (col & 7);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = nt * 8 + 2 * t + h;
      if (tk < cnt) {
        const float gt = d4[h] * gsc, up = d4[2 + h] * gsc;
        const float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;
        st_keep_bf16(xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),
                     __float2bfloat16(probe_q(v)));
      }
    }
  } else {
#if OKC_WGSFINSS
    const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * t;
    const float gsc = p.gsB[e] * TWO62;
    const float w0 = (1.f + __bfloat162float(__ldg(p.normw + n0))) * gsc, w1 = (1.f + __bfloat162float(__ldg(p.normw + n0 + 8))) * gsc;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = tok0 + h;
      if (tk < cnt) {
        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0), d4[h] * w0);
        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0 + 8), d4[2 + h] * w1);
      }
    }
#else
    float sq[2];
    epi_B(p, jst, cnt, nt * 8 + 2 * t, r16 * 16 + g, p.gsB[e] * TWO62, d4, sq);
    ss_reduce_add(p, jst, cnt, nt * 8 + 2 * t, sq, g);
#endif
  }
}
template <bool PB>
__device__ __forceinline__ void wgs_flush(const Params& p, Smem& S, WgsPend& pd) {
  if (pd.kind == 0) return;
  const int tid = threadIdx.x, warp = WARP_IDX(tid), wg = warp >> 2, wp = warp & 3, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  const int j = pd.u >> UBL, ub = pd.u & ((1 << UBL) - 1);
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
  if (pd.kind == 1) {
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");
    pd.kind = 0;
    return;
  }
  int* fc = wgs_cnt(p, PB) + pd.slot * 4 + wg;
  constexpr bool DF = (OKC_WGSDFIN >> (PB ? 1 : 0)) & 1;
  if constexpr (DF) {
  if (pd.kind == 2) {
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(fc), "r"(pd.nst) : "memory");
    pd.kind = 0;
    return;
  }
  if (wt == 0) { while (ld_acquire(fc) < 16 - pd.nst) __nanosleep(32); }
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
  pd.kind = 0;
  } else {
  if (wt == 0) {
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(fc), "r"(pd.nst) : "memory");
    S.wglast[wg] = old + pd.nst == 16;
  }
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
  const bool last = S.wglast[wg];
  pd.kind = 0;
  if (!last) return;
  }
  asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
  float* fb = wgs_fix(p, PB) + (size_t)(pd.slot * 4 + wg) * WGS_FIXW + wt * 4;
  const int ntt = (S.jC[j] + 7) >> 3, r16 = ub * 16 + wg * 4 + wp;
  for (int nt0 = 0; nt0 < ntt; nt0 += 2) {
    float4 v[2];
#pragma unroll
    for (int k = 0; k < 2; ++k)
      if (nt0 + k < ntt) v[k] = __ldcg(reinterpret_cast<const float4*>(fb + (nt0 + k) * 512));
#pragma unroll
    for (int k = 0; k < 2; ++k)
      if (nt0 + k < ntt) {
        *reinterpret_cast<float4*>(fb + (nt0 + k) * 512) = make_float4(0.f, 0.f, 0.f, 0.f);
        const float d4[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
        wgs_epi_tile<PB>(p, S, j, r16, nt0 + k, d4);
      }
  }
  if (wt == 0) *fc = 0;
  if (!PB) {
    asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");
  }
}
template <bool PB, int NTT>
__device__ __forceinline__ void wgs_seg(const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot,
                                        int& seq, WgsPend& pd) {
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = WARP_IDX(tid);
  const int wg = warp >> 2, wp = warp & 3, g = lane >> 2, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  const uint32_t k16c = 16u + p.zero;
  const uint32_t xring_s = smem_u32(ring + WGS_NS * UNIT_BYTES);
  float d[WGS_NT][4];
  constexpr int GS = OKC_WGSGS;
  uint32_t af[2][GS][4];
  int prev = -1;
#if OKC_WGSDESC0
  const uint64_t xd0 = wg_desc(xring_s, 128, 4096);
  const unsigned char* pc0 = ring + wg * WGS_PIECE;
#endif
  auto stage = [&](auto first) {
    constexpr bool FIRST = decltype(first)::value;
    const int ws = seq % WGS_NS, xs = seq % WGS_NX;
    wgs_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u, 3000000 + seq);
#if OKC_WGSDESC0
    const unsigned char* pc = pc0 + ws * UNIT_BYTES;
#else
    const unsigned char* pc = ring + ws * UNIT_BYTES + wg * WGS_PIECE;
#endif
    wgs_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u, 4000000 + seq);
#if OKC_WGSDESC0
    const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (WGS_XS >> 4));
#else
    const uint64_t xd = wg_desc(xring_s + xs * WGS_XS, 128, 4096);
#endif
    uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);
    uint2 scn = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 8 + g) * 8);
#pragma unroll
    for (int lg = 0; lg < 4; ++lg) {
      const uint4 cwg = cwn;
      const uint2 scg = scn;
      if (lg < 3) {
        cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);
        scn = *reinterpret_cast<const uint2*>(pc + 8192 + (((lg + 1) * 4 + wp) * 8 + g) * 8);
      } else if (lane == 0) {
        mbar_arrive1(S.bars + BW_E + ws);
      }
#pragma unroll
      for (int h = 0; h < 4 / GS; ++h) {
        const int ci = lg * (4 / GS) + h;
#pragma unroll
        for (int jj = 0; jj < GS; ++jj) {
          const int js = h * GS + jj;
          const uint32_t q = js == 0 ? cwg.x : js == 1 ? cwg.y : js == 2 ? cwg.z : cwg.w;
          uint32_t r0, r1, r2, r3;
          dq4(q, r0, r1, r2, r3);
#if OKC_WGSSC2
          const uint32_t sw = js < 2 ? scg.x : scg.y, sb = (uint32_t)(js & 1) * 2u;
          const uint32_t sgp = __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16c + 0x5C005C00u;
          af[ci & 1][jj][0] = bmul2l(r0, sgp); af[ci & 1][jj][1] = bmul2h(r1, sgp);
          af[ci & 1][jj][2] = bmul2l(r2, sgp); af[ci & 1][jj][3] = bmul2h(r3, sgp);
#else
          const uint32_t sg = SCDK(scg.x, js, k16c), s8 = SCDK(scg.y, js, k16c);
          af[ci & 1][jj][0] = bmul2(r0, sg); af[ci & 1][jj][1] = bmul2(r1, s8);
          af[ci & 1][jj][2] = bmul2(r2, sg); af[ci & 1][jj][3] = bmul2(r3, s8);
#endif
        }
        wg_fence();
#pragma unroll
        for (int jj = 0; jj < GS; ++jj) {
          if (FIRST && ci == 0 && jj == 0)
            WGSMMA<NTT>::mma0(d, af[0][0][0], af[0][0][1], af[0][0][2], af[0][0][3], xd);
          else
            WGSMMA<NTT>::mma(d, af[ci & 1][jj][0], af[ci & 1][jj][1], af[ci & 1][jj][2], af[ci & 1][jj][3],
                             xd + (uint64_t)((lg * 4 + h * GS + jj) * 16));
        }
        wg_commit();
        wg_wait<1>();
        if (ci == 0) {
          if (prev >= 0) {
            if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
            prev = -1;
          }
        }
        if (FIRST && ci == OKC_WGSFCI && pd.kind) wgs_flush<PB>(p, S, pd);
      }
    }
    prev = xs;
    ++seq;
  };
  stage(std::true_type{});
#pragma unroll 1
  for (int st = s0 + 1; st < s1; ++st) stage(std::false_type{});
  wg_wait<0>();
  if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
  if (OKC_WGSX & 8) { if (d[0][0] == 1234.5f) S.wglast[0] = 7; return; }
  if (slot >= 0) {
    float* fb = wgs_fix(p, PB) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt)
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(fb + nt * 512), "f"(d[nt][0]), "f"(d[nt][1]),
                   "f"(d[nt][2]), "f"(d[nt][3]) : "memory");
    pd = WgsPend{(((OKC_WGSDFIN >> (PB ? 1 : 0)) & 1) && (PB ? s0 == 0 : s1 == 16)) ? 3 : 2, u, slot, s1 - s0};
    return;
  }
  const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
#pragma unroll
  for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);
  if (!PB) pd = WgsPend{1, u, -1, 0};
}
template <bool PB>
__device__ __forceinline__ void wgs_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq) {
  constexpr int UBL = PB ? 4 : 5;
  WgsPend pd{0, 0, 0, 0};
#pragma unroll 1
  for (int gs = wgs_split(PB, g0, g1), ge = g1;;) {
    if (gs >= ge) {
      const int a0 = S.wgr[2 * PB], a1 = S.wgr[2 * PB + 1], sp = wgs_split(PB, a0, a1);
      if (ge == a1 && sp > a0) { gs = a0; ge = sp; } else break;
    }
    const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (ge - gs));
    const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : wgs_cta_of(S, PB, u << 4, gridDim.x));
    const int ntt = (S.jC[u >> UBL] + 7) >> 3;
    switch (ntt) {
      case 1: wgs_seg<PB, 1>(p, S, ring, u, s0, s1, slot, seq, pd); break;
#if OKC_FT_T > 8
      case 2: wgs_seg<PB, 2>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 3: wgs_seg<PB, 3>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 4: wgs_seg<PB, 4>(p, S, ring, u, s0, s1, slot, seq, pd); break;
#endif
#if OKC_FT_T > 32
      case 5: wgs_seg<PB, 5>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 6: wgs_seg<PB, 6>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 7: wgs_seg<PB, 7>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      default: wgs_seg<PB, 8>(p, S, ring, u, s0, s1, slot, seq, pd); break;
#endif
    }
    gs += s1 - s0;
  }
  wgs_flush<PB>(p, S, pd);
}
__device__ __forceinline__ void wgs_prefix(Smem& S, int nj) {
  uint32_t acc = 0, accB = 0;
  for (int j = 0; j < nj; ++j) {
    S.wcp[j] = (int)acc; S.wcpB[j] = (int)accB;
    acc += (uint32_t)wgs_cost(0, S.jC[j]) << 9;
    accB += (uint32_t)wgs_cost(1, S.jC[j]) << 8;
  }
  S.wcp[nj] = (int)acc; S.wcpB[nj] = (int)accB;
  S.wtot = acc; S.wtotB = accB;
}
__device__ __forceinline__ int wgs_stage_at(const Smem& S, int nj, int pb, uint32_t x) {
  const int* pre = pb ? S.wcpB : S.wcp;
  int lo = 0, hi = nj;
  while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if ((uint32_t)pre[mid] <= x) lo = mid; else hi = mid; }
  const uint32_t cs = (uint32_t)wgs_cost(pb, S.jC[lo]);
  return (lo << (9 - pb)) + (int)((x - (uint32_t)pre[lo]) / cs);
}
__device__ __forceinline__ void wgs_range(const Smem& S, int nj, int pb, int c, int G, int& g0, int& g1) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  g0 = wgs_stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G);
  g1 = c == G - 1 ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, tot * (uint32_t)(c + 1) / (uint32_t)G);
}
__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S) {
  const int nj = S.njF + S.njS;
  wgs_prefix(S, nj);
  wgs_range(S, nj, 0, blockIdx.x, gridDim.x, S.wgr[0], S.wgr[1]);
  wgs_range(S, nj, 1, blockIdx.x, gridDim.x, S.wgr[2], S.wgr[3]);
#if OKC_DEBUG && OKC_WGSFIT
  if (p.dbg) {
    for (int pb = 0; pb < 2; ++pb) {
      unsigned long long pk = 0;
      for (int gs = S.wgr[2 * pb]; gs < S.wgr[2 * pb + 1]; ++gs) {
        const int nt = (S.jC[gs >> (9 - pb)] + 7) >> 3;
        pk += 1ull << (8 * (nt - 1));
      }
      p.dbg[blockIdx.x * 8 + 6 + pb] = pk;
    }
  }
#endif
}
__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  const int j = s >> (9 - pb);
  const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] + (uint32_t)((s & ((1 << (9 - pb)) - 1)) + 1) * (uint32_t)wgs_cost(pb, S.jC[j]);
  int c = (int)(((xe - 1) * (unsigned long long)G) / tot);
  if (c > G - 1) c = G - 1;
  while (c + 1 < G && tot * (uint32_t)(c + 1) / (uint32_t)G < xe) ++c;
  while (c > 0 && tot * (uint32_t)c / (uint32_t)G >= xe) --c;
  return c;
}
#endif
template <bool PB, bool BIG>
__device__ __forceinline__ void run_phase(const Params& p, Smem& S, __nv_bfloat16* xbuf) {
  const int njF = S.njF, njS = S.njS;
  const int ubs = PB ? UB_B : UB_A, rbs = PB ? RB_B : RB_A;
  const int nS = njS * rbs, nF = njF * ubs;
#if OKC_FATSTATIC
#if OKC_TINY
  if (nF > 0) __trap();
#else
  if (nF > 0) { if (BIG) fat_stream<PB, true>(p, S, xbuf, nF, ubs); else fat_stream_ni<PB>(p, S, xbuf, nF, ubs); }
#endif
  const int G = gridDim.x, c = blockIdx.x;
  int v0, v1;
  const int nSs = nS - dyn_pool(nS, G);
  skinny_split<BIG, PB>(nSs, nF, G, c, v0, v1);
  int cB0 = 0, cBn = 0;
  bool cpf = false;
  if (!PB) {
    const int nFB = njF * UB_B;
    if (c >= nFB) {
      int b1;
      skinny_split<BIG, true>(njS * RB_B - dyn_pool(njS * RB_B, G), nFB, G, c, cB0, b1);
      cBn = b1 - cB0;
      cpf = OKC_CPFF || njF == 0;
    }
  }
#if OKC_WS
  (void)cpf; (void)cBn;
  skinny_ring_ws<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq);
#else
  skinny_ring<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq,
                  reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<unsigned char*>(xbuf) + OKC_NS * UNIT_BYTES), cpf, cB0, cBn, nS, nSs);
#endif
#else
  const int v0 = (int)((long long)nS * blockIdx.x / gridDim.x), v1 = (int)((long long)nS * (blockIdx.x + 1) / gridDim.x);
  skinny_ring<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq,
                  reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<unsigned char*>(xbuf) + OKC_NS * UNIT_BYTES), false, 0, 0, nS, nS);
#if OKC_TINY
  if (nF > 0) __trap();
#else
  if (nF > 0) { if (BIG) fat_stream<PB, true>(p, S, xbuf, nF, ubs); else fat_stream_ni<PB>(p, S, xbuf, nF, ubs); }
#endif
#endif
}
__device__ __forceinline__ float* ss_cur() {
#if OKC_WGS
  unsigned long long v;
  asm volatile("ld.volatile.shared.u64 %0, [%1];\n" : "=l"(v) : "r"(smem_u32(&reinterpret_cast<const Smem*>(smem_raw)->ssp)));
  return reinterpret_cast<float*>(v);
#else
  return reinterpret_cast<const Smem*>(smem_raw)->ssp;
#endif
}
template <bool BIG>
__global__ void __launch_bounds__(NTL, 1) moe_fused(Params p) {
  Smem& S = *reinterpret_cast<Smem*>(smem_raw);
  __nv_bfloat16* xbuf = reinterpret_cast<__nv_bfloat16*>(smem_raw + ((sizeof(Smem) + 127) / 128) * 128);
  const int tid = threadIdx.x;
  DBG(0);
#if !OKC_EARLYW
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
#if OKC_WS
  if (tid >= NT) { ws_helper(p, S, reinterpret_cast<unsigned char*>(xbuf)); return; }
#endif
#if OKC_WGS
  if (tid >= NT) {
    if (tid < NT + 32) wgs_wproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    else wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    return;
  }
#endif
#if FAST1_ON
  if (tid >= NT - 32) {
    const int ln = tid & 31;
#if OKC_SPLIT
    S.fcnt[ln] = 0;
    __syncwarp();
    for (int i0 = 0; i0 < p.M * 8; i0 += 32) {
      const int i = i0 + ln;
      int e = -1;
      if (i < p.M * 8) { e = __ldg(p.topk_ids + i) - p.lo; if (e < 0 || e >= p.nloc) e = -1; }
      const unsigned peers = __match_any_sync(0xffffffffu, e);
      if (e >= 0 && ln == __ffs(peers) - 1) atomicAdd(&S.fcnt[e], __popc(peers));
    }
    __syncwarp();
    int jincl = (S.fcnt[ln] + SK_T - 1) / SK_T;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(0xffffffffu, jincl, d); if (ln >= d) jincl += v; }
    const int njob = __shfl_sync(0xffffffffu, jincl, 31);
    const int nS1 = njob * RB_A - dyn_pool(njob * RB_A, gridDim.x);
    const float rG1 = __fdividef(1.f, (float)gridDim.x);
    const int v01 = muldiv_g(nS1, blockIdx.x, gridDim.x, rG1), v11 = muldiv_g(nS1, blockIdx.x + 1, gridDim.x, rG1);
    const int n1 = min(OKC_FAST1, v11 - v01);
    int fex[OKC_FAST1 > 0 ? OKC_FAST1 : 1];
#pragma unroll
    for (int i = 0; i < OKC_FAST1; ++i) {
      const int jj = (v01 + i) >> RB_A_LOG;
      fex[i] = i < n1 ? __ffs(__ballot_sync(0xffffffffu, jincl > jj)) - 1 : 0;
    }
#elif OKC_F1EARLY
    uint32_t m = 0;
    const int E8 = p.M * 8;
    const int ev0 = ln < E8 ? __ldg(p.topk_ids + ln) : 0, ev1 = ln + 32 < E8 ? __ldg(p.topk_ids + ln + 32) : 0;
    if (ln == 0) {
      for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
#if OKC_WS
      for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, NW);
      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, OKC_WSB ? 1 : NW); mbar_init(S.wsre + k, 1); }
#endif
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    if (ln < E8) { const int e = ev0 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }
    if (ln + 32 < E8) { const int e = ev1 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }
    for (int i = ln + 64; i < E8; i += 32) {
      const int e = __ldg(p.topk_ids + i) - p.lo;
      if (e >= 0 && e < p.nloc) m |= 1u << e;
    }
    m = __reduce_or_sync(0xffffffffu, m);
#else
    uint32_t m = 0;
    for (int i = ln; i < p.M * 8; i += 32) {
      const int e = __ldg(p.topk_ids + i) - p.lo;
      if (e >= 0 && e < p.nloc) m |= 1u << e;
    }
    m = __reduce_or_sync(0xffffffffu, m);
#endif
    if (ln == 0) {
#if OKC_SPLIT || !OKC_F1EARLY
      for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
#if OKC_WS
      for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, NW);
      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, OKC_WSB ? 1 : NW); mbar_init(S.wsre + k, 1); }
#endif
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
#if OKC_SPLIT
      const int v0 = v01, n = n1;
#else
      const int nS = __popc(m) * RB_A - dyn_pool(__popc(m) * RB_A, gridDim.x);
      const float rG = __fdividef(1.f, (float)gridDim.x);
      const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);
      const int n = min(OKC_FAST1, v1 - v0);
#endif
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#if OKC_SPLIT
#pragma unroll
      for (int i = 0; i < OKC_FAST1; ++i) {
        if (i >= n) break;
        const int v = v0 + i;
        const int e = fex[i];
#else
      for (int i = 0; i < n; ++i) {
        const int v = v0 + i;
        const int e = (int)__fns(m, 0, (v >> RB_A_LOG) + 1);
#endif
        const unsigned char* src = p.wAu + ((size_t)e * RB_A + (v & (RB_A - 1))) * (size_t)UNIT_BYTES;
        unsigned char* slot = reinterpret_cast<unsigned char*>(xbuf) + i * UNIT_BYTES;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(S.bars + i)), "r"(UNIT_BYTES) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                     ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(S.bars + i)) L2H_ARG : "memory");
      }
      S.preissued = n > 0 ? n : 0;
    }
  }
#endif
#if OKC_XPF2 && !OKC_EARLYW
  for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
#endif
  for (int i = tid; i < (OKC_PRMTSC ? 0 : 256); i += NT) {
    const int sgn = i >> 7, ex = (i >> 3) & 15, mt = i & 7;
    uint32_t b;
    if (ex == 15 && mt == 7) {
      b = 0xFFFFu;
    } else {
      float v = ex == 0 ? (float)mt * 0x1p-9f : (1.f + (float)mt * 0.125f) * __int_as_float((ex - 7 + 127) << 23);
      v *= 0x1p64f;
      b = __float_as_uint(sgn ? -v : v) >> 16;
    }
    S.lut[i] = b | (b << 16);
  }
  if (tid == 0) {
#if !FAST1_ON
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && OKC_USE_TMA
#if OKC_WGS
    for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);
#else
    for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
#endif
#else
    for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, NT);
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
    S.preissued = 0;
#endif
    S.seq = 0;
    S.fseq = 0;
    S.preissuedB = 0;
    S.xbuf_ptr = xbuf;
    const int gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);
    S.gen = gen;
    S.ssp = (gen & 1) ? p.ss1 : p.ss;
  }
#if SKDYN
  for (int i = tid; i < JMAX; i += NT) S.dync[i] = 0;
#endif
  route(p, S);
#if OKC_WGS && OKC_WGSPR
  __threadfence_block();
  asm volatile("bar.arrive 7, %0;\n" ::"n"(NT + 32) : "memory");
#endif
  DBG(1);
  {
    float* other = (S.gen & 1) ? p.ss : p.ss1;
    for (int i = blockIdx.x * NT + tid; i < EMAX; i += gridDim.x * NT) other[i] = 0.f;
    if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((S.gen + 1) & 1)] = 0;
  }
#if OKC_WS
  if (tid == 0) {
    const int G = gridDim.x, c = blockIdx.x;
    const float rG = __fdividef(1.f, (float)G);
    const int nA = S.njS * RB_A, nB = S.njS * RB_B;
    S.wsr[0] = muldiv_g(nA, c, G, rG); S.wsr[1] = muldiv_g(nA, c + 1, G, rG);
    S.wsr[2] = muldiv_g(nB, c, G, rG); S.wsr[3] = muldiv_g(nB, c + 1, G, rG);
  }
  WS_JOIN();
#endif
#if OKC_WGS
  if (tid < 32) {
    const int nj = S.njF + S.njS;
    int carry = 0;
    for (int j0 = 0; j0 < nj; j0 += 32) {
      const int j = j0 + tid;
      const int v = j < nj ? (((S.jC[j] + 7) >> 3) << 3) : 0;
      int incl = v;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) { const int t = __shfl_up_sync(0xffffffffu, incl, d); if (tid >= d) incl += t; }
      if (j < nj) S.jrow[j] = carry + incl - v;
      carry += __shfl_sync(0xffffffffu, incl, 31);
    }
    if (tid == 0) S.jrow[nj] = carry;
  }
  CTA_SYNC();
  EARLYW_WAIT();
  wgs_gather(p, S);
#if !OKC_WGSFIT
  DBG(7);
#endif
#if !OKC_WGSPR
  if (tid == 0) wgs_ranges(p, S);
#endif
  WS_JOIN();
#if !OKC_WGSFIT
  DBG(6);
#endif
  {
    unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);
    int seq = 0;
    wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq);
    DBG(2);
    wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq);
    DBG(3);
  }
#else
  EARLYW_WAIT();
  run_phase<false, BIG>(p, S, xbuf);
  DBG(2);
  run_phase<true, BIG>(p, S, xbuf);
  DBG(3);
#endif
#if OKC_WS
  WS_JOIN();
#endif
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#if OKC_FINPF && OKC_FINCOL && !OKC_WGS
  constexpr int FSEGP = HD / (NT * 4);
  const int itp = blockIdx.x;
  const bool hasp = itp < p.M * FSEGP;
  const int tkp = hasp ? itp / FSEGP : 0;
  int qvp[8];
  float wvp[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    qvp[s] = hasp ? (int)S.pos[tkp * 8 + s] : -1;
    wvp[s] = (qvp[s] >= 0) ? __ldg(p.topk_w + tkp * 8 + s) : 0.f;
  }
#endif
  CTA_SYNC();
  if (tid == 0) {
    int* bc = p.ctr + 4 + (S.gen & 1);
    __threadfence();
    const int old = atomicAdd(bc, 1);
    if (old == (int)gridDim.x - 1) atomicAdd(p.ctr + 3, 1);
    while (ld_acquire(bc) < (int)gridDim.x) __nanosleep(64);
  }
  CTA_SYNC();
  DBG(4);
  {
    const int G = gridDim.x, i0 = blockIdx.x * NT + tid;
    if (i0 < 2) p.ctr[i0] = 0;
    for (int i = i0; i < JMAX; i += G * NT) p.doneA[i] = 0;
    if (p.pnss && blockIdx.x == 0 && tid < 128) p.pnss[tid] = 0.f;
#if OKC_WGS
    for (int i = i0; i < JMAX; i += G * NT) p.xready[i] = 0;
    for (int i = i0; i < JMAX * 16; i += G * NT) p.doneAs[i] = 0;
#endif
  }
#if OKC_WGS && OKC_WGSFINSS
  {
    static_assert(HD == NT * 8, "8 columns per thread");
    float* red = reinterpret_cast<float*>(xbuf);
    const int lane = tid & 31, warp = WARP_IDX(tid);
    for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {
      int qv[8];
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) qv[sl] = S.pos[tk * 8 + sl];
      float ps[8];
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) {
        ps[sl] = 0.f;
        if (qv[sl] >= 0) {
          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
          const float4 a = __ldcg(src), b = __ldcg(src + 1);
          ps[sl] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
        }
      }
#pragma unroll
      for (int sl = 0; sl < 8; ++sl)
        if (qv[sl] >= 0) {
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) ps[sl] += __shfl_xor_sync(0xffffffffu, ps[sl], o);
        }
      if (lane == 0) {
#pragma unroll
        for (int sl = 0; sl < 8; ++sl) red[warp * 8 + sl] = ps[sl];
      }
      CTA_SYNC();
      if (tid < 8) {
        float tsum = 0.f;
        for (int w = 0; w < NW; ++w) tsum += red[w * 8 + tid];
        red[NW * 8 + tid] = tsum;
      }
      CTA_SYNC();
      float acc[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
      for (int sl = 0; sl < 8; ++sl)
        if (qv[sl] >= 0) {
          const float r = p.topk_w[tk * 8 + sl] * rsqrtf(red[NW * 8 + sl] * (1.f / HD) + 1e-8f);
          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
          const float4 a = __ldcg(src), b = __ldcg(src + 1);
          acc[0] += r * a.x; acc[1] += r * a.y; acc[2] += r * a.z; acc[3] += r * a.w;
          acc[4] += r * b.x; acc[5] += r * b.y; acc[6] += r * b.z; acc[7] += r * b.w;
        }
      uint4 o;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
        ow[i] = *reinterpret_cast<uint32_t*>(&v);
      }
      *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;
      CTA_SYNC();
    }
  }
#elif OKC_FINCOL
  constexpr int FSEG = HD / (NT * 4);
  int it0 = blockIdx.x;
#if OKC_FINPF
  if (hasp) {
    const int col = (itp % FSEG) * (NT * 4) + tid * 4;
    float ssv[8];
    float4 yv[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      ssv[s] = qvp[s] >= 0 ? __ldcg(ss_cur() + qvp[s]) : 0.f;
      yv[s] = qvp[s] >= 0 ? __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)qvp[s] * HD + col)) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      if (qvp[s] >= 0) {
        const float r = wvp[s] * rsqrtf(ssv[s] * (1.f / HD) + 1e-8f);
        acc.x += r * yv[s].x; acc.y += r * yv[s].y; acc.z += r * yv[s].z; acc.w += r * yv[s].w;
      }
    }
    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);
    uint2 o;
    o.x = *reinterpret_cast<uint32_t*>(&o0);
    o.y = *reinterpret_cast<uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(p.out + (size_t)tkp * HD + col) = o;
  }
  it0 += gridDim.x;
#endif
  for (int it = it0; it < p.M * FSEG; it += gridDim.x) {
    const int tk = it / FSEG, col = (it % FSEG) * (NT * 4) + tid * 4;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int q = S.pos[tk * 8 + s];
      if (q >= 0) {
        const float r = p.topk_w[tk * 8 + s] * rsqrtf(__ldcg(ss_cur() + q) * (1.f / HD) + 1e-8f);
        const float4 v = __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HD + col));
        acc.x += r * v.x; acc.y += r * v.y; acc.z += r * v.z; acc.w += r * v.w;
      }
    }
    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);
    uint2 o;
    o.x = *reinterpret_cast<uint32_t*>(&o0);
    o.y = *reinterpret_cast<uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(p.out + (size_t)tk * HD + col) = o;
  }
#else
  for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {
    float acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int q = S.pos[tk * 8 + s];
      if (q >= 0) {
        const float r = p.topk_w[tk * 8 + s] * rsqrtf(__ldcg(ss_cur() + q) * (1.f / HD) + 1e-8f);
        const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HD) + tid * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float4 v = __ldcg(src + i);
          acc[4 * i] += r * v.x; acc[4 * i + 1] += r * v.y; acc[4 * i + 2] += r * v.z; acc[4 * i + 3] += r * v.w;
        }
      }
    }
    uint4 o[2];
    uint32_t* ow = reinterpret_cast<uint32_t*>(o);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
      ow[i] = *reinterpret_cast<uint32_t*>(&v);
    }
    uint4* dst = reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 16);
    dst[0] = o[0]; dst[1] = o[1];
  }
#endif
  DBG(5);
}
}
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
static size_t okc_smem_bytes() {
  size_t base = ((sizeof(okc::Smem) + 127) / 128) * 128;
#if OKC_WGS
  return base + (size_t)okc::WGS_NS * okc::UNIT_BYTES + (size_t)okc::WGS_NX * okc::WGS_XS;
#endif
  size_t xa = (size_t)OKC_NS * okc::UNIT_BYTES + (OKC_SKT > 8 ? (size_t)okc::NW * 8 * okc::X1P * 2 : 0);
  size_t xb = (size_t)okc::NSF * okc::UNIT_BYTES + 2 * (size_t)okc::FT_T * okc::XP_FT * 2;
  return base + (xa > xb ? xa : xb);
}
static int g_okc_pdl = 0;
void okc_set_pdl(int64_t on) { g_okc_pdl = on ? 1 : 0; }
void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid) {
  okc::Params p;
  p.wA = (const uint4*)w[0].data_ptr(); p.sA = (const uint4*)w[1].data_ptr(); p.gsA = (const float*)w[2].data_ptr();
  p.wB = (const uint4*)w[3].data_ptr(); p.sB = (const uint4*)w[4].data_ptr(); p.gsB = (const float*)w[5].data_ptr();
  p.lut = (const uint32_t*)w[6].data_ptr(); p.normw = (const __nv_bfloat16*)w[7].data_ptr();
  p.wAf = (const unsigned char*)w[8].data_ptr(); p.wBf = (const unsigned char*)w[9].data_ptr();
  p.wAu = (const unsigned char*)w[10].data_ptr(); p.wBu = (const unsigned char*)w[11].data_ptr();
  if (w.size() > 13) { p.wAn = (const unsigned char*)w[12].data_ptr(); p.wBn = (const unsigned char*)w[13].data_ptr(); }
  else { p.wAn = p.wAf; p.wBn = p.wBf; }
#if OKC_WGS
  TORCH_CHECK(w.size() > 13, "OKC_WGS needs the WGS weight copies (w[12], w[13])");
  TORCH_CHECK((size_t)scratch[1].numel() >= (size_t)okc::EMAX + (size_t)okc::EMAX * okc::HD + okc::WGS_FIXF,
              "OKC_WGS needs the stream-K fixup area after ybuf (scratch[1])");
  p.wAs = (const unsigned char*)w[12].data_ptr(); p.wBs = (const unsigned char*)w[13].data_ptr();
#else
  p.wAs = nullptr; p.wBs = nullptr;
#endif
  p.zero = 0;
  p.x = (const __nv_bfloat16*)x.data_ptr(); p.topk_ids = (const int*)ids.data_ptr(); p.topk_w = (const float*)tw.data_ptr();
  p.M = (int)x.size(0); p.lo = (int)lo; p.nloc = (int)nloc;
#if OKC_WGS && OKC_RLOAD
  TORCH_CHECK(((uintptr_t)ids.data_ptr() & 15) == 0 && ids.is_contiguous(), "topk_ids must be 16 B aligned and contiguous");
#endif
  int* ib = (int*)scratch[0].data_ptr();
  p.ctr = ib; p.doneA = ib + 8;
  p.ss = (float*)scratch[1].data_ptr();
  TORCH_CHECK(scratch[0].numel() >= 8 + 1024 + okc::EMAX, "scratch[0] needs the second ss copy");
  p.ss1 = reinterpret_cast<float*>(ib + 8 + 1024);
  p.ybuf = p.ss + okc::EMAX;
  p.inter = (__nv_bfloat16*)scratch[2].data_ptr();
  p.pnss = scratch.size() > 3 ? (float*)scratch[3].data_ptr() : nullptr;
#if OKC_WGS
  TORCH_CHECK((size_t)scratch[2].numel() >= ((size_t)okc::EMAX + 2 * (size_t)okc::WGS_XROWS) * okc::HD,
              "OKC_WGS needs xA / xB after inter (scratch[2])");
  p.xA = p.inter + (size_t)okc::EMAX * okc::HD;
  p.xB = p.xA + (size_t)okc::WGS_XROWS * okc::HD;
  p.xready = ib + 8 + 512;
  p.doneAs = reinterpret_cast<int*>(p.ybuf + (size_t)okc::EMAX * okc::HD + (size_t)2 * okc::WGS_SLOTS * 4 * okc::WGS_FIXW) + 2 * okc::WGS_SLOTS * 4;
#else
  p.xA = p.xB = nullptr;
  p.xready = nullptr;
  p.doneAs = nullptr;
#endif
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.dbg = scratch.size() > 3 ? (unsigned long long*)scratch[3].data_ptr() : nullptr;
  static bool attr = false;
  size_t sm = okc_smem_bytes();
  if (!attr) {
    cudaError_t e0 = cudaFuncSetAttribute(okc::moe_fused<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    cudaError_t e1 = cudaFuncSetAttribute(okc::moe_fused<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
#if OKC_LAUNCHCHK
    TORCH_CHECK(e0 == cudaSuccess && e1 == cudaSuccess, "smem attribute ", (int)sm, ": ", cudaGetErrorString(e0 != cudaSuccess ? e0 : e1));
#else
    (void)e0; (void)e1;
#endif
    attr = true;
  }
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  if (g_okc_pdl) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)grid);
    cfg.blockDim = dim3(okc::NTL);
    cfg.dynamicSmemBytes = sm;
    cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    if (p.M >= OKC_BIGM) cudaLaunchKernelEx(&cfg, okc::moe_fused<true>, p);
    else cudaLaunchKernelEx(&cfg, okc::moe_fused<false>, p);
    return;
  }
  if (p.M >= OKC_BIGM) okc::moe_fused<true><<<(int)grid, okc::NTL, sm, st>>>(p);
  else okc::moe_fused<false><<<(int)grid, okc::NTL, sm, st>>>(p);
#if OKC_LAUNCHCHK
  {
    cudaError_t e = cudaGetLastError();
    TORCH_CHECK(e == cudaSuccess, "launch (smem ", (int)sm, ", threads ", okc::NTL, "): ", cudaGetErrorString(e));
    e = cudaStreamSynchronize(st);
    TORCH_CHECK(e == cudaSuccess, "kernel (smem ", (int)sm, ", threads ", okc::NTL, "): ", cudaGetErrorString(e));
  }
#endif
}
'''
vm_CPP_SRC = r'''
#include <torch/extension.h>
void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid);
void okc_set_pdl(int64_t on);
'''
vm_PDL = False
vm_PRMT_SCALES = True
def vm_scales_prmt_exact(*sfs):
    for sf in sfs:
        b = sf.contiguous().view(torch.uint8)
        if bool(((b < 0x08) | (b > 0x7E)).any()):
            return False
    return True
vm_EXTS = {}
vm_MAIN_DEFINES = ("-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1")
vm_TINY_DEFINES = ("-DOKC_NW=8", "-DOKC_TINY=1", "-DOKC_EPI4=0", "-DOKC_FAST1=2", "-DOKC_L2H=0", "-DOKC_NACC=4", "-DOKC_UWARP=0", "-DOKC_WS=1", "-DOKC_WSB=1", "-DOKC_WSBL=2", "-DOKC_WSBLK=2", "-DOKC_FINPF=1")
vm_TINY_MAX_M = 4
vm_TINY2_DEFINES = ('-DOKC_NW=8', '-DOKC_TINY=1', '-DOKC_CPF=0', '-DOKC_EPI4=0', '-DOKC_FAST1=2', '-DOKC_NACC=4', '-DOKC_UWARP=0', '-DOKC_WS=1', '-DOKC_WSB=1', '-DOKC_WSBL=2', '-DOKC_WSBLK=1', '-DOKC_FINPF=1')
vm_TINY2_MAX_M = 8
vm_MID_DEFINES = ('-DOKC_NW=8', '-DOKC_TINY=1', '-DOKC_SPLIT=1', '-DOKC_CPF=0', '-DOKC_EPI4=0', '-DOKC_FAST1=2', '-DOKC_NACC=4', '-DOKC_UWARP=0', '-DOKC_WS=1', '-DOKC_WSB=1', '-DOKC_WSBL=2', '-DOKC_WSBLK=2', '-DOKC_FINPF=1')
vm_MID_MAX_M = 16
vm_ALT_SRCS = {}
vm_MAIN_NS = 3
def vm_ext(defines=None):
    defines = tuple(vm_MAIN_DEFINES if defines is None else defines)
    if vm_DQ7 and "-DOKC_DQ7=1" not in defines:
        defines = defines + ("-DOKC_DQ7=1",)
    if defines not in vm_EXTS:
        src = vm_CUDA_SRC
        defs = [d for d in defines if not d.startswith("@")]
        if torch.cuda.get_device_capability()[0] < 9:
            defs = [d for d in defs if not d.startswith("-DOKC_NS=") and not d.startswith("-DOKC_NSF=")]
        for d in defines:
            if d.startswith("@"):
                src = vm_ALT_SRCS[d[1:]]
        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}{minor}" + ("a" if major == 9 else "")
        tag = (lambda t: t if len(t) <= 90 else t[:50] + "_" + __import__("hashlib").md5(t.encode()).hexdigest()[:16])("_".join(d.replace("=", "").replace("-D", "").replace("@", "src").replace(",", "c").replace(" ", "").lower() for d in defines) or "main")
        vm_EXTS[defines] = load_inline(
            name=f"okc_moe_w4a16_v216x_{tag}_sm{arch}",
            cpp_sources=vm_CPP_SRC,
            cuda_sources=src,
            functions=["okc_run", "okc_set_pdl"],
            extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", "-lineinfo",
                               *([] if any(d.startswith("-DOKC_NS=") for d in defs) else [f"-DOKC_NS={vm_MAIN_NS if major >= 9 else 1}"]),
                               f"-DOKC_FNST={4 if major >= 9 else 3}",
                               *([] if any(d.startswith("-DOKC_NSF=") for d in defs) else [f"-DOKC_NSF={3 if major >= 9 else 1}"]), *defs],
            verbose=False,
        )
        vm_EXTS[defines].okc_set_pdl(1 if vm_PDL else 0)
    return vm_EXTS[defines]
vm_REG_HJ = [(0, 0), (1, 0), (0, 2), (1, 2)]
vm_DQ7 = True
def vm_stored_pos():
    pos = {}
    for R in range(4):
        for up in range(2):
            outb = {0: 6 + 16 * up, 1: 7 + 16 * up, 2: 8 + 16 * up, 3: 15 + 16 * up}
            for b, o in outb.items():
                if vm_DQ7:
                    d = (0, 28, 22, 18 if b == 2 else 26)[R]
                elif R == 0:
                    d = 0
                elif R == 1:
                    d = 6
                elif R == 2:
                    d = 10
                else:
                    d = 4 if b == 0 else 28
                pos[(R, up, b)] = (o + d) % 32
    assert sorted(pos.values()) == list(range(32))
    return pos
vm_POS = vm_stored_pos()
def vm_pack_codes(codes, rows):
    """codes uint8 [R0, K/2] (one expert), rows: LongTensor row order (R). Returns int32 words
    laid out [rb][w][c][g][t][s] (uint4 per lane per chunk)."""
    c = codes.index_select(0, rows)
    R = c.shape[0]
    nib = torch.stack((c & 0xF, c >> 4), -1).reshape(R, -1)
    nb = R // 16
    n = nib.view(nb, 2, 8, 8, 8, 4, 4, 4)
    n = n.permute(0, 3, 4, 2, 5, 6, 1, 7).to(torch.int64)
    word = torch.zeros(n.shape[:-2], dtype=torch.int64, device=codes.device)
    for Rg, (h, j0) in enumerate(vm_REG_HJ):
        for up in range(2):
            code = n[..., h, j0 + up]
            for b in range(4):
                word |= ((code >> b) & 1) << vm_POS[(Rg, up, b)]
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.contiguous().view(-1)
def vm_pack_scales(sf, rows):
    """sf fp8 [R0, K/16] -> bytes [rb][w][g][t][c][h]."""
    s = sf.view(torch.uint8).index_select(0, rows)
    R = s.shape[0]
    nb = R // 16
    s = s.view(nb, 2, 8, 8, 8, 4)
    s = s.permute(0, 3, 2, 5, 4, 1)
    return s.contiguous().view(-1)
def vm_fat_order(codes, scales):
    """Packed per-expert codes (int32 [rb][w][c][lane][4]) and scales (uint8 [rb][w][lane][c][h]) -> fat order:
    [ub (256-row unit)][ks (16 k-stages of 256)][32 KB codes [rb16][cc][lane][16 B] + 4 KB scales [rb16][lane][cc][h]]."""
    nub = codes.numel() // (16 * 8 * 8 * 32 * 4)
    c = codes.view(nub, 16, 8, 2, 4, 32, 4).permute(0, 2, 3, 1, 4, 5, 6).contiguous()
    c = c.view(torch.uint8).view(nub, 16, 32768)
    s = scales.view(nub, 16, 8, 32, 2, 4, 2).permute(0, 2, 4, 1, 3, 5, 6).contiguous().view(nub, 16, 4096)
    return torch.cat([c, s], dim=2).contiguous().view(-1)
def vm_unit_order(codes, scales):
    """Per 16-row block: its 32 KB of codes followed by its 4 KB of scales (one TMA copy per skinny unit)."""
    nblk = codes.numel() // (8 * 8 * 32 * 4)
    c = codes.contiguous().view(torch.uint8).view(nblk, 32768)
    s = scales.contiguous().view(nblk, 4096)
    return torch.cat([c, s], dim=1).contiguous().view(-1)
def vm_pack_codes_nat(codes, rows):
    """Like vm_pack_codes but with the natural mma k order inside each 16-k step (for the wgmma fat path):
    word (rb, w, c, g, t, s) holds k = 64c + 16s + 8q + 2t + e of rows g (h=0) / g+8 (h=1)."""
    c = codes.index_select(0, rows)
    R = c.shape[0]
    nib = torch.stack((c & 0xF, c >> 4), -1).reshape(R, -1)
    nb = R // 16
    n = nib.view(nb, 2, 8, 8, 8, 4, 2, 4, 2)
    n = n.permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(torch.int64)
    word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)
    for Rg, (h, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        for up in range(2):
            code = n[..., h, q, up]
            for b in range(4):
                word |= ((code >> b) & 1) << vm_POS[(Rg, up, b)]
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.contiguous().view(-1)
def vm_wgs_copy(codes, sf, rows):
    """WGS copy (RS-wgmma tiny band, moe -DOKC_WGS=1): [256-row unit][stage (16)][warpgroup q (4)][9216 B]. Warpgroup q
    owns rows 64q..64q+63 of the unit; stage st holds k16 steps st*16 + (0..15): codes [grp (4)][warp (4)][lane (32)]
    [4 words] (word (grp, j) = k16 step st*16 + grp*4 + j, natural mma k order), then scales [grp][warp][g][j][h] (the kernel's OKC_WGSSC2 layout)."""
    wn = vm_pack_codes_nat(codes, rows)
    R = rows.numel()
    nb, nub = R // 16, R // 256
    w = wn.view(nb, 8, 8, 8, 4, 4)
    w = w.permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)
    w = w.view(nub, 4, 4, 16, 4, 4, 32)
    w = w.permute(0, 3, 1, 4, 2, 6, 5).contiguous()
    cb = w.view(torch.uint8).view(nub, 16, 4, 8192)
    s = sf.view(torch.uint8).index_select(0, rows)
    s = s.view(nub, 4, 4, 2, 8, 16, 4, 4)
    s = s.permute(0, 5, 1, 6, 2, 4, 7, 3).contiguous().view(nub, 16, 4, 1024)
    return torch.cat([cb, s], dim=3).contiguous().view(-1)
vm_MAIN_FALLBACK_DEFINES = ("-DOKC_CPF=0", "-DOKC_CPFF=0", "-DOKC_DYNK=7", "-DOKC_EARLYN=2", "-DOKC_EPI4=0", "-DOKC_FCOSTB=35",
                         "-DOKC_FCOSTBB=36", "-DOKC_FINCOL=0", "-DOKC_FPF=5")
def vm_main_defines(sfx):
    if not sfx and "-DOKC_WGS=1" in tuple(vm_MAIN_DEFINES):
        return vm_MAIN_FALLBACK_DEFINES
    return vm_MAIN_DEFINES
def vm_wgs_on():
    return any("-DOKC_WGS=1" in tuple(d) for d in (vm_MAIN_DEFINES, vm_TINY_DEFINES, vm_TINY2_DEFINES, vm_MID_DEFINES))
vm_MMAX = 384
vm_EMAX = vm_MMAX * 8
vm_JMAX = 32 + vm_EMAX // 64 + 8
vm_WGS_FIXF = 2 * 160 * 4 * 4096 + 2 * 160 * 4 + 136 * 16
vm_WGS_XROWS = vm_EMAX + 8 * (32 + vm_EMAX // 32 + 8)
def vm_make_scratch(dev):
    return [torch.zeros(8 + 1024 + vm_EMAX, dtype=torch.int32, device=dev),
            torch.zeros(vm_EMAX + vm_EMAX * 4096 + vm_WGS_FIXF, dtype=torch.float32, device=dev),
            torch.zeros((vm_EMAX + 2 * vm_WGS_XROWS) * 4096, dtype=torch.bfloat16, device=dev)]
import hashlib as _vm_hashlib
VM_MOE_TOKENS = tuple(int(v) for v in os.environ.get("OKC_VM_MOE", "1,8,128,256").split(",") if v)
VM_FULL_ONLY = tuple(int(v) for v in os.environ.get("OKC_VM_FULL_ONLY", "").split(",") if v)
def vm_on(tokens, cfg):
    return tokens in VM_MOE_TOKENS and (tokens not in VM_FULL_ONLY or not cfg["window"])
VM_GRID_CUT = {int(kv.split(":")[0]): int(kv.split(":")[1]) for kv in os.environ.get("OKC_VM_GRID_CUT", "").split(",") if kv}
VM_PDL = os.environ.get("OKC_VM_PDL", "1") == "1"
VM_EARLYW = os.environ.get("OKC_VM_EARLYW", "1") == "1"
vm_EW = (("-DOKC_EARLYW=1",) if VM_EARLYW else ()) + tuple(os.environ.get("OKC_VM_FLAGS", "").split())
_VM_NORM_SRC = r'''#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
__global__ void __launch_bounds__(512) vm_norm_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w, float eps, __nv_bfloat16* __restrict__ y) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  __shared__ float red[16];
  const int tid = threadIdx.x;
  const size_t off = (size_t)blockIdx.x * 4096 + tid * 8;
  const uint4 wv = *reinterpret_cast<const uint4*>(w + tid * 8);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const uint4 v = *reinterpret_cast<const uint4*>(x + off);
  const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
  const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
  float f[8], ss = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 t = __bfloat1622float2(b2[i]);
    f[2 * i] = t.x;
    f[2 * i + 1] = t.y;
    ss += t.x * t.x + t.y * t.y;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if ((tid & 31) == 0) red[tid >> 5] = ss;
  __syncthreads();
  float tot = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) tot += red[i];
  const float rstd = rsqrtf(tot * (1.f / 4096.f) + eps);
  uint4 o;
  __nv_bfloat162* h2 = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 ww = __bfloat1622float2(w2[i]);
    h2[i] = __floats2bfloat162_rn(f[2 * i] * rstd * ww.x, f[2 * i + 1] * rstd * ww.y);
  }
  *reinterpret_cast<uint4*>(y + off) = o;
}
void vm_norm(torch::Tensor x, torch::Tensor w, double eps, torch::Tensor y, int64_t T, int64_t pdl) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)T);
  cfg.blockDim = dim3(512);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = pdl ? 1 : 0;
  cudaLaunchKernelEx(&cfg, vm_norm_kernel, reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()), (float)eps,
                     reinterpret_cast<__nv_bfloat16*>(y.data_ptr()));
}
__global__ void vm_lids_kernel(const int* __restrict__ ids, const int* __restrict__ ls_ptr, int* __restrict__ lids, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const int e = ids[i] - ls_ptr[0];
    lids[i] = (e >= 0 && e < 32) ? e : -1;
  }
}
void vm_lids(torch::Tensor ids, torch::Tensor ls, torch::Tensor lids, int64_t n) {
  vm_lids_kernel<<<(unsigned)((n + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(ids.data_ptr<int>(), ls.data_ptr<int>(), lids.data_ptr<int>(), (int)n);
}
'''
_VM_GLUE = {}
def vm_glue_ext():
    if "ext" not in _VM_GLUE:
        _VM_GLUE["ext"] = load_inline(
            name="okc_vm_norm_" + _vm_hashlib.md5(_VM_NORM_SRC.encode()).hexdigest()[:8],
            cpp_sources="void vm_norm(torch::Tensor x, torch::Tensor w, double eps, torch::Tensor y, int64_t T, int64_t pdl); void vm_lids(torch::Tensor ids, torch::Tensor ls, torch::Tensor lids, int64_t n);",
            cuda_sources=_VM_NORM_SRC, functions=["vm_norm", "vm_lids"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
    return _VM_GLUE["ext"]
def vm_sfx(weights):
    return ("-DOKC_PRMTSC=1",) if (vm_PRMT_SCALES and vm_scales_prmt_exact(weights["w13_sf"], weights["w2_sf"])) else ()
def vm_define_sets(sfx):
    return [tuple(vm_main_defines(sfx)) + sfx + vm_EW] + [tuple(d) + sfx + vm_EW for d in (vm_TINY_DEFINES, vm_TINY2_DEFINES, vm_MID_DEFINES) if d and (sfx or "-DOKC_WGS=1" not in tuple(d))]
def vm_warm_jobs(weights):
    """The builds (nvcc: ~50 s each) prepare() needs, as callables for the thread pool that overlaps them with the other builds."""
    return [(lambda d=d: vm_ext(d)) for d in vm_define_sets(vm_sfx(weights))] + [vm_glue_ext]
def vm_prepare_layer(weights):
    """The vm_ kernel's weight copies (its prepare() on this layer's weights: local experts 0 .. 31 of the checkpoint slice) and scratch."""
    dev = weights["w13"].device
    I = H_ = 4096
    rb = torch.arange(I // 8, device=dev)
    g = torch.arange(8, device=dev)
    rowsA = torch.stack((8 * rb[:, None] + g[None, :], I + 8 * rb[:, None] + g[None, :]), 1).reshape(-1)
    rowsB = torch.arange(H_, device=dev)
    wA, sA, wB, sB = [], [], [], []
    for e in range(32):
        wA.append(vm_pack_codes(weights["w13"][e].view(torch.uint8), rowsA))
        sA.append(vm_pack_scales(weights["w13_sf"][e], rowsA))
        wB.append(vm_pack_codes(weights["w2"][e].view(torch.uint8), rowsB))
        sB.append(vm_pack_scales(weights["w2_sf"][e], rowsB))
    lut = (torch.arange(256, dtype=torch.int32, device=dev).to(torch.uint8).view(torch.float8_e4m3fn).float() * 2.0**64).to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
    lut = (lut | (lut << 16)).to(torch.int32)
    w = [torch.cat(wA), torch.cat(sA), weights["w13_gs"].float().contiguous(), torch.cat(wB), torch.cat(sB), weights["w2_gs"].float().contiguous(),
         lut.contiguous(), weights["post_expert_norm"].contiguous(),
         torch.cat([vm_fat_order(a, b) for a, b in zip(wA, sA)]), torch.cat([vm_fat_order(a, b) for a, b in zip(wB, sB)]),
         torch.cat([vm_unit_order(a, b) for a, b in zip(wA, sA)]), torch.cat([vm_unit_order(a, b) for a, b in zip(wB, sB)])]
    if vm_wgs_on():
        w.append(torch.cat([vm_wgs_copy(weights["w13"][e].view(torch.uint8), weights["w13_sf"][e], rowsA) for e in range(32)]))
        w.append(torch.cat([vm_wgs_copy(weights["w2"][e].view(torch.uint8), weights["w2_sf"][e], rowsB) for e in range(32)]))
    sfx = vm_sfx(weights)
    st = {"w": w, "sfx": sfx, "scratch": vm_make_scratch(dev), "grid": torch.cuda.get_device_properties(dev).multi_processor_count, "pnss": torch.zeros(128, dtype=torch.float32, device=dev)}
    for d in vm_define_sets(sfx):
        vm_ext(d)
    vm_glue_ext()
    torch.cuda.synchronize()
    return st
def vm_build(M, sfx):
    if vm_TINY_DEFINES and M <= vm_TINY_MAX_M:
        return vm_ext(tuple(vm_TINY_DEFINES) + sfx + vm_EW)
    if vm_TINY2_DEFINES and M <= vm_TINY2_MAX_M and (sfx or "-DOKC_WGS=1" not in tuple(vm_TINY2_DEFINES)):
        return vm_ext(tuple(vm_TINY2_DEFINES) + sfx + vm_EW)
    if vm_MID_DEFINES and M <= vm_MID_MAX_M:
        return vm_ext(tuple(vm_MID_DEFINES) + sfx + vm_EW)
    return vm_ext(tuple(vm_main_defines(sfx)) + sfx + vm_EW)
def vm_lids(topk_ids, local_start):
    """Local expert ids (side stream, right behind the routing kernel)."""
    lids = torch.empty_like(topk_ids)
    vm_glue_ext().vm_lids(topk_ids, local_start, lids, topk_ids.numel())
    return lids
VM_NORM_EARLY_TOKENS = tuple(int(v) for v in os.environ.get("OKC_VM_NORM_EARLY", "128,256").split(",") if v)
def vm_norm_early(x, pre_w, pre_eps):
    xm = torch.empty((x.shape[0], 4096), dtype=torch.bfloat16, device=x.device)
    vm_glue_ext().vm_norm(x, pre_w, pre_eps, xm, x.shape[0], int(VM_PDL))
    return xm
def vm_moe(x, lids, topk_weights, st, pre_w, pre_eps, xm=None):
    """x: the pooler's output bf16 [T, 4096] (un-normalised); lids int32 [T, 8] (this GPU's expert index, -1: another GPU's), topk_weights fp32 [T, 8]. Returns bf16 [T, 4096]:
    the sum over this GPU's experts of weight * RMSNorm(expert output)."""
    T = x.shape[0]
    out = torch.empty((T, 4096), dtype=torch.bfloat16, device=x.device)
    scr = st["scratch"]
    if xm is None and _PN_CTX["used"]:  # the pooler wrote z * (1 + wp) and the sums of squares: the expert kernel scales its GEMM1 accumulators by rs (tools/make_defer.py)
        xm, scr = x, list(scr) + [st["pnss"]]
    _PN_CTX["used"] = False
    if xm is None:
        xm = torch.empty((T, 4096), dtype=torch.bfloat16, device=x.device)
        vm_glue_ext().vm_norm(x, pre_w, pre_eps, xm, T, int(VM_PDL))
    tw = topk_weights if topk_weights.dtype == torch.float32 and topk_weights.is_contiguous() else topk_weights.float().contiguous()
    ext = vm_build(T, st["sfx"])
    ext.okc_set_pdl(int(VM_PDL))
    for m0 in range(0, T, vm_MMAX):
        m1 = min(T, m0 + vm_MMAX)
        ext.okc_run((st["w_kp"] if vm_KP and "w_kp" in st else st["w"]), scr, xm[m0:m1], lids[m0:m1], tw[m0:m1], out[m0:m1], 0, 32, st["grid"] - VM_GRID_CUT.get(T, 0))
    return out

# ---- KPERM3 (formulas after alygg77/okc-muse-spark-kernels, Apache-2.0; see tools/make_kperm.py) ----
vm_KP = False
vm_KP_MODE = 'perm'
vm_KP_SRC_EDITS = [('          v[k] = __ldg(reinterpret_cast<const uint4*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD) + tid);\n', '          {  // KPERM3 (alygg77, Apache-2.0): k8 group G = tid & 31 of stage tid >> 5 holds the bf16 pairs at stage offsets 2 B(G) + 64 t, B(G) = 8 ((G >> 1) & 3) + 2 (G >> 3) + (G & 1)\n            const int G = tid & 31;\n            const unsigned* xs32 = reinterpret_cast<const unsigned*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD + (tid >> 5) * 256) + (8 * ((G >> 1) & 3) + 2 * (G >> 3) + (G & 1));\n            v[k] = make_uint4(__ldg(xs32), __ldg(xs32 + 32), __ldg(xs32 + 64), __ldg(xs32 + 96));\n          }\n'), ('    uint2 scn = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 8 + g) * 8);\n', '    // KPERM3: K is permuted inside the stage so that step j of every load group is scale block 4 t + j for this lane: the 4 scale pairs ([j][h] bytes) come from one 8-byte load per stage\n    const uint2 scs = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 32 + lane) * 8);\n'), ('      const uint2 scg = scn;\n', '      const uint2 scg = scs;\n'), ('        scn = *reinterpret_cast<const uint2*>(pc + 8192 + (((lg + 1) * 4 + wp) * 8 + g) * 8);\n', '')]
def vm_kperm_src():
    """stage position p -> stage column k. p = 16 s + c (k16 step s = 4 lg + j, fragment column c of lane t = (c >> 1) & 3, i = (c & 1) | ((c >> 3) << 1)); k = 16 (4 t + j) + 4 lg + i."""
    p = torch.arange(256)
    s, c = p >> 4, p & 15
    lg, j, t, i = s >> 2, s & 3, (c >> 1) & 3, (c & 1) | ((c >> 3) << 1)
    k = 16 * (4 * t + j) + 4 * lg + i
    assert sorted(k.tolist()) == list(range(256))
    return k
def vm_kperm_codes(codes):
    """codes uint8 [R, K/2] (low nibble first) -> the same codes with K permuted inside every 256-K stage."""
    R, K = codes.shape[0], codes.shape[1] * 2
    nib = torch.stack((codes & 0xF, codes >> 4), -1).reshape(R, K // 256, 256)
    nib = nib.index_select(2, vm_kperm_src().to(codes.device)).reshape(R, K // 2, 2)
    return (nib[..., 0] | (nib[..., 1] << 4)).contiguous()
def vm_kperm_rows(rowsA):
    """Gate / up row order whose 16-row block r16, lane g holds inter column colmap(P), P = 8 r16 + g, colmap(P) = 256 (P >> 8) + vm_kperm_src()[P & 255]."""
    r = rowsA.view(-1, 2, 8)
    gate, up = r[:, 0, :].reshape(-1), r[:, 1, :].reshape(-1)
    P = torch.arange(gate.numel(), device=rowsA.device)
    cm = (P >> 8) * 256 + vm_kperm_src().to(rowsA.device)[P & 255]
    return torch.stack((gate.index_select(0, cm).view(-1, 8), up.index_select(0, cm).view(-1, 8)), 1).reshape(-1)
def vm_wgs_copy_kp(codes, sf, rows):
    """vm_wgs_copy with K permuted inside each stage and the scales stored [warp][g][t][j][h] (one 8-byte load per lane and stage)."""
    wn = vm_pack_codes_nat(vm_kperm_codes(codes), rows)
    R = rows.numel()
    nb, nub = R // 16, R // 256
    w = wn.view(nb, 8, 8, 8, 4, 4)
    w = w.permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)
    w = w.view(nub, 4, 4, 16, 4, 4, 32)
    w = w.permute(0, 3, 1, 4, 2, 6, 5).contiguous()
    cb = w.view(torch.uint8).view(nub, 16, 4, 8192)
    s = sf.view(torch.uint8).index_select(0, rows)
    s = s.view(nub, 4, 4, 2, 8, 16, 4, 4)
    s = s.permute(0, 5, 1, 2, 4, 6, 7, 3).contiguous().view(nub, 16, 4, 1024)
    return torch.cat([cb, s], dim=3).contiguous().view(-1)
_vm_kp_prev_prepare_layer = vm_prepare_layer
def vm_prepare_layer(weights):
    st = _vm_kp_prev_prepare_layer(weights)
    dev = weights["w13"].device
    I = H_ = 4096
    rb = torch.arange(I // 8, device=dev)
    g = torch.arange(8, device=dev)
    rowsA = torch.stack((8 * rb[:, None] + g[None, :], I + 8 * rb[:, None] + g[None, :]), 1).reshape(-1)
    rowsB = torch.arange(H_, device=dev)
    kpA = torch.cat([vm_wgs_copy_kp(weights["w13"][e].view(torch.uint8), weights["w13_sf"][e], vm_kperm_rows(rowsA)) for e in range(32)])
    kpB = torch.cat([vm_wgs_copy_kp(weights["w2"][e].view(torch.uint8), weights["w2_sf"][e], rowsB) for e in range(32)])
    if vm_KP_MODE == "perm":
        st["w"][12], st["w"][13] = kpA, kpB
    else:
        st["w_kp"] = list(st["w"][:12]) + [kpA, kpB]
    torch.cuda.synchronize()
    return st
def _vm_kp_apply(src):
    for old, new in vm_KP_SRC_EDITS:
        assert src.count(old) == 1, old[:60]
        src = src.replace(old, new)
    return src
if vm_KP_MODE == "perm":
    vm_CUDA_SRC = _vm_kp_apply(vm_CUDA_SRC)
else:
    vm_ALT_SRCS["kp"] = _vm_kp_apply(vm_CUDA_SRC)


# ---- BF16 stream-K partial tiles (tools/make_partials16.py, LESSONS 20.11) ----
_P16_EDITS = [('    float* fb = wgs_fix(p, PB) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;\n#pragma unroll\n    for (int nt = 0; nt < NTT; ++nt)\n      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\\n" ::"l"(fb + nt * 512), "f"(d[nt][0]), "f"(d[nt][1]),\n                   "f"(d[nt][2]), "f"(d[nt][3]) : "memory");\n', '    float* fb = wgs_fix(p, PB) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 2;\n#pragma unroll\n    for (int nt = 0; nt < NTT; ++nt) {\n      uint32_t r0, r1;\n      asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;\\n" : "=r"(r0) : "f"(d[nt][1]), "f"(d[nt][0]));\n      asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;\\n" : "=r"(r1) : "f"(d[nt][3]), "f"(d[nt][2]));\n      asm volatile("red.global.add.noftz.v2.bf16x2 [%0], {%1, %2};\\n" ::"l"(fb + nt * 512), "r"(r0), "r"(r1) : "memory");\n    }\n'), ('  float* fb = wgs_fix(p, PB) + (size_t)(pd.slot * 4 + wg) * WGS_FIXW + wt * 4;\n  const int ntt = (S.jC[j] + 7) >> 3, r16 = ub * 16 + wg * 4 + wp;\n  for (int nt0 = 0; nt0 < ntt; nt0 += 2) {\n    float4 v[2];\n#pragma unroll\n    for (int k = 0; k < 2; ++k)\n      if (nt0 + k < ntt) v[k] = __ldcg(reinterpret_cast<const float4*>(fb + (nt0 + k) * 512));\n#pragma unroll\n    for (int k = 0; k < 2; ++k)\n      if (nt0 + k < ntt) {\n        *reinterpret_cast<float4*>(fb + (nt0 + k) * 512) = make_float4(0.f, 0.f, 0.f, 0.f);\n        const float d4[4] = {v[k].x, v[k].y, v[k].z, v[k].w};\n', '  float* fb = wgs_fix(p, PB) + (size_t)(pd.slot * 4 + wg) * WGS_FIXW + wt * 2;\n  const int ntt = (S.jC[j] + 7) >> 3, r16 = ub * 16 + wg * 4 + wp;\n  for (int nt0 = 0; nt0 < ntt; nt0 += 2) {\n    uint2 v[2];\n#pragma unroll\n    for (int k = 0; k < 2; ++k)\n      if (nt0 + k < ntt) v[k] = __ldcg(reinterpret_cast<const uint2*>(fb + (nt0 + k) * 512));\n#pragma unroll\n    for (int k = 0; k < 2; ++k)\n      if (nt0 + k < ntt) {\n        *reinterpret_cast<uint2*>(fb + (nt0 + k) * 512) = make_uint2(0u, 0u);\n        const float d4[4] = {__uint_as_float(v[k].x << 16), __uint_as_float(v[k].x & 0xffff0000u), __uint_as_float(v[k].y << 16), __uint_as_float(v[k].y & 0xffff0000u)};\n')]
for _old, _new in _P16_EDITS:
    assert vm_CUDA_SRC.count(_old) == 1, _old[:80]
    vm_CUDA_SRC = vm_CUDA_SRC.replace(_old, _new)

# ---- BF16 per-route expert output y (tools/make_partials16b.py) ----
_P16B_EDITS = [['st_keep_f32(p.ybuf + ((size_t)(pstart + tk) * HD + n0), v0);', 'st_keep_bf16(p.ybh + ((size_t)(pstart + tk) * HD + n0), __float2bfloat16(v0));', 1], ['st_keep_f32(p.ybuf + ((size_t)(pstart + tk) * HD + n0 + 8), v1);', 'st_keep_bf16(p.ybh + ((size_t)(pstart + tk) * HD + n0 + 8), __float2bfloat16(v1));', 1], ['st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);', 'st_keep_bf16(p.ybh + ((size_t)(st + tk) * HD + n0), __float2bfloat16(v0f));', 8], ['st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);', 'st_keep_bf16(p.ybh + ((size_t)(st + tk) * HD + n0 + 8), __float2bfloat16(v1f));', 8], ['st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0), d4[h] * w0);', 'st_keep_bf16(p.ybh + ((size_t)(jst + tk) * HD + n0), __float2bfloat16(d4[h] * w0));', 1], ['st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0 + 8), d4[2 + h] * w1);', 'st_keep_bf16(p.ybh + ((size_t)(jst + tk) * HD + n0 + 8), __float2bfloat16(d4[2 + h] * w1));', 1], ['const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;\n          const float4 a = __ldcg(src), b = __ldcg(src + 1);', 'float4 a, b;\n          ybf_ld8(p.ybh + (size_t)qv[sl] * HD + tid * 8, a, b);', 2], ['__ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)qvp[s] * HD + col))', 'ybf_ld4(p.ybh + (size_t)qvp[s] * HD + col)', 1], ['const float4 v = __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HD + col));', 'const float4 v = ybf_ld4(p.ybh + (size_t)q * HD + col);', 1], ['const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HD) + tid * 4;', 'const __nv_bfloat16* src = p.ybh + (size_t)q * HD + tid * 16;', 1], ['float4 v = __ldcg(src + i);', 'float4 v = ybf_ld4(src + 4 * i);', 1], ['struct Params {', '__device__ __forceinline__ void ybf_unpack4(uint32_t lo, uint32_t hi, float4& f) {\n  f = make_float4(__uint_as_float(lo << 16), __uint_as_float(lo & 0xffff0000u), __uint_as_float(hi << 16), __uint_as_float(hi & 0xffff0000u));\n}\n__device__ __forceinline__ float4 ybf_ld4(const __nv_bfloat16* a) {\n  const uint2 u = __ldcg(reinterpret_cast<const uint2*>(a));\n  float4 f;\n  ybf_unpack4(u.x, u.y, f);\n  return f;\n}\n__device__ __forceinline__ void ybf_ld8(const __nv_bfloat16* a, float4& f0, float4& f1) {\n  const uint4 u = __ldcg(reinterpret_cast<const uint4*>(a));\n  ybf_unpack4(u.x, u.y, f0);\n  ybf_unpack4(u.z, u.w, f1);\n}\nstruct Params {', 1], ['  float* ybuf;\n', '  float* ybuf;\n  __nv_bfloat16* ybh;  // the same region as BF16 (tools/make_partials16b.py)\n', 1], ['  p.ybuf = p.ss + okc::EMAX;\n', '  p.ybuf = p.ss + okc::EMAX;\n  p.ybh = reinterpret_cast<__nv_bfloat16*>(p.ybuf);\n', 1]]
for _old, _new, _cnt in _P16B_EDITS:
    assert vm_CUDA_SRC.count(_old) == _cnt, (vm_CUDA_SRC.count(_old), _old[:80])
    vm_CUDA_SRC = vm_CUDA_SRC.replace(_old, _new)

RAWIDS_ON = True


def _vm_raw(data, state, bs):
    """The vendored kernel straight on the problem's inputs (global expert ids + first local expert: no lids kernel), without PDL (nothing precedes it)."""
    x = data["hidden_states"]
    ids = data["topk_ids"]
    if ids.data_ptr() & 15 or not ids.is_contiguous():
        ids = ids.contiguous().clone()
    tw = data["topk_weights"]
    if tw.dtype != torch.float32 or not tw.is_contiguous():
        tw = tw.float().contiguous()
    st = state["vm"]
    out = torch.empty((bs, 4096), dtype=torch.bfloat16, device=x.device)
    ext = vm_build(bs, st["sfx"])
    ext.okc_set_pdl(0)
    ext.okc_run(st["w"], st["scratch"], x, ids, tw, out, 0, 32, st["grid"])
    return out
vm_TINY_MAX_M = 8
vm_TINY2_DEFINES = ()

# ---- dispatch (ours) ---------------------------------------------------------------------------------------------------------------------
_PN_CTX = {"on": False, "used": False}
VM_TOKENS = (1, 8, 16, 32, 128, 256)
_own_prepare = prepare
_own_kernel_fn = kernel_fn


def _warm_all(weights):
    """Every nvcc build of both kernels in parallel threads (prepare() has 300 s)."""
    from concurrent.futures import ThreadPoolExecutor
    jobs = [(lambda d=d: vm_ext(d)) for d in vm_define_sets(vm_sfx(weights))] + [vm_glue_ext, _cuda_ext] + ([pns_ext] if "pns_ext" in globals() else [])
    with ThreadPoolExecutor(len(jobs)) as pool:
        for f in [pool.submit(j) for j in jobs]:
            f.result()


def prepare(weights):
    _warm_all(weights)
    state = _own_prepare(weights)
    w2 = dict(weights)
    w2["post_expert_norm"] = weights["post_norm_w"]
    state["vm"] = vm_prepare_layer(w2)
    state["vm_scr"] = {m: vm_make_scratch(weights["w13"].device) for m in VM_TOKENS}  # one scratch (counters / flags) per token count: no state shared between the builds
    torch.cuda.synchronize()
    return state


def kernel_fn(data, state):
    x, cfg = data["hidden_states"], data["config"]
    bs = x.shape[0]
    if bs in VM_TOKENS and cfg["local_start"] == 0 and cfg["local_count"] == 32 and x.is_contiguous():
        if RAWIDS_ON:
            return _vm_raw(data, state, bs)
        lids = vm_lids(data["topk_ids"], state["ls0"])
        st = dict(state["vm"])
        st["scratch"] = state["vm_scr"][bs]
        return vm_moe(x, lids, data["topk_weights"], st, None, 0.0, xm=x)
    return _own_kernel_fn(data, state)

# draw mixtxd05 c
