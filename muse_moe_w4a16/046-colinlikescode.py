# okc: problem=muse_moe_w4a16
"""Routed experts (top-8 of 256, EP8) with NVFP4 weights and BF16 activations, as custom CUDA.

prepare() repacks every expert's NVFP4 weights (losslessly: same E2M1 codes, same E4M3 block scales
re-encoded as an unsigned E5M3 byte) into a per-lane fragment order: each lane of a warp owns one whole
16-element scale group per weight row per 64-wide K block, so it needs one scale per row per 4 MMA steps,
and the E2M1 bits are arranged so that most bf16x2 operands come out of one AND or one shift + AND. The K
dimension inside each 64-block is permuted identically for the weights and the activations. Both GEMMs use
the same "unit" of two 16-row tiles: gemm1's unit is 16 gate rows + the 16 up rows of the same columns,
gemm2's unit is 32 consecutive output rows.

A second, lossless copy stores the block scales in 6 bits (scale byte minus the tensor's smallest scale
byte; this tensor's scales span 5 octaves, so every byte - base fits): 1120 instead of 1152 bytes per
(unit, K block), 2.8% fewer bytes to stream. The memory-bound batch sizes run on that copy.

kernel_fn runs two kernels:
  fused     one persistent, TMA-pipelined W4A16 grouped GEMM over a single work queue: routing (every
            block derives the same tables), every gemm1 item (SiLU(gate) * up -> BF16 inter), then every
            gemm2 item (BF16 y plus the sum of squares of y * (1 + w)); a gemm2 item waits until gemm1 has
            finished the inter columns it reads
  finalize  out[t] = sum over t's local slots of weight * rmsnorm(y * (1 + w)), BF16

The CUDA source is one kernel template compiled once per "gene set" (a namespace with its own macro
values, picked per batch-size range by an evolutionary search over the template's switches):
  EVO_SCALE6       6-bit scale format
  EVO_REL_CH1      a releaser warp publishes finished gemm1 units for the 1-token variant
  EVO_CLAIM_AHEAD  how many stages before an item's end the producer claims its next item
"""

import hashlib
from typing import TypedDict

import torch
from torch.utils.cpp_extension import load_inline


class Weights(TypedDict):
    w13: torch.Tensor          # uint8 [256, 2I, H/2], gate rows [0, I) then up rows [I, 2I), packed E2M1
    w13_sf: torch.Tensor       # float8_e4m3fn [256, 2I, H/16]
    w13_gs: torch.Tensor       # float32 [256]
    w2: torch.Tensor           # uint8 [256, H, I/2]
    w2_sf: torch.Tensor        # float8_e4m3fn [256, H, I/16]
    w2_gs: torch.Tensor        # float32 [256]
    post_norm_w: torch.Tensor  # bfloat16 [H], the post-expert RMSNorm's weight (applied as 1 + w)


class Config(TypedDict):
    bs: int           # tokens, M
    d_hidden: int     # H = 4096, the width the MoE block runs its experts at
    d_expert: int     # I = 4096
    n_experts: int    # 256 experts in the model
    local_start: int  # this GPU computes experts [local_start, local_start + local_count)
    local_count: int  # 32: one GPU under 8-way expert parallelism
    top_k: int        # 8
    sharding: str     # "ep8"


class Inputs(TypedDict):
    hidden_states: torch.Tensor  # bfloat16 [M, H]
    topk_ids: torch.Tensor       # int32 [M, 8], global expert ids (0-255)
    topk_weights: torch.Tensor   # float32 [M, 8]
    config: Config


KERNEL_HEAD = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <tuple>
#include <cuda_bf16.h>
#include <stdint.h>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

#define DEVI __device__ __forceinline__
"""

# The kernel template (instantiated once per gene set, inside its own namespace).
KERNEL_BODY = r"""
constexpr int KDIM = 4096;                 // H = I = 4096 (K of both GEMMs)
constexpr int NKB = KDIM / 64;             // 64-wide K blocks per row
#if EVO_SCALE6
// 6-bit scale codes: 1024 B of E2M1 codes + 64 B plane A (u16 per lane: low 16 bits of its four 6-bit codes)
// + 32 B plane B (u8 per lane: the high 8 bits)
constexpr int CHUNK = 1120;
#else
constexpr int CHUNK = 1152;                // bytes per (unit, K block): 2 tiles x (512 B codes) + 2 x 64 B scales
#endif
constexpr long long UNIT_BYTES = (long long)NKB * CHUNK;
constexpr int UNITS1 = 2 * KDIM / 32;      // gemm1 units per expert
constexpr int UNITS2 = KDIM / 32;          // gemm2 units per expert

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

DEVI void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count) : "memory");
}
DEVI void mbar_arrive_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}
DEVI void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory");
}
DEVI void mbar_wait(uint64_t* bar, uint32_t parity) {
  uint32_t addr = smem_u32(bar);
  uint32_t ok = 0;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(addr), "r"(parity) : "memory");
  } while (!ok);
}
DEVI uint64_t policy_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEVI uint64_t policy_evict_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEVI void tma_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t policy) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
      :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(policy) : "memory");
}
DEVI void tma_load_a(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t policy) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
      :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(policy) : "memory");
}
DEVI void tma_load_elect(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t policy) {
  asm volatile(
      "{\n .reg .pred p;\n elect.sync _|p, 0xffffffff;\n"
      " @p cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n}\n"
      :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(policy) : "memory");
}
DEVI void tma_load_4_elect(uint32_t st, const uint8_t* wb_ks, uint32_t bar, uint64_t policy) {
  asm volatile(
      "{\n .reg .pred p;\n elect.sync _|p, 0xffffffff;\n"
      " @p cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %4, [%2], %3;\n"
      " @p cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0+%4], [%1+%5], %4, [%2], %3;\n"
      " @p cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0+%6], [%1+%7], %4, [%2], %3;\n"
      " @p cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0+%8], [%1+%9], %4, [%2], %3;\n}\n"
      :: "r"(st), "l"(wb_ks), "r"(bar), "l"(policy), "n"(4 * CHUNK), "n"(16 * CHUNK), "n"(8 * CHUNK), "n"(32 * CHUNK),
         "n"(12 * CHUNK), "n"(48 * CHUNK) : "memory");
}
DEVI uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
DEVI uint32_t lds32(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
  return v;
}
DEVI void sts32_if(bool pred, uint32_t a, int v) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %0, 0;\n @p st.shared.b32 [%1], %2;\n}\n"
               :: "r"((uint32_t)pred), "r"(a), "r"(v) : "memory");
}
DEVI void mbar_wait_a(uint32_t addr, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(addr), "r"(parity) : "memory");
  } while (!ok);
}
DEVI void mbar_arrive_a(uint32_t addr) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(addr) : "memory");
}
DEVI void mbar_arrive_expect_tx_a(uint32_t addr, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(addr), "r"(bytes) : "memory");
}
DEVI void red_release_add(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
DEVI void red_relaxed_add(int* p, int v) {
  asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
DEVI void red_add_f32(float* p, float v) {
  asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
}
DEVI int ld_acquire_cta(const int* p) {
  int v;
  asm volatile("ld.acquire.cta.shared::cta.b32 %0, [%1];" : "=r"(v) : "r"(smem_u32(p)) : "memory");
  return v;
}
DEVI void st_release_cta(int* p, int v) {
  asm volatile("st.release.cta.shared::cta.b32 [%0], %1;" :: "r"(smem_u32(p)), "r"(v) : "memory");
}
DEVI void red_release_cta_add(int* p, int v) {
  asm volatile("red.release.cta.shared::cta.add.u32 [%0], %1;" :: "r"(smem_u32(p)), "r"(v) : "memory");
}
DEVI int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
DEVI void mma_bf16(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEVI uint32_t hmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
DEVI uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
// Routing helper for one chunk of 32 pairs (lane = pair, e = its local expert or 255): six ballots give
// every lane both the lanes holding its own expert (mine) and the lanes holding expert `lane` (of_lane).
DEVI void expert_lanes(int e, unsigned& mine, unsigned& of_lane, int lane) {
  unsigned bal[5];
  const unsigned loc = __ballot_sync(0xffffffffu, e != 255);
#pragma unroll
  for (int b = 0; b < 5; ++b) bal[b] = __ballot_sync(0xffffffffu, (e >> b) & 1);
  unsigned m = loc, l = loc;
#pragma unroll
  for (int b = 0; b < 5; ++b) {
    m &= ((e >> b) & 1) ? bal[b] : ~bal[b];
    l &= ((lane >> b) & 1) ? bal[b] : ~bal[b];
  }
  mine = e != 255 ? m : 0u;
  of_lane = l;
}
#if defined(MOE_TIMING) || defined(EVO_T2)
DEVI long long gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
#endif
#ifdef EVO_T2
// per-block event logs: [block][who: 0 producer, 1 consumer warp 0][64 events][tag, time]
#define T2LOG(who, tag) do { long long* _l = reinterpret_cast<long long*>(p.ws + 40960) + ((long long)blockIdx.x * 2 + (who)) * 129; \
  if (t2n < 64) { _l[1 + 2 * t2n] = (tag); _l[2 + 2 * t2n] = gtime(); ++t2n; t2who = (who); } } while (0)
#else
#define T2LOG(who, tag) do {} while (0)
#endif
constexpr int bits_for(int x) { return x <= 0 ? 0 : 1 + bits_for(x >> 1); }
DEVI void bar_sync(int id, int count) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(count) : "memory"); }

// E2M1 -> bf16x2 holding e2m1 * 2^-126 (sign, exponent into the two exponent LSBs, mantissa MSB).
// A 32-bit word holds 8 codes: three outputs by plain shifts, one ("leftover", M E0 E1 S at bits
// 14 10 11 13) by one multiply: after >> 8 the bits sit at 6 2 3 5, and u * 1057 = u + (u << 5) +
// (u << 10) (disjoint copies, no carries) puts them at 6 7 8 15. A full-rate IMAD instead of the
// quarter-rate multiply-high.
DEVI uint32_t ext0(uint32_t w) { return w & 0x81C081C0u; }
DEVI uint32_t ext3(uint32_t w) { return (w << 3) & 0x81C081C0u; }
DEVI uint32_t ext6(uint32_t w) { return (w << 6) & 0x81C081C0u; }
DEVI uint32_t extL(uint32_t w) { return (((w >> 8) & 0x006C006Cu) * 1057u) & 0x81C081C0u; }
// Scale byte b (unsigned E5M3, exponent offset 224) -> bf16x2 {S, S} with S = sf * 2^119.
DEVI uint32_t scale2(uint32_t sw, uint32_t sel) {
  return prmt(sw, 0u, sel) * 16u + 0x70007000u;
}
#if EVO_SCALE6
#ifndef EVO_SKC
#error "EVO_SCALE6 needs EVO_SKC (0x70007000 + base byte * 0x00100010)"
#endif
DEVI uint32_t lds16(uint32_t a) {
  uint16_t v;
  asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(a));
  return v;
}
DEVI uint32_t lds8(uint32_t a) {
  uint16_t v;
  asm volatile("ld.shared.u8 %0, [%1];" : "=h"(v) : "r"(a));
  return v;
}
// a: plane A address of this lane (chunk + 1024 + 2 * lane); plane B of the lane is at chunk + 1088 + lane
DEVI uint32_t lds_sc(uint32_t a) {
  const uint32_t lane = threadIdx.x & 31u;
  return prmt(lds16(a), lds8(a + 64u - lane), 0x7410u);
}
DEVI uint32_t scale_j(uint32_t w, int j) { return ((w >> (6 * j)) & 63u) * 0x00100010u + (uint32_t)(EVO_SKC); }
#define SC_LANE_OFF(lane) (1024 + (lane) * 2)
#else
DEVI uint32_t lds_sc(uint32_t a) { return lds32(a); }
DEVI uint32_t scale_j(uint32_t w, int j) { return scale2(w, 0x4040u + 0x0101u * j); }
#define SC_LANE_OFF(lane) (1024 + (lane) * 4)
#endif

struct FusedParams {
  const uint8_t* w1;          // packed gemm1 weights [E][UNITS1][NKB][CHUNK]
  const uint8_t* w2;          // packed gemm2 weights [E][UNITS2][NKB][CHUNK]
  const float* gs1;           // [E] global scale * 128
  const float* gs2;
  const __nv_bfloat16* x;     // [M, K]
  __nv_bfloat16* xp;          // native B activations per virtual expert
  const int* ids;             // [M * 8] global expert ids
  const float* tw;            // [M * 8] routing weights
  __nv_bfloat16* inter;       // [slots, I]
  __nv_bfloat16* y;           // [slots, H]
  const float* nw;            // 1 + post_norm_w [H]
  float* ss;                  // sum of squares of y * nw per slot (zeroed by gemm1)
  int* tok_slot;              // [M * 8] slot of each (token, k) pair, -1 if not local (block 0 writes it)
  int* ws;                    // workspace, all zero between calls: [0] work queue position, [1] entries
                              // this call used (block 0 writes it), [2 + ve * S + g] gemm1 counters
  int n_pairs, ls, lc, M;
};

// One 64-wide K block of one unit (2 tiles of 16 rows) against NTA token tiles of 8: dequantize all
// four MMA steps of both tiles, then issue the MMAs. acc is [NA][2][NT][4]; with NA = 4 every MMA
// step accumulates into its own copy, which breaks the chain of dependent MMAs.
template <int NT, int NTA, int NA>
DEVI void mma_unit_kb(float* acc, uint32_t wq, uint32_t ws, const uint32_t (&bx)[NTA][4][2]) {
  const uint32_t sw = lds_sc(ws);
  uint32_t a[2][4][4];
#pragma unroll
  for (int t = 0; t < 2; ++t) {
    const uint4 q = lds128(wq + t * 512);
    const uint32_t s_lo = scale_j(sw, 2 * t);
    const uint32_t s_hi = scale_j(sw, 2 * t + 1);
    a[t][0][0] = hmul2(ext0(q.x), s_lo); a[t][0][1] = hmul2(ext0(q.z), s_hi);
    a[t][0][2] = hmul2(ext3(q.x), s_lo); a[t][0][3] = hmul2(ext3(q.z), s_hi);
    a[t][1][0] = hmul2(ext6(q.x), s_lo); a[t][1][1] = hmul2(ext6(q.z), s_hi);
    a[t][1][2] = hmul2(extL(q.x), s_lo); a[t][1][3] = hmul2(extL(q.z), s_hi);
    a[t][2][0] = hmul2(ext0(q.y), s_lo); a[t][2][1] = hmul2(ext0(q.w), s_hi);
    a[t][2][2] = hmul2(ext3(q.y), s_lo); a[t][2][3] = hmul2(ext3(q.w), s_hi);
    a[t][3][0] = hmul2(ext6(q.y), s_lo); a[t][3][1] = hmul2(ext6(q.w), s_hi);
    a[t][3][2] = hmul2(extL(q.y), s_lo); a[t][3][3] = hmul2(extL(q.w), s_hi);
  }
#pragma unroll
  for (int s = 0; s < 4; ++s)
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
      for (int n = 0; n < NTA; ++n)
        mma_bf16(acc + (((NA > 1 ? s % NA : 0) * 2 + t) * NT + n) * 4, a[t][s], bx[n][s][0], bx[n][s][1]);
}

// One stage for a consumer warp: its KPW K blocks of the stage. wq / ws: shared addresses of the
// lane's codes / scales in the warp's first K block, xa: the lane's activation fragment (token row
// gid of the first token tile) in that K block.
template <int NT, int NTA, int NA, int KPW, int XSTRIDE>
DEVI void run_stage(float* acc, uint32_t wq, uint32_t ws, uint32_t xa) {
#pragma unroll
  for (int kk = 0; kk < KPW; ++kk) {
    uint32_t bx[NTA][4][2];
#pragma unroll
    for (int n = 0; n < NTA; ++n) {
      const uint4 v0 = lds128(xa + n * 8 * XSTRIDE + kk * 128), v1 = lds128(xa + n * 8 * XSTRIDE + kk * 128 + 16);
      bx[n][0][0] = v0.x; bx[n][0][1] = v0.y; bx[n][1][0] = v0.z; bx[n][1][1] = v0.w;
      bx[n][2][0] = v1.x; bx[n][2][1] = v1.y; bx[n][3][0] = v1.z; bx[n][3][1] = v1.w;
    }
    mma_unit_kb<NT, NTA, NA>(acc, wq + kk * CHUNK, ws + kk * CHUNK, bx);
  }
}

template <int N> DEVI void wg_mma(float* d, const uint32_t* a, uint64_t desc);

template <> DEVI void wg_mma<16>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; "
    "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0; }"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

template <> DEVI void wg_mma<24>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; "
    "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, p, 1, 1, 0; }"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

template <> DEVI void wg_mma<32>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; "
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0; }"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}


// Element offset in a fixed-CH native WGMMA B tile. K is permuted exactly
// as the packed weight fragments; storage is [k64,k16,k8half,token,8].
template <int CH> DEVI int native_b_offset(int k, int tok, int rows=CH) {
  const int seg = (k >> 6) * 8 + ((k >> 2) & 3) * 2 + ((k >> 1) & 1);
  return (seg * rows + tok) * 8 + ((k >> 4) & 3) * 2 + (k & 1);
}
template <int NT, int NTA, int KPW, int CH, int XOFF>
DEVI void run_stage_native(float* acc, uint32_t wq, uint32_t ws, uint32_t stage) {
  const uint32_t u_stage = __shfl_sync(0xffffffffu, stage, 0);
  const uint64_t desc_base = uint64_t((u_stage + XOFF) >> 4) | (uint64_t(CH) << 16) | (uint64_t(8) << 32);
  uint32_t sw = lds_sc(ws);
  uint4 q[2] = {lds128(wq), lds128(wq + 512)};
#pragma unroll
  for (int kk = 0; kk < KPW; ++kk) {
    uint32_t a[2][4][4];
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      const uint32_t s_lo = scale_j(sw, 2 * t);
      const uint32_t s_hi = scale_j(sw, 2 * t + 1);
      a[t][0][0] = hmul2(ext0(q[t].x), s_lo); a[t][0][1] = hmul2(ext0(q[t].z), s_hi);
      a[t][0][2] = hmul2(ext3(q[t].x), s_lo); a[t][0][3] = hmul2(ext3(q[t].z), s_hi);
      a[t][1][0] = hmul2(ext6(q[t].x), s_lo); a[t][1][1] = hmul2(ext6(q[t].z), s_hi);
      a[t][1][2] = hmul2(extL(q[t].x), s_lo); a[t][1][3] = hmul2(extL(q[t].z), s_hi);
      a[t][2][0] = hmul2(ext0(q[t].y), s_lo); a[t][2][1] = hmul2(ext0(q[t].w), s_hi);
      a[t][2][2] = hmul2(ext3(q[t].y), s_lo); a[t][2][3] = hmul2(ext3(q[t].w), s_hi);
      a[t][3][0] = hmul2(ext6(q[t].y), s_lo); a[t][3][1] = hmul2(ext6(q[t].w), s_hi);
      a[t][3][2] = hmul2(extL(q[t].y), s_lo); a[t][3][3] = hmul2(extL(q[t].w), s_hi);
    }

    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
    for (int k16 = 0; k16 < 4; ++k16) {
      const uint64_t desc = desc_base + (kk * 8 + k16 * 2) * CH;
#pragma unroll
      for (int t = 0; t < 2; ++t) wg_mma<NTA * 8>(acc + t * NT * 4, a[t][k16], desc);
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    if constexpr (KPW > 1) {
      if (kk + 1 < KPW) {
        sw = lds_sc(ws + (kk + 1) * CHUNK);
        q[0] = lds128(wq + (kk + 1) * CHUNK);
        q[1] = lds128(wq + (kk + 1) * CHUNK + 512);
      }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
      for (int k16 = 0; k16 < 4; ++k16)
#pragma unroll
        for (int r = 0; r < 4; ++r) asm volatile("" : "+r"(a[t][k16][r]));
  }
}

// Shared memory layout of moe_fused_kernel. The routing scratch (per-warp counts) aliases the stage
// ring, which is not in use yet while the routing runs.
template <int NWN, int NWK, int KBS, int NST, int CH, int RC>
struct FusedLayout {
  static constexpr int NW = NWN * NWK;
  static constexpr int WST = KBS * CHUNK;
  static constexpr int XSTRIDE = KBS * 128 + 16;
  static constexpr int XOFF = NWN * WST;
  static constexpr int SKB_ = (NWN == 8 ? 4 : NWN) * KBS;
  static constexpr int XSTRIDE_S_ = SKB_ * 128 + 16;
  static constexpr int XBYTES = (NWN == 8 && NWK == 1 && CH == 32 && RC >= 1024) ? 8 * XSTRIDE_S_ : ((NWN == 4 && NWK == 1 && CH >= 8 && 8 * XSTRIDE_S_ > CH * XSTRIDE) ? 8 * XSTRIDE_S_ : CH * XSTRIDE);
  static constexpr int STAGE = (XOFF + XBYTES + 127) / 128 * 128;
  static constexpr int NT = (CH + 7) / 8;
  static constexpr int NACC = 2 * NT * 4;
  static constexpr int MAXVE = (32 + RC / CH + 1 + 3) & ~3;
  static constexpr int IMETA = (2 * NST * 8 + 15) / 16 * 16;          // [NST][2] int4
  static constexpr int RQ = 16;                                         // release ring entries
  static constexpr int ROUTE = IMETA + NST * 32;                        // misc, ve table, tokens, release ring
  static constexpr int RED = (ROUTE + 16 + 4 * MAXVE + 2 * RC + 4 * RQ + 15) / 16 * 16;  // [2][NWN * (NWK - 1)][NACC][32]
  static constexpr bool SPL = (NWN == 4 || NWN == 8) && NWK == 1;
  static constexpr int SKB = (NWN == 8 ? 4 : NWN) * KBS;
  static constexpr int XSTRIDE_S = SKB * 128 + 16;
  static constexpr int MS = (XBYTES / XSTRIDE_S) < 8 ? (XBYTES / XSTRIDE_S) : 8;
  static constexpr int RSPL = (NWN == 8 ? 6 : (NWN - 1)) * 8 * 32 * 4;
  static constexpr bool RSPL_ALIAS = 2 * RC >= RSPL;
  static constexpr int RED_BYTES = NWK > 1 ? 2 * NWN * (NWK - 1) * NACC * 32 * 4 : (SPL ? (RSPL_ALIAS ? 0 : (RSPL - (NWN == 8 && 2 * RC >= 3072 ? 3072 : 0))) : 0);
  // blocks per SM the shared memory allows at best; given to ptxas so it does not trade registers
  // (spills, recomputed addresses in the hot loop) for an occupancy the shared memory rules out
  static constexpr int STAGES = (RED + RED_BYTES + 127) / 128 * 128;   // TMA destinations, 128-byte aligned
  static constexpr int SMEM = STAGES + NST * STAGE;
  static constexpr int MINB = (233472 / (SMEM + 1024)) < 1 ? 1 : (233472 / (SMEM + 1024));
  // K-split configs (few registers) get a releaser warp; with 4 consumer warps it would cost the
  // third block per SM (5 warps on one scheduler need <= 96 registers per thread)
  static constexpr bool REL = NWK > 1 && (CH > 1 || EVO_REL_CH1);
  static constexpr int NWARPS = NW + 1 + (REL ? 1 : 0);   // consumers, producer, releaser
  static constexpr int RPER = (RC / 4 + NWARPS * 32 - 1) / (NWARPS * 32);   // id int4 per routing thread
  static_assert(4 * (32 + NWARPS * 32 + NWARPS * RPER * 128) <= NST * STAGE, "routing scratch fits in the stage ring");
};


template <int RC>
__global__ void __launch_bounds__(160) moe_route_pack(const FusedParams p) {
  using L = FusedLayout<4, 1, 4, 2, 32, RC>;
  constexpr int NWARPS=5, CH=32, MAXVE=L::MAXVE, MS=L::MS;
  extern __shared__ __align__(16) unsigned char scratch[];
  int* r_off = reinterpret_cast<int*>(scratch);
  int* r_wb = r_off + 32;
  int* r_list = r_wb + NWARPS * 32;
  int* r_misc = r_list + NWARPS * L::RPER * 128;
  int* r_ve = r_misc + 4;
  short* tok_by_slot = reinterpret_cast<short*>(r_ve + MAXVE);
  const int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  {
    // Every thread keeps 4 * PER pairs in registers (all loads in flight at once: the ids come from
    // DRAM after a cold start); for each (j, k) a warp's 32 lanes hold one group of 32 pairs.
    constexpr int PER = L::RPER;
    constexpr bool SIMPLE = RC <= NWARPS * 32;
    const int n4 = p.n_pairs >> 2;
    int4 v[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) {
      const int q = threadIdx.x + j * NWARPS * 32;
      if constexpr (!SIMPLE)
        if (q < n4) v[j] = reinterpret_cast<const int4*>(p.ids)[q];
    }
    const unsigned lt = (1u << lane) - 1u;
    int cnt = 0;
    // PER == 1: rank every pair group straight from the registers (few groups per warp).
    // PER > 1: each warp first compacts its local pairs into a list in shared memory
    // (pair | e << 13), so the ranking below only costs per local pair.
    uint32_t rk[2] = {0u, 0u};                                  // PER == 1: ranks, 16 bits each
    int* wl = r_list + warp * (PER * 128);
    int nloc = 0;
    int single_e = 255, single_rank = 0;
    if constexpr (SIMPLE) {
      const int ep = threadIdx.x < p.n_pairs ? p.ids[threadIdx.x] - p.ls : 255;
      single_e = (unsigned)ep < (unsigned)p.lc ? ep : 255;
      unsigned mine, of_lane;
      expert_lanes(single_e, mine, of_lane, lane);
      single_rank = __popc(mine & lt);
      cnt = __popc(of_lane);
    } else if constexpr (PER == 1) {
      if (warp * 32 < n4) {
        const int q = threadIdx.x;
        const int e4[4] = {v[0].x - p.ls, v[0].y - p.ls, v[0].z - p.ls, v[0].w - p.ls};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int e = q < n4 && (unsigned)e4[k] < (unsigned)p.lc ? e4[k] : 255;
          unsigned mine, of_lane;
          expert_lanes(e, mine, of_lane, lane);
          const uint32_t r = (uint32_t)(__shfl_sync(0xffffffffu, cnt, e & 31) + __popc(mine & lt));
          rk[k >> 1] |= r << (16 * (k & 1));
          cnt += __popc(of_lane);
        }
      }
    } else {
      if (blockIdx.x == 0) {
#pragma unroll
        for (int j = 0; j < PER; ++j) {
          const int q = threadIdx.x + j * NWARPS * 32;
          if (q < n4) reinterpret_cast<int4*>(p.tok_slot)[q] = make_int4(-1, -1, -1, -1);
        }
      }
      const uint32_t wl_smem = smem_u32(wl);
#pragma unroll
      for (int j = 0; j < PER; ++j) {
        const int q = threadIdx.x + j * NWARPS * 32;
        if (j * NWARPS * 32 + warp * 32 < n4) {
          const int e4[4] = {v[j].x - p.ls, v[j].y - p.ls, v[j].z - p.ls, v[j].w - p.ls};
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const bool loc = q < n4 && (unsigned)e4[k] < (unsigned)p.lc;
            const unsigned lm = __ballot_sync(0xffffffffu, loc);
            sts32_if(loc, wl_smem + (uint32_t)(nloc + __popc(lm & lt)) * 4u, (4 * q + k) | (e4[k] << 13));
            nloc += __popc(lm);
          }
        }
      }
      __syncwarp();
      // pass 1: each local pair's rank among the warp's pairs of its expert; lane l counts expert l
      for (int g = 0; g < nloc; g += 32) {
        const int idx = g + lane;
        const int ent = idx < nloc ? wl[idx] : 0;
        const int e = idx < nloc ? (ent >> 13) & 31 : 255;
        unsigned mine, of_lane;
        expert_lanes(e, mine, of_lane, lane);
        const int r = __shfl_sync(0xffffffffu, cnt, e & 31) + __popc(mine & lt);
        if (idx < nloc) wl[idx] = ent | (r << 18);
        cnt += __popc(of_lane);
      }
    }
    r_wb[warp * 32 + lane] = cnt;
    __syncthreads();
    if (warp == 0) {
      int run = 0;
#pragma unroll
      for (int w = 0; w < NWARPS; ++w) {
        const int c = r_wb[w * 32 + lane];
        r_wb[w * 32 + lane] = run;
        run += c;
      }
      int inc = run;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int t2 = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += t2;
      }
      const int off = inc - run;
      r_off[lane] = off;
      // virtual experts: full chunks of CH first (expert order), then the partial chunks by size
      const int F = run / CH, rr = run - F * CH;
      if constexpr (RC >= 2048 && CH == 32) {
        constexpr int IMIN = RC > 2048 ? MS : 16;
        const bool attach = F > 0 && rr > IMIN;
        const int nA = F + (attach ? 1 : 0);
        int ainc = nA;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
          const int t2 = __shfl_up_sync(0xffffffffu, ainc, o);
          if (lane >= o) ainc += t2;
        }
        const int nAll = __shfl_sync(0xffffffffu, ainc, 31);
        for (int j = 0; j < nA; ++j)
          r_ve[ainc - nA + j] = lane | ((j < F ? CH : rr) << 8) | ((off + j * CH) << 16);
        const bool inB = rr > 0 && !attach;
        const int key = inB ? rr : 0;
        unsigned gt = 0u, eq = 0xffffffffu;
#pragma unroll
        for (int b = bits_for(CH - 1) - 1; b >= 0; --b) {
          const unsigned bb = __ballot_sync(0xffffffffu, (key >> b) & 1);
          if ((key >> b) & 1) eq &= bb;
          else { gt |= eq & bb; eq &= ~bb; }
        }
        const int pos = __popc(gt) + __popc(eq & lt);
        if (inB) r_ve[nAll + pos] = lane | (rr << 8) | ((off + F * CH) << 16);
        const unsigned partial = __ballot_sync(0xffffffffu, inB);
        const unsigned bigp = __ballot_sync(0xffffffffu, inB && rr > MS);
        if (lane == 0) r_misc[0] = (nAll + __popc(partial)) | ((nAll + __popc(bigp)) << 16);
      } else {
        int finc = F;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
          const int t2 = __shfl_up_sync(0xffffffffu, finc, o);
          if (lane >= o) finc += t2;
        }
        const int nF = __shfl_sync(0xffffffffu, finc, 31);
#pragma unroll 1
        for (int j = 0; j < F; ++j) r_ve[finc - F + j] = lane | (CH << 8) | ((off + j * CH) << 16);
        unsigned gt = 0u, eq = 0xffffffffu;
#pragma unroll
        for (int b = bits_for(CH - 1) - 1; b >= 0; --b) {
          const unsigned bb = __ballot_sync(0xffffffffu, (rr >> b) & 1);
          if ((rr >> b) & 1) eq &= bb;
          else { gt |= eq & bb; eq &= ~bb; }
        }
        const int pos = __popc(gt) + __popc(eq & lt);
        if (rr > 0) r_ve[nF + pos] = lane | (rr << 8) | ((off + F * CH) << 16);
        const unsigned partial = __ballot_sync(0xffffffffu, rr > 0);
        const unsigned bigp = __ballot_sync(0xffffffffu, rr > MS);
        if (lane == 0) r_misc[0] = (nF + __popc(partial)) | ((nF + __popc(bigp)) << 16);
      }
    }
    __syncthreads();
    // pass 2: slots
    const int base = r_off[lane] + r_wb[warp * 32 + lane];
    if constexpr (SIMPLE) {
      const int b = __shfl_sync(0xffffffffu, base, single_e & 31);
      const int slot = single_e != 255 ? b + single_rank : -1;
      if (slot >= 0) tok_by_slot[slot] = (short)(threadIdx.x >> 3);
      if (blockIdx.x == 0 && threadIdx.x < p.n_pairs) p.tok_slot[threadIdx.x] = slot;
    } else if constexpr (PER == 1) {
      if (warp * 32 < n4) {
        const int q = threadIdx.x;
        const int e4[4] = {v[0].x - p.ls, v[0].y - p.ls, v[0].z - p.ls, v[0].w - p.ls};
        int sl[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const bool loc = q < n4 && (unsigned)e4[k] < (unsigned)p.lc;
          const int b = __shfl_sync(0xffffffffu, base, e4[k] & 31);
          sl[k] = loc ? b + (int)((rk[k >> 1] >> (16 * (k & 1))) & 0xffffu) : -1;
          if (loc) tok_by_slot[sl[k]] = (short)(q >> 1);
        }
        if (blockIdx.x == 0 && q < n4) reinterpret_cast<int4*>(p.tok_slot)[q] = make_int4(sl[0], sl[1], sl[2], sl[3]);
      }
    } else {
      for (int g = 0; g < nloc; g += 32) {
        const int idx = g + lane;
        const int ent = idx < nloc ? wl[idx] : 0;
        const int b = __shfl_sync(0xffffffffu, base, (ent >> 13) & 31);
        if (idx < nloc) {
          const int pair = ent & 0x1fff, slot = b + (ent >> 18);
          tok_by_slot[slot] = (short)(pair >> 3);
          if (blockIdx.x == 0) p.tok_slot[pair] = slot;
        }
      }
    }
    __syncthreads();
  }
  const int ve=blockIdx.x/4, slice=blockIdx.x%4;
  if (ve >= (r_misc[0] & 0xffff)) return;
  const int v=r_ve[ve], m=(v>>8)&255, slot0=v>>16;
  if (m <= 8) return;
  __nv_bfloat16* dst = p.xp + (long long)ve * CH * KDIM;
  // Four CTAs share a virtual expert, with each copying 1024 K columns.
  for (int i=threadIdx.x; i<CH*(KDIM/4/8); i+=blockDim.x) {
    const int tok=i/(KDIM/4/8), col=slice*(KDIM/4)+(i%(KDIM/4/8))*8;
    uint4 vals=make_uint4(0,0,0,0);
    if (tok<m) {
      const int t=tok_by_slot[slot0+tok];
      vals=*reinterpret_cast<const uint4*>(p.x+(long long)t*KDIM+col);
    }
    const uint32_t q[4]={vals.x,vals.y,vals.z,vals.w};
#pragma unroll
    for(int j=0;j<4;++j)
      *reinterpret_cast<uint32_t*>(dst+native_b_offset<CH>(col+2*j,tok))=q[j];
  }
}

template <int RC>
void launch_route_pack(const FusedParams& p, cudaStream_t stream) {
  using L=FusedLayout<4,1,4,2,32,RC>;
  constexpr int BYTES=4*(32+5*32+5*L::RPER*128+4+L::MAXVE)+2*RC;
  auto kern=moe_route_pack<RC>;
  static bool initialized=false;
  if(!initialized) {
    cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,BYTES);
    initialized=true;
  }
  kern<<<L::MAXVE*4,160,BYTES,stream>>>(p);
}

// Persistent fused grouped GEMM. One block = NWN x NWK consumer warps + 1 producer warp.
// Routing first: every block derives the same tables in shared memory from the expert ids (local
// pairs grouped by expert in pair order into "slots"; experts split into virtual experts (ve) of at
// most CH tokens, largest first). Work items then come from one queue: gemm1 items (ve, NWN units),
// then gemm2 items; a gemm2 item waits until gemm1 has finished every unit of its ve. A stage holds
// KBS K blocks of the item's NWN units plus the tokens' activation rows for those K blocks (bulk
// TMA into an NST-deep ring). Consumer warp (wn, wk) owns unit wn and K blocks [wk * KPW, ...) of
// every stage; the NWK partial sums are reduced through shared memory at the end of an item.
// The last block to finish resets the workspace to zero for the next call.
template <int NWN, int NWK, int KBS, int NST, int CH, int NA, int RC>
__global__ void __launch_bounds__(FusedLayout<NWN, NWK, KBS, NST, CH, RC>::NWARPS * 32, FusedLayout<NWN, NWK, KBS, NST, CH, RC>::MINB)
moe_fused_kernel(const FusedParams p) {
  using L = FusedLayout<NWN, NWK, KBS, NST, CH, RC>;
  constexpr int NW = NWN * NWK;
  constexpr int NWARPS = L::NWARPS;
  constexpr bool REL = L::REL;
  constexpr bool NATIVE = RC >= 1024 && (NWN == 4 || NWN == 8) && NWK == 1 && CH == 32;
  constexpr bool DUAL_VE = NATIVE && NWN == 4 && RC >= 2048;
  constexpr int RQ = L::RQ;
  constexpr int WST = L::WST;                      // bytes per unit per stage
  constexpr int XSTRIDE = L::XSTRIDE;              // padded activation row in smem
  constexpr int XOFF = L::XOFF;
  constexpr int STAGE = L::STAGE;
  constexpr int S = NKB / KBS;                     // stages per item
  constexpr int KPW = KBS / NWK;
  constexpr int NT = L::NT;
  constexpr int NACC = L::NACC;
  constexpr int RPL = (CH + 31) / 32;              // activation rows per producer lane
  constexpr int IPV1 = UNITS1 / NWN, IPV2 = UNITS2 / NWN;
  constexpr int MAXVE = L::MAXVE;
  constexpr bool SPL = L::SPL;
  constexpr int SKB = L::SKB, XSTRIDE_S = L::XSTRIDE_S, MS = L::MS;
  constexpr int SS = NKB / SKB;                    // stages per split item
  static_assert(!SPL || (MS >= 1 && NKB % SKB == 0 && MS * XSTRIDE_S <= L::XBYTES), "split items");
  static_assert(KBS % NWK == 0 && NST <= 8, "config");
  static_assert(NA == 1 || NT == 1, "split accumulators only with one token tile");

  extern __shared__ __align__(128) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem);
  uint64_t* empty = full + NST;
  int4* imeta = reinterpret_cast<int4*>(smem + L::IMETA);
  float* red = reinterpret_cast<float*>(smem + L::RED);
  uint8_t* stages = smem + L::STAGES;
  int* r_off = reinterpret_cast<int*>(stages);                  // scratch: [32] first slot of each expert
  int* r_wb = r_off + 32;                                       // scratch: [NWARPS][32] per-warp counts / bases
  int* r_list = r_wb + NWARPS * 32;                             // scratch: [NWARPS][RPER * 128] local pairs
  int* r_misc = reinterpret_cast<int*>(smem + L::ROUTE);        // [0] number of ve
  int* r_ve = r_misc + 4;                                       // [MAXVE] expert | m << 8 | slot0 << 16
  short* tok_by_slot = reinterpret_cast<short*>(r_ve + MAXVE);  // [RC] token of each slot
  int* rq = reinterpret_cast<int*>(tok_by_slot + RC);           // [RQ] release ring: ve | round << 16
  int* rq_tail = r_misc + 1;                                    // entries claimed by consumers
  int* rq_head = r_misc + 2;                                    // entries published by the releaser
  int* n_exit = r_misc + 3;                                     // consumer warps finished

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int gid = lane >> 2, c4 = lane & 3;
#ifdef EVO_T2
  int t2n = 0, t2who = 0;
#endif
#ifdef MOE_TIMING
  long long* tim = reinterpret_cast<long long*>(p.ws + 8192) + blockIdx.x * 32;
  if (threadIdx.x == 0) tim[0] = gtime();
#endif
  if (threadIdx.x == 0) {
    for (int s = 0; s < NST; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], NW); }
    if constexpr (CH == 1) {
      r_misc[3] = 0;
      if constexpr (REL) {
        r_misc[1] = r_misc[2] = 0;
        for (int i = 0; i < RQ; ++i) rq[i] = 0;
      }
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      if (blockIdx.x == 0) {
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p.x), "r"(KDIM * 2) : "memory");
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p.tw), "r"(32u) : "memory");
      }
    } else {
      r_misc[1] = r_misc[2] = r_misc[3] = 0;
      for (int i = 0; i < RQ; ++i) rq[i] = 0;
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      // pull the hidden states into L2 while routing runs; gemm1 reads them first
      for (int r = blockIdx.x; r < p.M; r += gridDim.x) {
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p.x + (long long)r * KDIM), "r"(KDIM * 2) : "memory");
        if constexpr (RC < 1024)
          asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p.tw + r * 8), "r"(32u) : "memory");
      }
    }
  }

  // ---- routing (all warps) ----
#ifndef MOE_NO_ROUTE
  if constexpr (CH == 1) {
    if (warp == 0) {
      const int ep = lane < p.n_pairs ? p.ids[lane] - p.ls : 255;
      const bool loc = (unsigned)ep < (unsigned)p.lc;
      const unsigned mask = __ballot_sync(0xffffffffu, loc);
      const int slot = __popc(mask & ((1u << lane) - 1u));
      if (loc) r_ve[slot] = ep;
      if (blockIdx.x == 0 && lane < p.n_pairs) p.tok_slot[lane] = loc ? slot : -1;
      if (lane == 0) {
        const int n = __popc(mask);
        r_misc[0] = n | (n << 16);
      }
    }
    __syncthreads();
  } else {
    // Every thread keeps 4 * PER pairs in registers (all loads in flight at once: the ids come from
    // DRAM after a cold start); for each (j, k) a warp's 32 lanes hold one group of 32 pairs.
    constexpr int PER = L::RPER;
    constexpr bool SIMPLE = RC <= NWARPS * 32;
    const int n4 = p.n_pairs >> 2;
    int4 v[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) {
      const int q = threadIdx.x + j * NWARPS * 32;
      if constexpr (!SIMPLE)
        if (q < n4) v[j] = reinterpret_cast<const int4*>(p.ids)[q];
    }
    const unsigned lt = (1u << lane) - 1u;
    int cnt = 0;
    // PER == 1: rank every pair group straight from the registers (few groups per warp).
    // PER > 1: each warp first compacts its local pairs into a list in shared memory
    // (pair | e << 13), so the ranking below only costs per local pair.
    uint32_t rk[2] = {0u, 0u};                                  // PER == 1: ranks, 16 bits each
    int* wl = r_list + warp * (PER * 128);
    int nloc = 0;
    int single_e = 255, single_rank = 0;
    if constexpr (SIMPLE) {
      const int ep = threadIdx.x < p.n_pairs ? p.ids[threadIdx.x] - p.ls : 255;
      single_e = (unsigned)ep < (unsigned)p.lc ? ep : 255;
      unsigned mine, of_lane;
      expert_lanes(single_e, mine, of_lane, lane);
      single_rank = __popc(mine & lt);
      cnt = __popc(of_lane);
    } else if constexpr (PER == 1) {
      if (warp * 32 < n4) {
        const int q = threadIdx.x;
        const int e4[4] = {v[0].x - p.ls, v[0].y - p.ls, v[0].z - p.ls, v[0].w - p.ls};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int e = q < n4 && (unsigned)e4[k] < (unsigned)p.lc ? e4[k] : 255;
          unsigned mine, of_lane;
          expert_lanes(e, mine, of_lane, lane);
          const uint32_t r = (uint32_t)(__shfl_sync(0xffffffffu, cnt, e & 31) + __popc(mine & lt));
          rk[k >> 1] |= r << (16 * (k & 1));
          cnt += __popc(of_lane);
        }
      }
    } else {
      if (blockIdx.x == 0) {
#pragma unroll
        for (int j = 0; j < PER; ++j) {
          const int q = threadIdx.x + j * NWARPS * 32;
          if (q < n4) reinterpret_cast<int4*>(p.tok_slot)[q] = make_int4(-1, -1, -1, -1);
        }
      }
      const uint32_t wl_smem = smem_u32(wl);
#pragma unroll
      for (int j = 0; j < PER; ++j) {
        const int q = threadIdx.x + j * NWARPS * 32;
        if (j * NWARPS * 32 + warp * 32 < n4) {
          const int e4[4] = {v[j].x - p.ls, v[j].y - p.ls, v[j].z - p.ls, v[j].w - p.ls};
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const bool loc = q < n4 && (unsigned)e4[k] < (unsigned)p.lc;
            const unsigned lm = __ballot_sync(0xffffffffu, loc);
            sts32_if(loc, wl_smem + (uint32_t)(nloc + __popc(lm & lt)) * 4u, (4 * q + k) | (e4[k] << 13));
            nloc += __popc(lm);
          }
        }
      }
      __syncwarp();
      // pass 1: each local pair's rank among the warp's pairs of its expert; lane l counts expert l
      for (int g = 0; g < nloc; g += 32) {
        const int idx = g + lane;
        const int ent = idx < nloc ? wl[idx] : 0;
        const int e = idx < nloc ? (ent >> 13) & 31 : 255;
        unsigned mine, of_lane;
        expert_lanes(e, mine, of_lane, lane);
        const int r = __shfl_sync(0xffffffffu, cnt, e & 31) + __popc(mine & lt);
        if (idx < nloc) wl[idx] = ent | (r << 18);
        cnt += __popc(of_lane);
      }
    }
    r_wb[warp * 32 + lane] = cnt;
    __syncthreads();
    if (warp == 0) {
      int run = 0;
#pragma unroll
      for (int w = 0; w < NWARPS; ++w) {
        const int c = r_wb[w * 32 + lane];
        r_wb[w * 32 + lane] = run;
        run += c;
      }
      int inc = run;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int t2 = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += t2;
      }
      const int off = inc - run;
      r_off[lane] = off;
      // virtual experts: at NATIVE (RC >= 1024 && CH == 32), Dual-VE chunks of up to 64 tokens!
      const int F = (int)((unsigned)run / CH), rr = (int)((unsigned)run % CH);
      if constexpr (DUAL_VE) {
        constexpr int CH2 = 64;
        const int F2 = (int)((unsigned)run / CH2), rr2 = (int)((unsigned)run % CH2);
        const bool attach = F2 > 0 && rr2 > 32;
        const int nA = F2 + (attach ? 1 : 0);
        int ainc = nA;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
          const int t2 = __shfl_up_sync(0xffffffffu, ainc, o);
          if (lane >= o) ainc += t2;
        }
        const int nAll = __shfl_sync(0xffffffffu, ainc, 31);
        const int tag = (nA > 1 ? 0x80 : 0) | lane;
#pragma unroll 1
        for (int j = 0; j < nA; ++j)
          r_ve[ainc - nA + j] = tag | ((j < F2 ? CH2 : rr2) << 8) | ((off + j * CH2) << 16);
        const bool inB = rr2 > 0 && !attach;
        const int key = inB ? rr2 : 0;
        unsigned gt = 0u, eq = 0xffffffffu;
#pragma unroll
        for (int b = bits_for(CH2 - 1) - 1; b >= 0; --b) {
          const unsigned bb = __ballot_sync(0xffffffffu, (key >> b) & 1);
          if ((key >> b) & 1) eq &= bb;
          else { gt |= eq & bb; eq &= ~bb; }
        }
        const int pos = __popc(gt) + __popc(eq & lt);
        if (inB) r_ve[nAll + pos] = lane | (rr2 << 8) | ((off + F2 * CH2) << 16);
        const unsigned partial = __ballot_sync(0xffffffffu, inB);
        const unsigned bigp = __ballot_sync(0xffffffffu, inB && rr2 > MS);
        if (lane == 0) r_misc[0] = (nAll + __popc(partial)) | ((nAll + __popc(bigp)) << 16);
      } else {
        int finc = F;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
          const int t2 = __shfl_up_sync(0xffffffffu, finc, o);
          if (lane >= o) finc += t2;
        }
        const int nF = __shfl_sync(0xffffffffu, finc, 31);
        for (int j = 0; j < F; ++j) r_ve[finc - F + j] = lane | (CH << 8) | ((off + j * CH) << 16);
        unsigned gt = 0u, eq = 0xffffffffu;
#pragma unroll
        for (int b = bits_for(CH - 1) - 1; b >= 0; --b) {
          const unsigned bb = __ballot_sync(0xffffffffu, (rr >> b) & 1);
          if ((rr >> b) & 1) eq &= bb;
          else { gt |= eq & bb; eq &= ~bb; }
        }
        const int pos = __popc(gt) + __popc(eq & lt);
        if (rr > 0) r_ve[nF + pos] = lane | (rr << 8) | ((off + F * CH) << 16);
        const unsigned partial = __ballot_sync(0xffffffffu, rr > 0);
        const unsigned bigp = __ballot_sync(0xffffffffu, rr > MS);
        if (lane == 0) r_misc[0] = (nF + __popc(partial)) | ((nF + __popc(bigp)) << 16);
      }
    }
    __syncthreads();
    // pass 2: slots
    const int base = r_off[lane] + r_wb[warp * 32 + lane];
    if constexpr (SIMPLE) {
      const int b = __shfl_sync(0xffffffffu, base, single_e & 31);
      const int slot = single_e != 255 ? b + single_rank : -1;
      if (slot >= 0) tok_by_slot[slot] = (short)(threadIdx.x >> 3);
      if (blockIdx.x == 0 && threadIdx.x < p.n_pairs) p.tok_slot[threadIdx.x] = slot;
    } else if constexpr (PER == 1) {
      if (warp * 32 < n4) {
        const int q = threadIdx.x;
        const int e4[4] = {v[0].x - p.ls, v[0].y - p.ls, v[0].z - p.ls, v[0].w - p.ls};
        int sl[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const bool loc = q < n4 && (unsigned)e4[k] < (unsigned)p.lc;
          const int b = __shfl_sync(0xffffffffu, base, e4[k] & 31);
          sl[k] = loc ? b + (int)((rk[k >> 1] >> (16 * (k & 1))) & 0xffffu) : -1;
          if (loc) tok_by_slot[sl[k]] = (short)(q >> 1);
        }
        if (blockIdx.x == 0 && q < n4) reinterpret_cast<int4*>(p.tok_slot)[q] = make_int4(sl[0], sl[1], sl[2], sl[3]);
      }
    } else {
      for (int g = 0; g < nloc; g += 32) {
        const int idx = g + lane;
        const int ent = idx < nloc ? wl[idx] : 0;
        const int b = __shfl_sync(0xffffffffu, base, (ent >> 13) & 31);
        if (idx < nloc) {
          const int pair = ent & 0x1fff, slot = b + (ent >> 18);
          tok_by_slot[slot] = (short)(pair >> 3);
          if (blockIdx.x == 0) p.tok_slot[pair] = slot;
        }
      }
    }
    __syncthreads();
  }
#else
  if (blockIdx.x == 0)
    for (int i = threadIdx.x; i < p.n_pairs; i += blockDim.x) p.tok_slot[i] = -1;
  __syncthreads();
#endif
#ifdef MOE_TIMING
  if (threadIdx.x == 0) tim[1] = gtime();
#endif
#ifdef MOE_EMPTY_QUEUE
  const int n_ve = 0;
#else
  const int n_ve = r_misc[0] & 0xffff;
#endif
#ifdef MOE_NO_SPLIT_ITEMS
  const int n_big = n_ve;
#else
  const int n_big = SPL ? min(r_misc[0] >> 16, n_ve) : n_ve;   // ves [n_big, n_ve) have <= MS tokens
#endif
  // done1[ve * S + g]: finished gemm1 units among units [g * UPG, (g + 1) * UPG) of ve, which produce the
  // inter columns that stage g of the ve's gemm2 items reads
  int* done1 = p.ws + 4;
  constexpr int UPG = UNITS1 / S;
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    p.ws[-4] = 1 + n_ve * (S / 4);
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
  }

  if constexpr (NATIVE && NWN == 8) {
    const int wg_p = warp >> 2, w_p = warp & 3;
    uint32_t* s_pack = reinterpret_cast<uint32_t*>(stages + wg_p * 16384);
    const int n_pack_tot = n_big * S;
    for (int base_p = (int)blockIdx.x * 2; base_p < n_pack_tot; base_p += (int)gridDim.x * 2) {
      const int s_idx = base_p + wg_p;
      bool active = (warp < NW) && (s_idx < n_pack_tot);
      int ve = 0, ks = 0, m = 0, slot0 = 0;
      if (active) {
        ve = (int)((unsigned)s_idx / S);
        ks = (int)((unsigned)s_idx % S);
        const int v = r_ve[ve];
        m = (v >> 8) & 0xff;
        slot0 = v >> 16;
        if (m <= 8) active = false;
      }
      if (warp < NW) {
        if (active) {
          const int c4_p = (lane >> 1) & 3;
          const int seg_base = ((lane >> 3) << 3) | ((lane & 1) << 2);
          const int swz_mask = ((lane >> 3) << 1) | (lane & 1);
          uint32_t* sp_base = s_pack + seg_base * 128 + c4_p;
          const __nv_bfloat16* x_col = p.x + ks * 256 + lane * 8;
          const int u_end = (m > 16) ? 2 : 1;
          const int w_tok = (m > 16) ? (w_p * 8) : (w_p * 4);
#pragma unroll 1
          for (int u = 0; u < u_end; ++u) {
            uint4 v4[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const int tok = w_tok + u * 4 + k;
              v4[k] = make_uint4(0, 0, 0, 0);
              if (tok < m) {
                const int t = tok_by_slot[slot0 + tok];
                v4[k] = *reinterpret_cast<const uint4*>(x_col + (long long)t * KDIM);
              }
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const int tok = w_tok + u * 4 + k;
              uint32_t* sp = sp_base + (tok ^ swz_mask) * 4;
              sp[0] = v4[k].x;
              sp[128] = v4[k].y;
              sp[256] = v4[k].z;
              sp[384] = v4[k].w;
            }
          }
        }
        bar_sync(2, NW * 32);
        if (active) {
          const int ve_dst = 2 * ve;
          if (m > 24) {
            uint4* dst4 = reinterpret_cast<uint4*>(p.xp + (long long)ve_dst * (CH * KDIM) + ks * (KBS * CH * 64)) + w_p * 8 * 32 + lane;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const uint4* sp4 = reinterpret_cast<const uint4*>(s_pack) + (w_p * 8 + 4 * h) * 32 + (lane ^ (w_p * 2 + h));
#pragma unroll
              for (int j = 0; j < 4; ++j)
                dst4[(4 * h + j) * 32] = sp4[j * 32];
            }
          } else if (m > 16) {
            if (lane < 24) {
              uint4* dst4 = reinterpret_cast<uint4*>(p.xp + (long long)ve_dst * (CH * KDIM) + ks * (KBS * 24 * 64)) + w_p * 8 * 24 + lane;
#pragma unroll
              for (int h = 0; h < 2; ++h) {
                const uint4* sp4 = reinterpret_cast<const uint4*>(s_pack) + (w_p * 8 + 4 * h) * 32 + (lane ^ (w_p * 2 + h));
#pragma unroll
                for (int j = 0; j < 4; ++j)
                  dst4[(4 * h + j) * 24] = sp4[j * 32];
              }
            }
          } else {
            uint4* dst4 = reinterpret_cast<uint4*>(p.xp + (long long)ve_dst * (CH * KDIM) + ks * (KBS * 16 * 64)) + w_p * 8 * 16 + lane;
            const int sub_s = lane >> 4, tok = lane & 15;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const int s = w_p * 8 + j * 2 + sub_s;
              dst4[j * 32] = reinterpret_cast<const uint4*>(s_pack)[s * 32 + (tok ^ (s >> 2))];
            }
          }
        }
      }
      __syncthreads();
      if (active && w_p == 0 && lane == 0) {
        asm volatile("fence.proxy.async.global;" ::: "memory");
        red_release_add(done1 + s_idx, 1);
      }
    }
  } else if constexpr (NATIVE) {
    uint32_t* s_pack = reinterpret_cast<uint32_t*>(stages);
    const int n_pack_tot = (DUAL_VE ? 2 : 1) * n_big * S;
    for (int p_idx = (int)blockIdx.x; p_idx < n_pack_tot; p_idx += (int)gridDim.x) {
      const int sub = (DUAL_VE && p_idx >= n_big * S) ? 1 : 0;
      const int s_idx = sub ? (p_idx - n_big * S) : p_idx;
      const int ve = (int)((unsigned)s_idx / S), ks = (int)((unsigned)s_idx % S);
      const int v = r_ve[ve], m_tot = (v >> 8) & 0xff, slot0_base = v >> 16;
      if (sub == 1 && m_tot <= 32) break;
      if (m_tot > 8) {
        if (warp < NW) {
          const int c4_p = (lane >> 1) & 3;
          const int seg_base = ((lane >> 3) << 3) | ((lane & 1) << 2);
          const int swz_mask = ((lane >> 3) << 1) | (lane & 1);
          uint32_t* sp_base = s_pack + seg_base * 128 + c4_p;
          const __nv_bfloat16* x_col = p.x + ks * 256 + lane * 8;
          const int m = (sub == 0) ? (m_tot > 32 ? 32 : m_tot) : (m_tot - 32);
          const int slot0 = slot0_base + sub * 32;
          const int ve_dst = 2 * ve + sub;
          const int u_end = ((DUAL_VE && m_tot > 32) || m > 16) ? 2 : 1;
          const int w_tok = ((DUAL_VE && m_tot > 32) || m > 16) ? (warp * 8) : (warp * 4);
#pragma unroll 1
          for (int u = 0; u < u_end; ++u) {
            uint4 v4[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const int tok = w_tok + u * 4 + k;
              v4[k] = make_uint4(0, 0, 0, 0);
              if (tok < m) {
                const int t = tok_by_slot[slot0 + tok];
                v4[k] = *reinterpret_cast<const uint4*>(x_col + (long long)t * KDIM);
              }
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const int tok = w_tok + u * 4 + k;
              uint32_t* sp = sp_base + (tok ^ swz_mask) * 4;
              sp[0] = v4[k].x;
              sp[128] = v4[k].y;
              sp[256] = v4[k].z;
              sp[384] = v4[k].w;
            }
          }
          bar_sync(2, NW * 32);
          if ((DUAL_VE && m_tot > 32) || m > 24) {
            uint4* dst4 = reinterpret_cast<uint4*>(p.xp + (long long)ve_dst * (CH * KDIM) + ks * (KBS * CH * 64)) + warp * 8 * 32 + lane;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const uint4* sp4 = reinterpret_cast<const uint4*>(s_pack) + (warp * 8 + 4 * h) * 32 + (lane ^ (warp * 2 + h));
#pragma unroll
              for (int j = 0; j < 4; ++j)
                dst4[(4 * h + j) * 32] = sp4[j * 32];
            }
          } else if (m > 16) {
            if (lane < 24) {
              uint4* dst4 = reinterpret_cast<uint4*>(p.xp + (long long)ve_dst * (CH * KDIM) + ks * (KBS * 24 * 64)) + warp * 8 * 24 + lane;
#pragma unroll
              for (int h = 0; h < 2; ++h) {
                const uint4* sp4 = reinterpret_cast<const uint4*>(s_pack) + (warp * 8 + 4 * h) * 32 + (lane ^ (warp * 2 + h));
#pragma unroll
                for (int j = 0; j < 4; ++j)
                  dst4[(4 * h + j) * 24] = sp4[j * 32];
              }
            }
          } else {
            uint4* dst4 = reinterpret_cast<uint4*>(p.xp + (long long)ve_dst * (CH * KDIM) + ks * (KBS * 16 * 64)) + warp * 8 * 16 + lane;
            const int sub_s = lane >> 4, tok = lane & 15;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const int s = warp * 8 + j * 2 + sub_s;
              dst4[j * 32] = reinterpret_cast<const uint4*>(s_pack)[s * 32 + (tok ^ (s >> 2))];
            }
          }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
          asm volatile("fence.proxy.async.global;" ::: "memory");
          red_release_add(done1 + s_idx, (DUAL_VE && m_tot <= 32) ? 2 : 1);
        }
      }
    }
  }

  if (warp == NW && lane == 0) T2LOG(0, 0);
  if (warp == NW) {
    // producer warp
    const uint64_t pol_w = policy_evict_first();
    const uint64_t pol_x = policy_evict_last();
    constexpr int SPL_U = (NWN == 8) ? (UNITS2 / 2) : UNITS2;
    const int n1 = n_ve * IPV1, n2a = n_big * IPV2, ntot = n1 + n2a + (n_ve - n_big) * SPL_U;
    const uint32_t sm_full = smem_u32(full), sm_empty = smem_u32(empty), sm_stages = smem_u32(stages);
    struct PM { int ph, ve, ug, e, m, slot0, md, keep; int tok[RPL]; };
    auto load_meta = [&](int item) {
      PM mt;
      mt.ph = 0; mt.ve = 0; mt.ug = 0; mt.e = 0; mt.m = -1; mt.slot0 = 0; mt.md = 0; mt.keep = 0;
#pragma unroll
      for (int j = 0; j < RPL; ++j) mt.tok[j] = 0;
      if (item < ntot) {
        mt.ph = item >= n1 ? 1 : 0;
        const int it = mt.ph ? item - n1 : item;
        int v;
        if (SPL && it >= n2a && mt.ph) {
          // split gemm2 item: one unit
          const unsigned sit = (unsigned)(it - n2a);
          mt.md = 1;
          mt.ve = n_big + (int)(sit / SPL_U);
          mt.ug = (int)(sit % SPL_U);
          v = r_ve[mt.ve];
        } else {
          const unsigned uit = (unsigned)it;
          const int ve_raw = (int)(mt.ph ? (uit / IPV2) : (uit / IPV1));
          const int ug_raw = (int)(mt.ph ? (uit % IPV2) : (uit % IPV1));
          mt.ve = ve_raw;
          mt.ug = ug_raw;
          v = r_ve[ve_raw];
          if constexpr (DUAL_VE) {
            if (v & 0x80) {
              const int e_raw = v & 0xff;
              const int ipv = mt.ph ? IPV2 : IPV1;
              int ve0 = ve_raw, ve1 = ve_raw + 1;
              while (ve0 > 0 && (r_ve[ve0 - 1] & 0xff) == e_raw) --ve0;
              while (ve1 < n_big && (r_ve[ve1] & 0xff) == e_raw) ++ve1;
              const unsigned nA = (unsigned)(ve1 - ve0);
              const unsigned local_it = (unsigned)((ve_raw - ve0) * ipv + ug_raw);
              mt.ug = (int)(local_it / nA);
              const int rem = (int)(local_it % nA);
              mt.ve = ve0 + rem;
              mt.keep = rem + 1 < (int)nA;
              v = r_ve[mt.ve];
            }
          }
        }
        mt.e = p.ls + ((CH == 1) ? v : (v & (DUAL_VE ? 0x1f : 0xff)));
        mt.m = (CH == 1) ? 1 : ((v >> 8) & 0xff);
        mt.slot0 = (CH == 1) ? mt.ve : (v >> 16);
        if constexpr (CH > 1) {
          if (!(NATIVE && mt.m > 8)) {
#pragma unroll
            for (int j = 0; j < RPL; ++j) {
              const int r = lane + 32 * j;
              if (!mt.ph) mt.tok[j] = tok_by_slot[mt.slot0 + (r < mt.m ? r : 0)];
            }
          }
        }
      }
      return mt;
    };
    // the first item of every block is blockIdx.x; later ones are claimed one item ahead, so the
    // producer never waits on a claim
    int it = blockIdx.x;
    int pend = 0;
    if (NWK == 1 && CH == 16 && RC == 512 && lane == 0) pend = atomicAdd(p.ws, 1);
    int slot = 0;
    uint32_t soff = 0, rp = 0;
    bool primed = false;
    int n_issued = 0;
    unsigned g2_ready = 0u;   // gemm2 item: stages whose gemm1 counters were complete at its start
    while (true) {
      const PM cur = load_meta(it);
      if (cur.m < 0) {
        if constexpr (RC >= 1024) {
          if (lane == 0) {
            const int b = blockIdx.x;
            const int rem = p.n_pairs * 4 - b * 128;
            if (rem > 0) {
              const uint32_t bytes = (uint32_t)(rem < 128 ? rem : 128);
              asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"((const char*)p.tok_slot + b * 128), "r"(bytes) : "memory");
              asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"((const char*)p.tw + b * 128), "r"(bytes) : "memory");
            }

          }
        }
        if (primed) mbar_wait_a(sm_empty + slot * 8, rp ^ 1);
        if (lane == 0) {
          imeta[2 * slot] = make_int4(0, -1, 0, 0);
          mbar_arrive_a(sm_full + slot * 8);
          asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        }
        break;
      }
      const uint8_t* e_base = cur.ph ? p.w2 + (long long)cur.e * (UNITS2 * UNIT_BYTES)
                                     : p.w1 + (long long)cur.e * (UNITS1 * UNIT_BYTES);
      const uint8_t* wb = (NWN == 8)
          ? (!(SPL && cur.md) ? e_base + (long long)cur.ug * (8 * UNIT_BYTES)
                              : e_base + (long long)((cur.ug * 2) >> 2) * (4 * UNIT_BYTES) + (long long)((cur.ug * 2) & 3) * (4 * CHUNK))
          : ((CH == 1)
              ? e_base + (long long)cur.ug * WST
              : ((NWN == 4 && !(SPL && cur.md))
                  ? e_base + (long long)cur.ug * (4 * UNIT_BYTES)
                  : e_base + (long long)(cur.ug >> 2) * (4 * UNIT_BYTES) + (long long)(cur.ug & 3) * (4 * CHUNK)));
      const int akb = cur.md ? SKB : KBS;                            // K blocks per stage
      const int xstr = cur.md ? XSTRIDE_S : XSTRIDE;
      const int nst = cur.md ? SS : S;
      if (DUAL_VE && cur.m > 32) {
        const __nv_bfloat16* xb0 = (cur.ph ? p.inter : p.xp) + (long long)(2 * cur.ve + 0) * (CH * KDIM);
        const __nv_bfloat16* xb1 = (cur.ph ? p.inter : p.xp) + (long long)(2 * cur.ve + 1) * (CH * KDIM);
        constexpr uint32_t tx_h0 = (uint32_t)(4 * WST + 64 * 2 * 128);
        constexpr uint32_t tx_h1 = (uint32_t)(64 * 2 * 128);
        const int thr = cur.ph ? (UPG + 2) : 2;
        g2_ready = 0u;
        for (int ks = 0; ks < S; ++ks) {
          const uint32_t ph = (uint32_t)(ks & 1);
          // Half-stage 0 (slot 0)
          if (primed) mbar_wait_a(sm_empty + 0, ph ^ 1u);
          if (ks == 0 && lane == 0) {
            imeta[0] = make_int4(cur.e, cur.m, cur.slot0, cur.ug);
            imeta[1] = make_int4(0, cur.ph, cur.ve, cur.md);
          }
          if (lane == 0) {
            mbar_arrive_expect_tx_a(sm_full + 0, tx_h0);
            tma_load_a(sm_stages + (ks & 1) * STAGE, wb + (long long)ks * (4 * WST), 4 * WST, sm_full + 0, cur.keep ? pol_x : pol_w);
          }
          const unsigned need = 1u << ks;
          bool g_wait = (g2_ready & need) != need;
          if (g_wait) {
            for (;;) {
              g2_ready |= __ballot_sync(0xffffffffu, lane < S && !(g2_ready & (1u << lane)) && ld_acquire(done1 + cur.ve * S + lane) >= thr);
              if ((g2_ready & need) == need) break;
              __nanosleep(32);
            }
            asm volatile("fence.proxy.async.global;" ::: "memory");
          }
          if (lane == 0) {
            tma_load_a(sm_stages + 0 * STAGE + XOFF, xb0 + ks * (4 * 32 * 64), 2 * 32 * 128, sm_full + 0, pol_x);
            tma_load_a(sm_stages + 0 * STAGE + XOFF + 8192, xb1 + ks * (4 * 32 * 64), 2 * 32 * 128, sm_full + 0, pol_x);
          }
          // Half-stage 1 (slot 1)
          if (primed) mbar_wait_a(sm_empty + 8, ph ^ 1u);
          if (lane == 0) {
            mbar_arrive_expect_tx_a(sm_full + 8, tx_h1);
            tma_load_a(sm_stages + 1 * STAGE + XOFF, xb0 + ks * (4 * 32 * 64) + 2 * 32 * 64, 2 * 32 * 128, sm_full + 8, pol_x);
            tma_load_a(sm_stages + 1 * STAGE + XOFF + 8192, xb1 + ks * (4 * 32 * 64) + 2 * 32 * 64, 2 * 32 * 128, sm_full + 8, pol_x);
          }
          if (ks == S - EVO_CLAIM_AHEAD && lane == 0) pend = atomicAdd(p.ws, 1);
          primed = true;
        }
        slot = 0; soff = 0; rp = 0; primed = true;
      } else {
      const __nv_bfloat16* xb[RPL];
#pragma unroll
      const int b_ch = (cur.m + 7) & ~7;
      for (int j = 0; j < RPL; ++j)
        xb[j] = (NATIVE && cur.m > 8)
            ? ((cur.ph ? p.inter : p.xp) + (long long)(2 * cur.ve) * (CH * KDIM))
            : (cur.ph ? p.inter + (long long)((NATIVE ? (2 * cur.ve) * CH : cur.slot0) + (CH == 1 ? 0 : lane + 32 * j)) * KDIM
                      : (CH == 1 ? p.x : p.x + (long long)cur.tok[j] * KDIM));
#if EVO_KO & 4
      const uint32_t tx_bytes = (uint32_t)(NWN * WST);
#else
      const uint32_t tx_bytes = (uint32_t)(NWN * WST + ((CH == 1) ? 1 : ((NATIVE && cur.m > 8) ? b_ch : cur.m)) * akb * 128);
#endif
      for (int ks = 0; ks < nst; ++ks) {
        if (primed) mbar_wait_a(sm_empty + slot * 8, rp ^ 1);
        const uint32_t st = sm_stages + soff;
        if (ks == 0 && lane == 0) {
          if constexpr (CH == 1) {
            imeta[2 * slot] = make_int4(cur.e, cur.ph, cur.ve, cur.ug);
          } else {
            imeta[2 * slot] = make_int4(cur.e, cur.m, cur.slot0, cur.ug);
            imeta[2 * slot + 1] = make_int4(0, cur.ph, cur.ve, cur.md);
          }
        }
        if (lane == 0) {
          mbar_arrive_expect_tx_a(sm_full + slot * 8, tx_bytes);
        }
        if constexpr (NWN == 8) {
          if (!cur.md) {
            if (lane == 0) {
              tma_load_a(st, wb + (long long)ks * (4 * WST), 4 * WST, sm_full + slot * 8, (NATIVE && cur.keep) ? pol_x : pol_w);
              tma_load_a(st + 4 * WST, wb + 4 * UNIT_BYTES + (long long)ks * (4 * WST), 4 * WST, sm_full + slot * 8, (NATIVE && cur.keep) ? pol_x : pol_w);
            }
          } else {
            tma_load_4_elect(st, wb + (long long)ks * UNIT_BYTES, sm_full + slot * 8, pol_w);
            tma_load_4_elect(st + 4 * WST, wb + 4 * CHUNK + (long long)ks * UNIT_BYTES, sm_full + slot * 8, pol_w);
          }
        } else if constexpr (NWN == 4) {
          if (!cur.md) {
            if (lane == 0) tma_load_a(st, wb + (long long)ks * (4 * WST), 4 * WST, sm_full + slot * 8, (NATIVE && cur.keep) ? pol_x : pol_w);
          } else {
            tma_load_4_elect(st, wb + (long long)ks * UNIT_BYTES, sm_full + slot * 8, pol_w);
          }
        } else if constexpr (CH == 1) {
          if (lane == 0) tma_load_a(st, wb + (long long)ks * ((cur.ph ? UNITS2 : UNITS1) * WST), WST, sm_full + slot * 8, pol_w);
        } else {
          tma_load_4_elect(st, wb + (long long)ks * UNIT_BYTES, sm_full + slot * 8, pol_w);
        }
        if (cur.ph || (NATIVE && cur.m > 8)) {
          const int g0 = cur.md ? ks * (NWN == 8 ? 4 : NWN) : ks, gn = cur.md ? (NWN == 8 ? 4 : NWN) : 1;
          const int thr = cur.ph ? ((NATIVE && cur.m > 8) ? (UPG + (DUAL_VE ? 2 : 1)) : UPG) : (DUAL_VE ? 2 : 1);
          bool g_wait = false;
          const unsigned need = ((1u << gn) - 1u) << g0;
          if (ks == 0) g2_ready = 0u;
          g_wait = (g2_ready & need) != need;
          if (g_wait) {
            for (;;) {
              g2_ready |= __ballot_sync(0xffffffffu, lane < S && !(g2_ready & (1u << lane)) && ld_acquire(done1 + cur.ve * S + lane) >= thr);
              if ((g2_ready & need) == need) break;
              __nanosleep(32);
            }
          }
          if (g_wait) asm volatile("fence.proxy.async.global;" ::: "memory");
        }
        if (NATIVE && cur.m > 8) {
          if (lane == 0)
            tma_load_a(st + XOFF, xb[0] + ks * (KBS * b_ch * 64), KBS * b_ch * 128, sm_full + slot * 8, pol_x);
        } else if constexpr (CH == 1) {
          if (lane == 0)
            tma_load_a(st + XOFF, xb[0] + ks * (KBS * 64), KBS * 128, sm_full + slot * 8, pol_x);
        } else {
#pragma unroll
          for (int j = 0; j < RPL; ++j) {
            const int r = lane + 32 * j;
            if (r < cur.m)
              tma_load_a(st + XOFF + r * xstr, xb[j] + ks * akb * 64, akb * 128, sm_full + slot * 8, pol_x);
          }
        }
        if (!(NWK == 1 && CH == 16 && RC == 512) && ks == (nst > EVO_CLAIM_AHEAD ? nst - EVO_CLAIM_AHEAD : (RC == 1024 ? 2 : (RC == 2048 ? 3 : 0))) && lane == 0) pend = atomicAdd(p.ws, 1);
        if (++slot == NST) { slot = 0; soff = 0; rp ^= 1; primed = true; } else soff += STAGE;
      }
      }
      it = (int)gridDim.x + __shfl_sync(0xffffffffu, pend, 0);
      if (NWK == 1 && CH == 16 && RC == 512 && lane == 0) pend = atomicAdd(p.ws, 1);
    }
  } else if (REL && warp == NW + 1) {
    // releaser: publishes finished gemm1 unit groups (done1[ve] += 1) for the gemm2 producers. A
    // gpu-scope release waits ~2 us under full HBM load until earlier stores are acknowledged, so it
    // happens here, once per batch (fence + relaxed adds), instead of stalling a consumer warp. The
    // consumers' stores are covered through their cta-scope release of the ring entry (cumulativity).
    if (lane == 0) {
      unsigned h = 0;
      for (;;) {
        const bool fin = ld_acquire_cta(n_exit) == NW;
        const int e0 = ld_acquire_cta(rq + (h & (RQ - 1)));
        if (((unsigned)e0 >> 16) == (h / RQ) + 1u) {
          ++h;
          const int e1 = ld_acquire_cta(rq + (h & (RQ - 1)));
          red_release_add(done1 + (e0 & 0xffff), 1);
          if (((unsigned)e1 >> 16) == (h / RQ) + 1u) {
            red_relaxed_add(done1 + (e1 & 0xffff), 1);
            ++h;
          }
          st_release_cta(rq_head, (int)h);
        } else if (fin) {
          break;
        } else {
          __nanosleep(64);
        }
      }
    }
  } else {
    // consumer warps
    const int wn = warp % NWN, wk = warp / NWN;
    constexpr int NA_ = DUAL_VE ? 2 : NA;
    float acc[NA_][2][NT][4];
#pragma unroll
    for (int a = 0; a < NA; ++a)
#pragma unroll
      for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int n = 0; n < NT; ++n)
#pragma unroll
          for (int i = 0; i < 4; ++i) acc[a][t][n][i] = 0.f;

    const uint32_t sm_full = smem_u32(full), sm_empty = smem_u32(empty), sm_stages = smem_u32(stages);
    const uint32_t wq0 = sm_stages + wn * WST + (wk * KPW) * CHUNK + lane * 16;
    const uint32_t ws0 = sm_stages + wn * WST + (wk * KPW) * CHUNK + SC_LANE_OFF(lane);
    const int xrow = CH >= 8 ? gid : (gid < CH ? gid : 0);
    const uint32_t xa0 = sm_stages + XOFF + xrow * XSTRIDE + (wk * KPW) * 128 + c4 * 32;
    int slot = 0;
    uint32_t soff = 0, phase = 0;
    int item_parity = 0, rq_i = 0, rq_h = 0;
    float nwv[2][2];   // gemm2: 1 + post_norm_w of this lane's 4 output rows, loaded at the item's start
    float gsv = 0.f;   // the item's global scale, loaded at its start
#ifdef MOE_TIMING
    int n_items = 0;
#endif
    for (;;) {
      mbar_wait_a(sm_full + ((CH == 32) ? 0u : (uint32_t)(slot * 8)), (CH == 32) ? 0u : phase);
      if (warp == 0 && lane == 0) T2LOG(1, 2LL << 40);
#ifdef MOE_TIMING
      if (warp == 0 && lane == 0 && tim[4] == 0) tim[4] = gtime();
#endif
      const int4 im = imeta[(CH == 32) ? 0 : (2 * slot)];
      const int4 im2 = (CH == 1) ? im : imeta[(CH == 32) ? 1 : (2 * slot + 1)];
      const int e = im.x, slot0 = im.z, ug = im.w;
      const int gph = im2.y, ve = im2.z, md = SPL ? im2.w : 0;
      if (im.y < 0) {
#ifdef MOE_TIMING
        if (warp == 0 && lane == 0) tim[5] = gtime();
#endif
        __syncwarp();
        if (lane == 0) red_release_cta_add(n_exit, 1);
        break;
      }
      const int m = (CH == 1) ? 1 : im.y;
      const bool epi_w = wk == 0 && !(SPL && md && (NWN == 8 ? (wn & 3) > 0 : wn > 0));
      if (epi_w) gsv = __ldg((gph ? p.gs2 : p.gs1) + e);
      if (gph == 1 && epi_w) {
        const int r0 = (md ? (NWN == 8 ? (ug * 2 + (wn >> 2)) : ug) : ug * NWN + wn) * 32 + gid;
#pragma unroll
        for (int t = 0; t < 2; ++t)
#pragma unroll
          for (int h = 0; h < 2; ++h) nwv[t][h] = __ldg(p.nw + r0 + t * 16 + h * 8);
      }
      float* accp = &acc[0][0][0][0];
      // The item's stages, specialized per token-tile count: one switch per item, so nothing merges
      // inside the stage loop (per-stage merges cost register moves of the untouched accumulators).
      // Split items (m <= MS <= 8) run the one-tile code, which does not use the row stride; only
      // their activation address differs (rows XSTRIDE_S apart, warp wn's K blocks of the stage).
      const int nst = md ? SS : S;
      const int nta = (SPL && md) ? 1 : (m + 7) >> 3;
      const uint32_t xb0 = (SPL && md) ? sm_stages + XOFF + (gid < MS ? gid : 0) * XSTRIDE_S + (((NWN == 8 ? (wn & 3) : wn) * KBS)) * 128 + c4 * 32 : xa0;
      auto item_stages = [&](auto ntac) {
        constexpr int NTA_ = decltype(ntac)::value;
        const int nst_ = (NATIVE && NTA_ > 1) ? S : nst;
        const uint32_t xbase = (NATIVE && NTA_ > 1) ? xa0 : xb0;
        if constexpr (NATIVE && NTA_ >= 2 && EVO_PIPE) {
          // software-pipelined: the next K block is dequantized while this K block's wgmmas run
          static_assert(KPW % 2 == 0, "EVO_PIPE needs an even number of K blocks per warp and stage");
          constexpr int B_CH = NTA_ * 8;
          uint32_t sw = lds_sc(ws0);
          uint4 q[2] = {lds128(wq0), lds128(wq0 + 512)};
          uint32_t a[2][2][4][4];
          auto dq = [&](uint32_t (&d)[2][4][4]) {
#pragma unroll
            for (int t = 0; t < 2; ++t) {
              const uint32_t s_lo = scale_j(sw, 2 * t);
              const uint32_t s_hi = scale_j(sw, 2 * t + 1);
              d[t][0][0] = hmul2(ext0(q[t].x), s_lo); d[t][0][1] = hmul2(ext0(q[t].z), s_hi);
              d[t][0][2] = hmul2(ext3(q[t].x), s_lo); d[t][0][3] = hmul2(ext3(q[t].z), s_hi);
              d[t][1][0] = hmul2(ext6(q[t].x), s_lo); d[t][1][1] = hmul2(ext6(q[t].z), s_hi);
              d[t][1][2] = hmul2(extL(q[t].x), s_lo); d[t][1][3] = hmul2(extL(q[t].z), s_hi);
              d[t][2][0] = hmul2(ext0(q[t].y), s_lo); d[t][2][1] = hmul2(ext0(q[t].w), s_hi);
              d[t][2][2] = hmul2(ext3(q[t].y), s_lo); d[t][2][3] = hmul2(ext3(q[t].w), s_hi);
              d[t][3][0] = hmul2(ext6(q[t].y), s_lo); d[t][3][1] = hmul2(ext6(q[t].w), s_hi);
              d[t][3][2] = hmul2(extL(q[t].y), s_lo); d[t][3][3] = hmul2(extL(q[t].w), s_hi);
            }
          };
          dq(a[0]);
          for (int ks = 0; ks < S; ++ks) {
            const uint32_t s = (uint32_t)(ks & 1), so = s * STAGE;
            const uint32_t u_stage = __shfl_sync(0xffffffffu, sm_stages + so, 0);
            const uint64_t desc_base = uint64_t((u_stage + XOFF) >> 4) | (uint64_t(B_CH) << 16) | (uint64_t(8) << 32);
#pragma unroll
            for (int kk = 0; kk < KPW; ++kk) {
              asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
              for (int k16 = 0; k16 < 4; ++k16) {
                const uint64_t desc = desc_base + (kk * 8 + k16 * 2) * B_CH;
#pragma unroll
                for (int t = 0; t < 2; ++t) wg_mma<NTA_ * 8>(accp + t * NT * 4, a[kk & 1][t][k16], desc);
              }
              asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
              bool more = true;
              if (kk + 1 < KPW) {
                sw = lds_sc(ws0 + so + (kk + 1) * CHUNK);
                q[0] = lds128(wq0 + so + (kk + 1) * CHUNK);
                q[1] = lds128(wq0 + so + (kk + 1) * CHUNK + 512);
              } else if (ks + 1 < S) {
                const uint32_t s_nx = s ^ 1u, so_nx = s_nx * STAGE, ph_nx = (uint32_t)(((ks + 1) >> 1) & 1);
                mbar_wait_a(sm_full + s_nx * 8, ph_nx);
                if (warp == 0 && lane == 0) T2LOG(1, (3LL << 40) | (ks + 1));
                sw = lds_sc(ws0 + so_nx);
                q[0] = lds128(wq0 + so_nx);
                q[1] = lds128(wq0 + so_nx + 512);
              } else {
                more = false;
              }
              if (more) dq(a[(kk + 1) & 1]);
              asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
              for (int t = 0; t < 2; ++t)
#pragma unroll
                for (int k16 = 0; k16 < 4; ++k16)
#pragma unroll
                  for (int r = 0; r < 4; ++r) asm volatile("" : "+r"(a[kk & 1][t][k16][r]));
            }
            __syncwarp();
#ifndef MOE_SKIP_EPI
            const bool hold_epi = !gph && (ks + 1 == S);
#else
            const bool hold_epi = false;
#endif
            if (lane == 0 && !hold_epi) mbar_arrive_a(sm_empty + s * 8);
          }
        } else if constexpr (NATIVE && NTA_ >= 2) {
          constexpr int B_CH = NTA_ * 8;
          uint32_t sw = lds_sc(ws0);
          uint4 q[2] = {lds128(wq0), lds128(wq0 + 512)};
          for (int ks = 0; ks < S; ++ks) {
            const uint32_t s = (uint32_t)(ks & 1), so = s * STAGE;
            const uint32_t u_stage = __shfl_sync(0xffffffffu, sm_stages + so, 0);
            const uint64_t desc_base = uint64_t((u_stage + XOFF) >> 4) | (uint64_t(B_CH) << 16) | (uint64_t(8) << 32);
#pragma unroll
            for (int kk = 0; kk < KPW; ++kk) {
              uint32_t a[2][4][4];
#if EVO_KO & 1
#pragma unroll
              for (int t = 0; t < 2; ++t) {
                a[t][0][0] = q[t].x; a[t][0][1] = q[t].z; a[t][0][2] = q[t].x; a[t][0][3] = q[t].z;
                a[t][1][0] = q[t].y; a[t][1][1] = q[t].w; a[t][1][2] = q[t].y; a[t][1][3] = q[t].w;
                a[t][2][0] = q[t].x ^ sw; a[t][2][1] = q[t].z; a[t][2][2] = q[t].x; a[t][2][3] = q[t].z;
                a[t][3][0] = q[t].y; a[t][3][1] = q[t].w; a[t][3][2] = q[t].y; a[t][3][3] = q[t].w;
              }
              if (false)
#endif
#pragma unroll
              for (int t = 0; t < 2; ++t) {
                const uint32_t s_lo = scale_j(sw, 2 * t);
                const uint32_t s_hi = scale_j(sw, 2 * t + 1);
                a[t][0][0] = hmul2(ext0(q[t].x), s_lo); a[t][0][1] = hmul2(ext0(q[t].z), s_hi);
                a[t][0][2] = hmul2(ext3(q[t].x), s_lo); a[t][0][3] = hmul2(ext3(q[t].z), s_hi);
                a[t][1][0] = hmul2(ext6(q[t].x), s_lo); a[t][1][1] = hmul2(ext6(q[t].z), s_hi);
                a[t][1][2] = hmul2(extL(q[t].x), s_lo); a[t][1][3] = hmul2(extL(q[t].z), s_hi);
                a[t][2][0] = hmul2(ext0(q[t].y), s_lo); a[t][2][1] = hmul2(ext0(q[t].w), s_hi);
                a[t][2][2] = hmul2(ext3(q[t].y), s_lo); a[t][2][3] = hmul2(ext3(q[t].w), s_hi);
                a[t][3][0] = hmul2(ext6(q[t].y), s_lo); a[t][3][1] = hmul2(ext6(q[t].w), s_hi);
                a[t][3][2] = hmul2(extL(q[t].y), s_lo); a[t][3][3] = hmul2(extL(q[t].w), s_hi);
              }
              asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#if EVO_KO & 2
#pragma unroll
              for (int k16 = 0; k16 < 4; ++k16)
#pragma unroll
                for (int t = 0; t < 2; ++t) accp[t * NT * 4] += __uint_as_float(a[t][k16][0] ^ a[t][k16][1] ^ a[t][k16][2] ^ a[t][k16][3]) * 1e-30f;
#else
#pragma unroll
              for (int k16 = 0; k16 < 4; ++k16) {
                const uint64_t desc = desc_base + (kk * 8 + k16 * 2) * B_CH;
#pragma unroll
                for (int t = 0; t < 2; ++t) wg_mma<NTA_ * 8>(accp + t * NT * 4, a[t][k16], desc);
              }
#endif
              asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
              if (kk + 1 < KPW) {
                sw = lds_sc(ws0 + so + (kk + 1) * CHUNK);
                q[0] = lds128(wq0 + so + (kk + 1) * CHUNK);
                q[1] = lds128(wq0 + so + (kk + 1) * CHUNK + 512);
              } else if (ks + 1 < S) {
                const uint32_t s_nx = s ^ 1u, so_nx = s_nx * STAGE, ph_nx = (uint32_t)(((ks + 1) >> 1) & 1);
                mbar_wait_a(sm_full + s_nx * 8, ph_nx);
                if (warp == 0 && lane == 0) T2LOG(1, (3LL << 40) | (ks + 1));
                sw = lds_sc(ws0 + so_nx);
                q[0] = lds128(wq0 + so_nx);
                q[1] = lds128(wq0 + so_nx + 512);
              }
              asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
              for (int t = 0; t < 2; ++t)
#pragma unroll
                for (int k16 = 0; k16 < 4; ++k16)
#pragma unroll
                  for (int r = 0; r < 4; ++r) asm volatile("" : "+r"(a[t][k16][r]));
            }
            __syncwarp();
#ifndef MOE_SKIP_EPI
            const bool hold_epi = !gph && (ks + 1 == S);
#else
            const bool hold_epi = false;
#endif
            if (lane == 0 && !hold_epi) mbar_arrive_a(sm_empty + s * 8);
          }
        } else if constexpr (CH == 32) {
          for (int ks = 0; ks < nst_; ++ks) {
            const uint32_t s = (uint32_t)(ks & 1), so = s * STAGE, ph = (uint32_t)((ks >> 1) & 1);
            if (ks > 0) { mbar_wait_a(sm_full + s * 8, ph); if (warp == 0 && lane == 0) T2LOG(1, (3LL << 40) | ks); }
#ifndef MOE_SKIP_COMPUTE
            run_stage<NT, NTA_, NA, KPW, XSTRIDE>(accp, wq0 + so, ws0 + so, xbase + so);
#endif
            __syncwarp();
            if (lane == 0) mbar_arrive_a(sm_empty + s * 8);
          }
        } else {
          for (int ks = 0; ks < nst_; ++ks) {
            if (ks > 0) { mbar_wait_a(sm_full + slot * 8, phase); if (warp == 0 && lane == 0) T2LOG(1, (3LL << 40) | ks); }
#ifndef MOE_SKIP_COMPUTE
            run_stage<NT, NTA_, NA, KPW, XSTRIDE>(accp, wq0 + soff, ws0 + soff, xbase + soff);
#endif
            __syncwarp();
            if (lane == 0) mbar_arrive_a(sm_empty + slot * 8);
            if (++slot == NST) { slot = 0; soff = 0; phase ^= 1; } else soff += STAGE;
          }
        }
      };
      auto dual_item_stages = [&]() {
        if constexpr (DUAL_VE) {
#pragma unroll
          for (int i = NACC; i < 2 * NACC; ++i) accp[i] = 0.f;
          constexpr int B_CH0 = 32;
          uint32_t sw = lds_sc(ws0);
          uint4 q[2] = {lds128(wq0), lds128(wq0 + 512)};
          for (int ks = 0; ks < S; ++ks) {
            const uint32_t sw_s = (uint32_t)(ks & 1), swo = sw_s * STAGE;
            const uint32_t ph = (uint32_t)(ks & 1);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              if (h == 1) mbar_wait_a(sm_full + 8, ph);
              const uint32_t u_xstage = __shfl_sync(0xffffffffu, sm_stages + h * STAGE + XOFF, 0);
              const uint64_t desc_base0 = uint64_t(u_xstage >> 4) | (uint64_t(B_CH0) << 16) | (uint64_t(8) << 32);
#pragma unroll
              for (int kk_sub = 0; kk_sub < 2; ++kk_sub) {
                const int kk = h * 2 + kk_sub;
                uint32_t a[2][4][4];
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                  const uint32_t s_lo = scale_j(sw, 2 * t);
                  const uint32_t s_hi = scale_j(sw, 2 * t + 1);
                  a[t][0][0] = hmul2(ext0(q[t].x), s_lo); a[t][0][1] = hmul2(ext0(q[t].z), s_hi);
                  a[t][0][2] = hmul2(ext3(q[t].x), s_lo); a[t][0][3] = hmul2(ext3(q[t].z), s_hi);
                  a[t][1][0] = hmul2(ext6(q[t].x), s_lo); a[t][1][1] = hmul2(ext6(q[t].z), s_hi);
                  a[t][1][2] = hmul2(extL(q[t].x), s_lo); a[t][1][3] = hmul2(extL(q[t].z), s_hi);
                  a[t][2][0] = hmul2(ext0(q[t].y), s_lo); a[t][2][1] = hmul2(ext0(q[t].w), s_hi);
                  a[t][2][2] = hmul2(ext3(q[t].y), s_lo); a[t][2][3] = hmul2(ext3(q[t].w), s_hi);
                  a[t][3][0] = hmul2(ext6(q[t].y), s_lo); a[t][3][1] = hmul2(ext6(q[t].w), s_hi);
                  a[t][3][2] = hmul2(extL(q[t].y), s_lo); a[t][3][3] = hmul2(extL(q[t].w), s_hi);
                }
                asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
                for (int k16 = 0; k16 < 4; ++k16) {
                  const uint64_t desc0 = desc_base0 + (kk_sub * 8 + k16 * 2) * B_CH0;
#pragma unroll
                  for (int t = 0; t < 2; ++t) {
                    wg_mma<32>(accp + t * NT * 4, a[t][k16], desc0);
                    wg_mma<32>(accp + NACC + t * NT * 4, a[t][k16], desc0 + 512);
                  }
                }
                asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
                if (kk + 1 < KPW) {
                  sw = lds_sc(ws0 + swo + (kk + 1) * CHUNK);
                  q[0] = lds128(wq0 + swo + (kk + 1) * CHUNK);
                  q[1] = lds128(wq0 + swo + (kk + 1) * CHUNK + 512);
                } else if (ks + 1 < S) {
                  const uint32_t s_nx = sw_s ^ 1u, swo_nx = s_nx * STAGE, ph_nx = (uint32_t)((ks + 1) & 1);
                  mbar_wait_a(sm_full + 0, ph_nx);
                  sw = lds_sc(ws0 + swo_nx);
                  q[0] = lds128(wq0 + swo_nx);
                  q[1] = lds128(wq0 + swo_nx + 512);
                }
                asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
                for (int t = 0; t < 2; ++t)
#pragma unroll
                  for (int k16 = 0; k16 < 4; ++k16)
#pragma unroll
                    for (int r = 0; r < 4; ++r) asm volatile("" : "+r"(a[t][k16][r]));
              }
              __syncwarp();
              const bool hold_epi = !gph && (ks + 1 == S) && (h == 1);
              if (lane == 0 && !hold_epi) mbar_arrive_a(sm_empty + h * 8);
            }
          }
        }
      };
      using I1 = std::integral_constant<int, 1>;
      using I2 = std::integral_constant<int, NT >= 2 ? 2 : 1>;
      using I3 = std::integral_constant<int, NT >= 3 ? 3 : 1>;
      using I4 = std::integral_constant<int, NT >= 4 ? 4 : 1>;
      using IN = std::integral_constant<int, NT>;
      if constexpr (DUAL_VE) {
        if (m > 32) {
          dual_item_stages();
        } else {
          switch (nta) {
            case 1: item_stages(I1{}); break;
            case 2: item_stages(I2{}); break;
            case 3: item_stages(I3{}); break;
            default: item_stages(IN{}); break;
          }
        }
      } else if constexpr (NT >= 4) {
        switch (nta) {
          case 1: item_stages(I1{}); break;
          case 2: item_stages(I2{}); break;
          case 3: item_stages(I3{}); break;
          default: item_stages(IN{}); break;
        }
      } else if constexpr (NT >= 2) {
        if (nta <= 1) item_stages(I1{}); else item_stages(IN{});
      } else {
        item_stages(I1{});
      }

      {
        if (NA > 1) {
#pragma unroll
          for (int a = 1; a < NA; ++a)
#pragma unroll
            for (int i = 0; i < NACC; ++i) { accp[i] += accp[a * NACC + i]; accp[a * NACC + i] = 0.f; }
        }
        bool do_epi = true;
        if (SPL && md) {
          if constexpr (NWN == 8) {
            const int wg = wn >> 2, w_loc = wn & 3;
            float4* red_s = reinterpret_cast<float4*>((RC >= 1024) ? reinterpret_cast<float*>(tok_by_slot) : red) + wg * 3 * 2 * 32;
            if (w_loc > 0) {
              float4* r = red_s + (w_loc - 1) * 2 * 32 + lane;
#pragma unroll
              for (int t = 0; t < 2; ++t)
                r[t * 32] = *reinterpret_cast<const float4*>(&acc[0][t][0][0]);
            }
            bar_sync(1, NW * 32);
            do_epi = w_loc == 0;
            if (do_epi) {
#pragma unroll
              for (int w2 = 1; w2 < 4; ++w2) {
                const float4* r2 = red_s + (w2 - 1) * 2 * 32 + lane;
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                  const float4 v = r2[t * 32];
                  acc[0][t][0][0] += v.x; acc[0][t][0][1] += v.y;
                  acc[0][t][0][2] += v.z; acc[0][t][0][3] += v.w;
                }
              }
            }
          } else {
            float4* red_s = reinterpret_cast<float4*>(L::RSPL_ALIAS ? reinterpret_cast<float*>(tok_by_slot) : red);
            if (wn > 0) {
              float4* r = red_s + (wn - 1) * 2 * 32 + lane;
#pragma unroll
              for (int t = 0; t < 2; ++t)
                r[t * 32] = *reinterpret_cast<const float4*>(&acc[0][t][0][0]);
            }
            bar_sync(1, NW * 32);
            do_epi = wn == 0;
            if (do_epi) {
#pragma unroll
              for (int w2 = 1; w2 < NWN; ++w2) {
                const float4* r2 = red_s + (w2 - 1) * 2 * 32 + lane;
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                  const float4 v = r2[t * 32];
                  acc[0][t][0][0] += v.x; acc[0][t][0][1] += v.y;
                  acc[0][t][0][2] += v.z; acc[0][t][0][3] += v.w;
                }
              }
            }
          }
        } else if (NWK > 1) {
          const int buf = item_parity;
          item_parity ^= 1;
          constexpr int NR = NWN * (NWK - 1);
          if constexpr (NWK <= 4) {
            constexpr int NACC4 = NACC / 4;
            float4* red4 = reinterpret_cast<float4*>(red);
            if (wk > 0) {
              float4* r = red4 + ((buf * NR + wn * (NWK - 1) + wk - 1) * NACC4) * 32 + lane;
#pragma unroll
              for (int i = 0; i < NACC4; ++i) r[i * 32] = reinterpret_cast<const float4*>(accp)[i];
            }
            bar_sync(1 + wn, NWK * 32);
            do_epi = wk == 0;
            if (do_epi) {
#pragma unroll
              for (int w2 = 1; w2 < NWK; ++w2) {
                const float4* r2 = red4 + ((buf * NR + wn * (NWK - 1) + w2 - 1) * NACC4) * 32 + lane;
#pragma unroll
                for (int i = 0; i < NACC4; ++i) {
                  const float4 v = r2[i * 32];
                  accp[4 * i + 0] += v.x; accp[4 * i + 1] += v.y;
                  accp[4 * i + 2] += v.z; accp[4 * i + 3] += v.w;
                }
              }
            }
          } else if constexpr (CH == 1) {
            float4* red4 = reinterpret_cast<float4*>(red);
            if (wk > 0 && c4 == 0) {
              red4[(buf * NR + wn * (NWK - 1) + wk - 1) * 8 + gid] =
                  make_float4(acc[0][0][0][0], acc[0][0][0][2], acc[0][1][0][0], acc[0][1][0][2]);
            }
            bar_sync(1 + wn, NWK * 32);
            do_epi = wk == 0;
            if (do_epi && c4 == 0) {
              const float4* r2 = red4 + (buf * NR + wn * (NWK - 1)) * 8 + gid;
#pragma unroll
              for (int w2 = 0; w2 < NWK - 1; ++w2) {
                const float4 v = r2[w2 * 8];
                acc[0][0][0][0] += v.x; acc[0][0][0][2] += v.y;
                acc[0][1][0][0] += v.z; acc[0][1][0][2] += v.w;
              }
            }
          } else {
            if (wk > 0) {
              float* r = red + ((buf * NR + wn * (NWK - 1) + wk - 1) * NACC) * 32 + lane;
#pragma unroll
              for (int i = 0; i < NACC; ++i) r[i * 32] = accp[i];
            }
            bar_sync(1 + wn, NWK * 32);
            do_epi = wk == 0;
            if (do_epi) {
#pragma unroll
              for (int w2 = 1; w2 < NWK; ++w2) {
                const float* r2 = red + ((buf * NR + wn * (NWK - 1) + w2 - 1) * NACC) * 32 + lane;
#pragma unroll
                for (int i = 0; i < NACC; ++i) accp[i] += r2[i * 32];
              }
            }
          }
        }
#ifdef MOE_SKIP_EPI
        if (do_epi && gph == 0) {
          __syncwarp();
          if (lane == 0) atomicAdd(done1 + ve * S + (ug * NWN + wn) / UPG, 1);
        }
        if (false) {
#else
        if (do_epi) {
#endif
          const int unit = md ? (NWN == 8 ? (ug * 2 + (wn >> 2)) : ug) : ug * NWN + wn;
          if (gph == 0) {
            const int epi_slot = (CH == 32) ? (NST - 1) : (slot == 0 ? NST-1 : slot-1);
            __nv_bfloat16* epi_tile = reinterpret_cast<__nv_bfloat16*>(stages + epi_slot * STAGE + wn * WST);
            const float gs = gsv;
            if constexpr (CH == 1) {
              if (unit == 0 && lane == 0) p.ss[slot0] = 0.f;
            } else {
              if (unit == 0)
                for (int r = lane; r < m; r += 32) p.ss[slot0 + r] = 0.f;
            }
            if (NATIVE && m > 8) {
              uint32_t* epi32 = reinterpret_cast<uint32_t*>(epi_tile);
              const int seg0 = ((gid >> 2) * 2 + ((gid >> 1) & 1));
              const int c0 = gid & 1;
              const int wg_e = (NWN == 8) ? (warp >> 2) : 0;
              const int tid_e = (NWN == 8) ? ((int)threadIdx.x & 127) : (int)threadIdx.x;
              const uint32_t* in0 = reinterpret_cast<const uint32_t*>(stages + epi_slot * STAGE + (wg_e * 4 + 0) * WST);
              const uint32_t* in1 = reinterpret_cast<const uint32_t*>(stages + epi_slot * STAGE + (wg_e * 4 + 1) * WST);
              const uint32_t* in2 = reinterpret_cast<const uint32_t*>(stages + epi_slot * STAGE + (wg_e * 4 + 2) * WST);
              const uint32_t* in3 = reinterpret_cast<const uint32_t*>(stages + epi_slot * STAGE + (wg_e * 4 + 3) * WST);
#pragma unroll
              for (int sub = 0; sub < (DUAL_VE ? 2 : 1); ++sub) {
                if (sub > 0 && (!DUAL_VE || m <= 32)) break;
                if (sub > 0) bar_sync(2, NW * 32);
                const int b_ch = (m > 32) ? 32 : ((m + 7) & ~7);
                if (m > 24) {
#pragma unroll
                  for (int n = 0; n < NT; ++n)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                      const float gt0 = acc[sub][0][n][2 * h] * gs, up0 = acc[sub][1][n][2 * h] * gs;
                      const float gt1 = acc[sub][0][n][2 * h + 1] * gs, up1 = acc[sub][1][n][2 * h + 1] * gs;
                      const float v0 = gt0 / (1.f + __expf(-gt0)) * up0;
                      const float v1 = gt1 / (1.f + __expf(-gt1)) * up1;
                      const __nv_bfloat162 b2 = __floats2bfloat162_rn(v0, v1);
                      epi32[((seg0 + 4 * h) * (CH / 2) + n * 4 + c4) * 2 + c0] = *reinterpret_cast<const uint32_t*>(&b2);
                    }
                } else if (m > 16) {
#pragma unroll
                  for (int n = 0; n < 3; ++n)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                      const float gt0 = acc[sub][0][n][2 * h] * gs, up0 = acc[sub][1][n][2 * h] * gs;
                      const float gt1 = acc[sub][0][n][2 * h + 1] * gs, up1 = acc[sub][1][n][2 * h + 1] * gs;
                      const float v0 = gt0 / (1.f + __expf(-gt0)) * up0;
                      const float v1 = gt1 / (1.f + __expf(-gt1)) * up1;
                      const __nv_bfloat162 b2 = __floats2bfloat162_rn(v0, v1);
                      epi32[((seg0 + 4 * h) * 12 + n * 4 + c4) * 2 + c0] = *reinterpret_cast<const uint32_t*>(&b2);
                    }
                } else {
#pragma unroll
                  for (int n = 0; n < 2; ++n)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                      const float gt0 = acc[sub][0][n][2 * h] * gs, up0 = acc[sub][1][n][2 * h] * gs;
                      const float gt1 = acc[sub][0][n][2 * h + 1] * gs, up1 = acc[sub][1][n][2 * h + 1] * gs;
                      const float v0 = gt0 / (1.f + __expf(-gt0)) * up0;
                      const float v1 = gt1 / (1.f + __expf(-gt1)) * up1;
                      const __nv_bfloat162 b2 = __floats2bfloat162_rn(v0, v1);
                      epi32[((seg0 + 4 * h) * 8 + n * 4 + c4) * 2 + c0] = *reinterpret_cast<const uint32_t*>(&b2);
                    }
                }
                bar_sync(2, NW * 32);
                if (tid_e < 4 * b_ch) {
                  uint4* out = reinterpret_cast<uint4*>(p.inter + (long long)(2 * ve + sub) * (CH * KDIM) + ((NWN == 8 ? (ug * 2 + wg_e) : ug)) * (b_ch * 64)) + 2 * tid_e;
                  const int off_e = 2 * tid_e, off_o = off_e + 1;
                  const uint32_t e0 = in0[off_e], o0 = in0[off_o];
                  const uint32_t e1 = in1[off_e], o1 = in1[off_o];
                  const uint32_t e2 = in2[off_e], o2 = in2[off_o];
                  const uint32_t e3 = in3[off_e], o3 = in3[off_o];
                  out[0] = make_uint4(prmt(e0, o0, 0x5410u), prmt(e1, o1, 0x5410u), prmt(e2, o2, 0x5410u), prmt(e3, o3, 0x5410u));
                  out[1] = make_uint4(prmt(e0, o0, 0x7632u), prmt(e1, o1, 0x7632u), prmt(e2, o2, 0x7632u), prmt(e3, o3, 0x7632u));
                }
              }
              bar_sync(2, NW * 32);
              if (lane == 0) mbar_arrive_a(sm_empty + epi_slot * 8);
              if (warp == 0 && lane == 0) {
                asm volatile("fence.proxy.async.global;" ::: "memory");
                red_release_add(done1 + ve * S + (int)((unsigned)(ug * NWN) / UPG), NWN);
              }
            } else {
#pragma unroll
              for (int n = 0; n < NT; ++n) {
                if constexpr (CH >= 16) {
                  if (((RC <= 2048) ? (n > 0) : true) && n * 8 >= m) continue;
                }
                __nv_bfloat16 vals[4];
#pragma unroll
                for (int i = 0; i < (CH == 1 ? 3 : 4); i += (CH == 1 ? 2 : 1)) {
                  const float gt = acc[0][0][n][i] * gs, up = acc[0][1][n][i] * gs;
                  vals[i] = __float2bfloat16(gt / (1.f + __expf(-gt)) * up);
                }
                if constexpr (CH >= 16 && RC <= 2048) {
                  const int tok0 = n * 8 + 2 * c4;
                  __nv_bfloat16* ibase = p.inter + (long long)(NATIVE ? ((2 * ve) * CH + tok0) : (slot0 + tok0)) * KDIM + unit * 16 + gid;
                  if (tok0 < m) {
                    ibase[0] = vals[0];
                    ibase[8] = vals[2];
                  }
                  if (tok0 + 1 < m) {
                    ibase[KDIM] = vals[1];
                    ibase[KDIM + 8] = vals[3];
                  }
                } else {
#pragma unroll
                  for (int i = 0; i < (CH == 1 ? 3 : 4); i += (CH == 1 ? 2 : 1)) {
                    const int tok = n * 8 + 2 * c4 + (i & 1);
                    const int col = unit * 16 + gid + ((i >> 1) << 3);
                    if (tok < m) {
                      if constexpr (NATIVE) {
                        p.inter[(long long)(2 * ve) * CH * KDIM + tok*KDIM+col] = vals[i];
                      } else {
                        p.inter[(long long)(slot0 + (CH == 1 ? 0 : tok)) * KDIM + col] = vals[i];
                      }
                    }
                  }
                }
              }
            }
            if (NATIVE && m > 8) {
            } else if constexpr ((NWN == 4 || NWN == 8) && NWK == 1) {
              // Carry all four warps' global stores through one GPU release.
              bar_sync(2, NW * 32);
              if (warp == 0 && lane == 0) {
                asm volatile("fence.proxy.async.global;" ::: "memory");
                red_release_add(done1 + ve * S + (int)((unsigned)(ug * NWN) / UPG), NWN);
              }
            } else {
            __syncwarp();
            if (lane == 0) {
              asm volatile("fence.proxy.async.global;" ::: "memory");
              if constexpr (REL) {
                static_assert(NWN == 1, "REL single epilogue warp");
                const int i = rq_i++;
                while (i - rq_h >= RQ) {
                  rq_h = ld_acquire_cta(rq_head);
                  if (i - rq_h >= RQ) __nanosleep(32);
                }
                st_release_cta(rq + (i & (RQ - 1)), (ve * S + (int)((unsigned)unit / UPG)) | ((((int)((unsigned)i / RQ)) + 1) << 16));
              } else {
                red_release_add(done1 + ve * S + (int)((unsigned)unit / UPG), 1);
              }
            }
            }
          } else {
            const float gs = gsv;
#pragma unroll
            for (int sub = 0; sub < (DUAL_VE ? 2 : 1); ++sub) {
              if (sub > 0 && (!DUAL_VE || m <= 32)) break;
              const int m_sub = (sub == 0) ? (m > 32 ? 32 : m) : (m - 32);
              const int slot_sub = slot0 + sub * 32;
              float my_sq = 0.f;
#pragma unroll
              for (int n = 0; n < NT; ++n) {
                if constexpr (CH >= 16) {
                  if (((RC <= 2048) ? (n > 0) : true) && n * 8 >= m_sub) continue;
                }
                float sq0 = 0.f, sq1 = 0.f;
                if constexpr (CH >= 16 && RC <= 2048) {
                  __nv_bfloat16 yb[2][4];
#pragma unroll
                  for (int t = 0; t < 2; ++t)
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                      const float yw = (acc[sub][t][n][i] * gs) * nwv[t][i >> 1];
                      if (i & 1) sq1 += yw * yw; else sq0 += yw * yw;
                      yb[t][i] = __float2bfloat16(yw);
                    }
                  const int tok0 = n * 8 + 2 * c4;
                  __nv_bfloat16* ybase = p.y + (long long)(slot_sub + tok0) * KDIM + unit * 32 + gid;
                  if (tok0 < m_sub) {
                    ybase[0] = yb[0][0]; ybase[8] = yb[0][2];
                    ybase[16] = yb[1][0]; ybase[24] = yb[1][2];
                  }
                  if (tok0 + 1 < m_sub) {
                    ybase[KDIM + 0] = yb[0][1]; ybase[KDIM + 8] = yb[0][3];
                    ybase[KDIM + 16] = yb[1][1]; ybase[KDIM + 24] = yb[1][3];
                  }
                } else {
#pragma unroll
                  for (int t = 0; t < 2; ++t)
#pragma unroll
                    for (int i = 0; i < (CH == 1 ? 3 : 4); i += (CH == 1 ? 2 : 1)) {
                      const int tok = n * 8 + 2 * c4 + (i & 1);
                      const int row = unit * 32 + t * 16 + gid + ((i >> 1) << 3);
                      const float yv = acc[sub][t][n][i] * gs;
                      const float yw = yv * nwv[t][i >> 1];
                      if (i & 1) sq1 += yw * yw; else sq0 += yw * yw;
                      if (tok < m_sub) p.y[(long long)(slot_sub + (CH == 1 ? 0 : tok)) * KDIM + row] = __float2bfloat16(yw);
                    }
                }
                if constexpr (CH == 1) {
                  sq0 += __shfl_xor_sync(0xffffffffu, sq0, 4);
                  sq0 += __shfl_xor_sync(0xffffffffu, sq0, 8);
                  sq0 += __shfl_xor_sync(0xffffffffu, sq0, 16);
                  if (lane == 0) red_add_f32(&p.ss[slot_sub], sq0);
                } else if constexpr (NATIVE) {
                  float sq = ((gid & 1) ? sq1 : sq0) + __shfl_xor_sync(0xffffffffu, (gid & 1) ? sq0 : sq1, 4);
                  sq += __shfl_xor_sync(0xffffffffu, sq, 8);
                  sq += __shfl_xor_sync(0xffffffffu, sq, 16);
                  if (n == 0) my_sq = sq;
                  else if ((gid >> 1) == n) my_sq = sq;
                } else {
                  float sq = ((gid & 1) ? sq1 : sq0) + __shfl_xor_sync(0xffffffffu, (gid & 1) ? sq0 : sq1, 4);
                  sq += __shfl_xor_sync(0xffffffffu, sq, 8);
                  sq += __shfl_xor_sync(0xffffffffu, sq, 16);
                  if (gid < 2) {
                    const int tok = n * 8 + 2 * c4 + gid;
                    if (tok < m_sub) red_add_f32(&p.ss[slot_sub + tok], sq);
                  }
                }
              }
              if constexpr (NATIVE) {
                const int my_tok = ((gid & 6) << 2) | (c4 << 1) | (gid & 1);
                if (my_tok < m_sub) red_add_f32(&p.ss[slot_sub + my_tok], my_sq);
              }
            }
          }
        }
#pragma unroll
        for (int i = 0; i < NACC; ++i) accp[i] = 0.f;
        if (warp == 0 && lane == 0) T2LOG(1, (4LL << 40) | ((long long)gph << 32) | ((long long)ve << 16) | (ug & 0xffff));
#ifdef MOE_TIMING
        if (warp == 0 && lane == 0 && n_items < 12) {
          tim[8 + 2 * n_items] = (long long)ve | ((long long)gph << 16) | ((long long)ug << 20);
          tim[9 + 2 * n_items] = gtime();
          ++n_items;
        }
#endif
      }
    }
  }

#ifdef EVO_T2
  if (t2n > 0) reinterpret_cast<long long*>(p.ws + 40960)[((long long)blockIdx.x * 2 + t2who) * 129] = t2n;
#endif
}

template <int NWN, int NWK, int KBS, int NST, int CH, int NA, int RC>
void launch_fused(const FusedParams& p, cudaStream_t stream) {
  constexpr int NW = NWN * NWK;
  constexpr int SMEM = FusedLayout<NWN, NWK, KBS, NST, CH, RC>::SMEM;
  if (p.n_pairs > RC) { fprintf(stderr, "too many pairs\n"); return; }
  auto kern = moe_fused_kernel<NWN, NWK, KBS, NST, CH, NA, RC>;
  static int grid = 0;
  if (grid == 0) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    int per_sm = 0, sms = 0, dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, FusedLayout<NWN, NWK, KBS, NST, CH, RC>::NWARPS * 32, SMEM);
    grid = sms * (per_sm > 0 ? per_sm : 1);
    if (getenv("MOE_DEBUG"))
      fprintf(stderr, "fused<%d,%d,%d,%d,%d,%d,%d> smem %d blocks/SM %d\n", NWN, NWK, KBS, NST, CH, NA, RC, SMEM, per_sm);
  }
  kern<<<grid, FusedLayout<NWN, NWK, KBS, NST, CH, RC>::NWARPS * 32, SMEM, stream>>>(p);
}

// out[t] = sum_k w * rmsnorm(y * nw). Also resets the fused kernel's workspace (queue position and
// gemm1 counters) for the next call. All of a token's loads are issued together: slots, then the
// slots' scales and y rows.
template <int BTHREADS, bool U32_UNPACK = false>
__global__ void __launch_bounds__(BTHREADS) moe_finalize_kernel(
    const int* __restrict__ tok_slot, const float* __restrict__ tw, const float* __restrict__ ss,
    const __nv_bfloat16* __restrict__ y, const float* __restrict__ nw, __nv_bfloat16* __restrict__ out, float eps,
    int* ws, int ws_n) {
  const int t = blockIdx.x;
  const int tid = BTHREADS < 512 ? ((int)blockIdx.y * BTHREADS + (int)threadIdx.x) : (int)threadIdx.x;
  const int n0 = tid * 8;
  const int used = t == 0 ? ws[0] : 0;
  const int lane = (int)threadIdx.x & 31;
  int my_sl = lane < 8 ? __ldg(tok_slot + t * 8 + lane) : -1;
  float my_tw = lane < 8 ? __ldg(tw + t * 8 + lane) : 0.f;
  asm volatile("griddepcontrol.wait;" : "+l"(ss), "+l"(y), "+r"(my_sl), "+f"(my_tw) : "r"(used) : "memory");
  unsigned mask = __ballot_sync(0xffffffffu, my_sl >= 0);
  if (mask == 0u) {
    *reinterpret_cast<uint4*>(out + (long long)t * KDIM + n0) = make_uint4(0, 0, 0, 0);
  } else {
    const float my_ss = my_sl >= 0 ? ss[my_sl] : 0.f;
    const int k0 = __ffs(mask) - 1;
    const unsigned mask1 = mask & (mask - 1u);
    const int sl0 = __shfl_sync(0xffffffffu, my_sl, k0);
    const uint4 r0 = *reinterpret_cast<const uint4*>(y + (long long)sl0 * KDIM + n0);
    uint4 r1;
    int k1 = 0;
    if (mask1) {
      k1 = __ffs(mask1) - 1;
      const int sl1 = __shfl_sync(0xffffffffu, my_sl, k1);
      r1 = *reinterpret_cast<const uint4*>(y + (long long)sl1 * KDIM + n0);
    }
    const float my_sc = my_sl >= 0 ? my_tw * rsqrtf(my_ss * (1.f / KDIM) + eps) : 0.f;
    const float sc0 = __shfl_sync(0xffffffffu, my_sc, k0);
    const uint32_t w0[4] = {r0.x, r0.y, r0.z, r0.w};
    float acc[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc[2 * i] = sc0 * __uint_as_float(w0[i] << 16);
      acc[2 * i + 1] = sc0 * __uint_as_float(w0[i] & 0xffff0000u);
    }
    if (mask1) {
      const float sc1 = __shfl_sync(0xffffffffu, my_sc, k1);
      const uint32_t w1[4] = {r1.x, r1.y, r1.z, r1.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        acc[2 * i] += sc1 * __uint_as_float(w1[i] << 16);
        acc[2 * i + 1] += sc1 * __uint_as_float(w1[i] & 0xffff0000u);
      }
      unsigned mask2 = mask1 & (mask1 - 1u);
      while (mask2) {
        const int k = __ffs(mask2) - 1;
        mask2 &= mask2 - 1u;
        const int sl_k = __shfl_sync(0xffffffffu, my_sl, k);
        const uint4 rk = *reinterpret_cast<const uint4*>(y + (long long)sl_k * KDIM + n0);
        const float sc_k = __shfl_sync(0xffffffffu, my_sc, k);
        const uint32_t wk[4] = {rk.x, rk.y, rk.z, rk.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          acc[2 * i] += sc_k * __uint_as_float(wk[i] << 16);
          acc[2 * i + 1] += sc_k * __uint_as_float(wk[i] & 0xffff0000u);
        }
      }
    }
    uint4 o;
    __nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
    for (int i = 0; i < 4; ++i) oh[i] = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
    *reinterpret_cast<uint4*>(out + (long long)t * KDIM + n0) = o;
  }
  int4* ws4 = reinterpret_cast<int4*>(ws + 4);
  if (tid < used) {
    ws4[tid] = make_int4(0, 0, 0, 0);
    if constexpr (U32_UNPACK) {
#pragma unroll 1
      for (int i = tid + 512; i < used; i += 512) ws4[i] = make_int4(0, 0, 0, 0);
    }
  }
}

"""

HOST_SRC = r"""
template <class P>
static void fill_params(P& p, torch::Tensor w1, torch::Tensor w2, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor x,
                        torch::Tensor xp, torch::Tensor ids, torch::Tensor tw, torch::Tensor inter, torch::Tensor y,
                        torch::Tensor nw, torch::Tensor ss, torch::Tensor tok_slot, torch::Tensor ws, int64_t ls, int64_t lc) {
  p.w1 = w1.data_ptr<uint8_t>();
  p.w2 = w2.data_ptr<uint8_t>();
  p.gs1 = gs1.data_ptr<float>();
  p.gs2 = gs2.data_ptr<float>();
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.xp = reinterpret_cast<__nv_bfloat16*>(xp.data_ptr());
  p.ids = ids.data_ptr<int>();
  p.tw = tw.data_ptr<float>();
  p.inter = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr());
  p.y = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
  p.nw = nw.data_ptr<float>();
  p.ss = ss.data_ptr<float>();
  p.tok_slot = tok_slot.data_ptr<int>();
  p.ws = ws.data_ptr<int>() + 4;
  p.n_pairs = (int)ids.numel();
  p.ls = (int)ls;
  p.lc = (int)lc;
  p.M = (int)x.size(0);
}

void moe_fused(int64_t variant, torch::Tensor w1, torch::Tensor w2, torch::Tensor gs1, torch::Tensor gs2,
               torch::Tensor x, torch::Tensor xp, torch::Tensor ids, torch::Tensor tw, torch::Tensor inter, torch::Tensor y,
               torch::Tensor nw, torch::Tensor ss, torch::Tensor tok_slot, torch::Tensor ws, int64_t ls, int64_t lc) {
  TORCH_CHECK(lc <= 32, "at most 32 local experts");
  auto stream = at::cuda::getCurrentCUDAStream();
#define MOE_CASE(ID, NS, ...) \
  case ID: { NS::FusedParams p; fill_params(p, w1, w2, gs1, gs2, x, xp, ids, tw, inter, y, nw, ss, tok_slot, ws, ls, lc); \
             TORCH_CHECK(p.n_pairs <= std::get<6>(std::make_tuple(__VA_ARGS__)), "too many pairs for this variant"); \
             NS::launch_fused<__VA_ARGS__>(p, stream); break; }
  switch (variant) {
@@CASES@@
    default: TORCH_CHECK(false, "bad variant");
  }
#undef MOE_CASE
}

void moe_finalize(torch::Tensor tok_slot, torch::Tensor tw, torch::Tensor ss, torch::Tensor y, torch::Tensor nw,
                  torch::Tensor out, double eps, torch::Tensor ws) {
  auto stream = at::cuda::getCurrentCUDAStream();
  const int m = (int)out.size(0);
  const int* ts = tok_slot.data_ptr<int>();
  const float* twp = tw.data_ptr<float>();
  const float* ssp = ss.data_ptr<float>();
  const __nv_bfloat16* yp = reinterpret_cast<const __nv_bfloat16*>(y.data_ptr());
  const float* nwp = nw.data_ptr<float>();
  __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  int* wsp = ws.data_ptr<int>();
  const int wsn = (int)ws.numel();
  const float epsf = (float)eps;
  cudaLaunchConfig_t cfg = {};
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  if (m <= 99) {
    cfg.gridDim = dim3(m, 4);
    cfg.blockDim = dim3(128);
    cudaLaunchKernelEx(&cfg, @@FIN@@::moe_finalize_kernel<128, false>, ts, twp, ssp, yp, nwp, op, epsf, wsp, wsn);
  } else {
    cfg.gridDim = dim3(m, 2);
    cfg.blockDim = dim3(256);
    cudaLaunchKernelEx(&cfg, @@FIN@@::moe_finalize_kernel<256, true>, ts, twp, ssp, yp, nwp, op, epsf, wsp, wsn);
  }
}
"""

CPP_SRC = r"""
void moe_fused(int64_t variant, torch::Tensor w1, torch::Tensor w2, torch::Tensor gs1, torch::Tensor gs2,
               torch::Tensor x, torch::Tensor xp, torch::Tensor ids, torch::Tensor tw, torch::Tensor inter, torch::Tensor y,
               torch::Tensor nw, torch::Tensor ss, torch::Tensor tok_slot, torch::Tensor ws, int64_t ls, int64_t lc);
void moe_finalize(torch::Tensor tok_slot, torch::Tensor tw, torch::Tensor ss, torch::Tensor y, torch::Tensor nw,
                  torch::Tensor out, double eps, torch::Tensor ws);
"""

# production variant id -> (gene set, <NWN, NWK, KBS, NST, CH, NA, RC>)
VARIANTS = {102: ('b1', (1, 8, 16, 4, 1, 1, 64)), 110: ('small', (1, 4, 16, 2, 8, 1, 128)), 116: ('small', (4, 1, 4, 2, 16, 1, 128)), 119: ('small', (4, 1, 4, 2, 32, 1, 256)), 120: ('big', (4, 1, 4, 2, 32, 1, 512)), 129: ('big', (8, 1, 4, 2, 32, 1, 1024)), 130: ('big', (4, 1, 4, 2, 32, 1, 2048)), 140: ('big', (4, 1, 4, 2, 32, 1, 8192))}
# gene set -> macro values (anything not listed takes DEFAULTS)
GENES = {'b1': {'EVO_REL_CH1': 1, 'EVO_CLAIM_AHEAD': 2, 'EVO_SCALE6': 1}, 'small': {'EVO_SCALE6': 1, 'EVO_CLAIM_AHEAD': 1}, 'big': {}}
DEFAULTS = {'EVO_KO': 0, 'EVO_PIPE': 0, 'EVO_SCALE6': 0, 'EVO_REL_CH1': 0, 'EVO_INFLIGHT': 0, 'EVO_CLAIM_AHEAD': 4}


def _compose_cuda(genes, skc):
    parts = [KERNEL_HEAD]
    for name, g in genes.items():
        macros = dict(DEFAULTS, **g)
        if macros["EVO_SCALE6"]:
            macros["EVO_SKC"] = hex(skc)
        parts.append("\n".join(f"#define {k} {v}" for k, v in macros.items()))
        parts.append(f"namespace g_{name} {{\n" + KERNEL_BODY + f"}}  // namespace g_{name}\n")
        parts.append("\n".join(f"#undef {k}" for k in macros) + "\n#undef T2LOG\n#undef SC_LANE_OFF\n")
    cases = "\n".join(f"    MOE_CASE({vid}, g_{gs}, {', '.join(str(a) for a in args)})"
                      for vid, (gs, args) in sorted(VARIANTS.items()))
    fin = "g_" + VARIANTS[130][0]
    parts.append(HOST_SRC.replace("@@CASES@@", cases).replace("@@FIN@@", fin))
    return "\n".join(parts)


_EXT = None
_GENES = None


def _ext(skc=None, use6=True):
    global _EXT, _GENES
    if _EXT is None:
        genes = {k: dict(v) for k, v in GENES.items()}
        if not use6:
            for g in genes.values():
                g.pop("EVO_SCALE6", None)
        _GENES = genes
        src = _compose_cuda(genes, skc or 0)
        name = "muse_moe_w4a16_evo_" + hashlib.sha256(src.encode()).hexdigest()[:12]
        _EXT = load_inline(
            name=name,
            cpp_sources=CPP_SRC,
            cuda_sources=src,
            functions=["moe_fused", "moe_finalize"],
            extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"],
            verbose=False,
        )
    return _EXT


D = 4096
POST_NORM_EPS = 1e-8


def _bit_positions():
    """For each of the 16 elements of a lane's scale group: (word, [bit of M, E0, E1, S])."""
    pos = []
    for j in range(16):
        word, jj = divmod(j, 8)
        q, h = divmod(jj, 2)
        if q < 3:
            t = (0, -3, -6)[q]
            bits = [6 + t, 7 + t, 8 + t, 15 + t]
        else:
            bits = [14, 10, 11, 13]
        pos.append((word, [b + 16 * h for b in bits]))
    return pos


def _pack_groups(codes):
    """uint8 codes [..., 16] -> uint8 [..., 8] in the extraction bit layout."""
    c = codes.to(torch.int64)
    words = [torch.zeros(c.shape[:-1], dtype=torch.int64, device=c.device) for _ in range(2)]
    for j, (word, bits) in enumerate(_bit_positions()):
        cj = c[..., j]
        for k, b in enumerate(bits):
            words[word] |= ((cj >> k) & 1) << b
    out = []
    for w in words:
        for k in range(4):
            out.append(((w >> (8 * k)) & 0xFF).to(torch.uint8))
    return torch.stack(out, -1)


def _encode_scales(sf):
    """Positive E4M3 scales (float32) -> unsigned E5M3 byte of sf * 2^119 as bf16 (exponent - 224)."""
    s = (sf * (2.0 ** 119)).to(torch.bfloat16)
    if not torch.equal(s.float(), sf * (2.0 ** 119)):
        raise ValueError("scale not exactly representable")
    bits = s.view(torch.int16).to(torch.int32) & 0xFFFF
    if (bits & 0x800F).any():
        raise ValueError("unexpected scale bits")
    f = bits >> 7
    if (f < 225).any() or (f > 254).any():
        raise ValueError("scale out of range")
    return (((f - 224) << 3) | ((bits >> 4) & 7)).to(torch.uint8)


def _pack_matrix(packed, sf, rows_of_tile):
    """packed uint8 [R, K/2], sf e4m3 [R, K/16] -> uint8 [units, 64, 1152].

    A unit is two tiles of 16 consecutive rows; rows_of_tile(t) gives the first row of tile t of
    every unit as a [U] tensor."""
    R, half_k = packed.shape
    K = half_k * 2
    codes = torch.stack((packed & 0xF, packed >> 4), -1).reshape(R, K)
    sff = sf.float()
    if torch.isnan(sff).any():
        raise ValueError("NaN scale")
    g = codes.view(R, K // 16, 16)
    neg = sff < 0
    zero = sff == 0
    g = torch.where(neg.unsqueeze(-1), g ^ 8, g)
    g = torch.where(zero.unsqueeze(-1), torch.zeros_like(g), g)
    sff = torch.where(zero, torch.ones_like(sff), sff.abs())
    sb = _encode_scales(sff)                      # [R, K/16]
    words = _pack_groups(g)                       # [R, K/16, 8]
    U = R // 32
    nkb = K // 64
    # rows: (unit, tile, h, gid); K groups: (kb, c)
    row_idx = torch.stack([rows_of_tile(t) for t in range(2)], 1)  # [U, 2]
    row_idx = row_idx[:, :, None, None] + torch.arange(2, device=packed.device)[None, None, :, None] * 8 \
        + torch.arange(8, device=packed.device)[None, None, None, :]           # [U, 2, 2, 8]
    wsel = words[row_idx.reshape(-1)].view(U, 2, 2, 8, nkb, 4, 8)   # (u, t, h, gid, kb, c, byte)
    wsel = wsel.permute(0, 4, 1, 3, 5, 2, 6).reshape(U, nkb, 2 * 512)  # (u, kb, t, gid, c, h, byte)
    ssel = sb[row_idx.reshape(-1)].view(U, 2, 2, 8, nkb, 4)            # (u, t, h, gid, kb, c)
    ssel = ssel.permute(0, 4, 3, 5, 1, 2).reshape(U, nkb, 2 * 64)     # (u, kb, gid, c, t, h)
    out = torch.cat((wsel, ssel), -1)
    return out.view(U // 4, 4, 16, 4, 1152).permute(0, 2, 1, 3, 4).reshape(U, nkb, 1152).contiguous()


def _scale6(W, base):
    """Lossless 6-bit scale copy: per 1152-byte chunk the 128 scale bytes (32 lanes x 4) become plane A
    (u16 per lane: low 16 bits of its four 6-bit codes byte - base) and plane B (u8 per lane: high 8 bits)."""
    shape = W.shape
    flat = W.view(-1, 1152)
    out = torch.empty((flat.shape[0], 1120), dtype=torch.uint8, device=W.device)
    step = 1 << 20
    for i in range(0, flat.shape[0], step):
        f = flat[i:i + step]
        n = f.shape[0]
        c = f[:, 1024:].view(n, 32, 4).to(torch.int32) - base
        v = c[..., 0] | (c[..., 1] << 6) | (c[..., 2] << 12) | (c[..., 3] << 18)
        out[i:i + n, :1024] = f[:, :1024]
        out[i:i + n, 1024:1088] = torch.stack((v & 255, (v >> 8) & 255), -1).reshape(n, 64).to(torch.uint8)
        out[i:i + n, 1088:] = ((v >> 16) & 255).to(torch.uint8)
    return out.view(*shape[:-1], 1120)


def prepare(weights: Weights):
    w13, w13_sf, w2, w2_sf = weights["w13"], weights["w13_sf"], weights["w2"], weights["w2_sf"]
    E = w13.shape[0]
    I = w13.shape[1] // 2
    dev = w13.device
    assert w13.shape[2] * 2 == D and w2.shape[1] == D and I == D
    u1 = torch.arange(I // 16, device=dev) * 16
    u2 = torch.arange(D // 32, device=dev) * 32
    W1 = torch.empty((E, I // 16, D // 64, 1152), dtype=torch.uint8, device=dev)
    W2 = torch.empty((E, D // 32, I // 64, 1152), dtype=torch.uint8, device=dev)
    for e in range(E):
        W1[e] = _pack_matrix(w13[e], w13_sf[e], lambda t: u1 + t * I)
        W2[e] = _pack_matrix(w2[e], w2_sf[e], lambda t: u2 + t * 16)
    sb1, sb2 = W1.view(-1, 1152)[:, 1024:], W2.view(-1, 1152)[:, 1024:]
    lo = min(int(sb1.min()), int(sb2.min()))
    hi = max(int(sb1.max()), int(sb2.max()))
    use6 = hi - lo < 64
    state = {
        "w1": W1, "w2": W2,
        "gs1": (weights["w13_gs"].float() * 128.0).contiguous(),
        "gs2": (weights["w2_gs"].float() * 128.0).contiguous(),
        "nw": (weights["post_norm_w"].float() + 1.0).contiguous(),
        # queue position and per-virtual-expert gemm1 counters of the fused kernel; the finalize
        # kernel zeroes it again after every call
        "ws": torch.zeros(WS_INTS, dtype=torch.int32, device=dev),
    }
    if use6:
        state["w1_6"] = _scale6(W1, lo)
        state["w2_6"] = _scale6(W2, lo)
        state["w1_b1"] = state["w1_6"].view(E, 256 // 4, 4, 4, 4, 4, 1120).permute(0, 2, 1, 4, 3, 5, 6).reshape_as(state["w1_6"]).contiguous()
        state["w2_b1"] = state["w2_6"].view(E, 128 // 4, 4, 4, 4, 4, 1120).permute(0, 2, 1, 4, 3, 5, 6).reshape_as(state["w2_6"]).contiguous()
    state["use6"] = use6
    _ext(0x70007000 + lo * 0x00100010, use6)
    torch.cuda.synchronize()
    return state


def _variant(bs):
    if bs == 1:
        return 102, 1
    if bs <= 9:
        return 110, 8
    if bs <= 16:
        return 116, 16
    if bs <= 32:
        return 119, 32
    if bs <= 64:
        return 120, 32
    if bs <= 128:
        return 129, 32
    if bs <= 256:
        return 130, 32
    return 140, 32


MAX_SLICE = 1024
WS_INTS = 8 + (32 + MAX_SLICE * 8 // 32 + 4) * 16   # queue position + done1[ve][stage] for the largest config


def _run(ext, x, ids, tw, out, cfg, state):
    M = x.shape[0]
    variant, _ = _variant(M)
    six = bool(_GENES[VARIANTS[variant][0]].get("EVO_SCALE6"))
    w1, w2 = ((state["w1_b1"], state["w2_b1"]) if variant == 102 else (state["w1_6"], state["w2_6"])) if six else (state["w1"], state["w2"])
    n_pairs = ids.numel()
    dev = x.device
    tok_slot = torch.empty(n_pairs, dtype=torch.int32, device=dev)
    ss = torch.empty(n_pairs, dtype=torch.float32, device=dev)
    rows = (32 + (1024 if M <= 128 else 2048 if M <= 256 else 8192) // 32 + 1) * 64 if M > 64 else n_pairs
    xp = torch.empty((rows, D), dtype=torch.bfloat16, device=dev) if M > 64 else x
    inter = torch.empty((rows, D), dtype=torch.bfloat16, device=dev)
    y = torch.empty((n_pairs, D), dtype=torch.bfloat16, device=dev)
    ext.moe_fused(variant, w1, w2, state["gs1"], state["gs2"], x, xp, ids, tw, inter, y, state["nw"],
                  ss, tok_slot, state["ws"], cfg["local_start"], cfg["local_count"])
    ext.moe_finalize(tok_slot, tw, ss, y, state["nw"], out, POST_NORM_EPS, state["ws"])


def kernel_fn(data: Inputs, state) -> torch.Tensor:
    ext = _ext()
    cfg = data["config"]
    x = data["hidden_states"]
    if x.dtype != torch.bfloat16:
        x = x.to(torch.bfloat16)
    x = x.contiguous()
    ids = data["topk_ids"]
    if ids.dtype != torch.int32:
        ids = ids.to(torch.int32)
    ids = ids.contiguous()
    tw = data["topk_weights"]
    if tw.dtype != torch.float32:
        tw = tw.float()
    tw = tw.contiguous()
    M = x.shape[0]
    assert ids.shape[1] == 8 and cfg["local_count"] <= 32
    out = torch.empty((M, D), dtype=torch.bfloat16, device=x.device)
    for s0 in range(0, M, MAX_SLICE):
        s1 = min(M, s0 + MAX_SLICE)
        _run(ext, x[s0:s1], ids[s0:s1], tw[s0:s1], out[s0:s1], cfg, state)
    return out
