# okc: problem=muse_moe_w4a16
"""Routed NVFP4 experts (EP8, decode and verify sizes) as one persistent CUDA kernel per call.

Every CTA builds the same routing plan from topk_ids and splits each local expert's tokens into virtual experts
(VEs). Up to 32 tokens per call (kernel A) VEs hold at most 8 tokens; weights stream as 36 KB row-tile slabs
(16 rows x 4096 K) split evenly over all SMs, 16 consumer warps each own a 256-wide K range with the tokens' B
fragments in registers, and an epilogue warp sums their partial tiles. Above 32 tokens (kernel W) VEs hold up to
32 tokens; work is cut into units of 256 weight rows x 4096 K taken from a global counter, each streamed as 16
stages of 36 KB, and four warpgroups expand the weights to BF16 A fragments in registers and run wgmma m64nNk16
against the tokens' activations in shared memory. Both expand E2M1 x E4M3 exactly (bit placement of the code into
a subnormal BF16, times the scale), accumulate in FP32, apply SiLU(gate) * up between the matrices, and finish with
out = sum_k topk_weight * rmsnorm(y * (1 + w)) after a grid barrier.

prepare() repacks the 32 local experts losslessly (E2M1 codes and E4M3 scales kept; only their order and the bit
placement of codes within 32-bit words change), allocates all workspace and output buffers, and compiles."""

from typing import TypedDict

import functools
import hashlib
import re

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


TRACE = False  # per-CTA timestamps for bench.py's trace mode (assemble.py also writes a *_tr.py with True)

CUDA_SRC = r"""
// CPP_BEGIN
// void moeA_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor wts, torch::Tensor out, torch::Tensor wpack, torch::Tensor gs, torch::Tensor w1, torch::Tensor act, torch::Tensor ybuf, torch::Tensor ssbuf, torch::Tensor rbuf, torch::Tensor counters, torch::Tensor tokg, torch::Tensor segg, torch::Tensor trace, int64_t local_start, int64_t nsm);
// void moeW_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor wts, torch::Tensor out, torch::Tensor wpack, torch::Tensor gs, torch::Tensor w1, torch::Tensor ximg, torch::Tensor actimg, torch::Tensor ybuf, torch::Tensor ssbuf, torch::Tensor counters, torch::Tensor trace, int64_t local_start, int64_t nsm);
// void moeW_forward_small(torch::Tensor x, torch::Tensor ids, torch::Tensor wts, torch::Tensor out, torch::Tensor wpack, torch::Tensor gs, torch::Tensor w1, torch::Tensor ximg, torch::Tensor actimg, torch::Tensor ybuf, torch::Tensor ssbuf, torch::Tensor counters, torch::Tensor trace, int64_t local_start, int64_t nsm);
// void d1x_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor wts, torch::Tensor out, torch::Tensor w13, torch::Tensor w2, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor w1, torch::Tensor buf, torch::Tensor trace, int64_t local_start, int64_t G, int64_t nw);
// CPP_END
// Shared constants and the NVFP4 -> BF16 fragment expansion used by the kernels.
#pragma once
// PTX helpers (sm_90a).
#pragma once
#include <cuda_bf16.h>
#include <stdint.h>

namespace m2 {

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void fence_mbar_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
}
// Arrive without release semantics: for barriers that only free a shared buffer whose reads already completed
// (their values were consumed), so the arrive need not wait for this thread's outstanding global stores.
// The arrive's address is made to depend on the values this thread loaded from the buffer (dep), so it cannot
// issue before those loads return; every thread that read the buffer must arrive.
__device__ __forceinline__ void mbar_arrive_after(uint64_t* bar, float4 dep) {
  uint32_t a = smem_u32(bar);
  asm volatile("" : "+r"(a) : "f"(dep.x), "f"(dep.y), "f"(dep.z), "f"(dep.w));
  asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];" ::"r"(a) : "memory");
}
__device__ __forceinline__ bool mbar_try_wait(uint64_t* bar, uint32_t parity) {
  uint32_t ok;
  asm volatile(
      "{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}"
      : "=r"(ok)
      : "r"(smem_u32(bar)), "r"(parity)
      : "memory");
  return ok != 0;
}
__device__ __forceinline__ bool mbar_test(uint64_t* bar, uint32_t parity) {
  uint32_t ok;
  asm volatile(
      "{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}"
      : "=r"(ok)
      : "r"(smem_u32(bar)), "r"(parity)
      : "memory");
  return ok != 0;
}
__device__ __forceinline__ bool mbar_try_wait_hint(uint64_t* bar, uint32_t parity) {
  uint32_t ok;
  asm volatile(
      "{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\n selp.u32 %0, 1, 0, p;\n}"
      : "=r"(ok)
      : "r"(smem_u32(bar)), "r"(parity), "r"(1000000u)
      : "memory");
  return ok != 0;
}
// For warps off the critical path: sleeps in hardware until the phase completes (or the hint expires).
__device__ __forceinline__ void mbar_wait_sleep(uint64_t* bar, uint32_t parity) {
  while (!mbar_try_wait_hint(bar, parity)) {
  }
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  while (!mbar_try_wait(bar, parity)) {
  }
}
__device__ __forceinline__ uint64_t policy_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ uint64_t policy_evict_normal() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::"r"(
          smem_u32(dst)),
      "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol)
      : "memory");
}
__device__ __forceinline__ void bulk_prefetch_l2(const void* src, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_u32(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_mbar_arrive(uint64_t* bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ int ld_relaxed(const int* p) {
  int v;
  asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void fence_acq_rel() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }
__device__ __forceinline__ int ld_acquire_cta(const int* p) {
  int v;
  asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(v) : "r"(smem_u32(p)) : "memory");
  return v;
}
__device__ __forceinline__ void st_release_cta(int* p, int v) {
  asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(p)), "r"(v) : "memory");
}
__device__ __forceinline__ void st_release(int* p, int v) {
  asm volatile("st.release.gpu.global.b32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ int ld_relaxed_gpu(const int* p) {
  int v;
  asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void spin_ge(const int* p, int target) {
  while (ld_acquire(p) < target) {
    __nanosleep(20);
  }
}
__device__ __forceinline__ void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ uint64_t gtimer() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ float silu_f(float g) { return g / (1.0f + __expf(-g)); }
__device__ __forceinline__ uint32_t pack_bf16(float a, float b) {
  __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&v);
}
__device__ __forceinline__ float4 ldcg4(const float* p) { return __ldcg(reinterpret_cast<const float4*>(p)); }

// D[16x8] += A[16x16] * B[16x8], bf16 in, fp32 accumulate.
__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}

}  // namespace m2

namespace m2 {

constexpr int H = 4096, I = 4096;

// One 32-bit word of 8 E2M1 codes (bit layout _POS in prepare()) -> the 4 bf16x2 A registers of an m16n8k16
// fragment, scaled by the rows' E4M3 block scales (sr for row r, sr8 for row r+8). Each register gets
// sign | e1 e0 m at bf16 bits 15 | 8..6 (value e2m1 * 2^-126); the scale carries 2^118. 5 LOP3 + 2 SHF + 2 IMAD.
__device__ __forceinline__ void dequant(uint32_t w, uint32_t sr, uint32_t sr8, uint32_t (&a)[4]) {
  constexpr uint32_t M = 0x81C081C0u, M1 = 0x80C080C0u, M2 = 0x01000100u;
  const uint32_t r0 = w & M;
  const uint32_t r1 = (w << 4) & M;
  const uint32_t r2 = __funnelshift_l(w, w, 10) & M;
  const uint32_t r3 = ((w << 6) & M1) | ((w >> 2) & M2);
  a[0] = hmul2(r0, sr);
  a[1] = hmul2(r1, sr8);
  a[2] = hmul2(r2, sr);
  a[3] = hmul2(r3, sr8);
}
// E4M3 byte `sel` of word -> bf16x2 {s * 2^118, s * 2^118} (normal, positive E4M3 only; prepare() checks).
__device__ __forceinline__ uint32_t scale_dup(uint32_t word, int sel) {
  const uint32_t x = __byte_perm(word, 0u, 0x4040u | (sel * 0x0101u));
  return x * 16u + 0x77007700u;
}

}  // namespace m2
// Kernel A (decode sizes, every virtual expert has at most 8 tokens): full-K row-tile slabs, no split-K partials.
// f1: plan without per-thread group search or runtime divisions (host group table, reciprocal modulo), first slab
// and token rows issued in parallel by warp 0, a grid barrier that never needs resetting (monotonic counter), and a
// combine whose norm-factor reduction and y loads overlap.
// f4: the early start uses host tables (groups, VEs per group, share sizes) and float reciprocals instead of integer
// divisions, and builds the VE table after the first copies are issued.
// f5: the w2 epilogue loads its rows' (1 + w) before waiting for the slab's partials; only thread 0 fences before
// the grid barrier (as cooperative groups do).
// f10: two epilogue warps (warps 1 and 20, on different SM sub-partitions) take alternate slabs, so partial buffers
// are freed sooner and the epilogue drain at the end is about one slab; each keeps its own sums of squares
// (ssbuf holds 2 entries per share) and both fence before the publisher credits a w13 share.
// f24: each CTA's final segment (a w2 share) is not split statically: its pool of SMs claims row tiles one at a time
// from a per-VE counter (two claims in flight), so SMs that streamed faster take more of the last work and the
// pool finishes within about a slab of each other. Sums of squares of that VE are kept per row tile (fixed order).
// f26: f24 with exclusive prefix sums over experts from ballots + popc instead of two shuffle scans on the path to the
// first weight request; per-CTA stage stamps in the trace build.
// f27: f26 with f18's combine (4 threads per output item, 2 routes each; a shuffle adds the parts).
// f28: (MOE_GSEL > 0) the host picks the SM groups that minimise segments per SM (fewer share boundaries).
// f29: f28 (MOE_GSEL 2 by default) with the first slab issued as soon as its expert and rows are known (the token
// rows' bookkeeping after it), the eviction policies made at kernel start, and the host-table cache lines touched
// at kernel start so the dependent constant-bank reads after the routing hit.
// f30: only one claim in flight once the final pool has two tiles per SM or fewer left.
//
// A slab is one row tile: 16 weight rows x all 4096 K (36 KB). w13 row tile rt holds gate rows 8rt..8rt+7 and the
// matching up rows; w2 row tile rt holds output rows 16rt..16rt+15. Every SM takes an equal contiguous share of the
// row tiles of every (virtual expert, matrix) segment, segments in pipelined order (LAG w13 segments ahead).
// Warp roles: 0 streams slabs (bulk copies), 1 sums each slab's 16 per-warp partial tiles and writes the epilogue,
// 2 stages each share's activations in shared memory with bulk copies (waiting per 256-wide K chunk on the w13 row
// tiles that produce it), 3 publishes finished shares to other SMs (gpu-scope fences and counters), 4..19 consume:
// consumer warp w always handles K in [256w, 256w+256), so its B fragments stay in registers for a whole share.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#ifndef MOE_TRACE
#define MOE_TRACE 0
#endif

namespace mA {
using namespace m2;

constexpr bool kTrace = MOE_TRACE != 0;
__device__ __forceinline__ long long tclock() { return kTrace ? clock64() : 0; }

constexpr int NL = 32, MT = 8, VS = 8;
template <int MAXM>
struct Cfg {
  static constexpr int MAXVE = NL + MAXM * 8 / MT;
  static constexpr int MAXSEG = 2 * MAXVE;
  static constexpr bool SMT = MAXM <= 32;  // token list and segment table in shared memory
  static constexpr int C_ACT = 0;           // [MAXVE][16] w13 row tiles finished per chunk of 32 row tiles
  static constexpr int C_W2 = MAXVE * 16;   // [MAXVE] w2 shares finished
  static constexpr int C_BAR = C_W2 + MAXVE;
  static constexpr int C_FIN = C_BAR + 1;
};
constexpr int SLAB = 36864, CODEB = 32768;
constexpr int SPITCH = H * 2;
constexpr int L13 = 512, L2 = 256, EXP_SLABS = 768;
constexpr int NSTAGE = 3;
constexpr int NCW = 16;
constexpr int NRED = 2;
constexpr int NPUB = 4;
constexpr int W_EPI = 1, W_BPROD = 2, W_PUB = 3, W_CONS = 4, W_EPI2 = W_CONS + 16;
constexpr int NTHREADS = 32 * (W_CONS + NCW + 1);
constexpr int MAXSM = 160;
constexpr int LAG = 3;
constexpr float EPS = 1e-8f;
// SM groups: with many virtual experts, groups of nsm/G SMs each take every G-th VE, so shares are G times longer
// and each SM crosses G times fewer share boundaries.
#ifndef MOE_VPG
#define MOE_VPG 3
#endif
constexpr int VPG = MOE_VPG;
#ifndef MOE_GSEL
#define MOE_GSEL 2
#endif  // minimum VEs per group
struct Params {
  const __nv_bfloat16* x;
  const int* ids;
  const float* wts;
  __nv_bfloat16* out;
  const uint8_t* wpack;
  const float* gs;
  const float* w1;
  __nv_bfloat16* act;  // [MAXVE*VS][I]
  float* ybuf;         // [MAXVE*VS][H]
  float* ssbuf;        // [MAXVE][2 * MAXSM][VS]: per share, one entry per epilogue warp
  float* rbuf;         // [MAXVE][VS]
  int* cnt;
  uint16_t* tokg;  // [nsm][MAXM*8] per-CTA token lists (large-M instantiation)
  uint8_t* segg;   // [nsm][MAXSEG] per-CTA segment tables (large-M instantiation)
  unsigned long long* trace;
  int M, ls, nsm;
  uint8_t gtab[NL + 32 * 8 / MT + 1];  // groups G for nve (host computed: largest divisor G <= 16 of nsm with nve / G >= VPG)
  uint8_t qtab[NL + 32 * 8 / MT + 1];  // nve / G
  uint32_t ptab[17];                   // pool of nsm / G SMs: P | (L13 / P) << 8 | (L13 % P) << 18
};

// This CTA's view of segment j: VE, phase, share start / length (row tiles) and share index.
struct SegE {
  uint8_t v, ph, len, sp;
  uint16_t a, pad;
};

template <int MAXM>
struct Plan {
  using C = Cfg<MAXM>;
  uint32_t mask[NL][MAXM / 32];
  int ecnt[NL], etok0[NL], eve0[NL], eng[NL];
  int nve;
  uint8_t ve_exp[C::MAXVE], ve_n[C::MAXVE];
  uint16_t ve_tok0[C::MAXVE];
  uint16_t tok[MAXM * 8];
  SegE seg[C::MAXSEG];
};

template <int MAXM>
struct Smem {
  uint8_t ring[NSTAGE][SLAB];
  uint8_t stg[VS][SPITCH];  // activation rows, token-major (16 B pad: conflict-free fragment loads)
  float4 red[NRED][NCW][32];
  Plan<MAXM> plan;
  uint64_t full_w[NSTAGE], empty[NSTAGE], red_full[NRED], red_empty[NRED];
  uint64_t stg_full[VS], stg_empty[VS], pub_full[NPUB], pub_empty[NPUB];
  int ready;  // last w2 segment whose activations are complete (set by the watcher)
  uint16_t slot_rt[NSTAGE];  // row tile of the slab in each ring slot (END: no more slabs in the final segment)
  uint16_t red_rt[NRED];     // row tile of the partials in each partial buffer
};
constexpr uint16_t RT_END = 0xFFFF;
constexpr int SS_DYN = 64 * 2 * MAXSM * 8;  // ssbuf offset of the per-row-tile sums of squares of final-segment VEs

// x mod P for 0 <= x < 2^24 with inv = 1 / P (rounded): the float quotient is off by at most one.
__device__ __forceinline__ int fmodp(int x, int P, float inv) {
  int r = x - __float2int_rz(__int2float_rz(x) * inv) * P;
  r += r < 0 ? P : 0;
  r -= r >= P ? P : 0;
  return r;
}
// Per SM-pool constants: P SMs share each segment; w13 / w2 row tiles split as base + (sp < rem).
struct Pool {
  int P, b13, r13, b2, r2;
  float inv;
};
__device__ __forceinline__ Pool make_pool(int P) {
  Pool q;
  q.P = P;
  q.inv = 1.0f / (float)P;
  q.r13 = fmodp(L13, P, q.inv), q.b13 = __float2int_rn((float)(L13 - q.r13) * q.inv);
  q.r2 = fmodp(L2, P, q.inv), q.b2 = __float2int_rn((float)(L2 - q.r2) * q.inv);
  return q;
}

// Segment j -> (VE, phase) and the number of w13 / w2 segments before it. Order: w13 of VEs 0..A-1, then pairs
// (w2 of k, w13 of A+k), then the remaining w2 segments.
__device__ __forceinline__ void seg_pos(int j, int nve, int& ve, int& ph, int& n13, int& n2) {
  const int A = min(nve, LAG), P = nve - A;
  if (j < A) {
    ve = j, ph = 0, n13 = j, n2 = 0;
  } else if (j < A + 2 * P) {
    const int q = j - A, k = q >> 1;
    if (q & 1) {
      ve = A + k, ph = 0, n13 = A + k, n2 = k + 1;
    } else {
      ve = k, ph = 1, n13 = A + k, n2 = k;
    }
  } else {
    const int k = P + (j - A - 2 * P);
    ve = k, ph = 1, n13 = nve, n2 = k;
  }
}
struct Seg {
  int v, ph, a, len, sp;
};
// Share of a segment with phase ph over the pool, rotated by the n13 / n2 segments that precede it in its part.
__device__ __forceinline__ Seg pool_seg(int ph, int n13, int n2, const Pool& q, int idx) {
  Seg s;
  s.v = 0, s.ph = ph;
  const int base = ph ? q.b2 : q.b13, rem = ph ? q.r2 : q.r13;
  const int off = fmodp(n13 * q.r13 + n2 * q.r2, q.P, q.inv);
  s.sp = idx - off;
  s.sp += s.sp < 0 ? q.P : 0;
  s.a = s.sp * base + min(s.sp, rem);
  s.len = base + (s.sp < rem);
  return s;
}
__device__ __forceinline__ Seg load_seg(const SegE& e) {
  Seg s;
  s.v = e.v, s.ph = e.ph, s.len = e.len, s.sp = e.sp, s.a = e.a;
  return s;
}

__device__ __forceinline__ void slab_mma(const uint8_t* wst, int w, int lane, const uint4 (&B)[8], float (&acc)[4]) {
  const uint4* codes = reinterpret_cast<const uint4*>(wst + w * 2048);
  const uint2 sc = reinterpret_cast<const uint2*>(wst + CODEB + w * 256)[lane];
#pragma unroll
  for (int G = 0; G < 4; ++G) {
    const uint4 wd = codes[G * 32 + lane];
    const uint32_t sw = G < 2 ? sc.x : sc.y;
    const int b = (2 * G) & 3;
    const uint32_t Sr = scale_dup(sw, b), Sr8 = scale_dup(sw, b + 1);
    const uint32_t wa[4] = {wd.x, wd.y, wd.z, wd.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      uint32_t a[4];
      dequant(wa[j], Sr, Sr8, a);
      const uint4& bb = B[2 * G + (j >> 1)];
      mma_bf16(acc, a, (j & 1) ? bb.z : bb.x, (j & 1) ? bb.w : bb.y);
    }
  }
}

// Route (token t, local expert e) -> (VE, token slot), matching the plan's balanced split of e's tokens.
template <int MAXM>
__device__ __forceinline__ void route_slot(const Plan<MAXM>& pl, int t, int e, int& v, int& slot) {
  int pos = 0;
  for (int w = 0; w < (t >> 5); ++w) pos += __popc(pl.mask[e][w]);
  pos += __popc(pl.mask[e][t >> 5] & ((1u << (t & 31)) - 1u));
  const int n = pl.ecnt[e], ng = pl.eng[e], bse = n / ng, extra = n % ng;
  const int big = extra * (bse + 1);
  const int gi = pos < big ? pos / (bse + 1) : extra + (pos - big) / bse;
  slot = pos - (gi * bse + min(gi, extra));
  v = pl.eve0[e] + gi;
}

__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.global;" ::: "memory"); }

template <int MAXM>
__global__ void __launch_bounds__(NTHREADS, 1) moeA_kernel(Params p) {
  using C = Cfg<MAXM>;
  extern __shared__ __align__(128) uint8_t smem_raw[];
  Smem<MAXM>& sm = *reinterpret_cast<Smem<MAXM>*>(smem_raw);
  Plan<MAXM>& pl = sm.plan;
  static_assert(MAXM == 32, "kernel A f1 handles up to 32 tokens per launch");
  uint16_t* const tokt = pl.tok;
  SegE* const segt = pl.seg;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nsm = p.nsm, bid = blockIdx.x;
  unsigned long long* tr = kTrace && p.trace ? p.trace + bid * 32 : nullptr;
  unsigned long long* tr2 = kTrace && p.trace ? p.trace + nsm * 32 + bid * 256 : nullptr;
  if (tr && tid == 0) tr[0] = gtimer();
  // Combine slice of this CTA: items [blo, bhi) of M * 512 (8 outputs each); with nsm >= 64 it spans <= 2 tokens.
  const int total = p.M * (H / 8);
  const int per = (total + nsm - 1) / nsm, blo = min(total, bid * per), bhi = min(total, blo + per);
  const int ct0 = blo / (H / 8);
  // ---- plan (identical in every CTA) ----
  const int myid = tid < p.M * 8 ? p.ids[tid] : -1;
  uint64_t pol_first0 = 0, pol_norm0 = 0;
  if (warp == 0) {
    // touch the host tables' constant-bank lines and make the cache policies while the routing loads
    const uint32_t warm = p.gtab[0] ^ p.gtab[64] ^ p.qtab[0] ^ p.qtab[64] ^ p.ptab[0] ^ p.ptab[16];
    asm volatile("" ::"r"(warm));
    pol_first0 = policy_evict_first(), pol_norm0 = policy_evict_normal();
  }
  // Publisher lanes 0..15 own the combine pairs (token ct0 + lane / 8, route lane % 8); their routing is loaded now.
  int cpid = -1;
  float cpw = 0.f;
  if (warp == W_PUB && lane < 16 && ct0 * 8 + lane < p.M * 8) {
    cpid = p.ids[ct0 * 8 + lane];
    cpw = p.wts[ct0 * 8 + lane];
  }
  int early_b = 0, early_slabs = 0;  // producer state for segment 0 issued during the plan (warp 0 lane 0)
  int cprow = -1, cpnsh = 0;          // combine pair of a publisher lane: ybuf row and shares of its sums of squares
  if (tid < NL) pl.mask[tid][0] = 0u;
  if (tid < NSTAGE) {
    mbar_init(&sm.full_w[tid], 1);
    mbar_init(&sm.empty[tid], NCW);
  }
  if (tid >= 32 && tid < 32 + NRED) {
    mbar_init(&sm.red_full[tid - 32], NCW);
    mbar_init(&sm.red_empty[tid - 32], 32);
  }
  if (tid >= 64 && tid < 64 + NPUB) {
    mbar_init(&sm.pub_full[tid - 64], 2);
    mbar_init(&sm.pub_empty[tid - 64], 1);
  }
  if (tid == 0) sm.ready = -1;
  if (tid >= 96 && tid < 96 + VS) {
    mbar_init(&sm.stg_full[tid - 96], 1);
    mbar_init(&sm.stg_empty[tid - 96], NCW);
  }
  __syncthreads();
  {
    const int e = myid - p.ls;
    if ((unsigned)e < NL) atomicOr(&pl.mask[e][0], 1u << (tid >> 3));
  }
  if (tid == 0) fence_mbar_init();
  __syncthreads();
  if (tr && tid == 0) tr[16] = gtimer();  // masks built
  if (warp == 0) {
    const int e = lane;
    const uint32_t m = pl.mask[e][0];
    const int n = __popc(m);
    const int ng = (n + MT - 1) / MT;  // <= 4
    // exclusive prefix sums over experts from ballots of the bits of ng (<= 4) and n (<= 32)
    const uint32_t lower = (1u << lane) - 1u;
    int ve0 = 0, nv = 0, tok0 = 0;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const uint32_t bk = __ballot_sync(0xffffffffu, (ng >> k) & 1);
      ve0 += __popc(bk & lower) << k, nv += __popc(bk) << k;
    }
#pragma unroll
    for (int k = 0; k < 6; ++k) tok0 += __popc(__ballot_sync(0xffffffffu, (n >> k) & 1) & lower) << k;
    // n / ng for ng <= 4 and n <= 32 without a division: (n * {128, 64, 43, 32}[ng - 1]) >> 7
    const int bse = ng ? (n * (int)((0x202B4080u >> (8 * (ng - 1))) & 0xFFu)) >> 7 : 0, extra = n - bse * ng;
    // Early start: segment 0 of this CTA is w13 of VE v0, share sp of a pool of P SMs (no rotation yet). Its
    // first slab, its token rows (one lane each) and its next slabs are issued before the tables are built.
    if (nv > 0) {
      const int g = p.gtab[nv], qq = p.qtab[nv], rr = nv - qq * g;
      const uint32_t pt = p.ptab[rr ? 1 : g];
      const int P = pt & 0xFF, b13 = (pt >> 8) & 0x3FF, r13 = pt >> 18;
      const int gi = rr ? 0 : __float2int_rz(((float)bid + 0.5f) * __frcp_rn((float)P));
      const int v0 = rr ? qq * g : gi, sp = bid - gi * P;
      const int a0 = sp * b13 + min(sp, r13), len0 = b13 + (sp < r13);
      const uint32_t own = __ballot_sync(0xffffffffu, v0 >= ve0 && v0 < ve0 + ng);
      const int ol = __ffs(own) - 1;
      const int ng0 = __shfl_sync(0xffffffffu, ng, ol);
      const uint64_t pol = pol_first0;  // pf: every weight copy evict_first
      const uint8_t* src = p.wpack + ((size_t)ol * EXP_SLABS + a0) * SLAB;
      if (lane == 0) {  // the first weight slab goes out before anything else
        mbar_expect_tx(&sm.full_w[0], SLAB);
        bulk_g2s(sm.ring[0], src, SLAB, &sm.full_w[0], pol);
      }
      const int gi0 = v0 - __shfl_sync(0xffffffffu, ve0, ol);
      const uint32_t m0 = __shfl_sync(0xffffffffu, m, ol);
      const int bse0 = __shfl_sync(0xffffffffu, bse, ol), extra0 = __shfl_sync(0xffffffffu, extra, ol);
      const int T0 = bse0 + (gi0 < extra0), skip = gi0 * bse0 + min(gi0, extra0);
      early_slabs = min(NSTAGE, len0);
      early_b = T0;
      if (lane == 0) mbar_expect_tx(&sm.stg_full[0], T0 * H * 2);
      __syncwarp();
      if (lane < T0) {
        const int t = __fns(m0, 0, skip + lane + 1);
        bulk_g2s(sm.stg[lane], p.x + (size_t)t * H, H * 2, &sm.stg_full[0], pol_norm0);
      } else if (lane >= 8 && lane < 7 + early_slabs) {
        const int i = lane - 7;
        mbar_expect_tx(&sm.full_w[i], SLAB);
        bulk_g2s(sm.ring[i], src + (size_t)i * SLAB, SLAB, &sm.full_w[i], pol);
      }
      if (tr && lane == 0) tr[17] = gtimer();  // early copies issued
    }
    pl.ecnt[e] = n, pl.etok0[e] = tok0, pl.eve0[e] = ve0, pl.eng[e] = ng;
    if (lane == 0) pl.nve = nv;
    int st = 0;
    for (int gq = 0; gq < ng; ++gq) {
      const int gn = bse + (gq < extra);
      pl.ve_exp[ve0 + gq] = (uint8_t)e, pl.ve_n[ve0 + gq] = (uint8_t)gn, pl.ve_tok0[ve0 + gq] = (uint16_t)(tok0 + st);
      st += gn;
    }
  }
  __syncthreads();
  const int nve = pl.nve;
  const int ngrp = nve > 0 ? p.gtab[nve] : 1, gsize = nsm / ngrp, gidx = bid / gsize;
  const int q = nve / ngrp, rem = nve - q * ngrp;
  const int nseg = 2 * q + 2 * rem;
  // Token lists: every local route writes its token at its rank within the expert's (increasing) token list.
  {
    const int e = myid - p.ls;
    if ((unsigned)e < NL) {
      const int t = tid >> 3;
      tokt[pl.etok0[e] + __popc(pl.mask[e][0] & ((1u << t) - 1u))] = (uint16_t)t;
    }
  }
  // Segments: w13 of the rem shared VEs (all SMs), this group's pipeline over its q VEs (gidx, gidx + ngrp, ...),
  // then w2 of the shared VEs.
  if (tid < nseg) {
    const int j = tid;
    Seg sg;
    int v;
    if (j < rem) {
      sg = pool_seg(0, j, 0, make_pool(nsm), bid);
      v = q * ngrp + j;
    } else if (j < rem + 2 * q) {
      int ve, ph, n13, n2;
      seg_pos(j - rem, q, ve, ph, n13, n2);
      sg = pool_seg(ph, n13, n2, make_pool(gsize), bid - gidx * gsize);
      v = gidx + ve * ngrp;
    } else {
      const int i = j - rem - 2 * q;
      sg = pool_seg(1, rem, i, make_pool(nsm), bid);
      v = q * ngrp + i;
    }
    SegE se;
    se.v = (uint8_t)v, se.ph = (uint8_t)sg.ph, se.len = (uint8_t)sg.len, se.sp = (uint8_t)sg.sp;
    se.a = (uint16_t)sg.a, se.pad = 0;
    if (j == nseg - 1) se.a = 0, se.len = 0, se.pad = 1;  // claimed dynamically
    segt[j] = se;
  }
  __syncthreads();
  if (tr && tid == 0) tr[1] = gtimer();

  if (warp == 0) {
    // ---- weight producer: each share's activation rows (8 KB bulk copies), then its weight slabs ----
    if (lane == 0) {
      const uint64_t pol_first = policy_evict_first(), pol_norm = policy_evict_normal();
      uint32_t it = 0;
      int R = 0, released = 0, rel = 0;
      for (int j = 0; j < nseg; ++j) {
        const Seg sg = load_seg(segt[j]);
        const int e = pl.ve_exp[sg.v], T = pl.ve_n[sg.v];
        while (R + T - released > VS) {
          mbar_wait(&sm.stg_empty[rel % VS], (rel / VS) & 1);
          released += pl.ve_n[segt[rel].v];
          ++rel;
        }
        if (sg.ph) {
          while (ld_acquire_cta(&sm.ready) < j) {
          }
          fence_proxy_async();
        }
        if (j > 0 || !early_b) {
          mbar_expect_tx(&sm.stg_full[j % VS], T * H * 2);
          for (int n = 0; n < T; ++n) {
            const __nv_bfloat16* row =
                sg.ph ? p.act + (size_t)(sg.v * VS + n) * I : p.x + (size_t)tokt[pl.ve_tok0[sg.v] + n] * H;
            bulk_g2s(sm.stg[(R + n) % VS], row, H * 2, &sm.stg_full[j % VS], pol_norm);
          }
        }
        R += T;
        const uint64_t pol = pol_first;  // pf
        const uint8_t* src = p.wpack + ((size_t)e * EXP_SLABS + (sg.ph ? L13 : 0) + sg.a) * SLAB;
        if (segt[j].pad) {
          // final segment: claim row tiles until the VE's counter passes L2; then an END slot
          int* const claim = p.cnt + C::C_W2 + sg.v;
          // Two claims in flight while the pool has more than two tiles per SM left, then one (an SM holding two
          // claims when the pool runs dry finishes a slab after the others).
          const int tail = L2 - 2 * (rem > 0 ? nsm : gsize);
          int r0 = atomicAdd(claim, 1);
          int r1 = r0 < tail ? atomicAdd(claim, 1) : -1;  // ordered: r1 > r0
          for (;;) {
            const int s = it % NSTAGE;
            if (it >= NSTAGE) mbar_wait_sleep(&sm.empty[s], ((it / NSTAGE) - 1) & 1);
            if (r0 >= L2) {
              sm.slot_rt[s] = RT_END;
              mbar_arrive(&sm.full_w[s]);
              ++it;
              break;
            }
            sm.slot_rt[s] = (uint16_t)r0;
            mbar_expect_tx(&sm.full_w[s], SLAB);
            bulk_g2s(sm.ring[s], src + (size_t)r0 * SLAB, SLAB, &sm.full_w[s], pol);
            ++it;
            if (r1 >= 0) {
              r0 = r1;
              r1 = r0 < tail ? atomicAdd(claim, 1) : -1;
            } else {
              r0 = atomicAdd(claim, 1);  // its latency overlaps the wait for the next free slot
            }
          }
          continue;
        }
        for (int i = (j == 0 ? early_slabs : 0); i < sg.len; ++i) {
          const uint32_t it2 = it + i;
          const int s = it2 % NSTAGE;
          if (it2 >= NSTAGE) mbar_wait_sleep(&sm.empty[s], ((it2 / NSTAGE) - 1) & 1);
          mbar_expect_tx(&sm.full_w[s], SLAB);
          bulk_g2s(sm.ring[s], src + (size_t)i * SLAB, SLAB, &sm.full_w[s], pol);
          if (tr && bid == 0 && it2 < 64) tr2[it2] = gtimer();
        }
        it += sg.len;
      }
      if (tr) tr[5] = gtimer();
    }
  } else if (warp == W_BPROD) {
    // ---- dependency watcher: w2 segment j's activations are complete once all 16 K chunks are published ----
    for (int j = 0; j < nseg; ++j) {
      const Seg sg = load_seg(segt[j]);
      if (!sg.ph) continue;
      if (lane < NCW) spin_ge(p.cnt + C::C_ACT + sg.v * 16 + lane, 32);
      __syncwarp();
      if (lane == 0) st_release_cta(&sm.ready, j);
      if (tr && lane == 0 && !tr[20]) tr[20] = gtimer();  // first w2 share's dependency met
    }
  } else if (warp == W_EPI || warp == W_EPI2) {
    // ---- epilogue: sum the 16 partial tiles of each slab; warp W_EPI takes even slabs, W_EPI2 odd ones ----
    const int r = lane >> 2, c = lane & 3, par = warp == W_EPI2;
    uint32_t rit = 0;
    int k13 = 0;
    long long pwait = 0;
    for (int j = 0; j < nseg; ++j) {
      const Seg sg = load_seg(segt[j]);
      const int v = sg.v, e = pl.ve_exp[v], T = pl.ve_n[v];
      const float g = p.gs[sg.ph * 32 + e];
      float ss0 = 0.f, ss1 = 0.f;
      if (segt[j].pad) {
        // final segment (w2): partial buffers of this warp's parity until END; sums of squares per row tile
        for (;; ++rit) {
          if ((int)(rit & 1) != par) continue;
          const int rs = rit % NRED;
          mbar_wait_sleep(&sm.red_full[rs], (rit / NRED) & 1);
          const int i = sm.red_rt[rs];
          if (i == RT_END) break;
          float4 s = sm.red[rs][0][lane];
#pragma unroll
          for (int w = 1; w < NCW; ++w) {
            const float4 f = sm.red[rs][w][lane];
            s.x += f.x, s.y += f.y, s.z += f.z, s.w += f.w;
          }
          mbar_arrive_after(&sm.red_empty[rs], s);
          const float w0 = __ldg(p.w1 + 16 * i + r), w1v = __ldg(p.w1 + 16 * i + r + 8);
          const int n0 = 2 * c, o0 = 16 * i + r, o1 = o0 + 8;
          const float y00 = s.x * g, y01 = s.y * g, y10 = s.z * g, y11 = s.w * g;
          float t0s = (y00 * w0) * (y00 * w0) + (y10 * w1v) * (y10 * w1v);
          float t1s = (y01 * w0) * (y01 * w0) + (y11 * w1v) * (y11 * w1v);
          if (n0 < T) {
            p.ybuf[(size_t)(v * VS + n0) * H + o0] = y00;
            p.ybuf[(size_t)(v * VS + n0) * H + o1] = y10;
          }
          if (n0 + 1 < T) {
            p.ybuf[(size_t)(v * VS + n0 + 1) * H + o0] = y01;
            p.ybuf[(size_t)(v * VS + n0 + 1) * H + o1] = y11;
          }
#pragma unroll
          for (int o = 4; o < 32; o <<= 1) {
            t0s += __shfl_xor_sync(0xffffffffu, t0s, o);
            t1s += __shfl_xor_sync(0xffffffffu, t1s, o);
          }
          if (lane < 4) {
            float* const sp = p.ssbuf + SS_DYN + ((size_t)v * L2 + i) * VS + 2 * lane;
            sp[0] = t0s, sp[1] = t1s;
          }
        }
        ++rit;
        break;  // the final segment is the last
      }
      for (int i = sg.a; i < sg.a + sg.len; ++i, ++rit) {
        if ((int)(rit & 1) != par) continue;
        const int rs = rit % NRED;
        float w0 = 0.f, w1v = 0.f;
        if (sg.ph) w0 = __ldg(p.w1 + 16 * i + r), w1v = __ldg(p.w1 + 16 * i + r + 8);
        const long long t0 = tclock();
        mbar_wait_sleep(&sm.red_full[rs], (rit / NRED) & 1);
        pwait += tclock() - t0;
        float4 s = sm.red[rs][0][lane];
#pragma unroll
        for (int w = 1; w < NCW; ++w) {
          const float4 f = sm.red[rs][w][lane];
          s.x += f.x, s.y += f.y, s.z += f.z, s.w += f.w;
        }
        mbar_arrive_after(&sm.red_empty[rs], s);
        const int n0 = 2 * c;
        if (sg.ph == 0) {
          const int ii = 8 * i + r;
          if (n0 < T) p.act[(size_t)(v * VS + n0) * I + ii] = __float2bfloat16_rn(silu_f(s.x * g) * (s.z * g));
          if (n0 + 1 < T) p.act[(size_t)(v * VS + n0 + 1) * I + ii] = __float2bfloat16_rn(silu_f(s.y * g) * (s.w * g));
        } else {
          const int o0 = 16 * i + r, o1 = o0 + 8;
          const float y00 = s.x * g, y01 = s.y * g, y10 = s.z * g, y11 = s.w * g;
          ss0 += (y00 * w0) * (y00 * w0) + (y10 * w1v) * (y10 * w1v);
          ss1 += (y01 * w0) * (y01 * w0) + (y11 * w1v) * (y11 * w1v);
          if (n0 < T) {
            p.ybuf[(size_t)(v * VS + n0) * H + o0] = y00;
            p.ybuf[(size_t)(v * VS + n0) * H + o1] = y10;
          }
          if (n0 + 1 < T) {
            p.ybuf[(size_t)(v * VS + n0 + 1) * H + o0] = y01;
            p.ybuf[(size_t)(v * VS + n0 + 1) * H + o1] = y11;
          }
        }
      }
      if (sg.ph) {
#pragma unroll
        for (int o = 4; o < 32; o <<= 1) {
          ss0 += __shfl_xor_sync(0xffffffffu, ss0, o);
          ss1 += __shfl_xor_sync(0xffffffffu, ss1, o);
        }
        if (lane < 4) {
          p.ssbuf[(v * 2 * MAXSM + 2 * sg.sp + par) * VS + 2 * lane] = ss0;
          p.ssbuf[(v * 2 * MAXSM + 2 * sg.sp + par) * VS + 2 * lane + 1] = ss1;
        }
      }
      if (sg.ph) continue;  // y and sums of squares are read only after the grid barrier
      __threadfence();  // this warp's act stores must be visible before the publisher's counter update
      __syncwarp();
      if (lane == 0) {
        const int q = k13 % NPUB;
        if (k13 >= NPUB) mbar_wait(&sm.pub_empty[q], ((k13 / NPUB) - 1) & 1);
        mbar_arrive(&sm.pub_full[q]);
      }
      ++k13;
    }
    if (tr && lane == 0 && par) tr[6] = gtimer(), tr[13] = pwait;
    if (tr && lane == 0 && !par) tr[12] = gtimer();
  } else if (warp == W_PUB) {
    // ---- publisher: make finished w13 shares visible to other SMs ----
    if (lane < 16) {
      const int t = ct0 + (lane >> 3), e = cpid - p.ls;
      if (t < p.M && (unsigned)e < NL) {
        int v, slot;
        route_slot(pl, t, e, v, slot);
        cprow = v * VS + slot;
        cpnsh = 2 * (v < q * ngrp ? min(L2, gsize) : min(L2, nsm));
        // final-segment VEs: the last shared VE, or (no shared VEs) each group's last VE
        if (rem > 0 ? v == nve - 1 : v >= (q - 1) * ngrp) cpnsh = 0;
      }
    }
    int k13 = 0;
    for (int j = 0; j < nseg; ++j) {
      const Seg sg = load_seg(segt[j]);
      if (sg.ph) continue;
      const int q = k13 % NPUB;
      mbar_wait_sleep(&sm.pub_full[q], (k13 / NPUB) & 1);
      __threadfence();
      if (lane == 0) {
        // Credit every 32-row-tile chunk the share covers (a share can span several with few SMs per group).
        for (int c = sg.a >> 5; c <= (sg.a + sg.len - 1) >> 5; ++c)
          atomicAdd(p.cnt + C::C_ACT + sg.v * 16 + c, min(sg.a + sg.len, 32 * c + 32) - max(sg.a, 32 * c));
        mbar_arrive(&sm.pub_empty[q]);
        if (tr && !tr[21]) tr[21] = gtimer();  // first w13 share published
      }
      ++k13;
    }
    if (tr && lane == 0) tr[7] = gtimer();
  } else {
    // ---- consumers ----
    const int w = warp - W_CONS;
    const int n = lane >> 2, c = lane & 3;
    uint4 B[8];
#pragma unroll
    for (int q = 0; q < 8; ++q) B[q] = make_uint4(0, 0, 0, 0);
    uint32_t it = 0, rit = 0;
    int R = 0;
    long long pww = 0, pwb = 0, pmma = 0, pred = 0;
    const long long tstart = tclock();
    const unsigned long long gstart = kTrace ? gtimer() : 0;
    for (int j = 0; j < nseg; ++j) {
      const Seg sg = load_seg(segt[j]);
      const long long tb = tclock();
      mbar_wait(&sm.stg_full[j % VS], (j / VS) & 1);
      const uint8_t* src = sm.stg[(R + n) % VS] + 512 * w + 32 * c;
      const int Tj = pl.ve_n[sg.v];
      R += Tj;
      // Rows are 8 KB apart (same banks); odd-token lanes load the two 16 B halves in the other order so each
      // quarter-warp load touches 8 distinct bank groups.
      // Lanes of absent tokens (n >= T) skip the loads; their B columns are never stored.
      const int sw = (n & 1) * 16;
      if (n < Tj) {
#pragma unroll
        for (int G = 0; G < 4; ++G) {
          const uint4 h0 = *reinterpret_cast<const uint4*>(src + 128 * G + sw);
          const uint4 h1 = *reinterpret_cast<const uint4*>(src + 128 * G + 16 - sw);
          B[2 * G] = sw ? h1 : h0;
          B[2 * G + 1] = sw ? h0 : h1;
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(&sm.stg_empty[j % VS]);
      if (tr && lane == 0 && w == 0 && sg.ph && !tr[19]) tr[19] = gtimer();  // first w2 share's activations in hand
      pwb += tclock() - tb;
      if (segt[j].pad) {
        // final segment: slabs until END; each partial buffer carries its row tile; then END to both epilogue warps
        for (;; ++it) {
          const int s = it % NSTAGE;
          mbar_wait(&sm.full_w[s], (it / NSTAGE) & 1);
          const uint16_t rt = sm.slot_rt[s];
          if (rt == RT_END) break;
          if (tr && lane == 0 && w == 0) tr[24] = gtimer();  // last slab in hand
          float acc[4] = {0.f, 0.f, 0.f, 0.f};
          slab_mma(sm.ring[s], w, lane, B, acc);
          __syncwarp();
          if (lane == 0) mbar_arrive(&sm.empty[s]);
          const int rs = rit % NRED;
          if (rit >= NRED) mbar_wait(&sm.red_empty[rs], ((rit / NRED) - 1) & 1);
          sm.red[rs][w][lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
          if (w == 0 && lane == 0) sm.red_rt[rs] = rt;
          __syncwarp();
          if (lane == 0) mbar_arrive(&sm.red_full[rs]);
          ++rit;
        }
        ++it;
        for (int k = 0; k < NRED; ++k, ++rit) {
          const int rs = rit % NRED;
          if (rit >= NRED) mbar_wait(&sm.red_empty[rs], ((rit / NRED) - 1) & 1);
          if (w == 0 && lane == 0) sm.red_rt[rs] = RT_END;
          __syncwarp();
          if (lane == 0) mbar_arrive(&sm.red_full[rs]);
        }
        continue;
      }
      for (int i = 0; i < sg.len; ++i, ++it, ++rit) {
        const int s = it % NSTAGE;
        const long long t0 = tclock();
        mbar_wait(&sm.full_w[s], (it / NSTAGE) & 1);
        const long long t1 = tclock();
        if (tr && bid == 0 && lane == 0 && w == 0 && it < 64) tr2[64 + it] = gtimer();
        if (tr && lane == 0 && w == 0) {
          if (it == 0) tr[18] = gtimer();  // first slab in hand
          tr[24] = gtimer();               // last slab in hand
        }
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        slab_mma(sm.ring[s], w, lane, B, acc);
        __syncwarp();
        if (lane == 0) mbar_arrive(&sm.empty[s]);
        const long long t2 = tclock();
        const int rs = rit % NRED;
        if (rit >= NRED) mbar_wait(&sm.red_empty[rs], ((rit / NRED) - 1) & 1);
        sm.red[rs][w][lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
        __syncwarp();
        if (lane == 0) mbar_arrive(&sm.red_full[rs]);
        const long long t3 = tclock();
        if (tr && bid == 0 && lane == 0 && w == 0 && it < 64) tr2[128 + it] = gtimer();
        pww += t1 - t0, pmma += t2 - t1, pred += t3 - t2;
      }
    }
    if (tr && bid < 4 && lane == 0) {  // per consumer warp (CTAs 0..3): MMA, partial-store and weight-wait cycles
      unsigned long long* tw = p.trace + p.nsm * 32 + bid * 256 + 192;
      tw[w] = pmma, tw[16 + w] = pred, tw[32 + w] = pww;
    }
    if (tr && tid == 32 * W_CONS) {
      tr[2] = gtimer();
      tr[8] = pww, tr[9] = pwb, tr[10] = pmma, tr[11] = pred, tr[15] = it;
      tr[14] = (tclock() - tstart) * 1000 / (long long)(gtimer() - gstart + 1);
    }
  }
  __syncthreads();  // thread 0's fence below makes every warp's global stores visible before its barrier arrival
  // The red buffers are free now: combine pair rows, share counts, weights and norm factors.
  int* const crow = reinterpret_cast<int*>(&sm.red[0][0][0]);
  int* const cnsh = crow + 16;
  float* const cwt = reinterpret_cast<float*>(crow + 32);
  float* const cfac = cwt + 16;
  if (warp == W_PUB && lane < 16) crow[lane] = cprow, cnsh[lane] = cpnsh, cwt[lane] = cpw;
  if (tr && tid == 0) tr[23] = gtimer();  // CTA done, arriving at the grid barrier
  // ---- grid barrier: the counter only grows (each launch adds nsm), so it never needs resetting ----
  if (tid == 0) {
    __threadfence();
    const int old = atomicAdd(p.cnt + C::C_BAR, 1);
    const int target = (old / nsm + 1) * nsm;
    while (ld_acquire(p.cnt + C::C_BAR) < target) __nanosleep(20);
  }
  __syncthreads();
  if (tr && tid == 0) tr[3] = gtimer();
  // This launch's dependency counters are no longer read: zero them for the next launch.
  for (int i = bid * NTHREADS + tid; i < C::C_BAR; i += nsm * NTHREADS) p.cnt[i] = 0;
  // ---- combine: out[t] = sum_k g * y * (1 + w) * rsqrt(mean((y (1 + w))^2) + eps). The y rows of each item's
  // first two routes are loaded while one warp per pair reduces its sums of squares. ----
  if (blo < bhi) {
    const int qt = tid & 3, idx = blo + (tid >> 2);  // 4 threads per item (host: per <= NTHREADS / 4)
    const bool item = idx < bhi;
    const int t = idx / (H / 8), qq = idx - t * (H / 8), pb = (t - ct0) * 8;
    const int rowA = item ? crow[pb + 2 * qt] : -1, rowB = item ? crow[pb + 2 * qt + 1] : -1;
    float4 ya0 = make_float4(0.f, 0.f, 0.f, 0.f), ya1 = ya0, yb0 = ya0, yb1 = ya0, w0 = ya0, w1 = ya0;
    if (rowA >= 0) {
      const float* y = p.ybuf + (size_t)rowA * H + 8 * qq;
      ya0 = ldcg4(y), ya1 = ldcg4(y + 4);
    }
    if (rowB >= 0) {
      const float* y = p.ybuf + (size_t)rowB * H + 8 * qq;
      yb0 = ldcg4(y), yb1 = ldcg4(y + 4);
    }
    if (item && qt == 0) {
      w0 = *reinterpret_cast<const float4*>(p.w1 + 8 * qq);
      w1 = *reinterpret_cast<const float4*>(p.w1 + 8 * qq + 4);
    }
    if (warp < 16) {
      const int row = crow[warp];
      float f = 0.f;
      if (row >= 0) {
        const int v = row / VS, slot = row % VS, nsh = cnsh[warp];
        float sacc = 0.f;
        if (nsh == 0) {
#pragma unroll
          for (int k = 0; k < L2 / 32; ++k) sacc += __ldcg(p.ssbuf + SS_DYN + ((size_t)v * L2 + lane + 32 * k) * VS + slot);
        } else {
#pragma unroll
          for (int k = 0; k < (2 * MAXSM + 31) / 32; ++k) {
            const int s2 = lane + 32 * k;
            if (s2 < nsh) sacc += __ldcg(p.ssbuf + (v * 2 * MAXSM + s2) * VS + slot);
          }
        }
        sacc = warp_sum(sacc);
        f = cwt[warp] * rsqrtf(sacc * (1.0f / H) + EPS);
      }
      if (lane == 0) cfac[warp] = f;
    }
    __syncthreads();
    if (tr && tid == 0) tr[22] = gtimer();  // combine inputs in hand
    const float fa = rowA >= 0 ? cfac[pb + 2 * qt] : 0.f, fb = rowB >= 0 ? cfac[pb + 2 * qt + 1] : 0.f;
    float o[8] = {fa * ya0.x + fb * yb0.x, fa * ya0.y + fb * yb0.y, fa * ya0.z + fb * yb0.z, fa * ya0.w + fb * yb0.w,
                  fa * ya1.x + fb * yb1.x, fa * ya1.y + fb * yb1.y, fa * ya1.z + fb * yb1.z, fa * ya1.w + fb * yb1.w};
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      o[u] += __shfl_xor_sync(0xffffffffu, o[u], 1);
      o[u] += __shfl_xor_sync(0xffffffffu, o[u], 2);
    }
    if (item && qt == 0) {
      uint4 res;
      res.x = pack_bf16(o[0] * w0.x, o[1] * w0.y);
      res.y = pack_bf16(o[2] * w0.z, o[3] * w0.w);
      res.z = pack_bf16(o[4] * w1.x, o[5] * w1.y);
      res.w = pack_bf16(o[6] * w1.z, o[7] * w1.w);
      *reinterpret_cast<uint4*>(p.out + (size_t)t * H + 8 * qq) = res;
    }
  }
  if (tr && tid == 0) tr[4] = gtimer();
}

}  // namespace mA

void moeA_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor wts, torch::Tensor out, torch::Tensor wpack,
                  torch::Tensor gs, torch::Tensor w1, torch::Tensor act, torch::Tensor ybuf, torch::Tensor ssbuf,
                  torch::Tensor rbuf, torch::Tensor counters, torch::Tensor tokg, torch::Tensor segg,
                  torch::Tensor trace, int64_t local_start, int64_t nsm) {
  mA::Params p;
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.ids = ids.data_ptr<int>();
  p.wts = wts.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.wpack = wpack.data_ptr<uint8_t>();
  p.gs = gs.data_ptr<float>();
  p.w1 = w1.data_ptr<float>();
  p.act = reinterpret_cast<__nv_bfloat16*>(act.data_ptr());
  p.ybuf = ybuf.data_ptr<float>();
  p.ssbuf = ssbuf.data_ptr<float>();
  p.rbuf = rbuf.data_ptr<float>();
  p.cnt = counters.data_ptr<int>();
  p.tokg = reinterpret_cast<uint16_t*>(tokg.data_ptr());
  p.segg = reinterpret_cast<uint8_t*>(segg.data_ptr());
  p.trace = trace.numel() ? reinterpret_cast<unsigned long long*>(trace.data_ptr()) : nullptr;
  p.M = x.size(0);
  p.ls = local_start;
  p.nsm = nsm;
  TORCH_CHECK(p.M >= 1 && p.M <= 32, "kernel A f1: 1..32 tokens per launch");
  TORCH_CHECK(nsm >= 98 && nsm <= mA::MAXSM, "kernel A f27: 98..160 SMs (combine: <= NTHREADS / 4 items per CTA)");
  for (int nv = 0; nv < (int)sizeof(p.gtab); ++nv) {
    int g = 1;
#if MOE_GSEL == 0
    for (int c = 16; c > 1; --c)
      if (nsm % c == 0 && nv / c >= mA::VPG) {
        g = c;
        break;
      }
#else
    // fewest segments per SM (2 (q + rem)), then fewest shared VEs, among groups with q >= MOE_GSEL VEs each
    int best = 4 * nv;  // G = 1
    for (int c = 2; c <= 16; ++c) {
      if (nsm % c || nv / c < MOE_GSEL) continue;
      const int qq = nv / c, rr = nv - qq * c, cost = 4 * (qq + rr) + (rr > 0);
      if (cost <= best) best = cost, g = c;
    }
#endif
    p.gtab[nv] = (uint8_t)g;
    p.qtab[nv] = (uint8_t)(nv / g);
  }
  for (int g = 1; g <= 16; ++g) {
    const int P = nsm / g;
    p.ptab[g] = (nsm % g) ? 0u : (uint32_t)P | (uint32_t)(mA::L13 / P) << 8 | (uint32_t)(mA::L13 % P) << 18;
  }
  p.ptab[0] = 0u;
  auto stream = at::cuda::getCurrentCUDAStream();
  static bool attr = false;
  const int smem = sizeof(mA::Smem<32>);
  if (!attr) {
    cudaFuncSetAttribute(mA::moeA_kernel<32>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    attr = true;
  }
  mA::moeA_kernel<32><<<nsm, mA::NTHREADS, smem, stream>>>(p);
}
#define MOE_WF_EARLY 1
#define MOE_WIDE 1
#define MOE_WGS_WIDE 1
// Kernel W (verify sizes): kernel R's unit schedule with warpgroup MMAs (wgmma, A from registers, B from smem).
//
// A unit is 256 weight rows of one (virtual expert of <= 32 tokens, matrix) over all 4096 K, streamed as 16 stages:
// a 36 KB slab (256 rows x 256 K) plus that K chunk of the VE's activations, already laid out in global memory as
// the wgmma B operand image (core matrices of 8 tokens x 8 K, 4 KB per 8 tokens). Consumer warp w (warpgroup w / 4)
// expands row tile w of the unit (16 rows x 256 K per stage) to BF16 A fragments in registers exactly as kernel A
// does, and each warpgroup issues m64nNk16 wgmmas (N = 8 * ceil(T / 8)) that accumulate 64 rows x N tokens in FP32
// over the whole unit; no cross-warp reduction is needed. x rows are scattered into the B image by a pre-pass at
// kernel start; w13 epilogues write the w2 input activations straight into it. Units are taken from a global
// counter in pipelined segment order (w13 of VE k+LAG before w2 of VE k), VEs by decreasing size.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#ifndef MOE_TRACE
#define MOE_TRACE 0
#endif
// moe_fixed (wf series): 1 = barrier with a monotonic counter and a per-token combine that computes the norm from
// the y rows (no sum-of-squares partials); 0 = the w15 end.
#ifndef MOE_WF_END
#define MOE_WF_END 1
#endif
// moe_fixed: the last MOE_WF_F units (w2 units of the final segment, at most) are split by K into MOE_WF_NP pieces
// of NSTG / MOE_WF_NP stages, taken from the same counter, so the SMs run out of work at nearly the same time.
// Each piece writes its partial sums to its own plane of ypart; the combine adds the planes in a fixed order.
#ifndef MOE_WF_F
#define MOE_WF_F 64
#endif
#ifndef MOE_WF_EARLY
#define MOE_WF_EARLY NSTAGE  // weight slabs of the first unit issued right after the plan
#endif
#ifndef MOE_WF_NP
#define MOE_WF_NP 4
#endif
// moe_fixed: 1 = w2 outputs stored with an L2 evict-last hint, so the combine reads them from L2
#ifndef MOE_WF_YLAST
#define MOE_WF_YLAST 1
#endif
// moe_fixed timing experiment: 0 = no combine (outputs not written)
#ifndef MOE_WF_COMBINE
#define MOE_WF_COMBINE 1
#endif

namespace mW {
using namespace m2;

constexpr bool kTrace = MOE_TRACE != 0;
__device__ __forceinline__ long long tclock() { return kTrace ? clock64() : 0; }

// moe_fixed (wf26): with MOE_WIDE, experts with 33..64 tokens form one wide VE (more than 64: ceil(n / 64) VEs)
// whose units expand each weight once for both 32-token halves. VS = rows per VE (ybuf, partial planes, slots).
#ifndef MOE_WIDE
#define MOE_WIDE 1
#endif
constexpr int NL = 32, MT = MOE_WIDE ? 64 : 32, VS = 64, MAXM = 256;
constexpr int MAXVE = NL + MAXM * 8 / 32;
constexpr int U13 = 32, U2 = 16, UPE = U13 + U2, NSTG = 16;  // units per w13 / w2 / expert, stages per unit
constexpr int SLAB = 36864, CODEB = 32768;
constexpr int IMG = 32 * 512;  // B image of 32 tokens x one stage: [n8 group 4][k16 step 16][K half 2][8 tokens][16 B]
constexpr int IMG2 = 2 * IMG;  // global image block per (VE, stage): tokens 0-31, then 32-63 (wide VEs)
#ifndef MOE_WNSTAGE
#define MOE_WNSTAGE 4
#endif
constexpr int NSTAGE = MOE_WNSTAGE;
static_assert(NSTG % NSTAGE == 0, "every unit starts at ring slot 0, so slots and descriptors are compile-time");
// Warps 0..15: four consumer warpgroups (setmaxnreg up to MOE_WREG registers). Warps 16..19: the producer
// warpgroup (warp 16 streams, all four shrink to 32 registers and leave after streaming).
constexpr int NCW = 16, W_PROD = 16, NCT = 32 * NCW;
constexpr int NTHREADS = 32 * (NCW + 4);
#ifndef MOE_WREG
#define MOE_WREG 112
#endif
#ifndef MOE_WGS
#define MOE_WGS 2
#endif
constexpr int GS = MOE_WGS;  // k16 steps per wgmma commit group
constexpr int mW_GS = GS;
#ifndef MOE_WGS_WIDE
#define MOE_WGS_WIDE 1
#endif
#ifndef MOE_WMMA_NT
#define MOE_WMMA_NT 1
#endif
#ifndef MOE_RLAG
#define MOE_RLAG 12
#endif
constexpr int LAG = MOE_RLAG;
// x and the routing weights are a predecessor's outputs when the kernel launches as a PDL dependent: load them
// coherently (ld.global.cg), never through the non-coherent path, which the compiler may hoist above the wait.
#define XLD __ldcg
constexpr int NP = MOE_WF_NP, FMAX = 128;
static_assert(MOE_WF_F <= FMAX && NSTG % (NP * NSTAGE) == 0, "pieces are whole ring rounds");
static_assert(!MOE_WF_F || MOE_WF_END, "split units need the per-token combine");
constexpr int NSS = U2 * NCW;  // sum-of-squares partials per (VE, token): one per (w2 unit, warp)
constexpr float EPS = 1e-8f;
constexpr int C_ACT = 0, C_X = MAXVE * 16, C_BAR = C_X + MAXVE, C_FIN = C_BAR + 1, C_NEXT = C_FIN + 1;

struct Params {
  const __nv_bfloat16* x;
  const int* ids;
  const float* wts;
  __nv_bfloat16* out;
  const uint8_t* wpack;  // [NL][UPE units][NSTG][SLAB]
  const float* gs;
  const float* w1;
  uint8_t* ximg;    // [MAXVE][16 stages][IMG2] x rows of each VE as B images
  uint8_t* actimg;  // [MAXVE][16 stages][IMG2] w2 input activations as B images
  float* ybuf;      // [MAXVE][VS][H]
  float* ssbuf;     // [MAXVE][VS][NSS] (MOE_WF_END 0)
  float* ypart;     // [FMAX * NP][VS][256]: partial w2 outputs of the split units' pieces (same tensor)
  int* cnt;
  unsigned long long* trace;
  int M, ls, nsm;
};

constexpr int CT = 2;  // tokens combined per CTA (host: 2 * nsm >= M)
struct Plan {
  uint32_t mask[NL][MAXM / 32];
  int ecnt[NL], eve0[NL], eng[NL];
  int nve;
  uint8_t ve_exp[MAXVE], ve_n[MAXVE];
  uint8_t order[MAXVE];   // processing order: VEs by decreasing token count (cheapest units last), ties by index
  uint8_t ve_rank[MAXVE];  // processing position of v
  int cexp[CT * 8];  // local experts of the routes of this CTA's combine tokens bid, bid + nsm (-1: not local)
  // combine entries (local routes of those tokens, in route order): ybuf row, routing-weight index, token j
  int cn, cent_row[CT * 8], cent_widx[CT * 8], cent_j[CT * 8];
  int cent_gb[CT * 8];   // unit index of the entry's w2 chunk 0
  int cent_us[CT * 8];   // chunks [0, us) are whole units, [us, 16) split into NP pieces
  int cent_npl[CT * 8];  // staging slots the entry needs: 1, or NP when any chunk is split
  int cent_dup[CT * 8];  // the token routes to this expert twice: the image row is written once
  float cent_g[CT * 8];  // routing weights (loaded before the grid barrier)
};

struct Smem {
  uint8_t ring[NSTAGE][SLAB];
  uint8_t bimg[NSTAGE][IMG];
  Plan plan;
  uint64_t full[NSTAGE], empty[NSTAGE];
  uint64_t uq_full[4];  // unit ids taken by the producer, handed to the consumers
  int uq[4];
};

// Byte offset of K element k (0..255 within a stage) of token n in a B image. Kernel A's K order: k16 step
// (G, j) of a 64-wide group holds, for lane quad c, physical K 64G + 16c + 4j + {0,1} (logical k 2c, 2c+1, core
// matrix half 0) and + {2,3} (logical 2c+8, 2c+9, half 1).
__device__ __forceinline__ int img_off(int k, int n) {
  const int G = k >> 6, c = (k >> 4) & 3, j = (k >> 2) & 3, h = (k >> 1) & 1, e = k & 1;
  return ((((n >> 3) * 16 + 4 * G + j) * 2 + h) * 8 + (n & 7)) * 16 + c * 4 + e * 2;
}

// Global unit g -> (VE position k in processing order, phase, unit u within the matrix), closed form of the
// pipelined order: w13 of k < A, then pairs (w2 of k, w13 of A + k), then the remaining w2.
__device__ __forceinline__ void unit_pos(int g, int nve, int& k, int& ph, int& u) {
  const int A = min(nve, LAG), P = nve - A;
  if (g < A * U13) {
    k = g / U13, ph = 0, u = g % U13;
    return;
  }
  g -= A * U13;
  if (g < P * UPE) {
    const int pr = g / UPE, r = g % UPE;
    if (r < U2) {
      k = pr, ph = 1, u = r;
    } else {
      k = A + pr, ph = 0, u = r - U2;
    }
    return;
  }
  g -= P * UPE;
  k = P + g / U2, ph = 1, u = g % U2;
}

__device__ __forceinline__ void mbar_arrive_dep(uint64_t* bar, float x) {
  uint32_t a = smem_u32(bar);
  asm volatile("" : "+r"(a) : "f"(x));
  asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];" ::"r"(a) : "memory");
}
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.global;" ::: "memory"); }
__device__ __forceinline__ uint64_t policy_evict_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ void st_y(float* a, float v, uint64_t pol) {
  if (MOE_WF_YLAST)
    asm volatile("st.global.L2::cache_hint.f32 [%0], %1, %2;" ::"l"(a), "f"(v), "l"(pol) : "memory");
  else
    *a = v;
}

__device__ __forceinline__ void st_y_if(float* a, float v, uint64_t pol, bool pr) {
  if (MOE_WF_YLAST)
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %3, 0;\n @p st.global.L2::cache_hint.f32 [%0], %1, %2;\n}" ::"l"(a),
                 "f"(v), "l"(pol), "r"((int)pr)
                 : "memory");
  else
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %2, 0;\n @p st.global.f32 [%0], %1;\n}" ::"l"(a), "f"(v),
                 "r"((int)pr)
                 : "memory");
}
__device__ __forceinline__ void st_u32_if(uint8_t* a, uint32_t v, bool pr) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %2, 0;\n @p st.global.b32 [%0], %1;\n}" ::"l"(a), "r"(v),
               "r"((int)pr)
               : "memory");
}
__device__ __forceinline__ float silu_fast(float x) { return __fdividef(x, 1.0f + __expf(-x)); }

// wgmma helpers. Descriptor: K-major, no swizzle; leading (K) byte offset 128 (the two 8-wide K halves of a k16
// step), stride (N) byte offset 4096 (n8 groups).
__device__ __forceinline__ uint64_t bdesc(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(4096 >> 4) << 32);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}
template <int NT>
__device__ __forceinline__ void wg_mma(float (&d)[NT * 4], const uint32_t (&a)[4], uint64_t desc, int acc);
template <>
__device__ __forceinline__ void wg_mma<1>(float (&d)[4], const uint32_t (&a)[4], uint64_t desc, int acc) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %9, 0;\n"
      " wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));
}
template <>
__device__ __forceinline__ void wg_mma<2>(float (&d)[8], const uint32_t (&a)[4], uint64_t desc, int acc) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %13, 0;\n"
      " wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, "
      "1, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));
}
template <>
__device__ __forceinline__ void wg_mma<3>(float (&d)[12], const uint32_t (&a)[4], uint64_t desc, int acc) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %17, 0;\n"
      " wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, "
      "{%12,%13,%14,%15}, %16, p, 1, 1, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
        "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));
}
template <>
__device__ __forceinline__ void wg_mma<4>(float (&d)[16], const uint32_t (&a)[4], uint64_t desc, int acc) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %21, 0;\n"
      " wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
        "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));
}
template <>
__device__ __forceinline__ void wg_mma<5>(float (&d)[20], const uint32_t (&a)[4], uint64_t desc, int acc) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %25, 0;\n"
      " wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, {%20,%21,%22,%23}, %24, p, 1, 1, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));
}
template <>
__device__ __forceinline__ void wg_mma<6>(float (&d)[24], const uint32_t (&a)[4], uint64_t desc, int acc) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %29, 0;\n"
      " wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, p, 1, 1, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));
}
template <>
__device__ __forceinline__ void wg_mma<7>(float (&d)[28], const uint32_t (&a)[4], uint64_t desc, int acc) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %33, 0;\n"
      " wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27}, {%28,%29,%30,%31}, %32, p, 1, 1, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));
}
template <>
__device__ __forceinline__ void wg_mma<8>(float (&d)[32], const uint32_t (&a)[4], uint64_t desc, int acc) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %37, 0;\n"
      " wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));
}
template <int NT>
__device__ __forceinline__ void fence_acc(float (&d)[NT * 4]) {
#pragma unroll
  for (int i = 0; i < NT * 4; ++i) asm volatile("" : "+f"(d[i])::"memory");
}
// Keeps A fragment registers alive (unmodified by the compiler) up to this point: an in-flight wgmma reads them.
template <int G>
__device__ __forceinline__ void fence_regs(uint32_t (&a)[G][4]) {
#pragma unroll
  for (int j = 0; j < G; ++j)
#pragma unroll
    for (int i = 0; i < 4; ++i) asm volatile("" : "+r"(a[j][i])::"memory");
}

// Unit epilogue for warp w (row tile 16u + w), acc in the m16n8 / wgmma D layout per n8 tile t:
// (row n, token 8t+2c), (n, 8t+2c+1), (n+8, 8t+2c), (n+8, 8t+2c+1).
template <int NT>
__device__ __forceinline__ void unit_epilogue(Smem& sm, const Params& p, const float (&acc)[NT * 4], int v, int ph,
                                              int u, int e, int T, int w, int lane, int k, int U, int nve,
                                              int*& pending, int yp) {
  const int n = lane >> 2, c = lane & 3;
  const float g = p.gs[ph * 32 + e];
  if (ph == 0) {
    // Row tile 16u + w: gate rows (lane row n) and up rows (n + 8) of activation column 128u + 8w + n, written into
    // the w2 B image of stage col / 256.
    // Lanes n and n ^ 1 swap one value so each stores a bf16 pair (columns kc, kc + 1 are adjacent in the image):
    // even n token 2c, odd n token 2c + 1.
    const int col = 128 * u + 8 * w + n;
    uint8_t* img = p.actimg + (size_t)(v * 16 + (col >> 8)) * IMG2;
    const int kc = col & 254;
    const bool odd = n & 1;
    // moe_fixed (wf28): epilogues are straight-line code (SiLU without the IEEE division's slow-path branch, one
    // base address, predicated stores): each SM fetches an epilogue's code cold the first time it runs one, at
    // ~0.4 us per KB. Token 8t + 2c + odd sits 4096 t bytes after token 2c + odd (tokens >= 32: the second 16 KB).
    uint8_t* im0 = img + img_off(kc, 2 * c + odd);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const float a0 = silu_fast(acc[4 * t] * g) * (acc[4 * t + 2] * g);
      const float a1 = silu_fast(acc[4 * t + 1] * g) * (acc[4 * t + 3] * g);
      const float other = __shfl_xor_sync(0xffffffffu, odd ? a0 : a1, 4);
      st_u32_if(im0 + 4096 * t, odd ? pack_bf16(other, a1) : pack_bf16(a0, other), 8 * t + 2 * c + odd < T);
    }
    // The count is published after a fence. If this SM's next unit is another w13 unit (which waits on nothing),
    // the fence and count move to that unit's second stage, when the stores have drained; otherwise now.
    mbar_wait(&sm.uq_full[(k + 1) & 3], ((k + 1) >> 2) & 1);
    const int gnext = *reinterpret_cast<volatile int*>(&sm.uq[(k + 1) & 3]);
    int nph = 1;
    if (gnext < U) {
      int kv2, u2;
      unit_pos(gnext, nve, kv2, nph, u2);
    }
    if (nph == 0) {
      pending = p.cnt + C_ACT + v * 16 + (u >> 1);
    } else {
      __threadfence();
      __syncwarp();
      if (lane == 0) atomicAdd(p.cnt + C_ACT + v * 16 + (u >> 1), 1);
    }
  } else {
    const int o0 = 256 * u + 16 * w + n, o1 = o0 + 8;
    const uint64_t pol = MOE_WF_YLAST ? policy_evict_last() : 0;
    if (yp >= 0) {  // moe_fixed: a piece of a split unit -> its own plane [VS][256]
      float* yq = p.ypart + (size_t)yp * VS * 256 + 16 * w + n;
      float* yq0 = yq + 2 * c * 256;
#pragma unroll
      for (int t = 0; t < NT; ++t) {
        const int t0 = 8 * t + 2 * c;
        float* y = yq0 + t * 8 * 256;
        st_y_if(y, acc[4 * t] * g, pol, t0 < T), st_y_if(y + 8, acc[4 * t + 2] * g, pol, t0 < T);
        st_y_if(y + 256, acc[4 * t + 1] * g, pol, t0 + 1 < T), st_y_if(y + 264, acc[4 * t + 3] * g, pol, t0 + 1 < T);
      }
      return;
    }
#if MOE_WF_END
    float* yb0 = p.ybuf + (size_t)(v * VS + 2 * c) * H + o0;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int t0 = 8 * t + 2 * c;
      float* y = yb0 + (size_t)t * 8 * H;
      st_y_if(y, acc[4 * t] * g, pol, t0 < T), st_y_if(y + 8, acc[4 * t + 2] * g, pol, t0 < T);
      st_y_if(y + H, acc[4 * t + 1] * g, pol, t0 + 1 < T), st_y_if(y + H + 8, acc[4 * t + 3] * g, pol, t0 + 1 < T);
    }
    return;
#endif
#if !MOE_WF_END
    const float w0 = p.w1[o0], w1v = p.w1[o1];
#endif
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int t0 = 8 * t + 2 * c;
      const float y00 = acc[4 * t] * g, y01 = acc[4 * t + 1] * g, y10 = acc[4 * t + 2] * g, y11 = acc[4 * t + 3] * g;
      if (t0 < T) {
        st_y(p.ybuf + (size_t)(v * VS + t0) * H + o0, y00, pol);
        st_y(p.ybuf + (size_t)(v * VS + t0) * H + o1, y10, pol);
      }
      if (t0 + 1 < T) {
        st_y(p.ybuf + (size_t)(v * VS + t0 + 1) * H + o0, y01, pol);
        st_y(p.ybuf + (size_t)(v * VS + t0 + 1) * H + o1, y11, pol);
      }
#if !MOE_WF_END
      float sa = (y00 * w0) * (y00 * w0) + (y10 * w1v) * (y10 * w1v);
      float sb = (y01 * w0) * (y01 * w0) + (y11 * w1v) * (y11 * w1v);
#pragma unroll
      for (int o = 4; o < 32; o <<= 1) {
        sa += __shfl_xor_sync(0xffffffffu, sa, o);
        sb += __shfl_xor_sync(0xffffffffu, sb, o);
      }
      if (n == 0) {
        if (t0 < T) p.ssbuf[(size_t)(v * VS + t0) * NSS + u * 16 + w] = sa;
        if (t0 + 1 < T) p.ssbuf[(size_t)(v * VS + t0 + 1) * NSS + u * 16 + w] = sb;
      }
#endif
    }
  }
}

template <int NT>
__device__ __forceinline__ void run_unit(Smem& sm, const Params& p, uint32_t it, int v, int ph, int u, int e, int T,
                                         int w, int lane, long long (&pt)[3], unsigned long long* ut, int k, int U,
                                         int nve, int*& pending, int yp) {
  const int n = lane >> 2, c = lane & 3;
  float acc[NT * 4];
#pragma unroll
  for (int i = 0; i < NT * 4; ++i) acc[i] = 0.f;
  // A fragments for two k16 steps per wgmma group, alternating between two register sets; a set is rewritten
  // only after wait_group has retired the group that read it.
  // moe_fixed: wide units (NT > 4) hold up to 32 accumulators, so their A sets are MOE_WGS_WIDE k16 steps
  constexpr int GS = NT > 4 ? MOE_WGS_WIDE : mW_GS;
  uint32_t aA[GS][4], aB[GS][4];
  // Units are NSTG stages and NSTG % NSTAGE == 0, so stage s of every unit uses ring slot s % NSTAGE; the inner
  // loop is unrolled over the slots, making slab addresses and wgmma descriptors compile-time constants.
  for (int s4 = 0; s4 < (yp < 0 ? NSTG / NSTAGE : NSTG / NSTAGE / NP); ++s4) {  // moe_fixed: pieces
    const uint32_t par = (it / NSTAGE + s4) & 1;
#pragma unroll 1  // moe_decode2 k1: smaller code, fewer instruction-cache misses
  for (int q = 0; q < NSTAGE; ++q) {
    const int s = s4 * NSTAGE + q;
    const long long t0 = tclock();
    mbar_wait(&sm.full[q], par);
    const long long t1 = tclock();
    const uint8_t* wst = sm.ring[q];
    const uint4* codes = reinterpret_cast<const uint4*>(wst + w * 2048);
    const uint2 sc = reinterpret_cast<const uint2*>(wst + CODEB + w * 256)[lane];
    // moe_fixed: a wide stage's 64-token image fills the slot pair 2 (q & 1), 2 (q & 1) + 1 (n8 groups 0-7)
    const uint64_t d0 = bdesc(smem_u32(sm.bimg[NT > 4 ? 2 * (q & 1) : q]));
#pragma unroll
    for (int G = 0; G < 4; ++G) {
      const uint4 wd = codes[G * 32 + lane];
      const uint32_t sw = G < 2 ? sc.x : sc.y;
      const int b = (2 * G) & 3;
      const uint32_t Sr = scale_dup(sw, b), Sr8 = scale_dup(sw, b + 1);
      const uint32_t wa[4] = {wd.x, wd.y, wd.z, wd.w};
#pragma unroll
      for (int hf = 0; hf < 4 / GS; ++hf) {
        const int gi = G * (4 / GS) + hf;  // group index within the stage (an even count per stage)
        uint32_t(&a)[GS][4] = (gi & 1) ? aB : aA;
#pragma unroll
        for (int j = 0; j < GS; ++j) dequant(wa[GS * hf + j], Sr, Sr8, a[j]);
        wg_fence();
#pragma unroll
        for (int j = 0; j < GS; ++j)
          wg_mma<NT>(acc, a[j], d0 + (uint64_t)((4 * G + GS * hf + j) * 16), (s | G | hf | j) != 0);
        wg_commit();
        wg_wait<1>();
        // The accumulators stay untouched until wait_group 0 (touching them with a group in flight makes ptxas
        // serialize every wgmma); the other A set's group has retired.
        fence_regs((gi & 1) ? aA : aB);
        if (gi == 0 && s > 0 && lane == 0)
          mbar_arrive(&sm.empty[(q + NSTAGE - 1) % NSTAGE]);  // the previous stage's wgmmas have retired
      }
    }
    if (q == 1 && s4 == 0 && pending) {
      // Publish the previous w13 unit's activations now that its stores have drained (see the epilogue).
      __threadfence();
      __syncwarp();
      if (lane == 0) atomicAdd(pending, 1);
      pending = nullptr;
    }
    if (kTrace) pt[0] += t1 - t0, pt[1] += tclock() - t1;
  }
  }
  wg_wait<0>();
  fence_acc<NT>(acc);
  fence_regs(aA);
  fence_regs(aB);
  if (lane == 0) mbar_arrive(&sm.empty[NSTAGE - 1]);
  const long long t2 = tclock();
  if (ut && w == 0 && lane == 0) ut[32] = gtimer();
  unit_epilogue<NT>(sm, p, acc, v, ph, u, e, T, w, lane, k, U, nve, pending, yp);
  if (kTrace) pt[2] += tclock() - t2;
  if (ut && w == 0 && lane == 0) ut[64] = gtimer();
}

__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}

// Small VEs (NT <= MOE_WMMA_NT n8 tiles): the same unit, slabs and B images, with mma.sync m16n8k16 per warp (no
// warpgroup coupling). ldmatrix.x4 at image + lane * 16 loads 4 consecutive core matrices = B fragments (b0, b1)
// of two k16 steps for one n8 tile.
template <int NT>
__device__ __forceinline__ void run_unit_mma(Smem& sm, const Params& p, uint32_t it, int v, int ph, int u, int e,
                                             int T, int w, int lane, long long (&pt)[3], unsigned long long* ut,
                                             int k, int U, int nve, int*& pending, int yp) {
  float acc[NT * 4];
#pragma unroll
  for (int i = 0; i < NT * 4; ++i) acc[i] = 0.f;
  for (int s4 = 0; s4 < (yp < 0 ? NSTG / NSTAGE : NSTG / NSTAGE / NP); ++s4) {  // moe_fixed: pieces
    const uint32_t par = (it / NSTAGE + s4) & 1;
#pragma unroll
    for (int q = 0; q < NSTAGE; ++q) {
      const long long t0 = tclock();
      mbar_wait(&sm.full[q], par);
      const long long t1 = tclock();
      const uint8_t* wst = sm.ring[q];
      const uint4* codes = reinterpret_cast<const uint4*>(wst + w * 2048);
      const uint2 sc = reinterpret_cast<const uint2*>(wst + CODEB + w * 256)[lane];
      const uint32_t bb = smem_u32(sm.bimg[q]) + lane * 16;
#pragma unroll
      for (int G = 0; G < 4; ++G) {
        const uint4 wd = codes[G * 32 + lane];
        const uint32_t sw = G < 2 ? sc.x : sc.y;
        const int b = (2 * G) & 3;
        const uint32_t Sr = scale_dup(sw, b), Sr8 = scale_dup(sw, b + 1);
        const uint32_t wa[4] = {wd.x, wd.y, wd.z, wd.w};
        uint32_t bf[NT][2][4];
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
          for (int jp = 0; jp < 2; ++jp) ldsm_x4(bb + t * 4096 + (4 * G + 2 * jp) * 256, bf[t][jp]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          uint32_t a[4];
          dequant(wa[j], Sr, Sr8, a);
#pragma unroll
          for (int t = 0; t < NT; ++t)
            mma_bf16(*reinterpret_cast<float(*)[4]>(&acc[4 * t]), a, bf[t][j >> 1][2 * (j & 1)],
                     bf[t][j >> 1][2 * (j & 1) + 1]);
        }
      }
      // Lane 0's accumulators depend on every lane's fragments (mma.sync is warp-wide): the slot is released after
      // all of this warp's reads of it.
      if (lane == 0) {
        float d = 0.f;
#pragma unroll
        for (int t = 0; t < NT; ++t) d += acc[4 * t];
        mbar_arrive_dep(&sm.empty[q], d);
      }
      if (q == 1 && s4 == 0 && pending) {
        __threadfence();
        __syncwarp();
        if (lane == 0) atomicAdd(pending, 1);
        pending = nullptr;
      }
      if (kTrace) pt[0] += t1 - t0, pt[1] += tclock() - t1;
    }
  }
  const long long t2 = tclock();
  if (ut && w == 0 && lane == 0) ut[32] = gtimer();
  unit_epilogue<NT>(sm, p, acc, v, ph, u, e, T, w, lane, k, U, nve, pending, yp);
  if (kTrace) pt[2] += tclock() - t2;
  if (ut && w == 0 && lane == 0) ut[64] = gtimer();
}

// Route (token t, local expert e) -> (VE, token slot), matching the plan's balanced split of e's tokens.
__device__ __forceinline__ void route_slot(const Plan& pl, int t, int e, int& v, int& slot) {
  int pos = 0;
  for (int w = 0; w < (t >> 5); ++w) pos += __popc(pl.mask[e][w]);
  pos += __popc(pl.mask[e][t >> 5] & ((1u << (t & 31)) - 1u));
  const int n = pl.ecnt[e], ng = pl.eng[e], bse = n / ng, extra = n % ng;
  const int big = extra * (bse + 1);
  const int gi = pos < big ? pos / (bse + 1) : extra + (pos - big) / bse;
  slot = pos - (gi * bse + min(gi, extra));
  v = pl.eve0[e] + gi;
}

__global__ void __launch_bounds__(NTHREADS, 1) moeW_kernel(Params p) {
  extern __shared__ __align__(128) uint8_t smem_raw[];
  Smem& sm = *reinterpret_cast<Smem*>(smem_raw);
  Plan& pl = sm.plan;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nsm = p.nsm, bid = blockIdx.x;
  unsigned long long* tr = kTrace && p.trace ? p.trace + bid * 32 : nullptr;
  // Per-unit timestamps (first 32 units): consumer start / compute end / end, producer start / last issue /
  // first activation ready, unit id (g + 10000 * phase + 100000 * NT as a timestamp offset), loop top.
  unsigned long long* tr2 = kTrace && p.trace ? p.trace + p.nsm * 32 + bid * 256 : nullptr;
  if (tr && tid == 0) tr[0] = gtimer();

  // ==== moe_fixed: plan, first unit's weights, x pre-pass ====
  constexpr int NIDS = (MAXM * 8 + NTHREADS - 1) / NTHREADS;
  int myid[NIDS];
#pragma unroll
  for (int k = 0; k < NIDS; ++k) {
    const int i = tid + k * NTHREADS;
    myid[k] = i < p.M * 8 ? p.ids[i] : -1;
  }
  // This CTA writes the B-image rows of its tokens bid and bid + nsm (the same tokens it combines). Consumer
  // thread (warp s, lane (G, j, h)) loads the 8 K elements of one 16-byte image chunk of stage s: K = 256 s + 64 G
  // + 16 c + 4 j + 2 h + {0, 1}, c = 0..3 (see img_off). The rows load now, while the plan is built.
  const int xs = warp, xG = lane >> 3, xj = (lane >> 1) & 3, xh = lane & 1;
  uint4 xa = make_uint4(0u, 0u, 0u, 0u), xb = xa;
  if (warp < NCW) {
    const uint32_t* xw = reinterpret_cast<const uint32_t*>(p.x) + 128 * xs + 32 * xG + 2 * xj + xh;
    if (bid < p.M) {
      const uint32_t* r = xw + (size_t)bid * (H / 2);
      xa = make_uint4(XLD(r), XLD(r + 8), XLD(r + 16), XLD(r + 24));
    }
    if (bid + nsm < p.M) {
      const uint32_t* r = xw + (size_t)(bid + nsm) * (H / 2);
      xb = make_uint4(XLD(r), XLD(r + 8), XLD(r + 16), XLD(r + 24));
    }
  }
  for (int i = tid; i < NL * (MAXM / 32); i += NTHREADS) (&pl.mask[0][0])[i] = 0u;
  if (tid < NSTAGE) {
    mbar_init(&sm.full[tid], 1);
    mbar_init(&sm.empty[tid], NCW);
  }
  if (tid >= 32 && tid < 36) mbar_init(&sm.uq_full[tid - 32], 1);
  if (tid >= 64 && tid < 64 + CT * 8) pl.cexp[tid - 64] = -1;
  __syncthreads();
#pragma unroll
  for (int k = 0; k < NIDS; ++k) {
    const int i = tid + k * NTHREADS;
    const int e = myid[k] - p.ls;
    if (i < p.M * 8 && (unsigned)e < NL) {
      const int t = i >> 3;
      atomicOr(&pl.mask[e][t >> 5], 1u << (t & 31));
      if (t == bid || t == bid + nsm) pl.cexp[(t == bid ? 0 : 8) + (i & 7)] = e;
    }
  }
  if (tid == 0) fence_mbar_init();
  __syncthreads();
  if (tr && tid == 0) tr[16] = gtimer();  // masks built
  if (warp == 0) {
    // VEs of expert e (lane): ng = ceil(n / 32) of sizes n / ng, the first n % ng one larger
    const int e = lane;
    int n = 0;
#pragma unroll
    for (int w = 0; w < MAXM / 32; ++w) n += __popc(pl.mask[e][w]);
    const int ng = (n + MT - 1) / MT;
    int ve0 = ng;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int b = __shfl_up_sync(0xffffffffu, ve0, o);
      if (lane >= o) ve0 += b;
    }
    if (lane == 31) pl.nve = ve0;
    ve0 -= ng;
    pl.ecnt[e] = n, pl.eve0[e] = ve0, pl.eng[e] = ng;
    if (ng) {
      const int bse = n / ng, extra = n % ng;
      for (int g = 0; g < ng; ++g) pl.ve_exp[ve0 + g] = (uint8_t)e, pl.ve_n[ve0 + g] = (uint8_t)(bse + (g < extra));
    }
  }
  __syncthreads();
  const int nve = pl.nve, U = nve * UPE;
  // Work items: units [0, Uw) whole, then the last F units as NP pieces each (items [Uw, NI)).
  const int F = min(MOE_WF_F, min(nve, LAG) * U2), Uw = U - F, NI = Uw + F * NP;
  // Processing order (identical in every CTA): rank of v = VEs that are larger, or as large with a smaller index.
  for (int v = warp; v < nve; v += NTHREADS / 32) {
    const int Tv = pl.ve_n[v];
    int rank = 0;
    for (int u0 = 0; u0 < nve; u0 += 32) {
      const int uu = u0 + lane, Tu = uu < nve ? pl.ve_n[uu] : 0;
      rank += __popc(__ballot_sync(0xffffffffu, Tu > Tv || (Tu == Tv && uu < v)));
    }
    if (lane == 0) pl.order[rank] = (uint8_t)v, pl.ve_rank[v] = (uint8_t)rank;
  }
  __syncthreads();
  if (tr && tid == 0) tr[17] = gtimer();  // VE table and order done
  // The producer issues the first unit's first NSTAGE weight slabs now (they need only the order); their B images
  // follow in the producer loop once the inputs are ready.
  if (warp == W_PROD && lane == 0 && bid < Uw) {
    int kv, ph, u;
    unit_pos(bid, nve, kv, ph, u);
    const int v = pl.order[kv], e = pl.ve_exp[v], Tf = pl.ve_n[v];
    const int ib = Tf <= 32 ? ((Tf + 7) >> 3) * 4096 : IMG + ((Tf - 32 + 7) >> 3) * 4096;
    const uint64_t pol = policy_evict_first();
    const uint8_t* src = p.wpack + (size_t)(e * UPE + (ph ? U13 : 0) + u) * NSTG * SLAB;
#pragma unroll
    for (int s = 0; s < MOE_WF_EARLY; ++s) {
      mbar_expect_tx(&sm.full[s], SLAB + ib);
      bulk_g2s(sm.ring[s], src + (size_t)s * SLAB, SLAB, &sm.full[s], pol);
    }
    if (tr) tr[21] = gtimer();  // first weight slabs issued
  }
  // Warp 19: the (VE, slot) of every local route of tokens bid and bid + nsm, compacted in route order; the
  // pre-pass writes these image rows and the combine reads these y rows.
  if (warp == NTHREADS / 32 - 1) {
    const int e = lane < CT * 8 ? pl.cexp[lane] : -1;
    int row = -1;
    if (e >= 0) {
      int v, slot;
      route_slot(pl, bid + (lane >> 3) * nsm, e, v, slot);
      row = v * VS + slot;
    }
    const uint32_t bal = __ballot_sync(0xffffffffu, row >= 0);
    const uint32_t same = __match_any_sync(0xffffffffu, row >= 0 ? row : -1 - lane);
    if (row >= 0) {
      const int i = __popc(bal & ((1u << lane) - 1u));
      pl.cent_row[i] = row, pl.cent_j[i] = lane >> 3, pl.cent_widx[i] = (bid + (lane >> 3) * nsm) * 8 + (lane & 7);
      pl.cent_dup[i] = (same & ((1u << lane) - 1u)) != 0;
      const int A = min(nve, LAG), P = nve - A, kk = pl.ve_rank[row / VS];
      const int gb = kk < P ? A * U13 + kk * UPE : A * U13 + P * UPE + (kk - P) * U2;
      const int us = max(0, min(U2, Uw - gb));
      pl.cent_gb[i] = gb, pl.cent_us[i] = us, pl.cent_npl[i] = us < U2 ? NP : 1;
    }
    if (lane == 0) pl.cn = __popc(bal);
  }
  if (warp >= NCW) {
    asm volatile("bar.arrive 2, %0;" ::"n"(NTHREADS) : "memory");
  } else {
    named_sync(2, NTHREADS);
    if (tr && tid == 0) tr[18] = gtimer();  // plan done
    // ---- x pre-pass: one 16-byte store per thread per local route of this CTA's tokens, then one publish ----
    const int cn = pl.cn;
    for (int i = 0; i < cn; ++i) {
      if (pl.cent_dup[i]) continue;
      const int row = pl.cent_row[i], slot = row % VS;
      uint8_t* img = p.ximg + ((size_t)(row / VS) * 16 + xs) * IMG2 + (slot >> 5) * IMG;
      *reinterpret_cast<uint4*>(img + (((((slot & 31) >> 3) * 16 + 4 * xG + xj) * 2 + xh) * 8 + (slot & 7)) * 16) =
          pl.cent_j[i] ? xb : xa;
    }
    if (tr && tid == 0) tr[19] = gtimer();  // image stores issued
    if (cn) {
      named_sync(3, NCT);
      if (tid == 0) {
        __threadfence();
        for (int i = 0; i < cn; ++i)
          if (!pl.cent_dup[i]) atomicAdd(p.cnt + C_X + pl.cent_row[i] / VS, 1);
      }
    }
    if (tr && tid == 0) tr[1] = gtimer();  // pre-pass published
  }
  // ==== end moe_fixed: plan, first unit's weights, x pre-pass ====

  if (warp >= NCW) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;");
    if (warp != W_PROD) return;
    // ---- producer: per stage one weight slab and the VE's B image for that K chunk ----
    const uint64_t pol_first = policy_evict_first(), pol_norm = policy_evict_normal();
    uint32_t it = 0;
    int q = 0;
    uint32_t par = 0;
    long long pwait = 0;
    uint32_t wide_until = 0;  // stages up to this index still follow a wide stage (images 2 deep)
    // Units are taken dynamically from a global counter in increasing order (so every unit a stage waits on was
    // taken earlier by a running SM). Unit bid is this SM's first; the next is taken two stages before the
    // current one is fully issued.
    int gi = bid;
    for (int k = 0;; ++k) {
      if (lane == 0) {
        sm.uq[k & 3] = gi;
        mbar_arrive(&sm.uq_full[k & 3]);
      }
      if (gi >= NI) break;
      // moe_fixed: item gi -> unit g and its stages [s0, s0 + ns)
      const int g = gi < Uw ? gi : Uw + (gi - Uw) / NP;
      const int ns = gi < Uw ? NSTG : NSTG / NP, s0 = gi < Uw ? 0 : ((gi - Uw) % NP) * ns;
      int kv, ph, u;
      unit_pos(g, nve, kv, ph, u);
      const int v = pl.order[kv], e = pl.ve_exp[v], T = pl.ve_n[v];
      const bool wide = T > 32;
      const int ib = wide ? IMG + ((T - 32 + 7) >> 3) * 4096 : ((T + 7) >> 3) * 4096;
      const uint64_t pol = pol_first;  // weights: evict_first always (moe_decode2 k1)
      const uint8_t* src = p.wpack + (size_t)(e * UPE + (ph ? U13 : 0) + u) * NSTG * SLAB;
      const uint8_t* isrc = (ph ? p.actimg : p.ximg) + (size_t)v * 16 * IMG2;
      int gn = 0;
      if (tr && lane == 0 && k < 32) tr2[96 + k] = gtimer();
      if (lane == 0) {
        for (int s = s0; s < s0 + ns; ++s, ++it) {
          if (s == s0 + ns - 2) gn = nsm + atomicAdd(p.cnt + C_NEXT, 1);
          if (k > 0 || s >= MOE_WF_EARLY || bid >= Uw) {  // moe_fixed: the first unit's first NSTAGE slabs went out early
            if (it >= NSTAGE) mbar_wait(&sm.empty[q], par ^ 1);
            mbar_expect_tx(&sm.full[q], SLAB + ib);
            bulk_g2s(sm.ring[q], src + (size_t)s * SLAB, SLAB, &sm.full[q], pol);
          }
          if (ph || s == 0) {
            const long long t0 = tclock();
            spin_ge(ph ? p.cnt + C_ACT + v * 16 + s : p.cnt + C_X + v, ph ? 32 : T);
            fence_proxy_async();  // the image was written by other SMs' generic stores
            pwait += tclock() - t0;
            if (tr && s == 0 && k < 32) tr2[160 + k] = gtimer();
            if (tr && k == 0 && s == 0) tr[22] = gtimer();  // first unit's input ready
          }
          // moe_fixed: a wide stage's image fills slots 2 (q & 1) and 2 (q & 1) + 1, so wide images are 2 deep: a wide
          // image, and each of the three images after the last wide one, waits until the stage two back has retired
          // (in-order retirement then frees every slot it overwrites).
          if (wide) wide_until = it + 3;
          if (it <= wide_until && it >= 2) mbar_wait(&sm.empty[(it - 2) % NSTAGE], ((it - 2) / NSTAGE) & 1);
          bulk_g2s(wide ? sm.bimg[2 * (q & 1)] : sm.bimg[q], isrc + (size_t)s * IMG2, ib, &sm.full[q], pol_norm);
          if (++q == NSTAGE) q = 0, par ^= 1;
        }
      }
      __syncwarp();
      if (tr && lane == 0 && k < 32) tr2[128 + k] = gtimer();
      gi = __shfl_sync(0xffffffffu, gn, 0);
      it = __shfl_sync(0xffffffffu, it, 0);
      q = __shfl_sync(0xffffffffu, q, 0);
      par = __shfl_sync(0xffffffffu, par, 0);
    }
    if (tr && lane == 0) tr[5] = gtimer(), tr[11] = pwait;
    return;  // the bulk copies complete on the consumers' barriers; nothing below involves this warpgroup
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(MOE_WREG));
  {
    // ---- consumers: warpgroups 0..3 ----
    const int w = warp;
    uint32_t it = 0;
    long long pt[3] = {0, 0, 0};
    int* pending = nullptr;
    const long long tstart = tclock();
    const unsigned long long gstart = tr ? gtimer() : 0;
    if (tr && w == 0 && lane == 0) {
      mbar_wait(&sm.full[0], 0);
      tr[23] = gtimer();  // first stage in hand
    }
    int nunits = 0;
    for (int k = 0;; ++k, ++nunits) {
      const unsigned long long tq = tr ? gtimer() : 0;
      mbar_wait(&sm.uq_full[k & 3], (k >> 2) & 1);
      const int gi = *reinterpret_cast<volatile int*>(&sm.uq[k & 3]);
      if (tr && w == 0 && lane == 0 && k < 32) tr2[224 + k] = tq;
      if (gi >= NI) break;
      const int g = gi < Uw ? gi : Uw + (gi - Uw) / NP, yp = gi < Uw ? -1 : gi - Uw;  // moe_fixed: pieces
      int kv, ph, u;
      unit_pos(g, nve, kv, ph, u);
      const int v = pl.order[kv], e = pl.ve_exp[v], T = pl.ve_n[v];
      unsigned long long* ut = tr && k < 32 ? tr2 + k : nullptr;
      if (ut && w == 0 && lane == 0) ut[0] = gtimer(), ut[192] = tr[0] + 1000ull * (g + 10000 * ph + 100000 * ((T + 7) >> 3));
      switch ((T + 7) >> 3) {
        case 1: run_unit_mma<1>(sm, p, it, v, ph, u, e, T, w, lane, pt, ut, k, Uw, nve, pending, yp); break;
        case 2:
          if (MOE_WMMA_NT >= 2)
            run_unit_mma<2>(sm, p, it, v, ph, u, e, T, w, lane, pt, ut, k, Uw, nve, pending, yp);
          else
            run_unit<2>(sm, p, it, v, ph, u, e, T, w, lane, pt, ut, k, Uw, nve, pending, yp);
          break;
        case 3: run_unit<3>(sm, p, it, v, ph, u, e, T, w, lane, pt, ut, k, Uw, nve, pending, yp); break;
#if MOE_WIDE
        case 4: run_unit<4>(sm, p, it, v, ph, u, e, T, w, lane, pt, ut, k, Uw, nve, pending, yp); break;
        case 5: run_unit<5>(sm, p, it, v, ph, u, e, T, w, lane, pt, ut, k, Uw, nve, pending, yp); break;
        case 6: run_unit<6>(sm, p, it, v, ph, u, e, T, w, lane, pt, ut, k, Uw, nve, pending, yp); break;
        case 7: run_unit<7>(sm, p, it, v, ph, u, e, T, w, lane, pt, ut, k, Uw, nve, pending, yp); break;
        default: run_unit<8>(sm, p, it, v, ph, u, e, T, w, lane, pt, ut, k, Uw, nve, pending, yp); break;
#else
        default: run_unit<4>(sm, p, it, v, ph, u, e, T, w, lane, pt, ut, k, Uw, nve, pending, yp); break;
#endif
      }
      it += yp < 0 ? NSTG : NSTG / NP;
      if (tr && w == 0 && lane == 0 && k == 0) tr[24] = gtimer();  // first unit done
    }
    if (tr && tid == 0) {
      tr[2] = gtimer(), tr[8] = pt[0], tr[9] = pt[1], tr[10] = pt[2], tr[15] = it, tr[13] = nunits;
      tr[14] = (tclock() - tstart) * 1000 / (long long)(gtimer() - gstart + 1);
    }
  }
#if MOE_WF_END
  // ==== moe_fixed: grid barrier and combine ====
  // The combine's inputs that do not depend on other SMs ((1 + w) of this thread's columns, the routing weights)
  // are loaded before the barrier, so only the y loads remain after it.
  const int c0 = 8 * tid, cn = pl.cn;
  float4 wa = make_float4(0.f, 0.f, 0.f, 0.f), wb = wa;
  if (tid < cn) pl.cent_g[tid] = XLD(p.wts + pl.cent_widx[tid]);
  if (cn) wa = __ldg(reinterpret_cast<const float4*>(p.w1 + c0)), wb = __ldg(reinterpret_cast<const float4*>(p.w1 + c0 + 4));
  named_sync(1, NCT);  // thread 0's fence below makes every consumer warp's global stores visible
  if (tr && tid == 0) tr[25] = gtimer();  // arriving at the grid barrier
  // The barrier counter only grows (each launch adds nsm), so it is never reset.
  if (tid == 0) {
    __threadfence();
    const int old = atomicAdd(p.cnt + C_BAR, 1);
    const int target = (old / nsm + 1) * nsm;
    while (ld_acquire(p.cnt + C_BAR) < target) __nanosleep(20);
  }
  named_sync(1, NCT);
  if (tr && tid == 0) tr[3] = gtimer();
  // Every unit has been claimed and every dependency wait has passed: zero the counters for the next launch.
  for (int i = bid * NCT + tid; i < C_BAR; i += nsm * NCT) p.cnt[i] = 0;
  if (bid == 0 && tid == 0) p.cnt[C_NEXT] = 0;
  // ---- combine: CTA bid writes tokens bid, bid + nsm. out[t] = sum_k g_k z_k rsqrt(mean(z_k^2) + eps) with
  // z = y (1 + w). Per batch of entries: every thread copies its 8 columns of each entry (or of each piece plane
  // of a split chunk) into a shared-memory slot with cp.async, sums the planes in a fixed order and scales by
  // (1 + w); then warp b reduces entry b's whole row (entries in parallel), and every thread accumulates its
  // columns. Thread tid's columns [8 tid, 8 tid + 8) lie in w2 chunk (unit) warp of every route.
  if (MOE_WF_COMBINE && bid < p.M) {
    constexpr int NSL = 12;  // 16 KB staging slots (ring and B-image buffers, free after the last unit)
    static_assert(NSL * H * 4 + 64 <= NSTAGE * (SLAB + IMG), "staging fits the ring and image buffers");
    float* ys = reinterpret_cast<float*>(&sm.ring[0][0]);
    float* fac = ys + NSL * H;  // [NSL] factors g * rsqrt(mean(z^2) + eps)
    float o0[8], o1[8];  // tokens bid, bid + nsm
#pragma unroll
    for (int u = 0; u < 8; ++u) o0[u] = 0.f, o1[u] = 0.f;
    for (int b0 = 0; b0 < cn;) {
      int nb = 0, nsl = 0;
      while (b0 + nb < cn && nsl + pl.cent_npl[b0 + nb] <= NSL) nsl += pl.cent_npl[b0 + nb++];
#pragma unroll 1
      for (int b = 0, sl = 0; b < nb; sl += pl.cent_npl[b0 + b], ++b) {
        const int i = b0 + b, row = pl.cent_row[i];
        if (warp < pl.cent_us[i]) {
          const float* y = p.ybuf + (size_t)row * H + c0;
          cp_async16(ys + sl * H + c0, y);
          cp_async16(ys + sl * H + c0 + 4, y + 4);
        } else {
          const float* y = p.ypart + ((size_t)(pl.cent_gb[i] + warp - Uw) * NP * VS + row % VS) * 256 + (c0 & 255);
#pragma unroll 1
          for (int pc = 0; pc < NP; ++pc) {
            cp_async16(ys + (sl + pc) * H + c0, y + pc * VS * 256);
            cp_async16(ys + (sl + pc) * H + c0 + 4, y + pc * VS * 256 + 4);
          }
        }
      }
      asm volatile("cp.async.wait_all;" ::: "memory");
      if (tr && tid == 0 && b0 == 0) tr[28] = gtimer();  // first batch's y in shared memory
      // z = (sum of planes) * (1 + w), written back to the entry's first slot (this thread's columns)
#pragma unroll 1
      for (int b = 0, sl = 0; b < nb; sl += pl.cent_npl[b0 + b], ++b) {
        float4* yp4 = reinterpret_cast<float4*>(ys + sl * H + c0);
        float4 ya = yp4[0], yb = yp4[1];
        if (warp >= pl.cent_us[b0 + b]) {
#pragma unroll 1
          for (int pc = 1; pc < NP; ++pc) {
            const float4 a0 = yp4[pc * H / 4], a1 = yp4[pc * H / 4 + 1];
            ya.x += a0.x, ya.y += a0.y, ya.z += a0.z, ya.w += a0.w;
            yb.x += a1.x, yb.y += a1.y, yb.z += a1.z, yb.w += a1.w;
          }
        }
        yp4[0] = make_float4(ya.x * wa.x, ya.y * wa.y, ya.z * wa.z, ya.w * wa.w);
        yp4[1] = make_float4(yb.x * wb.x, yb.y * wb.y, yb.z * wb.z, yb.w * wb.w);
      }
      named_sync(1, NCT);
      if (tr && tid == 0 && b0 == 0) tr[29] = gtimer();  // first batch's z rows ready
      if (warp < nb) {  // warp b: mean of entry b's z^2 over all H columns
        int sl = 0;
        for (int b = 0; b < warp; ++b) sl += pl.cent_npl[b0 + b];
        const float4* z4 = reinterpret_cast<const float4*>(ys + sl * H);
        float s0 = 0.f, s1 = 0.f;
#pragma unroll 4
        for (int m = 0; m < H / 4 / 32; m += 2) {
          const float4 a = z4[lane + 32 * m], c = z4[lane + 32 * (m + 1)];
          s0 += (a.x * a.x + a.y * a.y) + (a.z * a.z + a.w * a.w);
          s1 += (c.x * c.x + c.y * c.y) + (c.z * c.z + c.w * c.w);
        }
        const float sq = warp_sum(s0 + s1);
        if (lane == 0) fac[warp] = pl.cent_g[b0 + warp] * rsqrtf(sq * (1.0f / H) + EPS);
      }
      named_sync(1, NCT);
#pragma unroll 1
      for (int b = 0, sl = 0; b < nb; sl += pl.cent_npl[b0 + b], ++b) {
        const float f = fac[b];
        const float f0 = pl.cent_j[b0 + b] ? 0.f : f, f1 = pl.cent_j[b0 + b] ? f : 0.f;
        const float4* z4 = reinterpret_cast<const float4*>(ys + sl * H + c0);
        const float4 za = z4[0], zb = z4[1];
        const float zv[8] = {za.x, za.y, za.z, za.w, zb.x, zb.y, zb.z, zb.w};
#pragma unroll
        for (int u = 0; u < 8; ++u) o0[u] += f0 * zv[u], o1[u] += f1 * zv[u];
      }
      if (tr && tid == 0 && b0 == 0) tr[26] = gtimer();  // first batch's outputs accumulated
      b0 += nb;
      if (b0 < cn) named_sync(1, NCT);  // the slots are rewritten by the next batch
    }
    const int nct = min(CT, (p.M - 1 - bid) / nsm + 1);
    static_assert(CT == 2, "two output accumulators");
#pragma unroll
    for (int j = 0; j < CT; ++j) {
      if (j >= nct) break;
      const float* o = j ? o1 : o0;
      uint4 res;
      res.x = pack_bf16(o[0], o[1]);
      res.y = pack_bf16(o[2], o[3]);
      res.z = pack_bf16(o[4], o[5]);
      res.w = pack_bf16(o[6], o[7]);
      *reinterpret_cast<uint4*>(p.out + (size_t)(bid + j * nsm) * H + c0) = res;
    }
  }
  if (tr && tid == 0) tr[4] = gtimer();
  // ==== end moe_fixed: grid barrier and combine ====
#else
  __threadfence();  // every warp's global stores must be visible to all SMs after the grid barrier
  named_sync(1, NCT);
  if (tr && tid == 0) tr[25] = gtimer();  // arriving at the grid barrier
  // ---- grid barrier ----
  if (tid == 0) {
    __threadfence();
    atomicAdd(p.cnt + C_BAR, 1);
    spin_ge(p.cnt + C_BAR, nsm);
  }
  named_sync(1, NCT);
  if (tr && tid == 0) tr[3] = gtimer();
  // ---- combine: out[t] = sum_k g * y * (1 + w) * rsqrt(mean((y (1 + w))^2) + eps) ----
  {
    const int total = p.M * (H / 8);
    // Per pass: one warp per (token, route) finds the route's ybuf row and its factor topk_weight * rsqrt(...);
    // then each thread writes 8 outputs from those.
    float* rp = reinterpret_cast<float*>(&sm.ring[0][0]);      // [tokens of this pass][8] factors
    int* ri = reinterpret_cast<int*>(&sm.ring[0][0] + 1024);   // [tokens of this pass][8] ybuf rows (-1: not local)
    const int per = (total + nsm - 1) / nsm, blo = bid * per, bhi = min(total, blo + per);
    for (int base = blo; base < bhi; base += NCT) {
      const int t0 = base / (H / 8), t1 = min(p.M - 1, (min(bhi, base + NCT) - 1) / (H / 8));
      for (int pr = warp; pr < (t1 - t0 + 1) * 8; pr += NCW) {
        const int t = t0 + pr / 8, k = pr % 8;
        const int e = p.ids[t * 8 + k] - p.ls;
        float f = 0.f;
        int row = -1;
        if ((unsigned)e < NL) {
          int v, slot;
          route_slot(pl, t, e, v, slot);
          row = v * VS + slot;
          const float4* sp = reinterpret_cast<const float4*>(p.ssbuf + (size_t)row * NSS);
          float sacc = 0.f;
#pragma unroll
          for (int m = 0; m < NSS / 128; ++m) {
            const float4 a = __ldcg(sp + lane + 32 * m);
            sacc += (a.x + a.y) + (a.z + a.w);
          }
          sacc = warp_sum(sacc);
          f = p.wts[t * 8 + k] * rsqrtf(sacc * (1.0f / H) + EPS);
        }
        if (lane == 0) rp[pr] = f, ri[pr] = row;
      }
      named_sync(1, NCT);
      if (tr && tid == 0 && !tr[26]) tr[26] = gtimer();  // first pass's factors done
      const int idx = base + tid;
      if (idx < bhi) {
        const int t = idx / (H / 8), q = idx % (H / 8);
        float o[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) o[u] = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int row = ri[(t - t0) * 8 + k];
          if (row < 0) continue;
          const float f = rp[(t - t0) * 8 + k];
          const float* y = p.ybuf + (size_t)row * H + 8 * q;
          const float4 y0 = ldcg4(y), y1 = ldcg4(y + 4);
          o[0] += f * y0.x, o[1] += f * y0.y, o[2] += f * y0.z, o[3] += f * y0.w;
          o[4] += f * y1.x, o[5] += f * y1.y, o[6] += f * y1.z, o[7] += f * y1.w;
        }
        const float4 w0 = *reinterpret_cast<const float4*>(p.w1 + 8 * q);
        const float4 w1 = *reinterpret_cast<const float4*>(p.w1 + 8 * q + 4);
        uint4 res;
        res.x = pack_bf16(o[0] * w0.x, o[1] * w0.y);
        res.y = pack_bf16(o[2] * w0.z, o[3] * w0.w);
        res.z = pack_bf16(o[4] * w1.x, o[5] * w1.y);
        res.w = pack_bf16(o[6] * w1.z, o[7] * w1.w);
        *reinterpret_cast<uint4*>(p.out + (size_t)t * H + 8 * q) = res;
      }
      named_sync(1, NCT);
    }
  }
  for (int i = bid * NCT + tid; i < C_BAR; i += nsm * NCT) p.cnt[i] = 0;
  named_sync(1, NCT);
  if (tr && tid == 0) tr[4] = gtimer();
  if (tid == 0) {
    __threadfence();
    const int old = atomicAdd(p.cnt + C_FIN, 1);
    if (old == nsm - 1) {
      p.cnt[C_BAR] = 0;
      p.cnt[C_NEXT] = 0;
      p.cnt[C_FIN] = 0;
    }
  }
#endif
}

}  // namespace mW

void moeW_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor wts, torch::Tensor out, torch::Tensor wpack,
                  torch::Tensor gs, torch::Tensor w1, torch::Tensor ximg, torch::Tensor actimg, torch::Tensor ybuf,
                  torch::Tensor ssbuf, torch::Tensor counters, torch::Tensor trace, int64_t local_start, int64_t nsm) {
  mW::Params p;
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.ids = ids.data_ptr<int>();
  p.wts = wts.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.wpack = wpack.data_ptr<uint8_t>();
  p.gs = gs.data_ptr<float>();
  p.w1 = w1.data_ptr<float>();
  p.ximg = ximg.data_ptr<uint8_t>();
  p.actimg = actimg.data_ptr<uint8_t>();
  p.ybuf = ybuf.data_ptr<float>();
  p.ssbuf = p.ypart = ssbuf.data_ptr<float>();
  p.cnt = counters.data_ptr<int>();
  p.trace = trace.numel() ? reinterpret_cast<unsigned long long*>(trace.data_ptr()) : nullptr;
  p.M = x.size(0);
  p.ls = local_start;
  p.nsm = nsm;
  TORCH_CHECK(!MOE_WF_F || ssbuf.numel() >= (int64_t)mW::FMAX * mW::NP * mW::VS * 256, "kernel W: ypart too small");
  TORCH_CHECK(ximg.numel() >= (int64_t)mW::MAXVE * 16 * mW::IMG2 && actimg.numel() >= (int64_t)mW::MAXVE * 16 * mW::IMG2 &&
                  ybuf.numel() >= (int64_t)mW::MAXVE * mW::VS * mW::H,
              "kernel W: image or y buffers too small");
  TORCH_CHECK(p.M > 0 && p.M <= mW::MAXM && mW::CT * nsm >= p.M, "kernel W: 1 <= M <= 256 and M <= 2 * nsm");
  auto stream = at::cuda::getCurrentCUDAStream();
  static bool attr = false;
  const int smem = sizeof(mW::Smem);
  if (!attr) {
    cudaFuncSetAttribute(mW::moeW_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    attr = true;
  }
  mW::moeW_kernel<<<nsm, mW::NTHREADS, smem, stream>>>(p);
}
// moe_fixed: kernel W for launches of at most 64 tokens: moeW_wf29.cu compiled with unit lag 5 in namespace mWs
// (host entry moeW_forward_small). With few VEs, lag 12 puts every w13 unit first and leaves the w2 units to a
// late tail; a lag below nsm / 32 hands w2 units to the first wave before their inputs exist.
#undef MOE_RLAG
#define MOE_RLAG 5
#undef MOE_WF_F
#define MOE_WF_F 128
// Kernel W (verify sizes): kernel R's unit schedule with warpgroup MMAs (wgmma, A from registers, B from smem).
//
// A unit is 256 weight rows of one (virtual expert of <= 32 tokens, matrix) over all 4096 K, streamed as 16 stages:
// a 36 KB slab (256 rows x 256 K) plus that K chunk of the VE's activations, already laid out in global memory as
// the wgmma B operand image (core matrices of 8 tokens x 8 K, 4 KB per 8 tokens). Consumer warp w (warpgroup w / 4)
// expands row tile w of the unit (16 rows x 256 K per stage) to BF16 A fragments in registers exactly as kernel A
// does, and each warpgroup issues m64nNk16 wgmmas (N = 8 * ceil(T / 8)) that accumulate 64 rows x N tokens in FP32
// over the whole unit; no cross-warp reduction is needed. x rows are scattered into the B image by a pre-pass at
// kernel start; w13 epilogues write the w2 input activations straight into it. Units are taken from a global
// counter in pipelined segment order (w13 of VE k+LAG before w2 of VE k), VEs by decreasing size.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#ifndef MOE_TRACE
#define MOE_TRACE 0
#endif
// moe_fixed (wf series): 1 = barrier with a monotonic counter and a per-token combine that computes the norm from
// the y rows (no sum-of-squares partials); 0 = the w15 end.
#ifndef MOE_WF_END
#define MOE_WF_END 1
#endif
// moe_fixed: the last MOE_WF_F units (w2 units of the final segment, at most) are split by K into MOE_WF_NP pieces
// of NSTG / MOE_WF_NP stages, taken from the same counter, so the SMs run out of work at nearly the same time.
// Each piece writes its partial sums to its own plane of ypart; the combine adds the planes in a fixed order.
#ifndef MOE_WF_F
#define MOE_WF_F 128
#endif
#ifndef MOE_WF_EARLY
#define MOE_WF_EARLY NSTAGE  // weight slabs of the first unit issued right after the plan
#endif
#ifndef MOE_WF_NP
#define MOE_WF_NP 4
#endif
// moe_fixed: 1 = w2 outputs stored with an L2 evict-last hint, so the combine reads them from L2
#ifndef MOE_WF_YLAST
#define MOE_WF_YLAST 1
#endif
// moe_fixed timing experiment: 0 = no combine (outputs not written)
#ifndef MOE_WF_COMBINE
#define MOE_WF_COMBINE 1
#endif

namespace mWs {
using namespace m2;

constexpr bool kTrace = MOE_TRACE != 0;
__device__ __forceinline__ long long tclock() { return kTrace ? clock64() : 0; }

// moe_fixed (wf26): with MOE_WIDE, experts with 33..64 tokens form one wide VE (more than 64: ceil(n / 64) VEs)
// whose units expand each weight once for both 32-token halves. VS = rows per VE (ybuf, partial planes, slots).
#ifndef MOE_WIDE
#define MOE_WIDE 1
#endif
constexpr int NL = 32, MT = MOE_WIDE ? 64 : 32, VS = 64, MAXM = 256;
constexpr int MAXVE = NL + MAXM * 8 / 32;
constexpr int U13 = 32, U2 = 16, UPE = U13 + U2, NSTG = 16;  // units per w13 / w2 / expert, stages per unit
constexpr int SLAB = 36864, CODEB = 32768;
constexpr int IMG = 32 * 512;  // B image of 32 tokens x one stage: [n8 group 4][k16 step 16][K half 2][8 tokens][16 B]
constexpr int IMG2 = 2 * IMG;  // global image block per (VE, stage): tokens 0-31, then 32-63 (wide VEs)
#ifndef MOE_WNSTAGE
#define MOE_WNSTAGE 4
#endif
constexpr int NSTAGE = MOE_WNSTAGE;
static_assert(NSTG % NSTAGE == 0, "every unit starts at ring slot 0, so slots and descriptors are compile-time");
// Warps 0..15: four consumer warpgroups (setmaxnreg up to MOE_WREG registers). Warps 16..19: the producer
// warpgroup (warp 16 streams, all four shrink to 32 registers and leave after streaming).
constexpr int NCW = 16, W_PROD = 16, NCT = 32 * NCW;
constexpr int NTHREADS = 32 * (NCW + 4);
#ifndef MOE_WREG
#define MOE_WREG 112
#endif
#ifndef MOE_WGS
#define MOE_WGS 2
#endif
constexpr int GS = MOE_WGS;  // k16 steps per wgmma commit group
constexpr int mW_GS = GS;
#ifndef MOE_WGS_WIDE
#define MOE_WGS_WIDE 1
#endif
#ifndef MOE_WMMA_NT
#define MOE_WMMA_NT 1
#endif
#ifndef MOE_RLAG
#define MOE_RLAG 12
#endif
constexpr int LAG = MOE_RLAG;
// x and the routing weights are a predecessor's outputs when the kernel launches as a PDL dependent: load them
// coherently (ld.global.cg), never through the non-coherent path, which the compiler may hoist above the wait.

constexpr int NP = MOE_WF_NP, FMAX = 128;
static_assert(MOE_WF_F <= FMAX && NSTG % (NP * NSTAGE) == 0, "pieces are whole ring rounds");
static_assert(!MOE_WF_F || MOE_WF_END, "split units need the per-token combine");
constexpr int NSS = U2 * NCW;  // sum-of-squares partials per (VE, token): one per (w2 unit, warp)
constexpr float EPS = 1e-8f;
constexpr int C_ACT = 0, C_X = MAXVE * 16, C_BAR = C_X + MAXVE, C_FIN = C_BAR + 1, C_NEXT = C_FIN + 1;

struct Params {
  const __nv_bfloat16* x;
  const int* ids;
  const float* wts;
  __nv_bfloat16* out;
  const uint8_t* wpack;  // [NL][UPE units][NSTG][SLAB]
  const float* gs;
  const float* w1;
  uint8_t* ximg;    // [MAXVE][16 stages][IMG2] x rows of each VE as B images
  uint8_t* actimg;  // [MAXVE][16 stages][IMG2] w2 input activations as B images
  float* ybuf;      // [MAXVE][VS][H]
  float* ssbuf;     // [MAXVE][VS][NSS] (MOE_WF_END 0)
  float* ypart;     // [FMAX * NP][VS][256]: partial w2 outputs of the split units' pieces (same tensor)
  int* cnt;
  unsigned long long* trace;
  int M, ls, nsm;
};

constexpr int CT = 2;  // tokens combined per CTA (host: 2 * nsm >= M)
struct Plan {
  uint32_t mask[NL][MAXM / 32];
  int ecnt[NL], eve0[NL], eng[NL];
  int nve;
  uint8_t ve_exp[MAXVE], ve_n[MAXVE];
  uint8_t order[MAXVE];   // processing order: VEs by decreasing token count (cheapest units last), ties by index
  uint8_t ve_rank[MAXVE];  // processing position of v
  int cexp[CT * 8];  // local experts of the routes of this CTA's combine tokens bid, bid + nsm (-1: not local)
  // combine entries (local routes of those tokens, in route order): ybuf row, routing-weight index, token j
  int cn, cent_row[CT * 8], cent_widx[CT * 8], cent_j[CT * 8];
  int cent_gb[CT * 8];   // unit index of the entry's w2 chunk 0
  int cent_us[CT * 8];   // chunks [0, us) are whole units, [us, 16) split into NP pieces
  int cent_npl[CT * 8];  // staging slots the entry needs: 1, or NP when any chunk is split
  int cent_dup[CT * 8];  // the token routes to this expert twice: the image row is written once
  float cent_g[CT * 8];  // routing weights (loaded before the grid barrier)
};

struct Smem {
  uint8_t ring[NSTAGE][SLAB];
  uint8_t bimg[NSTAGE][IMG];
  Plan plan;
  uint64_t full[NSTAGE], empty[NSTAGE];
  uint64_t uq_full[4];  // unit ids taken by the producer, handed to the consumers
  int uq[4];
};

// Byte offset of K element k (0..255 within a stage) of token n in a B image. Kernel A's K order: k16 step
// (G, j) of a 64-wide group holds, for lane quad c, physical K 64G + 16c + 4j + {0,1} (logical k 2c, 2c+1, core
// matrix half 0) and + {2,3} (logical 2c+8, 2c+9, half 1).
__device__ __forceinline__ int img_off(int k, int n) {
  const int G = k >> 6, c = (k >> 4) & 3, j = (k >> 2) & 3, h = (k >> 1) & 1, e = k & 1;
  return ((((n >> 3) * 16 + 4 * G + j) * 2 + h) * 8 + (n & 7)) * 16 + c * 4 + e * 2;
}

// Global unit g -> (VE position k in processing order, phase, unit u within the matrix), closed form of the
// pipelined order: w13 of k < A, then pairs (w2 of k, w13 of A + k), then the remaining w2.
__device__ __forceinline__ void unit_pos(int g, int nve, int& k, int& ph, int& u) {
  const int A = min(nve, LAG), P = nve - A;
  if (g < A * U13) {
    k = g / U13, ph = 0, u = g % U13;
    return;
  }
  g -= A * U13;
  if (g < P * UPE) {
    const int pr = g / UPE, r = g % UPE;
    if (r < U2) {
      k = pr, ph = 1, u = r;
    } else {
      k = A + pr, ph = 0, u = r - U2;
    }
    return;
  }
  g -= P * UPE;
  k = P + g / U2, ph = 1, u = g % U2;
}

__device__ __forceinline__ void mbar_arrive_dep(uint64_t* bar, float x) {
  uint32_t a = smem_u32(bar);
  asm volatile("" : "+r"(a) : "f"(x));
  asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];" ::"r"(a) : "memory");
}
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.global;" ::: "memory"); }
__device__ __forceinline__ uint64_t policy_evict_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ void st_y(float* a, float v, uint64_t pol) {
  if (MOE_WF_YLAST)
    asm volatile("st.global.L2::cache_hint.f32 [%0], %1, %2;" ::"l"(a), "f"(v), "l"(pol) : "memory");
  else
    *a = v;
}

__device__ __forceinline__ void st_y_if(float* a, float v, uint64_t pol, bool pr) {
  if (MOE_WF_YLAST)
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %3, 0;\n @p st.global.L2::cache_hint.f32 [%0], %1, %2;\n}" ::"l"(a),
                 "f"(v), "l"(pol), "r"((int)pr)
                 : "memory");
  else
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %2, 0;\n @p st.global.f32 [%0], %1;\n}" ::"l"(a), "f"(v),
                 "r"((int)pr)
                 : "memory");
}
__device__ __forceinline__ void st_u32_if(uint8_t* a, uint32_t v, bool pr) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %2, 0;\n @p st.global.b32 [%0], %1;\n}" ::"l"(a), "r"(v),
               "r"((int)pr)
               : "memory");
}
__device__ __forceinline__ float silu_fast(float x) { return __fdividef(x, 1.0f + __expf(-x)); }

// wgmma helpers. Descriptor: K-major, no swizzle; leading (K) byte offset 128 (the two 8-wide K halves of a k16
// step), stride (N) byte offset 4096 (n8 groups).
__device__ __forceinline__ uint64_t bdesc(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(4096 >> 4) << 32);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}
template <int NT>
__device__ __forceinline__ void wg_mma(float (&d)[NT * 4], const uint32_t (&a)[4], uint64_t desc, int acc);
template <>
__device__ __forceinline__ void wg_mma<1>(float (&d)[4], const uint32_t (&a)[4], uint64_t desc, int acc) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %9, 0;\n"
      " wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));
}
template <>
__device__ __forceinline__ void wg_mma<2>(float (&d)[8], const uint32_t (&a)[4], uint64_t desc, int acc) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %13, 0;\n"
      " wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, "
      "1, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));
}
template <>
__device__ __forceinline__ void wg_mma<3>(float (&d)[12], const uint32_t (&a)[4], uint64_t desc, int acc) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %17, 0;\n"
      " wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, "
      "{%12,%13,%14,%15}, %16, p, 1, 1, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
        "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));
}
template <>
__device__ __forceinline__ void wg_mma<4>(float (&d)[16], const uint32_t (&a)[4], uint64_t desc, int acc) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %21, 0;\n"
      " wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
        "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));
}
template <>
__device__ __forceinline__ void wg_mma<5>(float (&d)[20], const uint32_t (&a)[4], uint64_t desc, int acc) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %25, 0;\n"
      " wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, {%20,%21,%22,%23}, %24, p, 1, 1, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));
}
template <>
__device__ __forceinline__ void wg_mma<6>(float (&d)[24], const uint32_t (&a)[4], uint64_t desc, int acc) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %29, 0;\n"
      " wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, p, 1, 1, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));
}
template <>
__device__ __forceinline__ void wg_mma<7>(float (&d)[28], const uint32_t (&a)[4], uint64_t desc, int acc) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %33, 0;\n"
      " wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27}, {%28,%29,%30,%31}, %32, p, 1, 1, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));
}
template <>
__device__ __forceinline__ void wg_mma<8>(float (&d)[32], const uint32_t (&a)[4], uint64_t desc, int acc) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %37, 0;\n"
      " wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));
}
template <int NT>
__device__ __forceinline__ void fence_acc(float (&d)[NT * 4]) {
#pragma unroll
  for (int i = 0; i < NT * 4; ++i) asm volatile("" : "+f"(d[i])::"memory");
}
// Keeps A fragment registers alive (unmodified by the compiler) up to this point: an in-flight wgmma reads them.
template <int G>
__device__ __forceinline__ void fence_regs(uint32_t (&a)[G][4]) {
#pragma unroll
  for (int j = 0; j < G; ++j)
#pragma unroll
    for (int i = 0; i < 4; ++i) asm volatile("" : "+r"(a[j][i])::"memory");
}

// Unit epilogue for warp w (row tile 16u + w), acc in the m16n8 / wgmma D layout per n8 tile t:
// (row n, token 8t+2c), (n, 8t+2c+1), (n+8, 8t+2c), (n+8, 8t+2c+1).
template <int NT>
__device__ __forceinline__ void unit_epilogue(Smem& sm, const Params& p, const float (&acc)[NT * 4], int v, int ph,
                                              int u, int e, int T, int w, int lane, int k, int U, int nve,
                                              int*& pending, int yp) {
  const int n = lane >> 2, c = lane & 3;
  const float g = p.gs[ph * 32 + e];
  if (ph == 0) {
    // Row tile 16u + w: gate rows (lane row n) and up rows (n + 8) of activation column 128u + 8w + n, written into
    // the w2 B image of stage col / 256.
    // Lanes n and n ^ 1 swap one value so each stores a bf16 pair (columns kc, kc + 1 are adjacent in the image):
    // even n token 2c, odd n token 2c + 1.
    const int col = 128 * u + 8 * w + n;
    uint8_t* img = p.actimg + (size_t)(v * 16 + (col >> 8)) * IMG2;
    const int kc = col & 254;
    const bool odd = n & 1;
    // moe_fixed (wf28): epilogues are straight-line code (SiLU without the IEEE division's slow-path branch, one
    // base address, predicated stores): each SM fetches an epilogue's code cold the first time it runs one, at
    // ~0.4 us per KB. Token 8t + 2c + odd sits 4096 t bytes after token 2c + odd (tokens >= 32: the second 16 KB).
    uint8_t* im0 = img + img_off(kc, 2 * c + odd);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const float a0 = silu_fast(acc[4 * t] * g) * (acc[4 * t + 2] * g);
      const float a1 = silu_fast(acc[4 * t + 1] * g) * (acc[4 * t + 3] * g);
      const float other = __shfl_xor_sync(0xffffffffu, odd ? a0 : a1, 4);
      st_u32_if(im0 + 4096 * t, odd ? pack_bf16(other, a1) : pack_bf16(a0, other), 8 * t + 2 * c + odd < T);
    }
    // The count is published after a fence. If this SM's next unit is another w13 unit (which waits on nothing),
    // the fence and count move to that unit's second stage, when the stores have drained; otherwise now.
    mbar_wait(&sm.uq_full[(k + 1) & 3], ((k + 1) >> 2) & 1);
    const int gnext = *reinterpret_cast<volatile int*>(&sm.uq[(k + 1) & 3]);
    int nph = 1;
    if (gnext < U) {
      int kv2, u2;
      unit_pos(gnext, nve, kv2, nph, u2);
    }
    if (nph == 0) {
      pending = p.cnt + C_ACT + v * 16 + (u >> 1);
    } else {
      __threadfence();
      __syncwarp();
      if (lane == 0) atomicAdd(p.cnt + C_ACT + v * 16 + (u >> 1), 1);
    }
  } else {
    const int o0 = 256 * u + 16 * w + n, o1 = o0 + 8;
    const uint64_t pol = MOE_WF_YLAST ? policy_evict_last() : 0;
    if (yp >= 0) {  // moe_fixed: a piece of a split unit -> its own plane [VS][256]
      float* yq = p.ypart + (size_t)yp * VS * 256 + 16 * w + n;
      float* yq0 = yq + 2 * c * 256;
#pragma unroll
      for (int t = 0; t < NT; ++t) {
        const int t0 = 8 * t + 2 * c;
        float* y = yq0 + t * 8 * 256;
        st_y_if(y, acc[4 * t] * g, pol, t0 < T), st_y_if(y + 8, acc[4 * t + 2] * g, pol, t0 < T);
        st_y_if(y + 256, acc[4 * t + 1] * g, pol, t0 + 1 < T), st_y_if(y + 264, acc[4 * t + 3] * g, pol, t0 + 1 < T);
      }
      return;
    }
#if MOE_WF_END
    float* yb0 = p.ybuf + (size_t)(v * VS + 2 * c) * H + o0;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int t0 = 8 * t + 2 * c;
      float* y = yb0 + (size_t)t * 8 * H;
      st_y_if(y, acc[4 * t] * g, pol, t0 < T), st_y_if(y + 8, acc[4 * t + 2] * g, pol, t0 < T);
      st_y_if(y + H, acc[4 * t + 1] * g, pol, t0 + 1 < T), st_y_if(y + H + 8, acc[4 * t + 3] * g, pol, t0 + 1 < T);
    }
    return;
#endif
#if !MOE_WF_END
    const float w0 = p.w1[o0], w1v = p.w1[o1];
#endif
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int t0 = 8 * t + 2 * c;
      const float y00 = acc[4 * t] * g, y01 = acc[4 * t + 1] * g, y10 = acc[4 * t + 2] * g, y11 = acc[4 * t + 3] * g;
      if (t0 < T) {
        st_y(p.ybuf + (size_t)(v * VS + t0) * H + o0, y00, pol);
        st_y(p.ybuf + (size_t)(v * VS + t0) * H + o1, y10, pol);
      }
      if (t0 + 1 < T) {
        st_y(p.ybuf + (size_t)(v * VS + t0 + 1) * H + o0, y01, pol);
        st_y(p.ybuf + (size_t)(v * VS + t0 + 1) * H + o1, y11, pol);
      }
#if !MOE_WF_END
      float sa = (y00 * w0) * (y00 * w0) + (y10 * w1v) * (y10 * w1v);
      float sb = (y01 * w0) * (y01 * w0) + (y11 * w1v) * (y11 * w1v);
#pragma unroll
      for (int o = 4; o < 32; o <<= 1) {
        sa += __shfl_xor_sync(0xffffffffu, sa, o);
        sb += __shfl_xor_sync(0xffffffffu, sb, o);
      }
      if (n == 0) {
        if (t0 < T) p.ssbuf[(size_t)(v * VS + t0) * NSS + u * 16 + w] = sa;
        if (t0 + 1 < T) p.ssbuf[(size_t)(v * VS + t0 + 1) * NSS + u * 16 + w] = sb;
      }
#endif
    }
  }
}

template <int NT>
__device__ __forceinline__ void run_unit(Smem& sm, const Params& p, uint32_t it, int v, int ph, int u, int e, int T,
                                         int w, int lane, long long (&pt)[3], unsigned long long* ut, int k, int U,
                                         int nve, int*& pending, int yp) {
  const int n = lane >> 2, c = lane & 3;
  float acc[NT * 4];
#pragma unroll
  for (int i = 0; i < NT * 4; ++i) acc[i] = 0.f;
  // A fragments for two k16 steps per wgmma group, alternating between two register sets; a set is rewritten
  // only after wait_group has retired the group that read it.
  // moe_fixed: wide units (NT > 4) hold up to 32 accumulators, so their A sets are MOE_WGS_WIDE k16 steps
  constexpr int GS = NT > 4 ? MOE_WGS_WIDE : mW_GS;
  uint32_t aA[GS][4], aB[GS][4];
  // Units are NSTG stages and NSTG % NSTAGE == 0, so stage s of every unit uses ring slot s % NSTAGE; the inner
  // loop is unrolled over the slots, making slab addresses and wgmma descriptors compile-time constants.
  for (int s4 = 0; s4 < (yp < 0 ? NSTG / NSTAGE : NSTG / NSTAGE / NP); ++s4) {  // moe_fixed: pieces
    const uint32_t par = (it / NSTAGE + s4) & 1;
#pragma unroll 1  // moe_decode2 k1: smaller code, fewer instruction-cache misses
  for (int q = 0; q < NSTAGE; ++q) {
    const int s = s4 * NSTAGE + q;
    const long long t0 = tclock();
    mbar_wait(&sm.full[q], par);
    const long long t1 = tclock();
    const uint8_t* wst = sm.ring[q];
    const uint4* codes = reinterpret_cast<const uint4*>(wst + w * 2048);
    const uint2 sc = reinterpret_cast<const uint2*>(wst + CODEB + w * 256)[lane];
    // moe_fixed: a wide stage's 64-token image fills the slot pair 2 (q & 1), 2 (q & 1) + 1 (n8 groups 0-7)
    const uint64_t d0 = bdesc(smem_u32(sm.bimg[NT > 4 ? 2 * (q & 1) : q]));
#pragma unroll
    for (int G = 0; G < 4; ++G) {
      const uint4 wd = codes[G * 32 + lane];
      const uint32_t sw = G < 2 ? sc.x : sc.y;
      const int b = (2 * G) & 3;
      const uint32_t Sr = scale_dup(sw, b), Sr8 = scale_dup(sw, b + 1);
      const uint32_t wa[4] = {wd.x, wd.y, wd.z, wd.w};
#pragma unroll
      for (int hf = 0; hf < 4 / GS; ++hf) {
        const int gi = G * (4 / GS) + hf;  // group index within the stage (an even count per stage)
        uint32_t(&a)[GS][4] = (gi & 1) ? aB : aA;
#pragma unroll
        for (int j = 0; j < GS; ++j) dequant(wa[GS * hf + j], Sr, Sr8, a[j]);
        wg_fence();
#pragma unroll
        for (int j = 0; j < GS; ++j)
          wg_mma<NT>(acc, a[j], d0 + (uint64_t)((4 * G + GS * hf + j) * 16), (s | G | hf | j) != 0);
        wg_commit();
        wg_wait<1>();
        // The accumulators stay untouched until wait_group 0 (touching them with a group in flight makes ptxas
        // serialize every wgmma); the other A set's group has retired.
        fence_regs((gi & 1) ? aA : aB);
        if (gi == 0 && s > 0 && lane == 0)
          mbar_arrive(&sm.empty[(q + NSTAGE - 1) % NSTAGE]);  // the previous stage's wgmmas have retired
      }
    }
    if (q == 1 && s4 == 0 && pending) {
      // Publish the previous w13 unit's activations now that its stores have drained (see the epilogue).
      __threadfence();
      __syncwarp();
      if (lane == 0) atomicAdd(pending, 1);
      pending = nullptr;
    }
    if (kTrace) pt[0] += t1 - t0, pt[1] += tclock() - t1;
  }
  }
  wg_wait<0>();
  fence_acc<NT>(acc);
  fence_regs(aA);
  fence_regs(aB);
  if (lane == 0) mbar_arrive(&sm.empty[NSTAGE - 1]);
  const long long t2 = tclock();
  if (ut && w == 0 && lane == 0) ut[32] = gtimer();
  unit_epilogue<NT>(sm, p, acc, v, ph, u, e, T, w, lane, k, U, nve, pending, yp);
  if (kTrace) pt[2] += tclock() - t2;
  if (ut && w == 0 && lane == 0) ut[64] = gtimer();
}

__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}

// Small VEs (NT <= MOE_WMMA_NT n8 tiles): the same unit, slabs and B images, with mma.sync m16n8k16 per warp (no
// warpgroup coupling). ldmatrix.x4 at image + lane * 16 loads 4 consecutive core matrices = B fragments (b0, b1)
// of two k16 steps for one n8 tile.
template <int NT>
__device__ __forceinline__ void run_unit_mma(Smem& sm, const Params& p, uint32_t it, int v, int ph, int u, int e,
                                             int T, int w, int lane, long long (&pt)[3], unsigned long long* ut,
                                             int k, int U, int nve, int*& pending, int yp) {
  float acc[NT * 4];
#pragma unroll
  for (int i = 0; i < NT * 4; ++i) acc[i] = 0.f;
  for (int s4 = 0; s4 < (yp < 0 ? NSTG / NSTAGE : NSTG / NSTAGE / NP); ++s4) {  // moe_fixed: pieces
    const uint32_t par = (it / NSTAGE + s4) & 1;
#pragma unroll
    for (int q = 0; q < NSTAGE; ++q) {
      const long long t0 = tclock();
      mbar_wait(&sm.full[q], par);
      const long long t1 = tclock();
      const uint8_t* wst = sm.ring[q];
      const uint4* codes = reinterpret_cast<const uint4*>(wst + w * 2048);
      const uint2 sc = reinterpret_cast<const uint2*>(wst + CODEB + w * 256)[lane];
      const uint32_t bb = smem_u32(sm.bimg[q]) + lane * 16;
#pragma unroll
      for (int G = 0; G < 4; ++G) {
        const uint4 wd = codes[G * 32 + lane];
        const uint32_t sw = G < 2 ? sc.x : sc.y;
        const int b = (2 * G) & 3;
        const uint32_t Sr = scale_dup(sw, b), Sr8 = scale_dup(sw, b + 1);
        const uint32_t wa[4] = {wd.x, wd.y, wd.z, wd.w};
        uint32_t bf[NT][2][4];
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
          for (int jp = 0; jp < 2; ++jp) ldsm_x4(bb + t * 4096 + (4 * G + 2 * jp) * 256, bf[t][jp]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          uint32_t a[4];
          dequant(wa[j], Sr, Sr8, a);
#pragma unroll
          for (int t = 0; t < NT; ++t)
            mma_bf16(*reinterpret_cast<float(*)[4]>(&acc[4 * t]), a, bf[t][j >> 1][2 * (j & 1)],
                     bf[t][j >> 1][2 * (j & 1) + 1]);
        }
      }
      // Lane 0's accumulators depend on every lane's fragments (mma.sync is warp-wide): the slot is released after
      // all of this warp's reads of it.
      if (lane == 0) {
        float d = 0.f;
#pragma unroll
        for (int t = 0; t < NT; ++t) d += acc[4 * t];
        mbar_arrive_dep(&sm.empty[q], d);
      }
      if (q == 1 && s4 == 0 && pending) {
        __threadfence();
        __syncwarp();
        if (lane == 0) atomicAdd(pending, 1);
        pending = nullptr;
      }
      if (kTrace) pt[0] += t1 - t0, pt[1] += tclock() - t1;
    }
  }
  const long long t2 = tclock();
  if (ut && w == 0 && lane == 0) ut[32] = gtimer();
  unit_epilogue<NT>(sm, p, acc, v, ph, u, e, T, w, lane, k, U, nve, pending, yp);
  if (kTrace) pt[2] += tclock() - t2;
  if (ut && w == 0 && lane == 0) ut[64] = gtimer();
}

// Route (token t, local expert e) -> (VE, token slot), matching the plan's balanced split of e's tokens.
__device__ __forceinline__ void route_slot(const Plan& pl, int t, int e, int& v, int& slot) {
  int pos = 0;
  for (int w = 0; w < (t >> 5); ++w) pos += __popc(pl.mask[e][w]);
  pos += __popc(pl.mask[e][t >> 5] & ((1u << (t & 31)) - 1u));
  const int n = pl.ecnt[e], ng = pl.eng[e], bse = n / ng, extra = n % ng;
  const int big = extra * (bse + 1);
  const int gi = pos < big ? pos / (bse + 1) : extra + (pos - big) / bse;
  slot = pos - (gi * bse + min(gi, extra));
  v = pl.eve0[e] + gi;
}

__global__ void __launch_bounds__(NTHREADS, 1) moeW_kernel(Params p) {
  extern __shared__ __align__(128) uint8_t smem_raw[];
  Smem& sm = *reinterpret_cast<Smem*>(smem_raw);
  Plan& pl = sm.plan;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nsm = p.nsm, bid = blockIdx.x;
  unsigned long long* tr = kTrace && p.trace ? p.trace + bid * 32 : nullptr;
  // Per-unit timestamps (first 32 units): consumer start / compute end / end, producer start / last issue /
  // first activation ready, unit id (g + 10000 * phase + 100000 * NT as a timestamp offset), loop top.
  unsigned long long* tr2 = kTrace && p.trace ? p.trace + p.nsm * 32 + bid * 256 : nullptr;
  if (tr && tid == 0) tr[0] = gtimer();

  // ==== moe_fixed: plan, first unit's weights, x pre-pass ====
  constexpr int NIDS = (MAXM * 8 + NTHREADS - 1) / NTHREADS;
  int myid[NIDS];
#pragma unroll
  for (int k = 0; k < NIDS; ++k) {
    const int i = tid + k * NTHREADS;
    myid[k] = i < p.M * 8 ? p.ids[i] : -1;
  }
  // This CTA writes the B-image rows of its tokens bid and bid + nsm (the same tokens it combines). Consumer
  // thread (warp s, lane (G, j, h)) loads the 8 K elements of one 16-byte image chunk of stage s: K = 256 s + 64 G
  // + 16 c + 4 j + 2 h + {0, 1}, c = 0..3 (see img_off). The rows load now, while the plan is built.
  const int xs = warp, xG = lane >> 3, xj = (lane >> 1) & 3, xh = lane & 1;
  uint4 xa = make_uint4(0u, 0u, 0u, 0u), xb = xa;
  if (warp < NCW) {
    const uint32_t* xw = reinterpret_cast<const uint32_t*>(p.x) + 128 * xs + 32 * xG + 2 * xj + xh;
    if (bid < p.M) {
      const uint32_t* r = xw + (size_t)bid * (H / 2);
      xa = make_uint4(XLD(r), XLD(r + 8), XLD(r + 16), XLD(r + 24));
    }
    if (bid + nsm < p.M) {
      const uint32_t* r = xw + (size_t)(bid + nsm) * (H / 2);
      xb = make_uint4(XLD(r), XLD(r + 8), XLD(r + 16), XLD(r + 24));
    }
  }
  for (int i = tid; i < NL * (MAXM / 32); i += NTHREADS) (&pl.mask[0][0])[i] = 0u;
  if (tid < NSTAGE) {
    mbar_init(&sm.full[tid], 1);
    mbar_init(&sm.empty[tid], NCW);
  }
  if (tid >= 32 && tid < 36) mbar_init(&sm.uq_full[tid - 32], 1);
  if (tid >= 64 && tid < 64 + CT * 8) pl.cexp[tid - 64] = -1;
  __syncthreads();
#pragma unroll
  for (int k = 0; k < NIDS; ++k) {
    const int i = tid + k * NTHREADS;
    const int e = myid[k] - p.ls;
    if (i < p.M * 8 && (unsigned)e < NL) {
      const int t = i >> 3;
      atomicOr(&pl.mask[e][t >> 5], 1u << (t & 31));
      if (t == bid || t == bid + nsm) pl.cexp[(t == bid ? 0 : 8) + (i & 7)] = e;
    }
  }
  if (tid == 0) fence_mbar_init();
  __syncthreads();
  if (tr && tid == 0) tr[16] = gtimer();  // masks built
  if (warp == 0) {
    // VEs of expert e (lane): ng = ceil(n / 32) of sizes n / ng, the first n % ng one larger
    const int e = lane;
    int n = 0;
#pragma unroll
    for (int w = 0; w < MAXM / 32; ++w) n += __popc(pl.mask[e][w]);
    const int ng = (n + MT - 1) / MT;
    int ve0 = ng;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int b = __shfl_up_sync(0xffffffffu, ve0, o);
      if (lane >= o) ve0 += b;
    }
    if (lane == 31) pl.nve = ve0;
    ve0 -= ng;
    pl.ecnt[e] = n, pl.eve0[e] = ve0, pl.eng[e] = ng;
    if (ng) {
      const int bse = n / ng, extra = n % ng;
      for (int g = 0; g < ng; ++g) pl.ve_exp[ve0 + g] = (uint8_t)e, pl.ve_n[ve0 + g] = (uint8_t)(bse + (g < extra));
    }
  }
  __syncthreads();
  const int nve = pl.nve, U = nve * UPE;
  // Work items: units [0, Uw) whole, then the last F units as NP pieces each (items [Uw, NI)).
  const int F = min(MOE_WF_F, min(nve, LAG) * U2), Uw = U - F, NI = Uw + F * NP;
  // Processing order (identical in every CTA): rank of v = VEs that are larger, or as large with a smaller index.
  for (int v = warp; v < nve; v += NTHREADS / 32) {
    const int Tv = pl.ve_n[v];
    int rank = 0;
    for (int u0 = 0; u0 < nve; u0 += 32) {
      const int uu = u0 + lane, Tu = uu < nve ? pl.ve_n[uu] : 0;
      rank += __popc(__ballot_sync(0xffffffffu, Tu > Tv || (Tu == Tv && uu < v)));
    }
    if (lane == 0) pl.order[rank] = (uint8_t)v, pl.ve_rank[v] = (uint8_t)rank;
  }
  __syncthreads();
  if (tr && tid == 0) tr[17] = gtimer();  // VE table and order done
  // The producer issues the first unit's first NSTAGE weight slabs now (they need only the order); their B images
  // follow in the producer loop once the inputs are ready.
  if (warp == W_PROD && lane == 0 && bid < Uw) {
    int kv, ph, u;
    unit_pos(bid, nve, kv, ph, u);
    const int v = pl.order[kv], e = pl.ve_exp[v], Tf = pl.ve_n[v];
    const int ib = Tf <= 32 ? ((Tf + 7) >> 3) * 4096 : IMG + ((Tf - 32 + 7) >> 3) * 4096;
    const uint64_t pol = policy_evict_first();
    const uint8_t* src = p.wpack + (size_t)(e * UPE + (ph ? U13 : 0) + u) * NSTG * SLAB;
#pragma unroll
    for (int s = 0; s < MOE_WF_EARLY; ++s) {
      mbar_expect_tx(&sm.full[s], SLAB + ib);
      bulk_g2s(sm.ring[s], src + (size_t)s * SLAB, SLAB, &sm.full[s], pol);
    }
    if (tr) tr[21] = gtimer();  // first weight slabs issued
  }
  // Warp 19: the (VE, slot) of every local route of tokens bid and bid + nsm, compacted in route order; the
  // pre-pass writes these image rows and the combine reads these y rows.
  if (warp == NTHREADS / 32 - 1) {
    const int e = lane < CT * 8 ? pl.cexp[lane] : -1;
    int row = -1;
    if (e >= 0) {
      int v, slot;
      route_slot(pl, bid + (lane >> 3) * nsm, e, v, slot);
      row = v * VS + slot;
    }
    const uint32_t bal = __ballot_sync(0xffffffffu, row >= 0);
    const uint32_t same = __match_any_sync(0xffffffffu, row >= 0 ? row : -1 - lane);
    if (row >= 0) {
      const int i = __popc(bal & ((1u << lane) - 1u));
      pl.cent_row[i] = row, pl.cent_j[i] = lane >> 3, pl.cent_widx[i] = (bid + (lane >> 3) * nsm) * 8 + (lane & 7);
      pl.cent_dup[i] = (same & ((1u << lane) - 1u)) != 0;
      const int A = min(nve, LAG), P = nve - A, kk = pl.ve_rank[row / VS];
      const int gb = kk < P ? A * U13 + kk * UPE : A * U13 + P * UPE + (kk - P) * U2;
      const int us = max(0, min(U2, Uw - gb));
      pl.cent_gb[i] = gb, pl.cent_us[i] = us, pl.cent_npl[i] = us < U2 ? NP : 1;
    }
    if (lane == 0) pl.cn = __popc(bal);
  }
  if (warp >= NCW) {
    asm volatile("bar.arrive 2, %0;" ::"n"(NTHREADS) : "memory");
  } else {
    named_sync(2, NTHREADS);
    if (tr && tid == 0) tr[18] = gtimer();  // plan done
    // ---- x pre-pass: one 16-byte store per thread per local route of this CTA's tokens, then one publish ----
    const int cn = pl.cn;
    for (int i = 0; i < cn; ++i) {
      if (pl.cent_dup[i]) continue;
      const int row = pl.cent_row[i], slot = row % VS;
      uint8_t* img = p.ximg + ((size_t)(row / VS) * 16 + xs) * IMG2 + (slot >> 5) * IMG;
      *reinterpret_cast<uint4*>(img + (((((slot & 31) >> 3) * 16 + 4 * xG + xj) * 2 + xh) * 8 + (slot & 7)) * 16) =
          pl.cent_j[i] ? xb : xa;
    }
    if (tr && tid == 0) tr[19] = gtimer();  // image stores issued
    if (cn) {
      named_sync(3, NCT);
      if (tid == 0) {
        __threadfence();
        for (int i = 0; i < cn; ++i)
          if (!pl.cent_dup[i]) atomicAdd(p.cnt + C_X + pl.cent_row[i] / VS, 1);
      }
    }
    if (tr && tid == 0) tr[1] = gtimer();  // pre-pass published
  }
  // ==== end moe_fixed: plan, first unit's weights, x pre-pass ====

  if (warp >= NCW) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;");
    if (warp != W_PROD) return;
    // ---- producer: per stage one weight slab and the VE's B image for that K chunk ----
    const uint64_t pol_first = policy_evict_first(), pol_norm = policy_evict_normal();
    uint32_t it = 0;
    int q = 0;
    uint32_t par = 0;
    long long pwait = 0;
    uint32_t wide_until = 0;  // stages up to this index still follow a wide stage (images 2 deep)
    // Units are taken dynamically from a global counter in increasing order (so every unit a stage waits on was
    // taken earlier by a running SM). Unit bid is this SM's first; the next is taken two stages before the
    // current one is fully issued.
    int gi = bid;
    for (int k = 0;; ++k) {
      if (lane == 0) {
        sm.uq[k & 3] = gi;
        mbar_arrive(&sm.uq_full[k & 3]);
      }
      if (gi >= NI) break;
      // moe_fixed: item gi -> unit g and its stages [s0, s0 + ns)
      const int g = gi < Uw ? gi : Uw + (gi - Uw) / NP;
      const int ns = gi < Uw ? NSTG : NSTG / NP, s0 = gi < Uw ? 0 : ((gi - Uw) % NP) * ns;
      int kv, ph, u;
      unit_pos(g, nve, kv, ph, u);
      const int v = pl.order[kv], e = pl.ve_exp[v], T = pl.ve_n[v];
      const bool wide = T > 32;
      const int ib = wide ? IMG + ((T - 32 + 7) >> 3) * 4096 : ((T + 7) >> 3) * 4096;
      const uint64_t pol = pol_first;  // weights: evict_first always (moe_decode2 k1)
      const uint8_t* src = p.wpack + (size_t)(e * UPE + (ph ? U13 : 0) + u) * NSTG * SLAB;
      const uint8_t* isrc = (ph ? p.actimg : p.ximg) + (size_t)v * 16 * IMG2;
      int gn = 0;
      if (tr && lane == 0 && k < 32) tr2[96 + k] = gtimer();
      if (lane == 0) {
        for (int s = s0; s < s0 + ns; ++s, ++it) {
          if (s == s0 + ns - 2) gn = nsm + atomicAdd(p.cnt + C_NEXT, 1);
          if (k > 0 || s >= MOE_WF_EARLY || bid >= Uw) {  // moe_fixed: the first unit's first NSTAGE slabs went out early
            if (it >= NSTAGE) mbar_wait(&sm.empty[q], par ^ 1);
            mbar_expect_tx(&sm.full[q], SLAB + ib);
            bulk_g2s(sm.ring[q], src + (size_t)s * SLAB, SLAB, &sm.full[q], pol);
          }
          if (ph || s == 0) {
            const long long t0 = tclock();
            spin_ge(ph ? p.cnt + C_ACT + v * 16 + s : p.cnt + C_X + v, ph ? 32 : T);
            fence_proxy_async();  // the image was written by other SMs' generic stores
            pwait += tclock() - t0;
            if (tr && s == 0 && k < 32) tr2[160 + k] = gtimer();
            if (tr && k == 0 && s == 0) tr[22] = gtimer();  // first unit's input ready
          }
          // moe_fixed: a wide stage's image fills slots 2 (q & 1) and 2 (q & 1) + 1, so wide images are 2 deep: a wide
          // image, and each of the three images after the last wide one, waits until the stage two back has retired
          // (in-order retirement then frees every slot it overwrites).
          if (wide) wide_until = it + 3;
          if (it <= wide_until && it >= 2) mbar_wait(&sm.empty[(it - 2) % NSTAGE], ((it - 2) / NSTAGE) & 1);
          bulk_g2s(wide ? sm.bimg[2 * (q & 1)] : sm.bimg[q], isrc + (size_t)s * IMG2, ib, &sm.full[q], pol_norm);
          if (++q == NSTAGE) q = 0, par ^= 1;
        }
      }
      __syncwarp();
      if (tr && lane == 0 && k < 32) tr2[128 + k] = gtimer();
      gi = __shfl_sync(0xffffffffu, gn, 0);
      it = __shfl_sync(0xffffffffu, it, 0);
      q = __shfl_sync(0xffffffffu, q, 0);
      par = __shfl_sync(0xffffffffu, par, 0);
    }
    if (tr && lane == 0) tr[5] = gtimer(), tr[11] = pwait;
    return;  // the bulk copies complete on the consumers' barriers; nothing below involves this warpgroup
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(MOE_WREG));
  {
    // ---- consumers: warpgroups 0..3 ----
    const int w = warp;
    uint32_t it = 0;
    long long pt[3] = {0, 0, 0};
    int* pending = nullptr;
    const long long tstart = tclock();
    const unsigned long long gstart = tr ? gtimer() : 0;
    if (tr && w == 0 && lane == 0) {
      mbar_wait(&sm.full[0], 0);
      tr[23] = gtimer();  // first stage in hand
    }
    int nunits = 0;
    for (int k = 0;; ++k, ++nunits) {
      const unsigned long long tq = tr ? gtimer() : 0;
      mbar_wait(&sm.uq_full[k & 3], (k >> 2) & 1);
      const int gi = *reinterpret_cast<volatile int*>(&sm.uq[k & 3]);
      if (tr && w == 0 && lane == 0 && k < 32) tr2[224 + k] = tq;
      if (gi >= NI) break;
      const int g = gi < Uw ? gi : Uw + (gi - Uw) / NP, yp = gi < Uw ? -1 : gi - Uw;  // moe_fixed: pieces
      int kv, ph, u;
      unit_pos(g, nve, kv, ph, u);
      const int v = pl.order[kv], e = pl.ve_exp[v], T = pl.ve_n[v];
      unsigned long long* ut = tr && k < 32 ? tr2 + k : nullptr;
      if (ut && w == 0 && lane == 0) ut[0] = gtimer(), ut[192] = tr[0] + 1000ull * (g + 10000 * ph + 100000 * ((T + 7) >> 3));
      switch ((T + 7) >> 3) {
        case 1: run_unit_mma<1>(sm, p, it, v, ph, u, e, T, w, lane, pt, ut, k, Uw, nve, pending, yp); break;
        case 2:
          if (MOE_WMMA_NT >= 2)
            run_unit_mma<2>(sm, p, it, v, ph, u, e, T, w, lane, pt, ut, k, Uw, nve, pending, yp);
          else
            run_unit<2>(sm, p, it, v, ph, u, e, T, w, lane, pt, ut, k, Uw, nve, pending, yp);
          break;
        case 3: run_unit<3>(sm, p, it, v, ph, u, e, T, w, lane, pt, ut, k, Uw, nve, pending, yp); break;
#if MOE_WIDE
        case 4: run_unit<4>(sm, p, it, v, ph, u, e, T, w, lane, pt, ut, k, Uw, nve, pending, yp); break;
        case 5: run_unit<5>(sm, p, it, v, ph, u, e, T, w, lane, pt, ut, k, Uw, nve, pending, yp); break;
        case 6: run_unit<6>(sm, p, it, v, ph, u, e, T, w, lane, pt, ut, k, Uw, nve, pending, yp); break;
        case 7: run_unit<7>(sm, p, it, v, ph, u, e, T, w, lane, pt, ut, k, Uw, nve, pending, yp); break;
        default: run_unit<8>(sm, p, it, v, ph, u, e, T, w, lane, pt, ut, k, Uw, nve, pending, yp); break;
#else
        default: run_unit<4>(sm, p, it, v, ph, u, e, T, w, lane, pt, ut, k, Uw, nve, pending, yp); break;
#endif
      }
      it += yp < 0 ? NSTG : NSTG / NP;
      if (tr && w == 0 && lane == 0 && k == 0) tr[24] = gtimer();  // first unit done
    }
    if (tr && tid == 0) {
      tr[2] = gtimer(), tr[8] = pt[0], tr[9] = pt[1], tr[10] = pt[2], tr[15] = it, tr[13] = nunits;
      tr[14] = (tclock() - tstart) * 1000 / (long long)(gtimer() - gstart + 1);
    }
  }
#if MOE_WF_END
  // ==== moe_fixed: grid barrier and combine ====
  // The combine's inputs that do not depend on other SMs ((1 + w) of this thread's columns, the routing weights)
  // are loaded before the barrier, so only the y loads remain after it.
  const int c0 = 8 * tid, cn = pl.cn;
  float4 wa = make_float4(0.f, 0.f, 0.f, 0.f), wb = wa;
  if (tid < cn) pl.cent_g[tid] = XLD(p.wts + pl.cent_widx[tid]);
  if (cn) wa = __ldg(reinterpret_cast<const float4*>(p.w1 + c0)), wb = __ldg(reinterpret_cast<const float4*>(p.w1 + c0 + 4));
  named_sync(1, NCT);  // thread 0's fence below makes every consumer warp's global stores visible
  if (tr && tid == 0) tr[25] = gtimer();  // arriving at the grid barrier
  // The barrier counter only grows (each launch adds nsm), so it is never reset.
  if (tid == 0) {
    __threadfence();
    const int old = atomicAdd(p.cnt + C_BAR, 1);
    const int target = (old / nsm + 1) * nsm;
    while (ld_acquire(p.cnt + C_BAR) < target) __nanosleep(20);
  }
  named_sync(1, NCT);
  if (tr && tid == 0) tr[3] = gtimer();
  // Every unit has been claimed and every dependency wait has passed: zero the counters for the next launch.
  for (int i = bid * NCT + tid; i < C_BAR; i += nsm * NCT) p.cnt[i] = 0;
  if (bid == 0 && tid == 0) p.cnt[C_NEXT] = 0;
  // ---- combine: CTA bid writes tokens bid, bid + nsm. out[t] = sum_k g_k z_k rsqrt(mean(z_k^2) + eps) with
  // z = y (1 + w). Per batch of entries: every thread copies its 8 columns of each entry (or of each piece plane
  // of a split chunk) into a shared-memory slot with cp.async, sums the planes in a fixed order and scales by
  // (1 + w); then warp b reduces entry b's whole row (entries in parallel), and every thread accumulates its
  // columns. Thread tid's columns [8 tid, 8 tid + 8) lie in w2 chunk (unit) warp of every route.
  if (MOE_WF_COMBINE && bid < p.M) {
    constexpr int NSL = 12;  // 16 KB staging slots (ring and B-image buffers, free after the last unit)
    static_assert(NSL * H * 4 + 64 <= NSTAGE * (SLAB + IMG), "staging fits the ring and image buffers");
    float* ys = reinterpret_cast<float*>(&sm.ring[0][0]);
    float* fac = ys + NSL * H;  // [NSL] factors g * rsqrt(mean(z^2) + eps)
    float o0[8], o1[8];  // tokens bid, bid + nsm
#pragma unroll
    for (int u = 0; u < 8; ++u) o0[u] = 0.f, o1[u] = 0.f;
    for (int b0 = 0; b0 < cn;) {
      int nb = 0, nsl = 0;
      while (b0 + nb < cn && nsl + pl.cent_npl[b0 + nb] <= NSL) nsl += pl.cent_npl[b0 + nb++];
#pragma unroll 1
      for (int b = 0, sl = 0; b < nb; sl += pl.cent_npl[b0 + b], ++b) {
        const int i = b0 + b, row = pl.cent_row[i];
        if (warp < pl.cent_us[i]) {
          const float* y = p.ybuf + (size_t)row * H + c0;
          cp_async16(ys + sl * H + c0, y);
          cp_async16(ys + sl * H + c0 + 4, y + 4);
        } else {
          const float* y = p.ypart + ((size_t)(pl.cent_gb[i] + warp - Uw) * NP * VS + row % VS) * 256 + (c0 & 255);
#pragma unroll 1
          for (int pc = 0; pc < NP; ++pc) {
            cp_async16(ys + (sl + pc) * H + c0, y + pc * VS * 256);
            cp_async16(ys + (sl + pc) * H + c0 + 4, y + pc * VS * 256 + 4);
          }
        }
      }
      asm volatile("cp.async.wait_all;" ::: "memory");
      if (tr && tid == 0 && b0 == 0) tr[28] = gtimer();  // first batch's y in shared memory
      // z = (sum of planes) * (1 + w), written back to the entry's first slot (this thread's columns)
#pragma unroll 1
      for (int b = 0, sl = 0; b < nb; sl += pl.cent_npl[b0 + b], ++b) {
        float4* yp4 = reinterpret_cast<float4*>(ys + sl * H + c0);
        float4 ya = yp4[0], yb = yp4[1];
        if (warp >= pl.cent_us[b0 + b]) {
#pragma unroll 1
          for (int pc = 1; pc < NP; ++pc) {
            const float4 a0 = yp4[pc * H / 4], a1 = yp4[pc * H / 4 + 1];
            ya.x += a0.x, ya.y += a0.y, ya.z += a0.z, ya.w += a0.w;
            yb.x += a1.x, yb.y += a1.y, yb.z += a1.z, yb.w += a1.w;
          }
        }
        yp4[0] = make_float4(ya.x * wa.x, ya.y * wa.y, ya.z * wa.z, ya.w * wa.w);
        yp4[1] = make_float4(yb.x * wb.x, yb.y * wb.y, yb.z * wb.z, yb.w * wb.w);
      }
      named_sync(1, NCT);
      if (tr && tid == 0 && b0 == 0) tr[29] = gtimer();  // first batch's z rows ready
      if (warp < nb) {  // warp b: mean of entry b's z^2 over all H columns
        int sl = 0;
        for (int b = 0; b < warp; ++b) sl += pl.cent_npl[b0 + b];
        const float4* z4 = reinterpret_cast<const float4*>(ys + sl * H);
        float s0 = 0.f, s1 = 0.f;
#pragma unroll 4
        for (int m = 0; m < H / 4 / 32; m += 2) {
          const float4 a = z4[lane + 32 * m], c = z4[lane + 32 * (m + 1)];
          s0 += (a.x * a.x + a.y * a.y) + (a.z * a.z + a.w * a.w);
          s1 += (c.x * c.x + c.y * c.y) + (c.z * c.z + c.w * c.w);
        }
        const float sq = warp_sum(s0 + s1);
        if (lane == 0) fac[warp] = pl.cent_g[b0 + warp] * rsqrtf(sq * (1.0f / H) + EPS);
      }
      named_sync(1, NCT);
#pragma unroll 1
      for (int b = 0, sl = 0; b < nb; sl += pl.cent_npl[b0 + b], ++b) {
        const float f = fac[b];
        const float f0 = pl.cent_j[b0 + b] ? 0.f : f, f1 = pl.cent_j[b0 + b] ? f : 0.f;
        const float4* z4 = reinterpret_cast<const float4*>(ys + sl * H + c0);
        const float4 za = z4[0], zb = z4[1];
        const float zv[8] = {za.x, za.y, za.z, za.w, zb.x, zb.y, zb.z, zb.w};
#pragma unroll
        for (int u = 0; u < 8; ++u) o0[u] += f0 * zv[u], o1[u] += f1 * zv[u];
      }
      if (tr && tid == 0 && b0 == 0) tr[26] = gtimer();  // first batch's outputs accumulated
      b0 += nb;
      if (b0 < cn) named_sync(1, NCT);  // the slots are rewritten by the next batch
    }
    const int nct = min(CT, (p.M - 1 - bid) / nsm + 1);
    static_assert(CT == 2, "two output accumulators");
#pragma unroll
    for (int j = 0; j < CT; ++j) {
      if (j >= nct) break;
      const float* o = j ? o1 : o0;
      uint4 res;
      res.x = pack_bf16(o[0], o[1]);
      res.y = pack_bf16(o[2], o[3]);
      res.z = pack_bf16(o[4], o[5]);
      res.w = pack_bf16(o[6], o[7]);
      *reinterpret_cast<uint4*>(p.out + (size_t)(bid + j * nsm) * H + c0) = res;
    }
  }
  if (tr && tid == 0) tr[4] = gtimer();
  // ==== end moe_fixed: grid barrier and combine ====
#else
  __threadfence();  // every warp's global stores must be visible to all SMs after the grid barrier
  named_sync(1, NCT);
  if (tr && tid == 0) tr[25] = gtimer();  // arriving at the grid barrier
  // ---- grid barrier ----
  if (tid == 0) {
    __threadfence();
    atomicAdd(p.cnt + C_BAR, 1);
    spin_ge(p.cnt + C_BAR, nsm);
  }
  named_sync(1, NCT);
  if (tr && tid == 0) tr[3] = gtimer();
  // ---- combine: out[t] = sum_k g * y * (1 + w) * rsqrt(mean((y (1 + w))^2) + eps) ----
  {
    const int total = p.M * (H / 8);
    // Per pass: one warp per (token, route) finds the route's ybuf row and its factor topk_weight * rsqrt(...);
    // then each thread writes 8 outputs from those.
    float* rp = reinterpret_cast<float*>(&sm.ring[0][0]);      // [tokens of this pass][8] factors
    int* ri = reinterpret_cast<int*>(&sm.ring[0][0] + 1024);   // [tokens of this pass][8] ybuf rows (-1: not local)
    const int per = (total + nsm - 1) / nsm, blo = bid * per, bhi = min(total, blo + per);
    for (int base = blo; base < bhi; base += NCT) {
      const int t0 = base / (H / 8), t1 = min(p.M - 1, (min(bhi, base + NCT) - 1) / (H / 8));
      for (int pr = warp; pr < (t1 - t0 + 1) * 8; pr += NCW) {
        const int t = t0 + pr / 8, k = pr % 8;
        const int e = p.ids[t * 8 + k] - p.ls;
        float f = 0.f;
        int row = -1;
        if ((unsigned)e < NL) {
          int v, slot;
          route_slot(pl, t, e, v, slot);
          row = v * VS + slot;
          const float4* sp = reinterpret_cast<const float4*>(p.ssbuf + (size_t)row * NSS);
          float sacc = 0.f;
#pragma unroll
          for (int m = 0; m < NSS / 128; ++m) {
            const float4 a = __ldcg(sp + lane + 32 * m);
            sacc += (a.x + a.y) + (a.z + a.w);
          }
          sacc = warp_sum(sacc);
          f = p.wts[t * 8 + k] * rsqrtf(sacc * (1.0f / H) + EPS);
        }
        if (lane == 0) rp[pr] = f, ri[pr] = row;
      }
      named_sync(1, NCT);
      if (tr && tid == 0 && !tr[26]) tr[26] = gtimer();  // first pass's factors done
      const int idx = base + tid;
      if (idx < bhi) {
        const int t = idx / (H / 8), q = idx % (H / 8);
        float o[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) o[u] = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int row = ri[(t - t0) * 8 + k];
          if (row < 0) continue;
          const float f = rp[(t - t0) * 8 + k];
          const float* y = p.ybuf + (size_t)row * H + 8 * q;
          const float4 y0 = ldcg4(y), y1 = ldcg4(y + 4);
          o[0] += f * y0.x, o[1] += f * y0.y, o[2] += f * y0.z, o[3] += f * y0.w;
          o[4] += f * y1.x, o[5] += f * y1.y, o[6] += f * y1.z, o[7] += f * y1.w;
        }
        const float4 w0 = *reinterpret_cast<const float4*>(p.w1 + 8 * q);
        const float4 w1 = *reinterpret_cast<const float4*>(p.w1 + 8 * q + 4);
        uint4 res;
        res.x = pack_bf16(o[0] * w0.x, o[1] * w0.y);
        res.y = pack_bf16(o[2] * w0.z, o[3] * w0.w);
        res.z = pack_bf16(o[4] * w1.x, o[5] * w1.y);
        res.w = pack_bf16(o[6] * w1.z, o[7] * w1.w);
        *reinterpret_cast<uint4*>(p.out + (size_t)t * H + 8 * q) = res;
      }
      named_sync(1, NCT);
    }
  }
  for (int i = bid * NCT + tid; i < C_BAR; i += nsm * NCT) p.cnt[i] = 0;
  named_sync(1, NCT);
  if (tr && tid == 0) tr[4] = gtimer();
  if (tid == 0) {
    __threadfence();
    const int old = atomicAdd(p.cnt + C_FIN, 1);
    if (old == nsm - 1) {
      p.cnt[C_BAR] = 0;
      p.cnt[C_NEXT] = 0;
      p.cnt[C_FIN] = 0;
    }
  }
#endif
}

}  // namespace mWs

void moeW_forward_small(torch::Tensor x, torch::Tensor ids, torch::Tensor wts, torch::Tensor out, torch::Tensor wpack,
                  torch::Tensor gs, torch::Tensor w1, torch::Tensor ximg, torch::Tensor actimg, torch::Tensor ybuf,
                  torch::Tensor ssbuf, torch::Tensor counters, torch::Tensor trace, int64_t local_start, int64_t nsm) {
  mWs::Params p;
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.ids = ids.data_ptr<int>();
  p.wts = wts.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.wpack = wpack.data_ptr<uint8_t>();
  p.gs = gs.data_ptr<float>();
  p.w1 = w1.data_ptr<float>();
  p.ximg = ximg.data_ptr<uint8_t>();
  p.actimg = actimg.data_ptr<uint8_t>();
  p.ybuf = ybuf.data_ptr<float>();
  p.ssbuf = p.ypart = ssbuf.data_ptr<float>();
  p.cnt = counters.data_ptr<int>();
  p.trace = trace.numel() ? reinterpret_cast<unsigned long long*>(trace.data_ptr()) : nullptr;
  p.M = x.size(0);
  p.ls = local_start;
  p.nsm = nsm;
  TORCH_CHECK(!MOE_WF_F || ssbuf.numel() >= (int64_t)mWs::FMAX * mWs::NP * mWs::VS * 256, "kernel W: ypart too small");
  TORCH_CHECK(ximg.numel() >= (int64_t)mWs::MAXVE * 16 * mWs::IMG2 && actimg.numel() >= (int64_t)mWs::MAXVE * 16 * mWs::IMG2 &&
                  ybuf.numel() >= (int64_t)mWs::MAXVE * mWs::VS * mWs::H,
              "kernel W: image or y buffers too small");
  TORCH_CHECK(p.M > 0 && p.M <= mWs::MAXM && mWs::CT * nsm >= p.M, "kernel W: 1 <= M <= 256 and M <= 2 * nsm");
  auto stream = at::cuda::getCurrentCUDAStream();
  static bool attr = false;
  const int smem = sizeof(mWs::Smem);
  if (!attr) {
    cudaFuncSetAttribute(mWs::moeW_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    attr = true;
  }
  mWs::moeW_kernel<<<nsm, mWs::NTHREADS, smem, stream>>>(p);
}
// d1x: the one-token (M = 1) routed-expert kernel, an alternative to moe_decode's fk1/d1e.
// One persistent CTA per SM. Weights: moe_decode's small-M layout (16-row x 4096-K tiles of 36 KB, w13 tiles hold
// gate rows 8t..8t+7 then the matching up rows), consumed by d1e's tile loop split over 16 warps (fk_half: bf16
// mma.sync, the token / act row in shared memory as every B column).
// What differs from d1e:
//  - every tile is a work item taken in one global order (w13 tiles of slots 0..E-1, then w2 row tiles of slots
//    0..E-1): CTA c's first NW items are c + jG, the rest come from a claim counter, so the CTAs that stream faster
//    take more items and all finish within about a tile; each w2 item's 16 y values and its sum of squares go out
//    as tagged words (the norm's sums then add the same 256 values in the same order whichever CTA computed them:
//    identical outputs on identical inputs), and CTA c writes output row tiles c and c + G;
//  - cross-CTA data are 64-bit words {value, launch epoch} written with st.relaxed.gpu.u64 and read only with
//    ld.relaxed.gpu.u64 (single-copy atomic: a word is wholly one write); readers re-read until the epoch matches.
//    The only other cross-CTA access is the item counter (atom.relaxed.gpu.add). No gpu-scope release or acquire
//    anywhere. Two act warps poll each slot's act words ahead of the consumers and build the bf16 act row in shared
//    memory;
//  - the per-tile cross-warp reduction is one float per row and warp (64 B per warp), summed by one epilogue warp;
//    the consumers' one per-tile barrier (tdone) tells both the producer and the epilogue, and the producer refills
//    a ring slot once the epilogue has also summed its partials (rempty).
// Warps 0-15 consume (warp w: K in [256w, 256w + 256), half of d1e's per-warp slice: four consumer warps per
// scheduler instead of two), warp 16 streams tiles, warp 17 sums tiles and writes outputs, warps 18-19 build the act
// rows.
#ifndef D1X_TRACE
#define D1X_TRACE 0
#endif
#ifndef D1X_DEBUG
#define D1X_DEBUG 0
#endif

namespace d1x {
namespace {
typedef __nv_bfloat16 bf16;
typedef __nv_bfloat162 bf162;

constexpr int kTile = 36864, kCodes = 32768;
constexpr int kCW = 16, kCThreads = kCW * 32;
constexpr int kAW = 2;       // act warps
constexpr int kThreads = kCThreads + 64 + kAW * 32;
#ifndef D1X_ROWS
#define D1X_ROWS 4
#endif
constexpr int kRows = D1X_ROWS;  // act rows in shared memory (slots v and v + kRows share one)
constexpr int kMaxE = 8;
constexpr int kMaxG = 160;
constexpr int kXs = 8192;    // one bf16 row of 4096
constexpr float kEps = 1e-8f;
constexpr int kActWords = kMaxE * 2048, kSsqWords = kMaxE * 256, kYWords = kMaxE * 4096, kPresWords = kMaxG;
// state words: act pairs, per-item sums of squares, y values, per-CTA presence, 2 claim counters (by epoch parity),
// epoch
constexpr int kCntWord = kActWords + kSsqWords + kYWords + kPresWords, kEpochWord = kCntWord + 2;
constexpr int kBufWords = kEpochWord + 8;

struct Params {
  const bf16* x;           // [4096]
  const int* ids;          // [8]
  const float* wts;        // [8]
  const uint8_t* w13;      // [32][512][kTile]
  const uint8_t* w2;       // [32][256][kTile]
  const float* gs13;       // [32] global scale * 2^22
  const float* gs2;        // [32]
  const float* w1;         // [4096] 1 + post_norm_w
  bf16* out;               // [4096]
  unsigned long long* act; // [kMaxE][2048] {bf16 pair, epoch}                        all three live in one state tensor
  unsigned long long* ssq; // [kMaxE][256] {f32 sum of squares of w2 item (v, t), epoch}  all in one state tensor
  unsigned long long* y;   // [kMaxE][4096] {f32 y (w2 output before the norm), epoch}  (kBufWords int64), so any
  unsigned long long* pres; // [kMaxG] {0, epoch}: CTA c has read this launch's epoch
  unsigned* cnt;           // [2] w2 item counters, used by launches of epoch parity 0 / 1   copy of the state
  int* epoch;              // launch tag: never 0 (the tensor starts zeroed)                 copies them together
  unsigned long long* trace;
  int local_start, G;
  uint32_t c7;
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(uint64_t* b, uint32_t c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(b)), "r"(c) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t n) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ bool mbar_try(uint64_t* b, uint32_t par) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}"
               : "=r"(ok) : "r"(smem_u32(b)), "r"(par) : "memory");
  return ok != 0;
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t n, uint64_t* bar, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::"r"(
          smem_u32(dst)), "l"(src), "r"(n), "r"(smem_u32(bar)), "l"(pol) : "memory");
}
__device__ __forceinline__ uint64_t policy_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ unsigned long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ int ld_relaxed(const int* p) {
  int v;
  asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_relaxed(int* p, int v) {
  asm volatile("st.relaxed.gpu.global.b32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void st_tag(unsigned long long* p, uint32_t lo, uint32_t tag) {
  const unsigned long long v = (static_cast<unsigned long long>(tag) << 32) | lo;
  asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ void ld_tag2(const unsigned long long* p, unsigned long long& a, unsigned long long& b) {
  asm volatile("ld.relaxed.gpu.global.v2.u64 {%0, %1}, [%2];" : "=l"(a), "=l"(b) : "l"(p) : "memory");
}
__device__ __forceinline__ unsigned long long ld_tag(const unsigned long long* p) {
  unsigned long long a;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(a) : "l"(p) : "memory");
  return a;
}
__device__ __forceinline__ float rbf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float silu(float x) { return x / (1.0f + __expf(-x)); }

#define XTR(i, v) do { if (D1X_TRACE && p.trace) p.trace[blockIdx.x * 32 + (i)] = (v); } while (0)

// Debug builds: a spin that lasts over 2 s records (site, item) for this warp in host-visible memory and traps.
__device__ __forceinline__ void dbg_spin(const Params& p, int site, int k, unsigned& n, unsigned long long& t0) {
  if (!D1X_DEBUG) return;
  if ((++n & 0x3FF) == 0) {
    const unsigned long long t = gtime();
    if (t0 == 0) {
      t0 = t;
    } else if (t - t0 > 2000000000ull) {
      if (p.trace) {
        volatile unsigned long long* d = p.trace + blockIdx.x * 32 + (threadIdx.x >> 5);
        *d = (1ull << 63) | (static_cast<unsigned long long>(site) << 32) | static_cast<unsigned>(k);
        __threadfence_system();
      }
      __trap();
    }
  }
}
#define DWAIT(bar, par, site, k)                              \
  do {                                                        \
    unsigned dn_ = 0;                                         \
    unsigned long long dt_ = 0;                               \
    while (!mbar_try((bar), (par))) dbg_spin(p, (site), (k), dn_, dt_); \
  } while (0)

// ---- the tile loop: ldmatrix of the token / act row, E2M1 codes placed into BF16 bits, scale pairs, mma.sync
__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t hmul2_lo(uint32_t a, uint32_t s) {
  bf162 r = __hmul2(*reinterpret_cast<bf162*>(&a), __low2bfloat162(*reinterpret_cast<bf162*>(&s)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t hmul2_hi(uint32_t a, uint32_t s) {
  bf162 r = __hmul2(*reinterpret_cast<bf162*>(&a), __high2bfloat162(*reinterpret_cast<bf162*>(&s)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ void e2m1_expand(uint32_t q, uint32_t (&a)[4]) {
  constexpr uint32_t M = 0x81C081C0u;
  a[0] = q & M;
  a[1] = (q << 4) & M;
  a[2] = __funnelshift_l(q, q, 10) & M;
  a[3] = ((q << 6) & 0x80C080C0u) | ((q >> 2) & 0x01000100u);
}
// q groups [Q0, Q0 + 4) of a 512-K slice (d1e's per-warp slice; its scale words and step parity): codes / scl / xb
// point at the slice
template <int Q0>
__device__ __forceinline__ void fk_half(const uint8_t* codes, const uint8_t* scl, const uint8_t* xb, float (&acc)[2][4],
                                        uint32_t c7) {
  uint4 sw[2];
#pragma unroll
  for (int k = 0; k < 2; ++k) sw[k] = *reinterpret_cast<const uint4*>(scl + 16 * (Q0 / 2 + k));
#pragma unroll
  for (int qq = 0; qq < 4; ++qq) {
    const int q = Q0 + qq;
    const uint4 cw = *reinterpret_cast<const uint4*>(codes + q * 512);
#pragma unroll
    for (int jj = 0; jj < 4; jj += 2) {
      uint32_t b[4];
      ldmatrix_x4(b, xb + (q * 4 + jj) * 32);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int stl = qq * 4 + jj + h;
        const uint32_t word = (jj + h == 0) ? cw.x : (jj + h == 1) ? cw.y : (jj + h == 2) ? cw.z : cw.w;
        const int jw = stl >> 1;
        const uint4 sv = sw[jw >> 2];
        const uint32_t sword = (jw & 3) == 0 ? sv.x : (jw & 3) == 1 ? sv.y : (jw & 3) == 2 ? sv.z : sv.w;
        const uint32_t ssrc = (stl & 1) ? __byte_perm(sword, sword, 0x0321) : sword;
        const uint32_t sp = (ssrc & 0x0FF00FF0u) | c7;
        uint32_t a[4];
        e2m1_expand(word, a);
        a[0] = hmul2_lo(a[0], sp);
        a[1] = hmul2_hi(a[1], sp);
        a[2] = hmul2_lo(a[2], sp);
        a[3] = hmul2_hi(a[3], sp);
        mma_bf16(acc[h], a, b[2 * h], b[2 * h + 1]);
      }
    }
  }
}

// ---- plan: this CTA's w13 share (identical in every warp); the w2 items come from the claim counter
struct Plan {
  int E;                       // active local experts (slots 0..E-1, in expert order)
  int ex[kMaxE];               // local expert of each slot
  float wt[kMaxE];             // its routing weight
  int epoch;
};

struct Shared {
  uint64_t wfull[8];            // ring slot s holds its tile (or the end marker)
  uint64_t tdone[8];            // the consumers are done with ring slot s: data read, partials stored
  uint64_t rempty[8];           // the epilogue has summed ring slot s's partials
  uint64_t planbar;
  uint64_t w1bar;               // (1 + post_norm_w) has landed in shared memory (one bulk copy)
  uint64_t tailbar;             // the epilogue has finished every item of this CTA: the tail gather may start
  uint64_t gath;                // the 4 gatherers have written rstd for their slots
  uint64_t rowfull[kRows], rowempty[kRows];  // act rows: built by the act warps, released by the consumers
  int4 info[8];                 // ring slot s: {slot v, tile t, is w13, end}; written by the producer before the copy
  int eprog;                    // tiles the epilogue warp has finished (a hint for the act warps' timing)
  int gov[kMaxE];               // act warps may start slot v once eprog >= gov[v] (set by the producer)
  Plan plan;
  float red[8][kCW][16];       // per ring slot: each consumer warp's 16 row partials of the slot's tile
  float rstd[kMaxE];
};

__device__ __forceinline__ unsigned atom_add(unsigned* p, unsigned v) {
  unsigned r;
  asm volatile("atom.relaxed.gpu.global.add.u32 %0, [%1], %2;" : "=r"(r) : "l"(p), "r"(v) : "memory");
  return r;
}
__device__ __forceinline__ void st_relaxed_u32(unsigned* p, unsigned v) {
  asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

// Tail gather by one warp: rstd of slots g, g + 4 (< E) from the 256 tagged per-item sums of squares each (lane l:
// items l + 32 j, summed in j order, then a fixed xor tree: the same sum whichever CTAs computed the items). With
// pres (CTA 0's producer only), also every CTA's presence word. Then one arrive on gath.
__device__ __forceinline__ void gather(const Params& p, float* rstd, uint64_t* gath, int g, int E, uint32_t tag,
                                       bool pres, int G) {
  const int lane = threadIdx.x & 31;
  for (int v = g; v < E; v += 4) {
    unsigned long long w[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) w[j] = ld_tag(p.ssq + v * 256 + 32 * j + lane);
    unsigned dn = 0;
    unsigned long long dt = 0;
    while (true) {
      bool late = false;
#pragma unroll
      for (int j = 0; j < 8; ++j)
        if (static_cast<uint32_t>(w[j] >> 32) != tag) {
          w[j] = ld_tag(p.ssq + v * 256 + 32 * j + lane);
          late = true;
        }
      if (!__any_sync(0xffffffffu, late)) break;
      dbg_spin(p, 8, v, dn, dt);
    }
    float tot = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) tot += __uint_as_float(static_cast<uint32_t>(w[j]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
    if (lane == 0) rstd[v] = rsqrtf(tot * (1.0f / 4096) + kEps);
  }
  if (pres) {  // every CTA has read the epoch: CTA 0 may advance it
    unsigned long long w[5];
#pragma unroll
    for (int j = 0; j < 5; ++j)
      w[j] = 32 * j + lane < G ? ld_tag(p.pres + 32 * j + lane) : (static_cast<unsigned long long>(tag) << 32);
    unsigned dn = 0;
    unsigned long long dt = 0;
    while (true) {
      bool late = false;
#pragma unroll
      for (int j = 0; j < 5; ++j)
        if (static_cast<uint32_t>(w[j] >> 32) != tag) {
          w[j] = ld_tag(p.pres + 32 * j + lane);
          late = true;
        }
      if (!__any_sync(0xffffffffu, late)) break;
      dbg_spin(p, 17, 0, dn, dt);
    }
  }
  __syncwarp();
  if (lane == 0) mbar_arrive(gath);  // release: rstd (lane 0's stores)
}

template <int NW>
__global__ void __launch_bounds__(kThreads, 1) x1_kernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* ring = smem;
  uint8_t* xs = smem + NW * kTile;            // token row (w13), bf16 [4096]
  uint8_t* xa = xs + kXs;                     // [kRows] act rows (w2), bf16 [4096] each
  float* w1s = reinterpret_cast<float*>(xa + kRows * kXs);  // [4096] 1 + post_norm_w
  Shared& sh = *reinterpret_cast<Shared*>(w1s + 4096);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, c = blockIdx.x, G = p.G;
  if (D1X_TRACE && tid == 0) XTR(0, gtime());
  // Every input load goes out first (one cold trip); the barriers are initialized meanwhile.
  int id = -1, ep = 0;
  float wv = 0.f;
  uint4 xa0 = make_uint4(0u, 0u, 0u, 0u);
  if (warp == kCW) {
    id = lane < 8 ? __ldcg(p.ids + lane) : -1;  // ld.global.cg, never .nc: the router's outputs (PDL-safe)
    wv = lane < 8 ? __ldcg(p.wts + lane) : 0.f;
    ep = lane == 0 ? ld_relaxed(p.epoch) : 0;
    if (lane == 0) {
      for (int i = 0; i < NW; ++i) mbar_init(&sh.wfull[i], 1), mbar_init(&sh.tdone[i], kCW), mbar_init(&sh.rempty[i], 1);
      mbar_init(&sh.planbar, 1);
      mbar_init(&sh.w1bar, 1);
      mbar_init(&sh.tailbar, 1);
      mbar_init(&sh.gath, 4);
      for (int i = 0; i < kRows; ++i) mbar_init(&sh.rowfull[i], kAW), mbar_init(&sh.rowempty[i], kCW);
      sh.eprog = 0;
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
  } else if (warp < kCW) {
    xa0 = __ldcg(reinterpret_cast<const uint4*>(p.x) + warp * 32 + lane);
  }
  __syncthreads();

  if (warp == kCW) {
    // ---- producer: plan, then the items: c + jG for j < NW, then claimed ones, until they pass E x 768
    const int e = id - p.local_start;
    const bool loc = lane < 8 && static_cast<unsigned>(e) < 32u;
    const unsigned act = __reduce_or_sync(0xffffffffu, loc ? 1u << e : 0u);
    if (D1X_TRACE && lane == 0) XTR(22, gtime() + (act & 0u));  // ids in hand
    Plan& pl = sh.plan;
    const int E = __popc(act);
    if (loc) {
      const int v = __popc(act & ((1u << e) - 1u));
      pl.ex[v] = e;
      pl.wt[v] = wv;
    }
    const uint64_t pol = policy_evict_first();
    const unsigned total = static_cast<unsigned>(E) * 768u, n13 = static_cast<unsigned>(E) * 512u;
    if (lane == 0 && E > 0) {  // item c (w13 tile c of slot 0) goes out before the rest of the plan
      sh.info[0] = make_int4(0, c, 1, 0);
      mbar_expect_tx(&sh.wfull[0], kTile);
      bulk_g2s(ring, p.w13 + (static_cast<size_t>(__ffs(act) - 1) * 512 + c) * kTile, kTile, &sh.wfull[0], pol);
      if (D1X_TRACE) XTR(2, gtime());
    }
    unsigned* cnt = p.cnt + (ep & 1);
    unsigned nxt = 0;
    if (lane == 0 && E > 0) nxt = atom_add(cnt, 1u);  // item NW's claim goes out at once (its trip overlaps tiles 0..NW-1)
    if (lane == 0) {
      pl.E = E;
      pl.epoch = ep;
      // the counter of the next launch (other parity) starts at zero; this launch's was zeroed by the previous one
      if (c == 0) st_relaxed_u32(p.cnt + ((ep & 1) ^ 1), 0u);
    }
    if (lane < kMaxE) sh.gov[lane] = 0x7fffffff;
    if (lane == 0) st_tag(p.pres + c, 0u, static_cast<uint32_t>(ep));  // this CTA has read the epoch
    __syncwarp();
    if (lane == 0) {
      mbar_arrive(&sh.planbar);  // release: the plan's writes are visible to waiters
      // all of (1 + post_norm_w), for the epilogue's w2 items (any rows)
      mbar_expect_tx(&sh.w1bar, 16384);
      bulk_g2s(w1s, p.w1, 16384, &sh.w1bar, pol);
    }
    if (D1X_TRACE && lane == 0) XTR(1, gtime());
    int gv = 0;  // slots whose act-warp start (gov) is set
    for (int k = (E > 0 ? 1 : 0);; ++k) {
      const int s = k % NW;
      if (k >= NW) {  // the consumers are done with the slot and the epilogue has summed its partials
        DWAIT(&sh.tdone[s], ((k / NW) - 1) & 1, 1, k);
        DWAIT(&sh.rempty[s], ((k / NW) - 1) & 1, 13, k);
      }
      unsigned item;
      if (k < NW) {
        item = static_cast<unsigned>(c + k * G);
      } else {
        item = static_cast<unsigned>(NW * G) + __shfl_sync(0xffffffffu, nxt, 0);
        if (lane == 0 && item < total) nxt = atom_add(cnt, 1u);  // the next claim flies while this tile streams
      }
      // act warps may start slot v once the epilogue has passed every item before this CTA's first item beyond slot
      // v's w13 range (one more if that item is itself a w13 tile, which needs no act row)
      while (gv < E && item >= static_cast<unsigned>(gv + 1) * 512u) {
        if (lane == 0) *reinterpret_cast<volatile int*>(&sh.gov[gv]) = k + (item < n13 ? 1 : 0);
        ++gv;
      }
      if (item >= total) {  // no work left: the end marker (no bytes)
        if (lane == 0) {
          for (int v = gv; v < E; ++v) *reinterpret_cast<volatile int*>(&sh.gov[v]) = k;
          sh.info[s] = make_int4(0, 0, 0, 1);
          mbar_arrive(&sh.wfull[s]);
          if (D1X_TRACE) XTR(25, gtime());
        }
        break;
      }
      if (lane == 0) {
        const bool w13 = item < n13;
        const int v = w13 ? static_cast<int>(item >> 9) : static_cast<int>((item - n13) >> 8);
        const int t = w13 ? static_cast<int>(item & 511u) : static_cast<int>((item - n13) & 255u);
        sh.info[s] = make_int4(v, t, w13 ? 1 : 0, 0);
        const uint8_t* src = w13 ? p.w13 + (static_cast<size_t>(pl.ex[v]) * 512 + t) * kTile
                                 : p.w2 + (static_cast<size_t>(pl.ex[v]) * 256 + t) * kTile;
        mbar_expect_tx(&sh.wfull[s], kTile);
        bulk_g2s(ring + s * kTile, src, kTile, &sh.wfull[s], pol);
      }
      __syncwarp();
    }
    DWAIT(&sh.tailbar, 0, 18, 0);
    gather(p, sh.rstd, &sh.gath, 0, E, static_cast<uint32_t>(pl.epoch), c == 0, G);  // pl.epoch: every lane's
    return;
  }

  if (warp < kCW) {
    // ---- consumers: this warp's 256-K quarter of every tile, until the end marker
    reinterpret_cast<uint4*>(xs)[warp * 32 + lane] = xa0;  // token row: 512 B per warp
    __syncwarp();
    if (D1X_TRACE && tid == 0) XTR(23, gtime() + (xa0.x & 0u));  // token row in hand
    DWAIT(&sh.planbar, 0, 2, 0);
    const Plan& pl = sh.plan;
    const int E = pl.E;
    const uint32_t c7 = p.c7;
    const int sl = warp >> 1, hh = warp & 1;  // d1e slice sl, its q groups [4 hh, 4 hh + 4)
    const int code_off = sl * 4096 + lane * 16;
    const int scl_off = kCodes + sl * 512 + (lane >> 2) * 64;
    int cur_v = -1, nrel = 0;  // slot of the row in use; rows of slots < nrel released
    const uint8_t* xb = xs + sl * 1024 + (lane >> 3) * 16;
    if (D1X_TRACE && tid == 0) XTR(12, gtime());
    int k = 0;
    for (;; ++k) {
      const int s = k % NW;
      DWAIT(&sh.wfull[s], (k / NW) & 1, 4, k);
      const int4 inf = sh.info[s];
      if (D1X_TRACE && tid == 0 && k == 0) XTR(3, gtime());
      if (inf.w) {  // end: hand the marker on to the epilogue, release every remaining row
        __syncwarp();
        if (lane == 0) {
          mbar_arrive(&sh.tdone[s]);
          for (int v = nrel; v < E; ++v) mbar_arrive(&sh.rowempty[v % kRows]);
        }
        break;
      }
      const int v = inf.x;
      if (!inf.z && v != cur_v) {  // a w2 item of a later slot: release the rows of the slots before it
        if (lane == 0)
          for (int q = nrel; q < v; ++q) mbar_arrive(&sh.rowempty[q % kRows]);
        nrel = v;
        cur_v = v;
        if (D1X_TRACE && tid == 0 && v == E - 1) XTR(20, gtime());
        DWAIT(&sh.rowfull[v % kRows], (v / kRows) & 1, 3, k);
        if (D1X_TRACE && tid == 0 && v == E - 1) XTR(21, gtime());
        xb = xa + (v % kRows) * kXs + sl * 1024 + (lane >> 3) * 16;
        if (D1X_TRACE && tid == 0 && v == 0) XTR(5, gtime());
      }
      float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
      const uint8_t* wt = ring + s * kTile;
      if (hh) fk_half<4>(wt + code_off, wt + scl_off, xb, acc, c7);
      else fk_half<0>(wt + code_off, wt + scl_off, xb, acc, c7);
      // One barrier per tile: the partials go to the ring slot's reduction buffer (free: the producer issued this
      // tile only after the epilogue had summed the slot's previous partials), then one arrive tells the producer
      // that the slot's data is consumed (the stores used every MMA result, so every ldmatrix of the tile and of the
      // row has returned) and the epilogue that the partials are in.
      if ((lane & 3) == 0) {  // rows g and g + 8 (every B column holds the token)
        sh.red[s][warp][lane >> 2] = acc[0][0] + acc[1][0];
        sh.red[s][warp][(lane >> 2) + 8] = acc[0][2] + acc[1][2];
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(&sh.tdone[s]);
    }
    if (D1X_TRACE && tid == 0) { XTR(6, gtime()); XTR(11, k); }
    return;
  }

  if (warp >= kCW + 2) {
    // ---- act warps: each slot's act row, from its 2048 tagged words read with ld.relaxed (act warp h: words
    // [1024h, 1024h + 1024), 16 x 16 B per lane in flight), each pass re-reading the words still short of this
    // launch's tag; then the bf16 row (8 KB) for the consumers
    const int h = warp - (kCW + 2);
    DWAIT(&sh.planbar, 0, 9, 0);
    const Plan& pl = sh.plan;
    const int E = pl.E;
    const uint32_t tag = static_cast<uint32_t>(pl.epoch);
    for (int v = 0; v < E; ++v) {
      const int b = v % kRows;
      if (v >= kRows) DWAIT(&sh.rowempty[b], ((v / kRows) - 1) & 1, 10, v);
      // start once the global item order has passed slot v's w13 tiles (they are all claimed and in progress); the
      // producer turns that into a tile count of this CTA's epilogue that needs no act row (gov)
      unsigned dn = 0;
      unsigned long long dt = 0;
      while (*reinterpret_cast<volatile int*>(&sh.eprog) < *reinterpret_cast<volatile int*>(&sh.gov[v])) {
        __nanosleep(200);
        dbg_spin(p, 9, v, dn, dt);
      }
      if (D1X_TRACE && lane == 0 && h == 0 && v == E - 1) XTR(19, gtime());
      const unsigned long long* src = p.act + static_cast<size_t>(v) * 2048 + h * 1024 + lane * 2;
      unsigned long long w[32];
#pragma unroll
      for (int j = 0; j < 16; ++j) ld_tag2(src + 64 * j, w[2 * j], w[2 * j + 1]);
      while (true) {
        bool late = false;
#pragma unroll
        for (int j = 0; j < 16; ++j)
          if (static_cast<uint32_t>(w[2 * j] >> 32) != tag || static_cast<uint32_t>(w[2 * j + 1] >> 32) != tag) {
            ld_tag2(src + 64 * j, w[2 * j], w[2 * j + 1]);
            late = true;
          }
        if (!__any_sync(0xffffffffu, late)) break;
        dbg_spin(p, 12, v, dn, dt);
      }
      uint2* row = reinterpret_cast<uint2*>(xa + b * kXs + h * 4096) + lane;
#pragma unroll
      for (int j = 0; j < 16; ++j)
        row[32 * j] = make_uint2(static_cast<uint32_t>(w[2 * j]), static_cast<uint32_t>(w[2 * j + 1]));
      __syncwarp();
      if (lane == 0) mbar_arrive(&sh.rowfull[b]);  // release: every lane's row stores (ordered by the syncwarp)
      if (D1X_TRACE && lane == 0 && h == 0 && v == E - 1) XTR(4, gtime());
      if (D1X_TRACE && lane == 0 && h == 0 && v == 0) XTR(18, gtime());
    }
    DWAIT(&sh.tailbar, 0, 18, 0);
    gather(p, sh.rstd, &sh.gath, 1 + h, E, tag, false, G);
    return;
  }

  // ---- epilogue warp: per tile sums; act pairs (tagged) for w13 tiles, y values (tagged) and sums of squares for
  // w2 items; then the tail
  DWAIT(&sh.planbar, 0, 6, 0);
  const Plan& pl = sh.plan;
  const int E = pl.E;
  const uint32_t tag = static_cast<uint32_t>(pl.epoch);
  const float gs13 = lane < E ? __ldg(p.gs13 + pl.ex[lane]) : 0.f;
  const float gs2 = lane < E ? __ldg(p.gs2 + pl.ex[lane]) : 0.f;
  __syncwarp();
  bool w1in = false;
  for (int k = 0;; ++k) {
    const int r = k % NW;
    DWAIT(&sh.tdone[r], (k / NW) & 1, 7, k);
    const int4 inf = sh.info[r];
    if (inf.w) break;
    const int v = inf.x, t = inf.y;
    float s = 0.f;
    if (lane < 16) {
#pragma unroll
      for (int w = 0; w < kCW; ++w) s += sh.red[r][w][lane];
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(&sh.rempty[r]);
    if (inf.z) {  // rows 0-7 gate, 8-15 up of act elements 8t .. 8t + 7
      const float gsv = __shfl_sync(0xffffffffu, gs13, v);
      const float up = __shfl_down_sync(0xffffffffu, s, 8);
      const float a = lane < 8 ? silu(rbf(s * gsv)) * rbf(up * gsv) : 0.f;
      const float a1 = __shfl_down_sync(0xffffffffu, a, 1);
      if (lane < 8 && (lane & 1) == 0) {
        bf162 pr = __floats2bfloat162_rn(a, a1);
        st_tag(p.act + static_cast<size_t>(v) * 2048 + t * 4 + (lane >> 1), *reinterpret_cast<uint32_t*>(&pr), tag);
      }
    } else {  // y rows 16t .. 16t + 15 of slot v
      if (!w1in) {
        DWAIT(&sh.w1bar, 0, 16, k);
        w1in = true;
      }
      const float gsv = __shfl_sync(0xffffffffu, gs2, v);
      const float y = rbf(s * gsv);
      float q = 0.f;
      if (lane < 16) {
        st_tag(p.y + static_cast<size_t>(v) * 4096 + t * 16 + lane, __float_as_uint(y), tag);
        const float yw = y * w1s[t * 16 + lane];
        q = yw * yw;
      }
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
      if (lane == 0) st_tag(p.ssq + v * 256 + t, __float_as_uint(q), tag);  // this item's 16 rows
    }
    if (lane == 0) *reinterpret_cast<volatile int*>(&sh.eprog) = k + 1;
  }
  __syncwarp();
  if (D1X_TRACE && lane == 0) XTR(7, gtime());
  // tail: start the gather (producer, act warps and this warp: slots g mod 4 each); meanwhile the y values of this
  // CTA's output rows (row tiles c and c + G: lane l < 16 n2 has row (c + (l >> 4) G) 16 + (l & 15)) are in flight
  if (lane == 0) mbar_arrive(&sh.tailbar);
  if (D1X_TRACE && lane == 0) XTR(27, gtime());
  const int n2 = (256 - c + G - 1) / G;
  const int orow = (c + (lane >> 4) * G) * 16 + (lane & 15);
  const bool own = lane < 16 * n2;
  unsigned long long yw[kMaxE];
#pragma unroll
  for (int v = 0; v < kMaxE; ++v)
    yw[v] = (own && v < E) ? ld_tag(p.y + static_cast<size_t>(v) * 4096 + orow) : (static_cast<unsigned long long>(tag) << 32);
  gather(p, sh.rstd, &sh.gath, 3, E, tag, false, G);
  {
    unsigned dn = 0;
    unsigned long long dt = 0;
    while (true) {
      bool late = false;
#pragma unroll
      for (int v = 0; v < kMaxE; ++v)
        if (static_cast<uint32_t>(yw[v] >> 32) != tag) {
          yw[v] = ld_tag(p.y + static_cast<size_t>(v) * 4096 + orow);
          late = true;
        }
      if (!__any_sync(0xffffffffu, late)) break;
      dbg_spin(p, 15, 0, dn, dt);
    }
  }
  DWAIT(&sh.gath, 0, 19, 0);
  __syncwarp();
  if (D1X_TRACE && lane == 0) XTR(16, gtime());
  if (!w1in) DWAIT(&sh.w1bar, 0, 16, 0);
  if (own) {
    float o = 0.f;
#pragma unroll
    for (int v = 0; v < kMaxE; ++v)
      if (v < E) o += pl.wt[v] * sh.rstd[v] * __uint_as_float(static_cast<uint32_t>(yw[v]));
    p.out[orow] = __float2bfloat16_rn(o * w1s[orow]);
  }
  if (c == 0 && lane == 0) {
    // every CTA has read the epoch (CTA 0's producer saw every presence word before arriving on gath). The epoch
    // never takes 0, and its parity alternates from launch to launch (0xFFFFFFFF -> 2), which the claim counters
    // rely on.
    const unsigned nx = static_cast<unsigned>(pl.epoch) + 1u;
    st_relaxed(p.epoch, static_cast<int>(nx == 0u ? 2u : nx));
  }
  if (D1X_TRACE && lane == 0) XTR(17, gtime());
}

template <int NW>
void launch(const Params& p) {
  constexpr int bytes = NW * kTile + (1 + kRows) * kXs + 4096 * 4 + static_cast<int>(sizeof(Shared));
  static_assert(bytes <= 232448, "smem");
  static bool set = false;
  if (!set) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(x1_kernel<NW>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    set = true;
  }
  x1_kernel<NW><<<p.G, kThreads, bytes, at::cuda::getCurrentCUDAStream()>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace
}  // namespace d1x

void d1x_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor wts, torch::Tensor out, torch::Tensor w13,
                 torch::Tensor w2, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor w1, torch::Tensor buf,
                 torch::Tensor trace, int64_t local_start, int64_t G, int64_t nw) {
  using namespace d1x;
  TORCH_CHECK(x.size(0) == 1, "d1x is the one-token kernel");
  TORCH_CHECK(G >= 128 && G <= kMaxG, "grid");
  Params p;
  p.x = reinterpret_cast<const bf16*>(x.data_ptr());
  p.ids = ids.data_ptr<int>();
  p.wts = wts.data_ptr<float>();
  p.w13 = w13.data_ptr<uint8_t>();
  p.w2 = w2.data_ptr<uint8_t>();
  p.gs13 = gs13.data_ptr<float>();
  p.gs2 = gs2.data_ptr<float>();
  p.w1 = w1.data_ptr<float>();
  p.out = reinterpret_cast<bf16*>(out.data_ptr());
  TORCH_CHECK(buf.numel() >= kBufWords && buf.element_size() == 8, "d1x state buffer");
  unsigned long long* b = reinterpret_cast<unsigned long long*>(buf.data_ptr());
  p.act = b;
  p.ssq = b + kActWords;
  p.y = b + kActWords + kSsqWords;
  p.pres = b + kActWords + kSsqWords + kYWords;
  p.cnt = reinterpret_cast<unsigned*>(b + kCntWord);  // two 32-bit counters (one int64 word)
  p.epoch = reinterpret_cast<int*>(b + kEpochWord);
  p.trace = trace.numel() >= G * 32 ? reinterpret_cast<unsigned long long*>(trace.data_ptr()) : nullptr;
  p.local_start = static_cast<int>(local_start);
  p.G = static_cast<int>(G);
  p.c7 = 0x70007000u;
  if (nw == 3) launch<3>(p);
  else launch<4>(p);
}
"""

H = 4096
I = 4096
LOCAL = 32
A_MAX_M = 256             # tokens per launch (kernel A and kernel W)
A_MAX_VE = 32 + A_MAX_M
A_C_TOTAL = 17 * A_MAX_VE + 2
A_MAX_SEG = 2 * A_MAX_VE
A_USE_M = 32              # launches up to this many tokens use kernel A (VEs of <= 8 tokens), larger ones kernel W
W_MAX_VE = 32 + 256 * 8 // 32  # kernel W: virtual experts (of at most 64 tokens; 96 bounds both splits)
W_C_TOTAL = 17 * W_MAX_VE + 3
FK_MAX_M = 1              # calls this small use moe_decode's v27c small-M kernel (fk_kernel)
MD_SLOTS = 64             # its act / y / psq rows: at most 8 tokens x 8 routes
MD_PART = 2 * 160 * 2 * (2 * 8 * 4 * 256)
MD_C_TOTAL = 14400
D1X_NW = 4                # one-token kernel (d1x): weight ring slots
D1X_MAXE = 8
D1X_MAXG = 160
OUT_SLOTS = 8
OUT_MAX_M = 512
POST_NORM_EPS = 1e-8


@functools.cache
def _ext():
    protos = re.search(r"// CPP_BEGIN\n(.*?)// CPP_END", CUDA_SRC, re.S).group(1)
    protos = [line.strip()[3:] for line in protos.splitlines() if line.strip().startswith("// ")]
    names = [re.search(r"(\w+)\(", p).group(1) for p in protos]
    return load_inline(
        name=f"okc_moe3_{hashlib.sha1((CUDA_SRC + str(TRACE)).encode()).hexdigest()[:10]}", cpp_sources="\n".join(protos),
        cuda_sources=CUDA_SRC, functions=names,
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--expt-relaxed-constexpr"]
        + (["-DMOE_TRACE=1", "-DD1X_TRACE=1"] if TRACE else []),
        extra_cflags=["-O3"])


# Bit positions (m, e0, e1, sign) of fragment elements a0..a7 in a 32-bit word. Registers: a0a1 = w & M,
# a2a3 = (w << 4) & M, a4a5 = rotl(w, 10) & M, a6a7 = ((w << 6) & 0x80C080C0) | ((w >> 2) & 0x01000100), with
# M = 0x81C081C0 (sign at bf16 bit 15, e1 e0 m at bits 8..6 of each half).
_POS = ((6, 7, 8, 15), (22, 23, 24, 31), (2, 3, 4, 11), (18, 19, 20, 27),
        (28, 29, 30, 5), (12, 13, 14, 21), (0, 1, 10, 9), (16, 17, 26, 25))


def _place(c):
    """int64 [..., 8] E2M1 codes a0..a7 (A-fragment order) -> int32 words in the kernel's dequant bit layout."""
    w = torch.zeros(c.shape[:-1], dtype=torch.int64, device=c.device)
    for e, pos in enumerate(_POS):
        for b, p in enumerate(pos):
            w |= ((c[..., e] >> b) & 1) << p
    return torch.where(w >= 2**31, w - 2**32, w).to(torch.int32)


def _pack_rowtiles(w, sf, gate_up):
    """uint8 [N, 2048] codes + e4m3 [N, 256] scales -> uint8 [N/16, 36864] row-tile slabs (16 rows x 4096 K).

    With gate_up, row tile rt holds gate rows 8rt..8rt+7 then the matching up rows. Codes: [warp (16)][group of
    64 K (4)][lane][k16 step] words; warp w covers K in [256w, 256w+256), lane (r, c) rows r, r+8 at
    K = 256w + 64G + 16c + 4j + 0..3. Scales: [warp][lane][group][r, r+8] bytes."""
    n = w.shape[0]
    codes = torch.stack((w & 0xF, w >> 4), dim=-1).view(n, 4096)
    s8 = sf.view(torch.uint8)
    if gate_up:
        rt, h, r = torch.meshgrid(*(torch.arange(k, device=w.device) for k in (n // 16, 2, 8)), indexing="ij")
        perm = (8 * rt + r + h * (n // 2)).reshape(-1)
        codes, s8 = codes[perm], s8[perm]
    nrt = n // 16
    c = codes.view(nrt, 2, 8, 16, 4, 4, 4, 2, 2)                   # rt, h, r, w, G, c, j, dhi, dlo
    c = c.permute(0, 3, 4, 2, 5, 6, 7, 1, 8).contiguous()           # rt, w, G, r, c, j, dhi, h, dlo
    words = _place(c.view(-1, 8).to(torch.int64))
    cb = words.view(nrt, 8192).view(torch.uint8)
    s = s8.view(nrt, 2, 8, 16, 4, 4)                                # rt, h, r, w, G, c
    s = s.permute(0, 3, 2, 5, 4, 1).reshape(nrt, 4096)              # rt, w, r, c, G, h
    return torch.cat((cb, s), dim=-1)


_MD_POS = ((6, 7, 8, 15), (22, 23, 24, 31), (2, 3, 4, 11), (18, 19, 20, 27),
        (28, 29, 30, 5), (12, 13, 14, 21), (0, 1, 10, 9), (16, 17, 26, 25))


def _md_place_codes(c):
    """c: int64 [..., 8] E2M1 codes in fragment order E0..E7 -> int64 words (bit layout of e2m1_expand)."""
    w = torch.zeros(c.shape[:-1], dtype=torch.int64, device=c.device)
    for j, pos in enumerate(_MD_POS):
        for b in range(4):
            w |= ((c[..., j] >> b) & 1) << pos[b]
    return w

def _md_pack_fk(w, sf, gate_up):
    """Small-M layout: uint8 [N/16, 36864] tiles of 16 rows x 4096 K. Warp w's K slice [512w, 512w+512):
    each lane's mma A fragments for 4 consecutive k16 steps are one 16-byte group, and its two rows'
    scales for the slice's 32 steps 64 bytes (pair encoding as in _pack_matrix)."""
    n = w.shape[0]
    codes = torch.stack((w & 0xF, w >> 4), dim=-1).view(n, 4096)
    s8 = sf.view(torch.uint8)
    if gate_up:
        half = n // 2
        codes = torch.stack((codes[:half].view(half // 8, 8, 4096), codes[half:].view(half // 8, 8, 4096)), 1)
        s8 = torch.stack((s8[:half].view(half // 8, 8, 256), s8[half:].view(half // 8, 8, 256)), 1)
        codes, s8 = codes.reshape(n, 4096), s8.reshape(n, 256)
    nt = n // 16
    c = codes.view(nt, 2, 8, 8, 8, 4, 2, 4, 2)                   # tile, hr, g, w, q, j, hk, t, p
    c = c.permute(0, 3, 4, 2, 7, 5, 6, 1, 8).contiguous()        # tile, w, q, g, t, j, hk, hr, p
    words = _md_place_codes(c.view(-1, 8).to(torch.int64))
    words = torch.where(words >= 2**31, words - 2**32, words).to(torch.int32)
    cb = words.view(nt, 8192).view(torch.uint8)
    s = s8.view(nt, 2, 8, 8, 16, 2).to(torch.int64)              # tile, hr, g, w, jw, par
    s = s.permute(0, 3, 2, 4, 1, 5)                              # tile, w, g, jw, hr, par
    ge, g8e, go, g8o = s[..., 0, 0], s[..., 1, 0], s[..., 0, 1], s[..., 1, 1]
    sw = (ge << 4) | (g8e << 20) | (go << 12) | ((g8o & 15) << 28) | (g8o >> 4)
    sw = torch.where(sw >= 2**31, sw - 2**32, sw).to(torch.int32)
    sb = sw.contiguous().view(torch.uint8).view(nt, 4096)
    return torch.cat((cb, sb), dim=-1).contiguous()


def _rowtiles_to_units(a):
    """Kernel A row-tile slabs uint8 [768, 36864] -> kernel W unit stages uint8 [48, 16, 36864].

    Unit U, stage s: row tiles 16U..16U+15 x K [256s, 256s+256); warp w holds row tile 16U + w with kernel A's
    layout for that K range (codes [w][G][lane][16 B], scales [w][lane][G][r, r+8])."""
    codes = a[:, :32768].reshape(48, 16, 16, 2048).permute(0, 2, 1, 3).reshape(48, 16, 32768)
    scales = a[:, 32768:].reshape(48, 16, 16, 256).permute(0, 2, 1, 3).reshape(48, 16, 4096)
    return torch.cat((codes, scales), dim=-1)


def prepare(weights):
    device = weights["w13"].device
    sl = slice(0, LOCAL)
    sf_all = torch.cat((weights["w13_sf"][sl].reshape(-1).view(torch.uint8),
                        weights["w2_sf"][sl].reshape(-1).view(torch.uint8)))
    # The kernel's E4M3 -> BF16 scale expansion assumes positive normal E4M3.
    fallback = bool((((sf_all & 0x78) == 0) | ((sf_all & 0x80) != 0) | (sf_all == 0x7F)).any())
    del sf_all
    state = {"fallback": fallback, "weights": weights}
    if fallback:
        return state
    wpack_a = torch.empty((LOCAL, 768, 36864), dtype=torch.uint8, device=device)
    for e in range(LOCAL):
        wpack_a[e, :512] = _pack_rowtiles(weights["w13"][e], weights["w13_sf"][e], True)
        wpack_a[e, 512:] = _pack_rowtiles(weights["w2"][e], weights["w2_sf"][e], False)
    wpack_w = torch.empty((LOCAL, 48, 16, 36864), dtype=torch.uint8, device=device)
    for e in range(LOCAL):
        wpack_w[e] = _rowtiles_to_units(wpack_a[e])
    w13fk = torch.empty((LOCAL, 512, 36864), dtype=torch.uint8, device=device)
    w2fk = torch.empty((LOCAL, 256, 36864), dtype=torch.uint8, device=device)
    for e in range(LOCAL):
        w13fk[e] = _md_pack_fk(weights["w13"][e], weights["w13_sf"][e], True)
        w2fk[e] = _md_pack_fk(weights["w2"][e], weights["w2_sf"][e], False)
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    state.update({
        "wpack_a": wpack_a,
        "act_a": torch.empty((A_MAX_VE * 8, I), dtype=torch.bfloat16, device=device),
        "ybuf_a": torch.empty((A_MAX_VE * 8, H), dtype=torch.float32, device=device),
        "ssbuf_a": torch.empty((A_MAX_VE * 160 * 8,), dtype=torch.float32, device=device),
        "rbuf_a": torch.empty((A_MAX_VE * 8,), dtype=torch.float32, device=device),
        "counters_a": torch.zeros((A_C_TOTAL,), dtype=torch.int32, device=device),
        "counters_a32": torch.zeros((17 * 64 + 2,), dtype=torch.int32, device=device),
        "tokg": torch.empty((sms * A_MAX_M * 8,), dtype=torch.int16, device=device),
        "segg": torch.empty((sms * A_MAX_SEG * 8,), dtype=torch.uint8, device=device),
        "wpack_w": wpack_w,
        "ximg": torch.empty((W_MAX_VE * 16 * 32768,), dtype=torch.uint8, device=device),
        "actimg": torch.empty((W_MAX_VE * 16 * 32768,), dtype=torch.uint8, device=device),
        "ybuf_w": torch.empty((W_MAX_VE * 64, H), dtype=torch.float32, device=device),
        # kernel W: partial w2 outputs of the split final units ([128 units * 4 pieces][32 tokens][256])
        "ssbuf_w": torch.empty((128 * 4 * 64 * 256,), dtype=torch.float32, device=device),
        "counters_w": torch.zeros((W_C_TOTAL,), dtype=torch.int32, device=device),
        "gs": torch.cat((weights["w13_gs"][sl].float(), weights["w2_gs"][sl].float())).mul(256.0).contiguous(),
        "w1": (1.0 + weights["post_norm_w"].float()).contiguous(),
        "trace": torch.empty((0,), dtype=torch.int64, device=device),
        "outbuf": torch.empty((OUT_SLOTS, OUT_MAX_M, H), dtype=torch.bfloat16, device=device),
        # moe_decode v27c small-M path (its own weight layout, scale convention and workspace)
        "md_w13fk": w13fk, "md_w2fk": w2fk,
        "md_gs13": (weights["w13_gs"][sl].float() * 2.0**22).contiguous(),
        "md_gs2": (weights["w2_gs"][sl].float() * 2.0**22).contiguous(),
        # d1x (M = 1): act pairs and sums of squares tagged with the launch epoch (zeros never match epoch >= 1)
        # (act words, per-item sum-of-squares words, y words, presence words, claim counters, epoch) in one tensor;
        # the epoch (int32 at word D1X_EPOCH_WORD) starts at 1
        "d1x_buf": _d1x_buf(device),
        "out_i": 0,
        "nsm": sms,
    })
    _ext()
    torch.cuda.synchronize()
    return state


D1X_EPOCH_WORD = D1X_MAXE * 2048 + D1X_MAXE * 256 + D1X_MAXE * 4096 + D1X_MAXG + 2  # act, item sums of squares, y, presence, 2 counters


def _d1x_buf(device):
    buf = torch.zeros((D1X_EPOCH_WORD + 8,), dtype=torch.int64, device=device)
    buf[D1X_EPOCH_WORD] = 1
    return buf


def _slow(data, weights):
    from nvfp4 import dequantize

    cfg = data["config"]
    x = data["hidden_states"].float()
    ids = data["topk_ids"].long()
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    w1 = 1.0 + weights["post_norm_w"].float()
    for e in range(cfg["local_start"], cfg["local_start"] + cfg["local_count"]):
        g = (data["topk_weights"] * (ids == e)).sum(-1)
        h = x @ dequantize(weights["w13"][e], weights["w13_sf"][e], weights["w13_gs"][e]).T
        inter = torch.nn.functional.silu(h[:, :I]) * h[:, I:]
        y = (inter @ dequantize(weights["w2"][e], weights["w2_sf"][e], weights["w2_gs"][e]).T) * w1
        out += g[:, None] * y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + POST_NORM_EPS)
    return out.to(torch.bfloat16)


def kernel_fn(data, state):
    cfg = data["config"]
    if state["fallback"] or cfg["local_start"] != 0 or cfg["local_count"] != LOCAL:
        return _slow(data, state["weights"])
    x = data["hidden_states"].contiguous()
    ids = data["topk_ids"].to(torch.int32).contiguous()
    wts = data["topk_weights"].to(torch.float32).contiguous()
    m = x.shape[0]
    # The output comes from buffers allocated in prepare(), never from a graph's memory pool: a graph captured
    # into a pool shared with another graph that was captured earlier can get memory that the other graph's
    # replay overwrites. Slots rotate so an eager result survives the next OUT_SLOTS - 1 calls.
    if m <= OUT_MAX_M:
        out = state["outbuf"][state["out_i"] % OUT_SLOTS, :m]
        state["out_i"] += 1
    else:
        out = torch.empty((m, H), dtype=torch.bfloat16, device=x.device)
    ext = _ext()
    if m == 1:
        st = state
        ext.d1x_forward(x, ids, wts, out, st["md_w13fk"], st["md_w2fk"], st["md_gs13"], st["md_gs2"], st["w1"],
                        st["d1x_buf"], st["trace"], 0, st["nsm"], D1X_NW)
        return out
    for m0 in range(0, m, A_MAX_M):
        m1 = min(m, m0 + A_MAX_M)
        if m1 - m0 > A_USE_M:
            # launches of <= 64 tokens: kernel W compiled with unit lag 5 (moeW_forward_small)
            fw = ext.moeW_forward_small if m1 - m0 <= 64 else ext.moeW_forward
            fw(x[m0:m1], ids[m0:m1], wts[m0:m1], out[m0:m1], state["wpack_w"], state["gs"],
                             state["w1"], state["ximg"], state["actimg"], state["ybuf_w"], state["ssbuf_w"],
                             state["counters_w"], state["trace"], 0, state["nsm"])
            continue
        cnt = state["counters_a32"] if m1 - m0 <= 32 else state["counters_a"]
        ext.moeA_forward(x[m0:m1], ids[m0:m1], wts[m0:m1], out[m0:m1], state["wpack_a"], state["gs"], state["w1"],
                         state["act_a"], state["ybuf_a"], state["ssbuf_a"], state["rbuf_a"], cnt, state["tokg"],
                         state["segg"], state["trace"], 0, state["nsm"])
    return out
